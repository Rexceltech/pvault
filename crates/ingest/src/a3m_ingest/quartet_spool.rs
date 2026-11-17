//! 64-Bucket Sequential Spool & 4-File `ColabFold` Quartet Execution Engine
//! (`pvault_ingest::a3m_ingest::quartet_spool`).

use super::cigar_batch::{
    AlnClusterStream, BatchRecordSource, CigarClusterBatch, CompactCigarRow, DirectFfindexCorpus,
    InMemoryQuartetCorpus, build_cigar_batch_clusters_from_source,
    build_cigar_batch_range_clusters_from_source, calibrate_tables_from_cigar_batch_range,
    encode_cigar_batch_directly_parallel, encode_cigar_batch_range_directly_parallel,
    read_next_bucket_aln_batch_with_scratch,
};
use super::orphan_headers::{
    HeaderStreamBatch, HeaderStreamCursor, OrphanHeaderBuilder, OrphanHeaderStore,
    stream_headers_to_channel_deferred,
};
use super::quartet_types::{
    ColabFoldQuartetLayout, ColabFoldTsvQuartet, KeyedRecordStream, MAX_QUARTET_SEQ_LEN,
    MemberSeqId, PackedRecordSpan, QuartetCorpusLimits, UNIFIED_SPOOL_RECORD_PREFIX_BYTES,
    encode_unified_spool_payload, record_quartet_oversize_skipped_summary,
    resolve_writable_spool_dir,
};
use super::{MAX_DENSE_ROUTER_MID, packed_5bit_byte_len};
use crate::stockholm::IngestCluster;
use pvault_core::types::Residue;
use pvault_storage::writer::VaultWriter;
use rayon::prelude::*;
use std::io::{Read, Write};
use std::path::Path;

/// Strongly-typed 7-bit cluster partition bucket identifier (`0..128`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClusterBucketId(u8);

impl ClusterBucketId {
    pub const COUNT: usize = 128;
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
        #[expect(clippy::cast_possible_truncation, reason = "Self::MASK is 127")]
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
    pub const fn bit_mask(self) -> u128 {
        1u128 << self.0
    }
}

/// Compact 1-byte routing slot for a `MemberSeqId` across the 128 cluster buckets.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MidBucketSlot(u8);

impl MidBucketSlot {
    pub const MULTI: Self = Self(0xFE);
    pub const UNASSIGNED: Self = Self(0xFF);

    #[inline]
    #[must_use]
    pub const fn single(bucket: ClusterBucketId) -> Self {
        Self(bucket.as_u8())
    }

    #[inline]
    #[must_use]
    pub const fn multi(_first_bucket: ClusterBucketId) -> Self {
        Self::MULTI
    }

    #[inline]
    #[must_use]
    pub const fn as_single(self) -> Option<ClusterBucketId> {
        ClusterBucketId::new(self.0)
    }

    #[inline]
    #[must_use]
    pub const fn is_multi(self) -> bool {
        self.0 == Self::MULTI.0
    }
}

const _: () = {
    assert!(core::mem::size_of::<ClusterBucketId>() == 1);
    assert!(core::mem::size_of::<MidBucketSlot>() == 1);
};

/// Compact 32-bit `(ClusterBucketId: 7b, BucketLocalOrdinal: 25b)` routing entry for Pass 1/Pass 2
/// (`INV-INGEST-ORDINAL-ROUTER`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct MidOrdinalSlot(u32);

impl MidOrdinalSlot {
    const UNASSIGNED: Self = Self(u32::MAX);
    const MULTI: Self = Self(u32::MAX - 1);
    const ORDINAL_BITS: u32 = 25;
    const MAX_ORDINAL: u32 = (1u32 << Self::ORDINAL_BITS) - 1;

    #[inline]
    const fn single(bucket: ClusterBucketId, local_ordinal: u32) -> Option<Self> {
        if local_ordinal <= Self::MAX_ORDINAL {
            let raw = (local_ordinal << 7) | (bucket.as_u8() as u32);
            if raw < Self::MULTI.0 {
                return Some(Self(raw));
            }
        }
        None
    }

    #[inline]
    const fn as_single(self) -> Option<(ClusterBucketId, u32)> {
        if self.0 < Self::MULTI.0 {
            let b_raw = (self.0 & 0x7F) as u8;
            if let Some(b) = ClusterBucketId::new(b_raw) {
                return Some((b, self.0 >> 7));
            }
        }
        None
    }
}

/// Routes each `MemberSeqId` to the exact subset of the 128 cluster buckets that reference it,
/// optionally carrying dense bucket-local ordinals (`0..ordinal_count_in_bucket`) assigned in
/// Pass 1 cluster-consumption order (`INV-INGEST-ORDINAL-ROUTER`).
#[derive(Default)]
pub struct MidBucketRouter {
    slots: Vec<MidBucketSlot>,
    overflow_masks: std::collections::HashMap<MemberSeqId, u128>,
    ordinal_slots: Vec<MidOrdinalSlot>,
    overflow_ordinals: std::collections::HashMap<MemberSeqId, Vec<(ClusterBucketId, u32)>>,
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

    /// Assigns `mid` to `bucket` and returns its dense 0-based `BucketLocalOrdinal` within `bucket`.
    /// If `mid` was already assigned to `bucket` by an earlier cluster in the same bucket, returns
    /// the existing `BucketLocalOrdinal` without incrementing `bucket_ordinals[bucket]`.
    #[inline]
    pub(crate) fn assign_with_ordinal(
        &mut self,
        mid: MemberSeqId,
        bucket: ClusterBucketId,
        bucket_ordinals: &mut [u32; ClusterBucketId::COUNT],
    ) -> anyhow::Result<u32> {
        let idx = mid.0 as usize;
        let b_idx = bucket.as_usize();
        if idx <= MAX_DENSE_ROUTER_MID {
            if self.ordinal_slots.len() <= idx {
                self.ordinal_slots
                    .resize(idx + 1, MidOrdinalSlot::UNASSIGNED);
            }
            let cur = self.ordinal_slots[idx];
            if cur == MidOrdinalSlot::UNASSIGNED {
                let ord = bucket_ordinals[b_idx];
                bucket_ordinals[b_idx] = ord
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("Bucket {b_idx} ordinal overflow"))?;
                if let Some(single_slot) = MidOrdinalSlot::single(bucket, ord) {
                    self.ordinal_slots[idx] = single_slot;
                } else {
                    self.ordinal_slots[idx] = MidOrdinalSlot::MULTI;
                    self.overflow_ordinals.insert(mid, vec![(bucket, ord)]);
                }
                return Ok(ord);
            } else if let Some((first_b, first_ord)) = cur.as_single() {
                if first_b == bucket {
                    return Ok(first_ord);
                }
                let ord = bucket_ordinals[b_idx];
                bucket_ordinals[b_idx] = ord
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("Bucket {b_idx} ordinal overflow"))?;
                self.ordinal_slots[idx] = MidOrdinalSlot::MULTI;
                self.overflow_ordinals
                    .insert(mid, vec![(first_b, first_ord), (bucket, ord)]);
                return Ok(ord);
            }
        }
        let list = self.overflow_ordinals.entry(mid).or_default();
        if let Some(&(_, existing_ord)) = list.iter().find(|&&(b, _)| b == bucket) {
            return Ok(existing_ord);
        }
        let ord = bucket_ordinals[b_idx];
        bucket_ordinals[b_idx] = ord
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Bucket {b_idx} ordinal overflow"))?;
        list.push((bucket, ord));
        Ok(ord)
    }

    #[inline]
    pub(crate) fn has_ordinal_routing(&self, mid: MemberSeqId) -> bool {
        let idx = mid.0 as usize;
        if let Some(&slot) = self.ordinal_slots.get(idx) {
            slot != MidOrdinalSlot::UNASSIGNED
        } else {
            self.overflow_ordinals.contains_key(&mid)
        }
    }

    #[inline]
    pub(crate) fn for_each_bucket_ordinal<F>(
        &self,
        mid: MemberSeqId,
        mut f: F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(ClusterBucketId, u32) -> anyhow::Result<()>,
    {
        let idx = mid.0 as usize;
        if let Some(&slot) = self.ordinal_slots.get(idx) {
            if slot == MidOrdinalSlot::UNASSIGNED {
                return Ok(());
            } else if let Some((b, ord)) = slot.as_single() {
                return f(b, ord);
            }
        }
        if let Some(list) = self.overflow_ordinals.get(&mid) {
            for &(b, ord) in list {
                f(b, ord)?;
            }
        }
        Ok(())
    }

    #[inline]
    #[must_use]
    pub fn bucket_mask(&self, mid: MemberSeqId) -> u128 {
        if !self.ordinal_slots.is_empty() || !self.overflow_ordinals.is_empty() {
            let mut mask = 0u128;
            let _ = self.for_each_bucket_ordinal(mid, |b, _| {
                mask |= b.bit_mask();
                Ok(())
            });
            return mask;
        }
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

/// Sequential binary alignment spool for one of the 128 cluster buckets.
struct BucketAlnSpool {
    spool: Option<pvault_storage::spool::BufTempFile>,
    cluster_count: usize,
    ordinal_count: usize,
}

impl BucketAlnSpool {
    const fn new() -> Self {
        Self {
            spool: None,
            cluster_count: 0,
            ordinal_count: 0,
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
            write_scratch.extend_from_slice(&row.q_start.to_le_bytes());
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

    fn into_reader(self) -> anyhow::Result<Option<pvault_storage::spool::OwnedSpoolReader>> {
        let Some(spool) = self.spool else {
            return Ok(None);
        };
        Ok(Some(spool.into_reader()?))
    }
}

/// Target uncompressed block size (`512 KiB`) per bucket before parallel `zstd -1` 3-way columnar
/// block compression ($128 \times 512\text{ KiB} = 64\text{ MiB}$ max total uncompressed staging
/// across all 128 buckets).
const BUCKET_BLOCK_TARGET_BYTES: usize = 512 * 1024;

/// Fixed `20-byte` little-endian frame header
/// (`[uncomp_len: u32][comp_len: u32][rec_count: u32][meta_len: u32][ascii_len: u32]`)
/// for each 3-way columnar `zstd -1` block frame in [`BucketSeqSpool`].
const SPOOL_FRAME_HEADER_BYTES: usize = 20;

/// Validated `20-byte` frame header for a 3-way columnar `zstd -1` block in [`BucketSeqSpool`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct SpoolFrameHeader {
    uncomp_len: u32,
    comp_len: u32,
    rec_count: u32,
    meta_len: u32,
    ascii_len: u32,
}

impl SpoolFrameHeader {
    #[inline]
    const fn to_le_bytes(self) -> [u8; SPOOL_FRAME_HEADER_BYTES] {
        let h0 = self.uncomp_len.to_le_bytes();
        let h1 = self.comp_len.to_le_bytes();
        let h2 = self.rec_count.to_le_bytes();
        let h3 = self.meta_len.to_le_bytes();
        let h4 = self.ascii_len.to_le_bytes();
        [
            h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3], h2[0], h2[1], h2[2], h2[3],
            h3[0], h3[1], h3[2], h3[3], h4[0], h4[1], h4[2], h4[3],
        ]
    }

    #[inline]
    const fn from_le_bytes(b: [u8; SPOOL_FRAME_HEADER_BYTES]) -> Self {
        Self {
            uncomp_len: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            comp_len: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            rec_count: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            meta_len: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            ascii_len: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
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

/// Self-indexing, 3-way columnar `1 MiB` `zstd -1`-compressed payload spool for one of the 64
/// cluster buckets.
///
/// Stages `[14B/42B Binary Meta]`, `[Pure Contiguous ASCII]`, and `[5-Bit Packed Seqs]` in three
/// separate `Vec<u8>` buffers per bucket and streams all three sections directly into a single
/// `zstd -1` frame upon reaching `BUCKET_BLOCK_TARGET_BYTES` (`1 MiB`).
struct BucketSeqSpool {
    payload_spool: Option<pvault_storage::spool::BufTempFile>,
    staging_meta: Vec<u8>,
    staging_ascii: Vec<u8>,
    staging_seqs: Vec<u8>,
    staging_rec_count: usize,
    next_flush_target_bytes: usize,
    record_count: usize,
    payload_bytes: usize,
    comp_payload_bytes: usize,
    frame_count: usize,
}

impl BucketSeqSpool {
    const fn new(_bucket_idx: usize) -> Self {
        Self {
            payload_spool: None,
            staging_meta: Vec::new(),
            staging_ascii: Vec::new(),
            staging_seqs: Vec::new(),
            staging_rec_count: 0,
            next_flush_target_bytes: BUCKET_BLOCK_TARGET_BYTES,
            record_count: 0,
            payload_bytes: 0,
            comp_payload_bytes: 0,
            frame_count: 0,
        }
    }

    const SPOOL_FRAME_MIN_ZSTD_BYTES: usize = 16 * 1024;

    #[inline]
    const fn staged_uncomp_bytes(&self) -> usize {
        self.staging_meta.len() + self.staging_ascii.len() + self.staging_seqs.len()
    }

    #[inline]
    const fn should_flush_frame(&self) -> bool {
        self.staged_uncomp_bytes() >= self.next_flush_target_bytes
    }

    #[inline]
    fn append_raw_staging_slices(&self, out_bucket: &mut Pass2IoBucketBuf, uncomp_len: usize) {
        out_bucket.comp_payload.reserve(uncomp_len);
        out_bucket
            .comp_payload
            .extend_from_slice(&self.staging_meta);
        out_bucket
            .comp_payload
            .extend_from_slice(&self.staging_ascii);
        out_bucket
            .comp_payload
            .extend_from_slice(&self.staging_seqs);
    }

    /// Compresses the 3-way columnar staging buffers (`[staging_meta][staging_ascii][staging_seqs]`)
    /// into a `20-byte`-framed `zstd -1` block appended directly to `out_bucket.comp_payload`
    /// (`0` Rayon I/O syscalls, `0` intermediate concatenation copy).
    fn compress_staging_into_io_bucket(
        &mut self,
        out_bucket: &mut Pass2IoBucketBuf,
    ) -> anyhow::Result<()> {
        let meta_len = self.staging_meta.len();
        let ascii_len = self.staging_ascii.len();
        let seqs_len = self.staging_seqs.len();
        let uncomp_len = meta_len
            .checked_add(ascii_len)
            .and_then(|v| v.checked_add(seqs_len))
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool uncompressed block length overflow"))?;
        if uncomp_len == 0 {
            anyhow::ensure!(
                self.staging_rec_count == 0,
                "BucketSeqSpool non-zero staging_rec_count ({}) with empty staging buffers",
                self.staging_rec_count
            );
            return Ok(());
        }
        anyhow::ensure!(
            self.staging_rec_count > 0,
            "BucketSeqSpool non-empty staging buffers ({uncomp_len} B) with zero staging_rec_count",
        );
        let uncomp_u32 = u32::try_from(uncomp_len).map_err(|_| {
            anyhow::anyhow!("BucketSeqSpool zstd uncompressed block exceeds u32::MAX")
        })?;
        let rec_count_u32 = u32::try_from(self.staging_rec_count)
            .map_err(|_| anyhow::anyhow!("BucketSeqSpool block record count exceeds u32::MAX"))?;
        let meta_u32 = u32::try_from(meta_len)
            .map_err(|_| anyhow::anyhow!("BucketSeqSpool block meta_len exceeds u32::MAX"))?;
        let ascii_u32 = u32::try_from(ascii_len)
            .map_err(|_| anyhow::anyhow!("BucketSeqSpool block ascii_len exceeds u32::MAX"))?;

        let start = out_bucket.comp_payload.len();
        out_bucket
            .comp_payload
            .resize(start + SPOOL_FRAME_HEADER_BYTES, 0);
        // Bypass Zstd streaming context setup on small/tail blocks (`< 16 KiB`) or incompressible
        // blocks (`comp_len >= uncomp_len`), storing the 3-way columnar slices raw (`comp_len == uncomp_len`).
        if uncomp_len < Self::SPOOL_FRAME_MIN_ZSTD_BYTES {
            self.append_raw_staging_slices(out_bucket, uncomp_len);
        } else {
            let mut enc = zstd::stream::write::Encoder::new(&mut out_bucket.comp_payload, 1)
                .map_err(|e| anyhow::anyhow!("BucketSeqSpool zstd encoder init failed: {e}"))?;
            let _ = enc.set_pledged_src_size(Some(uncomp_len as u64));
            enc.write_all(&self.staging_meta)
                .map_err(|e| anyhow::anyhow!("BucketSeqSpool zstd write meta failed: {e}"))?;
            enc.write_all(&self.staging_ascii)
                .map_err(|e| anyhow::anyhow!("BucketSeqSpool zstd write ascii failed: {e}"))?;
            enc.write_all(&self.staging_seqs)
                .map_err(|e| anyhow::anyhow!("BucketSeqSpool zstd write seqs failed: {e}"))?;
            let _ = enc
                .finish()
                .map_err(|e| anyhow::anyhow!("BucketSeqSpool zstd finish failed: {e}"))?;
            let zstd_len = out_bucket.comp_payload.len() - (start + SPOOL_FRAME_HEADER_BYTES);
            if zstd_len >= uncomp_len {
                out_bucket
                    .comp_payload
                    .truncate(start + SPOOL_FRAME_HEADER_BYTES);
                self.append_raw_staging_slices(out_bucket, uncomp_len);
            }
        }
        let comp_len = out_bucket.comp_payload.len() - (start + SPOOL_FRAME_HEADER_BYTES);
        let comp_u32 = u32::try_from(comp_len).map_err(|_| {
            anyhow::anyhow!("BucketSeqSpool zstd compressed block exceeds u32::MAX")
        })?;
        let frame_hdr = SpoolFrameHeader {
            uncomp_len: uncomp_u32,
            comp_len: comp_u32,
            rec_count: rec_count_u32,
            meta_len: meta_u32,
            ascii_len: ascii_u32,
        };
        out_bucket.comp_payload[start..start + SPOOL_FRAME_HEADER_BYTES]
            .copy_from_slice(&frame_hdr.to_le_bytes());
        let framed_len = SPOOL_FRAME_HEADER_BYTES + comp_len;
        self.comp_payload_bytes = self
            .comp_payload_bytes
            .checked_add(framed_len)
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool compressed byte count overflow"))?;
        self.frame_count = self
            .frame_count
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool zstd frame count overflow"))?;
        self.staging_meta.clear();
        self.staging_ascii.clear();
        self.staging_seqs.clear();
        self.staging_rec_count = 0;
        self.next_flush_target_bytes = BUCKET_BLOCK_TARGET_BYTES;
        Ok(())
    }

    #[inline]
    fn stage_record_slice(&mut self, rec_slice: &[u8], ascii_len: usize) -> anyhow::Result<()> {
        let rec_meta_len = UNIFIED_SPOOL_RECORD_PREFIX_BYTES;
        self.staging_meta
            .extend_from_slice(&rec_slice[..rec_meta_len]);
        self.staging_ascii
            .extend_from_slice(&rec_slice[rec_meta_len..rec_meta_len + ascii_len]);
        self.staging_seqs
            .extend_from_slice(&rec_slice[rec_meta_len + ascii_len..]);
        self.record_count = self
            .record_count
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool record count overflow"))?;
        self.payload_bytes = self
            .payload_bytes
            .checked_add(rec_slice.len())
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool payload byte count overflow"))?;
        self.staging_rec_count = self
            .staging_rec_count
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool staging record count overflow"))?;
        Ok(())
    }

    /// Demultiplexes `batch_payload` (`UnifiedSpoolRecord` slices) into the bucket's 3 columnar
    /// staging streams (`staging_meta`, `staging_ascii`, `staging_seqs`) in RAM without touching
    /// `Pass2SpoolWriter`.
    fn stage_batch(&mut self, batch_payload: &[u8], batch_rec_count: usize) -> anyhow::Result<()> {
        if batch_rec_count == 0 {
            anyhow::ensure!(
                batch_payload.is_empty(),
                "BucketSeqSpool::stage_batch called with 0 records but {} payload bytes",
                batch_payload.len()
            );
            return Ok(());
        }
        self.staging_meta
            .reserve(batch_rec_count * UNIFIED_SPOOL_RECORD_PREFIX_BYTES);

        let mut cur = 0usize;
        for _ in 0..batch_rec_count {
            let Some(rem) = batch_payload.get(cur..) else {
                anyhow::bail!("BucketSeqSpool::stage_batch cursor out of bounds");
            };
            let hdr = super::quartet_types::inspect_unified_spool_record_header(rem)?;
            let acc_len = usize::from(u16::from_le_bytes([rem[12], rem[13]]));
            let desc_len = usize::from(u16::from_le_bytes([rem[14], rem[15]]));
            let rec_meta_len = UNIFIED_SPOOL_RECORD_PREFIX_BYTES;
            let rec_ascii_len = acc_len + desc_len;
            let rec_total_len = hdr.total_byte_len;
            let Some(rec_slice) = rem.get(..rec_total_len) else {
                anyhow::bail!(
                    "Truncated UnifiedSpoolRecord in stage_batch: needed {rec_total_len} B, got {} B",
                    rem.len()
                );
            };
            self.staging_meta
                .extend_from_slice(&rec_slice[..rec_meta_len]);
            self.staging_ascii
                .extend_from_slice(&rec_slice[rec_meta_len..rec_meta_len + rec_ascii_len]);
            self.staging_seqs
                .extend_from_slice(&rec_slice[rec_meta_len + rec_ascii_len..]);
            cur += rec_total_len;
        }
        anyhow::ensure!(
            cur == batch_payload.len(),
            "BucketSeqSpool::stage_batch consumed {cur} B, expected {} B",
            batch_payload.len()
        );

        self.record_count = self
            .record_count
            .checked_add(batch_rec_count)
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool record count overflow"))?;
        self.payload_bytes = self
            .payload_bytes
            .checked_add(batch_payload.len())
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool payload byte count overflow"))?;
        self.staging_rec_count = self
            .staging_rec_count
            .checked_add(batch_rec_count)
            .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool staging record count overflow"))?;
        Ok(())
    }

    #[cfg(test)]
    fn write_batch(
        &mut self,
        batch_payload: &[u8],
        batch_rec_count: usize,
        out_bucket: &mut Pass2IoBucketBuf,
    ) -> anyhow::Result<()> {
        self.stage_batch(batch_payload, batch_rec_count)?;
        if self.should_flush_frame() {
            self.compress_staging_into_io_bucket(out_bucket)?;
        }
        Ok(())
    }

    fn finish_pass2_into_io_bucket(
        &mut self,
        out_bucket: &mut Pass2IoBucketBuf,
    ) -> anyhow::Result<()> {
        self.compress_staging_into_io_bucket(out_bucket)?;
        self.staging_meta = Vec::new();
        self.staging_ascii = Vec::new();
        self.staging_seqs = Vec::new();
        Ok(())
    }

    /// Reads the raw `zstd -1`-framed payload spool into `comp_slab` on `"pvault-bkt-pre"` and
    /// indexes all `20-byte` [`SpoolFrameHeader`]s without decompressing on the prefetcher thread.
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

/// Validated byte and record span for a single 3-way columnar `zstd -1` block frame inside
/// [`CompressedBucketSlab`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct SpoolFrameSpan {
    comp_offset: usize,
    comp_len: usize,
    uncomp_offset: usize,
    uncomp_len: usize,
    rec_offset: usize,
    rec_count: usize,
    meta_len: usize,
    ascii_len: usize,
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

    fn read_and_index_from_spool(
        &mut self,
        payload_spool: Option<pvault_storage::spool::BufTempFile>,
        expected_comp_bytes: usize,
        expected_uncomp_bytes: usize,
        expected_records: usize,
        expected_frames: usize,
        soft_max_bytes: usize,
    ) -> anyhow::Result<()> {
        self.frames.clear();
        if self.raw_bytes.capacity() > soft_max_bytes && expected_comp_bytes <= soft_max_bytes {
            self.raw_bytes.truncate(expected_comp_bytes);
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
            self.raw_bytes.clear();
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
        pvault_storage::spool::punch_or_evict_owned_spool_range(
            &payload_file,
            0,
            expected_comp_bytes as u64,
        );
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
            let meta_len = hdr.meta_len as usize;
            let ascii_len = hdr.ascii_len as usize;
            let Some(meta_plus_ascii) = meta_len.checked_add(ascii_len) else {
                anyhow::bail!("BucketSeqSpool frame meta_len + ascii_len overflow");
            };
            if uncomp_len == 0
                || comp_len == 0
                || comp_len > uncomp_len
                || rec_count == 0
                || meta_len != rec_count.saturating_mul(UNIFIED_SPOOL_RECORD_PREFIX_BYTES)
                || meta_plus_ascii >= uncomp_len
            {
                anyhow::bail!(
                    "BucketSeqSpool invalid columnar zstd frame at offset {comp_cursor} (uncomp={uncomp_len}, comp={comp_len}, recs={rec_count}, meta={meta_len}, ascii={ascii_len})"
                );
            }
            let comp_end = hdr_end
                .checked_add(comp_len)
                .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool zstd compressed frame overflow"))?;
            if comp_end > total_comp {
                anyhow::bail!(
                    "BucketSeqSpool zstd frame compressed payload overruns slab ({comp_end} > {total_comp})"
                );
            }
            let uncomp_end = uncomp_cursor.checked_add(uncomp_len).ok_or_else(|| {
                anyhow::anyhow!("BucketSeqSpool zstd uncompressed frame overflow")
            })?;
            if uncomp_end > expected_uncomp_bytes {
                anyhow::bail!(
                    "BucketSeqSpool zstd frame overruns uncompressed arena ({uncomp_end} > {expected_uncomp_bytes})"
                );
            }
            let rec_end = rec_cursor.checked_add(rec_count).ok_or_else(|| {
                anyhow::anyhow!("BucketSeqSpool zstd frame record count overflow")
            })?;
            if rec_end > expected_records {
                anyhow::bail!(
                    "BucketSeqSpool zstd frame overruns bucket record count ({rec_end} > {expected_records})"
                );
            }
            self.frames.push(SpoolFrameSpan {
                comp_offset: hdr_end,
                comp_len,
                uncomp_offset: uncomp_cursor,
                uncomp_len,
                rec_offset: rec_cursor,
                rec_count,
                meta_len,
                ascii_len,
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

/// Safe divide-and-conquer parallel `zstd -1` 3-way columnar frame decompression and in-cache
/// `UnifiedSpoolRecord` reassembly + slot indexing (`0` `unsafe`).
fn decompress_and_index_lz4_frames_dc(
    raw_bytes: &[u8],
    frames: &[SpoolFrameSpan],
    base_uncomp_offset: usize,
    base_rec_offset: usize,
    out_payload: &mut [u8],
    out_slots: &mut [BucketArenaSlot],
) -> anyhow::Result<()> {
    if frames.len() <= 2 {
        let mut frame_scratch = Vec::new();
        for frame in frames {
            let local_uncomp_start = frame
                .uncomp_offset
                .checked_sub(base_uncomp_offset)
                .ok_or_else(|| anyhow::anyhow!("zstd frame uncompressed offset underflow"))?;
            let local_uncomp_end = local_uncomp_start
                .checked_add(frame.uncomp_len)
                .ok_or_else(|| anyhow::anyhow!("zstd frame uncompressed end overflow"))?;
            let local_rec_start = frame
                .rec_offset
                .checked_sub(base_rec_offset)
                .ok_or_else(|| anyhow::anyhow!("zstd frame record offset underflow"))?;
            let local_rec_end = local_rec_start
                .checked_add(frame.rec_count)
                .ok_or_else(|| anyhow::anyhow!("zstd frame record end overflow"))?;
            let comp_end = frame
                .comp_offset
                .checked_add(frame.comp_len)
                .ok_or_else(|| anyhow::anyhow!("zstd frame compressed end overflow"))?;
            let Some(comp_slice) = raw_bytes.get(frame.comp_offset..comp_end) else {
                anyhow::bail!("zstd frame compressed slice out of bounds");
            };
            let Some(dst_payload) = out_payload.get_mut(local_uncomp_start..local_uncomp_end)
            else {
                anyhow::bail!("zstd frame destination payload slice out of bounds");
            };
            let Some(dst_slots) = out_slots.get_mut(local_rec_start..local_rec_end) else {
                anyhow::bail!("zstd frame destination slot slice out of bounds");
            };
            let raw_columnar: &[u8] = if frame.comp_len == frame.uncomp_len {
                comp_slice
            } else {
                frame_scratch.resize(frame.uncomp_len, 0);
                let written = zstd::bulk::decompress_to_buffer(comp_slice, &mut frame_scratch)
                    .map_err(|e| anyhow::anyhow!("BucketSeqSpool zstd decompress failed: {e}"))?;
                if written != frame.uncomp_len {
                    anyhow::bail!(
                        "BucketSeqSpool zstd decompressed length mismatch: expected {}, got {written}",
                        frame.uncomp_len
                    );
                }
                &frame_scratch[..frame.uncomp_len]
            };
            let ascii_end = frame.meta_len + frame.ascii_len;
            let meta_slice = &raw_columnar[..frame.meta_len];
            let ascii_slice = &raw_columnar[frame.meta_len..ascii_end];
            let seqs_slice = &raw_columnar[ascii_end..frame.uncomp_len];
            reassemble_and_index_columnar_frame_in_cache(
                meta_slice,
                ascii_slice,
                seqs_slice,
                frame.uncomp_offset,
                dst_payload,
                dst_slots,
            )?;
        }
        return Ok(());
    }

    let mid = frames.len() / 2;
    let (left_frames, right_frames) = frames.split_at(mid);
    let right_first = &right_frames[0];
    let split_uncomp_pos = right_first
        .uncomp_offset
        .checked_sub(base_uncomp_offset)
        .ok_or_else(|| anyhow::anyhow!("zstd frame split uncompressed offset underflow"))?;
    let split_rec_pos = right_first
        .rec_offset
        .checked_sub(base_rec_offset)
        .ok_or_else(|| anyhow::anyhow!("zstd frame split record offset underflow"))?;
    if split_uncomp_pos > out_payload.len() || split_rec_pos > out_slots.len() {
        anyhow::bail!("zstd frame split offset exceeds output slice bounds");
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

/// Reassembles a newly decompressed `~1 MiB` 3-way columnar frame (`[meta_slice][ascii_slice][seqs_slice]`)
/// warm in L2 cache directly into `dst_payload` while populating `dst_slots`.
#[inline]
fn reassemble_and_index_columnar_frame_in_cache(
    meta_slice: &[u8],
    ascii_slice: &[u8],
    seqs_slice: &[u8],
    frame_uncomp_offset: usize,
    dst_payload: &mut [u8],
    dst_slots: &mut [BucketArenaSlot],
) -> anyhow::Result<()> {
    let (mut meta_cur, mut ascii_cur, mut seq_cur, mut dst_cur) = (0usize, 0usize, 0usize, 0usize);
    for slot_out in dst_slots.iter_mut() {
        let Some(m_rem) = meta_slice.get(meta_cur..) else {
            anyhow::bail!("BucketSeqSpool columnar meta cursor out of bounds");
        };
        let hdr = super::quartet_types::inspect_unified_spool_record_header(m_rem)?;
        let mid = hdr.mid;
        let acc_len = usize::from(u16::from_le_bytes([m_rem[12], m_rem[13]]));
        let desc_len = usize::from(u16::from_le_bytes([m_rem[14], m_rem[15]]));
        let seq_residues = usize::from(u16::from_le_bytes([m_rem[16], m_rem[17]]));
        let rec_meta_len = UNIFIED_SPOOL_RECORD_PREFIX_BYTES;
        let rec_ascii_len = acc_len + desc_len;
        let rec_seq_len = packed_5bit_byte_len(seq_residues);
        let rec_total_len = hdr.total_byte_len;

        let Some(rec_meta) = meta_slice.get(meta_cur..meta_cur + rec_meta_len) else {
            anyhow::bail!("Truncated record meta in columnar zstd frame");
        };
        let Some(rec_ascii) = ascii_slice.get(ascii_cur..ascii_cur + rec_ascii_len) else {
            anyhow::bail!("Truncated record ascii in columnar zstd frame");
        };
        let Some(rec_seq) = seqs_slice.get(seq_cur..seq_cur + rec_seq_len) else {
            anyhow::bail!("Truncated record seq in columnar zstd frame");
        };
        let Some(dst_rec) = dst_payload.get_mut(dst_cur..dst_cur + rec_total_len) else {
            anyhow::bail!("Destination payload overrun in columnar zstd frame");
        };

        dst_rec[..rec_meta_len].copy_from_slice(rec_meta);
        dst_rec[rec_meta_len..rec_meta_len + rec_ascii_len].copy_from_slice(rec_ascii);
        dst_rec[rec_meta_len + rec_ascii_len..].copy_from_slice(rec_seq);

        let abs_off = (frame_uncomp_offset + dst_cur) as u64;
        let span = PackedRecordSpan::new(abs_off, rec_total_len)?;
        *slot_out = BucketArenaSlot::new(MemberSeqId(mid), span);

        meta_cur += rec_meta_len;
        ascii_cur += rec_ascii_len;
        seq_cur += rec_seq_len;
        dst_cur += rec_total_len;
    }
    anyhow::ensure!(
        meta_cur == meta_slice.len()
            && ascii_cur == ascii_slice.len()
            && seq_cur == seqs_slice.len()
            && dst_cur == dst_payload.len(),
        "Columnar frame cursor mismatch (meta={meta_cur}/{}, ascii={ascii_cur}/{}, seq={seq_cur}/{}, dst={dst_cur}/{})",
        meta_slice.len(),
        ascii_slice.len(),
        seqs_slice.len(),
        dst_payload.len()
    );
    Ok(())
}

const ARENA_PREFIX_BUCKETS: usize = 65_536;
const ARENA_DIRECT_BINARY_SEARCH_MAX_SLOTS: usize = 256;

#[inline]
const fn compute_arena_prefix_shift(max_mid: u32, num_buckets: usize) -> u32 {
    let span = (max_mid as u64) + 1;
    let per_bucket = span.div_ceil(num_buckets as u64);
    if per_bucket <= 1 {
        0
    } else {
        per_bucket.next_power_of_two().trailing_zeros()
    }
}

#[inline]
const fn arena_prefix_idx(mid: MemberSeqId, shift: u32, num_buckets: usize) -> usize {
    let shifted = (mid.0 as usize) >> shift;
    if shifted < num_buckets {
        shifted
    } else {
        num_buckets - 1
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

    #[cfg(test)]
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
    ordinal_spans: Vec<u64>,
    prefix_offsets: Vec<u32>,
    prefix_shift: u32,
}

impl BucketRecordArena {
    pub(crate) fn with_capacity(max_payload_bytes: usize, max_records: usize) -> Self {
        let mut payload_arena = Vec::new();
        payload_arena.reserve_exact(max_payload_bytes);
        let mut slots = Vec::new();
        slots.reserve_exact(max_records);
        let mut ordinal_spans = Vec::new();
        ordinal_spans.reserve_exact(max_records);
        let init_buckets = if max_records <= ARENA_DIRECT_BINARY_SEARCH_MAX_SLOTS {
            0
        } else {
            (max_records / 8)
                .next_power_of_two()
                .clamp(64, ARENA_PREFIX_BUCKETS)
                + 1
        };
        Self {
            payload_arena,
            slots,
            ordinal_spans,
            prefix_offsets: Vec::with_capacity(init_buckets),
            prefix_shift: 13,
        }
    }

    #[inline]
    pub(crate) fn prepare_for_bucket(
        &mut self,
        expected_payload_bytes: usize,
        expected_records: usize,
        soft_max_bytes: usize,
    ) {
        self.ordinal_spans.clear();
        self.prefix_offsets.clear();
        self.prefix_shift = 13;
        if self.payload_arena.capacity() > soft_max_bytes
            && expected_payload_bytes <= soft_max_bytes
        {
            self.payload_arena.truncate(expected_payload_bytes);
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
    /// slice splitting and in-cache 75-byte header hops.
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
            self.payload_arena.clear();
            self.slots.clear();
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

    /// Populates the direct $O(1)$ `ordinal_spans` directory (`INV-INGEST-DIRECT-ORDINAL-ARENA`)
    /// from `self.slots` in a single linear pass without radix sorting or prefix directory building.
    ///
    /// First-wins semantics are preserved (`ordinal_spans[ord] == 0`) if duplicate sequence rows exist.
    pub(crate) fn index_by_ordinal(&mut self, ordinal_count: usize) {
        self.ordinal_spans.clear();
        self.ordinal_spans.resize(ordinal_count, 0);
        for slot in &self.slots {
            let ord = slot.mid.0 as usize;
            if let Some(cell) = self.ordinal_spans.get_mut(ord)
                && *cell == 0
            {
                *cell = slot.raw_span;
            }
        }
    }

    /// Sorts `self.slots` by `(mid, offset)` using linear-time $O(N)$ stable radix sort, deduplicates any
    /// duplicate `mid` rows deterministically, and builds the 65,536-entry prefix directory in a
    /// single linear pass.
    #[cfg(test)]
    pub(crate) fn sort_and_build_prefix_directory(&mut self) {
        if !self.slots.is_sorted_by_key(|s| (s.mid, s.offset())) {
            pvault_core::sort::stable_radix_sort_by_u32_key(&mut self.slots, |s| s.mid.0);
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
        if self.slots.len() <= ARENA_DIRECT_BINARY_SEARCH_MAX_SLOTS {
            self.prefix_shift = 13;
            return;
        }
        let Some(last_slot) = self.slots.last() else {
            self.prefix_shift = 13;
            return;
        };
        let num_buckets = (self.slots.len() / 8)
            .next_power_of_two()
            .clamp(64, ARENA_PREFIX_BUCKETS);
        self.prefix_offsets.resize(num_buckets + 1, 0);
        let shift = compute_arena_prefix_shift(last_slot.mid.0, num_buckets);
        self.prefix_shift = shift;
        if self.slots.len() >= ARENA_PREFIX_BUCKETS && self.slots.is_sorted_by_key(|s| s.mid) {
            let slots = &self.slots[..];
            self.prefix_offsets[1..=num_buckets]
                .par_chunks_mut(4096)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let p_start = chunk_idx * 4096;
                    let p_end = p_start + out_chunk.len();
                    let mut cur_slot = slots
                        .partition_point(|s| arena_prefix_idx(s.mid, shift, num_buckets) < p_start);
                    let slot_end = if p_end >= num_buckets {
                        slots.len()
                    } else {
                        slots.partition_point(|s| {
                            arena_prefix_idx(s.mid, shift, num_buckets) < p_end
                        })
                    };
                    for (local_i, out_val) in out_chunk.iter_mut().enumerate() {
                        let p = p_start + local_i;
                        while cur_slot < slot_end
                            && arena_prefix_idx(slots[cur_slot].mid, shift, num_buckets) <= p
                        {
                            cur_slot += 1;
                        }
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "Bucket slot count is bounded well below u32::MAX"
                        )]
                        {
                            *out_val = cur_slot as u32;
                        }
                    }
                });
            return;
        }
        for slot in &self.slots {
            let p = arena_prefix_idx(slot.mid, shift, num_buckets);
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
        if !self.ordinal_spans.is_empty() {
            let raw_span = *self.ordinal_spans.get(mid.0 as usize)?;
            let span = PackedRecordSpan::from_raw_u64(raw_span)?;
            let s = usize::try_from(span.offset()).ok()?;
            let e = s.checked_add(span.byte_len())?;
            return self.payload_arena.get(s..e);
        }
        let window = if self.prefix_offsets.len() > 1 {
            let num_buckets = self.prefix_offsets.len() - 1;
            let p = arena_prefix_idx(mid, self.prefix_shift, num_buckets);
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
    let mut aln_stream = AlnClusterStream::open(aln_path)?;
    let mut batch = CigarClusterBatch::new();
    let mut router = MidBucketRouter::new();
    let mut aln_spools: [BucketAlnSpool; ClusterBucketId::COUNT] =
        core::array::from_fn(|_| BucketAlnSpool::new());
    let mut bucket_ordinals = [0u32; ClusterBucketId::COUNT];
    let mut cluster_ordinal = 0usize;
    let mut write_scratch = Vec::with_capacity(64 * 1024);

    loop {
        batch.clear();
        let eof = aln_stream.read_next_batch(&mut batch)?;
        for (c_idx, &cid) in batch.cluster_cids.iter().enumerate() {
            let bucket = ClusterBucketId::from_ordinal(cluster_ordinal);
            cluster_ordinal += 1;
            let s = batch.cluster_offsets[c_idx] as usize;
            let e = batch.cluster_offsets[c_idx + 1] as usize;
            let rows = &mut batch.rows[s..e];
            let cid_ord = router.assign_with_ordinal(cid, bucket, &mut bucket_ordinals)?;
            for row in rows.iter_mut() {
                let row_ord = if row.mid == cid {
                    cid_ord
                } else {
                    router.assign_with_ordinal(row.mid, bucket, &mut bucket_ordinals)?
                };
                row.mid = MemberSeqId(row_ord);
            }
            aln_spools[bucket.as_usize()].write_cluster(
                spool_dir,
                MemberSeqId(cid_ord),
                rows,
                &batch.cigar_arena,
                &mut write_scratch,
            )?;
        }
        if eof {
            break;
        }
    }
    for (b_idx, spool) in aln_spools.iter_mut().enumerate() {
        spool.ordinal_count = bucket_ordinals[b_idx] as usize;
    }

    Ok((router, aln_spools, cluster_ordinal))
}

const PASS2_PARALLEL_BATCH_ROWS: usize = 32_768;
const PASS2_CHUNK_ROWS: usize = 4_096;

#[derive(Copy, Clone)]
struct Pass2StagedRow {
    mid: u32,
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
    skipped_oversize: u64,
}

impl Pass2ChunkBuckets {
    fn new() -> Self {
        Self {
            payloads: core::array::from_fn(|_| Vec::new()),
            rec_counts: [0; ClusterBucketId::COUNT],
            skipped_oversize: 0,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Pass2RowEncodeOutcome {
    Encoded { ascii_len: usize },
    SkippedEmpty,
    SkippedOversize,
}

#[inline]
fn is_oversize_canonical_seq(seq_raw: &[u8]) -> bool {
    seq_raw.len() > MAX_QUARTET_SEQ_LEN
        && seq_raw
            .iter()
            .filter(|&&b| Residue::from_ascii(b).is_some())
            .count()
            > MAX_QUARTET_SEQ_LEN
}

fn encode_staged_pass2_row(
    row: &Pass2StagedRow,
    staged_bytes: &[u8],
    row_seq_scratch: &mut Vec<Residue>,
    packed_seq_scratch: &mut Vec<u8>,
    record_scratch: &mut Vec<u8>,
) -> anyhow::Result<Pass2RowEncodeOutcome> {
    let seq_raw = &staged_bytes[row.seq_start as usize..row.seq_end as usize];
    row_seq_scratch.clear();
    row_seq_scratch.reserve(seq_raw.len().min(MAX_QUARTET_SEQ_LEN + 1));
    row_seq_scratch.extend(seq_raw.iter().filter_map(|&b| Residue::from_ascii(b)));
    if row_seq_scratch.is_empty() {
        return Ok(Pass2RowEncodeOutcome::SkippedEmpty);
    }
    if row_seq_scratch.len() > MAX_QUARTET_SEQ_LEN {
        return Ok(Pass2RowEncodeOutcome::SkippedOversize);
    }
    let hdr_ref = if row.has_hdr {
        let acc = &staged_bytes[row.acc_start as usize..row.acc_end as usize];
        let desc = &staged_bytes[row.desc_start as usize..row.desc_end as usize];
        Some((acc, desc, row.tax_id))
    } else {
        None
    };
    if !encode_unified_spool_payload(
        record_scratch,
        packed_seq_scratch,
        row.mid,
        hdr_ref,
        row_seq_scratch,
    ) {
        return Ok(Pass2RowEncodeOutcome::SkippedEmpty);
    }
    let _ = PackedRecordSpan::new(0, record_scratch.len())?;
    let encoded_acc_len = usize::from(u16::from_le_bytes([record_scratch[12], record_scratch[13]]));
    let encoded_desc_len =
        usize::from(u16::from_le_bytes([record_scratch[14], record_scratch[15]]));
    Ok(Pass2RowEncodeOutcome::Encoded {
        ascii_len: encoded_acc_len + encoded_desc_len,
    })
}

fn flush_pass2_batch(
    staged_rows: &[Pass2StagedRow],
    staged_bytes: &[u8],
    router: &MidBucketRouter,
    seq_spools: &mut [BucketSeqSpool; ClusterBucketId::COUNT],
    spool_writer: &mut Pass2SpoolWriter,
) -> anyhow::Result<u64> {
    if staged_rows.is_empty() {
        return Ok(0);
    }
    let mut skipped_oversize = 0u64;
    let num_threads = rayon::current_num_threads().max(1);
    if staged_rows.len() < 256 {
        let mut row_seq_scratch = Vec::with_capacity(1024);
        let mut packed_seq_scratch = Vec::with_capacity(512);
        let mut record_scratch = Vec::with_capacity(1024);
        for row in staged_rows {
            let ascii_len = match encode_staged_pass2_row(
                row,
                staged_bytes,
                &mut row_seq_scratch,
                &mut packed_seq_scratch,
                &mut record_scratch,
            )? {
                Pass2RowEncodeOutcome::Encoded { ascii_len } => ascii_len,
                Pass2RowEncodeOutcome::SkippedEmpty => continue,
                Pass2RowEncodeOutcome::SkippedOversize => {
                    skipped_oversize += 1;
                    continue;
                }
            };
            router.for_each_bucket_ordinal(MemberSeqId(row.mid), |bucket, local_ord| {
                record_scratch[0..4].copy_from_slice(&local_ord.to_le_bytes());
                seq_spools[bucket.as_usize()].stage_record_slice(&record_scratch, ascii_len)
            })?;
        }
    } else {
        let chunk_rows = (staged_rows.len() / (num_threads * 2)).clamp(256, PASS2_CHUNK_ROWS);
        let chunk_outputs: Vec<Pass2ChunkBuckets> = staged_rows
            .par_chunks(chunk_rows)
            .map(|chunk| -> anyhow::Result<Pass2ChunkBuckets> {
                let mut out = Pass2ChunkBuckets::new();
                let mut row_seq_scratch = Vec::with_capacity(1024);
                let mut packed_seq_scratch = Vec::with_capacity(512);
                let mut record_scratch = Vec::with_capacity(1024);
                for row in chunk {
                    match encode_staged_pass2_row(
                        row,
                        staged_bytes,
                        &mut row_seq_scratch,
                        &mut packed_seq_scratch,
                        &mut record_scratch,
                    )? {
                        Pass2RowEncodeOutcome::Encoded { .. } => {}
                        Pass2RowEncodeOutcome::SkippedEmpty => continue,
                        Pass2RowEncodeOutcome::SkippedOversize => {
                            out.skipped_oversize += 1;
                            continue;
                        }
                    }
                    router.for_each_bucket_ordinal(MemberSeqId(row.mid), |bucket, local_ord| {
                        let b_idx = bucket.as_usize();
                        record_scratch[0..4].copy_from_slice(&local_ord.to_le_bytes());
                        out.payloads[b_idx].extend_from_slice(&record_scratch);
                        out.rec_counts[b_idx] += 1;
                        Ok(())
                    })?;
                }
                Ok(out)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        for chunk in &chunk_outputs {
            skipped_oversize += chunk.skipped_oversize;
        }
        seq_spools.par_iter_mut().enumerate().try_for_each(
            |(b_idx, spool)| -> anyhow::Result<()> {
                for chunk in &chunk_outputs {
                    spool.stage_batch(&chunk.payloads[b_idx], chunk.rec_counts[b_idx])?;
                }
                Ok(())
            },
        )?;
    }

    if seq_spools.iter().any(BucketSeqSpool::should_flush_frame) {
        let mut io_batch = spool_writer.checkout_batch()?;
        seq_spools
            .par_iter_mut()
            .zip(io_batch.buckets.par_iter_mut())
            .try_for_each(|(spool, out_bucket)| -> anyhow::Result<()> {
                if spool.should_flush_frame() {
                    spool.compress_staging_into_io_bucket(out_bucket)?;
                }
                Ok(())
            })?;
        spool_writer.submit_batch(io_batch)?;
    }
    Ok(skipped_oversize)
}

fn resolve_staged_header_span(
    mid: u32,
    row_byte_start: usize,
    matched_hdr: Option<(u16, u16, Option<pvault_core::types::TaxId>)>,
    orphan_headers: &OrphanHeaderBuilder,
    staged_bytes: &mut Vec<u8>,
) -> anyhow::Result<(bool, u32, u32, u32, u32, Option<pvault_core::types::TaxId>)> {
    if let Some((acc_len, desc_len, tax_id)) = matched_hdr {
        let a_s = u32::try_from(row_byte_start)?;
        let a_e = a_s + u32::from(acc_len);
        let d_s = a_e;
        let d_e = d_s + u32::from(desc_len);
        Ok((true, a_s, a_e, d_s, d_e, tax_id))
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
        Ok((true, a_s, a_e, d_s, d_e, v.tax_id))
    } else {
        Ok((false, 0, 0, 0, 0, None))
    }
}

fn finalize_pass2_spools(
    seq_spools: &mut [BucketSeqSpool; ClusterBucketId::COUNT],
    mut spool_writer: Pass2SpoolWriter,
) -> anyhow::Result<()> {
    let mut final_batch = spool_writer.checkout_batch()?;
    seq_spools
        .par_iter_mut()
        .zip(final_batch.buckets.par_iter_mut())
        .try_for_each(|(spool, out_bucket)| spool.finish_pass2_into_io_bucket(out_bucket))?;
    spool_writer.submit_batch(final_batch)?;
    let spool_files = spool_writer.finish()?;
    for (spool, files) in seq_spools.iter_mut().zip(spool_files) {
        spool.payload_spool = files.payload_spool;
    }
    Ok(())
}

struct RoutedPass2Spools {
    seq_spools: [BucketSeqSpool; ClusterBucketId::COUNT],
    orphan_headers: OrphanHeaderStore,
    skipped_oversize: u64,
}

fn count_oversize_sequences_in_stream(seq_path: &Path) -> anyhow::Result<u64> {
    let mut seq_reader = KeyedRecordStream::open(seq_path)?;
    let mut skipped_oversize = 0u64;
    while let Some((_mid, seq_raw)) = seq_reader.next_record()? {
        if is_oversize_canonical_seq(seq_raw) {
            skipped_oversize += 1;
        }
    }
    Ok(skipped_oversize)
}

fn route_sequences_and_headers_into_buckets(
    header_path: &Path,
    seq_path: &Path,
    spool_dir: &Path,
    router: &MidBucketRouter,
) -> anyhow::Result<RoutedPass2Spools> {
    let pass2_trigger = pvault_storage::config::PvaultResourceConfig::global()
        .ingest
        .pass2_spool_trigger();
    let (tx, rx) = std::sync::mpsc::sync_channel::<anyhow::Result<HeaderStreamBatch>>(8);
    std::thread::scope(|s| -> anyhow::Result<RoutedPass2Spools> {
        s.spawn(move || {
            let tx_owned = tx;
            stream_headers_to_channel_deferred(header_path, &tx_owned);
        });

        let mut hdr_cursor = HeaderStreamCursor::new(rx);
        let mut orphan_headers = OrphanHeaderBuilder::new();
        let mut seq_spools: [BucketSeqSpool; ClusterBucketId::COUNT] =
            core::array::from_fn(BucketSeqSpool::new);
        let mut spool_writer = Pass2SpoolWriter::spawn(spool_dir)?;
        let mut seq_reader = KeyedRecordStream::open(seq_path)?;
        let mut staged_rows = Vec::with_capacity(
            pass2_trigger
                .max_items
                .get()
                .min(PASS2_PARALLEL_BATCH_ROWS * 2),
        );
        let mut staged_bytes =
            Vec::with_capacity(pass2_trigger.max_bytes.as_usize().min(64 * 1024 * 1024));
        let mut skipped_oversize = 0u64;

        while let Some((mid, seq_raw)) = seq_reader.next_record()? {
            let row_byte_start = staged_bytes.len();
            let matched_hdr = hdr_cursor.append_matching_or_stash_into(
                mid,
                &mut staged_bytes,
                |stashed_mid, view| orphan_headers.insert(stashed_mid, view, spool_dir),
            )?;

            if !router.has_ordinal_routing(MemberSeqId(mid)) || seq_raw.is_empty() {
                if is_oversize_canonical_seq(seq_raw) {
                    skipped_oversize += 1;
                }
                staged_bytes.truncate(row_byte_start);
                continue;
            }

            let (has_hdr, acc_start, acc_end, desc_start, desc_end, tax_id) =
                resolve_staged_header_span(
                    mid,
                    row_byte_start,
                    matched_hdr,
                    &orphan_headers,
                    &mut staged_bytes,
                )?;

            let seq_start = u32::try_from(staged_bytes.len())?;
            staged_bytes.extend_from_slice(seq_raw);
            let seq_end = u32::try_from(staged_bytes.len())?;

            staged_rows.push(Pass2StagedRow {
                mid,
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
                skipped_oversize += flush_pass2_batch(
                    &staged_rows,
                    &staged_bytes,
                    router,
                    &mut seq_spools,
                    &mut spool_writer,
                )?;
                staged_rows.clear();
                staged_bytes.clear();
            }
        }

        if !staged_rows.is_empty() {
            skipped_oversize += flush_pass2_batch(
                &staged_rows,
                &staged_bytes,
                router,
                &mut seq_spools,
                &mut spool_writer,
            )?;
            staged_rows.clear();
            staged_bytes.clear();
        }

        finalize_pass2_spools(&mut seq_spools, spool_writer)?;

        hdr_cursor
            .drain_remaining(|rem_mid, view| orphan_headers.insert(rem_mid, view, spool_dir))?;

        Ok(RoutedPass2Spools {
            seq_spools,
            orphan_headers: orphan_headers.finish()?,
            skipped_oversize,
        })
    })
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
    fn spawn(mut reader: pvault_storage::spool::OwnedSpoolReader) -> anyhow::Result<Self> {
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
        if let Some(tables) = self.calibrated_tables() {
            let encoded = encode_cigar_batch_directly_parallel(source, batch, tables)?;
            let count = encoded.len();
            self.submit_encoded_batch(encoded)?;
            return Ok(count);
        }

        let total_in_batch = batch.cluster_cids.len();
        if self.pending_cluster_count() == 0
            && total_in_batch >= VaultWriter::CALIBRATION_MIN_CLUSTERS
        {
            let tables = calibrate_tables_from_cigar_batch_range(
                source,
                batch,
                0,
                VaultWriter::CALIBRATION_MIN_CLUSTERS,
            )?;
            let encoded = encode_cigar_batch_directly_parallel(source, batch, &tables)?;
            let count = encoded.len();
            self.set_calibrated_tables(tables);
            self.submit_encoded_batch(encoded)?;
            return Ok(count);
        }

        let mut cursor = 0usize;
        let mut count = 0usize;

        while !self.has_calibrated_tables() && cursor < total_in_batch {
            let need = VaultWriter::CALIBRATION_MIN_CLUSTERS
                .saturating_sub(self.pending_cluster_count())
                .max(1);
            let split_end = (cursor + need).min(total_in_batch);
            let built =
                build_cigar_batch_range_clusters_from_source(source, batch, cursor, split_end)?;
            for cluster in built.into_iter().flatten() {
                self.add_cluster(cluster)?;
                count += 1;
            }
            if self.pending_cluster_count() >= VaultWriter::CALIBRATION_MIN_CLUSTERS {
                self.flush_pending_now()?;
            }
            cursor = split_end;
        }

        if self.has_calibrated_tables() {
            if self.pending_cluster_count() > 0 {
                self.flush_pending_now()?;
            }
            if cursor < total_in_batch
                && let Some(tables) = self.calibrated_tables()
            {
                let encoded = encode_cigar_batch_range_directly_parallel(
                    source,
                    batch,
                    cursor,
                    total_in_batch,
                    tables,
                )?;
                count += encoded.len();
                self.submit_encoded_batch(encoded)?;
            }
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
        let skipped_oversize = count_oversize_sequences_in_stream(&quartet.seq)?;
        record_quartet_oversize_skipped_summary(skipped_oversize);
        return Ok(0);
    }

    let RoutedPass2Spools {
        seq_spools,
        orphan_headers,
        skipped_oversize,
    } = route_sequences_and_headers_into_buckets(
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
        record_quartet_oversize_skipped_summary(skipped_oversize);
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
    let mut single_batch = CigarClusterBatch::new();
    let mut raw_rows_scratch = Vec::with_capacity(64 * 1024);

    while let Some(PrefetchedBucket {
        aln_spool,
        comp_slab,
    }) = prefetcher.next_bucket()?
    {
        bucket_arena.decompress_and_index_from_slab_parallel(&comp_slab, soft_max_bytes)?;
        // Return `comp_slab` immediately after
        // parallel zstd decompression + in-cache 75-byte header hop so `"pvault-bkt-pre"`
        // can read bucket `b + 1` while the 8 Rayon threads index ordinals and encode clusters for `b`.
        prefetcher.recycle_comp_slab(comp_slab);
        bucket_arena.index_by_ordinal(aln_spool.ordinal_count);
        let bucket_cluster_count = aln_spool.cluster_count;
        if let Some(mut aln_reader) = aln_spool.into_reader()? {
            let source = BatchRecordSource::BucketArena {
                arena: &bucket_arena,
                orphan_headers: &orphan_headers,
            };
            if bucket_cluster_count <= single_batch.max_clusters {
                loop {
                    single_batch.clear();
                    let eof = read_next_bucket_aln_batch_with_scratch(
                        &mut aln_reader,
                        &mut single_batch,
                        &mut raw_rows_scratch,
                    )?;
                    if !single_batch.is_empty() {
                        cluster_count += sink.emit_batch_from_source(&source, &single_batch)?;
                    }
                    if eof {
                        break;
                    }
                }
            } else {
                let batch_reader = BucketAlnBatchReader::spawn(aln_reader)?;
                while let Some(batch) = batch_reader.next_batch()? {
                    cluster_count += sink.emit_batch_from_source(&source, &batch)?;
                    batch_reader.recycle_batch(batch);
                }
            }
        }
    }
    record_quartet_oversize_skipped_summary(skipped_oversize);
    Ok(cluster_count)
}

fn run_direct_ffindex_quartet_into_sink<S: QuartetClusterSink + ?Sized>(
    quartet: &ColabFoldTsvQuartet,
    direct: &DirectFfindexCorpus,
    sink: &mut S,
) -> anyhow::Result<usize> {
    let mut aln_stream = AlnClusterStream::open(&quartet.aln)?;
    let mut batch = CigarClusterBatch::new();
    let source = BatchRecordSource::DirectFfindexMmap { corpus: direct };
    let mut cluster_count = 0usize;
    loop {
        batch.clear();
        let eof = aln_stream.read_next_batch_visiting(&mut batch, Some(direct))?;
        if !batch.is_empty() {
            cluster_count += sink.emit_batch_from_source(&source, &batch)?;
        }
        if eof {
            break;
        }
    }
    batch.clear();
    direct.seq_dir().for_each_entry(|mid, span| {
        if !direct.is_visited(mid)
            && !direct.is_known_oversize(mid)
            && let Some(raw_seq) = direct.raw_seq_slice(span)
        {
            let seq_len = raw_seq
                .iter()
                .filter(|&&b| Residue::from_ascii(b).is_some())
                .count();
            if seq_len > MAX_QUARTET_SEQ_LEN {
                direct.record_oversize_once(mid);
            } else if seq_len > 0 {
                batch.push_singleton_identity(mid, seq_len);
                if batch.should_flush() {
                    cluster_count += sink.emit_batch_from_source(&source, &batch)?;
                    batch.clear();
                }
            }
        }
        Ok(())
    })?;
    if !batch.is_empty() {
        cluster_count += sink.emit_batch_from_source(&source, &batch)?;
        batch.clear();
    }
    direct.record_inline_input_artifacts();
    record_quartet_oversize_skipped_summary(direct.skipped_oversize_count());
    Ok(cluster_count)
}

fn run_in_memory_quartet_into_sink<S: QuartetClusterSink + ?Sized>(
    quartet: &ColabFoldTsvQuartet,
    in_mem: &InMemoryQuartetCorpus,
    sink: &mut S,
) -> anyhow::Result<usize> {
    let mut aln_stream = AlnClusterStream::open(&quartet.aln)?;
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
        let eof = aln_stream.read_next_batch(&mut batch)?;
        if !batch.is_empty() {
            cluster_count += sink.emit_batch_from_source(&source, &batch)?;
        }
        if eof {
            break;
        }
    }
    record_quartet_oversize_skipped_summary(in_mem.skipped_oversize);
    Ok(cluster_count)
}

pub(crate) fn parse_colabfold_tsv_quartet_into_sink_with_limits<S: QuartetClusterSink + ?Sized>(
    quartet: &ColabFoldTsvQuartet,
    spool_dir: &Path,
    limits: QuartetCorpusLimits,
    sink: &mut S,
) -> anyhow::Result<usize> {
    if !pvault_storage::spool::evict_consumed_source_files_enabled() {
        if let ColabFoldQuartetLayout::ExprofileFfindex {
            header_data,
            header_index,
            seq_data,
            seq_index,
            ..
        } = quartet.layout()
        {
            if let Some(direct) = DirectFfindexCorpus::try_open(
                &header_data,
                &header_index,
                &seq_data,
                &seq_index,
                limits,
            )? {
                return run_direct_ffindex_quartet_into_sink(quartet, &direct, sink);
            }
        } else if let Some(in_mem) =
            InMemoryQuartetCorpus::try_load(&quartet.header, &quartet.seq, limits)?
        {
            return run_in_memory_quartet_into_sink(quartet, &in_mem, sink);
        }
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
    writer.set_entity_kind(pvault_core::types::VaultEntityKind::FullLengthProtein);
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
        assert_eq!(compute_arena_prefix_shift(0, ARENA_PREFIX_BUCKETS), 0);
        assert_eq!(
            compute_arena_prefix_shift(238_429_350, ARENA_PREFIX_BUCKETS),
            12
        );
        assert_eq!(
            compute_arena_prefix_shift(536_870_911, ARENA_PREFIX_BUCKETS),
            13
        );
        // 536,870,912 and colabfold_envdb_202108 (738.69M) shift by 14 bits -> < 65,536 buckets
        assert_eq!(
            compute_arena_prefix_shift(536_870_912, ARENA_PREFIX_BUCKETS),
            14
        );
        assert_eq!(
            compute_arena_prefix_shift(738_695_000, ARENA_PREFIX_BUCKETS),
            14
        );
        assert!(
            arena_prefix_idx(MemberSeqId(738_695_000), 14, ARENA_PREFIX_BUCKETS)
                < ARENA_PREFIX_BUCKETS - 1
        );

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
        // <= 256 slots uses direct L1d binary search without allocating prefix_offsets
        assert!(arena.prefix_offsets.is_empty());
        for &m in &mids {
            let slice = arena.get_raw_record(MemberSeqId(m)).unwrap();
            assert_eq!(slice, &m.to_le_bytes());
        }
        assert!(arena.get_raw_record(MemberSeqId(738_695_001)).is_none());
    }

    #[test]
    fn test_staggered_contiguous_lz4_async_spool_and_parallel_decode_bijection() {
        let dir = tempfile::tempdir().unwrap();
        // Verify uniform 1 MiB unstaggered initial thresholds across bucket 0..64
        let spool0 = BucketSeqSpool::new(0);
        let spool63 = BucketSeqSpool::new(63);
        assert_eq!(spool0.next_flush_target_bytes, BUCKET_BLOCK_TARGET_BYTES);
        assert_eq!(spool63.next_flush_target_bytes, BUCKET_BLOCK_TARGET_BYTES);
        assert!(!spool0.should_flush_frame());

        let mut spool = BucketSeqSpool::new(0);
        let mut spool_writer = Pass2SpoolWriter::spawn(dir.path()).unwrap();
        let mut record_scratch = Vec::new();
        let mut packed_seq_scratch = Vec::new();
        let seq: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();

        // Write 16,000 records across 4 batches (~2.2 MiB uncompressed) exceeding
        // BUCKET_BLOCK_TARGET_BYTES (1 MiB) to produce multiple 3-way columnar zstd -1 frames.
        for batch_idx in 0u32..4 {
            let mut batch_payload = Vec::new();
            let base_i = batch_idx * 4_000;
            for offset_i in 0u32..4_000 {
                let i = base_i + offset_i;
                let acc = format!("UniRef100_A0A{i:05}_ECOLI/10-50");
                let desc = format!(
                    "Cluster: Kinase {i} n=1 Tax=Escherichia coli TaxID=562 RepID=A0A{i:05}_ECOLI"
                );
                assert!(encode_unified_spool_payload(
                    &mut record_scratch,
                    &mut packed_seq_scratch,
                    i,
                    Some((acc.as_bytes(), desc.as_bytes(), None)),
                    &seq,
                ));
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
            "Expected multiple 3-way columnar zstd frames, got {}",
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
            assert_arena_record_matches(&arena, i, &seq, &mut decoded_seq);
        }

        // Verify direct O(1) ordinal indexing (`index_by_ordinal`) matches binary-searched `get_raw_record`
        arena.index_by_ordinal(16_000);
        for i in [0u32, 17, 7999, 8000, 12345, 15999] {
            assert_arena_record_matches(&arena, i, &seq, &mut decoded_seq);
        }
        assert!(arena.get_raw_record(MemberSeqId(16_000)).is_none());
    }

    fn assert_arena_record_matches(
        arena: &BucketRecordArena,
        i: u32,
        expected_seq: &[Residue],
        decoded_seq: &mut Vec<Residue>,
    ) {
        let raw = arena.get_raw_record(MemberSeqId(i)).unwrap();
        let decoded_full =
            super::super::quartet_types::decode_unified_spool_record_full(raw, decoded_seq)
                .unwrap();
        let view = decoded_full.header.unwrap();
        let expected_acc = format!("UniRef100_A0A{i:05}_ECOLI/10-50");
        let expected_desc =
            format!("Cluster: Kinase {i} n=1 Tax=Escherichia coli TaxID=562 RepID=A0A{i:05}_ECOLI");
        assert_eq!(decoded_full.orig_mid, MemberSeqId(i));
        assert_eq!(view.accession, expected_acc);
        assert_eq!(view.description, expected_desc);
        assert_eq!(view.tax_id, pvault_core::types::TaxId::new(562));
        assert_eq!(decoded_seq.as_slice(), expected_seq);
        assert_eq!(
            view.pre_meta.expect("pre_meta must be populated in Pass 2"),
            pvault_storage::metadata::PreDecomposedMemberMeta::from_member(
                &expected_acc,
                &expected_desc,
                view.tax_id,
            )
        );
        assert_eq!(
            decoded_full.full_biophys,
            pvault_core::types::RawSeqBiophys::from_polypeptide(
                pvault_core::types::PolypeptideSlice::full_length(expected_seq)
            )
        );
    }

    #[test]
    fn test_corrupt_lz4_frame_header_and_decompress_fail_closed() {
        // Header claims comp_len = 100 inside a 20-byte buffer -> must fail closed
        let hdr = SpoolFrameHeader {
            uncomp_len: 128,
            comp_len: 100,
            rec_count: 1,
            meta_len: u32::try_from(UNIFIED_SPOOL_RECORD_PREFIX_BYTES).unwrap(),
            ascii_len: 10,
        };
        let mut slab = CompressedBucketSlab {
            raw_bytes: hdr.to_le_bytes().to_vec(),
            frames: Vec::new(),
            uncomp_total_bytes: 0,
            total_records: 0,
        };
        assert!(slab.parse_frame_index(128, 1, 1).is_err());

        // Valid 20-byte header bounds but invalid zstd payload -> must fail closed during parallel decode
        let bad_hdr = SpoolFrameHeader {
            uncomp_len: 128,
            comp_len: 4,
            rec_count: 1,
            meta_len: u32::try_from(UNIFIED_SPOOL_RECORD_PREFIX_BYTES).unwrap(),
            ascii_len: 10,
        };
        let mut raw_bytes = Vec::with_capacity(24);
        raw_bytes.extend_from_slice(&bad_hdr.to_le_bytes());
        raw_bytes.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        let mut bad_slab = CompressedBucketSlab {
            raw_bytes,
            frames: Vec::new(),
            uncomp_total_bytes: 0,
            total_records: 0,
        };
        bad_slab.parse_frame_index(128, 1, 1).unwrap();
        let mut arena = BucketRecordArena::with_capacity(128, 1);
        assert!(
            arena
                .decompress_and_index_from_slab_parallel(&bad_slab, usize::MAX)
                .is_err()
        );
    }

    fn write_synthetic_envdb_quartet(
        p: &Path,
        num_clusters: u32,
        members_per_cluster: u32,
    ) -> ColabFoldTsvQuartet {
        let mut seq_data = Vec::new();
        let mut seq_idx = Vec::new();
        let mut hdr_data = Vec::new();
        let mut hdr_idx = Vec::new();
        let mut aln_data = Vec::new();
        let mut aln_idx = Vec::new();
        let base_aa = b"ACDEFGHIKLMNPQRSTVWY";
        let total_seqs = num_clusters * members_per_cluster;

        for mid in 0..total_seqs {
            let s_off = seq_data.len();
            let seq_len = 80 + ((mid % 7) as usize) * 5;
            for pos in 0..seq_len {
                seq_data.push(base_aa[(pos + (mid as usize)) % 20]);
            }
            if mid % 11 == 0 {
                seq_data.push(b'*');
            }
            seq_data.extend_from_slice(b"\n\0");
            seq_idx.extend_from_slice(
                format!("{mid}\t{s_off}\t{}\n", seq_data.len() - s_off).as_bytes(),
            );
            let h_off = hdr_data.len();
            hdr_data.extend_from_slice(
                format!("MGYP00{mid:08} synthetic metagenomic protein {mid} TaxID=562\n\0")
                    .as_bytes(),
            );
            hdr_idx.extend_from_slice(
                format!("{mid}\t{h_off}\t{}\n", hdr_data.len() - h_off).as_bytes(),
            );
        }
        for cid in 0..num_clusters {
            let a_off = aln_data.len();
            let c_mid = cid * members_per_cluster;
            let c_len = 80 + ((c_mid % 7) as usize) * 5;
            aln_data.extend_from_slice(
                format!(
                    "{c_mid}\t250\t1.00\t0.00E+00\t0\t{}\t{c_len}\t0\t{}\t{c_len}\t{c_len}M\n",
                    c_len - 1,
                    c_len - 1
                )
                .as_bytes(),
            );
            for m_off in 1..members_per_cluster {
                let m_mid = c_mid + m_off;
                let m_len = 80 + ((m_mid % 7) as usize) * 5;
                let overlap = c_len.min(m_len);
                aln_data.extend_from_slice(
                    format!(
                        "{m_mid}\t180\t0.85\t1.00E-30\t0\t{}\t{c_len}\t0\t{}\t{m_len}\t{overlap}M\n",
                        overlap - 1,
                        overlap - 1
                    )
                    .as_bytes(),
                );
            }
            aln_data.push(0);
            aln_idx.extend_from_slice(
                format!("{cid}\t{a_off}\t{}\n", aln_data.len() - a_off).as_bytes(),
            );
        }
        std::fs::write(p.join("colabfold_envdb_2023_seq"), &seq_data).unwrap();
        std::fs::write(p.join("colabfold_envdb_2023_seq.index"), &seq_idx).unwrap();
        std::fs::write(p.join("colabfold_envdb_2023_seq_h"), &hdr_data).unwrap();
        std::fs::write(p.join("colabfold_envdb_2023_seq_h.index"), &hdr_idx).unwrap();
        std::fs::write(p.join("colabfold_envdb_2023_aln"), &aln_data).unwrap();
        std::fs::write(p.join("colabfold_envdb_2023_aln.index"), &aln_idx).unwrap();
        ColabFoldTsvQuartet {
            header: p.join("colabfold_envdb_2023_seq_h"),
            aln: p.join("colabfold_envdb_2023_aln"),
            seq: p.join("colabfold_envdb_2023_seq"),
        }
    }

    #[test]
    fn test_bucketed_pass1_to_pass3_matches_direct_ffindex_on_synthetic_quartet() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        let num_clusters = 300u32;
        let members_per_cluster = 4u32;
        let total_seqs = num_clusters * members_per_cluster;
        let quartet = write_synthetic_envdb_quartet(p, num_clusters, members_per_cluster);

        let spooled_vault = p.join("spooled.pvault");
        let mut writer_spooled =
            VaultWriter::new(pvault_core::types::TopologyMode::Monolithic).with_spool_dir(p);
        let spooled_clusters = parse_colabfold_tsv_quartet_into_writer_with_limits(
            &quartet,
            p,
            QuartetCorpusLimits {
                max_in_memory_arena_bytes: 0,
                max_dense_mem_id: 0,
            },
            &mut writer_spooled,
        )
        .unwrap();
        assert_eq!(spooled_clusters, num_clusters as usize);
        assert!(pvault_storage::spool::has_recorded_input_artifact(
            &quartet.aln
        ));
        assert!(pvault_storage::spool::has_recorded_input_artifact(
            &quartet.seq
        ));
        assert!(pvault_storage::spool::has_recorded_input_artifact(
            &quartet.header
        ));
        writer_spooled.finish(&spooled_vault).unwrap();

        let direct_vault = p.join("direct.pvault");
        let mut writer_direct =
            VaultWriter::new(pvault_core::types::TopologyMode::Monolithic).with_spool_dir(p);
        let direct_clusters = parse_colabfold_tsv_quartet_into_writer_with_limits(
            &quartet,
            p,
            QuartetCorpusLimits::default(),
            &mut writer_direct,
        )
        .unwrap();
        assert_eq!(direct_clusters, num_clusters as usize);
        assert!(pvault_storage::spool::has_recorded_input_artifact(
            &quartet.aln
        ));
        assert!(pvault_storage::spool::has_recorded_input_artifact(
            &quartet.seq
        ));
        assert!(pvault_storage::spool::has_recorded_input_artifact(
            &quartet.header
        ));
        writer_direct.finish(&direct_vault).unwrap();

        let reader_spooled = pvault_storage::reader::VaultReader::open(
            pvault_storage::backend::LocalMmapStorage::open(&spooled_vault).unwrap(),
        )
        .unwrap();
        let reader_direct = pvault_storage::reader::VaultReader::open(
            pvault_storage::backend::LocalMmapStorage::open(&direct_vault).unwrap(),
        )
        .unwrap();
        let hdr_spooled = reader_spooled.index_view().header();
        let hdr_direct = reader_direct.index_view().header();
        assert_eq!(hdr_spooled.num_clusters, u64::from(num_clusters));
        assert_eq!(hdr_spooled.num_seqs, u64::from(total_seqs));
        assert_eq!(hdr_spooled.dataset_uuid, hdr_direct.dataset_uuid);

        verify_evict_source_on_synthetic_quartet(
            num_clusters,
            members_per_cluster,
            hdr_spooled.dataset_uuid,
        );
    }

    struct ResetEvictGuard;
    impl Drop for ResetEvictGuard {
        fn drop(&mut self) {
            pvault_storage::spool::set_evict_consumed_source_files(false);
        }
    }

    fn verify_evict_source_on_synthetic_quartet(
        num_clusters: u32,
        members_per_cluster: u32,
        expected_dataset_uuid: [u8; 16],
    ) {
        let evict_dir = tempfile::tempdir().unwrap();
        let ep = evict_dir.path();
        let evict_quartet = write_synthetic_envdb_quartet(ep, num_clusters, members_per_cluster);
        let orig_seq_len = std::fs::metadata(&evict_quartet.seq).unwrap().len();
        let orig_hdr_len = std::fs::metadata(&evict_quartet.header).unwrap().len();
        let orig_aln_len = std::fs::metadata(&evict_quartet.aln).unwrap().len();
        assert!(orig_seq_len > 0 && orig_hdr_len > 0 && orig_aln_len > 0);

        pvault_storage::spool::set_evict_consumed_source_files(true);
        let guard = ResetEvictGuard;

        let evict_vault = ep.join("evicted.pvault");
        let mut writer_evict =
            VaultWriter::new(pvault_core::types::TopologyMode::Monolithic).with_spool_dir(ep);
        let evict_clusters = parse_colabfold_tsv_quartet_into_writer_with_limits(
            &evict_quartet,
            ep,
            QuartetCorpusLimits::default(),
            &mut writer_evict,
        )
        .unwrap();
        drop(guard);
        assert_eq!(evict_clusters, num_clusters as usize);

        for f in [
            "colabfold_envdb_2023_seq",
            "colabfold_envdb_2023_seq.index",
            "colabfold_envdb_2023_seq_h",
            "colabfold_envdb_2023_seq_h.index",
            "colabfold_envdb_2023_aln",
            "colabfold_envdb_2023_aln.index",
        ] {
            let meta = std::fs::metadata(ep.join(f)).unwrap();
            assert_eq!(meta.len(), 0, "expected {f} to be truncated to 0 bytes");
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::fs::MetadataExt;
                assert_eq!(meta.blocks(), 0, "expected {f} to have 0 physical blocks");
            }
        }

        let seq_art = pvault_storage::spool::lookup_or_hash_input_artifact(&evict_quartet.seq);
        let hdr_art = pvault_storage::spool::lookup_or_hash_input_artifact(&evict_quartet.header);
        let aln_art = pvault_storage::spool::lookup_or_hash_input_artifact(&evict_quartet.aln);
        assert_eq!(seq_art.byte_len.get(), orig_seq_len);
        assert_eq!(hdr_art.byte_len.get(), orig_hdr_len);
        assert_eq!(aln_art.byte_len.get(), orig_aln_len);
        assert!(seq_art.sha256.is_some() && hdr_art.sha256.is_some() && aln_art.sha256.is_some());

        writer_evict.finish(&evict_vault).unwrap();
        let reader_evict = pvault_storage::reader::VaultReader::open(
            pvault_storage::backend::LocalMmapStorage::open(&evict_vault).unwrap(),
        )
        .unwrap();
        let hdr_evict = reader_evict.index_view().header();
        assert_eq!(hdr_evict.dataset_uuid, expected_dataset_uuid);
    }
}
