//! Pass 1 & Pass 2 128-Bucket Alignment and Columnar Sequence/Header Disk Spooling
//! (`pvault_ingest::a3m_ingest::quartet_spool::disk_spool`).

use super::super::aln_stream::AlnClusterStream;
use super::super::bucket_arena::{
    CompressedBucketSlab, SPOOL_FRAME_HEADER_BYTES, SpoolFrameHeader,
};
use super::super::cigar_batch::{CigarClusterBatch, CompactCigarRow};
use super::super::orphan_headers::{
    HeaderStreamBatch, HeaderStreamCursor, OrphanHeaderBuilder, OrphanHeaderStore,
    stream_headers_to_channel_deferred,
};
use super::super::quartet_types::{
    self, KeyedRecordStream, MAX_QUARTET_SEQ_LEN, MemberSeqId, PackedRecordSpan,
    UNIFIED_SPOOL_RECORD_PREFIX_BYTES, encode_unified_spool_payload,
};
use super::router::{ClusterBucketId, MidBucketRouter};
use pvault_core::types::Residue;
use rayon::prelude::*;
use std::io::Write;
use std::path::Path;

/// Sequential binary alignment spool for one of the 128 cluster buckets.
pub(super) struct BucketAlnSpool {
    spool: Option<pvault_storage::spool::BufTempFile>,
    pub(super) cluster_count: usize,
    pub(super) ordinal_count: usize,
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

    pub(super) fn into_reader(
        self,
    ) -> anyhow::Result<Option<pvault_storage::spool::OwnedSpoolReader>> {
        let Some(spool) = self.spool else {
            return Ok(None);
        };
        Ok(Some(spool.into_reader()?))
    }
}

/// Target uncompressed block size (`512 KiB`) per bucket before parallel `zstd -1` 3-way columnar
/// block compression ($128 \times 512\text{ KiB} = 64\text{ MiB}$ max total uncompressed staging
/// across all 128 buckets).
pub(super) const BUCKET_BLOCK_TARGET_BYTES: usize = 512 * 1024;

/// Per-bucket compressed `LZ4` frame buffer shipped to [`Pass2SpoolWriter`] (`0` `slot_spool` files).
#[derive(Default)]
pub(super) struct Pass2IoBucketBuf {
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
pub(super) struct Pass2IoBatch {
    pub(super) buckets: [Pass2IoBucketBuf; ClusterBucketId::COUNT],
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
pub(super) struct BucketSpoolFiles {
    pub(super) payload_spool: Option<pvault_storage::spool::BufTempFile>,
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
pub(super) struct Pass2SpoolWriter {
    work_tx: Option<std::sync::mpsc::SyncSender<Pass2IoBatch>>,
    free_rx: Option<std::sync::mpsc::Receiver<Pass2IoBatch>>,
    handle:
        Option<std::thread::JoinHandle<anyhow::Result<[BucketSpoolFiles; ClusterBucketId::COUNT]>>>,
}

impl Pass2SpoolWriter {
    pub(super) fn spawn(spool_dir: &Path) -> anyhow::Result<Self> {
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

    pub(super) fn checkout_batch(&mut self) -> anyhow::Result<Pass2IoBatch> {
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

    pub(super) fn submit_batch(&mut self, batch: Pass2IoBatch) -> anyhow::Result<()> {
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

    pub(super) fn finish(mut self) -> anyhow::Result<[BucketSpoolFiles; ClusterBucketId::COUNT]> {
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
pub(super) struct BucketSeqSpool {
    pub(super) payload_spool: Option<pvault_storage::spool::BufTempFile>,
    staging_meta: Vec<u8>,
    staging_ascii: Vec<u8>,
    staging_seqs: Vec<u8>,
    staging_rec_count: usize,
    pub(super) next_flush_target_bytes: usize,
    pub(super) record_count: usize,
    pub(super) payload_bytes: usize,
    pub(super) comp_payload_bytes: usize,
    pub(super) frame_count: usize,
}

impl BucketSeqSpool {
    pub(super) const fn new(_bucket_idx: usize) -> Self {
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
    pub(super) const fn should_flush_frame(&self) -> bool {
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
            let hdr = quartet_types::inspect_unified_spool_record_header(rem)?;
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
    pub(super) fn write_batch(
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

    pub(super) fn finish_pass2_into_io_bucket(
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
    pub(super) fn read_into_compressed_slab(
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

pub(super) fn partition_aln_into_buckets(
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
    pub(super) skipped_oversize: u64,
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
        if row_seq_scratch.contains(&Residue::X) {
            let acc_str = simdutf8::basic::from_utf8(acc).unwrap_or("");
            let desc_str = simdutf8::basic::from_utf8(desc).unwrap_or("");
            super::super::restore_special_residues_from_global_ref(
                acc_str,
                desc_str,
                row_seq_scratch,
            );
        }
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

pub(super) struct RoutedPass2Spools {
    pub(super) seq_spools: [BucketSeqSpool; ClusterBucketId::COUNT],
    pub(super) orphan_headers: OrphanHeaderStore,
    pub(super) skipped_oversize: u64,
}

pub(super) fn count_oversize_sequences_in_stream(seq_path: &Path) -> anyhow::Result<u64> {
    let mut seq_reader = KeyedRecordStream::open(seq_path)?;
    let mut skipped_oversize = 0u64;
    while let Some((_mid, seq_raw)) = seq_reader.next_record()? {
        if is_oversize_canonical_seq(seq_raw) {
            skipped_oversize += 1;
        }
    }
    Ok(skipped_oversize)
}

pub(super) fn route_sequences_and_headers_into_buckets(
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
