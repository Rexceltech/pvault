//! Pass 3 Bucket Prefetching, Sink Abstraction & Public Quartet Entrypoints
//! (`pvault_ingest::a3m_ingest::quartet_spool::pipeline`).

use super::super::aln_stream::{AlnClusterStream, read_next_bucket_aln_batch_with_scratch};
use super::super::bucket_arena::{BucketRecordArena, CompressedBucketSlab};
use super::super::cigar_batch::CigarClusterBatch;
use super::super::cigar_encode::{
    build_cigar_batch_clusters_from_source, build_cigar_batch_range_clusters_from_source,
    calibrate_tables_from_cigar_batch_range, encode_cigar_batch_directly_parallel,
    encode_cigar_batch_range_directly_parallel,
};
use super::super::quartet_types::{
    ColabFoldQuartetLayout, ColabFoldTsvQuartet, MAX_QUARTET_SEQ_LEN, QuartetCorpusLimits,
    record_quartet_oversize_skipped_summary, resolve_writable_spool_dir,
};
use super::super::record_source::{BatchRecordSource, DirectFfindexCorpus, InMemoryQuartetCorpus};
use super::disk_spool::{
    BucketAlnSpool, BucketSeqSpool, RoutedPass2Spools, count_oversize_sequences_in_stream,
    partition_aln_into_buckets, route_sequences_and_headers_into_buckets,
};
use crate::stockholm::IngestCluster;
use pvault_core::types::Residue;
use pvault_storage::writer::{CuratedSignalPeptideMode, VaultWriter};
use std::path::Path;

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
    fn curated_signal_peptide_mode(&self) -> CuratedSignalPeptideMode {
        CuratedSignalPeptideMode::Disabled
    }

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
    fn curated_signal_peptide_mode(&self) -> CuratedSignalPeptideMode {
        self.curated_signal_peptide_mode()
    }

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
                curated_sp_mode: sink.curated_signal_peptide_mode(),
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
    let source = BatchRecordSource::DirectFfindexMmap {
        corpus: direct,
        curated_sp_mode: sink.curated_signal_peptide_mode(),
    };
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
        curated_sp_mode: sink.curated_signal_peptide_mode(),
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
