//! Atomic Dual-Mode `.pvault` v1.1 Container Writer (`pvault_storage::writer`).

mod commit_pipe;
mod parallel_encode;
pub mod sinks;

pub use parallel_encode::{
    EncodedCluster, EncodedMemberMetaRecord, hash_family_accession, partition_work_balanced_stripes,
};

use self::commit_pipe::{BackgroundCommitPipe, CommitBatchJob, CommitSinkState};
use self::parallel_encode::encode_clusters_parallel;
use self::sinks::{
    AssembledClusterSections, BiophysIndexSink, CentroidArenaSink, ClusterDirSink, SeqDirSink,
};
use crate::format::{
    HEADER_PAGE_BYTES, PAGE_ALIGN, PVAULT_MAGIC, RawFooter, RawHeader, compute_header_crc32c,
    pvpack_companion_path,
};
use crate::metadata::{HeaderPageCodec, MetadataSectionOutput, StreamingMetadataBuilder};
use crate::spool::{
    SectionPayload, StagingTargetGuard, preallocate_file, staging_path, write_zero_padding,
};
use crate::stockholm::IngestCluster;
use crate::syncmer_index::SyncmerIndexSink;
use pvault_codec::tables::{CorpusTrainer, FrozenStaticCdfTables};
use pvault_core::types::{
    BiologicalContentAccumulator, BiologicalContentDigest, DatasetProvenance, DualBatchTrigger,
    PROVENANCE_BLOCK_OFFSET, RawClusterMeta, RawProvenanceBlock, RawSectionDescriptor, SectionKind,
    ShardId, TopologyMode, expected_biophys_index_byte_len, expected_seq_dir_byte_len,
};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const CALIBRATION_MIN_CLUSTERS: usize = 512;
const ENCODE_BATCH_CLUSTERS: usize = 8_192;
const CLUSTER_DIR_SPOOL_THRESHOLD: usize = 65_536; // 65,536 clusters = 2 MiB
const CENTROID_SPOOL_THRESHOLD_BYTES: usize = 16 * 1024 * 1024; // 16 MiB

#[inline]
const fn align_up_u64(val: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (val + align - 1) & !(align - 1)
}

/// Pre-computed offset, byte length, and CRC32C for Section 7 (`DeltaArena`)
/// embedded inside a Monolithic `.pvault` file.
#[derive(Copy, Clone, Debug)]
struct MonolithicSectionDescriptor {
    offset: u64,
    byte_len: u64,
    crc32c: u32,
}

struct PinnedIndexSections<'a> {
    tables: &'a FrozenStaticCdfTables,
    prov_block: &'a RawProvenanceBlock,
    num_seqs: u64,
    num_clusters: u64,
    total_residues: u64,
    cluster_dir: SectionPayload<'a>,
    seq_dir: SectionPayload<'a>,
    centroid_arena: SectionPayload<'a>,
    metadata_arena: SectionPayload<'a>,
    syncmer_index: SectionPayload<'a>,
    biophys_index: SectionPayload<'a>,
    monolithic_delta_desc: MonolithicSectionDescriptor,
}

struct FinalizeWriteContext<'a> {
    tables: &'a FrozenStaticCdfTables,
    prov_block: &'a RawProvenanceBlock,
    num_seqs: usize,
    metadata_section: &'a MetadataSectionOutput,
    spool_dir: Option<&'a Path>,
}

/// Builder / writer for 7-section `.pvault` v1.1 archives.
pub struct VaultWriter {
    header_codec: HeaderPageCodec,
    spool_dir: Option<PathBuf>,
    cluster_dir_spool_threshold: usize,
    centroid_spool_threshold_bytes: usize,
    encode_batch: DualBatchTrigger,
    encode_batch_max_seqs: usize,
    pending_clusters: Vec<IngestCluster>,
    pending_seqs: usize,
    pending_residues: u64,
    pending_raw_bytes: u64,
    tables: Option<FrozenStaticCdfTables>,
    sink_state: Option<CommitSinkState>,
    commit_pipe: Option<BackgroundCommitPipe>,
    provenance: Option<DatasetProvenance>,
    bio_accumulator: BiologicalContentAccumulator,
    ingested_clusters: u64,
    ingested_seqs: u64,
    ingested_residues: u64,
}

impl VaultWriter {
    #[must_use]
    pub fn new(_topology: TopologyMode) -> Self {
        let cfg = &crate::config::PvaultResourceConfig::global().ingest;
        let encode_batch = cfg.writer_encode_trigger();
        let encode_batch_max_seqs = cfg.writer_encode_batch_max_seqs.get().get();
        Self {
            header_codec: HeaderPageCodec::Lz4,
            spool_dir: None,
            cluster_dir_spool_threshold: CLUSTER_DIR_SPOOL_THRESHOLD,
            centroid_spool_threshold_bytes: CENTROID_SPOOL_THRESHOLD_BYTES,
            encode_batch,
            encode_batch_max_seqs,
            pending_clusters: Vec::with_capacity(
                encode_batch.max_items.get().min(ENCODE_BATCH_CLUSTERS),
            ),
            pending_seqs: 0,
            pending_residues: 0,
            pending_raw_bytes: 0,
            tables: None,
            sink_state: Some(CommitSinkState {
                spool_dir: None,
                cluster_dir_spool_threshold: CLUSTER_DIR_SPOOL_THRESHOLD,
                centroid_spool_threshold_bytes: CENTROID_SPOOL_THRESHOLD_BYTES,
                assembled: AssembledClusterSections::new(),
                family_map: HashMap::new(),
                current_seq_id: 0,
            }),
            commit_pipe: None,
            provenance: None,
            bio_accumulator: BiologicalContentAccumulator::new(),
            ingested_clusters: 0,
            ingested_seqs: 0,
            ingested_residues: 0,
        }
    }

    #[must_use]
    pub const fn with_header_codec(mut self, codec: HeaderPageCodec) -> Self {
        self.header_codec = codec;
        if let Some(ref mut st) = self.sink_state {
            st.assembled.meta_builder.set_page_codec(codec);
        }
        self
    }

    #[must_use]
    pub fn with_provenance(mut self, provenance: DatasetProvenance) -> Self {
        self.provenance = Some(provenance);
        self
    }

    pub fn set_provenance(&mut self, provenance: DatasetProvenance) {
        self.provenance = Some(provenance);
    }

    #[inline]
    pub const fn provenance_mut(&mut self) -> &mut Option<DatasetProvenance> {
        &mut self.provenance
    }

    #[inline]
    #[must_use]
    pub const fn biological_content_digest(&self) -> Option<BiologicalContentDigest> {
        self.bio_accumulator.finalize()
    }

    /// Returns the total number of clusters encoded or staged in this writer.
    #[inline]
    #[must_use]
    pub const fn total_ingested_clusters(&self) -> u64 {
        self.ingested_clusters + (self.pending_clusters.len() as u64)
    }

    /// Returns the total number of member sequences encoded or staged in this writer.
    #[inline]
    #[must_use]
    pub const fn total_ingested_seqs(&self) -> u64 {
        self.ingested_seqs + (self.pending_seqs as u64)
    }

    /// Returns the total number of amino acid residues encoded or staged in this writer.
    #[inline]
    #[must_use]
    pub const fn total_ingested_residues(&self) -> u64 {
        self.ingested_residues.saturating_add(self.pending_residues)
    }

    #[inline]
    #[must_use]
    pub const fn has_calibrated_tables(&self) -> bool {
        self.tables.is_some()
    }

    #[inline]
    #[must_use]
    pub const fn calibrated_tables(&self) -> Option<&FrozenStaticCdfTables> {
        self.tables.as_ref()
    }

    #[inline]
    #[must_use]
    pub fn spool_dir_path(&self) -> Option<&Path> {
        self.spool_dir.as_deref()
    }

    pub fn flush_pending_now(&mut self) -> anyhow::Result<()> {
        self.flush_pending_clusters()
    }

    /// Configures a directory on disk where Section 1 (`Cluster Directory`), Section 2 (`Sequence Directory`),
    /// Section 3 (`CentroidArena`), Section 4 (`MetadataIndex`), and Section 5 (`DeltaArena`) payloads are
    /// spooled during ingestion so RAM stays $O(1)$ in sequence and cluster count.
    #[must_use]
    pub fn with_spool_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        let dir = dir.into();
        if let Some(ref mut st) = self.sink_state {
            st.assembled.meta_builder.set_spool_dir(dir.clone());
            st.spool_dir = Some(dir.clone());
        }
        self.spool_dir = Some(dir);
        self
    }

    /// Overrides the Section 1 and Section 3 spooling thresholds (`cluster_dir_spool_threshold` and
    /// `centroid_spool_threshold_bytes`), allowing deterministic unit tests of spooled `ClusterDirSink`
    /// and `CentroidArenaSink` paths without generating `65,536+` clusters.
    #[must_use]
    pub fn with_spool_thresholds(
        mut self,
        dir: impl Into<PathBuf>,
        cluster_dir_spool_threshold: usize,
        centroid_spool_threshold_bytes: usize,
    ) -> Self {
        let dir = dir.into();
        let c_thresh = cluster_dir_spool_threshold.max(1);
        let cent_thresh = centroid_spool_threshold_bytes.max(1);
        if let Some(ref mut st) = self.sink_state {
            st.assembled.meta_builder.set_spool_dir(dir.clone());
            st.spool_dir = Some(dir.clone());
            st.cluster_dir_spool_threshold = c_thresh;
            st.centroid_spool_threshold_bytes = cent_thresh;
        }
        self.spool_dir = Some(dir);
        self.cluster_dir_spool_threshold = c_thresh;
        self.centroid_spool_threshold_bytes = cent_thresh;
        self
    }

    /// Overrides the encode batch trigger thresholds, allowing unit/integration tests to trigger
    /// `FrozenStaticCdfTables` calibration and fused Pass 3 encoding on smaller synthetic datasets.
    #[must_use]
    pub const fn with_encode_batch_limits(
        mut self,
        encode_batch: DualBatchTrigger,
        encode_batch_max_seqs: usize,
    ) -> Self {
        self.encode_batch = encode_batch;
        self.encode_batch_max_seqs = encode_batch_max_seqs;
        self
    }

    /// Appends a cluster to the writer, flushing any full batch in parallel across Rayon worker threads
    /// and propagating I/O or encoding errors immediately.
    pub fn add_cluster(&mut self, cluster: IngestCluster) -> anyhow::Result<()> {
        let cluster_bytes = cluster.estimated_byte_footprint();
        let cluster_residues: u64 = cluster.members.iter().map(|m| u64::from(m.seq_len)).sum();
        self.pending_seqs += cluster.members.len();
        self.pending_residues = self.pending_residues.saturating_add(cluster_residues);
        self.pending_raw_bytes = self.pending_raw_bytes.saturating_add(cluster_bytes);
        self.pending_clusters.push(cluster);

        let ready_to_calibrate = self.tables.is_some()
            || self.pending_clusters.len() >= CALIBRATION_MIN_CLUSTERS
            || self.pending_seqs >= self.encode_batch_max_seqs
            || self.pending_raw_bytes >= self.encode_batch.max_bytes.as_u64();
        let ready_to_flush = self
            .encode_batch
            .should_flush(self.pending_raw_bytes, self.pending_clusters.len())
            || self.pending_seqs >= self.encode_batch_max_seqs;

        if ready_to_calibrate && ready_to_flush {
            self.flush_pending_clusters()?;
        }
        Ok(())
    }

    /// Appends a pre-built batch of clusters, coalescing them into `self.encode_batch`
    /// (`64 MiB` / `16,384` clusters / `262,144` sequences) before launching a single Rayon encoding pass.
    pub fn add_clusters_batch(&mut self, clusters: Vec<IngestCluster>) -> anyhow::Result<()> {
        for cluster in clusters {
            self.add_cluster(cluster)?;
        }
        Ok(())
    }

    /// Merges biological digests, updates writer sequence/residue counters, and dispatches
    /// `encoded_batch` to [`BackgroundCommitPipe`].
    pub fn submit_encoded_batch(
        &mut self,
        encoded_batch: Vec<EncodedCluster>,
    ) -> anyhow::Result<()> {
        if encoded_batch.is_empty() {
            return Ok(());
        }
        let mut batch_seqs = 0usize;
        self.ingested_clusters += encoded_batch.len() as u64;
        for enc in &encoded_batch {
            self.bio_accumulator.merge(enc.cluster_bio_digest);
            batch_seqs += enc.member_meta.len();
            self.ingested_seqs += enc.member_meta.len() as u64;
            self.ingested_residues = self.ingested_residues.saturating_add(enc.cluster_residues);
        }

        if self.commit_pipe.is_none() {
            let state = self
                .sink_state
                .take()
                .ok_or_else(|| anyhow::anyhow!("VaultWriter commit state already consumed"))?;
            self.commit_pipe = Some(BackgroundCommitPipe::spawn(state)?);
        }

        if let Some(ref mut pipe) = self.commit_pipe {
            pipe.send_batch(CommitBatchJob {
                encoded_batch,
                batch_seqs,
            })?;
        }
        Ok(())
    }

    /// Encodes `self.pending_clusters` in parallel across Rayon workers and dispatches the encoded batch
    /// to the dedicated background commit thread, overlapping section
    /// appends, `HeaderPageSpooler` LZ4 compression, and disk I/O with the next batch's parsing and encoding.
    fn flush_pending_clusters(&mut self) -> anyhow::Result<()> {
        if self.pending_clusters.is_empty() {
            return Ok(());
        }
        let tables = *self
            .tables
            .get_or_insert_with(|| Self::calibrate_tables(&self.pending_clusters));
        let encoded_batch = encode_clusters_parallel(&self.pending_clusters, &tables)?;
        self.pending_clusters.clear();
        self.pending_seqs = 0;
        self.pending_residues = 0;
        self.pending_raw_bytes = 0;
        self.submit_encoded_batch(encoded_batch)
    }

    fn build_provenance_block(&self) -> anyhow::Result<RawProvenanceBlock> {
        let Some(mut prov) = self.provenance.clone() else {
            return Ok(RawProvenanceBlock::default());
        };
        if prov.biological_content_digest.is_none() {
            prov.biological_content_digest = self.bio_accumulator.finalize();
        }
        if prov.ingested_at_unix_secs == 0 {
            prov.ingested_at_unix_secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
        }
        RawProvenanceBlock::encode(&prov)
    }

    /// Flushes any remaining clusters, joins the background commit sink, builds Section 4 metadata,
    /// and writes the `.pvault` container atomically to `target_path`.
    pub fn finish(&mut self, target_path: &Path) -> anyhow::Result<()> {
        if self.spool_dir.is_none()
            && let Some(parent) = target_path.parent()
            && !parent.as_os_str().is_empty()
        {
            let dir = parent.to_path_buf();
            if let Some(ref mut st) = self.sink_state {
                st.assembled.meta_builder.set_spool_dir(dir.clone());
                st.spool_dir = Some(dir.clone());
            }
            self.spool_dir = Some(dir);
        }
        self.flush_pending_clusters()?;
        let mut state = if let Some(pipe) = self.commit_pipe.take() {
            pipe.join_state()?
        } else {
            self.sink_state
                .take()
                .ok_or_else(|| anyhow::anyhow!("VaultWriter already finished"))?
        };
        if state.spool_dir.is_none()
            && let Some(ref dir) = self.spool_dir
        {
            state.assembled.meta_builder.set_spool_dir(dir.clone());
            state.spool_dir = Some(dir.clone());
        }

        let tables = *self
            .tables
            .get_or_insert_with(FrozenStaticCdfTables::default_biological);
        let prov_block = self.build_provenance_block()?;

        let family_mapping_mode = state.assembled.computed_family_mapping_mode();
        let mut meta_builder = std::mem::replace(
            &mut state.assembled.meta_builder,
            StreamingMetadataBuilder::new(self.header_codec),
        );
        meta_builder.set_family_mapping_mode(family_mapping_mode);
        let family_names = std::mem::take(&mut state.assembled.family_names);
        let metadata_section = meta_builder
            .finish_spooled_with_pack(family_names, Some(&mut state.assembled.delta_arena))?;

        let ctx = FinalizeWriteContext {
            tables: &tables,
            prov_block: &prov_block,
            num_seqs: state.current_seq_id as usize,
            metadata_section: &metadata_section,
            spool_dir: state.spool_dir.as_deref(),
        };

        Self::write_monolithic(target_path, &ctx, &mut state.assembled)
    }

    fn calibrate_tables(clusters: &[IngestCluster]) -> FrozenStaticCdfTables {
        let mut trainer = CorpusTrainer::from_default_biological_priors(1);

        let step = (clusters.len() / 2048).max(1);
        for cluster in clusters.iter().step_by(step) {
            for member in cluster.members.iter().skip(1) {
                if let Some(delta) = &member.delta_from_centroid {
                    trainer.observe_delta(
                        &cluster.centroid,
                        &cluster.col_entropy_bins,
                        member.pct_id_to_centroid,
                        delta,
                    );
                }
            }
        }

        trainer.build()
    }

    fn compute_pinned_index_len(
        num_clusters: usize,
        num_seqs: usize,
        centroid_len: u64,
        metadata_len: usize,
        syncmer_len: u64,
    ) -> u64 {
        let mut len = HEADER_PAGE_BYTES as u64;
        for sec_bytes in [
            (num_clusters * core::mem::size_of::<RawClusterMeta>()) as u64,
            expected_seq_dir_byte_len(num_seqs) as u64,
            centroid_len,
            metadata_len as u64,
            syncmer_len,
            expected_biophys_index_byte_len(num_seqs, num_clusters) as u64,
        ] {
            len = align_up_u64(len, PAGE_ALIGN as u64) + sec_bytes;
        }
        align_up_u64(len, PAGE_ALIGN as u64)
    }

    fn write_pinned_index_streaming(
        writer: &mut BufWriter<File>,
        sections: &PinnedIndexSections<'_>,
    ) -> anyhow::Result<(u64, u32)> {
        let mut descriptors = [RawSectionDescriptor {
            shard_id: ShardId::MONOLITHIC.get(),
            pad: 0,
            crc32c: 0,
            offset: 0,
            byte_len: 0,
        }; SectionKind::COUNT];

        let ordered_sections: [(SectionKind, SectionPayload<'_>); 6] = [
            (SectionKind::ClusterDir, sections.cluster_dir),
            (SectionKind::SeqDir, sections.seq_dir),
            (SectionKind::CentroidArena, sections.centroid_arena),
            (SectionKind::MetadataArena, sections.metadata_arena),
            (SectionKind::SyncmerIndex, sections.syncmer_index),
            (SectionKind::BiophysIndex, sections.biophys_index),
        ];

        let mut cur_len = HEADER_PAGE_BYTES as u64;
        for (kind, payload) in ordered_sections {
            let offset = align_up_u64(cur_len, PAGE_ALIGN as u64);
            let len = payload.byte_len() as u64;
            cur_len = offset + len;
            descriptors[kind.as_usize()] = RawSectionDescriptor {
                shard_id: ShardId::MONOLITHIC.get(),
                pad: 0,
                crc32c: payload.crc32c(),
                offset,
                byte_len: len,
            };
        }
        let index_end = align_up_u64(cur_len, PAGE_ALIGN as u64);

        let delta_desc = sections.monolithic_delta_desc;
        descriptors[SectionKind::DeltaArena.as_usize()] = RawSectionDescriptor {
            shard_id: ShardId::MONOLITHIC.get(),
            pad: 0,
            crc32c: delta_desc.crc32c,
            offset: delta_desc.offset,
            byte_len: delta_desc.byte_len,
        };

        let header_size = core::mem::size_of::<RawHeader>();
        let mut header = RawHeader {
            magic: PVAULT_MAGIC,
            topology_mode: TopologyMode::Monolithic.raw_code(),
            pad: [0; 7],
            flags: 0,
            num_seqs: sections.num_seqs,
            num_clusters: sections.num_clusters,
            total_residues: sections.total_residues,
            section_descriptors: descriptors,
            global_rans_cdfs: *sections.tables,
        };

        *header.descriptor_mut(SectionKind::Header) = RawSectionDescriptor {
            shard_id: ShardId::MONOLITHIC.get(),
            pad: 0,
            crc32c: 0,
            offset: 0,
            byte_len: header_size as u64,
        };
        let header_crc = compute_header_crc32c(&header);
        header.descriptor_mut(SectionKind::Header).crc32c = header_crc;

        writer.write_all(bytemuck::bytes_of(&header))?;
        write_zero_padding(writer, PROVENANCE_BLOCK_OFFSET - header_size)?;
        writer.write_all(bytemuck::bytes_of(sections.prov_block))?;

        let mut written = HEADER_PAGE_BYTES as u64;
        for (_kind, payload) in ordered_sections {
            let offset = align_up_u64(written, PAGE_ALIGN as u64);
            write_zero_padding(writer, usize::try_from(offset - written)?)?;
            payload.write_to(writer)?;
            written = offset + (payload.byte_len() as u64);
        }

        write_zero_padding(writer, usize::try_from(index_end - written)?)?;

        Ok((index_end, header_crc))
    }

    fn resolve_index_payloads<'a>(
        assembled: &'a AssembledClusterSections,
        metadata_section: &'a MetadataSectionOutput,
    ) -> (
        SectionPayload<'a>,
        SectionPayload<'a>,
        SectionPayload<'a>,
        SectionPayload<'a>,
        SectionPayload<'a>,
        SectionPayload<'a>,
    ) {
        let cluster_payload = assembled.raw_clusters.as_payload();
        let seq_payload = assembled.seq_dir.as_payload();
        let centroid_payload = assembled.centroid_arena.as_payload();
        let meta_payload = match metadata_section {
            MetadataSectionOutput::Bytes(bytes) => SectionPayload::Slice(bytes),
            MetadataSectionOutput::Spooled {
                file,
                byte_len,
                crc32c,
            } => SectionPayload::Spool {
                file,
                byte_len: *byte_len,
                crc32c: *crc32c,
            },
        };
        let syncmer_payload = assembled.syncmer_index.as_payload();
        let biophys_payload = assembled.biophys_index.as_payload();
        (
            cluster_payload,
            seq_payload,
            centroid_payload,
            meta_payload,
            syncmer_payload,
            biophys_payload,
        )
    }

    fn write_monolithic(
        target_path: &Path,
        ctx: &FinalizeWriteContext<'_>,
        assembled: &mut AssembledClusterSections,
    ) -> anyhow::Result<()> {
        let num_clusters = assembled.raw_clusters.len();
        assembled.raw_clusters.finalize_section()?;
        assembled.seq_dir.finalize_section()?;
        assembled.centroid_arena.finalize_section()?;
        assembled.syncmer_index.finalize_section(ctx.spool_dir)?;
        assembled.biophys_index.finalize_section()?;

        let index_total_bytes = Self::compute_pinned_index_len(
            num_clusters,
            ctx.num_seqs,
            assembled.centroid_arena.byte_len(),
            ctx.metadata_section.byte_len(),
            assembled.syncmer_index.byte_len(),
        );
        let (cold_payload_bytes, cold_payload_crc) = assembled.delta_arena.flush_payload_stats()?;

        let total_file_bytes = index_total_bytes + (core::mem::size_of::<RawFooter>() as u64);

        let tmp_path = staging_path(target_path);
        let guard = StagingTargetGuard::new_file(tmp_path.clone());
        let header_crc = {
            let file = File::create(&tmp_path)?;
            preallocate_file(&file, total_file_bytes);
            let mut writer = BufWriter::with_capacity(1024 * 1024, file);
            let (_, header_crc) = {
                let (
                    cluster_dir,
                    seq_dir,
                    centroid_arena,
                    metadata_arena,
                    syncmer_index,
                    biophys_index,
                ) = Self::resolve_index_payloads(assembled, ctx.metadata_section);
                Self::write_pinned_index_streaming(
                    &mut writer,
                    &PinnedIndexSections {
                        tables: ctx.tables,
                        prov_block: ctx.prov_block,
                        num_seqs: ctx.num_seqs as u64,
                        num_clusters: num_clusters as u64,
                        total_residues: assembled.total_residues,
                        cluster_dir,
                        seq_dir,
                        centroid_arena,
                        metadata_arena,
                        syncmer_index,
                        biophys_index,
                        monolithic_delta_desc: MonolithicSectionDescriptor {
                            offset: 64,
                            byte_len: cold_payload_bytes,
                            crc32c: cold_payload_crc,
                        },
                    },
                )?
            };
            assembled.raw_clusters = ClusterDirSink::new();
            assembled.seq_dir = SeqDirSink::new();
            assembled.centroid_arena = CentroidArenaSink::new();
            assembled.syncmer_index = SyncmerIndexSink::new();
            assembled.biophys_index = BiophysIndexSink::new();

            let mut footer = RawFooter {
                magic: PVAULT_MAGIC,
                index_total_bytes,
                num_seqs: ctx.num_seqs as u64,
                num_clusters: num_clusters as u64,
                total_residues: assembled.total_residues,
                header_crc32c: header_crc,
                footer_crc32c: 0,
                reserved: [0; 16],
            };
            footer.footer_crc32c = crc32c::crc32c(&bytemuck::bytes_of(&footer)[..44]);
            writer.write_all(bytemuck::bytes_of(&footer))?;
            writer.flush()?;
            writer.get_ref().sync_data()?;
            header_crc
        };

        let pack_path = pvpack_companion_path(target_path);
        let bio_digest = ctx.prov_block.biological_content_digest;
        assembled.delta_arena.finalize_to_path(
            &pack_path,
            ctx.num_seqs as u64,
            num_clusters as u64,
            assembled.total_residues,
            header_crc,
            bio_digest,
        )?;

        fs::rename(&tmp_path, target_path)?;
        crate::spool::sync_parent_dir(target_path);
        guard.disarm();
        Ok(())
    }
}
