//! Atomic Dual-Mode `.pvault` v1.1 Container Writer (`pvault_storage::writer`).

pub mod sinks;

use self::sinks::{AssembledClusterSections, CentroidArenaSink, ClusterDirSink, SeqDirSink};
use crate::format::{
    HEADER_PAGE_BYTES, PAGE_ALIGN, PVAULT_MAGIC, RawFooter, RawHeader, compute_header_crc32c,
    pvpack_companion_path,
};
use crate::metadata::{
    HeaderPageCodec, MetadataSectionOutput, PreDecomposedMemberMeta, StreamingMetadataBuilder,
};
use crate::spool::{
    SectionPayload, StagingTargetGuard, preallocate_file, staging_path, write_zero_padding,
};
use crate::stockholm::IngestCluster;
use crate::syncmer_index::SyncmerIndexSink;
use pvault_codec::delta_codec::{DeltaEncodeScratch, encode_delta_record_with_scratch};
use pvault_codec::tables::{CorpusTrainer, FrozenStaticCdfTables};
use pvault_core::packed::{pack_entropy_2bit, pack_residues_5bit};
use pvault_core::search::{SyncmerBucketId, extract_open_syncmers_residues};
use pvault_core::types::{
    BiologicalContentAccumulator, BiologicalContentDigest, ClusterDeltaOffset, DatasetProvenance,
    DualBatchTrigger, FamilyId, PROVENANCE_BLOCK_OFFSET, RawClusterMeta, RawProvenanceBlock,
    RawSectionDescriptor, RawSeqEntry, SectionKind, SeqHash64, ShardId, TaxId, TopologyMode,
    expected_seq_dir_byte_len,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const CALIBRATION_MIN_CLUSTERS: usize = 512;
const ENCODE_BATCH_CLUSTERS: usize = 8_192;
const CLUSTER_DIR_SPOOL_THRESHOLD: usize = 65_536; // 65,536 clusters = 2 MiB
const CENTROID_SPOOL_THRESHOLD_BYTES: usize = 16 * 1024 * 1024; // 16 MiB
const MAX_FAMILY_MAP_ENTRIES: usize = 1_048_576;

#[inline]
const fn align_up_u64(val: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (val + align - 1) & !(align - 1)
}

#[inline]
#[must_use]
pub fn hash_family_accession(s: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    s.as_bytes().hash(&mut hasher);
    hasher.finish()
}

/// Compact per-member metadata descriptor indexing into [`EncodedCluster::header_arena`].
#[derive(Copy, Clone, Debug)]
pub struct EncodedMemberMetaRecord {
    pub acc_offset: u32,
    pub acc_len: u16,
    pub desc_len: u16,
    pub tax_id: Option<TaxId>,
    pub seq_len: u16,
    pub pre: PreDecomposedMemberMeta,
}

/// Self-contained encoded cluster payload ready for [`BackgroundCommitPipe`].
pub struct EncodedCluster {
    pub centroid_len: u16,
    pub family_acc_len: u16,
    pub packed_centroid_aa: Vec<u8>,
    pub packed_centroid_ent: Vec<u8>,
    pub syncmer_buckets: Vec<SyncmerBucketId>,
    pub cluster_delta_buf: Vec<u8>,
    pub seq_entries: Vec<RawSeqEntry>,
    pub local_delta_offsets: Vec<ClusterDeltaOffset>,
    pub header_arena: Vec<u8>,
    pub member_meta: Vec<EncodedMemberMetaRecord>,
    pub cluster_residues: u64,
    pub family_hash: u64,
    pub cluster_bio_digest: BiologicalContentAccumulator,
}

impl EncodedCluster {
    #[inline]
    fn family_accession(&self) -> &str {
        std::str::from_utf8(&self.header_arena[..usize::from(self.family_acc_len)]).unwrap_or("")
    }

    #[inline]
    fn member_acc_desc(&self, m: &EncodedMemberMetaRecord) -> (&str, &str) {
        let acc_s = m.acc_offset as usize;
        let acc_e = acc_s + usize::from(m.acc_len);
        let desc_e = acc_e + usize::from(m.desc_len);
        let acc =
            std::str::from_utf8(self.header_arena.get(acc_s..acc_e).unwrap_or(&[])).unwrap_or("");
        let desc =
            std::str::from_utf8(self.header_arena.get(acc_e..desc_e).unwrap_or(&[])).unwrap_or("");
        (acc, desc)
    }
}

struct CommitBatchJob {
    encoded_batch: Vec<EncodedCluster>,
    batch_seqs: usize,
}

struct CommitSinkState {
    spool_dir: Option<PathBuf>,
    cluster_dir_spool_threshold: usize,
    centroid_spool_threshold_bytes: usize,
    assembled: AssembledClusterSections,
    family_map: HashMap<u64, FamilyId>,
    current_seq_id: u32,
}

impl CommitSinkState {
    fn resolve_cluster_family_id(
        &mut self,
        encoded: &EncodedCluster,
        cluster_idx: u32,
    ) -> anyhow::Result<Option<FamilyId>> {
        let family_acc = encoded.family_accession();
        if family_acc.is_empty() {
            self.assembled.all_clusters_1to1_family = false;
            self.assembled.all_families_match_centroid = false;
            return Ok(None);
        }
        if encoded
            .member_meta
            .first()
            .is_none_or(|m| encoded.member_acc_desc(m).0 != family_acc)
        {
            self.assembled.all_families_match_centroid = false;
        }
        let precomputed_hash = encoded.family_hash;
        let spool_dir = self.spool_dir.as_deref();
        if let Some(&id) = self.family_map.get(&precomputed_hash)
            && self
                .assembled
                .family_names
                .matches_at(id.get(), family_acc)?
        {
            self.assembled.all_clusters_1to1_family = false;
            Ok(Some(id))
        } else {
            let next_idx = self.assembled.family_names.push(family_acc, spool_dir)?;
            let id = FamilyId::new(next_idx).ok_or_else(|| anyhow::anyhow!("FamilyId overflow"))?;
            if id.get() != cluster_idx {
                self.assembled.all_clusters_1to1_family = false;
            }
            if self.family_map.len() >= MAX_FAMILY_MAP_ENTRIES {
                self.family_map.clear();
            }
            self.family_map.insert(precomputed_hash, id);
            Ok(Some(id))
        }
    }

    fn commit_batch(&mut self, job: &CommitBatchJob) -> anyhow::Result<()> {
        let mut resolved_page_inputs = Vec::with_capacity(job.batch_seqs);
        self.assembled
            .meta_builder
            .reserve_for_page_batch(job.batch_seqs);

        for encoded in &job.encoded_batch {
            let cluster_idx = u32::try_from(self.assembled.raw_clusters.len())?;
            let first_seq_id = self.current_seq_id;
            let member_count = u32::try_from(encoded.member_meta.len())?;
            let centroid_len = encoded.centroid_len;

            let fam_id = self.resolve_cluster_family_id(encoded, cluster_idx)?;
            let spool_dir = self.spool_dir.as_deref();

            let c_offset = self.assembled.centroid_arena.append(
                &encoded.packed_centroid_aa,
                &encoded.packed_centroid_ent,
                spool_dir,
                self.centroid_spool_threshold_bytes,
            )?;

            self.assembled.total_residues = self
                .assembled
                .total_residues
                .saturating_add(encoded.cluster_residues);

            self.assembled.seq_dir.append_cluster_entries(
                &encoded.seq_entries,
                &encoded.local_delta_offsets,
                spool_dir,
            )?;

            self.assembled.syncmer_index.append_cluster(
                first_seq_id,
                centroid_len,
                &encoded.syncmer_buckets,
                spool_dir,
            )?;

            for m in &encoded.member_meta {
                let (acc, desc) = encoded.member_acc_desc(m);
                let slot_input = self.assembled.meta_builder.stage_sequence_for_page_batch(
                    acc, &m.pre, desc, m.tax_id, fam_id, m.seq_len,
                )?;
                resolved_page_inputs.push(slot_input);
            }

            let (delta_block_offset, delta_block_len) = self.assembled.delta_arena.append_aligned(
                &encoded.cluster_delta_buf,
                1,
                spool_dir,
            )?;

            self.assembled.raw_clusters.append(
                RawClusterMeta {
                    first_seq_id,
                    member_count,
                    centroid_len,
                    delta_shard_id: ShardId::MONOLITHIC.get(),
                    delta_block_len,
                    delta_block_offset,
                    centroid_data_offset: c_offset,
                },
                spool_dir,
                self.cluster_dir_spool_threshold,
            )?;

            self.current_seq_id += member_count;
        }

        self.assembled
            .meta_builder
            .flush_resolved_page_batch_with_pack(
                &resolved_page_inputs,
                Some(&mut self.assembled.delta_arena),
            )?;

        Ok(())
    }
}

struct BackgroundCommitPipe {
    tx: Option<std::sync::mpsc::SyncSender<CommitBatchJob>>,
    handle: Option<std::thread::JoinHandle<anyhow::Result<CommitSinkState>>>,
}

impl BackgroundCommitPipe {
    fn spawn(mut state: CommitSinkState) -> std::io::Result<Self> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<CommitBatchJob>(4);
        let handle = std::thread::Builder::new()
            .name("pvault-commit".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    state.commit_batch(&job)?;
                }
                Ok(state)
            })?;
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
        })
    }

    fn send_batch(&mut self, job: CommitBatchJob) -> anyhow::Result<()> {
        let send_ok = self.tx.as_ref().is_some_and(|tx| tx.send(job).is_ok());
        if send_ok {
            return Ok(());
        }
        let _ = self.tx.take();
        if let Some(handle) = self.handle.take() {
            match handle.join() {
                Ok(Err(e)) => return Err(e),
                Ok(Ok(_)) => {
                    anyhow::bail!("VaultWriter background commit worker exited unexpectedly")
                }
                Err(_) => anyhow::bail!("VaultWriter background commit worker panicked"),
            }
        }
        anyhow::bail!("VaultWriter background commit channel closed")
    }

    fn join_state(mut self) -> anyhow::Result<CommitSinkState> {
        let _ = self.tx.take();
        let handle = self
            .handle
            .take()
            .ok_or_else(|| anyhow::anyhow!("Missing VaultWriter commit worker handle"))?;
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("VaultWriter background commit worker panicked"))?
    }
}

impl Drop for BackgroundCommitPipe {
    fn drop(&mut self) {
        let _ = self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Pre-computed offset, byte length, and CRC32C for Section 6 (`DeltaArena`)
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

/// Maximum number of light clusters (`weight < heavy_singleton_threshold`) grouped into a single
/// stealable LPT micro-batch.
const LIGHT_MICRO_BATCH_CLUSTERS: usize = 16;

/// Partitions `(orig_idx, work_weight)` items into deterministic Longest-Processing-Time-First (LPT)
/// stripes for dynamic work-stealing execution.
///
/// - Items are sorted in strict descending `work_weight` order (with `orig_idx` tie-breaking).
/// - All heavy items (`weight >= heavy_singleton_threshold`) are placed at the very front of the
///   returned slice (`0..H`) as 1-item singleton stripes so all Rayon worker threads immediately
///   pull the heaviest clusters at $t = 0$.
/// - All remaining light items (`weight < heavy_singleton_threshold`) are grouped in descending
///   LPT order into fine-grained stealable micro-batches of at most `16` clusters (`H..M`),
///   preventing tail stragglers while amortizing atomic work-queue pulls.
#[must_use]
pub fn partition_work_balanced_stripes(
    mut order: Vec<(usize, u64)>,
    heavy_singleton_threshold: u64,
) -> Vec<Vec<usize>> {
    if order.is_empty() {
        return Vec::new();
    }
    order.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let split_idx = order.partition_point(|&(_, weight)| weight >= heavy_singleton_threshold);
    let (heavy_slice, light_slice) = order.split_at(split_idx);

    let num_light_batches = light_slice.len().div_ceil(LIGHT_MICRO_BATCH_CLUSTERS);
    let mut out: Vec<Vec<usize>> = Vec::with_capacity(heavy_slice.len() + num_light_batches);
    for &(orig_idx, _) in heavy_slice {
        out.push(vec![orig_idx]);
    }
    for chunk in light_slice.chunks(LIGHT_MICRO_BATCH_CLUSTERS) {
        out.push(chunk.iter().map(|&(orig_idx, _)| orig_idx).collect());
    }
    out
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

    /// Pre-encodes a batch of clusters (packed centroid, rANS member delta block, `RawSeqEntry` structs,
    /// pre-hashed family accession, and commutative `BiologicalContentAccumulator`) in parallel via `rayon`
    ///
    /// Sorts cluster indices by descending work weight (`member_count * centroid_len`) and partitions at
    /// `work_weight >= 4_096` so heavy clusters execute with `.with_min_len(1)` while light/singleton tail
    /// clusters execute with `.with_min_len(32)`, then scatters the encoded results back to their exact
    /// `orig_idx` positions so on-disk `ClusterId` / `SeqId` ordering is 100% deterministic.
    #[expect(
        clippy::too_many_lines,
        reason = "Cohesive parallel cluster encoding + deterministic index scatter"
    )]
    fn encode_clusters_parallel(
        clusters: &[IngestCluster],
        tables: &FrozenStaticCdfTables,
    ) -> anyhow::Result<Vec<EncodedCluster>> {
        let order: Vec<(usize, u64)> = clusters
            .iter()
            .enumerate()
            .map(|(idx, c)| (idx, c.work_weight()))
            .collect();
        let stripes = partition_work_balanced_stripes(order, 65_536);

        let encode_one = |rans_scratch: &mut DeltaEncodeScratch,
                          orig_idx: usize|
         -> anyhow::Result<(usize, EncodedCluster)> {
            let cluster = &clusters[orig_idx];
            let centroid_len = u16::try_from(cluster.centroid.len())?;
            let packed_centroid_aa = pack_residues_5bit(&cluster.centroid);
            let packed_centroid_ent = if cluster.members.len() <= 1 {
                Vec::new()
            } else {
                pack_entropy_2bit(&cluster.col_entropy_bins)
            };

            let mut syncmer_buckets = Vec::with_capacity(cluster.centroid.len() / 2);
            extract_open_syncmers_residues(&cluster.centroid, &mut syncmer_buckets);

            let family_hash = if cluster.family_accession.is_empty() {
                0
            } else {
                hash_family_accession(&cluster.family_accession)
            };
            let centroid_hash = SeqHash64::compute(&cluster.centroid);
            let mut cluster_bio_digest = BiologicalContentAccumulator::new();

            let mut cluster_delta_buf = Vec::new();
            let mut seq_entries = Vec::with_capacity(cluster.members.len());
            let mut local_delta_offsets = Vec::with_capacity(cluster.members.len());
            let mut header_arena =
                Vec::with_capacity(cluster.family_accession.len() + cluster.members.len() * 48);
            let family_acc_bytes = cluster.family_accession.as_bytes();
            let family_acc_len = u16::try_from(family_acc_bytes.len()).unwrap_or(u16::MAX);
            header_arena.extend_from_slice(&family_acc_bytes[..usize::from(family_acc_len)]);

            let mut member_meta = Vec::with_capacity(cluster.members.len());
            let mut cluster_residues = 0u64;

            for (m_idx, member) in cluster.members.iter().enumerate() {
                cluster_residues += u64::from(member.seq_len);
                let pre = PreDecomposedMemberMeta::from_member(
                    &member.accession,
                    &member.description,
                    member.tax_id,
                );
                let acc_bytes = member.accession.as_bytes();
                let desc_bytes = member.description.as_bytes();
                let acc_len = u16::try_from(acc_bytes.len()).unwrap_or(u16::MAX);
                let desc_len = u16::try_from(desc_bytes.len()).unwrap_or(u16::MAX);
                let acc_offset = if m_idx == 0 && member.accession == cluster.family_accession {
                    0u32
                } else {
                    let off = u32::try_from(header_arena.len())?;
                    header_arena.extend_from_slice(&acc_bytes[..usize::from(acc_len)]);
                    off
                };
                header_arena.extend_from_slice(&desc_bytes[..usize::from(desc_len)]);
                member_meta.push(EncodedMemberMetaRecord {
                    acc_offset,
                    acc_len,
                    desc_len,
                    tax_id: member.tax_id,
                    seq_len: member.seq_len,
                    pre,
                });

                if m_idx == 0 {
                    cluster_bio_digest.record_sequence(
                        centroid_hash,
                        member.tax_id,
                        &member.accession,
                        member.seq_len,
                    );
                } else {
                    cluster_bio_digest.record_indexed_entry(
                        centroid_hash,
                        member.tax_id,
                        &member.accession,
                        member.seq_len,
                        member.pct_id_to_centroid,
                        member.cov_to_centroid,
                    );
                }

                let (local_delta_offset, local_delta_len) = if m_idx == 0 {
                    (ClusterDeltaOffset::ZERO, 0u16)
                } else {
                    let delta = member.delta_from_centroid.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("Non-centroid member missing SequenceDelta")
                    })?;
                    let rec_start = cluster_delta_buf.len();
                    encode_delta_record_with_scratch(
                        tables,
                        &cluster.centroid,
                        &cluster.col_entropy_bins,
                        member.pct_id_to_centroid,
                        delta,
                        rans_scratch,
                        &mut cluster_delta_buf,
                    );
                    let rec_len = cluster_delta_buf.len() - rec_start;
                    (
                        ClusterDeltaOffset(u32::try_from(rec_start)?),
                        u16::try_from(rec_len)?,
                    )
                };

                seq_entries.push(RawSeqEntry {
                    local_delta_len,
                    seq_len: member.seq_len,
                    pct_id_to_centroid: member.pct_id_to_centroid,
                    cov_to_centroid: member.cov_to_centroid,
                });
                local_delta_offsets.push(local_delta_offset);
            }

            Ok((
                orig_idx,
                EncodedCluster {
                    centroid_len,
                    family_acc_len,
                    packed_centroid_aa,
                    packed_centroid_ent,
                    syncmer_buckets,
                    cluster_delta_buf,
                    seq_entries,
                    local_delta_offsets,
                    header_arena,
                    member_meta,
                    cluster_residues,
                    family_hash,
                    cluster_bio_digest,
                },
            ))
        };

        let next_stripe = std::sync::atomic::AtomicUsize::new(0);
        let worker_count = rayon::current_num_threads().max(1).min(stripes.len());
        let stripe_results = (0..worker_count)
            .into_par_iter()
            .with_max_len(1)
            .map(|_| -> anyhow::Result<Vec<(usize, EncodedCluster)>> {
                let mut rans_scratch = DeltaEncodeScratch::default();
                let mut out = Vec::new();
                loop {
                    let s_idx = next_stripe.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(stripe) = stripes.get(s_idx) else {
                        break;
                    };
                    for &orig_idx in stripe {
                        out.push(encode_one(&mut rans_scratch, orig_idx)?);
                    }
                }
                Ok(out)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        let mut slots: Vec<Option<EncodedCluster>> = std::iter::repeat_with(|| None)
            .take(clusters.len())
            .collect();
        for (orig_idx, enc) in stripe_results.into_iter().flatten() {
            slots[orig_idx] = Some(enc);
        }
        Ok(slots.into_iter().flatten().collect())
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
        let encoded_batch = Self::encode_clusters_parallel(&self.pending_clusters, &tables)?;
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

        let ordered_sections: [(SectionKind, SectionPayload<'_>); 5] = [
            (SectionKind::ClusterDir, sections.cluster_dir),
            (SectionKind::SeqDir, sections.seq_dir),
            (SectionKind::CentroidArena, sections.centroid_arena),
            (SectionKind::MetadataArena, sections.metadata_arena),
            (SectionKind::SyncmerIndex, sections.syncmer_index),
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
        (
            cluster_payload,
            seq_payload,
            centroid_payload,
            meta_payload,
            syncmer_payload,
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
                let (cluster_dir, seq_dir, centroid_arena, metadata_arena, syncmer_index) =
                    Self::resolve_index_payloads(assembled, ctx.metadata_section);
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

#[cfg(test)]
mod tests {
    use super::{LIGHT_MICRO_BATCH_CLUSTERS, partition_work_balanced_stripes};

    #[test]
    fn test_partition_work_balanced_stripes_bijective_and_isolates_heavy_singletons() {
        assert!(partition_work_balanced_stripes(Vec::new(), 256).is_empty());

        let n = 500usize;
        let order: Vec<(usize, u64)> = (0..n)
            .map(|i| {
                let w = if i < 10 {
                    5_500 + (i as u64) * 500
                } else {
                    (250 - ((i - 10) % 250)) as u64
                };
                (i, w)
            })
            .collect();

        let stripes = partition_work_balanced_stripes(order, 256);
        let expected_light_batches = (n - 10).div_ceil(LIGHT_MICRO_BATCH_CLUSTERS);
        assert_eq!(stripes.len(), 10 + expected_light_batches);

        // Verify strict front-loaded descending LPT order for heavy singletons (0..10)
        for (rank, stripe) in stripes[..10].iter().enumerate() {
            assert_eq!(stripe, &[9 - rank]);
        }
        // Verify light micro-batches are bounded by LIGHT_MICRO_BATCH_CLUSTERS (16)
        for stripe in &stripes[10..] {
            assert!(!stripe.is_empty());
            assert!(stripe.len() <= LIGHT_MICRO_BATCH_CLUSTERS);
        }

        let mut seen = vec![false; n];
        let mut singleton_heavy_count = 0usize;
        for stripe in &stripes {
            assert!(!stripe.is_empty());
            if stripe.len() == 1 && stripe[0] < 10 {
                singleton_heavy_count += 1;
            }
            for &idx in stripe {
                assert!(!seen[idx], "duplicate index {idx}");
                seen[idx] = true;
            }
        }
        assert_eq!(singleton_heavy_count, 10);
        assert!(seen.into_iter().all(|v| v));
    }
}
