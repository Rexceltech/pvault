//! Atomic Dual-Mode `.pvault` v1.1 Container Writer (`pvault_storage::writer`).

mod commit_pipe;
mod parallel_encode;
pub mod sinks;

pub use parallel_encode::{
    BatchTierMasks, EncodedCluster, EncodedMemberMetaRecord, WorkBalancedStripes,
    clamp_str_to_u16_char_boundary, hash_family_accession, partition_work_balanced_stripes,
    resolve_member_sp_override,
};

use self::commit_pipe::{
    BackgroundCommitPipe, CommitBatchJob, CommitSinkState, SingletonSpool, SingletonSyncmerDedup,
};
use self::parallel_encode::encode_clusters_parallel;
use self::sinks::{
    AssembledClusterSections, BiophysIndexSink, CentroidArenaSink, ClusterDirSink, SeqDirSink,
};
use crate::format::{
    CompactStemInterner, HEADER_FLAG_HAS_LARGE_MEMBER_DELTAS, HEADER_PAGE_BYTES, PAGE_ALIGN,
    PVAULT_MAGIC, PdomSidecarColumns, RAW_FOOTER_CRC_BYTES, RawFooter, RawHeader,
    VAULT_FLAG_CURATED_SIGNAL_PEPTIDE, compute_header_crc32c, dom_sidecar_companion_path,
    pvpack_companion_path, write_dom_sidecar_atomic_streaming,
};
use crate::metadata::{
    CsrStringSpool, HeaderPageCodec, MetadataSectionOutput, PreDecomposedMemberMeta,
    StreamingMetadataBuilder,
};
use crate::spool::{
    SectionPayload, StagingTargetGuard, preallocate_file, staging_path, write_zero_padding,
};
use crate::syncmer_index::SyncmerIndexSink;
use pvault_codec::tables::{CorpusTrainer, FrozenStaticCdfTables};
use pvault_core::types::{
    BiologicalContentAccumulator, BiologicalContentDigest, DatasetProvenance, DualBatchTrigger,
    EntropyBin, PROVENANCE_BLOCK_OFFSET, RawProvenanceBlock, RawSectionDescriptor, RawSeqBiophys,
    Residue, SectionKind, SequenceDelta, SequenceTermini, ShardId, TaxId, TopologyMode,
    VaultEntityKind, expected_cluster_dir_byte_len, expected_seq_dir_v2_byte_len_with_escapes,
};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Parsed member sequence within an ingested cluster.
#[derive(Clone, Debug)]
pub struct IngestMember {
    pub accession: String,
    pub description: String,
    pub tax_id: Option<TaxId>,
    pub seq_len: u16,
    pub pct_id_to_centroid: u8,
    pub cov_to_centroid: u8,
    /// Biological N- and C-terminus intactness flags (`SequenceTermini::BOTH_INTACT` by default).
    pub termini: SequenceTermini,
    /// Unaligned N-terminal overhang residues preceding the centroid-aligned core (`empty` for centroids/0-overhangs).
    pub n_prefix: Vec<Residue>,
    /// Unaligned C-terminal overhang residues following the centroid-aligned core (`empty` for centroids/0-overhangs).
    pub c_suffix: Vec<Residue>,
    /// `None` for the Centroid (`member_idx == 0`), `Some(SequenceDelta)` for members `1..member_count`.
    pub delta_from_centroid: Option<SequenceDelta>,
    /// Optional pre-decomposed header metadata (e.g. from Pass 2 unified spool).
    pub pre_meta: Option<PreDecomposedMemberMeta>,
    /// Optional pre-computed sequence biophysics (e.g. from Pass 2 unified spool or aligned slice).
    pub pre_biophys: Option<RawSeqBiophys>,
    /// Optional pre-computed exact biophysics overflow record paired with `pre_biophys` (`PVOVF1`).
    pub pre_biophys_overflow: Option<pvault_core::biophysics::SeqBiophysOverflow>,
}

impl IngestMember {
    /// Constructs the canonical centroid member (`member_idx == 0`, `100%` identity & coverage, `delta_from_centroid = None`).
    #[inline]
    #[must_use]
    pub const fn centroid(
        accession: String,
        description: String,
        tax_id: Option<TaxId>,
        seq_len: u16,
    ) -> Self {
        Self {
            accession,
            description,
            tax_id,
            seq_len,
            pct_id_to_centroid: 100,
            cov_to_centroid: 100,
            termini: SequenceTermini::BOTH_INTACT,
            n_prefix: Vec::new(),
            c_suffix: Vec::new(),
            delta_from_centroid: None,
            pre_meta: None,
            pre_biophys: None,
            pre_biophys_overflow: None,
        }
    }

    /// Constructs a non-centroid aligned member (`member_idx >= 1`) with an explicit `SequenceDelta` relative to `C_k`.
    #[inline]
    #[must_use]
    pub const fn aligned_member(
        accession: String,
        description: String,
        tax_id: Option<TaxId>,
        seq_len: u16,
        pct_id_to_centroid: u8,
        cov_to_centroid: u8,
        delta: SequenceDelta,
    ) -> Self {
        Self {
            accession,
            description,
            tax_id,
            seq_len,
            pct_id_to_centroid,
            cov_to_centroid,
            termini: SequenceTermini::BOTH_INTACT,
            n_prefix: Vec::new(),
            c_suffix: Vec::new(),
            delta_from_centroid: Some(delta),
            pre_meta: None,
            pre_biophys: None,
            pre_biophys_overflow: None,
        }
    }

    /// Sets the biological [`SequenceTermini`] intactness flags for this member.
    #[inline]
    #[must_use]
    pub const fn with_termini(mut self, termini: SequenceTermini) -> Self {
        self.termini = termini;
        self
    }

    /// Attaches unaligned N- and C-terminal overhang residue slices (`PVPACK11`).
    #[inline]
    #[must_use]
    pub fn with_overhangs(mut self, n_prefix: Vec<Residue>, c_suffix: Vec<Residue>) -> Self {
        self.n_prefix = n_prefix;
        self.c_suffix = c_suffix;
        self
    }
}

/// Complete self-contained cluster ready for `VaultWriter` ingestion.
#[derive(Clone, Debug)]
pub struct IngestCluster {
    pub family_accession: String,
    pub family_id_name: String,
    pub centroid: Vec<Residue>,
    pub col_entropy_bins: Vec<EntropyBin>,
    /// `members[0]` is always the Centroid (`C_k`)!
    pub members: Vec<IngestMember>,
}

impl IngestCluster {
    /// Estimates the in-memory footprint (in bytes) of this unencoded `IngestCluster`.
    #[inline]
    #[must_use]
    pub fn estimated_byte_footprint(&self) -> u64 {
        let base = 96u64
            + (self.family_accession.len() as u64)
            + (self.family_id_name.len() as u64)
            + (self.centroid.len() as u64) * 2;
        let members_bytes: u64 = self
            .members
            .iter()
            .map(|m| {
                let ops_len = m.delta_from_centroid.as_ref().map_or(0, |d| d.ops.len());
                64u64
                    + (m.accession.len() as u64)
                    + (m.description.len() as u64)
                    + (m.n_prefix.len() as u64)
                    + (m.c_suffix.len() as u64)
                    + (ops_len as u64) * 8
            })
            .sum();
        base.saturating_add(members_bytes)
    }

    /// Computes the computational work weight (`member_count * max(centroid_len, 1)`) for Rayon scheduling.
    #[inline]
    #[must_use]
    pub fn work_weight(&self) -> u64 {
        (self.members.len() as u64).saturating_mul(self.centroid.len().max(1) as u64)
    }
}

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
    entity_kind: VaultEntityKind,
    flags: u64,
    dataset_uuid: [u8; 16],
    num_seqs: u64,
    num_clusters: u64,
    num_multi_clusters: u64,
    multi_member_seq_end: u64,
    total_residues: u64,
    centroid_aa_bytes: u64,
    cluster_dir: SectionPayload<'a>,
    seq_dir: SectionPayload<'a>,
    centroid_arena: SectionPayload<'a>,
    metadata_arena: SectionPayload<'a>,
    syncmer_index: SectionPayload<'a>,
    biophys_index: SectionPayload<'a>,
    monolithic_delta_desc: MonolithicSectionDescriptor,
}

/// Explicit vault-level opt-in policy for curated `UniProt` Swiss-Prot `FT SIGNAL` ingestion
/// (`INV-SP-CURATED-HYDRATION-PARITY`).
///
/// Enabled strictly on `ProvenancePreset::UniProtSwissProt` full-length vaults when an
/// authoritative `UniProtReferenceTable` is loaded (never inferred merely from
/// `global_uniprot_reference().is_some()` on non-Swiss-Prot vaults like `pfam_a` or `uniref30`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CuratedSignalPeptideMode {
    #[default]
    Disabled = 0,
    SwissProtFtSignal = 1,
}

const _: () = assert!(core::mem::size_of::<CuratedSignalPeptideMode>() == 1);

impl CuratedSignalPeptideMode {
    /// Resolves whether curated `FT SIGNAL` ingestion must be enabled for a vault ingest.
    #[inline]
    #[must_use]
    pub const fn for_ingest(
        preset: pvault_core::types::ProvenancePreset,
        entity_kind: VaultEntityKind,
        has_uniprot_ref: bool,
    ) -> Self {
        if has_uniprot_ref
            && matches!(
                preset,
                pvault_core::types::ProvenancePreset::UniProtSwissProt
            )
            && matches!(entity_kind, VaultEntityKind::FullLengthProtein)
        {
            Self::SwissProtFtSignal
        } else {
            Self::Disabled
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_curated(self) -> bool {
        matches!(self, Self::SwissProtFtSignal)
    }
}

struct FinalizeWriteContext<'a> {
    tables: &'a FrozenStaticCdfTables,
    prov_block: &'a RawProvenanceBlock,
    entity_kind: VaultEntityKind,
    curated_signal_peptide: CuratedSignalPeptideMode,
    dataset_uuid: [u8; 16],
    num_seqs: usize,
    metadata_section: &'a MetadataSectionOutput,
}

/// Builder / writer for 7-section `.pvault` v2.0 archives (`core.p1d` + `.pvpack` + optional `.pdom`).
pub struct VaultWriter {
    entity_kind: VaultEntityKind,
    curated_signal_peptide: CuratedSignalPeptideMode,
    header_codec: HeaderPageCodec,
    spool_dir: Option<PathBuf>,
    cluster_dir_spool_threshold: usize,
    centroid_spool_threshold_bytes: usize,
    encode_batch: DualBatchTrigger,
    encode_batch_max_seqs: usize,
    pending_clusters: Vec<IngestCluster>,
    pending_tiers: BatchTierMasks,
    pending_seqs: usize,
    pending_residues: u64,
    pending_raw_bytes: u64,
    tables: Option<Box<FrozenStaticCdfTables>>,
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
            entity_kind: VaultEntityKind::FullLengthProtein,
            curated_signal_peptide: CuratedSignalPeptideMode::Disabled,
            header_codec: HeaderPageCodec::Lz4,
            spool_dir: None,
            cluster_dir_spool_threshold: CLUSTER_DIR_SPOOL_THRESHOLD,
            centroid_spool_threshold_bytes: CENTROID_SPOOL_THRESHOLD_BYTES,
            encode_batch,
            encode_batch_max_seqs,
            pending_clusters: Vec::with_capacity(
                encode_batch.max_items.get().min(ENCODE_BATCH_CLUSTERS),
            ),
            pending_tiers: BatchTierMasks::new(),
            pending_seqs: 0,
            pending_residues: 0,
            pending_raw_bytes: 0,
            tables: None,
            sink_state: Some(CommitSinkState {
                spool_dir: None,
                cluster_dir_spool_threshold: CLUSTER_DIR_SPOOL_THRESHOLD,
                centroid_spool_threshold_bytes: CENTROID_SPOOL_THRESHOLD_BYTES,
                assembled: AssembledClusterSections::new(),
                family_map: HashMap::default(),
                protein_stem_map: CompactStemInterner::new(),
                current_seq_id: 0,
                singleton_spool: SingletonSpool::new(),
                singleton_syncmer_dedup: SingletonSyncmerDedup::Disabled,
            }),
            commit_pipe: None,
            provenance: None,
            bio_accumulator: BiologicalContentAccumulator::new(),
            ingested_clusters: 0,
            ingested_seqs: 0,
            ingested_residues: 0,
        }
    }

    /// Returns the configured `NVMe` spool directory for temporary ingest spools, if set.
    #[inline]
    #[must_use]
    pub fn spool_dir(&self) -> Option<&Path> {
        self.spool_dir.as_deref()
    }

    #[inline]
    #[must_use]
    pub const fn entity_kind(&self) -> VaultEntityKind {
        self.entity_kind
    }

    #[inline]
    #[must_use]
    pub const fn with_entity_kind(mut self, entity_kind: VaultEntityKind) -> Self {
        self.entity_kind = entity_kind;
        self
    }

    #[inline]
    pub const fn set_entity_kind(&mut self, entity_kind: VaultEntityKind) {
        self.entity_kind = entity_kind;
    }

    #[inline]
    #[must_use]
    pub const fn curated_signal_peptide_mode(&self) -> CuratedSignalPeptideMode {
        self.curated_signal_peptide
    }

    #[inline]
    #[must_use]
    pub const fn with_curated_signal_peptide_mode(
        mut self,
        mode: CuratedSignalPeptideMode,
    ) -> Self {
        self.curated_signal_peptide = mode;
        self
    }

    #[inline]
    pub const fn set_curated_signal_peptide_mode(&mut self, mode: CuratedSignalPeptideMode) {
        self.curated_signal_peptide = mode;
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

    /// Minimum number of clusters required to calibrate the 2-way stratified rANS tables.
    pub const CALIBRATION_MIN_CLUSTERS: usize = CALIBRATION_MIN_CLUSTERS;

    /// Returns the number of uncalibrated clusters currently buffered in `pending_clusters`.
    #[inline]
    #[must_use]
    pub const fn pending_cluster_count(&self) -> usize {
        self.pending_clusters.len()
    }

    #[inline]
    #[must_use]
    pub const fn has_calibrated_tables(&self) -> bool {
        self.tables.is_some()
    }

    #[inline]
    #[must_use]
    pub fn calibrated_tables(&self) -> Option<&FrozenStaticCdfTables> {
        self.tables.as_deref()
    }

    #[inline]
    pub fn set_calibrated_tables(&mut self, tables: FrozenStaticCdfTables) {
        self.tables = Some(Box::new(tables));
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
            if let Some(pvtax) = crate::taxonomy::TaxPvtaxView::auto_discover_for_vault_path(
                &dir.join("vault.pvault"),
            ) {
                st.assembled.meta_builder.set_taxonomy_fallback(pvtax);
            }
        }
        self.spool_dir = Some(dir);
        self
    }

    /// Explicitly attaches a companion [`crate::taxonomy::TaxPvtaxView`] side-table for organism-name
    /// fallback during Section 4 finalization (`RM-89`).
    pub fn set_taxonomy_fallback(&mut self, pvtax: std::sync::Arc<crate::taxonomy::TaxPvtaxView>) {
        if let Some(ref mut st) = self.sink_state {
            st.assembled.meta_builder.set_taxonomy_fallback(pvtax);
        }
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

    /// Forces 1-to-1 per-sequence explicit family name storage (`FamilyMappingMode::ExplicitFamilyNames`)
    /// so every singleton cluster `k` maps directly to `FamilyId(k)` in `family_names` CSR (`INV-P3-SECONDARY-ACC`).
    #[must_use]
    pub fn with_per_seq_explicit_family_names(mut self, enabled: bool) -> Self {
        if let Some(ref mut st) = self.sink_state {
            st.assembled
                .family_elision
                .force_per_seq_explicit_family_names = enabled;
        }
        self
    }

    /// Elides duplicate consecutive singleton syncmer postings in Section 5 (`SyncmerIndex`) when
    /// adjacent sorted `.p3d.p1d` chains share an identical amino acid sequence (`INV-P1D-COALIGNED-DEDUP-3`).
    #[must_use]
    pub fn with_dedup_identical_singleton_syncmers(mut self, enabled: bool) -> Self {
        if let Some(ref mut st) = self.sink_state {
            st.singleton_syncmer_dedup = if enabled {
                SingletonSyncmerDedup::Enabled {
                    prev_packed_aa: Vec::new(),
                    prev_len: 0,
                }
            } else {
                SingletonSyncmerDedup::Disabled
            };
        }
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
    pub fn add_cluster(&mut self, mut cluster: IngestCluster) -> anyhow::Result<()> {
        if crate::metadata::global_uniprot_reference().is_some() {
            for m in &mut cluster.members {
                crate::metadata::enrich_member_header_in_place(
                    &mut m.accession,
                    &m.description,
                    &mut m.tax_id,
                );
            }
        }
        if self.sink_state.as_ref().is_some_and(|st| {
            st.assembled
                .family_elision
                .force_per_seq_explicit_family_names
        }) && cluster.members.len() != 1
        {
            anyhow::bail!(
                "direct singleton fast path requires singleton-only clusters (got {} members)",
                cluster.members.len()
            );
        }
        let cluster_bytes = cluster.estimated_byte_footprint();
        let cluster_residues: u64 = cluster.members.iter().map(|m| u64::from(m.seq_len)).sum();
        self.pending_seqs += cluster.members.len();
        self.pending_residues = self.pending_residues.saturating_add(cluster_residues);
        self.pending_raw_bytes = self.pending_raw_bytes.saturating_add(cluster_bytes);
        let should_init_pfam_tiers = self.pending_tiers.is_empty()
            && !cluster.family_accession.is_empty()
            && cluster
                .members
                .first()
                .is_some_and(|m| m.accession.contains('/'))
            && self.commit_pipe.is_none()
            && self.pending_clusters.is_empty();
        if should_init_pfam_tiers || !self.pending_tiers.is_empty() {
            self.pending_tiers.push_zero_tiers(cluster.members.len());
        }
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

    /// Appends a cluster along with per-member `PfamTier` bitmasks (`[u8; cluster.members.len()]`)
    /// so `VaultWriter::finish` emits a companion `.pdom` sidecar (`dom_sidecar_companion_path`).
    pub fn add_cluster_with_tiers(
        &mut self,
        mut cluster: IngestCluster,
        member_tiers: &[u8],
    ) -> anyhow::Result<()> {
        if crate::metadata::global_uniprot_reference().is_some() {
            for m in &mut cluster.members {
                crate::metadata::enrich_member_header_in_place(
                    &mut m.accession,
                    &m.description,
                    &mut m.tax_id,
                );
            }
        }
        if self.pending_tiers.is_empty() && !self.pending_clusters.is_empty() {
            for prev in &self.pending_clusters {
                self.pending_tiers.push_zero_tiers(prev.members.len());
            }
        }
        self.pending_tiers.push_cluster_tiers(member_tiers);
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

    /// Merges biological digests, updates writer sequence/residue counters, and dispatches
    /// `encoded_batch` to [`BackgroundCommitPipe`].
    pub fn submit_encoded_batch(
        &mut self,
        encoded_batch: Vec<EncodedCluster>,
    ) -> anyhow::Result<()> {
        self.submit_encoded_batch_with_tiers(encoded_batch, BatchTierMasks::new())
    }

    /// Merges biological digests, updates writer sequence/residue counters, and dispatches
    /// `encoded_batch` along with optional `batch_tiers` to [`BackgroundCommitPipe`].
    pub fn submit_encoded_batch_with_tiers(
        &mut self,
        encoded_batch: Vec<EncodedCluster>,
        batch_tiers: BatchTierMasks,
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
                batch_tiers,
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
        let tables = self
            .tables
            .get_or_insert_with(|| Box::new(Self::calibrate_tables(&self.pending_clusters)));
        let encoded_batch =
            encode_clusters_parallel(&self.pending_clusters, tables, self.curated_signal_peptide)?;
        let batch_tiers = std::mem::take(&mut self.pending_tiers);
        self.pending_clusters.clear();
        self.pending_seqs = 0;
        self.pending_residues = 0;
        self.pending_raw_bytes = 0;
        self.submit_encoded_batch_with_tiers(encoded_batch, batch_tiers)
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
        self.finish_returning_header(target_path).map(|_| ())
    }

    pub(crate) fn finish_returning_header(
        &mut self,
        target_path: &Path,
    ) -> anyhow::Result<RawHeader> {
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
            let mut st = self
                .sink_state
                .take()
                .ok_or_else(|| anyhow::anyhow!("VaultWriter already finished"))?;
            st.flush_deferred_singletons()?;
            st
        };
        if state.spool_dir.is_none()
            && let Some(ref dir) = self.spool_dir
        {
            state.assembled.meta_builder.set_spool_dir(dir.clone());
            state.spool_dir = Some(dir.clone());
        }
        // Release per-ingest hash interners before Section 4 finalization and streaming `.pdom`
        // CSR construction (`INV-PFAM39-RAM-BUDGET-2`).
        state.protein_stem_map = CompactStemInterner::new();
        state.family_map = HashMap::default();

        let prov_block = self.build_provenance_block()?;
        let tables = self
            .tables
            .get_or_insert_with(|| Box::new(FrozenStaticCdfTables::default_biological()));
        let bio_digest = self.bio_accumulator.finalize().map_or(
            prov_block.biological_content_digest,
            pvault_core::types::BiologicalContentDigest::to_bytes,
        );
        let mut dataset_uuid = [0u8; 16];
        dataset_uuid.copy_from_slice(&bio_digest[..16]);

        let family_mapping_mode = state.assembled.computed_family_mapping_mode();
        let mut meta_builder = std::mem::replace(
            &mut state.assembled.meta_builder,
            StreamingMetadataBuilder::new(self.header_codec),
        );
        if !meta_builder.has_taxonomy_fallback()
            && let Some(pvtax) =
                crate::taxonomy::TaxPvtaxView::auto_discover_for_vault_path(target_path)
        {
            meta_builder.set_taxonomy_fallback(pvtax);
        }
        meta_builder.set_family_mapping_mode(family_mapping_mode);
        let family_names = std::mem::take(&mut state.assembled.family_names);
        meta_builder.seal_and_flush_to_cold_pack(&mut state.assembled.delta_arena)?;

        let spool_dir = state.spool_dir.as_deref();
        let sec4_ctx = Section4FinalizeContext {
            meta_builder,
            family_names,
        };
        let syncmer_job = SyncmerShardFinalizeJob {
            raw_clusters: &mut state.assembled.raw_clusters,
            seq_dir: &mut state.assembled.seq_dir,
            centroid_arena: &mut state.assembled.centroid_arena,
            syncmer_index: &mut state.assembled.syncmer_index,
            biophys_index: &mut state.assembled.biophys_index,
            spool_dir,
        };
        let metadata_section = if rayon::current_num_threads() <= 1 {
            let meta = sec4_ctx.execute()?;
            syncmer_job.execute()?;
            meta
        } else {
            let (sec4_res, syncmer_res) =
                rayon::join(|| sec4_ctx.execute(), || syncmer_job.execute());
            let meta = sec4_res?;
            syncmer_res?;
            meta
        };

        let ctx = FinalizeWriteContext {
            tables,
            prov_block: &prov_block,
            entity_kind: self.entity_kind,
            curated_signal_peptide: self.curated_signal_peptide,
            dataset_uuid,
            num_seqs: state.current_seq_id as usize,
            metadata_section: &metadata_section,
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

    #[expect(
        clippy::cast_possible_truncation,
        reason = "multi_member_seq_end and num_non_centroids fit in usize on 64-bit host (<= u32::MAX)"
    )]
    fn compute_pinned_index_len(
        assembled: &AssembledClusterSections,
        num_seqs: usize,
        metadata_len: usize,
    ) -> u64 {
        let num_multi_clusters = assembled.raw_clusters.len();
        let multi_member_seq_end = assembled.multi_member_seq_end as usize;
        let num_non_centroids = multi_member_seq_end - num_multi_clusters;
        let escape_count = assembled.seq_dir.escape_count();
        let mut len = HEADER_PAGE_BYTES as u64;
        for sec_bytes in [
            expected_cluster_dir_byte_len(num_multi_clusters) as u64,
            expected_seq_dir_v2_byte_len_with_escapes(num_seqs, num_non_centroids, escape_count)
                as u64,
            assembled.centroid_arena.byte_len(),
            metadata_len as u64,
            assembled.syncmer_index.byte_len(),
            assembled.biophys_index.expected_byte_len() as u64,
        ] {
            len = align_up_u64(len, PAGE_ALIGN as u64) + sec_bytes;
        }
        align_up_u64(len, PAGE_ALIGN as u64)
    }

    fn write_pinned_index_streaming(
        writer: &mut BufWriter<File>,
        sections: &PinnedIndexSections<'_>,
    ) -> anyhow::Result<(u64, u32, RawHeader)> {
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
            entity_kind: sections.entity_kind.as_u8(),
            pad: [0; 6],
            flags: sections.flags,
            dataset_uuid: sections.dataset_uuid,
            num_seqs: sections.num_seqs,
            num_clusters: sections.num_clusters,
            num_multi_clusters: sections.num_multi_clusters,
            multi_member_seq_end: sections.multi_member_seq_end,
            total_residues: sections.total_residues,
            centroid_aa_bytes: sections.centroid_aa_bytes,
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

        Ok((index_end, header_crc, header))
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

    fn write_optional_pdom_sidecar(
        target_path: &Path,
        written_header: &RawHeader,
        assembled: &AssembledClusterSections,
    ) -> anyhow::Result<()> {
        if !assembled.has_tier_masks {
            return Ok(());
        }
        let pdom_path = dom_sidecar_companion_path(target_path);
        let cols = PdomSidecarColumns {
            domain_bounds: &assembled.domain_bounds,
            family_ids: &assembled.dom_family_ids,
            tier_masks: &assembled.tier_masks,
            seq_to_protein_id: &assembled.seq_to_protein_id,
            num_proteins: assembled.num_proteins,
        };
        let _stats = write_dom_sidecar_atomic_streaming(&pdom_path, written_header, &cols)?;
        Ok(())
    }

    #[inline]
    fn resolve_monolithic_header_flags(
        assembled: &AssembledClusterSections,
        curated_sp_mode: CuratedSignalPeptideMode,
    ) -> u64 {
        let mut flags = if assembled.seq_dir.escape_count() > 0 {
            HEADER_FLAG_HAS_LARGE_MEMBER_DELTAS
        } else {
            0
        };
        if curated_sp_mode.is_curated() {
            flags |= VAULT_FLAG_CURATED_SIGNAL_PEPTIDE;
        }
        flags
    }

    fn write_monolithic(
        target_path: &Path,
        ctx: &FinalizeWriteContext<'_>,
        assembled: &mut AssembledClusterSections,
    ) -> anyhow::Result<RawHeader> {
        let num_multi_clusters = assembled.raw_clusters.len();
        let num_clusters = assembled.total_clusters;
        let multi_member_seq_end = assembled.multi_member_seq_end;
        let raw_aa_bytes = assembled.centroid_arena.raw_aa_byte_len();
        let flags = Self::resolve_monolithic_header_flags(assembled, ctx.curated_signal_peptide);

        let index_total_bytes = Self::compute_pinned_index_len(
            assembled,
            ctx.num_seqs,
            ctx.metadata_section.byte_len(),
        );
        let (cold_payload_bytes, cold_payload_crc) = assembled.delta_arena.flush_payload_stats()?;

        let total_file_bytes = index_total_bytes + (core::mem::size_of::<RawFooter>() as u64);

        let tmp_path = staging_path(target_path);
        let guard = StagingTargetGuard::new_file(tmp_path.clone());
        let (header_crc, written_header) = {
            let file = File::create(&tmp_path)?;
            preallocate_file(
                &file,
                total_file_bytes.min(crate::spool::DEFAULT_SPOOL_EVICT_WINDOW_BYTES),
            );
            let mut writer = BufWriter::with_capacity(1024 * 1024, file);
            let (_, header_crc, written_header) = {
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
                        entity_kind: ctx.entity_kind,
                        flags,
                        dataset_uuid: ctx.dataset_uuid,
                        num_seqs: ctx.num_seqs as u64,
                        num_clusters,
                        num_multi_clusters: num_multi_clusters as u64,
                        multi_member_seq_end,
                        total_residues: assembled.total_residues,
                        centroid_aa_bytes: raw_aa_bytes,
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
                num_clusters,
                total_residues: assembled.total_residues,
                header_crc32c: header_crc,
                footer_crc32c: 0,
                reserved: [0; 16],
            };
            footer.footer_crc32c =
                crc32c::crc32c(&bytemuck::bytes_of(&footer)[..RAW_FOOTER_CRC_BYTES]);
            writer.write_all(bytemuck::bytes_of(&footer))?;
            writer.flush()?;
            let _ = writer.get_ref().set_len(total_file_bytes);
            writer.get_ref().sync_data()?;
            (header_crc, written_header)
        };

        let pack_path = pvpack_companion_path(target_path);
        let bio_digest = ctx.prov_block.biological_content_digest;
        assembled.delta_arena.finalize_to_path(
            &pack_path,
            ctx.num_seqs as u64,
            num_clusters,
            assembled.total_residues,
            header_crc,
            bio_digest,
        )?;

        Self::write_optional_pdom_sidecar(target_path, &written_header, assembled)?;

        fs::rename(&tmp_path, target_path)?;
        crate::spool::sync_parent_dir(target_path);
        guard.disarm();
        Ok(written_header)
    }
}

struct Section4FinalizeContext {
    meta_builder: StreamingMetadataBuilder,
    family_names: CsrStringSpool,
}

impl Section4FinalizeContext {
    fn execute(self) -> anyhow::Result<MetadataSectionOutput> {
        self.meta_builder
            .finish_spooled_with_pack(self.family_names, None)
    }
}

struct SyncmerShardFinalizeJob<'a> {
    raw_clusters: &'a mut ClusterDirSink,
    seq_dir: &'a mut SeqDirSink,
    centroid_arena: &'a mut CentroidArenaSink,
    syncmer_index: &'a mut SyncmerIndexSink,
    biophys_index: &'a mut BiophysIndexSink,
    spool_dir: Option<&'a Path>,
}

impl SyncmerShardFinalizeJob<'_> {
    fn execute(self) -> anyhow::Result<()> {
        let Self {
            raw_clusters,
            seq_dir,
            centroid_arena,
            syncmer_index,
            biophys_index,
            spool_dir,
        } = self;
        if rayon::current_num_threads() <= 1 {
            raw_clusters.finalize_section()?;
            seq_dir.finalize_section()?;
            centroid_arena.finalize_section()?;
            biophys_index.finalize_section()?;
            syncmer_index.finalize_section(spool_dir)
        } else {
            let ((res_core, res_biophys), res_syncmer) = rayon::join(
                || {
                    rayon::join(
                        || -> anyhow::Result<()> {
                            raw_clusters.finalize_section()?;
                            seq_dir.finalize_section()?;
                            centroid_arena.finalize_section()?;
                            Ok(())
                        },
                        || -> anyhow::Result<()> {
                            biophys_index.finalize_section()?;
                            Ok(())
                        },
                    )
                },
                || syncmer_index.finalize_section(spool_dir),
            );
            res_core?;
            res_biophys?;
            res_syncmer
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::LocalMmapStorage;
    use crate::reader::VaultReader;
    use pvault_core::types::{EntropyBin, Residue, SeqId, SequenceDelta, TaxId};

    fn build_multi_member_cluster(cluster_idx: usize, members_per_cluster: usize) -> IngestCluster {
        let centroid: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let mut members = Vec::with_capacity(members_per_cluster);
        members.push(IngestMember::centroid(
            format!("CENT_{cluster_idx:03}_HUMAN/1-20"),
            format!("Kinase family {cluster_idx} representative Tax=Homo sapiens TaxID=9606"),
            TaxId::new(9606),
            20,
        ));
        for m in 1..members_per_cluster {
            members.push(IngestMember::aligned_member(
                format!("MEM_{cluster_idx:03}_{m:03}_MOUSE/1-20"),
                format!("Kinase family {cluster_idx} member {m} Tax=Mus musculus TaxID=10090"),
                TaxId::new(10090),
                20,
                95,
                100,
                SequenceDelta {
                    start_pos: 0,
                    ops: Vec::new(),
                },
            ));
        }
        IngestCluster {
            family_accession: format!("PF{cluster_idx:05}"),
            family_id_name: format!("Fam_{cluster_idx:03}"),
            col_entropy_bins: vec![EntropyBin::Conserved; centroid.len()],
            centroid,
            members,
        }
    }

    fn verify_two_zone_planar_pvpack_mode(use_spool: bool) -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let vault_path = dir.path().join(if use_spool {
            "planar_spooled.pvault"
        } else {
            "planar_inmem.pvault"
        });
        let mut writer = if use_spool {
            VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(dir.path())
        } else {
            VaultWriter::new(TopologyMode::Monolithic)
        };

        // Commit 3 separate batches, each containing multi-member clusters (> 128 sequences per batch)
        // so that both MSA delta blocks and multiple 128-sequence HeaderPages are flushed in each batch.
        for batch_idx in 0..3usize {
            for c in 0..4usize {
                let cluster_idx = batch_idx * 4 + c;
                writer.add_cluster(build_multi_member_cluster(cluster_idx, 40))?;
            }
            writer.flush_pending_now()?;
        }
        writer.finish(&vault_path)?;

        let storage = LocalMmapStorage::open(&vault_path)?;
        let reader = VaultReader::open(storage)?;
        let index_view = reader.index_view();
        let clusters = index_view.clusters();
        assert_eq!(clusters.len(), 12);

        let meta = reader.metadata();
        let page_count = meta.header_page_count();
        assert_eq!(page_count, 4); // 12 * 40 = 480 sequences -> ceil(480 / 128) = 4 HeaderPages

        let mut max_delta_end = 64u64;
        for c_idx in 0..clusters.len() {
            let c = clusters.get(c_idx).expect("cluster meta");
            assert!(c.delta_block_len > 0);
            assert!(c.delta_block_offset >= 64);
            let delta_end = c.delta_block_offset + u64::from(c.delta_block_len);
            if delta_end > max_delta_end {
                max_delta_end = delta_end;
            }
        }

        let (first_page_off, first_page_len) =
            meta.page_external_pack_span(0).expect("page 0 span");
        assert!(first_page_len > 0);
        // Zone 1 (`[64 .. max_delta_end)`) must strictly precede Zone 2 (`[first_page_off ..)`).
        assert!(
            max_delta_end <= first_page_off as u64,
            "INV-PVPACK-PLANAR-SOA violated: max_delta_end ({max_delta_end}) > first_page_off ({first_page_off})"
        );

        // Every HeaderPage in Zone 2 must be strictly contiguous and byte-adjacent (`pack_off(p+1) == pack_off(p) + comp_len(p)`).
        let mut expected_next_off = first_page_off + first_page_len;
        for page_idx in 1..page_count {
            let (off, len) = meta
                .page_external_pack_span(page_idx)
                .expect("page span exists");
            assert!(len > 0);
            assert_eq!(
                off,
                expected_next_off,
                "HeaderPage {page_idx} is not byte-adjacent to HeaderPage {}",
                page_idx - 1
            );
            expected_next_off = off + len;
        }

        // Verify full description round-trip and substring scan across the planar Zone 2 pages.
        let sid0 = SeqId::new(0).expect("sid0");
        assert_eq!(
            meta.get_description(sid0)?,
            "Kinase family 0 representative Tax=Homo sapiens TaxID=9606"
        );
        let hits = meta.scan_description_contains("Kinase family 11 member 39")?;
        assert_eq!(hits.len(), 1);
        assert!(hits.contains(479));
        Ok(())
    }

    #[test]
    fn test_planar_two_zone_pvpack_deinterleaves_deltas_and_header_pages() -> anyhow::Result<()> {
        verify_two_zone_planar_pvpack_mode(false)?;
        verify_two_zone_planar_pvpack_mode(true)?;
        Ok(())
    }

    fn parse_res_vec(s: &str) -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid residue"))
            .collect()
    }

    fn make_singleton_ingest_cluster(acc: &str, seq: Vec<Residue>) -> IngestCluster {
        let len = u16::try_from(seq.len()).expect("len fits u16");
        IngestCluster {
            family_accession: acc.to_owned(),
            family_id_name: acc.to_owned(),
            col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
            centroid: seq,
            members: vec![IngestMember::centroid(
                acc.to_owned(),
                format!("Synthetic {acc}"),
                TaxId::new(9606),
                len,
            )],
        }
    }

    fn make_overflow_multi_member_cluster() -> IngestCluster {
        // Centroid: 3,600 Gly (light ~205 kDa -> cluster_mean_res_mass_q low, so member_mw_deca_da < u16::MAX)
        // Member 1: 3,600 Trp (heavy ~670 kDa > 655,350 Da + trp_tyr=3600 + a280>5.10) via n_prefix overhang!
        // Member 2: 320 Cys + 320 Pro via n_prefix overhang!
        let centroid = parse_res_vec(&"G".repeat(3_600));
        let mut m_heavy = IngestMember::aligned_member(
            "HEAVY_TRP_MEMBER".to_owned(),
            "Heavy Trp member in light Gly cluster".to_owned(),
            TaxId::new(9606),
            3_600,
            10,
            10,
            SequenceDelta {
                start_pos: 0,
                ops: vec![pvault_core::types::DeltaOp::Delete {
                    len: core::num::NonZeroU16::new(3_599).expect("non-zero"),
                }],
            },
        );
        m_heavy.n_prefix = parse_res_vec(&"W".repeat(3_599));

        let mut m_cys_pro = IngestMember::aligned_member(
            "CYS_PRO_MEMBER".to_owned(),
            "High Cys and Pro member".to_owned(),
            TaxId::new(9606),
            640,
            10,
            10,
            SequenceDelta {
                start_pos: 0,
                ops: vec![pvault_core::types::DeltaOp::Delete {
                    len: core::num::NonZeroU16::new(3_599).expect("non-zero"),
                }],
            },
        );
        m_cys_pro.n_prefix = parse_res_vec(&format!("{}{}", "C".repeat(300), "P".repeat(339)));

        IngestCluster {
            family_accession: "OVF_MULTI".to_owned(),
            family_id_name: "OVF_MULTI".to_owned(),
            col_entropy_bins: vec![EntropyBin::Conserved; centroid.len()],
            centroid,
            members: vec![
                IngestMember::centroid(
                    "LIGHT_GLY_CENTROID".to_owned(),
                    "Light Gly centroid".to_owned(),
                    TaxId::new(9606),
                    3_600,
                ),
                m_heavy,
                m_cys_pro,
            ],
        }
    }

    fn verify_pvovf1_roundtrip_mode(use_spool: bool) -> anyhow::Result<()> {
        use pvault_core::biophysics::{BiophysicsSummaryDto, MW_OVERFLOW_THRESHOLD_DA};

        let dir = tempfile::tempdir()?;
        let vault_path = dir.path().join(if use_spool {
            "ovf_spooled.pvault"
        } else {
            "ovf_inmem.pvault"
        });
        let mut writer = if use_spool {
            VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(dir.path())
        } else {
            VaultWriter::new(TopologyMode::Monolithic)
        };

        // Range A multi-member cluster (seq 0 = Gly centroid, seq 1 = heavy Trp, seq 2 = Cys+Pro)
        writer.add_cluster(make_overflow_multi_member_cluster())?;
        // Range B singletons (reordered after Range A through SingletonSpool):
        writer.add_cluster(make_singleton_ingest_cluster(
            "S_IDR",
            parse_res_vec(&"GGSS".repeat(100)),
        ))?;
        writer.add_cluster(make_singleton_ingest_cluster(
            "S_TM16",
            parse_res_vec(&"LLLLLLLLLLLLLLLLLLLLLKDKDKDKDKDKD".repeat(16)),
        ))?;
        writer.add_cluster(make_singleton_ingest_cluster(
            "S_CC8",
            parse_res_vec(&format!("{}{}", "LKELEEK".repeat(5), "PPPPPGGGGGPPPPP").repeat(8)),
        ))?;
        writer.add_cluster(make_singleton_ingest_cluster(
            "S_NEG_CHARGE",
            parse_res_vec(&"D".repeat(150)),
        ))?;
        writer.add_cluster(make_singleton_ingest_cluster(
            "S_GIANT_LYS",
            parse_res_vec(&"K".repeat(4_000)),
        ))?;
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let view = reader.index_view();
        let soa = view.soa_biophys().expect("SoaBiophysView present");
        let ovf = soa.overflow().expect("PVOVF1 overflow sub-arena present");
        let seq_lens = view.seq_dir().seq_lens();
        let cluster_offsets = view.clusters().seq_offsets();

        // Heavy Trp member (seq 1) in light Gly cluster: MW completeness + trp_tyr + a280 hydration
        let mw_heavy = ovf.lookup_mw_da(1).expect("heavy member MW overflow");
        assert!(mw_heavy > MW_OVERFLOW_THRESHOLD_DA);
        assert_eq!(ovf.lookup_trp_tyr(1), Some(3_599));
        assert!(ovf.lookup_a280_x100(1).expect("a280") > 2_000);
        let dto_heavy = BiophysicsSummaryDto::from_soa_quantized_with_clusters(
            &soa,
            1,
            seq_lens[1],
            cluster_offsets,
        )
        .expect("dto_heavy");
        assert_eq!(dto_heavy.trp_tyr_count, 3_599);
        assert!(dto_heavy.a280_01pct > 20.0);
        assert!((f64::from(dto_heavy.mw_da) - f64::from(mw_heavy)).abs() <= 1.0);

        // Cys+Pro member (seq 2): exact cys/pro + cys_pct/pro_pct hydration
        assert_eq!(ovf.lookup_cys(2), Some(300));
        assert_eq!(ovf.lookup_pro(2), Some(339));
        let dto_cp = BiophysicsSummaryDto::from_soa_quantized_with_clusters(
            &soa,
            2,
            seq_lens[2],
            cluster_offsets,
        )
        .expect("dto_cp");
        assert_eq!(dto_cp.cys_count, 300);
        assert_eq!(dto_cp.pro_count, 339);
        assert!((dto_cp.pro_pct - 52.97).abs() < 0.05);

        // Range B singletons (seq 3..=7)
        assert!(soa.exact_longest_idr(3) >= 300);
        assert_eq!(ovf.lookup_tm_helices(4), Some(16));
        assert!(ovf.lookup_coiled_coils(5).expect("cc") >= 8);
        assert!(ovf.lookup_charge_x10(6).expect("neg charge") <= -1_400);
        let giant_charge = ovf.lookup_charge_x10(7).expect("giant pos charge");
        assert!(giant_charge > i32::from(i16::MAX));
        let dto_tm = BiophysicsSummaryDto::from_soa_quantized_with_clusters(
            &soa,
            4,
            seq_lens[4],
            cluster_offsets,
        )
        .expect("dto_tm");
        assert_eq!(dto_tm.tm_helices, 16);
        let dto_lys = BiophysicsSummaryDto::from_soa_quantized_with_clusters(
            &soa,
            7,
            seq_lens[7],
            cluster_offsets,
        )
        .expect("dto_lys");
        assert!(dto_lys.net_charge_ph74 > 3_500.0);
        Ok(())
    }

    #[test]
    fn test_pvovf1_vault_writer_inmem_and_spooled_roundtrip() -> anyhow::Result<()> {
        verify_pvovf1_roundtrip_mode(false)?;
        verify_pvovf1_roundtrip_mode(true)?;
        Ok(())
    }

    fn write_rebound_vault_and_pack(
        src_pack_path: &Path,
        dst_vault_path: &Path,
        mut vault_bytes: Vec<u8>,
        hdr: &mut RawHeader,
    ) -> anyhow::Result<()> {
        use crate::format::{
            RawPvpackFooter, RawPvpackHeader, compute_pvpack_footer_crc32c,
            compute_pvpack_header_crc32c,
        };
        let hdr_len = core::mem::size_of::<RawHeader>();
        let new_hdr_crc = compute_header_crc32c(hdr);
        hdr.descriptor_mut(SectionKind::Header).crc32c = new_hdr_crc;
        vault_bytes[..hdr_len].copy_from_slice(bytemuck::bytes_of(hdr));
        let ftr_start = vault_bytes.len() - 64;
        let mut ftr: RawFooter = bytemuck::pod_read_unaligned(&vault_bytes[ftr_start..]);
        ftr.header_crc32c = new_hdr_crc;
        ftr.footer_crc32c = crc32c::crc32c(&bytemuck::bytes_of(&ftr)[..RAW_FOOTER_CRC_BYTES]);
        vault_bytes[ftr_start..].copy_from_slice(bytemuck::bytes_of(&ftr));
        fs::write(dst_vault_path, &vault_bytes)?;

        let mut pack_bytes = fs::read(src_pack_path)?;
        let mut pack_hdr: RawPvpackHeader = bytemuck::pod_read_unaligned(&pack_bytes[..64]);
        pack_hdr.header_crc32c = new_hdr_crc;
        pack_hdr.pack_header_crc32c = compute_pvpack_header_crc32c(&pack_hdr);
        pack_bytes[..64].copy_from_slice(bytemuck::bytes_of(&pack_hdr));
        let pack_ftr_start = pack_bytes.len() - 64;
        let mut pack_ftr: RawPvpackFooter =
            bytemuck::pod_read_unaligned(&pack_bytes[pack_ftr_start..]);
        pack_ftr.header_crc32c = new_hdr_crc;
        pack_ftr.footer_crc32c = compute_pvpack_footer_crc32c(&pack_ftr);
        pack_bytes[pack_ftr_start..].copy_from_slice(bytemuck::bytes_of(&pack_ftr));
        fs::write(pvpack_companion_path(dst_vault_path), &pack_bytes)?;
        Ok(())
    }

    #[test]
    fn test_pvovf1_zero_overflow_legacy_compat_and_corrupt_rejection() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let vault_path = dir.path().join("zero_ovf.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        writer.add_cluster(make_singleton_ingest_cluster(
            "SMALL_SEQ",
            parse_res_vec("ACDEFGHIKLMNPQRSTVWY"),
        ))?;
        writer.finish(&vault_path)?;

        // 1. Fresh vault with 0 overflows still writes a 64 B PVOVF1 header with all 0 counts
        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let ovf = reader
            .index_view()
            .soa_biophys()
            .expect("soa")
            .overflow()
            .expect("0-overflow PVOVF1 header");
        assert_eq!(ovf.total_entries(), 0);
        assert!(ovf.cys_entries().0.is_empty());

        let src_pack = pvpack_companion_path(&vault_path);
        let raw_orig = fs::read(&vault_path)?;
        let hdr_len = core::mem::size_of::<RawHeader>();

        // 2. Strip the 64 B PVOVF1 tail to simulate a legacy pre-PVOVF1 PVSOA21 vault -> opens cleanly with overflow() == None
        let mut hdr: RawHeader = bytemuck::pod_read_unaligned(&raw_orig[..hdr_len]);
        let sec6 = hdr.descriptor_mut(SectionKind::BiophysIndex);
        sec6.byte_len -= 64;
        let s6_start = usize::try_from(sec6.offset)?;
        let s6_end = s6_start + usize::try_from(sec6.byte_len)?;
        sec6.crc32c = crc32c::crc32c(&raw_orig[s6_start..s6_end]);
        let legacy_path = dir.path().join("legacy_pvsoa21.pvault");
        write_rebound_vault_and_pack(&src_pack, &legacy_path, raw_orig.clone(), &mut hdr)?;
        let legacy_reader = VaultReader::open(LocalMmapStorage::open(&legacy_path)?)?;
        assert!(
            legacy_reader
                .index_view()
                .soa_biophys()
                .expect("legacy soa")
                .overflow()
                .is_none()
        );

        // 3. Corrupt PVOVF1 magic while keeping valid Section 6 + header + footer + pack CRCs -> fails closed!
        let mut corrupt = raw_orig;
        let mut c_hdr: RawHeader = bytemuck::pod_read_unaligned(&corrupt[..hdr_len]);
        let c_sec6 = c_hdr.descriptor_mut(SectionKind::BiophysIndex);
        let c_start = usize::try_from(c_sec6.offset)?;
        let c_end = c_start + usize::try_from(c_sec6.byte_len)?;
        corrupt[c_end - 64] = b'Z';
        c_sec6.crc32c = crc32c::crc32c(&corrupt[c_start..c_end]);
        let corrupt_path = dir.path().join("corrupt_pvovf1.pvault");
        write_rebound_vault_and_pack(&src_pack, &corrupt_path, corrupt, &mut c_hdr)?;
        let err = LocalMmapStorage::open(&corrupt_path)
            .and_then(VaultReader::open)
            .err()
            .expect("corrupted PVOVF1 must fail closed");
        assert!(
            err.to_string().contains("PVOVF1"),
            "unexpected error: {err}"
        );
        Ok(())
    }
}
