//! Bounded-Memory & Spooled Section Sinks for `.pvault` Container Construction (`pvault_storage::writer::sinks`).

use crate::format::{CACHE_LINE_ALIGN, ENT_CHECKPOINT_STRIDE, align_up};
use crate::metadata::{
    CsrStringSpool, FamilyMappingMode, HeaderPageCodec, StreamingMetadataBuilder,
};
use crate::spool::{BufTempFile, ColdPackSink, CrcSpool, SectionPayload, write_zero_padding};
use crate::syncmer_index::SyncmerIndexSink;
use pvault_core::types::{
    ClusterDeltaOffset, RawClusterBiophysZone, RawClusterMeta, RawSeqBiophys, RawSeqEntry,
    SEQ_CHECKPOINT_STRIDE, aligned_seq_biophys_byte_len, aligned_seq_entries_byte_len,
};
use std::io::Write;
use std::path::Path;

/// Mutually exclusive state machine for Section 1 (`Cluster Directory`) accumulation.
pub(super) enum ClusterDirSink {
    InMemory(Vec<RawClusterMeta>),
    Spooled { spool: CrcSpool, count: usize },
}

impl ClusterDirSink {
    pub(super) fn new() -> Self {
        Self::InMemory(Vec::new())
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::InMemory(v) => v.len(),
            Self::Spooled { count, .. } => *count,
        }
    }

    pub(super) fn append(
        &mut self,
        meta: RawClusterMeta,
        spool_dir: Option<&Path>,
        spool_threshold: usize,
    ) -> std::io::Result<()> {
        if let Self::InMemory(vec) = self
            && let Some(dir) = spool_dir
            && vec.len() + 1 >= spool_threshold
        {
            let mut spool = CrcSpool::create(dir)?;
            if !vec.is_empty() {
                spool.writer_mut().write_all(bytemuck::cast_slice(vec))?;
            }
            let count = vec.len();
            *self = Self::Spooled { spool, count };
        }

        match self {
            Self::InMemory(vec) => {
                vec.push(meta);
                Ok(())
            }
            Self::Spooled { spool, count } => {
                spool.writer_mut().write_all(bytemuck::bytes_of(&meta))?;
                *count += 1;
                Ok(())
            }
        }
    }

    pub(super) fn finalize_section(&mut self) -> std::io::Result<()> {
        if let Self::Spooled { spool, .. } = self {
            spool.flush_stats()?;
        }
        Ok(())
    }

    pub(super) fn as_payload(&self) -> SectionPayload<'_> {
        match self {
            Self::InMemory(vec) => SectionPayload::Slice(bytemuck::cast_slice(vec)),
            Self::Spooled { spool, .. } => {
                let inner = spool.writer_ref();
                SectionPayload::Spool {
                    file: &inner.file,
                    byte_len: inner.byte_len,
                    crc32c: inner.crc32c,
                }
            }
        }
    }
}

/// Mutually exclusive state machine for Section 3 (`CentroidArena`) accumulation.
///
/// De-interleaves 5-bit packed centroid amino acids (`aa_sub_arena`) from 2-bit packed Shannon
/// entropy bins (`ent_sub_arena`) with a 32-cluster stride checkpoint table (`ent_checkpoints`).
enum CentroidBacking {
    InMemory(Vec<u8>),
    Spooled(CrcSpool),
}

pub(super) struct CentroidArenaSink {
    aa_total_bytes: u64,
    aa_backing: CentroidBacking,
    ent_total_bytes: u64,
    ent_checkpoints: Vec<u64>,
    cluster_count: usize,
    ent_mem: Vec<u8>,
    ent_spool: Option<BufTempFile>,
    finalized: bool,
}

impl CentroidArenaSink {
    pub(super) fn new() -> Self {
        Self {
            aa_total_bytes: 0,
            aa_backing: CentroidBacking::InMemory(Vec::new()),
            ent_total_bytes: 0,
            ent_checkpoints: Vec::new(),
            cluster_count: 0,
            ent_mem: Vec::new(),
            ent_spool: None,
            finalized: false,
        }
    }

    pub(super) const fn byte_len(&self) -> u64 {
        self.aa_total_bytes
    }

    pub(super) fn append(
        &mut self,
        aa_block: &[u8],
        ent_block: &[u8],
        spool_dir: Option<&Path>,
        spool_threshold_bytes: usize,
    ) -> std::io::Result<u64> {
        let offset = self.aa_total_bytes;
        self.aa_total_bytes += aa_block.len() as u64;
        if let CentroidBacking::InMemory(vec) = &self.aa_backing
            && let Some(dir) = spool_dir
            && vec.len() + aa_block.len() >= spool_threshold_bytes
        {
            let mut spool = CrcSpool::create(dir)?;
            if !vec.is_empty() {
                spool.writer_mut().write_all(vec)?;
            }
            self.aa_backing = CentroidBacking::Spooled(spool);
        }

        match &mut self.aa_backing {
            CentroidBacking::InMemory(vec) => {
                vec.extend_from_slice(aa_block);
            }
            CentroidBacking::Spooled(spool) => {
                spool.writer_mut().write_all(aa_block)?;
            }
        }

        if self.cluster_count.is_multiple_of(ENT_CHECKPOINT_STRIDE) {
            self.ent_checkpoints.push(self.ent_total_bytes);
        }
        self.cluster_count += 1;
        self.ent_total_bytes += ent_block.len() as u64;

        if self.ent_spool.is_none()
            && let Some(dir) = spool_dir
            && self.ent_mem.len() + ent_block.len() >= spool_threshold_bytes
        {
            let mut spool = BufTempFile::create(dir)?;
            if !self.ent_mem.is_empty() {
                spool.writer.write_all(&self.ent_mem)?;
                self.ent_mem = Vec::new();
            }
            self.ent_spool = Some(spool);
        }

        if let Some(spool) = &mut self.ent_spool {
            spool.writer.write_all(ent_block)?;
        } else {
            self.ent_mem.extend_from_slice(ent_block);
        }

        Ok(offset)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Section 3 CentroidArena sub-arena sizes fit in 64-bit host usize"
    )]
    pub(super) fn finalize_section(&mut self) -> std::io::Result<()> {
        if self.finalized {
            if let CentroidBacking::Spooled(spool) = &mut self.aa_backing {
                spool.flush_stats()?;
            }
            return Ok(());
        }
        self.finalized = true;
        if self.cluster_count == 0 {
            if let CentroidBacking::Spooled(spool) = &mut self.aa_backing {
                spool.flush_stats()?;
            }
            return Ok(());
        }

        let aa_raw_end = self.aa_total_bytes as usize;
        let cp_table_start = align_up(aa_raw_end, CACHE_LINE_ALIGN);
        let pad1 = cp_table_start - aa_raw_end;
        let cp_bytes: &[u8] = bytemuck::cast_slice(&self.ent_checkpoints);
        let cp_table_end = cp_table_start + cp_bytes.len();
        let ent_arena_start = align_up(cp_table_end, CACHE_LINE_ALIGN);
        let pad2 = ent_arena_start - cp_table_end;
        let total_unaligned = ent_arena_start + (self.ent_total_bytes as usize);
        let total_aligned = align_up(total_unaligned, CACHE_LINE_ALIGN);
        let pad3 = total_aligned - total_unaligned;

        match &mut self.aa_backing {
            CentroidBacking::InMemory(vec) => {
                vec.reserve(total_aligned.saturating_sub(vec.len()));
                vec.resize(cp_table_start, 0);
                vec.extend_from_slice(cp_bytes);
                vec.resize(ent_arena_start, 0);
                if let Some(ent_spool) = self.ent_spool.take() {
                    let mut reader = ent_spool.into_reader()?;
                    std::io::copy(&mut reader, vec)?;
                } else {
                    vec.extend_from_slice(&self.ent_mem);
                    self.ent_mem = Vec::new();
                }
                vec.resize(total_aligned, 0);
            }
            CentroidBacking::Spooled(spool) => {
                write_zero_padding(spool.writer_mut(), pad1)?;
                spool.writer_mut().write_all(cp_bytes)?;
                write_zero_padding(spool.writer_mut(), pad2)?;
                if let Some(ent_spool) = self.ent_spool.take() {
                    let mut reader = ent_spool.into_reader()?;
                    std::io::copy(&mut reader, spool.writer_mut())?;
                } else {
                    spool.writer_mut().write_all(&self.ent_mem)?;
                    self.ent_mem = Vec::new();
                }
                write_zero_padding(spool.writer_mut(), pad3)?;
                spool.flush_stats()?;
            }
        }
        self.aa_total_bytes = total_aligned as u64;
        self.ent_checkpoints = Vec::new();
        Ok(())
    }

    pub(super) fn as_payload(&self) -> SectionPayload<'_> {
        match &self.aa_backing {
            CentroidBacking::InMemory(vec) => SectionPayload::Slice(vec),
            CentroidBacking::Spooled(spool) => {
                let inner = spool.writer_ref();
                SectionPayload::Spool {
                    file: &inner.file,
                    byte_len: inner.byte_len,
                    crc32c: inner.crc32c,
                }
            }
        }
    }
}

/// Mutually exclusive state machine for Section 2 (`Sequence Directory`) storage (`[RawSeqEntry; N]`
/// followed by `[ClusterDeltaOffset; ceil(N / 16)]`).
enum SeqDirBacking {
    InMemory {
        entries: Vec<RawSeqEntry>,
        serialized: Vec<u8>,
    },
    Spooled {
        spool: CrcSpool,
        checkpoints_flushed: bool,
    },
}

pub(super) struct SeqDirSink {
    seq_count: usize,
    checkpoints: Vec<ClusterDeltaOffset>,
    backing: SeqDirBacking,
}

impl SeqDirSink {
    pub(super) fn new() -> Self {
        Self {
            seq_count: 0,
            checkpoints: Vec::new(),
            backing: SeqDirBacking::InMemory {
                entries: Vec::new(),
                serialized: Vec::new(),
            },
        }
    }

    pub(super) fn append_cluster_entries(
        &mut self,
        cluster_entries: &[RawSeqEntry],
        local_delta_offsets: &[ClusterDeltaOffset],
        spool_dir: Option<&Path>,
    ) -> std::io::Result<()> {
        debug_assert_eq!(cluster_entries.len(), local_delta_offsets.len());
        if cluster_entries.is_empty() {
            return Ok(());
        }

        let rem = self.seq_count % SEQ_CHECKPOINT_STRIDE;
        let first_idx = if rem == 0 {
            0
        } else {
            SEQ_CHECKPOINT_STRIDE - rem
        };
        for &offset in local_delta_offsets
            .iter()
            .skip(first_idx)
            .step_by(SEQ_CHECKPOINT_STRIDE)
        {
            self.checkpoints.push(offset);
        }
        self.seq_count += cluster_entries.len();

        if let SeqDirBacking::InMemory { entries, .. } = &self.backing
            && let Some(dir) = spool_dir
        {
            let mut spool = CrcSpool::create(dir)?;
            if !entries.is_empty() {
                spool
                    .writer_mut()
                    .write_all(bytemuck::cast_slice(entries))?;
            }
            self.backing = SeqDirBacking::Spooled {
                spool,
                checkpoints_flushed: false,
            };
        }

        match &mut self.backing {
            SeqDirBacking::InMemory { entries, .. } => {
                entries.extend_from_slice(cluster_entries);
                Ok(())
            }
            SeqDirBacking::Spooled { spool, .. } => spool
                .writer_mut()
                .write_all(bytemuck::cast_slice(cluster_entries)),
        }
    }

    pub(super) fn finalize_section(&mut self) -> std::io::Result<()> {
        let cp_bytes: &[u8] = bytemuck::cast_slice(&self.checkpoints);
        let entries_bytes_len = self.seq_count * core::mem::size_of::<RawSeqEntry>();
        let aligned_entries_len = aligned_seq_entries_byte_len(self.seq_count);
        let pad_len = aligned_entries_len - entries_bytes_len;
        match &mut self.backing {
            SeqDirBacking::InMemory {
                entries,
                serialized,
            } => {
                let entry_bytes: &[u8] = bytemuck::cast_slice(entries);
                let expected = aligned_entries_len + cp_bytes.len();
                if serialized.len() != expected {
                    serialized.clear();
                    serialized.reserve_exact(expected);
                    serialized.extend_from_slice(entry_bytes);
                    serialized.resize(aligned_entries_len, 0);
                    serialized.extend_from_slice(cp_bytes);
                }
                Ok(())
            }
            SeqDirBacking::Spooled {
                spool,
                checkpoints_flushed,
            } => {
                if !*checkpoints_flushed {
                    if pad_len > 0 {
                        write_zero_padding(spool.writer_mut(), pad_len)?;
                    }
                    if !cp_bytes.is_empty() {
                        spool.writer_mut().write_all(cp_bytes)?;
                    }
                    *checkpoints_flushed = true;
                }
                spool.flush_stats()?;
                Ok(())
            }
        }
    }

    pub(super) fn as_payload(&self) -> SectionPayload<'_> {
        match &self.backing {
            SeqDirBacking::InMemory { serialized, .. } => SectionPayload::Slice(serialized),
            SeqDirBacking::Spooled { spool, .. } => {
                let inner = spool.writer_ref();
                SectionPayload::Spool {
                    file: &inner.file,
                    byte_len: inner.byte_len,
                    crc32c: inner.crc32c,
                }
            }
        }
    }
}

/// Mutually exclusive state machine for Section 6 (`BiophysIndex`) storage (`pad64([RawSeqBiophys; num_seqs])`
/// followed by `[RawClusterBiophysZone; num_clusters]`, `INV-BIOPHYS-INGEST-SPOOL`).
enum BiophysIndexBacking {
    InMemory {
        members: Vec<RawSeqBiophys>,
        zones: Vec<RawClusterBiophysZone>,
        serialized: Vec<u8>,
    },
    Spooled {
        member_spool: CrcSpool,
        zone_spool: Option<BufTempFile>,
        zones_flushed: bool,
    },
}

pub(super) struct BiophysIndexSink {
    seq_count: usize,
    cluster_count: usize,
    backing: BiophysIndexBacking,
}

impl BiophysIndexSink {
    pub(super) fn new() -> Self {
        Self {
            seq_count: 0,
            cluster_count: 0,
            backing: BiophysIndexBacking::InMemory {
                members: Vec::new(),
                zones: Vec::new(),
                serialized: Vec::new(),
            },
        }
    }

    pub(super) fn append_cluster_biophys(
        &mut self,
        member_biophys: &[RawSeqBiophys],
        zone: RawClusterBiophysZone,
        spool_dir: Option<&Path>,
    ) -> std::io::Result<()> {
        if member_biophys.is_empty() {
            return Ok(());
        }
        self.seq_count += member_biophys.len();
        self.cluster_count += 1;

        if let BiophysIndexBacking::InMemory { members, zones, .. } = &self.backing
            && let Some(dir) = spool_dir
        {
            let mut member_spool = CrcSpool::create(dir)?;
            if !members.is_empty() {
                member_spool
                    .writer_mut()
                    .write_all(bytemuck::cast_slice(members))?;
            }
            let mut zone_spool = BufTempFile::create(dir)?;
            if !zones.is_empty() {
                zone_spool.writer.write_all(bytemuck::cast_slice(zones))?;
            }
            self.backing = BiophysIndexBacking::Spooled {
                member_spool,
                zone_spool: Some(zone_spool),
                zones_flushed: false,
            };
        }

        match &mut self.backing {
            BiophysIndexBacking::InMemory { members, zones, .. } => {
                members.extend_from_slice(member_biophys);
                zones.push(zone);
                Ok(())
            }
            BiophysIndexBacking::Spooled {
                member_spool,
                zone_spool,
                ..
            } => {
                member_spool
                    .writer_mut()
                    .write_all(bytemuck::cast_slice(member_biophys))?;
                if let Some(zs) = zone_spool {
                    zs.writer.write_all(bytemuck::bytes_of(&zone))?;
                }
                Ok(())
            }
        }
    }

    pub(super) fn finalize_section(&mut self) -> std::io::Result<()> {
        let members_bytes_len = self.seq_count * core::mem::size_of::<RawSeqBiophys>();
        let aligned_members_len = aligned_seq_biophys_byte_len(self.seq_count);
        let pad_len = aligned_members_len - members_bytes_len;

        match &mut self.backing {
            BiophysIndexBacking::InMemory {
                members,
                zones,
                serialized,
            } => {
                let member_bytes: &[u8] = bytemuck::cast_slice(members);
                let zone_bytes: &[u8] = bytemuck::cast_slice(zones);
                let expected = aligned_members_len + zone_bytes.len();
                if serialized.len() != expected {
                    serialized.clear();
                    serialized.reserve_exact(expected);
                    serialized.extend_from_slice(member_bytes);
                    serialized.resize(aligned_members_len, 0);
                    serialized.extend_from_slice(zone_bytes);
                }
                Ok(())
            }
            BiophysIndexBacking::Spooled {
                member_spool,
                zone_spool,
                zones_flushed,
            } => {
                if !*zones_flushed {
                    if pad_len > 0 {
                        write_zero_padding(member_spool.writer_mut(), pad_len)?;
                    }
                    if let Some(zs) = zone_spool.take() {
                        let mut reader = zs.into_reader()?;
                        std::io::copy(&mut reader, member_spool.writer_mut())?;
                    }
                    *zones_flushed = true;
                }
                member_spool.flush_stats()?;
                Ok(())
            }
        }
    }

    pub(super) fn as_payload(&self) -> SectionPayload<'_> {
        match &self.backing {
            BiophysIndexBacking::InMemory { serialized, .. } => SectionPayload::Slice(serialized),
            BiophysIndexBacking::Spooled { member_spool, .. } => {
                let inner = member_spool.writer_ref();
                SectionPayload::Spool {
                    file: &inner.file,
                    byte_len: inner.byte_len,
                    crc32c: inner.crc32c,
                }
            }
        }
    }
}

pub(super) struct AssembledClusterSections {
    pub(super) raw_clusters: ClusterDirSink,
    pub(super) seq_dir: SeqDirSink,
    pub(super) centroid_arena: CentroidArenaSink,
    pub(super) meta_builder: StreamingMetadataBuilder,
    pub(super) syncmer_index: SyncmerIndexSink,
    pub(super) biophys_index: BiophysIndexSink,
    pub(super) family_names: CsrStringSpool,
    pub(super) all_clusters_1to1_family: bool,
    pub(super) all_families_match_centroid: bool,
    pub(super) delta_arena: ColdPackSink,
    pub(super) total_residues: u64,
}

impl AssembledClusterSections {
    pub(super) fn new() -> Self {
        Self {
            raw_clusters: ClusterDirSink::new(),
            seq_dir: SeqDirSink::new(),
            centroid_arena: CentroidArenaSink::new(),
            meta_builder: StreamingMetadataBuilder::new(HeaderPageCodec::Lz4),
            syncmer_index: SyncmerIndexSink::new(),
            biophys_index: BiophysIndexSink::new(),
            family_names: CsrStringSpool::new(),
            all_clusters_1to1_family: true,
            all_families_match_centroid: true,
            delta_arena: ColdPackSink::new(),
            total_residues: 0,
        }
    }

    pub(super) fn computed_family_mapping_mode(&self) -> FamilyMappingMode {
        if self.raw_clusters.len() == 0 || !self.all_clusters_1to1_family {
            FamilyMappingMode::GeneralDisjointBitmaps
        } else if self.all_families_match_centroid {
            FamilyMappingMode::IdentityClusterCentroid
        } else {
            FamilyMappingMode::ExplicitFamilyNames
        }
    }
}
