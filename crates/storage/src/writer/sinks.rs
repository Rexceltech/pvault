//! Bounded-Memory & Spooled Section Sinks for `.pvault` Container Construction (`pvault_storage::writer::sinks`).

use crate::format::{CACHE_LINE_ALIGN, ENT_CHECKPOINT_STRIDE, align_up};
use crate::metadata::{
    CsrStringSpool, FamilyMappingMode, HeaderPageCodec, StreamingMetadataBuilder,
};
use crate::spool::{BufTempFile, ColdPackSink, CrcSpool, SectionPayload, write_zero_padding};
use crate::syncmer_index::SyncmerIndexSink;
use pvault_core::biophysics::SoaBiophysView;
use pvault_core::types::{
    BIOPHYS_SOA_COLUMN_COUNT, CANONICAL_SEQ_CHECKPOINT_STRIDE, ClusterDeltaOffset, EditZoneMask,
    PVSOA_BIOPHYS_MAGIC, RawBiophysColumnDesc, RawClusterBiophysZone, RawClusterMeta,
    RawMemberDeltaEntry, RawSeqBiophys, RawSeqEntry, RawSoaBiophysHeader, SEQ_CHECKPOINT_STRIDE,
    aligned_member_deltas_byte_len, aligned_member_edit_zones_byte_len,
    aligned_seq_checkpoints_byte_len, aligned_seq_lens_byte_len, aligned_soa_column_byte_len,
    expected_soa_biophys_index_byte_len,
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
/// De-interleaves 5-bit packed centroid amino acids (`aa_sub_arena`, all `num_clusters` clusters)
/// from 2-bit packed Shannon entropy bins (`ent_sub_arena`, strictly `num_multi_clusters` clusters)
/// with 64-cluster canonical sequence checkpoints (`seq_checkpoints`) and 32-cluster entropy
/// checkpoints (`ent_checkpoints`).
enum CentroidBacking {
    InMemory(Vec<u8>),
    Spooled(CrcSpool),
}

pub(super) struct CentroidArenaSink {
    raw_aa_bytes: u64,
    aa_total_bytes: u64,
    aa_backing: CentroidBacking,
    seq_checkpoints: Vec<u64>,
    ent_total_bytes: u64,
    ent_checkpoints: Vec<u64>,
    cluster_count: usize,
    multi_cluster_count: usize,
    ent_mem: Vec<u8>,
    ent_spool: Option<BufTempFile>,
    finalized: bool,
}

impl CentroidArenaSink {
    pub(super) fn new() -> Self {
        Self {
            raw_aa_bytes: 0,
            aa_total_bytes: 0,
            aa_backing: CentroidBacking::InMemory(Vec::new()),
            seq_checkpoints: Vec::new(),
            ent_total_bytes: 0,
            ent_checkpoints: Vec::new(),
            cluster_count: 0,
            multi_cluster_count: 0,
            ent_mem: Vec::new(),
            ent_spool: None,
            finalized: false,
        }
    }

    pub(super) const fn raw_aa_byte_len(&self) -> u64 {
        self.raw_aa_bytes
    }

    pub(super) const fn byte_len(&self) -> u64 {
        self.aa_total_bytes
    }

    pub(super) fn append(
        &mut self,
        aa_block: &[u8],
        ent_block: &[u8],
        is_multi_member: bool,
        spool_dir: Option<&Path>,
        spool_threshold_bytes: usize,
    ) -> std::io::Result<u64> {
        let offset = self.raw_aa_bytes;
        if self
            .cluster_count
            .is_multiple_of(CANONICAL_SEQ_CHECKPOINT_STRIDE)
        {
            self.seq_checkpoints.push(offset);
        }
        self.cluster_count += 1;
        self.raw_aa_bytes += aa_block.len() as u64;
        self.aa_total_bytes = self.raw_aa_bytes;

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

        if is_multi_member {
            if self
                .multi_cluster_count
                .is_multiple_of(ENT_CHECKPOINT_STRIDE)
            {
                self.ent_checkpoints.push(self.ent_total_bytes);
            }
            self.multi_cluster_count += 1;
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

        let aa_raw_end = self.raw_aa_bytes as usize;
        let cp_table_start = align_up(aa_raw_end, CACHE_LINE_ALIGN);
        let pad1 = cp_table_start - aa_raw_end;
        let seq_cp_bytes: &[u8] = bytemuck::cast_slice(&self.seq_checkpoints);
        let ent_cp_bytes: &[u8] = bytemuck::cast_slice(&self.ent_checkpoints);
        let cp_table_end = cp_table_start + seq_cp_bytes.len() + ent_cp_bytes.len();
        let ent_arena_start = align_up(cp_table_end, CACHE_LINE_ALIGN);
        let pad2 = ent_arena_start - cp_table_end;
        let total_unaligned = ent_arena_start + (self.ent_total_bytes as usize);
        let total_aligned = align_up(total_unaligned, CACHE_LINE_ALIGN);
        let pad3 = total_aligned - total_unaligned;

        match &mut self.aa_backing {
            CentroidBacking::InMemory(vec) => {
                vec.reserve(total_aligned.saturating_sub(vec.len()));
                vec.resize(cp_table_start, 0);
                vec.extend_from_slice(seq_cp_bytes);
                vec.extend_from_slice(ent_cp_bytes);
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
                spool.writer_mut().write_all(seq_cp_bytes)?;
                spool.writer_mut().write_all(ent_cp_bytes)?;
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
        self.seq_checkpoints = Vec::new();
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

/// Mutually exclusive state machine for Section 2 (`Sequence Directory v2`) storage:
/// `pad64([u16; num_seqs])` + `pad64([RawMemberDeltaEntry; num_non_centroids])` +
/// `pad64([ClusterDeltaOffset; ceil(num_non_centroids / 16)])` +
/// `pad64([EditZoneMask; num_non_centroids])` + `[EditZoneMask; num_multi_clusters]`.
enum SeqDirBacking {
    InMemory {
        seq_lens: Vec<u16>,
        member_deltas: Vec<RawMemberDeltaEntry>,
        member_edit_zones: Vec<EditZoneMask>,
        serialized: Vec<u8>,
    },
    Spooled {
        lens_spool: CrcSpool,
        deltas_spool: Option<BufTempFile>,
        zones_spool: Option<BufTempFile>,
        finalized_to_spool: bool,
    },
}

pub(super) struct SeqDirSink {
    seq_count: usize,
    non_centroid_count: usize,
    checkpoints: Vec<ClusterDeltaOffset>,
    cluster_edit_zone_unions: Vec<EditZoneMask>,
    backing: SeqDirBacking,
}

impl SeqDirSink {
    pub(super) fn new() -> Self {
        Self {
            seq_count: 0,
            non_centroid_count: 0,
            checkpoints: Vec::new(),
            cluster_edit_zone_unions: Vec::new(),
            backing: SeqDirBacking::InMemory {
                seq_lens: Vec::new(),
                member_deltas: Vec::new(),
                member_edit_zones: Vec::new(),
                serialized: Vec::new(),
            },
        }
    }

    pub(super) fn append_cluster_entries(
        &mut self,
        cluster_entries: &[RawSeqEntry],
        local_delta_offsets: &[ClusterDeltaOffset],
        member_edit_zones: &[EditZoneMask],
        cluster_edit_zone_union: Option<EditZoneMask>,
        spool_dir: Option<&Path>,
    ) -> std::io::Result<()> {
        debug_assert_eq!(cluster_entries.len(), local_delta_offsets.len());
        debug_assert_eq!(
            cluster_entries.len().saturating_sub(1),
            member_edit_zones.len()
        );
        if cluster_entries.is_empty() {
            return Ok(());
        }

        self.seq_count += cluster_entries.len();
        if let Some(union_mask) = cluster_edit_zone_union {
            self.cluster_edit_zone_unions.push(union_mask);
        }

        if let SeqDirBacking::InMemory {
            seq_lens,
            member_deltas,
            member_edit_zones: mem_zones,
            ..
        } = &self.backing
            && let Some(dir) = spool_dir
        {
            let mut lens_spool = CrcSpool::create(dir)?;
            if !seq_lens.is_empty() {
                lens_spool
                    .writer_mut()
                    .write_all(bytemuck::cast_slice(seq_lens))?;
            }
            let mut deltas_spool = BufTempFile::create(dir)?;
            if !member_deltas.is_empty() {
                deltas_spool
                    .writer
                    .write_all(bytemuck::cast_slice(member_deltas))?;
            }
            let mut zones_spool = BufTempFile::create(dir)?;
            if !mem_zones.is_empty() {
                zones_spool
                    .writer
                    .write_all(bytemuck::cast_slice(mem_zones))?;
            }
            self.backing = SeqDirBacking::Spooled {
                lens_spool,
                deltas_spool: Some(deltas_spool),
                zones_spool: Some(zones_spool),
                finalized_to_spool: false,
            };
        }

        // First record seq_len for every member (including centroids and singletons).
        match &mut self.backing {
            SeqDirBacking::InMemory { seq_lens, .. } => {
                seq_lens.extend(cluster_entries.iter().map(|e| e.seq_len));
            }
            SeqDirBacking::Spooled { lens_spool, .. } => {
                for entry in cluster_entries {
                    lens_spool
                        .writer_mut()
                        .write_all(bytemuck::bytes_of(&entry.seq_len))?;
                }
            }
        }

        // Only non-centroid members (`cluster_entries[1..]`) emit `RawMemberDeltaEntry`, delta checkpoints, and `EditZoneMask`!
        if cluster_entries.len() > 1 {
            for ((entry, &offset), &zone_mask) in cluster_entries[1..]
                .iter()
                .zip(local_delta_offsets[1..].iter())
                .zip(member_edit_zones.iter())
            {
                if self
                    .non_centroid_count
                    .is_multiple_of(SEQ_CHECKPOINT_STRIDE)
                {
                    self.checkpoints.push(offset);
                }
                self.non_centroid_count += 1;
                let delta_entry = RawMemberDeltaEntry {
                    local_delta_len: entry.local_delta_len,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                    cov_to_centroid: entry.cov_to_centroid,
                };
                match &mut self.backing {
                    SeqDirBacking::InMemory {
                        member_deltas,
                        member_edit_zones: mem_zones,
                        ..
                    } => {
                        member_deltas.push(delta_entry);
                        mem_zones.push(zone_mask);
                    }
                    SeqDirBacking::Spooled {
                        deltas_spool,
                        zones_spool,
                        ..
                    } => {
                        if let Some(ds) = deltas_spool {
                            ds.writer.write_all(bytemuck::bytes_of(&delta_entry))?;
                        }
                        if let Some(zs) = zones_spool {
                            zs.writer.write_all(bytemuck::bytes_of(&zone_mask))?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn finalize_section(&mut self) -> std::io::Result<()> {
        let cp_bytes: &[u8] = bytemuck::cast_slice(&self.checkpoints);
        let aligned_cp_len = aligned_seq_checkpoints_byte_len(self.non_centroid_count);
        let pad_cp = aligned_cp_len - cp_bytes.len();

        let lens_bytes_len = self.seq_count * core::mem::size_of::<u16>();
        let aligned_lens_len = aligned_seq_lens_byte_len(self.seq_count);
        let pad_lens = aligned_lens_len - lens_bytes_len;

        let deltas_bytes_len =
            self.non_centroid_count * core::mem::size_of::<RawMemberDeltaEntry>();
        let aligned_deltas_len = aligned_member_deltas_byte_len(self.non_centroid_count);
        let pad_deltas = aligned_deltas_len - deltas_bytes_len;

        let zones_bytes_len = self.non_centroid_count * core::mem::size_of::<EditZoneMask>();
        let aligned_zones_len = aligned_member_edit_zones_byte_len(self.non_centroid_count);
        let pad_zones = aligned_zones_len - zones_bytes_len;

        let union_bytes: &[u8] = bytemuck::cast_slice(&self.cluster_edit_zone_unions);

        match &mut self.backing {
            SeqDirBacking::InMemory {
                seq_lens,
                member_deltas,
                member_edit_zones,
                serialized,
            } => {
                let lens_bytes: &[u8] = bytemuck::cast_slice(seq_lens);
                let delta_bytes: &[u8] = bytemuck::cast_slice(member_deltas);
                let zone_bytes: &[u8] = bytemuck::cast_slice(member_edit_zones);
                let expected = if self.seq_count == 0 {
                    0
                } else {
                    aligned_lens_len
                        + aligned_deltas_len
                        + aligned_cp_len
                        + aligned_zones_len
                        + union_bytes.len()
                };
                if serialized.len() != expected {
                    serialized.clear();
                    serialized.reserve_exact(expected);
                    if expected > 0 {
                        serialized.extend_from_slice(lens_bytes);
                        serialized.resize(aligned_lens_len, 0);
                        serialized.extend_from_slice(delta_bytes);
                        serialized.resize(aligned_lens_len + aligned_deltas_len, 0);
                        serialized.extend_from_slice(cp_bytes);
                        serialized
                            .resize(aligned_lens_len + aligned_deltas_len + aligned_cp_len, 0);
                        serialized.extend_from_slice(zone_bytes);
                        serialized.resize(
                            aligned_lens_len
                                + aligned_deltas_len
                                + aligned_cp_len
                                + aligned_zones_len,
                            0,
                        );
                        serialized.extend_from_slice(union_bytes);
                    }
                }
                Ok(())
            }
            SeqDirBacking::Spooled {
                lens_spool,
                deltas_spool,
                zones_spool,
                finalized_to_spool,
            } => {
                if !*finalized_to_spool {
                    if self.seq_count > 0 {
                        if pad_lens > 0 {
                            write_zero_padding(lens_spool.writer_mut(), pad_lens)?;
                        }
                        if let Some(ds) = deltas_spool.take() {
                            let mut reader = ds.into_reader()?;
                            std::io::copy(&mut reader, lens_spool.writer_mut())?;
                        }
                        if pad_deltas > 0 {
                            write_zero_padding(lens_spool.writer_mut(), pad_deltas)?;
                        }
                        if !cp_bytes.is_empty() {
                            lens_spool.writer_mut().write_all(cp_bytes)?;
                        }
                        if pad_cp > 0 {
                            write_zero_padding(lens_spool.writer_mut(), pad_cp)?;
                        }
                        if let Some(zs) = zones_spool.take() {
                            let mut reader = zs.into_reader()?;
                            std::io::copy(&mut reader, lens_spool.writer_mut())?;
                        }
                        if pad_zones > 0 {
                            write_zero_padding(lens_spool.writer_mut(), pad_zones)?;
                        }
                        if !union_bytes.is_empty() {
                            lens_spool.writer_mut().write_all(union_bytes)?;
                        }
                    }
                    *finalized_to_spool = true;
                }
                lens_spool.flush_stats()?;
                Ok(())
            }
        }
    }

    pub(super) fn as_payload(&self) -> SectionPayload<'_> {
        match &self.backing {
            SeqDirBacking::InMemory { serialized, .. } => SectionPayload::Slice(serialized),
            SeqDirBacking::Spooled { lens_spool, .. } => {
                let inner = lens_spool.writer_ref();
                SectionPayload::Spool {
                    file: &inner.file,
                    byte_len: inner.byte_len,
                    crc32c: inner.crc32c,
                }
            }
        }
    }
}

/// Mutually exclusive state machine for Section 6 (`SoaBiophysIndex`) 14-column planar storage
/// (`RawSoaBiophysHeader` + 14 `64B`-aligned `[u8; num_seqs]` columns + `[RawClusterBiophysZone; num_multi_clusters]`).
#[expect(
    clippy::large_enum_variant,
    reason = "BiophysIndexBacking is instantiated once inside VaultWriter and never copied or stored in arrays"
)]
enum BiophysIndexBacking {
    InMemory {
        columns: [Vec<u8>; BIOPHYS_SOA_COLUMN_COUNT],
        zones: Vec<RawClusterBiophysZone>,
        serialized: Vec<u8>,
    },
    Spooled {
        col_spools: Option<[BufTempFile; BIOPHYS_SOA_COLUMN_COUNT]>,
        zone_spool: Option<BufTempFile>,
        final_spool: CrcSpool,
        flushed: bool,
    },
}

pub(super) struct BiophysIndexSink {
    seq_count: usize,
    multi_cluster_count: usize,
    backing: BiophysIndexBacking,
}

impl BiophysIndexSink {
    pub(super) fn new() -> Self {
        Self {
            seq_count: 0,
            multi_cluster_count: 0,
            backing: BiophysIndexBacking::InMemory {
                columns: core::array::from_fn(|_| Vec::new()),
                zones: Vec::new(),
                serialized: Vec::new(),
            },
        }
    }

    pub(super) fn append_cluster_biophys(
        &mut self,
        member_biophys: &[RawSeqBiophys],
        member_seq_lens: &[u16],
        mean_res_mass_q: u8,
        zone: Option<RawClusterBiophysZone>,
        spool_dir: Option<&Path>,
    ) -> std::io::Result<()> {
        debug_assert_eq!(member_biophys.len(), member_seq_lens.len());
        if member_biophys.is_empty() {
            return Ok(());
        }
        self.seq_count += member_biophys.len();
        if zone.is_some() {
            self.multi_cluster_count += 1;
        }

        if let BiophysIndexBacking::InMemory { columns, zones, .. } = &self.backing
            && let Some(dir) = spool_dir
        {
            let mut col_vec = Vec::with_capacity(BIOPHYS_SOA_COLUMN_COUNT);
            for col in columns {
                let mut f = BufTempFile::create(dir)?;
                if !col.is_empty() {
                    f.writer.write_all(col)?;
                }
                col_vec.push(f);
            }
            let Ok(col_spools) = col_vec.try_into() else {
                unreachable!("BIOPHYS_SOA_COLUMN_COUNT elements pushed")
            };
            let mut zone_spool = BufTempFile::create(dir)?;
            if !zones.is_empty() {
                zone_spool.writer.write_all(bytemuck::cast_slice(zones))?;
            }
            let final_spool = CrcSpool::create(dir)?;
            self.backing = BiophysIndexBacking::Spooled {
                col_spools: Some(col_spools),
                zone_spool: Some(zone_spool),
                final_spool,
                flushed: false,
            };
        }

        match &mut self.backing {
            BiophysIndexBacking::InMemory { columns, zones, .. } => {
                for (b, &seq_len) in member_biophys.iter().zip(member_seq_lens.iter()) {
                    let vals = SoaBiophysView::extract_column_values(b, seq_len, mean_res_mass_q);
                    for (col_idx, &val) in vals.iter().enumerate() {
                        columns[col_idx].push(val);
                    }
                }
                if let Some(z) = zone {
                    zones.push(z);
                }
                Ok(())
            }
            BiophysIndexBacking::Spooled {
                col_spools,
                zone_spool,
                ..
            } => {
                if let Some(spools) = col_spools {
                    for (b, &seq_len) in member_biophys.iter().zip(member_seq_lens.iter()) {
                        let vals =
                            SoaBiophysView::extract_column_values(b, seq_len, mean_res_mass_q);
                        for (col_idx, &val) in vals.iter().enumerate() {
                            spools[col_idx].writer.write_all(&[val])?;
                        }
                    }
                }
                if let (Some(z), Some(zs)) = (zone, zone_spool) {
                    zs.writer.write_all(bytemuck::bytes_of(&z))?;
                }
                Ok(())
            }
        }
    }

    fn build_soa_header(&self) -> RawSoaBiophysHeader {
        let aligned_col = aligned_soa_column_byte_len(self.seq_count) as u64;
        let hdr_len = core::mem::size_of::<RawSoaBiophysHeader>() as u64;
        let mut columns = [RawBiophysColumnDesc::default(); BIOPHYS_SOA_COLUMN_COUNT];
        for (idx, desc) in columns.iter_mut().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "idx is 0..14 and seq_count fits in u32"
            )]
            {
                desc.column_id = idx as u8;
                desc.byte_len = self.seq_count as u32;
            }
            desc.is_biased_i8 =
                u8::from(pvault_core::types::BiophysicsColumnId::ALL[idx].is_biased_i8());
            desc.offset = hdr_len + (idx as u64) * aligned_col;
        }
        let zones_offset = hdr_len + (BIOPHYS_SOA_COLUMN_COUNT as u64) * aligned_col;
        RawSoaBiophysHeader {
            magic: PVSOA_BIOPHYS_MAGIC,
            num_seqs: self.seq_count as u64,
            num_multi_clusters: self.multi_cluster_count as u64,
            zones_offset,
            columns,
        }
    }

    pub(super) fn finalize_section(&mut self) -> std::io::Result<()> {
        let expected =
            expected_soa_biophys_index_byte_len(self.seq_count, self.multi_cluster_count);
        let aligned_col = aligned_soa_column_byte_len(self.seq_count);
        let col_pad = aligned_col.saturating_sub(self.seq_count);
        let soa_hdr = self.build_soa_header();

        match &mut self.backing {
            BiophysIndexBacking::InMemory {
                columns,
                zones,
                serialized,
            } => {
                if serialized.len() != expected {
                    serialized.clear();
                    serialized.reserve_exact(expected);
                    if expected > 0 {
                        serialized.extend_from_slice(bytemuck::bytes_of(&soa_hdr));
                        for col in columns.iter() {
                            serialized.extend_from_slice(col);
                            if col_pad > 0 {
                                serialized.resize(serialized.len() + col_pad, 0);
                            }
                        }
                        serialized.extend_from_slice(bytemuck::cast_slice(zones));
                    }
                }
                Ok(())
            }
            BiophysIndexBacking::Spooled {
                col_spools,
                zone_spool,
                final_spool,
                flushed,
            } => {
                if !*flushed {
                    if expected > 0 {
                        final_spool
                            .writer_mut()
                            .write_all(bytemuck::bytes_of(&soa_hdr))?;
                        if let Some(spools) = col_spools.take() {
                            for spool in spools {
                                let mut reader = spool.into_reader()?;
                                std::io::copy(&mut reader, final_spool.writer_mut())?;
                                if col_pad > 0 {
                                    write_zero_padding(final_spool.writer_mut(), col_pad)?;
                                }
                            }
                        }
                        if let Some(zs) = zone_spool.take() {
                            let mut reader = zs.into_reader()?;
                            std::io::copy(&mut reader, final_spool.writer_mut())?;
                        }
                    }
                    *flushed = true;
                }
                final_spool.flush_stats()?;
                Ok(())
            }
        }
    }

    pub(super) fn as_payload(&self) -> SectionPayload<'_> {
        match &self.backing {
            BiophysIndexBacking::InMemory { serialized, .. } => SectionPayload::Slice(serialized),
            BiophysIndexBacking::Spooled { final_spool, .. } => {
                let inner = final_spool.writer_ref();
                SectionPayload::Spool {
                    file: &inner.file,
                    byte_len: inner.byte_len,
                    crc32c: inner.crc32c,
                }
            }
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub(super) struct FamilyElisionState {
    pub(super) all_clusters_1to1_family: bool,
    pub(super) all_families_match_centroid: bool,
    pub(super) force_per_seq_explicit_family_names: bool,
}

impl FamilyElisionState {
    pub(super) const fn new() -> Self {
        Self {
            all_clusters_1to1_family: true,
            all_families_match_centroid: true,
            force_per_seq_explicit_family_names: false,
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
    pub(super) family_elision: FamilyElisionState,
    pub(super) delta_arena: ColdPackSink,
    pub(super) total_residues: u64,
    pub(super) total_clusters: u64,
    pub(super) multi_member_seq_end: u64,
    pub(super) has_tier_masks: bool,
    pub(super) domain_bounds: Vec<[u16; 2]>,
    pub(super) dom_family_ids: Vec<u32>,
    pub(super) tier_masks: Vec<u8>,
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
            family_elision: FamilyElisionState::new(),
            delta_arena: ColdPackSink::new(),
            total_residues: 0,
            total_clusters: 0,
            multi_member_seq_end: 0,
            has_tier_masks: false,
            domain_bounds: Vec::new(),
            dom_family_ids: Vec::new(),
            tier_masks: Vec::new(),
        }
    }

    pub(super) fn computed_family_mapping_mode(&self) -> FamilyMappingMode {
        if self.family_elision.force_per_seq_explicit_family_names {
            FamilyMappingMode::ExplicitFamilyNames
        } else if self.total_clusters == 0 || !self.family_elision.all_clusters_1to1_family {
            FamilyMappingMode::GeneralDisjointBitmaps
        } else if self.family_elision.all_families_match_centroid {
            FamilyMappingMode::IdentityClusterCentroid
        } else {
            FamilyMappingMode::ExplicitFamilyNames
        }
    }
}
