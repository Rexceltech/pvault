//! Bounded-Memory & Spooled Section Sinks for `.pvault` Container Construction (`pvault_storage::writer::sinks`).

use crate::format::{
    CACHE_LINE_ALIGN, ENT_CHECKPOINT_STRIDE, LargeDeltaEscapeEntry, RawLargeDeltaEscapeHeader,
    align_up,
};
use crate::metadata::{
    CsrStringSpool, FamilyMappingMode, HeaderPageCodec, StreamingMetadataBuilder,
};
use crate::spool::{BufTempFile, ColdPackSink, CrcSpool, SectionPayload, write_zero_padding};
use crate::syncmer_index::SyncmerIndexSink;
use pvault_core::biophysics::{
    MW_OVERFLOW_THRESHOLD_DA, SeqBiophysOverflow, SoaBiophysView, member_mw_deca_da,
};
use pvault_core::column_stats::{
    ColumnCdf256, VaultColumnStats, quantize_cluster_size_bin, quantize_mw_deca_bin,
    quantize_seq_len_bin,
};
use pvault_core::types::{
    BIOPHYS_OVERFLOW_TABLE_COUNT, BIOPHYS_SOA_COLUMN_COUNT, BIOPHYS_ZONE_U8_COLUMN_COUNT,
    CANONICAL_SEQ_CHECKPOINT_STRIDE, CURRENT_BIOPHYS_ALGO_FINGERPRINT, ClusterBiophysZone,
    ClusterDeltaOffset, DELTA_CHECKPOINT_STRIDE, LARGE_MEMBER_DELTA_ESCAPE_SENTINEL,
    PVOVF_BIOPHYS_MAGIC, PVSOA_BIOPHYS_MAGIC, RawBiophysColumnDesc, RawBiophysOverflowHeader,
    RawClusterDecodeMeta, RawClusterMeta, RawSeqBiophys, RawSeqEntry, RawSoaBiophysHeader,
    RawVaultColumnStats, SEQ_CHECKPOINT_STRIDE, SequenceTermini,
    aligned_cluster_centroid_lens_byte_len, aligned_cluster_decode_meta_byte_len,
    aligned_cluster_delta_checkpoints_byte_len, aligned_cluster_seq_offsets_byte_len,
    aligned_cluster_termini_zones_byte_len, aligned_large_delta_escape_table_byte_len,
    aligned_member_delta_lens_byte_len, aligned_member_u8_col_byte_len,
    aligned_overflow_array_byte_len, aligned_seq_checkpoints_byte_len, aligned_seq_lens_byte_len,
    aligned_soa_bitplane_byte_len, aligned_soa_column_byte_len, aligned_zone_mw_byte_len,
    expected_biophys_overflow_byte_len, expected_cluster_dir_byte_len,
    expected_seq_dir_v2_byte_len_with_escapes, expected_soa_biophys_index_byte_len,
    member_termini_zone_bits, soa_biophys_zones_offset, soa_cluster_termini_zones_offset,
    soa_intact_c_term_bits_offset, soa_intact_n_term_bits_offset,
};
use std::io::Write;
use std::path::Path;

struct ClusterDirSpooledState {
    seq_offsets_spool: Option<BufTempFile>,
    centroid_lens_spool: Option<BufTempFile>,
    decode_meta_spool: Option<BufTempFile>,
    final_spool: CrcSpool,
    flushed: bool,
}

/// Mutually exclusive state machine for Section 1 (`ClusterDir`) planar accumulation:
/// 1. `cluster_seq_offsets: [u32; C + 1]` (padded to 64 B),
/// 2. `centroid_lens: [u16; C]` (padded to 64 B),
/// 3. `cluster_decode_meta: [RawClusterDecodeMeta; C]` (padded to 64 B),
/// 4. `delta_checkpoints: [u64; C.div_ceil(64)]` (padded to 64 B).
enum ClusterDirBacking {
    InMemory {
        seq_offsets: Vec<u32>,
        centroid_lens: Vec<u16>,
        decode_meta: Vec<RawClusterDecodeMeta>,
        serialized: Vec<u8>,
    },
    Spooled(Box<ClusterDirSpooledState>),
}

pub(super) struct ClusterDirSink {
    count: usize,
    cur_centroid_cp: u64,
    cur_delta_cp: u64,
    delta_checkpoints: Vec<u64>,
    backing: ClusterDirBacking,
}

impl ClusterDirSink {
    pub(super) fn new() -> Self {
        Self {
            count: 0,
            cur_centroid_cp: 0,
            cur_delta_cp: 0,
            delta_checkpoints: Vec::new(),
            backing: ClusterDirBacking::InMemory {
                seq_offsets: Vec::new(),
                centroid_lens: Vec::new(),
                decode_meta: Vec::new(),
                serialized: Vec::new(),
            },
        }
    }

    pub(super) const fn len(&self) -> usize {
        self.count
    }

    fn spill_to_spool_if_needed(
        &mut self,
        spool_dir: Option<&Path>,
        spool_threshold: usize,
    ) -> std::io::Result<()> {
        if let ClusterDirBacking::InMemory {
            seq_offsets,
            centroid_lens,
            decode_meta,
            ..
        } = &self.backing
            && let Some(dir) = spool_dir
            && self.count + 1 >= spool_threshold
        {
            let mut seq_offsets_spool = BufTempFile::create(dir)?;
            if !seq_offsets.is_empty() {
                seq_offsets_spool
                    .writer
                    .write_all(bytemuck::cast_slice(seq_offsets))?;
            }
            let mut centroid_lens_spool = BufTempFile::create(dir)?;
            if !centroid_lens.is_empty() {
                centroid_lens_spool
                    .writer
                    .write_all(bytemuck::cast_slice(centroid_lens))?;
            }
            let mut decode_meta_spool = BufTempFile::create(dir)?;
            if !decode_meta.is_empty() {
                decode_meta_spool
                    .writer
                    .write_all(bytemuck::cast_slice(decode_meta))?;
            }
            let final_spool = CrcSpool::create(dir)?;
            self.backing = ClusterDirBacking::Spooled(Box::new(ClusterDirSpooledState {
                seq_offsets_spool: Some(seq_offsets_spool),
                centroid_lens_spool: Some(centroid_lens_spool),
                decode_meta_spool: Some(decode_meta_spool),
                final_spool,
                flushed: false,
            }));
        }
        Ok(())
    }

    pub(super) fn append(
        &mut self,
        meta: RawClusterMeta,
        spool_dir: Option<&Path>,
        spool_threshold: usize,
    ) -> std::io::Result<()> {
        self.spill_to_spool_if_needed(spool_dir, spool_threshold)?;

        if self.count.is_multiple_of(CANONICAL_SEQ_CHECKPOINT_STRIDE) {
            self.cur_centroid_cp = meta.centroid_data_offset;
        }
        if self.count.is_multiple_of(DELTA_CHECKPOINT_STRIDE) {
            self.cur_delta_cp = meta.delta_block_offset;
            self.delta_checkpoints.push(meta.delta_block_offset);
        }

        let centroid_rel_offset = u32::try_from(
            meta.centroid_data_offset
                .saturating_sub(self.cur_centroid_cp),
        )
        .map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Cluster centroid_rel_offset exceeds u32::MAX within 64-cluster stride",
            )
        })?;
        let delta_rel_offset = u32::try_from(
            meta.delta_block_offset.saturating_sub(self.cur_delta_cp),
        )
        .map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Cluster delta_rel_offset exceeds u32::MAX within 64-cluster stride",
            )
        })?;
        let dm = RawClusterDecodeMeta {
            centroid_rel_offset,
            delta_rel_offset,
            delta_block_len: meta.delta_block_len,
            delta_shard_id: meta.delta_shard_id,
            pad: 0,
        };
        let end_seq_id = meta.first_seq_id.saturating_add(meta.member_count);
        let is_first = self.count == 0;
        self.count += 1;

        match &mut self.backing {
            ClusterDirBacking::InMemory {
                seq_offsets,
                centroid_lens,
                decode_meta,
                ..
            } => {
                if is_first {
                    seq_offsets.push(meta.first_seq_id);
                }
                seq_offsets.push(end_seq_id);
                centroid_lens.push(meta.centroid_len);
                decode_meta.push(dm);
                Ok(())
            }
            ClusterDirBacking::Spooled(spooled) => {
                if let Some(s) = &mut spooled.seq_offsets_spool {
                    if is_first {
                        s.writer.write_all(&meta.first_seq_id.to_le_bytes())?;
                    }
                    s.writer.write_all(&end_seq_id.to_le_bytes())?;
                }
                if let Some(s) = &mut spooled.centroid_lens_spool {
                    s.writer.write_all(&meta.centroid_len.to_le_bytes())?;
                }
                if let Some(s) = &mut spooled.decode_meta_spool {
                    s.writer.write_all(bytemuck::bytes_of(&dm))?;
                }
                Ok(())
            }
        }
    }

    pub(super) fn finalize_section(&mut self) -> std::io::Result<()> {
        let c = self.count;
        let expected = expected_cluster_dir_byte_len(c);
        let aligned_offsets_len = aligned_cluster_seq_offsets_byte_len(c);
        let aligned_lens_len = aligned_cluster_centroid_lens_byte_len(c);
        let aligned_meta_len = aligned_cluster_decode_meta_byte_len(c);
        let aligned_cp_len = aligned_cluster_delta_checkpoints_byte_len(c);
        let cp_bytes: &[u8] = bytemuck::cast_slice(&self.delta_checkpoints);

        match &mut self.backing {
            ClusterDirBacking::InMemory {
                seq_offsets,
                centroid_lens,
                decode_meta,
                serialized,
            } => {
                if serialized.len() != expected {
                    serialized.clear();
                    serialized.reserve_exact(expected);
                    if expected > 0 {
                        serialized.extend_from_slice(bytemuck::cast_slice(seq_offsets));
                        serialized.resize(aligned_offsets_len, 0);
                        serialized.extend_from_slice(bytemuck::cast_slice(centroid_lens));
                        serialized.resize(aligned_offsets_len + aligned_lens_len, 0);
                        serialized.extend_from_slice(bytemuck::cast_slice(decode_meta));
                        serialized
                            .resize(aligned_offsets_len + aligned_lens_len + aligned_meta_len, 0);
                        serialized.extend_from_slice(cp_bytes);
                        serialized.resize(expected, 0);
                    }
                }
                Ok(())
            }
            ClusterDirBacking::Spooled(spooled) => {
                if !spooled.flushed {
                    if expected > 0 {
                        let raw_offsets_len = (c + 1) * core::mem::size_of::<u32>();
                        let raw_lens_len = c * core::mem::size_of::<u16>();
                        let raw_meta_len = c * core::mem::size_of::<RawClusterDecodeMeta>();

                        if let Some(spool) = spooled.seq_offsets_spool.take() {
                            let mut reader = spool.into_reader()?;
                            std::io::copy(&mut reader, spooled.final_spool.writer_mut())?;
                        }
                        write_zero_padding(
                            spooled.final_spool.writer_mut(),
                            aligned_offsets_len - raw_offsets_len,
                        )?;

                        if let Some(spool) = spooled.centroid_lens_spool.take() {
                            let mut reader = spool.into_reader()?;
                            std::io::copy(&mut reader, spooled.final_spool.writer_mut())?;
                        }
                        write_zero_padding(
                            spooled.final_spool.writer_mut(),
                            aligned_lens_len - raw_lens_len,
                        )?;

                        if let Some(spool) = spooled.decode_meta_spool.take() {
                            let mut reader = spool.into_reader()?;
                            std::io::copy(&mut reader, spooled.final_spool.writer_mut())?;
                        }
                        write_zero_padding(
                            spooled.final_spool.writer_mut(),
                            aligned_meta_len - raw_meta_len,
                        )?;

                        spooled.final_spool.writer_mut().write_all(cp_bytes)?;
                        write_zero_padding(
                            spooled.final_spool.writer_mut(),
                            aligned_cp_len - cp_bytes.len(),
                        )?;
                    }
                    spooled.flushed = true;
                }
                spooled.final_spool.flush_stats()?;
                Ok(())
            }
        }
    }

    pub(super) fn as_payload(&self) -> SectionPayload<'_> {
        match &self.backing {
            ClusterDirBacking::InMemory { serialized, .. } => SectionPayload::Slice(serialized),
            ClusterDirBacking::Spooled(spooled) => {
                let inner = spooled.final_spool.writer_ref();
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

struct SeqDirSpooledState {
    lens: CrcSpool,
    delta_lens: Option<BufTempFile>,
    pct_id: Option<BufTempFile>,
    cov: Option<BufTempFile>,
    flushed: bool,
}

/// Mutually exclusive state machine for Section 2 (`SeqDir`) planar storage:
/// `pad64([u16; num_seqs])` + `pad64([u16; num_non_centroids])` +
/// `pad64([u8; num_non_centroids])` + `pad64([u8; num_non_centroids])` +
/// `pad64([ClusterDeltaOffset; ceil(num_non_centroids / 16)])`.
enum SeqDirBacking {
    InMemory {
        seq_lens: Vec<u16>,
        member_delta_lens: Vec<u16>,
        member_pct_id: Vec<u8>,
        member_cov: Vec<u8>,
        serialized: Vec<u8>,
    },
    Spooled(Box<SeqDirSpooledState>),
}

pub(super) struct SeqDirSink {
    seq_count: usize,
    non_centroid_count: usize,
    checkpoints: Vec<ClusterDeltaOffset>,
    escape_entries: Vec<LargeDeltaEscapeEntry>,
    backing: SeqDirBacking,
}

impl SeqDirSink {
    pub(super) fn new() -> Self {
        Self {
            seq_count: 0,
            non_centroid_count: 0,
            checkpoints: Vec::new(),
            escape_entries: Vec::new(),
            backing: SeqDirBacking::InMemory {
                seq_lens: Vec::new(),
                member_delta_lens: Vec::new(),
                member_pct_id: Vec::new(),
                member_cov: Vec::new(),
                serialized: Vec::new(),
            },
        }
    }

    #[inline]
    pub(super) fn escape_count(&self) -> usize {
        self.escape_entries.len()
    }

    fn spill_to_spool_if_needed(&mut self, spool_dir: Option<&Path>) -> std::io::Result<()> {
        if let SeqDirBacking::InMemory {
            seq_lens,
            member_delta_lens,
            member_pct_id,
            member_cov,
            ..
        } = &self.backing
            && let Some(dir) = spool_dir
        {
            let mut lens = CrcSpool::create(dir)?;
            if !seq_lens.is_empty() {
                lens.writer_mut()
                    .write_all(bytemuck::cast_slice(seq_lens))?;
            }
            let mut delta_lens = BufTempFile::create(dir)?;
            if !member_delta_lens.is_empty() {
                delta_lens
                    .writer
                    .write_all(bytemuck::cast_slice(member_delta_lens))?;
            }
            let mut pct_id = BufTempFile::create(dir)?;
            if !member_pct_id.is_empty() {
                pct_id.writer.write_all(member_pct_id)?;
            }
            let mut cov = BufTempFile::create(dir)?;
            if !member_cov.is_empty() {
                cov.writer.write_all(member_cov)?;
            }
            self.backing = SeqDirBacking::Spooled(Box::new(SeqDirSpooledState {
                lens,
                delta_lens: Some(delta_lens),
                pct_id: Some(pct_id),
                cov: Some(cov),
                flushed: false,
            }));
        }
        Ok(())
    }

    pub(super) fn append_cluster_entries(
        &mut self,
        cluster_entries: &[RawSeqEntry],
        exact_delta_lens: &[u32],
        local_delta_offsets: &[ClusterDeltaOffset],
        spool_dir: Option<&Path>,
    ) -> std::io::Result<()> {
        debug_assert_eq!(cluster_entries.len(), exact_delta_lens.len());
        debug_assert_eq!(cluster_entries.len(), local_delta_offsets.len());
        if cluster_entries.is_empty() {
            return Ok(());
        }

        self.seq_count += cluster_entries.len();
        self.spill_to_spool_if_needed(spool_dir)?;

        match &mut self.backing {
            SeqDirBacking::InMemory { seq_lens, .. } => {
                seq_lens.extend(cluster_entries.iter().map(|e| e.seq_len));
            }
            SeqDirBacking::Spooled(spooled) => {
                for entry in cluster_entries {
                    spooled
                        .lens
                        .writer_mut()
                        .write_all(bytemuck::bytes_of(&entry.seq_len))?;
                }
            }
        }

        if cluster_entries.len() > 1 {
            for (entry, (&exact_len, &offset)) in cluster_entries[1..].iter().zip(
                exact_delta_lens[1..]
                    .iter()
                    .zip(local_delta_offsets[1..].iter()),
            ) {
                let nc_idx = self.non_centroid_count;
                if nc_idx.is_multiple_of(SEQ_CHECKPOINT_STRIDE) {
                    self.checkpoints.push(offset);
                }
                if exact_len >= u32::from(LARGE_MEMBER_DELTA_ESCAPE_SENTINEL) {
                    debug_assert_eq!(entry.local_delta_len, LARGE_MEMBER_DELTA_ESCAPE_SENTINEL);
                    let nc_u32 = u32::try_from(nc_idx).map_err(|_| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "Section 2 non_centroid_idx exceeds u32::MAX",
                        )
                    })?;
                    self.escape_entries.push(LargeDeltaEscapeEntry {
                        non_centroid_idx: nc_u32,
                        exact_byte_len: exact_len,
                    });
                }
                self.non_centroid_count += 1;
                match &mut self.backing {
                    SeqDirBacking::InMemory {
                        member_delta_lens,
                        member_pct_id,
                        member_cov,
                        ..
                    } => {
                        member_delta_lens.push(entry.local_delta_len);
                        member_pct_id.push(entry.pct_id_to_centroid);
                        member_cov.push(entry.cov_to_centroid);
                    }
                    SeqDirBacking::Spooled(spooled) => {
                        if let Some(ds) = &mut spooled.delta_lens {
                            ds.writer
                                .write_all(bytemuck::bytes_of(&entry.local_delta_len))?;
                        }
                        if let Some(ps) = &mut spooled.pct_id {
                            ps.writer.write_all(&[entry.pct_id_to_centroid])?;
                        }
                        if let Some(cs) = &mut spooled.cov {
                            cs.writer.write_all(&[entry.cov_to_centroid])?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn extend_escape_table_serialized(escape_entries: &[LargeDeltaEscapeEntry], out: &mut Vec<u8>) {
        if escape_entries.is_empty() {
            return;
        }
        let hdr = RawLargeDeltaEscapeHeader {
            count: u32::try_from(escape_entries.len()).unwrap_or(u32::MAX),
            reserved: [0; 60],
        };
        let entry_bytes: &[u8] = bytemuck::cast_slice(escape_entries);
        let pad = aligned_large_delta_escape_table_byte_len(escape_entries.len())
            - 64
            - entry_bytes.len();
        out.extend_from_slice(bytemuck::bytes_of(&hdr));
        out.extend_from_slice(entry_bytes);
        if pad > 0 {
            out.resize(out.len() + pad, 0);
        }
    }

    fn write_escape_table_to_spool<W: Write>(
        escape_entries: &[LargeDeltaEscapeEntry],
        writer: &mut W,
    ) -> std::io::Result<()> {
        if escape_entries.is_empty() {
            return Ok(());
        }
        let hdr = RawLargeDeltaEscapeHeader {
            count: u32::try_from(escape_entries.len()).unwrap_or(u32::MAX),
            reserved: [0; 60],
        };
        let entry_bytes: &[u8] = bytemuck::cast_slice(escape_entries);
        let pad = aligned_large_delta_escape_table_byte_len(escape_entries.len())
            - 64
            - entry_bytes.len();
        writer.write_all(bytemuck::bytes_of(&hdr))?;
        writer.write_all(entry_bytes)?;
        if pad > 0 {
            write_zero_padding(writer, pad)?;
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

        let delta_lens_bytes_len = self.non_centroid_count * core::mem::size_of::<u16>();
        let aligned_delta_lens_len = aligned_member_delta_lens_byte_len(self.non_centroid_count);
        let pad_delta_lens = aligned_delta_lens_len - delta_lens_bytes_len;

        let aligned_u8_col_len = aligned_member_u8_col_byte_len(self.non_centroid_count);
        let pad_u8_col = aligned_u8_col_len - self.non_centroid_count;
        let base_expected =
            expected_seq_dir_v2_byte_len_with_escapes(self.seq_count, self.non_centroid_count, 0);
        let expected = expected_seq_dir_v2_byte_len_with_escapes(
            self.seq_count,
            self.non_centroid_count,
            self.escape_entries.len(),
        );

        match &mut self.backing {
            SeqDirBacking::InMemory {
                seq_lens,
                member_delta_lens,
                member_pct_id,
                member_cov,
                serialized,
            } => {
                if serialized.len() != expected {
                    serialized.clear();
                    serialized.reserve_exact(expected);
                    if expected > 0 {
                        serialized.extend_from_slice(bytemuck::cast_slice(seq_lens));
                        serialized.resize(aligned_lens_len, 0);
                        serialized.extend_from_slice(bytemuck::cast_slice(member_delta_lens));
                        serialized.resize(aligned_lens_len + aligned_delta_lens_len, 0);
                        serialized.extend_from_slice(member_pct_id);
                        serialized.resize(
                            aligned_lens_len + aligned_delta_lens_len + aligned_u8_col_len,
                            0,
                        );
                        serialized.extend_from_slice(member_cov);
                        serialized.resize(
                            aligned_lens_len + aligned_delta_lens_len + 2 * aligned_u8_col_len,
                            0,
                        );
                        serialized.extend_from_slice(cp_bytes);
                        serialized.resize(base_expected, 0);
                        Self::extend_escape_table_serialized(&self.escape_entries, serialized);
                    }
                }
                Ok(())
            }
            SeqDirBacking::Spooled(spooled) => {
                if !spooled.flushed {
                    if self.seq_count > 0 {
                        if pad_lens > 0 {
                            write_zero_padding(spooled.lens.writer_mut(), pad_lens)?;
                        }
                        if let Some(ds) = spooled.delta_lens.take() {
                            let mut reader = ds.into_reader()?;
                            std::io::copy(&mut reader, spooled.lens.writer_mut())?;
                        }
                        if pad_delta_lens > 0 {
                            write_zero_padding(spooled.lens.writer_mut(), pad_delta_lens)?;
                        }
                        if let Some(ps) = spooled.pct_id.take() {
                            let mut reader = ps.into_reader()?;
                            std::io::copy(&mut reader, spooled.lens.writer_mut())?;
                        }
                        if pad_u8_col > 0 {
                            write_zero_padding(spooled.lens.writer_mut(), pad_u8_col)?;
                        }
                        if let Some(cs) = spooled.cov.take() {
                            let mut reader = cs.into_reader()?;
                            std::io::copy(&mut reader, spooled.lens.writer_mut())?;
                        }
                        if pad_u8_col > 0 {
                            write_zero_padding(spooled.lens.writer_mut(), pad_u8_col)?;
                        }
                        if !cp_bytes.is_empty() {
                            spooled.lens.writer_mut().write_all(cp_bytes)?;
                        }
                        if pad_cp > 0 {
                            write_zero_padding(spooled.lens.writer_mut(), pad_cp)?;
                        }
                        Self::write_escape_table_to_spool(
                            &self.escape_entries,
                            spooled.lens.writer_mut(),
                        )?;
                    }
                    spooled.flushed = true;
                }
                spooled.lens.flush_stats()?;
                Ok(())
            }
        }
    }

    pub(super) fn as_payload(&self) -> SectionPayload<'_> {
        match &self.backing {
            SeqDirBacking::InMemory { serialized, .. } => SectionPayload::Slice(serialized),
            SeqDirBacking::Spooled(spooled) => {
                let inner = spooled.lens.writer_ref();
                SectionPayload::Spool {
                    file: &inner.file,
                    byte_len: inner.byte_len,
                    crc32c: inner.crc32c,
                }
            }
        }
    }
}

struct PlanarZonesAccumulator {
    min_cols: [Vec<u8>; BIOPHYS_ZONE_U8_COLUMN_COUNT],
    max_cols: [Vec<u8>; BIOPHYS_ZONE_U8_COLUMN_COUNT],
    min_mw: Vec<u16>,
    max_mw: Vec<u16>,
    mean_res_mass_q: Vec<u8>,
}

impl PlanarZonesAccumulator {
    fn new() -> Self {
        Self {
            min_cols: core::array::from_fn(|_| Vec::new()),
            max_cols: core::array::from_fn(|_| Vec::new()),
            min_mw: Vec::new(),
            max_mw: Vec::new(),
            mean_res_mass_q: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, z: &ClusterBiophysZone) {
        for i in 0..BIOPHYS_ZONE_U8_COLUMN_COUNT {
            self.min_cols[i].push(z.min_cols[i]);
            self.max_cols[i].push(z.max_cols[i]);
        }
        self.min_mw.push(z.min_mw_deca_da);
        self.max_mw.push(z.max_mw_deca_da);
        self.mean_res_mass_q.push(z.mean_res_mass_q);
    }

    fn extend_serialized(&self, multi_cluster_count: usize, out: &mut Vec<u8>) {
        if multi_cluster_count == 0 {
            return;
        }
        let aligned_u8 = aligned_soa_column_byte_len(multi_cluster_count);
        let pad_u8 = aligned_u8 - multi_cluster_count;
        let aligned_mw = aligned_zone_mw_byte_len(multi_cluster_count);
        let raw_mw = multi_cluster_count * core::mem::size_of::<u16>();
        let pad_mw = aligned_mw - raw_mw;

        for col in &self.min_cols {
            out.extend_from_slice(col);
            out.resize(out.len() + pad_u8, 0);
        }
        for col in &self.max_cols {
            out.extend_from_slice(col);
            out.resize(out.len() + pad_u8, 0);
        }
        out.extend_from_slice(bytemuck::cast_slice(&self.min_mw));
        out.resize(out.len() + pad_mw, 0);
        out.extend_from_slice(bytemuck::cast_slice(&self.max_mw));
        out.resize(out.len() + pad_mw, 0);
        out.extend_from_slice(&self.mean_res_mass_q);
        out.resize(out.len() + pad_u8, 0);
    }

    fn write_to_spool<W: Write>(
        &self,
        multi_cluster_count: usize,
        writer: &mut W,
    ) -> std::io::Result<()> {
        if multi_cluster_count == 0 {
            return Ok(());
        }
        let aligned_u8 = aligned_soa_column_byte_len(multi_cluster_count);
        let pad_u8 = aligned_u8 - multi_cluster_count;
        let aligned_mw = aligned_zone_mw_byte_len(multi_cluster_count);
        let raw_mw = multi_cluster_count * core::mem::size_of::<u16>();
        let pad_mw = aligned_mw - raw_mw;

        for col in &self.min_cols {
            writer.write_all(col)?;
            write_zero_padding(writer, pad_u8)?;
        }
        for col in &self.max_cols {
            writer.write_all(col)?;
            write_zero_padding(writer, pad_u8)?;
        }
        writer.write_all(bytemuck::cast_slice(&self.min_mw))?;
        write_zero_padding(writer, pad_mw)?;
        writer.write_all(bytemuck::cast_slice(&self.max_mw))?;
        write_zero_padding(writer, pad_mw)?;
        writer.write_all(&self.mean_res_mass_q)?;
        write_zero_padding(writer, pad_u8)?;
        Ok(())
    }
}

struct BiophysIndexSpooledState {
    col_spools: Option<[BufTempFile; BIOPHYS_SOA_COLUMN_COUNT]>,
    final_spool: CrcSpool,
    flushed: bool,
}

/// Mutually exclusive state machine for Section 6 (`SoaBiophysIndex`) planar storage:
/// `RawSoaBiophysHeader` + 13 `64B`-aligned `[u8; num_seqs]` columns +
/// 1 `64B`-aligned `[u8; num_singletons]` Column 13 (`MeanResidueMass`) +
/// planar zone arrays (`13` min `u8`, `13` max `u8`, min/max `u16` MW, and `cluster_mean_res_mass_q`).
enum BiophysIndexBacking {
    InMemory {
        columns: Box<[Vec<u8>; BIOPHYS_SOA_COLUMN_COUNT]>,
        serialized: Vec<u8>,
    },
    Spooled(Box<BiophysIndexSpooledState>),
}

struct VaultColumnStatsAccumulator {
    biophys: Box<[[u64; 256]; BIOPHYS_SOA_COLUMN_COUNT]>,
    zone_min: Box<[[u64; 256]; BIOPHYS_ZONE_U8_COLUMN_COUNT]>,
    zone_max: Box<[[u64; 256]; BIOPHYS_ZONE_U8_COLUMN_COUNT]>,
    seq_len: [u64; 256],
    mw_deca: [u64; 256],
    cluster_size: [u64; 256],
    pct_id: [u64; 256],
    cov: [u64; 256],
    intact_n_count: u64,
    intact_c_count: u64,
    seq_total: u64,
}

impl VaultColumnStatsAccumulator {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            biophys: Box::new(core::array::from_fn(|_| [0u64; 256])),
            zone_min: Box::new(core::array::from_fn(|_| [0u64; 256])),
            zone_max: Box::new(core::array::from_fn(|_| [0u64; 256])),
            seq_len: [0u64; 256],
            mw_deca: [0u64; 256],
            cluster_size: [0u64; 256],
            pct_id: [0u64; 256],
            cov: [0u64; 256],
            intact_n_count: 0,
            intact_c_count: 0,
            seq_total: 0,
        })
    }

    #[inline]
    fn record_termini(&mut self, termini: SequenceTermini) {
        self.seq_total += 1;
        if termini.has_intact_n_term() {
            self.intact_n_count += 1;
        }
        if termini.has_intact_c_term() {
            self.intact_c_count += 1;
        }
    }

    #[inline]
    fn record_seq_values(
        &mut self,
        seq_len: u16,
        mean_res_mass_q: u8,
        vals: &[u8; BIOPHYS_SOA_COLUMN_COUNT],
        non_centroid_pct_cov: Option<(u8, u8)>,
    ) {
        self.seq_len[quantize_seq_len_bin(seq_len) as usize] += 1;
        let mw_deca = member_mw_deca_da(seq_len, mean_res_mass_q);
        self.mw_deca[quantize_mw_deca_bin(mw_deca) as usize] += 1;
        for (col_idx, &val) in vals.iter().enumerate() {
            self.biophys[col_idx][val as usize] += 1;
        }
        if let Some((pct_id, cov)) = non_centroid_pct_cov {
            self.pct_id[pct_id as usize] += 1;
            self.cov[cov as usize] += 1;
        }
    }

    #[inline]
    fn record_multi_cluster_zone(&mut self, member_count: usize, zone: &ClusterBiophysZone) {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "member_count fits in u32 (SeqId space <= u32::MAX)"
        )]
        let mc_u32 = member_count as u32;
        self.cluster_size[quantize_cluster_size_bin(mc_u32) as usize] += 1;
        for col_idx in 0..BIOPHYS_ZONE_U8_COLUMN_COUNT {
            self.zone_min[col_idx][zone.min_cols[col_idx] as usize] += 1;
            self.zone_max[col_idx][zone.max_cols[col_idx] as usize] += 1;
        }
    }

    fn build_raw_stats(&self) -> RawVaultColumnStats {
        let mut stats = VaultColumnStats::EMPTY.with_termini_counts(
            self.seq_total,
            self.intact_n_count,
            self.intact_c_count,
        );
        for col_idx in 0..BIOPHYS_SOA_COLUMN_COUNT {
            stats.biophys_cdf[col_idx] = ColumnCdf256::from_u64_histogram(&self.biophys[col_idx]);
        }
        for col_idx in 0..BIOPHYS_ZONE_U8_COLUMN_COUNT {
            stats.zone_min_cdf[col_idx] = ColumnCdf256::from_u64_histogram(&self.zone_min[col_idx]);
            stats.zone_max_cdf[col_idx] = ColumnCdf256::from_u64_histogram(&self.zone_max[col_idx]);
        }
        stats.seq_len_cdf = ColumnCdf256::from_u64_histogram(&self.seq_len);
        stats.mw_deca_cdf = ColumnCdf256::from_u64_histogram(&self.mw_deca);
        stats.cluster_size_cdf = ColumnCdf256::from_u64_histogram(&self.cluster_size);
        stats.pct_id_cdf = ColumnCdf256::from_u64_histogram(&self.pct_id);
        stats.cov_cdf = ColumnCdf256::from_u64_histogram(&self.cov);
        RawVaultColumnStats::from_stats(stats)
    }
}

struct TerminiPlanesSlice<'a> {
    seq_count: usize,
    multi_cluster_count: usize,
    intact_n_words: &'a [u64],
    intact_c_words: &'a [u64],
    cluster_termini_zones: &'a [u8],
}

impl TerminiPlanesSlice<'_> {
    fn extend_serialized(&self, out: &mut Vec<u8>) {
        if self.seq_count == 0 {
            return;
        }
        let aligned_bp = aligned_soa_bitplane_byte_len(self.seq_count);
        let n_bytes: &[u8] = bytemuck::cast_slice(self.intact_n_words);
        let c_bytes: &[u8] = bytemuck::cast_slice(self.intact_c_words);
        out.extend_from_slice(n_bytes);
        out.resize(out.len() + (aligned_bp - n_bytes.len()), 0);
        out.extend_from_slice(c_bytes);
        out.resize(out.len() + (aligned_bp - c_bytes.len()), 0);
        if self.multi_cluster_count > 0 {
            let aligned_cz = aligned_cluster_termini_zones_byte_len(self.multi_cluster_count);
            out.extend_from_slice(self.cluster_termini_zones);
            out.resize(
                out.len() + (aligned_cz - self.cluster_termini_zones.len()),
                0,
            );
        }
    }

    fn write_to_spool<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        if self.seq_count == 0 {
            return Ok(());
        }
        let aligned_bp = aligned_soa_bitplane_byte_len(self.seq_count);
        let n_bytes: &[u8] = bytemuck::cast_slice(self.intact_n_words);
        let c_bytes: &[u8] = bytemuck::cast_slice(self.intact_c_words);
        writer.write_all(n_bytes)?;
        write_zero_padding(writer, aligned_bp - n_bytes.len())?;
        writer.write_all(c_bytes)?;
        write_zero_padding(writer, aligned_bp - c_bytes.len())?;
        if self.multi_cluster_count > 0 {
            let aligned_cz = aligned_cluster_termini_zones_byte_len(self.multi_cluster_count);
            writer.write_all(self.cluster_termini_zones)?;
            write_zero_padding(writer, aligned_cz - self.cluster_termini_zones.len())?;
        }
        Ok(())
    }
}

/// Accumulates strictly monotonic `seq_id`-ordered planar overflow tables for `PVOVF1`
/// (`INV-OVF-64B-MONOTONIC-1`, `INV-OVF-MW-SENTINEL-COMPLETENESS-3`).
#[derive(Default)]
struct BiophysOverflowAccumulator {
    cys_ids: Vec<u32>,
    cys_vals: Vec<u16>,
    pro_ids: Vec<u32>,
    pro_vals: Vec<u16>,
    trp_tyr_ids: Vec<u32>,
    trp_tyr_vals: Vec<u16>,
    longest_idr_ids: Vec<u32>,
    longest_idr_vals: Vec<u16>,
    a280_x100_ids: Vec<u32>,
    a280_x100_vals: Vec<u16>,
    tm_helices_ids: Vec<u32>,
    tm_helices_vals: Vec<u8>,
    coiled_coils_ids: Vec<u32>,
    coiled_coils_vals: Vec<u8>,
    mw_da_ids: Vec<u32>,
    mw_da_vals: Vec<u32>,
    charge_x10_ids: Vec<u32>,
    charge_x10_vals: Vec<i32>,
}

impl BiophysOverflowAccumulator {
    const fn new() -> Self {
        Self {
            cys_ids: Vec::new(),
            cys_vals: Vec::new(),
            pro_ids: Vec::new(),
            pro_vals: Vec::new(),
            trp_tyr_ids: Vec::new(),
            trp_tyr_vals: Vec::new(),
            longest_idr_ids: Vec::new(),
            longest_idr_vals: Vec::new(),
            a280_x100_ids: Vec::new(),
            a280_x100_vals: Vec::new(),
            tm_helices_ids: Vec::new(),
            tm_helices_vals: Vec::new(),
            coiled_coils_ids: Vec::new(),
            coiled_coils_vals: Vec::new(),
            mw_da_ids: Vec::new(),
            mw_da_vals: Vec::new(),
            charge_x10_ids: Vec::new(),
            charge_x10_vals: Vec::new(),
        }
    }

    #[inline]
    fn record_member(
        &mut self,
        seq_id: u32,
        seq_len: u16,
        cluster_mean_res_mass_q: u8,
        ovf: &SeqBiophysOverflow,
    ) {
        if let Some(v) = ovf.cys() {
            self.cys_ids.push(seq_id);
            self.cys_vals.push(v);
        }
        if let Some(v) = ovf.pro() {
            self.pro_ids.push(seq_id);
            self.pro_vals.push(v);
        }
        if let Some(v) = ovf.trp_tyr() {
            self.trp_tyr_ids.push(seq_id);
            self.trp_tyr_vals.push(v);
        }
        if let Some(v) = ovf.longest_idr() {
            self.longest_idr_ids.push(seq_id);
            self.longest_idr_vals.push(v);
        }
        if let Some(v) = ovf.a280_x100() {
            self.a280_x100_ids.push(seq_id);
            self.a280_x100_vals.push(v);
        }
        if let Some(v) = ovf.tm_helices() {
            self.tm_helices_ids.push(seq_id);
            self.tm_helices_vals.push(v);
        }
        if let Some(v) = ovf.coiled_coils() {
            self.coiled_coils_ids.push(seq_id);
            self.coiled_coils_vals.push(v);
        }
        if let Some(exact_mw) = ovf.mw_da()
            && (member_mw_deca_da(seq_len, cluster_mean_res_mass_q) == u16::MAX
                || exact_mw >= MW_OVERFLOW_THRESHOLD_DA)
        {
            self.mw_da_ids.push(seq_id);
            self.mw_da_vals.push(exact_mw);
        }
        if let Some(v) = ovf.charge_x10() {
            self.charge_x10_ids.push(seq_id);
            self.charge_x10_vals.push(v);
        }
    }

    #[inline]
    fn counts(&self) -> [u32; BIOPHYS_OVERFLOW_TABLE_COUNT] {
        let to_u32 = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        [
            to_u32(self.cys_ids.len()),
            to_u32(self.pro_ids.len()),
            to_u32(self.trp_tyr_ids.len()),
            to_u32(self.longest_idr_ids.len()),
            to_u32(self.a280_x100_ids.len()),
            to_u32(self.tm_helices_ids.len()),
            to_u32(self.coiled_coils_ids.len()),
            to_u32(self.mw_da_ids.len()),
            to_u32(self.charge_x10_ids.len()),
        ]
    }

    #[inline]
    fn expected_byte_len(&self) -> usize {
        expected_biophys_overflow_byte_len(&self.counts())
            .unwrap_or(core::mem::size_of::<RawBiophysOverflowHeader>())
    }

    #[inline]
    fn build_header(&self) -> RawBiophysOverflowHeader {
        let counts = self.counts();
        let total = expected_biophys_overflow_byte_len(&counts)
            .unwrap_or(core::mem::size_of::<RawBiophysOverflowHeader>());
        RawBiophysOverflowHeader {
            magic: PVOVF_BIOPHYS_MAGIC,
            counts,
            reserved_u32: 0,
            total_byte_len: total as u64,
            reserved_u64: 0,
        }
    }

    #[inline]
    fn extend_aligned_table<T: bytemuck::Pod>(out: &mut Vec<u8>, ids: &[u32], vals: &[T]) {
        if ids.is_empty() {
            return;
        }
        let id_bytes: &[u8] = bytemuck::cast_slice(ids);
        let id_aligned =
            aligned_overflow_array_byte_len(ids.len(), core::mem::size_of::<u32>()).unwrap_or(0);
        out.extend_from_slice(id_bytes);
        out.resize(out.len() + (id_aligned - id_bytes.len()), 0);

        let val_bytes: &[u8] = bytemuck::cast_slice(vals);
        let val_aligned =
            aligned_overflow_array_byte_len(vals.len(), core::mem::size_of::<T>()).unwrap_or(0);
        out.extend_from_slice(val_bytes);
        out.resize(out.len() + (val_aligned - val_bytes.len()), 0);
    }

    #[inline]
    fn write_aligned_table<W: Write, T: bytemuck::Pod>(
        writer: &mut W,
        ids: &[u32],
        vals: &[T],
    ) -> std::io::Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let id_bytes: &[u8] = bytemuck::cast_slice(ids);
        let id_aligned =
            aligned_overflow_array_byte_len(ids.len(), core::mem::size_of::<u32>()).unwrap_or(0);
        writer.write_all(id_bytes)?;
        write_zero_padding(writer, id_aligned - id_bytes.len())?;

        let val_bytes: &[u8] = bytemuck::cast_slice(vals);
        let val_aligned =
            aligned_overflow_array_byte_len(vals.len(), core::mem::size_of::<T>()).unwrap_or(0);
        writer.write_all(val_bytes)?;
        write_zero_padding(writer, val_aligned - val_bytes.len())?;
        Ok(())
    }

    fn extend_serialized(&self, out: &mut Vec<u8>) {
        let hdr = self.build_header();
        out.extend_from_slice(bytemuck::bytes_of(&hdr));
        Self::extend_aligned_table(out, &self.cys_ids, &self.cys_vals);
        Self::extend_aligned_table(out, &self.pro_ids, &self.pro_vals);
        Self::extend_aligned_table(out, &self.trp_tyr_ids, &self.trp_tyr_vals);
        Self::extend_aligned_table(out, &self.longest_idr_ids, &self.longest_idr_vals);
        Self::extend_aligned_table(out, &self.a280_x100_ids, &self.a280_x100_vals);
        Self::extend_aligned_table(out, &self.tm_helices_ids, &self.tm_helices_vals);
        Self::extend_aligned_table(out, &self.coiled_coils_ids, &self.coiled_coils_vals);
        Self::extend_aligned_table(out, &self.mw_da_ids, &self.mw_da_vals);
        Self::extend_aligned_table(out, &self.charge_x10_ids, &self.charge_x10_vals);
    }

    fn write_to_spool<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        let hdr = self.build_header();
        writer.write_all(bytemuck::bytes_of(&hdr))?;
        Self::write_aligned_table(writer, &self.cys_ids, &self.cys_vals)?;
        Self::write_aligned_table(writer, &self.pro_ids, &self.pro_vals)?;
        Self::write_aligned_table(writer, &self.trp_tyr_ids, &self.trp_tyr_vals)?;
        Self::write_aligned_table(writer, &self.longest_idr_ids, &self.longest_idr_vals)?;
        Self::write_aligned_table(writer, &self.a280_x100_ids, &self.a280_x100_vals)?;
        Self::write_aligned_table(writer, &self.tm_helices_ids, &self.tm_helices_vals)?;
        Self::write_aligned_table(writer, &self.coiled_coils_ids, &self.coiled_coils_vals)?;
        Self::write_aligned_table(writer, &self.mw_da_ids, &self.mw_da_vals)?;
        Self::write_aligned_table(writer, &self.charge_x10_ids, &self.charge_x10_vals)?;
        Ok(())
    }
}

/// Cohesive parameter struct for [`BiophysIndexSink::append_cluster_biophys_entries`].
#[derive(Copy, Clone)]
pub(super) struct ClusterBiophysAppendInput<'a> {
    pub(super) member_biophys: &'a [RawSeqBiophys],
    pub(super) member_entries: &'a [RawSeqEntry],
    pub(super) member_termini: &'a [SequenceTermini],
    /// Sparse `(intra_cluster_member_idx, SeqBiophysOverflow)` sorted ascending by `member_idx`.
    pub(super) member_overflows: &'a [(u32, SeqBiophysOverflow)],
    pub(super) mean_res_mass_q: u8,
    pub(super) zone: Option<ClusterBiophysZone>,
    pub(super) spool_dir: Option<&'a Path>,
}

pub(super) struct BiophysIndexSink {
    seq_count: usize,
    multi_member_seq_end: usize,
    multi_cluster_count: usize,
    zones: PlanarZonesAccumulator,
    intact_n_words: Vec<u64>,
    intact_c_words: Vec<u64>,
    cluster_termini_zones: Vec<u8>,
    stats_acc: Box<VaultColumnStatsAccumulator>,
    overflow: BiophysOverflowAccumulator,
    backing: BiophysIndexBacking,
}

impl BiophysIndexSink {
    pub(super) fn new() -> Self {
        Self {
            seq_count: 0,
            multi_member_seq_end: 0,
            multi_cluster_count: 0,
            zones: PlanarZonesAccumulator::new(),
            intact_n_words: Vec::new(),
            intact_c_words: Vec::new(),
            cluster_termini_zones: Vec::new(),
            stats_acc: VaultColumnStatsAccumulator::new_boxed(),
            overflow: BiophysOverflowAccumulator::new(),
            backing: BiophysIndexBacking::InMemory {
                columns: Box::new(core::array::from_fn(|_| Vec::new())),
                serialized: Vec::new(),
            },
        }
    }

    /// Returns the exact total serialized byte length of Section 6 (`PVSOA21 + RawVaultColumnStats + PVOVF1`).
    #[inline]
    pub(super) fn expected_byte_len(&self) -> usize {
        expected_soa_biophys_index_byte_len(
            self.seq_count,
            self.multi_cluster_count,
            self.multi_member_seq_end,
        ) + self.overflow.expected_byte_len()
    }

    fn spill_to_spool_if_needed(&mut self, spool_dir: Option<&Path>) -> std::io::Result<()> {
        if let BiophysIndexBacking::InMemory { columns, .. } = &self.backing
            && let Some(dir) = spool_dir
        {
            let mut col_vec = Vec::with_capacity(BIOPHYS_SOA_COLUMN_COUNT);
            for col in &**columns {
                let mut f = BufTempFile::create(dir)?;
                if !col.is_empty() {
                    f.writer.write_all(col)?;
                }
                col_vec.push(f);
            }
            let Ok(col_spools) = col_vec.try_into() else {
                unreachable!("BIOPHYS_SOA_COLUMN_COUNT elements pushed")
            };
            let final_spool = CrcSpool::create(dir)?;
            self.backing = BiophysIndexBacking::Spooled(Box::new(BiophysIndexSpooledState {
                col_spools: Some(col_spools),
                final_spool,
                flushed: false,
            }));
        }
        Ok(())
    }

    #[inline]
    fn record_cluster_termini(
        &mut self,
        base_seq_idx: usize,
        member_termini: &[SequenceTermini],
        is_multi: bool,
    ) {
        let end_word = (base_seq_idx + member_termini.len()).div_ceil(64);
        if end_word > self.intact_n_words.len() {
            self.intact_n_words.resize(end_word, 0);
            self.intact_c_words.resize(end_word, 0);
        }
        let mut tz = 0u8;
        for (m_idx, &termini) in member_termini.iter().enumerate() {
            let seq_idx = base_seq_idx + m_idx;
            let word_idx = seq_idx >> 6;
            let bit = 1u64 << (seq_idx & 63);
            if termini.has_intact_n_term() {
                self.intact_n_words[word_idx] |= bit;
            }
            if termini.has_intact_c_term() {
                self.intact_c_words[word_idx] |= bit;
            }
            self.stats_acc.record_termini(termini);
            tz |= member_termini_zone_bits(termini);
        }
        if is_multi {
            self.cluster_termini_zones.push(tz);
        }
    }

    pub(super) fn append_cluster_biophys_entries(
        &mut self,
        input: ClusterBiophysAppendInput<'_>,
    ) -> std::io::Result<()> {
        let ClusterBiophysAppendInput {
            member_biophys,
            member_entries,
            member_termini,
            member_overflows,
            mean_res_mass_q,
            zone,
            spool_dir,
        } = input;
        debug_assert_eq!(member_biophys.len(), member_entries.len());
        debug_assert_eq!(member_biophys.len(), member_termini.len());
        if member_biophys.is_empty() {
            return Ok(());
        }
        let is_multi = zone.is_some();
        let base_seq_idx = self.seq_count;
        self.record_cluster_termini(base_seq_idx, member_termini, is_multi);
        for &(m_idx_u32, ref ovf) in member_overflows {
            let m_idx = m_idx_u32 as usize;
            if let Some(entry) = member_entries.get(m_idx)
                && let Ok(seq_id) = u32::try_from(base_seq_idx + m_idx)
            {
                self.overflow
                    .record_member(seq_id, entry.seq_len, mean_res_mass_q, ovf);
            }
        }
        self.seq_count += member_biophys.len();
        if let Some(ref z) = zone {
            self.multi_cluster_count += 1;
            self.multi_member_seq_end += member_biophys.len();
            self.zones.push(z);
            self.stats_acc
                .record_multi_cluster_zone(member_biophys.len(), z);
        }
        self.spill_to_spool_if_needed(spool_dir)?;

        match &mut self.backing {
            BiophysIndexBacking::InMemory { columns, .. } => {
                for (m_idx, (b, e)) in member_biophys.iter().zip(member_entries).enumerate() {
                    let vals = SoaBiophysView::extract_column_values(b, e.seq_len, mean_res_mass_q);
                    self.stats_acc.record_seq_values(
                        e.seq_len,
                        mean_res_mass_q,
                        &vals,
                        (is_multi && m_idx > 0)
                            .then_some((e.pct_id_to_centroid, e.cov_to_centroid)),
                    );
                    for (col_idx, &val) in vals[..BIOPHYS_ZONE_U8_COLUMN_COUNT].iter().enumerate() {
                        columns[col_idx].push(val);
                    }
                    if !is_multi {
                        columns[BIOPHYS_ZONE_U8_COLUMN_COUNT]
                            .push(vals[BIOPHYS_ZONE_U8_COLUMN_COUNT]);
                    }
                }
                Ok(())
            }
            BiophysIndexBacking::Spooled(spooled) => {
                if let Some(spools) = &mut spooled.col_spools {
                    for (m_idx, (b, e)) in member_biophys.iter().zip(member_entries).enumerate() {
                        let vals =
                            SoaBiophysView::extract_column_values(b, e.seq_len, mean_res_mass_q);
                        self.stats_acc.record_seq_values(
                            e.seq_len,
                            mean_res_mass_q,
                            &vals,
                            (is_multi && m_idx > 0)
                                .then_some((e.pct_id_to_centroid, e.cov_to_centroid)),
                        );
                        for (col_idx, &val) in
                            vals[..BIOPHYS_ZONE_U8_COLUMN_COUNT].iter().enumerate()
                        {
                            spools[col_idx].writer.write_all(&[val])?;
                        }
                        if !is_multi {
                            spools[BIOPHYS_ZONE_U8_COLUMN_COUNT]
                                .writer
                                .write_all(&[vals[BIOPHYS_ZONE_U8_COLUMN_COUNT]])?;
                        }
                    }
                }
                Ok(())
            }
        }
    }

    fn build_soa_header(&self) -> RawSoaBiophysHeader {
        let aligned_col = aligned_soa_column_byte_len(self.seq_count) as u64;
        let hdr_len = core::mem::size_of::<RawSoaBiophysHeader>() as u64;
        let num_singletons = self.seq_count.saturating_sub(self.multi_member_seq_end);
        let mut columns = [RawBiophysColumnDesc::default(); BIOPHYS_SOA_COLUMN_COUNT];
        for (idx, desc) in columns.iter_mut().enumerate() {
            let col_len = if idx == BIOPHYS_ZONE_U8_COLUMN_COUNT {
                num_singletons
            } else {
                self.seq_count
            };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "idx is 0..16 and col_len fits in u32"
            )]
            {
                desc.column_id = idx as u8;
                desc.byte_len = col_len as u32;
            }
            desc.is_biased_i8 =
                u8::from(pvault_core::types::BiophysicsColumnId::ALL[idx].is_biased_i8());
            desc.offset = hdr_len + (idx as u64) * aligned_col;
        }
        let zones_offset =
            soa_biophys_zones_offset(self.seq_count, self.multi_member_seq_end) as u64;
        let intact_n_term_bits_offset = soa_intact_n_term_bits_offset(
            self.seq_count,
            self.multi_cluster_count,
            self.multi_member_seq_end,
        ) as u64;
        let intact_c_term_bits_offset = soa_intact_c_term_bits_offset(
            self.seq_count,
            self.multi_cluster_count,
            self.multi_member_seq_end,
        ) as u64;
        let cluster_termini_zones_offset = soa_cluster_termini_zones_offset(
            self.seq_count,
            self.multi_cluster_count,
            self.multi_member_seq_end,
        ) as u64;
        RawSoaBiophysHeader {
            magic: PVSOA_BIOPHYS_MAGIC,
            num_seqs: self.seq_count as u64,
            num_multi_clusters: self.multi_cluster_count as u64,
            zones_offset,
            columns,
            intact_n_term_bits_offset,
            intact_c_term_bits_offset,
            cluster_termini_zones_offset,
            biophys_algo_fingerprint: CURRENT_BIOPHYS_ALGO_FINGERPRINT,
        }
    }

    pub(super) fn finalize_section(&mut self) -> std::io::Result<()> {
        let expected = self.expected_byte_len();
        let num_singletons = self.seq_count.saturating_sub(self.multi_member_seq_end);
        let aligned_col = aligned_soa_column_byte_len(self.seq_count);
        let col_pad = aligned_col.saturating_sub(self.seq_count);
        let aligned_col13 = aligned_soa_column_byte_len(num_singletons);
        let col13_pad = aligned_col13.saturating_sub(num_singletons);
        let soa_hdr = self.build_soa_header();
        let raw_stats = self.stats_acc.build_raw_stats();
        let termini_planes = TerminiPlanesSlice {
            seq_count: self.seq_count,
            multi_cluster_count: self.multi_cluster_count,
            intact_n_words: &self.intact_n_words,
            intact_c_words: &self.intact_c_words,
            cluster_termini_zones: &self.cluster_termini_zones,
        };

        match &mut self.backing {
            BiophysIndexBacking::InMemory {
                columns,
                serialized,
            } => {
                if serialized.len() != expected {
                    serialized.clear();
                    serialized.reserve_exact(expected);
                    if expected > 0 {
                        serialized.extend_from_slice(bytemuck::bytes_of(&soa_hdr));
                        for (idx, col) in columns.iter().enumerate() {
                            serialized.extend_from_slice(col);
                            let pad = if idx == BIOPHYS_ZONE_U8_COLUMN_COUNT {
                                col13_pad
                            } else {
                                col_pad
                            };
                            if pad > 0 {
                                serialized.resize(serialized.len() + pad, 0);
                            }
                        }
                        self.zones
                            .extend_serialized(self.multi_cluster_count, serialized);
                        termini_planes.extend_serialized(serialized);
                        serialized.extend_from_slice(bytemuck::bytes_of(&raw_stats));
                        self.overflow.extend_serialized(serialized);
                    }
                }
                Ok(())
            }
            BiophysIndexBacking::Spooled(spooled) => {
                if !spooled.flushed {
                    if expected > 0 {
                        spooled
                            .final_spool
                            .writer_mut()
                            .write_all(bytemuck::bytes_of(&soa_hdr))?;
                        if let Some(spools) = spooled.col_spools.take() {
                            for (idx, spool) in spools.into_iter().enumerate() {
                                let mut reader = spool.into_reader()?;
                                std::io::copy(&mut reader, spooled.final_spool.writer_mut())?;
                                let pad = if idx == BIOPHYS_ZONE_U8_COLUMN_COUNT {
                                    col13_pad
                                } else {
                                    col_pad
                                };
                                if pad > 0 {
                                    write_zero_padding(spooled.final_spool.writer_mut(), pad)?;
                                }
                            }
                        }
                        self.zones.write_to_spool(
                            self.multi_cluster_count,
                            spooled.final_spool.writer_mut(),
                        )?;
                        termini_planes.write_to_spool(spooled.final_spool.writer_mut())?;
                        spooled
                            .final_spool
                            .writer_mut()
                            .write_all(bytemuck::bytes_of(&raw_stats))?;
                        self.overflow
                            .write_to_spool(spooled.final_spool.writer_mut())?;
                    }
                    spooled.flushed = true;
                }
                spooled.final_spool.flush_stats()?;
                Ok(())
            }
        }
    }

    pub(super) fn as_payload(&self) -> SectionPayload<'_> {
        match &self.backing {
            BiophysIndexBacking::InMemory { serialized, .. } => SectionPayload::Slice(serialized),
            BiophysIndexBacking::Spooled(spooled) => {
                let inner = spooled.final_spool.writer_ref();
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
    pub(super) seq_to_protein_id: Vec<u32>,
    pub(super) num_proteins: u32,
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
            seq_to_protein_id: Vec::new(),
            num_proteins: 0,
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
