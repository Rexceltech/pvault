//! Flat 64-Byte-Aligned `PVVSHD01` Binary Shard Writer, Exclusive Output Directory Lock,
//! Generation-Scoped Crash-Atomic Cutover with Direct Directory `fsync`, RAII Rollback,
//! Sequential One-Shard-at-a-Time Read-Back Verifier, and `manifest.json` Serialization
//! (`INV-VEP-PVVSHD01-LAYOUT-1`, `INV-VEP-ATOMIC-IO-1`, `INV-VEP-TRANSITIVE-CV-1`).

use crate::candidate_select::CandidateSelectionStats;
use crate::folds::{CrossFoldLeakageReport, CrossFoldLeakageVerifier, HubCapSummary};
use crate::types::{
    AuxPresenceFlags, BACKBONE_COORD_FLOATS, NO_OFFSET, NUM_AA_CHANNELS, NUM_AUX_CONT_CHANNELS,
    NUM_DEPTH_TIERS, NUM_HSE_CHANNELS, NUM_KINGDOM_RATE_CHANNELS, NUM_PVTOPO_STATES,
    NUM_TIER_SCALAR_CHANNELS, PVVSHD_HEADER_BYTES, PVVSHD_MAGIC, PVVSHD_NUM_SECTIONS,
    PVVSHD_RECORD_BYTES, PVVSHD_SECTION_ALIGN, PVVSHD_VERSION, RawVepRecord, RawVepSectionDesc,
    RawVepShardHeader, STATE3DI_UNMODELED_CODE, StructureModality, VepCorpusStratum, align_up_64,
    f16_bits_is_finite, f16_bits_to_f32, residue_aux_bits, unpack_dssp_3di_u8,
};
use anyhow::{Context, Result, ensure};
use pvault_core::sha256::Sha256Hasher;
use rustix::fs::{FlockOperation, flock};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const WRITE_BUF_BYTES: usize = 1024 * 1024;
const LOCK_FILENAME: &str = ".vep_train.lock";
const MANIFEST_FILENAME: &str = "manifest.json";

/// One fully extracted protein record ready to append into a [`PvvshdShardBuilder`].
#[derive(Clone, Debug)]
pub struct ExtractedVepItem {
    pub accession: String,
    pub record: RawVepRecord,
    pub aa_u8: Vec<u8>,
    pub aux_site_flags_u16: Vec<u16>,
    /// `[L * 4]` `f16` bits (`conformer_rmsf`, `norm_bfactor_z`, `deep_del_prob`, `deep_ins_prob`).
    pub aux_cont_f16: Vec<u16>,
    /// Empty when `modality == None`; `[L * 12]` `f32` otherwise.
    pub coord_n_ca_c_o_f32: Vec<f32>,
    pub coord_mask_u8: Vec<u8>,
    pub coord_qual_f16: Vec<u16>,
    /// Empty when `modality == None`; `[L]` `u8` packed `dssp_2bit | (state3di_5bit << 2)`.
    pub dssp_3di_u8: Vec<u8>,
    /// Empty when `modality == None`; `[L * 2]` `f16` normalized `[hse_up, hse_down]`.
    pub hse_up_down_f16: Vec<u16>,
    /// Empty when `num_conformers <= 1`; `[(num_conformers - 1) * L * 12]` `f32` otherwise.
    pub sec_conf_n_ca_c_o_f32: Vec<f32>,
    pub sec_conf_mask_u8: Vec<u8>,
    /// Populated `(distinct_tier, shell)` blocks in popcount order (`popcnt * L * 20` bytes).
    pub phylo_shells_u8: Vec<u8>,
    /// `[num_distinct_tiers * L * 4]` `f16` bits.
    pub phylo_tier_scalars_f16: Vec<u16>,
    /// `[L * 20]` `f16` bits (empty when no MSA).
    pub deep_aa_target_f16: Vec<u16>,
    /// `[L * 2]` `f16` bits (empty when no MSA).
    pub phylo_kingdom_rate_f16: Vec<u16>,
    /// `[homolog_count * L]` `u8` (empty when `homolog_count == 0`).
    pub homolog_aa_u8: Vec<u8>,
    /// `[num_distinct_tiers * (L + 1)]` local CSR offsets into `apc_edge_dst_u16`.
    pub apc_local_row_offsets: Vec<u32>,
    pub apc_edge_dst_u16: Vec<u16>,
    pub apc_edge_val_f16: Vec<u16>,
    /// `[L * 13]` `f16` bits (empty when `PVTOPO_V2` absent).
    pub pvtopo_posteriors_f16: Vec<u16>,
}

/// Flat 1D CSR accumulator for a single `PVVSHD01` shard (`<= max_shard_bytes`).
#[derive(Clone, Debug)]
pub struct PvvshdShardBuilder {
    shard_index: u32,
    records: Vec<RawVepRecord>,
    accession_offsets: Vec<u32>,
    accession_bytes: Vec<u8>,
    aa_u8: Vec<u8>,
    aux_site_flags_u16: Vec<u16>,
    aux_cont_f16: Vec<u16>,
    coord_n_ca_c_o_f32: Vec<f32>,
    coord_mask_u8: Vec<u8>,
    coord_qual_f16: Vec<u16>,
    sec_conf_n_ca_c_o_f32: Vec<f32>,
    sec_conf_mask_u8: Vec<u8>,
    phylo_shells_u8: Vec<u8>,
    phylo_tier_scalars_f16: Vec<u16>,
    deep_aa_target_f16: Vec<u16>,
    phylo_kingdom_rate_f16: Vec<u16>,
    homolog_aa_u8: Vec<u8>,
    apc_row_offsets_u32: Vec<u32>,
    apc_edge_dst_u16: Vec<u16>,
    apc_edge_val_f16: Vec<u16>,
    pvtopo_posteriors_f16: Vec<u16>,
    dssp_3di_u8: Vec<u8>,
    hse_up_down_f16: Vec<u16>,
}

impl PvvshdShardBuilder {
    #[must_use]
    pub fn new(shard_index: u32) -> Self {
        Self {
            shard_index,
            records: Vec::new(),
            accession_offsets: vec![0u32],
            accession_bytes: Vec::new(),
            aa_u8: Vec::new(),
            aux_site_flags_u16: Vec::new(),
            aux_cont_f16: Vec::new(),
            coord_n_ca_c_o_f32: Vec::new(),
            coord_mask_u8: Vec::new(),
            coord_qual_f16: Vec::new(),
            sec_conf_n_ca_c_o_f32: Vec::new(),
            sec_conf_mask_u8: Vec::new(),
            phylo_shells_u8: Vec::new(),
            phylo_tier_scalars_f16: Vec::new(),
            deep_aa_target_f16: Vec::new(),
            phylo_kingdom_rate_f16: Vec::new(),
            homolog_aa_u8: Vec::new(),
            apc_row_offsets_u32: Vec::new(),
            apc_edge_dst_u16: Vec::new(),
            apc_edge_val_f16: Vec::new(),
            pvtopo_posteriors_f16: Vec::new(),
            dssp_3di_u8: Vec::new(),
            hse_up_down_f16: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub fn num_records(&self) -> usize {
        self.records.len()
    }

    /// Estimated serialized byte footprint of the buffered shard (including header & alignment slack).
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        let bytes = PVVSHD_HEADER_BYTES
            + self.records.len() * PVVSHD_RECORD_BYTES
            + self.accession_offsets.len() * 4
            + self.accession_bytes.len()
            + self.aa_u8.len()
            + self.aux_site_flags_u16.len() * 2
            + self.aux_cont_f16.len() * 2
            + self.coord_n_ca_c_o_f32.len() * 4
            + self.coord_mask_u8.len()
            + self.coord_qual_f16.len() * 2
            + self.sec_conf_n_ca_c_o_f32.len() * 4
            + self.sec_conf_mask_u8.len()
            + self.phylo_shells_u8.len()
            + self.phylo_tier_scalars_f16.len() * 2
            + self.deep_aa_target_f16.len() * 2
            + self.phylo_kingdom_rate_f16.len() * 2
            + self.homolog_aa_u8.len()
            + self.apc_row_offsets_u32.len() * 4
            + self.apc_edge_dst_u16.len() * 2
            + self.apc_edge_val_f16.len() * 2
            + self.pvtopo_posteriors_f16.len() * 2
            + self.dssp_3di_u8.len()
            + self.hse_up_down_f16.len() * 2
            + PVVSHD_NUM_SECTIONS * PVVSHD_SECTION_ALIGN;
        bytes as u64
    }

    /// Validates tensor shapes/finiteness and appends one extracted protein record into the flat
    /// 1D CSR arrays, returning the populated `RawVepRecord` with assigned offsets.
    pub fn push(&mut self, item: &ExtractedVepItem) -> Result<RawVepRecord> {
        let l = usize::from(item.record.seq_len);
        validate_item_base_and_finiteness(item, l)?;

        let mut rec = item.record;
        rec.res_offset = u64::try_from(self.aa_u8.len())?;
        self.push_3d_sections(item, l, &mut rec)?;
        self.push_msa_sections(item, l, &mut rec)?;
        self.push_homolog_and_pvtopo(item, l, &mut rec)?;

        self.records.push(rec);
        self.accession_bytes
            .extend_from_slice(item.accession.as_bytes());
        let next_acc_off = u32::try_from(self.accession_bytes.len())
            .context("Shard accession arena exceeded u32::MAX")?;
        self.accession_offsets.push(next_acc_off);
        self.aa_u8.extend_from_slice(&item.aa_u8);
        self.aux_site_flags_u16
            .extend_from_slice(&item.aux_site_flags_u16);
        self.aux_cont_f16.extend_from_slice(&item.aux_cont_f16);
        Ok(rec)
    }

    fn push_3d_sections(
        &mut self,
        item: &ExtractedVepItem,
        l: usize,
        rec: &mut RawVepRecord,
    ) -> Result<()> {
        if item.coord_n_ca_c_o_f32.is_empty() {
            ensure!(
                item.dssp_3di_u8.is_empty() && item.hse_up_down_f16.is_empty(),
                "ExtractedVepItem '{}' carries 3D geom tracks without 3D coords",
                item.accession
            );
            rec.coord_offset = NO_OFFSET;
        } else {
            ensure!(
                item.coord_n_ca_c_o_f32.len() == l * BACKBONE_COORD_FLOATS
                    && item.coord_mask_u8.len() == l
                    && item.coord_qual_f16.len() == l
                    && item.dssp_3di_u8.len() == l
                    && item.hse_up_down_f16.len() == l * NUM_HSE_CHANNELS,
                "ExtractedVepItem '{}' 3D coordinate/geometry lengths inconsistent with seq_len={l}",
                item.accession
            );
            rec.coord_offset = u64::try_from(self.coord_mask_u8.len())?;
            self.coord_n_ca_c_o_f32
                .extend_from_slice(&item.coord_n_ca_c_o_f32);
            self.coord_mask_u8.extend_from_slice(&item.coord_mask_u8);
            self.coord_qual_f16.extend_from_slice(&item.coord_qual_f16);
            self.dssp_3di_u8.extend_from_slice(&item.dssp_3di_u8);
            self.hse_up_down_f16
                .extend_from_slice(&item.hse_up_down_f16);
        }

        if item.sec_conf_n_ca_c_o_f32.is_empty() {
            rec.sec_conf_offset = NO_OFFSET;
        } else {
            let extra = usize::from(rec.num_conformers.saturating_sub(1));
            ensure!(
                extra > 0
                    && item.sec_conf_n_ca_c_o_f32.len() == extra * l * BACKBONE_COORD_FLOATS
                    && item.sec_conf_mask_u8.len() == extra * l,
                "ExtractedVepItem '{}' secondary conformer tensor lengths inconsistent",
                item.accession
            );
            rec.sec_conf_offset = u64::try_from(self.sec_conf_mask_u8.len())?;
            self.sec_conf_n_ca_c_o_f32
                .extend_from_slice(&item.sec_conf_n_ca_c_o_f32);
            self.sec_conf_mask_u8
                .extend_from_slice(&item.sec_conf_mask_u8);
        }
        Ok(())
    }

    fn push_msa_sections(
        &mut self,
        item: &ExtractedVepItem,
        l: usize,
        rec: &mut RawVepRecord,
    ) -> Result<()> {
        if item.deep_aa_target_f16.is_empty() {
            rec.msa_res_offset = NO_OFFSET;
            rec.shell_block_offset = NO_OFFSET;
            rec.tier_scalar_offset = NO_OFFSET;
            rec.apc_row_offset = NO_OFFSET;
            return Ok(());
        }
        let dt = usize::from(rec.num_distinct_tiers);
        let pop_shells = rec.shell_present_mask.count_ones() as usize;
        ensure!(
            (1..=NUM_DEPTH_TIERS).contains(&dt)
                && item.deep_aa_target_f16.len() == l * NUM_AA_CHANNELS
                && item.phylo_kingdom_rate_f16.len() == l * NUM_KINGDOM_RATE_CHANNELS
                && item.phylo_tier_scalars_f16.len() == dt * l * NUM_TIER_SCALAR_CHANNELS
                && item.phylo_shells_u8.len() == pop_shells * l * NUM_AA_CHANNELS
                && item.apc_local_row_offsets.len() == dt * (l + 1)
                && item.apc_edge_dst_u16.len() == item.apc_edge_val_f16.len(),
            "ExtractedVepItem '{}' MSA tensor lengths inconsistent with seq_len={l}, dt={dt}",
            item.accession
        );
        rec.msa_res_offset = u64::try_from(self.deep_aa_target_f16.len() / NUM_AA_CHANNELS)?;
        self.deep_aa_target_f16
            .extend_from_slice(&item.deep_aa_target_f16);
        self.phylo_kingdom_rate_f16
            .extend_from_slice(&item.phylo_kingdom_rate_f16);

        if pop_shells > 0 {
            rec.shell_block_offset = u64::try_from(self.phylo_shells_u8.len() / NUM_AA_CHANNELS)?;
            self.phylo_shells_u8
                .extend_from_slice(&item.phylo_shells_u8);
        } else {
            rec.shell_block_offset = NO_OFFSET;
        }

        rec.tier_scalar_offset =
            u64::try_from(self.phylo_tier_scalars_f16.len() / NUM_TIER_SCALAR_CHANNELS)?;
        self.phylo_tier_scalars_f16
            .extend_from_slice(&item.phylo_tier_scalars_f16);

        let global_edge_base = u32::try_from(self.apc_edge_dst_u16.len())
            .context("Shard APC-MI edge count exceeded u32::MAX")?;
        rec.apc_row_offset = u64::try_from(self.apc_row_offsets_u32.len())?;
        for &local_off in &item.apc_local_row_offsets {
            let global_off = global_edge_base
                .checked_add(local_off)
                .context("Shard APC-MI edge offset overflowed u32::MAX")?;
            self.apc_row_offsets_u32.push(global_off);
        }
        self.apc_edge_dst_u16
            .extend_from_slice(&item.apc_edge_dst_u16);
        self.apc_edge_val_f16
            .extend_from_slice(&item.apc_edge_val_f16);
        Ok(())
    }

    fn push_homolog_and_pvtopo(
        &mut self,
        item: &ExtractedVepItem,
        l: usize,
        rec: &mut RawVepRecord,
    ) -> Result<()> {
        if item.homolog_aa_u8.is_empty() {
            rec.homolog_offset = NO_OFFSET;
        } else {
            ensure!(
                item.homolog_aa_u8.len() == usize::from(rec.homolog_count) * l,
                "ExtractedVepItem '{}' homolog_aa_u8 length mismatch",
                item.accession
            );
            rec.homolog_offset = u64::try_from(self.homolog_aa_u8.len())?;
            self.homolog_aa_u8.extend_from_slice(&item.homolog_aa_u8);
        }

        if item.pvtopo_posteriors_f16.is_empty() {
            rec.pvtopo_offset = NO_OFFSET;
        } else {
            ensure!(
                item.pvtopo_posteriors_f16.len() == l * NUM_PVTOPO_STATES,
                "ExtractedVepItem '{}' pvtopo_posteriors_f16 length mismatch",
                item.accession
            );
            rec.pvtopo_offset =
                u64::try_from(self.pvtopo_posteriors_f16.len() / NUM_PVTOPO_STATES)?;
            self.pvtopo_posteriors_f16
                .extend_from_slice(&item.pvtopo_posteriors_f16);
        }
        Ok(())
    }

    fn section_payloads(&self) -> [(&[u8], u32, &'static str, &'static str); PVVSHD_NUM_SECTIONS] {
        [
            (
                bytemuck::cast_slice(&self.records),
                u32::try_from(PVVSHD_RECORD_BYTES).unwrap_or(192),
                "records",
                "RawVepRecord[192B]",
            ),
            (
                bytemuck::cast_slice(&self.accession_offsets),
                4,
                "accession_offsets",
                "uint32",
            ),
            (&self.accession_bytes, 1, "accession_bytes", "uint8"),
            (&self.aa_u8, 1, "aa_u8", "uint8"),
            (
                bytemuck::cast_slice(&self.aux_site_flags_u16),
                2,
                "aux_site_flags_u16",
                "uint16",
            ),
            (
                bytemuck::cast_slice(&self.aux_cont_f16),
                2,
                "aux_cont_f16",
                "float16",
            ),
            (
                bytemuck::cast_slice(&self.coord_n_ca_c_o_f32),
                4,
                "coord_n_ca_c_o_f32",
                "float32",
            ),
            (&self.coord_mask_u8, 1, "coord_mask_u8", "uint8"),
            (
                bytemuck::cast_slice(&self.coord_qual_f16),
                2,
                "coord_qual_f16",
                "float16",
            ),
            (
                bytemuck::cast_slice(&self.sec_conf_n_ca_c_o_f32),
                4,
                "sec_conf_n_ca_c_o_f32",
                "float32",
            ),
            (&self.sec_conf_mask_u8, 1, "sec_conf_mask_u8", "uint8"),
            (&self.phylo_shells_u8, 1, "phylo_shells_u8", "uint8"),
            (
                bytemuck::cast_slice(&self.phylo_tier_scalars_f16),
                2,
                "phylo_tier_scalars_f16",
                "float16",
            ),
            (
                bytemuck::cast_slice(&self.deep_aa_target_f16),
                2,
                "deep_aa_target_f16",
                "float16",
            ),
            (
                bytemuck::cast_slice(&self.phylo_kingdom_rate_f16),
                2,
                "phylo_kingdom_rate_f16",
                "float16",
            ),
            (&self.homolog_aa_u8, 1, "homolog_aa_u8", "uint8"),
            (
                bytemuck::cast_slice(&self.apc_row_offsets_u32),
                4,
                "apc_mi_row_offsets_u32",
                "uint32",
            ),
            (
                bytemuck::cast_slice(&self.apc_edge_dst_u16),
                2,
                "apc_mi_edge_dst_u16",
                "uint16",
            ),
            (
                bytemuck::cast_slice(&self.apc_edge_val_f16),
                2,
                "apc_mi_edge_val_f16",
                "float16",
            ),
            (
                bytemuck::cast_slice(&self.pvtopo_posteriors_f16),
                2,
                "pvtopo_posteriors_f16",
                "float16",
            ),
            (&self.dssp_3di_u8, 1, "dssp_3di_u8", "uint8"),
            (
                bytemuck::cast_slice(&self.hse_up_down_f16),
                2,
                "hse_up_down_f16",
                "float16",
            ),
        ]
    }

    /// Serializes this shard sequentially in one pass into `tmp_path` (`BufWriter` + `sync_all`),
    /// embedding `payload_sha256` (`[1024..EOF]`) in the 1,024-byte header and computing the
    /// full-file `sha256_hex` (`[0..EOF]`) simultaneously (`INV-VEP-PVVSHD01-LAYOUT-1`).
    pub fn write_staged_file(
        &self,
        tmp_path: &Path,
        final_filename: String,
    ) -> Result<ShardManifestEntry> {
        let payloads = self.section_payloads();
        let (header, payload_sha_hex, section_manifests) = self.build_shard_header(&payloads)?;
        let (written, full_sha_hex) = stream_aligned_shard(tmp_path, &header, &payloads)?;

        Ok(ShardManifestEntry {
            filename: final_filename,
            shard_index: self.shard_index,
            num_records: header.num_records,
            total_residues: header.total_residues,
            total_3d_residues: header.total_3d_residues,
            total_msa_residues: header.total_msa_residues,
            total_apc_edges: header.total_apc_edges,
            byte_len: written as u64,
            sha256_hex: full_sha_hex,
            payload_sha256_hex: payload_sha_hex,
            header_crc32c: header.header_crc32c,
            sections: section_manifests,
        })
    }

    fn build_shard_header(
        &self,
        payloads: &[(&[u8], u32, &'static str, &'static str); PVVSHD_NUM_SECTIONS],
    ) -> Result<(RawVepShardHeader, String, Vec<ShardSectionManifest>)> {
        let zero_pad = [0u8; PVVSHD_SECTION_ALIGN];
        let mut payload_hasher = Sha256Hasher::new();
        let mut sections = [RawVepSectionDesc::default(); PVVSHD_NUM_SECTIONS];
        let mut section_manifests = Vec::with_capacity(PVVSHD_NUM_SECTIONS);
        let mut cursor = PVVSHD_HEADER_BYTES;

        for (idx, &(bytes, elem_size, name, dtype)) in payloads.iter().enumerate() {
            let aligned_offset = align_up_64(cursor);
            let pre_pad = aligned_offset - cursor;
            if pre_pad > 0 {
                payload_hasher.update(&zero_pad[..pre_pad]);
                cursor = aligned_offset;
            }
            let crc = crc32c::crc32c(bytes);
            payload_hasher.update(bytes);
            cursor += bytes.len();
            let padded_end = align_up_64(cursor);
            let post_pad = padded_end - cursor;
            if post_pad > 0 {
                payload_hasher.update(&zero_pad[..post_pad]);
                cursor = padded_end;
            }

            sections[idx] = RawVepSectionDesc {
                offset: aligned_offset as u64,
                byte_len: bytes.len() as u64,
                crc32c: crc,
                elem_size,
            };
            section_manifests.push(ShardSectionManifest {
                name: name.to_owned(),
                offset: aligned_offset as u64,
                byte_len: bytes.len() as u64,
                elem_size,
                dtype: dtype.to_owned(),
                crc32c: crc,
            });
        }

        let payload_sha_digest = payload_hasher.finalize();
        let mut header = RawVepShardHeader {
            magic: PVVSHD_MAGIC,
            version: PVVSHD_VERSION,
            shard_index: self.shard_index,
            num_records: u32::try_from(self.records.len())?,
            num_sections: u32::try_from(PVVSHD_NUM_SECTIONS).unwrap_or(22),
            flags: 0,
            record_bytes: u32::try_from(PVVSHD_RECORD_BYTES).unwrap_or(192),
            total_residues: self.aa_u8.len() as u64,
            total_3d_residues: self.coord_mask_u8.len() as u64,
            total_msa_residues: (self.deep_aa_target_f16.len() / NUM_AA_CHANNELS) as u64,
            total_apc_edges: self.apc_edge_dst_u16.len() as u64,
            payload_sha256: payload_sha_digest.to_bytes(),
            reserved_prefix: [0u8; 28],
            header_crc32c: 0,
            sections,
            reserved_tail: [0u8; 368],
        };
        header.header_crc32c = header.compute_header_crc32c();
        Ok((header, payload_sha_digest.to_hex(), section_manifests))
    }
}

fn validate_item_base_and_finiteness(item: &ExtractedVepItem, l: usize) -> Result<()> {
    ensure!(
        l > 0
            && item.aa_u8.len() == l
            && item.aux_site_flags_u16.len() == l
            && item.aux_cont_f16.len() == l * NUM_AUX_CONT_CHANNELS,
        "ExtractedVepItem '{}' base tensor lengths inconsistent with seq_len={l}",
        item.accession
    );
    ensure!(
        item.coord_n_ca_c_o_f32.iter().all(|v| v.is_finite())
            && item.sec_conf_n_ca_c_o_f32.iter().all(|v| v.is_finite())
            && item.aux_cont_f16.iter().all(|&b| f16_bits_is_finite(b))
            && item.coord_qual_f16.iter().all(|&b| f16_bits_is_finite(b))
            && item.hse_up_down_f16.iter().all(|&b| f16_bits_is_finite(b))
            && item
                .phylo_tier_scalars_f16
                .iter()
                .all(|&b| f16_bits_is_finite(b))
            && item
                .deep_aa_target_f16
                .iter()
                .all(|&b| f16_bits_is_finite(b))
            && item
                .phylo_kingdom_rate_f16
                .iter()
                .all(|&b| f16_bits_is_finite(b))
            && item.apc_edge_val_f16.iter().all(|&b| f16_bits_is_finite(b))
            && item
                .pvtopo_posteriors_f16
                .iter()
                .all(|&b| f16_bits_is_finite(b)),
        "ExtractedVepItem '{}' contains non-finite coordinate or f16 values",
        item.accession
    );
    ensure!(
        item.dssp_3di_u8.iter().all(|&b| {
            let (_, s3di) = unpack_dssp_3di_u8(b);
            (b & 0x80) == 0 && s3di <= STATE3DI_UNMODELED_CODE
        }),
        "ExtractedVepItem '{}' contains invalid packed dssp_3di_u8 code",
        item.accession
    );
    Ok(())
}

fn stream_aligned_shard(
    tmp_path: &Path,
    header: &RawVepShardHeader,
    payloads: &[(&[u8], u32, &'static str, &'static str); PVVSHD_NUM_SECTIONS],
) -> Result<(usize, String)> {
    let zero_pad = [0u8; PVVSHD_SECTION_ALIGN];
    let file = File::create(tmp_path)
        .with_context(|| format!("Failed to create staged shard {}", tmp_path.display()))?;
    let mut writer = BufWriter::with_capacity(WRITE_BUF_BYTES, file);
    let mut full_hasher = Sha256Hasher::new();

    let hdr_bytes = bytemuck::bytes_of(header);
    writer.write_all(hdr_bytes)?;
    full_hasher.update(hdr_bytes);
    let mut written = hdr_bytes.len();

    for &(bytes, _, _, _) in payloads {
        let aligned_offset = align_up_64(written);
        let pre_pad = aligned_offset - written;
        if pre_pad > 0 {
            writer.write_all(&zero_pad[..pre_pad])?;
            full_hasher.update(&zero_pad[..pre_pad]);
            written += pre_pad;
        }
        writer.write_all(bytes)?;
        full_hasher.update(bytes);
        written += bytes.len();
        let padded_end = align_up_64(written);
        let post_pad = padded_end - written;
        if post_pad > 0 {
            writer.write_all(&zero_pad[..post_pad])?;
            full_hasher.update(&zero_pad[..post_pad]);
            written += post_pad;
        }
    }

    writer.flush()?;
    let inner_file = writer
        .into_inner()
        .map_err(|e| anyhow::anyhow!("Flush failed on {}: {}", tmp_path.display(), e.error()))?;
    inner_file.sync_all()?;
    Ok((written, full_hasher.finalize().to_hex()))
}

/// Fail-closed `fsync` directly on a directory descriptor (`INV-VEP-ATOMIC-IO-1`).
pub fn sync_dir_strict(dir: &Path) -> Result<()> {
    let f = File::open(dir)
        .with_context(|| format!("Failed to open directory {} for fsync", dir.display()))?;
    f.sync_all()
        .with_context(|| format!("Failed to fsync directory {}", dir.display()))?;
    Ok(())
}

/// Exclusive non-blocking advisory output directory lock (`<out_dir>/.vep_train.lock`).
pub struct OutputDirLock {
    _file: File,
}

impl OutputDirLock {
    pub fn acquire(out_dir: &Path) -> Result<Self> {
        fs::create_dir_all(out_dir)
            .with_context(|| format!("Failed to create output directory {}", out_dir.display()))?;
        let lock_path = out_dir.join(LOCK_FILENAME);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .with_context(|| format!("Failed to open lock file {}", lock_path.display()))?;
        flock(&file, FlockOperation::NonBlockingLockExclusive).with_context(|| {
            format!(
                "Another pvault extract-vep-train process already holds exclusive lock {}",
                lock_path.display()
            )
        })?;
        Ok(Self { _file: file })
    }
}

/// Generation-scoped crash-atomic staging manager with RAII rollback (`INV-VEP-ATOMIC-IO-1`).
pub struct StagedVepShardSet {
    out_dir: PathBuf,
    generation: String,
    _lock: OutputDirLock,
    staged_pairs: Vec<(PathBuf, PathBuf, ShardManifestEntry)>,
    promoted_paths: Vec<PathBuf>,
    tmp_manifest_path: Option<PathBuf>,
    committed: bool,
}

impl StagedVepShardSet {
    /// Acquires the exclusive `<out_dir>/.vep_train.lock`, reconciles and sweeps any orphaned
    /// `.tmp_*` or unreferenced `shard_*.pvvshd` files left by prior crashes, and initializes a
    /// fresh unique generation tag.
    pub fn new(out_dir: &Path) -> Result<Self> {
        let lock = OutputDirLock::acquire(out_dir)?;
        sweep_orphans_under_lock(out_dir)?;

        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        let pid = std::process::id();
        let generation = format!("gen_{ts_ms}_{pid}");

        Ok(Self {
            out_dir: out_dir.to_path_buf(),
            generation,
            _lock: lock,
            staged_pairs: Vec::new(),
            promoted_paths: Vec::new(),
            tmp_manifest_path: None,
            committed: false,
        })
    }

    /// Writes `builder` to a generation-tagged `.tmp_shard_<gen>_NNN.pvvshd` file (`fsync`'d).
    pub fn stage_shard(&mut self, builder: &PvvshdShardBuilder) -> Result<ShardManifestEntry> {
        let idx = builder.shard_index;
        let final_name = format!("shard_{}_{idx:03}.pvvshd", self.generation);
        let tmp_name = format!(".tmp_{final_name}");
        let tmp_path = self.out_dir.join(tmp_name);
        let final_path = self.out_dir.join(&final_name);

        let entry = match builder.write_staged_file(&tmp_path, final_name) {
            Ok(entry) => entry,
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(err);
            }
        };
        self.staged_pairs
            .push((tmp_path, final_path, entry.clone()));
        Ok(entry)
    }

    /// Returns `(staged_tmp_path, expected_manifest_entry)` slices for independent read-back verification.
    #[must_use]
    pub fn staged_entries(&self) -> Vec<(&Path, &ShardManifestEntry)> {
        self.staged_pairs
            .iter()
            .map(|(tmp, _, entry)| (tmp.as_path(), entry))
            .collect()
    }

    /// Crash-atomic multi-shard cutover (`INV-VEP-ATOMIC-IO-1`):
    /// 1. Rename every verified `.tmp_shard_<gen>_NNN.pvvshd -> shard_<gen>_NNN.pvvshd` + `fsync(out_dir)`.
    /// 2. Write & `fsync` `.tmp_manifest.<pid>` -> atomic rename to `manifest.json` + `fsync(out_dir)`.
    /// 3. Disarm rollback guard, prune superseded prior-generation `shard_*.pvvshd`, final `fsync(out_dir)`.
    pub fn commit(mut self, manifest: &VepTrainManifest) -> Result<()> {
        // Step 1: Promote all new generation shards (non-colliding filenames).
        for (tmp_path, final_path, _) in &self.staged_pairs {
            fs::rename(tmp_path, final_path).with_context(|| {
                format!(
                    "Failed to promote staged shard {} -> {}",
                    tmp_path.display(),
                    final_path.display()
                )
            })?;
            self.promoted_paths.push(final_path.clone());
        }
        sync_dir_strict(&self.out_dir)?;

        // Step 2: Atomic manifest swap (single crash-atomic commit point).
        let tmp_manifest = self
            .out_dir
            .join(format!(".tmp_manifest.{}", std::process::id()));
        self.tmp_manifest_path = Some(tmp_manifest.clone());
        let json_bytes = serde_json::to_vec_pretty(manifest)?;
        {
            let mut f = File::create(&tmp_manifest).with_context(|| {
                format!("Failed to create temp manifest {}", tmp_manifest.display())
            })?;
            f.write_all(&json_bytes)?;
            f.flush()?;
            f.sync_all()?;
        }
        let final_manifest = self.out_dir.join(MANIFEST_FILENAME);
        fs::rename(&tmp_manifest, &final_manifest).with_context(|| {
            format!(
                "Failed to atomically swap manifest {} -> {}",
                tmp_manifest.display(),
                final_manifest.display()
            )
        })?;
        // Manifest swap is the atomic commit point: disarm RAII rollback immediately before
        // syncing directory metadata so a post-commit sync error can never unlink live shards.
        self.tmp_manifest_path = None;
        self.committed = true;
        sync_dir_strict(&self.out_dir)?;

        // Step 3: Prune superseded generation shards.
        let active_names: HashSet<&str> = manifest
            .shards
            .iter()
            .map(|s| s.filename.as_str())
            .collect();
        prune_unreferenced_shards(&self.out_dir, &active_names)?;
        sync_dir_strict(&self.out_dir)?;
        Ok(())
    }
}

impl Drop for StagedVepShardSet {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        if let Some(ref p) = self.tmp_manifest_path {
            let _ = fs::remove_file(p);
        }
        for (tmp_path, _, _) in &self.staged_pairs {
            let _ = fs::remove_file(tmp_path);
        }
        for promoted in &self.promoted_paths {
            let _ = fs::remove_file(promoted);
        }
    }
}

fn sweep_orphans_under_lock(out_dir: &Path) -> Result<()> {
    let manifest_path = out_dir.join(MANIFEST_FILENAME);
    let active_shards: HashSet<String> = if manifest_path.exists() {
        fs::read(&manifest_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<VepTrainManifest>(&bytes).ok())
            .map_or_default(|m| m.shards.into_iter().map(|s| s.filename).collect())
    } else {
        HashSet::new()
    };

    let active_refs: HashSet<&str> = active_shards.iter().map(String::as_str).collect();
    prune_unreferenced_shards(out_dir, &active_refs)?;
    sync_dir_strict(out_dir)?;
    Ok(())
}

fn prune_unreferenced_shards(out_dir: &Path, active_shards: &HashSet<&str>) -> Result<()> {
    for entry_res in fs::read_dir(out_dir)
        .with_context(|| format!("Failed to read output directory {}", out_dir.display()))?
    {
        let entry = entry_res?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str == LOCK_FILENAME || name_str == MANIFEST_FILENAME {
            continue;
        }
        let is_tmp = name_str.starts_with(".tmp_shard_") || name_str.starts_with(".tmp_manifest.");
        let is_stale_shard = name_str.starts_with("shard_")
            && name_str.ends_with(".pvvshd")
            && !active_shards.contains(name_str);
        if is_tmp || is_stale_shard {
            let _ = fs::remove_file(entry.path());
        }
    }
    Ok(())
}

/// Independently reads back every staged `.pvvshd` shard strictly ONE AT A TIME (never holding
/// multiple shards in memory), verifying magic, version, 64B alignment, `header_crc32c`, all 20
/// section `crc32c`s, `payload_sha256`, full-file `sha256`, finite values, probability simplex
/// normalization, CSR edge bounds, and `0` cross-fold transitive leakage (`INV-VEP-ATOMIC-IO-1`,
/// `INV-VEP-TRANSITIVE-CV-1`).
pub fn verify_staged_shards_sequential(
    staged: &[(&Path, &ShardManifestEntry)],
    hub_cap: &HubCapSummary,
) -> Result<CrossFoldLeakageReport> {
    let mut leakage_verifier = CrossFoldLeakageVerifier::new(hub_cap);

    for &(path, expected) in staged {
        let mut buf = Vec::new();
        {
            let mut f = File::open(path)
                .with_context(|| format!("Failed to open staged shard {}", path.display()))?;
            f.read_to_end(&mut buf)?;
        }
        ensure!(
            buf.len() as u64 == expected.byte_len,
            "Staged shard {} byte length {} != expected {}",
            path.display(),
            buf.len(),
            expected.byte_len
        );
        ensure!(
            buf.len() >= PVVSHD_HEADER_BYTES && buf.len().is_multiple_of(PVVSHD_SECTION_ALIGN),
            "Staged shard {} size {} violates 64B alignment",
            path.display(),
            buf.len()
        );

        let full_sha_hex = Sha256Hasher::digest(&buf).to_hex();
        ensure!(
            full_sha_hex == expected.sha256_hex,
            "Staged shard {} full-file SHA-256 mismatch",
            path.display()
        );

        let header: RawVepShardHeader = bytemuck::pod_read_unaligned(&buf[..PVVSHD_HEADER_BYTES]);
        ensure!(
            header.magic == PVVSHD_MAGIC
                && header.version == PVVSHD_VERSION
                && header.num_sections == u32::try_from(PVVSHD_NUM_SECTIONS).unwrap_or(20)
                && header.record_bytes == u32::try_from(PVVSHD_RECORD_BYTES).unwrap_or(192),
            "Staged shard {} invalid header magic/version/section metadata",
            path.display()
        );
        ensure!(
            header.header_crc32c == header.compute_header_crc32c(),
            "Staged shard {} header_crc32c mismatch",
            path.display()
        );
        let actual_payload_sha = Sha256Hasher::digest(&buf[PVVSHD_HEADER_BYTES..]).to_bytes();
        ensure!(
            actual_payload_sha == header.payload_sha256,
            "Staged shard {} payload_sha256 mismatch",
            path.display()
        );

        // Validate all 20 section bounds, 64B offsets, and CRC-32C checksums.
        let mut sec_slices: [&[u8]; PVVSHD_NUM_SECTIONS] = [&[]; PVVSHD_NUM_SECTIONS];
        for (idx, desc) in header.sections.iter().enumerate() {
            let off = usize::try_from(desc.offset)?;
            let len = usize::try_from(desc.byte_len)?;
            ensure!(
                off >= PVVSHD_HEADER_BYTES
                    && off.is_multiple_of(PVVSHD_SECTION_ALIGN)
                    && off.checked_add(len).is_some_and(|e| e <= buf.len()),
                "Staged shard {} section {idx} out-of-bounds or unaligned",
                path.display()
            );
            let slice = &buf[off..off + len];
            ensure!(
                crc32c::crc32c(slice) == desc.crc32c,
                "Staged shard {} section {idx} CRC-32C mismatch",
                path.display()
            );
            sec_slices[idx] = slice;
        }

        verify_shard_records_and_semantics(path, &header, &sec_slices, &mut leakage_verifier)?;
        // `buf` dropped here before opening the next shard!
    }

    let report = leakage_verifier.finish();
    ensure!(
        report.is_zero_leakage(),
        "Post-build cross-fold leakage detected across staged PVVSHD01 shards: {report:?}"
    );
    Ok(report)
}

fn verify_shard_records_and_semantics(
    path: &Path,
    header: &RawVepShardHeader,
    sec: &[&[u8]; PVVSHD_NUM_SECTIONS],
    leakage: &mut CrossFoldLeakageVerifier,
) -> Result<()> {
    let n_rec = header.num_records as usize;
    ensure!(
        sec[0].len() == n_rec * PVVSHD_RECORD_BYTES,
        "Staged shard {} records section length mismatch",
        path.display()
    );
    let coord_f32: &[f32] = bytemuck::cast_slice(sec[6]);
    let sec_conf_f32: &[f32] = bytemuck::cast_slice(sec[9]);
    let apc_val: &[u16] = bytemuck::cast_slice(sec[18]);
    let dssp_3di: &[u8] = sec[20];
    let hse_f16: &[u16] = bytemuck::cast_slice(sec[21]);
    ensure!(
        coord_f32.iter().all(|v| v.is_finite()) && sec_conf_f32.iter().all(|v| v.is_finite()),
        "Staged shard {} contains non-finite 3D coordinates",
        path.display()
    );
    ensure!(
        apc_val.iter().all(|&b| f16_bits_is_finite(b)),
        "Staged shard {} contains non-finite APC-MI edge weights",
        path.display()
    );
    ensure!(
        dssp_3di.iter().all(|&b| {
            let (_, s3di) = unpack_dssp_3di_u8(b);
            (b & 0x80) == 0 && s3di <= STATE3DI_UNMODELED_CODE
        }),
        "Staged shard {} contains invalid packed dssp_3di_u8 codes",
        path.display()
    );
    ensure!(
        hse_f16.iter().all(|&b| {
            if !f16_bits_is_finite(b) {
                return false;
            }
            let v = f16_bits_to_f32(b);
            (0.0..=1.0).contains(&v)
        }),
        "Staged shard {} contains out-of-range or non-finite hse_up_down_f16 values",
        path.display()
    );

    for r_idx in 0..n_rec {
        let rec: RawVepRecord = bytemuck::pod_read_unaligned(
            &sec[0][r_idx * PVVSHD_RECORD_BYTES..(r_idx + 1) * PVVSHD_RECORD_BYTES],
        );
        ensure!(
            rec.fold_id < 5
                && VepCorpusStratum::from_u8(rec.stratum).is_some()
                && StructureModality::from_u8(rec.modality).is_some(),
            "Staged shard {} record {r_idx} invalid fold_id/stratum/modality",
            path.display()
        );
        leakage.observe_record(&rec);
        verify_one_record_tensors(path, r_idx, &rec, sec)?;
    }
    Ok(())
}

fn verify_one_record_tensors(
    path: &Path,
    r_idx: usize,
    rec: &RawVepRecord,
    sec: &[&[u8]; PVVSHD_NUM_SECTIONS],
) -> Result<()> {
    let l = usize::from(rec.seq_len);
    let res_off = usize::try_from(rec.res_offset)?;
    let aux_site_flags: &[u16] = bytemuck::cast_slice(sec[4]);
    let shells_u8 = sec[11];
    let deep_aa_f16: &[u16] = bytemuck::cast_slice(sec[13]);
    let apc_rows: &[u32] = bytemuck::cast_slice(sec[16]);
    let apc_dst: &[u16] = bytemuck::cast_slice(sec[17]);
    let pvtopo_f16: &[u16] = bytemuck::cast_slice(sec[19]);
    let dssp_3di = sec[20];
    let hse_f16: &[u16] = bytemuck::cast_slice(sec[21]);

    ensure!(
        res_off
            .checked_add(l)
            .is_some_and(|e| e <= aux_site_flags.len()),
        "Staged shard {} record {r_idx} res_offset={res_off} + len={l} exceeds aux_site_flags",
        path.display()
    );
    if rec.coord_offset != NO_OFFSET {
        let c_off = usize::try_from(rec.coord_offset)?;
        ensure!(
            c_off.checked_add(l).is_some_and(|e| e <= dssp_3di.len())
                && c_off
                    .checked_add(l)
                    .and_then(|v| v.checked_mul(NUM_HSE_CHANNELS))
                    .is_some_and(|e| e <= hse_f16.len()),
            "Staged shard {} record {r_idx} coord_offset out of bounds for 3D geom tracks",
            path.display()
        );
    }

    if rec.shell_block_offset != NO_OFFSET {
        let pop_shells = rec.shell_present_mask.count_ones() as usize;
        let base = usize::try_from(rec.shell_block_offset)?
            .checked_mul(NUM_AA_CHANNELS)
            .context("shell_block_offset overflow")?;
        let total_bytes = pop_shells
            .checked_mul(l)
            .and_then(|v| v.checked_mul(NUM_AA_CHANNELS))
            .context("shell block byte length overflow")?;
        ensure!(
            base.checked_add(total_bytes)
                .is_some_and(|e| e <= shells_u8.len()),
            "Staged shard {} record {r_idx} shell block out of bounds",
            path.display()
        );
        for blk in 0..pop_shells {
            for c in 0..l {
                let pos = base + (blk * l + c) * NUM_AA_CHANNELS;
                let sum: u32 = shells_u8[pos..pos + NUM_AA_CHANNELS]
                    .iter()
                    .map(|&v| u32::from(v))
                    .sum();
                ensure!(
                    sum == 0 || sum == 255,
                    "Staged shard {} record {r_idx} shell simplex sum={sum} != 0|255",
                    path.display()
                );
            }
        }
    }

    if rec.msa_res_offset != NO_OFFSET {
        let m_off = usize::try_from(rec.msa_res_offset)?;
        let m_end = m_off
            .checked_add(l)
            .and_then(|v| v.checked_mul(NUM_AA_CHANNELS))
            .context("msa_res_offset overflow")?;
        ensure!(
            m_end <= deep_aa_f16.len(),
            "Staged shard {} record {r_idx} deep_aa_target_f16 out of bounds",
            path.display()
        );
        for c in 0..l {
            if (aux_site_flags[res_off + c] & residue_aux_bits::HAS_MSA_COL) != 0 {
                let base = (m_off + c) * NUM_AA_CHANNELS;
                verify_f16_prob_row(
                    &deep_aa_f16[base..base + NUM_AA_CHANNELS],
                    path,
                    r_idx,
                    c,
                    "deep_aa_target_f16",
                )?;
            }
        }
    }

    verify_record_apc_and_pvtopo(path, r_idx, rec, l, apc_rows, apc_dst, pvtopo_f16)
}

fn verify_record_apc_and_pvtopo(
    path: &Path,
    r_idx: usize,
    rec: &RawVepRecord,
    l: usize,
    apc_rows: &[u32],
    apc_dst: &[u16],
    pvtopo_f16: &[u16],
) -> Result<()> {
    if rec.apc_row_offset != NO_OFFSET {
        let dt = usize::from(rec.num_distinct_tiers);
        let r_base = usize::try_from(rec.apc_row_offset)?;
        let r_end = dt
            .checked_mul(l + 1)
            .and_then(|v| r_base.checked_add(v))
            .context("apc_row_offset overflow")?;
        ensure!(
            r_end <= apc_rows.len(),
            "Staged shard {} record {r_idx} apc_row_offset out of bounds",
            path.display()
        );
        for t in 0..dt {
            let t_off = r_base + t * (l + 1);
            for c in 0..l {
                let s = apc_rows[t_off + c] as usize;
                let e = apc_rows[t_off + c + 1] as usize;
                ensure!(
                    s <= e && e <= apc_dst.len(),
                    "Staged shard {} record {r_idx} APC-MI CSR offsets invalid ({s}..{e})",
                    path.display()
                );
                for &nbr in &apc_dst[s..e] {
                    ensure!(
                        usize::from(nbr) != c && usize::from(nbr) < l,
                        "Staged shard {} record {r_idx} APC-MI invalid partner {nbr} for col {c}",
                        path.display()
                    );
                }
            }
        }
    }

    if rec.pvtopo_offset != NO_OFFSET {
        let p_off = usize::try_from(rec.pvtopo_offset)?;
        let p_end = p_off
            .checked_add(l)
            .and_then(|v| v.checked_mul(NUM_PVTOPO_STATES))
            .context("pvtopo_offset overflow")?;
        ensure!(
            p_end <= pvtopo_f16.len(),
            "Staged shard {} record {r_idx} pvtopo_posteriors_f16 out of bounds",
            path.display()
        );
        for c in 0..l {
            let base = (p_off + c) * NUM_PVTOPO_STATES;
            verify_f16_prob_row(
                &pvtopo_f16[base..base + NUM_PVTOPO_STATES],
                path,
                r_idx,
                c,
                "pvtopo_posteriors_f16",
            )?;
        }
    }
    Ok(())
}

fn verify_f16_prob_row(
    row: &[u16],
    path: &Path,
    r_idx: usize,
    col: usize,
    name: &str,
) -> Result<()> {
    let mut sum = 0.0f32;
    for &bits in row {
        ensure!(
            f16_bits_is_finite(bits),
            "Staged shard {} record {r_idx} non-finite {name}",
            path.display()
        );
        sum += f16_bits_to_f32(bits);
    }
    ensure!(
        (sum - 1.0).abs() <= 2e-2,
        "Staged shard {} record {r_idx} col {col} {name} sum={sum}",
        path.display()
    );
    Ok(())
}

/// Section manifest entry persisted inside `manifest.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardSectionManifest {
    pub name: String,
    pub offset: u64,
    pub byte_len: u64,
    pub elem_size: u32,
    pub dtype: String,
    pub crc32c: u32,
}

/// Per-shard manifest entry persisted inside `manifest.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardManifestEntry {
    pub filename: String,
    pub shard_index: u32,
    pub num_records: u32,
    pub total_residues: u64,
    pub total_3d_residues: u64,
    pub total_msa_residues: u64,
    pub total_apc_edges: u64,
    pub byte_len: u64,
    pub sha256_hex: String,
    pub payload_sha256_hex: String,
    pub header_crc32c: u32,
    pub sections: Vec<ShardSectionManifest>,
}

/// Auxiliary & modality coverage summary persisted in `manifest.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VepCoverageSummary {
    pub total_clusters: usize,
    pub total_residues: u64,
    pub total_3d_residues: u64,
    pub total_msa_residues: u64,
    pub total_conformers: u64,
    pub total_apc_edges: u64,
    pub by_stratum: BTreeMap<String, usize>,
    pub by_fold: [usize; 5],
    pub with_3d_coords: usize,
    pub with_3d_geom_tracks: usize,
    pub with_multi_conformer_rmsf: usize,
    pub with_norm_bfactor: usize,
    pub with_bioassembly_interface_eval: usize,
    pub with_bioassembly_interface_pos: usize,
    pub with_biolip2_eval: usize,
    pub with_biolip2_pos: usize,
    pub with_sprot_site_eval: usize,
    pub with_sprot_site_pos: usize,
    pub with_sprot_disulfid_pos: usize,
    pub with_sprot_ptm_pos: usize,
    pub with_sprot_nucleic_bind_pos: usize,
    pub with_pvtopo_v2: usize,
    pub with_msa: usize,
    pub with_homologs: usize,
    pub with_phylo_kingdom_rate: usize,
}

impl VepCoverageSummary {
    pub fn observe_record(&mut self, rec: &RawVepRecord, apc_edges: u64) {
        self.total_clusters += 1;
        let l = u64::from(rec.seq_len);
        self.total_residues += l;
        if rec.coord_offset != NO_OFFSET {
            self.total_3d_residues += l;
        }
        if rec.msa_res_offset != NO_OFFSET {
            self.total_msa_residues += l;
        }
        self.total_conformers += u64::from(rec.num_conformers);
        self.total_apc_edges += apc_edges;

        if let Some(s) = VepCorpusStratum::from_u8(rec.stratum) {
            *self.by_stratum.entry(s.as_str().to_owned()).or_insert(0) += 1;
        }
        if usize::from(rec.fold_id) < 5 {
            self.by_fold[usize::from(rec.fold_id)] += 1;
        }
        let flags = AuxPresenceFlags(rec.aux_flags);
        if flags.contains(AuxPresenceFlags::HAS_3D_COORDS) {
            self.with_3d_coords += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_3D_GEOM_TRACKS) {
            self.with_3d_geom_tracks += 1;
        }
        if flags.contains(AuxPresenceFlags::CONFORMER_RMSF) {
            self.with_multi_conformer_rmsf += 1;
        }
        if flags.contains(AuxPresenceFlags::NORM_BFACTOR) {
            self.with_norm_bfactor += 1;
        }
        if flags.contains(AuxPresenceFlags::BIOASSEMBLY_INTERFACE) {
            self.with_bioassembly_interface_eval += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_POSITIVE_INTERFACE) {
            self.with_bioassembly_interface_pos += 1;
        }
        if flags.contains(AuxPresenceFlags::BIOLIP2_LIGAND_METAL) {
            self.with_biolip2_eval += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_POSITIVE_LIGAND_OR_METAL) {
            self.with_biolip2_pos += 1;
        }
        if flags.contains(AuxPresenceFlags::SPROT_ACTIVE_SITE) {
            self.with_sprot_site_eval += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_POSITIVE_SPROT_SITE) {
            self.with_sprot_site_pos += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_POSITIVE_SPROT_DISULFID) {
            self.with_sprot_disulfid_pos += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_POSITIVE_SPROT_PTM) {
            self.with_sprot_ptm_pos += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_POSITIVE_SPROT_NUCLEIC_BIND) {
            self.with_sprot_nucleic_bind_pos += 1;
        }
        if flags.contains(AuxPresenceFlags::PVTOPO_V2) {
            self.with_pvtopo_v2 += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_MSA) {
            self.with_msa += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_HOMOLOGS) {
            self.with_homologs += 1;
        }
        if flags.contains(AuxPresenceFlags::PHYLO_KINGDOM_RATE) {
            self.with_phylo_kingdom_rate += 1;
        }
    }
}

/// Deterministic skip counters recorded in `manifest.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VepSkippedCounters {
    pub skipped_decode_failed: usize,
    pub skipped_len_bounds: usize,
    pub skipped_no_canonical_aa: usize,
    pub skipped_missing_3d_for_3d_stratum: usize,
}

/// Extraction resource telemetry recorded in `manifest.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VepExtractionTelemetry {
    pub phase_a_secs: f64,
    pub phase_b_secs: f64,
    pub verify_secs: f64,
    pub total_elapsed_secs: f64,
    pub clusters_per_sec: f64,
    pub total_shard_bytes: u64,
    pub peak_rss_mib: Option<f64>,
    pub anon_rss_mib: Option<f64>,
    pub threads_used: usize,
}

/// Top-level `manifest.json` persisted atomically alongside `shard_<gen>_NNN.pvvshd`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VepTrainManifest {
    pub format_magic: String,
    pub format_version: u32,
    pub header_bytes: usize,
    pub record_bytes: usize,
    pub num_sections: usize,
    pub unsupervised_only: bool,
    pub selection: CandidateSelectionStats,
    pub hub_cap: HubCapSummary,
    pub cross_fold_leakage: CrossFoldLeakageReport,
    pub coverage: VepCoverageSummary,
    pub skipped: VepSkippedCounters,
    pub telemetry: VepExtractionTelemetry,
    pub shards: Vec<ShardManifestEntry>,
}

/// Reads `/proc/self/status` `VmHWM` in MiB (Linux best-effort telemetry).
#[must_use]
pub fn read_proc_vmhwm_mib() -> Option<f64> {
    read_proc_status_kib("VmHWM:").map(|kib| (kib as f64) / 1024.0)
}

/// Reads `/proc/self/status` `RssAnon` in MiB (Linux best-effort telemetry).
#[must_use]
pub fn read_proc_rss_anon_mib() -> Option<f64> {
    read_proc_status_kib("RssAnon:").map(|kib| (kib as f64) / 1024.0)
}

fn read_proc_status_kib(prefix: &str) -> Option<u64> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(prefix) {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{f32_to_f16_bits, quantize_simplex_20_u8};

    fn make_synthetic_item(
        acc: &str,
        fold_id: u8,
        u30_cid: u32,
        seq_hash: u64,
    ) -> ExtractedVepItem {
        let l = 36usize;
        let mut aux_flags = AuxPresenceFlags::NONE;
        aux_flags.insert(AuxPresenceFlags::HAS_3D_COORDS);
        aux_flags.insert(AuxPresenceFlags::HAS_3D_GEOM_TRACKS);
        aux_flags.insert(AuxPresenceFlags::HAS_MSA);
        aux_flags.insert(AuxPresenceFlags::HAS_HOMOLOGS);
        aux_flags.insert(AuxPresenceFlags::PVTOPO_V2);

        let mut aux_site_flags = vec![residue_aux_bits::HAS_MSA_COL; l];
        aux_site_flags[5] |= residue_aux_bits::BIOASSEMBLY_INTERFACE;
        aux_site_flags[6] |= residue_aux_bits::SPROT_DISULFID | residue_aux_bits::SPROT_PTM;

        let mut shells = Vec::with_capacity(l * 20);
        let q = quantize_simplex_20_u8(&[0.05; 20]);
        for _ in 0..l {
            shells.extend_from_slice(&q);
        }
        let deep_aa = vec![f32_to_f16_bits(0.05); l * 20];
        let pvtopo = vec![f32_to_f16_bits(1.0 / 13.0); l * 13];
        let mut apc_rows = vec![0u32; l + 1];
        for (i, slot) in apc_rows.iter_mut().enumerate().skip(1) {
            *slot = u32::from(i >= 3);
        }

        ExtractedVepItem {
            accession: acc.to_owned(),
            record: RawVepRecord {
                seq_hash64: seq_hash,
                u30_cid,
                seq_len: u16::try_from(l).unwrap_or(36),
                fold_id,
                stratum: VepCorpusStratum::Pdb100 as u8,
                modality: StructureModality::Experimental as u8,
                num_conformers: 1,
                num_distinct_tiers: 1,
                tier_dedup_map: [0, 0, 0],
                shell_present_mask: 1,
                homolog_count: 1,
                aux_flags: aux_flags.bits(),
                ..RawVepRecord::default()
            },
            aa_u8: vec![0u8; l],
            aux_site_flags_u16: aux_site_flags,
            aux_cont_f16: vec![f32_to_f16_bits(0.1); l * 4],
            coord_n_ca_c_o_f32: vec![1.0; l * 12],
            coord_mask_u8: vec![1u8; l],
            coord_qual_f16: vec![f32_to_f16_bits(0.0); l],
            dssp_3di_u8: vec![crate::types::pack_dssp_3di_u8(1, 7); l],
            hse_up_down_f16: vec![f32_to_f16_bits(0.5); l * 2],
            sec_conf_n_ca_c_o_f32: Vec::new(),
            sec_conf_mask_u8: Vec::new(),
            phylo_shells_u8: shells,
            phylo_tier_scalars_f16: vec![f32_to_f16_bits(0.5); l * 4],
            deep_aa_target_f16: deep_aa,
            phylo_kingdom_rate_f16: vec![f32_to_f16_bits(0.5); l * 2],
            homolog_aa_u8: vec![1u8; l],
            apc_local_row_offsets: apc_rows,
            apc_edge_dst_u16: vec![15u16],
            apc_edge_val_f16: vec![f32_to_f16_bits(0.25)],
            pvtopo_posteriors_f16: pvtopo,
        }
    }

    #[test]
    fn roundtrip_write_verify_commit_and_raii_rollback() -> Result<()> {
        let dir = tempfile::tempdir()?;
        // 1. Verify RAII rollback leaves directory clean when dropped without commit.
        {
            let mut staged = StagedVepShardSet::new(dir.path())?;
            let mut b = PvvshdShardBuilder::new(0);
            b.push(&make_synthetic_item("1ABC_A", 0, 100, 111))?;
            let _ = staged.stage_shard(&b)?;
            // Drop without commit!
        }
        let leftover: Vec<_> = fs::read_dir(dir.path())?
            .filter_map(Result::ok)
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.ends_with(".pvvshd"))
            })
            .collect();
        assert!(
            leftover.is_empty(),
            "RAII guard must unlink staged shards on abort"
        );

        // 2. Full stage -> sequential verify -> crash-atomic commit.
        let mut staged = StagedVepShardSet::new(dir.path())?;
        let mut b = PvvshdShardBuilder::new(0);
        b.push(&make_synthetic_item("1ABC_A", 0, 100, 111))?;
        b.push(&make_synthetic_item("2DEF_A", 1, 200, 222))?;
        let entry = staged.stage_shard(&b)?;
        let report =
            verify_staged_shards_sequential(&staged.staged_entries(), &HubCapSummary::default())?;
        assert!(report.is_zero_leakage());
        assert_eq!(report.total_records_checked, 2);

        let manifest = VepTrainManifest {
            format_magic: "PVVSHD01".to_owned(),
            format_version: PVVSHD_VERSION,
            header_bytes: PVVSHD_HEADER_BYTES,
            record_bytes: PVVSHD_RECORD_BYTES,
            num_sections: PVVSHD_NUM_SECTIONS,
            unsupervised_only: true,
            selection: CandidateSelectionStats::default(),
            hub_cap: HubCapSummary::default(),
            cross_fold_leakage: report,
            coverage: VepCoverageSummary::default(),
            skipped: VepSkippedCounters::default(),
            telemetry: VepExtractionTelemetry::default(),
            shards: vec![entry.clone()],
        };
        staged.commit(&manifest)?;
        assert!(dir.path().join("manifest.json").exists());
        assert!(dir.path().join(&entry.filename).exists());

        // 3. Re-extraction abort must preserve committed gen-1 manifest & shard, and clean up
        //    only gen-2 staged files; next run must also sweep crash orphans.
        let orphan_path = dir.path().join("shard_9999_000.pvvshd");
        fs::write(&orphan_path, b"orphan")?;
        {
            let mut staged2 = StagedVepShardSet::new(dir.path())?;
            // Startup sweep must have removed unreferenced crash orphan while keeping gen-1.
            assert!(!orphan_path.exists());
            assert!(dir.path().join(&entry.filename).exists());

            // Second concurrent writer must fail immediately on exclusive `.vep_train.lock`.
            let contended = StagedVepShardSet::new(dir.path());
            assert!(
                contended.is_err(),
                "exclusive lock must reject concurrent writer"
            );

            let mut b2 = PvvshdShardBuilder::new(0);
            b2.push(&make_synthetic_item("3GHI_A", 2, 300, 333))?;
            let _ = staged2.stage_shard(&b2)?;
            // Drop staged2 without commit -> gen-1 must remain intact!
        }
        assert!(dir.path().join("manifest.json").exists());
        assert!(dir.path().join(&entry.filename).exists());
        Ok(())
    }
}
