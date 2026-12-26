//! Flat 64-Byte-Aligned `PVVSHD01`/`PVVSHD02` Binary Shard Writer, Exclusive Output Directory Lock,
//! Generation-Scoped Crash-Atomic Cutover with Direct Directory `fsync`, RAII Rollback,
//! Sequential One-Shard-at-a-Time Read-Back Verifier, and `manifest.json` Serialization
//! (`INV-VEP-PVVSHD01-LAYOUT-1`, `INV-VEP-ATOMIC-IO-1`, `INV-VEP-TRANSITIVE-CV-1`).

use crate::candidate_select::CandidateSelectionStats;
use crate::folds::{CrossFoldLeakageReport, CrossFoldLeakageVerifier, HubCapSummary};
use crate::types::{
    AuxPresenceFlags, BACKBONE_COORD_FLOATS, CofactorPocketBits, GAUSS_DCA_PAIR_RECORD_BYTES,
    MAX_HOMOLOGS, MAX_HOMOLOGS_V4, MAX_PARTNER_RESIDUES, NO_OFFSET, NUM_AA_CHANNELS,
    NUM_AUX_CONT_CHANNELS, NUM_CLOSURE_3D_CHANNELS, NUM_COFACTOR_GEOM_CHANNELS, NUM_DEPTH_TIERS,
    NUM_GNM_DYNAMICS_CHANNELS, NUM_HSE_CHANNELS, NUM_INDEL_HMM_CHANNELS, NUM_KINGDOM_RATE_CHANNELS,
    NUM_PHYLO_SHELLS_V4, NUM_PVTOPO_STATES, NUM_TIER_SCALAR_CHANNELS, NUM_TKF91_INDEL_CHANNELS,
    PVVSHD_HEADER_BYTES, PVVSHD_MAGIC, PVVSHD_NUM_SECTIONS, PVVSHD_RECORD_BYTES,
    PVVSHD_SECTION_ALIGN, PVVSHD_V4_HEADER_BYTES, PVVSHD_V4_MAGIC, PVVSHD_V4_NUM_SECTIONS,
    PVVSHD_V4_RECORD_BYTES, PVVSHD_V4_VERSION, PVVSHD_VERSION, PVVSHD02_MAGIC,
    PVVSHD02_NUM_SECTIONS, PVVSHD02_RECORD_BYTES, PVVSHD02_VERSION, PVVSHD03_MAGIC,
    PVVSHD03_NUM_SECTIONS, PVVSHD03_RECORD_BYTES, PVVSHD03_VERSION, RawVepRecord, RawVepRecordV2,
    RawVepRecordV4, RawVepSectionDesc, RawVepShardHeader, RawVepShardHeaderV2, RawVepShardHeaderV3,
    RawVepShardHeaderV4, STATE3DI_UNMODELED_CODE, StructureModality, VepCorpusStratum,
    VepShardFormatVersion, align_up_64, f16_bits_is_finite, f16_bits_to_f32, residue_aux_bits,
    unpack_dssp_3di_u8,
};
use anyhow::{Context, Result, bail, ensure};
use pvault_core::epistasis::{GAUSS_DCA_MIN_SEQ_SEP, GaussDcaPairRecord};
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
    /// `PVVSHD02` `#22`: `[num_distinct_tiers * L * 20]` `u8` (empty in `V1` or no MSA).
    pub evo_clade_jump_u8: Vec<u8>,
    /// `PVVSHD02` `#23`: `[num_distinct_tiers * L * 20]` `u8` (empty in `V1` or no MSA).
    pub evo_clade_depth_u8: Vec<u8>,
    /// `PVVSHD02` `#24`: `[L * 4]` `f16` bits (`[p_md, p_dd, p_mi, p_ii]`, empty in `V1` or no MSA).
    pub indel_hmm_trans_f16: Vec<u16>,
    /// `PVVSHD02` `#25`: `[L]` `u8` 4-bit validity mask (empty in `V1` or no MSA).
    pub indel_hmm_valid_u8: Vec<u8>,
    /// `PVVSHD02` `#26`: `[L * 20]` `u8` quantized insertion AA simplex (empty in `V1` or no MSA).
    pub indel_ins_aa_u8: Vec<u8>,
    /// `PVVSHD02` `#27`: `[P * 12]` `f32` partner backbone coordinates (`0 <= P <= 256`, empty in `V1`).
    pub partner_coord_n_ca_c_o_f32: Vec<f32>,
    /// `PVVSHD02` `#28`: `[P]` `u32` packed `(chain_id | (orig_res_idx << 16))` (empty in `V1`).
    pub partner_meta_u32: Vec<u32>,
    /// `PVVSHD02` `#29`: `[L]` `u16` AA-agnostic `PV3DCOF2` pocket mask (empty in `V1` or no 3D).
    pub cofactor_class_mask_u16: Vec<u16>,
    /// `PVVSHD02` `#30`: `[L * 2]` `f16` bits (`[min_dist_norm, donor_density_norm]`, empty in `V1` or no 3D).
    pub cofactor_geom_f16: Vec<u16>,
    /// `PVVSHD02` `#31`: `[L * 5]` `f16` bits sequence-free 3D closure & H-bond counts (empty in `V1` or no 3D).
    pub closure_3d_f16: Vec<u16>,
    /// `PVVSHD02` `#32`: `[L]` `u8` backbone-only `IndelSsClass | (ca_bridge_valid << 7)` (empty in `V1` or no 3D).
    pub indel_ss_class_u8: Vec<u8>,
    /// `PVVSHD03` `#33`: `[num_distinct_tiers * L * 20]` `f16` bits WT-free LOO GEMME epi (empty in `V1`/`V2` or no MSA).
    pub evo_gemme_epi_f16: Vec<u16>,
    /// `PVVSHD03` `#34`: `[num_distinct_tiers * L * 20]` `f16` bits WT-free homolog-only GEMME ind (empty in `V1`/`V2` or no MSA).
    pub evo_gemme_ind_f16: Vec<u16>,
    /// `PVVSHD04` 5-shell `log1p(Neff)` `[3 tiers × 5 shells]` (`f16` bits). Zeroed in `V1..V3`.
    pub shell_log1p_neff_v4_f16: [u16; NUM_DEPTH_TIERS * NUM_PHYLO_SHELLS_V4],
    /// `PVVSHD04` `#35`: `[num_distinct_tiers * L * 20]` `f16` bits Boltzmann-LOO (`β=4.0`).
    pub evo_boltz_loo_b4_f16: Vec<u16>,
    /// `PVVSHD04` `#36`: `[num_distinct_tiers * L * 20]` `f16` bits Boltzmann-LOO (`β=16.0`).
    pub evo_boltz_loo_b16_f16: Vec<u16>,
    /// `PVVSHD04` `#37`: `[num_distinct_tiers * L * 4]` `f16` bits TKF91 indel persistence.
    pub evo_tkf91_indel_f16: Vec<u16>,
    /// `PVVSHD04` `#38`: `[num_distinct_tiers * (L + 1)]` local CSR offsets into `gauss_dca_edge_*`.
    pub gauss_dca_local_row_offsets: Vec<u32>,
    /// `PVVSHD04` `#39`: directed `GaussDCA` neighbor indices.
    pub gauss_dca_edge_dst_u16: Vec<u16>,
    /// `PVVSHD04` `#40`: directed `GaussDCA` APC-Frobenius weights (`f16` bits).
    pub gauss_dca_edge_frob_f16: Vec<u16>,
    /// `PVVSHD04` `#41`: canonical undirected top-8 reciprocal `J_Gauss` blocks (Full tier only).
    pub gauss_dca_j_pairs: Vec<GaussDcaPairRecord>,
    /// `PVVSHD04` `#42`: `[L * 3]` `f16` bits bounded GNM spectral mechanics (empty when no 3D).
    pub gnm_dynamics_f16: Vec<u16>,
    /// `PVVSHD04` `#43`: `[L * 20]` `f16` bits pure-physics side-chain `ΔΔG` (empty when no 3D).
    pub phys_ddg_f16: Vec<u16>,
}

/// Flat 1D CSR accumulator for a single `PVVSHD01`..`PVVSHD04` shard (`<= max_shard_bytes`).
#[derive(Clone, Debug)]
pub struct PvvshdShardBuilder {
    shard_index: u32,
    format: VepShardFormatVersion,
    records_v1: Vec<RawVepRecord>,
    records_v2: Vec<RawVepRecordV2>,
    records_v4: Vec<RawVepRecordV4>,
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
    // PVVSHD02 sections #22..#32 (empty in V1):
    evo_clade_jump_u8: Vec<u8>,
    evo_clade_depth_u8: Vec<u8>,
    indel_hmm_trans_f16: Vec<u16>,
    indel_hmm_valid_u8: Vec<u8>,
    indel_ins_aa_u8: Vec<u8>,
    partner_coord_n_ca_c_o_f32: Vec<f32>,
    partner_meta_u32: Vec<u32>,
    cofactor_class_mask_u16: Vec<u16>,
    cofactor_geom_f16: Vec<u16>,
    closure_3d_f16: Vec<u16>,
    indel_ss_class_u8: Vec<u8>,
    // PVVSHD03 sections #33..#34 (empty in V1/V2):
    evo_gemme_epi_f16: Vec<u16>,
    evo_gemme_ind_f16: Vec<u16>,
    // PVVSHD04 sections #35..#43 (empty in V1/V2/V3):
    evo_boltz_loo_b4_f16: Vec<u16>,
    evo_boltz_loo_b16_f16: Vec<u16>,
    evo_tkf91_indel_f16: Vec<u16>,
    gauss_dca_row_offsets_u32: Vec<u32>,
    gauss_dca_edge_dst_u16: Vec<u16>,
    gauss_dca_edge_frob_f16: Vec<u16>,
    gauss_dca_j_pairs: Vec<GaussDcaPairRecord>,
    gnm_dynamics_f16: Vec<u16>,
    phys_ddg_f16: Vec<u16>,
}

impl PvvshdShardBuilder {
    /// Creates a `PVVSHD01` (`V1`) shard builder (backwards-compatible default).
    #[must_use]
    pub fn new(shard_index: u32) -> Self {
        Self::with_format(shard_index, VepShardFormatVersion::V1)
    }

    /// Creates a shard builder configured explicitly for `PVVSHD01` (`V1`) or `PVVSHD02` (`V2`).
    #[must_use]
    pub fn with_format(shard_index: u32, format: VepShardFormatVersion) -> Self {
        Self {
            shard_index,
            format,
            records_v1: Vec::new(),
            records_v2: Vec::new(),
            records_v4: Vec::new(),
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
            evo_clade_jump_u8: Vec::new(),
            evo_clade_depth_u8: Vec::new(),
            indel_hmm_trans_f16: Vec::new(),
            indel_hmm_valid_u8: Vec::new(),
            indel_ins_aa_u8: Vec::new(),
            partner_coord_n_ca_c_o_f32: Vec::new(),
            partner_meta_u32: Vec::new(),
            cofactor_class_mask_u16: Vec::new(),
            cofactor_geom_f16: Vec::new(),
            closure_3d_f16: Vec::new(),
            indel_ss_class_u8: Vec::new(),
            evo_gemme_epi_f16: Vec::new(),
            evo_gemme_ind_f16: Vec::new(),
            evo_boltz_loo_b4_f16: Vec::new(),
            evo_boltz_loo_b16_f16: Vec::new(),
            evo_tkf91_indel_f16: Vec::new(),
            gauss_dca_row_offsets_u32: Vec::new(),
            gauss_dca_edge_dst_u16: Vec::new(),
            gauss_dca_edge_frob_f16: Vec::new(),
            gauss_dca_j_pairs: Vec::new(),
            gnm_dynamics_f16: Vec::new(),
            phys_ddg_f16: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn format(&self) -> VepShardFormatVersion {
        self.format
    }

    #[inline]
    #[must_use]
    pub fn num_records(&self) -> usize {
        match self.format {
            VepShardFormatVersion::V1 => self.records_v1.len(),
            VepShardFormatVersion::V2 | VepShardFormatVersion::V3 => self.records_v2.len(),
            VepShardFormatVersion::V4 => self.records_v4.len(),
        }
    }

    /// Estimated serialized byte footprint of the buffered shard (including header & alignment slack).
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        let mut bytes = self.format.header_bytes()
            + self.num_records() * self.format.record_bytes()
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
            + self.format.num_sections() * PVVSHD_SECTION_ALIGN;
        if self.format.has_v2_tracks() {
            bytes += self.evo_clade_jump_u8.len()
                + self.evo_clade_depth_u8.len()
                + self.indel_hmm_trans_f16.len() * 2
                + self.indel_hmm_valid_u8.len()
                + self.indel_ins_aa_u8.len()
                + self.partner_coord_n_ca_c_o_f32.len() * 4
                + self.partner_meta_u32.len() * 4
                + self.cofactor_class_mask_u16.len() * 2
                + self.cofactor_geom_f16.len() * 2
                + self.closure_3d_f16.len() * 2
                + self.indel_ss_class_u8.len();
        }
        if self.format.has_v3_gemme_wtfree() {
            bytes += self.evo_gemme_epi_f16.len() * 2 + self.evo_gemme_ind_f16.len() * 2;
        }
        if self.format.has_v4_tracks() {
            bytes += self.evo_boltz_loo_b4_f16.len() * 2
                + self.evo_boltz_loo_b16_f16.len() * 2
                + self.evo_tkf91_indel_f16.len() * 2
                + self.gauss_dca_row_offsets_u32.len() * 4
                + self.gauss_dca_edge_dst_u16.len() * 2
                + self.gauss_dca_edge_frob_f16.len() * 2
                + self.gauss_dca_j_pairs.len() * GAUSS_DCA_PAIR_RECORD_BYTES
                + self.gnm_dynamics_f16.len() * 2
                + self.phys_ddg_f16.len() * 2;
        }
        bytes as u64
    }

    /// Validates tensor shapes/finiteness and appends one extracted protein record into the flat
    /// 1D CSR arrays, returning the populated `RawVepRecordV4` with assigned offsets.
    pub fn push(&mut self, item: &ExtractedVepItem) -> Result<RawVepRecordV4> {
        let l = usize::from(item.record.seq_len);
        validate_item_base_and_finiteness(item, l, self.format)?;

        let mut rec_v4 = RawVepRecordV4::from(item.record);
        rec_v4.base.res_offset = u64::try_from(self.aa_u8.len())?;
        self.push_3d_sections(item, l, &mut rec_v4)?;
        self.push_partner_sections(item, &mut rec_v4)?;
        self.push_msa_sections(item, l, &mut rec_v4)?;
        self.push_homolog_and_pvtopo(item, l, &mut rec_v4.base)?;

        match self.format {
            VepShardFormatVersion::V1 => self.records_v1.push(rec_v4.base),
            VepShardFormatVersion::V2 | VepShardFormatVersion::V3 => {
                self.records_v2.push(RawVepRecordV2 {
                    base: rec_v4.base,
                    partner_offset: rec_v4.partner_offset,
                    evo_tier_res_offset: rec_v4.evo_tier_res_offset,
                    partner_count: rec_v4.partner_count,
                    reserved_v2: [0u8; 46],
                });
            }
            VepShardFormatVersion::V4 => self.records_v4.push(rec_v4),
        }
        self.accession_bytes
            .extend_from_slice(item.accession.as_bytes());
        let next_acc_off = u32::try_from(self.accession_bytes.len())
            .context("Shard accession arena exceeded u32::MAX")?;
        self.accession_offsets.push(next_acc_off);
        self.aa_u8.extend_from_slice(&item.aa_u8);
        self.aux_site_flags_u16
            .extend_from_slice(&item.aux_site_flags_u16);
        self.aux_cont_f16.extend_from_slice(&item.aux_cont_f16);
        Ok(rec_v4)
    }

    fn push_3d_sections(
        &mut self,
        item: &ExtractedVepItem,
        l: usize,
        rec_v4: &mut RawVepRecordV4,
    ) -> Result<()> {
        let rec = &mut rec_v4.base;
        if item.coord_n_ca_c_o_f32.is_empty() {
            ensure!(
                item.dssp_3di_u8.is_empty()
                    && item.hse_up_down_f16.is_empty()
                    && item.cofactor_class_mask_u16.is_empty()
                    && item.cofactor_geom_f16.is_empty()
                    && item.closure_3d_f16.is_empty()
                    && item.indel_ss_class_u8.is_empty()
                    && item.gnm_dynamics_f16.is_empty()
                    && item.phys_ddg_f16.is_empty(),
                "ExtractedVepItem '{}' carries 3D geom/cofactor/closure/gnm/ddg tracks without 3D coords",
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
            if self.format.has_v2_tracks() {
                ensure!(
                    item.cofactor_class_mask_u16.len() == l
                        && item.cofactor_geom_f16.len() == l * NUM_COFACTOR_GEOM_CHANNELS
                        && item.closure_3d_f16.len() == l * NUM_CLOSURE_3D_CHANNELS
                        && item.indel_ss_class_u8.len() == l,
                    "ExtractedVepItem '{}' PVVSHD02/03/04 3D cofactor/closure lengths inconsistent with seq_len={l}",
                    item.accession
                );
            }
            if self.format.has_v4_tracks() {
                ensure!(
                    item.gnm_dynamics_f16.len() == l * NUM_GNM_DYNAMICS_CHANNELS
                        && item.phys_ddg_f16.len() == l * NUM_AA_CHANNELS,
                    "ExtractedVepItem '{}' PVVSHD04 GNM/Phys-ddG lengths inconsistent with seq_len={l}",
                    item.accession
                );
            }
            rec.coord_offset = u64::try_from(self.coord_mask_u8.len())?;
            self.coord_n_ca_c_o_f32
                .extend_from_slice(&item.coord_n_ca_c_o_f32);
            self.coord_mask_u8.extend_from_slice(&item.coord_mask_u8);
            self.coord_qual_f16.extend_from_slice(&item.coord_qual_f16);
            self.dssp_3di_u8.extend_from_slice(&item.dssp_3di_u8);
            self.hse_up_down_f16
                .extend_from_slice(&item.hse_up_down_f16);
            if self.format.has_v2_tracks() {
                self.cofactor_class_mask_u16
                    .extend_from_slice(&item.cofactor_class_mask_u16);
                self.cofactor_geom_f16
                    .extend_from_slice(&item.cofactor_geom_f16);
                self.closure_3d_f16.extend_from_slice(&item.closure_3d_f16);
                self.indel_ss_class_u8
                    .extend_from_slice(&item.indel_ss_class_u8);
            }
            if self.format.has_v4_tracks() {
                self.gnm_dynamics_f16
                    .extend_from_slice(&item.gnm_dynamics_f16);
                self.phys_ddg_f16.extend_from_slice(&item.phys_ddg_f16);
            }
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

    fn push_partner_sections(
        &mut self,
        item: &ExtractedVepItem,
        rec_v4: &mut RawVepRecordV4,
    ) -> Result<()> {
        if self.format == VepShardFormatVersion::V1 {
            rec_v4.partner_offset = NO_OFFSET;
            rec_v4.partner_count = 0;
            return Ok(());
        }
        if item.partner_meta_u32.is_empty() {
            ensure!(
                item.partner_coord_n_ca_c_o_f32.is_empty(),
                "ExtractedVepItem '{}' carries partner coords without partner_meta_u32",
                item.accession
            );
            rec_v4.partner_offset = NO_OFFSET;
            rec_v4.partner_count = 0;
            return Ok(());
        }
        let p = item.partner_meta_u32.len();
        ensure!(
            p <= MAX_PARTNER_RESIDUES
                && item.partner_coord_n_ca_c_o_f32.len() == p * BACKBONE_COORD_FLOATS,
            "ExtractedVepItem '{}' partner backbone count {p} exceeds cap {MAX_PARTNER_RESIDUES} or coord length mismatch",
            item.accession
        );
        rec_v4.partner_offset = u64::try_from(self.partner_meta_u32.len())?;
        rec_v4.partner_count = u16::try_from(p)?;
        self.partner_coord_n_ca_c_o_f32
            .extend_from_slice(&item.partner_coord_n_ca_c_o_f32);
        self.partner_meta_u32
            .extend_from_slice(&item.partner_meta_u32);
        Ok(())
    }

    fn push_msa_sections(
        &mut self,
        item: &ExtractedVepItem,
        l: usize,
        rec_v4: &mut RawVepRecordV4,
    ) -> Result<()> {
        let rec = &mut rec_v4.base;
        if item.deep_aa_target_f16.is_empty() {
            ensure!(
                item.evo_clade_jump_u8.is_empty()
                    && item.evo_clade_depth_u8.is_empty()
                    && item.indel_hmm_trans_f16.is_empty()
                    && item.indel_hmm_valid_u8.is_empty()
                    && item.indel_ins_aa_u8.is_empty()
                    && item.evo_gemme_epi_f16.is_empty()
                    && item.evo_gemme_ind_f16.is_empty()
                    && item.evo_boltz_loo_b4_f16.is_empty()
                    && item.evo_boltz_loo_b16_f16.is_empty()
                    && item.evo_tkf91_indel_f16.is_empty()
                    && item.gauss_dca_local_row_offsets.is_empty()
                    && item.gauss_dca_edge_dst_u16.is_empty()
                    && item.gauss_dca_edge_frob_f16.is_empty()
                    && item.gauss_dca_j_pairs.is_empty(),
                "ExtractedVepItem '{}' carries PVVSHD02/03/04 evo/indel/gemme/boltz/dca MSA sections without MSA",
                item.accession
            );
            rec.msa_res_offset = NO_OFFSET;
            rec.shell_block_offset = NO_OFFSET;
            rec.tier_scalar_offset = NO_OFFSET;
            rec.apc_row_offset = NO_OFFSET;
            rec_v4.evo_tier_res_offset = NO_OFFSET;
            rec_v4.gauss_dca_row_offset = NO_OFFSET;
            rec_v4.gauss_dca_j_offset = NO_OFFSET;
            rec_v4.gauss_dca_j_count = 0;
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

        if self.format.has_v2_tracks() {
            self.push_msa_v2_and_v3_sections(item, l, dt, rec_v4)?;
        } else {
            rec_v4.evo_tier_res_offset = NO_OFFSET;
        }
        if self.format.has_v4_tracks() {
            self.push_msa_v4_sections(item, l, dt, rec_v4)?;
        } else {
            rec_v4.gauss_dca_row_offset = NO_OFFSET;
            rec_v4.gauss_dca_j_offset = NO_OFFSET;
            rec_v4.gauss_dca_j_count = 0;
        }
        Ok(())
    }

    fn push_msa_v2_and_v3_sections(
        &mut self,
        item: &ExtractedVepItem,
        l: usize,
        dt: usize,
        rec_v4: &mut RawVepRecordV4,
    ) -> Result<()> {
        ensure!(
            item.evo_clade_jump_u8.len() == dt * l * NUM_AA_CHANNELS
                && item.evo_clade_depth_u8.len() == dt * l * NUM_AA_CHANNELS
                && item.indel_hmm_trans_f16.len() == l * NUM_INDEL_HMM_CHANNELS
                && item.indel_hmm_valid_u8.len() == l
                && item.indel_ins_aa_u8.len() == l * NUM_AA_CHANNELS,
            "ExtractedVepItem '{}' PVVSHD02/03/04 MSA evo/indel lengths inconsistent with seq_len={l}, dt={dt}",
            item.accession
        );
        if self.format.has_v3_gemme_wtfree() {
            ensure!(
                item.evo_gemme_epi_f16.len() == dt * l * NUM_AA_CHANNELS
                    && item.evo_gemme_ind_f16.len() == dt * l * NUM_AA_CHANNELS,
                "ExtractedVepItem '{}' PVVSHD03/04 WT-free GEMME lengths inconsistent with seq_len={l}, dt={dt}",
                item.accession
            );
        }
        rec_v4.evo_tier_res_offset = u64::try_from(self.evo_clade_jump_u8.len() / NUM_AA_CHANNELS)?;
        self.evo_clade_jump_u8
            .extend_from_slice(&item.evo_clade_jump_u8);
        self.evo_clade_depth_u8
            .extend_from_slice(&item.evo_clade_depth_u8);
        self.indel_hmm_trans_f16
            .extend_from_slice(&item.indel_hmm_trans_f16);
        self.indel_hmm_valid_u8
            .extend_from_slice(&item.indel_hmm_valid_u8);
        self.indel_ins_aa_u8
            .extend_from_slice(&item.indel_ins_aa_u8);
        if self.format.has_v3_gemme_wtfree() {
            self.evo_gemme_epi_f16
                .extend_from_slice(&item.evo_gemme_epi_f16);
            self.evo_gemme_ind_f16
                .extend_from_slice(&item.evo_gemme_ind_f16);
        }
        Ok(())
    }

    fn push_msa_v4_sections(
        &mut self,
        item: &ExtractedVepItem,
        l: usize,
        dt: usize,
        rec_v4: &mut RawVepRecordV4,
    ) -> Result<()> {
        ensure!(
            item.evo_boltz_loo_b4_f16.len() == dt * l * NUM_AA_CHANNELS
                && item.evo_boltz_loo_b16_f16.len() == dt * l * NUM_AA_CHANNELS
                && item.evo_tkf91_indel_f16.len() == dt * l * NUM_TKF91_INDEL_CHANNELS
                && item.gauss_dca_local_row_offsets.len() == dt * (l + 1)
                && item.gauss_dca_edge_dst_u16.len() == item.gauss_dca_edge_frob_f16.len(),
            "ExtractedVepItem '{}' PVVSHD04 Boltz/TKF91/GaussDCA lengths inconsistent with seq_len={l}, dt={dt}",
            item.accession
        );
        rec_v4.shell_log1p_neff_v4_f16 = item.shell_log1p_neff_v4_f16;
        self.evo_boltz_loo_b4_f16
            .extend_from_slice(&item.evo_boltz_loo_b4_f16);
        self.evo_boltz_loo_b16_f16
            .extend_from_slice(&item.evo_boltz_loo_b16_f16);
        self.evo_tkf91_indel_f16
            .extend_from_slice(&item.evo_tkf91_indel_f16);

        let global_dca_base = u32::try_from(self.gauss_dca_edge_dst_u16.len())
            .context("Shard GaussDCA edge count exceeded u32::MAX")?;
        rec_v4.gauss_dca_row_offset = u64::try_from(self.gauss_dca_row_offsets_u32.len())?;
        for &local_off in &item.gauss_dca_local_row_offsets {
            let global_off = global_dca_base
                .checked_add(local_off)
                .context("Shard GaussDCA edge offset overflowed u32::MAX")?;
            self.gauss_dca_row_offsets_u32.push(global_off);
        }
        self.gauss_dca_edge_dst_u16
            .extend_from_slice(&item.gauss_dca_edge_dst_u16);
        self.gauss_dca_edge_frob_f16
            .extend_from_slice(&item.gauss_dca_edge_frob_f16);

        if item.gauss_dca_j_pairs.is_empty() {
            rec_v4.gauss_dca_j_offset = NO_OFFSET;
            rec_v4.gauss_dca_j_count = 0;
        } else {
            rec_v4.gauss_dca_j_offset = u64::try_from(self.gauss_dca_j_pairs.len())?;
            rec_v4.gauss_dca_j_count = u32::try_from(item.gauss_dca_j_pairs.len())?;
            self.gauss_dca_j_pairs
                .extend_from_slice(&item.gauss_dca_j_pairs);
        }
        Ok(())
    }

    fn push_homolog_and_pvtopo(
        &mut self,
        item: &ExtractedVepItem,
        l: usize,
        rec: &mut RawVepRecord,
    ) -> Result<()> {
        let max_hom = if self.format.has_v4_tracks() {
            MAX_HOMOLOGS_V4
        } else {
            MAX_HOMOLOGS
        };
        ensure!(
            usize::from(rec.homolog_count) <= max_hom,
            "ExtractedVepItem '{}' homolog_count={} exceeds cap {max_hom}",
            item.accession,
            rec.homolog_count
        );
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

    fn v2_extension_payloads(&self) -> [(&[u8], u32, &'static str, &'static str); 11] {
        [
            (&self.evo_clade_jump_u8, 1, "evo_clade_jump_u8", "uint8"),
            (&self.evo_clade_depth_u8, 1, "evo_clade_depth_u8", "uint8"),
            (
                bytemuck::cast_slice(&self.indel_hmm_trans_f16),
                2,
                "indel_hmm_trans_f16",
                "float16",
            ),
            (&self.indel_hmm_valid_u8, 1, "indel_hmm_valid_u8", "uint8"),
            (&self.indel_ins_aa_u8, 1, "indel_ins_aa_u8", "uint8"),
            (
                bytemuck::cast_slice(&self.partner_coord_n_ca_c_o_f32),
                4,
                "partner_coord_n_ca_c_o_f32",
                "float32",
            ),
            (
                bytemuck::cast_slice(&self.partner_meta_u32),
                4,
                "partner_meta_u32",
                "uint32",
            ),
            (
                bytemuck::cast_slice(&self.cofactor_class_mask_u16),
                2,
                "cofactor_class_mask_u16",
                "uint16",
            ),
            (
                bytemuck::cast_slice(&self.cofactor_geom_f16),
                2,
                "cofactor_geom_f16",
                "float16",
            ),
            (
                bytemuck::cast_slice(&self.closure_3d_f16),
                2,
                "closure_3d_f16",
                "float16",
            ),
            (&self.indel_ss_class_u8, 1, "indel_ss_class_u8", "uint8"),
        ]
    }

    fn v4_extension_payloads(&self) -> [(&[u8], u32, &'static str, &'static str); 9] {
        [
            (
                bytemuck::cast_slice(&self.evo_boltz_loo_b4_f16),
                2,
                "evo_boltz_loo_b4_f16",
                "float16",
            ),
            (
                bytemuck::cast_slice(&self.evo_boltz_loo_b16_f16),
                2,
                "evo_boltz_loo_b16_f16",
                "float16",
            ),
            (
                bytemuck::cast_slice(&self.evo_tkf91_indel_f16),
                2,
                "evo_tkf91_indel_f16",
                "float16",
            ),
            (
                bytemuck::cast_slice(&self.gauss_dca_row_offsets_u32),
                4,
                "gauss_dca_row_offsets_u32",
                "uint32",
            ),
            (
                bytemuck::cast_slice(&self.gauss_dca_edge_dst_u16),
                2,
                "gauss_dca_edge_dst_u16",
                "uint16",
            ),
            (
                bytemuck::cast_slice(&self.gauss_dca_edge_frob_f16),
                2,
                "gauss_dca_edge_frob_f16",
                "float16",
            ),
            (
                bytemuck::cast_slice(&self.gauss_dca_j_pairs),
                u32::try_from(GAUSS_DCA_PAIR_RECORD_BYTES).unwrap_or(408),
                "gauss_dca_j_pairs",
                "GaussDcaPairRecord[408B]",
            ),
            (
                bytemuck::cast_slice(&self.gnm_dynamics_f16),
                2,
                "gnm_dynamics_f16",
                "float16",
            ),
            (
                bytemuck::cast_slice(&self.phys_ddg_f16),
                2,
                "phys_ddg_f16",
                "float16",
            ),
        ]
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Declarative 22-entry PVVSHD01 base section table"
    )]
    fn section_payloads(&self) -> Vec<(&[u8], u32, &'static str, &'static str)> {
        let records_entry = match self.format {
            VepShardFormatVersion::V1 => (
                bytemuck::cast_slice(&self.records_v1),
                u32::try_from(PVVSHD_RECORD_BYTES).unwrap_or(192),
                "records",
                "RawVepRecord[192B]",
            ),
            VepShardFormatVersion::V2 | VepShardFormatVersion::V3 => (
                bytemuck::cast_slice(&self.records_v2),
                u32::try_from(PVVSHD02_RECORD_BYTES).unwrap_or(256),
                "records",
                "RawVepRecordV2[256B]",
            ),
            VepShardFormatVersion::V4 => (
                bytemuck::cast_slice(&self.records_v4),
                u32::try_from(PVVSHD_V4_RECORD_BYTES).unwrap_or(320),
                "records",
                "RawVepRecordV4[320B]",
            ),
        };
        let mut out = Vec::with_capacity(self.format.num_sections());
        out.extend_from_slice(&[
            records_entry,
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
        ]);
        if self.format.has_v2_tracks() {
            out.extend_from_slice(&self.v2_extension_payloads());
        }
        if self.format.has_v3_gemme_wtfree() {
            out.extend_from_slice(&[
                (
                    bytemuck::cast_slice(&self.evo_gemme_epi_f16),
                    2,
                    "evo_gemme_epi_f16",
                    "float16",
                ),
                (
                    bytemuck::cast_slice(&self.evo_gemme_ind_f16),
                    2,
                    "evo_gemme_ind_f16",
                    "float16",
                ),
            ]);
        }
        if self.format.has_v4_tracks() {
            out.extend_from_slice(&self.v4_extension_payloads());
        }
        out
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
        let (header_bytes, header_crc32c, payload_sha_hex, section_manifests) =
            self.build_shard_header_bytes(&payloads)?;
        let (written, full_sha_hex) = stream_aligned_shard(tmp_path, &header_bytes, &payloads)?;

        Ok(ShardManifestEntry {
            filename: final_filename,
            shard_index: self.shard_index,
            num_records: u32::try_from(self.num_records())?,
            total_residues: self.aa_u8.len() as u64,
            total_3d_residues: self.coord_mask_u8.len() as u64,
            total_msa_residues: (self.deep_aa_target_f16.len() / NUM_AA_CHANNELS) as u64,
            total_apc_edges: self.apc_edge_dst_u16.len() as u64,
            total_partner_residues: self.partner_meta_u32.len() as u64,
            total_evo_tier_residues: (self.evo_clade_jump_u8.len() / NUM_AA_CHANNELS) as u64,
            byte_len: written as u64,
            sha256_hex: full_sha_hex,
            payload_sha256_hex: payload_sha_hex,
            header_crc32c,
            sections: section_manifests,
        })
    }

    fn serialize_v4_header_bytes(
        &self,
        descs: &[RawVepSectionDesc],
        payload_sha256: [u8; 32],
        num_records: u32,
    ) -> (Vec<u8>, u32) {
        let mut sections = [RawVepSectionDesc::default(); PVVSHD_V4_NUM_SECTIONS];
        sections.copy_from_slice(descs);
        let mut header = RawVepShardHeaderV4 {
            magic: PVVSHD_V4_MAGIC,
            version: PVVSHD_V4_VERSION,
            shard_index: self.shard_index,
            num_records,
            num_sections: u32::try_from(PVVSHD_V4_NUM_SECTIONS).unwrap_or(44),
            flags: 0,
            record_bytes: u32::try_from(PVVSHD_V4_RECORD_BYTES).unwrap_or(320),
            total_residues: self.aa_u8.len() as u64,
            total_3d_residues: self.coord_mask_u8.len() as u64,
            total_msa_residues: (self.deep_aa_target_f16.len() / NUM_AA_CHANNELS) as u64,
            total_apc_edges: self.apc_edge_dst_u16.len() as u64,
            payload_sha256,
            reserved_prefix: [0u8; 28],
            header_crc32c: 0,
            sections,
            reserved_tail: [0u8; 864],
        };
        header.header_crc32c = header.compute_header_crc32c();
        (bytemuck::bytes_of(&header).to_vec(), header.header_crc32c)
    }

    fn serialize_header_bytes(
        &self,
        descs: &[RawVepSectionDesc],
        payload_sha256: [u8; 32],
    ) -> Result<(Vec<u8>, u32)> {
        let num_records = u32::try_from(self.num_records())?;
        if self.format == VepShardFormatVersion::V4 {
            return Ok(self.serialize_v4_header_bytes(descs, payload_sha256, num_records));
        }
        let total_residues = self.aa_u8.len() as u64;
        let total_3d_residues = self.coord_mask_u8.len() as u64;
        let total_msa_residues = (self.deep_aa_target_f16.len() / NUM_AA_CHANNELS) as u64;
        let total_apc_edges = self.apc_edge_dst_u16.len() as u64;
        let mut header_bytes = vec![0u8; PVVSHD_HEADER_BYTES];

        let header_crc32c = match self.format {
            VepShardFormatVersion::V1 => {
                let mut sections = [RawVepSectionDesc::default(); PVVSHD_NUM_SECTIONS];
                sections.copy_from_slice(descs);
                let mut header = RawVepShardHeader {
                    magic: PVVSHD_MAGIC,
                    version: PVVSHD_VERSION,
                    shard_index: self.shard_index,
                    num_records,
                    num_sections: u32::try_from(PVVSHD_NUM_SECTIONS).unwrap_or(22),
                    flags: 0,
                    record_bytes: u32::try_from(PVVSHD_RECORD_BYTES).unwrap_or(192),
                    total_residues,
                    total_3d_residues,
                    total_msa_residues,
                    total_apc_edges,
                    payload_sha256,
                    reserved_prefix: [0u8; 28],
                    header_crc32c: 0,
                    sections,
                    reserved_tail: [0u8; 368],
                };
                header.header_crc32c = header.compute_header_crc32c();
                header_bytes.copy_from_slice(bytemuck::bytes_of(&header));
                header.header_crc32c
            }
            VepShardFormatVersion::V2 => {
                let mut sections = [RawVepSectionDesc::default(); PVVSHD02_NUM_SECTIONS];
                sections.copy_from_slice(descs);
                let mut header = RawVepShardHeaderV2 {
                    magic: PVVSHD02_MAGIC,
                    version: PVVSHD02_VERSION,
                    shard_index: self.shard_index,
                    num_records,
                    num_sections: u32::try_from(PVVSHD02_NUM_SECTIONS).unwrap_or(33),
                    flags: 0,
                    record_bytes: u32::try_from(PVVSHD02_RECORD_BYTES).unwrap_or(256),
                    total_residues,
                    total_3d_residues,
                    total_msa_residues,
                    total_apc_edges,
                    payload_sha256,
                    reserved_prefix: [0u8; 28],
                    header_crc32c: 0,
                    sections,
                    reserved_tail: [0u8; 104],
                };
                header.header_crc32c = header.compute_header_crc32c();
                header_bytes.copy_from_slice(bytemuck::bytes_of(&header));
                header.header_crc32c
            }
            VepShardFormatVersion::V3 => {
                let mut sections = [RawVepSectionDesc::default(); PVVSHD03_NUM_SECTIONS];
                sections.copy_from_slice(descs);
                let mut header = RawVepShardHeaderV3 {
                    magic: PVVSHD03_MAGIC,
                    version: PVVSHD03_VERSION,
                    shard_index: self.shard_index,
                    num_records,
                    num_sections: u32::try_from(PVVSHD03_NUM_SECTIONS).unwrap_or(35),
                    flags: 0,
                    record_bytes: u32::try_from(PVVSHD03_RECORD_BYTES).unwrap_or(256),
                    total_residues,
                    total_3d_residues,
                    total_msa_residues,
                    total_apc_edges,
                    payload_sha256,
                    reserved_prefix: [0u8; 28],
                    header_crc32c: 0,
                    sections,
                    reserved_tail: [0u8; 56],
                };
                header.header_crc32c = header.compute_header_crc32c();
                header_bytes.copy_from_slice(bytemuck::bytes_of(&header));
                header.header_crc32c
            }
            VepShardFormatVersion::V4 => unreachable!("V4 handled by serialize_v4_header_bytes"),
        };
        Ok((header_bytes, header_crc32c))
    }

    fn build_shard_header_bytes(
        &self,
        payloads: &[(&[u8], u32, &'static str, &'static str)],
    ) -> Result<(Vec<u8>, u32, String, Vec<ShardSectionManifest>)> {
        let expected_sections = self.format.num_sections();
        ensure!(
            payloads.len() == expected_sections,
            "Section payload count {} != expected {expected_sections}",
            payloads.len()
        );
        let zero_pad = [0u8; PVVSHD_SECTION_ALIGN];
        let mut payload_hasher = Sha256Hasher::new();
        let mut descs = Vec::with_capacity(expected_sections);
        let mut section_manifests = Vec::with_capacity(expected_sections);
        let mut cursor = self.format.header_bytes();

        for &(bytes, elem_size, name, dtype) in payloads {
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

            descs.push(RawVepSectionDesc {
                offset: aligned_offset as u64,
                byte_len: bytes.len() as u64,
                crc32c: crc,
                elem_size,
            });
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
        let (header_bytes, header_crc32c) =
            self.serialize_header_bytes(&descs, payload_sha_digest.to_bytes())?;
        Ok((
            header_bytes,
            header_crc32c,
            payload_sha_digest.to_hex(),
            section_manifests,
        ))
    }
}

fn validate_item_base_and_finiteness(
    item: &ExtractedVepItem,
    l: usize,
    format: VepShardFormatVersion,
) -> Result<()> {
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
    if format.has_v2_tracks() {
        ensure!(
            item.partner_coord_n_ca_c_o_f32
                .iter()
                .all(|v| v.is_finite())
                && item
                    .indel_hmm_trans_f16
                    .iter()
                    .all(|&b| f16_bits_is_finite(b))
                && item
                    .cofactor_geom_f16
                    .iter()
                    .all(|&b| f16_bits_is_finite(b))
                && item.closure_3d_f16.iter().all(|&b| f16_bits_is_finite(b)),
            "ExtractedVepItem '{}' contains non-finite PVVSHD02/03 partner/indel/cofactor/closure values",
            item.accession
        );
        ensure!(
            item.indel_hmm_valid_u8.iter().all(|&v| (v & !0x0F) == 0)
                && item
                    .cofactor_class_mask_u16
                    .iter()
                    .all(|&m| (m & !CofactorPocketBits::KNOWN_MASK) == 0)
                && item.indel_ss_class_u8.iter().all(|&v| (v & 0x7F) <= 6)
                && item.partner_meta_u32.iter().all(|&m| (m & 0xFFFF) >= 1),
            "ExtractedVepItem '{}' violates PVVSHD02/03 bitmask/enum/partner chain_id bounds",
            item.accession
        );
    }
    if format.has_v3_gemme_wtfree() {
        ensure!(
            item.evo_gemme_epi_f16
                .iter()
                .all(|&b| f16_bits_is_finite(b))
                && item
                    .evo_gemme_ind_f16
                    .iter()
                    .all(|&b| f16_bits_is_finite(b)),
            "ExtractedVepItem '{}' contains non-finite PVVSHD03/04 WT-free GEMME f16 values",
            item.accession
        );
    }
    if format.has_v4_tracks() {
        validate_item_v4_finiteness(item, l)?;
    }
    Ok(())
}

fn validate_item_v4_finiteness(item: &ExtractedVepItem, l: usize) -> Result<()> {
    ensure!(
        item.shell_log1p_neff_v4_f16
            .iter()
            .all(|&b| f16_bits_is_finite(b))
            && item
                .evo_boltz_loo_b4_f16
                .iter()
                .all(|&b| f16_bits_is_finite(b))
            && item
                .evo_boltz_loo_b16_f16
                .iter()
                .all(|&b| f16_bits_is_finite(b))
            && item
                .evo_tkf91_indel_f16
                .iter()
                .all(|&b| f16_bits_is_finite(b))
            && item
                .gauss_dca_edge_frob_f16
                .iter()
                .all(|&b| f16_bits_is_finite(b))
            && item.gnm_dynamics_f16.iter().all(|&b| f16_bits_is_finite(b))
            && item.phys_ddg_f16.iter().all(|&b| f16_bits_is_finite(b)),
        "ExtractedVepItem '{}' contains non-finite PVVSHD04 f16 values",
        item.accession
    );
    ensure!(
        item.gauss_dca_j_pairs.iter().all(|p| {
            p.pad == 0
                && p.src < p.dst
                && usize::from(p.dst) < l
                && usize::from(p.dst - p.src) >= GAUSS_DCA_MIN_SEQ_SEP
                && f16_bits_is_finite(p.scale_f16)
        }),
        "ExtractedVepItem '{}' contains invalid GaussDcaPairRecord",
        item.accession
    );
    Ok(())
}

fn stream_aligned_shard(
    tmp_path: &Path,
    hdr_bytes: &[u8],
    payloads: &[(&[u8], u32, &'static str, &'static str)],
) -> Result<(usize, String)> {
    let zero_pad = [0u8; PVVSHD_SECTION_ALIGN];
    let file = File::create(tmp_path)
        .with_context(|| format!("Failed to create staged shard {}", tmp_path.display()))?;
    let mut writer = BufWriter::with_capacity(WRITE_BUF_BYTES, file);
    let mut full_hasher = Sha256Hasher::new();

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
    // Fail closed: if `manifest.json` exists on disk and cannot be read or deserialized,
    // return an error WITHOUT unlinking any existing `shard_*.pvvshd` files.
    let active_shards: HashSet<String> = match fs::read(&manifest_path) {
        Ok(bytes) => {
            let manifest: VepTrainManifest = serde_json::from_slice(&bytes).with_context(|| {
                format!(
                    "Refusing orphan sweep: existing manifest {} failed to deserialize",
                    manifest_path.display()
                )
            })?;
            manifest.shards.into_iter().map(|s| s.filename).collect()
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => HashSet::new(),
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "Refusing orphan sweep: failed to read existing manifest {}",
                    manifest_path.display()
                )
            });
        }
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

/// Independently reads back every staged `.pvvshd` shard (`PVVSHD01` or `PVVSHD02`) strictly
/// ONE AT A TIME (never holding multiple shards in memory), verifying magic, version, 64B
/// alignment, `header_crc32c`, all section `crc32c`s (`22` for v1, `33` for v2), `payload_sha256`,
/// full-file `sha256`, finite values, probability simplex normalization, CSR edge bounds,
/// `PVVSHD02` sentinel/bitmask/partner/closure invariants, and `0` cross-fold transitive leakage
/// (`INV-VEP-ATOMIC-IO-1`, `INV-VEP-TRANSITIVE-CV-1`).
pub fn verify_staged_shards_sequential(
    staged: &[(&Path, &ShardManifestEntry)],
    hub_cap: &HubCapSummary,
) -> Result<CrossFoldLeakageReport> {
    let mut leakage_verifier = CrossFoldLeakageVerifier::new(hub_cap);
    for &(path, expected) in staged {
        verify_one_staged_shard(path, expected, &mut leakage_verifier)?;
    }

    let report = leakage_verifier.finish();
    // BalancedKFold extraction (`assign_unseen_fold_cv`) intentionally splits `>2%` hub-capped
    // superfamilies across folds while recording their exact split counts in
    // `hub_excluded_cross_fold_*`; zero-hub runs automatically satisfy strict `is_zero_leakage()`.
    ensure!(
        report.is_zero_non_hub_leakage(),
        "Post-build non-hub cross-fold leakage detected across staged PVVSHD shards: {report:?}"
    );
    Ok(report)
}

fn verify_one_staged_shard(
    path: &Path,
    expected: &ShardManifestEntry,
    leakage_verifier: &mut CrossFoldLeakageVerifier,
) -> Result<()> {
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
        buf.len() >= 8,
        "Staged shard {} truncated (< 8 bytes)",
        path.display()
    );
    let Some(format) = VepShardFormatVersion::from_magic(&buf[..8]) else {
        bail!(
            "Staged shard {} unrecognized header magic {:?}",
            path.display(),
            &buf[..8]
        );
    };
    let hdr_bytes = format.header_bytes();
    ensure!(
        buf.len() >= hdr_bytes && buf.len().is_multiple_of(PVVSHD_SECTION_ALIGN),
        "Staged shard {} size {} violates header/64B alignment",
        path.display(),
        buf.len()
    );

    let full_sha_hex = Sha256Hasher::digest(&buf).to_hex();
    ensure!(
        full_sha_hex == expected.sha256_hex,
        "Staged shard {} full-file SHA-256 mismatch",
        path.display()
    );

    let actual_payload_sha = Sha256Hasher::digest(&buf[hdr_bytes..]).to_bytes();

    verify_staged_shard_header_and_sections(
        path,
        format,
        &buf,
        actual_payload_sha,
        leakage_verifier,
    )
}

fn verify_staged_shard_header_and_sections(
    path: &Path,
    format: VepShardFormatVersion,
    buf: &[u8],
    actual_payload_sha: [u8; 32],
    leakage_verifier: &mut CrossFoldLeakageVerifier,
) -> Result<()> {
    match format {
        VepShardFormatVersion::V1 => {
            let header: RawVepShardHeader =
                bytemuck::pod_read_unaligned(&buf[..PVVSHD_HEADER_BYTES]);
            ensure!(
                header.magic == PVVSHD_MAGIC
                    && header.version == PVVSHD_VERSION
                    && header.num_sections == u32::try_from(PVVSHD_NUM_SECTIONS).unwrap_or(22)
                    && header.record_bytes == u32::try_from(PVVSHD_RECORD_BYTES).unwrap_or(192),
                "Staged shard {} invalid PVVSHD01 header metadata",
                path.display()
            );
            ensure!(
                header.header_crc32c == header.compute_header_crc32c()
                    && actual_payload_sha == header.payload_sha256,
                "Staged shard {} header_crc32c or payload_sha256 mismatch",
                path.display()
            );
            let sec_slices =
                validate_section_descs(path, buf, PVVSHD_HEADER_BYTES, &header.sections)?;
            verify_v1_shard_records_and_semantics(
                path,
                header.num_records as usize,
                &sec_slices,
                leakage_verifier,
            )
        }
        VepShardFormatVersion::V2 => {
            let header: RawVepShardHeaderV2 =
                bytemuck::pod_read_unaligned(&buf[..PVVSHD_HEADER_BYTES]);
            ensure!(
                header.magic == PVVSHD02_MAGIC
                    && header.version == PVVSHD02_VERSION
                    && header.num_sections == u32::try_from(PVVSHD02_NUM_SECTIONS).unwrap_or(33)
                    && header.record_bytes == u32::try_from(PVVSHD02_RECORD_BYTES).unwrap_or(256),
                "Staged shard {} invalid PVVSHD02 header metadata",
                path.display()
            );
            ensure!(
                header.header_crc32c == header.compute_header_crc32c()
                    && actual_payload_sha == header.payload_sha256,
                "Staged shard {} header_crc32c or payload_sha256 mismatch",
                path.display()
            );
            let sec_slices =
                validate_section_descs(path, buf, PVVSHD_HEADER_BYTES, &header.sections)?;
            verify_v2_or_v3_shard_records_and_semantics(
                path,
                VepShardFormatVersion::V2,
                header.num_records as usize,
                &sec_slices,
                leakage_verifier,
            )
        }
        VepShardFormatVersion::V3 => {
            let header: RawVepShardHeaderV3 =
                bytemuck::pod_read_unaligned(&buf[..PVVSHD_HEADER_BYTES]);
            ensure!(
                header.magic == PVVSHD03_MAGIC
                    && header.version == PVVSHD03_VERSION
                    && header.num_sections == u32::try_from(PVVSHD03_NUM_SECTIONS).unwrap_or(35)
                    && header.record_bytes == u32::try_from(PVVSHD03_RECORD_BYTES).unwrap_or(256)
                    && header.reserved_tail.iter().all(|&b| b == 0),
                "Staged shard {} invalid PVVSHD03 header metadata",
                path.display()
            );
            ensure!(
                header.header_crc32c == header.compute_header_crc32c()
                    && actual_payload_sha == header.payload_sha256,
                "Staged shard {} header_crc32c or payload_sha256 mismatch",
                path.display()
            );
            let sec_slices =
                validate_section_descs(path, buf, PVVSHD_HEADER_BYTES, &header.sections)?;
            verify_v2_or_v3_shard_records_and_semantics(
                path,
                VepShardFormatVersion::V3,
                header.num_records as usize,
                &sec_slices,
                leakage_verifier,
            )
        }
        VepShardFormatVersion::V4 => {
            verify_v4_staged_header_and_sections(path, buf, actual_payload_sha, leakage_verifier)
        }
    }
}

fn verify_v4_staged_header_and_sections(
    path: &Path,
    buf: &[u8],
    actual_payload_sha: [u8; 32],
    leakage_verifier: &mut CrossFoldLeakageVerifier,
) -> Result<()> {
    let header: RawVepShardHeaderV4 = bytemuck::pod_read_unaligned(&buf[..PVVSHD_V4_HEADER_BYTES]);
    ensure!(
        header.magic == PVVSHD_V4_MAGIC
            && header.version == PVVSHD_V4_VERSION
            && header.num_sections == u32::try_from(PVVSHD_V4_NUM_SECTIONS).unwrap_or(44)
            && header.record_bytes == u32::try_from(PVVSHD_V4_RECORD_BYTES).unwrap_or(320)
            && header.reserved_tail.iter().all(|&b| b == 0),
        "Staged shard {} invalid PVVSHD04 header metadata",
        path.display()
    );
    ensure!(
        header.header_crc32c == header.compute_header_crc32c()
            && actual_payload_sha == header.payload_sha256,
        "Staged shard {} header_crc32c or payload_sha256 mismatch",
        path.display()
    );
    let sec_slices = validate_section_descs(path, buf, PVVSHD_V4_HEADER_BYTES, &header.sections)?;
    verify_v4_shard_records_and_semantics(
        path,
        header.num_records as usize,
        &sec_slices,
        leakage_verifier,
    )
}

fn validate_section_descs<'a>(
    path: &Path,
    buf: &'a [u8],
    hdr_bytes: usize,
    descs: &[RawVepSectionDesc],
) -> Result<Vec<&'a [u8]>> {
    let mut slices = Vec::with_capacity(descs.len());
    for (idx, desc) in descs.iter().enumerate() {
        let off = usize::try_from(desc.offset)?;
        let len = usize::try_from(desc.byte_len)?;
        ensure!(
            off >= hdr_bytes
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
        slices.push(slice);
    }
    Ok(slices)
}

fn verify_common_v1_section_globals(path: &Path, sec: &[&[u8]]) -> Result<()> {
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
    Ok(())
}

fn verify_v1_shard_records_and_semantics(
    path: &Path,
    n_rec: usize,
    sec: &[&[u8]],
    leakage: &mut CrossFoldLeakageVerifier,
) -> Result<()> {
    ensure!(
        sec[0].len() == n_rec * PVVSHD_RECORD_BYTES,
        "Staged shard {} records section length mismatch",
        path.display()
    );
    verify_common_v1_section_globals(path, sec)?;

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

fn verify_v2_section_globals(path: &Path, sec: &[&[u8]]) -> Result<()> {
    let indel_trans: &[u16] = bytemuck::cast_slice(sec[24]);
    let indel_valid: &[u8] = sec[25];
    let partner_coords: &[f32] = bytemuck::cast_slice(sec[27]);
    let partner_meta: &[u32] = bytemuck::cast_slice(sec[28]);
    let cofactor_mask: &[u16] = bytemuck::cast_slice(sec[29]);
    let cofactor_geom: &[u16] = bytemuck::cast_slice(sec[30]);
    let closure_3d: &[u16] = bytemuck::cast_slice(sec[31]);
    let indel_ss: &[u8] = sec[32];

    ensure!(
        indel_trans
            .iter()
            .all(|&b| { f16_bits_is_finite(b) && (0.0..=1.0).contains(&f16_bits_to_f32(b)) }),
        "Staged shard {} contains non-finite or out-of-range indel_hmm_trans_f16",
        path.display()
    );
    ensure!(
        indel_valid.iter().all(|&v| (v & !0x0F) == 0),
        "Staged shard {} contains invalid indel_hmm_valid_u8 bits",
        path.display()
    );
    ensure!(
        partner_coords.iter().all(|v| v.is_finite()),
        "Staged shard {} contains non-finite partner_coord_n_ca_c_o_f32",
        path.display()
    );
    ensure!(
        partner_meta.iter().all(|&m| (m & 0xFFFF) >= 1),
        "Staged shard {} contains partner_meta_u32 with chain_id == 0",
        path.display()
    );
    ensure!(
        cofactor_mask
            .iter()
            .all(|&m| (m & !CofactorPocketBits::KNOWN_MASK) == 0),
        "Staged shard {} contains unknown cofactor_class_mask_u16 bits",
        path.display()
    );
    ensure!(
        cofactor_geom
            .iter()
            .all(|&b| { f16_bits_is_finite(b) && (0.0..=1.0).contains(&f16_bits_to_f32(b)) }),
        "Staged shard {} contains non-finite or out-of-range cofactor_geom_f16",
        path.display()
    );
    ensure!(
        closure_3d.len().is_multiple_of(NUM_CLOSURE_3D_CHANNELS),
        "Staged shard {} closure_3d_f16 length not a multiple of {NUM_CLOSURE_3D_CHANNELS}",
        path.display()
    );
    for chunk in closure_3d.as_chunks::<NUM_CLOSURE_3D_CHANNELS>().0 {
        for (ch, &bits) in chunk.iter().enumerate() {
            ensure!(
                f16_bits_is_finite(bits),
                "Staged shard {} contains non-finite closure_3d_f16",
                path.display()
            );
            let v = f16_bits_to_f32(bits);
            let hi = if ch < 2 { 1.5 } else { 1.0 };
            ensure!(
                (0.0..=hi).contains(&v),
                "Staged shard {} closure_3d_f16 ch={ch} value {v} out of [0, {hi}]",
                path.display()
            );
        }
    }
    ensure!(
        indel_ss.iter().all(|&v| (v & 0x7F) <= 6),
        "Staged shard {} contains out-of-range indel_ss_class_u8 code",
        path.display()
    );
    Ok(())
}

fn verify_v3_gemme_section_rows(
    path: &Path,
    name: &str,
    raw: &[u8],
    expected_elems: usize,
) -> Result<()> {
    let vals: &[u16] = bytemuck::cast_slice(raw);
    ensure!(
        vals.len() == expected_elems && vals.len().is_multiple_of(NUM_AA_CHANNELS),
        "Staged shard {} {name} length {} != expected {expected_elems} (matching evo_clade_jump_u8)",
        path.display(),
        vals.len()
    );
    for (row_idx, row) in vals.as_chunks::<NUM_AA_CHANNELS>().0.iter().enumerate() {
        let mut sum = 0.0f32;
        let mut max_abs = 0.0f32;
        for &bits in row {
            ensure!(
                f16_bits_is_finite(bits),
                "Staged shard {} {name} row {row_idx} contains non-finite f16",
                path.display()
            );
            let v = f16_bits_to_f32(bits);
            sum += v;
            max_abs = max_abs.max(v.abs());
        }
        if max_abs > 0.0 {
            let mean = sum / (NUM_AA_CHANNELS as f32);
            let tol = (max_abs * 2e-3).max(1e-2);
            ensure!(
                mean.abs() <= tol,
                "Staged shard {} {name} row {row_idx} violates zero-mean gauge (mean={mean}, max_abs={max_abs}, tol={tol})",
                path.display()
            );
        }
    }
    Ok(())
}

fn verify_v3_section_globals(path: &Path, sec: &[&[u8]]) -> Result<()> {
    let expected_elems = sec[22].len();
    verify_v3_gemme_section_rows(path, "evo_gemme_epi_f16", sec[33], expected_elems)?;
    verify_v3_gemme_section_rows(path, "evo_gemme_ind_f16", sec[34], expected_elems)
}

fn verify_v4_section_globals(path: &Path, sec: &[&[u8]]) -> Result<()> {
    let evo_tier_aa_elems = sec[22].len();
    verify_v3_gemme_section_rows(path, "evo_boltz_loo_b4_f16", sec[35], evo_tier_aa_elems)?;
    verify_v3_gemme_section_rows(path, "evo_boltz_loo_b16_f16", sec[36], evo_tier_aa_elems)?;

    let tkf91: &[u16] = bytemuck::cast_slice(sec[37]);
    let expected_tkf91 = (evo_tier_aa_elems / NUM_AA_CHANNELS) * NUM_TKF91_INDEL_CHANNELS;
    ensure!(
        tkf91.len() == expected_tkf91 && tkf91.iter().all(|&b| f16_bits_is_finite(b)),
        "Staged shard {} evo_tkf91_indel_f16 length or finiteness invalid",
        path.display()
    );

    let dca_dst: &[u16] = bytemuck::cast_slice(sec[39]);
    let dca_frob: &[u16] = bytemuck::cast_slice(sec[40]);
    ensure!(
        dca_dst.len() == dca_frob.len()
            && dca_frob
                .iter()
                .all(|&b| f16_bits_is_finite(b) && f16_bits_to_f32(b) >= 0.0),
        "Staged shard {} gauss_dca_edge_* length or finiteness invalid",
        path.display()
    );

    ensure!(
        sec[41].len().is_multiple_of(GAUSS_DCA_PAIR_RECORD_BYTES),
        "Staged shard {} gauss_dca_j_pairs byte_len not a multiple of {GAUSS_DCA_PAIR_RECORD_BYTES}",
        path.display()
    );
    let n_pairs = sec[41].len() / GAUSS_DCA_PAIR_RECORD_BYTES;
    for p_idx in 0..n_pairs {
        let pair: GaussDcaPairRecord = bytemuck::pod_read_unaligned(
            &sec[41]
                [p_idx * GAUSS_DCA_PAIR_RECORD_BYTES..(p_idx + 1) * GAUSS_DCA_PAIR_RECORD_BYTES],
        );
        ensure!(
            pair.pad == 0
                && pair.src < pair.dst
                && usize::from(pair.dst - pair.src) >= GAUSS_DCA_MIN_SEQ_SEP
                && f16_bits_is_finite(pair.scale_f16),
            "Staged shard {} gauss_dca_j_pairs[{p_idx}] violates canonical pair invariants",
            path.display()
        );
    }

    let coord_res = sec[7].len();
    let gnm: &[u16] = bytemuck::cast_slice(sec[42]);
    let phys_ddg: &[u16] = bytemuck::cast_slice(sec[43]);
    ensure!(
        gnm.len() == coord_res * NUM_GNM_DYNAMICS_CHANNELS
            && gnm.iter().all(|&b| f16_bits_is_finite(b))
            && phys_ddg.len() == coord_res * NUM_AA_CHANNELS
            && phys_ddg.iter().all(|&b| f16_bits_is_finite(b)),
        "Staged shard {} gnm_dynamics_f16 or phys_ddg_f16 length/finiteness invalid",
        path.display()
    );
    Ok(())
}

fn verify_v4_shard_records_and_semantics(
    path: &Path,
    n_rec: usize,
    sec: &[&[u8]],
    leakage: &mut CrossFoldLeakageVerifier,
) -> Result<()> {
    ensure!(
        sec.len() == PVVSHD_V4_NUM_SECTIONS && sec[0].len() == n_rec * PVVSHD_V4_RECORD_BYTES,
        "Staged shard {} PVVSHD04 section count or records length mismatch",
        path.display()
    );
    verify_common_v1_section_globals(path, sec)?;
    verify_v2_section_globals(path, sec)?;
    verify_v3_section_globals(path, sec)?;
    verify_v4_section_globals(path, sec)?;

    for r_idx in 0..n_rec {
        let rec: RawVepRecordV4 = bytemuck::pod_read_unaligned(
            &sec[0][r_idx * PVVSHD_V4_RECORD_BYTES..(r_idx + 1) * PVVSHD_V4_RECORD_BYTES],
        );
        ensure!(
            rec.reserved_v4.iter().all(|&b| b == 0)
                && (rec.base.shell_present_mask & (1u16 << 15)) == 0
                && usize::from(rec.base.homolog_count) <= MAX_HOMOLOGS_V4
                && rec
                    .shell_log1p_neff_v4_f16
                    .iter()
                    .all(|&b| f16_bits_is_finite(b)),
            "Staged shard {} PVVSHD04 record {r_idx} header/reserved/homolog/shell_neff invalid",
            path.display()
        );
        ensure!(
            rec.base.fold_id < 5
                && VepCorpusStratum::from_u8(rec.base.stratum).is_some()
                && StructureModality::from_u8(rec.base.modality).is_some(),
            "Staged shard {} record {r_idx} invalid fold_id/stratum/modality",
            path.display()
        );
        leakage.observe_record(&rec.base);
        verify_one_record_tensors(path, r_idx, &rec.base, sec)?;
        let rec_v2 = RawVepRecordV2 {
            base: rec.base,
            partner_offset: rec.partner_offset,
            evo_tier_res_offset: rec.evo_tier_res_offset,
            partner_count: rec.partner_count,
            reserved_v2: [0u8; 46],
        };
        verify_one_record_v2_tensors(path, VepShardFormatVersion::V4, r_idx, &rec_v2, sec)?;
        verify_one_record_v4_tensors(path, r_idx, &rec, sec)?;
    }
    Ok(())
}

fn verify_one_record_v4_tensors(
    path: &Path,
    r_idx: usize,
    rec: &RawVepRecordV4,
    sec: &[&[u8]],
) -> Result<()> {
    let l = usize::from(rec.base.seq_len);
    if rec.base.msa_res_offset == NO_OFFSET {
        ensure!(
            rec.gauss_dca_row_offset == NO_OFFSET
                && rec.gauss_dca_j_offset == NO_OFFSET
                && rec.gauss_dca_j_count == 0,
            "Staged shard {} record {r_idx} GaussDCA offsets set without MSA",
            path.display()
        );
        return Ok(());
    }
    let dt = usize::from(rec.base.num_distinct_tiers);
    let dca_rows: &[u32] = bytemuck::cast_slice(sec[38]);
    let dca_dst: &[u16] = bytemuck::cast_slice(sec[39]);
    let r_base = usize::try_from(rec.gauss_dca_row_offset)?;
    let r_end = dt
        .checked_mul(l + 1)
        .and_then(|v| r_base.checked_add(v))
        .context("gauss_dca_row_offset overflow")?;
    ensure!(
        r_end <= dca_rows.len(),
        "Staged shard {} record {r_idx} gauss_dca_row_offset out of bounds",
        path.display()
    );
    for t in 0..dt {
        let t_off = r_base + t * (l + 1);
        for c in 0..l {
            let s = dca_rows[t_off + c] as usize;
            let e = dca_rows[t_off + c + 1] as usize;
            ensure!(
                s <= e && e <= dca_dst.len(),
                "Staged shard {} record {r_idx} GaussDCA CSR offsets invalid ({s}..{e})",
                path.display()
            );
            for &nbr in &dca_dst[s..e] {
                let n = usize::from(nbr);
                ensure!(
                    n < l && n.abs_diff(c) >= GAUSS_DCA_MIN_SEQ_SEP,
                    "Staged shard {} record {r_idx} GaussDCA invalid partner {nbr} for col {c}",
                    path.display()
                );
            }
        }
    }
    let j_cnt = rec.gauss_dca_j_count as usize;
    if j_cnt == 0 {
        ensure!(
            rec.gauss_dca_j_offset == NO_OFFSET,
            "Staged shard {} record {r_idx} gauss_dca_j_count==0 must have NO_OFFSET",
            path.display()
        );
    } else {
        let j_off = usize::try_from(rec.gauss_dca_j_offset)?;
        let n_pairs = sec[41].len() / GAUSS_DCA_PAIR_RECORD_BYTES;
        ensure!(
            j_off.checked_add(j_cnt).is_some_and(|e| e <= n_pairs),
            "Staged shard {} record {r_idx} gauss_dca_j_offset out of bounds",
            path.display()
        );
        for k in j_off..j_off + j_cnt {
            let pair: GaussDcaPairRecord = bytemuck::pod_read_unaligned(
                &sec[41][k * GAUSS_DCA_PAIR_RECORD_BYTES..(k + 1) * GAUSS_DCA_PAIR_RECORD_BYTES],
            );
            ensure!(
                usize::from(pair.dst) < l,
                "Staged shard {} record {r_idx} GaussDcaPairRecord dst={} >= seq_len={l}",
                path.display(),
                pair.dst
            );
        }
    }
    Ok(())
}

fn verify_v2_or_v3_shard_records_and_semantics(
    path: &Path,
    format: VepShardFormatVersion,
    n_rec: usize,
    sec: &[&[u8]],
    leakage: &mut CrossFoldLeakageVerifier,
) -> Result<()> {
    let expected_sections = format.num_sections();
    ensure!(
        sec.len() == expected_sections,
        "Staged shard {} expected {expected_sections} sections, got {}",
        path.display(),
        sec.len()
    );
    ensure!(
        sec[0].len() == n_rec * PVVSHD02_RECORD_BYTES,
        "Staged shard {} {} records section length mismatch",
        path.display(),
        format.magic_str()
    );
    verify_common_v1_section_globals(path, sec)?;
    verify_v2_section_globals(path, sec)?;
    if format.has_v3_gemme_wtfree() {
        verify_v3_section_globals(path, sec)?;
    }

    for r_idx in 0..n_rec {
        let rec: RawVepRecordV2 = bytemuck::pod_read_unaligned(
            &sec[0][r_idx * PVVSHD02_RECORD_BYTES..(r_idx + 1) * PVVSHD02_RECORD_BYTES],
        );
        ensure!(
            rec.reserved_v2.iter().all(|&b| b == 0),
            "Staged shard {} record {r_idx} non-zero reserved_v2 bytes",
            path.display()
        );
        ensure!(
            rec.base.fold_id < 5
                && VepCorpusStratum::from_u8(rec.base.stratum).is_some()
                && StructureModality::from_u8(rec.base.modality).is_some(),
            "Staged shard {} record {r_idx} invalid fold_id/stratum/modality",
            path.display()
        );
        leakage.observe_record(&rec.base);
        verify_one_record_tensors(path, r_idx, &rec.base, sec)?;
        verify_one_record_v2_tensors(path, format, r_idx, &rec, sec)?;
    }
    Ok(())
}

fn verify_one_record_v2_tensors(
    path: &Path,
    format: VepShardFormatVersion,
    r_idx: usize,
    rec: &RawVepRecordV2,
    sec: &[&[u8]],
) -> Result<()> {
    let l = usize::from(rec.base.seq_len);
    verify_one_record_v2_partners(path, r_idx, rec, sec)?;
    verify_one_record_v2_msa(path, format, r_idx, rec, l, sec)?;
    verify_one_record_v2_struct(path, r_idx, rec, l, sec)
}

fn verify_one_record_v2_partners(
    path: &Path,
    r_idx: usize,
    rec: &RawVepRecordV2,
    sec: &[&[u8]],
) -> Result<()> {
    let partner_coords: &[f32] = bytemuck::cast_slice(sec[27]);
    let partner_meta: &[u32] = bytemuck::cast_slice(sec[28]);
    let p_cnt = usize::from(rec.partner_count);
    ensure!(
        p_cnt <= MAX_PARTNER_RESIDUES,
        "Staged shard {} record {r_idx} partner_count={p_cnt} > {MAX_PARTNER_RESIDUES}",
        path.display()
    );
    if p_cnt == 0 {
        ensure!(
            rec.partner_offset == NO_OFFSET,
            "Staged shard {} record {r_idx} partner_count==0 must have partner_offset==NO_OFFSET",
            path.display()
        );
        return Ok(());
    }
    let p_off = usize::try_from(rec.partner_offset)?;
    ensure!(
        p_off
            .checked_add(p_cnt)
            .is_some_and(|e| e <= partner_meta.len())
            && p_off
                .checked_add(p_cnt)
                .and_then(|v| v.checked_mul(BACKBONE_COORD_FLOATS))
                .is_some_and(|e| e <= partner_coords.len()),
        "Staged shard {} record {r_idx} partner_offset out of bounds",
        path.display()
    );
    for w in partner_meta[p_off..p_off + p_cnt].windows(2) {
        let k0 = (w[0] & 0xFFFF, w[0] >> 16);
        let k1 = (w[1] & 0xFFFF, w[1] >> 16);
        ensure!(
            k0 <= k1,
            "Staged shard {} record {r_idx} partner_meta_u32 not ordered by (chain_id, orig_res_idx)",
            path.display()
        );
    }
    Ok(())
}

fn verify_one_record_v2_msa(
    path: &Path,
    format: VepShardFormatVersion,
    r_idx: usize,
    rec: &RawVepRecordV2,
    l: usize,
    sec: &[&[u8]],
) -> Result<()> {
    if rec.base.msa_res_offset == NO_OFFSET {
        ensure!(
            rec.evo_tier_res_offset == NO_OFFSET,
            "Staged shard {} record {r_idx} evo_tier_res_offset set without MSA",
            path.display()
        );
        return Ok(());
    }
    let evo_jump = sec[22];
    let evo_depth = sec[23];
    let indel_trans: &[u16] = bytemuck::cast_slice(sec[24]);
    let indel_valid = sec[25];
    let indel_ins_aa = sec[26];

    let dt = usize::from(rec.base.num_distinct_tiers);
    let evo_off = usize::try_from(rec.evo_tier_res_offset)?;
    let evo_start = evo_off
        .checked_mul(NUM_AA_CHANNELS)
        .context("evo_start overflow")?;
    let evo_len = dt
        .checked_mul(l)
        .and_then(|v| v.checked_mul(NUM_AA_CHANNELS))
        .context("evo_len overflow")?;
    ensure!(
        evo_start
            .checked_add(evo_len)
            .is_some_and(|e| e <= evo_jump.len() && e <= evo_depth.len()),
        "Staged shard {} record {r_idx} evo_tier_res_offset out of bounds",
        path.display()
    );
    if format.has_v3_gemme_wtfree() {
        let gemme_epi: &[u16] = bytemuck::cast_slice(sec[33]);
        let gemme_ind: &[u16] = bytemuck::cast_slice(sec[34]);
        ensure!(
            evo_start
                .checked_add(evo_len)
                .is_some_and(|e| e <= gemme_epi.len() && e <= gemme_ind.len()),
            "Staged shard {} record {r_idx} PVVSHD03 evo_gemme_*_f16 out of bounds",
            path.display()
        );
    }
    for (&j, &d) in evo_jump[evo_start..evo_start + evo_len]
        .iter()
        .zip(&evo_depth[evo_start..evo_start + evo_len])
    {
        ensure!(
            j != 0 || d == 0,
            "Staged shard {} record {r_idx} evo_clade_depth_u8={d} non-zero where evo_clade_jump_u8==0",
            path.display()
        );
    }

    let m_off = usize::try_from(rec.base.msa_res_offset)?;
    ensure!(
        m_off.checked_add(l).is_some_and(|e| e <= indel_valid.len())
            && m_off
                .checked_add(l)
                .and_then(|v| v.checked_mul(NUM_INDEL_HMM_CHANNELS))
                .is_some_and(|e| e <= indel_trans.len())
            && m_off
                .checked_add(l)
                .and_then(|v| v.checked_mul(NUM_AA_CHANNELS))
                .is_some_and(|e| e <= indel_ins_aa.len()),
        "Staged shard {} record {r_idx} indel HMM sections out of bounds",
        path.display()
    );
    for c in 0..l {
        let vmask = indel_valid[m_off + c];
        let t_base = (m_off + c) * NUM_INDEL_HMM_CHANNELS;
        for ch in 0..NUM_INDEL_HMM_CHANNELS {
            if (vmask & (1u8 << ch)) == 0 {
                ensure!(
                    indel_trans[t_base + ch] == 0,
                    "Staged shard {} record {r_idx} col {c} ch {ch} invalid HMM channel non-zero",
                    path.display()
                );
            }
        }
        let aa_base = (m_off + c) * NUM_AA_CHANNELS;
        let aa_sum: u32 = indel_ins_aa[aa_base..aa_base + NUM_AA_CHANNELS]
            .iter()
            .map(|&v| u32::from(v))
            .sum();
        ensure!(
            aa_sum == 0 || aa_sum == 255,
            "Staged shard {} record {r_idx} col {c} indel_ins_aa_u8 simplex sum={aa_sum} != 0|255",
            path.display()
        );
    }
    Ok(())
}

fn verify_one_record_v2_struct(
    path: &Path,
    r_idx: usize,
    rec: &RawVepRecordV2,
    l: usize,
    sec: &[&[u8]],
) -> Result<()> {
    if rec.base.coord_offset == NO_OFFSET {
        return Ok(());
    }
    let coord_mask = sec[7];
    let cofactor_mask: &[u16] = bytemuck::cast_slice(sec[29]);
    let cofactor_geom: &[u16] = bytemuck::cast_slice(sec[30]);
    let closure_3d: &[u16] = bytemuck::cast_slice(sec[31]);
    let indel_ss = sec[32];

    let c_off = usize::try_from(rec.base.coord_offset)?;
    ensure!(
        c_off
            .checked_add(l)
            .is_some_and(|e| e <= cofactor_mask.len() && e <= indel_ss.len())
            && c_off
                .checked_add(l)
                .and_then(|v| v.checked_mul(NUM_COFACTOR_GEOM_CHANNELS))
                .is_some_and(|e| e <= cofactor_geom.len())
            && c_off
                .checked_add(l)
                .and_then(|v| v.checked_mul(NUM_CLOSURE_3D_CHANNELS))
                .is_some_and(|e| e <= closure_3d.len()),
        "Staged shard {} record {r_idx} PVVSHD02 3D cofactor/closure out of bounds",
        path.display()
    );
    for c in 0..l {
        let idx = c_off + c;
        if cofactor_mask[idx] == 0 {
            let g_base = idx * NUM_COFACTOR_GEOM_CHANNELS;
            ensure!(
                cofactor_geom[g_base] == 0 && cofactor_geom[g_base + 1] == 0,
                "Staged shard {} record {r_idx} col {c} cofactor_geom non-zero when mask==0",
                path.display()
            );
        }
        let cl_base = idx * NUM_CLOSURE_3D_CHANNELS;
        if coord_mask[idx] == 0 {
            ensure!(
                indel_ss[idx] == 0
                    && closure_3d[cl_base..cl_base + NUM_CLOSURE_3D_CHANNELS]
                        .iter()
                        .all(|&b| b == 0),
                "Staged shard {} record {r_idx} col {c} closure_3d/indel_ss non-zero on unmodeled site",
                path.display()
            );
        } else if (indel_ss[idx] & 0x80) == 0 {
            ensure!(
                closure_3d[cl_base] == 0 && closure_3d[cl_base + 1] == 0,
                "Staged shard {} record {r_idx} col {c} ca_bridge channels non-zero when ca_bridge_valid==0",
                path.display()
            );
        }
    }
    Ok(())
}

fn verify_one_record_tensors(
    path: &Path,
    r_idx: usize,
    rec: &RawVepRecord,
    sec: &[&[u8]],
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
    #[serde(default)]
    pub total_partner_residues: u64,
    #[serde(default)]
    pub total_evo_tier_residues: u64,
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
    #[serde(default)]
    pub total_partner_residues: u64,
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
    #[serde(default)]
    pub with_partner_3d: usize,
    #[serde(default)]
    pub with_cofactor_3d: usize,
    #[serde(default)]
    pub with_clade_jump: usize,
    #[serde(default)]
    pub with_indel_hmm: usize,
    #[serde(default)]
    pub with_gemme_wtfree: usize,
    #[serde(default)]
    pub with_boltz_loo: usize,
    #[serde(default)]
    pub with_tkf91_indel: usize,
    #[serde(default)]
    pub with_gauss_dca: usize,
    #[serde(default)]
    pub with_gnm_dynamics: usize,
    #[serde(default)]
    pub with_phys_ddg: usize,
    #[serde(default)]
    pub total_gauss_dca_edges: u64,
    #[serde(default)]
    pub total_gauss_dca_j_pairs: u64,
}

impl VepCoverageSummary {
    pub fn observe_record_v2(&mut self, rec: &RawVepRecordV2, apc_edges: u64) {
        self.observe_record(&rec.base, apc_edges);
        self.total_partner_residues += u64::from(rec.partner_count);
    }

    pub fn observe_record_v4(
        &mut self,
        rec: &RawVepRecordV4,
        apc_edges: u64,
        gauss_dca_edges: u64,
    ) {
        self.observe_record(&rec.base, apc_edges);
        self.total_partner_residues += u64::from(rec.partner_count);
        self.total_gauss_dca_edges += gauss_dca_edges;
        self.total_gauss_dca_j_pairs += u64::from(rec.gauss_dca_j_count);
    }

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
        if flags.contains(AuxPresenceFlags::HAS_PARTNER_3D) {
            self.with_partner_3d += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_COFACTOR_3D) {
            self.with_cofactor_3d += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_CLADE_JUMP) {
            self.with_clade_jump += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_INDEL_HMM) {
            self.with_indel_hmm += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_GEMME_WTFREE) {
            self.with_gemme_wtfree += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_BOLTZ_LOO) {
            self.with_boltz_loo += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_TKF91_INDEL) {
            self.with_tkf91_indel += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_GAUSS_DCA) {
            self.with_gauss_dca += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_GNM_DYNAMICS) {
            self.with_gnm_dynamics += 1;
        }
        if flags.contains(AuxPresenceFlags::HAS_PHYS_DDG) {
            self.with_phys_ddg += 1;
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
            evo_clade_jump_u8: Vec::new(),
            evo_clade_depth_u8: Vec::new(),
            indel_hmm_trans_f16: Vec::new(),
            indel_hmm_valid_u8: Vec::new(),
            indel_ins_aa_u8: Vec::new(),
            partner_coord_n_ca_c_o_f32: Vec::new(),
            partner_meta_u32: Vec::new(),
            cofactor_class_mask_u16: Vec::new(),
            cofactor_geom_f16: Vec::new(),
            closure_3d_f16: Vec::new(),
            indel_ss_class_u8: Vec::new(),
            evo_gemme_epi_f16: Vec::new(),
            evo_gemme_ind_f16: Vec::new(),
            shell_log1p_neff_v4_f16: [0u16; NUM_DEPTH_TIERS * NUM_PHYLO_SHELLS_V4],
            evo_boltz_loo_b4_f16: Vec::new(),
            evo_boltz_loo_b16_f16: Vec::new(),
            evo_tkf91_indel_f16: Vec::new(),
            gauss_dca_local_row_offsets: Vec::new(),
            gauss_dca_edge_dst_u16: Vec::new(),
            gauss_dca_edge_frob_f16: Vec::new(),
            gauss_dca_j_pairs: Vec::new(),
            gnm_dynamics_f16: Vec::new(),
            phys_ddg_f16: Vec::new(),
        }
    }

    fn make_synthetic_v2_item(
        acc: &str,
        fold_id: u8,
        u30_cid: u32,
        seq_hash: u64,
    ) -> ExtractedVepItem {
        let mut item = make_synthetic_item(acc, fold_id, u30_cid, seq_hash);
        let l = usize::from(item.record.seq_len);
        let mut flags = AuxPresenceFlags(item.record.aux_flags);
        flags.insert(AuxPresenceFlags::HAS_PARTNER_3D);
        flags.insert(AuxPresenceFlags::HAS_COFACTOR_3D);
        flags.insert(AuxPresenceFlags::HAS_CLADE_JUMP);
        flags.insert(AuxPresenceFlags::HAS_INDEL_HMM);
        item.record.aux_flags = flags.bits();

        let mut jump = vec![0u8; l * NUM_AA_CHANNELS];
        let mut depth = vec![0u8; l * NUM_AA_CHANNELS];
        for c in 0..l {
            jump[c * 20] = 200;
            depth[c * 20] = 120;
        }
        let mut indel_trans = vec![0u16; l * NUM_INDEL_HMM_CHANNELS];
        let mut indel_valid = vec![0u8; l];
        let mut indel_ins_aa = vec![0u8; l * NUM_AA_CHANNELS];
        let ins_q = quantize_simplex_20_u8(&[0.05; 20]);
        for c in 1..(l - 1) {
            indel_valid[c] = 0b1101;
            indel_trans[c * 4] = f32_to_f16_bits(0.10);
            indel_trans[c * 4 + 2] = f32_to_f16_bits(0.05);
            indel_trans[c * 4 + 3] = f32_to_f16_bits(0.50);
            indel_ins_aa[c * 20..(c + 1) * 20].copy_from_slice(&ins_q);
        }
        let mut cof_mask = vec![0u16; l];
        let mut cof_geom = vec![0u16; l * NUM_COFACTOR_GEOM_CHANNELS];
        cof_mask[4] =
            CofactorPocketBits::PROSTHETIC_METAL_OR_REDOX | CofactorPocketBits::HAS_BACKBONE_DONOR;
        cof_geom[4 * 2] = f32_to_f16_bits(0.40);
        cof_geom[4 * 2 + 1] = f32_to_f16_bits(0.50);

        let mut closure = vec![0u16; l * NUM_CLOSURE_3D_CHANNELS];
        let mut indel_ss = vec![4u8; l]; // HelixInterior
        for c in 1..(l - 1) {
            indel_ss[c] |= 0x80; // ca_bridge_valid
            closure[c * 5] = f32_to_f16_bits(0.55);
            closure[c * 5 + 1] = f32_to_f16_bits(0.28);
            closure[c * 5 + 2] = f32_to_f16_bits(0.75);
            closure[c * 5 + 3] = f32_to_f16_bits(0.50);
            closure[c * 5 + 4] = f32_to_f16_bits(0.50);
        }

        item.evo_clade_jump_u8 = jump;
        item.evo_clade_depth_u8 = depth;
        item.indel_hmm_trans_f16 = indel_trans;
        item.indel_hmm_valid_u8 = indel_valid;
        item.indel_ins_aa_u8 = indel_ins_aa;
        item.partner_coord_n_ca_c_o_f32 = vec![2.5f32; 4 * BACKBONE_COORD_FLOATS];
        item.partner_meta_u32 = vec![
            1u32 | (10u32 << 16),
            1u32 | (11u32 << 16),
            2u32 | (5u32 << 16),
            2u32 | (6u32 << 16),
        ];
        item.cofactor_class_mask_u16 = cof_mask;
        item.cofactor_geom_f16 = cof_geom;
        item.closure_3d_f16 = closure;
        item.indel_ss_class_u8 = indel_ss;
        item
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

    #[test]
    fn pvvshd02_roundtrip_verify_crc32c_rejection_and_fail_closed_orphan_sweep() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut staged = StagedVepShardSet::new(dir.path())?;
        let mut b = PvvshdShardBuilder::with_format(0, VepShardFormatVersion::V2);
        let rec0 = b.push(&make_synthetic_v2_item("1V2A_A", 0, 1001, 1111))?;
        let rec1 = b.push(&make_synthetic_v2_item("2V2B_A", 1, 2002, 2222))?;
        assert_eq!(rec0.partner_count, 4);
        assert_eq!(rec0.partner_offset, 0);
        assert_eq!(rec1.partner_offset, 4);
        assert_eq!(rec0.evo_tier_res_offset, 0);
        assert_eq!(rec1.evo_tier_res_offset, 36);

        let entry = staged.stage_shard(&b)?;
        assert_eq!(entry.sections.len(), PVVSHD02_NUM_SECTIONS);
        assert_eq!(entry.total_partner_residues, 8);
        assert_eq!(entry.total_evo_tier_residues, 72);

        let report =
            verify_staged_shards_sequential(&staged.staged_entries(), &HubCapSummary::default())?;
        assert!(report.is_zero_leakage());
        assert_eq!(report.total_records_checked, 2);

        // Corrupt a single byte in section #29 (cofactor_class_mask_u16) of a copy and verify
        // CRC-32C / SHA-256 rejection!
        let corrupted_path = dir.path().join("corrupted.pvvshd");
        let mut raw = fs::read(staged.staged_entries()[0].0)?;
        let sec29_off = usize::try_from(entry.sections[29].offset)?;
        raw[sec29_off] ^= 0xFF;
        fs::write(&corrupted_path, &raw)?;
        let mut bad_entry = entry.clone();
        bad_entry.sha256_hex = Sha256Hasher::digest(&raw).to_hex();
        let corrupt_res = verify_staged_shards_sequential(
            &[(corrupted_path.as_path(), &bad_entry)],
            &HubCapSummary::default(),
        );
        assert!(
            corrupt_res.is_err(),
            "corrupted PVVSHD02 section payload must fail payload_sha256/CRC-32C verification"
        );
        let _ = fs::remove_file(&corrupted_path);

        let mut cov = VepCoverageSummary::default();
        cov.observe_record_v4(&rec0, 1, 0);
        cov.observe_record_v4(&rec1, 1, 0);
        assert_eq!(cov.with_partner_3d, 2);
        assert_eq!(cov.with_cofactor_3d, 2);
        assert_eq!(cov.with_clade_jump, 2);
        assert_eq!(cov.with_indel_hmm, 2);
        assert_eq!(cov.total_partner_residues, 8);

        let manifest = VepTrainManifest {
            format_magic: VepShardFormatVersion::V2.magic_str().to_owned(),
            format_version: PVVSHD02_VERSION,
            header_bytes: PVVSHD_HEADER_BYTES,
            record_bytes: PVVSHD02_RECORD_BYTES,
            num_sections: PVVSHD02_NUM_SECTIONS,
            unsupervised_only: true,
            selection: CandidateSelectionStats::default(),
            hub_cap: HubCapSummary::default(),
            cross_fold_leakage: report,
            coverage: cov,
            skipped: VepSkippedCounters::default(),
            telemetry: VepExtractionTelemetry::default(),
            shards: vec![entry.clone()],
        };
        staged.commit(&manifest)?;
        let committed_shard = dir.path().join(&entry.filename);
        assert!(committed_shard.exists());

        // Fail-closed orphan sweep: corrupt manifest.json on disk and verify StagedVepShardSet::new
        // returns Err WITHOUT deleting the committed shard!
        fs::write(dir.path().join("manifest.json"), b"{corrupt json!!!")?;
        let fail_closed = StagedVepShardSet::new(dir.path());
        assert!(
            fail_closed.is_err(),
            "corrupt manifest.json must fail closed in sweep_orphans_under_lock"
        );
        assert!(
            committed_shard.exists(),
            "fail-closed orphan sweep MUST NOT unlink live shards when manifest.json is corrupt"
        );
        Ok(())
    }

    #[test]
    fn v1_manifest_deserializes_with_default_v2_fields() -> Result<()> {
        // Legacy V1 manifest JSON omitting total_partner_residues, total_evo_tier_residues, with_partner_3d, etc.
        let v1_json = serde_json::json!({
            "format_magic": "PVVSHD01",
            "format_version": 1,
            "header_bytes": 1024,
            "record_bytes": 192,
            "num_sections": 22,
            "unsupervised_only": true,
            "selection": CandidateSelectionStats::default(),
            "hub_cap": HubCapSummary::default(),
            "cross_fold_leakage": CrossFoldLeakageReport::default(),
            "coverage": {
                "total_clusters": 1,
                "total_residues": 36,
                "total_3d_residues": 36,
                "total_msa_residues": 36,
                "total_conformers": 1,
                "total_apc_edges": 1,
                "by_stratum": {},
                "by_fold": [1, 0, 0, 0, 0],
                "with_3d_coords": 1,
                "with_3d_geom_tracks": 1,
                "with_multi_conformer_rmsf": 0,
                "with_norm_bfactor": 0,
                "with_bioassembly_interface_eval": 0,
                "with_bioassembly_interface_pos": 0,
                "with_biolip2_eval": 0,
                "with_biolip2_pos": 0,
                "with_sprot_site_eval": 0,
                "with_sprot_site_pos": 0,
                "with_sprot_disulfid_pos": 0,
                "with_sprot_ptm_pos": 0,
                "with_sprot_nucleic_bind_pos": 0,
                "with_pvtopo_v2": 0,
                "with_msa": 1,
                "with_homologs": 1,
                "with_phylo_kingdom_rate": 0
            },
            "skipped": VepSkippedCounters::default(),
            "telemetry": VepExtractionTelemetry::default(),
            "shards": [{
                "filename": "shard_gen_1_000.pvvshd",
                "shard_index": 0,
                "num_records": 1,
                "total_residues": 36,
                "total_3d_residues": 36,
                "total_msa_residues": 36,
                "total_apc_edges": 1,
                "byte_len": 4096,
                "sha256_hex": "00",
                "payload_sha256_hex": "00",
                "header_crc32c": 0,
                "sections": []
            }]
        });
        let parsed: VepTrainManifest = serde_json::from_value(v1_json)?;
        assert_eq!(parsed.format_version, 1);
        assert_eq!(parsed.coverage.with_partner_3d, 0);
        assert_eq!(parsed.coverage.with_gemme_wtfree, 0);
        assert_eq!(parsed.coverage.total_partner_residues, 0);
        assert_eq!(parsed.shards[0].total_partner_residues, 0);
        assert_eq!(parsed.shards[0].total_evo_tier_residues, 0);
        Ok(())
    }

    #[test]
    fn pvvshd03_roundtrip_verify_and_zero_mean_rejection() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut staged = StagedVepShardSet::new(dir.path())?;
        let mut b = PvvshdShardBuilder::with_format(0, VepShardFormatVersion::V3);

        let make_v3_item =
            |acc: &str, fold_id: u8, u30_cid: u32, seq_hash: u64, with_signal: bool| {
                let mut item = make_synthetic_v2_item(acc, fold_id, u30_cid, seq_hash);
                let l = usize::from(item.record.seq_len);
                let mut epi = vec![0u16; l * NUM_AA_CHANNELS];
                let mut ind = vec![0u16; l * NUM_AA_CHANNELS];
                if with_signal {
                    let mut flags = AuxPresenceFlags(item.record.aux_flags);
                    flags.insert(AuxPresenceFlags::HAS_GEMME_WTFREE);
                    item.record.aux_flags = flags.bits();
                    for c in 0..l {
                        // Exact zero-mean row: +1.9 at AA 0, -0.1 at AA 1..20 (sum == 0.0).
                        epi[c * NUM_AA_CHANNELS] = f32_to_f16_bits(1.9);
                        ind[c * NUM_AA_CHANNELS] = f32_to_f16_bits(3.8);
                        for a in 1..NUM_AA_CHANNELS {
                            epi[c * NUM_AA_CHANNELS + a] = f32_to_f16_bits(-0.1);
                            ind[c * NUM_AA_CHANNELS + a] = f32_to_f16_bits(-0.2);
                        }
                    }
                }
                item.evo_gemme_epi_f16 = epi;
                item.evo_gemme_ind_f16 = ind;
                item
            };

        let rec0 = b.push(&make_v3_item("1V3A_A", 0, 3001, 3111, true))?;
        let rec1 = b.push(&make_v3_item("2V3B_A", 1, 3002, 3222, false))?;
        assert_eq!(rec0.evo_tier_res_offset, 0);
        assert_eq!(rec1.evo_tier_res_offset, 36);

        let entry = staged.stage_shard(&b)?;
        assert_eq!(entry.sections.len(), PVVSHD03_NUM_SECTIONS);
        assert_eq!(entry.sections[33].name, "evo_gemme_epi_f16");
        assert_eq!(entry.sections[34].name, "evo_gemme_ind_f16");
        assert_eq!(entry.sections[33].byte_len, entry.sections[22].byte_len * 2);
        assert_eq!(entry.sections[34].byte_len, entry.sections[22].byte_len * 2);

        let report =
            verify_staged_shards_sequential(&staged.staged_entries(), &HubCapSummary::default())?;
        assert!(report.is_zero_leakage());
        assert_eq!(report.total_records_checked, 2);

        let mut cov = VepCoverageSummary::default();
        cov.observe_record_v4(&rec0, 1, 0);
        cov.observe_record_v4(&rec1, 1, 0);
        assert_eq!(cov.with_gemme_wtfree, 1);

        // Non-zero-mean row MUST fail PVVSHD03 sequential verifier even with valid CRC/SHA!
        let bad_dir = tempfile::tempdir()?;
        let mut bad_staged = StagedVepShardSet::new(bad_dir.path())?;
        let mut bad_b = PvvshdShardBuilder::with_format(0, VepShardFormatVersion::V3);
        let mut bad_item = make_v3_item("3BAD_A", 0, 3003, 3333, true);
        bad_item.evo_gemme_epi_f16[0] = f32_to_f16_bits(5.0); // breaks zero-mean gauge!
        let _ = bad_b.push(&bad_item)?;
        let _ = bad_staged.stage_shard(&bad_b)?;
        let bad_res = verify_staged_shards_sequential(
            &bad_staged.staged_entries(),
            &HubCapSummary::default(),
        );
        assert!(
            bad_res.is_err(),
            "non-zero-mean evo_gemme_epi_f16 row must fail PVVSHD03 verifier"
        );
        Ok(())
    }

    #[test]
    fn pvvshd04_roundtrip_verify_header_offsets_and_v4_sections() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut staged = StagedVepShardSet::new(dir.path())?;
        let mut b = PvvshdShardBuilder::with_format(0, VepShardFormatVersion::V4);

        let make_v4_item = |acc: &str, fold_id: u8, u30_cid: u32, seq_hash: u64| {
            let mut item = make_synthetic_v2_item(acc, fold_id, u30_cid, seq_hash);
            let l = usize::from(item.record.seq_len);
            let mut flags = AuxPresenceFlags(item.record.aux_flags);
            flags.insert(AuxPresenceFlags::HAS_GEMME_WTFREE);
            flags.insert(AuxPresenceFlags::HAS_BOLTZ_LOO);
            flags.insert(AuxPresenceFlags::HAS_TKF91_INDEL);
            flags.insert(AuxPresenceFlags::HAS_GAUSS_DCA);
            flags.insert(AuxPresenceFlags::HAS_GNM_DYNAMICS);
            flags.insert(AuxPresenceFlags::HAS_PHYS_DDG);
            item.record.aux_flags = flags.bits();
            item.record.homolog_count = 12;
            item.homolog_aa_u8 = vec![2u8; 12 * l];

            let mut zero_mean_20 = vec![0u16; l * NUM_AA_CHANNELS];
            for c in 0..l {
                zero_mean_20[c * NUM_AA_CHANNELS] = f32_to_f16_bits(1.9);
                for a in 1..NUM_AA_CHANNELS {
                    zero_mean_20[c * NUM_AA_CHANNELS + a] = f32_to_f16_bits(-0.1);
                }
            }
            item.evo_gemme_epi_f16 = zero_mean_20.clone();
            item.evo_gemme_ind_f16 = zero_mean_20.clone();
            item.evo_boltz_loo_b4_f16 = zero_mean_20.clone();
            item.evo_boltz_loo_b16_f16 = zero_mean_20;
            item.evo_tkf91_indel_f16 = vec![f32_to_f16_bits(0.15); l * NUM_TKF91_INDEL_CHANNELS];
            item.shell_log1p_neff_v4_f16[0] = f32_to_f16_bits(2.5);

            let mut dca_rows = vec![0u32; l + 1];
            for (i, slot) in dca_rows.iter_mut().enumerate().skip(1) {
                *slot = u32::from(i >= 3);
            }
            item.gauss_dca_local_row_offsets = dca_rows;
            item.gauss_dca_edge_dst_u16 = vec![20u16];
            item.gauss_dca_edge_frob_f16 = vec![f32_to_f16_bits(0.42)];

            let mut j_blk = [0.0f32; 400];
            j_blk[0] = 0.25;
            j_blk[1] = -0.25;
            item.gauss_dca_j_pairs =
                vec![GaussDcaPairRecord::quantize_zero_sum_block(2, 20, &j_blk)];
            item.gnm_dynamics_f16 = vec![f32_to_f16_bits(0.35); l * NUM_GNM_DYNAMICS_CHANNELS];
            item.phys_ddg_f16 = vec![f32_to_f16_bits(-0.5); l * NUM_AA_CHANNELS];
            item
        };

        let rec0 = b.push(&make_v4_item("1V4A_A", 0, 4001, 4111))?;
        let rec1 = b.push(&make_v4_item("2V4B_A", 1, 4002, 4222))?;
        assert_eq!(rec0.gauss_dca_row_offset, 0);
        assert_eq!(rec1.gauss_dca_row_offset, 37);
        assert_eq!(rec0.gauss_dca_j_offset, 0);
        assert_eq!(rec0.gauss_dca_j_count, 1);
        assert_eq!(rec1.gauss_dca_j_offset, 1);
        assert_eq!(rec1.gauss_dca_j_count, 1);

        let entry = staged.stage_shard(&b)?;
        assert_eq!(entry.sections.len(), PVVSHD_V4_NUM_SECTIONS);
        assert_eq!(entry.sections[0].offset, PVVSHD_V4_HEADER_BYTES as u64);
        assert_eq!(entry.sections[35].name, "evo_boltz_loo_b4_f16");
        assert_eq!(entry.sections[36].name, "evo_boltz_loo_b16_f16");
        assert_eq!(entry.sections[37].name, "evo_tkf91_indel_f16");
        assert_eq!(entry.sections[38].name, "gauss_dca_row_offsets_u32");
        assert_eq!(entry.sections[39].name, "gauss_dca_edge_dst_u16");
        assert_eq!(entry.sections[40].name, "gauss_dca_edge_frob_f16");
        assert_eq!(entry.sections[41].name, "gauss_dca_j_pairs");
        assert_eq!(entry.sections[42].name, "gnm_dynamics_f16");
        assert_eq!(entry.sections[43].name, "phys_ddg_f16");
        assert_eq!(
            entry.sections[41].byte_len,
            (2 * GAUSS_DCA_PAIR_RECORD_BYTES) as u64
        );

        let report =
            verify_staged_shards_sequential(&staged.staged_entries(), &HubCapSummary::default())?;
        assert!(report.is_zero_leakage());
        assert_eq!(report.total_records_checked, 2);

        let mut cov = VepCoverageSummary::default();
        cov.observe_record_v4(&rec0, 1, 1);
        cov.observe_record_v4(&rec1, 1, 1);
        assert_eq!(cov.with_boltz_loo, 2);
        assert_eq!(cov.with_tkf91_indel, 2);
        assert_eq!(cov.with_gauss_dca, 2);
        assert_eq!(cov.with_gnm_dynamics, 2);
        assert_eq!(cov.with_phys_ddg, 2);
        assert_eq!(cov.total_gauss_dca_edges, 2);
        assert_eq!(cov.total_gauss_dca_j_pairs, 2);
        Ok(())
    }
}
