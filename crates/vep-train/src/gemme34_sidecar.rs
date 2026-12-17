//! Fail-Closed Bit-Exact Pure-`LW-I-7` `#34` (`PVG34S01`) Companion Sidecar Generator
//! (`INV-V40-LIVE-TRAIN-PARITY-9`).
//!
//! Materializes `<out_dir>/<shard_stem>.gemme34` companion sidecars alongside existing `PVVSHD04`
//! shards without re-extracting 3D coordinates, `GaussDCA`, APC-MI, or TKF91 tracks.
//!
//! For every MSA record and every distinct depth tier, this pipeline deterministically recovers
//! `(anchor_seq, u30_cid, u30_seq_id, pfam_cid)` from zero-copy `mmap`'d vaults, `.p3djoin`,
//! `.pdom`, and `structures.p3d`, replays exact `PVVSHD04` raw pool sampling, `hhfilter`
//! compression, Ekeberg weighting, and `compute_boltzmann_loo_from_homologs`, and certifies zero
//! mismatched `f16` bits between reconstructed `phi_b4` and the parent shard's existing section
//! `#35` (`evo_boltz_loo_b4_f16`) before atomically committing the pure-`LW-I-7` `#34`
//! (`evo_gemme_ind_f16`) payload (`max_intra_lw7_spread <= 0.005`).

use crate::candidate_select::{
    build_pfam_cluster_to_fam_lut, extract_pfam_fam_from_vault_acc, resolve_p3d_uniprot_stem,
};
use crate::extract_targets::TargetResolutionReport;
use crate::phylo_msa::{MAX_POOL_ROWS_V4, build_dedup_tier_schedule};
use crate::shard_io::{read_proc_rss_anon_mib, read_proc_vmhwm_mib, sync_dir_strict};
use crate::types::{
    MsaSourceKind, NO_OFFSET, NUM_AA_CHANNELS, PVVSHD_SECTION_ALIGN, PVVSHD_V4_HEADER_BYTES,
    PVVSHD_V4_MAGIC, PVVSHD_V4_NUM_SECTIONS, PVVSHD_V4_RECORD_BYTES, PVVSHD_V4_VERSION,
    RawVepRecordV4, RawVepSectionDesc, RawVepShardHeaderV4, StructureModality, UNMAPPED_CLUSTER_ID,
    VepCorpusStratum, f16_bits_to_f32, f32_to_f16_bits,
};
use anyhow::{Context, Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
use core::ops::ControlFlow;
use pvault_3d_train::cath::normalize_uniprot_ac_for_exclusion;
use pvault_codec::delta_codec::{
    CENTROID_GAP_BYTE, DeltaDecodeContext, DeltaOpVisitor, MemberFrameView,
    drive_rans_delta_visitor,
};
use pvault_core::blosum::decode_sub_rank;
use pvault_core::epistasis::{
    BoltzmannLooParams, FLAT_MSA_GAP_BYTE, GemmeDistanceScope, LW7_CLASS_COUNT,
    compute_boltzmann_loo_from_homologs, lw7_class_for_aa,
};
use pvault_core::types::{
    ClusterId, ClusterMemberRole, ConstructPos0, FamilyId, P3dChainId, Percentage, RawClusterMeta,
    Residue, SeqHash64, SeqId, StructureSource, SubRank,
};
use pvault_query::dms_scoring::vep_features::{
    V4_COMPRESSED_MAX_HOMOLOGS, build_centroid_to_anchor_map, deterministic_homolog_permutation,
    stride_sample_member_ids,
};
use pvault_query::p3d_join::{
    P3dJoinEntriesView, P3dJoinEntry, P3dJoinIndex, P3dJoinParentStamp, p3djoin_companion_path,
    try_load_p3djoin_sidecar,
};
use pvault_query::reader::conservation::compute_ekeberg_weights_and_neff;
use pvault_query::reader::export::{
    MsaPoolingStrategy, compute_homolog_pool_digest, hhfilter_diff_tile_balanced_select,
};
use pvault_storage::backend::{LocalMmapStorage, VaultStorage};
use pvault_storage::format::dom_sidecar_companion_path;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::format::CrossTableJoinKey;
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::pdom::DomainSidecarView;
use pvault_storage::reader::VaultReader;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::num::{NonZeroU16, NonZeroU32};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// 8-byte `PVG34S01` companion sidecar wire magic.
pub const PVG34S01_MAGIC: [u8; 8] = *b"PVG34S01";
/// Supported `PVG34S01` companion sidecar wire format version.
pub const PVG34S01_VERSION: u32 = 1;
/// Fixed header size in bytes (`64 B`, exact 64B cache-line multiple).
pub const PVG34S01_HEADER_BYTES: usize = 64;
/// Byte width per `(distinct_tier, residue)` slot (`20 × sizeof(f16) = 40 B`).
pub const PVG34S01_TIER_RES_BYTES: usize = NUM_AA_CHANNELS * core::mem::size_of::<u16>();
/// Maximum allowed intra-`LW-I-7` class spread (`f32`) across all non-zero emitted `#34` sites.
pub const MAX_INTRA_LW7_SPREAD: f32 = 0.005;

const SEC_RECORDS: usize = 0;
const SEC_ACC_OFFSETS: usize = 1;
const SEC_ACC_BYTES: usize = 2;
const SEC_AA_U8: usize = 3;
const SEC_GEMME_IND_34: usize = 34;
const SEC_BOLTZ_B4_35: usize = 35;

/// 64-byte `#[repr(C)]` little-endian `PVG34S01` companion sidecar header.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct RawGemme34SidecarHeader {
    /// Wire magic `"PVG34S01"` (`bytes [0..8)`).
    pub magic: [u8; 8],
    /// Format version (`1`, `bytes [8..12)`).
    pub version: u32,
    /// Exact match to parent `.pvvshd` `num_records` (`bytes [12..16)`).
    pub num_records: u32,
    /// Exact match to parent `.pvvshd` `sec[34].byte_len / 40` (`bytes [16..24)`).
    pub num_tier_res: u64,
    /// Castagnoli CRC-32C over payload bytes `[64 .. 64 + num_tier_res * 40]` (`bytes [24..28)`).
    pub payload_crc32c: u32,
    /// Exact match to parent `.pvvshd` `sec[35]` (`evo_boltz_loo_b4_f16`) `crc32c` (`bytes [28..32)`).
    pub parent_sec35_crc32c: u32,
    /// Explicit zeroed tail (`bytes [32..64)`).
    pub reserved: [u8; 32],
}

const _: () = assert!(core::mem::size_of::<RawGemme34SidecarHeader>() == PVG34S01_HEADER_BYTES);
const _: () = assert!(core::mem::align_of::<RawGemme34SidecarHeader>() == 8);
const _: () = assert!(core::mem::offset_of!(RawGemme34SidecarHeader, magic) == 0);
const _: () = assert!(core::mem::offset_of!(RawGemme34SidecarHeader, version) == 8);
const _: () = assert!(core::mem::offset_of!(RawGemme34SidecarHeader, num_records) == 12);
const _: () = assert!(core::mem::offset_of!(RawGemme34SidecarHeader, num_tier_res) == 16);
const _: () = assert!(core::mem::offset_of!(RawGemme34SidecarHeader, payload_crc32c) == 24);
const _: () = assert!(core::mem::offset_of!(RawGemme34SidecarHeader, parent_sec35_crc32c) == 28);
const _: () = assert!(core::mem::offset_of!(RawGemme34SidecarHeader, reserved) == 32);

impl RawGemme34SidecarHeader {
    /// Constructs a canonical `PVG34S01` header with zeroed reserved tail.
    #[inline]
    #[must_use]
    pub const fn new(
        num_records: u32,
        num_tier_res: u64,
        payload_crc32c: u32,
        parent_sec35_crc32c: u32,
    ) -> Self {
        Self {
            magic: PVG34S01_MAGIC,
            version: PVG34S01_VERSION,
            num_records,
            num_tier_res,
            payload_crc32c,
            parent_sec35_crc32c,
            reserved: [0u8; 32],
        }
    }

    /// Serializes this header into canonical little-endian 64-byte wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; PVG34S01_HEADER_BYTES] {
        let mut out = [0u8; PVG34S01_HEADER_BYTES];
        out[0..8].copy_from_slice(&self.magic);
        out[8..12].copy_from_slice(&self.version.to_le_bytes());
        out[12..16].copy_from_slice(&self.num_records.to_le_bytes());
        out[16..24].copy_from_slice(&self.num_tier_res.to_le_bytes());
        out[24..28].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        out[28..32].copy_from_slice(&self.parent_sec35_crc32c.to_le_bytes());
        out[32..64].copy_from_slice(&self.reserved);
        out
    }

    /// Parses a 64-byte little-endian `PVG34S01` header slice.
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= PVG34S01_HEADER_BYTES,
            "PVG34S01 header truncated: {} < {PVG34S01_HEADER_BYTES} bytes",
            bytes.len()
        );
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        let mut reserved = [0u8; 32];
        reserved.copy_from_slice(&bytes[32..64]);
        Ok(Self {
            magic,
            version: u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            num_records: u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            num_tier_res: u64::from_le_bytes([
                bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22],
                bytes[23],
            ]),
            payload_crc32c: u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
            parent_sec35_crc32c: u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]),
            reserved,
        })
    }
}

/// Validates a complete in-memory `PVG34S01` sidecar image fail-closed against expected parent
/// `.pvvshd` metadata (`magic`, `version`, `num_records`, `num_tier_res`, `parent_sec35_crc32c`,
/// zeroed `reserved`, exact byte length, and payload CRC-32C).
pub fn validate_gemme34_sidecar_bytes(
    bytes: &[u8],
    expected_num_records: u32,
    expected_num_tier_res: u64,
    expected_parent_sec35_crc32c: u32,
) -> Result<RawGemme34SidecarHeader> {
    let hdr = RawGemme34SidecarHeader::from_le_bytes(bytes)?;
    ensure!(
        hdr.magic == PVG34S01_MAGIC,
        "PVG34S01 magic mismatch: got {:?}, expected {:?}",
        hdr.magic,
        PVG34S01_MAGIC
    );
    ensure!(
        hdr.version == PVG34S01_VERSION,
        "PVG34S01 version mismatch: got {}, expected {PVG34S01_VERSION}",
        hdr.version
    );
    ensure!(
        hdr.reserved.iter().all(|&b| b == 0),
        "PVG34S01 header reserved tail contains non-zero bytes"
    );
    ensure!(
        hdr.num_records == expected_num_records,
        "PVG34S01 num_records mismatch: got {}, expected {expected_num_records}",
        hdr.num_records
    );
    ensure!(
        hdr.num_tier_res == expected_num_tier_res,
        "PVG34S01 num_tier_res mismatch: got {}, expected {expected_num_tier_res}",
        hdr.num_tier_res
    );
    ensure!(
        hdr.parent_sec35_crc32c == expected_parent_sec35_crc32c,
        "PVG34S01 parent_sec35_crc32c mismatch: got {:#010x}, expected {expected_parent_sec35_crc32c:#010x}",
        hdr.parent_sec35_crc32c
    );
    let expected_payload_bytes = expected_num_tier_res
        .checked_mul(PVG34S01_TIER_RES_BYTES as u64)
        .context("PVG34S01 expected payload byte length overflow")?;
    let expected_total_bytes = (PVG34S01_HEADER_BYTES as u64)
        .checked_add(expected_payload_bytes)
        .context("PVG34S01 expected total byte length overflow")?;
    ensure!(
        bytes.len() as u64 == expected_total_bytes,
        "PVG34S01 byte length mismatch: got {}, expected {expected_total_bytes}",
        bytes.len()
    );
    let actual_crc = crc32c::crc32c(&bytes[PVG34S01_HEADER_BYTES..]);
    ensure!(
        actual_crc == hdr.payload_crc32c,
        "PVG34S01 payload_crc32c mismatch: got {actual_crc:#010x}, header {:#010x}",
        hdr.payload_crc32c
    );
    Ok(hdr)
}

/// Validates an on-disk `PVG34S01` sidecar file fail-closed against expected parent `.pvvshd` metadata.
pub fn validate_gemme34_sidecar_file(
    path: &Path,
    expected_num_records: u32,
    expected_num_tier_res: u64,
    expected_parent_sec35_crc32c: u32,
) -> Result<RawGemme34SidecarHeader> {
    let raw = fs::read(path)
        .with_context(|| format!("Failed to read PVG34S01 sidecar {}", path.display()))?;
    validate_gemme34_sidecar_bytes(
        &raw,
        expected_num_records,
        expected_num_tier_res,
        expected_parent_sec35_crc32c,
    )
    .with_context(|| format!("Invalid PVG34S01 sidecar {}", path.display()))
}

/// Configuration for [`run_gemme34_sidecar_pipeline`].
#[derive(Clone, Debug)]
pub struct Gemme34SidecarConfig<'a> {
    pub shards_dir: &'a Path,
    pub out_dir: &'a Path,
    pub uniref30_vault: &'a Path,
    pub uniref30_p3djoin: Option<&'a Path>,
    pub pfam_vault: &'a Path,
    pub pfam_p3djoin: Option<&'a Path>,
    pub pfam_pdom: Option<&'a Path>,
    pub p3d_vault: &'a Path,
    pub shard_filter: &'a [String],
    pub targets_tsv: Option<&'a Path>,
    pub verify_against_shard_sec34: bool,
    pub skip_existing: bool,
    pub threads: usize,
}

/// Per-shard bit-exact reconstruction and verification telemetry receipt.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Gemme34ShardReport {
    pub shard_filename: String,
    pub sidecar_filename: String,
    pub skipped_existing: bool,
    pub num_records: u32,
    pub msa_records: u32,
    pub msa_source_counts: [u32; 4],
    pub stratum_counts: [u32; 3],
    pub num_tier_res: u64,
    pub b4_mismatched_bits: u64,
    pub sec34_mismatched_bits: Option<u64>,
    pub max_intra_lw7_spread: f32,
    pub payload_crc32c: u32,
    pub parent_sec35_crc32c: u32,
    pub byte_len: u64,
    pub elapsed_secs: f64,
}

/// Aggregate summary report emitted by [`run_gemme34_sidecar_pipeline`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Gemme34SidecarRunReport {
    pub shards_processed: usize,
    pub shards_skipped_existing: usize,
    pub total_records: u64,
    pub total_msa_records: u64,
    pub total_tier_res: u64,
    pub total_b4_mismatched_bits: u64,
    pub total_sec34_mismatched_bits: Option<u64>,
    pub max_intra_lw7_spread: f32,
    pub msa_source_counts: [u64; 4],
    pub stratum_counts: [u64; 3],
    pub elapsed_secs: f64,
    pub records_per_sec: f64,
    pub msa_records_per_sec: f64,
    pub peak_rss_mib: Option<f64>,
    pub anon_rss_mib: Option<f64>,
    pub threads_used: usize,
    pub shards: Vec<Gemme34ShardReport>,
}

#[derive(Copy, Clone, Default)]
struct ChainPfamHit {
    span_len: u16,
    fam_id: u32,
    pfam_cid: u32,
}

struct SidecarVaults {
    p3d_reader: StructureVaultReader<LocalP3dMmapStorage>,
    u30_reader: VaultReader<LocalMmapStorage>,
    u30_join: P3dJoinIndex,
    pfam_reader: VaultReader<LocalMmapStorage>,
    pfam_cid_to_fam: Vec<u32>,
    p3d_chain_best_pfam: Vec<ChainPfamHit>,
}

impl SidecarVaults {
    fn open(cfg: &Gemme34SidecarConfig<'_>) -> Result<Self> {
        let p3d_reader = StructureVaultReader::<LocalP3dMmapStorage>::open_path(cfg.p3d_vault)
            .with_context(|| format!("Failed to open .p3d vault {}", cfg.p3d_vault.display()))?;

        let u30_storage = LocalMmapStorage::open(cfg.uniref30_vault).with_context(|| {
            format!(
                "Failed to map UniRef30 vault {}",
                cfg.uniref30_vault.display()
            )
        })?;
        let u30_reader = VaultReader::open(u30_storage).with_context(|| {
            format!(
                "Failed to open UniRef30 vault {}",
                cfg.uniref30_vault.display()
            )
        })?;
        let u30_join_path = cfg.uniref30_p3djoin.map_or_else(
            || p3djoin_companion_path(cfg.uniref30_vault),
            Path::to_path_buf,
        );
        let u30_stamp = P3dJoinParentStamp::from_readers(&u30_reader, &p3d_reader);
        let u30_join = try_load_p3djoin_sidecar(&u30_join_path, &u30_stamp).with_context(|| {
            format!(
                "Failed to load/validate UniRef30 .p3djoin sidecar {} against {} + {}",
                u30_join_path.display(),
                cfg.uniref30_vault.display(),
                cfg.p3d_vault.display()
            )
        })?;

        let pfam_storage = LocalMmapStorage::open(cfg.pfam_vault)
            .with_context(|| format!("Failed to map Pfam-A vault {}", cfg.pfam_vault.display()))?;
        let pfam_reader = VaultReader::open(pfam_storage)
            .with_context(|| format!("Failed to open Pfam-A vault {}", cfg.pfam_vault.display()))?;
        validate_optional_pfam_pdom(cfg.pfam_vault, cfg.pfam_pdom, &pfam_reader)?;

        let pfam_join_path = cfg
            .pfam_p3djoin
            .map_or_else(|| p3djoin_companion_path(cfg.pfam_vault), Path::to_path_buf);
        let pfam_stamp = P3dJoinParentStamp::from_readers(&pfam_reader, &p3d_reader);
        let pfam_join =
            try_load_p3djoin_sidecar(&pfam_join_path, &pfam_stamp).with_context(|| {
                format!(
                    "Failed to load/validate Pfam-A .p3djoin sidecar {} against {} + {}",
                    pfam_join_path.display(),
                    cfg.pfam_vault.display(),
                    cfg.p3d_vault.display()
                )
            })?;

        let pfam_cid_to_fam = build_pfam_cluster_to_fam_lut(&pfam_reader);
        let num_p3d_chains = p3d_reader.index_view().chains().len();
        let p3d_chain_best_pfam = build_p3d_chain_best_pfam_lut(
            &pfam_join,
            &pfam_reader,
            &pfam_cid_to_fam,
            num_p3d_chains,
        );

        Ok(Self {
            p3d_reader,
            u30_reader,
            u30_join,
            pfam_reader,
            pfam_cid_to_fam,
            p3d_chain_best_pfam,
        })
    }
}

fn validate_optional_pfam_pdom(
    pfam_vault_path: &Path,
    pfam_pdom_path: Option<&Path>,
    pfam_reader: &VaultReader<LocalMmapStorage>,
) -> Result<()> {
    let Some(pdom_path) = pfam_pdom_path else {
        return Ok(());
    };
    ensure!(
        pdom_path.exists(),
        "Supplied --pfam-pdom path does not exist: {}",
        pdom_path.display()
    );
    let expected_companion = dom_sidecar_companion_path(pfam_vault_path);
    let supplied_canon = fs::canonicalize(pdom_path)
        .with_context(|| format!("Failed to canonicalize --pfam-pdom {}", pdom_path.display()))?;
    let expected_canon = fs::canonicalize(&expected_companion).with_context(|| {
        format!(
            "Companion .pdom path {} for {} does not exist",
            expected_companion.display(),
            pfam_vault_path.display()
        )
    })?;
    ensure!(
        supplied_canon == expected_canon,
        "Supplied --pfam-pdom {} does not match companion sidecar {} for {}",
        pdom_path.display(),
        expected_companion.display(),
        pfam_vault_path.display()
    );
    ensure!(
        pfam_reader.domain_sidecar().is_some(),
        "Supplied --pfam-pdom {} failed companion validation on {}",
        pdom_path.display(),
        pfam_vault_path.display()
    );
    Ok(())
}

/// Builds an O(1) `chain_id -> dominant (span_len, fam_id, pfam_cid)` table in a single linear
/// scan of `pfam_a.p3djoin`, matching `candidate_select::scan_pfam_p3djoin_1_to_n` bit-for-bit.
fn build_p3d_chain_best_pfam_lut(
    pfam_join: &P3dJoinIndex,
    pfam_reader: &VaultReader<LocalMmapStorage>,
    cid_to_fam: &[u32],
    num_p3d_chains: usize,
) -> Vec<ChainPfamHit> {
    let mut best = vec![ChainPfamHit::default(); num_p3d_chains];
    let pfam_view = pfam_reader.index_view();
    let mut observe = |e: P3dJoinEntry| {
        let c_idx = e.chain_id.get() as usize;
        let Some(cur) = best.get_mut(c_idx) else {
            return;
        };
        let Some(seq_id) = SeqId::new(e.pvault_seq_id) else {
            return;
        };
        let Some(pfam_cid) = pfam_view.cluster_id_for_seq(seq_id) else {
            return;
        };
        let fam = cid_to_fam
            .get(pfam_cid.get() as usize)
            .copied()
            .unwrap_or(0);
        if fam == 0 {
            return;
        }
        let span_len = e.chain_atom_len;
        if span_len > cur.span_len
            || (span_len == cur.span_len && (cur.fam_id == 0 || fam < cur.fam_id))
        {
            *cur = ChainPfamHit {
                span_len,
                fam_id: fam,
                pfam_cid: pfam_cid.get(),
            };
        }
    };
    match pfam_join.seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(slice) => {
            for &e in slice {
                observe(e);
            }
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            for &ch in chunks {
                if let Some(e) = P3dJoinEntry::from_le_bytes(ch) {
                    observe(e);
                }
            }
        }
    }
    best
}

#[derive(Deserialize)]
struct TargetsReportFile {
    targets: Vec<TargetResolutionReport>,
}

struct TargetAuxHints {
    reports_by_acc: HashMap<String, TargetResolutionReport>,
    uniprot_ac_by_acc: HashMap<String, String>,
}

fn load_uniprot_ac_hints(path: &Path) -> Result<HashMap<String, String>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("Failed to read --targets-tsv {}", path.display()))?;
    let mut map = HashMap::new();
    for (lineno, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if lineno == 0
            && cols
                .first()
                .is_some_and(|c| c.eq_ignore_ascii_case("accession"))
        {
            continue;
        }
        if let (Some(&acc), Some(&ac)) = (cols.first(), cols.get(3)) {
            let acc = acc.trim();
            let ac = ac.trim();
            if !acc.is_empty() && !ac.is_empty() {
                map.insert(acc.to_owned(), ac.to_owned());
            }
        }
    }
    Ok(map)
}

impl TargetAuxHints {
    fn load(shards_dir: &Path, targets_tsv: Option<&Path>) -> Result<Self> {
        let mut reports_by_acc = HashMap::new();
        let rep_path = shards_dir.join("targets_report.json");
        if rep_path.is_file() {
            let raw = fs::read_to_string(&rep_path)
                .with_context(|| format!("Failed to read {}", rep_path.display()))?;
            let parsed: TargetsReportFile = serde_json::from_str(&raw)
                .with_context(|| format!("Failed to parse {}", rep_path.display()))?;
            for entry in parsed.targets {
                reports_by_acc.insert(entry.accession.clone(), entry);
            }
        }
        let uniprot_ac_by_acc = if let Some(tsv_path) = targets_tsv {
            load_uniprot_ac_hints(tsv_path)?
        } else {
            HashMap::new()
        };
        Ok(Self {
            reports_by_acc,
            uniprot_ac_by_acc,
        })
    }
}

struct LoadedParentShard {
    header: RawVepShardHeaderV4,
    num_tier_res: u64,
    records: Vec<RawVepRecordV4>,
    acc_offsets: Vec<u32>,
    acc_bytes: Vec<u8>,
    aa_u8: Vec<u8>,
    sec35_b4_f16: Vec<u16>,
    sec34_ind_f16: Option<Vec<u16>>,
}

fn read_validated_v4_header(
    file: &mut File,
    path: &Path,
    file_len: u64,
) -> Result<(RawVepShardHeaderV4, u64)> {
    ensure!(
        file_len >= PVVSHD_V4_HEADER_BYTES as u64
            && file_len.is_multiple_of(PVVSHD_SECTION_ALIGN as u64),
        "Parent shard {} size {file_len} violates PVVSHD04 header/64B alignment",
        path.display()
    );
    let mut hdr_buf = [0u8; PVVSHD_V4_HEADER_BYTES];
    file.read_exact(&mut hdr_buf)
        .with_context(|| format!("Failed to read PVVSHD04 header {}", path.display()))?;
    let header: RawVepShardHeaderV4 = bytemuck::pod_read_unaligned(&hdr_buf);
    ensure!(
        header.magic == PVVSHD_V4_MAGIC
            && header.version == PVVSHD_V4_VERSION
            && header.num_sections == u32::try_from(PVVSHD_V4_NUM_SECTIONS).unwrap_or(44)
            && header.record_bytes == u32::try_from(PVVSHD_V4_RECORD_BYTES).unwrap_or(320),
        "Parent shard {} is not a valid PVVSHD04 shard (magic={:?}, ver={}, secs={}, rec_bytes={})",
        path.display(),
        header.magic,
        header.version,
        header.num_sections,
        header.record_bytes
    );
    ensure!(
        header.header_crc32c == header.compute_header_crc32c(),
        "Parent shard {} header_crc32c mismatch",
        path.display()
    );
    let desc34 = header.sections[SEC_GEMME_IND_34];
    let desc35 = header.sections[SEC_BOLTZ_B4_35];
    ensure!(
        desc34.byte_len == desc35.byte_len
            && desc34
                .byte_len
                .is_multiple_of(PVG34S01_TIER_RES_BYTES as u64),
        "Parent shard {} sec[34] ({} B) / sec[35] ({} B) size mismatch or not divisible by 40",
        path.display(),
        desc34.byte_len,
        desc35.byte_len
    );
    let num_tier_res = desc34.byte_len / (PVG34S01_TIER_RES_BYTES as u64);
    Ok((header, num_tier_res))
}

impl LoadedParentShard {
    fn open(path: &Path, load_sec34: bool) -> Result<Self> {
        let mut file = File::open(path)
            .with_context(|| format!("Failed to open parent shard {}", path.display()))?;
        let file_len = file
            .metadata()
            .with_context(|| format!("Failed to stat parent shard {}", path.display()))?
            .len();
        let (header, num_tier_res) = read_validated_v4_header(&mut file, path, file_len)?;

        let rec_bytes = read_checked_section(
            &mut file,
            file_len,
            &header.sections[SEC_RECORDS],
            "records",
        )?;
        let n_rec = header.num_records as usize;
        ensure!(
            rec_bytes.len() == n_rec * PVVSHD_V4_RECORD_BYTES,
            "Parent shard {} records section length mismatch",
            path.display()
        );
        let records: Vec<RawVepRecordV4> = rec_bytes
            .as_chunks::<PVVSHD_V4_RECORD_BYTES>()
            .0
            .iter()
            .map(|ch| bytemuck::pod_read_unaligned(ch))
            .collect();

        let acc_off_raw = read_checked_section(
            &mut file,
            file_len,
            &header.sections[SEC_ACC_OFFSETS],
            "accession_offsets",
        )?;
        let acc_offsets = bytes_to_u32_vec(&acc_off_raw)?;
        ensure!(
            acc_offsets.len() == n_rec + 1,
            "Parent shard {} accession_offsets len {} != {}",
            path.display(),
            acc_offsets.len(),
            n_rec + 1
        );

        let acc_bytes = read_checked_section(
            &mut file,
            file_len,
            &header.sections[SEC_ACC_BYTES],
            "accession_bytes",
        )?;
        let aa_u8 =
            read_checked_section(&mut file, file_len, &header.sections[SEC_AA_U8], "aa_u8")?;
        let sec35_raw = read_checked_section(
            &mut file,
            file_len,
            &header.sections[SEC_BOLTZ_B4_35],
            "evo_boltz_loo_b4_f16",
        )?;
        let sec35_b4_f16 = bytes_to_u16_vec(&sec35_raw)?;
        let sec34_ind_f16 = if load_sec34 {
            let sec34_raw = read_checked_section(
                &mut file,
                file_len,
                &header.sections[SEC_GEMME_IND_34],
                "evo_gemme_ind_f16",
            )?;
            Some(bytes_to_u16_vec(&sec34_raw)?)
        } else {
            None
        };

        Ok(Self {
            header,
            num_tier_res,
            records,
            acc_offsets,
            acc_bytes,
            aa_u8,
            sec35_b4_f16,
            sec34_ind_f16,
        })
    }

    fn accession(&self, rec_idx: usize) -> Result<&str> {
        let start = self.acc_offsets[rec_idx] as usize;
        let end = self.acc_offsets[rec_idx + 1] as usize;
        let slice = self
            .acc_bytes
            .get(start..end)
            .context("Parent shard accession offsets out of bounds")?;
        std::str::from_utf8(slice).context("Parent shard accession is not valid UTF-8")
    }

    fn aa_slice(&self, rec: &RawVepRecordV4) -> Result<&[u8]> {
        let start = usize::try_from(rec.base.res_offset)?;
        let len = usize::from(rec.base.seq_len);
        self.aa_u8
            .get(start..start + len)
            .context("Parent shard aa_u8 slice out of bounds")
    }
}

fn read_checked_section(
    file: &mut File,
    file_len: u64,
    desc: &RawVepSectionDesc,
    name: &str,
) -> Result<Vec<u8>> {
    ensure!(
        desc.offset >= PVVSHD_V4_HEADER_BYTES as u64
            && desc.offset.is_multiple_of(PVVSHD_SECTION_ALIGN as u64)
            && desc
                .offset
                .checked_add(desc.byte_len)
                .is_some_and(|e| e <= file_len),
        "Section '{name}' out of bounds or unaligned (offset={}, len={}, file_len={file_len})",
        desc.offset,
        desc.byte_len
    );
    let len = usize::try_from(desc.byte_len)?;
    let mut buf = vec![0u8; len];
    if len > 0 {
        file.seek(SeekFrom::Start(desc.offset))?;
        file.read_exact(&mut buf)?;
    }
    let actual_crc = crc32c::crc32c(&buf);
    ensure!(
        actual_crc == desc.crc32c,
        "Section '{name}' CRC-32C mismatch: got {actual_crc:#010x}, expected {:#010x}",
        desc.crc32c
    );
    Ok(buf)
}

fn bytes_to_u32_vec(raw: &[u8]) -> Result<Vec<u32>> {
    ensure!(raw.len().is_multiple_of(4), "u32 section not 4B-aligned");
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect())
}

fn bytes_to_u16_vec(raw: &[u8]) -> Result<Vec<u16>> {
    ensure!(raw.len().is_multiple_of(2), "u16 section not 2B-aligned");
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect())
}

/// Reusable per-thread buffers for fast column-only MSA pool decoding and Boltzmann-LOO recomputation.
#[derive(Default)]
struct Gemme34Scratch {
    flat_msa: Vec<u8>,
    tier_msa: Vec<u8>,
    comp_hom_msa: Vec<u8>,
    col_buf: Vec<u8>,
    proj_buf: Vec<u8>,
}

/// Column-only rANS delta visitor skipping insertion metadata while decoding bit-exact centroid columns.
struct ColOnlyDeltaVisitor<'a> {
    out_cols: &'a mut [u8],
    c_len: usize,
}

impl DeltaOpVisitor for ColOnlyDeltaVisitor<'_> {
    #[inline]
    fn on_header(
        &mut self,
        start_pos: usize,
        _op_count: usize,
        c_len: usize,
    ) -> Result<ControlFlow<()>> {
        let fill_end = start_pos.min(c_len);
        self.out_cols[..fill_end].fill(CENTROID_GAP_BYTE);
        Ok(ControlFlow::Continue(()))
    }

    #[inline]
    fn on_match(&mut self, c_pos: usize, run_len: usize, centroid: &[Residue]) -> Result<()> {
        let end = c_pos.saturating_add(run_len);
        let slice = centroid
            .get(c_pos..end)
            .ok_or_else(|| anyhow::anyhow!("Match out of bounds"))?;
        self.out_cols[c_pos..end].copy_from_slice(pvault_core::simd::residue_slice_as_u8(slice));
        Ok(())
    }

    #[inline]
    fn on_sub_step(&mut self, col: usize, ref_aa: Residue, rank: SubRank) -> Result<()> {
        if col < self.c_len {
            self.out_cols[col] = decode_sub_rank(ref_aa, rank).as_u8();
        }
        Ok(())
    }

    #[inline]
    fn on_ins_start(&mut self, _c_pos: usize, _run_len: usize) -> Result<()> {
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, _ins_aa: Residue) -> Result<()> {
        Ok(())
    }

    #[inline]
    fn on_del(&mut self, c_pos: usize, run_len: usize, c_len: usize) -> Result<()> {
        let end = c_pos.saturating_add(run_len);
        ensure!(end <= c_len, "Delete out of bounds");
        self.out_cols[c_pos..end].fill(CENTROID_GAP_BYTE);
        Ok(())
    }

    #[inline]
    fn on_finish(&mut self, final_c_pos: usize, _c_len: usize) -> Result<()> {
        if final_c_pos < self.c_len {
            self.out_cols[final_c_pos..self.c_len].fill(CENTROID_GAP_BYTE);
        }
        Ok(())
    }
}

fn decode_delta_record_cols_only(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    out_cols: &mut [u8],
) -> Result<()> {
    let frame = MemberFrameView::parse_unbounded(record)?;
    let c_len = ctx.centroid.len();
    let mut visitor = ColOnlyDeltaVisitor {
        out_cols: &mut out_cols[..c_len],
        c_len,
    };
    drive_rans_delta_visitor(ctx, frame.core_delta, &mut visitor)
}

fn append_cluster_rows_col_only<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor: &[Residue],
    cluster_id: ClusterId,
    skip_seq_id: Option<SeqId>,
    quota: usize,
    scratch: &mut Gemme34Scratch,
) {
    let l_cols = anchor.len();
    if l_cols == 0 || quota == 0 || (scratch.flat_msa.len() / l_cols) >= MAX_POOL_ROWS_V4 {
        return;
    }
    let view = reader.index_view();
    let Some(meta) = view.cluster_meta(cluster_id) else {
        return;
    };
    let Ok(profile) = reader.unpack_centroid_profile(cluster_id) else {
        return;
    };
    let c_len = profile.residues.len();
    if c_len == 0 {
        return;
    }
    let c_to_q = build_centroid_to_anchor_map(anchor, &profile.residues);
    let sampled_ids = stride_sample_member_ids(&meta, skip_seq_id, quota);
    if sampled_ids.is_empty() {
        return;
    }
    let block_bytes = if meta.member_count > 1 {
        let Some(extent) = meta.delta_extent() else {
            return;
        };
        let Ok(bytes) = reader.storage().fetch_extent(extent) else {
            return;
        };
        bytes
    } else {
        bytes::Bytes::new()
    };

    let centroid_u8 = pvault_core::simd::residue_slice_as_u8(&profile.residues);
    scratch.col_buf.resize(c_len, CENTROID_GAP_BYTE);
    scratch.proj_buf.resize(l_cols, FLAT_MSA_GAP_BYTE);

    let decode_ctx = ClusterColDecodeCtx {
        reader,
        cluster_id,
        meta: &meta,
        centroid_residues: &profile.residues,
        entropy_bins: &profile.entropy_bins,
        centroid_u8,
        block_bytes: &block_bytes,
        c_to_q: &c_to_q,
        l_cols,
    };
    for raw_id in sampled_ids {
        if (scratch.flat_msa.len() / l_cols) >= MAX_POOL_ROWS_V4 {
            break;
        }
        decode_and_project_col_only_member(&decode_ctx, raw_id, scratch);
    }
}

struct ClusterColDecodeCtx<'a, S: VaultStorage> {
    reader: &'a VaultReader<S>,
    cluster_id: ClusterId,
    meta: &'a RawClusterMeta,
    centroid_residues: &'a [Residue],
    entropy_bins: &'a [pvault_core::types::EntropyBin],
    centroid_u8: &'a [u8],
    block_bytes: &'a [u8],
    c_to_q: &'a [Option<ConstructPos0>],
    l_cols: usize,
}

fn decode_and_project_col_only_member<S: VaultStorage>(
    dctx: &ClusterColDecodeCtx<'_, S>,
    raw_id: u32,
    scratch: &mut Gemme34Scratch,
) {
    let c_len = dctx.centroid_residues.len();
    let Some(seq_id) = SeqId::new(raw_id) else {
        return;
    };
    let view = dctx.reader.index_view();
    let Some((entry, role)) = view.resolve_cluster_member(dctx.cluster_id, dctx.meta, seq_id)
    else {
        return;
    };
    let ok = match role {
        ClusterMemberRole::Centroid => {
            scratch.col_buf[..c_len].copy_from_slice(dctx.centroid_u8);
            true
        }
        ClusterMemberRole::DeltaRecord { .. } => {
            if let Some(rec) = role.slice_from_block(dctx.block_bytes) {
                let ctx = DeltaDecodeContext {
                    tables: &view.header().global_rans_cdfs,
                    luts: dctx.reader.decode_luts(),
                    centroid: dctx.centroid_residues,
                    col_entropy_bins: dctx.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                decode_delta_record_cols_only(&ctx, rec, &mut scratch.col_buf).is_ok()
            } else {
                false
            }
        }
    };
    if !ok {
        return;
    }

    scratch.proj_buf[..dctx.l_cols].fill(FLAT_MSA_GAP_BYTE);
    let mut has_canonical = false;
    for (c_col, &q_col) in dctx.c_to_q.iter().enumerate().take(c_len) {
        let Some(q0) = q_col else {
            continue;
        };
        let aa = scratch.col_buf[c_col];
        if aa < 20 {
            scratch.proj_buf[q0.as_usize()] = aa;
            has_canonical = true;
        }
    }
    if has_canonical {
        scratch
            .flat_msa
            .extend_from_slice(&scratch.proj_buf[..dctx.l_cols]);
    }
}

struct ResolvedMsaProvenance {
    anchor_seq: Vec<Residue>,
    u30_cid: Option<u32>,
    u30_seq_id: Option<SeqId>,
    pfam_cid: Option<u32>,
}

fn residues_from_aa_u8(aa_u8: &[u8]) -> Vec<Residue> {
    aa_u8
        .iter()
        .map(|&b| {
            if b < 20 {
                Residue::from_u8(b).unwrap_or(Residue::X)
            } else {
                Residue::X
            }
        })
        .collect()
}

fn anchor_matches_aa_u8(anchor: &[Residue], aa_u8: &[u8]) -> bool {
    if anchor.len() != aa_u8.len() {
        return false;
    }
    anchor.iter().zip(aa_u8.iter()).all(|(&r, &b)| {
        let expected = if r.as_usize() < 20 {
            u8::try_from(r.as_usize()).unwrap_or(20)
        } else {
            20
        };
        expected == b
    })
}

fn resolve_p3d_chain_for_train_record(
    acc: &str,
    rec: &RawVepRecordV4,
    stratum: VepCorpusStratum,
    p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
) -> Result<P3dChainId> {
    let view = p3d_reader.index_view();
    let chains = view.chains();
    let soa = view.soa_3d();
    let expected_src = match stratum {
        VepCorpusStratum::Pdb100 => StructureSource::WwPdb,
        VepCorpusStratum::AfdbSwissProt => StructureSource::AfdbSwissProt,
        VepCorpusStratum::MsaOnly => bail!("resolve_p3d_chain_for_train_record called for MsaOnly"),
    };
    let matches_chain = |cid: P3dChainId| -> bool {
        let idx = cid.get() as usize;
        chains.get(idx).is_some_and(|e| {
            e.seq_hash64 == rec.base.seq_hash64
                && e.span_len == rec.base.seq_len
                && soa.source(idx) == Some(expected_src)
        })
    };

    if let Some(sid) = p3d_reader.metadata().lookup_accession(acc)
        && let Some(cid) = P3dChainId::new(sid.get())
        && matches_chain(cid)
    {
        return Ok(cid);
    }
    if let Some(sh) = SeqHash64::from_raw(rec.base.seq_hash64) {
        for cid in p3d_reader.resolve_join(CrossTableJoinKey::BySeqHash(sh)) {
            if matches_chain(cid)
                && let Some(sid) = SeqId::new(cid.get())
                && p3d_reader
                    .metadata()
                    .get_accession(sid)
                    .is_ok_and(|cand_acc| cand_acc == acc)
            {
                return Ok(cid);
            }
        }
    }
    // Fallback if seq_hash64 differed due to non-canonical residue handling: accept exact accession + len + source.
    if let Some(sid) = p3d_reader.metadata().lookup_accession(acc)
        && let Some(cid) = P3dChainId::new(sid.get())
    {
        let idx = cid.get() as usize;
        if chains.get(idx).is_some_and(|e| {
            e.span_len == rec.base.seq_len && soa.source(idx) == Some(expected_src)
        }) {
            return Ok(cid);
        }
    }
    bail!(
        "Failed to resolve structures.p3d chain for {stratum:?} record '{acc}' (len={}, seq_hash64={})",
        rec.base.seq_len,
        rec.base.seq_hash64
    )
}

/// Exact single-record replay of `candidate_select::probe_pfam_pdom_fallback`.
fn probe_pfam_pdom_fallback_single(
    pfam_reader: &VaultReader<LocalMmapStorage>,
    pdom_view: Option<&DomainSidecarView<'_>>,
    cid_to_fam: &[u32],
    uniprot_stem: &str,
    seq_len: u16,
) -> Option<u32> {
    let pfam_view = pfam_reader.index_view();
    let stem_limit = NonZeroU32::new(8)?;
    let mut seed_sids: Vec<SeqId> = Vec::new();
    if let Some(exact) = pfam_reader.metadata().lookup_accession(uniprot_stem) {
        seed_sids.push(exact);
    } else {
        for (sid, _) in pfam_reader
            .metadata()
            .lookup_accession_stem_fast(uniprot_stem, stem_limit)
        {
            seed_sids.push(sid);
        }
    }
    if seed_sids.is_empty() {
        return None;
    }

    let mut best: (u16, u32, Option<u32>) = (0, 0, None);
    let mut found_via_pdom = false;
    if let Some(dv) = pdom_view {
        for &seed_sid in &seed_sids {
            let Some(prot_id) = dv.protein_id_for_seq(seed_sid) else {
                continue;
            };
            for locus in dv.protein_loci(prot_id) {
                let rep_cid = SeqId::new(locus.rep_seq_id)
                    .and_then(|sid| pfam_view.cluster_id_for_seq(sid))
                    .map(ClusterId::get);
                let fam = FamilyId::new(locus.family_id)
                    .and_then(|fid| pfam_reader.metadata().family_name(fid))
                    .and_then(extract_pfam_fam_from_vault_acc)
                    .or_else(|| rep_cid.and_then(|rc| cid_to_fam.get(rc as usize).copied()))
                    .unwrap_or(0);
                if fam == 0 {
                    continue;
                }
                let span_len = locus
                    .canonical_end_1based
                    .saturating_sub(locus.canonical_start_1based)
                    .saturating_add(1);
                if span_len > best.0 || (span_len == best.0 && (best.1 == 0 || fam < best.1)) {
                    best = (span_len, fam, rep_cid);
                }
                found_via_pdom = true;
            }
            if found_via_pdom {
                break;
            }
        }
    }
    if !found_via_pdom {
        for &seed_sid in &seed_sids {
            let Some(pfam_cid) = pfam_view.cluster_id_for_seq(seed_sid) else {
                continue;
            };
            let fam = cid_to_fam
                .get(pfam_cid.get() as usize)
                .copied()
                .unwrap_or(0);
            if fam != 0
                && (seq_len > best.0 || (seq_len == best.0 && (best.1 == 0 || fam < best.1)))
            {
                best = (seq_len, fam, Some(pfam_cid.get()));
            }
        }
    }
    best.2
}

fn lookup_u30_seq_id_by_ac(
    u30_reader: &VaultReader<LocalMmapStorage>,
    ac: &str,
    expected_u30_cid: u32,
) -> Option<SeqId> {
    let u30_view = u30_reader.index_view();
    if let Some(sid) = u30_reader.metadata().lookup_accession(ac)
        && u30_view.cluster_id_for_seq(sid).map(ClusterId::get) == Some(expected_u30_cid)
    {
        return Some(sid);
    }
    let lim = NonZeroU32::new(8)?;
    u30_reader
        .metadata()
        .lookup_accession_stem(ac, lim)
        .into_iter()
        .map(|(sid, _)| sid)
        .find(|&sid| u30_view.cluster_id_for_seq(sid).map(ClusterId::get) == Some(expected_u30_cid))
}

fn resolve_target_record_provenance(
    acc: &str,
    rec: &RawVepRecordV4,
    aa_u8: &[u8],
    rep: &TargetResolutionReport,
    uniprot_ac_hint: Option<&str>,
    vaults: &SidecarVaults,
) -> Result<ResolvedMsaProvenance> {
    let anchor_seq = residues_from_aa_u8(aa_u8);
    let u30_cid = (rec.base.u30_cid != UNMAPPED_CLUSTER_ID).then_some(rec.base.u30_cid);
    let anchor_cid = rep.p3d_acc.as_deref().and_then(|p3d_acc| {
        vaults
            .p3d_reader
            .metadata()
            .lookup_accession(p3d_acc)
            .and_then(|sid| P3dChainId::new(sid.get()))
            .or_else(|| {
                vaults
                    .p3d_reader
                    .resolve_primary_chain_id_for_selector(p3d_acc)
            })
    });

    let u30_seq_id = match rep.resolution_path_msa.as_str() {
        "u30_p3djoin" => anchor_cid.and_then(|cid| vaults.u30_join.seq_id_for_chain(cid)),
        "u30_swar_search" | "none" => None,
        "u30_acc_exact" | "u30_acc_stem" => {
            if let Some(ucid) = u30_cid {
                let by_hint = uniprot_ac_hint
                    .and_then(|ac| lookup_u30_seq_id_by_ac(&vaults.u30_reader, ac, ucid));
                if by_hint.is_some() {
                    by_hint
                } else {
                    let is_afdb = rec.base.modality == StructureModality::AlphaFold as u8;
                    anchor_cid
                        .and_then(|cid| resolve_p3d_uniprot_stem(&vaults.p3d_reader, cid, is_afdb))
                        .and_then(|stem| lookup_u30_seq_id_by_ac(&vaults.u30_reader, &stem, ucid))
                }
            } else {
                None
            }
        }
        other => {
            bail!("Unsupported resolution_path_msa '{other}' in targets_report.json for '{acc}'")
        }
    };

    Ok(ResolvedMsaProvenance {
        anchor_seq,
        u30_cid,
        u30_seq_id,
        pfam_cid: rep.pfam_cid,
    })
}

fn resolve_train_pfam_cid(
    acc: &str,
    rec: &RawVepRecordV4,
    stratum: VepCorpusStratum,
    msa_source: MsaSourceKind,
    anchor_cid: Option<P3dChainId>,
    vaults: &SidecarVaults,
) -> Result<Option<u32>> {
    if !matches!(
        msa_source,
        MsaSourceKind::PfamA | MsaSourceKind::UniRef30PlusPfamA
    ) {
        return Ok(None);
    }
    let from_join = anchor_cid
        .and_then(|cid| vaults.p3d_chain_best_pfam.get(cid.get() as usize).copied())
        .filter(|hit| hit.fam_id != 0)
        .map(|hit| hit.pfam_cid);
    let resolved = if from_join.is_some() {
        from_join
    } else {
        let uniprot_stem =
            match stratum {
                VepCorpusStratum::Pdb100 => anchor_cid
                    .and_then(|cid| resolve_p3d_uniprot_stem(&vaults.p3d_reader, cid, false)),
                VepCorpusStratum::AfdbSwissProt => anchor_cid
                    .and_then(|cid| resolve_p3d_uniprot_stem(&vaults.p3d_reader, cid, true)),
                VepCorpusStratum::MsaOnly => normalize_uniprot_ac_for_exclusion(acc),
            };
        uniprot_stem.as_deref().and_then(|stem| {
            probe_pfam_pdom_fallback_single(
                &vaults.pfam_reader,
                vaults.pfam_reader.domain_sidecar().as_ref(),
                &vaults.pfam_cid_to_fam,
                stem,
                rec.base.seq_len,
            )
        })
    };
    let pfam_cid = resolved.with_context(|| {
        format!(
            "Failed to recover pfam_cid for {msa_source:?} {stratum:?} record '{acc}' (pfam_fam_id={})",
            rec.base.pfam_fam_id
        )
    })?;
    Ok(Some(pfam_cid))
}

fn resolve_train_record_provenance(
    acc: &str,
    rec: &RawVepRecordV4,
    aa_u8: &[u8],
    stratum: VepCorpusStratum,
    msa_source: MsaSourceKind,
    vaults: &SidecarVaults,
) -> Result<ResolvedMsaProvenance> {
    let u30_cid = (rec.base.u30_cid != UNMAPPED_CLUSTER_ID).then_some(rec.base.u30_cid);
    let u30_view = vaults.u30_reader.index_view();

    let (anchor_cid, u30_seq_id, anchor_seq) = match stratum {
        VepCorpusStratum::Pdb100 | VepCorpusStratum::AfdbSwissProt => {
            let cid = resolve_p3d_chain_for_train_record(acc, rec, stratum, &vaults.p3d_reader)?;
            let seq_id = if let Some(expected_ucid) = u30_cid {
                let sid = vaults.u30_join.seq_id_for_chain(cid).with_context(|| {
                    format!(
                        "Missing UniRef30 .p3djoin entry for {stratum:?} '{acc}' (cid={}, expected u30_cid={expected_ucid})",
                        cid.get()
                    )
                })?;
                let actual_ucid = u30_view.cluster_id_for_seq(sid).map(ClusterId::get);
                ensure!(
                    actual_ucid == Some(expected_ucid),
                    "UniRef30 cluster mismatch for '{acc}': p3djoin seq_id={} -> {:?}, shard u30_cid={expected_ucid}",
                    sid.get(),
                    actual_ucid
                );
                Some(sid)
            } else {
                None
            };
            let decoded = vaults
                .p3d_reader
                .unpack_chain_residues(cid)
                .ok()
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    vaults
                        .p3d_reader
                        .load_chain(cid)
                        .ok()
                        .map(|ch| ch.residues)
                        .filter(|s| !s.is_empty())
                });
            let anchor_seq = match decoded {
                Some(seq) if anchor_matches_aa_u8(&seq, aa_u8) => seq,
                _ => residues_from_aa_u8(aa_u8),
            };
            (Some(cid), seq_id, anchor_seq)
        }
        VepCorpusStratum::MsaOnly => {
            let ucid_raw = u30_cid.with_context(|| {
                format!("MsaOnly record '{acc}' has UNMAPPED u30_cid despite MSA presence")
            })?;
            let cid = ClusterId::new(ucid_raw)
                .with_context(|| format!("Invalid u30_cid {ucid_raw} for MsaOnly '{acc}'"))?;
            let meta = u30_view.cluster_meta(cid).with_context(|| {
                format!("Missing UniRef30 cluster_meta for u30_cid={ucid_raw} ('{acc}')")
            })?;
            let cent_sid = SeqId::new(meta.first_seq_id).with_context(|| {
                format!(
                    "Invalid first_seq_id {} for u30_cid={ucid_raw} ('{acc}')",
                    meta.first_seq_id
                )
            })?;
            let decoded = vaults.u30_reader.decode_sequence(cent_sid).ok();
            let anchor_seq = match decoded {
                Some(seq) if anchor_matches_aa_u8(&seq, aa_u8) => seq,
                _ => residues_from_aa_u8(aa_u8),
            };
            (None, Some(cent_sid), anchor_seq)
        }
    };

    let pfam_cid = resolve_train_pfam_cid(acc, rec, stratum, msa_source, anchor_cid, vaults)?;

    Ok(ResolvedMsaProvenance {
        anchor_seq,
        u30_cid,
        u30_seq_id,
        pfam_cid,
    })
}

fn encode_aa20_potentials_f16(src: &[[f32; NUM_AA_CHANNELS]], l_cols: usize) -> Vec<u16> {
    let mut out = vec![0u16; l_cols * NUM_AA_CHANNELS];
    if src.len() != l_cols {
        return out;
    }
    for (c, row) in src.iter().enumerate() {
        let base = c * NUM_AA_CHANNELS;
        for (a, &v) in row.iter().enumerate() {
            out[base + a] = f32_to_f16_bits(if v.is_finite() { v } else { 0.0 });
        }
    }
    out
}

/// Computes the maximum intra-`LW-I-7` class spread (`max - min` in decoded `f32`) across all
/// non-zero residue columns of a `[L * 20]` `f16` `#34` potential tensor.
#[must_use]
pub fn compute_max_intra_lw7_spread_f16(ind34_f16: &[u16], l_cols: usize) -> f32 {
    let mut max_spread = 0.0f32;
    for c in 0..l_cols {
        let base = c * NUM_AA_CHANNELS;
        let Some(row) = ind34_f16.get(base..base + NUM_AA_CHANNELS) else {
            break;
        };
        if row.iter().all(|&b| b.trailing_zeros() >= 15) {
            continue;
        }
        let mut cls_min = [f32::INFINITY; LW7_CLASS_COUNT];
        let mut cls_max = [f32::NEG_INFINITY; LW7_CLASS_COUNT];
        for (a, &bits) in row.iter().enumerate() {
            let Some(cls) = lw7_class_for_aa(a) else {
                continue;
            };
            let v = f16_bits_to_f32(bits);
            if v < cls_min[cls] {
                cls_min[cls] = v;
            }
            if v > cls_max[cls] {
                cls_max[cls] = v;
            }
        }
        for cls in 0..LW7_CLASS_COUNT {
            if cls_min[cls].is_finite() && cls_max[cls].is_finite() {
                let spread = cls_max[cls] - cls_min[cls];
                if spread > max_spread {
                    max_spread = spread;
                }
            }
        }
    }
    max_spread
}

fn count_f16_bit_mismatches(recon: &[u16], expected: &[u16]) -> (u64, Option<(usize, u16, u16)>) {
    let mut count = 0u64;
    let mut first = None;
    for (idx, (&r, &e)) in recon.iter().zip(expected.iter()).enumerate() {
        if r != e {
            if first.is_none() {
                first = Some((idx, r, e));
            }
            count += 1;
        }
    }
    (count, first)
}

struct ReconstructedRecordTierPayload {
    evo_tier_res_offset: usize,
    tier_res_count: usize,
    ind34_f16: Vec<u16>,
    max_intra_lw7_spread: f32,
}

fn format_first_f16_mismatch(first: Option<(usize, u16, u16)>) -> String {
    first.map_or_else(String::new, |(idx, r, e)| {
        let col = idx / NUM_AA_CHANNELS;
        let aa = idx % NUM_AA_CHANNELS;
        format!(
            " first@(col={col}, aa={aa}): recon={r:#06x} ({:.6}) vs shard={e:#06x} ({:.6})",
            f16_bits_to_f32(r),
            f16_bits_to_f32(e)
        )
    })
}

fn assemble_raw_v4_pool_col_only(
    acc: &str,
    msa_source: MsaSourceKind,
    prov: &ResolvedMsaProvenance,
    vaults: &SidecarVaults,
    scratch: &mut Gemme34Scratch,
) -> Result<usize> {
    let l_cols = prov.anchor_seq.len();
    scratch.flat_msa.clear();
    for &r in &prov.anchor_seq {
        let idx = r.as_usize();
        scratch.flat_msa.push(if idx < 20 {
            u8::try_from(idx).unwrap_or(FLAT_MSA_GAP_BYTE)
        } else {
            FLAT_MSA_GAP_BYTE
        });
    }
    if matches!(
        msa_source,
        MsaSourceKind::UniRef30 | MsaSourceKind::UniRef30PlusPfamA
    ) {
        let ucid_raw = prov
            .u30_cid
            .with_context(|| format!("Record '{acc}' ({msa_source:?}) missing u30_cid"))?;
        let ucid = ClusterId::new(ucid_raw)
            .with_context(|| format!("Invalid u30_cid={ucid_raw} for '{acc}'"))?;
        append_cluster_rows_col_only(
            &vaults.u30_reader,
            &prov.anchor_seq,
            ucid,
            prov.u30_seq_id,
            MAX_POOL_ROWS_V4 - 1,
            scratch,
        );
    }
    if matches!(
        msa_source,
        MsaSourceKind::PfamA | MsaSourceKind::UniRef30PlusPfamA
    ) {
        let pcid_raw = prov
            .pfam_cid
            .with_context(|| format!("Record '{acc}' ({msa_source:?}) missing pfam_cid"))?;
        let pcid = ClusterId::new(pcid_raw)
            .with_context(|| format!("Invalid pfam_cid={pcid_raw} for '{acc}'"))?;
        let cur_rows = scratch.flat_msa.len() / l_cols;
        append_cluster_rows_col_only(
            &vaults.pfam_reader,
            &prov.anchor_seq,
            pcid,
            None,
            MAX_POOL_ROWS_V4.saturating_sub(cur_rows),
            scratch,
        );
    }
    Ok(scratch.flat_msa.len() / l_cols)
}

struct TierVerifyCtx<'a> {
    acc: &'a str,
    stratum: VepCorpusStratum,
    msa_source: MsaSourceKind,
    prov: &'a ResolvedMsaProvenance,
    shard: &'a LoadedParentShard,
    evo_tier_res_offset: usize,
    n_rows: usize,
    dt: usize,
    verify_against_sec34: bool,
}

fn reconstruct_and_verify_one_tier(
    dt_idx: usize,
    tier_n: usize,
    ctx: &TierVerifyCtx<'_>,
    hh_strategy: MsaPoolingStrategy,
    scratch: &mut Gemme34Scratch,
) -> Result<(Vec<u16>, f32)> {
    let l_cols = ctx.prov.anchor_seq.len();
    let n_raw_hom = tier_n - 1;
    let raw_hom_msa = &scratch.tier_msa[l_cols..tier_n * l_cols];
    let (comp_hom_msa, n_comp_hom): (&[u8], usize) = if n_raw_hom <= V4_COMPRESSED_MAX_HOMOLOGS {
        (raw_hom_msa, n_raw_hom)
    } else {
        let selected =
            hhfilter_diff_tile_balanced_select(raw_hom_msa, n_raw_hom, l_cols, hh_strategy);
        scratch.comp_hom_msa.clear();
        scratch.comp_hom_msa.reserve(selected.len() * l_cols);
        for &hr in &selected {
            scratch
                .comp_hom_msa
                .extend_from_slice(&raw_hom_msa[hr * l_cols..(hr + 1) * l_cols]);
        }
        (&scratch.comp_hom_msa, selected.len())
    };
    ensure!(
        n_comp_hom > 0,
        "Empty compressed homolog pool for '{}' tier {dt_idx}",
        ctx.acc
    );

    let ekeberg = compute_ekeberg_weights_and_neff(comp_hom_msa, n_comp_hom, l_cols);
    let boltz_opt = compute_boltzmann_loo_from_homologs(
        &ctx.prov.anchor_seq,
        comp_hom_msa,
        &ekeberg.weights,
        n_comp_hom,
        BoltzmannLooParams {
            distance_scope: GemmeDistanceScope::AlignedDomainColumns,
            wt_gamma0: 0.0,
        },
    );
    let (recon_b4_f16, recon_ind34_f16) = if let Some(b) = boltz_opt {
        (
            encode_aa20_potentials_f16(&b.phi_b4, l_cols),
            encode_aa20_potentials_f16(&b.e_ind_wtfree, l_cols),
        )
    } else {
        let z = vec![0u16; l_cols * NUM_AA_CHANNELS];
        (z.clone(), z)
    };

    let elem_start = (ctx.evo_tier_res_offset + dt_idx * l_cols) * NUM_AA_CHANNELS;
    let elem_end = elem_start + l_cols * NUM_AA_CHANNELS;
    let expected_b4 = ctx
        .shard
        .sec35_b4_f16
        .get(elem_start..elem_end)
        .with_context(|| format!("sec[35] out of bounds for '{}' tier {dt_idx}", ctx.acc))?;
    let (b4_mismatches, b4_first) = count_f16_bit_mismatches(&recon_b4_f16, expected_b4);
    if b4_mismatches > 0 {
        let detail = format_first_f16_mismatch(b4_first);
        bail!(
            "FAIL-CLOSED sec[35] (evo_boltz_loo_b4_f16) bit-exact mismatch on '{}' ({:?}, {:?}, tier={dt_idx}/{}, n_rows={}, u30_cid={:?}, u30_seq_id={:?}, pfam_cid={:?}): {b4_mismatches} mismatched u16 elements{detail}",
            ctx.acc,
            ctx.stratum,
            ctx.msa_source,
            ctx.dt,
            ctx.n_rows,
            ctx.prov.u30_cid,
            ctx.prov.u30_seq_id.map(SeqId::get),
            ctx.prov.pfam_cid
        );
    }

    if ctx.verify_against_sec34 {
        let sec34_all = ctx
            .shard
            .sec34_ind_f16
            .as_deref()
            .context("--verify-against-shard-sec34 enabled but sec[34] was not loaded")?;
        let expected_ind34 = sec34_all
            .get(elem_start..elem_end)
            .with_context(|| format!("sec[34] out of bounds for '{}' tier {dt_idx}", ctx.acc))?;
        let (ind_mismatches, ind_first) =
            count_f16_bit_mismatches(&recon_ind34_f16, expected_ind34);
        if ind_mismatches > 0 {
            let detail = format_first_f16_mismatch(ind_first);
            bail!(
                "FAIL-CLOSED sec[34] (evo_gemme_ind_f16) bit-exact mismatch on '{}' (tier={dt_idx}/{}): {ind_mismatches} mismatched u16 elements{detail}",
                ctx.acc,
                ctx.dt
            );
        }
    }

    let tier_spread = compute_max_intra_lw7_spread_f16(&recon_ind34_f16, l_cols);
    ensure!(
        tier_spread <= MAX_INTRA_LW7_SPREAD,
        "FAIL-CLOSED pure LW-I-7 spread violation on '{}' tier {dt_idx}: max_intra_lw7_spread={tier_spread:.6} > {MAX_INTRA_LW7_SPREAD}",
        ctx.acc
    );
    Ok((recon_ind34_f16, tier_spread))
}

fn reconstruct_one_msa_record(
    rec_idx: usize,
    shard: &LoadedParentShard,
    vaults: &SidecarVaults,
    target_hints: &TargetAuxHints,
    verify_against_sec34: bool,
    scratch: &mut Gemme34Scratch,
) -> Result<Option<ReconstructedRecordTierPayload>> {
    let rec = &shard.records[rec_idx];
    let acc = shard.accession(rec_idx)?;
    let msa_source = MsaSourceKind::from_u8(rec.base.msa_source)
        .with_context(|| format!("Invalid msa_source={} for '{acc}'", rec.base.msa_source))?;
    if msa_source == MsaSourceKind::None {
        ensure!(
            rec.evo_tier_res_offset == NO_OFFSET && rec.base.num_distinct_tiers == 0,
            "Record '{acc}' has msa_source=None but non-empty evo_tier_res_offset={} dt={}",
            rec.evo_tier_res_offset,
            rec.base.num_distinct_tiers
        );
        return Ok(None);
    }

    let stratum = VepCorpusStratum::from_u8(rec.base.stratum)
        .with_context(|| format!("Invalid stratum={} for '{acc}'", rec.base.stratum))?;
    let aa_u8 = shard.aa_slice(rec)?;
    let l_cols = aa_u8.len();
    let prov = if let Some(rep) = target_hints.reports_by_acc.get(acc) {
        resolve_target_record_provenance(
            acc,
            rec,
            aa_u8,
            rep,
            target_hints.uniprot_ac_by_acc.get(acc).map(String::as_str),
            vaults,
        )?
    } else {
        resolve_train_record_provenance(acc, rec, aa_u8, stratum, msa_source, vaults)?
    };

    let n_rows = assemble_raw_v4_pool_col_only(acc, msa_source, &prov, vaults, scratch)?;
    ensure!(
        n_rows > 1 && n_rows == rec.base.msa_depth_full as usize,
        "Pool depth mismatch for '{acc}' ({stratum:?}, {msa_source:?}, u30_cid={:?}, u30_seq_id={:?}, pfam_cid={:?}): reconstructed n_rows={n_rows} != shard msa_depth_full={}",
        prov.u30_cid,
        prov.u30_seq_id.map(SeqId::get),
        prov.pfam_cid,
        rec.base.msa_depth_full
    );

    let pool_digest = compute_homolog_pool_digest(
        &scratch.flat_msa[l_cols..n_rows * l_cols],
        n_rows - 1,
        l_cols,
    );
    let perm = deterministic_homolog_permutation(n_rows, pool_digest);
    scratch.tier_msa.clear();
    scratch
        .tier_msa
        .extend_from_slice(&scratch.flat_msa[..l_cols]);
    for &src_r in &perm {
        scratch
            .tier_msa
            .extend_from_slice(&scratch.flat_msa[src_r * l_cols..(src_r + 1) * l_cols]);
    }

    let (distinct_counts, tier_dedup_map) = build_dedup_tier_schedule(n_rows, MAX_POOL_ROWS_V4);
    let dt = distinct_counts.len();
    ensure!(
        dt == usize::from(rec.base.num_distinct_tiers) && tier_dedup_map == rec.base.tier_dedup_map,
        "Tier schedule mismatch for '{acc}': recon dt={dt} map={tier_dedup_map:?} vs shard dt={} map={:?}",
        rec.base.num_distinct_tiers,
        rec.base.tier_dedup_map
    );

    let evo_tier_res_offset = usize::try_from(rec.evo_tier_res_offset)?;
    let tier_res_count = dt * l_cols;
    let mut ind34_all = Vec::with_capacity(tier_res_count * NUM_AA_CHANNELS);
    let mut max_spread = 0.0f32;
    let hh_strategy = MsaPoolingStrategy::HhfilterTileBalanced {
        max_id: Percentage::new(90).unwrap_or(Percentage::FULL),
        target_depth: NonZeroU16::new(u16::try_from(V4_COMPRESSED_MAX_HOMOLOGS).unwrap_or(511))
            .unwrap_or(NonZeroU16::MIN),
        tile_len: NonZeroU16::new(32).unwrap_or(NonZeroU16::MIN),
    };
    let verify_ctx = TierVerifyCtx {
        acc,
        stratum,
        msa_source,
        prov: &prov,
        shard,
        evo_tier_res_offset,
        n_rows,
        dt,
        verify_against_sec34,
    };

    for (dt_idx, &tier_n) in distinct_counts.iter().enumerate() {
        let (recon_ind34_f16, tier_spread) =
            reconstruct_and_verify_one_tier(dt_idx, tier_n, &verify_ctx, hh_strategy, scratch)?;
        if tier_spread > max_spread {
            max_spread = tier_spread;
        }
        ind34_all.extend_from_slice(&recon_ind34_f16);
    }

    Ok(Some(ReconstructedRecordTierPayload {
        evo_tier_res_offset,
        tier_res_count,
        ind34_f16: ind34_all,
        max_intra_lw7_spread: max_spread,
    }))
}

/// Atomically writes a `PVG34S01` sidecar file (`temp file + sync_all + rename + dir fsync`)
/// and verifies its header + CRC-32C before returning `(payload_crc32c, total_byte_len)`.
pub fn write_gemme34_sidecar_atomic(
    out_path: &Path,
    num_records: u32,
    num_tier_res: u64,
    parent_sec35_crc32c: u32,
    payload_f16: &[u16],
) -> Result<(u32, u64)> {
    let expected_u16_len = usize::try_from(
        num_tier_res
            .checked_mul(NUM_AA_CHANNELS as u64)
            .context("PVG34S01 element count overflow")?,
    )?;
    ensure!(
        payload_f16.len() == expected_u16_len,
        "PVG34S01 payload u16 len {} != expected {expected_u16_len}",
        payload_f16.len()
    );
    let mut payload_bytes = Vec::with_capacity(payload_f16.len() * 2);
    for &bits in payload_f16 {
        payload_bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let payload_crc32c = crc32c::crc32c(&payload_bytes);
    let hdr = RawGemme34SidecarHeader::new(
        num_records,
        num_tier_res,
        payload_crc32c,
        parent_sec35_crc32c,
    );
    let hdr_bytes = hdr.to_le_bytes();

    let parent_dir = out_path
        .parent()
        .context("PVG34S01 output path has no parent directory")?;
    fs::create_dir_all(parent_dir)
        .with_context(|| format!("Failed to create output directory {}", parent_dir.display()))?;
    let file_name = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .context("PVG34S01 output filename is not valid UTF-8")?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let tmp_path = parent_dir.join(format!(".tmp_{file_name}.{}.{nonce}", std::process::id()));

    let write_res: Result<()> = (|| {
        let f = File::create(&tmp_path)
            .with_context(|| format!("Failed to create temp sidecar {}", tmp_path.display()))?;
        let mut w = BufWriter::with_capacity(1024 * 1024, f);
        w.write_all(&hdr_bytes)?;
        w.write_all(&payload_bytes)?;
        w.flush()?;
        let inner = w
            .into_inner()
            .map_err(|e| anyhow::anyhow!("flush failed: {e}"))?;
        inner.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    fs::rename(&tmp_path, out_path).with_context(|| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "Failed to atomically rename {} -> {}",
            tmp_path.display(),
            out_path.display()
        )
    })?;
    sync_dir_strict(parent_dir)?;

    let total_bytes = (PVG34S01_HEADER_BYTES as u64) + (payload_bytes.len() as u64);
    Ok((payload_crc32c, total_bytes))
}

fn discover_input_shards(shards_dir: &Path, shard_filter: &[String]) -> Result<Vec<PathBuf>> {
    ensure!(
        shards_dir.is_dir(),
        "--shards-dir {} is not a directory",
        shards_dir.display()
    );
    let mut shards: Vec<PathBuf> = Vec::new();
    for entry_res in fs::read_dir(shards_dir)
        .with_context(|| format!("Failed to read --shards-dir {}", shards_dir.display()))?
    {
        let entry = entry_res?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        if path.extension().and_then(|s| s.to_str()) != Some("pvvshd") {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !shard_filter.is_empty() && !shard_filter.iter().any(|f| f == fname) {
            continue;
        }
        shards.push(path);
    }
    shards.sort();
    ensure!(
        !shards.is_empty(),
        "No matching *.pvvshd shards found in {} (filter={shard_filter:?})",
        shards_dir.display()
    );
    if !shard_filter.is_empty() {
        for wanted in shard_filter {
            ensure!(
                shards
                    .iter()
                    .any(|p| p.file_name().and_then(|s| s.to_str()) == Some(wanted.as_str())),
                "Requested --shard '{wanted}' not found in {}",
                shards_dir.display()
            );
        }
    }
    Ok(shards)
}

fn count_shard_strata_and_sources(records: &[RawVepRecordV4]) -> (u32, [u32; 4], [u32; 3]) {
    let mut msa_source_counts = [0u32; 4];
    let mut stratum_counts = [0u32; 3];
    let mut msa_records = 0u32;
    for rec in records {
        let ms = usize::from(rec.base.msa_source);
        if let Some(slot) = msa_source_counts.get_mut(ms) {
            *slot += 1;
        }
        if ms != MsaSourceKind::None as usize {
            msa_records += 1;
        }
        if let Some(st) = VepCorpusStratum::from_u8(rec.base.stratum) {
            stratum_counts[st.index()] += 1;
        }
    }
    (msa_records, msa_source_counts, stratum_counts)
}

fn assemble_verified_shard_payload(
    shard_filename: &str,
    num_tier_res: u64,
    per_record_res: Vec<Result<Option<ReconstructedRecordTierPayload>>>,
) -> Result<(Vec<u16>, f32)> {
    let total_tier_res_usize = usize::try_from(num_tier_res)?;
    let mut payload_f16 = vec![0u16; total_tier_res_usize * NUM_AA_CHANNELS];
    let mut covered = vec![false; total_tier_res_usize];
    let mut max_spread = 0.0f32;

    for res in per_record_res {
        let Some(item) = res? else {
            continue;
        };
        let end_tr = item
            .evo_tier_res_offset
            .checked_add(item.tier_res_count)
            .context("evo_tier_res_offset overflow")?;
        ensure!(
            end_tr <= total_tier_res_usize,
            "Reconstructed tier_res span [{}..{end_tr}) exceeds shard num_tier_res={total_tier_res_usize}",
            item.evo_tier_res_offset
        );
        for slot in &mut covered[item.evo_tier_res_offset..end_tr] {
            ensure!(
                !*slot,
                "Overlapping evo_tier_res_offset span detected in shard {shard_filename}"
            );
            *slot = true;
        }
        let dst_start = item.evo_tier_res_offset * NUM_AA_CHANNELS;
        let dst_end = end_tr * NUM_AA_CHANNELS;
        payload_f16[dst_start..dst_end].copy_from_slice(&item.ind34_f16);
        if item.max_intra_lw7_spread > max_spread {
            max_spread = item.max_intra_lw7_spread;
        }
    }
    ensure!(
        covered.iter().all(|&c| c),
        "Shard {shard_filename} has uncovered tier_res slots in [0..{total_tier_res_usize})"
    );
    Ok((payload_f16, max_spread))
}

fn process_one_shard(
    shard_path: &Path,
    cfg: &Gemme34SidecarConfig<'_>,
    vaults: &SidecarVaults,
    target_hints: &TargetAuxHints,
    pool: &rayon::ThreadPool,
) -> Result<Gemme34ShardReport> {
    let t0 = Instant::now();
    let shard_filename = shard_path
        .file_name()
        .and_then(|s| s.to_str())
        .context("Shard filename not valid UTF-8")?
        .to_owned();
    let shard_stem = shard_path
        .file_stem()
        .and_then(|s| s.to_str())
        .context("Shard file stem not valid UTF-8")?;
    let sidecar_filename = format!("{shard_stem}.gemme34");
    let out_path = cfg.out_dir.join(&sidecar_filename);

    let shard = LoadedParentShard::open(shard_path, cfg.verify_against_shard_sec34)?;
    let num_records = shard.header.num_records;
    let num_tier_res = shard.num_tier_res;
    let parent_sec35_crc32c = shard.header.sections[SEC_BOLTZ_B4_35].crc32c;
    let (msa_records, msa_source_counts, stratum_counts) =
        count_shard_strata_and_sources(&shard.records);

    if cfg.skip_existing && out_path.is_file() {
        let hdr = validate_gemme34_sidecar_file(
            &out_path,
            num_records,
            num_tier_res,
            parent_sec35_crc32c,
        )?;
        let byte_len = fs::metadata(&out_path)?.len();
        return Ok(Gemme34ShardReport {
            shard_filename,
            sidecar_filename,
            skipped_existing: true,
            num_records,
            msa_records,
            msa_source_counts,
            stratum_counts,
            num_tier_res,
            b4_mismatched_bits: 0,
            sec34_mismatched_bits: cfg.verify_against_shard_sec34.then_some(0),
            max_intra_lw7_spread: 0.0,
            payload_crc32c: hdr.payload_crc32c,
            parent_sec35_crc32c,
            byte_len,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        });
    }

    let n_rec = shard.records.len();
    let per_record_res: Vec<Result<Option<ReconstructedRecordTierPayload>>> = pool.install(|| {
        (0..n_rec)
            .into_par_iter()
            .map_init(Gemme34Scratch::default, |scratch, rec_idx| {
                reconstruct_one_msa_record(
                    rec_idx,
                    &shard,
                    vaults,
                    target_hints,
                    cfg.verify_against_shard_sec34,
                    scratch,
                )
            })
            .collect()
    });
    let (payload_f16, max_spread) =
        assemble_verified_shard_payload(&shard_filename, num_tier_res, per_record_res)?;

    let (payload_crc32c, byte_len) = write_gemme34_sidecar_atomic(
        &out_path,
        num_records,
        num_tier_res,
        parent_sec35_crc32c,
        &payload_f16,
    )?;
    let _hdr =
        validate_gemme34_sidecar_file(&out_path, num_records, num_tier_res, parent_sec35_crc32c)?;

    Ok(Gemme34ShardReport {
        shard_filename,
        sidecar_filename,
        skipped_existing: false,
        num_records,
        msa_records,
        msa_source_counts,
        stratum_counts,
        num_tier_res,
        b4_mismatched_bits: 0,
        sec34_mismatched_bits: cfg.verify_against_shard_sec34.then_some(0),
        max_intra_lw7_spread: max_spread,
        payload_crc32c,
        parent_sec35_crc32c,
        byte_len,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Runs the fail-closed bit-exact pure-`LW-I-7` `#34` (`PVG34S01`) companion sidecar pipeline
/// across all selected `PVVSHD04` shards in `--shards-dir`.
pub fn run_gemme34_sidecar_pipeline(
    cfg: &Gemme34SidecarConfig<'_>,
) -> Result<Gemme34SidecarRunReport> {
    let t_total = Instant::now();
    let threads = cfg.threads.max(1);
    let shard_paths = discover_input_shards(cfg.shards_dir, cfg.shard_filter)?;
    fs::create_dir_all(cfg.out_dir)
        .with_context(|| format!("Failed to create --out-dir {}", cfg.out_dir.display()))?;

    let target_hints = TargetAuxHints::load(cfg.shards_dir, cfg.targets_tsv)?;
    let vaults = SidecarVaults::open(cfg)?;

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("gemme34-{i}"))
        .build()
        .context("Failed to initialize Rayon worker pool")?;

    let mut shard_reports = Vec::with_capacity(shard_paths.len());
    let mut total_records = 0u64;
    let mut total_msa_records = 0u64;
    let mut total_tier_res = 0u64;
    let mut max_spread = 0.0f32;
    let mut msa_source_counts = [0u64; 4];
    let mut stratum_counts = [0u64; 3];
    let mut shards_skipped_existing = 0usize;

    for shard_path in &shard_paths {
        let rep = process_one_shard(shard_path, cfg, &vaults, &target_hints, &pool)?;
        if rep.skipped_existing {
            shards_skipped_existing += 1;
        }
        total_records += u64::from(rep.num_records);
        total_msa_records += u64::from(rep.msa_records);
        total_tier_res += rep.num_tier_res;
        if rep.max_intra_lw7_spread > max_spread {
            max_spread = rep.max_intra_lw7_spread;
        }
        for (dst, &src) in msa_source_counts
            .iter_mut()
            .zip(rep.msa_source_counts.iter())
        {
            *dst += u64::from(src);
        }
        for (dst, &src) in stratum_counts.iter_mut().zip(rep.stratum_counts.iter()) {
            *dst += u64::from(src);
        }
        shard_reports.push(rep);
    }

    let elapsed_secs = t_total.elapsed().as_secs_f64();
    let records_per_sec = if elapsed_secs > 0.0 {
        (total_records as f64) / elapsed_secs
    } else {
        0.0
    };
    let msa_records_per_sec = if elapsed_secs > 0.0 {
        (total_msa_records as f64) / elapsed_secs
    } else {
        0.0
    };

    Ok(Gemme34SidecarRunReport {
        shards_processed: shard_reports.len(),
        shards_skipped_existing,
        total_records,
        total_msa_records,
        total_tier_res,
        total_b4_mismatched_bits: 0,
        total_sec34_mismatched_bits: cfg.verify_against_shard_sec34.then_some(0),
        max_intra_lw7_spread: max_spread,
        msa_source_counts,
        stratum_counts,
        elapsed_secs,
        records_per_sec,
        msa_records_per_sec,
        peak_rss_mib: read_proc_vmhwm_mib(),
        anon_rss_mib: read_proc_rss_anon_mib(),
        threads_used: threads,
        shards: shard_reports,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pvg34s01_header_layout_and_roundtrip_validation() -> Result<()> {
        let num_records = 42u32;
        let num_tier_res = 128u64;
        let parent_sec35_crc32c = 0xDEAD_BEEFu32;
        let payload: Vec<u16> = (0..(usize::try_from(num_tier_res)? * NUM_AA_CHANNELS))
            .map(|i| f32_to_f16_bits(((i % 20) as f32) * 0.125 - 1.0))
            .collect();

        let dir = tempfile::tempdir()?;
        let out_path = dir.path().join("shard_000.gemme34");
        let (crc, total_bytes) = write_gemme34_sidecar_atomic(
            &out_path,
            num_records,
            num_tier_res,
            parent_sec35_crc32c,
            &payload,
        )?;
        assert_eq!(
            total_bytes,
            (PVG34S01_HEADER_BYTES as u64) + num_tier_res * (PVG34S01_TIER_RES_BYTES as u64)
        );

        let hdr = validate_gemme34_sidecar_file(
            &out_path,
            num_records,
            num_tier_res,
            parent_sec35_crc32c,
        )?;
        assert_eq!(hdr.magic, *b"PVG34S01");
        assert_eq!(hdr.version, 1);
        assert_eq!(hdr.num_records, num_records);
        assert_eq!(hdr.num_tier_res, num_tier_res);
        assert_eq!(hdr.payload_crc32c, crc);
        assert_eq!(hdr.parent_sec35_crc32c, parent_sec35_crc32c);
        assert_eq!(hdr.reserved, [0u8; 32]);
        Ok(())
    }

    #[test]
    fn pvg34s01_validation_rejects_corrupted_headers_and_payloads() -> Result<()> {
        let num_records = 42u32;
        let num_tier_res = 64u64;
        let parent_sec35_crc32c = 0xDEAD_BEEFu32;
        let payload: Vec<u16> = (0..(usize::try_from(num_tier_res)? * NUM_AA_CHANNELS))
            .map(|i| f32_to_f16_bits(((i % 20) as f32) * 0.125 - 1.0))
            .collect();
        let dir = tempfile::tempdir()?;
        let out_path = dir.path().join("shard_001.gemme34");
        let _ = write_gemme34_sidecar_atomic(
            &out_path,
            num_records,
            num_tier_res,
            parent_sec35_crc32c,
            &payload,
        )?;
        let orig = fs::read(&out_path)?;

        let mut bad_magic = orig.clone();
        bad_magic[0] = b'X';
        assert!(
            validate_gemme34_sidecar_bytes(
                &bad_magic,
                num_records,
                num_tier_res,
                parent_sec35_crc32c
            )
            .is_err()
        );

        let mut bad_ver = orig.clone();
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(
            validate_gemme34_sidecar_bytes(
                &bad_ver,
                num_records,
                num_tier_res,
                parent_sec35_crc32c
            )
            .is_err()
        );

        assert!(
            validate_gemme34_sidecar_bytes(
                &orig,
                num_records + 1,
                num_tier_res,
                parent_sec35_crc32c
            )
            .is_err()
        );
        assert!(
            validate_gemme34_sidecar_bytes(
                &orig,
                num_records,
                num_tier_res + 1,
                parent_sec35_crc32c
            )
            .is_err()
        );
        assert!(
            validate_gemme34_sidecar_bytes(
                &orig,
                num_records,
                num_tier_res,
                parent_sec35_crc32c ^ 1
            )
            .is_err()
        );

        let mut bad_reserved = orig.clone();
        bad_reserved[40] = 1;
        assert!(
            validate_gemme34_sidecar_bytes(
                &bad_reserved,
                num_records,
                num_tier_res,
                parent_sec35_crc32c
            )
            .is_err()
        );

        let mut bad_payload = orig.clone();
        bad_payload[PVG34S01_HEADER_BYTES] ^= 0xFF;
        assert!(
            validate_gemme34_sidecar_bytes(
                &bad_payload,
                num_records,
                num_tier_res,
                parent_sec35_crc32c
            )
            .is_err()
        );

        let truncated = &orig[..orig.len() - 2];
        assert!(
            validate_gemme34_sidecar_bytes(
                truncated,
                num_records,
                num_tier_res,
                parent_sec35_crc32c
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn empty_sidecar_zero_tier_res_roundtrips() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let out_path = dir.path().join("empty.gemme34");
        let (crc, total_bytes) = write_gemme34_sidecar_atomic(&out_path, 5, 0, 0, &[])?;
        assert_eq!(crc, 0);
        assert_eq!(total_bytes, PVG34S01_HEADER_BYTES as u64);
        let hdr = validate_gemme34_sidecar_file(&out_path, 5, 0, 0)?;
        assert_eq!(hdr.num_tier_res, 0);
        Ok(())
    }

    #[test]
    fn pure_lw7_spread_check_passes_on_boltzmann_loo_and_rejects_mixed_class() {
        let l = 36usize;
        let anchor: Vec<Residue> = (0..l)
            .map(|i| Residue::from_u8(u8::try_from(i % 20).unwrap_or(0)).unwrap_or(Residue::A))
            .collect();
        let n_hom = 24usize;
        let mut hom_msa = vec![0u8; n_hom * l];
        for r in 0..n_hom {
            for c in 0..l {
                hom_msa[r * l + c] = u8::try_from((c + r * 3) % 20).unwrap_or(0);
            }
        }
        let eke = compute_ekeberg_weights_and_neff(&hom_msa, n_hom, l);
        let res = compute_boltzmann_loo_from_homologs(
            &anchor,
            &hom_msa,
            &eke.weights,
            n_hom,
            BoltzmannLooParams {
                distance_scope: GemmeDistanceScope::AlignedDomainColumns,
                wt_gamma0: 0.0,
            },
        )
        .expect("boltzmann loo");
        let mut ind34 = encode_aa20_potentials_f16(&res.e_ind_wtfree, l);
        let spread = compute_max_intra_lw7_spread_f16(&ind34, l);
        assert!(
            spread <= MAX_INTRA_LW7_SPREAD,
            "pure LW-I-7 spread must be <= 0.005, got {spread}"
        );

        // Corrupt A (0) vs S (15) — both belong to LW-I-7 CAST class 2 — must fail spread bound.
        ind34[0] = f32_to_f16_bits(1.5);
        ind34[15] = f32_to_f16_bits(-1.5);
        let bad_spread = compute_max_intra_lw7_spread_f16(&ind34, l);
        assert!(
            bad_spread > MAX_INTRA_LW7_SPREAD,
            "corrupted intra-LW7 spread must exceed bound, got {bad_spread}"
        );
    }
}
