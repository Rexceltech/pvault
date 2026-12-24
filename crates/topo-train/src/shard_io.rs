//! Flat 64-Byte-Aligned `PVTSHD01` / `PVTSHD02` Binary Shard Writer, Zero-Copy Verified Reader,
//! Two-Phase Atomic Commit with RAII Rollback, Stale-Shard Pruning, and `manifest.json`
//! Serialization (`INV-TOPO-PVTSHD01-LAYOUT-1`, `INV-TOPO-ATOMIC-IO-1`, `INV-TOPO-ZERO-LEAKAGE-1`).

use crate::bias_audit::BiasAuditReport;
use crate::features_3d::SlabConfidenceGate;
use crate::folds::CrossFoldLeakageReceipt;
use crate::p3d_beta_scan::P3dBetaScanStats;
use crate::quarantine::{QuarantineIndex, QuarantineOverlapReceipt, QuarantineSummary};
use crate::quarantine_homolog::LocalHomologScratch;
use crate::types::{
    CoarseTaxonomy, LabelSourceTier, LineageTax6, MSA_PROFILE_CHANNELS, N_TERM_INTACT_WINDOW_AA,
    PVTSHD_NUM_SECTIONS, PVTSHD_SECTION_ALIGN, PvtshdFormatVersion, RawTopoRecord,
    RawTopoShardHeader, RawTopoShardSectionDesc, TopoProteinClass, UNMAPPED_CLUSTER_ID,
    align_up_64, col_flags, crf_state, loc10_bits, mem_assoc4_bits, presence_flags,
    v5_supervision_flags,
};
use anyhow::{Context, Result, bail, ensure};
use pvault_core::sha256::Sha256Hasher;
use pvault_core::types::Residue;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// One fully extracted protein ready to append into a [`PvtshdShardBuilder`].
#[derive(Clone, Debug)]
pub struct ExtractedProteinItem {
    pub accession: String,
    pub record: RawTopoRecord,
    pub aa_u8: Vec<u8>,
    pub label_mask_u16: Vec<u16>,
    pub col_flags_u8: Vec<u8>,
    pub msa_profile_f32: Vec<f32>,
    pub struct_3d_f32: Vec<f32>,
}

/// Flat 1D CSR accumulator for a single `PVTSHD01` / `PVTSHD02` binary shard (`<= max_shard_bytes`).
#[derive(Clone, Debug)]
pub struct PvtshdShardBuilder {
    shard_index: u32,
    format: PvtshdFormatVersion,
    records: Vec<RawTopoRecord>,
    accession_offsets: Vec<u32>,
    accession_bytes: Vec<u8>,
    aa_u8: Vec<u8>,
    label_mask_u16: Vec<u16>,
    col_flags_u8: Vec<u8>,
    msa_profile_f32: Vec<f32>,
    struct_3d_f32: Vec<f32>,
}

impl PvtshdShardBuilder {
    /// Initializes an empty flat 1D shard builder for `shard_index` using the default `PVTSHD04` format.
    #[must_use]
    pub fn new(shard_index: u32) -> Self {
        Self::new_with_version(shard_index, PvtshdFormatVersion::V4)
    }

    /// Initializes an empty flat 1D shard builder for `shard_index` with an explicit format version
    /// (`PVTSHD01` = 6 3D ch, `PVTSHD02` = 10 3D ch, `PVTSHD03` = 6 3D ch + `lineage_tax6` + `state_3di`).
    #[must_use]
    pub fn new_with_version(shard_index: u32, format: PvtshdFormatVersion) -> Self {
        Self {
            shard_index,
            format,
            records: Vec::new(),
            accession_offsets: vec![0u32],
            accession_bytes: Vec::new(),
            aa_u8: Vec::new(),
            label_mask_u16: Vec::new(),
            col_flags_u8: Vec::new(),
            msa_profile_f32: Vec::new(),
            struct_3d_f32: Vec::new(),
        }
    }

    /// Number of protein records currently buffered in this shard.
    #[inline]
    #[must_use]
    pub fn num_records(&self) -> usize {
        self.records.len()
    }

    /// Format version targeted by this builder.
    #[inline]
    #[must_use]
    pub const fn format(&self) -> PvtshdFormatVersion {
        self.format
    }

    /// Estimated serialized byte footprint of the currently buffered shard.
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        let total_res = self.aa_u8.len() as u64;
        let rec_bytes =
            (self.records.len() as u64) * (core::mem::size_of::<RawTopoRecord>() as u64);
        let acc_bytes =
            (self.accession_offsets.len() as u64) * 4 + (self.accession_bytes.len() as u64);
        let s3d_ch = self.format.struct3d_channels() as u64;
        let per_res = 1u64 + 2 + 1 + (MSA_PROFILE_CHANNELS as u64) * 4 + s3d_ch * 4;
        256 + rec_bytes + acc_bytes + total_res * per_res + 512
    }

    /// Appends one validated [`ExtractedProteinItem`] into the flat 1D CSR arrays.
    pub fn push(&mut self, item: &ExtractedProteinItem) -> Result<()> {
        let len = usize::from(item.record.seq_len);
        let s3d_ch = self.format.struct3d_channels();
        ensure!(
            item.aa_u8.len() == len
                && item.label_mask_u16.len() == len
                && item.col_flags_u8.len() == len
                && item.msa_profile_f32.len() == len * MSA_PROFILE_CHANNELS
                && item.struct_3d_f32.len() == len * s3d_ch,
            "ExtractedProteinItem '{}' tensor lengths inconsistent with seq_len={len} (struct3d_ch={s3d_ch})",
            item.accession
        );
        ensure!(
            item.record.n_eff.is_finite()
                && item.record.slab_orientation_score.is_finite()
                && item.msa_profile_f32.iter().all(|v| v.is_finite())
                && item.struct_3d_f32.iter().all(|v| v.is_finite()),
            "ExtractedProteinItem '{}' contains non-finite f32 values",
            item.accession
        );

        let mut rec = item.record;
        rec.res_offset = u64::try_from(self.aa_u8.len())?;
        self.records.push(rec);
        self.accession_bytes
            .extend_from_slice(item.accession.as_bytes());
        let next_acc_off = u32::try_from(self.accession_bytes.len())
            .context("Shard accession byte arena exceeded u32::MAX")?;
        self.accession_offsets.push(next_acc_off);
        self.aa_u8.extend_from_slice(&item.aa_u8);
        self.label_mask_u16.extend_from_slice(&item.label_mask_u16);
        self.col_flags_u8.extend_from_slice(&item.col_flags_u8);
        self.msa_profile_f32
            .extend_from_slice(&item.msa_profile_f32);
        self.struct_3d_f32.extend_from_slice(&item.struct_3d_f32);
        Ok(())
    }

    /// Serializes this shard to a `.tmp_shard_NNN.pvtshd` file (`sync_all`) and returns its
    /// [`ShardManifestEntry`] with exact 64B offsets, CRC32C, and SHA-256 digest.
    pub fn write_staged_file(
        &self,
        tmp_path: &Path,
        final_filename: String,
    ) -> Result<ShardManifestEntry> {
        let s0 = bytemuck::cast_slice::<RawTopoRecord, u8>(&self.records);
        let s1 = bytemuck::cast_slice::<u32, u8>(&self.accession_offsets);
        let s2 = self.accession_bytes.as_slice();
        let s3 = self.aa_u8.as_slice();
        let s4 = bytemuck::cast_slice::<u16, u8>(&self.label_mask_u16);
        let s5 = self.col_flags_u8.as_slice();
        let s6 = bytemuck::cast_slice::<f32, u8>(&self.msa_profile_f32);
        let s7 = bytemuck::cast_slice::<f32, u8>(&self.struct_3d_f32);

        let payloads: [(&[u8], u32, &str, &str); PVTSHD_NUM_SECTIONS] = [
            (s0, 64, "records", "RawTopoRecord[64B]"),
            (s1, 4, "accession_offsets", "uint32"),
            (s2, 1, "accession_bytes", "uint8"),
            (s3, 1, "aa_u8", "uint8"),
            (s4, 2, "label_mask_u16", "uint16"),
            (s5, 1, "col_flags_u8", "uint8"),
            (s6, 4, "msa_profile_f32", "float32"),
            (s7, 4, "struct_3d_f32", "float32"),
        ];

        let total_res = self.aa_u8.len() as u64;
        let num_rec = u32::try_from(self.records.len())?;
        let (header, section_manifests) =
            self.build_header_and_section_manifests(&payloads, num_rec, total_res);
        let (written, sha256_hex) = write_aligned_shard_bytes(tmp_path, &header, &payloads)?;

        Ok(ShardManifestEntry {
            filename: final_filename,
            shard_index: self.shard_index,
            num_records: num_rec,
            total_residues: total_res,
            byte_len: written as u64,
            sha256_hex,
            header_crc32c: header.header_crc32c,
            sections: section_manifests,
        })
    }

    fn build_header_and_section_manifests(
        &self,
        payloads: &[(&[u8], u32, &str, &str); PVTSHD_NUM_SECTIONS],
        num_rec: u32,
        total_res: u64,
    ) -> (RawTopoShardHeader, Vec<ShardSectionManifest>) {
        let mut sections = [RawTopoShardSectionDesc::default(); PVTSHD_NUM_SECTIONS];
        let mut cursor = core::mem::size_of::<RawTopoShardHeader>();
        let mut section_manifests = Vec::with_capacity(PVTSHD_NUM_SECTIONS);

        for (idx, &(bytes, elem_size, name, dtype)) in payloads.iter().enumerate() {
            cursor = align_up_64(cursor);
            let crc = crc32c::crc32c(bytes);
            sections[idx] = RawTopoShardSectionDesc {
                offset: cursor as u64,
                byte_len: bytes.len() as u64,
                crc32c: crc,
                elem_size,
            };
            let s3d_ch = self.format.struct3d_channels() as u64;
            let shape = match idx {
                0 => vec![u64::from(num_rec)],
                1 => vec![u64::from(num_rec) + 1],
                2 => vec![bytes.len() as u64],
                3..=5 => vec![total_res],
                6 => vec![total_res, MSA_PROFILE_CHANNELS as u64],
                7 => vec![total_res, s3d_ch],
                _ => vec![],
            };
            section_manifests.push(ShardSectionManifest {
                name: name.to_owned(),
                offset: cursor as u64,
                byte_len: bytes.len() as u64,
                elem_size,
                dtype: dtype.to_owned(),
                shape,
                crc32c: crc,
            });
            cursor += align_up_64(bytes.len());
        }

        let mut header = RawTopoShardHeader {
            magic: self.format.magic(),
            version: self.format.version_u32(),
            shard_index: self.shard_index,
            num_records: num_rec,
            flags: 0,
            total_residues: total_res,
            msa_channels: u16::try_from(MSA_PROFILE_CHANNELS).unwrap_or(22),
            struct3d_channels: u16::try_from(self.format.struct3d_channels()).unwrap_or(10),
            num_sections: u32::try_from(PVTSHD_NUM_SECTIONS).unwrap_or(8),
            reserved: [0u8; 20],
            header_crc32c: 0,
            sections,
        };
        header.header_crc32c = header.compute_header_crc32c();
        (header, section_manifests)
    }
}

fn write_aligned_shard_bytes(
    tmp_path: &Path,
    header: &RawTopoShardHeader,
    payloads: &[(&[u8], u32, &str, &str); PVTSHD_NUM_SECTIONS],
) -> Result<(usize, String)> {
    let file = File::create(tmp_path)
        .with_context(|| format!("Failed to create staged shard {}", tmp_path.display()))?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, file);
    let mut sha = Sha256Hasher::new();
    let zero_pad = [0u8; PVTSHD_SECTION_ALIGN];

    let hdr_bytes = bytemuck::bytes_of(header);
    writer.write_all(hdr_bytes)?;
    sha.update(hdr_bytes);
    let mut written = hdr_bytes.len();

    for (idx, &(bytes, _, _, _)) in payloads.iter().enumerate() {
        let target_off = usize::try_from(header.sections[idx].offset)?;
        if target_off > written {
            let pad_len = target_off - written;
            writer.write_all(&zero_pad[..pad_len])?;
            sha.update(&zero_pad[..pad_len]);
            written += pad_len;
        }
        writer.write_all(bytes)?;
        sha.update(bytes);
        written += bytes.len();
        let padded_end = align_up_64(written);
        if padded_end > written {
            let pad_len = padded_end - written;
            writer.write_all(&zero_pad[..pad_len])?;
            sha.update(&zero_pad[..pad_len]);
            written += pad_len;
        }
    }

    writer.flush()?;
    let inner_file = writer.into_inner()?;
    inner_file.sync_all()?;
    Ok((written, sha.finalize().to_hex()))
}

/// Zero-copy verified view over a `PVTSHD01` (`6` 3D ch) or `PVTSHD02` (`10` 3D ch) shard byte slice.
#[derive(Copy, Clone)]
pub struct PvtshdShardView<'a> {
    pub format: PvtshdFormatVersion,
    pub header: &'a RawTopoShardHeader,
    pub records: &'a [RawTopoRecord],
    pub accession_offsets: &'a [u32],
    pub accession_bytes: &'a [u8],
    pub aa_u8: &'a [u8],
    pub label_mask_u16: &'a [u16],
    pub col_flags_u8: &'a [u8],
    pub msa_profile_f32: &'a [f32],
    pub struct_3d_f32: &'a [f32],
}

impl<'a> PvtshdShardView<'a> {
    /// Parses and fully validates magic, version, cross-field `(magic, version, struct3d_channels)`,
    /// 64B alignment, header + section CRC32C, monotonic CSR offsets, valid 13-state
    /// `label_mask_u16`, finite floats, and record bounds for both `PVTSHD01` and `PVTSHD02`.
    pub fn parse_and_validate(raw: &'a [u8]) -> Result<Self> {
        let (header, format) = validate_shard_header(raw)?;
        let slices = slice_and_verify_sections(raw, header)?;
        let num_rec = header.num_records as usize;
        let total_res = usize::try_from(header.total_residues)?;
        let s3d_ch = format.struct3d_channels();
        let records: &'a [RawTopoRecord] = cast_exact_slice(slices[0], num_rec, "records")?;
        let accession_offsets: &'a [u32] =
            cast_exact_slice(slices[1], num_rec + 1, "accession_offsets")?;
        let accession_bytes = slices[2];
        let aa_u8 = slices[3];
        ensure!(aa_u8.len() == total_res, "aa_u8 length mismatch");
        let label_mask_u16: &'a [u16] = cast_exact_slice(slices[4], total_res, "label_mask_u16")?;
        let col_flags_u8 = slices[5];
        ensure!(
            col_flags_u8.len() == total_res,
            "col_flags_u8 length mismatch"
        );
        let msa_profile_f32: &'a [f32] = cast_exact_slice(
            slices[6],
            total_res * MSA_PROFILE_CHANNELS,
            "msa_profile_f32",
        )?;
        let struct_3d_f32: &'a [f32] =
            cast_exact_slice(slices[7], total_res * s3d_ch, "struct_3d_f32")?;

        validate_shard_relational_slices(&ShardRelationalSlices {
            format,
            records,
            accession_offsets,
            accession_bytes,
            label_mask_u16,
            col_flags_u8,
            msa_profile_f32,
            struct_3d_f32,
            total_res,
        })?;

        Ok(Self {
            format,
            header,
            records,
            accession_offsets,
            accession_bytes,
            aa_u8,
            label_mask_u16,
            col_flags_u8,
            msa_profile_f32,
            struct_3d_f32,
        })
    }

    /// Returns the UTF-8 normalized accession stem for record index `idx`.
    #[must_use]
    pub fn accession(&self, idx: usize) -> Option<&'a str> {
        let s = usize::try_from(*self.accession_offsets.get(idx)?).ok()?;
        let e = usize::try_from(*self.accession_offsets.get(idx + 1)?).ok()?;
        std::str::from_utf8(self.accession_bytes.get(s..e)?).ok()
    }
}

fn validate_shard_header(raw: &[u8]) -> Result<(&RawTopoShardHeader, PvtshdFormatVersion)> {
    let hdr_size = core::mem::size_of::<RawTopoShardHeader>();
    ensure!(
        raw.len() >= hdr_size,
        "PVTSHD buffer truncated: {} < {hdr_size} bytes",
        raw.len()
    );
    let header: &RawTopoShardHeader = bytemuck::try_from_bytes(&raw[..hdr_size])
        .map_err(|e| anyhow::anyhow!("PVTSHD header alignment/cast error: {e}"))?;
    let Some(format) = PvtshdFormatVersion::from_header_tuple(
        header.magic,
        header.version,
        header.struct3d_channels,
    ) else {
        bail!(
            "Unsupported or mismatched PVTSHD header tuple (magic={:?}, version={}, struct3d_channels={}; \
             expected (PVTSHD01, 1, 6), (PVTSHD02, 2, 10), (PVTSHD03, 3, 6), or (PVTSHD04, 4, 6))",
            header.magic,
            header.version,
            header.struct3d_channels
        );
    };
    ensure!(
        header.num_sections as usize == PVTSHD_NUM_SECTIONS,
        "Unexpected PVTSHD section count {}",
        header.num_sections
    );
    ensure!(
        header.msa_channels as usize == MSA_PROFILE_CHANNELS,
        "Unexpected PVTSHD msa_channels {} (expected {MSA_PROFILE_CHANNELS})",
        header.msa_channels
    );
    let expected_hdr_crc = header.compute_header_crc32c();
    ensure!(
        header.header_crc32c == expected_hdr_crc,
        "PVTSHD header CRC32C mismatch (stored {:#010x}, actual {expected_hdr_crc:#010x})",
        header.header_crc32c
    );
    Ok((header, format))
}

fn slice_and_verify_sections<'a>(
    raw: &'a [u8],
    header: &RawTopoShardHeader,
) -> Result<[&'a [u8]; PVTSHD_NUM_SECTIONS]> {
    let mut slices = [&[][..]; PVTSHD_NUM_SECTIONS];
    for (idx, desc) in header.sections.iter().enumerate() {
        let off = usize::try_from(desc.offset)?;
        let len = usize::try_from(desc.byte_len)?;
        ensure!(
            off.is_multiple_of(PVTSHD_SECTION_ALIGN),
            "PVTSHD01 section {idx} offset {off} is not 64-byte aligned"
        );
        let end = off
            .checked_add(len)
            .context("PVTSHD01 section end overflow")?;
        ensure!(
            end <= raw.len(),
            "PVTSHD01 section {idx} range {off}..{end} exceeds file length {}",
            raw.len()
        );
        let slice = &raw[off..end];
        let actual_crc = crc32c::crc32c(slice);
        ensure!(
            actual_crc == desc.crc32c,
            "PVTSHD01 section {idx} CRC32C mismatch (stored {:#010x}, actual {actual_crc:#010x})",
            desc.crc32c
        );
        slices[idx] = slice;
    }
    Ok(slices)
}

fn cast_exact_slice<'a, T: bytemuck::Pod>(
    bytes: &'a [u8],
    expected_elems: usize,
    name: &str,
) -> Result<&'a [T]> {
    let expected_bytes = expected_elems
        .checked_mul(core::mem::size_of::<T>())
        .with_context(|| format!("PVTSHD01 section '{name}' size overflow"))?;
    ensure!(
        bytes.len() == expected_bytes,
        "PVTSHD01 section '{name}' byte length {} != expected {expected_bytes}",
        bytes.len()
    );
    if bytes.is_empty() {
        return Ok(&[]);
    }
    bytemuck::try_cast_slice(bytes)
        .map_err(|e| anyhow::anyhow!("PVTSHD01 section '{name}' cast failed: {e}"))
}

struct ShardRelationalSlices<'a> {
    format: PvtshdFormatVersion,
    records: &'a [RawTopoRecord],
    accession_offsets: &'a [u32],
    accession_bytes: &'a [u8],
    label_mask_u16: &'a [u16],
    col_flags_u8: &'a [u8],
    msa_profile_f32: &'a [f32],
    struct_3d_f32: &'a [f32],
    total_res: usize,
}

fn validate_shard_relational_slices(s: &ShardRelationalSlices<'_>) -> Result<()> {
    ensure!(
        s.accession_offsets.first().copied() == Some(0),
        "PVTSHD accession_offsets[0] must be 0"
    );
    ensure!(
        s.accession_offsets.last().copied().map(|v| v as usize) == Some(s.accession_bytes.len()),
        "PVTSHD accession_offsets last element != accession_bytes.len()"
    );
    for (i, win) in s.accession_offsets.windows(2).enumerate() {
        ensure!(
            win[0] <= win[1],
            "PVTSHD non-monotonic accession_offsets at record {i}"
        );
        let slice = &s.accession_bytes[win[0] as usize..win[1] as usize];
        ensure!(
            std::str::from_utf8(slice).is_ok(),
            "PVTSHD non-UTF8 accession bytes at record {i}"
        );
    }
    for (i, rec) in s.records.iter().enumerate() {
        let start = usize::try_from(rec.res_offset)?;
        let end = start
            .checked_add(usize::from(rec.seq_len))
            .context("PVTSHD record residue end overflow")?;
        ensure!(
            end <= s.total_res,
            "PVTSHD record {i} span {start}..{end} exceeds total_residues {}",
            s.total_res
        );
        ensure!(
            rec.n_eff.is_finite() && rec.n_eff >= 1.0 && rec.slab_orientation_score.is_finite(),
            "PVTSHD record {i} has non-finite or invalid n_eff/slab_orientation_score"
        );
        match s.format {
            PvtshdFormatVersion::V3 => validate_v3_record_invariants(i, rec)?,
            PvtshdFormatVersion::V4 => validate_v4_record_invariants(i, rec)?,
            PvtshdFormatVersion::V1 | PvtshdFormatVersion::V2 => {}
        }
    }
    for (pos, &mask) in s.label_mask_u16.iter().enumerate() {
        ensure!(
            mask != 0 && (mask & !crf_state::ALL_VALID_MASK) == 0,
            "PVTSHD invalid CRF label_mask {mask:#06x} at residue {pos}"
        );
    }
    if s.format.packs_state_3di() {
        for (pos, &flag) in s.col_flags_u8.iter().enumerate() {
            ensure!(
                col_flags::is_valid_v3(flag),
                "{} invalid col_flags_u8 {flag:#04x} at residue {pos} \
                 (bit7 must be 0, state_3di_plus1 <= 20, non-zero state_3di_plus1 requires HAS_3D_COL)",
                s.format.magic_str()
            );
        }
    }
    ensure!(
        s.msa_profile_f32.iter().all(|v| v.is_finite()),
        "PVTSHD msa_profile_f32 contains non-finite value"
    );
    ensure!(
        s.struct_3d_f32.iter().all(|v| v.is_finite()),
        "PVTSHD struct_3d_f32 contains non-finite value"
    );
    Ok(())
}

fn validate_v3_record_invariants(idx: usize, rec: &RawTopoRecord) -> Result<()> {
    ensure!(
        LabelSourceTier::from_u8(rec.label_tier).is_some(),
        "PVTSHD03 record {idx} has invalid label_tier discriminant {}",
        rec.label_tier
    );
    let Some(lt) = LineageTax6::from_u8(rec.lineage_tax6) else {
        bail!(
            "PVTSHD03 record {idx} has invalid lineage_tax6 discriminant {}",
            rec.lineage_tax6
        );
    };
    ensure!(
        (lt.coarse_taxonomy() as u8) == rec.coarse_tax,
        "PVTSHD03 record {idx} lineage_tax6={:?} inconsistent with coarse_tax={}",
        lt,
        rec.coarse_tax
    );
    ensure!(
        rec.loc10_mask == 0
            && rec.mem_assoc4_mask == 0
            && rec.v5_supervision_flags == 0
            && rec.reserved_v4 == [0u8; 4],
        "PVTSHD03 record {idx} has non-zero reserved tail bytes (offsets 56..64)"
    );
    Ok(())
}

fn validate_v4_record_invariants(idx: usize, rec: &RawTopoRecord) -> Result<()> {
    ensure!(
        LabelSourceTier::from_u8(rec.label_tier).is_some(),
        "PVTSHD04 record {idx} has invalid label_tier discriminant {}",
        rec.label_tier
    );
    let Some(lt) = LineageTax6::from_u8(rec.lineage_tax6) else {
        bail!(
            "PVTSHD04 record {idx} has invalid lineage_tax6 discriminant {}",
            rec.lineage_tax6
        );
    };
    ensure!(
        (lt.coarse_taxonomy() as u8) == rec.coarse_tax,
        "PVTSHD04 record {idx} lineage_tax6={:?} inconsistent with coarse_tax={}",
        lt,
        rec.coarse_tax
    );
    ensure!(
        (rec.loc10_mask & !loc10_bits::VALID_MASK) == 0,
        "PVTSHD04 record {idx} has reserved loc10_mask bits set: {:#06x}",
        rec.loc10_mask
    );
    ensure!(
        (rec.mem_assoc4_mask & !mem_assoc4_bits::VALID_MASK) == 0,
        "PVTSHD04 record {idx} has reserved mem_assoc4_mask bits set: {:#04x}",
        rec.mem_assoc4_mask
    );
    ensure!(
        (rec.v5_supervision_flags & !v5_supervision_flags::VALID_MASK) == 0,
        "PVTSHD04 record {idx} has reserved v5_supervision_flags bits set: {:#04x}",
        rec.v5_supervision_flags
    );
    ensure!(
        rec.reserved_v4 == [0u8; 4],
        "PVTSHD04 record {idx} has non-zero reserved_v4 bytes {:?}",
        rec.reserved_v4
    );
    let f = rec.v5_supervision_flags;
    let has_crf = (f & v5_supervision_flags::HAS_TOPOLOGY_CRF_LABEL) != 0;
    let has_loc = (f & v5_supervision_flags::HAS_LOC10_LABEL) != 0;
    let has_mem = (f & v5_supervision_flags::HAS_MEM_ASSOC4_LABEL) != 0;
    ensure!(
        has_crf || has_loc || has_mem,
        "PVTSHD04 record {idx} has no supervision bits set (v5_supervision_flags={f:#04x})"
    );
    ensure!(
        has_loc == (rec.loc10_mask != 0),
        "PVTSHD04 record {idx} HAS_LOC10_LABEL mismatch with loc10_mask={:#06x}",
        rec.loc10_mask
    );
    ensure!(
        (rec.loc10_mask & !loc10_bits::tax_mask(lt)) == 0,
        "PVTSHD04 record {idx} loc10_mask={:#06x} violates LOC10_TAX_MASK for {:?}",
        rec.loc10_mask,
        lt
    );
    ensure!(
        has_mem == (rec.mem_assoc4_mask != 0),
        "PVTSHD04 record {idx} HAS_MEM_ASSOC4_LABEL mismatch with mem_assoc4_mask={:#04x}",
        rec.mem_assoc4_mask
    );
    if (f & v5_supervision_flags::IS_PARTIAL_GOLD_SP_TM) != 0 {
        ensure!(
            has_crf,
            "PVTSHD04 record {idx} IS_PARTIAL_GOLD_SP_TM requires HAS_TOPOLOGY_CRF_LABEL"
        );
    }
    if (f & v5_supervision_flags::IS_HARD_NEG_SOLENOID) != 0 {
        ensure!(
            has_crf && rec.primary_class == TopoProteinClass::Globular as u8,
            "PVTSHD04 record {idx} IS_HARD_NEG_SOLENOID requires HAS_TOPOLOGY_CRF_LABEL + Globular"
        );
    }
    Ok(())
}

/// Independent post-build verifier re-reading EVERY staged `.tmp_shard_*.pvtshd` file via
/// [`PvtshdShardView::parse_and_validate`] and asserting `0` overlaps across all 5 quarantine axes
/// (exact accession stem, exact `SeqHash64`, `UniRef30` cluster, `sprot` cluster, and Axis-5
/// `>= 30%`-ID local alignment homology; `INV-TOPO-ZERO-LEAKAGE-1`).
pub fn verify_staged_shards_zero_leakage(
    staged_paths: &[PathBuf],
    quarantine: &QuarantineIndex,
) -> Result<QuarantineOverlapReceipt> {
    ensure!(
        quarantine.is_homolog_index_ready(),
        "INV-TOPO-ZERO-LEAKAGE-1: Axis-5 local-homology index is not compiled; \
         call QuarantineIndex::build_homolog_index() before staged shard verification"
    );
    let mut receipt = QuarantineOverlapReceipt::default();
    for path in staged_paths {
        let bytes = fs::read(path)
            .with_context(|| format!("Failed to re-read staged shard {}", path.display()))?;
        let view = PvtshdShardView::parse_and_validate(&bytes).with_context(|| {
            format!("Staged shard {} failed PVTSHD01 validation", path.display())
        })?;
        let shard_receipt = view
            .records
            .par_iter()
            .enumerate()
            .map_init(
                || (LocalHomologScratch::default(), Vec::<Residue>::new()),
                |(scratch, seq_buf), (idx, rec)| {
                    let mut local = QuarantineOverlapReceipt::default();
                    let acc = view.accession(idx).unwrap_or("");
                    if quarantine.acc_stems.contains(acc) {
                        local.overlap_acc = 1;
                    }
                    if quarantine.seq_hashes.contains(&rec.seq_hash64) {
                        local.overlap_seq_hash = 1;
                    }
                    if rec.cluster_id != UNMAPPED_CLUSTER_ID
                        && quarantine.u30_clusters.contains(&rec.cluster_id)
                    {
                        local.overlap_u30_cluster = 1;
                    }
                    if rec.sprot_cluster_id != UNMAPPED_CLUSTER_ID
                        && quarantine.sprot_clusters.contains(&rec.sprot_cluster_id)
                    {
                        local.overlap_sprot_cluster = 1;
                    }
                    if quarantine.oracle_seq_count() > 0 {
                        let start = usize::try_from(rec.res_offset).unwrap_or(view.aa_u8.len());
                        let end = start
                            .saturating_add(usize::from(rec.seq_len))
                            .min(view.aa_u8.len());
                        seq_buf.clear();
                        seq_buf.extend(view.aa_u8[start..end].iter().map(|&b| {
                            if b < 20 {
                                Residue::ALL[usize::from(b)]
                            } else {
                                Residue::X
                            }
                        }));
                        if quarantine.check_local_homolog_exhaustive(seq_buf, scratch) {
                            local.overlap_local_homolog_30pct = 1;
                        }
                    }
                    local
                },
            )
            .reduce(QuarantineOverlapReceipt::default, |mut a, b| {
                a.overlap_acc += b.overlap_acc;
                a.overlap_seq_hash += b.overlap_seq_hash;
                a.overlap_u30_cluster += b.overlap_u30_cluster;
                a.overlap_sprot_cluster += b.overlap_sprot_cluster;
                a.overlap_local_homolog_30pct += b.overlap_local_homolog_30pct;
                a
            });
        receipt.overlap_acc += shard_receipt.overlap_acc;
        receipt.overlap_seq_hash += shard_receipt.overlap_seq_hash;
        receipt.overlap_u30_cluster += shard_receipt.overlap_u30_cluster;
        receipt.overlap_sprot_cluster += shard_receipt.overlap_sprot_cluster;
        receipt.overlap_local_homolog_30pct += shard_receipt.overlap_local_homolog_30pct;
    }
    if !receipt.is_zero() {
        bail!(
            "INV-TOPO-ZERO-LEAKAGE-1 VIOLATION: staged shards contain quarantine overlaps \
             (acc={}, seq_hash={}, u30_cluster={}, sprot_cluster={}, local_homolog_30pct={}); \
             aborting commit",
            receipt.overlap_acc,
            receipt.overlap_seq_hash,
            receipt.overlap_u30_cluster,
            receipt.overlap_sprot_cluster,
            receipt.overlap_local_homolog_30pct
        );
    }
    Ok(receipt)
}

/// RAII staging guard ensuring all `.tmp_*` files are removed on error/panic before commit
/// (`INV-TOPO-ATOMIC-IO-1`).
pub struct StagedShardSet {
    out_dir: PathBuf,
    staged: Vec<(PathBuf, PathBuf)>,
    tmp_manifest: Option<PathBuf>,
    committed: bool,
}

impl StagedShardSet {
    /// Creates an uncommitted staging coordinator rooted at `out_dir`.
    pub fn new(out_dir: &Path) -> Result<Self> {
        fs::create_dir_all(out_dir)
            .with_context(|| format!("Failed to create output dir {}", out_dir.display()))?;
        Ok(Self {
            out_dir: out_dir.to_path_buf(),
            staged: Vec::new(),
            tmp_manifest: None,
            committed: false,
        })
    }

    /// Allocates staged and final paths for shard `shard_index`.
    pub fn register_shard(&mut self, shard_index: u32) -> (PathBuf, String) {
        let final_name = format!("shard_{shard_index:03}.pvtshd");
        let tmp_name = format!(".tmp_shard_{shard_index:03}.pvtshd");
        let tmp_path = self.out_dir.join(tmp_name);
        let final_path = self.out_dir.join(&final_name);
        self.staged.push((tmp_path.clone(), final_path));
        (tmp_path, final_name)
    }

    /// Returns all currently staged `.tmp_shard_*.pvtshd` paths for pre-commit verification.
    #[must_use]
    pub fn staged_paths(&self) -> Vec<PathBuf> {
        self.staged.iter().map(|(tmp, _)| tmp.clone()).collect()
    }

    /// Two-phase atomic commit: renames all verified `.tmp_shard_* -> shard_*`, prunes any stale
    /// `shard_K.pvtshd` (`K >= num_shards`) from prior runs, writes & renames `manifest.json`, and
    /// syncs the directory (`INV-TOPO-ATOMIC-IO-1`).
    pub fn commit(mut self, manifest: &TopoTrainManifest) -> Result<()> {
        let tmp_manifest = self.out_dir.join(".tmp_manifest.json");
        self.tmp_manifest = Some(tmp_manifest.clone());
        let json_bytes = serde_json::to_vec_pretty(manifest)?;
        {
            let mut f = File::create(&tmp_manifest).with_context(|| {
                format!(
                    "Failed to create staged manifest {}",
                    tmp_manifest.display()
                )
            })?;
            f.write_all(&json_bytes)?;
            f.sync_all()?;
        }

        let num_shards = self.staged.len();
        for (tmp_path, final_path) in &self.staged {
            fs::rename(tmp_path, final_path).with_context(|| {
                format!(
                    "Failed to atomically commit {} -> {}",
                    tmp_path.display(),
                    final_path.display()
                )
            })?;
        }

        // Prune any stale `shard_K.pvtshd` (`K >= num_shards`) from prior larger runs.
        prune_stale_shards(&self.out_dir, num_shards)?;

        let final_manifest = self.out_dir.join("manifest.json");
        fs::rename(&tmp_manifest, &final_manifest).with_context(|| {
            format!(
                "Failed to atomically commit {} -> {}",
                tmp_manifest.display(),
                final_manifest.display()
            )
        })?;
        if let Ok(dir_handle) = File::open(&self.out_dir) {
            let _ = dir_handle.sync_all();
        }
        self.committed = true;
        Ok(())
    }
}

impl Drop for StagedShardSet {
    fn drop(&mut self) {
        if !self.committed {
            for (tmp_path, _) in &self.staged {
                let _ = fs::remove_file(tmp_path);
            }
            if let Some(ref mp) = self.tmp_manifest {
                let _ = fs::remove_file(mp);
            }
        }
    }
}

fn prune_stale_shards(out_dir: &Path, num_shards: usize) -> Result<()> {
    for entry in fs::read_dir(out_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if let Some(num_str) = name_str
            .strip_prefix("shard_")
            .and_then(|s| s.strip_suffix(".pvtshd"))
            && let Ok(idx) = num_str.parse::<usize>()
            && idx >= num_shards
        {
            let _ = fs::remove_file(entry.path());
        }
    }
    Ok(())
}

/// Atomically writes a text/Markdown file via sibling `.tmp_` staging + `sync_all` + `fs::rename`.
pub fn write_text_file_atomic(path: &Path, contents: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output.md");
    let tmp_path = path.with_file_name(format!(".tmp_{file_name}"));
    let write_res = (|| -> Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(contents.as_bytes())?;
        f.sync_all()?;
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

/// Per-section schema descriptor inside `manifest.json` enabling zero-copy Python `np.frombuffer`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardSectionManifest {
    pub name: String,
    pub offset: u64,
    pub byte_len: u64,
    pub elem_size: u32,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub crc32c: u32,
}

/// Per-shard provenance & zero-copy offset entry inside `manifest.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardManifestEntry {
    pub filename: String,
    pub shard_index: u32,
    pub num_records: u32,
    pub total_residues: u64,
    pub byte_len: u64,
    pub sha256_hex: String,
    pub header_crc32c: u32,
    pub sections: Vec<ShardSectionManifest>,
}

/// Count matrix cell for `class × tier × fold` (both proteins and unique `<30%`-ID clusters).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ClassTierFoldCounts {
    pub proteins: usize,
    pub unique_clusters: usize,
    pub per_fold_proteins: [usize; 5],
    pub per_fold_clusters: [usize; 5],
}

/// Skipped/filtered candidate diagnostics persisted in `manifest.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SkippedCounters {
    pub skipped_quarantined: usize,
    pub skipped_too_short: usize,
    pub skipped_too_long: usize,
    pub skipped_no_canonical_aa: usize,
    pub skipped_unmapped_seq: usize,
    pub skipped_length_mismatch: usize,
    pub skipped_rule_only_without_slab: usize,
    pub skipped_mixed_rule_tm: usize,
    pub skipped_slab_low_coverage: usize,
    pub skipped_ambiguous_dual_transit: usize,
    pub skipped_impure_soluble_negative: usize,
    pub skipped_unsatisfiable_mask: usize,
    pub isoform_scoped_features_ignored: usize,
    #[serde(default)]
    pub skipped_strict_v4_evidence: usize,
    #[serde(default)]
    pub skipped_memprotmd_soluble_conflict: usize,
    #[serde(default)]
    pub skipped_memprotmd_invalid_chain: usize,
}

/// Clean `RM-194` v4 provenance & biological coverage summary persisted in `manifest.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CleanV4ProvenanceSummary {
    pub silver_slab_3d_count: usize,
    pub unannotated_or_250_silver_count: usize,
    pub memprotmd_admitted_count: usize,
    pub memprotmd_nag_oriented_count: usize,
    pub hard_negative_globular_count: usize,
    pub state_3di_covered_residues: u64,
    pub lineage_tax6_counts: BTreeMap<String, usize>,
}

/// Clean `RM-197` v5 (`PVTSHD04`) `LOC10`, `MemAssoc4`, partial-gold `SP+TM`, solenoid hard-neg,
/// and `CC0-1.0` PDB `BetaOMP` summary persisted in `manifest.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CleanV5Summary {
    pub topology_crf_count: usize,
    pub loc10_labeled_count: usize,
    pub mem_assoc4_labeled_count: usize,
    pub loc10_only_count: usize,
    pub partial_gold_sp_tm_count: usize,
    pub hard_negative_solenoid_count: usize,
    pub pdb_beta_omp_count: usize,
    pub loc10_counts: BTreeMap<String, ClassTierFoldCounts>,
    pub mem_assoc4_counts: BTreeMap<String, ClassTierFoldCounts>,
}

/// Modality & biological annotation coverage summary persisted in `manifest.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ModalityCoverageSummary {
    pub total_proteins: usize,
    pub total_unique_clusters: usize,
    pub total_residues: u64,
    pub with_msa_profile: usize,
    pub with_afdb_3d_features: usize,
    pub pdb_3d_feature_count: usize,
    pub afdb_nterm_truncated_count: usize,
    pub dual_sp_alpha_tm: usize,
    pub dual_sp_beta_omp: usize,
    pub dual_transit_alpha_tm: usize,
    pub oriented_topo_dom: usize,
    pub unoriented_tm: usize,
    pub exact_cleavage: usize,
    pub unknown_cleavage: usize,
    #[serde(default)]
    pub gold269_cleavage: usize,
    pub adjacent_tm_junction_proteins: usize,
    pub intramem_proteins: usize,
    pub n_term_sorting_marginalized: usize,
    #[serde(default)]
    pub afdb_slab_alpha_features: usize,
    #[serde(default)]
    pub afdb_slab_beta_features: usize,
    #[serde(default)]
    pub p3d_direct_beta_omp_admitted: usize,
    #[serde(default)]
    pub beta_omp_rescued_from_no_ft_tm: usize,
}

/// Exported 13-state CRF grammar definition in `manifest.json` for Step 2.3 `PyTorch` parity.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CrfGrammarManifest {
    pub num_states: usize,
    pub state_names: Vec<String>,
    pub legal_start_mask: u16,
    pub legal_end_mask: u16,
    pub next_state_masks: Vec<u16>,
}

impl Default for CrfGrammarManifest {
    fn default() -> Self {
        Self {
            num_states: crf_state::NUM_STATES,
            state_names: crf_state::STATE_NAMES
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            legal_start_mask: crf_state::LEGAL_START_MASK,
            legal_end_mask: crf_state::LEGAL_END_MASK,
            next_state_masks: crf_state::NEXT_STATES.to_vec(),
        }
    }
}

/// Runtime telemetry persisted in `manifest.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ExtractionTelemetry {
    pub elapsed_secs: f64,
    pub peak_rss_mib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anon_rss_mib: Option<f64>,
    pub proteins_per_sec: f64,
    pub total_shard_bytes: u64,
}

/// Top-level `manifest.json` schema accompanying `shard_*.pvtshd`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TopoTrainManifest {
    pub format_magic: String,
    pub format_version: u32,
    pub record_byte_size: usize,
    pub header_byte_size: usize,
    pub msa_channels: usize,
    pub struct3d_channels: usize,
    pub n_term_intact_window_aa: usize,
    pub crf_grammar: CrfGrammarManifest,
    pub classes: Vec<String>,
    pub label_tiers: Vec<String>,
    pub coarse_taxonomy_codes: Vec<String>,
    #[serde(default)]
    pub lineage_tax6_codes: Vec<String>,
    #[serde(default)]
    pub loc10_names: Vec<String>,
    #[serde(default)]
    pub mem_assoc4_names: Vec<String>,
    #[serde(default)]
    pub v5_supervision_flag_bits: BTreeMap<String, u8>,
    pub presence_flag_bits: BTreeMap<String, u8>,
    pub shards: Vec<ShardManifestEntry>,
    pub counts_by_class_tier: BTreeMap<String, BTreeMap<String, ClassTierFoldCounts>>,
    pub coverage: ModalityCoverageSummary,
    pub quarantine: QuarantineSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cross_fold_verification: Option<CrossFoldLeakageReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clean_v4_provenance: Option<CleanV4ProvenanceSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clean_v5_summary: Option<CleanV5Summary>,
    pub skipped: SkippedCounters,
    pub slab_gate: SlabConfidenceGate,
    pub bias_audit: Option<BiasAuditReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p3d_beta_scan: Option<P3dBetaScanStats>,
    pub telemetry: ExtractionTelemetry,
}

impl TopoTrainManifest {
    /// Builds static metadata header fields for the default `PVTSHD04` format before populating
    /// per-run summaries.
    #[must_use]
    pub fn empty_shell(slab_gate: SlabConfidenceGate) -> Self {
        Self::empty_shell_for_version(slab_gate, PvtshdFormatVersion::V4)
    }

    /// Builds static metadata header fields for `format` (`PVTSHD01`..=`PVTSHD04`).
    #[must_use]
    pub fn empty_shell_for_version(
        slab_gate: SlabConfidenceGate,
        format: PvtshdFormatVersion,
    ) -> Self {
        let mut presence_flag_bits = BTreeMap::new();
        for (bit, name) in presence_flags::ALL_BITS {
            presence_flag_bits.insert(name.to_owned(), bit);
        }
        let mut v5_supervision_flag_bits = BTreeMap::new();
        for (bit, name) in v5_supervision_flags::ALL_BITS {
            v5_supervision_flag_bits.insert(name.to_owned(), bit);
        }
        Self {
            format_magic: format.magic_str().to_owned(),
            format_version: format.version_u32(),
            record_byte_size: core::mem::size_of::<RawTopoRecord>(),
            header_byte_size: core::mem::size_of::<RawTopoShardHeader>(),
            msa_channels: MSA_PROFILE_CHANNELS,
            struct3d_channels: format.struct3d_channels(),
            n_term_intact_window_aa: N_TERM_INTACT_WINDOW_AA,
            crf_grammar: CrfGrammarManifest::default(),
            classes: TopoProteinClass::ALL
                .iter()
                .map(|c| c.as_str().to_owned())
                .collect(),
            label_tiers: LabelSourceTier::ALL
                .iter()
                .map(|t| t.as_str().to_owned())
                .collect(),
            coarse_taxonomy_codes: [
                CoarseTaxonomy::Unknown,
                CoarseTaxonomy::Euk,
                CoarseTaxonomy::Bac,
                CoarseTaxonomy::Arc,
            ]
            .iter()
            .map(|t| t.as_str().to_owned())
            .collect(),
            lineage_tax6_codes: LineageTax6::ALL
                .iter()
                .map(|t| t.as_str().to_owned())
                .collect(),
            loc10_names: loc10_bits::NAMES.iter().map(|s| (*s).to_owned()).collect(),
            mem_assoc4_names: mem_assoc4_bits::NAMES
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            v5_supervision_flag_bits,
            presence_flag_bits,
            shards: Vec::new(),
            counts_by_class_tier: BTreeMap::new(),
            coverage: ModalityCoverageSummary::default(),
            quarantine: QuarantineSummary::default(),
            cross_fold_verification: None,
            clean_v4_provenance: None,
            clean_v5_summary: None,
            skipped: SkippedCounters::default(),
            slab_gate,
            bias_audit: None,
            p3d_beta_scan: None,
            telemetry: ExtractionTelemetry::default(),
        }
    }
}
