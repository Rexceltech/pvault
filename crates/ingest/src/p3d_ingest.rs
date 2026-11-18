//! Streaming Tar/Directory/File 3D Structure Ingestion Pipeline (`pvault_ingest::p3d_ingest`).

use crate::pdb_ingest::{
    CompressionWrapping, ParsedStructureChain, SeqIdOrigin, parse_structure_bytes,
};
use core::num::{NonZeroU16, NonZeroU32, NonZeroU64};
use flate2::{Crc, Decompress, FlushDecompress, Status};
use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::nerf::compute_backbone_rmsd;
use pvault_3d::state3di::extract_3di_sequence_with_gaps;
use pvault_core::sha256::Sha256Hasher;
use pvault_core::types::{
    CanonicalSpan0, DatasetProvenance, LicenseKind, OwnedInputArtifact, OwnedInputLineageTopology,
    P3dChainId, P3dSectionKind, ProvenancePreset, SeqId, StructureSource, TaxId,
};
use pvault_storage::backend::{AccessPatternHint, VaultStorage};
use pvault_storage::config::PvaultResourceConfig;
use pvault_storage::format::{p3d_companion_quartet_paths, p3d_pack_companion_path};
use pvault_storage::metadata::HeaderPageCodec;
use pvault_storage::p3d::format::{P3dChainInput, P3dVariantInput};
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::p3d::writer::{
    PreEncodedConformationFrame, PreparedP3dChain, StructureVaultWriter, align_up_u64,
};
use pvault_storage::spool::{
    BufferedFileStream, lookup_or_hash_input_artifact, record_in_memory_input_artifact,
};
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, Read};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const DECOMPRESS_MIN_CAP_BYTES: usize = 64 * 1024;
const DECOMPRESS_MAX_RETAINED_BYTES: usize = 8 * 1024 * 1024;
const DECOMPRESS_SHRINK_TARGET_BYTES: usize = 1024 * 1024;

const GZIP_FHCRC: u8 = 1 << 1;
const GZIP_FEXTRA: u8 = 1 << 2;
const GZIP_FNAME: u8 = 1 << 3;
const GZIP_FCOMMENT: u8 = 1 << 4;
const GZIP_FRESERVED: u8 = 0b1110_0000;

/// Parses a single RFC 1952 gzip member header starting at `bytes`, returning the byte offset
/// of the raw deflate body relative to `bytes`.
#[inline]
fn skip_gzip_header(bytes: &[u8], name: &str) -> anyhow::Result<usize> {
    if bytes.len() < 10 || bytes[0] != 0x1f || bytes[1] != 0x8b || bytes[2] != 8 {
        anyhow::bail!("Invalid RFC 1952 gzip header in '{name}'");
    }
    let flags = bytes[3];
    if (flags & GZIP_FRESERVED) != 0 {
        anyhow::bail!("Reserved gzip flag bits set in '{name}'");
    }
    let mut pos = 10usize;
    if (flags & GZIP_FEXTRA) != 0 {
        if pos + 2 > bytes.len() {
            anyhow::bail!("Truncated gzip FEXTRA length in '{name}'");
        }
        let xlen = usize::from(u16::from_le_bytes([bytes[pos], bytes[pos + 1]]));
        pos += 2 + xlen;
        if pos > bytes.len() {
            anyhow::bail!("Truncated gzip FEXTRA field in '{name}'");
        }
    }
    if (flags & GZIP_FNAME) != 0 {
        let Some(nul) = bytes.get(pos..).and_then(|s| memchr::memchr(0, s)) else {
            anyhow::bail!("Truncated gzip FNAME field in '{name}'");
        };
        pos += nul + 1;
    }
    if (flags & GZIP_FCOMMENT) != 0 {
        let Some(nul) = bytes.get(pos..).and_then(|s| memchr::memchr(0, s)) else {
            anyhow::bail!("Truncated gzip FCOMMENT field in '{name}'");
        };
        pos += nul + 1;
    }
    if (flags & GZIP_FHCRC) != 0 {
        pos += 2;
        if pos > bytes.len() {
            anyhow::bail!("Truncated gzip FHCRC field in '{name}'");
        }
    }
    Ok(pos)
}

thread_local! {
    static DECOMPRESS_SCRATCH: RefCell<(Decompress, Vec<u8>)> =
        RefCell::new((Decompress::new(false), Vec::new()));
}

/// Inflates a single-member or concatenated multi-member gzip `payload` directly into the
/// high-water-mark initialized slice of `buf` via `Decompress::decompress` (`INV-DECOMPRESS-TLS-BOUND-4`),
/// avoiding `Decompress::decompress_vec`'s per-entry `spare_capacity_mut` zero-filling (`memset`)
/// and `BufReader` intermediate copies. Returns the decompressed byte length `out_offset`.
fn decompress_gzip_into(
    decomp: &mut Decompress,
    payload: &[u8],
    buf: &mut Vec<u8>,
    name: &str,
) -> anyhow::Result<usize> {
    let target_len = payload
        .len()
        .saturating_mul(8)
        .max(DECOMPRESS_MIN_CAP_BYTES);
    if buf.len() < target_len {
        buf.resize(target_len, 0);
    }

    let mut in_offset = skip_gzip_header(payload, name)?;
    let mut out_offset = 0usize;
    let mut crc = Crc::new();
    decomp.reset(false);

    loop {
        if out_offset == buf.len() {
            let new_len = buf.len().saturating_mul(2).max(DECOMPRESS_MIN_CAP_BYTES);
            buf.resize(new_len, 0);
        }
        let in_before = decomp.total_in();
        let out_before = decomp.total_out();
        let status = decomp
            .decompress(
                &payload[in_offset..],
                &mut buf[out_offset..],
                FlushDecompress::None,
            )
            .map_err(|e| anyhow::anyhow!("Gzip inflate error in '{name}': {e}"))?;
        let consumed = usize::try_from(decomp.total_in() - in_before).unwrap_or(0);
        let produced = usize::try_from(decomp.total_out() - out_before).unwrap_or(0);
        if produced > 0 {
            crc.update(&buf[out_offset..out_offset + produced]);
        }
        in_offset = in_offset.saturating_add(consumed);
        out_offset = out_offset.saturating_add(produced);

        match status {
            Status::StreamEnd => {
                // Consume and verify the 8-byte RFC 1952 trailer (CRC32 + ISIZE)
                if in_offset + 8 > payload.len() {
                    anyhow::bail!("Truncated gzip 8-byte trailer in '{name}'");
                }
                let stored_crc32 =
                    u32::from_le_bytes(payload[in_offset..in_offset + 4].try_into()?);
                let actual_crc32 = crc.sum();
                if stored_crc32 != actual_crc32 {
                    anyhow::bail!(
                        "Gzip trailer CRC32 mismatch in '{name}': stored {stored_crc32:#010x}, actual {actual_crc32:#010x}"
                    );
                }
                let stored_isize =
                    u32::from_le_bytes(payload[in_offset + 4..in_offset + 8].try_into()?);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "RFC 1952 ISIZE is uncompressed member size modulo 2^32"
                )]
                let actual_isize = decomp.total_out() as u32;
                if stored_isize != actual_isize {
                    anyhow::bail!(
                        "Gzip trailer ISIZE mismatch in '{name}': stored {stored_isize}, actual {actual_isize}"
                    );
                }
                in_offset += 8;
                while in_offset < payload.len()
                    && (payload[in_offset] == 0 || payload[in_offset].is_ascii_whitespace())
                {
                    in_offset += 1;
                }
                if in_offset >= payload.len() {
                    return Ok(out_offset);
                }
                // Concatenated multi-member gzip stream: advance past next member header & reset raw deflate + CRC
                let hdr_len = skip_gzip_header(&payload[in_offset..], name)?;
                in_offset += hdr_len;
                crc.reset();
                decomp.reset(false);
            }
            Status::Ok | Status::BufError => {
                if consumed == 0 && produced == 0 {
                    anyhow::bail!("Truncated or corrupted gzip stream in '{name}'");
                }
            }
        }
    }
}

/// Closed error policy for malformed structure entries during batch/archive ingestion.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum P3dIngestErrorPolicy {
    /// Skip malformed or non-protein entries and record `skipped_entries` telemetry.
    #[default]
    SkipMalformedEntries = 0,
    /// Abort immediately on the first malformed structure entry.
    FailFastStrict = 1,
}

/// Configuration options for [`ingest_3d_path`], [`ingest_3d_paths`], and [`merge_p3d_vaults`].
#[derive(Clone, Debug)]
pub struct P3dIngestOptions {
    pub preset: Option<ProvenancePreset>,
    pub release_version: Option<String>,
    pub provenance_override: Option<DatasetProvenance>,
    pub source_override: Option<StructureSource>,
    pub license_override: Option<LicenseKind>,
    pub chain_filter: Option<char>,
    pub exclude_source: Option<StructureSource>,
    pub sifts_uniprot_tsv: Option<PathBuf>,
    pub sifts_taxonomy_tsv: Option<PathBuf>,
    pub header_codec: HeaderPageCodec,
    pub error_policy: P3dIngestErrorPolicy,
}

impl Default for P3dIngestOptions {
    fn default() -> Self {
        Self {
            preset: None,
            release_version: None,
            provenance_override: None,
            source_override: None,
            license_override: None,
            chain_filter: None,
            exclude_source: None,
            sifts_uniprot_tsv: None,
            sifts_taxonomy_tsv: None,
            header_codec: HeaderPageCodec::Lz4,
            error_policy: P3dIngestErrorPolicy::SkipMalformedEntries,
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct SiftsChainProvenance {
    first_modeled_polymer_seq: Option<i32>,
    seq_origin: SeqIdOrigin,
    has_explicit_db_align: bool,
}

#[derive(Clone, Debug)]
struct SiftsChainUniprotEntry {
    uniprot_accession: Box<str>,
    span_start_1based: Option<NonZeroU16>,
    res_beg: Option<i32>,
    pdb_beg: Option<i32>,
}

#[derive(Clone, Debug)]
struct SiftsChainTaxEntry {
    tax_id: TaxId,
    scientific_name: Box<str>,
}

/// Compact EBI SIFTS `(PDB_ID, CHAIN)` cross-reference lookup table (`INV-INGEST-OVER-STARTUP`).
#[derive(Default)]
struct SiftsCrossRefTable {
    uniprot_by_chain: std::collections::HashMap<u64, SiftsChainUniprotEntry>,
    taxonomy_by_chain: std::collections::HashMap<u64, SiftsChainTaxEntry>,
}

impl SiftsCrossRefTable {
    #[inline]
    fn pack_pdb_chain_key(pdb_id: &str, chain_id: &str) -> Option<u64> {
        let pdb_bytes = pdb_id.trim().as_bytes();
        let chain_bytes = chain_id.trim().as_bytes();
        if pdb_bytes.len() != 4 || chain_bytes.is_empty() || chain_bytes.len() > 4 {
            return None;
        }
        let mut buf = [0u8; 8];
        for (i, &b) in pdb_bytes.iter().enumerate() {
            buf[i] = b.to_ascii_uppercase();
        }
        for (i, &b) in chain_bytes.iter().enumerate() {
            buf[4 + i] = b;
        }
        Some(u64::from_le_bytes(buf))
    }

    #[inline]
    fn pack_accession_key(accession: &str) -> Option<u64> {
        let (pdb_part, chain_part) = accession.split_once('_')?;
        Self::pack_pdb_chain_key(pdb_part, chain_part)
    }

    fn open_tsv_reader(path: &Path) -> anyhow::Result<Box<dyn BufRead>> {
        let file = fs::File::open(path)
            .map_err(|e| anyhow::anyhow!("Failed to open SIFTS TSV '{}': {e}", path.display()))?;
        let mut reader = std::io::BufReader::with_capacity(64 * 1024, file);
        let peek = reader.fill_buf()?;
        let hint = path.file_name().and_then(|s| s.to_str());
        if CompressionWrapping::detect(hint, peek) == CompressionWrapping::Gzip {
            Ok(Box::new(std::io::BufReader::with_capacity(
                64 * 1024,
                flate2::bufread::MultiGzDecoder::new(reader),
            )))
        } else {
            Ok(Box::new(reader))
        }
    }

    fn load_from_options(options: &P3dIngestOptions) -> anyhow::Result<Self> {
        let mut table = Self::default();
        if let Some(ref unp_path) = options.sifts_uniprot_tsv {
            table.load_uniprot_tsv(unp_path)?;
        }
        if let Some(ref tax_path) = options.sifts_taxonomy_tsv {
            table.load_taxonomy_tsv(tax_path)?;
        }
        Ok(table)
    }

    fn load_uniprot_tsv(&mut self, path: &Path) -> anyhow::Result<()> {
        let mut reader = Self::open_tsv_reader(path)?;
        let mut line = String::new();
        while reader.read_line(&mut line)? > 0 {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                let mut cols = trimmed.split('\t');
                if let (Some(pdb_col), Some(chain_col), Some(sp_col)) =
                    (cols.next(), cols.next(), cols.next())
                    && !pdb_col.eq_ignore_ascii_case("PDB")
                    && let Some(key) = Self::pack_pdb_chain_key(pdb_col, chain_col)
                {
                    let sp_trimmed = sp_col.trim();
                    if !sp_trimmed.is_empty() && sp_trimmed != "?" && sp_trimmed != "." {
                        // Standard 9-column SIFTS: col3 = RES_BEG, col5 = PDB_BEG, col7 = SP_BEG;
                        // 4-column simplified TSV: col3 = SP_BEG (cols 4..8 absent).
                        let c3 = cols.next();
                        let _c4 = cols.next();
                        let c5 = cols.next();
                        let _c6 = cols.next();
                        let c7 = cols.next();
                        let (sp_beg_raw, res_beg, pdb_beg) = if let Some(sp7) = c7 {
                            (
                                sp7,
                                c3.and_then(|s| s.trim().parse::<i32>().ok()),
                                c5.and_then(|s| s.trim().parse::<i32>().ok()),
                            )
                        } else {
                            (c3.unwrap_or(""), None, None)
                        };
                        let sp_beg = sp_beg_raw
                            .trim()
                            .parse::<u16>()
                            .ok()
                            .and_then(NonZeroU16::new);
                        self.uniprot_by_chain
                            .entry(key)
                            .and_modify(|existing| {
                                if existing.uniprot_accession.as_ref() == sp_trimmed
                                    && let Some(new_beg) = sp_beg
                                    && existing.span_start_1based.is_none_or(|prev| new_beg < prev)
                                {
                                    existing.span_start_1based = Some(new_beg);
                                    existing.res_beg = res_beg;
                                    existing.pdb_beg = pdb_beg;
                                }
                            })
                            .or_insert_with(|| SiftsChainUniprotEntry {
                                uniprot_accession: sp_trimmed.into(),
                                span_start_1based: sp_beg,
                                res_beg,
                                pdb_beg,
                            });
                    }
                }
            }
            line.clear();
        }
        Ok(())
    }

    fn load_taxonomy_tsv(&mut self, path: &Path) -> anyhow::Result<()> {
        let mut reader = Self::open_tsv_reader(path)?;
        let mut line = String::new();
        while reader.read_line(&mut line)? > 0 {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                let mut cols = trimmed.split('\t');
                if let (Some(pdb_col), Some(chain_col), Some(tax_col)) =
                    (cols.next(), cols.next(), cols.next())
                    && !pdb_col.eq_ignore_ascii_case("PDB")
                    && let Some(key) = Self::pack_pdb_chain_key(pdb_col, chain_col)
                    && let Some(tax_id) = tax_col.trim().parse::<u32>().ok().and_then(TaxId::new)
                {
                    let sci_name = cols.next().map_or("", str::trim);
                    self.taxonomy_by_chain
                        .entry(key)
                        .or_insert_with(|| SiftsChainTaxEntry {
                            tax_id,
                            scientific_name: sci_name.into(),
                        });
                }
            }
            line.clear();
        }
        Ok(())
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.uniprot_by_chain.is_empty() && self.taxonomy_by_chain.is_empty()
    }

    #[inline]
    fn enrich_prepared_chain(
        &self,
        chain: &mut PreparedP3dChain,
        prov: Option<SiftsChainProvenance>,
    ) {
        if self.is_empty() {
            return;
        }
        let Some(key) = Self::pack_accession_key(&chain.accession) else {
            return;
        };
        if let Some(unp) = self.uniprot_by_chain.get(&key) {
            if chain
                .secondary_accession
                .as_deref()
                .is_none_or(str::is_empty)
            {
                chain.secondary_accession = Some(unp.uniprot_accession.to_string());
            }
            let allow_span_override = prov.map_or_else(
                || chain.span.start().get() == 0,
                |p| !p.has_explicit_db_align,
            );
            if allow_span_override && let Some(sp_beg) = unp.span_start_1based {
                let delta_lead = prov
                    .and_then(|p| {
                        let first_mod = p.first_modeled_polymer_seq?;
                        let sifts_beg = match p.seq_origin {
                            SeqIdOrigin::LabelPolySeq => unp.res_beg,
                            SeqIdOrigin::AuthorResSeq => unp.pdb_beg.or(unp.res_beg),
                        }?;
                        (first_mod >= sifts_beg)
                            .then(|| u16::try_from(first_mod - sifts_beg).ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                let sp_start_0based = sp_beg.get().saturating_sub(1).saturating_add(delta_lead);
                if let Some(updated_span) =
                    CanonicalSpan0::from_raw(sp_start_0based, chain.span.len_u16())
                {
                    chain.span = updated_span;
                }
            }
        }
        if let Some(tax) = self.taxonomy_by_chain.get(&key) {
            if chain.tax_id.is_none() {
                chain.tax_id = Some(tax.tax_id);
            }
            if !tax.scientific_name.is_empty() && !chain.description.contains("OS=") {
                use core::fmt::Write as _;
                let _ = write!(chain.description, " [OS={}]", tax.scientific_name);
            }
        }
    }
}

/// Telemetry and verification receipt returned by [`ingest_3d_path`].
#[derive(Clone, Debug)]
pub struct P3dIngestReport {
    pub files_processed: u64,
    pub num_chains: u64,
    pub num_conformations: u64,
    pub total_residues: u64,
    pub skipped_entries: u64,
    pub deduplicated_pdb_entries: u64,
    pub input_bytes: u64,
    pub output_p3d_bytes: u64,
    pub elapsed_secs: f64,
    pub sampled_rmsd_count: u64,
    pub mean_backbone_rmsd_angstroms: f32,
    pub max_backbone_rmsd_angstroms: f32,
    pub provenance: DatasetProvenance,
}

#[derive(Clone, Debug)]
struct RawArchiveEntry {
    name: String,
    payload: Vec<u8>,
}

struct DecodedBatchItem {
    chains: Vec<(PreparedP3dChain, SiftsChainProvenance)>,
    sampled_rmsd_sum: f64,
    sampled_rmsd_max: f32,
    sampled_rmsd_count: u64,
}

#[derive(Default)]
struct BatchMetricsAccumulator {
    files_processed: u64,
    total_residues: u64,
    num_conformations: u64,
    skipped_entries: u64,
    deduplicated_pdb_entries: u64,
    sampled_rmsd_sum: f64,
    sampled_rmsd_max: f32,
    sampled_rmsd_count: u64,
    sifts: SiftsCrossRefTable,
}

#[inline]
fn strip_structure_extensions(name: &str) -> Option<(&str, bool)> {
    let base = name.rsplit('/').next().unwrap_or(name);
    if base.starts_with('.') || base.starts_with("._") {
        return None;
    }
    let without_gz = base
        .strip_suffix(".gz")
        .or_else(|| base.strip_suffix(".GZ"))
        .unwrap_or(base);
    if let Some(stem) = without_gz
        .strip_suffix(".cif")
        .or_else(|| without_gz.strip_suffix(".CIF"))
        .or_else(|| without_gz.strip_suffix(".mmcif"))
        .or_else(|| without_gz.strip_suffix(".MMCIF"))
    {
        return Some((stem, true));
    }
    if let Some(stem) = without_gz
        .strip_suffix(".pdb")
        .or_else(|| without_gz.strip_suffix(".PDB"))
        .or_else(|| without_gz.strip_suffix(".ent"))
        .or_else(|| without_gz.strip_suffix(".ENT"))
    {
        return Some((stem, false));
    }
    if !without_gz.is_empty() && !without_gz.contains('.') {
        return Some((without_gz, false));
    }
    None
}

#[inline]
fn infer_source_from_path_hint(path: &Path) -> Option<StructureSource> {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if fname.contains("scope") {
        Some(StructureSource::Scope40)
    } else if fname.contains("swissprot") {
        Some(StructureSource::AfdbSwissProt)
    } else if fname.contains("up000")
        || fname.contains("proteome")
        || fname.contains("ecoli")
        || (fname.contains("afdb") && !fname.contains("swissprot"))
    {
        Some(StructureSource::AfdbProteome)
    } else if fname.contains("esm") {
        Some(StructureSource::EsmFold)
    } else if fname.contains("boltz") || fname.contains("openfold") {
        Some(StructureSource::BoltzOpenFold)
    } else if fname.contains("af3") || fname.contains("alphafold3") {
        Some(StructureSource::AlphaFold3)
    } else if fname.contains("pdb") || fname.contains("wwpdb") {
        Some(StructureSource::WwPdb)
    } else {
        None
    }
}

fn decode_structure_entry(
    entry: &RawArchiveEntry,
    measure_rmsd: bool,
    source_override: Option<StructureSource>,
    license_override: Option<LicenseKind>,
    chain_filter: Option<char>,
) -> anyhow::Result<DecodedBatchItem> {
    let parsed_chains = match CompressionWrapping::detect(Some(&entry.name), &entry.payload) {
        CompressionWrapping::Gzip => DECOMPRESS_SCRATCH.with(|cell| -> anyhow::Result<_> {
            let mut scratch = cell.borrow_mut();
            let (decomp, decompressed_buf) = &mut *scratch;
            let decomp_len =
                decompress_gzip_into(decomp, &entry.payload, decompressed_buf, &entry.name)?;
            let res = parse_structure_bytes(&decompressed_buf[..decomp_len], Some(&entry.name));
            if decompressed_buf.capacity() > DECOMPRESS_MAX_RETAINED_BYTES {
                decompressed_buf.clear();
                decompressed_buf.shrink_to(DECOMPRESS_SHRINK_TARGET_BYTES);
            }
            res
        })?,
        CompressionWrapping::Uncompressed => {
            parse_structure_bytes(&entry.payload, Some(&entry.name))?
        }
    };
    if parsed_chains.is_empty() {
        anyhow::bail!("No valid polypeptide backbone chains in '{}'", entry.name);
    }

    let mut out_chains = Vec::with_capacity(parsed_chains.len());
    let mut seen_entry_seqs: Vec<(u64, usize)> = Vec::with_capacity(parsed_chains.len());
    let mut sampled_rmsd_sum = 0.0f64;
    let mut sampled_rmsd_max = 0.0f32;
    let mut sampled_rmsd_count = 0u64;

    for mut parsed in parsed_chains {
        if let Some(ch_filter) = chain_filter
            && !parsed
                .chain_label
                .chars()
                .next()
                .is_some_and(|c| c.eq_ignore_ascii_case(&ch_filter))
        {
            continue;
        }
        if chain_filter.is_none()
            && let Some(model0) = parsed.models.first()
        {
            let seq_key = (
                pvault_core::types::SeqHash64::compute(&model0.residues).get(),
                model0.residues.len(),
            );
            if seen_entry_seqs.contains(&seq_key) {
                continue;
            }
            seen_entry_seqs.push(seq_key);
        }
        if let Some(src) = source_override {
            parsed.source = src;
        }
        let full_chain_len = parsed.full_chain_len;
        if let Some((chain_input, sifts_prov)) = convert_parsed_chain_to_p3d_input(
            parsed,
            measure_rmsd,
            &mut sampled_rmsd_sum,
            &mut sampled_rmsd_max,
            &mut sampled_rmsd_count,
        )? {
            out_chains.push((
                StructureVaultWriter::prepare_chain_input_with_license(
                    chain_input,
                    license_override,
                )?
                .with_full_chain_len(full_chain_len),
                sifts_prov,
            ));
        }
    }

    if out_chains.is_empty() {
        anyhow::bail!(
            "No chains within valid 16-bit residue span in '{}'",
            entry.name
        );
    }

    Ok(DecodedBatchItem {
        chains: out_chains,
        sampled_rmsd_sum,
        sampled_rmsd_max,
        sampled_rmsd_count,
    })
}

fn convert_parsed_chain_to_p3d_input(
    parsed: ParsedStructureChain,
    measure_rmsd: bool,
    sampled_rmsd_sum: &mut f64,
    sampled_rmsd_max: &mut f32,
    sampled_rmsd_count: &mut u64,
) -> anyhow::Result<Option<(P3dChainInput, SiftsChainProvenance)>> {
    let num_models = parsed.models.len();
    let mut models_iter = parsed.models.into_iter();
    let Some(model0) = models_iter.next() else {
        return Ok(None);
    };
    let sifts_prov = SiftsChainProvenance {
        first_modeled_polymer_seq: model0.first_modeled_polymer_seq,
        seq_origin: model0.seq_origin,
        has_explicit_db_align: model0.has_explicit_db_align,
    };
    let Ok(len_u16) = u16::try_from(model0.residues.len()) else {
        return Ok(None);
    };
    let span_start_0based = model0.span_start_1based.saturating_sub(1);
    let Some(span) = CanonicalSpan0::from_raw(span_start_0based, len_u16) else {
        return Ok(None);
    };

    let (state0_frame, q0) = model0.to_anchored_torsion_frame_for_source(parsed.source)?;
    if measure_rmsd {
        let recon = state0_frame.reconstruct_full(&model0.residues)?;
        let rmsd = compute_backbone_rmsd(&model0.atoms, &recon);
        *sampled_rmsd_sum += f64::from(rmsd);
        if rmsd > *sampled_rmsd_max {
            *sampled_rmsd_max = rmsd;
        }
        *sampled_rmsd_count += 1;
    }

    let states_3di = extract_3di_sequence_with_gaps(&model0.atoms, &model0.gap_runs);
    let mut variants = Vec::with_capacity(num_models.saturating_sub(1));
    for (v_idx, var_model) in models_iter.enumerate() {
        if var_model.residues.len() != model0.residues.len() {
            continue;
        }
        let q_var = var_model.quantize_quality(parsed.source);
        let var_frame = var_model
            .to_anchored_torsion_frame_with_reference_anchors(&state0_frame.anchor_residues)?
            .with_quality_q(q_var.quality_q.clone())?;
        let delta = ConformationDelta::extract(&state0_frame, &var_frame, 0)?;
        let cond_id = u16::try_from(v_idx + 1).unwrap_or(u16::MAX);
        variants.push(P3dVariantInput {
            delta,
            condition_dict_id: cond_id,
            source: parsed.source,
            mean_quality_q: q_var.col0_mean_q,
        });
    }

    Ok(Some((
        P3dChainInput {
            accession: parsed.primary_accession,
            secondary_accession: parsed.secondary_entry_code,
            description: parsed.description,
            tax_id: parsed.tax_id,
            residues: model0.residues,
            span,
            resolution: parsed.resolution,
            source: parsed.source,
            col0_quality_q: q0.col0_mean_q,
            col1_worst_quality_q: q0.col1_worst_q,
            states_3di,
            state0_frame,
            variants,
            bound_cofactors: parsed.bound_cofactors,
            cofactor_contact_positions: parsed.cofactor_contact_positions,
        },
        sifts_prov,
    )))
}

fn process_entry_batch(
    batch: &[RawArchiveEntry],
    options: &P3dIngestOptions,
    writer: &mut StructureVaultWriter,
    acc: &mut BatchMetricsAccumulator,
) -> anyhow::Result<()> {
    if batch.is_empty() {
        return Ok(());
    }
    acc.files_processed += batch.len() as u64;
    let sample_stride = if batch.len() <= 512 { 1 } else { 32 };
    let results: Vec<(usize, anyhow::Result<DecodedBatchItem>)> = batch
        .par_iter()
        .enumerate()
        .map(|(idx, entry)| {
            let measure_rmsd = (idx % sample_stride) == 0;
            (
                idx,
                decode_structure_entry(
                    entry,
                    measure_rmsd,
                    options.source_override,
                    options.license_override,
                    options.chain_filter,
                ),
            )
        })
        .collect();

    for (_idx, res) in results {
        match res {
            Ok(item) => {
                acc.sampled_rmsd_sum += item.sampled_rmsd_sum;
                if item.sampled_rmsd_max > acc.sampled_rmsd_max {
                    acc.sampled_rmsd_max = item.sampled_rmsd_max;
                }
                acc.sampled_rmsd_count += item.sampled_rmsd_count;
                let ref_table = pvault_storage::metadata::global_uniprot_reference();
                for (mut chain, sifts_prov) in item.chains {
                    acc.sifts
                        .enrich_prepared_chain(&mut chain, Some(sifts_prov));
                    chain.common.resolve_termini_with_ref(ref_table.as_deref());
                    acc.total_residues += u64::from(chain.span.len_u16());
                    acc.num_conformations += chain.num_conformations;
                    writer.add_prepared_chain(chain)?;
                }
            }
            Err(err) => {
                if options.error_policy == P3dIngestErrorPolicy::FailFastStrict {
                    return Err(err);
                }
                acc.skipped_entries += 1;
            }
        }
    }
    Ok(())
}

fn parse_tar_octal_u64(field: &[u8]) -> Option<u64> {
    if field.first().copied() == Some(0x80) {
        // GNU base-256 binary length extension
        let mut val = 0u64;
        for &b in &field[1..] {
            val = (val << 8) | u64::from(b);
        }
        return Some(val);
    }
    let trimmed_end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let s = std::str::from_utf8(&field[..trimmed_end]).ok()?.trim();
    if s.is_empty() {
        return Some(0);
    }
    u64::from_str_radix(s, 8).ok()
}

fn read_exact_or_eof<R: Read>(reader: &mut R, mut buf: &mut [u8]) -> std::io::Result<bool> {
    let mut total = 0usize;
    while !buf.is_empty() {
        match reader.read(buf) {
            Ok(0) => {
                if total == 0 {
                    return Ok(false);
                }
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "Truncated tar block",
                ));
            }
            Ok(n) => {
                total += n;
                buf = &mut buf[n..];
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn skip_bytes<R: BufRead>(reader: &mut R, mut to_skip: u64) -> std::io::Result<()> {
    while to_skip > 0 {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "Unexpected EOF while skipping tar member payload",
            ));
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Min with available slice length fits in usize"
        )]
        let step = (to_skip.min(avail.len() as u64)) as usize;
        reader.consume(step);
        to_skip -= step as u64;
    }
    Ok(())
}

fn stream_tar_archive<R: BufRead>(
    reader: &mut R,
    options: &P3dIngestOptions,
    writer: &mut StructureVaultWriter,
    acc: &mut BatchMetricsAccumulator,
) -> anyhow::Result<()> {
    let trigger = PvaultResourceConfig::global()
        .ingest
        .writer_encode_trigger();
    let mut batch: Vec<RawArchiveEntry> = Vec::with_capacity(1024);
    let mut batch_bytes: u64 = 0;
    let mut seen_cif_stems: HashSet<String> = HashSet::new();
    let mut next_long_name: Option<String> = None;
    let mut header = [0u8; 512];

    while read_exact_or_eof(reader, &mut header)? {
        if header.iter().all(|&b| b == 0) {
            break;
        }
        let Some(entry_size) = parse_tar_octal_u64(&header[124..136]) else {
            anyhow::bail!("Invalid octal size in tar header");
        };
        let aligned_size = align_up_u64(entry_size, 512);
        let typeflag = header[156];

        if typeflag == b'L' {
            // GNU LongLink filename block
            let sz = usize::try_from(entry_size)?;
            let mut name_buf = vec![0u8; sz];
            reader.read_exact(&mut name_buf)?;
            skip_bytes(reader, aligned_size - entry_size)?;
            let end = name_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_buf.len());
            next_long_name = Some(String::from_utf8_lossy(&name_buf[..end]).into_owned());
            continue;
        }

        let name = if let Some(long_name) = next_long_name.take() {
            long_name
        } else {
            let name_end = header[0..100].iter().position(|&b| b == 0).unwrap_or(100);
            let base_name = std::str::from_utf8(&header[0..name_end]).unwrap_or("");
            let prefix_end = header[345..500].iter().position(|&b| b == 0).unwrap_or(155);
            let prefix = std::str::from_utf8(&header[345..345 + prefix_end]).unwrap_or("");
            if prefix.is_empty() {
                base_name.to_owned()
            } else {
                format!("{prefix}/{base_name}")
            }
        };

        let is_regular_file = matches!(typeflag, 0 | b'0');
        if !is_regular_file || entry_size == 0 {
            skip_bytes(reader, aligned_size)?;
            continue;
        }

        let Some((stem, is_cif)) = strip_structure_extensions(&name) else {
            skip_bytes(reader, aligned_size)?;
            continue;
        };

        if is_cif {
            seen_cif_stems.insert(stem.to_owned());
        } else if seen_cif_stems.contains(stem) {
            // Prefer .cif.gz over duplicate .pdb.gz in EBI AlphaFold proteome tarballs
            acc.deduplicated_pdb_entries += 1;
            skip_bytes(reader, aligned_size)?;
            continue;
        }

        let payload_len = usize::try_from(entry_size)?;
        let mut payload = vec![0u8; payload_len];
        reader.read_exact(&mut payload)?;
        skip_bytes(reader, aligned_size - entry_size)?;

        batch_bytes += payload.len() as u64;
        batch.push(RawArchiveEntry { name, payload });

        if trigger.should_flush(batch_bytes, batch.len()) {
            process_entry_batch(&batch, options, writer, acc)?;
            batch.clear();
            batch_bytes = 0;
        }
    }

    if !batch.is_empty() {
        process_entry_batch(&batch, options, writer, acc)?;
    }
    Ok(())
}

/// Deterministic recursive scan summary for a 3D structure directory tree
/// (supporting both flat directories and divided 2-character `wwPDB` / `SCOPe` shard trees).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirectoryStructureScan {
    /// Deterministically ordered regular structure file paths after per-directory `.cif`-over-`.pdb` deduplication.
    pub files: Vec<PathBuf>,
    /// Exact sum of regular-file payload sizes (`st_size`) across `files`.
    pub total_bytes: u64,
    /// Number of `.pdb`/`.ent` files skipped because a matching `.cif`/`.mmcif` stem existed in the same directory.
    pub deduplicated_pdb_entries: u64,
    /// Structure files encountered with `st_size == 0` (e.g., evicted stubs or truncated downloads).
    pub zero_byte_files: Vec<PathBuf>,
}

/// Scans `dir` iteratively across nested non-hidden subdirectories without following directory symlinks,
/// deduplicating `.pdb`/`.ent` entries against `.cif`/`.mmcif` stems per parent directory and summing exact
/// regular-file `st_size` bytes.
pub fn scan_directory_structure_files(dir: &Path) -> anyhow::Result<DirectoryStructureScan> {
    let mut scan = DirectoryStructureScan::default();
    let mut dir_stack = vec![dir.to_path_buf()];

    while let Some(current_dir) = dir_stack.pop() {
        let mut regular_files: Vec<(PathBuf, u64)> = Vec::new();
        let mut subdirs: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(&current_dir)? {
            let entry = entry?;
            let fname_os = entry.file_name();
            let Some(fname) = fname_os.to_str() else {
                continue;
            };
            if fname.starts_with('.') {
                continue;
            }
            let path = entry.path();
            let ft = entry.file_type()?;
            if !ft.is_symlink() && ft.is_dir() {
                subdirs.push(path);
            } else if (ft.is_file() || (ft.is_symlink() && path.is_file()))
                && strip_structure_extensions(fname).is_some()
            {
                let byte_len = fs::metadata(&path)?.len();
                regular_files.push((path, byte_len));
            }
        }
        subdirs.sort();
        dir_stack.extend(subdirs.into_iter().rev());
        regular_files.sort_by(|a, b| a.0.cmp(&b.0));

        let mut cif_stems: HashSet<String> = HashSet::new();
        for (path, _) in &regular_files {
            if let Some(fname) = path.file_name().and_then(|s| s.to_str())
                && let Some((stem, true)) = strip_structure_extensions(fname)
            {
                cif_stems.insert(stem.to_owned());
            }
        }

        for (path, byte_len) in regular_files {
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some((stem, is_cif)) = strip_structure_extensions(fname) else {
                continue;
            };
            if !is_cif && cif_stems.contains(stem) {
                scan.deduplicated_pdb_entries += 1;
                continue;
            }
            if byte_len == 0 {
                scan.zero_byte_files.push(path.clone());
            }
            scan.total_bytes = scan.total_bytes.saturating_add(byte_len);
            scan.files.push(path);
        }
    }

    Ok(scan)
}

fn ingest_directory_batches(
    input_path: &Path,
    options: &P3dIngestOptions,
    writer: &mut StructureVaultWriter,
    acc: &mut BatchMetricsAccumulator,
) -> anyhow::Result<u64> {
    let scan = scan_directory_structure_files(input_path)?;
    if let Some(zero_path) = scan.zero_byte_files.first() {
        anyhow::bail!(
            "Structure input file is empty (0 bytes): {}",
            zero_path.display()
        );
    }
    acc.deduplicated_pdb_entries += scan.deduplicated_pdb_entries;
    let files = scan.files;
    let trigger = PvaultResourceConfig::global()
        .ingest
        .writer_encode_trigger();
    let mut batch = Vec::with_capacity(512);
    let mut batch_bytes = 0u64;
    let mut input_bytes = 0u64;

    for path_chunk in files.chunks(256) {
        let loaded: anyhow::Result<Vec<RawArchiveEntry>> = path_chunk
            .par_iter()
            .map(|fpath| {
                let payload = fs::read(fpath)?;
                let name = fpath
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("structure.cif")
                    .to_owned();
                Ok(RawArchiveEntry { name, payload })
            })
            .collect();
        for entry in loaded? {
            input_bytes += entry.payload.len() as u64;
            batch_bytes += entry.payload.len() as u64;
            batch.push(entry);
            if trigger.should_flush(batch_bytes, batch.len()) {
                process_entry_batch(&batch, options, writer, acc)?;
                batch.clear();
                batch_bytes = 0;
            }
        }
    }
    if !batch.is_empty() {
        process_entry_batch(&batch, options, writer, acc)?;
    }
    Ok(input_bytes)
}

fn ensure_output_does_not_alias_inputs(
    input_paths: &[PathBuf],
    output_path: &Path,
) -> anyhow::Result<()> {
    let out_canon = fs::canonicalize(output_path).ok();
    for inp in input_paths {
        if inp == output_path {
            anyhow::bail!(
                "Output path '{}' must not alias input path '{}'",
                output_path.display(),
                inp.display()
            );
        }
        if let (Some(oc), Ok(ic)) = (out_canon.as_ref(), fs::canonicalize(inp))
            && oc == &ic
        {
            anyhow::bail!(
                "Output path '{}' resolves to the same file as input path '{}'",
                output_path.display(),
                inp.display()
            );
        }
    }
    Ok(())
}

fn build_multi_artifact_topology(
    artifacts: &[OwnedInputArtifact],
) -> Option<OwnedInputLineageTopology> {
    if artifacts.is_empty() {
        return None;
    }
    if artifacts.len() == 1 {
        return Some(OwnedInputLineageTopology::SingleStream(
            artifacts[0].clone(),
        ));
    }
    let file_count = NonZeroU32::new(u32::try_from(artifacts.len()).unwrap_or(u32::MAX))
        .unwrap_or(NonZeroU32::MIN);
    let total_sum: u64 = artifacts
        .iter()
        .map(|a| a.byte_len.get())
        .fold(0u64, u64::saturating_add);
    let total_bytes = NonZeroU64::new(total_sum.max(1)).unwrap_or(NonZeroU64::MIN);
    let merkle_root = if artifacts.iter().all(|a| a.sha256.is_none()) {
        None
    } else {
        let mut hasher = Sha256Hasher::new();
        for art in artifacts {
            hasher.update(art.file_name.as_bytes());
            hasher.update(&art.byte_len.get().to_le_bytes());
            if let Some(d) = art.sha256 {
                hasher.update(&d.to_bytes());
            } else {
                hasher.update(&[0u8; 32]);
            }
        }
        Some(hasher.finalize())
    };
    Some(OwnedInputLineageTopology::StructureShards {
        file_count,
        total_bytes,
        merkle_root,
    })
}

fn resolve_ingest_provenance(
    lower_name: &str,
    is_multi_input: bool,
    options: &P3dIngestOptions,
    writer: &StructureVaultWriter,
    artifacts: &[OwnedInputArtifact],
) -> DatasetProvenance {
    let mut prov = if let Some(ref custom_prov) = options.provenance_override {
        custom_prov.clone()
    } else {
        let inferred_preset = options.preset.unwrap_or_else(|| {
            if is_multi_input {
                ProvenancePreset::UnifiedStructures3d
            } else if lower_name.contains("up000")
                || lower_name.contains("afdb")
                || lower_name.contains("alphafold")
                || lower_name.starts_with("af-")
                || writer
                    .first_chain_source()
                    .is_some_and(StructureSource::is_afdb)
            {
                ProvenancePreset::AlphaFoldDbV4
            } else {
                ProvenancePreset::WwPdb
            }
        });
        let release = options
            .release_version
            .clone()
            .unwrap_or_else(|| match inferred_preset {
                ProvenancePreset::AlphaFoldDbV4 => "v4".to_owned(),
                ProvenancePreset::WwPdb => "wwpdb".to_owned(),
                ProvenancePreset::UnifiedStructures3d => "unified".to_owned(),
                _ => "1.0".to_owned(),
            });
        DatasetProvenance::from_preset(inferred_preset, release)
    };
    prov.ingested_at_unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    if let Some(topology) = build_multi_artifact_topology(artifacts) {
        prov.merkle_root_sha256 = topology.compute_merkle_root();
        prov.topology = Some(topology);
    }
    prov.biological_content_digest = writer.compute_biological_content_digest();
    prov
}

fn ingest_single_input_path(
    input_path: &Path,
    options: &P3dIngestOptions,
    writer: &mut StructureVaultWriter,
    acc: &mut BatchMetricsAccumulator,
    artifacts: &mut Vec<OwnedInputArtifact>,
) -> anyhow::Result<u64> {
    let mut scoped_opts = options.clone();
    if scoped_opts.source_override.is_none() {
        scoped_opts.source_override = infer_source_from_path_hint(input_path);
    }
    let file_name_str = input_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("structures");
    let lower_name = file_name_str.to_ascii_lowercase();
    let ext = input_path.extension().and_then(|s| s.to_str());
    let is_tar = ext
        .is_some_and(|e| e.eq_ignore_ascii_case("tar") || e.eq_ignore_ascii_case("tgz"))
        || lower_name.ends_with(".tar.gz");

    if input_path.is_dir() {
        ingest_directory_batches(input_path, &scoped_opts, writer, acc)
    } else if is_tar {
        let bytes = fs::metadata(input_path).map_or(0, |m| m.len());
        let mut stream = BufferedFileStream::open(input_path)?;
        stream_tar_archive(&mut stream, &scoped_opts, writer, acc)?;
        artifacts.push(lookup_or_hash_input_artifact(input_path));
        Ok(bytes)
    } else {
        let payload = fs::read(input_path)?;
        let bytes = payload.len() as u64;
        let artifact = record_in_memory_input_artifact(input_path, &payload);
        let batch = vec![RawArchiveEntry {
            name: file_name_str.to_owned(),
            payload,
        }];
        process_entry_batch(&batch, &scoped_opts, writer, acc)?;
        artifacts.push(artifact);
        Ok(bytes)
    }
}

/// High-throughput parallel 3D structure ingestion from one or more `.cif`/`.pdb`/`.gz` files,
/// directories of structure files, or `.tar`/`.tar.gz` proteome archives into a single atomic `.p3d`
/// Orthogonal Structural Vault.
pub fn ingest_3d_paths(
    input_paths: &[PathBuf],
    output_path: &Path,
    options: &P3dIngestOptions,
) -> anyhow::Result<P3dIngestReport> {
    if input_paths.is_empty() {
        anyhow::bail!("At least one --input path is required for ingest_3d_paths");
    }
    ensure_output_does_not_alias_inputs(input_paths, output_path)?;

    let t0 = Instant::now();
    let spool_dir = output_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let mut writer = StructureVaultWriter::new()
        .with_header_codec(options.header_codec)
        .with_spool_dir(spool_dir);
    let mut acc = BatchMetricsAccumulator {
        sifts: SiftsCrossRefTable::load_from_options(options)?,
        ..BatchMetricsAccumulator::default()
    };
    let mut total_input_bytes = 0u64;
    let mut artifacts = Vec::with_capacity(input_paths.len());

    for input_path in input_paths {
        total_input_bytes +=
            ingest_single_input_path(input_path, options, &mut writer, &mut acc, &mut artifacts)?;
    }

    if writer.num_chains() == 0 {
        anyhow::bail!("No valid 3D polypeptide chains found in input path(s)");
    }

    writer.resolve_staged_chain_termini(
        pvault_storage::metadata::global_uniprot_reference().as_deref(),
    );

    let first_lower = input_paths[0]
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("structures")
        .to_ascii_lowercase();
    let prov = resolve_ingest_provenance(
        &first_lower,
        input_paths.len() > 1,
        options,
        &writer,
        &artifacts,
    );
    writer.set_provenance(prov.clone());
    writer.finish(output_path)?;

    let hot_p3d_bytes = fs::metadata(output_path).map_or(0, |m| m.len());
    let pack_p3d_bytes = fs::metadata(p3d_pack_companion_path(output_path)).map_or(0, |m| m.len());
    let output_p3d_bytes = hot_p3d_bytes + pack_p3d_bytes;
    let num_chains = writer.num_chains() as u64;
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "Mean RMSD in Angstroms fits in f32"
    )]
    let mean_rmsd = if acc.sampled_rmsd_count > 0 {
        (acc.sampled_rmsd_sum / (acc.sampled_rmsd_count as f64)) as f32
    } else {
        0.0
    };

    Ok(P3dIngestReport {
        files_processed: acc.files_processed,
        num_chains,
        num_conformations: acc.num_conformations,
        total_residues: acc.total_residues,
        skipped_entries: acc.skipped_entries,
        deduplicated_pdb_entries: acc.deduplicated_pdb_entries,
        input_bytes: total_input_bytes,
        output_p3d_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        sampled_rmsd_count: acc.sampled_rmsd_count,
        mean_backbone_rmsd_angstroms: mean_rmsd,
        max_backbone_rmsd_angstroms: acc.sampled_rmsd_max,
        provenance: prov,
    })
}

/// High-throughput parallel 3D structure ingestion from a single `.cif`/`.pdb`/`.gz` file,
/// directory of structure files, or `.tar`/`.tar.gz` proteome archive (e.g. `UP000000625_83333_ECOLI_v4.tar`)
/// into an atomic `.p3d` Orthogonal Structural Vault.
pub fn ingest_3d_path(
    input_path: &Path,
    output_path: &Path,
    options: &P3dIngestOptions,
) -> anyhow::Result<P3dIngestReport> {
    ingest_3d_paths(&[input_path.to_path_buf()], output_path, options)
}

struct ScopedP3dMergeSequentialGuard {
    reader: StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
}

impl ScopedP3dMergeSequentialGuard {
    fn new(reader: StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>) -> Self {
        reader
            .storage()
            .advise_pack_access(AccessPatternHint::Sequential);
        reader
            .metadata()
            .advise_cold_pack_access(AccessPatternHint::Sequential);
        Self { reader }
    }

    #[inline]
    const fn reader(&self) -> &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage> {
        &self.reader
    }
}

impl Drop for ScopedP3dMergeSequentialGuard {
    fn drop(&mut self) {
        self.reader.storage().advise_pack_dontneed(0, usize::MAX);
        self.reader
            .storage()
            .advise_pack_access(AccessPatternHint::RestoreRandom);
        self.reader
            .metadata()
            .advise_cold_pack_access(AccessPatternHint::RestoreRandom);
    }
}

fn is_conformation_dir_strictly_monotonic(
    confs: &[pvault_core::types::RawConformationEntry],
    expected_payload_bytes: u64,
) -> bool {
    let mut cursor = 64u64;
    for conf in confs {
        if conf.frame_offset != cursor {
            return false;
        }
        let len = u64::from(conf.total_frame_byte_len());
        if len == 0 {
            return false;
        }
        let Some(next) = cursor.checked_add(len) else {
            return false;
        };
        cursor = next;
    }
    cursor == 64u64.saturating_add(expected_payload_bytes)
}

fn build_pre_encoded_chain_confs(
    reader: &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    entry: &pvault_core::types::RawP3dChainEntry,
    conf_count: u16,
    confs: &[pvault_core::types::RawConformationEntry],
    chain_source: StructureSource,
) -> anyhow::Result<Vec<PreEncodedConformationFrame>> {
    let conf_range = entry.conf_id_range(conf_count);
    let start = conf_range.start as usize;
    let end = conf_range.end as usize;
    let slice = confs
        .get(start..end)
        .ok_or_else(|| anyhow::anyhow!("Conformation range {start}..{end} out of bounds"))?;
    let mut out = Vec::with_capacity(slice.len());
    for (idx, vc) in slice.iter().enumerate() {
        let extent = vc
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid conformation frame_extent at index {idx}"))?;
        let bytes = reader.storage().fetch_extent(extent)?;
        out.push(PreEncodedConformationFrame {
            condition_dict_id: if idx == 0 { 0 } else { vc.condition_dict_id },
            source: if idx == 0 {
                chain_source
            } else {
                vc.source().unwrap_or(chain_source)
            },
            mean_quality_q: vc.mean_quality_q,
            bytes,
        });
    }
    Ok(out)
}

fn prepare_multi_conf_merged_chain(
    reader: &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    cid: P3dChainId,
    entry: &pvault_core::types::RawP3dChainEntry,
    conf_count: u16,
    confs: &[pvault_core::types::RawConformationEntry],
    source: StructureSource,
    license: LicenseKind,
) -> anyhow::Result<PreparedP3dChain> {
    let resolved = reader.load_chain(cid)?;
    let conf_range = entry.conf_id_range(conf_count);
    let var_confs = &confs[(conf_range.start as usize) + 1..conf_range.end as usize];
    let variants = resolved
        .ensemble
        .variant_deltas
        .into_iter()
        .zip(var_confs)
        .map(|(delta, vc)| P3dVariantInput {
            delta,
            condition_dict_id: vc.condition_dict_id,
            source: vc.source().unwrap_or(source),
            mean_quality_q: vc.mean_quality_q,
        })
        .collect();

    StructureVaultWriter::prepare_chain_input_with_license(
        P3dChainInput {
            accession: resolved.accession,
            secondary_accession: resolved.secondary_accession,
            description: resolved.description,
            tax_id: resolved.tax_id,
            residues: resolved.residues,
            span: resolved.span,
            resolution: resolved.resolution,
            source,
            col0_quality_q: resolved.col0_quality_q,
            col1_worst_quality_q: resolved.col1_worst_quality_q,
            states_3di: resolved.states_3di,
            state0_frame: resolved.ensemble.state0,
            variants,
            bound_cofactors: resolved.bound_cofactors,
            cofactor_contact_positions: resolved.cofactor_contact_positions,
        },
        Some(license),
    )
}

struct PreMergeChainState<'a> {
    orig_termini: Option<pvault_core::types::SequenceTermini>,
    raw_source: StructureSource,
    pre_sifts_span: CanonicalSpan0,
    pre_sifts_sec: Option<&'a str>,
    pre_sifts_desc: &'a str,
}

fn resolve_merged_chain_termini(
    prepared: &mut PreparedP3dChain,
    pre: &PreMergeChainState<'_>,
    ref_table: Option<&pvault_storage::metadata::UniProtReferenceTable>,
) {
    let sifts_changed = prepared.span != pre.pre_sifts_span
        || prepared.secondary_accession.as_deref() != pre.pre_sifts_sec
        || prepared.description != pre.pre_sifts_desc;
    let ref_matches = ref_table.is_some_and(|rt| {
        rt.lookup_p3d_chain(
            &prepared.accession,
            prepared.secondary_accession.as_deref(),
            &prepared.description,
        )
        .is_some()
    });
    if let Some(prev) = pre.orig_termini
        && !sifts_changed
        && prepared.source == pre.raw_source
        && !ref_matches
    {
        prepared.common.termini = prev;
    } else {
        prepared.common.resolve_termini_with_ref(ref_table);
    }
}

struct ZeroRedecodeChainCtx {
    cid: P3dChainId,
    c_idx: usize,
    seq_hash: pvault_core::types::SeqHash64,
    span: CanonicalSpan0,
    source: StructureSource,
    license: LicenseKind,
    orig_termini: Option<pvault_core::types::SequenceTermini>,
}

fn build_zero_redecode_merged_chain(
    reader: &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    entry: &pvault_core::types::RawP3dChainEntry,
    ctx: &ZeroRedecodeChainCtx,
) -> anyhow::Result<PreparedP3dChain> {
    let view = reader.index_view();
    let soa = view.soa_3d();
    let conf_count = soa.conf_count(ctx.c_idx);
    let pre_encoded_confs =
        build_pre_encoded_chain_confs(reader, entry, conf_count, view.confs(), ctx.source)?;
    let (packed_3di_slice, _) = reader.chain_3di_packed(ctx.cid)?;
    let residues = reader.unpack_chain_residues(ctx.cid)?;
    let cid_u32 = ctx.cid.get();
    let sid =
        SeqId::new(cid_u32).ok_or_else(|| anyhow::anyhow!("Invalid SeqId for chain {cid_u32}"))?;
    let (accession, description) = reader
        .metadata()
        .get_header(sid)
        .unwrap_or_else(|_| (format!("chain_{cid_u32}"), String::new()));

    Ok(PreparedP3dChain {
        common: pvault_storage::p3d::P3dChainCommon {
            accession,
            secondary_accession: reader.secondary_accession(ctx.cid).map(str::to_owned),
            description,
            tax_id: reader.metadata().seq_tax_id(sid),
            seq_hash: ctx.seq_hash,
            span: ctx.span,
            full_chain_len: 0,
            termini: ctx
                .orig_termini
                .unwrap_or(pvault_core::types::SequenceTermini::NONE),
            resolution: soa.resolution(ctx.c_idx),
            source: ctx.source,
            license: ctx.license,
            col0_quality_q: soa.mean_plddt_q(ctx.c_idx),
            col1_worst_quality_q: soa.min_plddt_q(ctx.c_idx),
            helix_pct_q: soa.helix_pct_q(ctx.c_idx),
            sheet_pct_q: soa.sheet_pct_q(ctx.c_idx),
            coil_pct_q: soa.coil_pct_q(ctx.c_idx),
            packed_3di: packed_3di_slice.to_vec(),
            residues,
            bound_cofactors: soa.chain_cofactors(ctx.c_idx),
            cofactor_contact_positions: soa.chain_cofactor_contact_positions(ctx.c_idx).to_vec(),
            gap_runs: soa.chain_gap_runs(ctx.c_idx).to_vec(),
        },
        state0: pvault_storage::p3d::PreparedState0Payload::PreEncodedConfs(pre_encoded_confs),
        num_conformations: u64::from(conf_count),
    })
}

struct MergeVaultChainSink<'a> {
    writer: &'a mut StructureVaultWriter,
    sifts: &'a SiftsCrossRefTable,
    total_residues: &'a mut u64,
    num_conformations: &'a mut u64,
    preserve_multi_conf_bytes: bool,
}

fn append_vault_chains_to_writer(
    reader: &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    path_source_hint: Option<StructureSource>,
    options: &P3dIngestOptions,
    sink: &mut MergeVaultChainSink<'_>,
) -> anyhow::Result<()> {
    let view = reader.index_view();
    let chains = view.chains();
    let confs = view.confs();
    let soa = view.soa_3d();
    let ref_table = pvault_storage::metadata::global_uniprot_reference();

    for (c_idx, entry) in chains.iter().enumerate() {
        let cid_u32 = u32::try_from(c_idx)?;
        let (Some(cid), Some(seq_hash), Some(span)) = (
            P3dChainId::new(cid_u32),
            entry.seq_hash(),
            entry.residue_span(),
        ) else {
            continue;
        };

        let raw_source = soa.source(c_idx).unwrap_or(StructureSource::AfdbSwissProt);
        let source = if let Some(over) = options.source_override {
            over
        } else if !soa.has_explicit_license_column()
            && let Some(hint) = path_source_hint
        {
            hint
        } else {
            raw_source
        };
        if options.exclude_source == Some(source) {
            continue;
        }
        let license = options.license_override.unwrap_or_else(|| {
            if soa.has_explicit_license_column() {
                soa.license_kind(c_idx)
                    .unwrap_or_else(|| source.default_license_kind())
            } else {
                source.default_license_kind()
            }
        });

        let orig_termini = reader.chain_termini(cid);
        let conf_count = soa.conf_count(c_idx);
        let mut prepared = if conf_count == 1 || sink.preserve_multi_conf_bytes {
            build_zero_redecode_merged_chain(
                reader,
                entry,
                &ZeroRedecodeChainCtx {
                    cid,
                    c_idx,
                    seq_hash,
                    span,
                    source,
                    license,
                    orig_termini,
                },
            )?
        } else {
            prepare_multi_conf_merged_chain(reader, cid, entry, conf_count, confs, source, license)?
        };
        let pre_sifts_span = prepared.span;
        let pre_sifts_sec = prepared.secondary_accession.clone();
        let pre_sifts_desc = prepared.description.clone();
        sink.sifts.enrich_prepared_chain(&mut prepared, None);
        resolve_merged_chain_termini(
            &mut prepared,
            &PreMergeChainState {
                orig_termini,
                raw_source,
                pre_sifts_span,
                pre_sifts_sec: pre_sifts_sec.as_deref(),
                pre_sifts_desc: &pre_sifts_desc,
            },
            ref_table.as_deref(),
        );
        *sink.total_residues += u64::from(prepared.span.len_u16());
        *sink.num_conformations += prepared.num_conformations;
        sink.writer.add_prepared_chain(prepared)?;
    }
    Ok(())
}

fn configure_merge_writer_fast_paths(
    guards: &[ScopedP3dMergeSequentialGuard],
    options: &P3dIngestOptions,
    writer: &mut StructureVaultWriter,
) -> bool {
    let mut canonical_rans_tables = None;
    let mut preserve_multi_conf_bytes = true;
    for guard in guards {
        let hdr = guard.reader().index_view().header();
        let tables = hdr.global_rans_cdfs;
        if hdr.num_conformations > hdr.num_chains {
            if let Some(ref existing) = canonical_rans_tables {
                if bytemuck::bytes_of(existing) != bytemuck::bytes_of(&tables) {
                    preserve_multi_conf_bytes = false;
                }
            } else {
                canonical_rans_tables = Some(tables);
            }
        }
    }
    if canonical_rans_tables.is_none()
        && let Some(first) = guards.first()
    {
        canonical_rans_tables = Some(first.reader().index_view().header().global_rans_cdfs);
    }
    if preserve_multi_conf_bytes && let Some(tables) = canonical_rans_tables {
        writer.set_preserved_rans_tables(tables);
    }

    if guards.len() == 1 && options.exclude_source.is_none() {
        let reader = guards[0].reader();
        let view = reader.index_view();
        let conf_desc = view.header().descriptor(P3dSectionKind::ConformationArena);
        if is_conformation_dir_strictly_monotonic(view.confs(), conf_desc.byte_len) {
            writer.enable_direct_pack_splice(
                reader.storage().pack_file_path(),
                conf_desc.byte_len,
                conf_desc.crc32c,
            );
        }
    }
    preserve_multi_conf_bytes
}

/// Zero-redecode merge of multiple existing `.p3d` Structural Vaults into a single unified `.p3d`
/// container (`INV-MERGE-3D-ZERO-REDECODE`, `INV-P3D-SEQUENTIAL-PACK-IO`).
///
/// Copies pre-encoded `AnchoredTorsionFrame` (`State 0`) and compatible rANS `ConformationDelta`
/// frames directly from each source `.p3d.pack` and 5-bit `packed_3di` slices from Section 3 without
/// re-running `NeRF` coordinate reconstruction or `3Di` extraction.
pub fn merge_p3d_vaults(
    input_vaults: &[PathBuf],
    output_path: &Path,
    options: &P3dIngestOptions,
) -> anyhow::Result<P3dIngestReport> {
    if input_vaults.is_empty() {
        anyhow::bail!("At least one --input .p3d vault is required for merge_p3d_vaults");
    }
    ensure_output_does_not_alias_inputs(input_vaults, output_path)?;

    let t0 = Instant::now();
    let sifts = SiftsCrossRefTable::load_from_options(options)?;
    let spool_dir = output_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let mut writer = StructureVaultWriter::new()
        .with_header_codec(options.header_codec)
        .with_spool_dir(spool_dir);

    let mut total_input_bytes = 0u64;
    let mut total_residues = 0u64;
    let mut num_conformations = 0u64;
    let mut artifacts = Vec::with_capacity(input_vaults.len());
    let mut first_vault_prov: Option<DatasetProvenance> = None;

    let mut guards = Vec::with_capacity(input_vaults.len());
    for vault_path in input_vaults {
        for qpath in p3d_companion_quartet_paths(vault_path) {
            total_input_bytes =
                total_input_bytes.saturating_add(fs::metadata(&qpath).map_or(0, |m| m.len()));
        }
        let reader = StructureVaultReader::open_path_for_merge(vault_path)?;
        guards.push(ScopedP3dMergeSequentialGuard::new(reader));
    }

    let preserve_multi_conf_bytes =
        configure_merge_writer_fast_paths(&guards, options, &mut writer);

    for (vault_idx, (vault_path, guard)) in input_vaults.iter().zip(guards.iter()).enumerate() {
        let reader = guard.reader();
        let vault_prov = reader.provenance();
        let preserve_single_topology = input_vaults.len() == 1 && vault_prov.topology.is_some();
        if !preserve_single_topology {
            artifacts.push(lookup_or_hash_input_artifact(vault_path));
        }
        if first_vault_prov.is_none() {
            first_vault_prov = Some(vault_prov);
        }
        let mut vault_opts = options.clone();
        if vault_idx > 0 && input_vaults.len() > 1 {
            vault_opts.exclude_source = None;
        }
        let mut sink = MergeVaultChainSink {
            writer: &mut writer,
            sifts: &sifts,
            total_residues: &mut total_residues,
            num_conformations: &mut num_conformations,
            preserve_multi_conf_bytes,
        };
        append_vault_chains_to_writer(
            reader,
            infer_source_from_path_hint(vault_path),
            &vault_opts,
            &mut sink,
        )?;
    }

    if writer.num_chains() == 0 {
        anyhow::bail!("No chains found in input .p3d vault(s)");
    }

    let first_lower = input_vaults[0]
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("structures")
        .to_ascii_lowercase();
    let mut effective_opts = options.clone();
    if input_vaults.len() == 1 && effective_opts.provenance_override.is_none() {
        effective_opts.provenance_override = first_vault_prov;
    }
    let prov = resolve_ingest_provenance(
        &first_lower,
        input_vaults.len() > 1,
        &effective_opts,
        &writer,
        &artifacts,
    );
    writer.set_provenance(prov.clone());
    writer.finish(output_path)?;
    drop(guards);

    let hot_p3d_bytes = fs::metadata(output_path).map_or(0, |m| m.len());
    let pack_p3d_bytes = fs::metadata(p3d_pack_companion_path(output_path)).map_or(0, |m| m.len());
    let output_p3d_bytes = hot_p3d_bytes + pack_p3d_bytes;

    Ok(P3dIngestReport {
        files_processed: input_vaults.len() as u64,
        num_chains: writer.num_chains() as u64,
        num_conformations,
        total_residues,
        skipped_entries: 0,
        deduplicated_pdb_entries: 0,
        input_bytes: total_input_bytes,
        output_p3d_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        sampled_rmsd_count: 0,
        mean_backbone_rmsd_angstroms: 0.0,
        max_backbone_rmsd_angstroms: 0.0,
        provenance: prov,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use pvault_3d::nerf::AnchoredTorsionFrame;
    use std::io::Write;

    #[test]
    fn test_decompress_gzip_into_single_and_multi_member_and_truncated() {
        let mut decomp = Decompress::new(false);
        let mut out = Vec::new();

        // 1. Single-member high-compression ratio (> 8x) payload
        let raw_a = vec![b'A'; 200_000];
        let mut enc_a = GzEncoder::new(Vec::new(), Compression::fast());
        enc_a.write_all(&raw_a).unwrap();
        let gz_a = enc_a.finish().unwrap();

        let len_a = decompress_gzip_into(&mut decomp, &gz_a, &mut out, "single.cif.gz").unwrap();
        assert_eq!(&out[..len_a], &raw_a[..]);

        // 2. Concatenated multi-member gzip stream
        let raw_b = b"data_TEST\n_entry.id TEST\n";
        let mut enc_b = GzEncoder::new(Vec::new(), Compression::fast());
        enc_b.write_all(raw_b).unwrap();
        let gz_b = enc_b.finish().unwrap();

        let mut multi_gz = gz_a.clone();
        multi_gz.extend_from_slice(&gz_b);
        let len_multi =
            decompress_gzip_into(&mut decomp, &multi_gz, &mut out, "multi.cif.gz").unwrap();
        assert_eq!(len_multi, raw_a.len() + raw_b.len());
        assert_eq!(&out[..raw_a.len()], &raw_a[..]);
        assert_eq!(&out[raw_a.len()..len_multi], &raw_b[..]);

        // 3. Truncated gzip stream fails deterministically without hanging
        let truncated = &gz_a[..gz_a.len() / 2];
        assert!(decompress_gzip_into(&mut decomp, truncated, &mut out, "trunc.cif.gz").is_err());

        // 4. Single corrupted byte in stored DEFLATE payload with matching ISIZE fails closed with CRC32 mismatch
        let raw_stored = b"data_CRC_TEST\n_entry.id 1TST\n";
        let mut crc_stored = Crc::new();
        crc_stored.update(raw_stored);
        let len_u16 = u16::try_from(raw_stored.len()).unwrap();
        let nlen_u16 = !len_u16;
        let mut gz_stored = vec![0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0x03];
        gz_stored.push(0x01); // BFINAL=1, BTYPE=00 (stored uncompressed block)
        gz_stored.extend_from_slice(&len_u16.to_le_bytes());
        gz_stored.extend_from_slice(&nlen_u16.to_le_bytes());
        gz_stored.extend_from_slice(raw_stored);
        gz_stored.extend_from_slice(&crc_stored.sum().to_le_bytes());
        let isize_u32 = u32::try_from(raw_stored.len()).unwrap();
        gz_stored.extend_from_slice(&isize_u32.to_le_bytes());

        // Baseline stored block succeeds
        let ok_len =
            decompress_gzip_into(&mut decomp, &gz_stored, &mut out, "stored_ok.cif.gz").unwrap();
        assert_eq!(&out[..ok_len], raw_stored);

        // Corrupt 1 literal payload byte (ISIZE still matches!)
        let mut gz_bad_payload = gz_stored.clone();
        gz_bad_payload[15] ^= 0x01;
        let err_payload =
            decompress_gzip_into(&mut decomp, &gz_bad_payload, &mut out, "bad_pay.cif.gz")
                .unwrap_err();
        assert!(
            err_payload.to_string().contains("CRC32 mismatch"),
            "Expected CRC32 mismatch error, got: {err_payload}"
        );

        // Corrupt 1 byte in stored CRC32 trailer (ISIZE still matches!)
        let mut gz_bad_crc = gz_stored;
        let crc_offset = gz_bad_crc.len() - 8;
        gz_bad_crc[crc_offset] ^= 0x01;
        let err_crc =
            decompress_gzip_into(&mut decomp, &gz_bad_crc, &mut out, "bad_crc.cif.gz").unwrap_err();
        assert!(
            err_crc.to_string().contains("CRC32 mismatch"),
            "Expected CRC32 mismatch error, got: {err_crc}"
        );
    }

    #[test]
    fn test_decode_structure_entry_deduplicates_homooligomer_chains() {
        let multi_chain_cif = br"data_1TST
_entry.id 1TST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 N N . ALA A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 5 C CA . ALA A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 6 C C . ALA A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 7 N N . SER A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 8 C CA . SER A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 9 C C . SER A 3 ? 17.212 8.818 -3.922 20.00 1
ATOM 10 N N . MET B 1 ? 32.686 15.247 -3.772 20.00 1
ATOM 11 C CA . MET B 1 ? 31.336 14.934 -4.298 20.00 1
ATOM 12 C C . MET B 1 ? 30.839 13.681 -3.599 20.00 1
ATOM 13 N N . ALA B 2 ? 29.671 13.715 -2.955 20.00 1
ATOM 14 C CA . ALA B 2 ? 29.060 12.506 -2.402 20.00 1
ATOM 15 C C . ALA B 2 ? 28.405 11.716 -3.546 20.00 1
ATOM 16 N N . SER B 3 ? 28.923 10.532 -3.860 20.00 1
ATOM 17 C CA . SER B 3 ? 28.248 9.584 -4.743 20.00 1
ATOM 18 C C . SER B 3 ? 27.212 8.818 -3.922 20.00 1
ATOM 19 N N . MET C 1 ? 42.686 15.247 -3.772 20.00 1
ATOM 20 C CA . MET C 1 ? 41.336 14.934 -4.298 20.00 1
ATOM 21 C C . MET C 1 ? 40.839 13.681 -3.599 20.00 1
ATOM 22 N N . ALA C 2 ? 39.671 13.715 -2.955 20.00 1
ATOM 23 C CA . ALA C 2 ? 39.060 12.506 -2.402 20.00 1
ATOM 24 C C . ALA C 2 ? 38.405 11.716 -3.546 20.00 1
ATOM 25 N N . VAL C 3 ? 38.923 10.532 -3.860 20.00 1
ATOM 26 C CA . VAL C 3 ? 38.248 9.584 -4.743 20.00 1
ATOM 27 C C . VAL C 3 ? 37.212 8.818 -3.922 20.00 1
";
        let entry = RawArchiveEntry {
            name: "1tst.cif".to_owned(),
            payload: multi_chain_cif.to_vec(),
        };
        // Without chain_filter: identical chain B (MAS) is deduplicated; distinct chain C (MAV) is kept
        let decoded =
            decode_structure_entry(&entry, false, Some(StructureSource::WwPdb), None, None)
                .unwrap();
        assert_eq!(decoded.chains.len(), 2);
        assert_eq!(decoded.chains[0].0.common.accession, "1TST_A");
        assert_eq!(decoded.chains[1].0.common.accession, "1TST_C");

        // With explicit chain_filter = Some('B'): chain B is explicitly selected
        let decoded_b =
            decode_structure_entry(&entry, false, Some(StructureSource::WwPdb), None, Some('B'))
                .unwrap();
        assert_eq!(decoded_b.chains.len(), 1);
        assert_eq!(decoded_b.chains[0].0.common.accession, "1TST_B");
    }

    #[test]
    fn test_merge_p3d_vaults_single_input_preserves_multi_source_topology_and_persists_stats() {
        let dir = tempfile::tempdir().unwrap();
        let cif_a = dir.path().join("1tst.cif");
        let cif_b = dir.path().join("2tst.cif");
        let payload_a = br"data_1TST
_entry.id 1TST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 N N . ALA A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 5 C CA . ALA A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 6 C C . ALA A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 7 N N . SER A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 8 C CA . SER A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 9 C C . SER A 3 ? 17.212 8.818 -3.922 20.00 1
";
        let payload_b = br"data_2TST
_entry.id 2TST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 N N . ALA A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 5 C CA . ALA A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 6 C C . ALA A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 7 N N . VAL A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 8 C CA . VAL A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 9 C C . VAL A 3 ? 17.212 8.818 -3.922 20.00 1
";
        fs::write(&cif_a, payload_a).unwrap();
        fs::write(&cif_b, payload_b).unwrap();

        let shard_a = dir.path().join("shard_a.p3d");
        let shard_b = dir.path().join("shard_b.p3d");
        let opts = P3dIngestOptions::default();
        ingest_3d_paths(&[cif_a], &shard_a, &opts).unwrap();
        ingest_3d_paths(&[cif_b], &shard_b, &opts).unwrap();

        let merged_v1 = dir.path().join("merged_v1.p3d");
        let r1 = merge_p3d_vaults(&[shard_a, shard_b], &merged_v1, &opts).unwrap();
        assert!(matches!(
            r1.provenance.topology,
            Some(OwnedInputLineageTopology::StructureShards { file_count, .. }) if file_count.get() == 2
        ));

        let merged_v2 = dir.path().join("merged_v2.p3d");
        let r2 = merge_p3d_vaults(&[merged_v1], &merged_v2, &opts).unwrap();
        assert_eq!(r2.provenance.topology, r1.provenance.topology);
        assert_eq!(
            r2.provenance.merkle_root_sha256,
            r1.provenance.merkle_root_sha256
        );

        let reader = StructureVaultReader::open_path(&merged_v2).unwrap();
        assert!(reader.index_view().soa_3d().column_stats().is_some());
        let p1d = reader.companion_p1d();
        assert!(
            p1d.index_view()
                .soa_biophys()
                .is_some_and(|s| s.column_stats().is_some())
        );
        let meta = p1d.metadata();
        assert_ne!(meta.bucket_trigram_bloom(0), u64::MAX);
    }

    #[test]
    fn test_sifts_tsv_enrichment_on_merge_3d() {
        let dir = tempfile::tempdir().unwrap();
        let cif_path = dir.path().join("1tst.cif");
        let payload = br"data_1TST
_entry.id 1TST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 N N . ALA A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 5 C CA . ALA A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 6 C C . ALA A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 7 N N . SER A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 8 C CA . SER A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 9 C C . SER A 3 ? 17.212 8.818 -3.922 20.00 1
";
        fs::write(&cif_path, payload).unwrap();

        let base_p3d = dir.path().join("base.p3d");
        ingest_3d_paths(&[cif_path], &base_p3d, &P3dIngestOptions::default()).unwrap();

        let sifts_unp = dir.path().join("pdb_chain_uniprot.tsv");
        fs::write(
            &sifts_unp,
            "# 2026/01/01\nPDB\tCHAIN\tSP_PRIMARY\tRES_BEG\tRES_END\tPDB_BEG\tPDB_END\tSP_BEG\tSP_END\n1tst\tA\tP69905\t1\t3\t1\t3\t25\t27\n",
        )
        .unwrap();
        let sifts_tax = dir.path().join("pdb_chain_taxonomy.tsv");
        fs::write(
            &sifts_tax,
            "PDB\tCHAIN\tTAX_ID\tSCIENTIFIC_NAME\n1tst\tA\t9606\tHomo sapiens\n",
        )
        .unwrap();

        let enriched_p3d = dir.path().join("enriched.p3d");
        let merge_opts = P3dIngestOptions {
            sifts_uniprot_tsv: Some(sifts_unp),
            sifts_taxonomy_tsv: Some(sifts_tax),
            ..P3dIngestOptions::default()
        };
        merge_p3d_vaults(&[base_p3d], &enriched_p3d, &merge_opts).unwrap();

        let reader = StructureVaultReader::open_path(&enriched_p3d).unwrap();
        let cid = P3dChainId::new(0).unwrap();
        assert_eq!(reader.secondary_accession(cid), Some("P69905"));
        let sid = SeqId::new(0).unwrap();
        assert_eq!(reader.metadata().seq_tax_id(sid), TaxId::new(9606));
        let (_, desc) = reader.metadata().get_header(sid).unwrap();
        assert!(desc.contains("[OS=Homo sapiens]"));
        let entry = &reader.index_view().chains()[0];
        assert_eq!(entry.span_start, 24);
    }

    fn write_multi_and_single_model_test_cifs(dir: &Path) -> (PathBuf, PathBuf) {
        let multi_model_cif = dir.join("1mcf.cif");
        let single_model_cif = dir.join("2scf.cif");
        let payload_multi = br"data_1MCF
_entry.id 1MCF
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 N N . ALA A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 5 C CA . ALA A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 6 C C . ALA A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 7 N N . SER A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 8 C CA . SER A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 9 C C . SER A 3 ? 17.212 8.818 -3.922 20.00 1
ATOM 10 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 2
ATOM 11 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 2
ATOM 12 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 2
ATOM 13 N N . ALA A 2 ? 19.800 13.850 -2.800 20.00 2
ATOM 14 C CA . ALA A 2 ? 19.250 12.650 -2.250 20.00 2
ATOM 15 C C . ALA A 2 ? 18.550 11.850 -3.400 20.00 2
ATOM 16 N N . SER A 3 ? 19.100 10.700 -3.700 20.00 2
ATOM 17 C CA . SER A 3 ? 18.450 9.750 -4.550 20.00 2
ATOM 18 C C . SER A 3 ? 17.400 9.000 -3.750 20.00 2
";
        let payload_single = br"data_2SCF
_entry.id 2SCF
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 N N . VAL A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 5 C CA . VAL A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 6 C C . VAL A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 7 N N . LEU A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 8 C CA . LEU A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 9 C C . LEU A 3 ? 17.212 8.818 -3.922 20.00 1
";
        fs::write(&multi_model_cif, payload_multi).unwrap();
        fs::write(&single_model_cif, payload_single).unwrap();
        (multi_model_cif, single_model_cif)
    }

    #[test]
    fn test_merge_p3d_vaults_zero_redecode_multi_conf_and_direct_pack_splice() {
        let dir = tempfile::tempdir().unwrap();
        let (multi_model_cif, single_model_cif) =
            write_multi_and_single_model_test_cifs(dir.path());

        let shard_a = dir.path().join("shard_a.p3d");
        let shard_b = dir.path().join("shard_b.p3d");
        let opts = P3dIngestOptions::default();
        ingest_3d_paths(&[multi_model_cif], &shard_a, &opts).unwrap();
        ingest_3d_paths(&[single_model_cif], &shard_b, &opts).unwrap();

        // Pass 1: Merge two shards (including multi-conformation chain) into merged1.p3d
        let merged1 = dir.path().join("merged1.p3d");
        let rep1 = merge_p3d_vaults(&[shard_a, shard_b], &merged1, &opts).unwrap();
        assert_eq!(rep1.num_chains, 2);
        assert_eq!(rep1.num_conformations, 3);

        let reader1 = StructureVaultReader::open_path(&merged1).unwrap();
        reader1.verify_checksums().unwrap();
        let view1 = reader1.index_view();
        let conf_desc1 = view1.header().descriptor(P3dSectionKind::ConformationArena);
        assert!(is_conformation_dir_strictly_monotonic(
            view1.confs(),
            conf_desc1.byte_len
        ));

        // Pass 2: Single-vault merge on already-monotonic merged1.p3d exercises direct_pack_splice
        let merged2 = dir.path().join("merged2.p3d");
        let rep2 = merge_p3d_vaults(std::slice::from_ref(&merged1), &merged2, &opts).unwrap();
        assert_eq!(rep2.num_chains, 2);
        assert_eq!(rep2.num_conformations, 3);

        let reader2 = StructureVaultReader::open_path(&merged2).unwrap();
        reader2.verify_checksums().unwrap();
        let view2 = reader2.index_view();
        let conf_desc2 = view2.header().descriptor(P3dSectionKind::ConformationArena);
        assert_eq!(conf_desc2.byte_len, conf_desc1.byte_len);
        assert_eq!(conf_desc2.crc32c, conf_desc1.crc32c);

        for raw_cid in 0..2u32 {
            let cid = P3dChainId::new(raw_cid).unwrap();
            let c1 = reader1.load_chain(cid).unwrap();
            let c2 = reader2.load_chain(cid).unwrap();
            assert_eq!(c1.accession, c2.accession);
            assert_eq!(c1.residues, c2.residues);
            assert_eq!(c1.ensemble.state0.to_bytes(), c2.ensemble.state0.to_bytes());
            assert_eq!(
                c1.ensemble.variant_deltas.len(),
                c2.ensemble.variant_deltas.len()
            );
        }
    }

    #[test]
    fn test_scan_directory_structure_files_walks_nested_shards_dedups_and_flags_zero_byte() {
        let dir = tempfile::tempdir().unwrap();
        let empty_root = dir.path().join("empty_wwpdb");
        fs::create_dir_all(&empty_root).unwrap();
        let empty_scan = scan_directory_structure_files(&empty_root).unwrap();
        assert!(empty_scan.files.is_empty());
        assert_eq!(empty_scan.total_bytes, 0);

        let wwpdb = dir.path().join("wwpdb_mmcif");
        let shard_ab = wwpdb.join("ab");
        let shard_cd = wwpdb.join("cd");
        let hidden_dir = wwpdb.join(".staging");
        fs::create_dir_all(&shard_ab).unwrap();
        fs::create_dir_all(&shard_cd).unwrap();
        fs::create_dir_all(&hidden_dir).unwrap();

        let (cif_a, cif_b) = write_multi_and_single_model_test_cifs(dir.path());
        let bytes_a = fs::read(&cif_a).unwrap();
        let bytes_b = fs::read(&cif_b).unwrap();

        fs::write(shard_ab.join("1abc.cif"), &bytes_a).unwrap();
        fs::write(shard_ab.join("1abc.pdb"), b"HEADER    DUPLICATE PDB\n").unwrap();
        fs::write(shard_cd.join("2cde.cif"), &bytes_b).unwrap();
        fs::write(hidden_dir.join("9hid.cif"), &bytes_a).unwrap();

        let scan = scan_directory_structure_files(&wwpdb).unwrap();
        assert_eq!(
            scan.files,
            vec![shard_ab.join("1abc.cif"), shard_cd.join("2cde.cif")]
        );
        assert_eq!(scan.deduplicated_pdb_entries, 1);
        assert_eq!(scan.total_bytes, (bytes_a.len() + bytes_b.len()) as u64);
        assert!(scan.zero_byte_files.is_empty());

        // End-to-end directory ingestion over nested 2-level shard subdirectories succeeds
        let out_p3d = dir.path().join("nested_wwpdb.p3d");
        let rep = ingest_3d_paths(
            std::slice::from_ref(&wwpdb),
            &out_p3d,
            &P3dIngestOptions::default(),
        )
        .unwrap();
        assert_eq!(rep.num_chains, 2);
        assert_eq!(rep.deduplicated_pdb_entries, 1);

        // Zero-byte stub inside a nested shard is flagged by scan and rejected by ingest
        let zero_stub = shard_cd.join("3zer.cif.gz");
        fs::write(&zero_stub, b"").unwrap();
        let scan_with_stub = scan_directory_structure_files(&wwpdb).unwrap();
        assert_eq!(scan_with_stub.zero_byte_files, vec![zero_stub]);
        let err = ingest_3d_paths(
            &[wwpdb],
            &dir.path().join("should_fail.p3d"),
            &P3dIngestOptions::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("0 bytes"));
    }

    #[test]
    fn test_merge_p3d_vaults_tolerates_stale_p1d_section6_schema_and_rebuilds_strict_output() {
        let dir = tempfile::tempdir().unwrap();
        let (cif_a, cif_b) = write_multi_and_single_model_test_cifs(dir.path());
        let stale_p3d = dir.path().join("stale_structures.p3d");
        let opts = P3dIngestOptions::default();
        ingest_3d_paths(&[cif_a, cif_b], &stale_p3d, &opts).unwrap();

        pvault_storage::format::simulate_stale_p3d_p1d_section6(&stale_p3d).unwrap();

        // Strict open_path rejects the stale Section 6 byte length
        let strict_err = StructureVaultReader::open_path(&stale_p3d)
            .err()
            .expect("strict StructureVaultReader::open_path must reject stale Section 6");
        assert!(
            strict_err
                .to_string()
                .contains("Section 6 (SoaBiophysIndex) byte length"),
            "unexpected strict error: {strict_err:#}"
        );

        // Zero-redecode merge-3d succeeds via open_path_for_merge and writes a fresh strict Section 6
        let upgraded_p3d = dir.path().join("upgraded_structures.p3d");
        let rep = merge_p3d_vaults(std::slice::from_ref(&stale_p3d), &upgraded_p3d, &opts).unwrap();
        assert_eq!(rep.num_chains, 2);
        assert_eq!(rep.num_conformations, 3);

        let expected_quartet_bytes: u64 = p3d_companion_quartet_paths(&stale_p3d)
            .iter()
            .map(|p| fs::metadata(p).unwrap().len())
            .sum();
        assert_eq!(rep.input_bytes, expected_quartet_bytes);

        let upgraded_reader = StructureVaultReader::open_path(&upgraded_p3d).unwrap();
        upgraded_reader.verify_checksums().unwrap();
        upgraded_reader.companion_p1d().verify_checksums().unwrap();
        assert!(
            upgraded_reader
                .companion_p1d()
                .index_view()
                .soa_biophys()
                .is_some_and(|s| s.column_stats().is_some())
        );
    }

    const TEST_CIF_ATOM_HEADER: &str = "loop_\n\
_atom_site.group_PDB\n\
_atom_site.id\n\
_atom_site.type_symbol\n\
_atom_site.label_atom_id\n\
_atom_site.label_alt_id\n\
_atom_site.label_comp_id\n\
_atom_site.label_asym_id\n\
_atom_site.label_seq_id\n\
_atom_site.pdbx_PDB_ins_code\n\
_atom_site.Cartn_x\n\
_atom_site.Cartn_y\n\
_atom_site.Cartn_z\n\
_atom_site.B_iso_or_equiv\n\
_atom_site.pdbx_PDB_model_num\n";

    fn write_rm120_modality_test_inputs(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
        let xray_cif = dir.join("1xry.cif");
        let nmr_cif = dir.join("2nmr.cif");
        let afdb_cif = dir.join("AF-P12345-F1-model_v4.cif");
        fs::write(
            &xray_cif,
            format!(
                "data_1XRY\n_entry.id 1XRY\n_refine.ls_d_res_high 1.75\n{TEST_CIF_ATOM_HEADER}\
ATOM 1 N N . LYS A 1 ? 22.686 15.247 -3.772 18.00 1\n\
ATOM 2 C CA . LYS A 1 ? 21.336 14.934 -4.298 18.00 1\n\
ATOM 3 C C . LYS A 1 ? 20.839 13.681 -3.599 18.00 1\n\
ATOM 4 C CB . LYS A 1 ? 20.410 16.120 -4.110 19.00 1\n\
ATOM 5 C CG . LYS A 1 ? 19.020 15.840 -4.650 20.00 1\n\
ATOM 6 C CD . LYS A 1 ? 18.110 17.050 -4.490 21.00 1\n\
ATOM 7 C CE . LYS A 1 ? 16.720 16.760 -5.030 22.00 1\n\
ATOM 8 N NZ . LYS A 1 ? 15.840 17.950 -4.880 24.00 1\n\
ATOM 9 N N . ALA A 2 ? 19.671 13.715 -2.955 22.00 1\n\
ATOM 10 C CA . ALA A 2 ? 19.060 12.506 -2.402 22.00 1\n\
ATOM 11 C C . ALA A 2 ? 18.405 11.716 -3.546 22.00 1\n\
ATOM 12 N N . SER A 3 ? 18.923 10.532 -3.860 30.00 1\n\
ATOM 13 C CA . SER A 3 ? 18.248 9.584 -4.743 30.00 1\n\
ATOM 14 C C . SER A 3 ? 17.212 8.818 -3.922 30.00 1\n"
            ),
        )
        .unwrap();
        fs::write(
            &nmr_cif,
            format!(
                "data_2NMR\n_entry.id 2NMR\n_exptl.method 'SOLUTION NMR'\n{TEST_CIF_ATOM_HEADER}\
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 0.00 1\n\
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 0.00 1\n\
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 0.00 1\n\
ATOM 4 N N . VAL A 2 ? 19.671 13.715 -2.955 0.00 1\n\
ATOM 5 C CA . VAL A 2 ? 19.060 12.506 -2.402 0.00 1\n\
ATOM 6 C C . VAL A 2 ? 18.405 11.716 -3.546 0.00 1\n\
ATOM 7 N N . GLY A 3 ? 18.923 10.532 -3.860 0.00 1\n\
ATOM 8 C CA . GLY A 3 ? 18.248 9.584 -4.743 0.00 1\n\
ATOM 9 C C . GLY A 3 ? 17.212 8.818 -3.922 0.00 1\n"
            ),
        )
        .unwrap();
        fs::write(
            &afdb_cif,
            format!(
                "data_AF_P12345_F1\n_entry.id AF-P12345-F1\n_ma_qa_metric_global.metric_value 73.3\n{TEST_CIF_ATOM_HEADER}\
ATOM 1 N N . LYS A 1 ? 22.686 15.247 -3.772 92.00 1\n\
ATOM 2 C CA . LYS A 1 ? 21.336 14.934 -4.298 92.00 1\n\
ATOM 3 C C . LYS A 1 ? 20.839 13.681 -3.599 92.00 1\n\
ATOM 4 N N . ALA A 2 ? 19.671 13.715 -2.955 90.00 1\n\
ATOM 5 C CA . ALA A 2 ? 19.060 12.506 -2.402 90.00 1\n\
ATOM 6 C C . ALA A 2 ? 18.405 11.716 -3.546 90.00 1\n\
ATOM 7 N N . SER A 3 ? 18.923 10.532 -3.860 38.00 1\n\
ATOM 8 C CA . SER A 3 ? 18.248 9.584 -4.743 38.00 1\n\
ATOM 9 C C . SER A 3 ? 17.212 8.818 -3.922 38.00 1\n"
            ),
        )
        .unwrap();
        (xray_cif, nmr_cif, afdb_cif)
    }

    #[test]
    fn test_rm120_end_to_end_ingest_chi_slab_nmr_elision_filtering_slice_and_export() {
        let dir = tempfile::tempdir().unwrap();
        let (xray_cif, nmr_cif, afdb_cif) = write_rm120_modality_test_inputs(dir.path());
        let p3d_path = dir.path().join("rm120_e2e.p3d");
        let rep = ingest_3d_paths(
            &[xray_cif, nmr_cif, afdb_cif],
            &p3d_path,
            &P3dIngestOptions::default(),
        )
        .unwrap();
        assert_eq!(rep.num_chains, 3);

        let reader = StructureVaultReader::open_path(&p3d_path).unwrap();
        let xray = reader.resolve_and_load_chain_by_selector("1XRY_A").unwrap();
        assert_eq!(xray.mean_plddt, None);
        assert_eq!(xray.mean_b_factor, Some(23.5));
        assert_eq!(xray.per_residue_b_factor(), Some(vec![18.0, 22.0, 30.0]));
        assert_eq!(xray.ensemble.state0.chi_slab.len(), 5);
        assert!(xray.ensemble.state0.chi_slab[..4].iter().all(|q| q.0 != 0));

        let nmr = reader.resolve_and_load_chain_by_selector("2NMR_A").unwrap();
        assert_eq!(nmr.mean_plddt, None);
        assert_eq!(nmr.mean_b_factor, None);
        assert!(nmr.ensemble.state0.quality_q.is_empty());
        assert_eq!(nmr.per_residue_b_factor(), None);

        let mut afdb = reader.resolve_and_load_chain_by_selector("P12345").unwrap();
        assert_eq!(afdb.mean_plddt, Some(73));
        assert_eq!(afdb.mean_b_factor, None);
        assert_eq!(afdb.per_residue_plddt(), Some(vec![92, 90, 38]));
        assert!(afdb.slice_to_range(0..2));
        assert_eq!(afdb.mean_plddt, Some(91));
        assert_eq!(afdb.col1_worst_quality_q, 90);

        let xray_pdb = reader.export_chain_pdb("1XRY_A", 0).unwrap();
        assert!(xray_pdb.contains(" 18.00 ") && xray_pdb.contains(" 30.00 "));
        let nmr_pdb = reader.export_chain_pdb("2NMR_A", 0).unwrap();
        assert!(nmr_pdb.contains("  0.00 "));

        // Search filtering: min_plddt = Some(0) is no-op; > 0 is predicted-only; max_b_factor is experimental-only
        assert_eq!(reader.search_chains("", Some(0), 10).len(), 3);
        let pred_70 = reader.search_chains("", Some(70), 10);
        assert_eq!(pred_70.len(), 1);
        assert_eq!(pred_70[0].accession, "P12345");
        let exp_b25 = reader.search_chains_filtered("", None, Some(25.0), 10);
        assert_eq!(exp_b25.len(), 1);
        assert_eq!(exp_b25[0].accession, "1XRY_A");
        assert!(
            reader.chain_priority_key(xray.chain_id, Some(3))
                < reader.chain_priority_key(afdb.chain_id, Some(3))
        );
    }

    #[test]
    fn test_rm120_train_3di_corpus_join_modality_gate_and_priority_ranking() {
        let dir = tempfile::tempdir().unwrap();
        let seq_bytes = b"MKTIIALSYIFCLVFADYKDDDDKACDEFGHIKLMNPQRS";
        let residues: Vec<pvault_core::types::Residue> = seq_bytes
            .iter()
            .filter_map(|&b| pvault_core::types::Residue::from_ascii(b))
            .collect();
        let pfam_path = dir.path().join("pfam_mini.pvault");
        let mut v_writer =
            pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        v_writer
            .add_cluster(pvault_storage::writer::IngestCluster {
                family_accession: "PF00001.1".to_owned(),
                family_id_name: "7tm_1".to_owned(),
                centroid: residues.clone(),
                col_entropy_bins: Vec::new(),
                members: vec![pvault_storage::writer::IngestMember::centroid(
                    "P99999/1-40".to_owned(),
                    "Test domain".to_owned(),
                    TaxId::new(9606),
                    40,
                )],
            })
            .unwrap();
        v_writer.finish(&pfam_path).unwrap();

        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
        let states_3di = extract_3di_sequence_with_gaps(&atoms, &[]);
        let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).unwrap();
        let span = CanonicalSpan0::from_raw(0, 40).unwrap();
        let p3d_path = dir.path().join("train_mini.p3d");
        let mut p3d_writer = StructureVaultWriter::new().with_spool_dir(dir.path());
        for (acc, src, res_a, c0, c1) in [
            ("AF-LOW", StructureSource::AfdbSwissProt, None, 55u8, 45u8),
            ("AF-HIGH", StructureSource::AfdbSwissProt, None, 92, 85),
            ("1LOW_A", StructureSource::WwPdb, Some(4.2f32), 95, 120),
            ("1XRY_A", StructureSource::WwPdb, Some(1.8f32), 36, 48),
        ] {
            p3d_writer
                .add_chain(P3dChainInput {
                    accession: acc.to_owned(),
                    secondary_accession: Some("P99999".to_owned()),
                    description: acc.to_owned(),
                    tax_id: TaxId::new(9606),
                    span,
                    resolution: res_a
                        .and_then(pvault_core::types::ExperimentalResolution::from_angstroms),
                    source: src,
                    col0_quality_q: c0,
                    col1_worst_quality_q: c1,
                    residues: residues.clone(),
                    states_3di: states_3di.clone(),
                    state0_frame: frame.clone(),
                    variants: Vec::new(),
                    bound_cofactors: Vec::new(),
                    cofactor_contact_positions: Vec::new(),
                })
                .unwrap();
        }
        p3d_writer.finish(&p3d_path).unwrap();

        let p3d_reader = StructureVaultReader::open_path(&p3d_path).unwrap();
        let pfam_reader = pvault_storage::reader::VaultReader::open(
            pvault_storage::backend::LocalMmapStorage::open(&pfam_path).unwrap(),
        )
        .unwrap();
        let joined = crate::train_3di::join_p3d_with_pfam_vaults(&p3d_reader, &[pfam_reader], 70);
        let doms = joined.get("PF00001").expect("PF00001 joined");
        // Dedup by (vault_idx, seq_id) retains the highest-priority chain (1XRY_A at 1.8A, ahead of AF-HIGH, while 1LOW_A 4.2A & AF-LOW 55 are gated out!)
        assert_eq!(doms.len(), 1);
        let winner = p3d_reader.load_chain(doms[0].p3d_chain_id).unwrap();
        assert_eq!(winner.accession, "1XRY_A");
    }
}
