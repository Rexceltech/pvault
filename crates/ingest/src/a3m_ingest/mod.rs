//! Streaming `.a3m`, `.a3m.tar.gz`, `MMseqs2` `ffindex`/`ffdata`,
//! Unaligned `FASTA + cluster.tsv`, and 4-File `ColabFold` Quartet Ingestion Engine
//! (`pvault_ingest::a3m_ingest`).
//!
//! Enforces:
//! - Every cluster places its representative/centroid sequence
//!   at `members[0]` (`delta_from_centroid = None`, `pct_id = 100`, `cov = 100`), with all homologous
//!   members `1..member_count` encoded as `SequenceDelta` (`Delta(C_k -> S_i)`).
//! - Pre-aligned `.a3m`, `.a3m.tar.gz`, and `MMseqs2`
//!   `.ffdata`/`.ffindex` inputs are converted directly into `SequenceDelta` and column entropy bins
//!   in a single $O(L)$ linear pass per sequence with **zero dynamic programming**.
//! - `MMseqs2` `.ffdata` containers are read via lock-free positional
//!   `pread64(2)` with checked arithmetic from `.ffindex` `<name>\t<offset>\t<length>` records.
//! - Streaming batch ingestion caps pending in-flight raw clusters at
//!   `256` clusters, `16,384` sequences, or `64 MiB` before parallel `rayon` draining into `VaultWriter`.

pub mod a3m;
pub(crate) mod aln_stream;
pub(crate) mod bucket_arena;
pub mod cigar_batch;
pub(crate) mod cigar_encode;
pub mod colabfold_tsv;
pub mod fasta_tsv;
pub mod orphan_headers;
pub mod pipelined_gzip;
pub mod quartet_spool;
pub mod quartet_types;
pub(crate) mod record_source;
pub mod tar;

pub(crate) use a3m::{PendingRawA3mBlock, count_fasta_headers, flush_a3m_batch};
pub use a3m::{build_cluster_from_a3m_bytes, parse_a3m_stream};
pub use colabfold_tsv::parse_colabfold_tsv_stream;
pub use fasta_tsv::parse_fasta_cluster_tsv;
pub use pipelined_gzip::{
    PIPELINED_GZIP_CHUNK_BYTES, PIPELINED_GZIP_MAX_BUFFERS, PipelinedGzipReader,
    open_pipelined_gzip_reader,
};
pub use pvault_core::packed::packed_5bit_byte_len;
pub use quartet_spool::{
    ClusterBucketId, MidBucketRouter, MidBucketSlot, parse_colabfold_tsv_quartet,
    parse_colabfold_tsv_quartet_into_writer, parse_colabfold_tsv_quartet_into_writer_with_limits,
    parse_colabfold_tsv_quartet_with_limits,
};
pub use quartet_types::{
    ColabFoldQuartetLayout, ColabFoldTsvQuartet, CorpusSeqSpan, MAX_QUARTET_SEQ_LEN, MemberSeqId,
    PackedHeaderSpan, PackedRecordSpan, QuartetCorpusLimits, find_evicted_source_stubs_in_dir,
    last_quartet_oversize_skipped_count, resolve_colabfold_tsv_quartet,
};
pub use tar::{parse_a3m_tar_stream, parse_mmseqs_ffindex};

use crate::stockholm::{
    IngestCluster, IngestMember, detect_pfam_tier_from_path, extract_tax_id,
    extract_uniprot_mnemonic_tax_id, parse_pfam_multi_tier_stockholm,
    parse_pfam_multi_tier_stockholm_with_spool_dir, parse_stockholm_stream,
};
use flate2::read::MultiGzDecoder;
use pvault_core::blosum::decode_sub_rank;
use pvault_core::delta::{ColumnCountSlice, EncodedMemberDelta};
use pvault_core::packed::{compute_column_entropy_bins_into, compute_column_entropy_bins_u16_into};
use pvault_core::types::{
    DeltaOp, EntropyBin, OwnedInputLineageTopology, PairedInputKind, Residue, SequenceDelta, TaxId,
};
pub use pvault_storage::spool::{
    BufferedFileStream, STREAM_BUF_CAPACITY, lookup_or_hash_input_artifact,
};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

pub(crate) const PARALLEL_BLOCK_BATCH: usize = 256;
pub(crate) const PARALLEL_CIGAR_CLUSTER_BATCH: usize = 8_192;
pub(crate) const PARALLEL_CIGAR_ROW_BATCH: usize = 131_072;
pub(crate) const PARALLEL_SEQ_BATCH: usize = 16_384;
pub(crate) const PARALLEL_BYTE_BUDGET: usize = 32 * 1024 * 1024;
pub(crate) const MAX_DENSE_ROUTER_MID: usize = 2_500_000_000;
pub(crate) const ORPHAN_HEADER_IN_MEM_LIMIT: usize = 16 * 1024 * 1024;
pub(crate) const MAX_TAR_METADATA_BYTES: usize = 64 * 1024;
pub(crate) const MAX_TAR_ENTRY_BYTES: usize = 512 * 1024 * 1024;
pub(crate) const DEFAULT_MAX_IN_MEMORY_ARENA_BYTES: usize = 128 * 1024 * 1024;
pub(crate) const DEFAULT_MAX_DENSE_MEM_ID: u32 = 16_777_216;

/// Explicit ingestion format selector (`auto` or forced format).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum IngestFormat {
    /// Automatically detect format from companion flags, file extensions, or leading magic bytes.
    #[default]
    Auto,
    /// Stockholm 1.0 (`Pfam-A.seed`, `.sto`, `.sto.gz`).
    Stockholm,
    /// Direct `.a3m` or `.a3m.gz` (single MSA or NUL-concatenated `\0` multi-MSA stream).
    A3m,
    /// Streaming `.tar`, `.tar.gz`, `.tgz`, or `.a3m.tar.gz` archive of `.a3m` / `.a3m.gz` files.
    A3mTar,
    /// `MMseqs2` / `HH-suite` `.ffdata` + `.ffindex` flat-file alignment database.
    Ffindex,
    /// Unaligned `.fasta` / `.fa` / `.fasta.gz` paired with a 2-column `--clusters-tsv` file.
    FastaTsv,
    /// Streaming `ColabFold` / `MMseqs2` flat TSV export (`*_db.tsv`, `.tsv`, `.tsv.gz`).
    ColabFoldTsv,
}

/// Validated, closed sum type describing the resolved ingestion source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IngestSource<'a> {
    /// Stockholm (`# STOCKHOLM 1.0`) file or `.gz` stream.
    StockholmFile { path: &'a Path },
    /// Direct `.a3m` or `.a3m.gz` (single or NUL-delimited multi-MSA) file.
    A3mFile { path: &'a Path },
    /// POSIX `.tar` / `.tar.gz` / `.tgz` archive containing `.a3m` or `.a3m.gz` cluster files.
    A3mTarballFile { path: &'a Path },
    /// `MMseqs2` `.ffdata` + `.ffindex` pair.
    MmseqsFfindexPair {
        ffdata_path: PathBuf,
        ffindex_path: PathBuf,
    },
    /// Unaligned FASTA sequences paired with a `<rep_acc>\t<member_acc>` TSV file.
    FastaWithClusterTsv {
        fasta_path: &'a Path,
        clusters_tsv_path: &'a Path,
    },
    /// Streaming single-pass `ColabFold` / `MMseqs2` flat TSV file (`*_db.tsv` or `.tsv.gz`).
    ColabFoldTsv { path: &'a Path },
    /// Unified 2-tier Pfam (`Pfam-A.seed.gz` + optional `Pfam-A.full.gz`).
    PfamMultiTier {
        seed_path: PathBuf,
        full_path: Option<PathBuf>,
    },
}

impl<'a> IngestSource<'a> {
    /// Resolves and validates one or more ingestion input paths (`--input A,B`), mapping
    /// Pfam 39.0 Stockholm tier files (`Pfam-A.seed.gz`, `Pfam-A.full.gz`) into
    /// [`IngestSource::PfamMultiTier`].
    pub fn resolve_multi(
        inputs: &'a [PathBuf],
        format: IngestFormat,
        clusters_tsv: Option<&'a Path>,
        ffindex: Option<&'a Path>,
    ) -> anyhow::Result<Self> {
        match inputs {
            [] => anyhow::bail!("At least one --input path is required"),
            [single] => Self::resolve(single, format, clusters_tsv, ffindex),
            many => {
                if clusters_tsv.is_some() || ffindex.is_some() {
                    anyhow::bail!(
                        "Multi-file Pfam tier ingestion does not accept --clusters-tsv or --ffindex"
                    );
                }
                if many.len() > 2 {
                    anyhow::bail!(
                        "Multi-tier Pfam ingestion accepts at most 2 inputs (Pfam-A.seed.gz and Pfam-A.full.gz; legacy rp15/rp35 tiers were retired in Pfam 39.0), got {}",
                        many.len()
                    );
                }
                let mut seed_path: Option<PathBuf> = None;
                let mut full_path: Option<PathBuf> = None;
                for p in many {
                    let name = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if name.contains("rp15") || name.contains("rp35") {
                        anyhow::bail!(
                            "Legacy Pfam tier '{}' is retired in Pfam 39.0; supply Pfam-A.seed.gz and/or Pfam-A.full.gz",
                            p.display()
                        );
                    }
                    if name.contains("seed") {
                        seed_path = Some(p.clone());
                    } else if name.contains("full") {
                        full_path = Some(p.clone());
                    } else if seed_path.is_none() {
                        seed_path = Some(p.clone());
                    } else if full_path.is_none() {
                        full_path = Some(p.clone());
                    }
                }
                let seed_path = seed_path.ok_or_else(|| {
                    anyhow::anyhow!("Multi-tier Pfam ingestion requires a seed alignment path")
                })?;
                Ok(Self::PfamMultiTier {
                    seed_path,
                    full_path,
                })
            }
        }
    }

    /// Resolves and validates the ingestion source from CLI/API arguments and file suffixes.
    pub fn resolve(
        input: &'a Path,
        format: IngestFormat,
        clusters_tsv: Option<&'a Path>,
        ffindex: Option<&'a Path>,
    ) -> anyhow::Result<Self> {
        if clusters_tsv.is_some() && ffindex.is_some() {
            anyhow::bail!("Cannot specify both --clusters-tsv and --ffindex simultaneously");
        }

        match format {
            IngestFormat::Stockholm => {
                if clusters_tsv.is_some() || ffindex.is_some() {
                    anyhow::bail!("Stockholm format does not accept --clusters-tsv or --ffindex");
                }
                Ok(Self::StockholmFile { path: input })
            }
            IngestFormat::A3m => {
                if clusters_tsv.is_some() || ffindex.is_some() {
                    anyhow::bail!("A3M format does not accept --clusters-tsv or --ffindex");
                }
                Ok(Self::A3mFile { path: input })
            }
            IngestFormat::A3mTar => {
                if clusters_tsv.is_some() || ffindex.is_some() {
                    anyhow::bail!("A3M tarball format does not accept --clusters-tsv or --ffindex");
                }
                Ok(Self::A3mTarballFile { path: input })
            }
            IngestFormat::Ffindex => {
                if clusters_tsv.is_some() {
                    anyhow::bail!("FFindex format does not accept --clusters-tsv");
                }
                let (ffdata_path, ffindex_path) = resolve_ffindex_pair(input, ffindex);
                Ok(Self::MmseqsFfindexPair {
                    ffdata_path,
                    ffindex_path,
                })
            }
            IngestFormat::FastaTsv => {
                if ffindex.is_some() {
                    anyhow::bail!("FASTA+TSV format does not accept --ffindex");
                }
                let tsv = clusters_tsv.ok_or_else(|| {
                    anyhow::anyhow!("--clusters-tsv <PATH> is required when format is fasta-tsv")
                })?;
                Ok(Self::FastaWithClusterTsv {
                    fasta_path: input,
                    clusters_tsv_path: tsv,
                })
            }
            IngestFormat::ColabFoldTsv => {
                if clusters_tsv.is_some() || ffindex.is_some() {
                    anyhow::bail!(
                        "ColabFold TSV format does not accept --clusters-tsv or --ffindex"
                    );
                }
                Ok(Self::ColabFoldTsv { path: input })
            }
            IngestFormat::Auto => Self::resolve_auto(input, clusters_tsv, ffindex),
        }
    }

    fn resolve_auto(
        input: &'a Path,
        clusters_tsv: Option<&'a Path>,
        ffindex: Option<&'a Path>,
    ) -> anyhow::Result<Self> {
        if let Some(tsv) = clusters_tsv {
            return Ok(Self::FastaWithClusterTsv {
                fasta_path: input,
                clusters_tsv_path: tsv,
            });
        }
        if ffindex.is_some() {
            let (ffdata_path, ffindex_path) = resolve_ffindex_pair(input, ffindex);
            return Ok(Self::MmseqsFfindexPair {
                ffdata_path,
                ffindex_path,
            });
        }
        if input.is_dir() {
            if quartet_types::resolve_colabfold_tsv_quartet(input).is_some() {
                return Ok(Self::ColabFoldTsv { path: input });
            }
            let seed_path = ["Pfam-A.seed.gz", "Pfam-A.seed"]
                .into_iter()
                .map(|n| input.join(n))
                .find(|p| p.is_file())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Directory {} does not contain a ColabFold quartet or Pfam-A.seed[.gz]",
                        input.display()
                    )
                })?;
            let full_path = ["Pfam-A.full.gz", "Pfam-A.full"]
                .into_iter()
                .map(|n| input.join(n))
                .find(|p| p.is_file());
            return Ok(Self::PfamMultiTier {
                seed_path,
                full_path,
            });
        }

        let name_lower = input
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if name_lower.ends_with(".tar.gz") || has_ext_ci(input, "tgz") || has_ext_ci(input, "tar") {
            return Ok(Self::A3mTarballFile { path: input });
        }
        if has_ext_ci(input, "ffdata") || has_ext_ci(input, "ffindex") {
            let (ffdata_path, ffindex_path) = resolve_ffindex_pair(input, None);
            return Ok(Self::MmseqsFfindexPair {
                ffdata_path,
                ffindex_path,
            });
        }
        if has_ext_ci(input, "tsv")
            || name_lower.ends_with(".tsv.gz")
            || quartet_types::resolve_colabfold_tsv_quartet(input).is_some()
        {
            return Ok(Self::ColabFoldTsv { path: input });
        }
        if has_ext_ci(input, "a3m") || name_lower.ends_with(".a3m.gz") {
            return Ok(Self::A3mFile { path: input });
        }
        if has_ext_ci(input, "sto")
            || name_lower.ends_with(".sto.gz")
            || has_ext_ci(input, "stockholm")
            || name_lower.ends_with(".stockholm.gz")
            || has_ext_ci(input, "seed")
            || name_lower.ends_with(".seed.gz")
            || has_ext_ci(input, "full")
            || name_lower.ends_with(".full.gz")
        {
            return Ok(Self::StockholmFile { path: input });
        }

        if sniff_is_a3m(input)? {
            Ok(Self::A3mFile { path: input })
        } else {
            Ok(Self::StockholmFile { path: input })
        }
    }

    /// Enumerates all resolved regular-file paths participating in this [`IngestSource`]
    /// (expanding 4-file `ColabFold` quartets, `MMseqs2` `.ffindex` pairs, `FASTA+TSV` pairs, and `Pfam` multi-tier files).
    #[must_use]
    pub fn resolved_input_files(&self) -> Vec<PathBuf> {
        match self {
            Self::StockholmFile { path }
            | Self::A3mFile { path }
            | Self::A3mTarballFile { path } => vec![(*path).to_path_buf()],
            Self::MmseqsFfindexPair {
                ffdata_path,
                ffindex_path,
            } => vec![ffdata_path.clone(), ffindex_path.clone()],
            Self::FastaWithClusterTsv {
                fasta_path,
                clusters_tsv_path,
            } => vec![
                (*fasta_path).to_path_buf(),
                (*clusters_tsv_path).to_path_buf(),
            ],
            Self::ColabFoldTsv { path } => quartet_types::resolve_colabfold_tsv_quartet(path)
                .map_or_else(|| vec![(*path).to_path_buf()], |q| q.component_paths()),
            Self::PfamMultiTier {
                seed_path,
                full_path,
            } => {
                let mut files = vec![seed_path.clone()];
                if let Some(p) = full_path {
                    files.push(p.clone());
                }
                files
            }
        }
    }
}

#[inline]
pub(crate) fn has_ext_ci(path: &Path, expected: &str) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(expected))
}

#[inline]
pub(crate) fn ends_with_ci(s: &str, suffix: &str) -> bool {
    s.len() >= suffix.len()
        && s.as_bytes()[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix.as_bytes())
}

fn resolve_ffindex_pair(input: &Path, explicit_ffindex: Option<&Path>) -> (PathBuf, PathBuf) {
    if let Some(idx) = explicit_ffindex {
        return (input.to_path_buf(), idx.to_path_buf());
    }
    if has_ext_ci(input, "ffindex") {
        let ffdata = input.with_extension("ffdata");
        (ffdata, input.to_path_buf())
    } else if has_ext_ci(input, "ffdata") {
        let ffindex = input.with_extension("ffindex");
        (input.to_path_buf(), ffindex)
    } else {
        let mut data_os = input.as_os_str().to_os_string();
        data_os.push(".ffdata");
        let mut idx_os = input.as_os_str().to_os_string();
        idx_os.push(".ffindex");
        (PathBuf::from(data_os), PathBuf::from(idx_os))
    }
}

#[inline]
pub(crate) fn open_buffered_stream(path: &Path) -> anyhow::Result<BufferedFileStream> {
    BufferedFileStream::open(path)
}

fn sniff_is_a3m(path: &Path) -> anyhow::Result<bool> {
    let Ok(mut file) = File::open(path) else {
        return Ok(false);
    };
    let mut raw = [0u8; 8 * 1024];
    let mut raw_len = 0usize;
    while raw_len < raw.len() {
        match file.read(&mut raw[raw_len..]) {
            Ok(0) => break,
            Ok(n) => raw_len += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    let is_gz = (raw_len >= 2 && raw[0] == 0x1f && raw[1] == 0x8b)
        || path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gz") || ext.eq_ignore_ascii_case("tgz"));

    let mut decomp = [0u8; 8 * 1024];
    let prefix: &[u8] = if is_gz {
        let mut dec = MultiGzDecoder::new(&raw[..raw_len]);
        let mut dec_len = 0usize;
        while dec_len < decomp.len() {
            match dec.read(&mut decomp[dec_len..]) {
                Ok(0) | Err(_) => break,
                Ok(n) => dec_len += n,
            }
        }
        &decomp[..dec_len]
    } else {
        &raw[..raw_len]
    };

    for raw_line in prefix.split(|&b| b == b'\n').take(16) {
        let trimmed = trim_ascii_slice(raw_line);
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with(b"# STOCKHOLM") {
            return Ok(false);
        }
        if trimmed.starts_with(b">") {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Resolves the [`OwnedInputLineageTopology`] (`SingleStream`, `PairedFiles`, or `ColabFoldQuartet`)
/// populated with streaming SHA-256 digests and byte lengths for `source`.
#[must_use]
pub fn resolve_source_input_lineage(source: &IngestSource<'_>) -> OwnedInputLineageTopology {
    match source {
        IngestSource::StockholmFile { path }
        | IngestSource::A3mFile { path }
        | IngestSource::A3mTarballFile { path } => {
            OwnedInputLineageTopology::SingleStream(lookup_or_hash_input_artifact(path))
        }
        IngestSource::PfamMultiTier { seed_path, .. } => {
            OwnedInputLineageTopology::SingleStream(lookup_or_hash_input_artifact(seed_path))
        }
        IngestSource::MmseqsFfindexPair {
            ffdata_path,
            ffindex_path,
        } => OwnedInputLineageTopology::PairedFiles {
            kind: PairedInputKind::FfdataAndFfindex,
            primary: lookup_or_hash_input_artifact(ffdata_path),
            companion: lookup_or_hash_input_artifact(ffindex_path),
        },
        IngestSource::FastaWithClusterTsv {
            fasta_path,
            clusters_tsv_path,
        } => OwnedInputLineageTopology::PairedFiles {
            kind: PairedInputKind::FastaAndClusterTsv,
            primary: lookup_or_hash_input_artifact(fasta_path),
            companion: lookup_or_hash_input_artifact(clusters_tsv_path),
        },
        IngestSource::ColabFoldTsv { path } => {
            if let Some(quartet) = quartet_types::resolve_colabfold_tsv_quartet(path) {
                let (seq_tsv, (header_tsv, aln_tsv)) = rayon::join(
                    || lookup_or_hash_input_artifact(&quartet.seq),
                    || {
                        rayon::join(
                            || lookup_or_hash_input_artifact(&quartet.header),
                            || lookup_or_hash_input_artifact(&quartet.aln),
                        )
                    },
                );
                OwnedInputLineageTopology::ColabFoldQuartet {
                    seq_tsv,
                    header_tsv,
                    aln_tsv,
                    cluster_tsv: None,
                    parent_tarball: None,
                }
            } else {
                OwnedInputLineageTopology::SingleStream(lookup_or_hash_input_artifact(path))
            }
        }
    }
}

/// Dispatches ingestion from a resolved `IngestSource` directly into a [`pvault_storage::writer::VaultWriter`]
/// and returns `(cluster_count, OwnedInputLineageTopology)` with streaming SHA-256 input artifact digests.
pub fn ingest_from_source_into_writer_with_lineage(
    source: &IngestSource<'_>,
    writer: &mut pvault_storage::writer::VaultWriter,
) -> anyhow::Result<(usize, OwnedInputLineageTopology)> {
    let count = ingest_from_source_into_writer(source, writer)?;
    let lineage = resolve_source_input_lineage(source);
    Ok((count, lineage))
}

/// Dispatches ingestion from a resolved `IngestSource` directly into a [`pvault_storage::writer::VaultWriter`],
/// using fused single-pass Pass 3 encoding for 4-file `ColabFold` quartets.
pub fn ingest_from_source_into_writer(
    source: &IngestSource<'_>,
    writer: &mut pvault_storage::writer::VaultWriter,
) -> anyhow::Result<usize> {
    match source {
        IngestSource::ColabFoldTsv { path } => {
            writer.set_entity_kind(pvault_core::types::VaultEntityKind::FullLengthProtein);
            if let Some(quartet) = quartet_types::resolve_colabfold_tsv_quartet(path) {
                return parse_colabfold_tsv_quartet_into_writer(&quartet, writer);
            }
            ingest_from_source(source, |cluster| writer.add_cluster(cluster))
        }
        IngestSource::PfamMultiTier {
            seed_path,
            full_path,
        } => {
            writer.set_entity_kind(pvault_core::types::VaultEntityKind::DomainSlice);
            let seed_reader = open_buffered_stream(seed_path)?;
            let full_reader = full_path.as_deref().map(open_buffered_stream).transpose()?;
            let spool_dir = writer.spool_dir().map(Path::to_path_buf);
            parse_pfam_multi_tier_stockholm_with_spool_dir(
                seed_reader,
                full_reader,
                spool_dir.as_deref(),
                |cluster, tiers| writer.add_cluster_with_tiers(cluster, &tiers),
            )
        }
        IngestSource::StockholmFile { path } => {
            writer.set_entity_kind(pvault_core::types::VaultEntityKind::DomainSlice);
            let tier_mask = detect_pfam_tier_from_path(path).map_or(0, |t| t as u8);
            let reader = open_buffered_stream(path)?;
            parse_stockholm_stream(reader, |cluster| {
                let tiers = vec![tier_mask; cluster.members.len()];
                writer.add_cluster_with_tiers(cluster, &tiers)
            })
        }
        _ => {
            writer.set_entity_kind(pvault_core::types::VaultEntityKind::FullLengthProtein);
            ingest_from_source(source, |cluster| writer.add_cluster(cluster))
        }
    }
}

/// Dispatches ingestion from a resolved `IngestSource` into `on_cluster` and returns
/// `(cluster_count, OwnedInputLineageTopology)` with streaming SHA-256 input artifact digests.
pub fn ingest_from_source_with_lineage<F>(
    source: &IngestSource<'_>,
    on_cluster: F,
) -> anyhow::Result<(usize, OwnedInputLineageTopology)>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    let count = ingest_from_source(source, on_cluster)?;
    let lineage = resolve_source_input_lineage(source);
    Ok((count, lineage))
}

/// Dispatches ingestion from a resolved `IngestSource` into `on_cluster`.
pub fn ingest_from_source<F>(source: &IngestSource<'_>, on_cluster: F) -> anyhow::Result<usize>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    match source {
        IngestSource::StockholmFile { path } => {
            let reader = open_buffered_stream(path)?;
            parse_stockholm_stream(reader, on_cluster)
        }
        IngestSource::PfamMultiTier {
            seed_path,
            full_path,
        } => {
            let seed_reader = open_buffered_stream(seed_path)?;
            let full_reader = full_path.as_deref().map(open_buffered_stream).transpose()?;
            let mut f = on_cluster;
            parse_pfam_multi_tier_stockholm(seed_reader, full_reader, |cluster, _tiers| f(cluster))
        }
        IngestSource::A3mFile { path } => {
            let reader = open_buffered_stream(path)?;
            let stem = extract_clean_file_stem(path);
            parse_a3m_stream(reader, &stem, on_cluster)
        }
        IngestSource::A3mTarballFile { path } => {
            let reader = open_buffered_stream(path)?;
            parse_a3m_tar_stream(reader, on_cluster)
        }
        IngestSource::MmseqsFfindexPair {
            ffdata_path,
            ffindex_path,
        } => parse_mmseqs_ffindex(ffdata_path, ffindex_path, on_cluster),
        IngestSource::FastaWithClusterTsv {
            fasta_path,
            clusters_tsv_path,
        } => {
            let fasta_reader = open_buffered_stream(fasta_path)?;
            let tsv_reader = open_buffered_stream(clusters_tsv_path)?;
            parse_fasta_cluster_tsv(fasta_reader, tsv_reader, on_cluster)
        }
        IngestSource::ColabFoldTsv { path } => {
            if let Some(quartet) = quartet_types::resolve_colabfold_tsv_quartet(path) {
                return parse_colabfold_tsv_quartet(&quartet, on_cluster);
            }
            let reader = open_buffered_stream(path)?;
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if ends_with_ci(name, ".tar.gz")
                || ends_with_ci(name, ".tgz")
                || ends_with_ci(name, ".tar")
            {
                parse_a3m_tar_stream(reader, on_cluster)
            } else {
                parse_colabfold_tsv_stream(reader, on_cluster)
            }
        }
    }
}

pub(crate) fn extract_clean_file_stem(path: &Path) -> String {
    let raw = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("CLUSTER");
    let without_gz = raw
        .strip_suffix(".gz")
        .or_else(|| raw.strip_suffix(".GZ"))
        .unwrap_or(raw);
    let without_tar = without_gz
        .strip_suffix(".tar")
        .or_else(|| without_gz.strip_suffix(".TAR"))
        .unwrap_or(without_gz);
    let stem = without_tar
        .strip_suffix(".a3m")
        .or_else(|| without_tar.strip_suffix(".A3M"))
        .or_else(|| without_tar.strip_suffix(".fasta"))
        .or_else(|| without_tar.strip_suffix(".fa"))
        .unwrap_or(without_tar);
    if stem.is_empty() {
        "CLUSTER".to_string()
    } else {
        stem.to_string()
    }
}

/// Zero-allocation borrowed FASTA/A3M sequence header view (`><accession> <description>`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BorrowedHeaderView<'a> {
    pub accession: &'a str,
    pub description: &'a str,
    pub tax_id: Option<TaxId>,
    pub pre_meta: Option<pvault_storage::metadata::PreDecomposedMemberMeta>,
}

/// Splits a FASTA/A3M header line (with or without leading `'>'`) into `(accession, description)`
/// without running `TaxId` extraction.
#[inline]
#[must_use]
pub(crate) fn split_fasta_header_tokens(raw_header_line: &str) -> (&str, &str) {
    let trimmed = raw_header_line.trim_ascii();
    let body = trimmed
        .strip_prefix('>')
        .unwrap_or(trimmed)
        .trim_ascii_start();
    if body.is_empty() {
        return ("UNKNOWN", "");
    }
    let bytes = body.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b.is_ascii_whitespace() {
            let first_token = &body[..idx];
            let description = body[idx + 1..].trim_ascii();
            let accession = if first_token.is_empty() {
                "UNKNOWN"
            } else {
                first_token
            };
            return (accession, description);
        }
        if !b.is_ascii() {
            let mut split_iter = body.splitn(2, char::is_whitespace);
            let first_token = split_iter.next().unwrap_or("UNKNOWN");
            let description = split_iter.next().map_or("", str::trim);
            let accession = if first_token.is_empty() {
                "UNKNOWN"
            } else {
                first_token
            };
            return (accession, description);
        }
    }
    (body, "")
}

/// Resolves `TaxId` from a split `(accession, description)` pair.
///
/// For `UniRef*` cluster headers whose `Tax=<Name>` field is a single-token above-species
/// clade monomial (e.g. `Tax=Arabidopsis TaxID=3701 RepID=KINB3_ARATH`), prefers the
/// representative sequence's canonical `UniProt` mnemonic species `TaxId` strictly below
/// [`pvault_storage::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE`] (`INV-WAVE3-MULTIMER-LCA-EULER-6`).
#[inline]
#[must_use]
pub(crate) fn resolve_header_tax_id(accession: &str, description: &str) -> Option<TaxId> {
    if let Some(header_tax_id) = extract_tax_id(description) {
        if is_uniref_accession(accession)
            && has_monomial_uniref_tax_name(description)
            && let Some(rep_tax_id) = extract_repid_mnemonic_tax_id(description)
            && rep_tax_id.get() < pvault_storage::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE
            && rep_tax_id != header_tax_id
        {
            return Some(rep_tax_id);
        }
        return Some(header_tax_id);
    }

    extract_tax_id(accession)
        .or_else(|| extract_repid_mnemonic_tax_id(description))
        .or_else(|| extract_pipe_or_direct_mnemonic_tax_id(accession))
        .or_else(|| {
            pvault_storage::metadata::global_uniprot_reference().and_then(|r| {
                r.lookup_member(accession, description)
                    .and_then(|e| e.tax_id)
            })
        })
}

#[inline]
fn is_uniref_accession(accession: &str) -> bool {
    accession
        .as_bytes()
        .get(..6)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"UniRef"))
}

#[inline]
fn is_uniref_kv_token(token: &str) -> bool {
    let Some((key, _)) = token.split_once('=') else {
        return false;
    };
    !key.is_empty() && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Returns `true` iff `description` contains a `Tax=<Name>` field whose `<Name>` is a single
/// whitespace-free monomial token (such as a genus/family/superkingdom LCA like `Tax=Arabidopsis`).
fn has_monomial_uniref_tax_name(description: &str) -> bool {
    let bytes = description.as_bytes();
    if bytes.len() < 5 {
        return false;
    }
    let mut i = 3usize;
    while let Some(rel) = memchr::memchr(b'=', &bytes[i..]) {
        let pos = i + rel;
        let starts_at_field = pos == 3 || bytes[pos - 4].is_ascii_whitespace();
        if starts_at_field && &bytes[pos - 3..pos] == b"Tax" {
            let after = &description[pos + 1..];
            let mut token_count = 0usize;
            for tok in after.split_whitespace() {
                if is_uniref_kv_token(tok) {
                    break;
                }
                token_count += 1;
                if token_count > 1 {
                    return false;
                }
            }
            return token_count == 1;
        }
        i = pos + 1;
    }
    false
}

/// Parses a FASTA/A3M header line (with or without leading `'>'`) into a zero-allocation [`BorrowedHeaderView`].
#[inline]
#[must_use]
pub fn parse_fasta_header_view(raw_header_line: &str) -> BorrowedHeaderView<'_> {
    let (accession, description) = split_fasta_header_tokens(raw_header_line);
    let tax_id = resolve_header_tax_id(accession, description);

    BorrowedHeaderView {
        accession,
        description,
        tax_id,
        pre_meta: None,
    }
}

/// Decomposed FASTA/A3M sequence header (`><accession> <description>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedFastaHeader {
    pub accession: String,
    pub description: String,
    pub tax_id: Option<TaxId>,
}

/// Parses a FASTA/A3M header line (with or without leading `'>'`) into `(accession, description, tax_id)`.
#[must_use]
pub fn parse_fasta_header(raw_header_line: &str) -> ParsedFastaHeader {
    let view = parse_fasta_header_view(raw_header_line);
    ParsedFastaHeader {
        accession: view.accession.to_string(),
        description: view.description.to_string(),
        tax_id: view.tax_id,
    }
}

fn extract_repid_mnemonic_tax_id(description: &str) -> Option<TaxId> {
    let bytes = description.as_bytes();
    if bytes.len() < 7 {
        return None;
    }
    let mut i = 5usize;
    while let Some(rel) = memchr::memchr(b'=', &bytes[i..]) {
        let pos = i + rel;
        if &bytes[pos - 5..pos] == b"RepID" {
            let after = &description[pos + 1..];
            let token = after.split_whitespace().next()?;
            return extract_uniprot_mnemonic_tax_id(token);
        }
        i = pos + 1;
    }
    None
}

fn extract_pipe_or_direct_mnemonic_tax_id(accession: &str) -> Option<TaxId> {
    if let Some((_, last_seg)) = accession.rsplit_once('|')
        && let Some(tax) = extract_uniprot_mnemonic_tax_id(last_seg)
    {
        return Some(tax);
    }
    extract_uniprot_mnemonic_tax_id(accession)
}

/// Width-adaptive MSA column residue counter that uses `[u16; 26]` (`52 B/col` + `u16x8` SIMD reduction)
/// for clusters with `< 65,535` members and automatically widens to `[u32; 26]` if a cluster reaches
/// `>= 65,535` members.
pub(crate) enum AdaptiveColumnCounts {
    U16(Vec<[u16; Residue::COUNT]>),
    U32(Vec<[u32; Residue::COUNT]>),
}

impl AdaptiveColumnCounts {
    pub(crate) fn new(centroid: &[Residue], member_cap: usize) -> Self {
        let centroid_len = centroid.len();
        if member_cap < usize::from(u16::MAX) {
            let mut counts = vec![[0u16; Residue::COUNT]; centroid_len];
            for (c_idx, &res) in centroid.iter().enumerate() {
                counts[c_idx][res.as_usize()] += 1;
            }
            Self::U16(counts)
        } else {
            let mut counts = vec![[0u32; Residue::COUNT]; centroid_len];
            for (c_idx, &res) in centroid.iter().enumerate() {
                counts[c_idx][res.as_usize()] += 1;
            }
            Self::U32(counts)
        }
    }

    #[inline]
    pub(crate) fn ensure_capacity_for_next_member(&mut self, current_members: usize) {
        if current_members >= usize::from(u16::MAX) - 1
            && let Self::U16(counts16) = self
        {
            let counts32 = counts16.iter().map(|row| row.map(u32::from)).collect();
            *self = Self::U32(counts32);
        }
    }

    #[inline]
    pub(crate) fn into_entropy_bins(self, centroid_len: usize) -> Vec<EntropyBin> {
        let mut bins = Vec::with_capacity(centroid_len);
        match self {
            Self::U16(counts16) => {
                compute_column_entropy_bins_u16_into(centroid_len, &counts16, &mut bins);
            }
            Self::U32(counts32) => {
                compute_column_entropy_bins_into(centroid_len, &counts32, &mut bins);
            }
        }
        bins
    }
}

/// Canonical accumulator for cluster centroid initialization, column residue frequency tracking,
/// and `IngestCluster` assembly.
pub(crate) struct ClusterProfileAccumulator {
    pub(crate) centroid: Vec<Residue>,
    pub(crate) col_counts: AdaptiveColumnCounts,
    pub(crate) members: Vec<IngestMember>,
}

#[inline]
pub(crate) fn resolve_full_length_termini(
    accession: &str,
    description: &str,
) -> pvault_core::types::SequenceTermini {
    pvault_storage::metadata::resolve_sequence_termini(
        pvault_core::types::VaultEntityKind::FullLengthProtein,
        accession,
        description,
        pvault_storage::metadata::global_uniprot_reference().as_deref(),
    )
}

/// Fast-path restoration of canonical `Swiss-Prot` Selenocysteine (`U`) and Pyrrolysine (`O`)
/// residues at masked `Residue::X` positions via the active global `UniProtReferenceTable`
/// (`INV-UNIPROT-SEC-PYL-RESTORE-8`). Skips all lock/hash lookups when `residues` contains no `X`.
#[inline]
pub(crate) fn restore_special_residues_from_global_ref(
    accession: &str,
    description: &str,
    residues: &mut [Residue],
) -> usize {
    if !residues.contains(&Residue::X) {
        return 0;
    }
    let Some(ref_table) = pvault_storage::metadata::global_uniprot_reference() else {
        return 0;
    };
    ref_table.restore_special_residues_in_place(accession, description, residues)
}

/// Case-preserving `.a3m` ASCII fast-path counterpart of [`restore_special_residues_from_global_ref`]
/// (`INV-UNIPROT-SEC-PYL-RESTORE-8`). Returns `None` with zero allocation unless `slices` contains
/// an `'X'`/`'x'` at a canonical `Swiss-Prot` `U`/`O` site with exact matching ungapped length.
#[inline]
pub(crate) fn restore_special_residues_a3m_from_global_ref(
    accession: &str,
    description: &str,
    slices: &[&[u8]],
) -> Option<Vec<u8>> {
    if !slices
        .iter()
        .any(|s| s.iter().any(|&b| b == b'X' || b == b'x'))
    {
        return None;
    }
    let ref_table = pvault_storage::metadata::global_uniprot_reference()?;
    ref_table.restore_special_residues_a3m_slices(accession, description, slices)
}

impl ClusterProfileAccumulator {
    pub(crate) fn new(
        centroid: Vec<Residue>,
        c_acc: String,
        c_desc: String,
        c_tax: Option<TaxId>,
        member_cap: usize,
    ) -> anyhow::Result<Self> {
        let centroid_len = centroid.len();
        let centroid_len_u16 = u16::try_from(centroid_len)?;
        let col_counts = AdaptiveColumnCounts::new(&centroid, member_cap);
        let mut members = Vec::with_capacity(member_cap.max(1));
        let c_termini = resolve_full_length_termini(&c_acc, &c_desc);
        members.push(
            IngestMember::centroid(c_acc, c_desc, c_tax, centroid_len_u16).with_termini(c_termini),
        );
        Ok(Self {
            centroid,
            col_counts,
            members,
        })
    }

    pub(crate) fn push_encoded_member(
        &mut self,
        accession: String,
        description: String,
        tax_id: Option<TaxId>,
        encoded: EncodedMemberDelta,
    ) {
        let m_termini = resolve_full_length_termini(&accession, &description);
        self.members.push(
            IngestMember::aligned_member(
                accession,
                description,
                tax_id,
                encoded.seq_len,
                encoded.pct_id,
                encoded.cov,
                encoded.delta,
            )
            .with_termini(m_termini),
        );
    }

    pub(crate) fn into_cluster(
        self,
        family_accession: String,
        family_id_name: String,
    ) -> IngestCluster {
        let col_entropy_bins = self.col_counts.into_entropy_bins(self.centroid.len());
        IngestCluster {
            family_accession,
            family_id_name,
            centroid: self.centroid,
            col_entropy_bins,
            members: self.members,
        }
    }
}

pub(crate) fn accumulate_col_counts_from_delta_adaptive(
    centroid: &[Residue],
    delta: &SequenceDelta,
    col_counts: &mut AdaptiveColumnCounts,
) {
    match col_counts {
        AdaptiveColumnCounts::U16(c) => {
            accumulate_col_counts_from_delta(centroid, delta, c.as_mut_slice());
        }
        AdaptiveColumnCounts::U32(c) => {
            accumulate_col_counts_from_delta(centroid, delta, c.as_mut_slice());
        }
    }
}

pub(crate) fn accumulate_col_counts_from_delta<C: ColumnCountSlice + ?Sized>(
    centroid: &[Residue],
    delta: &SequenceDelta,
    col_counts: &mut C,
) {
    let mut c_pos = delta.start_pos as usize;
    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                let n = len.get() as usize;
                let end = (c_pos + n).min(centroid.len());
                for (c, &aa) in centroid[c_pos..end].iter().enumerate() {
                    col_counts.increment_col(c_pos + c, aa.as_usize());
                }
                c_pos += n;
            }
            DeltaOp::Substitute { ranks } => {
                let end = (c_pos + ranks.len()).min(centroid.len());
                for (offset, (&ref_aa, &rank)) in
                    centroid[c_pos..end].iter().zip(ranks.iter()).enumerate()
                {
                    let mut_aa = decode_sub_rank(ref_aa, rank);
                    col_counts.increment_col(c_pos + offset, mut_aa.as_usize());
                }
                c_pos += ranks.len();
            }
            DeltaOp::Delete { len } => {
                c_pos += len.get() as usize;
            }
            DeltaOp::Insert { .. } => {}
        }
    }
}

#[inline]
pub(crate) fn trim_ascii_slice(slice: &[u8]) -> &[u8] {
    let start = slice
        .iter()
        .position(|b| !b.is_ascii_whitespace() && *b != 0)
        .unwrap_or(slice.len());
    let end = slice
        .iter()
        .rposition(|b| !b.is_ascii_whitespace() && *b != 0)
        .map_or(start, |p| p + 1);
    &slice[start..end]
}

#[inline]
pub(crate) fn strip_nul_and_outer_whitespace(slice: &[u8]) -> &[u8] {
    trim_ascii_slice(slice)
}

#[inline]
pub(crate) fn parse_ascii_u32(slice: &[u8]) -> Option<u32> {
    let trimmed = trim_ascii_slice(slice);
    if trimmed.is_empty() {
        return None;
    }
    let mut val = 0u32;
    for &b in trimmed {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add(u32::from(b - b'0'))?;
    }
    Some(val)
}

#[inline]
pub(crate) fn parse_ascii_u16(slice: &[u8]) -> Option<u16> {
    u16::try_from(parse_ascii_u32(slice)?).ok()
}

/// Losslessly packs a slice of 26-state [`Residue`]s (`0..=25`) at 5 bits per residue (`8 residues per 5 bytes`),
/// delegating to the canonical 8-symbol word-packed kernel.
#[inline]
pub fn pack_residues_5bit(residues: &[Residue], out: &mut Vec<u8>) {
    let needed = packed_5bit_byte_len(residues.len());
    out.resize(needed, 0);
    pvault_core::packed::pack_residues_5bit_into(residues, out);
}

/// Losslessly unpacks `seq_len` 26-state [`Residue`]s (`0..=25`) from a 5-bit packed byte slice,
/// delegating to the canonical 8-symbol word-packed kernel.
#[inline]
pub fn unpack_residues_5bit(
    packed: &[u8],
    seq_len: usize,
    out: &mut Vec<Residue>,
) -> anyhow::Result<()> {
    let expected_bytes = packed_5bit_byte_len(seq_len);
    if packed.len() < expected_bytes {
        anyhow::bail!(
            "Truncated 5-bit sequence slice: expected {expected_bytes} bytes for {seq_len} residues, got {}",
            packed.len()
        );
    }
    if !pvault_core::packed::unpack_residues_5bit_into(packed, seq_len, out) {
        anyhow::bail!("Invalid 5-bit residue discriminant in packed sequence slice");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave3_uniref_monomial_lca_prefers_real_repid_species() {
        let kinb3 = parse_fasta_header(
            ">UniRef100_Q9ZUU8 SNF1-related protein kinase regulatory subunit beta-3 n=3 Tax=Arabidopsis TaxID=3701 RepID=KINB3_ARATH",
        );
        assert_eq!(kinb3.tax_id, TaxId::new(3702));

        let strain = parse_fasta_header(
            ">UniRef100_P0A6F5 60 kDa chaperonin n=152 Tax=Escherichia coli O157:H7 TaxID=83334 RepID=GROL_ECOLI",
        );
        assert_eq!(strain.tax_id, TaxId::new(83334));

        let group_mnemonic = parse_fasta_header(
            ">UniRef100_A0A123 Uncharacterized protein n=5 Tax=Brassicaceae TaxID=3700 RepID=A0A123_9BRAS",
        );
        assert_eq!(group_mnemonic.tax_id, TaxId::new(3700));
        assert!(
            group_mnemonic
                .tax_id
                .is_some_and(|t| t.get() < pvault_storage::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE)
        );

        let non_uniref = parse_fasta_header(
            ">tr|Q9ZUU8|Q9ZUU8_ARATH Regulatory subunit Tax=Arabidopsis TaxID=3701 RepID=KINB3_ARATH",
        );
        assert_eq!(non_uniref.tax_id, TaxId::new(3701));
    }

    #[test]
    fn test_pfam_resolve_multi_and_evicted_full_stub_detection() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let seed_p = tmp.path().join("Pfam-A.seed.gz");
        let full_p = tmp.path().join("Pfam-A.full.gz");
        let rp15_p = tmp.path().join("Pfam-A.rp15.gz");
        let rp35_p = tmp.path().join("Pfam-A.rp35.gz");
        std::fs::write(&seed_p, b"")?;
        std::fs::write(&full_p, b"")?;
        std::fs::write(&rp15_p, b"")?;
        std::fs::write(&rp35_p, b"")?;

        // Evicted 0-byte stub detector catches .seed.gz and .full.gz, ignoring retired .rp15/.rp35.
        let stubs = find_evicted_source_stubs_in_dir(tmp.path());
        assert_eq!(stubs, vec![full_p.clone(), seed_p.clone()]);

        // Multi-tier resolution accepts seed + full in either order.
        let inputs_fwd = [seed_p.clone(), full_p.clone()];
        let src_fwd =
            IngestSource::resolve_multi(&inputs_fwd, IngestFormat::Stockholm, None, None)?;
        assert_eq!(
            src_fwd,
            IngestSource::PfamMultiTier {
                seed_path: seed_p.clone(),
                full_path: Some(full_p.clone()),
            }
        );
        let inputs_rev = [full_p.clone(), seed_p.clone()];
        let src_rev =
            IngestSource::resolve_multi(&inputs_rev, IngestFormat::Stockholm, None, None)?;
        assert_eq!(src_rev, src_fwd);

        // Rejects legacy rp15/rp35 and > 2 inputs cleanly.
        let bad_rp15 = [seed_p.clone(), rp15_p];
        assert!(
            IngestSource::resolve_multi(&bad_rp15, IngestFormat::Stockholm, None, None).is_err()
        );
        let bad_three = [seed_p, full_p, rp35_p];
        assert!(
            IngestSource::resolve_multi(&bad_three, IngestFormat::Stockholm, None, None).is_err()
        );
        Ok(())
    }
}
