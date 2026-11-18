//! Drop-In `api.colabfold.com` Multi-Cluster MSA Synthesis, Taxonomic/Operon Multimer Pairing,
//! and In-Memory POSIX USTAR `.tar.gz` Archive Builder (`pvault_query::colabfold`).
//!
//! Core Invariants:
//! - Closed sum types (`ColabFoldSearchMode`, `ParalogPairingStrategy`) and
//!   niche-optimized parameter structs (`MultiClusterMsaQuery`, `PairedMsaQuery` using `NonZeroU16`,
//!   `NonZeroU32`, `Percentage`, and borrowed slices).
//! - Pre-decode `RoaringBitmap` member deduplication and row caps
//!   across top-$K$ homologous clusters before fetching Section 5 extents or running rANS decode.
//! - $O(1)$ `seq_tax_id` species intersection and paralog selection
//!   (`BestIdentity` or `OperonProximity`) across chains *before* Section 5 rANS decoding.
//! - Zero-disk, zero-external-tar-dependency in-memory POSIX USTAR `.tar.gz`
//!   archive generation via `flate2::write::GzEncoder`.

mod multimer;

use crate::reader::export::ExportedA3mSlab;
pub use crate::reader::export::{
    compute_projected_a3m_cov_and_qid, compute_stratified_cluster_quotas,
    select_coverage_aware_range_ids, select_strided_range_ids, select_strided_slice_ids,
};
use crate::reader::search::{
    HomologSearchParams, SeedCentroidEntry, VaultSearchExt, spans_1based_overlap,
};
use crate::reader::{
    ClusterFacetFilter, ExportedA3mRow, MsaHeaderFormat, MsaSubsamplingMode, TransitiveClusterHit,
    TransitiveQueryContext, VaultReader,
};
use bytes::Bytes;
use pvault_core::delta::transcode_to_a3m;
use pvault_core::search::{
    CompositionBiasMode, HomologSearchPassMode, PssmAlignmentOptions, PssmSeedCentroid,
    QueryPssmProfile, ScoringMode, SeqAlignmentOptions,
    align_pssm_to_scratch_target_with_score_floor, align_query_to_centroid,
    align_query_to_centroid_with_seq_options, compute_local_composition_bias,
    with_tls_aligner_scratch,
};
use pvault_core::types::{
    ClusterId, ConstructSpan1, EmittedRowSpan, Percentage, RawClusterMeta, Residue, SeqId,
    SequenceDelta, TaxId,
};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::num::{NonZeroU16, NonZeroU32};

pub(crate) use multimer::{
    MultimerChainTaxInput, MultimerPairingSummary, count_paired_species_and_operons_from_hits,
    synthesize_paired_msa_with_precomputed,
};
pub use multimer::{
    TarArchiveEntry, build_colabfold_tar_gz, extract_accession_numeric_id,
    resolve_operon_numeric_id,
};

/// Maximum total residues allowed across all chains in a single `ColabFold` request (`4,096`).
pub const MAX_COLABFOLD_QUERY_RESIDUES: usize = 4_096;

/// Maximum number of polypeptide chains in a multimer `.a3m` synthesis request (`8`).
pub const MAX_COLABFOLD_CHAINS: usize = 8;

/// Maximum number of polypeptide chains supported in fast pre-flight taxonomic/operon species pairing (`16`).
pub const MAX_PAIRING_CHAINS: usize = 16;

/// Hard ceiling on decoded MSA rows returned by a single `ColabFold` synthesis call (`16,384`).
pub const MAX_COLABFOLD_MSA_ROWS: u32 = 16_384;

/// Default top-$K$ homologous clusters merged per chain (`2,048`, retaining 100% of Pass 1 + Pass 2 aligned clusters).
pub const DEFAULT_MAX_CLUSTERS: NonZeroU16 = match NonZeroU16::new(2_048) {
    Some(v) => v,
    None => unreachable!(),
};

/// Default per-cluster row cap (`1,024`, preventing any single large cluster from monopolizing the 10,000-row budget).
pub const DEFAULT_MAX_SEQS_PER_CLUSTER: NonZeroU32 = match NonZeroU32::new(1_024) {
    Some(v) => v,
    None => unreachable!(),
};

/// Default total row cap across merged clusters (`10,000`, matching full-depth `api.colabfold.com` MSAs).
pub const DEFAULT_MAX_TOTAL_SEQS: NonZeroU32 = match NonZeroU32::new(10_000) {
    Some(v) => v,
    None => unreachable!(),
};

/// Closed sum type governing `api.colabfold.com` execution mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColabFoldSearchMode {
    /// Synthesizes unpaired per-chain MSA (`uniref.a3m`) only.
    #[default]
    UnpairedOnly,
    /// Synthesizes taxonomic/operon species-paired multimer MSA (`pair.a3m`) only.
    PairedOnly,
    /// Synthesizes both unpaired (`uniref.a3m`) and species-paired (`pair.a3m`) MSAs.
    UnpairedAndPaired,
}

impl ColabFoldSearchMode {
    /// Parses a `colabfold_batch` / `MMseqs2` wire `mode` parameter (`"all"`, `"env"`, `"unpaired"`,
    /// `"paired"`, `"unpaired+paired"`, etc.) into a strongly-typed [`ColabFoldSearchMode`].
    #[must_use]
    pub fn from_wire_mode(raw: &str, num_chains: usize) -> Self {
        let lower = raw.trim().to_ascii_lowercase();
        let has_unpaired = lower.contains("unpaired");
        let without_unpaired = lower.replace("unpaired", "");
        let has_paired = without_unpaired.contains("paired") || without_unpaired.contains("pair");
        let has_all_or_full = lower.contains("all") || lower.contains("full");

        if has_unpaired && has_paired {
            Self::UnpairedAndPaired
        } else if has_paired && !has_unpaired && !lower.contains("env") && !has_all_or_full {
            Self::PairedOnly
        } else if num_chains >= 2 && (has_all_or_full || has_paired) {
            Self::UnpairedAndPaired
        } else {
            Self::UnpairedOnly
        }
    }
}

/// Closed sum type governing `pdb70.m8` and `.cif` 3D template synthesis in `ColabFold` archives
/// (`size_of::<Option<ColabFoldTemplateMode>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColabFoldTemplateMode {
    /// Omits both `pdb70.m8` and `.cif` templates (e.g., `POST /ticket/pair`).
    Disabled = 1,
    /// Emits 13-column `pdb70.m8` template summary without rendering `.cif` files (`POST /ticket/msa` default).
    M8Only = 2,
    /// Emits both `pdb70.m8` and rendered `<id>.cif` coordinates (`POST /api/v1/colabfold/msa` and `bundle=full`).
    #[default]
    M8AndCif = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ColabFoldTemplateMode>>() == 1);

/// Closed sum type governing `.a3m` wire serialization (`INV-COLABFOLD-TAR-NUL-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColabFoldA3mWireFormat {
    /// Standalone `.a3m` text (`#<L>\t1\n>{header}\n...`) with zero `\x00` bytes.
    #[default]
    StandaloneCardinalityA3m = 1,
    /// `api.colabfold.com` `.tar.gz` section format: omits `#` cardinality line, uses disjoint
    /// integer `>{q_id}` header + unpadded `<Q_c>`, and terminates each section with `\x00`.
    ColabFoldTarNulSections = 2,
}

const _: () = assert!(core::mem::size_of::<Option<ColabFoldA3mWireFormat>>() == 1);

/// Assigns request-wide mutually disjoint integer query IDs across all chains (`INV-COLABFOLD-TAR-NUL-1`).
///
/// Explicit `u32` headers are preserved **iff** every chain header parses as a valid `u32` and all
/// parsed IDs are mutually distinct; otherwise **all** chains map deterministically to `101 + idx`.
#[must_use]
pub fn resolve_disjoint_colabfold_query_ids(parsed_chains: &[ParsedFastaChain]) -> Vec<u32> {
    resolve_disjoint_header_tokens(
        parsed_chains.iter().map(|c| c.header.as_str()),
        parsed_chains.len(),
    )
}

pub(crate) fn resolve_disjoint_header_tokens<'a, I>(headers: I, count: usize) -> Vec<u32>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut parsed = Vec::with_capacity(count);
    for hdr in headers {
        let tok = hdr
            .trim()
            .trim_start_matches('>')
            .split_ascii_whitespace()
            .next();
        if let Some(id) = tok.and_then(|t| t.parse::<u32>().ok())
            && !parsed.contains(&id)
        {
            parsed.push(id);
        } else {
            return (0..count)
                .map(|idx| 101u32.saturating_add(u32::try_from(idx).unwrap_or(0)))
                .collect();
        }
    }
    if parsed.len() == count {
        parsed
    } else {
        (0..count)
            .map(|idx| 101u32.saturating_add(u32::try_from(idx).unwrap_or(0)))
            .collect()
    }
}

/// Closed sum type governing whether environmental metagenomic databases (`bfd.mgnify30.metaeuk30.smag30.a3m`)
/// are synthesized in parallel alongside `uniref.a3m` (`size_of::<Option<ColabFoldEnvMode>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColabFoldEnvMode {
    /// Synthesizes primary `uniref.a3m` (and optional `pair.a3m`) only.
    #[default]
    PrimaryOnly = 1,
    /// Synthesizes environmental metagenomic `bfd.mgnify30.metaeuk30.smag30.a3m` in parallel with `uniref.a3m`.
    IncludeEnvDb = 2,
}

const _: () = assert!(core::mem::size_of::<Option<ColabFoldEnvMode>>() == 1);

impl ColabFoldEnvMode {
    /// Resolves whether environmental MSA synthesis should run for a wire `mode` string when `has_env_vault` is true.
    #[must_use]
    pub fn from_wire_mode(raw: &str, has_env_vault: bool) -> Self {
        if !has_env_vault {
            return Self::PrimaryOnly;
        }
        let lower = raw.trim().to_ascii_lowercase();
        if lower.is_empty()
            || lower.contains("env")
            || lower.contains("all")
            || lower == "unpaired"
            || lower == "unpaired+paired"
        {
            Self::IncludeEnvDb
        } else {
            Self::PrimaryOnly
        }
    }
}

/// Closed sum type governing intra-species paralog resolution during multimer pairing.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParalogPairingStrategy {
    /// Pairs each chain's highest-identity homolog (`pct_id_to_centroid`) within the shared `TaxId`.
    #[default]
    #[serde(alias = "greedy", alias = "best")]
    BestIdentity,
    /// Pairs paralogs from the same `TaxId` whose Section 4 sorted accession ranks (or `SeqId`s)
    /// differ by at most `max_rank_delta`, capturing prokaryotic operon co-localization.
    #[serde(alias = "operon")]
    OperonProximity { max_rank_delta: NonZeroU32 },
}

impl ParalogPairingStrategy {
    /// Parses a wire `pairing_strategy` / `--pairing` string (`"greedy"`, `"best"`, `"operon"`, or
    /// `"operon:<max_rank_delta>"`, case-insensitively) into a [`ParalogPairingStrategy`].
    #[must_use]
    pub fn from_wire_strategy(raw: Option<&str>, default_operon_delta: u32) -> Self {
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::BestIdentity;
        };
        let lower = trimmed.to_ascii_lowercase();
        if lower == "operon"
            || lower == "operon_proximity"
            || lower == "operon-proximity"
            || lower.starts_with("operon:")
        {
            let delta = trimmed
                .split(':')
                .nth(1)
                .and_then(|v| v.trim().parse::<u32>().ok())
                .or(Some(default_operon_delta.max(1)))
                .and_then(NonZeroU32::new)
                .unwrap_or(NonZeroU32::MIN);
            Self::OperonProximity {
                max_rank_delta: delta,
            }
        } else {
            // Both "greedy" and "best" (and any default fallback) map to BestIdentity
            Self::BestIdentity
        }
    }
}

/// Declarative specification for multi-cluster transitive MSA synthesis.
#[derive(Clone, Debug)]
pub struct MultiClusterMsaQuery<'a> {
    pub query_header: &'a str,
    pub query_residues: &'a [Residue],
    pub min_centroid_pct_id: Percentage,
    pub max_clusters: NonZeroU16,
    pub max_seqs_per_cluster: NonZeroU32,
    pub max_total_seqs: NonZeroU32,
    pub filter: ClusterFacetFilter<'a>,
    pub header_format: MsaHeaderFormat,
    pub subsampling: MsaSubsamplingMode,
    pub pass_mode: HomologSearchPassMode,
    pub external_seed_centroids: &'a [SeedCentroidEntry],
}

impl<'a> MultiClusterMsaQuery<'a> {
    /// Constructs a [`MultiClusterMsaQuery`] with standard `ColabFold` defaults.
    #[must_use]
    pub fn new(query_header: &'a str, query_residues: &'a [Residue]) -> Self {
        Self {
            query_header,
            query_residues,
            min_centroid_pct_id: Percentage::new(20).unwrap_or(Percentage::ZERO),
            max_clusters: DEFAULT_MAX_CLUSTERS,
            max_seqs_per_cluster: DEFAULT_MAX_SEQS_PER_CLUSTER,
            max_total_seqs: DEFAULT_MAX_TOTAL_SEQS,
            filter: ClusterFacetFilter::default(),
            header_format: MsaHeaderFormat::Accession,
            subsampling: MsaSubsamplingMode::default(),
            pass_mode: HomologSearchPassMode::TwoPassForced,
            external_seed_centroids: &[],
        }
    }
}

/// Cohesive output bundle from [`VaultReader::synthesize_query_msa`].
#[derive(Clone, Debug, PartialEq)]
pub struct SynthesizedMsaBundle {
    /// `ColabFold` cardinality header line (`#<L_Q>\t1`).
    pub cardinality_header: String,
    /// Query sequence header (`101` by `ColabFold` convention).
    pub query_header: String,
    /// Uppercase ASCII residues of the query (`[0..|Q|)`).
    pub query_ascii: Vec<u8>,
    /// Deduplicated projected homolog rows across all matched clusters stored in a contiguous slab.
    pub member_slab: ExportedA3mSlab,
    /// Matched cluster provenance ordered by descending alignment score.
    pub matched_clusters: Vec<TransitiveClusterHit>,
    /// Total candidate sequences across matched clusters prior to row caps.
    pub total_candidate_seqs: u32,
    /// Cached per-chain `QueryPssmProfile` reused by multimer paired `expandaln` realignment.
    pub query_pssm: Option<std::sync::Arc<QueryPssmProfile>>,
}

impl SynthesizedMsaBundle {
    /// Serializes the synthesized MSA under an explicit [`ColabFoldA3mWireFormat`] (`INV-COLABFOLD-TAR-NUL-1`).
    #[must_use]
    pub fn to_wire_bytes(&self, format: ColabFoldA3mWireFormat) -> Vec<u8> {
        match format {
            ColabFoldA3mWireFormat::StandaloneCardinalityA3m => {
                let approx_row_len = self.query_ascii.len() + 32;
                let mut out =
                    Vec::with_capacity((1 + self.member_slab.len()) * approx_row_len + 32);
                out.extend_from_slice(self.cardinality_header.as_bytes());
                out.push(b'\n');
                out.push(b'>');
                out.extend_from_slice(self.query_header.as_bytes());
                out.push(b'\n');
                out.extend_from_slice(&self.query_ascii);
                out.push(b'\n');
                self.member_slab.write_a3m_bytes_into(None, &mut out);
                out
            }
            ColabFoldA3mWireFormat::ColabFoldTarNulSections => {
                let q_id = self
                    .query_header
                    .trim()
                    .split_ascii_whitespace()
                    .next()
                    .and_then(|t| t.parse::<u32>().ok())
                    .unwrap_or(101);
                self.to_tar_nul_section_bytes(q_id)
            }
        }
    }

    /// Serializes a single `#`-free, `\x00`-terminated `.tar.gz` A3M section using `normalized_q_id`
    /// (`>{normalized_q_id}\n<query>\n...\x00`, `INV-COLABFOLD-TAR-NUL-1`).
    #[must_use]
    pub fn to_tar_nul_section_bytes(&self, normalized_q_id: u32) -> Vec<u8> {
        let approx_row_len = self.query_ascii.len() + 32;
        let mut out = Vec::with_capacity((1 + self.member_slab.len()) * approx_row_len + 32);
        out.push(b'>');
        multimer::write_u32_decimal_into(normalized_q_id, &mut out);
        out.push(b'\n');
        out.extend_from_slice(&self.query_ascii);
        out.push(b'\n');
        self.member_slab.write_a3m_bytes_into(None, &mut out);
        out.push(b'\0');
        out
    }

    /// Formats a 13-column `MMseqs2` / `ColabFold` (`pdb70.m8`) template summary table from the matched cluster hits,
    /// using the default integer query ID (`INV-CIGAR-MMSEQS-BIJECTION-1`, `INV-COLABFOLD-TAR-NUL-1`).
    #[must_use]
    pub fn to_pdb70_m8_bytes(&self) -> Vec<u8> {
        let q_id = self
            .query_header
            .trim()
            .split_ascii_whitespace()
            .next()
            .and_then(|t| t.parse::<u32>().ok())
            .unwrap_or(101);
        self.to_pdb70_m8_bytes_for_query_id(q_id)
    }

    /// Formats a 13-column `MMseqs2` / `ColabFold` (`pdb70.m8`) template summary table using `normalized_q_id`
    /// and exact 1D `matches_1d`, `mismatches_1d`, `gap_opens`, `aln_len`, and `cigar` (`INV-CIGAR-MMSEQS-BIJECTION-1`).
    #[must_use]
    pub fn to_pdb70_m8_bytes_for_query_id(&self, normalized_q_id: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.matched_clusters.len() * 96);
        for hit in &self.matched_clusters {
            if hit.aln_len == 0 || hit.cigar.is_empty() {
                continue;
            }
            let fident = f64::from(hit.matches_1d) / f64::from(hit.aln_len);
            let line = format!(
                "{normalized_q_id}\tcluster_{}_seq_{}\t{fident:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2e}\t{:.1}\t{}\n",
                hit.cluster_id.get(),
                hit.centroid_seq_id.get(),
                hit.aln_len,
                hit.mismatches_1d,
                hit.gap_opens,
                hit.query_span.start_1based(),
                hit.query_span.end_1based(),
                hit.centroid_span.start_1based(),
                hit.centroid_span.end_1based(),
                hit.e_value,
                hit.bit_score.max(1.0),
                hit.cigar,
            );
            out.extend_from_slice(line.as_bytes());
        }
        out
    }
}

/// Borrowed chain specification for multimer pairing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ChainQuery<'a> {
    pub chain_id: u16,
    pub header: &'a str,
    pub residues: &'a [Residue],
}

/// Owned parsed FASTA chain produced by [`parse_colabfold_fasta`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedFastaChain {
    pub chain_id: u16,
    pub header: String,
    pub raw_header: String,
    pub residues: Vec<Residue>,
    pub termini: pvault_core::types::SequenceTermini,
}

impl ParsedFastaChain {
    /// Borrows this chain as a terminus-aware [`pvault_core::types::PolypeptideSlice`].
    #[inline]
    #[must_use]
    pub fn as_polypeptide_slice(&self) -> pvault_core::types::PolypeptideSlice<'_> {
        pvault_core::types::PolypeptideSlice::with_termini(&self.residues, self.termini)
    }
}

/// Declarative specification for multimer taxonomic/operon pairing.
#[derive(Clone, Debug)]
pub struct PairedMsaQuery<'a> {
    pub chains: &'a [ChainQuery<'a>],
    pub min_centroid_pct_id: Percentage,
    pub max_clusters_per_chain: NonZeroU16,
    pub max_paired_rows: NonZeroU32,
    pub strategy: ParalogPairingStrategy,
    pub header_format: MsaHeaderFormat,
    pub pass_mode: HomologSearchPassMode,
}

/// Span metadata for a single species-paired ortholog row across all $M$ query chains inside [`PairedMsaSlab`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PairedOrthologRowSpan {
    pub tax_id: TaxId,
    pub mean_pct_id: Percentage,
    pub header_start: u32,
    pub header_len: u16,
    pub seq_start: u32,
    pub seq_len: u32,
}

/// Contiguous slab storing species-paired multimer ortholog rows without per-row heap allocations.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PairedMsaSlab {
    pub num_chains: u16,
    pub rows: Vec<PairedOrthologRowSpan>,
    pub member_seq_ids: Vec<SeqId>,
    /// Flat `1D` CSR (`rows.len() * usize::from(num_chains)`) cumulative byte offsets relative to
    /// `row.seq_start` delimiting each subunit chain's projected `.a3m` slice (`INV-COLABFOLD-TAR-NUL-1`).
    pub row_chain_seq_ends: Vec<u32>,
    pub buf: Vec<u8>,
}

impl PairedMsaSlab {
    #[inline]
    #[must_use]
    pub fn with_num_chains(num_chains: u16) -> Self {
        Self {
            num_chains,
            rows: Vec::new(),
            member_seq_ids: Vec::new(),
            row_chain_seq_ends: Vec::new(),
            buf: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.rows.len()
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn row_header(&self, idx: usize) -> &str {
        let Some(span) = self.rows.get(idx) else {
            return "";
        };
        let start = span.header_start as usize;
        let end = start + usize::from(span.header_len);
        std::str::from_utf8(&self.buf[start..end]).unwrap_or("")
    }

    #[inline]
    #[must_use]
    pub fn row_seq(&self, idx: usize) -> &[u8] {
        let Some(span) = self.rows.get(idx) else {
            return &[];
        };
        let start = span.seq_start as usize;
        let end = start + (span.seq_len as usize);
        &self.buf[start..end]
    }

    #[inline]
    #[must_use]
    pub fn row_chain_seq(&self, row_idx: usize, chain_idx: usize) -> &[u8] {
        let stride = usize::from(self.num_chains);
        if stride == 0 || chain_idx >= stride || row_idx >= self.rows.len() {
            return &[];
        }
        let base_idx = row_idx * stride;
        let Some(&rel_end) = self.row_chain_seq_ends.get(base_idx + chain_idx) else {
            return &[];
        };
        let rel_start = if chain_idx == 0 {
            0usize
        } else {
            self.row_chain_seq_ends
                .get(base_idx + chain_idx - 1)
                .copied()
                .unwrap_or(0) as usize
        };
        let row_bytes = self.row_seq(row_idx);
        let end = (rel_end as usize).min(row_bytes.len());
        let start = rel_start.min(end);
        &row_bytes[start..end]
    }

    #[inline]
    #[must_use]
    pub fn row_chain_seq_ends_slice(&self, idx: usize) -> &[u32] {
        let stride = usize::from(self.num_chains);
        if stride == 0 || idx >= self.rows.len() {
            return &[];
        }
        let start = idx * stride;
        let end = start + stride;
        self.row_chain_seq_ends.get(start..end).unwrap_or(&[])
    }

    #[inline]
    #[must_use]
    pub fn row_member_seq_ids(&self, idx: usize) -> &[SeqId] {
        let stride = usize::from(self.num_chains);
        if stride == 0 || idx >= self.rows.len() {
            return &[];
        }
        let start = idx * stride;
        let end = start + stride;
        self.member_seq_ids.get(start..end).unwrap_or(&[])
    }

    pub(crate) fn push_checked_span(
        &mut self,
        tax_id: TaxId,
        mean_pct_id: Percentage,
        header_start: usize,
        header_len: usize,
        seq_start: usize,
        seq_len: usize,
    ) -> anyhow::Result<()> {
        let header_start = u32::try_from(header_start)
            .map_err(|_| anyhow::anyhow!("PairedMsaSlab header_start exceeds u32::MAX"))?;
        let header_len = u16::try_from(header_len).map_err(|_| {
            anyhow::anyhow!("PairedMsaSlab header_len {header_len} exceeds u16::MAX")
        })?;
        let seq_start = u32::try_from(seq_start)
            .map_err(|_| anyhow::anyhow!("PairedMsaSlab seq_start exceeds u32::MAX"))?;
        let seq_len = u32::try_from(seq_len)
            .map_err(|_| anyhow::anyhow!("PairedMsaSlab seq_len {seq_len} exceeds u32::MAX"))?;
        self.rows.push(PairedOrthologRowSpan {
            tax_id,
            mean_pct_id,
            header_start,
            header_len,
            seq_start,
            seq_len,
        });
        Ok(())
    }

    pub(crate) fn extend_from_slab(&mut self, other: &Self) -> anyhow::Result<()> {
        if other.is_empty() {
            return Ok(());
        }
        if self.num_chains == 0 {
            self.num_chains = other.num_chains;
        }
        let base = u32::try_from(self.buf.len())
            .map_err(|_| anyhow::anyhow!("PairedMsaSlab buf exceeds u32::MAX"))?;
        self.buf.extend_from_slice(&other.buf);
        self.member_seq_ids.extend_from_slice(&other.member_seq_ids);
        self.row_chain_seq_ends
            .extend_from_slice(&other.row_chain_seq_ends);
        self.rows.reserve(other.rows.len());
        for &span in &other.rows {
            let header_start = base
                .checked_add(span.header_start)
                .ok_or_else(|| anyhow::anyhow!("PairedMsaSlab header_start overflow"))?;
            let seq_start = base
                .checked_add(span.seq_start)
                .ok_or_else(|| anyhow::anyhow!("PairedMsaSlab seq_start overflow"))?;
            self.rows.push(PairedOrthologRowSpan {
                tax_id: span.tax_id,
                mean_pct_id: span.mean_pct_id,
                header_start,
                header_len: span.header_len,
                seq_start,
                seq_len: span.seq_len,
            });
        }
        Ok(())
    }
}

/// Cohesive output bundle from [`VaultReader::synthesize_paired_msa`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SynthesizedPairedMsa {
    /// `ColabFold` multimer cardinality header (`#<L_1>,<L_2>\t1,1`).
    pub cardinality_header: String,
    /// Per-chain padded query header rows (`(>101, AA...---)`, `(>102, ---...BB)`).
    pub chain_query_rows: Vec<(String, Vec<u8>)>,
    /// Unpadded uppercase query residue ASCII per chain (`[0..|Q_c|)`).
    pub chain_unpadded_queries: Vec<Vec<u8>>,
    /// Request-wide mutually disjoint integer query IDs (`101, 102, ...` or preserved distinct `u32`s).
    pub disjoint_query_ids: Vec<u32>,
    /// Species/operon-paired ortholog rows ordered by descending `mean_pct_id` in a contiguous slab.
    pub slab: PairedMsaSlab,
}

impl SynthesizedPairedMsa {
    /// Serializes the paired multimer alignment under an explicit [`ColabFoldA3mWireFormat`] (`INV-COLABFOLD-TAR-NUL-1`).
    #[must_use]
    pub fn to_wire_bytes(&self, format: ColabFoldA3mWireFormat) -> Vec<u8> {
        match format {
            ColabFoldA3mWireFormat::StandaloneCardinalityA3m => {
                let mut out =
                    Vec::with_capacity((self.chain_query_rows.len() + self.slab.len()) * 128);
                out.extend_from_slice(self.cardinality_header.as_bytes());
                out.push(b'\n');
                for (hdr, seq) in &self.chain_query_rows {
                    out.push(b'>');
                    out.extend_from_slice(hdr.as_bytes());
                    out.push(b'\n');
                    out.extend_from_slice(seq);
                    out.push(b'\n');
                }
                for idx in 0..self.slab.len() {
                    out.push(b'>');
                    out.extend_from_slice(self.slab.row_header(idx).as_bytes());
                    out.push(b'\n');
                    out.extend_from_slice(self.slab.row_seq(idx));
                    out.push(b'\n');
                }
                out
            }
            ColabFoldA3mWireFormat::ColabFoldTarNulSections => {
                self.to_tar_nul_sections_bytes(&self.disjoint_query_ids)
            }
        }
    }

    /// Serializes `M` `#`-free, `\x00`-terminated per-chain A3M sections (`pair.a3m` in `api.colabfold.com` `.tar.gz`),
    /// emitting unpadded `<Q_c>` and per-subunit accession headers in identical row order (`INV-COLABFOLD-TAR-NUL-1`).
    #[must_use]
    pub fn to_tar_nul_sections_bytes(&self, normalized_q_ids: &[u32]) -> Vec<u8> {
        let num_chains = self.chain_unpadded_queries.len();
        let mut out = Vec::with_capacity((num_chains + self.slab.len() * num_chains) * 64);
        for (c_idx, q_ascii) in self.chain_unpadded_queries.iter().enumerate() {
            let q_id = normalized_q_ids
                .get(c_idx)
                .copied()
                .unwrap_or_else(|| 101u32.saturating_add(u32::try_from(c_idx).unwrap_or(0)));
            out.push(b'>');
            multimer::write_u32_decimal_into(q_id, &mut out);
            out.push(b'\n');
            out.extend_from_slice(q_ascii);
            out.push(b'\n');

            for row_idx in 0..self.slab.len() {
                let full_hdr = self.slab.row_header(row_idx);
                let sub_hdr = full_hdr.split('\t').nth(c_idx).unwrap_or(full_hdr);
                out.push(b'>');
                out.extend_from_slice(sub_hdr.as_bytes());
                out.push(b'\n');
                out.extend_from_slice(self.slab.row_chain_seq(row_idx, c_idx));
                out.push(b'\n');
            }
            out.push(b'\0');
        }
        out
    }
}

/// Parses a single- or multi-chain FASTA string (or raw amino acid sequence, including `:` chain
/// separators used by `ColabFold`) into validated [`ParsedFastaChain`] records.
pub fn parse_colabfold_fasta(raw_q: &str) -> anyhow::Result<Vec<ParsedFastaChain>> {
    let trimmed = raw_q.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Empty ColabFold query sequence");
    }

    let mut chains: Vec<ParsedFastaChain> = Vec::new();
    let mut total_residues = 0usize;

    if trimmed.starts_with('>') {
        let normalized: std::borrow::Cow<'_, str> =
            if trimmed.contains("\\n") || trimmed.contains("\\r") {
                std::borrow::Cow::Owned(trimmed.replace("\\r\\n", "\n").replace("\\n", "\n"))
            } else {
                std::borrow::Cow::Borrowed(trimmed)
            };
        let mut current_header: Option<(String, String)> = None;
        let mut current_seq = String::new();

        for line in normalized.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(hdr) = line.strip_prefix('>') {
                if let Some((prev_clean, prev_raw)) = current_header.take() {
                    push_parsed_chain(
                        &mut chains,
                        &prev_clean,
                        &prev_raw,
                        &current_seq,
                        &mut total_residues,
                    )?;
                    current_seq.clear();
                }
                let raw_hdr = sanitize_glued_sv_suffix(hdr.trim());
                let clean_hdr = raw_hdr
                    .split_whitespace()
                    .next()
                    .unwrap_or("101")
                    .to_owned();
                current_header = Some((clean_hdr, raw_hdr));
            } else {
                current_seq.push_str(line);
            }
        }
        if let Some((last_clean, last_raw)) = current_header.take() {
            push_parsed_chain(
                &mut chains,
                &last_clean,
                &last_raw,
                &current_seq,
                &mut total_residues,
            )?;
        }
    } else {
        // Raw sequence or colon-delimited multimer (`SEQ_A:SEQ_B`)
        for (idx, part) in trimmed.split(':').enumerate() {
            let hdr = format!("{}", 101 + idx);
            push_parsed_chain(&mut chains, &hdr, &hdr, part, &mut total_residues)?;
        }
    }

    if chains.is_empty() {
        anyhow::bail!("No valid protein chains found in query");
    }
    if chains.len() > MAX_COLABFOLD_CHAINS {
        anyhow::bail!(
            "Query chain count ({}) exceeds maximum ({MAX_COLABFOLD_CHAINS})",
            chains.len()
        );
    }
    Ok(chains)
}

/// Sanitizes glued `SV=<digits>_<annotation>` tokens in descriptive FASTA headers (e.g.
/// `SV=1_cytosolic component` -> `SV=1 cytosolic component`) while leaving the primary
/// FASTA identifier token completely untouched.
#[must_use]
pub(crate) fn sanitize_glued_sv_suffix(raw_hdr: &str) -> String {
    let trimmed = raw_hdr.trim();
    let Some(ws_idx) = trimmed.find(char::is_whitespace) else {
        return trimmed.to_owned();
    };
    let (id_tok, rest) = trimmed.split_at(ws_idx);
    if !rest.contains("SV=") {
        return trimmed.to_owned();
    }
    let mut out = String::with_capacity(trimmed.len());
    out.push_str(id_tok);
    for (idx, tok) in rest.split_whitespace().enumerate() {
        out.push(' ');
        let _ = idx;
        if let Some(after_sv) = tok.strip_prefix("SV=") {
            let digits_end = after_sv
                .bytes()
                .position(|b| !b.is_ascii_digit())
                .unwrap_or(after_sv.len());
            if digits_end > 0
                && after_sv.as_bytes().get(digits_end) == Some(&b'_')
                && digits_end + 1 < after_sv.len()
            {
                out.push_str("SV=");
                out.push_str(&after_sv[..digits_end]);
                out.push(' ');
                out.push_str(&after_sv[digits_end + 1..]);
                continue;
            }
        }
        out.push_str(tok);
    }
    out
}

/// Extracts the canonical primary accession from a FASTA identifier token (e.g. `sp|Q8GRN0|FLZ13_ARATH`
/// -> `Q8GRN0`, `Q9ZV48/1-862` -> `Q9ZV48`, `P04637.2` -> `P04637`).
#[inline]
#[must_use]
pub(crate) fn extract_canonical_query_accession(header: &str) -> Option<&str> {
    let tok = header
        .trim()
        .trim_start_matches('>')
        .split_whitespace()
        .next()
        .filter(|s| !s.is_empty())?;
    let core = if let Some((db, rest)) = tok.split_once('|')
        && matches!(
            db,
            "sp" | "tr" | "SP" | "TR" | "ref" | "gb" | "emb" | "dbj" | "pdb"
        ) {
        rest.split('|').next().unwrap_or(tok)
    } else {
        tok
    };
    let no_span = core.split('/').next().unwrap_or(core);
    let stem = no_span.split('.').next().unwrap_or(no_span);
    (!stem.is_empty()).then_some(stem)
}

/// Resolves a FASTA header token against [`pvault_storage::metadata::MetadataIndex`] by probing
/// the raw identifier token first, then the canonical decomposed accession (`sp|ACC|ENTRY` -> `ACC`),
/// and finally `UniRef100_{ACC}` / `UniRef90_{ACC}` representative keys.
#[must_use]
pub(crate) fn lookup_header_accession_seq_id(
    meta: &pvault_storage::metadata::MetadataIndex,
    header: &str,
) -> Option<SeqId> {
    let first_tok = header
        .trim()
        .trim_start_matches('>')
        .split_whitespace()
        .next()
        .filter(|s| !s.is_empty())?;
    if let Some(sid) = meta.lookup_accession(first_tok) {
        return Some(sid);
    }
    let acc = extract_canonical_query_accession(first_tok)?;
    if acc != first_tok
        && let Some(sid) = meta.lookup_accession(acc)
    {
        return Some(sid);
    }
    for prefix in ["UniRef100_", "UniRef90_", "UniRef50_"] {
        let candidate = format!("{prefix}{acc}");
        if let Some(sid) = meta.lookup_accession(&candidate) {
            return Some(sid);
        }
    }
    None
}

fn push_parsed_chain(
    chains: &mut Vec<ParsedFastaChain>,
    header: &str,
    raw_header: &str,
    raw_seq: &str,
    total_residues: &mut usize,
) -> anyhow::Result<()> {
    let mut residues = Vec::with_capacity(raw_seq.len());
    for b in raw_seq.bytes() {
        if b.is_ascii_whitespace() || b == b'-' || b == b'.' {
            continue;
        }
        let res = Residue::from_ascii(b)
            .ok_or_else(|| anyhow::anyhow!("Invalid amino acid character '{}'", b as char))?;
        residues.push(res);
    }
    if residues.is_empty() {
        anyhow::bail!("Chain '{header}' contains zero canonical amino acid residues");
    }
    *total_residues = total_residues.saturating_add(residues.len());
    if *total_residues > MAX_COLABFOLD_QUERY_RESIDUES {
        anyhow::bail!(
            "Total query length ({total_residues}) exceeds maximum ({MAX_COLABFOLD_QUERY_RESIDUES})"
        );
    }
    let chain_id = u16::try_from(chains.len()).unwrap_or(0);
    let clean_header = if header.is_empty() {
        format!("{}", 101 + usize::from(chain_id))
    } else {
        header.to_owned()
    };
    let full_header = if raw_header.is_empty() {
        clean_header.clone()
    } else {
        raw_header.to_owned()
    };
    chains.push(ParsedFastaChain {
        chain_id,
        header: clean_header,
        raw_header: full_header,
        residues,
        termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
    });
    Ok(())
}

pub trait VaultColabFoldExt<S: VaultStorage> {
    fn search_chain_homologous_clusters(
        &self,
        query: &MultiClusterMsaQuery<'_>,
    ) -> anyhow::Result<Vec<TransitiveClusterHit>>;

    fn synthesize_query_msa_from_clusters(
        &self,
        query: &MultiClusterMsaQuery<'_>,
        matched_clusters: Vec<TransitiveClusterHit>,
    ) -> anyhow::Result<SynthesizedMsaBundle>;

    fn synthesize_query_msa(
        &self,
        query: &MultiClusterMsaQuery<'_>,
    ) -> anyhow::Result<SynthesizedMsaBundle>;

    fn synthesize_paired_msa(
        &self,
        query: &PairedMsaQuery<'_>,
    ) -> anyhow::Result<SynthesizedPairedMsa>;
}

impl<S: VaultStorage> VaultColabFoldExt<S> for VaultReader<S> {
    fn search_chain_homologous_clusters(
        &self,
        query: &MultiClusterMsaQuery<'_>,
    ) -> anyhow::Result<Vec<TransitiveClusterHit>> {
        let q_res = query.query_residues;
        if q_res.is_empty() {
            anyhow::bail!("Query sequence cannot be empty");
        }
        if q_res.len() > MAX_COLABFOLD_QUERY_RESIDUES {
            anyhow::bail!(
                "Query length ({}) exceeds maximum ({MAX_COLABFOLD_QUERY_RESIDUES})",
                q_res.len()
            );
        }
        let max_clusters_usize = usize::from(query.max_clusters.get());
        let mut matched_clusters = self.search_homologous_clusters_with_params(
            q_res,
            &HomologSearchParams {
                min_pct_id: query.min_centroid_pct_id.get(),
                min_cov: 0,
                max_e_value: None,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::StandardBlosum62,
                pass_mode: query.pass_mode,
                candidate_seqs: None,
                external_seed_centroids: query.external_seed_centroids,
            },
        );
        matched_clusters.truncate(max_clusters_usize);
        Ok(matched_clusters)
    }

    fn synthesize_query_msa_from_clusters(
        &self,
        query: &MultiClusterMsaQuery<'_>,
        matched_clusters: Vec<TransitiveClusterHit>,
    ) -> anyhow::Result<SynthesizedMsaBundle> {
        let q_res = query.query_residues;
        let query_ascii: Vec<u8> = q_res.iter().map(|r| r.to_ascii_upper()).collect();
        let cardinality_header = format!("#{}\t1", q_res.len());
        let query_header = if query.query_header.is_empty() {
            "101".to_owned()
        } else {
            query.query_header.to_owned()
        };

        if matched_clusters.is_empty() {
            return Ok(SynthesizedMsaBundle {
                cardinality_header,
                query_header,
                query_ascii,
                member_slab: ExportedA3mSlab::default(),
                matched_clusters,
                total_candidate_seqs: 0,
                query_pssm: None,
            });
        }

        let max_total = query.max_total_seqs.get().min(MAX_COLABFOLD_MSA_ROWS) as usize;
        let max_per_cluster = query.max_seqs_per_cluster.get().min(MAX_COLABFOLD_MSA_ROWS) as usize;
        let decode_budget = max_total
            .saturating_mul(2)
            .min((MAX_COLABFOLD_MSA_ROWS as usize).saturating_mul(2));
        let query_pssm = build_cluster_expansion_pssm(
            self,
            q_res,
            &matched_clusters,
            query.external_seed_centroids,
        )
        .map(std::sync::Arc::new);
        let mut query_comp_bias = Vec::new();
        compute_local_composition_bias(q_res, &mut query_comp_bias);
        let dctx = ClusterDecodeContext {
            q_res,
            query_ascii: &query_ascii,
            query_pssm: query_pssm.as_deref(),
            query_comp_bias: &query_comp_bias,
            header_format: query.header_format,
        };
        let (scored_spans, cluster_bufs, total_candidate_seqs) =
            select_and_decode_stratified_members(
                self,
                &dctx,
                &matched_clusters,
                &query.filter,
                decode_budget,
                max_per_cluster,
            )?;
        let mut member_slab = filter_and_stratify_scored_projected_slab(
            query_ascii.len(),
            scored_spans,
            &cluster_bufs,
            max_total,
        );
        member_slab = crate::reader::subsample_exported_a3m_slab(member_slab, query.subsampling);

        Ok(SynthesizedMsaBundle {
            cardinality_header,
            query_header,
            query_ascii,
            member_slab,
            matched_clusters,
            total_candidate_seqs,
            query_pssm,
        })
    }

    /// Synthesizes a multi-cluster transitive MSA projected onto `query.query_residues` (`[0..|Q|)`),
    /// deduplicating `SeqId`s via a `RoaringBitmap` and applying `ClusterFacetFilter` and row caps
    /// *before* fetching Section 5 extents or decoding rANS streams.
    fn synthesize_query_msa(
        &self,
        query: &MultiClusterMsaQuery<'_>,
    ) -> anyhow::Result<SynthesizedMsaBundle> {
        let matched_clusters = self.search_chain_homologous_clusters(query)?;
        self.synthesize_query_msa_from_clusters(query, matched_clusters)
    }

    fn synthesize_paired_msa(
        &self,
        query: &PairedMsaQuery<'_>,
    ) -> anyhow::Result<SynthesizedPairedMsa> {
        multimer::synthesize_paired_msa_impl(self, query)
    }
}

#[derive(Copy, Clone)]
struct ClusterDecodeContext<'a> {
    q_res: &'a [Residue],
    query_ascii: &'a [u8],
    query_pssm: Option<&'a QueryPssmProfile>,
    query_comp_bias: &'a [i8],
    header_format: MsaHeaderFormat,
}

pub(crate) fn build_cluster_expansion_pssm<S: VaultStorage>(
    reader: &VaultReader<S>,
    q_res: &[Residue],
    matched_clusters: &[TransitiveClusterHit],
    external_seed_centroids: &[SeedCentroidEntry],
) -> Option<QueryPssmProfile> {
    if q_res.len() < 5 {
        return None;
    }
    let local_seeds = reader.extract_seed_centroids(q_res, matched_clusters, 64);
    let ext_slice = &external_seed_centroids[..external_seed_centroids.len().min(64)];
    if local_seeds.is_empty() && ext_slice.is_empty() {
        return None;
    }
    let mut seed_refs: Vec<PssmSeedCentroid<'_>> =
        Vec::with_capacity(local_seeds.len() + ext_slice.len());
    let mut local_iter = local_seeds.iter();
    let mut ext_iter = ext_slice.iter();
    loop {
        let mut progressed = false;
        if let Some(loc) = local_iter.next() {
            seed_refs.push(PssmSeedCentroid {
                residues: loc.residues.as_slice(),
                query_to_centroid: &loc.query_to_centroid,
                pct_id_aligned: loc.pct_id_aligned,
                member_count: loc.member_count,
            });
            progressed = true;
        }
        if let Some(ext) = ext_iter.next() {
            seed_refs.push(PssmSeedCentroid {
                residues: ext.residues.as_slice(),
                query_to_centroid: &ext.query_to_centroid,
                pct_id_aligned: ext.pct_id_aligned,
                member_count: ext.member_count,
            });
            progressed = true;
        }
        if !progressed {
            break;
        }
    }
    Some(QueryPssmProfile::from_seed_centroids(q_res, &seed_refs))
}

struct PreparedClusterCandidate<'a> {
    cluster_id: ClusterId,
    meta: RawClusterMeta,
    hit_cov_query: u8,
    hit_pct_id: u8,
    hit_q_to_c: &'a SequenceDelta,
    domain_span_0based: Option<(u16, u16)>,
    domain_group: u16,
    filtered_bitmap: Option<RoaringBitmap>,
    capacity: usize,
}

struct PreparedClusterPlan<'a> {
    cluster_id: ClusterId,
    meta: RawClusterMeta,
    hit_pct_id: u8,
    hit_q_to_c: &'a SequenceDelta,
    domain_span_0based: Option<(u16, u16)>,
    domain_group: u16,
    selected_raw_ids: Vec<u32>,
}

#[derive(Copy, Clone, Debug)]
struct ScoredProjectedRowSpan {
    cluster_idx: u32,
    span: crate::reader::ExportedA3mRowSpan,
    qcov: u8,
    qid: u8,
    domain_cov: u8,
    domain_group: Option<u16>,
    non_gap_cols: u16,
    first_q_col: u16,
    last_q_col: u16,
}

impl ScoredProjectedRowSpan {
    #[inline]
    fn header<'a>(&self, bufs: &'a [Vec<u8>]) -> &'a str {
        let buf = &bufs[self.cluster_idx as usize];
        let start = self.span.header_start as usize;
        let end = start + usize::from(self.span.header_len);
        std::str::from_utf8(&buf[start..end]).unwrap_or("")
    }

    #[inline]
    fn seq<'a>(&self, bufs: &'a [Vec<u8>]) -> &'a [u8] {
        let buf = &bufs[self.cluster_idx as usize];
        let start = self.span.seq_start as usize;
        let end = start + (self.span.seq_len as usize);
        &buf[start..end]
    }
}

#[derive(Default)]
struct ProjectedClusterSlab {
    rows: Vec<ScoredProjectedRowSpan>,
    buf: Vec<u8>,
}

#[derive(Copy, Clone, Debug)]
struct ProjectedRowMetrics {
    qcov: u8,
    qid: u8,
    domain_cov: u8,
    non_gap_cols: u16,
    first_q_col: u16,
    last_q_col: u16,
}

fn compute_projected_a3m_metrics(
    query_ascii: &[u8],
    a3m_ascii: &[u8],
    domain_span_0based: Option<(u16, u16)>,
) -> ProjectedRowMetrics {
    if query_ascii.is_empty() {
        return ProjectedRowMetrics {
            qcov: 0,
            qid: 0,
            domain_cov: 0,
            non_gap_cols: 0,
            first_q_col: 0,
            last_q_col: 0,
        };
    }
    let q_len = query_ascii.len();
    let dom_bounds = domain_span_0based.map(|(s, e)| (usize::from(s), usize::from(e).min(q_len)));
    let mut ref_col = 0usize;
    let mut non_gap = 0usize;
    let mut matches = 0usize;
    let mut dom_non_gap = 0usize;
    let mut first_q: Option<usize> = None;
    let mut last_q = 0usize;

    for &b in a3m_ascii {
        if b.is_ascii_lowercase() {
            continue;
        }
        if ref_col >= q_len {
            break;
        }
        let up = b.to_ascii_uppercase();
        if up != b'-' && up != b'.' {
            non_gap += 1;
            if up == query_ascii[ref_col].to_ascii_uppercase() {
                matches += 1;
            }
            if first_q.is_none() {
                first_q = Some(ref_col);
            }
            last_q = ref_col;
            if let Some((ds0, de0)) = dom_bounds
                && ref_col >= ds0
                && ref_col < de0
            {
                dom_non_gap += 1;
            }
        }
        ref_col += 1;
    }

    let qcov = u8::try_from(((non_gap * 100) / q_len).min(100)).unwrap_or(100);
    let qid = (matches * 100)
        .checked_div(non_gap)
        .map_or(0, |pct| u8::try_from(pct.min(100)).unwrap_or(100));
    let domain_cov = if let Some((ds0, de0)) = dom_bounds
        && de0 > ds0
    {
        u8::try_from(((dom_non_gap * 100) / (de0 - ds0)).min(100)).unwrap_or(100)
    } else {
        0
    };
    ProjectedRowMetrics {
        qcov,
        qid,
        domain_cov,
        non_gap_cols: u16::try_from(non_gap).unwrap_or(u16::MAX),
        first_q_col: u16::try_from(first_q.unwrap_or(0)).unwrap_or(u16::MAX),
        last_q_col: u16::try_from(last_q).unwrap_or(u16::MAX),
    }
}

fn hit_domain_span_0based(hit: &TransitiveClusterHit, query_len: usize) -> Option<(u16, u16)> {
    if query_len == 0 {
        return None;
    }
    let s0 = usize::from(hit.query_span.start_1based() - 1).min(query_len);
    let e0 = usize::from(hit.query_span.end_1based()).min(query_len);
    (e0 > s0).then(|| {
        (
            u16::try_from(s0).unwrap_or(0),
            u16::try_from(e0).unwrap_or(u16::MAX),
        )
    })
}

fn assign_domain_group(
    group_spans: &mut Vec<(u16, u16)>,
    span_0based: Option<(u16, u16)>,
    query_len: usize,
) -> u16 {
    let (s0, e0) = span_0based.unwrap_or((0, u16::try_from(query_len).unwrap_or(u16::MAX)));
    let cand_1based = (s0.saturating_add(1), e0.max(s0.saturating_add(1)));
    for (idx, existing) in group_spans.iter_mut().enumerate() {
        let ex_1based = (
            existing.0.saturating_add(1),
            existing.1.max(existing.0.saturating_add(1)),
        );
        if spans_1based_overlap(cand_1based, ex_1based, 10) {
            existing.0 = existing.0.min(s0);
            existing.1 = existing.1.max(e0);
            return u16::try_from(idx).unwrap_or(0);
        }
    }
    let idx = group_spans.len();
    group_spans.push((s0, e0));
    u16::try_from(idx).unwrap_or(0)
}

fn prepare_cluster_candidates<'a, S: VaultStorage>(
    reader: &VaultReader<S>,
    query_len: usize,
    matched_clusters: &'a [TransitiveClusterHit],
    filter: &ClusterFacetFilter<'_>,
    max_per_cluster: usize,
) -> anyhow::Result<(Vec<PreparedClusterCandidate<'a>>, usize, u32)> {
    let view = reader.index_view();
    let is_unconstrained = filter.is_unconstrained();
    let mut prepared = Vec::with_capacity(matched_clusters.len());
    let mut unique_clusters = RoaringBitmap::new();
    let mut total_candidate_seqs = 0u32;
    let mut group_spans: Vec<(u16, u16)> = Vec::with_capacity(4);

    for hit in matched_clusters {
        let Some(meta) = view.cluster_meta(hit.cluster_id) else {
            continue;
        };
        if unique_clusters.insert(hit.cluster_id.get()) {
            total_candidate_seqs = total_candidate_seqs.saturating_add(meta.member_count);
        }
        let (avail, filtered_bitmap) = if is_unconstrained {
            (meta.member_count as usize, None)
        } else {
            let bm = reader.filter_cluster_members(hit.cluster_id, filter)?;
            let len = usize::try_from(bm.len()).unwrap_or(usize::MAX);
            (len, Some(bm))
        };
        let domain_span_0based = hit_domain_span_0based(hit, query_len);
        let domain_group = assign_domain_group(&mut group_spans, domain_span_0based, query_len);
        prepared.push(PreparedClusterCandidate {
            cluster_id: hit.cluster_id,
            meta,
            hit_cov_query: hit.cov_query,
            hit_pct_id: hit.pct_id_aligned,
            hit_q_to_c: &hit.query_to_centroid,
            domain_span_0based,
            domain_group,
            filtered_bitmap,
            capacity: avail.min(max_per_cluster),
        });
    }
    Ok((prepared, group_spans.len().max(1), total_candidate_seqs))
}

fn select_and_decode_stratified_members<S: VaultStorage>(
    reader: &VaultReader<S>,
    dctx: &ClusterDecodeContext<'_>,
    matched_clusters: &[TransitiveClusterHit],
    filter: &ClusterFacetFilter<'_>,
    max_total: usize,
    max_per_cluster: usize,
) -> anyhow::Result<(Vec<ScoredProjectedRowSpan>, Vec<Vec<u8>>, u32)> {
    let (prepared, num_groups, total_candidate_seqs) = prepare_cluster_candidates(
        reader,
        dctx.q_res.len(),
        matched_clusters,
        filter,
        max_per_cluster,
    )?;
    let capacities: Vec<usize> = prepared.iter().map(|c| c.capacity).collect();
    let quotas = compute_stratified_cluster_quotas(&capacities, max_total);

    let mut emitted_by_group: Vec<RoaringBitmap> =
        (0..num_groups).map(|_| RoaringBitmap::new()).collect();
    let mut plans = Vec::with_capacity(prepared.len());
    let mut total_selected = 0usize;

    for (cand, quota) in prepared.into_iter().zip(quotas) {
        if quota == 0 || total_selected >= max_total {
            continue;
        }
        let effective_quota = quota.min(max_total.saturating_sub(total_selected));
        let g_idx = usize::from(cand.domain_group).min(emitted_by_group.len() - 1);
        let emitted_seq_ids = &mut emitted_by_group[g_idx];
        let selected_raw_ids = if let Some(ref bm) = cand.filtered_bitmap {
            let candidates: Vec<u32> = bm
                .iter()
                .filter(|&raw_id| !emitted_seq_ids.contains(raw_id))
                .collect();
            select_strided_slice_ids(&candidates, effective_quota)
        } else {
            select_coverage_aware_range_ids(
                reader,
                cand.cluster_id,
                &cand.meta,
                cand.hit_cov_query,
                effective_quota,
                emitted_seq_ids,
            )
        };
        if selected_raw_ids.is_empty() {
            continue;
        }
        for &raw_id in &selected_raw_ids {
            emitted_seq_ids.insert(raw_id);
        }
        total_selected += selected_raw_ids.len();
        plans.push(PreparedClusterPlan {
            cluster_id: cand.cluster_id,
            meta: cand.meta,
            hit_pct_id: cand.hit_pct_id,
            hit_q_to_c: cand.hit_q_to_c,
            domain_span_0based: cand.domain_span_0based,
            domain_group: cand.domain_group,
            selected_raw_ids,
        });
    }

    let decoded_per_cluster: Vec<Vec<ProjectedClusterSlab>> = plans
        .par_iter()
        .map(|plan| decode_projected_cluster_members(reader, dctx, plan))
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut bufs: Vec<Vec<u8>> = Vec::new();
    let mut cluster_iters: Vec<_> = decoded_per_cluster
        .into_iter()
        .map(|cluster_chunks| {
            let mut cluster_spans = Vec::new();
            for mut chunk in cluster_chunks {
                if chunk.rows.is_empty() {
                    continue;
                }
                let buf_idx = u32::try_from(bufs.len()).map_err(|_| {
                    anyhow::anyhow!("Projected cluster slab buffer count exceeds u32::MAX")
                })?;
                bufs.push(std::mem::take(&mut chunk.buf));
                for mut row in chunk.rows {
                    row.cluster_idx = buf_idx;
                    cluster_spans.push(row);
                }
            }
            Ok(cluster_spans.into_iter())
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut member_spans = Vec::with_capacity(total_selected);
    loop {
        let mut progressed = false;
        for iter in &mut cluster_iters {
            if let Some(row) = iter.next() {
                member_spans.push(row);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }

    if plans.len() > 1 {
        dedup_identical_seq_projections(&mut member_spans, &bufs);
    }

    Ok((member_spans, bufs, total_candidate_seqs))
}

fn dedup_identical_seq_projections(rows: &mut Vec<ScoredProjectedRowSpan>, bufs: &[Vec<u8>]) {
    let mut seen_once = RoaringBitmap::new();
    let mut multi_seq = RoaringBitmap::new();
    for r in rows.iter() {
        if let Some(sid) = r.span.seq_id
            && !seen_once.insert(sid.get())
        {
            multi_seq.insert(sid.get());
        }
    }
    if multi_seq.is_empty() {
        return;
    }

    let mut groups: std::collections::HashMap<u32, Vec<usize>> =
        std::collections::HashMap::with_capacity(
            usize::try_from(multi_seq.len()).unwrap_or(rows.len()),
        );
    for (idx, r) in rows.iter().enumerate() {
        if let Some(sid) = r.span.seq_id
            && multi_seq.contains(sid.get())
        {
            groups.entry(sid.get()).or_default().push(idx);
        }
    }

    let mut drop_mask = vec![false; rows.len()];
    for indices in groups.values() {
        for a in 0..indices.len() {
            let idx_a = indices[a];
            if drop_mask[idx_a] {
                continue;
            }
            for &idx_b in &indices[(a + 1)..] {
                if drop_mask[idx_b] {
                    continue;
                }
                if rows[idx_a].seq(bufs) == rows[idx_b].seq(bufs) {
                    let key_a = (rows[idx_a].domain_cov, rows[idx_a].qcov);
                    let key_b = (rows[idx_b].domain_cov, rows[idx_b].qcov);
                    if key_b > key_a {
                        rows.swap(idx_a, idx_b);
                    }
                    drop_mask[idx_b] = true;
                }
            }
        }
    }

    let mut pos = 0usize;
    rows.retain(|_| {
        let keep = !drop_mask[pos];
        pos += 1;
        keep
    });
}

/// Filters projected `.a3m` rows by member-level query coverage (`>= 50%` global or `>= 50%`
/// secondary-domain coverage on multi-domain queries, with graceful fallback on fragment-only
/// families) and stratifies them across the 10 sequence-identity buckets
/// (`[0.0-0.1] .. (0.9-1.0]`, `Mirdita et al. 2022` Methods §2.2.2) (`INV-CF-DIVERSITY-BUCKET-1`).
#[must_use]
pub fn filter_and_stratify_projected_rows(
    query_ascii: &[u8],
    rows: Vec<ExportedA3mRow>,
    max_total: usize,
) -> Vec<ExportedA3mRow> {
    if rows.is_empty() || max_total == 0 || query_ascii.is_empty() {
        return Vec::new();
    }
    let mut chunk = crate::reader::A3mChunkSlab {
        rows: Vec::with_capacity(rows.len()),
        buf: Vec::new(),
    };
    let mut scored_spans = Vec::with_capacity(rows.len());
    for row in &rows {
        let m = compute_projected_a3m_metrics(query_ascii, &row.a3m_ascii, None);
        if chunk
            .push_row_slices(row.seq_id, row.header.as_bytes(), &row.a3m_ascii)
            .is_err()
        {
            continue;
        }
        if let Some(&span) = chunk.rows.last() {
            scored_spans.push(ScoredProjectedRowSpan {
                cluster_idx: 0,
                span,
                qcov: m.qcov,
                qid: m.qid,
                domain_cov: 0,
                domain_group: None,
                non_gap_cols: m.non_gap_cols,
                first_q_col: m.first_q_col,
                last_q_col: m.last_q_col,
            });
        }
    }
    let bufs = [chunk.buf];
    let ordered_indices = select_stratified_and_front_loaded_indices(
        query_ascii.len(),
        &mut scored_spans,
        &bufs,
        max_total,
    );
    let mut opt_rows: Vec<Option<ExportedA3mRow>> = rows.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(ordered_indices.len());
    for idx in ordered_indices {
        if let Some(row) = opt_rows.get_mut(idx).and_then(Option::take) {
            out.push(row);
        }
    }
    out
}

fn infer_plan_free_secondary_domains(
    query_len: usize,
    scored_rows: &mut [ScoredProjectedRowSpan],
    bufs: &[Vec<u8>],
    min_cov_floor: u8,
) {
    let has_sub_domain_cand = scored_rows.iter().any(|r| {
        r.domain_group.is_none()
            && r.qcov < min_cov_floor
            && r.non_gap_cols >= 20
            && r.last_q_col >= r.first_q_col
    });
    if !has_sub_domain_cand {
        return;
    }
    let mut global_col_depth = vec![0u32; query_len];
    let mut count_global_pass = 0usize;
    for r in scored_rows.iter() {
        if r.qcov < min_cov_floor {
            continue;
        }
        count_global_pass += 1;
        let mut col = 0usize;
        for &b in r.seq(bufs) {
            if b.is_ascii_lowercase() {
                continue;
            }
            if col >= query_len {
                break;
            }
            if b != b'-' && b != b'.' {
                global_col_depth[col] = global_col_depth[col].saturating_add(1);
            }
            col += 1;
        }
    }
    if count_global_pass == 0 {
        return;
    }
    let low_depth_thresh = u32::try_from((count_global_pass / 4).clamp(1, 32)).unwrap_or(32);
    let mut group_spans: Vec<(u16, u16)> = vec![(0, u16::try_from(query_len).unwrap_or(u16::MAX))];
    for r in scored_rows.iter_mut() {
        if r.domain_group.is_some() {
            continue;
        }
        if r.qcov >= min_cov_floor {
            r.domain_group = Some(0);
            continue;
        }
        if r.non_gap_cols < 20 || r.last_q_col < r.first_q_col {
            continue;
        }
        let s0 = usize::from(r.first_q_col).min(query_len);
        let e0 = (usize::from(r.last_q_col) + 1).min(query_len);
        let span_len = e0.saturating_sub(s0);
        if span_len < 20 || usize::from(r.non_gap_cols) * 2 < span_len {
            continue;
        }
        let low_cov_cols = global_col_depth[s0..e0]
            .iter()
            .filter(|&&d| d < low_depth_thresh)
            .count();
        if low_cov_cols * 2 >= span_len {
            r.domain_cov = u8::try_from(((usize::from(r.non_gap_cols) * 100) / span_len).min(100))
                .unwrap_or(100);
            let span_u16 = (
                u16::try_from(s0).unwrap_or(0),
                u16::try_from(e0).unwrap_or(u16::MAX),
            );
            // Match against secondary groups [1..], creating a new secondary group if disjoint
            let cand_1based = (span_u16.0.saturating_add(1), span_u16.1.max(1));
            let mut matched_g: Option<u16> = None;
            for (g_idx, ex) in group_spans.iter_mut().enumerate().skip(1) {
                if spans_1based_overlap(cand_1based, (ex.0.saturating_add(1), ex.1.max(1)), 10) {
                    ex.0 = ex.0.min(span_u16.0);
                    ex.1 = ex.1.max(span_u16.1);
                    matched_g = u16::try_from(g_idx).ok();
                    break;
                }
            }
            let g = matched_g.unwrap_or_else(|| {
                let idx = group_spans.len();
                group_spans.push(span_u16);
                u16::try_from(idx).unwrap_or(1)
            });
            r.domain_group = Some(g);
        }
    }
}

fn select_stratified_with_domain_floors(
    scored_rows: &[ScoredProjectedRowSpan],
    buckets: &[Vec<usize>; 10],
    bucket_caps: &[usize; 10],
    max_total: usize,
) -> Vec<usize> {
    let max_group = scored_rows
        .iter()
        .filter_map(|r| r.domain_group)
        .max()
        .unwrap_or(0) as usize;
    let mut selected_indices: Vec<usize> = Vec::with_capacity(max_total);
    let mut is_selected = vec![false; scored_rows.len()];

    if max_group >= 1 {
        let num_groups = max_group + 1;
        let floor_per_group = (max_total / (num_groups * 2)).clamp(1, 16);
        let mut by_group: Vec<Vec<usize>> = vec![Vec::new(); num_groups];
        for &idx in buckets.iter().flatten() {
            if let Some(g) = scored_rows[idx].domain_group {
                by_group[usize::from(g).min(max_group)].push(idx);
            }
        }
        for group_rows in &by_group {
            if group_rows.is_empty() || selected_indices.len() >= max_total {
                continue;
            }
            let q = floor_per_group.min(max_total - selected_indices.len());
            for pos in crate::reader::search::select_strided_indices_pub(group_rows.len(), q) {
                let row_idx = group_rows[pos];
                if !is_selected[row_idx] {
                    is_selected[row_idx] = true;
                    selected_indices.push(row_idx);
                }
            }
        }
    }

    let rem_budget = max_total.saturating_sub(selected_indices.len());
    if rem_budget == 0 {
        return selected_indices;
    }
    if selected_indices.is_empty() {
        let bucket_quotas = compute_stratified_cluster_quotas(bucket_caps, rem_budget);
        for (bucket, quota) in buckets.iter().zip(bucket_quotas) {
            if quota == 0 {
                continue;
            }
            for pos in crate::reader::search::select_strided_indices_pub(bucket.len(), quota) {
                selected_indices.push(bucket[pos]);
            }
        }
        return selected_indices;
    }

    let rem_buckets: [Vec<usize>; 10] = core::array::from_fn(|b| {
        buckets[b]
            .iter()
            .copied()
            .filter(|&idx| !is_selected[idx])
            .collect()
    });
    let rem_caps: [usize; 10] = core::array::from_fn(|b| rem_buckets[b].len());
    let bucket_quotas = compute_stratified_cluster_quotas(&rem_caps, rem_budget);
    for (bucket, quota) in rem_buckets.iter().zip(bucket_quotas) {
        if quota == 0 {
            continue;
        }
        for pos in crate::reader::search::select_strided_indices_pub(bucket.len(), quota) {
            selected_indices.push(bucket[pos]);
        }
    }
    selected_indices
}

fn select_stratified_and_front_loaded_indices(
    query_len: usize,
    scored_rows: &mut [ScoredProjectedRowSpan],
    bufs: &[Vec<u8>],
    max_total: usize,
) -> Vec<usize> {
    if scored_rows.is_empty() || max_total == 0 || query_len == 0 {
        return Vec::new();
    }
    let n_rows = scored_rows.len();
    let count_ge_50 = scored_rows.iter().filter(|r| r.qcov >= 50).count();
    let count_ge_35 = scored_rows.iter().filter(|r| r.qcov >= 35).count();
    let min_cov_floor: u8 = if count_ge_50 >= 64 || count_ge_50 * 2 >= n_rows {
        50
    } else if count_ge_35 >= 32 || count_ge_35 * 2 >= n_rows {
        35
    } else {
        20
    };

    infer_plan_free_secondary_domains(query_len, scored_rows, bufs, min_cov_floor);

    let mut buckets: [Vec<usize>; 10] = core::array::from_fn(|_| Vec::new());
    let mut fallback_indices: Vec<usize> = Vec::new();

    for (idx, item) in scored_rows.iter().enumerate() {
        let passes_domain = item.domain_cov >= 50 && item.non_gap_cols >= 20;
        if item.qcov >= min_cov_floor || passes_domain {
            let b = (usize::from(item.qid) / 10).min(9);
            buckets[b].push(idx);
        } else if item.qcov >= 20 {
            fallback_indices.push(idx);
        }
    }

    let bucket_caps: [usize; 10] = core::array::from_fn(|b| buckets[b].len());
    let total_passing: usize = bucket_caps.iter().sum();

    let mut selected_indices: Vec<usize> = Vec::with_capacity(max_total.min(n_rows));
    if total_passing <= max_total {
        for bucket in &buckets {
            selected_indices.extend_from_slice(bucket);
        }
        // Only backfill lower-coverage fragments if total high-coverage rows are very sparse (< 64)
        if selected_indices.len() < 64 && !fallback_indices.is_empty() {
            let need = (64usize.min(max_total)).saturating_sub(selected_indices.len());
            selected_indices.extend(fallback_indices.into_iter().take(need));
        }
    } else {
        selected_indices =
            select_stratified_with_domain_floors(scored_rows, &buckets, &bucket_caps, max_total);
    }

    selected_indices.sort_unstable();
    front_load_diverse_projected_indices(
        query_len,
        |idx| scored_rows.get(idx).map_or(&[][..], |r| r.seq(bufs)),
        selected_indices,
    )
}

#[must_use]
fn filter_and_stratify_scored_projected_slab(
    query_len: usize,
    mut scored_rows: Vec<ScoredProjectedRowSpan>,
    bufs: &[Vec<u8>],
    max_total: usize,
) -> ExportedA3mSlab {
    let ordered_indices =
        select_stratified_and_front_loaded_indices(query_len, &mut scored_rows, bufs, max_total);
    if ordered_indices.is_empty() {
        return ExportedA3mSlab::default();
    }
    let total_bytes: usize = ordered_indices
        .iter()
        .filter_map(|&idx| scored_rows.get(idx))
        .map(|r| usize::from(r.span.header_len) + (r.span.seq_len as usize))
        .sum();
    let mut chunks = Vec::new();
    let mut cur = crate::reader::A3mChunkSlab {
        rows: Vec::with_capacity(ordered_indices.len()),
        buf: Vec::with_capacity(total_bytes.min((u32::MAX as usize) / 2)),
    };
    let mut total_rows = 0usize;
    for idx in ordered_indices {
        let Some(row) = scored_rows.get(idx) else {
            continue;
        };
        let hdr = row.header(bufs).as_bytes();
        let seq = row.seq(bufs);
        if !cur.rows.is_empty()
            && cur
                .buf
                .len()
                .saturating_add(hdr.len())
                .saturating_add(seq.len())
                > (u32::MAX as usize) / 2
        {
            chunks.push(std::mem::take(&mut cur));
        }
        if cur.push_row_slices(row.span.seq_id, hdr, seq).is_ok() {
            total_rows += 1;
        }
    }
    if !cur.rows.is_empty() {
        chunks.push(cur);
    }
    ExportedA3mSlab { chunks, total_rows }
}

/// Maximum number of `< 80%` mutually non-redundant Tier-1 lineages tracked during
/// `HHfilter`-style diversity front-loading (`INV-CF-HHFILTER-FRONTLOAD-2`).
const MAX_FRONT_LOADED_DIVERSE_REPS: usize = 1_024;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DiversityFrontLoadTier {
    Tier1Diverse,
    Tier2Moderate,
    Tier3Duplicate,
}

/// Reorders `selected_indices` into 3 priority tiers without dropping any rows:
/// 1. **Tier 1 (`< 80%` shared-column identity to all prior Tier-1 reps, up to `1,024` reps)**:
///    Mutually non-redundant evolutionary lineages placed at the front of the `.a3m`
///    alignment (`Meff_80 @ 1,000` window).
/// 2. **Tier 2 (`80%..90%` shared-column identity to a prior Tier-1 rep, or remaining rows after cap)**:
///    Moderately diverse clade variants placed immediately after Tier 1.
/// 3. **Tier 3 (`>= 90%` shared-column identity to a prior Tier-1 rep)**:
///    Near-duplicate isolates moved to the tail of the `.a3m`.
pub(crate) fn front_load_diverse_projected_indices<'a, F>(
    query_len: usize,
    seq_at: F,
    selected_indices: Vec<usize>,
) -> Vec<usize>
where
    F: Fn(usize) -> &'a [u8],
{
    if selected_indices.len() <= 1 || query_len == 0 {
        return selected_indices;
    }

    let n_sel = selected_indices.len();
    let mut ref_slab: Vec<u8> = Vec::with_capacity(n_sel.saturating_mul(query_len));
    let mut non_gap_counts: Vec<u16> = Vec::with_capacity(n_sel);
    for &row_idx in &selected_indices {
        let mut written = 0usize;
        let mut non_gap = 0u16;
        for &b in seq_at(row_idx) {
            if !b.is_ascii_lowercase() {
                let up = b.to_ascii_uppercase();
                if up != b'-' {
                    non_gap = non_gap.saturating_add(1);
                }
                ref_slab.push(up);
                written += 1;
                if written == query_len {
                    break;
                }
            }
        }
        while written < query_len {
            ref_slab.push(b'-');
            written += 1;
        }
        non_gap_counts.push(non_gap);
    }

    let min_shared_cols = 16.min(query_len).max(1);
    let mut tier1_rep_slots: Vec<usize> =
        Vec::with_capacity(n_sel.min(MAX_FRONT_LOADED_DIVERSE_REPS));
    let mut tier1_indices: Vec<usize> =
        Vec::with_capacity(n_sel.min(MAX_FRONT_LOADED_DIVERSE_REPS));
    let mut tier2_indices: Vec<usize> = Vec::new();
    let mut tier3_indices: Vec<usize> = Vec::new();

    for (slot, &row_idx) in selected_indices.iter().enumerate() {
        if tier1_rep_slots.len() >= MAX_FRONT_LOADED_DIVERSE_REPS {
            tier2_indices.push(row_idx);
            continue;
        }
        let cand_non_gap = usize::from(non_gap_counts[slot]);
        let cand_cols = &ref_slab[slot * query_len..(slot + 1) * query_len];
        let mut tier = DiversityFrontLoadTier::Tier1Diverse;

        for &rep_slot in &tier1_rep_slots {
            let rep_non_gap = usize::from(non_gap_counts[rep_slot]);
            if cand_non_gap.min(rep_non_gap) < min_shared_cols {
                continue;
            }
            let rep_cols = &ref_slab[rep_slot * query_len..(rep_slot + 1) * query_len];
            let (shared_non_gap, matches) =
                pvault_core::simd::count_shared_non_gap_and_matches(cand_cols, rep_cols);
            if shared_non_gap < min_shared_cols {
                continue;
            }
            if matches * 10 >= shared_non_gap * 9 {
                tier = DiversityFrontLoadTier::Tier3Duplicate;
                break;
            } else if matches * 5 >= shared_non_gap * 4 {
                tier = DiversityFrontLoadTier::Tier2Moderate;
            }
        }

        match tier {
            DiversityFrontLoadTier::Tier1Diverse => {
                tier1_rep_slots.push(slot);
                tier1_indices.push(row_idx);
            }
            DiversityFrontLoadTier::Tier2Moderate => {
                tier2_indices.push(row_idx);
            }
            DiversityFrontLoadTier::Tier3Duplicate => {
                tier3_indices.push(row_idx);
            }
        }
    }

    tier1_indices.extend(tier2_indices);
    tier1_indices.extend(tier3_indices);
    tier1_indices
}

fn align_centroid_for_projection(
    dctx: &ClusterDecodeContext<'_>,
    profile: &crate::reader::CentroidProfile,
) -> SequenceDelta {
    let q_res = dctx.q_res;
    with_tls_aligner_scratch(|scratch| {
        scratch.target_aa.clear();
        scratch.target_aa.extend_from_slice(&profile.residues);
        if let Some(pssm) = dctx.query_pssm
            && let Some(aln) = align_pssm_to_scratch_target_with_score_floor(
                q_res,
                pssm,
                PssmAlignmentOptions {
                    min_pct_id: 0,
                    comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: Some(&profile.entropy_bins),
                },
                i32::MIN,
                Some(dctx.query_comp_bias),
                scratch,
            )
        {
            return aln.query_to_centroid;
        }
        if let Some(aln) = align_query_to_centroid_with_seq_options(
            q_res,
            &profile.residues,
            SeqAlignmentOptions {
                min_pct_id: 0,
                min_score: i32::MIN,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: Some(&profile.entropy_bins),
                precomputed_comp_bias: Some(dctx.query_comp_bias),
            },
            scratch,
        ) {
            return aln.query_to_centroid;
        }
        align_query_to_centroid(q_res, &profile.residues).query_to_centroid
    })
}

fn delta_query_span_1based(delta: &SequenceDelta) -> Option<(u16, u16)> {
    use pvault_core::types::DeltaOp;
    let mut q_pos = usize::from(delta.start_pos);
    let mut first_q: Option<usize> = None;
    let mut last_q = 0usize;
    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                let n = usize::from(len.get());
                if first_q.is_none() {
                    first_q = Some(q_pos + 1);
                }
                q_pos += n;
                last_q = q_pos;
            }
            DeltaOp::Substitute { ranks } => {
                if first_q.is_none() {
                    first_q = Some(q_pos + 1);
                }
                q_pos += ranks.len();
                last_q = q_pos;
            }
            DeltaOp::Delete { len } => {
                q_pos += usize::from(len.get());
            }
            DeltaOp::Insert { .. } => {}
        }
    }
    first_q.map(|fq| {
        (
            u16::try_from(fq).unwrap_or(u16::MAX),
            u16::try_from(last_q.max(fq)).unwrap_or(u16::MAX),
        )
    })
}

/// Compact `12 B` summary of an overhang-clipped projected `.a3m` row (`INV-COLABFOLD-EXPANDALN-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProjectedIndelProfile {
    pub aligned_query_span: Option<ConstructSpan1>,
    pub non_gap_cols: u16,
    pub internal_del_runs: u16,
    pub internal_del_cols: u16,
    pub internal_ins_residues: u16,
}

const _: () = assert!(core::mem::size_of::<ProjectedIndelProfile>() == 12);

impl ProjectedIndelProfile {
    #[inline]
    #[must_use]
    pub(crate) const fn needs_direct_pssm_realignment(
        self,
        seq_len: u16,
        query_len: usize,
    ) -> bool {
        let seq_len_usize = seq_len as usize;
        let max_gapless = if seq_len_usize < query_len {
            seq_len_usize
        } else {
            query_len
        };
        self.internal_del_cols > 0
            || self.internal_ins_residues > 0
            || (self.non_gap_cols as usize) < max_gapless
    }

    #[inline]
    #[must_use]
    pub(crate) const fn total_internal_indels(self) -> u32 {
        (self.internal_del_cols as u32) + (self.internal_ins_residues as u32)
    }
}

/// Strips all lowercase target overhang insertions before `first_q_col` and after `last_q_col`
/// (including lowercase runs immediately preceding trailing `'-'` query gaps such as `"MMMmmm--"`)
/// in-place inside `buf[seq_start..]`, rebasing `span` identically (`INV-COLABFOLD-EXPANDALN-1`, `INV-A3M-SPAN-BIJECTION-1`).
pub(crate) fn clip_a3m_terminal_target_overhangs_in_place(
    buf: &mut Vec<u8>,
    seq_start: usize,
    query_len: usize,
    span: EmittedRowSpan,
) -> EmittedRowSpan {
    if query_len == 0 || seq_start >= buf.len() {
        return span;
    }
    let slice = &buf[seq_start..];
    let mut first_aligned_rel: Option<usize> = None;
    let mut last_aligned_rel = 0usize;
    let mut q_col = 0usize;
    for (rel, &b) in slice.iter().enumerate() {
        if b.is_ascii_lowercase() {
            continue;
        }
        if q_col < query_len && b != b'-' && b != b'.' {
            if first_aligned_rel.is_none() {
                first_aligned_rel = Some(rel);
            }
            last_aligned_rel = rel;
        }
        q_col += 1;
    }

    let Some(first_rel) = first_aligned_rel else {
        let mut leading_clipped = 0u16;
        let mut write = seq_start;
        for read in seq_start..buf.len() {
            let b = buf[read];
            if b.is_ascii_lowercase() {
                leading_clipped = leading_clipped.saturating_add(1);
            } else {
                buf[write] = b;
                write += 1;
            }
        }
        buf.truncate(write);
        return span.rebase_clipped(leading_clipped, 0);
    };

    let mut leading_clipped = 0u16;
    let mut trailing_clipped = 0u16;
    let end = buf.len();
    for (rel, &b) in buf[seq_start..end].iter().enumerate() {
        if b.is_ascii_lowercase() {
            if rel < first_rel {
                leading_clipped = leading_clipped.saturating_add(1);
            } else if rel > last_aligned_rel {
                trailing_clipped = trailing_clipped.saturating_add(1);
            }
        }
    }
    if leading_clipped == 0 && trailing_clipped == 0 {
        return span;
    }

    let first_abs = seq_start + first_rel;
    let last_abs = seq_start + last_aligned_rel;
    let mut write = seq_start;
    for read in seq_start..end {
        let b = buf[read];
        if b.is_ascii_lowercase() && (read < first_abs || read > last_abs) {
            continue;
        }
        buf[write] = b;
        write += 1;
    }
    buf.truncate(write);
    span.rebase_clipped(leading_clipped, trailing_clipped)
}

#[must_use]
pub(crate) fn compute_projected_indel_profile(
    query_len: usize,
    clipped_a3m: &[u8],
) -> ProjectedIndelProfile {
    if query_len == 0 || clipped_a3m.is_empty() {
        return ProjectedIndelProfile::default();
    }
    let mut first_q: Option<usize> = None;
    let mut last_q = 0usize;
    let mut non_gap = 0usize;
    let mut q_col = 0usize;
    for &b in clipped_a3m {
        if b.is_ascii_lowercase() {
            continue;
        }
        if q_col >= query_len {
            break;
        }
        if b != b'-' && b != b'.' {
            non_gap += 1;
            if first_q.is_none() {
                first_q = Some(q_col);
            }
            last_q = q_col;
        }
        q_col += 1;
    }
    let Some(fq) = first_q else {
        return ProjectedIndelProfile::default();
    };

    let mut internal_del_runs = 0u16;
    let mut internal_del_cols = 0u16;
    let mut internal_ins_residues = 0u16;
    let mut in_del = false;
    let mut cur_q = 0usize;
    for &b in clipped_a3m {
        if b.is_ascii_lowercase() {
            if cur_q > fq && cur_q <= last_q {
                internal_ins_residues = internal_ins_residues.saturating_add(1);
                in_del = false;
            }
            continue;
        }
        if cur_q >= query_len {
            break;
        }
        if cur_q > fq && cur_q < last_q && (b == b'-' || b == b'.') {
            internal_del_cols = internal_del_cols.saturating_add(1);
            if !in_del {
                internal_del_runs = internal_del_runs.saturating_add(1);
                in_del = true;
            }
        } else {
            in_del = false;
        }
        cur_q += 1;
    }

    let aligned_query_span = u16::try_from(fq + 1)
        .ok()
        .zip(u16::try_from(last_q + 1).ok())
        .and_then(|(s, e)| ConstructSpan1::from_raw_1based(s, e));
    ProjectedIndelProfile {
        aligned_query_span,
        non_gap_cols: u16::try_from(non_gap).unwrap_or(u16::MAX),
        internal_del_runs,
        internal_del_cols,
        internal_ins_residues,
    }
}

pub(crate) struct DirectPssmRealignSpec<'a, S: VaultStorage> {
    pub reader: &'a VaultReader<S>,
    pub tctx: &'a TransitiveQueryContext<'a>,
    pub pssm: &'a QueryPssmProfile,
    pub query_comp_bias: &'a [i8],
    pub domain_span_0based: Option<(u16, u16)>,
    pub seq_id: SeqId,
    pub seq_len: u16,
}

/// Runs skip-guarded `MMseqs2 expandaln`-equivalent direct `QueryPssmProfile` DP realignment on a
/// non-centroid homolog, clipping terminal target overhangs and replacing `seq_buf[seq_start..]`
/// iff the `>= 50%` shorter-span overlap guard and pure local core-span Gotoh objective (`score_a3m_row_gotoh`)
/// improve over the transitive projection (`INV-COLABFOLD-EXPANDALN-1`).
pub(crate) fn realign_projected_member_if_beneficial<S: VaultStorage>(
    spec: &DirectPssmRealignSpec<'_, S>,
    trans_profile: ProjectedIndelProfile,
    seq_buf: &mut Vec<u8>,
    seq_start: usize,
    row_span: &mut EmittedRowSpan,
    direct_scratch: &mut Vec<u8>,
) -> bool {
    let query_len = spec.tctx.query.len();
    if query_len == 0 || !trans_profile.needs_direct_pssm_realignment(spec.seq_len, query_len) {
        return false;
    }
    with_tls_aligner_scratch(|scratch| {
        if spec
            .reader
            .decode_cluster_member_residues_into(spec.tctx, spec.seq_id, &mut scratch.target_aa)
            .is_err()
            || scratch.target_aa.is_empty()
        {
            return false;
        }
        let Some(aln) = align_pssm_to_scratch_target_with_score_floor(
            spec.tctx.query,
            spec.pssm,
            PssmAlignmentOptions {
                min_pct_id: 0,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: None,
            },
            i32::MIN,
            Some(spec.query_comp_bias),
            scratch,
        ) else {
            return false;
        };
        let Ok(raw_direct_a3m) = transcode_to_a3m(spec.tctx.query, &aln.query_to_centroid) else {
            return false;
        };
        direct_scratch.clear();
        direct_scratch.extend_from_slice(&raw_direct_a3m);
        let decoded_len = u16::try_from(scratch.target_aa.len()).unwrap_or(u16::MAX);
        let direct_span = clip_a3m_terminal_target_overhangs_in_place(
            direct_scratch,
            0,
            query_len,
            EmittedRowSpan::full_length(decoded_len),
        );
        let direct_profile = compute_projected_indel_profile(query_len, direct_scratch);
        let Some(direct_q_span) = direct_profile.aligned_query_span else {
            return false;
        };

        let trans_qcov = (usize::from(trans_profile.non_gap_cols) * 100) / query_len;
        if trans_qcov >= 30 {
            if let Some(trans_q_span) = trans_profile.aligned_query_span
                && !direct_q_span.overlaps_shorter_pct(trans_q_span, 50)
            {
                return false;
            }
        } else if let Some((ds0, de0)) = spec.domain_span_0based
            && usize::from(de0.saturating_sub(ds0)) * 2 <= query_len
            && let Some(dom_span) = ConstructSpan1::from_raw_1based(
                ds0.saturating_add(1),
                de0.max(ds0.saturating_add(1)),
            )
            && !direct_q_span.overlaps_shorter_pct(dom_span, 50)
        {
            return false;
        }

        let trans_score = spec.pssm.score_a3m_row_gotoh(&seq_buf[seq_start..]);
        let direct_score = spec.pssm.score_a3m_row_gotoh(direct_scratch);
        let improves = direct_score > trans_score
            || (direct_score == trans_score
                && direct_profile.total_internal_indels() < trans_profile.total_internal_indels());
        if improves {
            seq_buf.truncate(seq_start);
            seq_buf.extend_from_slice(direct_scratch);
            *row_span = direct_span;
        }
        improves
    })
}

fn select_refined_centroid_alignment(
    dctx: &ClusterDecodeContext<'_>,
    plan: &PreparedClusterPlan<'_>,
    profile: &crate::reader::CentroidProfile,
) -> Option<SequenceDelta> {
    if plan.hit_pct_id >= 50 || plan.meta.member_count <= 1 || dctx.query_pssm.is_none() {
        return None;
    }
    let cand = align_centroid_for_projection(dctx, profile);
    let keep = if let Some((ds0, de0)) = plan.domain_span_0based
        && usize::from(de0.saturating_sub(ds0)) * 2 <= dctx.q_res.len()
    {
        delta_query_span_1based(&cand).is_some_and(|ref_span| {
            spans_1based_overlap(ref_span, (ds0.saturating_add(1), de0.max(1)), 10)
        })
    } else {
        true
    };
    keep.then_some(cand)
}

struct MemberSlabDecodeEnv<'a, S: VaultStorage> {
    reader: &'a VaultReader<S>,
    tctx: &'a TransitiveQueryContext<'a>,
    dctx: &'a ClusterDecodeContext<'a>,
    seq_dir: &'a pvault_storage::format::SeqDirView<'a>,
    first_seq_id: u32,
    domain_span: Option<(u16, u16)>,
    domain_group: Option<u16>,
}

fn decode_single_projected_member_into_slab<S: VaultStorage>(
    env: &MemberSlabDecodeEnv<'_, S>,
    raw_id: u32,
    slab: &mut ProjectedClusterSlab,
    direct_scratch: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let seq_id = SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
    let seq_len = env
        .seq_dir
        .seq_lens()
        .get(raw_id as usize)
        .copied()
        .unwrap_or(0);
    let query_len = env.dctx.query_ascii.len();
    let seq_start = slab.buf.len();
    let (_, raw_row_span) =
        env.reader
            .project_member_to_query_a3m_into(env.tctx, seq_id, None, &mut slab.buf)?;
    let mut row_span = clip_a3m_terminal_target_overhangs_in_place(
        &mut slab.buf,
        seq_start,
        query_len,
        raw_row_span,
    );

    if raw_id != env.first_seq_id
        && let Some(pssm) = env.dctx.query_pssm
    {
        let trans_profile = compute_projected_indel_profile(query_len, &slab.buf[seq_start..]);
        let _ = realign_projected_member_if_beneficial(
            &DirectPssmRealignSpec {
                reader: env.reader,
                tctx: env.tctx,
                pssm,
                query_comp_bias: env.dctx.query_comp_bias,
                domain_span_0based: env.domain_span,
                seq_id,
                seq_len,
            },
            trans_profile,
            &mut slab.buf,
            seq_start,
            &mut row_span,
            direct_scratch,
        );
    }

    let m = compute_projected_a3m_metrics(
        env.dctx.query_ascii,
        &slab.buf[seq_start..],
        env.domain_span,
    );
    let seq_len_written = slab.buf.len() - seq_start;
    let header_start = slab.buf.len();
    crate::reader::export::write_member_a3m_header_with_span_into(
        env.reader,
        seq_id,
        seq_len,
        row_span,
        env.dctx.header_format,
        &mut slab.buf,
    );
    let header_len = slab.buf.len() - header_start;
    let span = crate::reader::ExportedA3mRowSpan {
        seq_id: Some(seq_id),
        header_start: u32::try_from(header_start)
            .map_err(|_| anyhow::anyhow!("Projected cluster slab header_start exceeds u32::MAX"))?,
        header_len: u16::try_from(header_len).map_err(|_| {
            anyhow::anyhow!("Projected A3M header length {header_len} exceeds u16::MAX")
        })?,
        seq_start: u32::try_from(seq_start)
            .map_err(|_| anyhow::anyhow!("Projected cluster slab seq_start exceeds u32::MAX"))?,
        seq_len: u32::try_from(seq_len_written).map_err(|_| {
            anyhow::anyhow!("Projected A3M seq_len {seq_len_written} exceeds u32::MAX")
        })?,
    };
    slab.rows.push(ScoredProjectedRowSpan {
        cluster_idx: 0,
        span,
        qcov: m.qcov,
        qid: m.qid,
        domain_cov: m.domain_cov,
        domain_group: env.domain_group,
        non_gap_cols: m.non_gap_cols,
        first_q_col: m.first_q_col,
        last_q_col: m.last_q_col,
    });
    Ok(())
}

fn decode_projected_cluster_members<S: VaultStorage>(
    reader: &VaultReader<S>,
    dctx: &ClusterDecodeContext<'_>,
    plan: &PreparedClusterPlan<'_>,
) -> anyhow::Result<Vec<ProjectedClusterSlab>> {
    let cluster_id = plan.cluster_id;
    let meta = &plan.meta;
    let selected_raw_ids = plan.selected_raw_ids.as_slice();
    let profile = reader.unpack_centroid_profile(cluster_id)?;
    let refined_q_to_c = select_refined_centroid_alignment(dctx, plan, &profile);
    let q_to_c_ref = refined_q_to_c.as_ref().unwrap_or(plan.hit_q_to_c);

    let block_bytes = if selected_raw_ids.len() == 1 && selected_raw_ids[0] == meta.first_seq_id {
        Bytes::new()
    } else {
        let extent = meta
            .delta_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
        reader.storage().fetch_extent(extent)?
    };
    let tctx = TransitiveQueryContext {
        cluster_id,
        meta,
        profile: &profile,
        query: dctx.q_res,
        q_to_c: q_to_c_ref,
        block_bytes: &block_bytes,
    };

    let min_grain = pvault_storage::config::PvaultResourceConfig::global()
        .query
        .rayon_grain_for_centroid_len(profile.residues.len())
        .max(1);
    let seq_dir = reader.index_view().seq_dir();
    let env = MemberSlabDecodeEnv {
        reader,
        tctx: &tctx,
        dctx,
        seq_dir: &seq_dir,
        first_seq_id: meta.first_seq_id,
        domain_span: plan.domain_span_0based,
        domain_group: Some(plan.domain_group),
    };
    let cap_hint = dctx.q_res.len() + 32;

    selected_raw_ids
        .par_chunks(min_grain)
        .map(|chunk_ids| {
            let mut slab = ProjectedClusterSlab {
                rows: Vec::with_capacity(chunk_ids.len()),
                buf: Vec::with_capacity(chunk_ids.len() * cap_hint),
            };
            let mut direct_scratch = Vec::with_capacity(cap_hint);
            for &raw_id in chunk_ids {
                decode_single_projected_member_into_slab(
                    &env,
                    raw_id,
                    &mut slab,
                    &mut direct_scratch,
                )?;
            }
            Ok(slab)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{
        ColabFoldSearchMode, ParalogPairingStrategy, SeqId, compute_projected_a3m_cov_and_qid,
        compute_stratified_cluster_quotas, filter_and_stratify_projected_rows,
        parse_colabfold_fasta, select_strided_range_ids, select_strided_slice_ids,
    };
    use crate::reader::ExportedA3mRow;
    use roaring::RoaringBitmap;
    use std::num::NonZeroU32;

    #[test]
    fn test_colabfold_search_mode_from_wire_mode_strict_msa_vs_pair() {
        assert_eq!(
            ColabFoldSearchMode::from_wire_mode("env", 1),
            ColabFoldSearchMode::UnpairedOnly
        );
        assert_eq!(
            ColabFoldSearchMode::from_wire_mode("env", 2),
            ColabFoldSearchMode::UnpairedOnly,
            "mode=env on multimer /ticket/msa must default to UnpairedOnly"
        );
        assert_eq!(
            ColabFoldSearchMode::from_wire_mode("unpaired", 2),
            ColabFoldSearchMode::UnpairedOnly
        );
        assert_eq!(
            ColabFoldSearchMode::from_wire_mode("paired", 2),
            ColabFoldSearchMode::PairedOnly
        );
        assert_eq!(
            ColabFoldSearchMode::from_wire_mode("all", 2),
            ColabFoldSearchMode::UnpairedAndPaired
        );
        assert_eq!(
            ColabFoldSearchMode::from_wire_mode("full", 2),
            ColabFoldSearchMode::UnpairedAndPaired
        );
        assert_eq!(
            ColabFoldSearchMode::from_wire_mode("unpaired+paired", 2),
            ColabFoldSearchMode::UnpairedAndPaired
        );
    }

    #[test]
    fn test_parse_colabfold_fasta_inline_escaped_newlines() {
        let single = parse_colabfold_fasta(r">101\nACDEFGHIKLMNPQRSTVWY").unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].header, "101");
        assert_eq!(single[0].residues.len(), 20);

        let multimer =
            parse_colabfold_fasta(r">chainA desc\r\nACDEF\nGHIKL\n>chainB\nMNPQRSTVWY").unwrap();
        assert_eq!(multimer.len(), 2);
        assert_eq!(multimer[0].header, "chainA");
        assert_eq!(multimer[0].raw_header, "chainA desc");
        assert_eq!(multimer[0].residues.len(), 10);
        assert_eq!(multimer[1].header, "chainB");
        assert_eq!(multimer[1].raw_header, "chainB");
        assert_eq!(multimer[1].residues.len(), 10);
    }

    #[test]
    fn test_paralog_pairing_strategy_wire_aliases() {
        for greedy_alias in [
            None,
            Some(""),
            Some("greedy"),
            Some("GREEDY"),
            Some("best"),
            Some("BEST"),
        ] {
            assert_eq!(
                ParalogPairingStrategy::from_wire_strategy(greedy_alias, 20),
                ParalogPairingStrategy::BestIdentity
            );
        }
        assert_eq!(
            ParalogPairingStrategy::from_wire_strategy(Some("operon"), 20),
            ParalogPairingStrategy::OperonProximity {
                max_rank_delta: NonZeroU32::new(20).unwrap(),
            }
        );
        assert_eq!(
            ParalogPairingStrategy::from_wire_strategy(Some("OPERON:35"), 20),
            ParalogPairingStrategy::OperonProximity {
                max_rank_delta: NonZeroU32::new(35).unwrap(),
            }
        );
    }

    #[test]
    fn test_stratified_water_filling_cluster_quotas() {
        // 4 clusters with capacities [256, 256, 10, 1] and total budget 100:
        // Base pass: [1, 1, 1, 1] (rem 96) -> water-filled across remaining capacities:
        // Cluster 3 caps at 1, Cluster 2 caps at 10, Clusters 0 and 1 split the rest (45 and 44).
        let quotas = compute_stratified_cluster_quotas(&[256, 256, 10, 1], 100);
        assert_eq!(quotas, vec![45, 44, 10, 1]);
        assert_eq!(quotas.iter().sum::<usize>(), 100);

        // When total budget is smaller than the number of clusters, top-ranked clusters get 1 row each.
        let tight = compute_stratified_cluster_quotas(&[50, 50, 50, 50, 50], 3);
        assert_eq!(tight, vec![1, 1, 1, 0, 0]);
    }

    #[test]
    fn test_strided_range_and_slice_member_selection() {
        let empty_bm = RoaringBitmap::new();
        // Quota 1 always picks the centroid (first_seq_id)
        assert_eq!(select_strided_range_ids(100, 50, 1, &empty_bm), vec![100]);
        // Quota 5 across [100..109) (m = 9): i * 8 / 4 -> offsets 0, 2, 4, 6, 8
        assert_eq!(
            select_strided_range_ids(100, 9, 5, &empty_bm),
            vec![100, 102, 104, 106, 108]
        );
        // Slice variant matches range variant
        let cands: Vec<u32> = (100..109).collect();
        assert_eq!(
            select_strided_slice_ids(&cands, 5),
            vec![100, 102, 104, 106, 108]
        );
    }

    #[test]
    fn test_compute_projected_a3m_cov_and_qid_with_insertions_and_gaps() {
        let q = b"ACDEFGHIKL";
        // Exact match with lowercase insertions -> 100% cov, 100% qid
        assert_eq!(
            compute_projected_a3m_cov_and_qid(q, b"ACDEvvFGHIKL"),
            (100, 100)
        );
        // 50% coverage (5 aligned, 5 gaps), 3/5 = 60% identity
        assert_eq!(
            compute_projected_a3m_cov_and_qid(q, b"ACDPP-----"),
            (50, 60)
        );
        // 30% coverage fragment
        assert_eq!(
            compute_projected_a3m_cov_and_qid(q, b"ACD-------"),
            (30, 100)
        );
    }

    #[test]
    fn test_filter_and_stratify_projected_rows_drops_short_fragments_when_full_length_present() {
        let q = b"ACDEFGHIKL";
        let rows = vec![
            ExportedA3mRow {
                seq_id: SeqId::new(1),
                header: ">full1".to_string(),
                a3m_ascii: b"ACDEFGHIKL".to_vec(),
            },
            ExportedA3mRow {
                seq_id: SeqId::new(2),
                header: ">full2".to_string(),
                a3m_ascii: b"ACDEF-----".to_vec(), // 50% cov
            },
            ExportedA3mRow {
                seq_id: SeqId::new(3),
                header: ">frag".to_string(),
                a3m_ascii: b"ACD-------".to_vec(), // 30% cov (< 50% floor, since 2/3 >= 50%)
            },
        ];
        // When max_total = 2, only the two >= 50% coverage rows should be retained
        let filtered = filter_and_stratify_projected_rows(q, rows, 2);
        assert_eq!(filtered.len(), 2);
        assert_eq!(filtered[0].header, ">full1");
        assert_eq!(filtered[1].header, ">full2");
    }

    #[test]
    fn test_filter_and_stratify_projected_rows_front_loads_diverse_lineages() {
        let q = b"ACDEFGHIKL";
        let rows = vec![
            ExportedA3mRow {
                seq_id: SeqId::new(1),
                header: ">rep1_100pct".to_string(),
                a3m_ascii: b"ACDEFGHIKL".to_vec(),
            },
            ExportedA3mRow {
                seq_id: SeqId::new(2),
                header: ">dup1_90pct_to_rep1".to_string(),
                // 9/10 matches to rep1 -> Tier 3 (>= 90% redundant)
                a3m_ascii: b"ACDEFGHIKV".to_vec(),
            },
            ExportedA3mRow {
                seq_id: SeqId::new(3),
                header: ">mod1_80pct_to_rep1".to_string(),
                // 8/10 matches to rep1 -> Tier 2 (80%..90% redundant)
                a3m_ascii: b"ACDEFGHIVW".to_vec(),
            },
            ExportedA3mRow {
                seq_id: SeqId::new(4),
                header: ">rep2_60pct_to_rep1".to_string(),
                // 6/10 matches to rep1 -> Tier 1 (< 80% redundant, new diverse lineage)
                a3m_ascii: b"ACDEFGMNPQ".to_vec(),
            },
            ExportedA3mRow {
                seq_id: SeqId::new(5),
                header: ">rep3_40pct_to_rep1_and_rep2".to_string(),
                // 4/10 matches to rep1 and 4/10 to rep2 -> Tier 1 (< 80% redundant)
                a3m_ascii: b"ACDEQRSTVW".to_vec(),
            },
        ];

        let ordered = filter_and_stratify_projected_rows(q, rows, 10);
        let headers: Vec<&str> = ordered.iter().map(|r| r.header.as_str()).collect();
        assert_eq!(
            headers,
            vec![
                ">rep1_100pct",
                ">rep2_60pct_to_rep1",
                ">rep3_40pct_to_rep1_and_rep2",
                ">mod1_80pct_to_rep1",
                ">dup1_90pct_to_rep1",
            ],
            "Tier 1 (<80% mutually diverse) must precede Tier 2 (80..90%) and Tier 3 (>=90%) without dropping rows"
        );
    }

    #[test]
    fn test_front_load_diverse_projected_indices_demotes_redundant_50pct_fragment() {
        // 40-residue query
        let q = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        let rows = vec![
            ExportedA3mRow {
                seq_id: SeqId::new(1),
                header: ">rep1_full_100pct".to_string(),
                a3m_ascii: b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY".to_vec(),
            },
            ExportedA3mRow {
                seq_id: SeqId::new(2),
                header: ">frag1_50pct_cov_100pct_id_to_rep1".to_string(),
                // 20/40 non-gap coverage (50%), 20/20 (100%) overlap identity with rep1 -> Tier 3 redundant!
                a3m_ascii: b"ACDEFGHIKLMNPQRSTVWY--------------------".to_vec(),
            },
            ExportedA3mRow {
                seq_id: SeqId::new(3),
                header: ">rep2_diverse_full".to_string(),
                // 0/40 identity to rep1 -> Tier 1 diverse lineage
                a3m_ascii: b"WWWWWWWWWWWWWWWWWWWWYYYYYYYYYYYYYYYYYYYY".to_vec(),
            },
        ];

        let ordered = filter_and_stratify_projected_rows(q, rows, 10);
        let headers: Vec<&str> = ordered.iter().map(|r| r.header.as_str()).collect();
        assert_eq!(
            headers,
            vec![
                ">rep1_full_100pct",
                ">rep2_diverse_full",
                ">frag1_50pct_cov_100pct_id_to_rep1",
            ],
            "100%-identical 50%-coverage fragment (20 >= 16 shared non-gap columns) must be demoted behind diverse Tier-1 lineages"
        );
    }

    #[test]
    fn test_two_domain_500aa_query_retains_100aa_secondary_domain_homologs() -> anyhow::Result<()> {
        use super::{MultiClusterMsaQuery, VaultColabFoldExt};
        use pvault_core::types::{Residue, TopologyMode};
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::reader::VaultReader;
        use pvault_storage::writer::VaultWriter;
        use pvault_test_utils::parse_stockholm_stream;
        use std::fmt::Write as _;
        use std::io::Cursor;

        // 500-aa query: 350-aa Domain A (70% global cov) + 50-aa linker + 100-aa Domain B (20% global cov)
        let dom_a_pat = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
        let dom_a: Vec<u8> = dom_a_pat.iter().copied().cycle().take(350).collect();
        let linker: Vec<u8> = b"GGGGS".iter().copied().cycle().take(50).collect();
        let dom_b_pat = b"HPHWFRKCLVNDYTWQSMPCVGHKLMNPQRTWYCFGHIKLMNPQRSTVWY";
        let dom_b: Vec<u8> = dom_b_pat.iter().copied().cycle().take(100).collect();
        let mut query_ascii = Vec::with_capacity(500);
        query_ascii.extend_from_slice(&dom_a);
        query_ascii.extend_from_slice(&linker);
        query_ascii.extend_from_slice(&dom_b);
        assert_eq!(query_ascii.len(), 500);

        // 1) Plan-free `filter_and_stratify_projected_rows`: 70 Domain A homologs + 8 Domain B homologs
        let mut raw_rows = Vec::with_capacity(78);
        for i in 0..70u32 {
            let mut a3m = dom_a.clone();
            a3m[usize::try_from(i).unwrap() % 350] = b'A';
            a3m.resize(500, b'-');
            raw_rows.push(ExportedA3mRow {
                seq_id: SeqId::new(i + 1),
                header: format!(">domA_{i}"),
                a3m_ascii: a3m,
            });
        }
        for j in 0..8u32 {
            let mut a3m = vec![b'-'; 400];
            let mut db = dom_b.clone();
            db[usize::try_from(j).unwrap() % 100] = b'V';
            a3m.extend_from_slice(&db);
            raw_rows.push(ExportedA3mRow {
                seq_id: SeqId::new(100 + j),
                header: format!(">domB_{j}"),
                a3m_ascii: a3m,
            });
        }
        let filtered = filter_and_stratify_projected_rows(&query_ascii, raw_rows, 200);
        let retained_dom_b = filtered
            .iter()
            .filter(|r| r.header.starts_with(">domB_"))
            .count();
        assert_eq!(
            retained_dom_b, 8,
            "All 8 homologs of 100-aa Domain B must survive global >=50% filter on 500-aa query"
        );

        // 2) Full end-to-end `synthesize_query_msa` across a synthetic 2-family `.pvault`
        let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID DomA_350\n#=GF AC PF20001.1\n");
        let dom_a_str = std::str::from_utf8(&dom_a)?;
        for i in 0..68usize {
            let mut s = dom_a.clone();
            s[i % 350] = b'A';
            let _ = writeln!(sto, "DOMA_{i:02}/1-350 {}", std::str::from_utf8(&s)?);
        }
        let _ = writeln!(sto, "DOMA_WT/1-350 {dom_a_str}\n//");
        sto.push_str("# STOCKHOLM 1.0\n#=GF ID DomB_100\n#=GF AC PF20002.1\n");
        for j in 0..6usize {
            let mut s = dom_b.clone();
            if j > 0 {
                s[j % 100] = b'V';
            }
            let _ = writeln!(sto, "DOMB_{j:02}/1-100 {}", std::str::from_utf8(&s)?);
        }
        sto.push_str("//\n");

        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("colabfold_2dom.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let q_res: Vec<Residue> = query_ascii
            .iter()
            .map(|&b| Residue::from_ascii(b).expect("valid"))
            .collect();
        let bundle = reader.synthesize_query_msa(&MultiClusterMsaQuery::new("101", &q_res))?;
        assert_eq!(bundle.matched_clusters.len(), 2);
        let has_dom_a = bundle
            .member_slab
            .iter_rows()
            .any(|(_, hdr, _)| hdr.contains("DOMA_"));
        let has_dom_b = bundle
            .member_slab
            .iter_rows()
            .any(|(_, hdr, _)| hdr.contains("DOMB_"));
        assert!(
            has_dom_a && has_dom_b,
            "Synthesized MSA must retain both DomA and DomB rows"
        );
        Ok(())
    }

    #[test]
    fn test_dedup_identical_seq_projections_collapses_identical_rescues_and_keeps_disjoint_repeats()
    {
        let sid = SeqId::new(7).expect("nonzero");
        let full_a3m = b"ACDEFGHIKLMNPQRSTVWY".to_vec();
        let rep1_a3m = b"ACDEFGHIKL----------".to_vec();
        let rep2_a3m = b"----------MNPQRSTVWY".to_vec();
        let mut chunk = crate::reader::A3mChunkSlab::default();
        let mut mk_row = |a3m_ascii: &[u8], qcov: u8, domain_cov: u8, g: u16| {
            chunk
                .push_row_slices(Some(sid), b">m7", a3m_ascii)
                .expect("push_row_slices");
            let span = *chunk.rows.last().expect("pushed");
            super::ScoredProjectedRowSpan {
                cluster_idx: 0,
                span,
                qcov,
                qid: 90,
                domain_cov,
                domain_group: Some(g),
                non_gap_cols: 10,
                first_q_col: 0,
                last_q_col: 19,
            }
        };

        let mut rows = vec![
            mk_row(&full_a3m, 100, 80, 0),
            mk_row(&full_a3m, 100, 95, 1),
            mk_row(&rep1_a3m, 50, 100, 0),
            mk_row(&rep2_a3m, 50, 100, 1),
        ];
        let bufs = [chunk.buf];
        super::dedup_identical_seq_projections(&mut rows, &bufs);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].domain_cov, 95);
        assert_eq!(rows[1].seq(&bufs), rep1_a3m.as_slice());
        assert_eq!(rows[2].seq(&bufs), rep2_a3m.as_slice());
    }

    #[test]
    fn test_universal_overhang_clipper_strips_trailing_lowercase_before_trailing_gaps_and_rebases_span()
     {
        // Leading: "mmm--" (3 lowercase + 2 query gaps before first aligned 'A')
        // Core: "ACgDE" (4 query cols [2..=5] + 1 internal insertion 'g' => 5 non-gap residues)
        // Trailing: "kkk--" (3 lowercase BEFORE 2 trailing query '-' gaps!)
        // Total original non-gap residues = 3 + 5 + 3 = 11, starting at member residue 5 (5..=15).
        let mut buf = b"PREFIXmmm--ACgDEkkk--".to_vec();
        let seq_start = 6;
        let orig_span = pvault_core::types::EmittedRowSpan {
            member_start_1based: 5,
            emitted_non_gap_len: 11,
        };
        let rebased =
            super::clip_a3m_terminal_target_overhangs_in_place(&mut buf, seq_start, 8, orig_span);
        assert_eq!(&buf[seq_start..], b"--ACgDE--");
        assert_eq!(rebased.member_start_1based, 8);
        assert_eq!(rebased.emitted_non_gap_len, 5);
        let non_gap_emitted = buf[seq_start..]
            .iter()
            .filter(|&&b| b.is_ascii_alphabetic())
            .count();
        assert_eq!(non_gap_emitted, usize::from(rebased.emitted_non_gap_len));
    }

    #[test]
    fn test_projected_indel_profile_skip_guard_zero_dp_on_gapless_shorter_and_multidomain() {
        // 1) Gapless 70-aa shorter homolog aligned across 70 columns of a 100-aa query -> 0 DP!
        let mut shorter_a3m = vec![b'-'; 15];
        shorter_a3m.extend(core::iter::repeat_n(b'A', 70));
        shorter_a3m.extend(core::iter::repeat_n(b'-', 15));
        let prof_short = super::compute_projected_indel_profile(100, &shorter_a3m);
        assert_eq!(prof_short.non_gap_cols, 70);
        assert_eq!(prof_short.internal_del_cols, 0);
        assert_eq!(prof_short.internal_ins_residues, 0);
        assert!(
            !prof_short.needs_direct_pssm_realignment(70, 100),
            "Gapless shorter homolog (70 aa on 100 aa query) must skip DP"
        );
        assert!(
            prof_short.needs_direct_pssm_realignment(90, 100),
            "90-aa homolog aligned on only 70 cols must trigger direct PSSM DP"
        );

        // 2) Gapless 400-aa multi-domain homolog clipped to 100 columns of a 100-aa query -> 0 DP!
        let multidom_a3m = vec![b'M'; 100];
        let prof_multi = super::compute_projected_indel_profile(100, &multidom_a3m);
        assert_eq!(prof_multi.non_gap_cols, 100);
        assert!(
            !prof_multi.needs_direct_pssm_realignment(400, 100),
            "Clipped gapless 400-aa multi-domain homolog covering all 100 query cols must skip DP"
        );
    }

    #[test]
    fn test_resolve_disjoint_colabfold_query_ids_handles_colliding_and_mixed_headers() {
        let mk = |raw: &str| parse_colabfold_fasta(raw).expect("valid fasta");
        assert_eq!(
            super::resolve_disjoint_colabfold_query_ids(&mk(">205\nACDEFG\n>310\nMNPQRS\n")),
            vec![205, 310],
            "Mutually distinct explicit u32 headers must be preserved"
        );
        assert_eq!(
            super::resolve_disjoint_colabfold_query_ids(&mk(">102\nACDEFG\n>chainB\nMNPQRS\n")),
            vec![101, 102],
            "Mixed integer + named headers must normalize request-wide to [101, 102] without colliding on 102"
        );
        assert_eq!(
            super::resolve_disjoint_colabfold_query_ids(&mk(">101\nACDEFG\n>101\nMNPQRS\n")),
            vec![101, 102],
            "Duplicate integer headers must normalize to disjoint [101, 102]"
        );
        assert_eq!(
            super::resolve_disjoint_colabfold_query_ids(&mk(">1GGR_A\nACDEFG\n>1GGR_B\nMNPQRS\n")),
            vec![101, 102],
            "Named PDB chain headers must normalize to [101, 102]"
        );
    }
}
