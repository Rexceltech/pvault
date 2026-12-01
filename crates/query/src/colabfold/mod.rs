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

mod fasta;
mod multimer;
mod projection;

#[cfg(test)]
mod tests;

use crate::reader::export::ExportedA3mSlab;
pub use crate::reader::export::{
    compute_projected_a3m_cov_and_qid, compute_stratified_cluster_quotas,
    select_coverage_aware_range_ids, select_strided_range_ids, select_strided_slice_ids,
};
use crate::reader::search::{HomologSearchParams, SeedCentroidEntry, VaultSearchExt};
use crate::reader::{
    ClusterFacetFilter, MsaHeaderFormat, MsaSubsamplingMode, TransitiveClusterHit, VaultReader,
};
use pvault_core::search::{
    CompositionBiasMode, HomologSearchPassMode, QueryPssmProfile, ScoringMode,
};
use pvault_core::types::{Percentage, Residue, SeqId, TaxId};
use pvault_storage::backend::VaultStorage;
use serde::{Deserialize, Serialize};
use std::num::{NonZeroU16, NonZeroU32};

pub(crate) use fasta::resolve_disjoint_header_tokens;
pub use fasta::{
    extract_canonical_query_accession, lookup_header_accession_seq_id, parse_colabfold_fasta,
    resolve_disjoint_colabfold_query_ids, sanitize_glued_sv_suffix,
};
pub(crate) use multimer::synthesize_paired_msa_with_precomputed;
pub use multimer::{
    ChainTaxonCladeProfile, CladeCountEntry, CladeProjectionCache, CrossChainDiscordanceMatrix,
    MAX_DISCORDANT_OUTLIER_CLADE_SPECIES, MAX_ISOLATED_OUTLIER_CLADE_SPECIES,
    MIN_CLADE_PROFILE_SPECIES, MajorCladeAnchor, MultimerChainTaxInput, MultimerPairingSummary,
    MultimerPairingWithTaxa, OUTLIER_CLADE_FRACTION_INV, TAX_ID_OTHER_SEQUENCES_ROOT,
    TAX_ID_SYNTHETIC_CONSTRUCT, TAX_ID_UNIDENTIFIED, TarArchiveEntry, TaxonCladeSupport,
    build_colabfold_tar_gz, collect_paired_species_summary_and_taxa_from_hits,
    count_paired_species_and_operons_from_hits, extract_accession_numeric_id,
    is_scalar_synthetic_or_unidentified_tax_id, is_sub_order_lca_tax_id,
    is_synthetic_or_vector_tax_id, resolve_operon_numeric_id,
};
pub use projection::filter_and_stratify_projected_rows;
pub(crate) use projection::{
    DirectPssmRealignSpec, align_centroid_for_projection_slices, build_cluster_expansion_pssm,
    clip_a3m_terminal_target_overhangs_in_place, compute_projected_indel_profile,
    front_load_diverse_projected_indices, realign_projected_member_if_beneficial,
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
        let host_containment_cfg = match query.pass_mode {
            HomologSearchPassMode::SinglePassFast => {
                crate::reader::ExcisedHostContainmentConfig::DISCOVERY_AND_AUDIT_DEFAULT
            }
            HomologSearchPassMode::TwoPassAdaptive
            | HomologSearchPassMode::TwoPassForced
            | HomologSearchPassMode::ThreePassIterative => {
                crate::reader::ExcisedHostContainmentConfig::COLABFOLD_DEFAULT
            }
        };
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
                centroid_len_policy:
                    crate::reader::CentroidLengthPolicy::AdaptiveExcisedHostContainment(
                        host_containment_cfg,
                    ),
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
            &query.filter,
        )
        .map(std::sync::Arc::new);
        let dctx = projection::ClusterDecodeContext {
            q_res,
            query_ascii: &query_ascii,
            query_pssm: query_pssm.as_deref(),
            header_format: query.header_format,
        };
        let (scored_spans, cluster_bufs, total_candidate_seqs) =
            projection::select_and_decode_stratified_members(
                self,
                &dctx,
                &matched_clusters,
                &query.filter,
                decode_budget,
                max_per_cluster,
            )?;
        let mut member_slab = projection::filter_and_stratify_scored_projected_slab(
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
