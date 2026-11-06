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

use crate::reader::export::{VaultExportExt, subsample_exported_a3m_rows};
use crate::reader::search::{HomologSearchParams, SeedCentroidEntry, VaultSearchExt};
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
    ClusterId, Percentage, RawClusterMeta, Residue, SeqId, SequenceDelta, TaxId,
};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::num::{NonZeroU16, NonZeroU32};

pub use multimer::{TarArchiveEntry, build_colabfold_tar_gz};

/// Maximum total residues allowed across all chains in a single `ColabFold` request (`4,096`).
pub const MAX_COLABFOLD_QUERY_RESIDUES: usize = 4_096;

/// Maximum number of polypeptide chains in a multimer request (`8`).
pub const MAX_COLABFOLD_CHAINS: usize = 8;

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
    /// Deduplicated projected homolog rows across all matched clusters.
    pub member_rows: Vec<ExportedA3mRow>,
    /// Matched cluster provenance ordered by descending alignment score.
    pub matched_clusters: Vec<TransitiveClusterHit>,
    /// Total candidate sequences across matched clusters prior to row caps.
    pub total_candidate_seqs: u32,
}

impl SynthesizedMsaBundle {
    /// Serializes the synthesized MSA into standard `ColabFold` `.a3m` format (`#<L_Q>\t1\n>101\n...`).
    #[must_use]
    pub fn to_a3m_bytes(&self) -> Vec<u8> {
        let approx_row_len = self.query_ascii.len() + 32;
        let mut out = Vec::with_capacity((1 + self.member_rows.len()) * approx_row_len + 32);
        out.extend_from_slice(self.cardinality_header.as_bytes());
        out.push(b'\n');
        out.push(b'>');
        out.extend_from_slice(self.query_header.as_bytes());
        out.push(b'\n');
        out.extend_from_slice(&self.query_ascii);
        out.push(b'\n');

        for row in &self.member_rows {
            out.push(b'>');
            out.extend_from_slice(row.header.as_bytes());
            out.push(b'\n');
            out.extend_from_slice(&row.a3m_ascii);
            out.push(b'\n');
        }
        out
    }

    /// Formats a 13-column `MMseqs2` / `ColabFold` (`pdb70.m8`) template summary table from the matched cluster hits,
    /// emitting Karlin-Altschul `e_value`, `bit_score`, and the 13th `cigar` column (`INV-CF-M8-FORMAT-4`).
    #[must_use]
    pub fn to_pdb70_m8_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.matched_clusters.len() * 96);
        let q_len = self.query_ascii.len();
        for hit in &self.matched_clusters {
            let fident = f32::from(hit.pct_id_to_query) / 100.0;
            let aln_len = ((q_len * usize::from(hit.cov_query)) / 100).max(1);
            let q_start = hit.query_start.max(1);
            let q_end = hit.query_end.max(q_start);
            let t_start = hit.centroid_start.max(1);
            let t_end = hit.centroid_end.max(t_start);
            let fallback_cigar;
            let cigar_str = if hit.cigar.is_empty() {
                fallback_cigar = format!("{aln_len}M");
                fallback_cigar.as_str()
            } else {
                hit.cigar.as_str()
            };
            let line = format!(
                "{}\tcluster_{}_seq_{}\t{:.3}\t{}\t0\t0\t{}\t{}\t{}\t{}\t{:.2e}\t{:.1}\t{}\n",
                self.query_header,
                hit.cluster_id.get(),
                hit.centroid_seq_id.get(),
                fident,
                aln_len,
                q_start,
                q_end,
                t_start,
                t_end,
                hit.e_value,
                hit.bit_score.max(1.0),
                cigar_str,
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
    pub residues: Vec<Residue>,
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

/// Single species-paired ortholog row across all $M$ query chains.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairedOrthologRow {
    pub tax_id: TaxId,
    pub member_seq_ids: Box<[SeqId]>,
    pub mean_pct_id: Percentage,
    pub header: String,
    pub concatenated_a3m_ascii: Vec<u8>,
}

/// Cohesive output bundle from [`VaultReader::synthesize_paired_msa`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SynthesizedPairedMsa {
    /// `ColabFold` multimer cardinality header (`#<L_1>,<L_2>\t1,1`).
    pub cardinality_header: String,
    /// Per-chain padded query header rows (`(>101, AA...---)`, `(>102, ---...BB)`).
    pub chain_query_rows: Vec<(String, Vec<u8>)>,
    /// Species/operon-paired ortholog rows ordered by descending `mean_pct_id`.
    pub rows: Vec<PairedOrthologRow>,
}

impl SynthesizedPairedMsa {
    /// Serializes the paired multimer alignment into `ColabFold` `pair.a3m` format.
    #[must_use]
    pub fn to_a3m_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity((self.chain_query_rows.len() + self.rows.len()) * 128);
        out.extend_from_slice(self.cardinality_header.as_bytes());
        out.push(b'\n');
        for (hdr, seq) in &self.chain_query_rows {
            out.push(b'>');
            out.extend_from_slice(hdr.as_bytes());
            out.push(b'\n');
            out.extend_from_slice(seq);
            out.push(b'\n');
        }
        for row in &self.rows {
            out.push(b'>');
            out.extend_from_slice(row.header.as_bytes());
            out.push(b'\n');
            out.extend_from_slice(&row.concatenated_a3m_ascii);
            out.push(b'\n');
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
        let mut current_header: Option<String> = None;
        let mut current_seq = String::new();

        for line in normalized.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(hdr) = line.strip_prefix('>') {
                if let Some(prev_hdr) = current_header.take() {
                    push_parsed_chain(&mut chains, &prev_hdr, &current_seq, &mut total_residues)?;
                    current_seq.clear();
                }
                let clean_hdr = hdr.split_whitespace().next().unwrap_or("101").to_owned();
                current_header = Some(clean_hdr);
            } else {
                current_seq.push_str(line);
            }
        }
        if let Some(last_hdr) = current_header.take() {
            push_parsed_chain(&mut chains, &last_hdr, &current_seq, &mut total_residues)?;
        }
    } else {
        // Raw sequence or colon-delimited multimer (`SEQ_A:SEQ_B`)
        for (idx, part) in trimmed.split(':').enumerate() {
            let hdr = format!("{}", 101 + idx);
            push_parsed_chain(&mut chains, &hdr, part, &mut total_residues)?;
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

fn push_parsed_chain(
    chains: &mut Vec<ParsedFastaChain>,
    header: &str,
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
    chains.push(ParsedFastaChain {
        chain_id,
        header: clean_header,
        residues,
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
                member_rows: Vec::new(),
                matched_clusters,
                total_candidate_seqs: 0,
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
        );
        let mut query_comp_bias = Vec::new();
        compute_local_composition_bias(q_res, &mut query_comp_bias);
        let dctx = ClusterDecodeContext {
            q_res,
            query_ascii: &query_ascii,
            query_pssm: query_pssm.as_ref(),
            query_comp_bias: &query_comp_bias,
            header_format: query.header_format,
        };
        let (mut member_rows, total_candidate_seqs) = select_and_decode_stratified_members(
            self,
            &dctx,
            &matched_clusters,
            &query.filter,
            decode_budget,
            max_per_cluster,
        )?;
        member_rows = filter_and_stratify_projected_rows(&query_ascii, member_rows, max_total);
        member_rows = subsample_exported_a3m_rows(member_rows, query.subsampling);

        Ok(SynthesizedMsaBundle {
            cardinality_header,
            query_header,
            query_ascii,
            member_rows,
            matched_clusters,
            total_candidate_seqs,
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

fn build_cluster_expansion_pssm<S: VaultStorage>(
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

struct PreparedClusterCandidate {
    cluster_id: ClusterId,
    meta: RawClusterMeta,
    hit_cov_query: u8,
    hit_pct_id: u8,
    filtered_bitmap: Option<RoaringBitmap>,
    capacity: usize,
}

fn prepare_cluster_candidates<S: VaultStorage>(
    reader: &VaultReader<S>,
    matched_clusters: &[TransitiveClusterHit],
    filter: &ClusterFacetFilter<'_>,
    max_per_cluster: usize,
) -> anyhow::Result<(Vec<PreparedClusterCandidate>, u32)> {
    let view = reader.index_view();
    let is_unconstrained = filter.is_unconstrained();
    let mut prepared = Vec::with_capacity(matched_clusters.len());
    let mut total_candidate_seqs = 0u32;

    for hit in matched_clusters {
        let Some(meta) = view.cluster_meta(hit.cluster_id) else {
            continue;
        };
        total_candidate_seqs = total_candidate_seqs.saturating_add(meta.member_count);
        let (avail, filtered_bitmap) = if is_unconstrained {
            (meta.member_count as usize, None)
        } else {
            let bm = reader.filter_cluster_members(hit.cluster_id, filter)?;
            let len = usize::try_from(bm.len()).unwrap_or(usize::MAX);
            (len, Some(bm))
        };
        prepared.push(PreparedClusterCandidate {
            cluster_id: hit.cluster_id,
            meta,
            hit_cov_query: hit.cov_query,
            hit_pct_id: hit.pct_id_aligned,
            filtered_bitmap,
            capacity: avail.min(max_per_cluster),
        });
    }
    Ok((prepared, total_candidate_seqs))
}

fn select_and_decode_stratified_members<S: VaultStorage>(
    reader: &VaultReader<S>,
    dctx: &ClusterDecodeContext<'_>,
    matched_clusters: &[TransitiveClusterHit],
    filter: &ClusterFacetFilter<'_>,
    max_total: usize,
    max_per_cluster: usize,
) -> anyhow::Result<(Vec<ExportedA3mRow>, u32)> {
    let (prepared, total_candidate_seqs) =
        prepare_cluster_candidates(reader, matched_clusters, filter, max_per_cluster)?;
    let capacities: Vec<usize> = prepared.iter().map(|c| c.capacity).collect();
    let quotas = compute_stratified_cluster_quotas(&capacities, max_total);

    let mut emitted_seq_ids = RoaringBitmap::new();
    let mut cluster_iters = Vec::with_capacity(prepared.len());
    let mut total_decoded = 0usize;

    for (cand, quota) in prepared.iter().zip(quotas) {
        if quota == 0 || total_decoded >= max_total {
            continue;
        }
        let effective_quota = quota.min(max_total.saturating_sub(total_decoded));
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
                &emitted_seq_ids,
            )
        };
        if selected_raw_ids.is_empty() {
            continue;
        }
        for &raw_id in &selected_raw_ids {
            emitted_seq_ids.insert(raw_id);
        }
        let decoded_cluster_rows = decode_projected_cluster_members(
            reader,
            dctx,
            cand.cluster_id,
            &cand.meta,
            cand.hit_pct_id,
            &selected_raw_ids,
        )?;
        total_decoded += decoded_cluster_rows.len();
        cluster_iters.push(decoded_cluster_rows.into_iter());
    }

    let mut member_rows = Vec::with_capacity(total_decoded);
    loop {
        let mut progressed = false;
        for iter in &mut cluster_iters {
            if let Some(row) = iter.next() {
                member_rows.push(row);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }

    Ok((member_rows, total_candidate_seqs))
}

/// Allocates a global row budget (`max_total`) across $K$ clusters with upper bounds `capacities[k]`
/// using pre-decode stratified water-filling (`INV-CF-STRATIFIED-SELECT-2`):
/// 1. Every non-empty cluster (`capacities[k] >= 1`) receives `1` base row (its centroid) up to `max_total`.
/// 2. Any remaining budget is water-filled evenly across clusters with spare capacity (`quotas[k] < capacities[k]`),
///    giving priority to higher-ranked (earlier) clusters on remainder ties.
#[must_use]
pub fn compute_stratified_cluster_quotas(capacities: &[usize], max_total: usize) -> Vec<usize> {
    let mut quotas = vec![0usize; capacities.len()];
    if max_total == 0 || capacities.is_empty() {
        return quotas;
    }

    let mut remaining = max_total;
    for (q, &cap) in quotas.iter_mut().zip(capacities.iter()) {
        if remaining == 0 {
            break;
        }
        if cap > 0 {
            *q = 1;
            remaining -= 1;
        }
    }

    while remaining > 0 {
        let active_count = quotas
            .iter()
            .zip(capacities.iter())
            .filter(|(q, cap)| **q < **cap)
            .count();
        if active_count == 0 {
            break;
        }
        let step = (remaining / active_count).max(1);
        for (q, &cap) in quotas.iter_mut().zip(capacities.iter()) {
            if remaining == 0 {
                break;
            }
            if *q < cap {
                let add = step.min(cap - *q).min(remaining);
                *q += add;
                remaining -= add;
            }
        }
    }
    quotas
}

/// Selects up to `quota` evenly strided `SeqId`s from a contiguous cluster range
/// `[first_seq_id .. first_seq_id + member_count)`, always anchoring `idx_0 = first_seq_id` (the centroid)
/// and spanning the full identity gradient `(i * (m - 1)) / (q - 1)` (`INV-CF-STRATIFIED-SELECT-2`).
#[must_use]
pub fn select_strided_range_ids(
    first_seq_id: u32,
    member_count: u32,
    quota: usize,
    emitted_seq_ids: &RoaringBitmap,
) -> Vec<u32> {
    let m = member_count as usize;
    let q = quota.min(m);
    if q == 0 {
        return Vec::new();
    }
    let end_seq_id = first_seq_id.saturating_add(member_count);
    let mut out = Vec::with_capacity(q);
    if q == 1 {
        for cand in first_seq_id..end_seq_id {
            if !emitted_seq_ids.contains(cand) {
                out.push(cand);
                break;
            }
        }
        return out;
    }

    let m_minus_1 = (m - 1) as u64;
    let q_minus_1 = (q - 1) as u64;
    for i in 0..q {
        let rel_offset = ((i as u64) * m_minus_1) / q_minus_1;
        let rel_u32 = u32::try_from(rel_offset).unwrap_or(member_count.saturating_sub(1));
        let mut cand = first_seq_id.saturating_add(rel_u32);
        if let Some(&prev) = out.last()
            && cand <= prev
        {
            cand = prev.saturating_add(1);
        }
        while cand < end_seq_id && emitted_seq_ids.contains(cand) {
            cand = cand.saturating_add(1);
        }
        if cand >= end_seq_id {
            break;
        }
        out.push(cand);
    }
    out
}

/// Selects up to `quota` evenly strided `SeqId`s from a pre-filtered sorted slice of candidate IDs.
#[must_use]
pub fn select_strided_slice_ids(candidates: &[u32], quota: usize) -> Vec<u32> {
    let m = candidates.len();
    let q = quota.min(m);
    if q == 0 {
        return Vec::new();
    }
    if q == m {
        return candidates.to_vec();
    }
    if q == 1 {
        return vec![candidates[0]];
    }
    let mut out = Vec::with_capacity(q);
    let m_minus_1 = (m - 1) as u64;
    let q_minus_1 = (q - 1) as u64;
    let mut last_idx: Option<usize> = None;
    for i in 0..q {
        let raw_idx = usize::try_from(((i as u64) * m_minus_1) / q_minus_1).unwrap_or(m - 1);
        let idx = last_idx.map_or(raw_idx, |prev| raw_idx.max(prev + 1));
        if idx >= m {
            break;
        }
        out.push(candidates[idx]);
        last_idx = Some(idx);
    }
    out
}

const LOW_COV_BUCKET_IDX: usize = 10;
const NUM_RANGE_BUCKETS: usize = 11;

#[inline]
fn classify_member_decile_bucket(
    seq_dir: &pvault_storage::format::SeqDirView<'_>,
    cluster_id: ClusterId,
    first_seq_id: u32,
    raw_id: u32,
    hit_cov_query: u8,
) -> usize {
    let Some(sid) = SeqId::new(raw_id) else {
        return 9;
    };
    let Some((_, pct_id_to_centroid, cov_to_centroid)) =
        seq_dir.member_delta_attrs(sid, cluster_id, first_seq_id)
    else {
        return 9;
    };
    let cov_ok = if hit_cov_query >= 70 {
        ((u16::from(hit_cov_query) * u16::from(cov_to_centroid)) / 100) >= 45
    } else {
        cov_to_centroid >= 35
    };
    if cov_ok {
        (usize::from(pct_id_to_centroid) / 10).min(9)
    } else {
        LOW_COV_BUCKET_IDX
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "member_count <= u32::MAX so bucket counts and quotas fit in u32"
)]
fn compute_coverage_aware_bucket_quotas(
    counts: &[u32; NUM_RANGE_BUCKETS],
    rem_quota: usize,
) -> [u32; NUM_RANGE_BUCKETS] {
    let high_cov_total: usize = counts[..LOW_COV_BUCKET_IDX]
        .iter()
        .map(|&c| c as usize)
        .sum();
    let mut bucket_quotas = [0u32; NUM_RANGE_BUCKETS];
    if high_cov_total >= rem_quota {
        let decile_caps: [usize; LOW_COV_BUCKET_IDX] = core::array::from_fn(|b| counts[b] as usize);
        let decile_quotas = compute_stratified_cluster_quotas(&decile_caps, rem_quota);
        for (b, dq) in decile_quotas.into_iter().enumerate() {
            bucket_quotas[b] = dq as u32;
        }
    } else {
        bucket_quotas[..LOW_COV_BUCKET_IDX].copy_from_slice(&counts[..LOW_COV_BUCKET_IDX]);
        let low_rem = rem_quota
            .saturating_sub(high_cov_total)
            .min(counts[LOW_COV_BUCKET_IDX] as usize);
        bucket_quotas[LOW_COV_BUCKET_IDX] = low_rem as u32;
    }
    bucket_quotas
}

/// Zero-intermediate-allocation two-pass coverage-aware 10-decile water-filling member selector
/// (`INV-COLLAPSE-ALLOC-ZERO-1` & `INV-EXPORT-DECILE-WATERFILL-1`).
///
/// Pass 1 tallies per-decile counts (`[u32; 11]`) on the stack by reading `SeqDirView::member_delta`
/// directly; Pass 2 streams selected `SeqId`s in ascending order into a single pre-sized `Vec<u32>`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "strided ordinal index < counts[b] <= u32::MAX fits in u32"
)]
pub fn select_coverage_aware_range_ids<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    meta: &RawClusterMeta,
    hit_cov_query: u8,
    quota: usize,
    emitted_seq_ids: &RoaringBitmap,
) -> Vec<u32> {
    let m = meta.member_count as usize;
    let q = quota.min(m);
    if q == 0 {
        return Vec::new();
    }
    if m <= q {
        return select_strided_range_ids(meta.first_seq_id, meta.member_count, q, emitted_seq_ids);
    }
    let view = reader.index_view();
    let seq_dir = view.seq_dir();
    let end_seq_id = meta.first_seq_id.saturating_add(meta.member_count);
    let mut counts = [0u32; NUM_RANGE_BUCKETS];
    let mut has_centroid = false;

    for raw_id in meta.first_seq_id..end_seq_id {
        if emitted_seq_ids.contains(raw_id) {
            continue;
        }
        if raw_id == meta.first_seq_id {
            has_centroid = true;
            continue;
        }
        let b = classify_member_decile_bucket(
            &seq_dir,
            cluster_id,
            meta.first_seq_id,
            raw_id,
            hit_cov_query,
        );
        counts[b] = counts[b].saturating_add(1);
    }

    let mut selected = Vec::with_capacity(q);
    if has_centroid {
        selected.push(meta.first_seq_id);
    }
    let rem_quota = q.saturating_sub(selected.len());
    if rem_quota == 0 {
        return selected;
    }

    let bucket_quotas = compute_coverage_aware_bucket_quotas(&counts, rem_quota);
    let mut seen_ord = [0u32; NUM_RANGE_BUCKETS];
    let mut emitted_in_bucket = [0u32; NUM_RANGE_BUCKETS];
    let mut next_target_ord: [u32; NUM_RANGE_BUCKETS] =
        core::array::from_fn(|b| if bucket_quotas[b] > 0 { 0 } else { u32::MAX });

    for raw_id in meta.first_seq_id.saturating_add(1)..end_seq_id {
        if emitted_seq_ids.contains(raw_id) {
            continue;
        }
        let b = classify_member_decile_bucket(
            &seq_dir,
            cluster_id,
            meta.first_seq_id,
            raw_id,
            hit_cov_query,
        );
        let ord = seen_ord[b];
        seen_ord[b] = ord.saturating_add(1);
        if ord != next_target_ord[b] {
            continue;
        }
        selected.push(raw_id);
        let k = emitted_in_bucket[b].saturating_add(1);
        emitted_in_bucket[b] = k;
        let dq = bucket_quotas[b];
        let b_len = counts[b];
        if k >= dq {
            next_target_ord[b] = u32::MAX;
        } else if dq >= b_len {
            next_target_ord[b] = ord.saturating_add(1);
        } else {
            let raw_next = ((u64::from(k) * u64::from(b_len - 1)) / u64::from(dq - 1)) as u32;
            let next_ord = raw_next.max(ord.saturating_add(1));
            next_target_ord[b] = if next_ord < b_len { next_ord } else { u32::MAX };
        }
    }

    selected
}

/// Evaluates exact `(query_coverage_pct, query_identity_pct)` for a projected `.a3m` row against `query_ascii`.
#[inline]
#[must_use]
pub fn compute_projected_a3m_cov_and_qid(query_ascii: &[u8], a3m_ascii: &[u8]) -> (u8, u8) {
    let q_len = query_ascii.len();
    if q_len == 0 {
        return (0, 0);
    }
    let mut q_idx = 0usize;
    let mut non_gap = 0usize;
    let mut identical = 0usize;
    for &b in a3m_ascii {
        if b.is_ascii_lowercase() {
            continue;
        }
        if q_idx >= q_len {
            break;
        }
        if b != b'-' && b != b'.' && b != b'X' {
            non_gap += 1;
            if b.to_ascii_uppercase() == query_ascii[q_idx] {
                identical += 1;
            }
        }
        q_idx += 1;
    }
    let qcov = u8::try_from(((non_gap * 100) / q_len).min(100)).unwrap_or(100);
    let qid = non_gap.checked_div(1).filter(|&n| n > 0).map_or(0, |n| {
        u8::try_from(((identical * 100) / n).min(100)).unwrap_or(100)
    });
    (qcov, qid)
}

/// Filters projected `.a3m` rows by member-level query coverage (`>= 50%` with graceful fallback
/// on fragment-only families) and stratifies them across the 10 sequence-identity buckets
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
    let stats: Vec<(u8, u8)> = rows
        .iter()
        .map(|r| compute_projected_a3m_cov_and_qid(query_ascii, &r.a3m_ascii))
        .collect();

    let count_ge_50 = stats.iter().filter(|&&(cov, _)| cov >= 50).count();
    let count_ge_35 = stats.iter().filter(|&&(cov, _)| cov >= 35).count();
    let min_cov_floor: u8 = if count_ge_50 >= 64 || count_ge_50 * 2 >= rows.len() {
        50
    } else if count_ge_35 >= 32 || count_ge_35 * 2 >= rows.len() {
        35
    } else {
        20
    };

    let mut buckets: [Vec<usize>; 10] = core::array::from_fn(|_| Vec::new());
    let mut fallback_indices: Vec<usize> = Vec::new();

    for (idx, &(cov, qid)) in stats.iter().enumerate() {
        if cov >= min_cov_floor {
            let b = (usize::from(qid) / 10).min(9);
            buckets[b].push(idx);
        } else if cov >= 20 {
            fallback_indices.push(idx);
        }
    }

    let bucket_caps: [usize; 10] = core::array::from_fn(|b| buckets[b].len());
    let total_passing: usize = bucket_caps.iter().sum();

    let mut selected_indices: Vec<usize> = Vec::with_capacity(max_total.min(rows.len()));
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
        let bucket_quotas = compute_stratified_cluster_quotas(&bucket_caps, max_total);
        for (bucket, quota) in buckets.iter().zip(bucket_quotas) {
            if quota == 0 {
                continue;
            }
            let strided_pos =
                crate::reader::search::select_strided_indices_pub(bucket.len(), quota);
            for pos in strided_pos {
                selected_indices.push(bucket[pos]);
            }
        }
    }

    selected_indices.sort_unstable();
    let ordered_indices =
        front_load_diverse_projected_indices(query_ascii.len(), &rows, selected_indices);
    let mut opt_rows: Vec<Option<ExportedA3mRow>> = rows.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(ordered_indices.len());
    for idx in ordered_indices {
        if let Some(row) = opt_rows.get_mut(idx).and_then(Option::take) {
            out.push(row);
        }
    }
    out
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
fn front_load_diverse_projected_indices(
    query_len: usize,
    rows: &[ExportedA3mRow],
    selected_indices: Vec<usize>,
) -> Vec<usize> {
    if selected_indices.len() <= 1 || query_len == 0 {
        return selected_indices;
    }

    let n_sel = selected_indices.len();
    let mut ref_slab: Vec<u8> = Vec::with_capacity(n_sel.saturating_mul(query_len));
    let mut non_gap_counts: Vec<u16> = Vec::with_capacity(n_sel);
    for &row_idx in &selected_indices {
        let mut written = 0usize;
        let mut non_gap = 0u16;
        if let Some(row) = rows.get(row_idx) {
            for &b in &row.a3m_ascii {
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
            let (shared_non_gap, matches) = count_shared_non_gap_and_matches(cand_cols, rep_cols);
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

#[inline]
fn count_shared_non_gap_and_matches(a: &[u8], b: &[u8]) -> (usize, usize) {
    let mut shared_non_gap = 0usize;
    let mut matches = 0usize;
    for (&ca, &cb) in a.iter().zip(b.iter()) {
        let both_non_gap = ca != b'-' && cb != b'-';
        shared_non_gap += usize::from(both_non_gap);
        matches += usize::from(both_non_gap && ca == cb);
    }
    (shared_non_gap, matches)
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

fn rescue_member_with_direct_pssm<S: VaultStorage>(
    reader: &VaultReader<S>,
    tctx: &TransitiveQueryContext<'_>,
    dctx: &ClusterDecodeContext<'_>,
    seq_id: SeqId,
    trans_qcov: u8,
    a3m_ascii: &mut Vec<u8>,
) {
    let Some(pssm) = dctx.query_pssm else {
        return;
    };
    with_tls_aligner_scratch(|scratch| {
        if reader
            .decode_cluster_member_residues_into(tctx, seq_id, &mut scratch.target_aa)
            .is_err()
            || scratch.target_aa.is_empty()
        {
            return;
        }
        let Some(aln) = align_pssm_to_scratch_target_with_score_floor(
            tctx.query,
            pssm,
            PssmAlignmentOptions {
                min_pct_id: 0,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: None,
            },
            i32::MIN,
            Some(dctx.query_comp_bias),
            scratch,
        ) else {
            return;
        };
        let Ok(direct_a3m) = transcode_to_a3m(tctx.query, &aln.query_to_centroid) else {
            return;
        };
        let (direct_qcov, _) = compute_projected_a3m_cov_and_qid(dctx.query_ascii, &direct_a3m);
        if direct_qcov > trans_qcov {
            *a3m_ascii = direct_a3m;
        }
    });
}

fn decode_projected_cluster_members<S: VaultStorage>(
    reader: &VaultReader<S>,
    dctx: &ClusterDecodeContext<'_>,
    cluster_id: ClusterId,
    meta: &RawClusterMeta,
    hit_pct_id: u8,
    selected_raw_ids: &[u32],
) -> anyhow::Result<Vec<ExportedA3mRow>> {
    let profile = reader.unpack_centroid_profile(cluster_id)?;
    let q_to_c = align_centroid_for_projection(dctx, &profile);

    let block_bytes = if selected_raw_ids.len() == 1 && selected_raw_ids[0] == meta.first_seq_id {
        Bytes::new()
    } else {
        let extent = meta
            .delta_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
        reader.storage().fetch_extent(extent)?
    };
    let tctx = TransitiveQueryContext {
        meta,
        profile: &profile,
        query: dctx.q_res,
        q_to_c: &q_to_c,
        block_bytes: &block_bytes,
    };

    let min_grain = pvault_storage::config::PvaultResourceConfig::global()
        .query
        .rayon_grain_for_centroid_len(profile.residues.len());

    selected_raw_ids
        .par_iter()
        .with_min_len(min_grain)
        .map(|&raw_id| {
            let seq_id =
                SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
            let mut a3m_ascii = Vec::with_capacity(dctx.q_res.len() + 16);
            reader.project_member_to_query_a3m_into(&tctx, seq_id, None, &mut a3m_ascii)?;
            if raw_id != meta.first_seq_id && dctx.query_pssm.is_some() {
                let (trans_qcov, _) =
                    compute_projected_a3m_cov_and_qid(dctx.query_ascii, &a3m_ascii);
                if trans_qcov < 55 || (hit_pct_id < 35 && trans_qcov < 75) {
                    rescue_member_with_direct_pssm(
                        reader,
                        &tctx,
                        dctx,
                        seq_id,
                        trans_qcov,
                        &mut a3m_ascii,
                    );
                }
            }
            let header = reader.format_member_a3m_header(seq_id, dctx.header_format);
            Ok(ExportedA3mRow {
                seq_id: Some(seq_id),
                header,
                a3m_ascii,
            })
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
        assert_eq!(multimer[0].residues.len(), 10);
        assert_eq!(multimer[1].header, "chainB");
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
}
