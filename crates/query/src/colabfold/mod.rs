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

use crate::backend::VaultStorage;
use crate::reader::export::{VaultExportExt, subsample_exported_a3m_rows};
use crate::reader::search::{HomologSearchParams, VaultSearchExt};
use crate::reader::{
    ClusterFacetFilter, ExportedA3mRow, MsaHeaderFormat, MsaSubsamplingMode, TransitiveClusterHit,
    VaultReader,
};
use bytes::Bytes;
use pvault_core::search::{
    CompositionBiasMode, HomologSearchPassMode, ScoringMode, align_query_to_centroid,
};
use pvault_core::types::{ClusterId, Percentage, RawClusterMeta, Residue, SeqId, TaxId};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::num::{NonZeroU16, NonZeroU32};

pub use multimer::{TarArchiveEntry, build_colabfold_tar_gz};

/// Maximum total residues allowed across all chains in a single `ColabFold` request (`4,096`).
pub const MAX_COLABFOLD_QUERY_RESIDUES: usize = 4_096;

/// Maximum number of polypeptide chains in a multimer request (`8`).
pub const MAX_COLABFOLD_CHAINS: usize = 8;

/// Hard ceiling on decoded MSA rows returned by a single `ColabFold` synthesis call (`4,096`).
pub const MAX_COLABFOLD_MSA_ROWS: u32 = 4_096;

/// Default top-$K$ homologous clusters merged per chain (`8`).
pub const DEFAULT_MAX_CLUSTERS: NonZeroU16 = match NonZeroU16::new(8) {
    Some(v) => v,
    None => unreachable!(),
};

/// Default per-cluster row cap (`512`).
pub const DEFAULT_MAX_SEQS_PER_CLUSTER: NonZeroU32 = match NonZeroU32::new(512) {
    Some(v) => v,
    None => unreachable!(),
};

/// Default total row cap across merged clusters (`1,024`).
pub const DEFAULT_MAX_TOTAL_SEQS: NonZeroU32 = match NonZeroU32::new(1_024) {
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
        if lower.contains("unpaired") && lower.contains("paired") {
            Self::UnpairedAndPaired
        } else if lower.contains("paired") && !lower.contains("unpaired") {
            Self::PairedOnly
        } else if lower.contains("unpaired") {
            Self::UnpairedOnly
        } else if num_chains >= 2 && (lower.contains("all") || lower.contains("env")) {
            Self::UnpairedAndPaired
        } else {
            Self::UnpairedOnly
        }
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
            pass_mode: HomologSearchPassMode::TwoPassAdaptive,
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

    /// Formats a 12-column BLAST-tab (`pdb70.m8`) template summary table from the matched cluster hits,
    /// emitting Karlin-Altschul `e_value` and `bit_score`.
    #[must_use]
    pub fn to_pdb70_m8_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.matched_clusters.len() * 88);
        let q_len = self.query_ascii.len();
        for hit in &self.matched_clusters {
            let fident = f32::from(hit.pct_id_to_query) / 100.0;
            let aln_len = ((q_len * usize::from(hit.cov_query)) / 100).max(1);
            let q_start = hit.query_start.max(1);
            let q_end = hit.query_end.max(q_start);
            let t_start = hit.centroid_start.max(1);
            let t_end = hit.centroid_end.max(t_start);
            let line = format!(
                "{}\tcluster_{}_seq_{}\t{:.3}\t{}\t0\t0\t{}\t{}\t{}\t{}\t{:.2e}\t{:.1}\n",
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
                hit.bit_score.max(1.0)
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
    /// Synthesizes a multi-cluster transitive MSA projected onto `query.query_residues` (`[0..|Q|)`),
    /// deduplicating `SeqId`s via a `RoaringBitmap` and applying `ClusterFacetFilter` and row caps
    /// *before* fetching Section 5 extents or decoding rANS streams.
    #[expect(
        clippy::too_many_lines,
        reason = "Sequential multi-cluster MSA synthesis pipeline with adaptive two-pass PSSM expansion"
    )]
    fn synthesize_query_msa(
        &self,
        query: &MultiClusterMsaQuery<'_>,
    ) -> anyhow::Result<SynthesizedMsaBundle> {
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

        let query_ascii: Vec<u8> = q_res.iter().map(|r| r.to_ascii_upper()).collect();
        let cardinality_header = format!("#{}\t1", q_res.len());
        let query_header = if query.query_header.is_empty() {
            "101".to_owned()
        } else {
            query.query_header.to_owned()
        };

        let max_clusters_usize = usize::from(query.max_clusters.get());
        let mut matched_clusters = self.search_homologous_clusters_with_params(
            q_res,
            &HomologSearchParams {
                min_pct_id: query.min_centroid_pct_id.get(),
                min_cov: 0,
                max_e_value: None,
                comp_bias: CompositionBiasMode::Disabled,
                scoring_mode: ScoringMode::StandardBlosum62,
                pass_mode: match query.pass_mode {
                    HomologSearchPassMode::TwoPassForced => HomologSearchPassMode::TwoPassForced,
                    _ => HomologSearchPassMode::SinglePassFast,
                },
                candidate_seqs: None,
            },
        );
        if query.pass_mode == HomologSearchPassMode::TwoPassAdaptive && !matched_clusters.is_empty()
        {
            let pass1_candidate_seqs: u32 = matched_clusters
                .iter()
                .take(max_clusters_usize)
                .fold(0u32, |acc, h| acc.saturating_add(h.member_count));
            if matched_clusters.len() < max_clusters_usize
                || pass1_candidate_seqs < query.max_total_seqs.get()
            {
                matched_clusters = self.search_homologous_clusters_with_params(
                    q_res,
                    &HomologSearchParams {
                        min_pct_id: query.min_centroid_pct_id.get(),
                        min_cov: 0,
                        max_e_value: None,
                        comp_bias: CompositionBiasMode::Disabled,
                        scoring_mode: ScoringMode::StandardBlosum62,
                        pass_mode: HomologSearchPassMode::TwoPassForced,
                        candidate_seqs: None,
                    },
                );
            }
        }
        matched_clusters.truncate(max_clusters_usize);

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
        let mut emitted_seq_ids = RoaringBitmap::new();
        let mut member_rows = Vec::with_capacity(max_total.min(256));
        let mut total_candidate_seqs = 0u32;

        let view = self.index_view();
        let is_unconstrained = query.filter.tax_ids.is_empty()
            && query.filter.exclude_tax_ids.is_empty()
            && query.filter.length_buckets.is_empty()
            && query.filter.pct_id.is_unconstrained()
            && query.filter.coverage.is_unconstrained()
            && query.filter.seq_len_range.is_none();

        for hit in &matched_clusters {
            if member_rows.len() >= max_total {
                break;
            }
            let Some(meta) = view.cluster_meta(hit.cluster_id) else {
                continue;
            };
            total_candidate_seqs = total_candidate_seqs.saturating_add(meta.member_count);

            let remaining_budget = max_total.saturating_sub(member_rows.len());
            let cluster_budget = remaining_budget.min(max_per_cluster);

            let selected_raw_ids: Vec<u32> = if is_unconstrained {
                (meta.first_seq_id..meta.first_seq_id + meta.member_count)
                    .filter(|&raw_id| !emitted_seq_ids.contains(raw_id))
                    .take(cluster_budget)
                    .collect()
            } else {
                let bm = self.filter_cluster_members(hit.cluster_id, &query.filter)?;
                bm.iter()
                    .filter(|&raw_id| !emitted_seq_ids.contains(raw_id))
                    .take(cluster_budget)
                    .collect()
            };

            if selected_raw_ids.is_empty() {
                continue;
            }
            for &raw_id in &selected_raw_ids {
                emitted_seq_ids.insert(raw_id);
            }

            let decoded_cluster_rows = decode_projected_cluster_members(
                self,
                hit.cluster_id,
                meta,
                q_res,
                &selected_raw_ids,
                query.header_format,
            )?;
            member_rows.extend(decoded_cluster_rows);
        }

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

    fn synthesize_paired_msa(
        &self,
        query: &PairedMsaQuery<'_>,
    ) -> anyhow::Result<SynthesizedPairedMsa> {
        multimer::synthesize_paired_msa_impl(self, query)
    }
}

fn decode_projected_cluster_members<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    meta: &RawClusterMeta,
    q_res: &[Residue],
    selected_raw_ids: &[u32],
    header_format: MsaHeaderFormat,
) -> anyhow::Result<Vec<ExportedA3mRow>> {
    let profile = reader.unpack_centroid_profile(cluster_id)?;
    let aln = align_query_to_centroid(q_res, &profile.residues);
    let q_to_c = &aln.query_to_centroid;

    let block_bytes = if selected_raw_ids.len() == 1 && selected_raw_ids[0] == meta.first_seq_id {
        Bytes::new()
    } else {
        let extent = meta
            .delta_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
        reader.storage().fetch_extent(extent)?
    };

    let min_grain = crate::config::PvaultResourceConfig::global()
        .query
        .rayon_grain_for_centroid_len(profile.residues.len());

    selected_raw_ids
        .par_iter()
        .with_min_len(min_grain)
        .map(|&raw_id| {
            let seq_id =
                SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
            let a3m_ascii = reader.project_member_to_query_a3m(
                meta,
                seq_id,
                &profile,
                q_res,
                q_to_c,
                &block_bytes,
            )?;
            let header = reader.format_member_a3m_header(seq_id, header_format);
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
    use super::{ParalogPairingStrategy, parse_colabfold_fasta};
    use std::num::NonZeroU32;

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
}
