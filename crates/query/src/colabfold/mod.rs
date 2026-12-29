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
#[cfg(test)]
use crate::reader::export::select_strided_range_ids;
pub(crate) use crate::reader::export::{
    compute_stratified_cluster_quotas, select_coverage_aware_range_ids, select_strided_slice_ids,
};
use crate::reader::search::{
    HomologSearchParams, SeedCentroidEntry, VaultSearchExt, select_column_balanced_clusters,
};
use crate::reader::{
    ClusterFacetFilter, MsaHeaderFormat, MsaSubsamplingMode, TransitiveClusterHit, VaultReader,
};
use pvault_core::search::{HomologSearchPassMode, QueryPssmProfile};
use pvault_core::types::{Percentage, Residue, SeqId, TaxId};
use pvault_storage::backend::VaultStorage;
use serde::{Deserialize, Serialize};
use std::num::{NonZeroU16, NonZeroU32};

use fasta::resolve_disjoint_colabfold_query_ids;
pub(crate) use fasta::resolve_disjoint_header_tokens;
pub use fasta::{
    extract_canonical_query_accession, lookup_header_accession_seq_id, parse_colabfold_fasta,
    sanitize_glued_sv_suffix,
};
pub use multimer::{
    CladeProjectionCache, DEFAULT_OPERON_MAX_RANK_DELTA, MAX_DISCORDANT_OUTLIER_CLADE_SPECIES,
    MajorCladeAnchor, MultimerChainTaxInput, MultimerPairingSummary, MultimerPairingWithTaxa,
    TarArchiveEntry, build_colabfold_tar_gz, collect_paired_species_summary_and_taxa_from_hits,
    count_paired_species_and_operons_from_hits, extract_accession_numeric_id,
    is_synthetic_or_vector_tax_id, resolve_operon_numeric_id,
};
pub(crate) use multimer::{
    PairedDedupOutcome, UngappedChainArena, synthesize_paired_msa_with_precomputed,
};
#[cfg(test)]
use projection::filter_and_stratify_projected_rows;
pub(crate) use projection::{
    DirectPssmRealignSpec, MemberProjectionSpec, MemberQscFilterPolicy, RealignPostGuard,
    align_centroid_for_projection_slices, build_cluster_expansion_pssm,
    count_observed_a3m_match_cols, front_load_diverse_projected_indices,
    passes_paired_overlap_guard, project_clip_and_maybe_realign_member_into,
    realign_projected_member_if_beneficial,
};

/// Maximum total residues allowed across all chains in a single `ColabFold` request (`16,384`).
pub const MAX_COLABFOLD_QUERY_RESIDUES: usize = 16_384;

/// Maximum number of polypeptide chains in a multimer `.a3m` synthesis request (`32`).
pub const MAX_COLABFOLD_CHAINS: usize = 32;

/// Maximum number of polypeptide chains supported in fast pre-flight taxonomic/operon species pairing (`32`).
pub const MAX_PAIRING_CHAINS: usize = MAX_COLABFOLD_CHAINS;

/// Canonical `UniRef` representative accession wrapper prefixes probed during FASTA header lookup
/// and operon/species pairing normalization.
pub(crate) const UNIREF_WRAPPER_PREFIXES: [&str; 3] = ["UniRef100_", "UniRef90_", "UniRef50_"];

/// Hard ceiling on decoded MSA rows returned by a single filtered `ColabFold` synthesis call (`32,768`).
pub const MAX_COLABFOLD_MSA_ROWS: u32 = 32_768;

/// Bounded safety ceiling on decoded MSA rows returned under `ColabFoldFilterMode::NoFilter` (`65,536`).
pub const MAX_COLABFOLD_NOFILTER_MSA_ROWS: u32 = 65_536;

/// Default top-$K$ homologous clusters merged per chain (`4,096`, aligned with `SHORTLIST_CAP_TWO_PASS`
/// so native and disjoint multi-domain host clusters are retained without premature truncation).
pub const DEFAULT_MAX_CLUSTERS: NonZeroU16 = match NonZeroU16::new(4_096) {
    Some(v) => v,
    None => unreachable!(),
};

/// Default per-cluster row cap (`4,096`, scaled proportionally with `DEFAULT_MAX_TOTAL_SEQS = 32,768`
/// under strict water-filling so giant `UniRef30` superfamily clusters unlock full diversity without
/// starving smaller clusters).
pub const DEFAULT_MAX_SEQS_PER_CLUSTER: NonZeroU32 = match NonZeroU32::new(4_096) {
    Some(v) => v,
    None => unreachable!(),
};

/// Default total row cap across merged clusters (`32,768`, matching full-depth `api.colabfold.com` multi-domain & operon MSAs).
pub const DEFAULT_MAX_TOTAL_SEQS: NonZeroU32 = match NonZeroU32::new(32_768) {
    Some(v) => v,
    None => unreachable!(),
};

/// Closed sum type governing `api.colabfold.com` execution mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
    /// Parses a `colabfold_batch` / `MMseqs2` wire `mode` parameter into a strongly-typed
    /// [`ColabFoldSearchMode`] via the canonical [`ColabFoldWireMode`] SSOT (`INV-CF-WIRE-MODE-SSOT-1`).
    #[must_use]
    pub fn from_wire_mode(raw: &str, num_chains: usize) -> Self {
        ColabFoldWireMode::resolve_lossy(raw, num_chains).search_mode
    }
}

/// Closed sum type governing multimer species-pairing chain coverage (`pairgreedy` vs `paircomplete`,
/// `size_of::<Option<MultimerPairCoverage>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MultimerPairCoverage {
    /// Emits species rows covering `>= 2` chains (inserting gap characters for missing subunits),
    /// prioritizing higher chain coverage before intra-tier score/operon ranking (`pairgreedy`).
    #[default]
    Greedy = 1,
    /// Emits only species rows where every query chain has an ortholog (`paircomplete`).
    Complete = 2,
}

const _: () = assert!(core::mem::size_of::<Option<MultimerPairCoverage>>() == 1);

/// Closed sum type governing whether MSA diversity/stratification filtering is applied
/// (`size_of::<Option<ColabFoldFilterMode>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColabFoldFilterMode {
    /// Applies standard coverage, exact/near-duplicate pruning, identity-bin stratification,
    /// and Tier-1 diversity front-loading up to [`MAX_COLABFOLD_MSA_ROWS`].
    #[default]
    Filtered = 1,
    /// Bypasses diversity/stratification pruning up to [`MAX_COLABFOLD_NOFILTER_MSA_ROWS`] (`65,536`).
    NoFilter = 2,
}

const _: () = assert!(core::mem::size_of::<Option<ColabFoldFilterMode>>() == 1);

impl ColabFoldFilterMode {
    /// Returns the bounded maximum MSA row ceiling permitted under this filter mode.
    #[inline]
    #[must_use]
    pub const fn max_msa_rows(self) -> u32 {
        match self {
            Self::Filtered => MAX_COLABFOLD_MSA_ROWS,
            Self::NoFilter => MAX_COLABFOLD_NOFILTER_MSA_ROWS,
        }
    }

    /// Returns the default `max_seqs` budget applied when a wire request omits `max_seqs`
    /// (`32,768` under `Filtered`, `65,536` under `NoFilter` so stock `colabfold_batch --filter 0`
    /// clients unlock the full `NoFilter` ceiling without passing a proprietary `max_seqs` param).
    #[inline]
    #[must_use]
    pub const fn default_max_msa_rows(self) -> NonZeroU32 {
        match self {
            Self::Filtered => DEFAULT_MAX_TOTAL_SEQS,
            Self::NoFilter => match NonZeroU32::new(MAX_COLABFOLD_NOFILTER_MSA_ROWS) {
                Some(v) => v,
                None => unreachable!(),
            },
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
/// are requested on wire alongside `uniref.a3m` (`size_of::<Option<ColabFoldEnvMode>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColabFoldEnvMode {
    /// Synthesizes primary `uniref.a3m` (and optional `pair.a3m`) only.
    #[default]
    PrimaryOnly = 1,
    /// Requests `bfd.mgnify30.metaeuk30.smag30.a3m` alongside `uniref.a3m` (emits a query-only
    /// NUL-framed stub when no environmental companion vault is attached; `INV-CF-ENV-STUB-TAR-NUL-2`).
    IncludeEnvDb = 2,
}

const _: () = assert!(core::mem::size_of::<Option<ColabFoldEnvMode>>() == 1);

/// Canonical human- and machine-readable notice emitted in `msa.sh` and `X-Pvault-Warning`
/// whenever a `mode=env*` request is served without an environmental companion vault mounted
/// (`INV-CF-ENV-DEGRADATION-TRANSPARENCY-1`).
pub const COLABFOLD_ENV_DB_UNMOUNTED_WARNING: &str = "env_db not mounted; serving UniRef30 homologs only (bfd.mgnify30.metaeuk30.smag30.a3m has no environmental hits)";

/// Closed 1-byte sum type reporting the actual environmental-database fulfillment status of a
/// synthesized `ColabFold` request (`INV-CF-ENV-DEGRADATION-TRANSPARENCY-1`,
/// `size_of::<Option<ColabFoldEnvDbStatus>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColabFoldEnvDbStatus {
    /// Environmental database was not requested (`mode=all`, `mode=unpaired`, `PairedOnly`, etc.).
    #[default]
    NotRequested = 1,
    /// Environmental database was requested and searched against mounted companion vault(s).
    Mounted = 2,
    /// Environmental database was requested (`mode=env*`), but no environmental companion vault
    /// was mounted; `uniref.a3m` contains `UniRef30` homologs and `bfd.mgnify30.metaeuk30.smag30.a3m`
    /// is a valid NUL-framed query-only stub for drop-in client compatibility.
    UnmountedDegraded = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ColabFoldEnvDbStatus>>() == 1);

impl ColabFoldEnvDbStatus {
    /// Resolves fulfillment status deterministically from normalized request `env_mode` and
    /// whether at least one environmental companion vault is attached.
    #[inline]
    #[must_use]
    pub const fn resolve(env_mode: ColabFoldEnvMode, has_env_vault: bool) -> Self {
        match env_mode {
            ColabFoldEnvMode::PrimaryOnly => Self::NotRequested,
            ColabFoldEnvMode::IncludeEnvDb => {
                if has_env_vault {
                    Self::Mounted
                } else {
                    Self::UnmountedDegraded
                }
            }
        }
    }

    /// Returns `true` iff `mode=env*` was requested and degraded to `UniRef30`-only because no
    /// environmental vault was mounted.
    #[inline]
    #[must_use]
    pub const fn is_unmounted_degraded(self) -> bool {
        matches!(self, Self::UnmountedDegraded)
    }

    /// Returns the canonical transparency warning message iff degraded, or `None` otherwise.
    #[inline]
    #[must_use]
    pub const fn warning_message(self) -> Option<&'static str> {
        match self {
            Self::UnmountedDegraded => Some(COLABFOLD_ENV_DB_UNMOUNTED_WARNING),
            Self::NotRequested | Self::Mounted => None,
        }
    }
}

impl ColabFoldEnvMode {
    /// Resolves wire environmental MSA intent from a canonical `api.colabfold.com` `mode` string
    /// via [`ColabFoldWireMode`] (`INV-CF-WIRE-MODE-SSOT-1`), independently of vault attachment.
    #[must_use]
    pub fn from_wire_mode(raw: &str) -> Self {
        ColabFoldWireMode::resolve_lossy(raw, 1).env_mode
    }
}

/// Canonical `api.colabfold.com` wire `mode` token sum type (`INV-CF-WIRE-MODE-SSOT-1`,
/// `size_of::<Option<ColabFoldWireMode>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColabFoldWireMode {
    All = 1,
    Env = 2,
    NoFilter = 3,
    EnvNoFilter = 4,
    PairGreedy = 5,
    PairComplete = 6,
    PairGreedyEnv = 7,
    PairCompleteEnv = 8,
    Unpaired = 9,
    Paired = 10,
    UnpairedAndPaired = 11,
    PairGreedyNoFilter = 12,
    PairCompleteNoFilter = 13,
    PairGreedyEnvNoFilter = 14,
    PairCompleteEnvNoFilter = 15,
}

const _: () = assert!(core::mem::size_of::<Option<ColabFoldWireMode>>() == 1);

/// Resolved execution modes derived from a canonical [`ColabFoldWireMode`] (`INV-CF-WIRE-MODE-SSOT-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ResolvedColabFoldWireMode {
    pub wire_mode: ColabFoldWireMode,
    pub search_mode: ColabFoldSearchMode,
    pub env_mode: ColabFoldEnvMode,
    pub filter_mode: ColabFoldFilterMode,
    pub pair_coverage: MultimerPairCoverage,
}

impl ColabFoldWireMode {
    /// Strictly parses an `api.colabfold.com` wire `mode` string (case-insensitive, trimmed,
    /// collapsing internal ASCII whitespace runs so URL-decoded `"unpaired paired"` matches
    /// `"unpaired+paired"`). Returns `None` for empty or unrecognized mode tokens.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut normalized = String::with_capacity(trimmed.len());
        let mut prev_ws = false;
        for ch in trimmed.chars() {
            if ch.is_ascii_whitespace() {
                if !prev_ws {
                    normalized.push(' ');
                    prev_ws = true;
                }
            } else {
                normalized.push(ch.to_ascii_lowercase());
                prev_ws = false;
            }
        }
        match normalized.as_str() {
            "all" => Some(Self::All),
            "env" => Some(Self::Env),
            "nofilter" | "all-nofilter" | "nofilter-all" => Some(Self::NoFilter),
            "env-nofilter" | "nofilter-env" => Some(Self::EnvNoFilter),
            "pairgreedy" | "pair-greedy" => Some(Self::PairGreedy),
            "paircomplete" | "pair-complete" => Some(Self::PairComplete),
            "pairgreedy-env" | "env-pairgreedy" => Some(Self::PairGreedyEnv),
            "paircomplete-env" | "env-paircomplete" => Some(Self::PairCompleteEnv),
            "pairgreedy-nofilter" | "nofilter-pairgreedy" | "pair-greedy-nofilter" => {
                Some(Self::PairGreedyNoFilter)
            }
            "paircomplete-nofilter" | "nofilter-paircomplete" | "pair-complete-nofilter" => {
                Some(Self::PairCompleteNoFilter)
            }
            "pairgreedy-env-nofilter"
            | "env-pairgreedy-nofilter"
            | "pairgreedy-nofilter-env"
            | "nofilter-pairgreedy-env" => Some(Self::PairGreedyEnvNoFilter),
            "paircomplete-env-nofilter"
            | "env-paircomplete-nofilter"
            | "paircomplete-nofilter-env"
            | "nofilter-paircomplete-env" => Some(Self::PairCompleteEnvNoFilter),
            "unpaired" => Some(Self::Unpaired),
            "paired" => Some(Self::Paired),
            "unpaired+paired" | "unpaired paired" | "paired+unpaired" | "paired unpaired" => {
                Some(Self::UnpairedAndPaired)
            }
            _ => None,
        }
    }

    /// Resolves this [`ColabFoldWireMode`] into strongly-typed synthesis knobs for `num_chains`.
    #[inline]
    #[must_use]
    pub const fn resolve(self, num_chains: usize) -> ResolvedColabFoldWireMode {
        let (search_mode, env_mode, filter_mode, pair_coverage) = match self {
            Self::All | Self::Unpaired => (
                ColabFoldSearchMode::UnpairedOnly,
                ColabFoldEnvMode::PrimaryOnly,
                ColabFoldFilterMode::Filtered,
                MultimerPairCoverage::Greedy,
            ),
            Self::Env => (
                ColabFoldSearchMode::UnpairedOnly,
                ColabFoldEnvMode::IncludeEnvDb,
                ColabFoldFilterMode::Filtered,
                MultimerPairCoverage::Greedy,
            ),
            Self::NoFilter => (
                ColabFoldSearchMode::UnpairedOnly,
                ColabFoldEnvMode::PrimaryOnly,
                ColabFoldFilterMode::NoFilter,
                MultimerPairCoverage::Greedy,
            ),
            Self::EnvNoFilter => (
                ColabFoldSearchMode::UnpairedOnly,
                ColabFoldEnvMode::IncludeEnvDb,
                ColabFoldFilterMode::NoFilter,
                MultimerPairCoverage::Greedy,
            ),
            Self::PairGreedy | Self::Paired => (
                ColabFoldSearchMode::PairedOnly,
                ColabFoldEnvMode::PrimaryOnly,
                ColabFoldFilterMode::Filtered,
                MultimerPairCoverage::Greedy,
            ),
            Self::PairComplete => (
                ColabFoldSearchMode::PairedOnly,
                ColabFoldEnvMode::PrimaryOnly,
                ColabFoldFilterMode::Filtered,
                MultimerPairCoverage::Complete,
            ),
            Self::PairGreedyEnv => (
                ColabFoldSearchMode::PairedOnly,
                ColabFoldEnvMode::IncludeEnvDb,
                ColabFoldFilterMode::Filtered,
                MultimerPairCoverage::Greedy,
            ),
            Self::PairCompleteEnv => (
                ColabFoldSearchMode::PairedOnly,
                ColabFoldEnvMode::IncludeEnvDb,
                ColabFoldFilterMode::Filtered,
                MultimerPairCoverage::Complete,
            ),
            Self::PairGreedyNoFilter => (
                ColabFoldSearchMode::PairedOnly,
                ColabFoldEnvMode::PrimaryOnly,
                ColabFoldFilterMode::NoFilter,
                MultimerPairCoverage::Greedy,
            ),
            Self::PairCompleteNoFilter => (
                ColabFoldSearchMode::PairedOnly,
                ColabFoldEnvMode::PrimaryOnly,
                ColabFoldFilterMode::NoFilter,
                MultimerPairCoverage::Complete,
            ),
            Self::PairGreedyEnvNoFilter => (
                ColabFoldSearchMode::PairedOnly,
                ColabFoldEnvMode::IncludeEnvDb,
                ColabFoldFilterMode::NoFilter,
                MultimerPairCoverage::Greedy,
            ),
            Self::PairCompleteEnvNoFilter => (
                ColabFoldSearchMode::PairedOnly,
                ColabFoldEnvMode::IncludeEnvDb,
                ColabFoldFilterMode::NoFilter,
                MultimerPairCoverage::Complete,
            ),
            Self::UnpairedAndPaired => (
                if num_chains >= 2 {
                    ColabFoldSearchMode::UnpairedAndPaired
                } else {
                    ColabFoldSearchMode::UnpairedOnly
                },
                ColabFoldEnvMode::PrimaryOnly,
                ColabFoldFilterMode::Filtered,
                MultimerPairCoverage::Greedy,
            ),
        };
        ResolvedColabFoldWireMode {
            wire_mode: self,
            search_mode,
            env_mode,
            filter_mode,
            pair_coverage,
        }
    }

    /// Parses and resolves a wire `mode` string, falling back to [`ColabFoldWireMode::All`] on
    /// empty or unrecognized inputs.
    #[must_use]
    pub fn resolve_lossy(raw: &str, num_chains: usize) -> ResolvedColabFoldWireMode {
        Self::parse(raw).unwrap_or(Self::All).resolve(num_chains)
    }
}

/// Per-chain binding inside [`ColabFoldChainPlan`] mapping a parsed FASTA chain index to its
/// request-wide disjoint integer wire query ID (`q_id`, preserving `>0, >1, ...` per
/// `INV-COLABFOLD-TAR-NUL-1`) and canonical unique-sequence group index (`unique_seq_idx`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ColabFoldChainEntry {
    pub chain_idx: usize,
    pub q_id: u32,
    pub unique_seq_idx: usize,
}

/// Canonical Single Source of Truth (`SSOT`) binding every chain in a `ColabFold` request to its
/// disjoint wire `q_id` and exact unique-sequence deduplication class (`INV-CF-CHAIN-PLAN-DEDUP-4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColabFoldChainPlan {
    entries: Vec<ColabFoldChainEntry>,
    unique_rep_chain_indices: Vec<usize>,
}

impl ColabFoldChainPlan {
    /// Builds a [`ColabFoldChainPlan`] from parsed FASTA chains.
    #[must_use]
    pub fn from_parsed_chains(chains: &[ParsedFastaChain]) -> Self {
        let q_ids = resolve_disjoint_colabfold_query_ids(chains);
        Self::build_from_slices(chains.len(), &q_ids, |idx| chains[idx].residues.as_slice())
    }

    /// Builds a [`ColabFoldChainPlan`] from borrowed [`ChainQuery`] slices.
    #[must_use]
    pub fn from_chain_queries(chains: &[ChainQuery<'_>]) -> Self {
        let q_ids = resolve_disjoint_header_tokens(chains.iter().map(|c| c.header), chains.len());
        Self::build_from_slices(chains.len(), &q_ids, |idx| chains[idx].residues)
    }

    fn build_from_slices<'a, F>(count: usize, q_ids: &[u32], residues_at: F) -> Self
    where
        F: Fn(usize) -> &'a [Residue],
    {
        let mut entries = Vec::with_capacity(count);
        let mut unique_rep_chain_indices: Vec<usize> = Vec::with_capacity(count);
        for chain_idx in 0..count {
            let seq = residues_at(chain_idx);
            let unique_seq_idx = unique_rep_chain_indices
                .iter()
                .position(|&rep_idx| residues_at(rep_idx) == seq)
                .unwrap_or_else(|| {
                    let next_idx = unique_rep_chain_indices.len();
                    unique_rep_chain_indices.push(chain_idx);
                    next_idx
                });
            let q_id = q_ids
                .get(chain_idx)
                .copied()
                .unwrap_or_else(|| 101u32.saturating_add(u32::try_from(chain_idx).unwrap_or(0)));
            entries.push(ColabFoldChainEntry {
                chain_idx,
                q_id,
                unique_seq_idx,
            });
        }
        Self {
            entries,
            unique_rep_chain_indices,
        }
    }

    /// Number of input polypeptide chains in the request.
    #[inline]
    #[must_use]
    pub fn chain_count(&self) -> usize {
        self.entries.len()
    }

    /// Number of distinct amino acid sequences in the request (`<= chain_count()`).
    #[inline]
    #[must_use]
    pub fn unique_chain_count(&self) -> usize {
        self.unique_rep_chain_indices.len()
    }

    /// Per-chain plan entries in original request order.
    #[inline]
    #[must_use]
    pub fn entries(&self) -> &[ColabFoldChainEntry] {
        &self.entries
    }

    /// First `chain_idx` representing each unique sequence (`len() == unique_chain_count()`).
    #[inline]
    #[must_use]
    pub fn unique_rep_chain_indices(&self) -> &[usize] {
        &self.unique_rep_chain_indices
    }

    /// Returns the resolved disjoint wire `q_id` for `chain_idx`.
    #[inline]
    #[must_use]
    pub fn q_id(&self, chain_idx: usize) -> u32 {
        self.entries.get(chain_idx).map_or_else(
            || 101u32.saturating_add(u32::try_from(chain_idx).unwrap_or(0)),
            |e| e.q_id,
        )
    }

    /// Returns the canonical unique-sequence index (`0..unique_chain_count()`) for `chain_idx`.
    #[inline]
    #[must_use]
    pub fn unique_seq_idx(&self, chain_idx: usize) -> usize {
        self.entries
            .get(chain_idx)
            .map_or(chain_idx, |e| e.unique_seq_idx)
    }

    /// Returns the request-wide mutually disjoint integer wire query IDs in chain order.
    #[must_use]
    pub fn disjoint_q_ids(&self) -> Vec<u32> {
        self.entries.iter().map(|e| e.q_id).collect()
    }

    /// Returns the per-chain `unique_seq_idx` mapping in chain order.
    #[must_use]
    pub fn chain_unique_seq_indices(&self) -> Vec<usize> {
        self.entries.iter().map(|e| e.unique_seq_idx).collect()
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

/// Error returned by [`ParalogPairingStrategy::parse_strict_wire`] when a wire token is empty,
/// unrecognized, or carries a non-positive/unparseable operon rank delta.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairingStrategyParseError {
    message: String,
}

impl core::fmt::Display for PairingStrategyParseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PairingStrategyParseError {}

impl ParalogPairingStrategy {
    /// Strictly parses a wire `pairing_strategy` / `--pairing` token (`"greedy"`, `"best"`,
    /// `"best_identity"`, `"best-identity"`, `"operon"`, `"operon_proximity"`,
    /// `"operon-proximity"`, or `"operon:<positive_int>"`, case-insensitively) into a
    /// [`ParalogPairingStrategy`].
    ///
    /// # Errors
    /// Returns [`PairingStrategyParseError`] on empty, unrecognized, or invalidly parameterized
    /// tokens rather than silently defaulting to [`Self::BestIdentity`].
    pub fn parse_strict_wire(raw: &str) -> Result<Self, PairingStrategyParseError> {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "greedy" | "best" | "best_identity" | "best-identity" => Ok(Self::BestIdentity),
            "operon" | "operon_proximity" | "operon-proximity" => Ok(Self::OperonProximity {
                max_rank_delta: DEFAULT_OPERON_MAX_RANK_DELTA,
            }),
            _ => {
                if let Some((prefix, delta_raw)) = lower.split_once(':')
                    && matches!(prefix, "operon" | "operon_proximity" | "operon-proximity")
                {
                    let nz = delta_raw
                        .trim()
                        .parse::<u32>()
                        .ok()
                        .and_then(NonZeroU32::new)
                        .ok_or_else(|| PairingStrategyParseError {
                            message: format!(
                                "Invalid pairing_strategy '{trimmed}'; operon rank delta must be a positive integer >= 1"
                            ),
                        })?;
                    return Ok(Self::OperonProximity { max_rank_delta: nz });
                }
                Err(PairingStrategyParseError {
                    message: format!(
                        "Invalid pairing_strategy '{trimmed}'; expected 'greedy', 'best', 'operon', or 'operon:<positive_int>'"
                    ),
                })
            }
        }
    }
}

/// Closed internal near-duplicate clone-pruning ceiling decoupled from [`ColabFoldFilterMode`]
/// so `max_id` (`50..=100`) remains strictly monotonic while keeping `ColabFoldFilterMode::Filtered`
/// (`decode_budget = 2 * max_total`, `qcov`/`qsc`, 10-bucket stratification, Tier-1 front-loading,
/// and `pair.a3m` quality guards) intact (`INV-E59-MAX-ID-MONOTONIC-5`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClonePruneCeiling {
    /// Canonical `ColabFold` defaults: `>= 90%` (`9/10`) within-cluster/overcap + `>= 95%` (`19/20`)
    /// bucket clone pruning (bit-identical to `ColabFoldSynthesisOptions::default()`).
    #[default]
    Default90Within95Bucket,
    /// Custom strict upper bound (`p in 91..=99`): prunes strictly above `p%` on within-cluster
    /// and overcap pruners, and strictly above `max(95, p)%` on bucket clone pruning.
    MaxPercent(Percentage),
    /// Bypasses all `< 100%` near-duplicate clone pruners so close orthologs survive (`max_id = 100`).
    Disabled,
}

impl ClonePruneCeiling {
    /// Maps a validated `max_id` (`50..=100`) to its monotonic [`ClonePruneCeiling`].
    #[inline]
    #[must_use]
    pub const fn from_max_id(max_id: u8) -> Self {
        if max_id >= 100 {
            Self::Disabled
        } else if max_id > 90 {
            match Percentage::new(max_id) {
                Some(p) => Self::MaxPercent(p),
                None => Self::Disabled,
            }
        } else {
            Self::Default90Within95Bucket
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
    pub filter_mode: ColabFoldFilterMode,
    pub clone_prune_ceiling: ClonePruneCeiling,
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
            filter_mode: ColabFoldFilterMode::Filtered,
            clone_prune_ceiling: ClonePruneCeiling::default(),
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
                self.to_standalone_a3m_bytes_for_header(&self.query_header)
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

    /// Serializes a standalone `#<L>\t1\n>{header}\n<query>\n...` A3M block using an explicit
    /// chain `header` without cloning the underlying `ExportedA3mSlab` (`INV-CF-CHAIN-PLAN-DEDUP-4`).
    #[must_use]
    pub fn to_standalone_a3m_bytes_for_header(&self, header: &str) -> Vec<u8> {
        let effective_header = if header.is_empty() { "101" } else { header };
        let approx_row_len = self.query_ascii.len() + 32;
        let mut out = Vec::with_capacity((1 + self.member_slab.len()) * approx_row_len + 32);
        out.extend_from_slice(self.cardinality_header.as_bytes());
        out.push(b'\n');
        out.push(b'>');
        out.extend_from_slice(effective_header.as_bytes());
        out.push(b'\n');
        out.extend_from_slice(&self.query_ascii);
        out.push(b'\n');
        self.member_slab.write_a3m_bytes_into(None, &mut out);
        out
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

/// Cohesive coverage and filtering options for [`VaultColabFoldExt::synthesize_paired_msa_with_options`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct PairedMsaSynthesisOptions {
    pub pair_coverage: MultimerPairCoverage,
    pub filter_mode: ColabFoldFilterMode,
}

impl Default for PairedMsaSynthesisOptions {
    fn default() -> Self {
        Self {
            pair_coverage: MultimerPairCoverage::Complete,
            filter_mode: ColabFoldFilterMode::Filtered,
        }
    }
}

/// Span metadata for a single species-paired ortholog row across all $M$ query chains inside [`PairedMsaSlab`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PairedOrthologRowSpan {
    pub tax_id: TaxId,
    pub mean_pct_id: Percentage,
    pub present_chains: u8,
    pub present_chain_mask: u32,
    pub header_start: u32,
    pub header_len: u16,
    pub seq_start: u32,
    pub seq_len: u32,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct PairedRowSpanInput {
    pub(crate) tax_id: TaxId,
    pub(crate) mean_pct_id: Percentage,
    pub(crate) present_chains: u8,
    pub(crate) present_chain_mask: u32,
    pub(crate) header_start: usize,
    pub(crate) header_len: usize,
    pub(crate) seq_start: usize,
    pub(crate) seq_len: usize,
}

const _: () = assert!(core::mem::size_of::<Option<SeqId>>() == 4);

/// Contiguous slab storing species-paired multimer ortholog rows without per-row heap allocations.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PairedMsaSlab {
    pub num_chains: u16,
    pub rows: Vec<PairedOrthologRowSpan>,
    /// Flat strided `rows.len() * usize::from(num_chains)` member `SeqId`s (`None` for gap-filled
    /// absent chains under `MultimerPairCoverage::Greedy`; zero-overhead 4-byte `NonMaxU32` niche).
    pub member_seq_ids: Vec<Option<SeqId>>,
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

    /// Returns `true` iff row `row_idx` covers every query chain (`present_chains == num_chains`).
    #[inline]
    #[must_use]
    pub fn is_complete_row(&self, row_idx: usize) -> bool {
        self.num_chains > 0
            && self
                .rows
                .get(row_idx)
                .is_some_and(|r| usize::from(r.present_chains) == usize::from(self.num_chains))
    }

    /// Returns the maximum number of distinct unique subunits co-present in any row (`0` when `< 2`).
    #[must_use]
    pub fn max_unique_chains_paired(&self, unique_seq_indices: &[usize]) -> u8 {
        let stride = usize::from(self.num_chains);
        if stride == 0 || self.rows.is_empty() {
            return 0;
        }
        let mut max_unique = 0u32;
        for row in &self.rows {
            let mut u_mask = 0u32;
            for c_idx in 0..stride.min(MAX_PAIRING_CHAINS) {
                if (row.present_chain_mask & (1u32 << c_idx)) != 0 {
                    let u_idx = unique_seq_indices.get(c_idx).copied().unwrap_or(c_idx);
                    if u_idx < MAX_PAIRING_CHAINS {
                        u_mask |= 1u32 << u_idx;
                    }
                }
            }
            max_unique = max_unique.max(u_mask.count_ones());
        }
        if max_unique >= 2 {
            u8::try_from(max_unique).unwrap_or(u8::MAX)
        } else {
            0
        }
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
    pub fn row_member_seq_ids(&self, idx: usize) -> &[Option<SeqId>] {
        let stride = usize::from(self.num_chains);
        if stride == 0 || idx >= self.rows.len() {
            return &[];
        }
        let start = idx * stride;
        let end = start + stride;
        self.member_seq_ids.get(start..end).unwrap_or(&[])
    }

    pub(crate) fn push_checked_span(&mut self, input: PairedRowSpanInput) -> anyhow::Result<()> {
        let header_start = u32::try_from(input.header_start)
            .map_err(|_| anyhow::anyhow!("PairedMsaSlab header_start exceeds u32::MAX"))?;
        let header_len = u16::try_from(input.header_len).map_err(|_| {
            anyhow::anyhow!(
                "PairedMsaSlab header_len {} exceeds u16::MAX",
                input.header_len
            )
        })?;
        let seq_start = u32::try_from(input.seq_start)
            .map_err(|_| anyhow::anyhow!("PairedMsaSlab seq_start exceeds u32::MAX"))?;
        let seq_len = u32::try_from(input.seq_len).map_err(|_| {
            anyhow::anyhow!("PairedMsaSlab seq_len {} exceeds u32::MAX", input.seq_len)
        })?;
        self.rows.push(PairedOrthologRowSpan {
            tax_id: input.tax_id,
            mean_pct_id: input.mean_pct_id,
            present_chains: input.present_chains,
            present_chain_mask: input.present_chain_mask,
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
                present_chains: span.present_chains,
                present_chain_mask: span.present_chain_mask,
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
    /// Per-chain canonical unique-sequence index (`0..unique_chain_count()`) from [`ColabFoldChainPlan`].
    pub chain_unique_seq_indices: Vec<usize>,
    /// Species/operon-paired ortholog rows ordered by descending `present_chains`, then `mean_pct_id`.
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
    ///
    /// Non-`dummy` paired rows carrying a genuine positive NCBI `TaxId` (`0 < tax_id < SYNTHETIC_MNEMONIC_TAX_ID_BASE`)
    /// append standard `UniProtKB` whitespace-separated `OX=<tax_id>` directly from `PairedOrthologRowSpan.tax_id`
    /// (`INV-PAIR-TAR-OX-1`), keeping first-token parsers (`colabfold_batch`) 100% compatible while enabling
    /// downstream taxonomy-keyed multimer pairing (e.g. Boltz-2).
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

            for (row_idx, span) in self.slab.rows.iter().enumerate() {
                let full_hdr = self.slab.row_header(row_idx);
                let sub_hdr = full_hdr.split('\t').nth(c_idx).unwrap_or(full_hdr);
                let tax_id = span.tax_id.get();
                out.push(b'>');
                out.extend_from_slice(sub_hdr.as_bytes());
                if !sub_hdr.is_empty()
                    && sub_hdr != "dummy"
                    && tax_id != 0
                    && tax_id < pvault_storage::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE
                {
                    out.extend_from_slice(b" OX=");
                    multimer::write_u32_decimal_into(tax_id, &mut out);
                }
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

    fn synthesize_paired_msa_with_options(
        &self,
        query: &PairedMsaQuery<'_>,
        options: PairedMsaSynthesisOptions,
    ) -> anyhow::Result<SynthesizedPairedMsa>;
}

/// Closed PSSM provenance for [`synthesize_query_msa_from_clusters_with_pssm`], distinguishing
/// an already-evaluated `None` PSSM (e.g. `< 5 aa` or zero clusters) from an uncomputed PSSM.
#[derive(Copy, Clone, Debug)]
pub(crate) enum PrecomputedPssm<'a> {
    Compute,
    Cached(Option<&'a std::sync::Arc<QueryPssmProfile>>),
}

pub(crate) fn synthesize_query_msa_from_clusters_with_pssm<S: VaultStorage>(
    reader: &VaultReader<S>,
    query: &MultiClusterMsaQuery<'_>,
    matched_clusters: Vec<TransitiveClusterHit>,
    precomputed_pssm: PrecomputedPssm<'_>,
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

    let row_ceiling = query.filter_mode.max_msa_rows();
    let max_total = query.max_total_seqs.get().min(row_ceiling) as usize;
    let max_per_cluster = query.max_seqs_per_cluster.get().min(row_ceiling) as usize;
    let decode_budget = match query.filter_mode {
        ColabFoldFilterMode::Filtered => max_total
            .saturating_mul(2)
            .min((MAX_COLABFOLD_MSA_ROWS as usize).saturating_mul(2)),
        ColabFoldFilterMode::NoFilter => max_total,
    };
    let query_pssm = match precomputed_pssm {
        PrecomputedPssm::Compute => build_cluster_expansion_pssm(
            reader,
            q_res,
            &matched_clusters,
            query.external_seed_centroids,
            &query.filter,
        )
        .map(std::sync::Arc::new),
        PrecomputedPssm::Cached(pssm) => pssm.cloned(),
    };
    let effective_clone_prune = match query.filter_mode {
        ColabFoldFilterMode::Filtered => query.clone_prune_ceiling,
        ColabFoldFilterMode::NoFilter => ClonePruneCeiling::Disabled,
    };
    let dctx = projection::ClusterDecodeContext {
        q_res,
        query_pssm: query_pssm.as_deref(),
        filter_mode: query.filter_mode,
        clone_prune_ceiling: effective_clone_prune,
    };
    let mut decoded = projection::select_and_decode_stratified_members(
        reader,
        &dctx,
        &matched_clusters,
        &query.filter,
        decode_budget,
        max_per_cluster,
    )?;
    let total_candidate_seqs = decoded.total_candidate_seqs;
    let member_slab = match query.filter_mode {
        ColabFoldFilterMode::Filtered => {
            let pack_spec = projection::ProjectedSlabPackSpec {
                reader,
                header_format: query.header_format,
                max_total,
                within_cluster_prune: decoded.within_cluster_prune,
                clone_prune_ceiling: effective_clone_prune,
            };
            let stratified = projection::filter_and_stratify_scored_projected_slab(
                query_ascii.len(),
                &mut decoded,
                &pack_spec,
            );
            crate::reader::subsample_exported_a3m_slab(stratified, query.subsampling)
        }
        ColabFoldFilterMode::NoFilter => projection::materialize_unfiltered_scored_projected_slab(
            &mut decoded,
            reader,
            query.header_format,
            max_total,
        ),
    };
    if !decoded.touched_extents.is_empty() {
        reader
            .storage()
            .demote_cold_extents(&decoded.touched_extents);
    }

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
        let search_params = HomologSearchParams::msa_parity_default()
            .with_min_pct_id(query.min_centroid_pct_id.get())
            .with_pass_mode(query.pass_mode)
            .with_external_seed_centroids(query.external_seed_centroids);
        let mut matched_clusters =
            self.search_homologous_clusters_with_params(q_res, &search_params);
        select_column_balanced_clusters(q_res.len(), &mut matched_clusters, max_clusters_usize);
        Ok(matched_clusters)
    }

    fn synthesize_query_msa_from_clusters(
        &self,
        query: &MultiClusterMsaQuery<'_>,
        matched_clusters: Vec<TransitiveClusterHit>,
    ) -> anyhow::Result<SynthesizedMsaBundle> {
        synthesize_query_msa_from_clusters_with_pssm(
            self,
            query,
            matched_clusters,
            PrecomputedPssm::Compute,
        )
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
        self.synthesize_paired_msa_with_options(query, PairedMsaSynthesisOptions::default())
    }

    fn synthesize_paired_msa_with_options(
        &self,
        query: &PairedMsaQuery<'_>,
        options: PairedMsaSynthesisOptions,
    ) -> anyhow::Result<SynthesizedPairedMsa> {
        multimer::synthesize_paired_msa_impl(self, query, options)
    }
}
