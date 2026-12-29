//! `ColabFold` Archive Synthesis (`pvault_query::service::colabfold`).

pub mod chain_cache;
pub mod hhsearch_db;
mod orchestrate;
pub mod template_resolver;
mod templates;

#[cfg(test)]
mod tests;

use crate::colabfold::{
    ColabFoldChainPlan, ColabFoldEnvDbStatus, ColabFoldEnvMode, ColabFoldFilterMode,
    ColabFoldSearchMode, ColabFoldTemplateMode, MultimerPairCoverage, ParsedFastaChain,
    SynthesizedMsaBundle, SynthesizedPairedMsa,
};
use crate::reader::MsaSubsamplingMode;
use crate::reader::search::{SeedCentroidEntry, TransitiveClusterHit};
use bytes::Bytes;
use pvault_core::search::{HomologSearchPassMode, QueryPssmProfile};
use pvault_storage::p3d::P3dStructuralSearchHitDto;
use std::num::NonZeroU32;
use std::sync::Arc;

pub use crate::colabfold::{ClonePruneCeiling, ParalogPairingStrategy};
pub use chain_cache::{
    ChainCachePolicy, ChainCacheRequestContext, ChainCacheSummaryDto, ColabFoldChainCache,
    ColabFoldChainCacheConfig, DEFAULT_CHAIN_CACHE_MAX_BYTES, DEFAULT_CHAIN_CACHE_MAX_ENTRIES,
    DEFAULT_CHAIN_CACHE_TTL,
};
pub use template_resolver::NeoNTermTrimProbe;
pub use templates::{
    AuditTmBackfillChain, boost_shared_quaternary_template_hits, extract_bracket_tag,
    hit_raw_accession_source, min_template_hit_bit_score, min_template_hit_bit_score_with_db,
    normalize_colabfold_template_id, passes_template_hit_gate, passes_template_hit_gate_with_db,
    split_colabfold_template_and_chain,
};

/// Maximum 13-column `pdb70.m8` structural template rows emitted per query chain
/// (`INV-CF-EXP-TEMPLATES-3`, `INV-CF-TPL300-BOUNDED-FALLBACK-4`, matching upstream
/// `api.colabfold.com` `mmseqs search --max-seqs 300`).
pub const MAX_COLABFOLD_M8_HITS_PER_CHAIN: u32 = 300;

/// Maximum `<template_id>.cif` 3D coordinate files embedded per query chain (`INV-CF-EXP-TEMPLATES-3`).
pub const MAX_COLABFOLD_CIF_TEMPLATES_PER_CHAIN: usize = 4;

/// Maximum primary-vault seed centroids handed off per chain to environmental vaults (`INV-CF-ENV-3PASS-SEEDS-2`).
const MAX_ENV_SEED_CENTROIDS: usize = 64;

/// Maximum MSA member rows probed for $O(\log N)$ direct `.p3d` cross-table joins before falling
/// back to a full-vault `search_3di_homologs` scan.
const MAX_DIRECT_MEMBER_TEMPLATE_PROBES: usize = 64;

/// Rendered `<template_id>.cif` archive entry pairing filename and UTF-8 mmCIF bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedCifEntry {
    pub filename: String,
    pub bytes: Vec<u8>,
}

pub(super) struct PrimaryChainArtifacts {
    pub(super) standalone_uniref_a3m: Vec<u8>,
    pub(super) tar_uniref_a3m: Vec<u8>,
    pub(super) pdb70_m8: Vec<u8>,
    pub(super) template_cifs: Vec<RenderedCifEntry>,
    pub(super) primary_bundles: Vec<Arc<SynthesizedMsaBundle>>,
    pub(super) per_chain_hits: ChainStructuralHitCsr,
}

pub(super) struct EnvChainArtifacts {
    pub(super) standalone_env_a3m: Vec<u8>,
    pub(super) tar_env_a3m: Vec<u8>,
}

pub(super) struct PairedChainArtifacts {
    pub(super) standalone_pair_a3m: Vec<u8>,
    pub(super) tar_pair_a3m: Vec<u8>,
    pub(super) paired_msa: SynthesizedPairedMsa,
}

pub(super) struct PairedSynthesisInput<'a> {
    pub(super) parsed_chains: &'a [ParsedFastaChain],
    pub(super) chain_plan: &'a ColabFoldChainPlan,
    pub(super) primary_clusters: &'a ChainClusterHitCsr,
    pub(super) unique_pssms: &'a [Option<Arc<QueryPssmProfile>>],
    pub(super) opts: ColabFoldSynthesisOptions,
    pub(super) capped_max_seqs: NonZeroU32,
}

pub(super) struct ChainTemplateArtifacts {
    pub(super) pdb70_m8: Vec<u8>,
    pub(super) template_cifs: Vec<RenderedCifEntry>,
    pub(super) per_chain_hits: ChainStructuralHitCsr,
}

/// Generic flat 1D CSR slab storing per-chain slices without jagged `Vec<Vec<T>>` heap indirection.
#[derive(Clone, Debug)]
pub struct ChainSliceCsr<T> {
    offsets: Vec<u32>,
    entries: Vec<T>,
}

impl<T> Default for ChainSliceCsr<T> {
    fn default() -> Self {
        Self {
            offsets: Vec::new(),
            entries: Vec::new(),
        }
    }
}

impl<T> ChainSliceCsr<T> {
    /// Preallocates CSR offsets for `num_chains` chains and `num_chains * per_chain_hint` entries.
    #[must_use]
    pub fn with_chain_capacity_and_hint(num_chains: usize, per_chain_hint: usize) -> Self {
        let mut offsets = Vec::with_capacity(num_chains + 1);
        offsets.push(0);
        Self {
            offsets,
            entries: Vec::with_capacity(num_chains.saturating_mul(per_chain_hint)),
        }
    }

    /// Preallocates CSR offsets for `num_chains` chains (default hint of `32` entries/chain).
    #[must_use]
    pub fn with_chain_capacity(num_chains: usize) -> Self {
        Self::with_chain_capacity_and_hint(num_chains, 32)
    }

    /// Appends one chain's entries and records its closing CSR offset.
    pub fn push_chain_hits(&mut self, hits: impl IntoIterator<Item = T>) {
        self.entries.extend(hits);
        let end = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
        self.offsets.push(end);
    }

    /// Returns the number of chains recorded in this CSR slab.
    #[inline]
    #[must_use]
    pub fn num_chains(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Returns the contiguous slice of entries recorded for `chain_idx` (empty if out of bounds).
    #[inline]
    #[must_use]
    pub fn hits_for_chain(&self, chain_idx: usize) -> &[T] {
        let Some(&start) = self.offsets.get(chain_idx) else {
            return &[];
        };
        let Some(&end) = self.offsets.get(chain_idx + 1) else {
            return &[];
        };
        self.entries
            .get(start as usize..end as usize)
            .unwrap_or(&[])
    }

    /// Returns a mutable slice of entries recorded for `chain_idx` (empty if out of bounds).
    #[inline]
    pub fn hits_for_chain_mut(&mut self, chain_idx: usize) -> &mut [T] {
        let Some(&start) = self.offsets.get(chain_idx) else {
            return &mut [];
        };
        let Some(&end) = self.offsets.get(chain_idx + 1) else {
            return &mut [];
        };
        self.entries
            .get_mut(start as usize..end as usize)
            .unwrap_or(&mut [])
    }
}

/// Flat 1D CSR slab storing per-chain [`P3dStructuralSearchHitDto`] slices.
pub type ChainStructuralHitCsr = ChainSliceCsr<P3dStructuralSearchHitDto>;

/// Flat 1D CSR slab storing per-chain [`TransitiveClusterHit`] slices.
pub type ChainClusterHitCsr = ChainSliceCsr<TransitiveClusterHit>;

/// Flat 1D CSR slab storing per-chain [`SeedCentroidEntry`] slices.
pub(super) type ChainSeedCentroidCsr = ChainSliceCsr<SeedCentroidEntry>;

/// Lightweight single-pass MSA purity and coverage QC summary (`INV-MSA-QC-SINGLEPASS-4`).
///
/// Coverage percentages exclude IUPAC-IUBMB (1984) unobserved `b'X'` columns (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
/// `x_masked_count` counts emitted member rows (unpaired + paired) with `>= 5%` uppercase `X`
/// columns (`x_cols * 20 >= denom_len && x_cols > 0`; for paired rows, any present chain meeting
/// this threshold). `low_cov_count` counts emitted member rows (unpaired + paired) with canonical
/// coverage `< 50%` (for paired rows, minimum present-chain coverage `< 50%`).
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MsaQcSummary {
    pub unpaired_row_counts: Vec<u32>,
    pub unpaired_cov_p50: Vec<u8>,
    pub unpaired_cov_p10: Vec<u8>,
    pub paired_row_count: u32,
    pub paired_unique_per_chain_count: u32,
    pub paired_cov_p50: u8,
    pub paired_cov_p10: u8,
    pub low_cov_count: u32,
    pub x_masked_count: u32,
}

/// Synthesized `ColabFold` archive and raw `.a3m` / `.cif` artifacts returned by `VaultService::synthesize_colabfold`.
#[derive(Clone, Debug)]
pub struct ColabFoldArchiveBundle {
    pub mode: ColabFoldSearchMode,
    pub env_db_status: ColabFoldEnvDbStatus,
    pub num_chains: usize,
    pub uniref_a3m: Vec<u8>,
    pub env_a3m: Option<Vec<u8>>,
    pub pair_a3m: Option<Vec<u8>>,
    pub pdb70_m8: Vec<u8>,
    pub template_cifs: Vec<RenderedCifEntry>,
    pub tarball_gz: Bytes,
    pub msa_qc: MsaQcSummary,
}

/// Intermediate multi-chain homology and template synthesis context emitted alongside
/// [`ColabFoldArchiveBundle`] for downstream construct viability auditing (`pvault-audit`).
#[derive(Clone, Debug)]
pub struct ColabFoldAuditContext {
    pub parsed_chains: Vec<ParsedFastaChain>,
    pub primary_clusters: ChainClusterHitCsr,
    /// Per-chain `Arc`-shared [`SynthesizedMsaBundle`] handles (`O(U)` heap for homomers,
    /// $O(1)$ `chain_idx` lookup; `INV-CF-CHAIN-PLAN-DEDUP-4`).
    pub primary_bundles: Vec<Arc<SynthesizedMsaBundle>>,
    pub per_chain_hits: ChainStructuralHitCsr,
    pub paired_msa: Option<SynthesizedPairedMsa>,
}

/// Closed 1-byte policy governing whether `ColabFold` `pdb70.m8` template resolution may seed
/// query `State3Di` / 3D backbone coordinates from `structures.p3d` (`CA-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub enum TemplateSeedPolicy {
    /// Production default: permit homology-gated `ProjectedQuery3DiSeed` (`BySeqHash`, accession,
    /// MSA-cluster, and `>= 45%` ID PSSM `.p3d` seeding) plus `BySeqHash` exact-chain 3Di/3D
    /// promotion in fallback structural search.
    #[default]
    AllowProjected3DiSeed = 1,
    /// Strictly blind 1D-FASTA template search: bypass all query-side `.p3d` `State3Di` and 3D
    /// atomic seeding (both `resolve_query_3di_seed` and `prepare_structural_query` `BySeqHash`
    /// promotion), forcing pure 1D sequence + MSA-PSSM template scoring (`w_1d = 2, w_3di = 0`).
    SequenceOnlyBlind = 2,
}

const _: () = assert!(core::mem::size_of::<TemplateSeedPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TemplateSeedPolicy>>() == 1);

/// Cohesive domain options for `VaultService::synthesize_colabfold_with_options`.
#[derive(Copy, Clone, Debug)]
pub struct ColabFoldSynthesisOptions {
    pub mode: ColabFoldSearchMode,
    pub env_mode: ColabFoldEnvMode,
    pub template_mode: ColabFoldTemplateMode,
    pub max_seqs: NonZeroU32,
    pub pairing_strategy: ParalogPairingStrategy,
    pub pair_coverage: MultimerPairCoverage,
    pub filter_mode: ColabFoldFilterMode,
    pub subsampling: MsaSubsamplingMode,
    pub pass_mode: HomologSearchPassMode,
    pub template_seed_policy: TemplateSeedPolicy,
}
