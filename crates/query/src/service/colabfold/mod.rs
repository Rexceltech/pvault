//! `ColabFold` Archive Synthesis (`pvault_query::service::colabfold`).

pub mod hhsearch_db;
mod orchestrate;
pub mod template_resolver;
mod templates;

#[cfg(test)]
mod tests;

use crate::colabfold::{
    ColabFoldChainPlan, ColabFoldEnvMode, ColabFoldFilterMode, ColabFoldSearchMode,
    ColabFoldTemplateMode, MultimerPairCoverage, ParsedFastaChain, SynthesizedMsaBundle,
    SynthesizedPairedMsa,
};
use crate::reader::MsaSubsamplingMode;
use crate::reader::search::{SeedCentroidEntry, TransitiveClusterHit};
use bytes::Bytes;
use pvault_core::search::HomologSearchPassMode;
use pvault_storage::p3d::P3dStructuralSearchHitDto;
use std::num::NonZeroU32;
use std::sync::Arc;

pub use crate::colabfold::ParalogPairingStrategy;
pub use template_resolver::NeoNTermTrimProbe;
pub use templates::{
    boost_shared_quaternary_template_hits, extract_bracket_tag, hit_raw_accession_source,
    min_template_hit_bit_score, normalize_colabfold_template_id, passes_template_hit_gate,
    split_colabfold_template_and_chain,
};

/// Maximum 13-column `pdb70.m8` structural template rows emitted per query chain (`INV-CF-EXP-TEMPLATES-3`).
pub const MAX_COLABFOLD_M8_HITS_PER_CHAIN: u32 = 50;

/// Maximum `<template_id>.cif` 3D coordinate files embedded per query chain (`INV-CF-EXP-TEMPLATES-3`).
pub const MAX_COLABFOLD_CIF_TEMPLATES_PER_CHAIN: usize = 4;

/// Maximum primary-vault seed centroids handed off per chain to environmental vaults (`INV-CF-ENV-3PASS-SEEDS-2`).
const MAX_ENV_SEED_CENTROIDS: usize = 64;

/// Maximum MSA member rows probed for $O(\log N)$ direct `.p3d` cross-table joins before falling
/// back to a full-vault `search_3di_homologs` scan.
const MAX_DIRECT_MEMBER_TEMPLATE_PROBES: usize = 64;

pub(super) struct PrimaryChainArtifacts {
    pub(super) standalone_uniref_a3m: Vec<u8>,
    pub(super) tar_uniref_a3m: Vec<u8>,
    pub(super) pdb70_m8: Vec<u8>,
    pub(super) template_cifs: Vec<(String, Vec<u8>)>,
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
    pub(super) primary_bundles: &'a [Arc<SynthesizedMsaBundle>],
    pub(super) opts: ColabFoldSynthesisOptions,
    pub(super) capped_max_seqs: NonZeroU32,
}

pub(super) struct ChainTemplateArtifacts {
    pub(super) pdb70_m8: Vec<u8>,
    pub(super) template_cifs: Vec<(String, Vec<u8>)>,
    pub(super) per_chain_hits: ChainStructuralHitCsr,
}

/// Flat 1D CSR slab storing per-chain [`P3dStructuralSearchHitDto`] slices without jagged `Vec<Vec<T>>` heap indirection.
#[derive(Clone, Debug, Default)]
pub struct ChainStructuralHitCsr {
    offsets: Vec<u32>,
    entries: Vec<P3dStructuralSearchHitDto>,
}

impl ChainStructuralHitCsr {
    #[must_use]
    pub fn with_chain_capacity(num_chains: usize) -> Self {
        let mut offsets = Vec::with_capacity(num_chains + 1);
        offsets.push(0);
        Self {
            offsets,
            entries: Vec::with_capacity(num_chains * 32),
        }
    }

    pub fn push_chain_hits(&mut self, hits: impl IntoIterator<Item = P3dStructuralSearchHitDto>) {
        self.entries.extend(hits);
        let end = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
        self.offsets.push(end);
    }

    #[inline]
    #[must_use]
    pub fn num_chains(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    #[must_use]
    pub fn hits_for_chain(&self, chain_idx: usize) -> &[P3dStructuralSearchHitDto] {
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

    #[inline]
    pub fn hits_for_chain_mut(&mut self, chain_idx: usize) -> &mut [P3dStructuralSearchHitDto] {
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

/// Flat 1D CSR slab storing per-chain [`TransitiveClusterHit`] slices without jagged `Vec<Vec<T>>` heap indirection.
#[derive(Clone, Debug, Default)]
pub struct ChainClusterHitCsr {
    offsets: Vec<u32>,
    entries: Vec<TransitiveClusterHit>,
}

impl ChainClusterHitCsr {
    #[must_use]
    pub fn with_chain_capacity(num_chains: usize) -> Self {
        let mut offsets = Vec::with_capacity(num_chains + 1);
        offsets.push(0);
        Self {
            offsets,
            entries: Vec::with_capacity(num_chains * 512),
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "total cluster hits across <= 32 chains * 2048 clusters <= 65536 fits in u32"
    )]
    pub fn push_chain_hits(&mut self, hits: impl IntoIterator<Item = TransitiveClusterHit>) {
        self.entries.extend(hits);
        self.offsets.push(self.entries.len() as u32);
    }

    #[inline]
    #[must_use]
    pub fn num_chains(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[must_use]
    pub fn hits_for_chain(&self, chain_idx: usize) -> &[TransitiveClusterHit] {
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
}

/// Flat 1D CSR slab storing per-chain [`SeedCentroidEntry`] slices without jagged `Vec<Vec<T>>` heap indirection.
#[derive(Default)]
pub(super) struct ChainSeedCentroidCsr {
    offsets: Vec<u32>,
    entries: Vec<SeedCentroidEntry>,
}

impl ChainSeedCentroidCsr {
    pub(super) fn with_chain_capacity(num_chains: usize) -> Self {
        let mut offsets = Vec::with_capacity(num_chains + 1);
        offsets.push(0);
        Self {
            offsets,
            entries: Vec::with_capacity(num_chains * MAX_ENV_SEED_CENTROIDS),
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "total seed entries across <= 32 unique chains * 64 seeds <= 2048 fits in u32"
    )]
    pub(super) fn push_chain_seeds(&mut self, seeds: impl IntoIterator<Item = SeedCentroidEntry>) {
        self.entries.extend(seeds);
        self.offsets.push(self.entries.len() as u32);
    }

    pub(super) fn seeds_for_chain(&self, chain_idx: usize) -> &[SeedCentroidEntry] {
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
}

/// Synthesized `ColabFold` archive and raw `.a3m` / `.cif` artifacts returned by `VaultService::synthesize_colabfold`.
#[derive(Clone, Debug)]
pub struct ColabFoldArchiveBundle {
    pub mode: ColabFoldSearchMode,
    pub num_chains: usize,
    pub uniref_a3m: Vec<u8>,
    pub env_a3m: Option<Vec<u8>>,
    pub pair_a3m: Option<Vec<u8>>,
    pub pdb70_m8: Vec<u8>,
    pub template_cifs: Vec<(String, Vec<u8>)>,
    pub tarball_gz: Bytes,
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
}
