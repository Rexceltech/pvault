//! `ColabFold` Archive Synthesis (`pvault_query::service::colabfold`).

use super::VaultService;
use crate::colabfold::{
    ChainQuery, ColabFoldA3mWireFormat, ColabFoldEnvMode, ColabFoldSearchMode,
    ColabFoldTemplateMode, DEFAULT_MAX_CLUSTERS, DEFAULT_MAX_SEQS_PER_CLUSTER,
    MAX_COLABFOLD_MSA_ROWS, MultiClusterMsaQuery, PairedMsaQuery, ParalogPairingStrategy,
    ParsedFastaChain, SynthesizedMsaBundle, SynthesizedPairedMsa, TarArchiveEntry,
    VaultColabFoldExt, build_colabfold_tar_gz, parse_colabfold_fasta,
    resolve_disjoint_colabfold_query_ids, synthesize_paired_msa_with_precomputed,
};
use crate::reader::search::{SeedCentroidEntry, TransitiveClusterHit, VaultSearchExt};
use crate::reader::{MsaHeaderFormat, MsaSubsamplingMode, StructureVaultSearchExt};
use bytes::Bytes;
use core::fmt::Write as _;
use pvault_3d::export::{
    ExportTempFactorTrack, MmcifChainSliceSpec, format_multichain_mmcif_template,
};
use pvault_3d::nerf::AnchoredTorsionFrame;
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{
    P3dChainId, Percentage, Residue, SeqHash64, SoaStructure3dView, StructureSource,
    decode_modality_scalar_quality,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    CrossTableJoinKey, LocalP3dMmapStorage, P3dSourceFilter, P3dStructuralQueryInput,
    P3dStructuralSearchHitDto, StructureVaultReader,
};
use std::collections::HashSet;
use std::num::NonZeroU32;

/// Maximum 13-column `pdb70.m8` structural template rows emitted per query chain (`INV-CF-EXP-TEMPLATES-3`).
pub const MAX_COLABFOLD_M8_HITS_PER_CHAIN: u32 = 50;

/// Maximum `<template_id>.cif` 3D coordinate files embedded per query chain (`INV-CF-EXP-TEMPLATES-3`).
pub const MAX_COLABFOLD_CIF_TEMPLATES_PER_CHAIN: usize = 4;

/// Maximum primary-vault seed centroids handed off per chain to environmental vaults (`INV-CF-ENV-3PASS-SEEDS-2`).
const MAX_ENV_SEED_CENTROIDS: usize = 64;

/// Maximum MSA member rows probed for $O(\log N)$ direct `.p3d` cross-table joins before falling
/// back to a full-vault `search_3di_homologs` scan.
const MAX_DIRECT_MEMBER_TEMPLATE_PROBES: usize = 64;

struct PrimaryChainArtifacts {
    standalone_uniref_a3m: Vec<u8>,
    tar_uniref_a3m: Vec<u8>,
    pdb70_m8: Vec<u8>,
    template_cifs: Vec<(String, Vec<u8>)>,
    primary_bundles: Vec<SynthesizedMsaBundle>,
    per_chain_hits: ChainStructuralHitCsr,
}

struct EnvChainArtifacts {
    standalone_env_a3m: Vec<u8>,
    tar_env_a3m: Vec<u8>,
}

struct PairedChainArtifacts {
    standalone_pair_a3m: Vec<u8>,
    tar_pair_a3m: Vec<u8>,
    paired_msa: SynthesizedPairedMsa,
}

struct PairedSynthesisInput<'a> {
    parsed_chains: &'a [ParsedFastaChain],
    disjoint_q_ids: &'a [u32],
    primary_clusters: &'a ChainClusterHitCsr,
    primary_bundles: &'a [SynthesizedMsaBundle],
    opts: ColabFoldSynthesisOptions,
    capped_max_seqs: NonZeroU32,
}

struct ChainTemplateArtifacts {
    pdb70_m8: Vec<u8>,
    template_cifs: Vec<(String, Vec<u8>)>,
    per_chain_hits: ChainStructuralHitCsr,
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
        reason = "total cluster hits across <= 8 chains * 2048 clusters <= 16384 fits in u32"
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
    fn with_chain_capacity(num_chains: usize) -> Self {
        let mut offsets = Vec::with_capacity(num_chains + 1);
        offsets.push(0);
        Self {
            offsets,
            entries: Vec::with_capacity(num_chains * MAX_ENV_SEED_CENTROIDS),
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "total seed entries across <= 8 chains * 64 seeds <= 512 fits in u32"
    )]
    fn push_chain_seeds(&mut self, seeds: impl IntoIterator<Item = SeedCentroidEntry>) {
        self.entries.extend(seeds);
        self.offsets.push(self.entries.len() as u32);
    }

    fn seeds_for_chain(&self, chain_idx: usize) -> &[SeedCentroidEntry] {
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

/// Homology-gated (`>= 50%` 1D identity, `>= 70%` query coverage) `3Di` structural seed projected
/// from `ModelAtom` into `Construct` coordinates via [`pvault_core::types::FrameProjection`] (`INV-3DI-SEED-PROJECTION-1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProjectedQuery3DiSeed(Vec<pvault_core::types::State3Di>);

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ProjectedSeedRankKey {
    matches_1d: usize,
    aligned_pairs: usize,
    is_experimental: bool,
    inv_chain_id: core::cmp::Reverse<u32>,
}

fn count_residue_multiset(seq: &[Residue]) -> [u32; 32] {
    let mut counts = [0u32; 32];
    for &r in seq {
        if let Some(slot) = counts.get_mut(r.as_usize()) {
            *slot += 1;
        }
    }
    counts
}

fn residue_multiset_upper_matches(seq: &[Residue], query_counts: &[u32; 32]) -> usize {
    let mut rem = *query_counts;
    let mut upper = 0usize;
    for &r in seq {
        if let Some(slot) = rem.get_mut(r.as_usize())
            && *slot > 0
        {
            *slot -= 1;
            upper += 1;
        }
    }
    upper
}

impl ProjectedQuery3DiSeed {
    #[inline]
    #[must_use]
    pub(crate) fn as_slice(&self) -> &[pvault_core::types::State3Di] {
        &self.0
    }

    pub(crate) fn select_best(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        query_residues: &[Residue],
        candidate_cids: impl IntoIterator<Item = P3dChainId>,
    ) -> Option<Self> {
        let q_len = query_residues.len();
        if q_len == 0 {
            return None;
        }
        let min_aligned = (q_len * 70).div_ceil(100);
        let query_counts = count_residue_multiset(query_residues);
        let p3d_view = p3d.index_view();
        let chains = p3d_view.chains();
        let soa = p3d_view.soa_3d();
        let mut seen = HashSet::new();
        let mut best: Option<(ProjectedSeedRankKey, Vec<pvault_core::types::State3Di>)> = None;

        for cid in candidate_cids {
            if !seen.insert(cid) {
                continue;
            }
            let c_idx = cid.get() as usize;
            let Some(entry) = chains.get(c_idx) else {
                continue;
            };
            let span_len = entry.span_len as usize;
            if span_len < min_aligned {
                continue;
            }
            let is_experimental = soa
                .source(c_idx)
                .is_some_and(StructureSource::is_experimental);
            let max_pairs = span_len.min(q_len);
            let max_key = ProjectedSeedRankKey {
                matches_1d: max_pairs,
                aligned_pairs: max_pairs,
                is_experimental,
                inv_chain_id: core::cmp::Reverse(cid.get()),
            };
            if best.as_ref().is_some_and(|(bk, _)| *bk >= max_key) {
                continue;
            }
            let Ok(seed_aa) = p3d.unpack_chain_residues(cid) else {
                continue;
            };
            if seed_aa.len() < min_aligned {
                continue;
            }
            let upper_matches = residue_multiset_upper_matches(&seed_aa, &query_counts);
            let comp_key = ProjectedSeedRankKey {
                matches_1d: upper_matches,
                aligned_pairs: seed_aa.len().min(q_len),
                is_experimental,
                inv_chain_id: core::cmp::Reverse(cid.get()),
            };
            if upper_matches * 100 < min_aligned * 50
                || best.as_ref().is_some_and(|(bk, _)| *bk >= comp_key)
            {
                continue;
            }
            if let Some(cand) =
                Self::evaluate_seed_candidate(p3d, cid, is_experimental, &seed_aa, query_residues)
                && best.as_ref().is_none_or(|(bk, _)| cand.0 > *bk)
            {
                best = Some(cand);
            }
        }
        best.map(|(_, v)| Self(v))
    }

    fn evaluate_seed_candidate(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        cid: P3dChainId,
        is_experimental: bool,
        seed_aa: &[Residue],
        query_residues: &[Residue],
    ) -> Option<(ProjectedSeedRankKey, Vec<pvault_core::types::State3Di>)> {
        let proj = pvault_core::types::FrameProjection::<
            pvault_core::types::ModelAtom,
            pvault_core::types::Construct,
        >::build(seed_aa, query_residues);
        let aligned_pairs = proj.aligned_pair_count();
        if aligned_pairs == 0 || (aligned_pairs * 100) / query_residues.len() < 70 {
            return None;
        }
        let mut matches_1d = 0usize;
        for (q_idx, &q_aa) in query_residues.iter().enumerate() {
            if let Some(atom_pos) = proj.project_back_raw_0based(q_idx)
                && seed_aa[atom_pos.as_usize()] == q_aa
            {
                matches_1d += 1;
            }
        }
        if (matches_1d * 100) / aligned_pairs < 50 {
            return None;
        }
        let seed_3di = p3d.unpack_chain_3di(cid).ok()?;
        if seed_3di.len() != seed_aa.len() {
            return None;
        }
        let projected: Vec<pvault_core::types::State3Di> = (0..query_residues.len())
            .map(|q_idx| {
                proj.project_back_raw_0based(q_idx)
                    .map_or(pvault_core::types::State3Di::Unknown, |ap| {
                        seed_3di[ap.as_usize()]
                    })
            })
            .collect();
        Some((
            ProjectedSeedRankKey {
                matches_1d,
                aligned_pairs,
                is_experimental,
                inv_chain_id: core::cmp::Reverse(cid.get()),
            },
            projected,
        ))
    }
}

/// Domain seed for fallback `search_3di_homologs` template resolution.
enum ColabFoldTemplateSearchSeed {
    /// Homology-gated, frame-projected `State3Di` profile guaranteed `len() == query_residues.len()`.
    StructuralProfile(ProjectedQuery3DiSeed),
    /// No homologous `.p3d` chain passed the `>= 50%` 1D identity / `>= 70%` coverage gate; fallback uses `BySequenceOnly`.
    SequenceOnly,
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
    pub primary_bundles: Vec<SynthesizedMsaBundle>,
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
    pub subsampling: MsaSubsamplingMode,
    pub pass_mode: HomologSearchPassMode,
}

struct UniqueSeqCandidateBuffer<'a> {
    chains: &'a [pvault_core::types::RawP3dChainEntry],
    chain_soa: Option<&'a SoaStructure3dView<'a>>,
    source_filter: P3dSourceFilter,
    primary: Vec<P3dChainId>,
    seen_seq_keys: Vec<(u64, u16)>,
    overflow: Vec<P3dChainId>,
}

impl<'a> UniqueSeqCandidateBuffer<'a> {
    fn new(
        chains: &'a [pvault_core::types::RawP3dChainEntry],
        chain_soa: Option<&'a SoaStructure3dView<'a>>,
        source_filter: P3dSourceFilter,
        capacity: usize,
    ) -> Self {
        Self {
            chains,
            chain_soa,
            source_filter,
            primary: Vec::with_capacity(capacity),
            seen_seq_keys: Vec::with_capacity(capacity),
            overflow: Vec::new(),
        }
    }

    fn push(&mut self, cid: P3dChainId) {
        let c_idx = cid.get() as usize;
        if let Some(soa) = self.chain_soa
            && !self.source_filter.accepts(soa.source(c_idx))
        {
            return;
        }
        if self.primary.contains(&cid) || self.overflow.contains(&cid) {
            return;
        }
        if let Some(entry) = self.chains.get(c_idx) {
            let key = (entry.seq_hash64, entry.span_len);
            if self.seen_seq_keys.contains(&key) {
                self.overflow.push(cid);
                return;
            }
            self.seen_seq_keys.push(key);
        }
        self.primary.push(cid);
    }

    fn extend(&mut self, cids: impl IntoIterator<Item = P3dChainId>) {
        for cid in cids {
            self.push(cid);
        }
    }

    fn finalize(mut self, max_candidates: usize) -> Vec<P3dChainId> {
        for cid in self.overflow {
            if self.primary.len() >= max_candidates {
                break;
            }
            self.primary.push(cid);
        }
        self.primary.truncate(max_candidates);
        self.primary
    }
}

impl<S: VaultStorage> VaultService<S> {
    /// Synthesizes a complete `api.colabfold.com`-compatible `.tar.gz` bundle (`uniref.a3m`,
    /// optional `bfd.mgnify30.metaeuk30.smag30.a3m`, optional `pair.a3m`, `pdb70.m8`, and `alis_2302.sh`)
    /// for one or more FASTA query chains.
    pub fn synthesize_colabfold(
        &self,
        fasta_q: &str,
        mode: ColabFoldSearchMode,
        max_seqs: NonZeroU32,
        pairing_strategy: ParalogPairingStrategy,
    ) -> anyhow::Result<ColabFoldArchiveBundle> {
        self.synthesize_colabfold_with_subsampling(
            fasta_q,
            mode,
            max_seqs,
            pairing_strategy,
            MsaSubsamplingMode::default(),
        )
    }

    /// Synthesizes a `ColabFold` archive bundle with an explicit [`MsaSubsamplingMode`].
    pub fn synthesize_colabfold_with_subsampling(
        &self,
        fasta_q: &str,
        mode: ColabFoldSearchMode,
        max_seqs: NonZeroU32,
        pairing_strategy: ParalogPairingStrategy,
        subsampling: MsaSubsamplingMode,
    ) -> anyhow::Result<ColabFoldArchiveBundle> {
        let env_mode = if self.env_vaults.is_empty() || mode == ColabFoldSearchMode::PairedOnly {
            ColabFoldEnvMode::PrimaryOnly
        } else {
            ColabFoldEnvMode::IncludeEnvDb
        };
        self.synthesize_colabfold_with_options(
            fasta_q,
            ColabFoldSynthesisOptions {
                mode,
                env_mode,
                template_mode: ColabFoldTemplateMode::M8AndCif,
                max_seqs,
                pairing_strategy,
                subsampling,
                pass_mode: HomologSearchPassMode::TwoPassForced,
            },
        )
    }

    /// Synthesizes a `ColabFold` archive bundle with explicit [`ColabFoldSynthesisOptions`].
    pub fn synthesize_colabfold_with_options(
        &self,
        fasta_q: &str,
        opts: ColabFoldSynthesisOptions,
    ) -> anyhow::Result<ColabFoldArchiveBundle> {
        self.synthesize_colabfold_with_audit_context(fasta_q, opts)
            .map(|(bundle, _)| bundle)
    }

    /// Synthesizes a `ColabFold` archive bundle together with the intermediate
    /// [`ColabFoldAuditContext`] required for downstream construct viability auditing.
    pub fn synthesize_colabfold_with_audit_context(
        &self,
        fasta_q: &str,
        mut opts: ColabFoldSynthesisOptions,
    ) -> anyhow::Result<(ColabFoldArchiveBundle, ColabFoldAuditContext)> {
        let parsed_chains = parse_colabfold_fasta(fasta_q)?;
        let num_chains = parsed_chains.len();
        if opts.mode == ColabFoldSearchMode::PairedOnly {
            if num_chains < 2 {
                anyhow::bail!(
                    "PairedOnly mode requires at least 2 protein chains, got {num_chains}"
                );
            }
            opts.template_mode = ColabFoldTemplateMode::Disabled;
            opts.env_mode = ColabFoldEnvMode::PrimaryOnly;
        }
        let disjoint_q_ids = resolve_disjoint_colabfold_query_ids(&parsed_chains);
        let capped_max_seqs = NonZeroU32::new(opts.max_seqs.get().min(MAX_COLABFOLD_MSA_ROWS))
            .unwrap_or(NonZeroU32::MIN);

        let want_unpaired = matches!(
            opts.mode,
            ColabFoldSearchMode::UnpairedOnly | ColabFoldSearchMode::UnpairedAndPaired
        );
        let want_env = want_unpaired
            && opts.env_mode == ColabFoldEnvMode::IncludeEnvDb
            && !self.env_vaults.is_empty();

        let (primary_clusters, per_chain_seeds) = if want_unpaired {
            self.search_primary_chain_clusters_and_seeds(&parsed_chains, want_env, opts.pass_mode)?
        } else {
            (
                ChainClusterHitCsr::default(),
                ChainSeedCentroidCsr::default(),
            )
        };

        let (primary, env_artifacts) = self.synthesize_primary_and_env_artifacts(
            &parsed_chains,
            &disjoint_q_ids,
            &primary_clusters,
            &per_chain_seeds,
            opts,
            capped_max_seqs,
        )?;

        // Synthesize paired MSA strictly on the primary reader (`INV-PAIRING-PRIMARY-ONLY`)
        let paired_artifacts = self.synthesize_paired_a3m(&PairedSynthesisInput {
            parsed_chains: &parsed_chains,
            disjoint_q_ids: &disjoint_q_ids,
            primary_clusters: &primary_clusters,
            primary_bundles: &primary.primary_bundles,
            opts,
            capped_max_seqs,
        })?;

        let tarball_gz = Self::package_colabfold_tarball(
            opts.mode,
            &primary.tar_uniref_a3m,
            env_artifacts.as_ref().map(|e| e.tar_env_a3m.as_slice()),
            paired_artifacts.as_ref().map(|p| p.tar_pair_a3m.as_slice()),
            &primary.pdb70_m8,
            &primary.template_cifs,
        )?;

        self.demote_all_cold_payload_pages();

        let (pair_a3m, paired_msa) = match paired_artifacts {
            Some(p) => (Some(p.standalone_pair_a3m), Some(p.paired_msa)),
            None => (None, None),
        };
        let bundle = ColabFoldArchiveBundle {
            mode: opts.mode,
            num_chains,
            uniref_a3m: primary.standalone_uniref_a3m,
            env_a3m: env_artifacts.map(|e| e.standalone_env_a3m),
            pair_a3m,
            pdb70_m8: primary.pdb70_m8,
            template_cifs: primary.template_cifs,
            tarball_gz,
        };
        let audit_ctx = ColabFoldAuditContext {
            parsed_chains,
            primary_clusters,
            primary_bundles: primary.primary_bundles,
            per_chain_hits: primary.per_chain_hits,
            paired_msa,
        };
        Ok((bundle, audit_ctx))
    }

    fn synthesize_primary_and_env_artifacts(
        &self,
        parsed_chains: &[ParsedFastaChain],
        disjoint_q_ids: &[u32],
        primary_clusters: &ChainClusterHitCsr,
        per_chain_seeds: &ChainSeedCentroidCsr,
        opts: ColabFoldSynthesisOptions,
        capped_max_seqs: NonZeroU32,
    ) -> anyhow::Result<(PrimaryChainArtifacts, Option<EnvChainArtifacts>)> {
        let want_unpaired = matches!(
            opts.mode,
            ColabFoldSearchMode::UnpairedOnly | ColabFoldSearchMode::UnpairedAndPaired
        );
        let want_env = want_unpaired
            && opts.env_mode == ColabFoldEnvMode::IncludeEnvDb
            && !self.env_vaults.is_empty();
        let (primary_res, env_res) = if want_env {
            rayon::join(
                || {
                    self.expand_and_finalize_primary_chains(
                        parsed_chains,
                        disjoint_q_ids,
                        primary_clusters,
                        opts,
                        want_unpaired,
                        capped_max_seqs,
                    )
                },
                || {
                    self.synthesize_env_a3m(
                        parsed_chains,
                        disjoint_q_ids,
                        per_chain_seeds,
                        capped_max_seqs,
                        opts.subsampling,
                        opts.pass_mode,
                    )
                    .map(Some)
                },
            )
        } else {
            (
                self.expand_and_finalize_primary_chains(
                    parsed_chains,
                    disjoint_q_ids,
                    primary_clusters,
                    opts,
                    want_unpaired,
                    capped_max_seqs,
                ),
                Ok(None),
            )
        };
        Ok((primary_res?, env_res?))
    }

    pub(super) fn demote_all_cold_payload_pages(&self) {
        self.reader.storage().demote_cold_payload_pages();
        for env_reader in &self.env_vaults {
            env_reader.storage().demote_cold_payload_pages();
        }
        if let Some(ref p3d) = self.structure_vault {
            p3d.storage().demote_cold_payload_pages();
        }
    }

    pub(super) fn search_primary_chain_clusters_and_seeds(
        &self,
        parsed_chains: &[ParsedFastaChain],
        extract_seeds: bool,
        pass_mode: HomologSearchPassMode,
    ) -> anyhow::Result<(ChainClusterHitCsr, ChainSeedCentroidCsr)> {
        let mut clusters = ChainClusterHitCsr::with_chain_capacity(parsed_chains.len());
        let mut seeds = if extract_seeds {
            ChainSeedCentroidCsr::with_chain_capacity(parsed_chains.len())
        } else {
            ChainSeedCentroidCsr::default()
        };
        for chain in parsed_chains {
            let mut q_spec = MultiClusterMsaQuery::new(&chain.header, &chain.residues);
            q_spec.max_clusters = DEFAULT_MAX_CLUSTERS;
            q_spec.pass_mode = pass_mode;
            let matched = self.reader.search_chain_homologous_clusters(&q_spec)?;
            if extract_seeds {
                seeds.push_chain_seeds(self.reader.extract_seed_centroids(
                    &chain.residues,
                    &matched,
                    MAX_ENV_SEED_CENTROIDS,
                ));
            }
            clusters.push_chain_hits(matched);
        }
        Ok((clusters, seeds))
    }

    fn expand_and_finalize_primary_chains(
        &self,
        parsed_chains: &[ParsedFastaChain],
        disjoint_q_ids: &[u32],
        primary_clusters: &ChainClusterHitCsr,
        opts: ColabFoldSynthesisOptions,
        want_unpaired: bool,
        capped_max_seqs: NonZeroU32,
    ) -> anyhow::Result<PrimaryChainArtifacts> {
        let mut primary_bundles = Vec::with_capacity(if want_unpaired {
            parsed_chains.len()
        } else {
            0
        });
        if want_unpaired {
            for (chain_idx, chain) in parsed_chains.iter().enumerate() {
                let mut q_spec = MultiClusterMsaQuery::new(&chain.header, &chain.residues);
                q_spec.max_total_seqs = capped_max_seqs;
                q_spec.max_seqs_per_cluster = DEFAULT_MAX_SEQS_PER_CLUSTER;
                q_spec.max_clusters = DEFAULT_MAX_CLUSTERS;
                q_spec.subsampling = opts.subsampling;
                q_spec.pass_mode = opts.pass_mode;
                let matched = primary_clusters.hits_for_chain(chain_idx).to_vec();
                let bundle = self
                    .reader
                    .synthesize_query_msa_from_clusters(&q_spec, matched)?;
                primary_bundles.push(bundle);
            }
        }
        Ok(self.finalize_primary_chain_artifacts(
            parsed_chains,
            disjoint_q_ids,
            primary_bundles,
            want_unpaired,
            opts.template_mode,
        ))
    }

    fn finalize_primary_chain_artifacts(
        &self,
        parsed_chains: &[ParsedFastaChain],
        disjoint_q_ids: &[u32],
        primary_bundles: Vec<SynthesizedMsaBundle>,
        want_unpaired: bool,
        template_mode: ColabFoldTemplateMode,
    ) -> PrimaryChainArtifacts {
        let mut standalone_uniref_a3m = Vec::new();
        let mut tar_uniref_a3m = Vec::new();
        if want_unpaired {
            for (chain_idx, bundle) in primary_bundles.iter().enumerate() {
                let q_id = disjoint_q_ids.get(chain_idx).copied().unwrap_or_else(|| {
                    101u32.saturating_add(u32::try_from(chain_idx).unwrap_or(0))
                });
                let standalone_bytes =
                    bundle.to_wire_bytes(ColabFoldA3mWireFormat::StandaloneCardinalityA3m);
                standalone_uniref_a3m.extend_from_slice(&standalone_bytes);
                let tar_bytes = bundle.to_tar_nul_section_bytes(q_id);
                tar_uniref_a3m.extend_from_slice(&tar_bytes);
            }
        }

        let templates = self.synthesize_templates_for_chains(
            parsed_chains,
            disjoint_q_ids,
            &primary_bundles,
            want_unpaired,
            template_mode,
        );
        PrimaryChainArtifacts {
            standalone_uniref_a3m,
            tar_uniref_a3m,
            pdb70_m8: templates.pdb70_m8,
            template_cifs: templates.template_cifs,
            primary_bundles,
            per_chain_hits: templates.per_chain_hits,
        }
    }

    fn synthesize_templates_for_chains(
        &self,
        parsed_chains: &[ParsedFastaChain],
        disjoint_q_ids: &[u32],
        primary_bundles: &[SynthesizedMsaBundle],
        want_unpaired: bool,
        template_mode: ColabFoldTemplateMode,
    ) -> ChainTemplateArtifacts {
        let mut pdb70_m8 = Vec::new();
        let mut template_cifs: Vec<(String, Vec<u8>)> = Vec::new();
        if template_mode == ColabFoldTemplateMode::Disabled {
            return ChainTemplateArtifacts {
                pdb70_m8,
                template_cifs,
                per_chain_hits: ChainStructuralHitCsr::default(),
            };
        }

        let Some(ref p3d) = self.structure_vault else {
            if want_unpaired {
                for (idx, bundle) in primary_bundles.iter().enumerate() {
                    let q_id = disjoint_q_ids
                        .get(idx)
                        .copied()
                        .unwrap_or_else(|| 101u32.saturating_add(u32::try_from(idx).unwrap_or(0)));
                    pdb70_m8.extend_from_slice(&bundle.to_pdb70_m8_bytes_for_query_id(q_id));
                }
            }
            return ChainTemplateArtifacts {
                pdb70_m8,
                template_cifs,
                per_chain_hits: ChainStructuralHitCsr::default(),
            };
        };

        let mut per_chain_hits = ChainStructuralHitCsr::with_chain_capacity(parsed_chains.len());
        for (idx, chain) in parsed_chains.iter().enumerate() {
            let acc_hint = chain
                .header
                .split_ascii_whitespace()
                .next()
                .unwrap_or("query");
            let msa_bundle = if want_unpaired {
                primary_bundles.get(idx)
            } else {
                None
            };
            per_chain_hits.push_chain_hits(self.resolve_p3d_template_hits(
                p3d,
                acc_hint,
                &chain.residues,
                msa_bundle,
            ));
        }

        if parsed_chains.len() >= 2 {
            boost_shared_quaternary_template_hits(&mut per_chain_hits);
        }

        let mut bundle_state = ColabFoldTemplateBundleState::default();
        for idx in 0..parsed_chains.len() {
            let hits = per_chain_hits.hits_for_chain(idx);
            let q_id = disjoint_q_ids
                .get(idx)
                .copied()
                .unwrap_or_else(|| 101u32.saturating_add(u32::try_from(idx).unwrap_or(0)));
            let q_id_str = q_id.to_string();
            let emitted = Self::emit_p3d_templates_for_chain(
                p3d,
                &q_id_str,
                hits,
                template_mode,
                &mut pdb70_m8,
                &mut bundle_state,
            );
            if !emitted
                && want_unpaired
                && let Some(bundle) = primary_bundles.get(idx)
            {
                pdb70_m8.extend_from_slice(&bundle.to_pdb70_m8_bytes_for_query_id(q_id));
            }
        }

        if template_mode == ColabFoldTemplateMode::M8AndCif
            && !bundle_state.pending_cif_slices.is_empty()
        {
            template_cifs = coalesce_pending_cif_slices(&bundle_state.pending_cif_slices);
        }
        ChainTemplateArtifacts {
            pdb70_m8,
            template_cifs,
            per_chain_hits,
        }
    }

    fn synthesize_env_a3m(
        &self,
        parsed_chains: &[ParsedFastaChain],
        disjoint_q_ids: &[u32],
        per_chain_seeds: &ChainSeedCentroidCsr,
        capped_max_seqs: NonZeroU32,
        subsampling: MsaSubsamplingMode,
        pass_mode: HomologSearchPassMode,
    ) -> anyhow::Result<EnvChainArtifacts> {
        let max_env_rows = capped_max_seqs.get() as usize;
        let env_pass_mode = match pass_mode {
            HomologSearchPassMode::SinglePassFast => HomologSearchPassMode::SinglePassFast,
            HomologSearchPassMode::TwoPassAdaptive
            | HomologSearchPassMode::TwoPassForced
            | HomologSearchPassMode::ThreePassIterative => {
                HomologSearchPassMode::ThreePassIterative
            }
        };
        let mut standalone_env_a3m = Vec::new();
        let mut tar_env_a3m = Vec::new();
        for (chain_idx, chain) in parsed_chains.iter().enumerate() {
            let ext_seeds = per_chain_seeds.seeds_for_chain(chain_idx);
            let mut merged_bundle: Option<SynthesizedMsaBundle> = None;
            let mut seen_headers: HashSet<String> = HashSet::new();
            for env_reader in &self.env_vaults {
                let mut q_spec = MultiClusterMsaQuery::new(&chain.header, &chain.residues);
                q_spec.max_total_seqs = capped_max_seqs;
                q_spec.max_seqs_per_cluster = DEFAULT_MAX_SEQS_PER_CLUSTER;
                q_spec.max_clusters = DEFAULT_MAX_CLUSTERS;
                q_spec.subsampling = MsaSubsamplingMode::TopIdentity;
                q_spec.pass_mode = env_pass_mode;
                q_spec.external_seed_centroids = ext_seeds;
                let part = env_reader.synthesize_query_msa(&q_spec)?;
                match &mut merged_bundle {
                    None => {
                        for (_, hdr, _) in part.member_slab.iter_rows() {
                            seen_headers.insert(hdr.to_owned());
                        }
                        merged_bundle = Some(part);
                    }
                    Some(acc) => {
                        let mut extra_chunk = crate::reader::A3mChunkSlab::default();
                        for (span, hdr, seq) in part.member_slab.iter_rows() {
                            if acc.member_slab.len() + extra_chunk.rows.len() >= max_env_rows {
                                break;
                            }
                            if seen_headers.insert(hdr.to_owned()) {
                                let _ =
                                    extra_chunk.push_row_slices(span.seq_id, hdr.as_bytes(), seq);
                            }
                        }
                        acc.member_slab.extend_from_slab(
                            crate::reader::ExportedA3mSlab::from_single_chunk(extra_chunk),
                        );
                    }
                }
            }
            if let Some(mut bundle) = merged_bundle {
                bundle.member_slab.truncate_rows(max_env_rows);
                bundle.member_slab =
                    crate::reader::subsample_exported_a3m_slab(bundle.member_slab, subsampling);
                let q_id = disjoint_q_ids.get(chain_idx).copied().unwrap_or_else(|| {
                    101u32.saturating_add(u32::try_from(chain_idx).unwrap_or(0))
                });
                let standalone_bytes =
                    bundle.to_wire_bytes(ColabFoldA3mWireFormat::StandaloneCardinalityA3m);
                standalone_env_a3m.extend_from_slice(&standalone_bytes);
                let tar_bytes = bundle.to_tar_nul_section_bytes(q_id);
                tar_env_a3m.extend_from_slice(&tar_bytes);
            }
        }
        Ok(EnvChainArtifacts {
            standalone_env_a3m,
            tar_env_a3m,
        })
    }

    fn synthesize_paired_a3m(
        &self,
        input: &PairedSynthesisInput<'_>,
    ) -> anyhow::Result<Option<PairedChainArtifacts>> {
        let parsed_chains = input.parsed_chains;
        if parsed_chains.len() < 2
            || !matches!(
                input.opts.mode,
                ColabFoldSearchMode::PairedOnly | ColabFoldSearchMode::UnpairedAndPaired
            )
        {
            return Ok(None);
        }
        let borrowed_chains: Vec<ChainQuery<'_>> = parsed_chains
            .iter()
            .map(|c| ChainQuery {
                chain_id: c.chain_id,
                header: if c.raw_header.is_empty() {
                    &c.header
                } else {
                    &c.raw_header
                },
                residues: &c.residues,
            })
            .collect();
        let pair_spec = PairedMsaQuery {
            chains: &borrowed_chains,
            min_centroid_pct_id: Percentage::new(20).unwrap_or(Percentage::ZERO),
            max_clusters_per_chain: DEFAULT_MAX_CLUSTERS,
            max_paired_rows: input.capped_max_seqs,
            strategy: input.opts.pairing_strategy,
            header_format: MsaHeaderFormat::Accession,
            pass_mode: input.opts.pass_mode,
        };
        let n_primary = input.primary_clusters.num_chains();
        let hit_slices: Vec<&[TransitiveClusterHit]> = (0..parsed_chains.len().min(n_primary))
            .map(|idx| input.primary_clusters.hits_for_chain(idx))
            .collect();
        let precomputed_hits =
            (hit_slices.len() == parsed_chains.len()).then_some(hit_slices.as_slice());
        let pssm_refs: Vec<Option<&pvault_core::search::QueryPssmProfile>> = input
            .primary_bundles
            .iter()
            .map(|b| b.query_pssm.as_deref())
            .collect();
        let paired_msa = synthesize_paired_msa_with_precomputed(
            &self.reader,
            &pair_spec,
            precomputed_hits,
            &pssm_refs,
        )?;
        let standalone_pair_a3m =
            paired_msa.to_wire_bytes(ColabFoldA3mWireFormat::StandaloneCardinalityA3m);
        let tar_pair_a3m = paired_msa.to_tar_nul_sections_bytes(input.disjoint_q_ids);
        Ok(Some(PairedChainArtifacts {
            standalone_pair_a3m,
            tar_pair_a3m,
            paired_msa,
        }))
    }

    fn package_colabfold_tarball(
        mode: ColabFoldSearchMode,
        uniref_a3m: &[u8],
        env_a3m: Option<&[u8]>,
        pair_a3m: Option<&[u8]>,
        pdb70_m8: &[u8],
        template_cifs: &[(String, Vec<u8>)],
    ) -> anyhow::Result<Bytes> {
        let manifest_sh = b"#!/bin/sh\n# Synthesized by pvault ColabFold engine\n";
        if mode == ColabFoldSearchMode::PairedOnly {
            let tar_entries = [
                TarArchiveEntry {
                    filename: "pair.a3m",
                    payload: pair_a3m.unwrap_or(&[]),
                },
                TarArchiveEntry {
                    filename: "pair.sh",
                    payload: manifest_sh,
                },
            ];
            return build_colabfold_tar_gz(&tar_entries);
        }

        let mut tar_entries = Vec::with_capacity(5 + template_cifs.len());
        tar_entries.push(TarArchiveEntry {
            filename: "uniref.a3m",
            payload: uniref_a3m,
        });
        if let Some(e_bytes) = env_a3m {
            tar_entries.push(TarArchiveEntry {
                filename: "bfd.mgnify30.metaeuk30.smag30.a3m",
                payload: e_bytes,
            });
        }
        if let Some(p_bytes) = pair_a3m {
            tar_entries.push(TarArchiveEntry {
                filename: "pair.a3m",
                payload: p_bytes,
            });
        }
        tar_entries.push(TarArchiveEntry {
            filename: "pdb70.m8",
            payload: pdb70_m8,
        });
        for (cif_name, cif_bytes) in template_cifs {
            tar_entries.push(TarArchiveEntry {
                filename: cif_name,
                payload: cif_bytes,
            });
        }
        tar_entries.push(TarArchiveEntry {
            filename: "alis_2302.sh",
            payload: manifest_sh,
        });

        build_colabfold_tar_gz(&tar_entries)
    }

    /// Emits up to `MAX_COLABFOLD_M8_HITS_PER_CHAIN` 13-column `pdb70.m8` rows and up to `MAX_COLABFOLD_CIF_TEMPLATES_PER_CHAIN`
    /// distinct `<template_id>.cif` templates for a single query chain (`INV-CF-QUATERNARY-EXP-5`, `INV-CF-CIF-FULL-POLYMER-SEQ-1`).
    fn emit_p3d_templates_for_chain(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        hits: &[P3dStructuralSearchHitDto],
        template_mode: ColabFoldTemplateMode,
        pdb70_m8: &mut Vec<u8>,
        bundle_state: &mut ColabFoldTemplateBundleState,
    ) -> bool {
        if hits.is_empty() {
            return false;
        }
        let mut query_state = QueryChainTemplateEmitState {
            template_mode,
            query_chain_cif_templates: HashSet::with_capacity(
                MAX_COLABFOLD_CIF_TEMPLATES_PER_CHAIN,
            ),
            m8_text: String::new(),
            bundle: bundle_state,
        };
        let mut emitted_any = false;
        for hit in hits {
            if Self::emit_p3d_template_hit(p3d, q_id, hit, &mut query_state) {
                emitted_any = true;
            }
        }
        if emitted_any {
            pdb70_m8.extend_from_slice(query_state.m8_text.as_bytes());
        }
        emitted_any
    }

    fn collect_direct_p3d_template_candidates(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        query_residues: &[Residue],
        msa_bundle: Option<&SynthesizedMsaBundle>,
        source_filter: P3dSourceFilter,
        max_direct_candidates: usize,
    ) -> Vec<P3dChainId> {
        let p3d_view = p3d.index_view();
        let soa = p3d_view.soa_3d();
        let mut buf = UniqueSeqCandidateBuffer::new(
            p3d_view.chains(),
            Some(&soa),
            source_filter,
            max_direct_candidates,
        );
        let query_len_u16 = u16::try_from(query_residues.len()).unwrap_or(u16::MAX);
        let min_template_len = (query_len_u16 / 5).max(1);

        buf.extend(
            p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
                query_residues,
            ))),
        );
        let q_min_len = if q_id.contains('/') {
            query_len_u16
        } else {
            min_template_len
        };
        buf.extend(p3d.resolve_matching_chain_ids_for_accession(q_id, q_min_len));
        buf.extend(p3d.query_1d_syncmer_candidates(
            query_residues,
            source_filter,
            max_direct_candidates,
        ));

        if let Some(bundle) = msa_bundle {
            let view = self.reader.index_view();
            for c_hit in &bundle.matched_clusters {
                if buf.primary.len() >= max_direct_candidates {
                    break;
                }
                if let Ok(c_acc) = self.reader.metadata().get_accession(c_hit.centroid_seq_id) {
                    let c_len = if c_acc.contains('/') {
                        view.cluster_centroid_len(c_hit.cluster_id)
                            .unwrap_or(query_len_u16)
                    } else {
                        min_template_len
                    };
                    buf.extend(p3d.resolve_matching_chain_ids_for_accession(&c_acc, c_len));
                }
            }
            let mut ungapped_member: Vec<Residue> = Vec::with_capacity(query_residues.len());
            for (_, hdr, seq) in bundle
                .member_slab
                .iter_rows()
                .take(MAX_DIRECT_MEMBER_TEMPLATE_PROBES)
            {
                if buf.primary.len() >= max_direct_candidates {
                    break;
                }
                let row_min_len = if hdr.contains('/') {
                    query_len_u16
                } else {
                    min_template_len
                };
                let matched_by_acc = p3d.resolve_matching_chain_ids_for_accession(hdr, row_min_len);
                if !matched_by_acc.is_empty() {
                    buf.extend(matched_by_acc);
                    continue;
                }
                ungapped_member.clear();
                for &b in seq {
                    if b.is_ascii_alphabetic()
                        && let Some(r) = Residue::from_ascii(b.to_ascii_uppercase())
                    {
                        ungapped_member.push(r);
                    }
                }
                if !ungapped_member.is_empty() {
                    buf.extend(
                        p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
                            &ungapped_member,
                        ))),
                    );
                }
            }
        }
        buf.finalize(max_direct_candidates)
    }

    fn dedup_template_hits_by_sequence(
        chains: &[pvault_core::types::RawP3dChainEntry],
        candidates: Vec<P3dStructuralSearchHitDto>,
        max_templates: usize,
    ) -> Vec<P3dStructuralSearchHitDto> {
        let mut primary: Vec<P3dStructuralSearchHitDto> = Vec::with_capacity(max_templates);
        let mut seen_seq_keys: Vec<(u64, u16)> = Vec::with_capacity(max_templates);
        let mut seen_template_ids: Vec<String> = Vec::with_capacity(max_templates);
        let mut overflow: Vec<P3dStructuralSearchHitDto> = Vec::new();

        for hit in candidates {
            if primary.iter().any(|h| h.chain_id == hit.chain_id)
                || overflow.iter().any(|h| h.chain_id == hit.chain_id)
            {
                continue;
            }
            let raw_id_src = if hit.accession.is_empty() {
                hit.secondary_accession.as_deref().unwrap_or("")
            } else {
                hit.accession.as_str()
            };
            let template_id = normalize_colabfold_template_id(raw_id_src, hit.chain_id);
            if seen_template_ids.contains(&template_id) {
                continue;
            }
            if let Some(entry) = chains.get(hit.chain_id as usize) {
                let key = (entry.seq_hash64, entry.span_len);
                if seen_seq_keys.contains(&key) {
                    overflow.push(hit);
                    continue;
                }
                seen_seq_keys.push(key);
            }
            seen_template_ids.push(template_id);
            primary.push(hit);
            if primary.len() >= max_templates {
                return primary;
            }
        }
        for hit in overflow {
            if primary.len() >= max_templates {
                break;
            }
            primary.push(hit);
        }
        primary
    }

    fn rank_and_filter_template_candidates(
        mut candidates: Vec<P3dStructuralSearchHitDto>,
    ) -> Vec<P3dStructuralSearchHitDto> {
        if candidates.len() <= 1 {
            return candidates;
        }
        let has_good_cov = candidates.iter().any(|h| h.cov_query >= 30);
        if has_good_cov {
            let count_ge_30 = candidates.iter().filter(|h| h.cov_query >= 30).count();
            if count_ge_30 >= 2 {
                candidates.retain(|h| h.cov_query >= 30);
            }
        }
        candidates.sort_by(|a, b| {
            let sa = template_hit_composite_score(a);
            let sb = template_hit_composite_score(b);
            sb.total_cmp(&sa)
                .then_with(|| b.alignment_score.cmp(&a.alignment_score))
                .then_with(|| a.chain_id.cmp(&b.chain_id))
        });
        candidates
    }

    fn resolve_query_3di_seed(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        query_residues: &[Residue],
        msa_bundle: Option<&SynthesizedMsaBundle>,
        direct_cids: &[P3dChainId],
    ) -> ColabFoldTemplateSearchSeed {
        let query_len_u16 = u16::try_from(query_residues.len()).unwrap_or(u16::MAX);
        let min_seed_len = ((query_len_u16.saturating_mul(7)) / 10).max(1);
        let mut candidate_cids: Vec<P3dChainId> = Vec::with_capacity(direct_cids.len() + 32);
        candidate_cids.extend_from_slice(direct_cids);
        candidate_cids.extend(
            p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
                query_residues,
            ))),
        );
        candidate_cids.extend(p3d.resolve_matching_chain_ids_for_accession(q_id, min_seed_len));
        if let Some(bundle) = msa_bundle {
            for c_hit in bundle.matched_clusters.iter().take(16) {
                if let Ok(c_acc) = self.reader.metadata().get_accession(c_hit.centroid_seq_id) {
                    candidate_cids
                        .extend(p3d.resolve_matching_chain_ids_for_accession(&c_acc, min_seed_len));
                }
            }
        }
        match ProjectedQuery3DiSeed::select_best(p3d, query_residues, candidate_cids) {
            Some(seed) => ColabFoldTemplateSearchSeed::StructuralProfile(seed),
            None => ColabFoldTemplateSearchSeed::SequenceOnly,
        }
    }

    pub(super) fn resolve_p3d_template_hits(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        query_residues: &[Residue],
        msa_bundle: Option<&SynthesizedMsaBundle>,
    ) -> Vec<P3dStructuralSearchHitDto> {
        let source_filter = p3d.default_template_source_filter();
        let hits = self.resolve_p3d_template_hits_with_filter(
            p3d,
            q_id,
            query_residues,
            msa_bundle,
            source_filter,
        );
        if hits.is_empty()
            && source_filter == P3dSourceFilter::ExperimentalOnly
            && p3d.index_view().chains().len() < 1024
        {
            return self.resolve_p3d_template_hits_with_filter(
                p3d,
                q_id,
                query_residues,
                msa_bundle,
                P3dSourceFilter::AllSources,
            );
        }
        hits
    }

    fn resolve_p3d_template_hits_with_filter(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        query_residues: &[Residue],
        msa_bundle: Option<&SynthesizedMsaBundle>,
        source_filter: P3dSourceFilter,
    ) -> Vec<P3dStructuralSearchHitDto> {
        let max_templates = MAX_COLABFOLD_M8_HITS_PER_CHAIN as usize;
        let direct_cids = self.collect_direct_p3d_template_candidates(
            p3d,
            q_id,
            query_residues,
            msa_bundle,
            source_filter,
            max_templates,
        );
        let search_seed =
            self.resolve_query_3di_seed(p3d, q_id, query_residues, msa_bundle, &direct_cids);
        let seed_3di_slice = match search_seed {
            ColabFoldTemplateSearchSeed::StructuralProfile(ref states_3di) => {
                Some(states_3di.as_slice())
            }
            ColabFoldTemplateSearchSeed::SequenceOnly => None,
        };
        let mut candidates = p3d.evaluate_direct_template_candidates_with_3di(
            query_residues,
            seed_3di_slice,
            &direct_cids,
        );

        if candidates.len() < max_templates {
            let limit = NonZeroU32::new(MAX_COLABFOLD_M8_HITS_PER_CHAIN.saturating_mul(2))
                .unwrap_or(NonZeroU32::MIN);
            let query_input = match search_seed {
                ColabFoldTemplateSearchSeed::StructuralProfile(ref states_3di) => {
                    P3dStructuralQueryInput::BySequenceAnd3Di {
                        residues: query_residues,
                        states_3di: states_3di.as_slice(),
                        query_frame: None,
                    }
                }
                ColabFoldTemplateSearchSeed::SequenceOnly => {
                    P3dStructuralQueryInput::BySequenceOnly {
                        residues: query_residues,
                    }
                }
            };
            if let Ok(extra_hits) =
                p3d.search_3di_homologs_with_filter(query_input, 0, limit, source_filter)
            {
                candidates.extend(extra_hits);
            }
        }
        candidates.retain(|h| {
            h.cov_query >= 20 && (h.pct_id_1d >= 15 || h.pct_id_3di >= 25 || h.bit_score >= 25.0)
        });
        let ranked = Self::rank_and_filter_template_candidates(candidates);
        let view = p3d.index_view();
        Self::dedup_template_hits_by_sequence(view.chains(), ranked, max_templates)
    }

    pub fn resolve_audit_p3d_novelty_hits(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        query_residues: &[Residue],
        matched_clusters: &[TransitiveClusterHit],
        is_multimer: bool,
    ) -> Vec<P3dStructuralSearchHitDto> {
        let source_filter = p3d.default_template_source_filter();
        let hits = self.resolve_audit_p3d_novelty_hits_with_filter(
            p3d,
            q_id,
            query_residues,
            matched_clusters,
            is_multimer,
            source_filter,
        );
        if hits.is_empty()
            && source_filter == P3dSourceFilter::ExperimentalOnly
            && p3d.index_view().chains().len() < 1024
        {
            return self.resolve_audit_p3d_novelty_hits_with_filter(
                p3d,
                q_id,
                query_residues,
                matched_clusters,
                is_multimer,
                P3dSourceFilter::AllSources,
            );
        }
        hits
    }

    fn resolve_audit_p3d_novelty_hits_with_filter(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        query_residues: &[Residue],
        matched_clusters: &[TransitiveClusterHit],
        is_multimer: bool,
        source_filter: P3dSourceFilter,
    ) -> Vec<P3dStructuralSearchHitDto> {
        let max_templates: usize = if is_multimer { 16 } else { 8 };
        let direct_cids = self.collect_audit_direct_p3d_candidates(
            p3d,
            q_id,
            query_residues,
            matched_clusters,
            source_filter,
            max_templates,
        );
        let want_fallback_scan =
            is_multimer || p3d.companion_p1d().index_view().syncmer_index().is_none();
        if direct_cids.is_empty() && !want_fallback_scan {
            return Vec::new();
        }
        let mut candidates =
            p3d.evaluate_direct_template_candidates_with_3di(query_residues, None, &direct_cids);
        candidates.retain(|h| {
            h.cov_query >= 20 && (h.pct_id_1d >= 15 || h.pct_id_3di >= 25 || h.bit_score >= 25.0)
        });
        if candidates.is_empty() && want_fallback_scan {
            let mut search_seed =
                self.resolve_query_3di_seed(p3d, q_id, query_residues, None, &direct_cids);
            if matches!(search_seed, ColabFoldTemplateSearchSeed::SequenceOnly) {
                search_seed = self.resolve_audit_3di_seed_from_clusters(
                    p3d,
                    query_residues,
                    matched_clusters,
                );
            }
            if let ColabFoldTemplateSearchSeed::StructuralProfile(ref states_3di) = search_seed
                && !direct_cids.is_empty()
            {
                candidates = p3d.evaluate_direct_template_candidates_with_3di(
                    query_residues,
                    Some(states_3di.as_slice()),
                    &direct_cids,
                );
                candidates.retain(|h| {
                    h.cov_query >= 20
                        && (h.pct_id_1d >= 15 || h.pct_id_3di >= 25 || h.bit_score >= 25.0)
                });
            }
            if candidates.is_empty() {
                let limit = NonZeroU32::new(8).unwrap_or(NonZeroU32::MIN);
                let query_input = match search_seed {
                    ColabFoldTemplateSearchSeed::StructuralProfile(ref states_3di) => {
                        P3dStructuralQueryInput::BySequenceAnd3Di {
                            residues: query_residues,
                            states_3di: states_3di.as_slice(),
                            query_frame: None,
                        }
                    }
                    ColabFoldTemplateSearchSeed::SequenceOnly => {
                        P3dStructuralQueryInput::BySequenceOnly {
                            residues: query_residues,
                        }
                    }
                };
                if let Ok(mut extra_hits) =
                    p3d.search_3di_homologs_with_filter(query_input, 0, limit, source_filter)
                {
                    extra_hits.retain(|h| {
                        h.cov_query >= 20
                            && (h.pct_id_1d >= 15 || h.pct_id_3di >= 25 || h.bit_score >= 25.0)
                    });
                    candidates.extend(extra_hits);
                }
            }
        }
        let ranked = Self::rank_and_filter_template_candidates(candidates);
        let view = p3d.index_view();
        Self::dedup_template_hits_by_sequence(view.chains(), ranked, max_templates)
    }

    fn resolve_audit_3di_seed_from_clusters(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        query_residues: &[Residue],
        matched_clusters: &[TransitiveClusterHit],
    ) -> ColabFoldTemplateSearchSeed {
        let view = self.reader.index_view();
        let mut candidate_cids: Vec<P3dChainId> = Vec::with_capacity(8);
        for c_hit in matched_clusters.iter().take(4) {
            if let Some(p3d_entry) = self.resolve_p3d_chain_for_seq(c_hit.centroid_seq_id) {
                candidate_cids.push(p3d_entry.chain_id);
                if candidate_cids.len() >= 8 {
                    break;
                }
            }
            for raw_sid in view.cluster_seq_id_range(c_hit.cluster_id).take(4) {
                if let Some(sid) = pvault_core::types::SeqId::new(raw_sid)
                    && let Some(p3d_entry) = self.resolve_p3d_chain_for_seq(sid)
                {
                    candidate_cids.push(p3d_entry.chain_id);
                    if candidate_cids.len() >= 8 {
                        break;
                    }
                }
            }
            if candidate_cids.len() >= 8 {
                break;
            }
        }
        match ProjectedQuery3DiSeed::select_best(p3d, query_residues, candidate_cids) {
            Some(seed) => ColabFoldTemplateSearchSeed::StructuralProfile(seed),
            None => ColabFoldTemplateSearchSeed::SequenceOnly,
        }
    }

    fn collect_audit_direct_p3d_candidates(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        query_residues: &[Residue],
        matched_clusters: &[TransitiveClusterHit],
        source_filter: P3dSourceFilter,
        max_direct_candidates: usize,
    ) -> Vec<P3dChainId> {
        let p3d_view = p3d.index_view();
        let soa = p3d_view.soa_3d();
        let mut buf = UniqueSeqCandidateBuffer::new(
            p3d_view.chains(),
            Some(&soa),
            source_filter,
            max_direct_candidates,
        );
        let query_len_u16 = u16::try_from(query_residues.len()).unwrap_or(u16::MAX);
        let min_template_len = (query_len_u16 / 5).max(1);
        buf.extend(
            p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
                query_residues,
            ))),
        );
        let q_min_len = if q_id.contains('/') {
            query_len_u16
        } else {
            min_template_len
        };
        buf.extend(p3d.resolve_matching_chain_ids_for_accession(q_id, q_min_len));
        buf.extend(p3d.query_1d_syncmer_candidates(
            query_residues,
            source_filter,
            max_direct_candidates,
        ));
        let view = self.reader.index_view();
        for (idx, c_hit) in matched_clusters.iter().take(8).enumerate() {
            if buf.primary.len() >= max_direct_candidates {
                break;
            }
            if let Some(p3d_entry) = self.resolve_p3d_chain_for_seq(c_hit.centroid_seq_id) {
                buf.extend(core::iter::once(p3d_entry.chain_id));
            }
            if idx < 4 {
                for raw_sid in view.cluster_seq_id_range(c_hit.cluster_id).take(32) {
                    if let Some(sid) = pvault_core::types::SeqId::new(raw_sid)
                        && let Some(p3d_entry) = self.resolve_p3d_chain_for_seq(sid)
                    {
                        buf.extend(core::iter::once(p3d_entry.chain_id));
                    }
                }
            }
            if let Ok(c_acc) = self.reader.metadata().get_accession(c_hit.centroid_seq_id) {
                let c_len = if c_acc.contains('/') {
                    view.cluster_centroid_len(c_hit.cluster_id)
                        .unwrap_or(query_len_u16)
                } else {
                    min_template_len
                };
                buf.extend(p3d.resolve_matching_chain_ids_for_accession(&c_acc, c_len));
            }
        }
        buf.finalize(max_direct_candidates)
    }

    fn emit_p3d_template_hit(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        hit: &P3dStructuralSearchHitDto,
        state: &mut QueryChainTemplateEmitState<'_>,
    ) -> bool {
        let Some(cid) = P3dChainId::new(hit.chain_id) else {
            return false;
        };
        let Some(&chain_entry) = p3d.index_view().chains().get(hit.chain_id as usize) else {
            return false;
        };
        if chain_entry.span_len == 0 {
            return false;
        }
        let raw_id_src = hit_raw_accession_source(hit);
        let (template_id, pdb_chain_id) =
            split_colabfold_template_and_chain(raw_id_src, hit.chain_id);

        if let Some(&bound_cid) = state
            .bundle
            .bound_subjects
            .get(&(template_id.clone(), pdb_chain_id.clone()))
            && bound_cid != cid
        {
            return false;
        }

        let t_start = hit
            .target_span
            .start_1based()
            .clamp(1, chain_entry.span_len);
        let t_end = hit
            .target_span
            .end_1based()
            .clamp(t_start, chain_entry.span_len);

        let want_cif = state.template_mode == ColabFoldTemplateMode::M8AndCif
            && (state.bundle.admitted_cif_templates.contains(&template_id)
                || state.query_chain_cif_templates.len() < MAX_COLABFOLD_CIF_TEMPLATES_PER_CHAIN);
        if want_cif {
            if !state.bundle.record_cif_hit(
                p3d,
                CifHitRecordSpec {
                    cid,
                    span_start_0based: chain_entry.span_start,
                    template_id: &template_id,
                    pdb_chain_id: &pdb_chain_id,
                    accession: &hit.accession,
                    description: &hit.description,
                    active_start: usize::from(t_start - 1),
                    active_end: usize::from(t_end),
                },
            ) {
                return false;
            }
            state.query_chain_cif_templates.insert(template_id.clone());
        } else if state.template_mode == ColabFoldTemplateMode::M8AndCif {
            state.bundle.deferred_cif_hits.push(DeferredCifHit {
                cid,
                span_start_0based: chain_entry.span_start,
                template_id: template_id.clone(),
                pdb_chain_id: pdb_chain_id.clone(),
                accession: hit.accession.clone(),
                description: hit.description.clone(),
                active_start: usize::from(t_start - 1),
                active_end: usize::from(t_end),
            });
        }
        state
            .bundle
            .bound_subjects
            .entry((template_id.clone(), pdb_chain_id.clone()))
            .or_insert(cid);

        if hit.aln_len == 0 || hit.cigar.is_empty() {
            return false;
        }
        let aln_len = hit.aln_len;
        let fident = f64::from(hit.matches_1d) / f64::from(aln_len);
        let mismatches = hit.mismatches_1d;
        let gap_opens = hit.gap_opens;
        let q_start = hit.query_span.start_1based();
        let q_end = hit.query_span.end_1based();

        let _ = writeln!(
            state.m8_text,
            "{q_id}\t{template_id}_{pdb_chain_id}\t{fident:.3}\t{aln_len}\t{mismatches}\t{gap_opens}\t{q_start}\t{q_end}\t{t_start}\t{t_end}\t{:.2e}\t{:.1}\t{}",
            hit.e_value, hit.bit_score, hit.cigar
        );
        true
    }
}

struct QueryChainTemplateEmitState<'a> {
    template_mode: ColabFoldTemplateMode,
    query_chain_cif_templates: HashSet<String>,
    m8_text: String,
    bundle: &'a mut ColabFoldTemplateBundleState,
}

#[derive(Copy, Clone)]
struct CifHitRecordSpec<'a> {
    cid: P3dChainId,
    span_start_0based: u16,
    template_id: &'a str,
    pdb_chain_id: &'a str,
    accession: &'a str,
    description: &'a str,
    active_start: usize,
    active_end: usize,
}

struct DeferredCifHit {
    cid: P3dChainId,
    span_start_0based: u16,
    template_id: String,
    pdb_chain_id: String,
    accession: String,
    description: String,
    active_start: usize,
    active_end: usize,
}

#[derive(Default)]
struct ColabFoldTemplateBundleState {
    bound_subjects: std::collections::HashMap<(String, String), P3dChainId>,
    admitted_cif_templates: HashSet<String>,
    pending_cif_slices: Vec<PendingMmcifChainSlice>,
    deferred_cif_hits: Vec<DeferredCifHit>,
}

impl ColabFoldTemplateBundleState {
    fn record_cif_hit(
        &mut self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        spec: CifHitRecordSpec<'_>,
    ) -> bool {
        if let Some(existing) = self
            .pending_cif_slices
            .iter_mut()
            .find(|s| s.template_id == spec.template_id && s.pdb_chain_id == spec.pdb_chain_id)
        {
            if existing.chain_id != spec.cid {
                return false;
            }
            let clamped_end = spec.active_end.min(existing.residues.len());
            let clamped_start = spec.active_start.min(clamped_end);
            if clamped_start < clamped_end {
                existing.active_ranges.push(clamped_start..clamped_end);
            }
            return true;
        }

        let Ok((full_frame, mean_quality_q, src)) = p3d.load_state0_frame(spec.cid) else {
            return false;
        };
        let full_len = full_frame.len();
        if full_len == 0 {
            return false;
        }
        let full_res = p3d
            .unpack_chain_residues(spec.cid)
            .ok()
            .filter(|v| v.len() == full_len)
            .unwrap_or_else(|| vec![Residue::A; full_len]);
        let clamped_end = spec.active_end.min(full_len);
        let clamped_start = spec.active_start.min(clamped_end);
        if clamped_start >= clamped_end {
            return false;
        }
        let (mean_plddt, mean_b_factor) = decode_modality_scalar_quality(src, mean_quality_q);
        let newly_admitted = self
            .admitted_cif_templates
            .insert(spec.template_id.to_owned());
        let mut active_ranges = Vec::with_capacity(2);
        active_ranges.push(clamped_start..clamped_end);
        self.pending_cif_slices.push(PendingMmcifChainSlice {
            template_id: spec.template_id.to_owned(),
            pdb_chain_id: spec.pdb_chain_id.to_owned(),
            chain_id: spec.cid,
            accession: spec.accession.to_owned(),
            description: spec.description.to_owned(),
            residues: full_res,
            frame: full_frame,
            span_start_1based: spec.span_start_0based.saturating_add(1),
            is_experimental: src.is_experimental(),
            mean_plddt,
            mean_b_factor,
            active_ranges,
        });
        if newly_admitted {
            self.replay_deferred_for_template(p3d, spec.template_id);
        }
        true
    }

    fn replay_deferred_for_template(
        &mut self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        template_id: &str,
    ) {
        let mut remaining = Vec::with_capacity(self.deferred_cif_hits.len());
        let mut matching = Vec::new();
        for item in core::mem::take(&mut self.deferred_cif_hits) {
            if item.template_id == template_id {
                matching.push(item);
            } else {
                remaining.push(item);
            }
        }
        self.deferred_cif_hits = remaining;
        for d in matching {
            let _ = self.record_cif_hit(
                p3d,
                CifHitRecordSpec {
                    cid: d.cid,
                    span_start_0based: d.span_start_0based,
                    template_id: &d.template_id,
                    pdb_chain_id: &d.pdb_chain_id,
                    accession: &d.accession,
                    description: &d.description,
                    active_start: d.active_start,
                    active_end: d.active_end,
                },
            );
        }
    }
}

struct PendingMmcifChainSlice {
    template_id: String,
    pdb_chain_id: String,
    chain_id: P3dChainId,
    accession: String,
    description: String,
    residues: Vec<Residue>,
    frame: AnchoredTorsionFrame,
    span_start_1based: u16,
    is_experimental: bool,
    mean_plddt: Option<u8>,
    mean_b_factor: Option<f32>,
    active_ranges: Vec<core::ops::Range<usize>>,
}

#[must_use]
pub fn extract_bracket_tag(text: &str, key_eq: &str) -> Option<String> {
    let bracket_key = format!("[{key_eq}");
    let start = text.find(&bracket_key)? + bracket_key.len();
    let rest = &text[start..];
    let end = rest.find(']')?;
    let val = rest[..end].trim();
    (!val.is_empty()).then(|| val.to_owned())
}

#[must_use]
pub fn hit_raw_accession_source(hit: &P3dStructuralSearchHitDto) -> &str {
    if hit.accession.is_empty() {
        hit.secondary_accession.as_deref().unwrap_or("")
    } else {
        hit.accession.as_str()
    }
}

fn template_hit_composite_score(h: &P3dStructuralSearchHitDto) -> f32 {
    let cov_factor = (f32::from(h.cov_query.max(20)) / 100.0).clamp(0.2, 1.0);
    let is_exp = StructureSource::is_experimental_label(&h.source);
    let quality_bonus = if (!is_exp && h.mean_plddt.is_some_and(|p| p >= 70))
        || (is_exp
            && (h.resolution_angstroms.is_some_and(|r| r <= 2.5)
                || (h.resolution_angstroms.is_none()
                    && h.mean_b_factor.is_some_and(|b| b <= 40.0))))
    {
        1.05
    } else {
        1.0
    };
    let bit_term = (h.bit_score.max(0.0) / 250.0).min(1.5);
    (h.tm_score.max(0.05) * 2.0 + bit_term) * cov_factor * quality_bonus
}

/// Identifies 4-character experimental PDB stems (`template_id.len() == 4`) that appear across `>= 2` query chains
/// in a multimer request and boosts their composite ranking score (`1.35x`) so shared quaternary complexes float
/// to the top of each participating chain's template list (`INV-CF-QUATERNARY-EXP-5`).
pub fn boost_shared_quaternary_template_hits(per_chain_hits: &mut ChainStructuralHitCsr) {
    let num_chains = per_chain_hits.num_chains();
    let mut stem_chain_mask: std::collections::HashMap<String, (u64, HashSet<String>)> =
        std::collections::HashMap::new();
    for chain_idx in 0..num_chains {
        let bit = 1u64 << (chain_idx.min(63));
        for hit in per_chain_hits.hits_for_chain(chain_idx) {
            let (stem, pdb_chain) =
                split_colabfold_template_and_chain(hit_raw_accession_source(hit), hit.chain_id);
            if stem.len() == 4 {
                let entry = stem_chain_mask
                    .entry(stem)
                    .or_insert_with(|| (0, HashSet::new()));
                entry.0 |= bit;
                entry.1.insert(pdb_chain);
            }
        }
    }
    let shared_stems: HashSet<String> = stem_chain_mask
        .into_iter()
        .filter_map(|(stem, (mask, chains))| {
            (mask.count_ones() >= 2 && chains.len() >= 2).then_some(stem)
        })
        .collect();
    if shared_stems.is_empty() {
        return;
    }

    for chain_idx in 0..num_chains {
        per_chain_hits
            .hits_for_chain_mut(chain_idx)
            .sort_by(|a, b| {
                let stem_a =
                    normalize_colabfold_template_id(hit_raw_accession_source(a), a.chain_id);
                let stem_b =
                    normalize_colabfold_template_id(hit_raw_accession_source(b), b.chain_id);
                let mult_a = if shared_stems.contains(&stem_a) {
                    1.35
                } else {
                    1.0
                };
                let mult_b = if shared_stems.contains(&stem_b) {
                    1.35
                } else {
                    1.0
                };
                let sa = template_hit_composite_score(a) * mult_a;
                let sb = template_hit_composite_score(b) * mult_b;
                sb.total_cmp(&sa)
                    .then_with(|| b.alignment_score.cmp(&a.alignment_score))
                    .then_with(|| a.chain_id.cmp(&b.chain_id))
            });
    }
}

/// Coalesces `.cif` chain entries sharing a `template_id` across query chains into a single
/// multi-chain `<template_id>.cif` via [`format_multichain_mmcif_template`] (`INV-CF-QUATERNARY-EXP-5`, `INV-CF-CIF-FULL-POLYMER-SEQ-1`).
fn coalesce_pending_cif_slices(slices: &[PendingMmcifChainSlice]) -> Vec<(String, Vec<u8>)> {
    let mut ordered_template_ids: Vec<&str> = Vec::new();
    for s in slices {
        if !ordered_template_ids.contains(&s.template_id.as_str()) {
            ordered_template_ids.push(s.template_id.as_str());
        }
    }

    let mut out = Vec::with_capacity(ordered_template_ids.len());
    for tid in ordered_template_ids {
        let mut chain_specs: Vec<MmcifChainSliceSpec<'_>> = Vec::new();
        for s in slices.iter().filter(|s| s.template_id == tid) {
            if chain_specs.iter().any(|c| c.chain_id == s.pdb_chain_id) {
                continue;
            }
            chain_specs.push(MmcifChainSliceSpec {
                chain_id: &s.pdb_chain_id,
                accession: &s.accession,
                description: &s.description,
                residues: &s.residues,
                frame: &s.frame,
                span_start_1based: s.span_start_1based,
                temp_factors: ExportTempFactorTrack::from_frame_and_scalars(
                    &s.frame,
                    s.is_experimental,
                    s.mean_plddt,
                    s.mean_b_factor,
                ),
                active_ranges: &s.active_ranges,
            });
        }
        if chain_specs.is_empty() {
            continue;
        }
        chain_specs.sort_by(|a, b| a.chain_id.cmp(b.chain_id));
        if let Ok(cif_str) = format_multichain_mmcif_template(tid, &chain_specs) {
            out.push((format!("{tid}.cif"), cif_str.into_bytes()));
        }
    }
    out
}

/// Normalizes a `.p3d` chain accession (e.g. `"1APS_A"`, `"2LZM:A"`, or `"P0A6F5"`) into a lowercase
/// `ColabFold`-compatible template stem (`"1aps"`, `"2lzm"`, `"p0a6f5"`) by stripping `<pdb>_<chain>` / `<pdb>:<chain>`
/// suffixes prior to alphanumeric filtering (`INV-CF-M8-FORMAT-4`).
#[must_use]
pub fn normalize_colabfold_template_id(raw_id_src: &str, fallback_chain_id: u32) -> String {
    let base_stem = raw_id_src.split(['_', ':']).next().unwrap_or(raw_id_src);
    let template_id: String = base_stem
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(12)
        .collect::<String>()
        .to_ascii_lowercase();
    if template_id.is_empty() {
        format!("p3d{fallback_chain_id}")
    } else {
        template_id
    }
}

/// Splits a `.p3d` chain accession (e.g. `"1GLA_B"`, `"2LZM:C"`, or `"P0A6F5"`) into its lowercase
/// `ColabFold` `<template_id>` stem (`"1gla"`, `"2lzm"`, `"p0a6f5"`) and uppercase `<pdb_chain_id>` (`"B"`, `"C"`, `"A"`),
/// defaulting to `"A"` when no `<pdb>_<chain>` suffix is present (`INV-CF-QUATERNARY-EXP-5`).
#[must_use]
pub fn split_colabfold_template_and_chain(
    raw_id_src: &str,
    fallback_chain_id: u32,
) -> (String, String) {
    let template_id = normalize_colabfold_template_id(raw_id_src, fallback_chain_id);
    let is_afdb = raw_id_src
        .get(..3)
        .is_some_and(|p| p.eq_ignore_ascii_case("AF-"));
    let pdb_chain_id = if !is_afdb && let Some((_, suffix)) = raw_id_src.split_once(['_', ':']) {
        let cleaned: String = suffix
            .chars()
            .take_while(|c| !matches!(c, '_' | ':' | ' ' | '\t' | '|'))
            .filter(char::is_ascii_alphanumeric)
            .take(4)
            .collect::<String>()
            .to_ascii_uppercase();
        if cleaned.is_empty() {
            "A".to_owned()
        } else {
            cleaned
        }
    } else {
        "A".to_owned()
    };
    (template_id, pdb_chain_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::types::RawP3dChainEntry;

    #[test]
    fn unique_seq_candidate_buffer_prioritizes_distinct_sequence_hashes() {
        let chains = [
            RawP3dChainEntry {
                seq_hash64: 0xAA11,
                first_conf_id: 0,
                span_start: 0,
                span_len: 100,
            },
            RawP3dChainEntry {
                seq_hash64: 0xAA11,
                first_conf_id: 1,
                span_start: 0,
                span_len: 100,
            },
            RawP3dChainEntry {
                seq_hash64: 0xBB22,
                first_conf_id: 2,
                span_start: 0,
                span_len: 100,
            },
            RawP3dChainEntry {
                seq_hash64: 0xCC33,
                first_conf_id: 3,
                span_start: 0,
                span_len: 95,
            },
        ];

        let mut buf = UniqueSeqCandidateBuffer::new(&chains, None, P3dSourceFilter::AllSources, 4);
        for raw_cid in [0u32, 1, 2, 3] {
            buf.push(P3dChainId::new(raw_cid).unwrap());
        }
        // When capped at 3: chains 0 (0xAA11), 2 (0xBB22), and 3 (0xCC33) are chosen ahead of duplicate chain 1
        let top3: Vec<u32> = buf.finalize(3).into_iter().map(P3dChainId::get).collect();
        assert_eq!(top3, vec![0, 2, 3]);

        // When capped at 4: duplicate chain 1 backfills the 4th slot after all distinct sequences
        let mut buf4 = UniqueSeqCandidateBuffer::new(&chains, None, P3dSourceFilter::AllSources, 4);
        for raw_cid in [0u32, 1, 2, 3] {
            buf4.push(P3dChainId::new(raw_cid).unwrap());
        }
        let top4: Vec<u32> = buf4.finalize(4).into_iter().map(P3dChainId::get).collect();
        assert_eq!(top4, vec![0, 2, 3, 1]);
    }

    #[test]
    fn p3d_source_filter_accepts_only_experimental_when_configured() {
        use pvault_core::types::StructureSource;
        assert!(StructureSource::WwPdb.is_experimental());
        assert!(StructureSource::Scope40.is_experimental());
        assert!(!StructureSource::AfdbSwissProt.is_experimental());
        assert!(!StructureSource::AfdbProteome.is_experimental());
        assert!(!StructureSource::EsmFold.is_experimental());
        assert!(!StructureSource::Custom.is_experimental());

        assert!(P3dSourceFilter::ExperimentalOnly.accepts(Some(StructureSource::WwPdb)));
        assert!(P3dSourceFilter::ExperimentalOnly.accepts(Some(StructureSource::Scope40)));
        assert!(!P3dSourceFilter::ExperimentalOnly.accepts(Some(StructureSource::AfdbSwissProt)));
        assert!(P3dSourceFilter::AllSources.accepts(Some(StructureSource::AfdbSwissProt)));
    }

    #[test]
    fn normalize_colabfold_template_id_strips_pdb_chain_suffix() {
        assert_eq!(normalize_colabfold_template_id("1APS_A", 7), "1aps");
        assert_eq!(normalize_colabfold_template_id("2LZM:B", 7), "2lzm");
        assert_eq!(normalize_colabfold_template_id("P0A6F5", 7), "p0a6f5");
        assert_eq!(normalize_colabfold_template_id("___", 42), "p3d42");
    }

    #[test]
    fn split_colabfold_template_and_chain_extracts_pdb_chain_suffix() {
        assert_eq!(
            split_colabfold_template_and_chain("1GLA_B", 7),
            ("1gla".to_owned(), "B".to_owned())
        );
        assert_eq!(
            split_colabfold_template_and_chain("2LZM:c", 7),
            ("2lzm".to_owned(), "C".to_owned())
        );
        assert_eq!(
            split_colabfold_template_and_chain("P0A6F5", 7),
            ("p0a6f5".to_owned(), "A".to_owned())
        );
        assert_eq!(
            split_colabfold_template_and_chain("AF-P0A6F5-F1", 7),
            ("afp0a6f5f1".to_owned(), "A".to_owned())
        );
    }

    #[test]
    fn boost_shared_quaternary_template_hits_promotes_shared_pdb_complex() {
        let make_hit = |chain_id: u32, acc: &str, bit_score: f32| P3dStructuralSearchHitDto {
            chain_id,
            accession: acc.to_owned(),
            secondary_accession: None,
            description: String::new(),
            tax_id: None,
            span_len: 50,
            mean_plddt: None,
            mean_b_factor: Some(18.0),
            resolution_angstroms: Some(1.9),
            source: "WwPdb".to_owned(),
            license: "CC0".to_owned(),
            alignment_score: 100,
            bit_score,
            e_value: 1e-20,
            pct_id_1d: 80,
            pct_id_3di: 80,
            cov_query: 95,
            cov_target: 95,
            query_span: pvault_core::types::ConstructSpan1::from_raw_1based(1, 50).expect("span"),
            target_span: pvault_core::types::ModelAtomSpan1::from_raw_1based(1, 50).expect("span"),
            aln_len: 50,
            matches_1d: 40,
            mismatches_1d: 10,
            gap_opens: 0,
            cigar: "50M".to_owned(),
            tm_score: 0.85,
            superposed_rmsd_angstroms: Some(1.0),
            lddt: Some(0.9),
            fold_similarity_class: "SameFold".to_owned(),
        };

        let mut per_chain = ChainStructuralHitCsr::with_chain_capacity(2);
        per_chain.push_chain_hits(vec![
            make_hit(1, "9ZZZ_A", 200.0), // monomeric hit with slightly higher raw bit_score
            make_hit(2, "1GLA_A", 180.0), // shared complex chain A
        ]);
        per_chain.push_chain_hits(vec![
            make_hit(3, "8YYY_A", 200.0), // monomeric hit with slightly higher raw bit_score
            make_hit(4, "1GLA_B", 180.0), // shared complex chain B
        ]);

        boost_shared_quaternary_template_hits(&mut per_chain);
        assert_eq!(per_chain.hits_for_chain(0)[0].accession, "1GLA_A");
        assert_eq!(per_chain.hits_for_chain(1)[0].accession, "1GLA_B");
    }

    #[test]
    fn template_hit_composite_score_rewards_modality_specific_quality() {
        let base_exp = P3dStructuralSearchHitDto {
            chain_id: 1,
            accession: "1GLA_A".to_owned(),
            secondary_accession: None,
            description: String::new(),
            tax_id: None,
            span_len: 100,
            mean_plddt: None,
            mean_b_factor: Some(22.0),
            resolution_angstroms: Some(1.8),
            source: "pdb100".to_owned(),
            license: "CC0-1.0".to_owned(),
            alignment_score: 200,
            bit_score: 180.0,
            e_value: 1e-30,
            pct_id_1d: 85,
            pct_id_3di: 85,
            cov_query: 90,
            cov_target: 90,
            query_span: pvault_core::types::ConstructSpan1::from_raw_1based(1, 100).expect("span"),
            target_span: pvault_core::types::ModelAtomSpan1::from_raw_1based(1, 100).expect("span"),
            aln_len: 100,
            matches_1d: 85,
            mismatches_1d: 15,
            gap_opens: 0,
            cigar: "100M".to_owned(),
            tm_score: 0.90,
            superposed_rmsd_angstroms: Some(1.1),
            lddt: Some(0.92),
            fold_similarity_class: "same_fold".to_owned(),
        };
        let mut low_res_exp = base_exp.clone();
        low_res_exp.resolution_angstroms = Some(3.4);
        assert!(
            template_hit_composite_score(&base_exp) > template_hit_composite_score(&low_res_exp)
        );

        let mut pred_high = low_res_exp.clone();
        pred_high.source = "afdb_swissprot".to_owned();
        pred_high.resolution_angstroms = None;
        pred_high.mean_b_factor = None;
        pred_high.mean_plddt = Some(88);
        let mut pred_low = pred_high.clone();
        pred_low.mean_plddt = Some(55);
        assert!(template_hit_composite_score(&pred_high) > template_hit_composite_score(&pred_low));
    }

    #[test]
    fn coalesce_pending_cif_slices_merges_distinct_chains_into_single_cif() {
        let residues = vec![Residue::A; 6];
        let angles = vec![(-1.0f32, -0.7f32, std::f32::consts::PI); 6];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
        let mut frame =
            AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("valid frame");
        frame.quality_q = vec![36, 40, 44, 48, 52, 56];

        let slices = vec![
            PendingMmcifChainSlice {
                template_id: "1gla".to_owned(),
                pdb_chain_id: "A".to_owned(),
                chain_id: P3dChainId::new(0).expect("valid"),
                accession: "1GLA_A".to_owned(),
                description: "IIA-Glc".to_owned(),
                residues: residues.clone(),
                frame: frame.clone(),
                span_start_1based: 1,
                is_experimental: true,
                mean_plddt: None,
                mean_b_factor: Some(23.0),
                active_ranges: std::iter::once(0..6).collect(),
            },
            PendingMmcifChainSlice {
                template_id: "1gla".to_owned(),
                pdb_chain_id: "B".to_owned(),
                chain_id: P3dChainId::new(1).expect("valid"),
                accession: "1GLA_B".to_owned(),
                description: "HPr".to_owned(),
                residues,
                frame,
                span_start_1based: 1,
                is_experimental: true,
                mean_plddt: None,
                mean_b_factor: Some(23.0),
                active_ranges: std::iter::once(0..6).collect(),
            },
        ];

        let cifs = coalesce_pending_cif_slices(&slices);
        assert_eq!(cifs.len(), 1);
        assert_eq!(cifs[0].0, "1gla.cif");
        let cif_text = String::from_utf8_lossy(&cifs[0].1);
        assert!(cif_text.contains(" A 1 1 ? "));
        assert!(cif_text.contains(" B 2 1 ? "));
    }

    fn build_colabfold_test_p3d(
        dir: &std::path::Path,
    ) -> StructureVaultReader<LocalP3dMmapStorage> {
        use pvault_3d::state3di::extract_3di_sequence;
        use pvault_core::types::{CanonicalSpan0, TaxId};
        use pvault_storage::p3d::format::P3dChainInput;
        use pvault_storage::p3d::writer::StructureVaultWriter;

        let make_chain = |acc: &str, len: usize, span_start: u16| -> P3dChainInput {
            let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
                .iter()
                .cycle()
                .take(len)
                .filter_map(|&b| Residue::from_ascii(b))
                .collect();
            let angles = vec![(-1.05f32, -0.78f32, std::f32::consts::PI); len];
            let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
            let states_3di = extract_3di_sequence(&atoms);
            let frame =
                AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
            P3dChainInput {
                accession: acc.to_owned(),
                secondary_accession: None,
                description: format!("Template {acc}"),
                tax_id: TaxId::new(9606),
                span: CanonicalSpan0::from_raw(span_start, u16::try_from(len).expect("u16"))
                    .expect("span"),
                resolution: pvault_core::types::ExperimentalResolution::from_hundredths(180),
                source: StructureSource::WwPdb,
                col0_quality_q: 40,
                col1_worst_quality_q: 44,
                residues,
                states_3di,
                state0_frame: frame,
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            }
        };

        let p3d_path = dir.join("cf_templates.p3d");
        let mut writer = StructureVaultWriter::new().with_spool_dir(dir);
        // cid 0: 1ABC_A (200 aa, canonical span_start = 19 -> auth_seq_id starts at 20)
        writer.add_chain(make_chain("1ABC_A", 200, 19)).expect("c0");
        // cid 1: conflicting duplicate subject 1ABC:A (different chain_id, 150 aa)
        writer.add_chain(make_chain("1ABC:A", 150, 0)).expect("c1");
        // cid 2..=6: 1ABC_B + 4 other distinct templates to fill per-chain CIF quota
        writer.add_chain(make_chain("1ABC_B", 120, 0)).expect("c_b");
        for stem in ["2DEF_A", "3GHI_A", "4JKL_A", "5MNO_A"] {
            writer.add_chain(make_chain(stem, 80, 0)).expect("other");
        }
        writer.finish(&p3d_path).expect("finish p3d");
        StructureVaultReader::open_path(&p3d_path).expect("open p3d")
    }

    fn make_cf_test_hit(
        chain_id: u32,
        acc: &str,
        q_start: u16,
        q_end: u16,
        t_start: u16,
        t_end: u16,
    ) -> P3dStructuralSearchHitDto {
        let len = t_end.saturating_sub(t_start).saturating_add(1);
        P3dStructuralSearchHitDto {
            chain_id,
            accession: acc.to_owned(),
            secondary_accession: None,
            description: String::new(),
            tax_id: None,
            span_len: 200,
            mean_plddt: None,
            mean_b_factor: Some(20.0),
            resolution_angstroms: Some(1.8),
            source: "WwPdb".to_owned(),
            license: "CC0".to_owned(),
            alignment_score: 200,
            bit_score: 180.0,
            e_value: 1e-30,
            pct_id_1d: 85,
            pct_id_3di: 85,
            cov_query: 60,
            cov_target: 60,
            query_span: pvault_core::types::ConstructSpan1::from_raw_1based(q_start, q_end)
                .expect("query span"),
            target_span: pvault_core::types::ModelAtomSpan1::from_raw_1based(t_start, t_end)
                .expect("target span"),
            aln_len: u32::from(len),
            matches_1d: (len * 85) / 100,
            mismatches_1d: len.saturating_sub((len * 85) / 100),
            gap_opens: 0,
            cigar: format!("{len}M"),
            tm_score: 0.85,
            superposed_rmsd_angstroms: Some(1.0),
            lddt: Some(0.9),
            fold_similarity_class: "SameFold".to_owned(),
        }
    }

    #[test]
    fn emit_p3d_templates_aligns_m8_and_cif_full_polymer_and_subject_bijection() {
        type VaultSvc = VaultService<pvault_storage::backend::LocalMmapStorage>;

        let dir = tempfile::tempdir().expect("tempdir");
        let p3d = build_colabfold_test_p3d(dir.path());
        let cid_of = |acc: &str| p3d.metadata().lookup_accession(acc).expect("cid").get();
        let cid_primary = cid_of("1ABC_A");
        let cid_conflict = cid_of("1ABC:A");
        // Hits on query:
        // 1. 1ABC_A (cid_primary, 200 aa, span_start=19) partial slice 50..=120
        // 2. 1ABC:A (cid_conflict) conflicting chain_id on same subject -> MUST be skipped in both .m8 and .cif!
        // 3. 2DEF_A, 3GHI_A, 4JKL_A (fill remaining 3 CIF slots -> 4 distinct templates admitted)
        // 4. 5MNO_A (5th distinct template -> .m8 only, no .cif)
        // 5. 1ABC_A (cid_primary) short 2-aa hit 10..=11 AND tail hit 150..=175 AFTER quota reached -> MUST still union into 1abc.cif!
        let hits = vec![
            make_cf_test_hit(cid_primary, "1ABC_A", 50, 120, 50, 120),
            make_cf_test_hit(cid_conflict, "1ABC:A", 1, 70, 1, 70),
            make_cf_test_hit(cid_of("2DEF_A"), "2DEF_A", 1, 60, 1, 60),
            make_cf_test_hit(cid_of("3GHI_A"), "3GHI_A", 1, 60, 1, 60),
            make_cf_test_hit(cid_of("4JKL_A"), "4JKL_A", 1, 60, 1, 60),
            make_cf_test_hit(cid_of("5MNO_A"), "5MNO_A", 1, 60, 1, 60),
            make_cf_test_hit(cid_primary, "1ABC_A", 10, 11, 10, 11),
            make_cf_test_hit(cid_primary, "1ABC_A", 150, 175, 150, 175),
        ];

        let mut m8_only = Vec::new();
        let mut st_only = ColabFoldTemplateBundleState::default();
        assert!(VaultSvc::emit_p3d_templates_for_chain(
            &p3d,
            "101",
            &hits,
            ColabFoldTemplateMode::M8Only,
            &mut m8_only,
            &mut st_only,
        ));

        let mut m8_cif = Vec::new();
        let mut st_cif = ColabFoldTemplateBundleState::default();
        assert!(VaultSvc::emit_p3d_templates_for_chain(
            &p3d,
            "101",
            &hits,
            ColabFoldTemplateMode::M8AndCif,
            &mut m8_cif,
            &mut st_cif,
        ));
        assert_eq!(
            m8_only, m8_cif,
            "pdb70.m8 must match identically across modes"
        );

        let m8_lines: Vec<&str> = std::str::from_utf8(&m8_cif)
            .expect("utf8")
            .lines()
            .collect();
        // 7 valid hits emitted (conflicting cid=1 on 1abc_A skipped!)
        assert_eq!(m8_lines.len(), 7);
        assert!(!m8_lines.iter().any(|l| l.contains("\t1\t70\t1\t70\t")));

        let cifs = coalesce_pending_cif_slices(&st_cif.pending_cif_slices);
        let cif_names: Vec<&str> = cifs.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            cif_names,
            vec!["1abc.cif", "2def.cif", "3ghi.cif", "4jkl.cif"]
        );

        let cif_1abc = std::str::from_utf8(&cifs[0].1).expect("utf8");
        assert!(
            cif_1abc.contains("1 200 TYR\n"),
            "full 1..=200 _entity_poly_seq required"
        );
        // Check 2-residue segment 10..=11 (auth 29..=30), main segment 50..=120 (auth 69..=139), tail 150..=175 (auth 169..=194)
        assert!(cif_1abc.contains(" A 1 10 ? ") && cif_1abc.contains(" 29 LEU A CA 1\n"));
        assert!(cif_1abc.contains(" A 1 11 ? ") && cif_1abc.contains(" 30 MET A CA 1\n"));
        assert!(!cif_1abc.contains(" A 1 12 ? "));
        assert!(cif_1abc.contains(" A 1 50 ? ") && cif_1abc.contains(" 69 LEU A CA 1\n"));
        assert!(cif_1abc.contains(" A 1 120 ? ") && cif_1abc.contains(" 139 TYR A CA 1\n"));
        assert!(cif_1abc.contains(" A 1 150 ? ") && cif_1abc.contains(" 169 LEU A CA 1\n"));
        assert!(cif_1abc.contains(" A 1 175 ? ") && cif_1abc.contains(" 194 ARG A CA 1\n"));
    }

    #[test]
    fn emit_p3d_templates_multimer_replays_deferred_rank5_hits_order_independently() {
        type VaultSvc = VaultService<pvault_storage::backend::LocalMmapStorage>;

        let dir = tempfile::tempdir().expect("tempdir");
        let p3d = build_colabfold_test_p3d(dir.path());
        let cid_of = |acc: &str| p3d.metadata().lookup_accession(acc).expect("cid").get();
        let cid_1abc_a = cid_of("1ABC_A");
        let cid_1abc_b = cid_of("1ABC_B");

        // Query chain 101 fills all 4 CIF slots first, then emits Rank-5 & Rank-6 .m8 rows on 1ABC_A & 1ABC_B.
        let chain101_hits = vec![
            make_cf_test_hit(cid_of("2DEF_A"), "2DEF_A", 1, 60, 1, 60),
            make_cf_test_hit(cid_of("3GHI_A"), "3GHI_A", 1, 60, 1, 60),
            make_cf_test_hit(cid_of("4JKL_A"), "4JKL_A", 1, 60, 1, 60),
            make_cf_test_hit(cid_of("5MNO_A"), "5MNO_A", 1, 60, 1, 60),
            make_cf_test_hit(cid_1abc_a, "1ABC_A", 50, 120, 50, 120),
            make_cf_test_hit(cid_1abc_b, "1ABC_B", 80, 110, 80, 110),
        ];
        // Query chain 102 admits 1abc at Rank 1 via 1ABC_B (1..=40) and 1ABC_A (10..=25).
        let chain102_hits = vec![
            make_cf_test_hit(cid_1abc_b, "1ABC_B", 1, 40, 1, 40),
            make_cf_test_hit(cid_1abc_a, "1ABC_A", 10, 25, 10, 25),
        ];

        // Order A: Chain 101 (deferred Rank-5/6 on 1abc) -> Chain 102 (admits 1abc at Rank 1)
        let mut m8_ab = Vec::new();
        let mut st_ab = ColabFoldTemplateBundleState::default();
        assert!(VaultSvc::emit_p3d_templates_for_chain(
            &p3d,
            "101",
            &chain101_hits,
            ColabFoldTemplateMode::M8AndCif,
            &mut m8_ab,
            &mut st_ab,
        ));
        assert!(VaultSvc::emit_p3d_templates_for_chain(
            &p3d,
            "102",
            &chain102_hits,
            ColabFoldTemplateMode::M8AndCif,
            &mut m8_ab,
            &mut st_ab,
        ));
        let cifs_ab = coalesce_pending_cif_slices(&st_ab.pending_cif_slices);
        let cif_1abc_ab = &cifs_ab
            .iter()
            .find(|(n, _)| n == "1abc.cif")
            .expect("1abc.cif present")
            .1;

        // Order B: Chain 102 (admits 1abc first) -> Chain 101 (hits 1abc after 4 other templates)
        let mut m8_ba = Vec::new();
        let mut st_ba = ColabFoldTemplateBundleState::default();
        assert!(VaultSvc::emit_p3d_templates_for_chain(
            &p3d,
            "102",
            &chain102_hits,
            ColabFoldTemplateMode::M8AndCif,
            &mut m8_ba,
            &mut st_ba,
        ));
        assert!(VaultSvc::emit_p3d_templates_for_chain(
            &p3d,
            "101",
            &chain101_hits,
            ColabFoldTemplateMode::M8AndCif,
            &mut m8_ba,
            &mut st_ba,
        ));
        let cifs_ba = coalesce_pending_cif_slices(&st_ba.pending_cif_slices);
        let cif_1abc_ba = &cifs_ba
            .iter()
            .find(|(n, _)| n == "1abc.cif")
            .expect("1abc.cif present")
            .1;

        assert_eq!(
            cif_1abc_ab, cif_1abc_ba,
            "1abc.cif must be byte-identical independent of query chain evaluation order"
        );
        let text = std::str::from_utf8(cif_1abc_ab).expect("utf8");
        // Verify Chain 101's deferred Rank-5/6 segments (1ABC_A 50..=120 auth 69..=139, 1ABC_B 80..=110) AND Chain 102's segments are all present!
        assert!(text.contains(" A 1 10 ? ") && text.contains(" 29 LEU A CA 1\n"));
        assert!(text.contains(" A 1 50 ? ") && text.contains(" 69 LEU A CA 1\n"));
        assert!(text.contains(" A 1 120 ? ") && text.contains(" 139 TYR A CA 1\n"));
        assert!(text.contains(" B 2 1 ? ") && text.contains(" 1 ALA B CA 1\n"));
        assert!(text.contains(" B 2 80 ? ") && text.contains(" 80 TYR B CA 1\n"));
    }

    fn build_1aps_test_chain_input(
        acc: &str,
        res: Vec<Residue>,
        phi_psi: (f32, f32),
        src: StructureSource,
    ) -> pvault_storage::p3d::format::P3dChainInput {
        use pvault_3d::state3di::extract_3di_sequence;
        use pvault_core::types::{CanonicalSpan0, TaxId};

        let len = res.len();
        let angles = vec![(phi_psi.0, phi_psi.1, std::f32::consts::PI); len];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&res, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None).expect("frame");
        pvault_storage::p3d::format::P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: None,
            description: acc.to_owned(),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, u16::try_from(len).expect("u16")).expect("span"),
            resolution: pvault_core::types::ExperimentalResolution::from_hundredths(170),
            source: src,
            col0_quality_q: 35,
            col1_worst_quality_q: 40,
            residues: res,
            states_3di,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        }
    }

    #[test]
    fn projected_query_3di_seed_1aps_rejects_equal_length_decoy_and_emits_exact_m8() {
        use pvault_core::types::State3Di;
        use pvault_storage::p3d::writer::StructureVaultWriter;

        let dir = tempfile::tempdir().expect("tempdir");
        let core_97 = "SYEIKNVADGYADIKGVNTFDVVWGKVRGPAYFKLQPGDTVTVEADKIGPEAYQKLIKDGKVTFEVKPGSKFTIEAKDGPAAYKKLVKDGKVTFEVK";
        let q_98: Vec<Residue> = format!("M{core_97}")
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let decoy_98 = vec![Residue::W; 98];
        let mut crystal_97: Vec<Residue> =
            core_97.bytes().filter_map(Residue::from_ascii).collect();
        for idx in [10, 20, 30] {
            crystal_97[idx] = Residue::H;
        }

        let p3d_path = dir.path().join("seed_1aps.p3d");
        let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());
        writer
            .add_chain(build_1aps_test_chain_input(
                "DECOY_98",
                decoy_98,
                (-1.1, -0.7),
                StructureSource::WwPdb,
            ))
            .expect("decoy");
        writer
            .add_chain(build_1aps_test_chain_input(
                "1APS_A",
                crystal_97,
                (-2.1, 2.3),
                StructureSource::WwPdb,
            ))
            .expect("1aps");
        writer.finish(&p3d_path).expect("finish");
        let p3d = StructureVaultReader::open_path(&p3d_path).expect("open");

        let cid_decoy = p3d.resolve_matching_chain_ids_for_accession("DECOY_98", 1)[0];
        let cid_1aps = p3d.resolve_matching_chain_ids_for_accession("1APS_A", 1)[0];
        assert!(ProjectedQuery3DiSeed::select_best(&p3d, &q_98, [cid_decoy]).is_none());

        let seed_ab = ProjectedQuery3DiSeed::select_best(&p3d, &q_98, [cid_decoy, cid_1aps])
            .expect("1aps selected");
        let seed_ba = ProjectedQuery3DiSeed::select_best(&p3d, &q_98, [cid_1aps, cid_decoy])
            .expect("1aps selected");
        assert_eq!(seed_ab, seed_ba);
        assert_eq!(seed_ab.as_slice().len(), 98);
        assert_eq!(seed_ab.as_slice()[0], State3Di::Unknown);

        let hits = p3d.evaluate_direct_template_candidates_with_3di(
            &q_98,
            Some(seed_ab.as_slice()),
            &[cid_1aps],
        );
        assert_eq!(hits.len(), 1);
        assert_eq!(
            (
                hits[0].query_span.start_1based(),
                hits[0].query_span.end_1based(),
                hits[0].target_span.start_1based(),
                hits[0].target_span.end_1based(),
                hits[0].aln_len,
                hits[0].matches_1d,
                hits[0].mismatches_1d,
                hits[0].gap_opens,
                hits[0].cigar.as_str(),
            ),
            (2, 98, 1, 97, 97, 94, 3, 0, "97M")
        );

        let mut m8_buf = Vec::new();
        let mut st = ColabFoldTemplateBundleState::default();
        assert!(
            VaultService::<pvault_storage::backend::LocalMmapStorage>::emit_p3d_templates_for_chain(
                &p3d,
                "101",
                &hits,
                ColabFoldTemplateMode::M8Only,
                &mut m8_buf,
                &mut st,
            )
        );
        let cols: Vec<&str> = std::str::from_utf8(&m8_buf)
            .expect("utf8")
            .trim()
            .split('\t')
            .collect();
        assert_eq!(
            [
                cols[0], cols[1], cols[2], cols[3], cols[4], cols[5], cols[6], cols[7], cols[8],
                cols[9], cols[12]
            ],
            [
                "101", "1aps_A", "0.969", "97", "3", "0", "2", "98", "1", "97", "97M"
            ]
        );
    }

    fn parse_test_ustar_gz(tar_gz: &[u8]) -> Vec<(String, Vec<u8>)> {
        use flate2::read::GzDecoder;
        use std::io::Read;

        let mut dec = GzDecoder::new(tar_gz);
        let mut raw = Vec::new();
        dec.read_to_end(&mut raw).expect("gunzip");
        let mut entries = Vec::new();
        let mut pos = 0usize;
        while pos + 512 <= raw.len() {
            let hdr = &raw[pos..pos + 512];
            if hdr.iter().all(|&b| b == 0) {
                break;
            }
            let name_end = hdr[..100].iter().position(|&b| b == 0).unwrap_or(100);
            let name = std::str::from_utf8(&hdr[..name_end]).unwrap().to_owned();
            let size_str = std::str::from_utf8(&hdr[124..135]).unwrap().trim();
            let size = usize::from_str_radix(size_str, 8).unwrap_or(0);
            let data_start = pos + 512;
            let data = raw[data_start..data_start + size].to_vec();
            entries.push((name, data));
            pos = data_start + size.div_ceil(512) * 512;
        }
        entries
    }

    fn build_overhanging_multimer_test_service(
        dir: &std::path::Path,
    ) -> anyhow::Result<VaultService<pvault_storage::backend::LocalMmapStorage>> {
        use pvault_core::types::TopologyMode;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::reader::VaultReader;
        use pvault_storage::writer::VaultWriter;
        use pvault_test_utils::parse_stockholm_stream;
        use std::io::Cursor;
        use std::sync::Arc;

        let vault_path = dir.join("cf_sim.pvault");
        let p3d = build_colabfold_test_p3d(dir);
        let sto = concat!(
            "# STOCKHOLM 1.0\n#=GF ID FamA\n#=GF AC PF30001.1\n",
            "#=GS P10001/1-36 OS Homo sapiens (OX=9606)\n",
            "#=GS P20001/1-36 OS Escherichia coli (OX=562)\n",
            "P00001/1-36 GGGACDEFGHIKLMNPQRSTVWYACDEFGHIKLDDD\n",
            "P10001/1-36 GGGACDEFGHIKLMNPQRSTVWYACDEFGHIKVDDD\n",
            "P20001/1-36 GGGACDEFGHIKLMNPQRSTVWYACDEFGHIKADDD\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID FamB\n#=GF AC PF30002.1\n",
            "#=GS P10002/1-36 OS Homo sapiens (OX=9606)\n",
            "#=GS P20002/1-36 OS Escherichia coli (OX=562)\n",
            "Q00001/1-36 SSSMNPQRSTVWYACDEFGHIKLMNPQRSTVWYEEE\n",
            "P10002/1-36 SSSMNPQRSTVWYACDEFGHIKLMNPQRSTVWMEEE\n",
            "P20002/1-36 SSSMNPQRSTVWYACDEFGHIKLMNPQRSTVWNEEE\n//\n",
        );
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        writer.finish(&vault_path)?;
        let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
        Ok(VaultService::new(reader).with_structure_vault(Arc::new(p3d)))
    }

    fn assert_a3m_has_no_lowercase_overhangs(a3m_bytes: &[u8]) {
        assert!(!a3m_bytes.contains(&0));
        let text = std::str::from_utf8(a3m_bytes).expect("utf8");
        for line in text.lines() {
            if !line.starts_with('>') && !line.starts_with('#') {
                assert!(
                    !line.bytes().any(|b| b.is_ascii_lowercase()),
                    "Unaligned flanking overhangs must be clipped: {line}"
                );
            }
        }
    }

    #[test]
    fn colabfold_tarball_batch_py_simulation_paired_only_and_zero_nul_in_standalone_bundles()
    -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let svc = build_overhanging_multimer_test_service(dir.path())?;
        let cap = NonZeroU32::new(100).unwrap();

        assert!(
            svc.synthesize_colabfold(
                ">101\nACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n",
                ColabFoldSearchMode::PairedOnly,
                cap,
                ParalogPairingStrategy::BestIdentity,
            )
            .is_err()
        );

        let colliding_q =
            ">102\nACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n>chainB\nMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n";
        let pair_only = svc.synthesize_colabfold(
            colliding_q,
            ColabFoldSearchMode::PairedOnly,
            cap,
            ParalogPairingStrategy::BestIdentity,
        )?;
        assert!(pair_only.uniref_a3m.is_empty() && pair_only.pdb70_m8.is_empty());
        assert!(pair_only.template_cifs.is_empty());
        assert_a3m_has_no_lowercase_overhangs(pair_only.pair_a3m.as_ref().expect("pair_a3m"));
        let pair_tar_files: Vec<String> = parse_test_ustar_gz(&pair_only.tarball_gz)
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert_eq!(pair_tar_files, vec!["pair.a3m", "pair.sh"]);

        let full_bundle = svc.synthesize_colabfold(
            colliding_q,
            ColabFoldSearchMode::UnpairedAndPaired,
            cap,
            ParalogPairingStrategy::BestIdentity,
        )?;
        assert_a3m_has_no_lowercase_overhangs(&full_bundle.uniref_a3m);
        assert_a3m_has_no_lowercase_overhangs(full_bundle.pair_a3m.as_ref().expect("pair_a3m"));

        let tar_map: std::collections::HashMap<String, Vec<u8>> =
            parse_test_ustar_gz(&full_bundle.tarball_gz)
                .into_iter()
                .collect();
        for key in ["uniref.a3m", "pair.a3m"] {
            let raw = tar_map.get(key).expect("present");
            assert_eq!(raw.last(), Some(&0u8));
            let sections: Vec<&[u8]> = raw[..raw.len() - 1].split(|&b| b == 0).collect();
            assert_eq!(sections.len(), 2);
            assert!(
                std::str::from_utf8(sections[0])?
                    .starts_with(">101\nACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n")
            );
            assert!(
                std::str::from_utf8(sections[1])?
                    .starts_with(">102\nMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n")
            );
        }
        let m8_qids: HashSet<&str> = std::str::from_utf8(tar_map.get("pdb70.m8").expect("m8"))?
            .lines()
            .filter_map(|l| l.split('\t').next())
            .collect();
        assert!(m8_qids.is_subset(&HashSet::from(["101", "102"])));
        Ok(())
    }
}
