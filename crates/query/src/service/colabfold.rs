//! `ColabFold` Archive Synthesis (`pvault_query::service::colabfold`).

use super::VaultService;
use crate::colabfold::{
    ChainQuery, ColabFoldEnvMode, ColabFoldSearchMode, ColabFoldTemplateMode, DEFAULT_MAX_CLUSTERS,
    DEFAULT_MAX_SEQS_PER_CLUSTER, MAX_COLABFOLD_MSA_ROWS, MultiClusterMsaQuery, PairedMsaQuery,
    ParalogPairingStrategy, ParsedFastaChain, SynthesizedMsaBundle, SynthesizedPairedMsa,
    TarArchiveEntry, VaultColabFoldExt, build_colabfold_tar_gz, parse_colabfold_fasta,
};
use crate::reader::export::subsample_exported_a3m_rows;
use crate::reader::search::{SeedCentroidEntry, TransitiveClusterHit, VaultSearchExt};
use crate::reader::{MsaHeaderFormat, MsaSubsamplingMode, StructureVaultSearchExt};
use bytes::Bytes;
use core::fmt::Write as _;
use pvault_3d::export::{
    MmcifChainSliceSpec, MmcifTemplateExportSpec, format_mmcif_template,
    format_multichain_mmcif_template,
};
use pvault_3d::nerf::AnchoredTorsionFrame;
use pvault_core::biophysics::BiophysicsSummaryDto;
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{
    EcNumber, P3dChainId, Percentage, Residue, SeqHash64, SeqId, SoaStructure3dView,
    SubcellularLocation,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    CrossTableJoinKey, LocalP3dMmapStorage, P3dSourceFilter, P3dStructuralQueryInput,
    P3dStructuralSearchHitDto, StructureVaultReader,
};
use serde::{Deserialize, Serialize};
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
    uniref_a3m: Vec<u8>,
    pdb70_m8: Vec<u8>,
    template_cifs: Vec<(String, Vec<u8>)>,
    primary_bundles: Vec<SynthesizedMsaBundle>,
    per_chain_hits: Vec<Vec<P3dStructuralSearchHitDto>>,
}

struct ChainTemplateArtifacts {
    pdb70_m8: Vec<u8>,
    template_cifs: Vec<(String, Vec<u8>)>,
    per_chain_hits: Vec<Vec<P3dStructuralSearchHitDto>>,
}

struct ChainVaultAnnotations {
    matched_accession: Option<String>,
    matched_seq_id: Option<u32>,
    cluster_id: Option<u32>,
    family_name: Option<String>,
    compartment_hints: Vec<String>,
}

/// Soluble, zero-TM backup ortholog candidate from the same sequence cluster for one-click construct rescue.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrthologBackupDto {
    pub seq_id: u32,
    pub accession: String,
    pub taxon_label: String,
    pub seq_len: usize,
    pub pct_id_to_centroid: u8,
    pub tm_helices: u8,
    pub gravy: f32,
    pub cys_count: u16,
    pub aliphatic_index: f32,
    pub sequence: String,
}

/// Per-chain Stage 1–3 biophysics, topology, compartment, cofactor, and ortholog-rescue assessment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChainViabilityDto {
    pub chain_index: usize,
    pub chain_id: u32,
    pub header: String,
    pub seq_len: usize,
    pub matched_accession: Option<String>,
    pub matched_seq_id: Option<u32>,
    pub cluster_id: Option<u32>,
    pub family_name: Option<String>,
    pub neff: f32,
    pub homolog_count: usize,
    pub has_signal_peptide: bool,
    pub signal_peptide_cleavage_pos: Option<u8>,
    pub tm_helices: u8,
    pub coiled_coils: u8,
    pub longest_idr: u8,
    pub max_hydro_19: f32,
    pub gravy: f32,
    pub cys_count: u16,
    pub aliphatic_index: f32,
    pub net_charge_ph74: f32,
    pub stage1_status: String,
    pub stage1_reasons: Vec<String>,
    pub liability_motifs: Vec<String>,
    pub compartment_hints: Vec<String>,
    pub cofactor_hints: Vec<String>,
    pub backup_orthologs: Vec<OrthologBackupDto>,
}

/// Stage 5 experimental PDB assembly shared across query chains (co-complex novelty check).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SharedPdbAssemblyDto {
    pub pdb_id: String,
    pub matched_chains: Vec<usize>,
    pub template_accessions: Vec<String>,
    pub max_pct_id_1d: u8,
    pub max_tm_score: f32,
}

/// 5-Stage Fail-Fast Viability & Novelty Funnel report synthesized alongside a `ColabFold` MSA bundle.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ComplexViabilityReportDto {
    pub overall_status: String,
    pub stage1_status: String,
    pub stage2_status: String,
    pub stage3_status: String,
    pub stage5_novelty_status: String,
    pub paired_species_count: usize,
    pub operon_pair_count: usize,
    pub compartment_conflict: bool,
    pub compartment_summary: String,
    pub cofactor_summary: Vec<String>,
    pub shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
    pub chains: Vec<ChainViabilityDto>,
}

/// Flat 1D CSR slab storing per-chain [`TransitiveClusterHit`] slices without jagged `Vec<Vec<T>>` heap indirection.
#[derive(Default)]
struct ChainClusterHitCsr {
    offsets: Vec<u32>,
    entries: Vec<TransitiveClusterHit>,
}

impl ChainClusterHitCsr {
    fn with_chain_capacity(num_chains: usize) -> Self {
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
    fn push_chain_hits(&mut self, hits: impl IntoIterator<Item = TransitiveClusterHit>) {
        self.entries.extend(hits);
        self.offsets.push(self.entries.len() as u32);
    }

    fn hits_for_chain(&self, chain_idx: usize) -> &[TransitiveClusterHit] {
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
struct ChainSeedCentroidCsr {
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

/// Domain seed for fallback `search_3di_homologs` template resolution.
enum ColabFoldTemplateSearchSeed {
    /// Unpacked Section 3 `State3Di` profile from a direct `.p3d` chain match whose length equals `query_residues.len()`.
    StructuralProfile(Vec<pvault_core::types::State3Di>),
    /// No length-matched direct `.p3d` chain was found; fallback search uses `BySequenceOnly`.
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
    pub viability: ComplexViabilityReportDto,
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
        let parsed_chains = parse_colabfold_fasta(fasta_q)?;
        let num_chains = parsed_chains.len();
        let capped_max_seqs = NonZeroU32::new(opts.max_seqs.get().min(MAX_COLABFOLD_MSA_ROWS))
            .unwrap_or(NonZeroU32::MIN);

        let want_unpaired = matches!(
            opts.mode,
            ColabFoldSearchMode::UnpairedOnly | ColabFoldSearchMode::UnpairedAndPaired
        ) || num_chains == 1;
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

        let (mut primary, env_a3m) = self.synthesize_primary_and_env_artifacts(
            &parsed_chains,
            &primary_clusters,
            &per_chain_seeds,
            opts,
            capped_max_seqs,
        )?;

        // Synthesize paired MSA strictly on the primary reader (`INV-PAIRING-PRIMARY-ONLY`)
        let (pair_a3m, paired_msa_opt) = self.synthesize_paired_a3m(
            &parsed_chains,
            opts.mode,
            capped_max_seqs,
            opts.pairing_strategy,
            opts.pass_mode,
            &mut primary.uniref_a3m,
        )?;

        let viability = self.build_complex_viability_report(
            &parsed_chains,
            &primary_clusters,
            &primary.primary_bundles,
            &primary.per_chain_hits,
            paired_msa_opt.as_ref(),
        );

        let tarball_gz = Self::package_colabfold_tarball(
            &primary.uniref_a3m,
            env_a3m.as_deref(),
            pair_a3m.as_deref(),
            &primary.pdb70_m8,
            &primary.template_cifs,
        )?;

        self.demote_all_cold_payload_pages();

        Ok(ColabFoldArchiveBundle {
            mode: opts.mode,
            num_chains,
            uniref_a3m: primary.uniref_a3m,
            env_a3m,
            pair_a3m,
            pdb70_m8: primary.pdb70_m8,
            template_cifs: primary.template_cifs,
            tarball_gz,
            viability,
        })
    }

    fn synthesize_primary_and_env_artifacts(
        &self,
        parsed_chains: &[ParsedFastaChain],
        primary_clusters: &ChainClusterHitCsr,
        per_chain_seeds: &ChainSeedCentroidCsr,
        opts: ColabFoldSynthesisOptions,
        capped_max_seqs: NonZeroU32,
    ) -> anyhow::Result<(PrimaryChainArtifacts, Option<Vec<u8>>)> {
        let want_unpaired = matches!(
            opts.mode,
            ColabFoldSearchMode::UnpairedOnly | ColabFoldSearchMode::UnpairedAndPaired
        ) || parsed_chains.len() == 1;
        let want_env = want_unpaired
            && opts.env_mode == ColabFoldEnvMode::IncludeEnvDb
            && !self.env_vaults.is_empty();
        let (primary_res, env_res) = if want_env {
            rayon::join(
                || {
                    self.expand_and_finalize_primary_chains(
                        parsed_chains,
                        primary_clusters,
                        opts,
                        want_unpaired,
                        capped_max_seqs,
                    )
                },
                || {
                    self.synthesize_env_a3m(
                        parsed_chains,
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

    fn demote_all_cold_payload_pages(&self) {
        self.reader.storage().demote_cold_payload_pages();
        for env_reader in &self.env_vaults {
            env_reader.storage().demote_cold_payload_pages();
        }
        if let Some(ref p3d) = self.structure_vault {
            p3d.storage().demote_cold_payload_pages();
        }
    }

    fn search_primary_chain_clusters_and_seeds(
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
            primary_bundles,
            want_unpaired,
            opts.template_mode,
        ))
    }

    fn finalize_primary_chain_artifacts(
        &self,
        parsed_chains: &[ParsedFastaChain],
        primary_bundles: Vec<SynthesizedMsaBundle>,
        want_unpaired: bool,
        template_mode: ColabFoldTemplateMode,
    ) -> PrimaryChainArtifacts {
        let mut uniref_a3m = Vec::new();
        if want_unpaired {
            for bundle in &primary_bundles {
                let chain_a3m = bundle.to_a3m_bytes();
                if !uniref_a3m.is_empty() {
                    uniref_a3m.push(b'\0');
                }
                uniref_a3m.extend_from_slice(&chain_a3m);
            }
        }

        let templates = self.synthesize_templates_for_chains(
            parsed_chains,
            &primary_bundles,
            want_unpaired,
            template_mode,
        );
        PrimaryChainArtifacts {
            uniref_a3m,
            pdb70_m8: templates.pdb70_m8,
            template_cifs: templates.template_cifs,
            primary_bundles,
            per_chain_hits: templates.per_chain_hits,
        }
    }

    fn synthesize_templates_for_chains(
        &self,
        parsed_chains: &[ParsedFastaChain],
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
                per_chain_hits: Vec::new(),
            };
        }

        let Some(ref p3d) = self.structure_vault else {
            if want_unpaired {
                for bundle in primary_bundles {
                    pdb70_m8.extend_from_slice(&bundle.to_pdb70_m8_bytes());
                }
            }
            return ChainTemplateArtifacts {
                pdb70_m8,
                template_cifs,
                per_chain_hits: Vec::new(),
            };
        };

        let mut per_chain_hits: Vec<Vec<P3dStructuralSearchHitDto>> =
            Vec::with_capacity(parsed_chains.len());
        for (idx, chain) in parsed_chains.iter().enumerate() {
            let q_id = chain
                .header
                .split_ascii_whitespace()
                .next()
                .unwrap_or("query");
            let msa_bundle = if want_unpaired {
                primary_bundles.get(idx)
            } else {
                None
            };
            per_chain_hits.push(self.resolve_p3d_template_hits(
                p3d,
                q_id,
                &chain.residues,
                msa_bundle,
            ));
        }

        if parsed_chains.len() >= 2 {
            boost_shared_quaternary_template_hits(&mut per_chain_hits);
        }

        let mut pending_cif_slices: Vec<PendingMmcifChainSlice> = Vec::new();
        for (idx, (chain, hits)) in parsed_chains.iter().zip(per_chain_hits.iter()).enumerate() {
            let q_id = chain
                .header
                .split_ascii_whitespace()
                .next()
                .unwrap_or("query");
            let emitted = Self::emit_p3d_templates_for_chain(
                p3d,
                q_id,
                hits,
                template_mode,
                &mut pdb70_m8,
                &mut pending_cif_slices,
            );
            if !emitted
                && want_unpaired
                && let Some(bundle) = primary_bundles.get(idx)
            {
                pdb70_m8.extend_from_slice(&bundle.to_pdb70_m8_bytes());
            }
        }

        if template_mode == ColabFoldTemplateMode::M8AndCif && !pending_cif_slices.is_empty() {
            template_cifs = coalesce_pending_cif_slices(&pending_cif_slices);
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
        per_chain_seeds: &ChainSeedCentroidCsr,
        capped_max_seqs: NonZeroU32,
        subsampling: MsaSubsamplingMode,
        pass_mode: HomologSearchPassMode,
    ) -> anyhow::Result<Vec<u8>> {
        let max_env_rows = capped_max_seqs.get() as usize;
        let env_pass_mode = match pass_mode {
            HomologSearchPassMode::SinglePassFast => HomologSearchPassMode::SinglePassFast,
            HomologSearchPassMode::TwoPassAdaptive
            | HomologSearchPassMode::TwoPassForced
            | HomologSearchPassMode::ThreePassIterative => {
                HomologSearchPassMode::ThreePassIterative
            }
        };
        let mut env_a3m = Vec::new();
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
                        for row in &part.member_rows {
                            seen_headers.insert(row.header.clone());
                        }
                        merged_bundle = Some(part);
                    }
                    Some(acc) => {
                        for row in part.member_rows {
                            if acc.member_rows.len() >= max_env_rows {
                                break;
                            }
                            if seen_headers.insert(row.header.clone()) {
                                acc.member_rows.push(row);
                            }
                        }
                    }
                }
            }
            if let Some(mut bundle) = merged_bundle {
                bundle.member_rows.truncate(max_env_rows);
                bundle.member_rows = subsample_exported_a3m_rows(bundle.member_rows, subsampling);
                let chain_a3m = bundle.to_a3m_bytes();
                if !env_a3m.is_empty() {
                    env_a3m.push(b'\0');
                }
                env_a3m.extend_from_slice(&chain_a3m);
            }
        }
        Ok(env_a3m)
    }

    fn synthesize_paired_a3m(
        &self,
        parsed_chains: &[ParsedFastaChain],
        mode: ColabFoldSearchMode,
        capped_max_seqs: NonZeroU32,
        pairing_strategy: ParalogPairingStrategy,
        pass_mode: HomologSearchPassMode,
        uniref_a3m: &mut Vec<u8>,
    ) -> anyhow::Result<(Option<Vec<u8>>, Option<SynthesizedPairedMsa>)> {
        if parsed_chains.len() < 2
            || !matches!(
                mode,
                ColabFoldSearchMode::PairedOnly | ColabFoldSearchMode::UnpairedAndPaired
            )
        {
            return Ok((None, None));
        }
        let borrowed_chains: Vec<ChainQuery<'_>> = parsed_chains
            .iter()
            .map(|c| ChainQuery {
                chain_id: c.chain_id,
                header: &c.header,
                residues: &c.residues,
            })
            .collect();
        let pair_spec = PairedMsaQuery {
            chains: &borrowed_chains,
            min_centroid_pct_id: Percentage::new(20).unwrap_or(Percentage::ZERO),
            max_clusters_per_chain: DEFAULT_MAX_CLUSTERS,
            max_paired_rows: capped_max_seqs,
            strategy: pairing_strategy,
            header_format: MsaHeaderFormat::Accession,
            pass_mode,
        };
        let paired = self.reader.synthesize_paired_msa(&pair_spec)?;
        let pair_bytes = paired.to_a3m_bytes();
        if uniref_a3m.is_empty() {
            uniref_a3m.clone_from(&pair_bytes);
        }
        Ok((Some(pair_bytes), Some(paired)))
    }

    fn build_complex_viability_report(
        &self,
        parsed_chains: &[ParsedFastaChain],
        primary_clusters: &ChainClusterHitCsr,
        primary_bundles: &[SynthesizedMsaBundle],
        per_chain_hits: &[Vec<P3dStructuralSearchHitDto>],
        paired_msa: Option<&SynthesizedPairedMsa>,
    ) -> ComplexViabilityReportDto {
        let chains: Vec<ChainViabilityDto> = parsed_chains
            .iter()
            .enumerate()
            .map(|(idx, chain)| {
                self.evaluate_single_chain_viability(
                    idx,
                    chain,
                    primary_clusters.hits_for_chain(idx),
                    primary_bundles.get(idx),
                )
            })
            .collect();

        let stage1_status = if chains.iter().any(|c| c.stage1_status == "fail") {
            "fail".to_owned()
        } else if chains.iter().any(|c| c.stage1_status == "warn") {
            "warn".to_owned()
        } else {
            "pass".to_owned()
        };
        let (
            stage2_status,
            compartment_conflict,
            compartment_summary,
            paired_species_count,
            operon_pair_count,
        ) = self.evaluate_stage2_pairing_and_compartments(&chains, paired_msa);
        let (stage3_status, cofactor_summary) = Self::evaluate_stage3_cofactors(&chains);
        let (stage5_novelty_status, _stage5_novelty_note, shared_pdb_assemblies) =
            Self::evaluate_stage5_pdb_novelty(parsed_chains.len(), per_chain_hits);

        let overall_status = if stage1_status == "fail" {
            "fail".to_owned()
        } else if stage1_status == "warn"
            || stage2_status == "warn"
            || stage3_status == "warn"
            || stage5_novelty_status == "already_solved"
        {
            "warn".to_owned()
        } else {
            "pass".to_owned()
        };

        ComplexViabilityReportDto {
            overall_status,
            stage1_status,
            stage2_status,
            stage3_status,
            stage5_novelty_status,
            paired_species_count,
            operon_pair_count,
            compartment_conflict,
            compartment_summary,
            cofactor_summary,
            shared_pdb_assemblies,
            chains,
        }
    }

    fn evaluate_single_chain_viability(
        &self,
        idx: usize,
        chain: &ParsedFastaChain,
        cluster_hits: &[TransitiveClusterHit],
        bundle_opt: Option<&SynthesizedMsaBundle>,
    ) -> ChainViabilityDto {
        let bio = BiophysicsSummaryDto::from_residues(&chain.residues);
        let matched_motifs = crate::prosite::scan_sequence_motifs(&chain.residues, None, false);
        let mut liability_motifs = Vec::new();
        let mut cofactor_hints = Vec::new();
        for m in &matched_motifs {
            if matches!(
                m.category,
                crate::prosite::MotifCategory::ConstructLiability
                    | crate::prosite::MotifCategory::ProteaseCleavage
            ) {
                liability_motifs.push(format!("@{} ({})", m.handle, m.name));
            } else if matches!(m.category, crate::prosite::MotifCategory::CofactorMetal)
                && !cofactor_hints.contains(&m.name)
            {
                cofactor_hints.push(m.name.clone());
            }
        }

        let top_hit = cluster_hits.first();
        let annotations = self.resolve_chain_vault_annotations(chain, top_hit, &mut cofactor_hints);
        let homolog_count = bundle_opt.map_or(cluster_hits.len(), |b| b.member_rows.len());
        #[expect(
            clippy::cast_precision_loss,
            reason = "MSA cluster and row counts are bounded by 16_384, well within f32 exact mantissa"
        )]
        let neff = bundle_opt.map_or(1.0, |b| {
            let raw = 1.0 + (b.matched_clusters.len() as f32) + (b.member_rows.len() as f32) * 0.35;
            (raw * 10.0).round() / 10.0
        });

        let signal_peptide_cleavage_pos =
            pvault_core::biophysics::signal_peptide_cleavage_pos(&chain.residues);
        let (stage1_status, stage1_reasons) = Self::classify_stage1_topology_and_solubility(
            &bio,
            signal_peptide_cleavage_pos,
            &liability_motifs,
        );
        let backup_orthologs = top_hit
            .map(|h| self.collect_cluster_backup_orthologs(h, &chain.residues))
            .unwrap_or_default();

        ChainViabilityDto {
            chain_index: idx,
            chain_id: u32::from(chain.chain_id.max(u16::try_from(idx + 1).unwrap_or(1))),
            header: chain.header.clone(),
            seq_len: chain.residues.len(),
            matched_accession: annotations.matched_accession,
            matched_seq_id: annotations.matched_seq_id,
            cluster_id: annotations.cluster_id,
            family_name: annotations.family_name,
            neff,
            homolog_count,
            has_signal_peptide: bio.has_signal_peptide,
            signal_peptide_cleavage_pos,
            tm_helices: bio.tm_helices,
            coiled_coils: bio.coiled_coils,
            longest_idr: bio.longest_idr,
            max_hydro_19: bio.max_hydro_19,
            gravy: bio.gravy,
            cys_count: bio.cys_count,
            aliphatic_index: bio.aliphatic_index,
            net_charge_ph74: bio.net_charge_ph74,
            stage1_status,
            stage1_reasons,
            liability_motifs,
            compartment_hints: annotations.compartment_hints,
            cofactor_hints,
            backup_orthologs,
        }
    }

    fn resolve_chain_vault_annotations(
        &self,
        chain: &ParsedFastaChain,
        top_hit: Option<&TransitiveClusterHit>,
        cofactor_hints: &mut Vec<String>,
    ) -> ChainVaultAnnotations {
        let meta = self.reader.metadata();
        let mut matched_accession = None;
        let mut matched_seq_id = None;
        let mut cluster_id = None;
        let mut family_name = None;
        let mut compartment_hints = Vec::new();
        if let Some(sub) = extract_bracket_tag(&chain.header, "SUBCELL=") {
            compartment_hints.push(sub);
        }
        if let Some(ec) = EcNumber::extract_from_description(&chain.header) {
            let ec_tag = format!("EC {}", ec.as_str());
            if !cofactor_hints.contains(&ec_tag) {
                cofactor_hints.push(ec_tag);
            }
        }
        if let Some(cf) = extract_bracket_tag(&chain.header, "COFACTOR=")
            && !cofactor_hints.contains(&cf)
        {
            cofactor_hints.push(cf);
        }

        if let Some(hit) = top_hit {
            let sid = hit.centroid_seq_id;
            matched_seq_id = Some(sid.get());
            cluster_id = Some(hit.cluster_id.get());
            family_name = self
                .reader
                .family_for_cluster(hit.cluster_id)
                .map(|(_, name)| name.into_owned());
            if let Ok((acc, desc)) = meta.get_header(sid) {
                matched_accession = Some(acc);
                if compartment_hints.is_empty() {
                    for loc in SubcellularLocation::ALL {
                        if meta.bitmap_for_location(loc).contains(sid.get()) {
                            compartment_hints.push(loc.as_str().to_owned());
                        }
                    }
                    if compartment_hints.is_empty()
                        && let Some(sub) = extract_bracket_tag(&desc, "SUBCELL=")
                    {
                        compartment_hints.push(sub);
                    }
                }
                if let Some(ec) = EcNumber::extract_from_description(&desc)
                    .map(|e| e.as_str().to_owned())
                    .or_else(|| extract_bracket_tag(&desc, "EC="))
                {
                    let ec_tag = format!("EC {ec}");
                    if !cofactor_hints.contains(&ec_tag) {
                        cofactor_hints.push(ec_tag);
                    }
                }
                if let Some(cf) = extract_bracket_tag(&desc, "COFACTOR=")
                    && !cofactor_hints.contains(&cf)
                {
                    cofactor_hints.push(cf);
                }
            }
        }
        ChainVaultAnnotations {
            matched_accession,
            matched_seq_id,
            cluster_id,
            family_name,
            compartment_hints,
        }
    }

    fn classify_stage1_topology_and_solubility(
        bio: &BiophysicsSummaryDto,
        signal_peptide_cleavage_pos: Option<u8>,
        liability_motifs: &[String],
    ) -> (String, Vec<String>) {
        let mut status = "pass";
        let mut notes = Vec::new();
        if let Some(sp_end) = signal_peptide_cleavage_pos {
            if status == "pass" {
                status = "warn";
            }
            if bio.tm_helices == 0 {
                notes.push(format!(
                    "Cleavable N-terminal signal peptide detected (1..{sp_end}) with 0 mature-chain TM helices; truncate residues 1..{sp_end} for cytosolic expression or use secretory pathway."
                ));
            } else {
                notes.push(format!(
                    "Cleavable N-terminal signal peptide detected (1..{sp_end})."
                ));
            }
        }
        if bio.tm_helices >= 2 {
            status = "fail";
            notes.push(format!(
                "{} transmembrane helices detected (19-aa KD window >= 1.60); multi-pass membrane protein requires detergent/nanodisc solubilization or soluble ectodomain truncation.",
                bio.tm_helices
            ));
        } else if bio.tm_helices == 1 {
            status = "warn";
            notes.push(
                "1 transmembrane/signal-anchor helix detected (19-aa KD window >= 1.60); verify N-terminal signal peptide vs. single-pass anchor."
                    .to_owned(),
            );
        }
        if bio.coiled_coils >= 1 {
            notes.push(format!(
                "{} coiled-coil heptad domain(s) detected (28-aa Lupas MTIDK window >= 1.50); verify native oligomerization state or coiled-coil boundaries.",
                bio.coiled_coils
            ));
        }
        if bio.longest_idr >= 50 {
            if status == "pass" {
                status = "warn";
            }
            notes.push(format!(
                "Long low-complexity/disordered segment detected (longest IDR = {} aa >= 50 aa); consider construct truncation for crystallization or cryo-EM.",
                bio.longest_idr
            ));
        }
        if bio.gravy > 0.0 {
            if status == "pass" {
                status = "warn";
            }
            notes.push(format!(
                "Positive GRAVY ({:.2}) indicates net hydrophobic sequence; elevated inclusion-body risk.",
                bio.gravy
            ));
        }
        if bio.cys_count >= 8 {
            if status == "pass" {
                status = "warn";
            }
            notes.push(format!(
                "High cysteine count ({} Cys); disulfide scrambling risk in reducing expression hosts.",
                bio.cys_count
            ));
        }
        if !liability_motifs.is_empty() {
            if status == "pass" {
                status = "warn";
            }
            notes.push(format!(
                "Construct liability / protease motif(s): {}.",
                liability_motifs.join(", ")
            ));
        }
        if notes.is_empty() {
            notes.push("Soluble globular profile (0 TM helices, GRAVY <= 0.0).".to_owned());
        }
        (status.to_owned(), notes)
    }

    fn collect_cluster_backup_orthologs(
        &self,
        top_hit: &TransitiveClusterHit,
        query_residues: &[Residue],
    ) -> Vec<OrthologBackupDto> {
        let view = self.reader.index_view();
        let meta = self.reader.metadata();
        let range = view.cluster_seq_id_range(top_hit.cluster_id);
        if range.is_empty() {
            return Vec::new();
        }
        let mut cluster_cache = None;
        let mut seq_scratch = Vec::new();
        let mut candidates = Vec::new();
        for raw_sid in range.take(24) {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            if self
                .reader
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut seq_scratch)
                .is_err()
                || seq_scratch == query_residues
            {
                continue;
            }
            let bio = BiophysicsSummaryDto::from_residues(&seq_scratch);
            if bio.tm_helices > 0 || bio.gravy > 0.15 {
                continue;
            }
            let (accession, desc) = meta
                .get_header(sid)
                .unwrap_or_else(|_| (format!("seq_{raw_sid}"), String::new()));
            let taxon_label = meta
                .seq_tax_id(sid)
                .map(|tid| meta.taxon_display_label(tid))
                .or_else(|| extract_bracket_tag(&desc, "OS="))
                .unwrap_or_else(|| "Homolog".to_owned());
            let pct_id_to_centroid = view.seq_entry(sid).map_or(100, |e| e.pct_id_to_centroid);
            let sequence: String = seq_scratch
                .iter()
                .map(|r| char::from(r.to_ascii_upper()))
                .collect();
            candidates.push(OrthologBackupDto {
                seq_id: raw_sid,
                accession,
                taxon_label,
                seq_len: seq_scratch.len(),
                pct_id_to_centroid,
                tm_helices: bio.tm_helices,
                gravy: bio.gravy,
                cys_count: bio.cys_count,
                aliphatic_index: bio.aliphatic_index,
                sequence,
            });
        }
        candidates.sort_by(|a, b| {
            a.tm_helices
                .cmp(&b.tm_helices)
                .then_with(|| a.cys_count.cmp(&b.cys_count))
                .then_with(|| a.gravy.total_cmp(&b.gravy))
                .then_with(|| b.pct_id_to_centroid.cmp(&a.pct_id_to_centroid))
        });
        candidates.truncate(3);
        candidates
    }

    fn evaluate_stage2_pairing_and_compartments(
        &self,
        chains: &[ChainViabilityDto],
        paired_msa: Option<&SynthesizedPairedMsa>,
    ) -> (String, bool, String, usize, usize) {
        if chains.len() <= 1 {
            return (
                "pass".to_owned(),
                false,
                "Monomer target (inter-chain pairing and compartment cross-check not applicable)."
                    .to_owned(),
                0,
                0,
            );
        }
        let meta = self.reader.metadata();
        let paired_species_count = paired_msa.map_or(0, |p| p.rows.len());
        let operon_pair_count = paired_msa.map_or(0, |p| {
            p.rows
                .iter()
                .filter(|row| {
                    row.member_seq_ids.len() >= 2
                        && row.member_seq_ids.windows(2).all(|w| {
                            let ra = meta.accession_rank(w[0]).unwrap_or_else(|| w[0].get());
                            let rb = meta.accession_rank(w[1]).unwrap_or_else(|| w[1].get());
                            ra.abs_diff(rb) <= 10 || w[0].get().abs_diff(w[1].get()) <= 10
                        })
                })
                .count()
        });

        let has_intracellular = chains.iter().any(|c| {
            c.compartment_hints.iter().any(|loc| {
                let l = loc.to_ascii_lowercase();
                l.contains("cytoplasm") || l.contains("cytosol") || l.contains("nucleus")
            })
        });
        let has_extracellular = chains.iter().any(|c| {
            c.compartment_hints.iter().any(|loc| {
                let l = loc.to_ascii_lowercase();
                l.contains("secreted") || l.contains("extracellular") || l.contains("periplasm")
            })
        });

        if has_intracellular && has_extracellular {
            (
                "warn".to_owned(),
                true,
                "Compartment mismatch across chains (intracellular cytoplasm/nucleus vs. secreted/extracellular); verify biological co-localization.".to_owned(),
                paired_species_count,
                operon_pair_count,
            )
        } else if paired_species_count == 0 {
            (
                "warn".to_owned(),
                false,
                "0 shared species found in paired MSA (pair.a3m); chains may not co-evolve in the same organism.".to_owned(),
                0,
                0,
            )
        } else {
            (
                "pass".to_owned(),
                false,
                format!(
                    "{paired_species_count} species-paired ortholog rows ({operon_pair_count} operon-proximal pairs, rank delta <= 10)."
                ),
                paired_species_count,
                operon_pair_count,
            )
        }
    }

    fn evaluate_stage3_cofactors(chains: &[ChainViabilityDto]) -> (String, Vec<String>) {
        let mut all_cofactors = Vec::new();
        for c in chains {
            for cf in &c.cofactor_hints {
                if !all_cofactors.contains(cf) {
                    all_cofactors.push(cf.clone());
                }
            }
        }
        let status = if all_cofactors.iter().any(|c| !c.starts_with("EC ")) {
            "warn".to_owned()
        } else {
            "pass".to_owned()
        };
        (status, all_cofactors)
    }

    fn evaluate_stage5_pdb_novelty(
        num_chains: usize,
        per_chain_hits: &[Vec<P3dStructuralSearchHitDto>],
    ) -> (String, String, Vec<SharedPdbAssemblyDto>) {
        if num_chains <= 1 {
            return Self::evaluate_monomer_pdb_novelty(
                per_chain_hits.first().map_or(&[], Vec::as_slice),
            );
        }
        let mut by_stem: std::collections::BTreeMap<String, SharedPdbAssemblyDto> =
            std::collections::BTreeMap::new();
        for (chain_idx, hits) in per_chain_hits.iter().enumerate() {
            for hit in hits {
                let stem =
                    normalize_colabfold_template_id(hit_raw_accession_source(hit), hit.chain_id);
                if stem.len() != 4 {
                    continue;
                }
                let entry = by_stem
                    .entry(stem.to_ascii_uppercase())
                    .or_insert_with_key(|pdb_id| SharedPdbAssemblyDto {
                        pdb_id: pdb_id.clone(),
                        matched_chains: Vec::new(),
                        template_accessions: Vec::new(),
                        max_pct_id_1d: 0,
                        max_tm_score: 0.0,
                    });
                if !entry.matched_chains.contains(&chain_idx) {
                    entry.matched_chains.push(chain_idx);
                }
                if !entry.template_accessions.contains(&hit.accession) {
                    entry.template_accessions.push(hit.accession.clone());
                }
                entry.max_pct_id_1d = entry.max_pct_id_1d.max(hit.pct_id_1d);
                entry.max_tm_score = entry.max_tm_score.max(hit.tm_score);
            }
        }
        let mut shared: Vec<SharedPdbAssemblyDto> = by_stem
            .into_values()
            .filter(|a| a.matched_chains.len() >= 2)
            .collect();
        shared.sort_by(|a, b| {
            b.matched_chains
                .len()
                .cmp(&a.matched_chains.len())
                .then_with(|| b.max_pct_id_1d.cmp(&a.max_pct_id_1d))
                .then_with(|| b.max_tm_score.total_cmp(&a.max_tm_score))
        });
        shared.truncate(8);

        if let Some(top) = shared.first() {
            if top.matched_chains.len() == num_chains && top.max_pct_id_1d >= 70 {
                (
                    "already_solved".to_owned(),
                    format!(
                        "Experimental PDB co-complex {} already spans all {} chains at {}% max sequence identity.",
                        top.pdb_id, num_chains, top.max_pct_id_1d
                    ),
                    shared,
                )
            } else {
                (
                    "homolog_complex_known".to_owned(),
                    format!(
                        "{} homologous multi-chain PDB complex(es) found (top: {} spanning {}/{} chains at {}% max identity).",
                        shared.len(),
                        top.pdb_id,
                        top.matched_chains.len(),
                        num_chains,
                        top.max_pct_id_1d
                    ),
                    shared,
                )
            }
        } else {
            (
                "novel_complex".to_owned(),
                "No shared experimental PDB assembly spans multiple query chains (novel quaternary interface candidate).".to_owned(),
                shared,
            )
        }
    }

    fn evaluate_monomer_pdb_novelty(
        hits: &[P3dStructuralSearchHitDto],
    ) -> (String, String, Vec<SharedPdbAssemblyDto>) {
        let mut assemblies = Vec::new();
        for hit in hits {
            let stem = normalize_colabfold_template_id(hit_raw_accession_source(hit), hit.chain_id);
            if stem.len() != 4 {
                continue;
            }
            let pdb_id = stem.to_ascii_uppercase();
            if assemblies
                .iter()
                .any(|a: &SharedPdbAssemblyDto| a.pdb_id == pdb_id)
            {
                continue;
            }
            assemblies.push(SharedPdbAssemblyDto {
                pdb_id,
                matched_chains: vec![0],
                template_accessions: vec![hit.accession.clone()],
                max_pct_id_1d: hit.pct_id_1d,
                max_tm_score: hit.tm_score,
            });
            if assemblies.len() >= 3 {
                break;
            }
        }
        if let Some(top) = assemblies.first() {
            if top.max_pct_id_1d >= 85 {
                (
                    "already_solved".to_owned(),
                    format!(
                        "Experimental PDB structure {} already covers monomer at {}% sequence identity.",
                        top.pdb_id, top.max_pct_id_1d
                    ),
                    assemblies,
                )
            } else {
                (
                    "homolog_complex_known".to_owned(),
                    format!(
                        "Homologous experimental PDB template {} available ({}% sequence identity).",
                        top.pdb_id, top.max_pct_id_1d
                    ),
                    assemblies,
                )
            }
        } else {
            (
                "novel_monomer".to_owned(),
                "No close experimental PDB template found in .p3d structure vault.".to_owned(),
                assemblies,
            )
        }
    }

    fn package_colabfold_tarball(
        uniref_a3m: &[u8],
        env_a3m: Option<&[u8]>,
        pair_a3m: Option<&[u8]>,
        pdb70_m8: &[u8],
        template_cifs: &[(String, Vec<u8>)],
    ) -> anyhow::Result<Bytes> {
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
        let manifest_sh = b"#!/bin/sh\n# Synthesized by pvault ColabFold engine\n";
        tar_entries.push(TarArchiveEntry {
            filename: "alis_2302.sh",
            payload: manifest_sh,
        });

        build_colabfold_tar_gz(&tar_entries)
    }

    /// Emits up to `MAX_COLABFOLD_M8_HITS_PER_CHAIN` 13-column `pdb70.m8` rows and up to `MAX_COLABFOLD_CIF_TEMPLATES_PER_CHAIN`
    /// domain-sliced `.cif` chain slices for a single query chain (`INV-CF-QUATERNARY-EXP-5`).
    fn emit_p3d_templates_for_chain(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        hits: &[P3dStructuralSearchHitDto],
        template_mode: ColabFoldTemplateMode,
        pdb70_m8: &mut Vec<u8>,
        pending_cif_slices: &mut Vec<PendingMmcifChainSlice>,
    ) -> bool {
        if hits.is_empty() {
            return false;
        }
        let mut m8_text = String::new();
        let mut emitted_any = false;
        let mut emitted_cifs_for_chain = 0usize;
        for hit in hits {
            let effective_mode = if template_mode == ColabFoldTemplateMode::M8AndCif
                && emitted_cifs_for_chain < MAX_COLABFOLD_CIF_TEMPLATES_PER_CHAIN
            {
                ColabFoldTemplateMode::M8AndCif
            } else {
                ColabFoldTemplateMode::M8Only
            };
            let slices_before = pending_cif_slices.len();
            if Self::emit_p3d_template_hit(
                p3d,
                q_id,
                hit,
                effective_mode,
                &mut m8_text,
                pending_cif_slices,
            ) {
                emitted_any = true;
                if pending_cif_slices.len() > slices_before {
                    emitted_cifs_for_chain += 1;
                }
            }
        }
        if emitted_any {
            pdb70_m8.extend_from_slice(m8_text.as_bytes());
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
            for row in bundle
                .member_rows
                .iter()
                .take(MAX_DIRECT_MEMBER_TEMPLATE_PROBES)
            {
                if buf.primary.len() >= max_direct_candidates {
                    break;
                }
                let row_min_len = if row.header.contains('/') {
                    query_len_u16
                } else {
                    min_template_len
                };
                let matched_by_acc =
                    p3d.resolve_matching_chain_ids_for_accession(&row.header, row_min_len);
                if !matched_by_acc.is_empty() {
                    buf.extend(matched_by_acc);
                    continue;
                }
                ungapped_member.clear();
                for &b in &row.a3m_ascii {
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
            let score_fn = |h: &P3dStructuralSearchHitDto| -> f32 {
                let cov_factor = (f32::from(h.cov_query.max(20)) / 100.0).clamp(0.2, 1.0);
                let plddt_bonus = if h.mean_plddt >= 70 { 1.05 } else { 1.0 };
                let bit_term = (h.bit_score.max(0.0) / 250.0).min(1.5);
                (h.tm_score.max(0.05) * 2.0 + bit_term) * cov_factor * plddt_bonus
            };
            let sa = score_fn(a);
            let sb = score_fn(b);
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
        let target_len = query_residues.len();
        let try_unpack_len_matched = |cid: P3dChainId| {
            p3d.unpack_chain_3di(cid)
                .ok()
                .filter(|s3di| s3di.len() == target_len)
        };
        if let Some(s3di) = direct_cids.iter().copied().find_map(try_unpack_len_matched) {
            return ColabFoldTemplateSearchSeed::StructuralProfile(s3di);
        }
        let query_len_u16 = u16::try_from(target_len).unwrap_or(u16::MAX);
        for cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
            query_residues,
        ))) {
            if let Some(s3di) = try_unpack_len_matched(cid) {
                return ColabFoldTemplateSearchSeed::StructuralProfile(s3di);
            }
        }
        for cid in p3d.resolve_matching_chain_ids_for_accession(q_id, query_len_u16) {
            if let Some(s3di) = try_unpack_len_matched(cid) {
                return ColabFoldTemplateSearchSeed::StructuralProfile(s3di);
            }
        }
        if let Some(bundle) = msa_bundle {
            for c_hit in bundle.matched_clusters.iter().take(16) {
                if let Ok(c_acc) = self.reader.metadata().get_accession(c_hit.centroid_seq_id) {
                    for cid in p3d.resolve_matching_chain_ids_for_accession(&c_acc, query_len_u16) {
                        if let Some(s3di) = try_unpack_len_matched(cid) {
                            return ColabFoldTemplateSearchSeed::StructuralProfile(s3di);
                        }
                    }
                }
            }
        }
        // Fallback: if a direct candidate chain has a near-full-length 3Di profile (within ±6 residues of target_len),
        // adapt it to `target_len` (padding missing terminal residues with `State3Di::Unknown`) so Stage-0
        // `Syncmer3DiIndex` shortlisting remains active when crystal structures have minor terminal indels.
        for &cid in direct_cids {
            if let Ok(mut s3di) = p3d.unpack_chain_3di(cid)
                && s3di.len().abs_diff(target_len) <= 6
            {
                if s3di.len() > target_len {
                    s3di.truncate(target_len);
                } else if s3di.len() < target_len {
                    s3di.resize(target_len, pvault_core::types::State3Di::Unknown);
                }
                return ColabFoldTemplateSearchSeed::StructuralProfile(s3di);
            }
        }
        ColabFoldTemplateSearchSeed::SequenceOnly
    }

    fn resolve_p3d_template_hits(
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
                        states_3di,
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

    fn emit_p3d_template_hit(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        q_id: &str,
        hit: &P3dStructuralSearchHitDto,
        template_mode: ColabFoldTemplateMode,
        m8_text: &mut String,
        pending_cif_slices: &mut Vec<PendingMmcifChainSlice>,
    ) -> bool {
        let Some(cid) = P3dChainId::new(hit.chain_id) else {
            return false;
        };
        let raw_id_src = hit_raw_accession_source(hit);
        let (template_id, pdb_chain_id) =
            split_colabfold_template_and_chain(raw_id_src, hit.chain_id);

        if template_mode == ColabFoldTemplateMode::M8AndCif {
            let Ok((full_frame, mean_plddt, _src)) = p3d.load_state0_frame(cid) else {
                return false;
            };
            let full_len = full_frame.len();
            if full_len == 0 {
                return false;
            }
            let full_res = p3d
                .unpack_chain_residues(cid)
                .ok()
                .filter(|v| v.len() == full_len)
                .unwrap_or_else(|| vec![Residue::A; full_len]);

            let t_start_1 = hit.target_start.max(1) as usize;
            let t_end_1 = (hit.target_end as usize).clamp(t_start_1, full_len);
            let slice_range = (t_start_1 - 1)..t_end_1;

            let (sliced_res, sliced_frame, span_start_1based) = if slice_range.len() >= 3
                && slice_range.len() < full_len
                && let Ok((sr, sf)) = full_frame.slice_domain(&full_res, slice_range)
            {
                (sr, sf, hit.target_start.max(1))
            } else {
                (full_res, full_frame, 1u16)
            };

            pending_cif_slices.push(PendingMmcifChainSlice {
                template_id: template_id.clone(),
                pdb_chain_id: pdb_chain_id.clone(),
                accession: hit.accession.clone(),
                description: hit.description.clone(),
                residues: sliced_res,
                frame: sliced_frame,
                span_start_1based,
                mean_plddt,
            });
        } else if p3d
            .index_view()
            .chains()
            .get(hit.chain_id as usize)
            .is_none_or(|e| e.span_len == 0)
        {
            return false;
        }

        let fident = f32::from(hit.pct_id_1d.max(hit.pct_id_3di)) / 100.0;
        let aln_len = u32::from(
            hit.target_end
                .saturating_sub(hit.target_start)
                .saturating_add(1)
                .max(1),
        );
        let mismatches = (aln_len * u32::from(100u8.saturating_sub(hit.pct_id_1d))) / 100;
        let q_start = hit.query_start.max(1);
        let q_end = hit.query_end.max(q_start);
        let t_start = hit.target_start.max(1);
        let t_end = hit.target_end.max(t_start);
        let fallback_cigar;
        let cigar_str = if hit.cigar.is_empty() {
            fallback_cigar = format!("{aln_len}M");
            fallback_cigar.as_str()
        } else {
            hit.cigar.as_str()
        };

        let _ = writeln!(
            m8_text,
            "{q_id}\t{template_id}_{pdb_chain_id}\t{fident:.3}\t{aln_len}\t{mismatches}\t0\t{q_start}\t{q_end}\t{t_start}\t{t_end}\t{:.2e}\t{:.1}\t{cigar_str}",
            hit.e_value, hit.bit_score
        );
        true
    }
}

struct PendingMmcifChainSlice {
    template_id: String,
    pdb_chain_id: String,
    accession: String,
    description: String,
    residues: Vec<Residue>,
    frame: AnchoredTorsionFrame,
    span_start_1based: u16,
    mean_plddt: u8,
}

fn extract_bracket_tag(text: &str, key_eq: &str) -> Option<String> {
    let bracket_key = format!("[{key_eq}");
    let start = text.find(&bracket_key)? + bracket_key.len();
    let rest = &text[start..];
    let end = rest.find(']')?;
    let val = rest[..end].trim();
    (!val.is_empty()).then(|| val.to_owned())
}

fn hit_raw_accession_source(hit: &P3dStructuralSearchHitDto) -> &str {
    if hit.accession.is_empty() {
        hit.secondary_accession.as_deref().unwrap_or("")
    } else {
        hit.accession.as_str()
    }
}

fn template_hit_composite_score(h: &P3dStructuralSearchHitDto) -> f32 {
    let cov_factor = (f32::from(h.cov_query.max(20)) / 100.0).clamp(0.2, 1.0);
    let plddt_bonus = if h.mean_plddt >= 70 { 1.05 } else { 1.0 };
    let bit_term = (h.bit_score.max(0.0) / 250.0).min(1.5);
    (h.tm_score.max(0.05) * 2.0 + bit_term) * cov_factor * plddt_bonus
}

/// Identifies 4-character experimental PDB stems (`template_id.len() == 4`) that appear across `>= 2` query chains
/// in a multimer request and boosts their composite ranking score (`1.35x`) so shared quaternary complexes float
/// to the top of each participating chain's template list (`INV-CF-QUATERNARY-EXP-5`).
fn boost_shared_quaternary_template_hits(per_chain_hits: &mut [Vec<P3dStructuralSearchHitDto>]) {
    let mut stem_chain_mask: std::collections::HashMap<String, u64> =
        std::collections::HashMap::new();
    for (chain_idx, hits) in per_chain_hits.iter().enumerate() {
        let bit = 1u64 << (chain_idx.min(63));
        for hit in hits {
            let stem = normalize_colabfold_template_id(hit_raw_accession_source(hit), hit.chain_id);
            if stem.len() == 4 {
                *stem_chain_mask.entry(stem).or_insert(0) |= bit;
            }
        }
    }
    let shared_stems: HashSet<String> = stem_chain_mask
        .into_iter()
        .filter_map(|(stem, mask)| (mask.count_ones() >= 2).then_some(stem))
        .collect();
    if shared_stems.is_empty() {
        return;
    }

    for hits in per_chain_hits {
        hits.sort_by(|a, b| {
            let stem_a = normalize_colabfold_template_id(hit_raw_accession_source(a), a.chain_id);
            let stem_b = normalize_colabfold_template_id(hit_raw_accession_source(b), b.chain_id);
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

/// Coalesces domain-sliced `.cif` chain slices sharing a `template_id` across query chains into a single
/// multi-chain `<template_id>.cif` via [`format_multichain_mmcif_template`] (`INV-CF-QUATERNARY-EXP-5`).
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
        let mut first_slice: Option<&PendingMmcifChainSlice> = None;
        for s in slices.iter().filter(|s| s.template_id == tid) {
            if chain_specs.iter().any(|c| c.chain_id == s.pdb_chain_id) {
                continue;
            }
            if first_slice.is_none() {
                first_slice = Some(s);
            }
            chain_specs.push(MmcifChainSliceSpec {
                chain_id: &s.pdb_chain_id,
                accession: &s.accession,
                description: &s.description,
                residues: &s.residues,
                frame: &s.frame,
                span_start_1based: s.span_start_1based,
                mean_plddt: s.mean_plddt,
            });
        }
        let Some(first) = first_slice else {
            continue;
        };
        let cif_res = if chain_specs.len() == 1 {
            format_mmcif_template(&MmcifTemplateExportSpec {
                template_id: tid,
                chain_id: chain_specs[0].chain_id,
                accession: &first.accession,
                description: &first.description,
                residues: chain_specs[0].residues,
                frame: chain_specs[0].frame,
                span_start_1based: chain_specs[0].span_start_1based,
                mean_plddt: chain_specs[0].mean_plddt,
            })
        } else {
            format_multichain_mmcif_template(tid, &chain_specs)
        };
        if let Ok(cif_str) = cif_res {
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
            mean_plddt: 90,
            source: "WwPdb".to_owned(),
            license: "CC0".to_owned(),
            alignment_score: 100,
            bit_score,
            e_value: 1e-20,
            pct_id_1d: 80,
            pct_id_3di: 80,
            cov_query: 95,
            cov_target: 95,
            query_start: 1,
            query_end: 50,
            target_start: 1,
            target_end: 50,
            cigar: "50M".to_owned(),
            tm_score: 0.85,
            superposed_rmsd_angstroms: Some(1.0),
            lddt: Some(0.9),
            fold_similarity_class: "SameFold".to_owned(),
        };

        let mut per_chain = vec![
            vec![
                make_hit(1, "9ZZZ_A", 200.0), // monomeric hit with slightly higher raw bit_score
                make_hit(2, "1GLA_A", 180.0), // shared complex chain A
            ],
            vec![
                make_hit(3, "8YYY_A", 200.0), // monomeric hit with slightly higher raw bit_score
                make_hit(4, "1GLA_B", 180.0), // shared complex chain B
            ],
        ];

        boost_shared_quaternary_template_hits(&mut per_chain);
        assert_eq!(per_chain[0][0].accession, "1GLA_A");
        assert_eq!(per_chain[1][0].accession, "1GLA_B");
    }

    #[test]
    fn coalesce_pending_cif_slices_merges_distinct_chains_into_single_cif() {
        let residues = vec![Residue::A; 6];
        let angles = vec![(-1.0f32, -0.7f32, std::f32::consts::PI); 6];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
        let frame =
            AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("valid frame");

        let slices = vec![
            PendingMmcifChainSlice {
                template_id: "1gla".to_owned(),
                pdb_chain_id: "A".to_owned(),
                accession: "1GLA_A".to_owned(),
                description: "IIA-Glc".to_owned(),
                residues: residues.clone(),
                frame: frame.clone(),
                span_start_1based: 1,
                mean_plddt: 90,
            },
            PendingMmcifChainSlice {
                template_id: "1gla".to_owned(),
                pdb_chain_id: "B".to_owned(),
                accession: "1GLA_B".to_owned(),
                description: "HPr".to_owned(),
                residues,
                frame,
                span_start_1based: 1,
                mean_plddt: 88,
            },
        ];

        let cifs = coalesce_pending_cif_slices(&slices);
        assert_eq!(cifs.len(), 1);
        assert_eq!(cifs[0].0, "1gla.cif");
        let cif_text = String::from_utf8_lossy(&cifs[0].1);
        assert!(cif_text.contains(" A 1 1 ? "));
        assert!(cif_text.contains(" B 2 1 ? "));
    }
}
