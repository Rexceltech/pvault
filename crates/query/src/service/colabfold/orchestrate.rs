//! Multi-Phase `ColabFold` Archive Orchestration (`pvault_query::service::colabfold::orchestrate`).

use super::super::VaultService;
use super::{
    ChainClusterHitCsr, ChainSeedCentroidCsr, ColabFoldArchiveBundle, ColabFoldAuditContext,
    ColabFoldSynthesisOptions, EnvChainArtifacts, MAX_ENV_SEED_CENTROIDS, PairedChainArtifacts,
    PairedSynthesisInput, PrimaryChainArtifacts, RenderedCifEntry, TemplateSeedPolicy,
};
use crate::colabfold::{
    COLABFOLD_ENV_DB_UNMOUNTED_WARNING, ChainQuery, ClonePruneCeiling, ColabFoldA3mWireFormat,
    ColabFoldChainPlan, ColabFoldEnvDbStatus, ColabFoldEnvMode, ColabFoldFilterMode,
    ColabFoldSearchMode, ColabFoldTemplateMode, DEFAULT_MAX_CLUSTERS, DEFAULT_MAX_SEQS_PER_CLUSTER,
    MAX_COLABFOLD_NOFILTER_MSA_ROWS, MultiClusterMsaQuery, MultimerPairCoverage, PairedMsaQuery,
    PairedMsaSynthesisOptions, ParalogPairingStrategy, ParsedFastaChain, SynthesizedMsaBundle,
    TarArchiveEntry, VaultColabFoldExt, build_colabfold_tar_gz, parse_colabfold_fasta,
    synthesize_paired_msa_with_precomputed,
};
use crate::reader::search::{TransitiveClusterHit, VaultSearchExt};
use crate::reader::{MsaHeaderFormat, MsaSubsamplingMode};
use bytes::Bytes;
use core::fmt::Write as _;
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::Percentage;
use pvault_storage::backend::VaultStorage;
use std::collections::HashSet;
use std::num::NonZeroU32;
use std::sync::Arc;

struct PrimaryEnvSynthSpec<'a> {
    parsed_chains: &'a [ParsedFastaChain],
    chain_plan: &'a ColabFoldChainPlan,
    primary_clusters: &'a ChainClusterHitCsr,
    unique_seeds: &'a ChainSeedCentroidCsr,
    opts: ColabFoldSynthesisOptions,
    clone_prune_ceiling: ClonePruneCeiling,
    capped_max_seqs: NonZeroU32,
    per_cluster_cap: NonZeroU32,
}

impl<S: VaultStorage> VaultService<S> {
    /// Synthesizes a complete `api.colabfold.com`-compatible `.tar.gz` bundle (`uniref.a3m`,
    /// optional `bfd.mgnify30.metaeuk30.smag30.a3m`, optional `pair.a3m`, `pdb70.m8`, and `msa.sh`)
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
        self.synthesize_colabfold_with_subsampling_and_clone_prune(
            fasta_q,
            mode,
            max_seqs,
            pairing_strategy,
            subsampling,
            ClonePruneCeiling::default(),
        )
    }

    /// Synthesizes a `ColabFold` archive bundle with explicit [`MsaSubsamplingMode`] and
    /// [`ClonePruneCeiling`] (`INV-E59-MAX-ID-MONOTONIC-5`).
    pub fn synthesize_colabfold_with_subsampling_and_clone_prune(
        &self,
        fasta_q: &str,
        mode: ColabFoldSearchMode,
        max_seqs: NonZeroU32,
        pairing_strategy: ParalogPairingStrategy,
        subsampling: MsaSubsamplingMode,
        clone_prune_ceiling: ClonePruneCeiling,
    ) -> anyhow::Result<ColabFoldArchiveBundle> {
        let env_mode = if self.env_vaults.is_empty() || mode == ColabFoldSearchMode::PairedOnly {
            ColabFoldEnvMode::PrimaryOnly
        } else {
            ColabFoldEnvMode::IncludeEnvDb
        };
        self.synthesize_colabfold_with_options_and_clone_prune(
            fasta_q,
            ColabFoldSynthesisOptions {
                mode,
                env_mode,
                template_mode: ColabFoldTemplateMode::M8AndCif,
                max_seqs,
                pairing_strategy,
                pair_coverage: MultimerPairCoverage::default(),
                filter_mode: ColabFoldFilterMode::default(),
                subsampling,
                pass_mode: HomologSearchPassMode::TwoPassForced,
                template_seed_policy: TemplateSeedPolicy::AllowProjected3DiSeed,
            },
            clone_prune_ceiling,
        )
    }

    /// Synthesizes a `ColabFold` archive bundle with explicit [`ColabFoldSynthesisOptions`].
    pub fn synthesize_colabfold_with_options(
        &self,
        fasta_q: &str,
        opts: ColabFoldSynthesisOptions,
    ) -> anyhow::Result<ColabFoldArchiveBundle> {
        self.synthesize_colabfold_with_options_and_clone_prune(
            fasta_q,
            opts,
            ClonePruneCeiling::default(),
        )
    }

    /// Synthesizes a `ColabFold` archive bundle with explicit [`ColabFoldSynthesisOptions`] and
    /// [`ClonePruneCeiling`] (`INV-E59-MAX-ID-MONOTONIC-5`).
    pub fn synthesize_colabfold_with_options_and_clone_prune(
        &self,
        fasta_q: &str,
        opts: ColabFoldSynthesisOptions,
        clone_prune_ceiling: ClonePruneCeiling,
    ) -> anyhow::Result<ColabFoldArchiveBundle> {
        self.synthesize_colabfold_with_audit_context_and_clone_prune(
            fasta_q,
            opts,
            clone_prune_ceiling,
        )
        .map(|(bundle, _)| bundle)
    }

    /// Synthesizes a `ColabFold` archive bundle together with the intermediate
    /// [`ColabFoldAuditContext`] required for downstream construct viability auditing.
    pub fn synthesize_colabfold_with_audit_context(
        &self,
        fasta_q: &str,
        opts: ColabFoldSynthesisOptions,
    ) -> anyhow::Result<(ColabFoldArchiveBundle, ColabFoldAuditContext)> {
        self.synthesize_colabfold_with_audit_context_and_clone_prune(
            fasta_q,
            opts,
            ClonePruneCeiling::default(),
        )
    }

    fn synthesize_colabfold_with_audit_context_and_clone_prune(
        &self,
        fasta_q: &str,
        mut opts: ColabFoldSynthesisOptions,
        clone_prune_ceiling: ClonePruneCeiling,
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
        let chain_plan = ColabFoldChainPlan::from_parsed_chains(&parsed_chains);
        let row_ceiling = opts.filter_mode.max_msa_rows();
        let capped_max_seqs =
            NonZeroU32::new(opts.max_seqs.get().min(row_ceiling)).unwrap_or(NonZeroU32::MIN);
        let per_cluster_cap = match opts.filter_mode {
            ColabFoldFilterMode::Filtered => DEFAULT_MAX_SEQS_PER_CLUSTER,
            ColabFoldFilterMode::NoFilter => NonZeroU32::new(MAX_COLABFOLD_NOFILTER_MSA_ROWS)
                .unwrap_or(DEFAULT_MAX_SEQS_PER_CLUSTER),
        };

        let want_unpaired = matches!(
            opts.mode,
            ColabFoldSearchMode::UnpairedOnly | ColabFoldSearchMode::UnpairedAndPaired
        );
        let env_db_status = if want_unpaired {
            ColabFoldEnvDbStatus::resolve(opts.env_mode, !self.env_vaults.is_empty())
        } else {
            ColabFoldEnvDbStatus::NotRequested
        };
        let want_env_search = env_db_status == ColabFoldEnvDbStatus::Mounted;

        let (primary_clusters, unique_seeds) = if want_unpaired {
            self.search_primary_chain_clusters_and_seeds(
                &parsed_chains,
                &chain_plan,
                want_env_search,
                opts.pass_mode,
            )?
        } else {
            (
                ChainClusterHitCsr::default(),
                ChainSeedCentroidCsr::default(),
            )
        };

        let (primary, env_artifacts) =
            self.synthesize_primary_and_env_artifacts(&PrimaryEnvSynthSpec {
                parsed_chains: &parsed_chains,
                chain_plan: &chain_plan,
                primary_clusters: &primary_clusters,
                unique_seeds: &unique_seeds,
                opts,
                clone_prune_ceiling,
                capped_max_seqs,
                per_cluster_cap,
            })?;

        // Synthesize paired MSA strictly on the primary reader (`INV-PAIRING-PRIMARY-ONLY`)
        let paired_artifacts = self.synthesize_paired_a3m(&PairedSynthesisInput {
            parsed_chains: &parsed_chains,
            chain_plan: &chain_plan,
            primary_clusters: &primary_clusters,
            primary_bundles: &primary.primary_bundles,
            opts,
            capped_max_seqs,
        })?;

        let tarball_gz = Self::package_colabfold_tarball(
            opts.mode,
            env_db_status,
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
            env_db_status,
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
        spec: &PrimaryEnvSynthSpec<'_>,
    ) -> anyhow::Result<(PrimaryChainArtifacts, Option<EnvChainArtifacts>)> {
        let want_unpaired = matches!(
            spec.opts.mode,
            ColabFoldSearchMode::UnpairedOnly | ColabFoldSearchMode::UnpairedAndPaired
        );
        let want_env_output = want_unpaired && spec.opts.env_mode == ColabFoldEnvMode::IncludeEnvDb;
        let want_env_search = want_env_output && !self.env_vaults.is_empty();

        let (primary_res, env_res) = if want_env_search {
            rayon::join(
                || self.expand_and_finalize_primary_chains(spec, want_unpaired),
                || self.synthesize_env_a3m(spec).map(Some),
            )
        } else {
            let env_stub = want_env_output
                .then(|| Self::synthesize_query_only_env_stub(spec.parsed_chains, spec.chain_plan));
            (
                self.expand_and_finalize_primary_chains(spec, want_unpaired),
                Ok(env_stub),
            )
        };
        Ok((primary_res?, env_res?))
    }

    /// Emits a valid NUL-framed query-only `bfd.mgnify30.metaeuk30.smag30.a3m` stub when `env`
    /// was requested on wire but no environmental companion vaults are attached
    /// (`INV-CF-ENV-STUB-TAR-NUL-2`, `INV-COLABFOLD-TAR-NUL-1`).
    fn synthesize_query_only_env_stub(
        parsed_chains: &[ParsedFastaChain],
        chain_plan: &ColabFoldChainPlan,
    ) -> EnvChainArtifacts {
        let total_res: usize = parsed_chains.iter().map(|c| c.residues.len()).sum();
        let mut standalone_env_a3m = Vec::with_capacity(total_res + parsed_chains.len() * 32);
        let mut tar_env_a3m = Vec::with_capacity(total_res + parsed_chains.len() * 16);
        let mut hdr_scratch = String::with_capacity(32);

        for (chain_idx, chain) in parsed_chains.iter().enumerate() {
            let q_id = chain_plan.q_id(chain_idx);
            let query_ascii: Vec<u8> = chain.residues.iter().map(|r| r.to_ascii_upper()).collect();
            let header = if chain.header.is_empty() {
                "101"
            } else {
                chain.header.as_str()
            };

            hdr_scratch.clear();
            let _ = write!(hdr_scratch, "#{}\t1\n>{header}\n", query_ascii.len());
            standalone_env_a3m.extend_from_slice(hdr_scratch.as_bytes());
            standalone_env_a3m.extend_from_slice(&query_ascii);
            standalone_env_a3m.push(b'\n');

            hdr_scratch.clear();
            let _ = writeln!(hdr_scratch, ">{q_id}");
            tar_env_a3m.extend_from_slice(hdr_scratch.as_bytes());
            tar_env_a3m.extend_from_slice(&query_ascii);
            tar_env_a3m.push(b'\n');
            tar_env_a3m.push(b'\0');
        }

        EnvChainArtifacts {
            standalone_env_a3m,
            tar_env_a3m,
        }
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

    /// Searches primary clusters and optional environmental seed centroids strictly once per unique
    /// sequence (`O(U)`), remapping matched cluster hits onto every chain index (`INV-CF-CHAIN-PLAN-DEDUP-4`).
    pub(super) fn search_primary_chain_clusters_and_seeds(
        &self,
        parsed_chains: &[ParsedFastaChain],
        chain_plan: &ColabFoldChainPlan,
        extract_seeds: bool,
        pass_mode: HomologSearchPassMode,
    ) -> anyhow::Result<(ChainClusterHitCsr, ChainSeedCentroidCsr)> {
        let unique_reps = chain_plan.unique_rep_chain_indices();
        let mut unique_hits: Vec<Vec<TransitiveClusterHit>> = Vec::with_capacity(unique_reps.len());
        let mut unique_seeds = if extract_seeds {
            ChainSeedCentroidCsr::with_chain_capacity_and_hint(
                unique_reps.len(),
                MAX_ENV_SEED_CENTROIDS,
            )
        } else {
            ChainSeedCentroidCsr::default()
        };
        for &rep_idx in unique_reps {
            let chain = &parsed_chains[rep_idx];
            let mut q_spec = MultiClusterMsaQuery::new(&chain.header, &chain.residues);
            q_spec.max_clusters = DEFAULT_MAX_CLUSTERS;
            q_spec.pass_mode = pass_mode;
            let matched = self.reader.search_chain_homologous_clusters(&q_spec)?;
            if extract_seeds {
                unique_seeds.push_chain_hits(self.reader.extract_seed_centroids(
                    &chain.residues,
                    &matched,
                    MAX_ENV_SEED_CENTROIDS,
                ));
            }
            unique_hits.push(matched);
        }

        let mut clusters =
            ChainClusterHitCsr::with_chain_capacity_and_hint(parsed_chains.len(), 512);
        for chain_idx in 0..parsed_chains.len() {
            let u_idx = chain_plan.unique_seq_idx(chain_idx);
            clusters.push_chain_hits(unique_hits[u_idx].iter().cloned());
        }
        Ok((clusters, unique_seeds))
    }

    fn expand_and_finalize_primary_chains(
        &self,
        spec: &PrimaryEnvSynthSpec<'_>,
        want_unpaired: bool,
    ) -> anyhow::Result<PrimaryChainArtifacts> {
        let parsed_chains = spec.parsed_chains;
        let chain_plan = spec.chain_plan;
        let mut primary_bundles = Vec::with_capacity(if want_unpaired {
            parsed_chains.len()
        } else {
            0
        });
        if want_unpaired {
            let unique_reps = chain_plan.unique_rep_chain_indices();
            let mut unique_bundles: Vec<Arc<SynthesizedMsaBundle>> =
                Vec::with_capacity(unique_reps.len());
            for &rep_idx in unique_reps {
                let chain = &parsed_chains[rep_idx];
                let mut q_spec = MultiClusterMsaQuery::new(&chain.header, &chain.residues);
                q_spec.max_total_seqs = spec.capped_max_seqs;
                q_spec.max_seqs_per_cluster = spec.per_cluster_cap;
                q_spec.max_clusters = DEFAULT_MAX_CLUSTERS;
                q_spec.subsampling = spec.opts.subsampling;
                q_spec.filter_mode = spec.opts.filter_mode;
                q_spec.clone_prune_ceiling = spec.clone_prune_ceiling;
                q_spec.pass_mode = spec.opts.pass_mode;
                let matched = spec.primary_clusters.hits_for_chain(rep_idx).to_vec();
                let bundle = self
                    .reader
                    .synthesize_query_msa_from_clusters(&q_spec, matched)?;
                unique_bundles.push(Arc::new(bundle));
            }
            for chain_idx in 0..parsed_chains.len() {
                let u_idx = chain_plan.unique_seq_idx(chain_idx);
                primary_bundles.push(Arc::clone(&unique_bundles[u_idx]));
            }
        }
        Ok(self.finalize_primary_chain_artifacts(spec, primary_bundles, want_unpaired))
    }

    fn finalize_primary_chain_artifacts(
        &self,
        spec: &PrimaryEnvSynthSpec<'_>,
        primary_bundles: Vec<Arc<SynthesizedMsaBundle>>,
        want_unpaired: bool,
    ) -> PrimaryChainArtifacts {
        let parsed_chains = spec.parsed_chains;
        let chain_plan = spec.chain_plan;
        let mut standalone_uniref_a3m = Vec::new();
        let mut tar_uniref_a3m = Vec::new();
        if want_unpaired {
            for (chain_idx, bundle) in primary_bundles.iter().enumerate() {
                let q_id = chain_plan.q_id(chain_idx);
                let header = parsed_chains
                    .get(chain_idx)
                    .map_or(bundle.query_header.as_str(), |c| c.header.as_str());
                let standalone_bytes = bundle.to_standalone_a3m_bytes_for_header(header);
                standalone_uniref_a3m.extend_from_slice(&standalone_bytes);
                let tar_bytes = bundle.to_tar_nul_section_bytes(q_id);
                tar_uniref_a3m.extend_from_slice(&tar_bytes);
            }
        }

        let templates = self.synthesize_templates_for_chains(
            parsed_chains,
            chain_plan,
            &primary_bundles,
            want_unpaired,
            spec.opts.template_mode,
            spec.opts.template_seed_policy,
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

    fn synthesize_env_a3m(
        &self,
        spec: &PrimaryEnvSynthSpec<'_>,
    ) -> anyhow::Result<EnvChainArtifacts> {
        let parsed_chains = spec.parsed_chains;
        let chain_plan = spec.chain_plan;
        let max_env_rows = spec.capped_max_seqs.get() as usize;
        let env_pass_mode = match spec.opts.pass_mode {
            HomologSearchPassMode::SinglePassFast => HomologSearchPassMode::SinglePassFast,
            HomologSearchPassMode::TwoPassAdaptive
            | HomologSearchPassMode::TwoPassForced
            | HomologSearchPassMode::ThreePassIterative => {
                HomologSearchPassMode::ThreePassIterative
            }
        };

        let unique_reps = chain_plan.unique_rep_chain_indices();
        let mut unique_env_bundles: Vec<Option<SynthesizedMsaBundle>> =
            Vec::with_capacity(unique_reps.len());
        for (u_idx, &rep_idx) in unique_reps.iter().enumerate() {
            let chain = &parsed_chains[rep_idx];
            let ext_seeds = spec.unique_seeds.hits_for_chain(u_idx);
            let mut merged_bundle: Option<SynthesizedMsaBundle> = None;
            let mut seen_headers: HashSet<String> = HashSet::new();
            for env_reader in &self.env_vaults {
                let mut q_spec = MultiClusterMsaQuery::new(&chain.header, &chain.residues);
                q_spec.max_total_seqs = spec.capped_max_seqs;
                q_spec.max_seqs_per_cluster = spec.per_cluster_cap;
                q_spec.max_clusters = DEFAULT_MAX_CLUSTERS;
                q_spec.subsampling = MsaSubsamplingMode::TopIdentity;
                q_spec.filter_mode = spec.opts.filter_mode;
                q_spec.clone_prune_ceiling = spec.clone_prune_ceiling;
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
                if spec.opts.filter_mode == ColabFoldFilterMode::Filtered {
                    bundle.member_slab = crate::reader::subsample_exported_a3m_slab(
                        bundle.member_slab,
                        spec.opts.subsampling,
                    );
                }
                unique_env_bundles.push(Some(bundle));
            } else {
                unique_env_bundles.push(None);
            }
        }

        let mut standalone_env_a3m = Vec::new();
        let mut tar_env_a3m = Vec::new();
        for (chain_idx, chain) in parsed_chains.iter().enumerate() {
            let u_idx = chain_plan.unique_seq_idx(chain_idx);
            if let Some(ref bundle) = unique_env_bundles[u_idx] {
                let q_id = chain_plan.q_id(chain_idx);
                let standalone_bytes = bundle.to_standalone_a3m_bytes_for_header(&chain.header);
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
        let pair_options = PairedMsaSynthesisOptions {
            pair_coverage: input.opts.pair_coverage,
            filter_mode: input.opts.filter_mode,
        };
        let paired_msa = synthesize_paired_msa_with_precomputed(
            &self.reader,
            &pair_spec,
            pair_options,
            precomputed_hits,
            &pssm_refs,
        )?;
        let standalone_pair_a3m =
            paired_msa.to_wire_bytes(ColabFoldA3mWireFormat::StandaloneCardinalityA3m);
        let disjoint_q_ids = input.chain_plan.disjoint_q_ids();
        let tar_pair_a3m = paired_msa.to_tar_nul_sections_bytes(&disjoint_q_ids);
        Ok(Some(PairedChainArtifacts {
            standalone_pair_a3m,
            tar_pair_a3m,
            paired_msa,
        }))
    }

    fn package_colabfold_tarball(
        mode: ColabFoldSearchMode,
        env_db_status: ColabFoldEnvDbStatus,
        uniref_a3m: &[u8],
        env_a3m: Option<&[u8]>,
        pair_a3m: Option<&[u8]>,
        pdb70_m8: &[u8],
        template_cifs: &[RenderedCifEntry],
    ) -> anyhow::Result<Bytes> {
        let degraded_buf: String;
        let manifest_sh: &[u8] = if env_db_status.is_unmounted_degraded() {
            degraded_buf = format!(
                "#!/bin/sh\n# Synthesized by pvault ColabFold engine\n# NOTE: {COLABFOLD_ENV_DB_UNMOUNTED_WARNING}\n"
            );
            degraded_buf.as_bytes()
        } else {
            b"#!/bin/sh\n# Synthesized by pvault ColabFold engine\n"
        };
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
        for cif in template_cifs {
            tar_entries.push(TarArchiveEntry {
                filename: cif.filename.as_str(),
                payload: cif.bytes.as_slice(),
            });
        }
        tar_entries.push(TarArchiveEntry {
            filename: "msa.sh",
            payload: manifest_sh,
        });

        build_colabfold_tar_gz(&tar_entries)
    }
}
