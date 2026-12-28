//! Multi-Phase `ColabFold` Archive Orchestration (`pvault_query::service::colabfold::orchestrate`).

use super::super::VaultService;
use super::chain_cache::{
    ActiveChainCache, Layer1PrimarySearchValue, Layer2SynthKnobs, SubsamplingKey,
    env_vaults_fingerprint,
};
use super::templates::ChainTemplateSynthContext;
use super::{
    ChainClusterHitCsr, ChainSeedCentroidCsr, ColabFoldArchiveBundle, ColabFoldAuditContext,
    ColabFoldSynthesisOptions, EnvChainArtifacts, MAX_ENV_SEED_CENTROIDS, MsaQcSummary,
    PairedChainArtifacts, PairedSynthesisInput, PrimaryChainArtifacts, RenderedCifEntry,
    TemplateSeedPolicy,
};
use crate::colabfold::{
    COLABFOLD_ENV_DB_UNMOUNTED_WARNING, ChainQuery, ClonePruneCeiling, ColabFoldA3mWireFormat,
    ColabFoldChainPlan, ColabFoldEnvDbStatus, ColabFoldEnvMode, ColabFoldFilterMode,
    ColabFoldSearchMode, ColabFoldTemplateMode, DEFAULT_MAX_CLUSTERS, DEFAULT_MAX_SEQS_PER_CLUSTER,
    MAX_COLABFOLD_NOFILTER_MSA_ROWS, MultiClusterMsaQuery, MultimerPairCoverage,
    PairedDedupOutcome, PairedMsaQuery, PairedMsaSynthesisOptions, ParalogPairingStrategy,
    ParsedFastaChain, PrecomputedPssm, SynthesizedMsaBundle, SynthesizedPairedMsa, TarArchiveEntry,
    UngappedChainArena, VaultColabFoldExt, build_cluster_expansion_pssm, build_colabfold_tar_gz,
    parse_colabfold_fasta, synthesize_paired_msa_with_precomputed,
    synthesize_query_msa_from_clusters_with_pssm,
};
use crate::reader::search::{SeedCentroidEntry, TransitiveClusterHit, VaultSearchExt};
use crate::reader::{ClusterFacetFilter, MsaHeaderFormat, MsaSubsamplingMode};
use bytes::Bytes;
use core::fmt::Write as _;
use pvault_core::search::{HomologSearchPassMode, QueryPssmProfile};
use pvault_core::types::Percentage;
use pvault_storage::backend::VaultStorage;
use std::collections::HashSet;
use std::num::NonZeroU32;
use std::sync::Arc;

struct PrimaryEnvSynthSpec<'a> {
    parsed_chains: &'a [ParsedFastaChain],
    chain_plan: &'a ColabFoldChainPlan,
    primary_clusters: &'a ChainClusterHitCsr,
    unique_pssms: &'a [Option<Arc<QueryPssmProfile>>],
    unique_seeds: &'a ChainSeedCentroidCsr,
    cached_primary_bundles: &'a [Option<Arc<SynthesizedMsaBundle>>],
    cached_env_bundles: &'a [Option<Arc<SynthesizedMsaBundle>>],
    env_vaults_fp: Option<[u8; 32]>,
    active_cache: Option<&'a ActiveChainCache<'a>>,
    layer2_knobs: Layer2SynthKnobs,
    opts: ColabFoldSynthesisOptions,
    clone_prune_ceiling: ClonePruneCeiling,
    capped_max_seqs: NonZeroU32,
    per_cluster_cap: NonZeroU32,
}

struct Layer1ResolveSpec<'a> {
    parsed_chains: &'a [ParsedFastaChain],
    chain_plan: &'a ColabFoldChainPlan,
    want_env_search: bool,
    pass_mode: HomologSearchPassMode,
    cached_primary_bundles: &'a [Option<Arc<SynthesizedMsaBundle>>],
    cached_env_bundles: &'a [Option<Arc<SynthesizedMsaBundle>>],
    active_cache: Option<&'a ActiveChainCache<'a>>,
}

struct ResolvedPrimaryLayer1 {
    primary_clusters: ChainClusterHitCsr,
    unique_pssms: Vec<Option<Arc<QueryPssmProfile>>>,
    unique_seeds: ChainSeedCentroidCsr,
}

struct ComputedChainLayer1 {
    matched_clusters: Arc<[TransitiveClusterHit]>,
    query_pssm: Option<Arc<QueryPssmProfile>>,
}

struct ProbedLayer2Bundles {
    primary: Vec<Option<Arc<SynthesizedMsaBundle>>>,
    env: Vec<Option<Arc<SynthesizedMsaBundle>>>,
    env_vaults_fp: Option<[u8; 32]>,
}

struct PreparedColabFoldSynthPlan {
    parsed_chains: Vec<ParsedFastaChain>,
    chain_plan: ColabFoldChainPlan,
    opts: ColabFoldSynthesisOptions,
    clone_prune_ceiling: ClonePruneCeiling,
    capped_max_seqs: NonZeroU32,
    per_cluster_cap: NonZeroU32,
    want_unpaired: bool,
    env_db_status: ColabFoldEnvDbStatus,
    want_env_search: bool,
    layer2_knobs: Layer2SynthKnobs,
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

    fn prepare_colabfold_synth_plan(
        &self,
        fasta_q: &str,
        mut opts: ColabFoldSynthesisOptions,
        clone_prune_ceiling: ClonePruneCeiling,
    ) -> anyhow::Result<PreparedColabFoldSynthPlan> {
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
        let effective_clone_prune = match opts.filter_mode {
            ColabFoldFilterMode::Filtered => clone_prune_ceiling,
            ColabFoldFilterMode::NoFilter => ClonePruneCeiling::Disabled,
        };
        let layer2_knobs = Layer2SynthKnobs {
            pass_mode: opts.pass_mode,
            capped_max_seqs,
            filter_mode: opts.filter_mode,
            effective_clone_prune,
            subsampling: SubsamplingKey::from(opts.subsampling),
        };
        Ok(PreparedColabFoldSynthPlan {
            parsed_chains,
            chain_plan,
            opts,
            clone_prune_ceiling,
            capped_max_seqs,
            per_cluster_cap,
            want_unpaired,
            env_db_status,
            want_env_search,
            layer2_knobs,
        })
    }

    fn synthesize_colabfold_with_audit_context_and_clone_prune(
        &self,
        fasta_q: &str,
        opts: ColabFoldSynthesisOptions,
        clone_prune_ceiling: ClonePruneCeiling,
    ) -> anyhow::Result<(ColabFoldArchiveBundle, ColabFoldAuditContext)> {
        let plan = self.prepare_colabfold_synth_plan(fasta_q, opts, clone_prune_ceiling)?;
        let num_chains = plan.parsed_chains.len();
        let active_cache = self
            .colabfold_chain_cache
            .as_deref()
            .zip(self.colabfold_chain_cache_ctx.active_scope_digest())
            .map(|(cache, scope_digest)| {
                ActiveChainCache::new(
                    cache,
                    scope_digest,
                    &self.reader,
                    &plan.parsed_chains,
                    plan.chain_plan.unique_rep_chain_indices(),
                )
            });
        let probed_l2 = self.probe_layer2_cached_bundles(
            active_cache.as_ref(),
            plan.chain_plan.unique_rep_chain_indices().len(),
            plan.want_unpaired,
            plan.want_env_search,
            plan.layer2_knobs,
        );

        let layer1 = self.resolve_primary_layer1_for_chains(&Layer1ResolveSpec {
            parsed_chains: &plan.parsed_chains,
            chain_plan: &plan.chain_plan,
            want_env_search: plan.want_env_search,
            pass_mode: plan.opts.pass_mode,
            cached_primary_bundles: &probed_l2.primary,
            cached_env_bundles: &probed_l2.env,
            active_cache: active_cache.as_ref(),
        })?;

        let (primary, env_artifacts) =
            self.synthesize_primary_and_env_artifacts(&PrimaryEnvSynthSpec {
                parsed_chains: &plan.parsed_chains,
                chain_plan: &plan.chain_plan,
                primary_clusters: &layer1.primary_clusters,
                unique_pssms: &layer1.unique_pssms,
                unique_seeds: &layer1.unique_seeds,
                cached_primary_bundles: &probed_l2.primary,
                cached_env_bundles: &probed_l2.env,
                env_vaults_fp: probed_l2.env_vaults_fp,
                active_cache: active_cache.as_ref(),
                layer2_knobs: plan.layer2_knobs,
                opts: plan.opts,
                clone_prune_ceiling: plan.clone_prune_ceiling,
                capped_max_seqs: plan.capped_max_seqs,
                per_cluster_cap: plan.per_cluster_cap,
            })?;

        // Synthesize paired MSA strictly on the primary reader (`INV-PAIRING-PRIMARY-ONLY`)
        let paired_artifacts = self.synthesize_paired_a3m(&PairedSynthesisInput {
            parsed_chains: &plan.parsed_chains,
            chain_plan: &plan.chain_plan,
            primary_clusters: &layer1.primary_clusters,
            unique_pssms: &layer1.unique_pssms,
            opts: plan.opts,
            capped_max_seqs: plan.capped_max_seqs,
        })?;

        let tarball_gz = Self::package_colabfold_tarball(
            plan.opts.mode,
            plan.env_db_status,
            &primary.tar_uniref_a3m,
            env_artifacts.as_ref().map(|e| e.tar_env_a3m.as_slice()),
            paired_artifacts.as_ref().map(|p| p.tar_pair_a3m.as_slice()),
            &primary.pdb70_m8,
            &primary.template_cifs,
        )?;

        let (pair_a3m, paired_msa) = match paired_artifacts {
            Some(p) => (Some(p.standalone_pair_a3m), Some(p.paired_msa)),
            None => (None, None),
        };
        let msa_qc = compute_msa_qc_summary(
            &primary.primary_bundles,
            &plan.chain_plan,
            paired_msa.as_ref(),
        );
        let bundle = ColabFoldArchiveBundle {
            mode: plan.opts.mode,
            env_db_status: plan.env_db_status,
            num_chains,
            uniref_a3m: primary.standalone_uniref_a3m,
            env_a3m: env_artifacts.map(|e| e.standalone_env_a3m),
            pair_a3m,
            pdb70_m8: primary.pdb70_m8,
            template_cifs: primary.template_cifs,
            tarball_gz,
            msa_qc,
        };
        let audit_ctx = ColabFoldAuditContext {
            parsed_chains: plan.parsed_chains,
            primary_clusters: layer1.primary_clusters,
            primary_bundles: primary.primary_bundles,
            per_chain_hits: primary.per_chain_hits,
            paired_msa,
        };
        Ok((bundle, audit_ctx))
    }

    fn probe_layer2_cached_bundles(
        &self,
        active_cache: Option<&ActiveChainCache<'_>>,
        num_unique: usize,
        want_unpaired: bool,
        want_env_search: bool,
        layer2_knobs: Layer2SynthKnobs,
    ) -> ProbedLayer2Bundles {
        let Some(ac) = active_cache else {
            return ProbedLayer2Bundles {
                primary: vec![None; num_unique],
                env: vec![None; num_unique],
                env_vaults_fp: None,
            };
        };
        let primary = if want_unpaired {
            (0..num_unique)
                .map(|u_idx| {
                    ac.cache
                        .get_layer2_primary(ac.layer2_primary_key(u_idx, layer2_knobs))
                })
                .collect()
        } else {
            vec![None; num_unique]
        };
        let env_vaults_fp = want_env_search.then(|| env_vaults_fingerprint(&self.env_vaults));
        let env = if let Some(ev_fp) = env_vaults_fp {
            (0..num_unique)
                .map(|u_idx| {
                    ac.cache
                        .get_layer2_env(ac.layer2_env_key(u_idx, ev_fp, layer2_knobs))
                })
                .collect()
        } else {
            vec![None; num_unique]
        };
        ProbedLayer2Bundles {
            primary,
            env,
            env_vaults_fp,
        }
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

    /// Resolves Layer-1 primary clusters, `QueryPssmProfile`, and optional environmental seed
    /// centroids strictly once per unique sequence (`O(U)`) across `PairedOnly`, `UnpairedOnly`,
    /// and `UnpairedAndPaired` (`INV-COLABFOLD-CHAIN-CACHE-1`, `INV-CF-CHAIN-PLAN-DEDUP-4`).
    fn resolve_primary_layer1_for_chains(
        &self,
        spec: &Layer1ResolveSpec<'_>,
    ) -> anyhow::Result<ResolvedPrimaryLayer1> {
        let unique_reps = spec.chain_plan.unique_rep_chain_indices();
        let mut unique_hits: Vec<Arc<[TransitiveClusterHit]>> =
            Vec::with_capacity(unique_reps.len());
        let mut unique_pssms: Vec<Option<Arc<QueryPssmProfile>>> =
            Vec::with_capacity(unique_reps.len());
        let mut unique_seeds = if spec.want_env_search {
            ChainSeedCentroidCsr::with_chain_capacity_and_hint(
                unique_reps.len(),
                MAX_ENV_SEED_CENTROIDS,
            )
        } else {
            ChainSeedCentroidCsr::default()
        };
        let unconstrained = ClusterFacetFilter::default();

        for (u_idx, &rep_idx) in unique_reps.iter().enumerate() {
            let chain = &spec.parsed_chains[rep_idx];
            let need_seeds = spec.want_env_search && spec.cached_env_bundles[u_idx].is_none();

            if let Some(ref bundle) = spec.cached_primary_bundles[u_idx] {
                if spec.want_env_search {
                    self.push_chain_env_seeds(
                        &mut unique_seeds,
                        need_seeds,
                        &chain.residues,
                        &bundle.matched_clusters,
                    );
                }
                unique_hits.push(Arc::from(bundle.matched_clusters.as_slice()));
                unique_pssms.push(bundle.query_pssm.clone());
                continue;
            }

            if let Some(ac) = spec.active_cache {
                let l1_key = ac.layer1_key(u_idx, spec.pass_mode);
                if let Some(cached) = ac.cache.get_layer1(l1_key) {
                    if spec.want_env_search {
                        self.push_or_upgrade_cached_env_seeds(
                            &mut unique_seeds,
                            need_seeds,
                            ac,
                            l1_key,
                            &chain.residues,
                            &cached,
                        );
                    }
                    unique_hits.push(cached.matched_clusters);
                    unique_pssms.push(cached.query_pssm);
                    continue;
                }
            }

            let computed = self.compute_and_cache_layer1_chain(
                spec,
                u_idx,
                chain,
                need_seeds,
                &unconstrained,
                &mut unique_seeds,
            )?;
            unique_hits.push(computed.matched_clusters);
            unique_pssms.push(computed.query_pssm);
        }

        let mut primary_clusters =
            ChainClusterHitCsr::with_chain_capacity_and_hint(spec.parsed_chains.len(), 512);
        for chain_idx in 0..spec.parsed_chains.len() {
            let u_idx = spec.chain_plan.unique_seq_idx(chain_idx);
            primary_clusters.push_chain_hits(unique_hits[u_idx].iter().cloned());
        }
        Ok(ResolvedPrimaryLayer1 {
            primary_clusters,
            unique_pssms,
            unique_seeds,
        })
    }

    fn push_chain_env_seeds(
        &self,
        unique_seeds: &mut ChainSeedCentroidCsr,
        need_seeds: bool,
        residues: &[pvault_core::types::Residue],
        matched_clusters: &[TransitiveClusterHit],
    ) {
        if need_seeds {
            unique_seeds.push_chain_hits(self.reader.extract_seed_centroids(
                residues,
                matched_clusters,
                MAX_ENV_SEED_CENTROIDS,
            ));
        } else {
            unique_seeds.push_chain_hits(core::iter::empty());
        }
    }

    fn push_or_upgrade_cached_env_seeds(
        &self,
        unique_seeds: &mut ChainSeedCentroidCsr,
        need_seeds: bool,
        ac: &ActiveChainCache<'_>,
        l1_key: super::chain_cache::Layer1SearchKey,
        residues: &[pvault_core::types::Residue],
        cached: &Layer1PrimarySearchValue,
    ) {
        if !need_seeds {
            unique_seeds.push_chain_hits(core::iter::empty());
            return;
        }
        if let Some(ref seeds) = cached.seed_centroids {
            unique_seeds.push_chain_hits(seeds.iter().cloned());
        } else {
            let extracted = self.reader.extract_seed_centroids(
                residues,
                &cached.matched_clusters,
                MAX_ENV_SEED_CENTROIDS,
            );
            let seeds_arc: Arc<[SeedCentroidEntry]> = Arc::from(extracted.as_slice());
            unique_seeds.push_chain_hits(extracted);
            ac.cache.upgrade_layer1_seeds(l1_key, seeds_arc);
        }
    }

    fn compute_and_cache_layer1_chain(
        &self,
        spec: &Layer1ResolveSpec<'_>,
        u_idx: usize,
        chain: &ParsedFastaChain,
        need_seeds: bool,
        unconstrained: &ClusterFacetFilter<'_>,
        unique_seeds: &mut ChainSeedCentroidCsr,
    ) -> anyhow::Result<ComputedChainLayer1> {
        let mut q_spec = MultiClusterMsaQuery::new(&chain.header, &chain.residues);
        q_spec.max_clusters = DEFAULT_MAX_CLUSTERS;
        q_spec.pass_mode = spec.pass_mode;
        let matched = self.reader.search_chain_homologous_clusters(&q_spec)?;
        let query_pssm = if matched.is_empty() {
            None
        } else {
            build_cluster_expansion_pssm(
                &self.reader,
                &chain.residues,
                &matched,
                &[],
                unconstrained,
            )
            .map(Arc::new)
        };
        let seeds_arc: Option<Arc<[SeedCentroidEntry]>> = if spec.want_env_search {
            if need_seeds {
                let extracted = self.reader.extract_seed_centroids(
                    &chain.residues,
                    &matched,
                    MAX_ENV_SEED_CENTROIDS,
                );
                let arc: Arc<[SeedCentroidEntry]> = Arc::from(extracted.as_slice());
                unique_seeds.push_chain_hits(extracted);
                Some(arc)
            } else {
                unique_seeds.push_chain_hits(core::iter::empty());
                None
            }
        } else {
            None
        };
        let matched_arc: Arc<[TransitiveClusterHit]> = Arc::from(matched);
        if let Some(ac) = spec.active_cache {
            ac.cache.insert_layer1(
                ac.layer1_key(u_idx, spec.pass_mode),
                Layer1PrimarySearchValue {
                    matched_clusters: Arc::clone(&matched_arc),
                    query_pssm: query_pssm.clone(),
                    seed_centroids: seeds_arc,
                },
            );
        }
        Ok(ComputedChainLayer1 {
            matched_clusters: matched_arc,
            query_pssm,
        })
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
            for (u_idx, &rep_idx) in unique_reps.iter().enumerate() {
                if let Some(ref cached) = spec.cached_primary_bundles[u_idx] {
                    unique_bundles.push(Arc::clone(cached));
                    continue;
                }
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
                let bundle = synthesize_query_msa_from_clusters_with_pssm(
                    &self.reader,
                    &q_spec,
                    matched,
                    PrecomputedPssm::Cached(spec.unique_pssms[u_idx].as_ref()),
                )?;
                let arc_bundle = Arc::new(bundle);
                if let Some(ac) = spec.active_cache {
                    ac.cache.insert_layer2_primary(
                        ac.layer2_primary_key(u_idx, spec.layer2_knobs),
                        Arc::clone(&arc_bundle),
                    );
                }
                unique_bundles.push(arc_bundle);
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

        let templates = self.synthesize_templates_for_chains(&ChainTemplateSynthContext {
            parsed_chains,
            chain_plan,
            primary_bundles: &primary_bundles,
            want_unpaired,
            template_mode: spec.opts.template_mode,
            seed_policy: spec.opts.template_seed_policy,
            layer2_knobs: spec.layer2_knobs,
            active_cache: spec.active_cache,
        });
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
        let mut unique_env_bundles: Vec<Option<Arc<SynthesizedMsaBundle>>> =
            Vec::with_capacity(unique_reps.len());
        for (u_idx, &rep_idx) in unique_reps.iter().enumerate() {
            if let Some(ref cached) = spec.cached_env_bundles[u_idx] {
                unique_env_bundles.push(Some(Arc::clone(cached)));
                continue;
            }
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
                let arc_bundle = Arc::new(bundle);
                if let (Some(ac), Some(ev_fp)) = (spec.active_cache, spec.env_vaults_fp) {
                    ac.cache.insert_layer2_env(
                        ac.layer2_env_key(u_idx, ev_fp, spec.layer2_knobs),
                        Arc::clone(&arc_bundle),
                    );
                }
                unique_env_bundles.push(Some(arc_bundle));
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
            header_format: MsaHeaderFormat::AccessionOnly,
            pass_mode: input.opts.pass_mode,
        };
        let n_primary = input.primary_clusters.num_chains();
        let hit_slices: Vec<&[TransitiveClusterHit]> = (0..parsed_chains.len().min(n_primary))
            .map(|idx| input.primary_clusters.hits_for_chain(idx))
            .collect();
        let precomputed_hits =
            (hit_slices.len() == parsed_chains.len()).then_some(hit_slices.as_slice());
        let pssm_refs: Vec<Option<&QueryPssmProfile>> = (0..parsed_chains.len())
            .map(|idx| {
                let u_idx = input.chain_plan.unique_seq_idx(idx);
                input.unique_pssms.get(u_idx).and_then(|opt| opt.as_deref())
            })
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

#[inline]
fn histogram_percentile_u8(hist: &[u32; 101], total: u32, rank_0based: u32) -> u8 {
    if total == 0 {
        return 0;
    }
    let mut acc = 0u32;
    for (pct, &cnt) in hist.iter().enumerate() {
        acc = acc.saturating_add(cnt);
        if acc > rank_0based {
            return u8::try_from(pct).unwrap_or(100);
        }
    }
    100
}

#[inline]
fn count_a3m_observed_and_x_cols(seq: &[u8]) -> (usize, usize) {
    let mut obs = 0usize;
    let mut x_cols = 0usize;
    for &b in seq {
        if b == b'X' {
            x_cols += 1;
        } else if b.is_ascii_uppercase() {
            obs += 1;
        }
    }
    (obs, x_cols)
}

#[inline]
const fn is_x_masked_chain(x_cols: usize, denom_len: usize) -> bool {
    x_cols > 0 && denom_len > 0 && x_cols.saturating_mul(20) >= denom_len
}

fn compute_unpaired_bundle_qc(bundle: &SynthesizedMsaBundle) -> (u32, u8, u8, u32, u32) {
    let q_len = bundle.query_ascii.len();
    let mut hist = [0u32; 101];
    let mut row_count = 0u32;
    let mut low_cov = 0u32;
    let mut x_masked = 0u32;
    for (_, _, seq) in bundle.member_slab.iter_rows() {
        let (obs, x_cols) = count_a3m_observed_and_x_cols(seq);
        let qcov = obs
            .saturating_mul(100)
            .checked_div(q_len)
            .map_or(0, |v| v.min(100));
        hist[qcov] = hist[qcov].saturating_add(1);
        row_count = row_count.saturating_add(1);
        if qcov < 50 {
            low_cov = low_cov.saturating_add(1);
        }
        if is_x_masked_chain(x_cols, q_len) {
            x_masked = x_masked.saturating_add(1);
        }
    }
    let p50 = histogram_percentile_u8(&hist, row_count, row_count.saturating_sub(1) / 2);
    let p10 = histogram_percentile_u8(&hist, row_count, row_count.saturating_sub(1) / 10);
    (row_count, p50, p10, low_cov, x_masked)
}

/// Computes single-pass [`MsaQcSummary`] over synthesized unpaired and paired slabs using fixed
/// `[u32; 101]` stack histograms and the shared non-poisoning [`UngappedChainArena`] classifier
/// (`INV-MSA-QC-SINGLEPASS-4`).
pub(super) fn compute_msa_qc_summary(
    primary_bundles: &[Arc<SynthesizedMsaBundle>],
    chain_plan: &ColabFoldChainPlan,
    paired_msa: Option<&SynthesizedPairedMsa>,
) -> MsaQcSummary {
    let mut unpaired_row_counts = Vec::with_capacity(primary_bundles.len());
    let mut unpaired_cov_p50 = Vec::with_capacity(primary_bundles.len());
    let mut unpaired_cov_p10 = Vec::with_capacity(primary_bundles.len());
    let mut low_cov_count = 0u32;
    let mut x_masked_count = 0u32;

    for bundle in primary_bundles {
        let (rows, p50, p10, low_c, x_m) = compute_unpaired_bundle_qc(bundle);
        unpaired_row_counts.push(rows);
        unpaired_cov_p50.push(p50);
        unpaired_cov_p10.push(p10);
        low_cov_count = low_cov_count.saturating_add(low_c);
        x_masked_count = x_masked_count.saturating_add(x_m);
    }

    let Some(paired) = paired_msa else {
        return MsaQcSummary {
            unpaired_row_counts,
            unpaired_cov_p50,
            unpaired_cov_p10,
            paired_row_count: 0,
            paired_unique_per_chain_count: 0,
            paired_cov_p50: 0,
            paired_cov_p10: 0,
            low_cov_count,
            x_masked_count,
        };
    };

    let unique_reps = chain_plan.unique_rep_chain_indices();
    let chain_unique_indices = chain_plan.chain_unique_seq_indices();
    let mut arena = UngappedChainArena::new_seeded(unique_reps.len(), |u| {
        paired
            .chain_unpadded_queries
            .get(unique_reps[u])
            .map_or(&[][..], Vec::as_slice)
    });
    let chain_lens: Vec<usize> = paired.chain_unpadded_queries.iter().map(Vec::len).collect();
    let mut pair_hist = [0u32; 101];
    let mut paired_row_count = 0u32;
    let mut paired_unique_per_chain_count = 0u32;

    for r in 0..paired.slab.len() {
        let mask = paired.slab.rows[r].present_chain_mask;
        if arena.classify_and_record_non_poisoning(mask, &chain_unique_indices, |c_idx| {
            paired.slab.row_chain_seq(r, c_idx)
        }) == PairedDedupOutcome::PerChainUnique
        {
            paired_unique_per_chain_count = paired_unique_per_chain_count.saturating_add(1);
        }
        let mut min_cov = 100usize;
        let mut any_present = false;
        let mut row_x_masked = false;
        for (c_idx, &q_len) in chain_lens.iter().enumerate() {
            if c_idx >= 32 || (mask & (1u32 << c_idx)) == 0 || q_len == 0 {
                continue;
            }
            any_present = true;
            let (obs, x_cols) = count_a3m_observed_and_x_cols(paired.slab.row_chain_seq(r, c_idx));
            let cov = (obs.saturating_mul(100) / q_len).min(100);
            min_cov = min_cov.min(cov);
            if is_x_masked_chain(x_cols, q_len) {
                row_x_masked = true;
            }
        }
        let eff_cov = if any_present { min_cov } else { 0 };
        pair_hist[eff_cov] = pair_hist[eff_cov].saturating_add(1);
        paired_row_count = paired_row_count.saturating_add(1);
        if eff_cov < 50 {
            low_cov_count = low_cov_count.saturating_add(1);
        }
        if row_x_masked {
            x_masked_count = x_masked_count.saturating_add(1);
        }
    }

    let paired_cov_p50 = histogram_percentile_u8(
        &pair_hist,
        paired_row_count,
        paired_row_count.saturating_sub(1) / 2,
    );
    let paired_cov_p10 = histogram_percentile_u8(
        &pair_hist,
        paired_row_count,
        paired_row_count.saturating_sub(1) / 10,
    );

    MsaQcSummary {
        unpaired_row_counts,
        unpaired_cov_p50,
        unpaired_cov_p10,
        paired_row_count,
        paired_unique_per_chain_count,
        paired_cov_p50,
        paired_cov_p10,
        low_cov_count,
        x_masked_count,
    }
}
