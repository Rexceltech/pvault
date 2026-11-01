//! MSA Materialization, Multimer Synthesis, Construct Violation, Epistasis, and Phylogeny MCP Tools.

use super::parse_subsampling_mode;
use crate::McpServer;
use crate::protocol::{
    ComputeEpistaticRescueParams, EvaluateConstructViolationsParams, MaterializeMsaParams,
    McpHeaderFormat, SlicePhylogeneticSubcladeParams, SynthesizeMultimerMsaParams,
};
use pvault_core::types::{
    CentroidPos, ClusterId, ColumnWindow, ConstructDefect, Percentage, PercentageRange, Residue,
    RowWindow,
};
use pvault_query::colabfold::{
    ColabFoldSearchMode, MultiClusterMsaQuery, ParalogPairingStrategy, VaultColabFoldExt,
};
use pvault_query::reader::{
    AsrSubstitutionModel, ClusterFacetFilter, ClusterSelector, ColumnConstraint, MsaExportQuery,
    MsaHeaderFormat, MsaProjectionMode, MsaSubsamplingMode, TreeAlgorithm, TreeBuildQuery,
    TreeLeafLimit, TreeNodeId, VaultConservationExt, VaultEpistasisExt, VaultExportExt,
    VaultTreeExt, VaultViewportExt, ViewportQuery,
};
use pvault_query::service::VaultService;
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde_json::{Value, json};
use std::io::Write;
use std::num::{NonZeroU16, NonZeroU32};
use std::time::Instant;

struct MsaMaterializeContext<'a, S: VaultStorage> {
    svc: &'a VaultService<S>,
    params: &'a MaterializeMsaParams,
    query_residues: &'a [Residue],
    min_pct: Percentage,
    min_cov: Percentage,
    subsampling: MsaSubsamplingMode,
    where_bm: Option<&'a RoaringBitmap>,
    start: Instant,
}

impl<S: VaultStorage> McpServer<S> {
    fn materialize_multi_cluster_msa(
        &self,
        ctx: &MsaMaterializeContext<'_, S>,
        cluster_ids: &[ClusterId],
    ) -> anyhow::Result<Value> {
        let reader = ctx.svc.reader();
        let max_rows = NonZeroU32::new(u32::try_from(ctx.params.max_sequences).unwrap_or(1000))
            .unwrap_or(NonZeroU32::MIN);
        let mut mc_query = MultiClusterMsaQuery::new("query", ctx.query_residues);
        mc_query.min_centroid_pct_id = ctx.min_pct;
        mc_query.max_clusters =
            NonZeroU16::new(u16::try_from(cluster_ids.len().min(64)).unwrap_or(8))
                .unwrap_or(NonZeroU16::MIN);
        mc_query.max_total_seqs = max_rows;
        mc_query.subsampling = ctx.subsampling;
        mc_query.filter = ClusterFacetFilter {
            tax_ids: &[],
            exclude_tax_ids: &[],
            pct_id: PercentageRange::new(ctx.min_pct, Percentage::FULL)
                .unwrap_or(PercentageRange::ALL),
            coverage: PercentageRange::new(ctx.min_cov, Percentage::FULL)
                .unwrap_or(PercentageRange::ALL),
            candidate_seqs: ctx.where_bm,
            ..Default::default()
        };
        let bundle = reader.synthesize_query_msa(&mc_query)?;
        let sequences_written = bundle.member_rows.len() + 1;
        let a3m_bytes = bundle.to_a3m_bytes();
        let (out_path, download_url) =
            self.write_or_sink_artifact(ctx.params.output_path.as_deref(), a3m_bytes)?;
        Ok(json!({
            "output_path": out_path,
            "download_url": download_url,
            "cluster_count": bundle.matched_clusters.len(),
            "sequences_written": sequences_written,
            "centroid_columns": ctx.query_residues.len(),
            "elapsed_ms": ctx.start.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    /// Tool 5: `pvault_materialize_msa`
    /// Supports both single-cluster and multi-cluster handle export, `hhfilter`/`afcluster` subsampling,
    /// SDP column constraints (`sdp_rules`), and optional remote `download_url` when `output_path` is omitted.
    pub(crate) fn tool_materialize_msa(&self, args: &Value) -> anyhow::Result<Value> {
        let start = Instant::now();
        let params: MaterializeMsaParams = serde_json::from_value(args.clone())?;
        let target_trimmed = params.handle_id_or_cluster_id.trim();
        let handle_hint = self
            .handles
            .get_by_str(target_trimmed.trim_start_matches('@'))
            .map(|_| format!("@{}", target_trimmed.trim_start_matches('@')));
        let family_hint = (handle_hint.is_none()
            && target_trimmed
                .trim_start_matches("cluster_")
                .parse::<u32>()
                .is_err())
        .then_some(target_trimmed);
        let (concrete_vname, svc) = self.resolve_smart_primary_vault(
            params.vault.as_deref(),
            family_hint,
            params.where_clause.as_deref().or(handle_hint.as_deref()),
        )?;
        let cluster_ids = self.resolve_mcp_cluster_ids(
            &svc,
            Some(concrete_vname.as_str()),
            &params.handle_id_or_cluster_id,
        )?;
        let subsampling = parse_subsampling_mode(params.subsampling.as_deref());

        let min_pct = Percentage::new(params.min_pct_id.unwrap_or(0))
            .ok_or_else(|| anyhow::anyhow!("min_pct_id must be in 0..=100"))?;
        let min_cov = Percentage::new(params.min_cov.unwrap_or(0))
            .ok_or_else(|| anyhow::anyhow!("min_cov must be in 0..=100"))?;
        let where_bm = self.resolve_optional_where_bitmap(
            params.where_clause.as_deref(),
            &svc,
            Some(concrete_vname.as_str()),
        )?;

        let query_residues: Vec<Residue> = params
            .query_seq
            .as_deref()
            .map(|q| q.bytes().filter_map(Residue::from_ascii).collect())
            .unwrap_or_default();

        let ctx = MsaMaterializeContext {
            svc: &svc,
            params: &params,
            query_residues: &query_residues,
            min_pct,
            min_cov,
            subsampling,
            where_bm: where_bm.as_ref(),
            start,
        };

        // Multi-cluster handle materialization when > 1 cluster is matched and query_seq is provided
        if cluster_ids.len() > 1 && !query_residues.is_empty() {
            return self.materialize_multi_cluster_msa(&ctx, &cluster_ids);
        }

        self.materialize_single_cluster_msa(&ctx, cluster_ids[0])
    }

    fn materialize_single_cluster_msa(
        &self,
        ctx: &MsaMaterializeContext<'_, S>,
        cluster_id: ClusterId,
    ) -> anyhow::Result<Value> {
        let reader = ctx.svc.reader();
        let meta = reader
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("Cluster {} not found", cluster_id.get()))?;

        let cols = match (ctx.params.col_start, ctx.params.col_len) {
            (Some(s), Some(l)) => Some(
                ColumnWindow::from_raw(CentroidPos(s), l)
                    .ok_or_else(|| anyhow::anyhow!("col_len must be > 0"))?,
            ),
            (Some(s), None) => {
                let rem = meta.centroid_len.saturating_sub(s);
                Some(
                    ColumnWindow::from_raw(CentroidPos(s), rem)
                        .ok_or_else(|| anyhow::anyhow!("col_start out of centroid bounds"))?,
                )
            }
            (None, Some(l)) => Some(
                ColumnWindow::from_raw(CentroidPos(0), l)
                    .ok_or_else(|| anyhow::anyhow!("col_len must be > 0"))?,
            ),
            (None, None) => None,
        };
        let mode = if ctx.query_residues.is_empty() {
            MsaProjectionMode::CentroidAnchored
        } else {
            MsaProjectionMode::QueryProjected(ctx.query_residues)
        };
        let max_rows = u32::try_from(ctx.params.max_sequences)
            .ok()
            .and_then(NonZeroU32::new);
        let header_format = match ctx.params.header_format {
            McpHeaderFormat::SeqId => MsaHeaderFormat::OrdinalSeqId,
            McpHeaderFormat::Accession => MsaHeaderFormat::Accession,
        };

        let sdp_bm: Option<RoaringBitmap> = if let Some(ref rules_str) = ctx.params.sdp_rules {
            let constraints = ColumnConstraint::parse_rule_list(rules_str)?;
            Some(ctx.svc.filter_cluster_by_column_constraints(
                ClusterSelector::ById(cluster_id),
                ctx.where_bm,
                &constraints,
            )?)
        } else {
            None
        };

        let export_query = MsaExportQuery {
            cluster_id,
            mode,
            filter: ClusterFacetFilter {
                tax_ids: &[],
                exclude_tax_ids: &[],
                pct_id: PercentageRange::new(ctx.min_pct, Percentage::FULL)
                    .unwrap_or(PercentageRange::ALL),
                coverage: PercentageRange::new(ctx.min_cov, Percentage::FULL)
                    .unwrap_or(PercentageRange::ALL),
                candidate_seqs: ctx.where_bm,
                ..Default::default()
            },
            cols,
            max_rows,
            header_format,
        };

        let mut rows = reader.export_cluster_a3m_subsampled(&export_query, ctx.subsampling)?;
        if let Some(ref bm) = sdp_bm {
            rows.retain(|r| r.seq_id.is_some_and(|sid| bm.contains(sid.get())));
        }

        let mut buf = Vec::with_capacity(rows.len() * (usize::from(meta.centroid_len) + 32));
        for row in &rows {
            if matches!(header_format, MsaHeaderFormat::OrdinalSeqId)
                && let Some(seq_id) = row.seq_id
            {
                writeln!(buf, ">seq_{}/1-{}", seq_id.get(), meta.centroid_len)?;
            } else {
                writeln!(buf, ">{}", row.header)?;
            }
            writeln!(buf, "{}", row.as_str())?;
        }

        let (out_path, download_url) =
            self.write_or_sink_artifact(ctx.params.output_path.as_deref(), buf)?;

        Ok(json!({
            "output_path": out_path,
            "download_url": download_url,
            "cluster_id": cluster_id.get(),
            "sequences_written": rows.len(),
            "centroid_columns": meta.centroid_len,
            "elapsed_ms": ctx.start.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    /// Tool 7: `pvault_synthesize_multimer_msa`
    pub(crate) fn tool_synthesize_multimer_msa(&self, args: &Value) -> anyhow::Result<Value> {
        let start = Instant::now();
        let params: SynthesizeMultimerMsaParams = serde_json::from_value(args.clone())?;
        let svc = self.service_for_vault(params.vault.as_deref())?;
        let parsed_chains = pvault_query::colabfold::parse_colabfold_fasta(&params.fasta_query)?;
        let num_chains = parsed_chains.len().max(1);
        let mode = ColabFoldSearchMode::from_wire_mode(
            params.mode.as_deref().unwrap_or("unpaired+paired"),
            num_chains,
        );
        let pairing =
            ParalogPairingStrategy::from_wire_strategy(params.pairing_strategy.as_deref(), 20);
        let subsampling = parse_subsampling_mode(params.subsampling.as_deref());
        let max_seqs = NonZeroU32::new(u32::try_from(params.max_sequences).unwrap_or(1000))
            .unwrap_or(NonZeroU32::MIN);

        let bundle = svc.synthesize_colabfold_with_subsampling(
            &params.fasta_query,
            mode,
            max_seqs,
            pairing,
            subsampling,
        )?;
        let tar_gz = bundle.tarball_gz.to_vec();
        let archive_bytes = tar_gz.len();
        let paired_bytes = bundle.pair_a3m.as_ref().map_or(0, Vec::len);
        let template_lines = bundle
            .pdb70_m8
            .split(|&b| b == b'\n')
            .count()
            .saturating_sub(1);
        let template_cif_count = bundle.template_cifs.len();
        let (out_path, download_url) =
            self.write_or_sink_artifact(params.output_path.as_deref(), tar_gz)?;

        Ok(json!({
            "output_path": out_path,
            "download_url": download_url,
            "chain_count": bundle.num_chains,
            "paired_bytes": paired_bytes,
            "template_hits": template_lines,
            "template_cif_count": template_cif_count,
            "archive_bytes": archive_bytes,
            "elapsed_ms": start.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    /// Tool 8: `pvault_evaluate_construct_violations`
    pub(crate) fn tool_evaluate_construct_violations(&self, args: &Value) -> anyhow::Result<Value> {
        let params: EvaluateConstructViolationsParams = serde_json::from_value(args.clone())?;
        let (concrete_vname, svc) = self.resolve_smart_primary_vault(
            params.vault.as_deref(),
            params.family_name.as_deref(),
            params.where_clause.as_deref(),
        )?;
        let reader = svc.reader();
        let selector =
            Self::resolve_cluster_selector(params.cluster_id, params.family_name.as_deref())?;
        let cluster_id = reader.resolve_cluster(selector)?;
        let scope_bm = self.resolve_optional_where_bitmap(
            params.where_clause.as_deref(),
            &svc,
            Some(concrete_vname.as_str()),
        )?;

        let construct_res: Vec<Residue> = params
            .construct_seq
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        if construct_res.is_empty() {
            anyhow::bail!("construct_seq must contain at least one canonical amino acid");
        }

        let clade_profile =
            reader.compute_filtered_column_profile(cluster_id, scope_bm.as_ref())?;
        let fitness =
            reader.evaluate_construct_fitness(cluster_id, &clade_profile, &construct_res)?;
        let vp_query = ViewportQuery {
            cluster_id,
            filtered_seqs: scope_bm.as_ref(),
            rows: RowWindow::from_raw(0, 1).unwrap_or(RowWindow {
                offset: 0,
                limit: NonZeroU16::MIN,
            }),
            cols: None,
            pinned_query: Some(&construct_res),
            clade_profile: Some(&clade_profile),
        };
        let tile = reader.reconstruct_cluster_viewport(&vp_query)?;

        let violations: Vec<Value> = tile
            .construct_violations
            .iter()
            .take(16)
            .map(|v| {
                let defect_val = match v.defect {
                    ConstructDefect::Deleted => json!({ "kind": "deleted" }),
                    ConstructDefect::Substituted { query_pos, actual } => json!({
                        "kind": "substituted",
                        "query_pos_1based": query_pos.0.saturating_add(1),
                        "actual_residue": char::from(actual.to_ascii_upper()).to_string(),
                    }),
                };
                json!({
                    "centroid_col": v.centroid_col.0,
                    "centroid_col_1based": v.centroid_col.0.saturating_add(1),
                    "conserved_residue": char::from(v.conserved_residue.to_ascii_upper()).to_string(),
                    "shannon_entropy_bits": v.shannon_entropy_bits,
                    "clade_occupancy": v.clade_occupancy,
                    "defect": defect_val,
                })
            })
            .collect();

        Ok(json!({
            "vault": concrete_vname,
            "cluster_id": cluster_id.get(),
            "evaluated_seqs": clade_profile.matched_seq_count,
            "construct_len": construct_res.len(),
            "pct_id_to_centroid": tile.pinned_query_pct_id.map(Percentage::get),
            "cov_to_centroid": tile.pinned_query_cov.map(Percentage::get),
            "violation_count": tile.construct_violations.len(),
            "violations": violations,
            "construct_fitness": fitness,
        }))
    }

    /// Tool 9: `pvault_compute_epistatic_rescue`
    pub(crate) fn tool_compute_epistatic_rescue(&self, args: &Value) -> anyhow::Result<Value> {
        let params: ComputeEpistaticRescueParams = serde_json::from_value(args.clone())?;
        let (concrete_vname, svc) = self.resolve_smart_primary_vault(
            params.vault.as_deref(),
            params.family_name.as_deref(),
            params.where_clause.as_deref(),
        )?;
        let reader = svc.reader();
        let selector =
            Self::resolve_cluster_selector(params.cluster_id, params.family_name.as_deref())?;
        let cluster_id = reader.resolve_cluster(selector)?;
        let scope_bm = self.resolve_optional_where_bitmap(
            params.where_clause.as_deref(),
            &svc,
            Some(concrete_vname.as_str()),
        )?;

        let max_cols = params.max_active_cols.clamp(2, 64);
        let top_k = params.top_k.clamp(1, 16);
        let report = svc.compute_column_epistasis(
            ClusterSelector::ById(cluster_id),
            scope_bm.as_ref(),
            max_cols,
            top_k,
        )?;

        let mut out = json!({
            "vault": concrete_vname,
            "cluster_id": report.cluster_id.get(),
            "evaluated_seqs": report.evaluated_seqs,
            "active_columns": report.active_columns,
            "top_couplings": report.top_couplings,
        });

        if let Some(ref construct_str) = params.construct_seq
            && !construct_str.trim().is_empty()
        {
            let construct_res: Vec<Residue> = construct_str
                .bytes()
                .filter_map(Residue::from_ascii)
                .collect();
            let clade_profile =
                reader.compute_filtered_column_profile(cluster_id, scope_bm.as_ref())?;
            let fitness =
                reader.evaluate_construct_fitness(cluster_id, &clade_profile, &construct_res)?;
            out["construct_fitness"] = serde_json::to_value(fitness)?;
        }

        Ok(out)
    }

    /// Tool 10: `pvault_slice_phylogenetic_subclade`
    pub(crate) fn tool_slice_phylogenetic_subclade(
        &mut self,
        args: &Value,
    ) -> anyhow::Result<Value> {
        let params: SlicePhylogeneticSubcladeParams = serde_json::from_value(args.clone())?;
        let asr_model = AsrSubstitutionModel::try_parse_opt(params.asr_model.as_deref())?;
        let (concrete_vname, svc) = self.resolve_smart_primary_vault(
            params.vault.as_deref(),
            params.family_name.as_deref(),
            params.where_clause.as_deref(),
        )?;
        let concrete_vault_opt = Some(concrete_vname.as_str());
        let reader = svc.reader();
        let selector =
            Self::resolve_cluster_selector(params.cluster_id, params.family_name.as_deref())?;
        let cluster_id = reader.resolve_cluster(selector)?;

        let mut base_bm = self.resolve_optional_where_bitmap(
            params.where_clause.as_deref(),
            &svc,
            concrete_vault_opt,
        )?;

        if let Some(ref rules_str) = params.sdp_rules
            && !rules_str.trim().is_empty()
        {
            let constraints = ColumnConstraint::parse_rule_list(rules_str)?;
            let sdp_bm = svc.filter_cluster_by_column_constraints(
                ClusterSelector::ById(cluster_id),
                base_bm.as_ref(),
                &constraints,
            )?;
            base_bm = Some(sdp_bm);
        }

        let algorithm = TreeAlgorithm::parse(params.algorithm.as_deref());
        let max_leaves = TreeLeafLimit::new_clamped(params.max_leaves.unwrap_or(64));
        let mut tree_query = TreeBuildQuery::new(cluster_id);
        tree_query.filtered_seqs = base_bm.as_ref();
        tree_query.algorithm = algorithm;
        tree_query.max_leaves = max_leaves;

        let tree = reader.compute_cluster_phylogeny(&tree_query)?;
        let target_node = params
            .node_id
            .and_then(TreeNodeId::new)
            .or(tree.root)
            .unwrap_or(TreeNodeId::ROOT_ZERO);
        let clade_bm = tree
            .clade_bitmap(target_node)
            .ok_or_else(|| anyhow::anyhow!("Invalid phylogenetic TreeNodeId"))?;

        let asr = tree.reconstruct_ancestral_node(target_node, asr_model)?;
        let seq_preview = if asr.ancestral_fasta_sequence.len() > 160 {
            format!("{}...", &asr.ancestral_fasta_sequence[..160])
        } else {
            asr.ancestral_fasta_sequence.clone()
        };
        let newick_preview = if tree.newick.len() > 240 {
            format!("{}...", &tree.newick[..240])
        } else {
            tree.newick.clone()
        };

        let entry = self.store_handle_for_vault(reader, concrete_vault_opt, clade_bm);

        Ok(json!({
            "handle_id": entry.handle_id,
            "vault": entry.vault_name,
            "cluster_id": cluster_id.get(),
            "algorithm": algorithm.as_str(),
            "sampled_leaf_count": tree.sampled_leaf_count,
            "node_id": target_node.get(),
            "subclade_seq_count": entry.seq_bitmap.len(),
            "newick_preview": newick_preview,
            "ancestral_reconstruction": {
                "node_id": asr.node_id.get(),
                "model": asr.model.as_str(),
                "mean_posterior_prob": asr.mean_posterior_prob,
                "ambiguous_column_count": asr.ambiguous_column_count,
                "ancestral_sequence_preview": seq_preview,
            }
        }))
    }
}
