//! Monomer/Multimer MSA Materialization and Unified Construct Violation & Epistasis MCP Tools.

use super::parse_subsampling_mode;
use crate::McpServer;
use crate::protocol::{
    ConstructAuditMode, EvaluateConstructParams, MaterializeMsaParams, McpHeaderFormat,
    MsaSynthesisRequest,
};
use pvault_core::types::{
    CentroidPos, ClusterId, ColumnWindow, ConstructDefect, Percentage, PercentageRange, Residue,
};
use pvault_query::colabfold::{
    ColabFoldSearchMode, DEFAULT_MAX_TOTAL_SEQS, MultiClusterMsaQuery, ParalogPairingStrategy,
    VaultColabFoldExt,
};
use pvault_query::reader::{
    ClusterFacetFilter, ClusterSelector, ColumnConstraint, MsaExportQuery, MsaHeaderFormat,
    MsaProjectionMode, MsaSubsamplingMode, VaultExportExt, VaultViewportExt,
};
use pvault_query::service::VaultService;
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde_json::{Value, json};
use std::num::{NonZeroU16, NonZeroU32};
use std::time::Instant;

struct MsaMaterializeContext<'a, S: VaultStorage> {
    svc: &'a VaultService<S>,
    params: &'a MaterializeMsaParams,
    query_residues: &'a [Residue],
    min_pct: Percentage,
    min_cov: Percentage,
    col_start: Option<u16>,
    col_len: Option<u16>,
    header_format: McpHeaderFormat,
    sdp_constraints: &'a [ColumnConstraint],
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
        let raw_max = ctx.params.max_sequences.unwrap_or(1_000);
        let max_rows =
            NonZeroU32::new(u32::try_from(raw_max).unwrap_or(1_000)).unwrap_or(NonZeroU32::MIN);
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

    fn materialize_colabfold_multimer(
        &self,
        params: &MaterializeMsaParams,
        fasta_query: &str,
        cf_mode: ColabFoldSearchMode,
        pairing: ParalogPairingStrategy,
        start: Instant,
    ) -> anyhow::Result<Value> {
        let svc = self.service_for_vault(params.vault.as_deref())?;
        let subsampling = parse_subsampling_mode(params.subsampling.as_deref());
        let max_seqs = params
            .max_sequences
            .and_then(|n| u32::try_from(n).ok())
            .and_then(NonZeroU32::new)
            .unwrap_or(DEFAULT_MAX_TOTAL_SEQS);

        let bundle = svc.synthesize_colabfold_with_subsampling(
            fasta_query,
            cf_mode,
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

    /// Tool 6: `pvault_materialize_msa`
    /// Supports single-cluster/multi-cluster `.a3m` export (`handle_id_or_cluster_id`), `ColabFold`/`AlphaFold2`
    /// paired+unpaired `.a3m.tar.gz` synthesis (`fasta_query`), `hhfilter`/`afcluster` subsampling,
    /// SDP column constraints (`sdp_rules`), and optional remote `download_url` when `output_path` is omitted.
    pub(crate) fn tool_materialize_msa(&self, args: &Value) -> anyhow::Result<Value> {
        let start = Instant::now();
        let params: MaterializeMsaParams = serde_json::from_value(args.clone())?;
        match params.resolve_request()? {
            MsaSynthesisRequest::ColabFoldMultimer {
                fasta_query,
                mode,
                pairing_strategy,
            } => self.materialize_colabfold_multimer(
                &params,
                &fasta_query,
                mode,
                pairing_strategy,
                start,
            ),
            MsaSynthesisRequest::ClusterOrHandle {
                target,
                min_pct_id,
                min_cov,
                col_start,
                col_len,
                query_residues,
                header_format,
                sdp_constraints,
            } => {
                let target_trimmed = target.trim();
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
                    target_trimmed,
                )?;
                let subsampling = parse_subsampling_mode(params.subsampling.as_deref());
                let where_bm = self.resolve_optional_where_bitmap(
                    params.where_clause.as_deref(),
                    &svc,
                    Some(concrete_vname.as_str()),
                )?;

                let ctx = MsaMaterializeContext {
                    svc: &svc,
                    params: &params,
                    query_residues: &query_residues,
                    min_pct: min_pct_id,
                    min_cov,
                    col_start,
                    col_len,
                    header_format,
                    sdp_constraints: &sdp_constraints,
                    subsampling,
                    where_bm: where_bm.as_ref(),
                    start,
                };

                if cluster_ids.len() > 1 && !query_residues.is_empty() {
                    return self.materialize_multi_cluster_msa(&ctx, &cluster_ids);
                }

                self.materialize_single_cluster_msa(&ctx, cluster_ids[0])
            }
        }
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

        let cols = match (ctx.col_start, ctx.col_len) {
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
        let max_rows = u32::try_from(ctx.params.max_sequences.unwrap_or(1_000))
            .ok()
            .and_then(NonZeroU32::new);
        let header_format = match ctx.header_format {
            McpHeaderFormat::SeqId => MsaHeaderFormat::OrdinalSeqIdWithSpan {
                centroid_len: meta.centroid_len,
            },
            McpHeaderFormat::Accession => MsaHeaderFormat::Accession,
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
            prosite_pattern: None,
            sdp_constraints: ctx.sdp_constraints,
            cols,
            max_rows,
            header_format,
        };

        let rows = reader.export_cluster_a3m_subsampled(&export_query, ctx.subsampling)?;
        let buf = pvault_query::reader::format_exported_a3m_bytes(&rows, None);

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

    /// Tool 7: `pvault_evaluate_construct`
    /// Unified construct audit tool dispatching on [`ConstructAuditMode`] (`ViolationsOnly`, `EpistasisOnly`,
    /// or `ViolationsAndEpistasis`) plus optional hoisted batch leaderboard (`construct_seqs`) and windowed
    /// saturation mutagenesis (`scan_mutagenesis_span`, `RM-43`).
    pub(crate) fn tool_evaluate_construct(&self, args: &Value) -> anyhow::Result<Value> {
        let params: EvaluateConstructParams = serde_json::from_value(args.clone())?;
        let audit_mode = params.resolve_audit_mode()?;
        let seq_hint = params.construct_seq.as_deref().or_else(|| {
            params
                .construct_seqs
                .as_ref()
                .and_then(|v| v.first())
                .map(String::as_str)
        });
        let (concrete_vname, svc, cluster_id) = self.resolve_construct_vault_and_cluster(
            params.vault.as_deref(),
            params.cluster_id,
            params.family_name.as_deref(),
            seq_hint,
            params.where_clause.as_deref(),
        )?;
        let scope_bm = self.resolve_optional_where_bitmap(
            params.where_clause.as_deref(),
            &svc,
            Some(concrete_vname.as_str()),
        )?;

        let has_batch = params
            .construct_seqs
            .as_ref()
            .is_some_and(|v| !v.is_empty());
        let has_dms = params.scan_mutagenesis_span.is_some();

        let (ep_max_cols, ep_top_k) = Self::epistasis_bounds(&params, &audit_mode);
        let (clade_profile, hoisted) = svc.build_hoisted_epistasis_table_with_clade(
            ClusterSelector::ById(cluster_id),
            scope_bm.as_ref(),
            ep_max_cols,
            ep_top_k,
        )?;

        let include_epistasis = matches!(
            audit_mode,
            ConstructAuditMode::ViolationsAndEpistasis { .. }
        );
        let mut val = match audit_mode {
            ConstructAuditMode::EpistasisOnly { .. } => {
                let report = &hoisted.epistasis_report;
                json!({
                    "vault": concrete_vname,
                    "cluster_id": report.cluster_id.get(),
                    "evaluated_seqs": clade_profile.matched_seq_count,
                    "epistasis_gating_mode": hoisted.gating_mode,
                    "active_columns": report.active_columns,
                    "top_couplings": report.top_couplings,
                })
            }
            ConstructAuditMode::ViolationsOnly { construct_residues }
            | ConstructAuditMode::ViolationsAndEpistasis {
                construct_residues, ..
            } => {
                let eval_ctx = McpViolationEvalCtx {
                    svc: &svc,
                    concrete_vname: &concrete_vname,
                    cluster_id,
                    construct_residues: &construct_residues,
                    clade_profile: &clade_profile,
                    hoisted: &hoisted,
                    intent: params.resolve_intent(),
                    include_rescue: params.include_rescue,
                };
                let mut v = Self::evaluate_construct_violations_json(&eval_ctx)?;
                if include_epistasis && let Some(obj) = v.as_object_mut() {
                    let report = &hoisted.epistasis_report;
                    obj.insert("active_columns".to_owned(), json!(report.active_columns));
                    obj.insert("top_couplings".to_owned(), json!(report.top_couplings));
                }
                v
            }
        };

        if has_batch || has_dms {
            self.attach_hoisted_batch_and_dms(&hoisted, &params, &mut val)?;
        } else if let Some(ref out_path) = params.output_path {
            let full_bytes = serde_json::to_vec_pretty(&val)?;
            self.stamp_exported_artifact(out_path, full_bytes, &mut val)?;
        }
        Self::enforce_evaluate_construct_frame_budget(&mut val, params.include_rescue);

        Ok(val)
    }

    #[inline]
    fn epistasis_bounds(
        params: &EvaluateConstructParams,
        audit_mode: &ConstructAuditMode,
    ) -> (usize, usize) {
        match *audit_mode {
            ConstructAuditMode::EpistasisOnly {
                max_active_cols,
                top_k,
            }
            | ConstructAuditMode::ViolationsAndEpistasis {
                max_active_cols,
                top_k,
                ..
            } => (max_active_cols, top_k),
            ConstructAuditMode::ViolationsOnly { .. } => (
                params.max_active_cols.unwrap_or(32).clamp(2, 64),
                params.top_k.unwrap_or(8).clamp(1, 16),
            ),
        }
    }

    fn stamp_exported_artifact(
        &self,
        out_path: &str,
        full_bytes: Vec<u8>,
        val: &mut Value,
    ) -> anyhow::Result<()> {
        let exported_bytes = full_bytes.len();
        let (written_path, download_url) =
            self.write_or_sink_artifact(Some(out_path), full_bytes)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("exported_path".to_owned(), json!(written_path));
            obj.insert("exported_bytes".to_owned(), json!(exported_bytes));
            obj.insert("output_path".to_owned(), json!(written_path));
            obj.insert("download_url".to_owned(), json!(download_url));
        }
        Ok(())
    }

    fn enforce_evaluate_construct_frame_budget(val: &mut Value, include_rescue: bool) {
        const STAGE_A_PAYLOAD_TARGET_BYTES: usize = 1500;
        const RESCUE_PAYLOAD_TARGET_BYTES: usize = 3600;
        let target_bytes = if include_rescue {
            RESCUE_PAYLOAD_TARGET_BYTES
        } else {
            STAGE_A_PAYLOAD_TARGET_BYTES
        };
        Self::prune_non_active_developability_fields(val);
        if serde_json::to_vec(val).map_or(0, |b| b.len()) <= target_bytes {
            return;
        }
        if let Some(obj) = val.as_object_mut() {
            if obj
                .get("cleavage_profile")
                .and_then(|c| c.get("cleavage_pos_1based"))
                .is_none_or(Value::is_null)
            {
                obj.remove("cleavage_profile");
            }
            if !obj
                .get("buffer_audit")
                .and_then(|b| b.get("in_precipitation_zone"))
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                obj.remove("buffer_audit");
            }
        }
        if serde_json::to_vec(val).map_or(0, |b| b.len()) <= target_bytes {
            return;
        }
        Self::truncate_stage1_construct_arrays(val);
        if serde_json::to_vec(val).map_or(0, |b| b.len()) <= target_bytes {
            return;
        }
        if let Some(obj) = val.as_object_mut()
            && let Some(crop) = obj
                .get_mut("soluble_core_crop")
                .and_then(Value::as_object_mut)
        {
            crop.remove("topology_spans");
            crop.remove("rationale");
        }
        if serde_json::to_vec(val).map_or(0, |b| b.len()) <= target_bytes {
            return;
        }
        Self::truncate_stage2_construct_arrays(val, target_bytes);
    }

    fn prune_non_active_developability_fields(val: &mut Value) {
        let Some(obj) = val.as_object_mut() else {
            return;
        };
        if let Some(arr) = obj
            .get_mut("recommended_variants")
            .and_then(Value::as_array_mut)
        {
            for item in arr {
                if let Some(v_obj) = item.as_object_mut() {
                    v_obj.remove("sequence");
                    v_obj.remove("fasta_snippet");
                }
            }
        }
        if let Some(crop) = obj
            .get_mut("soluble_core_crop")
            .and_then(Value::as_object_mut)
            && !crop
                .get("crop_applied")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        {
            crop.remove("topology_spans");
        }
        if let Some(cleav) = obj
            .get_mut("cleavage_profile")
            .and_then(Value::as_object_mut)
            && cleav
                .get("detected_tags")
                .and_then(Value::as_array)
                .is_some_and(Vec::is_empty)
        {
            cleav.remove("detected_tags");
            cleav.remove("mature_n_degron");
        }
        if let Some(buf) = obj.get_mut("buffer_audit").and_then(Value::as_object_mut)
            && !buf
                .get("in_precipitation_zone")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        {
            buf.remove("recommended_acidic_buffer");
            buf.remove("recommended_basic_buffer");
        }
    }

    fn truncate_stage2_construct_arrays(val: &mut Value, target_bytes: usize) {
        if let Some(obj) = val.as_object_mut() {
            if let Some(arr) = obj.get_mut("diagnostics").and_then(Value::as_array_mut) {
                arr.truncate(3);
                for d in arr.iter_mut() {
                    if let Some(d_obj) = d.as_object_mut() {
                        d_obj.remove("remediation");
                    }
                }
            }
            if let Some(arr) = obj.get_mut("violations").and_then(Value::as_array_mut) {
                arr.truncate(4);
            }
            if let Some(arr) = obj.get_mut("top_couplings").and_then(Value::as_array_mut) {
                arr.truncate(4);
            }
            if let Some(rescue) = obj
                .get_mut("construct_rescue")
                .and_then(Value::as_object_mut)
            {
                if let Some(arr) = rescue
                    .get_mut("pross_rescue_mutations")
                    .and_then(Value::as_array_mut)
                {
                    arr.truncate(2);
                }
                if let Some(arr) = rescue.get_mut("serp_patches").and_then(Value::as_array_mut) {
                    arr.truncate(1);
                }
            }
        }
        if serde_json::to_vec(val).map_or(0, |b| b.len()) <= target_bytes {
            return;
        }
        if let Some(obj) = val.as_object_mut() {
            obj.remove("surface_audit");
            obj.remove("cleavage_profile");
            obj.remove("buffer_audit");
            obj.remove("inter_domain_linkers");
            obj.remove("recommended_variants");
        }
        if serde_json::to_vec(val).map_or(0, |b| b.len()) <= target_bytes {
            return;
        }
        if let Some(obj) = val.as_object_mut() {
            if let Some(arr) = obj.get_mut("diagnostics").and_then(Value::as_array_mut) {
                arr.truncate(1);
            }
            if let Some(arr) = obj.get_mut("violations").and_then(Value::as_array_mut) {
                arr.truncate(2);
            }
            if let Some(arr) = obj.get_mut("top_couplings").and_then(Value::as_array_mut) {
                arr.truncate(2);
            }
        }
    }

    fn truncate_stage1_construct_arrays(val: &mut Value) {
        let Some(obj) = val.as_object_mut() else {
            return;
        };
        if let Some(arr) = obj.get_mut("diagnostics").and_then(Value::as_array_mut) {
            arr.retain(|d| {
                !matches!(
                    d.get("severity").and_then(Value::as_str),
                    Some("pass" | "skipped")
                )
            });
            arr.truncate(5);
        }
        if let Some(arr) = obj.get_mut("violations").and_then(Value::as_array_mut) {
            arr.truncate(6);
        }
        if let Some(arr) = obj.get_mut("top_couplings").and_then(Value::as_array_mut) {
            arr.truncate(6);
        }
        if let Some(arr) = obj
            .get_mut("recommended_variants")
            .and_then(Value::as_array_mut)
        {
            arr.truncate(2);
        }
        if let Some(arr) = obj
            .get_mut("inter_domain_linkers")
            .and_then(Value::as_array_mut)
        {
            arr.truncate(2);
        }
        if let Some(rescue) = obj
            .get_mut("construct_rescue")
            .and_then(Value::as_object_mut)
        {
            if let Some(arr) = rescue
                .get_mut("pross_rescue_mutations")
                .and_then(Value::as_array_mut)
            {
                arr.truncate(4);
            }
            if let Some(arr) = rescue.get_mut("serp_patches").and_then(Value::as_array_mut) {
                arr.truncate(2);
            }
        }
        if let Some(surf) = obj.get_mut("surface_audit").and_then(Value::as_object_mut) {
            if let Some(arr) = surf
                .get_mut("surface_aggregation_patches")
                .and_then(Value::as_array_mut)
            {
                arr.truncate(2);
            }
            if let Some(arr) = surf
                .get_mut("exposed_free_cysteines")
                .and_then(Value::as_array_mut)
            {
                arr.truncate(2);
            }
            if let Some(arr) = surf
                .get_mut("electrostatic_patches")
                .and_then(Value::as_array_mut)
            {
                arr.truncate(2);
            }
        }
        if let Some(crop) = obj
            .get_mut("soluble_core_crop")
            .and_then(Value::as_object_mut)
            && let Some(arr) = crop.get_mut("topology_spans").and_then(Value::as_array_mut)
        {
            arr.truncate(4);
        }
    }

    fn attach_hoisted_batch_and_dms(
        &self,
        hoisted: &pvault_query::reader::HoistedClusterEpistasisTable,
        params: &EvaluateConstructParams,
        val: &mut Value,
    ) -> anyhow::Result<()> {
        let top_k = params.top_k.unwrap_or(10).clamp(1, 16);
        let base_residues: Option<Vec<Residue>> = params
            .construct_seq
            .as_deref()
            .map(pvault_core::epistasis::extract_construct_residues_clean)
            .filter(|v: &Vec<Residue>| !v.is_empty());
        let dms_cap = if params.output_path.is_some() {
            usize::from(pvault_query::reader::MAX_DMS_WINDOW_COLS) * 19
        } else {
            64
        };
        let mut suite =
            hoisted.evaluate_suite(&pvault_query::reader::HoistedConstructSuiteRequest {
                base_residues: base_residues.as_deref(),
                include_single_fitness: false,
                batch_construct_seqs: params.construct_seqs.as_deref(),
                dms_span_1idx: params.scan_mutagenesis_span,
                dms_top_k: dms_cap,
            })?;

        if let Some(ref out_path) = params.output_path {
            let mut full_export = val.clone();
            if let (Some(obj), Some(suite_obj)) = (
                full_export.as_object_mut(),
                serde_json::to_value(&suite)?.as_object(),
            ) {
                obj.extend(suite_obj.clone());
            }
            let full_bytes = serde_json::to_vec_pretty(&full_export)?;
            self.stamp_exported_artifact(out_path, full_bytes, val)?;
        }

        let inline_lb_cap = if suite.dms_window.is_some() {
            top_k.min(8)
        } else {
            top_k.min(16)
        };
        let inline_dms_cap = if suite.batch_leaderboard.is_some() {
            top_k.min(6)
        } else {
            top_k.min(10)
        };
        suite.truncate_inline(inline_lb_cap, inline_dms_cap);

        if let Some(obj) = val.as_object_mut() {
            if let Some(arr) = obj.get_mut("top_couplings").and_then(Value::as_array_mut) {
                arr.truncate(6);
            }
            if let Some(arr) = obj.get_mut("violations").and_then(Value::as_array_mut) {
                arr.truncate(6);
            }
            if let Some(suite_obj) = serde_json::to_value(&suite)?.as_object() {
                obj.extend(suite_obj.clone());
            }
        }
        Ok(())
    }

    fn evaluate_construct_violations_json(
        ctx: &McpViolationEvalCtx<'_, S>,
    ) -> anyhow::Result<Value> {
        let reader = ctx.svc.reader();
        let fitness = ctx
            .hoisted
            .evaluate_construct_residues(ctx.construct_residues);
        let prepared_3d = ctx.svc.evaluate_cluster_3d_surface_and_rescue(
            &pvault_query::service::Cluster3dConstructEvalRequest {
                cluster_id: ctx.cluster_id,
                construct_residues: ctx.construct_residues,
                intent: ctx.intent,
                rescue_spec: ctx
                    .include_rescue
                    .then_some((ctx.clade_profile, ctx.hoisted, 6, 3)),
            },
        );
        let pi_3d = prepared_3d
            .surface_audit
            .as_ref()
            .and_then(|s| s.isoelectric_point_3d);
        let summary = Self::build_construct_violations(
            reader,
            ctx.cluster_id,
            &ctx.hoisted.centroid_residues,
            ctx.construct_residues,
            ctx.clade_profile,
            &prepared_3d.cofactor_contact_positions,
        );
        let mut biophys =
            pvault_core::biophysics::BiophysicsSummaryDto::from_residues(ctx.construct_residues);
        let sp_cleavage_pos =
            pvault_core::biophysics::signal_peptide_cleavage_pos(ctx.construct_residues);
        let soluble_core_crop = &prepared_3d.soluble_core_crop;
        biophys.longest_idr = soluble_core_crop.max_idr_span_len_q();
        let cleavage_profile = pvault_core::biophysics::evaluate_cleavage_and_mature_profile(
            ctx.construct_residues,
            ctx.intent,
        );
        let buffer_audit =
            compute_mcp_mature_buffer_audit(ctx.construct_residues, &cleavage_profile, pi_3d);
        let inter_domain_linkers =
            pvault_core::biophysics::audit_inter_domain_linkers(ctx.construct_residues, &[], None);
        let variants = build_mcp_construct_variants(
            ctx.construct_residues,
            soluble_core_crop,
            &prepared_3d,
            ctx.clade_profile,
            summary.aligned_query_cols.as_deref(),
        );
        let preflight = build_mcp_preflight_summary(&McpPreflightInput {
            intent: ctx.intent,
            biophys: &biophys,
            cleavage: &cleavage_profile,
            buffer: &buffer_audit,
            soluble_core_crop,
            violation_count: summary.violation_count,
            ultraconserved_error_count: summary.ultraconserved_error_count,
            has_3d: prepared_3d.surface_audit.is_some(),
        });
        let mut out = json!({
            "vault": ctx.concrete_vname,
            "cluster_id": ctx.cluster_id.get(),
            "status": preflight.status,
            "error_count": preflight.error_count,
            "warning_count": preflight.warning_count,
            "skipped_count": preflight.skipped_count,
            "pass_count": preflight.pass_count,
            "intent": ctx.intent,
            "diagnostics": preflight.diagnostics,
            "evaluated_seqs": ctx.clade_profile.matched_seq_count,
            "epistasis_gating_mode": ctx.hoisted.gating_mode,
            "construct_len": ctx.construct_residues.len(),
            "pct_id_to_centroid": summary.pct_id_to_centroid,
            "cov_to_centroid": summary.cov_to_centroid,
            "bound_cofactors": prepared_3d.bound_cofactors,
            "violation_count": summary.violation_count,
            "violations": summary.violations,
            "construct_fitness": fitness,
            "construct_topology": {
                "has_signal_peptide": biophys.has_signal_peptide,
                "signal_peptide_cleavage_pos": sp_cleavage_pos,
                "tm_helices": biophys.tm_helices,
                "coiled_coils": biophys.coiled_coils,
                "longest_idr": biophys.longest_idr,
            },
            "cleavage_profile": cleavage_profile,
            "buffer_audit": buffer_audit,
            "soluble_core_crop": soluble_core_crop,
        });
        attach_optional_mcp_construct_fields(
            &mut out,
            &inter_domain_linkers,
            &prepared_3d,
            &variants,
        )?;
        Ok(out)
    }

    fn build_construct_violations(
        reader: &pvault_storage::reader::VaultReader<S>,
        cluster_id: ClusterId,
        centroid_res: &[Residue],
        construct_res: &[Residue],
        clade_profile: &pvault_query::reader::CladeConservationProfile,
        contact_positions: &[u16],
    ) -> ConstructViolationsSummary {
        let is_exact_vault_member =
            reader.is_exact_cluster_member(cluster_id, centroid_res, construct_res);
        let Some(eval) = pvault_query::reader::evaluate_construct_domain_violations(
            &pvault_query::reader::ConstructViolationEvalSpec {
                query: construct_res,
                centroid: centroid_res,
                clade_profile: Some(clade_profile),
                contact_positions,
                is_exact_vault_member,
            },
        ) else {
            return ConstructViolationsSummary {
                pct_id_to_centroid: None,
                cov_to_centroid: None,
                violation_count: 0,
                ultraconserved_error_count: 0,
                violations: Vec::new(),
                aligned_query_cols: None,
            };
        };
        let violation_count = eval.violations.len();
        let ultraconserved_error_count = eval
            .violations
            .iter()
            .filter(|v| {
                v.severity_tier == pvault_query::reader::ViolationSeverityTier::UltraconservedError
            })
            .count();
        let violations: Vec<Value> = eval
            .violations
            .iter()
            .take(16)
            .map(|v| {
                let defect_val = match v.defect {
                    ConstructDefect::Deleted { junction_query_pos } => {
                        if junction_query_pos.0 == u16::MAX {
                            json!({ "kind": "deleted" })
                        } else {
                            json!({
                                "kind": "deleted",
                                "query_pos_1based": junction_query_pos.0.saturating_add(1),
                            })
                        }
                    }
                    ConstructDefect::Substituted { query_pos, actual } => json!({
                        "kind": "substituted",
                        "query_pos_1based": query_pos.0.saturating_add(1),
                        "actual_residue": char::from(actual.to_ascii_upper()).to_string(),
                    }),
                };
                let in_cofactor_contact = contact_positions.contains(&v.centroid_col.0);
                json!({
                    "centroid_col": v.centroid_col.0,
                    "centroid_col_1based": v.centroid_col.0.saturating_add(1),
                    "conserved_residue": char::from(v.conserved_residue.to_ascii_upper()).to_string(),
                    "shannon_entropy_bits": v.shannon_entropy_bits,
                    "clade_occupancy": v.clade_occupancy,
                    "in_cofactor_contact": in_cofactor_contact,
                    "defect": defect_val,
                })
            })
            .collect();
        ConstructViolationsSummary {
            pct_id_to_centroid: Some(eval.pct_id_to_centroid.get()),
            cov_to_centroid: Some(eval.cov_to_centroid.get()),
            violation_count,
            ultraconserved_error_count,
            violations,
            aligned_query_cols: Some(eval.query_to_centroid_col),
        }
    }
}

struct ConstructViolationsSummary {
    pct_id_to_centroid: Option<u8>,
    cov_to_centroid: Option<u8>,
    violation_count: usize,
    ultraconserved_error_count: usize,
    violations: Vec<Value>,
    aligned_query_cols: Option<Vec<Option<CentroidPos>>>,
}

struct McpViolationEvalCtx<'a, S: VaultStorage> {
    svc: &'a pvault_query::service::VaultService<S>,
    concrete_vname: &'a str,
    cluster_id: ClusterId,
    construct_residues: &'a [Residue],
    clade_profile: &'a pvault_query::reader::CladeConservationProfile,
    hoisted: &'a pvault_query::reader::HoistedClusterEpistasisTable,
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    include_rescue: bool,
}

struct McpPreflightInput<'a> {
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    biophys: &'a pvault_core::biophysics::BiophysicsSummaryDto,
    cleavage: &'a pvault_core::biophysics::CleavageMatureProfileDto,
    buffer: &'a pvault_core::biophysics::IsoelectricBufferAuditDto,
    soluble_core_crop: &'a pvault_core::biophysics::SolubleCoreCropDto,
    violation_count: usize,
    ultraconserved_error_count: usize,
    has_3d: bool,
}

struct McpPreflightSummary {
    status: pvault_core::biophysics::ConstructPreFlightStatus,
    error_count: usize,
    warning_count: usize,
    skipped_count: usize,
    pass_count: usize,
    diagnostics: Vec<pvault_query::service::ConstructDiagnosticItemDto>,
}

fn build_mcp_construct_variants(
    construct_residues: &[Residue],
    soluble_core_crop: &pvault_core::biophysics::SolubleCoreCropDto,
    prepared_3d: &pvault_query::service::PreparedCluster3dConstructAudit,
    clade_profile: &pvault_query::reader::CladeConservationProfile,
    aligned_query_cols: Option<&[Option<CentroidPos>]>,
) -> Vec<pvault_query::service::SynthesizedConstructVariantDto> {
    let mut cc_mask = vec![false; construct_residues.len()];
    soluble_core_crop.mark_canonical_coiled_coil_heptad_mask(construct_residues, &mut cc_mask);
    pvault_query::service::synthesize_variant_panel_with_context(
        &pvault_query::service::VariantSynthesisContext {
            header: "construct",
            raw_residues: construct_residues,
            soluble_core_crop,
            surface_audit: prepared_3d.surface_audit.as_ref(),
            construct_rescue: prepared_3d.construct_rescue.as_ref(),
            clade_profile: Some(clade_profile),
            aligned_query_cols,
            quaternary_interface_mask: &cc_mask,
        },
    )
}

fn make_mcp_diag(
    severity: pvault_core::biophysics::ConstructDiagnosticSeverity,
    category: pvault_core::biophysics::ConstructDiagnosticCategory,
    span_1based: Option<[u16; 2]>,
    code: &str,
    message: String,
    remediation: Option<&str>,
    action_kind: Option<&str>,
) -> pvault_query::service::ConstructDiagnosticItemDto {
    pvault_query::service::ConstructDiagnosticItemDto {
        severity,
        category,
        chain_index: Some(0),
        chain_header: None,
        span_1based,
        code: code.to_owned(),
        message,
        remediation: remediation.map(str::to_owned),
        action_kind: action_kind.map(str::to_owned),
        action_payload: None,
    }
}

fn build_mcp_preflight_summary(input: &McpPreflightInput<'_>) -> McpPreflightSummary {
    use pvault_core::biophysics::{
        ConstructDiagnosticCategory, ConstructDiagnosticSeverity, ConstructPreFlightStatus,
    };

    let mut diags = build_mcp_topology_and_buffer_diags(
        input.intent,
        input.biophys,
        input.buffer,
        input.soluble_core_crop,
    );
    if !input.has_3d {
        diags.push(make_mcp_diag(
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            "SURFACE_3D_SKIPPED",
            "No linked .p3d 3D structure resolved for cluster; 3D SAP-8Å, PROPKA-lite 3D pI, and 3D disulfide checks skipped."
                .to_owned(),
            None,
            None,
        ));
    }
    diags.extend(build_mcp_nt_and_violation_diags(
        input.cleavage,
        input.violation_count,
        input.ultraconserved_error_count,
    ));
    diags.sort_by_key(|a| std::cmp::Reverse(a.severity));
    let error_count = diags
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Error)
        .count();
    let warning_count = diags
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Warning)
        .count();
    let skipped_count = diags
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Skipped)
        .count();
    let pass_count = diags
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Pass)
        .count();
    McpPreflightSummary {
        status: ConstructPreFlightStatus::from_counts(error_count, warning_count),
        error_count,
        warning_count,
        skipped_count,
        pass_count,
        diagnostics: diags,
    }
}

fn build_mcp_topology_and_buffer_diags(
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
    biophys: &pvault_core::biophysics::BiophysicsSummaryDto,
    buffer: &pvault_core::biophysics::IsoelectricBufferAuditDto,
    soluble_core_crop: &pvault_core::biophysics::SolubleCoreCropDto,
) -> Vec<pvault_query::service::ConstructDiagnosticItemDto> {
    use pvault_core::biophysics::{
        ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    };

    let mut diags = Vec::with_capacity(5);
    if biophys.tm_helices > 0 && intent != ConstructCompartmentIntent::Membrane {
        let can_crop_tm =
            soluble_core_crop.crop_applied && !soluble_core_crop.contains_transmembrane_helix();
        let mut tm_diag = make_mcp_diag(
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::TopologyAndIntent,
            soluble_core_crop.primary_tm_span_1based(),
            "TM_HELIX_SOLUBLE_MISMATCH",
            format!(
                "{} TM helix span(s) detected under {} intent.",
                biophys.tm_helices,
                intent.as_str()
            ),
            Some("Apply soluble-core crop or switch intent to membrane."),
            can_crop_tm.then_some("crop_soluble_core"),
        );
        if can_crop_tm {
            tm_diag.action_payload = Some(format!(
                "{}:{}",
                soluble_core_crop.recommended_start_pos, soluble_core_crop.recommended_end_pos
            ));
        }
        diags.push(tm_diag);
    } else {
        diags.push(make_mcp_diag(
            ConstructDiagnosticSeverity::Pass,
            ConstructDiagnosticCategory::TopologyAndIntent,
            None,
            "TOPOLOGY_INTENT_PASS",
            format!(
                "TM helix topology ({} TM) matches {} intent.",
                biophys.tm_helices,
                intent.as_str()
            ),
            None,
            None,
        ));
    }
    if buffer.in_precipitation_zone {
        let rem = format!(
            "Shift buffer to {} or {}.",
            buffer.recommended_acidic_buffer, buffer.recommended_basic_buffer
        );
        diags.push(make_mcp_diag(
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            None,
            "ISOELECTRIC_BUFFER_CRASH_PH74",
            format!(
                "Mature pI {:.2} (net charge {:+.1} at pH 7.4) is in the isoelectric precipitation zone.",
                buffer.active_pi, buffer.net_charge_ph74
            ),
            Some(&rem),
            None,
        ));
    } else {
        diags.push(make_mcp_diag(
            ConstructDiagnosticSeverity::Pass,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            None,
            "BUFFER_SOLUBILITY_PH74_PASS",
            format!(
                "Safe pH 7.4 solubility buffer window (pI {:.2}, Z = {:+.1}).",
                buffer.active_pi, buffer.net_charge_ph74
            ),
            None,
            None,
        ));
    }
    diags
}

fn build_mcp_nt_and_violation_diags(
    cleavage: &pvault_core::biophysics::CleavageMatureProfileDto,
    violation_count: usize,
    ultraconserved_error_count: usize,
) -> [pvault_query::service::ConstructDiagnosticItemDto; 2] {
    use pvault_core::biophysics::{ConstructDiagnosticCategory, ConstructDiagnosticSeverity};

    let nt_span = Some([cleavage.mature_start_1based, cleavage.mature_start_1based]);
    let nt_diag = if cleavage.nt_pyroglutamate_risk {
        make_mcp_diag(
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::CleavageAndTermini,
            nt_span,
            "MATURE_NT_PYROGLUTAMATE_RISK",
            format!(
                "Mature N-terminus '{}' risks pyroglutamate cyclization.",
                cleavage.neo_n_terminus
            ),
            Some("Use TEV (ENLYFQ/G) or SUMO scarless cleavage."),
            None,
        )
    } else {
        make_mcp_diag(
            ConstructDiagnosticSeverity::Pass,
            ConstructDiagnosticCategory::CleavageAndTermini,
            nt_span,
            "N_TERM_HALF_LIFE_PASS",
            format!(
                "Mature N-terminus '{}' has no pyroglutamate cyclization risk.",
                cleavage.neo_n_terminus
            ),
            None,
            None,
        )
    };
    let viol_diag = if ultraconserved_error_count > 0 {
        make_mcp_diag(
            ConstructDiagnosticSeverity::Error,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            None,
            "ULTRACONSERVED_VIOLATION",
            format!(
                "{violation_count} conserved MSA column violation(s) detected ({ultraconserved_error_count} ultraconserved/active-site error(s))."
            ),
            Some(
                "Restore wild-type clade consensus at ultraconserved / active-site / cofactor positions.",
            ),
            None,
        )
    } else if violation_count > 0 {
        make_mcp_diag(
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            None,
            "CONSERVED_COLUMN_VIOLATIONS",
            format!("{violation_count} conserved MSA column warning(s) detected."),
            Some("Inspect violations array if wild-type consensus stability is required."),
            None,
        )
    } else {
        make_mcp_diag(
            ConstructDiagnosticSeverity::Pass,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            None,
            "CLADE_CONSERVATION_PASS",
            "0 conserved MSA column violations detected.".to_owned(),
            None,
            None,
        )
    };
    [nt_diag, viol_diag]
}

fn compute_mcp_mature_buffer_audit(
    construct_residues: &[Residue],
    cleavage_profile: &pvault_core::biophysics::CleavageMatureProfileDto,
    pi_3d: Option<f32>,
) -> pvault_core::biophysics::IsoelectricBufferAuditDto {
    let mature_start_idx = usize::from(cleavage_profile.mature_start_1based.saturating_sub(1))
        .min(construct_residues.len());
    let mature_end_idx = usize::from(cleavage_profile.mature_end_1based)
        .min(construct_residues.len())
        .max(mature_start_idx);
    let mature_slice = &construct_residues[mature_start_idx..mature_end_idx];
    let mut buffer_audit =
        pvault_core::biophysics::evaluate_isoelectric_buffer_audit(if mature_slice.is_empty() {
            construct_residues
        } else {
            mature_slice
        });
    buffer_audit.attach_3d_pi(pi_3d);
    buffer_audit
}

fn attach_optional_mcp_construct_fields(
    out: &mut Value,
    inter_domain_linkers: &[pvault_core::biophysics::InterDomainLinkerAuditDto],
    prepared_3d: &pvault_query::service::PreparedCluster3dConstructAudit,
    variants: &[pvault_query::service::SynthesizedConstructVariantDto],
) -> anyhow::Result<()> {
    if let Some(obj) = out.as_object_mut() {
        if !inter_domain_linkers.is_empty() {
            obj.insert(
                "inter_domain_linkers".to_owned(),
                serde_json::to_value(inter_domain_linkers)?,
            );
        }
        if let Some(ref surf) = prepared_3d.surface_audit {
            obj.insert("surface_audit".to_owned(), serde_json::to_value(surf)?);
        }
        if let Some(ref rescue) = prepared_3d.construct_rescue {
            obj.insert("construct_rescue".to_owned(), serde_json::to_value(rescue)?);
        }
        if !variants.is_empty() {
            obj.insert(
                "recommended_variants".to_owned(),
                serde_json::to_value(variants)?,
            );
        }
    }
    Ok(())
}
