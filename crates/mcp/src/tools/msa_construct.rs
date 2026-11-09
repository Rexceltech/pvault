//! Monomer/Multimer MSA Materialization and Unified Construct Violation & Epistasis MCP Tools.

use super::parse_subsampling_mode;
use crate::McpServer;
use crate::protocol::{
    ConstructAuditMode, EvaluateConstructParams, MaterializeMsaParams, McpHeaderFormat,
    MsaSynthesisRequest,
};
use pvault_core::types::{
    CentroidPos, ClusterId, ColumnWindow, ConstructDefect, Percentage, PercentageRange, Residue,
    RowWindow,
};
use pvault_query::colabfold::{
    ColabFoldSearchMode, DEFAULT_MAX_TOTAL_SEQS, MultiClusterMsaQuery, ParalogPairingStrategy,
    VaultColabFoldExt,
};
use pvault_query::reader::{
    ClusterFacetFilter, ClusterSelector, ColumnConstraint, MsaExportQuery, MsaHeaderFormat,
    MsaProjectionMode, MsaSubsamplingMode, VaultExportExt, VaultViewportExt, ViewportQuery,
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
                let mut v = Self::evaluate_construct_violations_json(
                    &svc,
                    &concrete_vname,
                    cluster_id,
                    scope_bm.as_ref(),
                    &construct_residues,
                    &clade_profile,
                    &hoisted,
                )?;
                if include_epistasis && let Some(obj) = v.as_object_mut() {
                    let report = &hoisted.epistasis_report;
                    obj.insert("active_columns".to_owned(), json!(report.active_columns));
                    obj.insert("top_couplings".to_owned(), json!(report.top_couplings));
                }
                if params.include_rescue
                    && let Some(obj) = v.as_object_mut()
                {
                    let rescue = svc.evaluate_construct_rescue_report(
                        cluster_id,
                        &construct_residues,
                        &clade_profile,
                        &hoisted,
                        6,
                        3,
                    );
                    obj.insert(
                        "construct_rescue".to_owned(),
                        serde_json::to_value(&rescue)?,
                    );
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
        const STAGE_A_PAYLOAD_TARGET_BYTES: usize = 1750;
        const RESCUE_PAYLOAD_TARGET_BYTES: usize = 3600;
        let target_bytes = if include_rescue {
            RESCUE_PAYLOAD_TARGET_BYTES
        } else {
            STAGE_A_PAYLOAD_TARGET_BYTES
        };
        if let Some(obj) = val.as_object_mut()
            && let Some(crop) = obj
                .get_mut("soluble_core_crop")
                .and_then(Value::as_object_mut)
        {
            let crop_applied = crop
                .get("crop_applied")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if !crop_applied {
                crop.remove("topology_spans");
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
        if let Some(obj) = val.as_object_mut() {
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
        }
    }

    fn truncate_stage1_construct_arrays(val: &mut Value) {
        let Some(obj) = val.as_object_mut() else {
            return;
        };
        if let Some(arr) = obj.get_mut("violations").and_then(Value::as_array_mut) {
            arr.truncate(6);
        }
        if let Some(arr) = obj.get_mut("top_couplings").and_then(Value::as_array_mut) {
            arr.truncate(6);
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
        svc: &pvault_query::service::VaultService<S>,
        concrete_vname: &str,
        cluster_id: ClusterId,
        scope_bm: Option<&RoaringBitmap>,
        construct_residues: &[Residue],
        clade_profile: &pvault_query::reader::CladeConservationProfile,
        hoisted: &pvault_query::reader::HoistedClusterEpistasisTable,
    ) -> anyhow::Result<Value> {
        let reader = svc.reader();
        let fitness = hoisted.evaluate_construct_residues(construct_residues);
        let (bound_cofactors, contact_positions, surface_audit) = reader
            .cluster_meta(cluster_id)
            .and_then(|m| pvault_core::types::SeqId::new(m.first_seq_id))
            .and_then(|sid| {
                let rep_seq = reader.decode_sequence(sid).ok()?;
                let ens = svc.resolve_sequence_ensemble_3d(sid, &rep_seq).ok()?;
                let surf = ens
                    .ensemble
                    .state0
                    .reconstruct_full(&rep_seq)
                    .ok()
                    .map(|atoms0| {
                        let seq_for_audit = if construct_residues.len() == atoms0.len() {
                            construct_residues
                        } else {
                            &rep_seq
                        };
                        let (_, s) =
                            pvault_query::service::compute_spatial_conservation_hse_and_sap(
                                &atoms0,
                                Some(seq_for_audit),
                                None,
                            );
                        json!({
                            "max_sap_8a": s.max_sap_8a,
                            "surface_aggregation_patches": s.surface_aggregation_patches,
                            "disulfide_pairs": s.disulfide_pairs,
                            "exposed_free_cysteines": s.exposed_free_cysteines,
                            "buried_free_cysteines_count": s.buried_free_cysteines_count,
                        })
                    });
                Some((ens.bound_cofactors, ens.cofactor_contact_positions, surf))
            })
            .unwrap_or_else(|| (Vec::new(), Vec::new(), None));
        let summary = Self::build_construct_violations(
            reader,
            cluster_id,
            scope_bm,
            construct_residues,
            clade_profile,
            &contact_positions,
        )?;
        let biophys =
            pvault_core::biophysics::BiophysicsSummaryDto::from_residues(construct_residues);
        let sp_cleavage_pos =
            pvault_core::biophysics::signal_peptide_cleavage_pos(construct_residues);
        let soluble_core_crop =
            pvault_core::biophysics::compute_soluble_core_crop(construct_residues);
        let mut out = json!({
            "vault": concrete_vname,
            "cluster_id": cluster_id.get(),
            "evaluated_seqs": clade_profile.matched_seq_count,
            "epistasis_gating_mode": hoisted.gating_mode,
            "construct_len": construct_residues.len(),
            "pct_id_to_centroid": summary.pct_id_to_centroid,
            "cov_to_centroid": summary.cov_to_centroid,
            "bound_cofactors": bound_cofactors,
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
            "soluble_core_crop": soluble_core_crop,
        });
        if let (Some(surf), Some(obj)) = (surface_audit, out.as_object_mut()) {
            obj.insert("surface_audit".to_owned(), surf);
        }
        Ok(out)
    }

    fn build_construct_violations(
        reader: &pvault_storage::reader::VaultReader<S>,
        cluster_id: ClusterId,
        scope_bm: Option<&RoaringBitmap>,
        construct_res: &[Residue],
        clade_profile: &pvault_query::reader::CladeConservationProfile,
        contact_positions: &[u16],
    ) -> anyhow::Result<ConstructViolationsSummary> {
        let vp_query = ViewportQuery {
            cluster_id,
            filtered_seqs: scope_bm,
            rows: RowWindow::from_raw(0, 1).unwrap_or(RowWindow {
                offset: 0,
                limit: NonZeroU16::MIN,
            }),
            cols: None,
            pinned_query: Some(construct_res),
            clade_profile: Some(clade_profile),
        };
        let tile = reader.reconstruct_cluster_viewport(&vp_query)?;
        let mut all_violations = tile.construct_violations.clone();
        if let Some(ref aligned_cols) = tile.pinned_query_aligned_cols {
            let start_q_0 = tile
                .pinned_query_span
                .map_or(0u16, |s| s.aligned_start_1based.get().saturating_sub(1));
            for &c_idx in contact_positions {
                if all_violations.iter().any(|v| v.centroid_col.0 == c_idx) {
                    continue;
                }
                let Some(col_stat) = clade_profile.columns.get(c_idx as usize) else {
                    continue;
                };
                let Some(&aligned_b) = aligned_cols.get(c_idx as usize) else {
                    continue;
                };
                let defect = if aligned_b == b'-' {
                    Some(ConstructDefect::Deleted)
                } else if let Some(actual) = Residue::from_ascii(aligned_b)
                    && actual != col_stat.dominant_residue
                {
                    let non_gaps_before = aligned_cols[..c_idx as usize]
                        .iter()
                        .filter(|&&b| b != b'-')
                        .count();
                    let q_pos = start_q_0
                        .saturating_add(u16::try_from(non_gaps_before).unwrap_or(u16::MAX));
                    Some(ConstructDefect::Substituted {
                        query_pos: pvault_core::types::QueryPos(q_pos),
                        actual,
                    })
                } else {
                    None
                };
                if let Some(defect) = defect {
                    all_violations.push(pvault_query::reader::ConstructViolation {
                        centroid_col: CentroidPos(c_idx),
                        conserved_residue: col_stat.dominant_residue,
                        defect,
                        shannon_entropy_bits: col_stat.shannon_entropy_bits,
                        clade_occupancy: col_stat.occupancy,
                    });
                }
            }
            all_violations.sort_by_key(|v| {
                (
                    contact_positions.binary_search(&v.centroid_col.0).is_err(),
                    v.centroid_col.0,
                )
            });
        }
        let violation_count = all_violations.len();
        let violations: Vec<Value> = all_violations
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
                let in_cofactor_contact = contact_positions.binary_search(&v.centroid_col.0).is_ok();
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
        Ok(ConstructViolationsSummary {
            pct_id_to_centroid: tile.pinned_query_pct_id.map(Percentage::get),
            cov_to_centroid: tile.pinned_query_cov.map(Percentage::get),
            violation_count,
            violations,
        })
    }
}

struct ConstructViolationsSummary {
    pct_id_to_centroid: Option<u8>,
    cov_to_centroid: Option<u8>,
    violation_count: usize,
    violations: Vec<Value>,
}
