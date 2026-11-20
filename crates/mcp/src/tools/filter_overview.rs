//! Vault Overview and Metadata/PROSITE Filter MCP Tool Handlers (`pvault_vault_overview`, `pvault_filter_metadata`).

use super::decode_seq_string;
use super::export_formats::{
    serialize_wide_federated_filtered_records, serialize_wide_filtered_records,
    serialize_wide_structure_chains,
};
use super::formatting::{
    compact_vault_overview_for_mcp, extract_positive_prosite_patterns,
    format_filter_metadata_response, format_filter_record_inline, format_structure_chain_inline,
};
use crate::McpServer;
use crate::handle_store::HandleUniverseScope;
use crate::protocol::{
    FilterMetadataParams, FilterProjectionMask, MAX_MCP_EXPORT_ROWS, McpExportSpec,
    McpPrositeScanMode, VaultOverviewParams,
};
use pvault_query::dsl::{
    ClusterCountSource, ExplainPassesDto, FieldPredicate, FilterExpr, FilterFloatPrecision,
    FilterHistogramPolicy, FilterPageRequest, FilterRecordProjection, FilterSortChain,
    QueryExplainPlanDto, QueryFromTarget, QuerySelectSpec, QueryStatement, SelectColumn,
    build_p3d_chain_explain_plan, format_filter_expr,
};
use pvault_query::service::{
    MetadataFilterSpec, QueryStatementExecOptions, QueryStatementOutcome, VaultService,
    VaultTargetQuery, execute_structures_query_statement, federated_explain_filter_metadata,
    federated_filter_metadata_with_summary, federated_materialize_filtered_seq_page,
    project_structure_chains, project_vault_records,
};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde_json::{Value, json};

const MCP_INLINE_SELECT_SEQ_MAX_CHARS: usize = 256;

fn apply_mcp_prosite_scan_mode(
    expr: FilterExpr,
    mode_opt: Option<McpPrositeScanMode>,
) -> (FilterExpr, Option<McpPrositeScanMode>) {
    if let Some(mode) = mode_opt
        && expr.contains_prosite_motif()
    {
        if matches!(mode, McpPrositeScanMode::CentroidFast) {
            return (
                FilterExpr::And(vec![
                    expr,
                    FilterExpr::Pred(FieldPredicate::IsCentroid(true)),
                ]),
                Some(mode),
            );
        }
        return (expr, Some(mode));
    }
    (expr, None)
}

fn stamp_scan_mode_and_precision(
    out: &mut Value,
    scan_mode: Option<McpPrositeScanMode>,
    float_precision: FilterFloatPrecision,
) {
    out["float_precision"] = json!(float_precision.as_str());
    if let Some(mode) = scan_mode {
        out["prosite_scan_mode"] = json!(match mode {
            McpPrositeScanMode::CentroidFast => "centroid_fast",
            McpPrositeScanMode::Deep => "deep",
        });
    }
}

impl<S: VaultStorage> McpServer<S> {
    /// Tool 0: `pvault_vault_overview`
    pub(crate) fn tool_vault_overview(&self, args: &Value) -> anyhow::Result<Value> {
        let params: VaultOverviewParams = serde_json::from_value(args.clone())?;
        let mask = params.projection_mask();
        let (concrete_vname, svc) = self.resolve_primary_vault(params.vault.as_deref())?;
        let mut val = compact_vault_overview_for_mcp(svc.vault_overview(), mask)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("vault".to_owned(), json!(concrete_vname));
            obj.insert("default_vault".to_owned(), json!(self.default_vault_name()));
            obj.insert(
                "registered_vaults".to_owned(),
                json!(self.registered_vault_names()),
            );
            if !self.registered_vault_groups().is_empty() {
                obj.insert(
                    "vault_groups".to_owned(),
                    json!(self.registered_vault_groups()),
                );
            }
        }
        Ok(val)
    }

    fn explain_page_for_mcp_params(
        params: &FilterMetadataParams,
        has_export: bool,
        sort_chain: FilterSortChain,
        mask: FilterProjectionMask,
    ) -> FilterPageRequest {
        let float_precision = params.resolved_float_precision();
        let histograms = if mask.has_histograms() && !has_export {
            FilterHistogramPolicy::IncludeHistograms
        } else {
            FilterHistogramPolicy::SkipHistograms
        };
        if has_export {
            let max_exp = u16::try_from(MAX_MCP_EXPORT_ROWS).unwrap_or(5_000);
            let exp_limit = params.limit.map_or(max_exp, |l| l.min(max_exp));
            return FilterPageRequest::new(params.offset, exp_limit, sort_chain.primary())
                .with_sort_chain(sort_chain)
                .with_histograms(histograms)
                .with_float_precision(float_precision);
        }
        match params.limit {
            Some(0) => FilterPageRequest::new(params.offset, 0, sort_chain.primary())
                .with_sort_chain(sort_chain)
                .with_histograms(histograms)
                .with_float_precision(float_precision),
            limit_opt => {
                let page_limit = limit_opt.map_or(8, |l| l.min(16));
                FilterPageRequest::new_interactive(params.offset, Some(page_limit))
                    .with_sort_chain(sort_chain)
                    .with_histograms(histograms)
                    .with_float_precision(float_precision)
            }
        }
    }

    fn explain_filter_metadata_federated(
        target_label: &str,
        targets: &[(String, VaultService<S>)],
        expr: FilterExpr,
        params: &FilterMetadataParams,
        has_export: bool,
        sort_chain: FilterSortChain,
    ) -> anyhow::Result<Value> {
        let mask = params.projection_mask();
        let explain_spec = MetadataFilterSpec::new(expr).with_page(
            Self::explain_page_for_mcp_params(params, has_export, sort_chain, mask),
        );
        let plan = federated_explain_filter_metadata(
            targets,
            Some(target_label),
            &explain_spec,
            params.where_clause.as_deref(),
        )?;
        Ok(compact_explain_plan_to_budget(&plan, 3_600))
    }

    fn export_federated_filter_records(
        &self,
        target_label: &str,
        targets: &[(String, VaultService<S>)],
        expr: FilterExpr,
        page_opts: FederatedFilterExportOpts<'_>,
    ) -> anyhow::Result<Value> {
        let max_exp = u16::try_from(MAX_MCP_EXPORT_ROWS).unwrap_or(5_000);
        let export_limit = page_opts.limit.map_or(max_exp, |l| l.clamp(1, max_exp));
        let page = FilterPageRequest::new(
            page_opts.offset,
            export_limit,
            page_opts.sort_chain.primary(),
        )
        .with_sort_chain(page_opts.sort_chain)
        .with_histograms(FilterHistogramPolicy::SkipHistograms)
        .with_float_precision(page_opts.float_precision);
        let spec = MetadataFilterSpec::new(expr).with_page(page);
        let exported_records = federated_materialize_filtered_seq_page(targets, &spec, page)?;
        let exported_rows = exported_records.len();
        let payload_bytes = serialize_wide_federated_filtered_records(
            targets,
            &exported_records,
            page_opts.export_spec.format,
        )?;
        let (out_path, download_url) =
            self.write_or_sink_artifact(Some(&page_opts.export_spec.path), payload_bytes)?;
        Ok(json!({
            "handle_id": Value::Null,
            "vault": target_label,
            "exported_rows": exported_rows,
            "format": page_opts.export_spec.format.as_str(),
            "output_path": out_path,
            "download_url": download_url,
        }))
    }

    fn filter_metadata_federated(
        &self,
        target_label: &str,
        targets: &[(String, VaultService<S>)],
        params: &FilterMetadataParams,
        export_spec: Option<&McpExportSpec>,
        sort_chain: FilterSortChain,
    ) -> anyhow::Result<Value> {
        let float_precision = params.resolved_float_precision();
        let raw_expr = FilterExpr::parse_opt(params.where_clause.as_deref())?;
        let (expr, active_scan_mode) =
            apply_mcp_prosite_scan_mode(raw_expr, params.prosite_scan_mode);
        if params.explain {
            return Self::explain_filter_metadata_federated(
                target_label,
                targets,
                expr,
                params,
                export_spec.is_some(),
                sort_chain,
            );
        }

        if let Some(exp) = export_spec {
            return self.export_federated_filter_records(
                target_label,
                targets,
                expr,
                FederatedFilterExportOpts {
                    offset: params.offset,
                    limit: params.limit,
                    sort_chain,
                    float_precision,
                    export_spec: exp,
                },
            );
        }

        let mask = params.projection_mask();
        let page_limit = params.limit.map_or(8, |l| l.min(16));
        let mut out = format_federated_filter_summary(
            target_label,
            targets,
            &expr,
            FederatedFilterPageOpts {
                offset: params.offset,
                page_limit,
                sort_chain,
                mask,
                projection: mask.to_record_projection_chain(sort_chain, float_precision),
                float_precision,
                select_cols: None,
            },
        )?;
        stamp_scan_mode_and_precision(&mut out, active_scan_mode, float_precision);
        Ok(out)
    }

    pub(super) fn export_filter_bitmap_records(
        &self,
        svc: &VaultService<S>,
        entry: &crate::handle_store::ResultSetEntry,
        bitmap: &RoaringBitmap,
        sort_chain: FilterSortChain,
        float_precision: FilterFloatPrecision,
        export_spec: &McpExportSpec,
    ) -> anyhow::Result<Value> {
        let mut exported_records = Vec::new();
        let page_step = pvault_query::dsl::MAX_FILTER_PAGE_LIMIT;
        let mut cur_offset = 0u64;
        while exported_records.len() < MAX_MCP_EXPORT_ROWS && cur_offset < bitmap.len() {
            let rem = u16::try_from(
                (MAX_MCP_EXPORT_ROWS - exported_records.len()).min(usize::from(page_step)),
            )
            .unwrap_or(page_step);
            if rem == 0 {
                break;
            }
            let page = FilterPageRequest::new_interactive(cur_offset, Some(rem))
                .with_sort_chain(sort_chain)
                .with_float_precision(float_precision);
            let chunk = svc.materialize_filter_page(bitmap, page)?;
            if chunk.is_empty() {
                break;
            }
            cur_offset = cur_offset.saturating_add(u64::try_from(chunk.len()).unwrap_or(0));
            exported_records.extend(chunk);
        }
        let exported_rows = exported_records.len();
        let payload_bytes =
            serialize_wide_filtered_records(svc.reader(), &exported_records, export_spec.format)?;
        let (out_path, download_url) =
            self.write_or_sink_artifact(Some(&export_spec.path), payload_bytes)?;
        Ok(json!({
            "handle_id": entry.handle_id,
            "vault": entry.vault_name,
            "matched_seq_count": entry.seq_bitmap.len(),
            "matched_cluster_count": entry.cluster_bitmap.len(),
            "exported_rows": exported_rows,
            "format": export_spec.format.as_str(),
            "output_path": out_path,
            "download_url": download_url,
        }))
    }

    fn resolve_or_mint_bare_handle_entry(
        &mut self,
        svc: &VaultService<S>,
        concrete_vname: &str,
        spec: &MetadataFilterSpec,
        bare_handle_id: Option<crate::handle_store::ResultSetHandleId>,
    ) -> anyhow::Result<crate::handle_store::ResultSetEntry> {
        let concrete_vault_opt = Some(concrete_vname);
        if let Some(existing_hid) = bare_handle_id
            && let Ok(existing_entry) = self
                .handles
                .get_for_vault(existing_hid, svc.reader(), concrete_vault_opt)
                .cloned()
        {
            let scope_matches = match svc.universe_mask() {
                None => existing_entry.universe_scope == HandleUniverseScope::Unmasked,
                Some(umask) => {
                    existing_entry.universe_scope == HandleUniverseScope::TierMasked
                        && existing_entry
                            .vault_name
                            .eq_ignore_ascii_case(concrete_vname)
                        && existing_entry.seq_bitmap.is_subset(umask)
                }
            };
            if scope_matches {
                return Ok(existing_entry);
            }
            let masked_bm = match svc.universe_mask() {
                Some(umask) => &existing_entry.seq_bitmap & umask,
                None => existing_entry.seq_bitmap,
            };
            return Ok(self.store_handle_for_service(svc, concrete_vault_opt, masked_bm));
        }
        let bitmap = svc.filter_metadata(spec)?;
        Ok(self.store_handle_for_service(svc, concrete_vault_opt, bitmap))
    }

    /// Tool 1: `pvault_filter_metadata`
    pub(crate) fn tool_filter_metadata(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: FilterMetadataParams = serde_json::from_value(args.clone())?;
        if let Some(raw_stmt) = extract_query_statement_input(&params)? {
            return self.execute_mcp_query_statement(raw_stmt, &params);
        }

        let sort_chain = params.resolved_sort_chain()?;
        let export_spec = params.export_spec()?;
        let mask = params.projection_mask();

        let resolved = self.resolve_vault_targets(params.vault.as_deref())?;
        let has_handle_vault = FilterExpr::parse_opt(params.where_clause.as_deref())
            .ok()
            .and_then(|e| self.find_handle_vault_in_expr(&e))
            .is_some();
        if resolved.targets.len() > 1 && !has_handle_vault {
            return self.filter_metadata_federated(
                &resolved.target_label,
                &resolved.targets,
                &params,
                export_spec.as_ref(),
                sort_chain,
            );
        }

        let (concrete_vname, svc) = self.resolve_smart_primary_vault(
            params.vault.as_deref(),
            None,
            params.where_clause.as_deref(),
        )?;
        let concrete_vault_opt = Some(concrete_vname.as_str());
        let float_precision = params.resolved_float_precision();
        let (mut spec, bare_handle_id) = self.resolve_where_spec(
            params.where_clause.as_deref(),
            svc.reader(),
            concrete_vault_opt,
        )?;
        let (eff_expr, active_scan_mode) =
            apply_mcp_prosite_scan_mode(spec.expr, params.prosite_scan_mode);
        spec.expr = eff_expr;
        if params.explain {
            let explain_spec = spec.with_page(Self::explain_page_for_mcp_params(
                &params,
                export_spec.is_some(),
                sort_chain,
                mask,
            ));
            let plan = svc.explain_filter_metadata(
                &explain_spec,
                concrete_vault_opt,
                params.where_clause.as_deref(),
            );
            return Ok(compact_explain_plan_to_budget(&plan, 3_600));
        }

        let page_limit = params.limit.map_or(8, |l| l.min(16));
        let histogram_policy = if mask.has_histograms() {
            FilterHistogramPolicy::IncludeHistograms
        } else {
            FilterHistogramPolicy::SkipHistograms
        };
        let page = FilterPageRequest::new_interactive(params.offset, Some(page_limit))
            .with_sort_chain(sort_chain)
            .with_histograms(histogram_policy)
            .with_projection(mask.to_record_projection_chain(sort_chain, float_precision))
            .with_float_precision(float_precision);
        spec = spec.with_page(page);

        let entry =
            self.resolve_or_mint_bare_handle_entry(&svc, &concrete_vname, &spec, bare_handle_id)?;

        if let Some(ref exp) = export_spec {
            return self.export_filter_bitmap_records(
                &svc,
                &entry,
                &entry.seq_bitmap,
                sort_chain,
                float_precision,
                exp,
            );
        }

        let report = svc.build_filter_report_from_bitmap_with_cluster_count_and_expr(
            entry.seq_bitmap.clone(),
            ClusterCountSource::Precomputed(entry.cluster_bitmap.len()),
            page,
            Some(&spec.expr),
        )?;

        let mut out = format_filter_metadata_response(
            svc.reader(),
            &entry,
            &report.summary,
            &spec.expr,
            mask,
        );
        stamp_scan_mode_and_precision(&mut out, active_scan_mode, float_precision);
        Ok(out)
    }

    fn execute_mcp_query_statement(
        &mut self,
        raw_stmt: &str,
        params: &FilterMetadataParams,
    ) -> anyhow::Result<Value> {
        let mut stmt = QueryStatement::parse(raw_stmt)?;
        let export_spec = params.export_spec()?;
        let mask = params.projection_mask();
        let sort_chain = if params.sort.is_some() {
            params.resolved_sort_chain()?
        } else {
            stmt.order_by.unwrap_or_default()
        };
        let offset = if params.offset > 0 {
            params.offset
        } else {
            stmt.offset.unwrap_or(0)
        };
        let inline_limit = params.limit.or(stmt.limit).map_or(8, |l| l.min(16));
        let float_precision = params
            .float_precision
            .or(stmt.float_precision)
            .unwrap_or(FilterFloatPrecision::Quantized);
        let selected_columns = stmt.select.column_names();

        match &stmt.from {
            QueryFromTarget::Structures => {
                if matches!(
                    params.prosite_scan_mode,
                    Some(McpPrositeScanMode::CentroidFast)
                ) && stmt.where_expr.contains_prosite_motif()
                {
                    anyhow::bail!(
                        "prosite_scan_mode='centroid_fast' requires a .pvault sequence vault target (not FROM structures)"
                    );
                }
                self.execute_mcp_structures_statement(
                    raw_stmt,
                    &stmt,
                    &McpQueryStmtRuntime {
                        offset,
                        inline_limit,
                        sort_chain,
                        mask,
                        explain: params.explain,
                        float_precision,
                        active_scan_mode: None,
                        export_spec: export_spec.as_ref(),
                        selected_columns,
                        explicit_limit: params.limit.or(stmt.limit),
                    },
                )
            }
            QueryFromTarget::Vaults(names) => {
                let vault_names = names.clone();
                let (eff_where, active_scan_mode) =
                    apply_mcp_prosite_scan_mode(stmt.where_expr, params.prosite_scan_mode);
                stmt.where_expr = eff_where;
                self.execute_mcp_vaults_statement(
                    raw_stmt,
                    &vault_names,
                    &stmt,
                    McpQueryStmtRuntime {
                        offset,
                        inline_limit,
                        sort_chain,
                        mask,
                        explain: params.explain,
                        float_precision,
                        active_scan_mode,
                        export_spec: export_spec.as_ref(),
                        selected_columns,
                        explicit_limit: params.limit.or(stmt.limit),
                    },
                )
            }
        }
    }

    fn execute_mcp_structures_statement(
        &self,
        raw_stmt: &str,
        stmt: &QueryStatement,
        rt: &McpQueryStmtRuntime<'_>,
    ) -> anyhow::Result<Value> {
        if expr_contains_session_handle(&stmt.where_expr) {
            anyhow::bail!(
                "Session handles (@h_xxxx) are scoped to a single .pvault and cannot be used in FROM structures"
            );
        }
        let Some(p3d) = self
            .p3d_reader
            .clone()
            .or_else(|| self.catalog.find_structure_vault())
        else {
            anyhow::bail!(
                "FROM structures requires an attached .p3d structure vault (pass --p3d or mount structures.p3d)"
            );
        };
        let raw_where = format_filter_expr(&stmt.where_expr);
        if rt.explain {
            let max_exp = u16::try_from(MAX_MCP_EXPORT_ROWS).unwrap_or(5_000);
            let limit = if rt.export_spec.is_some() {
                rt.explicit_limit.map_or(max_exp, |l| l.min(max_exp))
            } else {
                rt.inline_limit
            };
            let page = FilterPageRequest::new(rt.offset, limit, rt.sort_chain.primary())
                .with_sort_chain(rt.sort_chain)
                .with_histograms(FilterHistogramPolicy::SkipHistograms)
                .with_float_precision(rt.float_precision);
            let spec = MetadataFilterSpec::new(stmt.where_expr.clone()).with_page(page);
            let plan = build_p3d_chain_explain_plan(&p3d, &spec, Some(&raw_where));
            return Ok(json!({
                "kind": "explain",
                "target": "structures",
                "query": raw_stmt.trim(),
                "explain": true,
                "plan": compact_explain_plan_to_budget(&plan, 3_600),
            }));
        }

        let all_svcs = self.catalog.all_query_resolution_services();
        let svc_refs: Vec<&VaultService<S>> = all_svcs.iter().collect();
        let max_exp = u16::try_from(MAX_MCP_EXPORT_ROWS).unwrap_or(5_000);
        let mut eff_stmt = stmt.clone();
        eff_stmt.order_by = Some(rt.sort_chain);
        eff_stmt.offset = Some(rt.offset);
        let opts = if rt.export_spec.is_some() {
            eff_stmt.limit = Some(rt.explicit_limit.map_or(max_exp, |l| l.clamp(1, max_exp)));
            QueryStatementExecOptions {
                explain: false,
                default_limit: max_exp,
                max_limit: max_exp,
                histograms: FilterHistogramPolicy::SkipHistograms,
                float_precision: Some(rt.float_precision),
            }
        } else {
            eff_stmt.limit = Some(rt.inline_limit);
            QueryStatementExecOptions {
                explain: false,
                default_limit: 8,
                max_limit: 16,
                histograms: FilterHistogramPolicy::SkipHistograms,
                float_precision: Some(rt.float_precision),
            }
        };
        let outcome =
            execute_structures_query_statement(&p3d, &svc_refs, &eff_stmt, raw_stmt, opts)?;
        let QueryStatementOutcome::Structures(report) = outcome else {
            anyhow::bail!("Unexpected non-structure outcome for FROM structures");
        };
        if let Some(exp) = rt.export_spec {
            let payload_bytes = serialize_wide_structure_chains(&p3d, &report.chains, exp.format)?;
            let (out_path, download_url) =
                self.write_or_sink_artifact(Some(&exp.path), payload_bytes)?;
            return Ok(json!({
                "kind": "structures",
                "target": "structures",
                "query": raw_stmt.trim(),
                "handle_id": Value::Null,
                "matched_chain_count": report.matched_chain_count,
                "exported_rows": report.chains.len(),
                "format": exp.format.as_str(),
                "output_path": out_path,
                "download_url": download_url,
            }));
        }
        Ok(format_mcp_structures_inline_envelope(
            raw_stmt, &report, stmt, rt,
        ))
    }

    fn execute_mcp_vaults_statement(
        &mut self,
        raw_stmt: &str,
        vault_names: &[String],
        stmt: &QueryStatement,
        rt: McpQueryStmtRuntime<'_>,
    ) -> anyhow::Result<Value> {
        let group = self.catalog.resolve_query_vault_targets(vault_names)?;
        let raw_where = format_filter_expr(&stmt.where_expr);
        let histogram_policy = if rt.mask.has_histograms() && rt.export_spec.is_none() {
            FilterHistogramPolicy::IncludeHistograms
        } else {
            FilterHistogramPolicy::SkipHistograms
        };
        let projection = if matches!(stmt.select, QuerySelectSpec::Columns(_)) {
            stmt.projection
        } else {
            rt.mask
                .to_record_projection_chain(rt.sort_chain, rt.float_precision)
        };

        if group.targets.len() == 1 {
            let (concrete_vname, svc) = &group.targets[0];
            return self.execute_mcp_single_vault_statement(
                concrete_vname,
                svc,
                raw_stmt,
                &raw_where,
                stmt,
                McpVaultStmtExecArgs {
                    rt,
                    histogram_policy,
                    projection,
                },
            );
        }

        if rt.explain {
            let page = FilterPageRequest::new_interactive(rt.offset, Some(rt.inline_limit))
                .with_sort_chain(rt.sort_chain)
                .with_histograms(histogram_policy)
                .with_projection(projection)
                .with_float_precision(rt.float_precision);
            let spec = MetadataFilterSpec::new(stmt.where_expr.clone()).with_page(page);
            let plan = federated_explain_filter_metadata(
                &group.targets,
                Some(&group.target_label),
                &spec,
                Some(&raw_where),
            )?;
            return Ok(json!({
                "kind": "explain",
                "target": group.target_label,
                "query": raw_stmt.trim(),
                "explain": true,
                "plan": compact_explain_plan_to_budget(&plan, 3_600),
            }));
        }
        if let Some(exp) = rt.export_spec {
            let mut out = self.export_federated_filter_records(
                &group.target_label,
                &group.targets,
                stmt.where_expr.clone(),
                FederatedFilterExportOpts {
                    offset: rt.offset,
                    limit: rt.explicit_limit,
                    sort_chain: rt.sort_chain,
                    float_precision: rt.float_precision,
                    export_spec: exp,
                },
            )?;
            out["kind"] = json!("vaults");
            out["target"] = json!(group.target_label);
            out["query"] = json!(raw_stmt.trim());
            return Ok(out);
        }
        let select_cols = match &stmt.select {
            QuerySelectSpec::All => None,
            QuerySelectSpec::Columns(cols) => Some(cols.as_slice()),
        };
        let mut out = format_federated_filter_summary(
            &group.target_label,
            &group.targets,
            &stmt.where_expr,
            FederatedFilterPageOpts {
                offset: rt.offset,
                page_limit: rt.inline_limit,
                sort_chain: rt.sort_chain,
                mask: rt.mask,
                projection,
                float_precision: rt.float_precision,
                select_cols,
            },
        )?;
        out["kind"] = json!("vaults");
        out["target"] = json!(group.target_label);
        out["query"] = json!(raw_stmt.trim());
        stamp_scan_mode_and_precision(&mut out, rt.active_scan_mode, rt.float_precision);
        if let Some(cols) = rt.selected_columns {
            out["selected_columns"] = json!(cols);
        }
        Ok(out)
    }

    fn execute_mcp_single_vault_statement(
        &mut self,
        concrete_vname: &str,
        svc: &VaultService<S>,
        raw_stmt: &str,
        raw_where: &str,
        stmt: &QueryStatement,
        args: McpVaultStmtExecArgs<'_>,
    ) -> anyhow::Result<Value> {
        let rt = args.rt;
        let bare_handle_id = match &stmt.where_expr {
            FilterExpr::Handle(raw) => raw.parse::<crate::handle_store::ResultSetHandleId>().ok(),
            _ => None,
        };
        let resolved_expr = stmt.where_expr.resolve_handles(&mut |raw_handle| {
            let entry = self
                .handles
                .get_by_str_for_vault(raw_handle, svc.reader(), Some(concrete_vname))?
                .ok_or_else(|| anyhow::anyhow!("Unknown ResultSetHandleId: {raw_handle}"))?;
            Ok(entry.seq_bitmap.clone())
        })?;
        let page = FilterPageRequest::new_interactive(rt.offset, Some(rt.inline_limit))
            .with_sort_chain(rt.sort_chain)
            .with_histograms(args.histogram_policy)
            .with_projection(args.projection)
            .with_float_precision(rt.float_precision);
        let spec = MetadataFilterSpec::new(resolved_expr).with_page(page);
        if rt.explain {
            let plan = svc.explain_filter_metadata(&spec, Some(concrete_vname), Some(raw_where));
            return Ok(json!({
                "kind": "explain",
                "target": concrete_vname,
                "query": raw_stmt.trim(),
                "explain": true,
                "plan": compact_explain_plan_to_budget(&plan, 3_600),
            }));
        }
        let svc_owned = svc.clone();
        let entry = self.resolve_or_mint_bare_handle_entry(
            &svc_owned,
            concrete_vname,
            &spec,
            bare_handle_id,
        )?;
        if let Some(exp) = rt.export_spec {
            let mut out = self.export_filter_bitmap_records(
                &svc_owned,
                &entry,
                &entry.seq_bitmap,
                rt.sort_chain,
                rt.float_precision,
                exp,
            )?;
            out["kind"] = json!("vaults");
            out["target"] = json!(concrete_vname);
            out["query"] = json!(raw_stmt.trim());
            return Ok(out);
        }
        let report = svc_owned.build_filter_report_from_bitmap_with_cluster_count_and_expr(
            entry.seq_bitmap.clone(),
            ClusterCountSource::Precomputed(entry.cluster_bitmap.len()),
            page,
            Some(&spec.expr),
        )?;
        let mut out = match &stmt.select {
            QuerySelectSpec::All => format_filter_metadata_response(
                svc_owned.reader(),
                &entry,
                &report.summary,
                &spec.expr,
                rt.mask,
            ),
            QuerySelectSpec::Columns(cols) => format_projected_single_vault_statement_json(
                svc_owned.reader(),
                &entry,
                &report.summary,
                cols,
                stmt.select.needs_sequence(),
                &rt,
            ),
        };
        out["kind"] = json!("vaults");
        out["target"] = json!(concrete_vname);
        out["query"] = json!(raw_stmt.trim());
        stamp_scan_mode_and_precision(&mut out, rt.active_scan_mode, rt.float_precision);
        if let Some(cols) = rt.selected_columns {
            out["selected_columns"] = json!(cols);
        }
        Ok(out)
    }
}

struct McpVaultStmtExecArgs<'a> {
    rt: McpQueryStmtRuntime<'a>,
    histogram_policy: FilterHistogramPolicy,
    projection: FilterRecordProjection,
}

fn format_projected_single_vault_statement_json<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    entry: &crate::handle_store::ResultSetEntry,
    summary: &pvault_query::service::MetadataFilterSummaryDto,
    cols: &[SelectColumn],
    needs_sequence: bool,
    rt: &McpQueryStmtRuntime<'_>,
) -> Value {
    let seqs: Option<Vec<String>> = needs_sequence.then(|| {
        summary
            .records
            .iter()
            .map(|r| decode_seq_string(reader, r.seq_id))
            .collect()
    });
    let projected = project_vault_records(
        &summary.records,
        cols,
        seqs.as_deref(),
        Some(MCP_INLINE_SELECT_SEQ_MAX_CHARS),
    );
    let returned_count = projected.len();
    let has_more = summary.has_more && returned_count > 0;
    let mut val = json!({
        "handle_id": entry.handle_id,
        "vault": entry.vault_name,
        "matched_seq_count": entry.seq_bitmap.len(),
        "matched_cluster_count": entry.cluster_bitmap.len(),
        "offset": summary.offset,
        "limit": summary.limit,
        "returned_count": returned_count,
        "sort": rt.sort_chain.format_wire(),
        "has_more": has_more,
        "records": projected,
    });
    if rt.mask.has_histograms() {
        val["length_bucket_histogram"] = json!(summary.length_bucket_histogram);
        val["top_tax_ids"] = json!(summary.top_tax_ids);
        val["top_superkingdoms"] = json!(summary.top_superkingdoms);
    }
    if has_more {
        val["next_offset"] = json!(
            summary
                .offset
                .saturating_add(u64::try_from(returned_count).unwrap_or(0))
        );
    }
    val
}

#[derive(Copy, Clone)]
struct FederatedFilterExportOpts<'a> {
    offset: u64,
    limit: Option<u16>,
    sort_chain: FilterSortChain,
    float_precision: FilterFloatPrecision,
    export_spec: &'a McpExportSpec,
}

#[derive(Copy, Clone)]
struct FederatedFilterPageOpts<'a> {
    offset: u64,
    page_limit: u16,
    sort_chain: FilterSortChain,
    mask: FilterProjectionMask,
    projection: FilterRecordProjection,
    float_precision: FilterFloatPrecision,
    select_cols: Option<&'a [SelectColumn]>,
}

struct McpQueryStmtRuntime<'a> {
    offset: u64,
    inline_limit: u16,
    sort_chain: FilterSortChain,
    mask: FilterProjectionMask,
    explain: bool,
    float_precision: FilterFloatPrecision,
    active_scan_mode: Option<McpPrositeScanMode>,
    export_spec: Option<&'a McpExportSpec>,
    selected_columns: Option<Vec<String>>,
    explicit_limit: Option<u16>,
}

fn format_mcp_structures_inline_envelope(
    raw_stmt: &str,
    report: &pvault_query::service::QueryStructuresReportDto,
    stmt: &QueryStatement,
    rt: &McpQueryStmtRuntime<'_>,
) -> Value {
    let chains_val = match &stmt.select {
        QuerySelectSpec::All => {
            let chains: Vec<Value> = report
                .chains
                .iter()
                .map(|c| {
                    format_structure_chain_inline(c, rt.mask, &stmt.select, rt.sort_chain.primary())
                })
                .collect();
            json!(chains)
        }
        QuerySelectSpec::Columns(cols) => {
            let projected = project_structure_chains(
                &report.chains,
                cols,
                report.sequences.as_deref(),
                Some(MCP_INLINE_SELECT_SEQ_MAX_CHARS),
            );
            json!(projected)
        }
    };
    let returned_count = report.chains.len();
    let has_more = report.has_more && returned_count > 0;
    let mut out = json!({
        "kind": "structures",
        "target": "structures",
        "query": raw_stmt.trim(),
        "handle_id": Value::Null,
        "matched_chain_count": report.matched_chain_count,
        "offset": report.offset,
        "limit": report.limit,
        "returned_count": returned_count,
        "sort": report.sort,
        "float_precision": rt.float_precision.as_str(),
        "has_more": has_more,
        "chains": chains_val,
    });
    if let Some(ref cols) = rt.selected_columns {
        out["selected_columns"] = json!(cols);
    }
    if has_more {
        out["next_offset"] = json!(
            report
                .offset
                .saturating_add(u64::try_from(returned_count).unwrap_or(0))
        );
    }
    out
}

fn looks_like_query_statement(raw: &str) -> bool {
    let trimmed = raw.trim_start();
    let starts_kw = |kw: &str| {
        trimmed.len() > kw.len()
            && trimmed
                .as_bytes()
                .get(..kw.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(kw.as_bytes()))
            && trimmed
                .as_bytes()
                .get(kw.len())
                .is_some_and(u8::is_ascii_whitespace)
    };
    starts_kw("FROM") || starts_kw("SELECT")
}

fn extract_query_statement_input(params: &FilterMetadataParams) -> anyhow::Result<Option<&str>> {
    let q_opt = params
        .query
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let w_opt = params
        .where_clause
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let stmt_opt = match (q_opt, w_opt) {
        (Some(_), Some(_)) => {
            anyhow::bail!(
                "Cannot specify both 'query' and 'where' in pvault_filter_metadata; put your filter inside 'FROM ... WHERE ...' in 'query' or use 'where' alone"
            );
        }
        (Some(q), None) => Some(q),
        (None, Some(w)) if looks_like_query_statement(w) => Some(w),
        _ => None,
    };
    if stmt_opt.is_some() && !VaultTargetQuery::parse(params.vault.as_deref()).is_default() {
        anyhow::bail!(
            "Cannot specify both 'vault' and a 'FROM ...' query statement; omit 'vault' and specify the target in 'FROM <vault>'"
        );
    }
    Ok(stmt_opt)
}

fn expr_contains_session_handle(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Handle(_) => true,
        FilterExpr::ClustersOf(inner)
        | FilterExpr::Chain(inner)
        | FilterExpr::Protein(inner)
        | FilterExpr::Not(inner) => expr_contains_session_handle(inner),
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            children.iter().any(expr_contains_session_handle)
        }
        FilterExpr::All | FilterExpr::Empty | FilterExpr::Pred(_) | FilterExpr::Bitmap(_) => false,
    }
}

fn format_federated_filter_summary<S: VaultStorage>(
    target_label: &str,
    targets: &[(String, VaultService<S>)],
    expr: &FilterExpr,
    opts: FederatedFilterPageOpts<'_>,
) -> anyhow::Result<Value> {
    let sort_order = opts.sort_chain.primary();
    let histogram_policy = if opts.mask.has_histograms() {
        FilterHistogramPolicy::IncludeHistograms
    } else {
        FilterHistogramPolicy::SkipHistograms
    };
    let page = FilterPageRequest::new_interactive(opts.offset, Some(opts.page_limit))
        .with_sort_chain(opts.sort_chain)
        .with_histograms(histogram_policy)
        .with_projection(opts.projection)
        .with_float_precision(opts.float_precision);
    let spec = MetadataFilterSpec::new(expr.clone()).with_page(page);
    let summary = federated_filter_metadata_with_summary(targets, &spec)?;

    let (records_val, returned_count) = if let Some(cols) = opts.select_cols {
        let needs_seq = cols.contains(&SelectColumn::Sequence);
        let seqs: Option<Vec<String>> = needs_seq.then(|| {
            summary
                .records
                .iter()
                .map(|rec| {
                    targets
                        .iter()
                        .find(|(n, _)| rec.vault.as_deref() == Some(n.as_str()))
                        .or_else(|| targets.first())
                        .map_or_else(String::new, |(_, svc)| {
                            decode_seq_string(svc.reader(), rec.seq_id)
                        })
                })
                .collect()
        });
        let projected = project_vault_records(
            &summary.records,
            cols,
            seqs.as_deref(),
            Some(MCP_INLINE_SELECT_SEQ_MAX_CHARS),
        );
        let cnt = projected.len();
        (json!(projected), cnt)
    } else {
        let mut motif_patterns = Vec::new();
        extract_positive_prosite_patterns(expr, &mut motif_patterns);
        let mut combined_records = Vec::with_capacity(summary.records.len());
        for rec in &summary.records {
            let Some((_, svc)) = targets
                .iter()
                .find(|(n, _)| rec.vault.as_deref() == Some(n.as_str()))
                .or_else(|| targets.first())
            else {
                continue;
            };
            let mut formatted = format_filter_record_inline(
                svc.reader(),
                rec,
                opts.mask,
                sort_order,
                &motif_patterns,
            );
            if let (Some(obj), Some(v_name)) = (formatted.as_object_mut(), rec.vault.as_deref()) {
                obj.insert("vault".to_owned(), json!(v_name));
            }
            combined_records.push(formatted);
        }
        let cnt = combined_records.len();
        (json!(combined_records), cnt)
    };
    let has_more = summary.has_more && returned_count > 0;
    let mut out = json!({
        "handle_id": Value::Null,
        "vault": target_label,
        "matched_seq_count": summary.matched_seq_count,
        "matched_cluster_count": summary.matched_cluster_count,
        "offset": summary.offset,
        "limit": summary.limit,
        "returned_count": returned_count,
        "sort": opts.sort_chain.format_wire(),
        "has_more": has_more,
        "records": records_val,
    });
    if opts.mask.has_histograms() {
        out["length_bucket_histogram"] = json!(summary.length_bucket_histogram);
        out["top_tax_ids"] = json!(summary.top_tax_ids);
        out["top_superkingdoms"] = json!(summary.top_superkingdoms);
    }
    if has_more {
        out["next_offset"] = json!(
            summary
                .offset
                .saturating_add(u64::try_from(returned_count).unwrap_or(0))
        );
    }
    Ok(out)
}

fn compact_explain_plan_to_budget(plan: &QueryExplainPlanDto, max_bytes: usize) -> Value {
    let mut compacted = plan.clone();
    if let Ok(val) = serde_json::to_value(&compacted)
        && serde_json::to_vec(&val).is_ok_and(|v| v.len() <= max_bytes)
    {
        return val;
    }

    compacted.truncated = true;
    if !compacted.or_branches.is_empty() {
        compacted.total_or_branches = Some(compacted.or_branches.len());
        compacted.or_branches.truncate(4);
    }
    if !compacted.federated_vaults.is_empty() {
        compacted.total_federated_vaults = Some(compacted.federated_vaults.len());
        compacted.federated_vaults.truncate(2);
    }
    truncate_utf8_preview(&mut compacted.raw_where, 256);
    truncate_utf8_preview(&mut compacted.optimized_where, 256);

    if let Ok(val) = serde_json::to_value(&compacted)
        && serde_json::to_vec(&val).is_ok_and(|v| v.len() <= max_bytes)
    {
        return val;
    }

    if let Some(ref mut fused) = compacted.fused_and {
        compact_fused_passes(&mut fused.passes);
    }
    for sub in &mut compacted.federated_vaults {
        truncate_utf8_preview(&mut sub.raw_where, 128);
        truncate_utf8_preview(&mut sub.optimized_where, 128);
        if let Some(ref mut fused) = sub.fused_and {
            compact_fused_passes(&mut fused.passes);
        }
        sub.or_branches.truncate(2);
    }
    for branch in &mut compacted.or_branches {
        truncate_utf8_preview(&mut branch.expr, 80);
    }

    if let Ok(val) = serde_json::to_value(&compacted)
        && serde_json::to_vec(&val).is_ok_and(|v| v.len() <= max_bytes)
    {
        return val;
    }

    compacted.or_branches.clear();
    compacted.federated_vaults.clear();
    if let Some(ref mut fused) = compacted.fused_and {
        fused.passes = ExplainPassesDto::default();
    }
    truncate_utf8_preview(&mut compacted.raw_where, 96);
    truncate_utf8_preview(&mut compacted.optimized_where, 96);

    serde_json::to_value(&compacted).unwrap_or_else(|_| {
        json!({
            "top_level_strategy": format!("{:?}", plan.top_level_strategy),
            "short_circuited_empty": plan.short_circuited_empty,
            "truncated": true
        })
    })
}

fn compact_fused_passes(passes: &mut ExplainPassesDto) {
    truncate_string_list(&mut passes.pass1_cluster, 4);
    truncate_string_list(&mut passes.pass2_seq_dir, 4);
    truncate_string_list(&mut passes.pass3a_motifs_and_terminal, 4);
    truncate_string_list(&mut passes.pass3b_p3d, 4);
    truncate_string_list(&mut passes.deferred_post_1d, 4);
    truncate_string_list(&mut passes.deferred_cold_desc, 4);
    passes.pass0_tier0.truncate(4);
    passes.pass2_3a_biophys_1d.truncate(4);
    for item in &mut passes.pass0_tier0 {
        truncate_utf8_preview(&mut item.expr, 80);
    }
}

fn truncate_utf8_preview(s: &mut String, max_len: usize) {
    if s.len() <= max_len {
        return;
    }
    let mut end = max_len.saturating_sub(3);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s.truncate(end);
    s.push_str("...");
}

fn truncate_string_list(list: &mut Vec<String>, cap: usize) {
    if list.len() > cap {
        let rem = list.len() - cap;
        list.truncate(cap);
        list.push(format!("... (+{rem} more)"));
    }
    for s in list.iter_mut() {
        truncate_utf8_preview(s, 80);
    }
}
