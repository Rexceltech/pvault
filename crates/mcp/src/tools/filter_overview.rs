//! Vault Overview and Declarative Query MCP Tool Handlers (`pvault_vault_overview`, `pvault_query`).

use super::decode_seq_string;
use super::export_formats::{
    serialize_wide_cluster_records, serialize_wide_federated_filtered_records,
    serialize_wide_filtered_records, serialize_wide_structure_chains,
};
use super::formatting::{
    compact_vault_overview_for_mcp, extract_positive_prosite_patterns,
    format_cluster_record_inline, format_filter_metadata_response, format_filter_record_inline,
    format_structure_chain_inline,
};
use crate::McpServer;
use crate::handle_store::HandleUniverseScope;
use crate::protocol::{MAX_MCP_EXPORT_ROWS, McpExportSpec, QueryParams, VaultOverviewParams};
use pvault_query::dsl::{
    ClusterCountSource, ExplainExecutionMode, ExplainPassesDto, FilterBiophysicsMode,
    FilterClusterSortOrder, FilterDescriptionPolicy, FilterExpr, FilterFloatPrecision,
    FilterHistogramPolicy, FilterPageRequest, FilterRecordProjection, FilterSortChain,
    QueryExplainPlanDto, QueryExplainTargetMode, QueryFromTarget, QuerySelectSpec, QueryStatement,
    SelectColumn, build_p3d_chain_explain_plan, format_filter_expr,
};
use pvault_query::service::{
    ClusterPageMaterializeOpts, FederatedClusterFilterPageRequest, MetadataFilterSpec,
    QueryStatementExecOptions, QueryStatementOutcome, ResolvedVaultTargets, VaultService,
    VaultTargetQuery, execute_structures_query_statement,
    federated_explain_filter_metadata_with_mode, federated_filter_clusters_with_summary,
    federated_filter_metadata_with_summary, federated_materialize_filtered_cluster_page,
    federated_materialize_filtered_seq_page, project_cluster_records, project_structure_chains,
    project_vault_records, validate_cluster_sort_window,
};
use pvault_storage::backend::VaultStorage;
use serde_json::{Value, json};

const MCP_INLINE_SELECT_SEQ_MAX_CHARS: usize = 256;
const MCP_INLINE_DEFAULT_LIMIT: u16 = 8;
const MCP_INLINE_MAX_LIMIT: u16 = 16;

#[inline]
const fn max_mcp_export_u16() -> u16 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "MAX_MCP_EXPORT_ROWS (5_000) fits in u16"
    )]
    {
        MAX_MCP_EXPORT_ROWS as u16
    }
}

#[inline]
fn inline_description_policy(select: &QuerySelectSpec) -> FilterDescriptionPolicy {
    match select {
        QuerySelectSpec::All => FilterDescriptionPolicy::SkipDescription,
        QuerySelectSpec::Columns(_) => {
            if select.needs_description() {
                FilterDescriptionPolicy::IncludeDescription
            } else {
                FilterDescriptionPolicy::SkipDescription
            }
        }
    }
}

#[inline]
fn export_description_policy(select: &QuerySelectSpec) -> FilterDescriptionPolicy {
    match select {
        QuerySelectSpec::All => FilterDescriptionPolicy::IncludeDescription,
        QuerySelectSpec::Columns(_) => {
            if select.needs_description() {
                FilterDescriptionPolicy::IncludeDescription
            } else {
                FilterDescriptionPolicy::SkipDescription
            }
        }
    }
}

#[inline]
fn record_projection_for_policy(
    description: FilterDescriptionPolicy,
    float_precision: FilterFloatPrecision,
) -> FilterRecordProjection {
    let biophysics = if float_precision.is_exact() {
        FilterBiophysicsMode::ExactResidueDecode
    } else {
        FilterBiophysicsMode::SoaQuantizedFast
    };
    FilterRecordProjection::new(description, biophysics)
}

#[inline]
fn select_cols_slice(select: &QuerySelectSpec) -> Option<&[SelectColumn]> {
    match select {
        QuerySelectSpec::All => None,
        QuerySelectSpec::Columns(cols) => Some(cols.as_slice()),
    }
}

struct McpQueryCtx<'a> {
    raw_stmt: &'a str,
    stmt: &'a QueryStatement,
    offset: u64,
    inline_limit: u16,
    export_limit: u16,
    float_precision: FilterFloatPrecision,
    explain: bool,
    histograms: bool,
    export_spec: Option<&'a McpExportSpec>,
}

impl<'a> McpQueryCtx<'a> {
    fn from_parts(
        raw_stmt: &'a str,
        stmt: &'a QueryStatement,
        params: &QueryParams,
        export_spec: Option<&'a McpExportSpec>,
    ) -> Self {
        let max_exp = max_mcp_export_u16();
        let inline_limit = stmt
            .limit
            .map_or(MCP_INLINE_DEFAULT_LIMIT, |l| l.min(MCP_INLINE_MAX_LIMIT));
        let export_limit = stmt.limit.map_or(max_exp, |l| l.min(max_exp));
        Self {
            raw_stmt: raw_stmt.trim(),
            stmt,
            offset: stmt.offset.unwrap_or(0),
            inline_limit,
            export_limit,
            float_precision: stmt
                .float_precision
                .unwrap_or(FilterFloatPrecision::Quantized),
            explain: params.explain,
            histograms: params.histograms,
            export_spec,
        }
    }

    #[inline]
    fn histogram_policy(&self) -> FilterHistogramPolicy {
        if self.histograms && self.export_spec.is_none() {
            FilterHistogramPolicy::IncludeHistograms
        } else {
            FilterHistogramPolicy::SkipHistograms
        }
    }

    #[inline]
    fn explain_target_mode(&self) -> QueryExplainTargetMode {
        if self.stmt.is_grouped_by_cluster() {
            QueryExplainTargetMode::ClustersGrouped(self.stmt.cluster_sort_order())
        } else if self.export_spec.is_some() {
            QueryExplainTargetMode::SequencesSummaryFreeExport
        } else {
            QueryExplainTargetMode::SequencesSummaryWithCounts
        }
    }

    #[inline]
    fn explain_page(&self) -> FilterPageRequest {
        let sort_chain = self.stmt.sequence_sort_chain();
        let limit = if self.export_spec.is_some() {
            self.export_limit
        } else {
            self.inline_limit
        };
        let explain_mode = if self.export_spec.is_some() {
            ExplainExecutionMode::SummaryFreeExport
        } else {
            ExplainExecutionMode::SummaryWithCounts
        };
        FilterPageRequest::new(self.offset, limit, sort_chain.primary())
            .with_sort_chain(sort_chain)
            .with_histograms(self.histogram_policy())
            .with_float_precision(self.float_precision)
            .with_explain_mode(explain_mode)
    }

    #[inline]
    fn export_seq_page(&self) -> FilterPageRequest {
        let sort_chain = self.stmt.sequence_sort_chain();
        let desc = export_description_policy(&self.stmt.select);
        FilterPageRequest::new(self.offset, self.export_limit, sort_chain.primary())
            .with_sort_chain(sort_chain)
            .with_histograms(FilterHistogramPolicy::SkipHistograms)
            .with_projection(record_projection_for_policy(desc, self.float_precision))
            .with_float_precision(self.float_precision)
            .with_explain_mode(ExplainExecutionMode::SummaryFreeExport)
    }

    #[inline]
    fn inline_seq_page(&self) -> FilterPageRequest {
        let sort_chain = self.stmt.sequence_sort_chain();
        let desc = inline_description_policy(&self.stmt.select);
        FilterPageRequest::new_interactive(self.offset, Some(self.inline_limit))
            .with_sort_chain(sort_chain)
            .with_histograms(self.histogram_policy())
            .with_projection(record_projection_for_policy(desc, self.float_precision))
            .with_float_precision(self.float_precision)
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

    /// Tool 1: `pvault_query`
    pub(crate) fn tool_query(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: QueryParams = serde_json::from_value(args.clone())?;
        let stmt = QueryStatement::parse(&params.query)?;
        let export_spec = params.export_spec()?;
        let ctx = McpQueryCtx::from_parts(&params.query, &stmt, &params, export_spec.as_ref());

        match &stmt.from {
            QueryFromTarget::Structures => self.execute_mcp_structures_query(&ctx),
            QueryFromTarget::Vaults(names) => self.execute_mcp_vaults_query(names, &ctx),
        }
    }

    fn resolve_mcp_query_vault_group(
        &self,
        vault_names: &[String],
        where_expr: &FilterExpr,
    ) -> anyhow::Result<ResolvedVaultTargets<S>> {
        if vault_names.len() == 1 && VaultTargetQuery::parse(Some(&vault_names[0])).is_default() {
            if let Some(handle_vault) = self.find_handle_vault_in_expr(where_expr)
                && let Some((canonical, svc)) =
                    self.catalog.resolve_single_named_vault(&handle_vault)
            {
                return Ok(ResolvedVaultTargets::single(canonical, svc));
            }
            let default_group = self.catalog.resolve_query_vault_targets(vault_names)?;
            if default_group.targets.len() == 1 {
                let raw_where = format_filter_expr(where_expr);
                let (vname, svc) =
                    self.resolve_smart_primary_vault(None, None, Some(raw_where.as_str()))?;
                return Ok(ResolvedVaultTargets::single(vname, svc));
            }
            return Ok(default_group);
        }
        self.catalog.resolve_query_vault_targets(vault_names)
    }

    fn execute_mcp_structures_query(&self, ctx: &McpQueryCtx<'_>) -> anyhow::Result<Value> {
        if expr_contains_session_handle(&ctx.stmt.where_expr) {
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
        let raw_where = format_filter_expr(&ctx.stmt.where_expr);
        if ctx.explain {
            let spec =
                MetadataFilterSpec::new(ctx.stmt.where_expr.clone()).with_page(ctx.explain_page());
            let plan = build_p3d_chain_explain_plan(&p3d, &spec, Some(&raw_where));
            return Ok(format_explain_envelope("structures", ctx.raw_stmt, &plan));
        }

        let all_svcs = self.catalog.all_query_resolution_services();
        let svc_refs: Vec<&VaultService<S>> = all_svcs.iter().collect();
        let max_exp = max_mcp_export_u16();
        let opts = if ctx.export_spec.is_some() {
            QueryStatementExecOptions {
                explain: false,
                default_limit: max_exp,
                max_limit: max_exp,
                histograms: FilterHistogramPolicy::SkipHistograms,
                explain_mode: ExplainExecutionMode::SummaryFreeExport,
                default_description_policy: FilterDescriptionPolicy::IncludeDescription,
            }
        } else {
            QueryStatementExecOptions {
                explain: false,
                default_limit: MCP_INLINE_DEFAULT_LIMIT,
                max_limit: MCP_INLINE_MAX_LIMIT,
                histograms: FilterHistogramPolicy::SkipHistograms,
                explain_mode: ExplainExecutionMode::SummaryWithCounts,
                default_description_policy: FilterDescriptionPolicy::SkipDescription,
            }
        };
        let outcome =
            execute_structures_query_statement(&p3d, &svc_refs, ctx.stmt, ctx.raw_stmt, opts)?;
        let QueryStatementOutcome::Structures(report) = outcome else {
            anyhow::bail!("Unexpected non-structure outcome for FROM structures");
        };
        if let Some(exp) = ctx.export_spec {
            let payload_bytes = serialize_wide_structure_chains(
                &p3d,
                &report.chains,
                exp.format,
                select_cols_slice(&ctx.stmt.select),
            )?;
            let (out_path, download_url) =
                self.write_or_sink_artifact(Some(&exp.path), payload_bytes)?;
            return Ok(json!({
                "kind": "structures",
                "target": "structures",
                "query": ctx.raw_stmt,
                "handle_id": Value::Null,
                "matched_chain_count": report.matched_chain_count,
                "exported_rows": report.chains.len(),
                "format": exp.format.as_str(),
                "output_path": out_path,
                "download_url": download_url,
            }));
        }
        Ok(format_mcp_structures_inline_envelope(&report, ctx))
    }

    fn execute_mcp_vaults_query(
        &mut self,
        vault_names: &[String],
        ctx: &McpQueryCtx<'_>,
    ) -> anyhow::Result<Value> {
        let group = self.resolve_mcp_query_vault_group(vault_names, &ctx.stmt.where_expr)?;
        let raw_where = format_filter_expr(&ctx.stmt.where_expr);

        if group.targets.len() == 1 {
            let (concrete_vname, svc) = &group.targets[0];
            return self.execute_mcp_single_vault_query(concrete_vname, svc, &raw_where, ctx);
        }
        self.execute_mcp_federated_query(&group, &raw_where, ctx)
    }

    fn execute_mcp_single_vault_query(
        &mut self,
        concrete_vname: &str,
        svc: &VaultService<S>,
        raw_where: &str,
        ctx: &McpQueryCtx<'_>,
    ) -> anyhow::Result<Value> {
        let bare_handle_id = match &ctx.stmt.where_expr {
            FilterExpr::Handle(raw) => raw.parse::<crate::handle_store::ResultSetHandleId>().ok(),
            _ => None,
        };
        let resolved_expr = ctx.stmt.where_expr.resolve_handles(&mut |raw_handle| {
            let entry = self
                .handles
                .get_by_str_for_vault(raw_handle, svc.reader(), Some(concrete_vname))?
                .ok_or_else(|| anyhow::anyhow!("Unknown ResultSetHandleId: {raw_handle}"))?;
            Ok(pvault_query::dsl::ScopedBitmap::vault_seqs(
                Some(std::sync::Arc::from(concrete_vname)),
                entry.seq_bitmap.clone(),
            ))
        })?;

        if ctx.explain {
            let spec = MetadataFilterSpec::new(resolved_expr).with_page(ctx.explain_page());
            let plan = svc.explain_filter_metadata_with_mode(
                &spec,
                Some(concrete_vname),
                Some(raw_where),
                ctx.explain_target_mode(),
            );
            return Ok(format_explain_envelope(concrete_vname, ctx.raw_stmt, &plan));
        }

        if let Some(exp) = ctx.export_spec {
            return self.export_single_vault_query(concrete_vname, svc, &resolved_expr, ctx, exp);
        }

        if ctx.stmt.is_grouped_by_cluster() {
            validate_cluster_sort_window(
                ctx.offset,
                ctx.inline_limit,
                ctx.stmt.cluster_sort_order(),
            )?;
        }

        let svc_owned = svc.clone();
        let page = ctx.inline_seq_page();
        let spec = MetadataFilterSpec::new(resolved_expr).with_page(page);
        let entry = self.resolve_or_mint_bare_handle_entry(
            &svc_owned,
            concrete_vname,
            &spec,
            bare_handle_id,
        )?;

        if ctx.stmt.is_grouped_by_cluster() {
            return Self::format_single_vault_inline_clusters(&svc_owned, &entry, ctx);
        }
        let mut report = svc_owned.build_filter_report_from_bitmap_with_cluster_count_and_expr(
            entry.seq_bitmap.clone(),
            ClusterCountSource::Precomputed(entry.cluster_bitmap.len()),
            page,
            Some(&spec.expr),
        )?;
        for rec in &mut report.summary.records {
            if rec.vault.is_none() {
                rec.vault = Some(concrete_vname.to_owned());
            }
        }
        let sort_wire = ctx.stmt.sequence_sort_chain().format_wire();
        let mut out = match &ctx.stmt.select {
            QuerySelectSpec::All => format_filter_metadata_response(
                svc_owned.reader(),
                &entry,
                &report.summary,
                &spec.expr,
                &sort_wire,
                ctx.histograms,
            ),
            QuerySelectSpec::Columns(cols) => format_projected_single_vault_records(
                svc_owned.reader(),
                &entry,
                &report.summary,
                cols,
                &sort_wire,
                ctx,
            ),
        };
        stamp_query_envelope_meta(&mut out, "vaults", concrete_vname, ctx);
        Ok(out)
    }

    fn export_single_vault_query(
        &self,
        concrete_vname: &str,
        svc: &VaultService<S>,
        resolved_expr: &FilterExpr,
        ctx: &McpQueryCtx<'_>,
        exp: &McpExportSpec,
    ) -> anyhow::Result<Value> {
        let select_cols = select_cols_slice(&ctx.stmt.select);
        if ctx.stmt.is_grouped_by_cluster() {
            let cluster_sort = ctx.stmt.cluster_sort_order();
            let max_exp = max_mcp_export_u16();
            let cluster_page = FederatedClusterFilterPageRequest::new_bounded_export(
                ctx.offset,
                ctx.export_limit,
                max_exp,
                cluster_sort,
                export_description_policy(&ctx.stmt.select),
            );
            let single_target = [(concrete_vname.to_owned(), svc.clone())];
            let spec = MetadataFilterSpec::new(resolved_expr.clone())
                .with_float_precision(ctx.float_precision);
            let clusters =
                federated_materialize_filtered_cluster_page(&single_target, &spec, cluster_page)?;
            let exported_rows = clusters.len();
            let payload_bytes =
                serialize_wide_cluster_records(&single_target, &clusters, exp.format, select_cols)?;
            let (out_path, download_url) =
                self.write_or_sink_artifact(Some(&exp.path), payload_bytes)?;
            return Ok(format_export_envelope(
                "clusters",
                concrete_vname,
                ctx.raw_stmt,
                exported_rows,
                exp,
                out_path.as_deref(),
                download_url.as_deref(),
            ));
        }

        let export_page = ctx.export_seq_page();
        let mut exported_records =
            svc.materialize_filtered_seq_page_for_expr(resolved_expr, export_page)?;
        for rec in &mut exported_records {
            if rec.vault.is_none() {
                rec.vault = Some(concrete_vname.to_owned());
            }
        }
        let exported_rows = exported_records.len();
        let payload_bytes = serialize_wide_filtered_records(
            svc.reader(),
            &exported_records,
            exp.format,
            select_cols,
        )?;
        let (out_path, download_url) =
            self.write_or_sink_artifact(Some(&exp.path), payload_bytes)?;
        Ok(format_export_envelope(
            "vaults",
            concrete_vname,
            ctx.raw_stmt,
            exported_rows,
            exp,
            out_path.as_deref(),
            download_url.as_deref(),
        ))
    }

    fn format_single_vault_inline_clusters(
        svc: &VaultService<S>,
        entry: &crate::handle_store::ResultSetEntry,
        ctx: &McpQueryCtx<'_>,
    ) -> anyhow::Result<Value> {
        let cluster_sort = ctx.stmt.cluster_sort_order();
        let desc_policy = inline_description_policy(&ctx.stmt.select);
        let (mut clusters, exact_cnt_opt) = svc.materialize_filtered_cluster_page_with_opts(
            &entry.seq_bitmap,
            ClusterPageMaterializeOpts::bounded_export(
                ctx.offset,
                ctx.inline_limit,
                MCP_INLINE_MAX_LIMIT,
                cluster_sort,
                desc_policy,
            ),
        );
        for c in &mut clusters {
            if c.vault.is_none() {
                c.vault = Some(entry.vault_name.clone());
            }
        }
        let effective_source = exact_cnt_opt.map_or(
            ClusterCountSource::Precomputed(entry.cluster_bitmap.len()),
            ClusterCountSource::Precomputed,
        );
        let report = svc.build_filter_report_from_bitmap_with_cluster_count(
            entry.seq_bitmap.clone(),
            effective_source,
            FilterPageRequest::summary_only().with_histograms(ctx.histogram_policy()),
        )?;
        let mut out = format_clusters_inline_envelope(
            Some(entry.handle_id),
            &entry.vault_name,
            &report.summary,
            &clusters,
            cluster_sort,
            ctx,
        );
        stamp_query_envelope_meta(&mut out, "clusters", &entry.vault_name, ctx);
        Ok(out)
    }

    fn execute_mcp_federated_query(
        &self,
        group: &ResolvedVaultTargets<S>,
        raw_where: &str,
        ctx: &McpQueryCtx<'_>,
    ) -> anyhow::Result<Value> {
        if ctx.explain {
            let spec =
                MetadataFilterSpec::new(ctx.stmt.where_expr.clone()).with_page(ctx.explain_page());
            let plan = federated_explain_filter_metadata_with_mode(
                &group.targets,
                Some(&group.target_label),
                &spec,
                Some(raw_where),
                ctx.explain_target_mode(),
            )?;
            return Ok(format_explain_envelope(
                &group.target_label,
                ctx.raw_stmt,
                &plan,
            ));
        }

        if let Some(exp) = ctx.export_spec {
            return self.export_federated_query(group, ctx, exp);
        }

        if ctx.stmt.is_grouped_by_cluster() {
            let cluster_sort = ctx.stmt.cluster_sort_order();
            let spec = MetadataFilterSpec::new(ctx.stmt.where_expr.clone()).with_page(
                FilterPageRequest::summary_only()
                    .with_histograms(ctx.histogram_policy())
                    .with_float_precision(ctx.float_precision),
            );
            let cluster_page = FederatedClusterFilterPageRequest::new_bounded_export(
                ctx.offset,
                ctx.inline_limit,
                MCP_INLINE_MAX_LIMIT,
                cluster_sort,
                inline_description_policy(&ctx.stmt.select),
            );
            let (summary, clusters) =
                federated_filter_clusters_with_summary(&group.targets, &spec, cluster_page)?;
            let mut out = format_clusters_inline_envelope(
                None,
                &group.target_label,
                &summary,
                &clusters,
                cluster_sort,
                ctx,
            );
            stamp_query_envelope_meta(&mut out, "clusters", &group.target_label, ctx);
            return Ok(out);
        }

        let mut out =
            format_federated_inline_vault_records(&group.target_label, &group.targets, ctx)?;
        stamp_query_envelope_meta(&mut out, "vaults", &group.target_label, ctx);
        Ok(out)
    }

    fn export_federated_query(
        &self,
        group: &ResolvedVaultTargets<S>,
        ctx: &McpQueryCtx<'_>,
        exp: &McpExportSpec,
    ) -> anyhow::Result<Value> {
        let select_cols = select_cols_slice(&ctx.stmt.select);
        if ctx.stmt.is_grouped_by_cluster() {
            let cluster_sort = ctx.stmt.cluster_sort_order();
            let max_exp = max_mcp_export_u16();
            let cluster_page = FederatedClusterFilterPageRequest::new_bounded_export(
                ctx.offset,
                ctx.export_limit,
                max_exp,
                cluster_sort,
                export_description_policy(&ctx.stmt.select),
            );
            let spec = MetadataFilterSpec::new(ctx.stmt.where_expr.clone())
                .with_float_precision(ctx.float_precision);
            let clusters =
                federated_materialize_filtered_cluster_page(&group.targets, &spec, cluster_page)?;
            let exported_rows = clusters.len();
            let payload_bytes =
                serialize_wide_cluster_records(&group.targets, &clusters, exp.format, select_cols)?;
            let (out_path, download_url) =
                self.write_or_sink_artifact(Some(&exp.path), payload_bytes)?;
            return Ok(format_export_envelope(
                "clusters",
                &group.target_label,
                ctx.raw_stmt,
                exported_rows,
                exp,
                out_path.as_deref(),
                download_url.as_deref(),
            ));
        }

        let export_page = ctx.export_seq_page();
        let spec = MetadataFilterSpec::new(ctx.stmt.where_expr.clone()).with_page(export_page);
        let exported_records =
            federated_materialize_filtered_seq_page(&group.targets, &spec, export_page)?;
        let exported_rows = exported_records.len();
        let payload_bytes = serialize_wide_federated_filtered_records(
            &group.targets,
            &exported_records,
            exp.format,
            select_cols,
        )?;
        let (out_path, download_url) =
            self.write_or_sink_artifact(Some(&exp.path), payload_bytes)?;
        Ok(format_export_envelope(
            "vaults",
            &group.target_label,
            ctx.raw_stmt,
            exported_rows,
            exp,
            out_path.as_deref(),
            download_url.as_deref(),
        ))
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
}

fn format_explain_envelope(target: &str, raw_stmt: &str, plan: &QueryExplainPlanDto) -> Value {
    json!({
        "kind": "explain",
        "target": target,
        "query": raw_stmt,
        "explain": true,
        "plan": compact_explain_plan_to_budget(plan, 3_600),
    })
}

fn format_export_envelope(
    kind: &str,
    target: &str,
    raw_stmt: &str,
    exported_rows: usize,
    exp: &McpExportSpec,
    out_path: Option<&str>,
    download_url: Option<&str>,
) -> Value {
    json!({
        "kind": kind,
        "target": target,
        "vault": target,
        "query": raw_stmt,
        "handle_id": Value::Null,
        "exported_rows": exported_rows,
        "format": exp.format.as_str(),
        "output_path": out_path,
        "download_url": download_url,
    })
}

fn stamp_query_envelope_meta(out: &mut Value, kind: &str, target: &str, ctx: &McpQueryCtx<'_>) {
    out["kind"] = json!(kind);
    out["target"] = json!(target);
    out["query"] = json!(ctx.raw_stmt);
    out["float_precision"] = json!(ctx.float_precision.as_str());
    if let Some(cols) = ctx.stmt.select.column_names() {
        out["selected_columns"] = json!(cols);
    }
}

fn format_projected_single_vault_records<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    entry: &crate::handle_store::ResultSetEntry,
    summary: &pvault_query::service::MetadataFilterSummaryDto,
    cols: &[SelectColumn],
    sort_wire: &str,
    ctx: &McpQueryCtx<'_>,
) -> Value {
    let seqs: Option<Vec<String>> = ctx.stmt.select.needs_sequence().then(|| {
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
    let next_end = summary
        .offset
        .saturating_add(u64::try_from(returned_count).unwrap_or(0));
    let has_more = summary.limit > 0 && next_end < entry.seq_bitmap.len();
    let mut val = json!({
        "handle_id": entry.handle_id,
        "vault": entry.vault_name,
        "matched_seq_count": entry.seq_bitmap.len(),
        "matched_cluster_count": entry.cluster_bitmap.len(),
        "offset": summary.offset,
        "limit": summary.limit,
        "returned_count": returned_count,
        "sort": sort_wire,
        "has_more": has_more,
        "records": projected,
    });
    if ctx.histograms {
        val["length_bucket_histogram"] = json!(summary.length_bucket_histogram);
        val["top_tax_ids"] = json!(summary.top_tax_ids);
        val["top_superkingdoms"] = json!(summary.top_superkingdoms);
    }
    if has_more {
        val["next_offset"] = json!(next_end);
    }
    val
}

fn format_clusters_inline_envelope(
    handle_id: Option<crate::handle_store::ResultSetHandleId>,
    vault_label: &str,
    summary: &pvault_query::service::MetadataFilterSummaryDto,
    clusters: &[pvault_query::dsl::FilteredClusterRecordDto],
    cluster_sort: FilterClusterSortOrder,
    ctx: &McpQueryCtx<'_>,
) -> Value {
    let clusters_val = match &ctx.stmt.select {
        QuerySelectSpec::All => {
            let rows: Vec<Value> = clusters.iter().map(format_cluster_record_inline).collect();
            json!(rows)
        }
        QuerySelectSpec::Columns(cols) => json!(project_cluster_records(clusters, cols)),
    };
    let returned_count = clusters.len();
    let next_end = ctx
        .offset
        .saturating_add(u64::try_from(returned_count).unwrap_or(0));
    let has_more = ctx.inline_limit > 0 && next_end < summary.matched_cluster_count;
    let mut out = json!({
        "handle_id": handle_id,
        "vault": vault_label,
        "matched_seq_count": summary.matched_seq_count,
        "matched_cluster_count": summary.matched_cluster_count,
        "offset": ctx.offset,
        "limit": ctx.inline_limit,
        "returned_count": returned_count,
        "sort": cluster_sort.as_str(),
        "has_more": has_more,
        "clusters": clusters_val,
    });
    if ctx.histograms {
        out["length_bucket_histogram"] = json!(summary.length_bucket_histogram);
        out["top_tax_ids"] = json!(summary.top_tax_ids);
        out["top_superkingdoms"] = json!(summary.top_superkingdoms);
    }
    if has_more {
        out["next_offset"] = json!(next_end);
    }
    out
}

fn format_mcp_structures_inline_envelope(
    report: &pvault_query::service::QueryStructuresReportDto,
    ctx: &McpQueryCtx<'_>,
) -> Value {
    let sort_chain = ctx.stmt.sequence_sort_chain();
    let chains_val = match &ctx.stmt.select {
        QuerySelectSpec::All => {
            let chains: Vec<Value> = report
                .chains
                .iter()
                .map(|c| format_structure_chain_inline(c, &ctx.stmt.select, sort_chain.primary()))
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
    let next_end = report
        .offset
        .saturating_add(u64::try_from(returned_count).unwrap_or(0));
    let has_more = report.limit > 0 && next_end < report.matched_chain_count;
    let mut out = json!({
        "kind": "structures",
        "target": "structures",
        "query": ctx.raw_stmt,
        "handle_id": Value::Null,
        "total_chains": report.total_chains,
        "matched_chain_count": report.matched_chain_count,
        "offset": report.offset,
        "limit": report.limit,
        "returned_count": returned_count,
        "sort": report.sort,
        "float_precision": ctx.float_precision.as_str(),
        "has_more": has_more,
        "chains": chains_val,
    });
    if let Some(cols) = ctx.stmt.select.column_names() {
        out["selected_columns"] = json!(cols);
    }
    if has_more {
        out["next_offset"] = json!(next_end);
    }
    out
}

fn format_federated_inline_vault_records<S: VaultStorage>(
    target_label: &str,
    targets: &[(String, VaultService<S>)],
    ctx: &McpQueryCtx<'_>,
) -> anyhow::Result<Value> {
    let sort_chain: FilterSortChain = ctx.stmt.sequence_sort_chain();
    let sort_order = sort_chain.primary();
    let page = ctx.inline_seq_page();
    let spec = MetadataFilterSpec::new(ctx.stmt.where_expr.clone()).with_page(page);
    let summary = federated_filter_metadata_with_summary(targets, &spec)?;

    let (records_val, returned_count) = if let Some(cols) = select_cols_slice(&ctx.stmt.select) {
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
        extract_positive_prosite_patterns(&ctx.stmt.where_expr, &mut motif_patterns);
        let mut combined_records = Vec::with_capacity(summary.records.len());
        for rec in &summary.records {
            let Some((_, svc)) = targets
                .iter()
                .find(|(n, _)| rec.vault.as_deref() == Some(n.as_str()))
                .or_else(|| targets.first())
            else {
                continue;
            };
            let mut formatted =
                format_filter_record_inline(svc.reader(), rec, sort_order, &motif_patterns);
            if let (Some(obj), Some(v_name)) = (formatted.as_object_mut(), rec.vault.as_deref()) {
                obj.insert("vault".to_owned(), json!(v_name));
            }
            combined_records.push(formatted);
        }
        let cnt = combined_records.len();
        (json!(combined_records), cnt)
    };
    let next_end = summary
        .offset
        .saturating_add(u64::try_from(returned_count).unwrap_or(0));
    let has_more = summary.limit > 0 && next_end < summary.matched_seq_count;
    let mut out = json!({
        "handle_id": Value::Null,
        "vault": target_label,
        "matched_seq_count": summary.matched_seq_count,
        "matched_cluster_count": summary.matched_cluster_count,
        "offset": summary.offset,
        "limit": summary.limit,
        "returned_count": returned_count,
        "sort": sort_chain.format_wire(),
        "has_more": has_more,
        "records": records_val,
    });
    if ctx.histograms {
        out["length_bucket_histogram"] = json!(summary.length_bucket_histogram);
        out["top_tax_ids"] = json!(summary.top_tax_ids);
        out["top_superkingdoms"] = json!(summary.top_superkingdoms);
    }
    if has_more {
        out["next_offset"] = json!(next_end);
    }
    Ok(out)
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
        FilterExpr::All
        | FilterExpr::Empty
        | FilterExpr::Pred(_)
        | FilterExpr::Abs(_)
        | FilterExpr::Bitmap(_) => false,
    }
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
