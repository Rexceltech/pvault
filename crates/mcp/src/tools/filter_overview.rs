//! Vault Overview and Declarative Query MCP Tool Handlers (`pvault_vault_overview`, `pvault_query`).

use super::decode_seq_string;
use super::export_formats::{
    serialize_wide_cluster_records, serialize_wide_federated_filtered_records,
    serialize_wide_filtered_records, serialize_wide_structure_chains,
};
use super::formatting::{
    QueryHandleEnvelopeMeta, compact_vault_overview_for_mcp, extract_positive_prosite_patterns,
    format_cluster_record_inline, format_filter_metadata_response, format_filter_record_inline,
    format_structure_chain_inline,
};
use crate::McpServer;
use crate::handle_store::{HandleUniverseScope, ResultSetHandleId};
use crate::protocol::{
    MAX_MCP_EXPORT_ROWS, McpExportSpec, QueryParams, VaultOverviewParams, deserialize_mcp_params,
};
use pvault_query::dsl::{
    ClusterCountSource, ExplainExecutionMode, FilterBiophysicsMode, FilterClusterSortOrder,
    FilterDescriptionPolicy, FilterExpr, FilterFloatPrecision, FilterHistogramPolicy,
    FilterPageRequest, FilterRecordProjection, FilterSortChain, QueryFromTarget, QuerySelectSpec,
    QueryStatement, SelectColumn, format_filter_expr, label_length_bucket_histogram,
};
use pvault_query::service::{
    ClusterPageMaterializeOpts, FederatedClusterFilterPageRequest, MetadataFilterSpec,
    QueryStatementExecOptions, QueryStatementOutcome, ResolvedVaultTargets, VaultService,
    VaultTargetQuery, execute_structures_query_statement_with_bitmap,
    federated_filter_clusters_with_summary, federated_filter_metadata_with_summary,
    federated_materialize_filtered_cluster_page, federated_materialize_filtered_seq_page,
    project_cluster_records, project_structure_chains, project_vault_records,
    validate_cluster_sort_window,
};
use pvault_storage::backend::VaultStorage;
use serde_json::{Value, json};

const MCP_INLINE_SELECT_SEQ_MAX_CHARS: usize = 256;
const MCP_INLINE_SELECT_SEQ_SINGLE_MAX_CHARS: usize = 4_096;
const MCP_INLINE_DEFAULT_LIMIT: u16 = 8;
const MCP_INLINE_MAX_LIMIT: u16 = 16;

/// Inline `SELECT sequence` character budget: returns the full sequence up to `4,096` aa when
/// `returned_count == 1` (preventing a redundant `pvault_lookup_accession` round-trip while
/// staying safely inside `INV-5.1`'s `16,384 B` ceiling), keeping the compact `256` aa cap on
/// multi-row pages.
#[inline]
const fn inline_select_seq_max_chars(returned_count: usize) -> usize {
    if returned_count == 1 {
        MCP_INLINE_SELECT_SEQ_SINGLE_MAX_CHARS
    } else {
        MCP_INLINE_SELECT_SEQ_MAX_CHARS
    }
}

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
    limit_clamped_from: Option<u32>,
    float_precision: FilterFloatPrecision,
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
        let active_cap = if export_spec.is_some() {
            max_exp
        } else {
            MCP_INLINE_MAX_LIMIT
        };
        let limit_clamped_from = stmt.limit.filter(|&l| l > active_cap).map(u32::from);
        Self {
            raw_stmt: raw_stmt.trim(),
            stmt,
            offset: stmt.offset.unwrap_or(0),
            inline_limit,
            export_limit,
            limit_clamped_from,
            float_precision: stmt
                .float_precision
                .unwrap_or(FilterFloatPrecision::Quantized),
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
    fn export_seq_page(&self) -> FilterPageRequest {
        let sort_chain = self.stmt.sequence_sort_chain();
        let desc = export_description_policy(&self.stmt.select);
        FilterPageRequest::new(self.offset, self.export_limit, sort_chain.primary())
            .with_sort_chain(sort_chain)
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

struct ResolvedQueryHandleState {
    handle_id: Option<ResultSetHandleId>,
    handle_omitted_reason: Option<String>,
    vault_name: String,
    seq_bitmap: roaring::RoaringBitmap,
    cluster_bitmap: roaring::RoaringBitmap,
}

impl ResolvedQueryHandleState {
    #[inline]
    fn meta(&self) -> QueryHandleEnvelopeMeta<'_> {
        QueryHandleEnvelopeMeta {
            handle_id: self.handle_id,
            handle_omitted_reason: self.handle_omitted_reason.as_deref(),
            vault_name: &self.vault_name,
            matched_seq_count: self.seq_bitmap.len(),
            matched_cluster_count: self.cluster_bitmap.len(),
        }
    }
}

impl<S: VaultStorage> McpServer<S> {
    /// Tool 0: `pvault_vault_overview`
    pub(crate) fn tool_vault_overview(&self, args: &Value) -> anyhow::Result<Value> {
        let params: VaultOverviewParams = deserialize_mcp_params("pvault_vault_overview", args)?;
        let mask = params.projection_mask();
        let resolved = self.resolve_vault_targets(params.vault.as_deref())?;
        let is_group_req = resolved.targets.len() > 1
            || params.vault.as_deref().map(str::trim).is_some_and(|raw| {
                raw.eq_ignore_ascii_case("all")
                    || raw == "*"
                    || self.registered_vault_groups().contains_key(raw)
            });

        if is_group_req {
            return Ok(self.build_vault_group_overview_payload(&resolved));
        }

        let (concrete_vname, svc) = resolved.into_primary_service_with_env()?;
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
            self.insert_server_build_metadata(obj);
        }
        Ok(val)
    }

    fn insert_server_build_metadata(&self, obj: &mut serde_json::Map<String, Value>) {
        obj.insert(
            "server_version".to_owned(),
            json!(env!("CARGO_PKG_VERSION")),
        );
        if let Some(ref sha) = self.git_sha {
            obj.insert("git_sha".to_owned(), json!(sha));
        }
    }

    fn build_vault_group_overview_payload(&self, resolved: &ResolvedVaultTargets<S>) -> Value {
        let mut total_clusters = 0u64;
        let mut total_sequences = 0u64;
        let mut total_with_3d = 0u64;
        let mut total_residues = 0u64;
        let mut total_bytes = 0u64;
        let mut total_conformations = 0u64;
        let mut seen_p3d_ptrs: Vec<usize> = Vec::new();
        let mut members = Vec::with_capacity(resolved.targets.len());

        for (member_name, svc) in &resolved.targets {
            let ov = svc.vault_overview();
            let seqs_with_3d = svc.o1_sequences_with_3d_count();
            total_clusters = total_clusters.saturating_add(ov.total_clusters);
            total_sequences = total_sequences.saturating_add(ov.total_sequences);
            total_with_3d = total_with_3d.saturating_add(seqs_with_3d);
            total_residues = total_residues.saturating_add(ov.total_residues);
            total_bytes = total_bytes.saturating_add(ov.total_bytes);
            if let Some(p3d) = svc.structure_vault() {
                let ptr = std::sync::Arc::as_ptr(p3d) as usize;
                if !seen_p3d_ptrs.contains(&ptr) {
                    seen_p3d_ptrs.push(ptr);
                    total_conformations =
                        total_conformations.saturating_add(ov.total_conformations);
                }
            }
            members.push(json!({
                "vault": member_name,
                "entity_kind": ov.entity_kind,
                "total_clusters": ov.total_clusters,
                "total_sequences": ov.total_sequences,
                "sequences_with_3d": seqs_with_3d,
                "total_conformations": ov.total_conformations,
                "total_residues": ov.total_residues,
                "total_bytes": ov.total_bytes,
                "bits_per_residue": ov.bits_per_residue,
                "has_3d_structures": ov.total_conformations > 0,
            }));
        }

        let mut out = json!({
            "vault_group": resolved.target_label,
            "aggregate": {
                "vault_count": members.len(),
                "total_clusters": total_clusters,
                "total_sequences": total_sequences,
                "total_with_3d": total_with_3d,
                "total_conformations": total_conformations,
                "total_residues": total_residues,
                "total_bytes": total_bytes,
                "has_3d_structures": total_conformations > 0,
            },
            "vep": self.vep_status(),
            "topo": self.topo_status(),
            "members": members,
            "default_vault": self.default_vault_name(),
            "registered_vaults": self.registered_vault_names(),
        });
        if !self.registered_vault_groups().is_empty() {
            out["vault_groups"] = json!(self.registered_vault_groups());
        }
        if let Some(obj) = out.as_object_mut() {
            self.insert_server_build_metadata(obj);
        }
        out
    }

    /// Tool 1: `pvault_query`
    pub(crate) fn tool_query(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: QueryParams = deserialize_mcp_params("pvault_query", args)?;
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
        // Fallible pre-routing handle resolution: reject invalid, expired, policy-denied, or
        // multi-vault handle references strictly BEFORE optimization or federated fan-out
        // (`INV-MCP-CROSS-TOOL-HANDLE-1`).
        let handle_vault = self.resolve_single_handle_vault_in_expr(where_expr)?;

        if vault_names.len() == 1 && VaultTargetQuery::parse(Some(&vault_names[0])).is_default() {
            if let Some(ref hv) = handle_vault
                && let Some((canonical, svc)) = self.catalog.resolve_single_named_vault(hv)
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

        let resolved = self.catalog.resolve_query_vault_targets(vault_names)?;
        if let Some(hv) = handle_vault
            && resolved.targets.len() > 1
        {
            if let Some((m_name, m_svc)) = resolved
                .targets
                .iter()
                .find(|(n, _)| n.eq_ignore_ascii_case(&hv))
            {
                return Ok(ResolvedVaultTargets::single(m_name.clone(), m_svc.clone()));
            }
            anyhow::bail!(
                "Cross-vault handle mismatch: handle belongs to vault '{hv}', which is not a member of requested FROM target '{}'",
                resolved.target_label
            );
        }
        Ok(resolved)
    }

    fn resolve_structures_where_handles(
        &mut self,
        where_expr: &FilterExpr,
        p3d_ptr: usize,
    ) -> anyhow::Result<(FilterExpr, Option<ResultSetHandleId>)> {
        let bare_handle_id = match where_expr {
            FilterExpr::Handle(raw) => raw
                .as_str()
                .parse::<ResultSetHandleId>()
                .ok()
                .filter(|&id| self.audit_handle_policy.allows_result_set_read(id)),
            _ => None,
        };
        let resolved_where = where_expr.resolve_handles(&mut |raw_handle| {
            let id: ResultSetHandleId = raw_handle.parse().map_err(|_| {
                anyhow::anyhow!(
                    "Invalid result-set handle '@{raw_handle}'; expected '@h_0001' or '@h_<16-hex>'"
                )
            })?;
            let binding = self.handles.get_for_structure_vault_with_policy(
                self.audit_handle_policy,
                id,
                p3d_ptr,
            )?;
            Ok(pvault_query::dsl::ScopedBitmap::p3d_chains(
                std::sync::Arc::new(binding.chain_bitmap.clone()),
            ))
        })?;
        Ok((resolved_where, bare_handle_id))
    }

    fn export_mcp_structures_query(
        &mut self,
        p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        report: &pvault_query::service::QueryStructuresReportDto,
        ctx: &McpQueryCtx<'_>,
        exp: &McpExportSpec,
    ) -> anyhow::Result<Value> {
        let payload_bytes = serialize_wide_structure_chains(
            p3d,
            &report.chains,
            exp.format,
            select_cols_slice(&ctx.stmt.select),
        )?;
        let (out_path, download) = self
            .write_or_sink_artifact(Some(&exp.path), payload_bytes)?
            .into_parts();
        let mut out = json!({
            "kind": "structures",
            "target": "structures",
            "query": ctx.raw_stmt,
            "matched_chain_count": report.matched_chain_count,
            "exported_rows": report.chains.len(),
            "format": exp.format.as_str(),
            "output_path": out_path,
        });
        if let Some(obj) = out.as_object_mut() {
            super::stamp_sunk_artifact_fields(obj, download.as_ref());
        }
        if let Some(clamped_from) = ctx.limit_clamped_from {
            out["limit_clamped_from"] = json!(clamped_from);
        }
        Ok(out)
    }

    fn execute_mcp_structures_query(&mut self, ctx: &McpQueryCtx<'_>) -> anyhow::Result<Value> {
        let Some(p3d) = self
            .p3d_reader
            .clone()
            .or_else(|| self.catalog.find_structure_vault())
        else {
            anyhow::bail!(
                "FROM structures requires an attached .p3d structure vault (pass --p3d or mount structures.p3d)"
            );
        };
        let p3d_ptr = std::sync::Arc::as_ptr(&p3d) as usize;
        let (resolved_where, bare_handle_id) =
            self.resolve_structures_where_handles(&ctx.stmt.where_expr, p3d_ptr)?;
        let mut resolved_stmt = ctx.stmt.clone();
        resolved_stmt.where_expr = resolved_where;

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
        let (outcome, chain_bm) = execute_structures_query_statement_with_bitmap(
            &p3d,
            &svc_refs,
            &resolved_stmt,
            ctx.raw_stmt,
            opts,
        )?;
        let QueryStatementOutcome::Structures(report) = outcome else {
            anyhow::bail!("Unexpected non-structure outcome for FROM structures");
        };
        if let Some(exp) = ctx.export_spec {
            return self.export_mcp_structures_query(&p3d, &report, ctx, exp);
        }
        let is_empty_chain_match = chain_bm.is_empty();
        let (handle_id, handle_omitted_reason) = if let Some(existing_hid) = bare_handle_id {
            (Some(existing_hid), None)
        } else if is_empty_chain_match {
            (None, None)
        } else {
            let matched_chains = chain_bm.len();
            match self.store_structure_handle_outcome(p3d_ptr, chain_bm) {
                crate::HandleMintOutcome::Minted(e) => (Some(e.handle_id), None),
                crate::HandleMintOutcome::Omitted(reason) => {
                    (None, reason.wire_message(matched_chains))
                }
            }
        };
        let mut out = format_mcp_structures_inline_envelope(
            &report,
            ctx,
            handle_id,
            handle_omitted_reason.as_deref(),
        );
        if is_empty_chain_match
            && let Some(tax) = p3d.companion_p1d().metadata().taxonomy().or_else(|| {
                svc_refs
                    .iter()
                    .find_map(|s| s.reader().metadata().taxonomy())
            })
            && let Some(hint) = pvault_query::service::filter::internal_taxon_node_clade_hint(
                &ctx.stmt.where_expr,
                tax,
            )
            && let Some(obj) = out.as_object_mut()
        {
            obj.insert("hint".to_owned(), json!(hint.format_json_hint()));
        }
        Ok(out)
    }

    fn execute_mcp_vaults_query(
        &mut self,
        vault_names: &[String],
        ctx: &McpQueryCtx<'_>,
    ) -> anyhow::Result<Value> {
        let group = self.resolve_mcp_query_vault_group(vault_names, &ctx.stmt.where_expr)?;

        if group.targets.len() == 1 {
            let (concrete_vname, svc) = &group.targets[0];
            return self.execute_mcp_single_vault_query(concrete_vname, svc, ctx);
        }
        self.execute_mcp_federated_query(&group, ctx)
    }

    fn execute_mcp_single_vault_query(
        &mut self,
        concrete_vname: &str,
        svc: &VaultService<S>,
        ctx: &McpQueryCtx<'_>,
    ) -> anyhow::Result<Value> {
        let bare_handle_id = match &ctx.stmt.where_expr {
            FilterExpr::Handle(raw) => raw
                .as_str()
                .parse::<ResultSetHandleId>()
                .ok()
                .filter(|&id| self.audit_handle_policy.allows_result_set_read(id)),
            _ => None,
        };
        let resolved_expr = ctx.stmt.where_expr.resolve_handles(&mut |raw_handle| {
            let entry = self
                .handles
                .get_by_str_for_vault_with_policy(
                    self.audit_handle_policy,
                    raw_handle,
                    svc.reader(),
                    Some(concrete_vname),
                )?
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Unknown, expired, or unauthorized ResultSetHandleId: {raw_handle}"
                    )
                })?;
            Ok(pvault_query::dsl::ScopedBitmap::vault_seqs(
                Some(std::sync::Arc::from(concrete_vname)),
                entry.seq_bitmap.clone(),
            ))
        })?;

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
            &ctx.stmt.where_expr,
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
                entry.meta(),
                &report.summary,
                &spec.expr,
                &sort_wire,
                ctx.histograms,
            ),
            QuerySelectSpec::Columns(cols) => format_projected_single_vault_records(
                svc_owned.reader(),
                entry.meta(),
                &report.summary,
                cols,
                &sort_wire,
                ctx,
            ),
        };
        stamp_query_envelope_meta(&mut out, "vaults", concrete_vname, ctx);
        maybe_attach_zero_hit_hints(
            &mut out,
            concrete_vname,
            std::iter::once(&svc_owned),
            entry.seq_bitmap.len(),
            &ctx.stmt.where_expr,
        );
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
            let (out_path, download) = self
                .write_or_sink_artifact(Some(&exp.path), payload_bytes)?
                .into_parts();
            return Ok(build_export_envelope_json(&QueryExportEnvelopeMeta {
                kind: "clusters",
                target: concrete_vname,
                raw_stmt: ctx.raw_stmt,
                exported_rows,
                exp,
                out_path: out_path.as_deref(),
                download: download.as_ref(),
                limit_clamped_from: ctx.limit_clamped_from,
            }));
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
        let (out_path, download) = self
            .write_or_sink_artifact(Some(&exp.path), payload_bytes)?
            .into_parts();
        Ok(build_export_envelope_json(&QueryExportEnvelopeMeta {
            kind: "vaults",
            target: concrete_vname,
            raw_stmt: ctx.raw_stmt,
            exported_rows,
            exp,
            out_path: out_path.as_deref(),
            download: download.as_ref(),
            limit_clamped_from: ctx.limit_clamped_from,
        }))
    }

    fn format_single_vault_inline_clusters(
        svc: &VaultService<S>,
        entry: &ResolvedQueryHandleState,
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
            ClusterInlineEnvelopeMeta {
                handle_id: entry.handle_id,
                handle_omitted_reason: entry.handle_omitted_reason.as_deref(),
                vault_label: &entry.vault_name,
            },
            &report.summary,
            &clusters,
            cluster_sort,
            ctx,
        );
        stamp_query_envelope_meta(&mut out, "clusters", &entry.vault_name, ctx);
        maybe_attach_zero_hit_hints(
            &mut out,
            &entry.vault_name,
            std::iter::once(svc),
            report.summary.matched_seq_count,
            &ctx.stmt.where_expr,
        );
        Ok(out)
    }

    fn execute_mcp_federated_query(
        &self,
        group: &ResolvedVaultTargets<S>,
        ctx: &McpQueryCtx<'_>,
    ) -> anyhow::Result<Value> {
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
                ClusterInlineEnvelopeMeta {
                    handle_id: None,
                    handle_omitted_reason: None,
                    vault_label: &group.target_label,
                },
                &summary,
                &clusters,
                cluster_sort,
                ctx,
            );
            stamp_query_envelope_meta(&mut out, "clusters", &group.target_label, ctx);
            maybe_attach_zero_hit_hints(
                &mut out,
                &group.target_label,
                group.targets.iter().map(|(_, s)| s),
                summary.matched_seq_count,
                &ctx.stmt.where_expr,
            );
            return Ok(out);
        }

        let (mut out, matched_seq_count) =
            format_federated_inline_vault_records(&group.target_label, &group.targets, ctx)?;
        stamp_query_envelope_meta(&mut out, "vaults", &group.target_label, ctx);
        maybe_attach_zero_hit_hints(
            &mut out,
            &group.target_label,
            group.targets.iter().map(|(_, s)| s),
            matched_seq_count,
            &ctx.stmt.where_expr,
        );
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
            let (out_path, download) = self
                .write_or_sink_artifact(Some(&exp.path), payload_bytes)?
                .into_parts();
            return Ok(build_export_envelope_json(&QueryExportEnvelopeMeta {
                kind: "clusters",
                target: &group.target_label,
                raw_stmt: ctx.raw_stmt,
                exported_rows,
                exp,
                out_path: out_path.as_deref(),
                download: download.as_ref(),
                limit_clamped_from: ctx.limit_clamped_from,
            }));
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
        let (out_path, download) = self
            .write_or_sink_artifact(Some(&exp.path), payload_bytes)?
            .into_parts();
        Ok(build_export_envelope_json(&QueryExportEnvelopeMeta {
            kind: "vaults",
            target: &group.target_label,
            raw_stmt: ctx.raw_stmt,
            exported_rows,
            exp,
            out_path: out_path.as_deref(),
            download: download.as_ref(),
            limit_clamped_from: ctx.limit_clamped_from,
        }))
    }

    fn resolve_or_mint_bare_handle_entry(
        &mut self,
        svc: &VaultService<S>,
        concrete_vname: &str,
        spec: &MetadataFilterSpec,
        bare_handle_id: Option<ResultSetHandleId>,
        raw_where_expr: &FilterExpr,
    ) -> anyhow::Result<ResolvedQueryHandleState> {
        let concrete_vault_opt = Some(concrete_vname);
        if let Some(existing_hid) = bare_handle_id
            && let Ok(existing_seq) = self
                .handles
                .get_for_vault_with_policy(
                    self.audit_handle_policy,
                    existing_hid,
                    svc.reader(),
                    concrete_vault_opt,
                )
                .cloned()
        {
            let scope_matches = match svc.universe_mask() {
                None => existing_seq.universe_scope == HandleUniverseScope::Unmasked,
                Some(umask) => {
                    existing_seq.universe_scope == HandleUniverseScope::TierMasked
                        && existing_seq.vault_name.eq_ignore_ascii_case(concrete_vname)
                        && existing_seq.seq_bitmap.is_subset(umask)
                }
            };
            if scope_matches {
                return Ok(ResolvedQueryHandleState {
                    handle_id: Some(existing_hid),
                    handle_omitted_reason: None,
                    vault_name: existing_seq.vault_name,
                    seq_bitmap: existing_seq.seq_bitmap,
                    cluster_bitmap: existing_seq.cluster_bitmap,
                });
            }
            let masked_bm = match svc.universe_mask() {
                Some(umask) => &existing_seq.seq_bitmap & umask,
                None => existing_seq.seq_bitmap,
            };
            let propagated = existing_seq.query_provenance;
            return Ok(self.mint_or_unmanaged_query_handle_state(
                svc,
                concrete_vname,
                masked_bm,
                propagated,
            ));
        }
        let bitmap = svc.filter_metadata(spec)?;
        let propagated = self.resolve_propagated_query_provenance(
            raw_where_expr,
            svc.reader(),
            concrete_vault_opt,
            &bitmap,
        );
        Ok(self.mint_or_unmanaged_query_handle_state(svc, concrete_vname, bitmap, propagated))
    }

    /// Propagates [`crate::handle_store::HandleQueryProvenance`] across `pvault_query` narrowing
    /// iff: (a) every provenance-bearing handle referenced in `raw_where_expr` shares identical
    /// `query_residues`, and (b) at least one provenance-bearing handle covers `result_bitmap` via
    /// non-strict subset (`result_bitmap.is_subset(&h.seq_bitmap)`) (`INV-E59-HANDLE-PROVENANCE-3`).
    fn resolve_propagated_query_provenance(
        &self,
        raw_where_expr: &FilterExpr,
        reader: &pvault_storage::reader::VaultReader<S>,
        concrete_vault_opt: Option<&str>,
        result_bitmap: &roaring::RoaringBitmap,
    ) -> Option<std::sync::Arc<crate::handle_store::HandleQueryProvenance>> {
        if result_bitmap.is_empty() {
            return None;
        }
        let mut handle_ids = Vec::new();
        collect_expr_handle_ids(raw_where_expr, &mut handle_ids);
        if handle_ids.is_empty() {
            return None;
        }
        let mut canonical_prov: Option<std::sync::Arc<crate::handle_store::HandleQueryProvenance>> =
            None;
        let mut has_covering_handle = false;
        for hid in handle_ids {
            let Ok(entry) = self.handles.get_for_vault_with_policy(
                self.audit_handle_policy,
                hid,
                reader,
                concrete_vault_opt,
            ) else {
                continue;
            };
            let Some(ref prov) = entry.query_provenance else {
                continue;
            };
            match &canonical_prov {
                None => canonical_prov = Some(std::sync::Arc::clone(prov)),
                Some(prev) => {
                    if prev.query_residues.as_ref() != prov.query_residues.as_ref()
                        || prev.query_states_3di.as_deref() != prov.query_states_3di.as_deref()
                    {
                        return None;
                    }
                }
            }
            if result_bitmap.is_subset(&entry.seq_bitmap) {
                has_covering_handle = true;
            }
        }
        if has_covering_handle {
            canonical_prov
        } else {
            None
        }
    }

    fn mint_or_unmanaged_query_handle_state(
        &mut self,
        svc: &VaultService<S>,
        concrete_vname: &str,
        seq_bitmap: roaring::RoaringBitmap,
        query_provenance: Option<std::sync::Arc<crate::handle_store::HandleQueryProvenance>>,
    ) -> ResolvedQueryHandleState {
        let matched_len = seq_bitmap.len();
        match self.store_handle_for_service_outcome_with_provenance(
            svc,
            Some(concrete_vname),
            seq_bitmap.clone(),
            query_provenance,
        ) {
            crate::HandleMintOutcome::Minted(entry) => {
                let (vname, sbm, cbm) = match entry.binding {
                    crate::handle_store::ResultSetBinding::SeqOnly(seq)
                    | crate::handle_store::ResultSetBinding::Dual { seq, .. } => {
                        (seq.vault_name, seq.seq_bitmap, seq.cluster_bitmap)
                    }
                    crate::handle_store::ResultSetBinding::StructureOnly(_) => {
                        let cbm = svc.reader().clusters_for_bitmap(&seq_bitmap);
                        (concrete_vname.to_owned(), seq_bitmap, cbm)
                    }
                };
                ResolvedQueryHandleState {
                    handle_id: Some(entry.handle_id),
                    handle_omitted_reason: None,
                    vault_name: vname,
                    seq_bitmap: sbm,
                    cluster_bitmap: cbm,
                }
            }
            crate::HandleMintOutcome::Omitted(reason) => {
                let cluster_bitmap = svc.reader().clusters_for_bitmap(&seq_bitmap);
                ResolvedQueryHandleState {
                    handle_id: None,
                    handle_omitted_reason: reason.wire_message(matched_len),
                    vault_name: concrete_vname.to_owned(),
                    seq_bitmap,
                    cluster_bitmap,
                }
            }
        }
    }
}

fn collect_expr_handle_ids(expr: &FilterExpr, out: &mut Vec<ResultSetHandleId>) {
    match expr {
        FilterExpr::Handle(raw) => {
            if let Ok(id) = raw.as_str().parse::<ResultSetHandleId>()
                && !out.contains(&id)
            {
                out.push(id);
            }
        }
        FilterExpr::ClustersOf(inner)
        | FilterExpr::Chain(inner)
        | FilterExpr::Protein(inner)
        | FilterExpr::Not(inner) => collect_expr_handle_ids(inner, out),
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            for child in children {
                collect_expr_handle_ids(child, out);
            }
        }
        FilterExpr::All
        | FilterExpr::Empty
        | FilterExpr::Pred(_)
        | FilterExpr::Abs(_)
        | FilterExpr::Bitmap(_) => {}
    }
}

struct QueryExportEnvelopeMeta<'a> {
    kind: &'a str,
    target: &'a str,
    raw_stmt: &'a str,
    exported_rows: usize,
    exp: &'a McpExportSpec,
    out_path: Option<&'a str>,
    download: Option<&'a crate::SunkArtifactReceipt>,
    limit_clamped_from: Option<u32>,
}

fn build_export_envelope_json(meta: &QueryExportEnvelopeMeta<'_>) -> Value {
    let mut out = json!({
        "kind": meta.kind,
        "target": meta.target,
        "vault": meta.target,
        "query": meta.raw_stmt,
        "exported_rows": meta.exported_rows,
        "format": meta.exp.format.as_str(),
        "output_path": meta.out_path,
    });
    if let Some(obj) = out.as_object_mut() {
        super::stamp_sunk_artifact_fields(obj, meta.download);
    }
    if let Some(clamped_from) = meta.limit_clamped_from {
        out["limit_clamped_from"] = json!(clamped_from);
    }
    out
}

fn stamp_query_envelope_meta(out: &mut Value, kind: &str, target: &str, ctx: &McpQueryCtx<'_>) {
    out["kind"] = json!(kind);
    out["target"] = json!(target);
    out["query"] = json!(ctx.raw_stmt);
    out["float_precision"] = json!(ctx.float_precision.as_str());
    if let Some(clamped_from) = ctx.limit_clamped_from {
        out["limit_clamped_from"] = json!(clamped_from);
    }
    if let Some(cols) = ctx.stmt.select.column_names() {
        out["selected_columns"] = json!(cols);
    }
}

fn format_projected_single_vault_records<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    meta: QueryHandleEnvelopeMeta<'_>,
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
        Some(inline_select_seq_max_chars(summary.records.len())),
    );
    let returned_count = projected.len();
    let next_end = summary
        .offset
        .saturating_add(u64::try_from(returned_count).unwrap_or(0));
    let has_more = summary.limit > 0 && next_end < meta.matched_seq_count;
    let mut val = json!({
        "vault": meta.vault_name,
        "matched_seq_count": meta.matched_seq_count,
        "matched_cluster_count": meta.matched_cluster_count,
        "offset": summary.offset,
        "limit": summary.limit,
        "returned_count": returned_count,
        "sort": sort_wire,
        "has_more": has_more,
        "records": projected,
    });
    if let Some(hid) = meta.handle_id {
        val["handle_id"] = json!(hid);
    } else if let Some(reason) = meta.handle_omitted_reason {
        val["handle_omitted_reason"] = json!(reason);
    }
    if ctx.histograms {
        val["length_bucket_histogram"] = json!(label_length_bucket_histogram(
            &summary.length_bucket_histogram
        ));
        val["top_tax_ids"] = json!(summary.top_tax_ids);
        val["top_superkingdoms"] = json!(summary.top_superkingdoms);
    }
    if has_more {
        val["next_offset"] = json!(next_end);
    }
    val
}

#[derive(Copy, Clone)]
struct ClusterInlineEnvelopeMeta<'a> {
    handle_id: Option<crate::handle_store::ResultSetHandleId>,
    handle_omitted_reason: Option<&'a str>,
    vault_label: &'a str,
}

fn format_clusters_inline_envelope(
    env: ClusterInlineEnvelopeMeta<'_>,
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
        "vault": env.vault_label,
        "matched_seq_count": summary.matched_seq_count,
        "matched_cluster_count": summary.matched_cluster_count,
        "offset": ctx.offset,
        "limit": ctx.inline_limit,
        "returned_count": returned_count,
        "sort": cluster_sort.as_str(),
        "has_more": has_more,
        "clusters": clusters_val,
    });
    if let Some(hid) = env.handle_id {
        out["handle_id"] = json!(hid);
    } else if let Some(reason) = env.handle_omitted_reason {
        out["handle_omitted_reason"] = json!(reason);
    }
    if ctx.histograms {
        out["length_bucket_histogram"] = json!(label_length_bucket_histogram(
            &summary.length_bucket_histogram
        ));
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
    handle_id: Option<ResultSetHandleId>,
    handle_omitted_reason: Option<&str>,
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
                Some(inline_select_seq_max_chars(report.chains.len())),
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
        "total_chains": report.total_chains,
        "matched_chain_count": report.matched_chain_count,
        "offset": report.offset,
        "limit": report.limit,
        "returned_count": returned_count,
        "sort": report.sort_chain.format_wire(),
        "float_precision": ctx.float_precision.as_str(),
        "has_more": has_more,
        "chains": chains_val,
    });
    if let Some(hid) = handle_id {
        out["handle_id"] = json!(hid);
    } else if let Some(reason) = handle_omitted_reason {
        out["handle_omitted_reason"] = json!(reason);
    }
    if let Some(clamped_from) = ctx.limit_clamped_from {
        out["limit_clamped_from"] = json!(clamped_from);
    }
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
) -> anyhow::Result<(Value, u64)> {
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
            Some(inline_select_seq_max_chars(summary.records.len())),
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
        out["length_bucket_histogram"] = json!(label_length_bucket_histogram(
            &summary.length_bucket_histogram
        ));
        out["top_tax_ids"] = json!(summary.top_tax_ids);
        out["top_superkingdoms"] = json!(summary.top_superkingdoms);
    }
    if has_more {
        out["next_offset"] = json!(next_end);
    }
    Ok((out, summary.matched_seq_count))
}

#[inline]
fn is_non_pfam_vault<S: VaultStorage>(svc: &VaultService<S>) -> bool {
    let reader = svc.reader();
    reader.domain_sidecar().is_none() && reader.metadata().family_count() == 0
}

fn maybe_attach_zero_hit_hints<'a, S: VaultStorage + 'a>(
    out: &mut Value,
    target_label: &str,
    target_svcs: impl IntoIterator<Item = &'a VaultService<S>>,
    matched_seq_count: u64,
    where_expr: &FilterExpr,
) {
    if matched_seq_count != 0 {
        return;
    }
    let mut saw_target = false;
    let mut all_non_pfam = true;
    let mut tax_view: Option<&pvault_storage::taxonomy::TaxPvtaxView> = None;
    for svc in target_svcs {
        saw_target = true;
        if !is_non_pfam_vault(svc) {
            all_non_pfam = false;
        }
        if tax_view.is_none() {
            tax_view = svc
                .reader()
                .metadata()
                .taxonomy()
                .map(std::sync::Arc::as_ref);
        }
    }
    if !saw_target {
        return;
    }
    let mut hints: Vec<String> = Vec::new();
    if all_non_pfam && let Some(pfam_id) = where_expr.first_positive_pfam_pf5_family_literal() {
        hints.push(format!(
            "Vault '{target_label}' does not index Pfam family accessions (its 'family' field holds cluster centroid accessions); query Pfam families with: FROM pfam_a WHERE family = '{pfam_id}'"
        ));
    }
    if let Some(tax) = tax_view
        && let Some(tax_hint) =
            pvault_query::service::filter::internal_taxon_node_clade_hint(where_expr, tax)
    {
        hints.push(tax_hint.format_json_hint());
    }
    if !hints.is_empty()
        && let Some(obj) = out.as_object_mut()
    {
        obj.insert("hint".to_owned(), json!(hints.join(" ")));
    }
}

#[cfg(test)]
mod zero_hit_tax_hint_tests {
    use super::*;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::format::IntegrityPolicy;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    fn build_mcp_server_with_tax(dir: &std::path::Path) -> McpServer<LocalMmapStorage> {
        let taxdump = dir.join("taxdump");
        std::fs::create_dir_all(&taxdump).expect("mkdir");
        std::fs::write(
            taxdump.join("nodes.dmp"),
            "1\t|\t1\t|\tno rank\t|\n\
             2759\t|\t1\t|\tsuperkingdom\t|\n\
             2763\t|\t2759\t|\tphylum\t|\n\
             130081\t|\t2763\t|\tspecies\t|\n\
             9606\t|\t2759\t|\tspecies\t|\n\
             63221\t|\t9606\t|\tsubspecies\t|\n",
        )
        .expect("nodes");
        std::fs::write(
            taxdump.join("names.dmp"),
            "1\t|\troot\t|\t\t|\tscientific name\t|\n\
             2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
             2763\t|\tRhodophyta\t|\t\t|\tscientific name\t|\n\
             130081\t|\tGaldieria sulphuraria\t|\t\t|\tscientific name\t|\n\
             9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n\
             63221\t|\tHomo sapiens neanderthalensis\t|\t\t|\tscientific name\t|\n",
        )
        .expect("names");
        let pvtax_path = dir.join("tax.pvtax");
        let src = TaxonomyInputSource::detect(&taxdump).expect("detect");
        TaxPvtaxBuilder::build_to_file(&src, &pvtax_path, "2026_01").expect("pvtax");
        let tax_view = Arc::new(
            TaxPvtaxView::open(&pvtax_path, IntegrityPolicy::VerifyAllCrc32c).expect("open tax"),
        );

        let sto = "# STOCKHOLM 1.0\n\
                   #=GF ID TestFam\n\
                   #=GF AC PF00016.1\n\
                   #=GS A1 OS Galdieria sulphuraria (OX=130081)\n\
                   #=GS A2 OS Galdieria sulphuraria (OX=130081)\n\
                   A1 MKVLCAIIVG\n\
                   A2 MKILCAIIVG\n\
                   //\n";
        let pvault_path = dir.join("test.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("parse");
        writer.finish(&pvault_path).expect("finish");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&pvault_path).expect("open"))
                .expect("reader")
                .with_taxonomy(tax_view),
        );
        McpServer::with_shared(reader)
    }

    #[test]
    fn pvault_query_zero_hit_emits_internal_tax_hint_only_for_internal_nodes() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut srv = build_mcp_server_with_tax(tmp.path());

        // 1. Internal node tax_id = 2763 -> 0 hits + actionable clade=2763 hint (< 16 KiB).
        let res_internal = srv
            .tool_query(&json!({
                "query": "FROM default WHERE cluster_id = 0 AND tax_id = 2763"
            }))
            .expect("internal query");
        assert_eq!(res_internal["matched_seq_count"], 0);
        let hint = res_internal["hint"]
            .as_str()
            .expect("hint must be present for internal node 2763");
        assert!(hint.contains("TaxID 2763 (Rhodophyta)"), "hint={hint}");
        assert!(
            hint.contains("use clade=2763 instead of tax_id=2763"),
            "hint={hint}"
        );
        assert!(
            serde_json::to_vec(&res_internal).expect("json").len() < crate::MAX_MCP_RESPONSE_BYTES
        );

        // 2. Leaf/species node tax_id = 9606 (0 hits) -> NO spurious internal-node hint.
        let res_leaf = srv
            .tool_query(&json!({
                "query": "FROM default WHERE cluster_id = 0 AND tax_id = 9606"
            }))
            .expect("leaf query");
        assert_eq!(res_leaf["matched_seq_count"], 0);
        assert!(
            res_leaf.get("hint").is_none(),
            "species node 9606 must not emit internal-node hint: {res_leaf}"
        );

        // 3. Non-empty match (clade = 2763 or tax_id = 130081) -> NO hint.
        let res_hit = srv
            .tool_query(&json!({
                "query": "FROM default WHERE cluster_id = 0 AND clade = 2763"
            }))
            .expect("clade query");
        assert_eq!(res_hit["matched_seq_count"], 2);
        assert!(res_hit.get("hint").is_none());
    }
}
