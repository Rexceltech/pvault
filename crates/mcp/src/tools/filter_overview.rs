//! Vault Overview and Metadata/PROSITE Filter MCP Tool Handlers (`pvault_vault_overview`, `pvault_filter_metadata`).

use super::export_formats::serialize_wide_filtered_records;
use super::formatting::{
    compact_vault_overview_for_mcp, extract_positive_prosite_patterns,
    extract_standalone_prosite_query, format_filter_metadata_response, format_filter_record_inline,
    format_prosite_sample_hit,
};
use crate::McpServer;
use crate::protocol::{
    FilterMetadataParams, MAX_MCP_EXPORT_ROWS, McpExportSpec, McpPrositeScanMode,
    VaultOverviewParams,
};
use pvault_query::dsl::{
    ClusterCountSource, ExplainPassesDto, FilterExpr, FilterHistogramPolicy, FilterPageRequest,
    FilterSortChain, QueryExplainPlanDto,
};
use pvault_query::reader::PrositeScanMode;
use pvault_query::service::{
    FederatedDedupMode, MetadataFilterSpec, VaultService, federated_explain_filter_metadata,
    federated_filter_metadata_with_summary, federated_search_prosite,
};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde_json::{Value, json};
use std::num::NonZeroU32;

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
    ) -> FilterPageRequest {
        if has_export {
            let max_exp = u16::try_from(MAX_MCP_EXPORT_ROWS).unwrap_or(5_000);
            let exp_limit = params.limit.map_or(max_exp, |l| l.min(max_exp));
            return FilterPageRequest::new(params.offset, exp_limit, sort_chain.primary())
                .with_sort_chain(sort_chain);
        }
        match params.limit {
            Some(0) => FilterPageRequest::new(params.offset, 0, sort_chain.primary())
                .with_sort_chain(sort_chain),
            limit_opt => {
                let page_limit = limit_opt.map_or(8, |l| l.min(16));
                FilterPageRequest::new_interactive(params.offset, Some(page_limit))
                    .with_sort_chain(sort_chain)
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
        let explain_spec = MetadataFilterSpec::new(expr).with_page(
            Self::explain_page_for_mcp_params(params, has_export, sort_chain),
        );
        let plan = federated_explain_filter_metadata(
            targets,
            Some(target_label),
            &explain_spec,
            params.where_clause.as_deref(),
        )?;
        Ok(compact_explain_plan_to_budget(&plan, 3_600))
    }

    fn filter_metadata_prosite_federated(
        target_label: &str,
        targets: &[(String, VaultService<S>)],
        motif_raw: &str,
        rest_expr: FilterExpr,
        params: &FilterMetadataParams,
        sort_chain: FilterSortChain,
    ) -> anyhow::Result<Value> {
        let sort_order = sort_chain.primary();
        let top_limit = NonZeroU32::new(u32::from(params.limit.unwrap_or(10).clamp(1, 32)))
            .unwrap_or(NonZeroU32::MIN);
        let filter = MetadataFilterSpec::new(rest_expr)
            .with_page(FilterPageRequest::default().with_sort_chain(sort_chain));
        let scan_mode = match params.prosite_scan_mode.unwrap_or_default() {
            McpPrositeScanMode::CentroidFast => PrositeScanMode::CentroidFast,
            McpPrositeScanMode::Deep => PrositeScanMode::DeepClusterMembers,
        };
        let dto = federated_search_prosite(
            targets,
            motif_raw,
            &filter,
            top_limit,
            scan_mode,
            FederatedDedupMode::DeduplicateByAccessionAndLength,
        )?;
        let records: Vec<Value> = dto
            .sample_hits
            .into_iter()
            .filter_map(format_prosite_sample_hit)
            .collect();
        let returned_count = records.len();
        let mut out = json!({
            "handle_id": Value::Null,
            "vault": target_label,
            "matched_seq_count": dto.matched_seq_count,
            "returned_count": returned_count,
            "sort": sort_order.as_str(),
            "records": records,
        });
        if u64::try_from(returned_count).unwrap_or(u64::MAX) < dto.matched_seq_count {
            out["truncated"] = json!(true);
        }
        Ok(out)
    }

    fn filter_metadata_federated(
        target_label: &str,
        targets: &[(String, VaultService<S>)],
        params: &FilterMetadataParams,
        has_export: bool,
        sort_chain: FilterSortChain,
    ) -> anyhow::Result<Value> {
        let sort_order = sort_chain.primary();
        let expr = FilterExpr::parse_opt(params.where_clause.as_deref())?;
        if params.explain {
            return Self::explain_filter_metadata_federated(
                target_label,
                targets,
                expr,
                params,
                has_export,
                sort_chain,
            );
        }
        if let Some((motif_raw, rest_expr)) = extract_standalone_prosite_query(&expr) {
            return Self::filter_metadata_prosite_federated(
                target_label,
                targets,
                motif_raw,
                rest_expr,
                params,
                sort_chain,
            );
        }

        let mask = params.projection_mask();
        let histogram_policy = if mask.has_histograms() {
            FilterHistogramPolicy::IncludeHistograms
        } else {
            FilterHistogramPolicy::SkipHistograms
        };
        let page_limit = params.limit.map_or(8, |l| l.min(16));
        let page = FilterPageRequest::new_interactive(params.offset, Some(page_limit))
            .with_sort_chain(sort_chain)
            .with_histograms(histogram_policy)
            .with_projection(mask.to_record_projection_chain(sort_chain));
        let spec = MetadataFilterSpec::new(expr.clone()).with_page(page);
        let summary = federated_filter_metadata_with_summary(targets, &spec)?;

        let mut motif_patterns = Vec::new();
        extract_positive_prosite_patterns(&expr, &mut motif_patterns);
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
                format_filter_record_inline(svc.reader(), rec, mask, sort_order, &motif_patterns);
            if let (Some(obj), Some(v_name)) = (formatted.as_object_mut(), rec.vault.as_deref()) {
                obj.insert("vault".to_owned(), json!(v_name));
            }
            combined_records.push(formatted);
        }
        let returned_count = combined_records.len();
        let has_more = summary.has_more && returned_count > 0;
        let mut out = json!({
            "handle_id": Value::Null,
            "vault": target_label,
            "matched_seq_count": summary.matched_seq_count,
            "matched_cluster_count": summary.matched_cluster_count,
            "offset": summary.offset,
            "limit": summary.limit,
            "returned_count": returned_count,
            "sort": summary.sort.as_str(),
            "has_more": has_more,
            "records": combined_records,
        });
        if mask.has_histograms() {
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

    pub(super) fn export_filter_bitmap_records(
        &self,
        svc: &VaultService<S>,
        entry: &crate::handle_store::ResultSetEntry,
        bitmap: &RoaringBitmap,
        sort_chain: FilterSortChain,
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
                .with_sort_chain(sort_chain);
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

    fn filter_metadata_prosite_fast_path(
        &mut self,
        svc: &VaultService<S>,
        concrete_vault_opt: Option<&str>,
        motif_raw: &str,
        rest_expr: FilterExpr,
        params: &FilterMetadataParams,
    ) -> anyhow::Result<Value> {
        let sort_chain = params.resolved_sort_chain()?;
        let sort_order = sort_chain.primary();
        let export_spec = params.export_spec()?;
        let top_limit = NonZeroU32::new(u32::from(params.limit.unwrap_or(10).clamp(1, 32)))
            .unwrap_or(NonZeroU32::MIN);
        let rest_spec = MetadataFilterSpec::new(rest_expr)
            .with_page(FilterPageRequest::default().with_sort_chain(sort_chain));
        let scan_mode = match params.prosite_scan_mode.unwrap_or_default() {
            McpPrositeScanMode::CentroidFast => PrositeScanMode::CentroidFast,
            McpPrositeScanMode::Deep => PrositeScanMode::DeepClusterMembers,
        };
        let res = svc.search_prosite_with_mode(motif_raw, &rest_spec, top_limit, scan_mode)?;
        let entry = self.store_handle_for_vault(
            svc.reader(),
            concrete_vault_opt,
            res.matched_bitmap.clone(),
        );
        if let Some(ref exp) = export_spec {
            return self.export_filter_bitmap_records(
                svc,
                &entry,
                &res.matched_bitmap,
                sort_chain,
                exp,
            );
        }
        let records: Vec<Value> = res
            .dto
            .sample_hits
            .into_iter()
            .filter_map(format_prosite_sample_hit)
            .collect();
        let returned_count = records.len();
        let mut out = json!({
            "handle_id": entry.handle_id,
            "vault": entry.vault_name,
            "matched_seq_count": entry.seq_bitmap.len(),
            "matched_cluster_count": entry.cluster_bitmap.len(),
            "returned_count": returned_count,
            "sort": sort_order.as_str(),
            "records": records,
        });
        if u64::try_from(returned_count).unwrap_or(u64::MAX) < entry.seq_bitmap.len() {
            out["truncated"] = json!(true);
        }
        Ok(out)
    }

    /// Tool 1: `pvault_filter_metadata`
    pub(crate) fn tool_filter_metadata(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: FilterMetadataParams = serde_json::from_value(args.clone())?;
        let sort_chain = params.resolved_sort_chain()?;
        let export_spec = params.export_spec()?;
        let mask = params.projection_mask();

        let resolved = self.resolve_vault_targets(params.vault.as_deref())?;
        let has_handle_vault = FilterExpr::parse_opt(params.where_clause.as_deref())
            .ok()
            .and_then(|e| self.find_handle_vault_in_expr(&e))
            .is_some();
        if resolved.targets.len() > 1 && !has_handle_vault {
            return Self::filter_metadata_federated(
                &resolved.target_label,
                &resolved.targets,
                &params,
                export_spec.is_some(),
                sort_chain,
            );
        }

        let (concrete_vname, svc) = self.resolve_smart_primary_vault(
            params.vault.as_deref(),
            None,
            params.where_clause.as_deref(),
        )?;
        let concrete_vault_opt = Some(concrete_vname.as_str());
        let (mut spec, bare_handle_id) = self.resolve_where_spec(
            params.where_clause.as_deref(),
            svc.reader(),
            concrete_vault_opt,
        )?;
        if params.explain {
            let explain_spec = spec.with_page(Self::explain_page_for_mcp_params(
                &params,
                export_spec.is_some(),
                sort_chain,
            ));
            let plan = svc.explain_filter_metadata(
                &explain_spec,
                concrete_vault_opt,
                params.where_clause.as_deref(),
            );
            return Ok(compact_explain_plan_to_budget(&plan, 3_600));
        }

        if params.prosite_scan_mode.is_some()
            && let Some((motif_raw, rest_expr)) = extract_standalone_prosite_query(&spec.expr)
        {
            return self.filter_metadata_prosite_fast_path(
                &svc,
                concrete_vault_opt,
                motif_raw,
                rest_expr,
                &params,
            );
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
            .with_projection(mask.to_record_projection_chain(sort_chain));
        spec = spec.with_page(page);

        let entry = if let Some(existing_hid) = bare_handle_id
            && let Some(existing_entry) = self
                .handles
                .get_for_vault(existing_hid, svc.reader(), concrete_vault_opt)
                .ok()
                .cloned()
        {
            existing_entry
        } else {
            let bitmap = svc.filter_metadata(&spec)?;
            self.store_handle_for_vault(svc.reader(), concrete_vault_opt, bitmap)
        };

        if let Some(ref exp) = export_spec {
            return self.export_filter_bitmap_records(
                &svc,
                &entry,
                &entry.seq_bitmap,
                sort_chain,
                exp,
            );
        }

        let report = svc.build_filter_report_from_bitmap_with_cluster_count(
            entry.seq_bitmap.clone(),
            ClusterCountSource::Precomputed(entry.cluster_bitmap.len()),
            page,
        )?;

        Ok(format_filter_metadata_response(
            svc.reader(),
            &entry,
            &report.summary,
            &spec.expr,
            mask,
        ))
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
        truncate_string_list(&mut fused.passes.pass1_cluster, 4);
        truncate_string_list(&mut fused.passes.pass2_seq_dir, 4);
        truncate_string_list(&mut fused.passes.pass3a_motifs_and_terminal, 4);
        truncate_string_list(&mut fused.passes.pass3b_p3d, 4);
        truncate_string_list(&mut fused.passes.deferred_post_1d, 4);
        truncate_string_list(&mut fused.passes.deferred_cold_desc, 4);
        fused.passes.pass0_tier0.truncate(4);
        fused.passes.pass2_3a_biophys_1d.truncate(4);
        for item in &mut fused.passes.pass0_tier0 {
            truncate_utf8_preview(&mut item.expr, 80);
        }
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
