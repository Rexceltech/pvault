//! Domain Tool Implementations for `McpServer<S>` (`pvault_mcp::tools`).
//!
//! All 11 MCP tools delegate core query, difference-array cluster inspection, metadata filtering,
//! multi-cluster MSA synthesis, local `NeRF` 3D segment geometry, construct violation scanning,
//! co-evolutionary epistasis, and phylogenetic subclade slicing to [`VaultService<S>`] while keeping
//! stateful `ResultSetStore` handle registration in the MCP session layer.

mod msa_construct;
mod search_lookup;
mod structure_3d;

use crate::McpServer;
use crate::protocol::{FilterMetadataParams, VaultOverviewParams};
use pvault_core::types::{ClusterId, SeqId};
use pvault_query::dsl::{BiophysicsEvalMode, FilterExpr, FilterPageRequest};
use pvault_query::reader::{ClusterSelector, MsaSubsamplingMode};
use pvault_query::service::MetadataFilterSpec;
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde_json::{Value, json};
use std::io::{BufWriter, Write};
use std::path::Path;

pub(super) fn is_pvault_lookup_record<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    rec: &pvault_query::service::SequenceLookupRecordDto,
) -> bool {
    rec.cluster_id > 0
        || rec.is_centroid
        || SeqId::new(rec.seq_id).is_some_and(|sid| {
            reader.seq_entry(sid).is_some()
                && reader
                    .metadata()
                    .get_accession(sid)
                    .is_ok_and(|a| a == rec.accession)
        })
}

pub(super) fn parse_subsampling_mode(raw: Option<&str>) -> MsaSubsamplingMode {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return MsaSubsamplingMode::TopIdentity;
    };
    MsaSubsamplingMode::parse_spec(s, 128).unwrap_or(MsaSubsamplingMode::TopIdentity)
}

impl<S: VaultStorage> McpServer<S> {
    /// Tool 0: `pvault_vault_overview`
    pub(crate) fn tool_vault_overview(&self, args: &Value) -> anyhow::Result<Value> {
        let params: VaultOverviewParams = serde_json::from_value(args.clone())?;
        let svc = self.service_for_vault(params.vault.as_deref())?;
        let dto = svc.vault_overview();
        Ok(serde_json::to_value(dto)?)
    }

    pub(super) fn resolve_where_spec(
        &self,
        where_clause: Option<&str>,
        biophysics_mode: BiophysicsEvalMode,
        reader: &pvault_storage::reader::VaultReader<S>,
        concrete_vault_opt: Option<&str>,
    ) -> anyhow::Result<(
        MetadataFilterSpec,
        Option<crate::handle_store::ResultSetHandleId>,
    )> {
        let expr = FilterExpr::parse_opt(where_clause)?;
        if expr.is_all() {
            return Ok((
                MetadataFilterSpec::new(FilterExpr::All).with_biophysics_mode(biophysics_mode),
                None,
            ));
        }
        let bare_handle = match &expr {
            FilterExpr::Handle(raw) => raw.parse::<crate::handle_store::ResultSetHandleId>().ok(),
            _ => None,
        };
        let resolved = expr.resolve_handles(&mut |raw_handle| {
            let entry = self
                .handles
                .get_by_str_for_vault(raw_handle, reader, concrete_vault_opt)?
                .ok_or_else(|| anyhow::anyhow!("Unknown ResultSetHandleId: {raw_handle}"))?;
            Ok(entry.seq_bitmap.clone())
        })?;
        Ok((
            MetadataFilterSpec::new(resolved).with_biophysics_mode(biophysics_mode),
            bare_handle,
        ))
    }

    pub(super) fn resolve_optional_where_bitmap(
        &self,
        where_clause: Option<&str>,
        biophysics_mode: BiophysicsEvalMode,
        svc: &pvault_query::service::VaultService<S>,
        concrete_vault_opt: Option<&str>,
    ) -> anyhow::Result<Option<RoaringBitmap>> {
        let (spec, _) = self.resolve_where_spec(
            where_clause,
            biophysics_mode,
            svc.reader(),
            concrete_vault_opt,
        )?;
        svc.resolve_candidate_bitmap(&spec)
    }

    pub(super) fn resolve_mcp_cluster_ids(
        &self,
        svc: &pvault_query::service::VaultService<S>,
        target_vault_name: Option<&str>,
        target: &str,
    ) -> anyhow::Result<Vec<ClusterId>> {
        let reader = svc.reader();
        if let Some(entry) = self
            .handles
            .get_by_str_for_vault(target, reader, target_vault_name)?
        {
            let cids: Vec<ClusterId> = entry
                .cluster_bitmap
                .iter()
                .filter_map(ClusterId::new)
                .collect();
            if cids.is_empty() {
                anyhow::bail!("Handle {target} has no matched clusters");
            }
            Ok(cids)
        } else if let Ok(raw_c) = target.trim_start_matches("cluster_").parse::<u32>() {
            let cid = ClusterId::new(raw_c).ok_or_else(|| anyhow::anyhow!("Invalid cluster_id"))?;
            Ok(vec![reader.resolve_cluster(ClusterSelector::ById(cid))?])
        } else {
            Ok(vec![
                reader.resolve_cluster(ClusterSelector::ByFamily(target))?,
            ])
        }
    }

    pub(super) fn write_or_sink_artifact(
        &self,
        output_path: Option<&str>,
        bytes: Vec<u8>,
    ) -> anyhow::Result<(Option<String>, Option<String>)> {
        if let Some(path_str) = output_path.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(parent) = Path::new(path_str).parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let file = std::fs::File::create(path_str)?;
            let mut out_writer = BufWriter::with_capacity(256 * 1024, file);
            out_writer.write_all(&bytes)?;
            out_writer.flush()?;
            Ok((Some(path_str.to_string()), None))
        } else if let Some(ref sink) = self.artifact_sink {
            let url = sink(bytes);
            Ok((None, Some(url)))
        } else {
            anyhow::bail!("output_path is required when no remote HTTP artifact sink is attached")
        }
    }

    pub(super) fn resolve_cluster_selector(
        cluster_id: Option<u32>,
        family_name: Option<&str>,
    ) -> anyhow::Result<ClusterSelector<'_>> {
        if let Some(cid) = cluster_id {
            let id = ClusterId::new(cid).ok_or_else(|| anyhow::anyhow!("Invalid cluster_id"))?;
            Ok(ClusterSelector::ById(id))
        } else if let Some(fam) = family_name.filter(|s| !s.trim().is_empty()) {
            Ok(ClusterSelector::ByFamily(fam))
        } else {
            anyhow::bail!("Either cluster_id or family_name must be provided")
        }
    }

    /// Tool 1: `pvault_filter_metadata`
    pub(crate) fn tool_filter_metadata(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: FilterMetadataParams = serde_json::from_value(args.clone())?;
        let (concrete_vname, svc) = self.resolve_primary_vault(params.vault.as_deref())?;
        let concrete_vault_opt = Some(concrete_vname.as_str());
        let (mut spec, bare_handle_id) = self.resolve_where_spec(
            params.where_clause.as_deref(),
            params.biophysics_mode,
            svc.reader(),
            concrete_vault_opt,
        )?;

        let page_limit = params.limit.map_or(0, |l| l.min(6));
        let page = FilterPageRequest::new_interactive(params.offset, Some(page_limit));
        spec = spec.with_page(page);

        // Zero-recomputation paging when `where` is a bare `@h_xxxx` handle reference
        if let Some(existing_hid) = bare_handle_id
            && let Some(entry) = self
                .handles
                .get_for_vault(existing_hid, svc.reader(), concrete_vault_opt)
                .ok()
                .cloned()
        {
            let report = svc.build_filter_report_from_bitmap(entry.seq_bitmap.clone(), page)?;
            return Ok(json!({
                "handle_id": entry.handle_id,
                "vault": entry.vault_name,
                "matched_seq_count": entry.seq_bitmap.len(),
                "matched_cluster_count": entry.cluster_bitmap.len(),
                "offset": report.summary.offset,
                "limit": report.summary.limit,
                "has_more": report.summary.has_more,
                "length_bucket_histogram": report.summary.length_bucket_histogram,
                "top_tax_ids": report.summary.top_tax_ids,
                "records": report.summary.records,
            }));
        }

        let report = svc.filter_metadata_with_summary(&spec)?;
        let entry = self.store_handle_for_vault(svc.reader(), concrete_vault_opt, report.bitmap);

        Ok(json!({
            "handle_id": entry.handle_id,
            "vault": entry.vault_name,
            "matched_seq_count": entry.seq_bitmap.len(),
            "matched_cluster_count": entry.cluster_bitmap.len(),
            "offset": report.summary.offset,
            "limit": report.summary.limit,
            "has_more": report.summary.has_more,
            "length_bucket_histogram": report.summary.length_bucket_histogram,
            "top_tax_ids": report.summary.top_tax_ids,
            "records": report.summary.records,
        }))
    }
}

#[cfg(test)]
mod tests {
    use crate::MAX_MCP_RESPONSE_BYTES;
    use crate::protocol::list_tools_payload;
    use std::collections::BTreeSet;

    const EXPECTED_TOOL_SCHEMAS: &[(&str, &[&str])] = &[
        ("pvault_vault_overview", &["vault"]),
        (
            "pvault_filter_metadata",
            &["vault", "where", "biophysics_mode", "offset", "limit"],
        ),
        (
            "pvault_lookup_accession",
            &["vault", "query", "mode", "limit"],
        ),
        (
            "pvault_search_motif_or_homologs",
            &[
                "vault",
                "pattern_or_query_seq",
                "mode",
                "where",
                "biophysics_mode",
                "min_pct_id",
                "min_cov",
                "max_e_value",
                "comp_bias",
                "scoring_mode",
                "prosite_scan_mode",
                "two_pass",
            ],
        ),
        (
            "pvault_inspect_cluster",
            &["vault", "cluster_id", "family_name"],
        ),
        (
            "pvault_measure_3d_geometry",
            &[
                "vault",
                "seq_id",
                "accession",
                "residue_pairs",
                "export_pdb",
                "output_pdb_path",
            ],
        ),
        (
            "pvault_materialize_msa",
            &[
                "vault",
                "handle_id_or_cluster_id",
                "output_path",
                "max_sequences",
                "min_pct_id",
                "min_cov",
                "where",
                "biophysics_mode",
                "col_start",
                "col_len",
                "query_seq",
                "header_format",
                "subsampling",
                "sdp_rules",
            ],
        ),
        (
            "pvault_synthesize_multimer_msa",
            &[
                "vault",
                "fasta_query",
                "output_path",
                "mode",
                "pairing_strategy",
                "max_sequences",
                "subsampling",
            ],
        ),
        (
            "pvault_evaluate_construct_violations",
            &[
                "vault",
                "cluster_id",
                "family_name",
                "construct_seq",
                "where",
                "biophysics_mode",
            ],
        ),
        (
            "pvault_compute_epistatic_rescue",
            &[
                "vault",
                "cluster_id",
                "family_name",
                "construct_seq",
                "where",
                "biophysics_mode",
                "max_active_cols",
                "top_k",
            ],
        ),
        (
            "pvault_slice_phylogenetic_subclade",
            &[
                "vault",
                "cluster_id",
                "family_name",
                "node_id",
                "algorithm",
                "asr_model",
                "sdp_rules",
                "where",
                "biophysics_mode",
                "max_leaves",
            ],
        ),
    ];

    #[test]
    fn test_tools_list_schema_completeness_and_frame_budget() {
        let payload = list_tools_payload();
        let serialized_len = serde_json::to_string(&payload).map_or(0, |s| s.len());
        assert!(
            serialized_len > 0 && serialized_len + 64 < MAX_MCP_RESPONSE_BYTES,
            "tools/list serialized length ({serialized_len}) must fit comfortably inside MAX_MCP_RESPONSE_BYTES ({MAX_MCP_RESPONSE_BYTES})"
        );

        let Some(tools) = payload["tools"].as_array() else {
            panic!("tools array missing");
        };
        assert_eq!(tools.len(), 11);

        for (tool_name, expected_keys) in EXPECTED_TOOL_SCHEMAS {
            let Some(tool) = tools
                .iter()
                .find(|t| t["name"].as_str() == Some(*tool_name))
            else {
                panic!("Missing tool {tool_name}");
            };
            let Some(props) = tool["inputSchema"]["properties"].as_object() else {
                panic!("Missing inputSchema.properties on {tool_name}");
            };
            assert!(
                props.contains_key("vault"),
                "Tool {tool_name} must expose 'vault' in inputSchema.properties"
            );
            let actual_set: BTreeSet<&str> = props.keys().map(String::as_str).collect();
            let expected_set: BTreeSet<&str> = expected_keys.iter().copied().collect();
            assert_eq!(
                actual_set, expected_set,
                "Schema key mismatch on tool {tool_name}"
            );
        }
    }
}
