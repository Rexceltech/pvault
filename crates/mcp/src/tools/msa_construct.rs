//! Monomer/Multimer MSA Materialization and Unified Canonical Construct Audit MCP Tools.

use super::construct_wire::{
    AuditSpillPointers, AuditSummaryReason, ConstructAuditWirePayload, MAX_MCP_DNA_INLINE_BYTES,
    MAX_MCP_EVIDENCE_INLINE_BYTES, McpAuditInlineResponse, McpAuditInlineTrimConfig,
    apply_default_mcp_inline_trim, build_executive_summary_under_budget,
    compact_dna_edits_for_inline_budget, compact_dna_report_for_inline_budget,
    compact_mass_spec_report_for_inline_budget, compact_subcellular_localization_for_inline_budget,
    maybe_register_audit_handle, report_has_evidence_terms, serialize_normalized_audit_json,
    strip_evidence_terms_for_inline_budget, strip_exact_mass_for_inline_budget,
    write_atomic_audit_report_file,
};
use crate::McpServer;
use crate::compaction::{MAX_MCP_CONSTRUCT_AUDIT_BYTES, wrap_lossless_tool_call_response};
use crate::protocol::{
    EvaluateConstructParams, MaterializeMsaParams, McpHeaderFormat, MsaSynthesisRequest,
    deserialize_mcp_params,
};
use pvault_audit::{ConstructAuditQuery, ConstructAuditReportDto, VaultAuditExt};
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{CentroidColSpan0, ClusterId, PercentageRange, QueryColSpan0, Residue};
use pvault_query::colabfold::{ClonePruneCeiling, ColabFoldSearchMode, ParalogPairingStrategy};
use pvault_query::reader::{
    ClusterFacetFilter, ClusterSelector, ColumnConstraint, LookupQuery, MAX_DMS_WINDOW_COLS,
    MsaExportQuery, MsaHeaderFormat, MsaProjectionMode, MsaSubsamplingMode, VaultExportExt,
};
use pvault_query::service::{
    AuditRequestSelector, CrossClusterMsaOptions, CrossClusterMsaOutcome, CrossClusterQueryContext,
    CrossClusterUnionAnchorSpec, LookupEnrichment, QueryFrameMsaFilter, VaultService,
    parse_audit_request_selector,
};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde_json::{Value, json};
use std::num::NonZeroU32;
use std::time::Instant;

const DEFAULT_MCP_MSA_MAX_SEQUENCES: usize = 128;

struct MsaMaterializeContext<'a, S: VaultStorage> {
    svc: &'a VaultService<S>,
    params: &'a MaterializeMsaParams,
    query_residues: &'a [Residue],
    col_start: Option<u16>,
    col_count: Option<u16>,
    header_format: McpHeaderFormat,
    sdp_constraints: &'a [ColumnConstraint],
    subsampling: MsaSubsamplingMode,
    where_bm: Option<&'a RoaringBitmap>,
    where_cov_expr: Option<&'a pvault_query::dsl::FilterExpr>,
    start: Instant,
}

struct CrossClusterHandleMsaInput<'a, S: VaultStorage> {
    svc: &'a VaultService<S>,
    output_path: Option<&'a str>,
    effective_seq_bm: &'a RoaringBitmap,
    prov: Option<&'a crate::handle_store::HandleQueryProvenance>,
    raw_max: usize,
    subsampling: MsaSubsamplingMode,
    clone_prune_ceiling: ClonePruneCeiling,
    sdp_constraints: &'a [ColumnConstraint],
    query_filter: QueryFrameMsaFilter,
    where_cov_expr: Option<&'a pvault_query::dsl::FilterExpr>,
    where_references_centroid_similarity: bool,
    start: Instant,
}

struct EvaluateTargetSpec<'a> {
    params: &'a EvaluateConstructParams,
    selector: &'a AuditRequestSelector,
    fasta_or_seq: &'a str,
    /// Translated protein sequence hint for multi-vault Syncmer routing when `dna_input_mode != Off`
    /// (`INV-DNA-PRE-RESIDUE-STAGE-3`).
    translated_seq_hint: Option<String>,
    chain_count: usize,
    has_suite_req: bool,
}

struct ResolvedEvaluateTarget<S: VaultStorage> {
    vault_name: String,
    svc: VaultService<S>,
    cluster_pin: pvault_audit::ClusterPin,
}

#[derive(Copy, Clone)]
struct AuditDeliverySpec<'a> {
    resolved_cid: Option<u32>,
    explicit_output_path: Option<&'a str>,
    requested_detail: pvault_audit::AuditDetailLevel,
    trim_cfg: McpAuditInlineTrimConfig,
    req_id: &'a Value,
}

struct ClusterOrHandleMsaSpec<'a> {
    target: &'a str,
    col_start: Option<u16>,
    col_count: Option<u16>,
    query_residues: &'a [Residue],
    header_format: McpHeaderFormat,
    sdp_constraints: &'a [pvault_query::reader::ColumnConstraint],
}

const MAX_INLINE_A3M_PREVIEW_BYTES: usize = 4_096;

impl<S: VaultStorage> McpServer<S> {
    fn finalize_monomer_a3m_payload(
        &mut self,
        output_path: Option<&str>,
        a3m_bytes: Vec<u8>,
        mut payload: serde_json::Map<String, Value>,
    ) -> anyhow::Result<Value> {
        let total_bytes = a3m_bytes.len();
        let artifact_uri = self.register_text_artifact(
            "a3m",
            "text/plain",
            String::from_utf8_lossy(&a3m_bytes).into_owned(),
        );
        let has_output_path = output_path.map(str::trim).is_some_and(|s| !s.is_empty());
        if has_output_path {
            let (out_path, download) = self
                .write_or_sink_artifact(output_path, a3m_bytes)?
                .into_parts();
            payload.insert("output_path".to_owned(), json!(out_path));
            super::stamp_sunk_artifact_fields(&mut payload, download.as_ref());
            if let Some(uri) = artifact_uri {
                payload.insert("artifact_uri".to_owned(), json!(uri));
            }
            payload.insert("total_bytes".to_owned(), json!(total_bytes));
            return Ok(Value::Object(payload));
        }

        let (a3m_preview, preview_truncated) =
            Self::truncate_utf8_preview(&a3m_bytes, MAX_INLINE_A3M_PREVIEW_BYTES);
        let (out_path, download) = if self.is_remote_http_transport() {
            self.write_or_sink_artifact(None, a3m_bytes)?.into_parts()
        } else {
            (None, None)
        };
        payload.insert("output_path".to_owned(), json!(out_path));
        super::stamp_sunk_artifact_fields(&mut payload, download.as_ref());
        if let Some(uri) = artifact_uri {
            payload.insert("artifact_uri".to_owned(), json!(uri));
        }
        payload.insert("a3m_preview".to_owned(), json!(a3m_preview));
        payload.insert("preview_truncated".to_owned(), json!(preview_truncated));
        payload.insert("total_bytes".to_owned(), json!(total_bytes));
        Ok(Value::Object(payload))
    }

    fn materialize_colabfold_multimer(
        &mut self,
        params: &MaterializeMsaParams,
        fasta_query: &str,
        cf_mode: ColabFoldSearchMode,
        pairing: ParalogPairingStrategy,
        start: Instant,
    ) -> anyhow::Result<Value> {
        let query_filter = params.resolve_query_frame_filter()?;
        anyhow::ensure!(
            !query_filter.is_active(),
            "min_query_pct_id / min_query_cov are only supported on query-anchored @h_xxxx handle MSAs (not ColabFold FASTA synthesis)"
        );
        let svc = self.service_for_vault(params.vault.as_deref())?;
        let raw_max = params
            .max_sequences
            .unwrap_or(DEFAULT_MCP_MSA_MAX_SEQUENCES);
        let (subsampling, clone_prune_ceiling) =
            params.resolve_subsampling_and_clone_prune(raw_max)?;
        let max_seqs =
            NonZeroU32::new(u32::try_from(raw_max).unwrap_or(128)).unwrap_or(NonZeroU32::MIN);

        let bundle = svc.synthesize_colabfold_with_subsampling_and_clone_prune(
            fasta_query,
            cf_mode,
            max_seqs,
            pairing,
            subsampling,
            clone_prune_ceiling,
        )?;
        let tar_gz = bundle.tarball_gz.to_vec();
        let archive_bytes = tar_gz.len();
        let paired_bytes = bundle.pair_a3m.as_ref().map_or(0, Vec::len);
        let artifact_uri = bundle
            .pair_a3m
            .as_deref()
            .filter(|b| !b.is_empty())
            .or_else(|| (!bundle.uniref_a3m.is_empty()).then_some(bundle.uniref_a3m.as_slice()))
            .and_then(|raw| std::str::from_utf8(raw).ok())
            .and_then(|txt| {
                self.register_text_artifact("colabfold_a3m", "text/plain", txt.to_owned())
            });
        let template_lines = bundle
            .pdb70_m8
            .split(|&b| b == b'\n')
            .count()
            .saturating_sub(1);
        let template_cif_count = bundle.template_cifs.len();
        let (out_path, download) = self
            .write_or_sink_artifact(params.output_path.as_deref(), tar_gz)?
            .into_parts();

        let mut out = json!({
            "output_path": out_path,
            "chain_count": bundle.num_chains,
            "paired_bytes": paired_bytes,
            "template_hits": template_lines,
            "template_cif_count": template_cif_count,
            "archive_bytes": archive_bytes,
            "msa_qc": bundle.msa_qc,
            "elapsed_ms": start.elapsed().as_secs_f64() * 1000.0,
        });
        if let Some(obj) = out.as_object_mut() {
            super::stamp_sunk_artifact_fields(obj, download.as_ref());
        }
        if let Some(uri) = artifact_uri {
            out["artifact_uri"] = json!(uri);
        }
        Ok(out)
    }

    /// Tool 6: `pvault_materialize_msa`
    /// Supports polymorphic `target` across single-cluster/query-anchored `@h_xxxx` `.a3m` export
    /// (`@h_xxxx` handle, `cluster_id`, or family) and `ColabFold`/`AlphaFold2` paired+unpaired
    /// `.a3m.tar.gz` synthesis (FASTA / `:` chains / AA sequence) with optional `max_id` (`50..=100`,
    /// default `90`; `100` disables identity pruning).
    pub(crate) fn tool_materialize_msa(&mut self, args: &Value) -> anyhow::Result<Value> {
        let start = Instant::now();
        let params: MaterializeMsaParams = deserialize_mcp_params("pvault_materialize_msa", args)?;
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
                col_start,
                col_count,
                query_residues,
                header_format,
                sdp_constraints,
            } => self.materialize_cluster_or_handle_msa(
                &params,
                &ClusterOrHandleMsaSpec {
                    target: &target,
                    col_start,
                    col_count,
                    query_residues: &query_residues,
                    header_format,
                    sdp_constraints: &sdp_constraints,
                },
                start,
            ),
        }
    }

    fn materialize_handle_target_msa(
        &mut self,
        params: &MaterializeMsaParams,
        spec: &ClusterOrHandleMsaSpec<'_>,
        query_filter: QueryFrameMsaFilter,
        start: Instant,
    ) -> anyhow::Result<Value> {
        let target_trimmed = spec.target.trim();
        let raw_max = params
            .max_sequences
            .unwrap_or(DEFAULT_MCP_MSA_MAX_SEQUENCES);
        let (subsampling, clone_prune_ceiling) =
            params.resolve_subsampling_and_clone_prune(raw_max)?;
        let parsed_where =
            pvault_query::dsl::FilterExpr::parse_opt(params.where_clause.as_deref()).ok();
        let where_references_centroid_similarity = parsed_where
            .as_ref()
            .is_some_and(pvault_query::dsl::FilterExpr::references_centroid_similarity);
        let where_cov_expr = parsed_where
            .as_ref()
            .filter(|e| pvault_query::reader::export::filter_expr_references_cov(e));
        let resolved = self.resolve_handle_target_for_vault(
            params.vault.as_deref(),
            target_trimmed,
            params.where_clause.as_deref(),
        )?;
        if let Some(prov) = resolved.query_provenance {
            return self.materialize_query_anchored_handle_msa(&CrossClusterHandleMsaInput {
                svc: &resolved.svc,
                output_path: params.output_path.as_deref(),
                effective_seq_bm: &resolved.effective_seq_bitmap,
                prov: Some(&prov),
                raw_max,
                subsampling,
                clone_prune_ceiling,
                sdp_constraints: spec.sdp_constraints,
                query_filter,
                where_cov_expr,
                where_references_centroid_similarity,
                start,
            });
        }
        anyhow::ensure!(
            !query_filter.is_active(),
            "min_query_pct_id / min_query_cov require a query-anchored @h_xxxx handle from pvault_search_homologs; for centroid-anchored single-cluster exports use where='pct_id >= ... AND cov >= ...' instead"
        );
        if resolved.effective_cluster_bitmap.len() > 1 {
            return self.materialize_query_anchored_handle_msa(&CrossClusterHandleMsaInput {
                svc: &resolved.svc,
                output_path: params.output_path.as_deref(),
                effective_seq_bm: &resolved.effective_seq_bitmap,
                prov: None,
                raw_max,
                subsampling,
                clone_prune_ceiling,
                sdp_constraints: spec.sdp_constraints,
                query_filter,
                where_cov_expr,
                where_references_centroid_similarity,
                start,
            });
        }
        let cluster_id = resolved
            .effective_cluster_bitmap
            .iter()
            .next()
            .and_then(ClusterId::new)
            .ok_or_else(|| anyhow::anyhow!("Handle {target_trimmed} has no valid cluster_id"))?;
        let ctx = MsaMaterializeContext {
            svc: &resolved.svc,
            params,
            query_residues: spec.query_residues,
            col_start: spec.col_start,
            col_count: spec.col_count,
            header_format: spec.header_format,
            sdp_constraints: spec.sdp_constraints,
            subsampling,
            where_bm: Some(&resolved.effective_seq_bitmap),
            where_cov_expr,
            start,
        };
        self.materialize_single_cluster_msa(&ctx, cluster_id)
    }

    fn materialize_cluster_or_handle_msa(
        &mut self,
        params: &MaterializeMsaParams,
        spec: &ClusterOrHandleMsaSpec<'_>,
        start: Instant,
    ) -> anyhow::Result<Value> {
        let target_trimmed = spec.target.trim();
        let query_filter = params.resolve_query_frame_filter()?;

        // Closed handle-dispatch precedence (`INV-E59-CROSS-CLUSTER-BOUNDS-4`):
        if crate::handle_store::ResultSetHandleId::looks_like_handle_token(target_trimmed) {
            return self.materialize_handle_target_msa(params, spec, query_filter, start);
        }
        let raw_max = params
            .max_sequences
            .unwrap_or(DEFAULT_MCP_MSA_MAX_SEQUENCES);
        let (subsampling, _clone_prune_ceiling) =
            params.resolve_subsampling_and_clone_prune(raw_max)?;

        anyhow::ensure!(
            !query_filter.is_active(),
            "min_query_pct_id / min_query_cov require a query-anchored @h_xxxx handle from pvault_search_homologs; for centroid-anchored single-cluster exports use where='pct_id >= ... AND cov >= ...' instead"
        );
        let family_hint = target_trimmed
            .trim_start_matches("cluster_")
            .parse::<u32>()
            .is_err()
            .then_some(target_trimmed);
        let (concrete_vname, svc) = self.resolve_smart_primary_vault(
            params.vault.as_deref(),
            family_hint,
            params.where_clause.as_deref(),
        )?;
        let cluster_id = if let Ok(raw_c) =
            target_trimmed.trim_start_matches("cluster_").parse::<u32>()
        {
            let cid = ClusterId::new(raw_c).ok_or_else(|| anyhow::anyhow!("Invalid cluster_id"))?;
            svc.reader().resolve_cluster(ClusterSelector::ById(cid))?
        } else {
            svc.reader()
                .resolve_cluster(ClusterSelector::ByFamily(target_trimmed))?
        };
        let parsed_where =
            pvault_query::dsl::FilterExpr::parse_opt(params.where_clause.as_deref()).ok();
        let where_cov_expr = parsed_where
            .as_ref()
            .filter(|e| pvault_query::reader::export::filter_expr_references_cov(e));
        let where_bm = self.resolve_optional_where_bitmap(
            params.where_clause.as_deref(),
            &svc,
            Some(concrete_vname.as_str()),
        )?;

        let ctx = MsaMaterializeContext {
            svc: &svc,
            params,
            query_residues: spec.query_residues,
            col_start: spec.col_start,
            col_count: spec.col_count,
            header_format: spec.header_format,
            sdp_constraints: spec.sdp_constraints,
            subsampling,
            where_bm: where_bm.as_ref(),
            where_cov_expr,
            start,
        };

        self.materialize_single_cluster_msa(&ctx, cluster_id)
    }

    fn build_cross_cluster_msa_payload_map(
        outcome: &CrossClusterMsaOutcome,
        input: &CrossClusterHandleMsaInput<'_, S>,
    ) -> anyhow::Result<serde_json::Map<String, Value>> {
        let mut payload = serde_json::Map::new();
        payload.insert(
            "alignment_basis".to_owned(),
            json!(outcome.alignment_basis.as_str()),
        );
        if let Some(anchor_cid) = outcome.anchor_cluster_id {
            payload.insert("anchor_cluster_id".to_owned(), json!(anchor_cid));
        }
        payload.insert(
            "anchor_origin".to_owned(),
            json!(outcome.anchor_origin.as_str()),
        );
        payload.insert("cluster_count".to_owned(), json!(outcome.cluster_count));
        if outcome.clusters_evaluated < outcome.cluster_count {
            payload.insert(
                "clusters_evaluated".to_owned(),
                json!(outcome.clusters_evaluated),
            );
        }
        if !outcome.cluster_alignments.is_empty() {
            payload.insert(
                "cluster_alignments".to_owned(),
                serde_json::to_value(&outcome.cluster_alignments)?,
            );
        }
        if let Some(ref abstained) = outcome.abstained_clusters {
            payload.insert(
                "abstained_clusters".to_owned(),
                serde_json::to_value(abstained)?,
            );
        }
        payload.insert("sequences_written".to_owned(), json!(outcome.slab.len()));
        payload.insert(
            "candidate_seq_count".to_owned(),
            json!(outcome.candidate_seq_count),
        );
        if input.query_filter.is_active() || outcome.query_filter_dropped_count > 0 {
            payload.insert(
                "query_filter_dropped_count".to_owned(),
                json!(outcome.query_filter_dropped_count),
            );
        }
        if !input.query_filter.is_active() && input.where_references_centroid_similarity {
            payload.insert(
                "hint".to_owned(),
                json!("WHERE pct_id/cov filters members relative to each cluster centroid, not the query sequence. Pass min_query_pct_id and/or min_query_cov (0..=100) to filter in the originating query frame."),
            );
        }
        payload.insert("query_columns".to_owned(), json!(outcome.query_len));
        payload.insert(
            "elapsed_ms".to_owned(),
            json!(input.start.elapsed().as_secs_f64() * 1000.0),
        );
        Ok(payload)
    }

    fn materialize_query_anchored_handle_msa(
        &mut self,
        input: &CrossClusterHandleMsaInput<'_, S>,
    ) -> anyhow::Result<Value> {
        let max_seqs = NonZeroU32::new(u32::try_from(input.raw_max.max(1)).unwrap_or(128))
            .unwrap_or(NonZeroU32::MIN);
        let msa_opts = CrossClusterMsaOptions {
            max_sequences: max_seqs,
            subsampling: input.subsampling,
            clone_prune_ceiling: input.clone_prune_ceiling,
            header_format: MsaHeaderFormat::Accession,
            sdp_constraints: input.sdp_constraints,
            min_query_pct_id: input
                .query_filter
                .min_query_pct_id
                .map(pvault_core::types::Percentage::get),
            min_query_cov: input
                .query_filter
                .min_query_cov
                .map(pvault_core::types::Percentage::get),
        };
        let mut outcome = if let Some(prov) = input.prov {
            let cached_hits = prov.to_transitive_hits();
            let anchor_3d_owned = prov.build_anchor_3d();
            let anchor_3d = anchor_3d_owned
                .as_ref()
                .map(crate::handle_store::ProvenanceAnchor3d::as_anchor_3d);
            let ctx = CrossClusterQueryContext::provenance_query(
                &prov.query_residues,
                prov.query_label(),
                &cached_hits,
                Some(input.effective_seq_bm),
                anchor_3d,
            );
            input.svc.materialize_cross_cluster_msa_with_cov_reverify(
                &ctx,
                &msa_opts,
                input.where_cov_expr,
            )?
        } else {
            input.svc.materialize_union_msa_with_cov_reverify(
                &CrossClusterUnionAnchorSpec {
                    candidate_seqs: input.effective_seq_bm,
                    explicit_anchor: None,
                },
                &msa_opts,
                input.where_cov_expr,
            )?
        };
        Self::truncate_cross_cluster_telemetry_for_mcp(
            &mut outcome.cluster_alignments,
            &mut outcome.abstained_clusters,
        );
        let buf = pvault_query::reader::format_exported_a3m_slab_bytes(&outcome.slab, None);
        let payload = Self::build_cross_cluster_msa_payload_map(&outcome, input)?;
        self.finalize_monomer_a3m_payload(input.output_path, buf, payload)
    }

    fn resolve_single_cluster_projection_mode(
        col_start: Option<u16>,
        col_count: Option<u16>,
        centroid_len: u16,
        query_residues: &[Residue],
    ) -> anyhow::Result<MsaProjectionMode<'_>> {
        let raw_cols = match (col_start, col_count) {
            (Some(s), Some(l)) => {
                if l == 0 {
                    anyhow::bail!("col_count must be > 0");
                }
                if s == u16::MAX {
                    anyhow::bail!("col_start out of bounds");
                }
                Some((s, l.min(u16::MAX - s)))
            }
            (Some(s), None) => {
                let rem = centroid_len.saturating_sub(s);
                if rem == 0 || s == u16::MAX {
                    anyhow::bail!("col_start out of centroid bounds");
                }
                Some((s, rem.min(u16::MAX - s)))
            }
            (None, Some(l)) => {
                if l == 0 {
                    anyhow::bail!("col_count must be > 0");
                }
                Some((0, l))
            }
            (None, None) => None,
        };
        if query_residues.is_empty() {
            let cols = match raw_cols {
                Some((s, l)) => Some(
                    CentroidColSpan0::from_raw(s, l)
                        .ok_or_else(|| anyhow::anyhow!("Invalid centroid column window"))?,
                ),
                None => None,
            };
            Ok(MsaProjectionMode::CentroidAnchored { cols })
        } else {
            let cols = match raw_cols {
                Some((s, l)) => Some(
                    QueryColSpan0::from_raw(s, l)
                        .ok_or_else(|| anyhow::anyhow!("Invalid query column window"))?,
                ),
                None => None,
            };
            Ok(MsaProjectionMode::QueryProjected {
                query: query_residues,
                cols,
            })
        }
    }

    fn materialize_single_cluster_msa(
        &mut self,
        ctx: &MsaMaterializeContext<'_, S>,
        cluster_id: ClusterId,
    ) -> anyhow::Result<Value> {
        let reader = ctx.svc.reader();
        let meta = reader
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("Cluster {} not found", cluster_id.get()))?;
        let mode = Self::resolve_single_cluster_projection_mode(
            ctx.col_start,
            ctx.col_count,
            meta.centroid_len,
            ctx.query_residues,
        )?;
        let max_rows = u32::try_from(
            ctx.params
                .max_sequences
                .unwrap_or(DEFAULT_MCP_MSA_MAX_SEQUENCES),
        )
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
                pct_id: PercentageRange::ALL,
                coverage: PercentageRange::ALL,
                candidate_seqs: ctx.where_bm,
                ..Default::default()
            },
            prosite_pattern: None,
            sdp_constraints: ctx.sdp_constraints,
            max_rows,
            header_format,
        };

        let (slab, drop_stats) = reader
            .export_cluster_a3m_subsampled_slab_with_stats_and_cov_filter(
                &export_query,
                ctx.subsampling,
                ctx.where_cov_expr,
            )?;
        let buf = pvault_query::reader::format_exported_a3m_slab_bytes(&slab, None);

        let mut payload = serde_json::Map::new();
        payload.insert("cluster_id".to_owned(), json!(cluster_id.get()));
        payload.insert("sequences_written".to_owned(), json!(slab.len()));
        payload.insert(
            "cluster_member_count".to_owned(),
            json!(drop_stats.cluster_member_count),
        );
        payload.insert("dropped_count".to_owned(), json!(drop_stats.dropped_count));
        if let Some(reason) = drop_stats.drop_reason {
            payload.insert("drop_reason".to_owned(), json!(reason));
        }
        payload.insert("centroid_columns".to_owned(), json!(meta.centroid_len));
        payload.insert(
            "elapsed_ms".to_owned(),
            json!(ctx.start.elapsed().as_secs_f64() * 1000.0),
        );
        self.finalize_monomer_a3m_payload(ctx.params.output_path.as_deref(), buf, payload)
    }

    /// Tool 7: `pvault_evaluate_construct` (defaulting `req_id` to `1` for direct Rust callers).
    #[cfg(test)]
    pub(crate) fn tool_evaluate_construct(&mut self, args: &Value) -> anyhow::Result<Value> {
        self.tool_evaluate_construct_for_id(args, &json!(1))
    }

    /// Tool 7: `pvault_evaluate_construct` (unwrapped JSON payload for `call_tool` / tests).
    pub(crate) fn tool_evaluate_construct_for_id(
        &mut self,
        args: &Value,
        req_id: &Value,
    ) -> anyhow::Result<Value> {
        self.tool_evaluate_construct_wire_for_id(args, req_id)
            .map(ConstructAuditWirePayload::into_value)
    }

    fn resolve_optional_mcp_parent<'a>(
        &self,
        raw_parent: Option<&'a str>,
    ) -> anyhow::Result<(Option<std::borrow::Cow<'a, str>>, Option<String>)> {
        let Some(raw_p) = raw_parent
            .map(pvault_core::epistasis::trim_bom_and_whitespace)
            .filter(|s| !s.is_empty())
        else {
            return Ok((None, None));
        };
        let (text, ch) = self.resolve_mcp_structure_input(raw_p, "parent")?;
        Ok((Some(text), ch))
    }

    /// Tool 7: `pvault_evaluate_construct`
    /// Delegates monomer, multimer, *de novo*, batch-leaderboard, and windowed-DMS construct
    /// evaluation directly to [`VaultService::audit_construct`], returning the trimmed inline report
    /// when `<= 8,192 B` (`INV-MCP-AUDIT-8K-COMPACT-3`) or spilling the full untouched JSON
    /// (`report_path` / `download_url` + session-scoped `@a_xxxx` drill-down handle) alongside a
    /// `<= 6,144 B` Executive Summary when `> 8,192 B` or `detail == "summary"`.
    pub(crate) fn tool_evaluate_construct_wire_for_id(
        &mut self,
        args: &Value,
        req_id: &Value,
    ) -> anyhow::Result<ConstructAuditWirePayload> {
        let params: EvaluateConstructParams =
            deserialize_mcp_params("pvault_evaluate_construct", args)?;
        let explicit_output_path = params
            .output_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let (cid_opt, fam_opt) = params.resolve_cluster()?;
        let selector = parse_audit_request_selector(cid_opt, fam_opt)?;
        let intent = params.resolve_intent()?;
        let host = params.resolve_host()?;
        let mass_spec = params.resolve_mass_spec_query()?;
        let dna_input_mode = params.resolve_dna_input_mode();
        let transl_table = pvault_core::dna::DnaTranslTable::from_requested_host(host);
        let validated_batch_seqs = params.validate_construct_seqs()?;
        let validated_mutations = params.validate_mutations()?;
        let (resolved_parent_cow, parent_chain_suffix) =
            self.resolve_optional_mcp_parent(params.parent.as_deref())?;
        let parent_opt = resolved_parent_cow.as_deref();
        let raw_seq_preview = params
            .sequence
            .as_deref()
            .map_or("", pvault_core::epistasis::trim_bom_and_whitespace);
        validate_mcp_stage0_request(
            raw_seq_preview,
            parent_opt,
            validated_mutations,
            validated_batch_seqs,
            params.emit_dna,
        )?;
        let (fasta_or_seq, parsed_chains_opt) =
            params.resolve_sequence_with_dna(dna_input_mode, transl_table)?;
        let include_epistasis = params.resolve_include_epistasis(fasta_or_seq);
        let (chain_count, translated_seq_hint) =
            extract_parsed_chain_hint(parsed_chains_opt.as_ref());
        let has_batch = validated_batch_seqs.is_some() || validated_mutations.is_some();
        let has_dms = params.scan_mutagenesis_span.is_some();

        let target = self.resolve_evaluate_construct_target(&EvaluateTargetSpec {
            params: &params,
            selector: &selector,
            fasta_or_seq,
            translated_seq_hint,
            chain_count,
            has_suite_req: has_batch || has_dms,
        })?;

        let dms_top_k = (explicit_output_path.is_some() && has_dms)
            .then_some(usize::from(MAX_DMS_WINDOW_COLS) * 19);
        let audit_query = ConstructAuditQuery {
            fasta_or_seq,
            vault_name: Some(target.vault_name.as_str()),
            cluster_selector: target
                .cluster_pin
                .user_explicit_id()
                .map(ClusterSelector::ById),
            parent: parent_opt,
            parent_chain: parent_chain_suffix.as_deref(),
            staged_structure_resolver: self.staged_structure_resolver.as_deref(),
            candidate_seqs: None,
            intent,
            host,
            pairing_strategy: ParalogPairingStrategy::BestIdentity,
            pass_mode: HomologSearchPassMode::TwoPassAdaptive,
            max_active_cols: pvault_audit::ConstructAuditDefaults::MAX_ACTIVE_COLS,
            top_k: pvault_core::epistasis::DEFAULT_DMS_TOP_K,
            dms_top_k,
            include_epistasis,
            detail: pvault_audit::AuditDetailLevel::Standard,
            include_curves: false,
            batch_construct_seqs: validated_batch_seqs,
            mutations: validated_mutations,
            dms_span: params
                .scan_mutagenesis_span
                .map(pvault_core::types::MutagenesisSpanInput::span),
            dna_input_mode,
            emit_dna: pvault_audit::DnaEmitMode::from_bool(params.emit_dna),
            avoid_enzymes: None,
            mass_spec,
        };
        let report = run_resolved_construct_audit(&target, &audit_query, parsed_chains_opt)?;
        let resolved_cid = report.resolved_top_level_cluster_id(target.cluster_pin.cluster_id());
        self.finalize_evaluate_construct_delivery(
            report,
            AuditDeliverySpec {
                resolved_cid,
                explicit_output_path,
                requested_detail: pvault_audit::AuditDetailLevel::Standard,
                trim_cfg: McpAuditInlineTrimConfig {
                    explicit_include_epistasis: params.include_epistasis == Some(true),
                    compact_batch_or_dms_parent: has_batch || has_dms,
                },
                req_id,
            },
        )
    }

    fn classify_inline_wire_payload(
        val: Value,
        has_dna: bool,
        has_evidence_terms: bool,
    ) -> ConstructAuditWirePayload {
        if has_dna {
            ConstructAuditWirePayload::InlineDnaBounded(val)
        } else if has_evidence_terms {
            ConstructAuditWirePayload::InlineEvidenceTrimmed(val)
        } else {
            ConstructAuditWirePayload::Inline(val)
        }
    }

    /// Probes the `<= 8,192 B` MCP inline budget on the trimmed inline buffer without mutating
    /// `AuditReportStore` unless the placeholder probe fits (`INV-MCP-AUDIT-8K-COMPACT-3`).
    fn try_deliver_trimmed_inline(
        &mut self,
        canonical_report: &ConstructAuditReportDto,
        canonical_raw: &std::sync::Arc<str>,
        mcp_inline_resp: &mut McpAuditInlineResponse,
        stripped_parent_details: bool,
        spec: &AuditDeliverySpec<'_>,
    ) -> anyhow::Result<Option<ConstructAuditWirePayload>> {
        if spec.requested_detail == pvault_audit::AuditDetailLevel::Summary {
            return Ok(None);
        }
        let has_dna = mcp_inline_resp.report.dna.is_some();
        let has_evidence = report_has_evidence_terms(&mcp_inline_resp.report);
        let has_spilled_dms_spectrum = canonical_report
            .dms_window
            .as_ref()
            .is_some_and(|d| d.all_single_mutants.len() > d.top_single_mutants.len());
        let needs_handle_for_lossless_drilldown = stripped_parent_details
            || (has_spilled_dms_spectrum && self.audit_handle_policy.permits_handles());
        if !needs_handle_for_lossless_drilldown {
            let (inline_val, _) = serialize_normalized_audit_json(mcp_inline_resp)?;
            if wrap_lossless_tool_call_response(
                spec.req_id.clone(),
                inline_val.clone(),
                MAX_MCP_CONSTRUCT_AUDIT_BYTES,
            )?
            .is_some()
            {
                return Ok(Some(Self::classify_inline_wire_payload(
                    inline_val,
                    has_dna,
                    has_evidence,
                )));
            }
            return Ok(None);
        }

        // Batch/DMS parent sub-objects were stripped: NEVER emit without a lossless recovery
        // handle + populated-only drill_down URIs, and NEVER insert into AuditReportStore unless
        // the handle+drill_down placeholder fits <= 8 KiB (`INV-LANE-A-6`).
        let Some(placeholder) = self.audit_handle_policy.placeholder_handle() else {
            return Ok(None);
        };
        mcp_inline_resp.set_report_handle_with_drilldown(Some(placeholder), canonical_report);
        let (probe_val, _) = serialize_normalized_audit_json(mcp_inline_resp)?;
        let fits_with_handle = wrap_lossless_tool_call_response(
            spec.req_id.clone(),
            probe_val,
            MAX_MCP_CONSTRUCT_AUDIT_BYTES,
        )?
        .is_some();
        if !fits_with_handle {
            mcp_inline_resp.set_report_handle_with_drilldown(None, canonical_report);
            return Ok(None);
        }
        let Some(real_handle) = maybe_register_audit_handle(
            self.audit_handle_policy,
            &mut self.audit_handles,
            canonical_report,
            spec.resolved_cid,
            std::sync::Arc::clone(canonical_raw),
        ) else {
            mcp_inline_resp.set_report_handle_with_drilldown(None, canonical_report);
            return Ok(None);
        };
        mcp_inline_resp.set_report_handle_with_drilldown(Some(real_handle), canonical_report);
        let (final_val, _) = serialize_normalized_audit_json(mcp_inline_resp)?;
        if wrap_lossless_tool_call_response(
            spec.req_id.clone(),
            final_val.clone(),
            MAX_MCP_CONSTRUCT_AUDIT_BYTES,
        )?
        .is_some()
        {
            return Ok(Some(Self::classify_inline_wire_payload(
                final_val,
                has_dna,
                has_evidence,
            )));
        }
        mcp_inline_resp.set_report_handle_with_drilldown(None, canonical_report);
        Ok(None)
    }

    fn finalize_evaluate_construct_delivery(
        &mut self,
        report: pvault_audit::ConstructAuditReportDto,
        spec: AuditDeliverySpec<'_>,
    ) -> anyhow::Result<ConstructAuditWirePayload> {
        // Two-Buffer Lossless Invariant (`INV-MCP-AUDIT-8K-COMPACT-3`):
        // Buffer 1 (`canonical_resp` -> `canonical_raw`) is 100% untrimmed for explicit output_path,
        // spill artifacts, and `@a_*` drill-down views.
        let mut canonical_resp = McpAuditInlineResponse {
            cluster_id: spec.resolved_cid,
            report_handle: None,
            report_path: None,
            download: None,
            report_bytes: None,
            drill_down: std::collections::BTreeMap::new(),
            report,
        };
        let (_, canonical_json_str) = serialize_normalized_audit_json(&canonical_resp)?;
        let report_bytes = canonical_json_str.len();
        let canonical_raw: std::sync::Arc<str> = std::sync::Arc::from(canonical_json_str);

        // On local `stdio`, always write explicit `output_path` atomically with full canonical JSON.
        let mut pre_written_path: Option<String> = None;
        if let Some(out_path) = spec.explicit_output_path {
            let written = write_atomic_audit_report_file(Some(out_path), canonical_raw.as_bytes())?;
            canonical_resp.report_path = Some(written.clone());
            canonical_resp.report_bytes = Some(report_bytes);
            pre_written_path = Some(written);
        }

        // Buffer 2 (`mcp_inline_resp`) receives default MCP inline trimming without touching Buffer 1.
        let mut mcp_inline_resp = canonical_resp.clone();
        let stripped_parent_details =
            apply_default_mcp_inline_trim(&mut mcp_inline_resp.report, spec.trim_cfg);
        let has_dna = mcp_inline_resp.report.dna.is_some();

        if let Some(inline_payload) = self.try_deliver_trimmed_inline(
            &canonical_resp.report,
            &canonical_raw,
            &mut mcp_inline_resp,
            stripped_parent_details,
            &spec,
        )? {
            return Ok(inline_payload);
        }

        let reason = if spec.requested_detail == pvault_audit::AuditDetailLevel::Summary {
            AuditSummaryReason::RequestedSummary
        } else {
            AuditSummaryReason::PayloadExceededBudget
        };
        let (report_path, download) = if self.is_remote_http_transport() {
            let (_, receipt) = self
                .write_or_sink_artifact(None, canonical_raw.as_bytes().to_vec())?
                .into_parts();
            (None, receipt)
        } else if let Some(existing) = pre_written_path {
            (Some(existing), None)
        } else {
            let written = write_atomic_audit_report_file(None, canonical_raw.as_bytes())?;
            (Some(written), None)
        };
        let report_handle = maybe_register_audit_handle(
            self.audit_handle_policy,
            &mut self.audit_handles,
            &canonical_resp.report,
            spec.resolved_cid,
            canonical_raw,
        );
        let spill = AuditSpillPointers {
            report_handle,
            report_path,
            download,
            report_bytes,
        };
        if spec.requested_detail != pvault_audit::AuditDetailLevel::Summary
            && let Some(compacted_payload) = try_stage1_and_stage2_inline_compaction(
                &mcp_inline_resp,
                &canonical_resp.report,
                &spill,
                has_dna,
                spec.req_id,
            )?
        {
            return Ok(compacted_payload);
        }
        let summary_val = build_executive_summary_under_budget(
            &canonical_resp.report,
            spec.resolved_cid,
            reason,
            spill,
            spec.req_id,
        )?;
        Ok(ConstructAuditWirePayload::ExecutiveSummary(summary_val))
    }

    fn resolve_explicit_selector_target(
        &self,
        params: &EvaluateConstructParams,
        cluster_id: Option<u32>,
        family_name: Option<&str>,
        seq_hint: Option<&str>,
    ) -> anyhow::Result<ResolvedEvaluateTarget<S>> {
        let (vault_name, svc, resolved_cid) = self.resolve_construct_vault_and_cluster(
            params.vault.as_deref(),
            cluster_id,
            family_name,
            seq_hint,
            None,
        )?;
        Ok(ResolvedEvaluateTarget {
            vault_name,
            svc,
            cluster_pin: pvault_audit::ClusterPin::UserExplicit(resolved_cid),
        })
    }

    fn resolve_seq_hint_evaluate_target(
        &self,
        spec: &EvaluateTargetSpec<'_>,
        hint: &str,
    ) -> anyhow::Result<ResolvedEvaluateTarget<S>> {
        let params = spec.params;
        let has_parent = params
            .parent
            .as_deref()
            .map(pvault_core::epistasis::trim_bom_and_whitespace)
            .is_some_and(|s| !s.is_empty());
        let is_explicit_multi_vault_group =
            !Self::is_default_vault_request(params.vault.as_deref())
                && self
                    .resolve_vault_targets(params.vault.as_deref())
                    .is_ok_and(|g| g.len() > 1);
        if is_explicit_multi_vault_group {
            match self.resolve_construct_vault_and_cluster(
                params.vault.as_deref(),
                None,
                None,
                Some(hint),
                None,
            ) {
                Ok((vault_name, svc, cid)) => {
                    return Ok(ResolvedEvaluateTarget {
                        vault_name,
                        svc,
                        cluster_pin: if spec.has_suite_req && !has_parent {
                            pvault_audit::ClusterPin::AutoSeededForSuite(cid)
                        } else {
                            pvault_audit::ClusterPin::None
                        },
                    });
                }
                Err(err) if spec.has_suite_req && spec.fasta_or_seq.is_empty() && !has_parent => {
                    return Err(err);
                }
                Err(_) => {}
            }
        }
        // INV-MCP-DEFAULT-VAULT-SINGLE-PASS-6: Omitted/default or single-vault sequence-only
        // and batch-only calls route directly to the single resolved primary vault in one pass
        // without multi-vault fan-out or duplicate pre-search.
        let (vault_name, svc) =
            self.resolve_smart_primary_vault(params.vault.as_deref(), None, None)?;
        Ok(ResolvedEvaluateTarget {
            vault_name,
            svc,
            cluster_pin: pvault_audit::ClusterPin::None,
        })
    }

    fn find_parent_accession_in_candidates(
        candidates: &[(String, pvault_query::VaultService<S>)],
        accession: &str,
    ) -> Option<ResolvedEvaluateTarget<S>> {
        if candidates.len() <= 1 {
            return None;
        }
        for (vname, svc) in candidates {
            let exact = svc
                .lookup(
                    LookupQuery::ExactAccession(accession),
                    LookupEnrichment::FastSoa,
                )
                .is_ok_and(|v| !v.is_empty());
            if exact {
                return Some(ResolvedEvaluateTarget {
                    vault_name: vname.clone(),
                    svc: svc.clone(),
                    cluster_pin: pvault_audit::ClusterPin::None,
                });
            }
        }
        for (vname, svc) in candidates {
            let stem = svc
                .lookup(
                    LookupQuery::AccessionStem {
                        stem: accession,
                        limit: NonZeroU32::MIN,
                    },
                    LookupEnrichment::FastSoa,
                )
                .is_ok_and(|v| !v.is_empty());
            if stem {
                return Some(ResolvedEvaluateTarget {
                    vault_name: vname.clone(),
                    svc: svc.clone(),
                    cluster_pin: pvault_audit::ClusterPin::None,
                });
            }
        }
        None
    }

    fn resolve_parent_evaluate_target(
        &self,
        spec: &EvaluateTargetSpec<'_>,
        raw_parent: &str,
        fallback_seq_hint: Option<&str>,
    ) -> anyhow::Result<ResolvedEvaluateTarget<S>> {
        let trimmed = pvault_core::epistasis::trim_bom_and_whitespace(raw_parent);
        let is_single_token = matches!(
            pvault_audit::ParentInputKind::classify(trimmed),
            pvault_audit::ParentInputKind::SingleTokenAccession(_)
        );
        if is_single_token {
            let group = self.resolve_vault_targets(spec.params.vault.as_deref())?;
            let candidates: Vec<(String, pvault_query::VaultService<S>)> = if group.len() > 1 {
                group.targets
            } else if Self::is_default_vault_request(spec.params.vault.as_deref()) {
                let (primary_name, primary_svc) =
                    self.resolve_primary_vault(spec.params.vault.as_deref())?;
                let mut cands = vec![(primary_name.clone(), primary_svc)];
                for (name, svc) in self.sorted_named_vault_candidates() {
                    if name != primary_name {
                        cands.push((name, svc));
                    }
                }
                cands
            } else {
                Vec::new()
            };
            if let Some(found) = Self::find_parent_accession_in_candidates(&candidates, trimmed) {
                return Ok(found);
            }
        }
        if let Some(parent_seq_hint) = extract_parent_seq_hint(trimmed) {
            return self.resolve_seq_hint_evaluate_target(spec, &parent_seq_hint);
        }
        if let Some(hint) = fallback_seq_hint {
            return self.resolve_seq_hint_evaluate_target(spec, hint);
        }
        let (vault_name, svc) =
            self.resolve_smart_primary_vault(spec.params.vault.as_deref(), None, None)?;
        Ok(ResolvedEvaluateTarget {
            vault_name,
            svc,
            cluster_pin: pvault_audit::ClusterPin::None,
        })
    }

    fn resolve_evaluate_construct_target(
        &self,
        spec: &EvaluateTargetSpec<'_>,
    ) -> anyhow::Result<ResolvedEvaluateTarget<S>> {
        enum EvaluateConstructTarget<'a> {
            ExplicitCluster(u32),
            ExplicitFamily(&'a str),
            Multichain,
            SequenceHint(&'a str),
            Parent {
                raw_parent: &'a str,
                fallback_seq_hint: Option<&'a str>,
            },
        }

        let params = spec.params;
        let clean_batch_seed = extract_clean_first_batch_seq(params.construct_seqs.as_deref())?;
        let explicit_seq_hint = spec
            .translated_seq_hint
            .as_deref()
            .or_else(|| (!spec.fasta_or_seq.is_empty()).then_some(spec.fasta_or_seq));
        let seq_hint = explicit_seq_hint.or(clean_batch_seed.as_deref());
        let parent_trimmed = params
            .parent
            .as_deref()
            .map(pvault_core::epistasis::trim_bom_and_whitespace)
            .filter(|s| !s.is_empty());
        let parent_seq_hint = seq_hint
            .is_none()
            .then(|| parent_trimmed.and_then(extract_parent_seq_hint))
            .flatten();
        let selector_seq_hint = seq_hint.or(parent_seq_hint.as_deref());

        let target = match spec.selector {
            AuditRequestSelector::ClusterId(cid) => {
                EvaluateConstructTarget::ExplicitCluster(cid.get())
            }
            AuditRequestSelector::FamilyName(fam) => {
                EvaluateConstructTarget::ExplicitFamily(fam.as_str())
            }
            AuditRequestSelector::Auto if spec.chain_count >= 2 => {
                EvaluateConstructTarget::Multichain
            }
            AuditRequestSelector::Auto => match (parent_trimmed, seq_hint) {
                (Some(raw_parent), fallback_seq_hint) => EvaluateConstructTarget::Parent {
                    raw_parent,
                    fallback_seq_hint,
                },
                (None, Some(hint)) => EvaluateConstructTarget::SequenceHint(hint),
                (None, None) => anyhow::bail!(
                    "Must provide sequence, cluster, construct_seqs, or parent (standalone WT audit or with mutations/scan_mutagenesis_span)"
                ),
            },
        };

        match target {
            EvaluateConstructTarget::ExplicitCluster(cid) => {
                self.resolve_explicit_selector_target(params, Some(cid), None, selector_seq_hint)
            }
            EvaluateConstructTarget::ExplicitFamily(fam) => {
                self.resolve_explicit_selector_target(params, None, Some(fam), selector_seq_hint)
            }
            EvaluateConstructTarget::Multichain => {
                let (vault_name, svc) =
                    self.resolve_smart_primary_vault(params.vault.as_deref(), None, None)?;
                Ok(ResolvedEvaluateTarget {
                    vault_name,
                    svc,
                    cluster_pin: pvault_audit::ClusterPin::None,
                })
            }
            EvaluateConstructTarget::SequenceHint(hint) => {
                self.resolve_seq_hint_evaluate_target(spec, hint)
            }
            EvaluateConstructTarget::Parent {
                raw_parent,
                fallback_seq_hint,
            } => self.resolve_parent_evaluate_target(spec, raw_parent, fallback_seq_hint),
        }
    }
}

fn run_resolved_construct_audit<S: VaultStorage>(
    target: &ResolvedEvaluateTarget<S>,
    audit_query: &ConstructAuditQuery<'_>,
    parsed_chains_opt: Option<pvault_audit::TolerantParsedChains>,
) -> anyhow::Result<ConstructAuditReportDto> {
    match parsed_chains_opt {
        Some(parsed) => {
            target
                .svc
                .audit_construct_with_parsed_chains(audit_query, target.cluster_pin, parsed)
        }
        None => target
            .svc
            .audit_construct_with_cluster_pin(audit_query, target.cluster_pin),
    }
}

fn try_stage1_and_stage2_inline_compaction(
    inline_resp: &McpAuditInlineResponse,
    canonical_report: &ConstructAuditReportDto,
    spill: &AuditSpillPointers,
    has_dna: bool,
    req_id: &Value,
) -> anyhow::Result<Option<ConstructAuditWirePayload>> {
    let mut compacted = inline_resp.clone();
    compacted.set_report_handle_with_drilldown(spill.report_handle, canonical_report);
    compacted.report_path.clone_from(&spill.report_path);
    compacted.download.clone_from(&spill.download);
    compacted.report_bytes = Some(spill.report_bytes);

    // Stage-1 (`INV-5.1` / `RM-128` Phase 2B): strip `evidence_terms` FIRST while keeping every
    // issue and calibrated `posterior_probability` intact inline. Full `evidence_terms` stay 100%
    // intact in the spilled report and `pvault://audit/@a_xxxx/issues` drill-down.
    let evidence_stripped = strip_evidence_terms_for_inline_budget(&mut compacted.report) > 0;
    if evidence_stripped {
        let (stage1_val, _) = serialize_normalized_audit_json(&compacted)?;
        if wrap_lossless_tool_call_response(
            req_id.clone(),
            stage1_val.clone(),
            MAX_MCP_EVIDENCE_INLINE_BYTES,
        )?
        .is_some()
        {
            return Ok(Some(if has_dna {
                ConstructAuditWirePayload::InlineDnaBounded(stage1_val)
            } else {
                ConstructAuditWirePayload::InlineEvidenceTrimmed(stage1_val)
            }));
        }
        // Once Stage-1 removes `evidence_terms`, retry the `<= 8,192 B` inline ceiling before
        // degrading to the `<= 6,144 B` `ExecutiveSummary`.
        if !has_dna
            && wrap_lossless_tool_call_response(
                req_id.clone(),
                stage1_val.clone(),
                MAX_MCP_CONSTRUCT_AUDIT_BYTES,
            )?
            .is_some()
        {
            return Ok(Some(ConstructAuditWirePayload::Inline(stage1_val)));
        }
    }

    // Stage-2a (`INV-DNA-MCP-BUDGET-5`, `INV-5.1`): summarize bulky `edits[]` into `edits_summary`
    // FIRST so short high-edit sequences (e.g. Q*60, 183 bp) keep `optimized_dna` inline under 16 KiB.
    // Stage-2b: spill `optimized_dna` + `original_cds_dna` only if Stage-2a still exceeds budget.
    if has_dna {
        let dna_uri = spill
            .report_handle
            .map(|h| format!("pvault://audit/@{h}/dna"));
        if compact_dna_edits_for_inline_budget(&mut compacted.report, dna_uri.clone()) > 0 {
            let (edits_val, _) = serialize_normalized_audit_json(&compacted)?;
            if wrap_lossless_tool_call_response(
                req_id.clone(),
                edits_val.clone(),
                MAX_MCP_DNA_INLINE_BYTES,
            )?
            .is_some()
            {
                return Ok(Some(ConstructAuditWirePayload::InlineDnaBounded(edits_val)));
            }
        }
        compact_dna_report_for_inline_budget(&mut compacted.report, dna_uri);
        let (compact_val, _) = serialize_normalized_audit_json(&compacted)?;
        if wrap_lossless_tool_call_response(
            req_id.clone(),
            compact_val.clone(),
            MAX_MCP_DNA_INLINE_BYTES,
        )?
        .is_some()
        {
            return Ok(Some(ConstructAuditWirePayload::InlineDnaBounded(
                compact_val,
            )));
        }
    }

    // Stage-2m (`INV-MS-MCP-BUDGET-4`, `INV-5.1`): compact bulky mass-spec peptide lists &
    // proteoform matches strictly on Buffer 2 after lossless `canonical_raw` spill, setting
    // `mass_spec_resource_uri` strictly when `spill.report_handle.is_some()`.
    if compacted.report.mass_spec.is_some() {
        let raw_uri = spill
            .report_handle
            .map(|h| format!("pvault://audit/@{h}/raw?offset=0"));
        if compact_mass_spec_report_for_inline_budget(&mut compacted.report, raw_uri) {
            let (ms_val, _) = serialize_normalized_audit_json(&compacted)?;
            if wrap_lossless_tool_call_response(
                req_id.clone(),
                ms_val.clone(),
                MAX_MCP_CONSTRUCT_AUDIT_BYTES,
            )?
            .is_some()
            {
                return Ok(Some(ConstructAuditWirePayload::Inline(ms_val)));
            }
        }
    }

    // Stage-2l (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`, `INV-5.1`): compact full 10-compartment +
    // 4-membrane-association vectors down to compact inline summary (<= 2 top compartments)
    // strictly on Buffer 2 after lossless `canonical_raw` spill (`@<handle>/chain/{id}`).
    if let Some(subloc_payload) =
        try_stage2l_subloc_inline_compaction(&mut compacted, has_dna, evidence_stripped, req_id)?
    {
        return Ok(Some(subloc_payload));
    }

    // Stage-3 (`INV-EXACT-MASS-MCP-BUDGET-2`, `INV-5.1`): strip `chains[].exact_mass` only if
    // Stage-1 and Stage-2a/2b/2l still exceed budget, before degrading to `< 8,192 B` ExecutiveSummary.
    try_stage3_exact_mass_inline_compaction(&mut compacted, has_dna, evidence_stripped, req_id)
}

fn try_stage2l_subloc_inline_compaction(
    compacted: &mut McpAuditInlineResponse,
    has_dna: bool,
    evidence_stripped: bool,
    req_id: &Value,
) -> anyhow::Result<Option<ConstructAuditWirePayload>> {
    if compact_subcellular_localization_for_inline_budget(&mut compacted.report) == 0 {
        return Ok(None);
    }
    let (val, _) = serialize_normalized_audit_json(compacted)?;
    let budget = if has_dna {
        MAX_MCP_DNA_INLINE_BYTES
    } else if evidence_stripped {
        MAX_MCP_EVIDENCE_INLINE_BYTES
    } else {
        MAX_MCP_CONSTRUCT_AUDIT_BYTES
    };
    if wrap_lossless_tool_call_response(req_id.clone(), val.clone(), budget)?.is_some() {
        return Ok(Some(if has_dna {
            ConstructAuditWirePayload::InlineDnaBounded(val)
        } else if evidence_stripped {
            ConstructAuditWirePayload::InlineEvidenceTrimmed(val)
        } else {
            ConstructAuditWirePayload::Inline(val)
        }));
    }
    Ok(None)
}

fn try_stage3_exact_mass_inline_compaction(
    compacted: &mut McpAuditInlineResponse,
    has_dna: bool,
    evidence_stripped: bool,
    req_id: &Value,
) -> anyhow::Result<Option<ConstructAuditWirePayload>> {
    if strip_exact_mass_for_inline_budget(&mut compacted.report) == 0 {
        return Ok(None);
    }
    let (stage3_val, _) = serialize_normalized_audit_json(compacted)?;
    if has_dna {
        if wrap_lossless_tool_call_response(
            req_id.clone(),
            stage3_val.clone(),
            MAX_MCP_DNA_INLINE_BYTES,
        )?
        .is_some()
        {
            return Ok(Some(ConstructAuditWirePayload::InlineDnaBounded(
                stage3_val,
            )));
        }
        return Ok(None);
    }
    if evidence_stripped
        && wrap_lossless_tool_call_response(
            req_id.clone(),
            stage3_val.clone(),
            MAX_MCP_EVIDENCE_INLINE_BYTES,
        )?
        .is_some()
    {
        return Ok(Some(ConstructAuditWirePayload::InlineEvidenceTrimmed(
            stage3_val,
        )));
    }
    if wrap_lossless_tool_call_response(
        req_id.clone(),
        stage3_val.clone(),
        MAX_MCP_CONSTRUCT_AUDIT_BYTES,
    )?
    .is_some()
    {
        return Ok(Some(ConstructAuditWirePayload::Inline(stage3_val)));
    }
    Ok(None)
}

fn extract_clean_first_batch_seq(batch: Option<&[String]>) -> anyhow::Result<Option<String>> {
    let Some(entries) = batch else {
        return Ok(None);
    };
    for (idx, raw) in entries.iter().enumerate() {
        if pvault_audit::is_stage0_invalid_batch_entry(raw.as_str()) {
            continue;
        }
        let (_, residues) =
            pvault_core::epistasis::parse_labeled_construct_sequence_tolerant(raw.as_str(), idx)?;
        if !residues.is_empty() {
            let s: String = residues
                .into_iter()
                .map(|r| char::from(r.to_ascii_upper()))
                .collect();
            return Ok(Some(s));
        }
    }
    Ok(None)
}

fn extract_parent_seq_hint(raw_parent: &str) -> Option<String> {
    if raw_parent.starts_with('>') {
        let mut seq = String::new();
        let mut seen_header = false;
        for line in raw_parent.lines() {
            let t = line.trim();
            if t.starts_with('>') {
                if seen_header {
                    break;
                }
                seen_header = true;
                continue;
            }
            for b in t.bytes() {
                if let Some(res) = Residue::from_ascii(b) {
                    seq.push(char::from(res.to_ascii_upper()));
                }
            }
        }
        return (seq.len() >= 10).then_some(seq);
    }
    let first = raw_parent.split(':').next()?.trim();
    if first.len() >= 10
        && first
            .bytes()
            .all(|b| b.is_ascii_alphabetic() && Residue::from_ascii(b).is_some())
    {
        return Some(first.to_ascii_uppercase());
    }
    None
}

fn validate_mcp_stage0_request(
    raw_seq_preview: &str,
    parent_opt: Option<&str>,
    validated_mutations: Option<&[String]>,
    validated_batch_seqs: Option<&[String]>,
    emit_dna: bool,
) -> anyhow::Result<()> {
    let mut stage0_probe = ConstructAuditQuery::new(raw_seq_preview);
    stage0_probe.parent = parent_opt;
    stage0_probe.mutations = validated_mutations;
    stage0_probe.batch_construct_seqs = validated_batch_seqs;
    stage0_probe.emit_dna = pvault_audit::DnaEmitMode::from_bool(emit_dna);
    pvault_audit::validate_audit_request_stage0(&stage0_probe)
}

fn extract_parsed_chain_hint(
    parsed_chains: Option<&pvault_audit::TolerantParsedChains>,
) -> (usize, Option<String>) {
    parsed_chains.map_or((0, None), |parsed| {
        let hint = (!parsed.dna_translations.is_empty())
            .then(|| {
                parsed
                    .chains
                    .first()
                    .map(|c| c.residues.iter().map(|r| r.to_char()).collect::<String>())
            })
            .flatten();
        (parsed.chains.len(), hint)
    })
}

#[cfg(test)]
mod pass1_batch_tests {
    use super::extract_clean_first_batch_seq;

    #[test]
    fn extract_clean_first_batch_seq_skips_leading_empty_entries() {
        let batch = vec![
            ">empty_first\n".to_owned(),
            ">also_empty\n   \n".to_owned(),
            ">valid_t4l\nMNIFEMLRIDEGLRLKIYKDTEGYYTIGIG\n".to_owned(),
        ];
        let got = extract_clean_first_batch_seq(Some(&batch)).expect("tolerant batch extraction");
        assert_eq!(got.as_deref(), Some("MNIFEMLRIDEGLRLKIYKDTEGYYTIGIG"));

        let all_empty = vec![">e1\n".to_owned(), String::new()];
        let none = extract_clean_first_batch_seq(Some(&all_empty)).expect("all empty ok");
        assert_eq!(none, None);
    }

    #[test]
    fn w1b_mcp_batch_seed_skips_stage0_invalid_and_bom_params() {
        use super::EvaluateConstructParams;

        let batch = vec![
            "empty_first:".to_owned(),
            "prose:hello world protein".to_owned(),
            "acc:P00918".to_owned(),
            "three:Met-Ser-His-His-Trp-Gly".to_owned(),
            "\u{feff}>valid_t4l\nMNIFEMLRIDEGLRLKIYKDTEGYYTIGIG\n".to_owned(),
        ];
        let got = extract_clean_first_batch_seq(Some(&batch)).expect("stage0 filtered batch seed");
        assert_eq!(got.as_deref(), Some("MNIFEMLRIDEGLRLKIYKDTEGYYTIGIG"));

        let bom_only_params = EvaluateConstructParams {
            sequence: Some("\u{feff}  \u{feff}".to_owned()),
            ..EvaluateConstructParams::default()
        };
        assert_eq!(
            bom_only_params
                .resolve_sequence_with_dna(
                    pvault_core::dna::DnaInputMode::Off,
                    pvault_core::dna::DnaTranslTable::Standard1,
                )
                .expect("BOM-only treated as omitted")
                .0,
            ""
        );

        let bom_batch_params = EvaluateConstructParams {
            construct_seqs: Some(vec!["\u{feff}  ".to_owned()]),
            ..EvaluateConstructParams::default()
        };
        assert!(
            bom_batch_params.validate_construct_seqs().is_err(),
            "BOM-only batch item must be rejected as empty"
        );

        let plain_seq = "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIG";
        let no_parent_params = EvaluateConstructParams::default();
        let bom_parent_params = EvaluateConstructParams {
            parent: Some("\u{feff}  \u{feff}".to_owned()),
            ..EvaluateConstructParams::default()
        };
        assert_eq!(
            bom_parent_params.resolve_include_epistasis(plain_seq),
            no_parent_params.resolve_include_epistasis(plain_seq),
            "BOM-only parent must not escalate include_epistasis via has_explicit_parent"
        );
    }

    fn make_stage_test_conflict(
        idx: usize,
        msg_pad: usize,
        with_evidence: bool,
    ) -> pvault_audit::AuditConflictDto {
        use pvault_audit::{AuditConflictCode, AuditConflictDto};
        use pvault_core::biophysics::{CalibratedDiagnosticEvidence, DiagnosticEvidenceTermDto};

        let conflict = AuditConflictDto::for_chain(
            1,
            Vec::new(),
            AuditConflictCode::TmInCytosolic,
            format!("TM helix #{idx} detected: {}", "m".repeat(msg_pad)),
        );
        if with_evidence {
            conflict.with_calibrated_evidence(CalibratedDiagnosticEvidence {
                posterior_probability: Some(0.94),
                evidence_terms: vec![
                    DiagnosticEvidenceTermDto {
                        source: "hessa_dg_app".to_owned(),
                        delta_log_odds: 3.1,
                        detail: format!("Hydrophobic core score #{idx}: {}", "e".repeat(90)),
                    },
                    DiagnosticEvidenceTermDto {
                        source: "prior".to_owned(),
                        delta_log_odds: -0.4,
                        detail: "Empirical TM helix prior".to_owned(),
                    },
                ],
            })
        } else {
            conflict
        }
    }

    fn make_stage_test_inline(
        conflicts: Vec<pvault_audit::AuditConflictDto>,
        dna: Option<pvault_audit::ConstructDnaReportDto>,
    ) -> super::McpAuditInlineResponse {
        let mut report = super::ConstructAuditReportDto {
            detected_conflicts: conflicts.len(),
            conflicts,
            dna,
            ..super::ConstructAuditReportDto::default()
        };
        report.vault = Some("sprot2503".to_owned());
        super::McpAuditInlineResponse {
            cluster_id: Some(7),
            report_handle: None,
            report_path: None,
            download: None,
            report_bytes: None,
            drill_down: std::collections::BTreeMap::new(),
            report,
        }
    }

    #[test]
    fn stage1_non_dna_report_fits_8k_inline_after_stripping_evidence_terms() {
        use super::{
            AuditSpillPointers, ConstructAuditWirePayload, MAX_MCP_EVIDENCE_INLINE_BYTES,
            try_stage1_and_stage2_inline_compaction,
        };
        use crate::compaction::wrap_lossless_tool_call_response;
        use crate::handle_store::AuditReportHandleId;
        use serde_json::json;

        // 12 conflicts with 2 evidence terms each (> 8 KiB untouched, <= 8 KiB once Stage-1 strips
        // evidence_terms while preserving posterior_probability inline).
        let conflicts: Vec<_> = (0..12)
            .map(|idx| make_stage_test_conflict(idx, 120, true))
            .collect();
        let inline = make_stage_test_inline(conflicts, None);
        let handle = AuditReportHandleId::new(1).expect("valid handle");
        let spill = AuditSpillPointers {
            report_handle: Some(handle),
            report_path: Some("/tmp/example/audit-8k.json".to_owned()),
            download: None,
            report_bytes: 12_000,
        };

        let compacted = try_stage1_and_stage2_inline_compaction(
            &inline,
            &inline.report,
            &spill,
            false,
            &json!(11),
        )
        .expect("compaction ok");
        let Some(ConstructAuditWirePayload::InlineEvidenceTrimmed(val)) = compacted else {
            panic!("expected Stage-1 InlineEvidenceTrimmed under 8 KiB budget");
        };
        assert_eq!(
            val["drill_down"]["findings"],
            json!("pvault://audit/@a_0001/findings?offset=0")
        );
        assert_eq!(
            val["drill_down"]["raw"],
            json!("pvault://audit/@a_0001/raw?offset=0")
        );

        let frame =
            wrap_lossless_tool_call_response(json!(11), val.clone(), MAX_MCP_EVIDENCE_INLINE_BYTES)
                .expect("wrap 8k")
                .expect("non-DNA Stage-1 stripped report must fit <= 8,192 B");
        assert!(frame.len() <= MAX_MCP_EVIDENCE_INLINE_BYTES);
        let arr = val["conflicts"].as_array().expect("conflicts array");
        assert_eq!(arr.len(), 12);
        for c in arr {
            assert_eq!(c["posterior_probability"], json!(0.94));
            assert!(c.get("evidence_terms").is_none());
        }
    }

    #[test]
    fn stage1_chains_into_stage2_dna_compaction_preserving_posterior_under_8k() {
        use super::{
            AuditSpillPointers, ConstructAuditWirePayload, MAX_MCP_DNA_INLINE_BYTES,
            try_stage1_and_stage2_inline_compaction,
        };
        use crate::compaction::wrap_lossless_tool_call_response;
        use crate::handle_store::AuditReportHandleId;
        use pvault_audit::{ChainDnaReportDto, ConstructDnaReportDto};
        use pvault_core::dna::{
            DnaInputMode, DnaOptimizeConfig, DnaOptimizeInput, optimize_coding_dna,
        };
        use pvault_core::types::Residue;
        use serde_json::json;

        let conflicts: Vec<_> = (0..6)
            .map(|idx| make_stage_test_conflict(idx, 40, true))
            .collect();
        let protein: Vec<Residue> = b"MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAI"
            .iter()
            .map(|&b| Residue::from_ascii(b).expect("valid residue"))
            .collect();
        let mut opt = optimize_coding_dna(&DnaOptimizeInput {
            protein_residues: &protein,
            original_cds_dna: None,
            wt_protein_residues: None,
            config: DnaOptimizeConfig {
                include_stop_codon: true,
                ..DnaOptimizeConfig::default()
            },
        })
        .expect("optimize dna");
        opt.optimized_dna = Some("ATG".repeat(6_000));
        let dna = ConstructDnaReportDto {
            input_mode: DnaInputMode::Off,
            dna_resource_uri: None,
            chains: vec![ChainDnaReportDto {
                chain_id: 1,
                header: "DNA_CHAIN_1".to_owned(),
                translation: None,
                optimization: Some(opt),
                skipped_reason: None,
            }],
        };
        let inline = make_stage_test_inline(conflicts, Some(dna));
        let handle = AuditReportHandleId::new(2).expect("valid handle");
        let spill = AuditSpillPointers {
            report_handle: Some(handle),
            report_path: Some("/tmp/example/audit-dna.json".to_owned()),
            download: None,
            report_bytes: 24_000,
        };

        let compacted = try_stage1_and_stage2_inline_compaction(
            &inline,
            &inline.report,
            &spill,
            true,
            &json!(12),
        )
        .expect("compaction ok");
        let Some(ConstructAuditWirePayload::InlineDnaBounded(val)) = compacted else {
            panic!("expected Stage-1 + Stage-2 InlineDnaBounded");
        };
        assert_eq!(
            val["drill_down"]["dna"],
            json!("pvault://audit/@a_0002/dna")
        );
        let frame =
            wrap_lossless_tool_call_response(json!(12), val.clone(), MAX_MCP_DNA_INLINE_BYTES)
                .expect("wrap 8k")
                .expect("Stage-1 + Stage-2 DNA report must fit <= 8,192 B");
        assert!(frame.len() <= MAX_MCP_DNA_INLINE_BYTES);
        assert_eq!(
            val["dna"]["dna_resource_uri"],
            json!("pvault://audit/@a_0002/dna")
        );
        assert_eq!(
            val["dna"]["chains"][0]["optimization"]["dna_spilled"],
            json!(true)
        );
        assert!(
            val["dna"]["chains"][0]["optimization"]
                .get("optimized_dna")
                .is_none()
        );
        let arr = val["conflicts"].as_array().expect("conflicts");
        assert_eq!(arr.len(), 6);
        for c in arr {
            assert_eq!(c["posterior_probability"], json!(0.94));
            assert!(c.get("evidence_terms").is_none());
        }
    }

    #[test]
    fn stage1_with_handle_policy_disabled_omits_report_handle_and_uris() {
        use super::{
            AuditSpillPointers, ConstructAuditWirePayload, MAX_MCP_EVIDENCE_INLINE_BYTES,
            try_stage1_and_stage2_inline_compaction,
        };
        use crate::compaction::wrap_lossless_tool_call_response;
        use serde_json::json;

        let conflicts: Vec<_> = (0..12)
            .map(|idx| make_stage_test_conflict(idx, 40, true))
            .collect();
        let inline = make_stage_test_inline(conflicts, None);
        // `AuditHandlePolicy::Disabled` produces `report_handle: None`.
        let spill = AuditSpillPointers {
            report_handle: None,
            report_path: Some("/tmp/example/audit-disabled-handle.json".to_owned()),
            download: None,
            report_bytes: 12_000,
        };

        let compacted = try_stage1_and_stage2_inline_compaction(
            &inline,
            &inline.report,
            &spill,
            false,
            &json!(13),
        )
        .expect("compaction ok");
        let Some(ConstructAuditWirePayload::InlineEvidenceTrimmed(val)) = compacted else {
            panic!("expected InlineEvidenceTrimmed under disabled handle policy");
        };
        let frame =
            wrap_lossless_tool_call_response(json!(13), val.clone(), MAX_MCP_EVIDENCE_INLINE_BYTES)
                .expect("wrap 8k")
                .expect("Stage-1 disabled-handle report must fit <= 8,192 B");
        assert!(frame.len() <= MAX_MCP_EVIDENCE_INLINE_BYTES);
        assert!(val.get("report_handle").is_none());
        assert!(val.get("drill_down").is_none());
        assert!(!frame.contains("pvault://audit/"));
    }
}

#[cfg(test)]
mod msa_purity_tests {
    use crate::McpServer;
    use crate::compaction::MAX_MCP_RESPONSE_BYTES;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::json;
    use std::io::Cursor;

    #[test]
    fn mcp_multimer_msa_emits_msa_qc_within_16k_and_single_cluster_where_cov_rejects_x_inflated()
    -> anyhow::Result<()> {
        let seq_a_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
        let seq_b_str = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRR";
        let x_a_str = format!("{}{}", &seq_a_str[..30], "X".repeat(20)); // 60% canonical cov
        // 84%-ID divergent ortholog (8 mutations) survives default MCP max_id=90 hhfilter!
        let clean_a_str = "MKTAYVAKQRQLSFVKSHYSRQLEEKVGLIEIQAPVLSRVGDGTQDNLSG";
        let clean_b_str = "MDGSGAGSRSGIESLPITFMLPHEKAAKPLDLKLPNLKLRIIAVKILNRR";

        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID FAM_A\n\
             #=GS CENT_A DE TaxID=9606\nCENT_A {seq_a_str}\n\
             #=GS G0KUT3_MCP DE TaxID=3702\nG0KUT3_MCP {x_a_str}\n\
             #=GS CLEAN_A_101 DE TaxID=101\nCLEAN_A_101 {clean_a_str}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID FAM_B\n\
             #=GS CENT_B DE TaxID=9606\nCENT_B {seq_b_str}\n\
             #=GS CLEAN_B_101 DE TaxID=101\nCLEAN_B_101 {clean_b_str}\n//\n"
        );
        let dir = tempfile::tempdir()?;
        let vp = dir.path().join("mcp_msa_purity.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        let mut cluster_idx = 0usize;
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut cl| {
            if cluster_idx == 0 {
                // Simulate pre-fix `.pvault` where X inflated stored cov to 94%!
                assert_eq!(cl.members[1].cov_to_centroid, 60);
                cl.members[1].cov_to_centroid = 94;
            }
            cluster_idx += 1;
            writer.add_cluster(cl)
        })?;
        writer.finish(&vp)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vp)?)?;
        let mut mcp = McpServer::new(reader);

        // 1. Single-cluster `pvault_materialize_msa` with `where="cov >= 80"` rejects G0KUT3_MCP!
        let sc_resp = mcp.tool_materialize_msa(&json!({
            "target": "0",
            "where": "cov >= 80",
            "max_sequences": 10
        }))?;
        let a3m_text = sc_resp["a3m_preview"].as_str().expect("inline a3m_preview");
        assert!(
            !a3m_text.contains("G0KUT3_MCP"),
            "Single-cluster MCP materialize_msa with where='cov >= 80' must reject X-inflated G0KUT3_MCP: {a3m_text}"
        );
        assert!(a3m_text.contains("CLEAN_A_101"));
        assert_eq!(sc_resp["sequences_written"], json!(2));
        assert!(
            sc_resp["drop_reason"]
                .as_str()
                .is_some_and(|r| r.contains("canonical_cov_reverify(-1)")),
            "Expected canonical_cov_reverify(-1) in drop_reason, got {:?}",
            sc_resp["drop_reason"]
        );

        // 2. Multimer `pvault_materialize_msa` emits `"msa_qc"` and stays strictly < 16,384 B (INV-5.1).
        let fasta = format!(">101\n{seq_a_str}\n>102\n{seq_b_str}\n");
        let mm_out = dir.path().join("multimer_bundle.tar.gz");
        let mm_resp = mcp.tool_materialize_msa(&json!({
            "target": fasta,
            "output_path": mm_out.to_string_lossy(),
            "max_sequences": 32
        }))?;
        let mm_json_bytes = serde_json::to_vec(&mm_resp)?;
        assert!(
            mm_json_bytes.len() < MAX_MCP_RESPONSE_BYTES,
            "Multimer MCP response must stay < 16,384 B (INV-5.1), got {}",
            mm_json_bytes.len()
        );
        let qc = mm_resp
            .get("msa_qc")
            .and_then(serde_json::Value::as_object)
            .expect("multimer materialize_msa must include msa_qc object");
        assert_eq!(qc["paired_row_count"], json!(1));
        assert_eq!(qc["paired_unique_per_chain_count"], json!(1));
        assert_eq!(qc["paired_cov_p50"], json!(100));
        assert_eq!(qc["low_cov_count"], json!(0));
        assert!(qc["unpaired_row_counts"].is_array());
        Ok(())
    }
}
