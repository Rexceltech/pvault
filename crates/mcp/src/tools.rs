//! Domain Tool Implementations for `McpServer<S>` (`pvault_mcp::tools`).
//!
//! All 11 MCP tools delegate core query, difference-array cluster inspection, metadata filtering,
//! multi-cluster MSA synthesis, local `NeRF` 3D segment geometry, construct violation scanning,
//! co-evolutionary epistasis, and phylogenetic subclade slicing to [`VaultService<S>`] while keeping
//! stateful `ResultSetStore` handle registration in the MCP session layer.

use crate::McpServer;
use crate::protocol::{
    ComputeEpistaticRescueParams, EvaluateConstructViolationsParams, FilterMetadataParams,
    InspectClusterParams, LookupAccessionParams, MaterializeMsaParams, McpHeaderFormat,
    McpLookupMode, Measure3dGeometryParams, SearchMode, SearchMotifOrHomologsParams,
    SlicePhylogeneticSubcladeParams, SynthesizeMultimerMsaParams, VaultOverviewParams,
};
use pvault_core::search::{
    CompositionBiasMode, EValueThreshold, HomologSearchPassMode, ScoringMode,
};
use pvault_core::types::{
    CentroidPos, ClusterId, ColumnWindow, ConstructDefect, MemberPos, Percentage, PercentageRange,
    Residue, RowWindow, SeqId,
};
use pvault_query::colabfold::{
    ColabFoldSearchMode, MultiClusterMsaQuery, ParalogPairingStrategy, VaultColabFoldExt,
};
use pvault_query::dsl::{BiophysicsEvalMode, FilterExpr, FilterPageRequest};
use pvault_query::reader::{
    AsrSubstitutionModel, ClusterFacetFilter, ClusterSelector, ColumnConstraint,
    HomologSearchParams, LookupQuery, MsaExportQuery, MsaHeaderFormat, MsaProjectionMode,
    MsaSubsamplingMode, PrositeScanMode, TreeAlgorithm, TreeBuildQuery, TreeLeafLimit, TreeNodeId,
    VaultConservationExt, VaultEpistasisExt, VaultExportExt, VaultTreeExt, VaultViewportExt,
    ViewportQuery,
};
use pvault_query::service::{
    DEFAULT_HINGE_AMPLITUDE_RAD, FederatedDedupMode, Geometry3dQuery, MetadataFilterSpec,
    ResidueContactQuery, federated_lookup, federated_resolve_domain_architecture,
};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde_json::{Value, json};
use std::io::{BufWriter, Write};
use std::num::{NonZeroU16, NonZeroU32};
use std::path::Path;
use std::time::Instant;

fn is_pvault_lookup_record<S: VaultStorage>(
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

fn parse_subsampling_mode(raw: Option<&str>) -> MsaSubsamplingMode {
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

    fn resolve_where_spec(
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

    fn resolve_optional_where_bitmap(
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

    /// Tool 2: `pvault_search_motif_or_homologs`
    #[expect(
        clippy::too_many_lines,
        reason = "Dispatches PROSITE motif scan and SWAR homology alignment with Karlin-Altschul statistics"
    )]
    pub(crate) fn tool_search_motif_or_homologs(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: SearchMotifOrHomologsParams = serde_json::from_value(args.clone())?;
        let (concrete_vname, svc) = self.resolve_primary_vault(params.vault.as_deref())?;
        let concrete_vault_opt = Some(concrete_vname.as_str());

        let (filter, _) = self.resolve_where_spec(
            params.where_clause.as_deref(),
            params.biophysics_mode,
            svc.reader(),
            concrete_vault_opt,
        )?;
        let top_limit = NonZeroU32::new(10).unwrap_or(NonZeroU32::MIN);

        let (matched_seqs, top_hits) = match params.mode {
            SearchMode::PrositeMotif => {
                let scan_mode = match params.prosite_scan_mode.as_deref() {
                    Some("deep" | "member_verified") => PrositeScanMode::DeepClusterMembers,
                    _ => PrositeScanMode::CentroidFast,
                };
                let res = svc.search_prosite_with_mode(
                    &params.pattern_or_query_seq,
                    &filter,
                    top_limit,
                    scan_mode,
                )?;
                let hits: Vec<Value> = res
                    .dto
                    .sample_hits
                    .into_iter()
                    .filter_map(|h| {
                        h.cluster_id.map(|cid| {
                            json!({
                                "cluster_id": cid,
                                "seq_id": h.seq_id,
                                "motif_spans": h.motif_spans,
                            })
                        })
                    })
                    .collect();
                (res.matched_bitmap, hits)
            }
            SearchMode::HomologAlign => {
                let min_pct_id = params.min_pct_id.min(100);
                let min_cov = params.min_cov.min(100);
                let max_e_value = params.max_e_value.and_then(EValueThreshold::new);
                let comp_bias = match params.comp_bias.as_deref() {
                    Some("none" | "off" | "disabled") => CompositionBiasMode::Disabled,
                    _ => CompositionBiasMode::LocalSlidingWindow20,
                };
                let scoring_mode = match params.scoring_mode.as_deref() {
                    Some("entropy_weighted" | "catalytic_core") => ScoringMode::EntropyWeightedCore,
                    _ => ScoringMode::StandardBlosum62,
                };
                let pass_mode = HomologSearchPassMode::from_wire_param(
                    params.two_pass,
                    None,
                    HomologSearchPassMode::SinglePassFast,
                );
                let search_params = HomologSearchParams {
                    min_pct_id,
                    min_cov,
                    max_e_value,
                    comp_bias,
                    scoring_mode,
                    pass_mode,
                    candidate_seqs: None,
                };
                let res = svc.search_homologs_with_params(
                    &params.pattern_or_query_seq,
                    &search_params,
                    &filter,
                    top_limit,
                )?;
                let hits: Vec<Value> = res
                    .dto
                    .clusters
                    .into_iter()
                    .map(|c| {
                        json!({
                            "cluster_id": c.cluster_id,
                            "alignment_score": c.alignment_score,
                            "bit_score": c.bit_score,
                            "e_value": c.e_value,
                            "pct_id_to_query": c.pct_id_to_query,
                            "core_pct_id": c.core_pct_id,
                            "cov_query": c.cov_query,
                            "member_count": c.member_count,
                        })
                    })
                    .collect();
                (res.matched_bitmap, hits)
            }
            SearchMode::Structural3Di => {
                let hits_dto =
                    svc.search_3di_by_query_str(&params.pattern_or_query_seq, 0, top_limit)?;
                let mut bm = RoaringBitmap::new();
                for hit in &hits_dto {
                    if let Ok(records) = svc.lookup(LookupQuery::ExactAccession(&hit.accession)) {
                        for rec in &records {
                            if is_pvault_lookup_record(svc.reader(), rec) {
                                bm.insert(rec.seq_id);
                            }
                        }
                    }
                }
                if let Some(scope_bm) = svc.resolve_candidate_bitmap(&filter)? {
                    bm &= &scope_bm;
                }
                let hits: Vec<Value> = hits_dto
                    .into_iter()
                    .map(|h| {
                        json!({
                            "chain_id": h.chain_id,
                            "accession": h.accession,
                            "secondary_accession": h.secondary_accession,
                            "span_len": h.span_len,
                            "mean_plddt": h.mean_plddt,
                            "alignment_score": h.alignment_score,
                            "bit_score": h.bit_score,
                            "e_value": h.e_value,
                            "pct_id_1d": h.pct_id_1d,
                            "pct_id_3di": h.pct_id_3di,
                            "cov_query": h.cov_query,
                            "tm_score": h.tm_score,
                            "lddt": h.lddt,
                        })
                    })
                    .collect();
                (bm, hits)
            }
        };

        let entry = self.store_handle_for_vault(svc.reader(), concrete_vault_opt, matched_seqs);
        Ok(json!({
            "handle_id": entry.handle_id,
            "vault": entry.vault_name,
            "mode": params.mode.as_str(),
            "matched_seq_count": entry.seq_bitmap.len(),
            "matched_cluster_count": entry.cluster_bitmap.len(),
            "top_hits": top_hits,
        }))
    }

    /// Tool 3: `pvault_inspect_cluster`
    /// Uses `VaultService::inspect_cluster` backed by $O(1)$ per-`DeltaOp::Match` difference-array
    /// column profiles.
    pub(crate) fn tool_inspect_cluster(&self, args: &Value) -> anyhow::Result<Value> {
        let params: InspectClusterParams = serde_json::from_value(args.clone())?;
        let svc = self.service_for_vault(params.vault.as_deref())?;
        let selector = if let Some(cid) = params.cluster_id {
            let id = ClusterId::new(cid).ok_or_else(|| anyhow::anyhow!("Invalid cluster_id"))?;
            ClusterSelector::ById(id)
        } else if let Some(ref fam) = params.family_name {
            ClusterSelector::ByFamily(fam)
        } else {
            anyhow::bail!("Either cluster_id or family_name must be provided");
        };

        let mut dto = svc.inspect_cluster(selector, 5)?;
        dto.top_tax_ids.truncate(5);
        Ok(serde_json::to_value(dto)?)
    }

    /// Tool 4: `pvault_measure_3d_geometry`
    /// Uses local anchored `NeRF` segment reconstruction
    /// via `VaultService::measure_3d_geometry` or `measure_3d_by_accession`, returning Kabsch TM-score
    /// and superposition-free Cα lDDT, with optional PDB file export (`output_pdb_path`).
    pub(crate) fn tool_measure_3d_geometry(&self, args: &Value) -> anyhow::Result<Value> {
        let params: Measure3dGeometryParams = serde_json::from_value(args.clone())?;
        let svc = self.service_for_vault(params.vault.as_deref())?;
        let mut contact_pairs = Vec::with_capacity(params.residue_pairs.len().min(16));
        for &[r1, r2] in params.residue_pairs.iter().take(16) {
            let p1 =
                u16::try_from(r1).map_err(|_| anyhow::anyhow!("Residue index {r1} > u16::MAX"))?;
            let p2 =
                u16::try_from(r2).map_err(|_| anyhow::anyhow!("Residue index {r2} > u16::MAX"))?;
            contact_pairs.push(ResidueContactQuery::new(MemberPos(p1), MemberPos(p2)));
        }
        let target = params.resolve_target()?;
        let dto = match target {
            pvault_query::service::Measure3dTarget::BySeqId(seq_id) => {
                let query =
                    Geometry3dQuery::new(seq_id, contact_pairs, DEFAULT_HINGE_AMPLITUDE_RAD);
                svc.measure_3d_geometry(&query)?
            }
            pvault_query::service::Measure3dTarget::ByAccession(ref acc) => {
                svc.measure_3d_by_accession(acc, contact_pairs, DEFAULT_HINGE_AMPLITUDE_RAD)?
            }
        };

        let mut val = serde_json::to_value(&dto)?;
        let wants_pdb = params.export_pdb
            || params
                .output_pdb_path
                .as_deref()
                .is_some_and(|p| !p.trim().is_empty());
        if wants_pdb {
            let pdb_text = match target {
                pvault_query::service::Measure3dTarget::BySeqId(seq_id) => {
                    svc.export_sequence_pdb(seq_id, 0)?
                }
                pvault_query::service::Measure3dTarget::ByAccession(ref acc) => {
                    svc.export_pdb_by_accession(acc, 0)?
                }
            };
            let pdb_len = pdb_text.len();
            let (out_path, download_url) = self
                .write_or_sink_artifact(params.output_pdb_path.as_deref(), pdb_text.into_bytes())?;
            if let Some(ref p) = out_path {
                val["exported_pdb_path"] = json!(p);
                val["pdb_output_path"] = json!(p);
            }
            if let Some(ref url) = download_url {
                val["pdb_download_url"] = json!(url);
            }
            val["exported_pdb_bytes"] = json!(pdb_len);
        }
        Ok(val)
    }

    fn resolve_mcp_cluster_ids(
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

    fn write_or_sink_artifact(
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

    /// Tool 5: `pvault_materialize_msa`
    /// Supports both single-cluster and multi-cluster handle export, `hhfilter`/`afcluster` subsampling,
    /// SDP column constraints (`sdp_rules`), and optional remote `download_url` when `output_path` is omitted.
    #[expect(
        clippy::too_many_lines,
        reason = "Handles both multi-cluster and single-cluster MSA export with subsampling and SDP filtering"
    )]
    pub(crate) fn tool_materialize_msa(&self, args: &Value) -> anyhow::Result<Value> {
        let start = Instant::now();
        let params: MaterializeMsaParams = serde_json::from_value(args.clone())?;
        let (concrete_vname, svc) = self.resolve_primary_vault(params.vault.as_deref())?;
        let reader = svc.reader();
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
            params.biophysics_mode,
            &svc,
            Some(concrete_vname.as_str()),
        )?;

        let query_residues: Vec<Residue> = params
            .query_seq
            .as_deref()
            .map(|q| q.bytes().filter_map(Residue::from_ascii).collect())
            .unwrap_or_default();

        // Multi-cluster handle materialization when > 1 cluster is matched and query_seq is provided
        if cluster_ids.len() > 1 && !query_residues.is_empty() {
            let max_rows = NonZeroU32::new(u32::try_from(params.max_sequences).unwrap_or(1000))
                .unwrap_or(NonZeroU32::MIN);
            let mut mc_query = MultiClusterMsaQuery::new("query", &query_residues);
            mc_query.min_centroid_pct_id = min_pct;
            mc_query.max_clusters =
                NonZeroU16::new(u16::try_from(cluster_ids.len().min(64)).unwrap_or(8))
                    .unwrap_or(NonZeroU16::MIN);
            mc_query.max_total_seqs = max_rows;
            mc_query.subsampling = subsampling;
            mc_query.filter = ClusterFacetFilter {
                tax_ids: &[],
                exclude_tax_ids: &[],
                pct_id: PercentageRange::new(min_pct, Percentage::FULL)
                    .unwrap_or(PercentageRange::ALL),
                coverage: PercentageRange::new(min_cov, Percentage::FULL)
                    .unwrap_or(PercentageRange::ALL),
                candidate_seqs: where_bm.as_ref(),
                ..Default::default()
            };
            let bundle = reader.synthesize_query_msa(&mc_query)?;
            let sequences_written = bundle.member_rows.len() + 1;
            let a3m_bytes = bundle.to_a3m_bytes();
            let (out_path, download_url) =
                self.write_or_sink_artifact(params.output_path.as_deref(), a3m_bytes)?;
            return Ok(json!({
                "output_path": out_path,
                "download_url": download_url,
                "cluster_count": bundle.matched_clusters.len(),
                "sequences_written": sequences_written,
                "centroid_columns": query_residues.len(),
                "elapsed_ms": start.elapsed().as_secs_f64() * 1000.0,
            }));
        }

        let cluster_id = cluster_ids[0];
        let meta = reader
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("Cluster {} not found", cluster_id.get()))?;

        let cols = match (params.col_start, params.col_len) {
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
        let mode = if query_residues.is_empty() {
            MsaProjectionMode::CentroidAnchored
        } else {
            MsaProjectionMode::QueryProjected(&query_residues)
        };
        let max_rows = u32::try_from(params.max_sequences)
            .ok()
            .and_then(NonZeroU32::new);
        let header_format = match params.header_format {
            McpHeaderFormat::SeqId => MsaHeaderFormat::OrdinalSeqId,
            McpHeaderFormat::Accession => MsaHeaderFormat::Accession,
        };

        let sdp_bm: Option<RoaringBitmap> = if let Some(ref rules_str) = params.sdp_rules {
            let constraints = ColumnConstraint::parse_rule_list(rules_str)?;
            Some(svc.filter_cluster_by_column_constraints(
                ClusterSelector::ById(cluster_id),
                where_bm.as_ref(),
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
                pct_id: PercentageRange::new(min_pct, Percentage::FULL)
                    .unwrap_or(PercentageRange::ALL),
                coverage: PercentageRange::new(min_cov, Percentage::FULL)
                    .unwrap_or(PercentageRange::ALL),
                candidate_seqs: where_bm.as_ref(),
                ..Default::default()
            },
            cols,
            max_rows,
            header_format,
        };

        let mut rows = reader.export_cluster_a3m_subsampled(&export_query, subsampling)?;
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
            self.write_or_sink_artifact(params.output_path.as_deref(), buf)?;

        Ok(json!({
            "output_path": out_path,
            "download_url": download_url,
            "cluster_id": cluster_id.get(),
            "sequences_written": rows.len(),
            "centroid_columns": meta.centroid_len,
            "elapsed_ms": start.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    /// Tool 6: `pvault_lookup_accession`
    #[expect(
        clippy::too_many_lines,
        reason = "Supports both single-vault stateful handle registration and federated multi-vault lookup"
    )]
    pub(crate) fn tool_lookup_accession(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: LookupAccessionParams = serde_json::from_value(args.clone())?;
        let (target_label, targets) = self.resolve_vault_targets(params.vault.as_deref())?;
        let is_federated = targets.len() > 1;
        let capped_limit =
            NonZeroU32::new(params.limit.get().min(if is_federated { 8 } else { 25 }))
                .unwrap_or(NonZeroU32::MIN);

        if is_federated {
            let borrowed: Vec<(&str, pvault_query::service::VaultService<S>)> = targets
                .iter()
                .map(|(n, s)| (n.as_str(), s.clone()))
                .collect();
            if matches!(params.mode, McpLookupMode::DomainArchitecture) {
                let mut arch = federated_resolve_domain_architecture(
                    &borrowed,
                    &params.query,
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                )?;
                let domain_count = arch.bricks.len();
                arch.bricks.truncate(12);
                return Ok(json!({
                    "handle_id": Value::Null,
                    "vault": target_label,
                    "mode": "domain_architecture",
                    "uniprot_stem": arch.uniprot_stem,
                    "organism": arch.organism,
                    "tax_id": arch.tax_id,
                    "domain_count": domain_count,
                    "domains": arch.bricks,
                }));
            }

            let residues_buf: Vec<Residue>;
            let lookup_query = match params.mode {
                McpLookupMode::Exact => LookupQuery::ExactAccession(&params.query),
                McpLookupMode::Prefix => LookupQuery::AccessionPrefix {
                    prefix: &params.query,
                    limit: capped_limit,
                },
                McpLookupMode::Stem => LookupQuery::AccessionStem {
                    stem: &params.query,
                    limit: capped_limit,
                },
                McpLookupMode::SeqId => {
                    anyhow::bail!(
                        "Vault-local `seq_id` lookup requires a single concrete `.pvault` target (cannot fan out across {} vaults)",
                        targets.len()
                    );
                }
                McpLookupMode::SeqHash => {
                    residues_buf = params
                        .query
                        .bytes()
                        .filter_map(Residue::from_ascii)
                        .collect();
                    LookupQuery::BySequenceHash {
                        residues: &residues_buf,
                        limit: capped_limit,
                    }
                }
                McpLookupMode::DomainArchitecture => unreachable!(),
            };

            let records = federated_lookup(
                &borrowed,
                lookup_query,
                FederatedDedupMode::DeduplicateByAccessionAndLength,
            )?;
            let matched_count = records.len();
            let previews: Vec<Value> = records
                .into_iter()
                .take(5)
                .map(|rec| {
                    let seq_preview = if rec.sequence.len() > 160 {
                        format!("{}...", &rec.sequence[..160])
                    } else {
                        rec.sequence
                    };
                    json!({
                        "vault": rec.vault,
                        "seq_id": rec.seq_id,
                        "cluster_id": rec.cluster_id,
                        "is_centroid": rec.is_centroid,
                        "accession": rec.accession,
                        "description": rec.description,
                        "tax_id": rec.tax_id,
                        "family_id": rec.family_id,
                        "family_name": rec.family_name,
                        "pct_id_to_centroid": rec.pct_id_to_centroid,
                        "cov_to_centroid": rec.cov_to_centroid,
                        "seq_len": rec.seq_len,
                        "sequence_preview": seq_preview,
                    })
                })
                .collect();

            return Ok(json!({
                "handle_id": Value::Null,
                "vault": target_label,
                "matched_count": matched_count,
                "matches": previews,
            }));
        }

        let (concrete_vname, svc) = self.resolve_primary_vault(params.vault.as_deref())?;
        let concrete_vault_opt = Some(concrete_vname.as_str());

        if matches!(params.mode, McpLookupMode::DomainArchitecture) {
            let arch = svc.resolve_domain_architecture(&params.query)?;
            let mut bm = RoaringBitmap::new();
            for b in &arch.bricks {
                bm.insert(b.seq_id.get());
            }
            let handle = self.store_handle_for_vault(svc.reader(), concrete_vault_opt, bm);
            return Ok(json!({
                "handle_id": handle.handle_id,
                "vault": handle.vault_name,
                "mode": "domain_architecture",
                "uniprot_stem": arch.uniprot_stem,
                "organism": arch.organism,
                "tax_id": arch.tax_id,
                "domain_count": arch.bricks.len(),
                "domains": arch.bricks,
            }));
        }

        let residues_buf: Vec<Residue>;
        let lookup_query = match params.mode {
            McpLookupMode::Exact => LookupQuery::ExactAccession(&params.query),
            McpLookupMode::Prefix => LookupQuery::AccessionPrefix {
                prefix: &params.query,
                limit: capped_limit,
            },
            McpLookupMode::Stem => LookupQuery::AccessionStem {
                stem: &params.query,
                limit: capped_limit,
            },
            McpLookupMode::SeqId => {
                let raw_id: u32 = params
                    .query
                    .trim_start_matches("seq_")
                    .parse()
                    .map_err(|_| anyhow::anyhow!("Invalid SeqId '{}'", params.query))?;
                let seq_id = SeqId::new(raw_id)
                    .ok_or_else(|| anyhow::anyhow!("Invalid SeqId '{raw_id}'"))?;
                LookupQuery::BySeqId(seq_id)
            }
            McpLookupMode::SeqHash => {
                residues_buf = params
                    .query
                    .bytes()
                    .filter_map(Residue::from_ascii)
                    .collect();
                LookupQuery::BySequenceHash {
                    residues: &residues_buf,
                    limit: capped_limit,
                }
            }
            McpLookupMode::DomainArchitecture => unreachable!(),
        };

        let records = svc.lookup(lookup_query)?;
        let matched_count = records.len();
        let mut bm = RoaringBitmap::new();
        for rec in &records {
            if is_pvault_lookup_record(svc.reader(), rec) {
                bm.insert(rec.seq_id);
            }
        }
        let handle = self.store_handle_for_vault(svc.reader(), concrete_vault_opt, bm);

        let previews: Vec<Value> = records
            .into_iter()
            .take(5)
            .map(|rec| {
                let seq_preview = if rec.sequence.len() > 160 {
                    format!("{}...", &rec.sequence[..160])
                } else {
                    rec.sequence
                };
                json!({
                    "seq_id": rec.seq_id,
                    "cluster_id": rec.cluster_id,
                    "is_centroid": rec.is_centroid,
                    "accession": rec.accession,
                    "description": rec.description,
                    "tax_id": rec.tax_id,
                    "family_id": rec.family_id,
                    "family_name": rec.family_name,
                    "pct_id_to_centroid": rec.pct_id_to_centroid,
                    "cov_to_centroid": rec.cov_to_centroid,
                    "seq_len": rec.seq_len,
                    "sequence_preview": seq_preview,
                })
            })
            .collect();

        Ok(json!({
            "handle_id": handle.handle_id,
            "vault": handle.vault_name,
            "matched_count": matched_count,
            "matches": previews,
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

    fn resolve_cluster_selector(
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

    /// Tool 8: `pvault_evaluate_construct_violations`
    pub(crate) fn tool_evaluate_construct_violations(&self, args: &Value) -> anyhow::Result<Value> {
        let params: EvaluateConstructViolationsParams = serde_json::from_value(args.clone())?;
        let (concrete_vname, svc) = self.resolve_primary_vault(params.vault.as_deref())?;
        let reader = svc.reader();
        let selector =
            Self::resolve_cluster_selector(params.cluster_id, params.family_name.as_deref())?;
        let cluster_id = reader.resolve_cluster(selector)?;
        let scope_bm = self.resolve_optional_where_bitmap(
            params.where_clause.as_deref(),
            params.biophysics_mode,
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
        let (concrete_vname, svc) = self.resolve_primary_vault(params.vault.as_deref())?;
        let reader = svc.reader();
        let selector =
            Self::resolve_cluster_selector(params.cluster_id, params.family_name.as_deref())?;
        let cluster_id = reader.resolve_cluster(selector)?;
        let scope_bm = self.resolve_optional_where_bitmap(
            params.where_clause.as_deref(),
            params.biophysics_mode,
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
        let (concrete_vname, svc) = self.resolve_primary_vault(params.vault.as_deref())?;
        let concrete_vault_opt = Some(concrete_vname.as_str());
        let reader = svc.reader();
        let selector =
            Self::resolve_cluster_selector(params.cluster_id, params.family_name.as_deref())?;
        let cluster_id = reader.resolve_cluster(selector)?;

        let mut base_bm = self.resolve_optional_where_bitmap(
            params.where_clause.as_deref(),
            params.biophysics_mode,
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
