//! Cluster Inspection, Phylogenetic Subclade Slicing, and 3D Backbone Geometry MCP Tools (`pvault_mcp::tools::structure_3d`).

use crate::McpServer;
use crate::handle_store::{HandleQueryProvenance, ResultSetHandleId};
use crate::protocol::{InspectClusterParams, Measure3dGeometryParams, deserialize_mcp_params};
use pvault_core::types::ClusterId;
use pvault_query::reader::{
    CladeSamplingQuotas, ClusterSelector, ConvergenceReportDto, EvolutionaryDistanceMetric,
    OwnedOutgroupSpec, PhylogeneticTree, TreeBuildQuery, TreeNodeId, TreeNodeKind, VaultTreeExt,
};
use pvault_query::service::{
    ClusterColumnConservationRow, ConvergenceRunOptions, CrossClusterInspectOptions,
    CrossClusterInspectionOutcome, CrossClusterQueryContext, CrossClusterUnionAnchorSpec,
    Geometry3dQuery, Measure3dGeometryReportWireDto, PartnerGeometrySpec, ResidueContactQuery,
    evaluate_convergence_on_tree, resolve_clade_or_outgroup_bitmap, resolve_outgroup_spec,
};
use pvault_storage::backend::VaultStorage;
use serde_json::{Value, json};
use std::sync::Arc;

struct SubcladeExportArtifacts {
    artifact_uri: Option<String>,
    output_path: Option<String>,
    download: Option<crate::SunkArtifactReceipt>,
    exported_bytes: Option<usize>,
}

/// Conservative upper-bound estimate of the final JSON-RPC 2.0 `TextContentOnly` wire frame size
/// for a serialized tool payload `raw_json`, accounting for double-encoding `"`/`\`/control-byte
/// escapes plus the JSON-RPC wrapper and spill-metadata fields (`INV-5.1`,
/// `INV-GEOM-MCP-BOUNDED-SPILL-5`).
pub(crate) fn estimated_text_content_frame_bytes(raw_json: &[u8]) -> usize {
    const JSONRPC_ENVELOPE_AND_SPILL_META_HEADROOM: usize = 320;
    let escapes = raw_json
        .iter()
        .filter(|&&b| b == b'"' || b == b'\\' || b < 0x20)
        .count();
    raw_json.len() + escapes + JSONRPC_ENVELOPE_AND_SPILL_META_HEADROOM
}

struct InspectDeliveryOpts<'a> {
    concrete_vname: &'a str,
    where_clause: Option<&'a str>,
    phy: Option<&'a crate::protocol::PhylogenySliceSpec>,
    outgroup: Option<&'a OwnedOutgroupSpec>,
    output_path: Option<&'a str>,
}

impl InspectDeliveryOpts<'_> {
    fn empty_where_tax_hint_suffix<S: VaultStorage>(
        &self,
        svc: &pvault_query::service::VaultService<S>,
    ) -> String {
        self.where_clause
            .and_then(|w| svc.internal_taxon_node_clade_hint_from_where(w))
            .map_or_default(|h| h.format_error_suffix())
    }
}

struct SubcladeExportReq<'a> {
    concrete_vname: &'a str,
    cluster_id: u32,
    handle_id: Option<ResultSetHandleId>,
    tree: &'a PhylogeneticTree,
    asr: &'a pvault_query::reader::AncestralNodeReconstruction,
    convergence: Option<&'a ConvergenceReportDto>,
    output_path: Option<&'a str>,
}

impl<S: VaultStorage> McpServer<S> {
    /// Tool 4: `pvault_inspect_cluster`
    /// Uses `VaultService::inspect_cluster_filtered` backed by $O(1)$ per-`DeltaOp::Match` difference-array
    /// column profiles for single clusters, or query-anchored cross-cluster projection (`LgGamma4Ml`
    /// `BioNJ` + LG+Γ4 ASR) for provenance-backed `@h_xxxx` handles (`INV-E59-CROSS-CLUSTER-BOUNDS-4`).
    pub(crate) fn tool_inspect_cluster(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: InspectClusterParams = deserialize_mcp_params("pvault_inspect_cluster", args)?;
        if let Some(contrast_raw) = params.resolve_contrast_with() {
            if params.scan_convergence {
                let phy = params.resolve_phylogeny_spec()?.ok_or_else(|| {
                    anyhow::anyhow!("Failed to resolve convergence phylogeny specification")
                })?;
                return self.tool_inspect_cluster_contrast_convergence(&params, contrast_raw, &phy);
            }
            if params.has_phylogeny_params() {
                anyhow::bail!(
                    "contrast_with cannot be combined with slice_subclade, node_id, sdp_rules, max_leaves, or outgroup on pvault_inspect_cluster unless scan_convergence=true; run subclade slicing first to mint handles and then call pvault_inspect_cluster(target='@h_A', contrast_with='@h_B')"
                );
            }
            return self.tool_inspect_cluster_contrast(&params, contrast_raw);
        }
        let (cluster_id_opt, family_name_opt) = params.resolve_target()?;
        let phy_opt = params.resolve_phylogeny_spec()?;

        if let Some(target_str) = family_name_opt
            && ResultSetHandleId::looks_like_handle_token(target_str)
        {
            return self.inspect_handle_target(&params, target_str, phy_opt.as_ref());
        }

        let (concrete_vname, svc, cluster_id) = self.resolve_construct_vault_and_cluster(
            params.vault.as_deref(),
            cluster_id_opt,
            family_name_opt,
            None,
            params.where_clause.as_deref(),
        )?;
        let where_bm = self.resolve_optional_where_bitmap(
            params.where_clause.as_deref(),
            &svc,
            Some(concrete_vname.as_str()),
        )?;
        let raw_og = phy_opt.as_ref().and_then(|p| p.outgroup.as_deref());
        let og_spec = self.resolve_mcp_outgroup_spec(
            &svc,
            &concrete_vname,
            raw_og,
            if raw_og.is_some_and(ResultSetHandleId::looks_like_handle_token) {
                None
            } else {
                Some(cluster_id)
            },
        )?;
        let delivery = InspectDeliveryOpts {
            concrete_vname: &concrete_vname,
            where_clause: params.where_clause.as_deref(),
            phy: phy_opt.as_ref(),
            outgroup: og_spec.as_ref(),
            output_path: params.output_path.as_deref(),
        };
        if let Some(og_bm) = og_spec.as_ref().and_then(|o| o.matched_seq_ids.as_ref())
            && let Some(meta) = svc.reader().index_view().cluster_meta(cluster_id)
            && og_bm.range_cardinality(meta.seq_id_range()) < og_bm.len()
        {
            let mut union_bm: roaring::RoaringBitmap = match where_bm {
                Some(w) => w.range(meta.seq_id_range()).collect(),
                None => meta.seq_id_range().collect(),
            };
            union_bm |= og_bm;
            return self.inspect_union_anchored_handle(&svc, &union_bm, &delivery);
        }
        self.inspect_single_cluster_with_bitmap(&svc, cluster_id, where_bm, &delivery)
    }

    pub(super) fn enrich_empty_handle_where_error(
        &self,
        requested_vault: Option<&str>,
        where_clause: Option<&str>,
        err: anyhow::Error,
    ) -> anyhow::Error {
        let Some(where_str) = where_clause.map(str::trim).filter(|s| !s.is_empty()) else {
            return err;
        };
        let msg = err.to_string();
        if !msg.contains("0 surviving sequences") {
            return err;
        }
        let named_svc = requested_vault.and_then(|v| self.catalog.resolve_single_named_vault(v));
        let tax_opt = named_svc
            .as_ref()
            .and_then(|(_, svc)| svc.reader().metadata().taxonomy())
            .or_else(|| self.reader.metadata().taxonomy());
        let Some(tax) = tax_opt else {
            return err;
        };
        let Ok(expr) = pvault_query::service::FilterExpr::parse_opt(Some(where_str)) else {
            return err;
        };
        let Some(hint) = pvault_query::service::filter::internal_taxon_node_clade_hint(&expr, tax)
        else {
            return err;
        };
        anyhow::anyhow!("{msg}{}", hint.format_error_suffix())
    }

    fn inspect_handle_target(
        &mut self,
        params: &InspectClusterParams,
        target_str: &str,
        phy_opt: Option<&crate::protocol::PhylogenySliceSpec>,
    ) -> anyhow::Result<Value> {
        let resolved = self
            .resolve_handle_target_for_vault(
                params.vault.as_deref(),
                target_str,
                params.where_clause.as_deref(),
            )
            .map_err(|err| {
                self.enrich_empty_handle_where_error(
                    params.vault.as_deref(),
                    params.where_clause.as_deref(),
                    err,
                )
            })?;
        let og_spec = self.resolve_mcp_outgroup_spec(
            &resolved.svc,
            &resolved.vault_name,
            phy_opt.and_then(|p| p.outgroup.as_deref()),
            None,
        )?;
        let mut effective_bm = resolved.effective_seq_bitmap;
        let mut effective_clusters = resolved.effective_cluster_bitmap;
        if let Some(og_bm) = og_spec.as_ref().and_then(|o| o.matched_seq_ids.as_ref()) {
            effective_bm |= og_bm;
            effective_clusters |= resolved.svc.reader().clusters_for_bitmap(og_bm);
        }
        let delivery = InspectDeliveryOpts {
            concrete_vname: &resolved.vault_name,
            where_clause: params.where_clause.as_deref(),
            phy: phy_opt,
            outgroup: og_spec.as_ref(),
            output_path: params.output_path.as_deref(),
        };
        if let Some(prov) = resolved.query_provenance {
            return self.inspect_query_anchored_handle(
                &resolved.svc,
                &effective_bm,
                &prov,
                &delivery,
            );
        }
        if effective_clusters.len() > 1 {
            return self.inspect_union_anchored_handle(&resolved.svc, &effective_bm, &delivery);
        }
        let raw_cid = effective_clusters
            .iter()
            .next()
            .and_then(ClusterId::new)
            .ok_or_else(|| anyhow::anyhow!("Handle {target_str} has no valid cluster_id"))?;
        self.inspect_single_cluster_with_bitmap(
            &resolved.svc,
            raw_cid,
            Some(effective_bm),
            &delivery,
        )
    }

    fn resolve_mcp_outgroup_spec(
        &self,
        svc: &pvault_query::service::VaultService<S>,
        concrete_vname: &str,
        raw_outgroup: Option<&str>,
        scope_cluster: Option<ClusterId>,
    ) -> anyhow::Result<Option<OwnedOutgroupSpec>> {
        let Some(trimmed) = raw_outgroup.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(None);
        };
        if ResultSetHandleId::looks_like_handle_token(trimmed) {
            let resolved =
                self.resolve_handle_target_for_vault(Some(concrete_vname), trimmed, None)?;
            anyhow::ensure!(
                !resolved.effective_seq_bitmap.is_empty(),
                "Outgroup handle '{trimmed}' matched 0 sequences"
            );
            return Ok(Some(OwnedOutgroupSpec::from_bitmap(
                trimmed,
                resolved.effective_seq_bitmap,
            )));
        }
        resolve_outgroup_spec(svc, Some(trimmed), scope_cluster)
    }

    fn resolve_contrast_foreground_bitmap(
        &self,
        params: &InspectClusterParams,
    ) -> anyhow::Result<(
        String,
        pvault_query::service::VaultService<S>,
        roaring::RoaringBitmap,
        Option<ClusterId>,
    )> {
        let (cluster_id_opt, family_name_opt) = params.resolve_target()?;
        if let Some(target_str) = family_name_opt
            && ResultSetHandleId::looks_like_handle_token(target_str)
        {
            let resolved = self.resolve_handle_target_for_vault(
                params.vault.as_deref(),
                target_str,
                params.where_clause.as_deref(),
            )?;
            let single_cid = (resolved.effective_cluster_bitmap.len() == 1)
                .then(|| {
                    resolved
                        .effective_cluster_bitmap
                        .iter()
                        .next()
                        .and_then(ClusterId::new)
                })
                .flatten();
            return Ok((
                resolved.vault_name,
                resolved.svc,
                resolved.effective_seq_bitmap,
                single_cid,
            ));
        }
        let (vname, svc, cid) = self.resolve_construct_vault_and_cluster(
            params.vault.as_deref(),
            cluster_id_opt,
            family_name_opt,
            None,
            params.where_clause.as_deref(),
        )?;
        let meta = svc
            .reader()
            .index_view()
            .cluster_meta(cid)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cid.get()))?;
        let bm = match self.resolve_optional_where_bitmap(
            params.where_clause.as_deref(),
            &svc,
            Some(vname.as_str()),
        )? {
            Some(w) => w.range(meta.seq_id_range()).collect(),
            None => meta.seq_id_range().collect(),
        };
        Ok((vname, svc, bm, Some(cid)))
    }

    fn tool_inspect_cluster_contrast_convergence(
        &mut self,
        params: &InspectClusterParams,
        contrast_raw: &str,
        phy: &crate::protocol::PhylogenySliceSpec,
    ) -> anyhow::Result<Value> {
        let (concrete_vname, svc, fg_bm, scope_cluster) =
            self.resolve_contrast_foreground_bitmap(params)?;

        let bg_bm = if ResultSetHandleId::looks_like_handle_token(contrast_raw) {
            self.resolve_handle_target_for_vault(Some(&concrete_vname), contrast_raw, None)?
                .effective_seq_bitmap
        } else {
            resolve_clade_or_outgroup_bitmap(&svc, contrast_raw, scope_cluster)?
        };
        let og_spec =
            self.resolve_mcp_outgroup_spec(&svc, &concrete_vname, phy.outgroup.as_deref(), None)?;
        let conv_opts = ConvergenceRunOptions {
            algorithm: phy.algorithm,
            metric: EvolutionaryDistanceMetric::LgGamma4Ml,
            max_leaves: phy.max_leaves,
            top_k: pvault_query::reader::DEFAULT_CONVERGENCE_TOP_K,
            outgroup: og_spec.as_ref(),
            foreground_bm: Some(&fg_bm),
            background_bm: Some(&bg_bm),
            foreground_label: Some("foreground"),
            background_label: Some(contrast_raw),
            ..ConvergenceRunOptions::default()
        };

        let mut combined = &fg_bm | &bg_bm;
        if let Some(og_bm) = og_spec.as_ref().and_then(|o| o.matched_seq_ids.as_ref()) {
            combined |= og_bm;
        }
        let distinct_cids = svc.reader().clusters_for_bitmap(&combined);
        let report = if distinct_cids.len() == 1
            && let Some(cid) = distinct_cids.iter().next().and_then(ClusterId::new)
        {
            svc.scan_single_cluster_convergence(ClusterSelector::ById(cid), None, &conv_opts)?
        } else {
            svc.scan_union_convergence(None, scope_cluster, &conv_opts)?
        };

        let full_json = serde_json::to_vec_pretty(&report)?;
        let artifact_uri = self.register_text_artifact(
            "convergence_report",
            "application/json",
            String::from_utf8_lossy(&full_json).into_owned(),
        );
        let raw_out = params
            .output_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let (out_path, download, exported_bytes) =
            if raw_out.is_some() || self.is_remote_http_transport() {
                let len = full_json.len();
                let (p, u) = self
                    .write_or_sink_artifact(raw_out, full_json)?
                    .into_parts();
                (p, u, Some(len))
            } else {
                (None, None, None)
            };

        let mut out = json!({
            "vault": concrete_vname,
            "cluster_id": report.cluster_id,
            "alignment_basis": report.alignment_basis.as_str(),
            "algorithm": report.algorithm.as_str(),
            "outgroup_rooted": report.outgroup_rooted,
            "gamma_alpha": report.gamma_alpha,
            "empirical_freqs_used": report.empirical_freqs_used,
            "sampled_leaf_count": report.sampled_leaf_count,
            "convergence": build_inline_convergence_preview(&report, 5),
        });
        if let Some(obj) = out.as_object_mut() {
            if let Some(ll) = report.log_likelihood {
                obj.insert("log_likelihood".to_owned(), json!(ll));
            }
            if let Some(uri) = artifact_uri {
                obj.insert("artifact_uri".to_owned(), json!(uri));
            }
            if let Some(p) = out_path {
                obj.insert("output_path".to_owned(), json!(p));
            }
            super::stamp_sunk_artifact_fields(obj, download.as_ref());
            if let Some(n) = exported_bytes {
                obj.insert("exported_bytes".to_owned(), json!(n));
            }
        }
        enforce_mcp_convergence_wire_ceiling(&mut out, &report);
        Ok(out)
    }

    fn inspect_single_cluster_with_bitmap(
        &mut self,
        svc: &pvault_query::service::VaultService<S>,
        cluster_id: ClusterId,
        where_bm: Option<roaring::RoaringBitmap>,
        delivery: &InspectDeliveryOpts<'_>,
    ) -> anyhow::Result<Value> {
        if let Some(phy) = delivery.phy {
            return self.inspect_cluster_subclade_slice(svc, cluster_id, where_bm, phy, delivery);
        }

        let mut inspected = svc.inspect_cluster_filtered_with_columns(
            ClusterSelector::ById(cluster_id),
            5,
            where_bm.as_ref(),
        )?;
        let member_count = inspected.dto.member_count;
        inspected.dto.top_superkingdoms.truncate(4);
        inspected.dto.top_clades.truncate(5);
        inspected.dto.top_tax_ids.truncate(5);
        Self::trim_inspect_spatial_conservation(&mut inspected.dto, 3);
        let conservation_uri = self
            .register_cluster_conservation_artifact(&inspected.columns, inspected.has_3d_mapping);
        let mut val = serde_json::to_value(inspected.dto)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("vault".to_owned(), json!(delivery.concrete_vname));
            if let Some(uri) = conservation_uri {
                obj.insert("conservation_uri".to_owned(), json!(uri));
            }
            if member_count == 0
                && let Some(where_str) = delivery.where_clause
                && let Some(hint) = svc.internal_taxon_node_clade_hint_from_where(where_str)
            {
                obj.insert("hint".to_owned(), json!(hint.format_json_hint()));
            }
        }
        Ok(val)
    }

    fn build_cross_cluster_inspect_options<'a>(
        phy_opt: Option<&'a crate::protocol::PhylogenySliceSpec>,
        og_spec: Option<&'a OwnedOutgroupSpec>,
    ) -> CrossClusterInspectOptions<'a> {
        match phy_opt {
            Some(phy) => CrossClusterInspectOptions {
                top_k_cols: 3,
                algorithm: phy.algorithm,
                metric: EvolutionaryDistanceMetric::LgGamma4Ml,
                max_leaves: phy.max_leaves,
                min_col_occupancy: pvault_query::reader::ColumnOccupancyThreshold::default(),
                sdp_constraints: &phy.sdp_constraints,
                node_id: phy.node_id,
                asr_model: Some(phy.asr_model),
                slice_subclade: true,
                outgroup: og_spec.map(OwnedOutgroupSpec::as_borrowed),
                sampling_quotas: CladeSamplingQuotas {
                    outgroup: og_spec.and_then(|o| o.matched_seq_ids.as_ref()),
                    foreground: None,
                    background: None,
                },
                newick_label_mode: pvault_query::reader::NewickInternalLabelMode::NodeId,
            },
            None => CrossClusterInspectOptions {
                top_k_cols: 5,
                metric: EvolutionaryDistanceMetric::LgGamma4Ml,
                ..CrossClusterInspectOptions::default()
            },
        }
    }

    fn inspect_query_anchored_handle(
        &mut self,
        svc: &pvault_query::service::VaultService<S>,
        effective_seq_bm: &roaring::RoaringBitmap,
        prov: &Arc<HandleQueryProvenance>,
        delivery: &InspectDeliveryOpts<'_>,
    ) -> anyhow::Result<Value> {
        let cached_hits = prov.to_transitive_hits();
        let anchor_3d_owned = prov.build_anchor_3d();
        let anchor_3d = anchor_3d_owned
            .as_ref()
            .map(crate::handle_store::ProvenanceAnchor3d::as_anchor_3d);
        let ctx = CrossClusterQueryContext::provenance_query(
            &prov.query_residues,
            prov.query_label(),
            &cached_hits,
            Some(effective_seq_bm),
            anchor_3d,
        );
        let opts = Self::build_cross_cluster_inspect_options(delivery.phy, delivery.outgroup);
        let outcome = svc
            .inspect_cross_cluster_query(&ctx, &opts)
            .map_err(|e| map_cross_cluster_sdp_error(e, delivery.phy))?;
        self.finalize_cross_cluster_inspect_response(svc, Some(prov), delivery, outcome)
    }

    fn inspect_union_anchored_handle(
        &mut self,
        svc: &pvault_query::service::VaultService<S>,
        effective_seq_bm: &roaring::RoaringBitmap,
        delivery: &InspectDeliveryOpts<'_>,
    ) -> anyhow::Result<Value> {
        let opts = Self::build_cross_cluster_inspect_options(delivery.phy, delivery.outgroup);
        let outcome = svc
            .inspect_union_clusters(
                &CrossClusterUnionAnchorSpec {
                    candidate_seqs: effective_seq_bm,
                    explicit_anchor: None,
                },
                &opts,
            )
            .map_err(|e| map_cross_cluster_sdp_error(e, delivery.phy))?;
        self.finalize_cross_cluster_inspect_response(svc, None, delivery, outcome)
    }

    fn finalize_cross_cluster_inspect_response(
        &mut self,
        svc: &pvault_query::service::VaultService<S>,
        prov: Option<&Arc<HandleQueryProvenance>>,
        delivery: &InspectDeliveryOpts<'_>,
        mut outcome: CrossClusterInspectionOutcome,
    ) -> anyhow::Result<Value> {
        let phy_opt = delivery.phy;
        let limit_tax = if phy_opt.is_some() { 3 } else { 5 };
        outcome.dto.top_superkingdoms.truncate(4);
        outcome.dto.top_clades.truncate(limit_tax);
        outcome.dto.top_tax_ids.truncate(limit_tax);
        if phy_opt.is_some() {
            outcome.dto.most_conserved_columns.truncate(3);
        }
        Self::truncate_cross_cluster_telemetry_for_mcp(
            &mut outcome.dto.cluster_alignments,
            &mut outcome.dto.abstained_clusters,
        );

        let conservation_uri =
            self.register_cluster_conservation_artifact(&outcome.column_conservation, false);
        let mut val = serde_json::to_value(&outcome.dto)?;
        let Some(obj) = val.as_object_mut() else {
            return Ok(val);
        };
        obj.insert("vault".to_owned(), json!(delivery.concrete_vname));
        if let Some(uri) = conservation_uri {
            obj.insert("conservation_uri".to_owned(), json!(uri));
        }
        obj.insert(
            "alignment_basis".to_owned(),
            json!(outcome.tree.alignment_basis.as_str()),
        );
        obj.insert("metric".to_owned(), json!(outcome.tree.metric.as_str()));
        obj.insert(
            "sampled_leaf_count".to_owned(),
            json!(outcome.tree.sampled_leaf_count),
        );
        if let Some(sat) = outcome.tree.saturated_pair_fraction {
            obj.insert("saturated_pair_fraction".to_owned(), json!(sat));
        }
        if let Some(rules) = phy_opt.and_then(|p| p.raw_sdp_rules.as_deref())
            && let Some(matched) = outcome.sdp_matched_count
        {
            obj.insert("sdp_rules".to_owned(), json!(rules));
            obj.insert("sdp_matched_count".to_owned(), json!(matched));
        }

        if let (Some(phy), Some(clade_bm), Some(asr)) = (phy_opt, outcome.clade_bitmap, outcome.asr)
        {
            let convergence_opt = if phy.scan_convergence {
                Some(evaluate_convergence_on_tree(
                    &outcome.tree,
                    &ConvergenceRunOptions::default(),
                )?)
            } else {
                None
            };
            let minted = self.store_handle_for_service_outcome_with_provenance(
                svc,
                Some(delivery.concrete_vname),
                clade_bm.clone(),
                prov.cloned(),
            );
            let (handle_id, subclade_seq_count) = match minted {
                crate::HandleMintOutcome::Minted(e) => (
                    Some(e.handle_id),
                    e.seq_binding()
                        .map_or(clade_bm.len(), |s| s.seq_bitmap.len()),
                ),
                crate::HandleMintOutcome::Omitted(_) => (None, clade_bm.len()),
            };
            let exported = self.materialize_subclade_export_artifact(&SubcladeExportReq {
                concrete_vname: delivery.concrete_vname,
                cluster_id: outcome.dto.cluster_id,
                handle_id,
                tree: &outcome.tree,
                asr: &asr,
                convergence: convergence_opt.as_ref(),
                output_path: delivery.output_path,
            })?;
            stamp_subclade_fields(
                obj,
                &SubcladeResponseFields {
                    handle_id,
                    tree: &outcome.tree,
                    target_node: outcome.target_node,
                    subclade_seq_count,
                    asr: &asr,
                    convergence: convergence_opt.as_ref(),
                    exported,
                },
            );
            if let Some(ref conv) = convergence_opt {
                enforce_mcp_convergence_wire_ceiling(&mut val, conv);
            }
        }
        Ok(val)
    }

    fn compute_subclade_tree_for_cluster(
        svc: &pvault_query::service::VaultService<S>,
        cluster_id: ClusterId,
        mut where_bm: Option<roaring::RoaringBitmap>,
        phy: &crate::protocol::PhylogenySliceSpec,
        delivery: &InspectDeliveryOpts<'_>,
    ) -> anyhow::Result<(ClusterId, PhylogeneticTree, Option<u64>)> {
        let reader = svc.reader();
        let cluster_id = reader.resolve_cluster(ClusterSelector::ById(cluster_id))?;
        let mut sdp_matched_count: Option<u64> = None;
        if !phy.sdp_constraints.is_empty() {
            let sdp_bm = svc.filter_cluster_by_column_constraints(
                ClusterSelector::ById(cluster_id),
                where_bm.as_ref(),
                &phy.sdp_constraints,
            )?;
            let matched = sdp_bm.len();
            if matched == 0 {
                let rules_label = phy.raw_sdp_rules.as_deref().unwrap_or("<unspecified>");
                anyhow::bail!(
                    "SDP rules '{rules_label}' matched 0 sequences in cluster {}{}",
                    cluster_id.get(),
                    delivery.empty_where_tax_hint_suffix(svc)
                );
            }
            sdp_matched_count = Some(matched);
            where_bm = Some(sdp_bm);
        }
        let mut tree_query = TreeBuildQuery::new(cluster_id);
        tree_query.filtered_seqs = where_bm.as_ref();
        tree_query.algorithm = phy.algorithm;
        tree_query.metric = EvolutionaryDistanceMetric::LgGamma4Ml;
        tree_query.max_leaves = phy.max_leaves;
        tree_query.outgroup = delivery.outgroup.map(OwnedOutgroupSpec::as_borrowed);
        tree_query.sampling_quotas = CladeSamplingQuotas {
            outgroup: delivery.outgroup.and_then(|o| o.matched_seq_ids.as_ref()),
            foreground: None,
            background: None,
        };
        let tree = reader.compute_cluster_phylogeny(&tree_query)?;
        Ok((cluster_id, tree, sdp_matched_count))
    }

    fn inspect_cluster_subclade_slice(
        &mut self,
        svc: &pvault_query::service::VaultService<S>,
        cluster_id: pvault_core::types::ClusterId,
        where_bm: Option<roaring::RoaringBitmap>,
        phy: &crate::protocol::PhylogenySliceSpec,
        delivery: &InspectDeliveryOpts<'_>,
    ) -> anyhow::Result<Value> {
        let (cluster_id, tree, sdp_matched_count) =
            Self::compute_subclade_tree_for_cluster(svc, cluster_id, where_bm, phy, delivery)?;
        let Some(target_node) = phy.node_id.or(tree.root) else {
            anyhow::bail!(
                "Cluster {} produced an empty phylogenetic tree (0 sequences matched active filters){}",
                cluster_id.get(),
                delivery.empty_where_tax_hint_suffix(svc)
            );
        };
        let clade_bm = tree
            .clade_bitmap(target_node)
            .ok_or_else(|| anyhow::anyhow!("Invalid phylogenetic TreeNodeId"))?;
        let asr = tree.reconstruct_ancestral_node(target_node, phy.asr_model)?;
        let convergence_opt = if phy.scan_convergence {
            Some(evaluate_convergence_on_tree(
                &tree,
                &ConvergenceRunOptions::default(),
            )?)
        } else {
            None
        };
        let entry =
            self.store_handle_for_service(svc, Some(delivery.concrete_vname), clade_bm.clone());
        let handle_id = entry.as_ref().map(|e| e.handle_id);
        let subclade_seq_count = entry
            .as_ref()
            .and_then(|e| e.seq_binding())
            .map_or(clade_bm.len(), |s| s.seq_bitmap.len());

        let exported = self.materialize_subclade_export_artifact(&SubcladeExportReq {
            concrete_vname: delivery.concrete_vname,
            cluster_id: cluster_id.get(),
            handle_id,
            tree: &tree,
            asr: &asr,
            convergence: convergence_opt.as_ref(),
            output_path: delivery.output_path,
        })?;

        let mut inspected = svc.inspect_cluster_filtered_with_columns(
            ClusterSelector::ById(cluster_id),
            3,
            Some(&clade_bm),
        )?;
        inspected.dto.top_superkingdoms.truncate(4);
        inspected.dto.top_clades.truncate(3);
        inspected.dto.top_tax_ids.truncate(3);
        inspected.dto.most_conserved_columns.truncate(3);
        inspected.dto.saturated_pair_fraction = tree.saturated_pair_fraction;
        Self::trim_inspect_spatial_conservation(&mut inspected.dto, 1);
        let conservation_uri = self
            .register_cluster_conservation_artifact(&inspected.columns, inspected.has_3d_mapping);
        let mut val = serde_json::to_value(inspected.dto)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("vault".to_owned(), json!(delivery.concrete_vname));
            if let Some(uri) = conservation_uri {
                obj.insert("conservation_uri".to_owned(), json!(uri));
            }
            if let Some(rules) = phy.raw_sdp_rules.as_deref()
                && let Some(matched) = sdp_matched_count
            {
                obj.insert("sdp_rules".to_owned(), json!(rules));
                obj.insert("sdp_matched_count".to_owned(), json!(matched));
            }
            stamp_subclade_fields(
                obj,
                &SubcladeResponseFields {
                    handle_id,
                    tree: &tree,
                    target_node,
                    subclade_seq_count,
                    asr: &asr,
                    convergence: convergence_opt.as_ref(),
                    exported,
                },
            );
        }
        if let Some(ref conv) = convergence_opt {
            enforce_mcp_convergence_wire_ceiling(&mut val, conv);
        }
        Ok(val)
    }

    fn materialize_subclade_export_artifact(
        &mut self,
        req: &SubcladeExportReq<'_>,
    ) -> anyhow::Result<SubcladeExportArtifacts> {
        let bundle_json_bytes = build_subclade_export_bytes(
            None,
            req.concrete_vname,
            req.cluster_id,
            req.handle_id,
            req.tree,
            req.asr,
            req.convergence,
        )?;
        let artifact_uri = self.register_text_artifact(
            "subclade_bundle",
            "application/json",
            String::from_utf8_lossy(&bundle_json_bytes).into_owned(),
        );
        let raw_out = req.output_path.map(str::trim).filter(|s| !s.is_empty());
        if raw_out.is_some() || self.is_remote_http_transport() {
            let payload_bytes = if raw_out.is_none() {
                bundle_json_bytes
            } else {
                build_subclade_export_bytes(
                    raw_out,
                    req.concrete_vname,
                    req.cluster_id,
                    req.handle_id,
                    req.tree,
                    req.asr,
                    req.convergence,
                )?
            };
            let exported_bytes = payload_bytes.len();
            let (out_path, download) = self
                .write_or_sink_artifact(raw_out, payload_bytes)?
                .into_parts();
            Ok(SubcladeExportArtifacts {
                artifact_uri,
                output_path: out_path,
                download,
                exported_bytes: Some(exported_bytes),
            })
        } else {
            Ok(SubcladeExportArtifacts {
                artifact_uri,
                output_path: None,
                download: None,
                exported_bytes: None,
            })
        }
    }

    fn register_cluster_conservation_artifact(
        &mut self,
        columns: &[ClusterColumnConservationRow],
        has_3d_mapping: bool,
    ) -> Option<String> {
        if columns.is_empty() || !self.audit_handle_policy.permits_handles() {
            return None;
        }
        let tsv = format_cluster_conservation_tsv(columns, has_3d_mapping);
        self.register_text_artifact("cluster_conservation", "text/tab-separated-values", tsv)
    }

    fn trim_inspect_spatial_conservation(
        dto: &mut pvault_query::service::ClusterInspectionDto,
        max_hotspots: usize,
    ) {
        if let Some(ref mut sc) = dto.spatial_conservation {
            sc.top_surface_hotspots.truncate(max_hotspots);
            sc.clear_cysteine_and_surface_details();
        }
    }

    /// Tool 5: `pvault_measure_3d_geometry`
    /// Uses local anchored `NeRF` segment reconstruction via `VaultService::measure_3d_geometry`
    /// or `measure_3d_by_accession`, returning Kabsch TM-score, superposition-free Cα lDDT,
    /// residue contact distances, optional single-structure 3D constellation verification, and
    /// optional inter-chain all-heavy-atom contacts (with `> 64` / `< 16 KiB` `pvault://artifact/r_*` spill).
    pub(crate) fn tool_measure_3d_geometry(&mut self, args: &Value) -> anyhow::Result<Value> {
        const MAX_INLINE_MCP_INTERCHAIN_CONTACTS: usize = 64;

        let params: Measure3dGeometryParams =
            deserialize_mcp_params("pvault_measure_3d_geometry", args)?;
        let target = params.resolve_target()?;
        let raw_constellation = params
            .constellation
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let contact_pairs = parse_mcp_residue_contact_pairs(&params.residue_pairs)?;
        let parsed_constellation = raw_constellation
            .map(pvault_query::service::ConstellationSpec::parse)
            .transpose()?;
        let parsed_partner = PartnerGeometrySpec::parse(params.partner.as_deref(), None)?;
        let dto = match target {
            pvault_query::service::Measure3dTarget::BySeqId(seq_id) => {
                let resolved = self.resolve_vault_targets(params.vault.as_deref())?;
                if resolved.targets.len() > 1 {
                    anyhow::bail!(
                        "Vault-local numeric seq_id selector requires a single concrete .pvault target"
                    );
                }
                let svc = self.service_for_vault(params.vault.as_deref())?;
                let mut query = Geometry3dQuery::new(seq_id, contact_pairs);
                query.constellation = parsed_constellation;
                query.partner = parsed_partner;
                svc.measure_3d_geometry(&query)?
            }
            pvault_query::service::Measure3dTarget::ByAccession(ref acc)
                if pvault_query::service::looks_like_staged_structure_handle(acc) =>
            {
                self.measure_staged_3d_geometry(
                    acc,
                    &contact_pairs,
                    parsed_constellation.as_ref(),
                    parsed_partner.as_ref(),
                )?
            }
            pvault_query::service::Measure3dTarget::ByAccession(ref acc) => {
                let resolved = self.resolve_vault_targets(params.vault.as_deref())?;
                measure_3d_geometry_by_accession(
                    &resolved.targets,
                    acc,
                    &contact_pairs,
                    parsed_constellation.as_ref(),
                    parsed_partner.as_ref(),
                )?
            }
        };
        let mut wire = Measure3dGeometryReportWireDto::from_geometry_report(&dto);
        if let Some(ref mut sg) = wire.surface_geometry {
            sg.truncate_exposed_free_cysteines(2);
            sg.ambiguous_cryoem_disulfide_pairs.truncate(2);
        }

        if !wire.interchain_contacts.is_empty() {
            let total = wire
                .total_interchain_contacts
                .unwrap_or(wire.interchain_contacts.len());
            wire.total_interchain_contacts = Some(total);
            let exceeds_count = wire.interchain_contacts.len() > MAX_INLINE_MCP_INTERCHAIN_CONTACTS;
            let exceeds_escaped_frame = !exceeds_count
                && serde_json::to_vec(&wire).is_ok_and(|raw| {
                    estimated_text_content_frame_bytes(&raw) >= crate::MAX_MCP_RESPONSE_BYTES
                });
            if exceeds_count || exceeds_escaped_frame {
                let full_table_json = serde_json::to_string_pretty(&json!({
                    "accession": wire.accession,
                    "partner_accession": wire.partner_accession,
                    "interface_cutoff_a": wire.interface_cutoff_a,
                    "total_interchain_contacts": total,
                    "interchain_contacts": wire.interchain_contacts,
                }))?;
                wire.interchain_contacts_artifact_uri = self.register_text_artifact(
                    "interchain_contacts",
                    "application/json",
                    full_table_json,
                );
                if exceeds_count {
                    wire.interchain_contacts
                        .truncate(MAX_INLINE_MCP_INTERCHAIN_CONTACTS);
                    wire.interchain_contacts_truncated = true;
                }
            }
        }

        Ok(serde_json::to_value(&wire)?)
    }

    fn measure_staged_3d_geometry(
        &self,
        raw_handle: &str,
        contact_pairs: &[ResidueContactQuery],
        parsed_constellation: Option<&pvault_query::service::ConstellationSpec>,
        parsed_partner: Option<&PartnerGeometrySpec>,
    ) -> anyhow::Result<pvault_query::service::Geometry3dReportDto> {
        let parsed_ref = pvault_query::service::parse_staged_structure_ref(raw_handle)?;
        let effective_chain = pvault_query::service::merge_chain_selectors(None, parsed_ref.chain)?;
        let resolver = self.staged_structure_resolver.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "Staged structure handle '{}' cannot be resolved because no StagedStructureResolver is attached in this execution mode",
                parsed_ref.handle
            )
        })?;
        let bundle = resolver.resolve_staged_structure(parsed_ref.handle)?;
        let chain = bundle.select_chain(effective_chain)?;
        pvault_query::service::measure_staged_chain_geometry_with_partner(
            Some(parsed_ref.handle),
            &bundle,
            chain,
            contact_pairs,
            parsed_constellation,
            parsed_partner,
        )
    }
}

fn format_cluster_conservation_tsv(
    columns: &[ClusterColumnConservationRow],
    has_3d_mapping: bool,
) -> String {
    use core::fmt::Write as _;

    let bytes_per_row = if has_3d_mapping { 48 } else { 28 };
    let mut out = String::with_capacity(64 + columns.len().saturating_mul(bytes_per_row));
    if has_3d_mapping {
        out.push_str("col\taa\tocc\th_bits\tcons\tres_3d\thse_up\tdssp\tquadrant\n");
    } else {
        out.push_str("col\taa\tocc\th_bits\tcons\n");
    }
    for row in columns {
        if has_3d_mapping {
            if let Some(ctx3d) = row.context_3d {
                let _ = writeln!(
                    out,
                    "{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{}",
                    row.col_1based,
                    row.dominant_aa,
                    row.occupancy,
                    row.shannon_entropy_bits,
                    row.conservation,
                    ctx3d.residue_1based,
                    ctx3d.hse_up,
                    ctx3d.dssp,
                    ctx3d.quadrant.as_str()
                );
            } else {
                let _ = writeln!(
                    out,
                    "{}\t{}\t{:.3}\t{:.3}\t{:.3}\t\t\t\t",
                    row.col_1based,
                    row.dominant_aa,
                    row.occupancy,
                    row.shannon_entropy_bits,
                    row.conservation
                );
            }
        } else {
            let _ = writeln!(
                out,
                "{}\t{}\t{:.3}\t{:.3}\t{:.3}",
                row.col_1based,
                row.dominant_aa,
                row.occupancy,
                row.shannon_entropy_bits,
                row.conservation
            );
        }
    }
    out
}

fn measure_3d_geometry_by_accession<S: VaultStorage>(
    targets: &[(String, pvault_query::service::VaultService<S>)],
    acc: &str,
    contact_pairs: &[ResidueContactQuery],
    parsed_constellation: Option<&pvault_query::service::ConstellationSpec>,
    parsed_partner: Option<&PartnerGeometrySpec>,
) -> anyhow::Result<pvault_query::service::Geometry3dReportDto> {
    let mut last_err = None;
    for cand_svc in pvault_query::service::order_services_for_accession(targets, acc) {
        match cand_svc.measure_3d_by_accession_with_options(
            acc,
            contact_pairs.to_vec(),
            parsed_constellation.cloned(),
            parsed_partner.cloned(),
        ) {
            Ok(dto) => return Ok(dto),
            Err(e) => {
                if e.downcast_ref::<pvault_storage::p3d::GeometryCoordError>()
                    .is_some()
                {
                    return Err(e);
                }
                last_err = Some(e);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("3D structure not found for '{acc}'")))
}

fn map_cross_cluster_sdp_error(
    err: anyhow::Error,
    phy_opt: Option<&crate::protocol::PhylogenySliceSpec>,
) -> anyhow::Error {
    if let Some(rules) = phy_opt.and_then(|p| p.raw_sdp_rules.as_deref())
        && err.to_string().contains("Zero surviving sequences passed")
    {
        return anyhow::anyhow!(
            "SDP rules '{rules}' matched 0 surviving sequences across query-anchored clusters ({err})"
        );
    }
    err
}

struct SubcladeResponseFields<'a> {
    handle_id: Option<ResultSetHandleId>,
    tree: &'a PhylogeneticTree,
    target_node: TreeNodeId,
    subclade_seq_count: u64,
    asr: &'a pvault_query::reader::AncestralNodeReconstruction,
    convergence: Option<&'a ConvergenceReportDto>,
    exported: SubcladeExportArtifacts,
}

fn build_inline_convergence_preview(report: &ConvergenceReportDto, max_rows: usize) -> Value {
    let top_sites: Vec<Value> = report
        .top_convergent_sites
        .iter()
        .take(max_rows)
        .map(|s| {
            json!({
                "col_1based": s.col_1based,
                "o_c": s.observed_convergence,
                "e_c": s.expected_convergence,
                "omega_c_aa": s.omega_c_aa,
                "p_value": s.p_value,
                "q_value": s.q_value,
                "top_transitions": s.top_transitions.iter().take(2).collect::<Vec<_>>(),
            })
        })
        .collect();
    let top_pairs: Vec<Value> = report
        .top_convergent_branch_pairs
        .iter()
        .take(max_rows)
        .map(|p| {
            json!({
                "branch_a": p.branch_a_label,
                "branch_b": p.branch_b_label,
                "o_c": p.observed_convergence,
                "e_c": p.expected_convergence,
                "omega_c_aa": p.omega_c_aa,
                "p_value": p.p_value,
                "q_value": p.q_value,
            })
        })
        .collect();
    let rs = &report.rate_shift;
    let top_rs: Vec<Value> = rs
        .top_rate_shift_sites
        .iter()
        .take(max_rows)
        .map(|r| {
            json!({
                "col_1based": r.col_1based,
                "q_k": r.type1_posterior_q,
                "rate_a": r.clade_a_rate,
                "rate_b": r.clade_b_rate,
                "is_type2_radical_shift": r.is_type2_radical_shift,
                "type2_posterior": r.type2_posterior,
            })
        })
        .collect();
    json!({
        "tested_site_count": report.tested_site_count,
        "eligible_branch_pair_count": report.eligible_branch_pair_count,
        "total_observed_convergence": report.total_observed_convergence,
        "total_expected_convergence": report.total_expected_convergence,
        "global_omega_c_aa": report.global_omega_c_aa,
        "top_convergent_sites": top_sites,
        "top_convergent_branch_pairs": top_pairs,
        "rate_shift": {
            "status": rs.status.as_str(),
            "clade_a": rs.clade_a_label,
            "clade_b": rs.clade_b_label,
            "clade_a_leaf_count": rs.clade_a_leaf_count,
            "clade_b_leaf_count": rs.clade_b_leaf_count,
            "theta_i_mle": rs.theta_i_mle,
            "theta_i_p_value": rs.theta_i_p_value,
            "tested_site_count": rs.tested_site_count,
            "significant_site_count": rs.significant_site_count,
            "top_rate_shift_sites": top_rs,
        }
    })
}

/// Progressively trims inline convergence preview rows if the serialized MCP frame approaches
/// the hard `< 16,384 B` ceiling (`INV-5.1`); full lossless tables remain in `artifact_uri`.
fn enforce_mcp_convergence_wire_ceiling(val: &mut Value, report: &ConvergenceReportDto) {
    const TARGET_CEILING: usize = 15_360;
    for max_rows in [5usize, 3, 1, 0] {
        if let Ok(bytes) = serde_json::to_vec(val)
            && estimated_text_content_frame_bytes(&bytes) < TARGET_CEILING
        {
            return;
        }
        if let Some(obj) = val.as_object_mut() {
            obj.insert(
                "convergence".to_owned(),
                build_inline_convergence_preview(report, max_rows),
            );
        }
    }
}

fn stamp_subclade_fields(obj: &mut serde_json::Map<String, Value>, f: &SubcladeResponseFields<'_>) {
    let seq_len = f.asr.ancestral_fasta_sequence.len();
    let seq_truncated = seq_len > 160;
    let seq_preview = if seq_truncated {
        format!("{}...", &f.asr.ancestral_fasta_sequence[..160])
    } else {
        f.asr.ancestral_fasta_sequence.clone()
    };
    let newick = f.tree.newick.as_str();
    let newick_bytes = newick.len();
    let newick_truncated = newick_bytes > 240;
    let newick_preview = if newick_truncated {
        format!("{}...", &newick[..240])
    } else {
        newick.to_owned()
    };

    if let Some(hid) = f.handle_id {
        obj.insert("handle_id".to_owned(), json!(hid));
    }
    obj.insert("algorithm".to_owned(), json!(f.tree.algorithm.as_str()));
    obj.insert("metric".to_owned(), json!(f.tree.metric.as_str()));
    obj.insert(
        "alignment_basis".to_owned(),
        json!(f.tree.alignment_basis.as_str()),
    );
    if let Some(sat) = f.tree.saturated_pair_fraction {
        obj.insert("saturated_pair_fraction".to_owned(), json!(sat));
    }
    if let Some(ll) = f.tree.log_likelihood {
        obj.insert("log_likelihood".to_owned(), json!(ll));
    }
    if let Some(alpha) = f.tree.gamma_alpha {
        obj.insert("gamma_alpha".to_owned(), json!(alpha));
    }
    obj.insert(
        "empirical_freqs_used".to_owned(),
        json!(f.tree.empirical_freqs_used),
    );
    if let Some(fb) = f.tree.ml_nni_fallback_reason {
        obj.insert("ml_nni_fallback_reason".to_owned(), json!(fb.as_str()));
    }
    obj.insert("outgroup_rooted".to_owned(), json!(f.tree.outgroup_rooted));
    if f.tree.outgroup_rooted {
        obj.insert(
            "outgroup_leaf_count".to_owned(),
            json!(f.tree.outgroup_leaf_count),
        );
    }
    obj.insert(
        "sampled_leaf_count".to_owned(),
        json!(f.tree.sampled_leaf_count),
    );
    obj.insert("node_id".to_owned(), json!(f.target_node.get()));
    obj.insert("subclade_seq_count".to_owned(), json!(f.subclade_seq_count));
    obj.insert("newick_preview".to_owned(), json!(newick_preview));
    obj.insert("newick_truncated".to_owned(), json!(newick_truncated));
    obj.insert("newick_bytes".to_owned(), json!(newick_bytes));
    obj.insert(
        "ancestral_reconstruction".to_owned(),
        json!({
            "node_id": f.asr.node_id.get(),
            "model": f.asr.model.as_str(),
            "mean_posterior_prob": f.asr.mean_posterior_prob,
            "ambiguous_column_count": f.asr.ambiguous_column_count,
            "ancestral_sequence_preview": seq_preview,
            "ancestral_sequence_truncated": seq_truncated,
            "ancestral_sequence_len": seq_len,
        }),
    );
    if let Some(conv) = f.convergence {
        obj.insert(
            "convergence".to_owned(),
            build_inline_convergence_preview(conv, 5),
        );
    }
    if let Some(ref uri) = f.exported.artifact_uri {
        obj.insert("artifact_uri".to_owned(), json!(uri));
    }
    if let Some(ref p) = f.exported.output_path {
        obj.insert("output_path".to_owned(), json!(p));
    }
    super::stamp_sunk_artifact_fields(obj, f.exported.download.as_ref());
    if let Some(n) = f.exported.exported_bytes {
        obj.insert("exported_bytes".to_owned(), json!(n));
    }
}

fn serialize_tree_nodes_for_export(tree: &PhylogeneticTree) -> (Vec<Value>, Vec<Value>) {
    let mut leaves = Vec::new();
    let mut internal_nodes = Vec::new();
    for n in &tree.nodes {
        match &n.kind {
            TreeNodeKind::Leaf(m) => {
                let mut leaf = json!({
                    "node_id": n.node_id.get(),
                    "accession": m.accession,
                    "taxon_label": m.taxon_label,
                    "pct_id_to_centroid": m.pct_id_to_centroid.get(),
                    "represented_seq_count": n.represented_seq_count,
                    "is_pinned_construct": m.is_pinned_construct,
                });
                if let Some(sid) = m.seq_id {
                    leaf["seq_id"] = json!(sid.get());
                }
                if let Some(qpid) = m.query_pct_id {
                    leaf["query_pct_id"] = json!(qpid.get());
                }
                leaves.push(leaf);
            }
            TreeNodeKind::Internal {
                dominant_tax_id,
                dominant_taxon_label,
                mean_pct_id,
                abayes_support,
                alrt_stat,
            } => {
                let mut entry = json!({
                    "node_id": n.node_id.get(),
                    "parent": n.parent.map(TreeNodeId::get),
                    "left_child": n.left_child.map(TreeNodeId::get),
                    "right_child": n.right_child.map(TreeNodeId::get),
                    "branch_length": n.branch_length,
                    "distance_from_root": n.distance_from_root,
                    "represented_seq_count": n.represented_seq_count,
                    "dominant_tax_id": dominant_tax_id.map(pvault_core::types::TaxId::get),
                    "dominant_taxon_label": dominant_taxon_label,
                    "mean_pct_id": mean_pct_id.get(),
                });
                if let Some(sup) = abayes_support {
                    entry["abayes_support"] = json!(sup);
                }
                if let Some(alrt) = alrt_stat {
                    entry["alrt_stat"] = json!(alrt);
                }
                internal_nodes.push(entry);
            }
        }
    }
    (leaves, internal_nodes)
}

fn build_subclade_export_bytes(
    output_path: Option<&str>,
    vault: &str,
    cluster_id: u32,
    handle_id: Option<ResultSetHandleId>,
    tree: &PhylogeneticTree,
    asr: &pvault_query::reader::AncestralNodeReconstruction,
    convergence: Option<&ConvergenceReportDto>,
) -> anyhow::Result<Vec<u8>> {
    let newick = tree.newick.as_str();
    let sampled_leaf_count = tree.sampled_leaf_count;
    let lower_ext = output_path
        .and_then(|p| std::path::Path::new(p).extension())
        .and_then(std::ffi::OsStr::to_str)
        .map(str::to_ascii_lowercase);
    match lower_ext.as_deref() {
        Some("nwk" | "newick") => Ok(format!("{newick}\n").into_bytes()),
        Some("fa" | "fasta") => Ok(format!(
            ">cluster_{cluster_id}_node_{} model={} mean_posterior={:.4}\n{}\n",
            asr.node_id.get(),
            asr.model.as_str(),
            asr.mean_posterior_prob,
            asr.ancestral_fasta_sequence
        )
        .into_bytes()),
        _ => {
            let fasta = format!(
                ">cluster_{cluster_id}_node_{} model={} mean_posterior={:.4}\n{}\n",
                asr.node_id.get(),
                asr.model.as_str(),
                asr.mean_posterior_prob,
                asr.ancestral_fasta_sequence
            );
            let (leaves, internal_nodes) = serialize_tree_nodes_for_export(tree);
            let ambiguous_columns = asr.ambiguous_columns();
            let mut bundle = json!({
                "vault": vault,
                "cluster_id": cluster_id,
                "handle_id": handle_id,
                "alignment_basis": tree.alignment_basis.as_str(),
                "algorithm": tree.algorithm.as_str(),
                "metric": tree.metric.as_str(),
                "empirical_freqs_used": tree.empirical_freqs_used,
                "outgroup_rooted": tree.outgroup_rooted,
                "sampled_leaf_count": sampled_leaf_count,
                "newick": newick,
                "leaves": leaves,
                "internal_nodes": internal_nodes,
                "ancestral_reconstruction": {
                    "node_id": asr.node_id.get(),
                    "model": asr.model.as_str(),
                    "mean_posterior_prob": asr.mean_posterior_prob,
                    "ambiguous_column_count": asr.ambiguous_column_count,
                    "ancestral_fasta_sequence": asr.ancestral_fasta_sequence,
                    "alt_all_fasta_sequence": asr.alt_all_fasta_sequence,
                    "alt_all_substituted_count": asr.alt_all_substituted_count,
                    "alt_all_criterion": asr.alt_all_criterion,
                    "ambiguous_columns": ambiguous_columns,
                    "ancestral_fasta": fasta,
                }
            });
            if let Some(sat) = tree.saturated_pair_fraction {
                bundle["saturated_pair_fraction"] = json!(sat);
            }
            if let Some(ll) = tree.log_likelihood {
                bundle["log_likelihood"] = json!(ll);
            }
            if let Some(alpha) = tree.gamma_alpha {
                bundle["gamma_alpha"] = json!(alpha);
            }
            if let Some(fb) = tree.ml_nni_fallback_reason {
                bundle["ml_nni_fallback_reason"] = json!(fb.as_str());
            }
            if let Some(conv) = convergence {
                bundle["convergence"] = serde_json::to_value(conv)?;
            }
            Ok(serde_json::to_vec_pretty(&bundle)?)
        }
    }
}

fn parse_mcp_residue_contact_pairs(
    raw_pairs: &[[usize; 2]],
) -> anyhow::Result<Vec<ResidueContactQuery>> {
    let mut contact_pairs = Vec::with_capacity(raw_pairs.len().min(16));
    for &[r1, r2] in raw_pairs.iter().take(16) {
        let p1 = u16::try_from(r1).map_err(|_| anyhow::anyhow!("Residue index {r1} > u16::MAX"))?;
        let p2 = u16::try_from(r2).map_err(|_| anyhow::anyhow!("Residue index {r2} > u16::MAX"))?;
        let pair = ResidueContactQuery::from_1based(p1, p2).ok_or_else(|| {
            anyhow::anyhow!("residue_pairs [{p1}, {p2}] must use 1-based residue indices (>= 1)")
        })?;
        contact_pairs.push(pair);
    }
    Ok(contact_pairs)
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

    fn build_mcp_server_with_tax(dir: &std::path::Path) -> McpServer<LocalMmapStorage> {
        let taxdump = dir.join("taxdump");
        std::fs::create_dir_all(&taxdump).expect("mkdir");
        std::fs::write(
            taxdump.join("nodes.dmp"),
            "1\t|\t1\t|\tno rank\t|\n\
             2759\t|\t1\t|\tsuperkingdom\t|\n\
             2763\t|\t2759\t|\tphylum\t|\n\
             130081\t|\t2763\t|\tspecies\t|\n\
             9606\t|\t2759\t|\tspecies\t|\n",
        )
        .expect("nodes");
        std::fs::write(
            taxdump.join("names.dmp"),
            "1\t|\troot\t|\t\t|\tscientific name\t|\n\
             2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
             2763\t|\tRhodophyta\t|\t\t|\tscientific name\t|\n\
             130081\t|\tGaldieria sulphuraria\t|\t\t|\tscientific name\t|\n\
             9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n",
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
                   #=GS A3 OS Galdieria sulphuraria (OX=130081)\n\
                   A1 MKVLCAIIVG\n\
                   A2 MKILCAIIVG\n\
                   A3 MKVLCAIIVA\n\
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
    fn inspect_cluster_emits_internal_tax_hint_on_empty_json_and_subclade_error() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut srv = build_mcp_server_with_tax(tmp.path());

        // 1. Standard inspect_cluster with tax_id=2763 -> member_count=0 + JSON "hint".
        let res_empty = srv
            .tool_inspect_cluster(&json!({
                "target": 0,
                "where": "tax_id=2763"
            }))
            .expect("standard empty inspect");
        assert_eq!(res_empty["member_count"], 0);
        let hint = res_empty["hint"]
            .as_str()
            .expect("hint must be attached on member_count == 0");
        assert!(hint.contains("TaxID 2763 (Rhodophyta)"), "hint={hint}");
        assert!(hint.contains("clade=2763"), "hint={hint}");

        // 2. slice_subclade=true with tax_id=2763 -> empty tree error with appended hint.
        let err_subclade = srv
            .tool_inspect_cluster(&json!({
                "target": 0,
                "where": "tax_id=2763",
                "slice_subclade": true
            }))
            .expect_err("empty subclade must fail");
        let msg = err_subclade.to_string();
        assert!(
            msg.contains("empty phylogenetic tree")
                && msg.contains("TaxID 2763 (Rhodophyta)")
                && msg.contains("use clade=2763 instead of tax_id=2763"),
            "msg={msg}"
        );

        // 3. Leaf species tax_id=9606 -> NO spurious hint on standard or slice_subclade=true.
        let res_leaf = srv
            .tool_inspect_cluster(&json!({
                "target": 0,
                "where": "tax_id=9606"
            }))
            .expect("leaf empty inspect");
        assert_eq!(res_leaf["member_count"], 0);
        assert!(res_leaf.get("hint").is_none());

        let err_leaf = srv
            .tool_inspect_cluster(&json!({
                "target": 0,
                "where": "tax_id=9606",
                "slice_subclade": true
            }))
            .expect_err("leaf empty subclade");
        assert!(!err_leaf.to_string().contains("internal taxonomy node"));

        // 4. Non-empty match (clade=2763) -> NO hint.
        let res_hit = srv
            .tool_inspect_cluster(&json!({
                "target": 0,
                "where": "clade=2763"
            }))
            .expect("clade inspect");
        assert_eq!(res_hit["member_count"], 3);
        assert!(res_hit.get("hint").is_none());
    }
}
