//! Cluster Inspection, Phylogenetic Subclade Slicing, and 3D Backbone Geometry MCP Tools (`pvault_mcp::tools::structure_3d`).

use crate::McpServer;
use crate::protocol::{InspectClusterParams, Measure3dGeometryParams, deserialize_mcp_params};
use pvault_query::reader::{ClusterSelector, TreeBuildQuery, TreeNodeId, VaultTreeExt};
use pvault_query::service::{Geometry3dQuery, Measure3dGeometryReportWireDto, ResidueContactQuery};
use pvault_storage::backend::VaultStorage;
use serde_json::{Value, json};

struct SubcladeExportArtifacts {
    artifact_uri: Option<String>,
    output_path: Option<String>,
    download_url: Option<String>,
    exported_bytes: Option<usize>,
}

impl<S: VaultStorage> McpServer<S> {
    /// Tool 4: `pvault_inspect_cluster`
    /// Uses `VaultService::inspect_cluster_filtered` backed by $O(1)$ per-`DeltaOp::Match` difference-array
    /// column profiles, and optionally slices a phylogenetic subclade (`slice_subclade`, `node_id`,
    /// `sdp_rules`) using locked opinionated defaults (`algorithm=nj`, `asr_model=lg`, `max_leaves=32`)
    /// to mint a subclade `@h_xxxx` handle and reconstruct the ancestral sequence.
    pub(crate) fn tool_inspect_cluster(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: InspectClusterParams = deserialize_mcp_params("pvault_inspect_cluster", args)?;
        let (cluster_id_opt, family_name_opt) = params.resolve_target()?;
        let phy_opt = params.resolve_phylogeny_spec()?;
        let (concrete_vname, svc, cluster_id) = self.resolve_construct_vault_and_cluster(
            params.vault.as_deref(),
            cluster_id_opt,
            family_name_opt,
            None,
            params.where_clause.as_deref(),
        )?;
        let concrete_vault_opt = Some(concrete_vname.as_str());
        let selector = ClusterSelector::ById(cluster_id);
        let where_bm = self.resolve_optional_where_bitmap(
            params.where_clause.as_deref(),
            &svc,
            concrete_vault_opt,
        )?;

        if let Some(phy) = phy_opt {
            return self.inspect_cluster_subclade_slice(
                &svc,
                &concrete_vname,
                cluster_id,
                where_bm,
                &phy,
                params.output_path.as_deref(),
            );
        }

        let mut dto = svc.inspect_cluster_filtered(selector, 5, where_bm.as_ref())?;
        dto.top_tax_ids.truncate(5);
        Self::trim_inspect_spatial_conservation(&mut dto, 3);
        let mut val = serde_json::to_value(dto)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("vault".to_owned(), json!(concrete_vname));
        }
        Ok(val)
    }

    fn inspect_cluster_subclade_slice(
        &mut self,
        svc: &pvault_query::service::VaultService<S>,
        concrete_vname: &str,
        cluster_id: pvault_core::types::ClusterId,
        mut where_bm: Option<roaring::RoaringBitmap>,
        phy: &crate::protocol::PhylogenySliceSpec,
        output_path: Option<&str>,
    ) -> anyhow::Result<Value> {
        let reader = svc.reader();
        let cluster_id = reader.resolve_cluster(ClusterSelector::ById(cluster_id))?;
        if !phy.sdp_constraints.is_empty() {
            let sdp_bm = svc.filter_cluster_by_column_constraints(
                ClusterSelector::ById(cluster_id),
                where_bm.as_ref(),
                &phy.sdp_constraints,
            )?;
            where_bm = Some(sdp_bm);
        }
        let mut tree_query = TreeBuildQuery::new(cluster_id);
        tree_query.filtered_seqs = where_bm.as_ref();
        tree_query.algorithm = phy.algorithm;
        tree_query.max_leaves = phy.max_leaves;

        let tree = reader.compute_cluster_phylogeny(&tree_query)?;
        let target_node = phy.node_id.or(tree.root).unwrap_or(TreeNodeId::ROOT_ZERO);
        let clade_bm = tree
            .clade_bitmap(target_node)
            .ok_or_else(|| anyhow::anyhow!("Invalid phylogenetic TreeNodeId"))?;
        let asr = tree.reconstruct_ancestral_node(target_node, phy.asr_model)?;
        let seq_len = asr.ancestral_fasta_sequence.len();
        let seq_truncated = seq_len > 160;
        let seq_preview = if seq_truncated {
            format!("{}...", &asr.ancestral_fasta_sequence[..160])
        } else {
            asr.ancestral_fasta_sequence.clone()
        };
        let newick_bytes = tree.newick.len();
        let newick_truncated = newick_bytes > 240;
        let newick_preview = if newick_truncated {
            format!("{}...", &tree.newick[..240])
        } else {
            tree.newick.clone()
        };
        let entry = self.store_handle_for_service(svc, Some(concrete_vname), clade_bm.clone());
        let handle_id = entry.as_ref().map(|e| e.handle_id);
        let subclade_seq_count = entry
            .as_ref()
            .map_or(clade_bm.len(), |e| e.seq_bitmap.len());

        let exported = self.materialize_subclade_export_artifact(
            concrete_vname,
            cluster_id.get(),
            handle_id,
            (&tree.newick, tree.sampled_leaf_count),
            &asr,
            output_path,
        )?;

        let mut dto =
            svc.inspect_cluster_filtered(ClusterSelector::ById(cluster_id), 3, Some(&clade_bm))?;
        dto.top_tax_ids.truncate(3);
        dto.most_conserved_columns.truncate(3);
        Self::trim_inspect_spatial_conservation(&mut dto, 1);
        let mut val = serde_json::to_value(dto)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("vault".to_owned(), json!(concrete_vname));
            if let Some(hid) = handle_id {
                obj.insert("handle_id".to_owned(), json!(hid));
            }
            obj.insert("algorithm".to_owned(), json!(phy.algorithm.as_str()));
            obj.insert(
                "sampled_leaf_count".to_owned(),
                json!(tree.sampled_leaf_count),
            );
            obj.insert("node_id".to_owned(), json!(target_node.get()));
            obj.insert("subclade_seq_count".to_owned(), json!(subclade_seq_count));
            obj.insert("newick_preview".to_owned(), json!(newick_preview));
            obj.insert("newick_truncated".to_owned(), json!(newick_truncated));
            obj.insert("newick_bytes".to_owned(), json!(newick_bytes));
            obj.insert(
                "ancestral_reconstruction".to_owned(),
                json!({
                    "node_id": asr.node_id.get(),
                    "model": asr.model.as_str(),
                    "mean_posterior_prob": asr.mean_posterior_prob,
                    "ambiguous_column_count": asr.ambiguous_column_count,
                    "ancestral_sequence_preview": seq_preview,
                    "ancestral_sequence_truncated": seq_truncated,
                    "ancestral_sequence_len": seq_len,
                }),
            );
            if let Some(uri) = exported.artifact_uri {
                obj.insert("artifact_uri".to_owned(), json!(uri));
            }
            if let Some(p) = exported.output_path {
                obj.insert("output_path".to_owned(), json!(p));
            }
            if let Some(url) = exported.download_url {
                obj.insert("download_url".to_owned(), json!(url));
            }
            if let Some(n) = exported.exported_bytes {
                obj.insert("exported_bytes".to_owned(), json!(n));
            }
        }
        Ok(val)
    }

    fn materialize_subclade_export_artifact(
        &mut self,
        concrete_vname: &str,
        cluster_id: u32,
        handle_id: Option<crate::handle_store::ResultSetHandleId>,
        tree_meta: (&str, u16),
        asr: &pvault_query::reader::AncestralNodeReconstruction,
        output_path: Option<&str>,
    ) -> anyhow::Result<SubcladeExportArtifacts> {
        let bundle_json_bytes = build_subclade_export_bytes(
            None,
            concrete_vname,
            cluster_id,
            handle_id,
            tree_meta,
            asr,
        )?;
        let artifact_uri = self.register_text_artifact(
            "subclade_bundle",
            "application/json",
            String::from_utf8_lossy(&bundle_json_bytes).into_owned(),
        );
        let raw_out = output_path.map(str::trim).filter(|s| !s.is_empty());
        if raw_out.is_some() || self.is_remote_http_transport() {
            let payload_bytes = if raw_out.is_none() {
                bundle_json_bytes
            } else {
                build_subclade_export_bytes(
                    raw_out,
                    concrete_vname,
                    cluster_id,
                    handle_id,
                    tree_meta,
                    asr,
                )?
            };
            let exported_bytes = payload_bytes.len();
            let (out_path, download_url) = self.write_or_sink_artifact(raw_out, payload_bytes)?;
            Ok(SubcladeExportArtifacts {
                artifact_uri,
                output_path: out_path,
                download_url,
                exported_bytes: Some(exported_bytes),
            })
        } else {
            Ok(SubcladeExportArtifacts {
                artifact_uri,
                output_path: None,
                download_url: None,
                exported_bytes: None,
            })
        }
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
    /// residue contact distances, and optional single-structure 3D constellation verification.
    pub(crate) fn tool_measure_3d_geometry(&self, args: &Value) -> anyhow::Result<Value> {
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
                svc.measure_3d_geometry(&query)?
            }
            pvault_query::service::Measure3dTarget::ByAccession(ref acc)
                if pvault_query::service::looks_like_staged_structure_handle(acc) =>
            {
                self.measure_staged_3d_geometry(acc, &contact_pairs, parsed_constellation.as_ref())?
            }
            pvault_query::service::Measure3dTarget::ByAccession(ref acc) => {
                let resolved = self.resolve_vault_targets(params.vault.as_deref())?;
                measure_3d_geometry_by_accession(
                    &resolved.targets,
                    acc,
                    &contact_pairs,
                    parsed_constellation.as_ref(),
                )?
            }
        };
        let mut wire = Measure3dGeometryReportWireDto::from_geometry_report(&dto);
        if let Some(ref mut sg) = wire.surface_geometry {
            sg.truncate_exposed_free_cysteines(2);
            sg.ambiguous_cryoem_disulfide_pairs.truncate(2);
        }

        Ok(serde_json::to_value(&wire)?)
    }

    fn measure_staged_3d_geometry(
        &self,
        raw_handle: &str,
        contact_pairs: &[ResidueContactQuery],
        parsed_constellation: Option<&pvault_query::service::ConstellationSpec>,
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
        pvault_query::service::measure_staged_chain_geometry(
            chain,
            contact_pairs,
            parsed_constellation,
        )
    }
}

fn measure_3d_geometry_by_accession<S: VaultStorage>(
    targets: &[(String, pvault_query::service::VaultService<S>)],
    acc: &str,
    contact_pairs: &[ResidueContactQuery],
    parsed_constellation: Option<&pvault_query::service::ConstellationSpec>,
) -> anyhow::Result<pvault_query::service::Geometry3dReportDto> {
    let mut last_err = None;
    for cand_svc in pvault_query::service::order_services_for_accession(targets, acc) {
        match cand_svc.measure_3d_by_accession_with_constellation(
            acc,
            contact_pairs.to_vec(),
            parsed_constellation.cloned(),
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

fn build_subclade_export_bytes(
    output_path: Option<&str>,
    vault: &str,
    cluster_id: u32,
    handle_id: Option<crate::handle_store::ResultSetHandleId>,
    (newick, sampled_leaf_count): (&str, u16),
    asr: &pvault_query::reader::AncestralNodeReconstruction,
) -> anyhow::Result<Vec<u8>> {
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
            let bundle = json!({
                "vault": vault,
                "cluster_id": cluster_id,
                "handle_id": handle_id,
                "sampled_leaf_count": sampled_leaf_count,
                "newick": newick,
                "ancestral_reconstruction": {
                    "node_id": asr.node_id.get(),
                    "model": asr.model.as_str(),
                    "mean_posterior_prob": asr.mean_posterior_prob,
                    "ambiguous_column_count": asr.ambiguous_column_count,
                    "ancestral_fasta_sequence": asr.ancestral_fasta_sequence,
                    "ancestral_fasta": fasta,
                }
            });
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
