//! Cluster Inspection, Phylogenetic Subclade Slicing, and 3D Backbone Geometry MCP Tools (`pvault_mcp::tools::structure_3d`).

use crate::McpServer;
use crate::protocol::{InspectClusterParams, Measure3dGeometryParams};
use pvault_query::reader::{ClusterSelector, TreeBuildQuery, TreeNodeId, VaultTreeExt};
use pvault_query::service::{Geometry3dQuery, ResidueContactQuery};
use pvault_storage::backend::VaultStorage;
use serde_json::{Value, json};

impl<S: VaultStorage> McpServer<S> {
    /// Tool 4: `pvault_inspect_cluster`
    /// Uses `VaultService::inspect_cluster_filtered` backed by $O(1)$ per-`DeltaOp::Match` difference-array
    /// column profiles, and optionally slices a phylogenetic subclade (`slice_subclade`, `node_id`,
    /// `algorithm`, `asr_model`, `sdp_rules`, `max_leaves`) to mint a subclade `@h_xxxx` handle and
    /// reconstruct the ancestral sequence.
    pub(crate) fn tool_inspect_cluster(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: InspectClusterParams = serde_json::from_value(args.clone())?;
        let phy_opt = params.resolve_phylogeny_spec()?;
        let (concrete_vname, svc, cluster_id) = self.resolve_construct_vault_and_cluster(
            params.vault.as_deref(),
            params.cluster_id,
            params.family_name.as_deref(),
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
        let entry = self.store_handle_for_vault(reader, Some(concrete_vname), clade_bm.clone());

        let raw_out = output_path.map(str::trim).filter(|s| !s.is_empty());
        let export_artifact = if raw_out.is_some() || self.is_remote_http_transport() {
            let payload_bytes = build_subclade_export_bytes(
                raw_out,
                concrete_vname,
                cluster_id.get(),
                entry.handle_id,
                (&tree.newick, tree.sampled_leaf_count),
                &asr,
            )?;
            let exported_bytes = payload_bytes.len();
            let (out_path, download_url) = self.write_or_sink_artifact(raw_out, payload_bytes)?;
            Some((out_path, download_url, exported_bytes))
        } else {
            None
        };

        let mut dto =
            svc.inspect_cluster_filtered(ClusterSelector::ById(cluster_id), 3, Some(&clade_bm))?;
        dto.top_tax_ids.truncate(3);
        dto.most_conserved_columns.truncate(3);
        Self::trim_inspect_spatial_conservation(&mut dto, 1);
        let mut val = serde_json::to_value(dto)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("vault".to_owned(), json!(concrete_vname));
            obj.insert("handle_id".to_owned(), json!(entry.handle_id));
            obj.insert("algorithm".to_owned(), json!(phy.algorithm.as_str()));
            obj.insert(
                "sampled_leaf_count".to_owned(),
                json!(tree.sampled_leaf_count),
            );
            obj.insert("node_id".to_owned(), json!(target_node.get()));
            obj.insert(
                "subclade_seq_count".to_owned(),
                json!(entry.seq_bitmap.len()),
            );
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
            if let Some((out_path, download_url, exported_bytes)) = export_artifact {
                if let Some(p) = out_path {
                    obj.insert("output_path".to_owned(), json!(p));
                }
                if let Some(url) = download_url {
                    obj.insert("download_url".to_owned(), json!(url));
                }
                obj.insert("exported_bytes".to_owned(), json!(exported_bytes));
            }
        }
        Ok(val)
    }

    fn trim_inspect_spatial_conservation(
        dto: &mut pvault_query::service::ClusterInspectionDto,
        max_hotspots: usize,
    ) {
        if let Some(ref mut sc) = dto.spatial_conservation {
            sc.top_surface_hotspots.truncate(max_hotspots);
            sc.surface_aggregation_patches.clear();
            sc.surface_aggregation_patch_total_count = 0;
            sc.folded_surface_residues_count = 0;
            sc.disulfide_pairs.clear();
            sc.disulfide_pairs_total_count = 0;
            sc.exposed_free_cysteines.clear();
            sc.exposed_free_cysteines_total_count = 0;
            sc.buried_free_cysteines_count = 0;
            sc.metal_coordinated_cysteines_count = 0;
            sc.electrostatic_patches.clear();
            sc.electrostatic_patch_total_count = 0;
            sc.dipole_moment_debye = 0.0;
            sc.dipole_per_100aa = 0.0;
            sc.high_viscosity_dipole_risk = false;
            sc.isoelectric_point_3d = None;
            sc.protected_interface_residues_count = 0;
        }
    }

    /// Tool 5: `pvault_measure_3d_geometry`
    /// Uses local anchored `NeRF` segment reconstruction
    /// via `VaultService::measure_3d_geometry` or `measure_3d_by_accession`, returning Kabsch TM-score
    /// and superposition-free Cα lDDT, with optional 2-stage 3D constellation filtering (`constellation`, `where`)
    /// and optional PDB file export (`output_pdb_path`, `state_idx`).
    pub(crate) fn tool_measure_3d_geometry(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: Measure3dGeometryParams = serde_json::from_value(args.clone())?;
        let raw_constellation = params
            .constellation
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let has_single_target = params.seq_id.is_some()
            || params
                .accession
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());

        if !has_single_target && let Some(const_str) = raw_constellation {
            return self.measure_batch_constellation_geometry(&params, const_str);
        }

        let resolved = self.resolve_vault_targets(params.vault.as_deref())?;
        let contact_pairs = parse_mcp_residue_contact_pairs(&params.residue_pairs)?;
        let parsed_constellation = raw_constellation
            .map(pvault_query::service::ConstellationSpec::parse)
            .transpose()?;
        let target = params.resolve_target()?;
        let (svc, mut dto) = match target {
            pvault_query::service::Measure3dTarget::BySeqId(seq_id) => {
                if resolved.targets.len() > 1 {
                    anyhow::bail!(
                        "Vault-local numeric seq_id selector requires a single concrete .pvault target"
                    );
                }
                let svc = self.service_for_vault(params.vault.as_deref())?;
                let mut query = Geometry3dQuery::new(seq_id, contact_pairs);
                query.constellation = parsed_constellation;
                let dto = svc.measure_3d_geometry(&query)?;
                (svc, dto)
            }
            pvault_query::service::Measure3dTarget::ByAccession(ref acc) => {
                measure_3d_geometry_by_accession(
                    &resolved.targets,
                    acc,
                    &contact_pairs,
                    parsed_constellation.as_ref(),
                )?
            }
        };
        if let Some(ref mut sc) = dto.spatial_conservation {
            sc.top_surface_hotspots.truncate(3);
            sc.surface_aggregation_patches.truncate(2);
            sc.exposed_free_cysteines.truncate(2);
        }

        let mut val = serde_json::to_value(&dto)?;
        let wants_pdb = params.export_pdb
            || params
                .output_pdb_path
                .as_deref()
                .is_some_and(|p| !p.trim().is_empty());
        if wants_pdb {
            let pdb_text = match target {
                pvault_query::service::Measure3dTarget::BySeqId(seq_id) => {
                    svc.export_sequence_pdb(seq_id, params.state_idx)?
                }
                pvault_query::service::Measure3dTarget::ByAccession(ref acc) => {
                    export_sequence_pdb_by_accession(&resolved.targets, acc, params.state_idx)?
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
            val["exported_state_idx"] = json!(params.state_idx);
        }
        Ok(val)
    }

    fn measure_batch_constellation_geometry(
        &mut self,
        params: &Measure3dGeometryParams,
        const_str: &str,
    ) -> anyhow::Result<Value> {
        let spec = pvault_query::service::ConstellationSpec::parse(const_str)?;
        let (concrete_vname, svc) = self.resolve_smart_primary_vault(
            params.vault.as_deref(),
            None,
            params.where_clause.as_deref(),
        )?;
        let concrete_vault_opt = Some(concrete_vname.as_str());
        let (where_spec, _) = self.resolve_where_spec(
            params.where_clause.as_deref(),
            svc.reader(),
            concrete_vault_opt,
        )?;
        let res = svc.measure_3d_constellation_batch_expr(&spec, const_str, &where_spec.expr, 8)?;
        let entry =
            self.store_handle_for_vault(svc.reader(), concrete_vault_opt, res.matched_bitmap);
        Ok(json!({
            "handle_id": entry.handle_id,
            "vault": entry.vault_name,
            "constellation": res.dto.constellation,
            "candidate_seq_count": res.dto.candidate_seq_count,
            "stage1_passed_count": res.dto.stage1_passed_count,
            "matched_seq_count": res.dto.matched_seq_count,
            "matched_cluster_count": entry.cluster_bitmap.len(),
            "hits": res.dto.hits,
        }))
    }
}

fn measure_3d_geometry_by_accession<S: VaultStorage>(
    targets: &[(String, pvault_query::service::VaultService<S>)],
    acc: &str,
    contact_pairs: &[ResidueContactQuery],
    parsed_constellation: Option<&pvault_query::service::ConstellationSpec>,
) -> anyhow::Result<(
    pvault_query::service::VaultService<S>,
    pvault_query::service::Geometry3dReportDto,
)> {
    let mut last_err = None;
    for cand_svc in pvault_query::service::order_services_for_accession(targets, acc) {
        match cand_svc.measure_3d_by_accession_with_constellation(
            acc,
            contact_pairs.to_vec(),
            parsed_constellation.cloned(),
        ) {
            Ok(dto) => return Ok((cand_svc.clone(), dto)),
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

fn export_sequence_pdb_by_accession<S: VaultStorage>(
    targets: &[(String, pvault_query::service::VaultService<S>)],
    acc: &str,
    state_idx: u16,
) -> anyhow::Result<String> {
    let mut last_err = None;
    for cand_svc in pvault_query::service::order_services_for_accession(targets, acc) {
        match cand_svc.export_pdb_by_accession(acc, state_idx) {
            Ok(pdb) => return Ok(pdb),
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
    handle_id: crate::handle_store::ResultSetHandleId,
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
