//! Cluster Inspection and 3D Backbone Geometry MCP Tools (`pvault_mcp::tools::structure_3d`).

use crate::McpServer;
use crate::protocol::{InspectClusterParams, Measure3dGeometryParams};
use pvault_core::types::MemberPos;
use pvault_query::service::{DEFAULT_HINGE_AMPLITUDE_RAD, Geometry3dQuery, ResidueContactQuery};
use pvault_storage::backend::VaultStorage;
use serde_json::{Value, json};

impl<S: VaultStorage> McpServer<S> {
    /// Tool 3: `pvault_inspect_cluster`
    /// Uses `VaultService::inspect_cluster_filtered` backed by $O(1)$ per-`DeltaOp::Match` difference-array
    /// column profiles.
    pub(crate) fn tool_inspect_cluster(&self, args: &Value) -> anyhow::Result<Value> {
        let params: InspectClusterParams = serde_json::from_value(args.clone())?;
        let (concrete_vname, svc) = self.resolve_smart_primary_vault(
            params.vault.as_deref(),
            params.family_name.as_deref(),
            params.where_clause.as_deref(),
        )?;
        let selector =
            Self::resolve_cluster_selector(params.cluster_id, params.family_name.as_deref())?;
        let where_bm = self.resolve_optional_where_bitmap(
            params.where_clause.as_deref(),
            &svc,
            Some(concrete_vname.as_str()),
        )?;

        let mut dto = svc.inspect_cluster_filtered(selector, 5, where_bm.as_ref())?;
        dto.top_tax_ids.truncate(5);
        if let Some(ref mut sc) = dto.spatial_conservation {
            sc.top_surface_hotspots.truncate(3);
        }
        let mut val = serde_json::to_value(dto)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("vault".to_owned(), json!(concrete_vname));
        }
        Ok(val)
    }

    /// Tool 4: `pvault_measure_3d_geometry`
    /// Uses local anchored `NeRF` segment reconstruction
    /// via `VaultService::measure_3d_geometry` or `measure_3d_by_accession`, returning Kabsch TM-score
    /// and superposition-free Cα lDDT, with optional PDB file export (`output_pdb_path`, `state_idx`).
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
        let mut dto = match target {
            pvault_query::service::Measure3dTarget::BySeqId(seq_id) => {
                let query =
                    Geometry3dQuery::new(seq_id, contact_pairs, DEFAULT_HINGE_AMPLITUDE_RAD);
                svc.measure_3d_geometry(&query)?
            }
            pvault_query::service::Measure3dTarget::ByAccession(ref acc) => {
                svc.measure_3d_by_accession(acc, contact_pairs, DEFAULT_HINGE_AMPLITUDE_RAD)?
            }
        };
        if let Some(ref mut sc) = dto.spatial_conservation {
            sc.top_surface_hotspots.truncate(3);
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
                    svc.export_pdb_by_accession(acc, params.state_idx)?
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
}
