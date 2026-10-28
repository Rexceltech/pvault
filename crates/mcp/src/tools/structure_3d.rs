//! Cluster Inspection and 3D Backbone Geometry MCP Tools (`pvault_mcp::tools::structure_3d`).

use crate::McpServer;
use crate::protocol::{InspectClusterParams, Measure3dGeometryParams};
use pvault_core::types::{ClusterId, MemberPos};
use pvault_query::reader::ClusterSelector;
use pvault_query::service::{DEFAULT_HINGE_AMPLITUDE_RAD, Geometry3dQuery, ResidueContactQuery};
use pvault_storage::backend::VaultStorage;
use serde_json::{Value, json};

impl<S: VaultStorage> McpServer<S> {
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
        if let Some(ref mut sc) = dto.spatial_conservation {
            sc.top_surface_hotspots.truncate(3);
        }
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
}
