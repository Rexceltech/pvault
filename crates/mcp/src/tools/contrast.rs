//! Contrastive Specificity-Determining Position (`SDP`) MCP Handler (`pvault_mcp::tools::contrast`,
//! Wave 2, `INV-CONTRAST-SDP-BOUNDED-5`, `INV-5.1`).

use crate::handle_store::{HandleQueryProvenance, ResultSetHandleId};
use crate::protocol::InspectClusterParams;
use crate::{MAX_MCP_RESPONSE_BYTES, McpServer};
use pvault_core::types::ClusterId;
use pvault_query::reader::{ClusterSelector, TransitiveClusterHit};
use pvault_query::service::{
    CladeContrastOutcome, ContrastCladesParams, CrossClusterAnchorOrigin,
    CrossClusterContrastRequest, SingleClusterContrastRequest, UnionClusterContrastRequest,
    VaultService, format_clade_contrast_tsv,
};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde_json::{Value, json};
use std::collections::HashMap;

fn estimated_wire_bytes(raw_json: &[u8]) -> usize {
    const ENVELOPE_HEADROOM: usize = 320;
    let escapes = raw_json
        .iter()
        .filter(|&&b| b == b'"' || b == b'\\' || b < 0x20)
        .count();
    raw_json.len() + escapes + ENVELOPE_HEADROOM
}

fn merge_provenance_cluster_hits(
    prov_a: &HandleQueryProvenance,
    prov_b: &HandleQueryProvenance,
) -> Vec<TransitiveClusterHit> {
    let mut by_cid: HashMap<u32, TransitiveClusterHit> = HashMap::new();
    for hit in prov_a
        .to_transitive_hits()
        .into_iter()
        .chain(prov_b.to_transitive_hits())
    {
        let key = hit.cluster_id.get();
        match by_cid.get(&key) {
            Some(existing) if existing.alignment_score >= hit.alignment_score => {}
            _ => {
                by_cid.insert(key, hit);
            }
        }
    }
    let mut merged: Vec<TransitiveClusterHit> = by_cid.into_values().collect();
    merged.sort_unstable_by(|a, b| {
        b.alignment_score
            .cmp(&a.alignment_score)
            .then_with(|| a.cluster_id.cmp(&b.cluster_id))
    });
    merged
}

fn build_cluster_bitmap_universe<S: VaultStorage>(
    svc: &VaultService<S>,
    cluster_bitmap: &RoaringBitmap,
) -> RoaringBitmap {
    let reader = svc.reader();
    let mut universe = RoaringBitmap::new();
    for raw_cid in cluster_bitmap {
        if let Some(cid) = ClusterId::new(raw_cid)
            && let Some(meta) = reader.cluster_meta(cid)
        {
            universe.insert_range(meta.seq_id_range());
        }
    }
    if let Some(umask) = svc.universe_mask() {
        universe &= umask;
    }
    universe
}

fn build_provenance_cluster_universe_bitmap<S: VaultStorage>(
    svc: &VaultService<S>,
    prov: &HandleQueryProvenance,
    effective_cluster_bitmap: &RoaringBitmap,
) -> RoaringBitmap {
    let reader = svc.reader();
    let mut universe = build_cluster_bitmap_universe(svc, effective_cluster_bitmap);
    for hit in prov.matched_clusters.iter() {
        if let Some(meta) = reader.cluster_meta(hit.cluster_id) {
            universe.insert_range(meta.seq_id_range());
        }
    }
    if let Some(umask) = svc.universe_mask() {
        universe &= umask;
    }
    universe
}

impl<S: VaultStorage> McpServer<S> {
    /// Handles `pvault_inspect_cluster(contrast_with=...)` enforcing the fail-closed dispatch matrix:
    /// 1. Raw cluster/family `target` + `contrast_with`: requires non-empty `where` (Group A).
    /// 2. Handle `target = @h_A` + Handle `contrast_with = @h_B`: enforces identical `vault_ptr`,
    ///    `AuditHandlePolicy`, and `HandleUniverseScope`, supporting shared-provenance cross-cluster
    ///    contrast or same-cluster single-cluster contrast (failing closed on mismatched/disjoint handles).
    /// 3. Handle `target = @h_A` + raw `WHERE` `contrast_with`: uses unambiguous provenance precedence
    ///    (`resolved_a.query_provenance.is_some()` -> cross-cluster over `prov_a.matched_clusters`,
    ///    else single-cluster if `effective_cluster_bitmap.len() == 1`).
    pub(super) fn tool_inspect_cluster_contrast(
        &mut self,
        params: &InspectClusterParams,
        contrast_raw: &str,
    ) -> anyhow::Result<Value> {
        let (cluster_id_opt, family_name_opt) = params.resolve_target()?;
        let where_trimmed = params
            .where_clause
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let (concrete_vname, outcome) = if let Some(target_str) = family_name_opt
            && ResultSetHandleId::looks_like_handle_token(target_str)
        {
            self.contrast_from_handle_target(params, target_str, where_trimmed, contrast_raw)?
        } else {
            let Some(where_a) = where_trimmed else {
                anyhow::bail!(
                    "Contrasting a raw cluster/family target requires both 'where' (Group A) and 'contrast_with' (Group B) so Group A is not contaminated by Group B; e.g. where=\"tax_clade = 'Bacteria'\", contrast_with=\"tax_clade = 'Eukaryota'\""
                );
            };
            self.contrast_from_raw_cluster_target(
                params,
                cluster_id_opt,
                family_name_opt,
                where_a,
                contrast_raw,
            )?
        };

        self.finalize_mcp_contrast_response(&concrete_vname, outcome, params.output_path.as_deref())
    }

    fn contrast_from_raw_cluster_target(
        &self,
        params: &InspectClusterParams,
        cluster_id_opt: Option<u32>,
        family_name_opt: Option<&str>,
        where_a: &str,
        contrast_raw: &str,
    ) -> anyhow::Result<(String, CladeContrastOutcome)> {
        let (concrete_vname, svc, cluster_id) = self.resolve_construct_vault_and_cluster(
            params.vault.as_deref(),
            cluster_id_opt,
            family_name_opt,
            None,
            Some(where_a),
        )?;
        let bm_a = self
            .resolve_optional_where_bitmap(Some(where_a), &svc, Some(concrete_vname.as_str()))?
            .ok_or_else(|| {
                anyhow::anyhow!("Contrast Group A ('{where_a}') resolved to empty filter")
            })?;

        let bm_b = if ResultSetHandleId::looks_like_handle_token(contrast_raw) {
            let resolved_b = self.resolve_handle_target_for_vault(
                Some(concrete_vname.as_str()),
                contrast_raw,
                None,
            )?;
            let expected_ptr = std::ptr::from_ref(svc.reader().as_ref()) as usize;
            if resolved_b.vault_ptr != expected_ptr {
                anyhow::bail!(
                    "Cross-vault contrast mismatch: target cluster belongs to vault '{concrete_vname}', while contrast_with handle {contrast_raw} belongs to vault '{}'",
                    resolved_b.vault_name
                );
            }
            let target_scope = if svc.universe_mask().is_some() {
                crate::handle_store::HandleUniverseScope::TierMasked
            } else {
                crate::handle_store::HandleUniverseScope::Unmasked
            };
            if resolved_b.universe_scope != target_scope {
                anyhow::bail!(
                    "Universe-scope contrast mismatch: handle {contrast_raw} has scope {:?}, while target vault '{concrete_vname}' has scope {:?}",
                    resolved_b.universe_scope,
                    target_scope
                );
            }
            resolved_b.effective_seq_bitmap
        } else {
            self.resolve_optional_where_bitmap(
                Some(contrast_raw),
                &svc,
                Some(concrete_vname.as_str()),
            )?
            .ok_or_else(|| {
                anyhow::anyhow!("Contrast Group B ('{contrast_raw}') resolved to empty filter")
            })?
        };

        let outcome =
            svc.contrast_single_cluster_with_full_sdps(&SingleClusterContrastRequest {
                selector: ClusterSelector::ById(cluster_id),
                group_a_seqs: &bm_a,
                group_b_seqs: &bm_b,
                group_a_label: where_a,
                group_b_label: contrast_raw,
                params: ContrastCladesParams::default(),
            })?;
        Ok((concrete_vname, outcome))
    }

    fn contrast_from_handle_target(
        &self,
        params: &InspectClusterParams,
        target_handle: &str,
        where_a_opt: Option<&str>,
        contrast_raw: &str,
    ) -> anyhow::Result<(String, CladeContrastOutcome)> {
        let resolved_a = self
            .resolve_handle_target_for_vault(params.vault.as_deref(), target_handle, where_a_opt)
            .map_err(|err| {
                self.enrich_empty_handle_where_error(params.vault.as_deref(), where_a_opt, err)
            })?;
        let label_a = match where_a_opt {
            Some(w) => format!("{target_handle} AND ({w})"),
            None => target_handle.to_owned(),
        };

        if ResultSetHandleId::looks_like_handle_token(contrast_raw) {
            return self.contrast_handle_against_handle(
                resolved_a,
                target_handle,
                &label_a,
                contrast_raw,
            );
        }
        self.contrast_handle_against_where(resolved_a, target_handle, &label_a, contrast_raw)
    }

    fn contrast_handle_against_handle(
        &self,
        resolved_a: super::ResolvedHandleTarget<S>,
        target_handle: &str,
        label_a: &str,
        contrast_raw: &str,
    ) -> anyhow::Result<(String, CladeContrastOutcome)> {
        let resolved_b = self.resolve_handle_target_for_vault(
            Some(resolved_a.vault_name.as_str()),
            contrast_raw,
            None,
        )?;
        if resolved_a.vault_ptr != resolved_b.vault_ptr {
            anyhow::bail!(
                "Cross-vault contrast mismatch: {target_handle} belongs to vault '{}', while {contrast_raw} belongs to vault '{}'",
                resolved_a.vault_name,
                resolved_b.vault_name
            );
        }
        if resolved_a.universe_scope != resolved_b.universe_scope {
            anyhow::bail!(
                "Universe-scope contrast mismatch (INV-MCP-HANDLE-TIER-ISOLATION-2): {target_handle} ({:?}) and {contrast_raw} ({:?}) were minted on different vault tiers",
                resolved_a.universe_scope,
                resolved_b.universe_scope
            );
        }

        if let (Some(prov_a), Some(prov_b)) = (
            resolved_a.query_provenance.as_ref(),
            resolved_b.query_provenance.as_ref(),
        ) && prov_a.query_residues == prov_b.query_residues
            && prov_a.query_states_3di.as_deref() == prov_b.query_states_3di.as_deref()
        {
            let merged_hits = merge_provenance_cluster_hits(prov_a, prov_b);
            let anchor_3d_owned = prov_a.build_anchor_3d();
            let anchor_3d = anchor_3d_owned
                .as_ref()
                .map(crate::handle_store::ProvenanceAnchor3d::as_anchor_3d);
            let outcome = resolved_a.svc.contrast_cross_cluster_with_full_sdps(
                &CrossClusterContrastRequest {
                    query_residues: &prov_a.query_residues,
                    query_label: prov_a.query_label(),
                    matched_clusters: &merged_hits,
                    group_a_seqs: &resolved_a.effective_seq_bitmap,
                    group_b_seqs: &resolved_b.effective_seq_bitmap,
                    group_a_label: label_a,
                    group_b_label: contrast_raw,
                    params: ContrastCladesParams::default(),
                    anchor_cluster_id: None,
                    anchor_origin: CrossClusterAnchorOrigin::ProvenanceQuery,
                    anchor_3d,
                },
            )?;
            return Ok((resolved_a.vault_name, outcome));
        }

        // Fast path: both handles map strictly to the exact same single cluster.
        if resolved_a.effective_cluster_bitmap.len() == 1
            && resolved_b.effective_cluster_bitmap.len() == 1
            && let (Some(cid_a), Some(cid_b)) = (
                resolved_a
                    .effective_cluster_bitmap
                    .iter()
                    .next()
                    .and_then(ClusterId::new),
                resolved_b
                    .effective_cluster_bitmap
                    .iter()
                    .next()
                    .and_then(ClusterId::new),
            )
            && cid_a == cid_b
        {
            let outcome = resolved_a.svc.contrast_single_cluster_with_full_sdps(
                &SingleClusterContrastRequest {
                    selector: ClusterSelector::ById(cid_a),
                    group_a_seqs: &resolved_a.effective_seq_bitmap,
                    group_b_seqs: &resolved_b.effective_seq_bitmap,
                    group_a_label: label_a,
                    group_b_label: contrast_raw,
                    params: ContrastCladesParams::default(),
                },
            )?;
            return Ok((resolved_a.vault_name, outcome));
        }

        // Multi-cluster union or disjoint handles (or mixed/mismatched provenance): auto-anchor
        // symmetrically over `group_a_seqs | group_b_seqs` with strict twilight-zone 3Di gating
        // (`INV-E64-UNION-AUTO-ANCHOR-4`, failing closed if either group has 0 admitted sequences).
        let outcome = resolved_a.svc.contrast_union_clusters_with_full_sdps(
            &UnionClusterContrastRequest {
                group_a_seqs: &resolved_a.effective_seq_bitmap,
                group_b_seqs: &resolved_b.effective_seq_bitmap,
                group_a_label: label_a,
                group_b_label: contrast_raw,
                explicit_anchor: None,
                params: ContrastCladesParams::default(),
            },
        )?;
        Ok((resolved_a.vault_name, outcome))
    }

    fn contrast_provenance_handle_against_where(
        &self,
        resolved_a: &super::ResolvedHandleTarget<S>,
        prov_a: &HandleQueryProvenance,
        target_handle: &str,
        label_a: &str,
        contrast_raw: &str,
    ) -> anyhow::Result<(String, CladeContrastOutcome)> {
        let universe_bm = build_provenance_cluster_universe_bitmap(
            &resolved_a.svc,
            prov_a,
            &resolved_a.effective_cluster_bitmap,
        );
        let where_b_bm = self
            .resolve_optional_where_bitmap(
                Some(contrast_raw),
                &resolved_a.svc,
                Some(resolved_a.vault_name.as_str()),
            )?
            .unwrap_or_else(|| universe_bm.clone());
        let bm_b = &universe_bm & &where_b_bm;
        if bm_b.is_empty() {
            let n_clusters = (prov_a.matched_clusters.len() as u64)
                .max(resolved_a.effective_cluster_bitmap.len());
            let hint = resolved_a
                .svc
                .internal_taxon_node_clade_hint_from_where(contrast_raw)
                .map_or_default(|h| h.format_error_suffix());
            anyhow::bail!(
                "contrast_with WHERE clause '{contrast_raw}' matched 0 sequences within {target_handle}'s {n_clusters} matched clusters{hint}"
            );
        }
        let cached_hits = prov_a.to_transitive_hits();
        let anchor_3d_owned = prov_a.build_anchor_3d();
        let anchor_3d = anchor_3d_owned
            .as_ref()
            .map(crate::handle_store::ProvenanceAnchor3d::as_anchor_3d);
        let outcome =
            resolved_a
                .svc
                .contrast_cross_cluster_with_full_sdps(&CrossClusterContrastRequest {
                    query_residues: &prov_a.query_residues,
                    query_label: prov_a.query_label(),
                    matched_clusters: &cached_hits,
                    group_a_seqs: &resolved_a.effective_seq_bitmap,
                    group_b_seqs: &bm_b,
                    group_a_label: label_a,
                    group_b_label: contrast_raw,
                    params: ContrastCladesParams::default(),
                    anchor_cluster_id: None,
                    anchor_origin: CrossClusterAnchorOrigin::ProvenanceQuery,
                    anchor_3d,
                })?;
        Ok((resolved_a.vault_name.clone(), outcome))
    }

    fn contrast_handle_against_where(
        &self,
        resolved_a: super::ResolvedHandleTarget<S>,
        target_handle: &str,
        label_a: &str,
        contrast_raw: &str,
    ) -> anyhow::Result<(String, CladeContrastOutcome)> {
        // Unambiguous provenance precedence (`resolved_a.query_provenance.is_some()`).
        if let Some(prov_a) = resolved_a.query_provenance.as_ref() {
            return self.contrast_provenance_handle_against_where(
                &resolved_a,
                prov_a,
                target_handle,
                label_a,
                contrast_raw,
            );
        }

        if resolved_a.effective_cluster_bitmap.len() > 1 {
            // Scope Group B strictly to the union of `@h_A`'s clusters (masked by `universe_mask`)
            // so raw `WHERE` contrast never leaks unrelated clusters from across the vault
            // (`INV-E64-UNION-AUTO-ANCHOR-4`).
            let universe_bm = build_cluster_bitmap_universe(
                &resolved_a.svc,
                &resolved_a.effective_cluster_bitmap,
            );
            let where_b_bm = self
                .resolve_optional_where_bitmap(
                    Some(contrast_raw),
                    &resolved_a.svc,
                    Some(resolved_a.vault_name.as_str()),
                )?
                .unwrap_or_else(|| universe_bm.clone());
            let bm_b = &universe_bm & &where_b_bm;
            if bm_b.is_empty() {
                let hint = resolved_a
                    .svc
                    .internal_taxon_node_clade_hint_from_where(contrast_raw)
                    .map_or_default(|h| h.format_error_suffix());
                anyhow::bail!(
                    "contrast_with WHERE clause '{contrast_raw}' matched 0 sequences within {target_handle}'s {} clusters{hint}",
                    resolved_a.effective_cluster_bitmap.len()
                );
            }
            let outcome = resolved_a.svc.contrast_union_clusters_with_full_sdps(
                &UnionClusterContrastRequest {
                    group_a_seqs: &resolved_a.effective_seq_bitmap,
                    group_b_seqs: &bm_b,
                    group_a_label: label_a,
                    group_b_label: contrast_raw,
                    explicit_anchor: None,
                    params: ContrastCladesParams::default(),
                },
            )?;
            return Ok((resolved_a.vault_name, outcome));
        }
        let cid_a = resolved_a
            .effective_cluster_bitmap
            .iter()
            .next()
            .and_then(ClusterId::new)
            .ok_or_else(|| anyhow::anyhow!("Handle {target_handle} has no valid cluster_id"))?;
        let bm_b = self
            .resolve_optional_where_bitmap(
                Some(contrast_raw),
                &resolved_a.svc,
                Some(resolved_a.vault_name.as_str()),
            )?
            .ok_or_else(|| {
                anyhow::anyhow!("Contrast Group B ('{contrast_raw}') resolved to empty filter")
            })?;
        let outcome = resolved_a.svc.contrast_single_cluster_with_full_sdps(
            &SingleClusterContrastRequest {
                selector: ClusterSelector::ById(cid_a),
                group_a_seqs: &resolved_a.effective_seq_bitmap,
                group_b_seqs: &bm_b,
                group_a_label: label_a,
                group_b_label: contrast_raw,
                params: ContrastCladesParams::default(),
            },
        )?;
        Ok((resolved_a.vault_name, outcome))
    }

    fn finalize_mcp_contrast_response(
        &mut self,
        concrete_vname: &str,
        outcome: CladeContrastOutcome,
        output_path: Option<&str>,
    ) -> anyhow::Result<Value> {
        let tsv_payload = format_clade_contrast_tsv(&outcome.all_ranked_sdps);
        let artifact_uri = self.register_text_artifact(
            "clade_contrast_sdps",
            "text/tab-separated-values",
            tsv_payload.clone(),
        );
        let raw_out = output_path.map(str::trim).filter(|s| !s.is_empty());
        let (out_path, download_url, exported_bytes) =
            if raw_out.is_some() || self.is_remote_http_transport() {
                let is_json = raw_out
                    .and_then(|p| std::path::Path::new(p).extension())
                    .and_then(std::ffi::OsStr::to_str)
                    .is_some_and(|e| e.eq_ignore_ascii_case("json"));
                let bytes = if is_json {
                    let mut full_report = outcome.report.clone();
                    full_report.top_sdps.clone_from(&outcome.all_ranked_sdps);
                    full_report.truncated = false;
                    serde_json::to_vec_pretty(&full_report)?
                } else {
                    tsv_payload.into_bytes()
                };
                let n = bytes.len();
                let (p, url) = self.write_or_sink_artifact(raw_out, bytes)?;
                (p, url, Some(n))
            } else {
                (None, None, None)
            };

        let mut report = outcome.report;
        Self::truncate_cross_cluster_telemetry_for_mcp(
            &mut report.cluster_alignments,
            &mut report.abstained_clusters,
        );
        let wire_limit = MAX_MCP_RESPONSE_BYTES.saturating_sub(256);
        loop {
            let mut val = serde_json::to_value(&report)?;
            if let Some(obj) = val.as_object_mut() {
                obj.insert("vault".to_owned(), json!(concrete_vname));
                if let Some(ref uri) = artifact_uri {
                    obj.insert("artifact_uri".to_owned(), json!(uri));
                }
                if let Some(ref p) = out_path {
                    obj.insert("output_path".to_owned(), json!(p));
                }
                if let Some(ref url) = download_url {
                    obj.insert("download_url".to_owned(), json!(url));
                }
                if let Some(n) = exported_bytes {
                    obj.insert("exported_bytes".to_owned(), json!(n));
                }
            }
            let bytes = serde_json::to_vec(&val)?;
            if estimated_wire_bytes(&bytes) < wire_limit || report.top_sdps.is_empty() {
                return Ok(val);
            }
            let next_len = (report.top_sdps.len() / 2).min(report.top_sdps.len().saturating_sub(1));
            report.top_sdps.truncate(next_len);
            report.truncated = true;
        }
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

    #[test]
    fn mcp_contrast_empty_group_appends_internal_tax_hint_only_for_internal_nodes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let taxdump = dir.path().join("taxdump");
        std::fs::create_dir_all(&taxdump).expect("mkdir");
        std::fs::write(
            taxdump.join("nodes.dmp"),
            "1\t|\t1\t|\tno rank\t|\n\
             2759\t|\t1\t|\tsuperkingdom\t|\n\
             2763\t|\t2759\t|\tphylum\t|\n\
             130081\t|\t2763\t|\tspecies\t|\n\
             33090\t|\t2759\t|\tkingdom\t|\n\
             3562\t|\t33090\t|\tspecies\t|\n\
             9606\t|\t2759\t|\tspecies\t|\n",
        )
        .expect("nodes");
        std::fs::write(
            taxdump.join("names.dmp"),
            "1\t|\troot\t|\t\t|\tscientific name\t|\n\
             2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
             2763\t|\tRhodophyta\t|\t\t|\tscientific name\t|\n\
             130081\t|\tGaldieria sulphuraria\t|\t\t|\tscientific name\t|\n\
             33090\t|\tViridiplantae\t|\t\t|\tscientific name\t|\n\
             3562\t|\tSpinacia oleracea\t|\t\t|\tscientific name\t|\n\
             9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n",
        )
        .expect("names");
        let pvtax_path = dir.path().join("tax.pvtax");
        let src = TaxonomyInputSource::detect(&taxdump).expect("detect");
        TaxPvtaxBuilder::build_to_file(&src, &pvtax_path, "2026_01").expect("pvtax");
        let tax_view = Arc::new(
            TaxPvtaxView::open(&pvtax_path, IntegrityPolicy::VerifyAllCrc32c).expect("open tax"),
        );

        let sto = "# STOCKHOLM 1.0\n\
                   #=GF ID TestContrast\n\
                   #=GF AC PF00016.1\n\
                   #=GS A1 OS Galdieria sulphuraria (OX=130081)\n\
                   #=GS B1 OS Spinacia oleracea (OX=3562)\n\
                   A1 MKVLCAIIVG\n\
                   B1 MKVLWAIIVG\n\
                   //\n";
        let pvault_path = dir.path().join("contrast.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("parse");
        writer.finish(&pvault_path).expect("finish");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&pvault_path).expect("open"))
                .expect("reader")
                .with_taxonomy(tax_view),
        );
        let mut srv = McpServer::with_shared(reader);

        // Internal node tax_id=2763 in Group A -> empty-group error includes clade=2763 hint.
        let err_int = srv
            .tool_inspect_cluster(&json!({
                "target": 0,
                "where": "tax_id=2763",
                "contrast_with": "clade=33090"
            }))
            .expect_err("empty group A");
        let msg_int = err_int.to_string();
        assert!(
            msg_int.contains("TaxID 2763 (Rhodophyta)")
                && msg_int.contains("use clade=2763 instead of tax_id=2763"),
            "msg={msg_int}"
        );

        // Species leaf node tax_id=9606 in Group A -> NO spurious internal-node hint.
        let err_leaf = srv
            .tool_inspect_cluster(&json!({
                "target": 0,
                "where": "tax_id=9606",
                "contrast_with": "clade=33090"
            }))
            .expect_err("empty leaf group A");
        assert!(!err_leaf.to_string().contains("internal taxonomy node"));
    }
}
