//! Motif/Homolog/3Di Search and Single-Vault/Federated Accession Lookup MCP Tools.

use super::is_pvault_lookup_record;
use crate::McpServer;
use crate::protocol::{
    LookupAccessionParams, McpLookupMode, SearchMode, SearchMotifOrHomologsParams,
    Structural3DiSortOrder,
};
use pvault_core::search::{
    CompositionBiasMode, EValueThreshold, HomologSearchPassMode, ScoringMode,
};
use pvault_core::types::{Residue, SeqId};
use pvault_query::dsl::{FilterPageRequest, FilterSortOrder};
use pvault_query::reader::{HomologSearchParams, LookupQuery, PrositeScanMode};
use pvault_query::service::{
    FederatedDedupMode, HomologClusterHitDto, HomologSortOrder, MetadataFilterSpec,
    P3dStructuralSearchHitDto, PrositeSampleHitDto, VaultService, federated_lookup,
    federated_resolve_domain_architecture, federated_search_3di_by_query_str,
    federated_search_homologs, federated_search_prosite,
};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde_json::{Value, json};
use std::num::NonZeroU32;

fn resolve_prosite_sort(raw: Option<&str>) -> anyhow::Result<FilterSortOrder> {
    let Some(s) = raw else {
        return Ok(FilterSortOrder::SeqIdAsc);
    };
    FilterSortOrder::parse_str(s)
        .ok_or_else(|| anyhow::anyhow!("Invalid sort order '{s}' for prosite_motif search"))
}

fn resolve_homolog_sort(raw: Option<&str>) -> anyhow::Result<HomologSortOrder> {
    let Some(s) = raw else {
        return Ok(HomologSortOrder::ScoreDesc);
    };
    HomologSortOrder::parse_str(s).ok_or_else(|| {
        anyhow::anyhow!(
            "Invalid sort order '{s}' for homolog_align search (expected 'score_desc', 'pct_id_desc', 'cov_desc', 'members_desc', 'len_asc', or 'len_desc')"
        )
    })
}

fn resolve_3di_sort(raw: Option<&str>) -> anyhow::Result<Structural3DiSortOrder> {
    let Some(s) = raw else {
        return Ok(Structural3DiSortOrder::TmScoreDesc);
    };
    Structural3DiSortOrder::parse_str(s).ok_or_else(|| {
        anyhow::anyhow!(
            "Invalid sort order '{s}' for structural_3di search (expected 'tm_score_desc', 'lddt_desc', 'bit_score_desc', 'evalue_asc', 'pct_id_3di_desc', 'pct_id_1d_desc', 'len_asc', or 'len_desc')"
        )
    })
}

fn build_homolog_search_params(
    params: &SearchMotifOrHomologsParams,
) -> HomologSearchParams<'static> {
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
    HomologSearchParams {
        min_pct_id,
        min_cov,
        max_e_value,
        comp_bias,
        scoring_mode,
        pass_mode,
        candidate_seqs: None,
    }
}

fn format_prosite_sample_hit(h: PrositeSampleHitDto) -> Option<Value> {
    let cid = h.cluster_id?;
    let mut obj = json!({
        "cluster_id": cid,
        "seq_id": h.seq_id,
        "accession": h.accession,
        "motif_spans": h.motif_spans,
    });
    if let Some(v) = h.vault {
        obj["vault"] = json!(v);
    }
    Some(obj)
}

fn format_homolog_cluster_hit(c: HomologClusterHitDto) -> Value {
    let mut obj = json!({
        "cluster_id": c.cluster_id,
        "alignment_score": c.alignment_score,
        "bit_score": c.bit_score,
        "e_value": c.e_value,
        "pct_id_to_query": c.pct_id_to_query,
        "core_pct_id": c.core_pct_id,
        "cov_query": c.cov_query,
        "member_count": c.member_count,
    });
    if let Some(v) = c.vault {
        obj["vault"] = json!(v);
    }
    obj
}

fn format_3di_search_hit(h: &P3dStructuralSearchHitDto) -> Value {
    json!({
        "chain_id": h.chain_id,
        "accession": h.accession,
        "secondary_accession": h.secondary_accession,
        "span_len": h.span_len,
        "mean_plddt": h.mean_plddt,
        "source": h.source,
        "license": h.license,
        "alignment_score": h.alignment_score,
        "bit_score": h.bit_score,
        "e_value": h.e_value,
        "pct_id_1d": h.pct_id_1d,
        "pct_id_3di": h.pct_id_3di,
        "cov_query": h.cov_query,
        "tm_score": h.tm_score,
        "lddt": h.lddt,
    })
}

fn run_mcp_search_prosite<S: VaultStorage>(
    svc: &VaultService<S>,
    params: &SearchMotifOrHomologsParams,
    filter: &MetadataFilterSpec,
    top_limit: NonZeroU32,
) -> anyhow::Result<(RoaringBitmap, Vec<Value>, &'static str)> {
    let sort_order = resolve_prosite_sort(params.sort.as_deref())?;
    let sorted_filter = filter
        .clone()
        .with_page(FilterPageRequest::default().with_sort(sort_order));
    let scan_mode = match params.prosite_scan_mode.as_deref() {
        Some("deep" | "member_verified") => PrositeScanMode::DeepClusterMembers,
        _ => PrositeScanMode::CentroidFast,
    };
    let res = svc.search_prosite_with_mode(
        &params.pattern_or_query_seq,
        &sorted_filter,
        top_limit,
        scan_mode,
    )?;
    let hits: Vec<Value> = res
        .dto
        .sample_hits
        .into_iter()
        .filter_map(format_prosite_sample_hit)
        .collect();
    Ok((res.matched_bitmap, hits, sort_order.as_str()))
}

fn run_mcp_search_homolog<S: VaultStorage>(
    svc: &VaultService<S>,
    params: &SearchMotifOrHomologsParams,
    filter: &MetadataFilterSpec,
    top_limit: NonZeroU32,
) -> anyhow::Result<(RoaringBitmap, Vec<Value>, &'static str)> {
    let sort_order = resolve_homolog_sort(params.sort.as_deref())?;
    let search_params = build_homolog_search_params(params);
    let mut res = svc.search_homologs_with_params(
        &params.pattern_or_query_seq,
        &search_params,
        filter,
        top_limit,
    )?;
    sort_order.sort_clusters(&mut res.dto.clusters);
    let hits: Vec<Value> = res
        .dto
        .clusters
        .into_iter()
        .map(format_homolog_cluster_hit)
        .collect();
    Ok((res.matched_bitmap, hits, sort_order.as_str()))
}

fn run_mcp_search_3di<S: VaultStorage>(
    svc: &VaultService<S>,
    params: &SearchMotifOrHomologsParams,
    filter: &MetadataFilterSpec,
    top_limit: NonZeroU32,
) -> anyhow::Result<(RoaringBitmap, Vec<Value>, &'static str)> {
    let sort_order = resolve_3di_sort(params.sort.as_deref())?;
    let mut hits_dto = svc.search_3di_by_query_str(&params.pattern_or_query_seq, 0, top_limit)?;
    sort_order.sort_hits(&mut hits_dto);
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
    if let Some(scope_bm) = svc.resolve_candidate_bitmap(filter)? {
        bm &= &scope_bm;
    }
    let hits: Vec<Value> = hits_dto.iter().map(format_3di_search_hit).collect();
    Ok((bm, hits, sort_order.as_str()))
}

impl<S: VaultStorage> McpServer<S> {
    /// Tool 2: `pvault_search_motif_or_homologs`
    pub(crate) fn tool_search_motif_or_homologs(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: SearchMotifOrHomologsParams = serde_json::from_value(args.clone())?;
        let top_limit = NonZeroU32::new(params.limit.map_or(10, |l| l.get().min(32)))
            .unwrap_or(NonZeroU32::MIN);

        let resolved = self.resolve_vault_targets(params.vault.as_deref())?;
        if resolved.targets.len() > 1 {
            return Self::search_motif_or_homologs_federated(
                &resolved.target_label,
                &resolved.targets,
                &params,
                top_limit,
            );
        }

        let (concrete_vname, svc) = self.resolve_smart_primary_vault(
            params.vault.as_deref(),
            None,
            params.where_clause.as_deref(),
        )?;
        let concrete_vault_opt = Some(concrete_vname.as_str());

        let (filter, _) = self.resolve_where_spec(
            params.where_clause.as_deref(),
            svc.reader(),
            concrete_vault_opt,
        )?;

        let (matched_seqs, top_hits, sort_str) = match params.mode {
            SearchMode::PrositeMotif => run_mcp_search_prosite(&svc, &params, &filter, top_limit)?,
            SearchMode::HomologAlign => run_mcp_search_homolog(&svc, &params, &filter, top_limit)?,
            SearchMode::Structural3Di => run_mcp_search_3di(&svc, &params, &filter, top_limit)?,
        };

        let entry = self.store_handle_for_vault(svc.reader(), concrete_vault_opt, matched_seqs);
        Ok(json!({
            "handle_id": entry.handle_id,
            "vault": entry.vault_name,
            "mode": params.mode.as_str(),
            "sort": sort_str,
            "matched_seq_count": entry.seq_bitmap.len(),
            "matched_cluster_count": entry.cluster_bitmap.len(),
            "returned_count": top_hits.len(),
            "top_hits": top_hits,
        }))
    }

    fn search_motif_or_homologs_federated(
        target_label: &str,
        targets: &[(String, VaultService<S>)],
        params: &SearchMotifOrHomologsParams,
        top_limit: NonZeroU32,
    ) -> anyhow::Result<Value> {
        let borrowed: Vec<(&str, VaultService<S>)> = targets
            .iter()
            .map(|(n, s)| (n.as_str(), s.clone()))
            .collect();
        let filter = MetadataFilterSpec::parse_where(params.where_clause.as_deref())?;

        match params.mode {
            SearchMode::PrositeMotif => {
                let sort_order = resolve_prosite_sort(params.sort.as_deref())?;
                let sorted_filter =
                    filter.with_page(FilterPageRequest::default().with_sort(sort_order));
                let scan_mode = match params.prosite_scan_mode.as_deref() {
                    Some("deep" | "member_verified") => PrositeScanMode::DeepClusterMembers,
                    _ => PrositeScanMode::CentroidFast,
                };
                let dto = federated_search_prosite(
                    &borrowed,
                    &params.pattern_or_query_seq,
                    &sorted_filter,
                    top_limit,
                    scan_mode,
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                )?;
                let top_hits: Vec<Value> = dto
                    .sample_hits
                    .into_iter()
                    .filter_map(format_prosite_sample_hit)
                    .collect();
                Ok(json!({
                    "handle_id": Value::Null,
                    "vault": target_label,
                    "mode": params.mode.as_str(),
                    "sort": sort_order.as_str(),
                    "matched_seq_count": dto.matched_seq_count,
                    "returned_count": top_hits.len(),
                    "top_hits": top_hits,
                }))
            }
            SearchMode::HomologAlign => {
                let sort_order = resolve_homolog_sort(params.sort.as_deref())?;
                let search_params = build_homolog_search_params(params);
                let mut dto = federated_search_homologs(
                    &borrowed,
                    &params.pattern_or_query_seq,
                    &search_params,
                    &filter,
                    top_limit,
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                )?;
                sort_order.sort_clusters(&mut dto.clusters);
                let top_hits: Vec<Value> = dto
                    .clusters
                    .into_iter()
                    .map(format_homolog_cluster_hit)
                    .collect();
                Ok(json!({
                    "handle_id": Value::Null,
                    "vault": target_label,
                    "mode": params.mode.as_str(),
                    "sort": sort_order.as_str(),
                    "matched_seq_count": dto.total_homolog_seqs,
                    "matched_cluster_count": dto.matched_cluster_count,
                    "returned_count": top_hits.len(),
                    "top_hits": top_hits,
                }))
            }
            SearchMode::Structural3Di => {
                let sort_order = resolve_3di_sort(params.sort.as_deref())?;
                let mut hits_dto = federated_search_3di_by_query_str(
                    &borrowed,
                    &params.pattern_or_query_seq,
                    0,
                    top_limit,
                )?;
                sort_order.sort_hits(&mut hits_dto);
                let top_hits: Vec<Value> = hits_dto.iter().map(format_3di_search_hit).collect();
                Ok(json!({
                    "handle_id": Value::Null,
                    "vault": target_label,
                    "mode": params.mode.as_str(),
                    "sort": sort_order.as_str(),
                    "matched_seq_count": top_hits.len(),
                    "returned_count": top_hits.len(),
                    "top_hits": top_hits,
                }))
            }
        }
    }

    /// Tool 6: `pvault_lookup_accession`
    pub(crate) fn tool_lookup_accession(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: LookupAccessionParams = serde_json::from_value(args.clone())?;
        let resolved = self.resolve_vault_targets(params.vault.as_deref())?;
        let is_federated = resolved.targets.len() > 1;
        let capped_limit =
            NonZeroU32::new(params.limit.get().min(if is_federated { 8 } else { 25 }))
                .unwrap_or(NonZeroU32::MIN);

        if is_federated {
            return Self::lookup_accession_federated(
                &resolved.target_label,
                &resolved.targets,
                &params,
                capped_limit,
            );
        }

        self.lookup_accession_single_vault(&params, capped_limit)
    }

    fn lookup_accession_federated(
        target_label: &str,
        targets: &[(String, VaultService<S>)],
        params: &LookupAccessionParams,
        capped_limit: NonZeroU32,
    ) -> anyhow::Result<Value> {
        let borrowed: Vec<(&str, VaultService<S>)> = targets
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
                "returned_count": arch.bricks.len(),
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

        Ok(json!({
            "handle_id": Value::Null,
            "vault": target_label,
            "matched_count": matched_count,
            "returned_count": previews.len(),
            "matches": previews,
        }))
    }

    fn lookup_accession_single_vault(
        &mut self,
        params: &LookupAccessionParams,
        capped_limit: NonZeroU32,
    ) -> anyhow::Result<Value> {
        if matches!(params.mode, McpLookupMode::DomainArchitecture) {
            let (concrete_vname, svc) =
                self.resolve_domain_capable_vault(params.vault.as_deref())?;
            let concrete_vault_opt = Some(concrete_vname.as_str());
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
                "returned_count": arch.bricks.len(),
                "domains": arch.bricks,
            }));
        }

        let (concrete_vname, svc) = self.resolve_primary_vault(params.vault.as_deref())?;
        let concrete_vault_opt = Some(concrete_vname.as_str());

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
            "returned_count": previews.len(),
            "matches": previews,
        }))
    }
}
