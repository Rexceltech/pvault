//! Homolog/3Di Search and Single-Vault/Federated Accession Lookup MCP Tools.

use super::formatting::{
    InlineLookupFormatOptions, Ranked3DiHit, RankedHomologHit, RankedSearchHits,
    format_lookup_record_inline, serialize_ranked_search_hits, serialize_wide_lookup_records,
};
use super::{decode_seq_string, is_pvault_lookup_record};
use crate::McpServer;
use crate::protocol::{
    LookupAccessionParams, LookupProjectionMask, MAX_MCP_EXPORT_ROWS, McpExportSpec, McpLookupMode,
    SearchHomologsParams, SearchMode, SearchProjectionMask, Structural3DiSortOrder,
};
use pvault_core::search::{
    CompositionBiasMode, EValueThreshold, HomologSearchPassMode, ScoringMode,
};
use pvault_core::types::{P3dChainId, Residue, SeqId};
use pvault_query::reader::{HomologSearchParams as QueryHomologSearchParams, LookupQuery};
use pvault_query::service::{
    FederatedDedupMode, HomologSortOrder, MetadataFilterSpec, P3dStructuralSearchHitDto,
    VaultService, federated_lookup, federated_resolve_domain_architecture,
    federated_search_3di_by_query_str, federated_search_homologs,
};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde_json::{Value, json};
use std::num::NonZeroU32;

struct SearchExecutionOutcome {
    matched_seqs: RoaringBitmap,
    matched_seq_count: u64,
    matched_cluster_count: u64,
    sort_str: &'static str,
    hits: RankedSearchHits,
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

fn build_homolog_search_params(params: &SearchHomologsParams) -> QueryHomologSearchParams<'static> {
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
    QueryHomologSearchParams {
        min_pct_id,
        min_cov,
        max_e_value,
        comp_bias,
        scoring_mode,
        pass_mode,
        candidate_seqs: None,
        external_seed_centroids: &[],
    }
}

fn decode_3di_hit_sequence<S: VaultStorage>(
    svc: &VaultService<S>,
    h: &P3dStructuralSearchHitDto,
) -> Option<String> {
    if let Some(p3d) = svc.structure_vault()
        && let Some(cid) = P3dChainId::new(h.chain_id)
        && let Ok(chain) = p3d.load_chain(cid)
        && (h.accession.is_empty() || chain.accession == h.accession)
    {
        let seq_str: String = chain
            .residues
            .iter()
            .map(|r| char::from(r.to_ascii_upper()))
            .collect();
        return Some(seq_str);
    }
    svc.lookup(LookupQuery::ExactAccession(&h.accession))
        .ok()
        .and_then(|recs| recs.into_iter().next().map(|r| r.sequence))
}

fn collect_3di_hit_pvault_seq_ids<S: VaultStorage>(
    svc: &VaultService<S>,
    hit: &P3dStructuralSearchHitDto,
    scope_bm: Option<&RoaringBitmap>,
) -> Vec<u32> {
    let mut seq_ids = Vec::new();
    if let Some(cid) = P3dChainId::new(hit.chain_id)
        && let Some(sid) = svc.seq_id_for_p3d_chain(cid)
        && scope_bm.is_none_or(|scope| scope.contains(sid.get()))
    {
        seq_ids.push(sid.get());
        return seq_ids;
    }
    if let Ok(records) = svc.lookup(LookupQuery::ExactAccession(&hit.accession)) {
        for rec in &records {
            if is_pvault_lookup_record(svc.reader(), rec)
                && scope_bm.is_none_or(|scope| scope.contains(rec.seq_id))
                && !seq_ids.contains(&rec.seq_id)
            {
                seq_ids.push(rec.seq_id);
            }
        }
    }
    seq_ids
}

fn run_mcp_search_homolog<S: VaultStorage>(
    svc: &VaultService<S>,
    params: &SearchHomologsParams,
    filter: &MetadataFilterSpec,
    top_limit: NonZeroU32,
    need_sequences: bool,
) -> anyhow::Result<SearchExecutionOutcome> {
    let sort_order = resolve_homolog_sort(params.sort.as_deref())?;
    let search_params = build_homolog_search_params(params);
    let mut res =
        svc.search_homologs_with_params(&params.query, &search_params, filter, top_limit)?;
    sort_order.sort_clusters(&mut res.dto.clusters);
    let items: Vec<RankedHomologHit> = res
        .dto
        .clusters
        .into_iter()
        .map(|c| {
            let sequence =
                need_sequences.then(|| decode_seq_string(svc.reader(), c.centroid_seq_id));
            RankedHomologHit { dto: c, sequence }
        })
        .collect();
    let matched_seq_count = res.matched_bitmap.len();
    Ok(SearchExecutionOutcome {
        matched_seqs: res.matched_bitmap,
        matched_seq_count,
        matched_cluster_count: res.dto.matched_cluster_count as u64,
        sort_str: sort_order.as_str(),
        hits: RankedSearchHits::HomologClusters(items),
    })
}

fn run_mcp_search_3di<S: VaultStorage>(
    svc: &VaultService<S>,
    params: &SearchHomologsParams,
    filter: &MetadataFilterSpec,
    top_limit: NonZeroU32,
    need_sequences: bool,
) -> anyhow::Result<SearchExecutionOutcome> {
    let sort_order = resolve_3di_sort(params.sort.as_deref())?;
    let scope_bm = svc.resolve_candidate_bitmap(filter)?;
    let fetch_limit = if scope_bm.is_some() {
        NonZeroU32::new(64).unwrap_or(top_limit)
    } else {
        top_limit
    };
    let hits_dto = svc.search_3di_by_query_str(&params.query, 0, fetch_limit)?;
    let mut bm = RoaringBitmap::new();
    let mut surviving = Vec::with_capacity(hits_dto.len());
    for hit in hits_dto {
        let matched_ids = collect_3di_hit_pvault_seq_ids(svc, &hit, scope_bm.as_ref());
        if scope_bm.is_some() && matched_ids.is_empty() {
            continue;
        }
        for sid in matched_ids {
            bm.insert(sid);
        }
        surviving.push(hit);
    }
    sort_order.sort_hits(&mut surviving);
    surviving.truncate(top_limit.get() as usize);
    let items: Vec<Ranked3DiHit> = surviving
        .into_iter()
        .map(|dto| {
            let sequence = if need_sequences {
                decode_3di_hit_sequence(svc, &dto)
            } else {
                None
            };
            Ranked3DiHit { dto, sequence }
        })
        .collect();
    let matched_seq_count = if scope_bm.is_some() {
        bm.len()
    } else {
        bm.len().max(items.len() as u64)
    };
    Ok(SearchExecutionOutcome {
        matched_seqs: bm,
        matched_seq_count,
        matched_cluster_count: 0,
        sort_str: sort_order.as_str(),
        hits: RankedSearchHits::Structural3DiChains(items),
    })
}

fn run_federated_search_homolog<S: VaultStorage>(
    targets: &[(String, VaultService<S>)],
    params: &SearchHomologsParams,
    filter: &MetadataFilterSpec,
    top_limit: NonZeroU32,
    need_sequences: bool,
) -> anyhow::Result<SearchExecutionOutcome> {
    let sort_order = resolve_homolog_sort(params.sort.as_deref())?;
    let search_params = build_homolog_search_params(params);
    let mut dto = federated_search_homologs(
        targets,
        &params.query,
        &search_params,
        filter,
        top_limit,
        FederatedDedupMode::DeduplicateByAccessionAndLength,
    )?;
    sort_order.sort_clusters(&mut dto.clusters);
    let items: Vec<RankedHomologHit> = dto
        .clusters
        .into_iter()
        .map(|c| {
            let sequence = if need_sequences {
                c.vault
                    .as_deref()
                    .and_then(|vn| targets.iter().find(|(n, _)| n == vn))
                    .map(|(_, s)| decode_seq_string(s.reader(), c.centroid_seq_id))
            } else {
                None
            };
            RankedHomologHit { dto: c, sequence }
        })
        .collect();
    Ok(SearchExecutionOutcome {
        matched_seqs: RoaringBitmap::new(),
        matched_seq_count: dto.total_homolog_seqs,
        matched_cluster_count: dto.matched_cluster_count as u64,
        sort_str: sort_order.as_str(),
        hits: RankedSearchHits::HomologClusters(items),
    })
}

fn run_federated_search_3di<S: VaultStorage>(
    targets: &[(String, VaultService<S>)],
    params: &SearchHomologsParams,
    filter: &MetadataFilterSpec,
    top_limit: NonZeroU32,
    need_sequences: bool,
) -> anyhow::Result<SearchExecutionOutcome> {
    if filter.expr.has_vault_local_ordinals() {
        anyhow::bail!(
            "Vault-local `family_id`, `cluster_id`, `seq_id`, or `@handle` filter requires a single concrete `.pvault` target (use symbolic `family` or `accession` for federated search)"
        );
    }
    let sort_order = resolve_3di_sort(params.sort.as_deref())?;
    let has_where = !filter.expr.is_all();
    let fetch_limit = if has_where {
        NonZeroU32::new(64).unwrap_or(top_limit)
    } else {
        top_limit
    };
    let mut hits_dto = federated_search_3di_by_query_str(targets, &params.query, 0, fetch_limit)?;
    if has_where {
        let mut scopes = Vec::with_capacity(targets.len());
        for (_, svc) in targets {
            scopes.push((svc, svc.resolve_candidate_bitmap(filter)?));
        }
        hits_dto.retain(|hit| {
            scopes.iter().any(|(svc, scope_opt)| {
                !collect_3di_hit_pvault_seq_ids(svc, hit, scope_opt.as_ref()).is_empty()
            })
        });
    }
    sort_order.sort_hits(&mut hits_dto);
    hits_dto.truncate(top_limit.get() as usize);
    let items: Vec<Ranked3DiHit> = hits_dto
        .into_iter()
        .map(|dto| {
            let sequence = if need_sequences {
                targets
                    .iter()
                    .find_map(|(_, svc)| decode_3di_hit_sequence(svc, &dto))
            } else {
                None
            };
            Ranked3DiHit { dto, sequence }
        })
        .collect();
    let matched_seq_count = items.len() as u64;
    Ok(SearchExecutionOutcome {
        matched_seqs: RoaringBitmap::new(),
        matched_seq_count,
        matched_cluster_count: 0,
        sort_str: sort_order.as_str(),
        hits: RankedSearchHits::Structural3DiChains(items),
    })
}

impl<S: VaultStorage> McpServer<S> {
    fn finalize_search_response(
        &self,
        handle_id: Option<crate::handle_store::ResultSetHandleId>,
        vault_label: &str,
        mode: SearchMode,
        outcome: SearchExecutionOutcome,
        mask: SearchProjectionMask,
        export_spec: Option<&McpExportSpec>,
    ) -> anyhow::Result<Value> {
        if let Some(exp) = export_spec {
            let exported_rows = outcome.hits.len();
            let payload_bytes = serialize_ranked_search_hits(&outcome.hits, exp.format)?;
            let (output_path, download_url) =
                self.write_or_sink_artifact(Some(&exp.path), payload_bytes)?;
            return Ok(json!({
                "handle_id": handle_id,
                "vault": vault_label,
                "mode": mode.as_str(),
                "sort": outcome.sort_str,
                "matched_seq_count": outcome.matched_seq_count,
                "matched_cluster_count": outcome.matched_cluster_count,
                "exported_rows": exported_rows,
                "format": exp.format.as_str(),
                "output_path": output_path,
                "download_url": download_url,
            }));
        }
        let top_hits = outcome.hits.into_inline_values(mask);
        Ok(json!({
            "handle_id": handle_id,
            "vault": vault_label,
            "mode": mode.as_str(),
            "sort": outcome.sort_str,
            "matched_seq_count": outcome.matched_seq_count,
            "matched_cluster_count": outcome.matched_cluster_count,
            "returned_count": top_hits.len(),
            "top_hits": top_hits,
        }))
    }

    /// Tool 2: `pvault_search_homologs`
    pub(crate) fn tool_search_homologs(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: SearchHomologsParams = serde_json::from_value(args.clone())?;
        let mask = params.projection_mask();
        let export_spec = params.export_spec()?;
        let need_sequences = mask.has_sequence() || export_spec.is_some();
        let max_limit = if export_spec.is_some() {
            u32::try_from(MAX_MCP_EXPORT_ROWS).unwrap_or(5_000)
        } else {
            32
        };
        let default_limit = if export_spec.is_some() { 256 } else { 10 };
        let top_limit = NonZeroU32::new(
            params
                .limit
                .map_or(default_limit, |l| l.get().min(max_limit)),
        )
        .unwrap_or(NonZeroU32::MIN);

        let resolved = self.resolve_vault_targets(params.vault.as_deref())?;
        if resolved.targets.len() > 1 {
            return self.search_homologs_federated(
                &resolved.target_label,
                &resolved.targets,
                &params,
                top_limit,
                mask,
                export_spec.as_ref(),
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

        let mut outcome = match params.mode {
            SearchMode::HomologAlign => {
                run_mcp_search_homolog(&svc, &params, &filter, top_limit, need_sequences)?
            }
            SearchMode::Structural3Di => {
                run_mcp_search_3di(&svc, &params, &filter, top_limit, need_sequences)?
            }
        };

        let entry = self.store_handle_for_vault(
            svc.reader(),
            concrete_vault_opt,
            outcome.matched_seqs.clone(),
        );
        outcome.matched_cluster_count = entry.cluster_bitmap.len();
        self.finalize_search_response(
            Some(entry.handle_id),
            &entry.vault_name,
            params.mode,
            outcome,
            mask,
            export_spec.as_ref(),
        )
    }

    fn search_homologs_federated(
        &self,
        target_label: &str,
        targets: &[(String, VaultService<S>)],
        params: &SearchHomologsParams,
        top_limit: NonZeroU32,
        mask: SearchProjectionMask,
        export_spec: Option<&McpExportSpec>,
    ) -> anyhow::Result<Value> {
        let filter = MetadataFilterSpec::parse_where(params.where_clause.as_deref())?;
        let need_sequences = mask.has_sequence() || export_spec.is_some();

        let outcome = match params.mode {
            SearchMode::HomologAlign => {
                run_federated_search_homolog(targets, params, &filter, top_limit, need_sequences)?
            }
            SearchMode::Structural3Di => {
                run_federated_search_3di(targets, params, &filter, top_limit, need_sequences)?
            }
        };
        self.finalize_search_response(None, target_label, params.mode, outcome, mask, export_spec)
    }

    /// Tool 1: `pvault_lookup_accession`
    pub(crate) fn tool_lookup_accession(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: LookupAccessionParams = serde_json::from_value(args.clone())?;
        let mask = params.projection_mask();
        let export_spec = params.export_spec()?;
        let resolved = self.resolve_vault_targets(params.vault.as_deref())?;
        let is_federated = resolved.targets.len() > 1;
        let capped_limit =
            NonZeroU32::new(params.limit.get().min(if is_federated { 8 } else { 25 }))
                .unwrap_or(NonZeroU32::MIN);

        if is_federated {
            return self.lookup_accession_federated(
                &resolved.target_label,
                &resolved.targets,
                &params,
                capped_limit,
                mask,
                export_spec.as_ref(),
            );
        }

        self.lookup_accession_single_vault(&params, capped_limit, mask, export_spec.as_ref())
    }

    fn lookup_accession_federated(
        &self,
        target_label: &str,
        targets: &[(String, VaultService<S>)],
        params: &LookupAccessionParams,
        capped_limit: NonZeroU32,
        mask: LookupProjectionMask,
        export_spec: Option<&McpExportSpec>,
    ) -> anyhow::Result<Value> {
        if matches!(params.mode, McpLookupMode::DomainArchitecture) {
            let mut arch = federated_resolve_domain_architecture(
                targets,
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

        let mut records = federated_lookup(
            targets,
            lookup_query,
            FederatedDedupMode::DeduplicateByAccessionAndLength,
        )?;
        if records.is_empty() && matches!(params.mode, McpLookupMode::Exact) {
            records = federated_lookup(
                targets,
                LookupQuery::AccessionStem {
                    stem: &params.query,
                    limit: capped_limit,
                },
                FederatedDedupMode::DeduplicateByAccessionAndLength,
            )?;
        }
        let matched_count = records.len();
        if let Some(exp) = export_spec {
            let payload_bytes = serialize_wide_lookup_records(&records, exp.format)?;
            let (out_path, download_url) =
                self.write_or_sink_artifact(Some(&exp.path), payload_bytes)?;
            return Ok(json!({
                "handle_id": Value::Null,
                "vault": target_label,
                "matched_count": matched_count,
                "exported_rows": matched_count,
                "format": exp.format.as_str(),
                "output_path": out_path,
                "download_url": download_url,
            }));
        }

        let fmt_opts = InlineLookupFormatOptions {
            include_vault_key: true,
            include_matched_motifs: records.len() == 1,
        };
        let previews: Vec<Value> = records
            .into_iter()
            .take(5)
            .map(|rec| format_lookup_record_inline(rec, mask, fmt_opts))
            .collect();

        Ok(json!({
            "handle_id": Value::Null,
            "vault": target_label,
            "matched_count": matched_count,
            "returned_count": previews.len(),
            "matches": previews,
        }))
    }

    fn lookup_domain_architecture_single_vault(
        &mut self,
        params: &LookupAccessionParams,
    ) -> anyhow::Result<Value> {
        let (concrete_vname, svc) = self.resolve_domain_capable_vault(params.vault.as_deref())?;
        let concrete_vault_opt = Some(concrete_vname.as_str());
        let arch = svc.resolve_domain_architecture(&params.query)?;
        let mut bm = RoaringBitmap::new();
        for b in &arch.bricks {
            bm.insert(b.seq_id.get());
        }
        let handle = self.store_handle_for_vault(svc.reader(), concrete_vault_opt, bm);
        Ok(json!({
            "handle_id": handle.handle_id,
            "vault": handle.vault_name,
            "mode": "domain_architecture",
            "uniprot_stem": arch.uniprot_stem,
            "organism": arch.organism,
            "tax_id": arch.tax_id,
            "domain_count": arch.bricks.len(),
            "returned_count": arch.bricks.len(),
            "domains": arch.bricks,
        }))
    }

    fn lookup_accession_single_vault(
        &mut self,
        params: &LookupAccessionParams,
        capped_limit: NonZeroU32,
        mask: LookupProjectionMask,
        export_spec: Option<&McpExportSpec>,
    ) -> anyhow::Result<Value> {
        if matches!(params.mode, McpLookupMode::DomainArchitecture) {
            return self.lookup_domain_architecture_single_vault(params);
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

        let mut records = svc.lookup(lookup_query)?;
        if records.is_empty() && matches!(params.mode, McpLookupMode::Exact) {
            records = svc.lookup(LookupQuery::AccessionStem {
                stem: &params.query,
                limit: capped_limit,
            })?;
        }
        let matched_count = records.len();
        let mut bm = RoaringBitmap::new();
        for rec in &records {
            if is_pvault_lookup_record(svc.reader(), rec) {
                bm.insert(rec.seq_id);
            }
        }
        let handle = self.store_handle_for_vault(svc.reader(), concrete_vault_opt, bm);

        if let Some(exp) = export_spec {
            let payload_bytes = serialize_wide_lookup_records(&records, exp.format)?;
            let (out_path, download_url) =
                self.write_or_sink_artifact(Some(&exp.path), payload_bytes)?;
            return Ok(json!({
                "handle_id": handle.handle_id,
                "vault": handle.vault_name,
                "matched_count": matched_count,
                "exported_rows": matched_count,
                "format": exp.format.as_str(),
                "output_path": out_path,
                "download_url": download_url,
            }));
        }

        let fmt_opts = InlineLookupFormatOptions {
            include_vault_key: false,
            include_matched_motifs: records.len() == 1,
        };
        let previews: Vec<Value> = records
            .into_iter()
            .take(5)
            .map(|rec| format_lookup_record_inline(rec, mask, fmt_opts))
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
