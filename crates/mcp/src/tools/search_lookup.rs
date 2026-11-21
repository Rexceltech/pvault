//! Homolog/3Di Search and Single-Vault/Federated Accession Lookup MCP Tools.

use super::export_formats::{serialize_ranked_search_hits, serialize_wide_lookup_records};
use super::formatting::{
    InlineLookupFormatOptions, Ranked3DiHit, RankedHomologHit, RankedSearchHits,
    format_lookup_record_inline,
};
use super::{decode_seq_string, is_pvault_lookup_record};
use crate::McpServer;
use crate::protocol::{
    LookupAccessionParams, LookupProjectionMask, MAX_MCP_EXPORT_ROWS, McpExportFormat,
    McpExportSpec, McpLookupMode, SearchHomologsParams, SearchMode, SearchProjectionMask,
    Structural3DiSortOrder,
};
use pvault_core::search::{
    CompositionBiasMode, EValueThreshold, HomologSearchPassMode, ScoringMode,
};
use pvault_core::types::{P3dChainId, Residue, SeqId};
use pvault_query::reader::{
    HomologSearchParams as QueryHomologSearchParams, LookupQuery, Structural3DiSearchParams,
};
use pvault_query::service::{
    FederatedDedupMode, HomologSortOrder, LookupEnrichment, MetadataFilterSpec,
    P3dStructuralSearchHitDto, ResolvedVaultTargets, Structural3DiQueryServices, VaultService,
    collect_primary_and_domain_seq_ids_for_chain, execute_3di_search_with_services,
    federated_lookup, federated_resolve_domain_architecture, federated_search_homologs,
    order_service_refs_for_accession,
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
        return Ok(Structural3DiSortOrder::StructuralScoreDesc);
    };
    Structural3DiSortOrder::parse_str(s).ok_or_else(|| {
        anyhow::anyhow!(
            "Invalid sort order '{s}' for structural_3di search (expected 'structural_score_desc', 'tm_score_desc', 'lddt_desc', 'bit_score_desc', 'evalue_asc', 'pct_id_3di_desc', 'pct_id_1d_desc', 'len_asc', or 'len_desc')"
        )
    })
}

fn build_homolog_search_params(params: &SearchHomologsParams) -> QueryHomologSearchParams<'static> {
    let min_pct_id = params.min_pct_id.unwrap_or(20).min(100);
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

fn build_3di_search_params(
    params: &SearchHomologsParams,
    limit: NonZeroU32,
) -> anyhow::Result<Structural3DiSearchParams> {
    let spec = Structural3DiSearchParams {
        min_pct_id: params.min_pct_id.unwrap_or(0),
        min_pct_id_3di: params.min_pct_id_3di.unwrap_or(0),
        min_cov: params.min_cov,
        max_e_value: params.max_e_value,
        dedup_by_protein: params.dedup_by_protein,
        limit,
    };
    spec.validate()?;
    Ok(spec)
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
    svc.lookup(
        LookupQuery::ExactAccession(&h.accession),
        LookupEnrichment::FastSoa,
    )
    .ok()
    .and_then(|recs| recs.into_iter().next().map(|r| r.sequence))
}

fn materialize_3di_matched_seqs<S: VaultStorage>(
    svc: &VaultService<S>,
    hits: &[P3dStructuralSearchHitDto],
    filter: &MetadataFilterSpec,
) -> RoaringBitmap {
    if hits.is_empty() {
        return RoaringBitmap::new();
    }
    let scope_opt = (!filter.expr.is_all())
        .then(|| svc.resolve_candidate_bitmap(filter).ok().flatten())
        .flatten();
    let mut out = RoaringBitmap::new();
    if let Some(p3d) = svc.structure_vault() {
        for h in hits {
            if let Some(cid) = P3dChainId::new(h.chain_id) {
                let mut hit_bm = RoaringBitmap::new();
                collect_primary_and_domain_seq_ids_for_chain(
                    svc,
                    p3d,
                    cid,
                    scope_opt.as_ref(),
                    &mut hit_bm,
                );
                if hit_bm.is_empty() && scope_opt.is_some() {
                    collect_primary_and_domain_seq_ids_for_chain(svc, p3d, cid, None, &mut hit_bm);
                }
                out |= hit_bm;
            }
        }
    }
    if !out.is_empty() {
        return out;
    }
    for hit in hits {
        if let Ok(records) = svc.lookup(
            LookupQuery::ExactAccession(&hit.accession),
            LookupEnrichment::FastSoa,
        ) {
            for rec in &records {
                if is_pvault_lookup_record(svc.reader(), rec) {
                    out.insert(rec.seq_id);
                }
            }
        }
    }
    out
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

fn run_mcp_search_3di_with_siblings<S: VaultStorage>(
    svc: &VaultService<S>,
    all_resolution_siblings: &[VaultService<S>],
    params: &SearchHomologsParams,
    filter: &MetadataFilterSpec,
    top_limit: NonZeroU32,
    need_sequences: bool,
) -> anyhow::Result<SearchExecutionOutcome> {
    let sort_order = resolve_3di_sort(params.sort.as_deref())?;
    let params_3di = build_3di_search_params(params, top_limit)?;
    let p3d = svc
        .structure_vault()
        .ok_or_else(|| anyhow::anyhow!("No companion .p3d structure vault attached"))?;
    let mut raw_resolution_refs: Vec<&VaultService<S>> = vec![svc];
    for sib in all_resolution_siblings {
        if sib
            .structure_vault()
            .is_some_and(|sp| std::sync::Arc::ptr_eq(sp, p3d))
            && !raw_resolution_refs
                .iter()
                .any(|existing| std::sync::Arc::ptr_eq(existing.reader(), sib.reader()))
        {
            raw_resolution_refs.push(sib);
        }
    }
    let ordered_resolution_refs =
        order_service_refs_for_accession(&raw_resolution_refs, &params.query);
    let mut surviving = execute_3di_search_with_services(
        p3d,
        Structural3DiQueryServices {
            filter_services: std::slice::from_ref(&svc),
            query_resolution_services: &ordered_resolution_refs,
        },
        &params.query,
        &params_3di,
        filter,
    )?;
    sort_order.sort_hits(&mut surviving);
    surviving.truncate(top_limit.get() as usize);
    let bm = materialize_3di_matched_seqs(svc, &surviving, filter);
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
    let matched_seq_count = bm.len().max(items.len() as u64);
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
    resolved: &ResolvedVaultTargets<S>,
    params: &SearchHomologsParams,
    filter: &MetadataFilterSpec,
    top_limit: NonZeroU32,
    need_sequences: bool,
) -> anyhow::Result<SearchExecutionOutcome> {
    let sort_order = resolve_3di_sort(params.sort.as_deref())?;
    let params_3di = build_3di_search_params(params, top_limit)?;
    let mut hits_dto = resolved.search_3di_with_params(&params.query, &params_3di, filter)?;
    sort_order.sort_hits(&mut hits_dto);
    hits_dto.truncate(top_limit.get() as usize);
    let items: Vec<Ranked3DiHit> = hits_dto
        .into_iter()
        .map(|dto| {
            let sequence = if need_sequences {
                resolved
                    .targets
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
        let has_handle_vault =
            pvault_query::dsl::FilterExpr::parse_opt(params.where_clause.as_deref())
                .ok()
                .and_then(|e| self.find_handle_vault_in_expr(&e))
                .is_some();
        if resolved.targets.len() > 1 && !has_handle_vault {
            return self.search_homologs_federated(
                &resolved,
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
                let all_siblings = self.catalog.all_query_resolution_services();
                run_mcp_search_3di_with_siblings(
                    &svc,
                    &all_siblings,
                    &params,
                    &filter,
                    top_limit,
                    need_sequences,
                )?
            }
        };

        let entry =
            self.store_handle_for_service(&svc, concrete_vault_opt, outcome.matched_seqs.clone());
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
        resolved: &ResolvedVaultTargets<S>,
        params: &SearchHomologsParams,
        top_limit: NonZeroU32,
        mask: SearchProjectionMask,
        export_spec: Option<&McpExportSpec>,
    ) -> anyhow::Result<Value> {
        let filter = MetadataFilterSpec::parse_where(params.where_clause.as_deref())?;
        let need_sequences = mask.has_sequence() || export_spec.is_some();

        let outcome = match params.mode {
            SearchMode::HomologAlign => run_federated_search_homolog(
                &resolved.targets,
                params,
                &filter,
                top_limit,
                need_sequences,
            )?,
            SearchMode::Structural3Di => {
                run_federated_search_3di(resolved, params, &filter, top_limit, need_sequences)?
            }
        };
        self.finalize_search_response(
            None,
            &resolved.target_label,
            params.mode,
            outcome,
            mask,
            export_spec,
        )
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

    fn lookup_domain_architecture_federated(
        target_label: &str,
        targets: &[(String, VaultService<S>)],
        query: &str,
    ) -> anyhow::Result<Value> {
        let mut arch = federated_resolve_domain_architecture(
            targets,
            query,
            FederatedDedupMode::DeduplicateByAccessionAndLength,
        )?;
        let domain_count = arch.bricks.len();
        let truncated = domain_count > 32;
        if truncated {
            arch.bricks.truncate(32);
        }
        let mut out = json!({
            "handle_id": Value::Null,
            "vault": target_label,
            "mode": "domain_architecture",
            "uniprot_stem": arch.uniprot_stem,
            "organism": arch.organism,
            "tax_id": arch.tax_id,
            "domain_count": domain_count,
            "returned_count": arch.bricks.len(),
            "domains": arch.bricks,
        });
        if truncated {
            out["truncated"] = json!(true);
        }
        Ok(out)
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
            return Self::lookup_domain_architecture_federated(
                target_label,
                targets,
                &params.query,
            );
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

        let enrichment = resolve_mcp_lookup_enrichment(mask, export_spec);
        let mut records = federated_lookup(
            targets,
            lookup_query,
            FederatedDedupMode::DeduplicateByAccessionAndLength,
            enrichment,
        )?;
        if records.is_empty() && matches!(params.mode, McpLookupMode::Exact) {
            records = federated_lookup(
                targets,
                LookupQuery::AccessionStem {
                    stem: &params.query,
                    limit: capped_limit,
                },
                FederatedDedupMode::DeduplicateByAccessionAndLength,
                enrichment,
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

        let mut out = format_lookup_matches_payload(
            LookupMatchesPayloadSpec {
                handle_id: None,
                vault_label: target_label,
                requested_limit: params.limit,
                capped_limit,
                mask,
                include_vault_key: true,
            },
            records,
        );
        if matched_count == 0
            && is_pfam_family_token(&params.query)
            && let Some((domain_vault, _)) = targets.iter().find(|(_, s)| {
                s.reader().entity_kind() == pvault_core::types::VaultEntityKind::DomainSlice
            })
        {
            out["hint"] = json!(format_pfam_family_lookup_hint(&params.query, domain_vault));
        }
        Ok(out)
    }

    fn lookup_domain_architecture_single_vault(
        &mut self,
        params: &LookupAccessionParams,
    ) -> anyhow::Result<Value> {
        const MAX_INLINE_DOMAIN_BRICKS: usize = 48;
        let (concrete_vname, svc) = self.resolve_domain_capable_vault(params.vault.as_deref())?;
        let concrete_vault_opt = Some(concrete_vname.as_str());
        let mut arch = svc.resolve_domain_architecture(&params.query)?;
        let domain_count = arch.bricks.len();
        let mut bm = RoaringBitmap::new();
        for b in &arch.bricks {
            bm.insert(b.seq_id.get());
        }
        let truncated = domain_count > MAX_INLINE_DOMAIN_BRICKS;
        if truncated {
            arch.bricks.truncate(MAX_INLINE_DOMAIN_BRICKS);
        }
        let handle = self.store_handle_for_service(&svc, concrete_vault_opt, bm);
        let mut out = json!({
            "handle_id": handle.handle_id,
            "vault": handle.vault_name,
            "mode": "domain_architecture",
            "uniprot_stem": arch.uniprot_stem,
            "organism": arch.organism,
            "tax_id": arch.tax_id,
            "domain_count": domain_count,
            "returned_count": arch.bricks.len(),
            "domains": arch.bricks,
        });
        if truncated {
            out["truncated"] = json!(true);
        }
        Ok(out)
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

        let enrichment = resolve_mcp_lookup_enrichment(mask, export_spec);
        let mut records = svc.lookup(lookup_query, enrichment)?;
        if records.is_empty() && matches!(params.mode, McpLookupMode::Exact) {
            records = svc.lookup(
                LookupQuery::AccessionStem {
                    stem: &params.query,
                    limit: capped_limit,
                },
                enrichment,
            )?;
        }
        let matched_count = records.len();
        let mut bm = RoaringBitmap::new();
        for rec in &records {
            if is_pvault_lookup_record(svc.reader(), rec) {
                bm.insert(rec.seq_id);
            }
        }
        let handle = self.store_handle_for_service(&svc, concrete_vault_opt, bm);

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

        let mut out = format_lookup_matches_payload(
            LookupMatchesPayloadSpec {
                handle_id: Some(handle.handle_id),
                vault_label: &handle.vault_name,
                requested_limit: params.limit,
                capped_limit,
                mask,
                include_vault_key: false,
            },
            records,
        );
        if matched_count == 0
            && svc.reader().entity_kind() == pvault_core::types::VaultEntityKind::DomainSlice
            && is_pfam_family_token(&params.query)
        {
            out["hint"] = json!(format_pfam_family_lookup_hint(
                &params.query,
                &handle.vault_name
            ));
        }
        Ok(out)
    }
}

/// Pure-ASCII stack check matching Pfam family accessions (`PF00071`, `pf00071.25`).
fn is_pfam_family_token(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.len() < 6 || !trimmed.as_bytes()[..2].eq_ignore_ascii_case(b"PF") {
        return false;
    }
    let rest = &trimmed[2..];
    let (digits, version) = match rest.split_once('.') {
        Some((d, v)) => (d, Some(v)),
        None => (rest, None),
    };
    digits.len() >= 4
        && digits.bytes().all(|b| b.is_ascii_digit())
        && version.is_none_or(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
}

fn format_pfam_family_lookup_hint(query: &str, vault_name: &str) -> String {
    let q = query.trim();
    format!(
        "Query '{q}' looks like a Pfam family accession on domain_slice vault '{vault_name}'; pvault_lookup_accession searches member sequence accessions. Use pvault_inspect_cluster(family_name='{q}', vault='{vault_name}') or pvault_query(query=\"FROM {vault_name} WHERE family = '{q}'\") instead."
    )
}

#[derive(Copy, Clone)]
struct LookupMatchesPayloadSpec<'a> {
    handle_id: Option<crate::handle_store::ResultSetHandleId>,
    vault_label: &'a str,
    requested_limit: NonZeroU32,
    capped_limit: NonZeroU32,
    mask: LookupProjectionMask,
    include_vault_key: bool,
}

#[inline]
const fn resolve_mcp_lookup_enrichment(
    mask: LookupProjectionMask,
    export_spec: Option<&McpExportSpec>,
) -> LookupEnrichment {
    if let Some(exp) = export_spec {
        match exp.format {
            McpExportFormat::Fasta => LookupEnrichment::FastSoa,
            McpExportFormat::Tsv => LookupEnrichment::ExactBiophysics,
            McpExportFormat::Jsonl => {
                if mask.has_motifs() {
                    LookupEnrichment::WithMotifs
                } else {
                    LookupEnrichment::ExactBiophysics
                }
            }
        }
    } else if mask.has_motifs() {
        LookupEnrichment::WithMotifs
    } else if mask.has_biophysics() {
        LookupEnrichment::ExactBiophysics
    } else {
        LookupEnrichment::FastSoa
    }
}

fn format_lookup_matches_payload(
    spec: LookupMatchesPayloadSpec<'_>,
    records: Vec<pvault_query::service::SequenceLookupRecordDto>,
) -> Value {
    let matched_count = records.len();
    let max_inline = usize::try_from(spec.capped_limit.get()).unwrap_or(usize::MAX);
    let fmt_opts = InlineLookupFormatOptions {
        include_vault_key: spec.include_vault_key,
    };
    let previews: Vec<Value> = records
        .into_iter()
        .take(max_inline)
        .map(|rec| format_lookup_record_inline(rec, spec.mask, fmt_opts))
        .collect();
    let returned_count = previews.len();
    let limit_clamped =
        spec.requested_limit.get() > spec.capped_limit.get() && matched_count >= max_inline;
    let truncated = returned_count < matched_count || limit_clamped;

    let mut out = json!({
        "handle_id": spec.handle_id,
        "vault": spec.vault_label,
        "matched_count": matched_count,
        "returned_count": returned_count,
        "matches": previews,
    });
    if truncated {
        out["truncated"] = json!(true);
    }
    out
}
