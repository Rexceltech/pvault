//! Homolog/3Di Search and Single-Vault/Federated Accession Lookup MCP Tools.

use super::export_formats::{serialize_ranked_search_hits, serialize_wide_lookup_records};
use super::formatting::{
    InlineLookupFormatOptions, Ranked3DiHit, RankedHomologHit, RankedSearchHits,
    format_lookup_record_inline,
};
use super::{decode_seq_string, is_pfam_family_token, is_pvault_lookup_record};
use crate::McpServer;
use crate::handle_store::{HandleQueryProvenance, MAX_HANDLE_PROVENANCE_CLUSTERS};
use crate::protocol::{
    LookupAccessionParams, LookupProjectionMask, MAX_MCP_EXPORT_ROWS, McpExportFormat,
    McpExportSpec, McpLookupMode, SearchHomologsParams, SearchMode, SearchProjectionMask,
    Structural3DiSortOrder, deserialize_mcp_params,
};
use pvault_core::types::{P3dChainId, Residue, SeqId};
use pvault_query::reader::{
    HomologSearchParams as QueryHomologSearchParams, LookupQuery, Structural3DiSearchParams,
    Structural3DiSignificanceGate,
};
use pvault_query::service::{
    FederatedDedupMode, HomologSortOrder, LookupEnrichment, MetadataFilterSpec,
    P3dStructuralSearchHitDto, ResolvedVaultTargets, Structural3DiEffectiveMode,
    Structural3DiQueryOptions, Structural3DiQueryServices, VaultService,
    collect_primary_and_domain_seq_ids_for_chain,
    execute_3di_search_outcome_with_services_and_options, federated_lookup,
    federated_resolve_domain_architecture, federated_search_homologs, is_domain_architecture_vault,
    order_service_refs_for_accession,
};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde_json::{Value, json};
use std::num::NonZeroU32;

struct SearchExecutionOutcome {
    matched_seqs: RoaringBitmap,
    matched_structure_chains: Option<(usize, RoaringBitmap)>,
    matched_seq_count: u64,
    matched_cluster_count: u64,
    sort_str: &'static str,
    hits: RankedSearchHits,
    resolved_query_accession: Option<String>,
    effective_mode: Option<Structural3DiEffectiveMode>,
    fallback_reason: Option<String>,
    query_provenance: Option<std::sync::Arc<HandleQueryProvenance>>,
}

struct ResolvedHomologQuery {
    seq: String,
    resolved_accession: Option<String>,
}

/// Resolves `raw_query` for `pvault_search_homologs(mode="homolog_align")`:
/// - Pure amino-acid strings (or single-record FASTA with header line) execute directly with
///   zero lookup overhead and zero risk of false accession matches.
/// - Accession/stem/PDB tokens (containing digits, `_`, `|`, `.`, `/`, etc. such as `"P00918"`,
///   `"1N8Z_B"`, `"UniRef100_P00918"`, `"sp|P00918|CAH2_HUMAN"`) auto-resolve via
///   `order_service_refs_for_accession` (`FullLengthProtein` vaults before `DomainSlice`:
///   `ExactAccession` -> `AccessionStem`, then attached `.p3d` `P3dChainSelector::ByAccession`).
fn resolve_homolog_align_query<S: VaultStorage>(
    raw_query: &str,
    primary_services: &[&VaultService<S>],
    all_siblings: &[VaultService<S>],
) -> anyhow::Result<ResolvedHomologQuery> {
    let trimmed = raw_query.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Query sequence cannot be empty");
    }
    let fasta_stripped: String;
    let candidate = if trimmed.starts_with('>')
        && let Some((_, rest)) = trimmed.split_once('\n')
    {
        fasta_stripped = rest
            .lines()
            .take_while(|l| !l.trim_start().starts_with('>'))
            .map(str::trim)
            .collect::<String>();
        fasta_stripped.as_str()
    } else {
        trimmed
    };

    let mut non_ws_count = 0usize;
    let mut all_valid_aa = true;
    for b in candidate.bytes() {
        if b.is_ascii_whitespace() || b == b'-' {
            continue;
        }
        non_ws_count += 1;
        if Residue::from_ascii(b).is_none() {
            all_valid_aa = false;
            break;
        }
    }
    if non_ws_count > 0 && all_valid_aa {
        return Ok(ResolvedHomologQuery {
            seq: candidate.to_owned(),
            resolved_accession: None,
        });
    }

    let mut unique_refs: Vec<&VaultService<S>> =
        Vec::with_capacity(primary_services.len() + all_siblings.len());
    for &svc in primary_services {
        if !unique_refs
            .iter()
            .any(|existing| std::sync::Arc::ptr_eq(existing.reader(), svc.reader()))
        {
            unique_refs.push(svc);
        }
    }
    for sib in all_siblings {
        if !unique_refs
            .iter()
            .any(|existing| std::sync::Arc::ptr_eq(existing.reader(), sib.reader()))
        {
            unique_refs.push(sib);
        }
    }
    let ordered = order_service_refs_for_accession(&unique_refs, trimmed);
    if let Some(resolved) = lookup_accession_sequence_in_services(&ordered, trimmed) {
        return Ok(resolved);
    }

    anyhow::bail!(
        "Query '{trimmed}' is not a valid amino acid sequence and did not match any accession in the loaded vaults or .p3d structure archive"
    )
}

fn lookup_accession_sequence_in_services<S: VaultStorage>(
    ordered: &[&VaultService<S>],
    trimmed: &str,
) -> Option<ResolvedHomologQuery> {
    for &svc in ordered {
        if let Ok(recs) = svc.lookup(
            LookupQuery::ExactAccession(trimmed),
            LookupEnrichment::FastSoa,
        ) && let Some(rec) = recs.into_iter().find(|r| !r.sequence.is_empty())
        {
            return Some(ResolvedHomologQuery {
                seq: rec.sequence,
                resolved_accession: Some(rec.accession),
            });
        }
    }
    for &svc in ordered {
        if let Ok(recs) = svc.lookup(
            LookupQuery::AccessionStem {
                stem: trimmed,
                limit: NonZeroU32::MIN,
            },
            LookupEnrichment::FastSoa,
        ) && let Some(rec) = recs.into_iter().find(|r| !r.sequence.is_empty())
        {
            return Some(ResolvedHomologQuery {
                seq: rec.sequence,
                resolved_accession: Some(rec.accession),
            });
        }
    }
    for &svc in ordered {
        if let Some(p3d) = svc.structure_vault()
            && let Ok(chain) = p3d.resolve_and_load_chain_by_p3d_selector(
                pvault_storage::p3d::P3dChainSelector::ByAccession(trimmed),
            )
            && !chain.residues.is_empty()
        {
            let seq: String = chain
                .residues
                .iter()
                .map(|r| char::from(r.to_ascii_upper()))
                .collect();
            return Some(ResolvedHomologQuery {
                seq,
                resolved_accession: Some(chain.accession),
            });
        }
    }
    None
}

fn build_homolog_search_params(params: &SearchHomologsParams) -> QueryHomologSearchParams<'static> {
    let min_pct_id = params.min_pct_id.unwrap_or(20).min(100);
    let min_cov = params.min_cov.min(100);
    QueryHomologSearchParams::msa_parity_default()
        .with_min_pct_id(min_pct_id)
        .with_min_cov(min_cov)
}

fn build_3di_search_params(
    params: &SearchHomologsParams,
    limit: NonZeroU32,
) -> anyhow::Result<Structural3DiSearchParams> {
    let spec = Structural3DiSearchParams {
        min_pct_id: params.min_pct_id.unwrap_or(0),
        min_pct_id_3di: 0,
        min_cov: params.min_cov,
        significance_gate: Structural3DiSignificanceGate::FoldseekDefault,
        dedup_by_protein: true,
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
    all_siblings: &[VaultService<S>],
    params: &SearchHomologsParams,
    filter: &MetadataFilterSpec,
    top_limit: NonZeroU32,
    need_sequences: bool,
) -> anyhow::Result<SearchExecutionOutcome> {
    let resolved_query = resolve_homolog_align_query(&params.query, &[svc], all_siblings)?;
    let sort_order = HomologSortOrder::ScoreDesc;
    let search_params = build_homolog_search_params(params);
    let (mut res, provenance_hits) = svc.search_homologs_with_provenance(
        &resolved_query.seq,
        &search_params,
        filter,
        top_limit,
        MAX_HANDLE_PROVENANCE_CLUSTERS,
    )?;
    let query_residues: Vec<Residue> = resolved_query
        .seq
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let query_provenance = HandleQueryProvenance::try_new(
        query_residues,
        resolved_query.resolved_accession.as_deref(),
        &provenance_hits,
    )
    .map(std::sync::Arc::new);
    sort_order.sort_clusters(&mut res.dto.clusters);
    let items: Vec<RankedHomologHit> = res
        .dto
        .clusters
        .into_iter()
        .map(|c| {
            let sequence = need_sequences.then(|| {
                pvault_core::types::SeqId::new(c.centroid_seq_id)
                    .map_or_else(String::new, |sid| decode_seq_string(svc.reader(), sid))
            });
            RankedHomologHit { dto: c, sequence }
        })
        .collect();
    let matched_seq_count = res.matched_bitmap.len();
    Ok(SearchExecutionOutcome {
        matched_seqs: res.matched_bitmap,
        matched_structure_chains: None,
        matched_seq_count,
        matched_cluster_count: res.dto.matched_cluster_count as u64,
        sort_str: sort_order.as_str(),
        hits: RankedSearchHits::HomologClusters(items),
        resolved_query_accession: resolved_query.resolved_accession,
        effective_mode: None,
        fallback_reason: None,
        query_provenance,
    })
}

struct McpSearch3DiCtx<'a, S: VaultStorage> {
    svc: &'a VaultService<S>,
    all_resolution_siblings: &'a [VaultService<S>],
    params: &'a SearchHomologsParams,
    effective_query: &'a str,
    options: Structural3DiQueryOptions<'a>,
    filter: &'a MetadataFilterSpec,
    top_limit: NonZeroU32,
    need_sequences: bool,
}

fn run_mcp_search_3di_with_siblings<S: VaultStorage>(
    ctx: &McpSearch3DiCtx<'_, S>,
) -> anyhow::Result<SearchExecutionOutcome> {
    let sort_order = Structural3DiSortOrder::StructuralScoreDesc;
    let params_3di = build_3di_search_params(ctx.params, ctx.top_limit)?;
    let p3d = ctx
        .svc
        .structure_vault()
        .ok_or_else(|| anyhow::anyhow!("No companion .p3d structure vault attached"))?;
    let mut raw_resolution_refs: Vec<&VaultService<S>> = vec![ctx.svc];
    for sib in ctx.all_resolution_siblings {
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
        order_service_refs_for_accession(&raw_resolution_refs, ctx.effective_query);
    let outcome_3di = execute_3di_search_outcome_with_services_and_options(
        p3d,
        Structural3DiQueryServices {
            filter_services: std::slice::from_ref(&ctx.svc),
            query_resolution_services: &ordered_resolution_refs,
        },
        ctx.effective_query,
        &params_3di,
        ctx.filter,
        ctx.options,
    )?;
    let mut surviving = outcome_3di.hits;
    sort_order.sort_hits(&mut surviving);
    surviving.truncate(ctx.top_limit.get() as usize);
    let mut chain_bm = RoaringBitmap::new();
    for hit in &surviving {
        chain_bm.insert(hit.chain_id);
    }
    let matched_structure_chains =
        (!chain_bm.is_empty()).then_some((std::sync::Arc::as_ptr(p3d) as usize, chain_bm));
    let bm = materialize_3di_matched_seqs(ctx.svc, &surviving, ctx.filter);
    // Lazy Dual-handle provenance propagation (`INV-E64-STRUCTURAL-3DI-PROVENANCE-5`):
    // populate strictly when `!bm.is_empty()` (`Dual` handle), persisting only the bounded query
    // structure anchor (`<= 56 KiB` at `4,096 aa`) with `matched_clusters = []` so search pays
    // zero eager 256-cluster `.p3d` decode cost. `StructureOnly` handles keep `None`.
    let query_provenance = if !bm.is_empty()
        && let Some(anchor) = outcome_3di.query_anchor
    {
        HandleQueryProvenance::try_new_with_3d(
            anchor.query_residues,
            anchor.query_label.as_deref(),
            anchor.query_states_3di,
            anchor.query_ca_coords,
            anchor.query_p3d_chain_id,
            &[],
        )
        .map(std::sync::Arc::new)
    } else {
        None
    };
    let items: Vec<Ranked3DiHit> = surviving
        .into_iter()
        .map(|dto| {
            let sequence = if ctx.need_sequences {
                decode_3di_hit_sequence(ctx.svc, &dto)
            } else {
                None
            };
            Ranked3DiHit { dto, sequence }
        })
        .collect();
    let matched_seq_count = bm.len().max(items.len() as u64);
    Ok(SearchExecutionOutcome {
        matched_seqs: bm,
        matched_structure_chains,
        matched_seq_count,
        matched_cluster_count: 0,
        sort_str: sort_order.as_str(),
        hits: RankedSearchHits::Structural3DiChains(items),
        resolved_query_accession: None,
        effective_mode: Some(outcome_3di.effective_mode),
        fallback_reason: outcome_3di.fallback_reason,
        query_provenance,
    })
}

fn run_federated_search_homolog<S: VaultStorage>(
    targets: &[(String, VaultService<S>)],
    all_siblings: &[VaultService<S>],
    params: &SearchHomologsParams,
    filter: &MetadataFilterSpec,
    top_limit: NonZeroU32,
    need_sequences: bool,
) -> anyhow::Result<SearchExecutionOutcome> {
    let target_refs: Vec<&VaultService<S>> = targets.iter().map(|(_, s)| s).collect();
    let resolved_query = resolve_homolog_align_query(&params.query, &target_refs, all_siblings)?;
    let sort_order = HomologSortOrder::ScoreDesc;
    let search_params = build_homolog_search_params(params);
    let mut dto = federated_search_homologs(
        targets,
        &resolved_query.seq,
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
                    .map(|(_, s)| {
                        pvault_core::types::SeqId::new(c.centroid_seq_id)
                            .map_or_else(String::new, |sid| decode_seq_string(s.reader(), sid))
                    })
            } else {
                None
            };
            RankedHomologHit { dto: c, sequence }
        })
        .collect();
    Ok(SearchExecutionOutcome {
        matched_seqs: RoaringBitmap::new(),
        matched_structure_chains: None,
        matched_seq_count: dto.total_homolog_seqs,
        matched_cluster_count: dto.matched_cluster_count as u64,
        sort_str: sort_order.as_str(),
        hits: RankedSearchHits::HomologClusters(items),
        resolved_query_accession: resolved_query.resolved_accession,
        effective_mode: None,
        fallback_reason: None,
        query_provenance: None,
    })
}

fn run_federated_search_3di<S: VaultStorage>(
    resolved: &ResolvedVaultTargets<S>,
    params: &SearchHomologsParams,
    effective_query: &str,
    options: Structural3DiQueryOptions<'_>,
    filter: &MetadataFilterSpec,
    top_limit: NonZeroU32,
    need_sequences: bool,
) -> anyhow::Result<SearchExecutionOutcome> {
    let sort_order = Structural3DiSortOrder::StructuralScoreDesc;
    let params_3di = build_3di_search_params(params, top_limit)?;
    let outcome_3di =
        resolved.search_3di_outcome_with_options(effective_query, &params_3di, filter, options)?;
    let mut hits_dto = outcome_3di.hits;
    sort_order.sort_hits(&mut hits_dto);
    hits_dto.truncate(top_limit.get() as usize);
    // Mint a StructureOnly handle strictly when all target vaults share a single unique `.p3d`
    // archive (preventing cross-archive `P3dChainId` ordinal collisions; `INV-W2A-DUAL-HANDLE-1`).
    let mut unique_p3ds: Vec<&std::sync::Arc<_>> = Vec::new();
    for (_, svc) in &resolved.targets {
        if let Some(p3d) = svc.structure_vault()
            && !unique_p3ds
                .iter()
                .any(|existing| std::sync::Arc::ptr_eq(existing, p3d))
        {
            unique_p3ds.push(p3d);
        }
    }
    let matched_structure_chains = if unique_p3ds.len() == 1 && !hits_dto.is_empty() {
        let mut chain_bm = RoaringBitmap::new();
        for hit in &hits_dto {
            chain_bm.insert(hit.chain_id);
        }
        (!chain_bm.is_empty())
            .then_some((std::sync::Arc::as_ptr(unique_p3ds[0]) as usize, chain_bm))
    } else {
        None
    };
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
        matched_structure_chains,
        matched_seq_count,
        matched_cluster_count: 0,
        sort_str: sort_order.as_str(),
        hits: RankedSearchHits::Structural3DiChains(items),
        resolved_query_accession: None,
        effective_mode: Some(outcome_3di.effective_mode),
        fallback_reason: outcome_3di.fallback_reason,
        query_provenance: None,
    })
}

#[derive(Copy, Clone)]
struct SearchResponseEnvelope<'a> {
    handle_id: Option<crate::handle_store::ResultSetHandleId>,
    handle_omitted_reason: Option<&'a str>,
    vault_label: &'a str,
    mode: SearchMode,
}

impl<S: VaultStorage> McpServer<S> {
    fn finalize_search_response(
        &self,
        env: SearchResponseEnvelope<'_>,
        outcome: SearchExecutionOutcome,
        mask: SearchProjectionMask,
        export_spec: Option<&McpExportSpec>,
    ) -> anyhow::Result<Value> {
        if let Some(exp) = export_spec {
            let exported_rows = outcome.hits.len();
            let payload_bytes = serialize_ranked_search_hits(&outcome.hits, exp.format)?;
            let (output_path, download) = self
                .write_or_sink_artifact(Some(&exp.path), payload_bytes)?
                .into_parts();
            let mut out = json!({
                "vault": env.vault_label,
                "mode": env.mode.as_str(),
                "sort": outcome.sort_str,
                "matched_seq_count": outcome.matched_seq_count,
                "exported_rows": exported_rows,
                "format": exp.format.as_str(),
                "output_path": output_path,
            });
            if let Some(obj) = out.as_object_mut() {
                super::stamp_sunk_artifact_fields(obj, download.as_ref());
            }
            if let Some(hid) = env.handle_id {
                out["handle_id"] = json!(hid);
            } else if let Some(reason) = env.handle_omitted_reason {
                out["handle_omitted_reason"] = json!(reason);
            }
            if env.mode != SearchMode::Structural3Di {
                out["matched_cluster_count"] = json!(outcome.matched_cluster_count);
            }
            if let Some(acc) = outcome.resolved_query_accession {
                out["resolved_query_accession"] = json!(acc);
            }
            if outcome.effective_mode == Some(Structural3DiEffectiveMode::Sequence1dFallback) {
                out["effective_mode"] = json!(Structural3DiEffectiveMode::Sequence1dFallback);
                if let Some(reason) = outcome.fallback_reason {
                    out["fallback_reason"] = json!(reason);
                }
            }
            return Ok(out);
        }
        let top_hits = outcome.hits.into_inline_values(mask);
        let mut out = json!({
            "vault": env.vault_label,
            "mode": env.mode.as_str(),
            "sort": outcome.sort_str,
            "matched_seq_count": outcome.matched_seq_count,
            "returned_count": top_hits.len(),
            "top_hits": top_hits,
        });
        if let Some(hid) = env.handle_id {
            out["handle_id"] = json!(hid);
        } else if let Some(reason) = env.handle_omitted_reason {
            out["handle_omitted_reason"] = json!(reason);
        }
        if env.mode != SearchMode::Structural3Di {
            out["matched_cluster_count"] = json!(outcome.matched_cluster_count);
        }
        if let Some(acc) = outcome.resolved_query_accession {
            out["resolved_query_accession"] = json!(acc);
        }
        if outcome.effective_mode == Some(Structural3DiEffectiveMode::Sequence1dFallback) {
            out["effective_mode"] = json!(Structural3DiEffectiveMode::Sequence1dFallback);
            if let Some(reason) = outcome.fallback_reason {
                out["fallback_reason"] = json!(reason);
            }
        }
        Ok(out)
    }

    /// Tool 2: `pvault_search_homologs`
    pub(crate) fn tool_search_homologs(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: SearchHomologsParams = deserialize_mcp_params("pvault_search_homologs", args)?;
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

        let where_expr = pvault_query::dsl::FilterExpr::parse_opt(params.where_clause.as_deref())?;
        // Fail-closed pre-routing handle validation before federated fan-out or optimization
        // (`INV-MCP-CROSS-TOOL-HANDLE-1`).
        let handle_vault = self.resolve_single_handle_vault_in_expr(&where_expr)?;

        let resolved = self.resolve_vault_targets(params.vault.as_deref())?;
        if resolved.targets.len() > 1 && handle_vault.is_none() {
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

        let all_siblings = self.catalog.all_query_resolution_services();
        let mut outcome = match params.mode {
            SearchMode::HomologAlign => run_mcp_search_homolog(
                &svc,
                &all_siblings,
                &params,
                &filter,
                top_limit,
                need_sequences,
            )?,
            SearchMode::Structural3Di => {
                let (effective_query, chain_suffix) =
                    self.resolve_mcp_structure_input(&params.query, "query")?;
                run_mcp_search_3di_with_siblings(&McpSearch3DiCtx {
                    svc: &svc,
                    all_resolution_siblings: &all_siblings,
                    params: &params,
                    effective_query: effective_query.as_ref(),
                    options: Structural3DiQueryOptions {
                        query_chain: chain_suffix.as_deref(),
                        staged_resolver: self.staged_structure_resolver.as_deref(),
                    },
                    filter: &filter,
                    top_limit,
                    need_sequences,
                })?
            }
        };

        let (handle_id, handle_omitted_reason, vault_label) =
            self.mint_search_homolog_handle(&svc, concrete_vname, params.mode, &mut outcome);
        self.finalize_search_response(
            SearchResponseEnvelope {
                handle_id,
                handle_omitted_reason: handle_omitted_reason.as_deref(),
                vault_label: &vault_label,
                mode: params.mode,
            },
            outcome,
            mask,
            export_spec.as_ref(),
        )
    }

    fn mint_search_homolog_handle(
        &mut self,
        svc: &VaultService<S>,
        concrete_vname: String,
        mode: SearchMode,
        outcome: &mut SearchExecutionOutcome,
    ) -> (
        Option<crate::handle_store::ResultSetHandleId>,
        Option<String>,
        String,
    ) {
        let structure_chains = (mode == SearchMode::Structural3Di)
            .then(|| outcome.matched_structure_chains.clone())
            .flatten();
        let has_struct = structure_chains
            .as_ref()
            .is_some_and(|(_, b)| !b.is_empty());
        if outcome.matched_seqs.is_empty() && !has_struct {
            return (None, None, concrete_vname);
        }
        let matched_len = outcome
            .matched_seqs
            .len()
            .max(structure_chains.as_ref().map_or(0, |(_, b)| b.len()));
        let concrete_vault_opt = Some(concrete_vname.as_str());
        match self.store_dual_handle_outcome(
            svc,
            concrete_vault_opt,
            outcome.matched_seqs.clone(),
            outcome.query_provenance.clone(),
            structure_chains,
        ) {
            crate::HandleMintOutcome::Minted(e) => {
                let (cluster_count, vname) = e.seq_binding().map_or((0, concrete_vname), |s| {
                    (s.cluster_bitmap.len(), s.vault_name.clone())
                });
                outcome.matched_cluster_count = cluster_count;
                (Some(e.handle_id), None, vname)
            }
            crate::HandleMintOutcome::Omitted(reason) => {
                outcome.matched_cluster_count = svc
                    .reader()
                    .clusters_for_bitmap(&outcome.matched_seqs)
                    .len();
                (None, reason.wire_message(matched_len), concrete_vname)
            }
        }
    }

    fn search_homologs_federated(
        &mut self,
        resolved: &ResolvedVaultTargets<S>,
        params: &SearchHomologsParams,
        top_limit: NonZeroU32,
        mask: SearchProjectionMask,
        export_spec: Option<&McpExportSpec>,
    ) -> anyhow::Result<Value> {
        let filter = MetadataFilterSpec::parse_where(params.where_clause.as_deref())?;
        let need_sequences = mask.has_sequence() || export_spec.is_some();
        let all_siblings = self.catalog.all_query_resolution_services();

        let outcome = match params.mode {
            SearchMode::HomologAlign => run_federated_search_homolog(
                &resolved.targets,
                &all_siblings,
                params,
                &filter,
                top_limit,
                need_sequences,
            )?,
            SearchMode::Structural3Di => {
                let (effective_query, chain_suffix) =
                    self.resolve_mcp_structure_input(&params.query, "query")?;
                run_federated_search_3di(
                    resolved,
                    params,
                    effective_query.as_ref(),
                    Structural3DiQueryOptions {
                        query_chain: chain_suffix.as_deref(),
                        staged_resolver: self.staged_structure_resolver.as_deref(),
                    },
                    &filter,
                    top_limit,
                    need_sequences,
                )?
            }
        };
        let (handle_id, handle_omitted_reason) = if params.mode == SearchMode::Structural3Di
            && let Some((p3d_ptr, chain_bm)) = outcome.matched_structure_chains.clone()
        {
            let matched_chains = chain_bm.len();
            match self.store_structure_handle_outcome(p3d_ptr, chain_bm) {
                crate::HandleMintOutcome::Minted(e) => (Some(e.handle_id), None),
                crate::HandleMintOutcome::Omitted(reason) => {
                    (None, reason.wire_message(matched_chains))
                }
            }
        } else {
            (None, None)
        };
        self.finalize_search_response(
            SearchResponseEnvelope {
                handle_id,
                handle_omitted_reason: handle_omitted_reason.as_deref(),
                vault_label: &resolved.target_label,
                mode: params.mode,
            },
            outcome,
            mask,
            export_spec,
        )
    }

    /// Tool 1: `pvault_lookup_accession`
    pub(crate) fn tool_lookup_accession(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: LookupAccessionParams =
            deserialize_mcp_params("pvault_lookup_accession", args)?;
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

    fn reject_pfam_family_in_domain_architecture(query: &str) -> anyhow::Result<()> {
        if is_pfam_family_token(query) {
            let q = query.trim();
            anyhow::bail!(
                "mode='domain_architecture' expects a protein accession / UniProt stem (e.g. 'P04637'), not Pfam family ID '{q}'; use pvault_query(query=\"FROM pfam_a WHERE family = '{q}'\") or pvault_inspect_cluster(target='{q}') instead"
            );
        }
        Ok(())
    }

    fn mint_federated_domain_arch_handle(
        &mut self,
        targets: &[(String, VaultService<S>)],
        bricks: &[pvault_query::reader::DomainBrick],
    ) -> Option<(crate::handle_store::ResultSetHandleId, String)> {
        let has_brick_for = |name: &str| {
            bricks.iter().any(|b| {
                b.vault
                    .as_deref()
                    .is_some_and(|v| v.eq_ignore_ascii_case(name))
            })
        };
        let (win_name, win_svc) = targets
            .iter()
            .find(|(n, s)| s.reader().domain_sidecar().is_some() && has_brick_for(n))
            .or_else(|| targets.iter().find(|(n, _)| has_brick_for(n)))
            .or_else(|| {
                targets
                    .iter()
                    .find(|(_, s)| s.reader().domain_sidecar().is_some())
            })
            .or_else(|| targets.first())?;
        let mut bm = RoaringBitmap::new();
        for b in bricks {
            if b.vault
                .as_deref()
                .is_some_and(|v| v.eq_ignore_ascii_case(win_name))
            {
                bm.insert(b.seq_id.get());
            }
        }
        let entry = self.store_handle_for_service(win_svc, Some(win_name.as_str()), bm)?;
        let vname = entry
            .seq_binding()
            .map_or_else(|| win_name.clone(), |s| s.vault_name.clone());
        Some((entry.handle_id, vname))
    }

    fn mint_federated_lookup_handle(
        &mut self,
        targets: &[(String, VaultService<S>)],
        records: &[pvault_query::service::SequenceLookupRecordDto],
    ) -> Option<(crate::handle_store::ResultSetHandleId, String)> {
        let has_pvault_hit = |name: &str, svc: &VaultService<S>| {
            records.iter().any(|rec| {
                rec.vault
                    .as_deref()
                    .is_some_and(|v| v.eq_ignore_ascii_case(name))
                    && is_pvault_lookup_record(svc.reader(), rec)
            })
        };
        let (win_name, win_svc) = targets
            .iter()
            .find(|(n, s)| {
                s.reader().entity_kind() == pvault_core::types::VaultEntityKind::FullLengthProtein
                    && has_pvault_hit(n, s)
            })
            .or_else(|| targets.iter().find(|(n, s)| has_pvault_hit(n, s)))
            .or_else(|| targets.first())?;
        let mut bm = RoaringBitmap::new();
        for rec in records {
            if rec
                .vault
                .as_deref()
                .is_some_and(|v| v.eq_ignore_ascii_case(win_name))
                && is_pvault_lookup_record(win_svc.reader(), rec)
            {
                bm.insert(rec.seq_id);
            }
        }
        let entry = self.store_handle_for_service(win_svc, Some(win_name.as_str()), bm)?;
        let vname = entry
            .seq_binding()
            .map_or_else(|| win_name.clone(), |s| s.vault_name.clone());
        Some((entry.handle_id, vname))
    }

    fn lookup_domain_architecture_federated(
        &mut self,
        target_label: &str,
        targets: &[(String, VaultService<S>)],
        query: &str,
    ) -> anyhow::Result<Value> {
        Self::reject_pfam_family_in_domain_architecture(query)?;
        let mut domain_targets: Vec<(String, VaultService<S>)> = Vec::new();
        let mut excluded_vaults: Vec<&str> = Vec::new();
        for (name, svc) in targets {
            if is_domain_architecture_vault(svc.reader()) {
                domain_targets.push((name.clone(), svc.clone()));
            } else {
                excluded_vaults.push(name.as_str());
            }
        }
        if domain_targets.is_empty() {
            let base_stem = pvault_storage::pdom::extract_uniprot_protein_stem(query);
            let stem_out = if base_stem.is_empty() {
                query.trim()
            } else {
                base_stem
            };
            return Ok(json!({
                "vault": target_label,
                "mode": "domain_architecture",
                "uniprot_stem": stem_out,
                "organism": Value::Null,
                "tax_id": Value::Null,
                "domain_count": 0,
                "returned_count": 0,
                "domains": [],
                "note": format!(
                    "No domain_slice vault (e.g. pfam_a) is loaded among requested targets [{}]; domain_architecture excludes full-length protein vaults so full-length rows are not mixed into domain_count.",
                    excluded_vaults.join(", ")
                ),
            }));
        }

        let mut arch = federated_resolve_domain_architecture(
            &domain_targets,
            query,
            FederatedDedupMode::DeduplicateByAccessionAndLength,
        )?;
        let domain_count = arch.bricks.len();
        let minted = self.mint_federated_domain_arch_handle(&domain_targets, &arch.bricks);
        let truncated = domain_count > 32;
        if truncated {
            arch.bricks.truncate(32);
        }
        let mut out = json!({
            "vault": target_label,
            "mode": "domain_architecture",
            "uniprot_stem": arch.uniprot_stem,
            "organism": arch.organism,
            "tax_id": arch.tax_id,
            "domain_count": domain_count,
            "returned_count": arch.bricks.len(),
            "domains": arch.bricks,
        });
        if let Some((hid, hv)) = minted {
            out["handle_id"] = json!(hid);
            out["handle_vault"] = json!(hv);
        }
        if !excluded_vaults.is_empty() {
            let domain_names: Vec<&str> = domain_targets.iter().map(|(n, _)| n.as_str()).collect();
            out["note"] = json!(format!(
                "Scoped domain_architecture strictly to domain_slice vault(s) [{}]; excluded full-length vault(s) [{}] from domain_count.",
                domain_names.join(", "),
                excluded_vaults.join(", ")
            ));
        }
        if truncated {
            out["truncated"] = json!(true);
        }
        Ok(out)
    }

    fn lookup_accession_federated(
        &mut self,
        target_label: &str,
        targets: &[(String, VaultService<S>)],
        params: &LookupAccessionParams,
        capped_limit: NonZeroU32,
        mask: LookupProjectionMask,
        export_spec: Option<&McpExportSpec>,
    ) -> anyhow::Result<Value> {
        if matches!(params.mode, McpLookupMode::DomainArchitecture) {
            return self.lookup_domain_architecture_federated(target_label, targets, &params.query);
        }

        let enrichment = resolve_mcp_lookup_enrichment(mask, export_spec);
        let res = resolve_lookup_records_with_fallback(
            params.mode,
            &params.query,
            capped_limit,
            Some(targets.len()),
            || {
                targets
                    .iter()
                    .any(|(_, svc)| svc.has_exact_accession_hit(&params.query))
            },
            |q| {
                federated_lookup(
                    targets,
                    q,
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                    enrichment,
                )
            },
        )?;
        let records = res.records;
        let prov = LookupMatchProvenance {
            matched_via: res.matched_via,
            fallback_used: res.fallback_used,
            isoform_base_hint: res
                .explicit_isoform_base
                .as_ref()
                .map(pvault_core::types::CanonicalBaseAc::as_str),
        };
        let matched_count = records.len();
        let domain_omission = if matches!(params.mode, McpLookupMode::Exact) {
            pvault_query::service::federated_exact_fallback_domain_omission(
                targets,
                &params.query,
                &records,
            )
        } else {
            None
        };
        let minted = self.mint_federated_lookup_handle(targets, &records);
        if let Some(exp) = export_spec {
            let mut out = self.export_lookup_records_payload(
                &records,
                exp,
                LookupExportMeta {
                    handle_id: minted.as_ref().map(|(h, _)| *h),
                    vault_label: target_label,
                    domain_omission: domain_omission.as_ref(),
                    query: &params.query,
                    prov,
                },
            )?;
            if let Some((_, hv)) = minted {
                out["handle_vault"] = json!(hv);
            }
            return Ok(out);
        }

        let mut out = format_lookup_matches_payload(
            LookupMatchesPayloadSpec {
                handle_id: minted.as_ref().map(|(h, _)| *h),
                vault_label: target_label,
                requested_limit: params.limit,
                capped_limit,
                mask,
                include_vault_key: true,
            },
            records,
        );
        if let Some((_, hv)) = minted {
            out["handle_vault"] = json!(hv);
        }
        let pfam_fallback_vault = (matched_count == 0 && is_pfam_family_token(&params.query))
            .then(|| {
                targets
                    .iter()
                    .find(|(_, s)| {
                        s.reader().entity_kind() == pvault_core::types::VaultEntityKind::DomainSlice
                    })
                    .map(|(name, _)| name.as_str())
            })
            .flatten();
        attach_lookup_hints_with_provenance(
            &mut out,
            domain_omission.as_ref(),
            &params.query,
            matched_count,
            pfam_fallback_vault,
            prov,
        );
        Ok(out)
    }

    fn lookup_domain_architecture_single_vault(
        &mut self,
        params: &LookupAccessionParams,
    ) -> anyhow::Result<Value> {
        const MAX_INLINE_DOMAIN_BRICKS: usize = 48;
        Self::reject_pfam_family_in_domain_architecture(&params.query)?;
        let (concrete_vname, svc) = self.resolve_domain_capable_vault(params.vault.as_deref())?;
        if !is_domain_architecture_vault(svc.reader()) {
            let base_stem = pvault_storage::pdom::extract_uniprot_protein_stem(&params.query);
            let stem_out = if base_stem.is_empty() {
                params.query.trim()
            } else {
                base_stem
            };
            return Ok(json!({
                "vault": concrete_vname,
                "mode": "domain_architecture",
                "uniprot_stem": stem_out,
                "organism": Value::Null,
                "tax_id": Value::Null,
                "domain_count": 0,
                "returned_count": 0,
                "domains": [],
                "note": format!(
                    "Vault '{concrete_vname}' is a full-length protein vault without domain annotations; mode='domain_architecture' requires a domain_slice vault (e.g. pfam_a) so full-length rows are not mixed into domain_count."
                ),
            }));
        }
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
        let (handle_id, vault_label) = match handle {
            Some(h) => (
                Some(h.handle_id),
                h.seq_binding()
                    .map_or(concrete_vname, |s| s.vault_name.clone()),
            ),
            None => (None, concrete_vname),
        };
        let mut out = json!({
            "vault": vault_label,
            "mode": "domain_architecture",
            "uniprot_stem": arch.uniprot_stem,
            "organism": arch.organism,
            "tax_id": arch.tax_id,
            "domain_count": domain_count,
            "returned_count": arch.bricks.len(),
            "domains": arch.bricks,
        });
        if let Some(hid) = handle_id {
            out["handle_id"] = json!(hid);
        }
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

        let enrichment = resolve_mcp_lookup_enrichment(mask, export_spec);
        let res = resolve_lookup_records_with_fallback(
            params.mode,
            &params.query,
            capped_limit,
            None,
            || svc.has_exact_accession_hit(&params.query),
            |q| svc.lookup(q, enrichment),
        )?;
        let records = res.records;
        let prov = LookupMatchProvenance {
            matched_via: res.matched_via,
            fallback_used: res.fallback_used,
            isoform_base_hint: res
                .explicit_isoform_base
                .as_ref()
                .map(pvault_core::types::CanonicalBaseAc::as_str),
        };
        let matched_count = records.len();
        let mut bm = RoaringBitmap::new();
        for rec in &records {
            if is_pvault_lookup_record(svc.reader(), rec) {
                bm.insert(rec.seq_id);
            }
        }
        let handle = self.store_handle_for_service(&svc, concrete_vault_opt, bm);
        let (handle_id, vault_label) = match handle {
            Some(h) => (
                Some(h.handle_id),
                h.seq_binding()
                    .map_or(concrete_vname, |s| s.vault_name.clone()),
            ),
            None => (None, concrete_vname),
        };
        let domain_omission = if matches!(params.mode, McpLookupMode::Exact) {
            svc.exact_fallback_domain_omission(&params.query, &vault_label, false, &records)
        } else {
            None
        };

        if let Some(exp) = export_spec {
            return self.export_lookup_records_payload(
                &records,
                exp,
                LookupExportMeta {
                    handle_id,
                    vault_label: &vault_label,
                    domain_omission: domain_omission.as_ref(),
                    query: &params.query,
                    prov,
                },
            );
        }

        let mut out = format_lookup_matches_payload(
            LookupMatchesPayloadSpec {
                handle_id,
                vault_label: &vault_label,
                requested_limit: params.limit,
                capped_limit,
                mask,
                include_vault_key: false,
            },
            records,
        );
        let pfam_fallback_vault = (matched_count == 0
            && svc.reader().entity_kind() == pvault_core::types::VaultEntityKind::DomainSlice
            && is_pfam_family_token(&params.query))
        .then_some(vault_label.as_str());
        attach_lookup_hints_with_provenance(
            &mut out,
            domain_omission.as_ref(),
            &params.query,
            matched_count,
            pfam_fallback_vault,
            prov,
        );
        Ok(out)
    }

    fn export_lookup_records_payload(
        &mut self,
        records: &[pvault_query::service::SequenceLookupRecordDto],
        exp: &McpExportSpec,
        meta: LookupExportMeta<'_>,
    ) -> anyhow::Result<Value> {
        let payload_bytes = serialize_wide_lookup_records(records, exp.format)?;
        let (out_path, download) = self
            .write_or_sink_artifact(Some(&exp.path), payload_bytes)?
            .into_parts();
        let mut out = json!({
            "vault": meta.vault_label,
            "matched_count": records.len(),
            "exported_rows": records.len(),
            "format": exp.format.as_str(),
            "output_path": out_path,
        });
        if let Some(obj) = out.as_object_mut() {
            super::stamp_sunk_artifact_fields(obj, download.as_ref());
        }
        if let Some(hid) = meta.handle_id {
            out["handle_id"] = json!(hid);
        }
        attach_lookup_hints_with_provenance(
            &mut out,
            meta.domain_omission,
            meta.query,
            records.len(),
            None,
            meta.prov,
        );
        Ok(out)
    }
}

fn build_mcp_lookup_query<'a>(
    mode: McpLookupMode,
    query: &'a str,
    capped_limit: NonZeroU32,
    federated_target_count: Option<usize>,
    residues_buf: &'a mut Vec<Residue>,
) -> anyhow::Result<LookupQuery<'a>> {
    match mode {
        McpLookupMode::Exact => Ok(LookupQuery::ExactAccession(query)),
        McpLookupMode::Prefix => Ok(LookupQuery::AccessionPrefix {
            prefix: query,
            limit: capped_limit,
        }),
        McpLookupMode::Stem => Ok(LookupQuery::AccessionStem {
            stem: query,
            limit: capped_limit,
        }),
        McpLookupMode::SeqId => {
            if let Some(target_count) = federated_target_count {
                anyhow::bail!(
                    "Vault-local `seq_id` lookup requires a single concrete `.pvault` target (cannot fan out across {target_count} vaults)"
                );
            }
            let raw_id: u32 = query
                .trim_start_matches("seq_")
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid SeqId '{query}'"))?;
            let seq_id =
                SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId '{raw_id}'"))?;
            Ok(LookupQuery::BySeqId(seq_id))
        }
        McpLookupMode::SeqHash => {
            residues_buf.clear();
            residues_buf.extend(query.bytes().filter_map(Residue::from_ascii));
            Ok(LookupQuery::BySequenceHash {
                residues: residues_buf.as_slice(),
                limit: capped_limit,
            })
        }
        McpLookupMode::DomainArchitecture => unreachable!(),
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum LookupMatchVia {
    Exact = 1,
    Prefix = 2,
    AccessionStem = 3,
    SeqId = 4,
    SeqHash = 5,
}

const _: () = assert!(core::mem::size_of::<Option<LookupMatchVia>>() == 1);

impl LookupMatchVia {
    #[inline]
    const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Prefix => "prefix",
            Self::AccessionStem => "accession_stem",
            Self::SeqId => "seq_id",
            Self::SeqHash => "seq_hash",
        }
    }

    #[inline]
    const fn from_mode(mode: McpLookupMode) -> Self {
        match mode {
            McpLookupMode::Exact => Self::Exact,
            McpLookupMode::Prefix => Self::Prefix,
            McpLookupMode::Stem | McpLookupMode::DomainArchitecture => Self::AccessionStem,
            McpLookupMode::SeqId => Self::SeqId,
            McpLookupMode::SeqHash => Self::SeqHash,
        }
    }
}

struct LookupResolution {
    records: Vec<pvault_query::service::SequenceLookupRecordDto>,
    matched_via: Option<LookupMatchVia>,
    fallback_used: bool,
    explicit_isoform_base: Option<pvault_core::types::CanonicalBaseAc>,
}

fn resolve_lookup_records_with_fallback<FExact, FLookup>(
    mode: McpLookupMode,
    query: &str,
    capped_limit: NonZeroU32,
    federated_target_count: Option<usize>,
    has_true_exact: FExact,
    run_lookup: FLookup,
) -> anyhow::Result<LookupResolution>
where
    FExact: FnOnce() -> bool,
    FLookup:
        Fn(LookupQuery<'_>) -> anyhow::Result<Vec<pvault_query::service::SequenceLookupRecordDto>>,
{
    let mut residues_buf = Vec::new();
    let initial_query = build_mcp_lookup_query(
        mode,
        query,
        capped_limit,
        federated_target_count,
        &mut residues_buf,
    )?;
    let explicit_isoform_base = matches!(mode, McpLookupMode::Exact)
        .then(|| pvault_core::types::accession::extract_explicit_uniprot_isoform_base(query))
        .flatten();
    let mut records = run_lookup(initial_query)?;
    let mut matched_via = (!records.is_empty()).then(|| {
        if matches!(mode, McpLookupMode::Exact) {
            if has_true_exact() {
                LookupMatchVia::Exact
            } else {
                LookupMatchVia::AccessionStem
            }
        } else {
            LookupMatchVia::from_mode(mode)
        }
    });
    let mut fallback_used =
        matches!(mode, McpLookupMode::Exact) && matched_via == Some(LookupMatchVia::AccessionStem);
    if records.is_empty() && matches!(mode, McpLookupMode::Exact) && explicit_isoform_base.is_none()
    {
        records = run_lookup(LookupQuery::AccessionStem {
            stem: query,
            limit: capped_limit,
        })?;
        if !records.is_empty() {
            matched_via = Some(LookupMatchVia::AccessionStem);
            fallback_used = true;
        } else if is_likely_raw_aa_sequence(query) {
            residues_buf.clear();
            residues_buf.extend(query.trim().bytes().filter_map(Residue::from_ascii));
            records = run_lookup(LookupQuery::BySequenceHash {
                residues: residues_buf.as_slice(),
                limit: capped_limit,
            })?;
            if !records.is_empty() {
                matched_via = Some(LookupMatchVia::SeqHash);
                fallback_used = true;
            }
        }
    }
    Ok(LookupResolution {
        records,
        matched_via,
        fallback_used,
        explicit_isoform_base,
    })
}

#[derive(Copy, Clone)]
struct LookupMatchProvenance<'a> {
    matched_via: Option<LookupMatchVia>,
    fallback_used: bool,
    isoform_base_hint: Option<&'a str>,
}

impl LookupMatchProvenance<'_> {
    fn stamp_into(self, out: &mut Value) {
        if let Some(via) = self.matched_via {
            out["matched_via"] = json!(via.as_str());
        }
        out["fallback_used"] = json!(self.fallback_used);
    }
}

#[derive(Copy, Clone)]
struct LookupExportMeta<'a> {
    handle_id: Option<crate::ResultSetHandleId>,
    vault_label: &'a str,
    domain_omission: Option<&'a pvault_query::service::ExactFallbackDomainOmission>,
    query: &'a str,
    prov: LookupMatchProvenance<'a>,
}

fn attach_lookup_hints_with_provenance(
    out: &mut Value,
    domain_omission: Option<&pvault_query::service::ExactFallbackDomainOmission>,
    query: &str,
    matched_count: usize,
    pfam_fallback_vault: Option<&str>,
    prov: LookupMatchProvenance<'_>,
) {
    prov.stamp_into(out);
    if let Some(om) = domain_omission {
        out["additional_domains_omitted"] = json!(om.additional_domains_omitted);
        out["hint"] = json!(om.format_hint(query, false));
    } else if matched_count == 0
        && let Some(base_acc) = prov.isoform_base_hint
    {
        out["hint"] = json!(format!(
            "Requested isoform '{query}' was not found under mode='exact' (fail-closed: no silent fallback to canonical '{base_acc}'). Use mode='stem' or query '{base_acc}' if canonical fallback is desired."
        ));
    } else if prov.fallback_used
        && let Some(via) = prov.matched_via
    {
        out["hint"] = json!(format!(
            "Exact accession '{query}' was not found; matched via {} fallback.",
            via.as_str()
        ));
    } else if let Some(domain_vault) = pfam_fallback_vault {
        out["hint"] = json!(format_pfam_family_lookup_hint(query, domain_vault));
    } else if matched_count == 0
        && let Some((pdb_id, chain)) = parse_pdb_accession_token(query)
    {
        out["hint"] = json!(format_pdb_lookup_hint(pdb_id, chain));
    } else if matched_count == 0 && is_likely_raw_aa_sequence(query) {
        out["hint"] = json!(
            "No exact sequence hash match; use pvault_search_homologs(query=...) for homology search."
        );
    }
}

/// Pure-ASCII stack detector identifying raw amino-acid sequences (`len >= 10`, strictly
/// canonical AA letters + `U`/`O`/`X`, zero digits/underscores/punctuation/whitespace) for
/// post-miss `mode="exact"` -> `SeqHash` fallback without false-triggering on accessions,
/// `UniProt` entry names, PDB IDs, Pfam IDs, or short gene symbols.
fn is_likely_raw_aa_sequence(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.len() < 10 || !trimmed.is_ascii() {
        return false;
    }
    trimmed.bytes().all(|b| {
        b.is_ascii_alphabetic()
            && matches!(
                b.to_ascii_uppercase(),
                b'A' | b'C'
                    | b'D'
                    | b'E'
                    | b'F'
                    | b'G'
                    | b'H'
                    | b'I'
                    | b'K'
                    | b'L'
                    | b'M'
                    | b'N'
                    | b'P'
                    | b'Q'
                    | b'R'
                    | b'S'
                    | b'T'
                    | b'V'
                    | b'W'
                    | b'Y'
                    | b'U'
                    | b'O'
                    | b'X'
            )
    })
}

/// Pure-ASCII stack detector matching 4-char PDB codes (`6FM1`) or chain-qualified PDB codes
/// (`6FM1_A`, `6FM1:A`, `6FM1.A`). Rejects leading `0` or alphabetic gene symbols (`EGFR`, `TP53`).
fn parse_pdb_accession_token(raw: &str) -> Option<(&str, Option<&str>)> {
    let trimmed = raw.trim();
    if trimmed.len() < 4 || !trimmed.is_ascii() {
        return None;
    }
    let bytes = trimmed.as_bytes();
    if !matches!(bytes[0], b'1'..=b'9') || !bytes[1..4].iter().all(u8::is_ascii_alphanumeric) {
        return None;
    }
    let pdb_id = &trimmed[..4];
    if trimmed.len() == 4 {
        return Some((pdb_id, None));
    }
    if matches!(bytes[4], b'_' | b':' | b'.') {
        let chain = &trimmed[5..];
        if !chain.is_empty() && chain.len() <= 4 && chain.bytes().all(|b| b.is_ascii_alphanumeric())
        {
            return Some((pdb_id, Some(chain)));
        }
    }
    None
}

fn format_pdb_lookup_hint(pdb_id: &str, chain: Option<&str>) -> String {
    let pdb_upper = pdb_id.to_ascii_uppercase();
    match chain {
        Some(ch) => {
            let acc = format!("{pdb_upper}_{ch}");
            format!(
                "Query '{pdb_id}_{ch}' looks like a PDB structure chain ID; pvault_lookup_accession searches sequence vaults. Use pvault_query(query=\"FROM structures WHERE accession = '{acc}'\") or pvault_measure_3d_geometry(accession='{acc}') instead."
            )
        }
        None => format!(
            "Query '{pdb_id}' looks like a 4-char PDB ID; pvault_lookup_accession searches sequence vaults. Use pvault_query(query=\"FROM structures WHERE accession ^= '{pdb_upper}'\") to list its 3D chains and mapped UniProt accessions."
        ),
    }
}

fn format_pfam_family_lookup_hint(query: &str, vault_name: &str) -> String {
    let q = query.trim();
    format!(
        "Query '{q}' looks like a Pfam family accession on domain_slice vault '{vault_name}'; pvault_lookup_accession searches member sequence accessions. Use pvault_inspect_cluster(target='{q}', vault='{vault_name}') or pvault_query(query=\"FROM {vault_name} WHERE family = '{q}'\") instead."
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
    let mut previews: Vec<Value> = records
        .into_iter()
        .take(max_inline)
        .map(|rec| format_lookup_record_inline(rec, spec.mask, fmt_opts))
        .collect();
    if spec.include_vault_key && previews.len() > 1 {
        let mut seen_seqs: Vec<(usize, String)> = Vec::with_capacity(previews.len());
        for (idx, item) in previews.iter_mut().enumerate() {
            let Some(obj) = item.as_object_mut() else {
                continue;
            };
            let Some(seq) = obj.get("sequence").and_then(Value::as_str) else {
                continue;
            };
            if seq.is_empty() {
                continue;
            }
            if let Some(&(first_idx, _)) = seen_seqs.iter().find(|(_, s)| s == seq) {
                obj.remove("sequence");
                obj.insert("sequence_same_as_match".to_owned(), json!(first_idx));
            } else {
                seen_seqs.push((idx, seq.to_owned()));
            }
        }
    }
    let returned_count = previews.len();
    let limit_clamped =
        spec.requested_limit.get() > spec.capped_limit.get() && matched_count >= max_inline;
    let truncated = returned_count < matched_count || limit_clamped;

    let mut out = json!({
        "vault": spec.vault_label,
        "matched_count": matched_count,
        "returned_count": returned_count,
        "matches": previews,
    });
    if let Some(hid) = spec.handle_id {
        out["handle_id"] = json!(hid);
    }
    if truncated {
        out["truncated"] = json!(true);
    }
    out
}

#[cfg(test)]
mod raw_aa_fallback_tests {
    use super::is_likely_raw_aa_sequence;

    #[test]
    fn raw_aa_detector_accepts_protein_sequences_and_rejects_accessions() {
        assert!(is_likely_raw_aa_sequence("MKTVRQERLKSIVRILERSKEPVSGAQ"));
        assert!(is_likely_raw_aa_sequence("  acdefghiklmnpqrstvwy  "));
        for not_seq in [
            "P04637",
            "Q9Y6K9",
            "EGFR_HUMAN",
            "1QYS_A",
            "PF00069",
            "TP53",
            "AF-P04637-F1",
            "SHORTSEQ",
            "MKTVRQERLK123",
            "MKTVR QERLKSIVRI",
        ] {
            assert!(
                !is_likely_raw_aa_sequence(not_seq),
                "'{not_seq}' must NOT trigger raw AA SeqHash fallback"
            );
        }
    }

    #[test]
    fn federated_lookup_deduplicates_identical_inline_sequences_only_when_federated() {
        use super::{
            LookupMatchesPayloadSpec, LookupProjectionMask, format_lookup_matches_payload,
        };
        use pvault_core::biophysics::BiophysicsSummaryDto;
        use pvault_query::service::SequenceLookupRecordDto;
        use std::num::NonZeroU32;

        let mk = |vault: &str, acc: &str, seq: &str| SequenceLookupRecordDto {
            vault: Some(vault.to_owned()),
            seq_id: 1,
            cluster_id: 1,
            is_centroid: true,
            family_id: None,
            family_name: None,
            accession: acc.to_owned(),
            description: "Rubisco".to_owned(),
            tax_id: None,
            taxon_label: None,
            seq_len: u16::try_from(seq.len()).expect("len"),
            canonical_span: None,
            termini: pvault_query::service::TerminiFlagsDto::default(),
            aligned_span: None,
            pct_id_to_centroid: 100,
            cov_to_centroid: 100,
            has_3d: true,
            conf_count: 1,
            sequence: seq.to_owned(),
            biophysics: BiophysicsSummaryDto::default(),
            exact_mass: None,
            matched_motifs: Vec::new(),
        };
        let same_seq = "MSPQTETKASVGFKAGVKDYKLTYYTPEYETKDTDILAAFRVTPQPGVPPEEAGAAVAAESSTGTWTTVWTDGLTSLDRYKGRCYHIEPVAGEENQYIAYVAYPLDLFEEGSVTNMFTSIVGNVFGFKALRALRLEDLRIPPAYVKTFQGPPHGIQVERDKLNKYGRPLLGCTIKPKLGLSAKNYGRAVYECLRGGLDFTKDDENVNSQPFMRWRDRFLFCAEAIYKAQAETGEIKGHYLNATAGTCEEMMKRAVFARELGVPIVMHDYLTGGFTANTSLAHYCRDNGLLLHIHRAMHAVIDRQKNHGMHFRVLAKALRLSGGDHIHAGTVVGKLEGEREITLGFVDLLRDDFIEKDRSRGIYFTQDWVSLPGVLPVASGGIHVWHMPALTEIFGDDSVLQFGGGTLGHPWGNAPGAVANRVALEACVQARNEGRDLAREGNEIIREACKWSPELAAACEVWKEIKFEFPAMDTV";
        let diff_seq = "MKTVRQERLKSIVRILERSKEPVSGAQ";

        let fed = format_lookup_matches_payload(
            LookupMatchesPayloadSpec {
                vault_label: "all",
                mask: LookupProjectionMask::default(),
                requested_limit: NonZeroU32::new(8).expect("nz"),
                capped_limit: NonZeroU32::new(8).expect("nz"),
                handle_id: None,
                include_vault_key: true,
            },
            vec![
                mk("sprot2503", "P00875", same_seq),
                mk("uniref30_2601", "P00875", same_seq),
                mk("pfam_a", "P00875/1-27", diff_seq),
            ],
        );
        let matches = fed["matches"].as_array().expect("matches");
        assert_eq!(matches[0]["sequence"].as_str(), Some(same_seq));
        assert!(matches[0].get("sequence_same_as_match").is_none());
        assert!(matches[1].get("sequence").is_none());
        assert_eq!(matches[1]["sequence_same_as_match"].as_u64(), Some(0));
        assert_eq!(matches[2]["sequence"].as_str(), Some(diff_seq));
        assert!(matches[2].get("sequence_same_as_match").is_none());

        // Single-vault lookup retains sequence verbatim on every entry.
        let single = format_lookup_matches_payload(
            LookupMatchesPayloadSpec {
                vault_label: "sprot2503",
                mask: LookupProjectionMask::default(),
                requested_limit: NonZeroU32::new(8).expect("nz"),
                capped_limit: NonZeroU32::new(8).expect("nz"),
                handle_id: None,
                include_vault_key: false,
            },
            vec![
                mk("sprot2503", "P00875_A", same_seq),
                mk("sprot2503", "P00875_B", same_seq),
            ],
        );
        let s_matches = single["matches"].as_array().expect("single matches");
        assert_eq!(s_matches[0]["sequence"].as_str(), Some(same_seq));
        assert_eq!(s_matches[1]["sequence"].as_str(), Some(same_seq));
        assert!(s_matches[1].get("sequence_same_as_match").is_none());
    }
}
