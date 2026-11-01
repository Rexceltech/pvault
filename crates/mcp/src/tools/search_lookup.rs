//! Homolog/3Di Search and Single-Vault/Federated Accession Lookup MCP Tools.

use super::{cap_inline_sequence, decode_seq_string, is_pvault_lookup_record};
use crate::McpServer;
use crate::protocol::{
    LookupAccessionParams, LookupProjectionMask, McpExportFormat, McpExportSpec, McpLookupMode,
    SearchHomologsParams, SearchMode, SearchProjectionMask, Structural3DiSortOrder,
};
use pvault_core::search::{
    CompositionBiasMode, EValueThreshold, HomologSearchPassMode, ScoringMode,
};
use pvault_core::types::{P3dChainId, Residue, SeqId};
use pvault_query::dsl::FilterSortOrder;
use pvault_query::reader::{HomologSearchParams as QueryHomologSearchParams, LookupQuery};
use pvault_query::service::{
    FederatedDedupMode, HomologClusterHitDto, HomologSortOrder, MetadataFilterSpec,
    P3dStructuralSearchHitDto, SequenceLookupRecordDto, VaultService, federated_lookup,
    federated_resolve_domain_architecture, federated_search_3di_by_query_str,
    federated_search_homologs,
};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde_json::{Value, json};
use std::io::Write;
use std::num::NonZeroU32;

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
    }
}

fn format_homolog_cluster_hit<S: VaultStorage>(
    reader: Option<&pvault_storage::reader::VaultReader<S>>,
    c: HomologClusterHitDto,
    mask: SearchProjectionMask,
) -> Value {
    let mut obj = json!({
        "cluster_id": c.cluster_id,
        "centroid_seq_id": c.centroid_seq_id,
        "centroid_accession": c.centroid_accession,
        "alignment_score": c.alignment_score,
        "bit_score": c.bit_score,
        "e_value": c.e_value,
        "pct_id_to_query": c.pct_id_to_query,
        "core_pct_id": c.core_pct_id,
        "cov_query": c.cov_query,
        "member_count": c.member_count,
    });
    if let Some(ref fam) = c.family_name {
        obj["family_name"] = json!(fam);
    }
    if let Some(v) = c.vault {
        obj["vault"] = json!(v);
    }
    if mask.has_description() {
        obj["description"] = json!(c.centroid_description);
    }
    if mask.has_sequence()
        && let Some(r) = reader
    {
        let seq = cap_inline_sequence(decode_seq_string(r, c.centroid_seq_id));
        obj["sequence"] = json!(seq);
    }
    obj
}

fn format_3di_search_hit<S: VaultStorage>(
    svc: Option<&VaultService<S>>,
    h: &P3dStructuralSearchHitDto,
    mask: SearchProjectionMask,
) -> Value {
    let mut obj = json!({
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
    });
    if mask.has_description() {
        obj["description"] = json!(h.description);
    }
    if mask.has_sequence()
        && let Some(s) = svc
        && let Some(p3d) = s.structure_vault()
        && let Some(cid) = P3dChainId::new(h.chain_id)
        && let Ok(chain) = p3d.load_chain(cid)
    {
        let seq_str: String = chain
            .residues
            .iter()
            .map(|r| char::from(r.to_ascii_upper()))
            .collect();
        obj["sequence"] = json!(cap_inline_sequence(seq_str));
    }
    obj
}

fn run_mcp_search_homolog<S: VaultStorage>(
    svc: &VaultService<S>,
    params: &SearchHomologsParams,
    filter: &MetadataFilterSpec,
    top_limit: NonZeroU32,
    mask: SearchProjectionMask,
) -> anyhow::Result<(RoaringBitmap, Vec<Value>, &'static str)> {
    let sort_order = resolve_homolog_sort(params.sort.as_deref())?;
    let search_params = build_homolog_search_params(params);
    let mut res =
        svc.search_homologs_with_params(&params.query, &search_params, filter, top_limit)?;
    sort_order.sort_clusters(&mut res.dto.clusters);
    let hits: Vec<Value> = res
        .dto
        .clusters
        .into_iter()
        .map(|c| format_homolog_cluster_hit(Some(svc.reader()), c, mask))
        .collect();
    Ok((res.matched_bitmap, hits, sort_order.as_str()))
}

fn run_mcp_search_3di<S: VaultStorage>(
    svc: &VaultService<S>,
    params: &SearchHomologsParams,
    filter: &MetadataFilterSpec,
    top_limit: NonZeroU32,
    mask: SearchProjectionMask,
) -> anyhow::Result<(RoaringBitmap, Vec<Value>, &'static str)> {
    let sort_order = resolve_3di_sort(params.sort.as_deref())?;
    let mut hits_dto = svc.search_3di_by_query_str(&params.query, 0, top_limit)?;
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
    let hits: Vec<Value> = hits_dto
        .iter()
        .map(|h| format_3di_search_hit(Some(svc), h, mask))
        .collect();
    Ok((bm, hits, sort_order.as_str()))
}

fn format_lookup_record_inline(
    rec: SequenceLookupRecordDto,
    mask: LookupProjectionMask,
    include_vault_key: bool,
) -> Value {
    let seq = cap_inline_sequence(rec.sequence);
    let mut map = serde_json::Map::with_capacity(14);
    if include_vault_key && let Some(v) = rec.vault {
        map.insert("vault".to_owned(), json!(v));
    }
    map.insert("seq_id".to_owned(), json!(rec.seq_id));
    map.insert("cluster_id".to_owned(), json!(rec.cluster_id));
    map.insert("accession".to_owned(), json!(rec.accession));
    map.insert("description".to_owned(), json!(rec.description));
    if let Some(tid) = rec.tax_id {
        map.insert("tax_id".to_owned(), json!(tid));
    }
    if let Some(fam) = rec.family_name {
        map.insert("family_name".to_owned(), json!(fam));
    }
    map.insert("seq_len".to_owned(), json!(rec.seq_len));
    map.insert("has_3d".to_owned(), json!(rec.has_3d));
    map.insert("sequence".to_owned(), json!(seq));
    if mask.has_cluster_delta() {
        map.insert("is_centroid".to_owned(), json!(rec.is_centroid));
        if let Some(fid) = rec.family_id {
            map.insert("family_id".to_owned(), json!(fid));
        }
        map.insert(
            "pct_id_to_centroid".to_owned(),
            json!(rec.pct_id_to_centroid),
        );
        map.insert("cov_to_centroid".to_owned(), json!(rec.cov_to_centroid));
    }
    if mask.has_biophysics() {
        map.insert("biophysics".to_owned(), json!(rec.biophysics));
    }
    Value::Object(map)
}

fn serialize_wide_lookup_records(
    records: &[SequenceLookupRecordDto],
    format: McpExportFormat,
) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(records.len().saturating_mul(256));
    match format {
        McpExportFormat::Fasta => {
            for rec in records {
                writeln!(
                    buf,
                    ">{} {} seq_id={} cluster_id={} len={}",
                    rec.accession, rec.description, rec.seq_id, rec.cluster_id, rec.seq_len
                )?;
                writeln!(buf, "{}", rec.sequence)?;
            }
        }
        McpExportFormat::Jsonl => {
            for rec in records {
                serde_json::to_writer(&mut buf, rec)?;
                buf.push(b'\n');
            }
        }
        McpExportFormat::Tsv => {
            writeln!(
                buf,
                "seq_id\tcluster_id\tis_centroid\taccession\tdescription\ttax_id\tfamily_id\tfamily_name\tseq_len\tpct_id_to_centroid\tcov_to_centroid\thas_3d\tpi\tgravy\tnet_charge_ph74\tseq_entropy\taliphatic_index\tcys_count\tcys_pct\tpro_count\ttrp_tyr_count\taromatic_pct\tfcr\ta280\tmax_hydro_19\tmw_da\tsequence"
            )?;
            for rec in records {
                let b = &rec.biophysics;
                writeln!(
                    buf,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.4}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.2}\t{}",
                    rec.seq_id,
                    rec.cluster_id,
                    rec.is_centroid,
                    rec.accession,
                    rec.description.replace(['\t', '\n', '\r'], " "),
                    rec.tax_id.map_or_else(String::new, |v| v.to_string()),
                    rec.family_id.map_or_else(String::new, |v| v.to_string()),
                    rec.family_name.as_deref().unwrap_or(""),
                    rec.seq_len,
                    rec.pct_id_to_centroid,
                    rec.cov_to_centroid,
                    rec.has_3d,
                    b.pi,
                    b.gravy,
                    b.net_charge_ph74,
                    b.seq_entropy,
                    b.aliphatic_index,
                    b.cys_count,
                    b.cys_pct,
                    b.pro_count,
                    b.trp_tyr_count,
                    b.aromatic_pct,
                    b.fcr,
                    b.a280,
                    b.max_hydro_19,
                    b.mw_da,
                    rec.sequence
                )?;
            }
        }
    }
    Ok(buf)
}

impl<S: VaultStorage> McpServer<S> {
    /// Tool 2: `pvault_search_homologs`
    pub(crate) fn tool_search_homologs(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: SearchHomologsParams = serde_json::from_value(args.clone())?;
        let mask = params.projection_mask();
        let export_spec = params.export_spec()?;
        let top_limit = NonZeroU32::new(params.limit.map_or(10, |l| l.get().min(32)))
            .unwrap_or(NonZeroU32::MIN);

        let resolved = self.resolve_vault_targets(params.vault.as_deref())?;
        if resolved.targets.len() > 1 {
            return Self::search_homologs_federated(
                &resolved.target_label,
                &resolved.targets,
                &params,
                top_limit,
                mask,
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
            SearchMode::HomologAlign => {
                run_mcp_search_homolog(&svc, &params, &filter, top_limit, mask)?
            }
            SearchMode::Structural3Di => {
                run_mcp_search_3di(&svc, &params, &filter, top_limit, mask)?
            }
        };

        let entry =
            self.store_handle_for_vault(svc.reader(), concrete_vault_opt, matched_seqs.clone());
        if let Some(ref exp) = export_spec {
            return self.export_filter_bitmap_records(
                &svc,
                &entry,
                &matched_seqs,
                FilterSortOrder::SeqIdAsc,
                exp,
            );
        }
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

    fn search_homologs_federated(
        target_label: &str,
        targets: &[(String, VaultService<S>)],
        params: &SearchHomologsParams,
        top_limit: NonZeroU32,
        mask: SearchProjectionMask,
    ) -> anyhow::Result<Value> {
        let borrowed: Vec<(&str, VaultService<S>)> = targets
            .iter()
            .map(|(n, s)| (n.as_str(), s.clone()))
            .collect();
        let filter = MetadataFilterSpec::parse_where(params.where_clause.as_deref())?;

        match params.mode {
            SearchMode::HomologAlign => {
                let sort_order = resolve_homolog_sort(params.sort.as_deref())?;
                let search_params = build_homolog_search_params(params);
                let mut dto = federated_search_homologs(
                    &borrowed,
                    &params.query,
                    &search_params,
                    &filter,
                    top_limit,
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                )?;
                sort_order.sort_clusters(&mut dto.clusters);
                let top_hits: Vec<Value> = dto
                    .clusters
                    .into_iter()
                    .map(|c| {
                        let v_reader = c.vault.as_deref().and_then(|vn| {
                            targets
                                .iter()
                                .find(|(n, _)| n == vn)
                                .map(|(_, s)| s.reader().as_ref())
                        });
                        format_homolog_cluster_hit(v_reader, c, mask)
                    })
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
                let mut hits_dto =
                    federated_search_3di_by_query_str(&borrowed, &params.query, 0, top_limit)?;
                sort_order.sort_hits(&mut hits_dto);
                let first_svc = targets.first().map(|(_, s)| s);
                let top_hits: Vec<Value> = hits_dto
                    .iter()
                    .map(|h| format_3di_search_hit(first_svc, h, mask))
                    .collect();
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

        let mut records = federated_lookup(
            &borrowed,
            lookup_query,
            FederatedDedupMode::DeduplicateByAccessionAndLength,
        )?;
        if records.is_empty() && matches!(params.mode, McpLookupMode::Exact) {
            records = federated_lookup(
                &borrowed,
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

        let previews: Vec<Value> = records
            .into_iter()
            .take(5)
            .map(|rec| format_lookup_record_inline(rec, mask, true))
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
        mask: LookupProjectionMask,
        export_spec: Option<&McpExportSpec>,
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

        let previews: Vec<Value> = records
            .into_iter()
            .take(5)
            .map(|rec| format_lookup_record_inline(rec, mask, false))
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
