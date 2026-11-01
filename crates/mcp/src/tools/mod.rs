//! Domain Tool Implementations for `McpServer<S>` (`pvault_mcp::tools`).
//!
//! All 8 consolidated MCP tools delegate core query, difference-array cluster inspection, metadata & motif
//! filtering, monomer/multimer MSA synthesis, local `NeRF` 3D segment geometry, construct violation scanning,
//! co-evolutionary epistasis, and phylogenetic subclade slicing to [`VaultService<S>`] while keeping
//! stateful `ResultSetStore` handle registration in the MCP session layer.

mod msa_construct;
mod search_lookup;
mod structure_3d;

use crate::McpServer;
use crate::protocol::{
    FilterMetadataParams, FilterProjectionMask, MAX_INLINE_SEQ_CHARS, MAX_MCP_EXPORT_ROWS,
    McpExportFormat, McpExportSpec, McpPrositeScanMode, OverviewProjectionMask,
    VaultOverviewParams,
};
use pvault_core::search::PrositePattern;
use pvault_core::types::{ClusterId, Residue, SeqId};
use pvault_query::dsl::{
    ClusterCountSource, FieldPredicate, FilterExpr, FilterPageRequest, FilterSortOrder,
    FilteredSeqRecordDto, PredicatePolarity,
};
use pvault_query::reader::{ClusterSelector, MsaSubsamplingMode, PrositeScanMode};
use pvault_query::service::{
    FederatedDedupMode, MetadataFilterSpec, MotifSpanDto, PrositeSampleHitDto, VaultService,
    federated_filter_metadata_with_summary, federated_search_prosite,
};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde_json::{Value, json};
use std::io::{BufWriter, Write};
use std::num::NonZeroU32;
use std::path::Path;

pub(super) fn is_pvault_lookup_record<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    rec: &pvault_query::service::SequenceLookupRecordDto,
) -> bool {
    rec.cluster_id > 0
        || rec.is_centroid
        || SeqId::new(rec.seq_id).is_some_and(|sid| {
            reader.seq_entry(sid).is_some()
                && reader
                    .metadata()
                    .get_accession(sid)
                    .is_ok_and(|a| a == rec.accession)
        })
}

pub(super) fn parse_subsampling_mode(raw: Option<&str>) -> MsaSubsamplingMode {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return MsaSubsamplingMode::TopIdentity;
    };
    MsaSubsamplingMode::parse_spec(s, 128).unwrap_or(MsaSubsamplingMode::TopIdentity)
}

#[inline]
pub(super) fn cap_inline_sequence(seq: String) -> String {
    if seq.len() > MAX_INLINE_SEQ_CHARS {
        format!("{}...", &seq[..MAX_INLINE_SEQ_CHARS])
    } else {
        seq
    }
}

pub(super) fn decode_seq_string<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    raw_seq_id: u32,
) -> String {
    let Some(sid) = SeqId::new(raw_seq_id) else {
        return String::new();
    };
    reader.decode_sequence(sid).map_or_else(
        |_| String::new(),
        |residues| {
            residues
                .into_iter()
                .map(|r| char::from(r.to_ascii_upper()))
                .collect()
        },
    )
}

fn extract_positive_prosite_patterns<'a>(expr: &'a FilterExpr, out: &mut Vec<&'a PrositePattern>) {
    match expr {
        FilterExpr::Pred(FieldPredicate::PrositeMotif {
            pattern,
            polarity: PredicatePolarity::Positive,
            ..
        }) => {
            out.push(pattern.as_ref());
        }
        FilterExpr::All
        | FilterExpr::Empty
        | FilterExpr::Handle(_)
        | FilterExpr::Bitmap(_)
        | FilterExpr::ClustersOf(_)
        | FilterExpr::Not(_)
        | FilterExpr::Pred(_) => {}
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            for c in children {
                extract_positive_prosite_patterns(c, out);
            }
        }
    }
}

fn extract_standalone_prosite_query(expr: &FilterExpr) -> Option<(&str, FilterExpr)> {
    match expr {
        FilterExpr::Pred(FieldPredicate::PrositeMotif {
            raw,
            polarity: PredicatePolarity::Positive,
            ..
        }) => Some((raw.as_str(), FilterExpr::All)),
        FilterExpr::And(children) => {
            let mut found_raw: Option<&str> = None;
            let mut rest = Vec::with_capacity(children.len());
            for c in children {
                if found_raw.is_none()
                    && let FilterExpr::Pred(FieldPredicate::PrositeMotif {
                        raw,
                        polarity: PredicatePolarity::Positive,
                        ..
                    }) = c
                {
                    found_raw = Some(raw.as_str());
                } else {
                    rest.push(c.clone());
                }
            }
            let raw = found_raw?;
            let rest_expr = match rest.len() {
                0 => FilterExpr::All,
                1 => rest.into_iter().next().unwrap_or(FilterExpr::All),
                _ => FilterExpr::And(rest),
            };
            Some((raw, rest_expr))
        }
        _ => None,
    }
}

fn compute_record_motif_spans<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    raw_seq_id: u32,
    patterns: &[&PrositePattern],
) -> Vec<MotifSpanDto> {
    if patterns.is_empty() {
        return Vec::new();
    }
    let Some(sid) = SeqId::new(raw_seq_id) else {
        return Vec::new();
    };
    let Ok(residues): Result<Vec<Residue>, _> = reader.decode_sequence(sid) else {
        return Vec::new();
    };
    let mut spans = Vec::new();
    for pat in patterns {
        for s in pat.find_all_spans(&residues) {
            spans.push(MotifSpanDto {
                start_pos: s.start_pos.get(),
                end_pos: s.end_pos.get(),
            });
        }
    }
    spans
}

fn insert_sorted_biophysics_metric(
    obj: &mut serde_json::Map<String, Value>,
    rec: &FilteredSeqRecordDto,
    sort: FilterSortOrder,
) {
    match sort {
        FilterSortOrder::GravyAsc | FilterSortOrder::GravyDesc => {
            obj.insert("gravy".to_owned(), json!(rec.biophysics.gravy));
        }
        FilterSortOrder::PiAsc | FilterSortOrder::PiDesc => {
            obj.insert("pi".to_owned(), json!(rec.biophysics.pi));
        }
        FilterSortOrder::ChargeAsc | FilterSortOrder::ChargeDesc => {
            obj.insert(
                "net_charge_ph74".to_owned(),
                json!(rec.biophysics.net_charge_ph74),
            );
        }
        FilterSortOrder::AliphaticIndexDesc | FilterSortOrder::AliphaticIndexAsc => {
            obj.insert(
                "aliphatic_index".to_owned(),
                json!(rec.biophysics.aliphatic_index),
            );
        }
        FilterSortOrder::SeqEntropyDesc | FilterSortOrder::SeqEntropyAsc => {
            obj.insert("seq_entropy".to_owned(), json!(rec.biophysics.seq_entropy));
        }
        FilterSortOrder::CysCountAsc | FilterSortOrder::CysCountDesc => {
            obj.insert("cys_count".to_owned(), json!(rec.biophysics.cys_count));
        }
        FilterSortOrder::MwAsc | FilterSortOrder::MwDesc => {
            obj.insert("mw_da".to_owned(), json!(rec.biophysics.mw_da));
        }
        FilterSortOrder::A280Desc => {
            obj.insert("a280".to_owned(), json!(rec.biophysics.a280));
        }
        FilterSortOrder::PctIdDesc | FilterSortOrder::PctIdAsc => {
            obj.insert(
                "pct_id_to_centroid".to_owned(),
                json!(rec.pct_id_to_centroid),
            );
        }
        FilterSortOrder::CovDesc => {
            obj.insert("cov_to_centroid".to_owned(), json!(rec.cov_to_centroid));
        }
        _ => {}
    }
}

fn format_filter_record_inline<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    rec: &FilteredSeqRecordDto,
    mask: FilterProjectionMask,
    sort: FilterSortOrder,
    motif_patterns: &[&PrositePattern],
) -> Value {
    let spans = compute_record_motif_spans(reader, rec.seq_id, motif_patterns);
    let mut map = serde_json::Map::with_capacity(12);
    map.insert("seq_id".to_owned(), json!(rec.seq_id));
    map.insert("accession".to_owned(), json!(&rec.accession));
    map.insert("cluster_id".to_owned(), json!(rec.cluster_id));
    map.insert("seq_len".to_owned(), json!(rec.seq_len));
    if let Some(tid) = rec.tax_id {
        map.insert("tax_id".to_owned(), json!(tid));
    }
    map.insert("has_3d".to_owned(), json!(rec.has_3d));
    if let Some(ref fam) = rec.family_name {
        map.insert("family_name".to_owned(), json!(fam));
    }
    if !spans.is_empty() {
        map.insert("motif_spans".to_owned(), json!(spans));
    }
    if mask.has_description() {
        map.insert("description".to_owned(), json!(&rec.description));
    }
    if mask.has_biophysics() {
        map.insert("biophysics".to_owned(), json!(&rec.biophysics));
    } else {
        insert_sorted_biophysics_metric(&mut map, rec, sort);
    }
    if mask.has_sequence() {
        let seq = cap_inline_sequence(decode_seq_string(reader, rec.seq_id));
        map.insert("sequence".to_owned(), json!(seq));
    }
    Value::Object(map)
}

pub(super) fn serialize_wide_filtered_records<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    records: &[FilteredSeqRecordDto],
    format: McpExportFormat,
) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(records.len().saturating_mul(256));
    match format {
        McpExportFormat::Fasta => {
            for rec in records {
                let seq = decode_seq_string(reader, rec.seq_id);
                writeln!(
                    buf,
                    ">{} {} seq_id={} cluster_id={} len={}",
                    rec.accession, rec.description, rec.seq_id, rec.cluster_id, rec.seq_len
                )?;
                writeln!(buf, "{seq}")?;
            }
        }
        McpExportFormat::Jsonl => {
            for rec in records {
                let seq = decode_seq_string(reader, rec.seq_id);
                let mut val = serde_json::to_value(rec)?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("sequence".to_owned(), json!(seq));
                }
                serde_json::to_writer(&mut buf, &val)?;
                buf.push(b'\n');
            }
        }
        McpExportFormat::Tsv => {
            writeln!(
                buf,
                "seq_id\tcluster_id\tis_centroid\taccession\tdescription\ttax_id\tfamily_id\tfamily_name\tseq_len\tpct_id_to_centroid\tcov_to_centroid\thas_3d\tpi\tgravy\tnet_charge_ph74\tseq_entropy\taliphatic_index\tcys_count\tcys_pct\tpro_count\ttrp_tyr_count\taromatic_pct\tfcr\ta280\tmax_hydro_19\tmw_da\tsequence"
            )?;
            for rec in records {
                let seq = decode_seq_string(reader, rec.seq_id);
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
                    seq
                )?;
            }
        }
    }
    Ok(buf)
}

fn compact_vault_overview_for_mcp(
    dto: pvault_query::service::VaultOverviewDto,
    mask: OverviewProjectionMask,
) -> anyhow::Result<Value> {
    if !mask.has_sections() && !mask.has_provenance() {
        return Ok(json!({
            "total_clusters": dto.total_clusters,
            "total_sequences": dto.total_sequences,
            "total_conformations": dto.total_conformations,
            "total_residues": dto.total_residues,
            "total_bytes": dto.total_bytes,
            "bits_per_residue": dto.bits_per_residue,
            "has_3d_structures": dto.total_conformations > 0,
        }));
    }

    let mut val = serde_json::to_value(dto)?;
    for key in [
        "provenance",
        "structure_provenance",
        "companion_taxonomy_provenance",
    ] {
        if let Some(obj) = val.get_mut(key).and_then(Value::as_object_mut) {
            obj.remove("merkle_root_sha256");
            obj.remove("biological_content_digest");
            obj.remove("license_policy");
            obj.remove("source_url");
            obj.remove("topology");
            obj.remove("origin");
            obj.remove("preset");
            obj.remove("ingested_at_unix_secs");
        }
    }
    if let Some(secs) = val.get_mut("sections").and_then(Value::as_array_mut) {
        for sec in secs {
            if let Some(obj) = sec.as_object_mut() {
                obj.remove("offset");
                obj.remove("crc32c");
                obj.remove("megabytes");
            }
        }
    }
    if let Some(sources) = val
        .get_mut("structure_sources")
        .and_then(Value::as_array_mut)
    {
        for item in sources {
            if let Some(obj) = item.as_object_mut() {
                obj.remove("attribution_text");
                obj.remove("source_url");
                obj.remove("source_name");
                obj.remove("source_version");
                obj.remove("is_experimental");
                obj.remove("license_kind");
            }
        }
    }
    if let Some(root) = val.as_object_mut() {
        let has_3d = root
            .get("total_conformations")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0;
        root.insert("has_3d_structures".to_owned(), json!(has_3d));
        if !mask.has_sections() {
            root.remove("sections");
            root.remove("topology_mode");
            root.remove("flags");
        }
        if mask.has_provenance() {
            for opt_key in ["structure_provenance", "companion_taxonomy_provenance"] {
                if root.get(opt_key).is_some_and(Value::is_null) {
                    root.remove(opt_key);
                }
            }
        } else {
            root.remove("provenance");
            root.remove("structure_provenance");
            root.remove("companion_taxonomy_provenance");
            root.remove("structure_sources");
        }
    }
    Ok(val)
}

fn format_prosite_sample_hit(h: PrositeSampleHitDto) -> Option<Value> {
    let cid = h.cluster_id?;
    let mut obj = json!({
        "cluster_id": cid,
        "seq_id": h.seq_id,
        "accession": h.accession,
        "seq_len": h.seq_len,
        "motif_spans": h.motif_spans,
    });
    if let Some(tid) = h.tax_id {
        obj["tax_id"] = json!(tid);
    }
    if let Some(v) = h.vault {
        obj["vault"] = json!(v);
    }
    Some(obj)
}

impl<S: VaultStorage> McpServer<S> {
    /// Tool 0: `pvault_vault_overview`
    pub(crate) fn tool_vault_overview(&self, args: &Value) -> anyhow::Result<Value> {
        let params: VaultOverviewParams = serde_json::from_value(args.clone())?;
        let mask = params.projection_mask();
        let (concrete_vname, svc) = self.resolve_primary_vault(params.vault.as_deref())?;
        let mut val = compact_vault_overview_for_mcp(svc.vault_overview(), mask)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("vault".to_owned(), json!(concrete_vname));
            obj.insert("default_vault".to_owned(), json!(self.default_vault_name()));
            obj.insert(
                "registered_vaults".to_owned(),
                json!(self.registered_vault_names()),
            );
            if !self.registered_vault_groups().is_empty() {
                obj.insert(
                    "vault_groups".to_owned(),
                    json!(self.registered_vault_groups()),
                );
            }
        }
        Ok(val)
    }

    pub(super) fn resolve_where_spec(
        &self,
        where_clause: Option<&str>,
        reader: &pvault_storage::reader::VaultReader<S>,
        concrete_vault_opt: Option<&str>,
    ) -> anyhow::Result<(
        MetadataFilterSpec,
        Option<crate::handle_store::ResultSetHandleId>,
    )> {
        let expr = FilterExpr::parse_opt(where_clause)?;
        if expr.is_all() {
            return Ok((MetadataFilterSpec::new(FilterExpr::All), None));
        }
        let bare_handle = match &expr {
            FilterExpr::Handle(raw) => raw.parse::<crate::handle_store::ResultSetHandleId>().ok(),
            _ => None,
        };
        let resolved = expr.resolve_handles(&mut |raw_handle| {
            let entry = self
                .handles
                .get_by_str_for_vault(raw_handle, reader, concrete_vault_opt)?
                .ok_or_else(|| anyhow::anyhow!("Unknown ResultSetHandleId: {raw_handle}"))?;
            Ok(entry.seq_bitmap.clone())
        })?;
        Ok((MetadataFilterSpec::new(resolved), bare_handle))
    }

    pub(super) fn resolve_optional_where_bitmap(
        &self,
        where_clause: Option<&str>,
        svc: &VaultService<S>,
        concrete_vault_opt: Option<&str>,
    ) -> anyhow::Result<Option<RoaringBitmap>> {
        let (spec, _) = self.resolve_where_spec(where_clause, svc.reader(), concrete_vault_opt)?;
        svc.resolve_candidate_bitmap(&spec)
    }

    pub(super) fn resolve_mcp_cluster_ids(
        &self,
        svc: &VaultService<S>,
        target_vault_name: Option<&str>,
        target: &str,
    ) -> anyhow::Result<Vec<ClusterId>> {
        let reader = svc.reader();
        if let Some(entry) = self
            .handles
            .get_by_str_for_vault(target, reader, target_vault_name)?
        {
            let cids: Vec<ClusterId> = entry
                .cluster_bitmap
                .iter()
                .filter_map(ClusterId::new)
                .collect();
            if cids.is_empty() {
                anyhow::bail!("Handle {target} has no matched clusters");
            }
            Ok(cids)
        } else if let Ok(raw_c) = target.trim_start_matches("cluster_").parse::<u32>() {
            let cid = ClusterId::new(raw_c).ok_or_else(|| anyhow::anyhow!("Invalid cluster_id"))?;
            Ok(vec![reader.resolve_cluster(ClusterSelector::ById(cid))?])
        } else {
            Ok(vec![
                reader.resolve_cluster(ClusterSelector::ByFamily(target))?,
            ])
        }
    }

    pub(super) fn write_or_sink_artifact(
        &self,
        output_path: Option<&str>,
        bytes: Vec<u8>,
    ) -> anyhow::Result<(Option<String>, Option<String>)> {
        if let Some(path_str) = output_path.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(parent) = Path::new(path_str).parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let file = std::fs::File::create(path_str)?;
            let mut out_writer = BufWriter::with_capacity(256 * 1024, file);
            out_writer.write_all(&bytes)?;
            out_writer.flush()?;
            Ok((Some(path_str.to_string()), None))
        } else if let Some(ref sink) = self.artifact_sink {
            let url = sink(bytes);
            Ok((None, Some(url)))
        } else {
            anyhow::bail!("output_path is required when no remote HTTP artifact sink is attached")
        }
    }

    pub(super) fn resolve_cluster_selector(
        cluster_id: Option<u32>,
        family_name: Option<&str>,
    ) -> anyhow::Result<ClusterSelector<'_>> {
        if let Some(cid) = cluster_id {
            let id = ClusterId::new(cid).ok_or_else(|| anyhow::anyhow!("Invalid cluster_id"))?;
            Ok(ClusterSelector::ById(id))
        } else if let Some(fam) = family_name.filter(|s| !s.trim().is_empty()) {
            Ok(ClusterSelector::ByFamily(fam))
        } else {
            anyhow::bail!("Either cluster_id or family_name must be provided")
        }
    }

    fn filter_metadata_federated(
        target_label: &str,
        targets: &[(String, VaultService<S>)],
        params: &FilterMetadataParams,
        sort_order: FilterSortOrder,
    ) -> anyhow::Result<Value> {
        let expr = FilterExpr::parse_opt(params.where_clause.as_deref())?;
        let borrowed: Vec<(&str, VaultService<S>)> = targets
            .iter()
            .map(|(n, s)| (n.as_str(), s.clone()))
            .collect();
        if let Some((motif_raw, rest_expr)) = extract_standalone_prosite_query(&expr) {
            let top_limit = NonZeroU32::new(u32::from(params.limit.unwrap_or(10).clamp(1, 32)))
                .unwrap_or(NonZeroU32::MIN);
            let filter = MetadataFilterSpec::new(rest_expr)
                .with_page(FilterPageRequest::default().with_sort(sort_order));
            let scan_mode = match params.prosite_scan_mode.unwrap_or_default() {
                McpPrositeScanMode::CentroidFast => PrositeScanMode::CentroidFast,
                McpPrositeScanMode::Deep => PrositeScanMode::DeepClusterMembers,
            };
            let dto = federated_search_prosite(
                &borrowed,
                motif_raw,
                &filter,
                top_limit,
                scan_mode,
                FederatedDedupMode::DeduplicateByAccessionAndLength,
            )?;
            let records: Vec<Value> = dto
                .sample_hits
                .into_iter()
                .filter_map(format_prosite_sample_hit)
                .collect();
            return Ok(json!({
                "handle_id": Value::Null,
                "vault": target_label,
                "matched_seq_count": dto.matched_seq_count,
                "returned_count": records.len(),
                "sort": sort_order.as_str(),
                "records": records,
            }));
        }

        let mask = params.projection_mask();
        let page_limit = params.limit.map_or(8, |l| l.min(16));
        let page = FilterPageRequest::new_interactive(params.offset, Some(page_limit))
            .with_sort(sort_order);
        let spec = MetadataFilterSpec::new(expr.clone()).with_page(page);
        let summary = federated_filter_metadata_with_summary(&borrowed, &spec)?;

        let mut motif_patterns = Vec::new();
        extract_positive_prosite_patterns(&expr, &mut motif_patterns);
        let mut combined_records = Vec::with_capacity(summary.records.len());
        for rec in &summary.records {
            let Some((_, svc)) = targets
                .iter()
                .find(|(n, _)| rec.vault.as_deref() == Some(n.as_str()))
                .or_else(|| targets.first())
            else {
                continue;
            };
            let mut formatted =
                format_filter_record_inline(svc.reader(), rec, mask, sort_order, &motif_patterns);
            if let (Some(obj), Some(v_name)) = (formatted.as_object_mut(), rec.vault.as_deref()) {
                obj.insert("vault".to_owned(), json!(v_name));
            }
            combined_records.push(formatted);
        }
        let returned_count = combined_records.len();
        let mut out = json!({
            "handle_id": Value::Null,
            "vault": target_label,
            "matched_seq_count": summary.matched_seq_count,
            "matched_cluster_count": summary.matched_cluster_count,
            "offset": summary.offset,
            "limit": summary.limit,
            "returned_count": returned_count,
            "sort": summary.sort.as_str(),
            "has_more": summary.has_more,
            "records": combined_records,
        });
        if mask.has_histograms() {
            out["length_bucket_histogram"] = json!(summary.length_bucket_histogram);
            out["top_tax_ids"] = json!(summary.top_tax_ids);
            out["top_superkingdoms"] = json!(summary.top_superkingdoms);
        }
        if summary.has_more {
            out["next_offset"] = json!(
                summary
                    .offset
                    .saturating_add(u64::try_from(returned_count).unwrap_or(0))
            );
        }
        Ok(out)
    }

    pub(super) fn export_filter_bitmap_records(
        &self,
        svc: &VaultService<S>,
        entry: &crate::handle_store::ResultSetEntry,
        bitmap: &RoaringBitmap,
        sort_order: FilterSortOrder,
        export_spec: &McpExportSpec,
    ) -> anyhow::Result<Value> {
        let mut exported_records = Vec::new();
        let page_step = pvault_query::dsl::MAX_FILTER_PAGE_LIMIT;
        let mut cur_offset = 0u64;
        while exported_records.len() < MAX_MCP_EXPORT_ROWS && cur_offset < bitmap.len() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "remaining is bounded by MAX_FILTER_PAGE_LIMIT (500) <= u16::MAX"
            )]
            let rem =
                ((MAX_MCP_EXPORT_ROWS - exported_records.len()).min(usize::from(page_step))) as u16;
            if rem == 0 {
                break;
            }
            let page =
                FilterPageRequest::new_interactive(cur_offset, Some(rem)).with_sort(sort_order);
            let chunk = svc.materialize_filter_page(bitmap, page)?;
            if chunk.is_empty() {
                break;
            }
            cur_offset = cur_offset.saturating_add(u64::try_from(chunk.len()).unwrap_or(0));
            exported_records.extend(chunk);
        }
        let exported_rows = exported_records.len();
        let payload_bytes =
            serialize_wide_filtered_records(svc.reader(), &exported_records, export_spec.format)?;
        let (out_path, download_url) =
            self.write_or_sink_artifact(Some(&export_spec.path), payload_bytes)?;
        Ok(json!({
            "handle_id": entry.handle_id,
            "vault": entry.vault_name,
            "matched_seq_count": entry.seq_bitmap.len(),
            "matched_cluster_count": entry.cluster_bitmap.len(),
            "exported_rows": exported_rows,
            "format": export_spec.format.as_str(),
            "output_path": out_path,
            "download_url": download_url,
        }))
    }

    fn filter_metadata_prosite_fast_path(
        &mut self,
        svc: &VaultService<S>,
        concrete_vault_opt: Option<&str>,
        motif_raw: &str,
        rest_expr: FilterExpr,
        params: &FilterMetadataParams,
    ) -> anyhow::Result<Value> {
        let sort_order = params.resolved_sort()?;
        let export_spec = params.export_spec()?;
        let top_limit = NonZeroU32::new(u32::from(params.limit.unwrap_or(10).clamp(1, 32)))
            .unwrap_or(NonZeroU32::MIN);
        let rest_spec = MetadataFilterSpec::new(rest_expr)
            .with_page(FilterPageRequest::default().with_sort(sort_order));
        let scan_mode = match params.prosite_scan_mode.unwrap_or_default() {
            McpPrositeScanMode::CentroidFast => PrositeScanMode::CentroidFast,
            McpPrositeScanMode::Deep => PrositeScanMode::DeepClusterMembers,
        };
        let res = svc.search_prosite_with_mode(motif_raw, &rest_spec, top_limit, scan_mode)?;
        let entry = self.store_handle_for_vault(
            svc.reader(),
            concrete_vault_opt,
            res.matched_bitmap.clone(),
        );
        if let Some(ref exp) = export_spec {
            return self.export_filter_bitmap_records(
                svc,
                &entry,
                &res.matched_bitmap,
                sort_order,
                exp,
            );
        }
        let records: Vec<Value> = res
            .dto
            .sample_hits
            .into_iter()
            .filter_map(format_prosite_sample_hit)
            .collect();
        Ok(json!({
            "handle_id": entry.handle_id,
            "vault": entry.vault_name,
            "matched_seq_count": entry.seq_bitmap.len(),
            "matched_cluster_count": entry.cluster_bitmap.len(),
            "returned_count": records.len(),
            "sort": sort_order.as_str(),
            "records": records,
        }))
    }

    /// Tool 1: `pvault_filter_metadata`
    pub(crate) fn tool_filter_metadata(&mut self, args: &Value) -> anyhow::Result<Value> {
        let params: FilterMetadataParams = serde_json::from_value(args.clone())?;
        let sort_order = params.resolved_sort()?;
        let export_spec = params.export_spec()?;
        let mask = params.projection_mask();

        let resolved = self.resolve_vault_targets(params.vault.as_deref())?;
        let has_handle_vault = FilterExpr::parse_opt(params.where_clause.as_deref())
            .ok()
            .and_then(|e| self.find_handle_vault_in_expr(&e))
            .is_some();
        if resolved.targets.len() > 1 && !has_handle_vault {
            return Self::filter_metadata_federated(
                &resolved.target_label,
                &resolved.targets,
                &params,
                sort_order,
            );
        }

        let (concrete_vname, svc) = self.resolve_smart_primary_vault(
            params.vault.as_deref(),
            None,
            params.where_clause.as_deref(),
        )?;
        let concrete_vault_opt = Some(concrete_vname.as_str());
        let (mut spec, bare_handle_id) = self.resolve_where_spec(
            params.where_clause.as_deref(),
            svc.reader(),
            concrete_vault_opt,
        )?;

        if params.prosite_scan_mode.is_some()
            && let Some((motif_raw, rest_expr)) = extract_standalone_prosite_query(&spec.expr)
        {
            return self.filter_metadata_prosite_fast_path(
                &svc,
                concrete_vault_opt,
                motif_raw,
                rest_expr,
                &params,
            );
        }

        let page_limit = params.limit.map_or(8, |l| l.min(16));
        let page = FilterPageRequest::new_interactive(params.offset, Some(page_limit))
            .with_sort(sort_order);
        spec = spec.with_page(page);

        let entry = if let Some(existing_hid) = bare_handle_id
            && let Some(existing_entry) = self
                .handles
                .get_for_vault(existing_hid, svc.reader(), concrete_vault_opt)
                .ok()
                .cloned()
        {
            existing_entry
        } else {
            let bitmap = svc.filter_metadata(&spec)?;
            self.store_handle_for_vault(svc.reader(), concrete_vault_opt, bitmap)
        };

        if let Some(ref exp) = export_spec {
            return self.export_filter_bitmap_records(
                &svc,
                &entry,
                &entry.seq_bitmap,
                sort_order,
                exp,
            );
        }

        let report = svc.build_filter_report_from_bitmap_with_cluster_count(
            entry.seq_bitmap.clone(),
            ClusterCountSource::Precomputed(entry.cluster_bitmap.len()),
            page,
        )?;

        Ok(Self::format_filter_metadata_response(
            svc.reader(),
            &entry,
            &report.summary,
            &spec.expr,
            mask,
        ))
    }

    fn format_filter_metadata_response(
        reader: &pvault_storage::reader::VaultReader<S>,
        entry: &crate::handle_store::ResultSetEntry,
        summary: &pvault_query::service::MetadataFilterSummaryDto,
        expr: &FilterExpr,
        mask: FilterProjectionMask,
    ) -> Value {
        let mut motif_patterns = Vec::new();
        extract_positive_prosite_patterns(expr, &mut motif_patterns);
        let records: Vec<Value> = summary
            .records
            .iter()
            .map(|rec| {
                format_filter_record_inline(reader, rec, mask, summary.sort, &motif_patterns)
            })
            .collect();
        let returned_count = records.len();

        let mut out = json!({
            "handle_id": entry.handle_id,
            "vault": entry.vault_name,
            "matched_seq_count": entry.seq_bitmap.len(),
            "matched_cluster_count": entry.cluster_bitmap.len(),
            "offset": summary.offset,
            "limit": summary.limit,
            "returned_count": returned_count,
            "sort": summary.sort.as_str(),
            "has_more": summary.has_more,
            "records": records,
        });
        if mask.has_histograms() {
            out["length_bucket_histogram"] = json!(summary.length_bucket_histogram);
            out["top_tax_ids"] = json!(summary.top_tax_ids);
            out["top_superkingdoms"] = json!(summary.top_superkingdoms);
        }
        if summary.has_more {
            out["next_offset"] = json!(
                summary
                    .offset
                    .saturating_add(u64::try_from(returned_count).unwrap_or(0))
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use crate::protocol::{OverviewIncludeField, OverviewProjectionMask, list_tools_payload};
    use crate::{MAX_MCP_RESPONSE_BYTES, MAX_MCP_TOOLS_LIST_BYTES};
    use std::collections::BTreeSet;

    const EXPECTED_TOOL_SCHEMAS: &[(&str, &[&str])] = &[
        ("pvault_vault_overview", &["vault", "include"]),
        (
            "pvault_lookup_accession",
            &["vault", "query", "mode", "limit", "include", "output_path"],
        ),
        (
            "pvault_filter_metadata",
            &[
                "vault",
                "where",
                "offset",
                "limit",
                "sort",
                "prosite_scan_mode",
                "include",
                "output_path",
            ],
        ),
        (
            "pvault_search_homologs",
            &[
                "vault",
                "query",
                "mode",
                "where",
                "min_pct_id",
                "min_cov",
                "max_e_value",
                "comp_bias",
                "scoring_mode",
                "two_pass",
                "limit",
                "sort",
                "include",
                "output_path",
            ],
        ),
        (
            "pvault_inspect_cluster",
            &[
                "vault",
                "cluster_id",
                "family_name",
                "where",
                "slice_subclade",
                "node_id",
                "algorithm",
                "asr_model",
                "sdp_rules",
                "max_leaves",
            ],
        ),
        (
            "pvault_measure_3d_geometry",
            &[
                "vault",
                "seq_id",
                "accession",
                "residue_pairs",
                "export_pdb",
                "output_pdb_path",
                "state_idx",
            ],
        ),
        (
            "pvault_materialize_msa",
            &[
                "vault",
                "handle_id_or_cluster_id",
                "fasta_query",
                "output_path",
                "max_sequences",
                "min_pct_id",
                "min_cov",
                "where",
                "col_start",
                "col_len",
                "query_seq",
                "header_format",
                "subsampling",
                "sdp_rules",
                "mode",
                "pairing_strategy",
            ],
        ),
        (
            "pvault_evaluate_construct",
            &[
                "vault",
                "cluster_id",
                "family_name",
                "construct_seq",
                "where",
                "include_epistasis",
                "max_active_cols",
                "top_k",
            ],
        ),
    ];

    #[test]
    fn test_tools_list_schema_completeness_and_frame_budget() {
        let payload = list_tools_payload();
        let serialized_len = serde_json::to_string(&payload).map_or(0, |s| s.len());
        assert!(
            serialized_len > 0 && serialized_len + 64 < MAX_MCP_TOOLS_LIST_BYTES,
            "tools/list serialized length ({serialized_len}) must fit comfortably inside MAX_MCP_TOOLS_LIST_BYTES ({MAX_MCP_TOOLS_LIST_BYTES})"
        );

        let Some(tools) = payload["tools"].as_array() else {
            panic!("tools array missing");
        };
        assert_eq!(tools.len(), 8);

        for (tool_name, expected_keys) in EXPECTED_TOOL_SCHEMAS {
            let Some(tool) = tools
                .iter()
                .find(|t| t["name"].as_str() == Some(*tool_name))
            else {
                panic!("Missing tool {tool_name}");
            };
            let Some(props) = tool["inputSchema"]["properties"].as_object() else {
                panic!("Missing inputSchema.properties on {tool_name}");
            };
            assert!(
                props.contains_key("vault"),
                "Tool {tool_name} must expose 'vault' in inputSchema.properties"
            );
            let actual_set: BTreeSet<&str> = props.keys().map(String::as_str).collect();
            let expected_set: BTreeSet<&str> = expected_keys.iter().copied().collect();
            assert_eq!(
                actual_set, expected_set,
                "Schema key mismatch on tool {tool_name}"
            );
            for (prop_name, prop_schema) in props {
                let ty = prop_schema["type"].as_str().unwrap_or("");
                let desc = prop_schema["description"].as_str().unwrap_or("");
                assert!(
                    !ty.is_empty(),
                    "Property {tool_name}.{prop_name} must declare a non-empty JSON Schema 'type'"
                );
                assert!(
                    !desc.is_empty(),
                    "Property {tool_name}.{prop_name} must declare a non-empty JSON Schema 'description'"
                );
            }
        }
    }

    #[test]
    fn test_compact_vault_overview_with_all_8_structure_sources_respects_inv_5_1() {
        use pvault_core::types::{
            DatasetProvenance, ProvenancePreset, SectionKind, StructureSource,
            StructureSourceSummaryDto,
        };
        use pvault_query::service::{VaultOverviewDto, VaultSectionDto};

        let sections: Vec<VaultSectionDto> = SectionKind::ALL
            .iter()
            .map(|&kind| VaultSectionDto {
                index: kind.as_usize(),
                name: kind.name().to_owned(),
                offset: 0,
                byte_len: 1024 * 1024,
                crc32c: 0,
                megabytes: 1.0,
                bits_per_residue: 0.5,
            })
            .collect();
        let structure_sources: Vec<StructureSourceSummaryDto> = StructureSource::ALL
            .iter()
            .enumerate()
            .map(|(i, &src)| {
                StructureSourceSummaryDto::from_source(
                    src,
                    src.default_license_kind(),
                    (i as u64 + 1) * 10_000,
                )
            })
            .collect();
        let dto = VaultOverviewDto {
            topology_mode: 0,
            flags: 0,
            total_clusters: 127_203,
            total_sequences: 573_661,
            total_conformations: 569_708,
            total_residues: 202_968_349,
            total_bytes: 173 * 1024 * 1024,
            bits_per_residue: 6.82,
            sections,
            provenance: DatasetProvenance::from_preset(
                ProvenancePreset::UniProtSwissProt,
                "2025_03",
            ),
            structure_provenance: Some(DatasetProvenance::from_preset(
                ProvenancePreset::UnifiedStructures3d,
                "v4",
            )),
            companion_taxonomy_provenance: Some(DatasetProvenance::from_preset(
                ProvenancePreset::NcbiTaxonomy,
                "2026_01",
            )),
            structure_sources,
        };
        let mask = OverviewProjectionMask::from_slice(&[
            OverviewIncludeField::Sections,
            OverviewIncludeField::Provenance,
        ]);
        let compacted = super::compact_vault_overview_for_mcp(dto, mask).expect("compact overview");
        let serialized = serde_json::to_string(&compacted).expect("serialize");
        assert!(
            serialized.len() * 2 + 256 < MAX_MCP_RESPONSE_BYTES,
            "compacted overview serialized length ({}) must leave room for MCP JSON-RPC envelope under {MAX_MCP_RESPONSE_BYTES} B",
            serialized.len()
        );
        let arr = compacted["structure_sources"]
            .as_array()
            .expect("sources array");
        assert_eq!(arr.len(), 8);
        for item in arr {
            assert!(item.get("source_id").is_some());
            assert!(item.get("chain_count").is_some());
            assert!(item.get("attribution_text").is_none());
            assert!(item.get("source_url").is_none());
            assert!(item.get("source_name").is_none());
        }
    }
}
