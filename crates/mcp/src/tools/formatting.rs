//! MCP Inline JSON Compaction & Wide Artifact Export Formatting (`pvault_mcp::tools::formatting`).

use super::{cap_inline_sequence, decode_seq_string};
use crate::handle_store::ResultSetEntry;
use crate::protocol::{
    FilterProjectionMask, LookupProjectionMask, McpExportFormat, OverviewProjectionMask,
    SearchProjectionMask,
};
use pvault_core::types::{MemberSpan1, Residue, SeqId};
use pvault_query::dsl::{
    FieldPredicate, FilterExpr, FilterSortOrder, FilteredSeqRecordDto, PredicatePolarity,
};
use pvault_query::prosite::PrositePattern;
use pvault_query::service::{
    HomologClusterHitDto, MetadataFilterSummaryDto, P3dStructuralSearchHitDto, PrositeSampleHitDto,
    SequenceLookupRecordDto, VaultOverviewDto,
};
use pvault_storage::backend::VaultStorage;
use serde_json::{Value, json};
use std::io::Write;

pub(super) struct RankedHomologHit {
    pub(super) dto: HomologClusterHitDto,
    pub(super) sequence: Option<String>,
}

pub(super) struct Ranked3DiHit {
    pub(super) dto: P3dStructuralSearchHitDto,
    pub(super) sequence: Option<String>,
}

pub(super) enum RankedSearchHits {
    HomologClusters(Vec<RankedHomologHit>),
    Structural3DiChains(Vec<Ranked3DiHit>),
}

impl RankedSearchHits {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::HomologClusters(v) => v.len(),
            Self::Structural3DiChains(v) => v.len(),
        }
    }

    pub(super) fn into_inline_values(self, mask: SearchProjectionMask) -> Vec<Value> {
        match self {
            Self::HomologClusters(items) => items
                .into_iter()
                .map(|item| format_homolog_cluster_hit(item, mask))
                .collect(),
            Self::Structural3DiChains(items) => items
                .into_iter()
                .map(|item| format_3di_search_hit(&item, mask))
                .collect(),
        }
    }
}

pub(super) fn extract_positive_prosite_patterns<'a>(
    expr: &'a FilterExpr,
    out: &mut Vec<&'a PrositePattern>,
) {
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

pub(super) fn extract_standalone_prosite_query(expr: &FilterExpr) -> Option<(&str, FilterExpr)> {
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
) -> Vec<MemberSpan1> {
    if patterns.is_empty() {
        return Vec::new();
    }
    let Some(sid) = SeqId::new(raw_seq_id) else {
        return Vec::new();
    };
    let Ok(residues): Result<Vec<Residue>, _> = reader.decode_sequence(sid) else {
        return Vec::new();
    };
    let termini = reader.seq_termini_at(sid);
    let mut spans = Vec::new();
    for pat in patterns {
        for s in pat.find_all_spans(pvault_core::types::PolypeptideSlice::with_termini(
            &residues, termini,
        )) {
            if let Some(span) = MemberSpan1::from_raw_1based(s.start_pos.get(), s.end_pos.get()) {
                spans.push(span);
            }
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
        FilterSortOrder::CysPctAsc | FilterSortOrder::CysPctDesc => {
            obj.insert("cys_pct".to_owned(), json!(rec.biophysics.cys_pct));
        }
        FilterSortOrder::AromaticPctAsc | FilterSortOrder::AromaticPctDesc => {
            obj.insert(
                "aromatic_pct".to_owned(),
                json!(rec.biophysics.aromatic_pct),
            );
        }
        FilterSortOrder::ProPctAsc | FilterSortOrder::ProPctDesc => {
            obj.insert("pro_pct".to_owned(), json!(rec.biophysics.pro_pct));
        }
        FilterSortOrder::FcrAsc | FilterSortOrder::FcrDesc => {
            obj.insert("fcr".to_owned(), json!(rec.biophysics.fcr));
        }
        FilterSortOrder::ClusterSizeDesc | FilterSortOrder::ClusterSizeAsc => {
            obj.insert("cluster_size".to_owned(), json!(rec.cluster_size));
        }
        FilterSortOrder::MwAsc | FilterSortOrder::MwDesc => {
            obj.insert("mw_da".to_owned(), json!(rec.biophysics.mw_da));
        }
        FilterSortOrder::A280Desc => {
            obj.insert("a280".to_owned(), json!(rec.biophysics.a280));
        }
        FilterSortOrder::LongestIdrAsc | FilterSortOrder::LongestIdrDesc => {
            obj.insert("longest_idr".to_owned(), json!(rec.biophysics.longest_idr));
        }
        FilterSortOrder::TmHelicesAsc | FilterSortOrder::TmHelicesDesc => {
            obj.insert("tm_helices".to_owned(), json!(rec.biophysics.tm_helices));
        }
        FilterSortOrder::CoiledCoilsAsc | FilterSortOrder::CoiledCoilsDesc => {
            obj.insert(
                "coiled_coils".to_owned(),
                json!(rec.biophysics.coiled_coils),
            );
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

pub(super) fn format_filter_record_inline<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    rec: &FilteredSeqRecordDto,
    mask: FilterProjectionMask,
    sort: FilterSortOrder,
    motif_patterns: &[&PrositePattern],
) -> Value {
    let spans = compute_record_motif_spans(reader, rec.seq_id, motif_patterns);
    let mut map = serde_json::Map::with_capacity(14);
    map.insert("seq_id".to_owned(), json!(rec.seq_id));
    map.insert("accession".to_owned(), json!(&rec.accession));
    map.insert("cluster_id".to_owned(), json!(rec.cluster_id));
    map.insert("seq_len".to_owned(), json!(rec.seq_len));
    if let Some(span) = rec.canonical_span {
        map.insert("canonical_span".to_owned(), json!(span));
    }
    map.insert(
        "has_intact_n_term".to_owned(),
        json!(rec.has_intact_n_term()),
    );
    map.insert(
        "has_intact_c_term".to_owned(),
        json!(rec.has_intact_c_term()),
    );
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

pub(super) fn format_filter_metadata_response<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    entry: &ResultSetEntry,
    summary: &MetadataFilterSummaryDto,
    expr: &FilterExpr,
    mask: FilterProjectionMask,
) -> Value {
    let mut motif_patterns = Vec::new();
    extract_positive_prosite_patterns(expr, &mut motif_patterns);
    let records: Vec<Value> = summary
        .records
        .iter()
        .map(|rec| format_filter_record_inline(reader, rec, mask, summary.sort, &motif_patterns))
        .collect();
    let returned_count = records.len();
    let has_more = summary.has_more && returned_count > 0;

    let mut out = json!({
        "handle_id": entry.handle_id,
        "vault": entry.vault_name,
        "matched_seq_count": entry.seq_bitmap.len(),
        "matched_cluster_count": entry.cluster_bitmap.len(),
        "offset": summary.offset,
        "limit": summary.limit,
        "returned_count": returned_count,
        "sort": summary.sort.as_str(),
        "has_more": has_more,
        "records": records,
    });
    if mask.has_histograms() {
        out["length_bucket_histogram"] = json!(summary.length_bucket_histogram);
        out["top_tax_ids"] = json!(summary.top_tax_ids);
        out["top_superkingdoms"] = json!(summary.top_superkingdoms);
    }
    if has_more {
        out["next_offset"] = json!(
            summary
                .offset
                .saturating_add(u64::try_from(returned_count).unwrap_or(0))
        );
    }
    out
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
                "seq_id\tcluster_id\tis_centroid\taccession\tdescription\ttax_id\tfamily_id\tfamily_name\tseq_len\thas_intact_n_term\thas_intact_c_term\tpct_id_to_centroid\tcov_to_centroid\thas_3d\tpi\tgravy\tnet_charge_ph74\tseq_entropy\taliphatic_index\tcys_count\tcys_pct\tpro_count\ttrp_tyr_count\taromatic_pct\tfcr\ta280\tmax_hydro_19\ttm_helices\thas_signal_peptide\tcoiled_coils\tlongest_idr\tmw_da\tsequence"
            )?;
            for rec in records {
                let seq = decode_seq_string(reader, rec.seq_id);
                let b = &rec.biophysics;
                writeln!(
                    buf,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.4}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{:.2}\t{}",
                    rec.seq_id,
                    rec.cluster_id,
                    rec.is_centroid,
                    rec.accession,
                    rec.description.replace(['\t', '\n', '\r'], " "),
                    rec.tax_id.map_or_else(String::new, |v| v.to_string()),
                    rec.family_id.map_or_else(String::new, |v| v.to_string()),
                    rec.family_name.as_deref().unwrap_or(""),
                    rec.seq_len,
                    rec.has_intact_n_term(),
                    rec.has_intact_c_term(),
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
                    b.tm_helices,
                    b.has_signal_peptide,
                    b.coiled_coils,
                    b.longest_idr,
                    b.mw_da,
                    seq
                )?;
            }
        }
    }
    Ok(buf)
}

pub(super) fn compact_vault_overview_for_mcp(
    dto: VaultOverviewDto,
    mask: OverviewProjectionMask,
) -> anyhow::Result<Value> {
    if !mask.has_sections() && !mask.has_provenance() {
        return Ok(json!({
            "entity_kind": dto.entity_kind,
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
    if let Some(root) = val.as_object_mut() {
        // UI-only sparkline payload (`~2 KiB`); never emitted over MCP (`INV-5.1`).
        root.remove("column_distributions");
    }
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

pub(super) fn format_prosite_sample_hit(h: PrositeSampleHitDto) -> Option<Value> {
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

fn format_homolog_cluster_hit(item: RankedHomologHit, mask: SearchProjectionMask) -> Value {
    let c = item.dto;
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
        && let Some(seq) = item.sequence
    {
        obj["sequence"] = json!(cap_inline_sequence(seq));
    }
    obj
}

fn format_3di_search_hit(item: &Ranked3DiHit, mask: SearchProjectionMask) -> Value {
    let h = &item.dto;
    let mut obj = json!({
        "chain_id": h.chain_id,
        "accession": h.accession,
        "secondary_accession": h.secondary_accession,
        "span_len": h.span_len,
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
    if let Some(p) = h.mean_plddt {
        obj["mean_plddt"] = json!(p);
    }
    if let Some(b) = h.mean_b_factor {
        obj["mean_b_factor"] = json!(b);
    }
    if let Some(r) = h.resolution_angstroms {
        obj["resolution_angstroms"] = json!(r);
    }
    if mask.has_description() {
        obj["description"] = json!(h.description);
    }
    if mask.has_sequence()
        && let Some(ref seq) = item.sequence
    {
        obj["sequence"] = json!(cap_inline_sequence(seq.clone()));
    }
    obj
}

fn serialize_ranked_homolog_hits(
    items: &[RankedHomologHit],
    format: McpExportFormat,
) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(items.len().saturating_mul(256));
    match format {
        McpExportFormat::Fasta => {
            for item in items {
                let c = &item.dto;
                writeln!(
                    buf,
                    ">{} {} cluster_id={} centroid_seq_id={} score={} bit_score={:.2} e_value={:.3e} pct_id={} cov_query={} members={}",
                    c.centroid_accession,
                    c.centroid_description,
                    c.cluster_id,
                    c.centroid_seq_id,
                    c.alignment_score,
                    c.bit_score,
                    c.e_value,
                    c.pct_id_to_query,
                    c.cov_query,
                    c.member_count
                )?;
                writeln!(buf, "{}", item.sequence.as_deref().unwrap_or(""))?;
            }
        }
        McpExportFormat::Jsonl => {
            for item in items {
                let mut val = serde_json::to_value(&item.dto)?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert(
                        "sequence".to_owned(),
                        json!(item.sequence.as_deref().unwrap_or("")),
                    );
                }
                serde_json::to_writer(&mut buf, &val)?;
                buf.push(b'\n');
            }
        }
        McpExportFormat::Tsv => {
            writeln!(
                buf,
                "cluster_id\tcentroid_seq_id\tcentroid_accession\tdescription\tfamily_name\ttax_id\talignment_score\tbit_score\te_value\tpct_id_to_query\tcore_pct_id\tcov_query\tcov_target\tcentroid_len\tmember_count\thas_3d\tcigar\tsequence"
            )?;
            for item in items {
                let c = &item.dto;
                writeln!(
                    buf,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{:.3e}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    c.cluster_id,
                    c.centroid_seq_id,
                    c.centroid_accession,
                    c.centroid_description.replace(['\t', '\n', '\r'], " "),
                    c.family_name.as_deref().unwrap_or(""),
                    c.centroid_tax_id
                        .map_or_else(String::new, |v| v.to_string()),
                    c.alignment_score,
                    c.bit_score,
                    c.e_value,
                    c.pct_id_to_query,
                    c.core_pct_id,
                    c.cov_query,
                    c.cov_target,
                    c.centroid_len,
                    c.member_count,
                    c.has_3d,
                    c.cigar,
                    item.sequence.as_deref().unwrap_or("")
                )?;
            }
        }
    }
    Ok(buf)
}

fn serialize_ranked_3di_hits(
    items: &[Ranked3DiHit],
    format: McpExportFormat,
) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(items.len().saturating_mul(256));
    match format {
        McpExportFormat::Fasta => {
            for item in items {
                let h = &item.dto;
                writeln!(
                    buf,
                    ">{} {} chain_id={} tm_score={:.4} lddt={} bit_score={:.2} e_value={:.3e} pct_id_3di={} pct_id_1d={} cov_query={}",
                    h.accession,
                    h.description,
                    h.chain_id,
                    h.tm_score,
                    h.lddt
                        .map_or_else(|| "NA".to_owned(), |v| format!("{v:.4}")),
                    h.bit_score,
                    h.e_value,
                    h.pct_id_3di,
                    h.pct_id_1d,
                    h.cov_query
                )?;
                writeln!(buf, "{}", item.sequence.as_deref().unwrap_or(""))?;
            }
        }
        McpExportFormat::Jsonl => {
            for item in items {
                let mut val = serde_json::to_value(&item.dto)?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert(
                        "sequence".to_owned(),
                        json!(item.sequence.as_deref().unwrap_or("")),
                    );
                }
                serde_json::to_writer(&mut buf, &val)?;
                buf.push(b'\n');
            }
        }
        McpExportFormat::Tsv => {
            writeln!(
                buf,
                "chain_id\taccession\tsecondary_accession\tdescription\ttax_id\tspan_len\tmean_plddt\tmean_b_factor\tresolution_angstroms\tsource\tlicense\talignment_score\tbit_score\te_value\tpct_id_1d\tpct_id_3di\tcov_query\tcov_target\ttm_score\trmsd\tlddt\tsequence"
            )?;
            for item in items {
                let h = &item.dto;
                writeln!(
                    buf,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{:.3e}\t{}\t{}\t{}\t{}\t{:.4}\t{}\t{}\t{}",
                    h.chain_id,
                    h.accession,
                    h.secondary_accession.as_deref().unwrap_or(""),
                    h.description.replace(['\t', '\n', '\r'], " "),
                    h.tax_id.map_or_else(String::new, |v| v.to_string()),
                    h.span_len,
                    h.mean_plddt.map_or_else(String::new, |v| v.to_string()),
                    h.mean_b_factor
                        .map_or_else(String::new, |v| format!("{v:.1}")),
                    h.resolution_angstroms
                        .map_or_else(String::new, |v| format!("{v:.2}")),
                    h.source,
                    h.license,
                    h.alignment_score,
                    h.bit_score,
                    h.e_value,
                    h.pct_id_1d,
                    h.pct_id_3di,
                    h.cov_query,
                    h.cov_target,
                    h.tm_score,
                    h.superposed_rmsd_angstroms
                        .map_or_else(String::new, |v| format!("{v:.4}")),
                    h.lddt.map_or_else(String::new, |v| format!("{v:.4}")),
                    item.sequence.as_deref().unwrap_or("")
                )?;
            }
        }
    }
    Ok(buf)
}

pub(super) fn serialize_ranked_search_hits(
    hits: &RankedSearchHits,
    format: McpExportFormat,
) -> anyhow::Result<Vec<u8>> {
    match hits {
        RankedSearchHits::HomologClusters(items) => serialize_ranked_homolog_hits(items, format),
        RankedSearchHits::Structural3DiChains(items) => serialize_ranked_3di_hits(items, format),
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct InlineLookupFormatOptions {
    pub include_vault_key: bool,
    pub include_matched_motifs: bool,
}

pub(super) fn format_lookup_record_inline(
    rec: SequenceLookupRecordDto,
    mask: LookupProjectionMask,
    opts: InlineLookupFormatOptions,
) -> Value {
    let seq = cap_inline_sequence(rec.sequence);
    let mut map = serde_json::Map::with_capacity(14);
    if opts.include_vault_key
        && let Some(v) = rec.vault
    {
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
    if let Some(span) = rec.canonical_span {
        map.insert("canonical_span".to_owned(), json!(span));
    }
    map.insert(
        "has_intact_n_term".to_owned(),
        json!(rec.termini.has_intact_n_term),
    );
    map.insert(
        "has_intact_c_term".to_owned(),
        json!(rec.termini.has_intact_c_term),
    );
    map.insert("aligned_span".to_owned(), json!(rec.aligned_span));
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
        if opts.include_matched_motifs {
            let mut compact_motifs = Vec::with_capacity(8);
            let mut total_motifs: usize = 0;
            for m in rec.matched_motifs {
                if m.high_frequency {
                    continue;
                }
                let Some(first_span) = m.spans.first() else {
                    continue;
                };
                total_motifs += 1;
                if compact_motifs.len() < 8 {
                    compact_motifs.push(json!({
                        "handle": m.handle,
                        "id": m.id,
                        "span": first_span,
                    }));
                }
            }
            if !compact_motifs.is_empty() {
                map.insert("matched_motifs".to_owned(), Value::Array(compact_motifs));
                if total_motifs > 8 {
                    map.insert("matched_motifs_total".to_owned(), json!(total_motifs));
                    map.insert("matched_motifs_truncated".to_owned(), Value::Bool(true));
                }
            }
        }
    }
    Value::Object(map)
}

pub(super) fn serialize_wide_lookup_records(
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
                "seq_id\tcluster_id\tis_centroid\taccession\tdescription\ttax_id\tfamily_id\tfamily_name\tseq_len\thas_intact_n_term\thas_intact_c_term\taligned_span\tpct_id_to_centroid\tcov_to_centroid\thas_3d\tpi\tgravy\tnet_charge_ph74\tseq_entropy\taliphatic_index\tcys_count\tcys_pct\tpro_count\ttrp_tyr_count\taromatic_pct\tfcr\ta280\tmax_hydro_19\ttm_helices\thas_signal_peptide\tcoiled_coils\tlongest_idr\tmw_da\tsequence"
            )?;
            for rec in records {
                let b = &rec.biophysics;
                let span_str = rec.aligned_span.map_or_else(String::new, |s| {
                    format!("{}-{}", s.start_1based(), s.end_1based())
                });
                writeln!(
                    buf,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.4}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{:.2}\t{}",
                    rec.seq_id,
                    rec.cluster_id,
                    rec.is_centroid,
                    rec.accession,
                    rec.description.replace(['\t', '\n', '\r'], " "),
                    rec.tax_id.map_or_else(String::new, |v| v.to_string()),
                    rec.family_id.map_or_else(String::new, |v| v.to_string()),
                    rec.family_name.as_deref().unwrap_or(""),
                    rec.seq_len,
                    rec.has_intact_n_term(),
                    rec.has_intact_c_term(),
                    span_str,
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
                    b.tm_helices,
                    b.has_signal_peptide,
                    b.coiled_coils,
                    b.longest_idr,
                    b.mw_da,
                    rec.sequence
                )?;
            }
        }
    }
    Ok(buf)
}
