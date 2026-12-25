//! MCP Inline JSON Compaction & Response Formatting (`pvault_mcp::tools::formatting`).

use super::cap_inline_sequence;
use crate::handle_store::ResultSetHandleId;
use crate::protocol::{LookupProjectionMask, OverviewProjectionMask, SearchProjectionMask};
use pvault_core::types::{MemberSpan1, Residue, SeqId};
use pvault_query::dsl::{
    FieldPredicate, FilterExpr, FilterSortOrder, FilteredClusterRecordDto, FilteredSeqRecordDto,
    PredicatePolarity, label_length_bucket_histogram,
};
use pvault_query::prosite::PrositePattern;
use pvault_query::service::{
    HomologClusterHitDto, LookupBiophysicsWire, MetadataFilterSummaryDto,
    P3dStructuralSearchHitDto, SequenceLookupRecordDto, VaultOverviewDto,
    round_resolution_angstroms_2dp,
};
use pvault_storage::backend::VaultStorage;
use serde_json::{Value, json};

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
        | FilterExpr::Chain(_)
        | FilterExpr::Protein(_)
        | FilterExpr::Not(_)
        | FilterExpr::Abs(_)
        | FilterExpr::Pred(_) => {}
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            for c in children {
                extract_positive_prosite_patterns(c, out);
            }
        }
    }
}

const MAX_INLINE_CHAIN_COFACTORS: usize = 8;
const MAX_INLINE_CHAIN_DESC_BYTES: usize = 160;

fn select_requests_column(
    select: &pvault_query::dsl::QuerySelectSpec,
    targets: &[pvault_query::dsl::SelectColumn],
) -> bool {
    match select {
        pvault_query::dsl::QuerySelectSpec::All => false,
        pvault_query::dsl::QuerySelectSpec::Columns(cols) => {
            cols.iter().any(|c| targets.contains(c))
        }
    }
}

fn insert_structure_chain_optional_fields(
    map: &mut serde_json::Map<String, Value>,
    chain: &pvault_query::service::QueryStructureChainDto,
    select: &pvault_query::dsl::QuerySelectSpec,
    sort: FilterSortOrder,
) {
    use pvault_query::dsl::SelectColumn as Sc;
    if (sort.is_hinge_rmsd_sort() || select_requests_column(select, &[Sc::HingeResidues]))
        && let Some(hr) = chain.hinge_residues
    {
        map.insert("hinge_residues".to_owned(), json!(hr));
    }
    if (sort.is_hinge_rmsd_sort() || select_requests_column(select, &[Sc::HingeRmsd]))
        && let Some(rmsd) = chain.hinge_rmsd
    {
        map.insert("hinge_rmsd".to_owned(), json!(rmsd));
    }
    if (matches!(
        sort,
        FilterSortOrder::HelixPctDesc | FilterSortOrder::HelixPctAsc
    ) || select_requests_column(select, &[Sc::HelixPct]))
        && let Some(h) = chain.helix_pct
    {
        map.insert("helix_pct".to_owned(), json!(h));
    }
    if (matches!(
        sort,
        FilterSortOrder::SheetPctDesc | FilterSortOrder::SheetPctAsc
    ) || select_requests_column(select, &[Sc::SheetPct]))
        && let Some(s) = chain.sheet_pct
    {
        map.insert("sheet_pct".to_owned(), json!(s));
    }
    if select_requests_column(select, &[Sc::CoilPct])
        && let Some(c) = chain.coil_pct
    {
        map.insert("coil_pct".to_owned(), json!(c));
    }
    if !chain.cofactors.is_empty() {
        let truncated = chain.cofactors.len() > MAX_INLINE_CHAIN_COFACTORS;
        let preview: Vec<&str> = chain
            .cofactors
            .iter()
            .take(MAX_INLINE_CHAIN_COFACTORS)
            .map(String::as_str)
            .collect();
        map.insert("cofactors".to_owned(), json!(preview));
        if truncated {
            map.insert("cofactors_truncated".to_owned(), json!(true));
        }
    }
    if select_requests_column(select, &[Sc::Description]) && !chain.description.is_empty() {
        let mut end = chain.description.len().min(MAX_INLINE_CHAIN_DESC_BYTES);
        while end > 0 && !chain.description.is_char_boundary(end) {
            end -= 1;
        }
        let preview = if end < chain.description.len() {
            format!("{}...", &chain.description[..end])
        } else {
            chain.description.clone()
        };
        map.insert("description".to_owned(), json!(preview));
    }
    if matches!(select, pvault_query::dsl::QuerySelectSpec::Columns(_))
        && select.needs_biophysics()
        && let Some(ref bio) = chain.biophysics
    {
        map.insert("biophysics".to_owned(), json!(bio));
    }
}

pub(super) fn format_structure_chain_inline(
    chain: &pvault_query::service::QueryStructureChainDto,
    select: &pvault_query::dsl::QuerySelectSpec,
    sort: FilterSortOrder,
) -> Value {
    let mut map = serde_json::Map::with_capacity(14);
    map.insert("chain_id".to_owned(), json!(chain.chain_id));
    map.insert("accession".to_owned(), json!(&chain.accession));
    if let Some(ref sec) = chain.secondary_accession {
        map.insert("secondary_accession".to_owned(), json!(sec));
    }
    map.insert("span_len".to_owned(), json!(chain.span_len));
    if let Some(span) = chain.canonical_span {
        map.insert("canonical_span".to_owned(), json!(span));
    }
    map.insert("conf_count".to_owned(), json!(chain.conf_count));
    map.insert("source".to_owned(), json!(&chain.source));
    map.insert("license".to_owned(), json!(&chain.license));
    if let Some(tid) = chain.tax_id {
        map.insert("tax_id".to_owned(), json!(tid));
    }
    if let Some(plddt) = chain.mean_plddt {
        map.insert("mean_plddt".to_owned(), json!(plddt));
    }
    if let Some(bf) = chain.mean_b_factor {
        map.insert("mean_b_factor".to_owned(), json!(bf));
    }
    if let Some(res) = chain.resolution_angstroms.filter(|v| v.is_finite()) {
        map.insert(
            "resolution_angstroms".to_owned(),
            json!(round_resolution_angstroms_2dp(res)),
        );
    }
    insert_structure_chain_optional_fields(&mut map, chain, select, sort);
    Value::Object(map)
}

fn compute_record_motif_spans<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    sid: SeqId,
    patterns: &[&PrositePattern],
) -> Vec<MemberSpan1> {
    if patterns.is_empty() {
        return Vec::new();
    }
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
        FilterSortOrder::A280Desc | FilterSortOrder::A280Asc => {
            obj.insert("a280_01pct".to_owned(), json!(rec.biophysics.a280_01pct));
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
        FilterSortOrder::CovDesc | FilterSortOrder::CovAsc => {
            obj.insert("cov_to_centroid".to_owned(), json!(rec.cov_to_centroid));
        }
        FilterSortOrder::CentroidLenAsc | FilterSortOrder::CentroidLenDesc => {
            obj.insert("centroid_len".to_owned(), json!(rec.centroid_len));
        }
        _ => {}
    }
}

pub(super) fn format_filter_record_inline<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    rec: &FilteredSeqRecordDto,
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
    insert_sorted_biophysics_metric(&mut map, rec, sort);
    Value::Object(map)
}

pub(super) fn format_cluster_record_inline(c: &FilteredClusterRecordDto) -> Value {
    let mut map = serde_json::Map::with_capacity(10);
    if let Some(ref v) = c.vault {
        map.insert("vault".to_owned(), json!(v));
    }
    map.insert("cluster_id".to_owned(), json!(c.cluster_id));
    if let Some(fid) = c.family_id {
        map.insert("family_id".to_owned(), json!(fid));
    }
    if let Some(ref fname) = c.family_name {
        map.insert("family_name".to_owned(), json!(fname));
    }
    map.insert("centroid_seq_id".to_owned(), json!(c.centroid_seq_id));
    map.insert(
        "centroid_accession".to_owned(),
        json!(&c.centroid_accession),
    );
    map.insert("centroid_len".to_owned(), json!(c.centroid_len));
    map.insert("member_count".to_owned(), json!(c.member_count));
    map.insert(
        "matched_member_count".to_owned(),
        json!(c.matched_member_count),
    );
    map.insert("has_3d".to_owned(), json!(c.has_3d));
    Value::Object(map)
}

#[derive(Clone, Copy)]
pub(super) struct QueryHandleEnvelopeMeta<'a> {
    pub(super) handle_id: Option<ResultSetHandleId>,
    pub(super) handle_omitted_reason: Option<&'a str>,
    pub(super) vault_name: &'a str,
    pub(super) matched_seq_count: u64,
    pub(super) matched_cluster_count: u64,
}

pub(super) fn format_filter_metadata_response<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    meta: QueryHandleEnvelopeMeta<'_>,
    summary: &MetadataFilterSummaryDto,
    expr: &FilterExpr,
    sort_wire: &str,
    include_histograms: bool,
) -> Value {
    let mut motif_patterns = Vec::new();
    extract_positive_prosite_patterns(expr, &mut motif_patterns);
    let records: Vec<Value> = summary
        .records
        .iter()
        .map(|rec| format_filter_record_inline(reader, rec, summary.sort, &motif_patterns))
        .collect();
    let returned_count = records.len();
    let next_end = summary
        .offset
        .saturating_add(u64::try_from(returned_count).unwrap_or(0));
    let has_more = summary.limit > 0 && next_end < meta.matched_seq_count;

    let mut out = json!({
        "vault": meta.vault_name,
        "matched_seq_count": meta.matched_seq_count,
        "matched_cluster_count": meta.matched_cluster_count,
        "offset": summary.offset,
        "limit": summary.limit,
        "returned_count": returned_count,
        "sort": sort_wire,
        "has_more": has_more,
        "records": records,
    });
    if let Some(hid) = meta.handle_id {
        out["handle_id"] = json!(hid);
    } else if let Some(reason) = meta.handle_omitted_reason {
        out["handle_omitted_reason"] = json!(reason);
    }
    if include_histograms {
        out["length_bucket_histogram"] = json!(label_length_bucket_histogram(
            &summary.length_bucket_histogram
        ));
        out["top_tax_ids"] = json!(summary.top_tax_ids);
        out["top_superkingdoms"] = json!(summary.top_superkingdoms);
    }
    if has_more {
        out["next_offset"] = json!(next_end);
    }
    out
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
            "vep": dto.vep,
            "topo": dto.topo,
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
        "query_start": c.query_span.start_1based(),
        "query_end": c.query_span.end_1based(),
        "target_start": c.centroid_span.start_1based(),
        "target_end": c.centroid_span.end_1based(),
        "member_count": c.member_count,
    });
    if c.exact_member_match {
        obj["exact_member_match"] = json!(true);
        if let Some(sid) = c.exact_member_seq_id {
            obj["exact_member_seq_id"] = json!(sid);
        }
        if let Some(ref acc) = c.exact_member_accession {
            obj["exact_member_accession"] = json!(acc);
        }
    }
    if let Some(sid) = c.best_member_seq_id {
        obj["best_member_seq_id"] = json!(sid);
    }
    if let Some(ref acc) = c.best_member_accession {
        obj["best_member_accession"] = json!(acc);
    }
    if let Some(pct) = c.best_member_pct_id {
        obj["best_member_pct_id"] = json!(pct);
    }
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
        "query_start": h.query_span.start_1based(),
        "query_end": h.query_span.end_1based(),
        "target_start": h.target_span.start_1based(),
        "target_end": h.target_span.end_1based(),
        "tm_score": h.tm_score,
        "lddt": h.lddt,
    });
    if let Some(tmq) = h.tm_score_query {
        obj["tm_score_query"] = json!(tmq);
    }
    if let Some(fc) = h.fold_similarity_class {
        obj["fold_similarity_class"] = json!(fc);
    }
    if let Some(fp) = h.fold_probability.filter(|v| v.is_finite()) {
        obj["fold_probability"] = json!((fp * 1000.0).round() / 1000.0);
    }
    if let Some(p) = h.mean_plddt {
        obj["mean_plddt"] = json!(p);
    }
    if let Some(b) = h.mean_b_factor {
        obj["mean_b_factor"] = json!(b);
    }
    if let Some(r) = h.resolution_angstroms.filter(|v| v.is_finite()) {
        obj["resolution_angstroms"] = json!(round_resolution_angstroms_2dp(r));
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct InlineLookupFormatOptions {
    pub include_vault_key: bool,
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
        map.insert(
            "biophysics".to_owned(),
            json!(LookupBiophysicsWire::new(&rec.biophysics)),
        );
        if let Some(em) = rec.exact_mass {
            map.insert("exact_mass".to_owned(), json!(em));
        }
    }
    if mask.has_motifs() {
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
                let name = if m.name.chars().count() > 64 {
                    let prefix: String = m.name.chars().take(63).collect();
                    format!("{prefix}…")
                } else {
                    m.name
                };
                compact_motifs.push(json!({
                    "handle": m.handle,
                    "id": m.id,
                    "name": name,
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
    Value::Object(map)
}
