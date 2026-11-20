//! Federated Cross-Vault 4-Tier `WHERE` Metadata & Biophysical Filtering
//! (`pvault_query::service::discovery::federated_filter`).

use crate::dsl::{
    ClusterCountSource, FilterClusterSortOrder, FilterExpr, FilterPageRequest, FilterSortOrder,
    FilteredClusterRecordDto, FilteredSeqRecordDto, MAX_FILTER_PAGE_LIMIT, MAX_SORT_WINDOW,
};
use crate::reader::CentroidProfile;
use crate::service::{
    MetadataFilterReport, MetadataFilterSpec, MetadataFilterSummaryDto, TaxonCountDto, VaultService,
};
use bytes::Bytes;
use pvault_core::sort::RankedSeqId;
use pvault_core::types::{ClusterId, LengthBucket, Residue, SeqId};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::BTreeMap;

/// Pagination request for federated cluster-grouped `WHERE` filter queries (`INV-WHERE-CLUSTER-PROJECTION-2`).
#[derive(Copy, Clone, Debug)]
pub struct FederatedClusterFilterPageRequest {
    pub offset: u64,
    pub limit: u16,
    pub sort: FilterClusterSortOrder,
}

impl FederatedClusterFilterPageRequest {
    /// Constructs a federated cluster page request with interactive bounds (`limit <= MAX_FILTER_PAGE_LIMIT`).
    #[inline]
    #[must_use]
    pub fn new(offset: u64, limit: u16, sort: FilterClusterSortOrder) -> Self {
        Self {
            offset,
            limit: limit.min(MAX_FILTER_PAGE_LIMIT),
            sort,
        }
    }
}

/// Evaluates a 4-tier [`MetadataFilterSpec`] across one or more named `.pvault` services (`rayon` parallel fan-out),
/// summing `matched_seq_count`, `matched_cluster_count`, `length_bucket_histogram`, `top_tax_ids`, and
/// `top_superkingdoms`, and materializing the globally ordered `[offset .. offset + limit)` sequence page
/// with `vault` provenance stamped on every record (`INV-FED-FILTER-1`, `INV-FED-SORT-ORDER-2`).
pub fn federated_filter_metadata_with_summary<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    spec: &MetadataFilterSpec,
) -> anyhow::Result<MetadataFilterSummaryDto> {
    crate::dsl::eval::ensure_sort_chain_supported(spec.page.effective_sort_chain())?;
    if services.is_empty() {
        return Ok(MetadataFilterSummaryDto {
            matched_seq_count: 0,
            matched_cluster_count: 0,
            offset: spec.page.offset,
            limit: spec.page.limit,
            sort: spec.page.sort,
            has_more: false,
            length_bucket_histogram: [0; LengthBucket::COUNT],
            top_tax_ids: Vec::new(),
            top_superkingdoms: Vec::new(),
            records: Vec::new(),
        });
    }
    if services.len() == 1 {
        let (vname, svc) = &services[0];
        let vname_str = vname.as_ref();
        let mut summary = svc.filter_metadata_with_summary(spec)?.summary;
        for rec in &mut summary.records {
            rec.vault = Some(vname_str.to_owned());
        }
        return Ok(summary);
    }
    if spec.expr.has_vault_local_ordinals() {
        anyhow::bail!(
            "Vault-local `family_id`, `cluster_id`, `seq_id`, or `@handle` filter requires a single concrete `.pvault` target (use symbolic `family` or `accession` for federated filtering)"
        );
    }

    let summary_only_spec = MetadataFilterSpec::new(spec.expr.clone()).with_page(
        FilterPageRequest::summary_only()
            .with_sort(spec.page.sort)
            .with_histograms(spec.page.histograms),
    );
    let per_vault: Vec<(&str, &VaultService<S>, MetadataFilterReport)> = services
        .par_iter()
        .map(|(vname, svc)| {
            let report = svc.filter_metadata_with_summary(&summary_only_spec)?;
            Ok((vname.as_ref(), svc, report))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut summary = aggregate_federated_filter_summaries(&per_vault, spec.page);
    summary.records = materialize_federated_seq_page(&per_vault, spec.page, Some(&spec.expr))?;
    let next_end = spec
        .page
        .offset
        .saturating_add(u64::try_from(summary.records.len()).unwrap_or(0));
    summary.has_more = spec.page.limit > 0 && next_end < summary.matched_seq_count;
    Ok(summary)
}

/// Builds a federated `EXPLAIN` query plan across one or more named `.pvault` services (`INV-EXPLAIN-ZERO-SCAN`).
pub fn federated_explain_filter_metadata<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    target_label: Option<&str>,
    spec: &MetadataFilterSpec,
    raw_where: Option<&str>,
) -> anyhow::Result<crate::dsl::QueryExplainPlanDto> {
    if services.len() == 1 {
        let (vname, svc) = &services[0];
        return Ok(svc.explain_filter_metadata(spec, Some(vname.as_ref()), raw_where));
    }
    if spec.expr.has_vault_local_ordinals() {
        anyhow::bail!(
            "Vault-local `family_id`, `cluster_id`, `seq_id`, or `@handle` filter requires a single concrete `.pvault` target (use symbolic `family` or `accession` for federated filtering)"
        );
    }
    let federated_vaults: Vec<crate::dsl::QueryExplainPlanDto> = services
        .iter()
        .map(|(vname, svc)| svc.explain_filter_metadata(spec, Some(vname.as_ref()), raw_where))
        .collect();
    let mut top =
        federated_vaults
            .first()
            .cloned()
            .unwrap_or_else(|| crate::dsl::QueryExplainPlanDto {
                vault: target_label.map(str::to_owned),
                num_seqs: 0,
                num_clusters: 0,
                p3d_num_chains: 0,
                raw_where: raw_where.unwrap_or("").to_owned(),
                optimized_where: crate::dsl::format_filter_expr(&spec.expr),
                short_circuited_empty: spec.expr.is_empty(),
                applied_rewrites: 0,
                inferred_len_bounds: None,
                top_level_strategy: crate::dsl::ExplainTopLevelStrategy::Empty,
                fused_and: None,
                or_branches: Vec::new(),
                sort_plan: None,
                federated_vaults: Vec::new(),
                truncated: false,
                total_or_branches: None,
                total_federated_vaults: None,
            });
    top.vault = target_label.map(str::to_owned);
    top.num_seqs = federated_vaults.iter().map(|v| v.num_seqs).sum();
    top.num_clusters = federated_vaults.iter().map(|v| v.num_clusters).sum();
    top.federated_vaults = federated_vaults;
    Ok(top)
}

struct PerVaultClusterEval<'a, S: VaultStorage> {
    vname: &'a str,
    svc: &'a VaultService<S>,
    report: MetadataFilterReport,
    top_k_batch: Vec<(usize, FilteredClusterRecordDto)>,
}

fn filter_single_vault_clusters_with_summary<S: VaultStorage>(
    vname_str: &str,
    svc: &VaultService<S>,
    spec: &MetadataFilterSpec,
    cluster_page: FederatedClusterFilterPageRequest,
) -> anyhow::Result<(MetadataFilterSummaryDto, Vec<FilteredClusterRecordDto>)> {
    let (bitmap, cluster_count_source) = svc.evaluate_filter_expr_with_cluster_count(&spec.expr)?;
    let (mut clusters, exact_cnt_opt) = svc.materialize_filtered_cluster_page_and_count(
        &bitmap,
        cluster_page.offset,
        cluster_page.limit,
        cluster_page.sort,
    );
    let effective_source =
        exact_cnt_opt.map_or(cluster_count_source, ClusterCountSource::Precomputed);
    let mut report = svc.build_filter_report_from_bitmap_with_cluster_count(
        bitmap,
        effective_source,
        FilterPageRequest::summary_only().with_histograms(spec.page.histograms),
    )?;
    for c in &mut clusters {
        c.vault = Some(vname_str.to_owned());
    }
    report.summary.offset = cluster_page.offset;
    report.summary.limit = cluster_page.limit;
    let next_end = cluster_page
        .offset
        .saturating_add(u64::try_from(clusters.len()).unwrap_or(0));
    report.summary.has_more =
        cluster_page.limit > 0 && next_end < report.summary.matched_cluster_count;
    Ok((report.summary, clusters))
}

/// Evaluates a 4-tier [`MetadataFilterSpec`] across one or more named `.pvault` services and projects
/// the matching clusters into a paginated slice of [`FilteredClusterRecordDto`] alongside the merged
/// [`MetadataFilterSummaryDto`] (`INV-WHERE-CLUSTER-PROJECTION-2`).
pub fn federated_filter_clusters_with_summary<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    spec: &MetadataFilterSpec,
    cluster_page: FederatedClusterFilterPageRequest,
) -> anyhow::Result<(MetadataFilterSummaryDto, Vec<FilteredClusterRecordDto>)> {
    if services.is_empty() {
        let summary = federated_filter_metadata_with_summary(services, spec)?;
        return Ok((summary, Vec::new()));
    }
    if services.len() == 1 {
        let (vname, svc) = &services[0];
        return filter_single_vault_clusters_with_summary(vname.as_ref(), svc, spec, cluster_page);
    }
    if spec.expr.has_vault_local_ordinals() {
        anyhow::bail!(
            "Vault-local `family_id`, `cluster_id`, `seq_id`, or `@handle` filter requires a single concrete `.pvault` target (use symbolic `family` or `accession` for federated filtering)"
        );
    }

    let window = cluster_page
        .offset
        .saturating_add(u64::from(cluster_page.limit));
    if cluster_page.sort != FilterClusterSortOrder::ClusterIdAsc
        && cluster_page.limit > 0
        && window > MAX_SORT_WINDOW
    {
        anyhow::bail!(
            "Cluster sorted pagination window (offset {} + limit {} = {}) exceeds MAX_SORT_WINDOW ({}) for sort='{}'; refine your WHERE filter or use cluster_id_asc for deep pagination",
            cluster_page.offset,
            cluster_page.limit,
            window,
            MAX_SORT_WINDOW,
            cluster_page.sort.as_str()
        );
    }

    let summary_page = FilterPageRequest::summary_only().with_histograms(spec.page.histograms);
    let per_vault_evals: Vec<PerVaultClusterEval<'_, S>> = services
        .par_iter()
        .enumerate()
        .map(|(v_rank, (vname, svc))| {
            let vname_str = vname.as_ref();
            let (bitmap, cluster_count_source) =
                svc.evaluate_filter_expr_with_cluster_count(&spec.expr)?;
            let (top_k_batch, exact_cnt_opt) = if cluster_page.limit > 0
                && cluster_page.sort != FilterClusterSortOrder::ClusterIdAsc
                && !bitmap.is_empty()
            {
                materialize_vault_top_k_clusters_with_count(
                    &VaultClusterRankSource {
                        v_rank,
                        vname: vname_str,
                        svc,
                        bitmap: &bitmap,
                    },
                    cluster_page,
                )
            } else {
                (Vec::new(), None)
            };
            let effective_source =
                exact_cnt_opt.map_or(cluster_count_source, ClusterCountSource::Precomputed);
            let report = svc.build_filter_report_from_bitmap_with_cluster_count(
                bitmap,
                effective_source,
                summary_page,
            )?;
            Ok(PerVaultClusterEval {
                vname: vname_str,
                svc,
                report,
                top_k_batch,
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let per_vault: Vec<(&str, &VaultService<S>, MetadataFilterReport)> = per_vault_evals
        .iter()
        .map(|e| (e.vname, e.svc, e.report.clone()))
        .collect();
    let mut summary = aggregate_federated_filter_summaries(
        &per_vault,
        FilterPageRequest::new(
            cluster_page.offset,
            cluster_page.limit,
            FilterSortOrder::SeqIdAsc,
        )
        .with_histograms(spec.page.histograms),
    );
    let clusters = if cluster_page.limit == 0 {
        Vec::new()
    } else if cluster_page.sort == FilterClusterSortOrder::ClusterIdAsc {
        materialize_ordinal_cluster_page(
            &per_vault,
            cluster_page.offset,
            usize::from(cluster_page.limit.min(MAX_FILTER_PAGE_LIMIT)),
        )
    } else {
        merge_federated_ranked_cluster_evals(per_vault_evals, cluster_page)
    };
    let next_end = cluster_page
        .offset
        .saturating_add(u64::try_from(clusters.len()).unwrap_or(0));
    summary.has_more = cluster_page.limit > 0 && next_end < summary.matched_cluster_count;
    Ok((summary, clusters))
}

/// Evaluates `spec.expr` across `services` and materializes `[page.offset .. page.offset + page.limit)`
/// [`FilteredSeqRecordDto`] records (with `vault` provenance) for TSV/JSON export.
pub fn federated_materialize_filtered_seq_page<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    spec: &MetadataFilterSpec,
    page: FilterPageRequest,
) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
    crate::dsl::eval::ensure_sort_chain_supported(page.effective_sort_chain())?;
    if services.is_empty() {
        return Ok(Vec::new());
    }
    if services.len() == 1 {
        let (vname, svc) = &services[0];
        let vname_str = vname.as_ref();
        let mut records = svc.materialize_filtered_seq_page_for_expr(&spec.expr, page)?;
        for rec in &mut records {
            rec.vault = Some(vname_str.to_owned());
        }
        return Ok(records);
    }
    if spec.expr.has_vault_local_ordinals() {
        anyhow::bail!(
            "Vault-local `family_id`, `cluster_id`, `seq_id`, or `@handle` filter requires a single concrete `.pvault` target"
        );
    }
    if page.limit == 0 {
        return Ok(Vec::new());
    }
    let sort_chain = page.effective_sort_chain();
    let is_ordinal = sort_chain.len() == 1
        && matches!(
            page.sort,
            FilterSortOrder::SeqIdAsc | FilterSortOrder::SeqIdDesc
        );
    if !is_ordinal {
        let svc_refs: Vec<FederatedVaultServiceRef<'_, S>> =
            services.iter().map(|(v, s)| (v.as_ref(), s)).collect();
        let merged = select_federated_metric_ranked_entries_for_expr(
            &svc_refs, &spec.expr, page, page.sort,
        )?;
        return Ok(materialize_metric_seq_page_from_merged(
            &svc_refs,
            &merged,
            page,
            usize::from(page.limit),
            page.sort,
        ));
    }

    let per_vault_bm: Vec<(&str, &VaultService<S>, RoaringBitmap)> = services
        .par_iter()
        .map(|(vname, svc)| {
            let bm = svc.filter_metadata(spec)?;
            Ok((vname.as_ref(), svc, bm))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let refs: Vec<(&str, &VaultService<S>, &RoaringBitmap)> =
        per_vault_bm.iter().map(|(v, s, bm)| (*v, *s, bm)).collect();

    materialize_federated_seq_page_from_bitmaps(&refs, page, Some(&spec.expr))
}

fn encode_fasta_selections<S: VaultStorage>(
    svc_refs: &[FederatedVaultServiceRef<'_, S>],
    selections: Vec<(usize, Vec<u32>)>,
) -> Vec<u8> {
    let mut fasta_out = Vec::with_capacity(selections.len().min(512) * 256 + 128);
    let mut seq_scratch: Vec<Residue> = Vec::with_capacity(512);

    for (svc_idx, raw_ids) in selections {
        let Some((_, svc)) = svc_refs.get(svc_idx) else {
            continue;
        };
        let reader = svc.reader();
        let meta = reader.metadata();
        let mut cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
        for raw_id in raw_ids {
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            if reader
                .decode_sequence_with_cluster_cache(seq_id, &mut cluster_cache, &mut seq_scratch)
                .is_err()
            {
                continue;
            }
            let (acc, desc) = meta
                .get_header(seq_id)
                .unwrap_or_else(|_| (format!("seq_{raw_id}"), String::new()));
            fasta_out.push(b'>');
            fasta_out.extend_from_slice(acc.as_bytes());
            if !desc.is_empty() {
                fasta_out.push(b' ');
                fasta_out.extend_from_slice(desc.as_bytes());
            }
            fasta_out.push(b'\n');
            for &r in &seq_scratch {
                fasta_out.push(r.to_ascii_upper());
            }
            fasta_out.push(b'\n');
        }
    }
    fasta_out
}

/// Evaluates `spec.expr` across `services` and encodes `[page.offset .. page.offset + page.limit)`
/// matching sequences into a FASTA byte buffer.
pub fn federated_export_filtered_fasta<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    spec: &MetadataFilterSpec,
    page: FilterPageRequest,
) -> anyhow::Result<Vec<u8>> {
    crate::dsl::eval::ensure_sort_chain_supported(page.effective_sort_chain())?;
    if services.is_empty() || page.limit == 0 {
        return Ok(Vec::new());
    }
    if services.len() == 1 {
        let (vname, svc) = &services[0];
        let raw_ids = svc.select_refined_sorted_page_raw_ids_for_expr(
            &spec.expr,
            svc.universe_mask.as_deref(),
            page,
        )?;
        let svc_refs = [(vname.as_ref(), svc)];
        let selections = if raw_ids.is_empty() {
            Vec::new()
        } else {
            vec![(0, raw_ids)]
        };
        return Ok(encode_fasta_selections(&svc_refs, selections));
    }
    if spec.expr.has_vault_local_ordinals() {
        anyhow::bail!(
            "Vault-local `family_id`, `cluster_id`, `seq_id`, or `@handle` filter requires a single concrete `.pvault` target"
        );
    }

    let svc_refs: Vec<FederatedVaultServiceRef<'_, S>> =
        services.iter().map(|(v, s)| (v.as_ref(), s)).collect();
    let sort_chain = page.effective_sort_chain();
    let is_ordinal = sort_chain.len() == 1
        && matches!(
            page.sort,
            FilterSortOrder::SeqIdAsc | FilterSortOrder::SeqIdDesc
        );
    if !is_ordinal {
        let selections =
            select_federated_metric_vault_raw_ids(&svc_refs, &spec.expr, page, page.sort)?;
        return Ok(encode_fasta_selections(&svc_refs, selections));
    }

    let per_vault_bm: Vec<(&str, &VaultService<S>, RoaringBitmap)> = services
        .par_iter()
        .map(|(vname, svc)| {
            let bm = svc.filter_metadata(spec)?;
            Ok((vname.as_ref(), svc, bm))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let refs: Vec<(&str, &VaultService<S>, &RoaringBitmap)> =
        per_vault_bm.iter().map(|(v, s, bm)| (*v, *s, bm)).collect();
    let selections = select_federated_vault_raw_ids(&refs, page, Some(&spec.expr))?;
    Ok(encode_fasta_selections(&svc_refs, selections))
}

fn aggregate_federated_filter_summaries<S: VaultStorage>(
    per_vault: &[(&str, &VaultService<S>, MetadataFilterReport)],
    page: FilterPageRequest,
) -> MetadataFilterSummaryDto {
    let mut matched_seq_count = 0u64;
    let mut matched_cluster_count = 0u64;
    let mut length_bucket_histogram = [0u32; LengthBucket::COUNT];
    let mut tax_map: BTreeMap<u32, (String, u64)> = BTreeMap::new();
    let mut sk_map: BTreeMap<u32, (String, u64)> = BTreeMap::new();

    for (_, _, report) in per_vault {
        matched_seq_count = matched_seq_count.saturating_add(report.summary.matched_seq_count);
        matched_cluster_count =
            matched_cluster_count.saturating_add(report.summary.matched_cluster_count);
        for (i, &c) in report.summary.length_bucket_histogram.iter().enumerate() {
            length_bucket_histogram[i] = length_bucket_histogram[i].saturating_add(c);
        }
        for t in &report.summary.top_tax_ids {
            let entry = tax_map
                .entry(t.tax_id)
                .or_insert_with(|| (t.taxon_label.clone(), 0));
            entry.1 = entry.1.saturating_add(t.count);
        }
        for sk in &report.summary.top_superkingdoms {
            let entry = sk_map
                .entry(sk.tax_id)
                .or_insert_with(|| (sk.taxon_label.clone(), 0));
            entry.1 = entry.1.saturating_add(sk.count);
        }
    }

    let top_tax_ids = finalize_top_taxon_counts(tax_map, 5);
    let top_superkingdoms = finalize_top_taxon_counts(sk_map, 4);

    MetadataFilterSummaryDto {
        matched_seq_count,
        matched_cluster_count,
        offset: page.offset,
        limit: page.limit,
        sort: page.sort,
        has_more: false,
        length_bucket_histogram,
        top_tax_ids,
        top_superkingdoms,
        records: Vec::new(),
    }
}

fn finalize_top_taxon_counts(
    map: BTreeMap<u32, (String, u64)>,
    top_k: usize,
) -> Vec<TaxonCountDto> {
    let mut list: Vec<TaxonCountDto> = map
        .into_iter()
        .map(|(tax_id, (taxon_label, count))| TaxonCountDto {
            tax_id,
            taxon_label,
            count,
        })
        .collect();
    list.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.tax_id.cmp(&b.tax_id)));
    list.truncate(top_k);
    list
}

type VaultBitmapRef<'a, S> = (&'a str, &'a VaultService<S>, &'a RoaringBitmap);
type FederatedVaultServiceRef<'a, S> = (&'a str, &'a VaultService<S>);

fn materialize_federated_seq_page<S: VaultStorage>(
    per_vault: &[(&str, &VaultService<S>, MetadataFilterReport)],
    page: FilterPageRequest,
    expr: Option<&FilterExpr>,
) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
    let refs: Vec<VaultBitmapRef<'_, S>> = per_vault
        .iter()
        .map(|(v, s, r)| (*v, *s, &r.bitmap))
        .collect();
    materialize_federated_seq_page_from_bitmaps(&refs, page, expr)
}

fn materialize_federated_seq_page_from_bitmaps<S: VaultStorage>(
    per_vault: &[VaultBitmapRef<'_, S>],
    page: FilterPageRequest,
    expr: Option<&FilterExpr>,
) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
    crate::dsl::eval::ensure_sort_chain_supported(page.effective_sort_chain())?;
    if page.limit == 0 {
        return Ok(Vec::new());
    }
    let take_limit = usize::from(page.limit);

    let sort_chain = page.effective_sort_chain();
    match page.sort {
        FilterSortOrder::SeqIdAsc if sort_chain.len() == 1 => materialize_ordinal_seq_page(
            per_vault.iter(),
            page.offset,
            take_limit,
            FilterSortOrder::SeqIdAsc,
            page.projection,
        ),
        FilterSortOrder::SeqIdDesc if sort_chain.len() == 1 => materialize_ordinal_seq_page(
            per_vault.iter().rev(),
            page.offset,
            take_limit,
            FilterSortOrder::SeqIdDesc,
            page.projection,
        ),
        sort => materialize_metric_seq_page(per_vault, page, take_limit, sort, expr),
    }
}

fn materialize_ordinal_seq_page<'a, S, I>(
    iter: I,
    offset: u64,
    take_limit: usize,
    sort: FilterSortOrder,
    projection: crate::dsl::FilterRecordProjection,
) -> anyhow::Result<Vec<FilteredSeqRecordDto>>
where
    S: VaultStorage + 'a,
    I: Iterator<Item = &'a VaultBitmapRef<'a, S>>,
{
    let mut remaining_skip = offset;
    let mut remaining_take = take_limit;
    let mut out = Vec::with_capacity(take_limit.min(512));
    for (vname, svc, bm) in iter {
        if remaining_take == 0 {
            break;
        }
        let v_cnt = bm.len();
        if remaining_skip >= v_cnt {
            remaining_skip = remaining_skip.saturating_sub(v_cnt);
            continue;
        }
        let local_limit =
            u16::try_from(remaining_take.min(usize::from(u16::MAX))).unwrap_or(u16::MAX);
        let local_page =
            FilterPageRequest::new(remaining_skip, local_limit, sort).with_projection(projection);
        remaining_skip = 0;
        let mut recs = svc.materialize_filter_page(bm, local_page)?;
        for r in &mut recs {
            r.vault = Some((*vname).to_owned());
        }
        remaining_take = remaining_take.saturating_sub(recs.len());
        out.extend(recs);
    }
    Ok(out)
}

fn validate_federated_metric_local_page(
    page: FilterPageRequest,
    sort: FilterSortOrder,
) -> anyhow::Result<FilterPageRequest> {
    let window = page.offset.saturating_add(u64::from(page.limit));
    if window > MAX_SORT_WINDOW {
        anyhow::bail!(
            "Sorted pagination window (offset {} + limit {} = {}) exceeds MAX_SORT_WINDOW ({}) for sort='{}'; refine your WHERE filter or use seq_id_asc / seq_id_desc for deep pagination",
            page.offset,
            page.limit,
            window,
            MAX_SORT_WINDOW,
            sort.as_str()
        );
    }
    let local_k = u16::try_from(window.min(u64::from(u16::MAX))).unwrap_or(u16::MAX);
    Ok(FilterPageRequest::new(0, local_k, sort).with_sort_chain(page.effective_sort_chain()))
}

fn sort_federated_ranked_entries(
    mut merged: Vec<(usize, RankedSeqId)>,
) -> Vec<(usize, RankedSeqId)> {
    merged.sort_unstable_by(|(rank_a, a), (rank_b, b)| {
        a.primary_rank
            .cmp(&b.primary_rank)
            .then_with(|| rank_a.cmp(rank_b))
            .then_with(|| a.raw_seq_id.cmp(&b.raw_seq_id))
    });
    merged
}

fn select_federated_metric_ranked_entries<S: VaultStorage>(
    per_vault: &[VaultBitmapRef<'_, S>],
    page: FilterPageRequest,
    sort: FilterSortOrder,
    expr: Option<&FilterExpr>,
) -> anyhow::Result<Vec<(usize, RankedSeqId)>> {
    let local_page = validate_federated_metric_local_page(page, sort)?;
    let merged = per_vault
        .par_iter()
        .enumerate()
        .map(|(v_rank, (_, svc, bm))| -> anyhow::Result<Vec<_>> {
            if bm.is_empty() {
                return Ok(Vec::new());
            }
            let ranked = svc.select_sorted_page_ranked_ids(bm, local_page, expr)?;
            Ok(ranked.into_iter().map(|r| (v_rank, r)).collect())
        })
        .try_reduce(Vec::new, |mut acc, mut rhs| {
            acc.append(&mut rhs);
            Ok(acc)
        })?;
    Ok(sort_federated_ranked_entries(merged))
}

fn select_federated_metric_ranked_entries_for_expr<S: VaultStorage>(
    svc_refs: &[FederatedVaultServiceRef<'_, S>],
    expr: &FilterExpr,
    page: FilterPageRequest,
    sort: FilterSortOrder,
) -> anyhow::Result<Vec<(usize, RankedSeqId)>> {
    let local_page = validate_federated_metric_local_page(page, sort)?;
    let merged = svc_refs
        .par_iter()
        .enumerate()
        .map(|(v_rank, (_, svc))| -> anyhow::Result<Vec<_>> {
            let ranked = svc.select_sorted_page_ranked_ids_for_expr(
                expr,
                svc.universe_mask.as_deref(),
                local_page,
            )?;
            Ok(ranked.into_iter().map(|r| (v_rank, r)).collect())
        })
        .try_reduce(Vec::new, |mut acc, mut rhs| {
            acc.append(&mut rhs);
            Ok(acc)
        })?;
    Ok(sort_federated_ranked_entries(merged))
}

struct VaultBandIdsCsr {
    offsets: Vec<usize>,
    ids: Vec<u32>,
}

impl VaultBandIdsCsr {
    fn from_band(num_vaults: usize, band: &[(usize, RankedSeqId)]) -> Self {
        let mut counts = vec![0usize; num_vaults];
        for &(v_rank, _) in band {
            if let Some(c) = counts.get_mut(v_rank) {
                *c += 1;
            }
        }
        let mut offsets = Vec::with_capacity(num_vaults + 1);
        let mut running = 0usize;
        for &c in &counts {
            offsets.push(running);
            running += c;
        }
        offsets.push(running);
        let mut write_pos = offsets[..num_vaults].to_vec();
        let mut ids = vec![0u32; running];
        for &(v_rank, ranked) in band {
            if let Some(pos) = write_pos.get_mut(v_rank) {
                ids[*pos] = ranked.raw_seq_id;
                *pos += 1;
            }
        }
        Self { offsets, ids }
    }

    #[inline]
    fn slice(&self, vault_idx: usize) -> &[u32] {
        let start = self.offsets[vault_idx];
        let end = self.offsets[vault_idx + 1];
        &self.ids[start..end]
    }
}

fn materialize_federated_band_records<S: VaultStorage>(
    svc_refs: &[FederatedVaultServiceRef<'_, S>],
    band: &[(usize, RankedSeqId)],
    page: FilterPageRequest,
) -> Vec<(usize, FilteredSeqRecordDto)> {
    let csr = VaultBandIdsCsr::from_band(svc_refs.len(), band);
    let mut per_vault_iters: Vec<std::vec::IntoIter<FilteredSeqRecordDto>> = svc_refs
        .par_iter()
        .enumerate()
        .map(|(v_idx, (vname, svc))| {
            let raw_ids = csr.slice(v_idx);
            if raw_ids.is_empty() {
                return Vec::new().into_iter();
            }
            let mut recs = svc.materialize_filter_page_for_raw_ids(raw_ids, page);
            for r in &mut recs {
                r.vault = Some((*vname).to_owned());
            }
            recs.into_iter()
        })
        .collect();

    let mut out = Vec::with_capacity(band.len());
    for &(v_rank, _) in band {
        if let Some(iter) = per_vault_iters.get_mut(v_rank)
            && let Some(rec) = iter.next()
        {
            out.push((v_rank, rec));
        }
    }
    out
}

fn materialize_metric_seq_page_from_merged<S: VaultStorage>(
    svc_refs: &[FederatedVaultServiceRef<'_, S>],
    merged: &[(usize, RankedSeqId)],
    page: FilterPageRequest,
    take_limit: usize,
    sort: FilterSortOrder,
) -> Vec<FilteredSeqRecordDto> {
    let start = usize::try_from(page.offset)
        .unwrap_or(usize::MAX)
        .min(merged.len());
    let end = start.saturating_add(take_limit).min(merged.len());
    if start >= end {
        return Vec::new();
    }

    let sort_chain = page.effective_sort_chain();
    if sort_chain.len() == 1 && !sort.requires_post_selection_refinement() {
        let winners = &merged[start..end];
        return materialize_federated_band_records(svc_refs, winners, page)
            .into_iter()
            .map(|(_, r)| r)
            .collect();
    }

    let min_rank = merged[start].1.primary_rank;
    let max_rank = merged[end - 1].1.primary_rank;
    let mut band_start = merged.partition_point(|(_, r)| r.primary_rank < min_rank);
    let mut band_end = merged.partition_point(|(_, r)| r.primary_rank <= max_rank);
    let max_band = if page.offset > 0
        && band_end.saturating_sub(band_start) > take_limit.saturating_mul(2).max(64)
    {
        end.saturating_sub(start)
    } else {
        usize::from(MAX_FILTER_PAGE_LIMIT).max(end.saturating_sub(start))
    };
    if band_end.saturating_sub(band_start) > max_band {
        if end <= band_start.saturating_add(max_band) {
            band_end = band_start.saturating_add(max_band);
        } else {
            let slack = max_band.saturating_sub(end.saturating_sub(start));
            band_start = band_start.max(start.saturating_sub(slack / 2));
            band_end = band_start.saturating_add(max_band).min(band_end);
            band_start = band_end.saturating_sub(max_band).max(band_start);
        }
    }
    let mut band_records =
        materialize_federated_band_records(svc_refs, &merged[band_start..band_end], page);
    band_records.sort_by(|(rank_a, a), (rank_b, b)| {
        sort_chain
            .compare_fields_only(a, b)
            .then_with(|| rank_a.cmp(rank_b))
            .then_with(|| a.seq_id.cmp(&b.seq_id))
    });
    let rel_start = start.saturating_sub(band_start).min(band_records.len());
    let rel_take = end.saturating_sub(start);
    band_records
        .into_iter()
        .skip(rel_start)
        .take(rel_take)
        .map(|(_, r)| r)
        .collect()
}

fn materialize_metric_seq_page<S: VaultStorage>(
    per_vault: &[VaultBitmapRef<'_, S>],
    page: FilterPageRequest,
    take_limit: usize,
    sort: FilterSortOrder,
    expr: Option<&FilterExpr>,
) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
    let merged = select_federated_metric_ranked_entries(per_vault, page, sort, expr)?;
    let svc_refs: Vec<FederatedVaultServiceRef<'_, S>> =
        per_vault.iter().map(|(v, s, _)| (*v, *s)).collect();
    Ok(materialize_metric_seq_page_from_merged(
        &svc_refs, &merged, page, take_limit, sort,
    ))
}

fn group_ranked_slice_by_vault(slice: &[(usize, RankedSeqId)]) -> Vec<(usize, Vec<u32>)> {
    let mut out: Vec<(usize, Vec<u32>)> = Vec::new();
    for &(v_rank, ranked) in slice {
        if let Some((last_idx, last_vec)) = out.last_mut()
            && *last_idx == v_rank
        {
            last_vec.push(ranked.raw_seq_id);
        } else {
            out.push((v_rank, vec![ranked.raw_seq_id]));
        }
    }
    out
}

fn group_records_by_vault<S: VaultStorage>(
    svc_refs: &[FederatedVaultServiceRef<'_, S>],
    records: Vec<FilteredSeqRecordDto>,
) -> Vec<(usize, Vec<u32>)> {
    let mut out: Vec<(usize, Vec<u32>)> = Vec::new();
    for rec in records {
        if let Some((idx, _)) = svc_refs
            .iter()
            .enumerate()
            .find(|(_, (vname, _))| Some(*vname) == rec.vault.as_deref())
        {
            if let Some((last_idx, last_vec)) = out.last_mut()
                && *last_idx == idx
            {
                last_vec.push(rec.seq_id);
            } else {
                out.push((idx, vec![rec.seq_id]));
            }
        }
    }
    out
}

fn select_federated_metric_vault_raw_ids<S: VaultStorage>(
    svc_refs: &[FederatedVaultServiceRef<'_, S>],
    expr: &FilterExpr,
    page: FilterPageRequest,
    sort: FilterSortOrder,
) -> anyhow::Result<Vec<(usize, Vec<u32>)>> {
    let take_limit = usize::from(page.limit);
    let sort_chain = page.effective_sort_chain();
    let merged = select_federated_metric_ranked_entries_for_expr(svc_refs, expr, page, sort)?;
    if sort_chain.len() == 1 && !sort.requires_post_selection_refinement() {
        let start = usize::try_from(page.offset)
            .unwrap_or(usize::MAX)
            .min(merged.len());
        let end = start.saturating_add(take_limit).min(merged.len());
        return Ok(group_ranked_slice_by_vault(&merged[start..end]));
    }
    let hot_page = page.with_projection(crate::dsl::FilterRecordProjection::HOT_INDEX_ONLY);
    let records =
        materialize_metric_seq_page_from_merged(svc_refs, &merged, hot_page, take_limit, sort);
    Ok(group_records_by_vault(svc_refs, records))
}

fn select_federated_vault_raw_ids<S: VaultStorage>(
    per_vault: &[VaultBitmapRef<'_, S>],
    page: FilterPageRequest,
    expr: Option<&FilterExpr>,
) -> anyhow::Result<Vec<(usize, Vec<u32>)>> {
    crate::dsl::eval::ensure_sort_chain_supported(page.effective_sort_chain())?;
    if page.limit == 0 {
        return Ok(Vec::new());
    }
    let take_limit = usize::from(page.limit);
    let sort_chain = page.effective_sort_chain();
    match page.sort {
        FilterSortOrder::SeqIdAsc if sort_chain.len() == 1 => select_ordinal_vault_raw_ids(
            per_vault.iter().enumerate(),
            page.offset,
            take_limit,
            FilterSortOrder::SeqIdAsc,
        ),
        FilterSortOrder::SeqIdDesc if sort_chain.len() == 1 => select_ordinal_vault_raw_ids(
            per_vault.iter().enumerate().rev(),
            page.offset,
            take_limit,
            FilterSortOrder::SeqIdDesc,
        ),
        sort if sort_chain.len() == 1 && !sort.requires_post_selection_refinement() => {
            let merged = select_federated_metric_ranked_entries(per_vault, page, sort, expr)?;
            let start = usize::try_from(page.offset)
                .unwrap_or(usize::MAX)
                .min(merged.len());
            let end = start.saturating_add(take_limit).min(merged.len());
            Ok(group_ranked_slice_by_vault(&merged[start..end]))
        }
        _ => {
            let records = materialize_federated_seq_page_from_bitmaps(per_vault, page, expr)?;
            let svc_refs: Vec<FederatedVaultServiceRef<'_, S>> =
                per_vault.iter().map(|(v, s, _)| (*v, *s)).collect();
            Ok(group_records_by_vault(&svc_refs, records))
        }
    }
}

fn select_ordinal_vault_raw_ids<'a, S, I>(
    iter: I,
    offset: u64,
    take_limit: usize,
    sort: FilterSortOrder,
) -> anyhow::Result<Vec<(usize, Vec<u32>)>>
where
    S: VaultStorage + 'a,
    I: Iterator<Item = (usize, &'a VaultBitmapRef<'a, S>)>,
{
    let mut remaining_skip = offset;
    let mut remaining_take = take_limit;
    let mut out = Vec::new();
    for (idx, (_, svc, bm)) in iter {
        if remaining_take == 0 {
            break;
        }
        let v_cnt = bm.len();
        if remaining_skip >= v_cnt {
            remaining_skip = remaining_skip.saturating_sub(v_cnt);
            continue;
        }
        let local_limit =
            u16::try_from(remaining_take.min(usize::from(u16::MAX))).unwrap_or(u16::MAX);
        let ids = svc.select_sorted_page_raw_ids(
            bm,
            FilterPageRequest::new(remaining_skip, local_limit, sort),
        )?;
        remaining_skip = 0;
        remaining_take = remaining_take.saturating_sub(ids.len());
        if !ids.is_empty() {
            out.push((idx, ids));
        }
    }
    Ok(out)
}

fn materialize_ordinal_cluster_page<S: VaultStorage>(
    per_vault: &[(&str, &VaultService<S>, MetadataFilterReport)],
    offset: u64,
    clamped_limit: usize,
) -> Vec<FilteredClusterRecordDto> {
    let mut remaining_skip = offset;
    let mut remaining_take = clamped_limit;
    let mut out = Vec::with_capacity(clamped_limit);
    for (vname, svc, report) in per_vault {
        if remaining_take == 0 {
            break;
        }
        let v_clusters = report.summary.matched_cluster_count;
        if remaining_skip >= v_clusters {
            remaining_skip = remaining_skip.saturating_sub(v_clusters);
            continue;
        }
        let local_limit =
            u16::try_from(remaining_take.min(MAX_FILTER_PAGE_LIMIT as usize)).unwrap_or(50);
        let mut batch = svc.materialize_filtered_cluster_page(
            &report.bitmap,
            remaining_skip,
            local_limit,
            FilterClusterSortOrder::ClusterIdAsc,
        );
        remaining_skip = 0;
        for c in &mut batch {
            c.vault = Some((*vname).to_owned());
        }
        remaining_take = remaining_take.saturating_sub(batch.len());
        out.extend(batch);
    }
    out
}

fn merge_federated_ranked_cluster_evals<S: VaultStorage>(
    per_vault_evals: Vec<PerVaultClusterEval<'_, S>>,
    page: FederatedClusterFilterPageRequest,
) -> Vec<FilteredClusterRecordDto> {
    let total_rows: usize = per_vault_evals.iter().map(|e| e.top_k_batch.len()).sum();
    let mut merged = Vec::with_capacity(total_rows);
    for e in per_vault_evals {
        merged.extend(e.top_k_batch);
    }
    let clamped_limit = usize::from(page.limit.min(MAX_FILTER_PAGE_LIMIT));
    merged.sort_by(|(rank_a, a), (rank_b, b)| {
        let primary = match page.sort {
            FilterClusterSortOrder::ClusterIdAsc => a.cluster_id.cmp(&b.cluster_id),
            FilterClusterSortOrder::MatchedMembersDesc => {
                b.matched_member_count.cmp(&a.matched_member_count)
            }
            FilterClusterSortOrder::MatchedMembersAsc => {
                a.matched_member_count.cmp(&b.matched_member_count)
            }
            FilterClusterSortOrder::MembersDesc => b.member_count.cmp(&a.member_count),
            FilterClusterSortOrder::CentroidLenDesc => b.centroid_len.cmp(&a.centroid_len),
            FilterClusterSortOrder::CentroidLenAsc => a.centroid_len.cmp(&b.centroid_len),
        };
        primary
            .then_with(|| rank_a.cmp(rank_b))
            .then_with(|| a.cluster_id.cmp(&b.cluster_id))
    });

    let start = usize::try_from(page.offset)
        .unwrap_or(usize::MAX)
        .min(merged.len());
    let end = start.saturating_add(clamped_limit).min(merged.len());
    merged
        .into_iter()
        .skip(start)
        .take(end.saturating_sub(start))
        .map(|(_, c)| c)
        .collect()
}

struct VaultClusterRankSource<'a, S: VaultStorage> {
    v_rank: usize,
    vname: &'a str,
    svc: &'a VaultService<S>,
    bitmap: &'a RoaringBitmap,
}

fn materialize_vault_top_k_clusters_with_count<S: VaultStorage>(
    src: &VaultClusterRankSource<'_, S>,
    page: FederatedClusterFilterPageRequest,
) -> (Vec<(usize, FilteredClusterRecordDto)>, Option<u64>) {
    let target_k = usize::try_from(page.offset.saturating_add(u64::from(page.limit)))
        .unwrap_or(usize::from(MAX_FILTER_PAGE_LIMIT));
    let mut collected = Vec::with_capacity(target_k.min(512));
    let mut cur_offset = 0u64;
    let mut exact_cnt_opt = None;
    while collected.len() < target_k {
        let rem = target_k.saturating_sub(collected.len());
        let step_limit = u16::try_from(rem.min(usize::from(MAX_FILTER_PAGE_LIMIT)))
            .unwrap_or(MAX_FILTER_PAGE_LIMIT);
        let (batch, cnt_opt) = src.svc.materialize_filtered_cluster_page_and_count(
            src.bitmap, cur_offset, step_limit, page.sort,
        );
        if exact_cnt_opt.is_none() {
            exact_cnt_opt = cnt_opt;
        }
        if batch.is_empty() {
            break;
        }
        let batch_len = batch.len();
        for mut c in batch {
            c.vault = Some(src.vname.to_owned());
            collected.push((src.v_rank, c));
        }
        cur_offset = cur_offset.saturating_add(u64::try_from(batch_len).unwrap_or(0));
        if batch_len < usize::from(step_limit) {
            break;
        }
    }
    (collected, exact_cnt_opt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::VaultReader;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    fn build_two_test_services(
        tmp: &tempfile::TempDir,
    ) -> anyhow::Result<(
        VaultService<LocalMmapStorage>,
        VaultService<LocalMmapStorage>,
    )> {
        let sto_a = concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID FamAlpha\n",
            "#=GF AC PF00001.1\n",
            "#=GS A1/1-20 DE Tax=Homo sapiens TaxID=9606\n",
            "#=GS A2/1-20 DE Tax=Homo sapiens TaxID=9606\n",
            "A1/1-20 ACDEFGHIKLMNPQRSTVWY\n",
            "A2/1-20 ACDEFGHIKLMNPQRSTVWF\n",
            "//\n"
        );
        let sto_b = concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID FamBeta\n",
            "#=GF AC PF00002.1\n",
            "#=GS B1/1-24 DE Tax=Escherichia coli TaxID=562\n",
            "#=GS B2/1-24 DE Tax=Escherichia coli TaxID=562\n",
            "#=GS B3/1-24 DE Tax=Homo sapiens TaxID=9606\n",
            "B1/1-24 ACDEFGHIKLMNPQRSTVWYACDE\n",
            "B2/1-24 ACDEFGHIKLMNPQRSTVWYACDF\n",
            "B3/1-24 ACDEFGHIKLMNPQRSTVWYACDG\n",
            "//\n"
        );
        let path_a = tmp.path().join("vault_a.pvault");
        let mut wa = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto_a.as_bytes()), |c| wa.add_cluster(c))?;
        wa.finish(&path_a)?;

        let path_b = tmp.path().join("vault_b.pvault");
        let mut wb = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto_b.as_bytes()), |c| wb.add_cluster(c))?;
        wb.finish(&path_b)?;

        let ra = Arc::new(VaultReader::open(LocalMmapStorage::open(&path_a)?)?);
        let rb = Arc::new(VaultReader::open(LocalMmapStorage::open(&path_b)?)?);
        Ok((VaultService::new(ra), VaultService::new(rb)))
    }

    #[test]
    fn test_federated_filter_proteins_clusters_sorts_and_exports() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let (svc_a, svc_b) = build_two_test_services(&tmp)?;
        let services = [
            ("vault_a.pvault", svc_a.clone()),
            ("vault_b.pvault", svc_b.clone()),
        ];

        // 1. Sequence-level filter across both vaults
        let spec = MetadataFilterSpec::parse_where(Some("len >= 20"))?.with_page(
            FilterPageRequest::new_interactive(0, Some(10)).with_sort(FilterSortOrder::SeqLenDesc),
        );
        let summary = federated_filter_metadata_with_summary(&services, &spec)?;
        assert_eq!(summary.matched_seq_count, 5);
        assert_eq!(summary.matched_cluster_count, 2);
        assert_eq!(summary.records.len(), 5);
        assert_eq!(summary.records[0].vault.as_deref(), Some("vault_b.pvault"));
        assert_eq!(summary.records[0].seq_len, 24);
        assert_eq!(summary.records[4].vault.as_deref(), Some("vault_a.pvault"));
        assert_eq!(summary.records[4].seq_len, 20);

        // 2. Cluster-level filter across both vaults
        let (cluster_summary, cluster_records) = federated_filter_clusters_with_summary(
            &services,
            &spec,
            FederatedClusterFilterPageRequest {
                offset: 0,
                limit: 10,
                sort: FilterClusterSortOrder::MatchedMembersDesc,
            },
        )?;
        assert_eq!(cluster_summary.matched_seq_count, 5);
        assert_eq!(cluster_summary.matched_cluster_count, 2);
        assert_eq!(cluster_records.len(), 2);
        assert_eq!(cluster_records[0].vault.as_deref(), Some("vault_b.pvault"));
        assert_eq!(cluster_records[0].matched_member_count, 3);
        assert_eq!(cluster_records[1].vault.as_deref(), Some("vault_a.pvault"));
        assert_eq!(cluster_records[1].matched_member_count, 2);

        // 3. FASTA and TSV page materialization across vault boundary
        let sub_page = FilterPageRequest::new(1, 2, FilterSortOrder::SeqIdAsc);
        let fasta_bytes = federated_export_filtered_fasta(&services, &spec, sub_page)?;
        let fasta = String::from_utf8(fasta_bytes)?;
        assert!(fasta.contains(">A2/1-20"));
        assert!(fasta.contains(">B1/1-24"));

        let page_recs = federated_materialize_filtered_seq_page(&services, &spec, sub_page)?;
        assert_eq!(page_recs.len(), 2);
        assert_eq!(page_recs[0].accession, "A2/1-20");
        assert_eq!(page_recs[0].vault.as_deref(), Some("vault_a.pvault"));
        assert_eq!(page_recs[1].accession, "B1/1-24");
        assert_eq!(page_recs[1].vault.as_deref(), Some("vault_b.pvault"));

        // 4. Reject vault-local ordinal cluster_id / seq_id in federated mode
        let bad_spec = MetadataFilterSpec::parse_where(Some("cluster_id = 0"))?;
        assert!(federated_filter_metadata_with_summary(&services, &bad_spec).is_err());

        // 5. Federated non-ordinal metric sort with non-zero offset (INV-FED-SORT-KEY-THEN-MATERIALIZE)
        for sort in [
            FilterSortOrder::GravyAsc,
            FilterSortOrder::PiDesc,
            FilterSortOrder::MwDesc,
            FilterSortOrder::ClusterSizeDesc,
        ] {
            let full_spec = MetadataFilterSpec::parse_where(Some("gravy > -4.0"))?
                .with_page(FilterPageRequest::new_interactive(0, Some(10)).with_sort(sort));
            let full_recs = federated_filter_metadata_with_summary(&services, &full_spec)?.records;
            assert_eq!(full_recs.len(), 5);

            let paged_spec = MetadataFilterSpec::parse_where(Some("gravy > -4.0"))?
                .with_page(FilterPageRequest::new(2, 2, sort));
            let paged_recs =
                federated_filter_metadata_with_summary(&services, &paged_spec)?.records;
            assert_eq!(paged_recs.len(), 2);
            assert_eq!(paged_recs[0].accession, full_recs[2].accession);
            assert_eq!(paged_recs[1].accession, full_recs[3].accession);
        }

        Ok(())
    }
}
