//! Federated Cross-Vault 4-Tier `WHERE` Metadata & Biophysical Filtering
//! (`pvault_query::service::discovery::federated_filter`).

use crate::dsl::eval::DslEval;
use crate::dsl::eval::sort::{RankedMultiKeySeqId, select_exact_tie_band_multi_env};
use crate::dsl::{
    ClusterCountSource, FieldPredicate, FilterClusterSortOrder, FilterDescriptionPolicy,
    FilterExpr, FilterHistogramPolicy, FilterPageRequest, FilterSortOrder,
    FilteredClusterRecordDto, FilteredSeqRecordDto, MAX_FILTER_PAGE_LIMIT, MAX_SORT_WINDOW,
    QueryExplainTargetMode,
};
use crate::reader::CentroidProfile;
use crate::service::filter::{ClusterPageMaterializeOpts, RankedClusterKey};
use crate::service::{
    MetadataFilterReport, MetadataFilterSpec, MetadataFilterSummaryDto, TaxonCountDto, VaultService,
};
use bytes::Bytes;
use pvault_core::types::{ClusterId, LengthBucket, Residue, SeqId, TaxId};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::{BTreeMap, HashMap};

/// Pagination request for federated cluster-grouped `WHERE` filter queries (`INV-WHERE-CLUSTER-PROJECTION-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FederatedClusterFilterPageRequest {
    pub offset: u64,
    pub limit: u16,
    pub max_limit: u16,
    pub sort: FilterClusterSortOrder,
    pub description: FilterDescriptionPolicy,
}

impl FederatedClusterFilterPageRequest {
    /// Constructs a federated cluster page request with interactive bounds (`limit <= MAX_FILTER_PAGE_LIMIT`).
    #[inline]
    #[must_use]
    pub fn new(offset: u64, limit: u16, sort: FilterClusterSortOrder) -> Self {
        Self {
            offset,
            limit: limit.min(MAX_FILTER_PAGE_LIMIT),
            max_limit: MAX_FILTER_PAGE_LIMIT,
            sort,
            description: FilterDescriptionPolicy::IncludeDescription,
        }
    }

    /// Constructs a bounded export cluster page request allowing up to `max_limit` rows in a single pass.
    #[inline]
    #[must_use]
    pub fn new_bounded_export(
        offset: u64,
        limit: u16,
        max_limit: u16,
        sort: FilterClusterSortOrder,
        description: FilterDescriptionPolicy,
    ) -> Self {
        Self {
            offset,
            limit: limit.min(max_limit),
            max_limit,
            sort,
            description,
        }
    }

    /// Overrides the header description hydration policy (`SkipDescription` avoids cold `.pvpack` decodes).
    #[inline]
    #[must_use]
    pub const fn with_description(mut self, description: FilterDescriptionPolicy) -> Self {
        self.description = description;
        self
    }

    #[inline]
    #[must_use]
    pub(crate) fn effective_limit(self) -> u16 {
        self.limit.min(self.max_limit)
    }

    #[inline]
    #[must_use]
    pub(crate) fn to_materialize_opts(self) -> ClusterPageMaterializeOpts {
        ClusterPageMaterializeOpts {
            offset: self.offset,
            limit: self.limit,
            max_limit: self.max_limit,
            sort: self.sort,
            description: self.description,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum RewritePolarity {
    Positive,
    Negated,
}

impl RewritePolarity {
    #[inline]
    const fn flip(self) -> Self {
        match self {
            Self::Positive => Self::Negated,
            Self::Negated => Self::Positive,
        }
    }
}

#[inline]
pub(crate) fn vault_supports_domain_arch<S: VaultStorage>(svc: &VaultService<S>) -> bool {
    let reader = svc.reader();
    reader.domain_sidecar().is_some() || reader.metadata().family_count() > 0
}

pub(crate) fn expr_contains_domain_arch(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Pred(FieldPredicate::DomainArch(_)) => true,
        FilterExpr::All
        | FilterExpr::Empty
        | FilterExpr::Pred(_)
        | FilterExpr::Abs(_)
        | FilterExpr::Handle(_)
        | FilterExpr::Bitmap(_) => false,
        FilterExpr::ClustersOf(inner)
        | FilterExpr::Chain(inner)
        | FilterExpr::Protein(inner)
        | FilterExpr::Not(inner) => expr_contains_domain_arch(inner),
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            children.iter().any(expr_contains_domain_arch)
        }
    }
}

fn combine_and(children: Vec<FilterExpr>) -> FilterExpr {
    let mut kept = Vec::with_capacity(children.len());
    for child in children {
        if child.is_empty() {
            return FilterExpr::Empty;
        }
        if !child.is_all() {
            kept.push(child);
        }
    }
    match kept.len() {
        0 => FilterExpr::All,
        1 => kept.pop().unwrap_or(FilterExpr::All),
        _ => FilterExpr::And(kept),
    }
}

fn combine_or(children: Vec<FilterExpr>) -> FilterExpr {
    let mut kept = Vec::with_capacity(children.len());
    for child in children {
        if child.is_all() {
            return FilterExpr::All;
        }
        if !child.is_empty() {
            kept.push(child);
        }
    }
    match kept.len() {
        0 => FilterExpr::Empty,
        1 => kept.pop().unwrap_or(FilterExpr::Empty),
        _ => FilterExpr::Or(kept),
    }
}

#[inline]
pub(crate) fn k3_simplify_not(expr: FilterExpr) -> FilterExpr {
    match expr {
        FilterExpr::All => FilterExpr::Empty,
        FilterExpr::Empty => FilterExpr::All,
        FilterExpr::Not(inner) => *inner,
        other => FilterExpr::Not(Box::new(other)),
    }
}

/// Closed 2-variant ADT for existential scope wrappers rewritten under Strong Kleene `K3`
/// (`Option<ExistentialK3Wrapper>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ExistentialK3Wrapper {
    ClustersOf = 1,
    Chain = 2,
}

const _: () = assert!(core::mem::size_of::<Option<ExistentialK3Wrapper>>() == 1);

impl ExistentialK3Wrapper {
    #[inline]
    pub(crate) fn wrap(self, inner: FilterExpr) -> FilterExpr {
        match self {
            Self::ClustersOf => FilterExpr::ClustersOf(Box::new(inner)),
            Self::Chain => FilterExpr::Chain(Box::new(inner)),
        }
    }
}

fn rewrite_scoped_wrapper_for_unannotated_arch(
    inner: &FilterExpr,
    polarity: RewritePolarity,
    wrapper: ExistentialK3Wrapper,
) -> FilterExpr {
    match polarity {
        RewritePolarity::Positive => {
            let l_inner =
                rewrite_expr_for_unannotated_domain_arch(inner, RewritePolarity::Positive);
            if l_inner.is_empty() {
                FilterExpr::Empty
            } else {
                wrapper.wrap(l_inner)
            }
        }
        RewritePolarity::Negated => {
            let f_inner = rewrite_expr_for_unannotated_domain_arch(inner, RewritePolarity::Negated);
            if f_inner.is_all() {
                FilterExpr::All
            } else if wrapper == ExistentialK3Wrapper::ClustersOf && f_inner.is_empty() {
                FilterExpr::Empty
            } else {
                FilterExpr::Not(Box::new(wrapper.wrap(k3_simplify_not(f_inner))))
            }
        }
    }
}

/// Kleene 3-valued logic rewrite for an unannotated federated vault lacking `.pdom` / Pfam indices
/// (`INV-FED-ARCH-PARTIAL-7`): every `DomainArch` leaf is Unknown (`⊥`), pushed inward via De
/// Morgan's laws so `NOT (arch = X)` evaluates to `Empty` rather than `All`.
pub(crate) fn rewrite_expr_for_unannotated_domain_arch(
    expr: &FilterExpr,
    polarity: RewritePolarity,
) -> FilterExpr {
    match expr {
        FilterExpr::Pred(FieldPredicate::DomainArch(_)) => FilterExpr::Empty,
        FilterExpr::All => match polarity {
            RewritePolarity::Positive => FilterExpr::All,
            RewritePolarity::Negated => FilterExpr::Empty,
        },
        FilterExpr::Empty => match polarity {
            RewritePolarity::Positive => FilterExpr::Empty,
            RewritePolarity::Negated => FilterExpr::All,
        },
        FilterExpr::Pred(_)
        | FilterExpr::Abs(_)
        | FilterExpr::Handle(_)
        | FilterExpr::Bitmap(_) => match polarity {
            RewritePolarity::Positive => expr.clone(),
            RewritePolarity::Negated => FilterExpr::Not(Box::new(expr.clone())),
        },
        FilterExpr::Not(inner) => rewrite_expr_for_unannotated_domain_arch(inner, polarity.flip()),
        FilterExpr::And(children) => {
            let rewritten = children
                .iter()
                .map(|c| rewrite_expr_for_unannotated_domain_arch(c, polarity))
                .collect();
            match polarity {
                RewritePolarity::Positive => combine_and(rewritten),
                RewritePolarity::Negated => combine_or(rewritten),
            }
        }
        FilterExpr::Or(children) => {
            let rewritten = children
                .iter()
                .map(|c| rewrite_expr_for_unannotated_domain_arch(c, polarity))
                .collect();
            match polarity {
                RewritePolarity::Positive => combine_or(rewritten),
                RewritePolarity::Negated => combine_and(rewritten),
            }
        }
        FilterExpr::ClustersOf(inner) => rewrite_scoped_wrapper_for_unannotated_arch(
            inner,
            polarity,
            ExistentialK3Wrapper::ClustersOf,
        ),
        FilterExpr::Chain(inner) => rewrite_scoped_wrapper_for_unannotated_arch(
            inner,
            polarity,
            ExistentialK3Wrapper::Chain,
        ),
        // On `.pvault` targets `FilterExpr::Protein(inner)` is an identity wrapper: push
        // Kleene-3VL rewriting transparently through it so `NOT protein(P)` preserves
        // `eval(NOT protein(P)) == eval(NOT (P))` in mixed-catalog `UNION`s.
        FilterExpr::Protein(inner) => rewrite_expr_for_unannotated_domain_arch(inner, polarity),
    }
}

fn prepare_federated_vault_exprs<S: VaultStorage>(
    svc_refs: &[FederatedVaultServiceRef<'_, S>],
    expr: &FilterExpr,
    float_precision: crate::dsl::FilterFloatPrecision,
) -> anyhow::Result<Option<Vec<FilterExpr>>> {
    if !expr_contains_domain_arch(expr) {
        return Ok(None);
    }
    let any_supports = svc_refs
        .iter()
        .any(|(_, svc)| vault_supports_domain_arch(svc));
    if !any_supports {
        anyhow::bail!(
            "Cannot evaluate domain architecture filter across federated vaults: none of the target vaults have a companion .pdom domain sidecar or Pfam family index."
        );
    }
    let per_vault_exprs = svc_refs
        .iter()
        .map(|(_, svc)| {
            if vault_supports_domain_arch(svc) {
                expr.clone()
            } else {
                let opt_cfg = crate::dsl::OptimizerConfig::for_vault(
                    svc.reader().has_curated_signal_peptide(),
                    float_precision,
                );
                let opt_expr = crate::dsl::optimize_filter_expr_with_config(expr, opt_cfg).expr;
                rewrite_expr_for_unannotated_domain_arch(&opt_expr, RewritePolarity::Positive)
            }
        })
        .collect();
    Ok(Some(per_vault_exprs))
}

#[inline]
fn resolve_vault_expr<'a>(
    per_vault_exprs: Option<&'a [FilterExpr]>,
    idx: usize,
    fallback: &'a FilterExpr,
) -> &'a FilterExpr {
    per_vault_exprs.and_then(|v| v.get(idx)).unwrap_or(fallback)
}

/// Evaluates a 4-tier [`MetadataFilterSpec`] across one or more named `.pvault` services (`rayon` parallel fan-out),
/// summing `matched_seq_count`, `matched_cluster_count`, `length_bucket_histogram`, `top_tax_ids`, and
/// `top_superkingdoms`, and materializing the globally ordered `[offset .. offset + limit)` sequence page
/// with `vault` provenance stamped on every record (`INV-FED-FILTER-1`, `INV-FED-SORT-ORDER-2`).
pub fn federated_filter_metadata_with_summary<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    spec: &MetadataFilterSpec,
) -> anyhow::Result<MetadataFilterSummaryDto> {
    let sort_chain = spec.page.effective_sort_chain();
    if services.is_empty() {
        return Ok(MetadataFilterSummaryDto {
            matched_seq_count: 0,
            matched_cluster_count: 0,
            offset: spec.page.offset,
            limit: spec.page.limit,
            sort: sort_chain.primary(),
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

    let svc_refs: Vec<FederatedVaultServiceRef<'_, S>> =
        services.iter().map(|(v, s)| (v.as_ref(), s)).collect();
    let per_vault_exprs =
        prepare_federated_vault_exprs(&svc_refs, &spec.expr, spec.float_precision())?;
    let summary_only_page = FilterPageRequest::summary_only()
        .with_sort(sort_chain.primary())
        .with_sort_chain(sort_chain)
        .with_histograms(FilterHistogramPolicy::SkipHistograms)
        .with_float_precision(spec.float_precision());
    let per_vault: Vec<(&str, &VaultService<S>, MetadataFilterReport)> = svc_refs
        .par_iter()
        .enumerate()
        .map(|(idx, &(vname, svc))| {
            let v_expr = resolve_vault_expr(per_vault_exprs.as_deref(), idx, &spec.expr);
            let vault_spec = MetadataFilterSpec::new(v_expr.clone()).with_page(summary_only_page);
            let report = svc.filter_metadata_with_summary(&vault_spec)?;
            Ok((vname, svc, report))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut summary = aggregate_federated_filter_summaries(
        &per_vault,
        spec.page,
        &spec.expr,
        per_vault_exprs.as_deref(),
    );
    summary.records = materialize_federated_seq_page(
        &per_vault,
        spec.page,
        Some(&spec.expr),
        per_vault_exprs.as_deref(),
    )?;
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
    let target_mode = QueryExplainTargetMode::from_execution_mode(spec.page.explain_mode);
    federated_explain_filter_metadata_with_mode(
        services,
        target_label,
        spec,
        raw_where,
        target_mode,
    )
}

/// Builds a federated `EXPLAIN` query plan across one or more named `.pvault` services under an
/// explicit [`QueryExplainTargetMode`] (`INV-EXPLAIN-ZERO-SCAN`, `INV-TRACK2-EXPLAIN-PARITY-3`).
pub fn federated_explain_filter_metadata_with_mode<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    target_label: Option<&str>,
    spec: &MetadataFilterSpec,
    raw_where: Option<&str>,
    target_mode: QueryExplainTargetMode,
) -> anyhow::Result<crate::dsl::QueryExplainPlanDto> {
    if services.len() == 1 {
        let (vname, svc) = &services[0];
        return Ok(svc.explain_filter_metadata_with_mode(
            spec,
            Some(vname.as_ref()),
            raw_where,
            target_mode,
        ));
    }
    if spec.expr.has_vault_local_ordinals() {
        anyhow::bail!(
            "Vault-local `family_id`, `cluster_id`, `seq_id`, or `@handle` filter requires a single concrete `.pvault` target (use symbolic `family` or `accession` for federated filtering)"
        );
    }
    let svc_refs: Vec<FederatedVaultServiceRef<'_, S>> =
        services.iter().map(|(v, s)| (v.as_ref(), s)).collect();
    let per_vault_exprs =
        prepare_federated_vault_exprs(&svc_refs, &spec.expr, spec.float_precision())?;
    let federated_vaults: Vec<crate::dsl::QueryExplainPlanDto> = svc_refs
        .iter()
        .enumerate()
        .map(|(idx, &(vname, svc))| {
            let v_expr = resolve_vault_expr(per_vault_exprs.as_deref(), idx, &spec.expr);
            let v_spec = MetadataFilterSpec::new(v_expr.clone()).with_page(spec.page);
            svc.explain_filter_metadata_with_mode(&v_spec, Some(vname), raw_where, target_mode)
        })
        .collect();
    let raw_str = raw_where
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| crate::dsl::format_filter_expr(&spec.expr), str::to_owned);
    if federated_vaults.is_empty() {
        return Ok(empty_federated_explain_plan(target_label, spec, raw_str));
    }

    let num_seqs: u64 = federated_vaults.iter().map(|v| v.num_seqs).sum();
    let num_clusters: u64 = federated_vaults.iter().map(|v| v.num_clusters).sum();
    let p3d_num_chains: u64 = federated_vaults
        .iter()
        .map(|v| v.p3d_num_chains)
        .max()
        .unwrap_or(0);
    let short_circuited_empty = federated_vaults.iter().all(|v| v.short_circuited_empty);
    let summary = summarize_federated_explain_strategy(
        &svc_refs,
        spec,
        &federated_vaults,
        short_circuited_empty,
    );
    let sort_plan = aggregate_federated_sort_plan(&federated_vaults);

    Ok(crate::dsl::QueryExplainPlanDto {
        vault: target_label.map(str::to_owned),
        float_precision: spec.float_precision(),
        num_seqs,
        num_clusters,
        p3d_num_chains,
        raw_where: raw_str,
        optimized_where: summary.optimized_where,
        short_circuited_empty,
        applied_rewrites: summary.applied_rewrites,
        inferred_len_bounds: summary.inferred_len_bounds,
        top_level_strategy: summary.top_level_strategy,
        fused_and: None,
        or_branches: Vec::new(),
        sort_plan,
        federated_vaults,
        truncated: false,
        total_or_branches: None,
        total_federated_vaults: None,
    })
}

struct FederatedExplainSummary {
    top_level_strategy: crate::dsl::ExplainTopLevelStrategy,
    optimized_where: String,
    applied_rewrites: u16,
    inferred_len_bounds: Option<[u16; 2]>,
}

fn empty_federated_explain_plan(
    target_label: Option<&str>,
    spec: &MetadataFilterSpec,
    raw_where: String,
) -> crate::dsl::QueryExplainPlanDto {
    crate::dsl::QueryExplainPlanDto {
        vault: target_label.map(str::to_owned),
        float_precision: spec.float_precision(),
        num_seqs: 0,
        num_clusters: 0,
        p3d_num_chains: 0,
        raw_where,
        optimized_where: crate::dsl::format_filter_expr(&spec.expr),
        short_circuited_empty: true,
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
    }
}

fn summarize_federated_explain_strategy<S: VaultStorage>(
    svc_refs: &[FederatedVaultServiceRef<'_, S>],
    spec: &MetadataFilterSpec,
    federated_vaults: &[crate::dsl::QueryExplainPlanDto],
    short_circuited_empty: bool,
) -> FederatedExplainSummary {
    let first = &federated_vaults[0];
    let homogeneous = federated_vaults.iter().all(|v| {
        v.short_circuited_empty == first.short_circuited_empty
            && v.optimized_where == first.optimized_where
            && v.top_level_strategy == first.top_level_strategy
            && v.applied_rewrites == first.applied_rewrites
            && v.inferred_len_bounds == first.inferred_len_bounds
    });
    if homogeneous {
        let top_level_strategy = if short_circuited_empty {
            crate::dsl::ExplainTopLevelStrategy::Empty
        } else {
            first.top_level_strategy
        };
        return FederatedExplainSummary {
            top_level_strategy,
            optimized_where: first.optimized_where.clone(),
            applied_rewrites: first.applied_rewrites,
            inferred_len_bounds: first.inferred_len_bounds,
        };
    }
    let any_curated_sp = svc_refs
        .iter()
        .any(|(_, s)| s.reader().has_curated_signal_peptide());
    let global_opt = crate::dsl::optimize_filter_expr_with_config(
        &spec.expr,
        crate::dsl::OptimizerConfig::for_vault(any_curated_sp, spec.float_precision()),
    );
    let top_level_strategy = if short_circuited_empty {
        crate::dsl::ExplainTopLevelStrategy::Empty
    } else {
        crate::dsl::ExplainTopLevelStrategy::FederatedHeterogeneous
    };
    FederatedExplainSummary {
        top_level_strategy,
        optimized_where: crate::dsl::format_filter_expr(&global_opt.expr),
        applied_rewrites: global_opt.applied_rewrites,
        inferred_len_bounds: global_opt
            .inferred_len_bounds
            .map(|iv| [iv.min(), iv.max()]),
    }
}

fn aggregate_federated_sort_plan(
    federated_vaults: &[crate::dsl::QueryExplainPlanDto],
) -> Option<crate::dsl::ExplainSortPlanDto> {
    let active_plans: Vec<&crate::dsl::ExplainSortPlanDto> = federated_vaults
        .iter()
        .filter(|v| !v.short_circuited_empty)
        .filter_map(|v| v.sort_plan.as_ref())
        .collect();
    let plans: Vec<&crate::dsl::ExplainSortPlanDto> = if active_plans.is_empty() {
        federated_vaults
            .iter()
            .filter_map(|v| v.sort_plan.as_ref())
            .collect()
    } else {
        active_plans
    };
    let first = *plans.first()?;
    let uses_stratified_hist256 = plans.iter().any(|p| p.uses_stratified_hist256);
    let or_top_k_pushdown_eligible = !federated_vaults.iter().all(|v| v.short_circuited_empty)
        && plans.iter().any(|p| p.or_top_k_pushdown_eligible);
    let tightened_sort_bounds = first.tightened_sort_bounds.clone().filter(|b| {
        plans
            .iter()
            .all(|p| p.tightened_sort_bounds.as_deref() == Some(b.as_str()))
    });
    Some(crate::dsl::ExplainSortPlanDto {
        sort_chain: first.sort_chain.clone(),
        uses_stratified_hist256,
        or_top_k_pushdown_eligible,
        tightened_sort_bounds,
    })
}

struct PerVaultClusterEval<'a, S: VaultStorage> {
    vname: &'a str,
    svc: &'a VaultService<S>,
    report: MetadataFilterReport,
    top_k_keys: Vec<(usize, RankedClusterKey)>,
}

fn filter_single_vault_clusters_with_summary<S: VaultStorage>(
    vname_str: &str,
    svc: &VaultService<S>,
    spec: &MetadataFilterSpec,
    cluster_page: FederatedClusterFilterPageRequest,
) -> anyhow::Result<(MetadataFilterSummaryDto, Vec<FilteredClusterRecordDto>)> {
    validate_federated_cluster_sort_window(cluster_page)?;
    let (bitmap, cluster_count_source) = svc
        .evaluate_filter_expr_with_cluster_count_and_precision(
            &spec.expr,
            spec.float_precision(),
        )?;
    let (mut clusters, exact_cnt_opt) = svc
        .materialize_filtered_cluster_page_with_opts(&bitmap, cluster_page.to_materialize_opts());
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
    let eff_limit = cluster_page.effective_limit();
    report.summary.offset = cluster_page.offset;
    report.summary.limit = eff_limit;
    let next_end = cluster_page
        .offset
        .saturating_add(u64::try_from(clusters.len()).unwrap_or(0));
    report.summary.has_more = eff_limit > 0 && next_end < report.summary.matched_cluster_count;
    Ok((report.summary, clusters))
}

/// Validates that a cluster-grouped pagination window (`offset + limit`) does not exceed
/// `MAX_SORT_WINDOW` (`50,000`) for non-ordinal cluster sorts (`INV-WHERE-CLUSTER-PROJECTION-2`).
pub fn validate_cluster_sort_window(
    offset: u64,
    limit: u16,
    sort: FilterClusterSortOrder,
) -> anyhow::Result<()> {
    let window = offset.saturating_add(u64::from(limit));
    if !sort.is_ordinal() && window > MAX_SORT_WINDOW {
        anyhow::bail!(
            "Cluster sorted pagination window (offset {} + limit {} = {}) exceeds MAX_SORT_WINDOW ({}) for sort='{}'; refine your WHERE filter or use cluster_id_asc or cluster_id_desc for deep pagination",
            offset,
            limit,
            window,
            MAX_SORT_WINDOW,
            sort.as_str()
        );
    }
    Ok(())
}

fn validate_federated_cluster_sort_window(
    cluster_page: FederatedClusterFilterPageRequest,
) -> anyhow::Result<()> {
    validate_cluster_sort_window(
        cluster_page.offset,
        cluster_page.effective_limit(),
        cluster_page.sort,
    )
}

/// Pre-evaluated per-vault `WHERE` bitmaps, summary counts, optional histograms, and per-vault
/// rewritten `FilterExpr`s for single-pass CLI `--all` streaming and federated ranking
/// (`INV-TRACK2-ZERO-COPY-STREAM-1`).
pub struct EvaluatedFederatedVaults<S: VaultStorage> {
    pub per_vault: Vec<(String, VaultService<S>, MetadataFilterReport)>,
    pub per_vault_exprs: Option<Vec<FilterExpr>>,
    pub matched_seq_count: u64,
    pub matched_cluster_count: u64,
    pub histograms: Option<(Vec<u64>, Vec<TaxonCountDto>, Vec<TaxonCountDto>)>,
}

fn evaluate_single_vault_bitmap_with_summary<S: VaultStorage>(
    vname: &str,
    svc: &VaultService<S>,
    spec: &MetadataFilterSpec,
    include_histograms: bool,
) -> anyhow::Result<EvaluatedFederatedVaults<S>> {
    let summary_page = FilterPageRequest::summary_only()
        .with_float_precision(spec.float_precision())
        .with_histograms(if include_histograms {
            FilterHistogramPolicy::IncludeHistograms
        } else {
            FilterHistogramPolicy::SkipHistograms
        });
    let single_spec = MetadataFilterSpec::new(spec.expr.clone()).with_page(summary_page);
    let report = svc.filter_metadata_with_summary(&single_spec)?;
    let matched_seq_count = report.summary.matched_seq_count;
    let matched_cluster_count = report.summary.matched_cluster_count;
    let histograms = include_histograms.then(|| {
        (
            report
                .summary
                .length_bucket_histogram
                .iter()
                .map(|&c| u64::from(c))
                .collect(),
            report.summary.top_tax_ids.clone(),
            report.summary.top_superkingdoms.clone(),
        )
    });
    Ok(EvaluatedFederatedVaults {
        per_vault: vec![(vname.to_owned(), svc.clone(), report)],
        per_vault_exprs: None,
        matched_seq_count,
        matched_cluster_count,
        histograms,
    })
}

/// Evaluates `spec.expr` strictly once across one or more named `.pvault` targets — enforcing
/// vault-local ordinal rejection on federated `UNION` targets and Kleene 3-valued `.pdom` `arch`
/// rewriting (`INV-FED-ARCH-PARTIAL-7`, `INV-TRACK2-ZERO-COPY-STREAM-1`).
pub fn federated_evaluate_vault_bitmaps_with_summary<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    spec: &MetadataFilterSpec,
    include_histograms: bool,
) -> anyhow::Result<EvaluatedFederatedVaults<S>> {
    if services.is_empty() {
        return Ok(EvaluatedFederatedVaults {
            per_vault: Vec::new(),
            per_vault_exprs: None,
            matched_seq_count: 0,
            matched_cluster_count: 0,
            histograms: include_histograms
                .then(|| (vec![0u64; LengthBucket::COUNT], Vec::new(), Vec::new())),
        });
    }
    if services.len() == 1 {
        let (vname, svc) = &services[0];
        return evaluate_single_vault_bitmap_with_summary(
            vname.as_ref(),
            svc,
            spec,
            include_histograms,
        );
    }
    if spec.expr.has_vault_local_ordinals() {
        anyhow::bail!(
            "Vault-local `family_id`, `cluster_id`, `seq_id`, or `@handle` filter requires a single concrete `.pvault` target (use symbolic `family` or `accession` for federated filtering)"
        );
    }

    let svc_refs: Vec<FederatedVaultServiceRef<'_, S>> =
        services.iter().map(|(v, s)| (v.as_ref(), s)).collect();
    let per_vault_exprs =
        prepare_federated_vault_exprs(&svc_refs, &spec.expr, spec.float_precision())?;
    let summary_only_page = FilterPageRequest::summary_only()
        .with_histograms(FilterHistogramPolicy::SkipHistograms)
        .with_float_precision(spec.float_precision());
    let per_vault: Vec<(String, VaultService<S>, MetadataFilterReport)> = svc_refs
        .par_iter()
        .enumerate()
        .map(|(idx, &(vname, svc))| {
            let v_expr = resolve_vault_expr(per_vault_exprs.as_deref(), idx, &spec.expr);
            let vault_spec = MetadataFilterSpec::new(v_expr.clone()).with_page(summary_only_page);
            let report = svc.filter_metadata_with_summary(&vault_spec)?;
            Ok((vname.to_owned(), svc.clone(), report))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let per_vault_refs: Vec<(&str, &VaultService<S>, MetadataFilterReport)> = per_vault
        .iter()
        .map(|(v, s, r)| (v.as_str(), s, r.clone()))
        .collect();
    let agg_page = FilterPageRequest::summary_only()
        .with_float_precision(spec.float_precision())
        .with_histograms(if include_histograms {
            FilterHistogramPolicy::IncludeHistograms
        } else {
            FilterHistogramPolicy::SkipHistograms
        });
    let summary = aggregate_federated_filter_summaries(
        &per_vault_refs,
        agg_page,
        &spec.expr,
        per_vault_exprs.as_deref(),
    );
    let histograms = include_histograms.then(|| {
        (
            summary
                .length_bucket_histogram
                .iter()
                .map(|&c| u64::from(c))
                .collect(),
            summary.top_tax_ids,
            summary.top_superkingdoms,
        )
    });
    Ok(EvaluatedFederatedVaults {
        per_vault,
        per_vault_exprs,
        matched_seq_count: summary.matched_seq_count,
        matched_cluster_count: summary.matched_cluster_count,
        histograms,
    })
}

/// Materializes a globally ordered `[page.offset .. page.offset + page.limit)` sequence page from
/// pre-evaluated per-vault bitmaps without re-evaluating `WHERE` (`INV-TRACK2-ZERO-COPY-STREAM-1`).
pub fn federated_materialize_seq_page_from_bitmaps<S: VaultStorage>(
    eval: &EvaluatedFederatedVaults<S>,
    page: FilterPageRequest,
    fallback_expr: &FilterExpr,
) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
    crate::dsl::eval::validate_sort_chain_window(page, page.effective_sort_chain())?;
    if eval.per_vault.is_empty() || page.limit == 0 {
        return Ok(Vec::new());
    }
    if eval.per_vault.len() == 1 {
        let (vname, svc, report) = &eval.per_vault[0];
        let mut records =
            svc.materialize_filter_page_with_expr(&report.bitmap, page, Some(fallback_expr))?;
        for rec in &mut records {
            rec.vault = Some(vname.clone());
        }
        return Ok(records);
    }
    let refs: Vec<VaultBitmapRef<'_, S>> = eval
        .per_vault
        .iter()
        .map(|(v, s, r)| (v.as_str(), s, &r.bitmap))
        .collect();
    materialize_federated_seq_page_from_bitmaps(
        &refs,
        page,
        Some(fallback_expr),
        eval.per_vault_exprs.as_deref(),
    )
}

/// Materializes a globally ordered cluster page from pre-evaluated per-vault bitmaps without
/// re-evaluating `WHERE` (`INV-TRACK2-ZERO-COPY-STREAM-1`, `INV-FED-SORT-KEY-THEN-MATERIALIZE`).
pub fn federated_materialize_cluster_page_from_bitmaps<S: VaultStorage>(
    eval: &EvaluatedFederatedVaults<S>,
    cluster_page: FederatedClusterFilterPageRequest,
) -> anyhow::Result<Vec<FilteredClusterRecordDto>> {
    validate_federated_cluster_sort_window(cluster_page)?;
    let eff_limit = cluster_page.effective_limit();
    if eval.per_vault.is_empty() || eff_limit == 0 {
        return Ok(Vec::new());
    }
    if eval.per_vault.len() == 1 {
        let (vname, svc, report) = &eval.per_vault[0];
        let mut clusters = svc
            .materialize_filtered_cluster_page_with_opts(
                &report.bitmap,
                cluster_page.to_materialize_opts(),
            )
            .0;
        for c in &mut clusters {
            c.vault = Some(vname.clone());
        }
        return Ok(clusters);
    }
    if cluster_page.sort.is_ordinal() {
        let per_vault_refs: Vec<(&str, &VaultService<S>, MetadataFilterReport)> = eval
            .per_vault
            .iter()
            .map(|(v, s, r)| (v.as_str(), s, r.clone()))
            .collect();
        return Ok(materialize_ordinal_cluster_page(
            &per_vault_refs,
            cluster_page.offset,
            usize::from(eff_limit),
            cluster_page.sort,
            cluster_page.description,
        ));
    }
    let svc_refs: Vec<FederatedVaultServiceRef<'_, S>> = eval
        .per_vault
        .iter()
        .map(|(v, s, _)| (v.as_str(), s))
        .collect();
    let window_k = usize::try_from(cluster_page.offset.saturating_add(u64::from(eff_limit)))
        .unwrap_or(usize::MAX)
        .min(usize::try_from(MAX_SORT_WINDOW).unwrap_or(usize::MAX));
    let merged_keys: Vec<(usize, RankedClusterKey)> = eval
        .per_vault
        .par_iter()
        .enumerate()
        .map(|(v_rank, (_, svc, report))| {
            if report.bitmap.is_empty() {
                return Vec::new();
            }
            let (keys, _) = svc.select_ranked_cluster_top_k_keys_with_count(
                &report.bitmap,
                window_k,
                cluster_page.sort,
            );
            keys.into_iter().map(|k| (v_rank, k)).collect()
        })
        .reduce(Vec::new, |mut acc, mut rhs| {
            acc.append(&mut rhs);
            acc
        });
    Ok(materialize_ranked_cluster_winners(
        &svc_refs,
        merged_keys,
        cluster_page,
    ))
}

/// Evaluates a 4-tier [`MetadataFilterSpec`] across one or more named `.pvault` services and projects
/// the matching clusters into a paginated slice of [`FilteredClusterRecordDto`] alongside the merged
/// [`MetadataFilterSummaryDto`] (`INV-WHERE-CLUSTER-PROJECTION-2`, `INV-FED-SORT-KEY-THEN-MATERIALIZE`).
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
    validate_federated_cluster_sort_window(cluster_page)?;
    let eff_limit = cluster_page.effective_limit();
    let window_k = usize::try_from(cluster_page.offset.saturating_add(u64::from(eff_limit)))
        .unwrap_or(usize::MAX)
        .min(usize::try_from(MAX_SORT_WINDOW).unwrap_or(usize::MAX));

    let svc_refs: Vec<FederatedVaultServiceRef<'_, S>> =
        services.iter().map(|(v, s)| (v.as_ref(), s)).collect();
    let per_vault_exprs =
        prepare_federated_vault_exprs(&svc_refs, &spec.expr, spec.float_precision())?;
    let summary_page = FilterPageRequest::summary_only()
        .with_histograms(FilterHistogramPolicy::SkipHistograms)
        .with_float_precision(spec.float_precision());
    let per_vault_evals: Vec<PerVaultClusterEval<'_, S>> = svc_refs
        .par_iter()
        .enumerate()
        .map(|(v_rank, &(vname_str, svc))| {
            let v_expr = resolve_vault_expr(per_vault_exprs.as_deref(), v_rank, &spec.expr);
            let (bitmap, cluster_count_source) = svc
                .evaluate_filter_expr_with_cluster_count_and_precision(
                    v_expr,
                    spec.float_precision(),
                )?;
            let (top_k_keys, exact_cnt_opt) =
                if eff_limit > 0 && !cluster_page.sort.is_ordinal() && !bitmap.is_empty() {
                    let (keys, cnt_opt) = svc.select_ranked_cluster_top_k_keys_with_count(
                        &bitmap,
                        window_k,
                        cluster_page.sort,
                    );
                    (keys.into_iter().map(|k| (v_rank, k)).collect(), cnt_opt)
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
                top_k_keys,
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let per_vault: Vec<(&str, &VaultService<S>, MetadataFilterReport)> = per_vault_evals
        .iter()
        .map(|e| (e.vname, e.svc, e.report.clone()))
        .collect();
    let mut summary = aggregate_federated_filter_summaries(
        &per_vault,
        FilterPageRequest::new(cluster_page.offset, eff_limit, FilterSortOrder::SeqIdAsc)
            .with_histograms(spec.page.histograms),
        &spec.expr,
        per_vault_exprs.as_deref(),
    );
    let clusters = if eff_limit == 0 {
        Vec::new()
    } else if cluster_page.sort.is_ordinal() {
        materialize_ordinal_cluster_page(
            &per_vault,
            cluster_page.offset,
            usize::from(eff_limit),
            cluster_page.sort,
            cluster_page.description,
        )
    } else {
        merge_and_materialize_ranked_cluster_keys(&svc_refs, &per_vault_evals, cluster_page)
    };
    let next_end = cluster_page
        .offset
        .saturating_add(u64::try_from(clusters.len()).unwrap_or(0));
    summary.has_more = eff_limit > 0 && next_end < summary.matched_cluster_count;
    Ok((summary, clusters))
}

/// Summary-free single-pass bounded cluster materialization across one or more `.pvault` services
/// (`INV-TRACK2-ZERO-COPY-STREAM-1`, `INV-FED-SORT-KEY-THEN-MATERIALIZE`).
pub fn federated_materialize_filtered_cluster_page<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    spec: &MetadataFilterSpec,
    cluster_page: FederatedClusterFilterPageRequest,
) -> anyhow::Result<Vec<FilteredClusterRecordDto>> {
    validate_federated_cluster_sort_window(cluster_page)?;
    if services.is_empty() {
        return Ok(Vec::new());
    }
    if services.len() == 1 {
        let (vname, svc) = &services[0];
        svc.validate_scoped_bitmaps(&spec.expr)?;
        if cluster_page.effective_limit() == 0 {
            return Ok(Vec::new());
        }
        let vname_str = vname.as_ref();
        let bitmap = svc.evaluate_filter_expr_with_precision(&spec.expr, spec.float_precision())?;
        let (mut clusters, _) = svc.materialize_filtered_cluster_page_with_opts(
            &bitmap,
            cluster_page.to_materialize_opts(),
        );
        for c in &mut clusters {
            c.vault = Some(vname_str.to_owned());
        }
        return Ok(clusters);
    }
    if spec.expr.has_vault_local_ordinals() {
        anyhow::bail!(
            "Vault-local `family_id`, `cluster_id`, `seq_id`, or `@handle` filter requires a single concrete `.pvault` target"
        );
    }
    let eff_limit = cluster_page.effective_limit();
    if eff_limit == 0 {
        return Ok(Vec::new());
    }
    let svc_refs: Vec<FederatedVaultServiceRef<'_, S>> =
        services.iter().map(|(v, s)| (v.as_ref(), s)).collect();
    let per_vault_exprs =
        prepare_federated_vault_exprs(&svc_refs, &spec.expr, spec.float_precision())?;

    if cluster_page.sort.is_ordinal() {
        let per_vault_bm: Vec<(&str, &VaultService<S>, RoaringBitmap)> = svc_refs
            .par_iter()
            .enumerate()
            .map(|(idx, &(vname, svc))| {
                let v_expr = resolve_vault_expr(per_vault_exprs.as_deref(), idx, &spec.expr);
                let bm = svc.evaluate_filter_expr_with_precision(v_expr, spec.float_precision())?;
                Ok((vname, svc, bm))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        return Ok(materialize_ordinal_cluster_page_from_bitmaps(
            &per_vault_bm,
            cluster_page.offset,
            usize::from(eff_limit),
            cluster_page.sort,
            cluster_page.description,
        ));
    }

    let window_k = usize::try_from(cluster_page.offset.saturating_add(u64::from(eff_limit)))
        .unwrap_or(usize::MAX)
        .min(usize::try_from(MAX_SORT_WINDOW).unwrap_or(usize::MAX));
    let merged_keys: Vec<(usize, RankedClusterKey)> = svc_refs
        .par_iter()
        .enumerate()
        .map(|(v_rank, &(_, svc))| -> anyhow::Result<Vec<_>> {
            let v_expr = resolve_vault_expr(per_vault_exprs.as_deref(), v_rank, &spec.expr);
            let bm = svc.evaluate_filter_expr_with_precision(v_expr, spec.float_precision())?;
            if bm.is_empty() {
                return Ok(Vec::new());
            }
            let (keys, _) =
                svc.select_ranked_cluster_top_k_keys_with_count(&bm, window_k, cluster_page.sort);
            Ok(keys.into_iter().map(|k| (v_rank, k)).collect())
        })
        .try_reduce(Vec::new, |mut acc, mut rhs| {
            acc.append(&mut rhs);
            Ok(acc)
        })?;
    Ok(materialize_ranked_cluster_winners(
        &svc_refs,
        merged_keys,
        cluster_page,
    ))
}

/// Summary-free single-pass bounded cluster centroid FASTA export across one or more `.pvault`
/// services (`INV-TRACK2-ZERO-COPY-STREAM-1`).
pub fn federated_export_filtered_cluster_fasta<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    spec: &MetadataFilterSpec,
    cluster_page: FederatedClusterFilterPageRequest,
) -> anyhow::Result<Vec<u8>> {
    let clusters = federated_materialize_filtered_cluster_page(services, spec, cluster_page)?;
    if clusters.is_empty() {
        return Ok(Vec::new());
    }
    let svc_refs: Vec<FederatedVaultServiceRef<'_, S>> =
        services.iter().map(|(v, s)| (v.as_ref(), s)).collect();
    Ok(encode_cluster_centroid_fasta(&svc_refs, &clusters))
}

/// Encodes materialized [`FilteredClusterRecordDto`] centroid sequences into FASTA bytes.
#[must_use]
pub fn encode_cluster_centroid_fasta<S: VaultStorage>(
    svc_refs: &[FederatedVaultServiceRef<'_, S>],
    clusters: &[FilteredClusterRecordDto],
) -> Vec<u8> {
    use std::io::Write as _;
    let mut fasta_out = Vec::with_capacity(clusters.len().min(512) * 256 + 128);
    let mut scratch: Vec<Residue> = Vec::with_capacity(512);
    for c in clusters {
        let svc_idx = if svc_refs.len() == 1 {
            0
        } else if let Some(vname) = c.vault.as_deref() {
            svc_refs.iter().position(|(n, _)| *n == vname).unwrap_or(0)
        } else {
            0
        };
        let Some((_, svc)) = svc_refs.get(svc_idx) else {
            continue;
        };
        let Some(sid) = SeqId::new(c.centroid_seq_id) else {
            continue;
        };
        scratch.clear();
        let Ok(seq) = svc.reader().decode_sequence(sid) else {
            continue;
        };
        scratch.extend_from_slice(&seq);
        let _ = write!(
            fasta_out,
            ">{} cluster_id={} members={} matched={}",
            c.centroid_accession, c.cluster_id, c.member_count, c.matched_member_count
        );
        if !c.centroid_description.is_empty() {
            fasta_out.push(b' ');
            fasta_out.extend_from_slice(c.centroid_description.as_bytes());
        }
        fasta_out.push(b'\n');
        for &r in &scratch {
            fasta_out.push(r.to_ascii_upper());
        }
        fasta_out.push(b'\n');
    }
    fasta_out
}

/// Evaluates `spec.expr` across `services` and materializes `[page.offset .. page.offset + page.limit)`
/// [`FilteredSeqRecordDto`] records (with `vault` provenance) for TSV/JSON export.
pub fn federated_materialize_filtered_seq_page<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    spec: &MetadataFilterSpec,
    page: FilterPageRequest,
) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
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
    crate::dsl::eval::validate_sort_chain_window(page, page.effective_sort_chain())?;
    if page.limit == 0 {
        return Ok(Vec::new());
    }
    let svc_refs: Vec<FederatedVaultServiceRef<'_, S>> =
        services.iter().map(|(v, s)| (v.as_ref(), s)).collect();
    let per_vault_exprs =
        prepare_federated_vault_exprs(&svc_refs, &spec.expr, page.float_precision)?;
    let sort_chain = page.effective_sort_chain();
    let primary = sort_chain.primary();
    let is_ordinal = sort_chain.len() == 1
        && matches!(
            primary,
            FilterSortOrder::SeqIdAsc | FilterSortOrder::SeqIdDesc
        );
    if !is_ordinal && !sort_chain.requires_exact_float_refinement(page.float_precision) {
        let merged = select_federated_metric_ranked_entries_for_expr(
            &svc_refs,
            &spec.expr,
            per_vault_exprs.as_deref(),
            page,
            primary,
        )?;
        return Ok(materialize_metric_seq_page_from_merged(
            &svc_refs,
            &merged,
            page,
            usize::from(page.limit),
        ));
    }

    let per_vault_bm: Vec<(&str, &VaultService<S>, RoaringBitmap)> = svc_refs
        .par_iter()
        .enumerate()
        .map(|(idx, &(vname, svc))| {
            let v_expr = resolve_vault_expr(per_vault_exprs.as_deref(), idx, &spec.expr);
            let bm = svc.evaluate_filter_expr_with_precision(v_expr, page.float_precision)?;
            Ok((vname, svc, bm))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let refs: Vec<(&str, &VaultService<S>, &RoaringBitmap)> =
        per_vault_bm.iter().map(|(v, s, bm)| (*v, *s, bm)).collect();

    materialize_federated_seq_page_from_bitmaps(
        &refs,
        page,
        Some(&spec.expr),
        per_vault_exprs.as_deref(),
    )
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
    crate::dsl::eval::validate_sort_chain_window(page, page.effective_sort_chain())?;
    if services.is_empty() {
        return Ok(Vec::new());
    }
    if services.len() == 1 {
        let (vname, svc) = &services[0];
        svc.validate_scoped_bitmaps(&spec.expr)?;
        if page.limit == 0 {
            return Ok(Vec::new());
        }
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
    if page.limit == 0 {
        return Ok(Vec::new());
    }

    let svc_refs: Vec<FederatedVaultServiceRef<'_, S>> =
        services.iter().map(|(v, s)| (v.as_ref(), s)).collect();
    let per_vault_exprs =
        prepare_federated_vault_exprs(&svc_refs, &spec.expr, page.float_precision)?;
    let sort_chain = page.effective_sort_chain();
    let primary = sort_chain.primary();
    let is_ordinal = sort_chain.len() == 1
        && matches!(
            primary,
            FilterSortOrder::SeqIdAsc | FilterSortOrder::SeqIdDesc
        );
    if !is_ordinal && !sort_chain.requires_exact_float_refinement(page.float_precision) {
        let selections = select_federated_metric_vault_raw_ids(
            &svc_refs,
            &spec.expr,
            per_vault_exprs.as_deref(),
            page,
            primary,
        )?;
        return Ok(encode_fasta_selections(&svc_refs, selections));
    }

    let per_vault_bm: Vec<(&str, &VaultService<S>, RoaringBitmap)> = svc_refs
        .par_iter()
        .enumerate()
        .map(|(idx, &(vname, svc))| {
            let v_expr = resolve_vault_expr(per_vault_exprs.as_deref(), idx, &spec.expr);
            let bm = svc.evaluate_filter_expr_with_precision(v_expr, page.float_precision)?;
            Ok((vname, svc, bm))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let refs: Vec<(&str, &VaultService<S>, &RoaringBitmap)> =
        per_vault_bm.iter().map(|(v, s, bm)| (*v, *s, bm)).collect();
    let selections =
        select_federated_vault_raw_ids(&refs, page, Some(&spec.expr), per_vault_exprs.as_deref())?;
    Ok(encode_fasta_selections(&svc_refs, selections))
}

struct FaginVaultTaxState {
    top_entries: Vec<(u32, String, u64)>,
    top_map: HashMap<u32, u64>,
    exhausted: bool,
    floor_count: u64,
    tax_dir_count: usize,
}

fn probe_vault_tax_state<S: VaultStorage>(
    svc: &VaultService<S>,
    bm: &RoaringBitmap,
    probe_l: usize,
    sk_limit: usize,
) -> (
    FaginVaultTaxState,
    Vec<pvault_storage::metadata::TaxonSummaryEntry>,
) {
    let meta = svc.reader().metadata();
    let tax_dir_count = meta.tax_count();
    if bm.is_empty() || tax_dir_count == 0 {
        return (
            FaginVaultTaxState {
                top_entries: Vec::new(),
                top_map: HashMap::new(),
                exhausted: true,
                floor_count: 0,
                tax_dir_count,
            },
            Vec::new(),
        );
    }
    let effective_l = probe_l.min(tax_dir_count);
    let summary = meta.tax_and_superkingdom_summary_for_bitmap(bm, effective_l, sk_limit);
    let exhausted = summary.top_taxa.len() < effective_l || effective_l >= tax_dir_count;
    let floor_count = if exhausted {
        0
    } else {
        summary.top_taxa.last().map_or(0, |e| e.count)
    };
    let mut top_entries = Vec::with_capacity(summary.top_taxa.len());
    let mut top_map = HashMap::with_capacity(summary.top_taxa.len());
    for entry in summary.top_taxa {
        let raw_tid = entry.tax_id.get();
        top_map.insert(raw_tid, entry.count);
        top_entries.push((raw_tid, entry.label, entry.count));
    }
    (
        FaginVaultTaxState {
            top_entries,
            top_map,
            exhausted,
            floor_count,
            tax_dir_count,
        },
        summary.top_superkingdoms,
    )
}

fn evaluate_new_fagin_candidates<S: VaultStorage>(
    active: &[(&VaultService<S>, &RoaringBitmap)],
    states: &[FaginVaultTaxState],
    evaluated: &mut BTreeMap<u32, (String, u64)>,
) {
    for state in states {
        for (tax_id, label, _) in &state.top_entries {
            if evaluated.contains_key(tax_id) {
                continue;
            }
            let mut total = 0u64;
            for (u_idx, (svc, bm)) in active.iter().enumerate() {
                if let Some(&cnt) = states[u_idx].top_map.get(tax_id) {
                    total = total.saturating_add(cnt);
                } else if !states[u_idx].exhausted
                    && let Some(tid) = TaxId::new(*tax_id)
                    && let Some(tax_bm) = svc.reader().metadata().bitmap_for_tax_arc(tid)
                {
                    total = total.saturating_add(bm.intersection_len(tax_bm.as_ref()));
                }
            }
            evaluated.insert(*tax_id, (label.clone(), total));
        }
    }
}

fn fagin_top5_certified(evaluated: &BTreeMap<u32, (String, u64)>, upper_bound: u64) -> bool {
    if upper_bound == 0 {
        return true;
    }
    if evaluated.len() < 5 {
        return false;
    }
    let mut top5 = [0u64; 5];
    for &(_, count) in evaluated.values() {
        if count > top5[4] {
            top5[4] = count;
            let mut idx = 4usize;
            while idx > 0 && top5[idx] > top5[idx - 1] {
                top5.swap(idx, idx - 1);
                idx -= 1;
            }
        }
    }
    top5[4] > upper_bound
}

/// Computes exact global `top_tax_ids` (Top-5) and `top_superkingdoms` (Top-4) across federated
/// vaults using a tie-safe Fagin threshold stopping bound (`INV-FED-TAX-EXACT-8`).
fn compute_federated_fagin_tax_summary<S: VaultStorage>(
    per_vault: &[(&str, &VaultService<S>, MetadataFilterReport)],
) -> (Vec<TaxonCountDto>, Vec<TaxonCountDto>) {
    const INITIAL_PROBE_L: usize = 16;
    const MAX_SUPERKINGDOM_SLOTS: usize = 8;
    const EXPANSION_LADDER: [usize; 4] = [64, 256, 1_024, 4_096];

    let active: Vec<(&VaultService<S>, &RoaringBitmap)> = per_vault
        .iter()
        .filter(|(_, svc, report)| {
            !report.bitmap.is_empty() && svc.reader().metadata().tax_count() > 0
        })
        .map(|(_, svc, report)| (*svc, &report.bitmap))
        .collect();
    if active.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let initial: Vec<(
        FaginVaultTaxState,
        Vec<pvault_storage::metadata::TaxonSummaryEntry>,
    )> = active
        .par_iter()
        .map(|&(svc, bm)| probe_vault_tax_state(svc, bm, INITIAL_PROBE_L, MAX_SUPERKINGDOM_SLOTS))
        .collect();

    let mut states = Vec::with_capacity(initial.len());
    let mut sk_map: BTreeMap<u32, (String, u64)> = BTreeMap::new();
    for (state, sks) in initial {
        states.push(state);
        for sk in sks {
            let entry = sk_map
                .entry(sk.tax_id.get())
                .or_insert_with(|| (sk.label, 0));
            entry.1 = entry.1.saturating_add(sk.count);
        }
    }

    let mut evaluated: BTreeMap<u32, (String, u64)> = BTreeMap::new();
    evaluate_new_fagin_candidates(&active, &states, &mut evaluated);

    let max_tax_dir = states.iter().map(|s| s.tax_dir_count).max().unwrap_or(0);
    let mut upper_bound: u64 = states
        .iter()
        .map(|s| s.floor_count)
        .fold(0u64, u64::saturating_add);

    for probe_l in EXPANSION_LADDER
        .into_iter()
        .chain(std::iter::once(max_tax_dir))
    {
        if fagin_top5_certified(&evaluated, upper_bound) {
            break;
        }
        if probe_l <= INITIAL_PROBE_L {
            continue;
        }
        let refreshed: Vec<(usize, FaginVaultTaxState)> = active
            .par_iter()
            .enumerate()
            .filter(|(idx, _)| !states[*idx].exhausted)
            .map(|(idx, &(svc, bm))| (idx, probe_vault_tax_state(svc, bm, probe_l, 0).0))
            .collect();
        if refreshed.is_empty() {
            break;
        }
        for (idx, state) in refreshed {
            states[idx] = state;
        }
        evaluate_new_fagin_candidates(&active, &states, &mut evaluated);
        upper_bound = states
            .iter()
            .map(|s| s.floor_count)
            .fold(0u64, u64::saturating_add);
    }

    let top_tax_ids = finalize_top_taxon_counts(evaluated, 5);
    let top_superkingdoms = finalize_top_taxon_counts(sk_map, 4);
    (top_tax_ids, top_superkingdoms)
}

fn aggregate_federated_filter_summaries<S: VaultStorage>(
    per_vault: &[(&str, &VaultService<S>, MetadataFilterReport)],
    page: FilterPageRequest,
    fallback_expr: &FilterExpr,
    per_vault_exprs: Option<&[FilterExpr]>,
) -> MetadataFilterSummaryDto {
    let mut matched_seq_count = 0u64;
    let mut matched_cluster_count = 0u64;

    for (_, _, report) in per_vault {
        matched_seq_count = matched_seq_count.saturating_add(report.summary.matched_seq_count);
        matched_cluster_count =
            matched_cluster_count.saturating_add(report.summary.matched_cluster_count);
    }

    let (length_bucket_histogram, top_tax_ids, top_superkingdoms) =
        if page.histograms == FilterHistogramPolicy::IncludeHistograms {
            let per_vault_len_hists: Vec<[u32; LengthBucket::COUNT]> = per_vault
                .par_iter()
                .enumerate()
                .map(|(idx, (_, svc, report))| {
                    if report.bitmap.is_empty() {
                        return [0u32; LengthBucket::COUNT];
                    }
                    let v_expr = resolve_vault_expr(per_vault_exprs, idx, fallback_expr);
                    DslEval::new(
                        *svc,
                        crate::dsl::eval::EvalContext::new(page.float_precision),
                    )
                    .compute_length_bucket_histogram(&report.bitmap, Some(v_expr))
                })
                .collect();
            let mut merged_len = [0u32; LengthBucket::COUNT];
            for hist in per_vault_len_hists {
                for (dst, src) in merged_len.iter_mut().zip(hist) {
                    *dst = dst.saturating_add(src);
                }
            }
            let (top_tax, top_sk) = compute_federated_fagin_tax_summary(per_vault);
            (merged_len, top_tax, top_sk)
        } else {
            ([0u32; LengthBucket::COUNT], Vec::new(), Vec::new())
        };

    MetadataFilterSummaryDto {
        matched_seq_count,
        matched_cluster_count,
        offset: page.offset,
        limit: page.limit,
        sort: page.effective_sort_chain().primary(),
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
    per_vault_exprs: Option<&[FilterExpr]>,
) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
    let refs: Vec<VaultBitmapRef<'_, S>> = per_vault
        .iter()
        .map(|(v, s, r)| (*v, *s, &r.bitmap))
        .collect();
    materialize_federated_seq_page_from_bitmaps(&refs, page, expr, per_vault_exprs)
}

fn materialize_federated_seq_page_from_bitmaps<S: VaultStorage>(
    per_vault: &[VaultBitmapRef<'_, S>],
    page: FilterPageRequest,
    expr: Option<&FilterExpr>,
    per_vault_exprs: Option<&[FilterExpr]>,
) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
    let sort_chain = page.effective_sort_chain();
    crate::dsl::eval::validate_sort_chain_window(page, sort_chain)?;
    if page.limit == 0 {
        return Ok(Vec::new());
    }
    let take_limit = usize::from(page.limit);
    let primary = sort_chain.primary();

    match primary {
        FilterSortOrder::SeqIdAsc if sort_chain.len() == 1 => materialize_ordinal_seq_page(
            per_vault.iter(),
            page.offset,
            take_limit,
            FilterSortOrder::SeqIdAsc,
            page.projection,
            page.float_precision,
        ),
        FilterSortOrder::SeqIdDesc if sort_chain.len() == 1 => materialize_ordinal_seq_page(
            per_vault.iter().rev(),
            page.offset,
            take_limit,
            FilterSortOrder::SeqIdDesc,
            page.projection,
            page.float_precision,
        ),
        sort => {
            materialize_metric_seq_page(per_vault, page, take_limit, sort, expr, per_vault_exprs)
        }
    }
}

fn materialize_ordinal_seq_page<'a, S, I>(
    iter: I,
    offset: u64,
    take_limit: usize,
    sort: FilterSortOrder,
    projection: crate::dsl::FilterRecordProjection,
    float_precision: crate::dsl::FilterFloatPrecision,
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
        let local_page = FilterPageRequest::new(remaining_skip, local_limit, sort)
            .with_projection(projection)
            .with_float_precision(float_precision);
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
    Ok(FilterPageRequest::new(0, local_k, sort)
        .with_sort_chain(page.effective_sort_chain())
        .with_float_precision(page.float_precision))
}

fn sort_federated_ranked_entries(
    mut merged: Vec<(usize, RankedMultiKeySeqId)>,
) -> Vec<(usize, RankedMultiKeySeqId)> {
    merged.sort_unstable_by(|(rank_a, a), (rank_b, b)| {
        a.ranks
            .cmp(&b.ranks)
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
    per_vault_exprs: Option<&[FilterExpr]>,
) -> anyhow::Result<Vec<(usize, RankedMultiKeySeqId)>> {
    let local_page = validate_federated_metric_local_page(page, sort)?;
    let merged = per_vault
        .par_iter()
        .enumerate()
        .map(|(v_rank, (_, svc, bm))| -> anyhow::Result<Vec<_>> {
            if bm.is_empty() {
                return Ok(Vec::new());
            }
            let v_expr = per_vault_exprs.and_then(|v| v.get(v_rank)).or(expr);
            let ranked = DslEval::new(
                *svc,
                crate::dsl::eval::EvalContext::new(local_page.float_precision),
            )
            .select_sorted_page_multi_ranked_ids(bm, local_page, v_expr)?;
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
    per_vault_exprs: Option<&[FilterExpr]>,
    page: FilterPageRequest,
    sort: FilterSortOrder,
) -> anyhow::Result<Vec<(usize, RankedMultiKeySeqId)>> {
    let local_page = validate_federated_metric_local_page(page, sort)?;
    let merged = svc_refs
        .par_iter()
        .enumerate()
        .map(|(v_rank, (_, svc))| -> anyhow::Result<Vec<_>> {
            let v_expr = resolve_vault_expr(per_vault_exprs, v_rank, expr);
            let ranked = DslEval::new(
                *svc,
                crate::dsl::eval::EvalContext::new(local_page.float_precision),
            )
            .select_sorted_page_multi_ranked_ids_for_expr(
                v_expr,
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
    fn from_band(num_vaults: usize, band: &[(usize, RankedMultiKeySeqId)]) -> Self {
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

fn materialize_federated_winners_records<S: VaultStorage>(
    svc_refs: &[FederatedVaultServiceRef<'_, S>],
    winners: &[(usize, u32)],
    page: FilterPageRequest,
) -> Vec<FilteredSeqRecordDto> {
    let ranked_winners: Vec<(usize, RankedMultiKeySeqId)> = winners
        .iter()
        .map(|&(v_rank, raw_id)| {
            (
                v_rank,
                RankedMultiKeySeqId::new([0; crate::dsl::MAX_SORT_CHAIN_KEYS], raw_id),
            )
        })
        .collect();
    let csr = VaultBandIdsCsr::from_band(svc_refs.len(), &ranked_winners);
    let mut per_vault_iters: Vec<std::vec::IntoIter<FilteredSeqRecordDto>> = svc_refs
        .par_iter()
        .enumerate()
        .map(|(v_idx, (vname, svc))| {
            let raw_ids = csr.slice(v_idx);
            if raw_ids.is_empty() {
                return Vec::new().into_iter();
            }
            let mut recs = DslEval::new(
                *svc,
                crate::dsl::eval::EvalContext::new(page.float_precision),
            )
            .materialize_filter_page_for_raw_ids(raw_ids, page);
            for r in &mut recs {
                r.vault = Some((*vname).to_owned());
            }
            recs.into_iter()
        })
        .collect();

    let mut out = Vec::with_capacity(winners.len());
    for &(v_rank, _) in winners {
        if let Some(iter) = per_vault_iters.get_mut(v_rank)
            && let Some(rec) = iter.next()
        {
            out.push(rec);
        }
    }
    out
}

fn materialize_metric_seq_page_from_merged<S: VaultStorage>(
    svc_refs: &[FederatedVaultServiceRef<'_, S>],
    merged: &[(usize, RankedMultiKeySeqId)],
    page: FilterPageRequest,
    take_limit: usize,
) -> Vec<FilteredSeqRecordDto> {
    let start = usize::try_from(page.offset)
        .unwrap_or(usize::MAX)
        .min(merged.len());
    let end = start.saturating_add(take_limit).min(merged.len());
    if start >= end {
        return Vec::new();
    }
    let winners: Vec<(usize, u32)> = merged[start..end]
        .iter()
        .map(|&(v_rank, r)| (v_rank, r.raw_seq_id))
        .collect();
    materialize_federated_winners_records(svc_refs, &winners, page)
}

type ExactTieBandTarget<'a, S> = (
    DslEval<'a, S, VaultService<S>>,
    &'a RoaringBitmap,
    Option<&'a FilterExpr>,
);

fn select_federated_exact_tie_band_winners<S: VaultStorage>(
    per_vault: &[VaultBitmapRef<'_, S>],
    page: FilterPageRequest,
    expr: Option<&FilterExpr>,
    per_vault_exprs: Option<&[FilterExpr]>,
) -> anyhow::Result<Vec<(usize, u32)>> {
    let envs: Vec<ExactTieBandTarget<'_, S>> = per_vault
        .iter()
        .enumerate()
        .map(|(v_rank, &(_, svc, bm))| {
            let v_expr = per_vault_exprs.and_then(|v| v.get(v_rank)).or(expr);
            (
                DslEval::new(
                    svc,
                    crate::dsl::eval::EvalContext::new(page.float_precision),
                ),
                bm,
                v_expr,
            )
        })
        .collect();
    select_exact_tie_band_multi_env(&envs, page)
}

fn materialize_metric_seq_page<S: VaultStorage>(
    per_vault: &[VaultBitmapRef<'_, S>],
    page: FilterPageRequest,
    take_limit: usize,
    sort: FilterSortOrder,
    expr: Option<&FilterExpr>,
    per_vault_exprs: Option<&[FilterExpr]>,
) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
    let svc_refs: Vec<FederatedVaultServiceRef<'_, S>> =
        per_vault.iter().map(|(v, s, _)| (*v, *s)).collect();
    let sort_chain = page.effective_sort_chain();
    if sort_chain.requires_exact_float_refinement(page.float_precision) {
        let winners =
            select_federated_exact_tie_band_winners(per_vault, page, expr, per_vault_exprs)?;
        return Ok(materialize_federated_winners_records(
            &svc_refs, &winners, page,
        ));
    }
    let merged =
        select_federated_metric_ranked_entries(per_vault, page, sort, expr, per_vault_exprs)?;
    Ok(materialize_metric_seq_page_from_merged(
        &svc_refs, &merged, page, take_limit,
    ))
}

fn group_ranked_slice_by_vault(slice: &[(usize, RankedMultiKeySeqId)]) -> Vec<(usize, Vec<u32>)> {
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

fn group_vault_winners_to_raw_ids(winners: &[(usize, u32)]) -> Vec<(usize, Vec<u32>)> {
    let mut out: Vec<(usize, Vec<u32>)> = Vec::new();
    for &(idx, raw_id) in winners {
        if let Some((last_idx, last_vec)) = out.last_mut()
            && *last_idx == idx
        {
            last_vec.push(raw_id);
        } else {
            out.push((idx, vec![raw_id]));
        }
    }
    out
}

fn select_federated_metric_vault_raw_ids<S: VaultStorage>(
    svc_refs: &[FederatedVaultServiceRef<'_, S>],
    expr: &FilterExpr,
    per_vault_exprs: Option<&[FilterExpr]>,
    page: FilterPageRequest,
    sort: FilterSortOrder,
) -> anyhow::Result<Vec<(usize, Vec<u32>)>> {
    let take_limit = usize::from(page.limit);
    let merged = select_federated_metric_ranked_entries_for_expr(
        svc_refs,
        expr,
        per_vault_exprs,
        page,
        sort,
    )?;
    let start = usize::try_from(page.offset)
        .unwrap_or(usize::MAX)
        .min(merged.len());
    let end = start.saturating_add(take_limit).min(merged.len());
    Ok(group_ranked_slice_by_vault(&merged[start..end]))
}

fn select_federated_vault_raw_ids<S: VaultStorage>(
    per_vault: &[VaultBitmapRef<'_, S>],
    page: FilterPageRequest,
    expr: Option<&FilterExpr>,
    per_vault_exprs: Option<&[FilterExpr]>,
) -> anyhow::Result<Vec<(usize, Vec<u32>)>> {
    let sort_chain = page.effective_sort_chain();
    crate::dsl::eval::validate_sort_chain_window(page, sort_chain)?;
    if page.limit == 0 {
        return Ok(Vec::new());
    }
    let take_limit = usize::from(page.limit);
    let primary = sort_chain.primary();
    match primary {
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
        _ if sort_chain.requires_exact_float_refinement(page.float_precision) => {
            let winners =
                select_federated_exact_tie_band_winners(per_vault, page, expr, per_vault_exprs)?;
            Ok(group_vault_winners_to_raw_ids(&winners))
        }
        sort => {
            let merged = select_federated_metric_ranked_entries(
                per_vault,
                page,
                sort,
                expr,
                per_vault_exprs,
            )?;
            let start = usize::try_from(page.offset)
                .unwrap_or(usize::MAX)
                .min(merged.len());
            let end = start.saturating_add(take_limit).min(merged.len());
            Ok(group_ranked_slice_by_vault(&merged[start..end]))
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
    sort: FilterClusterSortOrder,
    description: FilterDescriptionPolicy,
) -> Vec<FilteredClusterRecordDto> {
    let is_desc = sort == FilterClusterSortOrder::ClusterIdDesc;
    let ordered: Vec<_> = if is_desc {
        per_vault.iter().rev().collect()
    } else {
        per_vault.iter().collect()
    };
    let mut remaining_skip = offset;
    let mut remaining_take = clamped_limit;
    let mut out = Vec::with_capacity(clamped_limit);
    for (vname, svc, report) in ordered {
        if remaining_take == 0 {
            break;
        }
        let v_clusters = report.summary.matched_cluster_count;
        if remaining_skip >= v_clusters {
            remaining_skip = remaining_skip.saturating_sub(v_clusters);
            continue;
        }
        let local_limit =
            u16::try_from(remaining_take.min(usize::from(u16::MAX))).unwrap_or(u16::MAX);
        let (mut batch, _) = svc.materialize_filtered_cluster_page_with_opts(
            &report.bitmap,
            ClusterPageMaterializeOpts::bounded_export(
                remaining_skip,
                local_limit,
                local_limit,
                sort,
                description,
            ),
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

fn materialize_ordinal_cluster_page_from_bitmaps<S: VaultStorage>(
    per_vault: &[(&str, &VaultService<S>, RoaringBitmap)],
    offset: u64,
    clamped_limit: usize,
    sort: FilterClusterSortOrder,
    description: FilterDescriptionPolicy,
) -> Vec<FilteredClusterRecordDto> {
    let is_desc = sort == FilterClusterSortOrder::ClusterIdDesc;
    let ordered: Vec<_> = if is_desc {
        per_vault.iter().rev().collect()
    } else {
        per_vault.iter().collect()
    };
    let mut remaining_skip = offset;
    let mut remaining_take = clamped_limit;
    let mut out = Vec::with_capacity(clamped_limit);
    for (vname, svc, bm) in ordered {
        if remaining_take == 0 {
            break;
        }
        if bm.is_empty() {
            continue;
        }
        let v_clusters = svc.reader().count_clusters_for_bitmap(bm);
        if remaining_skip >= v_clusters {
            remaining_skip = remaining_skip.saturating_sub(v_clusters);
            continue;
        }
        let local_limit =
            u16::try_from(remaining_take.min(usize::from(u16::MAX))).unwrap_or(u16::MAX);
        let (mut batch, _) = svc.materialize_filtered_cluster_page_with_opts(
            bm,
            ClusterPageMaterializeOpts::bounded_export(
                remaining_skip,
                local_limit,
                local_limit,
                sort,
                description,
            ),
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

fn merge_and_materialize_ranked_cluster_keys<S: VaultStorage>(
    svc_refs: &[FederatedVaultServiceRef<'_, S>],
    per_vault_evals: &[PerVaultClusterEval<'_, S>],
    page: FederatedClusterFilterPageRequest,
) -> Vec<FilteredClusterRecordDto> {
    let total_rows: usize = per_vault_evals.iter().map(|e| e.top_k_keys.len()).sum();
    let mut merged = Vec::with_capacity(total_rows);
    for e in per_vault_evals {
        merged.extend_from_slice(&e.top_k_keys);
    }
    materialize_ranked_cluster_winners(svc_refs, merged, page)
}

fn materialize_ranked_cluster_winners<S: VaultStorage>(
    svc_refs: &[FederatedVaultServiceRef<'_, S>],
    mut merged: Vec<(usize, RankedClusterKey)>,
    page: FederatedClusterFilterPageRequest,
) -> Vec<FilteredClusterRecordDto> {
    let eff_limit = usize::from(page.effective_limit());
    merged.sort_unstable_by(|(rank_a, a), (rank_b, b)| {
        a.primary_rank
            .cmp(&b.primary_rank)
            .then_with(|| rank_a.cmp(rank_b))
            .then_with(|| a.raw_cid.cmp(&b.raw_cid))
    });

    let start = usize::try_from(page.offset)
        .unwrap_or(usize::MAX)
        .min(merged.len());
    let end = start.saturating_add(eff_limit).min(merged.len());
    if start >= end {
        return Vec::new();
    }
    let winners = &merged[start..end];
    let mut per_vault_pairs: Vec<Vec<(u32, u32)>> = vec![Vec::new(); svc_refs.len()];
    for &(v_rank, key) in winners {
        if let Some(bucket) = per_vault_pairs.get_mut(v_rank) {
            bucket.push((key.raw_cid, key.matched_member_count));
        }
    }
    let mut per_vault_iters: Vec<std::vec::IntoIter<FilteredClusterRecordDto>> = svc_refs
        .par_iter()
        .enumerate()
        .map(|(v_idx, (vname, svc))| {
            let pairs = &per_vault_pairs[v_idx];
            if pairs.is_empty() {
                return Vec::new().into_iter();
            }
            let mut recs = svc.materialize_cluster_records_for_pairs(pairs, page.description);
            for r in &mut recs {
                r.vault = Some((*vname).to_owned());
            }
            recs.into_iter()
        })
        .collect();

    let mut out = Vec::with_capacity(winners.len());
    for &(v_rank, _) in winners {
        if let Some(iter) = per_vault_iters.get_mut(v_rank)
            && let Some(rec) = iter.next()
        {
            out.push(rec);
        }
    }
    out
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
            FederatedClusterFilterPageRequest::new(
                0,
                10,
                FilterClusterSortOrder::MatchedMembersDesc,
            ),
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

    fn build_mixed_arch_test_services(
        tmp: &tempfile::TempDir,
    ) -> anyhow::Result<(
        VaultService<pvault_storage::backend::LocalMmapStorage>,
        VaultService<pvault_storage::backend::LocalMmapStorage>,
    )> {
        use pvault_core::types::{EntropyBin, TaxId, TopologyMode};
        use pvault_ingest::parse_stockholm_stream;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::reader::VaultReader;
        use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
        use std::io::Cursor;
        use std::sync::Arc;

        let unann_path = tmp.path().join("sprot_unann.pvault");
        let seq: Vec<Residue> = "ACDEFGHIKLMNPQRSTVWY"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let mut wu = VaultWriter::new(TopologyMode::Monolithic);
        for acc in ["sp|P10001|U1_HUMAN", "sp|P10002|U2_HUMAN"] {
            wu.add_cluster(IngestCluster {
                family_accession: String::new(),
                family_id_name: String::new(),
                col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
                centroid: seq.clone(),
                members: vec![IngestMember::centroid(
                    acc.to_owned(),
                    "OS=Homo sapiens OX=9606".to_owned(),
                    TaxId::new(9606),
                    20,
                )],
            })?;
        }
        wu.finish(&unann_path)?;
        let unann_svc = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
            &unann_path,
        )?)?));
        assert!(!vault_supports_domain_arch(&unann_svc));

        let pfam_sto = concat!(
            "# STOCKHOLM 1.0\n#=GF ID Pkinase\n#=GF AC PF00069.1\n",
            "#=GS K1/1-20 DE Tax=Homo sapiens TaxID=9606\n",
            "K1/1-20 ACDEFGHIKLMNPQRSTVWY\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID 7tm_1\n#=GF AC PF00001.1\n",
            "#=GS G1/1-20 DE Tax=Homo sapiens TaxID=9606\n",
            "G1/1-20 ACDEFGHIKLMNPQRSTVWY\n//\n",
        );
        let ann_path = tmp.path().join("pfam_ann.pvault");
        let mut wa = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(pfam_sto.as_bytes()), |c| wa.add_cluster(c))?;
        wa.finish(&ann_path)?;
        let ann_svc = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
            &ann_path,
        )?)?));
        assert!(vault_supports_domain_arch(&ann_svc));
        Ok((unann_svc, ann_svc))
    }

    #[test]
    fn test_federated_k3_not_clusters_of_and_chain_arch_rewrite_and_explain() -> anyhow::Result<()>
    {
        let tmp = tempfile::tempdir()?;
        let (unann_svc, ann_svc) = build_mixed_arch_test_services(&tmp)?;
        let services = [
            ("sprot_unann", unann_svc.clone()),
            ("pfam_ann", ann_svc.clone()),
        ];

        // A. Provably false inner conjunctions simplify to ALL on both vaults (execution + EXPLAIN)
        for q in [
            "NOT clusters_of(arch = 'PF00069' AND FALSE)",
            "NOT clusters_of(arch = 'PF00069' AND len < 10 AND len > 20)",
        ] {
            let spec = MetadataFilterSpec::parse_where(Some(q))?;
            assert_eq!(
                federated_filter_metadata_with_summary(&services, &spec)?.matched_seq_count,
                4
            );
            let plan = federated_explain_filter_metadata(
                &services,
                Some("sprot_unann UNION pfam_ann"),
                &spec,
                Some(q),
            )?;
            assert!(!plan.short_circuited_empty);
            assert_eq!(plan.optimized_where, "ALL");
            assert_eq!(plan.federated_vaults[0].optimized_where, "ALL");
            assert!(!plan.federated_vaults[0].short_circuited_empty);
            assert_eq!(plan.federated_vaults[1].optimized_where, "ALL");
        }

        // B. `NOT clusters_of(arch = 'PF00069' AND len > 65000)` -> `NOT clusters_of(len > 65000)`
        let q_gt65k = "NOT clusters_of(arch = 'PF00069' AND len > 65000)";
        let spec_gt65k = MetadataFilterSpec::parse_where(Some(q_gt65k))?;
        assert_eq!(
            federated_filter_metadata_with_summary(&services, &spec_gt65k)?.matched_seq_count,
            4
        );
        let plan_gt65k = federated_explain_filter_metadata(
            &services,
            Some("sprot_unann UNION pfam_ann"),
            &spec_gt65k,
            Some(q_gt65k),
        )?;
        assert!(!plan_gt65k.federated_vaults[0].short_circuited_empty);
        assert_eq!(
            plan_gt65k.federated_vaults[0].optimized_where,
            "NOT (clusters_of(len > 65000))"
        );
        assert!(FilterExpr::parse(&plan_gt65k.federated_vaults[0].optimized_where).is_ok());

        // C. Genuinely unknown `NOT clusters_of(arch = 'PF00069')` remains Empty on unannotated vault
        let q_unk = "NOT clusters_of(arch = 'PF00069')";
        let spec_unk = MetadataFilterSpec::parse_where(Some(q_unk))?;
        assert_eq!(
            federated_filter_metadata_with_summary(&services, &spec_unk)?.matched_seq_count,
            1
        );
        let plan_unk = federated_explain_filter_metadata(
            &services,
            Some("sprot_unann UNION pfam_ann"),
            &spec_unk,
            Some(q_unk),
        )?;
        assert!(plan_unk.federated_vaults[0].short_circuited_empty);
        assert_eq!(plan_unk.federated_vaults[0].optimized_where, "FALSE");

        // D. Programmatic `NOT chain(...)` + fail-closed all-unannotated check
        let arch_pf = FilterExpr::parse("arch = 'PF00069'")?;
        let not_chain_false = FilterExpr::Not(Box::new(FilterExpr::Chain(Box::new(
            FilterExpr::And(vec![arch_pf.clone(), FilterExpr::Empty]),
        ))));
        assert_eq!(
            federated_filter_metadata_with_summary(
                &services,
                &MetadataFilterSpec::new(not_chain_false)
            )?
            .matched_seq_count,
            4
        );
        let not_chain_unk = FilterExpr::Not(Box::new(FilterExpr::Chain(Box::new(arch_pf))));
        assert_eq!(
            federated_filter_metadata_with_summary(
                &services,
                &MetadataFilterSpec::new(not_chain_unk)
            )?
            .matched_seq_count,
            4
        );
        let all_unann = [("u1", unann_svc.clone()), ("u2", unann_svc)];
        let spec_false =
            MetadataFilterSpec::parse_where(Some("NOT clusters_of(arch = 'PF00069' AND FALSE)"))?;
        assert!(federated_filter_metadata_with_summary(&all_unann, &spec_false).is_err());
        Ok(())
    }
}
