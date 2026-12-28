//! 4-Tier Metadata Filtering & Cluster Page Materialization (`pvault_query::service::filter`).

use super::{
    FilterClusterSortOrder, FilteredClusterRecordDto, MAX_FILTER_PAGE_LIMIT, MAX_SORT_WINDOW,
    MetadataFilterReport, MetadataFilterSpec, MetadataFilterSummaryDto, VaultGroup, VaultService,
    eval_p3d_chain_filter_expr_with_precision,
};
use crate::dsl::eval::fused::motif_eval::ExactMemberPass3ASpec;
use crate::dsl::eval::{ClusterCountSource, DslEval, DslVaultEnv, EvalContext};
use crate::dsl::{
    ConstellationSpec, DEFAULT_FILTER_PAGE_LIMIT, ExplainExecutionMode, FieldPredicate,
    FilterDescriptionPolicy, FilterExpr, FilterFloatPrecision, FilterHistogramPolicy,
    FilterPageRequest, FilterRecordProjection, FilterSortChain, FilterSortOrder,
    FilteredSeqRecordDto, PredicatePolarity, QueryExplainPlanDto, QueryExplainTargetMode,
    QueryFromTarget, QuerySelectSpec, QueryStatement, build_p3d_chain_explain_plan,
    format_filter_expr,
};
use crate::p3d_join::{P3dJoinEntry, P3dJoinIndex};
use bytes::Bytes;
use pvault_core::biophysics::BiophysicsSummaryDto;
use pvault_core::predicates::{PositiveCompOp, PositiveNumericPredicate};
use pvault_core::sort::TopKU64Selector;
use pvault_core::types::{
    CanonicalSpan0, CanonicalSpan1, ClusterId, LengthBucket, P3dChainId, Residue, SeqId, TaxId,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

impl<S: VaultStorage> DslVaultEnv<S> for VaultService<S> {
    #[inline]
    fn reader(&self) -> &Arc<VaultReader<S>> {
        Self::reader(self)
    }

    #[inline]
    fn vault_name(&self) -> Option<&str> {
        Self::vault_name(self)
    }

    #[inline]
    fn structure_vault(&self) -> Option<&Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
        Self::structure_vault(self)
    }

    #[inline]
    fn universe_mask(&self) -> Option<&RoaringBitmap> {
        self.universe_mask.as_deref()
    }

    #[inline]
    fn universe_mask_len(&self) -> Option<u64> {
        self.universe_mask_len
    }

    #[inline]
    fn is_coindexed_p3d(&self) -> bool {
        Self::is_coindexed_p3d(self)
    }

    #[inline]
    fn requires_p3d_join_sidecar(&self) -> bool {
        Self::requires_p3d_join_sidecar(self)
    }

    #[inline]
    fn has_3d_for_seq(&self, seq_id: SeqId) -> bool {
        Self::has_3d_for_seq(self, seq_id)
    }

    #[inline]
    fn warm_p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex> {
        Self::warm_p3d_join_bitmaps(self)
    }

    #[inline]
    fn prebuilt_p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex> {
        Self::prebuilt_p3d_join_bitmaps(self)
    }

    #[inline]
    fn p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex> {
        Self::p3d_join_bitmaps(self)
    }

    #[inline]
    fn p3d_acc_matches_for_universe<'a>(&'a self, join_idx: &'a P3dJoinIndex) -> &'a RoaringBitmap {
        Self::p3d_acc_matches_for_universe(self, join_idx)
    }

    #[inline]
    fn p3d_universe_acc_count(&self, join_idx: &P3dJoinIndex) -> u64 {
        Self::p3d_universe_acc_count(self, join_idx)
    }

    #[inline]
    fn certify_exempt_p3d_entries_for_seq(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        seq_id: SeqId,
        out: &mut Vec<P3dJoinEntry>,
        scratch_seq: &mut Vec<Residue>,
        scratch_chain: &mut Vec<Residue>,
    ) {
        Self::certify_exempt_p3d_entries_for_seq(
            self,
            p3d,
            seq_id,
            out,
            scratch_seq,
            scratch_chain,
        );
    }

    #[inline]
    fn eval_p3d_constellation_predicates(
        &self,
        candidates: Option<&RoaringBitmap>,
        preds: &[(&ConstellationSpec, PredicatePolarity)],
    ) -> anyhow::Result<RoaringBitmap> {
        Self::eval_p3d_constellation_predicates(self, candidates, preds)
    }
}

/// Matched cluster winner entry (`Copy`, 8 B) pairing a validated [`ClusterId`] with its
/// matched member count.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MatchedClusterCount {
    pub cluster_id: ClusterId,
    pub matched_member_count: u32,
}

impl<S: VaultStorage> VaultService<S> {
    #[inline]
    pub(crate) fn full_universe_bitmap(&self) -> RoaringBitmap {
        DslEval::new(self, EvalContext::quantized()).full_universe_bitmap()
    }

    /// Validates that every [`FilterExpr::Bitmap`] node in `expr` belongs to this [`VaultService`]'s
    /// `.pvault` `SeqId` namespace (`INV-WAVE2-3`).
    #[inline]
    pub fn validate_scoped_bitmaps(&self, expr: &FilterExpr) -> anyhow::Result<()> {
        DslEval::new(self, EvalContext::quantized()).validate_scoped_bitmaps(expr)
    }

    /// Evaluates a [`FilterExpr`] with exact member semantics under [`FilterFloatPrecision::Quantized`],
    /// returning the matching `RoaringBitmap` of sequence IDs.
    pub fn evaluate_filter_expr(&self, expr: &FilterExpr) -> anyhow::Result<RoaringBitmap> {
        DslEval::new(self, EvalContext::quantized()).evaluate_filter_expr(expr)
    }

    /// Evaluates a [`FilterExpr`] under an explicit [`FilterFloatPrecision`] (`Quantized` or `Exact`).
    pub fn evaluate_filter_expr_with_precision(
        &self,
        expr: &FilterExpr,
        float_precision: FilterFloatPrecision,
    ) -> anyhow::Result<RoaringBitmap> {
        DslEval::new(self, EvalContext::new(float_precision)).evaluate_filter_expr(expr)
    }

    #[cfg(test)]
    pub(crate) fn evaluate_filter_expr_with_cluster_count(
        &self,
        expr: &FilterExpr,
    ) -> anyhow::Result<(RoaringBitmap, ClusterCountSource)> {
        DslEval::new(self, EvalContext::quantized()).evaluate_filter_expr_with_cluster_count(expr)
    }

    pub(crate) fn evaluate_filter_expr_with_cluster_count_and_precision(
        &self,
        expr: &FilterExpr,
        float_precision: FilterFloatPrecision,
    ) -> anyhow::Result<(RoaringBitmap, ClusterCountSource)> {
        DslEval::new(self, EvalContext::new(float_precision))
            .evaluate_filter_expr_with_cluster_count(expr)
    }

    pub(crate) fn eval_expr_with_candidates(
        &self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        DslEval::new(self, EvalContext::quantized()).eval_expr_with_candidates(expr, candidates)
    }

    pub(crate) fn eval_expr_with_candidates_and_precision(
        &self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
        float_precision: FilterFloatPrecision,
    ) -> anyhow::Result<RoaringBitmap> {
        DslEval::new(self, EvalContext::new(float_precision))
            .eval_expr_with_candidates(expr, candidates)
    }

    #[inline]
    pub(crate) fn eval_has_3d_filter(
        &self,
        candidates: Option<&RoaringBitmap>,
        conf_filter: crate::dsl::ConformationFilter,
    ) -> RoaringBitmap {
        DslEval::new(self, EvalContext::quantized()).eval_has_3d_filter(candidates, conf_filter)
    }

    #[inline]
    pub(crate) fn eval_fused_p3d_predicates(
        &self,
        candidates: Option<&RoaringBitmap>,
        p3d_preds: &[&FieldPredicate],
    ) -> RoaringBitmap {
        DslEval::new(self, EvalContext::quantized())
            .eval_fused_p3d_predicates(candidates, p3d_preds)
    }

    #[inline]
    pub(crate) fn eval_exact_member_biophysics_and_motifs(
        &self,
        candidates: Option<&RoaringBitmap>,
        spec: ExactMemberPass3ASpec<'_>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<RoaringBitmap> {
        DslEval::new(self, EvalContext::quantized()).eval_exact_member_biophysics_and_motifs(
            candidates,
            spec,
            precomputed_cluster_count,
        )
    }

    /// Selects a sorted slice `[offset .. offset + limit)` of raw `u32` sequence IDs from `bitmap`.
    pub fn select_sorted_page_raw_ids(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<u32>> {
        DslEval::new(self, EvalContext::new(page.float_precision))
            .select_sorted_page_raw_ids(bitmap, page)
    }

    /// Evaluates `expr` and selects `[offset .. offset + limit)` sorted raw `u32` sequence IDs,
    /// pushing `ORDER BY` + `LIMIT` across `OR` branches when sorting by a biophysical column
    /// (`INV-OR-TOPK-EXACTNESS`).
    pub fn select_sorted_page_raw_ids_for_expr(
        &self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<u32>> {
        DslEval::new(self, EvalContext::new(page.float_precision))
            .select_sorted_page_raw_ids_for_expr(expr, candidates, page)
    }

    /// Evaluates `expr` and selects `[offset .. offset + limit)` `(primary_rank, raw_seq_id)` pairs
    /// (`RankedSeqId`), pushing Top-$K$ across `OR` branches across all 22 `SoaBiophysView` sort
    /// variants without materializing a full `OR` union bitmap (`INV-OR-TOPK-SURFACE-PARITY`).
    pub fn select_sorted_page_ranked_ids_for_expr(
        &self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<pvault_core::sort::RankedSeqId>> {
        DslEval::new(self, EvalContext::new(page.float_precision))
            .select_sorted_page_ranked_ids_for_expr(expr, candidates, page)
    }

    /// Evaluates `expr` and selects `[offset .. offset + limit)` sorted `raw_ids` under `page.float_precision`.
    pub fn select_refined_sorted_page_raw_ids_for_expr(
        &self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<u32>> {
        DslEval::new(self, EvalContext::new(page.float_precision))
            .select_refined_sorted_page_raw_ids_for_expr(expr, candidates, page)
    }

    /// Evaluates `expr` and materializes `[offset .. offset + limit)` [`FilteredSeqRecordDto`]
    /// records under `page.float_precision` (`INV-OR-TOPK-SURFACE-PARITY`, `INV-DSL-FLOAT-PRECISION-1`).
    pub fn materialize_filtered_seq_page_for_expr(
        &self,
        expr: &FilterExpr,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
        DslEval::new(self, EvalContext::new(page.float_precision))
            .materialize_filtered_seq_page_for_expr(expr, page)
    }

    pub fn select_sorted_page_raw_ids_with_expr(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<u32>> {
        DslEval::new(self, EvalContext::new(page.float_precision))
            .select_sorted_page_raw_ids_with_expr(bitmap, page, filter_expr)
    }

    pub fn select_sorted_page_ranked_ids(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<pvault_core::sort::RankedSeqId>> {
        DslEval::new(self, EvalContext::new(page.float_precision)).select_sorted_page_ranked_ids(
            bitmap,
            page,
            filter_expr,
        )
    }

    /// Materializes a slice `[offset .. offset + limit)` of sequence records from `bitmap`
    /// ordered according to `page.sort`, enriching each record with 1D biophysical metrics.
    pub fn materialize_filter_page(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
        DslEval::new(self, EvalContext::new(page.float_precision))
            .materialize_filter_page(bitmap, page)
    }

    /// Materializes a slice `[offset .. offset + limit)` of sequence records from `bitmap`
    /// using `filter_expr` to tighten 256-bucket biophysical sort saturation bounds
    /// (`INV-SORT-DOMAIN-SATURATION`).
    pub fn materialize_filter_page_with_expr(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
        DslEval::new(self, EvalContext::new(page.float_precision))
            .materialize_filter_page_with_expr(bitmap, page, filter_expr)
    }

    #[must_use]
    pub fn materialize_filter_page_for_raw_ids(
        &self,
        selected_raw_ids: &[u32],
        page: FilterPageRequest,
    ) -> Vec<FilteredSeqRecordDto> {
        DslEval::new(self, EvalContext::new(page.float_precision))
            .materialize_filter_page_for_raw_ids(selected_raw_ids, page)
    }

    /// Computes a [`MetadataFilterReport`] (including `matched_seq_count`, `matched_cluster_count`,
    /// `length_bucket_histogram`, `top_tax_ids`, and paginated `records`) from a pre-evaluated `RoaringBitmap`.
    pub fn build_filter_report_from_bitmap(
        &self,
        bitmap: RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<MetadataFilterReport> {
        DslEval::new(self, EvalContext::new(page.float_precision))
            .build_filter_report_from_bitmap(bitmap, page)
    }

    /// Computes a [`MetadataFilterReport`] from a pre-evaluated `RoaringBitmap`, optionally
    /// reusing a precomputed `matched_cluster_count` via [`ClusterCountSource`].
    pub fn build_filter_report_from_bitmap_with_cluster_count(
        &self,
        bitmap: RoaringBitmap,
        cluster_count_source: ClusterCountSource,
        page: FilterPageRequest,
    ) -> anyhow::Result<MetadataFilterReport> {
        DslEval::new(self, EvalContext::new(page.float_precision))
            .build_filter_report_from_bitmap_with_cluster_count(bitmap, cluster_count_source, page)
    }

    /// Computes a [`MetadataFilterReport`] from a pre-evaluated `RoaringBitmap`, optionally
    /// reusing a precomputed `matched_cluster_count` and tightening sort domain bounds from
    /// `filter_expr` (`INV-SORT-DOMAIN-SATURATION`).
    pub fn build_filter_report_from_bitmap_with_cluster_count_and_expr(
        &self,
        bitmap: RoaringBitmap,
        cluster_count_source: ClusterCountSource,
        page: FilterPageRequest,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<MetadataFilterReport> {
        DslEval::new(self, EvalContext::new(page.float_precision))
            .build_filter_report_from_bitmap_with_cluster_count_and_expr(
                bitmap,
                cluster_count_source,
                page,
                filter_expr,
            )
    }

    /// Resolves a [`MetadataFilterSpec`] into an optional candidate `RoaringBitmap` for pre-search pruning.
    ///
    /// Returns `Ok(None)` when `spec.expr` is [`super::FilterExpr::All`] and no `universe_mask` is active.
    pub fn resolve_candidate_bitmap(
        &self,
        spec: &MetadataFilterSpec,
    ) -> anyhow::Result<Option<RoaringBitmap>> {
        if spec.expr.is_all() {
            return Ok(self.universe_mask.as_deref().cloned());
        }
        let bm = self.evaluate_filter_expr_with_precision(&spec.expr, spec.float_precision())?;
        Ok(Some(bm))
    }

    /// Executes 4-tier metadata & biophysical filtering (`spec.expr`) and returns the matched
    /// `RoaringBitmap` without computing summary histograms or materializing a page.
    pub fn filter_metadata(&self, spec: &MetadataFilterSpec) -> anyhow::Result<RoaringBitmap> {
        self.evaluate_filter_expr_with_precision(&spec.expr, spec.float_precision())
    }

    /// Executes 4-tier metadata & biophysical filtering (`spec.expr`) and
    /// computes length-bucket and $O(\min(|C|, K_{\text{taxa}}))$ top-taxon histograms plus paginated
    /// `RoaringBitmap::select(rank)` records (`spec.page`).
    pub fn filter_metadata_with_summary(
        &self,
        spec: &MetadataFilterSpec,
    ) -> anyhow::Result<MetadataFilterReport> {
        let (bitmap, cluster_count_source) = self
            .evaluate_filter_expr_with_cluster_count_and_precision(
                &spec.expr,
                spec.float_precision(),
            )?;
        self.build_filter_report_from_bitmap_with_cluster_count_and_expr(
            bitmap,
            cluster_count_source,
            spec.page,
            Some(&spec.expr),
        )
    }
}

/// Cohesive options for cluster page materialization (`INV-TRACK2-ZERO-COPY-STREAM-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ClusterPageMaterializeOpts {
    pub offset: u64,
    pub limit: u16,
    pub max_limit: u16,
    pub sort: FilterClusterSortOrder,
    pub description: FilterDescriptionPolicy,
}

impl ClusterPageMaterializeOpts {
    /// Interactive cluster page options capped at [`MAX_FILTER_PAGE_LIMIT`] (`500`).
    #[inline]
    #[must_use]
    pub const fn interactive(offset: u64, limit: u16, sort: FilterClusterSortOrder) -> Self {
        Self {
            offset,
            limit,
            max_limit: MAX_FILTER_PAGE_LIMIT,
            sort,
            description: FilterDescriptionPolicy::IncludeDescription,
        }
    }

    /// Constructs a cluster page request with interactive bounds (`limit <= MAX_FILTER_PAGE_LIMIT`).
    #[inline]
    #[must_use]
    pub fn new(offset: u64, limit: u16, sort: FilterClusterSortOrder) -> Self {
        Self::interactive(offset, limit.min(MAX_FILTER_PAGE_LIMIT), sort)
    }

    /// Bounded export cluster options allowing up to `max_limit` rows in a single pass.
    #[inline]
    #[must_use]
    pub const fn bounded_export(
        offset: u64,
        limit: u16,
        max_limit: u16,
        sort: FilterClusterSortOrder,
        description: FilterDescriptionPolicy,
    ) -> Self {
        Self {
            offset,
            limit,
            max_limit,
            sort,
            description,
        }
    }

    /// Constructs a bounded export cluster page request clamping `limit` to `max_limit`.
    #[inline]
    #[must_use]
    pub fn new_bounded_export(
        offset: u64,
        limit: u16,
        max_limit: u16,
        sort: FilterClusterSortOrder,
        description: FilterDescriptionPolicy,
    ) -> Self {
        Self::bounded_export(offset, limit.min(max_limit), max_limit, sort, description)
    }

    /// Returns the effective clamped row limit (`min(limit, max_limit)`).
    #[inline]
    #[must_use]
    pub(crate) fn effective_limit(self) -> u16 {
        self.limit.min(self.max_limit)
    }
}

/// Lightweight 12-byte `Copy` carrier for Phase 1 federated ranked cluster Top-$K$ selection
/// (`INV-FED-SORT-KEY-THEN-MATERIALIZE`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct RankedClusterKey {
    pub primary_rank: u32,
    pub raw_cid: u32,
    pub matched_member_count: u32,
}

impl<S: VaultStorage> VaultService<S> {
    /// Returns the read-only `EXPLAIN` query plan for `spec` without scanning vault arenas
    /// (`INV-EXPLAIN-ZERO-SCAN`).
    #[cfg(test)]
    #[must_use]
    pub fn explain_filter_metadata(
        &self,
        spec: &MetadataFilterSpec,
        vault_label: Option<&str>,
        raw_where: Option<&str>,
    ) -> crate::dsl::QueryExplainPlanDto {
        crate::dsl::build_explain_plan(self, vault_label, spec, raw_where)
    }

    /// Returns the read-only `EXPLAIN` query plan for `spec` under an explicit
    /// [`QueryExplainTargetMode`] (`INV-EXPLAIN-ZERO-SCAN`, `INV-TRACK2-EXPLAIN-PARITY-3`).
    #[must_use]
    pub fn explain_filter_metadata_with_mode(
        &self,
        spec: &MetadataFilterSpec,
        vault_label: Option<&str>,
        raw_where: Option<&str>,
        target_mode: QueryExplainTargetMode,
    ) -> crate::dsl::QueryExplainPlanDto {
        crate::dsl::build_explain_plan_with_mode(self, vault_label, spec, raw_where, target_mode)
    }

    /// Projects a pre-evaluated `RoaringBitmap` of matched `SeqId`s into a paginated slice of
    /// [`FilteredClusterRecordDto`] entries (`INV-WHERE-CLUSTER-PROJECTION-2`).
    ///
    /// Executes in two zero-string-allocation phases across both Range A (`0..num_multi_clusters`)
    /// and Range B singletons (`num_multi_clusters..num_clusters`), materializing headers and
    /// `cluster_has_3d` strictly for the $\le \text{limit}$ page winners.
    #[must_use]
    pub fn materialize_filtered_cluster_page(
        &self,
        bitmap: &RoaringBitmap,
        offset: u64,
        limit: u16,
        sort: FilterClusterSortOrder,
    ) -> Vec<FilteredClusterRecordDto> {
        self.materialize_filtered_cluster_page_and_count(bitmap, offset, limit, sort)
            .0
    }

    /// Projects a pre-evaluated `RoaringBitmap` of matched `SeqId`s into a paginated slice of
    /// [`FilteredClusterRecordDto`] entries, returning `(records, exact_matched_cluster_count_opt)`
    /// (`Some(total_matched_clusters)` when a full `ClusterDir` scan was already executed for a
    /// non-`ClusterIdAsc` sort order, avoiding a duplicate `count_clusters_for_bitmap` walk).
    #[must_use]
    pub fn materialize_filtered_cluster_page_and_count(
        &self,
        bitmap: &RoaringBitmap,
        offset: u64,
        limit: u16,
        sort: FilterClusterSortOrder,
    ) -> (Vec<FilteredClusterRecordDto>, Option<u64>) {
        self.materialize_filtered_cluster_page_with_opts(
            bitmap,
            ClusterPageMaterializeOpts::interactive(offset, limit, sort),
        )
    }

    /// Projects a pre-evaluated `RoaringBitmap` of matched `SeqId`s into a bounded cluster page
    /// honoring explicit `max_limit` (single-pass bounded export up to `MAX_EXPORT_ROWS`) and
    /// [`FilterDescriptionPolicy`] (`SkipDescription` avoids cold `.pvpack` `HeaderPage` reads).
    #[must_use]
    pub fn materialize_filtered_cluster_page_with_opts(
        &self,
        bitmap: &RoaringBitmap,
        opts: ClusterPageMaterializeOpts,
    ) -> (Vec<FilteredClusterRecordDto>, Option<u64>) {
        let (winner_pairs, exact_cluster_cnt_opt) =
            self.select_filtered_cluster_page_winners_with_count(bitmap, opts);
        if winner_pairs.is_empty() {
            return (Vec::new(), exact_cluster_cnt_opt);
        }
        (
            self.materialize_cluster_records_for_pairs(&winner_pairs, opts.description),
            exact_cluster_cnt_opt,
        )
    }

    /// Materializes [`FilteredClusterRecordDto`] records for an explicit slice of
    /// [`MatchedClusterCount`] winners, honoring `description` (`SkipDescription` resolves
    /// `centroid_accession` from hot Section 4 with zero `.pvpack` decodes).
    #[must_use]
    pub fn materialize_cluster_records_for_pairs(
        &self,
        winner_pairs: &[MatchedClusterCount],
        description: FilterDescriptionPolicy,
    ) -> Vec<FilteredClusterRecordDto> {
        let meta_idx = self.reader.metadata();
        let include_desc = matches!(description, FilterDescriptionPolicy::IncludeDescription);
        let mut resolved_metas = Vec::with_capacity(winner_pairs.len());
        let mut centroid_sids = Vec::with_capacity(winner_pairs.len());
        for &pair in winner_pairs {
            let Some(meta) = self.reader.cluster_meta(pair.cluster_id) else {
                continue;
            };
            let Some(centroid_seq_id) = SeqId::new(meta.first_seq_id) else {
                continue;
            };
            resolved_metas.push((pair, meta, centroid_seq_id));
            centroid_sids.push(centroid_seq_id);
        }
        let batch_headers = include_desc.then(|| meta_idx.get_headers_batch(&centroid_sids));
        let mut out = Vec::with_capacity(resolved_metas.len());
        for (idx, (pair, meta, centroid_seq_id)) in resolved_metas.into_iter().enumerate() {
            let cid = pair.cluster_id;
            let (family_id, family_name) = match self.reader.explicit_family_for_cluster(cid) {
                Some((fid, fname)) => (Some(fid), Some(fname.into_owned())),
                None => (None, None),
            };
            let (centroid_accession, centroid_description) =
                if let Some(ref headers) = batch_headers {
                    match headers.get(idx) {
                        Some(Ok((acc, desc))) => (acc.clone(), desc.clone()),
                        _ => (format!("seq_{}", centroid_seq_id.get()), String::new()),
                    }
                } else {
                    let acc = meta_idx
                        .get_accession(centroid_seq_id)
                        .unwrap_or_else(|_| format!("seq_{}", centroid_seq_id.get()));
                    (acc, String::new())
                };
            let has_3d = self.cluster_has_3d(cid);
            out.push(FilteredClusterRecordDto {
                vault: None,
                cluster_id: cid,
                family_id,
                family_name,
                centroid_seq_id,
                centroid_accession,
                centroid_description,
                centroid_len: meta.centroid_len,
                member_count: meta.member_count,
                matched_member_count: pair.matched_member_count,
                has_3d,
            });
        }
        out
    }

    /// Streams all matched clusters in monotonic ascending `ClusterIdAsc` order in bounded
    /// `chunk_size` batches with a single $O(N)$ pass over `bitmap` (`INV-TRACK2-ZERO-COPY-STREAM-1`).
    ///
    /// Returning `Ok(ControlFlow::Break(()))` from `on_chunk` aborts both multi-member and
    /// singleton cluster iteration immediately (e.g., on stdout `BrokenPipe`).
    #[cfg(test)]
    pub(crate) fn for_each_matched_cluster_chunk<F>(
        &self,
        bitmap: &RoaringBitmap,
        offset: u64,
        chunk_size: usize,
        description: FilterDescriptionPolicy,
        on_chunk: F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(Vec<FilteredClusterRecordDto>) -> anyhow::Result<core::ops::ControlFlow<()>>,
    {
        self.for_each_matched_cluster_chunk_with_order(
            bitmap,
            offset,
            chunk_size,
            FilterClusterSortOrder::ClusterIdAsc,
            description,
            on_chunk,
        )
    }

    /// Streams all matched clusters in monotonic ordinal order (`ClusterIdAsc` or `ClusterIdDesc`)
    /// in bounded `chunk_size` batches with zero `MAX_SORT_WINDOW` ceiling
    /// (`INV-TRACK2-ZERO-COPY-STREAM-1`).
    pub fn for_each_matched_cluster_chunk_with_order<F>(
        &self,
        bitmap: &RoaringBitmap,
        offset: u64,
        chunk_size: usize,
        sort: FilterClusterSortOrder,
        description: FilterDescriptionPolicy,
        on_chunk: F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(Vec<FilteredClusterRecordDto>) -> anyhow::Result<core::ops::ControlFlow<()>>,
    {
        if bitmap.is_empty() || chunk_size == 0 {
            return Ok(());
        }
        if sort == FilterClusterSortOrder::ClusterIdDesc {
            self.for_each_matched_cluster_chunk_desc(
                bitmap,
                offset,
                chunk_size,
                description,
                on_chunk,
            )
        } else {
            self.for_each_matched_cluster_chunk_asc(
                bitmap,
                offset,
                chunk_size,
                description,
                on_chunk,
            )
        }
    }

    fn flush_cluster_chunk_if_full<F>(
        &self,
        pending: &mut Vec<MatchedClusterCount>,
        chunk_size: usize,
        description: FilterDescriptionPolicy,
        on_chunk: &mut F,
        stopped: &mut bool,
        callback_err: &mut Option<anyhow::Error>,
    ) -> core::ops::ControlFlow<()>
    where
        F: FnMut(Vec<FilteredClusterRecordDto>) -> anyhow::Result<core::ops::ControlFlow<()>>,
    {
        if pending.len() < chunk_size {
            return core::ops::ControlFlow::Continue(());
        }
        let batch = self.materialize_cluster_records_for_pairs(pending, description);
        pending.clear();
        match on_chunk(batch) {
            Ok(core::ops::ControlFlow::Continue(())) => core::ops::ControlFlow::Continue(()),
            Ok(core::ops::ControlFlow::Break(())) => {
                *stopped = true;
                core::ops::ControlFlow::Break(())
            }
            Err(e) => {
                *callback_err = Some(e);
                core::ops::ControlFlow::Break(())
            }
        }
    }

    fn flush_cluster_chunk_direct<F>(
        &self,
        pending: &mut Vec<MatchedClusterCount>,
        chunk_size: usize,
        description: FilterDescriptionPolicy,
        on_chunk: &mut F,
    ) -> anyhow::Result<core::ops::ControlFlow<()>>
    where
        F: FnMut(Vec<FilteredClusterRecordDto>) -> anyhow::Result<core::ops::ControlFlow<()>>,
    {
        if pending.len() < chunk_size {
            return Ok(core::ops::ControlFlow::Continue(()));
        }
        let batch = self.materialize_cluster_records_for_pairs(pending, description);
        pending.clear();
        on_chunk(batch)
    }

    fn for_each_matched_cluster_chunk_asc<F>(
        &self,
        bitmap: &RoaringBitmap,
        offset: u64,
        chunk_size: usize,
        description: FilterDescriptionPolicy,
        mut on_chunk: F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(Vec<FilteredClusterRecordDto>) -> anyhow::Result<core::ops::ControlFlow<()>>,
    {
        let mut seen = 0u64;
        let mut pending: Vec<MatchedClusterCount> = Vec::with_capacity(chunk_size);
        let mut callback_err: Option<anyhow::Error> = None;
        let mut stopped = false;

        self.reader
            .try_for_each_matched_multi_cluster(bitmap, |raw_cid, meta| {
                if seen >= offset
                    && let Some(cluster_id) = ClusterId::new(raw_cid)
                {
                    let end = meta.first_seq_id.saturating_add(meta.member_count);
                    let matched_member_count =
                        u32::try_from(bitmap.range_cardinality(meta.first_seq_id..end))
                            .unwrap_or(meta.member_count);
                    pending.push(MatchedClusterCount {
                        cluster_id,
                        matched_member_count,
                    });
                }
                seen = seen.saturating_add(1);
                self.flush_cluster_chunk_if_full(
                    &mut pending,
                    chunk_size,
                    description,
                    &mut on_chunk,
                    &mut stopped,
                    &mut callback_err,
                )
            });
        if let Some(err) = callback_err {
            return Err(err);
        }
        if stopped {
            return Ok(());
        }

        let view = self.reader.index_view();
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters;
        let num_seqs = view.header().num_seqs;
        if multi_end < num_seqs
            && let Ok(start_u32) = u32::try_from(multi_end)
        {
            let mut s_iter = bitmap.iter();
            s_iter.advance_to(start_u32);
            let skip_singletons =
                usize::try_from(offset.saturating_sub(seen)).unwrap_or(usize::MAX);
            for raw_seq_id in s_iter.skip(skip_singletons) {
                if u64::from(raw_seq_id) >= num_seqs {
                    break;
                }
                let Some(cluster_id) =
                    u32::try_from(num_multi + (u64::from(raw_seq_id) - multi_end))
                        .ok()
                        .and_then(ClusterId::new)
                else {
                    break;
                };
                pending.push(MatchedClusterCount {
                    cluster_id,
                    matched_member_count: 1,
                });
                if self
                    .flush_cluster_chunk_direct(
                        &mut pending,
                        chunk_size,
                        description,
                        &mut on_chunk,
                    )?
                    .is_break()
                {
                    return Ok(());
                }
            }
        }
        if !pending.is_empty() {
            let batch = self.materialize_cluster_records_for_pairs(&pending, description);
            let _ = on_chunk(batch)?;
        }
        Ok(())
    }

    fn for_each_matched_cluster_chunk_desc<F>(
        &self,
        bitmap: &RoaringBitmap,
        offset: u64,
        chunk_size: usize,
        description: FilterDescriptionPolicy,
        mut on_chunk: F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(Vec<FilteredClusterRecordDto>) -> anyhow::Result<core::ops::ControlFlow<()>>,
    {
        let mut pending: Vec<MatchedClusterCount> = Vec::with_capacity(chunk_size);
        let view = self.reader.index_view();
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters;
        let num_seqs = view.header().num_seqs;

        let mut remaining_skip = offset;
        if multi_end < num_seqs
            && let Ok(start_u32) = u32::try_from(multi_end)
        {
            let max_valid_u32 = u32::try_from(num_seqs - 1).unwrap_or(u32::MAX);
            if start_u32 <= max_valid_u32 {
                let range_b_count = bitmap.range_cardinality(start_u32..=max_valid_u32);
                if remaining_skip >= range_b_count {
                    remaining_skip = remaining_skip.saturating_sub(range_b_count);
                } else if let Some(seek_hi) =
                    range_b_desc_start_seq_id(bitmap, start_u32, max_valid_u32, remaining_skip)
                {
                    remaining_skip = 0;
                    for raw_seq_id in bitmap.range(start_u32..=seek_hi).rev() {
                        let Some(cluster_id) =
                            u32::try_from(num_multi + (u64::from(raw_seq_id) - multi_end))
                                .ok()
                                .and_then(ClusterId::new)
                        else {
                            continue;
                        };
                        pending.push(MatchedClusterCount {
                            cluster_id,
                            matched_member_count: 1,
                        });
                        if self
                            .flush_cluster_chunk_direct(
                                &mut pending,
                                chunk_size,
                                description,
                                &mut on_chunk,
                            )?
                            .is_break()
                        {
                            return Ok(());
                        }
                    }
                }
            }
        }

        let mut seen_a = 0u64;
        let mut callback_err: Option<anyhow::Error> = None;
        let mut stopped = false;
        self.try_for_each_matched_multi_cluster_rev(bitmap, |raw_cid, meta| {
            if seen_a >= remaining_skip
                && let Some(cluster_id) = ClusterId::new(raw_cid)
            {
                let end = meta.first_seq_id.saturating_add(meta.member_count);
                let matched_member_count =
                    u32::try_from(bitmap.range_cardinality(meta.first_seq_id..end))
                        .unwrap_or(meta.member_count);
                pending.push(MatchedClusterCount {
                    cluster_id,
                    matched_member_count,
                });
            }
            seen_a = seen_a.saturating_add(1);
            self.flush_cluster_chunk_if_full(
                &mut pending,
                chunk_size,
                description,
                &mut on_chunk,
                &mut stopped,
                &mut callback_err,
            )
        });
        if let Some(err) = callback_err {
            return Err(err);
        }
        if stopped {
            return Ok(());
        }
        if !pending.is_empty() {
            let batch = self.materialize_cluster_records_for_pairs(&pending, description);
            let _ = on_chunk(batch)?;
        }
        Ok(())
    }

    fn select_filtered_cluster_page_winners_with_count(
        &self,
        bitmap: &RoaringBitmap,
        opts: ClusterPageMaterializeOpts,
    ) -> (Vec<MatchedClusterCount>, Option<u64>) {
        if bitmap.is_empty() {
            return (Vec::new(), Some(0));
        }
        let clamped_limit = usize::from(opts.limit.min(opts.max_limit));
        if clamped_limit == 0 {
            return (Vec::new(), None);
        }
        if opts.sort == FilterClusterSortOrder::ClusterIdDesc {
            return (
                self.select_cluster_id_desc_winners(bitmap, opts.offset, clamped_limit),
                None,
            );
        }
        let Ok(offset_usize) = usize::try_from(opts.offset) else {
            return (Vec::new(), None);
        };

        if opts.sort == FilterClusterSortOrder::ClusterIdAsc {
            return (
                self.select_cluster_id_asc_winners(bitmap, offset_usize, clamped_limit),
                None,
            );
        }
        let max_sort_window = usize::try_from(MAX_SORT_WINDOW).unwrap_or(usize::MAX);
        if offset_usize >= max_sort_window {
            return (Vec::new(), None);
        }
        let window_k = offset_usize
            .saturating_add(clamped_limit)
            .min(max_sort_window);
        let (ranked, exact_total) =
            self.select_ranked_cluster_top_k_keys_with_count(bitmap, window_k, opts.sort);
        let start = offset_usize.min(ranked.len());
        let end = start.saturating_add(clamped_limit).min(ranked.len());
        let pairs = ranked[start..end]
            .iter()
            .filter_map(|r| {
                Some(MatchedClusterCount {
                    cluster_id: ClusterId::new(r.raw_cid)?,
                    matched_member_count: r.matched_member_count,
                })
            })
            .collect();
        (pairs, exact_total)
    }

    /// Phase 1 ranked Top-$K$ cluster key selector returning lightweight `Copy` [`RankedClusterKey`]
    /// winners (`0..window_k`) and exact matched cluster count with zero header/string allocations
    /// (`INV-FED-SORT-KEY-THEN-MATERIALIZE`).
    pub(crate) fn select_ranked_cluster_top_k_keys_with_count(
        &self,
        bitmap: &RoaringBitmap,
        window_k: usize,
        sort: FilterClusterSortOrder,
    ) -> (Vec<RankedClusterKey>, Option<u64>) {
        if bitmap.is_empty() {
            return (Vec::new(), Some(0));
        }
        let max_sort_window = usize::try_from(MAX_SORT_WINDOW).unwrap_or(usize::MAX);
        let eff_k = window_k.min(max_sort_window);
        if eff_k == 0 {
            return (Vec::new(), None);
        }

        let mut sel = TopKU64Selector::with_capacity(eff_k);
        let mut range_a_count = 0usize;

        let mut broke_early = false;
        self.reader
            .try_for_each_matched_multi_cluster(bitmap, |raw_cid, meta| {
                range_a_count += 1;
                let primary_rank = match sort {
                    FilterClusterSortOrder::ClusterIdAsc => raw_cid,
                    FilterClusterSortOrder::ClusterIdDesc => !raw_cid,
                    FilterClusterSortOrder::MembersDesc => !meta.member_count,
                    FilterClusterSortOrder::MembersAsc => meta.member_count,
                    FilterClusterSortOrder::CentroidLenDesc => u32::from(!meta.centroid_len),
                    FilterClusterSortOrder::CentroidLenAsc => u32::from(meta.centroid_len),
                    FilterClusterSortOrder::MatchedMembersDesc => {
                        if !meta.member_count > sel.threshold_primary_u32() {
                            return core::ops::ControlFlow::Continue(());
                        }
                        let end = meta.first_seq_id.saturating_add(meta.member_count);
                        let matched_cnt =
                            u32::try_from(bitmap.range_cardinality(meta.first_seq_id..end))
                                .unwrap_or(meta.member_count);
                        !matched_cnt
                    }
                    FilterClusterSortOrder::MatchedMembersAsc => {
                        let end = meta.first_seq_id.saturating_add(meta.member_count);
                        u32::try_from(bitmap.range_cardinality(meta.first_seq_id..end))
                            .unwrap_or(meta.member_count)
                    }
                };
                sel.push(primary_rank, raw_cid);
                if matches!(sort, FilterClusterSortOrder::ClusterIdAsc) && range_a_count >= eff_k {
                    broke_early = true;
                    return core::ops::ControlFlow::Break(());
                }
                core::ops::ControlFlow::Continue(())
            });

        self.append_ranked_singleton_candidates(bitmap, sort, eff_k, range_a_count, &mut sel);

        let view = self.reader.index_view();
        let multi_end = view.header().multi_member_seq_end;
        let num_seqs = view.header().num_seqs;
        let exact_total = (!broke_early).then(|| {
            let range_b_count = if multi_end < num_seqs
                && let Ok(start_u32) = u32::try_from(multi_end)
                && let Ok(end_u32) = u32::try_from(num_seqs)
            {
                bitmap.range_cardinality(start_u32..end_u32)
            } else {
                0
            };
            u64::try_from(range_a_count)
                .unwrap_or(u64::MAX)
                .saturating_add(range_b_count)
        });

        let winning = sel.into_ranked_page(0, eff_k);
        if winning.is_empty() {
            return (Vec::new(), exact_total);
        }

        let num_multi = view.header().num_multi_clusters;
        let clusters = view.clusters();

        let keys = winning
            .into_iter()
            .map(|r| {
                let raw_cid = r.raw_seq_id;
                let matched_cnt = match sort {
                    FilterClusterSortOrder::MatchedMembersDesc => !r.primary_rank,
                    FilterClusterSortOrder::MatchedMembersAsc => r.primary_rank,
                    _ if u64::from(raw_cid) < num_multi => {
                        clusters.get(raw_cid as usize).map_or(1, |meta| {
                            let end = meta.first_seq_id.saturating_add(meta.member_count);
                            u32::try_from(bitmap.range_cardinality(meta.first_seq_id..end))
                                .unwrap_or(meta.member_count)
                        })
                    }
                    _ => 1,
                };
                RankedClusterKey {
                    primary_rank: r.primary_rank,
                    raw_cid,
                    matched_member_count: matched_cnt,
                }
            })
            .collect();
        (keys, exact_total)
    }

    fn select_cluster_id_asc_winners(
        &self,
        bitmap: &RoaringBitmap,
        offset_usize: usize,
        clamped_limit: usize,
    ) -> Vec<MatchedClusterCount> {
        let mut seen = 0usize;
        let mut pairs = Vec::with_capacity(clamped_limit);
        self.reader
            .try_for_each_matched_multi_cluster(bitmap, |raw_cid, meta| {
                if seen >= offset_usize
                    && let Some(cluster_id) = ClusterId::new(raw_cid)
                {
                    let end = meta.first_seq_id.saturating_add(meta.member_count);
                    let matched_member_count =
                        u32::try_from(bitmap.range_cardinality(meta.first_seq_id..end))
                            .unwrap_or(meta.member_count);
                    pairs.push(MatchedClusterCount {
                        cluster_id,
                        matched_member_count,
                    });
                }
                seen += 1;
                if pairs.len() >= clamped_limit {
                    core::ops::ControlFlow::Break(())
                } else {
                    core::ops::ControlFlow::Continue(())
                }
            });
        if pairs.len() >= clamped_limit {
            return pairs;
        }
        let view = self.reader.index_view();
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters;
        let num_seqs = view.header().num_seqs;
        if multi_end < num_seqs
            && let Ok(start_u32) = u32::try_from(multi_end)
        {
            let mut s_iter = bitmap.iter();
            s_iter.advance_to(start_u32);
            let skip_singletons = offset_usize.saturating_sub(seen);
            let remaining = clamped_limit.saturating_sub(pairs.len());
            for raw_seq_id in s_iter.skip(skip_singletons).take(remaining) {
                if u64::from(raw_seq_id) >= num_seqs {
                    break;
                }
                let Some(cluster_id) =
                    u32::try_from(num_multi + (u64::from(raw_seq_id) - multi_end))
                        .ok()
                        .and_then(ClusterId::new)
                else {
                    break;
                };
                pairs.push(MatchedClusterCount {
                    cluster_id,
                    matched_member_count: 1,
                });
            }
        }
        pairs
    }

    fn select_cluster_id_desc_winners(
        &self,
        bitmap: &RoaringBitmap,
        offset: u64,
        clamped_limit: usize,
    ) -> Vec<MatchedClusterCount> {
        let mut pairs = Vec::with_capacity(clamped_limit);
        let view = self.reader.index_view();
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters;
        let num_seqs = view.header().num_seqs;

        let mut remaining_skip = offset;
        if multi_end < num_seqs
            && let Ok(start_u32) = u32::try_from(multi_end)
        {
            let max_valid_u32 = u32::try_from(num_seqs - 1).unwrap_or(u32::MAX);
            if start_u32 <= max_valid_u32 {
                let range_b_count = bitmap.range_cardinality(start_u32..=max_valid_u32);
                if remaining_skip >= range_b_count {
                    remaining_skip = remaining_skip.saturating_sub(range_b_count);
                } else if let Some(seek_hi) =
                    range_b_desc_start_seq_id(bitmap, start_u32, max_valid_u32, remaining_skip)
                {
                    remaining_skip = 0;
                    for raw_seq_id in bitmap.range(start_u32..=seek_hi).rev().take(clamped_limit) {
                        let Some(cluster_id) =
                            u32::try_from(num_multi + (u64::from(raw_seq_id) - multi_end))
                                .ok()
                                .and_then(ClusterId::new)
                        else {
                            continue;
                        };
                        pairs.push(MatchedClusterCount {
                            cluster_id,
                            matched_member_count: 1,
                        });
                    }
                    if pairs.len() >= clamped_limit {
                        return pairs;
                    }
                }
            }
        }

        let mut seen_a = 0u64;
        self.try_for_each_matched_multi_cluster_rev(bitmap, |raw_cid, meta| {
            if seen_a >= remaining_skip
                && let Some(cluster_id) = ClusterId::new(raw_cid)
            {
                let end = meta.first_seq_id.saturating_add(meta.member_count);
                let matched_member_count =
                    u32::try_from(bitmap.range_cardinality(meta.first_seq_id..end))
                        .unwrap_or(meta.member_count);
                pairs.push(MatchedClusterCount {
                    cluster_id,
                    matched_member_count,
                });
            }
            seen_a = seen_a.saturating_add(1);
            if pairs.len() >= clamped_limit {
                core::ops::ControlFlow::Break(())
            } else {
                core::ops::ControlFlow::Continue(())
            }
        });
        pairs
    }

    fn try_for_each_matched_multi_cluster_rev<F>(&self, seed_members: &RoaringBitmap, mut f: F)
    where
        F: FnMut(u32, pvault_core::types::RawClusterMeta) -> core::ops::ControlFlow<()>,
    {
        if seed_members.is_empty() {
            return;
        }
        let view = self.reader.index_view();
        let clusters = view.clusters();
        let multi_end = view.header().multi_member_seq_end;
        if clusters.is_empty() || multi_end == 0 {
            return;
        }
        let mut cursor_end = u32::try_from(multi_end).unwrap_or(u32::MAX);
        let mut hi_c = clusters.len();
        while cursor_end > 0 && hi_c > 0 {
            let Some(raw_seq_id) = seed_members.range(0..cursor_end).next_back() else {
                break;
            };
            let Some(c) = find_cluster_containing_seq_rev(clusters, hi_c, raw_seq_id) else {
                break;
            };
            let Some(meta) = clusters.get(c) else {
                break;
            };
            let Ok(raw_cid) = u32::try_from(c) else {
                break;
            };
            if f(raw_cid, meta).is_break() {
                break;
            }
            hi_c = c;
            cursor_end = meta.first_seq_id;
        }
    }

    fn append_ranked_singleton_candidates(
        &self,
        bitmap: &RoaringBitmap,
        sort: FilterClusterSortOrder,
        window_k: usize,
        range_a_len: usize,
        sel: &mut TopKU64Selector,
    ) {
        let view = self.reader.index_view();
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters;
        let num_seqs = view.header().num_seqs;
        if multi_end >= num_seqs {
            return;
        }
        let max_singletons = match sort {
            FilterClusterSortOrder::ClusterIdAsc
            | FilterClusterSortOrder::MatchedMembersDesc
            | FilterClusterSortOrder::MembersDesc => window_k.saturating_sub(range_a_len),
            FilterClusterSortOrder::ClusterIdDesc
            | FilterClusterSortOrder::MatchedMembersAsc
            | FilterClusterSortOrder::MembersAsc => window_k,
            FilterClusterSortOrder::CentroidLenDesc | FilterClusterSortOrder::CentroidLenAsc => {
                usize::MAX
            }
        };
        if max_singletons == 0 {
            return;
        }
        let Ok(start_u32) = u32::try_from(multi_end) else {
            return;
        };

        if sort == FilterClusterSortOrder::ClusterIdDesc {
            let max_valid_u32 = u32::try_from(num_seqs - 1).unwrap_or(u32::MAX);
            for raw_seq_id in bitmap
                .range(start_u32..=max_valid_u32)
                .rev()
                .take(max_singletons)
            {
                let Ok(raw_cid) = u32::try_from(num_multi + (u64::from(raw_seq_id) - multi_end))
                else {
                    continue;
                };
                sel.push(!raw_cid, raw_cid);
            }
            return;
        }

        let seq_lens = view.seq_lens();
        let resolve_singleton_len = |raw_seq_id: u32| -> Option<u16> {
            if let Some(&len) = seq_lens.get(raw_seq_id as usize) {
                Some(len)
            } else {
                SeqId::new(raw_seq_id)
                    .and_then(|sid| view.seq_entry(sid))
                    .map(|e| e.seq_len)
            }
        };

        if matches!(
            sort,
            FilterClusterSortOrder::CentroidLenDesc | FilterClusterSortOrder::CentroidLenAsc
        ) && self.try_append_stratum_narrowed_singletons(
            bitmap,
            sort == FilterClusterSortOrder::CentroidLenDesc,
            start_u32,
            window_k,
            &resolve_singleton_len,
            sel,
        ) {
            return;
        }

        let mut s_iter = bitmap.iter();
        s_iter.advance_to(start_u32);
        for raw_seq_id in s_iter.take(max_singletons) {
            if u64::from(raw_seq_id) >= num_seqs {
                break;
            }
            let Ok(raw_cid) = u32::try_from(num_multi + (u64::from(raw_seq_id) - multi_end)) else {
                break;
            };
            let primary_rank = match sort {
                FilterClusterSortOrder::CentroidLenDesc => {
                    let Some(len) = resolve_singleton_len(raw_seq_id) else {
                        continue;
                    };
                    u32::from(!len)
                }
                FilterClusterSortOrder::CentroidLenAsc => {
                    let Some(len) = resolve_singleton_len(raw_seq_id) else {
                        continue;
                    };
                    u32::from(len)
                }
                FilterClusterSortOrder::ClusterIdAsc => raw_cid,
                FilterClusterSortOrder::ClusterIdDesc => !raw_cid,
                FilterClusterSortOrder::MatchedMembersDesc
                | FilterClusterSortOrder::MembersDesc => !1u32,
                FilterClusterSortOrder::MatchedMembersAsc | FilterClusterSortOrder::MembersAsc => {
                    1u32
                }
            };
            sel.push(primary_rank, raw_cid);
        }
    }

    fn try_append_stratum_narrowed_singletons<F>(
        &self,
        bitmap: &RoaringBitmap,
        desc: bool,
        start_u32: u32,
        window_k: usize,
        resolve_singleton_len: &F,
        sel: &mut TopKU64Selector,
    ) -> bool
    where
        F: Fn(u32) -> Option<u16>,
    {
        if bitmap.range_cardinality(start_u32..u32::MAX) <= 32_768 {
            return false;
        }
        let view = self.reader.index_view();
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters;
        let num_seqs = view.header().num_seqs;
        let meta_idx = self.reader.metadata();
        if LengthBucket::ALL
            .iter()
            .all(|&b| meta_idx.bitmap_for_length_bucket(b).is_empty())
        {
            return false;
        }
        let buckets_iter: [LengthBucket; LengthBucket::COUNT] = if desc {
            let mut rev = LengthBucket::ALL;
            rev.reverse();
            rev
        } else {
            LengthBucket::ALL
        };
        let mut accumulated_singletons = 0usize;
        for bucket in buckets_iter {
            let best_possible_primary = if desc {
                u32::from(!bucket.max_len())
            } else {
                u32::from(bucket.min_len())
            };
            if best_possible_primary > sel.threshold_primary_u32() {
                break;
            }
            let stratum = bitmap & meta_idx.bitmap_for_length_bucket(bucket);
            if stratum.is_empty() {
                continue;
            }
            let mut s_iter = stratum.iter();
            s_iter.advance_to(start_u32);
            for raw_seq_id in s_iter {
                if u64::from(raw_seq_id) >= num_seqs {
                    break;
                }
                let Ok(raw_cid) = u32::try_from(num_multi + (u64::from(raw_seq_id) - multi_end))
                else {
                    break;
                };
                let Some(len) = resolve_singleton_len(raw_seq_id) else {
                    continue;
                };
                let primary_rank = if desc {
                    u32::from(!len)
                } else {
                    u32::from(len)
                };
                sel.push(primary_rank, raw_cid);
                accumulated_singletons += 1;
            }
            if accumulated_singletons >= window_k {
                break;
            }
        }
        true
    }
}

/// Cohesive execution options for declarative [`QueryStatement`] evaluation across CLI, MCP, and REST
/// (`INV-QUERY-STATEMENT-4SURFACE-4`, `INV-TRACK2-HISTOGRAM-OPTIN-2`, `INV-TRACK2-EXPLAIN-PARITY-3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct QueryStatementExecOptions {
    pub explain: bool,
    pub default_limit: u16,
    pub max_limit: u16,
    pub histograms: FilterHistogramPolicy,
    pub explain_mode: ExplainExecutionMode,
    /// Description policy used when `stmt.select == QuerySelectSpec::All` (explicit `SELECT`
    /// always overrides this based on whether `description`/`centroid_description` is selected).
    pub default_description_policy: FilterDescriptionPolicy,
}

impl Default for QueryStatementExecOptions {
    fn default() -> Self {
        Self {
            explain: false,
            default_limit: DEFAULT_FILTER_PAGE_LIMIT,
            max_limit: MAX_FILTER_PAGE_LIMIT,
            histograms: FilterHistogramPolicy::SkipHistograms,
            explain_mode: ExplainExecutionMode::SummaryWithCounts,
            default_description_policy: FilterDescriptionPolicy::IncludeDescription,
        }
    }
}

/// Materialized `.p3d` chain record returned by `FROM structures` [`QueryStatement`] execution.
/// Rounds a crystallographic/cryo-EM resolution in Ångströms (`f32`) to an exact 2-decimal `f64`
/// for noise-free JSON serialization (`1.83`, `2.9` instead of `1.8299999`, `2.8999999`).
#[inline]
#[must_use]
pub fn round_resolution_angstroms_2dp(v: f32) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (f64::from(v) * 100.0).round() / 100.0
}

#[expect(
    clippy::ref_option,
    clippy::trivially_copy_pass_by_ref,
    reason = "serde serialize_with requires &Option<T> signature"
)]
fn serialize_opt_resolution_2dp<S: serde::Serializer>(
    val: &Option<f32>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match val {
        Some(v) if v.is_finite() => serializer.serialize_f64(round_resolution_angstroms_2dp(*v)),
        _ => serializer.serialize_none(),
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueryStructureChainDto {
    pub chain_id: P3dChainId,
    pub accession: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_accession: Option<String>,
    pub description: String,
    pub tax_id: Option<TaxId>,
    pub span_len: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_span: Option<CanonicalSpan1>,
    pub conf_count: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hinge_residues: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hinge_rmsd: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_plddt: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_plddt: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_b_factor: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_b_factor: Option<f32>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_opt_resolution_2dp"
    )]
    pub resolution_angstroms: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub helix_pct: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sheet_pct: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coil_pct: Option<f32>,
    pub source: String,
    #[serde(default)]
    pub license: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cofactors: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub biophysics: Option<BiophysicsSummaryDto>,
}

/// Paginated report returned by `FROM structures` [`QueryStatement`] execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueryStructuresReportDto {
    pub target: String,
    #[serde(default)]
    pub total_chains: u64,
    pub matched_chain_count: u64,
    pub offset: u64,
    pub limit: u16,
    pub sort: FilterSortOrder,
    #[serde(default)]
    pub sort_chain: FilterSortChain,
    #[serde(default)]
    pub float_precision: FilterFloatPrecision,
    pub has_more: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_columns: Option<Vec<String>>,
    /// Parallel sequence strings populated strictly when `SELECT` includes `sequence`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequences: Option<Vec<String>>,
    pub chains: Vec<QueryStructureChainDto>,
}

/// Paginated report returned by `FROM <vault>` / `FROM <v1> UNION <v2>` [`QueryStatement`] execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueryVaultsReportDto {
    pub target: String,
    pub summary: MetadataFilterSummaryDto,
    pub sort_chain: String,
    #[serde(default)]
    pub float_precision: FilterFloatPrecision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_columns: Option<Vec<String>>,
    /// Parallel sequence strings populated strictly when `SELECT` includes `sequence`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequences: Option<Vec<String>>,
    #[serde(default)]
    pub histograms_included: bool,
}

/// Paginated report returned by `FROM <vault> ... GROUP BY cluster` [`QueryStatement`] execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueryClustersReportDto {
    pub target: String,
    pub summary: MetadataFilterSummaryDto,
    pub clusters: Vec<FilteredClusterRecordDto>,
    pub sort: String,
    #[serde(default)]
    pub float_precision: FilterFloatPrecision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_columns: Option<Vec<String>>,
    #[serde(default)]
    pub histograms_included: bool,
}

/// Closed sum type produced by declarative [`QueryStatement`] execution (`INV-QUERY-STATEMENT-4SURFACE-4`).
#[derive(Clone, Debug)]
pub enum QueryStatementOutcome {
    Explain {
        target: String,
        statement: String,
        plan: Box<QueryExplainPlanDto>,
    },
    Vaults(Box<QueryVaultsReportDto>),
    Clusters(Box<QueryClustersReportDto>),
    Structures(Box<QueryStructuresReportDto>),
}

/// Builds a bounded [`FilterPageRequest`] from a parsed [`QueryStatement`] and caller [`QueryStatementExecOptions`].
#[must_use]
pub fn page_request_for_query_statement(
    stmt: &QueryStatement,
    opts: QueryStatementExecOptions,
) -> FilterPageRequest {
    let sort_chain = stmt.sequence_sort_chain();
    let offset = stmt.offset.unwrap_or(0);
    let limit = stmt
        .limit
        .map_or(opts.default_limit, |l| l.min(opts.max_limit))
        .min(opts.max_limit);
    let float_precision = stmt
        .float_precision
        .unwrap_or(FilterFloatPrecision::Quantized);
    let projection = match stmt.select {
        QuerySelectSpec::All => {
            FilterRecordProjection::new(opts.default_description_policy, stmt.projection.biophysics)
        }
        QuerySelectSpec::Columns(_) => stmt.projection,
    };
    FilterPageRequest::new(offset, limit, sort_chain.primary())
        .with_sort_chain(sort_chain)
        .with_histograms(opts.histograms)
        .with_projection(projection)
        .with_float_precision(float_precision)
        .with_explain_mode(opts.explain_mode)
}

#[inline]
fn selected_columns_from_spec(select: &QuerySelectSpec) -> Option<Vec<String>> {
    select.column_names()
}

/// Demand-gated cold hydration toggles for [`QueryStructureChainDto`] materialization.
///
/// Leaves `hinge_residues` and `hinge_rmsd` uncomputed (`None`) on default `SELECT *` queries so
/// `FROM structures` never touches cold `.p3d.pack` rANS/NeRF blocks unless explicitly requested
/// by `SELECT` or `ORDER BY hinge_rmsd_desc`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct StructureChainHydration {
    pub include_biophysics: bool,
    pub include_hinge_residues: bool,
    pub include_hinge_rmsd: bool,
}

impl StructureChainHydration {
    /// Derives demand-gated hydration flags from a parsed `SELECT` spec and `ORDER BY` sort chain.
    #[inline]
    #[must_use]
    pub fn from_query(select: &QuerySelectSpec, sort_chain: FilterSortChain) -> Self {
        let sort_has_hinge = sort_chain.as_slice().iter().any(|k| k.is_hinge_rmsd_sort());
        Self {
            include_biophysics: select.needs_biophysics(),
            include_hinge_residues: select.needs_hinge_residues() || sort_has_hinge,
            include_hinge_rmsd: select.needs_hinge_rmsd() || sort_has_hinge,
        }
    }
}

/// Materializes a [`QueryStructureChainDto`] honoring explicit [`StructureChainHydration`] and
/// [`FilterFloatPrecision`].
#[must_use]
pub fn materialize_structure_chain_dto_with_hydration(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cid: P3dChainId,
    projection: FilterRecordProjection,
    hydration: StructureChainHydration,
    float_precision: FilterFloatPrecision,
) -> Option<QueryStructureChainDto> {
    let view = p3d.index_view();
    let c_idx = cid.get() as usize;
    let entry = view.chain_entry(cid)?;
    let soa = view.soa_3d();
    let sid = SeqId::new(cid.get())?;
    let p1d = p3d.companion_p1d();
    let (accession, description) = if projection.includes_description() {
        p1d.metadata()
            .get_header(sid)
            .unwrap_or_else(|_| (format!("chain_{}", cid.get()), String::new()))
    } else {
        let acc = p1d
            .metadata()
            .get_accession(sid)
            .unwrap_or_else(|_| format!("chain_{}", cid.get()));
        (acc, String::new())
    };
    let secondary_accession = p3d.secondary_accession(cid).map(str::to_owned);
    let tax_id = p1d.metadata().seq_tax_id(sid);
    let canonical_span = CanonicalSpan0::from_raw(entry.span_start, entry.span_len).map(Into::into);
    let (source_label, license_label) = soa.source_and_license_labels(c_idx);
    let source = source_label.to_owned();
    let license = license_label.to_owned();
    let dssp_pct = |q: u8| (q <= 200).then(|| f32::from(q) * 0.5);
    let cofactors: Vec<String> = soa
        .chain_cofactors(c_idx)
        .into_iter()
        .filter(|c| !c.is_non_biological_hetatm())
        .map(|c| c.as_str().to_owned())
        .collect();
    let conf_count = soa.conf_count(c_idx);
    let (hinge_residues, hinge_rmsd) = if conf_count < 2 {
        (None, None)
    } else if hydration.include_hinge_residues && hydration.include_hinge_rmsd {
        match p3d.chain_hinge_metrics_with_view(&view, cid) {
            Ok(m) => (Some(m.active_hinge_residues), Some(m.hinge_backbone_rmsd)),
            Err(_) => (None, None),
        }
    } else if hydration.include_hinge_residues {
        (
            p3d.chain_active_hinge_residues_with_view(&view, cid).ok(),
            None,
        )
    } else if hydration.include_hinge_rmsd {
        (
            None,
            p3d.chain_hinge_backbone_rmsd_with_view(&view, cid).ok(),
        )
    } else {
        (None, None)
    };
    let biophysics = if hydration.include_biophysics {
        materialize_p1d_chain_biophysics(
            p1d,
            sid,
            float_precision.is_exact() || projection.requires_exact_biophysics(),
        )
    } else {
        None
    };

    Some(QueryStructureChainDto {
        chain_id: cid,
        accession,
        secondary_accession,
        description,
        tax_id,
        span_len: entry.span_len,
        canonical_span,
        conf_count,
        hinge_residues,
        hinge_rmsd,
        mean_plddt: soa.predicted_mean_plddt_at(c_idx),
        min_plddt: soa.predicted_min_plddt_at(c_idx),
        mean_b_factor: soa.experimental_mean_bfactor_at(c_idx),
        max_b_factor: soa.experimental_max_bfactor_at(c_idx),
        resolution_angstroms: soa
            .resolution(c_idx)
            .map(|r| f32::from(r.hundredths()) / 100.0),
        helix_pct: dssp_pct(soa.helix_pct_q(c_idx)),
        sheet_pct: dssp_pct(soa.sheet_pct_q(c_idx)),
        coil_pct: dssp_pct(soa.coil_pct_q(c_idx)),
        source,
        license,
        cofactors,
        biophysics,
    })
}

fn materialize_p1d_chain_biophysics(
    p1d: &VaultReader<pvault_storage::backend::LocalMmapStorage>,
    sid: SeqId,
    exact_decode: bool,
) -> Option<BiophysicsSummaryDto> {
    let seq_idx = sid.get() as usize;
    let curated_sp = p1d.has_curated_signal_peptide();
    let sp_prov = if curated_sp {
        pvault_core::biophysics::SignalPeptideProvenance::Curated
    } else {
        pvault_core::biophysics::SignalPeptideProvenance::Predicted
    };
    let view = p1d.index_view();
    let soa_opt = view.soa_biophys();
    if !exact_decode
        && let Some(ref soa) = soa_opt
        && !soa.has_unresolved_topology_sentinel(seq_idx)
        && let Some(entry) = view.seq_entry(sid)
        && let Some(dto) = BiophysicsSummaryDto::from_soa_quantized_with_clusters(
            soa,
            seq_idx,
            entry.seq_len,
            view.clusters().seq_offsets(),
        )
    {
        return Some(dto.with_sp_provenance(sp_prov));
    }
    let residues = p1d.decode_sequence(sid).ok()?;
    let termini = p1d.seq_termini_at(sid);
    Some(crate::dsl::eval::hydrate_biophysics_for_vault_seq(
        pvault_core::types::PolypeptideSlice::with_termini(&residues, termini),
        soa_opt.as_ref(),
        seq_idx,
        curated_sp,
    ))
}

fn decode_chain_sequences(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    chains: &[QueryStructureChainDto],
) -> Vec<String> {
    let p1d = p3d.companion_p1d();
    let mut scratch = Vec::with_capacity(512);
    let mut out = Vec::with_capacity(chains.len());
    for ch in chains {
        scratch.clear();
        let ok = p3d
            .unpack_chain_residues_window(ch.chain_id, 0, ch.span_len, &mut scratch)
            .unwrap_or(false);
        if !ok
            && let Some(sid) = SeqId::new(ch.chain_id.get())
            && let Ok(res) = p1d.decode_sequence(sid)
        {
            scratch = res;
        }
        let s: String = scratch.iter().map(|r| r.to_ascii_upper() as char).collect();
        out.push(s);
    }
    out
}

type CachedVaultClusterSlot = (
    usize,
    Option<(ClusterId, crate::reader::CentroidProfile, Bytes)>,
);

fn decode_vault_group_record_sequences<S: VaultStorage>(
    group: &VaultGroup<S>,
    records: &[FilteredSeqRecordDto],
) -> Vec<String> {
    let mut cache: Option<CachedVaultClusterSlot> = None;
    let mut scratch: Vec<Residue> = Vec::with_capacity(512);
    let mut out = Vec::with_capacity(records.len());
    for rec in records {
        let target_idx = if group.targets.len() == 1 {
            0
        } else if let Some(vname) = rec.vault.as_deref() {
            group
                .targets
                .iter()
                .position(|(n, _)| n == vname)
                .unwrap_or(0)
        } else {
            0
        };
        let Some((_, svc)) = group.targets.get(target_idx) else {
            out.push(String::new());
            continue;
        };
        let (_, slot) = match &mut cache {
            Some((cached_idx, _)) if *cached_idx == target_idx => {
                cache.get_or_insert((target_idx, None))
            }
            slot => slot.insert((target_idx, None)),
        };
        scratch.clear();
        let ok = svc
            .reader()
            .decode_sequence_with_cluster_cache(rec.seq_id, slot, &mut scratch)
            .is_ok();
        if ok {
            out.push(scratch.iter().map(|r| r.to_ascii_upper() as char).collect());
        } else {
            out.push(String::new());
        }
    }
    out
}

/// Executes a parsed `FROM structures` [`QueryStatement`] over `p3d` and optional `relational_services`
/// (`INV-QUERY-STATEMENT-4SURFACE-4`).
pub fn execute_structures_query_statement<S: VaultStorage>(
    p3d: &Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    relational_services: &[&VaultService<S>],
    stmt: &QueryStatement,
    raw_stmt: &str,
    opts: QueryStatementExecOptions,
) -> anyhow::Result<QueryStatementOutcome> {
    execute_structures_query_statement_with_bitmap(p3d, relational_services, stmt, raw_stmt, opts)
        .map(|(outcome, _)| outcome)
}

/// Executes a parsed `FROM structures` [`QueryStatement`] and also returns the full matched `.p3d`
/// chain bitmap (`0..num_chains`) for single-pass session handle minting without re-evaluating the
/// filter (`INV-W2A-ZERO-REDUNDANT-PASS-4`).
pub fn execute_structures_query_statement_with_bitmap<S: VaultStorage>(
    p3d: &Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    relational_services: &[&VaultService<S>],
    stmt: &QueryStatement,
    raw_stmt: &str,
    opts: QueryStatementExecOptions,
) -> anyhow::Result<(QueryStatementOutcome, RoaringBitmap)> {
    if !matches!(stmt.from, QueryFromTarget::Structures) {
        anyhow::bail!("Expected 'FROM structures' query statement");
    }
    let page = page_request_for_query_statement(stmt, opts);
    let sort_chain = page.effective_sort_chain();
    let spec = MetadataFilterSpec::new(stmt.where_expr.clone()).with_page(page);
    if opts.explain {
        let raw_where = format_filter_expr(&stmt.where_expr);
        let plan = build_p3d_chain_explain_plan(p3d, &spec, Some(&raw_where));
        return Ok((
            QueryStatementOutcome::Explain {
                target: "structures".to_owned(),
                statement: raw_stmt.trim().to_owned(),
                plan: Box::new(plan),
            },
            RoaringBitmap::new(),
        ));
    }

    let chain_bm = eval_p3d_chain_filter_expr_with_precision(
        p3d,
        relational_services,
        &stmt.where_expr,
        page.float_precision,
    )?;
    let matched_chain_count = chain_bm.len();
    let selected_ids = select_sorted_p3d_chain_ids(p3d, &chain_bm, page, sort_chain)?;
    let hydration = StructureChainHydration::from_query(&stmt.select, sort_chain);
    let mut chains = Vec::with_capacity(selected_ids.len());
    for raw_cid in selected_ids {
        if let Some(cid) = P3dChainId::new(raw_cid)
            && let Some(dto) = materialize_structure_chain_dto_with_hydration(
                p3d,
                cid,
                stmt.projection,
                hydration,
                page.float_precision,
            )
        {
            chains.push(dto);
        }
    }
    let sequences = stmt
        .select
        .needs_sequence()
        .then(|| decode_chain_sequences(p3d, &chains));
    let next_end = page
        .offset
        .saturating_add(u64::try_from(chains.len()).unwrap_or(0));
    let has_more = page.limit > 0 && next_end < matched_chain_count;

    Ok((
        QueryStatementOutcome::Structures(Box::new(QueryStructuresReportDto {
            target: "structures".to_owned(),
            total_chains: p3d.index_view().header().num_chains,
            matched_chain_count,
            offset: page.offset,
            limit: page.limit,
            sort: sort_chain.primary(),
            sort_chain,
            float_precision: page.float_precision,
            has_more,
            selected_columns: selected_columns_from_spec(&stmt.select),
            sequences,
            chains,
        })),
        chain_bm,
    ))
}

/// Selects `[page.offset .. page.offset + page.limit)` sorted `.p3d` `chain_id`s from `chain_bm`
/// via the co-indexed `.p3d.p1d` + `.p3d` [`VaultService`] (`seq_id == chain_id`).
pub fn select_sorted_p3d_chain_ids(
    p3d: &Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    chain_bm: &RoaringBitmap,
    page: FilterPageRequest,
    sort_chain: FilterSortChain,
) -> anyhow::Result<Vec<u32>> {
    crate::dsl::eval::validate_sort_chain_window(page, sort_chain)?;
    if page.limit == 0 || chain_bm.is_empty() {
        return Ok(Vec::new());
    }
    let coindexed_svc =
        VaultService::new(Arc::clone(p3d.companion_p1d())).with_structure_vault(Arc::clone(p3d));
    let effective_page = page.with_sort_chain(sort_chain);
    coindexed_svc.select_sorted_page_raw_ids(chain_bm, effective_page)
}

/// Executes a parsed `FROM <vault>` / `FROM <v1> UNION <v2>` [`QueryStatement`] over `group`
/// (`INV-QUERY-STATEMENT-4SURFACE-4`).
pub fn execute_vault_group_query_statement<S: VaultStorage>(
    group: &VaultGroup<S>,
    stmt: &QueryStatement,
    raw_stmt: &str,
    opts: QueryStatementExecOptions,
) -> anyhow::Result<QueryStatementOutcome> {
    let page = page_request_for_query_statement(stmt, opts);
    let spec = MetadataFilterSpec::new(stmt.where_expr.clone()).with_page(page);
    let histograms_included = opts.histograms == FilterHistogramPolicy::IncludeHistograms;

    if stmt.is_grouped_by_cluster() {
        let cluster_sort = stmt.cluster_sort_order();
        if opts.explain {
            let raw_where = format_filter_expr(&stmt.where_expr);
            let plan = group.explain_filter_metadata_with_mode(
                &spec,
                Some(&raw_where),
                QueryExplainTargetMode::ClustersGrouped(cluster_sort),
            )?;
            return Ok(QueryStatementOutcome::Explain {
                target: group.target_label.clone(),
                statement: raw_stmt.trim().to_owned(),
                plan: Box::new(plan),
            });
        }
        let cluster_page = super::FederatedClusterFilterPageRequest {
            offset: page.offset,
            limit: page.limit,
            max_limit: opts.max_limit,
            sort: cluster_sort,
            description: page.projection.description,
        };
        let (summary, mut clusters) = group.filter_clusters_with_summary(&spec, cluster_page)?;
        if let [(vname, _)] = group.targets.as_slice() {
            for c in &mut clusters {
                if c.vault.is_none() {
                    c.vault = Some(vname.clone());
                }
            }
        }
        return Ok(QueryStatementOutcome::Clusters(Box::new(
            QueryClustersReportDto {
                target: group.target_label.clone(),
                summary,
                clusters,
                sort: cluster_sort.as_str().to_owned(),
                float_precision: page.float_precision,
                selected_columns: selected_columns_from_spec(&stmt.select),
                histograms_included,
            },
        )));
    }

    let sort_chain = page.effective_sort_chain();
    if opts.explain {
        let raw_where = format_filter_expr(&stmt.where_expr);
        let plan = group.explain_filter_metadata_with_mode(
            &spec,
            Some(&raw_where),
            QueryExplainTargetMode::from_execution_mode(opts.explain_mode),
        )?;
        return Ok(QueryStatementOutcome::Explain {
            target: group.target_label.clone(),
            statement: raw_stmt.trim().to_owned(),
            plan: Box::new(plan),
        });
    }
    let mut summary = group.filter_metadata_with_summary(&spec)?;
    if let [(vname, _)] = group.targets.as_slice() {
        for r in &mut summary.records {
            if r.vault.is_none() {
                r.vault = Some(vname.clone());
            }
        }
    }
    let sequences = stmt
        .select
        .needs_sequence()
        .then(|| decode_vault_group_record_sequences(group, &summary.records));
    Ok(QueryStatementOutcome::Vaults(Box::new(
        QueryVaultsReportDto {
            target: group.target_label.clone(),
            summary,
            sort_chain: sort_chain.format_wire(),
            float_precision: page.float_precision,
            selected_columns: selected_columns_from_spec(&stmt.select),
            sequences,
            histograms_included,
        },
    )))
}

/// Computes the inclusive upper `SeqId` bound in Range B (`start_u32..=max_valid_u32`) for
/// reverse-ordinal `ClusterIdDesc` skipping `offset` Range B singletons in $O(\text{containers})$
/// time via `RoaringBitmap::rank` + `RoaringBitmap::select`.
#[inline]
fn range_b_desc_start_seq_id(
    bitmap: &RoaringBitmap,
    start_u32: u32,
    max_valid_u32: u32,
    offset: u64,
) -> Option<u32> {
    if offset == 0 {
        return Some(max_valid_u32);
    }
    let total_le_max = bitmap.rank(max_valid_u32);
    let target_rank = total_le_max.checked_sub(1)?.checked_sub(offset)?;
    let rank_u32 = u32::try_from(target_rank).ok()?;
    let seq_id = bitmap.select(rank_u32)?;
    (seq_id >= start_u32 && seq_id <= max_valid_u32).then_some(seq_id)
}

/// Finds the unique Range A multi-member cluster `c < hi_c` whose `seq_id_range` contains
/// `raw_seq_id` using backward exponential gallop + binary search ($O(\log \Delta c)$).
#[inline]
fn find_cluster_containing_seq_rev(
    clusters: pvault_storage::format::ClusterDirView<'_>,
    hi_c: usize,
    raw_seq_id: u32,
) -> Option<usize> {
    let last = hi_c.checked_sub(1)?;
    if let Some(r) = clusters.seq_id_range(last)
        && raw_seq_id >= r.start
    {
        return (raw_seq_id < r.end).then_some(last);
    }
    let mut hi = last;
    let mut step = 1usize;
    let mut lo = last.saturating_sub(step);
    while lo > 0
        && clusters
            .seq_id_range(lo)
            .is_some_and(|r| raw_seq_id < r.start)
    {
        hi = lo;
        step = step.saturating_mul(2);
        lo = hi.saturating_sub(step);
    }
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if clusters
            .seq_id_range(mid)
            .is_some_and(|r| r.start <= raw_seq_id)
        {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let r = clusters.seq_id_range(lo)?;
    (r.start <= raw_seq_id && raw_seq_id < r.end).then_some(lo)
}

/// Actionable diagnostic emitted strictly on zero-hit queries/filters when a positive `tax_id`
/// equality or `IN (...)` predicate targets an internal supra-species NCBI taxonomy node
/// (`INV-TAX-INTERNAL-NODE-HINT-ZERO-HOT-OVERHEAD-1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InternalTaxonNodeHint {
    pub tax_id: TaxId,
    pub scientific_name: String,
}

impl InternalTaxonNodeHint {
    /// Formats a standalone sentence suitable for JSON `"hint"` fields.
    #[must_use]
    pub fn format_json_hint(&self) -> String {
        let tid = self.tax_id.get();
        if self.scientific_name.is_empty() {
            format!(
                "TaxID {tid} is an internal taxonomy node; use clade={tid} instead of tax_id={tid} to match descendant species."
            )
        } else {
            format!(
                "TaxID {tid} ({}) is an internal taxonomy node; use clade={tid} instead of tax_id={tid} to match descendant species.",
                self.scientific_name
            )
        }
    }

    /// Formats a leading `"; hint: ..."` suffix suitable for appending to zero-hit error messages.
    #[must_use]
    pub fn format_error_suffix(&self) -> String {
        let tid = self.tax_id.get();
        if self.scientific_name.is_empty() {
            format!(
                "; hint: TaxID {tid} is an internal taxonomy node — use clade={tid} instead of tax_id={tid} to match descendant species"
            )
        } else {
            format!(
                "; hint: TaxID {tid} ({}) is an internal taxonomy node — use clade={tid} instead of tax_id={tid} to match descendant species",
                self.scientific_name
            )
        }
    }
}

/// Inspects a parsed [`FilterExpr`] AST (strictly on cold zero-hit paths) for the first
/// positive-polarity `tax_id = <id>` / `tax_id IN (...)` predicate targeting an internal
/// supra-species NCBI taxonomy node (`euler.end > euler.start && species_tax_id.is_none()`).
#[must_use]
pub fn internal_taxon_node_clade_hint(
    expr: &FilterExpr,
    tax: &pvault_storage::taxonomy::TaxPvtaxView,
) -> Option<InternalTaxonNodeHint> {
    extract_internal_taxon_node_hint(expr, false, tax)
}

fn check_internal_taxon_node(
    tid: TaxId,
    tax: &pvault_storage::taxonomy::TaxPvtaxView,
) -> Option<InternalTaxonNodeHint> {
    let node = tax.resolve_tax_id(tid)?;
    if node.euler.end.get() > node.euler.start.get() && node.species_tax_id.is_none() {
        Some(InternalTaxonNodeHint {
            tax_id: tid,
            scientific_name: node.scientific_name.to_owned(),
        })
    } else {
        None
    }
}

fn extract_internal_taxon_node_hint(
    expr: &FilterExpr,
    negated: bool,
    tax: &pvault_storage::taxonomy::TaxPvtaxView,
) -> Option<InternalTaxonNodeHint> {
    match expr {
        FilterExpr::Pred(FieldPredicate::TaxId(np)) => {
            if np.is_negated() != negated {
                return None;
            }
            match &np.pred {
                PositiveNumericPredicate::Compare {
                    op: PositiveCompOp::Eq,
                    val,
                } => check_internal_taxon_node(*val, tax),
                PositiveNumericPredicate::InSet { values } => values
                    .iter()
                    .find_map(|&tid| check_internal_taxon_node(tid, tax)),
                PositiveNumericPredicate::Interval { lo, hi }
                    if lo.is_included() && hi.is_included() && lo.value == hi.value =>
                {
                    check_internal_taxon_node(lo.value, tax)
                }
                PositiveNumericPredicate::Compare { .. }
                | PositiveNumericPredicate::Interval { .. } => None,
            }
        }
        FilterExpr::Not(inner) => extract_internal_taxon_node_hint(inner, !negated, tax),
        FilterExpr::ClustersOf(inner) | FilterExpr::Chain(inner) | FilterExpr::Protein(inner) => {
            extract_internal_taxon_node_hint(inner, negated, tax)
        }
        FilterExpr::And(children) | FilterExpr::Or(children) => children
            .iter()
            .find_map(|c| extract_internal_taxon_node_hint(c, negated, tax)),
        FilterExpr::All
        | FilterExpr::Empty
        | FilterExpr::Handle(_)
        | FilterExpr::Bitmap(_)
        | FilterExpr::Abs(_)
        | FilterExpr::Pred(_) => None,
    }
}

impl<S: VaultStorage> VaultService<S> {
    /// Cold-path zero-hit diagnostic: checks whether `expr` targets an internal supra-species
    /// NCBI taxonomy node via `tax_id=` when `tax.pvtax` is attached.
    #[must_use]
    pub fn internal_taxon_node_clade_hint(
        &self,
        expr: &FilterExpr,
    ) -> Option<InternalTaxonNodeHint> {
        let tax = self.reader.metadata().taxonomy()?;
        internal_taxon_node_clade_hint(expr, tax)
    }

    /// Cold-path zero-hit diagnostic parsing an optional raw `WHERE` clause string; returns
    /// `None` gracefully if the string is empty, unparseable, or `tax.pvtax` is absent.
    #[must_use]
    pub fn internal_taxon_node_clade_hint_from_where(
        &self,
        where_clause: &str,
    ) -> Option<InternalTaxonNodeHint> {
        let tax = self.reader.metadata().taxonomy()?;
        let expr = FilterExpr::parse_opt(Some(where_clause)).ok()?;
        internal_taxon_node_clade_hint(&expr, tax)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_storage::format::IntegrityPolicy;
    use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};

    fn build_test_tax_view(dir: &std::path::Path) -> TaxPvtaxView {
        let taxdump_dir = dir.join("taxdump");
        std::fs::create_dir_all(&taxdump_dir).expect("mkdir");
        // Include species 9606 (Homo sapiens) WITH child subspecies 63221 (Neanderthal) to verify
        // that species nodes with subspecies children are NOT misclassified as supra-species clades!
        std::fs::write(
            taxdump_dir.join("nodes.dmp"),
            "1\t|\t1\t|\tno rank\t|\n\
             2759\t|\t1\t|\tsuperkingdom\t|\n\
             2763\t|\t2759\t|\tphylum\t|\n\
             130081\t|\t2763\t|\tspecies\t|\n\
             9606\t|\t2759\t|\tspecies\t|\n\
             63221\t|\t9606\t|\tsubspecies\t|\n",
        )
        .expect("nodes");
        std::fs::write(
            taxdump_dir.join("names.dmp"),
            "1\t|\troot\t|\t\t|\tscientific name\t|\n\
             2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
             2763\t|\tRhodophyta\t|\t\t|\tscientific name\t|\n\
             130081\t|\tGaldieria sulphuraria\t|\t\t|\tscientific name\t|\n\
             9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n\
             63221\t|\tHomo sapiens neanderthalensis\t|\t\t|\tscientific name\t|\n",
        )
        .expect("names");
        let pvtax_path = dir.join("tax.pvtax");
        let src = TaxonomyInputSource::detect(&taxdump_dir).expect("detect");
        TaxPvtaxBuilder::build_to_file(&src, &pvtax_path, "2026_01").expect("build");
        TaxPvtaxView::open(&pvtax_path, IntegrityPolicy::VerifyAllCrc32c).expect("open")
    }

    #[test]
    fn internal_taxon_node_clade_hint_respects_ast_polarity_and_species_rank() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let tax = build_test_tax_view(tmp.path());

        // Positive equality on internal phylum 2763 -> hint emitted.
        let expr_eq = FilterExpr::parse_opt(Some("cluster_id = 0 AND tax_id = 2763")).expect("eq");
        let hint = internal_taxon_node_clade_hint(&expr_eq, &tax).expect("hint for 2763");
        assert_eq!(hint.tax_id, TaxId::new(2763).expect("tid"));
        assert_eq!(hint.scientific_name, "Rhodophyta");
        assert_eq!(
            hint.format_json_hint(),
            "TaxID 2763 (Rhodophyta) is an internal taxonomy node; use clade=2763 instead of tax_id=2763 to match descendant species."
        );

        // Positive IN list mixing species + internal node -> detects 2763.
        let expr_in = FilterExpr::parse_opt(Some("tax_id IN (9606, 2763)")).expect("in");
        assert_eq!(
            internal_taxon_node_clade_hint(&expr_in, &tax).map(|h| h.tax_id.get()),
            Some(2763)
        );

        // Double negation NOT (tax_id != 2763) -> positive equality -> detects 2763.
        let expr_dbl_neg = FilterExpr::parse_opt(Some("NOT (tax_id != 2763)")).expect("dbl neg");
        assert_eq!(
            internal_taxon_node_clade_hint(&expr_dbl_neg, &tax).map(|h| h.tax_id.get()),
            Some(2763)
        );

        // Negated predicates must NOT trigger hint.
        let expr_ne = FilterExpr::parse_opt(Some("tax_id != 2763")).expect("ne");
        assert!(internal_taxon_node_clade_hint(&expr_ne, &tax).is_none());
        let expr_not_eq = FilterExpr::parse_opt(Some("NOT (tax_id = 2763)")).expect("not eq");
        assert!(internal_taxon_node_clade_hint(&expr_not_eq, &tax).is_none());

        // Inequality range must NOT trigger hint.
        let expr_gt = FilterExpr::parse_opt(Some("tax_id > 2763")).expect("gt");
        assert!(internal_taxon_node_clade_hint(&expr_gt, &tax).is_none());

        // Species node 9606 (even with subspecies 63221!) and leaf species 130081 must NOT trigger hint.
        let expr_sp_with_sub = FilterExpr::parse_opt(Some("tax_id = 9606")).expect("9606");
        assert!(internal_taxon_node_clade_hint(&expr_sp_with_sub, &tax).is_none());
        let expr_leaf = FilterExpr::parse_opt(Some("tax_id = 130081")).expect("130081");
        assert!(internal_taxon_node_clade_hint(&expr_leaf, &tax).is_none());

        // Unknown TaxId must NOT trigger hint.
        let expr_unknown = FilterExpr::parse_opt(Some("tax_id = 9999999")).expect("unknown");
        assert!(internal_taxon_node_clade_hint(&expr_unknown, &tax).is_none());
    }
}
