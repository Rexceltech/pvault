//! 4-Tier Metadata Filtering & Cluster Page Materialization (`pvault_query::service::filter`).

use super::{
    FilterClusterSortOrder, FilteredClusterRecordDto, MAX_FILTER_PAGE_LIMIT, MAX_SORT_WINDOW,
    MetadataFilterReport, MetadataFilterSpec, VaultService,
};
use crate::dsl::eval::fused::motif_eval::ExactMemberPass3ASpec;
use crate::dsl::eval::{ClusterCountSource, DslEval, DslVaultEnv};
use crate::dsl::{
    ConstellationSpec, FieldPredicate, FilterExpr, FilterPageRequest, FilteredSeqRecordDto,
    PredicatePolarity,
};
use crate::p3d_join::{P3dJoinEntry, P3dJoinIndex};
use pvault_core::sort::TopKU64Selector;
use pvault_core::types::{ClusterId, LengthBucket, Residue, SeqId};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use roaring::RoaringBitmap;
use std::sync::Arc;

impl<S: VaultStorage> DslVaultEnv<S> for VaultService<S> {
    #[inline]
    fn reader(&self) -> &Arc<VaultReader<S>> {
        Self::reader(self)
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

impl<S: VaultStorage> VaultService<S> {
    #[inline]
    pub(crate) fn full_universe_bitmap(&self) -> RoaringBitmap {
        DslEval::new(self).full_universe_bitmap()
    }

    /// Evaluates a [`FilterExpr`] with exact member semantics, returning the matching
    /// `RoaringBitmap` of sequence IDs.
    pub fn evaluate_filter_expr(&self, expr: &FilterExpr) -> anyhow::Result<RoaringBitmap> {
        DslEval::new(self).evaluate_filter_expr(expr)
    }

    pub(crate) fn evaluate_filter_expr_with_cluster_count(
        &self,
        expr: &FilterExpr,
    ) -> anyhow::Result<(RoaringBitmap, ClusterCountSource)> {
        DslEval::new(self).evaluate_filter_expr_with_cluster_count(expr)
    }

    pub(crate) fn eval_expr_with_candidates(
        &self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        DslEval::new(self).eval_expr_with_candidates(expr, candidates)
    }

    #[inline]
    pub(crate) fn eval_has_3d_filter(
        &self,
        candidates: Option<&RoaringBitmap>,
        conf_filter: crate::dsl::ConformationFilter,
    ) -> RoaringBitmap {
        DslEval::new(self).eval_has_3d_filter(candidates, conf_filter)
    }

    #[inline]
    pub(crate) fn eval_fused_p3d_predicates(
        &self,
        candidates: Option<&RoaringBitmap>,
        p3d_preds: &[&FieldPredicate],
    ) -> RoaringBitmap {
        DslEval::new(self).eval_fused_p3d_predicates(candidates, p3d_preds)
    }

    #[inline]
    pub(crate) fn eval_exact_member_biophysics_and_motifs(
        &self,
        candidates: Option<&RoaringBitmap>,
        spec: ExactMemberPass3ASpec<'_>,
        precomputed_cluster_count: &mut Option<u64>,
    ) -> anyhow::Result<RoaringBitmap> {
        DslEval::new(self).eval_exact_member_biophysics_and_motifs(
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
        DslEval::new(self).select_sorted_page_raw_ids(bitmap, page)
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
        DslEval::new(self).select_sorted_page_raw_ids_for_expr(expr, candidates, page)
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
        DslEval::new(self).select_sorted_page_ranked_ids_for_expr(expr, candidates, page)
    }

    /// Evaluates `expr`, selects `[offset .. offset + limit)` sorted `raw_ids`, and refines
    /// single-key post-selection ties (`f32` biophysical metrics + overflow sentinels) using
    /// `HOT_INDEX_ONLY` projection (`INV-OR-TOPK-SURFACE-PARITY`).
    pub fn select_refined_sorted_page_raw_ids_for_expr(
        &self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<u32>> {
        DslEval::new(self).select_refined_sorted_page_raw_ids_for_expr(expr, candidates, page)
    }

    /// Evaluates `expr` and materializes `[offset .. offset + limit)` [`FilteredSeqRecordDto`]
    /// records, activating `OR` Top-$K$ pushdown, `SortDomainBounds`, and post-selection tie
    /// refinement (`INV-OR-TOPK-SURFACE-PARITY`).
    pub fn materialize_filtered_seq_page_for_expr(
        &self,
        expr: &FilterExpr,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
        DslEval::new(self).materialize_filtered_seq_page_for_expr(expr, page)
    }

    pub fn select_sorted_page_raw_ids_with_expr(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<u32>> {
        DslEval::new(self).select_sorted_page_raw_ids_with_expr(bitmap, page, filter_expr)
    }

    pub fn select_sorted_page_ranked_ids(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<pvault_core::sort::RankedSeqId>> {
        DslEval::new(self).select_sorted_page_ranked_ids(bitmap, page, filter_expr)
    }

    /// Materializes a slice `[offset .. offset + limit)` of sequence records from `bitmap`
    /// ordered according to `page.sort`, enriching each record with 1D biophysical metrics.
    pub fn materialize_filter_page(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
        DslEval::new(self).materialize_filter_page(bitmap, page)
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
        DslEval::new(self).materialize_filter_page_with_expr(bitmap, page, filter_expr)
    }

    #[must_use]
    pub fn materialize_filter_page_for_raw_ids(
        &self,
        selected_raw_ids: &[u32],
        page: FilterPageRequest,
    ) -> Vec<FilteredSeqRecordDto> {
        DslEval::new(self).materialize_filter_page_for_raw_ids(selected_raw_ids, page)
    }

    /// Computes a [`MetadataFilterReport`] (including `matched_seq_count`, `matched_cluster_count`,
    /// `length_bucket_histogram`, `top_tax_ids`, and paginated `records`) from a pre-evaluated `RoaringBitmap`.
    pub fn build_filter_report_from_bitmap(
        &self,
        bitmap: RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<MetadataFilterReport> {
        DslEval::new(self).build_filter_report_from_bitmap(bitmap, page)
    }

    /// Computes a [`MetadataFilterReport`] from a pre-evaluated `RoaringBitmap`, optionally
    /// reusing a precomputed `matched_cluster_count` via [`ClusterCountSource`].
    pub fn build_filter_report_from_bitmap_with_cluster_count(
        &self,
        bitmap: RoaringBitmap,
        cluster_count_source: ClusterCountSource,
        page: FilterPageRequest,
    ) -> anyhow::Result<MetadataFilterReport> {
        DslEval::new(self).build_filter_report_from_bitmap_with_cluster_count(
            bitmap,
            cluster_count_source,
            page,
        )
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
        DslEval::new(self).build_filter_report_from_bitmap_with_cluster_count_and_expr(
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
        let bm = self.evaluate_filter_expr(&spec.expr)?;
        Ok(Some(bm))
    }

    /// Executes 4-tier metadata & biophysical filtering (`spec.expr`) and returns the matched
    /// `RoaringBitmap` without computing summary histograms or materializing a page.
    pub fn filter_metadata(&self, spec: &MetadataFilterSpec) -> anyhow::Result<RoaringBitmap> {
        self.evaluate_filter_expr(&spec.expr)
    }

    /// Executes 4-tier metadata & biophysical filtering (`spec.expr`) and
    /// computes length-bucket and $O(\min(|C|, K_{\text{taxa}}))$ top-taxon histograms plus paginated
    /// `RoaringBitmap::select(rank)` records (`spec.page`).
    pub fn filter_metadata_with_summary(
        &self,
        spec: &MetadataFilterSpec,
    ) -> anyhow::Result<MetadataFilterReport> {
        let (bitmap, cluster_count_source) =
            self.evaluate_filter_expr_with_cluster_count(&spec.expr)?;
        self.build_filter_report_from_bitmap_with_cluster_count_and_expr(
            bitmap,
            cluster_count_source,
            spec.page,
            Some(&spec.expr),
        )
    }

    /// Returns the read-only `EXPLAIN` query plan for `spec` without scanning vault arenas
    /// (`INV-EXPLAIN-ZERO-SCAN`).
    #[must_use]
    pub fn explain_filter_metadata(
        &self,
        spec: &MetadataFilterSpec,
        vault_label: Option<&str>,
        raw_where: Option<&str>,
    ) -> crate::dsl::QueryExplainPlanDto {
        crate::dsl::build_explain_plan(self, vault_label, spec, raw_where)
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
        let (winner_pairs, exact_cluster_cnt_opt) =
            self.select_filtered_cluster_page_winners_with_count(bitmap, offset, limit, sort);
        if winner_pairs.is_empty() {
            return (Vec::new(), exact_cluster_cnt_opt);
        }
        let meta_idx = self.reader.metadata();
        let mut out = Vec::with_capacity(winner_pairs.len());
        for (raw_cid, matched_member_count) in winner_pairs {
            let Some(cid) = ClusterId::new(raw_cid) else {
                continue;
            };
            let Some(meta) = self.reader.cluster_meta(cid) else {
                continue;
            };
            let (family_id, family_name) = match self.reader.family_for_cluster(cid) {
                Some((fid, fname)) => (Some(fid.get()), Some(fname.into_owned())),
                None => (None, None),
            };
            let centroid_seq_id = meta.first_seq_id;
            let (centroid_accession, centroid_description) = SeqId::new(centroid_seq_id)
                .and_then(|sid| meta_idx.get_header(sid).ok())
                .unwrap_or_else(|| (format!("seq_{centroid_seq_id}"), String::new()));
            let has_3d = self.cluster_has_3d(cid);
            out.push(FilteredClusterRecordDto {
                vault: None,
                cluster_id: raw_cid,
                family_id,
                family_name,
                centroid_seq_id,
                centroid_accession,
                centroid_description,
                centroid_len: meta.centroid_len,
                member_count: meta.member_count,
                matched_member_count,
                has_3d,
            });
        }
        (out, exact_cluster_cnt_opt)
    }

    fn select_filtered_cluster_page_winners_with_count(
        &self,
        bitmap: &RoaringBitmap,
        offset: u64,
        limit: u16,
        sort: FilterClusterSortOrder,
    ) -> (Vec<(u32, u32)>, Option<u64>) {
        if bitmap.is_empty() {
            return (Vec::new(), Some(0));
        }
        let clamped_limit = usize::from(limit.min(MAX_FILTER_PAGE_LIMIT));
        if clamped_limit == 0 {
            return (Vec::new(), None);
        }
        let Ok(offset_usize) = usize::try_from(offset) else {
            return (Vec::new(), None);
        };

        if sort == FilterClusterSortOrder::ClusterIdAsc {
            return (
                self.select_cluster_id_asc_winners(bitmap, offset_usize, clamped_limit),
                None,
            );
        }
        self.select_ranked_cluster_page_winners_with_count(
            bitmap,
            offset_usize,
            clamped_limit,
            sort,
        )
    }

    fn select_cluster_id_asc_winners(
        &self,
        bitmap: &RoaringBitmap,
        offset_usize: usize,
        clamped_limit: usize,
    ) -> Vec<(u32, u32)> {
        let mut seen = 0usize;
        let mut pairs = Vec::with_capacity(clamped_limit);
        self.reader
            .try_for_each_matched_multi_cluster(bitmap, |raw_cid, meta| {
                if seen >= offset_usize {
                    let end = meta.first_seq_id.saturating_add(meta.member_count);
                    let matched_cnt =
                        u32::try_from(bitmap.range_cardinality(meta.first_seq_id..end))
                            .unwrap_or(meta.member_count);
                    pairs.push((raw_cid, matched_cnt));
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
                let Ok(raw_cid) = u32::try_from(num_multi + (u64::from(raw_seq_id) - multi_end))
                else {
                    break;
                };
                pairs.push((raw_cid, 1));
            }
        }
        pairs
    }

    fn select_ranked_cluster_page_winners_with_count(
        &self,
        bitmap: &RoaringBitmap,
        offset_usize: usize,
        clamped_limit: usize,
        sort: FilterClusterSortOrder,
    ) -> (Vec<(u32, u32)>, Option<u64>) {
        let max_sort_window = usize::try_from(MAX_SORT_WINDOW).unwrap_or(usize::MAX);
        if offset_usize >= max_sort_window {
            return (Vec::new(), None);
        }
        let window_k = offset_usize
            .saturating_add(clamped_limit)
            .min(max_sort_window);
        if window_k == 0 {
            return (Vec::new(), None);
        }

        let mut sel = TopKU64Selector::with_capacity(window_k);
        let mut range_a_count = 0usize;

        self.reader
            .try_for_each_matched_multi_cluster(bitmap, |raw_cid, meta| {
                range_a_count += 1;
                let primary_rank = match sort {
                    FilterClusterSortOrder::ClusterIdAsc => raw_cid,
                    FilterClusterSortOrder::MembersDesc => !meta.member_count,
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
                if matches!(sort, FilterClusterSortOrder::ClusterIdAsc) && range_a_count >= window_k
                {
                    return core::ops::ControlFlow::Break(());
                }
                core::ops::ControlFlow::Continue(())
            });

        self.append_ranked_singleton_candidates(bitmap, sort, window_k, range_a_count, &mut sel);

        let view = self.reader.index_view();
        let multi_end = view.header().multi_member_seq_end;
        let num_seqs = view.header().num_seqs;
        let range_b_count = if multi_end < num_seqs
            && let Ok(start_u32) = u32::try_from(multi_end)
            && let Ok(end_u32) = u32::try_from(num_seqs)
        {
            bitmap.range_cardinality(start_u32..end_u32)
        } else {
            0
        };
        let exact_total = u64::try_from(range_a_count)
            .unwrap_or(u64::MAX)
            .saturating_add(range_b_count);

        let winning_cids = sel.into_page(offset_usize, clamped_limit);
        if winning_cids.is_empty() {
            return (Vec::new(), Some(exact_total));
        }

        let num_multi = view.header().num_multi_clusters;
        let clusters = view.clusters();

        let pairs = winning_cids
            .into_iter()
            .map(|raw_cid| {
                let matched_cnt = if u64::from(raw_cid) < num_multi
                    && let Some(meta) = clusters.get(raw_cid as usize)
                {
                    let end = meta.first_seq_id.saturating_add(meta.member_count);
                    u32::try_from(bitmap.range_cardinality(meta.first_seq_id..end))
                        .unwrap_or(meta.member_count)
                } else {
                    1
                };
                (raw_cid, matched_cnt)
            })
            .collect();
        (pairs, Some(exact_total))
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
            FilterClusterSortOrder::MatchedMembersAsc => window_k,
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
                FilterClusterSortOrder::MatchedMembersDesc
                | FilterClusterSortOrder::MembersDesc => !1u32,
                FilterClusterSortOrder::MatchedMembersAsc => 1u32,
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
