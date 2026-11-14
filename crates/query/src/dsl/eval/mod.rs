//! 4-Tier Cost-Ordered Filter Evaluator & `RoaringBitmap::select(rank)` Paginator (`pvault_query::dsl::eval`).
//!
//! Enforces:
//! - `INV-TIER-ORDER`: Conjunctions (`AND`) sort and evaluate children in strict ascending cost tier
//!   (`Tier 0 -> Tier 1 -> Tier 2 -> Tier 3B -> Tier 3A`), short-circuiting immediately when the
//!   running candidate `RoaringBitmap` becomes empty.
//! - `INV-BIOPHYS-GUARD`: Tier-3A exact-member evaluation checks `candidate.len() <= MAX_EXACT_MOTIF_DELTA_CANDIDATES`
//!   (`2,097,152`) before touching `DeltaArena`, and groups candidates by cluster so each cluster's
//!   centroid and delta block are read at most once.
//! - `INV-FILTER-PAGINATION`: Materializes `[offset .. offset + limit)` via `RoaringBitmap::select(rank)`.

pub(crate) mod fused;
mod p3d_bridge;
mod predicates;
pub(crate) mod sort;

use bytes::Bytes;
use pvault_core::biophysics::{BiophysicsMetric, BiophysicsSummaryDto, inferred_len_bounds_for_mw};
use pvault_core::types::{
    BiophysicsColumnId, ClusterId, LengthBucket, Residue, SeqId, SeqLenInterval,
    TOPOLOGY_CC_SENTINEL, TOPOLOGY_IDR_SENTINEL, TOPOLOGY_TM_SENTINEL, TaxId,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;

use super::ast::{
    CompOp, FieldPredicate, FilterExpr, FilterHistogramPolicy, FilterPageRequest, FilterSortOrder,
    FilteredSeqRecordDto, MAX_SORT_WINDOW, NumericPredicate, PredicatePolarity,
};
use super::optimizer::optimize_filter_expr;
use crate::reader::CentroidProfile;
use crate::service::{MetadataFilterReport, MetadataFilterSummaryDto, TaxonCountDto, VaultService};
use pvault_storage::backend::VaultStorage;

/// Indicates whether [`VaultService::build_filter_report_from_bitmap_with_cluster_count`]
/// should compute the matched cluster count from `ClusterDir` or reuse a caller-supplied count.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ClusterCountSource {
    /// Scan `ClusterDir` against the sequence bitmap to count unique clusters.
    ComputeFromClusterDir,
    /// Reuse a precomputed unique cluster count (e.g., from an MCP `ResultSetStore` handle).
    Precomputed(u64),
}

impl FilterExpr {
    /// Returns `true` if this expression contains vault-local ordinal or handle predicates
    /// (`family_id`, `cluster_id`, `seq_id`, `@handle`, or raw `Bitmap`) that cannot be fan-out
    /// broadcast across heterogeneous multi-vault targets.
    #[must_use]
    pub fn has_vault_local_ordinals(&self) -> bool {
        match self {
            Self::All | Self::Empty => false,
            Self::Handle(_) | Self::Bitmap(_) => true,
            Self::Pred(p) => matches!(
                p,
                FieldPredicate::FamilyId(_)
                    | FieldPredicate::ClusterId(_)
                    | FieldPredicate::SeqId(_)
            ),
            Self::ClustersOf(inner) | Self::Not(inner) => inner.has_vault_local_ordinals(),
            Self::And(children) | Self::Or(children) => {
                children.iter().any(Self::has_vault_local_ordinals)
            }
        }
    }

    /// Returns `true` if this expression contains a `FieldPredicate::PrositeMotif` or
    /// `FieldPredicate::TerminalBiophysics` node, used to order `Biophysics1d` Pod scans ahead of
    /// `CentroidArena`/`DeltaArena` sequence evaluation within `FilterExpr::Or`.
    #[must_use]
    pub fn contains_prosite_motif(&self) -> bool {
        match self {
            Self::All | Self::Empty | Self::Handle(_) | Self::Bitmap(_) => false,
            Self::Pred(p) => matches!(
                p,
                FieldPredicate::PrositeMotif { .. } | FieldPredicate::TerminalBiophysics(_)
            ),
            Self::ClustersOf(inner) | Self::Not(inner) => inner.contains_prosite_motif(),
            Self::And(children) | Self::Or(children) => {
                children.iter().any(Self::contains_prosite_motif)
            }
        }
    }

    /// Returns `true` when every sequence satisfying `self` is guaranteed to be a cluster
    /// centroid (`is_centroid == true`), which implies a 1-to-1 bijection between matched
    /// sequences and matched clusters (`matched_cluster_count == bitmap.len()`, `INV-CLUSTER-COUNT-FASTPATH-3`).
    #[must_use]
    pub fn is_centroid_subset(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::All | Self::Handle(_) | Self::Bitmap(_) | Self::ClustersOf(_) | Self::Not(_) => {
                false
            }
            Self::Pred(p) => matches!(p, FieldPredicate::IsCentroid(true)),
            Self::And(children) => children.iter().any(Self::is_centroid_subset),
            Self::Or(children) => {
                !children.is_empty() && children.iter().all(Self::is_centroid_subset)
            }
        }
    }
}

fn expr_needs_ast_optimizer(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Pred(_) | FilterExpr::Empty | FilterExpr::All => true,
        FilterExpr::Bitmap(_) | FilterExpr::Handle(_) => false,
        FilterExpr::ClustersOf(inner) | FilterExpr::Not(inner) => expr_needs_ast_optimizer(inner),
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            children.iter().any(expr_needs_ast_optimizer)
        }
    }
}

fn tighten_u16_bounds(pred: &NumericPredicate<u16>, lo: &mut u16, hi: &mut u16) {
    match pred {
        NumericPredicate::Compare { op, val } => match op {
            CompOp::Eq => {
                *lo = (*lo).max(*val);
                *hi = (*hi).min(*val);
            }
            CompOp::Gt => *lo = (*lo).max(val.saturating_add(1)),
            CompOp::Ge => *lo = (*lo).max(*val),
            CompOp::Lt => *hi = (*hi).min(val.saturating_sub(1)),
            CompOp::Le => *hi = (*hi).min(*val),
            CompOp::Ne => {}
        },
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Positive,
        } => {
            *lo = (*lo).max(*min);
            *hi = (*hi).min(*max);
        }
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Positive,
        } => {
            if let (Some(&min_v), Some(&max_v)) = (values.iter().min(), values.iter().max()) {
                *lo = (*lo).max(min_v);
                *hi = (*hi).min(max_v);
            }
        }
        NumericPredicate::Between {
            polarity: PredicatePolarity::Negated,
            ..
        }
        | NumericPredicate::InSet {
            polarity: PredicatePolarity::Negated,
            ..
        } => {}
    }
}

fn collect_conjunctive_len_preds(
    expr: &FilterExpr,
    is_centroid_only: bool,
    lo: &mut u16,
    hi: &mut u16,
) {
    match expr {
        FilterExpr::And(children) => {
            for c in children {
                collect_conjunctive_len_preds(c, is_centroid_only, lo, hi);
            }
        }
        FilterExpr::Pred(FieldPredicate::SeqLen(np)) => {
            tighten_u16_bounds(np, lo, hi);
        }
        FilterExpr::Pred(FieldPredicate::CentroidLen(np)) if is_centroid_only => {
            tighten_u16_bounds(np, lo, hi);
        }
        FilterExpr::Pred(FieldPredicate::Biophysics1d {
            metric: BiophysicsMetric::MolecularWeightDa,
            pred,
        }) => {
            let mw_range = match pred {
                NumericPredicate::Compare { op, val } => match op {
                    CompOp::Eq => Some((*val, *val)),
                    CompOp::Gt | CompOp::Ge => Some((*val, f32::INFINITY)),
                    CompOp::Lt | CompOp::Le => Some((0.0, *val)),
                    CompOp::Ne => None,
                },
                NumericPredicate::Between {
                    min,
                    max,
                    polarity: PredicatePolarity::Positive,
                } => Some((*min, *max)),
                _ => None,
            };
            if let Some((min_mw, max_mw)) = mw_range {
                let (mw_lo, mw_hi) = inferred_len_bounds_for_mw(min_mw, max_mw);
                *lo = (*lo).max(mw_lo);
                *hi = (*hi).min(mw_hi);
            }
        }
        FilterExpr::Pred(FieldPredicate::PrositeMotif { pattern, .. }) => {
            if let Ok(m_min) = u16::try_from(pattern.min_len()) {
                *lo = (*lo).max(m_min);
            }
        }
        _ => {}
    }
}

fn extract_conjunctive_seq_len_bounds(expr: Option<&FilterExpr>) -> SeqLenInterval {
    let Some(e) = expr else {
        return SeqLenInterval::FULL;
    };
    let mut lo = 0u16;
    let mut hi = u16::MAX;
    collect_conjunctive_len_preds(e, e.is_centroid_subset(), &mut lo, &mut hi);
    SeqLenInterval::try_new(lo, hi).unwrap_or(SeqLenInterval::FULL)
}

/// Resolved Phase 2 materialization policy after combining [`FilterRecordProjection`],
/// [`FilterSortOrder::requires_materialized_refinement`], and Section 6 availability.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct PageMaterializationMode {
    include_description: bool,
    need_exact_biophysics: bool,
}

impl<S: VaultStorage> VaultService<S> {
    #[inline]
    pub(super) fn full_universe_bitmap(&self) -> RoaringBitmap {
        if let Some(ref mask) = self.universe_mask {
            return (**mask).clone();
        }
        let num_seqs = self.reader().metadata().num_seqs();
        let mut all = RoaringBitmap::new();
        pvault_storage::metadata::insert_range_non_run(&mut all, 0, num_seqs);
        all
    }

    /// Evaluates a [`FilterExpr`] with exact member semantics, returning the matching
    /// `RoaringBitmap` of sequence IDs.
    pub fn evaluate_filter_expr(&self, expr: &FilterExpr) -> anyhow::Result<RoaringBitmap> {
        Ok(self.evaluate_filter_expr_with_cluster_count(expr)?.0)
    }

    pub(crate) fn evaluate_filter_expr_with_cluster_count(
        &self,
        expr: &FilterExpr,
    ) -> anyhow::Result<(RoaringBitmap, ClusterCountSource)> {
        let _budget_scope = pvault_storage::config::QueryBudgetScope::enter();
        let base_cands = self.universe_mask.as_deref();
        if !expr_needs_ast_optimizer(expr) {
            return self.eval_top_expr_with_cluster_count(expr, base_cands);
        }
        let plan = optimize_filter_expr(expr);
        if plan.short_circuited_empty {
            return Ok((RoaringBitmap::new(), ClusterCountSource::Precomputed(0)));
        }
        self.eval_top_expr_with_cluster_count(&plan.expr, base_cands)
    }

    fn eval_top_expr_with_cluster_count(
        &self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<(RoaringBitmap, ClusterCountSource)> {
        if expr.is_centroid_subset() {
            let bm = self.eval_expr_with_candidates(expr, candidates)?;
            let len = bm.len();
            return Ok((bm, ClusterCountSource::Precomputed(len)));
        }
        if matches!(expr, FilterExpr::All) && candidates.is_none() && self.universe_mask.is_none() {
            let bm = self.full_universe_bitmap();
            let total_clusters = self.reader().index_view().header().num_clusters;
            return Ok((bm, ClusterCountSource::Precomputed(total_clusters)));
        }
        if matches!(expr, FilterExpr::Empty) {
            return Ok((RoaringBitmap::new(), ClusterCountSource::Precomputed(0)));
        }
        if candidates.is_none()
            && self.universe_mask.is_none()
            && self.structure_vault.as_ref().is_some_and(|p3d| {
                p3d.index_view().chains().len() > crate::service::SMALL_P3D_VAULT_CHAIN_CAP
            })
        {
            if matches!(
                expr,
                FilterExpr::Pred(FieldPredicate::Has3d(
                    crate::service::ConformationFilter::With3dEnsemble
                ))
            ) && let Some(join_idx) = self.p3d_join_bitmaps()
            {
                return Ok((
                    join_idx.acc_matches.clone(),
                    ClusterCountSource::Precomputed(join_idx.clusters_with_3d.len()),
                ));
            }
            if let FilterExpr::ClustersOf(inner) = expr
                && matches!(
                    inner.as_ref(),
                    FilterExpr::Pred(FieldPredicate::Has3d(
                        crate::service::ConformationFilter::With3dEnsemble
                    ))
                )
                && let Some(join_idx) = self.p3d_join_bitmaps()
            {
                let bm = self.eval_expr_with_candidates(expr, None)?;
                return Ok((
                    bm,
                    ClusterCountSource::Precomputed(join_idx.clusters_with_3d.len()),
                ));
            }
        }
        let mut precomputed_cluster_count = None;
        let bm = match expr {
            FilterExpr::And(children) => self.eval_fused_and_with_cluster_count(
                children,
                candidates,
                &mut precomputed_cluster_count,
            )?,
            FilterExpr::Pred(pred)
                if pred.eval_route() == super::ast::PredEvalRoute::FusedPipeline =>
            {
                self.eval_fused_and_with_cluster_count(
                    std::slice::from_ref(expr),
                    candidates,
                    &mut precomputed_cluster_count,
                )?
            }
            _ => self.eval_expr_with_candidates(expr, candidates)?,
        };
        let source = match precomputed_cluster_count {
            Some(cnt) => ClusterCountSource::Precomputed(cnt),
            None => ClusterCountSource::ComputeFromClusterDir,
        };
        Ok((bm, source))
    }

    pub(crate) fn eval_expr_with_candidates(
        &self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        if let Some(c) = candidates
            && c.is_empty()
        {
            return Ok(RoaringBitmap::new());
        }

        let num_seqs = self.reader().metadata().num_seqs();
        match expr {
            FilterExpr::All => Ok(candidates
                .cloned()
                .unwrap_or_else(|| self.full_universe_bitmap())),
            FilterExpr::Empty => Ok(RoaringBitmap::new()),
            FilterExpr::Handle(h) => anyhow::bail!(
                "Unresolved MCP handle '@{h}': handle references require a stateful MCP session"
            ),
            FilterExpr::Bitmap(bm) => {
                if let Some(c) = candidates {
                    let mut out = c & bm;
                    Self::clamp_bitmap_to_vault(&mut out, num_seqs);
                    Ok(out)
                } else {
                    let mut out = bm.clone();
                    if let Some(ref umask) = self.universe_mask {
                        out &= umask.as_ref();
                    }
                    Self::clamp_bitmap_to_vault(&mut out, num_seqs);
                    Ok(out)
                }
            }
            FilterExpr::ClustersOf(inner) => self.eval_clusters_of_expr(inner, candidates),
            FilterExpr::Not(inner) => {
                if let FilterExpr::Bitmap(ex_bm) = inner.as_ref() {
                    let mut out = match candidates {
                        Some(c) => c - ex_bm,
                        None => self.full_universe_bitmap() - ex_bm,
                    };
                    Self::clamp_bitmap_to_vault(&mut out, num_seqs);
                    return Ok(out);
                }
                if let FilterExpr::ClustersOf(seed_expr) = inner.as_ref() {
                    let seed = self.eval_clusters_of_seed(seed_expr, candidates)?;
                    let mut out = candidates
                        .cloned()
                        .unwrap_or_else(|| self.full_universe_bitmap());
                    self.remove_clusters_containing(&mut out, &seed);
                    return Ok(out);
                }
                if let Some(c) = candidates {
                    let matched_in_base = self.eval_expr_with_candidates(inner, Some(c))?;
                    Ok(c - matched_in_base)
                } else {
                    let matched =
                        self.eval_expr_with_candidates(inner, self.universe_mask.as_deref())?;
                    Ok(self.full_universe_bitmap() - matched)
                }
            }
            FilterExpr::And(children) => self.eval_fused_and(children, candidates),
            FilterExpr::Or(children) => self.eval_or_children(children, candidates, num_seqs),
            FilterExpr::Pred(pred) => match pred.eval_route() {
                super::ast::PredEvalRoute::Tier0Direct => {
                    self.eval_tier0_field_predicate(pred, candidates)
                }
                super::ast::PredEvalRoute::FusedPipeline => {
                    self.eval_fused_and(std::slice::from_ref(expr), candidates)
                }
            },
        }
    }

    /// Evaluates the inner seed expression of `clusters_of(inner)` or `NOT clusters_of(inner)`
    /// using relational candidate pushdown (`INV-DSL-CLUSTERS-OF-PUSHDOWN`).
    ///
    /// Because cluster expansion $E(\cdot)$ is an equivalence-relation closure on sequence IDs,
    /// $C \cap E(\text{eval}(P, U)) = C \cap E(\text{eval}(P, E(C) \cap U))$ for any outer
    /// candidate set $C$. When $0 < |C| \le N_{\text{seqs}} / 4$, we expand $C$ to its enclosing
    /// cluster intervals $E(C) \cap U$ and evaluate $P$ strictly within $E(C) \cap U$.
    fn expr_has_cold_substr_scan(expr: &FilterExpr) -> bool {
        match expr {
            FilterExpr::Pred(
                FieldPredicate::Description(_)
                | FieldPredicate::DescriptionFused(_)
                | FieldPredicate::Accession(super::ast::StringMatchPredicate::Contains { .. })
                | FieldPredicate::FamilyName(super::ast::StringMatchPredicate::Contains { .. }),
            ) => true,
            FilterExpr::ClustersOf(inner) | FilterExpr::Not(inner) => {
                Self::expr_has_cold_substr_scan(inner)
            }
            FilterExpr::And(children) | FilterExpr::Or(children) => {
                children.iter().any(Self::expr_has_cold_substr_scan)
            }
            _ => false,
        }
    }

    fn eval_clusters_of_seed(
        &self,
        inner: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let num_seqs = u64::from(self.reader().metadata().num_seqs());
        let needs_scan_pushdown = inner.max_cost_tier()
            > super::ast::EvalCostTier::Tier0IndexBitmap
            || Self::expr_has_cold_substr_scan(inner);
        let max_pre_expand = (num_seqs / 4).clamp(1, 65_536);
        if needs_scan_pushdown
            && let Some(c) = candidates
            && !c.is_empty()
            && c.len() <= max_pre_expand
        {
            let mut expanded_cands = self.expand_bitmap_to_clusters(c);
            if let Some(ref umask) = self.universe_mask {
                expanded_cands &= umask.as_ref();
            }
            if expanded_cands.len() < num_seqs {
                return self.eval_expr_with_candidates(inner, Some(&expanded_cands));
            }
        }
        self.eval_expr_with_candidates(inner, self.universe_mask.as_deref())
    }

    fn eval_clusters_of_expr(
        &self,
        inner: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        if self.universe_mask.is_none()
            && matches!(
                inner,
                FilterExpr::Pred(FieldPredicate::Has3d(
                    crate::service::ConformationFilter::With3dEnsemble
                ))
            )
            && let Some(join_idx) = self.p3d_join_bitmaps()
            && join_idx.chain_lengths.is_empty()
        {
            let view = self.reader().index_view();
            let mut expanded = RoaringBitmap::new();
            for raw_cid in &join_idx.clusters_with_3d {
                if let Some(cid) = ClusterId::new(raw_cid)
                    && let Some(meta) = view.cluster_meta(cid)
                {
                    pvault_storage::metadata::insert_range_non_run(
                        &mut expanded,
                        meta.first_seq_id,
                        meta.first_seq_id.saturating_add(meta.member_count),
                    );
                }
            }
            return Ok(match candidates {
                Some(c) => c & &expanded,
                None => expanded,
            });
        }
        let seed = self.eval_clusters_of_seed(inner, candidates)?;
        let mut expanded = self.expand_bitmap_to_clusters(&seed);
        Ok(if let Some(c) = candidates {
            c & &expanded
        } else {
            if let Some(ref umask) = self.universe_mask {
                expanded &= umask.as_ref();
            }
            expanded
        })
    }

    fn eval_or_children(
        &self,
        children: &[FilterExpr],
        candidates: Option<&RoaringBitmap>,
        num_seqs: u32,
    ) -> anyhow::Result<RoaringBitmap> {
        if children.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        if children.len() == 1 {
            return self.eval_expr_with_candidates(&children[0], candidates);
        }
        let stats = self.reader().column_stats();
        let mut sorted: Vec<&FilterExpr> = children.iter().collect();
        sorted.sort_by_key(|c| or_branch_sort_key(c, stats));
        let mut union_bm = RoaringBitmap::new();
        let mut remaining: Option<RoaringBitmap> = None;

        for (idx, child) in sorted.iter().enumerate() {
            let tier = child.max_cost_tier();
            if tier > super::ast::EvalCostTier::Tier0IndexBitmap
                && remaining.is_none()
                && !union_bm.is_empty()
                && (candidates.is_some() || union_bm.len() >= (u64::from(num_seqs) / 4).max(1))
            {
                remaining = Some(match candidates {
                    Some(c) => c - &union_bm,
                    None => self.full_universe_bitmap() - &union_bm,
                });
            }
            let branch_cands = remaining.as_ref().or(candidates);
            if branch_cands.is_some_and(RoaringBitmap::is_empty) {
                break;
            }
            let branch = self.eval_expr_with_candidates(child, branch_cands)?;
            if !branch.is_empty() {
                if idx + 1 < sorted.len()
                    && let Some(rem) = &mut remaining
                {
                    *rem -= &branch;
                }
                if union_bm.is_empty() {
                    union_bm = branch;
                } else {
                    union_bm |= branch;
                }
            }
        }
        Self::clamp_bitmap_to_vault(&mut union_bm, num_seqs);
        Ok(union_bm)
    }

    /// Selects a sorted slice `[offset .. offset + limit)` of raw `u32` sequence IDs from `bitmap`.
    ///
    /// - For [`FilterSortOrder::SeqIdAsc`] and [`FilterSortOrder::SeqIdDesc`], uses $O(\text{limit})$
    ///   `RoaringBitmap::select(rank)`.
    /// - For Pod metadata/biophysical sort orders, enforces `offset + limit <= MAX_SORT_WINDOW` (`50,000`)
    ///   and performs a zero-decompression bounded Top-$K$ selection (`K = offset + limit`) over
    ///   `SeqDir`, `SeqBiophysDir`, `ClusterDir`, and `ClusterBiophysZoneDir`.
    pub fn select_sorted_page_raw_ids(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<u32>> {
        self.select_sorted_page_raw_ids_with_expr(bitmap, page, None)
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
        let opt = optimize_filter_expr(expr).expr;
        if page.limit == 0 {
            return Ok(Vec::new());
        }
        let window = page.offset.saturating_add(u64::from(page.limit));
        if let FilterExpr::Or(branches) = &opt
            && page.effective_sort_chain().len() <= 1
            && window <= MAX_SORT_WINDOW
            && let Some((col_id, dir)) = sort::biophys_column_for_sort(page.sort)
        {
            return self.select_sorted_page_raw_ids_for_or(branches, candidates, page, col_id, dir);
        }
        let bm = self.eval_expr_with_candidates(&opt, candidates)?;
        self.select_sorted_page_raw_ids_with_expr(&bm, page, Some(&opt))
    }

    fn select_sorted_page_raw_ids_for_or(
        &self,
        branches: &[FilterExpr],
        candidates: Option<&RoaringBitmap>,
        page: FilterPageRequest,
        col_id: BiophysicsColumnId,
        dir: sort::SortDirection,
    ) -> anyhow::Result<Vec<u32>> {
        struct OrTopKBranch<'a> {
            min_bucket: u8,
            sort_key: (super::ast::EvalCostTier, bool, u16),
            bounds: sort::SortDomainBounds,
            expr: &'a FilterExpr,
        }

        let reader = self.reader();
        let view = reader.index_view();
        let Some(soa) = view.soa_biophys() else {
            let mut union_bm = RoaringBitmap::new();
            let num_seqs = reader.metadata().num_seqs();
            for b in branches {
                let bm = self.eval_expr_with_candidates(b, candidates)?;
                union_bm |= bm;
            }
            Self::clamp_bitmap_to_vault(&mut union_bm, num_seqs);
            return self.select_sorted_page_raw_ids_with_expr(&union_bm, page, None);
        };

        let k = usize::try_from(page.offset.saturating_add(u64::from(page.limit))).unwrap_or(0);
        if k == 0 {
            return Ok(Vec::new());
        }
        let stats = reader.column_stats();
        let mut ordered: Vec<OrTopKBranch<'_>> = branches
            .iter()
            .map(|b| {
                let bounds = sort::SortDomainBounds::for_expr(Some(b), col_id);
                OrTopKBranch {
                    min_bucket: bounds.min_possible_bucket(dir),
                    sort_key: or_branch_sort_key(b, stats),
                    bounds,
                    expr: b,
                }
            })
            .collect();
        ordered.sort_by_key(|b| (b.min_bucket, b.sort_key));

        let num_seqs = reader.metadata().num_seqs();
        let mut selector = pvault_core::sort::TopKU64Selector::with_capacity(k);
        let mut seen = RoaringBitmap::new();

        for b in ordered {
            if selector.threshold() < u64::MAX
                && u32::from(b.min_bucket) > selector.threshold_primary_u32()
            {
                break;
            }
            let mut branch_bm = self.eval_expr_with_candidates(b.expr, candidates)?;
            Self::clamp_bitmap_to_vault(&mut branch_bm, num_seqs);
            branch_bm -= &seen;
            if branch_bm.is_empty() {
                continue;
            }
            seen |= &branch_bm;
            sort::push_planar_biophys_bitmap_into_u64_selector(
                &soa,
                &branch_bm,
                col_id,
                dir,
                b.bounds,
                k,
                &mut selector,
            );
        }

        let offset_usize = usize::try_from(page.offset).unwrap_or(0);
        let take_count = usize::from(page.limit);
        Ok(selector.into_page(offset_usize, take_count))
    }

    /// Selects a sorted slice `[offset .. offset + limit)` of raw `u32` sequence IDs from `bitmap`,
    /// tightening 256-bucket biophysical saturation bounds when `filter_expr` is supplied
    /// (`INV-SORT-DOMAIN-SATURATION`).
    pub fn select_sorted_page_raw_ids_with_expr(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<u32>> {
        let total = bitmap.len();
        if page.limit == 0 || page.offset >= total {
            return Ok(Vec::new());
        }
        let available = total.saturating_sub(page.offset);
        let take_count = usize::try_from(available.min(u64::from(page.limit))).unwrap_or(0);
        if take_count == 0 {
            return Ok(Vec::new());
        }

        let sort_chain = page.effective_sort_chain();
        if sort_chain.len() > 1 {
            return self.select_multi_key_sorted_page_raw_ids(
                bitmap,
                page,
                take_count,
                filter_expr,
            );
        }

        match page.sort {
            FilterSortOrder::SeqIdAsc => {
                let start_rank = u32::try_from(page.offset).unwrap_or(u32::MAX);
                let mut selected = Vec::with_capacity(take_count);
                for i in 0..take_count {
                    let rank = start_rank.saturating_add(u32::try_from(i).unwrap_or(0));
                    let Some(raw_id) = bitmap.select(rank) else {
                        break;
                    };
                    selected.push(raw_id);
                }
                Ok(selected)
            }
            FilterSortOrder::SeqIdDesc => {
                let start_offset = page.offset;
                let mut selected = Vec::with_capacity(take_count);
                for i in 0..take_count {
                    let rev_idx = total
                        .saturating_sub(1)
                        .saturating_sub(start_offset.saturating_add(i as u64));
                    let Ok(rank) = u32::try_from(rev_idx) else {
                        break;
                    };
                    let Some(raw_id) = bitmap.select(rank) else {
                        break;
                    };
                    selected.push(raw_id);
                }
                Ok(selected)
            }
            sort => {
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
                let k = usize::try_from(window.min(total)).unwrap_or(take_count);
                let offset_usize = usize::try_from(page.offset).unwrap_or(0);
                let reader = self.reader();
                let view = reader.index_view();
                let meta_idx = reader.metadata();
                let (stride_first_seq, superblocks) =
                    self.resolve_cluster_sort_aux(&view, bitmap, total, sort);
                Ok(sort::select_non_ordinal_sorted_page(
                    sort::SortIndexCtx {
                        view: &view,
                        meta_idx,
                        stride_first_seq,
                        superblocks,
                        filter_expr,
                    },
                    bitmap,
                    sort,
                    sort::SortPageSlice {
                        k,
                        offset: offset_usize,
                        take_count,
                    },
                ))
            }
        }
    }

    /// Selects a sorted slice `[offset .. offset + limit)` of `(primary_rank, raw_seq_id)` pairs
    /// (`RankedSeqId`) from `bitmap` without decompressing `.pvpack` sequence/header records
    /// (`INV-FED-SORT-KEY-THEN-MATERIALIZE`).
    pub fn select_sorted_page_ranked_ids(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<pvault_core::sort::RankedSeqId>> {
        let total = bitmap.len();
        if page.limit == 0 || page.offset >= total {
            return Ok(Vec::new());
        }
        let available = total.saturating_sub(page.offset);
        let take_count = usize::try_from(available.min(u64::from(page.limit))).unwrap_or(0);
        if take_count == 0 {
            return Ok(Vec::new());
        }

        let sort_chain = page.effective_sort_chain();
        if sort_chain.len() > 1 {
            let window = page.offset.saturating_add(u64::from(page.limit));
            if window > MAX_SORT_WINDOW {
                anyhow::bail!(
                    "Sorted pagination window (offset {} + limit {} = {}) exceeds MAX_SORT_WINDOW ({}) for sort='{}'; refine your WHERE filter or use seq_id_asc / seq_id_desc for deep pagination",
                    page.offset,
                    page.limit,
                    window,
                    MAX_SORT_WINDOW,
                    sort_chain.format_wire()
                );
            }
            let k = usize::try_from(window.min(total)).unwrap_or(take_count);
            let offset_usize = usize::try_from(page.offset).unwrap_or(0);
            let reader = self.reader();
            let view = reader.index_view();
            let meta_idx = reader.metadata();
            let (stride_first_seq, superblocks) =
                self.resolve_cluster_sort_chain_aux(&view, bitmap, total, sort_chain);
            return Ok(sort::select_multi_key_sorted_ranked_page(
                sort::SortIndexCtx {
                    view: &view,
                    meta_idx,
                    stride_first_seq,
                    superblocks,
                    filter_expr,
                },
                bitmap,
                sort_chain,
                sort::SortPageSlice {
                    k,
                    offset: offset_usize,
                    take_count,
                },
            ));
        }

        match page.sort {
            FilterSortOrder::SeqIdAsc | FilterSortOrder::SeqIdDesc => {
                let raw_ids =
                    self.select_sorted_page_raw_ids_with_expr(bitmap, page, filter_expr)?;
                let desc = page.sort == FilterSortOrder::SeqIdDesc;
                Ok(raw_ids
                    .into_iter()
                    .map(|raw_seq_id| pvault_core::sort::RankedSeqId {
                        primary_rank: if desc { !raw_seq_id } else { raw_seq_id },
                        raw_seq_id,
                    })
                    .collect())
            }
            sort => {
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
                let k = usize::try_from(window.min(total)).unwrap_or(take_count);
                let offset_usize = usize::try_from(page.offset).unwrap_or(0);
                let reader = self.reader();
                let view = reader.index_view();
                let meta_idx = reader.metadata();
                let (stride_first_seq, superblocks) =
                    self.resolve_cluster_sort_aux(&view, bitmap, total, sort);
                Ok(sort::select_non_ordinal_sorted_ranked_page(
                    sort::SortIndexCtx {
                        view: &view,
                        meta_idx,
                        stride_first_seq,
                        superblocks,
                        filter_expr,
                    },
                    bitmap,
                    sort,
                    sort::SortPageSlice {
                        k,
                        offset: offset_usize,
                        take_count,
                    },
                ))
            }
        }
    }

    fn select_multi_key_sorted_page_raw_ids(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        take_count: usize,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<u32>> {
        let (band_ids, rel_start) =
            self.select_multi_key_band_raw_ids(bitmap, page, take_count, filter_expr)?;
        if !page
            .effective_sort_chain()
            .requires_materialized_refinement()
            || band_ids.is_empty()
        {
            return Ok(band_ids);
        }
        let refined = self.materialize_filter_page_for_raw_ids(
            &band_ids,
            page.with_projection(super::ast::FilterRecordProjection::HOT_INDEX_ONLY),
        );
        Ok(refined
            .into_iter()
            .skip(rel_start)
            .take(take_count)
            .map(|r| r.seq_id)
            .collect())
    }

    fn select_multi_key_band_raw_ids(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        take_count: usize,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<(Vec<u32>, usize)> {
        let total = bitmap.len();
        let sort_chain = page.effective_sort_chain();
        let window = page.offset.saturating_add(u64::from(page.limit));
        if window > MAX_SORT_WINDOW {
            anyhow::bail!(
                "Sorted pagination window (offset {} + limit {} = {}) exceeds MAX_SORT_WINDOW ({}) for sort='{}'; refine your WHERE filter or use seq_id_asc / seq_id_desc for deep pagination",
                page.offset,
                page.limit,
                window,
                MAX_SORT_WINDOW,
                sort_chain.format_wire()
            );
        }
        let k = usize::try_from(window.min(total)).unwrap_or(take_count);
        let offset_usize = usize::try_from(page.offset).unwrap_or(0);
        let reader = self.reader();
        let view = reader.index_view();
        let meta_idx = reader.metadata();
        let (stride_first_seq, superblocks) =
            self.resolve_cluster_sort_chain_aux(&view, bitmap, total, sort_chain);
        Ok(sort::select_multi_key_candidate_band(
            sort::SortIndexCtx {
                view: &view,
                meta_idx,
                stride_first_seq,
                superblocks,
                filter_expr,
            },
            bitmap,
            sort_chain,
            sort::SortPageSlice {
                k,
                offset: offset_usize,
                take_count,
            },
        ))
    }

    #[inline]
    fn resolve_cluster_sort_chain_aux<'a>(
        &'a self,
        view: &pvault_storage::format::PinnedIndexView<'a>,
        bitmap: &RoaringBitmap,
        total: u64,
        chain: super::ast::FilterSortChain,
    ) -> (
        &'a [u32],
        &'a [pvault_storage::reader::ClusterSuperblockSummary],
    ) {
        for &key in chain.as_slice() {
            let (stride, sb) = self.resolve_cluster_sort_aux(view, bitmap, total, key);
            if !stride.is_empty() || !sb.is_empty() {
                return (stride, sb);
            }
        }
        (&[], &[])
    }

    #[inline]
    fn resolve_cluster_sort_aux<'a>(
        &'a self,
        view: &pvault_storage::format::PinnedIndexView<'a>,
        bitmap: &RoaringBitmap,
        total: u64,
        sort: FilterSortOrder,
    ) -> (
        &'a [u32],
        &'a [pvault_storage::reader::ClusterSuperblockSummary],
    ) {
        let reader = self.reader();
        let clusters = view.clusters();
        match sort {
            FilterSortOrder::ClusterSizeDesc
            | FilterSortOrder::ClusterSizeAsc
            | FilterSortOrder::PctIdDesc
            | FilterSortOrder::PctIdAsc
            | FilterSortOrder::CovDesc
            | FilterSortOrder::MwAsc
            | FilterSortOrder::MwDesc => {
                let range_a_len = u32::try_from(view.header().multi_member_seq_end)
                    .map_or(total, |end| bitmap.range_cardinality(0..end));
                let strategy = crate::reader::RangeAClusterScanStrategy::from_density(
                    range_a_len,
                    clusters.len(),
                );
                let sb = if sort == FilterSortOrder::ClusterSizeDesc
                    && strategy == crate::reader::RangeAClusterScanStrategy::LinearClusterDir
                {
                    reader.cluster_superblocks(clusters)
                } else {
                    &[]
                };
                (reader.cluster_stride_for_strategy(clusters, strategy), sb)
            }
            _ => (&[], &[]),
        }
    }

    /// Materializes a slice `[offset .. offset + limit)` of sequence records from `bitmap`
    /// ordered according to `page.sort`, enriching each record with 1D biophysical metrics.
    pub fn materialize_filter_page(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
        self.materialize_filter_page_with_expr(bitmap, page, None)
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
        let sort_chain = page.effective_sort_chain();
        if sort_chain.len() > 1 && sort_chain.requires_materialized_refinement() {
            let total = bitmap.len();
            if page.limit == 0 || page.offset >= total {
                return Ok(Vec::new());
            }
            let available = total.saturating_sub(page.offset);
            let take_count = usize::try_from(available.min(u64::from(page.limit))).unwrap_or(0);
            if take_count == 0 {
                return Ok(Vec::new());
            }
            let (band_ids, rel_start) =
                self.select_multi_key_band_raw_ids(bitmap, page, take_count, filter_expr)?;
            let records = self.materialize_filter_page_for_raw_ids(&band_ids, page);
            return Ok(records
                .into_iter()
                .skip(rel_start)
                .take(take_count)
                .collect());
        }
        let selected_raw_ids =
            self.select_sorted_page_raw_ids_with_expr(bitmap, page, filter_expr)?;
        Ok(self.materialize_filter_page_for_raw_ids(&selected_raw_ids, page))
    }

    /// Materializes sequence records for a pre-selected slice of `selected_raw_ids`,
    /// refining exact `f32` biophysical sort order when required (`INV-FED-SORT-KEY-THEN-MATERIALIZE`).
    #[must_use]
    pub fn materialize_filter_page_for_raw_ids(
        &self,
        selected_raw_ids: &[u32],
        page: FilterPageRequest,
    ) -> Vec<FilteredSeqRecordDto> {
        if selected_raw_ids.is_empty() {
            return Vec::new();
        }
        let sort_chain = page.effective_sort_chain();
        let mode = PageMaterializationMode {
            include_description: page.projection.includes_description(),
            need_exact_biophysics: sort_chain.requires_materialized_refinement()
                || page.projection.requires_exact_biophysics()
                || self.reader().soa_biophys().is_none(),
        };
        if mode.include_description || mode.need_exact_biophysics {
            self.prefetch_filter_page_pvpack_extents(selected_raw_ids, mode);
        }
        let mut records = if selected_raw_ids.len() >= 8 {
            let chunk_len = selected_raw_ids
                .len()
                .div_ceil(rayon::current_num_threads().max(1))
                .max(4);
            selected_raw_ids
                .par_chunks(chunk_len)
                .flat_map_iter(|chunk| self.materialize_filter_page_chunk(chunk, mode))
                .collect()
        } else {
            self.materialize_filter_page_chunk(selected_raw_ids, mode)
        };
        if (sort_chain.len() > 1
            || sort_chain.requires_materialized_refinement()
            || sort_chain.as_slice().iter().any(|s| {
                matches!(
                    s,
                    FilterSortOrder::LongestIdrAsc
                        | FilterSortOrder::LongestIdrDesc
                        | FilterSortOrder::TmHelicesAsc
                        | FilterSortOrder::TmHelicesDesc
                        | FilterSortOrder::CoiledCoilsAsc
                        | FilterSortOrder::CoiledCoilsDesc
                )
            }))
            && records.len() > 1
        {
            records.sort_by(|a, b| sort_chain.compare_records(a, b));
        }
        records
    }

    fn prefetch_filter_page_pvpack_extents(&self, raw_ids: &[u32], mode: PageMaterializationMode) {
        let reader = self.reader();
        let meta = reader.metadata();
        let p3d_acc_matches = self.structure_vault().and_then(|p3d| {
            if p3d.has_packed_residues() {
                Some(&self.warm_p3d_join_bitmaps()?.acc_matches)
            } else {
                None
            }
        });
        let mut extents = Vec::with_capacity(raw_ids.len().saturating_mul(2));
        for &raw_id in raw_ids {
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            if mode.include_description
                && let Some(ext) = meta.external_header_page_extent(seq_id)
            {
                extents.push(ext);
            }
            if mode.need_exact_biophysics
                && !p3d_acc_matches.is_some_and(|bm| bm.contains(raw_id))
                && let Some(ext) = reader.member_delta_extent(seq_id)
            {
                extents.push(ext);
            }
        }
        if !extents.is_empty() {
            reader.storage().advise_willneed_extents(&extents);
        }
    }

    fn materialize_filter_page_chunk(
        &self,
        raw_ids: &[u32],
        mode: PageMaterializationMode,
    ) -> Vec<FilteredSeqRecordDto> {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let soa_opt = (!mode.need_exact_biophysics)
            .then(|| view.soa_biophys())
            .flatten();
        let p3d_bridge = mode
            .need_exact_biophysics
            .then(|| {
                let p3d = self.structure_vault()?;
                let table = p3d.packed_residue_table()?;
                Some((table, self.warm_p3d_join_bitmaps()?))
            })
            .flatten();
        let is_monotonic = raw_ids.windows(2).all(|w| w[0] <= w[1]);
        let mut cursor_join_idx = 0usize;
        let mut records = Vec::with_capacity(raw_ids.len());
        let mut seq_cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;

        with_tls_page_seq_scratch(|seq_scratch| {
            for &raw_id in raw_ids {
                let Some(seq_id) = SeqId::new(raw_id) else {
                    continue;
                };
                let Some(entry) = view.seq_entry(seq_id) else {
                    continue;
                };
                let Some(cluster_id) = view.cluster_id_for_seq(seq_id) else {
                    continue;
                };
                let (accession, description) = if mode.include_description {
                    meta.get_header(seq_id)
                        .unwrap_or_else(|_| (format!("seq_{raw_id}"), String::new()))
                } else {
                    let acc = meta
                        .get_accession(seq_id)
                        .unwrap_or_else(|_| format!("seq_{raw_id}"));
                    (acc, String::new())
                };
                let tax_id = meta.seq_tax_id(seq_id).map(TaxId::get);
                let (family_id, family_name) = match reader.family_for_cluster(cluster_id) {
                    Some((fid, fname)) => (Some(fid.get()), Some(fname.into_owned())),
                    None => (None, None),
                };
                let biophysics = if let Some(ref soa) = soa_opt
                    && let Some(dto) = BiophysicsSummaryDto::from_soa_quantized_with_clusters(
                        soa,
                        raw_id as usize,
                        entry.seq_len,
                        view.clusters().seq_offsets(),
                    )
                    && dto.tm_helices < TOPOLOGY_TM_SENTINEL
                    && dto.coiled_coils < TOPOLOGY_CC_SENTINEL
                    && dto.longest_idr < TOPOLOGY_IDR_SENTINEL
                {
                    dto
                } else {
                    self.decode_exact_page_record_biophysics(
                        seq_id,
                        p3d_bridge.as_ref(),
                        is_monotonic,
                        &mut cursor_join_idx,
                        &mut seq_cluster_cache,
                        seq_scratch,
                    )
                };
                let has_3d = self.has_3d_for_seq(seq_id);
                let cluster_size = view.cluster_meta(cluster_id).map_or(1, |m| m.member_count);

                records.push(FilteredSeqRecordDto {
                    vault: None,
                    seq_id: raw_id,
                    cluster_id: cluster_id.get(),
                    cluster_size,
                    is_centroid: entry.local_delta_len == 0,
                    accession,
                    description,
                    tax_id,
                    family_id,
                    family_name,
                    seq_len: entry.seq_len,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                    cov_to_centroid: entry.cov_to_centroid,
                    has_3d,
                    biophysics,
                });
            }
        });
        records
    }

    fn decode_exact_page_record_biophysics(
        &self,
        seq_id: SeqId,
        p3d_bridge: Option<&(
            pvault_storage::p3d::P3dPackedResidueTable<'_>,
            &crate::service::P3dJoinIndex,
        )>,
        is_monotonic: bool,
        cursor_join_idx: &mut usize,
        seq_cluster_cache: &mut Option<(ClusterId, CentroidProfile, Bytes)>,
        seq_scratch: &mut Vec<Residue>,
    ) -> BiophysicsSummaryDto {
        let raw_id = seq_id.get();
        let unpacked_via_p3d = p3d_bridge.is_some_and(|(p3d_table, join_idx)| {
            if !join_idx.acc_matches.contains(raw_id) {
                return false;
            }
            let mut local_cursor = if is_monotonic { *cursor_join_idx } else { 0 };
            let res = join_idx
                .lookup_anchored_seq_entry_from(seq_id, &mut local_cursor)
                .and_then(|je| {
                    p3d_table.resolve_residue_slice(
                        je.chain_id,
                        je.chain_start_0based,
                        je.slice_len,
                    )
                })
                .is_some_and(|slice| slice.unpack_into(seq_scratch));
            *cursor_join_idx = local_cursor;
            res
        });
        if unpacked_via_p3d
            || self
                .reader()
                .decode_sequence_with_cluster_cache(seq_id, seq_cluster_cache, seq_scratch)
                .is_ok()
        {
            BiophysicsSummaryDto::from_residues(seq_scratch)
        } else {
            BiophysicsSummaryDto::default()
        }
    }

    #[inline]
    fn compute_length_bucket_histogram(
        &self,
        bitmap: &RoaringBitmap,
        filter_expr: Option<&FilterExpr>,
    ) -> [u32; LengthBucket::COUNT] {
        let mut counts = [0u32; LengthBucket::COUNT];
        if bitmap.is_empty() {
            return counts;
        }
        let len_iv = extract_conjunctive_seq_len_bounds(filter_expr);
        let (min_b, max_b) = len_iv.spanning_length_buckets();
        let lo_idx = min_b.as_usize();
        let hi_idx = max_b.as_usize();
        if lo_idx == hi_idx {
            counts[lo_idx] = u32::try_from(bitmap.len()).unwrap_or(u32::MAX);
            return counts;
        }
        let reader = self.reader();
        if bitmap.len() <= 32_768 {
            let seq_lens = reader.index_view().seq_dir().seq_lens();
            for raw_seq_id in bitmap {
                if let Some(&len) = seq_lens.get(raw_seq_id as usize) {
                    let b_idx = LengthBucket::from_len(len).as_usize();
                    counts[b_idx] = counts[b_idx].saturating_add(1);
                }
            }
            return counts;
        }
        let meta_index = reader.metadata();
        if bitmap.max().is_none_or(|m| m < meta_index.num_seqs()) {
            let max_b_idx = (lo_idx..=hi_idx)
                .max_by_key(|&b_idx| meta_index.length_bitmap_byte_len(LengthBucket::ALL[b_idx]))
                .unwrap_or(lo_idx);
            counts[lo_idx..=hi_idx]
                .par_iter_mut()
                .enumerate()
                .filter(|&(rel_idx, _)| lo_idx + rel_idx != max_b_idx)
                .for_each(|(rel_idx, slot)| {
                    let b_idx = lo_idx + rel_idx;
                    let bucket_bm = meta_index.bitmap_for_length_bucket(LengthBucket::ALL[b_idx]);
                    *slot = u32::try_from(bitmap.intersection_len(bucket_bm)).unwrap_or(u32::MAX);
                });
            let other_sum: u64 = counts.iter().map(|&c| u64::from(c)).sum();
            counts[max_b_idx] =
                u32::try_from(bitmap.len().saturating_sub(other_sum)).unwrap_or(u32::MAX);
            return counts;
        }
        counts[lo_idx..=hi_idx]
            .par_iter_mut()
            .enumerate()
            .for_each(|(rel_idx, slot)| {
                let b_idx = lo_idx + rel_idx;
                let bucket_bm = meta_index.bitmap_for_length_bucket(LengthBucket::ALL[b_idx]);
                *slot = u32::try_from(bitmap.intersection_len(bucket_bm)).unwrap_or(u32::MAX);
            });
        counts
    }

    /// Computes a [`MetadataFilterReport`] (including `matched_seq_count`, `matched_cluster_count`,
    /// `length_bucket_histogram`, `top_tax_ids`, and paginated `records`) from a pre-evaluated `RoaringBitmap`.
    pub fn build_filter_report_from_bitmap(
        &self,
        bitmap: RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<MetadataFilterReport> {
        self.build_filter_report_from_bitmap_with_cluster_count(
            bitmap,
            ClusterCountSource::ComputeFromClusterDir,
            page,
        )
    }

    /// Computes a [`MetadataFilterReport`] from a pre-evaluated `RoaringBitmap`, optionally
    /// reusing a precomputed `matched_cluster_count` via [`ClusterCountSource`].
    pub fn build_filter_report_from_bitmap_with_cluster_count(
        &self,
        bitmap: RoaringBitmap,
        cluster_count_source: ClusterCountSource,
        page: FilterPageRequest,
    ) -> anyhow::Result<MetadataFilterReport> {
        self.build_filter_report_from_bitmap_with_cluster_count_and_expr(
            bitmap,
            cluster_count_source,
            page,
            None,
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
        let reader = self.reader();
        let meta_index = reader.metadata();
        let matched_seq_count = bitmap.len();
        let include_histograms = page.histograms == FilterHistogramPolicy::IncludeHistograms;

        let (matched_cluster_count, len_buckets, tax_summary, records) =
            if include_histograms && matched_seq_count >= 16_384 {
                let ((cluster_cnt, records_res), (buckets, tax_sum)) = rayon::join(
                    || {
                        rayon::join(
                            || match cluster_count_source {
                                ClusterCountSource::ComputeFromClusterDir => {
                                    reader.count_clusters_for_bitmap(&bitmap)
                                }
                                ClusterCountSource::Precomputed(cnt) => cnt,
                            },
                            || self.materialize_filter_page_with_expr(&bitmap, page, filter_expr),
                        )
                    },
                    || {
                        rayon::join(
                            || self.compute_length_bucket_histogram(&bitmap, filter_expr),
                            || meta_index.tax_and_superkingdom_summary_for_bitmap(&bitmap, 5, 4),
                        )
                    },
                );
                (cluster_cnt, buckets, tax_sum, records_res?)
            } else {
                let (cluster_cnt, records_res) = if matched_seq_count >= 16_384 {
                    rayon::join(
                        || match cluster_count_source {
                            ClusterCountSource::ComputeFromClusterDir => {
                                reader.count_clusters_for_bitmap(&bitmap)
                            }
                            ClusterCountSource::Precomputed(cnt) => cnt,
                        },
                        || self.materialize_filter_page_with_expr(&bitmap, page, filter_expr),
                    )
                } else {
                    let cnt = match cluster_count_source {
                        ClusterCountSource::ComputeFromClusterDir if matched_seq_count <= 1 => {
                            matched_seq_count
                        }
                        ClusterCountSource::ComputeFromClusterDir => {
                            reader.count_clusters_for_bitmap(&bitmap)
                        }
                        ClusterCountSource::Precomputed(cnt) => cnt,
                    };
                    (
                        cnt,
                        self.materialize_filter_page_with_expr(&bitmap, page, filter_expr),
                    )
                };
                let (buckets, tax_sum) = if include_histograms {
                    (
                        self.compute_length_bucket_histogram(&bitmap, filter_expr),
                        meta_index.tax_and_superkingdom_summary_for_bitmap(&bitmap, 5, 4),
                    )
                } else {
                    (
                        [0u32; LengthBucket::COUNT],
                        pvault_storage::metadata::TaxonomicSummary::default(),
                    )
                };
                (cluster_cnt, buckets, tax_sum, records_res?)
            };

        let mut top_tax = Vec::with_capacity(tax_summary.top_taxa.len());
        for entry in tax_summary.top_taxa {
            top_tax.push(TaxonCountDto {
                tax_id: entry.tax_id.get(),
                taxon_label: entry.label,
                count: entry.count,
            });
        }

        let mut top_superkingdoms = Vec::with_capacity(tax_summary.top_superkingdoms.len());
        for entry in tax_summary.top_superkingdoms {
            top_superkingdoms.push(TaxonCountDto {
                tax_id: entry.tax_id.get(),
                taxon_label: entry.label,
                count: entry.count,
            });
        }

        let next_end = page.offset.saturating_add(u64::from(page.limit));
        let has_more = page.limit > 0 && next_end < matched_seq_count;

        let summary = MetadataFilterSummaryDto {
            matched_seq_count,
            matched_cluster_count,
            offset: page.offset,
            limit: page.limit,
            sort: page.sort,
            has_more,
            length_bucket_histogram: len_buckets,
            top_tax_ids: top_tax,
            top_superkingdoms,
            records,
        };

        Ok(MetadataFilterReport { bitmap, summary })
    }
}

const MAX_RETAINED_PAGE_SEQ_SCRATCH_CAP: usize = 65_536;

std::thread_local! {
    static TLS_PAGE_SEQ_SCRATCH: std::cell::RefCell<Option<Vec<Residue>>> =
        const { std::cell::RefCell::new(None) };
}

struct TlsPageSeqScratchGuard {
    scratch: Option<Vec<Residue>>,
}

impl TlsPageSeqScratchGuard {
    #[inline]
    fn acquire() -> Self {
        let mut scratch = TLS_PAGE_SEQ_SCRATCH
            .with(|cell| cell.borrow_mut().take())
            .unwrap_or_else(|| Vec::with_capacity(512));
        scratch.clear();
        Self {
            scratch: Some(scratch),
        }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut Vec<Residue> {
        self.scratch.get_or_insert_with(|| Vec::with_capacity(512))
    }
}

impl Drop for TlsPageSeqScratchGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(mut scratch) = self.scratch.take() {
            scratch.clear();
            if scratch.capacity() > MAX_RETAINED_PAGE_SEQ_SCRATCH_CAP {
                scratch.shrink_to(MAX_RETAINED_PAGE_SEQ_SCRATCH_CAP);
            }
            TLS_PAGE_SEQ_SCRATCH.with(|cell| {
                let mut slot = cell.borrow_mut();
                if slot.is_none() {
                    *slot = Some(scratch);
                }
            });
        }
    }
}

#[inline]
fn with_tls_page_seq_scratch<R>(f: impl FnOnce(&mut Vec<Residue>) -> R) -> R {
    let mut guard = TlsPageSeqScratchGuard::acquire();
    f(guard.get_mut())
}

pub(crate) fn or_branch_sort_key(
    expr: &FilterExpr,
    stats: &pvault_core::column_stats::VaultColumnStats,
) -> (super::ast::EvalCostTier, bool, u16) {
    (
        expr.max_cost_tier(),
        expr.contains_prosite_motif(),
        est_branch_selectivity_permille(expr, stats),
    )
}

fn est_branch_selectivity_permille(
    expr: &FilterExpr,
    stats: &pvault_core::column_stats::VaultColumnStats,
) -> u16 {
    match expr {
        FilterExpr::Empty => 0,
        FilterExpr::All => 1000,
        FilterExpr::Pred(pred) => match pred {
            FieldPredicate::SeqId(NumericPredicate::Compare { op: CompOp::Eq, .. })
            | FieldPredicate::Accession(super::ast::StringMatchPredicate::Exact { .. }) => 1,
            FieldPredicate::ClusterId(NumericPredicate::Compare { op: CompOp::Eq, .. })
            | FieldPredicate::FamilyId(NumericPredicate::Compare { op: CompOp::Eq, .. })
            | FieldPredicate::TaxId(NumericPredicate::Compare { op: CompOp::Eq, .. }) => 10,
            FieldPredicate::SeqLen(np) => {
                if let super::ast::DiscreteBounds::Interval { min, max } =
                    np.exact_discrete_bounds(0, u16::MAX)
                    && let Some(iv) = SeqLenInterval::try_new(min, max)
                {
                    return stats.estimate_seq_len_survival_permille(iv);
                }
                500
            }
            FieldPredicate::Biophysics1d { metric, pred } => pred
                .compile_biophys_predicate(*metric)
                .est_survival_permille(Some(stats)),
            _ => 500,
        },
        FilterExpr::And(children) => {
            let mut min_pm = 1000u16;
            for c in children {
                min_pm = min_pm.min(est_branch_selectivity_permille(c, stats));
            }
            min_pm
        }
        _ => 500,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::service::MetadataFilterSpec;

    #[test]
    fn test_extract_conjunctive_seq_len_bounds_disjoint_buckets() {
        let exact_bio = MetadataFilterSpec::parse_where(Some(
            "len >= 120 AND len <= 300 AND mw >= 15000 AND mw <= 35000 AND gravy >= -0.4",
        ))
        .expect("parse exact_bio");
        let iv = extract_conjunctive_seq_len_bounds(Some(&exact_bio.expr));
        assert_eq!(
            iv.spanning_length_buckets(),
            (LengthBucket::Short, LengthBucket::Medium)
        );

        let single_bucket =
            MetadataFilterSpec::parse_where(Some("len >= 110 AND len <= 220")).expect("parse");
        let iv_single = extract_conjunctive_seq_len_bounds(Some(&single_bucket.expr));
        assert_eq!(
            iv_single.spanning_length_buckets(),
            (LengthBucket::Short, LengthBucket::Short)
        );

        let disjunctive =
            MetadataFilterSpec::parse_where(Some("len <= 80 OR len >= 1200")).expect("parse");
        let iv_or = extract_conjunctive_seq_len_bounds(Some(&disjunctive.expr));
        assert!(iv_or.covers_all_length_buckets());
    }
}
