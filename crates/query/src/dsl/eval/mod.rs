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

pub(crate) mod context;
pub(crate) mod fused;
pub(crate) mod p3d_bridge;
mod predicates;
pub(crate) mod sort;

pub(crate) use context::{DslEval, DslVaultEnv};

use bytes::Bytes;
use pvault_core::biophysics::{
    BiophysicsMetric, BiophysicsSummaryDto, SignalPeptideOverride, SignalPeptideProvenance,
    SoaBiophysView, inferred_len_bounds_for_mw,
};
use pvault_core::types::{
    BiophysicsColumnId, ClusterId, LengthBucket, Residue, SeqId, SeqLenInterval,
    TOPOLOGY_CC_SENTINEL, TOPOLOGY_IDR_SENTINEL, TOPOLOGY_TM_SENTINEL, TaxId, unpack_topology_sp,
    unpack_topology_tm,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;

use super::ast::{
    CompOp, ConformationFilter, FieldPredicate, FilterExpr, FilterHistogramPolicy,
    FilterPageRequest, FilterSortOrder, FilteredSeqRecordDto, MAX_SORT_WINDOW,
    MetadataFilterReport, MetadataFilterSummaryDto, NumericPredicate, PredicatePolarity,
    TaxonCountDto,
};
use super::optimizer::optimize_filter_expr_with_curated_sp;
use crate::p3d_join::P3dJoinIndex;
use crate::reader::CentroidProfile;
use pvault_storage::backend::VaultStorage;

/// Hydrates a [`BiophysicsSummaryDto`] from decoded residues while preserving authoritative
/// curated Swiss-Prot `FT SIGNAL` status (`VAULT_FLAG_CURATED_SIGNAL_PEPTIDE`) and non-sentinel
/// Section 6 `tm_helices` / `longest_idr` counts (`INV-SP-CURATED-HYDRATION-PARITY`).
#[must_use]
pub(crate) fn hydrate_biophysics_for_vault_seq(
    poly: pvault_core::types::PolypeptideSlice<'_>,
    soa_opt: Option<&SoaBiophysView<'_>>,
    seq_idx: usize,
    curated_sp: bool,
) -> BiophysicsSummaryDto {
    if !curated_sp {
        return BiophysicsSummaryDto::from_polypeptide_with_sp_override(
            poly,
            SignalPeptideOverride::Predicted,
        );
    }
    let Some(soa) = soa_opt else {
        return BiophysicsSummaryDto::from_polypeptide_with_sp_override(
            poly,
            SignalPeptideOverride::curated_flag(false),
        );
    };
    let raw = soa.raw_seq_biophys(seq_idx);
    let sp_flag = unpack_topology_sp(raw.topology_q);
    let mut dto = BiophysicsSummaryDto::from_polypeptide_with_sp_override(
        poly,
        SignalPeptideOverride::curated_flag(sp_flag),
    );
    let stored_tm = unpack_topology_tm(raw.topology_q);
    if stored_tm < TOPOLOGY_TM_SENTINEL {
        dto.tm_helices = stored_tm;
    }
    if raw.longest_idr < TOPOLOGY_IDR_SENTINEL {
        dto.longest_idr = raw.longest_idr;
    }
    dto
}

/// Indicates whether `DslEval::build_filter_report_from_bitmap_with_cluster_count`
/// should compute the matched cluster count from `ClusterDir` or reuse a caller-supplied count.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ClusterCountSource {
    /// Scan `ClusterDir` against the sequence bitmap to count unique clusters.
    ComputeFromClusterDir,
    /// Reuse a precomputed unique cluster count (e.g., from an MCP `ResultSetStore` handle).
    Precomputed(u64),
}

trait DslSortedPageTarget: sort::TopKPageOutput {
    fn from_seq_id_page(raw_ids: Vec<u32>, desc: bool) -> Self::Output;

    fn select_multi_key<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
        eval: DslEval<'_, S, E>,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        take_count: usize,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Self::Output>;
}

impl DslSortedPageTarget for sort::RawSeqIds {
    #[inline]
    fn from_seq_id_page(raw_ids: Vec<u32>, _desc: bool) -> Vec<u32> {
        raw_ids
    }

    #[inline]
    fn select_multi_key<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
        eval: DslEval<'_, S, E>,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        take_count: usize,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<u32>> {
        eval.select_multi_key_sorted_page_raw_ids(bitmap, page, take_count, filter_expr)
    }
}

impl DslSortedPageTarget for sort::RankedSeqIds {
    #[inline]
    fn from_seq_id_page(raw_ids: Vec<u32>, desc: bool) -> Vec<pvault_core::sort::RankedSeqId> {
        raw_ids
            .into_iter()
            .map(|raw_seq_id| pvault_core::sort::RankedSeqId {
                primary_rank: if desc { !raw_seq_id } else { raw_seq_id },
                raw_seq_id,
            })
            .collect()
    }

    #[inline]
    fn select_multi_key<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
        eval: DslEval<'_, S, E>,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        take_count: usize,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<pvault_core::sort::RankedSeqId>> {
        eval.select_multi_key_sorted_page_ranked_ids(bitmap, page, take_count, filter_expr)
    }
}

/// Controls whether record materialization preserves caller-supplied ID ordering or re-sorts
/// materialized records via `FilterSortChain::compare_records` (`INV-DSL-P3D-SORT-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum PageOrderPolicy {
    PreserveInputOrder = 0,
    RefineSortChain = 1,
}

/// Compares two `(RankedMultiKeySeqId, FilteredSeqRecordDto)` pairs across `chain` alone,
/// using hydrated unified `u32` ranks for every exact-rank-only key (all 5 `.p3d` orders plus
/// `LongestIdr`, `TmHelices`, `CoiledCoils`) and exact `FilteredSeqRecordDto` fields for all
/// remaining keys (`INV-DSL-MULTIKEY-OVERFLOW-4`, `INV-DSL-P3D-SORT-5`).
#[inline]
#[must_use]
pub(crate) fn compare_ranked_records_fields_only(
    chain: super::ast::FilterSortChain,
    a_ranks: &[u32; super::ast::MAX_SORT_CHAIN_KEYS],
    a: &FilteredSeqRecordDto,
    b_ranks: &[u32; super::ast::MAX_SORT_CHAIN_KEYS],
    b: &FilteredSeqRecordDto,
) -> core::cmp::Ordering {
    for (idx, &key) in chain.as_slice().iter().enumerate() {
        let ord = if sort::is_exact_rank_only_key(key) {
            a_ranks[idx].cmp(&b_ranks[idx])
        } else {
            key.compare_field_only(a, b)
        };
        if ord != core::cmp::Ordering::Equal {
            return ord;
        }
    }
    core::cmp::Ordering::Equal
}

#[inline]
fn validate_sort_window(page: FilterPageRequest, sort_label: &str) -> anyhow::Result<u64> {
    let window = page.offset.saturating_add(u64::from(page.limit));
    if window > MAX_SORT_WINDOW {
        anyhow::bail!(
            "Sorted pagination window (offset {} + limit {} = {}) exceeds MAX_SORT_WINDOW ({}) for sort='{}'; refine your WHERE filter or use seq_id_asc / seq_id_desc for deep pagination",
            page.offset,
            page.limit,
            window,
            MAX_SORT_WINDOW,
            sort_label
        );
    }
    Ok(window)
}

#[inline]
fn select_seq_id_sorted_raw_ids(
    bitmap: &RoaringBitmap,
    offset: u64,
    total: u64,
    take_count: usize,
    desc: bool,
) -> Vec<u32> {
    let mut selected = Vec::with_capacity(take_count);
    if desc {
        for i in 0..take_count {
            let rev_idx = total
                .saturating_sub(1)
                .saturating_sub(offset.saturating_add(i as u64));
            let Ok(rank) = u32::try_from(rev_idx) else {
                break;
            };
            let Some(raw_id) = bitmap.select(rank) else {
                break;
            };
            selected.push(raw_id);
        }
    } else {
        let start_rank = u32::try_from(offset).unwrap_or(u32::MAX);
        for i in 0..take_count {
            let rank = start_rank.saturating_add(u32::try_from(i).unwrap_or(0));
            let Some(raw_id) = bitmap.select(rank) else {
                break;
            };
            selected.push(raw_id);
        }
    }
    selected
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
            Self::ClustersOf(inner)
            | Self::Chain(inner)
            | Self::Protein(inner)
            | Self::Not(inner) => inner.has_vault_local_ordinals(),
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
            Self::ClustersOf(inner)
            | Self::Chain(inner)
            | Self::Protein(inner)
            | Self::Not(inner) => inner.contains_prosite_motif(),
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
            Self::All
            | Self::Handle(_)
            | Self::Bitmap(_)
            | Self::ClustersOf(_)
            | Self::Chain(_)
            | Self::Protein(_)
            | Self::Not(_) => false,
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
        FilterExpr::ClustersOf(inner)
        | FilterExpr::Chain(inner)
        | FilterExpr::Protein(inner)
        | FilterExpr::Not(inner) => expr_needs_ast_optimizer(inner),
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
        FilterExpr::Pred(FieldPredicate::PrositeMotif {
            pattern,
            polarity: PredicatePolarity::Positive,
            ..
        }) => {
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

/// Cohesive read-only selectivity estimation context shared across `eval_or_children`,
/// `select_sorted_page_*_for_or`, and `build_explain_plan` (`INV-EXPLAIN-SINGLE-SOURCE`).
#[derive(Copy, Clone)]
pub(crate) struct SelectivityContext<'a> {
    pub(crate) vault_stats: &'a pvault_core::column_stats::VaultColumnStats,
    pub(crate) priors: pvault_core::column_stats::VaultShapePriors,
    pub(crate) p3d_stats: Option<&'a pvault_core::column_stats::P3dColumnStats>,
    pub(crate) p3d_cofactor_view: Option<pvault_core::types::CofactorSubArenaView<'a>>,
    pub(crate) p3d_num_chains: u64,
    pub(crate) tier0_advisor: Option<fused::plan::Tier0IndexAdvisor<'a>>,
}

/// Branch ordering polarity for `FilterExpr::Or` evaluation (`INV-OR-BROADEST-FIRST-COMPLEMENT`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum OrBranchEvalOrder {
    /// Full-bitmap `OR` union (`eval_or_children` and `ExplainOrBranchDto`): execute broadest
    /// cheap branches first (`Reverse(est_survival_permille)`) to cross the `25%` complement-pruning
    /// gate earliest.
    ComplementBroadestFirst = 0,
    /// Top-$K$ biophysical ratchet (`select_sorted_page_*_for_or`): break equal `min_possible_bucket`
    /// ties by cheaper/narrower branches first (`est_survival_permille ASC`).
    TopKMinBucketTieBreak = 1,
}

#[inline]
pub(crate) fn vault_shape_priors(
    view: &pvault_storage::format::PinnedIndexView<'_>,
) -> pvault_core::column_stats::VaultShapePriors {
    let hdr = view.header();
    pvault_core::column_stats::VaultShapePriors {
        num_seqs: hdr.num_seqs,
        num_clusters: hdr.num_clusters,
        multi_member_seq_end: hdr.multi_member_seq_end,
    }
}

pub(crate) fn expr_benefits_from_early_or_complement(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Pred(p) => matches!(
            p,
            FieldPredicate::PrositeMotif { .. }
                | FieldPredicate::TerminalBiophysics(_)
                | FieldPredicate::Description(_)
                | FieldPredicate::DescriptionFused(_)
                | FieldPredicate::StructureSource { .. }
                | FieldPredicate::StructureLicense { .. }
                | FieldPredicate::StructureCofactor { .. }
                | FieldPredicate::Structure3diMotif { .. }
                | FieldPredicate::Structure3d { .. }
                | FieldPredicate::StructureConstellation { .. }
                | FieldPredicate::LongestIdr(_)
                | FieldPredicate::TmHelices(_)
                | FieldPredicate::CoiledCoils(_)
                | FieldPredicate::HasSignalPeptide(_)
        ),
        FilterExpr::ClustersOf(_) | FilterExpr::Chain(_) | FilterExpr::Protein(_) => true,
        FilterExpr::Not(inner) => expr_benefits_from_early_or_complement(inner),
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            children.iter().any(expr_benefits_from_early_or_complement)
        }
        FilterExpr::All | FilterExpr::Empty | FilterExpr::Handle(_) | FilterExpr::Bitmap(_) => {
            false
        }
    }
}

#[inline]
pub(crate) fn or_eval_order_for_branches(branches: &[FilterExpr]) -> OrBranchEvalOrder {
    if branches.iter().any(expr_benefits_from_early_or_complement) {
        OrBranchEvalOrder::ComplementBroadestFirst
    } else {
        OrBranchEvalOrder::TopKMinBucketTieBreak
    }
}

impl<'a, S: VaultStorage + 'a, E: DslVaultEnv<S> + ?Sized> DslEval<'a, S, E> {
    #[inline]
    pub(crate) fn effective_universe_seqs(self, parent_num_seqs: u64) -> u64 {
        self.universe_mask_len().unwrap_or(parent_num_seqs)
    }

    #[inline]
    pub(crate) fn tier0_advisor_with_join(
        self,
        view: &'a pvault_storage::format::PinnedIndexView<'a>,
        join_opt: Option<&P3dJoinIndex>,
    ) -> fused::plan::Tier0IndexAdvisor<'a> {
        use pvault_core::column_stats::CardinalityEstimate;

        let priors = vault_shape_priors(view);
        let universe_seqs = self.effective_universe_seqs(priors.num_seqs);
        let p3d_acc_matches = if self.structure_vault().is_none() {
            Some(CardinalityEstimate::exact(0))
        } else if self.is_coindexed_p3d() {
            Some(CardinalityEstimate::exact(universe_seqs))
        } else {
            join_opt.map(|j| CardinalityEstimate::exact(self.p3d_universe_acc_count(j)))
        };
        fused::plan::Tier0IndexAdvisor {
            index_view: view,
            meta_idx: self.reader().metadata(),
            priors,
            universe_seqs,
            p3d_acc_matches,
        }
    }

    #[inline]
    pub(crate) fn full_universe_bitmap(self) -> RoaringBitmap {
        if let Some(mask) = self.universe_mask() {
            return mask.clone();
        }
        let num_seqs = self.reader().metadata().num_seqs();
        let mut all = RoaringBitmap::new();
        pvault_storage::metadata::insert_range_non_run(&mut all, 0, num_seqs);
        all
    }

    /// Evaluates a [`FilterExpr`] with exact member semantics, returning the matching
    /// `RoaringBitmap` of sequence IDs.
    pub(crate) fn evaluate_filter_expr(self, expr: &FilterExpr) -> anyhow::Result<RoaringBitmap> {
        Ok(self.evaluate_filter_expr_with_cluster_count(expr)?.0)
    }

    /// Test-only unoptimized evaluator bypassing [`optimize_filter_expr_with_curated_sp`] so
    /// metamorphic property tests directly verify `eval(unoptimized) == eval(optimized)`.
    #[cfg(test)]
    pub(crate) fn evaluate_filter_expr_unoptimized(
        self,
        expr: &FilterExpr,
    ) -> anyhow::Result<RoaringBitmap> {
        let _budget_scope = pvault_storage::config::QueryBudgetScope::enter();
        let base_cands = self.universe_mask();
        Ok(self.eval_top_expr_with_cluster_count(expr, base_cands)?.0)
    }

    pub(crate) fn evaluate_filter_expr_with_cluster_count(
        self,
        expr: &FilterExpr,
    ) -> anyhow::Result<(RoaringBitmap, ClusterCountSource)> {
        let _budget_scope = pvault_storage::config::QueryBudgetScope::enter();
        let base_cands = self.universe_mask();
        if !expr_needs_ast_optimizer(expr) {
            return self.eval_top_expr_with_cluster_count(expr, base_cands);
        }
        let plan =
            optimize_filter_expr_with_curated_sp(expr, self.reader().has_curated_signal_peptide());
        if plan.short_circuited_empty {
            return Ok((RoaringBitmap::new(), ClusterCountSource::Precomputed(0)));
        }
        self.eval_top_expr_with_cluster_count(&plan.expr, base_cands)
    }

    fn eval_top_expr_with_cluster_count(
        self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<(RoaringBitmap, ClusterCountSource)> {
        if expr.is_centroid_subset() {
            let bm = self.eval_expr_with_candidates(expr, candidates)?;
            let len = bm.len();
            return Ok((bm, ClusterCountSource::Precomputed(len)));
        }
        if matches!(expr, FilterExpr::All) && candidates.is_none() && self.universe_mask().is_none()
        {
            let bm = self.full_universe_bitmap();
            let total_clusters = self.reader().index_view().header().num_clusters;
            return Ok((bm, ClusterCountSource::Precomputed(total_clusters)));
        }
        if matches!(expr, FilterExpr::Empty) {
            return Ok((RoaringBitmap::new(), ClusterCountSource::Precomputed(0)));
        }
        if candidates.is_none()
            && self.universe_mask().is_none()
            && self
                .structure_vault()
                .is_some_and(|p3d| p3d.index_view().header().num_chains > 0)
        {
            if matches!(
                expr,
                FilterExpr::Pred(FieldPredicate::Has3d(ConformationFilter::With3dEnsemble))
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
                    FilterExpr::Pred(FieldPredicate::Has3d(ConformationFilter::With3dEnsemble))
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
        self,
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
                    if let Some(umask) = self.universe_mask() {
                        out &= umask;
                    }
                    Self::clamp_bitmap_to_vault(&mut out, num_seqs);
                    Ok(out)
                }
            }
            FilterExpr::ClustersOf(inner) => self.eval_clusters_of_expr(inner, candidates),
            FilterExpr::Chain(inner) => self.eval_chain_scope_expr(inner, candidates),
            FilterExpr::Protein(inner) => self.eval_expr_with_candidates(inner, candidates),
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
                    let matched = self.eval_expr_with_candidates(inner, self.universe_mask())?;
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
                | FieldPredicate::Accession(
                    super::ast::StringMatchPredicate::Contains { .. }
                    | super::ast::StringMatchPredicate::Suffix { .. },
                )
                | FieldPredicate::FamilyName(
                    super::ast::StringMatchPredicate::Contains { .. }
                    | super::ast::StringMatchPredicate::Suffix { .. },
                ),
            ) => true,
            FilterExpr::ClustersOf(inner)
            | FilterExpr::Chain(inner)
            | FilterExpr::Protein(inner)
            | FilterExpr::Not(inner) => Self::expr_has_cold_substr_scan(inner),
            FilterExpr::And(children) | FilterExpr::Or(children) => {
                children.iter().any(Self::expr_has_cold_substr_scan)
            }
            _ => false,
        }
    }

    fn eval_clusters_of_seed(
        self,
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
            if let Some(umask) = self.universe_mask() {
                expanded_cands &= umask;
            }
            if expanded_cands.len() < num_seqs {
                return self.eval_expr_with_candidates(inner, Some(&expanded_cands));
            }
        }
        self.eval_expr_with_candidates(inner, self.universe_mask())
    }

    fn eval_clusters_of_expr(
        self,
        inner: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        if self.universe_mask().is_none()
            && matches!(
                inner,
                FilterExpr::Pred(FieldPredicate::Has3d(ConformationFilter::With3dEnsemble))
            )
            && let Some(join_idx) = self.p3d_join_bitmaps()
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
            if let Some(umask) = self.universe_mask() {
                expanded &= umask;
            }
            expanded
        })
    }

    fn eval_or_children(
        self,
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
        let reader = self.reader();
        let view = reader.index_view();
        let priors = vault_shape_priors(&view);
        let universe_seqs = self.effective_universe_seqs(priors.num_seqs);
        let advisor = self.tier0_advisor_with_join(&view, self.prebuilt_p3d_join_bitmaps());
        let p3d_opt = self.structure_vault();
        let p3d_view_opt = p3d_opt.map(|p3d| p3d.index_view());
        let p3d_soa_opt = p3d_view_opt
            .as_ref()
            .map(pvault_storage::p3d::P3dPinnedIndexView::soa_3d);
        let ctx = SelectivityContext {
            vault_stats: reader.column_stats(),
            priors,
            p3d_stats: p3d_opt.map(|p3d| p3d.column_stats()),
            p3d_cofactor_view: p3d_soa_opt
                .as_ref()
                .map(pvault_core::types::SoaStructure3dView::cofactor_sub_arena),
            p3d_num_chains: p3d_view_opt.as_ref().map_or(0, |pv| pv.header().num_chains),
            tier0_advisor: Some(advisor),
        };
        let eval_order = or_eval_order_for_branches(children);
        let mut sorted: Vec<&FilterExpr> = children.iter().collect();
        sorted.sort_by_cached_key(|c| or_branch_sort_key_with_ctx(c, &ctx, eval_order));
        let is_sub_candidates = match (candidates, self.universe_mask()) {
            (None, _) => false,
            (Some(c), Some(u)) => !core::ptr::eq(c, u),
            (Some(_), None) => true,
        };
        let mut union_bm = RoaringBitmap::new();
        let mut remaining: Option<RoaringBitmap> = None;

        for (idx, child) in sorted.iter().enumerate() {
            let routes_to_fused = matches!(
                child,
                FilterExpr::And(_)
                    | FilterExpr::Pred(_)
                        if !matches!(
                            child,
                            FilterExpr::Pred(p)
                                if p.eval_route() == super::ast::PredEvalRoute::Tier0Direct
                        )
            );
            if remaining.is_none()
                && !union_bm.is_empty()
                && (is_sub_candidates
                    && (child.max_cost_tier() > super::ast::EvalCostTier::Tier0IndexBitmap
                        || expr_benefits_from_early_or_complement(child))
                    || (!routes_to_fused
                        && expr_benefits_from_early_or_complement(child)
                        && union_bm.len() >= (universe_seqs / 4).max(1)))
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
            let or_exclude = (remaining.is_none() && !union_bm.is_empty()).then_some(&union_bm);
            let branch = self.eval_or_single_branch(child, branch_cands, or_exclude)?;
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

    #[inline]
    fn eval_or_single_branch(
        &self,
        child: &FilterExpr,
        branch_cands: Option<&RoaringBitmap>,
        or_exclude: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        if let Some(ex) = or_exclude {
            match child {
                FilterExpr::And(grandchildren) => {
                    return self.eval_fused_and_with_or_exclude(
                        grandchildren,
                        branch_cands,
                        Some(ex),
                    );
                }
                FilterExpr::Pred(p)
                    if p.eval_route() == super::ast::PredEvalRoute::FusedPipeline =>
                {
                    return self.eval_fused_and_with_or_exclude(
                        std::slice::from_ref(child),
                        branch_cands,
                        Some(ex),
                    );
                }
                _ => {}
            }
        }
        self.eval_expr_with_candidates(child, branch_cands)
    }

    /// Selects a sorted slice `[offset .. offset + limit)` of raw `u32` sequence IDs from `bitmap`.
    ///
    /// - For [`FilterSortOrder::SeqIdAsc`] and [`FilterSortOrder::SeqIdDesc`], uses $O(\text{limit})$
    ///   `RoaringBitmap::select(rank)`.
    /// - For Pod metadata/biophysical sort orders, enforces `offset + limit <= MAX_SORT_WINDOW` (`50,000`)
    ///   and performs a zero-decompression bounded Top-$K$ selection (`K = offset + limit`) over
    ///   `SeqDir`, `SeqBiophysDir`, `ClusterDir`, and `ClusterBiophysZoneDir`.
    #[inline]
    pub(crate) fn select_sorted_page_raw_ids(
        self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<u32>> {
        self.select_sorted_page_raw_ids_with_expr(bitmap, page, None)
    }

    pub(crate) fn select_sorted_page_raw_ids_for_expr(
        self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<u32>> {
        self.select_sorted_page_for_expr::<sort::RawSeqIds>(expr, candidates, page)
    }

    pub(crate) fn select_sorted_page_ranked_ids_for_expr(
        self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<pvault_core::sort::RankedSeqId>> {
        self.select_sorted_page_for_expr::<sort::RankedSeqIds>(expr, candidates, page)
    }

    pub(crate) fn select_sorted_page_multi_ranked_ids_for_expr(
        self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<sort::RankedMultiKeySeqId>> {
        let sort_chain = page.effective_sort_chain();
        if sort_chain.len() <= 1 {
            let single = self.select_sorted_page_ranked_ids_for_expr(expr, candidates, page)?;
            return Ok(single
                .into_iter()
                .map(sort::RankedMultiKeySeqId::from_single)
                .collect());
        }
        let opt =
            optimize_filter_expr_with_curated_sp(expr, self.reader().has_curated_signal_peptide())
                .expr;
        if page.limit == 0 {
            return Ok(Vec::new());
        }
        let bm = self.eval_expr_with_candidates(&opt, candidates)?;
        self.select_sorted_page_multi_ranked_ids(&bm, page, Some(&opt))
    }

    pub(crate) fn select_sorted_page_multi_ranked_ids(
        self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<sort::RankedMultiKeySeqId>> {
        let sort_chain = page.effective_sort_chain();
        if sort_chain.len() <= 1 {
            let single = self.select_sorted_page_ranked_ids(bitmap, page, filter_expr)?;
            return Ok(single
                .into_iter()
                .map(sort::RankedMultiKeySeqId::from_single)
                .collect());
        }
        let total = bitmap.len();
        if page.limit == 0 || page.offset >= total {
            return Ok(Vec::new());
        }
        let available = total.saturating_sub(page.offset);
        let take_count = usize::try_from(available.min(u64::from(page.limit))).unwrap_or(0);
        if take_count == 0 {
            return Ok(Vec::new());
        }
        self.select_multi_key_sorted_page_multi_ranked_ids(bitmap, page, take_count, filter_expr)
    }

    fn select_sorted_page_for_expr<O: DslSortedPageTarget>(
        self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
        page: FilterPageRequest,
    ) -> anyhow::Result<O::Output> {
        let sort_chain = page.effective_sort_chain();
        let opt =
            optimize_filter_expr_with_curated_sp(expr, self.reader().has_curated_signal_peptide())
                .expr;
        if page.limit == 0 {
            return Ok(O::Output::default());
        }
        let primary_sort = sort_chain.primary();
        let window = page.offset.saturating_add(u64::from(page.limit));
        let legacy_capped_bypass = sort::OverflowSortSpec::from_filter_sort_order(primary_sort)
            .is_some()
            && self
                .reader()
                .soa_biophys()
                .is_some_and(|s| s.overflow().is_none());
        if let FilterExpr::Or(branches) = &opt
            && sort_chain.len() <= 1
            && window <= MAX_SORT_WINDOW
            && !legacy_capped_bypass
            && let Some((col_id, dir)) = sort::biophys_column_for_sort(primary_sort)
        {
            return self.select_sorted_page_for_or::<O>(branches, candidates, page, col_id, dir);
        }
        let bm = self.eval_expr_with_candidates(&opt, candidates)?;
        self.select_sorted_page_with_expr_output::<O>(&bm, page, Some(&opt))
    }

    pub(crate) fn select_refined_sorted_page_raw_ids_for_expr(
        self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<u32>> {
        let raw_ids = self.select_sorted_page_raw_ids_for_expr(expr, candidates, page)?;
        let sort_chain = page.effective_sort_chain();
        if sort_chain.len() == 1
            && sort_chain.requires_materialized_refinement()
            && raw_ids.len() > 1
        {
            let refined = self.materialize_filter_page_for_raw_ids_with_policy(
                &raw_ids,
                page.with_projection(super::ast::FilterRecordProjection::HOT_INDEX_ONLY),
                PageOrderPolicy::RefineSortChain,
            );
            return Ok(refined.into_iter().map(|r| r.seq_id).collect());
        }
        Ok(raw_ids)
    }

    /// Evaluates `expr` and materializes `[offset .. offset + limit)` [`FilteredSeqRecordDto`]
    /// records, activating `OR` Top-$K$ pushdown, `SortDomainBounds`, and post-selection tie
    /// refinement (`INV-OR-TOPK-SURFACE-PARITY`).
    pub(crate) fn materialize_filtered_seq_page_for_expr(
        self,
        expr: &FilterExpr,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
        let sort_chain = page.effective_sort_chain();
        if page.limit == 0 {
            return Ok(Vec::new());
        }
        if sort_chain.len() > 1 && sort_chain.requires_materialized_refinement() {
            let opt = optimize_filter_expr_with_curated_sp(
                expr,
                self.reader().has_curated_signal_peptide(),
            )
            .expr;
            let bm = self.eval_expr_with_candidates(&opt, self.universe_mask())?;
            return self.materialize_filter_page_with_expr(&bm, page, Some(&opt));
        }
        let raw_ids = self.select_sorted_page_raw_ids_for_expr(expr, self.universe_mask(), page)?;
        let order_policy = if sort_chain.requires_materialized_refinement() {
            PageOrderPolicy::RefineSortChain
        } else {
            PageOrderPolicy::PreserveInputOrder
        };
        Ok(self.materialize_filter_page_for_raw_ids_with_policy(&raw_ids, page, order_policy))
    }

    fn collect_or_topk_biophys_selector(
        &self,
        branches: &[FilterExpr],
        candidates: Option<&RoaringBitmap>,
        k: usize,
        col_id: BiophysicsColumnId,
        dir: sort::SortDirection,
    ) -> anyhow::Result<Option<pvault_core::sort::TopKU64Selector>> {
        struct OrTopKBranch<'a> {
            min_rank: u32,
            sort_key: (super::ast::EvalCostTier, bool, i32),
            bounds: sort::SortDomainBounds,
            expr: &'a FilterExpr,
        }

        let reader = self.reader();
        let view = reader.index_view();
        let Some(soa) = view.soa_biophys() else {
            return Ok(None);
        };
        if k == 0 {
            return Ok(Some(pvault_core::sort::TopKU64Selector::with_capacity(0)));
        }

        let mut ordered: Vec<OrTopKBranch<'_>> = branches
            .iter()
            .map(|b| {
                let bounds = sort::SortDomainBounds::for_expr(Some(b), col_id);
                OrTopKBranch {
                    min_rank: sort::min_possible_unified_rank(col_id, dir, bounds),
                    sort_key: (b.max_cost_tier(), b.contains_prosite_motif(), 0),
                    bounds,
                    expr: b,
                }
            })
            .collect();
        ordered.sort_by_key(|b| (b.min_rank, b.sort_key));
        if ordered
            .windows(2)
            .any(|w| (w[0].min_rank, w[0].sort_key) == (w[1].min_rank, w[1].sort_key))
        {
            let priors = vault_shape_priors(&view);
            let advisor = self.tier0_advisor_with_join(&view, self.prebuilt_p3d_join_bitmaps());
            let p3d_opt = self.structure_vault();
            let p3d_view_opt = p3d_opt.map(|p3d| p3d.index_view());
            let p3d_soa_opt = p3d_view_opt
                .as_ref()
                .map(pvault_storage::p3d::P3dPinnedIndexView::soa_3d);
            let ctx = SelectivityContext {
                vault_stats: reader.column_stats(),
                priors,
                p3d_stats: p3d_opt.map(|p3d| p3d.column_stats()),
                p3d_cofactor_view: p3d_soa_opt
                    .as_ref()
                    .map(pvault_core::types::SoaStructure3dView::cofactor_sub_arena),
                p3d_num_chains: p3d_view_opt.as_ref().map_or(0, |pv| pv.header().num_chains),
                tier0_advisor: Some(advisor),
            };
            for item in &mut ordered {
                item.sort_key = or_branch_sort_key_with_ctx(
                    item.expr,
                    &ctx,
                    OrBranchEvalOrder::TopKMinBucketTieBreak,
                );
            }
            ordered.sort_by_key(|b| (b.min_rank, b.sort_key));
        }

        let num_seqs = reader.metadata().num_seqs();
        let mut selector = pvault_core::sort::TopKU64Selector::with_capacity(k);
        let mut seen = RoaringBitmap::new();

        for b in ordered {
            if selector.threshold() < u64::MAX && b.min_rank > selector.threshold_primary_u32() {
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
                sort::OrPlanarPushdownSpec {
                    view: &view,
                    soa: &soa,
                    col_id,
                    dir,
                    bounds: b.bounds,
                    k,
                },
                &branch_bm,
                &mut selector,
            );
        }
        Ok(Some(selector))
    }

    fn eval_or_union_fallback(
        &self,
        branches: &[FilterExpr],
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let mut union_bm = RoaringBitmap::new();
        let num_seqs = self.reader().metadata().num_seqs();
        for b in branches {
            let bm = self.eval_expr_with_candidates(b, candidates)?;
            union_bm |= bm;
        }
        Self::clamp_bitmap_to_vault(&mut union_bm, num_seqs);
        Ok(union_bm)
    }

    fn select_sorted_page_for_or<O: DslSortedPageTarget>(
        &self,
        branches: &[FilterExpr],
        candidates: Option<&RoaringBitmap>,
        page: FilterPageRequest,
        col_id: BiophysicsColumnId,
        dir: sort::SortDirection,
    ) -> anyhow::Result<O::Output> {
        let k = usize::try_from(page.offset.saturating_add(u64::from(page.limit))).unwrap_or(0);
        if k == 0 {
            return Ok(O::Output::default());
        }
        let Some(selector) =
            self.collect_or_topk_biophys_selector(branches, candidates, k, col_id, dir)?
        else {
            let union_bm = self.eval_or_union_fallback(branches, candidates)?;
            return self.select_sorted_page_with_expr_output::<O>(&union_bm, page, None);
        };
        let slice = sort::SortPageSlice {
            k,
            offset: usize::try_from(page.offset).unwrap_or(0),
            take_count: usize::from(page.limit),
        };
        Ok(O::finish_u64_selector(selector, slice))
    }

    /// Selects a sorted slice `[offset .. offset + limit)` of raw `u32` sequence IDs from `bitmap`,
    /// tightening 256-bucket biophysical saturation bounds when `filter_expr` is supplied
    /// (`INV-SORT-DOMAIN-SATURATION`).
    #[inline]
    pub(crate) fn select_sorted_page_raw_ids_with_expr(
        self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<u32>> {
        self.select_sorted_page_with_expr_output::<sort::RawSeqIds>(bitmap, page, filter_expr)
    }

    /// Selects a sorted slice `[offset .. offset + limit)` of `(primary_rank, raw_seq_id)` pairs
    /// (`RankedSeqId`) from `bitmap` without decompressing `.pvpack` sequence/header records
    /// (`INV-FED-SORT-KEY-THEN-MATERIALIZE`).
    #[inline]
    pub(crate) fn select_sorted_page_ranked_ids(
        self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<pvault_core::sort::RankedSeqId>> {
        self.select_sorted_page_with_expr_output::<sort::RankedSeqIds>(bitmap, page, filter_expr)
    }

    fn decode_exact_unified_rank_for_spec(
        &self,
        raw_id: u32,
        spec: sort::OverflowSortSpec,
        dir: sort::SortDirection,
        cluster_cache: &mut Option<(ClusterId, CentroidProfile, Bytes)>,
        seq_scratch: &mut Vec<Residue>,
    ) -> u32 {
        let reader = self.reader();
        let Some(seq_id) = SeqId::new(raw_id) else {
            return u32::MAX;
        };
        if reader
            .decode_sequence_with_cluster_cache(seq_id, cluster_cache, seq_scratch)
            .is_err()
        {
            return u32::MAX;
        }
        let view = reader.index_view();
        let soa_opt = view.soa_biophys();
        let sp_override = if reader.has_curated_signal_peptide() {
            let flag = soa_opt.as_ref().is_some_and(|soa| {
                (raw_id as usize) < soa.num_seqs()
                    && unpack_topology_sp(soa.raw_seq_biophys(raw_id as usize).topology_q)
            });
            SignalPeptideOverride::curated_flag(flag)
        } else {
            SignalPeptideOverride::Predicted
        };
        let poly = pvault_core::types::PolypeptideSlice::with_termini(
            seq_scratch,
            reader.seq_termini_at(seq_id),
        );
        match spec {
            sort::OverflowSortSpec::LongestIdr
            | sort::OverflowSortSpec::TmHelices
            | sort::OverflowSortSpec::CoiledCoils => {
                let topo = pvault_core::biophysics::eval_construct_topology_residues_with_sp(
                    poly,
                    sp_override,
                );
                match spec {
                    sort::OverflowSortSpec::LongestIdr => dir.to_u16_primary(topo.longest_idr),
                    sort::OverflowSortSpec::TmHelices => {
                        u32::from(dir.to_u8_bucket(topo.tm_helices))
                    }
                    sort::OverflowSortSpec::CoiledCoils => {
                        u32::from(dir.to_u8_bucket(topo.coiled_coils))
                    }
                    _ => unreachable!(),
                }
            }
            sort::OverflowSortSpec::Cys
            | sort::OverflowSortSpec::A280
            | sort::OverflowSortSpec::Charge => {
                let dto =
                    BiophysicsSummaryDto::from_polypeptide_with_sp_override(poly, sp_override);
                match spec {
                    sort::OverflowSortSpec::Cys => dir.to_u16_primary(dto.cys_count),
                    sort::OverflowSortSpec::A280 => {
                        dir.to_u16_primary(pvault_core::biophysics::quantize_a280_x100(dto.a280))
                    }
                    sort::OverflowSortSpec::Charge => {
                        let x10 = pvault_core::biophysics::quantize_charge_x10(dto.net_charge_ph74);
                        let biased = sort::biased_charge_x10(x10);
                        if dir.is_desc() { !biased } else { biased }
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    fn finish_legacy_sentinel_single_key<O: sort::TopKPageOutput>(
        &self,
        bitmap: &RoaringBitmap,
        mut merged: Vec<pvault_core::sort::RankedSeqId>,
        spec: sort::OverflowSortSpec,
        dir: sort::SortDirection,
        sentinel_scope: sort::LegacySentinelScope,
        slice: sort::SortPageSlice,
    ) -> O::Output {
        let reader = self.reader();
        let view = reader.index_view();
        let Some(soa) = view.soa_biophys() else {
            return O::Output::default();
        };
        let cap = sort::LEGACY_SENTINEL_REFINE_CAP.max(slice.k);
        let sentinel_ids =
            sort::collect_legacy_sentinel_ids(&soa, bitmap, spec, dir, sentinel_scope, cap);
        let decoded_sentinels: Vec<pvault_core::sort::RankedSeqId> = if sentinel_ids.len() >= 8 {
            let chunk_len = sentinel_ids
                .len()
                .div_ceil(rayon::current_num_threads().max(1))
                .max(4);
            sentinel_ids
                .par_chunks(chunk_len)
                .flat_map_iter(|chunk| {
                    let mut cache = None;
                    let mut scratch = Vec::with_capacity(512);
                    let mut out = Vec::with_capacity(chunk.len());
                    for &raw_id in chunk {
                        let rank = self.decode_exact_unified_rank_for_spec(
                            raw_id,
                            spec,
                            dir,
                            &mut cache,
                            &mut scratch,
                        );
                        out.push(pvault_core::sort::RankedSeqId::new(rank, raw_id));
                    }
                    out
                })
                .collect()
        } else {
            let mut cache = None;
            let mut scratch = Vec::with_capacity(512);
            sentinel_ids
                .into_iter()
                .map(|raw_id| {
                    let rank = self.decode_exact_unified_rank_for_spec(
                        raw_id,
                        spec,
                        dir,
                        &mut cache,
                        &mut scratch,
                    );
                    pvault_core::sort::RankedSeqId::new(rank, raw_id)
                })
                .collect()
        };
        merged.extend(decoded_sentinels);
        merged.sort_unstable_by_key(|r| (r.primary_rank, r.raw_seq_id));
        let end = slice
            .offset
            .saturating_add(slice.take_count)
            .min(merged.len());
        if slice.offset >= end {
            return O::Output::default();
        }
        O::finish_ranked_vec(merged[slice.offset..end].to_vec())
    }

    #[inline]
    fn select_sorted_page_with_expr_output<O: DslSortedPageTarget>(
        self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<O::Output> {
        let sort_chain = page.effective_sort_chain();
        let total = bitmap.len();
        if page.limit == 0 || page.offset >= total {
            return Ok(O::Output::default());
        }
        let available = total.saturating_sub(page.offset);
        let take_count = usize::try_from(available.min(u64::from(page.limit))).unwrap_or(0);
        if take_count == 0 {
            return Ok(O::Output::default());
        }

        if sort_chain.len() > 1 {
            return O::select_multi_key(self, bitmap, page, take_count, filter_expr);
        }

        let primary_sort = sort_chain.primary();
        match primary_sort {
            FilterSortOrder::SeqIdAsc | FilterSortOrder::SeqIdDesc => {
                let desc = primary_sort == FilterSortOrder::SeqIdDesc;
                let raw_ids =
                    select_seq_id_sorted_raw_ids(bitmap, page.offset, total, take_count, desc);
                Ok(O::from_seq_id_page(raw_ids, desc))
            }
            sort => {
                let window = validate_sort_window(page, sort.as_str())?;
                let k = usize::try_from(window.min(total)).unwrap_or(take_count);
                let offset_usize = usize::try_from(page.offset).unwrap_or(0);
                let reader = self.reader();
                let view = reader.index_view();
                let meta_idx = reader.metadata();
                let (stride_first_seq, superblocks) =
                    self.resolve_cluster_sort_aux(&view, bitmap, total, sort);
                let p3d_opt = sort.is_p3d_sort().then(|| self.structure_vault()).flatten();
                let p3d_view_opt = p3d_opt.map(|p| p.index_view());
                let p3d_ctx = p3d_opt.zip(p3d_view_opt.as_ref()).map(|(p3d, p3d_view)| {
                    let is_coindexed = self.is_coindexed_p3d();
                    let join_idx = if is_coindexed {
                        None
                    } else {
                        self.p3d_join_bitmaps()
                    };
                    sort::P3dSortContext {
                        p3d,
                        p3d_view,
                        join_idx,
                        is_coindexed,
                    }
                });
                let slice = sort::SortPageSlice {
                    k,
                    offset: offset_usize,
                    take_count,
                };
                match sort::select_non_ordinal_sorted_output::<O>(
                    sort::SortIndexCtx {
                        view: &view,
                        meta_idx,
                        stride_first_seq,
                        superblocks,
                        filter_expr,
                        p3d: p3d_ctx,
                    },
                    bitmap,
                    sort,
                    slice,
                ) {
                    sort::SingleKeySortOutcome::Done(out) => Ok(out),
                    sort::SingleKeySortOutcome::NeedsLegacySentinelRefine {
                        non_sentinel_ranked,
                        spec,
                        dir,
                        sentinel_scope,
                    } => Ok(self.finish_legacy_sentinel_single_key::<O>(
                        bitmap,
                        non_sentinel_ranked,
                        spec,
                        dir,
                        sentinel_scope,
                        slice,
                    )),
                }
            }
        }
    }

    fn soa_overflow_raw_u8(
        soa: &pvault_core::biophysics::SoaBiophysView<'_>,
        spec: sort::OverflowSortSpec,
        idx: usize,
    ) -> Option<u8> {
        match spec {
            sort::OverflowSortSpec::Cys => {
                soa.column(BiophysicsColumnId::CysCount).get(idx).copied()
            }
            sort::OverflowSortSpec::LongestIdr => {
                soa.column(BiophysicsColumnId::LongestIdr).get(idx).copied()
            }
            sort::OverflowSortSpec::A280 => soa
                .column(BiophysicsColumnId::Uv280Extinction)
                .get(idx)
                .copied(),
            sort::OverflowSortSpec::Charge => soa
                .column(BiophysicsColumnId::NetChargePh74)
                .get(idx)
                .copied(),
            sort::OverflowSortSpec::TmHelices => soa
                .column(BiophysicsColumnId::Topology)
                .get(idx)
                .map(|&q| unpack_topology_tm(q)),
            sort::OverflowSortSpec::CoiledCoils => soa
                .column(BiophysicsColumnId::Topology)
                .get(idx)
                .map(|&q| pvault_core::types::unpack_topology_cc(q)),
        }
    }

    fn hydrate_legacy_multi_key_candidates(
        &self,
        ctx: sort::SortIndexCtx<'_>,
        chain: super::ast::FilterSortChain,
        prefix_len: usize,
        candidates: &mut [sort::RankedMultiKeySeqId],
    ) {
        let Some(soa) = ctx.view.soa_biophys() else {
            return;
        };
        let keys = chain.as_slice();
        let mut first_sat_key_idx: Vec<Option<usize>> = Vec::with_capacity(candidates.len());
        let mut sat_work: Vec<(usize, u32)> = Vec::new();
        for (cand_idx, cand) in candidates.iter().enumerate() {
            let idx = cand.raw_seq_id as usize;
            let first_sat = keys[..prefix_len]
                .iter()
                .enumerate()
                .find_map(|(k_idx, &key)| {
                    let (spec, _) = sort::OverflowSortSpec::from_filter_sort_order(key)?;
                    let raw_u8 = Self::soa_overflow_raw_u8(&soa, spec, idx)?;
                    spec.is_raw_u8_sentinel(raw_u8).then_some(k_idx)
                });
            if first_sat.is_some() {
                sat_work.push((cand_idx, cand.raw_seq_id));
            }
            first_sat_key_idx.push(first_sat);
        }
        if sat_work.is_empty() {
            return;
        }
        // Step 1: Restore all non-sentinel masked secondary ranks `ranks[first_sat+1..prefix_len]`.
        sort::restore_legacy_masked_secondary_ranks(
            ctx,
            chain,
            prefix_len,
            candidates,
            &first_sat_key_idx,
        );
        // Step 2: Overwrite every saturated capped key in `0..prefix_len` with exact decoded ranks.
        let decode_row = |raw_id: u32,
                          cache: &mut Option<(ClusterId, CentroidProfile, Bytes)>,
                          scratch: &mut Vec<Residue>|
         -> [Option<u32>; super::ast::MAX_SORT_CHAIN_KEYS] {
            let mut exact = [None; super::ast::MAX_SORT_CHAIN_KEYS];
            let idx = raw_id as usize;
            for (k_idx, &key) in keys[..prefix_len].iter().enumerate() {
                if let Some((spec, dir)) = sort::OverflowSortSpec::from_filter_sort_order(key)
                    && Self::soa_overflow_raw_u8(&soa, spec, idx)
                        .is_some_and(|v| spec.is_raw_u8_sentinel(v))
                {
                    exact[k_idx] = Some(
                        self.decode_exact_unified_rank_for_spec(raw_id, spec, dir, cache, scratch),
                    );
                }
            }
            exact
        };

        let hydrated: Vec<(usize, [Option<u32>; super::ast::MAX_SORT_CHAIN_KEYS])> = if sat_work
            .len()
            >= 8
        {
            let chunk_len = sat_work
                .len()
                .div_ceil(rayon::current_num_threads().max(1))
                .max(4);
            sat_work
                .par_chunks(chunk_len)
                .flat_map_iter(|chunk| {
                    let mut cache = None;
                    let mut scratch = Vec::with_capacity(512);
                    chunk
                        .iter()
                        .map(|&(cand_idx, raw_id)| {
                            (cand_idx, decode_row(raw_id, &mut cache, &mut scratch))
                        })
                        .collect::<Vec<_>>()
                })
                .collect()
        } else {
            let mut cache = None;
            let mut scratch = Vec::with_capacity(512);
            sat_work
                .iter()
                .map(|&(cand_idx, raw_id)| (cand_idx, decode_row(raw_id, &mut cache, &mut scratch)))
                .collect()
        };

        for (cand_idx, exact_arr) in hydrated {
            for (k_idx, val_opt) in exact_arr.into_iter().enumerate() {
                if let Some(val) = val_opt {
                    candidates[cand_idx].ranks[k_idx] = val;
                }
            }
        }
        candidates.sort_unstable();
    }

    /// Hydrates Phase-2 unified `u32` ranks at key indices `start_key_idx..chain.len()` for every
    /// exact-rank-only key (`.p3d` orders + `LongestIdr`, `TmHelices`, `CoiledCoils`) across a
    /// bounded candidate band (`INV-DSL-MULTIKEY-OVERFLOW-4`, `INV-DSL-P3D-SORT-5`).
    pub(crate) fn hydrate_exact_rank_only_tail_for_band(
        &self,
        chain: super::ast::FilterSortChain,
        start_key_idx: usize,
        candidates: &mut [sort::RankedMultiKeySeqId],
    ) {
        let keys = chain.as_slice();
        if candidates.is_empty() || start_key_idx >= keys.len() {
            return;
        }
        if keys[start_key_idx..].iter().any(|k| k.is_p3d_sort()) {
            let p3d_opt = self.structure_vault();
            let p3d_view_opt = p3d_opt.map(|p| p.index_view());
            let p3d_ctx = p3d_opt.zip(p3d_view_opt.as_ref()).map(|(p3d, p3d_view)| {
                let is_coindexed = self.is_coindexed_p3d();
                let join_idx = if is_coindexed {
                    None
                } else {
                    self.p3d_join_bitmaps()
                };
                sort::P3dSortContext {
                    p3d,
                    p3d_view,
                    join_idx,
                    is_coindexed,
                }
            });
            sort::hydrate_p3d_ranks_for_band(p3d_ctx, chain, start_key_idx, candidates);
        }

        let has_discrete_tail = keys[start_key_idx..]
            .iter()
            .any(|&k| !k.is_p3d_sort() && sort::is_exact_rank_only_key(k));
        if !has_discrete_tail {
            return;
        }
        let reader = self.reader();
        let view = reader.index_view();
        let soa_opt = view.soa_biophys();
        let mut cache = None;
        let mut scratch = Vec::with_capacity(512);
        for cand in candidates.iter_mut() {
            let idx = cand.raw_seq_id as usize;
            for (j, &key) in keys.iter().enumerate().skip(start_key_idx) {
                if key.is_p3d_sort() || !sort::is_exact_rank_only_key(key) {
                    continue;
                }
                let Some((spec, dir)) = sort::OverflowSortSpec::from_filter_sort_order(key) else {
                    continue;
                };
                let Some(ref soa) = soa_opt else {
                    cand.ranks[j] = self.decode_exact_unified_rank_for_spec(
                        cand.raw_seq_id,
                        spec,
                        dir,
                        &mut cache,
                        &mut scratch,
                    );
                    continue;
                };
                let raw_u8 = match spec {
                    sort::OverflowSortSpec::LongestIdr => {
                        soa.column(BiophysicsColumnId::LongestIdr).get(idx).copied()
                    }
                    sort::OverflowSortSpec::TmHelices => soa
                        .column(BiophysicsColumnId::Topology)
                        .get(idx)
                        .map(|&q| unpack_topology_tm(q)),
                    sort::OverflowSortSpec::CoiledCoils => soa
                        .column(BiophysicsColumnId::Topology)
                        .get(idx)
                        .map(|&q| pvault_core::types::unpack_topology_cc(q)),
                    _ => None,
                };
                let Some(val) = raw_u8 else {
                    cand.ranks[j] = u32::MAX;
                    continue;
                };
                if spec.is_raw_u8_sentinel(val) {
                    if let Some(ovf) = soa.overflow()
                        && let Some(exact) =
                            spec.lookup_unified_rank_from_overflow(&ovf, cand.raw_seq_id, dir)
                    {
                        cand.ranks[j] = exact;
                    } else {
                        cand.ranks[j] = self.decode_exact_unified_rank_for_spec(
                            cand.raw_seq_id,
                            spec,
                            dir,
                            &mut cache,
                            &mut scratch,
                        );
                    }
                } else {
                    cand.ranks[j] = spec.lift_base_u8_to_unified_rank(val, dir);
                }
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
        let sort_chain = page.effective_sort_chain();
        let (mut band_cands, rel_start, prefix_len) =
            self.select_multi_key_band_candidates(bitmap, page, take_count, filter_expr)?;
        if !sort_chain.requires_materialized_refinement() || band_cands.is_empty() {
            return Ok(band_cands.into_iter().map(|c| c.raw_seq_id).collect());
        }
        self.hydrate_exact_rank_only_tail_for_band(sort_chain, prefix_len, &mut band_cands);
        let raw_ids: Vec<u32> = band_cands.iter().map(|c| c.raw_seq_id).collect();
        let records = self.materialize_filter_page_for_raw_ids_with_policy(
            &raw_ids,
            page.with_projection(super::ast::FilterRecordProjection::HOT_INDEX_ONLY),
            PageOrderPolicy::PreserveInputOrder,
        );
        let mut paired: Vec<([u32; super::ast::MAX_SORT_CHAIN_KEYS], FilteredSeqRecordDto)> =
            band_cands
                .into_iter()
                .zip(records)
                .map(|(c, r)| (c.ranks, r))
                .collect();
        paired.sort_by(|(ra, a), (rb, b)| {
            compare_ranked_records_fields_only(sort_chain, ra, a, rb, b)
                .then_with(|| a.seq_id.cmp(&b.seq_id))
        });
        Ok(paired
            .into_iter()
            .skip(rel_start)
            .take(take_count)
            .map(|(_, r)| r.seq_id)
            .collect())
    }

    fn select_multi_key_sorted_page_ranked_ids(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        take_count: usize,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<pvault_core::sort::RankedSeqId>> {
        let multi = self.select_multi_key_sorted_page_multi_ranked_ids(
            bitmap,
            page,
            take_count,
            filter_expr,
        )?;
        Ok(multi
            .into_iter()
            .map(|c| pvault_core::sort::RankedSeqId::new(c.ranks[0], c.raw_seq_id))
            .collect())
    }

    fn select_multi_key_sorted_page_multi_ranked_ids(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        take_count: usize,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<Vec<sort::RankedMultiKeySeqId>> {
        let sort_chain = page.effective_sort_chain();
        let window = validate_sort_window(page, &sort_chain.format_wire())?;
        let total = bitmap.len();
        let k = usize::try_from(window.min(total)).unwrap_or(take_count);
        let offset_usize = usize::try_from(page.offset).unwrap_or(0);
        let reader = self.reader();
        let view = reader.index_view();
        let meta_idx = reader.metadata();
        let (stride_first_seq, superblocks) =
            self.resolve_cluster_sort_chain_aux(&view, bitmap, total, sort_chain);
        let p3d_opt = sort_chain
            .has_p3d_sort()
            .then(|| self.structure_vault())
            .flatten();
        let p3d_view_opt = p3d_opt.map(|p| p.index_view());
        let p3d_ctx = p3d_opt.zip(p3d_view_opt.as_ref()).map(|(p3d, p3d_view)| {
            let is_coindexed = self.is_coindexed_p3d();
            let join_idx = if is_coindexed {
                None
            } else {
                self.p3d_join_bitmaps()
            };
            sort::P3dSortContext {
                p3d,
                p3d_view,
                join_idx,
                is_coindexed,
            }
        });
        let ctx = sort::SortIndexCtx {
            view: &view,
            meta_idx,
            stride_first_seq,
            superblocks,
            filter_expr,
            p3d: p3d_ctx,
        };
        let mut selection = sort::select_multi_key_sorted_multi_ranked_page(
            ctx,
            bitmap,
            sort_chain,
            sort::SortPageSlice {
                k,
                offset: offset_usize,
                take_count,
            },
        );
        if selection.needs_legacy_sentinel_hydration {
            self.hydrate_legacy_multi_key_candidates(
                ctx,
                sort_chain,
                selection.prefix_len,
                &mut selection.candidates,
            );
            let end = offset_usize
                .saturating_add(take_count)
                .min(selection.candidates.len());
            if offset_usize >= end {
                return Ok(Vec::new());
            }
            let band_end = if sort_chain.requires_materialized_refinement() {
                let max_ranks = selection.candidates[end - 1].ranks;
                selection
                    .candidates
                    .partition_point(|c| c.ranks <= max_ranks)
            } else {
                end
            };
            return Ok(selection.candidates[offset_usize..band_end].to_vec());
        }
        Ok(selection.candidates)
    }

    fn select_multi_key_band_candidates(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
        take_count: usize,
        filter_expr: Option<&FilterExpr>,
    ) -> anyhow::Result<(Vec<sort::RankedMultiKeySeqId>, usize, usize)> {
        let total = bitmap.len();
        let sort_chain = page.effective_sort_chain();
        let window = validate_sort_window(page, &sort_chain.format_wire())?;
        let k = usize::try_from(window.min(total)).unwrap_or(take_count);
        let offset_usize = usize::try_from(page.offset).unwrap_or(0);
        let reader = self.reader();
        let view = reader.index_view();
        let meta_idx = reader.metadata();
        let (stride_first_seq, superblocks) =
            self.resolve_cluster_sort_chain_aux(&view, bitmap, total, sort_chain);
        let p3d_opt = sort_chain
            .has_p3d_sort()
            .then(|| self.structure_vault())
            .flatten();
        let p3d_view_opt = p3d_opt.map(|p| p.index_view());
        let p3d_ctx = p3d_opt.zip(p3d_view_opt.as_ref()).map(|(p3d, p3d_view)| {
            let is_coindexed = self.is_coindexed_p3d();
            let join_idx = if is_coindexed {
                None
            } else {
                self.p3d_join_bitmaps()
            };
            sort::P3dSortContext {
                p3d,
                p3d_view,
                join_idx,
                is_coindexed,
            }
        });
        let ctx = sort::SortIndexCtx {
            view: &view,
            meta_idx,
            stride_first_seq,
            superblocks,
            filter_expr,
            p3d: p3d_ctx,
        };
        let mut selection = sort::select_multi_key_candidate_band(
            ctx,
            bitmap,
            sort_chain,
            sort::SortPageSlice {
                k,
                offset: offset_usize,
                take_count,
            },
        );
        if selection.needs_legacy_sentinel_hydration {
            self.hydrate_legacy_multi_key_candidates(
                ctx,
                sort_chain,
                selection.prefix_len,
                &mut selection.candidates,
            );
            let end = offset_usize
                .saturating_add(take_count)
                .min(selection.candidates.len());
            if offset_usize >= end {
                return Ok((Vec::new(), 0, selection.prefix_len));
            }
            if !sort_chain.requires_materialized_refinement() {
                return Ok((
                    selection.candidates[offset_usize..end].to_vec(),
                    0,
                    selection.prefix_len,
                ));
            }
            let min_ranks = selection.candidates[offset_usize].ranks;
            let max_ranks = selection.candidates[end - 1].ranks;
            let band_start =
                selection.candidates[..=offset_usize].partition_point(|c| c.ranks < min_ranks);
            let band_end = selection
                .candidates
                .partition_point(|c| c.ranks <= max_ranks);
            let rel_start = offset_usize - band_start;
            return Ok((
                selection.candidates[band_start..band_end].to_vec(),
                rel_start,
                selection.prefix_len,
            ));
        }
        Ok((
            selection.candidates,
            selection.rel_start,
            selection.prefix_len,
        ))
    }

    #[inline]
    fn resolve_cluster_sort_chain_aux(
        &self,
        view: &pvault_storage::format::PinnedIndexView<'_>,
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
    fn resolve_cluster_sort_aux(
        &self,
        view: &pvault_storage::format::PinnedIndexView<'_>,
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
            | FilterSortOrder::CovAsc
            | FilterSortOrder::CentroidLenAsc
            | FilterSortOrder::CentroidLenDesc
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

    pub(crate) fn materialize_filter_page(
        self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
        self.materialize_filter_page_with_expr(bitmap, page, None)
    }

    pub(crate) fn materialize_filter_page_with_expr(
        self,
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
            let (mut band_cands, rel_start, prefix_len) =
                self.select_multi_key_band_candidates(bitmap, page, take_count, filter_expr)?;
            if band_cands.is_empty() {
                return Ok(Vec::new());
            }
            self.hydrate_exact_rank_only_tail_for_band(sort_chain, prefix_len, &mut band_cands);
            let raw_ids: Vec<u32> = band_cands.iter().map(|c| c.raw_seq_id).collect();
            let records = self.materialize_filter_page_for_raw_ids_with_policy(
                &raw_ids,
                page,
                PageOrderPolicy::PreserveInputOrder,
            );
            let mut paired: Vec<([u32; super::ast::MAX_SORT_CHAIN_KEYS], FilteredSeqRecordDto)> =
                band_cands
                    .into_iter()
                    .zip(records)
                    .map(|(c, r)| (c.ranks, r))
                    .collect();
            paired.sort_by(|(ra, a), (rb, b)| {
                compare_ranked_records_fields_only(sort_chain, ra, a, rb, b)
                    .then_with(|| a.seq_id.cmp(&b.seq_id))
            });
            return Ok(paired
                .into_iter()
                .skip(rel_start)
                .take(take_count)
                .map(|(_, r)| r)
                .collect());
        }
        let selected_raw_ids =
            self.select_sorted_page_raw_ids_with_expr(bitmap, page, filter_expr)?;
        let order_policy = if sort_chain.requires_materialized_refinement() {
            PageOrderPolicy::RefineSortChain
        } else {
            PageOrderPolicy::PreserveInputOrder
        };
        Ok(self.materialize_filter_page_for_raw_ids_with_policy(
            &selected_raw_ids,
            page,
            order_policy,
        ))
    }

    /// Materializes sequence records for a pre-selected slice of `selected_raw_ids`,
    /// refining exact `f32` biophysical sort order when required (`INV-FED-SORT-KEY-THEN-MATERIALIZE`).
    #[must_use]
    pub(crate) fn materialize_filter_page_for_raw_ids(
        self,
        selected_raw_ids: &[u32],
        page: FilterPageRequest,
    ) -> Vec<FilteredSeqRecordDto> {
        let sort_chain = page.effective_sort_chain();
        let has_exact_rank_only = sort_chain
            .as_slice()
            .iter()
            .copied()
            .any(sort::is_exact_rank_only_key);
        let order_policy = if !has_exact_rank_only
            && (sort_chain.len() > 1 || sort_chain.requires_materialized_refinement())
        {
            PageOrderPolicy::RefineSortChain
        } else {
            PageOrderPolicy::PreserveInputOrder
        };
        self.materialize_filter_page_for_raw_ids_with_policy(selected_raw_ids, page, order_policy)
    }

    #[must_use]
    pub(crate) fn materialize_filter_page_for_raw_ids_with_policy(
        self,
        selected_raw_ids: &[u32],
        page: FilterPageRequest,
        order_policy: PageOrderPolicy,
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
        if order_policy == PageOrderPolicy::RefineSortChain && records.len() > 1 {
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

    fn fetch_page_record_header(
        meta: &pvault_storage::metadata::MetadataIndex,
        seq_id: SeqId,
        raw_id: u32,
        include_description: bool,
    ) -> (String, String) {
        if include_description {
            meta.get_header(seq_id)
                .unwrap_or_else(|_| (format!("seq_{raw_id}"), String::new()))
        } else {
            let acc = meta
                .get_accession(seq_id)
                .unwrap_or_else(|_| format!("seq_{raw_id}"));
            (acc, String::new())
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
        let soa_opt = view.soa_biophys();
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
        let sp_prov = if reader.has_curated_signal_peptide() {
            SignalPeptideProvenance::Curated
        } else {
            SignalPeptideProvenance::Predicted
        };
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
                let (accession, description) =
                    Self::fetch_page_record_header(meta, seq_id, raw_id, mode.include_description);
                let tax_id = meta.seq_tax_id(seq_id).map(TaxId::get);
                let (family_id, family_name) = reader
                    .family_for_cluster(cluster_id)
                    .map_or((None, None), |(fid, fname)| {
                        (Some(fid.get()), Some(fname.into_owned()))
                    });
                let biophysics = if !mode.need_exact_biophysics
                    && let Some(ref soa) = soa_opt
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
                    dto.with_sp_provenance(sp_prov)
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
                let termini = soa_opt
                    .as_ref()
                    .map_or(pvault_core::types::SequenceTermini::NONE, |soa| {
                        soa.seq_termini(raw_id as usize)
                    });
                let has_3d = self.has_3d_for_seq(seq_id);
                let (cluster_size, centroid_len) = view
                    .cluster_meta(cluster_id)
                    .map_or((1, entry.seq_len), |m| (m.member_count, m.centroid_len));
                let canonical_span =
                    crate::reader::lookup::resolve_seq_canonical_span1(reader, seq_id, &accession);

                records.push(FilteredSeqRecordDto {
                    vault: None,
                    seq_id: raw_id,
                    cluster_id: cluster_id.get(),
                    cluster_size,
                    centroid_len,
                    is_centroid: entry.local_delta_len == 0,
                    accession,
                    description,
                    tax_id,
                    family_id,
                    family_name,
                    seq_len: entry.seq_len,
                    canonical_span,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                    cov_to_centroid: entry.cov_to_centroid,
                    has_3d,
                    termini: super::ast::TerminiFlagsDto::from(termini),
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
            &P3dJoinIndex,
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
                        je.chain_atom_len,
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
            let reader = self.reader();
            let view = reader.index_view();
            let soa_opt = view.soa_biophys();
            hydrate_biophysics_for_vault_seq(
                pvault_core::types::PolypeptideSlice::with_termini(
                    seq_scratch,
                    reader.seq_termini_at(seq_id),
                ),
                soa_opt.as_ref(),
                raw_id as usize,
                reader.has_curated_signal_peptide(),
            )
        } else {
            BiophysicsSummaryDto::default()
        }
    }

    #[inline]
    pub(crate) fn compute_length_bucket_histogram(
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

    pub(crate) fn build_filter_report_from_bitmap(
        self,
        bitmap: RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<MetadataFilterReport> {
        self.build_filter_report_from_bitmap_with_cluster_count(
            bitmap,
            ClusterCountSource::ComputeFromClusterDir,
            page,
        )
    }

    pub(crate) fn build_filter_report_from_bitmap_with_cluster_count(
        self,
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

    pub(crate) fn build_filter_report_from_bitmap_with_cluster_count_and_expr(
        self,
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
            sort: page.effective_sort_chain().primary(),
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

#[inline]
#[must_use]
pub(crate) fn or_branch_sort_key_with_ctx(
    expr: &FilterExpr,
    ctx: &SelectivityContext<'_>,
    order: OrBranchEvalOrder,
) -> (super::ast::EvalCostTier, bool, i32) {
    let pm = est_branch_selectivity_permille_with_ctx(expr, ctx);
    let ordered_pm = match order {
        OrBranchEvalOrder::ComplementBroadestFirst => -i32::from(pm),
        OrBranchEvalOrder::TopKMinBucketTieBreak => i32::from(pm),
    };
    (
        expr.max_cost_tier(),
        expr.contains_prosite_motif(),
        ordered_pm,
    )
}

#[inline]
fn est_biophys_1d_permille(
    metric: BiophysicsMetric,
    np: &NumericPredicate<f32>,
    stats: &pvault_core::column_stats::VaultColumnStats,
) -> u16 {
    let hybrid = np.compile_biophys_hybrid(metric);
    let cp = if hybrid.quantized.is_always_false() {
        &hybrid.possible
    } else {
        &hybrid.quantized
    };
    cp.est_survival_permille(Some(stats))
}

fn est_leaf_predicate_permille(
    expr: &FilterExpr,
    pred: &FieldPredicate,
    ctx: &SelectivityContext<'_>,
) -> u16 {
    if pred.eval_route() == super::ast::PredEvalRoute::Tier0Direct {
        if let Some(adv) = ctx.tier0_advisor {
            return adv
                .estimate_tier0_cardinality(expr)
                .to_survival_permille(adv.universe_seqs);
        }
        return match pred {
            FieldPredicate::SeqId(NumericPredicate::Compare { op: CompOp::Eq, .. })
            | FieldPredicate::Accession(super::ast::StringMatchPredicate::Exact { .. }) => 1,
            FieldPredicate::ClusterId(NumericPredicate::Compare { op: CompOp::Eq, .. })
            | FieldPredicate::FamilyId(NumericPredicate::Compare { op: CompOp::Eq, .. })
            | FieldPredicate::TaxId(NumericPredicate::Compare { op: CompOp::Eq, .. }) => 10,
            _ => 500,
        };
    }

    match pred {
        FieldPredicate::SeqLen(np) | FieldPredicate::CentroidLen(np) => ctx
            .vault_stats
            .estimate_seq_len_pred_survival_permille(|lo, hi| {
                fused::plan::numeric_pred_matches_u16_interval(np, lo, hi)
            }),
        FieldPredicate::ClusterSize(np) => ctx
            .vault_stats
            .estimate_cluster_size_survival_permille(ctx.priors, |lo, hi| {
                fused::plan::numeric_pred_matches_u32_interval(np, lo, hi)
            }),
        FieldPredicate::PctId(np) => ctx
            .vault_stats
            .estimate_pct_id_survival_permille(ctx.priors, |p| {
                pvault_core::types::Percentage::new(p).is_some_and(|pct| np.matches_ord(pct))
            }),
        FieldPredicate::Cov(np) => ctx
            .vault_stats
            .estimate_cov_survival_permille(ctx.priors, |p| {
                pvault_core::types::Percentage::new(p).is_some_and(|pct| np.matches_ord(pct))
            }),
        FieldPredicate::IsCentroid(want) => {
            pvault_core::column_stats::VaultColumnStats::estimate_is_centroid_survival_permille(
                ctx.priors, *want,
            )
        }
        FieldPredicate::HasIntactNTerm(want) => ctx
            .vault_stats
            .estimate_intact_n_term_survival_permille(*want),
        FieldPredicate::HasIntactCTerm(want) => ctx
            .vault_stats
            .estimate_intact_c_term_survival_permille(*want),
        FieldPredicate::Biophysics1d { metric, pred: np } => {
            est_biophys_1d_permille(*metric, np, ctx.vault_stats)
        }
        FieldPredicate::TmHelices(_)
        | FieldPredicate::CoiledCoils(_)
        | FieldPredicate::HasSignalPeptide(_)
        | FieldPredicate::LongestIdr(_) => {
            let plan = fused::plan::FusedAndPlan::from_flat_conjuncts_with_context(
                vec![expr],
                Some(ctx.vault_stats),
                ctx.tier0_advisor,
            );
            plan.est_fused_1d_survival_permille_with_priors(ctx.vault_stats, ctx.priors)
                .unwrap_or(500)
        }
        FieldPredicate::StructureSource { .. }
        | FieldPredicate::StructureLicense { .. }
        | FieldPredicate::StructureCofactor { .. }
        | FieldPredicate::Structure3diMotif { .. }
        | FieldPredicate::Structure3d { .. } => {
            let refs = [pred];
            let split = p3d_bridge::P3dPredicateSplit::from_slice(&refs, ctx.p3d_stats);
            let p3d_est =
                split.estimate_survival(ctx.p3d_stats, ctx.p3d_cofactor_view, ctx.p3d_num_chains);
            if p3d_est.est_total_survival_permille == 0 {
                return 0;
            }
            if let Some(adv) = ctx.tier0_advisor
                && let Some(acc_est) = adv.p3d_acc_matches
                && adv.universe_seqs > 0
            {
                let acc_pm = u64::from(acc_est.to_survival_permille(adv.universe_seqs));
                if acc_pm == 0 {
                    return 0;
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "acc_pm and est_total_survival_permille <= 1000"
                )]
                let seq_pm = ((acc_pm * u64::from(p3d_est.est_total_survival_permille)) / 1000)
                    .max(1) as u16;
                return seq_pm;
            }
            p3d_est.est_total_survival_permille
        }
        FieldPredicate::PrositeMotif { .. }
        | FieldPredicate::TerminalBiophysics(_)
        | FieldPredicate::StructureConstellation { .. } => 250,
        _ => 500,
    }
}

fn est_and_branch_selectivity_permille(
    children: &[FilterExpr],
    ctx: &SelectivityContext<'_>,
) -> u16 {
    let mut flat = Vec::with_capacity(children.len());
    fused::plan::collect_and_conjuncts(children, &mut flat);
    if flat.is_empty() {
        return 1000;
    }
    let plan = fused::plan::FusedAndPlan::from_flat_conjuncts_with_context(
        flat,
        Some(ctx.vault_stats),
        ctx.tier0_advisor,
    );
    if plan.is_contradictory() {
        return 0;
    }
    let mut pm: u64 = 1000;
    for e in &plan.tier0_exprs {
        let c_pm = u64::from(est_branch_selectivity_permille_with_ctx(e, ctx));
        if c_pm == 0 {
            return 0;
        }
        pm = ((pm * c_pm) / 1000).max(1);
    }
    if let Some(pm_1d) =
        plan.est_fused_1d_survival_permille_with_priors(ctx.vault_stats, ctx.priors)
    {
        if pm_1d == 0 {
            return 0;
        }
        pm = ((pm * u64::from(pm_1d)) / 1000).max(1);
    }
    if !plan.p3d_preds.is_empty() {
        let split = p3d_bridge::P3dPredicateSplit::from_slice(&plan.p3d_preds, ctx.p3d_stats);
        let p3d_est =
            split.estimate_survival(ctx.p3d_stats, ctx.p3d_cofactor_view, ctx.p3d_num_chains);
        if p3d_est.est_total_survival_permille == 0 {
            return 0;
        }
        let p3d_seq_pm = if let Some(adv) = ctx.tier0_advisor
            && let Some(acc_est) = adv.p3d_acc_matches
            && adv.universe_seqs > 0
        {
            let acc_pm = u64::from(acc_est.to_survival_permille(adv.universe_seqs));
            if acc_pm == 0 {
                return 0;
            }
            ((acc_pm * u64::from(p3d_est.est_total_survival_permille)) / 1000).max(1)
        } else {
            u64::from(p3d_est.est_total_survival_permille)
        };
        pm = ((pm * p3d_seq_pm) / 1000).max(1);
    }
    for e in plan
        .deferred_post_1d_exprs
        .iter()
        .chain(plan.deferred_cold_desc_exprs.iter())
        .chain(plan.tier1_other_exprs.iter())
        .chain(plan.tier2_other_exprs.iter())
        .chain(plan.tier3b_other_exprs.iter())
        .chain(plan.tier3a_other_exprs.iter())
    {
        let c_pm = u64::from(est_branch_selectivity_permille_with_ctx(e, ctx));
        if c_pm == 0 {
            return 0;
        }
        pm = ((pm * c_pm) / 1000).max(1);
    }
    let extra_3a = plan.exact_motif_preds.len()
        + plan.terminal_biophys_preds.len()
        + plan.constellation_preds.len();
    for _ in 0..extra_3a {
        pm = (pm / 2).max(1);
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "pm is bounded within 1..=1000"
    )]
    let out = pm as u16;
    out
}

#[must_use]
pub(crate) fn est_branch_selectivity_permille_with_ctx(
    expr: &FilterExpr,
    ctx: &SelectivityContext<'_>,
) -> u16 {
    match expr {
        FilterExpr::Empty => 0,
        FilterExpr::All => 1000,
        FilterExpr::Bitmap(_) => ctx.tier0_advisor.map_or(500, |adv| {
            adv.estimate_tier0_cardinality(expr)
                .to_survival_permille(adv.universe_seqs)
        }),
        FilterExpr::Handle(_) => 250,
        FilterExpr::Pred(pred) => est_leaf_predicate_permille(expr, pred, ctx),
        FilterExpr::Not(inner) => {
            let inner_pm = est_branch_selectivity_permille_with_ctx(inner, ctx);
            if matches!(inner.as_ref(), FilterExpr::All) {
                0
            } else {
                1000u16.saturating_sub(inner_pm).max(1)
            }
        }
        FilterExpr::ClustersOf(inner) => {
            let inner_pm = est_branch_selectivity_permille_with_ctx(inner, ctx);
            if inner_pm == 0 {
                return 0;
            }
            let mult = if ctx.priors.num_seqs == 0 {
                4
            } else {
                ctx.priors
                    .num_seqs
                    .div_ceil(ctx.priors.num_clusters.max(1))
                    .max(1)
            };
            u16::try_from(u64::from(inner_pm).saturating_mul(mult).clamp(1, 1000)).unwrap_or(1000)
        }
        FilterExpr::Chain(inner) | FilterExpr::Protein(inner) => {
            est_branch_selectivity_permille_with_ctx(inner, ctx).clamp(1, 1000)
        }
        FilterExpr::Or(children) => {
            if children.is_empty() {
                return 0;
            }
            let mut fail_prob = 1.0_f64;
            let mut any_non_zero = false;
            for c in children {
                let pm = est_branch_selectivity_permille_with_ctx(c, ctx);
                if pm > 0 {
                    any_non_zero = true;
                }
                fail_prob *= 1.0 - (f64::from(pm) / 1000.0);
            }
            if !any_non_zero {
                return 0;
            }
            let scaled = ((1.0 - fail_prob) * 1000.0).round().clamp(1.0, 1000.0);
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "scaled is clamped to [1.0, 1000.0]"
            )]
            let out = scaled as u16;
            out
        }
        FilterExpr::And(children) => est_and_branch_selectivity_permille(children, ctx),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::ast::MetadataFilterSpec;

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
