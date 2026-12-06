//! Specialized `PVAULT30` planar, `PVOVF1` overflow-first, `.p3d` structural, stratum-narrowed,
//! cluster-interval, and 256-bucket L1 histogram top-$K$ sequence page selection kernels
//! (`pvault_query::dsl::eval::sort`).
//!
//! Enforces:
//! - `INV-SORT-ORDER-1`..`15`, `INV-DSL-OVERFLOW-EXACT-2`, `INV-DSL-OVERFLOW-LEGACY-CONTINUITY-3`,
//!   `INV-DSL-MULTIKEY-OVERFLOW-4`, `INV-DSL-P3D-SORT-5`, and `INV-FED-MULTIKEY-EXACT-6`.

mod cluster_rank;
pub(crate) mod exact_tie_band;
mod multi_key;
mod p3d_sort;
mod planar_u8;
mod seq_len_mw;

#[cfg(test)]
mod tests;

pub(crate) use exact_tie_band::select_exact_tie_band_multi_env;
pub(in crate::dsl::eval) use multi_key::{
    restore_legacy_masked_secondary_ranks, select_multi_key_candidate_band,
    select_multi_key_sorted_multi_ranked_page,
};
pub(in crate::dsl::eval) use p3d_sort::{P3dSortContext, P3dSortOrder};
pub(crate) use planar_u8::exact_residue_pct_bp;
pub(in crate::dsl::eval) use planar_u8::{
    BiophysicsOverflowSort, LEGACY_SENTINEL_REFINE_CAP, LegacySentinelScope, OrPlanarPushdownSpec,
    OverflowSortDispatch, OverflowSortSpec, TopologyOverflowSort, biased_charge_x10,
    collect_legacy_sentinel_ids, min_possible_unified_rank,
    push_planar_biophys_bitmap_into_u64_selector,
};
pub(crate) use seq_len_mw::{
    PVOVF1_NON_OVERFLOW_MAX_MW_DA, pvovf1_mw_exact_margin_da, resolve_mw_sound_interval_for_seq,
};

use pvault_core::biophysics::{BiophysicsMetric, CompiledBiophysPredicate, SoaBiophysView};
use pvault_core::sort::{RankedSeqId, TopKHist256, TopKU64Selector};
use pvault_core::types::BiophysicsColumnId;
use pvault_storage::format::PinnedIndexView;
use pvault_storage::metadata::MetadataIndex;
use pvault_storage::reader::ClusterSuperblockSummary;
use roaring::RoaringBitmap;

use self::cluster_rank::{
    collect_cluster_size_asc_selector, collect_cluster_size_desc_selector,
    collect_pct_id_or_cov_hist, member_similarity_for_sort,
};
use self::p3d_sort::select_p3d_sorted_ranked_page;
use self::planar_u8::{
    collect_planar_biophys_u8_hist, collect_pvovf1_overflow_selector,
    collect_residue_pct_bp_selector, collect_topology_component_u8_hist, topology_field_for_sort,
};
use self::seq_len_mw::{collect_mw_selector, collect_seq_len_selector};
use super::super::ast::{
    FieldPredicate, FilterExpr, FilterFloatPrecision, FilterSortOrder, MAX_SORT_CHAIN_KEYS,
};

/// Cohesive 20-byte multi-key ranked sequence candidate pairing up to `MAX_SORT_CHAIN_KEYS`
/// vault-independent 32-bit sort ranks with `raw_seq_id` (`INV-FED-MULTIKEY-EXACT-6`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct RankedMultiKeySeqId {
    pub(crate) ranks: [u32; MAX_SORT_CHAIN_KEYS],
    pub(crate) raw_seq_id: u32,
}

impl RankedMultiKeySeqId {
    #[inline]
    #[must_use]
    pub(crate) const fn from_single(ranked: RankedSeqId) -> Self {
        Self {
            ranks: [ranked.primary_rank, 0, 0, 0],
            raw_seq_id: ranked.raw_seq_id,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn new(ranks: [u32; MAX_SORT_CHAIN_KEYS], raw_seq_id: u32) -> Self {
        Self { ranks, raw_seq_id }
    }
}

mod private {
    pub(in crate::dsl::eval) trait Sealed {}
    impl Sealed for super::RawSeqIds {}
    impl Sealed for super::RankedSeqIds {}
}

/// Zero-sized marker selecting raw `Vec<u32>` sequence ID output (`select_sorted_page_raw_ids_*`).
pub(in crate::dsl::eval) struct RawSeqIds;

/// Zero-sized marker selecting `Vec<RankedSeqId>` output (`select_sorted_page_ranked_ids_*`).
pub(in crate::dsl::eval) struct RankedSeqIds;

/// Zero-cost static monomorphization target unifying raw vs. ranked top-$K$ page extraction.
pub(in crate::dsl::eval) trait TopKPageOutput: private::Sealed {
    type Output: Default;
    const IS_RANKED: bool;

    fn finish_hist256(hist: TopKHist256, slice: SortPageSlice) -> Self::Output;
    fn finish_u64_selector(sel: TopKU64Selector, slice: SortPageSlice) -> Self::Output;
    fn finish_ranked_vec(ranked: Vec<RankedSeqId>) -> Self::Output;
    fn finish_missing_soa_fallback(
        view: &PinnedIndexView<'_>,
        bitmap: &RoaringBitmap,
        slice: SortPageSlice,
    ) -> Self::Output;
}

impl TopKPageOutput for RawSeqIds {
    type Output = Vec<u32>;
    const IS_RANKED: bool = false;

    #[inline]
    fn finish_hist256(hist: TopKHist256, slice: SortPageSlice) -> Vec<u32> {
        hist.into_page(slice.offset, slice.take_count)
    }

    #[inline]
    fn finish_u64_selector(sel: TopKU64Selector, slice: SortPageSlice) -> Vec<u32> {
        sel.into_page(slice.offset, slice.take_count)
    }

    #[inline]
    fn finish_ranked_vec(ranked: Vec<RankedSeqId>) -> Vec<u32> {
        ranked.into_iter().map(|r| r.raw_seq_id).collect()
    }

    #[inline]
    fn finish_missing_soa_fallback(
        view: &PinnedIndexView<'_>,
        bitmap: &RoaringBitmap,
        slice: SortPageSlice,
    ) -> Vec<u32> {
        let num_seqs = view.header().num_seqs;
        bitmap
            .iter()
            .take_while(|&raw_id| u64::from(raw_id) < num_seqs)
            .skip(slice.offset)
            .take(slice.take_count)
            .collect()
    }
}

impl TopKPageOutput for RankedSeqIds {
    type Output = Vec<RankedSeqId>;
    const IS_RANKED: bool = true;

    #[inline]
    fn finish_hist256(hist: TopKHist256, slice: SortPageSlice) -> Vec<RankedSeqId> {
        hist.into_ranked_page(slice.offset, slice.take_count)
    }

    #[inline]
    fn finish_u64_selector(sel: TopKU64Selector, slice: SortPageSlice) -> Vec<RankedSeqId> {
        sel.into_ranked_page(slice.offset, slice.take_count)
    }

    #[inline]
    fn finish_ranked_vec(ranked: Vec<RankedSeqId>) -> Vec<RankedSeqId> {
        ranked
    }

    #[inline]
    fn finish_missing_soa_fallback(
        view: &PinnedIndexView<'_>,
        bitmap: &RoaringBitmap,
        slice: SortPageSlice,
    ) -> Vec<RankedSeqId> {
        let num_seqs = view.header().num_seqs;
        bitmap
            .iter()
            .take_while(|&raw_id| u64::from(raw_id) < num_seqs)
            .skip(slice.offset)
            .take(slice.take_count)
            .map(|raw_seq_id| RankedSeqId {
                primary_rank: u32::MAX,
                raw_seq_id,
            })
            .collect()
    }
}

/// Result of single-key non-ordinal top-$K$ selection, signalling Step-2 exact sentinel decode
/// strictly when a pre-`PVOVF1` legacy vault hits a capped saturation sentinel bucket
/// (`INV-DSL-OVERFLOW-LEGACY-CONTINUITY-3`).
pub(super) enum SingleKeySortOutcome<T> {
    Done(T),
    NeedsLegacySentinelRefine {
        non_sentinel_ranked: Vec<RankedSeqId>,
        spec: OverflowSortSpec,
        dir: SortDirection,
        sentinel_scope: LegacySentinelScope,
    },
}

/// Bounded top-$K$ pagination window parameters (`k = offset + take_count`).
#[derive(Copy, Clone, Debug)]
pub(super) struct SortPageSlice {
    pub k: usize,
    pub offset: usize,
    pub take_count: usize,
}

/// Canonical sort direction for 1D and cluster top-$K$ selection kernels.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SortDirection {
    Asc = 0,
    Desc = 1,
}

impl SortDirection {
    #[inline]
    #[must_use]
    pub(crate) const fn is_desc(self) -> bool {
        matches!(self, Self::Desc)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn to_u8_bucket(self, val: u8) -> u8 {
        match self {
            Self::Asc => val,
            Self::Desc => !val,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn to_u16_primary(self, val: u16) -> u32 {
        match self {
            Self::Asc => u32::from(val),
            Self::Desc => u32::from(!val),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn to_u32_primary(self, val: u32) -> u32 {
        match self {
            Self::Asc => val,
            Self::Desc => !val,
        }
    }
}

/// Tightest provable raw `u8` domain bounds `[min_raw_u8, max_raw_u8]` for a `1 B/seq`
/// [`BiophysicsColumnId`] over a filtered candidate bitmap (`INV-SORT-DOMAIN-SATURATION`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct SortDomainBounds {
    pub(crate) min_raw_u8: u8,
    pub(crate) max_raw_u8: u8,
}

impl SortDomainBounds {
    /// Returns the physical column domain `[dom_lo, dom_hi]` tightened by any top-level
    /// conjunctive [`FieldPredicate::Biophysics1d`] predicates on `col_id` in `expr`.
    ///
    /// Under [`FilterFloatPrecision::Quantized`], uses `hybrid.quantized_with_sentinels` so
    /// `PVOVF1` saturation sentinels on `charge`/`a280` are never excluded from saturation bounds
    /// (`INV-DSL-FLOAT-PRECISION-1`). Under [`FilterFloatPrecision::Exact`] (and always for
    /// RAM-exact `CysPct`/`ProPct`), uses `hybrid.possible`.
    #[inline]
    #[must_use]
    pub(crate) fn for_expr(
        expr: Option<&FilterExpr>,
        col_id: BiophysicsColumnId,
        float_precision: FilterFloatPrecision,
    ) -> Self {
        let (dom_lo, dom_hi) = col_id.physical_raw_u8_domain();
        let mut bounds = Self {
            min_raw_u8: dom_lo,
            max_raw_u8: dom_hi,
        };
        if let Some(e) = expr {
            bounds.tighten_from_conjunct(e, col_id, float_precision);
        }
        bounds
    }

    fn tighten_from_conjunct(
        &mut self,
        expr: &FilterExpr,
        target_col: BiophysicsColumnId,
        float_precision: FilterFloatPrecision,
    ) {
        match expr {
            FilterExpr::And(children) => {
                for child in children {
                    self.tighten_from_conjunct(child, target_col, float_precision);
                }
            }
            FilterExpr::Abs(abs) => {
                let lowered = crate::dsl::optimizer::abs::lower_abs_predicate(
                    abs,
                    crate::dsl::optimizer::OptimizerUniverseScope::VaultSeq,
                );
                self.tighten_from_conjunct(&lowered, target_col, float_precision);
            }
            FilterExpr::Pred(FieldPredicate::Biophysics1d { metric, pred }) => {
                if CompiledBiophysPredicate::u8_column_id(*metric) == target_col {
                    let hybrid = pred.compile_biophys_hybrid(*metric);
                    let compiled = if float_precision.is_exact()
                        || matches!(metric, BiophysicsMetric::CysPct | BiophysicsMetric::ProPct)
                    {
                        hybrid.possible
                    } else {
                        hybrid.quantized_with_sentinels
                    };
                    if let Some((_, lo, hi)) = compiled.u8_active_bin_bounds() {
                        self.min_raw_u8 = self.min_raw_u8.max(lo);
                        self.max_raw_u8 = self.max_raw_u8.min(hi);
                    }
                }
            }
            FilterExpr::Pred(FieldPredicate::LongestIdr(np))
                if target_col == BiophysicsColumnId::LongestIdr =>
            {
                let mut mask = [0u64; 4];
                for k in 0..=254u8 {
                    if np.matches_ord(u16::from(k)) {
                        mask[(k >> 6) as usize] |= 1u64 << (k & 63);
                    }
                }
                if (255..=65535u16).any(|k| np.matches_ord(k)) {
                    mask[3] |= 1u64 << 63;
                }
                if let Some((_, lo, hi)) =
                    CompiledBiophysPredicate::from_longest_idr_mask(mask).u8_active_bin_bounds()
                {
                    self.min_raw_u8 = self.min_raw_u8.max(lo);
                    self.max_raw_u8 = self.max_raw_u8.min(hi);
                }
            }
            _ => {}
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn min_possible_bucket(self, dir: SortDirection) -> u8 {
        if self.min_raw_u8 > self.max_raw_u8 {
            return 0;
        }
        match dir {
            SortDirection::Asc => self.min_raw_u8,
            SortDirection::Desc => !self.max_raw_u8,
        }
    }
}

#[inline]
pub(crate) const fn biophys_column_for_sort(
    sort: FilterSortOrder,
) -> Option<(BiophysicsColumnId, SortDirection)> {
    match sort {
        FilterSortOrder::GravyAsc => Some((BiophysicsColumnId::Gravy, SortDirection::Asc)),
        FilterSortOrder::GravyDesc => Some((BiophysicsColumnId::Gravy, SortDirection::Desc)),
        FilterSortOrder::PiAsc => Some((BiophysicsColumnId::IsoelectricPoint, SortDirection::Asc)),
        FilterSortOrder::PiDesc => {
            Some((BiophysicsColumnId::IsoelectricPoint, SortDirection::Desc))
        }
        FilterSortOrder::ChargeAsc => Some((BiophysicsColumnId::NetChargePh74, SortDirection::Asc)),
        FilterSortOrder::ChargeDesc => {
            Some((BiophysicsColumnId::NetChargePh74, SortDirection::Desc))
        }
        FilterSortOrder::AliphaticIndexAsc => {
            Some((BiophysicsColumnId::AliphaticIndex, SortDirection::Asc))
        }
        FilterSortOrder::AliphaticIndexDesc => {
            Some((BiophysicsColumnId::AliphaticIndex, SortDirection::Desc))
        }
        FilterSortOrder::SeqEntropyAsc => {
            Some((BiophysicsColumnId::ShannonEntropyBits, SortDirection::Asc))
        }
        FilterSortOrder::SeqEntropyDesc => {
            Some((BiophysicsColumnId::ShannonEntropyBits, SortDirection::Desc))
        }
        FilterSortOrder::CysCountAsc => Some((BiophysicsColumnId::CysCount, SortDirection::Asc)),
        FilterSortOrder::CysCountDesc => Some((BiophysicsColumnId::CysCount, SortDirection::Desc)),
        FilterSortOrder::CysPctAsc => Some((BiophysicsColumnId::CysPct, SortDirection::Asc)),
        FilterSortOrder::CysPctDesc => Some((BiophysicsColumnId::CysPct, SortDirection::Desc)),
        FilterSortOrder::AromaticPctAsc => {
            Some((BiophysicsColumnId::AromaticPct, SortDirection::Asc))
        }
        FilterSortOrder::AromaticPctDesc => {
            Some((BiophysicsColumnId::AromaticPct, SortDirection::Desc))
        }
        FilterSortOrder::FcrAsc => Some((
            BiophysicsColumnId::FractionChargedResidues,
            SortDirection::Asc,
        )),
        FilterSortOrder::FcrDesc => Some((
            BiophysicsColumnId::FractionChargedResidues,
            SortDirection::Desc,
        )),
        FilterSortOrder::A280Desc => {
            Some((BiophysicsColumnId::Uv280Extinction, SortDirection::Desc))
        }
        FilterSortOrder::A280Asc => Some((BiophysicsColumnId::Uv280Extinction, SortDirection::Asc)),
        FilterSortOrder::LongestIdrAsc => {
            Some((BiophysicsColumnId::LongestIdr, SortDirection::Asc))
        }
        FilterSortOrder::LongestIdrDesc => {
            Some((BiophysicsColumnId::LongestIdr, SortDirection::Desc))
        }
        _ => None,
    }
}

/// Cohesive index context for non-ordinal top-$K$ sort evaluation (`INV-SORT-ORDER-1`..`15`, `INV-DSL-P3D-SORT-5`).
#[derive(Copy, Clone)]
pub(super) struct SortIndexCtx<'a> {
    pub(super) view: &'a PinnedIndexView<'a>,
    pub(super) meta_idx: &'a MetadataIndex,
    pub(super) stride_first_seq: &'a [u32],
    pub(super) superblocks: &'a [ClusterSuperblockSummary],
    pub(super) filter_expr: Option<&'a FilterExpr>,
    pub(super) p3d: Option<P3dSortContext<'a>>,
    pub(super) float_precision: FilterFloatPrecision,
}

#[inline]
fn select_soa_hist256_output<O: TopKPageOutput>(
    view: &PinnedIndexView<'_>,
    bitmap: &RoaringBitmap,
    slice: SortPageSlice,
    collect: impl FnOnce(&SoaBiophysView<'_>) -> TopKHist256,
) -> O::Output {
    let Some(soa) = view.soa_biophys() else {
        return O::finish_missing_soa_fallback(view, bitmap, slice);
    };
    O::finish_hist256(collect(&soa), slice)
}

fn evaluate_legacy_capped_hist<O: TopKPageOutput>(
    hist: TopKHist256,
    spec: OverflowSortSpec,
    dir: SortDirection,
    slice: SortPageSlice,
) -> SingleKeySortOutcome<O::Output> {
    let full_top_k = hist.into_ranked_page(0, slice.k);
    let mut sentinel_count = 0usize;
    let mut has_head_sentinel = false;
    let mut has_tail_sentinel = false;
    let mut sentinel_overlaps_window = false;
    let end = slice.offset.saturating_add(slice.take_count);

    for (pos, r) in full_top_k.iter().enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TopKHist256::into_ranked_page always emits primary_rank in 0..=255"
        )]
        let bucket = r.primary_rank as u8;
        let is_head = spec.is_head_bucket_sentinel(bucket, dir);
        let is_tail = !is_head && spec.is_tail_bucket_sentinel(bucket, dir);
        if is_head || is_tail {
            sentinel_count += 1;
            has_head_sentinel |= is_head;
            has_tail_sentinel |= is_tail;
            if pos >= slice.offset && pos < end {
                sentinel_overlaps_window = true;
            }
        }
    }

    let last_is_sentinel = full_top_k.len() >= slice.k
        && full_top_k.last().is_some_and(|r| {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "TopKHist256::into_ranked_page always emits primary_rank in 0..=255"
            )]
            let bucket = r.primary_rank as u8;
            spec.is_bucket_sentinel(bucket, dir)
        });

    let needs_refine = if O::IS_RANKED {
        sentinel_count >= 1
    } else {
        sentinel_overlaps_window && (sentinel_count > 1 || last_is_sentinel)
    };

    if needs_refine {
        let sentinel_scope = match (has_head_sentinel, has_tail_sentinel) {
            (true, true) => LegacySentinelScope::Both,
            (false, true) => LegacySentinelScope::TailOnly,
            (_, false) => LegacySentinelScope::HeadOnly,
        };
        let non_sentinel_ranked: Vec<RankedSeqId> = full_top_k
            .into_iter()
            .filter_map(|r| {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "TopKHist256::into_ranked_page always emits primary_rank in 0..=255"
                )]
                let bucket = r.primary_rank as u8;
                (!spec.is_bucket_sentinel(bucket, dir)).then(|| {
                    RankedSeqId::new(
                        spec.lift_hist_bucket_to_unified_rank(bucket, dir),
                        r.raw_seq_id,
                    )
                })
            })
            .collect();
        return SingleKeySortOutcome::NeedsLegacySentinelRefine {
            non_sentinel_ranked,
            spec,
            dir,
            sentinel_scope,
        };
    }

    let page_end = end.min(full_top_k.len());
    if slice.offset >= page_end {
        return SingleKeySortOutcome::Done(O::Output::default());
    }
    let lifted: Vec<RankedSeqId> = full_top_k[slice.offset..page_end]
        .iter()
        .map(|&r| {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "TopKHist256::into_ranked_page always emits primary_rank in 0..=255"
            )]
            let bucket = r.primary_rank as u8;
            RankedSeqId::new(
                spec.lift_hist_bucket_to_unified_rank(bucket, dir),
                r.raw_seq_id,
            )
        })
        .collect();
    SingleKeySortOutcome::Done(O::finish_ranked_vec(lifted))
}

fn select_overflow_backed_single_key<O: TopKPageOutput>(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    sort: FilterSortOrder,
    spec: OverflowSortSpec,
    dir: SortDirection,
    slice: SortPageSlice,
) -> SingleKeySortOutcome<O::Output> {
    let SortIndexCtx {
        view,
        filter_expr,
        float_precision,
        ..
    } = ctx;
    let Some(soa) = view.soa_biophys() else {
        return SingleKeySortOutcome::Done(O::finish_missing_soa_fallback(view, bitmap, slice));
    };
    if spec.is_residue_pct() {
        let (sel, hit_legacy_sentinel) =
            collect_residue_pct_bp_selector(view, &soa, bitmap, spec, dir, slice.k);
        if hit_legacy_sentinel {
            return SingleKeySortOutcome::NeedsLegacySentinelRefine {
                non_sentinel_ranked: sel.into_ranked_page(0, slice.k),
                spec,
                dir,
                sentinel_scope: LegacySentinelScope::Both,
            };
        }
        return SingleKeySortOutcome::Done(O::finish_u64_selector(sel, slice));
    }
    let bounds = biophys_column_for_sort(sort).map_or(
        SortDomainBounds {
            min_raw_u8: 0,
            max_raw_u8: u8::MAX,
        },
        |(col_id, _)| SortDomainBounds::for_expr(filter_expr, col_id, float_precision),
    );
    if let Some(ovf) = soa.overflow() {
        let sel = collect_pvovf1_overflow_selector(&soa, &ovf, bitmap, spec, dir, bounds, slice.k);
        return SingleKeySortOutcome::Done(O::finish_u64_selector(sel, slice));
    }
    let hist = if let Some((col_id, _)) = biophys_column_for_sort(sort) {
        collect_planar_biophys_u8_hist(&soa, bitmap, col_id, dir, bounds, slice.k)
    } else if let Some((field, _)) = topology_field_for_sort(sort) {
        collect_topology_component_u8_hist(&soa, bitmap, field, dir, slice.k)
    } else {
        return SingleKeySortOutcome::Done(O::Output::default());
    };
    evaluate_legacy_capped_hist::<O>(hist, spec, dir, slice)
}

fn select_seq_cluster_or_mw_output<O: TopKPageOutput>(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    sort: FilterSortOrder,
    slice: SortPageSlice,
) -> O::Output {
    let SortIndexCtx {
        view,
        meta_idx,
        stride_first_seq,
        superblocks,
        ..
    } = ctx;
    match sort {
        FilterSortOrder::SeqLenAsc => O::finish_u64_selector(
            collect_seq_len_selector(view, meta_idx, bitmap, SortDirection::Asc, slice.k),
            slice,
        ),
        FilterSortOrder::SeqLenDesc => O::finish_u64_selector(
            collect_seq_len_selector(view, meta_idx, bitmap, SortDirection::Desc, slice.k),
            slice,
        ),
        FilterSortOrder::CentroidLenAsc => O::finish_u64_selector(
            cluster_rank::collect_centroid_len_selector(
                view,
                stride_first_seq,
                bitmap,
                SortDirection::Asc,
                slice.k,
            ),
            slice,
        ),
        FilterSortOrder::CentroidLenDesc => O::finish_u64_selector(
            cluster_rank::collect_centroid_len_selector(
                view,
                stride_first_seq,
                bitmap,
                SortDirection::Desc,
                slice.k,
            ),
            slice,
        ),
        FilterSortOrder::ClusterSizeDesc => O::finish_u64_selector(
            collect_cluster_size_desc_selector(
                view,
                stride_first_seq,
                superblocks,
                bitmap,
                slice.k,
            ),
            slice,
        ),
        FilterSortOrder::ClusterSizeAsc => O::finish_u64_selector(
            collect_cluster_size_asc_selector(view, stride_first_seq, bitmap, slice.k),
            slice,
        ),
        FilterSortOrder::MwAsc => O::finish_u64_selector(
            collect_mw_selector(
                view,
                meta_idx,
                stride_first_seq,
                bitmap,
                SortDirection::Asc,
                slice.k,
            ),
            slice,
        ),
        FilterSortOrder::MwDesc => O::finish_u64_selector(
            collect_mw_selector(
                view,
                meta_idx,
                stride_first_seq,
                bitmap,
                SortDirection::Desc,
                slice.k,
            ),
            slice,
        ),
        _ => O::Output::default(),
    }
}

/// Executes top-$K$ selection (`Vec<u32>` or `Vec<RankedSeqId>`) for all 42 non-ordinal
/// [`FilterSortOrder`] variants (including `PVOVF1` overflow-first and all 5 `.p3d` orders).
pub(super) fn select_non_ordinal_sorted_output<O: TopKPageOutput>(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    sort: FilterSortOrder,
    slice: SortPageSlice,
) -> SingleKeySortOutcome<O::Output> {
    if slice.k == 0 || slice.take_count == 0 || bitmap.is_empty() {
        return SingleKeySortOutcome::Done(O::Output::default());
    }
    if let Some(p3d_ord) = P3dSortOrder::from_filter_sort_order(sort) {
        return SingleKeySortOutcome::Done(O::finish_ranked_vec(select_p3d_sorted_ranked_page(
            ctx.p3d, bitmap, p3d_ord, slice,
        )));
    }
    let SortIndexCtx {
        view,
        stride_first_seq,
        filter_expr,
        float_precision,
        ..
    } = ctx;
    if let Some((spec, dir)) = OverflowSortSpec::from_filter_sort_order(sort) {
        return select_overflow_backed_single_key::<O>(ctx, bitmap, sort, spec, dir, slice);
    }
    if let Some((col_id, dir)) = biophys_column_for_sort(sort) {
        let bounds = SortDomainBounds::for_expr(filter_expr, col_id, float_precision);
        return SingleKeySortOutcome::Done(select_soa_hist256_output::<O>(
            view,
            bitmap,
            slice,
            |soa| collect_planar_biophys_u8_hist(soa, bitmap, col_id, dir, bounds, slice.k),
        ));
    }
    if let Some((field, dir)) = member_similarity_for_sort(sort) {
        return SingleKeySortOutcome::Done(O::finish_hist256(
            collect_pct_id_or_cov_hist(view, stride_first_seq, bitmap, field, dir, slice.k),
            slice,
        ));
    }
    SingleKeySortOutcome::Done(select_seq_cluster_or_mw_output::<O>(
        ctx, bitmap, sort, slice,
    ))
}

/// Span-density-aware traversal strategy for a `RoaringBitmap` clamped to `0..upper_bound`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BitmapScanStrategy {
    SingleContiguousRange {
        start_id: u32,
        range: std::ops::Range<usize>,
    },
    ContiguousRuns,
    SparseElements,
}

#[inline]
pub(super) fn classify_bitmap_scan(
    bitmap: &RoaringBitmap,
    upper_bound: usize,
) -> BitmapScanStrategy {
    let Some(min) = bitmap.min() else {
        return BitmapScanStrategy::SingleContiguousRange {
            start_id: 0,
            range: 0..0,
        };
    };
    let Some(max) = bitmap.max() else {
        return BitmapScanStrategy::SingleContiguousRange {
            start_id: 0,
            range: 0..0,
        };
    };
    let len = bitmap.len();
    let span = u64::from(max - min) + 1;
    if span == len {
        let start = (min as usize).min(upper_bound);
        let end = (max as usize).saturating_add(1).min(upper_bound);
        BitmapScanStrategy::SingleContiguousRange {
            start_id: min,
            range: start..end,
        }
    } else if len.saturating_mul(16) >= span {
        BitmapScanStrategy::ContiguousRuns
    } else if len.saturating_mul(256) >= span && len >= 64 {
        let mut it = bitmap.iter();
        let mut sampled_runs = 0u64;
        let mut sampled_elems = 0u64;
        while sampled_runs < 8 {
            let Some(r) = it.next_range() else {
                break;
            };
            sampled_runs += 1;
            sampled_elems += u64::from(*r.end() - *r.start()) + 1;
        }
        if sampled_runs > 0 && sampled_elems >= sampled_runs * 4 {
            BitmapScanStrategy::ContiguousRuns
        } else {
            BitmapScanStrategy::SparseElements
        }
    } else {
        BitmapScanStrategy::SparseElements
    }
}

/// Heuristic gate for Section 4 `LengthBucket` stratum narrowing (`INV-SORT-STRATA-DENSITY-7`).
#[inline]
pub(super) fn should_use_length_strata(
    bitmap: &RoaringBitmap,
    total_seqs: usize,
    is_contiguous: bool,
) -> bool {
    if is_contiguous || total_seqs <= 4_194_304 {
        return false;
    }
    usize::try_from(bitmap.len()).unwrap_or(usize::MAX) >= total_seqs / 64
}

/// Clamps an inclusive contiguous sequence-ID run from [`roaring::bitmap::Iter::next_range`]
/// to `upper_bound`.
#[inline]
pub(super) fn clamp_inclusive_run(
    range_inc: std::ops::RangeInclusive<u32>,
    upper_bound: usize,
) -> Option<(u32, std::ops::Range<usize>)> {
    let start_id = *range_inc.start();
    let start = start_id as usize;
    if start >= upper_bound {
        return None;
    }
    let end = (*range_inc.end() as usize)
        .saturating_add(1)
        .min(upper_bound);
    Some((start_id, start..end))
}
