//! Specialized `PVAULT30` planar, stratum-narrowed, cluster-interval, and 256-bucket L1 histogram
//! top-$K$ sequence page selection kernels (`pvault_query::dsl::eval::sort`).
//!
//! Enforces:
//! - `INV-SORT-ORDER-1`: Total order and bitwise `(primary_key(raw_id), raw_id ASC)` tie-break parity.
//! - `INV-SORT-PLANAR-2`: Single-column `1 B/seq` `SoaBiophysView` & `2 B/seq` `seq_lens` dispatch (zero dead gather).
//! - `INV-SORT-HIST256-3`: 256-bucket L1 counting ratchet & $O(K)$ mathematical early exit for `u8` sort keys.
//! - `INV-SORT-STRATA-4`: Section 4 `LengthBucket` stratum narrowing for `SeqLenAsc` / `SeqLenDesc`.
//! - `INV-SORT-CLUSTER-5`: Range A / Range B singleton fast paths for `ClusterSize` & `PctId` / `Cov`.
//! - `INV-SORT-CONTIGUOUS-SLICE-6`: Contiguous run slice scanning for dense bitmaps.
//! - `INV-SORT-STRATA-DENSITY-7`: Vault-relative candidate density gate for Section 4 `LengthBucket` strata.
//! - `INV-SORT-MW-STRATA-8`: Section 4 `LengthBucket` stratum pruning & integer `seq_len` pre-gate for `MwAsc` / `MwDesc`.
//! - `INV-SORT-ADAPTIVE-ITER-9`: Span-density-aware `BitmapScanStrategy` dispatch (`SingleContiguousRange`, `ContiguousRuns`, `SparseElements`).
//! - `INV-SORT-SIMD-CUTOFF-10`: 64-byte SIMD cutoff skipping in `push_planar_biophys_slice`.
//! - `INV-SORT-CLUSTER-GALLOP-11`: Exponential galloping cluster lookup in `resolve_multi_cluster_from` and `>=` tie-cutoff cluster skipping.
//! - `INV-SORT-U16-SIMD-CUTOFF-12`: 64-element SIMD `u16` cutoff skipping in `push_seq_len_slice` and `push_mw_slice` + contiguous-range stratum bypass.
//! - `INV-SORT-U8-SIMD16-TAIL-13`: 16-byte SIMD tail loop in `push_planar_biophys_slice` + scalar pre-filter before `TopKHist256::push`.
//! - `INV-SORT-U16-SIMD16-TAIL-14`: 16-element SIMD `u16` tail loop in `push_seq_len_slice` and `push_mw_slice`.
//! - `INV-SORT-CLUSTER-STRIDE-GALLOP-15`: L3-resident 16-cluster stride pre-bounding (`cluster_stride_first_seq`) in `resolve_multi_cluster_from`.

mod cluster_rank;
mod multi_key;
mod planar_u8;
mod seq_len_mw;

#[cfg(test)]
mod tests;

pub(super) use multi_key::{select_multi_key_candidate_band, select_multi_key_sorted_ranked_page};
pub(super) use planar_u8::push_planar_biophys_bitmap_into_u64_selector;

use pvault_core::biophysics::{CompiledBiophysPredicate, SoaBiophysView};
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
use self::planar_u8::{
    collect_planar_biophys_u8_hist, collect_pro_pct_hist, collect_topology_component_u8_hist,
    topology_field_for_sort,
};
use self::seq_len_mw::{collect_mw_selector, collect_seq_len_selector};
use super::super::ast::{FieldPredicate, FilterExpr, FilterSortOrder};

mod private {
    pub(in crate::dsl::eval) trait Sealed {}
    impl Sealed for super::RawSeqIds {}
    impl Sealed for super::RankedSeqIds {}
}

/// Zero-sized marker selecting raw `Vec<u32>` sequence ID output (`select_sorted_page_raw_ids_*`).
pub(in crate::dsl::eval) struct RawSeqIds;

/// Zero-sized marker selecting `Vec<RankedSeqId>` output (`select_sorted_page_ranked_ids_*`).
pub(in crate::dsl::eval) struct RankedSeqIds;

/// Zero-cost static monomorphization target unifying raw vs. ranked top-$K$ page extraction
/// (`INV-BATCH9A-ZERO-COST-MONOMORPHIZATION`).
pub(in crate::dsl::eval) trait TopKPageOutput: private::Sealed {
    type Output: Default;

    fn finish_hist256(hist: TopKHist256, slice: SortPageSlice) -> Self::Output;
    fn finish_u64_selector(sel: TopKU64Selector, slice: SortPageSlice) -> Self::Output;
    fn finish_missing_soa_fallback(
        view: &PinnedIndexView<'_>,
        bitmap: &RoaringBitmap,
        slice: SortPageSlice,
    ) -> Self::Output;
}

impl TopKPageOutput for RawSeqIds {
    type Output = Vec<u32>;

    #[inline]
    fn finish_hist256(hist: TopKHist256, slice: SortPageSlice) -> Vec<u32> {
        hist.into_page(slice.offset, slice.take_count)
    }

    #[inline]
    fn finish_u64_selector(sel: TopKU64Selector, slice: SortPageSlice) -> Vec<u32> {
        sel.into_page(slice.offset, slice.take_count)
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

    #[inline]
    fn finish_hist256(hist: TopKHist256, slice: SortPageSlice) -> Vec<RankedSeqId> {
        hist.into_ranked_page(slice.offset, slice.take_count)
    }

    #[inline]
    fn finish_u64_selector(sel: TopKU64Selector, slice: SortPageSlice) -> Vec<RankedSeqId> {
        sel.into_ranked_page(slice.offset, slice.take_count)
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
    #[inline]
    #[must_use]
    pub(crate) fn for_expr(expr: Option<&FilterExpr>, col_id: BiophysicsColumnId) -> Self {
        let (dom_lo, dom_hi) = col_id.physical_raw_u8_domain();
        let mut bounds = Self {
            min_raw_u8: dom_lo,
            max_raw_u8: dom_hi,
        };
        if let Some(e) = expr {
            bounds.tighten_from_conjunct(e, col_id);
        }
        bounds
    }

    fn tighten_from_conjunct(&mut self, expr: &FilterExpr, target_col: BiophysicsColumnId) {
        match expr {
            FilterExpr::And(children) => {
                for child in children {
                    self.tighten_from_conjunct(child, target_col);
                }
            }
            FilterExpr::Pred(FieldPredicate::Biophysics1d { metric, pred }) => {
                if CompiledBiophysPredicate::u8_column_id(*metric) == target_col
                    && let Some((_, lo, hi)) = pred
                        .compile_biophys_predicate(*metric)
                        .u8_active_bin_bounds()
                {
                    self.min_raw_u8 = self.min_raw_u8.max(lo);
                    self.max_raw_u8 = self.max_raw_u8.min(hi);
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

/// Cohesive index context for non-ordinal top-$K$ sort evaluation (`INV-SORT-ORDER-1`..`15`).
#[derive(Copy, Clone)]
pub(super) struct SortIndexCtx<'a> {
    pub(super) view: &'a PinnedIndexView<'a>,
    pub(super) meta_idx: &'a MetadataIndex,
    pub(super) stride_first_seq: &'a [u32],
    pub(super) superblocks: &'a [ClusterSuperblockSummary],
    pub(super) filter_expr: Option<&'a FilterExpr>,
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

/// Executes top-$K$ selection (`Vec<u32>` or `Vec<RankedSeqId>`) for all 36 non-ordinal
/// [`FilterSortOrder`] variants (`INV-SORT-ORDER-1`..`15`, `INV-SORT-DOMAIN-SATURATION`,
/// `INV-FED-SORT-KEY-THEN-MATERIALIZE`).
#[inline]
pub(super) fn select_non_ordinal_sorted_output<O: TopKPageOutput>(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    sort: FilterSortOrder,
    slice: SortPageSlice,
) -> O::Output {
    if slice.k == 0 || slice.take_count == 0 || bitmap.is_empty() {
        return O::Output::default();
    }
    let SortIndexCtx {
        view,
        meta_idx,
        stride_first_seq,
        superblocks,
        filter_expr,
    } = ctx;
    if let Some((col_id, dir)) = biophys_column_for_sort(sort) {
        let bounds = SortDomainBounds::for_expr(filter_expr, col_id);
        return select_soa_hist256_output::<O>(view, bitmap, slice, |soa| {
            collect_planar_biophys_u8_hist(soa, bitmap, col_id, dir, bounds, slice.k)
        });
    }
    if let Some((field, dir)) = member_similarity_for_sort(sort) {
        return O::finish_hist256(
            collect_pct_id_or_cov_hist(view, stride_first_seq, bitmap, field, dir, slice.k),
            slice,
        );
    }
    if let Some((field, dir)) = topology_field_for_sort(sort) {
        return select_soa_hist256_output::<O>(view, bitmap, slice, |soa| {
            collect_topology_component_u8_hist(soa, bitmap, field, dir, slice.k)
        });
    }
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
        FilterSortOrder::ProPctAsc => select_soa_hist256_output::<O>(view, bitmap, slice, |soa| {
            collect_pro_pct_hist(view, soa, bitmap, SortDirection::Asc, slice.k)
        }),
        FilterSortOrder::ProPctDesc => select_soa_hist256_output::<O>(view, bitmap, slice, |soa| {
            collect_pro_pct_hist(view, soa, bitmap, SortDirection::Desc, slice.k)
        }),
        _ => O::Output::default(),
    }
}

/// Span-density-aware traversal strategy for a `RoaringBitmap` clamped to `0..upper_bound`
/// (`INV-SORT-CONTIGUOUS-SLICE-6`, `INV-SORT-ADAPTIVE-ITER-9`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BitmapScanStrategy {
    /// `bitmap` is empty or forms a single contiguous integer interval `min..=max`.
    SingleContiguousRange {
        start_id: u32,
        range: std::ops::Range<usize>,
    },
    /// `bitmap` has average span density `>= 1 / 256` (`len * 256 >= max - min + 1`),
    /// where `roaring::bitmap::Iter::next_range` coalesces contiguous cluster/tier runs profitably.
    ContiguousRuns,
    /// `bitmap` is ultra-sparse across `min..=max` (`len * 256 < max - min + 1`, e.g. `< 0.4%` taxonomy
    /// slices across 345M sequences), where direct element iteration `for raw_id in bitmap` avoids
    /// `ArrayStore::next_range` binary searches on isolated IDs.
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
///
/// Only activates when the vault exceeds `4,194,304` sequences, the candidate bitmap is
/// non-contiguous (since contiguous slices scan at `1.24 Ir/seq` via 64-element AVX2 SIMD),
/// and the candidate set covers at least `1 / 64` (`~1.56%`) of the vault.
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
/// to `upper_bound`, returning `None` once the run starts at or past `upper_bound` (`INV-SORT-CONTIGUOUS-SLICE-6`).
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
