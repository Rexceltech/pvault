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

use pvault_core::biophysics::{
    CompiledBiophysPredicate, SoaBiophysView, eval_u8_range_mask16_exact,
    eval_u8_range_mask64_exact, member_mw_deca_da, member_pro_pct_q,
};
use pvault_core::simd::{eval_u16_range_mask16_exact, eval_u16_range_mask64_exact};
use pvault_core::sort::{RankedSeqId, TopKHist256, TopKU64Selector};
use pvault_core::types::{
    BiophysicsColumnId, ClusterId, LengthBucket, RawClusterMeta, SeqId, TOPOLOGY_CC_SENTINEL,
    TOPOLOGY_TM_SENTINEL, unpack_topology_cc, unpack_topology_tm,
};
use pvault_storage::format::{ClusterDirView, PinnedIndexView, gallop_cluster_seq_offset};
use pvault_storage::reader::{
    CLUSTER_STRIDE_STEP, CLUSTER_SUPERBLOCK_STEP, ClusterSuperblockSummary,
    RangeAClusterScanStrategy,
};
use roaring::RoaringBitmap;

use super::super::ast::{
    FieldPredicate, FilterExpr, FilterSortChain, FilterSortOrder, MAX_SORT_CHAIN_KEYS,
};
use pvault_storage::metadata::MetadataIndex;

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
    #[cfg(test)]
    const ALL: [Self; 2] = [Self::Asc, Self::Desc];

    #[inline]
    #[must_use]
    pub(super) const fn is_desc(self) -> bool {
        matches!(self, Self::Desc)
    }

    #[inline]
    #[must_use]
    pub(super) const fn to_u8_bucket(self, val: u8) -> u8 {
        match self {
            Self::Asc => val,
            Self::Desc => !val,
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn to_u16_primary(self, val: u16) -> u32 {
        match self {
            Self::Asc => u32::from(val),
            Self::Desc => u32::from(!val),
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn to_u32_primary(self, val: u32) -> u32 {
        match self {
            Self::Asc => val,
            Self::Desc => !val,
        }
    }
}

/// Planar cluster-member similarity column selector (`PctId` vs. `Coverage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemberSimilarityField {
    PctId,
    Coverage,
}

impl MemberSimilarityField {
    #[inline]
    #[must_use]
    fn member_column<'a>(self, seq_dir: &'a pvault_storage::format::SeqDirView<'a>) -> &'a [u8] {
        match self {
            Self::PctId => seq_dir.member_pct_id(),
            Self::Coverage => seq_dir.member_cov(),
        }
    }
}

/// Bit-packed 4-bit `BiophysicsColumnId::Topology` sub-field selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TopologyField {
    TransmembraneHelices,
    CoiledCoils,
}

impl TopologyField {
    #[inline]
    #[must_use]
    const fn unpack(self, packed_topology: u8) -> u8 {
        match self {
            Self::TransmembraneHelices => unpack_topology_tm(packed_topology),
            Self::CoiledCoils => unpack_topology_cc(packed_topology),
        }
    }

    #[inline]
    #[must_use]
    const fn max_domain_value(self) -> u8 {
        match self {
            Self::TransmembraneHelices => TOPOLOGY_TM_SENTINEL,
            Self::CoiledCoils => TOPOLOGY_CC_SENTINEL,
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
        FilterSortOrder::LongestIdrAsc => {
            Some((BiophysicsColumnId::LongestIdr, SortDirection::Asc))
        }
        FilterSortOrder::LongestIdrDesc => {
            Some((BiophysicsColumnId::LongestIdr, SortDirection::Desc))
        }
        _ => None,
    }
}

#[inline]
const fn member_similarity_for_sort(
    sort: FilterSortOrder,
) -> Option<(MemberSimilarityField, SortDirection)> {
    match sort {
        FilterSortOrder::PctIdDesc => Some((MemberSimilarityField::PctId, SortDirection::Desc)),
        FilterSortOrder::PctIdAsc => Some((MemberSimilarityField::PctId, SortDirection::Asc)),
        FilterSortOrder::CovDesc => Some((MemberSimilarityField::Coverage, SortDirection::Desc)),
        _ => None,
    }
}

#[inline]
const fn topology_field_for_sort(sort: FilterSortOrder) -> Option<(TopologyField, SortDirection)> {
    match sort {
        FilterSortOrder::TmHelicesAsc => {
            Some((TopologyField::TransmembraneHelices, SortDirection::Asc))
        }
        FilterSortOrder::TmHelicesDesc => {
            Some((TopologyField::TransmembraneHelices, SortDirection::Desc))
        }
        FilterSortOrder::CoiledCoilsAsc => Some((TopologyField::CoiledCoils, SortDirection::Asc)),
        FilterSortOrder::CoiledCoilsDesc => Some((TopologyField::CoiledCoils, SortDirection::Desc)),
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

/// Executes top-$K$ selection for all 36 non-ordinal [`FilterSortOrder`] variants (`INV-SORT-ORDER-1`..`15`, `INV-SORT-DOMAIN-SATURATION`).
pub(super) fn select_non_ordinal_sorted_page(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    sort: FilterSortOrder,
    slice: SortPageSlice,
) -> Vec<u32> {
    if slice.k == 0 || slice.take_count == 0 || bitmap.is_empty() {
        return Vec::new();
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
        return select_planar_biophys_u8(view, bitmap, col_id, dir, bounds, slice);
    }
    if let Some((field, dir)) = member_similarity_for_sort(sort) {
        return select_pct_id_or_cov_page(view, stride_first_seq, bitmap, field, dir, slice);
    }
    if let Some((field, dir)) = topology_field_for_sort(sort) {
        return select_topology_component_u8(view, bitmap, field, dir, slice);
    }
    match sort {
        FilterSortOrder::SeqLenAsc => {
            select_seq_len_page(view, meta_idx, bitmap, SortDirection::Asc, slice)
        }
        FilterSortOrder::SeqLenDesc => {
            select_seq_len_page(view, meta_idx, bitmap, SortDirection::Desc, slice)
        }
        FilterSortOrder::ClusterSizeDesc => {
            select_cluster_size_desc_page(view, stride_first_seq, superblocks, bitmap, slice)
        }
        FilterSortOrder::ClusterSizeAsc => {
            select_cluster_size_asc_page(view, stride_first_seq, bitmap, slice)
        }
        FilterSortOrder::MwAsc => select_mw_page(
            view,
            meta_idx,
            stride_first_seq,
            bitmap,
            SortDirection::Asc,
            slice,
        ),
        FilterSortOrder::MwDesc => select_mw_page(
            view,
            meta_idx,
            stride_first_seq,
            bitmap,
            SortDirection::Desc,
            slice,
        ),
        FilterSortOrder::ProPctAsc => select_pro_pct_page(view, bitmap, SortDirection::Asc, slice),
        FilterSortOrder::ProPctDesc => {
            select_pro_pct_page(view, bitmap, SortDirection::Desc, slice)
        }
        _ => Vec::new(),
    }
}

/// Executes top-$K$ ranked selection (`RankedSeqId { primary_rank, raw_seq_id }`) for all
/// non-ordinal [`FilterSortOrder`] variants (`INV-FED-SORT-KEY-THEN-MATERIALIZE`).
pub(super) fn select_non_ordinal_sorted_ranked_page(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    sort: FilterSortOrder,
    slice: SortPageSlice,
) -> Vec<RankedSeqId> {
    if slice.k == 0 || slice.take_count == 0 || bitmap.is_empty() {
        return Vec::new();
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
        return select_planar_biophys_u8_ranked(view, bitmap, col_id, dir, bounds, slice);
    }
    if let Some((field, dir)) = member_similarity_for_sort(sort) {
        return collect_pct_id_or_cov_hist(view, stride_first_seq, bitmap, field, dir, slice.k)
            .into_ranked_page(slice.offset, slice.take_count);
    }
    if let Some((field, dir)) = topology_field_for_sort(sort) {
        return select_topology_component_u8_ranked(view, bitmap, field, dir, slice);
    }
    match sort {
        FilterSortOrder::SeqLenAsc => {
            collect_seq_len_selector(view, meta_idx, bitmap, SortDirection::Asc, slice.k)
                .into_ranked_page(slice.offset, slice.take_count)
        }
        FilterSortOrder::SeqLenDesc => {
            collect_seq_len_selector(view, meta_idx, bitmap, SortDirection::Desc, slice.k)
                .into_ranked_page(slice.offset, slice.take_count)
        }
        FilterSortOrder::ClusterSizeDesc => {
            collect_cluster_size_desc_selector(view, stride_first_seq, superblocks, bitmap, slice.k)
                .into_ranked_page(slice.offset, slice.take_count)
        }
        FilterSortOrder::ClusterSizeAsc => {
            collect_cluster_size_asc_selector(view, stride_first_seq, bitmap, slice.k)
                .into_ranked_page(slice.offset, slice.take_count)
        }
        FilterSortOrder::MwAsc => collect_mw_selector(
            view,
            meta_idx,
            stride_first_seq,
            bitmap,
            SortDirection::Asc,
            slice.k,
        )
        .into_ranked_page(slice.offset, slice.take_count),
        FilterSortOrder::MwDesc => collect_mw_selector(
            view,
            meta_idx,
            stride_first_seq,
            bitmap,
            SortDirection::Desc,
            slice.k,
        )
        .into_ranked_page(slice.offset, slice.take_count),
        FilterSortOrder::ProPctAsc => {
            select_pro_pct_ranked_page(view, bitmap, SortDirection::Asc, slice)
        }
        FilterSortOrder::ProPctDesc => {
            select_pro_pct_ranked_page(view, bitmap, SortDirection::Desc, slice)
        }
        _ => Vec::new(),
    }
}

/// Span-density-aware traversal strategy for a `RoaringBitmap` clamped to `0..upper_bound`
/// (`INV-SORT-CONTIGUOUS-SLICE-6`, `INV-SORT-ADAPTIVE-ITER-9`).
#[derive(Clone, Debug, PartialEq, Eq)]
enum BitmapScanStrategy {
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
fn classify_bitmap_scan(bitmap: &RoaringBitmap, upper_bound: usize) -> BitmapScanStrategy {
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

/// Returns `Some((start_raw_id, start_idx..end_idx))` clamped to `upper_bound` when `bitmap`
/// represents a single contiguous integer interval (`bitmap.is_empty()` or
/// `u64::from(max - min) + 1 == bitmap.len()`), enabling direct linear slice scans without
/// `RoaringBitmap::iter()` state-machine overhead (`INV-SORT-CONTIGUOUS-SLICE-6`).
#[cfg(test)]
#[inline]
fn contiguous_raw_id_range(
    bitmap: &RoaringBitmap,
    upper_bound: usize,
) -> Option<(u32, std::ops::Range<usize>)> {
    match classify_bitmap_scan(bitmap, upper_bound) {
        BitmapScanStrategy::SingleContiguousRange { start_id, range } => Some((start_id, range)),
        BitmapScanStrategy::ContiguousRuns | BitmapScanStrategy::SparseElements => None,
    }
}

/// Heuristic gate for Section 4 `LengthBucket` stratum narrowing (`INV-SORT-STRATA-DENSITY-7`).
///
/// Only activates when the vault exceeds `4,194,304` sequences, the candidate bitmap is
/// non-contiguous (since contiguous slices scan at `1.24 Ir/seq` via 64-element AVX2 SIMD),
/// and the candidate set covers at least `1 / 64` (`~1.56%`) of the vault.
#[inline]
fn should_use_length_strata(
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
fn clamp_inclusive_run(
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

#[inline]
fn push_planar_biophys_scalar(
    hist: &mut TopKHist256,
    slice: &[u8],
    start_id: u32,
    dir: SortDirection,
    min_possible_bucket: u8,
) -> bool {
    if dir.is_desc() {
        for (raw_id, &val) in (start_id..).zip(slice) {
            let bucket = !val;
            if hist.is_full() && bucket > hist.cutoff_bucket() {
                continue;
            }
            if hist.push(bucket, raw_id, min_possible_bucket) {
                return true;
            }
        }
    } else {
        for (raw_id, &val) in (start_id..).zip(slice) {
            let bucket = val;
            if hist.is_full() && bucket > hist.cutoff_bucket() {
                continue;
            }
            if hist.push(bucket, raw_id, min_possible_bucket) {
                return true;
            }
        }
    }
    false
}

#[inline]
fn push_planar_biophys_slice(
    hist: &mut TopKHist256,
    slice: &[u8],
    start_id: u32,
    dir: SortDirection,
    min_possible_bucket: u8,
) -> bool {
    if slice.len() < 16 {
        return push_planar_biophys_scalar(hist, slice, start_id, dir, min_possible_bucket);
    }

    let desc = dir.is_desc();
    let mut pos = 0usize;
    while pos < slice.len() && !hist.is_full() {
        let val = slice[pos];
        let bucket = if desc { !val } else { val };
        let raw_id = start_id.saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
        pos += 1;
        if hist.push(bucket, raw_id, min_possible_bucket) {
            return true;
        }
    }

    while let Some(chunk) = slice.get(pos..).and_then(|s| s.first_chunk::<64>()) {
        let cutoff = hist.cutoff_bucket();
        if cutoff == 0 {
            return true;
        }
        let (req_lo, req_hi) = if desc {
            ((!cutoff).saturating_add(1), u8::MAX)
        } else {
            (0, cutoff - 1)
        };
        let mut mask = eval_u8_range_mask64_exact(chunk, req_lo, req_hi);
        if mask != 0 {
            let chunk_start_id = start_id.saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let val = chunk[bit];
                let bucket = if desc { !val } else { val };
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "bit is in 0..64 from u64::trailing_zeros"
                )]
                let raw_id = chunk_start_id.saturating_add(bit as u32);
                if hist.push(bucket, raw_id, min_possible_bucket) {
                    return true;
                }
            }
        }
        pos += 64;
    }

    while let Some(chunk) = slice.get(pos..).and_then(|s| s.first_chunk::<16>()) {
        let cutoff = hist.cutoff_bucket();
        if cutoff == 0 {
            return true;
        }
        let (req_lo, req_hi) = if desc {
            ((!cutoff).saturating_add(1), u8::MAX)
        } else {
            (0, cutoff - 1)
        };
        let mut mask = eval_u8_range_mask16_exact(chunk, req_lo, req_hi);
        if mask != 0 {
            let chunk_start_id = start_id.saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let val = chunk[bit];
                let bucket = if desc { !val } else { val };
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "bit is in 0..16 from u16::trailing_zeros"
                )]
                let raw_id = chunk_start_id.saturating_add(bit as u32);
                if hist.push(bucket, raw_id, min_possible_bucket) {
                    return true;
                }
            }
        }
        pos += 16;
    }

    if pos < slice.len() {
        let tail_start = start_id.saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
        return push_planar_biophys_scalar(
            hist,
            &slice[pos..],
            tail_start,
            dir,
            min_possible_bucket,
        );
    }
    hist.is_saturated_at(min_possible_bucket)
}

/// Planar `1 B/seq` `SoaBiophysView` column scan + 256-bucket L1 histogram ratchet
/// (`INV-SORT-PLANAR-2`, `INV-SORT-HIST256-3`, `INV-SORT-CONTIGUOUS-SLICE-6`, `INV-SORT-ADAPTIVE-ITER-9`, `INV-SORT-SIMD-CUTOFF-10`, `INV-SORT-U8-SIMD16-TAIL-13`, `INV-SORT-DOMAIN-SATURATION`).
fn collect_planar_biophys_u8_hist(
    soa: &SoaBiophysView<'_>,
    bitmap: &RoaringBitmap,
    col_id: BiophysicsColumnId,
    dir: SortDirection,
    bounds: SortDomainBounds,
    k: usize,
) -> TopKHist256 {
    let col = soa.column(col_id);
    let mut hist = TopKHist256::with_capacity(k);
    let min_possible_bucket = bounds.min_possible_bucket(dir);

    match classify_bitmap_scan(bitmap, col.len()) {
        BitmapScanStrategy::SingleContiguousRange { start_id, range } => {
            let _ = push_planar_biophys_slice(
                &mut hist,
                &col[range],
                start_id,
                dir,
                min_possible_bucket,
            );
        }
        BitmapScanStrategy::ContiguousRuns => {
            let mut it = bitmap.iter();
            while let Some(range_inc) = it.next_range() {
                let Some((start_id, range)) = clamp_inclusive_run(range_inc, col.len()) else {
                    break;
                };
                if push_planar_biophys_slice(
                    &mut hist,
                    &col[range],
                    start_id,
                    dir,
                    min_possible_bucket,
                ) {
                    break;
                }
            }
        }
        BitmapScanStrategy::SparseElements => {
            for raw_id in bitmap {
                let Some(&val) = col.get(raw_id as usize) else {
                    break;
                };
                let bucket = dir.to_u8_bucket(val);
                if hist.is_full() && bucket > hist.cutoff_bucket() {
                    continue;
                }
                if hist.push(bucket, raw_id, min_possible_bucket) {
                    break;
                }
            }
        }
    }
    hist
}

pub(super) fn push_planar_biophys_bitmap_into_u64_selector(
    soa: &SoaBiophysView<'_>,
    bitmap: &RoaringBitmap,
    col_id: BiophysicsColumnId,
    dir: SortDirection,
    selector: &mut TopKU64Selector,
) {
    let col = soa.column(col_id);
    for raw_id in bitmap {
        let Some(&val) = col.get(raw_id as usize) else {
            break;
        };
        let bucket = dir.to_u8_bucket(val);
        selector.push(u32::from(bucket), raw_id);
    }
    selector.tighten_threshold();
}

fn select_planar_biophys_u8(
    view: &PinnedIndexView<'_>,
    bitmap: &RoaringBitmap,
    col_id: BiophysicsColumnId,
    dir: SortDirection,
    bounds: SortDomainBounds,
    slice: SortPageSlice,
) -> Vec<u32> {
    let num_seqs = view.header().num_seqs;
    let Some(soa) = view.soa_biophys() else {
        // Fallback when Section 6 is absent: all valid sequences share constant rank `u32::MAX`,
        // so order reduces to `raw_id ASC` over valid sequences (`raw_id < num_seqs`).
        return bitmap
            .iter()
            .take_while(|&raw_id| u64::from(raw_id) < num_seqs)
            .skip(slice.offset)
            .take(slice.take_count)
            .collect();
    };
    collect_planar_biophys_u8_hist(&soa, bitmap, col_id, dir, bounds, slice.k)
        .into_page(slice.offset, slice.take_count)
}

fn select_planar_biophys_u8_ranked(
    view: &PinnedIndexView<'_>,
    bitmap: &RoaringBitmap,
    col_id: BiophysicsColumnId,
    dir: SortDirection,
    bounds: SortDomainBounds,
    slice: SortPageSlice,
) -> Vec<RankedSeqId> {
    let num_seqs = view.header().num_seqs;
    let Some(soa) = view.soa_biophys() else {
        return bitmap
            .iter()
            .take_while(|&raw_id| u64::from(raw_id) < num_seqs)
            .skip(slice.offset)
            .take(slice.take_count)
            .map(|raw_seq_id| RankedSeqId {
                primary_rank: u32::MAX,
                raw_seq_id,
            })
            .collect();
    };
    collect_planar_biophys_u8_hist(&soa, bitmap, col_id, dir, bounds, slice.k)
        .into_ranked_page(slice.offset, slice.take_count)
}

#[inline]
fn push_topology_component_slice(
    hist: &mut TopKHist256,
    slice: &[u8],
    start_id: u32,
    field: TopologyField,
    dir: SortDirection,
    min_possible_bucket: u8,
) -> bool {
    for (raw_id, &q) in (start_id..).zip(slice) {
        let bucket = dir.to_u8_bucket(field.unpack(q));
        if hist.is_full() && bucket > hist.cutoff_bucket() {
            continue;
        }
        if hist.push(bucket, raw_id, min_possible_bucket) {
            return true;
        }
    }
    false
}

fn collect_topology_component_u8_hist(
    soa: &SoaBiophysView<'_>,
    bitmap: &RoaringBitmap,
    field: TopologyField,
    dir: SortDirection,
    k: usize,
) -> TopKHist256 {
    let col = soa.column(BiophysicsColumnId::Topology);
    let mut hist = TopKHist256::with_capacity(k);
    let max_dom = field.max_domain_value();
    let min_possible_bucket = match dir {
        SortDirection::Asc => 0,
        SortDirection::Desc => !max_dom,
    };

    match classify_bitmap_scan(bitmap, col.len()) {
        BitmapScanStrategy::SingleContiguousRange { start_id, range } => {
            let _ = push_topology_component_slice(
                &mut hist,
                &col[range],
                start_id,
                field,
                dir,
                min_possible_bucket,
            );
        }
        BitmapScanStrategy::ContiguousRuns => {
            let mut it = bitmap.iter();
            while let Some(range_inc) = it.next_range() {
                let Some((start_id, range)) = clamp_inclusive_run(range_inc, col.len()) else {
                    break;
                };
                if push_topology_component_slice(
                    &mut hist,
                    &col[range],
                    start_id,
                    field,
                    dir,
                    min_possible_bucket,
                ) {
                    break;
                }
            }
        }
        BitmapScanStrategy::SparseElements => {
            for raw_id in bitmap {
                let Some(&q) = col.get(raw_id as usize) else {
                    break;
                };
                let bucket = dir.to_u8_bucket(field.unpack(q));
                if hist.is_full() && bucket > hist.cutoff_bucket() {
                    continue;
                }
                if hist.push(bucket, raw_id, min_possible_bucket) {
                    break;
                }
            }
        }
    }
    hist
}

fn select_topology_component_u8(
    view: &PinnedIndexView<'_>,
    bitmap: &RoaringBitmap,
    field: TopologyField,
    dir: SortDirection,
    slice: SortPageSlice,
) -> Vec<u32> {
    let num_seqs = view.header().num_seqs;
    let Some(soa) = view.soa_biophys() else {
        return bitmap
            .iter()
            .take_while(|&raw_id| u64::from(raw_id) < num_seqs)
            .skip(slice.offset)
            .take(slice.take_count)
            .collect();
    };
    collect_topology_component_u8_hist(&soa, bitmap, field, dir, slice.k)
        .into_page(slice.offset, slice.take_count)
}

fn select_topology_component_u8_ranked(
    view: &PinnedIndexView<'_>,
    bitmap: &RoaringBitmap,
    field: TopologyField,
    dir: SortDirection,
    slice: SortPageSlice,
) -> Vec<RankedSeqId> {
    let num_seqs = view.header().num_seqs;
    let Some(soa) = view.soa_biophys() else {
        return bitmap
            .iter()
            .take_while(|&raw_id| u64::from(raw_id) < num_seqs)
            .skip(slice.offset)
            .take(slice.take_count)
            .map(|raw_seq_id| RankedSeqId {
                primary_rank: u32::MAX,
                raw_seq_id,
            })
            .collect();
    };
    collect_topology_component_u8_hist(&soa, bitmap, field, dir, slice.k)
        .into_ranked_page(slice.offset, slice.take_count)
}

#[inline]
fn push_seq_len_scalar(
    sel: &mut TopKU64Selector,
    slice: &[u16],
    start_id: u32,
    dir: SortDirection,
) {
    for (i, &len) in slice.iter().enumerate() {
        let primary = dir.to_u16_primary(len);
        if primary <= sel.threshold_primary_u32() {
            let raw_id = start_id.saturating_add(u32::try_from(i).unwrap_or(u32::MAX));
            sel.push(primary, raw_id);
        }
    }
}

#[inline]
fn push_seq_len_slice(sel: &mut TopKU64Selector, slice: &[u16], start_id: u32, dir: SortDirection) {
    if slice.len() < 16 {
        push_seq_len_scalar(sel, slice, start_id, dir);
        return;
    }

    let desc = dir.is_desc();
    let mut pos = 0usize;
    while pos < slice.len() && sel.threshold_primary_u32() >= u32::from(u16::MAX) {
        let len = slice[pos];
        let primary = if desc {
            u32::from(!len)
        } else {
            u32::from(len)
        };
        let raw_id = start_id.saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
        sel.push(primary, raw_id);
        if sel.threshold() == u64::MAX {
            sel.tighten_threshold();
        }
        pos += 1;
    }

    while let Some(chunk) = slice.get(pos..).and_then(|s| s.first_chunk::<64>()) {
        let thresh = sel.threshold_primary_u32();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped to u16::MAX before converting to u16"
        )]
        let thresh_u16 = thresh.min(u32::from(u16::MAX)) as u16;
        let (req_lo, req_hi) = if desc {
            (!thresh_u16, u16::MAX)
        } else {
            (0, thresh_u16)
        };
        let mut mask = eval_u16_range_mask64_exact(chunk, req_lo, req_hi);
        if mask != 0 {
            let chunk_start_id = start_id.saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let len = chunk[bit];
                let primary = if desc {
                    u32::from(!len)
                } else {
                    u32::from(len)
                };
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "bit is in 0..64 from u64::trailing_zeros"
                )]
                let raw_id = chunk_start_id.saturating_add(bit as u32);
                sel.push(primary, raw_id);
            }
        }
        pos += 64;
    }

    while let Some(chunk) = slice.get(pos..).and_then(|s| s.first_chunk::<16>()) {
        let thresh = sel.threshold_primary_u32();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped to u16::MAX before converting to u16"
        )]
        let thresh_u16 = thresh.min(u32::from(u16::MAX)) as u16;
        let (req_lo, req_hi) = if desc {
            (!thresh_u16, u16::MAX)
        } else {
            (0, thresh_u16)
        };
        let mut mask = eval_u16_range_mask16_exact(chunk, req_lo, req_hi);
        if mask != 0 {
            let chunk_start_id = start_id.saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let len = chunk[bit];
                let primary = if desc {
                    u32::from(!len)
                } else {
                    u32::from(len)
                };
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "bit is in 0..16 from u16::trailing_zeros"
                )]
                let raw_id = chunk_start_id.saturating_add(bit as u32);
                sel.push(primary, raw_id);
            }
        }
        pos += 16;
    }

    if pos < slice.len() {
        let tail_start = start_id.saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
        push_seq_len_scalar(sel, &slice[pos..], tail_start, dir);
    }
}

#[inline]
fn push_seq_len_bitmap(
    sel: &mut TopKU64Selector,
    seq_lens: &[u16],
    bitmap: &RoaringBitmap,
    dir: SortDirection,
) {
    match classify_bitmap_scan(bitmap, seq_lens.len()) {
        BitmapScanStrategy::SingleContiguousRange { start_id, range } => {
            push_seq_len_slice(sel, &seq_lens[range], start_id, dir);
        }
        BitmapScanStrategy::ContiguousRuns => {
            let mut it = bitmap.iter();
            while let Some(range_inc) = it.next_range() {
                let Some((start_id, range)) = clamp_inclusive_run(range_inc, seq_lens.len()) else {
                    break;
                };
                push_seq_len_slice(sel, &seq_lens[range], start_id, dir);
            }
        }
        BitmapScanStrategy::SparseElements => {
            for raw_id in bitmap {
                let Some(&len) = seq_lens.get(raw_id as usize) else {
                    break;
                };
                let primary = dir.to_u16_primary(len);
                if primary > sel.threshold_primary_u32() {
                    continue;
                }
                sel.push(primary, raw_id);
            }
        }
    }
}

/// Section 4 `LengthBucket` stratum narrowing + planar `2 B/seq` `seq_lens` scan
/// (`INV-SORT-STRATA-4`, `INV-SORT-CONTIGUOUS-SLICE-6`, `INV-SORT-STRATA-DENSITY-7`, `INV-SORT-ADAPTIVE-ITER-9`, `INV-SORT-U16-SIMD16-TAIL-14`).
fn collect_seq_len_selector(
    view: &PinnedIndexView<'_>,
    meta_idx: &MetadataIndex,
    bitmap: &RoaringBitmap,
    dir: SortDirection,
    k: usize,
) -> TopKU64Selector {
    let seq_lens = view.seq_lens();
    let mut sel = TopKU64Selector::with_capacity(k);

    let is_contiguous = matches!(
        classify_bitmap_scan(bitmap, seq_lens.len()),
        BitmapScanStrategy::SingleContiguousRange { .. }
    );
    if should_use_length_strata(bitmap, seq_lens.len(), is_contiguous) {
        let mut accumulated = 0usize;

        let buckets_iter: [LengthBucket; LengthBucket::COUNT] = if dir.is_desc() {
            let mut rev = LengthBucket::ALL;
            rev.reverse();
            rev
        } else {
            LengthBucket::ALL
        };

        for bucket in buckets_iter {
            let bucket_bm = meta_idx.bitmap_for_length_bucket(bucket);
            if bucket_bm.is_empty() {
                continue;
            }
            let stratum = bitmap & bucket_bm;
            if !stratum.is_empty() {
                accumulated = accumulated
                    .saturating_add(usize::try_from(stratum.len()).unwrap_or(usize::MAX));
                push_seq_len_bitmap(&mut sel, seq_lens, &stratum, dir);
                sel.tighten_threshold();
                if accumulated >= k {
                    break;
                }
            }
        }

        // Use stratum-narrowed evaluation whenever Section 4 LengthBucket bitmaps are populated.
        if accumulated > 0 {
            return sel;
        }
    }

    push_seq_len_bitmap(&mut sel, seq_lens, bitmap, dir);
    sel
}

fn select_seq_len_page(
    view: &PinnedIndexView<'_>,
    meta_idx: &MetadataIndex,
    bitmap: &RoaringBitmap,
    dir: SortDirection,
    slice: SortPageSlice,
) -> Vec<u32> {
    collect_seq_len_selector(view, meta_idx, bitmap, dir, slice.k)
        .into_page(slice.offset, slice.take_count)
}

#[inline]
fn eval_pct_id_or_cov_for_raw_id(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    member_col: &[u8],
    multi_end: u64,
    raw_id: u32,
    cluster_cursor: &mut usize,
) -> Option<u8> {
    if u64::from(raw_id) >= multi_end {
        return Some(100);
    }
    let _seq_id = SeqId::new(raw_id)?;
    let (cid, cmeta) = resolve_multi_cluster_from(view, stride_first_seq, raw_id, cluster_cursor)?;
    if raw_id == cmeta.first_seq_id {
        Some(100)
    } else {
        let nc_idx = (raw_id - cid.get() - 1) as usize;
        member_col.get(nc_idx).copied()
    }
}

#[inline]
fn push_pct_id_or_cov_contiguous_run(
    hist: &mut TopKHist256,
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    member_col: &[u8],
    run: std::ops::Range<u32>,
    dir: SortDirection,
    cluster_cursor: &mut usize,
) -> bool {
    let multi_end = view.header().multi_member_seq_end;
    let min_possible_bucket = dir.to_u8_bucket(if dir.is_desc() { 100 } else { 0 });
    let range_a_end = u32::try_from(multi_end).unwrap_or(u32::MAX).min(run.end);
    let mut cur_id = run.start;
    let centroid_bucket = dir.to_u8_bucket(100);

    while cur_id < range_a_end {
        let Some((cid, cmeta)) =
            resolve_multi_cluster_from(view, stride_first_seq, cur_id, cluster_cursor)
        else {
            cur_id = cur_id.saturating_add(1);
            continue;
        };
        if cur_id == cmeta.first_seq_id {
            if (!hist.is_full() || centroid_bucket <= hist.cutoff_bucket())
                && hist.push(centroid_bucket, cur_id, min_possible_bucket)
            {
                return true;
            }
            cur_id = cur_id.saturating_add(1);
            if cur_id >= range_a_end {
                break;
            }
        }
        let cluster_end = cmeta
            .first_seq_id
            .saturating_add(cmeta.member_count)
            .min(range_a_end);
        if cur_id < cluster_end {
            let nc_start = (cur_id - cid.get() - 1) as usize;
            let len = (cluster_end - cur_id) as usize;
            if let Some(sub_slice) = member_col.get(nc_start..nc_start + len)
                && push_planar_biophys_slice(hist, sub_slice, cur_id, dir, min_possible_bucket)
            {
                return true;
            }
            cur_id = cluster_end;
        }
    }

    if cur_id < run.end && (!hist.is_full() || centroid_bucket <= hist.cutoff_bucket()) {
        for raw_id in cur_id..run.end {
            if hist.is_full() && centroid_bucket > hist.cutoff_bucket() {
                break;
            }
            if hist.push(centroid_bucket, raw_id, min_possible_bucket) {
                return true;
            }
        }
    }
    hist.is_saturated_at(min_possible_bucket)
}

/// Range A / Range B `PctIdDesc`, `PctIdAsc`, and `CovDesc` with 64-wide planar SIMD over
/// `member_pct_id` / `member_cov` and 256-bucket L1 histogram early exit
/// (`INV-SORT-CLUSTER-5`, `INV-SORT-CONTIGUOUS-SLICE-6`, `INV-SORT-ADAPTIVE-ITER-9`, `INV-SORT-CLUSTER-STRIDE-GALLOP-15`, `INV-SEQ-DIR-PLANAR-MEMBERS`).
fn collect_pct_id_or_cov_hist(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    bitmap: &RoaringBitmap,
    field: MemberSimilarityField,
    dir: SortDirection,
    k: usize,
) -> TopKHist256 {
    let seq_dir = view.seq_dir();
    let seq_lens_len = seq_dir.seq_lens().len();
    let member_col = field.member_column(&seq_dir);
    let multi_end = view.header().multi_member_seq_end;
    let mut hist = TopKHist256::with_capacity(k);
    let mut cluster_cursor = 0usize;
    let min_possible_bucket = dir.to_u8_bucket(if dir.is_desc() { 100 } else { 0 });

    match classify_bitmap_scan(bitmap, seq_lens_len) {
        BitmapScanStrategy::SingleContiguousRange { start_id, range } => {
            let count = u32::try_from(range.len()).unwrap_or(u32::MAX);
            let _ = push_pct_id_or_cov_contiguous_run(
                &mut hist,
                view,
                stride_first_seq,
                member_col,
                start_id..start_id.saturating_add(count),
                dir,
                &mut cluster_cursor,
            );
        }
        BitmapScanStrategy::ContiguousRuns => {
            let mut it = bitmap.iter();
            while let Some(range_inc) = it.next_range() {
                let Some((start_id, range)) = clamp_inclusive_run(range_inc, seq_lens_len) else {
                    break;
                };
                let count = u32::try_from(range.len()).unwrap_or(u32::MAX);
                if push_pct_id_or_cov_contiguous_run(
                    &mut hist,
                    view,
                    stride_first_seq,
                    member_col,
                    start_id..start_id.saturating_add(count),
                    dir,
                    &mut cluster_cursor,
                ) {
                    break;
                }
            }
        }
        BitmapScanStrategy::SparseElements => {
            for raw_id in bitmap {
                if (raw_id as usize) >= seq_lens_len {
                    break;
                }
                let Some(val) = eval_pct_id_or_cov_for_raw_id(
                    view,
                    stride_first_seq,
                    member_col,
                    multi_end,
                    raw_id,
                    &mut cluster_cursor,
                ) else {
                    continue;
                };
                let bucket = dir.to_u8_bucket(val);
                if hist.is_full() && bucket > hist.cutoff_bucket() {
                    continue;
                }
                if hist.push(bucket, raw_id, min_possible_bucket) {
                    break;
                }
            }
        }
    }
    hist
}

fn select_pct_id_or_cov_page(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    bitmap: &RoaringBitmap,
    field: MemberSimilarityField,
    dir: SortDirection,
    slice: SortPageSlice,
) -> Vec<u32> {
    collect_pct_id_or_cov_hist(view, stride_first_seq, bitmap, field, dir, slice.k)
        .into_page(slice.offset, slice.take_count)
}

/// Resolves `(ClusterId, RawClusterMeta)` strictly within Range A (`raw_id < multi_member_seq_end`)
/// without ever invoking `cluster_meta` or `canonical_seq_offset` (`INV-SORT-CLUSTER-GALLOP-11`,
/// `INV-SORT-CLUSTER-STRIDE-GALLOP-15`).
#[inline]
fn resolve_multi_cluster_from(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    raw_id: u32,
    cluster_cursor: &mut usize,
) -> Option<(ClusterId, RawClusterMeta)> {
    let clusters = view.clusters();
    let len = clusters.len();
    if len == 0 {
        return None;
    }
    let seq_offsets = clusters.seq_offsets();
    let cur_idx = (*cluster_cursor).min(len - 1);
    let cur_start = seq_offsets[cur_idx];
    let cur_end = seq_offsets[cur_idx + 1];
    if raw_id >= cur_start && raw_id < cur_end {
        let cid = ClusterId::new(u32::try_from(cur_idx).ok()?)?;
        return Some((cid, clusters.hot_meta_at(cur_idx)));
    }
    let idx = if raw_id > cur_start {
        let next_idx = cur_idx + 1;
        if next_idx >= len {
            return None;
        }
        let next_start = seq_offsets[next_idx];
        let next_end = seq_offsets[next_idx + 1];
        if raw_id >= next_start && raw_id < next_end {
            *cluster_cursor = next_idx;
            let cid = ClusterId::new(u32::try_from(next_idx).ok()?)?;
            return Some((cid, clusters.hot_meta_at(next_idx)));
        }
        if raw_id < next_start {
            return None;
        }
        if stride_first_seq.is_empty() {
            next_idx + gallop_cluster_seq_offset(&seq_offsets[next_idx..], raw_id)
        } else {
            let s_cur = next_idx / CLUSTER_STRIDE_STEP;
            let mut s_lo = s_cur;
            let mut step = 1usize;
            while s_cur + step < stride_first_seq.len() && stride_first_seq[s_cur + step] <= raw_id
            {
                s_lo = s_cur + step;
                step <<= 1;
            }
            let s_hi = (s_cur + step).min(stride_first_seq.len());
            let s_idx = s_lo
                + stride_first_seq[s_lo + 1..s_hi]
                    .partition_point(|&first_seq| first_seq <= raw_id);
            let c_lo = (s_idx * CLUSTER_STRIDE_STEP).max(next_idx);
            let c_hi = ((s_idx + 1) * CLUSTER_STRIDE_STEP).min(len);
            c_lo + seq_offsets[c_lo + 1..c_hi].partition_point(|&first_seq| first_seq <= raw_id)
        }
    } else {
        seq_offsets[..cur_idx]
            .partition_point(|&first_seq| first_seq <= raw_id)
            .checked_sub(1)?
    };
    if idx < len && raw_id >= seq_offsets[idx] && raw_id < seq_offsets[idx + 1] {
        *cluster_cursor = idx;
        let cid = ClusterId::new(u32::try_from(idx).ok()?)?;
        Some((cid, clusters.hot_meta_at(idx)))
    } else {
        None
    }
}

/// Conservative integer pre-gate for `MwAsc` / `MwDesc` (`INV-SORT-MW-STRATA-8`).
///
/// Because `mean_res_mass_q in 0..=255` maps to `mean_mass in [57.0, 187.76923] Da`,
/// `member_mw_deca_da(seq_len, q)` always satisfies:
/// - `u32::from(member_mw_deca_da(seq_len, q)) <= u32::from(seq_len) * 19 + 3`
/// - `u32::from(member_mw_deca_da(seq_len, q)) >= u32::from(seq_len) * 5` (before clamping to `u16::MAX`).
#[inline]
fn mw_can_beat_threshold(seq_len: u16, dir: SortDirection, threshold_primary: u32) -> bool {
    if threshold_primary >= u32::from(u16::MAX) {
        return true;
    }
    if dir.is_desc() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "threshold_primary < u32::from(u16::MAX) fits in u16"
        )]
        let req_mw = u32::from(!(threshold_primary as u16));
        u32::from(seq_len) * 19 + 3 >= req_mw
    } else {
        u32::from(seq_len) * 5 <= threshold_primary
    }
}

#[inline]
fn mw_seq_len_bounds_for_threshold(dir: SortDirection, threshold_primary: u32) -> (u16, u16) {
    if threshold_primary >= u32::from(u16::MAX) {
        return (0, u16::MAX);
    }
    if dir.is_desc() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "threshold_primary < u32::from(u16::MAX) fits in u16"
        )]
        let req_mw = u32::from(!(threshold_primary as u16));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped to u16::MAX before converting to u16"
        )]
        let lo = req_mw
            .saturating_sub(3)
            .div_ceil(19)
            .min(u32::from(u16::MAX)) as u16;
        (lo, u16::MAX)
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped to u16::MAX before converting to u16"
        )]
        let hi = (threshold_primary / 5).min(u32::from(u16::MAX)) as u16;
        (0, hi)
    }
}

/// Zero-cost monomorphic strategy for resolving quantized residue mass (`mean_res_mass_q`)
/// across either a per-sequence Range B singleton slice or a uniform Range A cluster mass.
trait MwMassSource: Copy {
    fn bound_len(self, seq_lens_len: usize) -> usize;
    fn mass_at(self, idx: usize) -> u8;
}

#[derive(Clone, Copy)]
struct PerResidueMassSlice<'a>(&'a [u8]);

impl MwMassSource for PerResidueMassSlice<'_> {
    #[inline]
    fn bound_len(self, seq_lens_len: usize) -> usize {
        seq_lens_len.min(self.0.len())
    }

    #[inline]
    fn mass_at(self, idx: usize) -> u8 {
        self.0[idx]
    }
}

#[derive(Clone, Copy)]
struct ConstantClusterMass(u8);

impl MwMassSource for ConstantClusterMass {
    #[inline]
    fn bound_len(self, seq_lens_len: usize) -> usize {
        seq_lens_len
    }

    #[inline]
    fn mass_at(self, _idx: usize) -> u8 {
        self.0
    }
}

#[inline]
fn push_mw_source_scalar<M: MwMassSource>(
    sel: &mut TopKU64Selector,
    seq_lens_slice: &[u16],
    masses: M,
    start_id: u32,
    dir: SortDirection,
) {
    let n = masses.bound_len(seq_lens_slice.len());
    let lens = &seq_lens_slice[..n];
    for (i, &seq_len) in lens.iter().enumerate() {
        if !mw_can_beat_threshold(seq_len, dir, sel.threshold_primary_u32()) {
            continue;
        }
        let mw = member_mw_deca_da(seq_len, masses.mass_at(i));
        let primary = dir.to_u16_primary(mw);
        let raw_id = start_id.saturating_add(u32::try_from(i).unwrap_or(u32::MAX));
        sel.push(primary, raw_id);
    }
}

#[inline]
fn push_mw_source_slice<M: MwMassSource>(
    sel: &mut TopKU64Selector,
    seq_lens_slice: &[u16],
    masses: M,
    start_id: u32,
    dir: SortDirection,
) {
    let n = masses.bound_len(seq_lens_slice.len());
    let lens = &seq_lens_slice[..n];
    if n < 16 {
        push_mw_source_scalar(sel, lens, masses, start_id, dir);
        return;
    }

    let desc = dir.is_desc();
    let mut pos = 0usize;
    while pos < n && sel.threshold_primary_u32() >= u32::from(u16::MAX) {
        let mw = member_mw_deca_da(lens[pos], masses.mass_at(pos));
        let primary = if desc { u32::from(!mw) } else { u32::from(mw) };
        let raw_id = start_id.saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
        sel.push(primary, raw_id);
        if sel.threshold() == u64::MAX {
            sel.tighten_threshold();
        }
        pos += 1;
    }

    while let Some(chunk) = lens.get(pos..).and_then(|s| s.first_chunk::<64>()) {
        let (req_lo, req_hi) = mw_seq_len_bounds_for_threshold(dir, sel.threshold_primary_u32());
        let mut mask = eval_u16_range_mask64_exact(chunk, req_lo, req_hi);
        if mask != 0 {
            let chunk_start_id = start_id.saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let seq_len = chunk[bit];
                if !mw_can_beat_threshold(seq_len, dir, sel.threshold_primary_u32()) {
                    continue;
                }
                let mw = member_mw_deca_da(seq_len, masses.mass_at(pos + bit));
                let primary = if desc { u32::from(!mw) } else { u32::from(mw) };
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "bit is in 0..64 from u64::trailing_zeros"
                )]
                let raw_id = chunk_start_id.saturating_add(bit as u32);
                sel.push(primary, raw_id);
            }
        }
        pos += 64;
    }

    while let Some(chunk) = lens.get(pos..).and_then(|s| s.first_chunk::<16>()) {
        let (req_lo, req_hi) = mw_seq_len_bounds_for_threshold(dir, sel.threshold_primary_u32());
        let mut mask = eval_u16_range_mask16_exact(chunk, req_lo, req_hi);
        if mask != 0 {
            let chunk_start_id = start_id.saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let seq_len = chunk[bit];
                if !mw_can_beat_threshold(seq_len, dir, sel.threshold_primary_u32()) {
                    continue;
                }
                let mw = member_mw_deca_da(seq_len, masses.mass_at(pos + bit));
                let primary = if desc { u32::from(!mw) } else { u32::from(mw) };
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "bit is in 0..16 from u16::trailing_zeros"
                )]
                let raw_id = chunk_start_id.saturating_add(bit as u32);
                sel.push(primary, raw_id);
            }
        }
        pos += 16;
    }

    if pos < n {
        let tail_start = start_id.saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
        for (i, &seq_len) in lens[pos..].iter().enumerate() {
            if !mw_can_beat_threshold(seq_len, dir, sel.threshold_primary_u32()) {
                continue;
            }
            let mw = member_mw_deca_da(seq_len, masses.mass_at(pos + i));
            let primary = if desc { u32::from(!mw) } else { u32::from(mw) };
            let raw_id = tail_start.saturating_add(u32::try_from(i).unwrap_or(u32::MAX));
            sel.push(primary, raw_id);
        }
    }
}

#[cfg(test)]
#[inline]
fn push_mw_scalar(
    sel: &mut TopKU64Selector,
    seq_lens_slice: &[u16],
    mass_slice: &[u8],
    start_id: u32,
    dir: SortDirection,
) {
    push_mw_source_scalar(
        sel,
        seq_lens_slice,
        PerResidueMassSlice(mass_slice),
        start_id,
        dir,
    );
}

#[inline]
fn push_mw_slice(
    sel: &mut TopKU64Selector,
    seq_lens_slice: &[u16],
    mass_slice: &[u8],
    start_id: u32,
    dir: SortDirection,
) {
    push_mw_source_slice(
        sel,
        seq_lens_slice,
        PerResidueMassSlice(mass_slice),
        start_id,
        dir,
    );
}

#[inline]
fn push_mw_constant_mass_slice(
    sel: &mut TopKU64Selector,
    lens: &[u16],
    mass_q: u8,
    start_id: u32,
    dir: SortDirection,
) {
    push_mw_source_slice(sel, lens, ConstantClusterMass(mass_q), start_id, dir);
}

#[inline]
fn push_mw_contiguous_run(
    sel: &mut TopKU64Selector,
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    soa: &SoaBiophysView<'_>,
    range: std::ops::Range<usize>,
    dir: SortDirection,
    cluster_cursor: &mut usize,
) {
    let seq_lens = view.seq_lens();
    let multi_end = view.header().multi_member_seq_end;
    let multi_end_usize = usize::try_from(multi_end)
        .unwrap_or(usize::MAX)
        .min(seq_lens.len());
    let cluster_masses = soa.cluster_mean_res_mass_q();
    let singleton_masses = soa.singleton_mean_res_mass_col();

    if range.start < multi_end_usize {
        let range_a_end = range.end.min(multi_end_usize);
        let mut cur_idx = range.start;
        while cur_idx < range_a_end {
            let Ok(cur_id) = u32::try_from(cur_idx) else {
                break;
            };
            let Some((cid, cmeta)) =
                resolve_multi_cluster_from(view, stride_first_seq, cur_id, cluster_cursor)
            else {
                cur_idx += 1;
                continue;
            };
            let cluster_end =
                (cmeta.first_seq_id.saturating_add(cmeta.member_count) as usize).min(range_a_end);
            let mass_q = cluster_masses
                .get(cid.get() as usize)
                .copied()
                .unwrap_or(110);
            if cur_idx < cluster_end {
                push_mw_constant_mass_slice(
                    sel,
                    &seq_lens[cur_idx..cluster_end],
                    mass_q,
                    cur_id,
                    dir,
                );
                cur_idx = cluster_end;
            } else {
                cur_idx += 1;
            }
        }
    }

    if range.end > multi_end_usize {
        let b_start = range.start.max(multi_end_usize);
        let b_end = range.end.min(seq_lens.len());
        if b_start < b_end {
            let s_start = b_start - multi_end_usize;
            let s_end = b_end - multi_end_usize;
            let Ok(b_start_id) = u32::try_from(b_start) else {
                return;
            };
            if let Some(m_slice) = singleton_masses.get(s_start..s_end) {
                push_mw_slice(sel, &seq_lens[b_start..b_end], m_slice, b_start_id, dir);
            } else {
                push_mw_constant_mass_slice(sel, &seq_lens[b_start..b_end], 110, b_start_id, dir);
            }
        }
    }
}

#[inline]
fn push_mw_bitmap_constant_mass(
    sel: &mut TopKU64Selector,
    seq_lens: &[u16],
    bitmap: &RoaringBitmap,
    dir: SortDirection,
) {
    match classify_bitmap_scan(bitmap, seq_lens.len()) {
        BitmapScanStrategy::SingleContiguousRange { start_id, range } => {
            push_mw_constant_mass_slice(sel, &seq_lens[range], 110, start_id, dir);
        }
        BitmapScanStrategy::ContiguousRuns => {
            let mut it = bitmap.iter();
            while let Some(range_inc) = it.next_range() {
                let Some((start_id, range)) = clamp_inclusive_run(range_inc, seq_lens.len()) else {
                    break;
                };
                push_mw_constant_mass_slice(sel, &seq_lens[range], 110, start_id, dir);
            }
        }
        BitmapScanStrategy::SparseElements => {
            for raw_id in bitmap {
                let Some(&seq_len) = seq_lens.get(raw_id as usize) else {
                    break;
                };
                if !mw_can_beat_threshold(seq_len, dir, sel.threshold_primary_u32()) {
                    continue;
                }
                let mw = member_mw_deca_da(seq_len, 110);
                sel.push(dir.to_u16_primary(mw), raw_id);
            }
        }
    }
}

#[inline]
fn push_mw_bitmap(
    sel: &mut TopKU64Selector,
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    seq_lens: &[u16],
    soa_opt: Option<&SoaBiophysView<'_>>,
    bitmap: &RoaringBitmap,
    dir: SortDirection,
) {
    let Some(soa) = soa_opt else {
        push_mw_bitmap_constant_mass(sel, seq_lens, bitmap, dir);
        return;
    };
    let limit = seq_lens.len();
    let multi_end = view.header().multi_member_seq_end;
    let multi_end_usize = usize::try_from(multi_end).unwrap_or(usize::MAX);
    let cluster_masses = soa.cluster_mean_res_mass_q();
    let singleton_masses = soa.singleton_mean_res_mass_col();
    let mut cluster_cursor = 0usize;
    match classify_bitmap_scan(bitmap, limit) {
        BitmapScanStrategy::SingleContiguousRange { range, .. } => {
            push_mw_contiguous_run(
                sel,
                view,
                stride_first_seq,
                soa,
                range,
                dir,
                &mut cluster_cursor,
            );
        }
        BitmapScanStrategy::ContiguousRuns => {
            let mut it = bitmap.iter();
            while let Some(range_inc) = it.next_range() {
                let Some((_, range)) = clamp_inclusive_run(range_inc, limit) else {
                    break;
                };
                push_mw_contiguous_run(
                    sel,
                    view,
                    stride_first_seq,
                    soa,
                    range,
                    dir,
                    &mut cluster_cursor,
                );
            }
        }
        BitmapScanStrategy::SparseElements => {
            for raw_id in bitmap {
                let idx = raw_id as usize;
                if idx >= limit {
                    break;
                }
                let seq_len = seq_lens[idx];
                if !mw_can_beat_threshold(seq_len, dir, sel.threshold_primary_u32()) {
                    continue;
                }
                let mass_q = if idx < multi_end_usize {
                    resolve_multi_cluster_from(view, stride_first_seq, raw_id, &mut cluster_cursor)
                        .and_then(|(cid, _)| cluster_masses.get(cid.get() as usize).copied())
                        .unwrap_or(110)
                } else {
                    singleton_masses
                        .get(idx - multi_end_usize)
                        .copied()
                        .unwrap_or(110)
                };
                let mw = member_mw_deca_da(seq_len, mass_q);
                sel.push(dir.to_u16_primary(mw), raw_id);
            }
        }
    }
}

/// `MwAsc` / `MwDesc` using `seq_lens` (`2 B/seq`) + Range A `cluster_mean_res_mass_q` / Range B `singleton_mean_res_mass_col`
/// (`INV-SORT-PLANAR-2`, `INV-SORT-CONTIGUOUS-SLICE-6`, `INV-SORT-STRATA-DENSITY-7`, `INV-SORT-MW-STRATA-8`, `INV-SORT-ADAPTIVE-ITER-9`, `INV-SORT-U16-SIMD16-TAIL-14`, `INV-SOA-COL13-SINGLETON`).
fn collect_mw_selector(
    view: &PinnedIndexView<'_>,
    meta_idx: &MetadataIndex,
    stride_first_seq: &[u32],
    bitmap: &RoaringBitmap,
    dir: SortDirection,
    k: usize,
) -> TopKU64Selector {
    let seq_lens = view.seq_lens();
    let soa: Option<SoaBiophysView<'_>> = view.soa_biophys();

    let mut sel = TopKU64Selector::with_capacity(k);

    let is_contiguous = matches!(
        classify_bitmap_scan(bitmap, seq_lens.len()),
        BitmapScanStrategy::SingleContiguousRange { .. }
    );
    if should_use_length_strata(bitmap, seq_lens.len(), is_contiguous) {
        let buckets_iter: [LengthBucket; LengthBucket::COUNT] = if dir.is_desc() {
            let mut rev = LengthBucket::ALL;
            rev.reverse();
            rev
        } else {
            LengthBucket::ALL
        };
        let mut evaluated_strata = false;
        for bucket in buckets_iter {
            let best_bucket_primary = if dir.is_desc() {
                dir.to_u16_primary(member_mw_deca_da(bucket.max_len(), 255))
            } else {
                dir.to_u16_primary(member_mw_deca_da(bucket.min_len(), 0))
            };
            if best_bucket_primary > sel.threshold_primary_u32() {
                break;
            }
            let bucket_bm = meta_idx.bitmap_for_length_bucket(bucket);
            if bucket_bm.is_empty() {
                continue;
            }
            evaluated_strata = true;
            let stratum = bitmap & bucket_bm;
            if !stratum.is_empty() {
                push_mw_bitmap(
                    &mut sel,
                    view,
                    stride_first_seq,
                    seq_lens,
                    soa.as_ref(),
                    &stratum,
                    dir,
                );
                sel.tighten_threshold();
            }
        }
        if evaluated_strata {
            return sel;
        }
    }

    push_mw_bitmap(
        &mut sel,
        view,
        stride_first_seq,
        seq_lens,
        soa.as_ref(),
        bitmap,
        dir,
    );
    sel
}

fn select_mw_page(
    view: &PinnedIndexView<'_>,
    meta_idx: &MetadataIndex,
    stride_first_seq: &[u32],
    bitmap: &RoaringBitmap,
    dir: SortDirection,
    slice: SortPageSlice,
) -> Vec<u32> {
    collect_mw_selector(view, meta_idx, stride_first_seq, bitmap, dir, slice.k)
        .into_page(slice.offset, slice.take_count)
}

struct ClusterSizeDescScanState<'a> {
    multi_end: u64,
    seq_lens_len: usize,
    bm_iter: roaring::bitmap::Iter<'a>,
    peeked: Option<u32>,
    sel: TopKU64Selector,
    range_a_matches: usize,
}

impl ClusterSizeDescScanState<'_> {
    #[inline]
    fn eval_block(&mut self, block: ClusterDirView<'_>) -> bool {
        let seq_offsets = block.seq_offsets();
        for rel_idx in 0..block.len() {
            let Some(cur_raw) = self.peeked else {
                return false;
            };
            if u64::from(cur_raw) >= self.multi_end || cur_raw as usize >= self.seq_lens_len {
                return false;
            }
            let first_seq_id = seq_offsets[rel_idx];
            let range_end = seq_offsets[rel_idx + 1];
            let member_count = range_end - first_seq_id;
            let primary = !member_count;
            if cur_raw >= range_end {
                continue;
            }
            // Since `raw_id` is scanned in strictly ascending order, any cluster with
            // `primary >= sel.threshold_primary_u32()` cannot beat the existing `k` entries in `sel`.
            if primary >= self.sel.threshold_primary_u32() {
                self.bm_iter.advance_to(range_end);
                self.peeked = self.bm_iter.next();
                continue;
            }
            if cur_raw < first_seq_id {
                self.bm_iter.advance_to(first_seq_id);
                self.peeked = self.bm_iter.next();
            }
            while let Some(raw_id) = self.peeked {
                if raw_id >= range_end || (raw_id as usize) >= self.seq_lens_len {
                    break;
                }
                self.range_a_matches += 1;
                self.sel.push(primary, raw_id);
                if primary >= self.sel.threshold_primary_u32() {
                    self.bm_iter.advance_to(range_end);
                    self.peeked = self.bm_iter.next();
                    break;
                }
                self.peeked = self.bm_iter.next();
            }
        }
        true
    }
}

/// `ClusterSizeDesc` exploiting Range A (`0..num_multi_clusters`) vs Range B singletons (`INV-SORT-CLUSTER-5`, `INV-SORT-CLUSTER-STRIDE-GALLOP-15`, `INV-CLUSTER-SUPERBLOCK-1024`).
fn collect_cluster_size_desc_selector(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    superblocks: &[ClusterSuperblockSummary],
    bitmap: &RoaringBitmap,
    k: usize,
) -> TopKU64Selector {
    let clusters = view.clusters();
    let multi_end = view.header().multi_member_seq_end;
    let num_seqs = view.header().num_seqs;
    let seq_lens_len = view.seq_lens().len();
    let mut sel = TopKU64Selector::with_capacity(k);
    let mut range_a_matches = 0usize;

    let range_a_len = u32::try_from(multi_end)
        .map_or_else(|_| bitmap.len(), |end| bitmap.range_cardinality(0..end));
    let strategy = RangeAClusterScanStrategy::from_density(range_a_len, clusters.len());
    if strategy == RangeAClusterScanStrategy::LinearClusterDir && !clusters.is_empty() {
        // Dense scan: walk `clusters` directly and skip any cluster (or 1,024-cluster superblock)
        // whose `member_count` cannot beat `sel.threshold`.
        let mut bm_iter = bitmap.iter();
        let peeked: Option<u32> = bm_iter.next();
        let mut state = ClusterSizeDescScanState {
            multi_end,
            seq_lens_len,
            bm_iter,
            peeked,
            sel,
            range_a_matches: 0,
        };

        if superblocks.is_empty() {
            let _ = state.eval_block(clusters);
        } else {
            for (sb_idx, &sb) in superblocks.iter().enumerate() {
                let Some(cur_raw) = state.peeked else {
                    break;
                };
                if u64::from(cur_raw) >= multi_end || cur_raw as usize >= seq_lens_len {
                    break;
                }
                let start = sb_idx * CLUSTER_SUPERBLOCK_STEP;
                let end = (start + CLUSTER_SUPERBLOCK_STEP).min(clusters.len());
                let block = clusters.subslice(start..end);
                if !sb.max_member_count >= state.sel.threshold_primary_u32() {
                    if !block.is_empty() {
                        let block_end = block.seq_offsets()[block.len()];
                        if cur_raw < block_end {
                            state.bm_iter.advance_to(block_end);
                            state.peeked = state.bm_iter.next();
                        }
                    }
                    continue;
                }
                if !state.eval_block(block) {
                    break;
                }
            }
        }
        sel = state.sel;
        range_a_matches = state.range_a_matches;
    } else {
        // Sparse scan: drive Range A traversal from `bitmap`, advancing past rejected clusters in O(1).
        let mut cluster_cursor = 0usize;
        let mut bm_iter = bitmap.iter();
        while let Some(raw_id) = bm_iter.next() {
            if u64::from(raw_id) >= multi_end || (raw_id as usize) >= seq_lens_len {
                break;
            }
            let Some((_, cmeta)) =
                resolve_multi_cluster_from(view, stride_first_seq, raw_id, &mut cluster_cursor)
            else {
                continue;
            };
            let primary = !cmeta.member_count;
            let range_end = cmeta.first_seq_id.saturating_add(cmeta.member_count);
            if primary >= sel.threshold_primary_u32() {
                cluster_cursor = cluster_cursor.saturating_add(1);
                bm_iter.advance_to(range_end);
                continue;
            }
            range_a_matches += 1;
            sel.push(primary, raw_id);
            if primary >= sel.threshold_primary_u32() {
                cluster_cursor = cluster_cursor.saturating_add(1);
                bm_iter.advance_to(range_end);
            }
        }
    }

    // Only touch Range B singletons (`member_count == 1`) if Range A yielded fewer than `k` matches
    // or if `sel.threshold_primary_u32() >= !1`.
    if (range_a_matches < k || sel.threshold_primary_u32() >= !1u32)
        && multi_end < num_seqs
        && let Ok(start_u32) = u32::try_from(multi_end)
    {
        let needed_singletons = k;
        let mut s_iter = bitmap.iter();
        s_iter.advance_to(start_u32);
        for raw_id in s_iter.take(needed_singletons) {
            if u64::from(raw_id) >= num_seqs || (raw_id as usize) >= seq_lens_len {
                break;
            }
            sel.push(!1u32, raw_id);
        }
    }

    sel
}

fn select_cluster_size_desc_page(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    superblocks: &[ClusterSuperblockSummary],
    bitmap: &RoaringBitmap,
    slice: SortPageSlice,
) -> Vec<u32> {
    collect_cluster_size_desc_selector(view, stride_first_seq, superblocks, bitmap, slice.k)
        .into_page(slice.offset, slice.take_count)
}

/// `ClusterSizeAsc` exploiting Range B singletons (`member_count == 1`) and Range A skipping (`INV-SORT-CLUSTER-5`, `INV-SORT-CLUSTER-STRIDE-GALLOP-15`).
fn collect_cluster_size_asc_selector(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    bitmap: &RoaringBitmap,
    k: usize,
) -> TopKU64Selector {
    let clusters = view.clusters();
    let multi_end = view.header().multi_member_seq_end;
    let num_seqs = view.header().num_seqs;
    let seq_lens_len = view.seq_lens().len();
    let mut sel = TopKU64Selector::with_capacity(k);

    // 1. Scan Range A multi-member clusters first (skipping any cluster whose `member_count > threshold_primary`).
    let range_a_len = u32::try_from(multi_end)
        .map_or_else(|_| bitmap.len(), |end| bitmap.range_cardinality(0..end));
    let strategy = RangeAClusterScanStrategy::from_density(range_a_len, clusters.len());
    if strategy == RangeAClusterScanStrategy::LinearClusterDir && !clusters.is_empty() {
        let mut bm_iter = bitmap.iter();
        let mut peeked: Option<u32> = bm_iter.next();
        let seq_offsets = clusters.seq_offsets();

        for rel_idx in 0..clusters.len() {
            let Some(cur_raw) = peeked else {
                break;
            };
            if u64::from(cur_raw) >= multi_end || cur_raw as usize >= seq_lens_len {
                break;
            }
            let first_seq_id = seq_offsets[rel_idx];
            let range_end = seq_offsets[rel_idx + 1];
            let primary = range_end - first_seq_id;
            if cur_raw >= range_end {
                continue;
            }
            if primary >= sel.threshold_primary_u32() {
                bm_iter.advance_to(range_end);
                peeked = bm_iter.next();
                continue;
            }
            if cur_raw < first_seq_id {
                bm_iter.advance_to(first_seq_id);
                peeked = bm_iter.next();
            }
            while let Some(raw_id) = peeked {
                if raw_id >= range_end || (raw_id as usize) >= seq_lens_len {
                    break;
                }
                sel.push(primary, raw_id);
                if primary >= sel.threshold_primary_u32() {
                    bm_iter.advance_to(range_end);
                    peeked = bm_iter.next();
                    break;
                }
                peeked = bm_iter.next();
            }
        }
    } else {
        let mut cluster_cursor = 0usize;
        let mut bm_iter = bitmap.iter();
        while let Some(raw_id) = bm_iter.next() {
            if u64::from(raw_id) >= multi_end || (raw_id as usize) >= seq_lens_len {
                break;
            }
            let Some((_, cmeta)) =
                resolve_multi_cluster_from(view, stride_first_seq, raw_id, &mut cluster_cursor)
            else {
                continue;
            };
            let primary = cmeta.member_count;
            let range_end = cmeta.first_seq_id.saturating_add(cmeta.member_count);
            if primary >= sel.threshold_primary_u32() {
                cluster_cursor = cluster_cursor.saturating_add(1);
                bm_iter.advance_to(range_end);
                continue;
            }
            sel.push(primary, raw_id);
            if primary >= sel.threshold_primary_u32() {
                cluster_cursor = cluster_cursor.saturating_add(1);
                bm_iter.advance_to(range_end);
            }
        }
    }

    // 2. Append at most `k` Range B singletons (`member_count == 1`, ordered by `raw_id ASC`) in O(k) time!
    if multi_end < num_seqs
        && let Ok(start_u32) = u32::try_from(multi_end)
    {
        let mut s_iter = bitmap.iter();
        s_iter.advance_to(start_u32);
        for raw_id in s_iter.take(k) {
            if u64::from(raw_id) >= num_seqs || (raw_id as usize) >= seq_lens_len {
                break;
            }
            sel.push(1, raw_id);
        }
    }

    sel
}

fn select_cluster_size_asc_page(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    bitmap: &RoaringBitmap,
    slice: SortPageSlice,
) -> Vec<u32> {
    collect_cluster_size_asc_selector(view, stride_first_seq, bitmap, slice.k)
        .into_page(slice.offset, slice.take_count)
}

#[inline]
fn push_pro_pct_slice(
    hist: &mut TopKHist256,
    pro_slice: &[u8],
    len_slice: &[u16],
    start_id: u32,
    dir: SortDirection,
    min_possible_bucket: u8,
) -> bool {
    let n = pro_slice.len().min(len_slice.len());
    for i in 0..n {
        let bucket = dir.to_u8_bucket(member_pro_pct_q(pro_slice[i], len_slice[i]));
        if hist.is_full() && bucket > hist.cutoff_bucket() {
            continue;
        }
        let raw_id = start_id.saturating_add(u32::try_from(i).unwrap_or(u32::MAX));
        if hist.push(bucket, raw_id, min_possible_bucket) {
            return true;
        }
    }
    false
}

fn collect_pro_pct_hist(
    view: &PinnedIndexView<'_>,
    soa: &SoaBiophysView<'_>,
    bitmap: &RoaringBitmap,
    dir: SortDirection,
    k: usize,
) -> TopKHist256 {
    let pro_col = soa.column(BiophysicsColumnId::ProCount);
    let seq_lens = view.seq_lens();
    let limit = pro_col.len().min(seq_lens.len());
    let mut hist = TopKHist256::with_capacity(k);
    let min_possible_bucket = dir.to_u8_bucket(if dir.is_desc() { 200 } else { 0 });

    match classify_bitmap_scan(bitmap, limit) {
        BitmapScanStrategy::SingleContiguousRange { start_id, range } => {
            let _ = push_pro_pct_slice(
                &mut hist,
                &pro_col[range.clone()],
                &seq_lens[range],
                start_id,
                dir,
                min_possible_bucket,
            );
        }
        BitmapScanStrategy::ContiguousRuns => {
            let mut it = bitmap.iter();
            while let Some(range_inc) = it.next_range() {
                let Some((start_id, range)) = clamp_inclusive_run(range_inc, limit) else {
                    break;
                };
                if push_pro_pct_slice(
                    &mut hist,
                    &pro_col[range.clone()],
                    &seq_lens[range],
                    start_id,
                    dir,
                    min_possible_bucket,
                ) {
                    break;
                }
            }
        }
        BitmapScanStrategy::SparseElements => {
            for raw_id in bitmap {
                let idx = raw_id as usize;
                if idx >= limit {
                    break;
                }
                let bucket = dir.to_u8_bucket(member_pro_pct_q(pro_col[idx], seq_lens[idx]));
                if hist.is_full() && bucket > hist.cutoff_bucket() {
                    continue;
                }
                if hist.push(bucket, raw_id, min_possible_bucket) {
                    break;
                }
            }
        }
    }
    hist
}

fn select_pro_pct_page(
    view: &PinnedIndexView<'_>,
    bitmap: &RoaringBitmap,
    dir: SortDirection,
    slice: SortPageSlice,
) -> Vec<u32> {
    let num_seqs = view.header().num_seqs;
    let Some(soa) = view.soa_biophys() else {
        return bitmap
            .iter()
            .take_while(|&raw_id| u64::from(raw_id) < num_seqs)
            .skip(slice.offset)
            .take(slice.take_count)
            .collect();
    };
    collect_pro_pct_hist(view, &soa, bitmap, dir, slice.k).into_page(slice.offset, slice.take_count)
}

fn select_pro_pct_ranked_page(
    view: &PinnedIndexView<'_>,
    bitmap: &RoaringBitmap,
    dir: SortDirection,
    slice: SortPageSlice,
) -> Vec<RankedSeqId> {
    let num_seqs = view.header().num_seqs;
    let Some(soa) = view.soa_biophys() else {
        return bitmap
            .iter()
            .take_while(|&raw_id| u64::from(raw_id) < num_seqs)
            .skip(slice.offset)
            .take(slice.take_count)
            .map(|raw_seq_id| RankedSeqId {
                primary_rank: u32::MAX,
                raw_seq_id,
            })
            .collect();
    };
    collect_pro_pct_hist(view, &soa, bitmap, dir, slice.k)
        .into_ranked_page(slice.offset, slice.take_count)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct MultiSortCandidate {
    ranks: [u32; MAX_SORT_CHAIN_KEYS],
    raw_id: u32,
}

impl MultiSortCandidate {
    const MAX: Self = Self {
        ranks: [u32::MAX; MAX_SORT_CHAIN_KEYS],
        raw_id: u32::MAX,
    };
}

struct MultiKeyTopKSelector {
    k: usize,
    retain_ties: bool,
    max_retained: usize,
    cap: usize,
    threshold: MultiSortCandidate,
    buf: Vec<MultiSortCandidate>,
}

impl MultiKeyTopKSelector {
    fn with_capacity(k: usize, retain_ties: bool) -> Self {
        let max_retained = if retain_ties {
            k.saturating_add(500).max(512)
        } else {
            k
        };
        let cap = max_retained.saturating_mul(2).max(256);
        Self {
            k,
            retain_ties,
            max_retained,
            cap,
            threshold: MultiSortCandidate::MAX,
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn push(&mut self, cand: MultiSortCandidate) {
        if self.k == 0 {
            return;
        }
        if self.retain_ties {
            if cand.ranks > self.threshold.ranks
                || (self.buf.len() >= self.max_retained && cand >= self.threshold)
            {
                return;
            }
        } else if cand >= self.threshold {
            return;
        }
        self.buf.push(cand);
        if self.buf.len() >= self.cap {
            self.compact();
        }
    }

    fn compact(&mut self) {
        if self.buf.len() <= self.k {
            return;
        }
        self.buf.select_nth_unstable(self.k - 1);
        let kth = self.buf[self.k - 1];
        if self.retain_ties {
            let cutoff_ranks = kth.ranks;
            self.buf.retain(|c| c.ranks <= cutoff_ranks);
            if self.buf.len() > self.max_retained {
                self.buf.select_nth_unstable(self.max_retained - 1);
                self.threshold = self.buf[self.max_retained - 1];
                self.buf.truncate(self.max_retained);
            } else {
                self.threshold = MultiSortCandidate {
                    ranks: cutoff_ranks,
                    raw_id: u32::MAX,
                };
            }
        } else {
            self.threshold = kth;
            self.buf.truncate(self.k);
        }
    }

    fn into_sorted(mut self) -> Vec<MultiSortCandidate> {
        if self.buf.len() > self.k {
            self.compact();
        }
        self.buf.sort_unstable();
        self.buf
    }
}

#[inline]
fn eval_single_sort_rank(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    soa: Option<&SoaBiophysView<'_>>,
    key: FilterSortOrder,
    raw_id: u32,
    cluster_cursor: &mut usize,
) -> u32 {
    let idx = raw_id as usize;
    if let Some((col_id, dir)) = biophys_column_for_sort(key) {
        let Some(val) = soa.and_then(|s| s.column(col_id).get(idx).copied()) else {
            return u32::MAX;
        };
        return u32::from(dir.to_u8_bucket(val));
    }
    let seq_lens = view.seq_lens();
    match key {
        FilterSortOrder::SeqIdAsc => raw_id,
        FilterSortOrder::SeqIdDesc => !raw_id,
        FilterSortOrder::SeqLenAsc => seq_lens.get(idx).map_or(u32::MAX, |&l| u32::from(l)),
        FilterSortOrder::SeqLenDesc => seq_lens.get(idx).map_or(u32::MAX, |&l| u32::from(!l)),
        FilterSortOrder::ProPctAsc | FilterSortOrder::ProPctDesc => {
            let dir = if key == FilterSortOrder::ProPctDesc {
                SortDirection::Desc
            } else {
                SortDirection::Asc
            };
            let Some(pro) =
                soa.and_then(|s| s.column(BiophysicsColumnId::ProCount).get(idx).copied())
            else {
                return u32::MAX;
            };
            let seq_len = seq_lens.get(idx).copied().unwrap_or(1);
            let q = member_pro_pct_q(pro, seq_len);
            u32::from(dir.to_u8_bucket(q))
        }
        FilterSortOrder::TmHelicesAsc
        | FilterSortOrder::TmHelicesDesc
        | FilterSortOrder::CoiledCoilsAsc
        | FilterSortOrder::CoiledCoilsDesc => {
            let field = if matches!(
                key,
                FilterSortOrder::CoiledCoilsAsc | FilterSortOrder::CoiledCoilsDesc
            ) {
                TopologyField::CoiledCoils
            } else {
                TopologyField::TransmembraneHelices
            };
            let dir = if matches!(
                key,
                FilterSortOrder::TmHelicesDesc | FilterSortOrder::CoiledCoilsDesc
            ) {
                SortDirection::Desc
            } else {
                SortDirection::Asc
            };
            let Some(q) =
                soa.and_then(|s| s.column(BiophysicsColumnId::Topology).get(idx).copied())
            else {
                return u32::MAX;
            };
            u32::from(dir.to_u8_bucket(field.unpack(q)))
        }
        FilterSortOrder::PctIdAsc
        | FilterSortOrder::PctIdDesc
        | FilterSortOrder::CovDesc
        | FilterSortOrder::ClusterSizeAsc
        | FilterSortOrder::ClusterSizeDesc
        | FilterSortOrder::MwAsc
        | FilterSortOrder::MwDesc => {
            eval_cluster_or_mw_sort_rank(view, stride_first_seq, soa, key, raw_id, cluster_cursor)
        }
        _ => u32::MAX,
    }
}

#[inline]
fn eval_cluster_or_mw_sort_rank(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    soa: Option<&SoaBiophysView<'_>>,
    key: FilterSortOrder,
    raw_id: u32,
    cluster_cursor: &mut usize,
) -> u32 {
    let idx = raw_id as usize;
    let seq_lens = view.seq_lens();
    let multi_end = view.header().multi_member_seq_end;
    match key {
        FilterSortOrder::PctIdAsc | FilterSortOrder::PctIdDesc | FilterSortOrder::CovDesc => {
            let field = if key == FilterSortOrder::CovDesc {
                MemberSimilarityField::Coverage
            } else {
                MemberSimilarityField::PctId
            };
            let dir = if key == FilterSortOrder::PctIdAsc {
                SortDirection::Asc
            } else {
                SortDirection::Desc
            };
            let seq_dir = view.seq_dir();
            let member_col = field.member_column(&seq_dir);
            let val = eval_pct_id_or_cov_for_raw_id(
                view,
                stride_first_seq,
                member_col,
                multi_end,
                raw_id,
                cluster_cursor,
            )
            .unwrap_or(100);
            u32::from(dir.to_u8_bucket(val))
        }
        FilterSortOrder::ClusterSizeAsc | FilterSortOrder::ClusterSizeDesc => {
            let dir = if key == FilterSortOrder::ClusterSizeDesc {
                SortDirection::Desc
            } else {
                SortDirection::Asc
            };
            let mc = if u64::from(raw_id) < multi_end {
                resolve_multi_cluster_from(view, stride_first_seq, raw_id, cluster_cursor)
                    .map_or(1, |(_, m)| m.member_count)
            } else {
                1
            };
            dir.to_u32_primary(mc)
        }
        FilterSortOrder::MwAsc | FilterSortOrder::MwDesc => {
            let dir = if key == FilterSortOrder::MwDesc {
                SortDirection::Desc
            } else {
                SortDirection::Asc
            };
            let seq_len = seq_lens.get(idx).copied().unwrap_or(0);
            let multi_end_usize = usize::try_from(multi_end).unwrap_or(usize::MAX);
            let mass_q = soa
                .and_then(|s| {
                    if idx < multi_end_usize {
                        resolve_multi_cluster_from(view, stride_first_seq, raw_id, cluster_cursor)
                            .and_then(|(cid, _)| {
                                s.cluster_mean_res_mass_q().get(cid.get() as usize).copied()
                            })
                    } else {
                        s.singleton_mean_res_mass_col()
                            .get(idx - multi_end_usize)
                            .copied()
                    }
                })
                .unwrap_or(110);
            let mw = member_mw_deca_da(seq_len, mass_q);
            dir.to_u16_primary(mw)
        }
        _ => u32::MAX,
    }
}

fn collect_multi_key_selector(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    chain: FilterSortChain,
    k: usize,
) -> Vec<MultiSortCandidate> {
    let view = ctx.view;
    let soa = view.soa_biophys();
    let seq_lens_len = view.seq_lens().len();
    let keys = chain.as_slice();
    let retain_ties = chain.requires_materialized_refinement();
    let prefix_len = keys
        .iter()
        .position(|k_ord| k_ord.requires_materialized_refinement())
        .map_or(keys.len(), |idx| idx + 1);
    let mut sel = MultiKeyTopKSelector::with_capacity(k, retain_ties);
    let mut cursors = [0usize; MAX_SORT_CHAIN_KEYS];

    for raw_id in bitmap {
        if (raw_id as usize) >= seq_lens_len {
            break;
        }
        let r0 = eval_single_sort_rank(
            view,
            ctx.stride_first_seq,
            soa.as_ref(),
            keys[0],
            raw_id,
            &mut cursors[0],
        );
        if r0 > sel.threshold.ranks[0] {
            continue;
        }
        let mut ranks = [0u32; MAX_SORT_CHAIN_KEYS];
        ranks[0] = r0;
        for (i, &key) in keys[..prefix_len].iter().enumerate().skip(1) {
            ranks[i] = eval_single_sort_rank(
                view,
                ctx.stride_first_seq,
                soa.as_ref(),
                key,
                raw_id,
                &mut cursors[i],
            );
        }
        sel.push(MultiSortCandidate { ranks, raw_id });
    }
    sel.into_sorted()
}

pub(super) fn select_multi_key_candidate_band(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    chain: FilterSortChain,
    slice: SortPageSlice,
) -> (Vec<u32>, usize) {
    if slice.k == 0 || slice.take_count == 0 || bitmap.is_empty() {
        return (Vec::new(), 0);
    }
    let sorted = collect_multi_key_selector(ctx, bitmap, chain, slice.k);
    let end = slice
        .offset
        .saturating_add(slice.take_count)
        .min(sorted.len());
    if slice.offset >= end {
        return (Vec::new(), 0);
    }
    if !chain.requires_materialized_refinement() {
        return (
            sorted[slice.offset..end].iter().map(|c| c.raw_id).collect(),
            0,
        );
    }
    let min_ranks = sorted[slice.offset].ranks;
    let max_ranks = sorted[end - 1].ranks;
    let band_start = sorted[..=slice.offset].partition_point(|c| c.ranks < min_ranks);
    let band_end = sorted.partition_point(|c| c.ranks <= max_ranks);
    let rel_start = slice.offset - band_start;
    let band_ids = sorted[band_start..band_end]
        .iter()
        .map(|c| c.raw_id)
        .collect();
    (band_ids, rel_start)
}

pub(super) fn select_multi_key_sorted_ranked_page(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    chain: FilterSortChain,
    slice: SortPageSlice,
) -> Vec<RankedSeqId> {
    if slice.k == 0 || slice.take_count == 0 || bitmap.is_empty() {
        return Vec::new();
    }
    let sorted = collect_multi_key_selector(ctx, bitmap, chain, slice.k);
    let end = slice
        .offset
        .saturating_add(slice.take_count)
        .min(sorted.len());
    if slice.offset >= end {
        return Vec::new();
    }
    let band_end = if chain.requires_materialized_refinement() {
        let max_ranks = sorted[end - 1].ranks;
        sorted.partition_point(|c| c.ranks <= max_ranks)
    } else {
        end
    };
    sorted[slice.offset..band_end]
        .iter()
        .map(|c| RankedSeqId {
            primary_rank: c.ranks[0],
            raw_seq_id: c.raw_id,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_raw_id_range_detects_intervals_and_rejects_gaps() {
        let empty = RoaringBitmap::new();
        assert_eq!(contiguous_raw_id_range(&empty, 100), Some((0, 0..0)));

        let mut single = RoaringBitmap::new();
        single.insert(42);
        assert_eq!(contiguous_raw_id_range(&single, 100), Some((42, 42..43)));
        assert_eq!(contiguous_raw_id_range(&single, 10), Some((42, 10..10)));

        let mut iv = RoaringBitmap::new();
        iv.insert_range(100..250);
        assert_eq!(contiguous_raw_id_range(&iv, 500), Some((100, 100..250)));
        assert_eq!(contiguous_raw_id_range(&iv, 200), Some((100, 100..200)));

        iv.remove(150);
        assert_eq!(contiguous_raw_id_range(&iv, 500), None);
    }

    #[test]
    fn should_use_length_strata_respects_vault_size_contiguity_and_density() {
        let mut iv = RoaringBitmap::new();
        iv.insert_range(0..100_000);
        // Contiguous intervals or vaults with <= 4,194,304 sequences never use length strata:
        assert!(!should_use_length_strata(&iv, 100_000, true));
        assert!(!should_use_length_strata(&iv, 1_646_105, false));
        assert!(!should_use_length_strata(&iv, 10_000_000, true));

        // Non-contiguous bitmap covering >= 1/64 of a large vault uses length strata:
        let mut gapped = RoaringBitmap::new();
        gapped.insert_range(0..1_000_000);
        gapped.insert_range(2_000_000..2_568_494);
        assert!(should_use_length_strata(&gapped, 61_297_620, false));

        // Sparse non-contiguous bitmap (< 1/64 of vault) scans directly:
        let mut sparse_gapped = RoaringBitmap::new();
        sparse_gapped.insert_range(0..170_000);
        sparse_gapped.insert_range(1_000_000..1_170_775);
        assert!(!should_use_length_strata(
            &sparse_gapped,
            474_208_719,
            false
        ));
    }

    #[test]
    fn classify_bitmap_scan_distinguishes_contiguous_runs_from_sparse_bitmaps() {
        let mut iv = RoaringBitmap::new();
        iv.insert_range(10..500);
        assert!(matches!(
            classify_bitmap_scan(&iv, 1_000),
            BitmapScanStrategy::SingleContiguousRange {
                start_id: 10,
                range
            } if range == (10..500)
        ));

        let mut runs = RoaringBitmap::new();
        runs.insert_range(100..500);
        runs.insert_range(1_000..1_400);
        assert!(matches!(
            classify_bitmap_scan(&runs, 2_000),
            BitmapScanStrategy::ContiguousRuns
        ));

        // Clustered runs with span / len ~ 32 (like Pfam Seed, 16 < span/len <= 256)
        // must be classified as ContiguousRuns by the 8-run probe:
        let mut clustered = RoaringBitmap::new();
        for cluster_idx in 0..20u32 {
            let start = cluster_idx * 1_600;
            clustered.insert_range(start..start + 50);
        }
        assert!(matches!(
            classify_bitmap_scan(&clustered, 40_000),
            BitmapScanStrategy::ContiguousRuns
        ));

        let mut sparse = RoaringBitmap::new();
        for raw_id in (0..100_000u32).step_by(20) {
            sparse.insert(raw_id);
        }
        assert!(matches!(
            classify_bitmap_scan(&sparse, 100_000),
            BitmapScanStrategy::SparseElements
        ));
    }

    #[test]
    fn mw_can_beat_threshold_never_rejects_capable_sequence_lengths() {
        for seq_len in [1u16, 16, 64, 256, 1_024, 4_096, 16_384] {
            let max_actual = member_mw_deca_da(seq_len, 255);
            let min_actual = member_mw_deca_da(seq_len, 0);
            assert!(mw_can_beat_threshold(
                seq_len,
                SortDirection::Desc,
                u32::from(!max_actual)
            ));
            assert!(mw_can_beat_threshold(
                seq_len,
                SortDirection::Asc,
                u32::from(min_actual)
            ));
        }
    }

    #[test]
    fn push_planar_biophys_slice_simd_cutoff_matches_scalar_hist() {
        let mut col = vec![128u8; 512];
        col[3] = 5;
        col[67] = 2;
        col[199] = 250;
        col[411] = 254;
        for dir in SortDirection::ALL {
            let mut h_simd = TopKHist256::with_capacity(10);
            push_planar_biophys_slice(&mut h_simd, &col, 1_000, dir, 0);

            let mut h_ref = TopKHist256::with_capacity(10);
            for (i, &val) in col.iter().enumerate() {
                h_ref.push(dir.to_u8_bucket(val), 1_000 + u32::try_from(i).unwrap(), 0);
            }
            assert_eq!(h_simd.into_page(0, 10), h_ref.into_page(0, 10));
        }
    }

    #[test]
    fn push_seq_len_and_mw_slice_simd_cutoff_matches_scalar() {
        let mut lens = vec![150u16; 512];
        lens[5] = 12;
        lens[77] = 8;
        lens[213] = 2_400;
        lens[399] = 4_800;
        let mut masses = vec![103u8; 512];
        masses[5] = 40;
        masses[213] = 220;
        let uniform_masses = vec![110u8; 512];

        for dir in SortDirection::ALL {
            let mut s_simd = TopKU64Selector::with_capacity(10);
            push_seq_len_slice(&mut s_simd, &lens, 500, dir);
            let mut s_ref = TopKU64Selector::with_capacity(10);
            push_seq_len_scalar(&mut s_ref, &lens, 500, dir);
            assert_eq!(s_simd.into_page(0, 10), s_ref.into_page(0, 10));

            let mut mw_simd = TopKU64Selector::with_capacity(10);
            push_mw_slice(&mut mw_simd, &lens, &masses, 500, dir);
            let mut mw_ref = TopKU64Selector::with_capacity(10);
            push_mw_scalar(&mut mw_ref, &lens, &masses, 500, dir);
            assert_eq!(mw_simd.into_page(0, 10), mw_ref.into_page(0, 10));

            let mut mw_const = TopKU64Selector::with_capacity(10);
            push_mw_constant_mass_slice(&mut mw_const, &lens, 110, 500, dir);
            let mut mw_const_ref = TopKU64Selector::with_capacity(10);
            push_mw_slice(&mut mw_const_ref, &lens, &uniform_masses, 500, dir);
            assert_eq!(mw_const.into_page(0, 10), mw_const_ref.into_page(0, 10));
        }

        // Also verify 16-element SIMD tail loops on medium slices (lengths 16..63 and 64 + 16..63):
        for test_len in [8usize, 16, 23, 32, 47, 48, 63, 80, 95, 111] {
            let sub_lens = &lens[..test_len];
            let sub_masses = &masses[..test_len];
            let sub_uniform = &uniform_masses[..test_len];
            for dir in SortDirection::ALL {
                let mut h_simd = TopKHist256::with_capacity(5);
                push_planar_biophys_slice(&mut h_simd, sub_masses, 200, dir, 0);
                let mut h_ref = TopKHist256::with_capacity(5);
                push_planar_biophys_scalar(&mut h_ref, sub_masses, 200, dir, 0);
                assert_eq!(h_simd.into_page(0, 5), h_ref.into_page(0, 5));

                let mut s_simd = TopKU64Selector::with_capacity(5);
                push_seq_len_slice(&mut s_simd, sub_lens, 200, dir);
                let mut s_ref = TopKU64Selector::with_capacity(5);
                push_seq_len_scalar(&mut s_ref, sub_lens, 200, dir);
                assert_eq!(s_simd.into_page(0, 5), s_ref.into_page(0, 5));

                let mut mw_simd = TopKU64Selector::with_capacity(5);
                push_mw_slice(&mut mw_simd, sub_lens, sub_masses, 200, dir);
                let mut mw_ref = TopKU64Selector::with_capacity(5);
                push_mw_scalar(&mut mw_ref, sub_lens, sub_masses, 200, dir);
                assert_eq!(mw_simd.into_page(0, 5), mw_ref.into_page(0, 5));

                let mut mw_const = TopKU64Selector::with_capacity(5);
                push_mw_constant_mass_slice(&mut mw_const, sub_lens, 110, 200, dir);
                let mut mw_const_ref = TopKU64Selector::with_capacity(5);
                push_mw_slice(&mut mw_const_ref, sub_lens, sub_uniform, 200, dir);
                assert_eq!(mw_const.into_page(0, 5), mw_const_ref.into_page(0, 5));
            }
        }
    }

    #[test]
    fn cluster_size_desc_superblock_skipping_parity() {
        use pvault_core::types::RawClusterDecodeMeta;

        let mut clusters = Vec::with_capacity(2_048);
        let mut seq_offsets = Vec::with_capacity(2_049);
        let mut centroid_lens = Vec::with_capacity(2_048);
        let mut decode_meta = Vec::with_capacity(2_048);
        let mut cur_seq = 0u32;
        for i in 0..2_048u32 {
            let member_count = if i == 10 {
                50
            } else if i == 1_500 {
                40
            } else {
                2
            };
            seq_offsets.push(cur_seq);
            centroid_lens.push(100);
            decode_meta.push(RawClusterDecodeMeta::default());
            clusters.push(RawClusterMeta {
                first_seq_id: cur_seq,
                member_count,
                centroid_len: 100,
                delta_shard_id: 0,
                delta_block_len: 0,
                delta_block_offset: 0,
                centroid_data_offset: 0,
            });
            cur_seq += member_count;
        }
        seq_offsets.push(cur_seq);
        let delta_checkpoints = vec![0u64; 2_048usize.div_ceil(64)];
        let cluster_view = ClusterDirView::new(
            &seq_offsets,
            &centroid_lens,
            &decode_meta,
            &delta_checkpoints,
            &[],
        );
        let multi_end = u64::from(cur_seq);
        let seq_lens_len = cur_seq as usize;
        let superblocks: Vec<ClusterSuperblockSummary> = clusters
            .chunks(CLUSTER_SUPERBLOCK_STEP)
            .map(ClusterSuperblockSummary::from_cluster_chunk)
            .collect();

        let mut bm = RoaringBitmap::new();
        bm.insert_range(0..cur_seq);

        let run_scan = |sbs: &[ClusterSuperblockSummary]| -> Vec<u32> {
            let mut bm_iter = bm.iter();
            let peeked = bm_iter.next();
            let mut state = ClusterSizeDescScanState {
                multi_end,
                seq_lens_len,
                bm_iter,
                peeked,
                sel: TopKU64Selector::with_capacity(25),
                range_a_matches: 0,
            };
            if sbs.is_empty() {
                let _ = state.eval_block(cluster_view);
            } else {
                for (sb_idx, &sb) in sbs.iter().enumerate() {
                    let Some(cur_raw) = state.peeked else {
                        break;
                    };
                    if u64::from(cur_raw) >= state.multi_end
                        || cur_raw as usize >= state.seq_lens_len
                    {
                        break;
                    }
                    let start = sb_idx * CLUSTER_SUPERBLOCK_STEP;
                    let end = (start + CLUSTER_SUPERBLOCK_STEP).min(cluster_view.len());
                    let block = cluster_view.subslice(start..end);
                    if !sb.max_member_count >= state.sel.threshold_primary_u32() {
                        if !block.is_empty() {
                            let block_end = block.seq_offsets()[block.len()];
                            if cur_raw < block_end {
                                state.bm_iter.advance_to(block_end);
                                state.peeked = state.bm_iter.next();
                            }
                        }
                        continue;
                    }
                    if !state.eval_block(block) {
                        break;
                    }
                }
            }
            state.sel.into_page(0, 25)
        };

        assert_eq!(run_scan(&superblocks), run_scan(&[]));
    }
}
