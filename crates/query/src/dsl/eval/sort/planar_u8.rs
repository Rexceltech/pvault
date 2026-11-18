//! Planar `1 B/seq` `SoaBiophysView` column, bit-packed topology, and proline-% top-$K$ histogram kernels.

use pvault_core::biophysics::{
    SoaBiophysView, eval_u8_range_mask16_exact, eval_u8_range_mask64_exact, member_pro_pct_q,
};
use pvault_core::sort::{TopKHist256, TopKU64Selector};
use pvault_core::types::{
    BiophysicsColumnId, TOPOLOGY_CC_SENTINEL, TOPOLOGY_TM_SENTINEL, unpack_topology_cc,
    unpack_topology_tm,
};
use pvault_storage::format::PinnedIndexView;
use roaring::RoaringBitmap;

use super::{
    BitmapScanStrategy, SortDirection, SortDomainBounds, clamp_inclusive_run, classify_bitmap_scan,
};
use crate::dsl::ast::FilterSortOrder;

/// Bit-packed 4-bit `BiophysicsColumnId::Topology` sub-field selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TopologyField {
    TransmembraneHelices,
    CoiledCoils,
}

impl TopologyField {
    #[inline]
    #[must_use]
    pub(super) const fn unpack(self, packed_topology: u8) -> u8 {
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

#[inline]
pub(super) const fn topology_field_for_sort(
    sort: FilterSortOrder,
) -> Option<(TopologyField, SortDirection)> {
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

#[inline]
pub(super) fn push_planar_biophys_scalar(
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
pub(super) fn push_planar_biophys_slice(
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
pub(super) fn collect_planar_biophys_u8_hist(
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

pub(in crate::dsl::eval) fn push_planar_biophys_bitmap_into_u64_selector(
    soa: &SoaBiophysView<'_>,
    bitmap: &RoaringBitmap,
    col_id: BiophysicsColumnId,
    dir: SortDirection,
    bounds: SortDomainBounds,
    k: usize,
    selector: &mut TopKU64Selector,
) {
    let ranked =
        collect_planar_biophys_u8_hist(soa, bitmap, col_id, dir, bounds, k).into_ranked_page(0, k);
    for r in ranked {
        selector.push(r.primary_rank, r.raw_seq_id);
    }
    selector.tighten_threshold();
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

pub(super) fn collect_topology_component_u8_hist(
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

pub(super) fn collect_pro_pct_hist(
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
