//! Planar `1 B/seq` `SoaBiophysView` column, `PVOVF1` overflow-first exact top-$K$, bit-packed
//! topology, and proline/cysteine-% histogram kernels (`INV-DSL-OVERFLOW-EXACT-2`).

use pvault_core::biophysics::{
    BiophysOverflowView, SoaBiophysView, eval_u8_range_mask16_exact, eval_u8_range_mask64_exact,
    member_pro_pct_q,
};
use pvault_core::sort::{RankedSeqId, TopKHist256, TopKU64Selector};
use pvault_core::types::{
    BiophysicsColumnId, TOPOLOGY_CC_SENTINEL, TOPOLOGY_IDR_SENTINEL, TOPOLOGY_TM_SENTINEL,
    unpack_topology_cc, unpack_topology_tm,
};
use pvault_storage::format::PinnedIndexView;
use roaring::RoaringBitmap;

use super::{
    BitmapScanStrategy, SortDirection, SortDomainBounds, clamp_inclusive_run, classify_bitmap_scan,
};
use crate::dsl::ast::FilterSortOrder;

/// Maximum sentinel-bucket candidates collected for Rayon exact refinement on pre-`PVOVF1`
/// legacy vaults (`INV-DSL-OVERFLOW-LEGACY-CONTINUITY-3`).
pub(in crate::dsl::eval) const LEGACY_SENTINEL_REFINE_CAP: usize = 8_192;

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

/// Closed 6-variant ADT for capped `1 B/seq` and 4-bit topology columns backed by `PVOVF1`
/// (`INV-DSL-OVERFLOW-EXACT-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in crate::dsl::eval) enum OverflowSortSpec {
    Cys = 0,
    LongestIdr = 1,
    A280 = 2,
    Charge = 3,
    TmHelices = 4,
    CoiledCoils = 5,
}

/// Order-preserving `i32 -> u32` bias for `charge_x10` (`i32::MIN => 0`, `0 => 0x8000_0000`).
#[inline]
#[must_use]
pub(in crate::dsl::eval) const fn biased_charge_x10(charge_x10: i32) -> u32 {
    charge_x10.cast_unsigned() ^ 0x8000_0000
}

/// Computes exact quantized `0..=200` (`0.5%` step) residue percentage from an exact `u16` count.
#[inline]
#[must_use]
pub(super) fn exact_residue_pct_q(count: u16, seq_len: u16) -> u8 {
    if count == 0 || seq_len == 0 {
        return 0;
    }
    let pct = (f32::from(count) * 100.0) / f32::from(seq_len);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to finite [0.0, 200.0] before casting to u8"
    )]
    let q = (pct * 2.0).round().clamp(0.0, 200.0) as u8;
    q
}

impl OverflowSortSpec {
    #[inline]
    #[must_use]
    pub(super) const fn from_biophys_col(col_id: BiophysicsColumnId) -> Option<Self> {
        match col_id {
            BiophysicsColumnId::CysCount => Some(Self::Cys),
            BiophysicsColumnId::LongestIdr => Some(Self::LongestIdr),
            BiophysicsColumnId::Uv280Extinction => Some(Self::A280),
            BiophysicsColumnId::NetChargePh74 => Some(Self::Charge),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub(in crate::dsl::eval) const fn from_filter_sort_order(
        sort: FilterSortOrder,
    ) -> Option<(Self, SortDirection)> {
        match sort {
            FilterSortOrder::CysCountAsc => Some((Self::Cys, SortDirection::Asc)),
            FilterSortOrder::CysCountDesc => Some((Self::Cys, SortDirection::Desc)),
            FilterSortOrder::LongestIdrAsc => Some((Self::LongestIdr, SortDirection::Asc)),
            FilterSortOrder::LongestIdrDesc => Some((Self::LongestIdr, SortDirection::Desc)),
            FilterSortOrder::A280Asc => Some((Self::A280, SortDirection::Asc)),
            FilterSortOrder::A280Desc => Some((Self::A280, SortDirection::Desc)),
            FilterSortOrder::ChargeAsc => Some((Self::Charge, SortDirection::Asc)),
            FilterSortOrder::ChargeDesc => Some((Self::Charge, SortDirection::Desc)),
            FilterSortOrder::TmHelicesAsc => Some((Self::TmHelices, SortDirection::Asc)),
            FilterSortOrder::TmHelicesDesc => Some((Self::TmHelices, SortDirection::Desc)),
            FilterSortOrder::CoiledCoilsAsc => Some((Self::CoiledCoils, SortDirection::Asc)),
            FilterSortOrder::CoiledCoilsDesc => Some((Self::CoiledCoils, SortDirection::Desc)),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub(in crate::dsl::eval) const fn is_raw_u8_sentinel(self, raw_u8: u8) -> bool {
        match self {
            Self::Cys | Self::A280 => raw_u8 == u8::MAX,
            Self::LongestIdr => raw_u8 == TOPOLOGY_IDR_SENTINEL,
            Self::Charge => raw_u8 <= 1 || raw_u8 == u8::MAX,
            Self::TmHelices => raw_u8 == TOPOLOGY_TM_SENTINEL,
            Self::CoiledCoils => raw_u8 == TOPOLOGY_CC_SENTINEL,
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn has_head_overflow(self, dir: SortDirection) -> bool {
        dir.is_desc() || matches!(self, Self::Charge)
    }

    #[inline]
    #[must_use]
    const fn tail_sentinel_bucket(self, dir: SortDirection) -> Option<u8> {
        match (self, dir) {
            (Self::Cys | Self::LongestIdr | Self::A280 | Self::Charge, SortDirection::Asc) => {
                Some(u8::MAX)
            }
            (Self::TmHelices, SortDirection::Asc) => Some(TOPOLOGY_TM_SENTINEL),
            (Self::CoiledCoils, SortDirection::Asc) => Some(TOPOLOGY_CC_SENTINEL),
            (Self::Charge, SortDirection::Desc) => Some(254),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn is_head_raw_u8_sentinel(self, raw_u8: u8, dir: SortDirection) -> bool {
        match (self, dir) {
            (Self::Charge, SortDirection::Asc) => raw_u8 <= 1,
            (Self::Charge | Self::Cys | Self::A280, SortDirection::Desc) => raw_u8 == u8::MAX,
            (Self::LongestIdr, SortDirection::Desc) => raw_u8 == TOPOLOGY_IDR_SENTINEL,
            (Self::TmHelices, SortDirection::Desc) => raw_u8 >= TOPOLOGY_TM_SENTINEL,
            (Self::CoiledCoils, SortDirection::Desc) => raw_u8 >= TOPOLOGY_CC_SENTINEL,
            _ => false,
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn is_tail_raw_u8_sentinel(self, raw_u8: u8, dir: SortDirection) -> bool {
        match (self, dir) {
            (Self::Charge, SortDirection::Desc) => raw_u8 <= 1,
            (Self::Charge | Self::Cys | Self::A280, SortDirection::Asc) => raw_u8 == u8::MAX,
            (Self::LongestIdr, SortDirection::Asc) => raw_u8 == TOPOLOGY_IDR_SENTINEL,
            (Self::TmHelices, SortDirection::Asc) => raw_u8 >= TOPOLOGY_TM_SENTINEL,
            (Self::CoiledCoils, SortDirection::Asc) => raw_u8 >= TOPOLOGY_CC_SENTINEL,
            _ => false,
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn is_head_bucket_sentinel(self, bucket: u8, dir: SortDirection) -> bool {
        let raw_u8 = if dir.is_desc() { !bucket } else { bucket };
        self.is_head_raw_u8_sentinel(raw_u8, dir)
    }

    #[inline]
    #[must_use]
    pub(super) const fn is_tail_bucket_sentinel(self, bucket: u8, dir: SortDirection) -> bool {
        let raw_u8 = if dir.is_desc() { !bucket } else { bucket };
        self.is_tail_raw_u8_sentinel(raw_u8, dir)
    }

    #[inline]
    #[must_use]
    pub(super) const fn is_bucket_sentinel(self, bucket: u8, dir: SortDirection) -> bool {
        let raw_u8 = if dir.is_desc() { !bucket } else { bucket };
        self.is_raw_u8_sentinel(raw_u8)
    }

    /// Lifts a base `u8` (or unpacked 4-bit topology) value into the unified vault-independent
    /// `u32` sort rank domain (`INV-DSL-OVERFLOW-EXACT-2`).
    #[inline]
    #[must_use]
    pub(in crate::dsl::eval) const fn lift_base_u8_to_unified_rank(
        self,
        raw_u8: u8,
        dir: SortDirection,
    ) -> u32 {
        match self {
            Self::Cys | Self::LongestIdr => {
                let v = raw_u8 as u16;
                match dir {
                    SortDirection::Asc => v as u32,
                    SortDirection::Desc => (!v) as u32,
                }
            }
            Self::TmHelices | Self::CoiledCoils => match dir {
                SortDirection::Asc => raw_u8 as u32,
                SortDirection::Desc => (!raw_u8) as u32,
            },
            Self::A280 => {
                let v = (raw_u8 as u16) * 2;
                match dir {
                    SortDirection::Asc => v as u32,
                    SortDirection::Desc => (!v) as u32,
                }
            }
            Self::Charge => {
                let q_i8 = (raw_u8 ^ 0x80).cast_signed();
                let biased = biased_charge_x10((q_i8 as i32) * 5);
                match dir {
                    SortDirection::Asc => biased,
                    SortDirection::Desc => !biased,
                }
            }
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn lift_hist_bucket_to_unified_rank(
        self,
        bucket: u8,
        dir: SortDirection,
    ) -> u32 {
        let raw_u8 = if dir.is_desc() { !bucket } else { bucket };
        self.lift_base_u8_to_unified_rank(raw_u8, dir)
    }

    #[inline]
    #[must_use]
    pub(in crate::dsl::eval) fn lookup_unified_rank_from_overflow(
        self,
        ovf: &BiophysOverflowView<'_>,
        raw_id: u32,
        dir: SortDirection,
    ) -> Option<u32> {
        match self {
            Self::Cys => ovf.lookup_cys(raw_id).map(|v| dir.to_u16_primary(v)),
            Self::LongestIdr => ovf
                .lookup_longest_idr(raw_id)
                .map(|v| dir.to_u16_primary(v)),
            Self::A280 => ovf.lookup_a280_x100(raw_id).map(|v| dir.to_u16_primary(v)),
            Self::TmHelices => ovf
                .lookup_tm_helices(raw_id)
                .map(|v| u32::from(dir.to_u8_bucket(v))),
            Self::CoiledCoils => ovf
                .lookup_coiled_coils(raw_id)
                .map(|v| u32::from(dir.to_u8_bucket(v))),
            Self::Charge => ovf.lookup_charge_x10(raw_id).map(|v| {
                let biased = biased_charge_x10(v);
                match dir {
                    SortDirection::Asc => biased,
                    SortDirection::Desc => !biased,
                }
            }),
        }
    }

    #[inline]
    #[must_use]
    fn raw_u8_at(self, soa: &SoaBiophysView<'_>, idx: usize) -> Option<u8> {
        match self {
            Self::Cys => soa.column(BiophysicsColumnId::CysCount).get(idx).copied(),
            Self::LongestIdr => soa.column(BiophysicsColumnId::LongestIdr).get(idx).copied(),
            Self::A280 => soa
                .column(BiophysicsColumnId::Uv280Extinction)
                .get(idx)
                .copied(),
            Self::Charge => soa
                .column(BiophysicsColumnId::NetChargePh74)
                .get(idx)
                .copied(),
            Self::TmHelices => soa
                .column(BiophysicsColumnId::Topology)
                .get(idx)
                .map(|&q| unpack_topology_tm(q)),
            Self::CoiledCoils => soa
                .column(BiophysicsColumnId::Topology)
                .get(idx)
                .map(|&q| unpack_topology_cc(q)),
        }
    }
}

/// Computes the exact minimum possible unified `u32` primary rank for a `BiophysicsColumnId`
/// given tightened `SortDomainBounds` (`INV-DSL-OVERFLOW-EXACT-2`, `OR` Top-$K$ pruning).
#[inline]
#[must_use]
pub(in crate::dsl::eval) const fn min_possible_unified_rank(
    col_id: BiophysicsColumnId,
    dir: SortDirection,
    bounds: SortDomainBounds,
) -> u32 {
    if bounds.min_raw_u8 > bounds.max_raw_u8 {
        return 0;
    }
    let Some(spec) = OverflowSortSpec::from_biophys_col(col_id) else {
        return bounds.min_possible_bucket(dir) as u32;
    };
    match (spec, dir) {
        (OverflowSortSpec::Charge, SortDirection::Asc) => {
            if bounds.min_raw_u8 <= 1 {
                0
            } else if bounds.min_raw_u8 == u8::MAX {
                biased_charge_x10(632)
            } else {
                spec.lift_base_u8_to_unified_rank(bounds.min_raw_u8, SortDirection::Asc)
            }
        }
        (OverflowSortSpec::Charge, SortDirection::Desc) => {
            if bounds.max_raw_u8 == u8::MAX {
                0
            } else if bounds.max_raw_u8 <= 1 {
                !biased_charge_x10(-632)
            } else {
                spec.lift_base_u8_to_unified_rank(bounds.max_raw_u8, SortDirection::Desc)
            }
        }
        (
            OverflowSortSpec::A280 | OverflowSortSpec::Cys | OverflowSortSpec::LongestIdr,
            SortDirection::Desc,
        ) => {
            if bounds.max_raw_u8 == u8::MAX {
                0
            } else {
                spec.lift_base_u8_to_unified_rank(bounds.max_raw_u8, SortDirection::Desc)
            }
        }
        (OverflowSortSpec::A280, SortDirection::Asc) => {
            if bounds.min_raw_u8 == u8::MAX {
                509
            } else {
                spec.lift_base_u8_to_unified_rank(bounds.min_raw_u8, SortDirection::Asc)
            }
        }
        (OverflowSortSpec::Cys | OverflowSortSpec::LongestIdr, SortDirection::Asc) => {
            spec.lift_base_u8_to_unified_rank(bounds.min_raw_u8, SortDirection::Asc)
        }
        _ => bounds.min_possible_bucket(dir) as u32,
    }
}

/// Visits every `(raw_id, val)` in a strictly ascending `PVOVF1` planar slice whose `raw_id`
/// belongs to `bitmap`, choosing galloping vs. linear scan by relative cardinality.
pub(super) fn for_each_matched_ovf_entry<T: Copy>(
    ids: &[u32],
    vals: &[T],
    bitmap: &RoaringBitmap,
    mut on_match: impl FnMut(u32, T),
) {
    let n = ids.len().min(vals.len());
    if n == 0 || bitmap.is_empty() {
        return;
    }
    let ids = &ids[..n];
    let vals = &vals[..n];
    if bitmap.len().saturating_mul(8) < n as u64 {
        let mut cursor = 0usize;
        for raw_id in bitmap {
            if cursor >= n {
                break;
            }
            let rem = &ids[cursor..];
            if rem[0] > raw_id {
                continue;
            }
            let rel = gallop_u32_slice(rem, raw_id);
            cursor += rel;
            if cursor < n && ids[cursor] == raw_id {
                on_match(raw_id, vals[cursor]);
                cursor += 1;
            }
        }
    } else {
        for (&raw_id, &val) in ids.iter().zip(vals.iter()) {
            if bitmap.contains(raw_id) {
                on_match(raw_id, val);
            }
        }
    }
}

#[inline]
fn gallop_u32_slice(rem: &[u32], target: u32) -> usize {
    if rem.is_empty() || rem[0] >= target {
        return 0;
    }
    let mut step = 1usize;
    let mut lo = 0usize;
    while step < rem.len() && rem[step] < target {
        lo = step;
        step <<= 1;
    }
    let hi = step.min(rem.len());
    lo + 1 + rem[lo + 1..hi].partition_point(|&x| x < target)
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

/// Planar `1 B/seq` `SoaBiophysView` column scan + 256-bucket L1 histogram ratchet.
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

fn push_non_sentinel_planar_into_hist(
    col: &[u8],
    bitmap: &RoaringBitmap,
    spec: OverflowSortSpec,
    dir: SortDirection,
    k: usize,
) -> TopKHist256 {
    let mut hist = TopKHist256::with_capacity(k);
    let min_bucket = match (spec, dir) {
        (OverflowSortSpec::Charge, SortDirection::Asc) => 2,
        (
            OverflowSortSpec::Charge
            | OverflowSortSpec::Cys
            | OverflowSortSpec::LongestIdr
            | OverflowSortSpec::A280,
            SortDirection::Desc,
        ) => 1,
        _ => 0,
    };
    let mut push_one = |raw_id: u32, val: u8| -> bool {
        if spec.is_raw_u8_sentinel(val) {
            return false;
        }
        let bucket = dir.to_u8_bucket(val);
        if hist.is_full() && bucket > hist.cutoff_bucket() {
            return false;
        }
        hist.push(bucket, raw_id, min_bucket)
    };
    match classify_bitmap_scan(bitmap, col.len()) {
        BitmapScanStrategy::SingleContiguousRange { start_id, range } => {
            for (raw_id, &val) in (start_id..).zip(&col[range]) {
                if push_one(raw_id, val) {
                    break;
                }
            }
        }
        BitmapScanStrategy::ContiguousRuns => {
            let mut it = bitmap.iter();
            'runs: while let Some(range_inc) = it.next_range() {
                let Some((start_id, range)) = clamp_inclusive_run(range_inc, col.len()) else {
                    break;
                };
                for (raw_id, &val) in (start_id..).zip(&col[range]) {
                    if push_one(raw_id, val) {
                        break 'runs;
                    }
                }
            }
        }
        BitmapScanStrategy::SparseElements => {
            for raw_id in bitmap {
                let Some(&val) = col.get(raw_id as usize) else {
                    break;
                };
                if push_one(raw_id, val) {
                    break;
                }
            }
        }
    }
    hist
}

fn push_non_sentinel_topology_into_hist(
    col: &[u8],
    bitmap: &RoaringBitmap,
    field: TopologyField,
    dir: SortDirection,
    k: usize,
) -> TopKHist256 {
    let sentinel = field.max_domain_value();
    let min_bucket = match dir {
        SortDirection::Asc => 0,
        SortDirection::Desc => !(sentinel - 1),
    };
    let mut hist = TopKHist256::with_capacity(k);
    let mut push_one = |raw_id: u32, packed: u8| -> bool {
        let unpacked = field.unpack(packed);
        if unpacked == sentinel {
            return false;
        }
        let bucket = dir.to_u8_bucket(unpacked);
        if hist.is_full() && bucket > hist.cutoff_bucket() {
            return false;
        }
        hist.push(bucket, raw_id, min_bucket)
    };
    match classify_bitmap_scan(bitmap, col.len()) {
        BitmapScanStrategy::SingleContiguousRange { start_id, range } => {
            for (raw_id, &packed) in (start_id..).zip(&col[range]) {
                if push_one(raw_id, packed) {
                    break;
                }
            }
        }
        BitmapScanStrategy::ContiguousRuns => {
            let mut it = bitmap.iter();
            'runs: while let Some(range_inc) = it.next_range() {
                let Some((start_id, range)) = clamp_inclusive_run(range_inc, col.len()) else {
                    break;
                };
                for (raw_id, &packed) in (start_id..).zip(&col[range]) {
                    if push_one(raw_id, packed) {
                        break 'runs;
                    }
                }
            }
        }
        BitmapScanStrategy::SparseElements => {
            for raw_id in bitmap {
                let Some(&packed) = col.get(raw_id as usize) else {
                    break;
                };
                if push_one(raw_id, packed) {
                    break;
                }
            }
        }
    }
    hist
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ChargeOverflowFilter {
    All = 0,
    HeadOnly = 1,
    TailOnly = 2,
}

fn push_ovf_table_into_selector(
    ovf: &BiophysOverflowView<'_>,
    bitmap: &RoaringBitmap,
    spec: OverflowSortSpec,
    dir: SortDirection,
    charge_filter: ChargeOverflowFilter,
    sel: &mut TopKU64Selector,
) -> usize {
    let mut matched_cnt = 0usize;
    match spec {
        OverflowSortSpec::Cys => {
            let (ids, vals) = ovf.cys_entries();
            for_each_matched_ovf_entry(ids, vals, bitmap, |raw_id, v| {
                matched_cnt += 1;
                sel.push(dir.to_u16_primary(v), raw_id);
            });
        }
        OverflowSortSpec::LongestIdr => {
            let (ids, vals) = ovf.longest_idr_entries();
            for_each_matched_ovf_entry(ids, vals, bitmap, |raw_id, v| {
                matched_cnt += 1;
                sel.push(dir.to_u16_primary(v), raw_id);
            });
        }
        OverflowSortSpec::A280 => {
            let (ids, vals) = ovf.a280_x100_entries();
            for_each_matched_ovf_entry(ids, vals, bitmap, |raw_id, v| {
                matched_cnt += 1;
                sel.push(dir.to_u16_primary(v), raw_id);
            });
        }
        OverflowSortSpec::TmHelices => {
            let (ids, vals) = ovf.tm_helices_entries();
            for_each_matched_ovf_entry(ids, vals, bitmap, |raw_id, v| {
                matched_cnt += 1;
                sel.push(u32::from(dir.to_u8_bucket(v)), raw_id);
            });
        }
        OverflowSortSpec::CoiledCoils => {
            let (ids, vals) = ovf.coiled_coils_entries();
            for_each_matched_ovf_entry(ids, vals, bitmap, |raw_id, v| {
                matched_cnt += 1;
                sel.push(u32::from(dir.to_u8_bucket(v)), raw_id);
            });
        }
        OverflowSortSpec::Charge => {
            let (ids, vals) = ovf.charge_x10_entries();
            let (filter_sign, want_positive) = match charge_filter {
                ChargeOverflowFilter::All => (false, true),
                ChargeOverflowFilter::HeadOnly => (true, dir.is_desc()),
                ChargeOverflowFilter::TailOnly => (true, !dir.is_desc()),
            };
            for_each_matched_ovf_entry(ids, vals, bitmap, |raw_id, v| {
                if filter_sign && ((v > 0) != want_positive) {
                    return;
                }
                matched_cnt += 1;
                let biased = biased_charge_x10(v);
                let primary = if dir.is_desc() { !biased } else { biased };
                sel.push(primary, raw_id);
            });
        }
    }
    matched_cnt
}

fn collect_non_sentinel_hist_for_spec(
    soa: &SoaBiophysView<'_>,
    bitmap: &RoaringBitmap,
    spec: OverflowSortSpec,
    dir: SortDirection,
    k: usize,
) -> TopKHist256 {
    match spec {
        OverflowSortSpec::Cys => push_non_sentinel_planar_into_hist(
            soa.column(BiophysicsColumnId::CysCount),
            bitmap,
            spec,
            dir,
            k,
        ),
        OverflowSortSpec::LongestIdr => push_non_sentinel_planar_into_hist(
            soa.column(BiophysicsColumnId::LongestIdr),
            bitmap,
            spec,
            dir,
            k,
        ),
        OverflowSortSpec::A280 => push_non_sentinel_planar_into_hist(
            soa.column(BiophysicsColumnId::Uv280Extinction),
            bitmap,
            spec,
            dir,
            k,
        ),
        OverflowSortSpec::Charge => push_non_sentinel_planar_into_hist(
            soa.column(BiophysicsColumnId::NetChargePh74),
            bitmap,
            spec,
            dir,
            k,
        ),
        OverflowSortSpec::TmHelices => push_non_sentinel_topology_into_hist(
            soa.column(BiophysicsColumnId::Topology),
            bitmap,
            TopologyField::TransmembraneHelices,
            dir,
            k,
        ),
        OverflowSortSpec::CoiledCoils => push_non_sentinel_topology_into_hist(
            soa.column(BiophysicsColumnId::Topology),
            bitmap,
            TopologyField::CoiledCoils,
            dir,
            k,
        ),
    }
}

fn collect_base_hist_for_tail_asc(
    soa: &SoaBiophysView<'_>,
    bitmap: &RoaringBitmap,
    spec: OverflowSortSpec,
    dir: SortDirection,
    bounds: SortDomainBounds,
    k: usize,
) -> TopKHist256 {
    match spec {
        OverflowSortSpec::Cys => collect_planar_biophys_u8_hist(
            soa,
            bitmap,
            BiophysicsColumnId::CysCount,
            dir,
            bounds,
            k,
        ),
        OverflowSortSpec::LongestIdr => collect_planar_biophys_u8_hist(
            soa,
            bitmap,
            BiophysicsColumnId::LongestIdr,
            dir,
            bounds,
            k,
        ),
        OverflowSortSpec::A280 => collect_planar_biophys_u8_hist(
            soa,
            bitmap,
            BiophysicsColumnId::Uv280Extinction,
            dir,
            bounds,
            k,
        ),
        OverflowSortSpec::TmHelices => collect_topology_component_u8_hist(
            soa,
            bitmap,
            TopologyField::TransmembraneHelices,
            dir,
            k,
        ),
        OverflowSortSpec::CoiledCoils => {
            collect_topology_component_u8_hist(soa, bitmap, TopologyField::CoiledCoils, dir, k)
        }
        OverflowSortSpec::Charge => unreachable!("Charge always takes the head-overflow path"),
    }
}

/// Overflow-backed exact Top-$K$ selection for all 6 `PVOVF1` planar/topology columns, returning
/// unified vault-independent `u32` ranks (`INV-DSL-OVERFLOW-EXACT-2`).
pub(super) fn collect_pvovf1_overflow_selector(
    soa: &SoaBiophysView<'_>,
    ovf: &BiophysOverflowView<'_>,
    bitmap: &RoaringBitmap,
    spec: OverflowSortSpec,
    dir: SortDirection,
    bounds: SortDomainBounds,
    k: usize,
) -> TopKU64Selector {
    let mut sel = TopKU64Selector::with_capacity(k);
    if k == 0 || bitmap.is_empty() {
        return sel;
    }

    if spec.has_head_overflow(dir) {
        let head_matches = push_ovf_table_into_selector(
            ovf,
            bitmap,
            spec,
            dir,
            ChargeOverflowFilter::HeadOnly,
            &mut sel,
        );
        if head_matches >= k {
            return sel;
        }
        let rem_k = k - head_matches;
        let non_sentinel_ranked = collect_non_sentinel_hist_for_spec(soa, bitmap, spec, dir, rem_k)
            .into_ranked_page(0, rem_k);
        let non_sentinel_count = non_sentinel_ranked.len();
        for r in non_sentinel_ranked {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "TopKHist256::into_ranked_page always emits primary_rank in 0..=255"
            )]
            let bucket = r.primary_rank as u8;
            sel.push(
                spec.lift_hist_bucket_to_unified_rank(bucket, dir),
                r.raw_seq_id,
            );
        }
        if spec == OverflowSortSpec::Charge && head_matches + non_sentinel_count < k {
            let _ = push_ovf_table_into_selector(
                ovf,
                bitmap,
                spec,
                dir,
                ChargeOverflowFilter::TailOnly,
                &mut sel,
            );
        }
        return sel;
    }

    // Tail-Asc path: run untouched SIMD TopKHist256 fast path first (`0%` overhead when non-saturated).
    let hist = collect_base_hist_for_tail_asc(soa, bitmap, spec, dir, bounds, k);
    let sentinel_b = spec.tail_sentinel_bucket(dir).unwrap_or(u8::MAX);
    let may_contain_sentinel = hist.cutoff_bucket() >= sentinel_b;
    let base_ranked = hist.into_ranked_page(0, k);
    let mut non_sentinel_count = 0usize;
    for r in base_ranked {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TopKHist256::into_ranked_page always emits primary_rank in 0..=255"
        )]
        let bucket = r.primary_rank as u8;
        if may_contain_sentinel && bucket >= sentinel_b {
            break;
        }
        non_sentinel_count += 1;
        sel.push(
            spec.lift_hist_bucket_to_unified_rank(bucket, dir),
            r.raw_seq_id,
        );
    }
    if may_contain_sentinel && non_sentinel_count < k {
        let _ = push_ovf_table_into_selector(
            ovf,
            bitmap,
            spec,
            dir,
            ChargeOverflowFilter::All,
            &mut sel,
        );
    }
    sel
}

/// Exact `CysPct{Asc,Desc}` top-$K$ selector using `PVOVF1::Cys` when `!ovf.cys_entries().0.is_empty()`
/// (`INV-DSL-OVERFLOW-EXACT-2`).
pub(super) fn collect_cys_pct_with_overflow_selector(
    view: &PinnedIndexView<'_>,
    soa: &SoaBiophysView<'_>,
    ovf: &BiophysOverflowView<'_>,
    bitmap: &RoaringBitmap,
    dir: SortDirection,
    k: usize,
) -> TopKU64Selector {
    let mut sel = TopKU64Selector::with_capacity(k);
    if k == 0 || bitmap.is_empty() {
        return sel;
    }
    let seq_lens = view.seq_lens();
    let (ovf_ids, ovf_vals) = ovf.cys_entries();
    for_each_matched_ovf_entry(ovf_ids, ovf_vals, bitmap, |raw_id, exact_cys| {
        if let Some(&seq_len) = seq_lens.get(raw_id as usize) {
            let pct_q = exact_residue_pct_q(exact_cys, seq_len);
            sel.push(u32::from(dir.to_u8_bucket(pct_q)), raw_id);
        }
    });
    sel.tighten_threshold();

    let cys_col = soa.column(BiophysicsColumnId::CysCount);
    let pct_col = soa.column(BiophysicsColumnId::CysPct);
    let limit = cys_col.len().min(pct_col.len());
    let mut hist = TopKHist256::with_capacity(k);
    let min_bucket = dir.to_u8_bucket(if dir.is_desc() { 200 } else { 0 });

    let mut push_one = |raw_id: u32, cys_val: u8, pct_val: u8| -> bool {
        if cys_val == u8::MAX {
            return false;
        }
        let bucket = dir.to_u8_bucket(pct_val);
        if hist.is_full() && bucket > hist.cutoff_bucket() {
            return false;
        }
        hist.push(bucket, raw_id, min_bucket)
    };
    match classify_bitmap_scan(bitmap, limit) {
        BitmapScanStrategy::SingleContiguousRange { start_id, range } => {
            for (raw_id, (&c, &p)) in
                (start_id..).zip(cys_col[range.clone()].iter().zip(&pct_col[range]))
            {
                if push_one(raw_id, c, p) {
                    break;
                }
            }
        }
        BitmapScanStrategy::ContiguousRuns => {
            let mut it = bitmap.iter();
            'runs: while let Some(range_inc) = it.next_range() {
                let Some((start_id, range)) = clamp_inclusive_run(range_inc, limit) else {
                    break;
                };
                for (raw_id, (&c, &p)) in
                    (start_id..).zip(cys_col[range.clone()].iter().zip(&pct_col[range]))
                {
                    if push_one(raw_id, c, p) {
                        break 'runs;
                    }
                }
            }
        }
        BitmapScanStrategy::SparseElements => {
            for raw_id in bitmap {
                let idx = raw_id as usize;
                if idx >= limit {
                    break;
                }
                if push_one(raw_id, cys_col[idx], pct_col[idx]) {
                    break;
                }
            }
        }
    }
    for r in hist.into_ranked_page(0, k) {
        sel.push(r.primary_rank, r.raw_seq_id);
    }
    sel
}

/// Closed ADT selecting which saturation end(s) to collect during legacy pre-`PVOVF1`
/// two-step sentinel refinement, preventing opposite-sign `Charge` tail sentinels from
/// starving head sentinels (`INV-DSL-OVERFLOW-LEGACY-CONTINUITY-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in crate::dsl::eval) enum LegacySentinelScope {
    HeadOnly = 0,
    TailOnly = 1,
    Both = 2,
}

/// Direction- and side-aware bounded sentinel collector for pre-`PVOVF1` legacy vaults
/// (`INV-DSL-OVERFLOW-LEGACY-CONTINUITY-3`).
///
/// Under [`LegacySentinelScope::Both`] (dual-ended `Charge` when both ends enter `[0..k)`),
/// head and tail sentinels receive independent `cap` budgets in a single scan so opposite-sign
/// tail sentinels can never starve true head sentinels.
pub(in crate::dsl::eval) fn collect_legacy_sentinel_ids(
    soa: &SoaBiophysView<'_>,
    bitmap: &RoaringBitmap,
    spec: OverflowSortSpec,
    dir: SortDirection,
    scope: LegacySentinelScope,
    cap: usize,
) -> Vec<u32> {
    if cap == 0 || bitmap.is_empty() {
        return Vec::new();
    }
    let limit = soa.num_seqs();
    let mut head_ids = Vec::with_capacity(if scope == LegacySentinelScope::TailOnly {
        0
    } else {
        cap.min(256)
    });
    let mut tail_ids = Vec::with_capacity(if scope == LegacySentinelScope::HeadOnly {
        0
    } else {
        cap.min(256)
    });
    let mut visit = |raw_id: u32, idx: usize| -> bool {
        let Some(raw_u8) = spec.raw_u8_at(soa, idx) else {
            return false;
        };
        match scope {
            LegacySentinelScope::HeadOnly => {
                if spec.is_head_raw_u8_sentinel(raw_u8, dir) {
                    head_ids.push(raw_id);
                    if head_ids.len() >= cap {
                        return true;
                    }
                }
            }
            LegacySentinelScope::TailOnly => {
                if spec.is_tail_raw_u8_sentinel(raw_u8, dir) {
                    tail_ids.push(raw_id);
                    if tail_ids.len() >= cap {
                        return true;
                    }
                }
            }
            LegacySentinelScope::Both => {
                if head_ids.len() < cap && spec.is_head_raw_u8_sentinel(raw_u8, dir) {
                    head_ids.push(raw_id);
                } else if tail_ids.len() < cap && spec.is_tail_raw_u8_sentinel(raw_u8, dir) {
                    tail_ids.push(raw_id);
                }
                if head_ids.len() >= cap && tail_ids.len() >= cap {
                    return true;
                }
            }
        }
        false
    };
    match classify_bitmap_scan(bitmap, limit) {
        BitmapScanStrategy::SingleContiguousRange { start_id, range } => {
            for idx in range {
                let raw_id = start_id
                    .saturating_add(u32::try_from(idx - (start_id as usize)).unwrap_or(u32::MAX));
                if visit(raw_id, idx) {
                    break;
                }
            }
        }
        BitmapScanStrategy::ContiguousRuns => {
            let mut it = bitmap.iter();
            'runs: while let Some(range_inc) = it.next_range() {
                let Some((start_id, range)) = clamp_inclusive_run(range_inc, limit) else {
                    break;
                };
                for idx in range {
                    let raw_id = start_id.saturating_add(
                        u32::try_from(idx - (start_id as usize)).unwrap_or(u32::MAX),
                    );
                    if visit(raw_id, idx) {
                        break 'runs;
                    }
                }
            }
        }
        BitmapScanStrategy::SparseElements => {
            for raw_id in bitmap {
                let idx = raw_id as usize;
                if idx >= limit || visit(raw_id, idx) {
                    break;
                }
            }
        }
    }
    if head_ids.is_empty() {
        return tail_ids;
    }
    head_ids.extend(tail_ids);
    head_ids
}

/// Lifts a `TopKHist256` output into unified `u32` `RankedSeqId`s (for `OverflowSortSpec` columns).
pub(super) fn lift_hist256_ranked_page(
    hist: TopKHist256,
    spec: OverflowSortSpec,
    dir: SortDirection,
    offset: usize,
    take_count: usize,
) -> Vec<RankedSeqId> {
    let mut ranked = hist.into_ranked_page(offset, take_count);
    for r in &mut ranked {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TopKHist256::into_ranked_page always emits primary_rank in 0..=255"
        )]
        let bucket = r.primary_rank as u8;
        r.primary_rank = spec.lift_hist_bucket_to_unified_rank(bucket, dir);
    }
    ranked
}

/// Cohesive parameter carrier for `OR` Top-$K$ planar biophysics pushdown (`INV-DSL-OVERFLOW-EXACT-2`).
#[derive(Copy, Clone)]
pub(in crate::dsl::eval) struct OrPlanarPushdownSpec<'a> {
    pub(in crate::dsl::eval) view: &'a PinnedIndexView<'a>,
    pub(in crate::dsl::eval) soa: &'a SoaBiophysView<'a>,
    pub(in crate::dsl::eval) col_id: BiophysicsColumnId,
    pub(in crate::dsl::eval) dir: SortDirection,
    pub(in crate::dsl::eval) bounds: SortDomainBounds,
    pub(in crate::dsl::eval) k: usize,
}

pub(in crate::dsl::eval) fn push_planar_biophys_bitmap_into_u64_selector(
    spec_in: OrPlanarPushdownSpec<'_>,
    bitmap: &RoaringBitmap,
    selector: &mut TopKU64Selector,
) {
    let OrPlanarPushdownSpec {
        view,
        soa,
        col_id,
        dir,
        bounds,
        k,
    } = spec_in;
    if col_id == BiophysicsColumnId::CysPct
        && let Some(ovf) = soa.overflow()
        && !ovf.cys_entries().0.is_empty()
    {
        let branch_sel = collect_cys_pct_with_overflow_selector(view, soa, &ovf, bitmap, dir, k);
        for r in branch_sel.into_ranked_page(0, k) {
            selector.push(r.primary_rank, r.raw_seq_id);
        }
        selector.tighten_threshold();
        return;
    }
    if let Some(spec) = OverflowSortSpec::from_biophys_col(col_id) {
        if let Some(ovf) = soa.overflow() {
            let branch_sel =
                collect_pvovf1_overflow_selector(soa, &ovf, bitmap, spec, dir, bounds, k);
            for r in branch_sel.into_ranked_page(0, k) {
                selector.push(r.primary_rank, r.raw_seq_id);
            }
            selector.tighten_threshold();
            return;
        }
        let hist = collect_planar_biophys_u8_hist(soa, bitmap, col_id, dir, bounds, k);
        for r in lift_hist256_ranked_page(hist, spec, dir, 0, k) {
            selector.push(r.primary_rank, r.raw_seq_id);
        }
        selector.tighten_threshold();
        return;
    }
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
fn pro_pct_q_with_overflow(
    pro_u8: u8,
    seq_len: u16,
    raw_id: u32,
    ovf_opt: Option<&BiophysOverflowView<'_>>,
) -> u8 {
    if pro_u8 == u8::MAX
        && let Some(ovf) = ovf_opt
        && let Some(exact_pro) = ovf.lookup_pro(raw_id)
    {
        return exact_residue_pct_q(exact_pro, seq_len);
    }
    member_pro_pct_q(pro_u8, seq_len)
}

#[inline]
fn push_pro_pct_slice(
    hist: &mut TopKHist256,
    pro_slice: &[u8],
    len_slice: &[u16],
    ovf_opt: Option<&BiophysOverflowView<'_>>,
    start_id: u32,
    dir: SortDirection,
    min_possible_bucket: u8,
) -> bool {
    let n = pro_slice.len().min(len_slice.len());
    for i in 0..n {
        let raw_id = start_id.saturating_add(u32::try_from(i).unwrap_or(u32::MAX));
        let pct_q = pro_pct_q_with_overflow(pro_slice[i], len_slice[i], raw_id, ovf_opt);
        let bucket = dir.to_u8_bucket(pct_q);
        if hist.is_full() && bucket > hist.cutoff_bucket() {
            continue;
        }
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
    let ovf_opt = soa.overflow();
    let mut hist = TopKHist256::with_capacity(k);
    let min_possible_bucket = dir.to_u8_bucket(if dir.is_desc() { 200 } else { 0 });

    match classify_bitmap_scan(bitmap, limit) {
        BitmapScanStrategy::SingleContiguousRange { start_id, range } => {
            let _ = push_pro_pct_slice(
                &mut hist,
                &pro_col[range.clone()],
                &seq_lens[range],
                ovf_opt.as_ref(),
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
                    ovf_opt.as_ref(),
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
                let pct_q =
                    pro_pct_q_with_overflow(pro_col[idx], seq_lens[idx], raw_id, ovf_opt.as_ref());
                let bucket = dir.to_u8_bucket(pct_q);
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
