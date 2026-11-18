//! `SeqLen` and `Mw` (`member_mw_deca_da`) 16-bit SIMD and `LengthBucket`-stratum top-$K$ kernels.

use pvault_core::biophysics::{SoaBiophysView, member_mw_deca_da};
use pvault_core::simd::{eval_u16_range_mask16_exact, eval_u16_range_mask64_exact};
use pvault_core::sort::TopKU64Selector;
use pvault_core::types::LengthBucket;
use pvault_storage::format::PinnedIndexView;
use pvault_storage::metadata::MetadataIndex;
use roaring::RoaringBitmap;

use super::cluster_rank::resolve_multi_cluster_from;
use super::{
    BitmapScanStrategy, SortDirection, clamp_inclusive_run, classify_bitmap_scan,
    should_use_length_strata,
};

#[inline]
pub(super) fn push_seq_len_scalar(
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
pub(super) fn push_seq_len_slice(
    sel: &mut TopKU64Selector,
    slice: &[u16],
    start_id: u32,
    dir: SortDirection,
) {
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
pub(super) fn collect_seq_len_selector(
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

/// Conservative integer pre-gate for `MwAsc` / `MwDesc` (`INV-SORT-MW-STRATA-8`).
///
/// Because `mean_res_mass_q in 0..=255` maps to `mean_mass in [57.0, 187.76923] Da`,
/// `member_mw_deca_da(seq_len, q)` always satisfies:
/// - `u32::from(member_mw_deca_da(seq_len, q)) <= u32::from(seq_len) * 19 + 3`
/// - `u32::from(member_mw_deca_da(seq_len, q)) >= u32::from(seq_len) * 5` (before clamping to `u16::MAX`).
#[inline]
pub(super) fn mw_can_beat_threshold(
    seq_len: u16,
    dir: SortDirection,
    threshold_primary: u32,
) -> bool {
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

#[inline]
pub(super) fn push_mw_slice(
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
pub(super) fn push_mw_constant_mass_slice(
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
pub(super) fn collect_mw_selector(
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
