//! `SeqLen` and `Mw` (`PVOVF1::MwDa` + unclamped Dalton `u32`) 16-bit SIMD and
//! `LengthBucket`-stratum top-$K$ kernels (`INV-DSL-OVERFLOW-EXACT-2`).

use pvault_core::biophysics::{
    BiophysOverflowView, MAX_RESIDUE_MASS_DA, MIN_RESIDUE_MASS_DA, MW_OVERFLOW_MIN_EXACT_DA,
    MW_OVERFLOW_THRESHOLD_DA, SoaBiophysView, TERMINAL_WATER_MASS_DA, member_mw_deca_da,
    mw_seq_len_may_overflow,
};
use pvault_core::simd::{eval_u16_range_mask16_exact, eval_u16_range_mask64_exact};
use pvault_core::sort::TopKU64Selector;
use pvault_core::types::LengthBucket;
use pvault_storage::format::PinnedIndexView;
use pvault_storage::metadata::MetadataIndex;
use roaring::RoaringBitmap;

use super::cluster_rank::resolve_multi_cluster_from;
use super::planar_u8::for_each_matched_ovf_entry;
use super::{
    BitmapScanStrategy, SortDirection, clamp_inclusive_run, classify_bitmap_scan,
    should_use_length_strata,
};

/// Minimum possible Dalton molecular weight of any sequence with `mw_seq_len_may_overflow(seq_len)`
/// (`seq_len >= 2_762`, pure Glycine `>= 57 Da/aa` => `157_434 Da`, `INV-PYL-MW-SOUNDNESS-7`).
const MW_MIN_OVERFLOW_SEQ_LEN_DA: u32 = MW_OVERFLOW_MIN_EXACT_DA;

/// Strict upper bound in Daltons for any sequence absent from `PVOVF1::MwDa` on a `PVOVF1` vault
/// (`INV-MW-EXACT-SOUND-BOUNDS-2`): `quantize_mw_da(mw_raw) <= 655_349` implies `mw_raw <= 655_349.4375`
/// and display-rounded `dto.mw_da <= 655_349.44 < 655_349.5`.
pub(crate) const PVOVF1_NON_OVERFLOW_MAX_MW_DA: f32 = 655_349.5;

/// Sound display-rounding + `quantize_mw_da` margin around a `PVOVF1::MwDa` stored `u32` value
/// (`0.55 Da` for `stored_da <= 167_772` where `mw * 100 <= 2^24`, `2.5 Da` up to `seq_len = 65_535`).
#[inline]
#[must_use]
pub(crate) const fn pvovf1_mw_exact_margin_da(stored_da: u32) -> f32 {
    if stored_da <= 167_772 { 0.55 } else { 2.5 }
}

/// Provenance of a sequence's per-sequence quantized mean residue mass for sound exact-MW bounding
/// (`INV-MW-EXACT-SOUND-BOUNDS-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum MwMassProvenance {
    /// Verified per-sequence `mean_res_mass_q` (`Range B` singleton from `singleton_mean_res_mass_col`,
    /// or verified `Range A` cluster centroid where `raw_id == cmeta.first_seq_id && seq_len == cmeta.centroid_len`).
    PerSequenceMassQ(u8),
    /// Non-centroid `Range A` delta member or missing per-sequence mass metadata: must use physical
    /// `[MIN_RESIDUE_MASS_DA, MAX_RESIDUE_MASS_DA]` amino-acid envelope.
    PhysicalRangeOnly,
}

/// Resolves [`MwMassProvenance`] for `raw_id` using an amortized monotonic cluster cursor so
/// non-centroid `Range A` delta members never inherit `cluster_mean_res_mass_q`.
#[inline]
#[must_use]
pub(crate) fn resolve_mw_mass_provenance(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    soa: Option<&SoaBiophysView<'_>>,
    raw_id: u32,
    seq_len: u16,
    cluster_cursor: &mut usize,
) -> MwMassProvenance {
    let Some(soa) = soa else {
        return MwMassProvenance::PhysicalRangeOnly;
    };
    let idx = raw_id as usize;
    let multi_end = soa.multi_member_seq_end();
    if idx >= multi_end {
        return soa
            .singleton_mean_res_mass_col()
            .get(idx - multi_end)
            .copied()
            .map_or(
                MwMassProvenance::PhysicalRangeOnly,
                MwMassProvenance::PerSequenceMassQ,
            );
    }
    if let Some((cid, cmeta)) =
        resolve_multi_cluster_from(view, stride_first_seq, raw_id, cluster_cursor)
        && raw_id == cmeta.first_seq_id
        && seq_len == cmeta.centroid_len
        && let Some(&mass_q) = soa.cluster_mean_res_mass_q().get(cid.get() as usize)
    {
        return MwMassProvenance::PerSequenceMassQ(mass_q);
    }
    MwMassProvenance::PhysicalRangeOnly
}

/// Computes a mathematically sound enclosing Dalton interval `[mw_lo, mw_hi]` (`0.0 <= mw_lo <= dto.mw_da <= mw_hi`)
/// for `raw_id` under `FilterFloatPrecision::Exact` (`INV-MW-EXACT-SOUND-BOUNDS-2`).
#[inline]
#[must_use]
pub(crate) fn exact_mw_sound_interval(
    raw_id: u32,
    seq_len: u16,
    soa: Option<&SoaBiophysView<'_>>,
    provenance: MwMassProvenance,
) -> (f32, f32) {
    if seq_len == 0 {
        return (0.0, 0.0);
    }
    let ovf_opt = soa.and_then(SoaBiophysView::overflow);
    if mw_seq_len_may_overflow(seq_len)
        && let Some(ref ovf) = ovf_opt
        && let Some(stored_da) = ovf.lookup_mw_da(raw_id)
    {
        #[expect(
            clippy::cast_precision_loss,
            reason = "exact_mw_da <= MAX_SEQ_MW_DA (16.0M) < 2^24 is exactly representable in f32"
        )]
        let val_f = stored_da as f32;
        let margin = pvovf1_mw_exact_margin_da(stored_da);
        return ((val_f - margin).max(0.0), val_f + margin);
    }
    let (mean_lo, mean_hi) = match provenance {
        MwMassProvenance::PerSequenceMassQ(q) => {
            let lo = (57.0_f64 + (f64::from(q) - 0.501).max(0.0) / 1.95).max(57.0);
            let max_res = f64::from(MAX_RESIDUE_MASS_DA);
            let hi = if q == u8::MAX {
                max_res
            } else {
                (57.0_f64 + (f64::from(q) + 0.501) / 1.95).min(max_res)
            };
            (lo, hi.max(lo))
        }
        MwMassProvenance::PhysicalRangeOnly => (
            f64::from(MIN_RESIDUE_MASS_DA),
            f64::from(MAX_RESIDUE_MASS_DA),
        ),
    };
    let len_f64 = f64::from(seq_len);
    let slack = 0.05_f64 + len_f64 * 1e-4;
    let water = f64::from(TERMINAL_WATER_MASS_DA);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "finite positive Dalton mass <= MAX_SEQ_MW_DA (16.0M) safely narrows from f64 to f32"
    )]
    let mw_lo = (water + len_f64 * mean_lo - slack).max(0.0) as f32;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "finite positive Dalton mass <= MAX_SEQ_MW_DA (16.0M) safely narrows from f64 to f32"
    )]
    let mut mw_hi = (water + len_f64 * mean_hi + slack).max(f64::from(mw_lo)) as f32;
    if ovf_opt.is_some() && mw_lo <= PVOVF1_NON_OVERFLOW_MAX_MW_DA {
        mw_hi = mw_hi.min(PVOVF1_NON_OVERFLOW_MAX_MW_DA);
    }
    (mw_lo, mw_hi)
}

/// Resolves `seq_len` and [`MwMassProvenance`] and returns [`exact_mw_sound_interval`] for `raw_id`.
#[inline]
#[must_use]
pub(crate) fn resolve_mw_sound_interval_for_seq(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    soa: Option<&SoaBiophysView<'_>>,
    raw_id: u32,
    cluster_cursor: &mut usize,
) -> (f32, f32) {
    let Some(&seq_len) = view.seq_lens().get(raw_id as usize) else {
        return (0.0, f32::MAX);
    };
    let prov =
        resolve_mw_mass_provenance(view, stride_first_seq, soa, raw_id, seq_len, cluster_cursor);
    exact_mw_sound_interval(raw_id, seq_len, soa, prov)
}

/// Computes unclamped molecular weight in Daltons (`u32`) from `(seq_len, mean_res_mass_q)`.
///
/// Uses `u32::from(member_mw_deca_da(seq_len, mass_q)) * 10` (`0..=655_340`) whenever
/// `member_mw_deca_da < u16::MAX`, and switches to the unclamped linear LUT formula
/// `18.01528 + seq_len * (57.0 + mass_q / 1.95)` when saturated (`>= 655_350 Da`) so legacy
/// pre-`PVOVF1` vaults rank giant proteins (e.g., Titin) monotonically without `.pvpack` decode.
#[inline]
#[must_use]
pub(super) fn unclamped_mw_da_legacy(seq_len: u16, mass_q: u8) -> u32 {
    if seq_len == 0 {
        return 0;
    }
    let mw_deca = member_mw_deca_da(seq_len, mass_q);
    if mw_deca < u16::MAX {
        return u32::from(mw_deca) * 10;
    }
    let mean_mass = 57.0_f64 + (f64::from(mass_q) / 1.95);
    let est = (18.015_28 + f64::from(seq_len) * mean_mass + 0.5)
        .clamp(f64::from(MW_OVERFLOW_THRESHOLD_DA), f64::from(u32::MAX));
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to finite [655_350.0, u32::MAX] before casting to u32"
    )]
    let out = est as u32;
    out
}

/// Evaluates the base-scan MW in Daltons for `(seq_len, mass_q, raw_id)`, returning `None`
/// iff `ovf_opt` is `Some` and the row is owned by `PVOVF1::MwDa` (`INV-DSL-OVERFLOW-EXACT-2`).
#[inline]
fn base_mw_da_for_scan(
    seq_len: u16,
    mass_q: u8,
    raw_id: u32,
    ovf_opt: Option<&BiophysOverflowView<'_>>,
) -> Option<u32> {
    if let Some(ovf) = ovf_opt {
        let mw_deca = member_mw_deca_da(seq_len, mass_q);
        if mw_seq_len_may_overflow(seq_len)
            && (mw_deca == u16::MAX || ovf.lookup_mw_da(raw_id).is_some())
        {
            return None;
        }
        Some(u32::from(mw_deca) * 10)
    } else {
        Some(unclamped_mw_da_legacy(seq_len, mass_q))
    }
}

/// Evaluates the exact unified `u32` Dalton MW for a single `raw_id` (used by `multi_key.rs`).
#[inline]
#[must_use]
pub(super) fn eval_unified_mw_da(
    seq_len: u16,
    mass_q: u8,
    raw_id: u32,
    ovf_opt: Option<&BiophysOverflowView<'_>>,
) -> u32 {
    if let Some(ovf) = ovf_opt
        && mw_seq_len_may_overflow(seq_len)
        && let Some(exact_da) = ovf.lookup_mw_da(raw_id)
    {
        return exact_da;
    }
    unclamped_mw_da_legacy(seq_len, mass_q)
}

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

/// Section 4 `LengthBucket` stratum narrowing + planar `2 B/seq` `seq_lens` scan.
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

        if accumulated > 0 {
            return sel;
        }
    }

    push_seq_len_bitmap(&mut sel, seq_lens, bitmap, dir);
    sel
}

/// Conservative integer pre-gate for `MwAsc` / `MwDesc` in unified `u32` Daltons (`INV-SORT-MW-STRATA-8`).
///
/// Because `mean_res_mass_q in 0..=255` maps to `mean_mass in [57.0, 187.76923] Da`
/// (`TERMINAL_WATER_MASS_DA = 18.015 Da`, deca-Da rounding `<= +5 Da`):
/// - `unclamped_mw_da_legacy(seq_len, q) <= (u64::from(seq_len) * 1878 + 250) / 10`
/// - `unclamped_mw_da_legacy(seq_len, q) >= u32::from(seq_len) * 57`.
#[inline]
pub(super) fn mw_can_beat_threshold(
    seq_len: u16,
    dir: SortDirection,
    threshold_primary: u32,
) -> bool {
    if threshold_primary == u32::MAX {
        return true;
    }
    if dir.is_desc() {
        let req_mw_da = !threshold_primary;
        u64::from(seq_len) * 1878 + 250 >= u64::from(req_mw_da) * 10
    } else {
        u32::from(seq_len) * 57 <= threshold_primary
    }
}

#[inline]
fn mw_seq_len_bounds_for_threshold(dir: SortDirection, threshold: u64) -> (u16, u16) {
    if threshold == u64::MAX {
        return (0, u16::MAX);
    }
    let threshold_primary = (threshold >> 32) as u32;
    if dir.is_desc() {
        let req_mw_da = !threshold_primary;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped to u16::MAX before converting to u16"
        )]
        let lo = (u64::from(req_mw_da) * 10)
            .saturating_sub(250)
            .div_ceil(1878)
            .min(u64::from(u16::MAX)) as u16;
        (lo, u16::MAX)
    } else {
        let hi = (threshold_primary / 57).min(u32::from(u16::MAX)) as u16;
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

#[derive(Copy, Clone)]
struct MwSliceScanParams<'a> {
    start_id: u32,
    dir: SortDirection,
    ovf_opt: Option<&'a BiophysOverflowView<'a>>,
}

#[inline]
fn push_mw_source_scalar<M: MwMassSource>(
    sel: &mut TopKU64Selector,
    seq_lens_slice: &[u16],
    masses: M,
    params: MwSliceScanParams<'_>,
) {
    let n = masses.bound_len(seq_lens_slice.len());
    let lens = &seq_lens_slice[..n];
    for (i, &seq_len) in lens.iter().enumerate() {
        if sel.threshold() != u64::MAX
            && !mw_can_beat_threshold(seq_len, params.dir, sel.threshold_primary_u32())
        {
            continue;
        }
        let raw_id = params
            .start_id
            .saturating_add(u32::try_from(i).unwrap_or(u32::MAX));
        if let Some(mw_da) = base_mw_da_for_scan(seq_len, masses.mass_at(i), raw_id, params.ovf_opt)
        {
            sel.push(params.dir.to_u32_primary(mw_da), raw_id);
        }
    }
}

#[inline]
fn push_mw_source_slice<M: MwMassSource>(
    sel: &mut TopKU64Selector,
    seq_lens_slice: &[u16],
    masses: M,
    params: MwSliceScanParams<'_>,
) {
    let n = masses.bound_len(seq_lens_slice.len());
    let lens = &seq_lens_slice[..n];
    if n < 16 {
        push_mw_source_scalar(sel, lens, masses, params);
        return;
    }

    let mut pos = 0usize;
    while pos < n && sel.threshold() == u64::MAX {
        let raw_id = params
            .start_id
            .saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
        if let Some(mw_da) =
            base_mw_da_for_scan(lens[pos], masses.mass_at(pos), raw_id, params.ovf_opt)
        {
            sel.push(params.dir.to_u32_primary(mw_da), raw_id);
            if sel.threshold() == u64::MAX {
                sel.tighten_threshold();
            }
        }
        pos += 1;
    }

    while let Some(chunk) = lens.get(pos..).and_then(|s| s.first_chunk::<64>()) {
        let (req_lo, req_hi) = mw_seq_len_bounds_for_threshold(params.dir, sel.threshold());
        let mut mask = eval_u16_range_mask64_exact(chunk, req_lo, req_hi);
        if mask != 0 {
            let chunk_start_id = params
                .start_id
                .saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let seq_len = chunk[bit];
                if !mw_can_beat_threshold(seq_len, params.dir, sel.threshold_primary_u32()) {
                    continue;
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "bit is in 0..64 from u64::trailing_zeros"
                )]
                let raw_id = chunk_start_id.saturating_add(bit as u32);
                if let Some(mw_da) =
                    base_mw_da_for_scan(seq_len, masses.mass_at(pos + bit), raw_id, params.ovf_opt)
                {
                    sel.push(params.dir.to_u32_primary(mw_da), raw_id);
                }
            }
        }
        pos += 64;
    }

    while let Some(chunk) = lens.get(pos..).and_then(|s| s.first_chunk::<16>()) {
        let (req_lo, req_hi) = mw_seq_len_bounds_for_threshold(params.dir, sel.threshold());
        let mut mask = eval_u16_range_mask16_exact(chunk, req_lo, req_hi);
        if mask != 0 {
            let chunk_start_id = params
                .start_id
                .saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let seq_len = chunk[bit];
                if !mw_can_beat_threshold(seq_len, params.dir, sel.threshold_primary_u32()) {
                    continue;
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "bit is in 0..16 from u16::trailing_zeros"
                )]
                let raw_id = chunk_start_id.saturating_add(bit as u32);
                if let Some(mw_da) =
                    base_mw_da_for_scan(seq_len, masses.mass_at(pos + bit), raw_id, params.ovf_opt)
                {
                    sel.push(params.dir.to_u32_primary(mw_da), raw_id);
                }
            }
        }
        pos += 16;
    }

    if pos < n {
        let tail_start = params
            .start_id
            .saturating_add(u32::try_from(pos).unwrap_or(u32::MAX));
        for (i, &seq_len) in lens[pos..].iter().enumerate() {
            if sel.threshold() != u64::MAX
                && !mw_can_beat_threshold(seq_len, params.dir, sel.threshold_primary_u32())
            {
                continue;
            }
            let raw_id = tail_start.saturating_add(u32::try_from(i).unwrap_or(u32::MAX));
            if let Some(mw_da) =
                base_mw_da_for_scan(seq_len, masses.mass_at(pos + i), raw_id, params.ovf_opt)
            {
                sel.push(params.dir.to_u32_primary(mw_da), raw_id);
            }
        }
    }
}

#[cfg(test)]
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
        MwSliceScanParams {
            start_id,
            dir,
            ovf_opt: None,
        },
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
    push_mw_source_slice(
        sel,
        lens,
        ConstantClusterMass(mass_q),
        MwSliceScanParams {
            start_id,
            dir,
            ovf_opt: None,
        },
    );
}

#[derive(Copy, Clone)]
struct MwBitmapScanCtx<'a> {
    view: &'a PinnedIndexView<'a>,
    stride_first_seq: &'a [u32],
    seq_lens: &'a [u16],
    soa_opt: Option<&'a SoaBiophysView<'a>>,
    ovf_opt: Option<&'a BiophysOverflowView<'a>>,
    dir: SortDirection,
}

#[inline]
fn push_mw_contiguous_run(
    sel: &mut TopKU64Selector,
    ctx: MwBitmapScanCtx<'_>,
    soa: &SoaBiophysView<'_>,
    range: std::ops::Range<usize>,
    cluster_cursor: &mut usize,
) {
    let multi_end = ctx.view.header().multi_member_seq_end;
    let multi_end_usize = usize::try_from(multi_end)
        .unwrap_or(usize::MAX)
        .min(ctx.seq_lens.len());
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
                resolve_multi_cluster_from(ctx.view, ctx.stride_first_seq, cur_id, cluster_cursor)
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
                push_mw_source_slice(
                    sel,
                    &ctx.seq_lens[cur_idx..cluster_end],
                    ConstantClusterMass(mass_q),
                    MwSliceScanParams {
                        start_id: cur_id,
                        dir: ctx.dir,
                        ovf_opt: ctx.ovf_opt,
                    },
                );
                cur_idx = cluster_end;
            } else {
                cur_idx += 1;
            }
        }
    }

    if range.end > multi_end_usize {
        let b_start = range.start.max(multi_end_usize);
        let b_end = range.end.min(ctx.seq_lens.len());
        if b_start < b_end {
            let s_start = b_start - multi_end_usize;
            let s_end = b_end - multi_end_usize;
            let Ok(b_start_id) = u32::try_from(b_start) else {
                return;
            };
            let params = MwSliceScanParams {
                start_id: b_start_id,
                dir: ctx.dir,
                ovf_opt: ctx.ovf_opt,
            };
            if let Some(m_slice) = singleton_masses.get(s_start..s_end) {
                push_mw_source_slice(
                    sel,
                    &ctx.seq_lens[b_start..b_end],
                    PerResidueMassSlice(m_slice),
                    params,
                );
            } else {
                push_mw_source_slice(
                    sel,
                    &ctx.seq_lens[b_start..b_end],
                    ConstantClusterMass(110),
                    params,
                );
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
                if sel.threshold() != u64::MAX
                    && !mw_can_beat_threshold(seq_len, dir, sel.threshold_primary_u32())
                {
                    continue;
                }
                let mw_da = unclamped_mw_da_legacy(seq_len, 110);
                sel.push(dir.to_u32_primary(mw_da), raw_id);
            }
        }
    }
}

#[inline]
fn push_mw_bitmap(sel: &mut TopKU64Selector, ctx: MwBitmapScanCtx<'_>, bitmap: &RoaringBitmap) {
    let Some(soa) = ctx.soa_opt else {
        push_mw_bitmap_constant_mass(sel, ctx.seq_lens, bitmap, ctx.dir);
        return;
    };
    let limit = ctx.seq_lens.len();
    let multi_end = ctx.view.header().multi_member_seq_end;
    let multi_end_usize = usize::try_from(multi_end).unwrap_or(usize::MAX);
    let cluster_masses = soa.cluster_mean_res_mass_q();
    let singleton_masses = soa.singleton_mean_res_mass_col();
    let mut cluster_cursor = 0usize;
    match classify_bitmap_scan(bitmap, limit) {
        BitmapScanStrategy::SingleContiguousRange { range, .. } => {
            push_mw_contiguous_run(sel, ctx, soa, range, &mut cluster_cursor);
        }
        BitmapScanStrategy::ContiguousRuns => {
            let mut it = bitmap.iter();
            while let Some(range_inc) = it.next_range() {
                let Some((_, range)) = clamp_inclusive_run(range_inc, limit) else {
                    break;
                };
                push_mw_contiguous_run(sel, ctx, soa, range, &mut cluster_cursor);
            }
        }
        BitmapScanStrategy::SparseElements => {
            for raw_id in bitmap {
                let idx = raw_id as usize;
                if idx >= limit {
                    break;
                }
                let seq_len = ctx.seq_lens[idx];
                if sel.threshold() != u64::MAX
                    && !mw_can_beat_threshold(seq_len, ctx.dir, sel.threshold_primary_u32())
                {
                    continue;
                }
                let mass_q = if idx < multi_end_usize {
                    resolve_multi_cluster_from(
                        ctx.view,
                        ctx.stride_first_seq,
                        raw_id,
                        &mut cluster_cursor,
                    )
                    .and_then(|(cid, _)| cluster_masses.get(cid.get() as usize).copied())
                    .unwrap_or(110)
                } else {
                    singleton_masses
                        .get(idx - multi_end_usize)
                        .copied()
                        .unwrap_or(110)
                };
                if let Some(mw_da) = base_mw_da_for_scan(seq_len, mass_q, raw_id, ctx.ovf_opt) {
                    sel.push(ctx.dir.to_u32_primary(mw_da), raw_id);
                }
            }
        }
    }
}

/// `MwAsc` / `MwDesc` using `PVOVF1::MwDa` overflow-first exact ranking + unified Dalton `u32`
/// base scan (`INV-DSL-OVERFLOW-EXACT-2`, `INV-DSL-OVERFLOW-LEGACY-CONTINUITY-3`).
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
    let ovf_opt = soa.as_ref().and_then(SoaBiophysView::overflow);
    let mut sel = TopKU64Selector::with_capacity(k);
    if k == 0 || bitmap.is_empty() {
        return sel;
    }

    if dir.is_desc()
        && let Some(ref ovf) = ovf_opt
    {
        let (ovf_ids, ovf_vals) = ovf.mw_da_entries();
        let mut ge_thresh_count = 0usize;
        for_each_matched_ovf_entry(ovf_ids, ovf_vals, bitmap, |raw_id, mw_da| {
            if mw_da >= MW_OVERFLOW_THRESHOLD_DA {
                ge_thresh_count += 1;
            }
            sel.push(!mw_da, raw_id);
        });
        if ge_thresh_count >= k {
            return sel;
        }
        sel.tighten_threshold();
    }

    let ctx = MwBitmapScanCtx {
        view,
        stride_first_seq,
        seq_lens,
        soa_opt: soa.as_ref(),
        ovf_opt: ovf_opt.as_ref(),
        dir,
    };

    let is_contiguous = matches!(
        classify_bitmap_scan(bitmap, seq_lens.len()),
        BitmapScanStrategy::SingleContiguousRange { .. }
    );
    let mut evaluated_strata = false;
    if should_use_length_strata(bitmap, seq_lens.len(), is_contiguous) {
        let buckets_iter: [LengthBucket; LengthBucket::COUNT] = if dir.is_desc() {
            let mut rev = LengthBucket::ALL;
            rev.reverse();
            rev
        } else {
            LengthBucket::ALL
        };
        for bucket in buckets_iter {
            if sel.threshold() != u64::MAX {
                let best_bucket_primary = if dir.is_desc() {
                    dir.to_u32_primary(unclamped_mw_da_legacy(bucket.max_len(), 255))
                } else {
                    dir.to_u32_primary(unclamped_mw_da_legacy(bucket.min_len(), 0))
                };
                if best_bucket_primary > sel.threshold_primary_u32() {
                    break;
                }
            }
            let bucket_bm = meta_idx.bitmap_for_length_bucket(bucket);
            if bucket_bm.is_empty() {
                continue;
            }
            evaluated_strata = true;
            let stratum = bitmap & bucket_bm;
            if !stratum.is_empty() {
                push_mw_bitmap(&mut sel, ctx, &stratum);
                sel.tighten_threshold();
            }
        }
    }

    if !evaluated_strata {
        push_mw_bitmap(&mut sel, ctx, bitmap);
        sel.tighten_threshold();
    }

    if !dir.is_desc()
        && let Some(ref ovf) = ovf_opt
        && (sel.len() < k || sel.threshold_primary_u32() >= MW_MIN_OVERFLOW_SEQ_LEN_DA)
    {
        let (ovf_ids, ovf_vals) = ovf.mw_da_entries();
        for_each_matched_ovf_entry(ovf_ids, ovf_vals, bitmap, |raw_id, mw_da| {
            sel.push(mw_da, raw_id);
        });
    }
    sel
}
