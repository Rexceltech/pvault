//! Specialized `PVAULT20` planar, stratum-narrowed, cluster-interval, and 256-bucket L1 histogram
//! top-$K$ sequence page selection kernels (`pvault_query::dsl::eval::sort`).
//!
//! Enforces:
//! - `INV-SORT-ORDER-1`: Total order and bitwise `(primary_key(raw_id), raw_id ASC)` tie-break parity.
//! - `INV-SORT-PLANAR-2`: Single-column `1 B/seq` `SoaBiophysView` & `2 B/seq` `seq_lens` dispatch (zero dead gather).
//! - `INV-SORT-HIST256-3`: 256-bucket L1 counting ratchet & $O(K)$ mathematical early exit for `u8` sort keys.
//! - `INV-SORT-STRATA-4`: Section 4 `LengthBucket` stratum narrowing for `SeqLenAsc` / `SeqLenDesc`.
//! - `INV-SORT-CLUSTER-5`: Range A / Range B singleton fast paths for `ClusterSize` & `PctId` / `Cov`.

use pvault_core::biophysics::{SoaBiophysView, member_mw_deca_da};
use pvault_core::types::{BiophysicsColumnId, ClusterId, LengthBucket, RawClusterMeta, SeqId};
use pvault_storage::format::PinnedIndexView;
use roaring::RoaringBitmap;

use super::super::ast::FilterSortOrder;
use crate::metadata::MetadataIndex;

/// Bounded 256-bucket L1 counting ratchet for `u8`-ranked sort keys (`INV-SORT-HIST256-3`).
///
/// Candidates must be fed in strictly ascending `raw_id` order (`bitmap.iter()`).
/// Bucket rank `b in 0..=255` has `0` as the best rank (`b = val` for Asc, `b = !val` for Desc).
struct TopKHist256 {
    k: usize,
    total_accepted: usize,
    cutoff_bucket: u8,
    counts: [u32; 256],
    items: Vec<(u8, u32)>,
}

impl TopKHist256 {
    #[inline]
    fn with_capacity(k: usize) -> Self {
        Self {
            k,
            total_accepted: 0,
            cutoff_bucket: 255,
            counts: [0u32; 256],
            items: Vec::with_capacity(k.saturating_mul(2).max(128)),
        }
    }

    /// Returns `true` when `cutoff_bucket <= min_possible_bucket` and `total_accepted >= k`,
    /// guaranteeing no future candidate (whose bucket rank is `>= min_possible_bucket` and whose
    /// `raw_id` is strictly greater than all accepted items) can ever enter the top `k`.
    #[inline]
    const fn is_saturated_at(&self, min_possible_bucket: u8) -> bool {
        self.cutoff_bucket <= min_possible_bucket && self.total_accepted >= self.k
    }

    /// Attempts to insert `(bucket, raw_id)` into the top-$K$ ratchet.
    /// Returns `true` if the scan may terminate immediately (`is_saturated_at(min_possible_bucket)`).
    #[inline]
    fn push(&mut self, bucket: u8, raw_id: u32, min_possible_bucket: u8) -> bool {
        if bucket > self.cutoff_bucket {
            return false;
        }
        if self.total_accepted < self.k {
            self.counts[bucket as usize] += 1;
            self.total_accepted += 1;
            self.items.push((bucket, raw_id));
            if self.total_accepted == self.k {
                while self.cutoff_bucket > 0 && self.counts[self.cutoff_bucket as usize] == 0 {
                    self.cutoff_bucket -= 1;
                }
            }
            return self.is_saturated_at(min_possible_bucket);
        }
        // `total_accepted == self.k`: any item in `cutoff_bucket` has a smaller `raw_id` and wins ties.
        if bucket == self.cutoff_bucket {
            return false;
        }
        // `bucket < self.cutoff_bucket`: evict one item from `cutoff_bucket` and insert into `bucket`.
        self.counts[bucket as usize] += 1;
        self.counts[self.cutoff_bucket as usize] -= 1;
        self.items.push((bucket, raw_id));
        while self.cutoff_bucket > bucket && self.counts[self.cutoff_bucket as usize] == 0 {
            self.cutoff_bucket -= 1;
        }
        if self.items.len() >= self.k.saturating_mul(4).max(1024) {
            self.compact();
        }
        self.is_saturated_at(min_possible_bucket)
    }

    fn compact(&mut self) {
        let cutoff = self.cutoff_bucket;
        let mut rem_in_cutoff = self.counts[cutoff as usize];
        self.items.retain(|&(b, _)| {
            if b < cutoff {
                true
            } else if b == cutoff && rem_in_cutoff > 0 {
                rem_in_cutoff -= 1;
                true
            } else {
                false
            }
        });
    }

    /// Materializes the sorted slice `[offset .. offset + take_count)` in $O(K + 256)$ time via
    /// counting-sort prefix offsets over the 256 buckets, preserving arrival (`raw_id ASC`) order.
    fn into_page(self, offset: usize, take_count: usize) -> Vec<u32> {
        if self.total_accepted <= offset || take_count == 0 {
            return Vec::new();
        }
        let cutoff = self.cutoff_bucket as usize;
        let mut bucket_offsets = [0usize; 256];
        let mut running = 0usize;
        for (b, slot) in bucket_offsets.iter_mut().enumerate().take(cutoff + 1) {
            *slot = running;
            running += self.counts[b] as usize;
        }
        let total = running.min(self.k);
        let mut sorted_ids = vec![0u32; total];
        let mut rem_in_cutoff = self.counts[cutoff];

        for (b_u8, raw_id) in self.items {
            let b = b_u8 as usize;
            if b < cutoff {
                let pos = bucket_offsets[b];
                sorted_ids[pos] = raw_id;
                bucket_offsets[b] = pos + 1;
            } else if b == cutoff && rem_in_cutoff > 0 {
                rem_in_cutoff -= 1;
                let pos = bucket_offsets[b];
                sorted_ids[pos] = raw_id;
                bucket_offsets[b] = pos + 1;
            }
        }

        let end = offset.saturating_add(take_count).min(sorted_ids.len());
        sorted_ids[offset..end].to_vec()
    }
}

/// Bounded quickselect buffer for `u64` `(primary_u32 << 32 | raw_id)` sort keys (`SeqLen`, `Mw`, `ClusterSize`).
struct TopKU64Selector {
    k: usize,
    cap: usize,
    threshold: u64,
    buf: Vec<u64>,
}

impl TopKU64Selector {
    #[inline]
    fn with_capacity(k: usize) -> Self {
        let cap = k.saturating_mul(2).max(256);
        Self {
            k,
            cap,
            threshold: u64::MAX,
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    const fn threshold_primary_u32(&self) -> u32 {
        (self.threshold >> 32) as u32
    }

    #[inline]
    fn push(&mut self, primary: u32, raw_id: u32) {
        let key = (u64::from(primary) << 32) | u64::from(raw_id);
        if key >= self.threshold {
            return;
        }
        self.buf.push(key);
        if self.buf.len() == self.cap {
            self.buf.select_nth_unstable(self.k - 1);
            self.threshold = self.buf[self.k - 1];
            self.buf.truncate(self.k);
        }
    }

    fn into_page(mut self, offset: usize, take_count: usize) -> Vec<u32> {
        if self.buf.len() > self.k {
            self.buf.select_nth_unstable(self.k - 1);
            self.buf.truncate(self.k);
        }
        if offset >= self.buf.len() || take_count == 0 {
            return Vec::new();
        }
        self.buf.sort_unstable();
        self.buf
            .into_iter()
            .skip(offset)
            .take(take_count)
            .map(|key| (key & 0xFFFF_FFFF) as u32)
            .collect()
    }
}

#[inline]
const fn biophys_column_for_sort(sort: FilterSortOrder) -> Option<(BiophysicsColumnId, bool)> {
    match sort {
        FilterSortOrder::GravyAsc => Some((BiophysicsColumnId::Gravy, false)),
        FilterSortOrder::GravyDesc => Some((BiophysicsColumnId::Gravy, true)),
        FilterSortOrder::PiAsc => Some((BiophysicsColumnId::IsoelectricPoint, false)),
        FilterSortOrder::PiDesc => Some((BiophysicsColumnId::IsoelectricPoint, true)),
        FilterSortOrder::ChargeAsc => Some((BiophysicsColumnId::NetChargePh74, false)),
        FilterSortOrder::ChargeDesc => Some((BiophysicsColumnId::NetChargePh74, true)),
        FilterSortOrder::AliphaticIndexAsc => Some((BiophysicsColumnId::AliphaticIndex, false)),
        FilterSortOrder::AliphaticIndexDesc => Some((BiophysicsColumnId::AliphaticIndex, true)),
        FilterSortOrder::SeqEntropyAsc => Some((BiophysicsColumnId::ShannonEntropyBits, false)),
        FilterSortOrder::SeqEntropyDesc => Some((BiophysicsColumnId::ShannonEntropyBits, true)),
        FilterSortOrder::CysCountAsc => Some((BiophysicsColumnId::CysCount, false)),
        FilterSortOrder::CysCountDesc => Some((BiophysicsColumnId::CysCount, true)),
        FilterSortOrder::A280Desc => Some((BiophysicsColumnId::Uv280Extinction, true)),
        _ => None,
    }
}

/// Executes top-$K$ selection for all 22 non-ordinal [`FilterSortOrder`] variants (`INV-SORT-ORDER-1`..`5`).
pub(super) fn select_non_ordinal_sorted_page(
    view: &PinnedIndexView<'_>,
    meta_idx: &MetadataIndex,
    bitmap: &RoaringBitmap,
    sort: FilterSortOrder,
    k: usize,
    offset: usize,
    take_count: usize,
) -> Vec<u32> {
    if let Some((col_id, desc)) = biophys_column_for_sort(sort) {
        return select_planar_biophys_u8(view, bitmap, col_id, desc, k, offset, take_count);
    }
    match sort {
        FilterSortOrder::SeqLenAsc => {
            select_seq_len_page(view, meta_idx, bitmap, false, k, offset, take_count)
        }
        FilterSortOrder::SeqLenDesc => {
            select_seq_len_page(view, meta_idx, bitmap, true, k, offset, take_count)
        }
        FilterSortOrder::PctIdDesc => {
            select_pct_id_or_cov_page(view, bitmap, true, true, k, offset, take_count)
        }
        FilterSortOrder::PctIdAsc => {
            select_pct_id_or_cov_page(view, bitmap, true, false, k, offset, take_count)
        }
        FilterSortOrder::CovDesc => {
            select_pct_id_or_cov_page(view, bitmap, false, true, k, offset, take_count)
        }
        FilterSortOrder::ClusterSizeDesc => {
            select_cluster_size_desc_page(view, bitmap, k, offset, take_count)
        }
        FilterSortOrder::ClusterSizeAsc => {
            select_cluster_size_asc_page(view, bitmap, k, offset, take_count)
        }
        FilterSortOrder::MwAsc => select_mw_page(view, bitmap, false, k, offset, take_count),
        FilterSortOrder::MwDesc => select_mw_page(view, bitmap, true, k, offset, take_count),
        _ => Vec::new(),
    }
}

/// Planar `1 B/seq` `SoaBiophysView` column scan + 256-bucket L1 histogram ratchet (`INV-SORT-PLANAR-2`, `INV-SORT-HIST256-3`).
fn select_planar_biophys_u8(
    view: &PinnedIndexView<'_>,
    bitmap: &RoaringBitmap,
    col_id: BiophysicsColumnId,
    desc: bool,
    k: usize,
    offset: usize,
    take_count: usize,
) -> Vec<u32> {
    let num_seqs = view.header().num_seqs;
    let Some(soa) = view.soa_biophys() else {
        // Fallback when Section 6 is absent: all valid sequences share constant rank `u32::MAX`,
        // so order reduces to `raw_id ASC` over valid sequences (`raw_id < num_seqs`).
        return bitmap
            .iter()
            .take_while(|&raw_id| u64::from(raw_id) < num_seqs)
            .skip(offset)
            .take(take_count)
            .collect();
    };
    let col = soa.column(col_id);
    let mut hist = TopKHist256::with_capacity(k);

    if desc {
        for raw_id in bitmap {
            let Some(&val) = col.get(raw_id as usize) else {
                break;
            };
            if hist.push(!val, raw_id, 0) {
                break;
            }
        }
    } else {
        for raw_id in bitmap {
            let Some(&val) = col.get(raw_id as usize) else {
                break;
            };
            if hist.push(val, raw_id, 0) {
                break;
            }
        }
    }
    hist.into_page(offset, take_count)
}

/// Section 4 `LengthBucket` stratum narrowing + planar `2 B/seq` `seq_lens` scan (`INV-SORT-STRATA-4`).
fn select_seq_len_page(
    view: &PinnedIndexView<'_>,
    meta_idx: &MetadataIndex,
    bitmap: &RoaringBitmap,
    desc: bool,
    k: usize,
    offset: usize,
    take_count: usize,
) -> Vec<u32> {
    let seq_lens = view.seq_lens();
    let mut sel = TopKU64Selector::with_capacity(k);

    if bitmap.len() > 32_768 {
        let mut strata: Vec<RoaringBitmap> = Vec::with_capacity(LengthBucket::COUNT);
        let mut accumulated = 0usize;

        let buckets_iter: [LengthBucket; LengthBucket::COUNT] = if desc {
            let mut rev = LengthBucket::ALL;
            rev.reverse();
            rev
        } else {
            LengthBucket::ALL
        };

        for bucket in buckets_iter {
            let bucket_bm = meta_idx.bitmap_for_length_bucket(bucket);
            let stratum = bitmap & bucket_bm;
            if !stratum.is_empty() {
                accumulated = accumulated
                    .saturating_add(usize::try_from(stratum.len()).unwrap_or(usize::MAX));
                strata.push(stratum);
                if accumulated >= k {
                    break;
                }
            }
        }

        // Use stratum-narrowed evaluation whenever Section 4 LengthBucket bitmaps are populated.
        if accumulated > 0 {
            for stratum in &strata {
                for raw_id in stratum {
                    let Some(&len) = seq_lens.get(raw_id as usize) else {
                        break;
                    };
                    let primary = if desc {
                        u32::from(!len)
                    } else {
                        u32::from(len)
                    };
                    sel.push(primary, raw_id);
                }
            }
            return sel.into_page(offset, take_count);
        }
    }

    for raw_id in bitmap {
        let Some(&len) = seq_lens.get(raw_id as usize) else {
            break;
        };
        let primary = if desc {
            u32::from(!len)
        } else {
            u32::from(len)
        };
        sel.push(primary, raw_id);
    }
    sel.into_page(offset, take_count)
}

/// Range A / Range B `PctIdDesc`, `PctIdAsc`, and `CovDesc` with 256-bucket L1 histogram early exit (`INV-SORT-CLUSTER-5`).
fn select_pct_id_or_cov_page(
    view: &PinnedIndexView<'_>,
    bitmap: &RoaringBitmap,
    is_pct_id: bool,
    desc: bool,
    k: usize,
    offset: usize,
    take_count: usize,
) -> Vec<u32> {
    let seq_dir = view.seq_dir();
    let seq_lens_len = seq_dir.seq_lens().len();
    let multi_end = view.header().multi_member_seq_end;
    let mut hist = TopKHist256::with_capacity(k);
    let mut cluster_cursor = 0usize;

    for raw_id in bitmap {
        if (raw_id as usize) >= seq_lens_len {
            break;
        }
        let val: u8 = if u64::from(raw_id) >= multi_end {
            // Range B singleton: guaranteed 100% identity and 100% coverage without touching ClusterDir!
            100
        } else {
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let Some((cid, cmeta)) = resolve_multi_cluster_from(view, raw_id, &mut cluster_cursor)
            else {
                continue;
            };
            if raw_id == cmeta.first_seq_id {
                100
            } else {
                let Some(d) = seq_dir.member_delta(seq_id, cid, cmeta.first_seq_id) else {
                    continue;
                };
                if is_pct_id {
                    d.pct_id_to_centroid
                } else {
                    d.cov_to_centroid
                }
            }
        };
        let bucket = if desc { !val } else { val };
        // `pct_id_to_centroid` and `cov_to_centroid` are percentages in `0..=100`, so the best
        // possible descending bucket is `!100` (`155`) and best ascending bucket is `0`.
        let min_possible_bucket = if desc { !100u8 } else { 0u8 };
        if hist.push(bucket, raw_id, min_possible_bucket) {
            break;
        }
    }
    hist.into_page(offset, take_count)
}

/// Resolves `(ClusterId, RawClusterMeta)` strictly within Range A (`raw_id < multi_member_seq_end`)
/// without ever invoking `cluster_meta` or `canonical_seq_offset`.
#[inline]
fn resolve_multi_cluster_from(
    view: &PinnedIndexView<'_>,
    raw_id: u32,
    cluster_cursor: &mut usize,
) -> Option<(ClusterId, RawClusterMeta)> {
    let clusters = view.clusters();
    if clusters.is_empty() {
        return None;
    }
    let cur_idx = (*cluster_cursor).min(clusters.len() - 1);
    let cur_meta = clusters[cur_idx];
    if cur_meta.seq_id_range().contains(&raw_id) {
        let cid = ClusterId::new(u32::try_from(cur_idx).ok()?)?;
        return Some((cid, cur_meta));
    }
    let idx = if raw_id > cur_meta.first_seq_id {
        let next_idx = cur_idx + 1;
        let next_meta = *clusters.get(next_idx)?;
        if next_meta.seq_id_range().contains(&raw_id) {
            *cluster_cursor = next_idx;
            let cid = ClusterId::new(u32::try_from(next_idx).ok()?)?;
            return Some((cid, next_meta));
        }
        if raw_id < next_meta.first_seq_id {
            return None;
        }
        let rel = clusters[next_idx..]
            .partition_point(|c| c.first_seq_id <= raw_id)
            .checked_sub(1)?;
        next_idx + rel
    } else {
        clusters[..cur_idx]
            .partition_point(|c| c.first_seq_id <= raw_id)
            .checked_sub(1)?
    };
    let meta = *clusters.get(idx)?;
    if meta.seq_id_range().contains(&raw_id) {
        *cluster_cursor = idx;
        let cid = ClusterId::new(u32::try_from(idx).ok()?)?;
        Some((cid, meta))
    } else {
        None
    }
}

/// `MwAsc` / `MwDesc` using `seq_lens` (`2 B/seq`) + `soa.column(BiophysicsColumnId::MeanResidueMass)` (`1 B/seq`) (`INV-SORT-PLANAR-2`).
fn select_mw_page(
    view: &PinnedIndexView<'_>,
    bitmap: &RoaringBitmap,
    desc: bool,
    k: usize,
    offset: usize,
    take_count: usize,
) -> Vec<u32> {
    let seq_lens = view.seq_lens();
    let soa: Option<SoaBiophysView<'_>> = view.soa_biophys();
    let mean_mass_col = soa.map(|s| s.column(BiophysicsColumnId::MeanResidueMass));

    let mut sel = TopKU64Selector::with_capacity(k);

    if let Some(mass_col) = mean_mass_col {
        if desc {
            for raw_id in bitmap {
                let seq_idx = raw_id as usize;
                let (Some(&seq_len), Some(&mean_res_q)) =
                    (seq_lens.get(seq_idx), mass_col.get(seq_idx))
                else {
                    break;
                };
                let mw = member_mw_deca_da(seq_len, mean_res_q);
                sel.push(u32::from(!mw), raw_id);
            }
        } else {
            for raw_id in bitmap {
                let seq_idx = raw_id as usize;
                let (Some(&seq_len), Some(&mean_res_q)) =
                    (seq_lens.get(seq_idx), mass_col.get(seq_idx))
                else {
                    break;
                };
                let mw = member_mw_deca_da(seq_len, mean_res_q);
                sel.push(u32::from(mw), raw_id);
            }
        }
    } else {
        for raw_id in bitmap {
            let Some(&seq_len) = seq_lens.get(raw_id as usize) else {
                break;
            };
            let mw = member_mw_deca_da(seq_len, 110);
            let primary = if desc { u32::from(!mw) } else { u32::from(mw) };
            sel.push(primary, raw_id);
        }
    }
    sel.into_page(offset, take_count)
}

/// `ClusterSizeDesc` exploiting Range A (`0..num_multi_clusters`) vs Range B singletons (`INV-SORT-CLUSTER-5`).
fn select_cluster_size_desc_page(
    view: &PinnedIndexView<'_>,
    bitmap: &RoaringBitmap,
    k: usize,
    offset: usize,
    take_count: usize,
) -> Vec<u32> {
    let clusters = view.clusters();
    let multi_end = view.header().multi_member_seq_end;
    let num_seqs = view.header().num_seqs;
    let seq_lens_len = view.seq_lens().len();
    let mut sel = TopKU64Selector::with_capacity(k);
    let mut range_a_matches = 0usize;

    let dense_threshold = (clusters.len() / 4).max(1024);
    if usize::try_from(bitmap.len()).unwrap_or(usize::MAX) >= dense_threshold
        && !clusters.is_empty()
    {
        // Dense scan: walk `clusters` directly and skip any cluster whose `member_count` cannot beat `sel.threshold`.
        let mut bm_iter = bitmap.iter();
        let mut peeked: Option<u32> = bm_iter.next();

        for cmeta in clusters {
            let Some(cur_raw) = peeked else {
                break;
            };
            if u64::from(cur_raw) >= multi_end || cur_raw as usize >= seq_lens_len {
                break;
            }
            let primary = !cmeta.member_count;
            let range_end = cmeta.first_seq_id.saturating_add(cmeta.member_count);
            if cur_raw >= range_end {
                continue;
            }
            // If this cluster's `primary` is strictly worse than `threshold_primary_u32()`, skip the entire cluster!
            if primary > sel.threshold_primary_u32() {
                bm_iter.advance_to(range_end);
                peeked = bm_iter.next();
                continue;
            }
            if cur_raw < cmeta.first_seq_id {
                bm_iter.advance_to(cmeta.first_seq_id);
                peeked = bm_iter.next();
            }
            while let Some(raw_id) = peeked {
                if raw_id >= range_end || (raw_id as usize) >= seq_lens_len {
                    break;
                }
                range_a_matches += 1;
                sel.push(primary, raw_id);
                peeked = bm_iter.next();
            }
        }
    } else {
        // Sparse scan: drive Range A traversal from `bitmap`, advancing past rejected clusters in O(1).
        let mut cluster_cursor = 0usize;
        let mut bm_iter = bitmap.iter();
        while let Some(raw_id) = bm_iter.next() {
            if u64::from(raw_id) >= multi_end || (raw_id as usize) >= seq_lens_len {
                break;
            }
            let Some((_, cmeta)) = resolve_multi_cluster_from(view, raw_id, &mut cluster_cursor)
            else {
                continue;
            };
            let primary = !cmeta.member_count;
            let range_end = cmeta.first_seq_id.saturating_add(cmeta.member_count);
            if primary > sel.threshold_primary_u32() {
                cluster_cursor = cluster_cursor.saturating_add(1);
                bm_iter.advance_to(range_end);
                continue;
            }
            range_a_matches += 1;
            sel.push(primary, raw_id);
            if primary > sel.threshold_primary_u32() {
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

    sel.into_page(offset, take_count)
}

/// `ClusterSizeAsc` exploiting Range B singletons (`member_count == 1`) and Range A skipping (`INV-SORT-CLUSTER-5`).
fn select_cluster_size_asc_page(
    view: &PinnedIndexView<'_>,
    bitmap: &RoaringBitmap,
    k: usize,
    offset: usize,
    take_count: usize,
) -> Vec<u32> {
    let clusters = view.clusters();
    let multi_end = view.header().multi_member_seq_end;
    let num_seqs = view.header().num_seqs;
    let seq_lens_len = view.seq_lens().len();
    let mut sel = TopKU64Selector::with_capacity(k);

    // 1. Scan Range A multi-member clusters first (skipping any cluster whose `member_count > threshold_primary`).
    let dense_threshold = (clusters.len() / 4).max(1024);
    if usize::try_from(bitmap.len()).unwrap_or(usize::MAX) >= dense_threshold
        && !clusters.is_empty()
    {
        let mut bm_iter = bitmap.iter();
        let mut peeked: Option<u32> = bm_iter.next();

        for cmeta in clusters {
            let Some(cur_raw) = peeked else {
                break;
            };
            if u64::from(cur_raw) >= multi_end || cur_raw as usize >= seq_lens_len {
                break;
            }
            let primary = cmeta.member_count;
            let range_end = cmeta.first_seq_id.saturating_add(cmeta.member_count);
            if cur_raw >= range_end {
                continue;
            }
            if primary > sel.threshold_primary_u32() {
                bm_iter.advance_to(range_end);
                peeked = bm_iter.next();
                continue;
            }
            if cur_raw < cmeta.first_seq_id {
                bm_iter.advance_to(cmeta.first_seq_id);
                peeked = bm_iter.next();
            }
            while let Some(raw_id) = peeked {
                if raw_id >= range_end || (raw_id as usize) >= seq_lens_len {
                    break;
                }
                sel.push(primary, raw_id);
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
            let Some((_, cmeta)) = resolve_multi_cluster_from(view, raw_id, &mut cluster_cursor)
            else {
                continue;
            };
            let primary = cmeta.member_count;
            let range_end = cmeta.first_seq_id.saturating_add(cmeta.member_count);
            if primary > sel.threshold_primary_u32() {
                cluster_cursor = cluster_cursor.saturating_add(1);
                bm_iter.advance_to(range_end);
                continue;
            }
            sel.push(primary, raw_id);
            if primary > sel.threshold_primary_u32() {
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

    sel.into_page(offset, take_count)
}
