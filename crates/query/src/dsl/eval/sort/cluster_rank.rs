//! Cluster-directory (`ClusterSize`) and member-similarity (`PctId` / `Cov`) top-$K$ kernels.

use pvault_core::sort::TopKHist256;
use pvault_core::sort::TopKU64Selector;
use pvault_core::types::{ClusterId, RawClusterMeta, SeqId};
use pvault_storage::format::{ClusterDirView, PinnedIndexView, gallop_cluster_seq_offset};
use pvault_storage::reader::{
    CLUSTER_STRIDE_STEP, CLUSTER_SUPERBLOCK_STEP, ClusterSuperblockSummary,
    RangeAClusterScanStrategy,
};
use roaring::RoaringBitmap;

use super::planar_u8::push_planar_biophys_slice;
use super::{BitmapScanStrategy, SortDirection, clamp_inclusive_run, classify_bitmap_scan};
use crate::dsl::ast::FilterSortOrder;

/// Planar cluster-member similarity column selector (`PctId` vs. `Coverage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MemberSimilarityField {
    PctId,
    Coverage,
}

impl MemberSimilarityField {
    #[inline]
    #[must_use]
    pub(super) fn member_column<'a>(
        self,
        seq_dir: &'a pvault_storage::format::SeqDirView<'a>,
    ) -> &'a [u8] {
        match self {
            Self::PctId => seq_dir.member_pct_id(),
            Self::Coverage => seq_dir.member_cov(),
        }
    }
}

#[inline]
pub(super) const fn member_similarity_for_sort(
    sort: FilterSortOrder,
) -> Option<(MemberSimilarityField, SortDirection)> {
    match sort {
        FilterSortOrder::PctIdDesc => Some((MemberSimilarityField::PctId, SortDirection::Desc)),
        FilterSortOrder::PctIdAsc => Some((MemberSimilarityField::PctId, SortDirection::Asc)),
        FilterSortOrder::CovDesc => Some((MemberSimilarityField::Coverage, SortDirection::Desc)),
        FilterSortOrder::CovAsc => Some((MemberSimilarityField::Coverage, SortDirection::Asc)),
        _ => None,
    }
}

#[inline]
pub(super) fn eval_pct_id_or_cov_for_raw_id(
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
pub(super) fn collect_pct_id_or_cov_hist(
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

/// Resolves `(ClusterId, RawClusterMeta)` strictly within Range A (`raw_id < multi_member_seq_end`)
/// without ever invoking `cluster_meta` or `canonical_seq_offset` (`INV-SORT-CLUSTER-GALLOP-11`,
/// `INV-SORT-CLUSTER-STRIDE-GALLOP-15`).
#[inline]
pub(super) fn resolve_multi_cluster_from(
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

pub(super) struct ClusterSizeDescScanState<'a> {
    pub(super) multi_end: u64,
    pub(super) seq_lens_len: usize,
    pub(super) bm_iter: roaring::bitmap::Iter<'a>,
    pub(super) peeked: Option<u32>,
    pub(super) sel: TopKU64Selector,
    pub(super) range_a_matches: usize,
}

impl ClusterSizeDescScanState<'_> {
    #[inline]
    pub(super) fn eval_block(&mut self, block: ClusterDirView<'_>) -> bool {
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
pub(super) fn collect_cluster_size_desc_selector(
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

/// `ClusterSizeAsc` exploiting Range B singletons (`member_count == 1`) and Range A skipping (`INV-SORT-CLUSTER-5`, `INV-SORT-CLUSTER-STRIDE-GALLOP-15`).
pub(super) fn collect_cluster_size_asc_selector(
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

/// Top-$K$ selector for `CentroidLenAsc` / `CentroidLenDesc` using `ClusterDir::centroid_len` for
/// multi-member Range A clusters and `seq_lens[raw_id]` for Range B singletons.
pub(super) fn collect_centroid_len_selector(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    bitmap: &RoaringBitmap,
    dir: SortDirection,
    k: usize,
) -> TopKU64Selector {
    let mut sel = TopKU64Selector::with_capacity(k);
    if k == 0 || bitmap.is_empty() {
        return sel;
    }
    let num_seqs = view.header().num_seqs;
    let multi_end = view.header().multi_member_seq_end.min(num_seqs);
    let seq_lens = view.seq_lens();
    let seq_lens_len = seq_lens.len();
    let mut cluster_cursor = 0usize;

    for raw_id in bitmap {
        if u64::from(raw_id) >= num_seqs || (raw_id as usize) >= seq_lens_len {
            break;
        }
        let clen = if u64::from(raw_id) < multi_end {
            resolve_multi_cluster_from(view, stride_first_seq, raw_id, &mut cluster_cursor)
                .map_or(seq_lens[raw_id as usize], |(_, m)| m.centroid_len)
        } else {
            seq_lens[raw_id as usize]
        };
        let primary = match dir {
            SortDirection::Asc => u32::from(clen),
            SortDirection::Desc => !u32::from(clen),
        };
        sel.push(primary, raw_id);
    }
    sel
}
