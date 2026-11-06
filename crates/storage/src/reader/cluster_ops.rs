//! Cluster Galloping, Expansion, Counting, and Set-Difference Kernels (`pvault_storage::reader::cluster_ops`).

use super::{CLUSTER_STRIDE_STEP, VaultReader};
use crate::backend::VaultStorage;
use crate::format::ClusterDirView;
use crate::metadata::MonotonicRunBitmap;
use pvault_core::types::RawClusterMeta;
use rayon::prelude::*;
use roaring::RoaringBitmap;

pub(super) const PARALLEL_CANDIDATE_GALLOP_MIN_SEQS: u64 = 4_096;

const PARALLEL_CLUSTER_COUNT_MIN_SEQS: u64 = 32_768;

/// Execution strategy for traversing Range A multi-member clusters (`0..num_multi_clusters`)
/// against a sequence candidate bitmap (`INV-ENVDB-SPARSE-CLUSTER-SCAN-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RangeAClusterScanStrategy {
    /// Dense Range A candidate set (`range_a_cardinality * 64 >= multi_cluster_count`):
    /// use the 16-cluster stride index or linear `ClusterDir` traversal.
    LinearClusterDir = 1,
    /// Sparse Range A candidate set (`range_a_cardinality * 64 < multi_cluster_count`):
    /// gallop across `ClusterDir` driven by the candidate bitmap (`O(|B_A| log(ΔC))`) without
    /// scanning untouched `ClusterDir` regions or cold-building the full-vault stride table.
    StrideGallopBitmapRuns = 2,
}

const _: () = assert!(core::mem::size_of::<Option<RangeAClusterScanStrategy>>() == 1);

impl RangeAClusterScanStrategy {
    /// Classifies Range A traversal strategy from the Range A bitmap cardinality and multi-cluster count.
    #[inline]
    #[must_use]
    pub const fn from_density(range_a_cardinality: u64, multi_cluster_count: usize) -> Self {
        if range_a_cardinality.saturating_mul(64) < multi_cluster_count as u64 {
            Self::StrideGallopBitmapRuns
        } else {
            Self::LinearClusterDir
        }
    }
}

#[inline]
pub(super) fn range_a_cardinality(seed_members: &RoaringBitmap, multi_end: u64) -> u64 {
    if multi_end == 0 || seed_members.is_empty() {
        return 0;
    }
    u32::try_from(multi_end).map_or_else(
        |_| seed_members.len(),
        |end| seed_members.range_cardinality(0..end),
    )
}

impl<S: VaultStorage> VaultReader<S> {
    /// Counts the number of unique clusters containing at least one sequence from `seed_members`
    /// without allocating an intermediate `RoaringBitmap`.
    ///
    /// Exploits `RoaringBitmap::iter().advance_to(...)` container leapfrogging and an L1-cache
    /// exponential (galloping) cursor (`O(K_unique_clusters log(Δc))`), parallelizing across
    /// disjoint `ClusterDir` shards when both `seed_members` and `ClusterDir` are large.
    #[must_use]
    pub fn count_clusters_for_bitmap(&self, seed_members: &RoaringBitmap) -> u64 {
        let seed_len = seed_members.len();
        if seed_len <= 1 {
            return seed_len;
        }
        let view = self.index_view();
        let clusters = view.clusters();
        let multi_end = view.header().multi_member_seq_end;
        let num_seqs = view.header().num_seqs;
        let singleton_count = if multi_end < num_seqs
            && let (Ok(start), Ok(end)) = (u32::try_from(multi_end), u32::try_from(num_seqs))
        {
            seed_members.range_cardinality(start..end)
        } else {
            0
        };
        let range_a_len = seed_len.saturating_sub(singleton_count);
        if clusters.is_empty() || range_a_len <= 1 {
            return range_a_len + singleton_count;
        }
        let strategy = RangeAClusterScanStrategy::from_density(range_a_len, clusters.len());
        let stride = self.cluster_stride_for_strategy(clusters, strategy);
        if range_a_len >= PARALLEL_CLUSTER_COUNT_MIN_SEQS && clusters.len() >= 4_096 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = clusters
                .len()
                .div_ceil(target_chunks)
                .max(1_024)
                .next_multiple_of(CLUSTER_STRIDE_STEP);
            let num_chunks = clusters.len().div_ceil(chunk_len);
            let multi_count: u64 = (0..num_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    let base_c = chunk_idx * chunk_len;
                    let end_c = (base_c + chunk_len).min(clusters.len());
                    let cluster_chunk = clusters.subslice(base_c..end_c);
                    if cluster_chunk.is_empty() {
                        return 0u64;
                    }
                    let seq_offsets = cluster_chunk.seq_offsets();
                    let chunk_start_seq = seq_offsets[0];
                    let chunk_end_seq = u64::from(seq_offsets[cluster_chunk.len()]);
                    if !chunk_has_candidates(seed_members, chunk_start_seq, chunk_end_seq) {
                        return 0u64;
                    }
                    let stride_start = base_c / CLUSTER_STRIDE_STEP;
                    let stride_end = (stride_start
                        + cluster_chunk.len().div_ceil(CLUSTER_STRIDE_STEP))
                    .min(stride.len());
                    let chunk_stride = stride.get(stride_start..stride_end).unwrap_or(&[]);
                    let mut count = 0u64;
                    let mut cur_rel_c = 0usize;
                    let mut iter = seed_members.iter();
                    iter.advance_to(chunk_start_seq);
                    let mut pending_seq = iter.next();
                    while let Some(raw_seq_id) = pending_seq {
                        if u64::from(raw_seq_id) >= chunk_end_seq {
                            break;
                        }
                        if let Some((_, meta)) = advance_cluster_gallop(
                            cluster_chunk,
                            chunk_stride,
                            &mut cur_rel_c,
                            raw_seq_id,
                        ) {
                            count += 1;
                            let next_seq =
                                u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                            pending_seq =
                                advance_iter_past_cluster_from(&mut iter, raw_seq_id, next_seq);
                        } else {
                            break;
                        }
                    }
                    count
                })
                .sum();
            return multi_count + singleton_count;
        }

        let mut count = 0u64;
        let mut cur_c = 0usize;
        let mut iter = seed_members.iter();
        let mut pending_seq = iter.next();
        while let Some(raw_seq_id) = pending_seq {
            if u64::from(raw_seq_id) >= multi_end {
                break;
            }
            if let Some((_, meta)) =
                advance_cluster_gallop(clusters, stride, &mut cur_c, raw_seq_id)
            {
                count += 1;
                let next_seq = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                pending_seq = advance_iter_past_cluster_from(&mut iter, raw_seq_id, next_seq);
            } else {
                break;
            }
        }
        count + singleton_count
    }

    /// Visits each matched Range A multi-member cluster (`0..num_multi_clusters`) containing at least
    /// one sequence from `seed_members` in ascending `ClusterId` order, passing `(raw_cid, meta)` to `f`.
    ///
    /// Stops early if `f` returns `core::ops::ControlFlow::Break(())`.
    pub fn try_for_each_matched_multi_cluster<F>(&self, seed_members: &RoaringBitmap, mut f: F)
    where
        F: FnMut(u32, RawClusterMeta) -> core::ops::ControlFlow<()>,
    {
        if seed_members.is_empty() {
            return;
        }
        let view = self.index_view();
        let clusters = view.clusters();
        let multi_end = view.header().multi_member_seq_end;
        let range_a_len = range_a_cardinality(seed_members, multi_end);
        if clusters.is_empty() || range_a_len == 0 {
            return;
        }
        let strategy = RangeAClusterScanStrategy::from_density(range_a_len, clusters.len());
        let stride = self.cluster_stride_for_strategy(clusters, strategy);
        let mut cur_c = 0usize;
        let mut iter = seed_members.iter();
        let mut pending_seq = iter.next();
        while let Some(raw_seq_id) = pending_seq {
            if u64::from(raw_seq_id) >= multi_end {
                break;
            }
            if let Some((c, meta)) =
                advance_cluster_gallop(clusters, stride, &mut cur_c, raw_seq_id)
            {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "ClusterDir count is bounded by u32::MAX"
                )]
                let raw_cid = c as u32;
                let full_meta = clusters.get(c).unwrap_or(meta);
                if f(raw_cid, full_meta).is_break() {
                    break;
                }
                let next_seq = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                pending_seq = advance_iter_past_cluster_from(&mut iter, raw_seq_id, next_seq);
            } else {
                break;
            }
        }
    }

    /// Resolves the set of unique `ClusterId`s (as a `RoaringBitmap` of 0-based cluster indices)
    /// containing at least one sequence from `seed_members`.
    ///
    /// Exploits `RoaringBitmap::iter().advance_to(...)` container leapfrogging and an L1-cache
    /// exponential (galloping) cursor (`O(K_unique_clusters log(Δc))`).
    #[must_use]
    pub fn clusters_for_bitmap(&self, seed_members: &RoaringBitmap) -> RoaringBitmap {
        if seed_members.is_empty() {
            return RoaringBitmap::new();
        }
        let view = self.index_view();
        let clusters = view.clusters();
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters;
        let num_seqs = view.header().num_seqs;
        let range_a_len = range_a_cardinality(seed_members, multi_end);
        let strategy = RangeAClusterScanStrategy::from_density(range_a_len, clusters.len());
        let stride = self.cluster_stride_for_strategy(clusters, strategy);
        let mut cluster_runs = MonotonicRunBitmap::default();
        if range_a_len > 0 && !clusters.is_empty() {
            let mut cur_c = 0usize;
            let mut iter = seed_members.iter();
            let mut pending_seq = iter.next();
            while let Some(raw_seq_id) = pending_seq {
                if u64::from(raw_seq_id) >= multi_end {
                    break;
                }
                if let Some((c, meta)) =
                    advance_cluster_gallop(clusters, stride, &mut cur_c, raw_seq_id)
                {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "ClusterDir count is bounded by u32::MAX"
                    )]
                    let cid = c as u32;
                    cluster_runs.push_monotonic(cid);
                    let next_seq = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                    pending_seq = advance_iter_past_cluster(&mut iter, next_seq);
                } else {
                    break;
                }
            }
        }
        if multi_end < num_seqs {
            let mut s_iter = seed_members.iter();
            if let Ok(start_u32) = u32::try_from(multi_end) {
                s_iter.advance_to(start_u32);
                for raw_seq_id in s_iter {
                    if u64::from(raw_seq_id) >= num_seqs {
                        break;
                    }
                    let Ok(cid) = u32::try_from(num_multi + (u64::from(raw_seq_id) - multi_end))
                    else {
                        break;
                    };
                    cluster_runs.push_monotonic(cid);
                }
            }
        }
        cluster_runs.into_bitmap()
    }

    /// Expands `seed_members` to the union of all complete cluster member ranges
    /// `[first_seq_id .. first_seq_id + member_count)` for every cluster represented in `seed_members`.
    ///
    /// Exploits `RoaringBitmap::iter().advance_to(...)` container leapfrogging and an
    /// L1-cache exponential (galloping) cursor (`O(K_unique_clusters log(Δc))`).
    #[must_use]
    pub fn expand_bitmap_to_clusters(&self, seed_members: &RoaringBitmap) -> RoaringBitmap {
        if seed_members.is_empty() {
            return RoaringBitmap::new();
        }
        let view = self.index_view();
        let clusters = view.clusters();
        let multi_end = view.header().multi_member_seq_end;
        let num_seqs = view.header().num_seqs;
        let range_a_len = range_a_cardinality(seed_members, multi_end);
        let strategy = RangeAClusterScanStrategy::from_density(range_a_len, clusters.len());
        let stride = self.cluster_stride_for_strategy(clusters, strategy);
        let mut expanded_runs = MonotonicRunBitmap::default();
        if range_a_len > 0 && !clusters.is_empty() {
            let mut cur_c = 0usize;
            let mut iter = seed_members.iter();
            let mut pending_seq = iter.next();
            while let Some(raw_seq_id) = pending_seq {
                if u64::from(raw_seq_id) >= multi_end {
                    break;
                }
                if let Some((_, meta)) =
                    advance_cluster_gallop(clusters, stride, &mut cur_c, raw_seq_id)
                {
                    expanded_runs.push_monotonic_range(meta.seq_id_range());
                    let next_seq = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                    pending_seq = advance_iter_past_cluster(&mut iter, next_seq);
                } else {
                    break;
                }
            }
        }
        if multi_end < num_seqs
            && let Ok(start_u32) = u32::try_from(multi_end)
        {
            let mut s_iter = seed_members.iter();
            s_iter.advance_to(start_u32);
            for raw_seq_id in s_iter {
                if u64::from(raw_seq_id) >= num_seqs {
                    break;
                }
                expanded_runs.push_monotonic(raw_seq_id);
            }
        }
        expanded_runs.into_bitmap()
    }

    /// Subtracts the complete member range `[first_seq_id .. first_seq_id + member_count)` of every
    /// cluster represented in `seed_members` from `target` in place (`RM-42` cluster-level `NOT`).
    ///
    /// Exploits `RoaringBitmap::iter().advance_to(...)` container leapfrogging, an
    /// L1-cache exponential (galloping) cursor (`O(K_unique_clusters log(Δc))`), coalesced
    /// `[run_start..run_end)` range insertion, and a single linear container-level batch
    /// subtraction (`*target -= excluded`).
    pub fn remove_clusters_containing(
        &self,
        target: &mut RoaringBitmap,
        seed_members: &RoaringBitmap,
    ) {
        if target.is_empty() || seed_members.is_empty() {
            return;
        }
        let excluded = self.expand_bitmap_to_clusters(seed_members);
        *target -= excluded;
    }
}

#[inline]
pub(super) fn advance_iter_past_cluster(
    iter: &mut roaring::bitmap::Iter<'_>,
    next_seq: u64,
) -> Option<u32> {
    let first_cand = iter.next()?;
    if u64::from(first_cand) >= next_seq {
        return Some(first_cand);
    }
    advance_iter_past_cluster_from(iter, first_cand, next_seq)
}

#[inline]
pub(super) fn advance_iter_past_cluster_from(
    iter: &mut roaring::bitmap::Iter<'_>,
    cur_seq: u32,
    next_seq: u64,
) -> Option<u32> {
    if next_seq.saturating_sub(u64::from(cur_seq)) <= 3 {
        for _ in 0..2 {
            let next_cand = iter.next()?;
            if u64::from(next_cand) >= next_seq {
                return Some(next_cand);
            }
        }
    }
    let next_u32 = u32::try_from(next_seq).ok()?;
    iter.advance_to(next_u32);
    iter.next()
}

#[inline]
pub(super) fn chunk_has_candidates(
    base_bm: &RoaringBitmap,
    chunk_start_seq: u32,
    chunk_end_seq: u64,
) -> bool {
    let end_u32 = u32::try_from(chunk_end_seq).unwrap_or(u32::MAX);
    chunk_start_seq < end_u32 && base_bm.range_cardinality(chunk_start_seq..end_u32) > 0
}

/// Resolves the cluster containing `raw_seq_id` starting from the monotonic cursor `*cur_c`
/// using L1-cache exponential (galloping) search (`O(log(Δc))`) over planar `seq_offsets`.
///
/// Advances `*cur_c` to `c + 1` upon match so subsequent unskipped `raw_seq_id`s in the
/// immediately adjacent cluster `c + 1` resolve on the very first comparison (`O(1)`).
#[inline]
fn gallop_cluster_in_seq_offsets(
    seq_offsets: &[u32],
    stride_first_seq: &[u32],
    cur_c: usize,
    len: usize,
    raw_seq_id: u32,
) -> usize {
    if stride_first_seq.is_empty() {
        let next_stride_c = ((cur_c / CLUSTER_STRIDE_STEP) + 1) * CLUSTER_STRIDE_STEP;
        if next_stride_c < len && seq_offsets[next_stride_c] <= raw_seq_id {
            let stride_len = len.div_ceil(CLUSTER_STRIDE_STEP);
            let mut s_lo = next_stride_c / CLUSTER_STRIDE_STEP;
            let mut s_step = 1usize;
            let mut s_hi = (s_lo + s_step).min(stride_len);
            while s_hi < stride_len && seq_offsets[s_hi * CLUSTER_STRIDE_STEP] <= raw_seq_id {
                s_lo = s_hi;
                s_step <<= 1;
                s_hi = (s_lo + s_step).min(stride_len);
            }
            let mut left = s_lo + 1;
            let mut right = s_hi;
            while left < right {
                let mid = left + (right - left) / 2;
                if seq_offsets[mid * CLUSTER_STRIDE_STEP] <= raw_seq_id {
                    left = mid + 1;
                } else {
                    right = mid;
                }
            }
            let c_lo = (left - 1) * CLUSTER_STRIDE_STEP;
            let c_hi = (c_lo + CLUSTER_STRIDE_STEP).min(len);
            c_lo + seq_offsets[c_lo + 1..c_hi].partition_point(|&first_id| first_id <= raw_seq_id)
        } else {
            gallop_within_stride_window(seq_offsets, cur_c, next_stride_c.min(len), raw_seq_id)
        }
    } else {
        let next_stride_idx = (cur_c / CLUSTER_STRIDE_STEP) + 1;
        if next_stride_idx < stride_first_seq.len()
            && stride_first_seq[next_stride_idx] <= raw_seq_id
        {
            let mut s_lo = next_stride_idx;
            let mut s_step = 1usize;
            let mut s_hi = (s_lo + s_step).min(stride_first_seq.len());
            while s_hi < stride_first_seq.len() && stride_first_seq[s_hi] <= raw_seq_id {
                s_lo = s_hi;
                s_step <<= 1;
                s_hi = (s_lo + s_step).min(stride_first_seq.len());
            }
            let s_rel = stride_first_seq[s_lo + 1..s_hi]
                .partition_point(|&first_id| first_id <= raw_seq_id);
            let c_lo = (s_lo + s_rel) * CLUSTER_STRIDE_STEP;
            let c_hi = (c_lo + CLUSTER_STRIDE_STEP).min(len);
            c_lo + seq_offsets[c_lo + 1..c_hi].partition_point(|&first_id| first_id <= raw_seq_id)
        } else {
            gallop_within_stride_window(
                seq_offsets,
                cur_c,
                (next_stride_idx * CLUSTER_STRIDE_STEP).min(len),
                raw_seq_id,
            )
        }
    }
}

#[inline]
fn gallop_within_stride_window(
    seq_offsets: &[u32],
    mut lo: usize,
    bound: usize,
    raw_seq_id: u32,
) -> usize {
    let mut step = 1usize;
    let mut hi = (lo + step).min(bound);
    while hi < bound && seq_offsets[hi] <= raw_seq_id {
        lo = hi;
        step <<= 1;
        hi = (lo + step).min(bound);
    }
    lo + seq_offsets[lo + 1..hi].partition_point(|&first_id| first_id <= raw_seq_id)
}

#[inline]
pub(super) fn advance_cluster_gallop(
    clusters: ClusterDirView<'_>,
    stride_first_seq: &[u32],
    cur_c: &mut usize,
    raw_seq_id: u32,
) -> Option<(usize, RawClusterMeta)> {
    let len = clusters.len();
    if *cur_c >= len {
        return None;
    }
    let seq_offsets = clusters.seq_offsets();
    let first_start = seq_offsets[*cur_c];
    if raw_seq_id < first_start {
        let idx = seq_offsets[..len].partition_point(|&first_id| first_id <= raw_seq_id);
        let c = idx.checked_sub(1)?;
        if raw_seq_id < seq_offsets[c + 1] {
            *cur_c = c + 1;
            return Some((c, clusters.hot_meta_at(c)));
        }
        return None;
    }
    if raw_seq_id < seq_offsets[*cur_c + 1] {
        let c = *cur_c;
        *cur_c = c + 1;
        return Some((c, clusters.hot_meta_at(c)));
    }
    let next_c = *cur_c + 1;
    if next_c < len && raw_seq_id < seq_offsets[next_c + 1] {
        *cur_c = next_c + 1;
        return Some((next_c, clusters.hot_meta_at(next_c)));
    }

    let c = gallop_cluster_in_seq_offsets(seq_offsets, stride_first_seq, *cur_c, len, raw_seq_id);
    if raw_seq_id < seq_offsets[c + 1] {
        *cur_c = c + 1;
        Some((c, clusters.hot_meta_at(c)))
    } else {
        *cur_c = len;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advance_iter_past_cluster_skips_small_and_large_clusters_identically() {
        let mut bm = RoaringBitmap::new();
        for id in [5u32, 6, 7, 19, 42, 60, 68, 200, 205, 500] {
            bm.insert(id);
        }

        // Small cluster [5..65) (remaining = 60 <= 64, linear drain path).
        let mut iter_small = bm.iter();
        let first = iter_small.next().expect("has first");
        assert_eq!(first, 5);
        let next_after_small = advance_iter_past_cluster_from(&mut iter_small, first, 65);
        assert_eq!(next_after_small, Some(68));

        // Large cluster [68..300) (remaining = 232 > 64, advance_to path).
        let next_after_large = advance_iter_past_cluster_from(&mut iter_small, 68, 300);
        assert_eq!(next_after_large, Some(500));
    }

    #[test]
    fn insert_range_non_run_and_monotonic_run_bitmap_never_create_run_containers() {
        use crate::metadata::{MonotonicRunBitmap, insert_range_non_run};

        // Short runs (<= 32), medium runs (<= 4096), dense (> 4096), full container (65,536),
        // multi-container spans, and non-monotonic overlapping ranges.
        let mut bm = RoaringBitmap::new();
        insert_range_non_run(&mut bm, 10, 12); // len 2
        insert_range_non_run(&mut bm, 20, 52); // len 32
        insert_range_non_run(&mut bm, 100, 300); // len 200 (Array)
        insert_range_non_run(&mut bm, 1_000, 6_000); // len 5,000 (Bitmap)
        insert_range_non_run(&mut bm, 65_536, 131_072); // exact full 65,536 container
        insert_range_non_run(&mut bm, 131_000, 200_100); // cross-boundary + overlapping non-monotonic
        insert_range_non_run(&mut bm, 50, 150); // non-monotonic overlap into container 0

        let mut expected = RoaringBitmap::new();
        expected.insert_range(10..12);
        expected.insert_range(20..52);
        expected.insert_range(100..300);
        expected.insert_range(1_000..6_000);
        expected.insert_range(65_536..131_072);
        expected.insert_range(131_000..200_100);
        expected.insert_range(50..150);

        assert_eq!(bm, expected);
        assert!(
            !bm.clone().remove_run_compression(),
            "insert_range_non_run must never leave Store::Run containers in memory"
        );

        let mut run_builder = MonotonicRunBitmap::new();
        for id in 5..8 {
            run_builder.push_monotonic(id);
        }
        run_builder.push_monotonic_range(100..5_000);
        run_builder.push_monotonic_range(65_536..131_072);
        let built = run_builder.into_bitmap();
        assert!(
            !built.clone().remove_run_compression(),
            "MonotonicRunBitmap must never leave Store::Run containers in memory"
        );
        assert_eq!(built.len(), 3 + 4_900 + 65_536);
    }
}
