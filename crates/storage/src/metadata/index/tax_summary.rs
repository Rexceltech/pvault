//! Taxonomic & Superkingdom Distribution Aggregation (`pvault_storage::metadata::index::tax_summary`).
//!
//! Co-locates top-$K$ taxon rank branch-and-bound probing, planar `seq_tax_u16`/`seq_tax_u32`
//! sidecar accumulation, and single-pass `tax_and_superkingdom_summary_for_bitmap` fusion.

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;

use pvault_core::types::TaxId;
use rayon::prelude::*;
use roaring::RoaringBitmap;

use super::{MetadataIndex, RoaringKeyRange};
use crate::reader::merge_disjoint_roaring_pair;

const MAX_TLS_TAX_COUNTS_CAP: usize = 1_048_576;

/// Niche-optimized 8-byte sparse taxonomic rank counter (`size_of::<Option<TaxRankCount>>() == 8`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TaxRankCount {
    /// 0-based rank index into `tax_dir`.
    pub rank_idx: u32,
    /// Non-zero sequence count matching this rank index.
    pub count: NonZeroU32,
}

const _: () = assert!(core::mem::size_of::<TaxRankCount>() == 8);
const _: () = assert!(core::mem::size_of::<Option<TaxRankCount>>() == 8);

impl TaxRankCount {
    #[inline]
    #[must_use]
    pub const fn try_new(rank_idx: u32, count: u32) -> Option<Self> {
        match NonZeroU32::new(count) {
            Some(c) => Some(Self { rank_idx, count: c }),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn rank_usize(self) -> usize {
        self.rank_idx as usize
    }

    #[inline]
    #[must_use]
    fn cmp_desc_count_then_rank(self, other: Self) -> core::cmp::Ordering {
        other
            .count
            .cmp(&self.count)
            .then_with(|| self.rank_idx.cmp(&other.rank_idx))
    }
}

/// Cohesive taxonomic or superkingdom summary item (`INV-SINGLE-PASS-SUMMARY`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaxonSummaryEntry {
    pub tax_id: TaxId,
    pub label: String,
    pub count: u64,
}

/// Combined top-$K$ taxon and superkingdom distributions produced in a single sidecar pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TaxonomicSummary {
    pub top_taxa: Vec<TaxonSummaryEntry>,
    pub top_superkingdoms: Vec<TaxonSummaryEntry>,
}

struct TaxAccumScratch {
    counts: Vec<u32>,
    touched_ranks: Vec<u32>,
}

impl TaxAccumScratch {
    #[inline]
    const fn new() -> Self {
        Self {
            counts: Vec::new(),
            touched_ranks: Vec::new(),
        }
    }

    #[inline]
    fn reset_and_trim_high_water(&mut self) {
        for &rank_u32 in &self.touched_ranks {
            if let Some(slot) = self.counts.get_mut(rank_u32 as usize) {
                *slot = 0;
            }
        }
        self.touched_ranks.clear();
        if self.counts.capacity() > MAX_TLS_TAX_COUNTS_CAP {
            self.counts.clear();
            self.counts.shrink_to(65_536);
        }
        if self.touched_ranks.capacity() > MAX_TLS_TAX_COUNTS_CAP {
            self.touched_ranks.shrink_to(16_384);
        }
    }
}

thread_local! {
    static TLS_TAX_ACCUM: std::cell::Cell<Option<TaxAccumScratch>> = const { std::cell::Cell::new(None) };
}

struct TlsTaxAccumGuard {
    scratch: Option<TaxAccumScratch>,
}

impl TlsTaxAccumGuard {
    #[inline]
    fn acquire(tax_dir_count: usize) -> Self {
        let mut scratch = TLS_TAX_ACCUM
            .with(std::cell::Cell::take)
            .unwrap_or_else(TaxAccumScratch::new);
        if scratch.counts.len() < tax_dir_count {
            scratch.counts.resize(tax_dir_count, 0);
        }
        scratch.touched_ranks.clear();
        Self {
            scratch: Some(scratch),
        }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut TaxAccumScratch {
        match self.scratch.as_mut() {
            Some(s) => s,
            None => unreachable!("TlsTaxAccumGuard always holds Some until Drop"),
        }
    }
}

impl Drop for TlsTaxAccumGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(mut scratch) = self.scratch.take() {
            scratch.reset_and_trim_high_water();
            TLS_TAX_ACCUM.with(|cell| cell.set(Some(scratch)));
        }
    }
}

#[inline]
pub(in crate::metadata) fn collect_sparse_tax_counts_with_tls<F>(
    tax_dir_count: usize,
    populate: F,
) -> Vec<TaxRankCount>
where
    F: FnOnce(&mut [u32], &mut Vec<u32>),
{
    let mut guard = TlsTaxAccumGuard::acquire(tax_dir_count);
    let scratch = guard.get_mut();
    populate(
        &mut scratch.counts[..tax_dir_count],
        &mut scratch.touched_ranks,
    );
    let mut pairs = Vec::with_capacity(scratch.touched_ranks.len());
    for rank_u32 in scratch.touched_ranks.drain(..) {
        let rank_idx = rank_u32 as usize;
        let cnt = scratch.counts[rank_idx];
        scratch.counts[rank_idx] = 0;
        if let Some(entry) = TaxRankCount::try_new(rank_u32, cnt) {
            pairs.push(entry);
        }
    }
    pairs
}

#[inline]
fn accumulate_u16_span(
    slice: &[u8],
    start_idx: usize,
    end_idx: usize,
    tax_dir_count: usize,
    counts: &mut [u32],
    touched_ranks: &mut Vec<u32>,
) {
    let Some(sub) = slice.get(start_idx * 2..end_idx * 2) else {
        return;
    };
    for &pair in sub.as_chunks::<2>().0 {
        let rank = u16::from_le_bytes(pair);
        if rank > 0 {
            let rank_idx = usize::from(rank - 1);
            if rank_idx < tax_dir_count {
                let prev = counts[rank_idx];
                if prev == 0 {
                    touched_ranks.push(u32::from(rank - 1));
                }
                counts[rank_idx] = prev.saturating_add(1);
            }
        }
    }
}

#[inline]
fn accumulate_u32_span(
    slice: &[u8],
    start_idx: usize,
    end_idx: usize,
    tax_dir_count: usize,
    counts: &mut [u32],
    touched_ranks: &mut Vec<u32>,
) {
    let Some(sub) = slice.get(start_idx * 4..end_idx * 4) else {
        return;
    };
    for &quad in sub.as_chunks::<4>().0 {
        let rank = u32::from_le_bytes(quad);
        if rank > 0 {
            let rank_u32 = rank - 1;
            let rank_idx = rank_u32 as usize;
            if rank_idx < tax_dir_count {
                let prev = counts[rank_idx];
                if prev == 0 {
                    touched_ranks.push(rank_u32);
                }
                counts[rank_idx] = prev.saturating_add(1);
            }
        }
    }
}

#[inline]
fn for_each_contiguous_bitmap_span<F>(
    members: &RoaringBitmap,
    chunk_start_seq: u32,
    chunk_end_seq: u64,
    max_idx: usize,
    mut on_span: F,
) where
    F: FnMut(usize, usize),
{
    let mut iter = members.iter();
    if chunk_start_seq > 0 {
        iter.advance_to(chunk_start_seq);
    }
    let Some(first_raw) = iter.next() else {
        return;
    };
    if u64::from(first_raw) >= chunk_end_seq || (first_raw as usize) >= max_idx {
        return;
    }
    let mut run_start = first_raw as usize;
    let mut run_end = run_start + 1;
    for seq_raw in iter {
        if u64::from(seq_raw) >= chunk_end_seq {
            break;
        }
        let idx = seq_raw as usize;
        if idx >= max_idx {
            break;
        }
        if idx == run_end {
            run_end = idx + 1;
        } else {
            on_span(run_start, run_end);
            run_start = idx;
            run_end = idx + 1;
        }
    }
    on_span(run_start, run_end);
}

impl MetadataIndex {
    pub(in crate::metadata) fn accumulate_seq_tax_counts(
        &self,
        members: &RoaringBitmap,
        counts: &mut [u32],
        touched_ranks: &mut Vec<u32>,
    ) {
        let tax_dir_count = counts.len();
        if self.data.seq_tax_u16_count > 0 {
            let Some(slice) = self.data.raw_bytes.get(self.data.seq_tax_u16_span.clone()) else {
                return;
            };
            let max_idx = self.data.seq_tax_u16_count;
            for_each_contiguous_bitmap_span(
                members,
                0,
                max_idx as u64,
                max_idx,
                |run_start, run_end| {
                    accumulate_u16_span(
                        slice,
                        run_start,
                        run_end,
                        tax_dir_count,
                        counts,
                        touched_ranks,
                    );
                },
            );
        } else if self.data.seq_tax_u32_count > 0 {
            let Some(slice) = self.data.raw_bytes.get(self.data.seq_tax_u32_span.clone()) else {
                return;
            };
            let max_idx = self.data.seq_tax_u32_count;
            for_each_contiguous_bitmap_span(
                members,
                0,
                max_idx as u64,
                max_idx,
                |run_start, run_end| {
                    accumulate_u32_span(
                        slice,
                        run_start,
                        run_end,
                        tax_dir_count,
                        counts,
                        touched_ranks,
                    );
                },
            );
        }
    }

    pub(in crate::metadata) fn accumulate_seq_tax_counts_parallel(
        &self,
        members: &RoaringBitmap,
        tax_dir_count: usize,
    ) -> Vec<TaxRankCount> {
        let is_u16 = self.data.seq_tax_u16_count > 0;
        let max_idx = if is_u16 {
            self.data.seq_tax_u16_count
        } else {
            self.data.seq_tax_u32_count
        };
        if max_idx == 0 || tax_dir_count == 0 {
            return Vec::new();
        }
        let span = if is_u16 {
            self.data.seq_tax_u16_span.clone()
        } else {
            self.data.seq_tax_u32_span.clone()
        };
        let Some(slice) = self.data.raw_bytes.get(span) else {
            return Vec::new();
        };

        let target_chunks = rayon::current_num_threads().clamp(4, 16);
        let blocks_per_chunk = max_idx.div_ceil(65_536).div_ceil(target_chunks).max(1);
        let chunk_len = blocks_per_chunk * 65_536;
        let num_chunks = max_idx.div_ceil(chunk_len);

        let chunk_sparse: Vec<Vec<TaxRankCount>> = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let start_idx = chunk_idx * chunk_len;
                let end_idx = (start_idx + chunk_len).min(max_idx);
                let Ok(chunk_start_seq) = u32::try_from(start_idx) else {
                    return Vec::new();
                };
                let chunk_end_seq = end_idx as u64;
                collect_sparse_tax_counts_with_tls(tax_dir_count, |counts, touched_ranks| {
                    if is_u16 {
                        for_each_contiguous_bitmap_span(
                            members,
                            chunk_start_seq,
                            chunk_end_seq,
                            max_idx,
                            |run_start, run_end| {
                                accumulate_u16_span(
                                    slice,
                                    run_start,
                                    run_end,
                                    tax_dir_count,
                                    counts,
                                    touched_ranks,
                                );
                            },
                        );
                    } else {
                        for_each_contiguous_bitmap_span(
                            members,
                            chunk_start_seq,
                            chunk_end_seq,
                            max_idx,
                            |run_start, run_end| {
                                accumulate_u32_span(
                                    slice,
                                    run_start,
                                    run_end,
                                    tax_dir_count,
                                    counts,
                                    touched_ranks,
                                );
                            },
                        );
                    }
                })
            })
            .collect();

        collect_sparse_tax_counts_with_tls(tax_dir_count, |counts, touched_ranks| {
            for pairs in &chunk_sparse {
                for &rc in pairs {
                    let rank_idx = rc.rank_usize();
                    if rank_idx < tax_dir_count {
                        let prev = counts[rank_idx];
                        if prev == 0 {
                            touched_ranks.push(rc.rank_idx);
                        }
                        counts[rank_idx] = prev.saturating_add(rc.count.get());
                    }
                }
            }
        })
    }

    #[inline]
    fn collect_small_bitmap_tax_counts(
        &self,
        members: &RoaringBitmap,
        members_len: u64,
    ) -> Vec<TaxRankCount> {
        let mut ranks: Vec<u32> = Vec::with_capacity(usize::try_from(members_len).unwrap_or(0));
        for seq_raw in members {
            if let Some(rank_idx) = self.seq_tax_rank_idx(seq_raw)
                && let Ok(rank_u32) = u32::try_from(rank_idx)
            {
                ranks.push(rank_u32);
            }
        }
        if ranks.is_empty() {
            return Vec::new();
        }
        ranks.sort_unstable();
        let mut out = Vec::with_capacity(ranks.len());
        let mut cur_rank = ranks[0];
        let mut cur_cnt = 1u32;
        for &r in &ranks[1..] {
            if r == cur_rank {
                cur_cnt = cur_cnt.saturating_add(1);
            } else {
                if let Some(rc) = TaxRankCount::try_new(cur_rank, cur_cnt) {
                    out.push(rc);
                }
                cur_rank = r;
                cur_cnt = 1;
            }
        }
        if let Some(rc) = TaxRankCount::try_new(cur_rank, cur_cnt) {
            out.push(rc);
        }
        out
    }

    #[inline]
    fn collect_sidecar_tax_rank_counts(
        &self,
        members: &RoaringBitmap,
        members_len: u64,
        tax_dir_count: usize,
    ) -> Vec<TaxRankCount> {
        if members_len <= 4_096 {
            self.collect_small_bitmap_tax_counts(members, members_len)
        } else if members_len >= 131_072 {
            self.accumulate_seq_tax_counts_parallel(members, tax_dir_count)
        } else {
            collect_sparse_tax_counts_with_tls(tax_dir_count, |counts, touched_ranks| {
                self.accumulate_seq_tax_counts(members, counts, touched_ranks);
            })
        }
    }

    #[inline]
    fn probe_tax_desc_entry(
        &self,
        desc_pos: usize,
        rank_idx: usize,
        members: &RoaringBitmap,
        key_range: Option<RoaringKeyRange>,
    ) -> u32 {
        if key_range.is_some_and(|kr| !self.tax_bitmap_has_key_range_by_rank(rank_idx, kr)) {
            return 0;
        }
        if desc_pos < Self::CACHED_TOP_TAX_BITMAPS {
            let Some(bm) = self.top_tax_bitmap_at_desc_pos(desc_pos, rank_idx) else {
                return 0;
            };
            u32::try_from(bm.intersection_len(members)).unwrap_or(u32::MAX)
        } else {
            let Some(bm) = self.bitmap_for_tax_rank(rank_idx) else {
                return 0;
            };
            u32::try_from(bm.intersection_len(members)).unwrap_or(u32::MAX)
        }
    }

    fn try_top_k_tax_counts_branch_and_bound(
        &self,
        members: &RoaringBitmap,
        members_len: u64,
        limit: usize,
        allow_fallback: bool,
    ) -> Option<Vec<TaxRankCount>> {
        if limit == 0 {
            return None;
        }
        let desc_ranks = self.tax_desc_cardinality_order();
        if desc_ranks.is_empty() {
            return Some(Vec::new());
        }
        let key_range = RoaringKeyRange::from_bitmap(members);

        if members_len >= 65_536 && desc_ranks.len() > limit {
            return self.try_top_k_tax_counts_parallel_batch(
                desc_ranks,
                members,
                members_len,
                key_range,
                limit,
                allow_fallback,
            );
        }

        let mut top_k: Vec<TaxRankCount> = Vec::with_capacity(limit + 1);
        let early_check_pos = 16usize.max(limit * 2);
        let hard_probe_cap = Self::CACHED_TOP_TAX_BITMAPS;
        let mut checked_cutoff = false;

        for (desc_pos, &(total_card, rank_u32)) in desc_ranks.iter().enumerate() {
            let rank_idx = rank_u32 as usize;
            if top_k.len() == limit {
                let kth = top_k[limit - 1];
                let kth_count = kth.count.get();
                if total_card < kth_count {
                    return Some(top_k);
                }
                if allow_fallback && desc_pos >= early_check_pos && !checked_cutoff {
                    checked_cutoff = true;
                    let cutoff = desc_pos
                        + desc_ranks[desc_pos..].partition_point(|&(tc, _)| tc >= kth_count);
                    if cutoff > hard_probe_cap {
                        return None;
                    }
                }
                if total_card == kth_count && rank_u32 > kth.rank_idx {
                    continue;
                }
            } else if allow_fallback && desc_pos >= 64usize.max(limit * 4) {
                return None;
            }

            let cnt = self.probe_tax_desc_entry(desc_pos, rank_idx, members, key_range);
            if let Some(candidate) = TaxRankCount::try_new(rank_u32, cnt)
                && (top_k.len() < limit
                    || candidate.cmp_desc_count_then_rank(top_k[limit - 1]).is_lt())
            {
                let pos = top_k.partition_point(|&x| x.cmp_desc_count_then_rank(candidate).is_le());
                top_k.insert(pos, candidate);
                top_k.truncate(limit);
            }
        }
        Some(top_k)
    }

    fn try_top_k_tax_counts_parallel_batch(
        &self,
        desc_ranks: &[(u32, u32)],
        members: &RoaringBitmap,
        members_len: u64,
        key_range: Option<RoaringKeyRange>,
        limit: usize,
        allow_fallback: bool,
    ) -> Option<Vec<TaxRankCount>> {
        if allow_fallback && members_len < 1_048_576 && desc_ranks.len() >= 2 {
            let c0 = self.probe_tax_desc_entry(0, desc_ranks[0].1 as usize, members, key_range);
            let c1 = self.probe_tax_desc_entry(1, desc_ranks[1].1 as usize, members, key_range);
            if u64::from(c0) + u64::from(c1) < members_len / 64 {
                return None;
            }
        }
        let init_batch = (limit * 4).clamp(16, 32).min(desc_ranks.len());
        let mut top_k: Vec<TaxRankCount> = (0..init_batch)
            .into_par_iter()
            .filter_map(|desc_pos| {
                let (_, rank_u32) = desc_ranks[desc_pos];
                let cnt =
                    self.probe_tax_desc_entry(desc_pos, rank_u32 as usize, members, key_range);
                TaxRankCount::try_new(rank_u32, cnt)
            })
            .collect();
        top_k.sort_unstable_by(|&a, &b| a.cmp_desc_count_then_rank(b));
        if top_k.len() > limit {
            top_k.truncate(limit);
        }
        if init_batch >= desc_ranks.len() {
            return Some(top_k);
        }
        if top_k.len() < limit {
            if allow_fallback {
                return None;
            }
            return Some(top_k);
        }
        let kth = top_k[limit - 1];
        let kth_count = kth.count.get();
        let cutoff =
            init_batch + desc_ranks[init_batch..].partition_point(|&(tc, _)| tc >= kth_count);
        if cutoff <= init_batch {
            return Some(top_k);
        }
        if allow_fallback && cutoff > Self::CACHED_TOP_TAX_BITMAPS {
            return None;
        }
        let extra: Vec<TaxRankCount> = (init_batch..cutoff)
            .into_par_iter()
            .filter_map(|desc_pos| {
                let (total_card, rank_u32) = desc_ranks[desc_pos];
                if total_card < kth_count || (total_card == kth_count && rank_u32 > kth.rank_idx) {
                    return None;
                }
                let cnt =
                    self.probe_tax_desc_entry(desc_pos, rank_u32 as usize, members, key_range);
                if cnt > kth_count || (cnt == kth_count && rank_u32 < kth.rank_idx) {
                    TaxRankCount::try_new(rank_u32, cnt)
                } else {
                    None
                }
            })
            .collect();
        if !extra.is_empty() {
            top_k.extend(extra);
            top_k.sort_unstable_by(|&a, &b| a.cmp_desc_count_then_rank(b));
            top_k.truncate(limit);
        }
        Some(top_k)
    }

    #[inline]
    fn select_top_k_tax_entries(
        &self,
        mut ranked_counts: Vec<TaxRankCount>,
        limit: usize,
    ) -> Vec<(TaxId, String, u32)> {
        if limit > 0 && ranked_counts.len() > limit {
            ranked_counts.select_nth_unstable_by(limit - 1, |&a, &b| a.cmp_desc_count_then_rank(b));
            ranked_counts.truncate(limit);
        }
        ranked_counts.sort_unstable_by(|&a, &b| a.cmp_desc_count_then_rank(b));

        let mut out = Vec::with_capacity(ranked_counts.len());
        for rc in ranked_counts {
            if let Some(entry) = self.tax_dir_entry(rc.rank_usize())
                && let Some(tid) = TaxId::new(entry.key_id)
            {
                out.push((tid, self.taxon_display_label(tid), rc.count.get()));
            }
        }
        out
    }

    /// Computes taxonomic distribution `(TaxId, display_label, member_count)` for an arbitrary
    /// `RoaringBitmap` of cluster/filtered members in $O(\min(|C|, K_{\text{taxa}}))$ time
    /// (`INV-TAX-HIST-TOPK` & `INV-P3-SUMMARY-AND-FUSED-EVAL`).
    #[must_use]
    pub fn list_tax_counts_for_bitmap(
        &self,
        members: &RoaringBitmap,
        limit: usize,
    ) -> Vec<(TaxId, String, u32)> {
        if members.is_empty() {
            return Vec::new();
        }
        let tax_dir_count = self.tax_dir_count();
        if tax_dir_count == 0 {
            return Vec::new();
        }

        let members_len = members.len();
        let has_sidecar = self.has_seq_tax_sidecar();
        if limit > 0
            && limit <= Self::CACHED_TOP_TAX_BITMAPS
            && (!has_sidecar || members_len >= 65_536)
            && let Some(top_k) =
                self.try_top_k_tax_counts_branch_and_bound(members, members_len, limit, has_sidecar)
        {
            let mut out = Vec::with_capacity(top_k.len());
            for rc in top_k {
                if let Some(entry) = self.tax_dir_entry(rc.rank_usize())
                    && let Some(tid) = TaxId::new(entry.key_id)
                {
                    out.push((tid, self.taxon_display_label(tid), rc.count.get()));
                }
            }
            return out;
        }

        let ranked_counts = if has_sidecar {
            self.collect_sidecar_tax_rank_counts(members, members_len, tax_dir_count)
        } else {
            self.collect_bitmap_intersection_tax_rank_counts(members, tax_dir_count)
        };
        self.select_top_k_tax_entries(ranked_counts, limit)
    }

    fn collect_bitmap_intersection_tax_rank_counts(
        &self,
        members: &RoaringBitmap,
        tax_dir_count: usize,
    ) -> Vec<TaxRankCount> {
        let key_range = RoaringKeyRange::from_bitmap(members);
        let mut acc = Vec::with_capacity(tax_dir_count);
        for rank_idx in 0..tax_dir_count {
            if key_range.is_some_and(|kr| !self.tax_bitmap_has_key_range_by_rank(rank_idx, kr)) {
                continue;
            }
            if let Some(bm) = self.bitmap_for_tax_rank(rank_idx)
                && let Ok(rank_u32) = u32::try_from(rank_idx)
            {
                let cnt = u32::try_from(bm.intersection_len(members)).unwrap_or(u32::MAX);
                if let Some(rc) = TaxRankCount::try_new(rank_u32, cnt) {
                    acc.push(rc);
                }
            }
        }
        acc
    }

    fn build_superkingdom_bitmaps_from_planar(
        &self,
        n_sk: usize,
        rank_to_sk_slot: &[u8],
    ) -> Vec<RoaringBitmap> {
        let is_u16 = self.data.seq_tax_u16_count > 0;
        let max_idx = if is_u16 {
            self.data.seq_tax_u16_count
        } else {
            self.data.seq_tax_u32_count
        };
        let span = if is_u16 {
            self.data.seq_tax_u16_span.clone()
        } else {
            self.data.seq_tax_u32_span.clone()
        };
        let Some(slice) = self.data.raw_bytes.get(span) else {
            return vec![RoaringBitmap::new(); n_sk];
        };

        let target_chunks = (rayon::current_num_threads() * 2).clamp(4, 32);
        let blocks_per_chunk = max_idx.div_ceil(65_536).div_ceil(target_chunks).max(1);
        let chunk_len = blocks_per_chunk * 65_536;
        let num_chunks = max_idx.div_ceil(chunk_len);

        (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let start_idx = chunk_idx * chunk_len;
                let end_idx = (start_idx + chunk_len).min(max_idx);
                let mut local_runs: Vec<crate::metadata::MonotonicRunBitmap> = (0..n_sk)
                    .map(|_| crate::metadata::MonotonicRunBitmap::new())
                    .collect();
                if is_u16 {
                    if let Some(sub) = slice.get(start_idx * 2..end_idx * 2) {
                        for (rel, &pair) in sub.as_chunks::<2>().0.iter().enumerate() {
                            let r1 = usize::from(u16::from_le_bytes(pair));
                            if let Some(&slot) = rank_to_sk_slot.get(r1)
                                && slot > 0
                                && let Ok(seq_id) = u32::try_from(start_idx + rel)
                            {
                                local_runs[usize::from(slot - 1)].push_monotonic(seq_id);
                            }
                        }
                    }
                } else if let Some(sub) = slice.get(start_idx * 4..end_idx * 4) {
                    for (rel, &quad) in sub.as_chunks::<4>().0.iter().enumerate() {
                        let r1 = u32::from_le_bytes(quad) as usize;
                        if let Some(&slot) = rank_to_sk_slot.get(r1)
                            && slot > 0
                            && let Ok(seq_id) = u32::try_from(start_idx + rel)
                        {
                            local_runs[usize::from(slot - 1)].push_monotonic(seq_id);
                        }
                    }
                }
                local_runs
                    .into_iter()
                    .map(crate::metadata::MonotonicRunBitmap::into_bitmap)
                    .collect::<Vec<RoaringBitmap>>()
            })
            .reduce(
                || (0..n_sk).map(|_| RoaringBitmap::new()).collect(),
                |mut lhs, rhs| {
                    for (a, b) in lhs.iter_mut().zip(rhs) {
                        *a = merge_disjoint_roaring_pair(core::mem::take(a), b);
                    }
                    lhs
                },
            )
    }

    fn superkingdom_bitmaps(&self) -> &[(TaxId, RoaringBitmap)] {
        self.superkingdom_bitmaps.get_or_init(|| {
            let Some(pvtax) = self.data.taxonomy.as_ref() else {
                return Arc::from([]);
            };
            let n_tax = self.tax_dir_count();
            if n_tax == 0 {
                return Arc::from([]);
            }
            let max_real_tax_id = pvtax.max_tax_id();
            let mut sk_ids: Vec<TaxId> = Vec::with_capacity(8);
            let mut sk_ranks: Vec<Vec<usize>> = Vec::with_capacity(8);
            let mut rank_to_sk_slot = vec![0u8; n_tax + 1];

            for rank_idx in 0..n_tax {
                let Some(entry) = self.tax_dir_entry(rank_idx) else {
                    break;
                };
                if entry.key_id > max_real_tax_id {
                    break;
                }
                if let Some(tid) = TaxId::new(entry.key_id)
                    && let Some(sk_id) = pvtax.superkingdom_tax_id(tid)
                {
                    let slot_idx = if let Some(pos) = sk_ids.iter().position(|&id| id == sk_id) {
                        pos
                    } else if sk_ids.len() < 254 {
                        let pos = sk_ids.len();
                        sk_ids.push(sk_id);
                        sk_ranks.push(Vec::new());
                        pos
                    } else {
                        continue;
                    };
                    sk_ranks[slot_idx].push(rank_idx);
                    if let Ok(slot_u8) = u8::try_from(slot_idx + 1) {
                        rank_to_sk_slot[rank_idx + 1] = slot_u8;
                    }
                }
            }
            if sk_ids.is_empty() {
                return Arc::from([]);
            }

            let bitmaps = if self.has_seq_tax_sidecar() && n_tax > 512 {
                self.build_superkingdom_bitmaps_from_planar(sk_ids.len(), &rank_to_sk_slot)
            } else {
                use roaring::MultiOps;
                sk_ranks
                    .into_iter()
                    .map(|ranks| {
                        let bms: Vec<RoaringBitmap> = ranks
                            .into_iter()
                            .filter_map(|r| self.bitmap_for_tax_rank(r))
                            .collect();
                        match bms.len() {
                            0 => RoaringBitmap::new(),
                            1 => bms.into_iter().next().unwrap_or_default(),
                            _ => bms.union(),
                        }
                    })
                    .collect()
            };

            let mut out: Vec<(TaxId, RoaringBitmap)> = sk_ids
                .into_iter()
                .zip(bitmaps)
                .filter(|(_, bm)| !bm.is_empty())
                .collect();
            out.sort_unstable_by(|a, b| {
                b.1.len()
                    .cmp(&a.1.len())
                    .then_with(|| a.0.get().cmp(&b.0.get()))
            });
            Arc::from(out)
        })
    }

    fn superkingdom_entries_from_cached_bitmaps(
        &self,
        pvtax: &crate::taxonomy::TaxPvtaxView,
        members: &RoaringBitmap,
        limit: usize,
    ) -> Vec<(TaxId, String, u64)> {
        let mut sk_counts = HashMap::<TaxId, u64>::new();
        for (sk_id, sk_bm) in self.superkingdom_bitmaps() {
            let cnt = sk_bm.intersection_len(members);
            if cnt > 0 {
                sk_counts.insert(*sk_id, cnt);
            }
        }
        Self::finalize_superkingdom_counts(pvtax, sk_counts, limit)
    }

    /// Aggregates sequence counts by superkingdom/domain (`Bacteria`, `Eukaryota`, `Archaea`, `Viruses`)
    /// when a companion `tax.pvtax` side-table is attached (`RM-89`).
    #[must_use]
    pub fn top_superkingdoms_for_bitmap(
        &self,
        members: &RoaringBitmap,
        limit: usize,
    ) -> Vec<(TaxId, String, u64)> {
        if limit == 0 || members.is_empty() {
            return Vec::new();
        }
        let Some(pvtax) = self.data.taxonomy.as_ref() else {
            return Vec::new();
        };
        let n_tax = self.tax_dir_count();
        if n_tax == 0 {
            return Vec::new();
        }
        let members_len = members.len();
        let is_full_vault = members_len == u64::from(self.data.num_seqs);
        if is_full_vault {
            return self.superkingdom_entries_for_full_vault(pvtax, n_tax, limit);
        }
        if members_len >= 65_536 || !self.has_seq_tax_sidecar() {
            return self.superkingdom_entries_from_cached_bitmaps(pvtax, members, limit);
        }
        let sparse = self.collect_sidecar_tax_rank_counts(members, members_len, n_tax);
        self.superkingdom_entries_from_sparse(pvtax, &sparse, limit)
    }

    fn superkingdom_entries_for_full_vault(
        &self,
        pvtax: &crate::taxonomy::TaxPvtaxView,
        n_tax: usize,
        limit: usize,
    ) -> Vec<(TaxId, String, u64)> {
        let mut sk_counts = HashMap::<TaxId, u64>::new();
        for rank_idx in 0..n_tax {
            let Some(entry) = self.tax_dir_entry(rank_idx) else {
                continue;
            };
            let Some(tid) = TaxId::new(entry.key_id) else {
                continue;
            };
            let Some(sk_id) = pvtax.superkingdom_tax_id(tid) else {
                continue;
            };
            let cnt = self.tax_bitmap_cardinality_by_rank(rank_idx).unwrap_or(0);
            if cnt > 0 {
                *sk_counts.entry(sk_id).or_insert(0) += cnt;
            }
        }
        Self::finalize_superkingdom_counts(pvtax, sk_counts, limit)
    }

    fn superkingdom_entries_from_sparse(
        &self,
        pvtax: &crate::taxonomy::TaxPvtaxView,
        sparse: &[TaxRankCount],
        limit: usize,
    ) -> Vec<(TaxId, String, u64)> {
        let mut sk_counts = HashMap::<TaxId, u64>::new();
        for &rc in sparse {
            if let Some(entry) = self.tax_dir_entry(rc.rank_usize())
                && let Some(tid) = TaxId::new(entry.key_id)
                && let Some(sk_id) = pvtax.superkingdom_tax_id(tid)
            {
                *sk_counts.entry(sk_id).or_insert(0) += u64::from(rc.count.get());
            }
        }
        Self::finalize_superkingdom_counts(pvtax, sk_counts, limit)
    }

    fn finalize_superkingdom_counts(
        pvtax: &crate::taxonomy::TaxPvtaxView,
        sk_counts: HashMap<TaxId, u64>,
        limit: usize,
    ) -> Vec<(TaxId, String, u64)> {
        let mut out: Vec<(TaxId, String, u64)> = sk_counts
            .into_iter()
            .map(|(sk_id, cnt)| {
                let name = pvtax
                    .scientific_name(sk_id)
                    .map_or_else(|| format!("TaxId:{}", sk_id.get()), str::to_string);
                (sk_id, name, cnt)
            })
            .collect();
        out.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.get().cmp(&b.0.get())));
        out.truncate(limit);
        out
    }

    /// Computes both `top_taxa` and `top_superkingdoms` in a single pass over `seq_tax` (`INV-SINGLE-PASS-SUMMARY`).
    #[must_use]
    pub fn tax_and_superkingdom_summary_for_bitmap(
        &self,
        members: &RoaringBitmap,
        top_tax_limit: usize,
        sk_limit: usize,
    ) -> TaxonomicSummary {
        if members.is_empty() {
            return TaxonomicSummary::default();
        }
        let n_tax = self.tax_dir_count();
        if n_tax == 0 {
            return TaxonomicSummary::default();
        }
        let members_len = members.len();
        let is_full_vault = members_len == u64::from(self.data.num_seqs);

        if let Some(pvtax) = self.data.taxonomy.as_ref()
            && !is_full_vault
            && members_len < 65_536
            && self.has_seq_tax_sidecar()
            && sk_limit > 0
        {
            let sparse = self.collect_sidecar_tax_rank_counts(members, members_len, n_tax);
            let sk_tuples = self.superkingdom_entries_from_sparse(pvtax, &sparse, sk_limit);
            let tax_tuples = self.select_top_k_tax_entries(sparse, top_tax_limit);
            return TaxonomicSummary {
                top_taxa: tax_tuples
                    .into_iter()
                    .map(|(tax_id, label, count)| TaxonSummaryEntry {
                        tax_id,
                        label,
                        count: u64::from(count),
                    })
                    .collect(),
                top_superkingdoms: sk_tuples
                    .into_iter()
                    .map(|(tax_id, label, count)| TaxonSummaryEntry {
                        tax_id,
                        label,
                        count,
                    })
                    .collect(),
            };
        }

        let top_taxa = self
            .list_tax_counts_for_bitmap(members, top_tax_limit)
            .into_iter()
            .map(|(tax_id, label, count)| TaxonSummaryEntry {
                tax_id,
                label,
                count: u64::from(count),
            })
            .collect();
        let top_superkingdoms = self
            .top_superkingdoms_for_bitmap(members, sk_limit)
            .into_iter()
            .map(|(tax_id, label, count)| TaxonSummaryEntry {
                tax_id,
                label,
                count,
            })
            .collect();
        TaxonomicSummary {
            top_taxa,
            top_superkingdoms,
        }
    }
}
