//! Taxonomic & Superkingdom Distribution Aggregation (`pvault_storage::metadata::index::tax_summary`).
//!
//! Co-locates top-$K$ taxon rank branch-and-bound probing, planar `seq_tax_u16`/`seq_tax_u32`
//! sidecar accumulation, and single-pass `tax_and_superkingdom_summary_for_bitmap` fusion.

use std::num::{NonZeroU8, NonZeroU32};
use std::sync::Arc;

use pvault_core::types::TaxId;
use rayon::prelude::*;
use roaring::RoaringBitmap;

use super::{MetadataIndex, RoaringKeyRange};

const MAX_TLS_TAX_COUNTS_CAP: usize = 1_048_576;
const MAX_SUPERKINGDOM_SLOTS: usize = 8;

/// 1-based superkingdom slot index (`1..=8`, representing `Bacteria`, `Eukaryota`, `Archaea`,
/// `Viruses`, etc.) with 1-byte `NonZeroU8` niche optimization (`size_of::<Option<SuperkingdomSlot>>() == 1`,
/// `INV-TAX-SUPERKINGDOM-ROLLUP-2`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SuperkingdomSlot(NonZeroU8);

const _: () = assert!(core::mem::size_of::<SuperkingdomSlot>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SuperkingdomSlot>>() == 1);

impl SuperkingdomSlot {
    #[inline]
    #[must_use]
    pub const fn from_zero_based(idx: usize) -> Option<Self> {
        if idx >= MAX_SUPERKINGDOM_SLOTS {
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "idx < MAX_SUPERKINGDOM_SLOTS (8) guarantees idx + 1 fits in u8"
        )]
        match NonZeroU8::new((idx as u8) + 1) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn zero_based_index(self) -> usize {
        (self.0.get() - 1) as usize
    }
}

/// Compact `1 B/taxon` lookup table mapping `1-based tax_rank` (`1..=n_tax`, with `0` unmapped)
/// to its [`SuperkingdomSlot`] (`INV-TAX-SUPERKINGDOM-ROLLUP-2`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SuperkingdomRankLut {
    /// Indexed by `rank_idx + 1` (`0..=n_tax`); `slots_by_rank[0]` is always `None`.
    pub slots_by_rank: Box<[Option<SuperkingdomSlot>]>,
    /// Distinct superkingdom `TaxId`s (`<= 8` entries) ordered by discovery rank.
    pub superkingdom_ids: Box<[TaxId]>,
}

impl SuperkingdomRankLut {
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.superkingdom_ids.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn slot_for_zero_based_rank(&self, rank_idx: usize) -> Option<SuperkingdomSlot> {
        self.slots_by_rank.get(rank_idx + 1).copied().flatten()
    }

    #[inline]
    #[must_use]
    pub fn slot_for_one_based_rank(&self, rank_1based: usize) -> Option<SuperkingdomSlot> {
        self.slots_by_rank.get(rank_1based).copied().flatten()
    }
}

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
    dirty_prefix_len: usize,
}

impl TaxAccumScratch {
    #[inline]
    const fn new() -> Self {
        Self {
            counts: Vec::new(),
            touched_ranks: Vec::new(),
            dirty_prefix_len: 0,
        }
    }

    #[inline]
    fn reset_and_trim_high_water(&mut self) {
        if self.dirty_prefix_len > 0 {
            let end = self.dirty_prefix_len.min(self.counts.len());
            self.counts[..end].fill(0);
            self.dirty_prefix_len = 0;
        }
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
    fn acquire(required_len: usize) -> Self {
        let mut scratch = TLS_TAX_ACCUM
            .with(std::cell::Cell::take)
            .unwrap_or_else(TaxAccumScratch::new);
        if scratch.counts.len() < required_len {
            scratch.counts.resize(required_len, 0);
        }
        scratch.touched_ranks.clear();
        scratch.dirty_prefix_len = 0;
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
fn flush_tax_rank_run(
    rank: u32,
    run_len: u32,
    tax_dir_count: usize,
    counts: &mut [u32],
    touched_ranks: &mut Vec<u32>,
) {
    if rank > 0 && run_len > 0 {
        let rank_u32 = rank - 1;
        let rank_idx = rank_u32 as usize;
        if rank_idx < tax_dir_count {
            let prev = counts[rank_idx];
            if prev == 0 {
                touched_ranks.push(rank_u32);
            }
            counts[rank_idx] = prev.saturating_add(run_len);
        }
    }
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
    let mut cur_rank = 0u32;
    let mut cur_len = 0u32;
    for &pair in sub.as_chunks::<2>().0 {
        let rank = u32::from(u16::from_le_bytes(pair));
        if rank == cur_rank {
            cur_len = cur_len.saturating_add(1);
        } else {
            flush_tax_rank_run(cur_rank, cur_len, tax_dir_count, counts, touched_ranks);
            cur_rank = rank;
            cur_len = 1;
        }
    }
    flush_tax_rank_run(cur_rank, cur_len, tax_dir_count, counts, touched_ranks);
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
    let mut cur_rank = 0u32;
    let mut cur_len = 0u32;
    for &quad in sub.as_chunks::<4>().0 {
        let rank = u32::from_le_bytes(quad);
        if rank == cur_rank {
            cur_len = cur_len.saturating_add(1);
        } else {
            flush_tax_rank_run(cur_rank, cur_len, tax_dir_count, counts, touched_ranks);
            cur_rank = rank;
            cur_len = 1;
        }
    }
    flush_tax_rank_run(cur_rank, cur_len, tax_dir_count, counts, touched_ranks);
}

#[inline]
fn accumulate_u16_span_direct_1based(
    slice: &[u8],
    start_idx: usize,
    end_idx: usize,
    counts_1based: &mut [u32; 65_536],
) {
    let Some(sub) = slice.get(start_idx * 2..end_idx * 2) else {
        return;
    };
    for &pair in sub.as_chunks::<2>().0 {
        let rank = u16::from_le_bytes(pair) as usize;
        counts_1based[rank] = counts_1based[rank].saturating_add(1);
    }
}

#[inline]
fn accumulate_u32_span_direct_1based(
    slice: &[u8],
    start_idx: usize,
    end_idx: usize,
    counts_1based: &mut [u32],
) {
    let Some(sub) = slice.get(start_idx * 4..end_idx * 4) else {
        return;
    };
    for &quad in sub.as_chunks::<4>().0 {
        let rank = u32::from_le_bytes(quad) as usize;
        if let Some(slot) = counts_1based.get_mut(rank) {
            *slot = slot.saturating_add(1);
        }
    }
}

#[inline]
fn push_bounded_top_k_tax(top_k: &mut Vec<TaxRankCount>, candidate: TaxRankCount, limit: usize) {
    if limit == 0 {
        return;
    }
    if top_k.len() == limit && !candidate.cmp_desc_count_then_rank(top_k[limit - 1]).is_lt() {
        return;
    }
    let pos = top_k.partition_point(|&x| x.cmp_desc_count_then_rank(candidate).is_le());
    top_k.insert(pos, candidate);
    if top_k.len() > limit {
        top_k.truncate(limit);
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
    let limit_u64 = chunk_end_seq.min(max_idx as u64);
    let limit = usize::try_from(limit_u64).unwrap_or(max_idx);
    if (chunk_start_seq as usize) >= limit {
        return;
    }
    let mut iter = members.iter();
    if chunk_start_seq > 0 {
        iter.advance_to(chunk_start_seq);
    }
    while let Some(range) = iter.next_range() {
        let start = *range.start() as usize;
        if start >= limit {
            break;
        }
        let end_excl_u64 = (u64::from(*range.end()) + 1).min(limit_u64);
        let end_excl = usize::try_from(end_excl_u64).unwrap_or(limit);
        if start < end_excl {
            on_span(start, end_excl);
        }
        if end_excl >= limit {
            break;
        }
    }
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

    #[inline]
    fn accumulate_chunk_direct_1based(
        slice: &[u8],
        members: &RoaringBitmap,
        chunk_start_seq: u32,
        chunk_end_seq: u64,
        max_idx: usize,
        is_u16: bool,
        counts_1based: &mut [u32],
    ) {
        if is_u16 && let Some(counts_u16) = counts_1based.first_chunk_mut::<65_536>() {
            for_each_contiguous_bitmap_span(
                members,
                chunk_start_seq,
                chunk_end_seq,
                max_idx,
                |run_start, run_end| {
                    accumulate_u16_span_direct_1based(slice, run_start, run_end, counts_u16);
                },
            );
        } else {
            for_each_contiguous_bitmap_span(
                members,
                chunk_start_seq,
                chunk_end_seq,
                max_idx,
                |run_start, run_end| {
                    accumulate_u32_span_direct_1based(slice, run_start, run_end, counts_1based);
                },
            );
        }
    }

    fn accumulate_dense_1based_with_tls<R, F>(
        &self,
        members: &RoaringBitmap,
        tax_dir_count: usize,
        consume: F,
    ) -> R
    where
        F: FnOnce(&mut [u32]) -> R,
    {
        let is_u16 = self.data.seq_tax_u16_count > 0;
        let max_idx = if is_u16 {
            self.data.seq_tax_u16_count
        } else {
            self.data.seq_tax_u32_count
        };
        if max_idx == 0 || tax_dir_count == 0 {
            return consume(&mut []);
        }
        let span = if is_u16 {
            self.data.seq_tax_u16_span.clone()
        } else {
            self.data.seq_tax_u32_span.clone()
        };
        let Some(slice) = self.data.raw_bytes.get(span) else {
            return consume(&mut []);
        };
        let dense_len = if is_u16 {
            65_536usize.max(tax_dir_count + 1)
        } else {
            tax_dir_count + 1
        };

        let target_chunks = rayon::current_num_threads().clamp(4, 16);
        let blocks_per_chunk = max_idx.div_ceil(65_536).div_ceil(target_chunks).max(1);
        let chunk_len = blocks_per_chunk * 65_536;
        let num_chunks = max_idx.div_ceil(chunk_len);

        let mut merged_guard = (0..num_chunks)
            .into_par_iter()
            .fold(
                || {
                    let mut g = TlsTaxAccumGuard::acquire(dense_len);
                    g.get_mut().dirty_prefix_len = dense_len;
                    g
                },
                |mut g, chunk_idx| {
                    let start_idx = chunk_idx * chunk_len;
                    let end_idx = (start_idx + chunk_len).min(max_idx);
                    if let Ok(chunk_start_seq) = u32::try_from(start_idx) {
                        let counts_1based = &mut g.get_mut().counts[..dense_len];
                        Self::accumulate_chunk_direct_1based(
                            slice,
                            members,
                            chunk_start_seq,
                            end_idx as u64,
                            max_idx,
                            is_u16,
                            counts_1based,
                        );
                    }
                    g
                },
            )
            .reduce_with(|mut g_a, mut g_b| {
                let active_end = tax_dir_count + 1;
                let dst = &mut g_a.get_mut().counts[1..active_end];
                let src = &mut g_b.get_mut().counts[1..active_end];
                for (d, s) in dst.iter_mut().zip(src.iter_mut()) {
                    *d = d.saturating_add(*s);
                    *s = 0;
                }
                g_b.get_mut().counts[0] = 0;
                g_b.get_mut().dirty_prefix_len = 0;
                g_a
            })
            .unwrap_or_else(|| {
                let mut g = TlsTaxAccumGuard::acquire(dense_len);
                g.get_mut().dirty_prefix_len = dense_len;
                g
            });

        let scratch = merged_guard.get_mut();
        let active_end = tax_dir_count + 1;
        scratch.counts[0] = 0;
        let res = consume(&mut scratch.counts[..active_end]);
        scratch.dirty_prefix_len = 0;
        res
    }

    pub(in crate::metadata) fn accumulate_seq_tax_counts_parallel(
        &self,
        members: &RoaringBitmap,
        tax_dir_count: usize,
    ) -> Vec<TaxRankCount> {
        self.accumulate_dense_1based_with_tls(members, tax_dir_count, |counts_1based| {
            if counts_1based.len() <= 1 {
                return Vec::new();
            }
            let mut pairs = Vec::new();
            for (rank_idx, slot) in counts_1based[1..].iter_mut().enumerate() {
                let cnt = *slot;
                if cnt > 0 {
                    *slot = 0;
                    if let Ok(rank_u32) = u32::try_from(rank_idx)
                        && let Some(rc) = TaxRankCount::try_new(rank_u32, cnt)
                    {
                        pairs.push(rc);
                    }
                }
            }
            pairs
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
    ) -> Vec<TaxonSummaryEntry> {
        if limit > 0 && ranked_counts.len() > limit {
            ranked_counts.select_nth_unstable_by(limit - 1, |&a, &b| a.cmp_desc_count_then_rank(b));
            ranked_counts.truncate(limit);
        }
        ranked_counts.sort_unstable_by(|&a, &b| a.cmp_desc_count_then_rank(b));

        let mut out = Vec::with_capacity(ranked_counts.len());
        for rc in ranked_counts {
            if let Some(entry) = self.tax_dir_entry(rc.rank_usize())
                && let Some(tax_id) = TaxId::new(entry.key_id)
            {
                out.push(TaxonSummaryEntry {
                    tax_id,
                    label: self.taxon_display_label(tax_id),
                    count: u64::from(rc.count.get()),
                });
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

        if has_sidecar && limit > 0 && members_len >= 131_072 {
            let top_k =
                self.accumulate_dense_1based_with_tls(members, tax_dir_count, |counts_1based| {
                    let mut top_k = Vec::with_capacity(limit + 1);
                    if counts_1based.len() <= 1 {
                        return top_k;
                    }
                    let mut min_top_k_cnt = 0u32;
                    for (rank_idx, slot) in counts_1based[1..].iter_mut().enumerate() {
                        let cnt = *slot;
                        if cnt > 0 {
                            *slot = 0;
                            if (cnt >= min_top_k_cnt || top_k.len() < limit)
                                && let Ok(rank_u32) = u32::try_from(rank_idx)
                                && let Some(rc) = TaxRankCount::try_new(rank_u32, cnt)
                            {
                                push_bounded_top_k_tax(&mut top_k, rc, limit);
                                if top_k.len() == limit {
                                    min_top_k_cnt = top_k[limit - 1].count.get();
                                }
                            }
                        }
                    }
                    top_k
                });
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
            .into_iter()
            .map(|e| {
                (
                    e.tax_id,
                    e.label,
                    u32::try_from(e.count).unwrap_or(u32::MAX),
                )
            })
            .collect()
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

    /// Lazily builds and caches the `1 B/taxon` [`SuperkingdomRankLut`] from `tax_dir` and `tax.pvtax`
    /// in $O(N_{\text{taxa}})$ time (`< 2 ms`, zero `seq_tax_u32` touches, `INV-TAX-SUPERKINGDOM-ROLLUP-2`).
    pub(in crate::metadata) fn superkingdom_rank_lut(&self) -> &SuperkingdomRankLut {
        self.superkingdom_rank_lut.get_or_init(|| {
            let Some(pvtax) = self.data.taxonomy.as_ref() else {
                return Arc::new(SuperkingdomRankLut::default());
            };
            let n_tax = self.tax_dir_count();
            if n_tax == 0 {
                return Arc::new(SuperkingdomRankLut::default());
            }
            let max_real_tax_id = pvtax.max_tax_id();
            let mut sk_ids: Vec<TaxId> = Vec::with_capacity(MAX_SUPERKINGDOM_SLOTS);
            let mut slots_by_rank = vec![None; n_tax + 1];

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
                    } else if sk_ids.len() < MAX_SUPERKINGDOM_SLOTS {
                        let pos = sk_ids.len();
                        sk_ids.push(sk_id);
                        pos
                    } else {
                        continue;
                    };
                    slots_by_rank[rank_idx + 1] = SuperkingdomSlot::from_zero_based(slot_idx);
                }
            }
            Arc::new(SuperkingdomRankLut {
                slots_by_rank: slots_by_rank.into_boxed_slice(),
                superkingdom_ids: sk_ids.into_boxed_slice(),
            })
        })
    }

    /// Aggregates sequence counts by superkingdom/domain (`Bacteria`, `Eukaryota`, `Archaea`, `Viruses`)
    /// when a companion `tax.pvtax` side-table is attached (`RM-89`).
    #[must_use]
    pub fn top_superkingdoms_for_bitmap(
        &self,
        members: &RoaringBitmap,
        limit: usize,
    ) -> Vec<(TaxId, String, u64)> {
        self.top_superkingdom_entries_for_bitmap(members, limit)
            .into_iter()
            .map(|e| (e.tax_id, e.label, e.count))
            .collect()
    }

    fn top_superkingdom_entries_for_bitmap(
        &self,
        members: &RoaringBitmap,
        limit: usize,
    ) -> Vec<TaxonSummaryEntry> {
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
        let lut = self.superkingdom_rank_lut();
        if lut.is_empty() {
            return Vec::new();
        }
        let members_len = members.len();
        let is_full_vault = members_len == u64::from(self.data.num_seqs);
        if is_full_vault {
            return self.superkingdom_entries_for_full_vault(pvtax, lut, n_tax, limit);
        }
        if self.has_seq_tax_sidecar() && members_len >= 131_072 {
            let sk_counts =
                self.accumulate_dense_1based_with_tls(members, n_tax, |counts_1based| {
                    let mut sk_counts = [0u64; MAX_SUPERKINGDOM_SLOTS];
                    if counts_1based.len() <= 1 {
                        return sk_counts;
                    }
                    for (rank_idx, slot) in counts_1based[1..].iter_mut().enumerate() {
                        let cnt = *slot;
                        if cnt > 0 {
                            *slot = 0;
                            if let Some(sk_slot) = lut.slot_for_zero_based_rank(rank_idx) {
                                sk_counts[sk_slot.zero_based_index()] += u64::from(cnt);
                            }
                        }
                    }
                    sk_counts
                });
            return Self::finalize_superkingdom_slot_counts(pvtax, lut, &sk_counts, limit);
        }
        let sparse = if self.has_seq_tax_sidecar() {
            self.collect_sidecar_tax_rank_counts(members, members_len, n_tax)
        } else {
            self.collect_bitmap_intersection_tax_rank_counts(members, n_tax)
        };
        Self::superkingdom_entries_from_sparse(pvtax, lut, &sparse, limit)
    }

    fn superkingdom_entries_for_full_vault(
        &self,
        pvtax: &crate::taxonomy::TaxPvtaxView,
        lut: &SuperkingdomRankLut,
        n_tax: usize,
        limit: usize,
    ) -> Vec<TaxonSummaryEntry> {
        let mut sk_counts = [0u64; MAX_SUPERKINGDOM_SLOTS];
        for rank_idx in 0..n_tax {
            let Some(slot) = lut.slot_for_zero_based_rank(rank_idx) else {
                continue;
            };
            let cnt = self.tax_bitmap_cardinality_by_rank(rank_idx).unwrap_or(0);
            if cnt > 0 {
                sk_counts[slot.zero_based_index()] += cnt;
            }
        }
        Self::finalize_superkingdom_slot_counts(pvtax, lut, &sk_counts, limit)
    }

    fn superkingdom_entries_from_sparse(
        pvtax: &crate::taxonomy::TaxPvtaxView,
        lut: &SuperkingdomRankLut,
        sparse: &[TaxRankCount],
        limit: usize,
    ) -> Vec<TaxonSummaryEntry> {
        let mut sk_counts = [0u64; MAX_SUPERKINGDOM_SLOTS];
        for &rc in sparse {
            if let Some(slot) = lut.slot_for_zero_based_rank(rc.rank_usize()) {
                sk_counts[slot.zero_based_index()] += u64::from(rc.count.get());
            }
        }
        Self::finalize_superkingdom_slot_counts(pvtax, lut, &sk_counts, limit)
    }

    fn finalize_superkingdom_slot_counts(
        pvtax: &crate::taxonomy::TaxPvtaxView,
        lut: &SuperkingdomRankLut,
        sk_counts: &[u64; MAX_SUPERKINGDOM_SLOTS],
        limit: usize,
    ) -> Vec<TaxonSummaryEntry> {
        let mut out = Vec::with_capacity(lut.superkingdom_ids.len());
        for (idx, &sk_id) in lut.superkingdom_ids.iter().enumerate() {
            let count = sk_counts[idx];
            if count > 0 {
                let label = pvtax
                    .scientific_name(sk_id)
                    .map_or_else(|| format!("TaxId:{}", sk_id.get()), str::to_string);
                out.push(TaxonSummaryEntry {
                    tax_id: sk_id,
                    label,
                    count,
                });
            }
        }
        out.sort_unstable_by(|a, b| {
            b.count
                .cmp(&a.count)
                .then_with(|| a.tax_id.get().cmp(&b.tax_id.get()))
        });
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
            && sk_limit > 0
        {
            return self.tax_and_superkingdom_summary_from_sidecar_or_bitmaps(
                pvtax,
                members,
                members_len,
                n_tax,
                top_tax_limit,
                sk_limit,
            );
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
        let top_superkingdoms = self.top_superkingdom_entries_for_bitmap(members, sk_limit);
        TaxonomicSummary {
            top_taxa,
            top_superkingdoms,
        }
    }

    fn tax_and_superkingdom_summary_from_sidecar_or_bitmaps(
        &self,
        pvtax: &crate::taxonomy::TaxPvtaxView,
        members: &RoaringBitmap,
        members_len: u64,
        n_tax: usize,
        top_tax_limit: usize,
        sk_limit: usize,
    ) -> TaxonomicSummary {
        let lut = self.superkingdom_rank_lut();
        if self.has_seq_tax_sidecar() && members_len >= 131_072 {
            let (top_k_ranks, sk_counts) =
                self.accumulate_dense_1based_with_tls(members, n_tax, |counts_1based| {
                    let mut top_k = Vec::with_capacity(top_tax_limit + 1);
                    let mut sk_counts = [0u64; MAX_SUPERKINGDOM_SLOTS];
                    if counts_1based.len() <= 1 {
                        return (top_k, sk_counts);
                    }
                    let mut min_top_k_cnt = 0u32;
                    for (rank_idx, slot) in counts_1based[1..].iter_mut().enumerate() {
                        let cnt = *slot;
                        if cnt > 0 {
                            *slot = 0;
                            if let Some(sk_slot) = lut.slot_for_zero_based_rank(rank_idx) {
                                sk_counts[sk_slot.zero_based_index()] += u64::from(cnt);
                            }
                            if top_tax_limit > 0
                                && (cnt >= min_top_k_cnt || top_k.len() < top_tax_limit)
                                && let Ok(rank_u32) = u32::try_from(rank_idx)
                                && let Some(rc) = TaxRankCount::try_new(rank_u32, cnt)
                            {
                                push_bounded_top_k_tax(&mut top_k, rc, top_tax_limit);
                                if top_k.len() == top_tax_limit {
                                    min_top_k_cnt = top_k[top_tax_limit - 1].count.get();
                                }
                            }
                        }
                    }
                    (top_k, sk_counts)
                });
            let top_superkingdoms = if lut.is_empty() {
                Vec::new()
            } else {
                Self::finalize_superkingdom_slot_counts(pvtax, lut, &sk_counts, sk_limit)
            };
            let top_taxa = self.select_top_k_tax_entries(top_k_ranks, top_tax_limit);
            return TaxonomicSummary {
                top_taxa,
                top_superkingdoms,
            };
        }
        let sparse = if self.has_seq_tax_sidecar() {
            self.collect_sidecar_tax_rank_counts(members, members_len, n_tax)
        } else {
            self.collect_bitmap_intersection_tax_rank_counts(members, n_tax)
        };
        let top_superkingdoms = if lut.is_empty() {
            Vec::new()
        } else {
            Self::superkingdom_entries_from_sparse(pvtax, lut, &sparse, sk_limit)
        };
        let top_taxa = self.select_top_k_tax_entries(sparse, top_tax_limit);
        TaxonomicSummary {
            top_taxa,
            top_superkingdoms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_reference_spans(
        members: &RoaringBitmap,
        chunk_start_seq: u32,
        chunk_end_seq: u64,
        max_idx: usize,
    ) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut iter = members.iter();
        if chunk_start_seq > 0 {
            iter.advance_to(chunk_start_seq);
        }
        let Some(first_raw) = iter.next() else {
            return out;
        };
        if u64::from(first_raw) >= chunk_end_seq || (first_raw as usize) >= max_idx {
            return out;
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
                out.push((run_start, run_end));
                run_start = idx;
                run_end = idx + 1;
            }
        }
        out.push((run_start, run_end));
        out
    }

    #[test]
    fn for_each_contiguous_bitmap_span_matches_reference_across_sparse_dense_and_boundary_runs() {
        let mut bm = RoaringBitmap::new();
        // Sparse bits in first 512-subblock ending at 500 (gap 500..512 before full 512..1024 block)
        bm.insert(3);
        bm.insert_range(10..500);
        // Full 512-subblock [512..1024) that must NOT coalesce with 10..500
        bm.insert_range(512..1_024);
        // Sparse subblock [1024..1536) starting at boundary 1024 and ending at 1536 (adjacent to [1536..2048))
        bm.insert(1_024);
        bm.insert_range(1_030..1_536);
        // Full 512-subblock [1536..2048) that MUST coalesce with 1030..1536 -> 1030..2048
        bm.insert_range(1_536..2_048);
        // Full 65536 container [65536..131072) preceded by a tail run [65500..65536)
        bm.insert_range(65_500..131_072);
        // Non-adjacent full 65536 container [196608..262144) followed by boundary bit 262144 and 262146
        bm.insert_range(196_608..262_144);
        bm.insert(262_144);
        bm.insert(262_146);

        for &(start, end, max_idx) in &[
            (0u32, 300_000u64, 300_000usize),
            (0u32, 131_072u64, 300_000usize),
            (512u32, 2_000u64, 300_000usize),
            (65_536u32, 262_145u64, 262_145usize),
        ] {
            let expected = collect_reference_spans(&bm, start, end, max_idx);
            let mut actual = Vec::new();
            for_each_contiguous_bitmap_span(&bm, start, end, max_idx, |s, e| {
                actual.push((s, e));
            });
            assert_eq!(
                actual, expected,
                "mismatch for window ({start}, {end}, {max_idx})"
            );
        }
    }

    #[test]
    fn direct_1based_accumulation_and_bounded_top_k_match_sparse_rle_reference() {
        let tax_dir_count = 512usize;
        let mut raw_u16 = Vec::with_capacity(2048 * 2);
        let mut raw_u32 = Vec::with_capacity(2048 * 4);
        for i in 0..2048u32 {
            // Mix unassigned (0), high-frequency ties, and out-of-range corrupted ranks (> tax_dir_count)
            let rank = match i % 7 {
                0 => 0,
                1 | 2 => 17,
                3 | 4 => 42,
                5 => (i % 400) + 1,
                _ => 600,
            };
            raw_u16.extend_from_slice(&u16::try_from(rank).expect("fits in u16").to_le_bytes());
            raw_u32.extend_from_slice(&rank.to_le_bytes());
        }

        let sparse_u16 = collect_sparse_tax_counts_with_tls(tax_dir_count, |counts, touched| {
            accumulate_u16_span(&raw_u16, 13, 1999, tax_dir_count, counts, touched);
        });
        let sparse_u32 = collect_sparse_tax_counts_with_tls(tax_dir_count, |counts, touched| {
            accumulate_u32_span(&raw_u32, 13, 1999, tax_dir_count, counts, touched);
        });

        let mut counts_u16: Box<[u32; 65_536]> = vec![0u32; 65_536]
            .into_boxed_slice()
            .try_into()
            .expect("65_536 elements");
        accumulate_u16_span_direct_1based(&raw_u16, 13, 1999, &mut counts_u16);
        let mut counts_u32 = vec![0u32; tax_dir_count + 1];
        accumulate_u32_span_direct_1based(&raw_u32, 13, 1999, &mut counts_u32);

        let mut direct_top5 = Vec::new();
        for rank_idx in 0..tax_dir_count {
            let c16 = counts_u16[rank_idx + 1];
            let c32 = counts_u32[rank_idx + 1];
            assert_eq!(c16, c32, "u16 vs u32 mismatch at rank_idx={rank_idx}");
            let expected = sparse_u32
                .iter()
                .find(|rc| rc.rank_usize() == rank_idx)
                .map_or(0, |rc| rc.count.get());
            assert_eq!(
                c32, expected,
                "direct vs sparse mismatch at rank_idx={rank_idx}"
            );
            if let Some(rc) = TaxRankCount::try_new(u32::try_from(rank_idx).expect("u32"), c32) {
                push_bounded_top_k_tax(&mut direct_top5, rc, 5);
            }
        }
        let mut ref_sorted = sparse_u16;
        ref_sorted.sort_unstable_by(|&a, &b| a.cmp_desc_count_then_rank(b));
        ref_sorted.truncate(5);
        assert_eq!(direct_top5, ref_sorted);
    }

    #[test]
    fn for_each_contiguous_bitmap_span_sparse_and_dense_match_reference() {
        let mut sparse = RoaringBitmap::new();
        for id in [0u32, 1, 2, 100, 101, 65_535, 65_536, 150_000] {
            sparse.insert(id);
        }
        assert!(sparse.len().saturating_mul(16) < 200_000);
        let expected_sparse = collect_reference_spans(&sparse, 0, 200_000, 200_000);
        let mut actual_sparse = Vec::new();
        for_each_contiguous_bitmap_span(&sparse, 0, 200_000, 200_000, |s, e| {
            actual_sparse.push((s, e));
        });
        assert_eq!(actual_sparse, expected_sparse);
    }
}
