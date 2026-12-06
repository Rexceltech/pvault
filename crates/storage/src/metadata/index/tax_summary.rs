//! Taxonomic & Superkingdom Distribution Aggregation (`pvault_storage::metadata::index::tax_summary`).
//!
//! Co-locates top-$K$ taxon rank branch-and-bound probing, planar `seq_tax_u16`/`seq_tax_u32`
//! sidecar accumulation, and single-pass `tax_and_superkingdom_summary_for_bitmap` fusion.

use std::num::{NonZeroU8, NonZeroU32};
use std::sync::Arc;

use pvault_core::roaring_view::RoaringView;
use pvault_core::types::TaxId;
use rayon::prelude::*;
use roaring::RoaringBitmap;

use super::{MetadataIndex, RoaringKeyRange};

const MAX_TLS_TAX_COUNTS_CAP: usize = 1_048_576;
pub const MAX_SUPERKINGDOM_SLOTS: usize = 8;
const SMALL_BITMAP_SORT_THRESHOLD: u64 = 16_384;
const PARALLEL_SIDECAR_THRESHOLD: u64 = 65_536;

struct SerializedMembers {
    bytes: Vec<u8>,
}

impl SerializedMembers {
    #[inline]
    fn from_bitmap(members: &RoaringBitmap, members_len: u64) -> Option<Self> {
        if members_len <= 64 {
            return None;
        }
        let mut bytes = Vec::with_capacity(members.serialized_size());
        members.serialize_into(&mut bytes).ok()?;
        Some(Self { bytes })
    }

    #[inline]
    fn as_view(&self) -> Option<RoaringView<'_>> {
        RoaringView::parse(&self.bytes)
    }
}

#[derive(Copy, Clone)]
struct MembersProbe<'a> {
    members: &'a RoaringBitmap,
    view: Option<RoaringView<'a>>,
    key_range: Option<RoaringKeyRange>,
}

impl<'a> MembersProbe<'a> {
    #[inline]
    fn new(
        members: &'a RoaringBitmap,
        serialized: Option<&'a SerializedMembers>,
        key_range: Option<RoaringKeyRange>,
    ) -> Self {
        Self {
            members,
            view: serialized.and_then(SerializedMembers::as_view),
            key_range,
        }
    }

    #[inline]
    fn intersect_len_view(&self, tax_view: &RoaringView<'_>) -> u64 {
        if let Some(ref view) = self.view {
            tax_view.intersection_len(view)
        } else {
            self.members
                .iter()
                .filter(|&id| tax_view.contains(id))
                .count() as u64
        }
    }
}

#[inline]
const fn min_branch_and_bound_members_for_span(
    num_seqs: u32,
    key_range: Option<RoaringKeyRange>,
) -> u64 {
    let vault_seqs = num_seqs as u64;
    let span_seqs = match key_range {
        Some(kr) => {
            let containers = (kr.max_key.saturating_sub(kr.min_key) as u64) + 1;
            let raw_span = containers << 16;
            if raw_span < vault_seqs {
                raw_span
            } else {
                vault_seqs
            }
        }
        None => vault_seqs,
    };
    let candidate = span_seqs / 16;
    if candidate > PARALLEL_SIDECAR_THRESHOLD {
        candidate
    } else {
        PARALLEL_SIDECAR_THRESHOLD
    }
}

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
    fn acquire(required_len: usize) -> Self {
        let mut scratch = TLS_TAX_ACCUM
            .with(std::cell::Cell::take)
            .unwrap_or_else(TaxAccumScratch::new);
        if scratch.counts.len() < required_len {
            scratch.counts.resize(required_len, 0);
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

struct TaxRunAccumulator<'a> {
    cur_rank: u32,
    cur_len: u32,
    tax_dir_count: usize,
    counts: &'a mut [u32],
    touched_ranks: &'a mut Vec<u32>,
}

impl<'a> TaxRunAccumulator<'a> {
    #[inline]
    fn new(counts: &'a mut [u32], touched_ranks: &'a mut Vec<u32>) -> Self {
        Self {
            cur_rank: 0,
            cur_len: 0,
            tax_dir_count: counts.len(),
            counts,
            touched_ranks,
        }
    }

    #[inline]
    fn push(&mut self, rank: u32) {
        if rank == self.cur_rank {
            self.cur_len = self.cur_len.saturating_add(1);
        } else {
            flush_tax_rank_run(
                self.cur_rank,
                self.cur_len,
                self.tax_dir_count,
                self.counts,
                self.touched_ranks,
            );
            self.cur_rank = rank;
            self.cur_len = 1;
        }
    }

    #[inline]
    fn push_slice<T: Copy, F: Fn(T) -> u32>(&mut self, slice: &[T], decode: F) {
        for &item in slice {
            self.push(decode(item));
        }
    }

    #[inline]
    fn finish(self) {
        flush_tax_rank_run(
            self.cur_rank,
            self.cur_len,
            self.tax_dir_count,
            self.counts,
            self.touched_ranks,
        );
    }
}

fn accumulate_window_slice<T: Copy, F: Fn(T) -> u32>(
    items: &[T],
    max_idx: usize,
    members: &RoaringBitmap,
    chunk_start_seq: u32,
    chunk_end_seq: u64,
    decode: F,
    mut acc: TaxRunAccumulator<'_>,
) {
    let limit_u64 = chunk_end_seq.min(max_idx as u64).min(items.len() as u64);
    if u64::from(chunk_start_seq) >= limit_u64 {
        return;
    }
    let limit_u32 = u32::try_from(limit_u64).unwrap_or(u32::MAX);
    let window_span = u64::from(limit_u32.saturating_sub(chunk_start_seq));
    if window_span >= 4_096 {
        let window_card = members.range_cardinality(chunk_start_seq..limit_u32);
        if window_card == 0 {
            return;
        }
        let start_usize = chunk_start_seq as usize;
        let end_usize = limit_u32 as usize;
        if window_card == window_span {
            acc.push_slice(&items[start_usize..end_usize], decode);
            acc.finish();
            return;
        }
        if window_card > window_span / 2 {
            let mut excl = RoaringBitmap::new();
            excl.insert_range(chunk_start_seq..limit_u32);
            excl -= members;
            let mut cursor = start_usize;
            for excl_raw in &excl {
                let excl_idx = excl_raw as usize;
                if cursor < excl_idx {
                    acc.push_slice(&items[cursor..excl_idx], &decode);
                }
                cursor = excl_idx + 1;
            }
            if cursor < end_usize {
                acc.push_slice(&items[cursor..end_usize], &decode);
            }
            acc.finish();
            return;
        }
    }

    let mut iter = members.iter();
    if chunk_start_seq > 0 {
        iter.advance_to(chunk_start_seq);
    }
    for seq_raw in iter {
        if u64::from(seq_raw) >= limit_u64 {
            break;
        }
        acc.push(decode(items[seq_raw as usize]));
    }
    acc.finish();
}

impl MetadataIndex {
    pub(in crate::metadata) fn accumulate_seq_tax_counts_in_window(
        &self,
        members: &RoaringBitmap,
        chunk_start_seq: u32,
        chunk_end_seq: u64,
        counts: &mut [u32],
        touched_ranks: &mut Vec<u32>,
    ) {
        if let Some(slice) = self.data.tax.seq_tax_u16.raw_bytes(&self.data.raw_bytes) {
            let pairs = slice.as_chunks::<2>().0;
            accumulate_window_slice(
                pairs,
                self.data.tax.seq_tax_u16.len(),
                members,
                chunk_start_seq,
                chunk_end_seq,
                |b| u32::from(u16::from_le_bytes(b)),
                TaxRunAccumulator::new(counts, touched_ranks),
            );
        } else if let Some(slice) = self.data.tax.seq_tax_u32.raw_bytes(&self.data.raw_bytes) {
            let quads = slice.as_chunks::<4>().0;
            accumulate_window_slice(
                quads,
                self.data.tax.seq_tax_u32.len(),
                members,
                chunk_start_seq,
                chunk_end_seq,
                u32::from_le_bytes,
                TaxRunAccumulator::new(counts, touched_ranks),
            );
        }
    }

    pub(in crate::metadata) fn accumulate_seq_tax_counts(
        &self,
        members: &RoaringBitmap,
        counts: &mut [u32],
        touched_ranks: &mut Vec<u32>,
    ) {
        self.accumulate_seq_tax_counts_in_window(
            members,
            0,
            u64::from(self.data.header.num_seqs),
            counts,
            touched_ranks,
        );
    }

    fn collect_sidecar_tax_rank_counts_parallel(
        &self,
        members: &RoaringBitmap,
        members_len: u64,
        tax_dir_count: usize,
    ) -> Vec<TaxRankCount> {
        let Some(kr) = RoaringKeyRange::from_bitmap(members) else {
            return Vec::new();
        };
        let min_seq = u64::from(kr.min_key) << 16;
        let max_seq_excl =
            ((u64::from(kr.max_key) + 1) << 16).min(u64::from(self.data.header.num_seqs));
        if min_seq >= max_seq_excl {
            return Vec::new();
        }
        let span_seqs = max_seq_excl - min_seq;
        // Cap worker count to 8 when `tax_dir_count > 262_144` (e.g., 1.52M taxa = 6.08 MB per
        // thread in `uniref30_2601`) so total thread-local scratch (`<= 48 MB`) stays within L3
        // cache and leaves Rayon workers for sibling tasks in `build_filter_report_from_bitmap`.
        let thread_cap = if tax_dir_count > 262_144 { 8 } else { 16 };
        let max_threads = rayon::current_num_threads().clamp(1, thread_cap);
        let chunks_by_span = (span_seqs / 262_144).max(1);
        let chunks_by_members = (members_len / 16_384).max(1);
        let num_chunks = usize::try_from(chunks_by_span.min(chunks_by_members))
            .unwrap_or(max_threads)
            .clamp(1, max_threads);
        if num_chunks <= 1 {
            return collect_sparse_tax_counts_with_tls(tax_dir_count, |counts, touched_ranks| {
                self.accumulate_seq_tax_counts(members, counts, touched_ranks);
            });
        }
        let chunk_step = (span_seqs.div_ceil(num_chunks as u64) + 65_535) & !65_535;
        let partial_lists: Vec<Vec<TaxRankCount>> = (0..num_chunks)
            .into_par_iter()
            .filter_map(|chunk_idx| {
                let start_u64 = min_seq + (chunk_idx as u64).saturating_mul(chunk_step);
                if start_u64 >= max_seq_excl {
                    return None;
                }
                let end_u64 = (start_u64 + chunk_step).min(max_seq_excl);
                let start_u32 = u32::try_from(start_u64).ok()?;
                let local =
                    collect_sparse_tax_counts_with_tls(tax_dir_count, |counts, touched_ranks| {
                        self.accumulate_seq_tax_counts_in_window(
                            members,
                            start_u32,
                            end_u64,
                            counts,
                            touched_ranks,
                        );
                    });
                (!local.is_empty()).then_some(local)
            })
            .collect();

        collect_sparse_tax_counts_with_tls(tax_dir_count, |counts, touched_ranks| {
            for list in partial_lists {
                for item in list {
                    let rank_idx = item.rank_usize();
                    if rank_idx < tax_dir_count {
                        let prev = counts[rank_idx];
                        if prev == 0 {
                            touched_ranks.push(item.rank_idx);
                        }
                        counts[rank_idx] = prev.saturating_add(item.count.get());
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
        if members_len <= SMALL_BITMAP_SORT_THRESHOLD {
            self.collect_small_bitmap_tax_counts(members, members_len)
        } else if members_len >= PARALLEL_SIDECAR_THRESHOLD {
            self.collect_sidecar_tax_rank_counts_parallel(members, members_len, tax_dir_count)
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
        probe: MembersProbe<'_>,
    ) -> u32 {
        if probe
            .key_range
            .is_some_and(|kr| !self.tax_bitmap_has_key_range_by_rank(rank_idx, kr))
        {
            return 0;
        }
        if desc_pos < Self::CACHED_TOP_TAX_BITMAPS {
            let Some(bm) = self.top_tax_bitmap_at_desc_pos(desc_pos, rank_idx) else {
                return 0;
            };
            u32::try_from(bm.intersection_len(probe.members)).unwrap_or(u32::MAX)
        } else {
            let Some(tax_view) = self.tax_bitmap_view_by_rank(rank_idx) else {
                return 0;
            };
            u32::try_from(probe.intersect_len_view(&tax_view)).unwrap_or(u32::MAX)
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
        let serialized = SerializedMembers::from_bitmap(members, members_len);
        let probe = MembersProbe::new(members, serialized.as_ref(), key_range);

        if members_len >= PARALLEL_SIDECAR_THRESHOLD && desc_ranks.len() > limit {
            return self.try_top_k_tax_counts_parallel_batch(
                desc_ranks,
                probe,
                limit,
                allow_fallback,
            );
        }

        // Sequential fallback strictly for synthetic unit-test vaults without a `seq_tax` sidecar
        // (`allow_fallback == false`, `members_len < PARALLEL_SIDECAR_THRESHOLD`).
        let mut top_k: Vec<TaxRankCount> = Vec::with_capacity(limit + 1);
        for (desc_pos, &(total_card, rank_u32)) in desc_ranks.iter().enumerate() {
            let rank_idx = rank_u32 as usize;
            if top_k.len() == limit {
                let kth = top_k[limit - 1];
                let kth_count = kth.count.get();
                if total_card < kth_count {
                    return Some(top_k);
                }
                if total_card == kth_count && rank_u32 > kth.rank_idx {
                    continue;
                }
            }

            let cnt = self.probe_tax_desc_entry(desc_pos, rank_idx, probe);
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
        probe: MembersProbe<'_>,
        limit: usize,
        allow_fallback: bool,
    ) -> Option<Vec<TaxRankCount>> {
        const MAX_SIDECAR_FALLBACK_PROBE_CUTOFF: usize = MetadataIndex::CACHED_TOP_TAX_BITMAPS;
        let can_fallback_to_sidecar = allow_fallback;
        let max_init_scan = if can_fallback_to_sidecar {
            desc_ranks.len().min(Self::CACHED_TOP_TAX_BITMAPS)
        } else {
            desc_ranks.len()
        };
        let mut scanned_end = 0usize;
        let mut batch_step = (limit * 3).clamp(16, 64);
        let mut top_k = Vec::<TaxRankCount>::with_capacity(limit * 2);

        while top_k.len() < limit && scanned_end < max_init_scan {
            let next_end = (scanned_end + batch_step).min(max_init_scan);
            let batch_hits: Vec<TaxRankCount> = (scanned_end..next_end)
                .into_par_iter()
                .filter_map(|desc_pos| {
                    let (_, rank_u32) = desc_ranks[desc_pos];
                    let cnt = self.probe_tax_desc_entry(desc_pos, rank_u32 as usize, probe);
                    TaxRankCount::try_new(rank_u32, cnt)
                })
                .collect();
            top_k.extend(batch_hits);
            scanned_end = next_end;
            batch_step = (batch_step * 2).min(4_096);
        }

        top_k.sort_unstable_by(|&a, &b| a.cmp_desc_count_then_rank(b));
        if top_k.len() > limit {
            top_k.truncate(limit);
        }
        if scanned_end >= desc_ranks.len() {
            return Some(top_k);
        }
        if top_k.len() < limit {
            if can_fallback_to_sidecar {
                return None;
            }
            return Some(top_k);
        }

        let mut refine_step = 32usize;
        loop {
            let kth = top_k[limit - 1];
            let kth_count = kth.count.get();
            let cutoff =
                scanned_end + desc_ranks[scanned_end..].partition_point(|&(tc, _)| tc >= kth_count);
            if cutoff <= scanned_end {
                break;
            }
            let max_cutoff = if can_fallback_to_sidecar {
                MAX_SIDECAR_FALLBACK_PROBE_CUTOFF
            } else {
                Self::CACHED_TOP_TAX_BITMAPS
            };
            if can_fallback_to_sidecar
                && (cutoff > max_cutoff * 2 || (scanned_end >= 32 && cutoff > max_cutoff))
            {
                return None;
            }
            let next_end =
                (scanned_end + refine_step)
                    .min(cutoff)
                    .min(if can_fallback_to_sidecar {
                        max_cutoff
                    } else {
                        desc_ranks.len()
                    });
            if next_end <= scanned_end {
                return None;
            }
            let extra: Vec<TaxRankCount> = (scanned_end..next_end)
                .into_par_iter()
                .filter_map(|desc_pos| {
                    let (total_card, rank_u32) = desc_ranks[desc_pos];
                    if total_card < kth_count
                        || (total_card == kth_count && rank_u32 > kth.rank_idx)
                    {
                        return None;
                    }
                    let cnt = self.probe_tax_desc_entry(desc_pos, rank_u32 as usize, probe);
                    if cnt > kth_count || (cnt == kth_count && rank_u32 < kth.rank_idx) {
                        TaxRankCount::try_new(rank_u32, cnt)
                    } else {
                        None
                    }
                })
                .collect();
            scanned_end = next_end;
            if !extra.is_empty() {
                top_k.extend(extra);
                top_k.sort_unstable_by(|&a, &b| a.cmp_desc_count_then_rank(b));
                top_k.truncate(limit);
            }
            refine_step = (refine_step * 2).min(1_024);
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

    /// Minimum `members_len` required to prefer `try_top_k_tax_counts_branch_and_bound` over a
    /// single-pass `seq_tax` sidecar gather when `has_seq_tax_sidecar()` is true.
    ///
    /// In `RoaringBitmap`, containers transition from sparse `Array` (`Vec<u16>`) to dense `Bitset`
    /// (`[u64; 1024]`, 8 KiB) at `4,096 / 65,536 = 1/16` (`6.25%`) container density within the
    /// active sequence key span (`span_seqs`). When `members_len >= span_seqs / 16` (e.g.,
    /// `pfam_a_seed` where `1.27M` bits are packed into `23` `Bitset` containers spanning `1.51M`
    /// sequences, or full-vault queries `>= 6.25%` selectivity), hardware SIMD `Bitset`
    /// intersection beats iterating `members` over `seq_tax`. When `members_len < span_seqs / 16`
    /// (e.g., `12.55M` hits spread across `7,225` sparse `Array` containers in `uniref30_2601` at
    /// `2.65%` density), a single parallel `seq_tax` pass avoids probing up to 128 taxon bitmaps.
    #[inline]
    fn min_branch_and_bound_members(&self, members: &RoaringBitmap) -> u64 {
        min_branch_and_bound_members_for_span(
            self.data.header.num_seqs,
            RoaringKeyRange::from_bitmap(members),
        )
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
        let min_bb_members = self.min_branch_and_bound_members(members);
        if limit > 0
            && limit <= Self::CACHED_TOP_TAX_BITMAPS
            && (!has_sidecar || members_len >= min_bb_members)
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
        let serialized = SerializedMembers::from_bitmap(members, members.len());
        let probe = MembersProbe::new(members, serialized.as_ref(), key_range);
        let mut acc = Vec::with_capacity(tax_dir_count);
        for rank_idx in 0..tax_dir_count {
            if key_range.is_some_and(|kr| !self.tax_bitmap_has_key_range_by_rank(rank_idx, kr)) {
                continue;
            }
            if let Some(tax_view) = self.tax_bitmap_view_by_rank(rank_idx)
                && let Ok(rank_u32) = u32::try_from(rank_idx)
            {
                let cnt = u32::try_from(probe.intersect_len_view(&tax_view)).unwrap_or(u32::MAX);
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
                    continue;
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

    /// Returns the pre-materialized `(superkingdom_tax_id, Arc<RoaringBitmap>)` slice for this vault
    /// (`<= 8` entries), loading from `tax.pvtax` Section 5 in $O(1)$ on first access or building
    /// in-memory for synthetic unit-test vaults (`INV-PVTAX-V2-SUPERKINGDOM-BITMAPS-1`).
    #[must_use]
    pub fn superkingdom_bitmaps(&self) -> &[(TaxId, Arc<RoaringBitmap>)] {
        self.superkingdom_bitmaps.get_or_init(|| {
            let Some(pvtax) = self.data.taxonomy.as_ref() else {
                return Arc::from([]);
            };
            let n_tax = self.tax_dir_count();
            if n_tax == 0 {
                return Arc::from([]);
            }
            if let Ok(n_tax_u32) = u32::try_from(n_tax)
                && let Some(precomputed) = pvtax.lookup_vault_superkingdom_bitmaps(
                    self.data.header.num_seqs,
                    n_tax_u32,
                    self.tax_dir_crc32c(),
                )
            {
                return Arc::from(precomputed);
            }
            let lut = self.superkingdom_rank_lut();
            if lut.is_empty() {
                return Arc::from([]);
            }
            let num_slots = lut.superkingdom_ids.len();
            let mut builders: Vec<crate::metadata::MonotonicRunBitmap> = (0..num_slots)
                .map(|_| crate::metadata::MonotonicRunBitmap::new())
                .collect();
            if let Some(u16_slice) = self.seq_tax_u16_raw_slice() {
                for (seq_idx, chunk) in u16_slice.as_chunks::<2>().0.iter().enumerate() {
                    let r1 = usize::from(u16::from_le_bytes(*chunk));
                    if let Some(slot) = lut.slot_for_one_based_rank(r1) {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "seq_idx < num_seqs <= u32::MAX"
                        )]
                        builders[slot.zero_based_index()].push_monotonic(seq_idx as u32);
                    }
                }
            } else if let Some(u32_slice) = self.seq_tax_u32_raw_slice() {
                for (seq_idx, chunk) in u32_slice.as_chunks::<4>().0.iter().enumerate() {
                    let r1 = u32::from_le_bytes(*chunk) as usize;
                    if let Some(slot) = lut.slot_for_one_based_rank(r1) {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "seq_idx < num_seqs <= u32::MAX"
                        )]
                        builders[slot.zero_based_index()].push_monotonic(seq_idx as u32);
                    }
                }
            } else {
                use roaring::MultiOps;
                let mut slot_bms: Vec<Vec<RoaringBitmap>> = vec![Vec::new(); num_slots];
                for rank_idx in 0..n_tax {
                    if let Some(slot) = lut.slot_for_zero_based_rank(rank_idx)
                        && let Some(bm) = self.bitmap_for_tax_rank(rank_idx)
                    {
                        slot_bms[slot.zero_based_index()].push(bm);
                    }
                }
                for (slot_idx, bms) in slot_bms.into_iter().enumerate() {
                    let merged = match bms.len() {
                        0 => RoaringBitmap::new(),
                        1 => bms.into_iter().next().unwrap_or_default(),
                        _ => bms.union(),
                    };
                    builders[slot_idx] = crate::metadata::MonotonicRunBitmap::with_bitmap(merged);
                }
            }
            let out: Vec<(TaxId, Arc<RoaringBitmap>)> = lut
                .superkingdom_ids
                .iter()
                .copied()
                .zip(builders.into_iter().map(|b| {
                    let mut bm = b.into_bitmap();
                    bm.remove_run_compression();
                    Arc::new(bm)
                }))
                .collect();
            Arc::from(out)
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
        let sk_bms = self.superkingdom_bitmaps();
        if sk_bms.is_empty() {
            return Vec::new();
        }
        let is_full_vault = members.len() == u64::from(self.data.header.num_seqs);
        let mut out = Vec::with_capacity(sk_bms.len());
        for (sk_id, bm) in sk_bms {
            let count = if is_full_vault {
                bm.len()
            } else {
                bm.intersection_len(members)
            };
            if count > 0 {
                let label = pvtax
                    .scientific_name(*sk_id)
                    .map_or_else(|| format!("TaxId:{}", sk_id.get()), str::to_string);
                out.push(TaxonSummaryEntry {
                    tax_id: *sk_id,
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

    fn top_superkingdom_entries_from_ranked_counts(
        &self,
        ranked_counts: &[TaxRankCount],
        limit: usize,
    ) -> Vec<TaxonSummaryEntry> {
        if limit == 0 || ranked_counts.is_empty() {
            return Vec::new();
        }
        let Some(pvtax) = self.data.taxonomy.as_ref() else {
            return Vec::new();
        };
        let lut = self.superkingdom_rank_lut();
        if lut.is_empty() {
            return Vec::new();
        }
        let mut sk_counts = [0u64; MAX_SUPERKINGDOM_SLOTS];
        for &rc in ranked_counts {
            if let Some(slot) = lut.slot_for_zero_based_rank(rc.rank_usize()) {
                sk_counts[slot.zero_based_index()] =
                    sk_counts[slot.zero_based_index()].saturating_add(u64::from(rc.count.get()));
            }
        }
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
        let tax_dir_count = self.tax_dir_count();
        if tax_dir_count == 0 {
            return TaxonomicSummary::default();
        }
        let members_len = members.len();
        let has_sidecar = self.has_seq_tax_sidecar();
        let min_bb_members = self.min_branch_and_bound_members(members);
        if top_tax_limit > 0
            && top_tax_limit <= Self::CACHED_TOP_TAX_BITMAPS
            && (!has_sidecar || members_len >= min_bb_members)
            && let Some(top_k) = self.try_top_k_tax_counts_branch_and_bound(
                members,
                members_len,
                top_tax_limit,
                has_sidecar,
            )
        {
            let mut top_taxa = Vec::with_capacity(top_k.len());
            for rc in top_k {
                if let Some(entry) = self.tax_dir_entry(rc.rank_usize())
                    && let Some(tax_id) = TaxId::new(entry.key_id)
                {
                    top_taxa.push(TaxonSummaryEntry {
                        tax_id,
                        label: self.taxon_display_label(tax_id),
                        count: u64::from(rc.count.get()),
                    });
                }
            }
            let top_superkingdoms = self.top_superkingdom_entries_for_bitmap(members, sk_limit);
            return TaxonomicSummary {
                top_taxa,
                top_superkingdoms,
            };
        }

        let ranked_counts = if has_sidecar {
            self.collect_sidecar_tax_rank_counts(members, members_len, tax_dir_count)
        } else {
            self.collect_bitmap_intersection_tax_rank_counts(members, tax_dir_count)
        };
        let top_superkingdoms =
            self.top_superkingdom_entries_from_ranked_counts(&ranked_counts, sk_limit);
        let top_taxa = self.select_top_k_tax_entries(ranked_counts, top_tax_limit);
        TaxonomicSummary {
            top_taxa,
            top_superkingdoms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_u16_and_u32_window_accumulation_match_across_runs_and_ties() {
        let tax_dir_count = 512usize;
        let mut raw_u16 = Vec::with_capacity(2048 * 2);
        let mut raw_u32 = Vec::with_capacity(2048 * 4);
        for i in 0..2048u32 {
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

        let mut bm = RoaringBitmap::new();
        bm.insert_range(13..1999);

        let pairs = raw_u16.as_chunks::<2>().0;
        let quads = raw_u32.as_chunks::<4>().0;
        let mut sparse_u16 =
            collect_sparse_tax_counts_with_tls(tax_dir_count, |counts, touched| {
                let mut cur_rank = 0u32;
                let mut cur_len = 0u32;
                for seq_raw in &bm {
                    let rank = u32::from(u16::from_le_bytes(pairs[seq_raw as usize]));
                    if rank == cur_rank {
                        cur_len = cur_len.saturating_add(1);
                    } else {
                        flush_tax_rank_run(cur_rank, cur_len, tax_dir_count, counts, touched);
                        cur_rank = rank;
                        cur_len = 1;
                    }
                }
                flush_tax_rank_run(cur_rank, cur_len, tax_dir_count, counts, touched);
            });
        let mut sparse_u32 =
            collect_sparse_tax_counts_with_tls(tax_dir_count, |counts, touched| {
                let mut cur_rank = 0u32;
                let mut cur_len = 0u32;
                for seq_raw in &bm {
                    let rank = u32::from_le_bytes(quads[seq_raw as usize]);
                    if rank == cur_rank {
                        cur_len = cur_len.saturating_add(1);
                    } else {
                        flush_tax_rank_run(cur_rank, cur_len, tax_dir_count, counts, touched);
                        cur_rank = rank;
                        cur_len = 1;
                    }
                }
                flush_tax_rank_run(cur_rank, cur_len, tax_dir_count, counts, touched);
            });
        sparse_u16.sort_unstable_by(|&a, &b| a.cmp_desc_count_then_rank(b));
        sparse_u32.sort_unstable_by(|&a, &b| a.cmp_desc_count_then_rank(b));
        assert_eq!(sparse_u16, sparse_u32);
    }

    #[test]
    fn min_branch_and_bound_members_distinguishes_subrange_tiers_from_sparse_full_vault() {
        // Pfam-A.seed virtual tier: 1.27M hits inside 23 containers (0..=22) of a 77.7M-seq vault.
        let pfam_seed_kr = Some(RoaringKeyRange {
            min_key: 0,
            max_key: 22,
        });
        let pfam_threshold = min_branch_and_bound_members_for_span(77_700_000, pfam_seed_kr);
        assert_eq!(pfam_threshold, (23 * 65_536) / 16);
        assert!(
            1_270_000 >= pfam_threshold,
            "dense 23-container sub-range bitmap (84% container density) must enter branch-and-bound"
        );

        // UniRef30 2.65% biophysical filter: 12.55M hits spread across all 7,236 containers (474.2M seqs).
        let uniref30_kr = Some(RoaringKeyRange {
            min_key: 0,
            max_key: 7_235,
        });
        let uniref30_threshold = min_branch_and_bound_members_for_span(474_209_878, uniref30_kr);
        assert_eq!(uniref30_threshold, 474_209_878 / 16);
        assert!(
            12_548_021 < uniref30_threshold,
            "sparse 7,236-container full-vault bitmap (2.65% < 6.25% density) must bypass branch-and-bound"
        );
    }

    #[test]
    fn accumulate_window_slice_matches_sparse_across_all_density_regimes() {
        let items: Vec<[u8; 2]> = (0..5_000u16)
            .map(|i| (((i / 5) % 9) + 1).to_le_bytes())
            .collect();
        let tax_dir_count = 16usize;
        let win_start = 100u32;
        let win_end = 4_600u32;

        // Test 0% (empty), 25% (sparse), 85% (dense complement with trailing run), and 100% (full)
        // over a window_span of 4_500 >= 4_096 so all 4 density branches are exercised.
        let bm_empty = RoaringBitmap::new();
        let mut bm_sparse = RoaringBitmap::new();
        for s in (win_start..win_end).step_by(4) {
            bm_sparse.insert(s);
        }
        let mut bm_dense = RoaringBitmap::new();
        for s in win_start..win_end {
            if s % 7 != 0 && s < win_end - 12 {
                bm_dense.insert(s);
            } else if s >= win_end - 12 {
                // Trailing non-excluded run at the end of the window
                bm_dense.insert(s);
            }
        }
        let mut bm_full = RoaringBitmap::new();
        bm_full.insert_range(win_start..win_end);

        for bm in [&bm_empty, &bm_sparse, &bm_dense, &bm_full] {
            let mut actual =
                collect_sparse_tax_counts_with_tls(tax_dir_count, |counts, touched| {
                    accumulate_window_slice(
                        &items,
                        items.len(),
                        bm,
                        win_start,
                        u64::from(win_end),
                        |pair| u32::from(u16::from_le_bytes(pair)),
                        TaxRunAccumulator::new(counts, touched),
                    );
                });
            let mut expected =
                collect_sparse_tax_counts_with_tls(tax_dir_count, |counts, touched| {
                    let mut acc = TaxRunAccumulator::new(counts, touched);
                    for s in bm.range(win_start..win_end) {
                        acc.push(u32::from(u16::from_le_bytes(items[s as usize])));
                    }
                    acc.finish();
                });
            actual.sort_unstable_by(|&a, &b| a.cmp_desc_count_then_rank(b));
            expected.sort_unstable_by(|&a, &b| a.cmp_desc_count_then_rank(b));
            assert_eq!(actual, expected);
        }
    }
}
