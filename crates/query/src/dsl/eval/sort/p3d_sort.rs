//! Modality-pure `.p3d` structural top-$K$ sequence sorting (`plddt_desc`, `resolution_asc`,
//! `hinge_rmsd_desc`, `helix_pct_desc`, `sheet_pct_desc`, `INV-DSL-P3D-SORT-5`).

use pvault_core::sort::{RankedSeqId, TopKU64Selector};
use pvault_core::types::{P3dChainId, SoaStructure3dView, StructureSource};
use pvault_storage::p3d::{LocalP3dMmapStorage, P3dPinnedIndexView, StructureVaultReader};
use rayon::prelude::*;
use roaring::RoaringBitmap;

use super::{RankedMultiKeySeqId, SortPageSlice};
use crate::dsl::ast::{FilterSortChain, FilterSortOrder};
use crate::p3d_join::{
    P3dJoinEntries, P3dJoinEntriesView, P3dJoinEntry, P3dJoinIndex, RawSlice3dSummary,
};

/// Closed 5-variant ADT for `.p3d` structural sort orders (`INV-DSL-P3D-SORT-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum P3dSortOrder {
    PlddtDesc = 0,
    ResolutionAsc = 1,
    HingeRmsdDesc = 2,
    HelixPctDesc = 3,
    SheetPctDesc = 4,
}

impl P3dSortOrder {
    #[inline]
    #[must_use]
    pub(crate) const fn from_filter_sort_order(sort: FilterSortOrder) -> Option<Self> {
        match sort {
            FilterSortOrder::PlddtDesc => Some(Self::PlddtDesc),
            FilterSortOrder::ResolutionAsc => Some(Self::ResolutionAsc),
            FilterSortOrder::HingeRmsdDesc => Some(Self::HingeRmsdDesc),
            FilterSortOrder::HelixPctDesc => Some(Self::HelixPctDesc),
            FilterSortOrder::SheetPctDesc => Some(Self::SheetPctDesc),
            _ => None,
        }
    }
}

/// Cohesive zero-copy `.p3d` sorting context carried inside `SortIndexCtx` (`INV-DSL-P3D-SORT-5`).
#[derive(Copy, Clone)]
pub(in crate::dsl::eval) struct P3dSortContext<'a> {
    pub(in crate::dsl::eval) p3d: &'a StructureVaultReader<LocalP3dMmapStorage>,
    pub(in crate::dsl::eval) p3d_view: &'a P3dPinnedIndexView<'a>,
    pub(in crate::dsl::eval) join_idx: Option<&'a P3dJoinIndex>,
    pub(in crate::dsl::eval) is_coindexed: bool,
}

/// Sorted flat 1D lookup table mapping distinct multi-conformer `P3dChainId`s to their
/// order-preserving descending `hinge_rmsd` rank (`!rmsd.to_bits()`, strictly `< u32::MAX`).
pub(super) struct PrecomputedHingeRmsdTable {
    entries: Vec<(u32, u32)>,
}

impl PrecomputedHingeRmsdTable {
    pub(super) const EMPTY: Self = Self {
        entries: Vec::new(),
    };

    #[inline]
    #[must_use]
    pub(super) fn lookup_rank(&self, chain_id: u32) -> u32 {
        self.entries
            .binary_search_by_key(&chain_id, |&(cid, _)| cid)
            .map_or(u32::MAX, |idx| self.entries[idx].1)
    }

    pub(super) fn build_for_bitmap(ctx: P3dSortContext<'_>, bitmap: &RoaringBitmap) -> Self {
        let soa_3d = ctx.p3d_view.soa_3d();
        let num_chains = soa_3d.num_chains();
        if num_chains == 0 || bitmap.is_empty() {
            return Self::EMPTY;
        }
        let mut chain_ids = Vec::new();
        if ctx.is_coindexed {
            for raw_id in bitmap {
                let idx = raw_id as usize;
                if idx >= num_chains {
                    break;
                }
                if soa_3d.conf_count(idx) >= 2 {
                    chain_ids.push(raw_id);
                }
            }
        } else if let Some(join_idx) = ctx.join_idx {
            collect_multi_conf_chains_from_join(join_idx, bitmap, &soa_3d, &mut chain_ids);
        }
        Self::compute_from_chain_ids(ctx, chain_ids)
    }

    pub(super) fn build_for_seq_ids(ctx: P3dSortContext<'_>, seq_ids: &[u32]) -> Self {
        let soa_3d = ctx.p3d_view.soa_3d();
        let num_chains = soa_3d.num_chains();
        if num_chains == 0 || seq_ids.is_empty() {
            return Self::EMPTY;
        }
        let mut chain_ids = Vec::new();
        if ctx.is_coindexed {
            for &raw_id in seq_ids {
                let idx = raw_id as usize;
                if idx < num_chains && soa_3d.conf_count(idx) >= 2 {
                    chain_ids.push(raw_id);
                }
            }
        } else if let Some(join_idx) = ctx.join_idx {
            let mut entries_scratch = Vec::with_capacity(8);
            for &raw_id in seq_ids {
                if !join_idx.acc_matches.contains(raw_id) {
                    continue;
                }
                let Some(sid) = pvault_core::types::SeqId::new(raw_id) else {
                    continue;
                };
                join_idx.collect_entries_for_seq(sid, &mut entries_scratch);
                for entry in &entries_scratch {
                    let cid = entry.chain_id.get();
                    if (cid as usize) < num_chains && soa_3d.conf_count(cid as usize) >= 2 {
                        chain_ids.push(cid);
                    }
                }
            }
        }
        Self::compute_from_chain_ids(ctx, chain_ids)
    }

    fn compute_from_chain_ids(ctx: P3dSortContext<'_>, mut chain_ids: Vec<u32>) -> Self {
        if chain_ids.is_empty() {
            return Self::EMPTY;
        }
        chain_ids.sort_unstable();
        chain_ids.dedup();

        let eval_chain = |raw_cid: u32| -> Option<(u32, u32)> {
            let cid = P3dChainId::new(raw_cid)?;
            let rmsd = ctx
                .p3d
                .chain_hinge_backbone_rmsd_with_view(ctx.p3d_view, cid)
                .ok()?;
            let rank = hinge_rmsd_to_desc_rank(rmsd);
            (rank < u32::MAX).then_some((raw_cid, rank))
        };

        let entries: Vec<(u32, u32)> = if chain_ids.len() > 16 {
            chain_ids
                .par_iter()
                .filter_map(|&cid| eval_chain(cid))
                .collect()
        } else {
            chain_ids.into_iter().filter_map(eval_chain).collect()
        };
        Self { entries }
    }
}

#[inline]
fn hinge_rmsd_to_desc_rank(rmsd: f32) -> u32 {
    if !rmsd.is_finite() || rmsd <= 0.0 {
        return u32::MAX;
    }
    let bits = rmsd.to_bits();
    if bits == 0 { u32::MAX } else { !bits }
}

fn collect_multi_conf_chains_from_join(
    join_idx: &P3dJoinIndex,
    bitmap: &RoaringBitmap,
    soa_3d: &SoaStructure3dView<'_>,
    out_chains: &mut Vec<u32>,
) {
    let matched_3d = bitmap & &join_idx.acc_matches;
    if matched_3d.is_empty() {
        return;
    }
    let num_chains = soa_3d.num_chains();
    for_each_matched_join_entry(join_idx, &matched_3d, |_, entry| {
        let cid = entry.chain_id.get();
        if (cid as usize) < num_chains && soa_3d.conf_count(cid as usize) >= 2 {
            out_chains.push(cid);
        }
    });
}

#[inline]
fn eval_entry_p3d_rank(
    soa_3d: &SoaStructure3dView<'_>,
    order: P3dSortOrder,
    chain_id: u32,
    slice_summary: Option<RawSlice3dSummary>,
    hinge_table: &PrecomputedHingeRmsdTable,
) -> u32 {
    let c_idx = chain_id as usize;
    if c_idx >= soa_3d.num_chains() {
        return u32::MAX;
    }
    match order {
        P3dSortOrder::PlddtDesc => {
            let plddt = match slice_summary {
                Some(summary) => summary.mean_plddt(),
                None => soa_3d.predicted_mean_plddt_at(c_idx),
            };
            plddt.map_or(u32::MAX, |p| u32::from(100u8.saturating_sub(p)))
        }
        P3dSortOrder::ResolutionAsc => {
            if soa_3d
                .source(c_idx)
                .is_some_and(StructureSource::is_experimental)
            {
                let res_h = soa_3d.resolution_hundredths_at(c_idx);
                if res_h > 0 {
                    u32::from(res_h)
                } else {
                    u32::MAX
                }
            } else {
                u32::MAX
            }
        }
        P3dSortOrder::HingeRmsdDesc => {
            if soa_3d.conf_count(c_idx) < 2 {
                u32::MAX
            } else {
                hinge_table.lookup_rank(chain_id)
            }
        }
        P3dSortOrder::HelixPctDesc => {
            let q = if let Some(summary) = slice_summary {
                (summary.has_dssp() && summary.helix_pct_q <= 200).then_some(summary.helix_pct_q)
            } else {
                let v = soa_3d.helix_pct_q(c_idx);
                (v <= 200).then_some(v)
            };
            q.map_or(u32::MAX, |v| u32::from(200u8 - v))
        }
        P3dSortOrder::SheetPctDesc => {
            let q = if let Some(summary) = slice_summary {
                (summary.has_dssp() && summary.sheet_pct_q <= 200).then_some(summary.sheet_pct_q)
            } else {
                let v = soa_3d.sheet_pct_q(c_idx);
                (v <= 200).then_some(v)
            };
            q.map_or(u32::MAX, |v| u32::from(200u8 - v))
        }
    }
}

fn for_each_matched_join_entry(
    join_idx: &P3dJoinIndex,
    matched_3d: &RoaringBitmap,
    mut on_entry: impl FnMut(usize, P3dJoinEntry),
) {
    let entries_len = join_idx.seq_to_chain.len();
    if entries_len == 0 || matched_3d.is_empty() {
        return;
    }
    let use_gallop = matched_3d.len().saturating_mul(8) < entries_len as u64;
    match join_idx.seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(entries) => {
            if use_gallop {
                let mut cursor = 0usize;
                for raw_id in matched_3d {
                    let rem = &entries[cursor..];
                    if rem.is_empty() {
                        break;
                    }
                    cursor += P3dJoinEntries::gallop_find_decoded_slice(rem, raw_id);
                    while cursor < entries.len() && entries[cursor].pvault_seq_id == raw_id {
                        on_entry(cursor, entries[cursor]);
                        cursor += 1;
                    }
                }
            } else {
                for (idx, &entry) in entries.iter().enumerate() {
                    if matched_3d.contains(entry.pvault_seq_id) {
                        on_entry(idx, entry);
                    }
                }
            }
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            if use_gallop {
                let mut cursor = 0usize;
                for raw_id in matched_3d {
                    let rem = &chunks[cursor..];
                    if rem.is_empty() {
                        break;
                    }
                    cursor += P3dJoinEntries::gallop_find_raw_chunks(rem, raw_id);
                    while cursor < chunks.len()
                        && P3dJoinEntry::seq_id_from_le_chunk(chunks[cursor]) == raw_id
                    {
                        if let Some(entry) = P3dJoinEntry::from_le_bytes(chunks[cursor]) {
                            on_entry(cursor, entry);
                        }
                        cursor += 1;
                    }
                }
            } else {
                for (idx, &chunk) in chunks.iter().enumerate() {
                    let sid = P3dJoinEntry::seq_id_from_le_chunk(chunk);
                    if matched_3d.contains(sid)
                        && let Some(entry) = P3dJoinEntry::from_le_bytes(chunk)
                    {
                        on_entry(idx, entry);
                    }
                }
            }
        }
    }
}

/// Visits every qualifying `(raw_seq_id, best_rank)` (`best_rank < u32::MAX`) in strictly
/// ascending `raw_seq_id` order with zero deduplication `HashMap` (`INV-DSL-P3D-SORT-5`).
pub(super) fn for_each_qualifying_p3d_seq_rank(
    ctx: P3dSortContext<'_>,
    bitmap: &RoaringBitmap,
    order: P3dSortOrder,
    hinge_table: &PrecomputedHingeRmsdTable,
    mut on_seq: impl FnMut(u32, u32),
) {
    let soa_3d = ctx.p3d_view.soa_3d();
    let num_chains = soa_3d.num_chains();
    if num_chains == 0 || bitmap.is_empty() {
        return;
    }
    if ctx.is_coindexed {
        for raw_id in bitmap {
            if (raw_id as usize) >= num_chains {
                break;
            }
            let rank = eval_entry_p3d_rank(&soa_3d, order, raw_id, None, hinge_table);
            if rank < u32::MAX {
                on_seq(raw_id, rank);
            }
        }
        return;
    }
    let Some(join_idx) = ctx.join_idx else {
        return;
    };
    let matched_3d = bitmap & &join_idx.acc_matches;
    if matched_3d.is_empty() {
        return;
    }
    let slice_summaries = join_idx.slice_summaries();
    let mut cur_seq: Option<u32> = None;
    let mut best_rank = u32::MAX;

    for_each_matched_join_entry(join_idx, &matched_3d, |entry_idx, entry| {
        let raw_id = entry.pvault_seq_id;
        if cur_seq != Some(raw_id) {
            if let Some(prev_id) = cur_seq
                && best_rank < u32::MAX
            {
                on_seq(prev_id, best_rank);
            }
            cur_seq = Some(raw_id);
            best_rank = u32::MAX;
        }
        let summary = slice_summaries.and_then(|s| s.get(entry_idx).copied());
        let r = eval_entry_p3d_rank(&soa_3d, order, entry.chain_id.get(), summary, hinge_table);
        if r < best_rank {
            best_rank = r;
        }
    });
    if let Some(prev_id) = cur_seq
        && best_rank < u32::MAX
    {
        on_seq(prev_id, best_rank);
    }
}

/// Evaluates the best `.p3d` rank for a single `raw_seq_id` using an optional monotonic join cursor.
#[inline]
#[must_use]
pub(super) fn eval_p3d_rank_for_seq(
    ctx_opt: Option<P3dSortContext<'_>>,
    order: P3dSortOrder,
    raw_id: u32,
    hinge_table: &PrecomputedHingeRmsdTable,
    join_cursor: Option<&mut usize>,
) -> u32 {
    let Some(ctx) = ctx_opt else {
        return u32::MAX;
    };
    let soa_3d = ctx.p3d_view.soa_3d();
    if soa_3d.num_chains() == 0 {
        return u32::MAX;
    }
    if ctx.is_coindexed {
        return eval_entry_p3d_rank(&soa_3d, order, raw_id, None, hinge_table);
    }
    let Some(join_idx) = ctx.join_idx else {
        return u32::MAX;
    };
    if !join_idx.acc_matches.contains(raw_id) {
        return u32::MAX;
    }
    let start = match join_cursor {
        Some(cursor) => {
            *cursor = join_idx
                .seq_to_chain
                .gallop_find_seq_id_from(*cursor, raw_id);
            *cursor
        }
        None => join_idx.seq_to_chain.partition_point_seq_id(raw_id),
    };
    let slice_summaries = join_idx.slice_summaries();
    let mut best_rank = u32::MAX;
    match join_idx.seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(entries) => {
            for (rel, &entry) in entries[start..].iter().enumerate() {
                if entry.pvault_seq_id != raw_id {
                    break;
                }
                let summary = slice_summaries.and_then(|s| s.get(start + rel).copied());
                let r =
                    eval_entry_p3d_rank(&soa_3d, order, entry.chain_id.get(), summary, hinge_table);
                if r < best_rank {
                    best_rank = r;
                }
            }
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            for (rel, &chunk) in chunks[start..].iter().enumerate() {
                if P3dJoinEntry::seq_id_from_le_chunk(chunk) != raw_id {
                    break;
                }
                if let Some(entry) = P3dJoinEntry::from_le_bytes(chunk) {
                    let summary = slice_summaries.and_then(|s| s.get(start + rel).copied());
                    let r = eval_entry_p3d_rank(
                        &soa_3d,
                        order,
                        entry.chain_id.get(),
                        summary,
                        hinge_table,
                    );
                    if r < best_rank {
                        best_rank = r;
                    }
                }
            }
        }
    }
    best_rank
}

/// Hydrates exact `.p3d` ranks at key indices `start_key_idx..chain.len()` across a bounded
/// candidate band in Phase 2 (`INV-DSL-MULTIKEY-OVERFLOW-4`, `INV-DSL-P3D-SORT-5`).
pub(in crate::dsl::eval) fn hydrate_p3d_ranks_for_band(
    ctx_opt: Option<P3dSortContext<'_>>,
    chain: FilterSortChain,
    start_key_idx: usize,
    candidates: &mut [RankedMultiKeySeqId],
) {
    let keys = chain.as_slice();
    if candidates.is_empty() || start_key_idx >= keys.len() {
        return;
    }
    let has_p3d_tail = keys[start_key_idx..].iter().any(|k| k.is_p3d_sort());
    if !has_p3d_tail {
        return;
    }
    let Some(ctx) = ctx_opt else {
        for cand in candidates {
            for (j, &key) in keys.iter().enumerate().skip(start_key_idx) {
                if key.is_p3d_sort() {
                    cand.ranks[j] = u32::MAX;
                }
            }
        }
        return;
    };
    let needs_hinge = keys[start_key_idx..].contains(&FilterSortOrder::HingeRmsdDesc);
    let hinge_table = if needs_hinge {
        let seq_ids: Vec<u32> = candidates.iter().map(|c| c.raw_seq_id).collect();
        PrecomputedHingeRmsdTable::build_for_seq_ids(ctx, &seq_ids)
    } else {
        PrecomputedHingeRmsdTable::EMPTY
    };
    for cand in candidates {
        for (j, &key) in keys.iter().enumerate().skip(start_key_idx) {
            if let Some(p3d_ord) = P3dSortOrder::from_filter_sort_order(key) {
                cand.ranks[j] =
                    eval_p3d_rank_for_seq(Some(ctx), p3d_ord, cand.raw_seq_id, &hinge_table, None);
            }
        }
    }
}

/// Executes single-key top-$K$ `.p3d` structural sorting, placing unqualified / missing-3D
/// sequences strictly last (`rank = u32::MAX`, tie-broken by `seq_id ASC`) without cloning
/// `bitmap` (`INV-DSL-P3D-SORT-5`).
pub(super) fn select_p3d_sorted_ranked_page(
    ctx_opt: Option<P3dSortContext<'_>>,
    bitmap: &RoaringBitmap,
    order: P3dSortOrder,
    slice: SortPageSlice,
) -> Vec<RankedSeqId> {
    if slice.k == 0 || slice.take_count == 0 || bitmap.is_empty() {
        return Vec::new();
    }
    let Some(ctx) = ctx_opt else {
        return select_unqualified_tail_page(bitmap, None, slice);
    };
    if ctx.p3d_view.soa_3d().num_chains() == 0 {
        return select_unqualified_tail_page(bitmap, None, slice);
    }

    let hinge_table = if order == P3dSortOrder::HingeRmsdDesc {
        PrecomputedHingeRmsdTable::build_for_bitmap(ctx, bitmap)
    } else {
        PrecomputedHingeRmsdTable::EMPTY
    };

    let mut sel = TopKU64Selector::with_capacity(slice.k);
    let mut qualifying_count = 0usize;
    let mut qualifying_bm = RoaringBitmap::new();

    for_each_qualifying_p3d_seq_rank(ctx, bitmap, order, &hinge_table, |raw_id, rank| {
        sel.push(rank, raw_id);
        if qualifying_count < slice.k {
            qualifying_bm.insert(raw_id);
        }
        qualifying_count += 1;
    });

    if qualifying_count >= slice.k {
        return sel.into_ranked_page(slice.offset, slice.take_count);
    }

    let mut out = if slice.offset < qualifying_count {
        sel.into_ranked_page(slice.offset, slice.take_count)
    } else {
        Vec::with_capacity(slice.take_count)
    };
    let rem_take = slice.take_count.saturating_sub(out.len());
    if rem_take == 0 {
        return out;
    }
    let tail_slice = SortPageSlice {
        k: slice.k,
        offset: slice.offset.saturating_sub(qualifying_count),
        take_count: rem_take,
    };
    out.extend(select_unqualified_tail_page(
        bitmap,
        Some(&qualifying_bm),
        tail_slice,
    ));
    out
}

fn select_unqualified_tail_page(
    bitmap: &RoaringBitmap,
    qualifying_bm: Option<&RoaringBitmap>,
    slice: SortPageSlice,
) -> Vec<RankedSeqId> {
    if slice.take_count == 0 {
        return Vec::new();
    }
    match qualifying_bm {
        None => {
            let mut out = Vec::with_capacity(slice.take_count);
            let start_rank = u32::try_from(slice.offset).unwrap_or(u32::MAX);
            for i in 0..slice.take_count {
                let rank = start_rank.saturating_add(u32::try_from(i).unwrap_or(0));
                let Some(raw_id) = bitmap.select(rank) else {
                    break;
                };
                out.push(RankedSeqId::new(u32::MAX, raw_id));
            }
            out
        }
        Some(q_bm) => bitmap
            .iter()
            .filter(|id| !q_bm.contains(*id))
            .skip(slice.offset)
            .take(slice.take_count)
            .map(|raw_id| RankedSeqId::new(u32::MAX, raw_id))
            .collect(),
    }
}
