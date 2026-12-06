//! Modality-pure `.p3d` structural top-$K$ sequence sorting (`plddt_{desc,asc}`,
//! `resolution_{asc,desc}`, `hinge_rmsd_{desc,asc}`, `helix_pct_{desc,asc}`,
//! `sheet_pct_{desc,asc}`, `INV-P3D-SORT-KEYS-5`, `INV-P3D-HINGE-NULL-PARITY-7`).

use pvault_core::sort::{RankedSeqId, TopKU64Selector};
use pvault_core::types::{P3dChainId, SoaStructure3dView, StructureSource};
use pvault_storage::p3d::{LocalP3dMmapStorage, P3dPinnedIndexView, StructureVaultReader};
use rayon::prelude::*;
use roaring::RoaringBitmap;

use super::SortPageSlice;
use crate::dsl::ast::FilterSortOrder;
use crate::p3d_join::{
    P3dJoinEntries, P3dJoinEntriesView, P3dJoinEntry, P3dJoinIndex, RawSlice3dSummary,
};

/// Closed 10-variant ADT for bidirectional `.p3d` structural sort orders (`INV-P3D-SORT-KEYS-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum P3dSortOrder {
    PlddtDesc = 0,
    ResolutionAsc = 1,
    HingeRmsdDesc = 2,
    HelixPctDesc = 3,
    SheetPctDesc = 4,
    PlddtAsc = 5,
    ResolutionDesc = 6,
    HingeRmsdAsc = 7,
    HelixPctAsc = 8,
    SheetPctAsc = 9,
}

impl P3dSortOrder {
    #[inline]
    #[must_use]
    pub(crate) const fn from_filter_sort_order(sort: FilterSortOrder) -> Option<Self> {
        match sort {
            FilterSortOrder::PlddtDesc => Some(Self::PlddtDesc),
            FilterSortOrder::PlddtAsc => Some(Self::PlddtAsc),
            FilterSortOrder::ResolutionAsc => Some(Self::ResolutionAsc),
            FilterSortOrder::ResolutionDesc => Some(Self::ResolutionDesc),
            FilterSortOrder::HingeRmsdDesc => Some(Self::HingeRmsdDesc),
            FilterSortOrder::HingeRmsdAsc => Some(Self::HingeRmsdAsc),
            FilterSortOrder::HelixPctDesc => Some(Self::HelixPctDesc),
            FilterSortOrder::HelixPctAsc => Some(Self::HelixPctAsc),
            FilterSortOrder::SheetPctDesc => Some(Self::SheetPctDesc),
            FilterSortOrder::SheetPctAsc => Some(Self::SheetPctAsc),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_hinge_rmsd(self) -> bool {
        matches!(self, Self::HingeRmsdDesc | Self::HingeRmsdAsc)
    }
}

/// Cohesive zero-copy `.p3d` sorting context carried inside `SortIndexCtx` (`INV-P3D-SORT-KEYS-5`).
#[derive(Copy, Clone)]
pub(in crate::dsl::eval) struct P3dSortContext<'a> {
    pub(in crate::dsl::eval) p3d: &'a StructureVaultReader<LocalP3dMmapStorage>,
    pub(in crate::dsl::eval) p3d_view: &'a P3dPinnedIndexView<'a>,
    pub(in crate::dsl::eval) join_idx: Option<&'a P3dJoinIndex>,
    pub(in crate::dsl::eval) is_coindexed: bool,
}

/// Sorted flat 1D lookup table mapping distinct multi-conformer `P3dChainId`s to normalized
/// non-negative IEEE-754 `hinge_rmsd` magnitude bits (`0` for `±0.0`, `rmsd.to_bits()` for finite
/// `rmsd > 0.0`), omitting invalid/non-finite/negative entries so missing lookups map cleanly to
/// `u32::MAX` (`NULLS LAST`) in both ascending and descending sorts (`INV-P3D-HINGE-NULL-PARITY-7`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct HingeRmsdEntry {
    chain_id: u32,
    asc_bits: u32,
}

pub(super) struct PrecomputedHingeRmsdTable {
    entries: Vec<HingeRmsdEntry>,
}

impl PrecomputedHingeRmsdTable {
    pub(super) const EMPTY: Self = Self {
        entries: Vec::new(),
    };

    #[inline]
    #[must_use]
    pub(super) fn lookup_asc_rank(&self, chain_id: u32) -> u32 {
        self.entries
            .binary_search_by_key(&chain_id, |e| e.chain_id)
            .map_or(u32::MAX, |idx| self.entries[idx].asc_bits)
    }

    #[inline]
    #[must_use]
    pub(super) fn lookup_desc_rank(&self, chain_id: u32) -> u32 {
        self.entries
            .binary_search_by_key(&chain_id, |e| e.chain_id)
            .map_or(u32::MAX, |idx| 0xFFFF_FFFE - self.entries[idx].asc_bits)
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

        let eval_chain = |raw_cid: u32| -> Option<HingeRmsdEntry> {
            let cid = P3dChainId::new(raw_cid)?;
            let rmsd = ctx
                .p3d
                .chain_hinge_backbone_rmsd_with_view(ctx.p3d_view, cid)
                .ok()?;
            let asc_bits = hinge_rmsd_to_asc_bits(rmsd)?;
            Some(HingeRmsdEntry {
                chain_id: raw_cid,
                asc_bits,
            })
        };

        let entries: Vec<HingeRmsdEntry> = if chain_ids.len() > 16 {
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

/// Normalizes a valid multi-conformer `hinge_rmsd` (`finite && >= 0.0`) to its bijective ascending
/// IEEE-754 bit rank (`0` for `±0.0`, `rmsd.to_bits()` in `1..=0x7F7F_FFFF` for finite `rmsd > 0.0`),
/// returning `None` for non-finite or negative values (`NULL`, `INV-P3D-HINGE-NULL-PARITY-7`).
#[inline]
fn hinge_rmsd_to_asc_bits(rmsd: f32) -> Option<u32> {
    if !rmsd.is_finite() || rmsd < 0.0 {
        return None;
    }
    if rmsd == 0.0 {
        Some(0)
    } else {
        Some(rmsd.to_bits())
    }
}

/// Maps a multi-conformer `hinge_rmsd` value to an ascending total-order `u32` sort key
/// (`INV-P3D-HINGE-NULL-PARITY-7`):
/// - `0`: valid multi-conformer `0.0` (including `-0.0`)
/// - `1..=0x7F7F_FFFF`: finite `rmsd > 0.0` via `rmsd.to_bits()` (strictly ascending)
/// - `u32::MAX` (`0xFFFF_FFFF`): `NULL` (`conf_count < 2`, non-finite, or `< 0.0`).
#[cfg(test)]
#[inline]
fn hinge_rmsd_to_asc_rank(rmsd: f32) -> u32 {
    hinge_rmsd_to_asc_bits(rmsd).unwrap_or(u32::MAX)
}

/// Maps a multi-conformer `hinge_rmsd` value to a descending total-order `u32` sort key
/// (`INV-P3D-HINGE-NULL-PARITY-7`):
/// - `u32::MAX` (`0xFFFF_FFFF`): `NULL` (`conf_count < 2`, non-finite, or `< 0.0`)
/// - `u32::MAX - 1` (`0xFFFF_FFFE`): valid multi-conformer `0.0` (including `-0.0`)
/// - `0x807F_FFFF..=0xFFFF_FFFD`: finite `rmsd > 0.0` via `0xFFFF_FFFE - rmsd.to_bits()`
///   (bijective, strictly descending, collision-free down to `f32::from_bits(1)`).
#[cfg(test)]
#[inline]
fn hinge_rmsd_to_desc_rank(rmsd: f32) -> u32 {
    hinge_rmsd_to_asc_bits(rmsd).map_or(u32::MAX, |bits| 0xFFFF_FFFE - bits)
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
        P3dSortOrder::PlddtDesc | P3dSortOrder::PlddtAsc => {
            let plddt = match slice_summary {
                Some(summary) => summary.mean_plddt(),
                None => soa_3d.predicted_mean_plddt_at(c_idx),
            };
            plddt.map_or(u32::MAX, |p| {
                if order == P3dSortOrder::PlddtDesc {
                    u32::from(100u8.saturating_sub(p))
                } else {
                    u32::from(p)
                }
            })
        }
        P3dSortOrder::ResolutionAsc | P3dSortOrder::ResolutionDesc => {
            if soa_3d
                .source(c_idx)
                .is_some_and(StructureSource::is_experimental)
            {
                let res_h = soa_3d.resolution_hundredths_at(c_idx);
                if res_h > 0 {
                    if order == P3dSortOrder::ResolutionAsc {
                        u32::from(res_h)
                    } else {
                        u32::from(u16::MAX - res_h)
                    }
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
                hinge_table.lookup_desc_rank(chain_id)
            }
        }
        P3dSortOrder::HingeRmsdAsc => {
            if soa_3d.conf_count(c_idx) < 2 {
                u32::MAX
            } else {
                hinge_table.lookup_asc_rank(chain_id)
            }
        }
        P3dSortOrder::HelixPctDesc | P3dSortOrder::HelixPctAsc => {
            let q = if let Some(summary) = slice_summary {
                (summary.has_dssp() && summary.helix_pct_q <= 200).then_some(summary.helix_pct_q)
            } else {
                let v = soa_3d.helix_pct_q(c_idx);
                (v <= 200).then_some(v)
            };
            q.map_or(u32::MAX, |v| {
                if order == P3dSortOrder::HelixPctDesc {
                    u32::from(200u8 - v)
                } else {
                    u32::from(v)
                }
            })
        }
        P3dSortOrder::SheetPctDesc | P3dSortOrder::SheetPctAsc => {
            let q = if let Some(summary) = slice_summary {
                (summary.has_dssp() && summary.sheet_pct_q <= 200).then_some(summary.sheet_pct_q)
            } else {
                let v = soa_3d.sheet_pct_q(c_idx);
                (v <= 200).then_some(v)
            };
            q.map_or(u32::MAX, |v| {
                if order == P3dSortOrder::SheetPctDesc {
                    u32::from(200u8 - v)
                } else {
                    u32::from(v)
                }
            })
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

    let hinge_table = if order.is_hinge_rmsd() {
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

#[cfg(test)]
mod tests {
    use super::{hinge_rmsd_to_asc_rank, hinge_rmsd_to_desc_rank};

    #[test]
    fn test_hinge_rmsd_desc_and_asc_rank_total_order_and_nulls_last() {
        let r_max = hinge_rmsd_to_desc_rank(f32::MAX);
        let r_high = hinge_rmsd_to_desc_rank(5.25);
        let r_mid = hinge_rmsd_to_desc_rank(1.5);
        let r_subnormal = hinge_rmsd_to_desc_rank(f32::from_bits(1));
        let r_zero = hinge_rmsd_to_desc_rank(0.0);
        let r_neg_zero = hinge_rmsd_to_desc_rank(-0.0);
        let r_nan = hinge_rmsd_to_desc_rank(f32::NAN);
        let r_inf = hinge_rmsd_to_desc_rank(f32::INFINITY);
        let r_neg = hinge_rmsd_to_desc_rank(-0.001);

        assert!(r_max < r_high);
        assert!(r_high < r_mid);
        assert!(r_mid < r_subnormal);
        assert!(r_subnormal < r_zero);
        assert_eq!(r_zero, u32::MAX - 1);
        assert_eq!(r_neg_zero, u32::MAX - 1);
        assert_eq!(r_nan, u32::MAX);
        assert_eq!(r_inf, u32::MAX);
        assert_eq!(r_neg, u32::MAX);

        // Ascending order: 0.0 == -0.0 == 0 < subnormal < 1.5 < 5.25 < f32::MAX < NULL (u32::MAX)
        let a_zero = hinge_rmsd_to_asc_rank(0.0);
        let a_neg_zero = hinge_rmsd_to_asc_rank(-0.0);
        let a_subnormal = hinge_rmsd_to_asc_rank(f32::from_bits(1));
        let a_mid = hinge_rmsd_to_asc_rank(1.5);
        let a_high = hinge_rmsd_to_asc_rank(5.25);
        let a_max = hinge_rmsd_to_asc_rank(f32::MAX);
        let a_nan = hinge_rmsd_to_asc_rank(f32::NAN);
        let a_inf = hinge_rmsd_to_asc_rank(f32::INFINITY);
        let a_neg = hinge_rmsd_to_asc_rank(-0.001);

        assert_eq!(a_zero, 0);
        assert_eq!(a_neg_zero, 0);
        assert!(a_zero < a_subnormal);
        assert!(a_subnormal < a_mid);
        assert!(a_mid < a_high);
        assert!(a_high < a_max);
        assert!(a_max < u32::MAX);
        assert_eq!(a_nan, u32::MAX);
        assert_eq!(a_inf, u32::MAX);
        assert_eq!(a_neg, u32::MAX);
    }
}
