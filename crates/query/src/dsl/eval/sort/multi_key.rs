//! Multi-column lexicographic top-$K$ tie-band selection (`FilterSortChain`) with `PVOVF1`
//! exact unified ranks, `.p3d`-first candidate pruning, deduplicated `hinge_rmsd` precomputation,
//! and per-row legacy sentinel masking (`INV-DSL-MULTIKEY-OVERFLOW-4`, `INV-DSL-P3D-SORT-5`).

use pvault_core::biophysics::{SoaBiophysView, member_pro_pct_q};
use pvault_core::types::BiophysicsColumnId;
use pvault_storage::format::PinnedIndexView;
use roaring::RoaringBitmap;

use super::cluster_rank::{
    MemberSimilarityField, eval_pct_id_or_cov_for_raw_id, resolve_multi_cluster_from,
};
use super::p3d_sort::{
    P3dSortOrder, PrecomputedHingeRmsdTable, eval_p3d_rank_for_seq,
    for_each_qualifying_p3d_seq_rank,
};
use super::planar_u8::{
    LEGACY_SENTINEL_REFINE_CAP, OverflowSortSpec, TopologyField, exact_residue_pct_q,
};
use super::seq_len_mw::eval_unified_mw_da;
use super::{
    RankedMultiKeySeqId, SortDirection, SortIndexCtx, SortPageSlice, biophys_column_for_sort,
};
use crate::dsl::ast::{FilterSortChain, FilterSortOrder, MAX_SORT_CHAIN_KEYS};

/// Returns `true` iff `key` must be compared strictly by its hydrated unified `u32` rank in
/// `RankedMultiKeySeqId` rather than `FilterSortOrder::compare_field_only` (covering all 5 `.p3d`
/// orders plus `LongestIdr`, `TmHelices`, and `CoiledCoils`, `INV-DSL-MULTIKEY-OVERFLOW-4`).
#[inline]
#[must_use]
pub(crate) const fn is_exact_rank_only_key(key: FilterSortOrder) -> bool {
    key.is_p3d_sort()
        || matches!(
            key,
            FilterSortOrder::LongestIdrAsc
                | FilterSortOrder::LongestIdrDesc
                | FilterSortOrder::TmHelicesAsc
                | FilterSortOrder::TmHelicesDesc
                | FilterSortOrder::CoiledCoilsAsc
                | FilterSortOrder::CoiledCoilsDesc
        )
}

/// Returns `true` iff `key` is an approximate continuous-`f32` biophysical metric whose quantized
/// Phase-1 rank requires post-selection `f32` tie refinement (halting `multi_key_prefix_len`).
#[inline]
#[must_use]
const fn is_continuous_f32_key(key: FilterSortOrder) -> bool {
    key.requires_materialized_refinement()
        && !matches!(
            key,
            FilterSortOrder::CysCountAsc | FilterSortOrder::CysCountDesc
        )
}

/// Returns the Phase-1 evaluated key prefix length (`1..=chain.len()`), halting at the first
/// approximate continuous-`f32` key (`INV-DSL-MULTIKEY-OVERFLOW-4`).
#[inline]
#[must_use]
pub(crate) fn multi_key_prefix_len(chain: FilterSortChain) -> usize {
    let keys = chain.as_slice();
    keys.iter()
        .position(|&k| is_continuous_f32_key(k))
        .map_or(keys.len(), |idx| idx + 1)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct MultiSortCandidate {
    ranks: [u32; MAX_SORT_CHAIN_KEYS],
    raw_id: u32,
}

impl MultiSortCandidate {
    const MAX: Self = Self {
        ranks: [u32::MAX; MAX_SORT_CHAIN_KEYS],
        raw_id: u32::MAX,
    };

    #[inline]
    const fn into_ranked(self) -> RankedMultiKeySeqId {
        RankedMultiKeySeqId::new(self.ranks, self.raw_id)
    }
}

struct MultiKeyTopKSelector {
    k: usize,
    retain_ties: bool,
    max_retained: usize,
    cap: usize,
    threshold: MultiSortCandidate,
    buf: Vec<MultiSortCandidate>,
}

impl MultiKeyTopKSelector {
    fn with_capacity(k: usize, retain_ties: bool, extra_tie_cap: usize) -> Self {
        let max_retained = if retain_ties {
            k.saturating_add(extra_tie_cap).max(512)
        } else {
            k
        };
        let cap = max_retained.saturating_mul(2).max(256);
        Self {
            k,
            retain_ties,
            max_retained,
            cap,
            threshold: MultiSortCandidate::MAX,
            buf: Vec::with_capacity(cap.min(4_096)),
        }
    }

    #[inline]
    fn push(&mut self, cand: MultiSortCandidate) {
        if self.k == 0 {
            return;
        }
        if self.retain_ties {
            if cand.ranks > self.threshold.ranks
                || (self.buf.len() >= self.max_retained && cand >= self.threshold)
            {
                return;
            }
        } else if cand >= self.threshold {
            return;
        }
        self.buf.push(cand);
        if self.buf.len() >= self.cap {
            self.compact();
        }
    }

    fn compact(&mut self) {
        if self.buf.len() <= self.k {
            return;
        }
        self.buf.select_nth_unstable(self.k - 1);
        let kth = self.buf[self.k - 1];
        if self.retain_ties {
            let cutoff_ranks = kth.ranks;
            self.buf.retain(|c| c.ranks <= cutoff_ranks);
            if self.buf.len() > self.max_retained {
                self.buf.select_nth_unstable(self.max_retained - 1);
                self.threshold = self.buf[self.max_retained - 1];
                self.buf.truncate(self.max_retained);
            } else {
                self.threshold = MultiSortCandidate {
                    ranks: cutoff_ranks,
                    raw_id: u32::MAX,
                };
            }
        } else {
            self.threshold = kth;
            self.buf.truncate(self.k);
        }
    }

    fn into_sorted(mut self) -> Vec<MultiSortCandidate> {
        if self.buf.len() > self.k {
            self.compact();
        }
        self.buf.sort_unstable();
        self.buf
    }
}

struct MultiKeyEvalEnv<'a> {
    ctx: SortIndexCtx<'a>,
    soa: Option<SoaBiophysView<'a>>,
    hinge_table: PrecomputedHingeRmsdTable,
}

impl MultiKeyEvalEnv<'_> {
    #[inline]
    fn has_overflow(&self) -> bool {
        self.soa
            .as_ref()
            .and_then(SoaBiophysView::overflow)
            .is_some()
    }

    #[inline]
    fn eval_key_rank(
        &self,
        key: FilterSortOrder,
        raw_id: u32,
        cluster_cursor: &mut usize,
        join_cursor: Option<&mut usize>,
    ) -> (u32, bool) {
        if let Some(p3d_ord) = P3dSortOrder::from_filter_sort_order(key) {
            return (
                eval_p3d_rank_for_seq(
                    self.ctx.p3d,
                    p3d_ord,
                    raw_id,
                    &self.hinge_table,
                    join_cursor,
                ),
                false,
            );
        }
        if let Some((spec, dir)) = OverflowSortSpec::from_filter_sort_order(key) {
            return self.eval_overflow_key_rank(spec, dir, raw_id);
        }
        let idx = raw_id as usize;
        let soa_ref = self.soa.as_ref();
        if matches!(
            key,
            FilterSortOrder::CysPctAsc | FilterSortOrder::CysPctDesc
        ) {
            return (self.eval_cys_pct_rank(key, raw_id), false);
        }
        if let Some((col_id, dir)) = biophys_column_for_sort(key) {
            let Some(val) = soa_ref.and_then(|s| s.column(col_id).get(idx).copied()) else {
                return (u32::MAX, false);
            };
            return (u32::from(dir.to_u8_bucket(val)), false);
        }
        let rank = eval_non_biophys_u8_rank(
            self.ctx.view,
            self.ctx.stride_first_seq,
            soa_ref,
            key,
            raw_id,
            cluster_cursor,
        );
        (rank, false)
    }

    #[inline]
    fn eval_overflow_key_rank(
        &self,
        spec: OverflowSortSpec,
        dir: SortDirection,
        raw_id: u32,
    ) -> (u32, bool) {
        let Some(ref soa) = self.soa else {
            return (u32::MAX, false);
        };
        let idx = raw_id as usize;
        let raw_u8 = match spec {
            OverflowSortSpec::Cys => soa.column(BiophysicsColumnId::CysCount).get(idx).copied(),
            OverflowSortSpec::LongestIdr => {
                soa.column(BiophysicsColumnId::LongestIdr).get(idx).copied()
            }
            OverflowSortSpec::A280 => soa
                .column(BiophysicsColumnId::Uv280Extinction)
                .get(idx)
                .copied(),
            OverflowSortSpec::Charge => soa
                .column(BiophysicsColumnId::NetChargePh74)
                .get(idx)
                .copied(),
            OverflowSortSpec::TmHelices => soa
                .column(BiophysicsColumnId::Topology)
                .get(idx)
                .map(|&q| TopologyField::TransmembraneHelices.unpack(q)),
            OverflowSortSpec::CoiledCoils => soa
                .column(BiophysicsColumnId::Topology)
                .get(idx)
                .map(|&q| TopologyField::CoiledCoils.unpack(q)),
        };
        let Some(val) = raw_u8 else {
            return (u32::MAX, false);
        };
        if spec.is_raw_u8_sentinel(val) {
            if let Some(ovf) = soa.overflow()
                && let Some(exact_rank) = spec.lookup_unified_rank_from_overflow(&ovf, raw_id, dir)
            {
                return (exact_rank, false);
            }
            return (spec.lift_base_u8_to_unified_rank(val, dir), true);
        }
        (spec.lift_base_u8_to_unified_rank(val, dir), false)
    }

    #[inline]
    fn eval_cys_pct_rank(&self, key: FilterSortOrder, raw_id: u32) -> u32 {
        let dir = if key == FilterSortOrder::CysPctDesc {
            SortDirection::Desc
        } else {
            SortDirection::Asc
        };
        let Some(ref soa) = self.soa else {
            return u32::MAX;
        };
        let idx = raw_id as usize;
        if let Some(ovf) = soa.overflow()
            && soa.column(BiophysicsColumnId::CysCount).get(idx).copied() == Some(u8::MAX)
            && let Some(exact_cys) = ovf.lookup_cys(raw_id)
        {
            let seq_len = self.ctx.view.seq_lens().get(idx).copied().unwrap_or(0);
            let q = exact_residue_pct_q(exact_cys, seq_len);
            return u32::from(dir.to_u8_bucket(q));
        }
        soa.column(BiophysicsColumnId::CysPct)
            .get(idx)
            .map_or(u32::MAX, |&val| u32::from(dir.to_u8_bucket(val)))
    }
}

#[inline]
fn eval_non_biophys_u8_rank(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    soa: Option<&SoaBiophysView<'_>>,
    key: FilterSortOrder,
    raw_id: u32,
    cluster_cursor: &mut usize,
) -> u32 {
    let idx = raw_id as usize;
    let seq_lens = view.seq_lens();
    match key {
        FilterSortOrder::SeqIdAsc => raw_id,
        FilterSortOrder::SeqIdDesc => !raw_id,
        FilterSortOrder::SeqLenAsc => seq_lens.get(idx).map_or(u32::MAX, |&l| u32::from(l)),
        FilterSortOrder::SeqLenDesc => seq_lens.get(idx).map_or(u32::MAX, |&l| u32::from(!l)),
        FilterSortOrder::ProPctAsc | FilterSortOrder::ProPctDesc => {
            let dir = if key == FilterSortOrder::ProPctDesc {
                SortDirection::Desc
            } else {
                SortDirection::Asc
            };
            let Some(pro) =
                soa.and_then(|s| s.column(BiophysicsColumnId::ProCount).get(idx).copied())
            else {
                return u32::MAX;
            };
            let seq_len = seq_lens.get(idx).copied().unwrap_or(0);
            let q = if pro == u8::MAX
                && let Some(ovf) = soa.and_then(SoaBiophysView::overflow)
                && let Some(exact_pro) = ovf.lookup_pro(raw_id)
            {
                exact_residue_pct_q(exact_pro, seq_len)
            } else {
                member_pro_pct_q(pro, seq_len)
            };
            u32::from(dir.to_u8_bucket(q))
        }
        FilterSortOrder::PctIdAsc
        | FilterSortOrder::PctIdDesc
        | FilterSortOrder::CovDesc
        | FilterSortOrder::CovAsc
        | FilterSortOrder::ClusterSizeAsc
        | FilterSortOrder::ClusterSizeDesc
        | FilterSortOrder::CentroidLenAsc
        | FilterSortOrder::CentroidLenDesc
        | FilterSortOrder::MwAsc
        | FilterSortOrder::MwDesc => {
            eval_cluster_or_mw_sort_rank(view, stride_first_seq, soa, key, raw_id, cluster_cursor)
        }
        _ => u32::MAX,
    }
}

#[inline]
fn eval_cluster_or_mw_sort_rank(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    soa: Option<&SoaBiophysView<'_>>,
    key: FilterSortOrder,
    raw_id: u32,
    cluster_cursor: &mut usize,
) -> u32 {
    let idx = raw_id as usize;
    let seq_lens = view.seq_lens();
    let multi_end = view.header().multi_member_seq_end;
    match key {
        FilterSortOrder::PctIdAsc
        | FilterSortOrder::PctIdDesc
        | FilterSortOrder::CovDesc
        | FilterSortOrder::CovAsc => {
            let field = if matches!(key, FilterSortOrder::CovDesc | FilterSortOrder::CovAsc) {
                MemberSimilarityField::Coverage
            } else {
                MemberSimilarityField::PctId
            };
            let dir = if matches!(key, FilterSortOrder::PctIdAsc | FilterSortOrder::CovAsc) {
                SortDirection::Asc
            } else {
                SortDirection::Desc
            };
            let seq_dir = view.seq_dir();
            let member_col = field.member_column(&seq_dir);
            let val = eval_pct_id_or_cov_for_raw_id(
                view,
                stride_first_seq,
                member_col,
                multi_end,
                raw_id,
                cluster_cursor,
            )
            .unwrap_or(100);
            u32::from(dir.to_u8_bucket(val))
        }
        FilterSortOrder::ClusterSizeAsc | FilterSortOrder::ClusterSizeDesc => {
            let dir = if key == FilterSortOrder::ClusterSizeDesc {
                SortDirection::Desc
            } else {
                SortDirection::Asc
            };
            let mc = if u64::from(raw_id) < multi_end {
                resolve_multi_cluster_from(view, stride_first_seq, raw_id, cluster_cursor)
                    .map_or(1, |(_, m)| m.member_count)
            } else {
                1
            };
            dir.to_u32_primary(mc)
        }
        FilterSortOrder::CentroidLenAsc | FilterSortOrder::CentroidLenDesc => {
            let dir = if key == FilterSortOrder::CentroidLenDesc {
                SortDirection::Desc
            } else {
                SortDirection::Asc
            };
            let fallback_len = seq_lens.get(idx).copied().unwrap_or(0);
            let clen = if u64::from(raw_id) < multi_end {
                resolve_multi_cluster_from(view, stride_first_seq, raw_id, cluster_cursor)
                    .map_or(fallback_len, |(_, m)| m.centroid_len)
            } else {
                fallback_len
            };
            dir.to_u32_primary(u32::from(clen))
        }
        FilterSortOrder::MwAsc | FilterSortOrder::MwDesc => {
            let dir = if key == FilterSortOrder::MwDesc {
                SortDirection::Desc
            } else {
                SortDirection::Asc
            };
            let seq_len = seq_lens.get(idx).copied().unwrap_or(0);
            let multi_end_usize = usize::try_from(multi_end).unwrap_or(usize::MAX);
            let mass_q = soa
                .and_then(|s| {
                    if idx < multi_end_usize {
                        resolve_multi_cluster_from(view, stride_first_seq, raw_id, cluster_cursor)
                            .and_then(|(cid, _)| {
                                s.cluster_mean_res_mass_q().get(cid.get() as usize).copied()
                            })
                    } else {
                        s.singleton_mean_res_mass_col()
                            .get(idx - multi_end_usize)
                            .copied()
                    }
                })
                .unwrap_or(110);
            let ovf = soa.and_then(SoaBiophysView::overflow);
            let mw_da = eval_unified_mw_da(seq_len, mass_q, raw_id, ovf.as_ref());
            dir.to_u32_primary(mw_da)
        }
        _ => u32::MAX,
    }
}

struct MultiKeyCursors {
    cluster: [usize; MAX_SORT_CHAIN_KEYS],
    join: [usize; MAX_SORT_CHAIN_KEYS],
}

impl MultiKeyCursors {
    const fn new() -> Self {
        Self {
            cluster: [0usize; MAX_SORT_CHAIN_KEYS],
            join: [0usize; MAX_SORT_CHAIN_KEYS],
        }
    }
}

struct MultiKeyCollectorOutput {
    sorted: Vec<MultiSortCandidate>,
    prefix_len: usize,
    any_legacy_sentinel: bool,
}

fn eval_row_prefix_with_masking(
    env: &MultiKeyEvalEnv<'_>,
    keys: &[FilterSortOrder],
    prefix_len: usize,
    raw_id: u32,
    r0_and_sent: (u32, bool),
    cursors: &mut MultiKeyCursors,
) -> (MultiSortCandidate, bool) {
    let mut ranks = [0u32; MAX_SORT_CHAIN_KEYS];
    ranks[0] = r0_and_sent.0;
    if r0_and_sent.1 {
        return (MultiSortCandidate { ranks, raw_id }, true);
    }
    let mut hit_sentinel = false;
    for (i, &key) in keys[..prefix_len].iter().enumerate().skip(1) {
        let (r_i, sent_i) = env.eval_key_rank(
            key,
            raw_id,
            &mut cursors.cluster[i],
            Some(&mut cursors.join[i]),
        );
        ranks[i] = r_i;
        if sent_i {
            hit_sentinel = true;
            break;
        }
    }
    (MultiSortCandidate { ranks, raw_id }, hit_sentinel)
}

fn collect_multi_key_p3d_first(
    env: &MultiKeyEvalEnv<'_>,
    p3d_ctx: super::p3d_sort::P3dSortContext<'_>,
    p3d_ord0: P3dSortOrder,
    bitmap: &RoaringBitmap,
    keys: &[FilterSortOrder],
    prefix_len: usize,
    sel: &mut MultiKeyTopKSelector,
) -> bool {
    let seq_lens_len = env.ctx.view.seq_lens().len();
    let k = sel.k;
    let mut cursors = MultiKeyCursors::new();
    let mut any_legacy_sentinel = false;
    let mut qualifying_count = 0usize;
    let mut qualifying_bm = RoaringBitmap::new();

    for_each_qualifying_p3d_seq_rank(p3d_ctx, bitmap, p3d_ord0, &env.hinge_table, |raw_id, r0| {
        if (raw_id as usize) >= seq_lens_len {
            return;
        }
        if qualifying_count < k {
            qualifying_bm.insert(raw_id);
        }
        qualifying_count += 1;
        if r0 > sel.threshold.ranks[0] {
            return;
        }
        let (cand, hit_sent) =
            eval_row_prefix_with_masking(env, keys, prefix_len, raw_id, (r0, false), &mut cursors);
        if hit_sent {
            any_legacy_sentinel = true;
        }
        sel.push(cand);
    });
    if qualifying_count < k {
        cursors = MultiKeyCursors::new();
        for raw_id in bitmap {
            if (raw_id as usize) >= seq_lens_len {
                break;
            }
            if qualifying_bm.contains(raw_id) {
                continue;
            }
            let (cand, hit_sent) = eval_row_prefix_with_masking(
                env,
                keys,
                prefix_len,
                raw_id,
                (u32::MAX, false),
                &mut cursors,
            );
            if hit_sent {
                any_legacy_sentinel = true;
            }
            sel.push(cand);
        }
    }
    any_legacy_sentinel
}

fn collect_multi_key_selector(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    chain: FilterSortChain,
    k: usize,
) -> MultiKeyCollectorOutput {
    let soa = ctx.view.soa_biophys();
    let seq_lens_len = ctx.view.seq_lens().len();
    let keys = chain.as_slice();
    let prefix_len = multi_key_prefix_len(chain);
    let needs_hinge = keys[..prefix_len].contains(&FilterSortOrder::HingeRmsdDesc);
    let hinge_table = match (needs_hinge, ctx.p3d) {
        (true, Some(p3d_ctx)) => PrecomputedHingeRmsdTable::build_for_bitmap(p3d_ctx, bitmap),
        _ => PrecomputedHingeRmsdTable::EMPTY,
    };
    let env = MultiKeyEvalEnv {
        ctx,
        soa,
        hinge_table,
    };
    let has_legacy_capped = !env.has_overflow()
        && keys[..prefix_len]
            .iter()
            .any(|&key| OverflowSortSpec::from_filter_sort_order(key).is_some());
    let retain_ties = chain.requires_materialized_refinement() || has_legacy_capped;
    let extra_tie_cap = if has_legacy_capped {
        LEGACY_SENTINEL_REFINE_CAP
    } else {
        500
    };
    let mut sel = MultiKeyTopKSelector::with_capacity(k, retain_ties, extra_tie_cap);

    if let Some(p3d_ord0) = P3dSortOrder::from_filter_sort_order(keys[0])
        && let Some(p3d_ctx) = ctx.p3d
        && p3d_ctx.p3d_view.soa_3d().num_chains() > 0
    {
        let any_legacy_sentinel = collect_multi_key_p3d_first(
            &env, p3d_ctx, p3d_ord0, bitmap, keys, prefix_len, &mut sel,
        );
        return MultiKeyCollectorOutput {
            sorted: sel.into_sorted(),
            prefix_len,
            any_legacy_sentinel,
        };
    }

    let mut cursors = MultiKeyCursors::new();
    let mut any_legacy_sentinel = false;
    for raw_id in bitmap {
        if (raw_id as usize) >= seq_lens_len {
            break;
        }
        let r0_and_sent = env.eval_key_rank(
            keys[0],
            raw_id,
            &mut cursors.cluster[0],
            Some(&mut cursors.join[0]),
        );
        if r0_and_sent.0 > sel.threshold.ranks[0] {
            continue;
        }
        let (cand, hit_sent) =
            eval_row_prefix_with_masking(&env, keys, prefix_len, raw_id, r0_and_sent, &mut cursors);
        if hit_sent {
            any_legacy_sentinel = true;
        }
        sel.push(cand);
    }
    MultiKeyCollectorOutput {
        sorted: sel.into_sorted(),
        prefix_len,
        any_legacy_sentinel,
    }
}

/// Restores all non-sentinel secondary ranks `ranks[first_sat_idx + 1 .. prefix_len]` prior to
/// overwriting saturated keys with exact legacy-decoded unified `u32` ranks (`INV-DSL-MULTIKEY-OVERFLOW-4`).
pub(in crate::dsl::eval) fn restore_legacy_masked_secondary_ranks(
    ctx: SortIndexCtx<'_>,
    chain: FilterSortChain,
    prefix_len: usize,
    candidates: &mut [RankedMultiKeySeqId],
    first_sat_key_idx: &[Option<usize>],
) {
    let keys = chain.as_slice();
    let needs_hinge = keys[..prefix_len].contains(&FilterSortOrder::HingeRmsdDesc);
    let hinge_table = match (needs_hinge, ctx.p3d) {
        (true, Some(p3d_ctx)) => {
            let seq_ids: Vec<u32> = candidates.iter().map(|c| c.raw_seq_id).collect();
            PrecomputedHingeRmsdTable::build_for_seq_ids(p3d_ctx, &seq_ids)
        }
        _ => PrecomputedHingeRmsdTable::EMPTY,
    };
    let env = MultiKeyEvalEnv {
        ctx,
        soa: ctx.view.soa_biophys(),
        hinge_table,
    };
    for (cand, &sat_opt) in candidates.iter_mut().zip(first_sat_key_idx.iter()) {
        let Some(first_sat) = sat_opt else {
            continue;
        };
        for (j, &key) in keys[..prefix_len].iter().enumerate().skip(first_sat + 1) {
            let mut cluster_cursor = 0usize;
            let (rank_j, _) = env.eval_key_rank(key, cand.raw_seq_id, &mut cluster_cursor, None);
            cand.ranks[j] = rank_j;
        }
    }
}

/// Output of single-vault multi-key candidate band selection carrying full `RankedMultiKeySeqId`
/// ranks into Phase 2 (`INV-DSL-MULTIKEY-OVERFLOW-4`).
pub(in crate::dsl::eval) struct MultiKeyBandSelection {
    pub(in crate::dsl::eval) candidates: Vec<RankedMultiKeySeqId>,
    pub(in crate::dsl::eval) rel_start: usize,
    pub(in crate::dsl::eval) prefix_len: usize,
    pub(in crate::dsl::eval) needs_legacy_sentinel_hydration: bool,
}

/// Output of federated per-vault multi-key ranked page selection (`INV-FED-MULTIKEY-EXACT-6`).
pub(in crate::dsl::eval) struct MultiKeyRankedSelection {
    pub(in crate::dsl::eval) candidates: Vec<RankedMultiKeySeqId>,
    pub(in crate::dsl::eval) prefix_len: usize,
    pub(in crate::dsl::eval) needs_legacy_sentinel_hydration: bool,
}

pub(in crate::dsl::eval) fn select_multi_key_candidate_band(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    chain: FilterSortChain,
    slice: SortPageSlice,
) -> MultiKeyBandSelection {
    let prefix_len = multi_key_prefix_len(chain);
    if slice.k == 0 || slice.take_count == 0 || bitmap.is_empty() {
        return MultiKeyBandSelection {
            candidates: Vec::new(),
            rel_start: 0,
            prefix_len,
            needs_legacy_sentinel_hydration: false,
        };
    }
    let collected = collect_multi_key_selector(ctx, bitmap, chain, slice.k);
    let sorted = collected.sorted;
    let end = slice
        .offset
        .saturating_add(slice.take_count)
        .min(sorted.len());
    if slice.offset >= end {
        return MultiKeyBandSelection {
            candidates: Vec::new(),
            rel_start: 0,
            prefix_len: collected.prefix_len,
            needs_legacy_sentinel_hydration: false,
        };
    }
    if collected.any_legacy_sentinel {
        // Return the full retained candidate set so `DslEval` can hydrate legacy saturated ranks,
        // restore zero-masked secondary ranks, re-sort, and slice exact band bounds.
        return MultiKeyBandSelection {
            candidates: sorted
                .into_iter()
                .map(MultiSortCandidate::into_ranked)
                .collect(),
            rel_start: slice.offset,
            prefix_len: collected.prefix_len,
            needs_legacy_sentinel_hydration: true,
        };
    }
    if !chain.requires_materialized_refinement() {
        return MultiKeyBandSelection {
            candidates: sorted[slice.offset..end]
                .iter()
                .map(|c| c.into_ranked())
                .collect(),
            rel_start: 0,
            prefix_len: collected.prefix_len,
            needs_legacy_sentinel_hydration: false,
        };
    }
    let min_ranks = sorted[slice.offset].ranks;
    let max_ranks = sorted[end - 1].ranks;
    let band_start = sorted[..=slice.offset].partition_point(|c| c.ranks < min_ranks);
    let band_end = sorted.partition_point(|c| c.ranks <= max_ranks);
    let rel_start = slice.offset - band_start;
    let candidates = sorted[band_start..band_end]
        .iter()
        .map(|c| c.into_ranked())
        .collect();
    MultiKeyBandSelection {
        candidates,
        rel_start,
        prefix_len: collected.prefix_len,
        needs_legacy_sentinel_hydration: false,
    }
}

pub(in crate::dsl::eval) fn select_multi_key_sorted_multi_ranked_page(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    chain: FilterSortChain,
    slice: SortPageSlice,
) -> MultiKeyRankedSelection {
    let prefix_len = multi_key_prefix_len(chain);
    if slice.k == 0 || slice.take_count == 0 || bitmap.is_empty() {
        return MultiKeyRankedSelection {
            candidates: Vec::new(),
            prefix_len,
            needs_legacy_sentinel_hydration: false,
        };
    }
    let collected = collect_multi_key_selector(ctx, bitmap, chain, slice.k);
    let sorted = collected.sorted;
    let end = slice
        .offset
        .saturating_add(slice.take_count)
        .min(sorted.len());
    if slice.offset >= end {
        return MultiKeyRankedSelection {
            candidates: Vec::new(),
            prefix_len: collected.prefix_len,
            needs_legacy_sentinel_hydration: false,
        };
    }
    if collected.any_legacy_sentinel {
        return MultiKeyRankedSelection {
            candidates: sorted
                .into_iter()
                .map(MultiSortCandidate::into_ranked)
                .collect(),
            prefix_len: collected.prefix_len,
            needs_legacy_sentinel_hydration: true,
        };
    }
    let band_end = if chain.requires_materialized_refinement() {
        let max_ranks = sorted[end - 1].ranks;
        sorted.partition_point(|c| c.ranks <= max_ranks)
    } else {
        end
    };
    let candidates = sorted[slice.offset..band_end]
        .iter()
        .map(|c| c.into_ranked())
        .collect();
    MultiKeyRankedSelection {
        candidates,
        prefix_len: collected.prefix_len,
        needs_legacy_sentinel_hydration: false,
    }
}
