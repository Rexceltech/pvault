//! Multi-column lexicographic top-$K$ tie-band selection (`FilterSortChain`).

use pvault_core::biophysics::{SoaBiophysView, member_mw_deca_da, member_pro_pct_q};
use pvault_core::sort::RankedSeqId;
use pvault_core::types::BiophysicsColumnId;
use pvault_storage::format::PinnedIndexView;
use roaring::RoaringBitmap;

use super::cluster_rank::{
    MemberSimilarityField, eval_pct_id_or_cov_for_raw_id, resolve_multi_cluster_from,
};
use super::planar_u8::TopologyField;
use super::{SortDirection, SortIndexCtx, SortPageSlice, biophys_column_for_sort};
use crate::dsl::ast::{FilterSortChain, FilterSortOrder, MAX_SORT_CHAIN_KEYS};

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
    fn with_capacity(k: usize, retain_ties: bool) -> Self {
        let max_retained = if retain_ties {
            k.saturating_add(500).max(512)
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
            buf: Vec::with_capacity(cap),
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

#[inline]
fn eval_single_sort_rank(
    view: &PinnedIndexView<'_>,
    stride_first_seq: &[u32],
    soa: Option<&SoaBiophysView<'_>>,
    key: FilterSortOrder,
    raw_id: u32,
    cluster_cursor: &mut usize,
) -> u32 {
    let idx = raw_id as usize;
    if let Some((col_id, dir)) = biophys_column_for_sort(key) {
        let Some(val) = soa.and_then(|s| s.column(col_id).get(idx).copied()) else {
            return u32::MAX;
        };
        return u32::from(dir.to_u8_bucket(val));
    }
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
            let seq_len = seq_lens.get(idx).copied().unwrap_or(1);
            let q = member_pro_pct_q(pro, seq_len);
            u32::from(dir.to_u8_bucket(q))
        }
        FilterSortOrder::TmHelicesAsc
        | FilterSortOrder::TmHelicesDesc
        | FilterSortOrder::CoiledCoilsAsc
        | FilterSortOrder::CoiledCoilsDesc => {
            let field = if matches!(
                key,
                FilterSortOrder::CoiledCoilsAsc | FilterSortOrder::CoiledCoilsDesc
            ) {
                TopologyField::CoiledCoils
            } else {
                TopologyField::TransmembraneHelices
            };
            let dir = if matches!(
                key,
                FilterSortOrder::TmHelicesDesc | FilterSortOrder::CoiledCoilsDesc
            ) {
                SortDirection::Desc
            } else {
                SortDirection::Asc
            };
            let Some(q) =
                soa.and_then(|s| s.column(BiophysicsColumnId::Topology).get(idx).copied())
            else {
                return u32::MAX;
            };
            u32::from(dir.to_u8_bucket(field.unpack(q)))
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
            let mw = member_mw_deca_da(seq_len, mass_q);
            dir.to_u16_primary(mw)
        }
        _ => u32::MAX,
    }
}

fn collect_multi_key_selector(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    chain: FilterSortChain,
    k: usize,
) -> Vec<MultiSortCandidate> {
    let view = ctx.view;
    let soa = view.soa_biophys();
    let seq_lens_len = view.seq_lens().len();
    let keys = chain.as_slice();
    let retain_ties = chain.requires_materialized_refinement();
    let prefix_len = keys
        .iter()
        .position(|k_ord| k_ord.requires_materialized_refinement())
        .map_or(keys.len(), |idx| idx + 1);
    let mut sel = MultiKeyTopKSelector::with_capacity(k, retain_ties);
    let mut cursors = [0usize; MAX_SORT_CHAIN_KEYS];

    for raw_id in bitmap {
        if (raw_id as usize) >= seq_lens_len {
            break;
        }
        let r0 = eval_single_sort_rank(
            view,
            ctx.stride_first_seq,
            soa.as_ref(),
            keys[0],
            raw_id,
            &mut cursors[0],
        );
        if r0 > sel.threshold.ranks[0] {
            continue;
        }
        let mut ranks = [0u32; MAX_SORT_CHAIN_KEYS];
        ranks[0] = r0;
        for (i, &key) in keys[..prefix_len].iter().enumerate().skip(1) {
            ranks[i] = eval_single_sort_rank(
                view,
                ctx.stride_first_seq,
                soa.as_ref(),
                key,
                raw_id,
                &mut cursors[i],
            );
        }
        sel.push(MultiSortCandidate { ranks, raw_id });
    }
    sel.into_sorted()
}

pub(in crate::dsl::eval) fn select_multi_key_candidate_band(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    chain: FilterSortChain,
    slice: SortPageSlice,
) -> (Vec<u32>, usize) {
    if slice.k == 0 || slice.take_count == 0 || bitmap.is_empty() {
        return (Vec::new(), 0);
    }
    let sorted = collect_multi_key_selector(ctx, bitmap, chain, slice.k);
    let end = slice
        .offset
        .saturating_add(slice.take_count)
        .min(sorted.len());
    if slice.offset >= end {
        return (Vec::new(), 0);
    }
    if !chain.requires_post_selection_refinement() {
        return (
            sorted[slice.offset..end].iter().map(|c| c.raw_id).collect(),
            0,
        );
    }
    let min_ranks = sorted[slice.offset].ranks;
    let max_ranks = sorted[end - 1].ranks;
    let band_start = sorted[..=slice.offset].partition_point(|c| c.ranks < min_ranks);
    let band_end = sorted.partition_point(|c| c.ranks <= max_ranks);
    let rel_start = slice.offset - band_start;
    let band_ids = sorted[band_start..band_end]
        .iter()
        .map(|c| c.raw_id)
        .collect();
    (band_ids, rel_start)
}

pub(in crate::dsl::eval) fn select_multi_key_sorted_ranked_page(
    ctx: SortIndexCtx<'_>,
    bitmap: &RoaringBitmap,
    chain: FilterSortChain,
    slice: SortPageSlice,
) -> Vec<RankedSeqId> {
    if slice.k == 0 || slice.take_count == 0 || bitmap.is_empty() {
        return Vec::new();
    }
    let sorted = collect_multi_key_selector(ctx, bitmap, chain, slice.k);
    let end = slice
        .offset
        .saturating_add(slice.take_count)
        .min(sorted.len());
    if slice.offset >= end {
        return Vec::new();
    }
    let band_end = if chain.requires_post_selection_refinement() {
        let max_ranks = sorted[end - 1].ranks;
        sorted.partition_point(|c| c.ranks <= max_ranks)
    } else {
        end
    };
    sorted[slice.offset..band_end]
        .iter()
        .map(|c| RankedSeqId {
            primary_rank: c.ranks[0],
            raw_seq_id: c.raw_id,
        })
        .collect()
}
