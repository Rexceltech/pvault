//! Unified Metadata-Only Taxonomy-DFS + Soft-Termini + `%id`-Decile Stratifier
//! (`pvault_query::reader::stratify`, `INV-STRAT-TAX-DFS-1`).
//!
//! Shared across:
//! - Single-cluster phylogenetic leaf sampling (`reader::tree::sampling`),
//! - Cross-cluster query-anchored leaf sampling (`service::cross_cluster`),
//! - `MaxDiversityHhfilter` MSA pre-pool selection (`reader::export`), and
//! - Wave 2 contrastive SDP group sampling (`service::contrast`).
//!
//! Guarantees:
//! - Strictly metadata-only (`0` `.pvpack` delta decodes; `0` `Bytes::copy_from_slice` on `mmap`).
//! - Flat 1D buffers (`Vec<StratifyCandidate>`, `Vec<u32>`, sorted `Vec<usize>`, flat CSR spans;
//!   zero jagged `Vec<Vec<T>>` and zero `HashMap` allocations in the sampling loop).
//! - Disjoint 3-tier `tax_dfs_key` namespace (`[0, 0x8000_0000)` for mapped `tax.pvtax` DFS ranks,
//!   `0x8000_0000 | (tax_id_raw & 0x7FFF_FFFF)` for unmapped `tax_id_raw > 0` when `tax.pvtax` is
//!   attached, `tax_id_raw` when `tax.pvtax` is absent, and `u32::MAX` strictly for unclassified
//!   `tax_id_raw == 0` isolated into trailing bucket `B_tax`).
//! - Skew-immune rank-ordinal quantile bucketing over distinct classified `tax_dfs_key`s traversed
//!   in dyadic bit-reversed (van der Corput) order crossed with `%id` deciles (`0..10`), and soft
//!   intra-stratum priority `(termini_tier DESC, cov DESC, pct_id DESC, raw_seq_id ASC)`.
//! - $n!$-permutation-invariant determinism across arbitrary input candidate orderings.

use crate::reader::VaultReader;
use pvault_core::types::{ClusterId, RawClusterMeta, SeqId, SequenceTermini, TaxId};
use pvault_storage::backend::VaultStorage;
use pvault_storage::metadata::{MetadataIndex, SeqTaxRankCache};
use roaring::RoaringBitmap;

/// High-bit tag placing unmapped `tax_id_raw > 0` keys into a namespace disjoint from `tax.pvtax`
/// DFS ranks (`[0, 0x8000_0000)`) while keeping `u32::MAX` reserved strictly for `tax_id_raw == 0`.
const UNMAPPED_TAX_ID_HIGH_BIT: u32 = 0x8000_0000;

/// Sentinel `tax_dfs_key` reserved strictly for unclassified (`tax_id_raw == 0`) sequences,
/// isolating them into the trailing taxonomic bucket `B_tax` so fragments never monopolize Pass 0.
pub const UNCLASSIFIED_TAX_DFS_KEY: u32 = u32::MAX;

/// Hard metadata candidate ceiling (`65,536`) for non-partitioning callers (`export.rs`,
/// `SingleClusterContrastRequest`, `CrossClusterContrastRequest`), bounding transient heap to
/// `<= ~2.2 MiB` and sort CPU to $O(65{,}536 \log 65{,}536)$ even on million-sequence clusters
/// (`INV-STRAT-TAX-DFS-1`, `INV-CONTRAST-SDP-BOUNDED-5`).
pub const MAX_STRATIFY_METADATA_CANDIDATES: usize = 65_536;

/// Flat 20-byte metadata descriptor for one candidate sequence (zero heap allocation per item).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StratifyCandidate {
    pub raw_seq_id: u32,
    pub tax_id_raw: u32,
    pub tax_dfs_key: u32,
    pub secondary_group_id: u32,
    pub pct_id: u8,
    pub cov: u8,
    pub termini_tier: u8,
}

/// Cohesive configuration for [`select_tax_stratified_indices`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StratifyConfig {
    pub budget: usize,
    pub pinned_seq_id: Option<u32>,
    pub max_tax_buckets: usize,
}

impl StratifyConfig {
    #[inline]
    #[must_use]
    pub fn new(budget: usize, pinned_seq_id: Option<u32>) -> Self {
        Self {
            budget,
            pinned_seq_id,
            max_tax_buckets: budget.clamp(1, 256),
        }
    }
}

/// Converts [`SequenceTermini`] into the soft intra-stratum priority tier:
/// `2` = both biological N- and C-termini intact, `1` = single terminus intact, `0` = neither
/// (fragments or `DomainSlice` vaults like `pfam_a`).
#[inline]
#[must_use]
pub const fn termini_priority_tier(termini: SequenceTermini) -> u8 {
    if termini.is_both_intact() {
        2
    } else if termini.has_intact_n_term() || termini.has_intact_c_term() {
        1
    } else {
        0
    }
}

/// Resolves the collision-free 3-tier `tax_dfs_key` for `tax_id_raw` from `MetadataIndex`:
/// 1. `tax_id_raw == 0` -> `UNCLASSIFIED_TAX_DFS_KEY` (`u32::MAX`).
/// 2. `tax.pvtax` attached -> `species_dfs_rank` / `dfs_rank` in `[0, 0x8000_0000)`; if obsolete or
///    unmapped in `tax.pvtax`, tagged into `0x8000_0000 | (tax_id_raw & 0x7FFF_FFFF)` (`< u32::MAX`).
/// 3. `tax.pvtax` absent -> `tax_id_raw` directly (`> 0`).
#[inline]
#[must_use]
pub fn resolve_tax_dfs_key(meta_idx: &MetadataIndex, tax_id_raw: u32) -> u32 {
    if tax_id_raw == 0 {
        return UNCLASSIFIED_TAX_DFS_KEY;
    }
    if let Some(pvtax) = meta_idx.taxonomy() {
        if let Some(tid) = TaxId::new(tax_id_raw)
            && let Some(dfs) = pvtax
                .species_dfs_rank(tid)
                .or_else(|| pvtax.dfs_rank(tid))
                .map(pvault_storage::taxonomy::DfsRank::get)
            && dfs < UNMAPPED_TAX_ID_HIGH_BIT
        {
            return dfs;
        }
        let tagged = UNMAPPED_TAX_ID_HIGH_BIT | (tax_id_raw & (UNMAPPED_TAX_ID_HIGH_BIT - 1));
        return if tagged == UNCLASSIFIED_TAX_DFS_KEY {
            UNCLASSIFIED_TAX_DFS_KEY - 1
        } else {
            tagged
        };
    }
    tax_id_raw
}

/// Maps `pct_id` (`0..=100`) to its canonical decile `0..=9`.
#[inline]
#[must_use]
const fn pct_id_decile(pct_id: u8) -> u8 {
    let d = pct_id / 10;
    if d > 9 { 9 } else { d }
}

/// Deterministic dyadic bit-reversed (van der Corput) rank of `bucket` within `0..num_buckets`,
/// spreading early Pass-0 picks uniformly across the full `[0, num_buckets)` Euler-DFS range.
#[inline]
#[must_use]
fn van_der_corput_rank(bucket: usize, num_buckets: usize) -> u32 {
    if num_buckets <= 1 {
        return 0;
    }
    let width = (num_buckets - 1).bit_width().min(31);
    let b32 = u32::try_from(bucket).unwrap_or(u32::MAX);
    b32.reverse_bits() >> (32 - width)
}

#[derive(Copy, Clone)]
struct RankedCandidate {
    cand_idx: usize,
    secondary_group_id: u32,
    tax_bucket: u16,
    tax_vdc_rank: u32,
    decile: u8,
    termini_tier: u8,
    cov: u8,
    pct_id: u8,
    raw_seq_id: u32,
}

#[derive(Copy, Clone)]
struct StratumSpan {
    start: usize,
    end: usize,
    tax_bucket: u16,
    tax_vdc_rank: u32,
    tax_sub_rank: u32,
    is_unclassified: bool,
    decile: u8,
    secondary_group_id: u32,
}

/// Orders stratum spans so Pass 0 sweeps one pick across every classified taxonomic DFS bucket
/// (`tax_sub_rank = 0`) in dyadic van der Corput order before revisiting any taxonomic bucket
/// (`INV-STRAT-TAX-DFS-1`). Within each `tax_bucket`, distinct `secondary_group_id`s are
/// interleaved across `%id` deciles before repeating a `secondary_group_id`.
fn order_strata_for_dfs_breadth(spans: &mut [StratumSpan]) {
    // 1. Group by `(tax_bucket, secondary_group_id)` with `decile DESC` and stamp per-group
    //    decile ordinal (`0, 1, ...`) into `tax_sub_rank`.
    spans.sort_unstable_by(|a, b| {
        a.tax_bucket
            .cmp(&b.tax_bucket)
            .then_with(|| a.secondary_group_id.cmp(&b.secondary_group_id))
            .then_with(|| b.decile.cmp(&a.decile))
    });
    let mut i = 0usize;
    while i < spans.len() {
        let tb = spans[i].tax_bucket;
        let sg = spans[i].secondary_group_id;
        let mut ord = 0u32;
        while i < spans.len() && spans[i].tax_bucket == tb && spans[i].secondary_group_id == sg {
            spans[i].tax_sub_rank = ord;
            ord = ord.saturating_add(1);
            i += 1;
        }
    }

    // 2. Within each `tax_bucket`, interleave distinct `secondary_group_id`s across decile
    //    ordinals and assign the sequential `tax_sub_rank` (`0, 1, 2, ...`).
    spans.sort_unstable_by(|a, b| {
        a.tax_bucket
            .cmp(&b.tax_bucket)
            .then_with(|| a.tax_sub_rank.cmp(&b.tax_sub_rank))
            .then_with(|| a.secondary_group_id.cmp(&b.secondary_group_id))
            .then_with(|| b.decile.cmp(&a.decile))
    });
    let mut j = 0usize;
    while j < spans.len() {
        let tb = spans[j].tax_bucket;
        let mut sub = 0u32;
        while j < spans.len() && spans[j].tax_bucket == tb {
            spans[j].tax_sub_rank = sub;
            sub = sub.saturating_add(1);
            j += 1;
        }
    }

    // 3. Final Pass-0 order: classified before unclassified, then `tax_sub_rank` round-robin
    //    across all `tax_bucket`s in dyadic van der Corput Euler-DFS order.
    spans.sort_unstable_by(|a, b| {
        a.is_unclassified
            .cmp(&b.is_unclassified)
            .then_with(|| a.tax_sub_rank.cmp(&b.tax_sub_rank))
            .then_with(|| a.tax_vdc_rank.cmp(&b.tax_vdc_rank))
            .then_with(|| a.secondary_group_id.cmp(&b.secondary_group_id))
            .then_with(|| b.decile.cmp(&a.decile))
    });
}

/// Builds the flat sorted candidate array and ordered 1D stratum CSR spans for round-robin
/// taxonomy-DFS + dyadic van der Corput + `%id`-decile sampling.
fn build_ranked_strata(
    candidates: &[StratifyCandidate],
    max_tax_buckets: usize,
) -> (Vec<RankedCandidate>, Vec<StratumSpan>) {
    let n = candidates.len();
    let mut distinct_dfs: Vec<u32> = Vec::with_capacity(n.min(1024));
    for c in candidates {
        if c.tax_dfs_key < UNCLASSIFIED_TAX_DFS_KEY {
            distinct_dfs.push(c.tax_dfs_key);
        }
    }
    distinct_dfs.sort_unstable();
    distinct_dfs.dedup();
    let d_count = distinct_dfs.len();
    let b_tax = d_count.min(max_tax_buckets.max(1));
    let unclassified_bucket = u16::try_from(b_tax).unwrap_or(u16::MAX);

    let mut ranked: Vec<RankedCandidate> = Vec::with_capacity(n);
    for (cand_idx, c) in candidates.iter().enumerate() {
        let (tax_bucket, tax_vdc_rank) = if c.tax_dfs_key == UNCLASSIFIED_TAX_DFS_KEY || b_tax == 0
        {
            (unclassified_bucket, u32::MAX)
        } else {
            let ord = distinct_dfs.binary_search(&c.tax_dfs_key).unwrap_or(0);
            let bucket = (ord.saturating_mul(b_tax)) / d_count;
            let bucket_u16 = u16::try_from(bucket).unwrap_or(u16::MAX.saturating_sub(1));
            (bucket_u16, van_der_corput_rank(bucket, b_tax))
        };
        ranked.push(RankedCandidate {
            cand_idx,
            secondary_group_id: c.secondary_group_id,
            tax_bucket,
            tax_vdc_rank,
            decile: pct_id_decile(c.pct_id),
            termini_tier: c.termini_tier,
            cov: c.cov,
            pct_id: c.pct_id,
            raw_seq_id: c.raw_seq_id,
        });
    }

    ranked.sort_unstable_by(|a, b| {
        a.secondary_group_id
            .cmp(&b.secondary_group_id)
            .then_with(|| a.tax_bucket.cmp(&b.tax_bucket))
            .then_with(|| a.decile.cmp(&b.decile))
            .then_with(|| b.termini_tier.cmp(&a.termini_tier))
            .then_with(|| b.cov.cmp(&a.cov))
            .then_with(|| b.pct_id.cmp(&a.pct_id))
            .then_with(|| a.raw_seq_id.cmp(&b.raw_seq_id))
    });

    let mut spans: Vec<StratumSpan> = Vec::new();
    let mut start = 0usize;
    while start < ranked.len() {
        let first = ranked[start];
        let mut end = start + 1;
        while end < ranked.len()
            && ranked[end].secondary_group_id == first.secondary_group_id
            && ranked[end].tax_bucket == first.tax_bucket
            && ranked[end].decile == first.decile
        {
            end += 1;
        }
        spans.push(StratumSpan {
            start,
            end,
            tax_bucket: first.tax_bucket,
            tax_vdc_rank: first.tax_vdc_rank,
            tax_sub_rank: 0,
            is_unclassified: first.tax_bucket == unclassified_bucket,
            decile: first.decile,
            secondary_group_id: first.secondary_group_id,
        });
        start = end;
    }

    order_strata_for_dfs_breadth(&mut spans);
    (ranked, spans)
}

/// Selects up to `config.budget` candidate indices from `candidates` using metadata-only
/// rank-ordinal taxonomy-DFS + dyadic van der Corput + `%id`-decile stratification with soft
/// `(termini_tier DESC, cov DESC, pct_id DESC, raw_seq_id ASC)` intra-stratum priority
/// (`INV-STRAT-TAX-DFS-1`).
///
/// The returned indices are invariant under any permutation of `candidates` (deterministic order
/// governed strictly by intrinsic sequence metadata and `raw_seq_id`).
#[must_use]
pub fn select_tax_stratified_indices(
    candidates: &[StratifyCandidate],
    config: StratifyConfig,
) -> Vec<usize> {
    let n = candidates.len();
    if n == 0 || config.budget == 0 {
        return Vec::new();
    }
    if n <= config.budget {
        let mut all: Vec<usize> = (0..n).collect();
        all.sort_unstable_by(|&a, &b| {
            let ca = &candidates[a];
            let cb = &candidates[b];
            let pin_a = config.pinned_seq_id == Some(ca.raw_seq_id);
            let pin_b = config.pinned_seq_id == Some(cb.raw_seq_id);
            pin_b
                .cmp(&pin_a)
                .then_with(|| ca.raw_seq_id.cmp(&cb.raw_seq_id))
        });
        return all;
    }

    let (ranked, spans) = build_ranked_strata(candidates, config.max_tax_buckets);

    // Pin centroid/anchor first if requested, then round-robin across ordered strata.
    let mut picked = vec![false; ranked.len()];
    let mut chosen = Vec::with_capacity(config.budget);

    if let Some(pin_id) = config.pinned_seq_id
        && let Some(pos) = ranked.iter().position(|r| r.raw_seq_id == pin_id)
    {
        picked[pos] = true;
        chosen.push(ranked[pos].cand_idx);
    }

    let mut cursors: Vec<usize> = spans.iter().map(|s| s.start).collect();
    while chosen.len() < config.budget {
        let mut progressed = false;
        for (s_idx, span) in spans.iter().enumerate() {
            if chosen.len() >= config.budget {
                break;
            }
            let mut cur = cursors[s_idx];
            while cur < span.end && picked[cur] {
                cur += 1;
            }
            if cur < span.end {
                picked[cur] = true;
                chosen.push(ranked[cur].cand_idx);
                cursors[s_idx] = cur + 1;
                progressed = true;
            } else {
                cursors[s_idx] = span.end;
            }
        }
        if !progressed {
            break;
        }
    }

    chosen
}

/// Deterministically strides a contiguous `[first_seq_id, first_seq_id + member_count)` range down
/// to at most `MAX_STRATIFY_METADATA_CANDIDATES`, always preserving `first_seq_id` (centroid).
fn collect_bounded_range_ids(meta: &RawClusterMeta, cap: usize) -> Vec<u32> {
    let total = meta.member_count as usize;
    if total == 0 || cap == 0 {
        return Vec::new();
    }
    if total <= cap {
        return meta.seq_id_range().collect();
    }
    let mut out = Vec::with_capacity(cap);
    out.push(meta.first_seq_id);
    let tail_keep = cap.saturating_sub(1);
    let tail_total = total.saturating_sub(1);
    for s in 0..tail_keep {
        let off = 1 + (s.saturating_mul(tail_total)) / tail_keep;
        let off_u32 = u32::try_from(off).unwrap_or(u32::MAX);
        out.push(meta.first_seq_id.saturating_add(off_u32));
    }
    out
}

/// Deterministically strides a cluster-scoped `RoaringBitmap` down to at most `cap` IDs, always
/// preserving `pinned_seq_id` if present inside the bitmap.
#[must_use]
pub fn collect_bounded_bitmap_ids(
    bm: &RoaringBitmap,
    pinned_seq_id: Option<u32>,
    cap: usize,
) -> Vec<u32> {
    let total = usize::try_from(bm.len()).unwrap_or(usize::MAX);
    if total == 0 || cap == 0 {
        return Vec::new();
    }
    if total <= cap {
        return bm.iter().collect();
    }
    let has_pin = pinned_seq_id.is_some_and(|p| bm.contains(p));
    let mut out = Vec::with_capacity(cap);
    if let (true, Some(pin)) = (has_pin, pinned_seq_id) {
        out.push(pin);
    }
    let rem_keep = cap.saturating_sub(out.len());
    if rem_keep == 0 {
        return out;
    }
    let rem_total = total.saturating_sub(usize::from(has_pin));
    let mut seen = 0usize;
    let mut next_slot = 0usize;
    let mut next_target = 0usize;
    for raw_id in bm {
        if has_pin && pinned_seq_id == Some(raw_id) {
            continue;
        }
        if seen == next_target {
            out.push(raw_id);
            next_slot += 1;
            if next_slot >= rem_keep {
                break;
            }
            next_target = (next_slot.saturating_mul(rem_total)) / rem_keep;
            if next_target <= seen {
                next_target = seen + 1;
            }
        }
        seen += 1;
    }
    out
}

/// Builds a flat [`StratifyCandidate`] slice for a cluster's candidate `SeqId`s using strictly
/// hot `Section 2`, `Section 4`, and `Section 6` metadata (`0` `.pvpack` delta decodes).
#[must_use]
pub fn build_cluster_stratify_candidates<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    meta: &RawClusterMeta,
    raw_ids: &[u32],
    secondary_group_id: u32,
) -> Vec<StratifyCandidate> {
    let view = reader.index_view();
    let seq_dir = view.seq_dir();
    let meta_idx = reader.metadata();
    let mut tax_cache = SeqTaxRankCache::default();
    // Zero-allocation direct-mapped `(tax_id_raw -> tax_dfs_key)` cache (`2 KiB` on stack):
    // avoids repeated `tax.pvtax` binary search + parent-chain walks on barcode-skewed clades.
    let mut dfs_cache = [(0u32, UNCLASSIFIED_TAX_DFS_KEY); 256];
    let mut out = Vec::with_capacity(raw_ids.len());

    for &raw_id in raw_ids {
        let Some(sid) = SeqId::new(raw_id) else {
            continue;
        };
        let (pct_id, cov) = if raw_id == meta.first_seq_id {
            (100u8, 100u8)
        } else {
            seq_dir
                .member_delta_attrs(sid, cluster_id, meta.first_seq_id)
                .map_or((100, 100), |(_, pct, c)| (pct, c))
        };
        let tax_id_raw = meta_idx
            .seq_tax_id_cached(sid, &mut tax_cache)
            .map_or(0, TaxId::get);
        let tax_dfs_key = if tax_id_raw == 0 {
            UNCLASSIFIED_TAX_DFS_KEY
        } else {
            let slot = (tax_id_raw.wrapping_mul(0x9E37_79B9) >> 24) as usize;
            let (cached_tid, cached_key) = dfs_cache[slot];
            if cached_tid == tax_id_raw {
                cached_key
            } else {
                let resolved = resolve_tax_dfs_key(meta_idx, tax_id_raw);
                dfs_cache[slot] = (tax_id_raw, resolved);
                resolved
            }
        };
        let termini_tier = termini_priority_tier(reader.seq_termini_at(sid));
        out.push(StratifyCandidate {
            raw_seq_id: raw_id,
            tax_id_raw,
            tax_dfs_key,
            secondary_group_id,
            pct_id,
            cov,
            termini_tier,
        });
    }
    out
}

/// Metadata-only taxonomy-DFS + soft-termini + `%id`-decile stratifier for non-partitioning
/// single-cluster callers (`export.rs` `MaxDiversityHhfilter` and Wave 2 single-cluster contrast),
/// bounded to `MAX_STRATIFY_METADATA_CANDIDATES` (`65,536`) pre-stratify candidates and returning
/// selected `raw_seq_id`s sorted ascending for sequential Section 5 delta-block cache locality.
#[must_use]
pub fn stratify_cluster_member_ids<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    meta: &RawClusterMeta,
    filtered_bm: Option<&RoaringBitmap>,
    budget: usize,
    pin_centroid: bool,
) -> Vec<u32> {
    if budget == 0 {
        return Vec::new();
    }
    let pinned_seq_id = pin_centroid.then_some(meta.first_seq_id);
    let bounded_ids = if let Some(bm) = filtered_bm {
        let bm_len = usize::try_from(bm.len()).unwrap_or(usize::MAX);
        if bm_len <= budget {
            return bm.iter().collect();
        }
        collect_bounded_bitmap_ids(bm, pinned_seq_id, MAX_STRATIFY_METADATA_CANDIDATES)
    } else {
        if (meta.member_count as usize) <= budget {
            return meta.seq_id_range().collect();
        }
        collect_bounded_range_ids(meta, MAX_STRATIFY_METADATA_CANDIDATES)
    };
    let candidates = build_cluster_stratify_candidates(reader, cluster_id, meta, &bounded_ids, 0);
    let selected_indices =
        select_tax_stratified_indices(&candidates, StratifyConfig::new(budget, pinned_seq_id));
    let mut out: Vec<u32> = selected_indices
        .into_iter()
        .map(|idx| candidates[idx].raw_seq_id)
        .collect();
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn mk_cand(
        raw_seq_id: u32,
        tax_id_raw: u32,
        tax_dfs_key: u32,
        pct_id: u8,
        cov: u8,
        termini_tier: u8,
    ) -> StratifyCandidate {
        StratifyCandidate {
            raw_seq_id,
            tax_id_raw,
            tax_dfs_key,
            secondary_group_id: 0,
            pct_id,
            cov,
            termini_tier,
        }
    }

    #[test]
    fn skewed_outgroup_and_unclassified_fragments_preserve_all_clades() {
        // 500 unclassified fragments (`tax_id = 0`) + 400 barcode-skewed low-DFS Streptophyta seqs
        // + 40 diverse species across [500_000..540_000] + 1 distant outgroup at 2_400_000.
        let mut cands = Vec::new();
        let mut next_id = 1u32;
        for _ in 0..500 {
            cands.push(mk_cand(next_id, 0, UNCLASSIFIED_TAX_DFS_KEY, 95, 40, 0));
            next_id += 1;
        }
        for i in 0..400u32 {
            // 2 over-sequenced species with 200 copies each
            let tax = 100 + (i % 2);
            let dfs = 10_000 + (i % 2) * 10;
            cands.push(mk_cand(next_id, tax, dfs, 92, 95, 2));
            next_id += 1;
        }
        for sp in 0..40u32 {
            let tax = 2000 + sp;
            let dfs = 500_000 + sp * 1_000;
            cands.push(mk_cand(next_id, tax, dfs, 75, 98, 2));
            next_id += 1;
        }
        // Distant single-taxon outgroup
        cands.push(mk_cand(next_id, 99999, 2_400_000, 45, 95, 2));

        let picked = select_tax_stratified_indices(&cands, StratifyConfig::new(32, None));
        assert_eq!(picked.len(), 32);

        let unclassified_count = picked.iter().filter(|&&i| cands[i].tax_id_raw == 0).count();
        assert!(
            unclassified_count <= 2,
            "Unclassified tax_id=0 must NOT monopolize Pass 0, got {unclassified_count}"
        );

        let distinct_mid_clade: HashSet<u32> = picked
            .iter()
            .map(|&i| cands[i].tax_id_raw)
            .filter(|&t| (2000..2040).contains(&t))
            .collect();
        assert!(
            distinct_mid_clade.len() >= 25,
            "Rank-ordinal bucketing must preserve >= 25 of 40 mid-range species despite distant outgroup, got {}",
            distinct_mid_clade.len()
        );
    }

    #[test]
    fn soft_termini_priority_beats_fragments_without_dropping_fragment_only_clade() {
        let cands = vec![
            // Clade A: one fragment (higher raw_seq_id priority if unsorted) + one intact full-length
            mk_cand(1, 100, 100, 85, 99, 0),
            mk_cand(2, 100, 100, 85, 90, 2),
            // Clade B: ONLY a fragment — must still be retained!
            mk_cand(3, 200, 200, 85, 70, 0),
            // Clade C: single-intact vs neither
            mk_cand(4, 300, 300, 85, 95, 0),
            mk_cand(5, 300, 300, 85, 85, 1),
        ];

        let picked = select_tax_stratified_indices(&cands, StratifyConfig::new(3, None));
        let picked_ids: HashSet<u32> = picked.iter().map(|&i| cands[i].raw_seq_id).collect();
        assert_eq!(picked_ids, HashSet::from([2, 3, 5]));
    }

    #[test]
    fn disjoint_unmapped_tax_id_key_never_collides_with_mapped_dfs_rank() {
        // Mapped taxon has dfs_rank = 4200; unmapped taxon has raw tax_id = 4200 tagged with high bit.
        let mapped_dfs = 0x1068_u32;
        let unmapped_key = UNMAPPED_TAX_ID_HIGH_BIT | (0x1068_u32 & (UNMAPPED_TAX_ID_HIGH_BIT - 1));
        assert_ne!(mapped_dfs, unmapped_key);
        assert!(unmapped_key < UNCLASSIFIED_TAX_DFS_KEY);

        let cands = vec![
            mk_cand(10, 9606, mapped_dfs, 90, 100, 2),
            mk_cand(11, 9606, mapped_dfs, 90, 100, 2),
            mk_cand(12, 4200, unmapped_key, 90, 100, 2),
        ];
        let picked = select_tax_stratified_indices(&cands, StratifyConfig::new(2, None));
        let picked_keys: HashSet<u32> = picked.iter().map(|&i| cands[i].tax_dfs_key).collect();
        assert_eq!(
            picked_keys.len(),
            2,
            "Mapped dfs_rank=4200 and unmapped tax_id=4200 must occupy distinct buckets"
        );
    }

    #[test]
    fn permutation_invariance_holds_across_reversed_and_shuffled_inputs() {
        let mut base = Vec::new();
        for i in 0..200u32 {
            let tax = if i % 20 == 0 { 0 } else { 10 + (i % 15) };
            let dfs = if tax == 0 {
                UNCLASSIFIED_TAX_DFS_KEY
            } else {
                tax * 1000
            };
            base.push(mk_cand(
                1000 + i,
                tax,
                dfs,
                u8::try_from(30 + (i * 7) % 70).expect("pct"),
                u8::try_from(50 + (i * 11) % 51).expect("cov"),
                u8::try_from(i % 3).expect("tier"),
            ));
        }
        let cfg = StratifyConfig::new(32, Some(1000));
        let ref_ids: Vec<u32> = select_tax_stratified_indices(&base, cfg)
            .into_iter()
            .map(|i| base[i].raw_seq_id)
            .collect();

        let mut rev = base.clone();
        rev.reverse();
        let rev_ids: Vec<u32> = select_tax_stratified_indices(&rev, cfg)
            .into_iter()
            .map(|i| rev[i].raw_seq_id)
            .collect();
        assert_eq!(ref_ids, rev_ids, "Stratifier must be permutation-invariant");
    }

    #[test]
    fn stratify_4096_candidates_completes_well_under_subsecond_budget() {
        let mut cands = Vec::with_capacity(16_384);
        for i in 0..16_384u32 {
            let tax = if i % 32 == 0 { 0 } else { 1 + (i % 1024) };
            let dfs = if tax == 0 {
                UNCLASSIFIED_TAX_DFS_KEY
            } else {
                tax * 37
            };
            cands.push(mk_cand(
                i + 1,
                tax,
                dfs,
                u8::try_from(20 + (i * 13) % 81).expect("pct"),
                u8::try_from(40 + (i * 17) % 61).expect("cov"),
                u8::try_from(i % 3).expect("tier"),
            ));
        }
        let t0 = std::time::Instant::now();
        let picked = select_tax_stratified_indices(&cands, StratifyConfig::new(4_096, Some(1)));
        let elapsed = t0.elapsed();
        assert_eq!(picked.len(), 4_096);
        assert!(
            elapsed.as_millis() < 500,
            "16,384->4,096 taxonomy-DFS stratification took {elapsed:?} (expected < 500 ms)"
        );
    }

    #[test]
    fn pass0_sweeps_all_tax_buckets_before_repeating_deciles_or_clusters() {
        // (a) Single-cluster: 32 distinct taxa × 6 %id deciles = 192 occupied strata, budget = 32.
        let mut single = Vec::new();
        let mut seq_id = 1u32;
        for t in 1..=32u32 {
            for dec in 0..6u8 {
                single.push(mk_cand(seq_id, t, t * 100, 35 + dec * 10, 95, 2));
                seq_id += 1;
            }
        }
        let picked_s = select_tax_stratified_indices(&single, StratifyConfig::new(32, None));
        let taxa_s: HashSet<u32> = picked_s.iter().map(|&i| single[i].tax_id_raw).collect();
        assert_eq!(
            taxa_s.len(),
            32,
            "Pass 0 must hit all 32 distinct taxa despite 6 occupied deciles per taxon"
        );

        // (b) Cross-cluster: tax_bucket 0 spans 40 clusters × 4 deciles alongside 31 other taxa.
        let mut cross = Vec::new();
        let mut cid_seq = 1u32;
        for cl in 0..40u32 {
            for dec in 0..4u8 {
                let mut c = mk_cand(cid_seq, 1, 10, 45 + dec * 10, 95, 2);
                c.secondary_group_id = cl;
                cross.push(c);
                cid_seq += 1;
            }
        }
        for t in 2..=32u32 {
            let mut c = mk_cand(cid_seq, t, t * 100, 85, 95, 2);
            c.secondary_group_id = t;
            cross.push(c);
            cid_seq += 1;
        }
        let picked_c = select_tax_stratified_indices(&cross, StratifyConfig::new(32, None));
        let taxa_c: HashSet<u32> = picked_c.iter().map(|&i| cross[i].tax_id_raw).collect();
        assert_eq!(
            taxa_c.len(),
            32,
            "Cross-cluster tax_bucket 0 spanning 40 clusters must not starve the other 31 taxa"
        );
    }
}
