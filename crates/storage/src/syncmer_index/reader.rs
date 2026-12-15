//! Stage-0 Open-Syncmer Shortlist & Strict-Anchor Query Engine
//! (`pvault_storage::syncmer_index::reader`).

use super::format::{
    PackedSyncmerScore, SYNCMER_3DI_SHORTLIST_GATE, SYNCMER_SHORTLIST_GATE, SyncmerHitWeight,
    SyncmerIndexView, decode_syncmer_run_header,
};
use crate::format::PinnedIndexView;
use pvault_core::search::{
    SYNCMER_BYPASS_QUERY_LEN, ScoredSyncmerBucket, State3DiNeighborExpansionConfig,
    SyncmerBucketId, expand_3di_open_syncmers_scored, extract_open_syncmers_residues,
    homolog_centroid_len_bounds,
};
use pvault_core::types::{ClusterId, RawSyncmerShardMeta, SYNCMER_SHARD_CLUSTERS, State3Di};
use rayon::prelude::*;

/// Borrowed slice of sorted shard-local cluster IDs (`0..65,536`) paired with its bucket's
/// integer IDF weight (`SyncmerHitWeight`).
#[derive(Copy, Clone, Debug)]
pub struct ShardRunSlice<'a> {
    pub local_ids: &'a [u16],
    pub weight: SyncmerHitWeight,
}

/// Cohesive CSR table of pre-sliced shard postings runs (`shard_offsets` + `runs`).
#[derive(Debug, Default)]
pub struct PreslicedShardRuns<'a> {
    pub shard_offsets: Vec<u32>,
    pub runs: Vec<ShardRunSlice<'a>>,
}

impl<'a> PreslicedShardRuns<'a> {
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn shard_runs(&self, shard_id: usize) -> &[ShardRunSlice<'a>] {
        let start = self.shard_offsets.get(shard_id).copied().unwrap_or(0) as usize;
        let end = self.shard_offsets.get(shard_id + 1).copied().unwrap_or(0) as usize;
        self.runs.get(start..end).unwrap_or(&[])
    }
}

/// Pre-slices the $M$ weighted bucket slices by `shard_id` in $O(M \times \text{num\_shards})$
/// time into a flat CSR [`PreslicedShardRuns`] table.
fn preslice_weighted_bucket_slices<'a>(
    bucket_slices: &[(&'a [u16], SyncmerHitWeight)],
    num_shards: usize,
) -> PreslicedShardRuns<'a> {
    if bucket_slices.is_empty() {
        return PreslicedShardRuns::default();
    }

    let mut shard_offsets = vec![0u32; num_shards + 1];
    for &(words, _) in bucket_slices {
        let mut pos = 0usize;
        while let Some((shard_u16, count, payload_pos)) = decode_syncmer_run_header(words, pos) {
            let shard_id = shard_u16 as usize;
            let next_pos = payload_pos.saturating_add(count);
            if next_pos > words.len() {
                break;
            }
            if shard_id < num_shards {
                shard_offsets[shard_id + 1] += 1;
            }
            pos = next_pos;
        }
    }

    let mut total_runs = 0u32;
    for slot in &mut shard_offsets {
        total_runs += *slot;
        *slot = total_runs;
    }
    if total_runs == 0 {
        return PreslicedShardRuns::default();
    }

    let mut runs: Vec<ShardRunSlice<'a>> = vec![
        ShardRunSlice {
            local_ids: &[],
            weight: SyncmerHitWeight::UNIT,
        };
        total_runs as usize
    ];
    for &(words, weight) in bucket_slices {
        let mut pos = 0usize;
        while let Some((shard_u16, count, payload_pos)) = decode_syncmer_run_header(words, pos) {
            let shard_id = shard_u16 as usize;
            let next_pos = payload_pos.saturating_add(count);
            if next_pos > words.len() {
                break;
            }
            if shard_id < num_shards {
                let dst = shard_offsets[shard_id] as usize;
                runs[dst] = ShardRunSlice {
                    local_ids: &words[payload_pos..next_pos],
                    weight,
                };
                shard_offsets[shard_id] += 1;
            }
            pos = next_pos;
        }
    }
    shard_offsets.copy_within(0..num_shards, 1);
    shard_offsets[0] = 0;
    PreslicedShardRuns {
        shard_offsets,
        runs,
    }
}

/// Pre-slices the $M$ deduplicated query syncmer buckets by `shard_id` in $O(M \times \text{num\_shards})$
/// time into a flat CSR [`PreslicedShardRuns`] table with integer IDF weights.
fn preslice_bucket_runs_by_shard<'a>(
    view: SyncmerIndexView<'a>,
    query_buckets: &[SyncmerBucketId],
    num_shards: usize,
    num_clusters: usize,
) -> PreslicedShardRuns<'a> {
    let bucket_slices: Vec<(&'a [u16], SyncmerHitWeight)> = query_buckets
        .iter()
        .filter_map(|&b| {
            let words = view.bucket_words(b);
            (!words.is_empty()).then(|| {
                (
                    words,
                    SyncmerHitWeight::from_postings_len(words.len(), num_clusters),
                )
            })
        })
        .collect();
    preslice_weighted_bucket_slices(&bucket_slices, num_shards)
}

/// Posting-list frequency guard applied strictly to non-`Exact` matrix-neighbor syncmer buckets
/// (`INV-3DI-SEED-EXPANSION-BUDGET-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SyncmerNeighborFrequencyGuard {
    /// Maximum posting-list `u16` word length allowed for a non-`Exact` neighbor bucket.
    /// Exact query open syncmers are never skipped by this guard.
    pub max_neighbor_postings_words: usize,
}

impl SyncmerNeighborFrequencyGuard {
    /// Corpus-scaled default (`(num_clusters / 256).max(512)`): skips `> ~0.4%` postings on
    /// 1.30M-chain `.p3d` vaults while preserving full neighbor recall on small test vaults.
    #[inline]
    #[must_use]
    pub const fn default_for_corpus(num_clusters: usize) -> Self {
        let scaled = num_clusters / 256;
        Self {
            max_neighbor_postings_words: if scaled > 512 { scaled } else { 512 },
        }
    }
}

/// Pre-slices scored exact + neighbor buckets by `shard_id`, skipping non-`Exact` buckets whose
/// posting list exceeds `frequency_guard.max_neighbor_postings_words`, and returns both the CSR
/// table and the exact count of surviving non-empty buckets (for post-guard `min_syncmer_hits`).
fn preslice_scored_bucket_runs_by_shard<'a>(
    view: SyncmerIndexView<'a>,
    scored_buckets: &[ScoredSyncmerBucket],
    num_shards: usize,
    num_clusters: usize,
    frequency_guard: SyncmerNeighborFrequencyGuard,
) -> (PreslicedShardRuns<'a>, usize) {
    let bucket_slices: Vec<(&'a [u16], SyncmerHitWeight)> = scored_buckets
        .iter()
        .filter_map(|sb| {
            let words = view.bucket_words(sb.bucket);
            if words.is_empty() {
                return None;
            }
            if !sb.seed_kind.is_exact() && words.len() > frequency_guard.max_neighbor_postings_words
            {
                return None;
            }
            let base_w = SyncmerHitWeight::from_postings_len(words.len(), num_clusters);
            let weight = base_w.scaled_by_quarter(sb.seed_kind.quarter_scale());
            Some((words, weight))
        })
        .collect();
    let surviving_buckets = bucket_slices.len();
    let presliced = preslice_weighted_bucket_slices(&bucket_slices, num_shards);
    (presliced, surviving_buckets)
}

/// Outcome of evaluating a 65,536-cluster shard against an optional `candidate_seqs`
/// `RoaringBitmap` (`INV-SHARD-SEQ-RANGE-MONOTONIC` & `INV-SHARD-INVERTED-INTERSECTION-PARITY`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum ShardCandidateGate {
    /// No `candidate_seqs` filter was supplied (`None`).
    Unconstrained,
    /// `candidate_seqs` has zero sequences in the shard's `[start_seq..end_seq)` span.
    Empty,
    /// `candidate_seqs` has `seq_count >= 1` sequences in `[start_seq..end_seq)`.
    Active {
        seq_count: std::num::NonZeroU64,
        start_seq: u32,
        end_seq: u32,
    },
}

/// Evaluates in $O(\log C_{\text{roaring}})$ (`< 50 ns`) whether shard `shard_id` spanning
/// `shard_base..shard_end` intersects `candidate_seqs`, returning its exact
/// in-shard sequence cardinality (`ShardCandidateGate`).
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "cluster count is bounded by u32::MAX"
)]
pub(super) fn evaluate_shard_candidate_gate<I: SyncmerClusterIndex + ?Sized>(
    index: &I,
    shard_base: usize,
    shard_cluster_count: usize,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> ShardCandidateGate {
    let total_clusters = index.num_clusters();
    if shard_base >= total_clusters || shard_cluster_count == 0 {
        return ShardCandidateGate::Empty;
    }
    let Some(filter_bm) = candidate_seqs else {
        return ShardCandidateGate::Unconstrained;
    };
    let shard_end = shard_base
        .saturating_add(shard_cluster_count)
        .min(total_clusters);
    let Some(first_cid) = ClusterId::new(shard_base as u32) else {
        return ShardCandidateGate::Empty;
    };
    let Some(last_cid) = ClusterId::new((shard_end - 1) as u32) else {
        return ShardCandidateGate::Empty;
    };
    let start_seq = index.cluster_seq_id_range(first_cid).start;
    let end_seq = index.cluster_seq_id_range(last_cid).end;
    if start_seq >= end_seq {
        return ShardCandidateGate::Empty;
    }
    match std::num::NonZeroU64::new(filter_bm.range_cardinality(start_seq..end_seq)) {
        Some(seq_count) => ShardCandidateGate::Active {
            seq_count,
            start_seq,
            end_seq,
        },
        None => ShardCandidateGate::Empty,
    }
}

/// Resolves the shard-local cluster `0..shard_len` containing `raw_seq_id` starting
/// from the monotonic cursor `*cur_local` using L2-resident exponential (galloping) search.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "cluster count is bounded by u32::MAX"
)]
fn advance_shard_cluster_gallop<I: SyncmerClusterIndex + ?Sized>(
    index: &I,
    shard_base: usize,
    shard_len: usize,
    cur_local: &mut usize,
    raw_seq_id: u32,
) -> Option<(usize, core::ops::Range<u32>, u16)> {
    if *cur_local >= shard_len {
        return None;
    }
    let range_at = |local_idx: usize| -> core::ops::Range<u32> {
        ClusterId::new((shard_base + local_idx) as u32)
            .map_or(0..0, |cid| index.cluster_seq_id_range(cid))
    };
    let len_at = |local_idx: usize| -> Option<u16> {
        ClusterId::new((shard_base + local_idx) as u32)
            .and_then(|cid| index.cluster_centroid_len(cid))
    };

    let first_range = range_at(*cur_local);
    if raw_seq_id < first_range.start {
        let mut l = 0usize;
        let mut r = *cur_local;
        while l < r {
            let mid = l + (r - l) / 2;
            if range_at(mid).start <= raw_seq_id {
                l = mid + 1;
            } else {
                r = mid;
            }
        }
        let local_cid = l.checked_sub(1)?;
        let rng = range_at(local_cid);
        if raw_seq_id < rng.end {
            *cur_local = local_cid + 1;
            return Some((local_cid, rng, len_at(local_cid)?));
        }
        return None;
    }
    if raw_seq_id < first_range.end {
        let local_cid = *cur_local;
        *cur_local = local_cid + 1;
        return Some((local_cid, first_range, len_at(local_cid)?));
    }

    let mut lo = *cur_local;
    let mut step = 1usize;
    let mut hi = (lo + step).min(shard_len);
    while hi < shard_len && range_at(hi).start <= raw_seq_id {
        lo = hi;
        step <<= 1;
        hi = (lo + step).min(shard_len);
    }
    let mut l = lo + 1;
    let mut r = hi;
    while l < r {
        let mid = l + (r - l) / 2;
        if range_at(mid).start <= raw_seq_id {
            l = mid + 1;
        } else {
            r = mid;
        }
    }
    let local_cid = l - 1;
    let rng = range_at(local_cid);
    *cur_local = local_cid + 1;
    if raw_seq_id < rng.end {
        Some((local_cid, rng, len_at(local_cid)?))
    } else {
        None
    }
}

/// Generation-stamped Stage-0 shard accumulator entry (`INV-SYNCMER-GEN-SCRATCH-U32-1`, `CA-2`):
/// - Bits `16..32`: 16-bit shard evaluation generation tag (`1..=u16::MAX`; `0` = empty/unvisited).
/// - Bits `0..16`: [`PackedSyncmerScore`] (`bit 15` = multi-hit flag, `bits 0..15` = saturating 15-bit half-bit IDF score).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct StampedSyncmerScore(u32);

impl StampedSyncmerScore {
    pub(super) const EMPTY: Self = Self(0);

    #[inline]
    const fn first_hit(gen_prefix: u32, weight: u8) -> Self {
        Self(gen_prefix | (weight as u32))
    }

    #[inline]
    const fn with_gen_score(gen_prefix: u32, score: PackedSyncmerScore) -> Self {
        Self(gen_prefix | (score.0 as u32))
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "diff < 65,536 guarantees the low 16 bits fit losslessly in u16"
    )]
    const fn unpack_if_gen(self, gen_prefix: u32) -> Option<PackedSyncmerScore> {
        let diff = self.0 ^ gen_prefix;
        if diff < 65_536 {
            Some(PackedSyncmerScore(diff as u16))
        } else {
            None
        }
    }

    #[inline]
    const fn score_in_gen(self, gen_prefix: u32) -> PackedSyncmerScore {
        match self.unpack_if_gen(gen_prefix) {
            Some(score) => score,
            None => PackedSyncmerScore::EMPTY,
        }
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "PackedSyncmerScore occupies the low 16 bits of StampedSyncmerScore"
    )]
    const fn active_gen_score(self) -> PackedSyncmerScore {
        PackedSyncmerScore(self.0 as u16)
    }
}

pub(super) struct SyncmerThreadScratch {
    pub(super) entries: Box<[StampedSyncmerScore; SYNCMER_SHARD_CLUSTERS]>,
    pub(super) cur_gen: u16,
    qualified: Box<[u16; SYNCMER_SHARD_CLUSTERS]>,
    qualified_len: usize,
    prosite_scratch: Vec<u16>,
}

impl SyncmerThreadScratch {
    #[inline]
    pub(super) fn new() -> Self {
        let Ok(entries) = vec![StampedSyncmerScore::EMPTY; SYNCMER_SHARD_CLUSTERS]
            .into_boxed_slice()
            .try_into()
        else {
            unreachable!("vec of length SYNCMER_SHARD_CLUSTERS always converts to boxed array")
        };
        let Ok(qualified) = vec![0u16; SYNCMER_SHARD_CLUSTERS]
            .into_boxed_slice()
            .try_into()
        else {
            unreachable!("vec of length SYNCMER_SHARD_CLUSTERS always converts to boxed array")
        };
        Self {
            entries,
            cur_gen: 1,
            qualified,
            qualified_len: 0,
            prosite_scratch: Vec::with_capacity(256),
        }
    }

    #[inline]
    const fn gen_prefix(&self) -> u32 {
        (self.cur_gen as u32) << 16
    }

    #[inline]
    pub(super) fn score_at(&self, local_cid: usize) -> PackedSyncmerScore {
        self.entries[local_cid].score_in_gen(self.gen_prefix())
    }

    #[inline]
    pub(super) fn qualified_slice(&self) -> &[u16] {
        &self.qualified[..self.qualified_len]
    }

    #[inline]
    pub(super) fn advance_generation(&mut self) {
        if self.cur_gen == u16::MAX {
            self.entries.fill(StampedSyncmerScore::EMPTY);
            self.cur_gen = 1;
        } else {
            self.cur_gen += 1;
        }
        self.qualified_len = 0;
    }

    #[inline]
    fn clear_and_trim_high_water(&mut self) {
        self.advance_generation();
        if self.prosite_scratch.capacity() > SYNCMER_SHARD_CLUSTERS {
            self.prosite_scratch.shrink_to(256);
        }
    }

    #[inline]
    pub(super) fn accumulate_shard_runs(
        &mut self,
        shard_runs: &[ShardRunSlice<'_>],
        min_syncmer_hits: u8,
    ) {
        if min_syncmer_hits >= 2 {
            if min_syncmer_hits == 2 && shard_runs.len() == 2 {
                self.accumulate_two_runs_intersect(shard_runs[0], shard_runs[1]);
            } else {
                self.accumulate_multi_hit_runs(shard_runs);
            }
        } else {
            self.accumulate_single_hit_runs(shard_runs);
        }
    }

    #[inline]
    fn accumulate_two_runs_intersect(&mut self, run0: ShardRunSlice<'_>, run1: ShardRunSlice<'_>) {
        let a = run0.local_ids;
        let b = run1.local_ids;
        let (Some(&a_first), Some(&a_last), Some(&b_first), Some(&b_last)) =
            (a.first(), a.last(), b.first(), b.last())
        else {
            return;
        };
        if a_last < b_first || b_last < a_first {
            return;
        }
        let gen_prefix = self.gen_prefix();
        let combined_score = PackedSyncmerScore::EMPTY
            .record_hit(run0.weight)
            .record_hit(run1.weight);
        let stamped = StampedSyncmerScore::with_gen_score(gen_prefix, combined_score);
        let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
        let q_len = if large.len() > small.len().saturating_mul(8) {
            intersect_two_runs_gallop(
                small,
                large,
                stamped,
                &mut self.entries,
                &mut self.qualified,
            )
        } else {
            intersect_two_runs_linear(
                small,
                large,
                stamped,
                &mut self.entries,
                &mut self.qualified,
            )
        };
        self.qualified_len = q_len;
    }

    /// Evaluates multi-hit shards (`min_syncmer_hits >= 2`) in a single pass with branchless
    /// qualification append (`INV-SYNCMER-GEN-SCRATCH-U32-1`, `INV-SYNCMER-BRANCHLESS-QUAL-2`,
    /// & `INV-WAVE6-SYNCMER-BRANCHLESS-1`).
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "i < SYNCMER_SHARD_CLUSTERS (65,536) fits in u16"
    )]
    pub(super) fn accumulate_multi_hit_runs(&mut self, shard_runs: &[ShardRunSlice<'_>]) {
        let mut valid_runs = 0usize;
        let mut max_len = 0usize;
        let mut max_run_idx = 0usize;
        let mut second_len = 0usize;
        let mut second_run_idx = 0usize;
        for (r_idx, run) in shard_runs.iter().enumerate() {
            let len = run.local_ids.len();
            if len > 0 {
                valid_runs += 1;
                if len > max_len {
                    second_len = max_len;
                    second_run_idx = max_run_idx;
                    max_len = len;
                    max_run_idx = r_idx;
                } else if len > second_len {
                    second_len = len;
                    second_run_idx = r_idx;
                }
            }
        }
        if valid_runs < 2 {
            return;
        }
        // Assign the largest run (`max_len`) to `first_run_idx` (unconditional seed write with zero
        // reads and zero branches) and the second-largest run to `last_run_idx` (read-only skip when
        // `diff >= 65,536`).
        let first_run_idx = max_run_idx;
        let last_run_idx = second_run_idx;

        let gen_prefix = self.gen_prefix();
        let entries = &mut *self.entries;
        let qualified = &mut *self.qualified;

        let first_run = &shard_runs[first_run_idx];
        let first_seed_val = StampedSyncmerScore::first_hit(gen_prefix, first_run.weight.get());
        for &local_cid in first_run.local_ids {
            entries[usize::from(local_cid)] = first_seed_val;
        }

        let mut q_len = 0usize;
        for (r_idx, run) in shard_runs.iter().enumerate() {
            if r_idx == first_run_idx || r_idx == last_run_idx {
                continue;
            }
            let w = run.weight.get();
            let w32 = u32::from(w);
            let first_val = StampedSyncmerScore::first_hit(gen_prefix, w);
            for &local_cid in run.local_ids {
                let idx = usize::from(local_cid);
                let raw = entries[idx].0;
                let diff = raw ^ gen_prefix;
                if diff < 65_536 {
                    qualified[q_len & (SYNCMER_SHARD_CLUSTERS - 1)] = local_cid;
                    q_len += usize::from(diff < 32_768);
                    let base = ((raw & 0x7FFF) | 0x8000) + w32;
                    let clamp_mask = (base >> 16).wrapping_neg();
                    let multi_low = (base | clamp_mask) & 0xFFFF;
                    entries[idx] = StampedSyncmerScore(gen_prefix | multi_low);
                } else {
                    entries[idx] = first_val;
                }
            }
        }

        let last_run = &shard_runs[last_run_idx];
        let last_w32 = u32::from(last_run.weight.get());
        for &local_cid in last_run.local_ids {
            let idx = usize::from(local_cid);
            let raw = entries[idx].0;
            let diff = raw ^ gen_prefix;
            if diff < 65_536 {
                qualified[q_len & (SYNCMER_SHARD_CLUSTERS - 1)] = local_cid;
                q_len += usize::from(diff < 32_768);
                let base = ((raw & 0x7FFF) | 0x8000) + last_w32;
                let clamp_mask = (base >> 16).wrapping_neg();
                let multi_low = (base | clamp_mask) & 0xFFFF;
                entries[idx] = StampedSyncmerScore(gen_prefix | multi_low);
            }
        }

        if q_len == SYNCMER_SHARD_CLUSTERS {
            for (i, slot) in qualified.iter_mut().enumerate() {
                *slot = i as u16;
            }
        }
        self.qualified_len = q_len;
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "low 16 bits of StampedSyncmerScore hold PackedSyncmerScore"
    )]
    fn accumulate_single_hit_runs(&mut self, shard_runs: &[ShardRunSlice<'_>]) {
        let gen_prefix = self.gen_prefix();
        let entries = &mut *self.entries;
        let qualified = &mut *self.qualified;
        let mut q_len = 0usize;
        for run in shard_runs {
            let w = run.weight.get();
            let w16 = u16::from(w);
            let first_val = StampedSyncmerScore::first_hit(gen_prefix, w);
            for &local_cid in run.local_ids {
                let idx = usize::from(local_cid);
                let raw = entries[idx].0;
                let diff = raw ^ gen_prefix;
                if diff < 65_536 {
                    let multi_low =
                        ((raw as u16) | PackedSyncmerScore::MULTI_HIT_MASK).saturating_add(w16);
                    entries[idx] = StampedSyncmerScore(gen_prefix | u32::from(multi_low));
                } else {
                    qualified[q_len & (SYNCMER_SHARD_CLUSTERS - 1)] = local_cid;
                    q_len += 1;
                    entries[idx] = first_val;
                }
            }
        }
        self.qualified_len = q_len;
    }
}

#[inline]
fn intersect_two_runs_linear(
    small: &[u16],
    large: &[u16],
    stamped: StampedSyncmerScore,
    entries: &mut [StampedSyncmerScore; SYNCMER_SHARD_CLUSTERS],
    qualified: &mut [u16; SYNCMER_SHARD_CLUSTERS],
) -> usize {
    let (mut i, mut j, mut q_len) = (0usize, 0usize, 0usize);
    while i < small.len() && j < large.len() {
        let va = small[i];
        let vb = large[j];
        if va == vb {
            entries[usize::from(va)] = stamped;
            qualified[q_len & (SYNCMER_SHARD_CLUSTERS - 1)] = va;
            q_len += 1;
            i += 1;
            j += 1;
        } else {
            let a_lt_b = va < vb;
            i += usize::from(a_lt_b);
            j += usize::from(!a_lt_b);
        }
    }
    q_len
}

#[inline]
fn intersect_two_runs_gallop(
    small: &[u16],
    large: &[u16],
    stamped: StampedSyncmerScore,
    entries: &mut [StampedSyncmerScore; SYNCMER_SHARD_CLUSTERS],
    qualified: &mut [u16; SYNCMER_SHARD_CLUSTERS],
) -> usize {
    let (mut j, mut q_len) = (0usize, 0usize);
    for &target in small {
        if j >= large.len() {
            break;
        }
        if large[j] < target {
            let mut step = 1usize;
            let mut lo = j;
            let mut hi = (j + step).min(large.len());
            while hi < large.len() && large[hi] < target {
                lo = hi;
                step <<= 1;
                hi = (lo + step).min(large.len());
            }
            let mut l = lo + 1;
            let mut r = hi;
            while l < r {
                let mid = l + (r - l) / 2;
                if large[mid] < target {
                    l = mid + 1;
                } else {
                    r = mid;
                }
            }
            j = l;
            if j >= large.len() {
                break;
            }
        }
        if large[j] == target {
            entries[usize::from(target)] = stamped;
            qualified[q_len & (SYNCMER_SHARD_CLUSTERS - 1)] = target;
            q_len += 1;
            j += 1;
        }
    }
    q_len
}

thread_local! {
    static TLS_SYNCMER_SCRATCH: std::cell::Cell<Option<SyncmerThreadScratch>> =
        const { std::cell::Cell::new(None) };
}

struct TlsSyncmerScratchGuard {
    scratch: Option<SyncmerThreadScratch>,
}

impl TlsSyncmerScratchGuard {
    #[inline]
    fn acquire() -> Self {
        let scratch = TLS_SYNCMER_SCRATCH
            .with(std::cell::Cell::take)
            .unwrap_or_else(SyncmerThreadScratch::new);
        Self {
            scratch: Some(scratch),
        }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut SyncmerThreadScratch {
        match self.scratch.as_mut() {
            Some(s) => s,
            None => unreachable!("TlsSyncmerScratchGuard always holds Some until Drop"),
        }
    }
}

impl Drop for TlsSyncmerScratchGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(mut scratch) = self.scratch.take() {
            scratch.clear_and_trim_high_water();
            TLS_SYNCMER_SCRATCH.with(|cell| cell.set(Some(scratch)));
        }
    }
}

#[inline]
fn with_tls_syncmer_scratch<R, F: FnOnce(&mut SyncmerThreadScratch) -> R>(f: F) -> R {
    let mut guard = TlsSyncmerScratchGuard::acquire();
    f(guard.get_mut())
}

pub(super) struct SyncmerShardQueryCtx<'a, I: SyncmerClusterIndex + ?Sized> {
    pub(super) index: &'a I,
    pub(super) candidate_seqs: Option<&'a roaring::RoaringBitmap>,
    pub(super) excluded_clusters: Option<&'a roaring::RoaringBitmap>,
    pub(super) min_syncmer_hits: u8,
    pub(super) min_centroid_len: u16,
    pub(super) max_centroid_len: u16,
    pub(super) q_eff: u32,
}

#[inline]
pub(super) fn effective_stage0_query_len(query_len: usize) -> u32 {
    u32::try_from(query_len).unwrap_or(4_096).clamp(32, 4_096)
}

/// Computes the descending BM25-style (`b = 1/3`) length-normalized Stage-0 ranking primary key (`CA-2`):
/// - Bit 31 (`0` = multi-hit, `1` = single-hit after bitwise NOT): multi-hit candidates ALWAYS
///   strictly outrank single-hit candidates.
/// - Bits `0..31`: bitwise NOT of `((raw_idf << 10) / (c_len + 2 * q_eff))` so higher normalized IDF
///   density produces a smaller `TopKU64Selector` key without over-penalizing 1.5x–2x true homologs.
#[inline]
pub(super) const fn compute_stage0_rank_primary(
    score: PackedSyncmerScore,
    c_len: u16,
    q_eff: u32,
) -> u32 {
    let raw_idf = score.raw_idf_score() as u32;
    let denom = (c_len as u32) + (q_eff << 1);
    let norm_q10 = (raw_idf << 10) / denom;
    let multi_bit = if score.is_multi_hit() {
        0x8000_0000u32
    } else {
        0u32
    };
    !(multi_bit | norm_q10)
}

/// Lossless, division-free upper-bound check using the shard's minimum possible target length
/// `min_denom = shard_info.min_centroid_len.max(ctx.min_centroid_len) + 2 * ctx.q_eff` BEFORE
/// touching `ClusterDir` (`cluster_centroid_len`), returning `false` iff `score` can provably
/// never beat `threshold` for any `c_len >= min_denom - 2 * q_eff`.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "threshold >> 32 extracts the u32 primary key and threshold as u32 extracts the u32 cluster id"
)]
pub(super) const fn passes_stage0_shard_upper_bound(
    score: PackedSyncmerScore,
    c_idx_u32: u32,
    min_denom: u64,
    threshold: u64,
) -> bool {
    if threshold == u64::MAX {
        return true;
    }
    let thr_score = !((threshold >> 32) as u32);
    let thr_multi = (thr_score & 0x8000_0000) != 0;
    let cand_multi = score.is_multi_hit();
    if !cand_multi && thr_multi {
        return false;
    }
    if cand_multi && !thr_multi {
        return true;
    }
    let thr_norm_q10 = (thr_score & 0x7FFF_FFFF) as u64;
    let lhs = (score.raw_idf_score() as u64) << 10;
    let min_needed_lhs = if c_idx_u32 < (threshold as u32) {
        thr_norm_q10 * min_denom
    } else {
        (thr_norm_q10 + 1) * min_denom
    };
    lhs >= min_needed_lhs
}

/// Evaluates the shard intersection from the `candidate_seqs` side (`seq_count < active_cids.len()`)
/// in $O(|S_{\text{shard}}| \log(\Delta c))$ time (`INV-SHARD-INVERTED-INTERSECTION-PARITY`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "shard_base + local_cid is bounded by total cluster count <= u32::MAX"
)]
pub(super) fn collect_shard_hits_by_candidates<I: SyncmerClusterIndex + ?Sized>(
    ctx: &SyncmerShardQueryCtx<'_, I>,
    shard_base: usize,
    shard_len: usize,
    state: &SyncmerThreadScratch,
    bm: &roaring::RoaringBitmap,
    seq_bounds: (u32, u32),
    out_hits: &mut pvault_core::sort::TopKU64Selector,
) {
    let (start_seq, end_seq) = seq_bounds;
    let mut cur_local = 0usize;
    let mut iter = bm.iter();
    if start_seq > 0 {
        iter.advance_to(start_seq);
    }
    let mut pending_seq = iter.next();
    while let Some(raw_seq_id) = pending_seq {
        if raw_seq_id >= end_seq {
            break;
        }
        let Some((local_cid, rng, centroid_len)) = advance_shard_cluster_gallop(
            ctx.index,
            shard_base,
            shard_len,
            &mut cur_local,
            raw_seq_id,
        ) else {
            pending_seq = iter.next();
            continue;
        };
        let score = state.score_at(local_cid);
        let c_idx_u32 = (shard_base + local_cid) as u32;
        if score.meets_min_hits(ctx.min_syncmer_hits)
            && (ctx.min_centroid_len..=ctx.max_centroid_len).contains(&centroid_len)
            && ctx
                .excluded_clusters
                .is_none_or(|ex| !ex.contains(c_idx_u32))
        {
            let primary = compute_stage0_rank_primary(score, centroid_len, ctx.q_eff);
            out_hits.push(primary, c_idx_u32);
        }
        let cluster_end_seq = rng.end;
        if cluster_end_seq >= end_seq {
            break;
        }
        let next_cand = iter.next();
        if next_cand.is_some_and(|cand| cand < cluster_end_seq) {
            iter.advance_to(cluster_end_seq);
            pending_seq = iter.next();
        } else {
            pending_seq = next_cand;
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "c_idx = shard_base + idx is bounded by total cluster count <= u32::MAX"
)]
fn evaluate_syncmer_shard_with_cached_gate<I: SyncmerClusterIndex + ?Sized>(
    state: &mut SyncmerThreadScratch,
    out_hits: &mut pvault_core::sort::TopKU64Selector,
    ctx: &SyncmerShardQueryCtx<'_, I>,
    shard_id: usize,
    shard_info: RawSyncmerShardMeta,
    shard_runs: &[ShardRunSlice<'_>],
    cached_gate: &mut Option<ShardCandidateGate>,
) {
    if shard_runs.len() < usize::from(ctx.min_syncmer_hits)
        || shard_info.max_centroid_len < ctx.min_centroid_len
        || shard_info.min_centroid_len > ctx.max_centroid_len
    {
        return;
    }
    let shard_base = shard_id * SYNCMER_SHARD_CLUSTERS;
    let shard_count = shard_info.cluster_count() as usize;
    let gate = *cached_gate.get_or_insert_with(|| {
        evaluate_shard_candidate_gate(ctx.index, shard_base, shard_count, ctx.candidate_seqs)
    });
    if matches!(gate, ShardCandidateGate::Empty) {
        return;
    }

    state.accumulate_shard_runs(shard_runs, ctx.min_syncmer_hits);

    let active_len = state.qualified_len;
    if active_len > 0 {
        if let ShardCandidateGate::Active {
            seq_count,
            start_seq,
            end_seq,
        } = gate
            && let Some(bm) = ctx.candidate_seqs
            && seq_count.get() < active_len as u64
        {
            let shard_len = shard_base
                .saturating_add(shard_count)
                .min(ctx.index.num_clusters())
                .saturating_sub(shard_base);
            collect_shard_hits_by_candidates(
                ctx,
                shard_base,
                shard_len,
                state,
                bm,
                (start_seq, end_seq),
                out_hits,
            );
        } else {
            let min_denom = u64::from(shard_info.min_centroid_len.max(ctx.min_centroid_len))
                + (u64::from(ctx.q_eff) << 1);
            for &local_cid in state.qualified_slice() {
                let idx = local_cid as usize;
                let score = state.entries[idx].active_gen_score();
                debug_assert_eq!(score, state.score_at(idx));
                let c_idx = shard_base + idx;
                let c_idx_u32 = c_idx as u32;
                let threshold = out_hits.threshold();
                if !passes_stage0_shard_upper_bound(score, c_idx_u32, min_denom, threshold) {
                    continue;
                }
                if ctx
                    .excluded_clusters
                    .is_some_and(|ex| ex.contains(c_idx_u32))
                {
                    continue;
                }
                let Some(cid) = ClusterId::new(c_idx_u32) else {
                    continue;
                };
                if let Some(c_len) = ctx.index.cluster_centroid_len(cid)
                    && (ctx.min_centroid_len..=ctx.max_centroid_len).contains(&c_len)
                {
                    let primary = compute_stage0_rank_primary(score, c_len, ctx.q_eff);
                    let key = (u64::from(primary) << 32) | u64::from(c_idx_u32);
                    if key < threshold
                        && ctx.candidate_seqs.is_none_or(|bm| {
                            bm.range_cardinality(ctx.index.cluster_seq_id_range(cid)) > 0
                        })
                    {
                        out_hits.push_raw_u64(key);
                    }
                }
            }
        }
    }

    state.advance_generation();
}

#[inline]
fn evaluate_syncmer_shard<I: SyncmerClusterIndex + ?Sized>(
    state: &mut SyncmerThreadScratch,
    out_hits: &mut pvault_core::sort::TopKU64Selector,
    ctx: &SyncmerShardQueryCtx<'_, I>,
    shard_id: usize,
    shard_info: RawSyncmerShardMeta,
    shard_runs: &[ShardRunSlice<'_>],
) {
    let mut cached_gate = None;
    evaluate_syncmer_shard_with_cached_gate(
        state,
        out_hits,
        ctx,
        shard_id,
        shard_info,
        shard_runs,
        &mut cached_gate,
    );
}

/// Trait abstracting `PinnedIndexView` or raw `&[RawClusterMeta]` slices for `SyncmerIndex` Stage 0 prefiltering.
pub trait SyncmerClusterIndex: Sync {
    fn num_clusters(&self) -> usize;
    fn cluster_centroid_len(&self, cid: ClusterId) -> Option<u16>;
    fn cluster_seq_id_range(&self, cid: ClusterId) -> core::ops::Range<u32>;
}

impl SyncmerClusterIndex for PinnedIndexView<'_> {
    #[inline]
    fn num_clusters(&self) -> usize {
        Self::num_clusters(self)
    }

    #[inline]
    fn cluster_centroid_len(&self, cid: ClusterId) -> Option<u16> {
        Self::cluster_centroid_len(self, cid)
    }

    #[inline]
    fn cluster_seq_id_range(&self, cid: ClusterId) -> core::ops::Range<u32> {
        Self::cluster_seq_id_range(self, cid)
    }
}

impl SyncmerClusterIndex for [pvault_core::types::RawClusterMeta] {
    #[inline]
    fn num_clusters(&self) -> usize {
        self.len()
    }

    #[inline]
    fn cluster_centroid_len(&self, cid: ClusterId) -> Option<u16> {
        self.get(cid.get() as usize).map(|m| m.centroid_len)
    }

    #[inline]
    fn cluster_seq_id_range(&self, cid: ClusterId) -> core::ops::Range<u32> {
        self.get(cid.get() as usize)
            .map_or(0..0, pvault_core::types::RawClusterMeta::seq_id_range)
    }
}

impl SyncmerClusterIndex for Vec<pvault_core::types::RawClusterMeta> {
    #[inline]
    fn num_clusters(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    fn cluster_centroid_len(&self, cid: ClusterId) -> Option<u16> {
        self.as_slice().cluster_centroid_len(cid)
    }

    #[inline]
    fn cluster_seq_id_range(&self, cid: ClusterId) -> core::ops::Range<u32> {
        self.as_slice().cluster_seq_id_range(cid)
    }
}

/// Specification for a single Stage-0 syncmer bucket query within a fused batch
/// (`INV-SYNCMER-FUSED-STAGE0-1`).
#[derive(Copy, Clone, Debug)]
pub struct SyncmerBatchQuerySpec<'a> {
    pub buckets: &'a [SyncmerBucketId],
    pub query_len: usize,
    pub centroid_len_bounds: Option<(u16, u16)>,
    pub excluded_clusters: Option<&'a roaring::RoaringBitmap>,
    pub shortlist_gate: usize,
}

struct PreslicedBatchShardRuns<'a> {
    cell_offsets: Vec<u32>,
    runs: Vec<ShardRunSlice<'a>>,
    num_queries: usize,
}

impl<'a> PreslicedBatchShardRuns<'a> {
    #[inline]
    fn shard_has_any_runs(&self, shard_id: usize) -> bool {
        let base = shard_id * self.num_queries;
        let start = self.cell_offsets.get(base).copied().unwrap_or(0);
        let end = self
            .cell_offsets
            .get(base + self.num_queries)
            .copied()
            .unwrap_or(0);
        start < end
    }

    #[inline]
    fn cell_runs(&self, shard_id: usize, query_idx: usize) -> &[ShardRunSlice<'a>] {
        let cell = shard_id * self.num_queries + query_idx;
        let start = self.cell_offsets.get(cell).copied().unwrap_or(0) as usize;
        let end = self.cell_offsets.get(cell + 1).copied().unwrap_or(0) as usize;
        self.runs.get(start..end).unwrap_or(&[])
    }
}

struct UniqueBatchBucket<'a> {
    words: &'a [u16],
    weight: SyncmerHitWeight,
    group_start: usize,
    group_end: usize,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "active query count in a Stage-0 batch is <= u16::MAX"
)]
fn collect_unique_batch_buckets<'a>(
    view: SyncmerIndexView<'a>,
    specs: &[SyncmerBatchQuerySpec<'_>],
    active_indices: &[usize],
    num_clusters: usize,
) -> (Vec<(SyncmerBucketId, u16)>, Vec<UniqueBatchBucket<'a>>) {
    let total_bucket_refs: usize = active_indices
        .iter()
        .map(|&idx| specs[idx].buckets.len())
        .sum();
    let mut pairs: Vec<(SyncmerBucketId, u16)> = Vec::with_capacity(total_bucket_refs);
    for (q_idx, &spec_idx) in active_indices.iter().enumerate() {
        let q_u16 = q_idx as u16;
        for &b in specs[spec_idx].buckets {
            pairs.push((b, q_u16));
        }
    }
    pairs.sort_unstable_by_key(|&(b, q_u16)| (b.get(), q_u16));

    let mut unique_buckets: Vec<UniqueBatchBucket<'a>> = Vec::with_capacity(pairs.len());
    let mut i = 0usize;
    while i < pairs.len() {
        let b = pairs[i].0;
        let mut j = i + 1;
        while j < pairs.len() && pairs[j].0 == b {
            j += 1;
        }
        let words = view.bucket_words(b);
        if !words.is_empty() {
            let weight = SyncmerHitWeight::from_postings_len(words.len(), num_clusters);
            unique_buckets.push(UniqueBatchBucket {
                words,
                weight,
                group_start: i,
                group_end: j,
            });
        }
        i = j;
    }
    (pairs, unique_buckets)
}

#[derive(Copy, Clone)]
struct DecodedBucketShardRun<'a> {
    shard_id: u16,
    slice: ShardRunSlice<'a>,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "total decoded shard runs across unique batch buckets fits in u32"
)]
fn preslice_batch_bucket_runs_by_shard<'a>(
    view: SyncmerIndexView<'a>,
    specs: &[SyncmerBatchQuerySpec<'_>],
    active_indices: &[usize],
    num_shards: usize,
    num_clusters: usize,
) -> PreslicedBatchShardRuns<'a> {
    let num_queries = active_indices.len();
    let (pairs, unique_buckets) =
        collect_unique_batch_buckets(view, specs, active_indices, num_clusters);

    let num_cells = num_shards * num_queries;
    let mut cell_offsets = vec![0u32; num_cells + 1];
    let mut bucket_run_offsets: Vec<u32> = Vec::with_capacity(unique_buckets.len() + 1);
    let mut decoded_runs: Vec<DecodedBucketShardRun<'a>> =
        Vec::with_capacity(unique_buckets.len().saturating_mul(32));
    bucket_run_offsets.push(0);

    for ub in &unique_buckets {
        let group = &pairs[ub.group_start..ub.group_end];
        let mut pos = 0usize;
        while let Some((shard_u16, count, payload_pos)) = decode_syncmer_run_header(ub.words, pos) {
            let shard_id = shard_u16 as usize;
            let next_pos = payload_pos.saturating_add(count);
            if next_pos > ub.words.len() {
                break;
            }
            if shard_id < num_shards {
                decoded_runs.push(DecodedBucketShardRun {
                    shard_id: shard_u16,
                    slice: ShardRunSlice {
                        local_ids: &ub.words[payload_pos..next_pos],
                        weight: ub.weight,
                    },
                });
                let row_base = shard_id * num_queries;
                for &(_, q_u16) in group {
                    cell_offsets[row_base + usize::from(q_u16) + 1] += 1;
                }
            }
            pos = next_pos;
        }
        bucket_run_offsets.push(decoded_runs.len() as u32);
    }

    let mut total_runs = 0u32;
    for slot in &mut cell_offsets {
        total_runs += *slot;
        *slot = total_runs;
    }
    if total_runs == 0 {
        return PreslicedBatchShardRuns {
            cell_offsets,
            runs: Vec::new(),
            num_queries,
        };
    }

    let mut runs: Vec<ShardRunSlice<'a>> = vec![
        ShardRunSlice {
            local_ids: &[],
            weight: SyncmerHitWeight::UNIT,
        };
        total_runs as usize
    ];
    for (ub_idx, ub) in unique_buckets.iter().enumerate() {
        let group = &pairs[ub.group_start..ub.group_end];
        let run_start = bucket_run_offsets[ub_idx] as usize;
        let run_end = bucket_run_offsets[ub_idx + 1] as usize;
        for decoded in &decoded_runs[run_start..run_end] {
            let row_base = (decoded.shard_id as usize) * num_queries;
            for &(_, q_u16) in group {
                let cell = row_base + usize::from(q_u16);
                let dst = cell_offsets[cell] as usize;
                runs[dst] = decoded.slice;
                cell_offsets[cell] += 1;
            }
        }
    }
    cell_offsets.copy_within(0..num_cells, 1);
    cell_offsets[0] = 0;

    PreslicedBatchShardRuns {
        cell_offsets,
        runs,
        num_queries,
    }
}

fn build_batch_query_ctxs<'a, I: SyncmerClusterIndex + ?Sized>(
    specs: &[SyncmerBatchQuerySpec<'a>],
    active_indices: &[usize],
    index: &'a I,
    candidate_seqs: Option<&'a roaring::RoaringBitmap>,
    total_clusters: usize,
) -> Vec<SyncmerShardQueryCtx<'a, I>> {
    active_indices
        .iter()
        .map(|&spec_idx| {
            let spec = &specs[spec_idx];
            let (min_centroid_len, max_centroid_len) = spec
                .centroid_len_bounds
                .unwrap_or_else(|| homolog_centroid_len_bounds(spec.query_len));
            let min_syncmer_hits: u8 =
                if spec.buckets.len() >= 12 && total_clusters > SYNCMER_SHARD_CLUSTERS {
                    2
                } else {
                    1
                };
            SyncmerShardQueryCtx {
                index,
                candidate_seqs,
                excluded_clusters: spec.excluded_clusters,
                min_syncmer_hits,
                min_centroid_len,
                max_centroid_len,
                q_eff: effective_stage0_query_len(spec.query_len),
            }
        })
        .collect()
}

/// Evaluates a batch of Stage-0 `SyncmerIndex` bucket queries in a single deduplicated preslicing
/// pass and a single `(0..num_shards)` Rayon parallel loop (`INV-SYNCMER-FUSED-STAGE0-1`).
///
/// Shares `evaluate_shard_candidate_gate` and L2/L3-resident `ClusterDir` metadata across all
/// queries in each shard while producing per-query candidate lists identical to calling
/// [`query_syncmer_shortlist_from_buckets`] individually.
#[must_use]
pub fn query_syncmer_shortlist_batch<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    specs: &[SyncmerBatchQuerySpec<'_>],
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> Vec<Option<Vec<usize>>> {
    let mut results: Vec<Option<Vec<usize>>> = vec![None; specs.len()];
    let total_clusters = index.num_clusters();
    let num_shards = view.shards().len();
    if specs.is_empty() || num_shards == 0 {
        return results;
    }

    let mut active_indices: Vec<usize> = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        if spec.query_len < SYNCMER_BYPASS_QUERY_LEN || total_clusters <= spec.shortlist_gate {
            continue;
        }
        if spec.buckets.is_empty() {
            // INV-SYNCMER-EMPTY-BUCKETS-2: 0-syncmer queries (e.g., homopolymers) on large vaults
            // return an authoritative empty shortlist rather than `None` to prevent dense fallback.
            results[idx] = Some(Vec::new());
            continue;
        }
        active_indices.push(idx);
    }
    if active_indices.is_empty() {
        return results;
    }

    let presliced = preslice_batch_bucket_runs_by_shard(
        view,
        specs,
        &active_indices,
        num_shards,
        total_clusters,
    );
    if presliced.runs.is_empty() {
        for &spec_idx in &active_indices {
            results[spec_idx] = Some(Vec::new());
        }
        return results;
    }

    let query_ctxs = build_batch_query_ctxs(
        specs,
        &active_indices,
        index,
        candidate_seqs,
        total_clusters,
    );
    let init_selectors = || -> Vec<pvault_core::sort::TopKU64Selector> {
        active_indices
            .iter()
            .map(|&spec_idx| {
                pvault_core::sort::TopKU64Selector::with_capacity(specs[spec_idx].shortlist_gate)
            })
            .collect()
    };

    let shards_meta = view.shards();
    let merged_selectors = (0..num_shards)
        .into_par_iter()
        .with_min_len(16)
        .fold(init_selectors, |mut out_selectors, shard_id| {
            if !presliced.shard_has_any_runs(shard_id) {
                return out_selectors;
            }
            let shard_info = shards_meta[shard_id];
            with_tls_syncmer_scratch(|state| {
                let mut cached_gate: Option<ShardCandidateGate> = None;
                for (q_idx, (ctx, sel)) in
                    query_ctxs.iter().zip(out_selectors.iter_mut()).enumerate()
                {
                    let runs = presliced.cell_runs(shard_id, q_idx);
                    if runs.is_empty() {
                        continue;
                    }
                    evaluate_syncmer_shard_with_cached_gate(
                        state,
                        sel,
                        ctx,
                        shard_id,
                        shard_info,
                        runs,
                        &mut cached_gate,
                    );
                    if matches!(cached_gate, Some(ShardCandidateGate::Empty)) {
                        break;
                    }
                }
            });
            out_selectors
        })
        .reduce(init_selectors, |lhs, rhs| {
            lhs.into_iter()
                .zip(rhs)
                .map(|(a, b)| pvault_core::sort::TopKU64Selector::merge(a, b))
                .collect()
        });

    for (spec_idx, sel) in active_indices.into_iter().zip(merged_selectors) {
        results[spec_idx] = Some(sel.into_id_sorted_usize_vec());
    }
    results
}

/// Specification for a scored (exact + matrix-neighbor) Stage-0 syncmer bucket query
/// (`INV-3DI-SEED-EXPANSION-BUDGET-2`).
#[derive(Copy, Clone, Debug)]
pub struct ScoredSyncmerQuerySpec<'a> {
    pub buckets: &'a [ScoredSyncmerBucket],
    pub query_len: usize,
    pub centroid_len_bounds: Option<(u16, u16)>,
    pub excluded_clusters: Option<&'a roaring::RoaringBitmap>,
    pub shortlist_gate: usize,
    pub frequency_guard: SyncmerNeighborFrequencyGuard,
}

/// Cohesive specification for Stage-0 `Syncmer3DiIndex` search with matrix-guided neighbor
/// expansion (`INV-3DI-SEED-EXPANSION-ENTROPY-1`, `INV-3DI-SEED-EXPANSION-BUDGET-2`).
#[derive(Copy, Clone, Debug)]
pub struct State3DiSyncmerQuerySpec<'a> {
    pub states_3di: &'a [State3Di],
    pub centroid_len_bounds: Option<(u16, u16)>,
    pub excluded_clusters: Option<&'a roaring::RoaringBitmap>,
    pub shortlist_gate: usize,
    pub expansion_cfg: State3DiNeighborExpansionConfig,
    pub frequency_guard: Option<SyncmerNeighborFrequencyGuard>,
}

impl<'a> State3DiSyncmerQuerySpec<'a> {
    /// Creates a default matrix-expanded Stage-0 3Di syncmer query specification.
    #[inline]
    #[must_use]
    pub fn new(states_3di: &'a [State3Di]) -> Self {
        Self {
            states_3di,
            centroid_len_bounds: None,
            excluded_clusters: None,
            shortlist_gate: SYNCMER_3DI_SHORTLIST_GATE,
            expansion_cfg: State3DiNeighborExpansionConfig::default(),
            frequency_guard: None,
        }
    }
}

fn execute_presliced_syncmer_selector<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    presliced: &PreslicedShardRuns<'_>,
    query_ctx: &SyncmerShardQueryCtx<'_, I>,
    shortlist_gate: usize,
) -> pvault_core::sort::TopKU64Selector {
    let num_shards = view.shards().len();
    let shards_meta = view.shards();
    (0..num_shards)
        .into_par_iter()
        .with_min_len(16)
        .fold(
            || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_gate),
            |mut out_hits, shard_id| {
                with_tls_syncmer_scratch(|state| {
                    evaluate_syncmer_shard(
                        state,
                        &mut out_hits,
                        query_ctx,
                        shard_id,
                        shards_meta[shard_id],
                        presliced.shard_runs(shard_id),
                    );
                });
                out_hits
            },
        )
        .reduce(
            || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_gate),
            pvault_core::sort::TopKU64Selector::merge,
        )
}

fn execute_presliced_syncmer_shortlist<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    presliced: &PreslicedShardRuns<'_>,
    query_ctx: &SyncmerShardQueryCtx<'_, I>,
    shortlist_gate: usize,
) -> Vec<usize> {
    execute_presliced_syncmer_selector(view, presliced, query_ctx, shortlist_gate)
        .into_id_sorted_usize_vec()
}

/// Evaluates Stage-0 `SyncmerIndex` shortlisting from scored exact + matrix-neighbor buckets,
/// enforcing `spec.frequency_guard` strictly on non-`Exact` buckets and computing `min_syncmer_hits`
/// on the **post-guard** surviving bucket count (`INV-3DI-SEED-EXPANSION-BUDGET-2`).
#[must_use]
pub fn query_syncmer_shortlist_from_scored_buckets<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    spec: &ScoredSyncmerQuerySpec<'_>,
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> Option<Vec<usize>> {
    let total_clusters = index.num_clusters();
    if spec.query_len < SYNCMER_BYPASS_QUERY_LEN || total_clusters <= spec.shortlist_gate {
        return None;
    }
    let num_shards = view.shards().len();
    if num_shards == 0 {
        return None;
    }
    if spec.buckets.is_empty() {
        return Some(Vec::new());
    }
    let (presliced, surviving_buckets) = preslice_scored_bucket_runs_by_shard(
        view,
        spec.buckets,
        num_shards,
        total_clusters,
        spec.frequency_guard,
    );
    if presliced.is_empty() || surviving_buckets == 0 {
        return Some(Vec::new());
    }
    let (min_centroid_len, max_centroid_len) = spec
        .centroid_len_bounds
        .unwrap_or_else(|| homolog_centroid_len_bounds(spec.query_len));
    // Single-pass unified multi-hit + high-IDF single-hit scoring (`CA-2`):
    // `PackedSyncmerScore` (bit 15) + `compute_stage0_rank_primary` (bit 31) strictly partition
    // every `>= 2`-hit chain above every `1`-hit chain, while `passes_stage0_shard_upper_bound`
    // skips `1`-hit candidates in 1 cycle as soon as `shortlist_gate` multi-hit chains are found.
    // On unmasked multi-million-chain vaults where `< shortlist_gate` chains achieve `>= 2` hits,
    // remaining gate slots are automatically filled by the highest-IDF length-normalized `1`-hit
    // remote homologs in one pass instead of dropping them under a fixed 2,048 sparse floor.
    let query_ctx = SyncmerShardQueryCtx {
        index,
        candidate_seqs,
        excluded_clusters: spec.excluded_clusters,
        min_syncmer_hits: 1,
        min_centroid_len,
        max_centroid_len,
        q_eff: effective_stage0_query_len(spec.query_len),
    };
    Some(execute_presliced_syncmer_shortlist(
        view,
        &presliced,
        &query_ctx,
        spec.shortlist_gate,
    ))
}

/// Canonical single-source Stage-0 `Syncmer3DiIndex` shortlist entrypoint combining entropy-filtered
/// matrix-guided neighbor expansion with frequency-guarded scored accumulation
/// (`INV-3DI-SEED-EXPANSION-ENTROPY-1`, `INV-3DI-SEED-EXPANSION-BUDGET-2`).
#[must_use]
pub fn query_syncmer_3di_expanded_shortlist<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    spec: &State3DiSyncmerQuerySpec<'_>,
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> Option<Vec<usize>> {
    let total_clusters = index.num_clusters();
    if spec.states_3di.len() < SYNCMER_BYPASS_QUERY_LEN || total_clusters <= spec.shortlist_gate {
        return None;
    }
    if view.shards().is_empty() {
        return None;
    }
    let mut scored_buckets = Vec::with_capacity(
        spec.expansion_cfg
            .max_total_buckets
            .min(pvault_core::search::MAX_3DI_EXPANDED_SYNCMER_BUCKETS),
    );
    expand_3di_open_syncmers_scored(spec.states_3di, spec.expansion_cfg, &mut scored_buckets);
    let frequency_guard = spec
        .frequency_guard
        .unwrap_or_else(|| SyncmerNeighborFrequencyGuard::default_for_corpus(total_clusters));
    let scored_spec = ScoredSyncmerQuerySpec {
        buckets: &scored_buckets,
        query_len: spec.states_3di.len(),
        centroid_len_bounds: spec.centroid_len_bounds,
        excluded_clusters: spec.excluded_clusters,
        shortlist_gate: spec.shortlist_gate,
        frequency_guard,
    };
    query_syncmer_shortlist_from_scored_buckets(view, &scored_spec, index, candidate_seqs)
}

/// Evaluates Stage-0 `SyncmerIndex` shortlisting from a [`SyncmerBatchQuerySpec`], honoring
/// explicit `centroid_len_bounds` when set (`INV-MULTIDOMAIN-QUERY-COVERAGE`).
#[must_use]
pub fn query_syncmer_shortlist_for_spec<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    spec: &SyncmerBatchQuerySpec<'_>,
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> Option<Vec<usize>> {
    let total_clusters = index.num_clusters();
    if spec.query_len < SYNCMER_BYPASS_QUERY_LEN || total_clusters <= spec.shortlist_gate {
        return None;
    }
    let num_shards = view.shards().len();
    if num_shards == 0 {
        return None;
    }
    if spec.buckets.is_empty() {
        // INV-SYNCMER-EMPTY-BUCKETS-2: 0-syncmer queries (e.g., homopolymers) on large vaults
        // return an authoritative empty shortlist rather than `None` to prevent dense fallback.
        return Some(Vec::new());
    }
    let presliced = preslice_bucket_runs_by_shard(view, spec.buckets, num_shards, total_clusters);
    if presliced.is_empty() {
        return Some(Vec::new());
    }
    let (min_centroid_len, max_centroid_len) = spec
        .centroid_len_bounds
        .unwrap_or_else(|| homolog_centroid_len_bounds(spec.query_len));
    let min_syncmer_hits: u8 =
        if spec.buckets.len() >= 12 && total_clusters > SYNCMER_SHARD_CLUSTERS {
            2
        } else {
            1
        };
    let query_ctx = SyncmerShardQueryCtx {
        index,
        candidate_seqs,
        excluded_clusters: spec.excluded_clusters,
        min_syncmer_hits,
        min_centroid_len,
        max_centroid_len,
        q_eff: effective_stage0_query_len(spec.query_len),
    };

    Some(execute_presliced_syncmer_shortlist(
        view,
        &presliced,
        &query_ctx,
        spec.shortlist_gate,
    ))
}

/// Evaluates Stage-0 `SyncmerIndex` shortlisting from pre-extracted (or PSSM-expanded / `State3Di`)
/// deduplicated `query_buckets` with optional `candidate_seqs` and `excluded_clusters` filtering
/// (`INV-PASS2-PSSM-SYNCMER-EXPAND-3` & `INV-P3D-3DI-SYNCMER-SHORTLIST-1`).
#[must_use]
pub fn query_syncmer_shortlist_from_buckets<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    query_buckets: &[SyncmerBucketId],
    query_len: usize,
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
    excluded_clusters: Option<&roaring::RoaringBitmap>,
    shortlist_gate: usize,
) -> Option<Vec<usize>> {
    let spec = SyncmerBatchQuerySpec {
        buckets: query_buckets,
        query_len,
        centroid_len_bounds: None,
        excluded_clusters,
        shortlist_gate,
    };
    query_syncmer_shortlist_for_spec(view, &spec, index, candidate_seqs)
}

/// Evaluates Stage-0 `SyncmerIndex` shortlisting from pre-extracted deduplicated `query_buckets`,
/// returning up to `shortlist_gate` candidate cluster ordinals ordered strictly by
/// `(syncmer_score DESC, cluster_id ASC)` (`INV-P1D-SCORE-RANKED-SHORTLIST-1`).
///
/// Unlike [`query_syncmer_shortlist_from_buckets`] (which sorts winners by ascending `cluster_id`
/// for sequential `mmap` Stage-1 DP sweeps), this preserves exact top-$K$ syncmer score ranking so
/// bounded direct-candidate callers never discard high-ordinal exact hits during prefix truncation.
#[must_use]
pub fn query_syncmer_shortlist_score_ranked_from_buckets<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    query_buckets: &[SyncmerBucketId],
    query_len: usize,
    index: &I,
    shortlist_gate: usize,
) -> Option<Vec<usize>> {
    let total_clusters = index.num_clusters();
    let num_shards = view.shards().len();
    if query_len < SYNCMER_BYPASS_QUERY_LEN
        || total_clusters == 0
        || num_shards == 0
        || shortlist_gate == 0
    {
        return None;
    }
    if query_buckets.is_empty() {
        return Some(Vec::new());
    }
    let presliced = preslice_bucket_runs_by_shard(view, query_buckets, num_shards, total_clusters);
    if presliced.is_empty() {
        return Some(Vec::new());
    }
    let (min_centroid_len, max_centroid_len) = homolog_centroid_len_bounds(query_len);
    let min_syncmer_hits: u8 =
        if query_buckets.len() >= 12 && total_clusters > SYNCMER_SHARD_CLUSTERS {
            2
        } else {
            1
        };
    let query_ctx = SyncmerShardQueryCtx {
        index,
        candidate_seqs: None,
        excluded_clusters: None,
        min_syncmer_hits,
        min_centroid_len,
        max_centroid_len,
        q_eff: effective_stage0_query_len(query_len),
    };
    let selector = execute_presliced_syncmer_selector(view, &presliced, &query_ctx, shortlist_gate);
    Some(
        selector
            .into_page(0, shortlist_gate)
            .into_iter()
            .map(|id| id as usize)
            .collect(),
    )
}

#[must_use]
pub fn query_syncmer_shortlist<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    query: &[pvault_core::types::Residue],
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> Option<Vec<usize>> {
    query_syncmer_shortlist_with_gate(view, query, index, candidate_seqs, SYNCMER_SHORTLIST_GATE)
}

#[must_use]
pub fn query_syncmer_shortlist_with_bounds<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    query: &[pvault_core::types::Residue],
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
    centroid_len_bounds: (u16, u16),
    shortlist_gate: usize,
) -> Option<Vec<usize>> {
    let total_clusters = index.num_clusters();
    if query.len() < SYNCMER_BYPASS_QUERY_LEN || total_clusters <= shortlist_gate {
        return None;
    }
    let mut query_buckets = Vec::with_capacity(query.len());
    extract_open_syncmers_residues(query, &mut query_buckets);
    let spec = SyncmerBatchQuerySpec {
        buckets: &query_buckets,
        query_len: query.len(),
        centroid_len_bounds: Some(centroid_len_bounds),
        excluded_clusters: None,
        shortlist_gate,
    };
    query_syncmer_shortlist_for_spec(view, &spec, index, candidate_seqs)
}

#[must_use]
pub fn query_syncmer_shortlist_with_gate<I: SyncmerClusterIndex + ?Sized>(
    view: SyncmerIndexView<'_>,
    query: &[pvault_core::types::Residue],
    index: &I,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
    shortlist_gate: usize,
) -> Option<Vec<usize>> {
    query_syncmer_shortlist_with_bounds(
        view,
        query,
        index,
        candidate_seqs,
        homolog_centroid_len_bounds(query.len()),
        shortlist_gate,
    )
}

#[inline]
fn intersect_sorted_u16_slices(a: &[u16], b: &[u16], out: &mut Vec<u16>) {
    out.clear();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (va, vb) = (a[i], b[j]);
        match va.cmp(&vb) {
            core::cmp::Ordering::Equal => {
                out.push(va);
                i += 1;
                j += 1;
            }
            core::cmp::Ordering::Less => i += 1,
            core::cmp::Ordering::Greater => j += 1,
        }
    }
}

#[inline]
fn retain_sorted_u16_intersection(acc: &mut Vec<u16>, other: &[u16]) {
    let mut j = 0usize;
    acc.retain(|&v| {
        while j < other.len() && other[j] < v {
            j += 1;
        }
        j < other.len() && other[j] == v
    });
}

struct PrositeStrictAnchorShardCtx<'a> {
    index: &'a PinnedIndexView<'a>,
    pub(super) candidate_seqs: Option<&'a roaring::RoaringBitmap>,
    req_runs: usize,
    min_len_u16: u16,
}

fn emit_prosite_shard_hits(
    ctx: &PrositeStrictAnchorShardCtx<'_>,
    shard_id: usize,
    shard_info: RawSyncmerShardMeta,
    active_local_ids: &[u16],
    out_hits: &mut Vec<ClusterId>,
) {
    if active_local_ids.is_empty() {
        return;
    }
    let shard_base = shard_id * SYNCMER_SHARD_CLUSTERS;
    if active_local_ids.len() > 4
        && matches!(
            evaluate_shard_candidate_gate(
                ctx.index,
                shard_base,
                shard_info.cluster_count() as usize,
                ctx.candidate_seqs,
            ),
            ShardCandidateGate::Empty
        )
    {
        return;
    }

    for &local_cid in active_local_ids {
        let c_idx = shard_base + (local_cid as usize);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "cluster count is bounded by u32::MAX"
        )]
        let Some(cid) = ClusterId::new(c_idx as u32) else {
            continue;
        };
        if let Some(c_len) = ctx.index.cluster_centroid_len(cid)
            && c_len >= ctx.min_len_u16
            && ctx
                .candidate_seqs
                .is_none_or(|bm| bm.range_cardinality(ctx.index.cluster_seq_id_range(cid)) > 0)
        {
            out_hits.push(cid);
        }
    }
}

fn evaluate_prosite_strict_anchor_shard(
    ctx: &PrositeStrictAnchorShardCtx<'_>,
    shard_id: usize,
    shard_info: RawSyncmerShardMeta,
    shard_runs: &[ShardRunSlice<'_>],
    scratch_ids: &mut Vec<u16>,
    out_hits: &mut Vec<ClusterId>,
) {
    if shard_info.max_centroid_len < ctx.min_len_u16 || shard_runs.len() < ctx.req_runs {
        return;
    }

    let active_local_ids: &[u16] = if ctx.req_runs == 1 {
        shard_runs[0].local_ids
    } else {
        let mut min_idx = 0usize;
        let mut second_idx = 1usize;
        if shard_runs[1].local_ids.len() < shard_runs[0].local_ids.len() {
            min_idx = 1;
            second_idx = 0;
        }
        for (idx, r) in shard_runs.iter().enumerate().skip(2) {
            if r.local_ids.len() < shard_runs[min_idx].local_ids.len() {
                second_idx = min_idx;
                min_idx = idx;
            } else if r.local_ids.len() < shard_runs[second_idx].local_ids.len() {
                second_idx = idx;
            }
        }
        intersect_sorted_u16_slices(
            shard_runs[min_idx].local_ids,
            shard_runs[second_idx].local_ids,
            scratch_ids,
        );
        for (idx, r) in shard_runs.iter().enumerate() {
            if scratch_ids.is_empty() {
                break;
            }
            if idx != min_idx && idx != second_idx {
                retain_sorted_u16_intersection(scratch_ids, r.local_ids);
            }
        }
        scratch_ids.as_slice()
    };
    emit_prosite_shard_hits(ctx, shard_id, shard_info, active_local_ids, out_hits);
}

fn evaluate_prosite_disjunctive_anchor_shard(
    ctx: &PrositeStrictAnchorShardCtx<'_>,
    shard_id: usize,
    shard_info: RawSyncmerShardMeta,
    shard_runs: &[ShardRunSlice<'_>],
    scratch_ids: &mut Vec<u16>,
    out_hits: &mut Vec<ClusterId>,
) {
    if shard_info.max_centroid_len < ctx.min_len_u16 || shard_runs.is_empty() {
        return;
    }

    let active_local_ids: &[u16] = if shard_runs.len() == 1 {
        shard_runs[0].local_ids
    } else {
        scratch_ids.clear();
        for r in shard_runs {
            scratch_ids.extend_from_slice(r.local_ids);
        }
        scratch_ids.sort_unstable();
        scratch_ids.dedup();
        scratch_ids.as_slice()
    };
    emit_prosite_shard_hits(ctx, shard_id, shard_info, active_local_ids, out_hits);
}

/// Minimum cluster count (`65,536` = 1 full syncmer shard) before applying the random-access
/// postings-cardinality bailout in [`query_prosite_strict_anchor_clusters`]. Smaller vaults
/// (such as Pfam-A seed and unit tests) stay page-cache-resident and always run exact intersection.
pub const PROSITE_SYNCMER_BAILOUT_MIN_CLUSTERS: usize = 65_536;

/// Single-anchor $O(1)$ pre-scan bailout divisor (`5%` = `1/20` of `num_clusters`): when a
/// PROSITE branch has only `1` strict syncmer anchor and its bucket word slice exceeds `5%`
/// of `num_clusters` on a large vault (`>= 65,536` clusters), random-accessing `CentroidArena`
/// touches `> 71%` of 4 KiB pages and loses to a sequential scan (`INV-MOTIF-SYNCMER-SELECTIVITY-BAILOUT-7`).
pub const PROSITE_SYNCMER_SINGLE_ANCHOR_MAX_DIVISOR: usize = 20;

/// Multi-anchor (`>= 2` anchors) $O(1)$ pre-scan bailout divisor (`25%` = `1/4` of `num_clusters`):
/// if even the smallest anchor bucket exceeds `25%` of `num_clusters`, skip shard intersection.
pub const PROSITE_SYNCMER_MULTI_ANCHOR_MIN_BUCKET_DIVISOR: usize = 4;

/// Post-intersection / post-union candidate bailout divisor (`6.25%` = `1/16` of `num_clusters`):
/// if the surviving candidate cluster count still exceeds `6.25%` of `num_clusters` on a large
/// vault (`>= 65,536` clusters), bail out to sequential scanning to avoid random 4 KiB page faults
/// on multi-tens-of-GB `CentroidArena` corpora (`UniRef30` / `ColabFold` `EnvDB`).
pub const PROSITE_SYNCMER_POST_INTERSECT_MAX_DIVISOR: usize = 16;

/// $O(1)$ pre-scan check estimating whether `strict_anchors` passes the postings-cardinality
/// selectivity gate on `view` (`num_clusters` clusters) (`INV-MOTIF-SYNCMER-SELECTIVITY-BAILOUT-7`).
#[inline]
#[must_use]
pub fn prosite_strict_anchors_within_selectivity_gate(
    view: SyncmerIndexView<'_>,
    strict_anchors: &[SyncmerBucketId],
    num_clusters: usize,
) -> bool {
    if strict_anchors.is_empty() || view.shards().is_empty() {
        return false;
    }
    let min_words = strict_anchors
        .iter()
        .map(|&b| view.bucket_words(b).len())
        .min()
        .unwrap_or(0);
    if min_words == 0 {
        return true;
    }
    if num_clusters >= PROSITE_SYNCMER_BAILOUT_MIN_CLUSTERS {
        let max_words = if strict_anchors.len() == 1 {
            num_clusters / PROSITE_SYNCMER_SINGLE_ANCHOR_MAX_DIVISOR
        } else {
            num_clusters / PROSITE_SYNCMER_MULTI_ANCHOR_MIN_BUCKET_DIVISOR
        };
        if min_words > max_words {
            return false;
        }
    }
    true
}

/// Exact context-free `SyncmerIndex` intersection prefilter for PROSITE patterns that contain
/// `>= 1` strictly context-free (`t = 2`) Open Syncmer anchors.
///
/// Scans only shards with `max_centroid_len >= pattern_min_len` that contain **all** `strict_anchors`
/// (with zero upper centroid length bound and zero `SYNCMER_SHORTLIST_GATE` truncation), returning
/// candidate cluster indices in strictly ascending order — or `None` when the postings-cardinality
/// selectivity gate (`INV-MOTIF-SYNCMER-SELECTIVITY-BAILOUT-7`) advises falling back to a
/// sequential scan on large vaults (`>= 65,536` clusters).
#[must_use]
pub fn query_prosite_strict_anchor_clusters(
    view: SyncmerIndexView<'_>,
    strict_anchors: &[SyncmerBucketId],
    pattern_min_len: usize,
    index: &PinnedIndexView<'_>,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> Option<Vec<ClusterId>> {
    let num_shards = view.shards().len();
    let num_clusters = index.num_clusters();
    if !prosite_strict_anchors_within_selectivity_gate(view, strict_anchors, num_clusters) {
        return None;
    }
    for &b in strict_anchors {
        if view.bucket_words(b).is_empty() {
            return Some(Vec::new());
        }
    }
    let presliced = preslice_bucket_runs_by_shard(view, strict_anchors, num_shards, num_clusters);
    if presliced.is_empty() {
        return Some(Vec::new());
    }

    let shard_ctx = PrositeStrictAnchorShardCtx {
        index,
        candidate_seqs,
        req_runs: strict_anchors.len(),
        min_len_u16: u16::try_from(pattern_min_len).unwrap_or(u16::MAX),
    };
    let shards_meta = view.shards();

    let candidates: Vec<ClusterId> = (0..num_shards)
        .into_par_iter()
        .with_min_len(16)
        .fold(
            || Vec::with_capacity(256),
            |mut out_hits, shard_id| {
                with_tls_syncmer_scratch(|state| {
                    evaluate_prosite_strict_anchor_shard(
                        &shard_ctx,
                        shard_id,
                        shards_meta[shard_id],
                        presliced.shard_runs(shard_id),
                        &mut state.prosite_scratch,
                        &mut out_hits,
                    );
                });
                out_hits
            },
        )
        .reduce(Vec::new, |mut a, mut b| {
            a.append(&mut b);
            a
        });

    if num_clusters >= PROSITE_SYNCMER_BAILOUT_MIN_CLUSTERS
        && candidates.len() > num_clusters / PROSITE_SYNCMER_POST_INTERSECT_MAX_DIVISOR
    {
        return None;
    }

    Some(candidates)
}

/// $O(1)$-per-anchor pre-scan check estimating whether a Tier 1B disjunctive (`OR`) hitting set
/// passes the postings-cardinality selectivity gate (`INV-MOTIF-DISJUNCTIVE-SYNCMER-HITTING-SET-8`,
/// `INV-MOTIF-SYNCMER-SELECTIVITY-BAILOUT-7`).
///
/// Reads only `SyncmerIndexView::bucket_offsets` (zero `postings_words` page faults) and requires
/// the **sum** of bucket word lengths to stay within `5%` (`num_clusters / 20`) on large vaults
/// (`>= 65,536` clusters). An all-empty union (`total_words == 0`) returns `true` for instant 0-hit
/// short-circuiting.
#[inline]
#[must_use]
pub fn prosite_disjunctive_anchors_within_selectivity_gate(
    view: SyncmerIndexView<'_>,
    disjunctive_anchors: &[SyncmerBucketId],
    num_clusters: usize,
) -> bool {
    if disjunctive_anchors.is_empty() || view.shards().is_empty() {
        return false;
    }
    let total_words: usize = disjunctive_anchors
        .iter()
        .map(|&b| view.bucket_words(b).len())
        .fold(0usize, usize::saturating_add);
    if total_words == 0 {
        return true;
    }
    if num_clusters >= PROSITE_SYNCMER_BAILOUT_MIN_CLUSTERS {
        let max_words = num_clusters / PROSITE_SYNCMER_SINGLE_ANCHOR_MAX_DIVISOR;
        if total_words > max_words {
            return false;
        }
    }
    true
}

/// Exact context-free `SyncmerIndex` disjunctive (`OR`) union prefilter for Tier 1B PROSITE
/// branches whose bounded hitting set guarantees every match emits `>= 1` bucket in
/// `disjunctive_anchors` (`INV-MOTIF-DISJUNCTIVE-SYNCMER-HITTING-SET-8`).
///
/// Returns candidate cluster indices in strictly ascending order — or `None` when the
/// postings-cardinality selectivity gate (`INV-MOTIF-SYNCMER-SELECTIVITY-BAILOUT-7`) advises
/// falling back to a sequential scan on large vaults (`>= 65,536` clusters).
#[must_use]
pub fn query_prosite_disjunctive_anchor_clusters(
    view: SyncmerIndexView<'_>,
    disjunctive_anchors: &[SyncmerBucketId],
    pattern_min_len: usize,
    index: &PinnedIndexView<'_>,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> Option<Vec<ClusterId>> {
    let num_shards = view.shards().len();
    let num_clusters = index.num_clusters();
    if !prosite_disjunctive_anchors_within_selectivity_gate(view, disjunctive_anchors, num_clusters)
    {
        return None;
    }
    let non_empty: Vec<SyncmerBucketId> = disjunctive_anchors
        .iter()
        .copied()
        .filter(|&b| !view.bucket_words(b).is_empty())
        .collect();
    if non_empty.is_empty() {
        return Some(Vec::new());
    }

    let presliced = preslice_bucket_runs_by_shard(view, &non_empty, num_shards, num_clusters);
    if presliced.is_empty() {
        return Some(Vec::new());
    }

    let shard_ctx = PrositeStrictAnchorShardCtx {
        index,
        candidate_seqs,
        req_runs: 1,
        min_len_u16: u16::try_from(pattern_min_len).unwrap_or(u16::MAX),
    };
    let shards_meta = view.shards();

    let candidates: Vec<ClusterId> = (0..num_shards)
        .into_par_iter()
        .with_min_len(16)
        .fold(
            || Vec::with_capacity(256),
            |mut out_hits, shard_id| {
                with_tls_syncmer_scratch(|state| {
                    evaluate_prosite_disjunctive_anchor_shard(
                        &shard_ctx,
                        shard_id,
                        shards_meta[shard_id],
                        presliced.shard_runs(shard_id),
                        &mut state.prosite_scratch,
                        &mut out_hits,
                    );
                });
                out_hits
            },
        )
        .reduce(Vec::new, |mut a, mut b| {
            a.append(&mut b);
            a
        });

    if num_clusters >= PROSITE_SYNCMER_BAILOUT_MIN_CLUSTERS
        && candidates.len() > num_clusters / PROSITE_SYNCMER_POST_INTERSECT_MAX_DIVISOR
    {
        return None;
    }

    Some(candidates)
}
