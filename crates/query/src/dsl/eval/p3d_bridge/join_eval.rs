//! Cached `.p3djoin` and on-the-fly `.p3d` sequence projection evaluators (`pvault_query::dsl::eval::p3d_bridge::join_eval`).

use bytes::Bytes;
use pvault_core::types::{ClusterId, P3dChainId, Residue, SeqHash64, SeqId};
use rayon::prelude::*;
use roaring::RoaringBitmap;

use crate::backend::VaultStorage;
use crate::dsl::ast::FieldPredicate;
use crate::p3d::CrossTableJoinKey;
use crate::reader::CentroidProfile;
use crate::service::{P3dJoinEntries, P3dJoinEntriesView, P3dJoinEntry, VaultService};

use super::bitset::{ChainPassBitset, ColdChainMemo, P3dPredicateSplit};
use super::{P3dBaseGuarantee, P3dCandidateScope};

const PARALLEL_JOIN_PROJECTION_MIN_ENTRIES: usize = 65_536;

impl<S: VaultStorage> VaultService<S> {
    fn eval_fused_p3d_predicates_cached_join(
        &self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        join_idx: &crate::service::P3dJoinIndex,
        base: Option<&RoaringBitmap>,
        p3d_preds: &[&FieldPredicate],
        guarantee: P3dBaseGuarantee,
    ) -> RoaringBitmap {
        let Some(scope) = P3dCandidateScope::resolve(self, base, join_idx, guarantee) else {
            return RoaringBitmap::new();
        };
        let p3d_view = p3d.index_view();
        let num_chains = p3d_view.header().num_chains;
        if num_chains == 0 {
            return RoaringBitmap::new();
        }
        let soa = p3d_view.soa_3d();
        let split = P3dPredicateSplit::from_slice(p3d_preds);
        let seq_to_chain = &join_idx.seq_to_chain;

        match scope {
            P3dCandidateScope::AllAccMatches => {
                let eager_cold = split.cold_ss_preds.is_empty()
                    || (seq_to_chain.len() as u64).saturating_mul(4) >= num_chains;
                let mut bs = ChainPassBitset::from_split(p3d, &soa, &split, eager_cold);
                if bs.is_fully_pre_evaluated() {
                    project_all_acc_matches_pre_evaluated(seq_to_chain, &bs)
                } else {
                    let mut out = RoaringBitmap::new();
                    let mut run_start = 0u32;
                    let mut run_end = 0u32;
                    let mut last_matched: Option<u32> = None;
                    for idx in 0..seq_to_chain.len() {
                        let Some(e) = seq_to_chain.entry_at(idx) else {
                            continue;
                        };
                        let raw_id = e.pvault_seq_id;
                        if last_matched != Some(raw_id) && bs.test(p3d, &soa, &split, e.chain_id) {
                            last_matched = Some(raw_id);
                            append_contiguous_seq_id(
                                &mut out,
                                &mut run_start,
                                &mut run_end,
                                raw_id,
                            );
                        }
                    }
                    if run_start < run_end {
                        flush_contiguous_seq_run(&mut out, run_start, run_end);
                    }
                    out
                }
            }
            P3dCandidateScope::ConstrainedWith3d(ref candidates_with_3d) => {
                let eager_cold = scope.candidate_count(join_idx) >= 32_768;
                let mut bitset = if split.should_pre_evaluate_bitset(num_chains, join_idx, &scope) {
                    Some(ChainPassBitset::from_split(p3d, &soa, &split, eager_cold))
                } else {
                    None
                };
                if let Some(ref bs) = bitset
                    && bs.is_fully_pre_evaluated()
                    && let (Some(min_seq), Some(max_seq)) =
                        (candidates_with_3d.min(), candidates_with_3d.max())
                {
                    let projected =
                        project_seq_range_pre_evaluated(seq_to_chain, bs, min_seq, max_seq);
                    if contiguous_acc_matches_bounds(
                        &join_idx.acc_matches,
                        candidates_with_3d.as_ref(),
                    )
                    .is_some()
                    {
                        return projected;
                    }
                    return projected & candidates_with_3d.as_ref();
                }
                project_constrained_with_3d(
                    p3d,
                    &soa,
                    &split,
                    seq_to_chain,
                    candidates_with_3d.as_ref(),
                    &mut bitset,
                )
            }
        }
    }

    pub(in crate::dsl::eval) fn eval_fused_p3d_predicates(
        &self,
        candidates: Option<&RoaringBitmap>,
        p3d_preds: &[&FieldPredicate],
    ) -> RoaringBitmap {
        self.eval_fused_p3d_predicates_with_guarantee(
            candidates,
            p3d_preds,
            P3dBaseGuarantee::Arbitrary,
        )
    }

    pub(in crate::dsl::eval) fn eval_fused_p3d_predicates_with_guarantee(
        &self,
        candidates: Option<&RoaringBitmap>,
        p3d_preds: &[&FieldPredicate],
        guarantee: P3dBaseGuarantee,
    ) -> RoaringBitmap {
        if candidates.is_some_and(RoaringBitmap::is_empty) || p3d_preds.is_empty() {
            return RoaringBitmap::new();
        }
        let Some(p3d) = self.structure_vault() else {
            // Standalone 1D `.pvault` fallback: if all `p3d_preds` are `FieldPredicate::StructureLicense`,
            // evaluate against the 1D `.pvault` header `LicensePolicy` (`O(1)`).
            let vault_lic = self
                .reader()
                .provenance()
                .license_policy
                .as_borrowed()
                .kind();
            let all_match = p3d_preds.iter().all(|pred| match pred {
                FieldPredicate::StructureLicense { licenses, polarity } => {
                    polarity.apply(licenses.contains(&vault_lic))
                }
                _ => false,
            });
            return if all_match {
                candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap())
            } else {
                RoaringBitmap::new()
            };
        };
        if self.is_coindexed_p3d() {
            return Self::eval_coindexed_p3d_predicates(p3d, candidates, p3d_preds);
        }
        let num_chains = p3d.index_view().header().num_chains;
        let cached_p3d = self.p3d_join_bitmaps();

        if num_chains > 256
            && let Some(join_idx) = cached_p3d
        {
            return self.eval_fused_p3d_predicates_cached_join(
                p3d, join_idx, candidates, p3d_preds, guarantee,
            );
        }

        self.eval_small_vault_p3d_fallback(p3d, cached_p3d, candidates, p3d_preds)
    }

    fn eval_coindexed_p3d_predicates(
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        candidates: Option<&RoaringBitmap>,
        p3d_preds: &[&FieldPredicate],
    ) -> RoaringBitmap {
        let p3d_view = p3d.index_view();
        let soa = p3d_view.soa_3d();
        let split = P3dPredicateSplit::from_slice(p3d_preds);
        if let Some(base) = candidates
            && base.len() < 4_096
        {
            let mut refined = RoaringBitmap::new();
            for raw_id in base {
                if let Some(cid) = P3dChainId::new(raw_id)
                    && split.matches_single_chain(p3d, &soa, cid)
                {
                    refined.insert(raw_id);
                }
            }
            return refined;
        }
        let bs = ChainPassBitset::from_split(p3d, &soa, &split, true);
        let mut matched = RoaringBitmap::new();
        let mut run_start = 0u32;
        let mut run_end = 0u32;
        for (w_idx, &w) in bs.words.iter().enumerate() {
            if w == 0 {
                if run_start < run_end {
                    flush_contiguous_seq_run(&mut matched, run_start, run_end);
                    run_start = 0;
                    run_end = 0;
                }
                continue;
            }
            let base_cid = w_idx * 64;
            let mut rem = w;
            while rem != 0 {
                let bit = rem.trailing_zeros();
                let ones = (rem >> bit).trailing_ones();
                if bit + ones >= 64 {
                    rem = 0;
                } else {
                    rem &= !(((1u64 << ones) - 1) << bit);
                }
                let Ok(start_id) = u32::try_from(base_cid + bit as usize) else {
                    break;
                };
                let end_id = start_id.saturating_add(ones);
                if run_start < run_end && start_id == run_end {
                    run_end = end_id;
                } else {
                    if run_start < run_end {
                        flush_contiguous_seq_run(&mut matched, run_start, run_end);
                    }
                    run_start = start_id;
                    run_end = end_id;
                }
            }
        }
        if run_start < run_end {
            flush_contiguous_seq_run(&mut matched, run_start, run_end);
        }
        if let Some(base) = candidates {
            base & &matched
        } else {
            matched
        }
    }

    fn eval_small_vault_p3d_fallback(
        &self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        cached_p3d: Option<&crate::service::P3dJoinIndex>,
        candidates: Option<&RoaringBitmap>,
        p3d_preds: &[&FieldPredicate],
    ) -> RoaringBitmap {
        let owned_universe;
        let base = if let Some(b) = candidates {
            b
        } else {
            owned_universe = self.full_universe_bitmap();
            &owned_universe
        };

        let p3d_view = p3d.index_view();
        let soa = p3d_view.soa_3d();
        let split = P3dPredicateSplit::from_slice(p3d_preds);
        let mut cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
        let mut seq_scratch: Vec<Residue> = Vec::new();
        let mut refined = RoaringBitmap::new();

        for raw_id in base {
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let Some(entry) = self.reader().seq_entry(seq_id) else {
                continue;
            };
            let mut chain_ids = Vec::new();
            if let Ok(acc) = self.reader().metadata().get_accession(seq_id) {
                chain_ids = p3d.resolve_matching_chain_ids_for_accession(&acc, entry.seq_len);
            }
            if chain_ids.is_empty()
                && cached_p3d.is_some_and(|j| j.chain_lengths.contains(u32::from(entry.seq_len)))
                && self
                    .reader()
                    .decode_sequence_with_cluster_cache(
                        seq_id,
                        &mut cluster_cache,
                        &mut seq_scratch,
                    )
                    .is_ok()
            {
                chain_ids = p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
                    &seq_scratch,
                )));
            }
            if chain_ids.is_empty() {
                continue;
            }
            let matched = chain_ids
                .iter()
                .any(|&cid| split.matches_single_chain(p3d, &soa, cid));
            if matched {
                refined.insert(raw_id);
            }
        }
        refined
    }
}

/// Returns `Some((min_seq, max_seq))` when `candidates_with_3d` (which is already a subset of
/// `acc_matches`) equals the full interval `acc_matches ∩ [min_seq..=max_seq]`, verified in
/// `O(1)` container metadata via `range_cardinality` (`INV-P3D-SLICE-PROJECTION-2`).
#[inline]
fn contiguous_acc_matches_bounds(
    acc_matches: &RoaringBitmap,
    candidates_with_3d: &RoaringBitmap,
) -> Option<(u32, u32)> {
    let min_seq = candidates_with_3d.min()?;
    let max_seq = candidates_with_3d.max()?;
    (acc_matches.range_cardinality(min_seq..=max_seq) == candidates_with_3d.len())
        .then_some((min_seq, max_seq))
}

fn project_decoded_entries_pre_evaluated(
    decoded: &[P3dJoinEntry],
    bs: &ChainPassBitset,
) -> RoaringBitmap {
    if decoded.len() >= PARALLEL_JOIN_PROJECTION_MIN_ENTRIES {
        let slices = partition_seq_to_chain_by_roaring_container(decoded);
        if slices.len() > 1 {
            return slices
                .into_par_iter()
                .map(|slice| project_seq_to_chain_slice_pre_evaluated(bs, slice))
                .reduce(RoaringBitmap::new, |mut a, b| {
                    a |= b;
                    a
                });
        }
    }
    project_seq_to_chain_slice_pre_evaluated(bs, decoded)
}

fn project_raw_chunks_entries_pre_evaluated(
    chunks: &[[u8; 12]],
    bs: &ChainPassBitset,
) -> RoaringBitmap {
    if chunks.len() >= PARALLEL_JOIN_PROJECTION_MIN_ENTRIES {
        let slices = partition_raw_chunks_by_roaring_container(chunks);
        if slices.len() > 1 {
            return slices
                .into_par_iter()
                .map(|slice| project_raw_chunks_slice_pre_evaluated(bs, slice))
                .reduce(RoaringBitmap::new, |mut a, b| {
                    a |= b;
                    a
                });
        }
    }
    project_raw_chunks_slice_pre_evaluated(bs, chunks)
}

fn project_all_acc_matches_pre_evaluated(
    seq_to_chain: &P3dJoinEntries,
    bs: &ChainPassBitset,
) -> RoaringBitmap {
    match seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(decoded) => project_decoded_entries_pre_evaluated(decoded, bs),
        P3dJoinEntriesView::RawChunks(chunks) => {
            project_raw_chunks_entries_pre_evaluated(chunks, bs)
        }
    }
}

fn project_seq_range_pre_evaluated(
    seq_to_chain: &P3dJoinEntries,
    bs: &ChainPassBitset,
    min_seq: u32,
    max_seq: u32,
) -> RoaringBitmap {
    match seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(decoded) => {
            let start = decoded.partition_point(|e| e.pvault_seq_id < min_seq);
            let end = start + decoded[start..].partition_point(|e| e.pvault_seq_id <= max_seq);
            project_decoded_entries_pre_evaluated(&decoded[start..end], bs)
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            let start =
                chunks.partition_point(|&ch| P3dJoinEntry::seq_id_from_le_chunk(ch) < min_seq);
            let end = start
                + chunks[start..]
                    .partition_point(|&ch| P3dJoinEntry::seq_id_from_le_chunk(ch) <= max_seq);
            project_raw_chunks_entries_pre_evaluated(&chunks[start..end], bs)
        }
    }
}

/// Partitions a sorted `seq_to_chain` slice into sub-slices aligned strictly on 16-bit Roaring
/// container boundaries (`pvault_seq_id >> 16`) so that each shard constructs disjoint Roaring
/// containers and every `pvault_seq_id`'s contiguous chain run stays inside a single shard.
fn partition_seq_to_chain_by_roaring_container(
    seq_to_chain: &[P3dJoinEntry],
) -> Vec<&[P3dJoinEntry]> {
    let target_shards = (rayon::current_num_threads() * 2).clamp(4, 32);
    let step = seq_to_chain.len().div_ceil(target_shards).max(8_192);
    let mut slices = Vec::with_capacity(target_shards);
    let mut start = 0usize;
    while start < seq_to_chain.len() {
        let mut end = (start + step).min(seq_to_chain.len());
        if end < seq_to_chain.len() {
            let boundary_container = seq_to_chain[end - 1].pvault_seq_id >> 16;
            end += seq_to_chain[end..]
                .partition_point(|e| (e.pvault_seq_id >> 16) == boundary_container);
        }
        slices.push(&seq_to_chain[start..end]);
        start = end;
    }
    slices
}

fn partition_raw_chunks_by_roaring_container(chunks: &[[u8; 12]]) -> Vec<&[[u8; 12]]> {
    let target_shards = (rayon::current_num_threads() * 2).clamp(4, 32);
    let step = chunks.len().div_ceil(target_shards).max(8_192);
    let mut slices = Vec::with_capacity(target_shards);
    let mut start = 0usize;
    while start < chunks.len() {
        let mut end = (start + step).min(chunks.len());
        if end < chunks.len() {
            let boundary_container = P3dJoinEntry::seq_id_from_le_chunk(chunks[end - 1]) >> 16;
            end += chunks[end..].partition_point(|&ch| {
                (P3dJoinEntry::seq_id_from_le_chunk(ch) >> 16) == boundary_container
            });
        }
        slices.push(&chunks[start..end]);
        start = end;
    }
    slices
}

fn project_constrained_with_3d(
    p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
    soa: &pvault_core::types::SoaStructure3dView<'_>,
    split: &P3dPredicateSplit<'_>,
    seq_to_chain: &P3dJoinEntries,
    candidates_with_3d: &RoaringBitmap,
    bitset: &mut Option<ChainPassBitset>,
) -> RoaringBitmap {
    let mut cursor = 0usize;
    let mut refined = RoaringBitmap::new();
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    let mut cold_memo =
        (!split.cold_ss_preds.is_empty() && bitset.is_none()).then(ColdChainMemo::new);

    match seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(entries) => {
            for raw_id in candidates_with_3d {
                let rem = &entries[cursor..];
                if rem.is_empty() {
                    break;
                }
                cursor += gallop_find_seq_id_decoded(rem, raw_id);
                let start = cursor;
                while cursor < entries.len() && entries[cursor].pvault_seq_id == raw_id {
                    cursor += 1;
                }
                if start < cursor
                    && split.matches_chain_ids(
                        p3d,
                        soa,
                        entries[start..cursor].iter().map(|e| e.chain_id),
                        bitset,
                        &mut cold_memo,
                    )
                {
                    append_contiguous_seq_id(&mut refined, &mut run_start, &mut run_end, raw_id);
                }
            }
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            for raw_id in candidates_with_3d {
                let rem = &chunks[cursor..];
                if rem.is_empty() {
                    break;
                }
                cursor += gallop_find_seq_id_raw(rem, raw_id);
                let start = cursor;
                while cursor < chunks.len()
                    && P3dJoinEntry::seq_id_from_le_chunk(chunks[cursor]) == raw_id
                {
                    cursor += 1;
                }
                if start < cursor
                    && split.matches_chain_ids(
                        p3d,
                        soa,
                        chunks[start..cursor]
                            .iter()
                            .filter_map(|&ch| P3dJoinEntry::from_le_bytes(ch).map(|e| e.chain_id)),
                        bitset,
                        &mut cold_memo,
                    )
                {
                    append_contiguous_seq_id(&mut refined, &mut run_start, &mut run_end, raw_id);
                }
            }
        }
    }
    if run_start < run_end {
        flush_contiguous_seq_run(&mut refined, run_start, run_end);
    }
    refined
}

#[inline]
fn gallop_find_seq_id_decoded(rem: &[P3dJoinEntry], raw_id: u32) -> usize {
    if rem[0].pvault_seq_id >= raw_id {
        return 0;
    }
    let mut step = 1usize;
    let mut lo = 0usize;
    while step < rem.len() && rem[step].pvault_seq_id < raw_id {
        lo = step;
        step <<= 1;
    }
    let hi = step.min(rem.len());
    lo + 1 + rem[lo + 1..hi].partition_point(|e| e.pvault_seq_id < raw_id)
}

#[inline]
fn gallop_find_seq_id_raw(rem: &[[u8; 12]], raw_id: u32) -> usize {
    if P3dJoinEntry::seq_id_from_le_chunk(rem[0]) >= raw_id {
        return 0;
    }
    let mut step = 1usize;
    let mut lo = 0usize;
    while step < rem.len() && P3dJoinEntry::seq_id_from_le_chunk(rem[step]) < raw_id {
        lo = step;
        step <<= 1;
    }
    let hi = step.min(rem.len());
    lo + 1 + rem[lo + 1..hi].partition_point(|&ch| P3dJoinEntry::seq_id_from_le_chunk(ch) < raw_id)
}

#[inline]
fn flush_contiguous_seq_run(out: &mut RoaringBitmap, start: u32, end: u32) {
    if start.saturating_add(1) == end {
        if out.try_push(start).is_err() {
            out.insert(start);
        }
    } else if start < end {
        out.insert_range(start..end);
    }
}

#[inline]
fn append_contiguous_seq_id(
    out: &mut RoaringBitmap,
    run_start: &mut u32,
    run_end: &mut u32,
    raw_id: u32,
) {
    if *run_start < *run_end && raw_id == *run_end {
        *run_end = raw_id.saturating_add(1);
    } else {
        if *run_start < *run_end {
            flush_contiguous_seq_run(out, *run_start, *run_end);
        }
        *run_start = raw_id;
        *run_end = raw_id.saturating_add(1);
    }
}

fn project_seq_to_chain_slice_pre_evaluated(
    bs: &ChainPassBitset,
    slice: &[P3dJoinEntry],
) -> RoaringBitmap {
    let mut out = RoaringBitmap::new();
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    let mut last_matched: Option<u32> = None;

    for e in slice {
        let raw_id = e.pvault_seq_id;
        if last_matched != Some(raw_id) && bs.test_pre_evaluated(e.chain_id) {
            last_matched = Some(raw_id);
            append_contiguous_seq_id(&mut out, &mut run_start, &mut run_end, raw_id);
        }
    }
    if run_start < run_end {
        flush_contiguous_seq_run(&mut out, run_start, run_end);
    }
    out
}

fn project_raw_chunks_slice_pre_evaluated(
    bs: &ChainPassBitset,
    slice: &[[u8; 12]],
) -> RoaringBitmap {
    let mut out = RoaringBitmap::new();
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    let mut last_matched: Option<u32> = None;

    for &chunk in slice {
        let raw_id = P3dJoinEntry::seq_id_from_le_chunk(chunk);
        if last_matched != Some(raw_id)
            && let Some(e) = P3dJoinEntry::from_le_bytes(chunk)
            && bs.test_pre_evaluated(e.chain_id)
        {
            last_matched = Some(raw_id);
            append_contiguous_seq_id(&mut out, &mut run_start, &mut run_end, raw_id);
        }
    }
    if run_start < run_end {
        flush_contiguous_seq_run(&mut out, run_start, run_end);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_seq_to_chain_aligns_strictly_on_roaring_16bit_containers() {
        let mut entries = Vec::with_capacity(160_000);
        for seq_id in 0..150_000u32 {
            let Some(cid0) = P3dChainId::new(seq_id) else {
                continue;
            };
            entries.push(P3dJoinEntry {
                pvault_seq_id: seq_id,
                chain_id: cid0,
                chain_start_0based: 0,
                slice_len: 100,
            });
            // Add multi-chain runs around container boundaries (65535, 65536, 131071, 131072)
            if matches!(seq_id, 65_535 | 65_536 | 131_071 | 131_072)
                && let Some(cid1) = P3dChainId::new(seq_id + 1)
            {
                entries.push(P3dJoinEntry {
                    pvault_seq_id: seq_id,
                    chain_id: cid1,
                    chain_start_0based: 0,
                    slice_len: 100,
                });
            }
        }

        let slices = partition_seq_to_chain_by_roaring_container(&entries);
        assert!(
            slices.len() >= 2,
            "Expected multiple Roaring container-aligned shards for 150k entries"
        );

        let mut total_len = 0usize;
        for pair in slices.windows(2) {
            let left = pair[0];
            let right = pair[1];
            assert!(!left.is_empty() && !right.is_empty());
            let left_last = left.last().unwrap();
            let right_first = right.first().unwrap();
            assert_ne!(
                left_last.pvault_seq_id >> 16,
                right_first.pvault_seq_id >> 16,
                "Adjacent shards must not share a 16-bit Roaring container key"
            );
            assert!(left_last.pvault_seq_id < right_first.pvault_seq_id);
        }
        for s in &slices {
            total_len += s.len();
        }
        assert_eq!(total_len, entries.len());
    }

    #[test]
    fn contiguous_acc_matches_bounds_identifies_prefix_and_rejects_proper_subset() {
        let mut acc = RoaringBitmap::new();
        for id in (10..500u32).step_by(3) {
            acc.insert(id);
        }
        let mut seed_universe = RoaringBitmap::new();
        seed_universe.insert_range(0..200);
        let constrained = &acc & &seed_universe;
        assert_eq!(
            contiguous_acc_matches_bounds(&acc, &constrained),
            Some((10, 199))
        );

        let mut filtered = constrained.clone();
        filtered.remove(100);
        assert_eq!(contiguous_acc_matches_bounds(&acc, &filtered), None);
    }

    #[test]
    fn gallop_find_seq_id_decoded_and_raw_match_partition_point() {
        let mut entries = Vec::new();
        for (i, seq_id) in [5u32, 8, 9, 25, 26, 100, 1024, 2048]
            .into_iter()
            .enumerate()
        {
            let cid = P3dChainId::new(u32::try_from(i).unwrap()).unwrap();
            entries.push(P3dJoinEntry {
                pvault_seq_id: seq_id,
                chain_id: cid,
                chain_start_0based: 0,
                slice_len: 50,
            });
        }
        let raw_chunks: Vec<[u8; 12]> = entries.iter().map(|e| e.to_le_bytes()).collect();
        for start in 0..entries.len() {
            let rem_e = &entries[start..];
            let rem_r = &raw_chunks[start..];
            for target in [0u32, 5, 6, 8, 9, 10, 25, 26, 50, 100, 500, 1024, 2048, 3000] {
                let expected = rem_e.partition_point(|e| e.pvault_seq_id < target);
                assert_eq!(gallop_find_seq_id_decoded(rem_e, target), expected);
                assert_eq!(gallop_find_seq_id_raw(rem_r, target), expected);
            }
        }
    }
}
