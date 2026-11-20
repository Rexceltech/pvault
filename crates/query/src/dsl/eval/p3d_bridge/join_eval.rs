//! Cached `.p3djoin` and on-the-fly `.p3d` sequence projection evaluators (`pvault_query::dsl::eval::p3d_bridge::join_eval`).

use std::borrow::Cow;
use std::ops::Range;

use pvault_core::predicates::DiscreteBounds;
use pvault_core::types::{P3dChainId, Residue, SeqId, SoaStructure3dView, VaultEntityKind};
use pvault_storage::backend::VaultStorage;
use pvault_storage::metadata::MonotonicRunBitmap;
use pvault_storage::p3d::{LocalP3dMmapStorage, P3dPinnedIndexView, StructureVaultReader};
use rayon::prelude::*;
use roaring::RoaringBitmap;

use crate::dsl::ast::{FieldPredicate, NumericPredicate};
use crate::dsl::eval::context::{DslEval, DslVaultEnv};
use crate::p3d_join::{
    P3dJoinEntries, P3dJoinEntriesView, P3dJoinEntry, P3dJoinIndex, RawSlice3dSummary,
};

use super::bitset::{
    BareP3dPolarity, ChainPassBitset, ColdChainMemo, OnDemandEntryMatcher, P3dPredicateSplit,
    PreEvaluatedEntryMatcher, SliceSummaryPredicateLut, split_bare_p3d_predicate_negation,
};
use super::{P3dBaseGuarantee, P3dCandidateScope};

const PARALLEL_JOIN_PROJECTION_MIN_ENTRIES: usize = 65_536;
const CHAIN_COUNT_POINT_PROBE_MAX_CANDS: u64 = 65_536;
const MAX_SINGLE_PASS_PRED_BATCH: usize = 64;

struct PartitionedBareP3dPreds<'a> {
    pos_hot: Vec<Cow<'a, FieldPredicate>>,
    pos_cold: Vec<Cow<'a, FieldPredicate>>,
    neg_pos: Vec<Cow<'a, FieldPredicate>>,
}

impl<'a> PartitionedBareP3dPreds<'a> {
    fn from_slice(p3d_preds: &'a [&'a FieldPredicate]) -> Self {
        let mut pos_hot = Vec::with_capacity(p3d_preds.len());
        let mut pos_cold = Vec::new();
        let mut neg_pos = Vec::new();
        for &pred in p3d_preds {
            let (pos_pred, polarity) = split_bare_p3d_predicate_negation(pred);
            match polarity {
                BareP3dPolarity::Positive => {
                    if P3dPredicateSplit::is_cold_p3d_predicate(pos_pred.as_ref()) {
                        pos_cold.push(pos_pred);
                    } else {
                        pos_hot.push(pos_pred);
                    }
                }
                BareP3dPolarity::NegatedComplement => {
                    neg_pos.push(pos_pred);
                }
            }
        }
        Self {
            pos_hot,
            pos_cold,
            neg_pos,
        }
    }

    #[inline]
    fn has_positive(&self) -> bool {
        !self.pos_hot.is_empty() || !self.pos_cold.is_empty()
    }
}

struct CachedJoinEvalCtx<'a> {
    p3d: &'a StructureVaultReader<LocalP3dMmapStorage>,
    p3d_view: &'a P3dPinnedIndexView<'a>,
    soa: &'a SoaStructure3dView<'a>,
    join_idx: &'a P3dJoinIndex,
    slice_summaries: Option<&'a [RawSlice3dSummary]>,
}

impl<S: VaultStorage, E: DslVaultEnv<S> + ?Sized> DslEval<'_, S, E> {
    pub(crate) fn eval_fused_p3d_predicates(
        self,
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
        self,
        candidates: Option<&RoaringBitmap>,
        p3d_preds: &[&FieldPredicate],
        guarantee: P3dBaseGuarantee,
    ) -> RoaringBitmap {
        if candidates.is_some_and(RoaringBitmap::is_empty) || p3d_preds.is_empty() {
            return RoaringBitmap::new();
        }
        let Some(p3d) = self.structure_vault() else {
            return self.eval_standalone_1d_p3d_fallback(candidates, p3d_preds);
        };
        let parts = PartitionedBareP3dPreds::from_slice(p3d_preds);
        if self.is_coindexed_p3d() {
            return self.eval_coindexed_p3d_predicates(p3d, candidates, &parts);
        }
        if self.requires_p3d_join_sidecar() {
            let Some(join_idx) = self.p3d_join_bitmaps() else {
                return self.empty_p3d_result(candidates, &parts);
            };
            return self.eval_fused_p3d_predicates_cached_join(
                p3d, join_idx, candidates, &parts, guarantee,
            );
        }
        self.eval_exempt_vault_p3d_fallback(p3d, candidates, &parts)
    }

    fn empty_p3d_result(
        self,
        candidates: Option<&RoaringBitmap>,
        parts: &PartitionedBareP3dPreds<'_>,
    ) -> RoaringBitmap {
        if parts.has_positive() {
            RoaringBitmap::new()
        } else {
            candidates
                .cloned()
                .unwrap_or_else(|| self.full_universe_bitmap())
        }
    }

    fn eval_standalone_1d_p3d_fallback(
        self,
        candidates: Option<&RoaringBitmap>,
        p3d_preds: &[&FieldPredicate],
    ) -> RoaringBitmap {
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
            _ => matches!(
                split_bare_p3d_predicate_negation(pred).1,
                BareP3dPolarity::NegatedComplement
            ),
        });
        if all_match {
            candidates
                .cloned()
                .unwrap_or_else(|| self.full_universe_bitmap())
        } else {
            RoaringBitmap::new()
        }
    }

    fn eval_fused_p3d_predicates_cached_join(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        join_idx: &P3dJoinIndex,
        base: Option<&RoaringBitmap>,
        parts: &PartitionedBareP3dPreds<'_>,
        guarantee: P3dBaseGuarantee,
    ) -> RoaringBitmap {
        let p3d_view = p3d.index_view();
        if p3d_view.header().num_chains == 0 {
            return self.empty_p3d_result(base, parts);
        }
        let soa = p3d_view.soa_3d();
        let slice_summaries = (self.reader().entity_kind() == VaultEntityKind::DomainSlice)
            .then(|| join_idx.slice_summaries())
            .flatten()
            .filter(|s| s.len() == join_idx.seq_to_chain.len());
        let ctx = CachedJoinEvalCtx {
            p3d,
            p3d_view: &p3d_view,
            soa: &soa,
            join_idx,
            slice_summaries,
        };

        let mut running: Option<RoaringBitmap> = None;
        let mut cur_guarantee = guarantee;

        if !parts.pos_hot.is_empty() {
            let next =
                self.eval_positive_hot_preds_cached_join(&ctx, base, &parts.pos_hot, cur_guarantee);
            if next.is_empty() {
                return RoaringBitmap::new();
            }
            running = Some(next);
            cur_guarantee = P3dBaseGuarantee::KnownAccMatchesSubset;
        }

        for cold_pred in &parts.pos_cold {
            let cand = running.as_ref().or(base);
            let next = self.eval_single_cold_positive_cached_join(
                &ctx,
                cand,
                cold_pred.as_ref(),
                cur_guarantee,
            );
            if next.is_empty() {
                return RoaringBitmap::new();
            }
            running = Some(next);
            cur_guarantee = P3dBaseGuarantee::KnownAccMatchesSubset;
        }

        if parts.neg_pos.is_empty() {
            return running.unwrap_or_default();
        }

        let mut out = running
            .or_else(|| base.cloned())
            .unwrap_or_else(|| self.full_universe_bitmap());
        for neg_inner in &parts.neg_pos {
            if out.is_empty() {
                break;
            }
            let pos_hits = if P3dPredicateSplit::is_cold_p3d_predicate(neg_inner.as_ref()) {
                self.eval_single_cold_positive_cached_join(
                    &ctx,
                    Some(&out),
                    neg_inner.as_ref(),
                    cur_guarantee,
                )
            } else {
                self.eval_positive_hot_preds_cached_join(
                    &ctx,
                    Some(&out),
                    std::slice::from_ref(neg_inner),
                    cur_guarantee,
                )
            };
            out -= &pos_hits;
        }
        out
    }

    fn eval_positive_hot_preds_cached_join(
        self,
        ctx: &CachedJoinEvalCtx<'_>,
        base: Option<&RoaringBitmap>,
        pos_hot: &[Cow<'_, FieldPredicate>],
        guarantee: P3dBaseGuarantee,
    ) -> RoaringBitmap {
        let Some(scope) = P3dCandidateScope::resolve(self, base, ctx.join_idx, guarantee) else {
            return RoaringBitmap::new();
        };
        let stats = Some(ctx.p3d.column_stats());
        let cof_view = Some(ctx.soa.cofactor_sub_arena());
        let num_chains = ctx.p3d_view.header().num_chains;

        let mut ordered: Vec<&FieldPredicate> = pos_hot.iter().map(Cow::as_ref).collect();
        if ordered.len() > 1 {
            ordered.sort_by_cached_key(|&p| {
                let single = [p];
                P3dPredicateSplit::from_slice(&single, stats)
                    .estimate_survival(stats, cof_view, num_chains)
                    .est_hot_survival_permille
            });
        }

        let use_slices = ctx.slice_summaries.is_some();
        let any_slice_pred = use_slices
            && ordered
                .iter()
                .any(|p| SliceSummaryPredicateLut::try_compile(p).is_some());

        // Single-chain vault or single-predicate fast path: when every protein has at most 1 chain
        // OR only a single positive `.p3d` predicate is evaluated (and no slice-local summary
        // override applies), per-protein AND == single-chain fused AND with zero overhead.
        if (!ctx.join_idx.has_multi_chain_seqs || ordered.len() == 1) && !any_slice_pred {
            let split = P3dPredicateSplit::from_slice(&ordered, stats);
            return eval_coupled_split_cached_join(ctx, &scope, &split);
        }

        let mut current_bm: Option<RoaringBitmap> = None;
        let mut cur_guarantee = guarantee;
        for chunk in ordered.chunks(MAX_SINGLE_PASS_PRED_BATCH) {
            let cand = current_bm.as_ref().or(base);
            let Some(chunk_scope) =
                P3dCandidateScope::resolve(self, cand, ctx.join_idx, cur_guarantee)
            else {
                return RoaringBitmap::new();
            };
            let next = eval_positive_hot_batch_single_pass(ctx, &chunk_scope, chunk);
            if next.is_empty() {
                return RoaringBitmap::new();
            }
            current_bm = Some(next);
            cur_guarantee = P3dBaseGuarantee::KnownAccMatchesSubset;
        }
        current_bm.unwrap_or_default()
    }

    fn eval_single_cold_positive_cached_join(
        self,
        ctx: &CachedJoinEvalCtx<'_>,
        base: Option<&RoaringBitmap>,
        cold_pred: &FieldPredicate,
        guarantee: P3dBaseGuarantee,
    ) -> RoaringBitmap {
        let Some(scope) = P3dCandidateScope::resolve(self, base, ctx.join_idx, guarantee) else {
            return RoaringBitmap::new();
        };
        let preds = [cold_pred];
        let split = P3dPredicateSplit::from_slice(&preds, Some(ctx.p3d.column_stats()));
        eval_coupled_split_cached_join(ctx, &scope, &split)
    }

    fn eval_coindexed_p3d_predicates(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        candidates: Option<&RoaringBitmap>,
        parts: &PartitionedBareP3dPreds<'_>,
    ) -> RoaringBitmap {
        let p3d_view = p3d.index_view();
        let soa = p3d_view.soa_3d();
        let num_chains = soa.num_chains();
        if num_chains == 0 {
            return self.empty_p3d_result(candidates, parts);
        }

        let mut running = if parts.has_positive() {
            let pos_refs: Vec<&FieldPredicate> = parts
                .pos_hot
                .iter()
                .chain(parts.pos_cold.iter())
                .map(Cow::as_ref)
                .collect();
            eval_coindexed_positive_slice(p3d, &p3d_view, &soa, candidates, &pos_refs)
        } else {
            candidates
                .cloned()
                .unwrap_or_else(|| self.full_universe_bitmap())
        };

        for neg_inner in &parts.neg_pos {
            if running.is_empty() {
                break;
            }
            let pos_ref = [neg_inner.as_ref()];
            let pos_hits =
                eval_coindexed_positive_slice(p3d, &p3d_view, &soa, Some(&running), &pos_ref);
            running -= &pos_hits;
        }
        running
    }

    fn eval_exempt_vault_p3d_fallback(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        candidates: Option<&RoaringBitmap>,
        parts: &PartitionedBareP3dPreds<'_>,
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
        let stats = Some(p3d.column_stats());
        let pos_refs: Vec<&FieldPredicate> = parts
            .pos_hot
            .iter()
            .chain(parts.pos_cold.iter())
            .map(Cow::as_ref)
            .collect();
        let neg_refs: Vec<&FieldPredicate> = parts.neg_pos.iter().map(Cow::as_ref).collect();
        let pos_splits: Vec<P3dPredicateSplit<'_>> = (0..pos_refs.len())
            .map(|i| P3dPredicateSplit::from_slice(&pos_refs[i..=i], stats))
            .collect();
        let neg_splits: Vec<P3dPredicateSplit<'_>> = (0..neg_refs.len())
            .map(|i| P3dPredicateSplit::from_slice(&neg_refs[i..=i], stats))
            .collect();

        let mut run_entries = Vec::new();
        let mut scratch_seq: Vec<Residue> = Vec::new();
        let mut scratch_chain: Vec<Residue> = Vec::new();
        let mut refined = MonotonicRunBitmap::new();

        for raw_id in base {
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            self.certify_exempt_p3d_entries_for_seq(
                p3d,
                seq_id,
                &mut run_entries,
                &mut scratch_seq,
                &mut scratch_chain,
            );
            if run_entries.is_empty() {
                if pos_splits.is_empty() {
                    refined.push_monotonic(raw_id);
                }
                continue;
            }
            let pos_ok = pos_splits.iter().all(|sp| {
                run_entries
                    .iter()
                    .any(|e| sp.matches_single_chain(p3d, &p3d_view, &soa, e.chain_id))
            });
            if !pos_ok {
                continue;
            }
            let neg_ok = neg_splits.iter().all(|sp| {
                !run_entries
                    .iter()
                    .any(|e| sp.matches_single_chain(p3d, &p3d_view, &soa, e.chain_id))
            });
            if neg_ok {
                refined.push_monotonic(raw_id);
            }
        }
        refined.into_bitmap()
    }

    /// Evaluates [`FieldPredicate::ChainCount`] in $O(1)$ / $O(M)$ without full-vault scans
    /// (`INV-CHAIN-COUNT-O1-PARTITION-3`).
    pub(crate) fn eval_chain_count_predicate(
        self,
        np: &NumericPredicate<u32>,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        if candidates.is_some_and(RoaringBitmap::is_empty) {
            return RoaringBitmap::new();
        }
        let matches_0 = np.matches_ord(0);
        let matches_1 = np.matches_ord(1);
        let Some(p3d) = self.structure_vault() else {
            return if matches_0 {
                candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap())
            } else {
                RoaringBitmap::new()
            };
        };
        if self.is_coindexed_p3d() {
            return self.eval_chain_count_coindexed(p3d, candidates, matches_0, matches_1);
        }
        if self.requires_p3d_join_sidecar() {
            let Some(join_idx) = self.p3d_join_bitmaps() else {
                return if matches_0 {
                    candidates
                        .cloned()
                        .unwrap_or_else(|| self.full_universe_bitmap())
                } else {
                    RoaringBitmap::new()
                };
            };
            return self
                .eval_chain_count_cached_join(join_idx, np, candidates, matches_0, matches_1);
        }
        self.eval_chain_count_exempt(p3d, np, candidates)
    }

    fn eval_chain_count_coindexed(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        candidates: Option<&RoaringBitmap>,
        matches_0: bool,
        matches_1: bool,
    ) -> RoaringBitmap {
        let num_chains = u32::try_from(p3d.index_view().header().num_chains).unwrap_or(u32::MAX);
        let num_seqs = self.reader().metadata().num_seqs();
        if num_chains >= num_seqs {
            return if matches_1 {
                candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap())
            } else {
                RoaringBitmap::new()
            };
        }
        let mut base = candidates
            .cloned()
            .unwrap_or_else(|| self.full_universe_bitmap());
        match (matches_0, matches_1) {
            (true, true) => base,
            (false, false) => RoaringBitmap::new(),
            (false, true) => {
                base.remove_range(num_chains..=u32::MAX);
                base
            }
            (true, false) => {
                base.remove_range(0..num_chains);
                base
            }
        }
    }

    fn eval_chain_count_cached_join(
        self,
        join_idx: &P3dJoinIndex,
        np: &NumericPredicate<u32>,
        candidates: Option<&RoaringBitmap>,
        matches_0: bool,
        matches_1: bool,
    ) -> RoaringBitmap {
        if let Some(cands) = candidates
            && cands.len() <= CHAIN_COUNT_POINT_PROBE_MAX_CANDS
        {
            let mut out = MonotonicRunBitmap::new();
            for raw_id in cands {
                if let Some(sid) = SeqId::new(raw_id)
                    && np.matches_ord(join_idx.chain_count(sid))
                {
                    out.push_monotonic(raw_id);
                }
            }
            return out.into_bitmap();
        }

        let univ_acc = self.p3d_acc_matches_for_universe(join_idx);
        let ge2_bounds = np.exact_discrete_bounds(2, u32::MAX);

        // O(1) short-circuit for `chain_count = 0` (`has_3d = false`) and `chain_count >= 1` (`has_3d = true`).
        if matches_0 && !matches_1 && matches!(ge2_bounds, DiscreteBounds::Empty) {
            return match candidates {
                Some(c) => c - univ_acc,
                None => self.full_universe_bitmap() - univ_acc,
            };
        }
        if !matches_0
            && matches_1
            && matches!(
                ge2_bounds,
                DiscreteBounds::Interval {
                    min: 2,
                    max: u32::MAX
                }
            )
        {
            return match candidates {
                Some(c) => c & univ_acc,
                None => univ_acc.clone(),
            };
        }

        // Collect strictly the multi-chain subset (`chain_count >= 2`) whose predicate result
        // differs from `matches_1` (`m_fail` when `matches_1`, `m_pass` when `!matches_1`).
        let multi_diff = collect_multi_chain_diff_bitmap(
            join_idx,
            np,
            matches_1,
            self.universe_mask(),
            ge2_bounds,
        );

        match (matches_0, matches_1) {
            (false, false) => match candidates {
                Some(c) => c & &multi_diff,
                None => multi_diff,
            },
            (false, true) => match candidates {
                Some(c) => (c & univ_acc) - &multi_diff,
                None => univ_acc - &multi_diff,
            },
            (true, true) => {
                let base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                base - &multi_diff
            }
            (true, false) => match candidates {
                Some(c) => (c - univ_acc) | (c & &multi_diff),
                None => (self.full_universe_bitmap() - univ_acc) | multi_diff,
            },
        }
    }

    fn eval_chain_count_exempt(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        np: &NumericPredicate<u32>,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let owned_universe;
        let base = if let Some(b) = candidates {
            b
        } else {
            owned_universe = self.full_universe_bitmap();
            &owned_universe
        };
        let mut run_entries = Vec::new();
        let mut scratch_seq = Vec::new();
        let mut scratch_chain = Vec::new();
        let mut out = MonotonicRunBitmap::new();
        for raw_id in base {
            if let Some(sid) = SeqId::new(raw_id) {
                self.certify_exempt_p3d_entries_for_seq(
                    p3d,
                    sid,
                    &mut run_entries,
                    &mut scratch_seq,
                    &mut scratch_chain,
                );
                let cnt = u32::try_from(run_entries.len()).unwrap_or(u32::MAX);
                if np.matches_ord(cnt) {
                    out.push_monotonic(raw_id);
                }
            }
        }
        out.into_bitmap()
    }
}

fn collect_multi_chain_diff_bitmap(
    join_idx: &P3dJoinIndex,
    np: &NumericPredicate<u32>,
    matches_1: bool,
    umask: Option<&RoaringBitmap>,
    ge2_bounds: DiscreteBounds<u32>,
) -> RoaringBitmap {
    if !join_idx.has_multi_chain_seqs {
        return RoaringBitmap::new();
    }
    if (!matches_1 && matches!(ge2_bounds, DiscreteBounds::Empty))
        || (matches_1
            && matches!(
                ge2_bounds,
                DiscreteBounds::Interval {
                    min: 2,
                    max: u32::MAX
                }
            ))
    {
        return RoaringBitmap::new();
    }

    let mut out = MonotonicRunBitmap::new();
    if let Some((seq_ids, counts)) = join_idx.multi_chain_entries() {
        for (&raw_id, &cnt) in seq_ids.iter().zip(counts.iter()) {
            if np.matches_ord(cnt) != matches_1 && umask.is_none_or(|u| u.contains(raw_id)) {
                out.push_monotonic(raw_id);
            }
        }
        return out.into_bitmap();
    }

    // Legacy v8 `.p3djoin` fallback: single streaming run-length scan over `seq_to_chain`.
    let mut emit_run = |raw_id: u32, run_len: u32| {
        if run_len >= 2
            && np.matches_ord(run_len) != matches_1
            && umask.is_none_or(|u| u.contains(raw_id))
        {
            out.push_monotonic(raw_id);
        }
    };
    let mut cur_seq: Option<u32> = None;
    let mut cur_len: u32 = 0;
    match join_idx.seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(entries) => {
            for e in entries {
                if cur_seq == Some(e.pvault_seq_id) {
                    cur_len = cur_len.saturating_add(1);
                } else {
                    if let Some(prev) = cur_seq {
                        emit_run(prev, cur_len);
                    }
                    cur_seq = Some(e.pvault_seq_id);
                    cur_len = 1;
                }
            }
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            for &ch in chunks {
                let raw_id = P3dJoinEntry::seq_id_from_le_chunk(ch);
                if cur_seq == Some(raw_id) {
                    cur_len = cur_len.saturating_add(1);
                } else {
                    if let Some(prev) = cur_seq {
                        emit_run(prev, cur_len);
                    }
                    cur_seq = Some(raw_id);
                    cur_len = 1;
                }
            }
        }
    }
    if let Some(prev) = cur_seq {
        emit_run(prev, cur_len);
    }
    out.into_bitmap()
}

fn eval_coindexed_positive_slice(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    p3d_view: &P3dPinnedIndexView<'_>,
    soa: &SoaStructure3dView<'_>,
    candidates: Option<&RoaringBitmap>,
    pos_preds: &[&FieldPredicate],
) -> RoaringBitmap {
    let split = P3dPredicateSplit::from_slice(pos_preds, Some(p3d.column_stats()));
    if let Some(base) = candidates
        && base.len() < 4_096
    {
        let mut refined = MonotonicRunBitmap::new();
        for raw_id in base {
            if let Some(cid) = P3dChainId::new(raw_id)
                && split.matches_single_chain(p3d, p3d_view, soa, cid)
            {
                refined.push_monotonic(raw_id);
            }
        }
        return refined.into_bitmap();
    }
    let bs = ChainPassBitset::from_split(p3d, p3d_view, soa, &split, true);
    let matched = bs.into_roaring_bitmap(soa.num_chains());
    if let Some(base) = candidates {
        base & &matched
    } else {
        matched
    }
}

/// Projects a fully pre-evaluated `ChainPassBitset` back to `.pvault` `SeqId`s via `.p3djoin`
/// using parallel Roaring-container-aligned projection (or selective gallop when narrow).
pub(super) fn project_chain_bitset_to_seqs(
    join_idx: &P3dJoinIndex,
    scope: &P3dCandidateScope<'_>,
    bs: &ChainPassBitset,
) -> RoaringBitmap {
    if bs.is_empty() {
        return RoaringBitmap::new();
    }
    let seq_to_chain = &join_idx.seq_to_chain;
    match scope {
        P3dCandidateScope::AllAccMatches => project_all_acc_matches_pre_evaluated(seq_to_chain, bs),
        P3dCandidateScope::ConstrainedWith3d(cands) => {
            let k = cands.len();
            let m = u64::try_from(seq_to_chain.len()).unwrap_or(u64::MAX);
            if k < 4_096 && k.saturating_mul(16) < m {
                return gallop_project_chain_bitset(seq_to_chain, cands.as_ref(), bs);
            }
            if let (Some(min_seq), Some(max_seq)) = (cands.min(), cands.max()) {
                let projected = project_seq_range_pre_evaluated(seq_to_chain, bs, min_seq, max_seq);
                if contiguous_acc_matches_bounds(&join_idx.acc_matches, cands.as_ref()).is_some() {
                    return projected;
                }
                return projected & cands.as_ref();
            }
            RoaringBitmap::new()
        }
    }
}

fn gallop_project_chain_bitset(
    seq_to_chain: &P3dJoinEntries,
    candidates_with_3d: &RoaringBitmap,
    bs: &ChainPassBitset,
) -> RoaringBitmap {
    let mut cursor = 0usize;
    let mut out = MonotonicRunBitmap::new();
    match seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(entries) => {
            for raw_id in candidates_with_3d {
                let rem = &entries[cursor..];
                if rem.is_empty() {
                    break;
                }
                cursor += P3dJoinEntries::gallop_find_decoded_slice(rem, raw_id);
                let start = cursor;
                while cursor < entries.len() && entries[cursor].pvault_seq_id == raw_id {
                    cursor += 1;
                }
                if entries[start..cursor]
                    .iter()
                    .any(|e| bs.test_pre_evaluated(e.chain_id))
                {
                    out.push_monotonic(raw_id);
                }
            }
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            for raw_id in candidates_with_3d {
                let rem = &chunks[cursor..];
                if rem.is_empty() {
                    break;
                }
                cursor += P3dJoinEntries::gallop_find_raw_chunks(rem, raw_id);
                let start = cursor;
                while cursor < chunks.len()
                    && P3dJoinEntry::seq_id_from_le_chunk(chunks[cursor]) == raw_id
                {
                    cursor += 1;
                }
                if chunks[start..cursor].iter().any(|&ch| {
                    P3dJoinEntry::from_le_bytes(ch)
                        .is_some_and(|e| bs.test_pre_evaluated(e.chain_id))
                }) {
                    out.push_monotonic(raw_id);
                }
            }
        }
    }
    out.into_bitmap()
}

fn eval_coupled_split_cached_join(
    ctx: &CachedJoinEvalCtx<'_>,
    scope: &P3dCandidateScope<'_>,
    split: &P3dPredicateSplit<'_>,
) -> RoaringBitmap {
    let num_chains = ctx.p3d_view.header().num_chains;
    let seq_to_chain = &ctx.join_idx.seq_to_chain;
    match scope {
        P3dCandidateScope::AllAccMatches => {
            let eager_cold = split.cold_ss_preds.is_empty()
                || (seq_to_chain.len() as u64).saturating_mul(4) >= num_chains;
            let mut bs =
                ChainPassBitset::from_split(ctx.p3d, ctx.p3d_view, ctx.soa, split, eager_cold);
            if bs.is_fully_pre_evaluated() {
                project_all_acc_matches_pre_evaluated(seq_to_chain, &bs)
            } else {
                let mut out = MonotonicRunBitmap::new();
                let mut last_matched: Option<u32> = None;
                for idx in 0..seq_to_chain.len() {
                    let Some(e) = seq_to_chain.entry_at(idx) else {
                        continue;
                    };
                    let raw_id = e.pvault_seq_id;
                    if last_matched != Some(raw_id)
                        && bs.test(ctx.p3d, ctx.p3d_view, ctx.soa, split, e.chain_id)
                    {
                        last_matched = Some(raw_id);
                        out.push_monotonic(raw_id);
                    }
                }
                out.into_bitmap()
            }
        }
        P3dCandidateScope::ConstrainedWith3d(candidates_with_3d) => {
            let eager_cold = split.cold_ss_preds.is_empty()
                || scope.candidate_count(ctx.join_idx).saturating_mul(2) >= num_chains;
            let mut bitset = if split.should_pre_evaluate_bitset(num_chains, ctx.join_idx, scope) {
                Some(ChainPassBitset::from_split(
                    ctx.p3d,
                    ctx.p3d_view,
                    ctx.soa,
                    split,
                    eager_cold,
                ))
            } else {
                None
            };
            if let Some(ref bs) = bitset
                && bs.is_fully_pre_evaluated()
                && let (Some(min_seq), Some(max_seq)) =
                    (candidates_with_3d.min(), candidates_with_3d.max())
            {
                let projected = project_seq_range_pre_evaluated(seq_to_chain, bs, min_seq, max_seq);
                if contiguous_acc_matches_bounds(
                    &ctx.join_idx.acc_matches,
                    candidates_with_3d.as_ref(),
                )
                .is_some()
                {
                    return projected;
                }
                return projected & candidates_with_3d.as_ref();
            }
            project_constrained_with_3d(
                ctx.p3d,
                ctx.p3d_view,
                ctx.soa,
                split,
                seq_to_chain,
                candidates_with_3d.as_ref(),
                &mut bitset,
            )
        }
    }
}

fn eval_positive_hot_batch_single_pass(
    ctx: &CachedJoinEvalCtx<'_>,
    scope: &P3dCandidateScope<'_>,
    preds: &[&FieldPredicate],
) -> RoaringBitmap {
    debug_assert!(!preds.is_empty() && preds.len() <= MAX_SINGLE_PASS_PRED_BATCH);
    let use_slices = ctx.slice_summaries.is_some();
    let mut on_demand = Vec::with_capacity(preds.len());
    let mut num_chain_preds = 0u64;
    for &p in preds {
        let Some(m) = OnDemandEntryMatcher::compile_positive(p, use_slices) else {
            return RoaringBitmap::new();
        };
        if m.is_always_false() {
            return RoaringBitmap::new();
        }
        if !matches!(m, OnDemandEntryMatcher::SliceSummary(_)) {
            num_chain_preds += 1;
        }
        on_demand.push(m);
    }

    // Selective on-demand gallop path (`INV-P3D-BIDIRECTIONAL-CROSSOVER`):
    // avoids scanning `0..num_chains` or the full `seq_to_chain` range when candidates are selective.
    if let P3dCandidateScope::ConstrainedWith3d(cands) = scope {
        let k = cands.len();
        let c_ondemand = P3dPredicateSplit::ondemand_probe_cache_lines(ctx.join_idx, k, false);
        let num_chains = ctx.p3d_view.header().num_chains;
        let pre_eval_cost = if num_chain_preds > 0 {
            num_chains.div_ceil(2)
        } else {
            u64::try_from(ctx.join_idx.seq_to_chain.len()).unwrap_or(u64::MAX) / 4
        };
        if c_ondemand < pre_eval_cost {
            return gallop_on_demand_matchers(
                ctx.soa,
                &ctx.join_idx.seq_to_chain,
                ctx.slice_summaries,
                cands.as_ref(),
                &on_demand,
            );
        }
    }

    let any_slice_in_batch = on_demand
        .iter()
        .any(|m| matches!(m, OnDemandEntryMatcher::SliceSummary(_)));
    if !any_slice_in_batch {
        return eval_positive_hot_batch_chain_bitsets(ctx, scope, preds);
    }
    eval_positive_hot_batch_slice_summaries(ctx, scope, preds, on_demand)
}

fn eval_positive_hot_batch_chain_bitsets(
    ctx: &CachedJoinEvalCtx<'_>,
    scope: &P3dCandidateScope<'_>,
    preds: &[&FieldPredicate],
) -> RoaringBitmap {
    let stats = Some(ctx.p3d.column_stats());
    let bitsets: Vec<ChainPassBitset> = if preds.len() == 2 {
        let (bs0, bs1) = rayon::join(
            || {
                let s0 = P3dPredicateSplit::from_slice(&preds[0..1], stats);
                ChainPassBitset::from_split(ctx.p3d, ctx.p3d_view, ctx.soa, &s0, true)
            },
            || {
                let s1 = P3dPredicateSplit::from_slice(&preds[1..2], stats);
                ChainPassBitset::from_split(ctx.p3d, ctx.p3d_view, ctx.soa, &s1, true)
            },
        );
        vec![bs0, bs1]
    } else {
        preds
            .par_iter()
            .map(|&p| {
                let single = [p];
                let split = P3dPredicateSplit::from_slice(&single, stats);
                ChainPassBitset::from_split(ctx.p3d, ctx.p3d_view, ctx.soa, &split, true)
            })
            .collect()
    };
    if bitsets.iter().any(ChainPassBitset::is_empty) {
        return RoaringBitmap::new();
    }
    project_chain_bitsets_batch(ctx.join_idx, scope, &bitsets)
}

fn eval_positive_hot_batch_slice_summaries(
    ctx: &CachedJoinEvalCtx<'_>,
    scope: &P3dCandidateScope<'_>,
    preds: &[&FieldPredicate],
    on_demand: Vec<OnDemandEntryMatcher<'_>>,
) -> RoaringBitmap {
    let stats = Some(ctx.p3d.column_stats());
    let mut matchers = Vec::with_capacity(preds.len());
    for (p, od) in preds.iter().zip(on_demand) {
        match od {
            OnDemandEntryMatcher::SliceSummary(lut) => {
                matchers.push(PreEvaluatedEntryMatcher::SliceSummary(lut));
            }
            OnDemandEntryMatcher::SoaHot(_) | OnDemandEntryMatcher::Cofactor { .. } => {
                let single = [*p];
                let split = P3dPredicateSplit::from_slice(&single, stats);
                let bs = ChainPassBitset::from_split(ctx.p3d, ctx.p3d_view, ctx.soa, &split, true);
                if bs.is_empty() {
                    return RoaringBitmap::new();
                }
                matchers.push(PreEvaluatedEntryMatcher::ChainBitset(bs));
            }
        }
    }

    match scope {
        P3dCandidateScope::AllAccMatches => project_pre_evaluated_matchers_range(
            &ctx.join_idx.seq_to_chain,
            ctx.slice_summaries,
            &matchers,
            0..ctx.join_idx.seq_to_chain.len(),
        ),
        P3dCandidateScope::ConstrainedWith3d(cands) => {
            let Some((min_seq, max_seq)) = cands.min().zip(cands.max()) else {
                return RoaringBitmap::new();
            };
            let range = find_seq_entry_range(&ctx.join_idx.seq_to_chain, min_seq, max_seq);
            let projected = project_pre_evaluated_matchers_range(
                &ctx.join_idx.seq_to_chain,
                ctx.slice_summaries,
                &matchers,
                range,
            );
            if contiguous_acc_matches_bounds(&ctx.join_idx.acc_matches, cands.as_ref()).is_some() {
                projected
            } else {
                projected & cands.as_ref()
            }
        }
    }
}

fn project_chain_bitsets_batch(
    join_idx: &P3dJoinIndex,
    scope: &P3dCandidateScope<'_>,
    bitsets: &[ChainPassBitset],
) -> RoaringBitmap {
    if let [bs] = bitsets {
        return project_chain_bitset_to_seqs(join_idx, scope, bs);
    }
    let seq_to_chain = &join_idx.seq_to_chain;
    match scope {
        P3dCandidateScope::AllAccMatches => {
            project_chain_bitsets_range(seq_to_chain, bitsets, 0..seq_to_chain.len())
        }
        P3dCandidateScope::ConstrainedWith3d(cands) => {
            let Some((min_seq, max_seq)) = cands.min().zip(cands.max()) else {
                return RoaringBitmap::new();
            };
            let range = find_seq_entry_range(seq_to_chain, min_seq, max_seq);
            let projected = project_chain_bitsets_range(seq_to_chain, bitsets, range);
            if contiguous_acc_matches_bounds(&join_idx.acc_matches, cands.as_ref()).is_some() {
                projected
            } else {
                projected & cands.as_ref()
            }
        }
    }
}

fn project_chain_bitsets_range(
    seq_to_chain: &P3dJoinEntries,
    bitsets: &[ChainPassBitset],
    range: Range<usize>,
) -> RoaringBitmap {
    if range.is_empty() {
        return RoaringBitmap::new();
    }
    match seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(decoded) => {
            let sub = &decoded[range];
            if sub.len() >= PARALLEL_JOIN_PROJECTION_MIN_ENTRIES {
                let ranges = partition_decoded_ranges_by_roaring_container(sub);
                if ranges.len() > 1 {
                    return ranges
                        .into_par_iter()
                        .map(|r| project_decoded_slice_bitsets(&sub[r], bitsets))
                        .reduce(
                            RoaringBitmap::new,
                            pvault_storage::reader::merge_disjoint_roaring_pair,
                        );
                }
            }
            project_decoded_slice_bitsets(sub, bitsets)
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            let sub = &chunks[range];
            if sub.len() >= PARALLEL_JOIN_PROJECTION_MIN_ENTRIES {
                let ranges = partition_raw_ranges_by_roaring_container(sub);
                if ranges.len() > 1 {
                    return ranges
                        .into_par_iter()
                        .map(|r| project_raw_slice_bitsets(&sub[r], bitsets))
                        .reduce(
                            RoaringBitmap::new,
                            pvault_storage::reader::merge_disjoint_roaring_pair,
                        );
                }
            }
            project_raw_slice_bitsets(sub, bitsets)
        }
    }
}

fn project_decoded_slice_bitsets(
    slice: &[P3dJoinEntry],
    bitsets: &[ChainPassBitset],
) -> RoaringBitmap {
    if let [bs0, bs1] = bitsets {
        return project_decoded_slice_two_bitsets(slice, bs0, bs1);
    }
    let target_mask = target_mask_for_len(bitsets.len());
    let mut out = MonotonicRunBitmap::new();
    let mut i = 0usize;
    while i < slice.len() {
        let e0 = slice[i];
        let raw_id = e0.pvault_seq_id;
        let next = i + 1;
        if next == slice.len() || slice[next].pvault_seq_id != raw_id {
            if bitsets.iter().all(|bs| bs.test_pre_evaluated(e0.chain_id)) {
                out.push_monotonic(raw_id);
            }
            i = next;
            continue;
        }
        let run_start = i;
        i = next + 1;
        while i < slice.len() && slice[i].pvault_seq_id == raw_id {
            i += 1;
        }
        let mut seen_mask = 0u64;
        for e in &slice[run_start..i] {
            for (m_idx, bs) in bitsets.iter().enumerate() {
                let bit = 1u64 << m_idx;
                if (seen_mask & bit) == 0 && bs.test_pre_evaluated(e.chain_id) {
                    seen_mask |= bit;
                }
            }
            if seen_mask == target_mask {
                out.push_monotonic(raw_id);
                break;
            }
        }
    }
    out.into_bitmap()
}

fn project_decoded_slice_two_bitsets(
    slice: &[P3dJoinEntry],
    bs0: &ChainPassBitset,
    bs1: &ChainPassBitset,
) -> RoaringBitmap {
    let mut out = MonotonicRunBitmap::new();
    let mut i = 0usize;
    while i < slice.len() {
        let e0 = slice[i];
        let raw_id = e0.pvault_seq_id;
        let next = i + 1;
        if next == slice.len() || slice[next].pvault_seq_id != raw_id {
            if bs0.test_pre_evaluated(e0.chain_id) && bs1.test_pre_evaluated(e0.chain_id) {
                out.push_monotonic(raw_id);
            }
            i = next;
            continue;
        }
        let mut seen0 = bs0.test_pre_evaluated(e0.chain_id);
        let mut seen1 = bs1.test_pre_evaluated(e0.chain_id);
        i = next;
        while i < slice.len() && slice[i].pvault_seq_id == raw_id {
            if !(seen0 && seen1) {
                let cid = slice[i].chain_id;
                if !seen0 {
                    seen0 = bs0.test_pre_evaluated(cid);
                }
                if !seen1 {
                    seen1 = bs1.test_pre_evaluated(cid);
                }
            }
            i += 1;
        }
        if seen0 && seen1 {
            out.push_monotonic(raw_id);
        }
    }
    out.into_bitmap()
}

fn project_raw_slice_bitsets(slice: &[[u8; 16]], bitsets: &[ChainPassBitset]) -> RoaringBitmap {
    if let [bs0, bs1] = bitsets {
        return project_raw_slice_two_bitsets(slice, bs0, bs1);
    }
    let target_mask = target_mask_for_len(bitsets.len());
    let mut out = MonotonicRunBitmap::new();
    let mut i = 0usize;
    while i < slice.len() {
        let ch0 = slice[i];
        let raw_id = P3dJoinEntry::seq_id_from_le_chunk(ch0);
        let next = i + 1;
        if next == slice.len() || P3dJoinEntry::seq_id_from_le_chunk(slice[next]) != raw_id {
            if P3dJoinEntry::from_le_bytes(ch0)
                .is_some_and(|e| bitsets.iter().all(|bs| bs.test_pre_evaluated(e.chain_id)))
            {
                out.push_monotonic(raw_id);
            }
            i = next;
            continue;
        }
        let run_start = i;
        i = next + 1;
        while i < slice.len() && P3dJoinEntry::seq_id_from_le_chunk(slice[i]) == raw_id {
            i += 1;
        }
        let mut seen_mask = 0u64;
        for &ch in &slice[run_start..i] {
            let Some(e) = P3dJoinEntry::from_le_bytes(ch) else {
                continue;
            };
            for (m_idx, bs) in bitsets.iter().enumerate() {
                let bit = 1u64 << m_idx;
                if (seen_mask & bit) == 0 && bs.test_pre_evaluated(e.chain_id) {
                    seen_mask |= bit;
                }
            }
            if seen_mask == target_mask {
                out.push_monotonic(raw_id);
                break;
            }
        }
    }
    out.into_bitmap()
}

fn project_raw_slice_two_bitsets(
    slice: &[[u8; 16]],
    bs0: &ChainPassBitset,
    bs1: &ChainPassBitset,
) -> RoaringBitmap {
    let mut out = MonotonicRunBitmap::new();
    let mut i = 0usize;
    while i < slice.len() {
        let ch0 = slice[i];
        let raw_id = P3dJoinEntry::seq_id_from_le_chunk(ch0);
        let next = i + 1;
        if next == slice.len() || P3dJoinEntry::seq_id_from_le_chunk(slice[next]) != raw_id {
            if P3dJoinEntry::from_le_bytes(ch0).is_some_and(|e| {
                bs0.test_pre_evaluated(e.chain_id) && bs1.test_pre_evaluated(e.chain_id)
            }) {
                out.push_monotonic(raw_id);
            }
            i = next;
            continue;
        }
        let (mut seen0, mut seen1) = P3dJoinEntry::from_le_bytes(ch0).map_or((false, false), |e| {
            (
                bs0.test_pre_evaluated(e.chain_id),
                bs1.test_pre_evaluated(e.chain_id),
            )
        });
        i = next;
        while i < slice.len() && P3dJoinEntry::seq_id_from_le_chunk(slice[i]) == raw_id {
            if !(seen0 && seen1)
                && let Some(e) = P3dJoinEntry::from_le_bytes(slice[i])
            {
                if !seen0 {
                    seen0 = bs0.test_pre_evaluated(e.chain_id);
                }
                if !seen1 {
                    seen1 = bs1.test_pre_evaluated(e.chain_id);
                }
            }
            i += 1;
        }
        if seen0 && seen1 {
            out.push_monotonic(raw_id);
        }
    }
    out.into_bitmap()
}

#[inline]
fn target_mask_for_len(len: usize) -> u64 {
    if len >= 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    }
}

fn gallop_on_demand_matchers(
    soa: &SoaStructure3dView<'_>,
    seq_to_chain: &P3dJoinEntries,
    summaries: Option<&[RawSlice3dSummary]>,
    candidates_with_3d: &RoaringBitmap,
    matchers: &[OnDemandEntryMatcher<'_>],
) -> RoaringBitmap {
    let target_mask = target_mask_for_len(matchers.len());
    let mut cursor = 0usize;
    let mut refined = MonotonicRunBitmap::new();

    match seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(entries) => {
            for raw_id in candidates_with_3d {
                let rem = &entries[cursor..];
                if rem.is_empty() {
                    break;
                }
                cursor += P3dJoinEntries::gallop_find_decoded_slice(rem, raw_id);
                let start = cursor;
                while cursor < entries.len() && entries[cursor].pvault_seq_id == raw_id {
                    cursor += 1;
                }
                if run_matches_on_demand_decoded(
                    soa,
                    entries,
                    summaries,
                    start..cursor,
                    matchers,
                    target_mask,
                ) {
                    refined.push_monotonic(raw_id);
                }
            }
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            for raw_id in candidates_with_3d {
                let rem = &chunks[cursor..];
                if rem.is_empty() {
                    break;
                }
                cursor += P3dJoinEntries::gallop_find_raw_chunks(rem, raw_id);
                let start = cursor;
                while cursor < chunks.len()
                    && P3dJoinEntry::seq_id_from_le_chunk(chunks[cursor]) == raw_id
                {
                    cursor += 1;
                }
                if run_matches_on_demand_raw(
                    soa,
                    chunks,
                    summaries,
                    start..cursor,
                    matchers,
                    target_mask,
                ) {
                    refined.push_monotonic(raw_id);
                }
            }
        }
    }
    refined.into_bitmap()
}

#[inline]
fn run_matches_on_demand_decoded(
    soa: &SoaStructure3dView<'_>,
    entries: &[P3dJoinEntry],
    summaries: Option<&[RawSlice3dSummary]>,
    run: Range<usize>,
    matchers: &[OnDemandEntryMatcher<'_>],
    target_mask: u64,
) -> bool {
    let run_len = run.end.saturating_sub(run.start);
    if run_len == 0 {
        return false;
    }
    if run_len == 1 {
        let idx = run.start;
        let cid = entries[idx].chain_id;
        return matchers
            .iter()
            .all(|m| m.matches_entry(soa, cid, idx, summaries));
    }
    // Check most-selective matcher (`matchers[0]`) across the run first; if no chain passes it,
    // short-circuit immediately without touching any remaining predicate columns.
    let Some(first_hit_offset) = run
        .clone()
        .position(|idx| matchers[0].matches_entry(soa, entries[idx].chain_id, idx, summaries))
    else {
        return false;
    };
    let mut seen_mask = 1u64;
    if seen_mask == target_mask {
        return true;
    }
    let hit_idx = run.start + first_hit_offset;
    for idx in (hit_idx..run.end).chain(run.start..hit_idx) {
        let cid = entries[idx].chain_id;
        for (m_idx, m) in matchers.iter().enumerate().skip(1) {
            let bit = 1u64 << m_idx;
            if (seen_mask & bit) == 0 && m.matches_entry(soa, cid, idx, summaries) {
                seen_mask |= bit;
            }
        }
        if seen_mask == target_mask {
            return true;
        }
    }
    false
}

#[inline]
fn run_matches_on_demand_raw(
    soa: &SoaStructure3dView<'_>,
    chunks: &[[u8; 16]],
    summaries: Option<&[RawSlice3dSummary]>,
    run: Range<usize>,
    matchers: &[OnDemandEntryMatcher<'_>],
    target_mask: u64,
) -> bool {
    let run_len = run.end.saturating_sub(run.start);
    if run_len == 0 {
        return false;
    }
    if run_len == 1 {
        let idx = run.start;
        let Some(e) = P3dJoinEntry::from_le_bytes(chunks[idx]) else {
            return false;
        };
        return matchers
            .iter()
            .all(|m| m.matches_entry(soa, e.chain_id, idx, summaries));
    }
    let Some(first_hit_offset) = run.clone().position(|idx| {
        P3dJoinEntry::from_le_bytes(chunks[idx])
            .is_some_and(|e| matchers[0].matches_entry(soa, e.chain_id, idx, summaries))
    }) else {
        return false;
    };
    let mut seen_mask = 1u64;
    if seen_mask == target_mask {
        return true;
    }
    let hit_idx = run.start + first_hit_offset;
    for idx in (hit_idx..run.end).chain(run.start..hit_idx) {
        let Some(e) = P3dJoinEntry::from_le_bytes(chunks[idx]) else {
            continue;
        };
        for (m_idx, m) in matchers.iter().enumerate().skip(1) {
            let bit = 1u64 << m_idx;
            if (seen_mask & bit) == 0 && m.matches_entry(soa, e.chain_id, idx, summaries) {
                seen_mask |= bit;
            }
        }
        if seen_mask == target_mask {
            return true;
        }
    }
    false
}

fn find_seq_entry_range(seq_to_chain: &P3dJoinEntries, min_seq: u32, max_seq: u32) -> Range<usize> {
    match seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(decoded) => {
            let start = decoded.partition_point(|e| e.pvault_seq_id < min_seq);
            let end = start + decoded[start..].partition_point(|e| e.pvault_seq_id <= max_seq);
            start..end
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            let start =
                chunks.partition_point(|&ch| P3dJoinEntry::seq_id_from_le_chunk(ch) < min_seq);
            let end = start
                + chunks[start..]
                    .partition_point(|&ch| P3dJoinEntry::seq_id_from_le_chunk(ch) <= max_seq);
            start..end
        }
    }
}

fn project_pre_evaluated_matchers_range(
    seq_to_chain: &P3dJoinEntries,
    summaries: Option<&[RawSlice3dSummary]>,
    matchers: &[PreEvaluatedEntryMatcher],
    range: Range<usize>,
) -> RoaringBitmap {
    if range.is_empty() {
        return RoaringBitmap::new();
    }
    let sub_summaries = summaries.map(|s| &s[range.clone()]);
    match seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(decoded) => {
            let sub = &decoded[range];
            if sub.len() >= PARALLEL_JOIN_PROJECTION_MIN_ENTRIES {
                let ranges = partition_decoded_ranges_by_roaring_container(sub);
                if ranges.len() > 1 {
                    return ranges
                        .into_par_iter()
                        .map(|r| {
                            let s_sub = sub_summaries.map(|s| &s[r.clone()]);
                            project_decoded_slice_multi_matchers(&sub[r], s_sub, matchers)
                        })
                        .reduce(
                            RoaringBitmap::new,
                            pvault_storage::reader::merge_disjoint_roaring_pair,
                        );
                }
            }
            project_decoded_slice_multi_matchers(sub, sub_summaries, matchers)
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            let sub = &chunks[range];
            if sub.len() >= PARALLEL_JOIN_PROJECTION_MIN_ENTRIES {
                let ranges = partition_raw_ranges_by_roaring_container(sub);
                if ranges.len() > 1 {
                    return ranges
                        .into_par_iter()
                        .map(|r| {
                            let s_sub = sub_summaries.map(|s| &s[r.clone()]);
                            project_raw_slice_multi_matchers(&sub[r], s_sub, matchers)
                        })
                        .reduce(
                            RoaringBitmap::new,
                            pvault_storage::reader::merge_disjoint_roaring_pair,
                        );
                }
            }
            project_raw_slice_multi_matchers(sub, sub_summaries, matchers)
        }
    }
}

fn project_decoded_slice_multi_matchers(
    slice: &[P3dJoinEntry],
    summaries: Option<&[RawSlice3dSummary]>,
    matchers: &[PreEvaluatedEntryMatcher],
) -> RoaringBitmap {
    let target_mask = target_mask_for_len(matchers.len());
    let mut out = MonotonicRunBitmap::new();
    let mut i = 0usize;
    while i < slice.len() {
        let raw_id = slice[i].pvault_seq_id;
        let run_start = i;
        i += 1;
        while i < slice.len() && slice[i].pvault_seq_id == raw_id {
            i += 1;
        }
        let matched = if i - run_start == 1 {
            let cid = slice[run_start].chain_id;
            matchers
                .iter()
                .all(|m| m.matches_entry(cid, run_start, summaries))
        } else {
            let mut seen_mask = 0u64;
            for (idx, e) in slice[run_start..i].iter().enumerate() {
                let abs_idx = run_start + idx;
                for (m_idx, m) in matchers.iter().enumerate() {
                    let bit = 1u64 << m_idx;
                    if (seen_mask & bit) == 0 && m.matches_entry(e.chain_id, abs_idx, summaries) {
                        seen_mask |= bit;
                    }
                }
                if seen_mask == target_mask {
                    break;
                }
            }
            seen_mask == target_mask
        };
        if matched {
            out.push_monotonic(raw_id);
        }
    }
    out.into_bitmap()
}

fn project_raw_slice_multi_matchers(
    slice: &[[u8; 16]],
    summaries: Option<&[RawSlice3dSummary]>,
    matchers: &[PreEvaluatedEntryMatcher],
) -> RoaringBitmap {
    let target_mask = target_mask_for_len(matchers.len());
    let mut out = MonotonicRunBitmap::new();
    let mut i = 0usize;
    while i < slice.len() {
        let raw_id = P3dJoinEntry::seq_id_from_le_chunk(slice[i]);
        let run_start = i;
        i += 1;
        while i < slice.len() && P3dJoinEntry::seq_id_from_le_chunk(slice[i]) == raw_id {
            i += 1;
        }
        let matched = if i - run_start == 1 {
            P3dJoinEntry::from_le_bytes(slice[run_start]).is_some_and(|e| {
                matchers
                    .iter()
                    .all(|m| m.matches_entry(e.chain_id, run_start, summaries))
            })
        } else {
            let mut seen_mask = 0u64;
            for (idx, &ch) in slice[run_start..i].iter().enumerate() {
                let Some(e) = P3dJoinEntry::from_le_bytes(ch) else {
                    continue;
                };
                let abs_idx = run_start + idx;
                for (m_idx, m) in matchers.iter().enumerate() {
                    let bit = 1u64 << m_idx;
                    if (seen_mask & bit) == 0 && m.matches_entry(e.chain_id, abs_idx, summaries) {
                        seen_mask |= bit;
                    }
                }
                if seen_mask == target_mask {
                    break;
                }
            }
            seen_mask == target_mask
        };
        if matched {
            out.push_monotonic(raw_id);
        }
    }
    out.into_bitmap()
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
        let ranges = partition_decoded_ranges_by_roaring_container(decoded);
        if ranges.len() > 1 {
            return ranges
                .into_par_iter()
                .map(|r| project_seq_to_chain_slice_pre_evaluated(bs, &decoded[r]))
                .reduce(
                    RoaringBitmap::new,
                    pvault_storage::reader::merge_disjoint_roaring_pair,
                );
        }
    }
    project_seq_to_chain_slice_pre_evaluated(bs, decoded)
}

fn project_raw_chunks_entries_pre_evaluated(
    chunks: &[[u8; 16]],
    bs: &ChainPassBitset,
) -> RoaringBitmap {
    if chunks.len() >= PARALLEL_JOIN_PROJECTION_MIN_ENTRIES {
        let ranges = partition_raw_ranges_by_roaring_container(chunks);
        if ranges.len() > 1 {
            return ranges
                .into_par_iter()
                .map(|r| project_raw_chunks_slice_pre_evaluated(bs, &chunks[r]))
                .reduce(
                    RoaringBitmap::new,
                    pvault_storage::reader::merge_disjoint_roaring_pair,
                );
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
    let range = find_seq_entry_range(seq_to_chain, min_seq, max_seq);
    match seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(decoded) => {
            project_decoded_entries_pre_evaluated(&decoded[range], bs)
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            project_raw_chunks_entries_pre_evaluated(&chunks[range], bs)
        }
    }
}

/// Partitions a sorted `seq_to_chain` slice into index ranges aligned strictly on 16-bit Roaring
/// container boundaries (`pvault_seq_id >> 16`) so that each shard constructs disjoint Roaring
/// containers and every `pvault_seq_id`'s contiguous chain run stays inside a single shard.
fn partition_decoded_ranges_by_roaring_container(
    seq_to_chain: &[P3dJoinEntry],
) -> Vec<Range<usize>> {
    let target_shards = (rayon::current_num_threads() * 2).clamp(4, 32);
    let step = seq_to_chain.len().div_ceil(target_shards).max(8_192);
    let mut ranges = Vec::with_capacity(target_shards);
    let mut start = 0usize;
    while start < seq_to_chain.len() {
        let mut end = (start + step).min(seq_to_chain.len());
        if end < seq_to_chain.len() {
            let boundary_container = seq_to_chain[end - 1].pvault_seq_id >> 16;
            end += seq_to_chain[end..]
                .partition_point(|e| (e.pvault_seq_id >> 16) == boundary_container);
        }
        ranges.push(start..end);
        start = end;
    }
    ranges
}

fn partition_raw_ranges_by_roaring_container(chunks: &[[u8; 16]]) -> Vec<Range<usize>> {
    let target_shards = (rayon::current_num_threads() * 2).clamp(4, 32);
    let step = chunks.len().div_ceil(target_shards).max(8_192);
    let mut ranges = Vec::with_capacity(target_shards);
    let mut start = 0usize;
    while start < chunks.len() {
        let mut end = (start + step).min(chunks.len());
        if end < chunks.len() {
            let boundary_container = P3dJoinEntry::seq_id_from_le_chunk(chunks[end - 1]) >> 16;
            end += chunks[end..].partition_point(|&ch| {
                (P3dJoinEntry::seq_id_from_le_chunk(ch) >> 16) == boundary_container
            });
        }
        ranges.push(start..end);
        start = end;
    }
    ranges
}

fn project_constrained_with_3d(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    p3d_view: &P3dPinnedIndexView<'_>,
    soa: &SoaStructure3dView<'_>,
    split: &P3dPredicateSplit<'_>,
    seq_to_chain: &P3dJoinEntries,
    candidates_with_3d: &RoaringBitmap,
    bitset: &mut Option<ChainPassBitset>,
) -> RoaringBitmap {
    let mut cursor = 0usize;
    let mut refined = MonotonicRunBitmap::new();
    let mut cold_memo =
        (!split.cold_ss_preds.is_empty() && bitset.is_none()).then(ColdChainMemo::new);

    match seq_to_chain.view() {
        P3dJoinEntriesView::Decoded(entries) => {
            for raw_id in candidates_with_3d {
                let rem = &entries[cursor..];
                if rem.is_empty() {
                    break;
                }
                cursor += P3dJoinEntries::gallop_find_decoded_slice(rem, raw_id);
                let start = cursor;
                while cursor < entries.len() && entries[cursor].pvault_seq_id == raw_id {
                    cursor += 1;
                }
                if start < cursor
                    && split.matches_chain_ids(
                        p3d,
                        p3d_view,
                        soa,
                        entries[start..cursor].iter().map(|e| e.chain_id),
                        bitset,
                        &mut cold_memo,
                    )
                {
                    refined.push_monotonic(raw_id);
                }
            }
        }
        P3dJoinEntriesView::RawChunks(chunks) => {
            for raw_id in candidates_with_3d {
                let rem = &chunks[cursor..];
                if rem.is_empty() {
                    break;
                }
                cursor += P3dJoinEntries::gallop_find_raw_chunks(rem, raw_id);
                let start = cursor;
                while cursor < chunks.len()
                    && P3dJoinEntry::seq_id_from_le_chunk(chunks[cursor]) == raw_id
                {
                    cursor += 1;
                }
                if start < cursor
                    && split.matches_chain_ids(
                        p3d,
                        p3d_view,
                        soa,
                        chunks[start..cursor]
                            .iter()
                            .filter_map(|&ch| P3dJoinEntry::from_le_bytes(ch).map(|e| e.chain_id)),
                        bitset,
                        &mut cold_memo,
                    )
                {
                    refined.push_monotonic(raw_id);
                }
            }
        }
    }
    refined.into_bitmap()
}

fn project_seq_to_chain_slice_pre_evaluated(
    bs: &ChainPassBitset,
    slice: &[P3dJoinEntry],
) -> RoaringBitmap {
    let mut out = MonotonicRunBitmap::new();
    let mut last_matched: Option<u32> = None;

    for e in slice {
        let raw_id = e.pvault_seq_id;
        if last_matched != Some(raw_id) && bs.test_pre_evaluated(e.chain_id) {
            last_matched = Some(raw_id);
            out.push_monotonic(raw_id);
        }
    }
    out.into_bitmap()
}

fn project_raw_chunks_slice_pre_evaluated(
    bs: &ChainPassBitset,
    slice: &[[u8; 16]],
) -> RoaringBitmap {
    let mut out = MonotonicRunBitmap::new();
    let mut last_matched: Option<u32> = None;

    for &chunk in slice {
        let raw_id = P3dJoinEntry::seq_id_from_le_chunk(chunk);
        if last_matched != Some(raw_id)
            && let Some(e) = P3dJoinEntry::from_le_bytes(chunk)
            && bs.test_pre_evaluated(e.chain_id)
        {
            last_matched = Some(raw_id);
            out.push_monotonic(raw_id);
        }
    }
    out.into_bitmap()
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
            entries.push(P3dJoinEntry::exact_1d_equiv(seq_id, cid0, 0, 100));
            // Add multi-chain runs around container boundaries (65535, 65536, 131071, 131072)
            if matches!(seq_id, 65_535 | 65_536 | 131_071 | 131_072)
                && let Some(cid1) = P3dChainId::new(seq_id + 1)
            {
                entries.push(P3dJoinEntry::exact_1d_equiv(seq_id, cid1, 0, 100));
            }
        }

        let ranges = partition_decoded_ranges_by_roaring_container(&entries);
        assert!(
            ranges.len() >= 2,
            "Expected multiple Roaring container-aligned shards for 150k entries"
        );

        let mut total_len = 0usize;
        for pair in ranges.windows(2) {
            let left = &entries[pair[0].clone()];
            let right = &entries[pair[1].clone()];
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
        for r in &ranges {
            total_len += r.len();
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
            entries.push(P3dJoinEntry::exact_1d_equiv(seq_id, cid, 0, 50));
        }
        let raw_chunks: Vec<[u8; 16]> = entries.iter().map(|e| e.to_le_bytes()).collect();
        for start in 0..entries.len() {
            let rem_e = &entries[start..];
            let rem_r = &raw_chunks[start..];
            for target in [0u32, 5, 6, 8, 9, 10, 25, 26, 50, 100, 500, 1024, 2048, 3000] {
                let expected = rem_e.partition_point(|e| e.pvault_seq_id < target);
                assert_eq!(
                    P3dJoinEntries::gallop_find_decoded_slice(rem_e, target),
                    expected
                );
                assert_eq!(
                    P3dJoinEntries::gallop_find_raw_chunks(rem_r, target),
                    expected
                );
            }
        }
    }

    struct SyntheticJoinChainSpec<'a> {
        acc: &'a str,
        sec: Option<&'a str>,
        residues: Vec<Residue>,
        angles: &'a [(f32, f32, f32)],
        source: pvault_core::types::StructureSource,
        res_hundredths: Option<u16>,
        qual_q: u8,
        cofactor: Option<&'a str>,
    }

    fn push_synthetic_p3d_chain(
        pw: &mut pvault_storage::p3d::StructureVaultWriter,
        spec: SyntheticJoinChainSpec<'_>,
    ) -> anyhow::Result<()> {
        use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
        use pvault_3d::state3di::extract_3di_sequence;
        use pvault_core::types::{CanonicalSpan0, CofactorCode, ExperimentalResolution, TaxId};
        use pvault_storage::p3d::P3dChainInput;

        let atoms = synthesize_ideal_backbone(&spec.residues, spec.angles);
        let frame = AnchoredTorsionFrame::from_cartesian(&spec.residues, &atoms, None)?;
        let span = CanonicalSpan0::from_raw(0, u16::try_from(spec.residues.len())?).unwrap();
        pw.add_chain(P3dChainInput {
            accession: spec.acc.to_owned(),
            secondary_accession: spec.sec.map(str::to_owned),
            description: format!("Chain {}", spec.acc),
            tax_id: TaxId::new(9606),
            residues: spec.residues,
            span,
            resolution: spec
                .res_hundredths
                .and_then(ExperimentalResolution::from_hundredths),
            source: spec.source,
            col0_quality_q: spec.qual_q,
            col1_worst_quality_q: spec.qual_q.saturating_sub(5),
            states_3di: extract_3di_sequence(&atoms),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: spec
                .cofactor
                .and_then(CofactorCode::from_ascii_trimmed)
                .into_iter()
                .collect(),
            cofactor_contact_positions: spec.cofactor.map_or_else(Vec::new, |_| vec![2, 5]),
        })?;
        Ok(())
    }

    struct PerProteinTestFixture {
        _tmp: tempfile::TempDir,
        svc: crate::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
        no_p3d_svc: crate::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    }

    fn populate_per_protein_p3d(
        p3d_path: &std::path::Path,
        residues: &[Residue],
        helix_angles: &[(f32, f32, f32)],
    ) -> anyhow::Result<()> {
        use pvault_core::types::StructureSource;
        use pvault_storage::p3d::StructureVaultWriter;

        let mut pw = StructureVaultWriter::new();
        for (acc, sec, source, res_h, qual_q, cof) in [
            (
                "1AAA_A",
                "P00000_HUMAN",
                StructureSource::WwPdb,
                Some(150),
                40u8,
                Some("ZN"),
            ),
            (
                "AF-P00000-F1",
                "P00000_HUMAN",
                StructureSource::AfdbSwissProt,
                None,
                92,
                Some("MG"),
            ),
            (
                "1AAB_A",
                "P00000_HUMAN",
                StructureSource::WwPdb,
                Some(180),
                48,
                None,
            ),
            (
                "AF-P00001-F1",
                "P00001_HUMAN",
                StructureSource::AfdbSwissProt,
                None,
                85,
                None,
            ),
        ] {
            push_synthetic_p3d_chain(
                &mut pw,
                SyntheticJoinChainSpec {
                    acc,
                    sec: Some(sec),
                    residues: residues.to_vec(),
                    angles: helix_angles,
                    source,
                    res_hundredths: res_h,
                    qual_q,
                    cofactor: cof,
                },
            )?;
        }
        for i in 2..260u32 {
            let sec = format!("P{i:05}_HUMAN");
            let (acc, source, res_h, qual_q, cof) = if i % 2 == 0 {
                (
                    format!("2{i:03}_A"),
                    StructureSource::WwPdb,
                    Some(220),
                    44,
                    (i == 2).then_some("ZN"),
                )
            } else {
                (
                    format!("AF-P{i:05}-F1"),
                    StructureSource::AfdbSwissProt,
                    None,
                    76,
                    None,
                )
            };
            push_synthetic_p3d_chain(
                &mut pw,
                SyntheticJoinChainSpec {
                    acc: &acc,
                    sec: Some(&sec),
                    residues: residues.to_vec(),
                    angles: helix_angles,
                    source,
                    res_hundredths: res_h,
                    qual_q,
                    cofactor: cof,
                },
            )?;
        }
        pw.finish(p3d_path)
    }

    fn build_per_protein_test_fixture() -> anyhow::Result<PerProteinTestFixture> {
        use crate::reader::VaultReader;
        use crate::service::VaultService;
        use pvault_core::types::TopologyMode;
        use pvault_ingest::stockholm::parse_stockholm_stream;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
        use pvault_storage::writer::VaultWriter;
        use std::f32::consts::PI;
        use std::fmt::Write as _;
        use std::io::Cursor;
        use std::sync::Arc;

        let seq_str = "ACDEFGHIKLMNPQRSTVWY";
        let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID PerProtFam\n#=GF AC PF91000.1\n");
        for i in 0..270u32 {
            let _ = writeln!(sto, "P{i:05}_HUMAN {seq_str}");
        }
        sto.push_str("//\n");

        let tmp = tempfile::tempdir()?;
        let pv_path = tmp.path().join("sprot.pvault");
        let p3d_path = tmp.path().join("structures.p3d");
        let mut vw = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
        vw.finish(&pv_path)?;

        let residues: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
        let helix_angles = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); residues.len()];
        populate_per_protein_p3d(&p3d_path, &residues, &helix_angles)?;

        let pv_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);
        let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
            &p3d_path,
        )?)?);
        let svc = VaultService::new(Arc::clone(&pv_reader)).with_structure_vault(p3d_reader);
        let no_p3d_svc = VaultService::new(pv_reader);
        Ok(PerProteinTestFixture {
            _tmp: tmp,
            svc,
            no_p3d_svc,
        })
    }

    #[test]
    fn test_bare_p3d_per_protein_boolean_algebra_and_option_a_negation() -> anyhow::Result<()> {
        use crate::dsl::FilterExpr;

        let fx = build_per_protein_test_fixture()?;
        let eval = |q: &str| {
            fx.svc
                .evaluate_filter_expr(&FilterExpr::parse(q).unwrap())
                .unwrap()
        };

        assert_eq!(
            eval("source = 'pdb' AND source = 'afdb'"),
            eval("source = 'pdb' AND (source = 'afdb' OR seq_id = 999999999)")
        );
        assert_eq!(
            eval("source = 'pdb' AND source = 'afdb'")
                .iter()
                .collect::<Vec<_>>(),
            vec![0]
        );
        assert_eq!(
            eval("plddt >= 80 AND b_factor <= 25"),
            eval("plddt >= 80 AND (b_factor <= 25 OR seq_id = 999999999)")
        );
        assert_eq!(
            eval("plddt >= 80 AND b_factor <= 25")
                .iter()
                .collect::<Vec<_>>(),
            vec![0]
        );
        assert_eq!(
            eval("cofactor = 'ZN' AND cofactor = 'MG'"),
            eval("cofactor = 'ZN' AND (cofactor = 'MG' OR seq_id = 999999999)")
        );
        assert_eq!(
            eval("cofactor = 'ZN' AND cofactor = 'MG'")
                .iter()
                .collect::<Vec<_>>(),
            vec![0]
        );

        assert_eq!(
            eval("NOT (source = 'pdb' AND source = 'afdb')"),
            eval("NOT (source = 'pdb') OR NOT (source = 'afdb')")
        );
        let a = eval("source = 'pdb' AND plddt >= 90");
        let b = eval("source = 'pdb' AND min_plddt >= 70");
        let u_ab = eval("(source = 'pdb' AND plddt >= 90) OR (source = 'pdb' AND min_plddt >= 70)");
        assert!(u_ab.len() <= a.len() + b.len());
        assert_eq!(u_ab, &a | &b);

        assert!(eval("cofactor = 'ZN' AND cofactor != 'ZN'").is_empty());
        assert!(eval("cofactor = 'ZN' AND (cofactor != 'ZN' OR seq_id = 999999999)").is_empty());
        for (neg_q, not_q) in [
            ("cofactor != 'ZN'", "NOT (cofactor = 'ZN')"),
            ("source != 'pdb'", "NOT (source = 'pdb')"),
            ("license != 'cc-by-4.0'", "NOT (license = 'cc-by-4.0')"),
            ("plddt != 85", "NOT (plddt = 85)"),
            ("b_factor != 20.0", "NOT (b_factor = 20.0)"),
            ("resolution != 1.5", "NOT (resolution = 1.5)"),
        ] {
            let neg_bm = eval(neg_q);
            assert_eq!(
                neg_bm,
                eval(not_q),
                "Divergence between '{neg_q}' and '{not_q}'"
            );
            assert!(
                neg_bm.contains(265),
                "'{neg_q}' must include has_3d=false seq 265"
            );
        }

        assert_eq!(
            eval("seq_id = 0 AND source = 'pdb' AND source = 'afdb'")
                .iter()
                .collect::<Vec<_>>(),
            vec![0]
        );
        assert!(eval("seq_id = 0 AND cofactor != 'ZN'").is_empty());
        assert_eq!(
            eval("seq_id = 265 AND cofactor != 'ZN'")
                .iter()
                .collect::<Vec<_>>(),
            vec![265]
        );
        Ok(())
    }

    #[test]
    fn test_chain_count_o1_partition_and_no_p3d_parity() -> anyhow::Result<()> {
        use crate::dsl::FilterExpr;

        let fx = build_per_protein_test_fixture()?;
        let eval = |q: &str| {
            fx.svc
                .evaluate_filter_expr(&FilterExpr::parse(q).unwrap())
                .unwrap()
        };

        let has_3d_true = eval("has_3d = true");
        let has_3d_false = eval("has_3d = false");
        assert_eq!(eval("chain_count = 0"), has_3d_false);
        assert_eq!(eval("chain_count >= 1"), has_3d_true);
        let cc_eq_1 = eval("chain_count = 1");
        let cc_ge_2 = eval("chain_count >= 2");
        assert!((&cc_eq_1 & &cc_ge_2).is_empty());
        assert_eq!(&cc_eq_1 | &cc_ge_2, has_3d_true);
        assert_eq!(cc_ge_2.iter().collect::<Vec<_>>(), vec![0]);
        assert_eq!(eval("chain_count = 3").iter().collect::<Vec<_>>(), vec![0]);
        assert_eq!(eval("chain_count != 1"), eval("NOT (chain_count = 1)"));
        assert_eq!(eval("chain_count != 1"), &has_3d_false | &cc_ge_2);
        assert_eq!(
            eval("seq_id IN (0, 1, 265) AND chain_count != 1")
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 265]
        );

        let eval_no_p3d = |q: &str| {
            fx.no_p3d_svc
                .evaluate_filter_expr(&FilterExpr::parse(q).unwrap())
                .unwrap()
        };
        assert_eq!(eval_no_p3d("chain_count = 0").len(), 270);
        assert!(eval_no_p3d("chain_count >= 1").is_empty());
        assert!(eval_no_p3d("source = 'pdb'").is_empty());
        assert_eq!(eval_no_p3d("source != 'pdb'").len(), 270);
        assert!(eval_no_p3d("chain(source = 'pdb')").is_empty());
        assert_eq!(eval_no_p3d("NOT chain(source = 'pdb')").len(), 270);
        Ok(())
    }

    fn build_domain_slice_fixture() -> anyhow::Result<(
        tempfile::TempDir,
        crate::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    )> {
        use crate::reader::VaultReader;
        use crate::service::VaultService;
        use pvault_core::types::{StructureSource, TopologyMode, VaultEntityKind};
        use pvault_ingest::stockholm::parse_stockholm_stream;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::p3d::{
            LocalP3dMmapStorage, StructureVaultReader, StructureVaultWriter,
        };
        use pvault_storage::writer::VaultWriter;
        use std::f32::consts::PI;
        use std::fmt::Write as _;
        use std::io::Cursor;
        use std::sync::Arc;

        let parent_seq = "A".repeat(120);
        let domain_seq = &parent_seq[74..120];
        let mut sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID SH3_Dom\n#=GF AC PF00018.1\nP00000_HUMAN/75-120 {domain_seq}\n//\n# STOCKHOLM 1.0\n#=GF ID ShortDom\n#=GF AC PF00019.1\n"
        );
        for i in 1..265u32 {
            let _ = writeln!(sto, "P{i:05}_HUMAN/1-20 {}", "A".repeat(20));
        }
        sto.push_str("//\n");

        let tmp = tempfile::tempdir()?;
        let pv_path = tmp.path().join("pfam_dom.pvault");
        let p3d_path = tmp.path().join("structures.p3d");
        let mut vw = VaultWriter::new(TopologyMode::Monolithic);
        vw.set_entity_kind(VaultEntityKind::DomainSlice);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
        vw.finish(&pv_path)?;

        let mut parent_angles = Vec::with_capacity(120);
        parent_angles.resize(74, (-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI));
        parent_angles.resize(120, (-135.0 * PI / 180.0, 135.0 * PI / 180.0, PI));
        let parent_res: Vec<Residue> = parent_seq.bytes().filter_map(Residue::from_ascii).collect();
        let short_res: Vec<Residue> = "A"
            .repeat(20)
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let short_helix = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 20];

        let mut pw = StructureVaultWriter::new();
        push_synthetic_p3d_chain(
            &mut pw,
            SyntheticJoinChainSpec {
                acc: "AF-P00000-F1",
                sec: Some("P00000_HUMAN"),
                residues: parent_res,
                angles: &parent_angles,
                source: StructureSource::AfdbSwissProt,
                res_hundredths: None,
                qual_q: 90,
                cofactor: None,
            },
        )?;
        for i in 1..265u32 {
            let acc = format!("AF-P{i:05}-F1");
            let sec = format!("P{i:05}_HUMAN");
            push_synthetic_p3d_chain(
                &mut pw,
                SyntheticJoinChainSpec {
                    acc: &acc,
                    sec: Some(&sec),
                    residues: short_res.clone(),
                    angles: &short_helix,
                    source: StructureSource::AfdbSwissProt,
                    res_hundredths: None,
                    qual_q: 88,
                    cofactor: None,
                },
            )?;
        }
        pw.finish(&p3d_path)?;

        let pv_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);
        let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
            &p3d_path,
        )?)?);
        Ok((
            tmp,
            VaultService::new(pv_reader).with_structure_vault(p3d_reader),
        ))
    }

    #[test]
    fn test_domain_slice_v9_slice_summaries_vs_parent_chain() -> anyhow::Result<()> {
        use crate::dsl::FilterExpr;

        let (_tmp, svc) = build_domain_slice_fixture()?;
        let join_idx = svc.p3d_join_bitmaps().expect(".p3djoin v9 built");
        assert!(
            join_idx.slice_summaries().is_some(),
            "DomainSlice vault must populate v9 slice_summaries"
        );
        let sh3_sid = svc
            .reader()
            .metadata()
            .lookup_accession("P00000_HUMAN/75-120")
            .expect("P00000_HUMAN/75-120")
            .get();

        let eval = |q: &str| {
            svc.evaluate_filter_expr(&FilterExpr::parse(q).unwrap())
                .unwrap()
        };
        assert!(!eval("helix_pct >= 50").contains(sh3_sid));
        assert!(eval(&format!("seq_id = {sh3_sid} AND helix_pct >= 50")).is_empty());
        assert!(eval(&format!("seq_id = {sh3_sid} AND helix_pct <= 10")).contains(sh3_sid));
        assert!(eval("chain(helix_pct >= 50)").contains(sh3_sid));
        assert_eq!(
            eval(&format!("seq_id = {sh3_sid} AND chain(helix_pct >= 50)"))
                .iter()
                .collect::<Vec<_>>(),
            vec![sh3_sid]
        );
        Ok(())
    }
}
