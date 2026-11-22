//! Narrow Environment Trait & Evaluator Handle for the 4-Tier Filter Mini-DSL (`pvault_query::dsl::eval::context`).
//!
//! Decouples `dsl` (query AST, planner, explain, and 4-tier evaluator) from `service::VaultService`
//! so `service` sits strictly above `dsl` in the internal module DAG (`INV-DAG-QUERY-DSL-2`).

use std::sync::Arc;

use pvault_core::types::{Residue, SeqId};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use roaring::RoaringBitmap;

use crate::dsl::ast::{ConstellationSpec, FilterFloatPrecision, PredicatePolarity};
use crate::p3d_join::{P3dJoinEntry, P3dJoinIndex};

/// Narrow read-only execution environment consumed by [`DslEval`] and `dsl::explain`.
pub(crate) trait DslVaultEnv<S: VaultStorage>: Sync {
    fn reader(&self) -> &Arc<VaultReader<S>>;
    fn vault_name(&self) -> Option<&str>;
    fn structure_vault(&self) -> Option<&Arc<StructureVaultReader<LocalP3dMmapStorage>>>;
    fn universe_mask(&self) -> Option<&RoaringBitmap>;
    fn universe_mask_len(&self) -> Option<u64>;
    fn is_coindexed_p3d(&self) -> bool;
    fn requires_p3d_join_sidecar(&self) -> bool;
    fn has_3d_for_seq(&self, seq_id: SeqId) -> bool;
    fn warm_p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex>;
    fn prebuilt_p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex>;
    fn p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex>;
    fn p3d_acc_matches_for_universe<'a>(&'a self, join_idx: &'a P3dJoinIndex) -> &'a RoaringBitmap;
    fn p3d_universe_acc_count(&self, join_idx: &P3dJoinIndex) -> u64;
    fn certify_exempt_p3d_entries_for_seq(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        seq_id: SeqId,
        out: &mut Vec<P3dJoinEntry>,
        scratch_seq: &mut Vec<Residue>,
        scratch_chain: &mut Vec<Residue>,
    );
    fn eval_p3d_constellation_predicates(
        &self,
        candidates: Option<&RoaringBitmap>,
        preds: &[(&ConstellationSpec, PredicatePolarity)],
    ) -> anyhow::Result<RoaringBitmap>;
}

/// Mandatory execution context for [`DslEval`]. Deliberately does NOT implement [`Default`]
/// so nested evaluators (such as `chain(...)` `.p3d.p1d` bridges) cannot silently reset
/// `float_precision` to `Quantized` (`INV-DSL-EVAL-CTX-PROPAGATE-3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct EvalContext {
    pub(crate) float_precision: FilterFloatPrecision,
}

impl EvalContext {
    #[inline]
    #[must_use]
    pub(crate) const fn new(float_precision: FilterFloatPrecision) -> Self {
        Self { float_precision }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn quantized() -> Self {
        Self {
            float_precision: FilterFloatPrecision::Quantized,
        }
    }
}

/// Zero-cost borrowed evaluator handle over any [`DslVaultEnv`] carrying an explicit [`EvalContext`].
pub(crate) struct DslEval<'a, S: VaultStorage, E: DslVaultEnv<S> + ?Sized> {
    pub(crate) env: &'a E,
    pub(crate) ctx: EvalContext,
    _marker: core::marker::PhantomData<fn() -> S>,
}

impl<S: VaultStorage, E: DslVaultEnv<S> + ?Sized> Copy for DslEval<'_, S, E> {}
impl<S: VaultStorage, E: DslVaultEnv<S> + ?Sized> Clone for DslEval<'_, S, E> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, S: VaultStorage, E: DslVaultEnv<S> + ?Sized> DslEval<'a, S, E> {
    #[inline]
    #[must_use]
    pub(crate) const fn new(env: &'a E, ctx: EvalContext) -> Self {
        Self {
            env,
            ctx,
            _marker: core::marker::PhantomData,
        }
    }

    /// Rebinds this evaluator onto a nested environment (such as `.p3d.p1d` inside `chain(...)`)
    /// while preserving `self.ctx` automatically (`INV-DSL-EVAL-CTX-PROPAGATE-3`).
    #[inline]
    #[must_use]
    pub(crate) const fn with_env<S2: VaultStorage, E2: DslVaultEnv<S2> + ?Sized>(
        self,
        env: &E2,
    ) -> DslEval<'_, S2, E2> {
        DslEval {
            env,
            ctx: self.ctx,
            _marker: core::marker::PhantomData,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn float_precision(self) -> FilterFloatPrecision {
        self.ctx.float_precision
    }

    #[inline]
    #[must_use]
    pub(crate) const fn with_float_precision(
        mut self,
        float_precision: FilterFloatPrecision,
    ) -> Self {
        self.ctx.float_precision = float_precision;
        self
    }

    #[inline]
    #[must_use]
    pub(crate) fn reader(self) -> &'a Arc<VaultReader<S>> {
        self.env.reader()
    }

    #[inline]
    #[must_use]
    pub(crate) fn vault_name(self) -> Option<&'a str> {
        self.env.vault_name()
    }

    #[inline]
    #[must_use]
    pub(crate) fn structure_vault(
        self,
    ) -> Option<&'a Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
        self.env.structure_vault()
    }

    #[inline]
    #[must_use]
    pub(crate) fn universe_mask(self) -> Option<&'a RoaringBitmap> {
        self.env.universe_mask()
    }

    #[inline]
    #[must_use]
    pub(crate) fn universe_mask_len(self) -> Option<u64> {
        self.env.universe_mask_len()
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_coindexed_p3d(self) -> bool {
        self.env.is_coindexed_p3d()
    }

    #[inline]
    #[must_use]
    pub(crate) fn requires_p3d_join_sidecar(self) -> bool {
        self.env.requires_p3d_join_sidecar()
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_3d_for_seq(self, seq_id: SeqId) -> bool {
        self.env.has_3d_for_seq(seq_id)
    }

    #[inline]
    #[must_use]
    pub(crate) fn warm_p3d_join_bitmaps(self) -> Option<&'a P3dJoinIndex> {
        self.env.warm_p3d_join_bitmaps()
    }

    #[inline]
    #[must_use]
    pub(crate) fn prebuilt_p3d_join_bitmaps(self) -> Option<&'a P3dJoinIndex> {
        self.env.prebuilt_p3d_join_bitmaps()
    }

    #[inline]
    #[must_use]
    pub(crate) fn p3d_join_bitmaps(self) -> Option<&'a P3dJoinIndex> {
        self.env.p3d_join_bitmaps()
    }

    #[inline]
    #[must_use]
    pub(crate) fn p3d_acc_matches_for_universe(
        self,
        join_idx: &'a P3dJoinIndex,
    ) -> &'a RoaringBitmap {
        self.env.p3d_acc_matches_for_universe(join_idx)
    }

    #[inline]
    #[must_use]
    pub(crate) fn p3d_universe_acc_count(self, join_idx: &P3dJoinIndex) -> u64 {
        self.env.p3d_universe_acc_count(join_idx)
    }

    #[inline]
    pub(crate) fn certify_exempt_p3d_entries_for_seq(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        seq_id: SeqId,
        out: &mut Vec<P3dJoinEntry>,
        scratch_seq: &mut Vec<Residue>,
        scratch_chain: &mut Vec<Residue>,
    ) {
        self.env
            .certify_exempt_p3d_entries_for_seq(p3d, seq_id, out, scratch_seq, scratch_chain);
    }

    #[inline]
    pub(crate) fn eval_p3d_constellation_predicates(
        self,
        candidates: Option<&RoaringBitmap>,
        preds: &[(&ConstellationSpec, PredicatePolarity)],
    ) -> anyhow::Result<RoaringBitmap> {
        self.env
            .eval_p3d_constellation_predicates(candidates, preds)
    }

    #[inline]
    pub(crate) fn clamp_bitmap_to_vault(bm: &mut RoaringBitmap, num_seqs: u32) {
        if bm.max().is_some_and(|max_id| max_id >= num_seqs) {
            bm.remove_range(num_seqs..=u32::MAX);
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn expand_bitmap_to_clusters(self, seed_members: &RoaringBitmap) -> RoaringBitmap {
        self.env.reader().expand_bitmap_to_clusters(seed_members)
    }

    #[inline]
    pub(crate) fn remove_clusters_containing(
        self,
        target: &mut RoaringBitmap,
        seed_members: &RoaringBitmap,
    ) {
        self.env
            .reader()
            .remove_clusters_containing(target, seed_members);
    }
}

#[cfg(test)]
pub(crate) struct ReaderOnlyDslEnv<S: VaultStorage>(pub(crate) Arc<VaultReader<S>>);

#[cfg(test)]
impl<S: VaultStorage> DslVaultEnv<S> for ReaderOnlyDslEnv<S> {
    fn reader(&self) -> &Arc<VaultReader<S>> {
        &self.0
    }

    fn vault_name(&self) -> Option<&str> {
        None
    }

    fn structure_vault(&self) -> Option<&Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
        None
    }

    fn universe_mask(&self) -> Option<&RoaringBitmap> {
        None
    }

    fn universe_mask_len(&self) -> Option<u64> {
        None
    }

    fn is_coindexed_p3d(&self) -> bool {
        false
    }

    fn requires_p3d_join_sidecar(&self) -> bool {
        false
    }

    fn has_3d_for_seq(&self, _seq_id: SeqId) -> bool {
        false
    }

    fn warm_p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex> {
        None
    }

    fn prebuilt_p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex> {
        None
    }

    fn p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex> {
        None
    }

    fn p3d_acc_matches_for_universe<'a>(&'a self, join_idx: &'a P3dJoinIndex) -> &'a RoaringBitmap {
        &join_idx.acc_matches
    }

    fn p3d_universe_acc_count(&self, join_idx: &P3dJoinIndex) -> u64 {
        join_idx.acc_matches.len()
    }

    fn certify_exempt_p3d_entries_for_seq(
        &self,
        _p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        _seq_id: SeqId,
        out: &mut Vec<P3dJoinEntry>,
        _scratch_seq: &mut Vec<Residue>,
        _scratch_chain: &mut Vec<Residue>,
    ) {
        out.clear();
    }

    fn eval_p3d_constellation_predicates(
        &self,
        candidates: Option<&RoaringBitmap>,
        _preds: &[(&ConstellationSpec, PredicatePolarity)],
    ) -> anyhow::Result<RoaringBitmap> {
        Ok(candidates.cloned().unwrap_or_default())
    }
}
