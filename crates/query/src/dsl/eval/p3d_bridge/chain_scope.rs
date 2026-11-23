//! Native `P3dChainId`-Space Scoped Evaluator for `FilterExpr::Chain` (`pvault_query::dsl::eval::p3d_bridge::chain_scope`).
//!
//! Evaluates the entire boolean expression tree inside `chain(...)` (`AND`, `OR`, `NOT`, all 16
//! `.p3d` structural fields including `triad`, and all 28 `.p3d.p1d` chain-native 1D fields)
//! directly on parent `.p3d` chains (`SoaStructure3dView` + `.p3d.p1d`, never `slice_summaries()`),
//! projecting surviving `P3dChainId`s back to `.pvault` `SeqId`s once (`INV-DSL-CHAIN-SCOPE-1`).

use std::sync::Arc;

use pvault_3d::{ConstellationSpec, MAX_3D_CONSTELLATION_CANDIDATES};
use pvault_core::types::{P3dChainId, Residue, SeqId, StructureSource, VaultEntityKind};
use pvault_storage::backend::{LocalMmapStorage, VaultStorage};
use pvault_storage::metadata::MonotonicRunBitmap;
use pvault_storage::p3d::{AccessionDomainQuery, LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::reader::VaultReader;
use rayon::prelude::*;
use roaring::RoaringBitmap;

use crate::dsl::ast::{
    ConformationFilter, FieldPredicate, FilterExpr, PredicatePolarity, StringMatchPredicate,
};
use crate::dsl::eval::context::{DslEval, DslVaultEnv};
use crate::p3d_join::{P3dJoinEntry, P3dJoinIndex};

use super::bitset::{ChainPassBitset, P3dPredicateSplit};
use super::constellation_window::{
    BatchChainJoinWindows, ChainConstellationScratch, ChainConstellationTarget,
    FullChainAtomWindow, ProteinJoinAtomWindow, constellation_has_any_anchored_node,
    eval_constellation_in_chain_space,
};
use super::join_eval::project_chain_bitset_to_seqs;
use super::{P3dBaseGuarantee, P3dCandidateScope};

/// Zero-allocation [`DslVaultEnv`] over `p3d.companion_p1d()`, enabling `chain(...)` to reuse
/// the 4-tier SIMD/Syncmer/SoA 1D evaluator without depending on `crate::service`
/// (`INV-DAG-QUERY-DSL-2`).
struct CoindexedP3dEnv<'a> {
    p3d: &'a Arc<StructureVaultReader<LocalP3dMmapStorage>>,
}

impl DslVaultEnv<LocalMmapStorage> for CoindexedP3dEnv<'_> {
    fn reader(&self) -> &Arc<VaultReader<LocalMmapStorage>> {
        self.p3d.companion_p1d()
    }

    fn vault_name(&self) -> Option<&str> {
        None
    }

    fn structure_vault(&self) -> Option<&Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
        Some(self.p3d)
    }

    fn universe_mask(&self) -> Option<&RoaringBitmap> {
        None
    }

    fn universe_mask_len(&self) -> Option<u64> {
        None
    }

    fn is_coindexed_p3d(&self) -> bool {
        true
    }

    fn requires_p3d_join_sidecar(&self) -> bool {
        false
    }

    fn has_3d_for_seq(&self, seq_id: SeqId) -> bool {
        u64::from(seq_id.get()) < self.p3d.index_view().header().num_chains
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
        preds: &[(&ConstellationSpec, PredicatePolarity)],
    ) -> anyhow::Result<RoaringBitmap> {
        let num_chains = u32::try_from(self.p3d.index_view().header().num_chains).unwrap_or(0);
        let owned_u;
        let scope = if let Some(c) = candidates {
            c
        } else {
            owned_u = RoaringBitmap::from_sorted_iter(0..num_chains).unwrap_or_default();
            &owned_u
        };
        let win_ctx = ConstellationWindowCtx {
            parent_reader_kind: VaultEntityKind::FullLengthProtein,
            join_idx: None,
            universe_mask: None,
            exempt_entries: None,
            explicit_domain_s0: &|_| None,
        };
        eval_chain_constellation_batch(self.p3d, &win_ctx, preds, scope)
    }
}

struct ConstellationWindowCtx<'a> {
    parent_reader_kind: VaultEntityKind,
    join_idx: Option<&'a P3dJoinIndex>,
    universe_mask: Option<&'a RoaringBitmap>,
    exempt_entries: Option<&'a [P3dJoinEntry]>,
    explicit_domain_s0: &'a (dyn Fn(SeqId) -> Option<u16> + Sync),
}

struct ChainScopeCtx<'a> {
    p3d: &'a Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    coindexed_eval: DslEval<'a, LocalMmapStorage, CoindexedP3dEnv<'a>>,
    win_ctx: ConstellationWindowCtx<'a>,
}

impl<S: VaultStorage, E: DslVaultEnv<S> + ?Sized> DslEval<'_, S, E> {
    /// Evaluates `FilterExpr::Chain(inner)` natively in `P3dChainId` space and projects surviving
    /// chains once back to `.pvault` `SeqId`s (`INV-DSL-CHAIN-SCOPE-1`).
    pub(crate) fn eval_chain_scope_expr(
        self,
        inner: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        if candidates.is_some_and(RoaringBitmap::is_empty) {
            return Ok(RoaringBitmap::new());
        }
        let Some(p3d) = self.structure_vault() else {
            return Ok(RoaringBitmap::new());
        };
        let num_chains = u32::try_from(p3d.index_view().header().num_chains).unwrap_or(0);
        if num_chains == 0 {
            return Ok(RoaringBitmap::new());
        }

        let reader = self.reader();
        let explicit_domain_s0 = |sid: SeqId| {
            reader
                .metadata()
                .get_accession(sid)
                .ok()
                .and_then(|acc| AccessionDomainQuery::parse(&acc).domain_range_1based)
                .map(|(s1, _)| s1.get() - 1)
        };

        if self.is_coindexed_p3d() {
            let mut scope = candidates
                .cloned()
                .unwrap_or_else(|| self.full_universe_bitmap());
            if scope.max().is_some_and(|m| m >= num_chains) {
                scope.remove_range(num_chains..=u32::MAX);
            }
            if scope.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            let coindexed_env = CoindexedP3dEnv { p3d };
            let ctx = ChainScopeCtx {
                p3d,
                coindexed_eval: self.with_env(&coindexed_env),
                win_ctx: ConstellationWindowCtx {
                    parent_reader_kind: reader.entity_kind(),
                    join_idx: None,
                    universe_mask: None,
                    exempt_entries: None,
                    explicit_domain_s0: &explicit_domain_s0,
                },
            };
            return eval_chain_space_expr(&ctx, inner, &scope);
        }

        if self.requires_p3d_join_sidecar() {
            let Some(join_idx) = self.p3d_join_bitmaps() else {
                return Ok(RoaringBitmap::new());
            };
            let Some(cand_scope) =
                P3dCandidateScope::resolve(self, candidates, join_idx, P3dBaseGuarantee::Arbitrary)
            else {
                return Ok(RoaringBitmap::new());
            };
            let chain_scope = resolve_join_chain_scope(join_idx, &cand_scope, num_chains, inner);
            if chain_scope.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            let coindexed_env = CoindexedP3dEnv { p3d };
            let ctx = ChainScopeCtx {
                p3d,
                coindexed_eval: self.with_env(&coindexed_env),
                win_ctx: ConstellationWindowCtx {
                    parent_reader_kind: reader.entity_kind(),
                    join_idx: Some(join_idx),
                    universe_mask: self.universe_mask(),
                    exempt_entries: None,
                    explicit_domain_s0: &explicit_domain_s0,
                },
            };
            let matched_chains = eval_chain_space_expr(&ctx, inner, &chain_scope)?;
            if matched_chains.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            let bs = ChainPassBitset::from_roaring_bitmap(&matched_chains, num_chains as usize);
            return Ok(project_chain_bitset_to_seqs(join_idx, &cand_scope, &bs));
        }

        self.eval_chain_scope_exempt(p3d, inner, candidates, num_chains, &explicit_domain_s0)
    }

    fn eval_chain_scope_exempt(
        self,
        p3d: &Arc<StructureVaultReader<LocalP3dMmapStorage>>,
        inner: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
        num_chains: u32,
        explicit_domain_s0: &(dyn Fn(SeqId) -> Option<u16> + Sync),
    ) -> anyhow::Result<RoaringBitmap> {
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
        let mut seq_spans: Vec<(u32, usize, usize)> = Vec::new();
        let mut flat_cids: Vec<P3dChainId> = Vec::new();
        let mut chain_scope = RoaringBitmap::new();
        let needs_anchored = expr_contains_anchored_constellation(inner);
        let mut exempt_entries: Vec<P3dJoinEntry> = Vec::new();
        for raw_id in base {
            let Some(sid) = SeqId::new(raw_id) else {
                continue;
            };
            self.certify_exempt_p3d_entries_for_seq(
                p3d,
                sid,
                &mut run_entries,
                &mut scratch_seq,
                &mut scratch_chain,
            );
            if !run_entries.is_empty() {
                let start = flat_cids.len();
                for &e in &run_entries {
                    if e.chain_id.get() < num_chains {
                        chain_scope.insert(e.chain_id.get());
                        flat_cids.push(e.chain_id);
                        if needs_anchored {
                            exempt_entries.push(e);
                        }
                    }
                }
                let end = flat_cids.len();
                if end > start {
                    seq_spans.push((raw_id, start, end));
                }
            }
        }
        if chain_scope.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        // Preserve Boolean Subset Monotonicity (`eval(A AND chain(triad = T_B)) == eval(A) ∩ eval(chain(triad = T_B))`)
        // on chimeric chains in exempt vaults: when `candidates` narrowed `base`, collect all
        // remaining vault sequences joined to `chain_scope` so anchored triads see every partner span.
        if needs_anchored && candidates.is_some() {
            let full_u = self.full_universe_bitmap();
            for raw_id in &full_u {
                if base.contains(raw_id) {
                    continue;
                }
                let Some(sid) = SeqId::new(raw_id) else {
                    continue;
                };
                self.certify_exempt_p3d_entries_for_seq(
                    p3d,
                    sid,
                    &mut run_entries,
                    &mut scratch_seq,
                    &mut scratch_chain,
                );
                for &e in &run_entries {
                    if chain_scope.contains(e.chain_id.get()) {
                        exempt_entries.push(e);
                    }
                }
            }
        }
        let coindexed_env = CoindexedP3dEnv { p3d };
        let ctx = ChainScopeCtx {
            p3d,
            coindexed_eval: self.with_env(&coindexed_env),
            win_ctx: ConstellationWindowCtx {
                parent_reader_kind: self.reader().entity_kind(),
                join_idx: None,
                universe_mask: self.universe_mask(),
                exempt_entries: needs_anchored.then_some(exempt_entries.as_slice()),
                explicit_domain_s0,
            },
        };
        let matched_chains = eval_chain_space_expr(&ctx, inner, &chain_scope)?;
        if matched_chains.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        let mut out = MonotonicRunBitmap::new();
        for (raw_id, start, end) in seq_spans {
            if flat_cids[start..end]
                .iter()
                .any(|cid| matched_chains.contains(cid.get()))
            {
                out.push_monotonic(raw_id);
            }
        }
        Ok(out.into_bitmap())
    }
}

fn resolve_join_chain_scope(
    join_idx: &P3dJoinIndex,
    cand_scope: &P3dCandidateScope<'_>,
    num_chains: u32,
    inner: &FilterExpr,
) -> RoaringBitmap {
    match cand_scope {
        P3dCandidateScope::ConstrainedWith3d(cands) => {
            join_idx.project_seq_bitmap_to_chains(cands.as_ref(), None)
        }
        P3dCandidateScope::AllAccMatches => {
            if expr_contains_constellation(inner) {
                let mut linked = MonotonicRunBitmap::new();
                for raw_cid in 0..num_chains {
                    if let Some(cid) = P3dChainId::new(raw_cid)
                        && join_idx.seq_id_for_chain(cid).is_some()
                    {
                        linked.push_monotonic(raw_cid);
                    }
                }
                linked.into_bitmap()
            } else {
                let mut all = RoaringBitmap::new();
                all.insert_range(0..num_chains);
                all
            }
        }
    }
}

fn expr_contains_constellation(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::All
        | FilterExpr::Empty
        | FilterExpr::Abs(_)
        | FilterExpr::Handle(_)
        | FilterExpr::Bitmap(_) => false,
        FilterExpr::Pred(p) => matches!(p, FieldPredicate::StructureConstellation { .. }),
        FilterExpr::ClustersOf(inner)
        | FilterExpr::Chain(inner)
        | FilterExpr::Protein(inner)
        | FilterExpr::Not(inner) => expr_contains_constellation(inner),
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            children.iter().any(expr_contains_constellation)
        }
    }
}

fn expr_contains_anchored_constellation(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Pred(FieldPredicate::StructureConstellation { spec, .. }) => {
            constellation_has_any_anchored_node(spec)
        }
        FilterExpr::All
        | FilterExpr::Empty
        | FilterExpr::Abs(_)
        | FilterExpr::Handle(_)
        | FilterExpr::Bitmap(_)
        | FilterExpr::Pred(_) => false,
        FilterExpr::ClustersOf(inner)
        | FilterExpr::Chain(inner)
        | FilterExpr::Protein(inner)
        | FilterExpr::Not(inner) => expr_contains_anchored_constellation(inner),
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            children.iter().any(expr_contains_anchored_constellation)
        }
    }
}

fn is_chain_native_1d_pred(pred: &FieldPredicate) -> bool {
    matches!(
        pred,
        FieldPredicate::SeqLen(_)
            | FieldPredicate::Biophysics1d { .. }
            | FieldPredicate::TmHelices(_)
            | FieldPredicate::HasSignalPeptide(_)
            | FieldPredicate::CoiledCoils(_)
            | FieldPredicate::LongestIdr(_)
            | FieldPredicate::HasIntactNTerm(_)
            | FieldPredicate::HasIntactCTerm(_)
            | FieldPredicate::TerminalBiophysics(_)
            | FieldPredicate::PrositeMotif { .. }
    )
}

fn eval_chain_space_expr(
    ctx: &ChainScopeCtx<'_>,
    expr: &FilterExpr,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if scope.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    match expr {
        FilterExpr::All => Ok(scope.clone()),
        FilterExpr::Empty => Ok(RoaringBitmap::new()),
        FilterExpr::Chain(nested) => eval_chain_space_expr(ctx, nested, scope),
        FilterExpr::Not(inner) => {
            let inner_bm = eval_chain_space_expr(ctx, inner, scope)?;
            Ok(scope - &inner_bm)
        }
        FilterExpr::And(children) => eval_chain_space_and(ctx, children, scope),
        FilterExpr::Or(children) => eval_chain_space_or(ctx, children, scope),
        FilterExpr::Pred(pred) => eval_chain_space_pred(ctx, pred, scope),
        FilterExpr::Abs(abs) => {
            let lowered = crate::dsl::optimizer::abs::lower_abs_predicate(
                abs,
                crate::dsl::optimizer::OptimizerUniverseScope::ChainScope,
            );
            eval_chain_space_expr(ctx, &lowered, scope)
        }
        FilterExpr::ClustersOf(_) => {
            anyhow::bail!("'clusters_of(...)' is not allowed inside 'chain(...)'")
        }
        FilterExpr::Protein(_) => {
            anyhow::bail!("'protein(...)' is not allowed inside 'chain(...)'")
        }
        FilterExpr::Handle(h) => {
            anyhow::bail!("Handle '@{h}' is not allowed inside 'chain(...)'")
        }
        FilterExpr::Bitmap(_) => {
            anyhow::bail!("Sequence bitmap handle is not allowed inside 'chain(...)'")
        }
    }
}

fn eval_chain_space_and(
    ctx: &ChainScopeCtx<'_>,
    children: &[FilterExpr],
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let mut p3d_preds: Vec<&FieldPredicate> = Vec::new();
    let mut p1d_exprs: Vec<FilterExpr> = Vec::new();
    let mut accessions: Vec<&StringMatchPredicate> = Vec::new();
    let mut other_exprs: Vec<&FilterExpr> = Vec::new();
    let mut constellations: Vec<(&ConstellationSpec, PredicatePolarity)> = Vec::new();

    collect_chain_and_buckets(
        children,
        &mut p3d_preds,
        &mut p1d_exprs,
        &mut accessions,
        &mut other_exprs,
        &mut constellations,
    );

    let coindexed_eval = ctx.coindexed_eval;
    let mut running = scope.clone();

    if !p3d_preds.is_empty() {
        running = coindexed_eval.eval_fused_p3d_predicates(Some(&running), &p3d_preds);
        if running.is_empty() {
            return Ok(running);
        }
    }

    for sp in accessions {
        running = eval_chain_accession_pred(coindexed_eval, sp, &running)?;
        if running.is_empty() {
            return Ok(running);
        }
    }

    if !p1d_exprs.is_empty() {
        let p1d_combined = if p1d_exprs.len() == 1 {
            p1d_exprs.pop().unwrap_or(FilterExpr::All)
        } else {
            FilterExpr::And(p1d_exprs)
        };
        running = coindexed_eval.eval_expr_with_candidates(&p1d_combined, Some(&running))?;
        if running.is_empty() {
            return Ok(running);
        }
    }

    other_exprs.sort_by_key(|e| (expr_contains_constellation(e), e.max_cost_tier() as u8));
    for sub in other_exprs {
        running = eval_chain_space_expr(ctx, sub, &running)?;
        if running.is_empty() {
            return Ok(running);
        }
    }

    if !constellations.is_empty() {
        running = eval_chain_constellation_batch(ctx.p3d, &ctx.win_ctx, &constellations, &running)?;
    }
    Ok(running)
}

fn collect_chain_and_buckets<'a>(
    children: &'a [FilterExpr],
    p3d_preds: &mut Vec<&'a FieldPredicate>,
    p1d_exprs: &mut Vec<FilterExpr>,
    accessions: &mut Vec<&'a StringMatchPredicate>,
    other_exprs: &mut Vec<&'a FilterExpr>,
    constellations: &mut Vec<(&'a ConstellationSpec, PredicatePolarity)>,
) {
    for child in children {
        match child {
            FilterExpr::And(nested) => collect_chain_and_buckets(
                nested,
                p3d_preds,
                p1d_exprs,
                accessions,
                other_exprs,
                constellations,
            ),
            FilterExpr::Pred(pred) if P3dPredicateSplit::is_p3d_field_predicate(pred) => {
                p3d_preds.push(pred);
            }
            FilterExpr::Pred(FieldPredicate::StructureConstellation { spec, polarity, .. }) => {
                constellations.push((spec.as_ref(), *polarity));
            }
            FilterExpr::Pred(FieldPredicate::Accession(sp)) => {
                accessions.push(sp);
            }
            FilterExpr::Pred(pred) if is_chain_native_1d_pred(pred) => {
                p1d_exprs.push(FilterExpr::Pred(pred.clone()));
            }
            other => other_exprs.push(other),
        }
    }
}

fn eval_chain_space_or(
    ctx: &ChainScopeCtx<'_>,
    children: &[FilterExpr],
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if children.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    let mut order: Vec<usize> = (0..children.len()).collect();
    order.sort_by_key(|&i| {
        (
            expr_contains_constellation(&children[i]),
            children[i].max_cost_tier() as u8,
        )
    });
    let mut acc = RoaringBitmap::new();
    for idx in order {
        let rem = scope - &acc;
        if rem.is_empty() {
            break;
        }
        acc |= eval_chain_space_expr(ctx, &children[idx], &rem)?;
    }
    Ok(acc)
}

fn eval_chain_space_pred(
    ctx: &ChainScopeCtx<'_>,
    pred: &FieldPredicate,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let coindexed_eval = ctx.coindexed_eval;
    match pred {
        FieldPredicate::Has3d(cf) => match cf.effective_filter() {
            ConformationFilter::With3dEnsemble => Ok(scope.clone()),
            ConformationFilter::Without3dEnsemble => Ok(RoaringBitmap::new()),
        },
        p if P3dPredicateSplit::is_p3d_field_predicate(p) => {
            Ok(coindexed_eval.eval_fused_p3d_predicates(Some(scope), &[p]))
        }
        FieldPredicate::StructureConstellation { spec, polarity, .. } => {
            eval_chain_constellation_batch(
                ctx.p3d,
                &ctx.win_ctx,
                &[(spec.as_ref(), *polarity)],
                scope,
            )
        }
        FieldPredicate::Accession(sp) => eval_chain_accession_pred(coindexed_eval, sp, scope),
        p if is_chain_native_1d_pred(p) => {
            coindexed_eval.eval_expr_with_candidates(&FilterExpr::Pred(p.clone()), Some(scope))
        }
        _ => anyhow::bail!(
            "Vault/cluster/curation predicate is not allowed inside 'chain(...)'; move it outside 'chain(...)'"
        ),
    }
}

fn eval_chain_accession_pred(
    coindexed_eval: DslEval<'_, LocalMmapStorage, CoindexedP3dEnv<'_>>,
    sp: &StringMatchPredicate,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let (pos_sp, is_negated) = sp.split_negation();
    let mut pos_bm = coindexed_eval.eval_expr_with_candidates(
        &FilterExpr::Pred(FieldPredicate::Accession(pos_sp.clone())),
        Some(scope),
    )?;
    // `.p3d.p1d` indexes `secondary_accession` in `ExplicitFamilyNames`.
    pos_bm |= coindexed_eval.eval_expr_with_candidates(
        &FilterExpr::Pred(FieldPredicate::FamilyName(pos_sp)),
        Some(scope),
    )?;
    if is_negated {
        Ok(scope - &pos_bm)
    } else {
        Ok(pos_bm)
    }
}

fn collect_batch_join_windows(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    win_ctx: &ConstellationWindowCtx<'_>,
    scope: &RoaringBitmap,
) -> BatchChainJoinWindows {
    let mut batch = BatchChainJoinWindows::new();
    let entries_owned;
    let entries: &[P3dJoinEntry] = if let Some(join_idx) = win_ctx.join_idx {
        entries_owned = join_idx.collect_entries_for_chains(scope, win_ctx.universe_mask);
        &entries_owned
    } else if let Some(exempt) = win_ctx.exempt_entries {
        exempt
    } else {
        return batch;
    };
    let view = p3d.index_view();
    let soa_3d = view.soa_3d();
    let is_domain_vault = win_ctx.parent_reader_kind == VaultEntityKind::DomainSlice;
    for &entry in entries {
        if !scope.contains(entry.chain_id.get()) {
            continue;
        }
        let Some(chain_entry) = view.chain_entry(entry.chain_id) else {
            continue;
        };
        let c_idx = entry.chain_id.get() as usize;
        let is_experimental = soa_3d
            .source(c_idx)
            .is_some_and(StructureSource::is_experimental);
        let explicit_dom = SeqId::new(entry.pvault_seq_id).and_then(win_ctx.explicit_domain_s0);
        let dom_s0 = if is_domain_vault {
            Some(explicit_dom.unwrap_or(0))
        } else {
            explicit_dom
        };
        let full_win = FullChainAtomWindow {
            full_len: chain_entry.span_len,
            raw_span_start: chain_entry.span_start,
        };
        if let Some(win) =
            ProteinJoinAtomWindow::from_join_entry(entry, full_win, is_experimental, dom_s0)
        {
            batch.push(entry.chain_id, win);
        }
    }
    batch.sort_and_dedup();
    batch
}

fn eval_single_chain_constellations(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    batch_windows: &BatchChainJoinWindows,
    cid: P3dChainId,
    preds: &[(&ConstellationSpec, PredicatePolarity)],
    scratch: &mut ChainConstellationScratch,
) -> anyhow::Result<bool> {
    let fallback_false = || preds.iter().all(|&(_, pol)| pol.apply(false));
    let view = p3d.index_view();
    let Some(chain_entry) = view.chain_entry(cid) else {
        return Ok(fallback_false());
    };
    if chain_entry.span_len == 0 {
        return Ok(fallback_false());
    }
    let c_idx = cid.get() as usize;
    let soa_3d = view.soa_3d();
    let target = ChainConstellationTarget {
        cid,
        full_win: FullChainAtomWindow {
            full_len: chain_entry.span_len,
            raw_span_start: chain_entry.span_start,
        },
        chain_gaps: soa_3d.chain_gap_runs(c_idx),
        ref_segments: soa_3d.chain_ref_segments(c_idx),
    };
    let joined_windows = batch_windows.windows_for_chain(cid);
    let mut state0_cache = None;
    for &(spec, polarity) in preds {
        let matched = eval_constellation_in_chain_space(
            p3d,
            target,
            joined_windows,
            spec,
            scratch,
            &mut state0_cache,
        )?;
        if !polarity.apply(matched) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn eval_chain_constellation_batch(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    win_ctx: &ConstellationWindowCtx<'_>,
    preds: &[(&ConstellationSpec, PredicatePolarity)],
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if scope.is_empty() || preds.is_empty() {
        return Ok(scope.clone());
    }
    let cand_count = scope.len();
    if cand_count > MAX_3D_CONSTELLATION_CANDIDATES as u64 {
        anyhow::bail!(
            "3D constellation filter inside chain(...) requires at most {MAX_3D_CONSTELLATION_CANDIDATES} candidate chains (got {cand_count}); narrow the chain(...) scope first with source, resolution, plddt, cofactor, or an outer protein pre-filter"
        );
    }
    let has_anchored = preds
        .iter()
        .any(|&(spec, _)| constellation_has_any_anchored_node(spec));
    let batch_windows = if has_anchored {
        collect_batch_join_windows(p3d, win_ctx, scope)
    } else {
        BatchChainJoinWindows::new()
    };
    let raw_ids: Vec<u32> = scope.iter().collect();
    let eval_chunk = |chunk: &[u32]| -> anyhow::Result<Vec<u32>> {
        let mut scratch = ChainConstellationScratch::default();
        let mut local = Vec::new();
        for &raw_id in chunk {
            if let Some(cid) = P3dChainId::new(raw_id)
                && eval_single_chain_constellations(p3d, &batch_windows, cid, preds, &mut scratch)?
            {
                local.push(raw_id);
            }
        }
        Ok(local)
    };
    let matched: Vec<u32> = if raw_ids.len() >= 16 {
        let chunk_len = raw_ids
            .len()
            .div_ceil(rayon::current_num_threads().max(1) * 2)
            .max(8);
        raw_ids
            .par_chunks(chunk_len)
            .map(eval_chunk)
            .collect::<anyhow::Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect()
    } else {
        eval_chunk(&raw_ids)?
    };
    Ok(RoaringBitmap::from_sorted_iter(matched).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;
    use std::fmt::Write as _;
    use std::io::Cursor;
    use std::sync::Arc;

    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{
        CanonicalSpan0, CofactorCode, ExperimentalResolution, Residue, StructureSource, TaxId,
        TopologyMode,
    };
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;

    use crate::dsl::FilterExpr;
    use crate::service::VaultService;

    #[derive(Copy, Clone)]
    struct SyntheticChainSpec<'a> {
        acc: &'a str,
        sec: &'a str,
        seq: &'a str,
        source: StructureSource,
        res_hundredths: Option<u16>,
        qual_q: u8,
        cofactor: Option<&'a str>,
    }

    fn add_chain(
        pw: &mut StructureVaultWriter,
        spec: SyntheticChainSpec<'_>,
    ) -> anyhow::Result<()> {
        let residues: Vec<Residue> = spec.seq.bytes().filter_map(Residue::from_ascii).collect();
        let angles = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
        let span = CanonicalSpan0::from_raw(0, u16::try_from(residues.len())?).unwrap();
        pw.add_chain(P3dChainInput {
            accession: spec.acc.to_owned(),
            secondary_accession: Some(spec.sec.to_owned()),
            description: format!("Chain {}", spec.acc),
            tax_id: TaxId::new(9606),
            residues,
            span,
            resolution: spec
                .res_hundredths
                .and_then(ExperimentalResolution::from_hundredths),
            source: spec.source,
            col0_quality_q: spec.qual_q,
            col1_worst_quality_q: spec.qual_q.saturating_sub(6),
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

    fn populate_chain_scope_p3d(
        p3d_path: &std::path::Path,
        dom_with_ch: &str,
        dom_no_ch: &str,
        long_seq_0: &str,
        long_seq_1: &str,
        short_filler: &str,
    ) -> anyhow::Result<()> {
        let mut pw = StructureVaultWriter::new();
        for (acc, sec, seq, source, res_h, qual_q, cofactor) in [
            (
                "AF-P00000-F1",
                "P00000_HUMAN",
                long_seq_0,
                StructureSource::AfdbSwissProt,
                None,
                92,
                None,
            ),
            (
                "1XYZ_A",
                "P00000_HUMAN",
                dom_with_ch,
                StructureSource::WwPdb,
                Some(140),
                36,
                Some("ZN"),
            ),
            (
                "1XYZ_B",
                "P00000_HUMAN",
                dom_no_ch,
                StructureSource::WwPdb,
                Some(160),
                40,
                None,
            ),
            (
                "AF-P00001-F1",
                "P00001_HUMAN",
                long_seq_1,
                StructureSource::AfdbSwissProt,
                None,
                91,
                None,
            ),
            (
                "2LOW_A",
                "P00002_HUMAN",
                dom_with_ch,
                StructureSource::WwPdb,
                Some(250),
                50,
                None,
            ),
            (
                "2HIR_A",
                "P00002_HUMAN",
                dom_no_ch,
                StructureSource::WwPdb,
                Some(130),
                32,
                None,
            ),
        ] {
            add_chain(
                &mut pw,
                SyntheticChainSpec {
                    acc,
                    sec,
                    seq,
                    source,
                    res_hundredths: res_h,
                    qual_q,
                    cofactor,
                },
            )?;
        }
        for i in 3..260u32 {
            let acc = format!("AF-P{i:05}-F1");
            let sec = format!("P{i:05}_HUMAN");
            add_chain(
                &mut pw,
                SyntheticChainSpec {
                    acc: &acc,
                    sec: &sec,
                    seq: short_filler,
                    source: StructureSource::AfdbSwissProt,
                    res_hundredths: None,
                    qual_q: 84,
                    cofactor: None,
                },
            )?;
        }
        pw.finish(p3d_path)
    }

    fn build_chain_scope_fixture()
    -> anyhow::Result<(tempfile::TempDir, VaultService<LocalMmapStorage>)> {
        let dom_with_ch = format!("AAACAHA{}", "A".repeat(113));
        let dom_no_ch = "A".repeat(120);
        let long_seq_0 = format!("{dom_with_ch}{}", "A".repeat(930));
        let long_seq_1 = format!("M{}", "A".repeat(1049));
        let short_filler = "ACDEFGHIKLMNPQRSTVWY";

        let mut sto = String::new();
        let _ = writeln!(
            sto,
            "# STOCKHOLM 1.0\n#=GF ID ChainScopeLong\n#=GF AC PF92000.1\nP00000_HUMAN {long_seq_0}\nP00001_HUMAN {long_seq_1}\n//"
        );
        let _ = writeln!(
            sto,
            "# STOCKHOLM 1.0\n#=GF ID ChainScopeDom\n#=GF AC PF92001.1\nP00002_HUMAN {dom_with_ch}\n//"
        );
        sto.push_str("# STOCKHOLM 1.0\n#=GF ID ChainScopeShort\n#=GF AC PF92002.1\n");
        for i in 3..270u32 {
            let _ = writeln!(sto, "P{i:05}_HUMAN {short_filler}");
        }
        sto.push_str("//\n");

        let tmp = tempfile::tempdir()?;
        let pv_path = tmp.path().join("chain_scope.pvault");
        let p3d_path = tmp.path().join("chain_scope.p3d");
        let mut vw = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
        vw.finish(&pv_path)?;
        populate_chain_scope_p3d(
            &p3d_path,
            &dom_with_ch,
            &dom_no_ch,
            &long_seq_0,
            &long_seq_1,
            short_filler,
        )?;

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
    fn test_chain_scope_single_chain_coupling_1d_p1d_and_triad() -> anyhow::Result<()> {
        let (_tmp, svc) = build_chain_scope_fixture()?;
        let sid_of = |acc: &str| {
            svc.reader()
                .metadata()
                .lookup_accession(acc)
                .unwrap_or_else(|| panic!("missing {acc}"))
                .get()
        };
        let sid0 = sid_of("P00000_HUMAN");
        let sid1 = sid_of("P00001_HUMAN");
        let sid2 = sid_of("P00002_HUMAN");
        let sid_no_3d = sid_of("P00265_HUMAN");
        let eval = |q: &str| {
            svc.evaluate_filter_expr(&FilterExpr::parse(q).unwrap())
                .unwrap()
        };

        assert_eq!(
            eval("len >= 1000 AND chain(source = 'pdb' AND resolution <= 2.0 AND len <= 350)")
                .iter()
                .collect::<Vec<_>>(),
            vec![sid0]
        );
        assert!(eval("chain(source = 'pdb' AND plddt >= 90)").is_empty());
        assert!(
            eval(
                "chain(source = 'pdb' AND plddt >= 90) OR chain(source = 'pdb' AND min_plddt >= 70)"
            )
            .is_empty()
        );
        assert_eq!(
            eval("chain(source = 'pdb' AND cofactor = 'ZN') AND chain(source = 'pdb' AND NOT (cofactor = 'ZN'))")
                .iter()
                .collect::<Vec<_>>(),
            vec![sid0]
        );

        let not_zn = eval("NOT chain(cofactor = 'ZN')");
        assert!(!not_zn.contains(sid0));
        assert!(not_zn.contains(sid1));
        assert!(not_zn.contains(sid_no_3d));
        assert_eq!(not_zn.len(), 269);

        // `triad` inside `chain(...)` couples strictly to surviving `P3dChainId`s:
        let bare_res_triad = eval("resolution <= 1.5 AND triad = 'C-H:2.0..15.0'");
        assert!(bare_res_triad.contains(sid0) && bare_res_triad.contains(sid2));
        let chain_res_triad =
            eval("chain(source = 'pdb' AND resolution <= 1.5 AND triad = 'C-H:2.0..15.0')");
        assert_eq!(chain_res_triad.iter().collect::<Vec<_>>(), vec![sid0]);

        // Option A parity for bare `triad != '...'` (directly via `eval_p3d_constellation_predicates`
        // so it exercises Lane 2B's Option A complement independently of Lane 2A's fused planner):
        let triad_spec = pvault_3d::ConstellationSpec::parse("C-H:2.0..15.0")?;
        let direct_neg_triad = svc.eval_p3d_constellation_predicates(
            None,
            &[(&triad_spec, crate::dsl::PredicatePolarity::Negated)],
        )?;
        assert_eq!(direct_neg_triad, eval("NOT (triad = 'C-H:2.0..15.0')"));
        assert!(direct_neg_triad.contains(sid_no_3d));
        assert!(eval("triad = 'C-H:2.0..15.0' AND triad != 'C-H:2.0..15.0'").is_empty());

        // `.p3d.p1d` accession & motif inside `chain(...)` + `protein(...)` identity wrapper:
        assert_eq!(
            eval("chain(accession = '1XYZ_A' AND motif = 'C-x-H')")
                .iter()
                .collect::<Vec<_>>(),
            vec![sid0]
        );
        assert_eq!(
            eval("protein(len >= 1000 AND chain(source = 'pdb'))")
                .iter()
                .collect::<Vec<_>>(),
            vec![sid0]
        );
        Ok(())
    }
}
