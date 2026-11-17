//! Exhaustive 66-Field Chain-Space (`U_p3d`) `WHERE` Evaluator for `State3Di` Structural Search
//! (`pvault_query::service::p3d_chain_filter`, `INV-3DI-CHAIN-FILTER-PARITY-1`).
//!
//! Evaluates any un-inverted [`FilterExpr`] directly over the `.p3d` chain universe
//! $U_{\text{p3d}} = [0 .. \text{num\_chains})$, guaranteeing exact Boolean algebra and De Morgan
//! totality (`eval(P) & eval(!P) == \emptyset` and `eval(P) | eval(!P) == U_p3d`) across all 40
//! [`FieldPredicate`] variants (all 66 canonical `WHERE` fields).

use crate::dsl::{
    ArchPattern, CompOp, ConstellationSpec, FieldPredicate, FilterExpr,
    MAX_3D_CONSTELLATION_CANDIDATES, NumericPredicate, PredicatePolarity, StringMatchPredicate,
};
use crate::service::{ConformationFilter, VaultService};
use pvault_core::types::{P3dChainId, PolymerGapRun, Residue, SeqId, VaultEntityKind};
use pvault_storage::backend::{LocalMmapStorage, VaultStorage};
use pvault_storage::metadata::MonotonicRunBitmap;
use pvault_storage::p3d::{AccessionDomainQuery, LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::taxonomy::{CladeSelector, TaxPvtaxView};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::sync::Arc;

struct P3dChainEvalCtx<'a, S: VaultStorage> {
    p3d: &'a Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    coindexed_svc: VaultService<LocalMmapStorage>,
    relational_services: Vec<&'a VaultService<S>>,
    fallback_pvtax: Option<&'a TaxPvtaxView>,
    u_p3d: RoaringBitmap,
}

/// Projects a `.pvault` `SeqId` bitmap from `svc` into `.p3d` `P3dChainId`s across all
/// many-to-many join runs (`INV-3DI-CHAIN-FILTER-PARITY-1`).
#[must_use]
pub fn project_service_seq_bitmap_to_chains<S: VaultStorage>(
    svc: &VaultService<S>,
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    seq_bm: &RoaringBitmap,
) -> RoaringBitmap {
    if seq_bm.is_empty() {
        return RoaringBitmap::new();
    }
    let num_chains = u32::try_from(p3d.index_view().header().num_chains).unwrap_or(u32::MAX);
    if svc.is_coindexed_p3d() {
        let mut out = match svc.universe_mask() {
            Some(u) => seq_bm & u,
            None => seq_bm.clone(),
        };
        if out.max().is_some_and(|m| m >= num_chains) {
            out.remove_range(num_chains..=u32::MAX);
        }
        return out;
    }
    if svc.requires_p3d_join_sidecar() {
        return svc.p3d_join_bitmaps().map_or_else(RoaringBitmap::new, |j| {
            j.project_seq_bitmap_to_chains(seq_bm, svc.universe_mask())
        });
    }
    let mut out = RoaringBitmap::new();
    let mut run_entries = Vec::new();
    let mut scratch_seq = Vec::new();
    let mut scratch_chain = Vec::new();
    for raw_id in seq_bm {
        if svc.universe_mask().is_some_and(|u| !u.contains(raw_id)) {
            continue;
        }
        if let Some(sid) = SeqId::new(raw_id) {
            svc.certify_exempt_p3d_entries_for_seq(
                p3d,
                sid,
                &mut run_entries,
                &mut scratch_seq,
                &mut scratch_chain,
            );
            for e in &run_entries {
                out.insert(e.chain_id.get());
            }
        }
    }
    out
}

/// Maps a `.p3d` `P3dChainId` bitmap back to **all** joined `.pvault` `SeqId`s on `svc`
/// surviving `svc.universe_mask()` and optional `scope_bm` (preserving `1:N` multi-domain `pfam_a` rows).
#[must_use]
pub fn collect_service_seq_ids_for_chains<S: VaultStorage>(
    svc: &VaultService<S>,
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    chain_bm: &RoaringBitmap,
    scope_bm: Option<&RoaringBitmap>,
) -> RoaringBitmap {
    if chain_bm.is_empty() {
        return RoaringBitmap::new();
    }
    if svc.is_coindexed_p3d() {
        let num_seqs = u32::try_from(svc.reader().index_view().header().num_seqs).unwrap_or(0);
        let mut out = chain_bm.clone();
        if out.max().is_some_and(|m| m >= num_seqs) {
            out.remove_range(num_seqs..=u32::MAX);
        }
        if let Some(u) = svc.universe_mask() {
            out &= u;
        }
        if let Some(s) = scope_bm {
            out &= s;
        }
        return out;
    }
    if svc.requires_p3d_join_sidecar() {
        return svc.p3d_join_bitmaps().map_or_else(RoaringBitmap::new, |j| {
            j.collect_seq_ids_for_chains(chain_bm, scope_bm, svc.universe_mask())
        });
    }
    let base = svc.full_universe_bitmap();
    let mut out = MonotonicRunBitmap::new();
    let mut run_entries = Vec::new();
    let mut scratch_seq = Vec::new();
    let mut scratch_chain = Vec::new();
    for raw_id in &base {
        if scope_bm.is_some_and(|s| !s.contains(raw_id)) {
            continue;
        }
        if let Some(sid) = SeqId::new(raw_id) {
            svc.certify_exempt_p3d_entries_for_seq(
                p3d,
                sid,
                &mut run_entries,
                &mut scratch_seq,
                &mut scratch_chain,
            );
            if run_entries
                .iter()
                .any(|e| chain_bm.contains(e.chain_id.get()))
            {
                out.push_monotonic(raw_id);
            }
        }
    }
    out.into_bitmap()
}

/// Collects the primary `.pvault` `SeqId` and all multi-domain / same-protein sub-spans for `cid`
/// surviving `svc.universe_mask()` and optional `scope_bm` (`INV-3DI-CHAIN-FILTER-PARITY-1`).
pub fn collect_primary_and_domain_seq_ids_for_chain<S: VaultStorage>(
    svc: &VaultService<S>,
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cid: P3dChainId,
    scope_bm: Option<&RoaringBitmap>,
    out: &mut RoaringBitmap,
) {
    let chain_span_len = p3d
        .index_view()
        .chain_entry(cid)
        .map_or(0, |ce| ce.span_len);
    let primary_sid = svc.seq_id_for_p3d_chain(cid);
    let dom_opt = svc.reader().domain_sidecar();
    let primary_pid = primary_sid
        .and_then(|sid| dom_opt?.protein_id_for_seq(sid))
        .filter(|&pid| pid != u32::MAX);
    let mut single_chain_bm = RoaringBitmap::new();
    single_chain_bm.insert(cid.get());
    let joined = collect_service_seq_ids_for_chains(svc, p3d, &single_chain_bm, scope_bm);
    let join_opt = svc.p3d_join_bitmaps();
    let mut run_buf = Vec::new();
    let before_len = out.len();
    for raw_sid in &joined {
        let is_primary = primary_sid.is_some_and(|ps| ps.get() == raw_sid);
        let same_protein = primary_pid.is_some()
            && SeqId::new(raw_sid)
                .and_then(|s| dom_opt?.protein_id_for_seq(s))
                .is_some_and(|pid| Some(pid) == primary_pid);
        let is_subspan = if let (Some(j), Some(s)) = (join_opt, SeqId::new(raw_sid)) {
            j.collect_entries_for_seq(s, &mut run_buf);
            run_buf
                .iter()
                .any(|e| e.chain_id == cid && e.chain_atom_len < chain_span_len)
        } else {
            false
        };
        if is_primary || same_protein || is_subspan {
            out.insert(raw_sid);
        }
    }
    if out.len() == before_len
        && let Some(first_sid) = joined.min()
    {
        out.insert(first_sid);
    }
}

/// Resolves the primary `.p3djoin` joined `.pvault` accession for `cid` across `services`,
/// prioritizing `FullLengthProtein` vaults ahead of `DomainSlice` vaults.
#[must_use]
pub fn resolve_joined_accession_for_chain<S: VaultStorage>(
    services: &[&VaultService<S>],
    cid: P3dChainId,
) -> Option<String> {
    for &want_full_length in &[true, false] {
        for &svc in services {
            if svc.is_coindexed_p3d() {
                continue;
            }
            let is_full = svc.reader().entity_kind() == VaultEntityKind::FullLengthProtein;
            if is_full != want_full_length {
                continue;
            }
            if let Some(join_idx) = svc.p3d_join_bitmaps()
                && let Some(sid) = join_idx.seq_id_for_chain(cid)
                && let Ok(acc) = svc.reader().metadata().get_accession(sid)
                && !acc.is_empty()
            {
                return Some(acc);
            }
        }
    }
    None
}

/// Evaluates an un-inverted [`FilterExpr`] over the `.p3d` chain universe $U_{\text{p3d}}$ (`0..num_chains`).
pub fn eval_p3d_chain_filter_expr<S: VaultStorage>(
    p3d: &Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    services: &[&VaultService<S>],
    expr: &FilterExpr,
) -> anyhow::Result<RoaringBitmap> {
    let num_chains = u32::try_from(p3d.index_view().header().num_chains).unwrap_or(0);
    let mut u_p3d = RoaringBitmap::new();
    if num_chains > 0 {
        u_p3d.insert_range(0..num_chains);
    }
    if num_chains == 0 || matches!(expr, FilterExpr::Empty) {
        return Ok(RoaringBitmap::new());
    }
    if matches!(expr, FilterExpr::All) {
        return Ok(u_p3d);
    }
    let coindexed_svc =
        VaultService::new(Arc::clone(p3d.companion_p1d())).with_structure_vault(Arc::clone(p3d));
    let relational_services: Vec<&VaultService<S>> = services
        .iter()
        .copied()
        .filter(|svc| !svc.is_coindexed_p3d())
        .collect();
    let fallback_pvtax = services
        .iter()
        .find_map(|svc| svc.reader().metadata().taxonomy().map(Arc::as_ref));
    let ctx = P3dChainEvalCtx {
        p3d,
        coindexed_svc,
        relational_services,
        fallback_pvtax,
        u_p3d,
    };
    let scope = ctx.u_p3d.clone();
    eval_chain_expr(&ctx, expr, &scope)
}

fn child_eval_order_key(expr: &FilterExpr) -> (bool, u8) {
    let has_constellation = expr_contains_constellation(expr);
    (has_constellation, expr.max_cost_tier() as u8)
}

fn expr_contains_constellation(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::All | FilterExpr::Empty | FilterExpr::Handle(_) | FilterExpr::Bitmap(_) => {
            false
        }
        FilterExpr::Pred(p) => matches!(p, FieldPredicate::StructureConstellation { .. }),
        FilterExpr::ClustersOf(inner) | FilterExpr::Not(inner) => {
            expr_contains_constellation(inner)
        }
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            children.iter().any(expr_contains_constellation)
        }
    }
}

fn eval_chain_expr<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    expr: &FilterExpr,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    match expr {
        FilterExpr::All => Ok(scope.clone()),
        FilterExpr::Empty => Ok(RoaringBitmap::new()),
        FilterExpr::Handle(h) => {
            anyhow::bail!("Unresolved handle '@{h}' in .p3d structural filter expression")
        }
        FilterExpr::Bitmap(bm) => {
            if scope.is_empty() || bm.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            if ctx.relational_services.is_empty() {
                return Ok((bm & &ctx.u_p3d) & scope);
            }
            let mut projected = RoaringBitmap::new();
            for &svc in &ctx.relational_services {
                projected |= project_service_seq_bitmap_to_chains(svc, ctx.p3d, bm);
            }
            Ok(&projected & scope)
        }
        FilterExpr::ClustersOf(inner) => {
            if scope.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            let seed_chains = eval_chain_expr(ctx, inner, &ctx.u_p3d)?;
            if seed_chains.is_empty() || ctx.relational_services.is_empty() {
                return Ok(&seed_chains & scope);
            }
            let mut expanded = seed_chains.clone();
            for &svc in &ctx.relational_services {
                let seqs = collect_service_seq_ids_for_chains(svc, ctx.p3d, &seed_chains, None);
                if !seqs.is_empty() {
                    let cluster_seqs = svc.expand_bitmap_to_clusters(&seqs);
                    expanded |= project_service_seq_bitmap_to_chains(svc, ctx.p3d, &cluster_seqs);
                }
            }
            Ok(&expanded & scope)
        }
        FilterExpr::Not(inner) => {
            if scope.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            let inner_bm = eval_chain_expr(ctx, inner, scope)?;
            Ok(scope - &inner_bm)
        }
        FilterExpr::And(children) => {
            if scope.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            let mut order: Vec<usize> = (0..children.len()).collect();
            order.sort_by_key(|&idx| child_eval_order_key(&children[idx]));
            let mut running = scope.clone();
            for idx in order {
                if running.is_empty() {
                    break;
                }
                running = eval_chain_expr(ctx, &children[idx], &running)?;
            }
            Ok(running)
        }
        FilterExpr::Or(children) => {
            if scope.is_empty() || children.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            let mut order: Vec<usize> = (0..children.len()).collect();
            order.sort_by_key(|&idx| child_eval_order_key(&children[idx]));
            let mut acc = RoaringBitmap::new();
            for idx in order {
                let rem = scope - &acc;
                if rem.is_empty() {
                    break;
                }
                acc |= eval_chain_expr(ctx, &children[idx], &rem)?;
            }
            Ok(acc)
        }
        FilterExpr::Pred(pred) => eval_chain_pred(ctx, pred, scope),
    }
}

fn split_numeric_negation<T: Copy>(np: &NumericPredicate<T>) -> (NumericPredicate<T>, bool) {
    match np {
        NumericPredicate::Compare {
            op: CompOp::Ne,
            val,
        } => (
            NumericPredicate::Compare {
                op: CompOp::Eq,
                val: *val,
            },
            true,
        ),
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Negated,
        } => (
            NumericPredicate::Between {
                min: *min,
                max: *max,
                polarity: PredicatePolarity::Positive,
            },
            true,
        ),
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Negated,
        } => (
            NumericPredicate::InSet {
                values: values.clone(),
                polarity: PredicatePolarity::Positive,
            },
            true,
        ),
        other => (other.clone(), false),
    }
}

fn split_string_negation(sp: &StringMatchPredicate) -> (StringMatchPredicate, bool) {
    match sp {
        StringMatchPredicate::Exact {
            pattern,
            polarity: PredicatePolarity::Negated,
        } => (
            StringMatchPredicate::Exact {
                pattern: pattern.clone(),
                polarity: PredicatePolarity::Positive,
            },
            true,
        ),
        StringMatchPredicate::Prefix {
            prefix,
            polarity: PredicatePolarity::Negated,
        } => (
            StringMatchPredicate::Prefix {
                prefix: prefix.clone(),
                polarity: PredicatePolarity::Positive,
            },
            true,
        ),
        StringMatchPredicate::Contains {
            needle,
            polarity: PredicatePolarity::Negated,
        } => (
            StringMatchPredicate::Contains {
                needle: needle.clone(),
                polarity: PredicatePolarity::Positive,
            },
            true,
        ),
        StringMatchPredicate::InSet {
            values,
            polarity: PredicatePolarity::Negated,
        } => (
            StringMatchPredicate::InSet {
                values: values.clone(),
                polarity: PredicatePolarity::Positive,
            },
            true,
        ),
        other => (other.clone(), false),
    }
}

fn apply_chain_polarity(
    scope: &RoaringBitmap,
    pos_bm: RoaringBitmap,
    is_negated: bool,
) -> RoaringBitmap {
    if is_negated {
        scope - &pos_bm
    } else {
        pos_bm & scope
    }
}

fn eval_relational_only_pred<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    pos_pred: FieldPredicate,
    is_negated: bool,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if ctx.relational_services.is_empty() {
        return Ok(if is_negated {
            scope.clone()
        } else {
            RoaringBitmap::new()
        });
    }
    let pos_expr = FilterExpr::Pred(pos_pred);
    let mut pos_chains = RoaringBitmap::new();
    for &svc in &ctx.relational_services {
        let seq_bm = svc.eval_expr_with_candidates(&pos_expr, svc.universe_mask())?;
        pos_chains |= project_service_seq_bitmap_to_chains(svc, ctx.p3d, &seq_bm);
    }
    Ok(apply_chain_polarity(scope, pos_chains, is_negated))
}

fn eval_dual_source_pred<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    pos_pred: FieldPredicate,
    is_negated: bool,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let p1d_scope = (!is_negated).then_some(scope);
    let is_tax_bound = matches!(
        pos_pred,
        FieldPredicate::TaxId(_) | FieldPredicate::Species(_)
    );
    let pos_expr = FilterExpr::Pred(pos_pred);
    let mut pos_chains = ctx
        .coindexed_svc
        .eval_expr_with_candidates(&pos_expr, p1d_scope)?;
    if let FilterExpr::Pred(FieldPredicate::Accession(ref sp)) = pos_expr {
        // Also probe `.p3d` `secondary_accession` (`ExplicitFamilyNames` in `.p3d.p1d`).
        pos_chains |= ctx.coindexed_svc.eval_expr_with_candidates(
            &FilterExpr::Pred(FieldPredicate::FamilyName(sp.clone())),
            p1d_scope,
        )?;
    } else if let FilterExpr::Pred(FieldPredicate::Species(ref sp)) = pos_expr {
        pos_chains |= eval_secondary_accession_species(ctx.p3d, sp, p1d_scope);
    }
    let p1d_meta = ctx.p3d.metadata();
    for &svc in &ctx.relational_services {
        let seq_bm = svc.eval_expr_with_candidates(&pos_expr, svc.universe_mask())?;
        let mut proj = project_service_seq_bitmap_to_chains(svc, ctx.p3d, &seq_bm);
        if is_tax_bound {
            proj.retain(|raw_cid| {
                SeqId::new(raw_cid)
                    .and_then(|sid| p1d_meta.seq_tax_id(sid))
                    .is_none()
            });
        }
        pos_chains |= proj;
    }
    Ok(apply_chain_polarity(scope, pos_chains, is_negated))
}

fn eval_secondary_accession_species(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pos_sp: &StringMatchPredicate,
    p1d_scope: Option<&RoaringBitmap>,
) -> RoaringBitmap {
    let mut out = MonotonicRunBitmap::new();
    let num_chains = u32::try_from(p3d.index_view().header().num_chains).unwrap_or(0);
    if let Some(scope) = p1d_scope {
        for raw_id in scope {
            if let Some(cid) = P3dChainId::new(raw_id)
                && let Some(sec) = p3d.secondary_accession(cid)
                && let Some((_, sp_tok)) = sec.rsplit_once('_')
                && pos_sp.matches_str(sp_tok)
            {
                out.push_monotonic(raw_id);
            }
        }
    } else {
        for raw_id in 0..num_chains {
            if let Some(cid) = P3dChainId::new(raw_id)
                && let Some(sec) = p3d.secondary_accession(cid)
                && let Some((_, sp_tok)) = sec.rsplit_once('_')
                && pos_sp.matches_str(sp_tok)
            {
                out.push_monotonic(raw_id);
            }
        }
    }
    out.into_bitmap()
}

fn eval_clade_dual_source<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    selectors: &[CladeSelector],
    polarity: PredicatePolarity,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let is_negated = matches!(polarity, PredicatePolarity::Negated);
    let mut pos_chains = RoaringBitmap::new();
    let p1d_meta = ctx.p3d.metadata();
    let has_any_pvtax = p1d_meta.taxonomy().is_some() || ctx.fallback_pvtax.is_some();
    if !has_any_pvtax {
        // Propagate the canonical actionable `tax.pvtax` error.
        if let Some(first) = selectors.first() {
            let _ = p1d_meta.eval_clade_bitmap_with_fallback(first, None)?;
        }
        return Ok(apply_chain_polarity(scope, pos_chains, is_negated));
    }
    for sel in selectors {
        let bm = p1d_meta.eval_clade_bitmap_with_fallback(sel, ctx.fallback_pvtax)?;
        pos_chains |= bm.as_ref();
    }
    let pos_expr = FilterExpr::Pred(FieldPredicate::Clade {
        selectors: selectors.to_vec(),
        polarity: PredicatePolarity::Positive,
    });
    for &svc in &ctx.relational_services {
        if svc.reader().metadata().taxonomy().is_some() {
            let seq_bm = svc.eval_expr_with_candidates(&pos_expr, svc.universe_mask())?;
            let mut proj = project_service_seq_bitmap_to_chains(svc, ctx.p3d, &seq_bm);
            proj.retain(|raw_cid| {
                SeqId::new(raw_cid)
                    .and_then(|sid| p1d_meta.seq_tax_id(sid))
                    .is_none()
            });
            pos_chains |= proj;
        }
    }
    Ok(apply_chain_polarity(scope, pos_chains, is_negated))
}

fn resolve_canonical_window_for_chain<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    cid: P3dChainId,
    span_len: u16,
    raw_span_start: u16,
) -> (u16, u16, u16) {
    for &svc in &ctx.relational_services {
        let Some(join_idx) = svc.p3d_join_bitmaps() else {
            continue;
        };
        let Some(entry) = join_idx.primary_entry_for_chain(cid) else {
            continue;
        };
        let Some(sid) = SeqId::new(entry.pvault_seq_id) else {
            continue;
        };
        let explicit_dom = svc
            .reader()
            .metadata()
            .get_accession(sid)
            .ok()
            .and_then(|acc| AccessionDomainQuery::parse(&acc).domain_range_1based);
        let is_domain_slice =
            explicit_dom.is_some() || svc.reader().entity_kind() == VaultEntityKind::DomainSlice;
        if is_domain_slice {
            let dom_s0 = explicit_dom.map_or(0, |(s1, _)| s1.get() - 1);
            let expected_s0 = dom_s0.saturating_add(entry.seq_start_0based);
            if entry.chain_start_0based > expected_s0 {
                let n_tag = entry.chain_start_0based - expected_s0;
                if n_tag < span_len {
                    return (n_tag, span_len - n_tag, raw_span_start);
                }
            }
        } else if entry.chain_atom_len > 0
            && usize::from(entry.chain_start_0based)
                .saturating_add(usize::from(entry.chain_atom_len))
                <= usize::from(span_len)
        {
            return (
                entry.chain_start_0based,
                entry.chain_atom_len,
                entry.seq_start_0based,
            );
        }
    }
    (0, span_len, raw_span_start)
}

fn chain_matches_constellation<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    cid: P3dChainId,
    spec: &ConstellationSpec,
    polarity: PredicatePolarity,
    scratch_res: &mut Vec<Residue>,
    slice_gaps: &mut Vec<PolymerGapRun>,
) -> anyhow::Result<bool> {
    let view = ctx.p3d.index_view();
    let Some(chain_entry) = view.chain_entry(cid) else {
        return Ok(false);
    };
    if chain_entry.span_len == 0 {
        return Ok(polarity.apply(false));
    }
    let (start_0based, eff_len, span_start_0based) =
        resolve_canonical_window_for_chain(ctx, cid, chain_entry.span_len, chain_entry.span_start);
    if !ctx
        .p3d
        .unpack_chain_residues_window(cid, start_0based, eff_len, scratch_res)?
    {
        return Ok(false);
    }
    let soa_3d = view.soa_3d();
    let chain_gaps = soa_3d.chain_gap_runs(cid.get() as usize);
    let eff_gaps: &[PolymerGapRun] =
        if chain_gaps.is_empty() || (start_0based == 0 && eff_len == chain_entry.span_len) {
            chain_gaps
        } else {
            slice_gaps.clear();
            let s0 = usize::from(start_0based);
            let end = s0.saturating_add(usize::from(eff_len));
            for g in chain_gaps {
                let a = usize::from(g.atom_idx);
                if a > s0
                    && a < end
                    && let Ok(rel) = u16::try_from(a - s0)
                {
                    slice_gaps.push(PolymerGapRun {
                        atom_idx: rel,
                        missing_residues: g.missing_residues,
                    });
                }
            }
            slice_gaps.as_slice()
        };

    if !spec.matches_stage1_residues_with_gaps(scratch_res, span_start_0based, eff_gaps) {
        return Ok(polarity.apply(false));
    }
    let Ok((state0, _, _)) = ctx.p3d.load_state0_frame(cid) else {
        return Ok(false);
    };
    let s2 = spec.matches_stage2_frame(
        scratch_res,
        &state0,
        usize::from(start_0based),
        span_start_0based,
    )?;
    Ok(polarity.apply(s2))
}

fn eval_constellation_on_chains<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    spec: &ConstellationSpec,
    polarity: PredicatePolarity,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if scope.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    let cand_count = scope.len();
    if cand_count > MAX_3D_CONSTELLATION_CANDIDATES as u64 {
        anyhow::bail!(
            "3D constellation filter requires at most {MAX_3D_CONSTELLATION_CANDIDATES} candidate chains (got {cand_count}); narrow the search first with a family, taxonomy, motif, or @handle pre-filter"
        );
    }
    let raw_ids: Vec<u32> = scope.iter().collect();
    let matched: Vec<u32> = if raw_ids.len() >= 16 {
        let chunk_len = raw_ids
            .len()
            .div_ceil(rayon::current_num_threads().max(1) * 2)
            .max(8);
        raw_ids
            .par_chunks(chunk_len)
            .map(|chunk| -> anyhow::Result<Vec<u32>> {
                let mut scratch_res = Vec::new();
                let mut slice_gaps = Vec::new();
                let mut local = Vec::new();
                for &raw_id in chunk {
                    if let Some(cid) = P3dChainId::new(raw_id)
                        && chain_matches_constellation(
                            ctx,
                            cid,
                            spec,
                            polarity,
                            &mut scratch_res,
                            &mut slice_gaps,
                        )?
                    {
                        local.push(raw_id);
                    }
                }
                Ok(local)
            })
            .collect::<anyhow::Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect()
    } else {
        let mut scratch_res = Vec::new();
        let mut slice_gaps = Vec::new();
        let mut local = Vec::new();
        for &raw_id in &raw_ids {
            if let Some(cid) = P3dChainId::new(raw_id)
                && chain_matches_constellation(
                    ctx,
                    cid,
                    spec,
                    polarity,
                    &mut scratch_res,
                    &mut slice_gaps,
                )?
            {
                local.push(raw_id);
            }
        }
        local
    };
    Ok(RoaringBitmap::from_sorted_iter(matched).unwrap_or_default())
}

fn eval_str_dual<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    sp: &StringMatchPredicate,
    wrap: fn(StringMatchPredicate) -> FieldPredicate,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let (pos_sp, neg) = split_string_negation(sp);
    eval_dual_source_pred(ctx, wrap(pos_sp), neg, scope)
}

fn eval_num_dual<S: VaultStorage, T: Copy>(
    ctx: &P3dChainEvalCtx<'_, S>,
    np: &NumericPredicate<T>,
    wrap: fn(NumericPredicate<T>) -> FieldPredicate,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let (pos_np, neg) = split_numeric_negation(np);
    eval_dual_source_pred(ctx, wrap(pos_np), neg, scope)
}

fn eval_str_rel<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    sp: &StringMatchPredicate,
    wrap: fn(StringMatchPredicate) -> FieldPredicate,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let (pos_sp, neg) = split_string_negation(sp);
    eval_relational_only_pred(ctx, wrap(pos_sp), neg, scope)
}

fn eval_num_rel<S: VaultStorage, T: Copy>(
    ctx: &P3dChainEvalCtx<'_, S>,
    np: &NumericPredicate<T>,
    wrap: fn(NumericPredicate<T>) -> FieldPredicate,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let (pos_np, neg) = split_numeric_negation(np);
    eval_relational_only_pred(ctx, wrap(pos_np), neg, scope)
}

fn eval_seq_id_chain_pred<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    np: &NumericPredicate<SeqId>,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let (pos_np, neg) = split_numeric_negation(np);
    if ctx.relational_services.is_empty() {
        let pos_bm = ctx.coindexed_svc.eval_expr_with_candidates(
            &FilterExpr::Pred(FieldPredicate::SeqId(pos_np)),
            (!neg).then_some(scope),
        )?;
        Ok(apply_chain_polarity(scope, pos_bm, neg))
    } else {
        eval_relational_only_pred(ctx, FieldPredicate::SeqId(pos_np), neg, scope)
    }
}

fn eval_location_dual<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    locations: &[pvault_core::types::SubcellularLocation],
    polarity: PredicatePolarity,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    eval_dual_source_pred(
        ctx,
        FieldPredicate::Location {
            locations: locations.to_vec(),
            polarity: PredicatePolarity::Positive,
        },
        matches!(polarity, PredicatePolarity::Negated),
        scope,
    )
}

fn eval_tier_rel<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    tiers: &[pvault_core::types::PfamTier],
    polarity: PredicatePolarity,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    eval_relational_only_pred(
        ctx,
        FieldPredicate::Tier {
            tiers: tiers.to_vec(),
            polarity: PredicatePolarity::Positive,
        },
        matches!(polarity, PredicatePolarity::Negated),
        scope,
    )
}

fn eval_arch_rel<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    pat: &ArchPattern,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    eval_relational_only_pred(
        ctx,
        FieldPredicate::DomainArch(ArchPattern {
            steps: pat.steps.clone(),
            raw: pat.raw.clone(),
            polarity: PredicatePolarity::Positive,
        }),
        matches!(pat.polarity, PredicatePolarity::Negated),
        scope,
    )
}

fn eval_desc_fused_chain<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    preds: &[StringMatchPredicate],
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let children = preds
        .iter()
        .cloned()
        .map(|sp| FilterExpr::Pred(FieldPredicate::Description(sp)))
        .collect();
    eval_chain_expr(ctx, &FilterExpr::And(children), scope)
}

fn eval_chain_pred<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    pred: &FieldPredicate,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if scope.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    match pred {
        FieldPredicate::Has3d(ConformationFilter::With3dEnsemble) => Ok(scope.clone()),
        FieldPredicate::Has3d(ConformationFilter::Without3dEnsemble) => Ok(RoaringBitmap::new()),
        FieldPredicate::StructureSource { .. }
        | FieldPredicate::StructureLicense { .. }
        | FieldPredicate::StructureCofactor { .. }
        | FieldPredicate::Structure3diMotif { .. }
        | FieldPredicate::Structure3d { .. } => Ok(ctx
            .coindexed_svc
            .eval_fused_p3d_predicates(Some(scope), &[pred])),
        FieldPredicate::StructureConstellation { spec, polarity, .. } => {
            eval_constellation_on_chains(ctx, spec, *polarity, scope)
        }
        FieldPredicate::SeqLen(_)
        | FieldPredicate::Biophysics1d { .. }
        | FieldPredicate::TmHelices(_)
        | FieldPredicate::HasSignalPeptide(_)
        | FieldPredicate::CoiledCoils(_)
        | FieldPredicate::LongestIdr(_)
        | FieldPredicate::HasIntactNTerm(_)
        | FieldPredicate::HasIntactCTerm(_)
        | FieldPredicate::TerminalBiophysics(_)
        | FieldPredicate::PrositeMotif { .. } => ctx
            .coindexed_svc
            .eval_expr_with_candidates(&FilterExpr::Pred(pred.clone()), Some(scope)),
        FieldPredicate::Accession(sp) => eval_str_dual(ctx, sp, FieldPredicate::Accession, scope),
        FieldPredicate::Species(sp) => eval_str_dual(ctx, sp, FieldPredicate::Species, scope),
        FieldPredicate::Description(sp) => {
            eval_str_dual(ctx, sp, FieldPredicate::Description, scope)
        }
        FieldPredicate::DescriptionFused(fd) => eval_desc_fused_chain(ctx, &fd.preds, scope),
        FieldPredicate::TaxId(np) => eval_num_dual(ctx, np, FieldPredicate::TaxId, scope),
        FieldPredicate::Clade {
            selectors,
            polarity,
        } => eval_clade_dual_source(ctx, selectors, *polarity, scope),
        FieldPredicate::Gene(sp) => eval_str_dual(ctx, sp, FieldPredicate::Gene, scope),
        FieldPredicate::Ec(sp) => eval_str_dual(ctx, sp, FieldPredicate::Ec, scope),
        FieldPredicate::Location {
            locations,
            polarity,
        } => eval_location_dual(ctx, locations, *polarity, scope),
        FieldPredicate::Pe(np) => eval_num_dual(ctx, np, FieldPredicate::Pe, scope),
        FieldPredicate::Reviewed(want) => {
            eval_dual_source_pred(ctx, FieldPredicate::Reviewed(true), !want, scope)
        }
        FieldPredicate::SeqId(np) => eval_seq_id_chain_pred(ctx, np, scope),
        FieldPredicate::FamilyId(np) => eval_num_rel(ctx, np, FieldPredicate::FamilyId, scope),
        FieldPredicate::FamilyName(sp) => eval_str_rel(ctx, sp, FieldPredicate::FamilyName, scope),
        FieldPredicate::ClusterId(np) => eval_num_rel(ctx, np, FieldPredicate::ClusterId, scope),
        FieldPredicate::Tier { tiers, polarity } => eval_tier_rel(ctx, tiers, *polarity, scope),
        FieldPredicate::DomainArch(pat) => eval_arch_rel(ctx, pat, scope),
        FieldPredicate::ClusterSize(np) => {
            eval_num_rel(ctx, np, FieldPredicate::ClusterSize, scope)
        }
        FieldPredicate::CentroidLen(np) => {
            eval_num_rel(ctx, np, FieldPredicate::CentroidLen, scope)
        }
        FieldPredicate::ConservedPct(np) => {
            eval_num_rel(ctx, np, FieldPredicate::ConservedPct, scope)
        }
        FieldPredicate::PctId(np) => eval_num_rel(ctx, np, FieldPredicate::PctId, scope),
        FieldPredicate::Cov(np) => eval_num_rel(ctx, np, FieldPredicate::Cov, scope),
        FieldPredicate::IsCentroid(want) => {
            eval_relational_only_pred(ctx, FieldPredicate::IsCentroid(true), !want, scope)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::CanonicalFilterField;
    use crate::reader::VaultReader;
    use proptest::prelude::*;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{
        CanonicalSpan0, CofactorCode, ExperimentalResolution, PfamTier, StructureSource, TaxId,
        TopologyMode,
    };
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::format::IntegrityPolicy;
    use pvault_storage::p3d::{P3dChainInput, StructureVaultWriter};
    use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};
    use pvault_storage::writer::VaultWriter;
    use std::f32::consts::PI;
    use std::io::Cursor;

    struct DeMorganTestFixture {
        _tmp: tempfile::TempDir,
        p3d: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
        sprot_svc: VaultService<LocalMmapStorage>,
        pfam_svc: VaultService<LocalMmapStorage>,
        u_p3d: RoaringBitmap,
    }

    fn build_synthetic_pvtax(dir: &std::path::Path) -> anyhow::Result<Arc<TaxPvtaxView>> {
        let tax_dir = dir.join("taxdump");
        std::fs::create_dir_all(&tax_dir)?;
        std::fs::write(
            tax_dir.join("nodes.dmp"),
            concat!(
                "1\t|\t1\t|\tno rank\t|\n",
                "2\t|\t1\t|\tsuperkingdom\t|\n",
                "2759\t|\t1\t|\tsuperkingdom\t|\n",
                "40674\t|\t2759\t|\tclass\t|\n",
                "9606\t|\t40674\t|\tspecies\t|\n",
                "562\t|\t2\t|\tspecies\t|\n",
            ),
        )?;
        std::fs::write(
            tax_dir.join("names.dmp"),
            concat!(
                "1\t|\troot\t|\t\t|\tscientific name\t|\n",
                "2\t|\tBacteria\t|\t\t|\tscientific name\t|\n",
                "2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n",
                "40674\t|\tMammalia\t|\t\t|\tscientific name\t|\n",
                "9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n",
                "562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n",
            ),
        )?;
        let pvtax_path = dir.join("tax.pvtax");
        let src = TaxonomyInputSource::detect(&tax_dir)?;
        TaxPvtaxBuilder::build_to_file(&src, &pvtax_path, "test")?;
        Ok(Arc::new(TaxPvtaxView::open(
            &pvtax_path,
            IntegrityPolicy::VerifyAllCrc32c,
        )?))
    }

    #[derive(Clone, Copy)]
    struct FixtureChainSpec<'a> {
        acc: &'a str,
        sec: Option<&'a str>,
        seq_str: &'a str,
        tax: Option<u32>,
        src: StructureSource,
        qual_q: u8,
        cof: Option<&'a str>,
    }

    fn push_fixture_chain(
        pw: &mut StructureVaultWriter,
        spec: FixtureChainSpec<'_>,
    ) -> anyhow::Result<()> {
        let residues: Vec<Residue> = spec
            .seq_str
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let angles = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
        let span = CanonicalSpan0::from_raw(0, u16::try_from(residues.len())?).unwrap();
        pw.add_chain(P3dChainInput {
            accession: spec.acc.to_owned(),
            secondary_accession: spec.sec.map(str::to_owned),
            description: format!("Chain {} kinase catalytic", spec.acc),
            tax_id: spec.tax.and_then(TaxId::new),
            residues,
            span,
            resolution: spec
                .src
                .is_experimental()
                .then(|| ExperimentalResolution::from_hundredths(180))
                .flatten(),
            source: spec.src,
            col0_quality_q: spec.qual_q,
            col1_worst_quality_q: spec.qual_q.saturating_sub(8),
            states_3di: extract_3di_sequence(&atoms),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: spec
                .cof
                .and_then(CofactorCode::from_ascii_trimmed)
                .into_iter()
                .collect(),
            cofactor_contact_positions: spec.cof.map_or_else(Vec::new, |_| vec![3, 6]),
        })?;
        Ok(())
    }

    fn build_demorgan_p3d(
        dir: &std::path::Path,
        seq_egfr: &str,
        seq_ecoli: &str,
        seq_orphan: &str,
    ) -> anyhow::Result<Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
        let p3d_path = dir.join("structures.p3d");
        let mut pw = StructureVaultWriter::new();
        for spec in [
            FixtureChainSpec {
                acc: "AF-P00533-F1",
                sec: Some("EGFR_HUMAN"),
                seq_str: seq_egfr,
                tax: Some(9606),
                src: StructureSource::AfdbSwissProt,
                qual_q: 93,
                cof: Some("ATP"),
            },
            FixtureChainSpec {
                acc: "1M17_A",
                sec: Some("P00533"),
                seq_str: seq_egfr,
                tax: Some(9606),
                src: StructureSource::WwPdb,
                qual_q: 38,
                cof: Some("ZN"),
            },
            FixtureChainSpec {
                acc: "P0A6F5",
                sec: Some("CH60_ECOLI"),
                seq_str: seq_ecoli,
                tax: Some(562),
                src: StructureSource::AfdbSwissProt,
                qual_q: 78,
                cof: None,
            },
            FixtureChainSpec {
                acc: "7ORP_A",
                sec: None,
                seq_str: seq_orphan,
                tax: None,
                src: StructureSource::WwPdb,
                qual_q: 52,
                cof: None,
            },
        ] {
            push_fixture_chain(&mut pw, spec)?;
        }
        pw.finish(&p3d_path)?;
        Ok(Arc::new(StructureVaultReader::open(
            LocalP3dMmapStorage::open(&p3d_path)?,
        )?))
    }

    fn build_demorgan_fixture() -> anyhow::Result<DeMorganTestFixture> {
        let tmp = tempfile::tempdir()?;
        let pvtax = build_synthetic_pvtax(tmp.path())?;
        let seq_egfr = "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVW";
        let seq_ecoli = "MKTIILSYIFCLVFADDDDDDDDDDEEEEEEEEEEKKKKKKKKKKRRRRRRRRRRHHHHH";
        let seq_orphan = "MGGGGGGGGGGSSSSSSSSSSTTTTTTTTTTAAAAAAAAAAVVVVVVVVVVLLLLLLLLL";
        let p3d = build_demorgan_p3d(tmp.path(), seq_egfr, seq_ecoli, seq_orphan)?;

        let sprot_sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n#=GF ID Sprot1\n#=GF AC PF90001.1\n",
                "#=GS sp|P00533|EGFR_HUMAN DE Receptor tyrosine-protein kinase EGFR OS=Homo sapiens OX=9606 GN=EGFR EC=2.7.10.1 SL=Cell_membrane PE=1 SV=2\n",
                "sp|P00533|EGFR_HUMAN {seq_egfr}\n//\n",
                "# STOCKHOLM 1.0\n#=GF ID Sprot2\n#=GF AC PF90002.1\n",
                "#=GS sp|P0A6F5|CH60_ECOLI DE Chaperonin GroEL OS=Escherichia coli OX=562 GN=groL EC=5.6.1.7 SL=Cytoplasm PE=1 SV=1\n",
                "sp|P0A6F5|CH60_ECOLI {seq_ecoli}\n//\n",
            ),
            seq_egfr = seq_egfr,
            seq_ecoli = seq_ecoli
        );
        let sprot_path = tmp.path().join("sprot.pvault");
        let mut sw = VaultWriter::new(TopologyMode::Monolithic);
        sw.set_taxonomy_fallback(Arc::clone(&pvtax));
        parse_stockholm_stream(Cursor::new(sprot_sto.as_bytes()), |c| sw.add_cluster(c))?;
        sw.finish(&sprot_path)?;
        let sprot_reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&sprot_path)?)?
                .with_taxonomy(Arc::clone(&pvtax)),
        );
        let sprot_svc = VaultService::new(sprot_reader).with_structure_vault(Arc::clone(&p3d));

        let pfam_sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n#=GF ID Pkinase\n#=GF AC PF00069.1\n",
                "#=GS P00533_HUMAN/1-30 DE Kinase N-lobe TaxID=9606\n",
                "P00533_HUMAN/1-30 {d1}\n//\n",
                "# STOCKHOLM 1.0\n#=GF ID Pkinase_Tyr\n#=GF AC PF07714.1\n",
                "#=GS P00533_HUMAN/31-60 DE Kinase C-lobe TaxID=9606\n",
                "P00533_HUMAN/31-60 {d2}\n//\n",
            ),
            d1 = &seq_egfr[0..30],
            d2 = &seq_egfr[30..60],
        );
        let pfam_path = tmp.path().join("pfam_a.pvault");
        let mut fw = VaultWriter::new(TopologyMode::Monolithic);
        fw.set_taxonomy_fallback(Arc::clone(&pvtax));
        parse_stockholm_stream(Cursor::new(pfam_sto.as_bytes()), |c| {
            let tiers = vec![PfamTier::Seed as u8; c.members.len()];
            fw.add_cluster_with_tiers(c, &tiers)
        })?;
        fw.finish(&pfam_path)?;
        let pfam_reader =
            Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?.with_taxonomy(pvtax));
        let pfam_svc = VaultService::new(pfam_reader).with_structure_vault(Arc::clone(&p3d));

        let mut u_p3d = RoaringBitmap::new();
        u_p3d.insert_range(0..4);
        Ok(DeMorganTestFixture {
            _tmp: tmp,
            p3d,
            sprot_svc,
            pfam_svc,
            u_p3d,
        })
    }

    const ALL_66_CANONICAL_CLAUSE_PAIRS: &[(&str, Option<&str>)] = &[
        ("tax_id = 9606", Some("tax_id != 9606")),
        ("clade = 'Mammalia'", Some("clade != 'Mammalia'")),
        ("species = 'HUMAN'", Some("species != 'HUMAN'")),
        ("family = 'PF00069'", Some("family != 'PF00069'")),
        ("family_id = 0", Some("family_id != 0")),
        ("cluster_id = 0", Some("cluster_id != 0")),
        ("seq_id = 0", Some("seq_id != 0")),
        ("accession = 'P00533'", Some("accession != 'P00533'")),
        ("gene = 'EGFR'", Some("gene != 'EGFR'")),
        ("description ~= 'kinase'", Some("description !~= 'kinase'")),
        ("pe = 1", Some("pe != 1")),
        ("reviewed = true", Some("reviewed = false")),
        ("has_3d = true", Some("has_3d = false")),
        ("tier = 'seed'", Some("tier != 'seed'")),
        (
            "arch = 'PF00069~PF07714'",
            Some("arch != 'PF00069~PF07714'"),
        ),
        ("ec = '2.7.10.1'", Some("ec != '2.7.10.1'")),
        (
            "location = 'cell_membrane'",
            Some("location != 'cell_membrane'"),
        ),
        ("cluster_size = 1", Some("cluster_size != 1")),
        ("centroid_len = 60", Some("centroid_len != 60")),
        ("conserved_pct >= 50.0", None),
        ("len >= 60", None),
        ("pct_id = 100", Some("pct_id != 100")),
        ("cov = 100", Some("cov != 100")),
        ("is_centroid = true", Some("is_centroid = false")),
        ("pi >= 6.5", None),
        ("charge <= 0.0", None),
        ("gravy < 0.0", None),
        ("cys >= 1", None),
        ("cys_pct >= 1.0", None),
        ("aromatic_pct >= 5.0", None),
        ("trp_tyr >= 2", None),
        ("seq_entropy >= 2.0", None),
        ("mw >= 5000.0", None),
        ("aliphatic_index >= 50.0", None),
        ("pro >= 1", None),
        ("pro_pct >= 1.0", None),
        ("a280 >= 0.5", None),
        ("fcr >= 0.1", None),
        ("max_hydro_19 >= 0.0", None),
        ("tm_helices = 0", Some("tm_helices != 0")),
        (
            "has_signal_peptide = false",
            Some("has_signal_peptide = true"),
        ),
        ("coiled_coils = 0", Some("coiled_coils != 0")),
        ("longest_idr >= 20", None),
        (
            "has_intact_n_term = true",
            Some("has_intact_n_term = false"),
        ),
        (
            "has_intact_c_term = true",
            Some("has_intact_c_term = false"),
        ),
        ("motif = 'C-x(1,4)-H'", Some("motif != 'C-x(1,4)-H'")),
        ("n_term_gravy >= -1.0", None),
        ("c_term_gravy >= -1.0", None),
        ("n_term_charge >= -5.0", None),
        ("c_term_charge >= -5.0", None),
        ("plddt >= 85", None),
        ("min_plddt >= 75", None),
        ("b_factor <= 25.0", None),
        ("max_b_factor <= 30.0", None),
        ("resolution <= 2.0", None),
        ("source = 'pdb'", Some("source != 'pdb'")),
        ("license = 'cc-by-4.0'", Some("license != 'cc-by-4.0'")),
        ("cofactor = 'ZN'", Some("cofactor != 'ZN'")),
        ("conformations >= 1", None),
        ("helix_pct >= 10.0", None),
        ("sheet_pct >= 0.0", None),
        ("coil_pct >= 0.0", None),
        ("motif_3di = 'S-x-S'", Some("motif_3di != 'S-x-S'")),
        ("hinge_residues >= 0", None),
        ("hinge_rmsd >= 0.0", None),
        ("triad = 'C-H:2.0..15.0'", Some("triad != 'C-H:2.0..15.0'")),
    ];

    fn arb_chain_expr() -> impl Strategy<Value = FilterExpr> {
        let leaf = (0..ALL_66_CANONICAL_CLAUSE_PAIRS.len(), any::<bool>()).prop_map(
            |(idx, use_inline_neg)| {
                let (pos_s, neg_opt) = ALL_66_CANONICAL_CLAUSE_PAIRS[idx];
                let raw = if use_inline_neg {
                    neg_opt.unwrap_or(pos_s)
                } else {
                    pos_s
                };
                FilterExpr::parse(raw).expect("valid canonical leaf")
            },
        );
        leaf.prop_recursive(3, 16, 3, |inner| {
            prop_oneof![
                inner.clone().prop_map(|e| FilterExpr::Not(Box::new(e))),
                inner
                    .clone()
                    .prop_map(|e| FilterExpr::ClustersOf(Box::new(e))),
                prop::collection::vec(inner.clone(), 1..=3).prop_map(FilterExpr::And),
                prop::collection::vec(inner, 1..=3).prop_map(FilterExpr::Or),
            ]
        })
    }

    #[test]
    fn test_all_66_canonical_fields_partition_u_p3d_and_inline_negation_matches_not()
    -> anyhow::Result<()> {
        assert_eq!(
            ALL_66_CANONICAL_CLAUSE_PAIRS.len(),
            CanonicalFilterField::ALL.len(),
            "Clause table must cover all 66 CanonicalFilterField variants"
        );
        let fx = build_demorgan_fixture()?;
        let services = [&fx.sprot_svc, &fx.pfam_svc];

        for &(pos_raw, neg_opt) in ALL_66_CANONICAL_CLAUSE_PAIRS {
            let pos_expr = FilterExpr::parse(pos_raw)?;
            let not_pos_expr = FilterExpr::Not(Box::new(pos_expr.clone()));
            let pos_bm = eval_p3d_chain_filter_expr(&fx.p3d, &services, &pos_expr)?;
            let not_bm = eval_p3d_chain_filter_expr(&fx.p3d, &services, &not_pos_expr)?;
            assert!(
                (&pos_bm & &not_bm).is_empty(),
                "Overlap on {pos_raw}: pos={pos_bm:?}, not={not_bm:?}"
            );
            assert_eq!(
                &pos_bm | &not_bm,
                fx.u_p3d,
                "Non-exhaustive partition on {pos_raw}: pos={pos_bm:?}, not={not_bm:?}"
            );
            if let Some(neg_raw) = neg_opt
                && !pos_raw.starts_with("motif_3di")
            {
                let neg_expr = FilterExpr::parse(neg_raw)?;
                let inline_neg_bm = eval_p3d_chain_filter_expr(&fx.p3d, &services, &neg_expr)?;
                assert_eq!(
                    inline_neg_bm, not_bm,
                    "Inline negation '{neg_raw}' diverged from 'NOT ({pos_raw})'"
                );
            }
        }

        let mut expected_egfr = RoaringBitmap::new();
        for tok in ["1M17_A", "AF-P00533-F1"] {
            for sid in fx.p3d.companion_p1d().metadata().lookup_all_accessions(tok) {
                expected_egfr.insert(sid.get());
            }
        }
        assert_eq!(expected_egfr.len(), 2);
        let expected_non_egfr = &fx.u_p3d - &expected_egfr;
        let fam_pos = eval_p3d_chain_filter_expr(
            &fx.p3d,
            &services,
            &FilterExpr::parse("family = 'PF00069'")?,
        )?;
        let fam_neg = eval_p3d_chain_filter_expr(
            &fx.p3d,
            &services,
            &FilterExpr::parse("family != 'PF00069'")?,
        )?;
        assert_eq!(fam_pos, expected_egfr);
        assert_eq!(fam_neg, expected_non_egfr);
        Ok(())
    }

    #[test]
    fn proptest_66_field_u_p3d_boolean_algebra_and_de_morgan_laws() -> anyhow::Result<()> {
        let fx = build_demorgan_fixture()?;
        let services = [&fx.sprot_svc, &fx.pfam_svc];
        let mut runner =
            proptest::test_runner::TestRunner::new(proptest::test_runner::Config::with_cases(64));
        runner
            .run(&(arb_chain_expr(), arb_chain_expr()), |(a, b)| {
                let bm_a = eval_p3d_chain_filter_expr(&fx.p3d, &services, &a).unwrap();
                let bm_b = eval_p3d_chain_filter_expr(&fx.p3d, &services, &b).unwrap();
                let bm_not_a = eval_p3d_chain_filter_expr(
                    &fx.p3d,
                    &services,
                    &FilterExpr::Not(Box::new(a.clone())),
                )
                .unwrap();
                prop_assert!((&bm_a & &bm_not_a).is_empty());
                prop_assert_eq!(&bm_a | &bm_not_a, fx.u_p3d.clone());

                // De Morgan: NOT (A AND B) == (NOT A) OR (NOT B)
                let lhs = eval_p3d_chain_filter_expr(
                    &fx.p3d,
                    &services,
                    &FilterExpr::Not(Box::new(FilterExpr::And(vec![a.clone(), b.clone()]))),
                )
                .unwrap();
                let rhs = eval_p3d_chain_filter_expr(
                    &fx.p3d,
                    &services,
                    &FilterExpr::Or(vec![
                        FilterExpr::Not(Box::new(a)),
                        FilterExpr::Not(Box::new(b)),
                    ]),
                )
                .unwrap();
                prop_assert_eq!(lhs, rhs);
                let _ = bm_b;
                Ok(())
            })
            .expect("66-field U_p3d De Morgan proptest");
        Ok(())
    }
}
