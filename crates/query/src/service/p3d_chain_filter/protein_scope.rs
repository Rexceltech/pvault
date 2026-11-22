//! Option A `protein(...)` Scope Evaluator & Chimeric M:1 Row-Coupling Engine
//! (`pvault_query::service::p3d_chain_filter::protein_scope`, `INV-P3D-PROTEIN-AUTHORITY-6`).
//!
//! Restricts `protein(...)` on `FROM structures` strictly to `full_length_scope`
//! (`FullLengthProtein`-owned chains via authority-ordered disjoint slices), strictly excluding
//! both orphan chains and `DomainSlice`-only chains. Orthogonal domain-layer predicates (`arch`,
//! `tier`, and `DomainSlice`-only `family` / `family_id`) remain valid inside `protein(...)` and
//! intersect cleanly with `sub_scope ⊆ entry_scope ∩ full_length_scope`.

use super::projection::{
    project_chain_scope_to_service_seqs, project_service_seq_bitmap_to_chains,
};
use super::{
    P3dChainEvalCtx, ProteinClusterClosure, ProteinOwnership, ProteinOwnershipRef,
    child_eval_order_key, expr_contains_clade, prepare_p3d_relational_arch_rewrite,
    select_relational_expr_for_svc, service_matches_vault_name,
};
use crate::dsl::{DomainLayerRole, FieldPredicate, FilterExpr, ScopedBitmap};
use crate::service::VaultService;
use crate::service::discovery::federated_filter::{
    expr_contains_domain_arch, vault_supports_domain_arch,
};
use pvault_core::types::SeqId;
use pvault_storage::backend::VaultStorage;
use pvault_storage::metadata::{FamilyMappingMode, MonotonicRunBitmap};
use roaring::RoaringBitmap;

/// Closed layer classification for expressions evaluated inside `FROM structures` `protein(...)`
/// (`Option<ProteinExprLayer>` is 1 byte via niche optimization, `INV-P3D-PROTEIN-AUTHORITY-6`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ProteinExprLayer {
    /// Orthogonal domain-annotation predicate (`DomainArch`, `Tier`, or Pfam-only `FamilyName`/`FamilyId`).
    DomainOnly = 1,
    /// Positive, `Not`-free, `All`-free, domain-free, `PredicatePolarity::Negated`-free full-length
    /// subtree evaluated strictly row-coupled over disjoint `FullLengthProtein` slices.
    FullLengthCoupled = 2,
    /// Chain-constant atom (`Not`, `All`, `Empty`, `Protein`, `ClustersOf`, inline-negated leaf),
    /// mixed-polarity `DescriptionFused`, or Boolean `And`/`Or` combining layers.
    Mixed = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ProteinExprLayer>>() == 1);

/// Evaluates `protein(inner)` over `entry_scope ⊆ U_p3d` under the Option A contract
/// (`sub_scope = entry_scope ∩ full_length_scope`).
pub(super) fn eval_protein_scope_in_chain_space<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    inner: &FilterExpr,
    entry_scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    // Fail closed upfront when `arch` appears inside `protein(...)` on a zero-.pdom catalog,
    // even when zero `FullLengthProtein` vaults are attached or `entry_scope` is empty
    // (`INV-P3D-CHAIN-EXPLAIN-AND-ARCH-5`).
    let _ = prepare_p3d_relational_arch_rewrite(ctx, inner)?;
    if entry_scope.is_empty() || ctx.topology.protein_services().is_empty() {
        return Ok(RoaringBitmap::new());
    }
    let ownership_ref = ctx
        .topology
        .resolve_protein_ownership(ctx.p3d, &ctx.u_p3d, entry_scope);
    let ownership = ownership_ref.as_ownership();
    // Entry Clipping (`INV-P3D-PROTEIN-AUTHORITY-6`): every recursive call operates strictly on
    // `sub_scope ⊆ entry_scope ∩ full_length_scope`, preserving `eval(E, S) ⊆ S`.
    let sub_scope = entry_scope & &ownership.full_length_scope;
    if sub_scope.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    eval_protein_scope_expr(ctx, ownership, inner, &sub_scope)
}

#[inline]
fn is_domain_layer_pred<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    pred: &FieldPredicate,
) -> bool {
    match pred.canonical_field().capabilities().domain_layer_role {
        DomainLayerRole::Always => true,
        DomainLayerRole::WhenExplicitFamilyOnly => {
            !ctx.topology.domain_services().is_empty()
                && !ctx.topology.protein_services().iter().any(|svc| {
                    svc.reader().metadata().family_mapping_mode()
                        == FamilyMappingMode::ExplicitFamilyNames
                })
        }
        DomainLayerRole::Never => false,
    }
}

#[inline]
fn is_domain_only_scoped_bitmap<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    sb: &ScopedBitmap,
) -> bool {
    let ScopedBitmap::VaultSeqs {
        vault: Some(target),
        ..
    } = sb
    else {
        return false;
    };
    !ctx.topology
        .protein_services()
        .iter()
        .any(|&svc| service_matches_vault_name(svc, target))
        && ctx
            .topology
            .domain_services()
            .iter()
            .any(|&svc| service_matches_vault_name(svc, target))
}

fn rewrite_foreign_vault_bitmaps_for_svc<S: VaultStorage>(
    svc: &VaultService<S>,
    expr: &FilterExpr,
) -> FilterExpr {
    match expr {
        FilterExpr::Bitmap(ScopedBitmap::VaultSeqs {
            vault: Some(target),
            ..
        }) if !service_matches_vault_name(svc, target) => FilterExpr::Empty,
        FilterExpr::And(children) => FilterExpr::And(
            children
                .iter()
                .map(|c| rewrite_foreign_vault_bitmaps_for_svc(svc, c))
                .collect(),
        ),
        FilterExpr::Or(children) => FilterExpr::Or(
            children
                .iter()
                .map(|c| rewrite_foreign_vault_bitmaps_for_svc(svc, c))
                .collect(),
        ),
        FilterExpr::Not(inner) => {
            FilterExpr::Not(Box::new(rewrite_foreign_vault_bitmaps_for_svc(svc, inner)))
        }
        FilterExpr::ClustersOf(inner) => {
            FilterExpr::ClustersOf(Box::new(rewrite_foreign_vault_bitmaps_for_svc(svc, inner)))
        }
        FilterExpr::Chain(inner) => {
            FilterExpr::Chain(Box::new(rewrite_foreign_vault_bitmaps_for_svc(svc, inner)))
        }
        FilterExpr::Protein(inner) => {
            FilterExpr::Protein(Box::new(rewrite_foreign_vault_bitmaps_for_svc(svc, inner)))
        }
        other => other.clone(),
    }
}

fn classify_protein_expr<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    expr: &FilterExpr,
) -> ProteinExprLayer {
    match expr {
        FilterExpr::All
        | FilterExpr::Empty
        | FilterExpr::Handle(_)
        | FilterExpr::Not(_)
        | FilterExpr::Protein(_)
        | FilterExpr::ClustersOf(_) => ProteinExprLayer::Mixed,
        FilterExpr::Abs(abs) => {
            let lowered = crate::dsl::optimizer::abs::lower_abs_predicate(
                abs,
                crate::dsl::OptimizerUniverseScope::ProteinScope,
            );
            classify_protein_expr(ctx, &lowered)
        }
        FilterExpr::Chain(_) => ProteinExprLayer::FullLengthCoupled,
        FilterExpr::Bitmap(sb) => match sb {
            ScopedBitmap::P3dChains { .. } => ProteinExprLayer::Mixed,
            ScopedBitmap::VaultSeqs { .. } if is_domain_only_scoped_bitmap(ctx, sb) => {
                ProteinExprLayer::DomainOnly
            }
            ScopedBitmap::VaultSeqs { .. } => ProteinExprLayer::FullLengthCoupled,
        },
        FilterExpr::Pred(FieldPredicate::DescriptionFused(fused)) => {
            if fused.preds.iter().all(|sp| !sp.split_negation().1) {
                ProteinExprLayer::FullLengthCoupled
            } else {
                ProteinExprLayer::Mixed
            }
        }
        FilterExpr::Pred(p) => {
            if is_domain_layer_pred(ctx, p) {
                ProteinExprLayer::DomainOnly
            } else if p.split_negation().is_some() {
                ProteinExprLayer::Mixed
            } else {
                ProteinExprLayer::FullLengthCoupled
            }
        }
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            if !children.is_empty()
                && children
                    .iter()
                    .all(|c| classify_protein_expr(ctx, c) == ProteinExprLayer::FullLengthCoupled)
            {
                ProteinExprLayer::FullLengthCoupled
            } else {
                ProteinExprLayer::Mixed
            }
        }
    }
}

fn is_chain_constant_protein_atom<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    expr: &FilterExpr,
) -> bool {
    match expr {
        FilterExpr::All
        | FilterExpr::Empty
        | FilterExpr::Handle(_)
        | FilterExpr::Not(_)
        | FilterExpr::Protein(_)
        | FilterExpr::ClustersOf(_) => true,
        FilterExpr::Abs(abs) => {
            let lowered = crate::dsl::optimizer::abs::lower_abs_predicate(
                abs,
                crate::dsl::OptimizerUniverseScope::ProteinScope,
            );
            is_chain_constant_protein_atom(ctx, &lowered)
        }
        FilterExpr::Bitmap(sb) => {
            matches!(sb, ScopedBitmap::P3dChains { .. }) || is_domain_only_scoped_bitmap(ctx, sb)
        }
        FilterExpr::Pred(FieldPredicate::DescriptionFused(_))
        | FilterExpr::And(_)
        | FilterExpr::Or(_)
        | FilterExpr::Chain(_) => false,
        FilterExpr::Pred(p) => is_domain_layer_pred(ctx, p) || p.split_negation().is_some(),
    }
}

fn expr_has_positive_full_length_leaf<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    expr: &FilterExpr,
) -> bool {
    match expr {
        FilterExpr::All
        | FilterExpr::Empty
        | FilterExpr::Handle(_)
        | FilterExpr::Not(_)
        | FilterExpr::Protein(_)
        | FilterExpr::ClustersOf(_) => false,
        FilterExpr::Abs(abs) => {
            let lowered = crate::dsl::optimizer::abs::lower_abs_predicate(
                abs,
                crate::dsl::OptimizerUniverseScope::ProteinScope,
            );
            expr_has_positive_full_length_leaf(ctx, &lowered)
        }
        FilterExpr::Chain(_) => true,
        FilterExpr::Bitmap(sb) => {
            matches!(sb, ScopedBitmap::VaultSeqs { .. }) && !is_domain_only_scoped_bitmap(ctx, sb)
        }
        FilterExpr::Pred(FieldPredicate::DescriptionFused(fused)) => {
            fused.preds.iter().any(|sp| !sp.split_negation().1)
        }
        FilterExpr::Pred(p) => !is_domain_layer_pred(ctx, p) && p.split_negation().is_none(),
        FilterExpr::And(children) | FilterExpr::Or(children) => children
            .iter()
            .any(|c| expr_has_positive_full_length_leaf(ctx, c)),
    }
}

fn eval_single_full_length_expr_on_svc<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    svc: &VaultService<S>,
    expr: &FilterExpr,
    cand_seqs: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if cand_seqs.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    let has_any_tax =
        ctx.p3d.metadata().taxonomy().is_some() || ctx.topology.fallback_pvtax().is_some();
    if expr_contains_clade(expr) && svc.reader().metadata().taxonomy().is_none() && has_any_tax {
        return Ok(RoaringBitmap::new());
    }
    let svc_expr = rewrite_foreign_vault_bitmaps_for_svc(svc, expr);
    svc.eval_expr_with_candidates_and_precision(&svc_expr, Some(cand_seqs), ctx.float_precision)
}

fn eval_full_length_coupled_in_protein_scope<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    ownership: &ProteinOwnership<'_, S>,
    expr: &FilterExpr,
    sub_scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if sub_scope.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    let mut out = RoaringBitmap::new();
    for (svc, slice_owned) in &ownership.slices {
        // Per-Slice Clipping: intersect cached global slice with active `sub_scope` BEFORE
        // projecting chains to `.pvault` `SeqId`s.
        let owned_in_scope = slice_owned & sub_scope;
        if owned_in_scope.is_empty() {
            continue;
        }
        let svc_cands =
            project_chain_scope_to_service_seqs(ctx.p3d, &ctx.u_p3d, svc, &owned_in_scope);
        if svc_cands.is_empty() {
            continue;
        }
        let seq_bm = eval_single_full_length_expr_on_svc(ctx, svc, expr, &svc_cands)?;
        if !seq_bm.is_empty() {
            let mut proj = project_service_seq_bitmap_to_chains(svc, ctx.p3d, &seq_bm);
            proj &= &owned_in_scope;
            out |= proj;
        }
    }
    Ok(out)
}

fn eval_domain_layer_positive_expr<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    pos_expr: &FilterExpr,
    sub_scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if sub_scope.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    if let FilterExpr::Bitmap(ScopedBitmap::VaultSeqs {
        vault: Some(target),
        seq_ids,
    }) = pos_expr
    {
        if seq_ids.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        let mut out = RoaringBitmap::new();
        for &svc in ctx.topology.domain_services() {
            if service_matches_vault_name(svc, target) {
                out |= project_service_seq_bitmap_to_chains(svc, ctx.p3d, seq_ids);
            }
        }
        return Ok(&out & sub_scope);
    }
    let has_arch = expr_contains_domain_arch(pos_expr);
    let rewritten_arch = prepare_p3d_relational_arch_rewrite(ctx, pos_expr)?;
    let mut out = RoaringBitmap::new();
    for &svc in ctx.topology.domain_services() {
        let svc_cands = project_chain_scope_to_service_seqs(ctx.p3d, &ctx.u_p3d, svc, sub_scope);
        if svc_cands.is_empty() {
            continue;
        }
        let eff_expr = select_relational_expr_for_svc(svc, pos_expr, rewritten_arch.as_ref());
        let seq_bm = svc.eval_expr_with_candidates_and_precision(
            eff_expr,
            Some(&svc_cands),
            ctx.float_precision,
        )?;
        out |= project_service_seq_bitmap_to_chains(svc, ctx.p3d, &seq_bm);
    }
    if has_arch {
        for &svc in ctx.topology.protein_services() {
            if !vault_supports_domain_arch(svc) {
                continue;
            }
            let svc_cands =
                project_chain_scope_to_service_seqs(ctx.p3d, &ctx.u_p3d, svc, sub_scope);
            if svc_cands.is_empty() {
                continue;
            }
            let seq_bm = svc.eval_expr_with_candidates_and_precision(
                pos_expr,
                Some(&svc_cands),
                ctx.float_precision,
            )?;
            out |= project_service_seq_bitmap_to_chains(svc, ctx.p3d, &seq_bm);
        }
    }
    Ok(&out & sub_scope)
}

/// Evaluates `expr` inside `protein(...)` assuming `sub_scope ⊆ entry_scope ∩ full_length_scope`.
fn eval_protein_scope_expr<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    ownership: &ProteinOwnership<'_, S>,
    expr: &FilterExpr,
    sub_scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if sub_scope.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    match expr {
        FilterExpr::All => Ok(sub_scope.clone()),
        FilterExpr::Empty => Ok(RoaringBitmap::new()),
        FilterExpr::Abs(abs) => {
            let lowered = crate::dsl::optimizer::abs::lower_abs_predicate(
                abs,
                crate::dsl::OptimizerUniverseScope::ProteinScope,
            );
            eval_protein_scope_expr(ctx, ownership, &lowered, sub_scope)
        }
        FilterExpr::Handle(h) => {
            anyhow::bail!("Unresolved handle '@{h}' inside protein(...) filter expression")
        }
        FilterExpr::Bitmap(ScopedBitmap::P3dChains { chain_ids }) => {
            Ok((chain_ids.as_ref() & &ctx.u_p3d) & sub_scope)
        }
        FilterExpr::Protein(inner) => eval_protein_scope_expr(ctx, ownership, inner, sub_scope),
        FilterExpr::ClustersOf(inner) => {
            eval_clusters_of_in_protein_scope(ctx, ownership, inner, sub_scope)
        }
        FilterExpr::Not(inner) => {
            let matched = eval_protein_scope_expr(ctx, ownership, inner, sub_scope)?;
            Ok(sub_scope - &matched)
        }
        _ => match classify_protein_expr(ctx, expr) {
            ProteinExprLayer::FullLengthCoupled => {
                eval_full_length_coupled_in_protein_scope(ctx, ownership, expr, sub_scope)
            }
            ProteinExprLayer::DomainOnly => eval_domain_layer_item(ctx, expr, sub_scope),
            ProteinExprLayer::Mixed => eval_mixed_protein_expr(ctx, ownership, expr, sub_scope),
        },
    }
}

/// Evaluates `clusters_of(inner)` inside Option A `protein(...)` scope:
/// 1. Builds the 1-hop `FullLengthProtein` cluster closure of `sub_scope` and resolves Option A
///    ownership over `closure.closure_chains` when narrow `entry_scope` crosses local ownership.
/// 2. Evaluates Domain 1 linked seeds via `eval_protein_scope_expr` (preserving mixed
///    domain-layer + full-length conjunctions, chimeric M:1 row-coupling, and `eval(P) ⊆ eval(clusters_of(P))`).
/// 3. Expands surviving seeds across `FullLengthProtein` clusters and evaluates Domain 2 1D-only
///    (`has_3d = false`) seeds under unified Strong Kleene `K3` unannotated-domain-layer rewriting.
fn eval_clusters_of_in_protein_scope<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    ownership: &ProteinOwnership<'_, S>,
    inner: &FilterExpr,
    sub_scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if sub_scope.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    let closure = ProteinClusterClosure::build(ctx, sub_scope);
    let closure_ownership_ref = if closure
        .closure_chains
        .is_subset(&ownership.full_length_scope)
    {
        None
    } else {
        Some(
            ctx.topology
                .resolve_protein_ownership(ctx.p3d, &ctx.u_p3d, &closure.closure_chains),
        )
    };
    let closure_ownership = closure_ownership_ref
        .as_ref()
        .map_or(ownership, ProteinOwnershipRef::as_ownership);
    let closure_sub_scope = &closure.closure_chains & &closure_ownership.full_length_scope;

    let seed_chains = eval_protein_scope_expr(ctx, closure_ownership, inner, &closure_sub_scope)?;
    let mut expanded = seed_chains.clone();
    ProteinClusterClosure::expand_seed_chains(ctx, &seed_chains, &mut expanded);
    closure.eval_unlinked_seeds(ctx, inner, &mut expanded)?;

    Ok(&expanded & sub_scope)
}

fn eval_domain_layer_item<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    expr: &FilterExpr,
    sub_scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if let FilterExpr::Pred(p) = expr
        && let Some(pos_p) = p.split_negation()
    {
        let pos_bm = eval_domain_layer_positive_expr(ctx, &FilterExpr::Pred(pos_p), sub_scope)?;
        return Ok(sub_scope - &pos_bm);
    }
    eval_domain_layer_positive_expr(ctx, expr, sub_scope)
}

fn eval_mixed_protein_expr<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    ownership: &ProteinOwnership<'_, S>,
    expr: &FilterExpr,
    sub_scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    match expr {
        FilterExpr::Pred(FieldPredicate::DescriptionFused(fused)) => {
            let children: Vec<FilterExpr> = fused
                .preds
                .iter()
                .cloned()
                .map(|sp| FilterExpr::Pred(FieldPredicate::Description(sp)))
                .collect();
            eval_mixed_protein_and(ctx, ownership, &children, sub_scope)
        }
        FilterExpr::Pred(p) => {
            if let Some(pos_p) = p.split_negation() {
                let pos_bm =
                    eval_protein_scope_expr(ctx, ownership, &FilterExpr::Pred(pos_p), sub_scope)?;
                return Ok(sub_scope - &pos_bm);
            }
            eval_full_length_coupled_in_protein_scope(ctx, ownership, expr, sub_scope)
        }
        FilterExpr::Or(children) => eval_mixed_protein_or(ctx, ownership, children, sub_scope),
        FilterExpr::And(children) => eval_mixed_protein_and(ctx, ownership, children, sub_scope),
        _ => eval_protein_scope_expr(ctx, ownership, expr, sub_scope),
    }
}

fn eval_mixed_protein_or<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    ownership: &ProteinOwnership<'_, S>,
    children: &[FilterExpr],
    sub_scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if sub_scope.is_empty() || children.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    let mut order: Vec<usize> = (0..children.len()).collect();
    order.sort_by_key(|&idx| child_eval_order_key(&children[idx]));
    let mut acc = RoaringBitmap::new();
    for idx in order {
        let rem = sub_scope - &acc;
        if rem.is_empty() {
            break;
        }
        acc |= eval_protein_scope_expr(ctx, ownership, &children[idx], &rem)?;
    }
    Ok(acc)
}

fn flatten_protein_and_items(children: &[FilterExpr], out: &mut Vec<FilterExpr>) {
    for c in children {
        match c {
            FilterExpr::And(nested) => flatten_protein_and_items(nested, out),
            FilterExpr::Abs(abs) => {
                let lowered = crate::dsl::optimizer::abs::lower_abs_predicate(
                    abs,
                    crate::dsl::OptimizerUniverseScope::ProteinScope,
                );
                flatten_protein_and_items(std::slice::from_ref(&lowered), out);
            }
            FilterExpr::Pred(FieldPredicate::DescriptionFused(fused))
                if fused.preds.iter().any(|sp| sp.split_negation().1) =>
            {
                for sp in &fused.preds {
                    out.push(FilterExpr::Pred(FieldPredicate::Description(sp.clone())));
                }
            }
            other => out.push(other.clone()),
        }
    }
}

fn protein_and_conjunct_priority<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    expr: &FilterExpr,
) -> (u8, u8) {
    let is_deferred = matches!(
        expr,
        FilterExpr::Not(_) | FilterExpr::All | FilterExpr::ClustersOf(_)
    ) || matches!(expr, FilterExpr::Pred(p) if p.split_negation().is_some());
    let bucket = if is_deferred {
        2
    } else {
        u8::from(classify_protein_expr(ctx, expr) != ProteinExprLayer::DomainOnly)
    };
    (bucket, expr.max_cost_tier() as u8)
}

fn eval_mixed_protein_and<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    ownership: &ProteinOwnership<'_, S>,
    children: &[FilterExpr],
    sub_scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if sub_scope.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    let mut flat = Vec::with_capacity(children.len());
    flatten_protein_and_items(children, &mut flat);
    if flat.is_empty() {
        return Ok(sub_scope.clone());
    }

    // Fast path 1: pure chain-level conjunction (zero positive full-length leaves).
    if !flat
        .iter()
        .any(|c| expr_has_positive_full_length_leaf(ctx, c))
    {
        return eval_pure_chain_level_protein_and(ctx, ownership, &flat, sub_scope);
    }

    // Partition flattened conjuncts into direct chain-constant atoms, direct FullLengthCoupled
    // conjuncts, and nested mixed Or/And children mixing positive full-length leaves with atoms.
    let mut direct_chain_atoms: Vec<FilterExpr> = Vec::new();
    let mut direct_full_conjuncts: Vec<FilterExpr> = Vec::new();
    let mut nested_mixed: Vec<FilterExpr> = Vec::new();
    for item in flat {
        if classify_protein_expr(ctx, &item) == ProteinExprLayer::FullLengthCoupled {
            direct_full_conjuncts.push(item);
        } else if is_chain_constant_protein_atom(ctx, &item) {
            direct_chain_atoms.push(item);
        } else {
            nested_mixed.push(item);
        }
    }

    // Fast path 2: flat Mixed And (no nested Mixed Or child) -> selective-first narrowing with
    // zero per-edge join traversal.
    if nested_mixed.is_empty() {
        return eval_flat_mixed_protein_and(
            ctx,
            ownership,
            direct_chain_atoms,
            direct_full_conjuncts,
            sub_scope,
        );
    }

    // Exact path 3: nested Mixed And-of-Or -> per-edge `(SeqId, Chain)` evaluation preserving
    // both exact chimeric row-coupling AND zero multi-chain `1:N` SeqId smearing.
    eval_nested_mixed_protein_and(
        ctx,
        ownership,
        &direct_chain_atoms,
        direct_full_conjuncts,
        &nested_mixed,
        sub_scope,
    )
}

fn eval_pure_chain_level_protein_and<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    ownership: &ProteinOwnership<'_, S>,
    flat: &[FilterExpr],
    sub_scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let mut order: Vec<usize> = (0..flat.len()).collect();
    order.sort_by_key(|&i| protein_and_conjunct_priority(ctx, &flat[i]));
    let mut running = sub_scope.clone();
    for idx in order {
        if running.is_empty() {
            break;
        }
        running = eval_protein_scope_expr(ctx, ownership, &flat[idx], &running)?;
    }
    Ok(running)
}

fn eval_flat_mixed_protein_and<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    ownership: &ProteinOwnership<'_, S>,
    mut direct_chain_atoms: Vec<FilterExpr>,
    mut direct_full_conjuncts: Vec<FilterExpr>,
    sub_scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let full_expr = if direct_full_conjuncts.len() == 1 {
        direct_full_conjuncts.pop().unwrap_or(FilterExpr::Empty)
    } else {
        FilterExpr::And(direct_full_conjuncts)
    };
    let mut positive_chain_atoms = Vec::new();
    let mut deferred_chain_atoms = Vec::new();
    for atom in direct_chain_atoms.drain(..) {
        let is_deferred = matches!(
            atom,
            FilterExpr::Not(_) | FilterExpr::All | FilterExpr::ClustersOf(_)
        ) || matches!(&atom, FilterExpr::Pred(p) if p.split_negation().is_some());
        if is_deferred {
            deferred_chain_atoms.push(atom);
        } else {
            positive_chain_atoms.push(atom);
        }
    }
    positive_chain_atoms.sort_by_key(child_eval_order_key);
    deferred_chain_atoms.sort_by_key(child_eval_order_key);

    let mut running = sub_scope.clone();
    for atom in &positive_chain_atoms {
        if running.is_empty() {
            return Ok(running);
        }
        running = eval_protein_scope_expr(ctx, ownership, atom, &running)?;
    }
    if running.is_empty() {
        return Ok(running);
    }
    running = eval_full_length_coupled_in_protein_scope(ctx, ownership, &full_expr, &running)?;
    for atom in &deferred_chain_atoms {
        if running.is_empty() {
            return Ok(running);
        }
        running = eval_protein_scope_expr(ctx, ownership, atom, &running)?;
    }
    Ok(running)
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TriState {
    ConstFalse = 0,
    ConstTrue = 1,
    Residual = 2,
}

enum CoupledMixedNode {
    And(Vec<Self>),
    Or(Vec<Self>),
    ChainAtom(usize),
    FullExpr(usize),
}

impl CoupledMixedNode {
    fn from_expr<S: VaultStorage>(
        ctx: &P3dChainEvalCtx<'_, S>,
        expr: &FilterExpr,
        chain_exprs: &mut Vec<FilterExpr>,
        full_exprs: &mut Vec<FilterExpr>,
    ) -> Self {
        if let FilterExpr::Abs(abs) = expr {
            let lowered = crate::dsl::optimizer::abs::lower_abs_predicate(
                abs,
                crate::dsl::OptimizerUniverseScope::ProteinScope,
            );
            return Self::from_expr(ctx, &lowered, chain_exprs, full_exprs);
        }
        if classify_protein_expr(ctx, expr) == ProteinExprLayer::FullLengthCoupled {
            let idx = full_exprs.len();
            full_exprs.push(expr.clone());
            return Self::FullExpr(idx);
        }
        if is_chain_constant_protein_atom(ctx, expr) {
            let idx = chain_exprs.len();
            chain_exprs.push(expr.clone());
            return Self::ChainAtom(idx);
        }
        match expr {
            FilterExpr::And(children) => Self::And(
                children
                    .iter()
                    .map(|c| Self::from_expr(ctx, c, chain_exprs, full_exprs))
                    .collect(),
            ),
            FilterExpr::Or(children) => Self::Or(
                children
                    .iter()
                    .map(|c| Self::from_expr(ctx, c, chain_exprs, full_exprs))
                    .collect(),
            ),
            FilterExpr::Pred(FieldPredicate::DescriptionFused(fused)) => {
                // Decompose mixed-polarity DescriptionFused into positive (FullLengthCoupled)
                // and negated (chain-constant) individual terms.
                let mut kids = Vec::with_capacity(fused.preds.len());
                for sp in &fused.preds {
                    let term = FilterExpr::Pred(FieldPredicate::Description(sp.clone()));
                    if sp.split_negation().1 {
                        let idx = chain_exprs.len();
                        chain_exprs.push(term);
                        kids.push(Self::ChainAtom(idx));
                    } else {
                        let idx = full_exprs.len();
                        full_exprs.push(term);
                        kids.push(Self::FullExpr(idx));
                    }
                }
                Self::And(kids)
            }
            _ => {
                let idx = chain_exprs.len();
                chain_exprs.push(expr.clone());
                Self::ChainAtom(idx)
            }
        }
    }

    fn partial_eval_for_seq(&self, raw_sid: u32, seq_bms: &[RoaringBitmap]) -> TriState {
        match self {
            Self::FullExpr(j) => {
                if seq_bms[*j].contains(raw_sid) {
                    TriState::ConstTrue
                } else {
                    TriState::ConstFalse
                }
            }
            Self::ChainAtom(_) => TriState::Residual,
            Self::And(kids) => {
                let mut all_true = true;
                for k in kids {
                    match k.partial_eval_for_seq(raw_sid, seq_bms) {
                        TriState::ConstFalse => return TriState::ConstFalse,
                        TriState::ConstTrue => {}
                        TriState::Residual => all_true = false,
                    }
                }
                if all_true {
                    TriState::ConstTrue
                } else {
                    TriState::Residual
                }
            }
            Self::Or(kids) => {
                let mut all_false = true;
                for k in kids {
                    match k.partial_eval_for_seq(raw_sid, seq_bms) {
                        TriState::ConstTrue => return TriState::ConstTrue,
                        TriState::ConstFalse => {}
                        TriState::Residual => all_false = false,
                    }
                }
                if all_false {
                    TriState::ConstFalse
                } else {
                    TriState::Residual
                }
            }
        }
    }

    fn eval_for_pair(
        &self,
        raw_cid: u32,
        raw_sid: u32,
        chain_bms: &[RoaringBitmap],
        seq_bms: &[RoaringBitmap],
    ) -> bool {
        match self {
            Self::FullExpr(j) => seq_bms[*j].contains(raw_sid),
            Self::ChainAtom(i) => chain_bms[*i].contains(raw_cid),
            Self::And(kids) => kids
                .iter()
                .all(|k| k.eval_for_pair(raw_cid, raw_sid, chain_bms, seq_bms)),
            Self::Or(kids) => kids
                .iter()
                .any(|k| k.eval_for_pair(raw_cid, raw_sid, chain_bms, seq_bms)),
        }
    }
}

struct CoupledSlicePlan<'a> {
    top_full_expr: Option<&'a FilterExpr>,
    tree: &'a CoupledMixedNode,
    full_exprs: &'a [FilterExpr],
    chain_bms: &'a [RoaringBitmap],
}

fn eval_nested_mixed_protein_and<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    ownership: &ProteinOwnership<'_, S>,
    direct_chain_atoms: &[FilterExpr],
    direct_full_conjuncts: Vec<FilterExpr>,
    nested_mixed: &[FilterExpr],
    sub_scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let mut running = if direct_chain_atoms.is_empty() {
        sub_scope.clone()
    } else {
        eval_pure_chain_level_protein_and(ctx, ownership, direct_chain_atoms, sub_scope)?
    };
    if running.is_empty() {
        return Ok(running);
    }

    // Build compiled tree for the remaining nested mixed conjuncts (preserving exact row coupling).
    let mut chain_exprs: Vec<FilterExpr> = Vec::new();
    let mut full_exprs: Vec<FilterExpr> = Vec::new();
    let tree = CoupledMixedNode::And(
        nested_mixed
            .iter()
            .map(|c| CoupledMixedNode::from_expr(ctx, c, &mut chain_exprs, &mut full_exprs))
            .collect(),
    );

    let mut chain_bms: Vec<RoaringBitmap> = Vec::with_capacity(chain_exprs.len());
    for atom_expr in &chain_exprs {
        chain_bms.push(eval_protein_scope_expr(
            ctx, ownership, atom_expr, &running,
        )?);
    }

    let top_full_expr = match direct_full_conjuncts.len() {
        0 => None,
        1 => direct_full_conjuncts.into_iter().next(),
        _ => Some(FilterExpr::And(direct_full_conjuncts)),
    };
    let slice_plan = CoupledSlicePlan {
        top_full_expr: top_full_expr.as_ref(),
        tree: &tree,
        full_exprs: &full_exprs,
        chain_bms: &chain_bms,
    };

    // Under Option A (`running ⊆ sub_scope ⊆ full_length_scope`), every chain in `running`
    // belongs to exactly one `FullLengthProtein` slice (zero `DomainSlice`-only chains).
    let mut matched = RoaringBitmap::new();
    for (svc, slice_owned) in &ownership.slices {
        let owned_in_scope = slice_owned & &running;
        if owned_in_scope.is_empty() {
            continue;
        }
        matched |= eval_coupled_mixed_on_protein_slice(ctx, svc, &owned_in_scope, &slice_plan)?;
    }

    running &= &matched;
    Ok(running)
}

fn eval_coupled_mixed_on_protein_slice<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    svc: &VaultService<S>,
    owned_scope: &RoaringBitmap,
    plan: &CoupledSlicePlan<'_>,
) -> anyhow::Result<RoaringBitmap> {
    let mut cand_seqs = project_chain_scope_to_service_seqs(ctx.p3d, &ctx.u_p3d, svc, owned_scope);
    if cand_seqs.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    if let Some(top_expr) = plan.top_full_expr {
        cand_seqs = eval_single_full_length_expr_on_svc(ctx, svc, top_expr, &cand_seqs)?;
        if cand_seqs.is_empty() {
            return Ok(RoaringBitmap::new());
        }
    }
    let mut seq_bms: Vec<RoaringBitmap> = Vec::with_capacity(plan.full_exprs.len());
    for m_expr in plan.full_exprs {
        seq_bms.push(eval_single_full_length_expr_on_svc(
            ctx, svc, m_expr, &cand_seqs,
        )?);
    }

    let mut matched = RoaringBitmap::new();
    let mut const_true_seqs = MonotonicRunBitmap::new();
    let join_opt = svc
        .requires_p3d_join_sidecar()
        .then(|| svc.p3d_join_bitmaps())
        .flatten();
    let mut run_entries = Vec::with_capacity(8);
    let mut scratch_seq = Vec::new();
    let mut scratch_chain = Vec::new();

    for raw_sid in &cand_seqs {
        match plan.tree.partial_eval_for_seq(raw_sid, &seq_bms) {
            TriState::ConstFalse => {}
            TriState::ConstTrue => const_true_seqs.push_monotonic(raw_sid),
            TriState::Residual => {
                let Some(sid) = SeqId::new(raw_sid) else {
                    continue;
                };
                if let Some(join_idx) = join_opt {
                    join_idx.collect_entries_for_seq(sid, &mut run_entries);
                } else {
                    svc.certify_exempt_p3d_entries_for_seq(
                        ctx.p3d,
                        sid,
                        &mut run_entries,
                        &mut scratch_seq,
                        &mut scratch_chain,
                    );
                }
                for entry in &run_entries {
                    let raw_cid = entry.chain_id.get();
                    if owned_scope.contains(raw_cid)
                        && !matched.contains(raw_cid)
                        && plan
                            .tree
                            .eval_for_pair(raw_cid, raw_sid, plan.chain_bms, &seq_bms)
                    {
                        matched.insert(raw_cid);
                    }
                }
            }
        }
    }

    let ct_bm = const_true_seqs.into_bitmap();
    if !ct_bm.is_empty() {
        let mut proj = project_service_seq_bitmap_to_chains(svc, ctx.p3d, &ct_bm);
        proj &= owned_scope;
        matched |= proj;
    }
    Ok(matched)
}
