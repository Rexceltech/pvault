//! Top-Level `U_p3d` Chain-Space Evaluator (`pvault_query::service::p3d_chain_filter::chain_eval`).
//!
//! Handles `ChainAttrResolution` dispatch (native `.p3d`/`.p3d.p1d` columns, curated single-valued
//! `pe`, multi-valued existential relational joins), `chain_count`, `clusters_of`, and parallel
//! 3D active-site constellation matching.

use super::projection::{
    project_chain_scope_to_service_seqs, project_service_seq_bitmap_to_chains,
};
use super::{
    P3dChainEvalCtx, ProteinClusterClosure, child_eval_order_key, protein_scope,
    service_matches_vault_name,
};
use crate::dsl::eval::p3d_bridge::P3dPredicateSplit;
use crate::dsl::eval::p3d_bridge::constellation_window::{
    BatchChainJoinWindows, ChainConstellationScratch, ChainConstellationTarget,
    FullChainAtomWindow, ProteinJoinAtomWindow, constellation_has_any_anchored_node,
    eval_constellation_in_chain_space,
};
use crate::dsl::{
    ArchPattern, BoolPredicate, ChainAttrResolution, ConstellationSpec, FieldPredicate, FilterExpr,
    MAX_3D_CONSTELLATION_CANDIDATES, NumericPredicate, PredicatePolarity, ScopedBitmap,
    StringMatchPredicate,
};
use crate::service::discovery::federated_filter::vault_supports_domain_arch;
use crate::service::{ConformationFilter, VaultService};
use pvault_core::predicates::DiscreteBounds;
use pvault_core::types::{
    P3dChainId, ProteinExistence, ProteinExistenceLevel, SeqId, VaultEntityKind,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::metadata::{MonotonicRunBitmap, RoaringKeyRange};
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::taxonomy::CladeSelector;
use rayon::prelude::*;
use roaring::{MultiOps, RoaringBitmap};

pub(super) fn eval_chain_expr<S: VaultStorage>(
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
        FilterExpr::Bitmap(sb) => eval_scoped_bitmap_in_chain_space(ctx, sb, scope),
        FilterExpr::ClustersOf(inner) => eval_clusters_of_in_chain_space(ctx, inner, scope),
        FilterExpr::Chain(inner) => eval_chain_expr(ctx, inner, scope),
        FilterExpr::Protein(inner) => {
            protein_scope::eval_protein_scope_in_chain_space(ctx, inner, scope)
        }
        FilterExpr::Not(inner) => {
            if scope.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            let inner_bm = eval_chain_expr(ctx, inner, scope)?;
            Ok(scope - &inner_bm)
        }
        FilterExpr::And(children) => eval_chain_and_expr(ctx, children, scope),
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
        FilterExpr::Abs(abs) => {
            let lowered = crate::dsl::optimizer::abs::lower_abs_predicate(
                abs,
                crate::dsl::OptimizerUniverseScope::P3dChain,
            );
            eval_chain_expr(ctx, &lowered, scope)
        }
    }
}

fn eval_scoped_bitmap_in_chain_space<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    sb: &ScopedBitmap,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    super::validate_single_scoped_bitmap_for_p3d_chain(&ctx.topology, sb)?;
    if scope.is_empty() || sb.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    match sb {
        ScopedBitmap::P3dChains { chain_ids } => Ok((chain_ids.as_ref() & &ctx.u_p3d) & scope),
        ScopedBitmap::VaultSeqs {
            vault: Some(target),
            seq_ids,
        } => {
            let mut projected = RoaringBitmap::new();
            for &svc in ctx.topology.relational_services() {
                if service_matches_vault_name(svc, target) {
                    projected |= project_service_seq_bitmap_to_chains(svc, ctx.p3d, seq_ids);
                }
            }
            Ok(&projected & scope)
        }
        ScopedBitmap::VaultSeqs {
            vault: None,
            seq_ids,
        } => {
            let Some(&svc) = ctx.topology.relational_services().first() else {
                return Ok(RoaringBitmap::new());
            };
            let projected = project_service_seq_bitmap_to_chains(svc, ctx.p3d, seq_ids);
            Ok(&projected & scope)
        }
    }
}

fn eval_chain_and_expr<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    children: &[FilterExpr],
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if scope.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    let mut order: Vec<usize> = (0..children.len()).collect();
    order.sort_by_key(|&idx| child_eval_order_key(&children[idx]));
    let mut running = scope.clone();
    let mut p3d_batch: Vec<&FieldPredicate> = Vec::new();
    let flush_p3d_batch = |running: &mut RoaringBitmap, p3d_batch: &mut Vec<&FieldPredicate>| {
        if !p3d_batch.is_empty() && !running.is_empty() {
            *running = ctx
                .coindexed_svc
                .eval_fused_p3d_predicates(Some(running), p3d_batch);
            p3d_batch.clear();
        }
    };
    for idx in order {
        if running.is_empty() {
            break;
        }
        if let FilterExpr::Pred(pred) = &children[idx]
            && P3dPredicateSplit::is_p3d_field_predicate(pred)
        {
            p3d_batch.push(pred);
            continue;
        }
        flush_p3d_batch(&mut running, &mut p3d_batch);
        if running.is_empty() {
            break;
        }
        running = eval_chain_expr(ctx, &children[idx], &running)?;
    }
    flush_p3d_batch(&mut running, &mut p3d_batch);
    Ok(running)
}

fn eval_clusters_of_in_chain_space<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    inner: &FilterExpr,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if scope.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    // Restrict root `clusters_of(...)` strictly to `FullLengthProtein` cluster partitions,
    // excluding `DomainSlice` (`pfam_a`) cross-domain diffusion. When zero `FullLengthProtein`
    // vaults are attached, degrade cleanly to identity expansion (`eval(inner, scope)`).
    if ctx.topology.protein_services().is_empty() {
        return eval_chain_expr(ctx, inner, scope);
    }

    let closure = ProteinClusterClosure::build(ctx, scope);

    // Domain 1: Linked & orphan `.p3d` chain seeds evaluated under unified chain-space semantics.
    let seed_chains = eval_chain_expr(ctx, inner, &closure.closure_chains)?;
    let mut expanded = seed_chains.clone();
    ProteinClusterClosure::expand_seed_chains(ctx, &seed_chains, &mut expanded);

    // Domain 2: Strictly 1D-only (unlinked) `FullLengthProtein` cluster members (`has_3d = false`)
    // under unified Strong Kleene `K3` unannotated-domain-layer rewriting.
    closure.eval_unlinked_seeds(ctx, inner, &mut expanded)?;

    Ok(&expanded & scope)
}

/// Computes the exact disjoint 6-way authoritative `pe` partition `[S_0, S_1, S_2, S_3, S_4, S_5]`
/// of `scope` (`INV-P3D-PE-AUTHORITY-5`).
///
/// Curated levels `1..=5` (`ProteinExistenceLevel`) are assigned in authority order
/// (`FullLengthProtein` -> `DomainSlice` -> `.p3d.p1d`), skipping any vault with zero curated
/// `PE 1..=5` annotations in $O(1)$. All remaining chains in `scope` land in `S_0` (`None`).
fn compute_authoritative_pe_partition<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    scope: &RoaringBitmap,
) -> [RoaringBitmap; 6] {
    let mut buckets: [RoaringBitmap; 6] = core::array::from_fn(|_| RoaringBitmap::new());
    if scope.is_empty() {
        return buckets;
    }
    let mut remaining = scope.clone();

    for &svc in ctx
        .topology
        .protein_services()
        .iter()
        .chain(ctx.topology.domain_services().iter())
    {
        if remaining.is_empty() {
            break;
        }
        let meta = svc.reader().metadata();
        let has_curated_pe = ProteinExistenceLevel::ALL
            .iter()
            .any(|&lvl| meta.pe_cardinality(lvl.to_pe()) > 0);
        if !has_curated_pe {
            continue;
        }
        let svc_cands = project_chain_scope_to_service_seqs(ctx.p3d, &ctx.u_p3d, svc, &remaining);
        if svc_cands.is_empty() {
            continue;
        }
        for lvl in ProteinExistenceLevel::ALL {
            if remaining.is_empty() {
                break;
            }
            let pe_enum = lvl.to_pe();
            if meta.pe_cardinality(pe_enum) == 0 {
                continue;
            }
            let seq_hits = &svc_cands & meta.bitmap_for_pe(pe_enum);
            if seq_hits.is_empty() {
                continue;
            }
            let mut chain_hits = project_service_seq_bitmap_to_chains(svc, ctx.p3d, &seq_hits);
            chain_hits &= &remaining;
            if !chain_hits.is_empty() {
                remaining -= &chain_hits;
                buckets[usize::from(lvl.as_u8())] |= chain_hits;
            }
        }
    }

    if !remaining.is_empty() {
        let p1d_meta = ctx.p3d.metadata();
        let has_curated_pe = ProteinExistenceLevel::ALL
            .iter()
            .any(|&lvl| p1d_meta.pe_cardinality(lvl.to_pe()) > 0);
        if has_curated_pe {
            for lvl in ProteinExistenceLevel::ALL {
                if remaining.is_empty() {
                    break;
                }
                let pe_enum = lvl.to_pe();
                if p1d_meta.pe_cardinality(pe_enum) == 0 {
                    continue;
                }
                let chain_hits = &remaining & p1d_meta.bitmap_for_pe(pe_enum);
                if !chain_hits.is_empty() {
                    remaining -= &chain_hits;
                    buckets[usize::from(lvl.as_u8())] |= chain_hits;
                }
            }
        }
    }

    buckets[0] = remaining;
    buckets
}

fn eval_curated_pe_in_chain_space<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    np: &NumericPredicate<u8>,
    scope: &RoaringBitmap,
) -> RoaringBitmap {
    if scope.is_empty() {
        return RoaringBitmap::new();
    }
    let mut match_mask = 0u8;
    for pe in ProteinExistence::ALL {
        if np.matches_ord(pe.as_u8()) {
            match_mask |= 1u8 << pe.as_u8();
        }
    }
    if match_mask == 0 {
        return RoaringBitmap::new();
    }
    if match_mask == 0b0011_1111 {
        return scope.clone();
    }
    let buckets = compute_authoritative_pe_partition(ctx, scope);
    let mut out = RoaringBitmap::new();
    for (idx, bm) in buckets.into_iter().enumerate() {
        if ((match_mask >> idx) & 1) != 0 && !bm.is_empty() {
            if out.is_empty() {
                out = bm;
            } else {
                out |= bm;
            }
        }
    }
    out
}

enum ChainCountSource<'a, S: VaultStorage> {
    Join(&'a VaultService<S>, &'a crate::p3d_join::P3dJoinIndex),
    Exempt(std::collections::HashMap<u32, u32>),
}

fn eval_chain_count_in_chain_space<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    np: &NumericPredicate<u32>,
    scope: &RoaringBitmap,
) -> RoaringBitmap {
    let ge1_bounds = np.exact_discrete_bounds(1, u32::MAX);
    match ge1_bounds {
        DiscreteBounds::Empty => return RoaringBitmap::new(),
        DiscreteBounds::Interval {
            min: 1,
            max: u32::MAX,
        } => return scope.clone(),
        _ => {}
    }
    if ctx.topology.relational_services().is_empty() {
        return if np.matches_ord(1) {
            scope.clone()
        } else {
            RoaringBitmap::new()
        };
    }

    // Prioritize authority-ordered `FullLengthProtein` services ahead of `DomainSlice` services
    // to assign every chain a unique, deterministic `effective_chain_count >= 1` (`1` for orphans).
    let mut ordered_sources: Vec<ChainCountSource<'_, S>> =
        Vec::with_capacity(ctx.topology.relational_services().len());
    for &svc in ctx
        .topology
        .protein_services()
        .iter()
        .chain(ctx.topology.domain_services().iter())
    {
        if svc.requires_p3d_join_sidecar() {
            if let Some(join_idx) = svc.p3d_join_bitmaps() {
                ordered_sources.push(ChainCountSource::Join(svc, join_idx));
            }
        } else {
            ordered_sources.push(ChainCountSource::Exempt(build_exempt_chain_count_map(
                svc, ctx.p3d, scope,
            )));
        }
    }

    if ordered_sources.is_empty() {
        return if np.matches_ord(1) {
            scope.clone()
        } else {
            RoaringBitmap::new()
        };
    }

    let mut out = MonotonicRunBitmap::new();
    for raw_cid in scope {
        let Some(cid) = P3dChainId::new(raw_cid) else {
            continue;
        };
        let mut eff_cnt = 1u32;
        for src in &ordered_sources {
            match src {
                ChainCountSource::Join(svc, join_idx) => {
                    if let Some(sid) = join_idx.seq_id_for_chain(cid)
                        && svc.universe_mask().is_none_or(|u| u.contains(sid.get()))
                    {
                        eff_cnt = join_idx.chain_count(sid).max(1);
                        break;
                    }
                }
                ChainCountSource::Exempt(map) => {
                    if let Some(&cnt) = map.get(&raw_cid) {
                        eff_cnt = cnt.max(1);
                        break;
                    }
                }
            }
        }
        if np.matches_ord(eff_cnt) {
            out.push_monotonic(raw_cid);
        }
    }
    out.into_bitmap()
}

fn build_exempt_chain_count_map<S: VaultStorage>(
    svc: &VaultService<S>,
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    scope: &RoaringBitmap,
) -> std::collections::HashMap<u32, u32> {
    let mut map = std::collections::HashMap::new();
    let base = svc.full_universe_bitmap();
    let mut run_entries = Vec::new();
    let mut scratch_seq = Vec::new();
    let mut scratch_chain = Vec::new();
    for raw_sid in &base {
        let Some(sid) = SeqId::new(raw_sid) else {
            continue;
        };
        svc.certify_exempt_p3d_entries_for_seq(
            p3d,
            sid,
            &mut run_entries,
            &mut scratch_seq,
            &mut scratch_chain,
        );
        let cnt = u32::try_from(run_entries.len()).unwrap_or(u32::MAX);
        for e in &run_entries {
            let raw_cid = e.chain_id.get();
            if scope.contains(raw_cid) {
                map.entry(raw_cid).or_insert(cnt);
            }
        }
    }
    map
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
    let is_arch = matches!(pos_pred, FieldPredicate::DomainArch(_));
    let rel_svcs = ctx.topology.relational_services();
    if rel_svcs.is_empty() {
        if is_arch {
            anyhow::bail!(
                "Cannot evaluate domain architecture filter on FROM structures: none of the attached vaults have a companion .pdom domain sidecar or Pfam family index."
            );
        }
        return Ok(if is_negated {
            scope.clone()
        } else {
            RoaringBitmap::new()
        });
    }
    if is_arch && !rel_svcs.iter().any(|svc| vault_supports_domain_arch(svc)) {
        anyhow::bail!(
            "Cannot evaluate domain architecture filter on FROM structures: none of the attached vaults have a companion .pdom domain sidecar or Pfam family index."
        );
    }
    let pos_expr = FilterExpr::Pred(pos_pred);
    let mut pos_chains = RoaringBitmap::new();
    for &svc in rel_svcs {
        if is_arch && !vault_supports_domain_arch(svc) {
            continue;
        }
        let svc_cands = project_chain_scope_to_service_seqs(ctx.p3d, &ctx.u_p3d, svc, scope);
        if svc_cands.is_empty() {
            continue;
        }
        let seq_bm = svc.eval_expr_with_candidates_and_precision(
            &pos_expr,
            Some(&svc_cands),
            ctx.float_precision,
        )?;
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
    // Passing `Some(scope)` for both positive and negated predicates is mathematically exact
    // because `scope - (pos & scope) == scope - pos`.
    let p1d_scope = Some(scope);
    let is_tax_bound = pos_pred
        .canonical_field()
        .capabilities()
        .tax_authority_bound;
    let pos_expr = FilterExpr::Pred(pos_pred);
    let mut pos_chains = ctx.coindexed_svc.eval_expr_with_candidates_and_precision(
        &pos_expr,
        p1d_scope,
        ctx.float_precision,
    )?;
    if let FilterExpr::Pred(FieldPredicate::Accession(ref sp)) = pos_expr {
        // Also probe `.p3d` `secondary_accession` (`ExplicitFamilyNames` in `.p3d.p1d`).
        pos_chains |= ctx.coindexed_svc.eval_expr_with_candidates_and_precision(
            &FilterExpr::Pred(FieldPredicate::FamilyName(sp.clone())),
            p1d_scope,
            ctx.float_precision,
        )?;
    } else if let FilterExpr::Pred(FieldPredicate::Species(ref sp)) = pos_expr {
        pos_chains |= eval_p1d_species_tax_authority_names(ctx, sp, scope);
        pos_chains |= eval_secondary_accession_species(ctx.p3d, sp, p1d_scope);
    }
    let p1d_meta = ctx.p3d.metadata();
    for &svc in ctx.topology.relational_services() {
        let svc_cands = project_chain_scope_to_service_seqs(ctx.p3d, &ctx.u_p3d, svc, scope);
        if svc_cands.is_empty() {
            continue;
        }
        let seq_bm = svc.eval_expr_with_candidates_and_precision(
            &pos_expr,
            Some(&svc_cands),
            ctx.float_precision,
        )?;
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

/// Resolves scientific organism names strictly keyed by `.p3d.p1d`'s own authoritative `tax_id`s
/// across `pvtax` and attached relational services' organism dictionaries (service-order
/// permutation-invariant disjunction with zero per-taxon heap allocations).
fn eval_p1d_species_tax_authority_names<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    pos_sp: &StringMatchPredicate,
    scope: &RoaringBitmap,
) -> RoaringBitmap {
    let p1d_meta = ctx.p3d.metadata();
    let tax_count = p1d_meta.tax_count();
    if tax_count == 0 || scope.is_empty() {
        return RoaringBitmap::new();
    }
    let pvtax = p1d_meta
        .taxonomy()
        .map(std::sync::Arc::as_ref)
        .or_else(|| ctx.topology.fallback_pvtax());
    let rel_svcs = ctx.topology.relational_services();
    if pvtax.is_none() && rel_svcs.is_empty() {
        return RoaringBitmap::new();
    }
    let kr = RoaringKeyRange::from_bitmap(scope);
    match pos_sp {
        StringMatchPredicate::AnyNonEmpty { .. } => RoaringBitmap::new(),
        StringMatchPredicate::Exact { pattern, .. } => {
            let trimmed = pattern.trim();
            if trimmed.is_empty() {
                RoaringBitmap::new()
            } else {
                scan_p1d_tax_authority_names(p1d_meta, pvtax, rel_svcs, kr, |name| {
                    name.eq_ignore_ascii_case(trimmed)
                })
            }
        }
        StringMatchPredicate::InSet { values, .. } => {
            if values.iter().all(|v| v.as_str().trim().is_empty()) {
                RoaringBitmap::new()
            } else {
                scan_p1d_tax_authority_names(p1d_meta, pvtax, rel_svcs, kr, |name| {
                    values
                        .iter()
                        .map(|v| v.as_str().trim())
                        .any(|t| !t.is_empty() && name.eq_ignore_ascii_case(t))
                })
            }
        }
        StringMatchPredicate::Prefix { prefix: raw, .. }
        | StringMatchPredicate::Suffix { suffix: raw, .. }
        | StringMatchPredicate::Contains { needle: raw, .. } => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return RoaringBitmap::new();
            }
            let norm_sp = match pos_sp {
                StringMatchPredicate::Prefix { .. } => StringMatchPredicate::Prefix {
                    prefix: trimmed.to_owned(),
                    polarity: PredicatePolarity::Positive,
                },
                StringMatchPredicate::Suffix { .. } => StringMatchPredicate::Suffix {
                    suffix: trimmed.to_owned(),
                    polarity: PredicatePolarity::Positive,
                },
                _ => StringMatchPredicate::Contains {
                    needle: trimmed.to_owned(),
                    polarity: PredicatePolarity::Positive,
                },
            };
            scan_p1d_tax_authority_names(p1d_meta, pvtax, rel_svcs, kr, |name| {
                norm_sp.matches_str(name)
            })
        }
    }
}

fn scan_p1d_tax_authority_names<S: VaultStorage>(
    p1d_meta: &pvault_storage::metadata::index::MetadataIndex,
    pvtax: Option<&pvault_storage::taxonomy::TaxPvtaxView>,
    rel_svcs: &[&VaultService<S>],
    kr: Option<RoaringKeyRange>,
    mut matches_name: impl FnMut(&str) -> bool,
) -> RoaringBitmap {
    let mut bitmaps = Vec::new();
    for rank_idx in 0..p1d_meta.tax_count() {
        let Some((tax_id, _)) = p1d_meta.tax_entry_by_index(rank_idx) else {
            continue;
        };
        if kr.is_some_and(|range| !p1d_meta.tax_bitmap_has_key_range_by_rank(rank_idx, range)) {
            continue;
        }
        let matched = pvtax
            .and_then(|t| t.scientific_name(tax_id))
            .is_some_and(&mut matches_name)
            || rel_svcs.iter().any(|svc| {
                svc.reader()
                    .metadata()
                    .tax_organism_name(tax_id)
                    .is_some_and(&mut matches_name)
            });
        if matched
            && let Some(bm) = p1d_meta.bitmap_for_tax_rank(rank_idx)
            && !bm.is_empty()
        {
            bitmaps.push(bm);
        }
    }
    bitmaps.into_iter().union()
}

fn eval_secondary_accession_species(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pos_sp: &StringMatchPredicate,
    p1d_scope: Option<&RoaringBitmap>,
) -> RoaringBitmap {
    let p1d_meta = p3d.metadata();
    let mut out = MonotonicRunBitmap::new();
    let num_chains = u32::try_from(p3d.index_view().header().num_chains).unwrap_or(0);
    let mut check_chain = |raw_id: u32| {
        // Gate secondary-accession `_SPECIES` suffix fallback strictly to chains lacking an
        // authoritative NCBI `tax_id` (`tax_id == 0`, `INV-SPECIES-MNEMONIC-UNIFIED-8`).
        if let Some(sid) = SeqId::new(raw_id)
            && p1d_meta.seq_tax_id(sid).is_none()
            && let Some(cid) = P3dChainId::new(raw_id)
            && let Some(sec) = p3d.secondary_accession(cid)
            && let Some((_, sp_tok)) = sec.rsplit_once('_')
            && pos_sp.matches_str(sp_tok)
        {
            out.push_monotonic(raw_id);
        }
    };
    if let Some(scope) = p1d_scope {
        for raw_id in scope {
            check_chain(raw_id);
        }
    } else {
        for raw_id in 0..num_chains {
            check_chain(raw_id);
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
    let fallback_pvtax = ctx.topology.fallback_pvtax();
    let has_any_pvtax = p1d_meta.taxonomy().is_some() || fallback_pvtax.is_some();
    if !has_any_pvtax {
        if let Some(first) = selectors.first() {
            let _ = p1d_meta.eval_clade_bitmap_with_fallback(first, None)?;
        }
        return Ok(apply_chain_polarity(scope, pos_chains, is_negated));
    }
    for sel in selectors {
        let bm = p1d_meta.eval_clade_bitmap_with_fallback(sel, fallback_pvtax)?;
        pos_chains |= bm.as_ref();
    }
    let pos_expr = FilterExpr::Pred(FieldPredicate::Clade {
        selectors: selectors.to_vec(),
        polarity: PredicatePolarity::Positive,
    });
    for &svc in ctx.topology.relational_services() {
        if svc.reader().metadata().taxonomy().is_some() {
            let svc_cands = project_chain_scope_to_service_seqs(ctx.p3d, &ctx.u_p3d, svc, scope);
            if svc_cands.is_empty() {
                continue;
            }
            let seq_bm = svc.eval_expr_with_candidates(&pos_expr, Some(&svc_cands))?;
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

fn collect_batch_join_windows_for_p3d_chains<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    scope: &RoaringBitmap,
) -> BatchChainJoinWindows {
    let mut batch = BatchChainJoinWindows::new();
    let view = ctx.p3d.index_view();
    let soa_3d = view.soa_3d();
    for &svc in ctx
        .topology
        .protein_services()
        .iter()
        .chain(ctx.topology.domain_services().iter())
    {
        let is_domain_vault = svc.reader().entity_kind() == VaultEntityKind::DomainSlice;
        let entries = if svc.requires_p3d_join_sidecar() {
            let Some(join_idx) = svc.p3d_join_bitmaps() else {
                continue;
            };
            join_idx.collect_entries_for_chains(scope, svc.universe_mask())
        } else {
            let base = svc.full_universe_bitmap();
            let mut exempt = Vec::new();
            let mut run_entries = Vec::new();
            let mut scratch_seq = Vec::new();
            let mut scratch_chain = Vec::new();
            for raw_sid in &base {
                let Some(sid) = SeqId::new(raw_sid) else {
                    continue;
                };
                svc.certify_exempt_p3d_entries_for_seq(
                    ctx.p3d,
                    sid,
                    &mut run_entries,
                    &mut scratch_seq,
                    &mut scratch_chain,
                );
                for &e in &run_entries {
                    if scope.contains(e.chain_id.get()) {
                        exempt.push(e);
                    }
                }
            }
            exempt
        };
        for entry in entries {
            let Some(chain_entry) = view.chain_entry(entry.chain_id) else {
                continue;
            };
            let c_idx = entry.chain_id.get() as usize;
            let is_experimental = soa_3d
                .source(c_idx)
                .is_some_and(pvault_core::types::StructureSource::is_experimental);
            let explicit_dom = SeqId::new(entry.pvault_seq_id)
                .and_then(|sid| svc.explicit_canonical_domain_for_seq(sid))
                .map(|(s1, _)| s1.get() - 1);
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
    }
    batch.sort_and_dedup();
    batch
}

fn chain_matches_constellation<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    batch_windows: &BatchChainJoinWindows,
    cid: P3dChainId,
    spec: &ConstellationSpec,
    polarity: PredicatePolarity,
    scratch: &mut ChainConstellationScratch,
) -> anyhow::Result<bool> {
    let view = ctx.p3d.index_view();
    let Some(chain_entry) = view.chain_entry(cid) else {
        return Ok(polarity.apply(false));
    };
    if chain_entry.span_len == 0 {
        return Ok(polarity.apply(false));
    }
    let target = ChainConstellationTarget {
        cid,
        full_win: FullChainAtomWindow {
            full_len: chain_entry.span_len,
            raw_span_start: chain_entry.span_start,
        },
        chain_gaps: view.soa_3d().chain_gap_runs(cid.get() as usize),
    };
    let joined_windows = batch_windows.windows_for_chain(cid);
    let mut state0_cache = None;
    let matched = eval_constellation_in_chain_space(
        ctx.p3d,
        target,
        joined_windows,
        spec,
        scratch,
        &mut state0_cache,
    )?;
    Ok(polarity.apply(matched))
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
    let batch_windows = if constellation_has_any_anchored_node(spec) {
        collect_batch_join_windows_for_p3d_chains(ctx, scope)
    } else {
        BatchChainJoinWindows::new()
    };
    let raw_ids: Vec<u32> = scope.iter().collect();
    let eval_chunk = |chunk: &[u32]| -> anyhow::Result<Vec<u32>> {
        let mut scratch = ChainConstellationScratch::default();
        let mut local = Vec::new();
        for &raw_id in chunk {
            if let Some(cid) = P3dChainId::new(raw_id)
                && chain_matches_constellation(
                    ctx,
                    &batch_windows,
                    cid,
                    spec,
                    polarity,
                    &mut scratch,
                )?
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

fn eval_str_dual<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    sp: &StringMatchPredicate,
    wrap: fn(StringMatchPredicate) -> FieldPredicate,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let (pos_sp, neg) = sp.split_negation();
    eval_dual_source_pred(ctx, wrap(pos_sp), neg, scope)
}

fn eval_num_dual<S: VaultStorage, T: Copy>(
    ctx: &P3dChainEvalCtx<'_, S>,
    np: &NumericPredicate<T>,
    wrap: fn(NumericPredicate<T>) -> FieldPredicate,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let (pos_pred, polarity) = np.split_negation();
    eval_dual_source_pred(
        ctx,
        wrap(NumericPredicate::positive(pos_pred.clone())),
        polarity.is_negated(),
        scope,
    )
}

fn eval_str_rel<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    sp: &StringMatchPredicate,
    wrap: fn(StringMatchPredicate) -> FieldPredicate,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let (pos_sp, neg) = sp.split_negation();
    eval_relational_only_pred(ctx, wrap(pos_sp), neg, scope)
}

fn eval_num_rel<S: VaultStorage, T: Copy>(
    ctx: &P3dChainEvalCtx<'_, S>,
    np: &NumericPredicate<T>,
    wrap: fn(NumericPredicate<T>) -> FieldPredicate,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let (pos_pred, polarity) = np.split_negation();
    eval_relational_only_pred(
        ctx,
        wrap(NumericPredicate::positive(pos_pred.clone())),
        polarity.is_negated(),
        scope,
    )
}

fn eval_seq_id_chain_pred<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    np: &NumericPredicate<SeqId>,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let (pos_pred, polarity) = np.split_negation();
    let pos_np = NumericPredicate::positive(pos_pred.clone());
    let neg = polarity.is_negated();
    if ctx.topology.relational_services().is_empty() {
        let pos_bm = ctx.coindexed_svc.eval_expr_with_candidates(
            &FilterExpr::Pred(FieldPredicate::SeqId(pos_np)),
            Some(scope),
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
    match pred.canonical_field().capabilities().chain_resolution {
        ChainAttrResolution::ChainNative => eval_chain_native_pred(ctx, pred, scope),
        ChainAttrResolution::CuratedSingleValued => match pred {
            FieldPredicate::Pe(np) => Ok(eval_curated_pe_in_chain_space(ctx, np, scope)),
            _ => unreachable!("ChainAttrResolution::CuratedSingleValued covers only Pe"),
        },
        ChainAttrResolution::MultiValuedExistential => {
            eval_chain_existential_pred(ctx, pred, scope)
        }
    }
}

fn eval_chain_native_pred<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    pred: &FieldPredicate,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    match pred {
        FieldPredicate::Has3d(cf) => match cf.effective_filter() {
            ConformationFilter::With3dEnsemble => Ok(scope.clone()),
            ConformationFilter::Without3dEnsemble => Ok(RoaringBitmap::new()),
        },
        FieldPredicate::ChainCount(np) => Ok(eval_chain_count_in_chain_space(ctx, np, scope)),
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
        | FieldPredicate::PrositeMotif { .. } => {
            ctx.coindexed_svc.eval_expr_with_candidates_and_precision(
                &FilterExpr::Pred(pred.clone()),
                Some(scope),
                ctx.float_precision,
            )
        }
        _ => unreachable!("non-ChainNative predicate routed to eval_chain_native_pred"),
    }
}

fn eval_chain_existential_pred<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    pred: &FieldPredicate,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    match pred {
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
        FieldPredicate::Reviewed(bp) => eval_dual_source_pred(
            ctx,
            FieldPredicate::Reviewed(BoolPredicate::eq(true)),
            !bp.effective_value(),
            scope,
        ),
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
        FieldPredicate::IsCentroid(bp) => eval_relational_only_pred(
            ctx,
            FieldPredicate::IsCentroid(BoolPredicate::eq(true)),
            !bp.effective_value(),
            scope,
        ),
        _ => unreachable!(
            "non-MultiValuedExistential predicate routed to eval_chain_existential_pred"
        ),
    }
}
