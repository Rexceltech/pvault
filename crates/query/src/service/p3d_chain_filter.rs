//! Exhaustive 66-Field Chain-Space (`U_p3d`) `WHERE` Evaluator for `State3Di` Structural Search
//! (`pvault_query::service::p3d_chain_filter`, `INV-3DI-CHAIN-FILTER-PARITY-1`).
//!
//! Evaluates any un-inverted [`FilterExpr`] directly over the `.p3d` chain universe
//! $U_{\text{p3d}} = [0 .. \text{num\_chains})$, guaranteeing exact Boolean algebra and De Morgan
//! totality (`eval(P) & eval(!P) == \emptyset` and `eval(P) | eval(!P) == U_p3d`) across all 40
//! [`FieldPredicate`] variants (all 66 canonical `WHERE` fields).

use crate::dsl::eval::p3d_bridge::P3dPredicateSplit;
use crate::dsl::{
    ArchPattern, ConstellationSpec, FieldPredicate, FilterExpr, FilterFloatPrecision,
    MAX_3D_CONSTELLATION_CANDIDATES, NumericPredicate, PredicatePolarity, StringMatchPredicate,
};
use crate::service::discovery::federated_filter::{
    RewritePolarity, expr_contains_domain_arch, rewrite_expr_for_unannotated_domain_arch,
    vault_supports_domain_arch,
};
use crate::service::{ConformationFilter, VaultService};
use pvault_core::types::{
    P3dChainId, PolymerGapRun, ProteinExistence, ProteinExistenceLevel, Residue, SeqId,
    VaultEntityKind,
};
use pvault_storage::backend::{LocalMmapStorage, VaultStorage};
use pvault_storage::metadata::MonotonicRunBitmap;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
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
    float_precision: FilterFloatPrecision,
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

/// Evaluates an un-inverted [`FilterExpr`] over the `.p3d` chain universe $U_{\text{p3d}}$ (`0..num_chains`)
/// using [`FilterFloatPrecision::Quantized`].
pub fn eval_p3d_chain_filter_expr<S: VaultStorage>(
    p3d: &Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    services: &[&VaultService<S>],
    expr: &FilterExpr,
) -> anyhow::Result<RoaringBitmap> {
    eval_p3d_chain_filter_expr_with_precision(p3d, services, expr, FilterFloatPrecision::Quantized)
}

/// Evaluates an un-inverted [`FilterExpr`] over the `.p3d` chain universe $U_{\text{p3d}}$ (`0..num_chains`)
/// under an explicit [`FilterFloatPrecision`] (`Quantized` or `Exact`, `INV-DSL-FLOAT-PRECISION-1`).
pub fn eval_p3d_chain_filter_expr_with_precision<S: VaultStorage>(
    p3d: &Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    services: &[&VaultService<S>],
    expr: &FilterExpr,
    float_precision: FilterFloatPrecision,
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
        float_precision,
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
        FilterExpr::ClustersOf(inner)
        | FilterExpr::Chain(inner)
        | FilterExpr::Protein(inner)
        | FilterExpr::Not(inner) => expr_contains_constellation(inner),
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            children.iter().any(expr_contains_constellation)
        }
    }
}

fn expr_contains_clade(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::All | FilterExpr::Empty | FilterExpr::Handle(_) | FilterExpr::Bitmap(_) => {
            false
        }
        FilterExpr::Pred(p) => matches!(p, FieldPredicate::Clade { .. }),
        FilterExpr::ClustersOf(inner)
        | FilterExpr::Chain(inner)
        | FilterExpr::Protein(inner)
        | FilterExpr::Not(inner) => expr_contains_clade(inner),
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            children.iter().any(expr_contains_clade)
        }
    }
}

fn project_chain_scope_to_service_seqs<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    svc: &VaultService<S>,
    scope: &RoaringBitmap,
) -> RoaringBitmap {
    if scope.is_empty() {
        return RoaringBitmap::new();
    }
    if scope.len() == ctx.u_p3d.len() {
        return svc.eval_has_3d_filter(None, ConformationFilter::With3dEnsemble);
    }
    collect_service_seq_ids_for_chains(svc, ctx.p3d, scope, None)
}

fn eval_clusters_of_in_chain_space<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    inner: &FilterExpr,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if scope.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    if ctx.relational_services.is_empty() {
        return eval_chain_expr(ctx, inner, scope);
    }

    // Build 1-hop cluster closure of `scope` per service so both domains stay scope-invariant
    // (`eval(ClustersOf(P), S) == eval(ClustersOf(P), U_p3d) & S`).
    let mut svc_closures: Vec<(&VaultService<S>, RoaringBitmap)> =
        Vec::with_capacity(ctx.relational_services.len());
    let mut cluster_closure_chains = scope.clone();
    for &svc in &ctx.relational_services {
        let scope_seqs = project_chain_scope_to_service_seqs(ctx, svc, scope);
        if scope_seqs.is_empty() {
            continue;
        }
        let mut closure_seqs = svc.expand_bitmap_to_clusters(&scope_seqs);
        if let Some(umask) = svc.universe_mask() {
            closure_seqs &= umask;
        }
        if !closure_seqs.is_empty() {
            cluster_closure_chains |=
                project_service_seq_bitmap_to_chains(svc, ctx.p3d, &closure_seqs);
            svc_closures.push((svc, closure_seqs));
        }
    }

    // Domain 1: Linked & orphan `.p3d` chain seeds evaluated under unified chain-space semantics.
    let seed_chains = eval_chain_expr(ctx, inner, &cluster_closure_chains)?;
    let mut expanded = seed_chains.clone();
    if !seed_chains.is_empty() {
        for &svc in &ctx.relational_services {
            let seqs = collect_service_seq_ids_for_chains(svc, ctx.p3d, &seed_chains, None);
            if !seqs.is_empty() {
                let cluster_seqs = svc.expand_bitmap_to_clusters(&seqs);
                expanded |= project_service_seq_bitmap_to_chains(svc, ctx.p3d, &cluster_seqs);
            }
        }
    }

    // Domain 2: Strictly 1D-only (unlinked) `.pvault` cluster members (`has_3d = false` only),
    // preventing both multi-service negation split-brain and protein-space `.p3d` leakage while
    // ensuring 1D-only seeds are never dropped before cluster expansion.
    let has_clade = expr_contains_clade(inner);
    let has_any_tax = ctx.p3d.metadata().taxonomy().is_some() || ctx.fallback_pvtax.is_some();
    let rewritten_arch = prepare_p3d_relational_arch_rewrite(ctx, inner)?;
    for (svc, closure_seqs) in svc_closures {
        let acc_svc = svc.eval_has_3d_filter(None, ConformationFilter::With3dEnsemble);
        let unlinked_seqs = &closure_seqs - &acc_svc;
        if unlinked_seqs.is_empty() {
            continue;
        }
        if has_clade && svc.reader().metadata().taxonomy().is_none() && has_any_tax {
            continue;
        }
        let eff_expr = select_relational_expr_for_svc(svc, inner, rewritten_arch.as_ref());
        let unlinked_seeds = svc.eval_expr_with_candidates_and_precision(
            eff_expr,
            Some(&unlinked_seqs),
            ctx.float_precision,
        )?;
        if !unlinked_seeds.is_empty() {
            let cluster_seqs = svc.expand_bitmap_to_clusters(&unlinked_seeds);
            expanded |= project_service_seq_bitmap_to_chains(svc, ctx.p3d, &cluster_seqs);
        }
    }

    Ok(&expanded & scope)
}

fn prepare_p3d_relational_arch_rewrite<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    expr: &FilterExpr,
) -> anyhow::Result<Option<FilterExpr>> {
    if !expr_contains_domain_arch(expr) {
        return Ok(None);
    }
    let any_supports = ctx
        .relational_services
        .iter()
        .any(|svc| vault_supports_domain_arch(svc));
    if !any_supports {
        anyhow::bail!(
            "Cannot evaluate domain architecture filter on FROM structures: none of the attached vaults have a companion .pdom domain sidecar or Pfam family index."
        );
    }
    Ok(Some(rewrite_expr_for_unannotated_domain_arch(
        expr,
        RewritePolarity::Positive,
    )))
}

#[inline]
fn select_relational_expr_for_svc<'a, S: VaultStorage>(
    svc: &VaultService<S>,
    orig: &'a FilterExpr,
    rewritten_for_unannotated: Option<&'a FilterExpr>,
) -> &'a FilterExpr {
    if let Some(rewritten) = rewritten_for_unannotated
        && !vault_supports_domain_arch(svc)
    {
        return rewritten;
    }
    orig
}

/// Closed attribute resolution policy for every [`FieldPredicate`] evaluated over `FROM structures`
/// (`INV-P3D-PE-AUTHORITY-5`, `Option<ChainAttrResolution>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ChainAttrResolution {
    /// Evaluated natively on `.p3d` / `.p3d.p1d` (exact chain-level attribute).
    ChainNative = 1,
    /// Single-valued curated protein attribute: highest-authority curated value (`Some(1..=5)`)
    /// across attached vaults masks unannotated sentinels (`None` / `0`) in lower-authority vaults.
    CuratedSingleValued = 2,
    /// Multi-valued or source-existential attribute merged across `.p3d.p1d` and/or relational vaults.
    MultiValuedExistential = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ChainAttrResolution>>() == 1);

impl ChainAttrResolution {
    #[inline]
    const fn of(pred: &FieldPredicate) -> Self {
        match pred {
            FieldPredicate::Has3d(_)
            | FieldPredicate::ChainCount(_)
            | FieldPredicate::StructureSource { .. }
            | FieldPredicate::StructureLicense { .. }
            | FieldPredicate::StructureCofactor { .. }
            | FieldPredicate::Structure3diMotif { .. }
            | FieldPredicate::Structure3d { .. }
            | FieldPredicate::StructureConstellation { .. }
            | FieldPredicate::SeqLen(_)
            | FieldPredicate::Biophysics1d { .. }
            | FieldPredicate::TmHelices(_)
            | FieldPredicate::HasSignalPeptide(_)
            | FieldPredicate::CoiledCoils(_)
            | FieldPredicate::LongestIdr(_)
            | FieldPredicate::HasIntactNTerm(_)
            | FieldPredicate::HasIntactCTerm(_)
            | FieldPredicate::TerminalBiophysics(_)
            | FieldPredicate::PrositeMotif { .. } => Self::ChainNative,
            FieldPredicate::Pe(_) => Self::CuratedSingleValued,
            FieldPredicate::Accession(_)
            | FieldPredicate::Species(_)
            | FieldPredicate::Description(_)
            | FieldPredicate::DescriptionFused(_)
            | FieldPredicate::TaxId(_)
            | FieldPredicate::Clade { .. }
            | FieldPredicate::Gene(_)
            | FieldPredicate::Ec(_)
            | FieldPredicate::Location { .. }
            | FieldPredicate::Reviewed(_)
            | FieldPredicate::SeqId(_)
            | FieldPredicate::FamilyId(_)
            | FieldPredicate::FamilyName(_)
            | FieldPredicate::ClusterId(_)
            | FieldPredicate::Tier { .. }
            | FieldPredicate::DomainArch(_)
            | FieldPredicate::ClusterSize(_)
            | FieldPredicate::CentroidLen(_)
            | FieldPredicate::ConservedPct(_)
            | FieldPredicate::PctId(_)
            | FieldPredicate::Cov(_)
            | FieldPredicate::IsCentroid(_) => Self::MultiValuedExistential,
        }
    }
}

/// Computes the exact disjoint 6-way authoritative `pe` partition `[S_0, S_1, S_2, S_3, S_4, S_5]`
/// of `scope` (`INV-P3D-PE-AUTHORITY-5`).
///
/// Curated levels `1..=5` (`ProteinExistenceLevel`) are assigned in vault authority order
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

    for want_full in [true, false] {
        for &svc in &ctx.relational_services {
            if remaining.is_empty() {
                break;
            }
            let is_full = svc.reader().entity_kind() == VaultEntityKind::FullLengthProtein;
            if is_full != want_full {
                continue;
            }
            let meta = svc.reader().metadata();
            let has_curated_pe = ProteinExistenceLevel::ALL
                .iter()
                .any(|&lvl| meta.pe_cardinality(lvl.to_pe()) > 0);
            if !has_curated_pe {
                continue;
            }
            let svc_cands = project_chain_scope_to_service_seqs(ctx, svc, &remaining);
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

fn collect_direct_pe_leaves<'a>(expr: &'a FilterExpr, out: &mut Vec<&'a NumericPredicate<u8>>) {
    match expr {
        FilterExpr::Pred(FieldPredicate::Pe(np)) => out.push(np),
        FilterExpr::Not(inner) | FilterExpr::Chain(inner) | FilterExpr::Protein(inner) => {
            collect_direct_pe_leaves(inner, out);
        }
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            for c in children {
                collect_direct_pe_leaves(c, out);
            }
        }
        FilterExpr::All
        | FilterExpr::Empty
        | FilterExpr::Handle(_)
        | FilterExpr::Bitmap(_)
        | FilterExpr::ClustersOf(_)
        | FilterExpr::Pred(_) => {}
    }
}

fn substitute_direct_pe(expr: &FilterExpr, pe_val: u8) -> FilterExpr {
    match expr {
        FilterExpr::Pred(FieldPredicate::Pe(np)) => {
            if np.matches_ord(pe_val) {
                FilterExpr::All
            } else {
                FilterExpr::Empty
            }
        }
        FilterExpr::Not(inner) => FilterExpr::Not(Box::new(substitute_direct_pe(inner, pe_val))),
        FilterExpr::Chain(inner) => {
            FilterExpr::Chain(Box::new(substitute_direct_pe(inner, pe_val)))
        }
        FilterExpr::Protein(inner) => {
            FilterExpr::Protein(Box::new(substitute_direct_pe(inner, pe_val)))
        }
        FilterExpr::And(children) => FilterExpr::And(
            children
                .iter()
                .map(|c| substitute_direct_pe(c, pe_val))
                .collect(),
        ),
        FilterExpr::Or(children) => FilterExpr::Or(
            children
                .iter()
                .map(|c| substitute_direct_pe(c, pe_val))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn eval_protein_scope_no_direct_pe<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    inner: &FilterExpr,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if scope.is_empty() || ctx.relational_services.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    let has_clade = expr_contains_clade(inner);
    let has_any_tax = ctx.p3d.metadata().taxonomy().is_some() || ctx.fallback_pvtax.is_some();
    let rewritten_arch = prepare_p3d_relational_arch_rewrite(ctx, inner)?;
    let mut out = RoaringBitmap::new();
    for &svc in &ctx.relational_services {
        let svc_cands = project_chain_scope_to_service_seqs(ctx, svc, scope);
        if svc_cands.is_empty() {
            continue;
        }
        if has_clade && svc.reader().metadata().taxonomy().is_none() && has_any_tax {
            continue;
        }
        let eff_expr = select_relational_expr_for_svc(svc, inner, rewritten_arch.as_ref());
        let seq_bm = svc.eval_expr_with_candidates_and_precision(
            eff_expr,
            Some(&svc_cands),
            ctx.float_precision,
        )?;
        out |= project_service_seq_bitmap_to_chains(svc, ctx.p3d, &seq_bm);
    }
    Ok(&out & scope)
}

fn eval_protein_scope_in_chain_space<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    inner: &FilterExpr,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if scope.is_empty() || ctx.relational_services.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    let mut pe_leaves = Vec::new();
    collect_direct_pe_leaves(inner, &mut pe_leaves);
    if pe_leaves.is_empty() {
        return eval_protein_scope_no_direct_pe(ctx, inner, scope);
    }

    // Partition `scope` into disjoint authoritative `PE` buckets `S_0..=S_5`, group non-empty
    // buckets that share identical truth vectors across all direct `Pe` leaves (`<= 6` groups),
    // and evaluate each equivalence class cleanly so `M:N` joins never leak `pe = 0` from
    // unannotated vaults (`INV-P3D-PE-AUTHORITY-5`).
    let buckets = compute_authoritative_pe_partition(ctx, scope);
    let mut groups: Vec<(Vec<bool>, u8, RoaringBitmap)> = Vec::with_capacity(6);
    for (k_usize, bm) in buckets.into_iter().enumerate() {
        if bm.is_empty() {
            continue;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "k_usize is bounded by array index 0..6"
        )]
        let k = k_usize as u8;
        let truth_vec: Vec<bool> = pe_leaves.iter().map(|np| np.matches_ord(k)).collect();
        if let Some((_, _, existing)) = groups.iter_mut().find(|(tv, _, _)| *tv == truth_vec) {
            *existing |= bm;
        } else {
            groups.push((truth_vec, k, bm));
        }
    }

    let mut out = RoaringBitmap::new();
    for (_, sample_k, s_bucket) in groups {
        let rewritten = substitute_direct_pe(inner, sample_k);
        let group_hits = eval_protein_scope_no_direct_pe(ctx, &rewritten, &s_bucket)?;
        if !group_hits.is_empty() {
            if out.is_empty() {
                out = group_hits;
            } else {
                out |= group_hits;
            }
        }
    }
    Ok(out)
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
    use pvault_core::predicates::DiscreteBounds;

    let ge1_bounds = np.exact_discrete_bounds(1, u32::MAX);
    match ge1_bounds {
        DiscreteBounds::Empty => return RoaringBitmap::new(),
        DiscreteBounds::Interval {
            min: 1,
            max: u32::MAX,
        } => return scope.clone(),
        _ => {}
    }
    if ctx.relational_services.is_empty() {
        return if np.matches_ord(1) {
            scope.clone()
        } else {
            RoaringBitmap::new()
        };
    }

    // Prioritize `FullLengthProtein` services ahead of `DomainSlice` services to assign every
    // chain a unique, deterministic `effective_chain_count >= 1` (`1` for orphan chains).
    let mut ordered_sources: Vec<ChainCountSource<'_, S>> =
        Vec::with_capacity(ctx.relational_services.len());
    for want_full in [true, false] {
        for &svc in &ctx.relational_services {
            let is_full = svc.reader().entity_kind() == VaultEntityKind::FullLengthProtein;
            if is_full != want_full {
                continue;
            }
            if svc.requires_p3d_join_sidecar() {
                if let Some(join_idx) = svc.p3d_join_bitmaps() {
                    ordered_sources.push(ChainCountSource::Join(svc, join_idx));
                }
            } else if !svc.is_coindexed_p3d() {
                ordered_sources.push(ChainCountSource::Exempt(build_exempt_chain_count_map(
                    svc, ctx.p3d, scope,
                )));
            }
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
        FilterExpr::ClustersOf(inner) => eval_clusters_of_in_chain_space(ctx, inner, scope),
        FilterExpr::Chain(inner) => eval_chain_expr(ctx, inner, scope),
        FilterExpr::Protein(inner) => eval_protein_scope_in_chain_space(ctx, inner, scope),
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
    if ctx.relational_services.is_empty() {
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
    if is_arch
        && !ctx
            .relational_services
            .iter()
            .any(|svc| vault_supports_domain_arch(svc))
    {
        anyhow::bail!(
            "Cannot evaluate domain architecture filter on FROM structures: none of the attached vaults have a companion .pdom domain sidecar or Pfam family index."
        );
    }
    let pos_expr = FilterExpr::Pred(pos_pred);
    let mut pos_chains = RoaringBitmap::new();
    for &svc in &ctx.relational_services {
        if is_arch && !vault_supports_domain_arch(svc) {
            continue;
        }
        let svc_cands = project_chain_scope_to_service_seqs(ctx, svc, scope);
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
    let is_tax_bound = matches!(pos_pred, FieldPredicate::TaxId(_));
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
        pos_chains |= eval_secondary_accession_species(ctx.p3d, sp, p1d_scope);
    }
    let p1d_meta = ctx.p3d.metadata();
    for &svc in &ctx.relational_services {
        let svc_cands = project_chain_scope_to_service_seqs(ctx, svc, scope);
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
            let svc_cands = project_chain_scope_to_service_seqs(ctx, svc, scope);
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

fn resolve_canonical_window_for_chain<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    input: super::structure3d::RawChainWindowInput<'_>,
) -> super::structure3d::CanonicalChainWindow {
    for want_full in [true, false] {
        for &svc in &ctx.relational_services {
            let is_full = svc.reader().entity_kind() == VaultEntityKind::FullLengthProtein;
            if is_full != want_full {
                continue;
            }
            let Some(join_idx) = svc.p3d_join_bitmaps() else {
                continue;
            };
            if let Some(win) = svc.resolve_canonical_p3d_chain_window(join_idx, input) {
                return win;
            }
        }
    }
    super::structure3d::CanonicalChainWindow {
        atom_start_0based: 0,
        atom_len: input.full_len,
        canonical_origin_0based: input.raw_span_start,
    }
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
        return Ok(polarity.apply(false));
    };
    if chain_entry.span_len == 0 {
        return Ok(polarity.apply(false));
    }
    let soa_3d = view.soa_3d();
    let c_idx = cid.get() as usize;
    let chain_gaps = soa_3d.chain_gap_runs(c_idx);
    let is_experimental = soa_3d
        .source(c_idx)
        .is_some_and(pvault_core::types::StructureSource::is_experimental);
    let win = resolve_canonical_window_for_chain(
        ctx,
        super::structure3d::RawChainWindowInput {
            chain_id: cid,
            full_len: chain_entry.span_len,
            raw_span_start: chain_entry.span_start,
            is_experimental,
            chain_gap_runs: chain_gaps,
        },
    );
    let (start_0based, eff_len, span_start_0based) = (
        win.atom_start_0based,
        win.atom_len,
        win.canonical_origin_0based,
    );
    if !ctx
        .p3d
        .unpack_chain_residues_window(cid, start_0based, eff_len, scratch_res)?
    {
        return Ok(polarity.apply(false));
    }
    let eff_gaps = super::structure3d::slice_chain_gap_runs(
        chain_gaps,
        chain_entry.span_len,
        start_0based,
        eff_len,
        slice_gaps,
    );

    if !spec.matches_stage1_residues_with_gaps(scratch_res, span_start_0based, eff_gaps) {
        return Ok(polarity.apply(false));
    }
    let Ok((state0, _, _)) = ctx.p3d.load_state0_frame(cid) else {
        return Ok(polarity.apply(false));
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
    if ctx.relational_services.is_empty() {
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
    match ChainAttrResolution::of(pred) {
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
        FieldPredicate::Has3d(ConformationFilter::With3dEnsemble) => Ok(scope.clone()),
        FieldPredicate::Has3d(ConformationFilter::Without3dEnsemble) => Ok(RoaringBitmap::new()),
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
        _ => unreachable!(
            "non-MultiValuedExistential predicate routed to eval_chain_existential_pred"
        ),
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

    const ALL_67_CANONICAL_CLAUSE_PAIRS: &[(&str, Option<&str>)] = &[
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
        ("chain_count = 1", Some("chain_count != 1")),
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

    fn arb_chain_scope_inner() -> impl Strategy<Value = FilterExpr> {
        let allowed_clauses: Vec<&'static str> = ALL_67_CANONICAL_CLAUSE_PAIRS
            .iter()
            .flat_map(|&(pos, neg_opt)| {
                let is_allowed = FilterExpr::parse(&format!("chain({pos})")).is_ok();
                if is_allowed {
                    neg_opt.into_iter().chain(std::iter::once(pos)).collect()
                } else {
                    Vec::new()
                }
            })
            .collect();
        let leaf = (0..allowed_clauses.len()).prop_map(move |idx| {
            FilterExpr::parse(allowed_clauses[idx]).expect("valid chain-scope leaf")
        });
        leaf.prop_recursive(2, 8, 2, |inner| {
            prop_oneof![
                inner.clone().prop_map(|e| FilterExpr::Not(Box::new(e))),
                prop::collection::vec(inner.clone(), 1..=2).prop_map(FilterExpr::And),
                prop::collection::vec(inner, 1..=2).prop_map(FilterExpr::Or),
            ]
        })
    }

    fn arb_protein_scope_inner() -> impl Strategy<Value = FilterExpr> {
        let leaf = (0..ALL_67_CANONICAL_CLAUSE_PAIRS.len(), any::<bool>()).prop_map(
            |(idx, use_inline_neg)| {
                let (pos_s, neg_opt) = ALL_67_CANONICAL_CLAUSE_PAIRS[idx];
                let raw = if use_inline_neg {
                    neg_opt.unwrap_or(pos_s)
                } else {
                    pos_s
                };
                FilterExpr::parse(raw).expect("valid canonical leaf")
            },
        );
        let chain_leaf = arb_chain_scope_inner().prop_map(|e| FilterExpr::Chain(Box::new(e)));
        prop_oneof![4 => leaf, 1 => chain_leaf].prop_recursive(2, 10, 2, |inner| {
            prop_oneof![
                inner.clone().prop_map(|e| FilterExpr::Not(Box::new(e))),
                inner
                    .clone()
                    .prop_map(|e| FilterExpr::ClustersOf(Box::new(e))),
                prop::collection::vec(inner.clone(), 1..=2).prop_map(FilterExpr::And),
                prop::collection::vec(inner, 1..=2).prop_map(FilterExpr::Or),
            ]
        })
    }

    fn arb_chain_expr() -> impl Strategy<Value = FilterExpr> {
        let leaf = (0..ALL_67_CANONICAL_CLAUSE_PAIRS.len(), any::<bool>()).prop_map(
            |(idx, use_inline_neg)| {
                let (pos_s, neg_opt) = ALL_67_CANONICAL_CLAUSE_PAIRS[idx];
                let raw = if use_inline_neg {
                    neg_opt.unwrap_or(pos_s)
                } else {
                    pos_s
                };
                FilterExpr::parse(raw).expect("valid canonical leaf")
            },
        );
        let chain_leaf = arb_chain_scope_inner().prop_map(|e| FilterExpr::Chain(Box::new(e)));
        let protein_leaf = arb_protein_scope_inner().prop_map(|e| FilterExpr::Protein(Box::new(e)));
        prop_oneof![4 => leaf, 1 => chain_leaf, 1 => protein_leaf].prop_recursive(
            3,
            16,
            3,
            |inner| {
                prop_oneof![
                    inner.clone().prop_map(|e| FilterExpr::Not(Box::new(e))),
                    inner
                        .clone()
                        .prop_map(|e| FilterExpr::ClustersOf(Box::new(e))),
                    prop::collection::vec(inner.clone(), 1..=3).prop_map(FilterExpr::And),
                    prop::collection::vec(inner, 1..=3).prop_map(FilterExpr::Or),
                ]
            },
        )
    }

    #[test]
    fn test_all_67_canonical_fields_partition_u_p3d_and_inline_negation_matches_not()
    -> anyhow::Result<()> {
        assert_eq!(
            ALL_67_CANONICAL_CLAUSE_PAIRS.len(),
            CanonicalFilterField::ALL.len(),
            "Clause table covers all 67 CanonicalFilterField variants"
        );
        let fx = build_demorgan_fixture()?;
        let services = [&fx.sprot_svc, &fx.pfam_svc];

        for &(pos_raw, neg_opt) in ALL_67_CANONICAL_CLAUSE_PAIRS {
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
            if let Some(neg_raw) = neg_opt {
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
    fn test_chain_count_protein_chain_and_species_pdb_parity() -> anyhow::Result<()> {
        let fx = build_demorgan_fixture()?;
        let services = [&fx.sprot_svc, &fx.pfam_svc];
        let eval = |q: &str| {
            eval_p3d_chain_filter_expr(&fx.p3d, &services, &FilterExpr::parse(q).unwrap()).unwrap()
        };

        let mut expected_egfr = RoaringBitmap::new();
        for tok in ["1M17_A", "AF-P00533-F1"] {
            for sid in fx.p3d.companion_p1d().metadata().lookup_all_accessions(tok) {
                expected_egfr.insert(sid.get());
            }
        }
        let expected_non_egfr = &fx.u_p3d - &expected_egfr;

        // Fix `species` `is_tax_bound` PDB retain bug: PDB chain `1M17_A` MUST match `species = 'HUMAN'`!
        assert_eq!(eval("species = 'HUMAN'"), expected_egfr);

        // `chain_count` orphan-chain totality & NNF total-inversion laws:
        assert!(eval("chain_count = 0").is_empty());
        assert_eq!(eval("chain_count >= 1"), fx.u_p3d);
        assert_eq!(eval("chain_count != 0"), fx.u_p3d);
        assert_eq!(eval("chain_count >= 2"), expected_egfr);
        assert_eq!(eval("chain_count < 2"), expected_non_egfr);
        assert_eq!(eval("chain_count = 1"), expected_non_egfr);
        assert_eq!(eval("NOT (chain_count >= 2)"), eval("chain_count < 2"));

        // `FilterExpr::Protein` and `FilterExpr::Chain` on `.p3d`-rooted queries:
        let orphan_id = fx
            .p3d
            .companion_p1d()
            .metadata()
            .lookup_accession("7ORP_A")
            .expect("7ORP_A")
            .get();
        let prot_all = eval("protein(all)");
        assert!(!prot_all.contains(orphan_id));
        assert_eq!(prot_all.len(), 3);
        assert_eq!(
            eval("NOT protein(all)").iter().collect::<Vec<_>>(),
            vec![orphan_id]
        );
        assert_eq!(
            eval("protein(reviewed = true AND chain(source = 'pdb'))"),
            expected_egfr
        );

        let pdb_id = fx
            .p3d
            .companion_p1d()
            .metadata()
            .lookup_accession("1M17_A")
            .expect("1M17_A")
            .get();
        assert_eq!(
            eval("chain(source = 'pdb' AND cofactor = 'ZN')")
                .iter()
                .collect::<Vec<_>>(),
            vec![pdb_id]
        );

        // `clusters_of` prevents multi-service negation split-brain & protein-space leakage:
        assert_eq!(eval("clusters_of(family != 'PF00069')"), expected_non_egfr);
        assert!(eval("clusters_of(source = 'pdb' AND plddt >= 90)").is_empty());
        Ok(())
    }

    #[test]
    fn test_clusters_of_retains_1d_only_seeds_and_guards_untaxed_clade() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let pvtax = build_synthetic_pvtax(tmp.path())?;
        let seq_1d_human = "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVW";
        let seq_3d_mouse = "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVA";

        // Build `.p3d` containing ONLY `seq_3d_mouse` (`P99999_MOUSE`); `seq_1d_human` has NO 3D chain!
        let p3d_path = tmp.path().join("structures.p3d");
        let mut pw = StructureVaultWriter::new();
        push_fixture_chain(
            &mut pw,
            FixtureChainSpec {
                acc: "AF-P99999-F1",
                sec: Some("KIN_MOUSE"),
                seq_str: seq_3d_mouse,
                tax: Some(562),
                src: StructureSource::AfdbSwissProt,
                qual_q: 90,
                cof: None,
            },
        )?;
        pw.finish(&p3d_path)?;
        let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
            &p3d_path,
        )?)?);

        // Build `.pvault` cluster with BOTH 1D-only `P88888_HUMAN` and 3D-modeled `P99999_MOUSE` in cluster 0.
        let sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n#=GF ID MixedCluster\n#=GF AC PF90010.1\n",
                "#=GS sp|P88888|KIN_HUMAN DE Human 1D-only kinase OS=Homo sapiens OX=9606 GN=KINH PE=1 SV=1\n",
                "#=GS sp|P99999|KIN_MOUSE DE Mouse 3D kinase OS=Escherichia coli OX=562 GN=KINM PE=1 SV=1\n",
                "sp|P88888|KIN_HUMAN {seq_1d_human}\n",
                "sp|P99999|KIN_MOUSE {seq_3d_mouse}\n",
                "//\n",
            ),
            seq_1d_human = seq_1d_human,
            seq_3d_mouse = seq_3d_mouse
        );
        let pv_path = tmp.path().join("mixed.pvault");
        let mut vw = VaultWriter::new(TopologyMode::Monolithic);
        vw.set_taxonomy_fallback(Arc::clone(&pvtax));
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
        vw.finish(&pv_path)?;

        let taxed_reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&pv_path)?)?.with_taxonomy(Arc::clone(&pvtax)),
        );
        let untaxed_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);
        let taxed_svc = VaultService::new(taxed_reader).with_structure_vault(Arc::clone(&p3d));
        let untaxed_svc = VaultService::new(untaxed_reader).with_structure_vault(Arc::clone(&p3d));

        // 1D-only human seed expands to cluster 0 and projects to mouse 3D chain 0!
        let bm_species = eval_p3d_chain_filter_expr(
            &p3d,
            &[&taxed_svc],
            &FilterExpr::parse("clusters_of(species = 'HUMAN')")?,
        )?;
        assert_eq!(bm_species.iter().collect::<Vec<_>>(), vec![0]);

        // Scope invariance: narrowed `scope` matches full-universe result intersected with `scope`.
        let bm_narrow = eval_p3d_chain_filter_expr(
            &p3d,
            &[&taxed_svc],
            &FilterExpr::parse("source = 'afdb' AND clusters_of(species = 'HUMAN')")?,
        )?;
        assert_eq!(bm_narrow, bm_species);

        // Untaxed companion service must NOT trigger a missing-pvtax error when another service provides taxonomy.
        let bm_clade = eval_p3d_chain_filter_expr(
            &p3d,
            &[&taxed_svc, &untaxed_svc],
            &FilterExpr::parse("clusters_of(clade = 'Mammalia')")?,
        )?;
        assert_eq!(bm_clade.iter().collect::<Vec<_>>(), vec![0]);
        Ok(())
    }

    #[test]
    fn test_chain_count_prebuilt_sidecar_only_missing_skips_exempt_fallback() -> anyhow::Result<()>
    {
        let tmp = tempfile::tempdir()?;
        let p3d_path = tmp.path().join("non_exempt_260.p3d");
        let seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        let mut pw = StructureVaultWriter::new();
        // Add 260 chains (> 256 exempt threshold) with two chains mapping to P00001.
        for i in 0..260u32 {
            let acc = if i < 2 {
                format!("1TST_{i}")
            } else {
                format!("AF-P{i:05}-F1")
            };
            let sec = if i < 2 {
                Some("P00001".to_owned())
            } else {
                Some(format!("P{i:05}"))
            };
            let src = if i == 0 {
                StructureSource::WwPdb
            } else {
                StructureSource::AfdbSwissProt
            };
            push_fixture_chain(
                &mut pw,
                FixtureChainSpec {
                    acc: &acc,
                    sec: sec.as_deref(),
                    seq_str: seq,
                    tax: Some(9606),
                    src,
                    qual_q: if src.is_experimental() { 36 } else { 90 },
                    cof: None,
                },
            )?;
        }
        pw.finish(&p3d_path)?;
        let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
            &p3d_path,
        )?)?);

        let sto = format!("# STOCKHOLM 1.0\nsp|P00001|T1_HUMAN {seq}\n//\n");
        let pv_path = tmp.path().join("non_exempt.pvault");
        let mut vw = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
        vw.finish(&pv_path)?;

        let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);
        let svc = VaultService::new(reader)
            .with_p3d_join_policy(crate::service::P3dJoinLoadPolicy::PrebuiltSidecarOnly)
            .with_structure_vault(Arc::clone(&p3d));
        assert!(svc.requires_p3d_join_sidecar());
        assert!(svc.p3d_join_bitmaps().is_none());

        let mut u_p3d = RoaringBitmap::new();
        u_p3d.insert_range(0..260);
        assert!(
            eval_p3d_chain_filter_expr(&p3d, &[&svc], &FilterExpr::parse("chain_count >= 2")?)?
                .is_empty(),
            "Missing .p3djoin under PrebuiltSidecarOnly must NOT run exempt certification fallback"
        );
        assert_eq!(
            eval_p3d_chain_filter_expr(&p3d, &[&svc], &FilterExpr::parse("chain_count = 1")?)?,
            u_p3d
        );
        Ok(())
    }

    fn build_pe_authority_fixture() -> anyhow::Result<DeMorganTestFixture> {
        let tmp = tempfile::tempdir()?;
        let pvtax = build_synthetic_pvtax(tmp.path())?;
        // Shared 30-aa N-terminal domain + distinct 30-aa C-terminal tails so:
        // - `sprot` has `P00533` (`PE=1`) with `dom_a + tail_sprot` (60 aa) -> joins C0 only.
        // - `pfam` has `DOMX_HUMAN/1-30` (`PE=0`) with `dom_a` (30 aa) -> joins BOTH C0 and C1 (true M:N join!).
        // - `C2` (`7ORP_A`) is an orphan chain (`PE=0`, unjoined).
        let dom_a = "MACDEFGHIKLMNPQRSTVWYACDEFGHIK";
        let tail_sprot = "LMNPQRSTVWYACDEFGHIKLMNPQRSTVW";
        let tail_isoform = "GGGGGGGGGGSSSSSSSSSSTTTTTTTTTT";
        let seq_c0 = format!("{dom_a}{tail_sprot}");
        let seq_c1 = format!("{dom_a}{tail_isoform}");
        let seq_c2 = "MAAAAAAAAAABBBBBBBBBBCCCCCCCCCCDDDDDDDDDDEEEEEEEEEEFFFFFFFFFF"
            .replace('B', "N")
            .replace('F', "L");

        let p3d_path = tmp.path().join("pe_authority.p3d");
        let mut pw = StructureVaultWriter::new();
        for spec in [
            FixtureChainSpec {
                acc: "AF-P00533-F1",
                sec: Some("DOMX_HUMAN"),
                seq_str: &seq_c0,
                tax: Some(9606),
                src: StructureSource::AfdbSwissProt,
                qual_q: 92,
                cof: None,
            },
            FixtureChainSpec {
                acc: "1ISO_A",
                sec: Some("DOMX_HUMAN"),
                seq_str: &seq_c1,
                tax: Some(9606),
                src: StructureSource::WwPdb,
                qual_q: 40,
                cof: None,
            },
            FixtureChainSpec {
                acc: "7ORP_A",
                sec: None,
                seq_str: &seq_c2,
                tax: None,
                src: StructureSource::WwPdb,
                qual_q: 50,
                cof: None,
            },
        ] {
            push_fixture_chain(&mut pw, spec)?;
        }
        pw.finish(&p3d_path)?;
        let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
            &p3d_path,
        )?)?);

        let sprot_sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n#=GF ID Sprot1\n#=GF AC PF90001.1\n",
                "#=GS sp|P00533|EGFR_HUMAN DE Receptor kinase OS=Homo sapiens OX=9606 GN=EGFR PE=1 SV=2\n",
                "sp|P00533|EGFR_HUMAN {seq_c0}\n//\n",
            ),
            seq_c0 = seq_c0
        );
        let sprot_path = tmp.path().join("sprot_pe.pvault");
        let mut sw = VaultWriter::new(TopologyMode::Monolithic);
        sw.set_taxonomy_fallback(Arc::clone(&pvtax));
        parse_stockholm_stream(Cursor::new(sprot_sto.as_bytes()), |c| sw.add_cluster(c))?;
        sw.finish(&sprot_path)?;
        let sprot_svc = VaultService::new(Arc::new(
            VaultReader::open(LocalMmapStorage::open(&sprot_path)?)?
                .with_taxonomy(Arc::clone(&pvtax)),
        ))
        .with_structure_vault(Arc::clone(&p3d));

        let pfam_sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n#=GF ID Pkinase\n#=GF AC PF00069.1\n",
                "#=GS DOMX_HUMAN/1-30 DE Kinase domain TaxID=9606\n",
                "DOMX_HUMAN/1-30 {dom_a}\n//\n",
            ),
            dom_a = dom_a
        );
        let pfam_path = tmp.path().join("pfam_pe.pvault");
        let mut fw = VaultWriter::new(TopologyMode::Monolithic);
        fw.set_taxonomy_fallback(Arc::clone(&pvtax));
        parse_stockholm_stream(Cursor::new(pfam_sto.as_bytes()), |c| {
            let tiers = vec![PfamTier::Seed as u8; c.members.len()];
            fw.add_cluster_with_tiers(c, &tiers)
        })?;
        fw.finish(&pfam_path)?;
        let pfam_svc = VaultService::new(Arc::new(
            VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?.with_taxonomy(pvtax),
        ))
        .with_structure_vault(Arc::clone(&p3d));

        let mut u_p3d = RoaringBitmap::new();
        u_p3d.insert_range(0..3);
        Ok(DeMorganTestFixture {
            _tmp: tmp,
            p3d,
            sprot_svc,
            pfam_svc,
            u_p3d,
        })
    }

    #[test]
    fn test_curated_pe_authority_masks_unannotated_pe0_including_mn_joins() -> anyhow::Result<()> {
        let fx = build_pe_authority_fixture()?;
        let p3d = &fx.p3d;
        let services = [&fx.sprot_svc, &fx.pfam_svc];
        let eval = |q: &str| {
            eval_p3d_chain_filter_expr(p3d, &services, &FilterExpr::parse(q).unwrap()).unwrap()
        };

        let c0 = p3d
            .companion_p1d()
            .metadata()
            .lookup_accession("AF-P00533-F1")
            .expect("c0")
            .get();
        let c1 = p3d
            .companion_p1d()
            .metadata()
            .lookup_accession("1ISO_A")
            .expect("c1")
            .get();
        let c2 = p3d
            .companion_p1d()
            .metadata()
            .lookup_accession("7ORP_A")
            .expect("c2")
            .get();

        // Top-level authoritative PE resolution (`INV-P3D-PE-AUTHORITY-5`):
        assert!(eval("pe = 0 AND pe >= 1").is_empty());
        assert_eq!(eval("pe = 0"), eval("NOT (pe >= 1)"));
        assert_eq!(eval("pe = 1").iter().collect::<Vec<_>>(), vec![c0]);
        let mut expected_pe0 = vec![c1, c2];
        expected_pe0.sort_unstable();
        assert_eq!(eval("pe = 0").iter().collect::<Vec<_>>(), expected_pe0);

        // Inside `protein(...)` with M:N shared `pfam` sequence (`P00533_HUMAN/1-30` joins BOTH C0 and C1):
        assert!(eval("protein(pe = 0) AND protein(pe >= 1)").is_empty());
        assert!(eval("protein(pe = 0 AND pe >= 1)").is_empty());
        assert_eq!(eval("protein(pe = 0)"), eval("protein(NOT (pe >= 1))"));
        assert_eq!(eval("protein(pe = 1)").iter().collect::<Vec<_>>(), vec![c0]);
        assert_eq!(eval("protein(pe = 0)").iter().collect::<Vec<_>>(), vec![c1]);
        Ok(())
    }

    #[test]
    fn proptest_67_field_u_p3d_boolean_algebra_and_de_morgan_laws() -> anyhow::Result<()> {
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
            .expect("67-field U_p3d De Morgan proptest");
        Ok(())
    }
}
