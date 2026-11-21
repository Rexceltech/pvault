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
    /// Non-coindexed `FullLengthProtein` vaults stably sorted in descending curation authority
    /// (`(has_reviewed, has_curated_sp, has_curated_pe)`, `INV-P3D-PROTEIN-AUTHORITY-6`).
    protein_services: Vec<&'a VaultService<S>>,
    /// Non-coindexed `DomainSlice` vaults serving strictly as the orthogonal domain annotation layer.
    domain_services: Vec<&'a VaultService<S>>,
    fallback_pvtax: Option<&'a TaxPvtaxView>,
    u_p3d: RoaringBitmap,
    float_precision: FilterFloatPrecision,
}

#[inline]
fn protein_vault_authority_key<S: VaultStorage>(svc: &VaultService<S>) -> (bool, bool, bool) {
    let reader = svc.reader();
    let meta = reader.metadata();
    let has_reviewed = meta.reviewed_cardinality() > 0;
    let has_curated_sp = reader.has_curated_signal_peptide();
    let has_curated_pe = ProteinExistenceLevel::ALL
        .iter()
        .any(|lvl| meta.pe_cardinality(lvl.to_pe()) > 0);
    (has_reviewed, has_curated_sp, has_curated_pe)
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
    let mut protein_services: Vec<&VaultService<S>> = relational_services
        .iter()
        .copied()
        .filter(|svc| svc.reader().entity_kind() == VaultEntityKind::FullLengthProtein)
        .collect();
    protein_services.sort_by_key(|a| std::cmp::Reverse(protein_vault_authority_key(a)));
    let domain_services: Vec<&VaultService<S>> = relational_services
        .iter()
        .copied()
        .filter(|svc| svc.reader().entity_kind() == VaultEntityKind::DomainSlice)
        .collect();
    let fallback_pvtax = services
        .iter()
        .find_map(|svc| svc.reader().metadata().taxonomy().map(Arc::as_ref));
    let ctx = P3dChainEvalCtx {
        p3d,
        coindexed_svc,
        relational_services,
        protein_services,
        domain_services,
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

/// Closed layer classification for expressions evaluated inside `FROM structures` `protein(...)`
/// (`Option<ProteinExprLayer>` is 1 byte via niche optimization, `INV-P3D-PROTEIN-AUTHORITY-6`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ProteinExprLayer {
    /// Orthogonal domain-annotation predicate (`DomainArch`, `Tier`, Pfam-only `FamilyName`/`FamilyId`,
    /// or `ClustersOf` containing a domain-layer predicate).
    DomainOnly = 1,
    /// Positive, `Not`-free, `All`-free, domain-free, `PredicatePolarity::Negated`-free full-length
    /// subtree evaluated strictly row-coupled over disjoint `protein_owned_slices`.
    FullLengthCoupled = 2,
    /// Chain-constant atom (`Not`, `All`, `Empty`, `Protein`, inline-negated full-length leaf),
    /// mixed-polarity `DescriptionFused`, or Boolean `And`/`Or` combining layers.
    Mixed = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ProteinExprLayer>>() == 1);

#[inline]
fn linked_chains_for_service<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    svc: &VaultService<S>,
    scope: &RoaringBitmap,
) -> RoaringBitmap {
    if scope.is_empty() {
        return RoaringBitmap::new();
    }
    if svc.universe_mask().is_none()
        && svc.requires_p3d_join_sidecar()
        && let Some(join_idx) = svc.p3d_join_bitmaps()
    {
        let mut run = MonotonicRunBitmap::new();
        for raw_cid in scope {
            if let Some(cid) = P3dChainId::new(raw_cid)
                && join_idx.seq_id_for_chain(cid).is_some()
            {
                run.push_monotonic(raw_cid);
            }
        }
        return run.into_bitmap();
    }
    let seqs = project_chain_scope_to_service_seqs(ctx, svc, scope);
    if seqs.is_empty() {
        return RoaringBitmap::new();
    }
    let mut chains = project_service_seq_bitmap_to_chains(svc, ctx.p3d, &seqs);
    chains &= scope;
    chains
}

fn protein_linked_scope<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    scope: &RoaringBitmap,
) -> RoaringBitmap {
    if scope.is_empty() {
        return RoaringBitmap::new();
    }
    let mut linked = RoaringBitmap::new();
    for &svc in ctx
        .protein_services
        .iter()
        .chain(ctx.domain_services.iter())
    {
        let rem = scope - &linked;
        if rem.is_empty() {
            break;
        }
        linked |= linked_chains_for_service(ctx, svc, &rem);
    }
    linked
}

fn protein_owned_slices<'a, S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'a, S>,
    scope: &RoaringBitmap,
) -> Vec<(&'a VaultService<S>, RoaringBitmap)> {
    let mut slices = Vec::with_capacity(ctx.protein_services.len());
    if scope.is_empty() || ctx.protein_services.is_empty() {
        return slices;
    }
    let mut remaining = scope.clone();
    for &svc in &ctx.protein_services {
        if remaining.is_empty() {
            break;
        }
        let owned = linked_chains_for_service(ctx, svc, &remaining);
        if !owned.is_empty() {
            remaining -= &owned;
            slices.push((svc, owned));
        }
    }
    slices
}

#[inline]
fn is_domain_layer_pred<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    pred: &FieldPredicate,
) -> bool {
    match pred {
        FieldPredicate::DomainArch(_) | FieldPredicate::Tier { .. } => true,
        FieldPredicate::FamilyName(_) | FieldPredicate::FamilyId(_) => {
            !ctx.domain_services.is_empty()
                && !ctx.protein_services.iter().any(|svc| {
                    svc.reader().metadata().family_mapping_mode()
                        == pvault_storage::metadata::FamilyMappingMode::ExplicitFamilyNames
                })
        }
        _ => false,
    }
}

fn expr_contains_domain_layer_pred<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    expr: &FilterExpr,
) -> bool {
    match expr {
        FilterExpr::Pred(p) => is_domain_layer_pred(ctx, p),
        FilterExpr::Not(inner)
        | FilterExpr::ClustersOf(inner)
        | FilterExpr::Chain(inner)
        | FilterExpr::Protein(inner) => expr_contains_domain_layer_pred(ctx, inner),
        FilterExpr::And(children) | FilterExpr::Or(children) => children
            .iter()
            .any(|c| expr_contains_domain_layer_pred(ctx, c)),
        FilterExpr::All | FilterExpr::Empty | FilterExpr::Handle(_) | FilterExpr::Bitmap(_) => {
            false
        }
    }
}

/// Splits an inline-negated `Polarized` (`PredicatePolarity::Negated`) atomic leaf into its
/// strictly-positive counterpart (`Some(pos_pred)`), or returns `None` for positive leaves,
/// the 6 boolean fields, and `DescriptionFused`.
fn split_inline_negated_pred(pred: &FieldPredicate) -> Option<FieldPredicate> {
    if let Some(pos) = split_inline_negated_numeric_pred(pred) {
        return Some(pos);
    }
    split_inline_negated_text_and_struct_pred(pred)
}

fn split_inline_negated_numeric_pred(pred: &FieldPredicate) -> Option<FieldPredicate> {
    fn pos_num<T: Clone>(
        np: &NumericPredicate<T>,
        wrap: fn(NumericPredicate<T>) -> FieldPredicate,
    ) -> Option<FieldPredicate> {
        np.is_negated()
            .then(|| wrap(NumericPredicate::positive(np.pred.clone())))
    }

    match pred {
        FieldPredicate::TaxId(np) => pos_num(np, FieldPredicate::TaxId),
        FieldPredicate::FamilyId(np) => pos_num(np, FieldPredicate::FamilyId),
        FieldPredicate::ClusterId(np) => pos_num(np, FieldPredicate::ClusterId),
        FieldPredicate::SeqId(np) => pos_num(np, FieldPredicate::SeqId),
        FieldPredicate::Pe(np) => pos_num(np, FieldPredicate::Pe),
        FieldPredicate::ChainCount(np) => pos_num(np, FieldPredicate::ChainCount),
        FieldPredicate::ClusterSize(np) => pos_num(np, FieldPredicate::ClusterSize),
        FieldPredicate::CentroidLen(np) => pos_num(np, FieldPredicate::CentroidLen),
        FieldPredicate::ConservedPct(np) => pos_num(np, FieldPredicate::ConservedPct),
        FieldPredicate::SeqLen(np) => pos_num(np, FieldPredicate::SeqLen),
        FieldPredicate::PctId(np) => pos_num(np, FieldPredicate::PctId),
        FieldPredicate::Cov(np) => pos_num(np, FieldPredicate::Cov),
        FieldPredicate::TmHelices(np) => pos_num(np, FieldPredicate::TmHelices),
        FieldPredicate::CoiledCoils(np) => pos_num(np, FieldPredicate::CoiledCoils),
        FieldPredicate::LongestIdr(np) => pos_num(np, FieldPredicate::LongestIdr),
        FieldPredicate::Biophysics1d { metric, pred: np } => {
            np.is_negated().then(|| FieldPredicate::Biophysics1d {
                metric: *metric,
                pred: NumericPredicate::positive(np.pred.clone()),
            })
        }
        FieldPredicate::Structure3d { metric, pred: np } => {
            np.is_negated().then(|| FieldPredicate::Structure3d {
                metric: *metric,
                pred: NumericPredicate::positive(np.pred.clone()),
            })
        }
        FieldPredicate::TerminalBiophysics(tp) => tp.polarity.is_negated().then(|| {
            let mut pos = tp.clone();
            pos.polarity = PredicatePolarity::Positive;
            FieldPredicate::TerminalBiophysics(pos)
        }),
        _ => None,
    }
}

fn split_inline_negated_text_and_struct_pred(pred: &FieldPredicate) -> Option<FieldPredicate> {
    fn pos_str(
        sp: &StringMatchPredicate,
        wrap: fn(StringMatchPredicate) -> FieldPredicate,
    ) -> Option<FieldPredicate> {
        let (pos, neg) = sp.split_negation();
        neg.then(|| wrap(pos))
    }

    match pred {
        FieldPredicate::Species(sp) => pos_str(sp, FieldPredicate::Species),
        FieldPredicate::FamilyName(sp) => pos_str(sp, FieldPredicate::FamilyName),
        FieldPredicate::Accession(sp) => pos_str(sp, FieldPredicate::Accession),
        FieldPredicate::Gene(sp) => pos_str(sp, FieldPredicate::Gene),
        FieldPredicate::Description(sp) => pos_str(sp, FieldPredicate::Description),
        FieldPredicate::Ec(sp) => pos_str(sp, FieldPredicate::Ec),
        FieldPredicate::Clade {
            selectors,
            polarity: PredicatePolarity::Negated,
        } => Some(FieldPredicate::Clade {
            selectors: selectors.clone(),
            polarity: PredicatePolarity::Positive,
        }),
        FieldPredicate::Location {
            locations,
            polarity: PredicatePolarity::Negated,
        } => Some(FieldPredicate::Location {
            locations: locations.clone(),
            polarity: PredicatePolarity::Positive,
        }),
        FieldPredicate::Tier {
            tiers,
            polarity: PredicatePolarity::Negated,
        } => Some(FieldPredicate::Tier {
            tiers: tiers.clone(),
            polarity: PredicatePolarity::Positive,
        }),
        FieldPredicate::DomainArch(pat) if pat.polarity.is_negated() => {
            Some(FieldPredicate::DomainArch(ArchPattern {
                steps: pat.steps.clone(),
                raw: pat.raw.clone(),
                polarity: PredicatePolarity::Positive,
            }))
        }
        FieldPredicate::PrositeMotif {
            pattern,
            raw,
            polarity: PredicatePolarity::Negated,
        } => Some(FieldPredicate::PrositeMotif {
            pattern: pattern.clone(),
            raw: raw.clone(),
            polarity: PredicatePolarity::Positive,
        }),
        FieldPredicate::StructureSource {
            sources,
            polarity: PredicatePolarity::Negated,
        } => Some(FieldPredicate::StructureSource {
            sources: sources.clone(),
            polarity: PredicatePolarity::Positive,
        }),
        FieldPredicate::StructureLicense {
            licenses,
            polarity: PredicatePolarity::Negated,
        } => Some(FieldPredicate::StructureLicense {
            licenses: licenses.clone(),
            polarity: PredicatePolarity::Positive,
        }),
        FieldPredicate::StructureCofactor {
            cofactors,
            wildcard_any,
            polarity: PredicatePolarity::Negated,
        } => Some(FieldPredicate::StructureCofactor {
            cofactors: cofactors.clone(),
            wildcard_any: *wildcard_any,
            polarity: PredicatePolarity::Positive,
        }),
        FieldPredicate::Structure3diMotif {
            pattern,
            raw,
            polarity: PredicatePolarity::Negated,
        } => Some(FieldPredicate::Structure3diMotif {
            pattern: pattern.clone(),
            raw: raw.clone(),
            polarity: PredicatePolarity::Positive,
        }),
        FieldPredicate::StructureConstellation {
            spec,
            raw,
            polarity: PredicatePolarity::Negated,
        } => Some(FieldPredicate::StructureConstellation {
            spec: spec.clone(),
            raw: raw.clone(),
            polarity: PredicatePolarity::Positive,
        }),
        _ => None,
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
        | FilterExpr::Protein(_) => ProteinExprLayer::Mixed,
        FilterExpr::Chain(_) | FilterExpr::Bitmap(_) => ProteinExprLayer::FullLengthCoupled,
        FilterExpr::ClustersOf(inner) => {
            if expr_contains_domain_layer_pred(ctx, inner) {
                ProteinExprLayer::DomainOnly
            } else {
                ProteinExprLayer::FullLengthCoupled
            }
        }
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
            } else if split_inline_negated_pred(p).is_some() {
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
        | FilterExpr::Protein(_) => true,
        FilterExpr::ClustersOf(inner) => expr_contains_domain_layer_pred(ctx, inner),
        FilterExpr::Pred(FieldPredicate::DescriptionFused(_))
        | FilterExpr::And(_)
        | FilterExpr::Or(_)
        | FilterExpr::Chain(_)
        | FilterExpr::Bitmap(_) => false,
        FilterExpr::Pred(p) => {
            is_domain_layer_pred(ctx, p) || split_inline_negated_pred(p).is_some()
        }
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
        | FilterExpr::Protein(_) => false,
        FilterExpr::Chain(_) | FilterExpr::Bitmap(_) => true,
        FilterExpr::ClustersOf(inner) => !expr_contains_domain_layer_pred(ctx, inner),
        FilterExpr::Pred(FieldPredicate::DescriptionFused(fused)) => {
            fused.preds.iter().any(|sp| !sp.split_negation().1)
        }
        FilterExpr::Pred(p) => {
            !is_domain_layer_pred(ctx, p) && split_inline_negated_pred(p).is_none()
        }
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
    let has_any_tax = ctx.p3d.metadata().taxonomy().is_some() || ctx.fallback_pvtax.is_some();
    if expr_contains_clade(expr) && svc.reader().metadata().taxonomy().is_none() && has_any_tax {
        return Ok(RoaringBitmap::new());
    }
    svc.eval_expr_with_candidates_and_precision(expr, Some(cand_seqs), ctx.float_precision)
}

fn eval_full_length_coupled_in_protein_scope<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    expr: &FilterExpr,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if scope.is_empty() || ctx.protein_services.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    let slices = protein_owned_slices(ctx, scope);
    let mut out = RoaringBitmap::new();
    for (svc, owned_scope) in slices {
        let svc_cands = project_chain_scope_to_service_seqs(ctx, svc, &owned_scope);
        if svc_cands.is_empty() {
            continue;
        }
        let seq_bm = eval_single_full_length_expr_on_svc(ctx, svc, expr, &svc_cands)?;
        if !seq_bm.is_empty() {
            let mut proj = project_service_seq_bitmap_to_chains(svc, ctx.p3d, &seq_bm);
            proj &= &owned_scope;
            out |= proj;
        }
    }
    Ok(out)
}

fn eval_domain_layer_positive_expr<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    pos_expr: &FilterExpr,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if scope.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    let has_arch = expr_contains_domain_arch(pos_expr);
    let rewritten_arch = prepare_p3d_relational_arch_rewrite(ctx, pos_expr)?;
    let mut out = RoaringBitmap::new();
    for &svc in &ctx.domain_services {
        let svc_cands = project_chain_scope_to_service_seqs(ctx, svc, scope);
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
        for &svc in &ctx.protein_services {
            if !vault_supports_domain_arch(svc) {
                continue;
            }
            let svc_cands = project_chain_scope_to_service_seqs(ctx, svc, scope);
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
    Ok(&out & scope)
}

fn eval_protein_scope_expr<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    expr: &FilterExpr,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if scope.is_empty() || ctx.relational_services.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    match expr {
        FilterExpr::All => Ok(protein_linked_scope(ctx, scope)),
        FilterExpr::Empty => Ok(RoaringBitmap::new()),
        FilterExpr::Handle(h) => {
            anyhow::bail!("Unresolved handle '@{h}' inside protein(...) filter expression")
        }
        FilterExpr::Protein(inner) => eval_protein_scope_expr(ctx, inner, scope),
        FilterExpr::Not(inner) => {
            let linked = protein_linked_scope(ctx, scope);
            if linked.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            let matched = eval_protein_scope_expr(ctx, inner, &linked)?;
            Ok(linked - &matched)
        }
        _ => match classify_protein_expr(ctx, expr) {
            ProteinExprLayer::FullLengthCoupled => {
                eval_full_length_coupled_in_protein_scope(ctx, expr, scope)
            }
            ProteinExprLayer::DomainOnly => eval_domain_layer_item(ctx, expr, scope),
            ProteinExprLayer::Mixed => eval_mixed_protein_expr(ctx, expr, scope),
        },
    }
}

fn eval_domain_layer_item<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    expr: &FilterExpr,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if let FilterExpr::Pred(p) = expr
        && let Some(pos_p) = split_inline_negated_pred(p)
    {
        let linked = protein_linked_scope(ctx, scope);
        if linked.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        let pos_bm = eval_domain_layer_positive_expr(ctx, &FilterExpr::Pred(pos_p), &linked)?;
        return Ok(linked - &pos_bm);
    }
    eval_domain_layer_positive_expr(ctx, expr, scope)
}

fn eval_mixed_protein_expr<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    expr: &FilterExpr,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    match expr {
        FilterExpr::Pred(FieldPredicate::DescriptionFused(fused)) => {
            let children: Vec<FilterExpr> = fused
                .preds
                .iter()
                .cloned()
                .map(|sp| FilterExpr::Pred(FieldPredicate::Description(sp)))
                .collect();
            eval_mixed_protein_and(ctx, &children, scope)
        }
        FilterExpr::Pred(p) => {
            if let Some(pos_p) = split_inline_negated_pred(p) {
                let linked = protein_linked_scope(ctx, scope);
                if linked.is_empty() {
                    return Ok(RoaringBitmap::new());
                }
                let pos_bm = eval_protein_scope_expr(ctx, &FilterExpr::Pred(pos_p), &linked)?;
                return Ok(linked - &pos_bm);
            }
            eval_full_length_coupled_in_protein_scope(ctx, expr, scope)
        }
        FilterExpr::Or(children) => eval_mixed_protein_or(ctx, children, scope),
        FilterExpr::And(children) => eval_mixed_protein_and(ctx, children, scope),
        _ => eval_protein_scope_expr(ctx, expr, scope),
    }
}

fn eval_mixed_protein_or<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    children: &[FilterExpr],
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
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
        acc |= eval_protein_scope_expr(ctx, &children[idx], &rem)?;
    }
    Ok(acc)
}

fn flatten_protein_and_items(children: &[FilterExpr], out: &mut Vec<FilterExpr>) {
    for c in children {
        match c {
            FilterExpr::And(nested) => flatten_protein_and_items(nested, out),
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
    let is_neg_like = matches!(expr, FilterExpr::Not(_) | FilterExpr::All)
        || matches!(expr, FilterExpr::Pred(p) if split_inline_negated_pred(p).is_some());
    let bucket = if is_neg_like {
        2
    } else {
        u8::from(classify_protein_expr(ctx, expr) != ProteinExprLayer::DomainOnly)
    };
    (bucket, expr.max_cost_tier() as u8)
}

fn eval_mixed_protein_and<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    children: &[FilterExpr],
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    if scope.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    let mut flat = Vec::with_capacity(children.len());
    flatten_protein_and_items(children, &mut flat);
    if flat.is_empty() {
        return Ok(protein_linked_scope(ctx, scope));
    }

    // Fast path 1: pure chain-level conjunction (zero positive full-length leaves).
    if !flat
        .iter()
        .any(|c| expr_has_positive_full_length_leaf(ctx, c))
    {
        return eval_pure_chain_level_protein_and(ctx, &flat, scope);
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
        return eval_flat_mixed_protein_and(ctx, direct_chain_atoms, direct_full_conjuncts, scope);
    }

    // Exact path 3: nested Mixed And-of-Or -> per-edge `(SeqId, Chain)` evaluation preserving
    // both exact chimeric row-coupling AND zero multi-chain `1:N` SeqId smearing.
    eval_nested_mixed_protein_and(
        ctx,
        &direct_chain_atoms,
        direct_full_conjuncts,
        &nested_mixed,
        scope,
    )
}

fn eval_pure_chain_level_protein_and<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    flat: &[FilterExpr],
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let mut order: Vec<usize> = (0..flat.len()).collect();
    order.sort_by_key(|&i| protein_and_conjunct_priority(ctx, &flat[i]));
    let mut running = scope.clone();
    let mut narrowed_to_linked = false;
    for idx in order {
        if running.is_empty() {
            break;
        }
        let item = &flat[idx];
        let is_neg = matches!(item, FilterExpr::Not(_))
            || matches!(item, FilterExpr::Pred(p) if split_inline_negated_pred(p).is_some());
        if is_neg && !narrowed_to_linked {
            running = protein_linked_scope(ctx, &running);
            narrowed_to_linked = true;
            if running.is_empty() {
                break;
            }
        }
        running = eval_protein_scope_expr(ctx, item, &running)?;
        narrowed_to_linked = true;
    }
    if !narrowed_to_linked && !running.is_empty() {
        running = protein_linked_scope(ctx, &running);
    }
    Ok(running)
}

fn eval_flat_mixed_protein_and<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    mut direct_chain_atoms: Vec<FilterExpr>,
    mut direct_full_conjuncts: Vec<FilterExpr>,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let full_expr = if direct_full_conjuncts.len() == 1 {
        direct_full_conjuncts.pop().unwrap_or(FilterExpr::Empty)
    } else {
        FilterExpr::And(direct_full_conjuncts)
    };
    let mut positive_chain_atoms = Vec::new();
    let mut negated_chain_atoms = Vec::new();
    for atom in direct_chain_atoms.drain(..) {
        let is_neg = matches!(atom, FilterExpr::Not(_) | FilterExpr::All)
            || matches!(&atom, FilterExpr::Pred(p) if split_inline_negated_pred(p).is_some());
        if is_neg {
            negated_chain_atoms.push(atom);
        } else {
            positive_chain_atoms.push(atom);
        }
    }
    positive_chain_atoms.sort_by_key(child_eval_order_key);
    negated_chain_atoms.sort_by_key(child_eval_order_key);

    let mut running = scope.clone();
    for atom in &positive_chain_atoms {
        if running.is_empty() {
            return Ok(running);
        }
        running = eval_protein_scope_expr(ctx, atom, &running)?;
    }
    if running.is_empty() {
        return Ok(running);
    }
    // Evaluate grouped FullLengthCoupled conjuncts before negated chain-constant atoms so
    // `running` is already narrowed to `protein_owned_scope ⊆ linked_scope`.
    running = eval_full_length_coupled_in_protein_scope(ctx, &full_expr, &running)?;
    for atom in &negated_chain_atoms {
        if running.is_empty() {
            return Ok(running);
        }
        running = eval_protein_scope_expr(ctx, atom, &running)?;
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

    fn eval_dom_only(
        &self,
        dom_only: &RoaringBitmap,
        chain_bms: &[RoaringBitmap],
    ) -> RoaringBitmap {
        match self {
            Self::FullExpr(_) => RoaringBitmap::new(),
            Self::ChainAtom(i) => &chain_bms[*i] & dom_only,
            Self::And(kids) => {
                let mut acc = dom_only.clone();
                for k in kids {
                    if acc.is_empty() {
                        break;
                    }
                    acc &= k.eval_dom_only(&acc, chain_bms);
                }
                acc
            }
            Self::Or(kids) => {
                let mut acc = RoaringBitmap::new();
                for k in kids {
                    let rem = dom_only - &acc;
                    if rem.is_empty() {
                        break;
                    }
                    acc |= k.eval_dom_only(&rem, chain_bms);
                }
                acc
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

fn eval_nested_mixed_protein_and<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    direct_chain_atoms: &[FilterExpr],
    direct_full_conjuncts: Vec<FilterExpr>,
    nested_mixed: &[FilterExpr],
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    let mut running = if direct_chain_atoms.is_empty() {
        protein_linked_scope(ctx, scope)
    } else {
        eval_pure_chain_level_protein_and(ctx, direct_chain_atoms, scope)?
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
        chain_bms.push(eval_protein_scope_expr(ctx, atom_expr, &running)?);
    }

    let slices = protein_owned_slices(ctx, &running);
    let mut protein_owned_union = RoaringBitmap::new();
    for (_, owned) in &slices {
        protein_owned_union |= owned;
    }

    let mut matched = RoaringBitmap::new();
    if direct_full_conjuncts.is_empty() {
        let dom_only = &running - &protein_owned_union;
        if !dom_only.is_empty() {
            matched |= tree.eval_dom_only(&dom_only, &chain_bms);
        }
    }

    let top_full_expr = match direct_full_conjuncts.len() {
        0 => None,
        1 => direct_full_conjuncts.into_iter().next(),
        _ => Some(FilterExpr::And(direct_full_conjuncts)),
    };

    for (svc, owned_scope) in slices {
        let slice_hits = eval_coupled_mixed_on_protein_slice(
            ctx,
            svc,
            &owned_scope,
            top_full_expr.as_ref(),
            &tree,
            &full_exprs,
            &chain_bms,
        )?;
        matched |= slice_hits;
    }

    running &= &matched;
    Ok(running)
}

fn eval_coupled_mixed_on_protein_slice<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    svc: &VaultService<S>,
    owned_scope: &RoaringBitmap,
    top_full_expr: Option<&FilterExpr>,
    tree: &CoupledMixedNode,
    full_exprs: &[FilterExpr],
    chain_bms: &[RoaringBitmap],
) -> anyhow::Result<RoaringBitmap> {
    let mut cand_seqs = project_chain_scope_to_service_seqs(ctx, svc, owned_scope);
    if cand_seqs.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    if let Some(top_expr) = top_full_expr {
        cand_seqs = eval_single_full_length_expr_on_svc(ctx, svc, top_expr, &cand_seqs)?;
        if cand_seqs.is_empty() {
            return Ok(RoaringBitmap::new());
        }
    }
    let mut seq_bms: Vec<RoaringBitmap> = Vec::with_capacity(full_exprs.len());
    for m_expr in full_exprs {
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
        match tree.partial_eval_for_seq(raw_sid, &seq_bms) {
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
                        && tree.eval_for_pair(raw_cid, raw_sid, chain_bms, &seq_bms)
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

fn eval_protein_scope_in_chain_space<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    inner: &FilterExpr,
    scope: &RoaringBitmap,
) -> anyhow::Result<RoaringBitmap> {
    // Fail closed upfront when `arch` appears inside `protein(...)` on a zero-.pdom catalog,
    // even if `scope` or `linked_scope` happens to be empty (`INV-P3D-CHAIN-EXPLAIN-AND-ARCH-5`).
    let _ = prepare_p3d_relational_arch_rewrite(ctx, inner)?;
    eval_protein_scope_expr(ctx, inner, scope)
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
    let p1d_meta = p3d.metadata();
    let mut out = MonotonicRunBitmap::new();
    let num_chains = u32::try_from(p3d.index_view().header().num_chains).unwrap_or(0);
    let mut check_chain = |raw_id: u32| {
        // Gate secondary-accession `_SPECIES` suffix fallback strictly to chains lacking an
        // authoritative NCBI `tax_id` (`tax_id == 0`, `INV-DSL-SYNTAX-STRICT-AND-EXPLAIN-9`).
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

    struct PeAuthorityFixture {
        _tmp: tempfile::TempDir,
        p3d: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
        sprot_svc: VaultService<LocalMmapStorage>,
        pfam_svc: VaultService<LocalMmapStorage>,
        uniref_svc: VaultService<LocalMmapStorage>,
    }

    fn build_pe_authority_p3d(
        dir: &std::path::Path,
        seq_c0: &str,
        seq_c1: &str,
        seq_c2: &str,
        seq_c3: &str,
    ) -> anyhow::Result<Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
        let p3d_path = dir.join("pe_authority.p3d");
        let mut pw = StructureVaultWriter::new();
        for spec in [
            FixtureChainSpec {
                acc: "AF-P00533-F1",
                sec: Some("DOMX_HUMAN"),
                seq_str: seq_c0,
                tax: Some(9606),
                src: StructureSource::AfdbSwissProt,
                qual_q: 92,
                cof: None,
            },
            FixtureChainSpec {
                acc: "1ISO_A",
                sec: Some("DOMX_HUMAN"),
                seq_str: seq_c1,
                tax: Some(9606),
                src: StructureSource::WwPdb,
                qual_q: 40,
                cof: None,
            },
            FixtureChainSpec {
                acc: "7ORP_A",
                sec: None,
                seq_str: seq_c2,
                tax: None,
                src: StructureSource::WwPdb,
                qual_q: 50,
                cof: None,
            },
            FixtureChainSpec {
                acc: "2DOM_A",
                sec: Some("ONLYDOM_HUMAN"),
                seq_str: seq_c3,
                tax: Some(9606),
                src: StructureSource::WwPdb,
                qual_q: 44,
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

    fn build_pe_authority_fixture() -> anyhow::Result<PeAuthorityFixture> {
        let tmp = tempfile::tempdir()?;
        let pvtax = build_synthetic_pvtax(tmp.path())?;
        let dom_a = "MACDEFGHIKLMNPQRSTVWYACDEFGHIK";
        let seq_c0 = format!("{dom_a}LMNPQRSTVWYACDEFGHIKLMNPQRSTVW");
        let seq_c1 = format!("{dom_a}GGGGGGGGGGSSSSSSSSSSTTTTTTTTTT");
        let seq_c2 = "MAAAAAAAAAANNNNNNNNNNCCCCCCCCCCDDDDDDDDDDEEEEEEEEEELLLLLLLLLL";
        let seq_c3 = format!("{dom_a}AAAAAAAAAAVVVVVVVVVVCCCCCCCCCC");
        let p3d = build_pe_authority_p3d(tmp.path(), &seq_c0, &seq_c1, seq_c2, &seq_c3)?;

        let sprot_sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n",
                "#=GS sp|P00533|EGFR_HUMAN DE Receptor kinase OS=Homo sapiens OX=9606 GN=EGFR PE=1 SV=2\n",
                "sp|P00533|EGFR_HUMAN {seq_c0}\n//\n",
            ),
            seq_c0 = seq_c0
        );
        let sprot_svc = build_test_vault_svc(
            tmp.path(),
            "sprot_pe.pvault",
            &sprot_sto,
            VaultEntityKind::FullLengthProtein,
            None,
            &pvtax,
            &p3d,
        )?;

        let uniref_sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n",
                "#=GS DOMX_HUMAN DE Unreviewed isoform OS=Homo sapiens OX=9606\n",
                "DOMX_HUMAN {seq_c1}\n//\n",
            ),
            seq_c1 = seq_c1
        );
        let uniref_svc = build_test_vault_svc(
            tmp.path(),
            "uniref_pe.pvault",
            &uniref_sto,
            VaultEntityKind::FullLengthProtein,
            None,
            &pvtax,
            &p3d,
        )?;

        let pfam_sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n#=GF ID Pkinase\n#=GF AC PF00069.1\n",
                "#=GS DOMX_HUMAN/1-30 DE Kinase domain TaxID=9606\n",
                "#=GS ONLYDOM_HUMAN/1-30 DE Domain-only kinase TaxID=9606\n",
                "DOMX_HUMAN/1-30 {dom_a}\n",
                "ONLYDOM_HUMAN/1-30 {dom_a}\n//\n",
            ),
            dom_a = dom_a
        );
        let pfam_svc = build_test_vault_svc(
            tmp.path(),
            "pfam_pe.pvault",
            &pfam_sto,
            VaultEntityKind::DomainSlice,
            Some(PfamTier::Seed),
            &pvtax,
            &p3d,
        )?;

        Ok(PeAuthorityFixture {
            _tmp: tmp,
            p3d,
            sprot_svc,
            pfam_svc,
            uniref_svc,
        })
    }

    fn build_test_vault_svc(
        dir: &std::path::Path,
        file_name: &str,
        sto: &str,
        kind: VaultEntityKind,
        tier_opt: Option<PfamTier>,
        pvtax: &Arc<TaxPvtaxView>,
        p3d: &Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    ) -> anyhow::Result<VaultService<LocalMmapStorage>> {
        let path = dir.join(file_name);
        let mut vw = VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(kind);
        vw.set_taxonomy_fallback(Arc::clone(pvtax));
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| {
            if let Some(tier) = tier_opt {
                let tiers = vec![tier as u8; c.members.len()];
                vw.add_cluster_with_tiers(c, &tiers)
            } else {
                vw.add_cluster(c)
            }
        })?;
        vw.finish(&path)?;
        Ok(VaultService::new(Arc::new(
            VaultReader::open(LocalMmapStorage::open(&path)?)?.with_taxonomy(Arc::clone(pvtax)),
        ))
        .with_structure_vault(Arc::clone(p3d)))
    }

    #[test]
    fn test_curated_pe_authority_masks_unannotated_pe0_including_mn_joins() -> anyhow::Result<()> {
        let fx = build_pe_authority_fixture()?;
        let p3d = &fx.p3d;
        let services = [&fx.sprot_svc, &fx.pfam_svc, &fx.uniref_svc];
        let eval = |q: &str| {
            eval_p3d_chain_filter_expr(p3d, &services, &FilterExpr::parse(q).unwrap()).unwrap()
        };
        let cid = |acc: &str| {
            p3d.companion_p1d()
                .metadata()
                .lookup_accession(acc)
                .expect(acc)
                .get()
        };
        let (c0, c1, c2, c3) = (
            cid("AF-P00533-F1"),
            cid("1ISO_A"),
            cid("7ORP_A"),
            cid("2DOM_A"),
        );

        // Top-level authoritative PE resolution (`INV-P3D-PE-AUTHORITY-5`):
        assert!(eval("pe = 0 AND pe >= 1").is_empty());
        assert_eq!(eval("pe = 0"), eval("NOT (pe >= 1)"));
        assert_eq!(eval("pe = 1").iter().collect::<Vec<_>>(), vec![c0]);
        let mut expected_pe0 = vec![c1, c2, c3];
        expected_pe0.sort_unstable();
        assert_eq!(eval("pe = 0").iter().collect::<Vec<_>>(), expected_pe0);

        // Inside `protein(...)` (`INV-P3D-PROTEIN-AUTHORITY-6`): `DomainSlice` never evaluates
        // full-length `pe = 0`, so `c3` (DomainSlice-only) is excluded from `protein(pe = 0)`
        // while `c1` (owned by unreviewed `uniref`) matches `protein(pe = 0)`.
        assert!(eval("protein(pe = 0) AND protein(pe >= 1)").is_empty());
        assert!(eval("protein(pe = 0 AND pe >= 1)").is_empty());
        assert_eq!(eval("protein(pe = 1)").iter().collect::<Vec<_>>(), vec![c0]);
        assert_eq!(eval("protein(pe = 0)").iter().collect::<Vec<_>>(), vec![c1]);
        let mut expected_not_pe_ge1 = vec![c1, c3];
        expected_not_pe_ge1.sort_unstable();
        assert_eq!(
            eval("protein(NOT (pe >= 1))").iter().collect::<Vec<_>>(),
            expected_not_pe_ge1
        );
        Ok(())
    }

    struct MultiVaultAuthorityFixture {
        _tmp: tempfile::TempDir,
        p3d: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
        sprot_svc: VaultService<LocalMmapStorage>,
        pfam_svc: VaultService<LocalMmapStorage>,
        uniref_svc: VaultService<LocalMmapStorage>,
        u_p3d: RoaringBitmap,
        c_shared: u32,
        c_uniref_only: u32,
        c_dom_only: u32,
        c_orphan: u32,
        c_chim: u32,
        c_n1: u32,
        c_n2: u32,
        c_sp_tax: u32,
        c_sp_notax: u32,
    }

    #[derive(Copy, Clone)]
    struct AuthoritySeqs<'a> {
        shared: &'a str,
        uniref: &'a str,
        dom_only: &'a str,
        orphan: &'a str,
        chim_core: &'a str,
        multi: &'a str,
    }

    fn build_authority_p3d(
        dir: &std::path::Path,
        s: AuthoritySeqs<'_>,
    ) -> anyhow::Result<Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
        let p3d_path = dir.join("authority.p3d");
        let mut pw = StructureVaultWriter::new();
        for spec in [
            FixtureChainSpec {
                acc: "AF-P10001-F1",
                sec: Some("KIN1_HUMAN"),
                seq_str: s.shared,
                tax: Some(9606),
                src: StructureSource::AfdbSwissProt,
                qual_q: 94,
                cof: None,
            },
            FixtureChainSpec {
                acc: "AF-Q20002-F1",
                sec: Some("UNR2_HUMAN"),
                seq_str: s.uniref,
                tax: Some(9606),
                src: StructureSource::AfdbProteome,
                qual_q: 85,
                cof: None,
            },
            FixtureChainSpec {
                acc: "AF-D30003-F1",
                sec: Some("DOM3_HUMAN"),
                seq_str: s.dom_only,
                tax: Some(9606),
                src: StructureSource::AfdbProteome,
                qual_q: 80,
                cof: None,
            },
            FixtureChainSpec {
                acc: "7ORP_Z",
                sec: None,
                seq_str: s.orphan,
                tax: None,
                src: StructureSource::WwPdb,
                qual_q: 40,
                cof: None,
            },
            FixtureChainSpec {
                acc: "1CHM_A",
                sec: Some("P40004"),
                seq_str: s.chim_core,
                tax: Some(9606),
                src: StructureSource::WwPdb,
                qual_q: 35,
                cof: None,
            },
            FixtureChainSpec {
                acc: "AF-P50005-F1",
                sec: Some("MULT_HUMAN"),
                seq_str: s.multi,
                tax: Some(9606),
                src: StructureSource::AfdbSwissProt,
                qual_q: 95,
                cof: None,
            },
            FixtureChainSpec {
                acc: "1MN2_A",
                sec: Some("P50005"),
                seq_str: s.multi,
                tax: Some(9606),
                src: StructureSource::WwPdb,
                qual_q: 38,
                cof: None,
            },
            FixtureChainSpec {
                acc: "1TAX_A",
                sec: Some("FOO_ECOLI"),
                seq_str: s.orphan,
                tax: Some(9606),
                src: StructureSource::WwPdb,
                qual_q: 42,
                cof: None,
            },
            FixtureChainSpec {
                acc: "1NTX_A",
                sec: Some("BAR_ECOLI"),
                seq_str: s.orphan,
                tax: None,
                src: StructureSource::WwPdb,
                qual_q: 42,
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

    fn build_authority_vaults(
        dir: &std::path::Path,
        s: AuthoritySeqs<'_>,
        pvtax: &Arc<TaxPvtaxView>,
        p3d: &Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    ) -> anyhow::Result<(
        VaultService<LocalMmapStorage>,
        VaultService<LocalMmapStorage>,
        VaultService<LocalMmapStorage>,
    )> {
        let seq_chim_a = format!("MIIIIIVVVV{}", s.chim_core); // len 50 (40/50 = 80% cov)
        let seq_chim_b = format!("MDDDDDDEEEEEEKKKKKKRRR{}", s.chim_core); // len 62 (40/62 = 65% cov)
        let sprot_sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n",
                "#=GS sp|P10001|KIN1_HUMAN DE Curated kinase OS=Homo sapiens OX=9606 GN=KIN1 PE=1 SV=1\n",
                "sp|P10001|KIN1_HUMAN {seq_shared}\n//\n",
                "# STOCKHOLM 1.0\n",
                "#=GS sp|P40004|CHMA_HUMAN DE Alpha chimeric subunit OS=Homo sapiens OX=9606 GN=CHMA PE=1 SV=1\n",
                "sp|P40004|CHMA_HUMAN {seq_chim_a}\n//\n",
                "# STOCKHOLM 1.0\n",
                "#=GS sp|P40004|CHMB_HUMAN DE Beta chimeric subunit OS=Homo sapiens OX=9606 GN=CHMB PE=2 SV=1\n",
                "sp|P40004|CHMB_HUMAN {seq_chim_b}\n//\n",
                "# STOCKHOLM 1.0\n",
                "#=GS sp|P50005|MULT_HUMAN DE Multi-chain kinase OS=Homo sapiens OX=9606 GN=MULT PE=1 SV=1\n",
                "sp|P50005|MULT_HUMAN {seq_multi}\n//\n",
            ),
            seq_shared = s.shared,
            seq_chim_a = seq_chim_a,
            seq_chim_b = seq_chim_b,
            seq_multi = s.multi,
        );
        let sprot_svc = build_test_vault_svc(
            dir,
            "sprot_auth.pvault",
            &sprot_sto,
            VaultEntityKind::FullLengthProtein,
            None,
            pvtax,
            p3d,
        )?;
        let uniref_sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n",
                "#=GS UniRef100_P10001 DE Unreviewed copy OS=Homo sapiens OX=9606\n",
                "UniRef100_P10001 {seq_shared}\n//\n",
                "# STOCKHOLM 1.0\n",
                "#=GS UniRef100_Q20002 DE Unreviewed protein OS=Homo sapiens OX=9606\n",
                "UniRef100_Q20002 {seq_uniref}\n//\n",
            ),
            seq_shared = s.shared,
            seq_uniref = s.uniref,
        );
        let uniref_svc = build_test_vault_svc(
            dir,
            "uniref_auth.pvault",
            &uniref_sto,
            VaultEntityKind::FullLengthProtein,
            None,
            pvtax,
            p3d,
        )?;
        let pfam_sto = format!(
            concat!(
                "# STOCKHOLM 1.0\n#=GF ID Pkinase\n#=GF AC PF00069.1\n",
                "#=GS P10001_HUMAN/21-50 DE Kinase dom TaxID=9606\n",
                "#=GS D30003_HUMAN/1-30 DE Dom-only kinase TaxID=9606\n",
                "#=GS P40004_HUMAN/1-30 DE Chimeric kinase TaxID=9606\n",
                "#=GS MULT_HUMAN/1-30 DE Multi-chain AFDB-only domain TaxID=9606\n",
                "P10001_HUMAN/21-50 {d_shared}\n",
                "D30003_HUMAN/1-30 {d_dom}\n",
                "P40004_HUMAN/1-30 {chim_core}\n",
                "MULT_HUMAN/1-30 {d_multi}\n//\n",
                "# STOCKHOLM 1.0\n#=GF ID Pkinase_Tyr\n#=GF AC PF07714.1\n",
                "#=GS Q20002_HUMAN/1-30 DE Tyr kinase TaxID=9606\n",
                "#=GS P40004_HUMAN/1-30 DE Chimeric tyr TaxID=9606\n",
                "Q20002_HUMAN/1-30 {d_uniref}\n",
                "P40004_HUMAN/1-30 {chim_core}\n//\n",
            ),
            d_shared = &s.shared[20..50],
            d_dom = &s.dom_only[0..30],
            chim_core = &s.chim_core[0..30],
            d_multi = &s.multi[0..30],
            d_uniref = &s.uniref[0..30],
        );
        let pfam_svc = build_test_vault_svc(
            dir,
            "pfam_auth.pvault",
            &pfam_sto,
            VaultEntityKind::DomainSlice,
            Some(PfamTier::Rp15),
            pvtax,
            p3d,
        )?;
        Ok((sprot_svc, pfam_svc, uniref_svc))
    }

    fn build_multi_vault_authority_fixture() -> anyhow::Result<MultiVaultAuthorityFixture> {
        let tmp = tempfile::tempdir()?;
        let pvtax = build_synthetic_pvtax(tmp.path())?;
        let seqs = AuthoritySeqs {
            shared: "MKTIILSYIFCLVFADDDDDDDDDDEEEEEEEEEEKKKKKKKKKKRRRRRRRRRRHHHHH",
            uniref: "MDDDDDDDDDDEEEEEEEEEEKKKKKKKKKKRRRRRRRRRRHHHHHHHHHHGGGGGGGGG",
            dom_only: "MSSSSSSSSSSTTTTTTTTTTAAAAAAAAAAVVVVVVVVVVLLLLLLLLLLIIIIIIIII",
            orphan: "MPPPPPPPPPPGGGGGGGGGGSSSSSSSSSSTTTTTTTTTTAAAAAAAAAAVVVVVVVVV",
            chim_core: "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
            multi: "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDE",
        };
        let p3d = build_authority_p3d(tmp.path(), seqs)?;
        let (sprot_svc, pfam_svc, uniref_svc) =
            build_authority_vaults(tmp.path(), seqs, &pvtax, &p3d)?;

        let cid = |acc: &str| {
            p3d.companion_p1d()
                .metadata()
                .lookup_accession(acc)
                .expect(acc)
                .get()
        };
        let mut u_p3d = RoaringBitmap::new();
        u_p3d.insert_range(0..9);
        Ok(MultiVaultAuthorityFixture {
            _tmp: tmp,
            c_shared: cid("AF-P10001-F1"),
            c_uniref_only: cid("AF-Q20002-F1"),
            c_dom_only: cid("AF-D30003-F1"),
            c_orphan: cid("7ORP_Z"),
            c_chim: cid("1CHM_A"),
            c_n1: cid("AF-P50005-F1"),
            c_n2: cid("1MN2_A"),
            c_sp_tax: cid("1TAX_A"),
            c_sp_notax: cid("1NTX_A"),
            p3d,
            sprot_svc,
            pfam_svc,
            uniref_svc,
            u_p3d,
        })
    }

    #[test]
    fn test_protein_scope_vault_authority_shadowing_and_domain_orthogonality() -> anyhow::Result<()>
    {
        let fx = build_multi_vault_authority_fixture()?;
        // Deliberately pass `uniref` and `pfam` BEFORE `sprot` to verify deterministic authority ordering.
        let services = [&fx.uniref_svc, &fx.pfam_svc, &fx.sprot_svc];
        let eval = |q: &str| {
            eval_p3d_chain_filter_expr(&fx.p3d, &services, &FilterExpr::parse(q).unwrap()).unwrap()
        };

        // 1. `sprot` shadows `uniref30` and `pfam_a` never leaks unreviewed/slice attributes:
        assert!(eval("protein(reviewed = true) AND protein(reviewed = false)").is_empty());
        assert!(
            eval("protein(has_signal_peptide = true) AND protein(has_signal_peptide = false)")
                .is_empty()
        );
        assert!(
            eval("protein(has_intact_n_term = true) AND protein(has_intact_n_term = false)")
                .is_empty()
        );
        assert!(eval("protein(reviewed = true)").contains(fx.c_shared));
        assert!(!eval("protein(reviewed = false)").contains(fx.c_shared));
        assert!(eval("protein(reviewed = false)").contains(fx.c_uniref_only));
        assert!(!eval("protein(reviewed = false)").contains(fx.c_dom_only));

        // `protein(reviewed = false)` agrees with top-level `reviewed = false` on FullLength-owned chains
        let full_owned = eval("protein(len >= 0)");
        assert_eq!(
            eval("protein(reviewed = false)"),
            &eval("reviewed = false") & &full_owned
        );

        // 2. Orthogonal `DomainSlice` layer composes with `FullLengthProtein` under AND / NOT:
        let rev_and_kinase = eval("protein(reviewed = true AND arch = 'PF00069')");
        assert!(rev_and_kinase.contains(fx.c_shared));
        assert!(rev_and_kinase.contains(fx.c_chim));
        assert!(rev_and_kinase.contains(fx.c_n1));
        assert!(!rev_and_kinase.contains(fx.c_n2));
        assert!(!rev_and_kinase.contains(fx.c_dom_only));

        assert_eq!(
            eval("protein(len >= 50 AND NOT (arch = 'PF00069'))"),
            eval("protein(len >= 50 AND arch != 'PF00069')")
        );
        assert!(eval("protein(len >= 50 AND arch != 'PF00069')").contains(fx.c_uniref_only));
        assert!(eval("protein(len >= 50 AND arch != 'PF00069')").contains(fx.c_n2));
        assert!(!eval("protein(len >= 50 AND arch != 'PF00069')").contains(fx.c_shared));

        // 3. `species` secondary-accession `tax_id == 0` gate (`INV-SPECIES-MNEMONIC-UNIFIED-8`):
        let ecoli_chains = eval("species = 'ECOLI'");
        assert!(
            !ecoli_chains.contains(fx.c_sp_tax),
            "Chain with tax_id=9606 must NOT match stale _ECOLI secondary accession"
        );
        assert!(
            ecoli_chains.contains(fx.c_sp_notax),
            "Chain with tax_id=0 must still match _ECOLI secondary accession"
        );
        Ok(())
    }

    #[test]
    fn test_protein_scope_chimeric_multichain_abs_and_optimizer_invariance() -> anyhow::Result<()> {
        let fx = build_multi_vault_authority_fixture()?;
        let services = [&fx.sprot_svc, &fx.pfam_svc, &fx.uniref_svc];
        let opt_cfg = crate::dsl::OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized);
        let eval_checked = |q: &str| -> RoaringBitmap {
            let expr = FilterExpr::parse(q).unwrap();
            let unopt = eval_p3d_chain_filter_expr(&fx.p3d, &services, &expr).unwrap();
            let opt = crate::dsl::optimize_filter_expr_with_config(&expr, opt_cfg).expr;
            let after = eval_p3d_chain_filter_expr(&fx.p3d, &services, &opt).unwrap();
            assert_eq!(
                unopt, after,
                "optimizer invariance failed for `{q}` -> {opt:?}"
            );
            unopt
        };

        // 1. Chimeric M:1 row-coupling & native positive `pe`:
        assert!(eval_checked("protein(pe = 1 AND len = 62)").is_empty());
        assert!(eval_checked("protein(pe = 2 AND len = 62)").contains(fx.c_chim));
        assert!(eval_checked("protein(pe = 1 OR arch = 'PF00069')").contains(fx.c_dom_only));

        // 2. Chimeric double-negation & nested Mixed And-of-Or invariance:
        for q in [
            "protein(len = 50 AND NOT (NOT (len = 62)))",
            "protein(len = 50 AND (NOT (NOT (len = 62)) OR len = 999))",
            "protein(NOT (NOT (len = 50) OR NOT (len = 62)))",
            "protein(len = 50 AND ((len = 62 AND arch = 'PF00069') OR gravy < -5.0))",
            "protein(len = 50 AND (len = 62 AND arch = 'PF00069'))",
            "protein(description ~= 'Alpha' AND description !~= 'Beta')",
            "protein(len NOT BETWEEN 0 AND 65535)",
            "protein(gravy NOT BETWEEN -5.0 AND 5.0)",
            "protein(tm_helices NOT BETWEEN 0 AND 255)",
            "protein(family_id NOT BETWEEN 0 AND 4294967294)",
            "protein(family_id = 0 AND family_id = 1)",
            "protein(gravy >= -5.0)",
            "protein(tm_helices >= 0)",
            "protein(longest_idr >= 0)",
            "protein(chain(ALL))",
            "protein(clusters_of(ALL))",
            "protein(clusters_of(arch = 'PF00069'))",
        ] {
            let _ = eval_checked(q);
        }
        assert!(eval_checked("protein(len = 50 AND NOT (NOT (len = 62)))").contains(fx.c_chim));
        assert!(eval_checked("protein(len NOT BETWEEN 0 AND 65535)").contains(fx.c_dom_only));
        assert!(eval_checked("protein(family_id = 0 AND family_id = 1)").contains(fx.c_chim));
        assert_eq!(
            eval_checked("protein(chain(ALL))"),
            eval_checked("protein(has_3d = true)")
        );

        // 3. Multi-chain 1:N zero-smearing & scope invariance (`s_multi -> {c_n1, c_n2}`):
        let mc_q = "protein(len = 65 AND (arch = 'PF00069' OR gravy > 10.0))";
        let mc_full = eval_checked(mc_q);
        assert!(mc_full.contains(fx.c_n1));
        assert!(
            !mc_full.contains(fx.c_n2),
            "1:N chain c_n2 (lacking PF00069) must NOT be smeared from c_n1"
        );
        let mut scope_n2 = RoaringBitmap::new();
        scope_n2.insert(fx.c_n2);
        let mc_narrow = eval_p3d_chain_filter_expr_with_precision(
            &fx.p3d,
            &services,
            &FilterExpr::parse(&format!("accession = '1MN2_A' AND ({mc_q})"))?,
            FilterFloatPrecision::Quantized,
        )?;
        assert_eq!(&mc_full & &scope_n2, mc_narrow);

        // 4. Positive `ABS(...)` parity & `FilterScope::Protein` tautology on DomainSlice-only + chimeric:
        assert_eq!(
            eval_checked("protein(ABS(len - 50) > 20)"),
            eval_checked("protein(ABS(len - 50) >= 21)")
        );
        assert_eq!(
            eval_checked("protein(ABS(gravy) >= 0)"),
            eval_checked("protein(ABS(gravy) > 0 OR ABS(gravy) = 0)")
        );
        assert_eq!(
            eval_checked("protein(ABS(len) >= 0)"),
            eval_checked("protein(len >= 0)")
        );
        assert!(!eval_checked("protein(ABS(gravy) >= 0)").contains(fx.c_dom_only));
        assert!(
            !eval_checked("protein(NOT (len = 40) AND NOT (arch = 'PF00069'))")
                .contains(fx.c_orphan)
        );
        Ok(())
    }

    #[test]
    fn test_protein_scope_universe_mask_preserves_secondary_joined_seq() -> anyhow::Result<()> {
        let fx = build_multi_vault_authority_fixture()?;
        // Mask out the first chimeric sequence `sp|P40004|CHMA_HUMAN` (len=50), keeping
        // `sp|P40004|CHMB_HUMAN` (len=62) active!
        let excluded_sid = fx
            .sprot_svc
            .reader()
            .metadata()
            .lookup_accession("sp|P40004|CHMA_HUMAN")
            .expect("P40004 CHMA")
            .get();
        let mut masked_sprot = fx.sprot_svc.clone();
        let mut mask = RoaringBitmap::new();
        for sid in 0..fx.sprot_svc.reader().metadata().num_seqs() {
            if sid != excluded_sid {
                mask.insert(sid);
            }
        }
        masked_sprot.universe_mask_len = Some(mask.len());
        masked_sprot.universe_mask = Some(Arc::new(mask));

        let services = [&masked_sprot, &fx.pfam_svc, &fx.uniref_svc];
        let eval = |q: &str| {
            eval_p3d_chain_filter_expr(&fx.p3d, &services, &FilterExpr::parse(q).unwrap()).unwrap()
        };
        // `c_chim` must remain in `linked_scope` and `protein_owned_slices` via its unmasked row (len = 62, pe = 2).
        assert!(eval("protein(ALL)").contains(fx.c_chim));
        assert!(eval("protein(len = 62)").contains(fx.c_chim));
        assert!(!eval("protein(len = 50)").contains(fx.c_chim));
        Ok(())
    }

    #[test]
    fn proptest_protein_scope_multivault_boolean_and_optimizer_laws() -> anyhow::Result<()> {
        const LEAF_POOL: &[&str] = &[
            "reviewed = true",
            "reviewed = false",
            "pe = 1",
            "pe != 1",
            "len = 50",
            "len = 62",
            "len = 65",
            "len != 60",
            "gravy >= -5.0",
            "arch = 'PF00069'",
            "arch != 'PF00069'",
            "tier = 'rp15'",
            "description ~= 'Alpha'",
            "description !~= 'Beta'",
            "gene NOT IN ('KIN1', 'CHMA')",
            "has_3d = true",
            "chain(plddt >= 90)",
        ];
        let fx = build_multi_vault_authority_fixture()?;
        let services = [&fx.sprot_svc, &fx.pfam_svc, &fx.uniref_svc];
        let opt_cfg = crate::dsl::OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized);
        let non_chim = {
            let mut bm = fx.u_p3d.clone();
            bm.remove(fx.c_chim);
            bm
        };

        let strat = proptest::sample::select(LEAF_POOL)
            .prop_map(str::to_owned)
            .prop_recursive(2, 6, 2, |inner| {
                prop_oneof![
                    1 => inner.clone().prop_map(|e| format!("NOT ({e})")),
                    2 => (inner.clone(), inner.clone()).prop_map(|(a, b)| format!("({a} AND {b})")),
                    2 => (inner.clone(), inner).prop_map(|(a, b)| format!("({a} OR {b})")),
                ]
            });

        let mut runner =
            proptest::test_runner::TestRunner::new(proptest::test_runner::Config::with_cases(48));
        runner
            .run(&(strat.clone(), strat), |(a, b)| {
                let eval_p = |inner: &str| {
                    let e = FilterExpr::parse(&format!("protein({inner})")).unwrap();
                    let unopt = eval_p3d_chain_filter_expr(&fx.p3d, &services, &e).unwrap();
                    let opt = crate::dsl::optimize_filter_expr_with_config(&e, opt_cfg).expr;
                    let after = eval_p3d_chain_filter_expr(&fx.p3d, &services, &opt).unwrap();
                    prop_assert_eq!(
                        &unopt,
                        &after,
                        "opt mismatch for protein({}): {:?}",
                        inner,
                        opt
                    );
                    Ok(unopt)
                };
                let linked = eval_p("ALL")?;
                let pa = eval_p(&a)?;
                let pb = eval_p(&b)?;
                prop_assert!(pa.is_subset(&linked));
                prop_assert!(pb.is_subset(&linked));
                prop_assert!(!pa.contains(fx.c_orphan));

                // Inner disjunctive De Morgan holds unconditionally across ALL chains:
                let lhs_or = eval_p(&format!("NOT (({a}) OR ({b}))"))?;
                let rhs_or = eval_p(&format!("(NOT ({a})) AND (NOT ({b}))"))?;
                prop_assert_eq!(lhs_or, rhs_or);

                // Inner conjunctive negation: `NOT A OR NOT B ⊆ NOT (A AND B)` unconditionally,
                // and exact equality on non-chimeric chains:
                let not_and = eval_p(&format!("NOT (({a}) AND ({b}))"))?;
                let or_not = eval_p(&format!("(NOT ({a})) OR (NOT ({b}))"))?;
                prop_assert!(or_not.is_subset(&not_and));
                prop_assert_eq!(&or_not & &non_chim, &not_and & &non_chim);
                Ok(())
            })
            .expect("multi-vault protein(...) proptest");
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
