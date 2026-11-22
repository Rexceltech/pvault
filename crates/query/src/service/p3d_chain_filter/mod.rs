//! Exhaustive 67-Field Chain-Space (`U_p3d`) `WHERE` Evaluator for `State3Di` Structural Search
//! and `FROM structures` (`pvault_query::service::p3d_chain_filter`, `INV-3DI-CHAIN-FILTER-PARITY-1`,
//! `INV-P3D-PE-AUTHORITY-5`, `INV-P3D-PROTEIN-AUTHORITY-6`).
//!
//! Evaluates any un-inverted [`FilterExpr`] directly over the `.p3d` chain universe
//! $U_{\text{p3d}} = [0 .. \text{num\_chains})$, guaranteeing exact Boolean algebra and De Morgan
//! totality (`eval(P) & eval(!P) == \emptyset` and `eval(P) | eval(!P) == U_p3d`) across all 40
//! [`FieldPredicate`] variants (all 67 canonical `WHERE` fields).

mod chain_eval;
mod projection;
mod protein_scope;

#[cfg(test)]
mod tests;

pub use projection::{
    collect_primary_and_domain_seq_ids_for_chain, collect_service_seq_ids_for_chains,
    project_service_seq_bitmap_to_chains, resolve_joined_accession_for_chain,
};

use crate::dsl::{FieldPredicate, FilterExpr, FilterFloatPrecision};
use crate::service::VaultService;
use crate::service::discovery::federated_filter::{
    RewritePolarity, expr_contains_domain_arch, rewrite_expr_for_unannotated_domain_arch,
    vault_supports_domain_arch,
};
use pvault_core::types::{ProteinExistenceLevel, VaultEntityKind};
use pvault_storage::backend::{LocalMmapStorage, VaultStorage};
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::taxonomy::TaxPvtaxView;
use roaring::RoaringBitmap;
use std::sync::{Arc, OnceLock};

/// Authority-ordered, pairwise-disjoint `FullLengthProtein` ownership slices over `.p3d` chains
/// (`INV-P3D-PROTEIN-AUTHORITY-6`).
pub(super) struct ProteinOwnership<'a, S: VaultStorage> {
    pub(super) slices: Vec<(&'a VaultService<S>, RoaringBitmap)>,
    pub(super) full_length_scope: RoaringBitmap,
}

impl<'a, S: VaultStorage> ProteinOwnership<'a, S> {
    fn compute(
        protein_services: &[&'a VaultService<S>],
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        u_p3d: &RoaringBitmap,
        scope: &RoaringBitmap,
    ) -> Self {
        let mut slices = Vec::with_capacity(protein_services.len());
        let mut full_length_scope = RoaringBitmap::new();
        if scope.is_empty() || protein_services.is_empty() {
            return Self {
                slices,
                full_length_scope,
            };
        }
        let mut remaining = scope.clone();
        for &svc in protein_services {
            if remaining.is_empty() {
                break;
            }
            let owned = projection::linked_chains_for_service(p3d, u_p3d, svc, &remaining);
            if !owned.is_empty() {
                remaining -= &owned;
                full_length_scope |= &owned;
                slices.push((svc, owned));
            }
        }
        Self {
            slices,
            full_length_scope,
        }
    }
}

/// Borrowed global `OnceLock` ownership cache or scope-local ownership for narrow `protein(...)`
/// subqueries.
pub(super) enum ProteinOwnershipRef<'b, 'a, S: VaultStorage> {
    Borrowed(&'b ProteinOwnership<'a, S>),
    Owned(ProteinOwnership<'a, S>),
}

impl<'a, S: VaultStorage> ProteinOwnershipRef<'_, 'a, S> {
    #[inline]
    pub(super) fn as_ownership(&self) -> &ProteinOwnership<'a, S> {
        match self {
            Self::Borrowed(r) => r,
            Self::Owned(o) => o,
        }
    }
}

/// Cohesive, `Sync`-safe topology of attached relational vaults partitioned once per query into
/// authority-ordered `FullLengthProtein` services and orthogonal `DomainSlice` services
/// (`INV-P3D-PROTEIN-AUTHORITY-6`).
pub(super) struct JoinedVaultTopology<'a, S: VaultStorage> {
    relational_services: Vec<&'a VaultService<S>>,
    /// Non-coindexed `FullLengthProtein` vaults stably sorted in descending curation authority
    /// (`(has_reviewed, has_curated_sp, has_curated_pe)`).
    protein_services: Vec<&'a VaultService<S>>,
    /// Non-coindexed `DomainSlice` vaults serving strictly as the orthogonal domain annotation layer.
    domain_services: Vec<&'a VaultService<S>>,
    fallback_pvtax: Option<&'a TaxPvtaxView>,
    /// Thread-safe (`Sync`) lazy cache for global `U_p3d` `FullLengthProtein` ownership.
    global_protein_ownership: OnceLock<ProteinOwnership<'a, S>>,
}

impl<'a, S: VaultStorage> JoinedVaultTopology<'a, S> {
    pub(super) fn from_services(services: &[&'a VaultService<S>]) -> Self {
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
        Self {
            relational_services,
            protein_services,
            domain_services,
            fallback_pvtax,
            global_protein_ownership: OnceLock::new(),
        }
    }

    #[inline]
    pub(super) fn relational_services(&self) -> &[&'a VaultService<S>] {
        &self.relational_services
    }

    #[inline]
    pub(super) fn protein_services(&self) -> &[&'a VaultService<S>] {
        &self.protein_services
    }

    #[inline]
    pub(super) fn domain_services(&self) -> &[&'a VaultService<S>] {
        &self.domain_services
    }

    #[inline]
    pub(super) const fn fallback_pvtax(&self) -> Option<&'a TaxPvtaxView> {
        self.fallback_pvtax
    }

    /// Resolves authority-ordered `FullLengthProtein` ownership slices for `entry_scope`:
    /// reuses the global `OnceLock` cache when already warm or when `entry_scope` covers at least
    /// `25%` of `u_p3d`, and computes scope-local ownership once on narrow scopes so selective
    /// `WHERE accession = '...' AND protein(...)` queries never scan all `.p3d` chains.
    ///
    /// Callers MUST clip both `sub_scope = entry_scope & &ownership.full_length_scope` and every
    /// iterated slice `slice_owned & sub_scope` before projecting to `.pvault` `SeqId`s.
    pub(super) fn resolve_protein_ownership<'b>(
        &'b self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        u_p3d: &RoaringBitmap,
        entry_scope: &RoaringBitmap,
    ) -> ProteinOwnershipRef<'b, 'a, S> {
        if let Some(cached) = self.global_protein_ownership.get() {
            return ProteinOwnershipRef::Borrowed(cached);
        }
        if entry_scope.len().saturating_mul(4) >= u_p3d.len() {
            let cached = self.global_protein_ownership.get_or_init(|| {
                ProteinOwnership::compute(&self.protein_services, p3d, u_p3d, u_p3d)
            });
            return ProteinOwnershipRef::Borrowed(cached);
        }
        ProteinOwnershipRef::Owned(ProteinOwnership::compute(
            &self.protein_services,
            p3d,
            u_p3d,
            entry_scope,
        ))
    }
}

pub(super) struct P3dChainEvalCtx<'a, S: VaultStorage> {
    pub(super) p3d: &'a Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    pub(super) coindexed_svc: VaultService<LocalMmapStorage>,
    pub(super) topology: JoinedVaultTopology<'a, S>,
    pub(super) u_p3d: RoaringBitmap,
    pub(super) float_precision: FilterFloatPrecision,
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
    let topology = JoinedVaultTopology::from_services(services);
    if expr_contains_domain_arch(expr)
        && !topology
            .relational_services()
            .iter()
            .any(|svc| vault_supports_domain_arch(svc))
    {
        anyhow::bail!(
            "Cannot evaluate domain architecture filter on FROM structures: none of the attached vaults have a companion .pdom domain sidecar or Pfam family index."
        );
    }
    let opt_plan = crate::dsl::optimize_filter_expr_with_config(
        expr,
        crate::dsl::OptimizerConfig::for_p3d_chain(float_precision),
    );
    eval_p3d_chain_filter_expr_inner(p3d, topology, &opt_plan.expr, float_precision)
}

/// Test-only unoptimized evaluator bypassing [`crate::dsl::optimize_filter_expr_with_config`] so
/// `FROM structures` / `protein(...)` metamorphic property tests directly verify
/// `eval_unoptimized(e) == eval_optimized(e)` (`INV-OPT-SEMANTIC-EQUIVALENCE`).
#[cfg(test)]
pub(crate) fn eval_p3d_chain_filter_expr_unoptimized<S: VaultStorage>(
    p3d: &Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    services: &[&VaultService<S>],
    expr: &FilterExpr,
) -> anyhow::Result<RoaringBitmap> {
    let topology = JoinedVaultTopology::from_services(services);
    eval_p3d_chain_filter_expr_inner(p3d, topology, expr, FilterFloatPrecision::Quantized)
}

fn eval_p3d_chain_filter_expr_inner<'a, S: VaultStorage>(
    p3d: &'a Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    topology: JoinedVaultTopology<'a, S>,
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
    let ctx = P3dChainEvalCtx {
        p3d,
        coindexed_svc,
        topology,
        u_p3d,
        float_precision,
    };
    let scope = ctx.u_p3d.clone();
    chain_eval::eval_chain_expr(&ctx, expr, &scope)
}

pub(super) fn child_eval_order_key(expr: &FilterExpr) -> (bool, u8) {
    let has_constellation = expr_contains_constellation(expr);
    (has_constellation, expr.max_cost_tier() as u8)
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

pub(super) fn expr_contains_clade(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::All
        | FilterExpr::Empty
        | FilterExpr::Abs(_)
        | FilterExpr::Handle(_)
        | FilterExpr::Bitmap(_) => false,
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

pub(super) fn prepare_p3d_relational_arch_rewrite<S: VaultStorage>(
    ctx: &P3dChainEvalCtx<'_, S>,
    expr: &FilterExpr,
) -> anyhow::Result<Option<FilterExpr>> {
    if !expr_contains_domain_arch(expr) {
        return Ok(None);
    }
    let any_supports = ctx
        .topology
        .relational_services()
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
pub(super) fn select_relational_expr_for_svc<'a, S: VaultStorage>(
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
