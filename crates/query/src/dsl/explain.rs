//! `EXPLAIN` Query Plan Introspection (`pvault_query::dsl::explain`).
//!
//! Enforces:
//! - `INV-EXPLAIN-ZERO-SCAN`: $O(|\text{AST}|) + O(1)$ `ColumnCdf256` lookup; zero bitmap or arena scans.
//! - `INV-EXPLAIN-ZERO-HOTPATH-OVERHEAD`: Never constructed during normal `filter_metadata` execution.
//! - `INV-EXPLAIN-SINGLE-SOURCE`: Reuses `optimize_filter_expr`, `FusedAndPlan`, `choose_p3d_pass_schedule`,
//!   and `SortDomainBounds::for_expr` directly.
//! - `INV-EXPLAIN-MCP-4096`: Deterministic `< 4,096 B` JSON compaction helper for MCP (`INV-5.1`).

use std::fmt::Write as _;

use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use serde::{Deserialize, Serialize};

use super::ast::{
    BoolPredicate, BoundKind, ConformationFilter, FieldPredicate, FilterExpr, FilterFloatPrecision,
    FilterPageRequest, FilterSortOrder, MAX_SORT_WINDOW, MetadataFilterSpec, NumericPredicate,
    PositiveCompOp, PositiveNumericPredicate, PredicatePolarity, QueryExplainTargetMode,
    RangeBound, StringMatchPredicate,
};
use super::eval::fused::P3dPassSchedule;
use super::eval::fused::plan::{
    CentroidRoleFilter, ClusterBoundsStatus, FusedAndPlan, OverflowPredKind, Tier0IndexAdvisor,
    Tier0SubCost, collect_and_conjuncts, estimate_tier0_expr_cardinality, is_complement_tier0_expr,
};
use super::eval::p3d_bridge::P3dPredicateSplit;
use super::eval::sort::{SortDomainBounds, biophys_column_for_sort};
use super::eval::{
    DslEval, DslVaultEnv, EvalContext, SelectivityContext,
    est_branch_selectivity_permille_with_ctx, or_branch_sort_key_with_ctx,
    or_eval_order_for_branches,
};
use super::optimizer::{OptimizerConfig, optimize_filter_expr_with_config};

/// Closed top-level execution strategy selected for a `WHERE` expression (`Option<T>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ExplainTopLevelStrategy {
    Empty = 1,
    AllUniverse = 2,
    CentroidSubset = 3,
    SinglePredicate = 4,
    FusedAndPipeline = 5,
    OrDisjunction = 6,
    Negation = 7,
    ClustersOf = 8,
    P3dJoinIndexFastPath = 9,
    P3dChainUniverse = 10,
    FederatedHeterogeneous = 11,
}

const _: () = assert!(core::mem::size_of::<Option<ExplainTopLevelStrategy>>() == 1);

/// Cross-vault `.p3d` schedule selected by `FusedAndPlan` (`Option<T>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ExplainP3dSchedule {
    None = 1,
    StandardPass3B = 2,
    HoistBeforePass12 = 3,
    SeedAccInPass0ThenDefer = 4,
}

const _: () = assert!(core::mem::size_of::<Option<ExplainP3dSchedule>>() == 1);

/// Cluster member role filter (`Option<T>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ExplainRoleFilter {
    CentroidOnly = 1,
    DeltaMemberOnly = 2,
    Contradictory = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ExplainRoleFilter>>() == 1);

/// Pre-fused cluster bounds classification (`Option<T>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ExplainClusterBoundsStatus {
    ExactOnly = 1,
    HasResidualPreds = 2,
    Contradictory = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ExplainClusterBoundsStatus>>() == 1);

/// Tier-0 sub-cost classification (`Option<T>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ExplainTier0SubCost {
    PrecomputedBitmapOrId = 1,
    SingleKeyDictLookup = 2,
    BoundedRangeUnion = 3,
    DictionaryLinearScan = 4,
    AccessionArenaScan = 5,
    HeaderPageColdScan = 6,
}

const _: () = assert!(core::mem::size_of::<Option<ExplainTier0SubCost>>() == 1);

impl From<Tier0SubCost> for ExplainTier0SubCost {
    #[inline]
    fn from(cost: Tier0SubCost) -> Self {
        match cost {
            Tier0SubCost::PrecomputedBitmapOrId => Self::PrecomputedBitmapOrId,
            Tier0SubCost::SingleKeyDictLookup => Self::SingleKeyDictLookup,
            Tier0SubCost::BoundedRangeUnion => Self::BoundedRangeUnion,
            Tier0SubCost::DictionaryLinearScan => Self::DictionaryLinearScan,
            Tier0SubCost::AccessionArenaScan => Self::AccessionArenaScan,
            Tier0SubCost::HeaderPageColdScan => Self::HeaderPageColdScan,
        }
    }
}

/// Explain summary for a compiled 1D biophysical predicate ordered by `ColumnCdf256`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ExplainBiophysPredDto {
    pub metric: String,
    pub est_survival_permille: u16,
    pub active_quantized_bins: u16,
    pub needs_seq_len: bool,
}

/// Explain summary for a Tier-0 predicate/expression.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ExplainTier0ExprDto {
    pub expr: String,
    pub sub_cost: ExplainTier0SubCost,
    pub is_complement: bool,
    pub cardinality_hint: u64,
}

/// Pass-by-pass breakdown for a `FusedAndPlan`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ExplainPassesDto {
    pub pass0_tier0: Vec<ExplainTier0ExprDto>,
    pub pass1_cluster: Vec<String>,
    pub pass2_seq_dir: Vec<String>,
    pub pass2_3a_biophys_1d: Vec<ExplainBiophysPredDto>,
    pub pass3a_motifs_and_terminal: Vec<String>,
    pub pass3b_p3d: Vec<String>,
    pub deferred_post_1d: Vec<String>,
    pub deferred_cold_desc: Vec<String>,
}

/// Pass 1 / Pass 2 execution mode selected by `FusedAndPlan` (`Option<T>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ExplainPass12Mode {
    Standard = 1,
    Pipelined = 2,
    PipelinedWithExactBiophys = 3,
    SkippedForCentroidMotif = 4,
}

const _: () = assert!(core::mem::size_of::<Option<ExplainPass12Mode>>() == 1);

/// Detailed physical execution plan for a `FusedAndPipeline` query.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ExplainFusedAndDto {
    pub is_contradictory: bool,
    pub p3d_schedule: ExplainP3dSchedule,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role_filter: Option<ExplainRoleFilter>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cluster_bounds_status: Option<ExplainClusterBoundsStatus>,
    pub pass12_mode: ExplainPass12Mode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub est_1d_survival_permille: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub est_1d_survivor_seqs: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub est_p3d_survival_permille: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub est_p3d_survivor_chains: Option<u64>,
    pub passes: ExplainPassesDto,
}

/// Explain summary for a single branch inside a top-level `OR` disjunction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ExplainOrBranchDto {
    pub expr: String,
    pub max_cost_tier: String,
    pub contains_prosite_motif: bool,
    pub est_survival_permille: u16,
}

/// Explain summary for the `ORDER BY` / Top-$K$ sort plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ExplainSortPlanDto {
    pub sort_chain: String,
    pub uses_stratified_hist256: bool,
    pub or_top_k_pushdown_eligible: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tightened_sort_bounds: Option<String>,
}

/// Complete `EXPLAIN` plan returned across CLI, MCP, Python SDK, and REST.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct QueryExplainPlanDto {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    #[serde(default)]
    pub float_precision: FilterFloatPrecision,
    pub num_seqs: u64,
    pub num_clusters: u64,
    pub p3d_num_chains: u64,
    pub raw_where: String,
    pub optimized_where: String,
    pub short_circuited_empty: bool,
    pub applied_rewrites: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inferred_len_bounds: Option<[u16; 2]>,
    pub top_level_strategy: ExplainTopLevelStrategy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fused_and: Option<ExplainFusedAndDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub or_branches: Vec<ExplainOrBranchDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sort_plan: Option<ExplainSortPlanDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub federated_vaults: Vec<QueryExplainPlanDto>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_or_branches: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_federated_vaults: Option<usize>,
}

/// Builds a read-only [`QueryExplainPlanDto`] for `spec` on `svc` (`INV-EXPLAIN-ZERO-SCAN`).
#[cfg(test)]
pub(crate) fn build_explain_plan<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
    svc: &E,
    vault_label: Option<&str>,
    spec: &MetadataFilterSpec,
    raw_where: Option<&str>,
) -> QueryExplainPlanDto {
    let target_mode = QueryExplainTargetMode::from_execution_mode(spec.page.explain_mode);
    build_explain_plan_with_mode(svc, vault_label, spec, raw_where, target_mode)
}

/// Builds a read-only [`QueryExplainPlanDto`] for `spec` on `svc` under an explicit
/// [`QueryExplainTargetMode`] (`SummaryWithCounts`, `SummaryFreeExport`, or `ClustersGrouped`)
/// (`INV-EXPLAIN-ZERO-SCAN`, `INV-TRACK2-EXPLAIN-PARITY-3`).
pub(crate) fn build_explain_plan_with_mode<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
    svc: &E,
    vault_label: Option<&str>,
    spec: &MetadataFilterSpec,
    raw_where: Option<&str>,
    target_mode: QueryExplainTargetMode,
) -> QueryExplainPlanDto {
    let reader = svc.reader();
    let float_precision = spec.float_precision();
    let eval = DslEval::new(svc, EvalContext::new(float_precision));
    let raw_num_seqs = u64::from(reader.metadata().num_seqs());
    let num_seqs = eval.effective_universe_seqs(raw_num_seqs);
    let num_clusters = reader.index_view().header().num_clusters;
    let p3d_num_chains = svc
        .structure_vault()
        .map_or(0, |p3d| p3d.index_view().header().num_chains);
    let has_soa_biophys = reader.soa_biophys().is_some();
    let has_pvovf1 = reader.soa_biophys().is_some_and(|s| s.overflow().is_some());

    let raw_str = raw_where
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| format_filter_expr(&spec.expr), str::to_owned);

    let opt_plan = optimize_filter_expr_with_config(
        &spec.expr,
        OptimizerConfig::for_vault(reader.has_curated_signal_peptide(), float_precision),
    );
    let optimized_where = format_filter_expr(&opt_plan.expr);
    let inferred_len_bounds = opt_plan.inferred_len_bounds.map(|iv| [iv.min(), iv.max()]);

    let sort_caps = SortExplainCaps {
        has_soa_biophys,
        has_pvovf1,
        allow_or_top_k_pushdown: true,
    };

    if opt_plan.short_circuited_empty || matches!(opt_plan.expr, FilterExpr::Empty) {
        let sort_plan = build_sort_plan(
            spec.page,
            &opt_plan.expr,
            target_mode,
            sort_caps,
            ExplainEmptyStatus::ShortCircuitedEmpty,
        );
        return QueryExplainPlanDto {
            vault: vault_label.map(str::to_owned),
            float_precision,
            num_seqs,
            num_clusters,
            p3d_num_chains,
            raw_where: raw_str,
            optimized_where,
            short_circuited_empty: true,
            applied_rewrites: opt_plan.applied_rewrites,
            inferred_len_bounds,
            top_level_strategy: ExplainTopLevelStrategy::Empty,
            fused_and: None,
            or_branches: Vec::new(),
            sort_plan,
            federated_vaults: Vec::new(),
            truncated: false,
            total_or_branches: None,
            total_federated_vaults: None,
        };
    }

    let (top_level_strategy, fused_and, or_branches) = classify_top_level_plan(
        svc,
        &opt_plan.expr,
        raw_num_seqs,
        p3d_num_chains,
        float_precision,
    );
    let short_circuited_empty = fused_and.as_ref().is_some_and(|f| f.is_contradictory);
    let sort_plan = build_sort_plan(
        spec.page,
        &opt_plan.expr,
        target_mode,
        sort_caps,
        ExplainEmptyStatus::from_is_empty(short_circuited_empty),
    );

    QueryExplainPlanDto {
        vault: vault_label.map(str::to_owned),
        float_precision,
        num_seqs,
        num_clusters,
        p3d_num_chains,
        raw_where: raw_str,
        optimized_where,
        short_circuited_empty,
        applied_rewrites: opt_plan.applied_rewrites,
        inferred_len_bounds,
        top_level_strategy,
        fused_and,
        or_branches,
        sort_plan,
        federated_vaults: Vec::new(),
        truncated: false,
        total_or_branches: None,
        total_federated_vaults: None,
    }
}

/// Builds a dedicated zero-scan chain-space [`QueryExplainPlanDto`] for `FROM structures`
/// (`INV-EXPLAIN-ZERO-SCAN`, `INV-EXPLAIN-FIDELITY-ZERO-SCAN-3`).
///
/// Evaluates selectivity strictly against `p3d.column_stats()` and `cofactor_sub_arena` without
/// fabricating `.pvault` `FusedAndPlan` / `companion_p1d` false-zero hints for relational
/// predicates bridged via `relational_services`.
#[must_use]
pub fn build_p3d_chain_explain_plan(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    spec: &MetadataFilterSpec,
    raw_where: Option<&str>,
) -> QueryExplainPlanDto {
    let p3d_view = p3d.index_view();
    let p3d_num_chains = p3d_view.header().num_chains;
    let p1d_reader = p3d.companion_p1d();
    let has_soa_biophys = p1d_reader.soa_biophys().is_some();
    let has_pvovf1 = p1d_reader
        .soa_biophys()
        .is_some_and(|s| s.overflow().is_some());

    let raw_str = raw_where
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| format_filter_expr(&spec.expr), str::to_owned);

    let float_precision = spec.float_precision();
    let opt_plan = optimize_filter_expr_with_config(
        &spec.expr,
        OptimizerConfig::for_p3d_chain(float_precision),
    );
    let optimized_where = format_filter_expr(&opt_plan.expr);
    let inferred_len_bounds = opt_plan.inferred_len_bounds.map(|iv| [iv.min(), iv.max()]);
    let is_empty = opt_plan.short_circuited_empty
        || p3d_num_chains == 0
        || expr_contradicts_p3d_chain_universe(&opt_plan.expr);
    let sort_plan = build_sort_plan(
        spec.page,
        &opt_plan.expr,
        QueryExplainTargetMode::SequencesSummaryWithCounts,
        SortExplainCaps {
            has_soa_biophys,
            has_pvovf1,
            allow_or_top_k_pushdown: false,
        },
        ExplainEmptyStatus::from_is_empty(is_empty),
    );

    if is_empty {
        return QueryExplainPlanDto {
            vault: Some("structures".to_owned()),
            float_precision,
            num_seqs: p3d_num_chains,
            num_clusters: 0,
            p3d_num_chains,
            raw_where: raw_str,
            optimized_where,
            short_circuited_empty: true,
            applied_rewrites: opt_plan.applied_rewrites,
            inferred_len_bounds,
            top_level_strategy: ExplainTopLevelStrategy::Empty,
            fused_and: None,
            or_branches: Vec::new(),
            sort_plan,
            federated_vaults: Vec::new(),
            truncated: false,
            total_or_branches: None,
            total_federated_vaults: None,
        };
    }

    let (top_level_strategy, or_branches) = match &opt_plan.expr {
        FilterExpr::All => (ExplainTopLevelStrategy::AllUniverse, Vec::new()),
        FilterExpr::Or(branches) => {
            let p3d_soa = p3d_view.soa_3d();
            let cofactor_view = p3d_soa.cofactor_sub_arena();
            let p3d_stats = p3d.column_stats();
            let branch_dtos = branches
                .iter()
                .map(|b| ExplainOrBranchDto {
                    expr: format_filter_expr(b),
                    max_cost_tier: format!("{:?}", b.max_cost_tier()),
                    contains_prosite_motif: b.contains_prosite_motif(),
                    est_survival_permille: estimate_p3d_chain_branch_permille(
                        b,
                        p3d_stats,
                        Some(cofactor_view),
                        p3d_num_chains,
                    ),
                })
                .collect();
            (ExplainTopLevelStrategy::OrDisjunction, branch_dtos)
        }
        _ => (ExplainTopLevelStrategy::P3dChainUniverse, Vec::new()),
    };

    QueryExplainPlanDto {
        vault: Some("structures".to_owned()),
        float_precision,
        num_seqs: p3d_num_chains,
        num_clusters: 0,
        p3d_num_chains,
        raw_where: raw_str,
        optimized_where,
        short_circuited_empty: false,
        applied_rewrites: opt_plan.applied_rewrites,
        inferred_len_bounds,
        top_level_strategy,
        fused_and: None,
        or_branches,
        sort_plan,
        federated_vaults: Vec::new(),
        truncated: false,
        total_or_branches: None,
        total_federated_vaults: None,
    }
}

fn is_u16_full_domain_tautology(np: &NumericPredicate<u16>) -> bool {
    let neg = matches!(np.polarity, PredicatePolarity::Negated);
    match &np.pred {
        PositiveNumericPredicate::Compare { op, val } => matches!(
            (neg, op, *val),
            (false, PositiveCompOp::Ge, 0)
                | (false, PositiveCompOp::Le, u16::MAX)
                | (true, PositiveCompOp::Lt, 0)
                | (true, PositiveCompOp::Gt, u16::MAX)
        ),
        PositiveNumericPredicate::Interval { lo, hi } => {
            !neg && lo.value == 0
                && lo.kind == BoundKind::Included
                && hi.value == u16::MAX
                && hi.kind == BoundKind::Included
        }
        PositiveNumericPredicate::InSet { values } => neg && values.is_empty(),
    }
}

fn expr_is_p3d_chain_tautology(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::All => true,
        FilterExpr::Pred(FieldPredicate::Has3d(cf)) => {
            cf.effective_filter() == ConformationFilter::With3dEnsemble
        }
        FilterExpr::Pred(FieldPredicate::ChainCount(np)) => matches!(
            np.exact_discrete_bounds(1, u32::MAX),
            pvault_core::predicates::DiscreteBounds::Interval {
                min: 1,
                max: u32::MAX,
            }
        ),
        FilterExpr::Pred(FieldPredicate::SeqLen(np)) => is_u16_full_domain_tautology(np),
        FilterExpr::Not(inner) => expr_contradicts_p3d_chain_universe(inner),
        FilterExpr::Chain(inner) => expr_is_p3d_chain_tautology(inner),
        FilterExpr::And(children) => children.iter().all(expr_is_p3d_chain_tautology),
        FilterExpr::Or(children) => children.iter().any(expr_is_p3d_chain_tautology),
        _ => false,
    }
}

fn expr_contradicts_p3d_chain_universe(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Empty => true,
        FilterExpr::Pred(FieldPredicate::Has3d(cf)) => {
            cf.effective_filter() == ConformationFilter::Without3dEnsemble
        }
        FilterExpr::Pred(FieldPredicate::ChainCount(np)) => matches!(
            np.exact_discrete_bounds(1, u32::MAX),
            pvault_core::predicates::DiscreteBounds::Empty
        ),
        FilterExpr::Not(inner) => expr_is_p3d_chain_tautology(inner),
        FilterExpr::And(children) => children.iter().any(expr_contradicts_p3d_chain_universe),
        FilterExpr::Or(children) => {
            !children.is_empty() && children.iter().all(expr_contradicts_p3d_chain_universe)
        }
        FilterExpr::Chain(inner) => expr_contradicts_p3d_chain_universe(inner),
        FilterExpr::Protein(inner) => expr_contradicts_protein_scope(inner),
        _ => false,
    }
}

/// Static contradiction check inside `FilterExpr::Protein(inner)` (`INV-P3D-PROTEIN-AUTHORITY-6`):
/// Under Option A (`full_length_scope` = `FullLengthProtein`-owned chains only), every chain in
/// `full_length_scope` and every joined protein row has `has_3d == true` and `chain_count >= 1`,
/// so `protein(has_3d = false)`, `protein(has_3d != true)`, `protein(NOT (has_3d = true))`,
/// `protein(chain_count = 0)`, `protein(NOT (chain_count >= 1))`, and `protein(NOT (chain(ALL)))`
/// are all identically unsatisfiable (`short_circuited_empty == true`).
fn expr_contradicts_protein_scope(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Empty => true,
        FilterExpr::Pred(FieldPredicate::Has3d(cf)) => {
            cf.effective_filter() == ConformationFilter::Without3dEnsemble
        }
        FilterExpr::Pred(FieldPredicate::ChainCount(np)) => matches!(
            np.exact_discrete_bounds(1, u32::MAX),
            pvault_core::predicates::DiscreteBounds::Empty
        ),
        FilterExpr::Not(inner) => expr_is_p3d_chain_tautology(inner),
        FilterExpr::And(children) => children.iter().any(expr_contradicts_protein_scope),
        FilterExpr::Or(children) => {
            !children.is_empty() && children.iter().all(expr_contradicts_protein_scope)
        }
        FilterExpr::Chain(inner) => expr_contradicts_p3d_chain_universe(inner),
        FilterExpr::Protein(inner) => expr_contradicts_protein_scope(inner),
        _ => false,
    }
}

fn estimate_p3d_chain_branch_permille(
    expr: &FilterExpr,
    p3d_stats: &pvault_core::column_stats::P3dColumnStats,
    cofactor_view: Option<pvault_core::types::CofactorSubArenaView<'_>>,
    p3d_num_chains: u64,
) -> u16 {
    if expr_contradicts_p3d_chain_universe(expr) {
        return 0;
    }
    if matches!(expr, FilterExpr::All) {
        return 1_000;
    }
    let mut p3d_preds: Vec<&FieldPredicate> = Vec::new();
    collect_positive_p3d_preds_for_explain(expr, &mut p3d_preds);
    if p3d_preds.is_empty() {
        return 500;
    }
    let split = P3dPredicateSplit::from_slice(&p3d_preds, Some(p3d_stats));
    split
        .estimate_survival(Some(p3d_stats), cofactor_view, p3d_num_chains)
        .est_total_survival_permille
}

fn collect_positive_p3d_preds_for_explain<'a>(
    expr: &'a FilterExpr,
    out: &mut Vec<&'a FieldPredicate>,
) {
    match expr {
        FilterExpr::Pred(
            p @ (FieldPredicate::Structure3d { .. }
            | FieldPredicate::StructureSource { .. }
            | FieldPredicate::StructureLicense { .. }
            | FieldPredicate::StructureCofactor { .. }
            | FieldPredicate::Structure3diMotif { .. }),
        ) => out.push(p),
        FilterExpr::And(children) => {
            for c in children {
                collect_positive_p3d_preds_for_explain(c, out);
            }
        }
        FilterExpr::Chain(inner) => collect_positive_p3d_preds_for_explain(inner, out),
        _ => {}
    }
}

fn classify_top_level_plan<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
    svc: &E,
    expr: &FilterExpr,
    num_seqs: u64,
    p3d_num_chains: u64,
    float_precision: FilterFloatPrecision,
) -> (
    ExplainTopLevelStrategy,
    Option<ExplainFusedAndDto>,
    Vec<ExplainOrBranchDto>,
) {
    if matches!(
        expr,
        FilterExpr::Pred(FieldPredicate::IsCentroid(bp)) if bp.effective_value()
    ) {
        return (ExplainTopLevelStrategy::CentroidSubset, None, Vec::new());
    }
    if matches!(expr, FilterExpr::All) {
        return (ExplainTopLevelStrategy::AllUniverse, None, Vec::new());
    }
    if svc.universe_mask().is_none()
        && p3d_num_chains > 0
        && svc.prebuilt_p3d_join_bitmaps().is_some()
        && is_has_3d_ensemble_or_clusters(expr)
    {
        return (
            ExplainTopLevelStrategy::P3dJoinIndexFastPath,
            None,
            Vec::new(),
        );
    }

    match expr {
        FilterExpr::And(children) => {
            let mut flat = Vec::with_capacity(children.len());
            collect_and_conjuncts(children, &mut flat);
            if flat.len() == 1
                && !matches!(
                    flat[0],
                    FilterExpr::Pred(p) if p.eval_route() == super::ast::PredEvalRoute::FusedPipeline
                )
            {
                return (ExplainTopLevelStrategy::SinglePredicate, None, Vec::new());
            }
            let fused = build_fused_and_explain(svc, flat, num_seqs, float_precision);
            (
                ExplainTopLevelStrategy::FusedAndPipeline,
                Some(fused),
                Vec::new(),
            )
        }
        FilterExpr::Pred(p) if p.eval_route() == super::ast::PredEvalRoute::FusedPipeline => {
            let fused = build_fused_and_explain(svc, vec![expr], num_seqs, float_precision);
            (
                ExplainTopLevelStrategy::FusedAndPipeline,
                Some(fused),
                Vec::new(),
            )
        }
        FilterExpr::Or(branches) => {
            let reader = svc.reader();
            let view = reader.index_view();
            let priors = super::eval::vault_shape_priors(&view);
            let advisor = DslEval::new(svc, EvalContext::new(float_precision))
                .tier0_advisor_with_join(&view, svc.prebuilt_p3d_join_bitmaps());
            let p3d_opt = svc.structure_vault();
            let p3d_view_opt = p3d_opt.map(|p3d| p3d.index_view());
            let p3d_soa_opt = p3d_view_opt
                .as_ref()
                .map(pvault_storage::p3d::P3dPinnedIndexView::soa_3d);
            let ctx = SelectivityContext {
                vault_stats: reader.column_stats(),
                priors,
                p3d_stats: p3d_opt.map(|p3d| p3d.column_stats()),
                p3d_cofactor_view: p3d_soa_opt
                    .as_ref()
                    .map(pvault_core::types::SoaStructure3dView::cofactor_sub_arena),
                p3d_num_chains,
                tier0_advisor: Some(advisor),
            };
            let eval_order = or_eval_order_for_branches(branches);
            let mut sorted: Vec<&FilterExpr> = branches.iter().collect();
            sorted.sort_by_cached_key(|c| or_branch_sort_key_with_ctx(c, &ctx, eval_order));
            let branch_dtos = sorted
                .into_iter()
                .map(|b| ExplainOrBranchDto {
                    expr: format_filter_expr(b),
                    max_cost_tier: format!("{:?}", b.max_cost_tier()),
                    contains_prosite_motif: b.contains_prosite_motif(),
                    est_survival_permille: est_branch_selectivity_permille_with_ctx(b, &ctx),
                })
                .collect();
            (ExplainTopLevelStrategy::OrDisjunction, None, branch_dtos)
        }
        FilterExpr::Not(_) => (ExplainTopLevelStrategy::Negation, None, Vec::new()),
        FilterExpr::ClustersOf(_) => (ExplainTopLevelStrategy::ClustersOf, None, Vec::new()),
        _ => (ExplainTopLevelStrategy::SinglePredicate, None, Vec::new()),
    }
}

fn is_has_3d_ensemble_or_clusters(expr: &FilterExpr) -> bool {
    matches!(
        expr,
        FilterExpr::Pred(FieldPredicate::Has3d(cf))
            if cf.effective_filter() == ConformationFilter::With3dEnsemble
    ) || matches!(
        expr,
        FilterExpr::ClustersOf(inner)
            if matches!(
                inner.as_ref(),
                FilterExpr::Pred(FieldPredicate::Has3d(cf))
                    if cf.effective_filter() == ConformationFilter::With3dEnsemble
            )
    )
}

fn build_fused_and_explain<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
    svc: &E,
    flat: Vec<&FilterExpr>,
    num_seqs: u64,
    float_precision: FilterFloatPrecision,
) -> ExplainFusedAndDto {
    let eval = DslEval::new(svc, EvalContext::new(float_precision));
    let reader = svc.reader();
    let stats = reader.column_stats();
    let view = reader.index_view();
    let priors = super::eval::vault_shape_priors(&view);
    let universe_seqs = eval.effective_universe_seqs(num_seqs);
    let advisor = eval.tier0_advisor_with_join(&view, svc.prebuilt_p3d_join_bitmaps());
    let flat_conjuncts = flat.clone();
    let plan = FusedAndPlan::from_flat_conjuncts_with_context(flat, Some(stats), Some(advisor));
    let (p3d_sched, has_large_p3d) =
        eval.choose_p3d_pass_schedule_for_explain(&plan, svc.universe_mask());
    let has_any_p3d_work = !plan.p3d_preds.is_empty()
        || plan.has_3d_with_ensemble
        || !plan.constellation_preds.is_empty()
        || !plan.tier3b_other_exprs.is_empty();
    let p3d_schedule = if has_any_p3d_work {
        match p3d_sched {
            P3dPassSchedule::StandardPass3B => ExplainP3dSchedule::StandardPass3B,
            P3dPassSchedule::HoistBeforePass12 => ExplainP3dSchedule::HoistBeforePass12,
            P3dPassSchedule::SeedAccInPass0ThenDefer => ExplainP3dSchedule::SeedAccInPass0ThenDefer,
        }
    } else {
        ExplainP3dSchedule::None
    };
    let role_filter = plan.role_filter.map(|r| match r {
        CentroidRoleFilter::CentroidOnly => ExplainRoleFilter::CentroidOnly,
        CentroidRoleFilter::DeltaMemberOnly => ExplainRoleFilter::DeltaMemberOnly,
        CentroidRoleFilter::Contradictory => ExplainRoleFilter::Contradictory,
    });
    let cluster_bounds_status = Some(match plan.cluster_bounds_status {
        ClusterBoundsStatus::ExactOnly => ExplainClusterBoundsStatus::ExactOnly,
        ClusterBoundsStatus::HasResidualPreds => ExplainClusterBoundsStatus::HasResidualPreds,
        ClusterBoundsStatus::Contradictory => ExplainClusterBoundsStatus::Contradictory,
    });

    // Matches `DslEval::eval_fused_and_inner` (`running.is_none() && candidates.is_none() && is_pure_centroid_motif_scan()`):
    // when `is_pure_centroid_motif_scan()` is true, Pass 0 only populates `running` if `tier0_exprs` is non-empty
    // or `has_3d_with_ensemble` seeds Pass 0.
    let pass12_mode = if svc.universe_mask().is_none()
        && plan.tier0_exprs.is_empty()
        && !plan.has_3d_with_ensemble
        && plan.is_pure_centroid_motif_scan()
    {
        ExplainPass12Mode::SkippedForCentroidMotif
    } else if plan.can_fuse_exact_biophys_with_pass1_or_pass2(has_large_p3d) {
        ExplainPass12Mode::PipelinedWithExactBiophys
    } else if plan.can_fuse_cluster_and_seq_dir() {
        ExplainPass12Mode::Pipelined
    } else {
        ExplainPass12Mode::Standard
    };

    let est_1d_survival_permille = plan.est_fused_1d_survival_permille_with_priors(stats, priors);
    let est_1d_survivor_seqs = est_1d_survival_permille.map(|pm| {
        if universe_seqs == 0 || pm == 0 {
            0
        } else {
            (universe_seqs.saturating_mul(u64::from(pm)) / 1000).max(1)
        }
    });
    let (est_p3d_survival_permille, est_p3d_survivor_chains) = if plan.p3d_preds.is_empty() {
        (None, None)
    } else {
        let p3d_opt = svc.structure_vault();
        let p3d_view_opt = p3d_opt.map(|p3d| p3d.index_view());
        let p3d_num_chains = p3d_view_opt.as_ref().map_or(0, |pv| pv.header().num_chains);
        let p3d_soa_opt = p3d_view_opt
            .as_ref()
            .map(pvault_storage::p3d::P3dPinnedIndexView::soa_3d);
        let p3d_stats = p3d_opt.map(|p3d| p3d.column_stats());
        let cofactor_view = p3d_soa_opt
            .as_ref()
            .map(pvault_core::types::SoaStructure3dView::cofactor_sub_arena);
        let split = P3dPredicateSplit::from_slice(&plan.p3d_preds, p3d_stats);
        let p3d_est = split.estimate_survival(p3d_stats, cofactor_view, p3d_num_chains);
        (
            Some(p3d_est.est_total_survival_permille),
            Some(p3d_est.est_survivor_chains),
        )
    };
    let passes = populate_fused_passes(&plan, &flat_conjuncts, stats, Some(advisor));

    ExplainFusedAndDto {
        is_contradictory: plan.is_contradictory(),
        p3d_schedule,
        role_filter,
        cluster_bounds_status,
        pass12_mode,
        est_1d_survival_permille,
        est_1d_survivor_seqs,
        est_p3d_survival_permille,
        est_p3d_survivor_chains,
        passes,
    }
}

/// Maps a [`pvault_core::biophysics::BiophysicsMetric`] to its canonical re-parseable lowercase
/// DSL field name (`INV-DSL-SYNTAX-STRICT-AND-EXPLAIN-9`).
#[inline]
const fn biophysics_metric_dsl_name(
    metric: pvault_core::biophysics::BiophysicsMetric,
) -> &'static str {
    use pvault_core::biophysics::BiophysicsMetric as Bm;
    match metric {
        Bm::IsoelectricPoint => "pi",
        Bm::NetChargePh74 => "charge",
        Bm::Gravy => "gravy",
        Bm::CysCount => "cys",
        Bm::CysPct => "cys_pct",
        Bm::AromaticPct => "aromatic_pct",
        Bm::TrpTyrCount => "trp_tyr",
        Bm::ShannonEntropyBits => "seq_entropy",
        Bm::MolecularWeightDa => "mw",
        Bm::AliphaticIndex => "aliphatic_index",
        Bm::ProCount => "pro",
        Bm::ProPct => "pro_pct",
        Bm::Uv280Extinction => "a280_01pct",
        Bm::FractionChargedResidues => "fcr",
        Bm::MaxHydropathyWindow19 => "max_hydro_19",
        Bm::Topology => "topology",
        Bm::LongestIdr => "longest_idr",
    }
}

/// Maps a `(TerminusKind, TerminalMetricKind)` pair to its canonical re-parseable lowercase
/// DSL field name prefix (`INV-DSL-SYNTAX-STRICT-AND-EXPLAIN-9`).
#[inline]
const fn terminal_biophys_dsl_name(
    terminus: pvault_core::biophysics::TerminusKind,
    metric: pvault_core::biophysics::TerminalMetricKind,
) -> &'static str {
    use pvault_core::biophysics::{TerminalMetricKind as Tmk, TerminusKind as Tk};
    match (terminus, metric) {
        (Tk::NTerm, Tmk::Gravy) => "n_term_gravy",
        (Tk::CTerm, Tmk::Gravy) => "c_term_gravy",
        (Tk::NTerm, Tmk::NetChargePh74) => "n_term_charge",
        (Tk::CTerm, Tmk::NetChargePh74) => "c_term_charge",
    }
}

fn collect_explain_biophys_1d_preds(
    plan: &FusedAndPlan<'_>,
    stats: &pvault_core::column_stats::VaultColumnStats,
) -> Vec<ExplainBiophysPredDto> {
    let mut out: Vec<ExplainBiophysPredDto> = plan
        .compiled_exact_biophys
        .iter()
        .map(|cp| ExplainBiophysPredDto {
            metric: biophysics_metric_dsl_name(cp.metric()).to_owned(),
            est_survival_permille: cp.est_survival_permille(Some(stats)),
            active_quantized_bins: cp.active_quantized_bins(),
            needs_seq_len: cp.needs_seq_len(),
        })
        .collect();
    let (req_n, req_c) = plan.termini_filter.as_reqs();
    if let Some(want_n) = req_n {
        out.push(ExplainBiophysPredDto {
            metric: "has_intact_n_term".to_owned(),
            est_survival_permille: stats.estimate_intact_n_term_survival_permille(want_n),
            active_quantized_bins: 1,
            needs_seq_len: false,
        });
    }
    if let Some(want_c) = req_c {
        out.push(ExplainBiophysPredDto {
            metric: "has_intact_c_term".to_owned(),
            est_survival_permille: stats.estimate_intact_c_term_survival_permille(want_c),
            active_quantized_bins: 1,
            needs_seq_len: false,
        });
    }
    out
}

fn resolve_motif_raw_pattern<'a>(
    flat: &[&'a FilterExpr],
    pat: &crate::prosite::PrositePattern,
) -> Option<&'a str> {
    for expr in flat {
        if let FilterExpr::Pred(FieldPredicate::PrositeMotif { raw, pattern, .. }) = expr
            && std::ptr::eq(pattern.as_ref(), pat)
        {
            return Some(raw.as_str());
        }
    }
    None
}

fn resolve_constellation_raw<'a>(
    flat: &[&'a FilterExpr],
    spec: &pvault_3d::ConstellationSpec,
) -> Option<&'a str> {
    for expr in flat {
        if let FilterExpr::Pred(FieldPredicate::StructureConstellation {
            raw,
            spec: pred_spec,
            ..
        }) = expr
            && std::ptr::eq(pred_spec.as_ref(), spec)
        {
            return Some(raw.as_str());
        }
    }
    None
}

fn append_residual_pass3a_preds(
    plan: &FusedAndPlan<'_>,
    flat: &[&FilterExpr],
    out: &mut Vec<String>,
) {
    for np in &plan.tm_helices_preds {
        out.push(format_numeric_pred("tm_helices", np));
    }
    for np in &plan.coiled_coils_preds {
        out.push(format_numeric_pred("coiled_coils", np));
    }
    for np in &plan.longest_idr_preds {
        out.push(format_numeric_pred("longest_idr", np));
    }
    for entry in &plan.overflow_entries {
        let tag = if plan.vault_caps.has_pvovf1 {
            "pvovf1"
        } else {
            "overflow"
        };
        match &entry.kind {
            OverflowPredKind::Biophys { metric, pred, .. } => {
                out.push(format!(
                    "{tag}({})",
                    format_numeric_pred(biophysics_metric_dsl_name(*metric), pred)
                ));
            }
            OverflowPredKind::TmHelices(np) if plan.vault_caps.has_pvovf1 => {
                out.push(format!("{tag}({})", format_numeric_pred("tm_helices", np)));
            }
            OverflowPredKind::CoiledCoils(np) if plan.vault_caps.has_pvovf1 => {
                out.push(format!(
                    "{tag}({})",
                    format_numeric_pred("coiled_coils", np)
                ));
            }
            OverflowPredKind::LongestIdr(np) if plan.vault_caps.has_pvovf1 => {
                out.push(format!("{tag}({})", format_numeric_pred("longest_idr", np)));
            }
            OverflowPredKind::TmHelices(_)
            | OverflowPredKind::CoiledCoils(_)
            | OverflowPredKind::LongestIdr(_) => {}
        }
    }
    for (pat, pol) in &plan.exact_motif_preds {
        let op = if matches!(pol, PredicatePolarity::Negated) {
            "!="
        } else {
            "="
        };
        if let Some(raw) = resolve_motif_raw_pattern(flat, pat) {
            out.push(format!("motif {op} {}", format_dsl_single_quoted(raw)));
        } else {
            out.push(format!("motif {op} <{} branch(es)>", pat.branches().len()));
        }
    }
    for tp in &plan.terminal_biophys_preds {
        out.push(format_polarized_numeric_pred(
            &format!(
                "{}({})",
                terminal_biophys_dsl_name(tp.terminus, tp.metric),
                tp.window_len
            ),
            &tp.bounds,
            tp.polarity,
        ));
    }
    for e in &plan.tier3a_other_exprs {
        out.push(format_filter_expr(e));
    }
}

fn populate_fused_passes(
    plan: &FusedAndPlan<'_>,
    flat: &[&FilterExpr],
    stats: &pvault_core::column_stats::VaultColumnStats,
    advisor: Option<Tier0IndexAdvisor<'_>>,
) -> ExplainPassesDto {
    let mut passes = ExplainPassesDto {
        pass0_tier0: plan
            .tier0_exprs
            .iter()
            .map(|e| ExplainTier0ExprDto {
                expr: format_filter_expr(e),
                sub_cost: ExplainTier0SubCost::from(Tier0SubCost::of_expr(e)),
                is_complement: is_complement_tier0_expr(e),
                cardinality_hint: estimate_tier0_expr_cardinality(e, advisor).count,
            })
            .collect(),
        pass2_3a_biophys_1d: collect_explain_biophys_1d_preds(plan, stats),
        pass3b_p3d: plan
            .p3d_preds
            .iter()
            .map(|p| format_field_pred(p))
            .collect(),
        deferred_post_1d: plan
            .deferred_post_1d_exprs
            .iter()
            .map(|e| format_filter_expr(e))
            .collect(),
        deferred_cold_desc: plan
            .deferred_cold_desc_exprs
            .iter()
            .map(|e| format_filter_expr(e))
            .collect(),
        ..ExplainPassesDto::default()
    };

    for np in &plan.cluster_size_preds {
        passes
            .pass1_cluster
            .push(format_numeric_pred("cluster_size", np));
    }
    for np in &plan.centroid_len_preds {
        passes
            .pass1_cluster
            .push(format_numeric_pred("centroid_len", np));
    }
    for np in &plan.conserved_pct_preds {
        passes
            .pass1_cluster
            .push(format_numeric_pred("conserved_pct", np));
    }
    for e in &plan.tier1_other_exprs {
        passes.pass1_cluster.push(format_filter_expr(e));
    }

    for np in &plan.seq_len_preds {
        passes.pass2_seq_dir.push(format_numeric_pred("len", np));
    }
    for np in &plan.pct_id_preds {
        passes.pass2_seq_dir.push(format_numeric_pred("pct_id", np));
    }
    for np in &plan.cov_preds {
        passes.pass2_seq_dir.push(format_numeric_pred("cov", np));
    }
    for e in &plan.tier2_other_exprs {
        passes.pass2_seq_dir.push(format_filter_expr(e));
    }

    append_residual_pass3a_preds(plan, flat, &mut passes.pass3a_motifs_and_terminal);

    if plan.has_3d_with_ensemble {
        passes.pass3b_p3d.push("has_3d = true".to_owned());
    }
    for (spec, pol) in &plan.constellation_preds {
        let op = if matches!(pol, PredicatePolarity::Negated) {
            "!="
        } else {
            "="
        };
        if let Some(raw) = resolve_constellation_raw(flat, spec) {
            passes
                .pass3b_p3d
                .push(format!("triad {op} {}", format_dsl_single_quoted(raw)));
        } else {
            passes.pass3b_p3d.push(format!(
                "triad {op} <{} constraint(s)>",
                spec.constraints().len()
            ));
        }
    }
    for e in &plan.tier3b_other_exprs {
        passes.pass3b_p3d.push(format_filter_expr(e));
    }
    passes
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ExplainEmptyStatus {
    NonEmpty = 1,
    ShortCircuitedEmpty = 2,
}

const _: () = assert!(core::mem::size_of::<Option<ExplainEmptyStatus>>() == 1);

impl ExplainEmptyStatus {
    #[inline]
    const fn from_is_empty(is_empty: bool) -> Self {
        if is_empty {
            Self::ShortCircuitedEmpty
        } else {
            Self::NonEmpty
        }
    }

    #[inline]
    const fn is_empty(self) -> bool {
        matches!(self, Self::ShortCircuitedEmpty)
    }
}

#[derive(Copy, Clone)]
struct SortExplainCaps {
    has_soa_biophys: bool,
    has_pvovf1: bool,
    allow_or_top_k_pushdown: bool,
}

#[inline]
const fn is_residue_pct_sort(sort: FilterSortOrder) -> bool {
    matches!(
        sort,
        FilterSortOrder::CysPctAsc
            | FilterSortOrder::CysPctDesc
            | FilterSortOrder::ProPctAsc
            | FilterSortOrder::ProPctDesc
    )
}

#[inline]
const fn is_overflow_capped_sort(sort: FilterSortOrder) -> bool {
    matches!(
        sort,
        FilterSortOrder::CysCountAsc
            | FilterSortOrder::CysCountDesc
            | FilterSortOrder::CysPctAsc
            | FilterSortOrder::CysPctDesc
            | FilterSortOrder::ProPctAsc
            | FilterSortOrder::ProPctDesc
            | FilterSortOrder::LongestIdrAsc
            | FilterSortOrder::LongestIdrDesc
            | FilterSortOrder::A280Asc
            | FilterSortOrder::A280Desc
            | FilterSortOrder::ChargeAsc
            | FilterSortOrder::ChargeDesc
            | FilterSortOrder::TmHelicesAsc
            | FilterSortOrder::TmHelicesDesc
            | FilterSortOrder::CoiledCoilsAsc
            | FilterSortOrder::CoiledCoilsDesc
    )
}

fn build_sort_plan(
    page: FilterPageRequest,
    opt_expr: &FilterExpr,
    target_mode: QueryExplainTargetMode,
    caps: SortExplainCaps,
    empty_status: ExplainEmptyStatus,
) -> Option<ExplainSortPlanDto> {
    if let QueryExplainTargetMode::ClustersGrouped(cluster_sort) = target_mode {
        return Some(ExplainSortPlanDto {
            sort_chain: cluster_sort.as_str().to_owned(),
            uses_stratified_hist256: false,
            or_top_k_pushdown_eligible: false,
            tightened_sort_bounds: None,
        });
    }
    let sort_chain = page.effective_sort_chain();
    let primary = sort_chain.primary();
    if primary == FilterSortOrder::SeqIdAsc && sort_chain.len() <= 1 {
        return None;
    }
    let col_opt = biophys_column_for_sort(primary);
    let tightened_sort_bounds = col_opt.map(|(col_id, _)| {
        let bounds = SortDomainBounds::for_expr(Some(opt_expr), col_id, page.float_precision);
        format!("raw_u8[{}..={}]", bounds.min_raw_u8, bounds.max_raw_u8)
    });
    let window = page.offset.saturating_add(u64::from(page.limit));
    let is_empty = empty_status.is_empty() || matches!(opt_expr, FilterExpr::Empty);
    let legacy_capped_bypass = is_overflow_capped_sort(primary) && !caps.has_pvovf1;
    let bypasses_hist256 =
        is_residue_pct_sort(primary) || (is_overflow_capped_sort(primary) && caps.has_pvovf1);
    let is_summary_free_export = matches!(
        target_mode,
        QueryExplainTargetMode::SequencesSummaryFreeExport
    );
    let or_top_k_pushdown_eligible = !is_empty
        && caps.allow_or_top_k_pushdown
        && is_summary_free_export
        && caps.has_soa_biophys
        && !legacy_capped_bypass
        && !sort_chain.requires_exact_float_refinement(page.float_precision)
        && matches!(opt_expr, FilterExpr::Or(_))
        && sort_chain.len() <= 1
        && col_opt.is_some()
        && page.limit > 0
        && window <= MAX_SORT_WINDOW;
    let uses_stratified_hist256 = !is_empty
        && caps.has_soa_biophys
        && col_opt.is_some()
        && sort_chain.len() <= 1
        && page.limit > 0
        && !bypasses_hist256;
    Some(ExplainSortPlanDto {
        sort_chain: sort_chain.format_wire(),
        uses_stratified_hist256,
        or_top_k_pushdown_eligible,
        tightened_sort_bounds,
    })
}

trait DslLiteralDisplay {
    fn write_dsl_literal(&self, out: &mut String);
}

impl DslLiteralDisplay for u8 {
    #[inline]
    fn write_dsl_literal(&self, out: &mut String) {
        let _ = write!(out, "{self}");
    }
}

impl DslLiteralDisplay for u16 {
    #[inline]
    fn write_dsl_literal(&self, out: &mut String) {
        let _ = write!(out, "{self}");
    }
}

impl DslLiteralDisplay for u32 {
    #[inline]
    fn write_dsl_literal(&self, out: &mut String) {
        let _ = write!(out, "{self}");
    }
}

impl DslLiteralDisplay for f32 {
    #[inline]
    fn write_dsl_literal(&self, out: &mut String) {
        let v = if *self == 0.0 { 0.0 } else { *self };
        let _ = write!(out, "{v:?}");
    }
}

impl DslLiteralDisplay for pvault_core::types::TaxId {
    #[inline]
    fn write_dsl_literal(&self, out: &mut String) {
        let _ = write!(out, "{}", self.get());
    }
}

impl DslLiteralDisplay for pvault_core::types::ClusterId {
    #[inline]
    fn write_dsl_literal(&self, out: &mut String) {
        let _ = write!(out, "{}", self.get());
    }
}

impl DslLiteralDisplay for pvault_core::types::SeqId {
    #[inline]
    fn write_dsl_literal(&self, out: &mut String) {
        let _ = write!(out, "{}", self.get());
    }
}

impl DslLiteralDisplay for pvault_core::types::Percentage {
    #[inline]
    fn write_dsl_literal(&self, out: &mut String) {
        let _ = write!(out, "{}", self.get());
    }
}

#[derive(Copy, Clone)]
struct ConformationsLiteral(f32);

impl DslLiteralDisplay for ConformationsLiteral {
    #[inline]
    fn write_dsl_literal(&self, out: &mut String) {
        let v = self.0;
        if v.is_finite() && v.fract() == 0.0 && (0.0..=f32::from(u16::MAX)).contains(&v) {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "v is verified finite, integral, and in [0.0, u16::MAX]"
            )]
            let n = v as u16;
            let _ = write!(out, "{n}");
        } else {
            v.write_dsl_literal(out);
        }
    }
}

#[inline]
fn format_dsl_single_quoted(raw: &str) -> String {
    if !raw.contains(['\'', '\\']) {
        return format!("'{raw}'");
    }
    let mut out = String::with_capacity(raw.len() + 4);
    out.push('\'');
    for ch in raw.chars() {
        match ch {
            '\'' => out.push_str("''"),
            '\\' => out.push_str("\\\\"),
            _ => out.push(ch),
        }
    }
    out.push('\'');
    out
}

#[inline]
fn format_dsl_str_list(field: &str, items: &[&str], polarity: PredicatePolarity) -> String {
    let is_neg = matches!(polarity, PredicatePolarity::Negated);
    if items.is_empty() {
        return if is_neg { "ALL" } else { "FALSE" }.to_owned();
    }
    if let [single] = items {
        let op = if is_neg { "!=" } else { "=" };
        return format!("{field} {op} {}", format_dsl_single_quoted(single));
    }
    let op = if is_neg { "NOT IN" } else { "IN" };
    let mut out = format!("{field} {op} (");
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str(&format_dsl_single_quoted(item));
    }
    out.push(')');
    out
}

#[inline]
const fn license_kind_dsl_name(lic: pvault_core::types::LicenseKind) -> &'static str {
    use pvault_core::types::LicenseKind as Lk;
    match lic {
        Lk::Cc0PublicDomain => "cc0",
        Lk::CcBy4Attribution => "cc-by-4.0",
        Lk::PermissiveOpenSource => "permissive",
        Lk::CcBySa4ShareAlike => "cc-by-sa-4.0",
        Lk::ProprietaryCustomer => "proprietary",
        Lk::NonCommercialRestricted => "non_commercial",
    }
}

/// Formats a [`FilterExpr`] into a canonical, re-parseable DSL string for `EXPLAIN` (`INV-SPOT-2`).
#[must_use]
pub fn format_filter_expr(expr: &FilterExpr) -> String {
    match expr {
        FilterExpr::All => "ALL".to_owned(),
        FilterExpr::Empty => "FALSE".to_owned(),
        FilterExpr::Handle(h) => format!("@{h}"),
        FilterExpr::Bitmap(sb) => match sb {
            super::ast::ScopedBitmap::VaultSeqs {
                vault: Some(v),
                seq_ids,
            } => format!("BITMAP(vault={v}, len={})", seq_ids.len()),
            super::ast::ScopedBitmap::VaultSeqs {
                vault: None,
                seq_ids,
            } => format!("BITMAP(vault=*, len={})", seq_ids.len()),
            super::ast::ScopedBitmap::P3dChains { chain_ids } => {
                format!("BITMAP(p3d_chains, len={})", chain_ids.len())
            }
        },
        FilterExpr::Pred(p) => format_field_pred(p),
        FilterExpr::Abs(abs) => format_abs_pred(abs),
        FilterExpr::ClustersOf(inner) => format!("clusters_of({})", format_filter_expr(inner)),
        FilterExpr::Chain(inner) => format!("chain({})", format_filter_expr(inner)),
        FilterExpr::Protein(inner) => format!("protein({})", format_filter_expr(inner)),
        FilterExpr::Not(inner) => match inner.as_ref() {
            FilterExpr::And(c) if c.is_empty() => "FALSE".to_owned(),
            FilterExpr::Or(c) if c.is_empty() => "ALL".to_owned(),
            _ => format!("NOT ({})", format_filter_expr(inner)),
        },
        FilterExpr::And(children) => {
            if children.is_empty() {
                return "ALL".to_owned();
            }
            let parts: Vec<String> = children
                .iter()
                .map(|c| match c {
                    FilterExpr::Or(_) => format!("({})", format_filter_expr(c)),
                    _ => format_filter_expr(c),
                })
                .collect();
            parts.join(" AND ")
        }
        FilterExpr::Or(children) => {
            if children.is_empty() {
                return "FALSE".to_owned();
            }
            let parts: Vec<String> = children
                .iter()
                .map(|c| match c {
                    FilterExpr::And(_) => format!("({})", format_filter_expr(c)),
                    _ => format_filter_expr(c),
                })
                .collect();
            parts.join(" OR ")
        }
    }
}

fn format_abs_f64_literal(v: f64) -> String {
    let norm = if v == 0.0 { 0.0 } else { v };
    format!("{norm:?}")
}

fn format_abs_pred(abs: &crate::dsl::ast::AbsPredicate) -> String {
    use crate::dsl::ast::AbsTarget;
    use pvault_core::biophysics::DEFAULT_TERMINAL_WINDOW_LEN;

    let field_name = abs.canonical_field().as_str();
    let field_s = match abs.subject {
        AbsTarget::Terminal { window_len, .. }
            if window_len.get() != DEFAULT_TERMINAL_WINDOW_LEN =>
        {
            format!("{field_name}({})", window_len.get())
        }
        AbsTarget::Scalar(_) | AbsTarget::Terminal { .. } => field_name.to_owned(),
    };
    let target_s = format_abs_f64_literal(abs.target);
    let tol_s = format_abs_f64_literal(abs.tol);
    format!("ABS({field_s} - {target_s}) {} {tol_s}", abs.op.as_str())
}

fn format_numeric_pred<T: DslLiteralDisplay>(field: &str, np: &NumericPredicate<T>) -> String {
    format_polarized_numeric_pred(field, &np.pred, np.polarity)
}

fn format_polarized_numeric_pred<T: DslLiteralDisplay>(
    field: &str,
    pred: &PositiveNumericPredicate<T>,
    polarity: PredicatePolarity,
) -> String {
    let is_neg = matches!(polarity, PredicatePolarity::Negated);
    match pred {
        PositiveNumericPredicate::Compare { op, val } => {
            let mut val_s = String::new();
            val.write_dsl_literal(&mut val_s);
            let op_s = match op {
                PositiveCompOp::Eq => "=",
                PositiveCompOp::Lt => "<",
                PositiveCompOp::Le => "<=",
                PositiveCompOp::Gt => ">",
                PositiveCompOp::Ge => ">=",
            };
            match (op, is_neg) {
                (PositiveCompOp::Eq, true) => format!("{field} != {val_s}"),
                (_, false) => format!("{field} {op_s} {val_s}"),
                (_, true) => format!("NOT ({field} {op_s} {val_s})"),
            }
        }
        PositiveNumericPredicate::Interval { lo, hi } => {
            let mut lo_s = String::new();
            lo.value.write_dsl_literal(&mut lo_s);
            let mut hi_s = String::new();
            hi.value.write_dsl_literal(&mut hi_s);
            let prefix = if is_neg { "NOT " } else { "" };
            match (lo.kind, hi.kind) {
                (BoundKind::Included, BoundKind::Included) => {
                    format!("{field} {prefix}BETWEEN {lo_s} AND {hi_s}")
                }
                (BoundKind::Excluded, BoundKind::Excluded) => {
                    format!("{field} {prefix}IN ({lo_s}..{hi_s})")
                }
                (BoundKind::Excluded, BoundKind::Included) => {
                    format!("{field} {prefix}IN ({lo_s}..{hi_s}]")
                }
                (BoundKind::Included, BoundKind::Excluded) => {
                    format!("{field} {prefix}IN [{lo_s}..{hi_s})")
                }
            }
        }
        PositiveNumericPredicate::InSet { values } => {
            if values.is_empty() {
                return if is_neg { "ALL" } else { "FALSE" }.to_owned();
            }
            let prefix = if is_neg { "NOT " } else { "" };
            let mut out = format!("{field} {prefix}IN (");
            for (idx, v) in values.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                v.write_dsl_literal(&mut out);
            }
            out.push(')');
            out
        }
    }
}

fn format_structure3d_pred(
    metric: crate::dsl::ast::Structure3dMetric,
    pred: &NumericPredicate<f32>,
) -> String {
    let field = metric.as_dsl_name();
    if metric == crate::dsl::ast::Structure3dMetric::Conformations {
        let mapped = match &pred.pred {
            PositiveNumericPredicate::Compare { op, val } => PositiveNumericPredicate::Compare {
                op: *op,
                val: ConformationsLiteral(*val),
            },
            PositiveNumericPredicate::Interval { lo, hi } => PositiveNumericPredicate::Interval {
                lo: RangeBound {
                    value: ConformationsLiteral(lo.value),
                    kind: lo.kind,
                },
                hi: RangeBound {
                    value: ConformationsLiteral(hi.value),
                    kind: hi.kind,
                },
            },
            PositiveNumericPredicate::InSet { values } => PositiveNumericPredicate::InSet {
                values: values.iter().copied().map(ConformationsLiteral).collect(),
            },
        };
        format_polarized_numeric_pred(field, &mapped, pred.polarity)
    } else {
        format_polarized_numeric_pred(field, &pred.pred, pred.polarity)
    }
}

fn format_dsl_like_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 6);
    out.push('\'');
    for ch in raw.chars() {
        match ch {
            '\'' => out.push_str("''"),
            '\\' => out.push_str("\\\\"),
            '%' => out.push_str("\\%"),
            '*' => out.push_str("\\*"),
            _ => out.push(ch),
        }
    }
    out.push('\'');
    out
}

fn format_string_pred(field: &str, sp: &StringMatchPredicate) -> String {
    match sp {
        StringMatchPredicate::Exact { pattern, polarity } => {
            let needs_like_escape = pattern.contains('%')
                || (pattern.contains('*')
                    && !(field == "ec"
                        && crate::dsl::ast::fields::is_valid_trailing_ec_wildcard_str(pattern)));
            if needs_like_escape {
                let op = if matches!(polarity, PredicatePolarity::Negated) {
                    "NOT LIKE"
                } else {
                    "LIKE"
                };
                format!("{field} {op} {}", format_dsl_like_literal(pattern))
            } else {
                let op = if matches!(polarity, PredicatePolarity::Negated) {
                    "!="
                } else {
                    "="
                };
                format!("{field} {op} {}", format_dsl_single_quoted(pattern))
            }
        }
        StringMatchPredicate::Prefix { prefix, polarity } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!^="
            } else {
                "^="
            };
            format!("{field} {op} {}", format_dsl_single_quoted(prefix))
        }
        StringMatchPredicate::Suffix { suffix, polarity } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "NOT ENDS_WITH"
            } else {
                "ENDS_WITH"
            };
            format!("{field} {op} {}", format_dsl_single_quoted(suffix))
        }
        StringMatchPredicate::Contains { needle, polarity } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!~="
            } else {
                "~="
            };
            format!("{field} {op} {}", format_dsl_single_quoted(needle))
        }
        StringMatchPredicate::InSet { values, polarity } => {
            let is_neg = matches!(polarity, PredicatePolarity::Negated);
            if values.is_empty() {
                return if is_neg { "ALL" } else { "FALSE" }.to_owned();
            }
            let prefix = if is_neg { "NOT " } else { "" };
            let mut out = format!("{field} {prefix}IN (");
            for (idx, v) in values.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format_dsl_single_quoted(v.as_str()));
            }
            out.push(')');
            out
        }
        StringMatchPredicate::AnyNonEmpty { polarity } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!="
            } else {
                "="
            };
            format!("{field} {op} '*'")
        }
    }
}

#[inline]
fn format_bool_pred(field: &str, bp: BoolPredicate) -> String {
    let op = if bp.is_negated() { "!=" } else { "=" };
    format!("{field} {op} {}", bp.pred)
}

fn format_field_pred(pred: &FieldPredicate) -> String {
    if let Some(s) = format_tier0_field_pred(pred) {
        return s;
    }
    match pred {
        FieldPredicate::ClusterSize(np) => format_numeric_pred("cluster_size", np),
        FieldPredicate::CentroidLen(np) => format_numeric_pred("centroid_len", np),
        FieldPredicate::ConservedPct(np) => format_numeric_pred("conserved_pct", np),
        FieldPredicate::SeqLen(np) => format_numeric_pred("len", np),
        FieldPredicate::PctId(np) => format_numeric_pred("pct_id", np),
        FieldPredicate::Cov(np) => format_numeric_pred("cov", np),
        FieldPredicate::IsCentroid(bp) => format_bool_pred("is_centroid", *bp),
        FieldPredicate::StructureSource { sources, polarity } => {
            let names: Vec<&str> = sources.iter().map(|s| s.as_str()).collect();
            format_dsl_str_list("source", &names, *polarity)
        }
        FieldPredicate::StructureLicense { licenses, polarity } => {
            let names: Vec<&str> = licenses.iter().map(|l| license_kind_dsl_name(*l)).collect();
            format_dsl_str_list("license", &names, *polarity)
        }
        FieldPredicate::StructureCofactor {
            cofactors,
            wildcard_any,
            polarity,
        } => {
            if *wildcard_any {
                let op = if matches!(polarity, PredicatePolarity::Negated) {
                    "!="
                } else {
                    "="
                };
                format!("cofactor {op} '*'")
            } else {
                let names: Vec<&str> = cofactors
                    .iter()
                    .map(pvault_core::types::CofactorCode::as_str)
                    .collect();
                format_dsl_str_list("cofactor", &names, *polarity)
            }
        }
        FieldPredicate::Structure3diMotif { raw, polarity, .. } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!="
            } else {
                "="
            };
            format!("motif_3di {op} {}", format_dsl_single_quoted(raw))
        }
        FieldPredicate::Structure3d { metric, pred } => format_structure3d_pred(*metric, pred),
        FieldPredicate::StructureConstellation { raw, polarity, .. } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!="
            } else {
                "="
            };
            format!("triad {op} {}", format_dsl_single_quoted(raw))
        }
        FieldPredicate::Biophysics1d { metric, pred } => {
            format_numeric_pred(biophysics_metric_dsl_name(*metric), pred)
        }
        FieldPredicate::TmHelices(np) => format_numeric_pred("tm_helices", np),
        FieldPredicate::HasSignalPeptide(bp) => format_bool_pred("has_signal_peptide", *bp),
        FieldPredicate::CoiledCoils(np) => format_numeric_pred("coiled_coils", np),
        FieldPredicate::LongestIdr(np) => format_numeric_pred("longest_idr", np),
        FieldPredicate::HasIntactNTerm(bp) => format_bool_pred("has_intact_n_term", *bp),
        FieldPredicate::HasIntactCTerm(bp) => format_bool_pred("has_intact_c_term", *bp),
        FieldPredicate::TerminalBiophysics(tp) => format_polarized_numeric_pred(
            &format!(
                "{}({})",
                terminal_biophys_dsl_name(tp.terminus, tp.metric),
                tp.window_len
            ),
            &tp.bounds,
            tp.polarity,
        ),
        FieldPredicate::PrositeMotif { raw, polarity, .. } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!="
            } else {
                "="
            };
            format!("motif {op} {}", format_dsl_single_quoted(raw))
        }
        _ => String::new(),
    }
}

fn format_clade_selector_literal(sel: &pvault_storage::taxonomy::CladeSelector) -> String {
    match sel {
        pvault_storage::taxonomy::CladeSelector::ByTaxId(tid) => tid.get().to_string(),
        pvault_storage::taxonomy::CladeSelector::ByName(name) => format_dsl_single_quoted(name),
    }
}

fn format_tier0_field_pred(pred: &FieldPredicate) -> Option<String> {
    let s = match pred {
        FieldPredicate::TaxId(np) => format_numeric_pred("tax_id", np),
        FieldPredicate::Clade {
            selectors,
            polarity,
        } => {
            let is_neg = matches!(polarity, PredicatePolarity::Negated);
            if selectors.is_empty() {
                if is_neg { "ALL" } else { "FALSE" }.to_owned()
            } else if let [single] = selectors.as_slice() {
                let op = if is_neg { "!=" } else { "=" };
                format!("clade {op} {}", format_clade_selector_literal(single))
            } else {
                let op = if is_neg { "NOT IN" } else { "IN" };
                let items: Vec<String> = selectors
                    .iter()
                    .map(format_clade_selector_literal)
                    .collect();
                format!("clade {op} ({})", items.join(", "))
            }
        }
        FieldPredicate::Species(sp) => format_string_pred("species", sp),
        FieldPredicate::FamilyId(np) => format_numeric_pred("family_id", np),
        FieldPredicate::FamilyName(sp) => format_string_pred("family", sp),
        FieldPredicate::ClusterId(np) => format_numeric_pred("cluster_id", np),
        FieldPredicate::SeqId(np) => format_numeric_pred("seq_id", np),
        FieldPredicate::Accession(sp) => format_string_pred("accession", sp),
        FieldPredicate::Gene(sp) => format_string_pred("gene", sp),
        FieldPredicate::Pe(np) => format_numeric_pred("pe", np),
        FieldPredicate::Reviewed(bp) => format_bool_pred("reviewed", *bp),
        FieldPredicate::Has3d(cf) => format_bool_pred(
            "has_3d",
            BoolPredicate::new(cf.pred == ConformationFilter::With3dEnsemble, cf.polarity),
        ),
        FieldPredicate::ChainCount(np) => format_numeric_pred("chain_count", np),
        FieldPredicate::Tier { tiers, polarity } => {
            let names: Vec<&str> = tiers.iter().map(|t| t.as_str()).collect();
            format_dsl_str_list("tier", &names, *polarity)
        }
        FieldPredicate::Description(sp) => format_string_pred("description", sp),
        FieldPredicate::DescriptionFused(fp) => {
            let parts: Vec<String> = fp
                .preds
                .iter()
                .map(|sp| format_string_pred("description", sp))
                .collect();
            if parts.len() > 1 {
                format!("({})", parts.join(" AND "))
            } else {
                parts.into_iter().next().unwrap_or_else(|| "ALL".to_owned())
            }
        }
        FieldPredicate::DomainArch(arch) => {
            let op = if matches!(arch.polarity, PredicatePolarity::Negated) {
                "!="
            } else {
                "="
            };
            format!("arch {op} {}", format_dsl_single_quoted(&arch.raw))
        }
        FieldPredicate::Ec(sp) => format_string_pred("ec", sp),
        FieldPredicate::Location {
            locations,
            polarity,
        } => {
            let names: Vec<&str> = locations.iter().map(|l| l.as_str()).collect();
            format_dsl_str_list("location", &names, *polarity)
        }
        _ => return None,
    };
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::service::{
        QueryStatementExecOptions, QueryStatementOutcome, VaultCatalog, VaultService,
        federated_explain_filter_metadata,
    };
    use pvault_core::types::{
        CanonicalSpan0, ExperimentalResolution, Residue, StructureSource, TaxId,
    };
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};
    use pvault_test_utils::create_small_test_vault;
    use roaring::RoaringBitmap;
    use std::sync::Arc;

    fn build_tiny_test_p3d(
        dir: &std::path::Path,
    ) -> anyhow::Result<Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
        let p3d_path = dir.join("structures.p3d");
        let mut writer = StructureVaultWriter::new().with_spool_dir(dir);
        let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
        let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
        let state0_frame =
            pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
        writer.add_chain(P3dChainInput {
            accession: "P_PRED_HI".to_owned(),
            secondary_accession: None,
            description: "High pLDDT predicted chain".to_owned(),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, 20).expect("span"),
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 94,
            col1_worst_quality_q: 88,
            residues: residues.clone(),
            states_3di: states_3di.clone(),
            state0_frame: state0_frame.clone(),
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
        writer.add_chain(P3dChainInput {
            accession: "P_EXP_180".to_owned(),
            secondary_accession: None,
            description: "1.8 A experimental chain".to_owned(),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, 20).expect("span"),
            resolution: ExperimentalResolution::from_angstroms(1.8),
            source: StructureSource::WwPdb,
            col0_quality_q: 32,
            col1_worst_quality_q: 40,
            residues,
            states_3di,
            state0_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
        writer.finish(&p3d_path)?;
        Ok(Arc::new(StructureVaultReader::open_path(&p3d_path)?))
    }

    #[test]
    fn test_explain_motif_concise_and_pass12_mode_and_hidden_buckets() -> anyhow::Result<()> {
        let (tmp, reader) = create_small_test_vault("pvault_explain_fixes")?;
        let p3d = build_tiny_test_p3d(tmp.path())?;
        let svc = VaultService::new(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));

        // 1. Motif in FusedAndPlan uses concise raw string (never ShiftOrAutomaton Debug dump)
        let motif_spec =
            MetadataFilterSpec::parse_where(Some("motif = 'H-R-D-L-K-x-x-N' AND len >= 5"))?;
        let motif_plan = svc.explain_filter_metadata(&motif_spec, Some("test"), None);
        let fused = motif_plan.fused_and.as_ref().expect("fused_and");
        assert!(
            fused
                .passes
                .pass3a_motifs_and_terminal
                .iter()
                .any(|s| s == "motif = 'H-R-D-L-K-x-x-N'"),
            "Expected concise motif string, got {:?}",
            fused.passes.pass3a_motifs_and_terminal
        );
        let dbg_str = format!("{motif_plan:?}");
        assert!(!dbg_str.contains("ShiftOrAutomaton"));
        assert!(!dbg_str.contains("PrositePattern"));
        assert!(!dbg_str.contains("masks:"));

        // 2. SkippedForCentroidMotif only when Pass 0 does not populate `running`
        let pure_cm_spec =
            MetadataFilterSpec::parse_where(Some("is_centroid = true AND motif = 'A-C-D'"))?;
        let pure_cm = svc.explain_filter_metadata(&pure_cm_spec, Some("test"), None);
        assert_eq!(
            pure_cm.fused_and.as_ref().map(|f| f.pass12_mode),
            Some(ExplainPass12Mode::SkippedForCentroidMotif)
        );
        let tier0_cm_spec = MetadataFilterSpec::parse_where(Some(
            "tax_id = 9606 AND is_centroid = true AND motif = 'A-C-D'",
        ))?;
        let tier0_cm = svc.explain_filter_metadata(&tier0_cm_spec, Some("test"), None);
        assert_ne!(
            tier0_cm.fused_and.as_ref().map(|f| f.pass12_mode),
            Some(ExplainPass12Mode::SkippedForCentroidMotif)
        );

        // 3. All 6 previously hidden predicate buckets appear in fused_and.passes
        let buckets_spec = MetadataFilterSpec::parse_where(Some(
            "has_3d = true AND triad = 'S-H:2.5..5.5, H-D:2.5..5.0' AND chain(plddt >= 80.0 AND resolution <= 2.0) AND (gravy < 0.0 OR pi >= 7.0) AND tm_helices = 16 AND coiled_coils = 8 AND longest_idr = 300",
        ))?;
        let buckets_plan = svc.explain_filter_metadata(&buckets_spec, Some("test"), None);
        let passes = &buckets_plan.fused_and.as_ref().expect("fused_and").passes;
        assert!(passes.pass3b_p3d.iter().any(|s| s == "has_3d = true"));
        assert!(passes.pass3b_p3d.iter().any(|s| s.starts_with("triad = '")));
        assert!(passes.pass3b_p3d.iter().any(|s| s.starts_with("chain(")));
        assert!(
            passes
                .pass3a_motifs_and_terminal
                .iter()
                .any(|s| s.contains("tm_helices"))
        );
        assert!(
            passes
                .pass3a_motifs_and_terminal
                .iter()
                .any(|s| s.contains("coiled_coils"))
        );
        assert!(
            passes
                .pass3a_motifs_and_terminal
                .iter()
                .any(|s| s.contains("longest_idr"))
        );
        assert!(
            passes
                .pass3a_motifs_and_terminal
                .iter()
                .any(|s| s.contains("OR"))
        );

        // 4. Virtual-tier universe_mask reports effective_universe_seqs for num_seqs
        let mut tier_mask = RoaringBitmap::new();
        tier_mask.insert(0);
        let mut masked_svc = svc;
        masked_svc.universe_mask_len = Some(tier_mask.len());
        masked_svc.universe_mask = Some(Arc::new(tier_mask));
        let masked_plan = masked_svc.explain_filter_metadata(
            &MetadataFilterSpec::parse_where(Some("len >= 1"))?,
            Some("pfam_a_seed"),
            None,
        );
        assert_eq!(masked_plan.num_seqs, 1);
        Ok(())
    }

    #[test]
    fn test_explain_or_topk_federated_p3d_and_query_statement() -> anyhow::Result<()> {
        let (tmp, reader) = create_small_test_vault("pvault_explain_fed_qstmt")?;
        let p3d = build_tiny_test_p3d(tmp.path())?;
        let svc = VaultService::new(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));

        // 5. or_top_k_pushdown_eligible is governed by ExplainExecutionMode, NOT FilterHistogramPolicy
        let or_expr =
            FilterExpr::parse("(gravy >= 0.5 AND cys = 0) OR (gravy <= -0.5 AND len >= 5)")?;
        let summary_skip_hist_page = FilterPageRequest::new(0, 10, FilterSortOrder::GravyDesc)
            .with_histograms(crate::dsl::FilterHistogramPolicy::SkipHistograms)
            .with_explain_mode(crate::dsl::ExplainExecutionMode::SummaryWithCounts);
        let export_page = summary_skip_hist_page
            .with_explain_mode(crate::dsl::ExplainExecutionMode::SummaryFreeExport);
        let summary_plan = svc.explain_filter_metadata(
            &MetadataFilterSpec::new(or_expr.clone()).with_page(summary_skip_hist_page),
            Some("test"),
            None,
        );
        let export_plan = svc.explain_filter_metadata(
            &MetadataFilterSpec::new(or_expr.clone()).with_page(export_page),
            Some("test"),
            None,
        );
        assert_eq!(
            summary_plan
                .sort_plan
                .as_ref()
                .map(|s| s.or_top_k_pushdown_eligible),
            Some(false)
        );
        assert_eq!(
            export_plan
                .sort_plan
                .as_ref()
                .map(|s| s.or_top_k_pushdown_eligible),
            Some(true)
        );
        let cluster_plan = svc.explain_filter_metadata_with_mode(
            &MetadataFilterSpec::new(or_expr).with_page(export_page),
            Some("test"),
            None,
            QueryExplainTargetMode::ClustersGrouped(
                crate::dsl::FilterClusterSortOrder::MatchedMembersDesc,
            ),
        );
        let cluster_sort_plan = cluster_plan.sort_plan.as_ref().expect("cluster sort_plan");
        assert_eq!(cluster_sort_plan.sort_chain, "matched_members_desc");
        assert!(!cluster_sort_plan.uses_stratified_hist256);
        assert!(!cluster_sort_plan.or_top_k_pushdown_eligible);
        assert!(cluster_sort_plan.tightened_sort_bounds.is_none());

        // 6. Dedicated FROM structures EXPLAIN
        let p3d_plan = build_p3d_chain_explain_plan(
            &p3d,
            &MetadataFilterSpec::parse_where(Some("plddt >= 80.0"))?
                .with_page(FilterPageRequest::new(0, 10, FilterSortOrder::PlddtDesc)),
            Some("plddt >= 80.0"),
        );
        assert_eq!(p3d_plan.vault.as_deref(), Some("structures"));
        assert_eq!(p3d_plan.num_seqs, 2);
        assert_eq!(p3d_plan.num_clusters, 0);
        assert_eq!(
            p3d_plan.top_level_strategy,
            ExplainTopLevelStrategy::P3dChainUniverse
        );
        assert!(p3d_plan.fused_and.is_none());
        assert_eq!(
            p3d_plan
                .sort_plan
                .as_ref()
                .map(|s| s.or_top_k_pushdown_eligible),
            Some(false)
        );

        let p3d_empty = build_p3d_chain_explain_plan(
            &p3d,
            &MetadataFilterSpec::parse_where(Some("has_3d = false"))?,
            Some("has_3d = false"),
        );
        assert!(p3d_empty.short_circuited_empty);
        assert_eq!(p3d_empty.top_level_strategy, ExplainTopLevelStrategy::Empty);

        // 7. Federated EXPLAIN omits Vault #0 fused_and and stays consistent when Vault #0 is empty
        let empty_mask = Arc::new(RoaringBitmap::new());
        let mut svc_v0 =
            VaultService::new(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));
        svc_v0.universe_mask_len = Some(0);
        svc_v0.universe_mask = Some(empty_mask);
        let svc_v1 = VaultService::new(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));
        let fed_services = vec![("v0", svc_v0), ("v1", svc_v1)];
        let fed_plan = federated_explain_filter_metadata(
            &fed_services,
            Some("v0,v1"),
            &MetadataFilterSpec::parse_where(Some("len >= 5 AND gravy < 5.0"))?
                .with_page(export_page),
            Some("len >= 5 AND gravy < 5.0"),
        )?;
        assert!(fed_plan.fused_and.is_none());
        assert_eq!(fed_plan.federated_vaults.len(), 2);
        assert_eq!(fed_plan.p3d_num_chains, 2);
        assert!(!fed_plan.short_circuited_empty);
        assert_ne!(fed_plan.top_level_strategy, ExplainTopLevelStrategy::Empty);
        Ok(())
    }

    #[test]
    fn test_catalog_execute_query_statement_structures_and_union() -> anyhow::Result<()> {
        let (tmp, reader) = create_small_test_vault("pvault_exec_qstmt")?;
        let p3d = build_tiny_test_p3d(tmp.path())?;
        let svc = VaultService::new(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));

        let mut catalog = VaultCatalog::new("v0", svc.clone());
        catalog.insert_named_vault("v0", svc.clone());
        catalog.insert_named_vault("v1", svc);
        let out_struct = catalog.execute_query_statement(
            "FROM structures WHERE source = 'wwpdb' ORDER BY resolution_asc LIMIT 5 SELECT accession, resolution",
            QueryStatementExecOptions::default(),
        )?;
        let QueryStatementOutcome::Structures(rep) = out_struct else {
            panic!("expected Structures outcome");
        };
        assert_eq!(rep.matched_chain_count, 1);
        assert_eq!(rep.chains.len(), 1);
        assert_eq!(rep.chains[0].accession, "P_EXP_180");
        assert_eq!(
            rep.selected_columns.as_deref(),
            Some(&["accession".to_owned(), "resolution".to_owned()][..])
        );

        let out_union = catalog.execute_query_statement(
            "FROM v0 UNION v1 WHERE len >= 1 ORDER BY len_desc LIMIT 3",
            QueryStatementExecOptions::default(),
        )?;
        assert!(matches!(out_union, QueryStatementOutcome::Vaults(_)));

        Ok(())
    }

    #[test]
    fn test_explain_canonical_lowercase_biophys_and_p3d_protein_contradiction() -> anyhow::Result<()>
    {
        let (tmp, reader) = create_small_test_vault("pvault_explain_canonical")?;
        let p3d = build_tiny_test_p3d(tmp.path())?;
        let svc = VaultService::new(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));

        let spec = MetadataFilterSpec::parse_where(Some(
            "gravy < 0.0 AND pi >= 5.0 AND charge <= 2.0 AND mw >= 1000 AND a280_01pct >= 0.5 AND fcr <= 0.4 AND max_hydro_19 <= 1.6 AND n_term_gravy(20) >= 0.1 AND c_term_charge(16) <= 1.0",
        ))?;
        let plan = svc.explain_filter_metadata(&spec, Some("test"), None);
        let fused = plan.fused_and.as_ref().expect("fused_and");
        let all_rendered: Vec<&str> = fused
            .passes
            .pass2_3a_biophys_1d
            .iter()
            .map(|p| p.metric.as_str())
            .chain(
                fused
                    .passes
                    .pass3a_motifs_and_terminal
                    .iter()
                    .map(String::as_str),
            )
            .collect();
        let joined = all_rendered.join(" | ");
        for expected in [
            "gravy",
            "pi",
            "charge",
            "mw",
            "a280_01pct",
            "fcr",
            "max_hydro_19",
            "n_term_gravy(20)",
            "c_term_charge(16)",
        ] {
            assert!(
                joined.contains(expected),
                "EXPLAIN missing canonical lowercase token `{expected}`: {joined}"
            );
        }
        for forbidden in [
            "IsoelectricPoint",
            "NetChargePh74",
            "MolecularWeightDa",
            "A280Extinction",
            "FractionCharged",
            "MaxHydropathy19",
            "Gravy(",
            "NetCharge(",
        ] {
            assert!(
                !joined.contains(forbidden),
                "EXPLAIN leaked Rust Debug token `{forbidden}`: {joined}"
            );
        }

        // Static contradiction parity on FROM structures under Option A (`INV-P3D-PROTEIN-AUTHORITY-6`):
        // `protein(has_3d = false)`, `protein(has_3d != true)`, `protein(NOT (has_3d = true))`, and
        // `protein(NOT (chain(ALL)))` are all identically unsatisfiable on `full_length_scope`,
        // while top-level `NOT protein(ALL)` remains non-empty (matches orphan + DomainSlice-only chains).
        for empty_q in [
            "protein(has_3d = false)",
            "protein(has_3d != true)",
            "protein(NOT (has_3d = true))",
            "protein(NOT (chain(ALL)))",
            "NOT (has_3d = true)",
            "has_3d != true",
        ] {
            let stmt =
                crate::dsl::QueryStatement::parse(&format!("FROM structures WHERE {empty_q}"))?;
            let p3d_plan = build_p3d_chain_explain_plan(
                &p3d,
                &MetadataFilterSpec::new(stmt.where_expr),
                Some(empty_q),
            );
            assert!(
                p3d_plan.short_circuited_empty,
                "`{empty_q}` should be statically marked empty"
            );
            assert_eq!(p3d_plan.top_level_strategy, ExplainTopLevelStrategy::Empty);
        }

        let not_prot_all = "NOT protein(ALL)";
        let stmt =
            crate::dsl::QueryStatement::parse(&format!("FROM structures WHERE {not_prot_all}"))?;
        let not_prot_plan = build_p3d_chain_explain_plan(
            &p3d,
            &MetadataFilterSpec::new(stmt.where_expr),
            Some(not_prot_all),
        );
        assert!(
            !not_prot_plan.short_circuited_empty,
            "`{not_prot_all}` must not be statically marked empty"
        );
        assert_eq!(
            not_prot_plan.top_level_strategy,
            ExplainTopLevelStrategy::P3dChainUniverse
        );
        Ok(())
    }

    #[test]
    fn test_explain_optimized_where_round_trips_all_67_fields() -> anyhow::Result<()> {
        let (tmp, reader) = create_small_test_vault("pvault_explain_rt67")?;
        let p3d = build_tiny_test_p3d(tmp.path())?;
        let svc = VaultService::new(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));

        let queries = [
            "tax_id = 9606 AND tax_id != 10090 AND tax_id IN (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)",
            "clade = 40674 AND clade != 'Bacteria' AND clade IN (40674, 'Mammalia', 2)",
            "species = 'Homo sapiens' AND species ^= 'Homo' AND species ENDS_WITH '100%*x' AND species ~= 'sap' AND species = '*'",
            "family_id = 0 AND family_id BETWEEN 0 AND 5",
            "family = 'PF00069' AND family IN ('PF00001', 'PF00002', 'PF00003', 'PF00004', 'PF00005', 'PF00006', 'PF00007')",
            "cluster_id = 0 AND cluster_id != 1",
            "seq_id = 0 AND seq_id BETWEEN 0 AND 10",
            "accession = 'P00533' AND accession ^= 'P00' AND accession != 'Q99999'",
            "gene = 'TP53' AND gene != 'MDM2' AND gene = '*'",
            "description ~= 'kinase' AND description ~= 'receptor' AND description != 'it''s_fragment'",
            "pe <= 2 AND reviewed = true AND has_3d = true AND chain_count >= 1",
            "tier IN ('seed', 'full') AND tier != 'full'",
            "arch = 'SH2~SH3~Pkinase' AND arch != 'WD40'",
            "ec = '2.4.1.-' AND ec ^= '2.4.'",
            "location IN ('cytoplasm', 'nucleus') AND location != 'secreted'",
            "cluster_size >= 1 AND centroid_len BETWEEN 10 AND 500 AND conserved_pct >= 10.0",
            "len BETWEEN 10 AND 500 AND pct_id >= 50 AND cov >= 80 AND is_centroid = true",
            "pi BETWEEN 5.0 AND 8.0 AND charge <= 5.0 AND gravy >= -2.0 AND cys <= 10 AND cys_pct <= 10.0",
            "aromatic_pct >= 1.0 AND trp_tyr >= 0 AND seq_entropy >= 1.0 AND mw BETWEEN 1000.0 AND 90000.0",
            "aliphatic_index >= 20.0 AND pro <= 50 AND pro_pct <= 50.0 AND a280_01pct >= 0.1 AND fcr <= 0.8 AND max_hydro_19 <= 3.0",
            "tm_helices = 0 AND has_signal_peptide = false AND coiled_coils = 0 AND longest_idr <= 50",
            "has_intact_n_term = true AND has_intact_c_term = true AND motif = 'A-C-D' AND motif != 'W-W-W'",
            "n_term_gravy(10) >= -2.0 AND c_term_gravy(10) <= 2.0 AND n_term_charge(10) >= -5.0 AND c_term_charge(10) <= 5.0",
            "plddt >= 70.0 AND min_plddt >= 50.0 AND b_factor <= 40.0 AND max_b_factor <= 60.0 AND resolution <= 2.5",
            "source IN ('pdb100', 'afdb_swissprot') AND license IN ('cc0', 'cc-by-4.0') AND cofactor IN ('ZN', 'MG') AND cofactor != '*'",
            "conformations >= 2 AND helix_pct >= 10.0 AND sheet_pct <= 80.0 AND coil_pct <= 90.0 AND motif_3di = 'D-P-x(2)-T'",
            "hinge_residues >= 1 AND hinge_rmsd >= 0.5 AND triad = 'S-H:2.5..5.5, H-D:2.5..5.0'",
            "ABS(resolution - 2.0) <= 3.0 AND ABS(plddt - 95.0) < 10.0 AND ABS(b_factor - 10.0) < 10.0 AND ABS(conformations - 2.5) <= 1.0",
            "ABS(resolution - 2.0) < 0.1 AND chain(ABS(resolution - 2.0) < 0.1)",
            "clusters_of(tax_id = 9606) AND protein(plddt >= 80.0) AND chain(source = 'pdb100' AND resolution <= 2.0)",
            "mw > 50000 AND mw < 40000",
            "ALL",
        ];

        for q in queries {
            let spec = MetadataFilterSpec::parse_where(Some(q))
                .unwrap_or_else(|e| panic!("initial parse `{q}` failed: {e}"));
            let formatted_raw = format_filter_expr(&spec.expr);
            FilterExpr::parse(&formatted_raw).unwrap_or_else(|e| {
                panic!("round-trip format_filter_expr(`{q}`) -> `{formatted_raw}` failed: {e}")
            });
            let plan = svc.explain_filter_metadata(&spec, Some("test"), None);
            FilterExpr::parse(&plan.optimized_where).unwrap_or_else(|e| {
                panic!(
                    "round-trip optimized_where(`{q}`) -> `{}` failed: {e}",
                    plan.optimized_where
                )
            });
            for forbidden in [
                "TaxId(",
                "ClusterId(",
                "SeqId(",
                "Percentage(",
                "CofactorCode(",
                "WwPdb",
                "Cc0PublicDomain",
                "Cytoplasm",
                "constellation =",
                "selector(s)",
                "step(s)",
                "description_fused(",
                "... +",
            ] {
                assert!(
                    !plan.optimized_where.contains(forbidden),
                    "optimized_where leaked `{forbidden}` for `{q}`: {}",
                    plan.optimized_where
                );
            }
        }

        let suf_expr = FilterExpr::parse("description ENDS_WITH '100%'")?;
        let suf_fmt = format_filter_expr(&suf_expr);
        assert_eq!(suf_fmt, "description ENDS_WITH '100%'");
        assert_eq!(FilterExpr::parse(&suf_fmt)?, suf_expr);

        assert_open_abs_explain_roundtrip()?;
        Ok(())
    }

    fn assert_open_abs_explain_roundtrip() -> anyhow::Result<()> {
        let open_res_raw = FilterExpr::parse("ABS(resolution - 2.0) < 0.25")?;
        let open_res_raw_fmt = format_filter_expr(&open_res_raw);
        assert_eq!(open_res_raw_fmt, "ABS(resolution - 2.0) < 0.25");
        assert_eq!(FilterExpr::parse(&open_res_raw_fmt)?, open_res_raw);

        let open_res_opt = crate::dsl::optimize_filter_expr(&open_res_raw).expr;
        let open_res_opt_fmt = format_filter_expr(&open_res_opt);
        assert!(
            open_res_opt_fmt.starts_with("resolution IN (") && !open_res_opt_fmt.contains("chain("),
            "expected atomic open IN interval without chain wrapper, got {open_res_opt_fmt}"
        );
        assert_eq!(FilterExpr::parse(&open_res_opt_fmt)?, open_res_opt);

        let non_dyadic_opt =
            crate::dsl::optimize_filter_expr(&FilterExpr::parse("ABS(resolution - 2.0) < 0.1")?)
                .expr;
        assert_eq!(
            FilterExpr::parse(&format_filter_expr(&non_dyadic_opt))?,
            non_dyadic_opt
        );

        let chain_open_raw = FilterExpr::parse("chain(ABS(resolution - 2.0) < 0.25)")?;
        let chain_open_opt = crate::dsl::optimize_filter_expr(&chain_open_raw).expr;
        let chain_open_fmt = format_filter_expr(&chain_open_opt);
        assert!(
            chain_open_fmt.starts_with("chain(resolution IN (")
                && !chain_open_fmt.contains("chain(chain("),
            "{chain_open_fmt}"
        );
        assert_eq!(FilterExpr::parse(&chain_open_fmt)?, chain_open_opt);
        Ok(())
    }

    #[test]
    fn test_explain_multichain_atomicity_and_orphan_conserved_pct_abs() -> anyhow::Result<()> {
        let mc_dir = tempfile::tempdir()?;
        let mc_p3d_path = mc_dir.path().join("mc.p3d");
        let mut pw = StructureVaultWriter::new().with_spool_dir(mc_dir.path());
        let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
        let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
        let state0_frame =
            pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
        for res_a in [1.5f32, 2.5f32] {
            pw.add_chain(P3dChainInput {
                accession: "MULTI_RES".to_owned(),
                secondary_accession: None,
                description: "multi chain res".to_owned(),
                tax_id: TaxId::new(9606),
                span: CanonicalSpan0::from_raw(0, 20).expect("span"),
                resolution: ExperimentalResolution::from_angstroms(res_a),
                source: StructureSource::WwPdb,
                col0_quality_q: 30,
                col1_worst_quality_q: 40,
                residues: residues.clone(),
                states_3di: states_3di.clone(),
                state0_frame: state0_frame.clone(),
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })?;
        }
        pw.finish(&mc_p3d_path)?;
        let mc_p3d = Arc::new(StructureVaultReader::open_path(&mc_p3d_path)?);
        let sto = "# STOCKHOLM 1.0\n#=GF ID MultiRes\n#=GF AC PF99001.1\nMULTI_RES ACDEFGHIKLMNPQRSTVWY\n//\n";
        let mc_vpath = mc_dir.path().join("mc.pvault");
        let mut vw =
            pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        pvault_ingest::stockholm::parse_stockholm_stream(
            std::io::Cursor::new(sto.as_bytes()),
            |c| vw.add_cluster(c),
        )?;
        vw.finish(&mc_vpath)?;
        let mc_reader = Arc::new(pvault_storage::reader::VaultReader::open(
            pvault_storage::backend::LocalMmapStorage::open(&mc_vpath)?,
        )?);
        let mc_svc = VaultService::new(mc_reader).with_structure_vault(mc_p3d);
        mc_svc.rebuild_and_save_p3d_join_sidecar()?;
        mc_svc.load_prebuilt_p3d_join_sidecar()?;

        let open_res = FilterExpr::parse("ABS(resolution - 2.0) < 0.1")?;
        let open_res_fmt = format_filter_expr(&open_res);
        let open_res_opt = crate::dsl::optimize_filter_expr(&open_res).expr;
        let open_res_opt_fmt = format_filter_expr(&open_res_opt);
        let bm_orig = mc_svc.evaluate_filter_expr(&open_res)?;
        let bm_rt = mc_svc.evaluate_filter_expr(&FilterExpr::parse(&open_res_fmt)?)?;
        let bm_opt_rt = mc_svc.evaluate_filter_expr(&FilterExpr::parse(&open_res_opt_fmt)?)?;
        assert!(bm_orig.is_empty());
        assert_eq!(bm_orig, bm_rt);
        assert_eq!(bm_orig, bm_opt_rt);

        let orphan_p3d = mc_svc.structure_vault().expect("p3d");
        let mut orphan_rel: Vec<&VaultService<pvault_storage::backend::LocalMmapStorage>> =
            Vec::new();
        for q in [
            "ABS(conserved_pct - 50.0) <= 50.0",
            "ABS(conserved_pct - 50.0) <= 60.0",
            "conserved_pct BETWEEN 0.0 AND 100.0",
        ] {
            assert!(
                crate::service::eval_p3d_chain_filter_expr(
                    orphan_p3d,
                    &orphan_rel,
                    &FilterExpr::parse(q)?,
                )?
                .is_empty()
            );
        }
        orphan_rel.push(&mc_svc);
        let c50 = crate::service::eval_p3d_chain_filter_expr(
            orphan_p3d,
            &orphan_rel,
            &FilterExpr::parse("ABS(conserved_pct - 50.0) <= 50.0")?,
        )?;
        let c60 = crate::service::eval_p3d_chain_filter_expr(
            orphan_p3d,
            &orphan_rel,
            &FilterExpr::parse("ABS(conserved_pct - 50.0) <= 60.0")?,
        )?;
        let c_bet = crate::service::eval_p3d_chain_filter_expr(
            orphan_p3d,
            &orphan_rel,
            &FilterExpr::parse("conserved_pct BETWEEN 0.0 AND 100.0")?,
        )?;
        assert_eq!(c50, c_bet);
        assert_eq!(c60, c_bet);
        assert_eq!(c50.len(), 2);
        Ok(())
    }

    #[test]
    fn test_l1_explain_hist256_accuracy() -> anyhow::Result<()> {
        let (_vtmp, reader) = create_small_test_vault("explain_l1")?;
        let svc = VaultService::new(reader);

        // 1. `uses_stratified_hist256`: true on single-key gravy_asc; false on multi-key,
        // residue-pct (cys_pct/pro_pct), PVOVF1 overflow sort (when has_pvovf1), LIMIT 0, and Empty.
        let single_gravy =
            svc.explain_filter_metadata(
                &MetadataFilterSpec::parse_where(Some("len >= 10"))?
                    .with_page(FilterPageRequest::new(0, 10, FilterSortOrder::GravyAsc)),
                Some("test"),
                None,
            );
        assert_eq!(
            single_gravy
                .sort_plan
                .as_ref()
                .map(|s| s.uses_stratified_hist256),
            Some(true)
        );

        let multi_key_chain =
            crate::dsl::FilterSortChain::parse_str("gravy_asc,len_asc").expect("chain");
        let multi_key = svc.explain_filter_metadata(
            &MetadataFilterSpec::parse_where(Some("len >= 10"))?.with_page(
                FilterPageRequest::new(0, 10, FilterSortOrder::GravyAsc)
                    .with_sort_chain(multi_key_chain),
            ),
            Some("test"),
            None,
        );
        assert_eq!(
            multi_key
                .sort_plan
                .as_ref()
                .map(|s| s.uses_stratified_hist256),
            Some(false)
        );

        let cys_pct_sort =
            svc.explain_filter_metadata(
                &MetadataFilterSpec::parse_where(Some("len >= 10"))?
                    .with_page(FilterPageRequest::new(0, 10, FilterSortOrder::CysPctDesc)),
                Some("test"),
                None,
            );
        assert_eq!(
            cys_pct_sort
                .sort_plan
                .as_ref()
                .map(|s| s.uses_stratified_hist256),
            Some(false)
        );

        let limit0_sort =
            svc.explain_filter_metadata(
                &MetadataFilterSpec::parse_where(Some("len >= 10"))?
                    .with_page(FilterPageRequest::new(0, 0, FilterSortOrder::GravyAsc)),
                Some("test"),
                None,
            );
        assert_eq!(
            limit0_sort
                .sort_plan
                .as_ref()
                .map(|s| s.uses_stratified_hist256),
            Some(false)
        );

        let empty_sort = svc.explain_filter_metadata(
            &MetadataFilterSpec::parse_where(Some("len > 100 AND len < 50"))?
                .with_page(FilterPageRequest::new(0, 10, FilterSortOrder::GravyAsc)),
            Some("test"),
            None,
        );
        assert!(empty_sort.short_circuited_empty);
        assert_eq!(
            empty_sort
                .sort_plan
                .as_ref()
                .map(|s| s.uses_stratified_hist256),
            Some(false)
        );

        // Directly verify PVOVF1 overflow sort bypass on build_sort_plan
        let pvovf1_plan = build_sort_plan(
            FilterPageRequest::new(0, 10, FilterSortOrder::CysCountDesc),
            &FilterExpr::All,
            QueryExplainTargetMode::SequencesSummaryWithCounts,
            SortExplainCaps {
                has_soa_biophys: true,
                has_pvovf1: true,
                allow_or_top_k_pushdown: true,
            },
            ExplainEmptyStatus::NonEmpty,
        )
        .expect("sort plan");
        assert!(!pvovf1_plan.uses_stratified_hist256);
        Ok(())
    }

    #[test]
    fn test_l1_explain_snake_case_termini_and_and_tautology() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let (_vtmp, reader) = create_small_test_vault("explain_l1_term")?;
        let svc = VaultService::new(reader);

        // 2. Canonical snake_case intact-termini names in `pass2_3a_biophys_1d`
        let term_plan = svc.explain_filter_metadata(
            &MetadataFilterSpec::parse_where(Some(
                "has_intact_n_term = true AND has_intact_c_term = true AND len >= 10",
            ))?,
            Some("test"),
            None,
        );
        let metrics: Vec<&str> = term_plan
            .fused_and
            .as_ref()
            .expect("fused_and")
            .passes
            .pass2_3a_biophys_1d
            .iter()
            .map(|p| p.metric.as_str())
            .collect();
        assert!(metrics.contains(&"has_intact_n_term"), "got {metrics:?}");
        assert!(metrics.contains(&"has_intact_c_term"), "got {metrics:?}");
        assert!(!metrics.contains(&"HasIntactNTerm"));
        assert!(!metrics.contains(&"HasIntactCTerm"));

        // 3. `expr_is_p3d_chain_tautology` recurses through `And` of tautologies
        let p3d = build_tiny_test_p3d(dir.path())?;
        let taut_neg = build_p3d_chain_explain_plan(
            &p3d,
            &MetadataFilterSpec::parse_where(Some("NOT (has_3d = true AND chain(len >= 0))"))?,
            None,
        );
        assert!(
            taut_neg.short_circuited_empty,
            "NOT (has_3d = true AND chain(len >= 0)) must short-circuit empty on FROM structures"
        );

        // 4. `ChainCount` (`1..=u32::MAX`) contradictions/tautologies on FROM structures vs `.pvault`
        for empty_q in [
            "chain_count = 0",
            "chain_count < 1",
            "chain_count IN (0..1)",
            "NOT (chain_count >= 1)",
            "NOT (chain_count != 0)",
            "protein(chain_count = 0)",
            "protein(NOT (chain_count >= 1))",
        ] {
            let plan = build_p3d_chain_explain_plan(
                &p3d,
                &MetadataFilterSpec::parse_where(Some(empty_q))?,
                Some(empty_q),
            );
            assert!(
                plan.short_circuited_empty,
                "FROM structures `{empty_q}` must report short_circuited_empty: true"
            );
            assert_eq!(plan.top_level_strategy, ExplainTopLevelStrategy::Empty);
        }
        for non_empty_q in [
            "NOT protein(chain_count >= 1)",
            "clusters_of(chain_count = 0)",
        ] {
            let plan = build_p3d_chain_explain_plan(
                &p3d,
                &MetadataFilterSpec::parse_where(Some(non_empty_q))?,
                Some(non_empty_q),
            );
            assert!(
                !plan.short_circuited_empty,
                "FROM structures `{non_empty_q}` must NOT report short_circuited_empty: true"
            );
        }
        for vault_non_empty in ["chain_count = 0", "protein(chain_count = 0)"] {
            let plan = svc.explain_filter_metadata(
                &MetadataFilterSpec::parse_where(Some(vault_non_empty))?,
                Some("test"),
                Some(vault_non_empty),
            );
            assert!(
                !plan.short_circuited_empty,
                ".pvault `{vault_non_empty}` must remain satisfiable"
            );
        }
        for all_q in ["len NOT IN (100..101)", "cys NOT IN (0..1)"] {
            let plan = build_p3d_chain_explain_plan(
                &p3d,
                &MetadataFilterSpec::parse_where(Some(all_q))?,
                Some(all_q),
            );
            assert_eq!(plan.optimized_where, "ALL");
            assert!(!plan.short_circuited_empty);
        }
        Ok(())
    }

    #[test]
    fn test_l1_explain_empty_ast_formatting_roundtrip() {
        // 4. Empty-vector AST formatting emits valid, semantically faithful, re-parseable DSL
        let cases: Vec<(FilterExpr, &str)> = vec![
            (FilterExpr::Or(vec![]), "FALSE"),
            (FilterExpr::And(vec![]), "ALL"),
            (FilterExpr::Not(Box::new(FilterExpr::And(vec![]))), "FALSE"),
            (FilterExpr::Not(Box::new(FilterExpr::Or(vec![]))), "ALL"),
            (
                FilterExpr::Pred(FieldPredicate::SeqLen(NumericPredicate::positive(
                    PositiveNumericPredicate::InSet { values: vec![] },
                ))),
                "FALSE",
            ),
            (
                FilterExpr::Pred(FieldPredicate::SeqLen(NumericPredicate::negated(
                    PositiveNumericPredicate::InSet { values: vec![] },
                ))),
                "ALL",
            ),
            (
                FilterExpr::Pred(FieldPredicate::Gene(StringMatchPredicate::InSet {
                    values: vec![],
                    polarity: PredicatePolarity::Positive,
                })),
                "FALSE",
            ),
            (
                FilterExpr::Pred(FieldPredicate::Gene(StringMatchPredicate::InSet {
                    values: vec![],
                    polarity: PredicatePolarity::Negated,
                })),
                "ALL",
            ),
            (
                FilterExpr::Pred(FieldPredicate::Clade {
                    selectors: vec![],
                    polarity: PredicatePolarity::Positive,
                }),
                "FALSE",
            ),
            (
                FilterExpr::Pred(FieldPredicate::Clade {
                    selectors: vec![],
                    polarity: PredicatePolarity::Negated,
                }),
                "ALL",
            ),
            (
                FilterExpr::Pred(FieldPredicate::StructureSource {
                    sources: vec![],
                    polarity: PredicatePolarity::Positive,
                }),
                "FALSE",
            ),
            (
                FilterExpr::Pred(FieldPredicate::StructureSource {
                    sources: vec![],
                    polarity: PredicatePolarity::Negated,
                }),
                "ALL",
            ),
        ];
        for (ast, expected) in cases {
            let formatted = format_filter_expr(&ast);
            assert_eq!(formatted, expected, "unexpected formatting for {ast:?}");
            assert!(
                FilterExpr::parse(&formatted).is_ok(),
                "formatted `{formatted}` must re-parse cleanly"
            );
        }
    }
}
