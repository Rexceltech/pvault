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
use serde::{Deserialize, Serialize};

use super::ast::{
    CompOp, ConformationFilter, FieldPredicate, FilterExpr, FilterPageRequest, FilterSortOrder,
    MAX_SORT_WINDOW, MetadataFilterSpec, NumericPredicate, PredicatePolarity, StringMatchPredicate,
};
use super::eval::fused::P3dPassSchedule;
use super::eval::fused::plan::{
    CentroidRoleFilter, ClusterBoundsStatus, FusedAndPlan, Tier0IndexAdvisor, Tier0SubCost,
    collect_and_conjuncts, estimate_tier0_expr_cardinality, is_complement_tier0_expr,
};
use super::eval::p3d_bridge::P3dPredicateSplit;
use super::eval::sort::{SortDomainBounds, biophys_column_for_sort};
use super::eval::{
    DslEval, DslVaultEnv, SelectivityContext, est_branch_selectivity_permille_with_ctx,
    or_branch_sort_key_with_ctx, or_eval_order_for_branches,
};
use super::optimizer::optimize_filter_expr_with_curated_sp;

/// Closed top-level execution strategy selected for a `WHERE` expression (`Option<T>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
}

const _: () = assert!(core::mem::size_of::<Option<ExplainTopLevelStrategy>>() == 1);

/// Cross-vault `.p3d` schedule selected by `FusedAndPlan` (`Option<T>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
pub struct ExplainBiophysPredDto {
    pub metric: String,
    pub est_survival_permille: u16,
    pub active_quantized_bins: u16,
    pub needs_seq_len: bool,
}

/// Explain summary for a Tier-0 predicate/expression.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplainTier0ExprDto {
    pub expr: String,
    pub sub_cost: ExplainTier0SubCost,
    pub is_complement: bool,
    pub cardinality_hint: u64,
}

/// Pass-by-pass breakdown for a `FusedAndPlan`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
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
pub struct ExplainOrBranchDto {
    pub expr: String,
    pub max_cost_tier: String,
    pub contains_prosite_motif: bool,
    pub est_survival_permille: u16,
}

/// Explain summary for the `ORDER BY` / Top-$K$ sort plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplainSortPlanDto {
    pub sort_chain: String,
    pub uses_stratified_hist256: bool,
    pub or_top_k_pushdown_eligible: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tightened_sort_bounds: Option<String>,
}

/// Complete `EXPLAIN` plan returned across CLI, MCP, Python SDK, and REST.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryExplainPlanDto {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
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
pub(crate) fn build_explain_plan<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
    svc: &E,
    vault_label: Option<&str>,
    spec: &MetadataFilterSpec,
    raw_where: Option<&str>,
) -> QueryExplainPlanDto {
    let reader = svc.reader();
    let num_seqs = u64::from(reader.metadata().num_seqs());
    let num_clusters = reader.index_view().header().num_clusters;
    let p3d_num_chains = svc
        .structure_vault()
        .map_or(0, |p3d| p3d.index_view().header().num_chains);

    let raw_str = raw_where
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| format_filter_expr(&spec.expr), str::to_owned);

    let opt_plan =
        optimize_filter_expr_with_curated_sp(&spec.expr, reader.has_curated_signal_peptide());
    let optimized_where = format_filter_expr(&opt_plan.expr);
    let inferred_len_bounds = opt_plan.inferred_len_bounds.map(|iv| [iv.min(), iv.max()]);

    let sort_plan = build_sort_plan(spec.page, &opt_plan.expr);

    if opt_plan.short_circuited_empty || matches!(opt_plan.expr, FilterExpr::Empty) {
        return QueryExplainPlanDto {
            vault: vault_label.map(str::to_owned),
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

    let (top_level_strategy, fused_and, or_branches) =
        classify_top_level_plan(svc, &opt_plan.expr, num_seqs, p3d_num_chains);

    QueryExplainPlanDto {
        vault: vault_label.map(str::to_owned),
        num_seqs,
        num_clusters,
        p3d_num_chains,
        raw_where: raw_str,
        optimized_where,
        short_circuited_empty: false,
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

fn classify_top_level_plan<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
    svc: &E,
    expr: &FilterExpr,
    num_seqs: u64,
    p3d_num_chains: u64,
) -> (
    ExplainTopLevelStrategy,
    Option<ExplainFusedAndDto>,
    Vec<ExplainOrBranchDto>,
) {
    if expr.is_centroid_subset() {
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
            let fused = build_fused_and_explain(svc, flat, num_seqs);
            (
                ExplainTopLevelStrategy::FusedAndPipeline,
                Some(fused),
                Vec::new(),
            )
        }
        FilterExpr::Pred(p) if p.eval_route() == super::ast::PredEvalRoute::FusedPipeline => {
            let fused = build_fused_and_explain(svc, vec![expr], num_seqs);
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
            let advisor =
                DslEval::new(svc).tier0_advisor_with_join(&view, svc.prebuilt_p3d_join_bitmaps());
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
        FilterExpr::Pred(FieldPredicate::Has3d(ConformationFilter::With3dEnsemble))
    ) || matches!(
        expr,
        FilterExpr::ClustersOf(inner)
            if matches!(
                inner.as_ref(),
                FilterExpr::Pred(FieldPredicate::Has3d(ConformationFilter::With3dEnsemble))
            )
    )
}

fn build_fused_and_explain<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
    svc: &E,
    flat: Vec<&FilterExpr>,
    num_seqs: u64,
) -> ExplainFusedAndDto {
    let eval = DslEval::new(svc);
    let reader = svc.reader();
    let stats = reader.column_stats();
    let view = reader.index_view();
    let priors = super::eval::vault_shape_priors(&view);
    let universe_seqs = eval.effective_universe_seqs(num_seqs);
    let advisor = eval.tier0_advisor_with_join(&view, svc.prebuilt_p3d_join_bitmaps());
    let plan = FusedAndPlan::from_flat_conjuncts_with_context(flat, Some(stats), Some(advisor));
    let (p3d_sched, has_large_p3d) =
        eval.choose_p3d_pass_schedule_for_explain(&plan, svc.universe_mask());
    let p3d_schedule = if plan.p3d_preds.is_empty() {
        ExplainP3dSchedule::None
    } else {
        match p3d_sched {
            P3dPassSchedule::StandardPass3B => ExplainP3dSchedule::StandardPass3B,
            P3dPassSchedule::HoistBeforePass12 => ExplainP3dSchedule::HoistBeforePass12,
            P3dPassSchedule::SeedAccInPass0ThenDefer => ExplainP3dSchedule::SeedAccInPass0ThenDefer,
        }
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

    let pass12_mode = if svc.universe_mask().is_none() && plan.is_pure_centroid_motif_scan() {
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
    let passes = populate_fused_passes(&plan, stats, Some(advisor));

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

fn collect_explain_biophys_1d_preds(
    plan: &FusedAndPlan<'_>,
    stats: &pvault_core::column_stats::VaultColumnStats,
) -> Vec<ExplainBiophysPredDto> {
    let mut out: Vec<ExplainBiophysPredDto> = plan
        .compiled_exact_biophys
        .iter()
        .map(|cp| ExplainBiophysPredDto {
            metric: format!("{:?}", cp.metric()),
            est_survival_permille: cp.est_survival_permille(Some(stats)),
            active_quantized_bins: cp.active_quantized_bins(),
            needs_seq_len: cp.needs_seq_len(),
        })
        .collect();
    let (req_n, req_c) = plan.termini_filter.as_reqs();
    if let Some(want_n) = req_n {
        out.push(ExplainBiophysPredDto {
            metric: "HasIntactNTerm".to_owned(),
            est_survival_permille: stats.estimate_intact_n_term_survival_permille(want_n),
            active_quantized_bins: 1,
            needs_seq_len: false,
        });
    }
    if let Some(want_c) = req_c {
        out.push(ExplainBiophysPredDto {
            metric: "HasIntactCTerm".to_owned(),
            est_survival_permille: stats.estimate_intact_c_term_survival_permille(want_c),
            active_quantized_bins: 1,
            needs_seq_len: false,
        });
    }
    out
}

fn populate_fused_passes(
    plan: &FusedAndPlan<'_>,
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

    for (pat, pol) in &plan.exact_motif_preds {
        let op = if matches!(pol, PredicatePolarity::Negated) {
            "!="
        } else {
            "="
        };
        passes
            .pass3a_motifs_and_terminal
            .push(format!("motif {op} '{pat:?}'"));
    }
    for tp in &plan.terminal_biophys_preds {
        passes
            .pass3a_motifs_and_terminal
            .push(format!("{:?}({})", tp.metric, tp.window_len));
    }
    passes
}

fn build_sort_plan(page: FilterPageRequest, opt_expr: &FilterExpr) -> Option<ExplainSortPlanDto> {
    let sort_chain = page.effective_sort_chain();
    let primary = sort_chain.primary();
    if primary == FilterSortOrder::SeqIdAsc && sort_chain.len() <= 1 {
        return None;
    }
    let col_opt = biophys_column_for_sort(primary);
    let tightened_sort_bounds = col_opt.map(|(col_id, _)| {
        let bounds = SortDomainBounds::for_expr(Some(opt_expr), col_id);
        format!("raw_u8[{}..={}]", bounds.min_raw_u8, bounds.max_raw_u8)
    });
    let window = page.offset.saturating_add(u64::from(page.limit));
    let or_top_k_pushdown_eligible = matches!(opt_expr, FilterExpr::Or(_))
        && sort_chain.len() <= 1
        && col_opt.is_some()
        && page.limit > 0
        && window <= MAX_SORT_WINDOW;
    Some(ExplainSortPlanDto {
        sort_chain: sort_chain.format_wire(),
        uses_stratified_hist256: col_opt.is_some(),
        or_top_k_pushdown_eligible,
        tightened_sort_bounds,
    })
}

/// Formats a [`FilterExpr`] into a concise canonical DSL string for `EXPLAIN`.
#[must_use]
pub fn format_filter_expr(expr: &FilterExpr) -> String {
    match expr {
        FilterExpr::All => "ALL".to_owned(),
        FilterExpr::Empty => "EMPTY".to_owned(),
        FilterExpr::Handle(h) => format!("@{h}"),
        FilterExpr::Bitmap(bm) => format!("BITMAP(len={})", bm.len()),
        FilterExpr::Pred(p) => format_field_pred(p),
        FilterExpr::ClustersOf(inner) => format!("clusters_of({})", format_filter_expr(inner)),
        FilterExpr::Chain(inner) => format!("chain({})", format_filter_expr(inner)),
        FilterExpr::Protein(inner) => format!("protein({})", format_filter_expr(inner)),
        FilterExpr::Not(inner) => format!("NOT ({})", format_filter_expr(inner)),
        FilterExpr::And(children) => {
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

fn format_numeric_pred<T: core::fmt::Debug>(field: &str, np: &NumericPredicate<T>) -> String {
    match np {
        NumericPredicate::Compare { op, val } => {
            let op_s = match op {
                CompOp::Eq => "=",
                CompOp::Ne => "!=",
                CompOp::Lt => "<",
                CompOp::Le => "<=",
                CompOp::Gt => ">",
                CompOp::Ge => ">=",
            };
            format!("{field} {op_s} {val:?}")
        }
        NumericPredicate::Between { min, max, polarity } => {
            let prefix = if matches!(polarity, PredicatePolarity::Negated) {
                "NOT "
            } else {
                ""
            };
            format!("{field} {prefix}BETWEEN {min:?} AND {max:?}")
        }
        NumericPredicate::InSet { values, polarity } => {
            let prefix = if matches!(polarity, PredicatePolarity::Negated) {
                "NOT "
            } else {
                ""
            };
            let mut out = format!("{field} {prefix}IN (");
            for (idx, v) in values.iter().take(8).enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "{v:?}");
            }
            if values.len() > 8 {
                let _ = write!(out, ", ... +{}", values.len() - 8);
            }
            out.push(')');
            out
        }
    }
}

fn format_string_pred(field: &str, sp: &StringMatchPredicate) -> String {
    match sp {
        StringMatchPredicate::Exact { pattern, polarity } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!="
            } else {
                "="
            };
            format!("{field} {op} '{pattern}'")
        }
        StringMatchPredicate::Prefix { prefix, polarity } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!^="
            } else {
                "^="
            };
            format!("{field} {op} '{prefix}'")
        }
        StringMatchPredicate::Suffix { suffix, polarity } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "NOT LIKE"
            } else {
                "LIKE"
            };
            format!("{field} {op} '%{suffix}'")
        }
        StringMatchPredicate::Contains { needle, polarity } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!~="
            } else {
                "~="
            };
            format!("{field} {op} '{needle}'")
        }
        StringMatchPredicate::InSet { values, polarity } => {
            let prefix = if matches!(polarity, PredicatePolarity::Negated) {
                "NOT "
            } else {
                ""
            };
            let preview: Vec<String> = values.iter().take(6).map(|v| format!("'{v}'")).collect();
            let extra = if values.len() > 6 {
                format!(", ... +{}", values.len() - 6)
            } else {
                String::new()
            };
            format!("{field} {prefix}IN ({}{extra})", preview.join(", "))
        }
    }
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
        FieldPredicate::IsCentroid(b) => format!("is_centroid = {b}"),
        FieldPredicate::StructureSource { sources, polarity } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "NOT IN"
            } else {
                "IN"
            };
            format!("source {op} {sources:?}")
        }
        FieldPredicate::StructureLicense { licenses, polarity } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "NOT IN"
            } else {
                "IN"
            };
            format!("license {op} {licenses:?}")
        }
        FieldPredicate::StructureCofactor {
            cofactors,
            wildcard_any,
            polarity,
        } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!="
            } else {
                "="
            };
            if *wildcard_any {
                format!("cofactor {op} '*'")
            } else {
                format!("cofactor {op} {cofactors:?}")
            }
        }
        FieldPredicate::Structure3diMotif { raw, polarity, .. } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!="
            } else {
                "="
            };
            format!("motif_3di {op} '{raw}'")
        }
        FieldPredicate::Structure3d { metric, pred } => {
            format_numeric_pred(&format!("{metric:?}"), pred)
        }
        FieldPredicate::StructureConstellation { raw, polarity, .. } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!="
            } else {
                "="
            };
            format!("constellation {op} '{raw}'")
        }
        FieldPredicate::Biophysics1d { metric, pred } => {
            format_numeric_pred(&format!("{metric:?}"), pred)
        }
        FieldPredicate::TmHelices(np) => format_numeric_pred("tm_helices", np),
        FieldPredicate::HasSignalPeptide(b) => format!("has_signal_peptide = {b}"),
        FieldPredicate::CoiledCoils(np) => format_numeric_pred("coiled_coils", np),
        FieldPredicate::LongestIdr(np) => format_numeric_pred("longest_idr", np),
        FieldPredicate::HasIntactNTerm(b) => format!("has_intact_n_term = {b}"),
        FieldPredicate::HasIntactCTerm(b) => format!("has_intact_c_term = {b}"),
        FieldPredicate::TerminalBiophysics(tp) => format!("{:?}({})", tp.metric, tp.window_len),
        FieldPredicate::PrositeMotif { raw, polarity, .. } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!="
            } else {
                "="
            };
            format!("motif {op} '{raw}'")
        }
        _ => String::new(),
    }
}

fn format_tier0_field_pred(pred: &FieldPredicate) -> Option<String> {
    let s = match pred {
        FieldPredicate::TaxId(np) => format_numeric_pred("tax_id", np),
        FieldPredicate::Clade {
            selectors,
            polarity,
        } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "!="
            } else {
                "="
            };
            format!("clade {op} ({} selector(s))", selectors.len())
        }
        FieldPredicate::Species(sp) => format_string_pred("species", sp),
        FieldPredicate::FamilyId(np) => format_numeric_pred("family_id", np),
        FieldPredicate::FamilyName(sp) => format_string_pred("family", sp),
        FieldPredicate::ClusterId(np) => format_numeric_pred("cluster_id", np),
        FieldPredicate::SeqId(np) => format_numeric_pred("seq_id", np),
        FieldPredicate::Accession(sp) => format_string_pred("accession", sp),
        FieldPredicate::Gene(sp) => format_string_pred("gene", sp),
        FieldPredicate::Pe(np) => format_numeric_pred("pe", np),
        FieldPredicate::Reviewed(b) => format!("reviewed = {b}"),
        FieldPredicate::Has3d(cf) => format!("has_3d({cf:?})"),
        FieldPredicate::ChainCount(np) => format_numeric_pred("chain_count", np),
        FieldPredicate::Tier { tiers, polarity } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "NOT IN"
            } else {
                "IN"
            };
            format!("tier {op} {tiers:?}")
        }
        FieldPredicate::Description(sp) => format_string_pred("description", sp),
        FieldPredicate::DescriptionFused(fp) => {
            format!("description_fused({} terms)", fp.preds.len())
        }
        FieldPredicate::DomainArch(arch) => format!("arch({} step(s))", arch.steps.len()),
        FieldPredicate::Ec(sp) => format_string_pred("ec", sp),
        FieldPredicate::Location {
            locations,
            polarity,
        } => {
            let op = if matches!(polarity, PredicatePolarity::Negated) {
                "NOT IN"
            } else {
                "IN"
            };
            format!("location {op} {locations:?}")
        }
        _ => return None,
    };
    Some(s)
}
