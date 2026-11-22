//! 4-Tier SQL-Style Filter Mini-DSL (`WHERE`) & Biophysical Query Engine (`pvault_query::dsl`).

pub mod ast;
pub mod eval;
pub mod explain;
pub mod optimizer;
pub mod parser;
pub mod presets;

pub use ast::{
    AbsPredicate, ArchPattern, ArchStep, ArchTarget, BoolPredicate, BoundKind,
    CanonicalFilterField, ChainAttrResolution, CompOp, ConformationFilter,
    ConstellationConstraintMatchDto, ConstellationNodeSpec, ConstellationSpec,
    DEFAULT_ARCH_MIN_LINKER_GAP, DEFAULT_FILTER_PAGE_LIMIT, DiscreteBounds, DistanceConstraintSpec,
    DomainLayerRole, EffectiveF32Interval, EvalCostTier, ExactLiteral, ExplainExecutionMode,
    FieldCapabilities, FieldPredicate, FilterBiophysicsMode, FilterClusterSortOrder,
    FilterDescriptionPolicy, FilterExpr, FilterFloatPrecision, FilterHistogramPolicy,
    FilterPageRequest, FilterRecordProjection, FilterSortChain, FilterSortOrder,
    FilteredClusterRecordDto, FilteredSeqRecordDto, FloatDomainSpec, FloatPrecisionPolicy,
    MAX_3D_CONSTELLATION_CANDIDATES, MAX_ARCH_STEPS, MAX_CONSTELLATION_CONSTRAINTS,
    MAX_EXACT_DELTA_CANDIDATES, MAX_EXACT_SCAN_CANDIDATES, MAX_EXPORT_ROWS, MAX_EXPR_DEPTH,
    MAX_EXPR_NODES, MAX_FILTER_PAGE_LIMIT, MAX_SORT_CHAIN_KEYS, MAX_SORT_WINDOW, MAX_WHERE_LEN,
    MetadataFilterReport, MetadataFilterSpec, MetadataFilterSummaryDto, NumericPredicate,
    P3dPresenceKind, Polarized, PositiveCompOp, PositiveNumericPredicate, PredEvalRoute,
    PredicatePolarity, QueryExplainTargetMode, RangeBound, ResidueAtomAnchor, ScopedBitmap,
    StringMatchPredicate, Structure3dMetric, TaxonCountDto, TerminalWindowPredicate,
    TerminalWindowPredicateP3dExt, TerminiFlagsDto,
};
pub use eval::ClusterCountSource;
pub use explain::{
    ExplainBiophysPredDto, ExplainClusterBoundsStatus, ExplainFusedAndDto, ExplainOrBranchDto,
    ExplainP3dSchedule, ExplainPass12Mode, ExplainPassesDto, ExplainRoleFilter, ExplainSortPlanDto,
    ExplainTier0ExprDto, ExplainTier0SubCost, ExplainTopLevelStrategy, QueryExplainPlanDto,
    build_p3d_chain_explain_plan, format_filter_expr,
};
pub(crate) use explain::{build_explain_plan, build_explain_plan_with_mode};
pub use optimizer::{
    OptimizedFilterPlan, OptimizerConfig, OptimizerUniverseScope, optimize_filter_expr,
    optimize_filter_expr_with_config, optimize_filter_expr_with_curated_sp,
};
pub use parser::{
    QueryFromTarget, QueryGroupBy, QueryOrderBy, QuerySelectSpec, QueryStatement, SelectColumn,
};
pub use presets::{
    QueryPresetCategory, QueryPresetDto, QueryPresetEntry, SCIENTIFIC_QUERY_PLAYBOOK,
    resolve_query_preset, search_query_presets, suggest_query_presets,
};

#[cfg(test)]
mod tests;
