//! 4-Tier SQL-Style Filter Mini-DSL (`WHERE`) & Biophysical Query Engine (`pvault_query::dsl`).

pub mod ast;
pub mod eval;
pub mod explain;
pub mod optimizer;
pub mod parser;
pub mod presets;

pub use ast::{
    AbsTarget, BoolPredicate, BoundKind, CanonicalFilterField, CompOp, ConformationFilter,
    ConstellationConstraintMatchDto, ConstellationNodeSpec, ConstellationSpec,
    DEFAULT_FILTER_PAGE_LIMIT, DiscreteBounds, DistanceConstraintSpec, EffectiveF32Interval,
    EvalCostTier, ExplainExecutionMode, FieldPredicate, FilterBiophysicsMode,
    FilterClusterSortOrder, FilterDescriptionPolicy, FilterExpr, FilterFloatPrecision,
    FilterHistogramPolicy, FilterPageRequest, FilterRecordProjection, FilterSortChain,
    FilterSortOrder, FilteredClusterRecordDto, FilteredSeqRecordDto, HandleName,
    HandleNameParseError, LabeledLengthBucketDto, MAX_3D_CONSTELLATION_CANDIDATES,
    MAX_CONSTELLATION_CONSTRAINTS, MAX_EXPORT_ROWS, MAX_FILTER_PAGE_LIMIT, MAX_SORT_WINDOW,
    MetadataFilterSpec, MetadataFilterSummaryDto, NumericPredicate, Polarized, PositiveCompOp,
    PositiveNumericPredicate, PredicatePolarity, RangeBound, ResidueAtomAnchor, ScopedBitmap,
    TaxonCountDto, TerminalWindowPredicate, TerminiFlagsDto, label_length_bucket_histogram,
    label_length_bucket_histogram_u64,
};
pub(crate) use ast::{
    ArchPattern, DomainLayerRole, MAX_SORT_CHAIN_KEYS, MetadataFilterReport,
    QueryExplainTargetMode, StringMatchPredicate,
};
#[cfg(test)]
pub(crate) use ast::{MAX_EXPR_DEPTH, MAX_WHERE_LEN, Structure3dMetric};
pub use eval::ClusterCountSource;
#[cfg(test)]
pub(crate) use explain::{ExplainP3dSchedule, build_explain_plan};
pub(crate) use explain::{
    ExplainSortPlanDto, ExplainTopLevelStrategy, build_explain_plan_with_mode,
    build_p3d_chain_explain_plan,
};
pub use explain::{QueryExplainPlanDto, format_filter_expr};
#[cfg(test)]
pub(crate) use optimizer::optimize_filter_expr;
pub(crate) use optimizer::{
    OptimizerConfig, OptimizerUniverseScope, optimize_filter_expr_with_config,
};
pub use parser::{QueryFromTarget, QuerySelectSpec, QueryStatement, SelectColumn};
#[cfg(test)]
pub(crate) use parser::{QueryGroupBy, QueryOrderBy};
pub use presets::{
    QueryPresetCategory, SCIENTIFIC_QUERY_PLAYBOOK, resolve_query_preset, search_query_presets,
};

#[cfg(test)]
mod tests;
