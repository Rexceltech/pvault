//! Domain Algebraic Data Types for the 4-Tier Filter Mini-DSL (`pvault_query::dsl::ast`).
//!
//! Enforces compile-time niche optimization (`size_of::<Option<T>>() == 1`) on closed domain enums
//! and makes type-mismatched field comparisons unrepresentable after parsing.

pub mod dto;
pub mod expr;
pub mod fields;
pub mod sort;

#[cfg(test)]
mod tests;

pub use pvault_3d::{
    ConstellationConstraintMatchDto, ConstellationNodeSpec, ConstellationSpec,
    DistanceConstraintSpec, MAX_3D_CONSTELLATION_CANDIDATES, MAX_CONSTELLATION_CONSTRAINTS,
    ResidueAtomAnchor,
};
pub use pvault_core::predicates::{
    BoolPredicate, BoundKind, CompOp, ConformationFilter, DiscreteBounds, EffectiveF32Interval,
    NumericPredicate, Polarized, PositiveCompOp, PositiveNumericPredicate, PredicatePolarity,
    RangeBound, TerminalWindowPredicate,
};

pub use dto::{
    ExplainExecutionMode, FilterBiophysicsMode, FilterDescriptionPolicy, FilterFloatPrecision,
    FilterHistogramPolicy, FilterPageRequest, FilterRecordProjection, FilteredClusterRecordDto,
    FilteredSeqRecordDto, MetadataFilterReport, MetadataFilterSpec, MetadataFilterSummaryDto,
    QueryExplainTargetMode, TaxonCountDto, TerminiFlagsDto,
};
pub use expr::{AbsPredicate, FilterExpr, ScopedBitmap};
pub use fields::{
    ArchPattern, ArchStep, ArchTarget, CanonicalFilterField, ChainAttrResolution,
    DEFAULT_ARCH_MIN_LINKER_GAP, DomainLayerRole, EvalCostTier, ExactLiteral, FieldCapabilities,
    FieldPredicate, FloatDomainSpec, FloatPrecisionPolicy, FusedDescriptionPredicate,
    MAX_ARCH_STEPS, P3dPresenceKind, PredEvalRoute, StringMatchPredicate, Structure3dMetric,
    TerminalWindowPredicateP3dExt,
};
pub use sort::{FilterClusterSortOrder, FilterSortChain, FilterSortOrder, MAX_SORT_CHAIN_KEYS};

/// Maximum input byte length for a `WHERE` filter expression (`8,192` bytes).
pub const MAX_WHERE_LEN: usize = 8_192;

/// Maximum AST recursion depth (`32`).
pub const MAX_EXPR_DEPTH: usize = 32;

/// Maximum total AST nodes/elements (`256`), including `IN (...)` set items.
pub const MAX_EXPR_NODES: usize = 256;

/// Hard candidate ceiling (`67,108,864` sequences) before evaluating unanchored Tier-3A
/// exact-member `.pvpack` scans (motifs, exact continuous-float boundary bins, and exact tie-bands).
pub const MAX_EXACT_SCAN_CANDIDATES: u64 = 67_108_864;

/// Hard candidate ceiling (`2,097,152` non-centroid Range A sequences) before evaluating Tier-3A
/// exact-member `.pvpack` delta decompression scans.
pub const MAX_EXACT_DELTA_CANDIDATES: u64 = 2_097_152;

/// Default interactive page size for `filter` queries (`50` records).
pub const DEFAULT_FILTER_PAGE_LIMIT: u16 = 50;

/// Maximum interactive page size for JSON/MCP `filter` queries (`500` records).
pub const MAX_FILTER_PAGE_LIMIT: u16 = 500;

/// Maximum rows streamed by HTTP REST `.FASTA` / `.TSV` export (`5,000` records).
pub const MAX_EXPORT_ROWS: usize = 5_000;

/// Maximum `offset + limit` window (`50,000` records) allowed when sorting a filter result set
/// by a non-ordinal key (`FilterSortOrder != SeqIdAsc | SeqIdDesc`).
pub const MAX_SORT_WINDOW: u64 = 50_000;
