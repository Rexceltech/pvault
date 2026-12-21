//! Pagination, projection policies, and serializable report DTOs for the 4-Tier Filter Mini-DSL.

use pvault_core::biophysics::BiophysicsSummaryDto;
use pvault_core::types::{ClusterId, FamilyId, LengthBucket, SeqId, TaxId};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use super::expr::FilterExpr;
use super::sort::{FilterClusterSortOrder, FilterSortChain, FilterSortOrder};
use super::{DEFAULT_FILTER_PAGE_LIMIT, MAX_FILTER_PAGE_LIMIT};

/// Controls whether `EXPLAIN` models a full-summary JSON query (`SummaryWithCounts`, where full
/// `OR` union cardinality must be materialized so `or_top_k_pushdown_eligible = false`) or a
/// summary-free bounded export (`SummaryFreeExport`, where single-key biophysical `OR` Top-$K$
/// pushdown is eligible) (`INV-TRACK2-EXPLAIN-PARITY-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExplainExecutionMode {
    /// Summary-bearing execution (`matched_seq_count` / `matched_cluster_count` computed).
    #[default]
    SummaryWithCounts = 1,
    /// Summary-free bounded export (`format=tsv|fasta|jsonl`, MCP `output_path`, bounded CLI TSV/FASTA).
    SummaryFreeExport = 2,
}

const _: () = assert!(core::mem::size_of::<Option<ExplainExecutionMode>>() == 1);

/// Closed target execution shape passed to `EXPLAIN` plan generation (`INV-TRACK2-EXPLAIN-PARITY-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum QueryExplainTargetMode {
    /// Ungrouped sequence query computing full summary counts (`or_top_k_pushdown_eligible = false`).
    #[default]
    SequencesSummaryWithCounts,
    /// Ungrouped summary-free bounded export (`or_top_k_pushdown_eligible` evaluated against sort/caps).
    SequencesSummaryFreeExport,
    /// Cluster-grouped query (`GROUP BY cluster`) ordered by a [`FilterClusterSortOrder`].
    ClustersGrouped(FilterClusterSortOrder),
}

impl QueryExplainTargetMode {
    /// Derives the ungrouped sequence target mode from [`ExplainExecutionMode`].
    #[inline]
    #[must_use]
    pub const fn from_execution_mode(mode: ExplainExecutionMode) -> Self {
        match mode {
            ExplainExecutionMode::SummaryWithCounts => Self::SequencesSummaryWithCounts,
            ExplainExecutionMode::SummaryFreeExport => Self::SequencesSummaryFreeExport,
        }
    }
}

/// Controls whether [`FilterPageRequest`] computes summary length-bucket and top-taxon/superkingdom histograms
/// during filter report materialization (`INV-QUERY-GROUP-BY-CLUSTER-AND-STREAM-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterHistogramPolicy {
    /// Compute length-bucket, top-taxa, and top-superkingdom histograms (opt-in via `include: ["histograms"]` / `--histograms`).
    IncludeHistograms = 1,
    /// Skip histogram computation (`[0; LengthBucket::COUNT]`, empty `top_tax_ids` and `top_superkingdoms`) when the caller does not project them (default).
    #[default]
    SkipHistograms = 2,
}

const _: () = assert!(core::mem::size_of::<Option<FilterHistogramPolicy>>() == 1);

/// Controls whether Phase 2 page materialization decompresses 128-sequence `.pvpack` `HeaderPage`s
/// to populate `FilteredSeqRecordDto::description` or resolves `accession` directly from hot
/// Section 4 `acc_bucket_arena` (`INV-PHASE2-PREFETCH-AND-PROJECTION`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterDescriptionPolicy {
    /// Decompress the header page to populate both `accession` and `description` (default).
    #[default]
    IncludeDescription = 1,
    /// Resolve `accession` directly from hot Section 4 (`get_accession`) and set `description` to `""`,
    /// avoiding `.pvpack` `HeaderPage` decompression.
    SkipDescription = 2,
}

const _: () = assert!(core::mem::size_of::<Option<FilterDescriptionPolicy>>() == 1);

/// Controls whether the 9 quantized continuous-float 1D biophysical columns (`pi`, `gravy`,
/// `max_hydro_19`, `aliphatic_index`, `seq_entropy`, `fcr`, `aromatic_pct`, `charge`, `a280`)
/// evaluate and sort on the stored RAM grid (`Quantized`, default, 0 `.pvpack` decodes) or
/// unconditionally refine boundary bins and sort tie-bands via `.pvpack` (`Exact`, opt-in)
/// (`INV-DSL-FLOAT-PRECISION-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum FilterFloatPrecision {
    /// Evaluate and sort continuous-float columns uniformly on stored RAM quantized bins + `PVOVF1`
    /// with zero `.pvpack` decodes and strict $O(1)$ monotonic pagination (default).
    #[default]
    Quantized = 1,
    /// Unconditionally refine continuous-float boundary bins and sort tie-bands via `.pvpack`
    /// under `QueryBudgetScope` ceilings, hydrating exact residue-decoded DTOs on the returned page.
    Exact = 2,
}

const _: () = assert!(core::mem::size_of::<Option<FilterFloatPrecision>>() == 1);

impl FilterFloatPrecision {
    /// Parses a case-insensitive wire/CLI precision mode (`"quantized"` | `"exact"`).
    #[inline]
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "quantized" => Some(Self::Quantized),
            "exact" => Some(Self::Exact),
            _ => None,
        }
    }

    /// Returns the canonical `snake_case` wire string.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Quantized => "quantized",
            Self::Exact => "exact",
        }
    }

    /// Returns `true` iff `self` is [`Self::Exact`].
    #[inline]
    #[must_use]
    pub const fn is_exact(self) -> bool {
        matches!(self, Self::Exact)
    }

    /// Returns `true` iff `self` is [`Self::Quantized`].
    #[inline]
    #[must_use]
    pub const fn is_quantized(self) -> bool {
        matches!(self, Self::Quantized)
    }
}

impl core::fmt::Display for FilterFloatPrecision {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Controls how Phase 2 page materialization populates `FilteredSeqRecordDto::biophysics`
/// (`INV-PHASE2-PREFETCH-AND-PROJECTION`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterBiophysicsMode {
    /// Populate `BiophysicsSummaryDto` in $O(1)$ directly from hot Section 6 `SoaBiophysView` quantized
    /// columns + `PVOVF1` (`BiophysicsSummaryDto::from_soa_quantized_with_clusters`) without touching
    /// `.pvpack` `DeltaArena` when `float_precision == Quantized` and Section 6 is present (upgrades
    /// to exact residue decode when `float_precision == Exact` or Section 6 is absent).
    #[default]
    SoaQuantizedFast = 1,
    /// Always reconstruct exact member residue sequences from `.pvpack` `DeltaArena` / `.p3d` and compute
    /// exact residue-level `BiophysicsSummaryDto`.
    ExactResidueDecode = 2,
}

const _: () = assert!(core::mem::size_of::<Option<FilterBiophysicsMode>>() == 1);

/// Cohesive Phase 2 record projection configuration for [`FilterPageRequest`] (`INV-PHASE2-PREFETCH-AND-PROJECTION`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FilterRecordProjection {
    #[serde(default)]
    pub description: FilterDescriptionPolicy,
    #[serde(default)]
    pub biophysics: FilterBiophysicsMode,
}

impl FilterRecordProjection {
    /// Standard interactive projection: includes `description` (with coalesced `.pvpack` `HeaderPage`
    /// `MADV_WILLNEED` prefetching) and uses $O(1)$ `SoaBiophysView` + `PVOVF1` biophysics unless
    /// `FilterFloatPrecision::Exact` is requested.
    pub const FULL: Self = Self {
        description: FilterDescriptionPolicy::IncludeDescription,
        biophysics: FilterBiophysicsMode::SoaQuantizedFast,
    };

    /// Fast hot-index-only projection resolving `accession` from Section 4 and `biophysics` from Section 6
    /// `SoaBiophysView` without touching `.pvpack`.
    pub const HOT_INDEX_ONLY: Self = Self {
        description: FilterDescriptionPolicy::SkipDescription,
        biophysics: FilterBiophysicsMode::SoaQuantizedFast,
    };

    #[inline]
    #[must_use]
    pub const fn new(
        description: FilterDescriptionPolicy,
        biophysics: FilterBiophysicsMode,
    ) -> Self {
        Self {
            description,
            biophysics,
        }
    }

    #[inline]
    #[must_use]
    pub const fn includes_description(self) -> bool {
        matches!(
            self.description,
            FilterDescriptionPolicy::IncludeDescription
        )
    }

    #[inline]
    #[must_use]
    pub const fn requires_exact_biophysics(self) -> bool {
        matches!(self.biophysics, FilterBiophysicsMode::ExactResidueDecode)
    }
}

/// Bounded pagination and sort parameters (`offset` + `limit` + `sort_chain`) for lazy `RoaringBitmap` materialization.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilterPageRequest {
    pub offset: u64,
    pub limit: u16,
    #[serde(default)]
    pub sort_chain: FilterSortChain,
    #[serde(default)]
    pub histograms: FilterHistogramPolicy,
    #[serde(default)]
    pub projection: FilterRecordProjection,
    #[serde(default)]
    pub float_precision: FilterFloatPrecision,
    #[serde(default)]
    pub explain_mode: ExplainExecutionMode,
}

impl Default for FilterPageRequest {
    fn default() -> Self {
        Self {
            offset: 0,
            limit: DEFAULT_FILTER_PAGE_LIMIT,
            sort_chain: FilterSortChain::default(),
            histograms: FilterHistogramPolicy::SkipHistograms,
            projection: FilterRecordProjection::FULL,
            float_precision: FilterFloatPrecision::Quantized,
            explain_mode: ExplainExecutionMode::SummaryWithCounts,
        }
    }
}

impl FilterPageRequest {
    /// Creates an exact page request without clamping `limit` (used for internal/batch exports).
    #[inline]
    #[must_use]
    pub const fn new(offset: u64, limit: u16, sort: FilterSortOrder) -> Self {
        Self {
            offset,
            limit,
            sort_chain: FilterSortChain::from_single(sort),
            histograms: FilterHistogramPolicy::SkipHistograms,
            projection: FilterRecordProjection::FULL,
            float_precision: FilterFloatPrecision::Quantized,
            explain_mode: ExplainExecutionMode::SummaryWithCounts,
        }
    }

    /// Creates a bounded interactive page request, clamping `limit` to `0..=MAX_FILTER_PAGE_LIMIT` (`500`).
    #[inline]
    #[must_use]
    pub fn new_interactive(offset: u64, limit: Option<u16>) -> Self {
        let clamped = limit
            .unwrap_or(DEFAULT_FILTER_PAGE_LIMIT)
            .min(MAX_FILTER_PAGE_LIMIT);
        Self {
            offset,
            limit: clamped,
            sort_chain: FilterSortChain::default(),
            histograms: FilterHistogramPolicy::SkipHistograms,
            projection: FilterRecordProjection::FULL,
            float_precision: FilterFloatPrecision::Quantized,
            explain_mode: ExplainExecutionMode::SummaryWithCounts,
        }
    }

    /// Creates a summary-only request (`limit = 0`) that skips record materialization.
    #[inline]
    #[must_use]
    pub const fn summary_only() -> Self {
        Self {
            offset: 0,
            limit: 0,
            sort_chain: FilterSortChain::from_single(FilterSortOrder::SeqIdAsc),
            histograms: FilterHistogramPolicy::SkipHistograms,
            projection: FilterRecordProjection::FULL,
            float_precision: FilterFloatPrecision::Quantized,
            explain_mode: ExplainExecutionMode::SummaryWithCounts,
        }
    }

    /// Returns the primary [`FilterSortOrder`] key from `self.sort_chain`.
    #[inline]
    #[must_use]
    pub const fn sort(&self) -> FilterSortOrder {
        self.sort_chain.primary()
    }

    /// Overrides the single-key sort order for this page request.
    #[inline]
    #[must_use]
    pub const fn with_sort(mut self, sort: FilterSortOrder) -> Self {
        self.sort_chain = FilterSortChain::from_single(sort);
        self
    }

    /// Overrides the multi-column sort chain for this page request (`E6`).
    #[inline]
    #[must_use]
    pub const fn with_sort_chain(mut self, sort_chain: FilterSortChain) -> Self {
        self.sort_chain = sort_chain;
        self
    }

    /// Returns the effective [`FilterSortChain`] (`self.sort_chain` single source of truth).
    #[inline]
    #[must_use]
    pub const fn effective_sort_chain(&self) -> FilterSortChain {
        self.sort_chain
    }

    /// Overrides the histogram policy for this page request.
    #[inline]
    #[must_use]
    pub const fn with_histograms(mut self, histograms: FilterHistogramPolicy) -> Self {
        self.histograms = histograms;
        self
    }

    /// Overrides the Phase 2 record projection policy for this page request.
    #[inline]
    #[must_use]
    pub const fn with_projection(mut self, projection: FilterRecordProjection) -> Self {
        self.projection = projection;
        self
    }

    /// Overrides the continuous-float precision mode (`Quantized` default | `Exact` opt-in).
    #[inline]
    #[must_use]
    pub const fn with_float_precision(mut self, float_precision: FilterFloatPrecision) -> Self {
        self.float_precision = float_precision;
        self
    }

    /// Overrides the `EXPLAIN` execution mode (`SummaryWithCounts` default | `SummaryFreeExport`).
    #[inline]
    #[must_use]
    pub const fn with_explain_mode(mut self, explain_mode: ExplainExecutionMode) -> Self {
        self.explain_mode = explain_mode;
        self
    }
}

/// Serializable pair of biological N- and C-terminus intactness flags (`INV-SURFACE-KEY-PARITY-1`).
///
/// Flattened (`#[serde(flatten)]`) onto [`FilteredSeqRecordDto`] and `SequenceLookupRecordDto`
/// so wire JSON emits top-level `"has_intact_n_term"` and `"has_intact_c_term"` booleans while
/// modeling terminus intactness as a cohesive 2-bit domain carrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TerminiFlagsDto {
    #[serde(default)]
    pub has_intact_n_term: bool,
    #[serde(default)]
    pub has_intact_c_term: bool,
}

impl From<pvault_core::types::SequenceTermini> for TerminiFlagsDto {
    #[inline]
    fn from(termini: pvault_core::types::SequenceTermini) -> Self {
        Self {
            has_intact_n_term: termini.has_intact_n_term(),
            has_intact_c_term: termini.has_intact_c_term(),
        }
    }
}

impl From<TerminiFlagsDto> for pvault_core::types::SequenceTermini {
    #[inline]
    fn from(dto: TerminiFlagsDto) -> Self {
        Self::from_flags(dto.has_intact_n_term, dto.has_intact_c_term)
    }
}

/// Paginated sequence record materialized via `RoaringBitmap::select(rank)` with 1D biophysical metrics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct FilteredSeqRecordDto {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    pub seq_id: SeqId,
    pub cluster_id: ClusterId,
    #[serde(default)]
    pub cluster_size: u32,
    /// Exact cluster centroid sequence length populated in $O(1)$ from `ClusterDir` for Phase-2
    /// multi-key and federated `CentroidLen{Asc,Desc}` tie refinement (`INV-SORT-TOTAL-ORDER`).
    #[serde(skip)]
    pub centroid_len: u16,
    pub is_centroid: bool,
    pub accession: String,
    pub description: String,
    pub tax_id: Option<TaxId>,
    pub family_id: Option<FamilyId>,
    pub family_name: Option<String>,
    pub seq_len: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_span: Option<pvault_core::types::CanonicalSpan1>,
    pub pct_id_to_centroid: u8,
    pub cov_to_centroid: u8,
    pub has_3d: bool,
    #[serde(default, flatten)]
    pub termini: TerminiFlagsDto,
    pub biophysics: BiophysicsSummaryDto,
}

impl FilteredSeqRecordDto {
    #[inline]
    #[must_use]
    pub const fn has_intact_n_term(&self) -> bool {
        self.termini.has_intact_n_term
    }

    #[inline]
    #[must_use]
    pub const fn has_intact_c_term(&self) -> bool {
        self.termini.has_intact_c_term
    }
}

/// Paginated cluster record materialized for `WHERE` filter queries with $\ge 1$ matching member sequence (`INV-WHERE-CLUSTER-PROJECTION-2`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct FilteredClusterRecordDto {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    pub cluster_id: ClusterId,
    pub family_id: Option<FamilyId>,
    pub family_name: Option<String>,
    pub centroid_seq_id: SeqId,
    pub centroid_accession: String,
    pub centroid_description: String,
    pub centroid_len: u16,
    pub member_count: u32,
    pub matched_member_count: u32,
    pub has_3d: bool,
}

/// Declarative 4-tier filter specification for vault-wide filtering, PROSITE scans, and homolog search.
#[derive(Clone, Debug, Default)]
pub struct MetadataFilterSpec {
    pub expr: FilterExpr,
    pub page: FilterPageRequest,
}

impl MetadataFilterSpec {
    /// Constructs a filter specification from a parsed [`FilterExpr`] with default interactive pagination (`offset = 0, limit = 50`).
    #[must_use]
    pub fn new(expr: FilterExpr) -> Self {
        Self {
            expr,
            page: FilterPageRequest::default(),
        }
    }

    /// Parses an optional SQL-style `WHERE` string.
    pub fn parse_where(where_clause: Option<&str>) -> anyhow::Result<Self> {
        let expr = FilterExpr::parse_opt(where_clause)?;
        Ok(Self {
            expr,
            page: FilterPageRequest::default(),
        })
    }

    /// Overrides the pagination window (`offset` + `limit`).
    #[must_use]
    pub const fn with_page(mut self, page: FilterPageRequest) -> Self {
        self.page = page;
        self
    }

    /// Returns the active [`FilterFloatPrecision`] mode (single source of truth on `self.page`).
    #[inline]
    #[must_use]
    pub const fn float_precision(&self) -> FilterFloatPrecision {
        self.page.float_precision
    }

    /// Overrides the active [`FilterFloatPrecision`] mode on `self.page`.
    #[inline]
    #[must_use]
    pub const fn with_float_precision(mut self, float_precision: FilterFloatPrecision) -> Self {
        self.page.float_precision = float_precision;
        self
    }

    /// Returns `true` if `self.expr` is [`FilterExpr::All`].
    #[inline]
    #[must_use]
    pub const fn is_unconstrained(&self) -> bool {
        self.expr.is_all()
    }
}

/// Explicitly labeled length-bucket histogram entry derived from [`LengthBucket::ALL`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LabeledLengthBucketDto {
    pub label: &'static str,
    pub min_len: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_len: Option<u16>,
    pub count: u64,
}

/// Converts a `[u64; LengthBucket::COUNT]` (or slice) histogram into a stack-allocated labeled
/// `[LabeledLengthBucketDto; LengthBucket::COUNT]` array synchronized across all 4 surfaces.
#[inline]
#[must_use]
pub fn label_length_bucket_histogram_u64(
    counts: &[u64],
) -> [LabeledLengthBucketDto; LengthBucket::COUNT] {
    let at = |i: usize| counts.get(i).copied().unwrap_or(0);
    [
        LabeledLengthBucketDto {
            label: "<100",
            min_len: LengthBucket::Tiny.min_len(),
            max_len: Some(LengthBucket::Tiny.max_len()),
            count: at(0),
        },
        LabeledLengthBucketDto {
            label: "100-249",
            min_len: LengthBucket::Short.min_len(),
            max_len: Some(LengthBucket::Short.max_len()),
            count: at(1),
        },
        LabeledLengthBucketDto {
            label: "250-499",
            min_len: LengthBucket::Medium.min_len(),
            max_len: Some(LengthBucket::Medium.max_len()),
            count: at(2),
        },
        LabeledLengthBucketDto {
            label: "500-999",
            min_len: LengthBucket::Long.min_len(),
            max_len: Some(LengthBucket::Long.max_len()),
            count: at(3),
        },
        LabeledLengthBucketDto {
            label: ">=1000",
            min_len: LengthBucket::Giant.min_len(),
            max_len: None,
            count: at(4),
        },
    ]
}

/// Converts a raw `[u32; LengthBucket::COUNT]` histogram into a stack-allocated labeled
/// `[LabeledLengthBucketDto; LengthBucket::COUNT]` array synchronized across all 4 surfaces.
#[inline]
#[must_use]
pub const fn label_length_bucket_histogram(
    counts: &[u32; LengthBucket::COUNT],
) -> [LabeledLengthBucketDto; LengthBucket::COUNT] {
    [
        LabeledLengthBucketDto {
            label: "<100",
            min_len: LengthBucket::Tiny.min_len(),
            max_len: Some(LengthBucket::Tiny.max_len()),
            count: counts[0] as u64,
        },
        LabeledLengthBucketDto {
            label: "100-249",
            min_len: LengthBucket::Short.min_len(),
            max_len: Some(LengthBucket::Short.max_len()),
            count: counts[1] as u64,
        },
        LabeledLengthBucketDto {
            label: "250-499",
            min_len: LengthBucket::Medium.min_len(),
            max_len: Some(LengthBucket::Medium.max_len()),
            count: counts[2] as u64,
        },
        LabeledLengthBucketDto {
            label: "500-999",
            min_len: LengthBucket::Long.min_len(),
            max_len: Some(LengthBucket::Long.max_len()),
            count: counts[3] as u64,
        },
        LabeledLengthBucketDto {
            label: ">=1000",
            min_len: LengthBucket::Giant.min_len(),
            max_len: None,
            count: counts[4] as u64,
        },
    ]
}

/// Taxon frequency entry used in metadata filter and cluster inspection summaries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TaxonCountDto {
    pub tax_id: TaxId,
    pub taxon_label: String,
    pub count: u64,
}

const _: () = assert!(core::mem::size_of::<Option<TaxId>>() == 4);
const _: () = assert!(core::mem::size_of::<Option<FamilyId>>() == 4);

/// Serializable aggregate summary and paginated records returned by `filter_metadata_with_summary`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetadataFilterSummaryDto {
    pub matched_seq_count: u64,
    #[serde(default)]
    pub matched_cluster_count: u64,
    #[serde(default)]
    pub offset: u64,
    #[serde(default)]
    pub limit: u16,
    #[serde(default)]
    pub sort: FilterSortOrder,
    #[serde(default)]
    pub has_more: bool,
    pub length_bucket_histogram: [u32; LengthBucket::COUNT],
    pub top_tax_ids: Vec<TaxonCountDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_superkingdoms: Vec<TaxonCountDto>,
    #[serde(default)]
    pub records: Vec<FilteredSeqRecordDto>,
}

/// Combined bitmap + statistical summary returned by `filter_metadata_with_summary`.
#[derive(Clone, Debug)]
pub struct MetadataFilterReport {
    pub bitmap: RoaringBitmap,
    pub summary: MetadataFilterSummaryDto,
}
