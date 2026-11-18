//! JSON-RPC 2.0 Envelopes, Niche-Optimized Domain ADTs, and 8-Tool Schema Definitions (`pvault_mcp::protocol`).

use pvault_core::types::{Percentage, Residue};
use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy};
use pvault_query::dsl::{
    FilterBiophysicsMode, FilterDescriptionPolicy, FilterRecordProjection, FilterSortChain,
    FilterSortOrder,
};
use pvault_query::reader::{
    AsrSubstitutionModel, ColumnConstraint, TreeAlgorithm, TreeLeafLimit, TreeNodeId,
};
use pvault_query::service::P3dStructuralSearchHitDto;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;

/// Maximum number of rows exported when `output_path` is provided on `lookup`, `filter`, or `search` (`5,000`).
pub const MAX_MCP_EXPORT_ROWS: usize = 5_000;

/// Maximum inline amino acid characters returned for a single sequence before inline safety capping (`2,500`).
pub const MAX_INLINE_SEQ_CHARS: usize = 2_500;

/// Negotiated MCP protocol version (`Option<McpProtocolVersion>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum McpProtocolVersion {
    #[default]
    #[serde(rename = "2024-11-05")]
    V2024_11_05 = 1,
    #[serde(rename = "2025-03-26")]
    V2025_03_26 = 2,
}

const _: () = assert!(core::mem::size_of::<Option<McpProtocolVersion>>() == 1);

impl McpProtocolVersion {
    #[inline]
    #[must_use]
    pub fn negotiate(client_version: Option<&str>) -> Self {
        match client_version.map(str::trim) {
            Some("2025-03-26") => Self::V2025_03_26,
            _ => Self::V2024_11_05,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V2024_11_05 => "2024-11-05",
            Self::V2025_03_26 => "2025-03-26",
        }
    }
}

/// Closed ADT discriminating JSON-RPC 2.0 notifications (which produce no response on `stdio` and
/// `202 Accepted` on Streamable HTTP) from standard request-response turns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum McpDispatchOutcome {
    /// JSON-RPC notification (`notifications/initialized`, `notifications/cancelled`, etc.) — no response frame.
    NotificationAccepted,
    /// Serialized JSON-RPC 2.0 response string guaranteed within frame byte budget.
    Response(String),
}

/// JSON-RPC 2.0 Request envelope.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct JsonRpcRequest {
    pub jsonrpc: String,
    #[serde(default)]
    pub id: Value,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

impl JsonRpcRequest {
    /// Returns `true` if this JSON-RPC frame is a notification (`id` omitted/null or `notifications/*` method).
    #[inline]
    #[must_use]
    pub fn is_notification(&self) -> bool {
        self.id.is_null() || self.method.starts_with("notifications/")
    }
}

/// JSON-RPC 2.0 Response envelope.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

/// JSON-RPC 2.0 Error object.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
}

/// Niche-optimized optional field projection for `pvault_vault_overview`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverviewIncludeField {
    Sections = 1,
    Provenance = 2,
}

const _: () = assert!(core::mem::size_of::<Option<OverviewIncludeField>>() == 1);

macro_rules! define_projection_mask {
    (
        $(#[$meta:meta])*
        pub struct $mask_name:ident ($field_enum:ty) {
            $( $getter:ident => $variant:ident ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
        pub struct $mask_name(u8);

        impl $mask_name {
            #[inline]
            #[must_use]
            pub fn from_slice(fields: &[$field_enum]) -> Self {
                let mut mask = 0u8;
                for &f in fields {
                    mask |= 1u8 << (f as u8);
                }
                Self(mask)
            }

            $(
                #[inline]
                #[must_use]
                pub const fn $getter(self) -> bool {
                    (self.0 & (1u8 << (<$field_enum>::$variant as u8))) != 0
                }
            )+
        }
    };
}

define_projection_mask! {
    /// Compact stack-allocated bitset of `OverviewIncludeField` flags.
    pub struct OverviewProjectionMask(OverviewIncludeField) {
        has_sections => Sections,
        has_provenance => Provenance,
    }
}

/// Typed parameters for `pvault_vault_overview`.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct VaultOverviewParams {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    pub include: Vec<OverviewIncludeField>,
}

impl VaultOverviewParams {
    #[inline]
    #[must_use]
    pub fn projection_mask(&self) -> OverviewProjectionMask {
        OverviewProjectionMask::from_slice(&self.include)
    }
}

/// Niche-optimized optional field projection for `pvault_lookup_accession`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LookupIncludeField {
    ClusterDelta = 1,
    Biophysics = 2,
}

const _: () = assert!(core::mem::size_of::<Option<LookupIncludeField>>() == 1);

define_projection_mask! {
    /// Compact stack-allocated bitset of `LookupIncludeField` flags.
    pub struct LookupProjectionMask(LookupIncludeField) {
        has_cluster_delta => ClusterDelta,
        has_biophysics => Biophysics,
    }
}

/// Niche-optimized optional field projection for `pvault_filter_metadata`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterIncludeField {
    Sequence = 1,
    Biophysics = 2,
    Description = 3,
    Histograms = 4,
}

const _: () = assert!(core::mem::size_of::<Option<FilterIncludeField>>() == 1);

define_projection_mask! {
    /// Compact stack-allocated bitset of `FilterIncludeField` flags.
    pub struct FilterProjectionMask(FilterIncludeField) {
        has_sequence => Sequence,
        has_biophysics => Biophysics,
        has_description => Description,
        has_histograms => Histograms,
    }
}

impl FilterProjectionMask {
    /// Maps this MCP projection mask and `sort_order` into a [`FilterRecordProjection`],
    /// skipping `.pvpack` `HeaderPage` decompression when `description` is omitted and using
    /// $O(1)$ quantized Section 6 `SoaBiophysView` metrics when `!sort_order.requires_materialized_refinement()`
    /// (`INV-PHASE2-PREFETCH-AND-PROJECTION`).
    #[inline]
    #[must_use]
    pub const fn to_record_projection(self, sort_order: FilterSortOrder) -> FilterRecordProjection {
        let description = if self.has_description() {
            FilterDescriptionPolicy::IncludeDescription
        } else {
            FilterDescriptionPolicy::SkipDescription
        };
        let biophysics = if sort_order.requires_materialized_refinement() {
            FilterBiophysicsMode::ExactResidueDecode
        } else {
            FilterBiophysicsMode::SoaQuantizedFast
        };
        FilterRecordProjection::new(description, biophysics)
    }

    #[inline]
    #[must_use]
    pub fn to_record_projection_chain(self, sort_chain: FilterSortChain) -> FilterRecordProjection {
        let description = if self.has_description() {
            FilterDescriptionPolicy::IncludeDescription
        } else {
            FilterDescriptionPolicy::SkipDescription
        };
        let needs_exact = sort_chain
            .as_slice()
            .iter()
            .any(|s| s.requires_materialized_refinement());
        let biophysics = if needs_exact {
            FilterBiophysicsMode::ExactResidueDecode
        } else {
            FilterBiophysicsMode::SoaQuantizedFast
        };
        FilterRecordProjection::new(description, biophysics)
    }
}

/// Niche-optimized optional field projection for `pvault_search_homologs`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchIncludeField {
    Sequence = 1,
    Description = 2,
}

const _: () = assert!(core::mem::size_of::<Option<SearchIncludeField>>() == 1);

define_projection_mask! {
    /// Compact stack-allocated bitset of `SearchIncludeField` flags.
    pub struct SearchProjectionMask(SearchIncludeField) {
        has_sequence => Sequence,
        has_description => Description,
    }
}

/// Niche-optimized PROSITE scan depth mode (`Option<McpPrositeScanMode>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpPrositeScanMode {
    #[default]
    CentroidFast = 1,
    #[serde(alias = "member_verified")]
    Deep = 2,
}

const _: () = assert!(core::mem::size_of::<Option<McpPrositeScanMode>>() == 1);

/// Niche-optimized bulk file export format (`Option<McpExportFormat>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpExportFormat {
    Tsv = 1,
    Jsonl = 2,
    Fasta = 3,
}

const _: () = assert!(core::mem::size_of::<Option<McpExportFormat>>() == 1);

impl McpExportFormat {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tsv => "tsv",
            Self::Jsonl => "jsonl",
            Self::Fasta => "fasta",
        }
    }

    /// Parses the export format from the file extension of `raw_path`.
    pub fn from_path_str(raw_path: &str) -> anyhow::Result<Self> {
        let trimmed = raw_path.trim();
        let ext = Path::new(trimmed)
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        match ext.as_deref() {
            Some("tsv" | "tab") => Ok(Self::Tsv),
            Some("jsonl" | "ndjson" | "json") => Ok(Self::Jsonl),
            Some("fasta" | "faa" | "fa") => Ok(Self::Fasta),
            _ => anyhow::bail!(
                "Unsupported output_path extension in '{trimmed}' (expected .tsv, .jsonl, or .fasta)"
            ),
        }
    }
}

/// Validated bulk export specification for `lookup`, `filter`, and `search`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpExportSpec {
    pub path: String,
    pub format: McpExportFormat,
}

impl McpExportSpec {
    pub fn parse_opt(raw: Option<&str>) -> anyhow::Result<Option<Self>> {
        let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(None);
        };
        let format = McpExportFormat::from_path_str(s)?;
        Ok(Some(Self {
            path: s.to_owned(),
            format,
        }))
    }
}

/// Typed parameters for `pvault_filter_metadata`.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct FilterMetadataParams {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(rename = "where", default)]
    pub where_clause: Option<String>,
    #[serde(default)]
    pub offset: u64,
    #[serde(default)]
    pub limit: Option<u16>,
    #[serde(default, alias = "sort_by")]
    pub sort: Option<String>,
    #[serde(default)]
    pub prosite_scan_mode: Option<McpPrositeScanMode>,
    #[serde(default)]
    pub include: Vec<FilterIncludeField>,
    #[serde(default)]
    pub output_path: Option<String>,
    #[serde(default)]
    pub explain: bool,
}

impl FilterMetadataParams {
    /// Resolves `self.sort` via [`FilterSortChain::parse_str`] (supporting single keys, SQL-style `<field> ASC|DESC`, and up to 4 comma-separated keys).
    pub fn resolved_sort_chain(&self) -> anyhow::Result<FilterSortChain> {
        let Some(ref raw) = self.sort else {
            return Ok(FilterSortChain::from_single(FilterSortOrder::SeqIdAsc));
        };
        FilterSortChain::parse_str(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid sort order '{raw}' for pvault_filter_metadata (expected e.g. 'seq_id_asc', 'len_asc', 'len_desc', 'pct_id_desc', 'cov_desc', 'members_desc', 'gravy_asc'/'soluble', 'gravy_desc'/'hydrophobic', 'pi_asc', 'pi_desc', 'charge_asc', 'charge_desc', 'ai_desc', 'entropy_desc', 'cys_asc', 'cys_pct_asc', 'aromatic_pct_desc', 'pro_pct_desc', 'fcr_desc', 'mw_asc', 'mw_desc', 'a280_desc', 'longest_idr_desc', 'tm_helices_desc', 'coiled_coils_desc', or comma-separated multi-key sort)"
            )
        })
    }

    /// Resolves the primary [`FilterSortOrder`] for `self.sort`.
    pub fn resolved_sort(&self) -> anyhow::Result<FilterSortOrder> {
        Ok(self.resolved_sort_chain()?.primary())
    }

    #[inline]
    #[must_use]
    pub fn projection_mask(&self) -> FilterProjectionMask {
        FilterProjectionMask::from_slice(&self.include)
    }

    pub fn export_spec(&self) -> anyhow::Result<Option<McpExportSpec>> {
        McpExportSpec::parse_opt(self.output_path.as_deref())
    }
}

/// Lookup mode for `pvault_lookup_accession` (`Option<McpLookupMode>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum McpLookupMode {
    #[default]
    Exact = 1,
    Prefix = 2,
    Stem = 3,
    SeqId = 4,
    SeqHash = 5,
    DomainArchitecture = 6,
}

const _: () = assert!(core::mem::size_of::<Option<McpLookupMode>>() == 1);

/// Typed parameters for `pvault_lookup_accession`.
#[derive(Clone, Debug, Deserialize)]
pub struct LookupAccessionParams {
    #[serde(default)]
    pub vault: Option<String>,
    pub query: String,
    #[serde(default)]
    pub mode: McpLookupMode,
    #[serde(default = "default_lookup_limit")]
    pub limit: std::num::NonZeroU32,
    #[serde(default)]
    pub include: Vec<LookupIncludeField>,
    #[serde(default)]
    pub output_path: Option<String>,
}

impl LookupAccessionParams {
    #[inline]
    #[must_use]
    pub fn projection_mask(&self) -> LookupProjectionMask {
        LookupProjectionMask::from_slice(&self.include)
    }

    pub fn export_spec(&self) -> anyhow::Result<Option<McpExportSpec>> {
        McpExportSpec::parse_opt(self.output_path.as_deref())
    }
}

const fn default_lookup_limit() -> std::num::NonZeroU32 {
    std::num::NonZeroU32::MIN.saturating_add(4)
}

/// Alignment mode for `pvault_search_homologs` (`Option<SearchMode>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    #[default]
    #[serde(alias = "sequence_1d", alias = "homolog")]
    HomologAlign = 1,
    #[serde(alias = "3di", alias = "structural_3di")]
    Structural3Di = 2,
}

const _: () = assert!(core::mem::size_of::<Option<SearchMode>>() == 1);

impl SearchMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HomologAlign => "homolog_align",
            Self::Structural3Di => "structural_3di",
        }
    }
}

/// Closed 8-variant sort order for 3Di structural homology hits (`Option<Structural3DiSortOrder>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Structural3DiSortOrder {
    #[default]
    TmScoreDesc = 1,
    LddtDesc = 2,
    BitScoreDesc = 3,
    EValueAsc = 4,
    PctId3DiDesc = 5,
    PctId1dDesc = 6,
    SpanLenAsc = 7,
    SpanLenDesc = 8,
}

const _: () = assert!(core::mem::size_of::<Option<Structural3DiSortOrder>>() == 1);

impl Structural3DiSortOrder {
    /// Parses a wire sort identifier for `structural_3di` hits.
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "tm_score_desc" | "tm_score" | "default" | "score_desc" => Some(Self::TmScoreDesc),
            "lddt_desc" | "lddt" => Some(Self::LddtDesc),
            "bit_score_desc" | "bit_score" => Some(Self::BitScoreDesc),
            "evalue_asc" | "e_value_asc" | "e_value" | "evalue" => Some(Self::EValueAsc),
            "pct_id_3di_desc" | "pct_id_3di" | "3di_pct_id_desc" => Some(Self::PctId3DiDesc),
            "pct_id_1d_desc" | "pct_id_1d" | "pct_id_desc" | "pct_id" => Some(Self::PctId1dDesc),
            "len_asc" | "span_len_asc" | "seq_len_asc" => Some(Self::SpanLenAsc),
            "len_desc" | "span_len_desc" | "seq_len_desc" => Some(Self::SpanLenDesc),
            _ => None,
        }
    }

    /// Returns the canonical wire string identifier for this 3Di sort order.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TmScoreDesc => "tm_score_desc",
            Self::LddtDesc => "lddt_desc",
            Self::BitScoreDesc => "bit_score_desc",
            Self::EValueAsc => "evalue_asc",
            Self::PctId3DiDesc => "pct_id_3di_desc",
            Self::PctId1dDesc => "pct_id_1d_desc",
            Self::SpanLenAsc => "len_asc",
            Self::SpanLenDesc => "len_desc",
        }
    }

    /// Sorts a slice of [`P3dStructuralSearchHitDto`] in place using deterministic tie-breaking.
    pub fn sort_hits(self, hits: &mut [P3dStructuralSearchHitDto]) {
        hits.sort_unstable_by(|a, b| {
            let primary = match self {
                Self::TmScoreDesc => b.tm_score.total_cmp(&a.tm_score),
                Self::LddtDesc => b.lddt.unwrap_or(0.0).total_cmp(&a.lddt.unwrap_or(0.0)),
                Self::BitScoreDesc => b.bit_score.total_cmp(&a.bit_score),
                Self::EValueAsc => a.e_value.total_cmp(&b.e_value),
                Self::PctId3DiDesc => b.pct_id_3di.cmp(&a.pct_id_3di),
                Self::PctId1dDesc => b.pct_id_1d.cmp(&a.pct_id_1d),
                Self::SpanLenAsc => a.span_len.cmp(&b.span_len),
                Self::SpanLenDesc => b.span_len.cmp(&a.span_len),
            };
            primary
                .then_with(|| a.e_value.total_cmp(&b.e_value))
                .then_with(|| b.alignment_score.cmp(&a.alignment_score))
                .then_with(|| a.chain_id.cmp(&b.chain_id))
        });
    }
}

/// Typed parameters for `pvault_search_homologs`.
#[derive(Clone, Debug, Deserialize)]
pub struct SearchHomologsParams {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(alias = "pattern_or_query_seq")]
    pub query: String,
    #[serde(default)]
    pub mode: SearchMode,
    #[serde(rename = "where", default)]
    pub where_clause: Option<String>,
    #[serde(default, alias = "min_identity_pct", alias = "min_id")]
    pub min_pct_id: Option<u8>,
    #[serde(default, alias = "min_3di_id")]
    pub min_pct_id_3di: Option<u8>,
    #[serde(default)]
    pub min_cov: u8,
    #[serde(default)]
    pub max_e_value: Option<f64>,
    #[serde(default)]
    pub min_plddt: Option<u8>,
    #[serde(default)]
    pub max_b_factor: Option<f32>,
    #[serde(default)]
    pub dedup_by_protein: bool,
    #[serde(default)]
    pub comp_bias: Option<String>,
    #[serde(default)]
    pub scoring_mode: Option<String>,
    #[serde(default)]
    pub two_pass: Option<bool>,
    #[serde(default)]
    pub limit: Option<std::num::NonZeroU32>,
    #[serde(default, alias = "sort_by")]
    pub sort: Option<String>,
    #[serde(default)]
    pub include: Vec<SearchIncludeField>,
    #[serde(default)]
    pub output_path: Option<String>,
}

impl SearchHomologsParams {
    #[inline]
    #[must_use]
    pub fn projection_mask(&self) -> SearchProjectionMask {
        SearchProjectionMask::from_slice(&self.include)
    }

    pub fn export_spec(&self) -> anyhow::Result<Option<McpExportSpec>> {
        McpExportSpec::parse_opt(self.output_path.as_deref())
    }
}

/// Cohesive domain specification for optional phylogenetic subclade slicing inside `pvault_inspect_cluster`.
#[derive(Clone, Debug)]
pub struct PhylogenySliceSpec {
    pub node_id: Option<TreeNodeId>,
    pub algorithm: TreeAlgorithm,
    pub asr_model: AsrSubstitutionModel,
    pub sdp_constraints: Vec<ColumnConstraint>,
    pub max_leaves: TreeLeafLimit,
}

/// Typed parameters for `pvault_inspect_cluster` (including optional phylogenetic subclade slicing).
#[derive(Clone, Debug, Deserialize)]
pub struct InspectClusterParams {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    pub cluster_id: Option<u32>,
    #[serde(default)]
    pub family_name: Option<String>,
    #[serde(rename = "where", default)]
    pub where_clause: Option<String>,
    #[serde(default)]
    pub slice_subclade: bool,
    #[serde(default)]
    pub node_id: Option<u16>,
    #[serde(default)]
    pub algorithm: Option<String>,
    #[serde(default)]
    pub asr_model: Option<String>,
    #[serde(default)]
    pub sdp_rules: Option<String>,
    #[serde(default)]
    pub max_leaves: Option<u16>,
}

impl InspectClusterParams {
    /// Resolves optional phylogeny/subclade parameters into a strongly-typed [`PhylogenySliceSpec`].
    pub fn resolve_phylogeny_spec(&self) -> anyhow::Result<Option<PhylogenySliceSpec>> {
        let has_tree_param = self.slice_subclade
            || self.node_id.is_some()
            || self.algorithm.is_some()
            || self.asr_model.is_some()
            || self
                .sdp_rules
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            || self.max_leaves.is_some();
        if !has_tree_param {
            return Ok(None);
        }
        let asr_model = AsrSubstitutionModel::try_parse_opt(self.asr_model.as_deref())?;
        let sdp_constraints = match self
            .sdp_rules
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(rules_str) => ColumnConstraint::parse_rule_list(rules_str)?,
            None => Vec::new(),
        };
        let algorithm = TreeAlgorithm::parse(self.algorithm.as_deref());
        let max_leaves = TreeLeafLimit::new_clamped(self.max_leaves.unwrap_or(64));
        let node_id = match self.node_id {
            Some(raw) => Some(
                TreeNodeId::new(raw)
                    .ok_or_else(|| anyhow::anyhow!("Invalid phylogenetic TreeNodeId: {raw}"))?,
            ),
            None => None,
        };
        Ok(Some(PhylogenySliceSpec {
            node_id,
            algorithm,
            asr_model,
            sdp_constraints,
            max_leaves,
        }))
    }
}

/// Typed parameters for `pvault_evaluate_construct`.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct EvaluateConstructParams {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    pub cluster_id: Option<u32>,
    #[serde(default)]
    pub family_name: Option<String>,
    #[serde(default)]
    pub construct_seq: Option<String>,
    #[serde(default, alias = "fasta", alias = "query")]
    pub fasta_query: Option<String>,
    #[serde(default)]
    pub pairing_strategy: Option<String>,
    #[serde(default)]
    pub construct_seqs: Option<Vec<String>>,
    #[serde(default)]
    pub scan_mutagenesis_span: Option<pvault_core::types::MutagenesisSpanInput>,
    #[serde(default)]
    pub output_path: Option<String>,
    #[serde(rename = "where", default)]
    pub where_clause: Option<String>,
    #[serde(default)]
    pub include_epistasis: bool,
    #[serde(default)]
    pub include_rescue: bool,
    #[serde(default)]
    pub intent: Option<String>,
    #[serde(default)]
    pub max_active_cols: Option<usize>,
    #[serde(default)]
    pub top_k: Option<usize>,
}

impl EvaluateConstructParams {
    /// Resolves the requested compartment expression intent (defaulting to [`pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic`]).
    #[must_use]
    pub fn resolve_intent(&self) -> pvault_core::biophysics::ConstructCompartmentIntent {
        pvault_core::biophysics::ConstructCompartmentIntent::parse_str(self.intent.as_deref())
    }

    /// Resolves the multi-chain paralog pairing strategy (defaulting to greedy best-identity).
    #[must_use]
    pub fn resolve_pairing_strategy(&self) -> ParalogPairingStrategy {
        ParalogPairingStrategy::from_wire_strategy(self.pairing_strategy.as_deref(), 20)
    }

    /// Validates and returns the effective `fasta_or_seq` input (`""` when omitted), rejecting
    /// conflicting `construct_seq` vs. `fasta_query` or explicit non-amino-acid strings.
    pub fn resolve_fasta_or_seq(&self) -> anyhow::Result<&str> {
        let cs = self
            .construct_seq
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let fq = self
            .fasta_query
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let raw = match (cs, fq) {
            (Some(a), Some(b)) if a != b => {
                anyhow::bail!("Specify either construct_seq or fasta_query, not both")
            }
            (Some(a), _) => a,
            (None, Some(b)) => b,
            (None, None) => return Ok(""),
        };
        let parsed = pvault_query::service::parse_audit_chains_tolerant(raw);
        if parsed.chains.is_empty() {
            anyhow::bail!(
                "construct_seq / fasta_query must contain at least one canonical amino acid"
            );
        }
        Ok(raw)
    }

    /// Validates `max_active_cols` (`2..=64`, default `48`).
    pub fn resolve_max_active_cols(&self) -> anyhow::Result<usize> {
        match self.max_active_cols {
            Some(cols) => {
                anyhow::ensure!(
                    (2..=64).contains(&cols),
                    "max_active_cols must be in 2..=64 (got {cols})"
                );
                Ok(cols)
            }
            None => Ok(pvault_query::service::DEFAULT_MAX_ACTIVE_COLS),
        }
    }

    /// Validates `top_k` (`1..=64`, default `8`).
    pub fn resolve_top_k(&self) -> anyhow::Result<usize> {
        match self.top_k {
            Some(k) => {
                anyhow::ensure!((1..=64).contains(&k), "top_k must be in 1..=64 (got {k})");
                Ok(k)
            }
            None => Ok(8),
        }
    }

    /// Determines whether `ConstructAuditReportDto::epistasis` (`ColumnEpistasisReport`) should be populated.
    #[must_use]
    pub fn resolve_include_epistasis(&self, fasta_or_seq: &str) -> bool {
        let has_batch_or_dms = self.construct_seqs.as_ref().is_some_and(|v| !v.is_empty())
            || self.scan_mutagenesis_span.is_some();
        self.include_epistasis
            || self.max_active_cols.is_some()
            || (fasta_or_seq.is_empty() && !has_batch_or_dms)
    }
}

/// Typed parameters for `pvault_measure_3d_geometry`.
#[derive(Clone, Debug, Deserialize)]
pub struct Measure3dGeometryParams {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    pub seq_id: Option<u32>,
    #[serde(default)]
    pub accession: Option<String>,
    #[serde(default)]
    pub residue_pairs: Vec<[usize; 2]>,
    #[serde(default)]
    pub constellation: Option<String>,
    #[serde(rename = "where", default)]
    pub where_clause: Option<String>,
    #[serde(default)]
    pub export_pdb: bool,
    #[serde(default)]
    pub output_pdb_path: Option<String>,
    #[serde(default)]
    pub state_idx: u16,
}

impl Measure3dGeometryParams {
    /// Resolves `(seq_id, accession)` into a strongly-typed [`pvault_query::service::Measure3dTarget`].
    pub fn resolve_target(&self) -> anyhow::Result<pvault_query::service::Measure3dTarget> {
        use pvault_core::types::SeqId;
        use pvault_query::service::Measure3dTarget;
        if let Some(raw_id) = self.seq_id {
            let seq_id = SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid seq_id"))?;
            Ok(Measure3dTarget::BySeqId(seq_id))
        } else if let Some(ref acc) = self.accession
            && !acc.trim().is_empty()
        {
            Ok(Measure3dTarget::ByAccession(acc.trim().to_owned()))
        } else {
            anyhow::bail!("Either seq_id or accession must be provided")
        }
    }
}

/// Header format mode for `pvault_materialize_msa` (`Option<McpHeaderFormat>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum McpHeaderFormat {
    #[default]
    SeqId = 1,
    Accession = 2,
}

const _: () = assert!(core::mem::size_of::<Option<McpHeaderFormat>>() == 1);

/// Mutually exclusive domain ADT for `pvault_materialize_msa`.
#[derive(Clone, Debug)]
pub enum MsaSynthesisRequest {
    ClusterOrHandle {
        target: String,
        min_pct_id: Percentage,
        min_cov: Percentage,
        col_start: Option<u16>,
        col_count: Option<u16>,
        query_residues: Vec<Residue>,
        header_format: McpHeaderFormat,
        sdp_constraints: Vec<ColumnConstraint>,
    },
    ColabFoldMultimer {
        fasta_query: String,
        mode: ColabFoldSearchMode,
        pairing_strategy: ParalogPairingStrategy,
    },
}

/// Typed parameters for `pvault_materialize_msa` (monomer `.a3m` and `ColabFold` multimer `.tar.gz`).
#[derive(Clone, Debug, Deserialize)]
pub struct MaterializeMsaParams {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    pub handle_id_or_cluster_id: Option<String>,
    #[serde(default)]
    pub fasta_query: Option<String>,
    #[serde(default)]
    pub output_path: Option<String>,
    #[serde(default)]
    pub max_sequences: Option<usize>,
    #[serde(default)]
    pub min_pct_id: Option<u8>,
    #[serde(default)]
    pub min_cov: Option<u8>,
    #[serde(rename = "where", default)]
    pub where_clause: Option<String>,
    #[serde(default)]
    pub col_start: Option<u16>,
    #[serde(default)]
    pub col_count: Option<u16>,
    #[serde(default)]
    pub query_seq: Option<String>,
    #[serde(default)]
    pub header_format: McpHeaderFormat,
    #[serde(default)]
    pub subsampling: Option<String>,
    #[serde(default)]
    pub sdp_rules: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub pairing_strategy: Option<String>,
}

impl MaterializeMsaParams {
    /// Resolves wire parameters into a mutually exclusive [`MsaSynthesisRequest`].
    pub fn resolve_request(&self) -> anyhow::Result<MsaSynthesisRequest> {
        let target_opt = self
            .handle_id_or_cluster_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let fasta_opt = self
            .fasta_query
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        match (target_opt, fasta_opt) {
            (Some(_), Some(_)) => anyhow::bail!(
                "Specify either handle_id_or_cluster_id (for cluster/handle .a3m) or fasta_query (for ColabFold multimer synthesis), not both"
            ),
            (None, None) => {
                anyhow::bail!("Either handle_id_or_cluster_id or fasta_query must be provided")
            }
            (None, Some(fasta)) => {
                let parsed_chains = pvault_query::colabfold::parse_colabfold_fasta(fasta)?;
                let num_chains = parsed_chains.len().max(1);
                let mode = ColabFoldSearchMode::from_wire_mode(
                    self.mode.as_deref().unwrap_or("unpaired+paired"),
                    num_chains,
                );
                let pairing_strategy = ParalogPairingStrategy::from_wire_strategy(
                    self.pairing_strategy.as_deref(),
                    20,
                );
                Ok(MsaSynthesisRequest::ColabFoldMultimer {
                    fasta_query: fasta.to_owned(),
                    mode,
                    pairing_strategy,
                })
            }
            (Some(target), None) => {
                let min_pct_id = Percentage::new(self.min_pct_id.unwrap_or(0))
                    .ok_or_else(|| anyhow::anyhow!("min_pct_id must be in 0..=100"))?;
                let min_cov = Percentage::new(self.min_cov.unwrap_or(0))
                    .ok_or_else(|| anyhow::anyhow!("min_cov must be in 0..=100"))?;
                if matches!(self.col_count, Some(0)) {
                    anyhow::bail!("col_count must be > 0");
                }
                let query_residues = self
                    .query_seq
                    .as_deref()
                    .map(|q| q.bytes().filter_map(Residue::from_ascii).collect())
                    .unwrap_or_default();
                let sdp_constraints = match self
                    .sdp_rules
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(rules_str) => ColumnConstraint::parse_rule_list(rules_str)?,
                    None => Vec::new(),
                };
                Ok(MsaSynthesisRequest::ClusterOrHandle {
                    target: target.to_owned(),
                    min_pct_id,
                    min_cov,
                    col_start: self.col_start,
                    col_count: self.col_count,
                    query_residues,
                    header_format: self.header_format,
                    sdp_constraints,
                })
            }
        }
    }
}

fn schema_vault_overview() -> Value {
    json!({
        "name": "pvault_vault_overview",
        "description": "Inspect vault entity_kind, counts, default_vault, registered_vaults, and vault_groups.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault name." },
                "include": { "type": "array", "description": "Extra: 'sections', 'provenance'." }
            }
        }
    })
}

fn schema_lookup_accession() -> Value {
    json!({
        "name": "pvault_lookup_accession",
        "description": "Lookup records (full sequence, termini intactness, aligned_span) by accession, stem, prefix, seq_id, seq_hash, or domain_architecture.",
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "vault": { "type": "string", "description": "Vault, 'all', or 'v1,v2'." },
                "query": { "type": "string", "description": "Accession, stem, prefix, seq_id, or sequence." },
                "mode": {
                    "type": "string",
                    "enum": ["exact", "prefix", "stem", "seq_id", "seq_hash", "domain_architecture"],
                    "description": "Lookup mode (default 'exact')."
                },
                "limit": { "type": "integer", "description": "Max matches (default 5)." },
                "include": { "type": "array", "description": "Extra: 'cluster_delta', 'biophysics'." },
                "output_path": { "type": "string", "description": "Export path (.tsv, .jsonl, .fasta)." }
            }
        }
    })
}

fn schema_filter_metadata() -> Value {
    json!({
        "name": "pvault_filter_metadata",
        "description": "SQL-style WHERE filter across metadata, biophysics, arch, and motifs, returning a ResultSetHandleId and preview rows.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault, 'all', or 'v1,v2'." },
                "where": { "type": "string", "description": "WHERE filter or @h_xxxx handle." },
                "offset": { "type": "integer", "description": "0-based page offset." },
                "limit": { "type": "integer", "description": "Preview rows (0..=16)." },
                "sort": { "type": "string", "description": "Sort: seq_id_asc, len_desc, pct_id_desc, members_desc, gravy_asc, pi_asc, mw_desc." },
                "prosite_scan_mode": {
                    "type": "string",
                    "enum": ["centroid_fast", "deep"],
                    "description": "Motif scan depth."
                },
                "include": { "type": "array", "description": "Extra: sequence/biophysics/description/histograms." },
                "output_path": { "type": "string", "description": "Export path (.tsv, .jsonl, .fasta)." },
                "explain": { "type": "boolean", "description": "Explain plan." }
            }
        }
    })
}

fn schema_search_homologs() -> Value {
    json!({
        "name": "pvault_search_homologs",
        "description": "1D sequence or 3Di structural homolog search returning a ResultSetHandleId and top hits.",
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "vault": { "type": "string", "description": "Vault, group, 'all', or 'v1,v2'." },
                "query": { "type": "string", "description": "1D sequence, 3Di accession/sequence, or inline .pdb/.cif." },
                "mode": {
                    "type": "string",
                    "enum": ["homolog_align", "structural_3di"],
                    "description": "Search mode."
                },
                "where": { "type": "string", "description": "WHERE filter or @h_xxxx handle." },
                "min_pct_id": { "type": "integer", "description": "Min 1D % identity 0..=100 (default 20 in 1D, 0 in 3Di)." },
                "min_pct_id_3di": { "type": "integer", "description": "Min 3Di % identity 0..=100." },
                "min_cov": { "type": "integer", "description": "Min % coverage 0..=100." },
                "max_e_value": { "type": "number", "description": "Max E-value cutoff." },
                "min_plddt": { "type": "integer", "description": "Min predicted pLDDT 0..=100 (3Di)." },
                "max_b_factor": { "type": "number", "description": "Max experimental B-factor 0.5..=127.5 (3Di)." },
                "dedup_by_protein": { "type": "boolean", "description": "Collapse chains per protein stem (3Di)." },
                "comp_bias": {
                    "type": "string",
                    "enum": ["local_sliding_window", "none"],
                    "description": "Bias correction mode."
                },
                "scoring_mode": {
                    "type": "string",
                    "enum": ["blosum62", "entropy_weighted"],
                    "description": "1D scoring matrix."
                },
                "two_pass": { "type": "boolean", "description": "Two-pass sensitive search." },
                "limit": { "type": "integer", "description": "Max top hits (1..=32)." },
                "sort": { "type": "string", "description": "1D: score_desc, pct_id_desc, cov_desc, members_desc; 3Di: tm_score_desc, lddt_desc, bit_score_desc, evalue_asc." },
                "include": { "type": "array", "description": "Extra: 'sequence', 'description'." },
                "output_path": { "type": "string", "description": "Export path (.tsv, .jsonl, .fasta)." }
            }
        }
    })
}

fn schema_inspect_cluster() -> Value {
    json!({
        "name": "pvault_inspect_cluster",
        "description": "Inspect cluster conservation, Neff, foldability, and 3D hotspots, with optional subclade slicing and ASR.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault name." },
                "cluster_id": { "type": "integer", "description": "Numeric cluster_id." },
                "family_name": { "type": "string", "description": "Family accession/name." },
                "where": { "type": "string", "description": "WHERE filter or @h_xxxx handle." },
                "slice_subclade": { "type": "boolean", "description": "Build phylogeny, run ASR, and mint subclade handle." },
                "node_id": { "type": "integer", "description": "Tree node_id (defaults to root)." },
                "algorithm": {
                    "type": "string",
                    "enum": ["nj", "upgma"],
                    "description": "Tree algorithm."
                },
                "asr_model": {
                    "type": "string",
                    "enum": ["blosum62", "jukes-cantor"],
                    "description": "ASR model."
                },
                "sdp_rules": { "type": "string", "description": "SDP rules (e.g. '42=C,88=H')." },
                "max_leaves": { "type": "integer", "description": "Max leaves (default 64)." }
            }
        }
    })
}

fn schema_measure_3d_geometry() -> Value {
    json!({
        "name": "pvault_measure_3d_geometry",
        "description": "Measure NeRF 3D Ca/Cb distances, lDDT & TM-score, evaluate 3D triad constellations, or export PDB.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault name." },
                "seq_id": { "type": "integer", "description": "Numeric seq_id." },
                "accession": { "type": "string", "description": "Accession if seq_id omitted." },
                "residue_pairs": { "type": "array", "description": "Up to 16 1-based [res_i, res_j] pairs." },
                "constellation": { "type": "string", "description": "3D triad spec (e.g. 'S-H:2.5..5.5, H-D:2.5..5.0')." },
                "where": { "type": "string", "description": "WHERE filter or @h_xxxx handle for batch constellation." },
                "export_pdb": { "type": "boolean", "description": "Export backbone PDB." },
                "output_pdb_path": { "type": "string", "description": "Local PDB path." },
                "state_idx": { "type": "integer", "description": "0-based ensemble state index." }
            }
        }
    })
}

fn schema_materialize_msa() -> Value {
    json!({
        "name": "pvault_materialize_msa",
        "description": "Materialize .a3m MSA or ColabFold multimer .tar.gz bundle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault or group name." },
                "handle_id_or_cluster_id": { "type": "string", "description": "Handle ('h_0001'), cluster_id ('0'), or family." },
                "fasta_query": { "type": "string", "description": "FASTA query for ColabFold bundle." },
                "output_path": { "type": "string", "description": "Output path (.a3m or .tar.gz)." },
                "max_sequences": { "type": "integer", "description": "Max sequences (1000 or 10000)." },
                "min_pct_id": { "type": "integer", "description": "Min % identity 0..=100." },
                "min_cov": { "type": "integer", "description": "Min % coverage 0..=100." },
                "where": { "type": "string", "description": "WHERE filter scope." },
                "col_start": { "type": "integer", "description": "0-based start column." },
                "col_count": { "type": "integer", "description": "Column window count." },
                "query_seq": { "type": "string", "description": "Query sequence for projected MSA." },
                "header_format": {
                    "type": "string",
                    "enum": ["seq_id", "accession"],
                    "description": "Header format."
                },
                "subsampling": { "type": "string", "description": "'top_identity', 'hhfilter', or 'afcluster'." },
                "sdp_rules": { "type": "string", "description": "SDP rules (e.g. '42=C,88=H')." },
                "mode": {
                    "type": "string",
                    "enum": ["all", "unpaired", "paired"],
                    "description": "ColabFold mode."
                },
                "pairing_strategy": {
                    "type": "string",
                    "enum": ["greedy", "best", "operon"],
                    "description": "Paralog pairing strategy."
                }
            }
        }
    })
}

fn schema_evaluate_construct() -> Value {
    json!({
        "name": "pvault_evaluate_construct",
        "description": "Audit monomer/multimer constructs, ΔE fitness, batch ranking, & DMS/epistasis.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": { "type": "string", "description": "Vault name." },
                "cluster_id": { "type": "integer", "description": "Numeric cluster_id." },
                "family_name": { "type": "string", "description": "Family name." },
                "construct_seq": { "type": "string", "description": "Sequence or inline FASTA." },
                "fasta_query": { "type": "string", "description": "Monomer/multimer FASTA." },
                "pairing_strategy": { "type": "string", "enum": ["greedy", "best", "operon"], "description": "Multimer pairing." },
                "construct_seqs": { "type": "array", "description": "<=128 batch constructs." },
                "scan_mutagenesis_span": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": { "start": { "type": "integer" }, "end": { "type": "integer" } },
                            "required": ["start", "end"]
                        },
                        {
                            "type": "array",
                            "items": { "type": "integer" },
                            "minItems": 2,
                            "maxItems": 2
                        }
                    ],
                    "description": "1-based {start,end} or [start,end] DMS span (<=64)."
                },
                "output_path": { "type": "string", "description": "Full report JSON path." },
                "where": { "type": "string", "description": "WHERE filter or @h_xxxx." },
                "include_epistasis": { "type": "boolean", "description": "Include MI_APC couplings." },
                "include_rescue": { "type": "boolean", "description": "Include PROSS/SERp rescue." },
                "intent": { "type": "string", "enum": ["cytosolic", "secreted", "membrane"], "description": "Compartment intent." },
                "max_active_cols": { "type": "integer", "description": "Active cols (2..=64)." },
                "top_k": { "type": "integer", "description": "Top pairs/mutants (1..=64)." }
            }
        }
    })
}

/// Returns the static MCP `tools/list` schema payload for all 8 `pvault_*` tools (`< 8,192 B`).
#[must_use]
pub fn list_tools_payload() -> Value {
    json!({
        "tools": [
            schema_vault_overview(),
            schema_lookup_accession(),
            schema_filter_metadata(),
            schema_search_homologs(),
            schema_inspect_cluster(),
            schema_measure_3d_geometry(),
            schema_materialize_msa(),
            schema_evaluate_construct(),
        ]
    })
}

pub use crate::resources::{
    WhereDslTier, list_resource_templates_payload, list_resources_payload, read_resource_payload,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_mcp_tools_documented_in_mcp_server_md() {
        let mcp_doc = include_str!("../../../docs/mcp-server.md");
        let payload = list_tools_payload();
        let tools = payload["tools"]
            .as_array()
            .expect("list_tools_payload must contain tools array");
        assert_eq!(tools.len(), 8);
        for tool in tools {
            let name = tool["name"]
                .as_str()
                .expect("each MCP tool schema must have a string name");
            assert!(
                mcp_doc.contains(name),
                "MCP tool '{name}' is missing from pvault/docs/mcp-server.md (INV-DOC-SURFACE-SYNC-5)"
            );
        }
    }

    #[test]
    fn test_explain_schema_and_param_deserialization_parity() {
        let lookup: LookupAccessionParams =
            serde_json::from_value(json!({ "query": "P00533", "mode": "exact" }))
                .expect("LookupAccessionParams deserializes without explain");
        assert_eq!(lookup.query, "P00533");

        let search: SearchHomologsParams =
            serde_json::from_value(json!({ "query": "MKVLWAALLV", "mode": "homolog_align" }))
                .expect("SearchHomologsParams deserializes without explain");
        assert_eq!(search.query, "MKVLWAALLV");

        let filter: FilterMetadataParams =
            serde_json::from_value(json!({ "where": "len >= 50", "explain": true }))
                .expect("FilterMetadataParams deserializes with explain");
        assert!(filter.explain);

        let payload = list_tools_payload();
        let tools = payload["tools"].as_array().expect("tools array");
        for tool in tools {
            let name = tool["name"].as_str().expect("tool name");
            let has_explain_prop = tool["inputSchema"]["properties"]
                .as_object()
                .is_some_and(|props| props.contains_key("explain"));
            assert_eq!(
                has_explain_prop,
                name == "pvault_filter_metadata",
                "only pvault_filter_metadata exposes explain in tools/list (saw {name}: {has_explain_prop})"
            );
        }
    }
}
