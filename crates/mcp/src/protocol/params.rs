//! Typed MCP Tool Parameter ADTs, Niche-Optimized Projection Masks, and Wire Validations.

use pvault_core::types::Residue;
use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy};
use pvault_query::reader::{
    AsrSubstitutionModel, ColumnConstraint, TreeAlgorithm, TreeLeafLimit, TreeNodeId,
};
use pvault_query::service::P3dStructuralSearchHitDto;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Niche-optimized optional field projection for `pvault_vault_overview`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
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
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VaultOverviewParams {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "'sections','provenance'."))]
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
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum LookupIncludeField {
    ClusterDelta = 1,
    Biophysics = 2,
    Motifs = 3,
}

const _: () = assert!(core::mem::size_of::<Option<LookupIncludeField>>() == 1);

define_projection_mask! {
    /// Compact stack-allocated bitset of `LookupIncludeField` flags.
    pub struct LookupProjectionMask(LookupIncludeField) {
        has_cluster_delta => ClusterDelta,
        has_biophysics => Biophysics,
        has_motifs => Motifs,
    }
}

/// Niche-optimized optional field projection for `pvault_search_homologs`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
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

/// Validated bulk export specification for `lookup`, `query`, and `search`.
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

/// Typed parameters for `pvault_query` (strictly 4 fields; rejects legacy `pvault_filter_metadata` keys).
#[derive(Clone, Debug, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct QueryParams {
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "FROM <vault|v1 UNION v2|structures> [WHERE] [GROUP BY cluster] [ORDER BY] [LIMIT] [OFFSET] [PRECISION QUANTIZED|EXACT] [SELECT]."
        )
    )]
    pub query: String,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Plan only (omits rows and handle_id).")
    )]
    pub explain: bool,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Include histograms (default false).")
    )]
    pub histograms: bool,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Export .tsv/.jsonl/.fasta (<=5000).")
    )]
    pub output_path: Option<String>,
}

impl QueryParams {
    pub fn export_spec(&self) -> anyhow::Result<Option<McpExportSpec>> {
        McpExportSpec::parse_opt(self.output_path.as_deref())
    }
}

/// Lookup mode for `pvault_lookup_accession` (`Option<McpLookupMode>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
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
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct LookupAccessionParams {
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Vault, 'all', or 'v1,v2'.")
    )]
    pub vault: Option<String>,
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Accession, stem, prefix, seq_id, or seq.")
    )]
    pub query: String,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Mode (default 'exact')."))]
    pub mode: McpLookupMode,
    #[serde(default = "default_lookup_limit")]
    #[cfg_attr(feature = "schema", schemars(description = "Max (default 5)."))]
    pub limit: std::num::NonZeroU32,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "'cluster_delta','biophysics','motifs'.")
    )]
    pub include: Vec<LookupIncludeField>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Export .tsv/.jsonl/.fasta.")
    )]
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
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    #[default]
    #[serde(alias = "sequence_1d", alias = "homolog")]
    HomologAlign = 1,
    #[serde(rename = "structural_3di", alias = "3di")]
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

/// Closed 9-variant sort order for 3Di structural homology hits (`Option<Structural3DiSortOrder>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Structural3DiSortOrder {
    TmScoreDesc = 1,
    LddtDesc = 2,
    BitScoreDesc = 3,
    EValueAsc = 4,
    PctId3DiDesc = 5,
    PctId1dDesc = 6,
    SpanLenAsc = 7,
    SpanLenDesc = 8,
    #[default]
    StructuralScoreDesc = 9,
}

const _: () = assert!(core::mem::size_of::<Option<Structural3DiSortOrder>>() == 1);

impl Structural3DiSortOrder {
    /// Parses a wire sort identifier for `structural_3di` hits.
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "default" | "score_desc" | "structural_score_desc" => {
                Some(Self::StructuralScoreDesc)
            }
            "tm_score_desc" | "tm_score" => Some(Self::TmScoreDesc),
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
            Self::StructuralScoreDesc => "structural_score_desc",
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
        if self == Self::StructuralScoreDesc {
            hits.sort_unstable_by(|a, b| {
                let ka = pvault_core::search::Structural3DiRankKey::from_metrics(
                    a.bit_score,
                    a.e_value,
                    a.tm_score,
                    a.lddt,
                    a.alignment_score,
                    a.chain_id,
                );
                let kb = pvault_core::search::Structural3DiRankKey::from_metrics(
                    b.bit_score,
                    b.e_value,
                    b.tm_score,
                    b.lddt,
                    b.alignment_score,
                    b.chain_id,
                );
                ka.cmp_best_first(kb)
            });
            return;
        }
        hits.sort_unstable_by(|a, b| {
            let primary = match self {
                Self::StructuralScoreDesc => unreachable!("handled above"),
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
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SearchHomologsParams {
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Vault, group, 'all', or 'v1,v2'.")
    )]
    pub vault: Option<String>,
    #[serde(alias = "pattern_or_query_seq")]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "1D seq, 3Di acc/seq, or .pdb/.cif.")
    )]
    pub query: String,
    #[serde(default)]
    pub mode: SearchMode,
    #[serde(rename = "where", default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Optional SQL-like metadata filter expression or prior @h_xxxx result handle to restrict candidate sequences."
        )
    )]
    pub where_clause: Option<String>,
    #[serde(default, alias = "min_identity_pct", alias = "min_id")]
    #[cfg_attr(feature = "schema", schemars(description = "Min 1D %id."))]
    pub min_pct_id: Option<u8>,
    #[serde(default, alias = "min_3di_id")]
    #[cfg_attr(feature = "schema", schemars(description = "Min 3Di %id."))]
    pub min_pct_id_3di: Option<u8>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Min %cov."))]
    pub min_cov: u8,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Max E-value."))]
    pub max_e_value: Option<f64>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Dedup chains (3Di)."))]
    pub dedup_by_protein: bool,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "schema_comp_bias"))]
    pub comp_bias: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Enable two-pass adaptive alignment rescoring after fast Syncmer hit ranking (default true)."
        )
    )]
    pub two_pass: Option<bool>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Max (1..=32)."))]
    pub limit: Option<std::num::NonZeroU32>,
    #[serde(default, alias = "sort_by")]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "1D: score|pct_id|cov|members_desc; 3Di: structural_score|tm_score|lddt|bit_score_desc|evalue_asc"
        )
    )]
    pub sort: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "'sequence','description'.")
    )]
    pub include: Vec<SearchIncludeField>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Export .tsv/.jsonl/.fasta.")
    )]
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
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct InspectClusterParams {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    pub cluster_id: Option<u32>,
    #[serde(default)]
    pub family_name: Option<String>,
    #[serde(rename = "where", default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Optional SQL-like metadata filter expression or prior @h_xxxx result handle to restrict cluster members."
        )
    )]
    pub where_clause: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Tree+ASR+handle."))]
    pub slice_subclade: bool,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Tree node_id."))]
    pub node_id: Option<u16>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "schema_tree_algorithm"))]
    pub algorithm: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "schema_asr_model"))]
    pub asr_model: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Specificity-determining position constraints (1-based centroid col=AA, comma-separated, e.g. '42=C,88=H')."
        )
    )]
    pub sdp_rules: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Max leaves (64)."))]
    pub max_leaves: Option<u16>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Export .json/.nwk/.fasta.")
    )]
    pub output_path: Option<String>,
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
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct EvaluateConstructParams {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    pub cluster_id: Option<u32>,
    #[serde(default)]
    pub family_name: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Optional wild-type parent (vault/.p3d accession, FASTA, or raw AA sequence; auto-enables include_epistasis unless false)."
        )
    )]
    pub parent: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Single-chain raw amino acid sequence or inline FASTA to audit; omit if supplying fasta_query."
        )
    )]
    pub construct_seq: Option<String>,
    #[serde(default, alias = "fasta", alias = "query")]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Single- or multi-chain FASTA (or ':'-delimited raw chains) for monomer/multimer audit; mutually exclusive with construct_seq."
        )
    )]
    pub fasta_query: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "schema_pairing_strategy"))]
    pub pairing_strategy: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "schema_construct_seqs"))]
    pub construct_seqs: Option<Vec<String>>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "1-based inclusive window {start,end} or [start,end] (<=64 cols) for in-silico saturation mutagenesis."
        )
    )]
    pub scan_mutagenesis_span: Option<pvault_core::types::MutagenesisSpanInput>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Report JSON path."))]
    pub output_path: Option<String>,
    #[serde(rename = "where", default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Optional SQL-like metadata filter expression or prior @h_xxxx result handle to scope homolog/cluster selection."
        )
    )]
    pub where_clause: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Opt-in MI_APC co-evolutionary couplings and 3D/MSA fitness scoring (default false for sequence audits; true for cluster-only lookups)."
        )
    )]
    pub include_epistasis: Option<bool>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "PROSS/SERp rescue."))]
    pub include_rescue: bool,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(schema_with = "schema_compartment_intent")
    )]
    pub intent: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "schema_expression_host"))]
    pub host: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "1D APC-MI active-col cap (2..=64, def 48); deep-MSA Potts expands up to 256 across apc_background_corrected & contact3d_gated (contact3d_gated filters pairs <=12A)."
        )
    )]
    pub max_active_cols: Option<usize>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Top-k (1..=64)."))]
    pub top_k: Option<usize>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "schema_audit_detail"))]
    pub detail: Option<pvault_audit::AuditDetailLevel>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Include 17-point pH 5.5-9.5 titration curves (default false unless detail='full')."
        )
    )]
    pub include_curves: Option<bool>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "schema_dna_input_mode"))]
    pub dna_input_mode: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Emit codon-optimized DNA, QC & primers.")
    )]
    pub emit_dna: bool,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Restriction enzymes or 4-12bp motifs to avoid.")
    )]
    pub avoid_enzymes: Option<Vec<String>>,
}

impl EvaluateConstructParams {
    /// Strictly resolves the requested compartment expression intent (defaulting to
    /// [`pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic`] when omitted/blank,
    /// and rejecting unknown strings or legacy aliases).
    pub fn resolve_intent(
        &self,
    ) -> anyhow::Result<pvault_core::biophysics::ConstructCompartmentIntent> {
        pvault_query::service::catalog::parse_strict_compartment_intent(self.intent.as_deref())
    }

    /// Strictly resolves the requested expression host (defaulting to
    /// [`pvault_core::biophysics::ExpressionHost::Auto`] when omitted/blank, and rejecting
    /// unknown strings or aliases).
    pub fn resolve_host(&self) -> anyhow::Result<pvault_core::biophysics::ExpressionHost> {
        pvault_core::biophysics::ExpressionHost::parse_strict(self.host.as_deref())
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Strictly resolves the requested coding-DNA input mode (`off`, `longest_orf`, or `frame1`).
    pub fn resolve_dna_input_mode(&self) -> anyhow::Result<pvault_core::dna::DnaInputMode> {
        pvault_core::dna::DnaInputMode::parse_strict(self.dna_input_mode.as_deref())
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Validates and returns the effective `fasta_or_seq` input (`""` when omitted), respecting
    /// `dna_input_mode` and `transl_table` in the pre-residue stage (`INV-DNA-PRE-RESIDUE-STAGE-3`).
    pub fn resolve_fasta_or_seq_with_dna(
        &self,
        dna_mode: pvault_core::dna::DnaInputMode,
        transl_table: pvault_core::dna::DnaTranslTable,
    ) -> anyhow::Result<&str> {
        let cs = self
            .construct_seq
            .as_deref()
            .map(pvault_core::epistasis::trim_bom_and_whitespace)
            .filter(|s| !s.is_empty());
        let fq = self
            .fasta_query
            .as_deref()
            .map(pvault_core::epistasis::trim_bom_and_whitespace)
            .filter(|s| !s.is_empty());
        let raw = match (cs, fq) {
            (Some(a), Some(b)) if a != b => {
                anyhow::bail!("Specify either construct_seq or fasta_query, not both")
            }
            (Some(a), _) => a,
            (None, Some(b)) => b,
            (None, None) => return Ok(""),
        };
        let parsed =
            pvault_audit::parse_audit_chains_tolerant_with_dna(raw, dna_mode, transl_table);
        if parsed.chains.is_empty() {
            anyhow::bail!(
                "construct_seq / fasta_query must contain at least one canonical amino acid or valid coding DNA ORF"
            );
        }
        Ok(raw)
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
            .map(pvault_core::epistasis::trim_bom_and_whitespace)
            .filter(|s| !s.is_empty());
        let fq = self
            .fasta_query
            .as_deref()
            .map(pvault_core::epistasis::trim_bom_and_whitespace)
            .filter(|s| !s.is_empty());
        let raw = match (cs, fq) {
            (Some(a), Some(b)) if a != b => {
                anyhow::bail!("Specify either construct_seq or fasta_query, not both")
            }
            (Some(a), _) => a,
            (None, Some(b)) => b,
            (None, None) => return Ok(""),
        };
        let parsed = pvault_audit::parse_audit_chains_tolerant(raw);
        if parsed.chains.is_empty() {
            anyhow::bail!(
                "construct_seq / fasta_query must contain at least one canonical amino acid"
            );
        }
        Ok(raw)
    }

    /// Validates `construct_seqs` immediately before target resolution (`INV-W5A-MCP-INPUT-2`),
    /// rejecting explicit empty arrays (`[]`), oversized batches (`> 128`), or blank entries.
    pub fn validate_construct_seqs(&self) -> anyhow::Result<Option<&[String]>> {
        const MAX_BATCH_CONSTRUCT_SEQS: usize = 128;
        let Some(seqs) = self.construct_seqs.as_deref() else {
            return Ok(None);
        };
        anyhow::ensure!(
            !seqs.is_empty(),
            "construct_seqs must contain at least 1 sequence (got 0)"
        );
        anyhow::ensure!(
            seqs.len() <= MAX_BATCH_CONSTRUCT_SEQS,
            "construct_seqs must contain 1..={MAX_BATCH_CONSTRUCT_SEQS} sequences (got {})",
            seqs.len()
        );
        for (idx, item) in seqs.iter().enumerate() {
            anyhow::ensure!(
                !pvault_core::epistasis::trim_bom_and_whitespace(item).is_empty(),
                "construct_seqs[{idx}] must not be empty"
            );
        }
        Ok(Some(seqs))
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
            None => Ok(pvault_audit::ConstructAuditDefaults::MAX_ACTIVE_COLS),
        }
    }

    /// Validates `top_k` (`1..=64`, default `8`).
    pub fn resolve_top_k(&self) -> anyhow::Result<usize> {
        match self.top_k {
            Some(k) => {
                anyhow::ensure!((1..=64).contains(&k), "top_k must be in 1..=64 (got {k})");
                Ok(k)
            }
            None => Ok(pvault_audit::ConstructAuditDefaults::MCP_TOP_K),
        }
    }

    /// Determines whether `ConstructAuditReportDto::epistasis` (`ColumnEpistasisReport`) should be populated
    /// using the canonical Stage 0 [`pvault_audit::ConstructAuditDefaults`] SSOT (`INV-PR2-DEFAULTS-SSOT-1`).
    #[must_use]
    pub fn resolve_include_epistasis(&self, fasta_or_seq: &str) -> bool {
        let has_batch_or_dms = self.construct_seqs.as_ref().is_some_and(|v| !v.is_empty())
            || self.scan_mutagenesis_span.is_some();
        let has_cluster_or_where = self.cluster_id.is_some()
            || self
                .family_name
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            || self
                .where_clause
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());
        let target = pvault_audit::AuditTargetKind::classify(
            !pvault_core::epistasis::trim_bom_and_whitespace(fasta_or_seq).is_empty(),
            has_batch_or_dms,
            has_cluster_or_where,
        );
        let has_explicit_parent = self
            .parent
            .as_deref()
            .is_some_and(|s| !pvault_core::epistasis::trim_bom_and_whitespace(s).is_empty());
        pvault_audit::ConstructAuditDefaults::resolve_include_epistasis(
            pvault_audit::EpistasisResolutionInput {
                explicit_include_epistasis: self.include_epistasis,
                target,
                has_explicit_max_active_cols: self.max_active_cols.is_some(),
                has_explicit_parent,
            },
        )
    }
}

/// Typed parameters for `pvault_measure_3d_geometry` (single-structure target required).
#[derive(Clone, Debug, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Measure3dGeometryParams {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "seq_id (or accession)."))]
    pub seq_id: Option<u32>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Accession (or seq_id)."))]
    pub accession: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "<=16 [r1,r2] pairs."))]
    pub residue_pairs: Vec<[usize; 2]>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "3D catalytic triad/site pattern in Cβ–Cβ Å (append ':ca' for Cα–Cα, e.g. 'H-D-S:4.5,6.0')."
        )
    )]
    pub constellation: Option<String>,
    #[serde(default)]
    pub export_pdb: bool,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "PDB path."))]
    pub output_pdb_path: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "0-based state."))]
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
            anyhow::bail!(
                "Either seq_id or accession must be provided (for vault-wide 3D constellation screening, use pvault_query with WHERE triad = '...')"
            )
        }
    }
}

/// Header format mode for `pvault_materialize_msa` (`Option<McpHeaderFormat>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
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
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MaterializeMsaParams {
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Vault/group."))]
    pub vault: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Handle, cluster_id, or family.")
    )]
    pub handle_id_or_cluster_id: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Multi-chain FASTA or ':'-separated sequences for ColabFold multimer MSA bundle synthesis."
        )
    )]
    pub fasta_query: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Path (.a3m/.tar.gz)."))]
    pub output_path: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Max seqs."))]
    pub max_sequences: Option<usize>,
    #[serde(rename = "where", default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Optional SQL-like metadata filter expression or prior @h_xxxx result handle (pct_id/cov to cluster centroid)."
        )
    )]
    pub where_clause: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "0-based col."))]
    pub col_start: Option<u16>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Number of aligned columns to slice from col_start.")
    )]
    pub col_count: Option<u16>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Projected query."))]
    pub query_seq: Option<String>,
    #[serde(default)]
    pub header_format: McpHeaderFormat,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "'top_identity'|'hhfilter'|'afcluster'.")
    )]
    pub subsampling: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Specificity-determining position constraints (1-based centroid col=AA, comma-separated, e.g. '42=C,88=H')."
        )
    )]
    pub sdp_rules: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "schema_msa_mode"))]
    pub mode: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "schema_pairing_strategy"))]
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

#[cfg(feature = "schema")]
fn schema_comp_bias(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "string",
        "enum": ["local_sliding_window", "none"],
        "description": "Composition-bias correction for 1D homolog alignment ('local_sliding_window' default, or 'none')."
    })
}

#[cfg(feature = "schema")]
fn schema_tree_algorithm(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "string",
        "enum": ["nj", "upgma"]
    })
}

#[cfg(feature = "schema")]
fn schema_asr_model(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "string",
        "enum": ["lg", "wag", "jukes-cantor"]
    })
}

#[cfg(feature = "schema")]
fn schema_msa_mode(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "string",
        "enum": ["all", "unpaired", "paired"]
    })
}

#[cfg(feature = "schema")]
fn schema_pairing_strategy(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "string",
        "enum": ["greedy", "best", "operon"]
    })
}

#[cfg(feature = "schema")]
fn schema_compartment_intent(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "string",
        "enum": ["cytosolic", "secreted", "membrane"]
    })
}

#[cfg(feature = "schema")]
fn schema_expression_host(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "string",
        "enum": ["auto", "e_coli", "mammalian", "insect", "yeast"]
    })
}

#[cfg(feature = "schema")]
fn schema_audit_detail(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "string",
        "enum": ["summary", "standard", "full"]
    })
}

#[cfg(feature = "schema")]
fn schema_dna_input_mode(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "string",
        "enum": ["off", "longest_orf", "frame1"]
    })
}

#[cfg(feature = "schema")]
fn schema_construct_seqs(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "array",
        "items": { "type": "string" },
        "minItems": 1,
        "maxItems": 128,
        "description": "1..=128 batch seqs."
    })
}
