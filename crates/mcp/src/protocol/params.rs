//! Typed Lean MCP Tool Parameter ADTs, Polymorphic Target Selectors, and Wire Validations
//! (`pvault_mcp::protocol::params`, `RM-168`, `INV-MCP-LEAN-OPINIONATED-SURFACE-1`).

use pvault_core::types::{Residue, SeqId};
use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy};
use pvault_query::reader::{
    AsrSubstitutionModel, ColumnConstraint, TreeAlgorithm, TreeLeafLimit, TreeNodeId,
};
use pvault_query::service::{Measure3dTarget, P3dStructuralSearchHitDto};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

/// Closed 1-byte transport discriminator governing transport-scoped MCP `tools/list` schema
/// projection (`INV-MCP-TRANSPORT-SCOPED-SCHEMA-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum McpTransportKind {
    /// Local `stdio` transport (`pvault serve-mcp`): advertises `output_path` on the 6 export tools.
    #[default]
    LocalStdio = 1,
    /// Remote Streamable HTTP transport (`POST /mcp`): omits `output_path` from `tools/list` and
    /// rejects client-supplied `output_path` prior to tool dispatch.
    RemoteHttp = 2,
}

const _: () = assert!(core::mem::size_of::<Option<McpTransportKind>>() == 1);

/// Polymorphic target identifier accepting either an integer ID (`42`) or string (`"42"`, `"PF00069"`,
/// `"P04637"`, `"@h_0001"`, or FASTA) across MCP tool surfaces (`INV-MCP-LEAN-OPINIONATED-SURFACE-1`).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(untagged)]
pub enum McpTargetId {
    NumericId(u32),
    Text(String),
}

impl McpTargetId {
    /// Resolves into `(Option<u32>, Option<&str>)` matching `(cluster_id, family_name)` selectors.
    pub fn resolve_cluster_or_family(&self) -> anyhow::Result<(Option<u32>, Option<&str>)> {
        match self {
            Self::NumericId(id) => Ok((Some(*id), None)),
            Self::Text(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    anyhow::bail!("Cluster/family target must not be empty");
                }
                if let Ok(id) = trimmed.parse::<u32>() {
                    Ok((Some(id), None))
                } else {
                    Ok((None, Some(trimmed)))
                }
            }
        }
    }

    /// Resolves into a [`Measure3dTarget`] (`BySeqId` for integers/digit-only strings, else `ByAccession`).
    pub fn resolve_measure_3d_target(&self) -> anyhow::Result<Measure3dTarget> {
        match self {
            Self::NumericId(raw_id) => {
                let seq_id =
                    SeqId::new(*raw_id).ok_or_else(|| anyhow::anyhow!("Invalid seq_id"))?;
                Ok(Measure3dTarget::BySeqId(seq_id))
            }
            Self::Text(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    anyhow::bail!(
                        "accession must not be empty (provide an accession like 'P04637', PDB chain like '1A2B_A', or numeric seq_id)"
                    );
                }
                if trimmed.bytes().all(|b| b.is_ascii_digit())
                    && let Ok(raw_id) = trimmed.parse::<u32>()
                {
                    let seq_id =
                        SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid seq_id"))?;
                    return Ok(Measure3dTarget::BySeqId(seq_id));
                }
                Ok(Measure3dTarget::ByAccession(trimmed.to_owned()))
            }
        }
    }
}

/// Returns a concise actionable migration hint when a caller passes a retired/legacy MCP key
/// rejected by `#[serde(deny_unknown_fields)]` (`INV-MCP-LEAN-OPINIONATED-SURFACE-1`).
#[must_use]
fn retired_evaluate_construct_field_hint(field: &str) -> Option<&'static str> {
    match field {
        "construct_seq" | "fasta_query" | "fasta" | "query" => Some("use 'sequence' instead"),
        "cluster_id" | "family_name" => {
            Some("use 'cluster' instead (accepts integer cluster_id or family name)")
        }
        "dna_input_mode" => Some(
            "use 'translate_dna: true' for strict frame1 CDS translation (or CLI/REST for longest_orf)",
        ),
        "include_rescue" => Some(
            "removed across all surfaces; use factual surface_audit, dms_window, and batch ranking instead",
        ),
        "parent_chain" => Some(
            "trimmed from MCP; encode chain as '<path>#<chain>' or '@s_<16-hex>#<chain>' in 'parent', or use CLI/REST",
        ),
        "where" | "detail" | "include_curves" | "max_active_cols" | "top_k"
        | "pairing_strategy" | "avoid_enzymes" => Some(
            "trimmed from MCP (uses tuned defaults); use CLI 'pvault audit' or REST POST /api/v1/construct/audit for full flags",
        ),
        "mass_basis"
        | "tolerance_da"
        | "tolerance_ppm"
        | "missed_cleavages"
        | "carbamidomethyl_cys"
        | "oligomer_copies"
        | "cofactors" => Some(
            "trimmed from MCP (uses tuned defaults alongside observed_mass_da/digest_protease); use CLI 'pvault ms', REST POST /api/v1/biophysics/mass-spec, or REST POST /api/v1/construct/audit for full mass-spec tuning",
        ),
        _ => None,
    }
}

#[must_use]
pub fn retired_mcp_field_hint(tool_name: &str, field: &str) -> Option<&'static str> {
    if tool_name == "pvault_evaluate_construct" {
        return retired_evaluate_construct_field_hint(field);
    }
    match (tool_name, field) {
        ("pvault_materialize_msa", "handle_id_or_cluster_id" | "fasta_query") => Some(
            "use 'target' instead (accepts @h_xxxx handle, cluster_id, family, or FASTA/':' chains)",
        ),
        (
            "pvault_materialize_msa",
            "col_start" | "col_count" | "query_seq" | "header_format" | "subsampling" | "sdp_rules"
            | "pairing_strategy",
        ) => Some(
            "trimmed from MCP (uses tuned defaults); use CLI 'pvault msa' or REST for full flags",
        ),
        ("pvault_inspect_cluster", "cluster_id" | "family_name") => {
            Some("use 'target' instead (accepts integer cluster_id or family name)")
        }
        ("pvault_inspect_cluster", "algorithm" | "asr_model" | "top_k") => Some(
            "trimmed from MCP (locks algorithm='nj', metric='lg_gamma4_ml', asr_model='lg'); use CLI or REST /api/v1/cluster/{id}/{inspect,tree,asr,contrast} for custom values",
        ),
        ("pvault_measure_3d_geometry", "seq_id") => {
            Some("pass numeric seq_id or accession string via 'accession'")
        }
        ("pvault_measure_3d_geometry", "export_pdb" | "output_pdb_path" | "state_idx") => Some(
            "retired from MCP (locks state_idx=0); use CLI 'pvault measure-3d' or REST /api/v1/seq/{id}/export.pdb for PDB export",
        ),
        ("pvault_measure_3d_geometry", "interface_cutoff_a" | "interface_cutoff") => Some(
            "trimmed from MCP (locks canonical 4.5 A heavy-atom cutoff); use CLI 'pvault measure-3d --interface-cutoff' or REST /api/v1/seq/{id}/geometry for custom cutoffs (0.5..=12.0 A)",
        ),
        ("pvault_search_homologs", "query_chain" | "chain") => Some(
            "trimmed from MCP; encode chain as '<path>#<chain>' or '@s_<16-hex>#<chain>' in 'query', or use CLI/REST",
        ),
        (
            "pvault_search_homologs",
            "comp_bias" | "two_pass" | "dedup_by_protein" | "min_pct_id_3di" | "max_e_value"
            | "sort" | "sort_by" | "include",
        ) => Some(
            "trimmed from MCP (uses tuned defaults); use CLI 'pvault search' or REST POST /api/v1/search for full flags",
        ),
        ("pvault_search_homologs", "pattern_or_query_seq") => Some("use 'query' instead"),
        ("pvault_search_homologs", "min_identity_pct" | "min_id") => {
            Some("use 'min_pct_id' instead")
        }
        ("pvault_lookup_accession", "include") => Some(
            "trimmed from MCP (always includes biophysics and motifs); use REST GET /api/v1/lookup for custom enrichment",
        ),
        ("pvault_query", "explain") => Some(
            "trimmed from MCP; use CLI 'pvault query --explain' or REST POST /api/v1/query with explain=true",
        ),
        ("pvault_vault_overview", "include") => Some(
            "trimmed from MCP (always returns counts, entity_kind, vaults, groups, and concise provenance)",
        ),
        (
            "pvault_optimize_construct",
            "sequence" | "accession" | "parent" | "cluster" | "fasta" | "pdb",
        ) => Some("use 'target' instead (accepts accession, sequence/FASTA, @s_<hex>, or cluster)"),
        (
            "pvault_optimize_construct",
            "min_mutations" | "max_mutations" | "min_muts" | "max_muts",
        ) => Some("use 'budget' instead (e.g. '1-3' or '3'); or use CLI/REST for separate min/max"),
        (
            "pvault_optimize_construct",
            "strategy"
            | "seed"
            | "allowed_aas"
            | "auto_lock_functional"
            | "check_developability"
            | "min_hamming"
            | "min_pairwise_hamming"
            | "host"
            | "output_path",
        ) => Some(
            "trimmed from MCP (locks auto_lock_functional=true, check_developability=true, strategy='beam_then_mcmc'); use CLI 'pvault optimize-construct' or REST POST /api/v1/construct/optimize for full flags",
        ),
        _ => None,
    }
}

/// Deserializes strict `#[serde(deny_unknown_fields)]` MCP tool parameters, enriching unknown-field
/// errors with contextual migration hints (`INV-MCP-LEAN-OPINIONATED-SURFACE-1`).
pub fn deserialize_mcp_params<T: DeserializeOwned>(
    tool_name: &str,
    args: &Value,
) -> anyhow::Result<T> {
    serde_json::from_value::<T>(args.clone()).map_err(|err| {
        let msg = err.to_string();
        if let Some(after_prefix) = msg.strip_prefix("unknown field `")
            && let Some((unknown_key, _)) = after_prefix.split_once('`')
            && let Some(hint) = retired_mcp_field_hint(tool_name, unknown_key)
        {
            return anyhow::anyhow!("{msg} (hint: {hint})");
        }
        anyhow::anyhow!("{msg}")
    })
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

/// Typed parameters for `pvault_vault_overview` (1 parameter).
#[derive(Clone, Debug, Default, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VaultOverviewParams {
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Vault or group."))]
    pub vault: Option<String>,
}

impl VaultOverviewParams {
    /// Locked opinionated MCP projection: always include concise provenance, omit byte-level sections.
    #[inline]
    #[must_use]
    pub fn projection_mask(&self) -> OverviewProjectionMask {
        OverviewProjectionMask::from_slice(&[OverviewIncludeField::Provenance])
    }
}

/// Niche-optimized optional field projection for `pvault_lookup_accession`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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

/// Typed parameters for `pvault_query` (2 HTTP params; +`output_path` on `stdio`).
#[derive(Clone, Debug, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct QueryParams {
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "FROM <vault|structures> [WHERE family/clade/motif/arch='PF1~PF2'/...] [GROUP BY cluster] [ORDER BY ...] [LIMIT n] [OFFSET n] [SELECT ...]."
        )
    )]
    pub query: String,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Include length & taxonomy histograms.")
    )]
    pub histograms: bool,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Export .tsv/.jsonl/.fasta (<=5000 rows).")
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

/// Typed parameters for `pvault_lookup_accession` (4 HTTP params; +`output_path` on `stdio`).
#[derive(Clone, Debug, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LookupAccessionParams {
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Vault, 'all', or 'v1,v2'.")
    )]
    pub vault: Option<String>,
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Protein accession/stem (e.g. P04637), prefix, seq_id, or seq.")
    )]
    pub query: String,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Mode (default 'exact', auto-falls back to stem/seq_hash; domain_architecture takes accession)."
        )
    )]
    pub mode: McpLookupMode,
    #[serde(default = "default_lookup_limit")]
    #[cfg_attr(feature = "schema", schemars(description = "Max rows (default 5)."))]
    pub limit: std::num::NonZeroU32,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Export .tsv/.jsonl/.fasta.")
    )]
    pub output_path: Option<String>,
}

impl LookupAccessionParams {
    /// Locked opinionated MCP projection: always include `O(1)` Section 6 biophysics and motifs.
    #[inline]
    #[must_use]
    pub fn projection_mask(&self) -> LookupProjectionMask {
        LookupProjectionMask::from_slice(&[
            LookupIncludeField::Biophysics,
            LookupIncludeField::Motifs,
        ])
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
                let ka = pvault_core::search::Structural3DiRankKey::from_optional_metrics(
                    a.bit_score,
                    a.e_value,
                    a.tm_score,
                    a.lddt,
                    a.alignment_score,
                    a.chain_id,
                );
                let kb = pvault_core::search::Structural3DiRankKey::from_optional_metrics(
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
                Self::TmScoreDesc => {
                    let tm_a = a.tm_score.filter(|v| v.is_finite()).unwrap_or(-1.0);
                    let tm_b = b.tm_score.filter(|v| v.is_finite()).unwrap_or(-1.0);
                    tm_b.total_cmp(&tm_a)
                }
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

/// Typed parameters for `pvault_search_homologs` (7 HTTP params; +`output_path` on `stdio`).
#[derive(Clone, Debug, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SearchHomologsParams {
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Vault, group, or 'all'."))]
    pub vault: Option<String>,
    #[cfg_attr(
        feature = "schema",
        schemars(description = "AA seq, 3Di acc/seq, .pdb/.cif, or @s_xxxx[#C].")
    )]
    pub query: String,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "'homolog_align' or 'structural_3di'.")
    )]
    pub mode: SearchMode,
    #[serde(rename = "where", default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "WHERE filter or @h_xxxx handle.")
    )]
    pub where_clause: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Min 1D % identity (default 20/0).")
    )]
    pub min_pct_id: Option<u8>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Min % coverage."))]
    pub min_cov: u8,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Max hits (1..=32, default 10).")
    )]
    pub limit: Option<std::num::NonZeroU32>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Export .tsv/.jsonl/.fasta.")
    )]
    pub output_path: Option<String>,
}

impl SearchHomologsParams {
    /// Locked opinionated MCP projection: include protein descriptions (`O(1)` hot read), omit full sequences.
    #[inline]
    #[must_use]
    pub fn projection_mask(&self) -> SearchProjectionMask {
        SearchProjectionMask::from_slice(&[SearchIncludeField::Description])
    }

    pub fn export_spec(&self) -> anyhow::Result<Option<McpExportSpec>> {
        McpExportSpec::parse_opt(self.output_path.as_deref())
    }
}

/// Cohesive domain specification for optional phylogenetic subclade slicing & convergence scanning
/// inside `pvault_inspect_cluster`.
#[derive(Clone, Debug)]
pub struct PhylogenySliceSpec {
    pub node_id: Option<TreeNodeId>,
    pub algorithm: TreeAlgorithm,
    pub asr_model: AsrSubstitutionModel,
    pub sdp_constraints: Vec<ColumnConstraint>,
    pub raw_sdp_rules: Option<String>,
    pub max_leaves: TreeLeafLimit,
    pub outgroup: Option<String>,
    pub slice_subclade: bool,
    pub scan_convergence: bool,
}

/// Default leaf cap for MCP `pvault_inspect_cluster` phylogenetic subclade slicing (`64`).
pub const DEFAULT_MCP_TREE_LEAVES: u16 = 64;

/// Typed parameters for `pvault_inspect_cluster` (10 HTTP params; +`output_path` on `stdio`).
#[derive(Clone, Debug, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct InspectClusterParams {
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Vault name."))]
    pub vault: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Cluster ID, family, or @h_xxxx.")
    )]
    pub target: Option<McpTargetId>,
    #[serde(rename = "where", default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "WHERE filter or @h_xxxx handle.")
    )]
    pub where_clause: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Slice LG+Γ4+F ML-NNI subclade @h_xxxx.")
    )]
    pub slice_subclade: bool,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Tree node_id to slice."))]
    pub node_id: Option<u16>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "SDP rules e.g. '42=C,88=H'.")
    )]
    pub sdp_rules: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Tree leaves (2..=256, def 64).")
    )]
    pub max_leaves: Option<u16>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Outgroup acc, taxon/clade, or @h_xxxx.")
    )]
    pub outgroup: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Scan CTMC convergence & rate shifts.")
    )]
    pub scan_convergence: bool,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Contrast clade (@h_xxxx or WHERE).")
    )]
    pub contrast_with: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Export .json/.nwk/.fasta/.tsv.")
    )]
    pub output_path: Option<String>,
}

impl InspectClusterParams {
    /// Resolves `target` into `(Option<u32>, Option<&str>)`.
    pub fn resolve_target(&self) -> anyhow::Result<(Option<u32>, Option<&str>)> {
        match self.target {
            Some(ref t) => t.resolve_cluster_or_family(),
            None => Ok((None, None)),
        }
    }

    /// Returns the trimmed non-empty `contrast_with` selector when contrastive SDP mode is requested.
    #[inline]
    #[must_use]
    pub fn resolve_contrast_with(&self) -> Option<&str> {
        self.contrast_with
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    /// Returns `true` iff any phylogenetic subclade-slicing, outgroup, or convergence knob was supplied.
    #[inline]
    #[must_use]
    pub fn has_phylogeny_params(&self) -> bool {
        self.slice_subclade
            || self.scan_convergence
            || self.node_id.is_some()
            || self.max_leaves.is_some()
            || self
                .outgroup
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            || self
                .sdp_rules
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
    }

    /// Resolves optional phylogeny/subclade/convergence parameters into a strongly-typed
    /// [`PhylogenySliceSpec`] with opinionated MCP defaults (`algorithm=ml_nni` for `M <= 128`
    /// with automatic `LgGamma4Ml` `BioNJ` fallback for `M > 128`, `metric=lg_gamma4_ml`,
    /// `asr_model=lg`, `max_leaves=64` clamped to `2..=256`).
    pub fn resolve_phylogeny_spec(&self) -> anyhow::Result<Option<PhylogenySliceSpec>> {
        if !self.has_phylogeny_params() {
            return Ok(None);
        }
        let raw_sdp_rules = self
            .sdp_rules
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let sdp_constraints = match raw_sdp_rules.as_deref() {
            Some(rules_str) => ColumnConstraint::parse_rule_list(rules_str)?,
            None => Vec::new(),
        };
        let node_id = match self.node_id {
            Some(raw) => Some(
                TreeNodeId::new(raw)
                    .ok_or_else(|| anyhow::anyhow!("Invalid phylogenetic TreeNodeId: {raw}"))?,
            ),
            None => None,
        };
        let outgroup = self
            .outgroup
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        if self.scan_convergence
            && self.resolve_contrast_with().is_some()
            && (node_id.is_some() || raw_sdp_rules.is_some())
        {
            anyhow::bail!(
                "contrast_with + scan_convergence cannot be combined with node_id or sdp_rules on pvault_inspect_cluster"
            );
        }
        let max_leaves_raw = self.max_leaves.unwrap_or(DEFAULT_MCP_TREE_LEAVES);
        if self.scan_convergence && max_leaves_raw > pvault_query::reader::CONVERGENCE_MAX_LEAVES {
            anyhow::bail!(
                "scan_convergence requires max_leaves <= {} (got {max_leaves_raw})",
                pvault_query::reader::CONVERGENCE_MAX_LEAVES
            );
        }
        Ok(Some(PhylogenySliceSpec {
            node_id,
            algorithm: TreeAlgorithm::MlNni,
            asr_model: AsrSubstitutionModel::default(),
            sdp_constraints,
            raw_sdp_rules,
            max_leaves: TreeLeafLimit::new_clamped(max_leaves_raw),
            outgroup,
            slice_subclade: self.slice_subclade || node_id.is_some() || !self.scan_convergence,
            scan_convergence: self.scan_convergence,
        }))
    }
}

/// Typed parameters for `pvault_evaluate_construct` (15 HTTP params; +`output_path` on `stdio`).
#[derive(Clone, Debug, Default, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EvaluateConstructParams {
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Vault name."))]
    pub vault: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Cluster ID or family name.")
    )]
    pub cluster: Option<McpTargetId>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Parent (acc/FASTA/AA/.pdb/.cif/@s_xxxx[#C]).")
    )]
    pub parent: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Single-chain AA, multi-chain FASTA, or ':' chains.")
    )]
    pub sequence: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "schema_mutations"))]
    pub mutations: Option<Vec<String>>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "schema_construct_seqs"))]
    pub construct_seqs: Option<Vec<String>>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "schema_mutagenesis_span"))]
    pub scan_mutagenesis_span: Option<pvault_core::types::MutagenesisSpanInput>,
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
        schemars(description = "Compute MI_APC/Potts & ΔE.")
    )]
    pub include_epistasis: Option<bool>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Emit codon-optimized DNA & QC.")
    )]
    pub emit_dna: bool,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Translate strict frame +1 coding DNA (fail-closed).")
    )]
    pub translate_dna: bool,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Observed intact mass (Da) for proteoform matching.")
    )]
    pub observed_mass_da: Option<f64>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Protease for LC-MS digest & blind-spot audit.")
    )]
    pub digest_protease: Option<pvault_core::biophysics::DigestProteaseKind>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Export JSON report path."))]
    pub output_path: Option<String>,
}

impl EvaluateConstructParams {
    /// Resolves `cluster` into `(Option<u32>, Option<&str>)`.
    pub fn resolve_cluster(&self) -> anyhow::Result<(Option<u32>, Option<&str>)> {
        match self.cluster {
            Some(ref c) => c.resolve_cluster_or_family(),
            None => Ok((None, None)),
        }
    }

    /// Strictly resolves the requested compartment expression intent (defaulting to `Cytosolic`).
    pub fn resolve_intent(
        &self,
    ) -> anyhow::Result<pvault_core::biophysics::ConstructCompartmentIntent> {
        pvault_query::service::catalog::parse_strict_compartment_intent(self.intent.as_deref())
    }

    /// Strictly resolves the optional expression host (`None` when omitted; rejects `"auto"`).
    pub fn resolve_host(&self) -> anyhow::Result<Option<pvault_core::biophysics::ExpressionHost>> {
        pvault_core::biophysics::ExpressionHost::parse_strict(self.host.as_deref())
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Builds an optional [`pvault_audit::ConstructMassSpecQuery`] when `observed_mass_da` or
    /// `digest_protease` is explicitly supplied (`None` -> `0 B` wire overhead).
    pub fn resolve_mass_spec_query(
        &self,
    ) -> anyhow::Result<Option<pvault_audit::ConstructMassSpecQuery>> {
        if self.observed_mass_da.is_none() && self.digest_protease.is_none() {
            return Ok(None);
        }
        let q = pvault_audit::ConstructMassSpecQuery {
            observed_mass_da: self.observed_mass_da,
            digest_protease: self.digest_protease,
            ..pvault_audit::ConstructMassSpecQuery::default()
        };
        q.validate_stage0()?;
        Ok(Some(q))
    }

    /// Maps `translate_dna` bool onto [`pvault_core::dna::DnaInputMode`]
    /// (`INV-W14B-DNA-FAIL-CLOSED-6`: strict fail-closed bare-CDS frame +1 validation).
    #[inline]
    #[must_use]
    pub const fn resolve_dna_input_mode(&self) -> pvault_core::dna::DnaInputMode {
        if self.translate_dna {
            pvault_core::dna::DnaInputMode::Frame1
        } else {
            pvault_core::dna::DnaInputMode::Off
        }
    }

    /// Validates and parses `sequence` ONCE with pre-residue DNA support (`INV-DNA-PRE-RESIDUE-STAGE-3`,
    /// `INV-AUDIT-ADT-TRUST-4`, `INV-W14B-DNA-FAIL-CLOSED-6`), returning `("", None)` when omitted
    /// or `(trimmed_raw, Some(parsed))` when valid. Fails closed immediately on ANY explicit-DNA
    /// Stage-0 rejection (even in multi-chain inputs where an earlier chain succeeded) strictly
    /// prior to multi-vault Syncmer routing.
    pub fn resolve_sequence_with_dna(
        &self,
        dna_mode: pvault_core::dna::DnaInputMode,
        transl_table: pvault_core::dna::DnaTranslTable,
    ) -> anyhow::Result<(&str, Option<pvault_audit::TolerantParsedChains>)> {
        let Some(raw) = self
            .sequence
            .as_deref()
            .map(pvault_core::epistasis::trim_bom_and_whitespace)
            .filter(|s| !s.is_empty())
        else {
            return Ok(("", None));
        };
        let parsed =
            pvault_audit::parse_audit_chains_tolerant_with_dna(raw, dna_mode, transl_table);
        if let Some(ref dna_err) = parsed.dna_fail_closed_error {
            anyhow::bail!("{dna_err}");
        }
        if parsed.chains.is_empty() {
            if let Some(conflict) = parsed.conflicts.first() {
                anyhow::bail!("{}", conflict.message);
            }
            if let Some(obs) = parsed.observations.first() {
                anyhow::bail!("{}", obs.message);
            }
            anyhow::bail!(
                "sequence must contain at least one canonical amino acid or valid coding DNA ORF"
            );
        }
        Ok((raw, Some(parsed)))
    }

    /// Validates `construct_seqs` (`1..=128` non-empty entries, mutually exclusive with `mutations`).
    pub fn validate_construct_seqs(&self) -> anyhow::Result<Option<&[String]>> {
        const MAX_BATCH: usize = pvault_core::epistasis::MAX_CONSTRUCT_BATCH_SIZE;
        let Some(seqs) = self.construct_seqs.as_deref() else {
            return Ok(None);
        };
        if self.mutations.is_some() {
            anyhow::bail!("Specify either mutations or construct_seqs, not both");
        }
        anyhow::ensure!(
            !seqs.is_empty(),
            "construct_seqs must contain at least 1 sequence (got 0)"
        );
        anyhow::ensure!(
            seqs.len() <= MAX_BATCH,
            "construct_seqs must contain 1..={MAX_BATCH} sequences (got {})",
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

    /// Validates `mutations` (`1..=128` non-empty entries, mutually exclusive with `construct_seqs`).
    pub fn validate_mutations(&self) -> anyhow::Result<Option<&[String]>> {
        const MAX_BATCH: usize = pvault_core::epistasis::MAX_CONSTRUCT_BATCH_SIZE;
        let Some(muts) = self.mutations.as_deref() else {
            return Ok(None);
        };
        if self.construct_seqs.is_some() {
            anyhow::bail!("Specify either mutations or construct_seqs, not both");
        }
        anyhow::ensure!(
            !muts.is_empty(),
            "mutations must contain at least 1 variant spec (got 0)"
        );
        anyhow::ensure!(
            muts.len() <= MAX_BATCH,
            "mutations must contain 1..={MAX_BATCH} variant specs (got {})",
            muts.len()
        );
        for (idx, item) in muts.iter().enumerate() {
            anyhow::ensure!(
                !pvault_core::epistasis::trim_bom_and_whitespace(item).is_empty(),
                "mutations[{idx}] must not be empty"
            );
        }
        Ok(Some(muts))
    }

    /// Determines whether `ConstructAuditReportDto::epistasis` should be populated using the
    /// canonical Stage 0 [`pvault_audit::ConstructAuditDefaults`] SSOT (`INV-PR2-DEFAULTS-SSOT-1`).
    #[must_use]
    pub fn resolve_include_epistasis(&self, fasta_or_seq: &str) -> bool {
        let has_batch_or_dms = self.construct_seqs.as_ref().is_some_and(|v| !v.is_empty())
            || self.mutations.as_ref().is_some_and(|v| !v.is_empty())
            || self.scan_mutagenesis_span.is_some();
        let has_cluster = self.cluster.is_some();
        let has_explicit_parent = self
            .parent
            .as_deref()
            .is_some_and(|s| !pvault_core::epistasis::trim_bom_and_whitespace(s).is_empty());
        let target = pvault_audit::AuditTargetKind::classify(
            !pvault_core::epistasis::trim_bom_and_whitespace(fasta_or_seq).is_empty()
                || has_explicit_parent,
            has_batch_or_dms,
            has_cluster,
        );
        pvault_audit::ConstructAuditDefaults::resolve_include_epistasis(
            pvault_audit::EpistasisResolutionInput {
                explicit_include_epistasis: self.include_epistasis,
                target,
                has_explicit_max_active_cols: false,
            },
        )
    }
}

/// Typed parameters for `pvault_measure_3d_geometry` (5 parameters across both transports).
#[derive(Clone, Debug, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Measure3dGeometryParams {
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Vault name."))]
    pub vault: Option<String>,
    #[cfg_attr(feature = "schema", schemars(description = "Accession or seq_id."))]
    pub accession: McpTargetId,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "<=16 1-based [r1,r2] pairs.")
    )]
    pub residue_pairs: Vec<[usize; 2]>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Pairwise Cβ Å ranges ('@CA' per clause for Cα; '#1/#2' homotypic), e.g. 'H-D:2.5..5.0, C#1-C#2:3..7@CA'."
        )
    )]
    pub constellation: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Partner chain ('B','5GAF_i','*').")
    )]
    pub partner: Option<String>,
}

impl Measure3dGeometryParams {
    /// Resolves `accession` into a strongly-typed [`Measure3dTarget`].
    pub fn resolve_target(&self) -> anyhow::Result<Measure3dTarget> {
        self.accession.resolve_measure_3d_target()
    }
}

/// Header format mode for `pvault_materialize_msa` (`Option<McpHeaderFormat>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum McpHeaderFormat {
    SeqId = 1,
    #[default]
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

/// Closed 1-byte `ColabFold` synthesis mode enum for `pvault_materialize_msa`
/// (`size_of::<Option<McpMsaMode>>() == 1`, fail-closed serde validation; `INV-LANE-A-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum McpMsaMode {
    #[default]
    All = 1,
    Unpaired = 2,
    Paired = 3,
}

const _: () = assert!(core::mem::size_of::<Option<McpMsaMode>>() == 1);

impl McpMsaMode {
    /// Resolves this lean MCP mode into the concrete [`ColabFoldSearchMode`] for `num_chains`.
    #[inline]
    #[must_use]
    pub const fn to_colabfold_search_mode(self, num_chains: usize) -> ColabFoldSearchMode {
        match self {
            Self::All => {
                if num_chains >= 2 {
                    ColabFoldSearchMode::UnpairedAndPaired
                } else {
                    ColabFoldSearchMode::UnpairedOnly
                }
            }
            Self::Unpaired => ColabFoldSearchMode::UnpairedOnly,
            Self::Paired => ColabFoldSearchMode::PairedOnly,
        }
    }
}

/// Typed parameters for `pvault_materialize_msa` (8 HTTP params; +`output_path` on `stdio`).
#[derive(Clone, Debug, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaterializeMsaParams {
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Vault/group."))]
    pub vault: Option<String>,
    #[cfg_attr(
        feature = "schema",
        schemars(description = "@h_xxxx, cluster/family (.a3m), or FASTA/':' (ColabFold).")
    )]
    pub target: McpTargetId,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "schema_msa_mode"))]
    pub mode: Option<McpMsaMode>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Max seqs incl. anchor (default 128).")
    )]
    pub max_sequences: Option<usize>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Max %ID 50..=100 (default 90; 100=no prune).")
    )]
    pub max_id: Option<u8>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Min query %ID 0..=100 (@h_xxxx).")
    )]
    pub min_query_pct_id: Option<u8>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Min query %cov 0..=100 (@h_xxxx).")
    )]
    pub min_query_cov: Option<u8>,
    #[serde(rename = "where", default)]
    #[cfg_attr(feature = "schema", schemars(description = "WHERE filter or @h_xxxx."))]
    pub where_clause: Option<String>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Export .a3m or .tar.gz."))]
    pub output_path: Option<String>,
}

impl MaterializeMsaParams {
    /// Validates optional query-frame thresholds (`0..=100`, fail-closed).
    pub fn resolve_query_frame_filter(
        &self,
    ) -> anyhow::Result<pvault_query::service::QueryFrameMsaFilter> {
        pvault_query::service::QueryFrameMsaFilter::try_from_raw(
            self.min_query_pct_id,
            self.min_query_cov,
        )
    }

    /// Validates `max_id` (`50..=100`, default `90`) and resolves the monotonic
    /// `(MsaSubsamplingMode, ClonePruneCeiling)` pair (`INV-E59-MAX-ID-MONOTONIC-5`).
    pub fn resolve_subsampling_and_clone_prune(
        &self,
        max_sequences: usize,
    ) -> anyhow::Result<(
        pvault_query::reader::MsaSubsamplingMode,
        pvault_query::colabfold::ClonePruneCeiling,
    )> {
        let max_id = self.max_id.unwrap_or(90);
        if !(50..=100).contains(&max_id) {
            anyhow::bail!(
                "Invalid max_id ({max_id}): expected integer in 50..=100 (default 90; use 100 to disable identity pruning and retain close orthologs)"
            );
        }
        let target_depth = std::num::NonZeroU16::new(
            u16::try_from(max_sequences.clamp(1, usize::from(u16::MAX))).unwrap_or(128),
        )
        .unwrap_or(std::num::NonZeroU16::MIN);
        let subsampling = if max_id == 100 {
            pvault_query::reader::MsaSubsamplingMode::TopIdentity
        } else {
            pvault_query::reader::MsaSubsamplingMode::MaxDiversityHhfilter {
                max_seq_identity: pvault_core::types::Percentage::clamped(max_id),
                target_depth,
            }
        };
        let clone_prune = pvault_query::colabfold::ClonePruneCeiling::from_max_id(max_id);
        Ok((subsampling, clone_prune))
    }
}

/// Hard upper bound on `top_k` returned by lean MCP `pvault_optimize_construct`.
pub const MAX_MCP_OPTIMIZE_TOP_K: u8 = 20;

/// Default `top_k` returned by lean MCP `pvault_optimize_construct`.
pub const DEFAULT_MCP_OPTIMIZE_TOP_K: u8 = 8;

/// Typed lean parameters for `pvault_optimize_construct` (7 parameters, zero `output_path` on
/// both transports; `RM-179`, `INV-PVVEP-OPTIMIZE-4SURFACE-1`).
#[derive(Clone, Debug, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct OptimizeConstructParams {
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Acc, seq/FASTA, .pdb/.cif, @s_<hex>[#<C>], or cluster.")
    )]
    pub target: McpTargetId,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Mutation count 'K' or 'min-max' (default '1-3', max 12).")
    )]
    pub budget: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Top diverse designs 1..=20 (default 8).")
    )]
    pub top_k: Option<u8>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(description = "Extra 1-based locked positions/spans e.g. '42,67-70'.")
    )]
    pub lock_sites: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(schema_with = "schema_compartment_intent")
    )]
    pub intent: Option<String>,
    #[serde(default)]
    #[cfg_attr(
        feature = "schema",
        schemars(
            description = "Filter free Cys, discordant_msa_3d, pI 6.9-7.9, SAP-8A>=0.50 patch."
        )
    )]
    pub enforce_developability_constraints: Option<bool>,
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(description = "Vault selector."))]
    pub vault: Option<String>,
}

impl OptimizeConstructParams {
    /// Parses compact MCP `budget` (`"3"` or `"2-4"`, default `"1-3"`, bounded `1..=12`).
    pub fn resolve_budget(&self) -> anyhow::Result<(u16, u16)> {
        parse_mcp_optimize_budget(self.budget.as_deref())
    }

    /// Validates `top_k` (`1..=20`, default `8`).
    pub fn resolve_top_k(&self) -> anyhow::Result<usize> {
        let k = self.top_k.unwrap_or(DEFAULT_MCP_OPTIMIZE_TOP_K);
        if k == 0 || k > MAX_MCP_OPTIMIZE_TOP_K {
            anyhow::bail!(
                "Invalid top_k ({k}): MCP pvault_optimize_construct requires 1..={MAX_MCP_OPTIMIZE_TOP_K}"
            );
        }
        Ok(usize::from(k))
    }

    /// Resolves `intent` into [`pvault_core::biophysics::ConstructCompartmentIntent`].
    pub fn resolve_intent(
        &self,
    ) -> anyhow::Result<pvault_core::biophysics::ConstructCompartmentIntent> {
        let Some(raw) = self
            .intent
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Ok(pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic);
        };
        match raw.to_ascii_lowercase().as_str() {
            "cytosolic" | "cytoplasmic" => {
                Ok(pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic)
            }
            "secreted" | "extracellular" | "periplasmic" => {
                Ok(pvault_core::biophysics::ConstructCompartmentIntent::Secreted)
            }
            "membrane" | "transmembrane" => {
                Ok(pvault_core::biophysics::ConstructCompartmentIntent::Membrane)
            }
            other => anyhow::bail!(
                "Unsupported intent '{other}'; expected one of 'cytosolic', 'secreted', or 'membrane'"
            ),
        }
    }
}

/// Parses compact MCP mutation budget (`"K"` or `"min-max"`, default `(1, 3)`, bounded `1..=12`).
pub fn parse_mcp_optimize_budget(raw: Option<&str>) -> anyhow::Result<(u16, u16)> {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((
            pvault_audit::vep_optimize::DEFAULT_OPTIMIZE_MIN_MUTATIONS,
            pvault_audit::vep_optimize::DEFAULT_OPTIMIZE_MAX_MUTATIONS,
        ));
    };
    let (min_m, max_m) = if let Some((lo, hi)) = text.split_once('-') {
        let min_v: u16 = lo.trim().parse().map_err(|_| {
            anyhow::anyhow!("Invalid budget '{text}': expected 'K' or 'min-max' (e.g. '1-3')")
        })?;
        let max_v: u16 = hi.trim().parse().map_err(|_| {
            anyhow::anyhow!("Invalid budget '{text}': expected 'K' or 'min-max' (e.g. '1-3')")
        })?;
        (min_v, max_v)
    } else {
        let exact: u16 = text.parse().map_err(|_| {
            anyhow::anyhow!("Invalid budget '{text}': expected 'K' or 'min-max' (e.g. '1-3')")
        })?;
        (exact, exact)
    };
    let cap = pvault_audit::vep_optimize::MAX_OPTIMIZE_MUTATIONS;
    if min_m == 0 || max_m == 0 || min_m > max_m || max_m > cap {
        anyhow::bail!("Invalid budget '{text}': requires 1 <= min <= max <= {cap}");
    }
    Ok((min_m, max_m))
}

/// Returns `true` when `raw` looks like a FASTA record, multi-chain `:` sequence, or pure
/// uppercase amino-acid sequence (`>= 15` canonical residues) rather than a handle/cluster/family.
#[must_use]
pub fn target_text_is_fasta_or_sequence(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.starts_with('>') || trimmed.contains('\n') || trimmed.contains(':') {
        return true;
    }
    // Pure canonical uppercase amino-acid string >= 15 chars with no digits/underscores/punctuation
    trimmed.len() >= 15
        && trimmed.bytes().all(|b| {
            b.is_ascii_uppercase() && Residue::from_ascii(b).is_some_and(Residue::is_canonical)
        })
}

impl MaterializeMsaParams {
    /// Resolves wire parameters into a mutually exclusive [`MsaSynthesisRequest`] with locked
    /// opinionated defaults (`header_format=accession`, `subsampling=hhfilter`, `pairing_strategy=best`,
    /// full alignment).
    pub fn resolve_request(&self) -> anyhow::Result<MsaSynthesisRequest> {
        match self.target {
            McpTargetId::NumericId(cid) => Ok(MsaSynthesisRequest::ClusterOrHandle {
                target: cid.to_string(),
                col_start: None,
                col_count: None,
                query_residues: Vec::new(),
                header_format: McpHeaderFormat::Accession,
                sdp_constraints: Vec::new(),
            }),
            McpTargetId::Text(ref raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    anyhow::bail!(
                        "target must not be empty (provide @h_xxxx handle, cluster_id, family, or FASTA/':' sequences)"
                    );
                }
                if target_text_is_fasta_or_sequence(trimmed) {
                    let parsed_chains = pvault_query::colabfold::parse_colabfold_fasta(trimmed)?;
                    let num_chains = parsed_chains.len().max(1);
                    let mode = self
                        .mode
                        .unwrap_or_default()
                        .to_colabfold_search_mode(num_chains);
                    return Ok(MsaSynthesisRequest::ColabFoldMultimer {
                        fasta_query: trimmed.to_owned(),
                        mode,
                        pairing_strategy: ParalogPairingStrategy::BestIdentity,
                    });
                }
                Ok(MsaSynthesisRequest::ClusterOrHandle {
                    target: trimmed.to_owned(),
                    col_start: None,
                    col_count: None,
                    query_residues: Vec::new(),
                    header_format: McpHeaderFormat::Accession,
                    sdp_constraints: Vec::new(),
                })
            }
        }
    }
}

#[cfg(feature = "schema")]
fn schema_msa_mode(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "string",
        "enum": ["all", "unpaired", "paired"],
        "description": "ColabFold mode."
    })
}

#[cfg(feature = "schema")]
fn schema_compartment_intent(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "string",
        "enum": ["cytosolic", "secreted", "membrane"],
        "description": "Compartment intent (default: cytosolic)."
    })
}

#[cfg(feature = "schema")]
fn schema_expression_host(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "string",
        "enum": ["e_coli", "mammalian", "insect", "yeast"],
        "description": "Optional expression host (codon tables & canonical leaders only; omit to skip host checks)."
    })
}

#[cfg(feature = "schema")]
fn schema_mutagenesis_span(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "anyOf": [
            { "type": "object", "properties": { "start": { "type": "integer" }, "end": { "type": "integer" } }, "required": ["start", "end"] },
            { "type": "array", "items": { "type": "integer" }, "minItems": 2, "maxItems": 2 }
        ],
        "description": "1-based DMS window <=64 cols."
    })
}

#[cfg(feature = "schema")]
fn schema_construct_seqs(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "array",
        "items": { "type": "string" },
        "minItems": 1,
        "maxItems": 128,
        "description": "1..=128 full-sequence variants."
    })
}

#[cfg(feature = "schema")]
fn schema_mutations(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
    schemars::json_schema!({
        "type": "array",
        "items": { "type": "string" },
        "minItems": 1,
        "maxItems": 128,
        "description": "1..=128 mutation specs e.g. 'V01=S100R', 'A42V:K89E', 'del54-56'."
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_mode_all_preserves_multimer_unpaired_and_paired() {
        let fasta = ">A\nMKTAYIAKQRQISFVKSHFSRQLEERLGL\n>B\nACDEFGHIKLMNPQRSTVWYACDEFGHIK\n";
        for mode in [None, Some(McpMsaMode::All)] {
            let p = MaterializeMsaParams {
                vault: None,
                target: McpTargetId::Text(fasta.to_owned()),
                mode,
                max_sequences: None,
                max_id: None,
                min_query_pct_id: None,
                min_query_cov: None,
                where_clause: None,
                output_path: None,
            };
            match p.resolve_request().expect("resolve") {
                MsaSynthesisRequest::ColabFoldMultimer { mode, .. } => {
                    assert_eq!(mode, ColabFoldSearchMode::UnpairedAndPaired);
                }
                other @ MsaSynthesisRequest::ClusterOrHandle { .. } => {
                    panic!("expected ColabFoldMultimer, got {other:?}")
                }
            }
        }
    }

    #[test]
    fn mcp_materialize_msa_mode_rejects_unknown_strings_fail_closed() {
        for bad in ["colabfold_msa", "", "ALL", "single_chain"] {
            let err = serde_json::from_value::<MaterializeMsaParams>(serde_json::json!({
                "target": ">A\nMKTAYIAKQRQISFVKSHFSRQLEERLGL\n",
                "mode": bad
            }))
            .expect_err("unknown mode string must fail closed");
            let msg = err.to_string();
            assert!(
                msg.contains("all") && msg.contains("unpaired") && msg.contains("paired"),
                "error must list valid modes for '{bad}': {msg}"
            );
        }
        for (raw, expected) in [
            ("all", McpMsaMode::All),
            ("unpaired", McpMsaMode::Unpaired),
            ("paired", McpMsaMode::Paired),
        ] {
            let p: MaterializeMsaParams = serde_json::from_value(serde_json::json!({
                "target": ">A\nMKTAYIAKQRQISFVKSHFSRQLEERLGL\n",
                "mode": raw
            }))
            .expect("valid mode must deserialize");
            assert_eq!(p.mode, Some(expected));
        }
    }
}
