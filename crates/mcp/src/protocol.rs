//! JSON-RPC 2.0 Envelopes, Typed Tool Request Parameters, and Schema Definitions (`pvault_mcp::protocol`).

use pvault_query::dsl::FilterSortOrder;
use pvault_query::service::P3dStructuralSearchHitDto;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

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

/// Typed parameters for `pvault_vault_overview`.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct VaultOverviewParams {
    #[serde(default)]
    pub vault: Option<String>,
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
    #[serde(default)]
    pub sort: Option<String>,
}

impl FilterMetadataParams {
    /// Resolves `self.sort` via [`FilterSortOrder::parse_str`] (supporting all 40+ canonical names and aliases).
    pub fn resolved_sort(&self) -> anyhow::Result<FilterSortOrder> {
        let Some(ref raw) = self.sort else {
            return Ok(FilterSortOrder::SeqIdAsc);
        };
        FilterSortOrder::parse_str(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid sort order '{raw}' for pvault_filter_metadata (expected e.g. 'seq_id_asc', 'len_asc', 'len_desc', 'pct_id_desc', 'cov_desc', 'members_desc', 'gravy_asc'/'soluble', 'gravy_desc'/'hydrophobic', 'pi_asc', 'pi_desc', 'charge_asc', 'charge_desc', 'ai_desc', 'entropy_desc', 'cys_asc', 'mw_asc', 'mw_desc', or 'a280_desc')"
            )
        })
    }
}

/// Lookup mode for `pvault_lookup_accession`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum McpLookupMode {
    #[default]
    Exact,
    Prefix,
    Stem,
    SeqId,
    SeqHash,
    DomainArchitecture,
}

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
}

const fn default_lookup_limit() -> std::num::NonZeroU32 {
    std::num::NonZeroU32::MIN.saturating_add(4)
}

/// Search mode for `pvault_search_motif_or_homologs`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    #[default]
    #[serde(alias = "elm_motif", alias = "elm", alias = "slim", alias = "motif")]
    PrositeMotif,
    HomologAlign,
    #[serde(alias = "3di", alias = "structural_3di")]
    Structural3Di,
}

impl SearchMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PrositeMotif => "prosite_motif",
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

/// Typed parameters for `pvault_search_motif_or_homologs`.
#[derive(Clone, Debug, Deserialize)]
pub struct SearchMotifOrHomologsParams {
    #[serde(default)]
    pub vault: Option<String>,
    pub pattern_or_query_seq: String,
    #[serde(default)]
    pub mode: SearchMode,
    #[serde(rename = "where", default)]
    pub where_clause: Option<String>,
    #[serde(default = "default_min_pct_id")]
    pub min_pct_id: u8,
    #[serde(default)]
    pub min_cov: u8,
    #[serde(default)]
    pub max_e_value: Option<f64>,
    #[serde(default)]
    pub comp_bias: Option<String>,
    #[serde(default)]
    pub scoring_mode: Option<String>,
    #[serde(default)]
    pub prosite_scan_mode: Option<String>,
    #[serde(default)]
    pub two_pass: Option<bool>,
    #[serde(default)]
    pub limit: Option<std::num::NonZeroU32>,
    #[serde(default)]
    pub sort: Option<String>,
}

const fn default_min_pct_id() -> u8 {
    20
}

/// Typed parameters for `pvault_inspect_cluster`.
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
}

/// Typed parameters for `pvault_evaluate_construct_violations`.
#[derive(Clone, Debug, Deserialize)]
pub struct EvaluateConstructViolationsParams {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    pub cluster_id: Option<u32>,
    #[serde(default)]
    pub family_name: Option<String>,
    pub construct_seq: String,
    #[serde(rename = "where", default)]
    pub where_clause: Option<String>,
}

/// Typed parameters for `pvault_compute_epistatic_rescue`.
#[derive(Clone, Debug, Deserialize)]
pub struct ComputeEpistaticRescueParams {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    pub cluster_id: Option<u32>,
    #[serde(default)]
    pub family_name: Option<String>,
    #[serde(default)]
    pub construct_seq: Option<String>,
    #[serde(rename = "where", default)]
    pub where_clause: Option<String>,
    #[serde(default = "default_max_active_cols")]
    pub max_active_cols: usize,
    #[serde(default = "default_epistasis_top_k")]
    pub top_k: usize,
}

const fn default_max_active_cols() -> usize {
    32
}

const fn default_epistasis_top_k() -> usize {
    8
}

/// Typed parameters for `pvault_slice_phylogenetic_subclade`.
#[derive(Clone, Debug, Deserialize)]
pub struct SlicePhylogeneticSubcladeParams {
    #[serde(default)]
    pub vault: Option<String>,
    #[serde(default)]
    pub cluster_id: Option<u32>,
    #[serde(default)]
    pub family_name: Option<String>,
    #[serde(default)]
    pub node_id: Option<u16>,
    #[serde(default)]
    pub algorithm: Option<String>,
    #[serde(default)]
    pub asr_model: Option<String>,
    #[serde(default)]
    pub sdp_rules: Option<String>,
    #[serde(rename = "where", default)]
    pub where_clause: Option<String>,
    #[serde(default)]
    pub max_leaves: Option<u16>,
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

/// Header format mode for `pvault_materialize_msa`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum McpHeaderFormat {
    #[default]
    SeqId,
    Accession,
}

/// Typed parameters for `pvault_materialize_msa`.
#[derive(Clone, Debug, Deserialize)]
pub struct MaterializeMsaParams {
    #[serde(default)]
    pub vault: Option<String>,
    pub handle_id_or_cluster_id: String,
    #[serde(default)]
    pub output_path: Option<String>,
    #[serde(default = "default_max_sequences")]
    pub max_sequences: usize,
    #[serde(default)]
    pub min_pct_id: Option<u8>,
    #[serde(default)]
    pub min_cov: Option<u8>,
    #[serde(rename = "where", default)]
    pub where_clause: Option<String>,
    #[serde(default)]
    pub col_start: Option<u16>,
    #[serde(default)]
    pub col_len: Option<u16>,
    #[serde(default)]
    pub query_seq: Option<String>,
    #[serde(default)]
    pub header_format: McpHeaderFormat,
    #[serde(default)]
    pub subsampling: Option<String>,
    #[serde(default)]
    pub sdp_rules: Option<String>,
}

/// Typed parameters for `pvault_synthesize_multimer_msa`.
#[derive(Clone, Debug, Deserialize)]
pub struct SynthesizeMultimerMsaParams {
    #[serde(default)]
    pub vault: Option<String>,
    pub fasta_query: String,
    #[serde(default)]
    pub output_path: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub pairing_strategy: Option<String>,
    #[serde(default = "default_max_sequences")]
    pub max_sequences: usize,
    #[serde(default)]
    pub subsampling: Option<String>,
}

const fn default_max_sequences() -> usize {
    1000
}

fn schema_vault_overview() -> Value {
    json!({
        "name": "pvault_vault_overview",
        "description": "Inspect vault summary, sequence/cluster/3D counts, section layout, and registered_vaults.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": {
                    "type": "string",
                    "description": "Optional vault name (e.g. 'sprot2503', 'pfam_a', 'uniref30'). Defaults to primary vault."
                }
            }
        }
    })
}

fn schema_filter_metadata() -> Value {
    json!({
        "name": "pvault_filter_metadata",
        "description": "4-Tier SQL-style WHERE filter & handle algebra returning a ResultSetHandleId, histograms, and sorted preview records.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": {
                    "type": "string",
                    "description": "Optional vault name. Auto-routes to family/domain vault when omitted and WHERE filters on family/tier."
                },
                "where": {
                    "type": "string",
                    "description": "SQL-style filter (e.g. \"tax_id = 9606 AND len IN 100..400 AND has_3d = true AND gravy < 0\", or \"@h_0001\" to page an existing handle)."
                },
                "offset": {
                    "type": "integer",
                    "description": "0-based record pagination offset (use next_offset when preview_truncated or has_more is true)."
                },
                "limit": {
                    "type": "integer",
                    "description": "Preview record count (0 for summary-only, up to 16; auto-trimmed to fit <4096B)."
                },
                "sort": {
                    "type": "string",
                    "description": "Sort order: seq_id_asc, seq_id_desc, len_asc, len_desc, pct_id_desc, cov_desc, members_desc, gravy_asc/soluble, gravy_desc/hydrophobic, pi_asc, pi_desc, charge_asc, charge_desc, ai_desc, entropy_desc, cys_asc, mw_asc, mw_desc, a280_desc."
                }
            }
        }
    })
}

fn schema_lookup_accession() -> Value {
    json!({
        "name": "pvault_lookup_accession",
        "description": "Lookup protein records by accession, prefix, stem, seq_id, sequence hash, or Pfam domain_architecture.",
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "vault": {
                    "type": "string",
                    "description": "Optional vault name, 'all', or 'v1,v2'. Auto-routes to .pdom vault for domain_architecture when omitted."
                },
                "query": {
                    "type": "string",
                    "description": "Accession (e.g. 'P04637'), prefix, stem ('P53_HUMAN'), seq_id ('123'), or amino acid sequence."
                },
                "mode": {
                    "type": "string",
                    "enum": ["exact", "prefix", "stem", "seq_id", "seq_hash", "domain_architecture"],
                    "description": "Lookup mode (default: 'exact'; use 'domain_architecture' for N-to-C Pfam domain layout)."
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum matches to retrieve (default: 5)."
                }
            }
        }
    })
}

fn schema_search_motif_or_homologs() -> Value {
    json!({
        "name": "pvault_search_motif_or_homologs",
        "description": "Bit-parallel PROSITE/ELM motif scan, 1D SWAR homolog alignment, or 3Di structural homology search.",
        "inputSchema": {
            "type": "object",
            "required": ["pattern_or_query_seq"],
            "properties": {
                "vault": {
                    "type": "string",
                    "description": "Optional vault name, group, 'all', or comma-separated 'v1,v2'."
                },
                "pattern_or_query_seq": {
                    "type": "string",
                    "description": "PROSITE pattern (e.g. 'C-x(2,4)-C'), 1D amino acid query sequence, or 3Di query accession/sequence."
                },
                "mode": {
                    "type": "string",
                    "enum": ["prosite_motif", "homolog_align", "structural_3di"],
                    "description": "Search engine mode (default: 'prosite_motif')."
                },
                "where": {
                    "type": "string",
                    "description": "Optional WHERE clause or @h_xxxx handle restricting candidate sequences."
                },
                "min_pct_id": {
                    "type": "integer",
                    "description": "Minimum percent identity threshold 0..=100 (default: 20)."
                },
                "min_cov": {
                    "type": "integer",
                    "description": "Minimum query coverage percentage 0..=100 (default: 0)."
                },
                "max_e_value": {
                    "type": "number",
                    "description": "Optional maximum E-value cutoff (e.g. 1e-5)."
                },
                "comp_bias": {
                    "type": "string",
                    "enum": ["local_sliding_window", "none"],
                    "description": "Compositional bias correction for homolog_align."
                },
                "scoring_mode": {
                    "type": "string",
                    "enum": ["blosum62", "entropy_weighted"],
                    "description": "Substitution scoring mode for homolog_align."
                },
                "prosite_scan_mode": {
                    "type": "string",
                    "enum": ["centroid_fast", "deep"],
                    "description": "PROSITE scan depth: centroid_fast (default) or deep member verification."
                },
                "two_pass": {
                    "type": "boolean",
                    "description": "Enable two-pass sensitive homolog search."
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum top hits to rank (default: 10, max: 32; auto-trimmed to fit <4096B)."
                },
                "sort": {
                    "type": "string",
                    "description": "Sort order: homolog_align (score_desc, pct_id_desc, cov_desc, members_desc, len_asc, len_desc); structural_3di (tm_score_desc, lddt_desc, bit_score_desc, evalue_asc, pct_id_3di_desc, pct_id_1d_desc, len_asc, len_desc); prosite_motif (any FilterSortOrder)."
                }
            }
        }
    })
}

fn schema_inspect_cluster() -> Value {
    json!({
        "name": "pvault_inspect_cluster",
        "description": "Inspect cluster conservation profile, Neff, foldability tier, top taxa, and 3D surface hotspots.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": {
                    "type": "string",
                    "description": "Optional vault name. Auto-routes to family-capable vault (e.g. 'pfam_a') when family_name is given."
                },
                "cluster_id": {
                    "type": "integer",
                    "description": "Numeric cluster_id within the target vault."
                },
                "family_name": {
                    "type": "string",
                    "description": "Symbolic family accession or name (e.g. 'PF00001', 'P53')."
                },
                "where": {
                    "type": "string",
                    "description": "Optional WHERE filter or @h_xxxx subclade handle restricting evaluated cluster members."
                }
            }
        }
    })
}

fn schema_measure_3d_geometry() -> Value {
    json!({
        "name": "pvault_measure_3d_geometry",
        "description": "Reconstruct 3D backbone via NeRF, measure Ca/Cb residue distances, lDDT & TM-score, or export PDB.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": {
                    "type": "string",
                    "description": "Optional vault name."
                },
                "seq_id": {
                    "type": "integer",
                    "description": "Numeric seq_id in the target vault."
                },
                "accession": {
                    "type": "string",
                    "description": "Protein accession (e.g. 'P04637') if seq_id is omitted."
                },
                "residue_pairs": {
                    "type": "array",
                    "description": "Up to 16 0-based [res_i, res_j] pairs for Ca/Cb distance measurement."
                },
                "export_pdb": {
                    "type": "boolean",
                    "description": "If true, writes or sinks a full-atom backbone PDB artifact."
                },
                "output_pdb_path": {
                    "type": "string",
                    "description": "Optional local filesystem path for exported PDB."
                },
                "state_idx": {
                    "type": "integer",
                    "description": "0-based conformational ensemble state index for PDB export (default: 0)."
                }
            }
        }
    })
}

fn schema_materialize_msa() -> Value {
    json!({
        "name": "pvault_materialize_msa",
        "description": "Materialize single-cluster or multi-cluster .a3m MSA with diversity subsampling and SDP column rules.",
        "inputSchema": {
            "type": "object",
            "required": ["handle_id_or_cluster_id"],
            "properties": {
                "vault": {
                    "type": "string",
                    "description": "Optional vault name."
                },
                "handle_id_or_cluster_id": {
                    "type": "string",
                    "description": "ResultSetHandleId ('h_0001'), numeric cluster_id, or family name ('PF00001')."
                },
                "output_path": {
                    "type": "string",
                    "description": "Optional local file path to write the .a3m file."
                },
                "max_sequences": {
                    "type": "integer",
                    "description": "Maximum sequences to emit (default: 1000)."
                },
                "min_pct_id": {
                    "type": "integer",
                    "description": "Minimum percent identity filter 0..=100."
                },
                "min_cov": {
                    "type": "integer",
                    "description": "Minimum coverage filter 0..=100."
                },
                "where": {
                    "type": "string",
                    "description": "Optional WHERE clause restricting exported cluster members."
                },
                "col_start": {
                    "type": "integer",
                    "description": "0-based starting centroid column for domain cropping."
                },
                "col_len": {
                    "type": "integer",
                    "description": "Number of centroid columns to export."
                },
                "query_seq": {
                    "type": "string",
                    "description": "Optional query sequence for query-projected or multi-cluster MSA synthesis."
                },
                "header_format": {
                    "type": "string",
                    "enum": ["seq_id", "accession"],
                    "description": "FASTA header format (default: 'seq_id')."
                },
                "subsampling": {
                    "type": "string",
                    "description": "Subsampling mode: 'top_identity', 'hhfilter', or 'afcluster'."
                },
                "sdp_rules": {
                    "type": "string",
                    "description": "Optional comma-separated column constraints (e.g. '42=C,88=H')."
                }
            }
        }
    })
}

fn schema_synthesize_multimer_msa() -> Value {
    json!({
        "name": "pvault_synthesize_multimer_msa",
        "description": "Synthesize ColabFold unpaired+paired multimer .a3m MSAs and PDB70 structural templates.",
        "inputSchema": {
            "type": "object",
            "required": ["fasta_query"],
            "properties": {
                "vault": {
                    "type": "string",
                    "description": "Optional vault or group name."
                },
                "fasta_query": {
                    "type": "string",
                    "description": "Multi-chain FASTA query string."
                },
                "output_path": {
                    "type": "string",
                    "description": "Optional local output path for .tar.gz bundle."
                },
                "mode": {
                    "type": "string",
                    "enum": ["all", "unpaired", "paired"],
                    "description": "MSA synthesis mode (default: 'all')."
                },
                "pairing_strategy": {
                    "type": "string",
                    "enum": ["greedy", "best", "operon"],
                    "description": "Taxonomic/operon paralog pairing strategy."
                },
                "max_sequences": {
                    "type": "integer",
                    "description": "Maximum sequences per chain (default: 1000)."
                },
                "subsampling": {
                    "type": "string",
                    "description": "Subsampling mode: 'top_identity', 'hhfilter', or 'afcluster'."
                }
            }
        }
    })
}

fn schema_evaluate_construct_violations() -> Value {
    json!({
        "name": "pvault_evaluate_construct_violations",
        "description": "Audit a designed construct sequence against conserved cluster columns and compute ΔE fitness.",
        "inputSchema": {
            "type": "object",
            "required": ["construct_seq"],
            "properties": {
                "vault": {
                    "type": "string",
                    "description": "Optional vault name."
                },
                "cluster_id": {
                    "type": "integer",
                    "description": "Target numeric cluster_id."
                },
                "family_name": {
                    "type": "string",
                    "description": "Target family name (e.g. 'PF00001') if cluster_id is omitted."
                },
                "construct_seq": {
                    "type": "string",
                    "description": "Amino acid sequence of the construct to audit."
                },
                "where": {
                    "type": "string",
                    "description": "Optional WHERE filter or @h_xxxx subclade handle."
                }
            }
        }
    })
}

fn schema_compute_epistatic_rescue() -> Value {
    json!({
        "name": "pvault_compute_epistatic_rescue",
        "description": "Compute APC-corrected mutual information (MI_APC) epistatic column couplings and construct fitness.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": {
                    "type": "string",
                    "description": "Optional vault name."
                },
                "cluster_id": {
                    "type": "integer",
                    "description": "Target numeric cluster_id."
                },
                "family_name": {
                    "type": "string",
                    "description": "Target family name (e.g. 'PF00001') if cluster_id is omitted."
                },
                "construct_seq": {
                    "type": "string",
                    "description": "Optional construct sequence to score epistatic fitness."
                },
                "where": {
                    "type": "string",
                    "description": "Optional WHERE filter or @h_xxxx subclade handle."
                },
                "max_active_cols": {
                    "type": "integer",
                    "description": "Active columns to evaluate (2..=64, default: 32)."
                },
                "top_k": {
                    "type": "integer",
                    "description": "Top coupled column pairs to return (1..=16, default: 8)."
                }
            }
        }
    })
}

fn schema_slice_phylogenetic_subclade() -> Value {
    json!({
        "name": "pvault_slice_phylogenetic_subclade",
        "description": "Build NJ/UPGMA cluster tree, reconstruct ancestral node sequence (ASR), and mint subclade handle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": {
                    "type": "string",
                    "description": "Optional vault name."
                },
                "cluster_id": {
                    "type": "integer",
                    "description": "Target numeric cluster_id."
                },
                "family_name": {
                    "type": "string",
                    "description": "Target family name (e.g. 'PF00001') if cluster_id is omitted."
                },
                "node_id": {
                    "type": "integer",
                    "description": "Optional internal tree node_id (defaults to root)."
                },
                "algorithm": {
                    "type": "string",
                    "enum": ["nj", "upgma"],
                    "description": "Tree building algorithm (default: 'nj')."
                },
                "asr_model": {
                    "type": "string",
                    "enum": ["blosum62", "jukes-cantor"],
                    "description": "Ancestral reconstruction substitution model (default: 'blosum62')."
                },
                "sdp_rules": {
                    "type": "string",
                    "description": "Optional SDP column constraints (e.g. '42=C,88=H')."
                },
                "where": {
                    "type": "string",
                    "description": "Optional WHERE filter or @h_xxxx handle."
                },
                "max_leaves": {
                    "type": "integer",
                    "description": "Maximum leaves to sample for tree construction (default: 64)."
                }
            }
        }
    })
}

/// Returns the static MCP `tools/list` schema payload for all 11 `pvault_*` tools.
#[must_use]
pub fn list_tools_payload() -> Value {
    json!({
        "tools": [
            schema_vault_overview(),
            schema_filter_metadata(),
            schema_lookup_accession(),
            schema_search_motif_or_homologs(),
            schema_inspect_cluster(),
            schema_measure_3d_geometry(),
            schema_materialize_msa(),
            schema_synthesize_multimer_msa(),
            schema_evaluate_construct_violations(),
            schema_compute_epistatic_rescue(),
            schema_slice_phylogenetic_subclade(),
        ]
    })
}
