//! JSON-RPC 2.0 Envelopes, Typed Tool Request Parameters, and Schema Definitions (`pvault_mcp::protocol`).

use crate::handle_store::ResultSetHandleId;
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
    /// Serialized JSON-RPC 2.0 response string guaranteed `< MAX_MCP_RESPONSE_BYTES`.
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
    pub tax_id: Option<u32>,
    #[serde(default)]
    pub exclude_tax_ids: Vec<u32>,
    #[serde(default)]
    pub species: Option<String>,
    pub family_id: Option<u32>,
    #[serde(default)]
    pub family_name: Option<String>,
    pub min_len: Option<u16>,
    pub max_len: Option<u16>,
    pub has_3d: Option<bool>,
    pub min_plddt: Option<u8>,
    pub max_resolution: Option<f32>,
    #[serde(default)]
    pub structure_source: Option<String>,
    pub min_conformations: Option<u16>,
    pub intersect_handle: Option<ResultSetHandleId>,
    #[serde(default)]
    pub union_handle: Option<ResultSetHandleId>,
    #[serde(default)]
    pub exclude_handle: Option<ResultSetHandleId>,
    #[serde(default)]
    pub exclude_clusters_of_handle: Option<ResultSetHandleId>,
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

/// Typed parameters for `pvault_search_motif_or_homologs`.
#[derive(Clone, Debug, Deserialize)]
pub struct SearchMotifOrHomologsParams {
    #[serde(default)]
    pub vault: Option<String>,
    pub pattern_or_query_seq: String,
    #[serde(default)]
    pub mode: SearchMode,
    pub scope_handle: Option<ResultSetHandleId>,
    #[serde(default)]
    pub union_handle: Option<ResultSetHandleId>,
    #[serde(default)]
    pub exclude_handle: Option<ResultSetHandleId>,
    #[serde(default)]
    pub exclude_clusters_of_handle: Option<ResultSetHandleId>,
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
    #[serde(default)]
    pub scope_handle: Option<ResultSetHandleId>,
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
    #[serde(default)]
    pub scope_handle: Option<ResultSetHandleId>,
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
    #[serde(default)]
    pub scope_handle: Option<ResultSetHandleId>,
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
    #[serde(default)]
    pub tax_id: Option<u32>,
    #[serde(default)]
    pub exclude_tax_ids: Vec<u32>,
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

/// Returns the static MCP `tools/list` schema payload for all 11 `pvault_*` tools.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Declarative JSON schema definition for all 11 MCP tools"
)]
pub fn list_tools_payload() -> Value {
    json!({
        "tools": [
            {
                "name": "pvault_vault_overview",
                "description": "Vault summary & counts.",
                "inputSchema": {
                    "type": "object",
                    "properties": { "vault": {} }
                }
            },
            {
                "name": "pvault_filter_metadata",
                "description": "Filter facets & handle algebra.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "vault": {},
                        "tax_id": {},
                        "exclude_tax_ids": { "type": "array" },
                        "species": {},
                        "family_id": {},
                        "family_name": {},
                        "min_len": {},
                        "max_len": {},
                        "has_3d": { "type": "boolean" },
                        "min_plddt": {},
                        "max_resolution": {},
                        "structure_source": { "type": "string", "enum": ["pdb", "afdb", "af3", "boltz2", "esmatlas"] },
                        "min_conformations": {},
                        "intersect_handle": {},
                        "union_handle": {},
                        "exclude_handle": {},
                        "exclude_clusters_of_handle": {}
                    }
                }
            },
            {
                "name": "pvault_lookup_accession",
                "description": "Lookup accessions, stems, or domains.",
                "inputSchema": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "vault": {},
                        "query": { "type": "string" },
                        "mode": { "type": "string", "enum": ["exact", "prefix", "stem", "seq_id", "seq_hash", "domain_architecture"] },
                        "limit": {}
                    }
                }
            },
            {
                "name": "pvault_search_motif_or_homologs",
                "description": "Motif, 1D homolog, or 3Di search.",
                "inputSchema": {
                    "type": "object",
                    "required": ["pattern_or_query_seq"],
                    "properties": {
                        "vault": {},
                        "pattern_or_query_seq": { "type": "string" },
                        "mode": { "type": "string", "enum": ["prosite_motif", "homolog_align", "structural_3di"] },
                        "scope_handle": {},
                        "union_handle": {},
                        "exclude_handle": {},
                        "exclude_clusters_of_handle": {},
                        "min_pct_id": {},
                        "min_cov": {},
                        "max_e_value": {},
                        "comp_bias": { "type": "string", "enum": ["local_sliding_window", "none"] },
                        "scoring_mode": { "type": "string", "enum": ["blosum62", "entropy_weighted"] },
                        "prosite_scan_mode": { "type": "string", "enum": ["centroid_fast", "deep"] },
                        "two_pass": { "type": "boolean" }
                    }
                }
            },
            {
                "name": "pvault_inspect_cluster",
                "description": "Cluster profile & Neff summary.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "vault": {},
                        "cluster_id": {},
                        "family_name": {}
                    }
                }
            },
            {
                "name": "pvault_measure_3d_geometry",
                "description": "Ca/Cb distances, lDDT & TM-score.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "vault": {},
                        "seq_id": {},
                        "accession": {},
                        "residue_pairs": { "type": "array" },
                        "export_pdb": { "type": "boolean" },
                        "output_pdb_path": {}
                    }
                }
            },
            {
                "name": "pvault_materialize_msa",
                "description": "Export .a3m MSA with subsampling.",
                "inputSchema": {
                    "type": "object",
                    "required": ["handle_id_or_cluster_id"],
                    "properties": {
                        "vault": {},
                        "handle_id_or_cluster_id": { "type": "string" },
                        "output_path": {},
                        "max_sequences": {},
                        "min_pct_id": {},
                        "min_cov": {},
                        "tax_id": {},
                        "exclude_tax_ids": { "type": "array" },
                        "col_start": {},
                        "col_len": {},
                        "query_seq": {},
                        "header_format": { "type": "string", "enum": ["seq_id", "accession"] },
                        "subsampling": {},
                        "sdp_rules": {}
                    }
                }
            },
            {
                "name": "pvault_synthesize_multimer_msa",
                "description": "Synthesize multimer .a3m MSAs.",
                "inputSchema": {
                    "type": "object",
                    "required": ["fasta_query"],
                    "properties": {
                        "vault": {},
                        "fasta_query": { "type": "string" },
                        "output_path": {},
                        "mode": { "type": "string", "enum": ["all", "unpaired", "paired"] },
                        "pairing_strategy": { "type": "string", "enum": ["greedy", "best", "operon"] },
                        "max_sequences": {},
                        "subsampling": {}
                    }
                }
            },
            {
                "name": "pvault_evaluate_construct_violations",
                "description": "Audit construct violations & ΔE.",
                "inputSchema": {
                    "type": "object",
                    "required": ["construct_seq"],
                    "properties": {
                        "vault": {},
                        "cluster_id": {},
                        "family_name": {},
                        "construct_seq": { "type": "string" },
                        "scope_handle": {}
                    }
                }
            },
            {
                "name": "pvault_compute_epistatic_rescue",
                "description": "Compute MI_APC epistatic rescue.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "vault": {},
                        "cluster_id": {},
                        "family_name": {},
                        "construct_seq": {},
                        "scope_handle": {},
                        "max_active_cols": {},
                        "top_k": {}
                    }
                }
            },
            {
                "name": "pvault_slice_phylogenetic_subclade",
                "description": "Build tree, ASR & subclade handle.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "vault": {},
                        "cluster_id": {},
                        "family_name": {},
                        "node_id": {},
                        "algorithm": { "type": "string", "enum": ["nj", "upgma"] },
                        "asr_model": { "type": "string", "enum": ["blosum62", "jukes-cantor"] },
                        "sdp_rules": {},
                        "scope_handle": {},
                        "max_leaves": {}
                    }
                }
            }
        ]
    })
}
