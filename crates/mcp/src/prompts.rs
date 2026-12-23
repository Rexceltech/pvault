//! Curated MCP Prompts (`prompts/list` & `prompts/get`) for `pvault-mcp`
//! (`INV-MCP-CURATED-PROMPTS-3`, strictly `< 4,096 B` inside `INV-5.1`).

use crate::protocol::parse_mcp_optimize_budget;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Hard wire byte ceiling (`< 4,096 B`) on both `prompts/list` and every `prompts/get` JSON-RPC
/// response frame (`INV-MCP-CURATED-PROMPTS-3`).
pub const MAX_MCP_PROMPT_RESPONSE_BYTES: usize = 4_096;

/// Maximum UTF-8 character count accepted for a single `prompts/get` argument value.
pub const MAX_PROMPT_ARG_CHARS: usize = 2_048;

/// Maximum UTF-8 byte length accepted for a single `prompts/get` argument value.
pub const MAX_PROMPT_ARG_BYTES: usize = 2_048;

/// Maximum combined UTF-8 byte length across all arguments in one `prompts/get` request.
pub const MAX_TOTAL_PROMPT_ARGS_BYTES: usize = 2_048;

/// Closed 1-byte ADT enumerating the 4 curated MCP workflow prompts
/// (`Option<McpPromptId>` is 1 byte via non-zero niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum McpPromptId {
    AuditConstruct = 1,
    CompareHomologs3d = 2,
    DesignStabilizingMutants = 3,
    FindCatalyticMotifs = 4,
}

const _: () = assert!(core::mem::size_of::<Option<McpPromptId>>() == 1);

struct PromptArgSpec {
    name: &'static str,
    description: &'static str,
    required: bool,
}

const AUDIT_CONSTRUCT_ARGS: &[PromptArgSpec] = &[
    PromptArgSpec {
        name: "sequence_or_accession",
        description: "Amino acid/DNA sequence, FASTA, UniProt/PDB accession, or staged @s_<16-hex> handle.",
        required: true,
    },
    PromptArgSpec {
        name: "intent",
        description: "Compartment intent: cytosolic, secreted, or membrane.",
        required: false,
    },
    PromptArgSpec {
        name: "host",
        description: "Expression host for codon tables & leaders: e_coli, mammalian, insect, or yeast.",
        required: false,
    },
];

const COMPARE_HOMOLOGS_3D_ARGS: &[PromptArgSpec] = &[
    PromptArgSpec {
        name: "accession_or_sequence",
        description: "UniProt/PDB accession, amino acid sequence, or staged @s_<16-hex> structure handle.",
        required: true,
    },
    PromptArgSpec {
        name: "vault",
        description: "Optional target vault or group (e.g., sprot2503, pfam_a, uniref30_2601, all).",
        required: false,
    },
];

const DESIGN_STABILIZING_MUTANTS_ARGS: &[PromptArgSpec] = &[
    PromptArgSpec {
        name: "target",
        description: "UniProt/PDB accession, sequence/FASTA, cluster ID/family, or staged @s_<16-hex> handle.",
        required: true,
    },
    PromptArgSpec {
        name: "budget",
        description: "Mutation count or range (default 1-3, up to 12).",
        required: false,
    },
    PromptArgSpec {
        name: "intent",
        description: "Compartment intent: cytosolic, secreted, or membrane.",
        required: false,
    },
];

const FIND_CATALYTIC_MOTIFS_ARGS: &[PromptArgSpec] = &[
    PromptArgSpec {
        name: "query_or_motif",
        description: "Named @<motif> alias, PROSITE pattern, 3D triad constellation, family, or keyword.",
        required: true,
    },
    PromptArgSpec {
        name: "vault",
        description: "Optional target vault (e.g., sprot2503, pfam_a, structures).",
        required: false,
    },
];

impl McpPromptId {
    /// All 4 curated MCP prompts in canonical presentation order.
    pub const ALL: [Self; 4] = [
        Self::AuditConstruct,
        Self::CompareHomologs3d,
        Self::DesignStabilizingMutants,
        Self::FindCatalyticMotifs,
    ];

    /// Parses a prompt identifier name into a closed [`McpPromptId`].
    #[inline]
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "audit-construct" => Some(Self::AuditConstruct),
            "compare-homologs-3d" => Some(Self::CompareHomologs3d),
            "design-stabilizing-mutants" => Some(Self::DesignStabilizingMutants),
            "find-catalytic-motifs" => Some(Self::FindCatalyticMotifs),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::AuditConstruct => "audit-construct",
            Self::CompareHomologs3d => "compare-homologs-3d",
            Self::DesignStabilizingMutants => "design-stabilizing-mutants",
            Self::FindCatalyticMotifs => "find-catalytic-motifs",
        }
    }

    #[inline]
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::AuditConstruct => "Audit Protein Construct",
            Self::CompareHomologs3d => "Compare Homologs & 3D Geometry",
            Self::DesignStabilizingMutants => "Design Stabilizing Mutants",
            Self::FindCatalyticMotifs => "Find Catalytic Motifs & Triads",
        }
    }

    #[inline]
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::AuditConstruct => {
                "Pre-flight construct audit for topology, 3D liabilities, disulfides, cofactors, and VEP fitness."
            }
            Self::CompareHomologs3d => {
                "Search sequence/3Di homologs, filter by biophysics, and compare 3D contacts & active-site geometry."
            }
            Self::DesignStabilizingMutants => {
                "Run Potts-guided multi-mutant optimization with functional site locking and developability checks."
            }
            Self::FindCatalyticMotifs => {
                "Screen vaults for named PROSITE/3Di motifs, catalytic triads, and conserved active-site columns."
            }
        }
    }

    const fn arg_specs(self) -> &'static [PromptArgSpec] {
        match self {
            Self::AuditConstruct => AUDIT_CONSTRUCT_ARGS,
            Self::CompareHomologs3d => COMPARE_HOMOLOGS_3D_ARGS,
            Self::DesignStabilizingMutants => DESIGN_STABILIZING_MUTANTS_ARGS,
            Self::FindCatalyticMotifs => FIND_CATALYTIC_MOTIFS_ARGS,
        }
    }
}

/// Fail-closed validation error returned by [`get_prompt_payload`] (mapped to JSON-RPC `-32602`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptGetError {
    message: String,
}

impl PromptGetError {
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl std::fmt::Display for PromptGetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PromptGetError {}

/// Returns the static MCP `prompts/list` discovery payload (`< 4,096 B`, `INV-MCP-CURATED-PROMPTS-3`).
#[must_use]
pub fn list_prompts_payload() -> Value {
    let prompts: Vec<Value> = McpPromptId::ALL
        .into_iter()
        .map(|prompt| {
            let args: Vec<Value> = prompt
                .arg_specs()
                .iter()
                .map(|arg| {
                    json!({
                        "name": arg.name,
                        "description": arg.description,
                        "required": arg.required,
                    })
                })
                .collect();
            json!({
                "name": prompt.name(),
                "title": prompt.title(),
                "description": prompt.description(),
                "arguments": args,
            })
        })
        .collect();
    json!({ "prompts": prompts })
}

/// Validates and renders a curated MCP `prompts/get` response (`INV-MCP-CURATED-PROMPTS-3`).
pub fn get_prompt_payload(params: &Value) -> Result<Value, PromptGetError> {
    let obj = params
        .as_object()
        .ok_or_else(|| PromptGetError::new("Invalid params: prompts/get requires a JSON object"))?;
    let raw_name = obj.get("name").and_then(Value::as_str).ok_or_else(|| {
        PromptGetError::new("Invalid params: prompts/get requires a non-empty string 'name'")
    })?;
    let prompt_id = McpPromptId::parse(raw_name).ok_or_else(|| {
        PromptGetError::new(format!(
            "Unknown prompt '{}'; valid prompts are: audit-construct, compare-homologs-3d, design-stabilizing-mutants, find-catalytic-motifs",
            sanitize_error_snippet(raw_name)
        ))
    })?;

    let raw_args = parse_arguments_map(obj.get("arguments"))?;
    let clean_args = validate_and_sanitize_args(prompt_id, raw_args)?;
    let text = render_prompt_text(prompt_id, &clean_args);

    Ok(json!({
        "description": prompt_id.description(),
        "messages": [
            {
                "role": "user",
                "content": {
                    "type": "text",
                    "text": text
                }
            }
        ]
    }))
}

fn parse_arguments_map(raw: Option<&Value>) -> Result<&Map<String, Value>, PromptGetError> {
    static EMPTY_ARGS: std::sync::OnceLock<Map<String, Value>> = std::sync::OnceLock::new();
    match raw {
        None | Some(Value::Null) => Ok(EMPTY_ARGS.get_or_init(Map::new)),
        Some(Value::Object(map)) => Ok(map),
        Some(_) => Err(PromptGetError::new(
            "Invalid params: 'arguments' must be a JSON object mapping argument names to strings",
        )),
    }
}

fn sanitize_error_snippet(raw: &str) -> String {
    raw.chars().filter(|c| !c.is_control()).take(48).collect()
}

fn sanitize_prompt_arg_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = false;
    for ch in raw.chars() {
        if ch == '\r' || ch == '\n' || ch == '\t' {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
            continue;
        }
        if ch.is_control() {
            continue;
        }
        if ch == ' ' {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
            continue;
        }
        out.push(ch);
        prev_space = false;
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

fn validate_enum_arg(
    prompt_name: &'static str,
    key: &str,
    val: &str,
) -> Result<String, PromptGetError> {
    match key {
        "intent" => {
            let lower = val.to_ascii_lowercase();
            match lower.as_str() {
                "cytosolic" | "secreted" | "membrane" => Ok(lower),
                _ => Err(PromptGetError::new(format!(
                    "Invalid 'intent' for prompt '{prompt_name}'; expected one of cytosolic, secreted, membrane"
                ))),
            }
        }
        "host" => {
            let lower = val.to_ascii_lowercase();
            match lower.as_str() {
                "e_coli" | "mammalian" | "insect" | "yeast" => Ok(lower),
                _ => Err(PromptGetError::new(format!(
                    "Invalid 'host' for prompt '{prompt_name}'; expected one of e_coli, mammalian, insect, yeast (omit for host-neutral)"
                ))),
            }
        }
        "budget" => {
            parse_mcp_optimize_budget(Some(val)).map_err(|e| {
                PromptGetError::new(format!("Invalid 'budget' for prompt '{prompt_name}': {e}"))
            })?;
            Ok(val.to_owned())
        }
        _ => Ok(val.to_owned()),
    }
}

fn validate_and_sanitize_args(
    prompt_id: McpPromptId,
    raw_args: &Map<String, Value>,
) -> Result<BTreeMap<&'static str, String>, PromptGetError> {
    let specs = prompt_id.arg_specs();
    let prompt_name = prompt_id.name();
    let mut validated: BTreeMap<&'static str, String> = BTreeMap::new();
    let mut total_bytes: usize = 0;

    for (raw_key, raw_val) in raw_args {
        let Some(spec) = specs.iter().find(|s| s.name == raw_key.as_str()) else {
            return Err(PromptGetError::new(format!(
                "Unknown argument '{}' for prompt '{prompt_name}'",
                sanitize_error_snippet(raw_key)
            )));
        };
        let Some(raw_str) = raw_val.as_str() else {
            return Err(PromptGetError::new(format!(
                "Argument '{}' for prompt '{prompt_name}' must be a string",
                spec.name
            )));
        };
        if raw_str.len() > MAX_PROMPT_ARG_BYTES || raw_str.chars().count() > MAX_PROMPT_ARG_CHARS {
            return Err(PromptGetError::new(format!(
                "Argument '{}' for prompt '{prompt_name}' exceeds maximum length ({MAX_PROMPT_ARG_CHARS} chars / {MAX_PROMPT_ARG_BYTES} bytes)",
                spec.name
            )));
        }
        let cleaned = sanitize_prompt_arg_value(raw_str);
        if cleaned.is_empty() {
            if spec.required {
                return Err(PromptGetError::new(format!(
                    "Required argument '{}' for prompt '{prompt_name}' must not be blank",
                    spec.name
                )));
            }
            continue;
        }
        let canonical = validate_enum_arg(prompt_name, spec.name, &cleaned)?;
        total_bytes = total_bytes.saturating_add(canonical.len());
        if total_bytes > MAX_TOTAL_PROMPT_ARGS_BYTES {
            return Err(PromptGetError::new(format!(
                "Combined argument length for prompt '{prompt_name}' exceeds maximum ({MAX_TOTAL_PROMPT_ARGS_BYTES} bytes)"
            )));
        }
        validated.insert(spec.name, canonical);
    }

    for spec in specs {
        if spec.required && !validated.contains_key(spec.name) {
            return Err(PromptGetError::new(format!(
                "Missing required argument '{}' for prompt '{prompt_name}'",
                spec.name
            )));
        }
    }

    Ok(validated)
}

fn render_prompt_text(prompt_id: McpPromptId, args: &BTreeMap<&'static str, String>) -> String {
    let mut out = String::with_capacity(768);
    match prompt_id {
        McpPromptId::AuditConstruct => {
            let target = args.get("sequence_or_accession").map_or("", String::as_str);
            let _ = write!(
                out,
                "Audit protein construct `{target}` using pvault:\n\
                 1. Read `pvault://guides/scientific-accuracy` before interpreting findings.\n\
                 2. If `{target}` is an accession, inspect it with `pvault_lookup_accession` and pass it as `parent` (or pass raw sequence/FASTA as `sequence`, or staged `@s_<16-hex>` as `parent`) into `pvault_evaluate_construct`."
            );
            if let Some(intent) = args.get("intent") {
                let _ = write!(out, " Set `intent: \"{intent}\"`.");
            }
            if let Some(host) = args.get("host") {
                let _ = write!(out, " Set `host: \"{host}\"`.");
            }
            out.push_str(
                "\n3. Report `audit_scope`, `evidence_coverage`, `audit_checks`, `template_caveats[]`, and disjoint `conflicts[]`, `observations[]`, and `skipped[]` (do not invent traffic-light verdicts; read `drill_down` URIs via `resources/read` if spilled).",
            );
        }
        McpPromptId::CompareHomologs3d => {
            let target = args.get("accession_or_sequence").map_or("", String::as_str);
            let vault_hint = args.get("vault").map(String::as_str);
            let _ = write!(
                out,
                "Compare sequence and 3D structural homologs of `{target}` using pvault:\n\
                 1. Read `pvault://guides/scientific-accuracy` and `pvault://schema/where-dsl`.\n\
                 2. Run `pvault_search_homologs` on `{target}` (`mode: \"homolog_align\"` for 1D and `mode: \"structural_3di\"` for 3D fold hits)"
            );
            if let Some(v) = vault_hint {
                let _ = write!(out, " targeting `vault: \"{v}\"`");
            }
            out.push_str(
                " to obtain `@h_xxxx` result handles.\n\
                 3. Narrow candidates with `pvault_query` (e.g., `@h_xxxx AND has_3d = true ORDER BY gravy ASC LIMIT 8`) and verify active-site distances, pLDDT, disulfides, and hinges with `pvault_measure_3d_geometry`.",
            );
        }
        McpPromptId::DesignStabilizingMutants => {
            let target = args.get("target").map_or("", String::as_str);
            let budget = args.get("budget").map_or("1-3", String::as_str);
            let _ = write!(
                out,
                "Design stabilizing multi-mutant variants for `{target}` using pvault:\n\
                 1. Read `pvault://guides/scientific-accuracy` first.\n\
                 2. Run `pvault_optimize_construct` with `target: \"{target}\"` and `budget: \"{budget}\"`"
            );
            if let Some(intent) = args.get("intent") {
                let _ = write!(out, ", `intent: \"{intent}\"`");
            }
            out.push_str(
                " (keeps automatic functional/metal site locking and developability cross-checks ON).\n\
                 3. Cross-check top candidates with `pvault_evaluate_construct` (using `parent` + `mutations` shorthand) and inspect clade conservation/3D hotspots via `pvault_inspect_cluster`, reporting `total_delta_e`, `additive_delta_e`, `epistatic_delta_e`, `evidence_coverage`, and `skipped[]`.",
            );
        }
        McpPromptId::FindCatalyticMotifs => {
            let query = args.get("query_or_motif").map_or("", String::as_str);
            let vault = args.get("vault").map_or("default", String::as_str);
            let _ = write!(
                out,
                "Screen pvault for catalytic motifs and active-site triads matching `{query}`:\n\
                 1. Read `pvault://guides/scientific-accuracy` and resolve aliases via `pvault://catalog/motifs/lookup/<keyword>` or `pvault://catalog/presets` if needed.\n\
                 2. Run `pvault_query` against `FROM {vault}` using `WHERE motif = '@<alias>'` or 3D `WHERE triad = '...'` (add `is_centroid = true` for fast family scans, and avoid bare `coiled_coils >= 1` traps).\n\
                 3. Inspect top family conservation with `pvault_inspect_cluster` and confirm 3D active-site geometry with `pvault_measure_3d_geometry`."
            );
        }
    }
    out
}

#[cfg(test)]
#[allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Unit test assertions"
)]
mod tests {
    use super::*;

    #[test]
    fn prompts_list_exposes_4_curated_prompts_within_4k_budget() {
        let payload = list_prompts_payload();
        let raw = serde_json::to_vec(&payload).expect("serialize prompts/list");
        assert!(
            raw.len() < MAX_MCP_PROMPT_RESPONSE_BYTES,
            "prompts/list payload {} B must stay < {} B",
            raw.len(),
            MAX_MCP_PROMPT_RESPONSE_BYTES
        );
        let arr = payload["prompts"].as_array().expect("prompts array");
        assert_eq!(arr.len(), 4);
        let names: Vec<&str> = arr.iter().filter_map(|p| p["name"].as_str()).collect();
        assert_eq!(
            names,
            vec![
                "audit-construct",
                "compare-homologs-3d",
                "design-stabilizing-mutants",
                "find-catalytic-motifs",
            ]
        );
        for p in arr {
            assert!(!p["title"].as_str().unwrap_or("").is_empty());
            assert!(!p["description"].as_str().unwrap_or("").is_empty());
            let args = p["arguments"].as_array().expect("arguments array");
            assert!(!args.is_empty());
            assert_eq!(args[0]["required"], json!(true));
        }
    }

    #[test]
    fn prompts_get_renders_all_4_prompts_and_sanitizes_control_chars() {
        let cases = [
            (
                "audit-construct",
                json!({ "sequence_or_accession": "P04637\r\n\x00\t", "intent": "CYTOSOLIC", "host": "e_coli" }),
                "pvault_evaluate_construct",
            ),
            (
                "compare-homologs-3d",
                json!({ "accession_or_sequence": "1N8Z_B", "vault": "sprot2503" }),
                "pvault_search_homologs",
            ),
            (
                "design-stabilizing-mutants",
                json!({ "target": "P01116", "budget": "2-4", "intent": "secreted" }),
                "pvault_optimize_construct",
            ),
            (
                "find-catalytic-motifs",
                json!({ "query_or_motif": "@walker_a", "vault": "pfam_a" }),
                "pvault_query",
            ),
        ];
        for (name, args, expected_tool) in cases {
            let payload = get_prompt_payload(&json!({ "name": name, "arguments": args }))
                .unwrap_or_else(|e| panic!("prompt {name} failed: {e}"));
            let bytes = serde_json::to_vec(&payload).expect("serialize prompt");
            assert!(
                bytes.len() < MAX_MCP_PROMPT_RESPONSE_BYTES,
                "prompt {name} payload {} B must stay < {} B",
                bytes.len(),
                MAX_MCP_PROMPT_RESPONSE_BYTES
            );
            let msg_text = payload["messages"][0]["content"]["text"]
                .as_str()
                .expect("message text");
            assert_eq!(payload["messages"][0]["role"], json!("user"));
            assert_eq!(payload["messages"][0]["content"]["type"], json!("text"));
            assert!(msg_text.contains(expected_tool));
            assert!(msg_text.contains("pvault://guides/scientific-accuracy"));
            assert!(!msg_text.contains('\0'));
            assert!(!msg_text.contains('\r'));
        }
    }

    #[test]
    fn prompts_get_rejects_invalid_inputs_fail_closed() {
        let invalid_cases = [
            json!({}),
            json!({ "name": "nonexistent-prompt" }),
            json!({ "name": "audit-construct" }),
            json!({ "name": "audit-construct", "arguments": "not-an-object" }),
            json!({ "name": "audit-construct", "arguments": { "sequence_or_accession": "   \r\n\x00" } }),
            json!({ "name": "audit-construct", "arguments": { "sequence_or_accession": 123 } }),
            json!({ "name": "audit-construct", "arguments": { "sequence_or_accession": "P04637", "unknown_arg": "x" } }),
            json!({ "name": "audit-construct", "arguments": { "sequence_or_accession": "P04637", "intent": "nuclear" } }),
            json!({ "name": "audit-construct", "arguments": { "sequence_or_accession": "P04637", "host": "auto" } }),
            json!({ "name": "design-stabilizing-mutants", "arguments": { "target": "P04637", "budget": "0-15" } }),
            json!({ "name": "audit-construct", "arguments": { "sequence_or_accession": "A".repeat(MAX_PROMPT_ARG_CHARS + 1) } }),
        ];
        for bad in invalid_cases {
            assert!(
                get_prompt_payload(&bad).is_err(),
                "expected fail-closed error for {bad}"
            );
        }
    }
}
