//! Static JSON Schema Definitions for the 9 Consolidated `pvault_*` MCP Tools.
//!
//! Embedded from compile-time generated `generated_tools_schema.json` (`INV-SCHEMA-IDL-1`,
//! `INV-SCHEMA-ZERO-RUNTIME-DEP-3`) so default runtime builds have zero `schemars` dependency.
//! Supports transport-scoped `tools/list` projection (`INV-MCP-TRANSPORT-SCOPED-SCHEMA-2`):
//! remote HTTP `/mcp` deterministically strips server-local `output_path` arguments.

use super::McpTransportKind;
use serde_json::Value;

const GENERATED_TOOLS_SCHEMA_JSON: &str = include_str!("generated_tools_schema.json");

/// Lean opinionated MCP wire ceiling for minified `tools/list` over remote HTTP `/mcp` (`9.25 KiB`,
/// strictly `< 10 KiB`; `INV-MCP-LEAN-OPINIONATED-SURFACE-1`, `INV-CONTRAST-SDP-BOUNDED-5`).
pub const MAX_LEAN_HTTP_TOOLS_LIST_BYTES: usize = 9_472;

/// Lean opinionated MCP wire ceiling for minified `tools/list` over local `stdio` (`9.75 KiB`,
/// strictly `< 10 KiB`; `INV-MCP-LEAN-OPINIONATED-SURFACE-1`, `INV-CONTRAST-SDP-BOUNDED-5`).
pub const MAX_LEAN_STDIO_TOOLS_LIST_BYTES: usize = 9_984;

/// Transport-scoped remote HTTP parameter description overrides replacing server-local `.pdb/.cif`
/// file-path wording with `@s_xxxx[#C]` / inline PDB/CIF wording (`INV-MCP-TRANSPORT-SCOPED-SCHEMA-2`).
const REMOTE_HTTP_PARAM_DESC_OVERRIDES: &[(&str, &str, &str)] = &[
    (
        "pvault_search_homologs",
        "query",
        "AA seq, 3Di acc/seq, inline PDB/CIF, or @s_xxxx[#C].",
    ),
    (
        "pvault_evaluate_construct",
        "parent",
        "Parent (acc/FASTA/AA/inline PDB/CIF/@s_xxxx[#C]).",
    ),
    (
        "pvault_optimize_construct",
        "target",
        "Acc, seq/FASTA, inline PDB/CIF, @s_<hex>[#<C>], or cluster.",
    ),
];

/// Strips server-local filesystem arguments (`output_path`) and projects transport-scoped
/// structure-input descriptions from a compiled `tools/list` payload when serving over
/// [`McpTransportKind::RemoteHttp`] (`INV-MCP-TRANSPORT-SCOPED-SCHEMA-2`).
pub fn project_tools_payload_for_transport(
    mut payload: Value,
    transport: McpTransportKind,
) -> Value {
    if transport == McpTransportKind::LocalStdio {
        return payload;
    }
    if let Some(tools) = payload.get_mut("tools").and_then(Value::as_array_mut) {
        for tool in tools {
            let tool_name = tool.get("name").and_then(Value::as_str).map(str::to_owned);
            if let Some(schema) = tool.get_mut("inputSchema").and_then(Value::as_object_mut) {
                if let Some(props) = schema.get_mut("properties").and_then(Value::as_object_mut) {
                    props.remove("output_path");
                    if let Some(ref name) = tool_name {
                        for &(t_name, p_name, http_desc) in REMOTE_HTTP_PARAM_DESC_OVERRIDES {
                            if name == t_name
                                && let Some(prop_obj) =
                                    props.get_mut(p_name).and_then(Value::as_object_mut)
                            {
                                prop_obj.insert(
                                    "description".to_owned(),
                                    Value::String(http_desc.to_owned()),
                                );
                            }
                        }
                    }
                }
                if let Some(req) = schema.get_mut("required").and_then(Value::as_array_mut) {
                    req.retain(|v| v.as_str() != Some("output_path"));
                }
            }
        }
    }
    payload
}

/// Returns the static MCP `tools/list` schema payload for all 9 `pvault_*` tools (`LocalStdio` view).
#[must_use]
pub fn list_tools_payload() -> Value {
    list_tools_payload_for_transport(McpTransportKind::LocalStdio)
}

/// Returns the transport-scoped MCP `tools/list` schema payload for all 9 `pvault_*` tools
/// (`LocalStdio`: 59 params `< 9,728 B`; `RemoteHttp`: 53 params `< 9,216 B`, zero `output_path`).
#[must_use]
pub fn list_tools_payload_for_transport(transport: McpTransportKind) -> Value {
    let base = serde_json::from_str(GENERATED_TOOLS_SCHEMA_JSON).unwrap_or(Value::Null);
    project_tools_payload_for_transport(base, transport)
}
