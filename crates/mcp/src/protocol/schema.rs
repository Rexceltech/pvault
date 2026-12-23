//! Static JSON Schema Definitions for the 9 Consolidated `pvault_*` MCP Tools.
//!
//! Embedded from compile-time generated `generated_tools_schema.json` (`INV-SCHEMA-IDL-1`,
//! `INV-SCHEMA-ZERO-RUNTIME-DEP-3`) so default runtime builds have zero `schemars` dependency.
//! Supports transport-scoped `tools/list` projection (`INV-MCP-TRANSPORT-SCOPED-SCHEMA-2`):
//! remote HTTP `/mcp` deterministically strips server-local `output_path` arguments.

use super::McpTransportKind;
use serde_json::Value;

const GENERATED_TOOLS_SCHEMA_JSON: &str = include_str!("generated_tools_schema.json");

/// Lean opinionated MCP wire ceiling for minified `tools/list` over remote HTTP `/mcp` (`9 KiB`;
/// `INV-MCP-LEAN-OPINIONATED-SURFACE-1`, `INV-PVVEP-OPTIMIZE-4SURFACE-1`).
pub const MAX_LEAN_HTTP_TOOLS_LIST_BYTES: usize = 9_216;

/// Lean opinionated MCP wire ceiling for minified `tools/list` over local `stdio` (`9.5 KiB`;
/// `INV-MCP-LEAN-OPINIONATED-SURFACE-1`, `INV-PVVEP-OPTIMIZE-4SURFACE-1`).
pub const MAX_LEAN_STDIO_TOOLS_LIST_BYTES: usize = 9_728;

/// Strips server-local filesystem arguments (`output_path`) from a compiled `tools/list` payload
/// when serving over [`McpTransportKind::RemoteHttp`] (`INV-MCP-TRANSPORT-SCOPED-SCHEMA-2`).
pub fn project_tools_payload_for_transport(
    mut payload: Value,
    transport: McpTransportKind,
) -> Value {
    if transport == McpTransportKind::LocalStdio {
        return payload;
    }
    if let Some(tools) = payload.get_mut("tools").and_then(Value::as_array_mut) {
        for tool in tools {
            if let Some(schema) = tool.get_mut("inputSchema").and_then(Value::as_object_mut) {
                if let Some(props) = schema.get_mut("properties").and_then(Value::as_object_mut) {
                    props.remove("output_path");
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
/// (`LocalStdio`: 54 params `< 9,728 B`; `RemoteHttp`: 48 params `< 9,216 B`, zero `output_path`).
#[must_use]
pub fn list_tools_payload_for_transport(transport: McpTransportKind) -> Value {
    let base = serde_json::from_str(GENERATED_TOOLS_SCHEMA_JSON).unwrap_or(Value::Null);
    project_tools_payload_for_transport(base, transport)
}
