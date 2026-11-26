//! Static JSON Schema Definitions for the 8 Consolidated `pvault_*` MCP Tools.
//!
//! Embedded from compile-time generated `generated_tools_schema.json` (`INV-SCHEMA-IDL-1`,
//! `INV-SCHEMA-ZERO-RUNTIME-DEP-3`) so default runtime builds have zero `schemars` dependency.

use serde_json::Value;

const GENERATED_TOOLS_SCHEMA_JSON: &str = include_str!("generated_tools_schema.json");

/// Returns the static MCP `tools/list` schema payload for all 8 `pvault_*` tools (`< 12,288 B`).
#[must_use]
pub fn list_tools_payload() -> Value {
    serde_json::from_str(GENERATED_TOOLS_SCHEMA_JSON).unwrap_or(Value::Null)
}
