//! JSON-RPC 2.0 Envelopes, Niche-Optimized Domain ADTs, and 9-Tool Schema Definitions (`pvault_mcp::protocol`).

mod params;
mod schema;
#[cfg(feature = "schema")]
pub mod schema_gen;
#[cfg(test)]
mod tests;

pub use self::params::*;
pub use self::schema::{
    MAX_LEAN_HTTP_TOOLS_LIST_BYTES, MAX_LEAN_STDIO_TOOLS_LIST_BYTES, list_tools_payload,
    list_tools_payload_for_transport, project_tools_payload_for_transport,
};
pub use crate::resources::{
    WhereDslTier, list_resource_templates_payload, list_resources_payload, read_resource_payload,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum number of rows exported when `output_path` is provided on `lookup`, `filter`, or `search` (`5,000`).
pub const MAX_MCP_EXPORT_ROWS: usize = 5_000;

/// Maximum inline amino acid characters returned for a single sequence before inline safety capping (`2,500`).
pub const MAX_INLINE_SEQ_CHARS: usize = 2_500;

/// Negotiated MCP protocol version (`Option<McpProtocolVersion>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum McpProtocolVersion {
    #[serde(rename = "2024-11-05")]
    V2024_11_05 = 1,
    #[serde(rename = "2025-03-26")]
    V2025_03_26 = 2,
    #[default]
    #[serde(rename = "2025-06-18")]
    V2025_06_18 = 3,
}

const _: () = assert!(core::mem::size_of::<Option<McpProtocolVersion>>() == 1);

impl McpProtocolVersion {
    /// Negotiates the MCP protocol version: exact-matches supported versions (`2024-11-05`,
    /// `2025-03-26`, `2025-06-18`) and returns the highest supported version (`2025-06-18`) for
    /// omitted, unknown, or newer client protocol versions (`INV-MCP-PROTOCOL-2025-06-18-1`).
    #[inline]
    #[must_use]
    pub fn negotiate(client_version: Option<&str>) -> Self {
        match client_version.map(str::trim) {
            Some("2024-11-05") => Self::V2024_11_05,
            Some("2025-03-26") => Self::V2025_03_26,
            // Exact "2025-06-18" as well as omitted, unknown, or newer versions negotiate V2025_06_18.
            _ => Self::V2025_06_18,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V2024_11_05 => "2024-11-05",
            Self::V2025_03_26 => "2025-03-26",
            Self::V2025_06_18 => "2025-06-18",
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
