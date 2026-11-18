//! Unit tests for `pvault_mcp::protocol` schemas and parameter deserialization.

use super::*;
use serde_json::json;

#[test]
fn test_all_mcp_tools_documented_in_mcp_server_md() {
    let mcp_doc = include_str!("../../../../docs/mcp-server.md");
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
