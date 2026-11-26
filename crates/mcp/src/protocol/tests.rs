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
    assert_eq!(
        serde_json::to_value(SearchMode::Structural3Di).expect("serialize SearchMode"),
        json!("structural_3di")
    );

    let q_params: QueryParams = serde_json::from_value(json!({
        "query": "FROM default WHERE len >= 50",
        "explain": true,
        "histograms": false
    }))
    .expect("QueryParams deserializes with explain");
    assert!(q_params.explain);
    assert!(!q_params.histograms);

    // Legacy retired fields must fail closed via #[serde(deny_unknown_fields)]
    assert!(
        serde_json::from_value::<QueryParams>(json!({
            "query": "FROM default",
            "where": "len >= 50"
        }))
        .is_err()
    );
    assert!(
        serde_json::from_value::<QueryParams>(json!({
            "query": "FROM default",
            "prosite_scan_mode": "centroid_fast"
        }))
        .is_err()
    );

    let payload = list_tools_payload();
    let payload_bytes = serde_json::to_vec(&payload).expect("serialize tools/list");
    assert!(
        payload_bytes.len() < 12_288,
        "tools/list schema {} bytes must stay < 12,288 B",
        payload_bytes.len()
    );
    let tools = payload["tools"].as_array().expect("tools array");
    for tool in tools {
        let name = tool["name"].as_str().expect("tool name");
        let annotations = tool["annotations"]
            .as_object()
            .expect("each MCP tool must declare read-only annotations");
        assert_eq!(
            annotations.get("readOnlyHint").and_then(Value::as_bool),
            Some(true),
            "{name} must declare readOnlyHint=true"
        );
        assert_eq!(
            annotations.get("destructiveHint").and_then(Value::as_bool),
            Some(false),
            "{name} must declare destructiveHint=false"
        );
        assert_eq!(
            annotations.get("idempotentHint").and_then(Value::as_bool),
            Some(true),
            "{name} must declare idempotentHint=true"
        );
        assert_eq!(
            annotations.get("openWorldHint").and_then(Value::as_bool),
            Some(false),
            "{name} must declare openWorldHint=false"
        );
        let props = tool["inputSchema"]["properties"]
            .as_object()
            .expect("properties object");
        let has_explain_prop = props.contains_key("explain");
        assert_eq!(
            has_explain_prop,
            name == "pvault_query",
            "only pvault_query exposes explain in tools/list (saw {name}: {has_explain_prop})"
        );
        if name == "pvault_query" {
            assert_eq!(props.len(), 4);
            for k in ["query", "explain", "histograms", "output_path"] {
                assert!(props.contains_key(k), "pvault_query missing property {k}");
            }
        }
        assert!(!props.contains_key("prosite_scan_mode"));
        assert!(!props.contains_key("min_plddt"));
        assert!(!props.contains_key("max_b_factor"));
        if name == "pvault_materialize_msa" {
            assert!(!props.contains_key("min_pct_id"));
            assert!(!props.contains_key("min_cov"));
        }
        if name == "pvault_search_homologs" {
            assert_eq!(
                props["mode"]["enum"],
                json!(["homolog_align", "structural_3di"]),
                "pvault_search_homologs.mode enum must match SearchMode::as_str()"
            );
        }
        if name == "pvault_measure_3d_geometry" {
            assert!(!props.contains_key("where"));
        }
    }
}

#[cfg(feature = "schema")]
#[test]
fn test_mcp_generated_tools_schema_has_zero_drift() {
    let rendered =
        schema_gen::render_mcp_tools_schema_json().expect("compile MCP tools/list schema");
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src/protocol/generated_tools_schema.json");
    if std::env::var_os("PVAULT_UPDATE_SCHEMAS").is_some() {
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, &rendered).expect("write temp generated_tools_schema.json");
        std::fs::rename(&tmp, &path).expect("atomic rename generated_tools_schema.json");
    }
    let committed = std::fs::read_to_string(&path).expect(
        "generated_tools_schema.json must exist (run PVAULT_UPDATE_SCHEMAS=1 cargo test -p pvault-mcp --features schema)",
    );
    assert_eq!(
        committed, rendered,
        "generated_tools_schema.json drifted from *Params structs; regenerate with PVAULT_UPDATE_SCHEMAS=1 cargo test -p pvault-mcp --features schema"
    );
}

#[test]
fn test_evaluate_construct_params_accepts_parent() {
    let eval_with_parent: EvaluateConstructParams = serde_json::from_value(json!({
        "construct_seq": "MKVLWAALLV",
        "parent": "P01116"
    }))
    .expect("EvaluateConstructParams deserializes with parent");
    assert_eq!(eval_with_parent.parent.as_deref(), Some("P01116"));
}
