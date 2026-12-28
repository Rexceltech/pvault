//! Unit tests for `pvault_mcp::protocol` schemas and parameter deserialization.

use super::*;
use serde_json::json;

#[test]
fn test_protocol_version_negotiation_and_default_2025_06_18() {
    assert_eq!(core::mem::size_of::<Option<McpProtocolVersion>>(), 1);
    assert_eq!(
        McpProtocolVersion::default(),
        McpProtocolVersion::V2025_06_18
    );
    assert_eq!(
        McpProtocolVersion::negotiate(Some("2024-11-05")),
        McpProtocolVersion::V2024_11_05
    );
    assert_eq!(
        McpProtocolVersion::negotiate(Some("2025-03-26")),
        McpProtocolVersion::V2025_03_26
    );
    assert_eq!(
        McpProtocolVersion::negotiate(Some("2025-06-18")),
        McpProtocolVersion::V2025_06_18
    );
    assert_eq!(
        McpProtocolVersion::negotiate(Some("2025-11-25")),
        McpProtocolVersion::V2025_06_18
    );
    assert_eq!(
        McpProtocolVersion::negotiate(None),
        McpProtocolVersion::V2025_06_18
    );
    assert_eq!(McpProtocolVersion::V2025_06_18.as_str(), "2025-06-18");
}

#[test]
fn test_all_mcp_tools_documented_in_mcp_server_md() {
    let mcp_doc = include_str!("../../../../docs/mcp-server.md");
    let payload = list_tools_payload();
    let tools = payload["tools"]
        .as_array()
        .expect("list_tools_payload must contain tools array");
    assert_eq!(tools.len(), 9);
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
        "histograms": false
    }))
    .expect("QueryParams deserializes without explain");
    assert!(!q_params.histograms);

    // Legacy retired fields must fail closed via #[serde(deny_unknown_fields)] with contextual migration hints
    let explain_err = deserialize_mcp_params::<QueryParams>(
        "pvault_query",
        &json!({ "query": "FROM default", "explain": true }),
    )
    .expect_err("explain must be rejected on MCP pvault_query");
    assert!(explain_err.to_string().contains("trimmed from MCP"));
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
}

fn assert_read_only_tool_annotations(name: &str, tool: &Value) {
    let annotations = tool["annotations"]
        .as_object()
        .expect("each MCP tool must declare read-only annotations");
    for (k, expected) in [
        ("readOnlyHint", true),
        ("destructiveHint", false),
        ("idempotentHint", true),
        ("openWorldHint", false),
    ] {
        assert_eq!(
            annotations.get(k).and_then(Value::as_bool),
            Some(expected),
            "{name} must declare {k}={expected}"
        );
    }
}

fn assert_tool_schema_invariants(name: &str, props: &serde_json::Map<String, Value>) {
    assert!(
        !props.contains_key("explain"),
        "{name} must not expose explain"
    );
    assert!(!props.contains_key("prosite_scan_mode"));
    assert!(!props.contains_key("min_plddt"));
    assert!(!props.contains_key("max_b_factor"));
    if name == "pvault_query" {
        assert_eq!(props.len(), 3);
        for k in ["query", "histograms", "output_path"] {
            assert!(props.contains_key(k), "pvault_query missing property {k}");
        }
    }
    if name == "pvault_materialize_msa" {
        assert!(!props.contains_key("min_pct_id"));
        assert!(!props.contains_key("min_cov"));
        assert!(props.contains_key("target"));
        assert!(props.contains_key("max_id"));
        assert!(props.contains_key("min_query_pct_id"));
        assert!(props.contains_key("min_query_cov"));
    }
    if name == "pvault_search_homologs" {
        assert_eq!(
            props["mode"]["enum"],
            json!(["homolog_align", "structural_3di"]),
            "pvault_search_homologs.mode enum must match SearchMode::as_str()"
        );
    }
    if name == "pvault_measure_3d_geometry" {
        assert!(props.contains_key("partner"));
        assert!(!props.contains_key("interface_cutoff_a"));
        assert!(!props.contains_key("where"));
        assert!(!props.contains_key("export_pdb"));
        assert!(!props.contains_key("output_pdb_path"));
        assert!(!props.contains_key("output_path"));
    }
    if name == "pvault_evaluate_construct" {
        assert!(props.contains_key("sequence"));
        assert!(props.contains_key("cluster"));
        assert!(props.contains_key("mutations"));
        assert!(props.contains_key("translate_dna"));
        assert!(props.contains_key("observed_mass_da"));
        assert!(props.contains_key("digest_protease"));
        assert!(!props.contains_key("construct_seq"));
        assert!(!props.contains_key("fasta_query"));
        assert!(!props.contains_key("dna_input_mode"));
        assert!(!props.contains_key("include_rescue"));
        assert!(!props.contains_key("mass_basis"));
        assert!(!props.contains_key("tolerance_da"));
    }
    if name == "pvault_optimize_construct" {
        assert_eq!(props.len(), 7);
        for k in [
            "target",
            "budget",
            "top_k",
            "lock_sites",
            "intent",
            "enforce_developability_constraints",
            "vault",
        ] {
            assert!(
                props.contains_key(k),
                "pvault_optimize_construct missing property {k}"
            );
        }
        assert!(!props.contains_key("output_path"));
        assert!(!props.contains_key("strategy"));
        assert!(!props.contains_key("allowed_aas"));
    }
}

#[test]
fn test_transport_scoped_tools_list_budgets_and_annotations() {
    let stdio_payload = list_tools_payload_for_transport(McpTransportKind::LocalStdio);
    let stdio_bytes = serde_json::to_vec(&stdio_payload).expect("serialize stdio tools/list");
    assert!(
        stdio_bytes.len() < MAX_LEAN_STDIO_TOOLS_LIST_BYTES,
        "stdio tools/list schema {} bytes must stay < {} B",
        stdio_bytes.len(),
        MAX_LEAN_STDIO_TOOLS_LIST_BYTES
    );
    let http_payload = list_tools_payload_for_transport(McpTransportKind::RemoteHttp);
    let http_bytes = serde_json::to_vec(&http_payload).expect("serialize http tools/list");
    assert!(
        http_bytes.len() < MAX_LEAN_HTTP_TOOLS_LIST_BYTES,
        "http tools/list schema {} bytes must stay < {} B",
        http_bytes.len(),
        MAX_LEAN_HTTP_TOOLS_LIST_BYTES
    );

    let mut stdio_param_count = 0usize;
    let tools = stdio_payload["tools"].as_array().expect("tools array");
    for tool in tools {
        let name = tool["name"].as_str().expect("tool name");
        let title = tool["title"]
            .as_str()
            .expect("each MCP tool must declare a human-readable title");
        assert!(
            !title.trim().is_empty() && title.len() <= 64,
            "{name} title '{title}' must be non-empty and <= 64 chars"
        );
        assert_read_only_tool_annotations(name, tool);
        let props = tool["inputSchema"]["properties"]
            .as_object()
            .expect("properties object");
        stdio_param_count += props.len();
        assert_tool_schema_invariants(name, props);
    }
    let stdio_str = String::from_utf8(stdio_bytes).expect("utf8 stdio tools/list");
    assert!(
        !stdio_str.to_ascii_lowercase().contains("rescue"),
        "MCP tools/list must not advertise retired PROSS/SERp rescue: {stdio_str}"
    );
    let http_str = String::from_utf8(http_bytes).expect("utf8 http tools/list");
    assert!(
        !http_str.to_ascii_lowercase().contains("rescue"),
        "HTTP MCP tools/list must not advertise retired PROSS/SERp rescue: {http_str}"
    );
    assert_eq!(
        stdio_param_count, 64,
        "stdio tools/list must advertise exactly 64 params"
    );

    let mut http_param_count = 0usize;
    for tool in http_payload["tools"].as_array().expect("http tools array") {
        let name = tool["name"].as_str().expect("tool name");
        let props = tool["inputSchema"]["properties"]
            .as_object()
            .expect("properties object");
        http_param_count += props.len();
        assert!(
            !props.contains_key("output_path"),
            "RemoteHttp tools/list must omit output_path on {name} (INV-MCP-TRANSPORT-SCOPED-SCHEMA-2)"
        );
        // Remote HTTP MCP must advertise `@s_` / `inline PDB/CIF` rather than server-local `.pdb/.cif` paths.
        for param_name in ["query", "parent", "target"] {
            if let Some(desc) = props
                .get(param_name)
                .and_then(|p| p.get("description"))
                .and_then(Value::as_str)
            {
                assert!(
                    !desc.contains(".pdb") && !desc.contains(".cif"),
                    "RemoteHttp {name}.{param_name} must not advertise local .pdb/.cif paths: {desc}"
                );
            }
        }
        if name == "pvault_inspect_cluster" {
            assert_eq!(
                props.len(),
                10,
                "pvault_inspect_cluster must advertise exactly 10 HTTP params (+max_leaves, +contrast_with, +outgroup, +scan_convergence)"
            );
            assert!(props.contains_key("max_leaves"));
            assert!(props.contains_key("contrast_with"));
            assert!(props.contains_key("outgroup"));
            assert!(props.contains_key("scan_convergence"));
        }
    }
    assert_eq!(
        http_param_count, 58,
        "HTTP tools/list must advertise exactly 58 params"
    );
}

#[test]
fn test_transport_scoped_pdb_cif_wording_on_remote_http() {
    let stdio_payload = list_tools_payload_for_transport(McpTransportKind::LocalStdio);
    let http_payload = list_tools_payload_for_transport(McpTransportKind::RemoteHttp);
    let stdio_tools = stdio_payload["tools"].as_array().expect("stdio tools");
    let http_tools = http_payload["tools"].as_array().expect("http tools");
    for (tool_name, param_name) in [
        ("pvault_search_homologs", "query"),
        ("pvault_evaluate_construct", "parent"),
        ("pvault_optimize_construct", "target"),
    ] {
        let stdio_desc = stdio_tools
            .iter()
            .find(|t| t["name"].as_str() == Some(tool_name))
            .and_then(|t| t["inputSchema"]["properties"][param_name]["description"].as_str())
            .expect("stdio param desc");
        assert!(
            stdio_desc.contains(".pdb/.cif"),
            "LocalStdio {tool_name}.{param_name} must retain .pdb/.cif wording: {stdio_desc}"
        );
        let http_desc = http_tools
            .iter()
            .find(|t| t["name"].as_str() == Some(tool_name))
            .and_then(|t| t["inputSchema"]["properties"][param_name]["description"].as_str())
            .expect("http param desc");
        assert!(
            http_desc.contains("inline PDB/CIF") && http_desc.contains("@s_"),
            "RemoteHttp {tool_name}.{param_name} must advertise inline PDB/CIF + @s_ handle: {http_desc}"
        );
        assert!(
            !http_desc.contains(".pdb") && !http_desc.contains(".cif"),
            "RemoteHttp {tool_name}.{param_name} must not advertise local .pdb/.cif paths: {http_desc}"
        );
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
fn test_evaluate_construct_params_accepts_parent_mutations_and_polymorphic_targets() {
    let eval_with_parent: EvaluateConstructParams = serde_json::from_value(json!({
        "sequence": "MKVLWAALLV",
        "parent": "P01116",
        "mutations": ["V01=K2R"],
        "cluster": 42,
        "translate_dna": true
    }))
    .expect("EvaluateConstructParams deserializes with lean RM-168 fields");
    assert_eq!(eval_with_parent.parent.as_deref(), Some("P01116"));
    assert_eq!(
        eval_with_parent.resolve_cluster().expect("cluster"),
        (Some(42), None)
    );
    assert_eq!(
        eval_with_parent.resolve_dna_input_mode(),
        pvault_core::dna::DnaInputMode::Frame1
    );

    // Wave 14B (`INV-W14B-DNA-FAIL-CLOSED-6`): 2-chain mixed valid + malformed DNA fails closed
    // before routing in `resolve_sequence_with_dna`.
    let mixed_params: EvaluateConstructParams = serde_json::from_value(json!({
        "sequence": format!(
            ">OkChain\nATG{}TAA\n>BadChain\nATG{}TAG{}TAA",
            "GCT".repeat(15),
            "GCT".repeat(7),
            "GGC".repeat(15)
        ),
        "translate_dna": true
    }))
    .expect("mixed params");
    let mixed_err = mixed_params
        .resolve_sequence_with_dna(
            pvault_core::dna::DnaInputMode::Frame1,
            pvault_core::dna::DnaTranslTable::Standard1,
        )
        .expect_err("2-chain mixed DNA must fail closed in MCP resolve_sequence_with_dna")
        .to_string();
    assert!(
        mixed_err.contains("BadChain") && mixed_err.contains("premature internal stop"),
        "expected BadChain premature stop error, got: {mixed_err}"
    );

    // Polymorphic McpTargetId works on all 4 target slots (integer or string)
    let msa_int: MaterializeMsaParams =
        serde_json::from_value(json!({ "target": 7 })).expect("int target on materialize_msa");
    assert!(matches!(msa_int.target, McpTargetId::NumericId(7)));
    let insp_str: InspectClusterParams = serde_json::from_value(json!({ "target": "PF00069" }))
        .expect("str target on inspect_cluster");
    assert_eq!(
        insp_str.resolve_target().expect("target"),
        (None, Some("PF00069"))
    );
    let geom_int: Measure3dGeometryParams =
        serde_json::from_value(json!({ "accession": 9, "partner": "B" }))
            .expect("int seq_id with partner on measure_3d");
    assert!(matches!(
        geom_int.resolve_target().expect("geom target"),
        pvault_query::service::Measure3dTarget::BySeqId(_)
    ));
    assert_eq!(geom_int.partner.as_deref(), Some("B"));

    let cutoff_err = deserialize_mcp_params::<Measure3dGeometryParams>(
        "pvault_measure_3d_geometry",
        &json!({ "accession": "1JFF_A", "partner": "B", "interface_cutoff_a": 6.0 }),
    )
    .expect_err("interface_cutoff_a must fail closed on MCP");
    assert!(
        cutoff_err.to_string().contains("4.5 A") && cutoff_err.to_string().contains("measure-3d"),
        "expected migration hint on interface_cutoff_a, got: {cutoff_err}"
    );

    // Legacy field migration hints
    let legacy_err = deserialize_mcp_params::<EvaluateConstructParams>(
        "pvault_evaluate_construct",
        &json!({ "construct_seq": "MKVLWAALLV" }),
    )
    .expect_err("legacy construct_seq must fail closed");
    assert!(legacy_err.to_string().contains("use 'sequence' instead"));
    let dna_err = deserialize_mcp_params::<EvaluateConstructParams>(
        "pvault_evaluate_construct",
        &json!({ "sequence": "ATGGCC", "dna_input_mode": "longest_orf" }),
    )
    .expect_err("legacy dna_input_mode must fail closed");
    assert!(dna_err.to_string().contains("translate_dna: true"));

    let opt_params: OptimizeConstructParams = serde_json::from_value(json!({
        "target": "P04637",
        "budget": "2-4",
        "top_k": 6,
        "lock_sites": "42,67-70",
        "intent": "secreted"
    }))
    .expect("OptimizeConstructParams deserializes cleanly");
    assert_eq!(opt_params.resolve_budget().expect("budget"), (2, 4));
    assert_eq!(opt_params.resolve_top_k().expect("top_k"), 6);
    assert_eq!(
        opt_params.resolve_intent().expect("intent"),
        pvault_core::biophysics::ConstructCompartmentIntent::Secreted
    );
    assert_eq!(parse_mcp_optimize_budget(Some("3")).expect("exact"), (3, 3));
    assert!(parse_mcp_optimize_budget(Some("0")).is_err());
    assert!(parse_mcp_optimize_budget(Some("5-2")).is_err());
    assert!(parse_mcp_optimize_budget(Some("1-13")).is_err());

    let opt_hint = deserialize_mcp_params::<OptimizeConstructParams>(
        "pvault_optimize_construct",
        &json!({ "target": "P04637", "strategy": "beam" }),
    )
    .expect_err("trimmed strategy must fail closed on MCP");
    assert!(opt_hint.to_string().contains("trimmed from MCP"));
}
