//! Unit tests for MCP tools, `INV-5.1` response compaction, and schema completeness.

use crate::protocol::{OverviewIncludeField, OverviewProjectionMask, list_tools_payload};
use crate::{MAX_MCP_RESPONSE_BYTES, MAX_MCP_TOOLS_LIST_BYTES};
use std::collections::BTreeSet;

const EXPECTED_TOOL_SCHEMAS: &[(&str, &[&str])] = &[
    ("pvault_vault_overview", &["vault", "include"]),
    (
        "pvault_lookup_accession",
        &["vault", "query", "mode", "limit", "include", "output_path"],
    ),
    (
        "pvault_filter_metadata",
        &[
            "vault",
            "where",
            "offset",
            "limit",
            "sort",
            "prosite_scan_mode",
            "include",
            "output_path",
            "explain",
        ],
    ),
    (
        "pvault_search_homologs",
        &[
            "vault",
            "query",
            "mode",
            "where",
            "min_pct_id",
            "min_pct_id_3di",
            "min_cov",
            "max_e_value",
            "min_plddt",
            "max_b_factor",
            "dedup_by_protein",
            "comp_bias",
            "scoring_mode",
            "two_pass",
            "limit",
            "sort",
            "include",
            "output_path",
        ],
    ),
    (
        "pvault_inspect_cluster",
        &[
            "vault",
            "cluster_id",
            "family_name",
            "where",
            "slice_subclade",
            "node_id",
            "algorithm",
            "asr_model",
            "sdp_rules",
            "max_leaves",
        ],
    ),
    (
        "pvault_measure_3d_geometry",
        &[
            "vault",
            "seq_id",
            "accession",
            "residue_pairs",
            "constellation",
            "where",
            "export_pdb",
            "output_pdb_path",
            "state_idx",
        ],
    ),
    (
        "pvault_materialize_msa",
        &[
            "vault",
            "handle_id_or_cluster_id",
            "fasta_query",
            "output_path",
            "max_sequences",
            "min_pct_id",
            "min_cov",
            "where",
            "col_start",
            "col_count",
            "query_seq",
            "header_format",
            "subsampling",
            "sdp_rules",
            "mode",
            "pairing_strategy",
        ],
    ),
    (
        "pvault_evaluate_construct",
        &[
            "vault",
            "cluster_id",
            "family_name",
            "construct_seq",
            "fasta_query",
            "pairing_strategy",
            "construct_seqs",
            "scan_mutagenesis_span",
            "output_path",
            "where",
            "include_epistasis",
            "include_rescue",
            "intent",
            "max_active_cols",
            "top_k",
        ],
    ),
];

#[test]
fn test_tools_list_schema_completeness_and_frame_budget() {
    let payload = list_tools_payload();
    let serialized_len = serde_json::to_string(&payload).map_or(0, |s| s.len());
    assert!(
        serialized_len > 0 && serialized_len + 64 < MAX_MCP_TOOLS_LIST_BYTES,
        "tools/list serialized length ({serialized_len}) must fit comfortably inside MAX_MCP_TOOLS_LIST_BYTES ({MAX_MCP_TOOLS_LIST_BYTES})"
    );

    let Some(tools) = payload["tools"].as_array() else {
        panic!("tools array missing");
    };
    assert_eq!(tools.len(), 8);

    for (tool_name, expected_keys) in EXPECTED_TOOL_SCHEMAS {
        let Some(tool) = tools
            .iter()
            .find(|t| t["name"].as_str() == Some(*tool_name))
        else {
            panic!("Missing tool {tool_name}");
        };
        let Some(props) = tool["inputSchema"]["properties"].as_object() else {
            panic!("Missing inputSchema.properties on {tool_name}");
        };
        assert!(
            props.contains_key("vault"),
            "Tool {tool_name} must expose 'vault' in inputSchema.properties"
        );
        let actual_set: BTreeSet<&str> = props.keys().map(String::as_str).collect();
        let expected_set: BTreeSet<&str> = expected_keys.iter().copied().collect();
        assert_eq!(
            actual_set, expected_set,
            "Schema key mismatch on tool {tool_name}"
        );
        for (prop_name, prop_schema) in props {
            let has_type_or_union = prop_schema["type"].as_str().is_some_and(|s| !s.is_empty())
                || prop_schema["oneOf"]
                    .as_array()
                    .is_some_and(|a| !a.is_empty());
            let desc = prop_schema["description"].as_str().unwrap_or("");
            assert!(
                has_type_or_union,
                "Property {tool_name}.{prop_name} must declare a non-empty JSON Schema 'type' or 'oneOf'"
            );
            assert!(
                !desc.is_empty(),
                "Property {tool_name}.{prop_name} must declare a non-empty JSON Schema 'description'"
            );
        }
    }
}

#[test]
fn test_compact_vault_overview_with_all_8_structure_sources_respects_inv_5_1() {
    use pvault_core::types::{
        DatasetProvenance, ProvenancePreset, SectionKind, StructureSource,
        StructureSourceSummaryDto,
    };
    use pvault_query::service::{VaultOverviewDto, VaultSectionDto};

    let sections: Vec<VaultSectionDto> = SectionKind::ALL
        .iter()
        .map(|&kind| VaultSectionDto {
            index: kind.as_usize(),
            name: kind.name().to_owned(),
            offset: 0,
            byte_len: 1024 * 1024,
            crc32c: 0,
            megabytes: 1.0,
            bits_per_residue: 0.5,
        })
        .collect();
    let structure_sources: Vec<StructureSourceSummaryDto> = StructureSource::ALL
        .iter()
        .enumerate()
        .map(|(i, &src)| {
            StructureSourceSummaryDto::from_source(
                src,
                src.default_license_kind(),
                (i as u64 + 1) * 10_000,
            )
        })
        .collect();
    let dto = VaultOverviewDto {
        entity_kind: pvault_core::types::VaultEntityKind::FullLengthProtein,
        topology_mode: 0,
        flags: 0,
        total_clusters: 127_203,
        total_sequences: 573_661,
        total_conformations: 569_708,
        total_residues: 202_968_349,
        total_bytes: 173 * 1024 * 1024,
        bits_per_residue: 6.82,
        sections,
        provenance: DatasetProvenance::from_preset(ProvenancePreset::UniProtSwissProt, "2025_03"),
        structure_provenance: Some(DatasetProvenance::from_preset(
            ProvenancePreset::UnifiedStructures3d,
            "v4",
        )),
        companion_taxonomy_provenance: Some(DatasetProvenance::from_preset(
            ProvenancePreset::NcbiTaxonomy,
            "2026_01",
        )),
        structure_sources,
        column_distributions: {
            let mut stats = pvault_core::column_stats::VaultColumnStats::empty();
            let full = pvault_core::column_stats::ColumnCdf256::from_histogram(&[16u16; 256]);
            stats.seq_len_cdf = full;
            stats.biophys_cdf = [full; pvault_core::types::BiophysicsColumnId::COUNT];
            let summaries = stats.to_distribution_summaries();
            assert!(
                summaries.len() >= 14,
                "expected a fully populated sparkline payload"
            );
            summaries
        },
    };
    let default_compact = super::formatting::compact_vault_overview_for_mcp(
        dto.clone(),
        OverviewProjectionMask::default(),
    )
    .expect("default compact overview");
    assert_eq!(default_compact["entity_kind"], "full_length_protein");
    let mask = OverviewProjectionMask::from_slice(&[
        OverviewIncludeField::Sections,
        OverviewIncludeField::Provenance,
    ]);
    let compacted =
        super::formatting::compact_vault_overview_for_mcp(dto, mask).expect("compact overview");
    assert_eq!(compacted["entity_kind"], "full_length_protein");
    assert!(
        compacted.get("column_distributions").is_none(),
        "UI-only column_distributions must never be emitted over MCP (INV-5.1)"
    );
    let serialized = serde_json::to_string(&compacted).expect("serialize");
    assert!(
        serialized.len() * 2 + 256 < MAX_MCP_RESPONSE_BYTES,
        "compacted overview serialized length ({}) must leave room for MCP JSON-RPC envelope under {MAX_MCP_RESPONSE_BYTES} B",
        serialized.len()
    );
    let arr = compacted["structure_sources"]
        .as_array()
        .expect("sources array");
    assert_eq!(arr.len(), 8);
    for item in arr {
        assert!(item.get("source_id").is_some());
        assert!(item.get("chain_count").is_some());
        assert!(item.get("attribution_text").is_none());
        assert!(item.get("source_url").is_none());
        assert!(item.get("source_name").is_none());
    }
}

#[test]
fn test_filter_projection_mask_to_record_projection_invariants() {
    use crate::protocol::{FilterIncludeField, FilterProjectionMask};
    use pvault_query::dsl::{
        FilterBiophysicsMode, FilterDescriptionPolicy, FilterRecordProjection, FilterSortOrder,
    };

    let acc_only = FilterProjectionMask::from_slice(&[]);
    assert_eq!(
        acc_only.to_record_projection(FilterSortOrder::SeqIdAsc),
        FilterRecordProjection::HOT_INDEX_ONLY
    );

    let acc_and_biophys = FilterProjectionMask::from_slice(&[FilterIncludeField::Biophysics]);
    assert_eq!(
        acc_and_biophys.to_record_projection(FilterSortOrder::SeqIdAsc),
        FilterRecordProjection::HOT_INDEX_ONLY
    );
    assert_eq!(
        acc_and_biophys.to_record_projection(FilterSortOrder::GravyDesc),
        FilterRecordProjection::new(
            FilterDescriptionPolicy::SkipDescription,
            FilterBiophysicsMode::ExactResidueDecode,
        )
    );

    let with_desc = FilterProjectionMask::from_slice(&[
        FilterIncludeField::Description,
        FilterIncludeField::Biophysics,
    ]);
    assert_eq!(
        with_desc.to_record_projection(FilterSortOrder::SeqLenDesc),
        FilterRecordProjection::new(
            FilterDescriptionPolicy::IncludeDescription,
            FilterBiophysicsMode::SoaQuantizedFast,
        )
    );
}

fn build_rm43_mcp_test_server() -> anyhow::Result<(
    tempfile::TempDir,
    crate::McpServer<pvault_storage::backend::LocalMmapStorage>,
)> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;

    let mut sto = String::from(
        "# STOCKHOLM 1.0\n#=GF ID McpBatchDms\n#=GF AC PF90045.1\nM00 ACDEFGHIKLMNPQRSTVWY\n",
    );
    for i in 1..6 {
        let _ = writeln!(sto, "M{i:02} ACDEFGHIKLMNPQRSTVWY");
    }
    for i in 6..20 {
        let _ = writeln!(sto, "M{i:02} VLDEFGHIKLMNPQRSTVWY");
    }
    sto.push_str("//\n");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("mcp_rm43.pvault");
    writer.finish(&vault_path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    Ok((tmp, crate::McpServer::new(reader)))
}

#[test]
fn test_rm43_evaluate_construct_batch_and_dms_mcp_inv_5_1_frame_budget() -> anyhow::Result<()> {
    use crate::compaction::fit_tool_call_response;
    use serde_json::json;

    let (tmp, mcp) = build_rm43_mcp_test_server()?;
    let export_file = tmp.path().join("full_landscape.json");
    let batch_128: Vec<String> = (0..128)
        .map(|i| {
            if i == 0 {
                format!("cand_{i:03}:VLDEFGHIKLMNPQRSTVWY")
            } else {
                format!("cand_{i:03}:ACDEFGHIKLMNPQRSTVWY")
            }
        })
        .collect();

    let uuid_id = json!("550e8400-e29b-41d4-a716-446655440000");
    let args = json!({
        "cluster_id": 0,
        "construct_seq": "MWDEFGHIKLMNPQRSTVWY",
        "construct_seqs": batch_128,
        "scan_mutagenesis_span": [1, 20],
        "include_epistasis": true,
        "include_rescue": true,
        "top_k": 4,
        "output_path": export_file.to_string_lossy(),
    });

    let payload = mcp.tool_evaluate_construct_for_id(&args, &uuid_id)?;
    assert_eq!(payload["batch_evaluated_count"].as_u64(), Some(128));
    assert!(payload["batch_leaderboard"].as_array().is_some());
    assert_eq!(
        payload["chains"][0]["construct_rescue"]["n_degron_audit"]["first_residue"].as_str(),
        Some("M")
    );
    assert_eq!(
        payload["chains"][0]["construct_rescue"]["n_degron_audit"]["penultimate_residue"].as_str(),
        Some("W")
    );
    assert!(payload["dms_window"]["top_single_mutants"].is_array());
    assert!(payload["dms_window"]["top_double_mutants"].is_array());
    assert!(payload["exported_path"].as_str().is_some());
    assert!(payload["exported_bytes"].as_u64().unwrap_or(0) > 0);
    assert!(export_file.exists());

    let exported_val: serde_json::Value = serde_json::from_slice(&std::fs::read(&export_file)?)?;
    assert_eq!(
        exported_val["batch_leaderboard"].as_array().map(Vec::len),
        Some(128)
    );
    assert_eq!(
        exported_val["dms_window"]["top_single_mutants"]
            .as_array()
            .map(Vec::len),
        Some(20 * 19),
    );
    assert!(
        exported_val["chains"][0]["epistasis"]["top_couplings"]
            .as_array()
            .is_some_and(|arr| arr.len() <= 4),
        "top_k=4 must remain decoupled from full DMS export"
    );

    let rpc_frame = fit_tool_call_response(uuid_id, payload)?;
    assert!(rpc_frame.len() < MAX_MCP_RESPONSE_BYTES);
    let rpc_parsed: serde_json::Value = serde_json::from_str(&rpc_frame)?;
    assert!(
        rpc_parsed["result"]["structuredContent"]["truncated"]
            .as_bool()
            .is_none(),
        "must never fall through to Stage C sentinel"
    );
    let inner_text = rpc_parsed["result"]["content"][0]["text"]
        .as_str()
        .expect("inner content text");
    let inner_json: serde_json::Value = serde_json::from_str(inner_text)?;
    assert!(
        !inner_json["batch_leaderboard"]
            .as_array()
            .expect("batch_leaderboard array")
            .is_empty()
    );
    assert!(
        !inner_json["dms_window"]["top_single_mutants"]
            .as_array()
            .expect("top_single_mutants array")
            .is_empty()
    );
    Ok(())
}

#[test]
fn test_wave2_mcp_evaluate_construct_tm_offending_span_and_intent_parity() -> anyhow::Result<()> {
    use crate::McpServer;
    use crate::compaction::fit_tool_call_response;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::json;
    use std::fmt::Write as _;
    use std::io::Cursor;

    // SP (1..=29) + folded soluble domain (30..=144) + TM helix + cytosolic tail
    let wt_seq = concat!(
        "MRMSVGLSLLLPLSGRTFLLLLSVVMAQS",
        "HWPSEPSEAVRDWENQLEASMHSVLSDLHEAVPTVVGIPDGTAVVGRSFRVTIPTDLIASSGD",
        "IIKVSAAGKEALPSWLHWDSQSHTLEGLPLDTDKGVHYISVSATRLGANGS",
        "VIPAVVVAAILLIAGIIAMICYR",
        "KKRKGKLTLE"
    );
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID McpWave2\n#=GF AC PF90046.1\nM00 {wt_seq}\n");
    for i in 1..8 {
        let _ = writeln!(sto, "M{i:02} {wt_seq}");
    }
    sto.push_str("//\n");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("mcp_wave2.pvault");
    writer.finish(&vault_path)?;

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let mcp = McpServer::new(reader);

    for intent in ["cytosolic", "secreted", "membrane"] {
        let payload = mcp.tool_evaluate_construct(&json!({
            "cluster_id": 0,
            "construct_seq": wt_seq,
            "intent": intent,
            "include_rescue": true,
        }))?;
        if intent == "cytosolic" || intent == "secreted" {
            let expected_tm_code = if intent == "cytosolic" {
                "TM_IN_CYTOSOLIC"
            } else {
                "TM_ANCHOR_IN_SECRETED"
            };
            let diags = payload["diagnostics"]
                .as_array()
                .expect("diagnostics array");
            let tm_diag = diags
                .iter()
                .find(|d| d["code"].as_str() == Some(expected_tm_code))
                .expect("expected canonical TM diagnostic code");
            let span = &tm_diag["span"];
            let s0 = span["start"].as_u64().expect("start");
            let s1 = span["end"].as_u64().expect("end");
            assert!(
                s0 >= 130 && s1 <= 170 && s0 <= s1,
                "TM_HELIX_SOLUBLE_MISMATCH span must identify offending TM helix, got {span}"
            );
            let rec_span = &payload["chains"][0]["soluble_core_crop"]["recommended_span"];
            let crop_end = rec_span["end"].as_u64().expect("recommended_span.end");
            assert!(
                s0 > crop_end,
                "TM offending span [{s0}, {s1}] must lie downstream of retained soluble core end {crop_end}"
            );
            assert_eq!(
                tm_diag["action_payload"].as_str(),
                Some(
                    format!(
                        "{}:{crop_end}",
                        rec_span["start"].as_u64().expect("recommended_span.start")
                    )
                    .as_str()
                )
            );
        }
        if intent == "secreted" || intent == "membrane" {
            let out_path = tmp.path().join(format!("wave2_{intent}.json"));
            let stage_a = mcp.tool_evaluate_construct(&json!({
                "cluster_id": 0,
                "construct_seq": wt_seq,
                "intent": intent,
                "output_path": out_path.to_string_lossy(),
            }))?;
            let exported: serde_json::Value = serde_json::from_slice(&std::fs::read(&out_path)?)?;
            assert_eq!(
                exported["chains"][0]["cleavage_profile"]["mature_span"]["start"].as_u64(),
                Some(30)
            );
            let stage_a_frame = fit_tool_call_response(json!(2), stage_a)?;
            assert!(stage_a_frame.len() < MAX_MCP_RESPONSE_BYTES);
        }
        let rpc_frame = fit_tool_call_response(json!(1), payload)?;
        assert!(rpc_frame.len() < MAX_MCP_RESPONSE_BYTES);
    }
    Ok(())
}

fn build_two_family_mcp_test_server() -> anyhow::Result<(
    tempfile::TempDir,
    crate::McpServer<pvault_storage::backend::LocalMmapStorage>,
)> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;

    let mut sto = String::from(
        "# STOCKHOLM 1.0\n#=GF ID FamA\n#=GF AC PF91001.1\nA00 MKVLWALLVTFLAGACDEFGHIKL\n",
    );
    for i in 1..10 {
        let _ = writeln!(sto, "A{i:02} MKVLWALLVTFLAGACDEFGHIKM");
    }
    sto.push_str(
        "//\n# STOCKHOLM 1.0\n#=GF ID FamB\n#=GF AC PF91002.1\nB00 RRRKKKEEEQQQNNNDDDAAAVVV\n",
    );
    for i in 1..10 {
        let _ = writeln!(sto, "B{i:02} RRRKKKEEEQQQNNNDDDAAAVVL");
    }
    sto.push_str("//\n");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("mcp_multimer8.pvault");
    writer.finish(&vault_path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    Ok((tmp, crate::McpServer::new(reader)))
}

#[test]
fn test_evaluate_construct_eight_chain_multimer_inv_5_1() -> anyhow::Result<()> {
    use crate::protocol::JsonRpcRequest;
    use serde_json::json;
    use std::fmt::Write as _;

    let (tmp, mut mcp) = build_two_family_mcp_test_server()?;
    let mut fasta_8 = String::new();
    for idx in 0..8 {
        let seq = if idx % 2 == 0 {
            "MKVLWALLVTFLAGACDEFGHIKL"
        } else {
            "WWWWYYYYWWWWYYYYWWWWYYYY"
        };
        let _ = writeln!(fasta_8, ">subunit_{idx}_heteromer_chain\n{seq}");
    }
    let multimer_out = tmp.path().join("multimer_8chain_full.json");
    let multimer_rpc = mcp.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!("888e8400-e29b-41d4-a716-446655449999"),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": {
                "fasta_query": fasta_8,
                "pairing_strategy": "operon",
                "include_rescue": true,
                "include_epistasis": true,
                "output_path": multimer_out.to_string_lossy(),
            }
        }),
    })?;
    assert!(
        multimer_rpc.len() < MAX_MCP_RESPONSE_BYTES,
        "8-chain multimer JSON-RPC frame ({}) must be strictly < {MAX_MCP_RESPONSE_BYTES}",
        multimer_rpc.len()
    );
    let rpc_val: serde_json::Value = serde_json::from_str(&multimer_rpc)?;
    assert!(
        rpc_val["result"]["structuredContent"]["truncated"]
            .as_bool()
            .is_none(),
        "8-chain multimer must never fall through to Stage C truncated sentinel"
    );
    let inline_json: serde_json::Value = serde_json::from_str(
        rpc_val["result"]["content"][0]["text"]
            .as_str()
            .expect("content[0].text"),
    )?;
    assert_eq!(
        inline_json["chains"].as_array().map(Vec::len),
        Some(8),
        "Under 16 KiB INV-5.1 ceiling, 8-chain multimer with rescue+epistasis retains all 8 chains + scalar buffer fields in Stage 2 without Stage 4 chain truncation"
    );
    assert!(inline_json["chains"][0]["buffer_audit"]["charge_epps_ph85"].is_number());
    let full_disk: serde_json::Value = serde_json::from_slice(&std::fs::read(&multimer_out)?)?;
    assert_eq!(full_disk["chains"].as_array().map(Vec::len), Some(8));
    assert_eq!(
        full_disk["chains"][0]["buffer_audit"]["charge_curve_ph55_95"]
            .as_array()
            .map(Vec::len),
        Some(17)
    );

    // Default 6-chain multimer pre-flight retains all 6 chains + full 17-point titration curves in Stage 0/1!
    let mut fasta_6 = String::new();
    for idx in 0..6 {
        let _ = writeln!(fasta_6, ">subunit_{idx}\nMKVLWALLVTFLAGACDEFGHIKL");
    }
    let inline_6 = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({ "fasta_query": fasta_6 }),
    )?;
    assert_eq!(inline_6["chains"].as_array().map(Vec::len), Some(6));
    assert_eq!(
        inline_6["chains"][0]["buffer_audit"]["charge_curve_ph55_95"]
            .as_array()
            .map(Vec::len),
        Some(17)
    );
    Ok(())
}

#[test]
fn test_evaluate_construct_de_novo_and_where_handle_parity() -> anyhow::Result<()> {
    use serde_json::json;

    let (_tmp, mut mcp) = build_two_family_mcp_test_server()?;
    let denovo_val = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({ "construct_seq": "WWWWYYYYWWWWYYYYWWWWYYYY" }),
    )?;
    assert!(denovo_val.get("cluster_id").is_none());
    assert_eq!(denovo_val["chains"].as_array().map(Vec::len), Some(1));
    assert!(
        denovo_val["diagnostics"]
            .as_array()
            .expect("diagnostics")
            .iter()
            .any(|d| d["code"].as_str() == Some("CLADE_CONSERVATION_SKIPPED"))
    );

    let h_fam_a = mcp.call_tool(
        "pvault_filter_metadata",
        &json!({ "where": "family = 'PF91001'" }),
    )?;
    let hid_a = h_fam_a["handle_id"].as_str().expect("handle_id");
    let ep_val = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "where": format!("@{hid_a}"),
            "include_epistasis": true,
            "max_active_cols": 4,
        }),
    )?;
    assert_eq!(ep_val["cluster_id"].as_u64(), Some(0));
    assert!(
        ep_val["chains"][0]["epistasis"]["active_columns"]
            .as_u64()
            .is_some_and(|c| c <= 4)
    );

    let h_all = mcp.call_tool("pvault_filter_metadata", &json!({}))?;
    let hid_all = h_all["handle_id"].as_str().expect("handle_id all");
    let multi_err = mcp
        .call_tool(
            "pvault_evaluate_construct",
            &json!({
                "where": format!("@{hid_all}"),
                "include_epistasis": true,
            }),
        )
        .expect_err("multi-cluster WHERE without cluster_id must fail closed");
    assert!(multi_err.to_string().contains("multiple clusters"));

    let bad_err = mcp
        .call_tool(
            "pvault_evaluate_construct",
            &json!({ "cluster_id": 0, "construct_seq": "12345---" }),
        )
        .expect_err("invalid non-AA construct_seq must fail closed");
    assert!(bad_err.to_string().contains("canonical amino acid"));

    // Step 1 C-terminal TEV + His6 wire contract and < 4096 B ceiling
    let ctev_seq =
        "GSHWPKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKGGSENLYFQGHHHHHH";
    let ctev_val = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({ "construct_seq": ctev_seq }),
    )?;
    let cp = &ctev_val["chains"][0]["cleavage_profile"];
    assert_eq!(cp["c_cleavage_pos"].as_u64(), Some(73));
    assert_eq!(cp["mature_span"]["end"].as_u64(), Some(73));
    assert_eq!(cp["target_core_span"]["start"].as_u64(), Some(1));
    assert_eq!(cp["target_core_span"]["end"].as_u64(), Some(64));
    let ctev_frame = crate::compaction::fit_tool_call_response(json!(99), ctev_val)?;
    assert!(ctev_frame.len() < MAX_MCP_RESPONSE_BYTES);

    // Step 1/6 MCP explain=true < 4096 B ceiling even for huge OR queries
    let huge_or = (1..=40)
        .map(|i| format!("(tax_id = {i} AND len >= 10)"))
        .collect::<Vec<_>>()
        .join(" OR ");
    let explain_val = mcp.call_tool(
        "pvault_filter_metadata",
        &json!({ "where": huge_or, "explain": true }),
    )?;
    assert!(explain_val.get("top_level_strategy").is_some());
    let explain_frame = crate::compaction::fit_tool_call_response(json!(100), explain_val)?;
    assert!(
        explain_frame.len() < MAX_MCP_RESPONSE_BYTES,
        "explain response {} bytes exceeded {}",
        explain_frame.len(),
        MAX_MCP_RESPONSE_BYTES
    );

    Ok(())
}
