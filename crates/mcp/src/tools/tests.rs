//! Unit tests for MCP tools, `INV-5.1` response compaction, and schema completeness.

use crate::protocol::{OverviewIncludeField, OverviewProjectionMask, list_tools_payload};
use crate::{MAX_MCP_RESPONSE_BYTES, MAX_MCP_TOOLS_LIST_BYTES};
use std::collections::BTreeSet;

const EXPECTED_TOOL_SCHEMAS: &[(&str, &[&str])] = &[
    ("pvault_vault_overview", &["vault"]),
    (
        "pvault_lookup_accession",
        &["vault", "query", "mode", "limit", "output_path"],
    ),
    ("pvault_query", &["query", "histograms", "output_path"]),
    (
        "pvault_search_homologs",
        &[
            "vault",
            "query",
            "mode",
            "where",
            "min_pct_id",
            "min_cov",
            "limit",
            "output_path",
        ],
    ),
    (
        "pvault_inspect_cluster",
        &[
            "vault",
            "target",
            "where",
            "slice_subclade",
            "node_id",
            "max_leaves",
            "sdp_rules",
            "contrast_with",
            "outgroup",
            "scan_convergence",
            "output_path",
        ],
    ),
    (
        "pvault_measure_3d_geometry",
        &[
            "vault",
            "accession",
            "residue_pairs",
            "constellation",
            "partner",
        ],
    ),
    (
        "pvault_materialize_msa",
        &[
            "vault",
            "target",
            "mode",
            "max_sequences",
            "max_id",
            "min_query_pct_id",
            "min_query_cov",
            "where",
            "output_path",
        ],
    ),
    (
        "pvault_evaluate_construct",
        &[
            "vault",
            "cluster",
            "parent",
            "sequence",
            "mutations",
            "construct_seqs",
            "scan_mutagenesis_span",
            "intent",
            "host",
            "include_epistasis",
            "emit_dna",
            "translate_dna",
            "observed_mass_da",
            "digest_protease",
            "output_path",
        ],
    ),
    (
        "pvault_optimize_construct",
        &[
            "target",
            "budget",
            "top_k",
            "lock_sites",
            "intent",
            "enforce_developability_constraints",
            "vault",
        ],
    ),
];

#[test]
fn test_tools_list_schema_completeness_and_frame_budget() {
    const HIGH_SIGNAL_REQUIRED_DESCS: &[&str] = &[
        "parent",
        "sequence",
        "mutations",
        "include_epistasis",
        "constellation",
        "sdp_rules",
        "where",
        "scan_mutagenesis_span",
    ];

    let payload = list_tools_payload();
    let serialized_len = serde_json::to_string(&payload).map_or(0, |s| s.len());
    assert!(
        serialized_len > 0
            && serialized_len < crate::protocol::MAX_LEAN_STDIO_TOOLS_LIST_BYTES
            && serialized_len < MAX_MCP_TOOLS_LIST_BYTES,
        "stdio tools/list serialized length ({serialized_len}) must fit inside < {} B lean budget",
        crate::protocol::MAX_LEAN_STDIO_TOOLS_LIST_BYTES
    );

    let Some(tools) = payload["tools"].as_array() else {
        panic!("tools array missing");
    };
    assert_eq!(tools.len(), 9);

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
        if *tool_name != "pvault_query" {
            assert!(
                props.contains_key("vault"),
                "Tool {tool_name} must expose 'vault' in inputSchema.properties"
            );
        }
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
                    .is_some_and(|a| !a.is_empty())
                || prop_schema["anyOf"]
                    .as_array()
                    .is_some_and(|a| !a.is_empty());
            assert!(
                has_type_or_union,
                "Property {tool_name}.{prop_name} must declare a non-empty JSON Schema 'type', 'oneOf', or 'anyOf'"
            );
            if let Some(desc_val) = prop_schema.get("description") {
                let desc = desc_val.as_str().unwrap_or("");
                assert!(
                    !desc.is_empty(),
                    "Property {tool_name}.{prop_name} description, when present, must be non-empty"
                );
                let norm_desc = desc.trim_end_matches('.').to_ascii_lowercase();
                let norm_name = prop_name.replace('_', " ").to_ascii_lowercase();
                assert!(
                    norm_desc != norm_name && norm_desc != prop_name.to_ascii_lowercase(),
                    "Property {tool_name}.{prop_name} must omit zero-signal 1-word echo description '{desc}'"
                );
            }
            if HIGH_SIGNAL_REQUIRED_DESCS.contains(&prop_name.as_str()) {
                let desc = prop_schema["description"].as_str().unwrap_or("");
                assert!(
                    desc.len() >= 18,
                    "Tricky parameter {tool_name}.{prop_name} must carry a high-signal description (>=18 chars), got '{desc}'"
                );
            }
        }
    }
}

fn sample_loaded_vep_status() -> pvault_query::service::VepRuntimeStatus {
    use pvault_query::service::{
        CANONICAL_VEP_MODEL_FILENAME, VepModelDescriptor, VepRuntimeStatus,
    };
    VepRuntimeStatus::Loaded(VepModelDescriptor {
        filename: CANONICAL_VEP_MODEL_FILENAME.to_owned(),
        file_bytes: 15_412_160,
        format: "PVVEP08".to_owned(),
        version: 8,
        num_members_3d: 1,
        num_members_evo: 1,
        has_struct3d: true,
        has_evo: true,
        default_indel_mode: "unified_mdi".to_owned(),
        flags: 0x7,
    })
}

fn sample_loaded_topo_status() -> pvault_query::service::TopoRuntimeStatus {
    use pvault_query::service::{
        CANONICAL_TOPO_MODEL_FILENAME, TopoModelDescriptor, TopoRuntimeStatus,
    };
    TopoRuntimeStatus::Loaded(TopoModelDescriptor {
        filename: CANONICAL_TOPO_MODEL_FILENAME.to_owned(),
        file_bytes: 8_870_016,
        format: "PVTOPO01".to_owned(),
        version: 1,
        arch: "A1".to_owned(),
        input_dim: 59,
        channels: 128,
        num_members: 5,
        num_states: 13,
    })
}

fn sample_vault_overview_dto() -> pvault_query::service::VaultOverviewDto {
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
    let mut stats = pvault_core::column_stats::VaultColumnStats::empty();
    let full = pvault_core::column_stats::ColumnCdf256::from_histogram(&[16u16; 256]);
    stats.seq_len_cdf = full;
    stats.biophys_cdf = [full; pvault_core::types::BiophysicsColumnId::COUNT];
    let column_distributions = stats.to_distribution_summaries();
    assert!(
        column_distributions.len() >= 14,
        "expected a fully populated sparkline payload"
    );
    VaultOverviewDto {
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
        column_distributions,
        vep: Some(sample_loaded_vep_status()),
        topo: Some(sample_loaded_topo_status()),
    }
}

#[test]
fn test_compact_vault_overview_with_all_structure_sources_respects_inv_5_1() {
    use pvault_core::types::StructureSource;

    let dto = sample_vault_overview_dto();
    let default_compact = super::formatting::compact_vault_overview_for_mcp(
        dto.clone(),
        OverviewProjectionMask::default(),
    )
    .expect("default compact overview");
    assert_eq!(default_compact["entity_kind"], "full_length_protein");
    assert_eq!(default_compact["vep"]["status"], "loaded");
    assert_eq!(default_compact["vep"]["format"], "PVVEP08");
    assert_eq!(default_compact["topo"]["status"], "loaded");
    assert_eq!(default_compact["topo"]["format"], "PVTOPO01");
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
    assert_eq!(arr.len(), StructureSource::ALL.len());
    assert_eq!(arr.len(), 7);
    for item in arr {
        assert!(item.get("source_id").is_some());
        assert!(item.get("chain_count").is_some());
        assert!(item.get("attribution_text").is_none());
        assert!(item.get("source_url").is_none());
        assert!(item.get("source_name").is_none());
    }
}

#[test]
fn test_query_statement_projection_skip_description_and_exact_precision_invariants() {
    use pvault_query::dsl::{
        FilterBiophysicsMode, FilterDescriptionPolicy, FilterFloatPrecision,
        FilterRecordProjection, QueryStatement,
    };

    let hot_stmt = QueryStatement::parse("FROM default SELECT accession, len, gravy").unwrap();
    assert_eq!(hot_stmt.projection, FilterRecordProjection::HOT_INDEX_ONLY);

    let desc_stmt = QueryStatement::parse(
        "FROM default WHERE len >= 10 PRECISION EXACT SELECT accession, description, gravy",
    )
    .unwrap();
    assert_eq!(desc_stmt.float_precision, Some(FilterFloatPrecision::Exact));
    assert_eq!(
        desc_stmt.projection,
        FilterRecordProjection::new(
            FilterDescriptionPolicy::IncludeDescription,
            FilterBiophysicsMode::SoaQuantizedFast,
        )
    );

    let cluster_hot = QueryStatement::parse(
        "FROM default GROUP BY cluster SELECT cluster_id, centroid_accession",
    )
    .unwrap();
    assert_eq!(
        cluster_hot.projection.description,
        FilterDescriptionPolicy::SkipDescription
    );
    let cluster_desc = QueryStatement::parse(
        "FROM default GROUP BY cluster SELECT cluster_id, centroid_description",
    )
    .unwrap();
    assert_eq!(
        cluster_desc.projection.description,
        FilterDescriptionPolicy::IncludeDescription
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

    const TAIL_ALPHA: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";
    let base_tail = "ACDEFGHIKLMNPQRSTVWY";
    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID McpBatchDms\n#=GF AC PF90045.1\nM00 ACDEFGHIKLMNPQRSTVWY{base_tail}\n"
    );
    // Keep columns 1..=20 identical (cols 1..=2 mutable, cols 3..=20 conserved) while diversifying
    // tail columns 21..=40 so Ekeberg Neff >= 6.0 (`INV-W1-CONSERVATION-NEFF-6`).
    for i in 1..20usize {
        let prefix = if i < 6 {
            "ACDEFGHIKLMNPQRSTVWY"
        } else {
            "VLDEFGHIKLMNPQRSTVWY"
        };
        let tail: String = (0..20usize)
            .map(|k| TAIL_ALPHA[(i * 3 + k * 7) % TAIL_ALPHA.len()] as char)
            .collect();
        let _ = writeln!(sto, "M{i:02} {prefix}{tail}");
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
    use crate::compaction::wrap_lossless_tool_call_response;
    use serde_json::json;

    let (tmp, mut mcp) = build_rm43_mcp_test_server()?;
    let export_file = tmp.path().join("full_landscape.json");
    let base_tail = "ACDEFGHIKLMNPQRSTVWY";
    let batch_128: Vec<String> = (0..128)
        .map(|i| {
            if i == 0 {
                format!("cand_{i:03}:VLDEFGHIKLMNPQRSTVWY{base_tail}")
            } else {
                format!("cand_{i:03}:ACDEFGHIKLMNPQRSTVWY{base_tail}")
            }
        })
        .collect();

    let uuid_id = json!("550e8400-e29b-41d4-a716-446655440000");
    let args = json!({
        "cluster": 0,
        "sequence": format!("MWDEFGHIKLMNPQRSTVWY{base_tail}"),
        "host": "mammalian",
        "construct_seqs": batch_128,
        "scan_mutagenesis_span": [1, 20],
        "include_epistasis": true,
        "output_path": export_file.to_string_lossy(),
    });

    let payload = mcp.tool_evaluate_construct_for_id(&args, &uuid_id)?;
    // 128-candidate batch + 380-entry DMS window exceeds 24 KiB -> lossless < 8 KiB Executive Summary + report_path + @a_xxxx handle!
    assert_eq!(
        payload["summary_reason"].as_str(),
        Some("payload_exceeded_budget")
    );
    assert!(payload["report_path"].as_str().is_some());
    assert!(payload["report_bytes"].as_u64().unwrap_or(0) > 24_576);
    assert!(
        payload["report_handle"]
            .as_str()
            .is_some_and(|h| h.starts_with("a_"))
    );
    assert!(export_file.exists());

    let exported_val: serde_json::Value = serde_json::from_slice(&std::fs::read(&export_file)?)?;
    assert_eq!(
        exported_val["batch_leaderboard"].as_array().map(Vec::len),
        Some(128)
    );
    let dms = &exported_val["dms_window"];
    assert_eq!(dms["mutable_columns_count"].as_u64(), Some(2));
    assert_eq!(dms["evaluated_single_mutants"].as_u64(), Some(38));
    let dms_singles = dms["top_single_mutants"].as_array().expect("dms singles");
    assert!(dms_singles.len() <= 6);
    assert!(
        dms_singles
            .iter()
            .all(|e| e["composite_score"].as_f64().is_some_and(|v| v > 0.0))
    );
    assert!(
        exported_val["chains"][0].get("construct_rescue").is_none(),
        "retired construct_rescue must be absent on wire"
    );
    assert!(
        exported_val["chains"][0]["cleavage_profile"]
            .get("mature_n_degron")
            .is_none(),
        "retired mature_n_degron must be absent on wire"
    );
    assert!(
        exported_val["chains"][0]["epistasis"]["top_couplings"]
            .as_array()
            .is_some_and(|arr| arr.len() <= 16),
        "MCP locked top_k=16 must remain decoupled from full DMS export"
    );

    let rpc_frame =
        wrap_lossless_tool_call_response(uuid_id, payload, crate::MAX_MCP_AUDIT_SUMMARY_BYTES)?
            .expect("Executive Summary must fit <= MAX_MCP_AUDIT_SUMMARY_BYTES");
    assert!(
        rpc_frame.len() <= crate::MAX_MCP_AUDIT_SUMMARY_BYTES,
        "Executive Summary frame ({} B) must stay <= {} B",
        rpc_frame.len(),
        crate::MAX_MCP_AUDIT_SUMMARY_BYTES
    );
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
    assert_eq!(
        inner_json["summary_reason"].as_str(),
        Some("payload_exceeded_budget")
    );
    assert_eq!(inner_json["chain_count"].as_u64(), Some(1));
    Ok(())
}

fn read_mcp_resource_json_doc<S: pvault_storage::backend::VaultStorage>(
    mcp: &mut crate::McpServer<S>,
    uri: &str,
) -> anyhow::Result<serde_json::Value> {
    let rpc: serde_json::Value =
        serde_json::from_str(&mcp.handle_jsonrpc(crate::JsonRpcRequest {
            jsonrpc: "2.0".to_owned(),
            id: serde_json::json!(9001),
            method: "resources/read".to_owned(),
            params: serde_json::json!({ "uri": uri }),
        })?)?;
    Ok(serde_json::from_str(
        rpc["result"]["contents"][0]["text"]
            .as_str()
            .expect("resource text"),
    )?)
}

fn assert_wave2_tm_span_and_crop<S: pvault_storage::backend::VaultStorage>(
    mcp: &mut crate::McpServer<S>,
    payload: &serde_json::Value,
    intent: &str,
) -> anyhow::Result<()> {
    let expected_tm_code = if intent == "cytosolic" {
        "TM_IN_CYTOSOLIC"
    } else {
        "TM_ANCHOR_IN_SECRETED"
    };
    let conflicts_val = if let Some(handle) = payload["report_handle"].as_str() {
        let fnd = read_mcp_resource_json_doc(mcp, &format!("pvault://audit/@{handle}/findings"))?;
        fnd["conflicts"].clone()
    } else {
        payload["conflicts"].clone()
    };
    let conflicts = conflicts_val.as_array().expect("conflicts array");
    let tm_diag = conflicts
        .iter()
        .find(|d| d["code"].as_str() == Some(expected_tm_code))
        .expect("expected canonical TM conflict code");
    let spans = tm_diag["spans"].as_array().expect("spans array");
    assert!(!spans.is_empty(), "expected non-empty TM spans: {tm_diag}");
    let (s0, s1) = (
        spans[0]["start"].as_u64().expect("start"),
        spans[0]["end"].as_u64().expect("end"),
    );
    assert!(s0 >= 130 && s1 <= 170 && s0 <= s1, "bad TM span: {tm_diag}");
    Ok(())
}

#[test]
fn test_wave2_mcp_evaluate_construct_tm_offending_span_and_intent_parity() -> anyhow::Result<()> {
    use crate::{McpServer, compaction::wrap_lossless_tool_call_response};
    use pvault_core::types::TopologyMode;
    use pvault_storage::{backend::LocalMmapStorage, reader::VaultReader, writer::VaultWriter};
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::json;
    use std::{fmt::Write as _, io::Cursor};

    // SP (1..=29) + folded soluble domain (30..=144) + TM helix + cytosolic tail
    let wt_seq = concat!(
        "MRMSVGLSLLLPLSGRTFLLLLSVVMAQS",
        "HWPSEPSEAVRDWENQLEASMHSVLSDLHEAVPTVVGIPDGTAVVGRSFRVTIPTDLIASSGD",
        "IIKVSAAGKEALPSWLHWDSQSHTLEGLPLDTDKGVHYISVSATRLGANGS",
        "VIPAVVVAAILLIAGIIAMICYRKKRKGKLTLE"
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
    let mut mcp = McpServer::new(reader);

    for intent in ["cytosolic", "secreted", "membrane"] {
        let payload = mcp.tool_evaluate_construct(&json!({
            "cluster": 0,
            "sequence": wt_seq,
            "intent": intent,
        }))?;
        if intent == "cytosolic" || intent == "secreted" {
            assert_wave2_tm_span_and_crop(&mut mcp, &payload, intent)?;
        }
        if intent == "secreted" || intent == "membrane" {
            let out_path = tmp.path().join(format!("wave2_{intent}.json"));
            let stage_a = mcp.tool_evaluate_construct(&json!({
                "cluster": 0, "sequence": wt_seq, "intent": intent,
                "output_path": out_path.to_string_lossy(),
            }))?;
            let exported: serde_json::Value = serde_json::from_slice(&std::fs::read(&out_path)?)?;
            assert_eq!(
                exported["chains"][0]["cleavage_profile"]["mature_span"]["start"].as_u64(),
                Some(28)
            );
            let f = wrap_lossless_tool_call_response(
                json!(2),
                stage_a,
                crate::MAX_MCP_CONSTRUCT_AUDIT_BYTES,
            )?
            .expect("fits <= 24 KiB");
            assert!(f.len() <= crate::MAX_MCP_CONSTRUCT_AUDIT_BYTES);
        }
        let f = wrap_lossless_tool_call_response(
            json!(1),
            payload,
            crate::MAX_MCP_CONSTRUCT_AUDIT_BYTES,
        )?
        .expect("fits <= 24 KiB");
        assert!(f.len() <= crate::MAX_MCP_CONSTRUCT_AUDIT_BYTES);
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
                "sequence": fasta_8,
                "include_epistasis": true,
                "output_path": multimer_out.to_string_lossy(),
            }
        }),
    })?;
    assert!(
        multimer_rpc.len() <= crate::MAX_MCP_CONSTRUCT_AUDIT_BYTES,
        "8-chain multimer JSON-RPC frame ({}) must be <= {}",
        multimer_rpc.len(),
        crate::MAX_MCP_CONSTRUCT_AUDIT_BYTES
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
    // Homomer duplicate compression keeps all 8 chains intact (6 duplicate stubs + 2 canonical)
    // comfortably under the 24 KiB untouched cutoff!
    assert_eq!(inline_json["chains"].as_array().map(Vec::len), Some(8));
    assert_eq!(
        inline_json["chains"][2]["identical_to_chain_id"].as_u64(),
        Some(1)
    );
    assert_eq!(
        inline_json["chains"][3]["identical_to_chain_id"].as_u64(),
        Some(2)
    );
    let full_disk: serde_json::Value = serde_json::from_slice(&std::fs::read(&multimer_out)?)?;
    assert_eq!(full_disk["chains"].as_array().map(Vec::len), Some(8));
    assert!(full_disk["chains"][0]["buffer_audit"]["charge_epps_ph85"].is_number());
    if let Some(handle) = inline_json["report_handle"].as_str() {
        let ch1_doc =
            read_mcp_resource_json_doc(&mut mcp, &format!("pvault://audit/@{handle}/chain/1"))?;
        assert!(ch1_doc["chain"]["buffer_audit"]["charge_epps_ph85"].is_number());
    } else {
        assert!(inline_json["chains"][0]["buffer_audit"]["charge_epps_ph85"].is_number());
    }

    // Default 6-chain homomer pre-flight retains all 6 chains with homomer stub compression
    // and omits bulk charge_curve_ph55_95 unless include_curves=true.
    let mut fasta_6 = String::new();
    for idx in 0..6 {
        let _ = writeln!(fasta_6, ">subunit_{idx}\nMKVLWALLVTFLAGACDEFGHIKL");
    }
    let inline_6 = mcp.call_tool("pvault_evaluate_construct", &json!({ "sequence": fasta_6 }))?;
    assert_eq!(inline_6["chains"].as_array().map(Vec::len), Some(6));
    assert_eq!(
        inline_6["chains"][1]["identical_to_chain_id"].as_u64(),
        Some(1)
    );
    assert!(inline_6["chains"][0]["buffer_audit"]["charge_epps_ph85"].is_number());
    assert!(
        inline_6["chains"][0]["buffer_audit"]
            .get("charge_curve_ph55_95")
            .is_none(),
        "Default MCP wire must omit bulk charge_curve_ph55_95 unless include_curves=true"
    );
    let findings_untruncated = |val: &serde_json::Value| {
        ["conflicts", "observations"]
            .into_iter()
            .filter_map(|k| val.get(k).and_then(serde_json::Value::as_array))
            .flatten()
            .all(|d| !d["message"].as_str().unwrap_or("").ends_with("..."))
    };
    assert!(
        findings_untruncated(&inline_6) && findings_untruncated(&inline_json),
        "Untouched inline response must never truncate finding messages"
    );
    Ok(())
}

#[test]
fn test_evaluate_construct_de_novo_and_cluster_parity() -> anyhow::Result<()> {
    use serde_json::json;

    let (_tmp, mut mcp) = build_two_family_mcp_test_server()?;
    let denovo_val = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({ "sequence": "WWWWYYYYWWWWYYYYWWWWYYYY" }),
    )?;
    assert!(denovo_val.get("cluster_id").is_none());
    assert_eq!(denovo_val["chains"].as_array().map(Vec::len), Some(1));
    assert!(
        denovo_val["observations"]
            .as_array()
            .expect("observations")
            .iter()
            .any(|d| d["code"].as_str() == Some("ORPHAN_UNVERIFIED_NOVEL_FOLD"))
    );

    let ep_val = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "cluster": "PF91001",
            "include_epistasis": true,
        }),
    )?;
    assert_eq!(ep_val["cluster_id"].as_u64(), Some(0));
    assert!(
        ep_val["chains"][0]["epistasis"]["active_columns"]
            .as_u64()
            .is_some_and(|c| c <= 48)
    );

    // Retired `where` on pvault_evaluate_construct fails closed with hint
    let where_err = mcp
        .call_tool(
            "pvault_evaluate_construct",
            &json!({
                "where": "tax_id = 9606",
                "include_epistasis": true,
            }),
        )
        .expect_err("retired where on pvault_evaluate_construct must fail closed");
    assert!(where_err.to_string().contains("trimmed from MCP"));

    let bad_err = mcp
        .call_tool(
            "pvault_evaluate_construct",
            &json!({ "cluster": 0, "sequence": "12345---" }),
        )
        .expect_err("invalid non-AA sequence must fail closed");
    assert!(bad_err.to_string().contains("canonical amino acid"));

    // Step 1 C-terminal TEV + His6 wire contract and < 4096 B ceiling
    let ctev_seq =
        "GSHWPKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKGGSENLYFQGHHHHHH";
    let ctev_val = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({ "sequence": ctev_seq }),
    )?;
    let cp = &ctev_val["chains"][0]["cleavage_profile"];
    assert_eq!(cp["c_cleavage_pos"].as_u64(), Some(73));
    assert_eq!(cp["mature_span"]["end"].as_u64(), Some(73));
    assert_eq!(cp["target_core_span"]["start"].as_u64(), Some(1));
    assert_eq!(cp["target_core_span"]["end"].as_u64(), Some(64));
    let ctev_frame = crate::compaction::fit_tool_call_response(json!(99), ctev_val)?;
    assert!(ctev_frame.len() < MAX_MCP_RESPONSE_BYTES);

    // Retired `explain` on MCP pvault_query fails closed with migration hint
    let explain_err = mcp
        .call_tool(
            "pvault_query",
            &json!({ "query": "FROM default WHERE len >= 10", "explain": true }),
        )
        .expect_err("retired explain on MCP pvault_query must fail closed");
    assert!(explain_err.to_string().contains("trimmed from MCP"));

    Ok(())
}

type TrypFixture = (
    tempfile::TempDir,
    std::sync::Arc<pvault_storage::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>>,
    std::sync::Arc<
        pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    >,
    String,
);

fn build_rca_trypsin_fixture() -> anyhow::Result<TrypFixture> {
    use pvault_core::types::{CanonicalSpan0, Residue, StructureSource, TaxId, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    let mut seq = Vec::new();
    let mut atoms = Vec::new();
    let make_atom = |cb: [f32; 3]| pvault_3d::nerf::BackboneResidueAtoms {
        n: [cb[0] - 1.0, cb[1] - 1.5, cb[2]],
        ca: [cb[0], cb[1] - 1.5, cb[2]],
        c: [cb[0] + 1.0, cb[1] - 1.5, cb[2]],
        o: [cb[0] + 1.5, cb[1] - 1.0, cb[2]],
        cb,
    };
    let spacers = [Residue::D, Residue::K, Residue::E, Residue::Q];
    for pair_idx in 0..6usize {
        #[expect(clippy::cast_precision_loss, reason = "pair_idx < 6 fits in f32")]
        let bx = (pair_idx as f32) * 30.0;
        seq.push(Residue::C);
        atoms.push(make_atom([bx, 1.5, 0.0]));
        for (sp, &sp_res) in spacers.iter().enumerate() {
            #[expect(clippy::cast_precision_loss, reason = "sp < 4 fits in f32")]
            let y = 50.0 + (sp as f32) * 5.0;
            seq.push(sp_res);
            atoms.push(make_atom([bx, y, 0.0]));
        }
        seq.push(Residue::C);
        atoms.push(make_atom([bx, 5.5, 0.0]));
    }
    seq.extend_from_slice(&[Residue::S, Residue::H, Residue::D]);
    atoms.push(make_atom([300.0, 0.0, 0.0]));
    atoms.push(make_atom([307.4, 0.0, 0.0]));
    atoms.push(make_atom([307.4, 6.9, 0.0]));
    seq.extend_from_slice(&[Residue::S, Residue::H, Residue::D]);
    atoms.push(make_atom([360.0, 0.0, 0.0]));
    atoms.push(make_atom([366.0, 0.0, 0.0]));
    atoms.push(make_atom([366.0, 5.75, 0.0]));

    let seq_str: String = seq.iter().map(|r| r.to_char()).collect();
    let mut seq_b = seq_str.clone().into_bytes();
    seq_b[1] = b'V';
    let mut seq_c = seq_str.clone().into_bytes();
    seq_c[2] = b'L';
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID TrypFam\n#=GF AC PF00089.1\n\
         TRYP_BOVIN {seq_str}\nTRYP_MOUSE {}\nTRYP_HUMAN {}\n//\n",
        String::from_utf8(seq_b)?,
        String::from_utf8(seq_c)?,
    );
    let tmp = tempfile::tempdir()?;
    let pv_path = tmp.path().join("tryp.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&pv_path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);

    let p3d_path = tmp.path().join("tryp.p3d");
    let mut pw = StructureVaultWriter::new();
    let frame = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None)?;
    pw.add_chain(P3dChainInput {
        accession: "TRYP_BOVIN".to_owned(),
        secondary_accession: Some("P00760".to_owned()),
        description: "Trypsin 6-disulfide synthetic".to_owned(),
        tax_id: TaxId::new(9913),
        residues: seq.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).unwrap()).unwrap(),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 95,
        col1_worst_quality_q: 95,
        states_3di: pvault_3d::state3di::extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    Ok((tmp, reader, p3d, seq_str))
}

#[test]
fn rca2_and_rca7_mcp_full_disulfides_homomer_and_constellation_visibility() -> anyhow::Result<()> {
    use crate::McpServer;
    use serde_json::json;

    let (_tmp, reader, p3d, seq_str) = build_rca_trypsin_fixture()?;
    let mut stdio_mcp = McpServer::with_shared(reader).with_structure_vault(p3d);

    let geom_match = stdio_mcp.call_tool(
        "pvault_measure_3d_geometry",
        &json!({
            "accession": "TRYP_BOVIN",
            "constellation": "S-H:4.5..7.5, H-D:4.5..7.0"
        }),
    )?;
    assert!(
        geom_match.get("spatial_conservation").is_none(),
        "pvault_measure_3d_geometry must omit spatial_conservation"
    );
    let sg = &geom_match["surface_geometry"];
    assert_eq!(sg["disulfide_pairs"].as_array().map(Vec::len), Some(6));
    assert_eq!(sg["disulfide_pairs_total_count"].as_u64(), Some(6));
    assert!(sg.get("morans_i_8a").is_none());
    assert!(sg.get("top_surface_hotspots").is_none());
    assert_eq!(geom_match["constellation_matched"].as_bool(), Some(true));
    assert_eq!(
        geom_match["constellation_matches"].as_array().map(Vec::len),
        Some(2)
    );
    assert_eq!(
        geom_match["constellation_alternatives"]
            .as_array()
            .map(Vec::len),
        Some(1)
    );

    let homodimer_val = stdio_mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({ "sequence": format!(">A\n{seq_str}\n>B\n{seq_str}") }),
    )?;
    assert_eq!(
        homodimer_val["chains"][0]["surface_audit"]["disulfide_pairs_total_count"].as_u64(),
        Some(6)
    );
    assert_eq!(
        homodimer_val["chains"][1]["identical_to_chain_id"].as_u64(),
        Some(1),
        "Homodimer chain #2 emits compact stub pointing to canonical chain #1"
    );
    assert!(
        homodimer_val["chains"][1].get("surface_audit").is_none(),
        "Homodimer stub omits duplicated surface_audit subtree"
    );

    let geom_miss = stdio_mcp.call_tool(
        "pvault_measure_3d_geometry",
        &json!({ "accession": "TRYP_BOVIN", "constellation": "W-Y:2.0..3.0" }),
    )?;
    assert_eq!(geom_miss["constellation_matched"].as_bool(), Some(false));
    assert_eq!(
        geom_miss["constellation_matches"].as_array().map(Vec::len),
        Some(0)
    );
    Ok(())
}

fn assert_remote_receipt_fields(val: &serde_json::Value, url: &str, ttl: u64, exp: &str) {
    assert_eq!(val["download_url"].as_str(), Some(url));
    assert_eq!(val["ttl_seconds"].as_u64(), Some(ttl));
    assert_eq!(val["expires_at"].as_str(), Some(exp));
}

fn assert_remote_output_path_rejected(
    remote_mcp: &mut crate::McpServer<pvault_storage::backend::LocalMmapStorage>,
    forbidden_path: &std::path::Path,
) {
    use serde_json::json;
    let reject_err = remote_mcp
        .call_tool(
            "pvault_materialize_msa",
            &json!({ "target": "0", "output_path": forbidden_path.to_string_lossy() }),
        )
        .expect_err("remote HTTP MCP must fail-closed reject client output_path");
    assert!(reject_err.to_string().contains("output_path"));
    assert!(!forbidden_path.exists());
    assert!(
        remote_mcp
            .call_tool(
                "pvault_inspect_cluster",
                &json!({ "target": 0, "slice_subclade": false, "output_path": forbidden_path.to_string_lossy() }),
            )
            .is_err()
    );
    assert!(
        remote_mcp
            .call_tool(
                "pvault_lookup_accession",
                &json!({ "query": "TRYP_BOVIN", "mode": "domain_architecture", "output_path": forbidden_path.to_string_lossy() }),
            )
            .is_err()
    );
}

#[test]
fn rca3_and_rca10a_mcp_remote_artifact_and_subclade_export() -> anyhow::Result<()> {
    use crate::McpServer;
    use serde_json::json;
    use std::sync::Arc;

    let (tmp, reader, p3d, seq_str) = build_rca_trypsin_fixture()?;
    let mut stdio_mcp =
        McpServer::with_shared(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));
    for (ext, check) in [
        ("json", "\"newick\""),
        ("nwk", "("),
        ("fasta", ">cluster_0_node_"),
    ] {
        let out_file = tmp.path().join(format!("subclade.{ext}"));
        let sub_val = stdio_mcp.call_tool(
            "pvault_inspect_cluster",
            &json!({
                "target": 0,
                "slice_subclade": true,
                "output_path": out_file.to_string_lossy()
            }),
        )?;
        assert_eq!(
            sub_val["output_path"].as_str(),
            Some(out_file.to_string_lossy().as_ref())
        );
        assert!(std::fs::read_to_string(&out_file)?.contains(check));
    }

    let mut remote_mcp = McpServer::with_shared(reader)
        .with_structure_vault(p3d)
        .with_artifact_sink(Arc::new(|_bytes: Vec<u8>| {
            Some(crate::SunkArtifactReceipt::with_ttl(
                "/result/download/tok_test_123",
                1_800,
                "2026-12-28T19:00:00Z",
            ))
        }));
    remote_mcp.set_artifact_base_origin(Some("https://pvault.example.org".to_owned()));
    let forbidden_path = tmp.path().join("must_not_exist.a3m");
    assert_remote_output_path_rejected(&mut remote_mcp, &forbidden_path);

    let msa_remote = remote_mcp.call_tool("pvault_materialize_msa", &json!({ "target": "0" }))?;
    assert_remote_receipt_fields(
        &msa_remote,
        "https://pvault.example.org/result/download/tok_test_123",
        1_800,
        "2026-12-28T19:00:00Z",
    );
    assert!(
        msa_remote["a3m_preview"]
            .as_str()
            .is_some_and(|s| s.starts_with('>') && s.contains(&seq_str[..16]))
    );
    assert!(msa_remote["preview_truncated"].is_boolean());
    assert!(msa_remote["total_bytes"].as_u64().is_some_and(|n| n > 0));
    assert!(
        crate::compaction::fit_tool_call_response(json!(201), msa_remote)?.len()
            < MAX_MCP_RESPONSE_BYTES
    );

    let sub_remote = remote_mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "target": 0, "slice_subclade": true }),
    )?;
    assert_remote_receipt_fields(
        &sub_remote,
        "https://pvault.example.org/result/download/tok_test_123",
        1_800,
        "2026-12-28T19:00:00Z",
    );
    assert!(
        crate::compaction::fit_tool_call_response(json!(202), sub_remote)?.len()
            < MAX_MCP_RESPONSE_BYTES
    );
    Ok(())
}

#[test]
fn rca9_mcp_domain_slice_pfam_hint_and_schema_docs() -> anyhow::Result<()> {
    use crate::{JsonRpcRequest, McpServer};
    use pvault_core::types::{TopologyMode, VaultEntityKind};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::{Value, json};
    use std::io::Cursor;

    let tmp = tempfile::tempdir()?;
    let pf_sto = "# STOCKHOLM 1.0\n#=GF ID PfamTest\n#=GF AC PF00001.1\nP12345.1/10-29 ACDEFGHIKLMNPQRSTVWY\n//\n";
    let pf_path = tmp.path().join("pfam_dom.pvault");
    let mut pf_w =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(pf_sto.as_bytes()), |c| pf_w.add_cluster(c))?;
    pf_w.finish(&pf_path)?;
    let mut pf_mcp = McpServer::new(VaultReader::open(LocalMmapStorage::open(&pf_path)?)?);
    let pf_lk = pf_mcp.call_tool("pvault_lookup_accession", &json!({ "query": "PF00071" }))?;
    assert_eq!(pf_lk["matched_count"].as_u64(), Some(0));
    assert!(
        pf_lk["hint"]
            .as_str()
            .is_some_and(|h| h.contains("family = 'PF00071'") && h.contains("target='PF00071'"))
    );
    let tools_json = serde_json::to_string(&list_tools_payload())?;
    assert!(tools_json.contains("Cβ") || tools_json.contains("C\\u03b2"));
    let res_resp = pf_mcp.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(203),
        method: "resources/read".to_owned(),
        params: json!({ "uri": "pvault://schema/sort-and-projections" }),
    })?;
    let res_val: Value = serde_json::from_str(&res_resp)?;
    let res_text = res_val["result"]["contents"][0]["text"]
        .as_str()
        .expect("resource text");
    assert!(res_text.contains("pct_id_to_centroid") && res_text.contains("CLI & REST"));
    Ok(())
}

#[test]
fn test_mcp_prosite_scan_mode_strict_centroid_fast_and_select_projection() -> anyhow::Result<()> {
    use crate::McpServer;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::json;
    use std::io::Cursor;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    // Cluster 0: centroid (seq 0) matches motif; member (seq 1) also matches motif.
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID KinaseTest\n",
        "#=GF AC PF00069.1\n",
        "CENTROID_A/1-16 AHRDLKPENAAAAAAA\n",
        "MEMBER_B/1-12   AHRDLKPENAAA----\n",
        "//\n"
    );
    let path = tmp.path().join("motif_mode.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
    w.finish(&path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&path)?)?);
    let mut mcp = McpServer::with_shared(reader);

    // Default mode is exact DeepClusterMembers -> both centroid and member match.
    let default_deep = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default WHERE motif = 'H-R-D-L-K-x-x-N' LIMIT 5" }),
    )?;
    assert_eq!(default_deep["matched_seq_count"].as_u64(), Some(2));
    assert_eq!(default_deep["float_precision"].as_str(), Some("quantized"));

    // Explicit `is_centroid = true` replaces retired `prosite_scan_mode: "centroid_fast"` (1 match, not 2!).
    let cfast = mcp.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM default WHERE is_centroid = true AND motif = 'H-R-D-L-K-x-x-N' LIMIT 5"
        }),
    )?;
    assert_eq!(cfast["matched_seq_count"].as_u64(), Some(1));

    // Legacy `prosite_scan_mode` key is rejected via #[serde(deny_unknown_fields)]
    assert!(
        mcp.call_tool(
            "pvault_query",
            &json!({
                "query": "FROM default WHERE motif = 'H-R-D-L-K-x-x-N'",
                "prosite_scan_mode": "centroid_fast"
            }),
        )
        .is_err()
    );

    // True SELECT projection + PRECISION EXACT via `query`.
    let proj = mcp.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM default WHERE len >= 10 ORDER BY len_desc LIMIT 2 PRECISION EXACT SELECT accession, len, gravy"
        }),
    )?;
    assert_eq!(proj["float_precision"].as_str(), Some("exact"));
    let rec0 = proj["records"][0].as_object().expect("projected object");
    assert_eq!(
        rec0.len(),
        3,
        "SELECT must emit strictly 3 keys, got {rec0:?}"
    );
    assert!(rec0.contains_key("accession"));
    assert!(rec0.contains_key("len"));
    assert!(rec0.contains_key("gravy"));
    assert!(!rec0.contains_key("seq_id"));
    assert!(!rec0.contains_key("description"));
    Ok(())
}

#[test]
fn test_federated_motif_exact_evaluation_and_group_by_cluster_export() -> anyhow::Result<()> {
    use crate::McpServer;
    use pvault_core::types::TopologyMode;
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::json;
    use std::io::Cursor;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let sto_v1 = "# STOCKHOLM 1.0\n#=GF ID KinaseA\n#=GF AC PF00069.1\nMEM_SHORT/1-12 AHRDLKPENAAA----\nMEM_LONG/1-16 AHRDLKPENAAAAAAA\n//\n";
    let sto_v2 =
        "# STOCKHOLM 1.0\n#=GF ID OtherB\n#=GF AC PF00001.1\nOTHER_1/1-12 ACDEFGHIKLMN\n//\n";
    let p1 = tmp.path().join("pfam_a.pvault");
    let p2 = tmp.path().join("sprot.pvault");
    let mut w1 = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_v1.as_bytes()), |c| w1.add_cluster(c))?;
    w1.finish(&p1)?;
    let mut w2 = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_v2.as_bytes()), |c| w2.add_cluster(c))?;
    w2.finish(&p2)?;

    let r1 = Arc::new(VaultReader::open(LocalMmapStorage::open(&p1)?)?);
    let r2 = Arc::new(VaultReader::open(LocalMmapStorage::open(&p2)?)?);
    let mut mcp = McpServer::with_shared(Arc::clone(&r2))
        .with_named_vault("sprot", VaultService::new(Arc::clone(&r2)))
        .with_named_vault("pfam_a", VaultService::new(Arc::clone(&r1)));

    // 1. Federated family + motif via UNION returns exact member hits (NOT 0!)
    let fed = mcp.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM sprot UNION pfam_a WHERE family = 'PF00069' AND motif = 'H-R-D-L-K-x-x-N' ORDER BY len_desc LIMIT 1 OFFSET 1"
        }),
    )?;
    assert_eq!(fed["matched_seq_count"].as_u64(), Some(2));
    assert_eq!(fed["matched_cluster_count"].as_u64(), Some(1));
    assert_eq!(fed["returned_count"].as_u64(), Some(1));
    assert_eq!(fed["sort"].as_str(), Some("seq_len_desc"));
    assert_eq!(
        fed["records"][0]["accession"].as_str(),
        Some("MEM_SHORT/1-12")
    );

    // 2. Federated output_path export with SELECT projection works cleanly
    let exp_path = tmp.path().join("fed_motif.tsv");
    let fed_exp = mcp.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM sprot UNION pfam_a WHERE family = 'PF00069' AND motif = 'H-R-D-L-K-x-x-N' SELECT accession, len",
            "output_path": exp_path.to_str().unwrap()
        }),
    )?;
    assert_eq!(fed_exp["exported_rows"].as_u64(), Some(2));
    assert!(fed_exp["handle_id"].is_null());
    assert!(exp_path.is_file());
    let exp_text = std::fs::read_to_string(&exp_path)?;
    assert_eq!(exp_text.lines().next(), Some("accession\tlen"));

    // 3. Single-vault GROUP BY cluster mints handle, supports paging, and exports FASTA/TSV
    let grp = mcp.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM pfam_a WHERE (motif = 'H-R-D-L-K-x-x-N' AND len >= 10) AND len <= 30 GROUP BY cluster ORDER BY matched_members DESC LIMIT 5",
            "histograms": true
        }),
    )?;
    assert_eq!(grp["kind"].as_str(), Some("clusters"));
    assert!(grp["handle_id"].as_str().is_some());
    assert_eq!(grp["matched_seq_count"].as_u64(), Some(2));
    assert_eq!(grp["matched_cluster_count"].as_u64(), Some(1));
    assert_eq!(grp["clusters"][0]["matched_member_count"].as_u64(), Some(2));
    assert!(grp["length_bucket_histogram"].is_array());
    assert_eq!(grp["length_bucket_histogram"][0]["label"], "<100");
    assert_eq!(grp["length_bucket_histogram"][0]["min_len"], 0);
    assert_eq!(grp["length_bucket_histogram"][0]["max_len"], 99);
    assert_eq!(grp["length_bucket_histogram"][0]["count"], 2);
    assert_eq!(grp["length_bucket_histogram"][4]["label"], ">=1000");
    assert!(grp["length_bucket_histogram"][4].get("max_len").is_none());
    Ok(())
}

#[test]
fn test_mcp_bare_handle_tier_mask_isolation_and_search_homologs_handle_routing()
-> anyhow::Result<()> {
    use crate::McpServer;
    use pvault_core::types::{PfamTier, TopologyMode, VaultEntityKind};
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::json;
    use std::io::Cursor;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let sto_pf = "# STOCKHOLM 1.0\n#=GF ID KinaseA\n#=GF AC PF00069.1\nP10001.1/1-20 ACDEFGHIKLMNPQRSTVWY\nP10002.1/1-20 ACDEFGHIKLMNPQRSTVWY\n//\n";
    let sto_sp =
        "# STOCKHOLM 1.0\n#=GF ID SprotA\n#=GF AC SP00001\nQ90001 ACDEFGHIKLMNPQRSTVWY\n//\n";
    let pf_path = tmp.path().join("pfam_a.pvault");
    let sp_path = tmp.path().join("sprot.pvault");
    let mut w_pf =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(sto_pf.as_bytes()), |c| {
        w_pf.add_cluster_with_tiers(c, &[PfamTier::Seed.bit(), 0])
    })?;
    w_pf.finish(&pf_path)?;
    let mut w_sp = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_sp.as_bytes()), |c| w_sp.add_cluster(c))?;
    w_sp.finish(&sp_path)?;

    let r_pf = Arc::new(VaultReader::open(LocalMmapStorage::open(&pf_path)?)?);
    let r_sp = Arc::new(VaultReader::open(LocalMmapStorage::open(&sp_path)?)?);

    let mut mcp = McpServer::with_shared(Arc::clone(&r_sp))
        .with_named_vault("sprot", VaultService::new(Arc::clone(&r_sp)))
        .with_named_vault("pfam_a", VaultService::new(Arc::clone(&r_pf)))
        .with_vault_group("both", vec!["sprot".to_owned(), "pfam_a".to_owned()]);

    // 1. Mint handle on full pfam_a (2 seqs), then pass bare @handle to virtual tier pfam_a_seed (1 seq)
    let full_res = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM pfam_a WHERE len >= 10" }),
    )?;
    assert_eq!(full_res["matched_seq_count"].as_u64(), Some(2));
    let full_hid = full_res["handle_id"]
        .as_str()
        .expect("handle_id")
        .to_owned();

    let seed_res = mcp.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM pfam_a_seed WHERE {full_hid}") }),
    )?;
    assert_eq!(
        seed_res["matched_seq_count"].as_u64(),
        Some(1),
        "Bare @handle on pfam_a_seed must intersect with Seed universe_mask"
    );
    assert_eq!(seed_res["vault"].as_str(), Some("pfam_a_seed"));
    assert_ne!(seed_res["handle_id"].as_str(), Some(full_hid.as_str()));

    // 1b. Handle minted by lookup_accession on pfam_a_seed carries TierMasked scope
    let lk_seed = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "pfam_a_seed", "query": "P10001.1/1-20" }),
    )?;
    let lk_hid = lk_seed["handle_id"]
        .as_str()
        .expect("lookup handle_id")
        .to_owned();
    let re_full = mcp.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM pfam_a WHERE {lk_hid}") }),
    )?;
    assert_eq!(re_full["vault"].as_str(), Some("pfam_a"));
    assert_ne!(re_full["handle_id"].as_str(), Some(lk_hid.as_str()));

    // 2. tool_search_homologs with where="@h_xxxx" on multi-vault group routes to handle's concrete vault
    let search_res = mcp.call_tool(
        "pvault_search_homologs",
        &json!({
            "vault": "both",
            "query": "ACDEFGHIKLMNPQRSTVWY",
            "where": full_hid,
            "min_pct_id": 20
        }),
    )?;
    assert_eq!(search_res["vault"].as_str(), Some("pfam_a"));
    assert!(search_res["matched_seq_count"].as_u64().unwrap_or(0) >= 1);
    Ok(())
}

fn write_demo_p3d_fixture(
    tmp_dir: &std::path::Path,
    acc: &str,
) -> anyhow::Result<std::path::PathBuf> {
    use pvault_core::types::{
        CanonicalSpan0, ExperimentalResolution, Residue, StructureSource, TaxId,
    };
    use pvault_storage::p3d::{P3dChainInput, StructureVaultWriter};

    let p3d_path = tmp_dir.join("structures.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(tmp_dir);
    let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
    let frame = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
    pw.add_chain(P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: None,
        description: "Crystal demo".to_owned(),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(0, 20).expect("span"),
        resolution: ExperimentalResolution::from_angstroms(1.6),
        source: StructureSource::WwPdb,
        col0_quality_q: 30,
        col1_worst_quality_q: 40,
        residues,
        states_3di,
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    pw.finish(&p3d_path)?;
    Ok(p3d_path)
}

#[test]
fn test_mcp_query_statement_vaults_structures_conflicts_and_export() -> anyhow::Result<()> {
    use crate::McpServer;
    use pvault_core::types::TopologyMode;
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::StructureVaultReader;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::json;
    use std::io::Cursor;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let sto = "# STOCKHOLM 1.0\n#=GF ID Demo\n#=GF AC PF00069.1\nP10001 ACDEFGHIKLMNPQRSTVWY\n//\n";
    let v_path = tmp.path().join("sprot.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
    w.finish(&v_path)?;
    let p3d_path = write_demo_p3d_fixture(tmp.path(), "1ABC_A")?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&v_path)?)?);
    let p3d = Arc::new(StructureVaultReader::open_path(&p3d_path)?);
    let svc = VaultService::new(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));
    let mut mcp = McpServer::with_shared(Arc::clone(&reader))
        .with_structure_vault(Arc::clone(&p3d))
        .with_named_vault("sprot", svc);

    // 1. Retired tool & legacy-field rejections + @h_xxxx on FROM structures
    assert!(
        mcp.call_tool("pvault_filter_metadata", &json!({ "query": "FROM sprot" }))
            .is_err()
    );
    assert!(
        mcp.call_tool(
            "pvault_query",
            &json!({ "query": "FROM sprot", "where": "len >= 5" })
        )
        .is_err()
    );
    assert!(
        mcp.call_tool(
            "pvault_query",
            &json!({ "vault": "sprot", "query": "FROM structures" })
        )
        .is_err()
    );
    assert!(
        mcp.call_tool(
            "pvault_query",
            &json!({ "query": "FROM structures WHERE @h_0001" })
        )
        .is_err()
    );

    // 2. Single-vault FROM <vault> mints handle & emits unified kind="vaults" envelope
    let q_v = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM sprot WHERE len >= 10 ORDER BY len_desc LIMIT 5 SELECT accession, len" }),
    )?;
    assert_eq!(q_v["kind"].as_str(), Some("vaults"));
    assert_eq!(q_v["target"].as_str(), Some("sprot"));
    assert!(q_v["handle_id"].as_str().is_some());
    assert_eq!(q_v["matched_seq_count"].as_u64(), Some(1));

    // 3. FROM structures + explain + output_path export (and explain+output_path writes zero files!)
    let q_s = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM structures WHERE source = 'wwpdb' ORDER BY resolution_asc LIMIT 4" }),
    )?;
    assert_eq!(q_s["kind"].as_str(), Some("structures"));
    assert_eq!(q_s["matched_chain_count"].as_u64(), Some(1));
    assert_eq!(q_s["chains"][0]["accession"].as_str(), Some("1ABC_A"));

    let unused_path = tmp.path().join("explain_never_written.tsv");
    let exp_err = mcp
        .call_tool(
            "pvault_query",
            &json!({
                "query": "FROM structures WHERE plddt >= 80",
                "explain": true,
                "output_path": unused_path.to_str().unwrap()
            }),
        )
        .expect_err("retired explain must fail closed on MCP pvault_query");
    assert!(exp_err.to_string().contains("trimmed from MCP"));
    assert!(!unused_path.exists());

    let out_tsv = tmp.path().join("chains.tsv");
    let q_file = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM structures LIMIT 5", "output_path": out_tsv.to_str().unwrap() }),
    )?;
    assert_eq!(q_file["exported_rows"].as_u64(), Some(1));
    assert!(out_tsv.is_file());
    Ok(())
}

#[test]
fn test_mcp_query_reverse_p3d_sorts_emit_optional_fields_and_respect_inv51() -> anyhow::Result<()> {
    use crate::McpServer;
    use pvault_core::types::{
        CanonicalSpan0, ExperimentalResolution, Residue, StructureSource, TaxId, TopologyMode,
    };
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{
        P3dChainInput, P3dVariantInput, StructureVaultReader, StructureVaultWriter,
    };
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::json;
    use std::io::Cursor;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let sto = "# STOCKHOLM 1.0\n#=GF ID Demo\n#=GF AC PF00069.1\nP10001 ACDEFGHIKLMNPQRSTVWY\n//\n";
    let v_path = tmp.path().join("sprot.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
    w.finish(&v_path)?;

    let p3d_path = tmp.path().join("rev_structures.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(tmp.path());
    let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let angles0 = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
    let mut angles1 = angles0.clone();
    angles1[10] = (-2.2, 2.1, core::f32::consts::PI);
    let atoms0 = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles0);
    let atoms1 = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles1);
    let frame0 = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms0, None)?;
    let frame1 = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms1, None)?;
    let delta = pvault_3d::conf_delta::ConformationDelta::extract(&frame0, &frame1, 0)?;
    pw.add_chain(P3dChainInput {
        accession: "2HNG_A".to_owned(),
        secondary_accession: None,
        description: "Two-conformer hinge demo".to_owned(),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(0, 20).expect("span"),
        resolution: ExperimentalResolution::from_angstroms(1.8),
        source: StructureSource::WwPdb,
        col0_quality_q: 30,
        col1_worst_quality_q: 40,
        residues,
        states_3di: pvault_3d::state3di::extract_3di_sequence(&atoms0),
        state0_frame: frame0,
        variants: vec![P3dVariantInput {
            delta,
            condition_dict_id: 1,
            source: StructureSource::WwPdb,
            mean_quality_q: 30,
        }],
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    pw.finish(&p3d_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&v_path)?)?);
    let p3d = Arc::new(StructureVaultReader::open_path(&p3d_path)?);
    let svc = VaultService::new(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));
    let mut mcp = McpServer::with_shared(Arc::clone(&reader))
        .with_structure_vault(Arc::clone(&p3d))
        .with_named_vault("sprot", svc);

    for (order, expected_fields) in [
        ("helix_pct_asc", &["helix_pct"][..]),
        ("sheet_pct_asc", &["sheet_pct"][..]),
        ("resolution_desc", &["resolution_angstroms"][..]),
        ("hinge_rmsd_asc", &["hinge_rmsd", "hinge_residues"][..]),
        ("plddt_asc", &[][..]),
    ] {
        let q_rev = mcp.call_tool(
            "pvault_query",
            &json!({ "query": format!("FROM structures ORDER BY {order} LIMIT 4") }),
        )?;
        assert_eq!(q_rev["kind"].as_str(), Some("structures"));
        assert_eq!(q_rev["sort"].as_str(), Some(order));
        assert!(serde_json::to_vec(&q_rev)?.len() < 16_384);
        for field in expected_fields {
            assert!(
                q_rev["chains"][0].get(*field).is_some(),
                "ORDER BY {order} under SELECT * must emit `{field}` in MCP JSON: {}",
                q_rev["chains"][0]
            );
        }
    }
    Ok(())
}

#[test]
fn test_mcp_evaluate_construct_omitted_vault_single_pass_default_routing_and_escaped_whitespace()
-> anyhow::Result<()> {
    use crate::McpServer;
    use pvault_core::types::TopologyMode;
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::json;
    use std::io::Cursor;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let pfam_only_seq = "HPHWFRKCLVNDYTWQSMPCVGHKLMNPQRTWYCFGHIKLMNPQRSTVWY";
    let sprot_only_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let sto_pfam = format!(
        "# STOCKHOLM 1.0\n#=GF ID PfamOnly\n#=GF AC PF99001.1\nPF_0/1-50 {pfam_only_seq}\n//\n"
    );
    let sto_sprot = format!(
        "# STOCKHOLM 1.0\n#=GF ID SprotDefault\n#=GF AC SP99001\nSP_0/1-50 {sprot_only_seq}\n//\n"
    );

    let p_pfam = tmp.path().join("pfam_a.pvault");
    let p_sprot = tmp.path().join("sprot2503.pvault");
    let mut w_pf = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_pfam.as_bytes()), |c| w_pf.add_cluster(c))?;
    w_pf.finish(&p_pfam)?;
    let mut w_sp = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_sprot.as_bytes()), |c| w_sp.add_cluster(c))?;
    w_sp.finish(&p_sprot)?;

    let r_pf = Arc::new(VaultReader::open(LocalMmapStorage::open(&p_pfam)?)?);
    let r_sp = Arc::new(VaultReader::open(LocalMmapStorage::open(&p_sprot)?)?);
    let mut mcp = McpServer::with_shared(Arc::clone(&r_sp))
        .with_default_vault_name("sprot2503")
        .with_named_vault("sprot2503", VaultService::new(Arc::clone(&r_sp)))
        .with_named_vault("pfam_a", VaultService::new(Arc::clone(&r_pf)))
        .with_vault_group("both", vec!["sprot2503".to_owned(), "pfam_a".to_owned()]);

    // 1. Omitted vault on sequence-only call routes directly to default_vault (`sprot2503`) in
    //    one pass without fanning out to `pfam_a` even though the sequence exists only in `pfam_a`!
    let omitted_res = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({ "sequence": pfam_only_seq }),
    )?;
    assert_eq!(omitted_res["vault"].as_str(), Some("sprot2503"));
    assert!(omitted_res.get("cluster_id").is_none());

    // 2. Explicit `vault: "pfam_a"` resolves in `pfam_a` cleanly.
    let explicit_res = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({ "vault": "pfam_a", "sequence": pfam_only_seq }),
    )?;
    assert_eq!(explicit_res["vault"].as_str(), Some("pfam_a"));
    assert_eq!(explicit_res["cluster_id"].as_u64(), Some(0));

    // 3. Omitted vault with explicit `cluster: "PF99001"` still smart-routes to `pfam_a`.
    let fam_res = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster": "PF99001" }),
    )?;
    assert_eq!(fam_res["vault"].as_str(), Some("pfam_a"));
    assert_eq!(fam_res["cluster_id"].as_u64(), Some(0));

    // 4. Explicit multi-vault group `vault: "both"` retains group resolution across members.
    let group_res = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({ "vault": "both", "sequence": pfam_only_seq }),
    )?;
    assert_eq!(group_res["vault"].as_str(), Some("pfam_a"));
    assert_eq!(group_res["cluster_id"].as_u64(), Some(0));

    // 5. Escaped whitespace (`"   \\n\\t  "`) rejects cleanly as non-AA input (never parses `"T"`).
    let escaped_err = mcp
        .call_tool(
            "pvault_evaluate_construct",
            &json!({ "sequence": "   \\n\\t  " }),
        )
        .expect_err("escaped whitespace must fail closed");
    assert!(
        escaped_err
            .to_string()
            .contains("No amino acid sequence provided"),
        "expected exact Stage-0 empty-input message, got: {escaped_err}"
    );

    // 7. Single-vault inline MCP GROUP BY cluster exceeding MAX_SORT_WINDOW fails closed before
    //    evaluating WHERE or minting a handle.
    let handles_before = mcp.handles.len();
    let window_err = mcp
        .call_tool(
            "pvault_query",
            &json!({
                "query": "FROM sprot2503 GROUP BY cluster ORDER BY matched_members_desc OFFSET 50000 LIMIT 8"
            }),
        )
        .expect_err("single-vault GROUP BY cluster past MAX_SORT_WINDOW must fail closed");
    assert!(
        window_err.to_string().contains("MAX_SORT_WINDOW"),
        "expected MAX_SORT_WINDOW error, got {window_err}"
    );
    assert_eq!(
        mcp.handles.len(),
        handles_before,
        "invalid sort-window request must not mint or leak a handle"
    );
    Ok(())
}

#[test]
fn test_mcp_wave3a_multi_vault_orphan_graceful_degradation() -> anyhow::Result<()> {
    use crate::McpServer;
    use pvault_core::types::TopologyMode;
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::json;
    use std::io::Cursor;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let pfam_only_seq = "HPHWFRKCLVNDYTWQSMPCVGHKLMNPQRTWYCFGHIKLMNPQRSTVWY";
    let sprot_only_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let sto_pfam = format!(
        "# STOCKHOLM 1.0\n#=GF ID PfamOnly\n#=GF AC PF99001.1\nPF_0/1-50 {pfam_only_seq}\n//\n"
    );
    let sto_sprot = format!(
        "# STOCKHOLM 1.0\n#=GF ID SprotDefault\n#=GF AC SP99001\nSP_0/1-50 {sprot_only_seq}\n//\n"
    );
    let p_pfam = tmp.path().join("pfam_a.pvault");
    let p_sprot = tmp.path().join("sprot2503.pvault");
    let mut w_pf = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_pfam.as_bytes()), |c| w_pf.add_cluster(c))?;
    w_pf.finish(&p_pfam)?;
    let mut w_sp = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_sprot.as_bytes()), |c| w_sp.add_cluster(c))?;
    w_sp.finish(&p_sprot)?;
    let r_pf = Arc::new(VaultReader::open(LocalMmapStorage::open(&p_pfam)?)?);
    let r_sp = Arc::new(VaultReader::open(LocalMmapStorage::open(&p_sprot)?)?);
    let mut mcp = McpServer::with_shared(Arc::clone(&r_sp))
        .with_default_vault_name("sprot2503")
        .with_named_vault("sprot2503", VaultService::new(Arc::clone(&r_sp)))
        .with_named_vault("pfam_a", VaultService::new(Arc::clone(&r_pf)))
        .with_vault_group("both", vec!["sprot2503".to_owned(), "pfam_a".to_owned()]);

    let orphan_seq = "MQWERTYIPASDFGHKLCVNMQWERTYIPASDFGHKLCVNMQWERTYIPASDFGHKLCVNM";
    let multi_orphan = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "vault": "both",
            "sequence": orphan_seq,
            "construct_seqs": [format!("o1:{orphan_seq}")],
            "scan_mutagenesis_span": [1, 8],
        }),
    )?;
    assert!(multi_orphan.get("batch_leaderboard").is_none());
    assert!(multi_orphan.get("dms_window").is_none());
    let skipped = multi_orphan["skipped"].as_array().expect("skipped array");
    assert!(skipped.iter().any(|d| d["code"] == "BATCH_RANKING_SKIPPED"));
    let observations = multi_orphan["observations"]
        .as_array()
        .expect("observations array");
    assert!(
        observations
            .iter()
            .any(|d| d["code"] == "DMS_WINDOW_UNALIGNED"),
        "explicit scan_mutagenesis_span on orphan must emit observation DMS_WINDOW_UNALIGNED: {observations:?}"
    );
    let frame = crate::compaction::wrap_lossless_tool_call_response(
        json!("w3a-orphan"),
        multi_orphan,
        crate::MAX_MCP_CONSTRUCT_AUDIT_BYTES,
    )?
    .expect("orphan fits <= 24 KiB");
    assert!(frame.len() <= crate::MAX_MCP_CONSTRUCT_AUDIT_BYTES);
    Ok(())
}

#[test]
fn wave5a_empty_and_invalid_construct_seqs_rejected_before_target_resolution() -> anyhow::Result<()>
{
    use crate::McpServer;
    use pvault_test_utils::create_small_test_vault;
    use serde_json::json;

    let (_tmp, reader) = create_small_test_vault("test_mcp_wave5a_empty_construct_seqs")?;
    let mut mcp = McpServer::with_shared(reader);

    // 1. Empty construct_seqs: [] rejected alone AND alongside cluster / sequence
    for bad_args in [
        json!({ "construct_seqs": [] }),
        json!({ "cluster": 0, "construct_seqs": [] }),
        json!({ "cluster": "NONEXISTENT_FAM", "construct_seqs": [] }),
        json!({ "sequence": "ACDEFGHIKLMNPQRSTVWY", "construct_seqs": [] }),
    ] {
        let err = mcp
            .call_tool("pvault_evaluate_construct", &bad_args)
            .expect_err("empty construct_seqs must be rejected immediately");
        assert!(
            err.to_string()
                .contains("construct_seqs must contain at least 1 sequence"),
            "Unexpected error for {bad_args}: {err}"
        );
    }

    // 2. Blank entry and > 128 batch size rejected before target resolution
    let blank_err = mcp
        .call_tool(
            "pvault_evaluate_construct",
            &json!({ "cluster": 0, "construct_seqs": ["ACDEFGHIKL", "   "] }),
        )
        .expect_err("blank construct_seqs item must be rejected");
    assert!(
        blank_err.to_string().contains("construct_seqs[1]"),
        "Unexpected blank-entry error: {blank_err}"
    );

    let too_many: Vec<String> = (0..129).map(|i| format!("c{i}:ACDEFGHIKL")).collect();
    let cap_err = mcp
        .call_tool(
            "pvault_evaluate_construct",
            &json!({ "cluster": 0, "construct_seqs": too_many }),
        )
        .expect_err(">128 construct_seqs must be rejected");
    assert!(
        cap_err.to_string().contains("1..=128"),
        "Unexpected >128 error: {cap_err}"
    );
    Ok(())
}

#[test]
fn test_p0_4_remote_http_evaluate_construct_auto_mints_download_url_only_when_compacted()
-> anyhow::Result<()> {
    use crate::compaction::fit_tool_call_response;
    use serde_json::json;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    let (_tmp, base_mcp) = build_rm43_mcp_test_server()?;
    let sink_calls = Arc::new(AtomicUsize::new(0));
    let sink_payloads: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
    let (calls_cl, payloads_cl) = (Arc::clone(&sink_calls), Arc::clone(&sink_payloads));
    let mut mcp = base_mcp.with_artifact_sink(Arc::new(move |bytes: Vec<u8>| {
        let idx = calls_cl.fetch_add(1, Ordering::SeqCst);
        payloads_cl.lock().expect("lock payloads").push(bytes);
        Some(crate::SunkArtifactReceipt::with_ttl(
            format!("/result/download/ticket_{idx}"),
            1_800,
            "2026-12-28T19:00:00Z",
        ))
    }));
    mcp.set_artifact_base_origin(Some("https://pvault.example.com".to_owned()));

    // 1. Small uncompacted call without output_path: zero sink overhead and no download_url.
    let small_payload = mcp.tool_evaluate_construct_for_id(
        &json!({ "cluster": 0, "sequence": "ACDEFGHIKLMNPQRSTVWY" }),
        &json!("small-1"),
    )?;
    assert_eq!(sink_calls.load(Ordering::SeqCst), 0);
    assert!(
        small_payload
            .get("download_url")
            .is_none_or(serde_json::Value::is_null)
    );
    assert!(small_payload.get("ttl_seconds").is_none());
    assert!(small_payload.get("expires_at").is_none());
    assert!(
        small_payload["chains"][0]["buffer_audit"]
            .get("charge_curve_ph55_95")
            .is_none()
    );
    assert!(
        fit_tool_call_response(json!("small-1"), small_payload)?.len() < MAX_MCP_RESPONSE_BYTES
    );

    // 2. Large batch + DMS + rescue call (> 24 KiB) without output_path over remote HTTP:
    //    auto-mints `download_url` + `report_bytes` + `@a_xxxx` handle from untouched full JSON
    //    while returning the lossless `< 8 KiB` Executive Summary with compact batch_leaderboard!
    let batch_64: Vec<String> = (0..64)
        .map(|i| format!("cand_{i:03}:VLDEFGHIKLMNPQRSTVWY"))
        .collect();
    let large_payload = mcp.tool_evaluate_construct_for_id(
        &json!({
            "cluster": 0,
            "sequence": "MWDEFGHIKLMNPQRSTVWY",
            "construct_seqs": batch_64,
            "scan_mutagenesis_span": [1, 20],
            "include_epistasis": true,
        }),
        &json!("large-1"),
    )?;
    assert_eq!(
        sink_calls.load(Ordering::SeqCst),
        1,
        "Oversized remote HTTP payload must invoke sink exactly once"
    );
    assert_eq!(
        large_payload["summary_reason"].as_str(),
        Some("payload_exceeded_budget")
    );
    assert_remote_receipt_fields(
        &large_payload,
        "https://pvault.example.com/result/download/ticket_0",
        1_800,
        "2026-12-28T19:00:00Z",
    );
    assert!(large_payload["report_bytes"].as_u64().unwrap_or(0) > 8_192);
    assert!(
        large_payload["batch_leaderboard"]
            .as_array()
            .is_some_and(|r| !r.is_empty() && r.len() <= 64)
    );
    assert!(
        large_payload["drill_down"]["leaderboard"]
            .as_str()
            .is_some_and(|u| u.ends_with("/leaderboard?offset=0"))
    );
    let report_handle = large_payload["report_handle"]
        .as_str()
        .expect("handle")
        .to_owned();
    let large_frame = crate::compaction::wrap_lossless_tool_call_response(
        json!("large-1"),
        large_payload,
        crate::MAX_MCP_AUDIT_SUMMARY_BYTES,
    )?
    .expect("Executive Summary fits <= 6 KiB");
    assert!(large_frame.len() <= crate::MAX_MCP_AUDIT_SUMMARY_BYTES);

    verify_audit_leaderboard_resource_page(&mut mcp, &report_handle, 64, 32)?;
    let full_json: serde_json::Value =
        serde_json::from_slice(&sink_payloads.lock().expect("lock payloads")[0])?;
    assert_eq!(
        full_json["batch_leaderboard"].as_array().map(Vec::len),
        Some(64)
    );
    Ok(())
}

fn verify_audit_leaderboard_resource_page<S: pvault_storage::backend::VaultStorage>(
    mcp: &mut crate::McpServer<S>,
    report_handle: &str,
    expected_total: u64,
    limit: usize,
) -> anyhow::Result<()> {
    let lb_page_raw = mcp.handle_jsonrpc(crate::JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: serde_json::json!("lb-page-1"),
        method: "resources/read".to_owned(),
        params: serde_json::json!({
            "uri": format!("pvault://audit/@{report_handle}/leaderboard?offset=0&limit={limit}")
        }),
    })?;
    assert!(lb_page_raw.len() <= 24_576);
    let lb_rpc: serde_json::Value = serde_json::from_str(&lb_page_raw)?;
    let lb_body: serde_json::Value = serde_json::from_str(
        lb_rpc["result"]["contents"][0]["text"]
            .as_str()
            .expect("leaderboard text"),
    )?;
    assert_eq!(lb_body["total_count"].as_u64(), Some(expected_total));
    assert_eq!(lb_body["returned_count"].as_u64(), Some(limit as u64));
    assert_eq!(lb_body["has_more"].as_bool(), Some(true));
    Ok(())
}

#[test]
fn test_lane1c_mcp_evaluate_construct_selector_conflict_and_strict_intent() -> anyhow::Result<()> {
    use serde_json::json;

    let (_tmp, mut mcp) = build_rm43_mcp_test_server()?;

    let err_legacy_cluster = mcp
        .tool_evaluate_construct_for_id(
            &json!({
                "cluster_id": 0,
                "sequence": "ACDEFGHIKLMNPQRSTVWY",
            }),
            &json!("legacy-1"),
        )
        .expect_err("MCP must reject retired cluster_id with migration hint");
    assert!(
        err_legacy_cluster
            .to_string()
            .contains("use 'cluster' instead")
    );

    let err_intent = mcp
        .tool_evaluate_construct_for_id(
            &json!({
                "cluster": 0,
                "sequence": "ACDEFGHIKLMNPQRSTVWY",
                "intent": "extracellular",
            }),
            &json!("intent-1"),
        )
        .expect_err("MCP must reject unknown/alias intent strings");
    assert!(
        err_intent.to_string().contains("Invalid intent"),
        "unexpected intent error: {err_intent}"
    );

    let err_host = mcp
        .tool_evaluate_construct_for_id(
            &json!({
                "cluster": 0,
                "sequence": "ACDEFGHIKLMNPQRSTVWY",
                "host": "ecoli",
            }),
            &json!("host-bad-1"),
        )
        .expect_err("MCP must reject non-canonical host strings");
    assert!(
        err_host.to_string().contains("Invalid host"),
        "unexpected host error: {err_host}"
    );

    let err_auto = mcp
        .tool_evaluate_construct_for_id(
            &json!({
                "cluster": 0,
                "sequence": "ACDEFGHIKLMNPQRSTVWY",
                "host": "auto",
            }),
            &json!("host-auto-1"),
        )
        .expect_err("MCP must reject retired 'auto' host string");
    assert!(
        err_auto.to_string().contains("Invalid host"),
        "unexpected retired-auto host error: {err_auto}"
    );

    let ok_ecoli_sec = mcp.tool_evaluate_construct_for_id(
        &json!({
            "sequence": "MDEKTAYIAKQRQISFVKSHFCRQLEERLGLIEVQAPILCRVGDGTQDQLSGAEKNITAA",
            "intent": "secreted",
            "host": "e_coli",
        }),
        &json!("host-ok-1"),
    )?;
    assert_eq!(ok_ecoli_sec["host"].as_str(), Some("e_coli"));
    assert_eq!(ok_ecoli_sec["intent"].as_str(), Some("secreted"));

    let ok_omitted_host = mcp.tool_evaluate_construct_for_id(
        &json!({
            "sequence": "MDEKTAYIAKQRQISFVKSHFCRQLEERLGLIEVQAPILCRVGDGTQDQLSGAEKNITAA",
        }),
        &json!("host-omitted-1"),
    )?;
    assert!(ok_omitted_host.get("host").is_none());
    assert_eq!(
        ok_omitted_host["audit_checks"]["leader_and_host"].as_str(),
        Some("not_evaluated")
    );
    Ok(())
}

#[test]
fn pr3_mcp_evaluate_construct_parent_and_empty_seq_dms_routing() -> anyhow::Result<()> {
    use crate::McpServer;
    use serde_json::json;

    let (_tmp, reader, p3d, seq_str) = build_rca_trypsin_fixture()?;
    let mut mcp = McpServer::with_shared(reader).with_structure_vault(p3d);

    // 1. Mutant evaluated with vault accession `parent` auto-enables epistasis and runs cleanly.
    let mut mut_bytes = seq_str.clone().into_bytes();
    mut_bytes[2] = if mut_bytes[2] == b'W' { b'G' } else { b'W' };
    let mut_str = String::from_utf8(mut_bytes)?;
    let with_parent = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "sequence": mut_str,
            "parent": "TRYP_BOVIN",
        }),
    )?;
    assert!(with_parent["chains"][0].is_object());
    assert!(
        with_parent["chains"][0]["epistasis"].is_object() || with_parent["skipped"].is_array(),
        "parent must trigger evolutionary/epistasis path"
    );

    // 2. Empty sequence + raw-sequence `parent` + `scan_mutagenesis_span` succeeds cleanly.
    let dms_parent = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "parent": seq_str,
            "scan_mutagenesis_span": { "start": 1, "end": 8 },
        }),
    )?;
    assert!(dms_parent["chains"][0].is_object());

    // 3. RM-168: `parent` accession + `mutations` shorthand evaluates and ranks cleanly over MCP!
    let wt3 = seq_str.as_bytes()[2] as char;
    let alt3 = if wt3 == 'W' { 'G' } else { 'W' };
    let mut_res = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "parent": "TRYP_BOVIN",
            "mutations": [format!("V01={wt3}3{alt3}")],
        }),
    )?;
    assert_eq!(
        mut_res["batch_leaderboard"].as_array().map(Vec::len),
        Some(1)
    );
    assert_eq!(
        mut_res["batch_leaderboard"][0]["construct_label"].as_str(),
        Some("V01")
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// RM-122 Wave 5: MCP Audit Wire Budget, Drilldown & Compaction Property Suite
// ---------------------------------------------------------------------------

struct McpAuditPropFixture {
    _tmp: tempfile::TempDir,
    reader: std::sync::Arc<
        pvault_storage::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>,
    >,
    p3d: std::sync::Arc<
        pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    >,
    seq_str: String,
}

static MCP_AUDIT_PROP_FIXTURE: std::sync::OnceLock<McpAuditPropFixture> =
    std::sync::OnceLock::new();

fn mcp_audit_prop_fixture() -> &'static McpAuditPropFixture {
    MCP_AUDIT_PROP_FIXTURE.get_or_init(|| {
        let (tmp, reader, p3d, seq_str) =
            build_rca_trypsin_fixture().expect("build trypsin fixture");
        McpAuditPropFixture {
            _tmp: tmp,
            reader,
            p3d,
            seq_str,
        }
    })
}

fn verify_mcp_audit_response_and_drilldowns(
    mcp: &mut crate::McpServer<pvault_storage::backend::LocalMmapStorage>,
    resp: &serde_json::Value,
    expect_batch: bool,
) -> Result<(), String> {
    let raw_bytes = serde_json::to_string(resp)
        .map_err(|e| format!("serialize resp: {e}"))?
        .len();
    let is_spilled = resp.get("summary_reason").is_some();
    if is_spilled {
        if raw_bytes > crate::MAX_MCP_AUDIT_SUMMARY_BYTES {
            return Err(format!(
                "spilled executive summary {raw_bytes} B > {} B",
                crate::MAX_MCP_AUDIT_SUMMARY_BYTES
            ));
        }
        let drill_map = resp
            .get("drill_down")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "spilled summary missing drill_down map".to_owned())?;
        for u in drill_map.values() {
            let raw_uri = u
                .as_str()
                .ok_or_else(|| "drill_down value not string".to_owned())?;
            let concrete_uri = raw_uri.replace("{chain_id}", "1");
            let read_raw = mcp
                .handle_jsonrpc(crate::JsonRpcRequest {
                    jsonrpc: "2.0".to_owned(),
                    id: serde_json::json!("prop-drill"),
                    method: "resources/read".to_owned(),
                    params: serde_json::json!({ "uri": concrete_uri }),
                })
                .map_err(|e| format!("resources/read({concrete_uri}) failed: {e}"))?;
            let read_rpc: serde_json::Value = serde_json::from_str(&read_raw)
                .map_err(|e| format!("parse rpc({concrete_uri}): {e}"))?;
            if let Some(err) = read_rpc.get("error") {
                return Err(format!(
                    "resources/read({concrete_uri}) returned error: {err}"
                ));
            }
            let text = read_rpc["result"]["contents"][0]["text"]
                .as_str()
                .ok_or_else(|| format!("missing text content for {concrete_uri}"))?;
            if concrete_uri.contains("/leaderboard") {
                let parsed: serde_json::Value = serde_json::from_str(text)
                    .map_err(|e| format!("parse /leaderboard JSON: {e}"))?;
                if parsed.get("batch_leaderboard_meta").is_none() {
                    return Err(format!(
                        "/leaderboard resource missing hoisted batch_leaderboard_meta: {parsed}"
                    ));
                }
                if let Some(rows) = parsed.get("batch_leaderboard").and_then(|v| v.as_array()) {
                    for row in rows {
                        if let Some(site) = row.get("site").and_then(|v| v.as_str())
                            && site.len() > 128
                        {
                            return Err(format!("leaderboard site > 128 B: {site}"));
                        }
                    }
                }
            }
        }
        if expect_batch && resp.get("batch_leaderboard_meta").is_none() {
            return Err("spilled batch summary missing hoisted batch_leaderboard_meta".to_owned());
        }
    } else if raw_bytes > crate::compaction::MAX_MCP_CONSTRUCT_AUDIT_BYTES {
        return Err(format!(
            "inline audit response {raw_bytes} B > {} B ceiling",
            crate::compaction::MAX_MCP_CONSTRUCT_AUDIT_BYTES
        ));
    }
    Ok(())
}

proptest::proptest! {
    #![proptest_config(proptest::prelude::ProptestConfig::with_cases(16))]

    /// RM-122 Wave 5: verifies strict MCP wire budgets, lossless/spilled transitions,
    /// `drilldown_uris` resolution, `batch_leaderboard_meta` hoisting, and `site <= 128 B`.
    #[test]
    fn prop_mcp_audit_wire_budget_and_drilldowns(
        mode_batch in proptest::prelude::any::<bool>(),
        chain_count in 1usize..=6,
        batch_len in 1usize..=48,
        include_epistasis in proptest::prelude::any::<bool>(),
        emit_dna in proptest::prelude::any::<bool>(),
    ) {
        let fix = mcp_audit_prop_fixture();
        let mut mcp = crate::McpServer::with_shared(std::sync::Arc::clone(&fix.reader))
            .with_structure_vault(std::sync::Arc::clone(&fix.p3d));
        let args = if mode_batch {
            let wt = fix.seq_str.as_bytes();
            let mut muts = Vec::with_capacity(batch_len);
            for i in 0..batch_len {
                let pos1 = (i % (wt.len().min(20))) + 1;
                let from = wt[pos1 - 1] as char;
                let to = if from == 'A' { 'V' } else { 'A' };
                muts.push(format!("v{i:03}={from}{pos1}{to}"));
            }
            serde_json::json!({
                "parent": "TRYP_BOVIN",
                "mutations": muts,
                "include_epistasis": include_epistasis,
                "emit_dna": emit_dna,
            })
        } else {
            let fasta = (0..chain_count)
                .map(|i| format!(">chain_{i}\n{}", fix.seq_str))
                .collect::<Vec<_>>()
                .join("\n");
            serde_json::json!({
                "sequence": fasta,
                "include_epistasis": include_epistasis,
                "emit_dna": emit_dna,
            })
        };
        let call_res = mcp.call_tool("pvault_evaluate_construct", &args);
        if mode_batch && emit_dna {
            let err = call_res.expect_err("INV-W11-EMIT-DNA-FAILCLOSED-1: emit_dna + batch must fail closed");
            proptest::prop_assert!(
                err.to_string().contains("emit_dna"),
                "expected emit_dna validation error, got: {err}"
            );
            return Ok(());
        }
        let resp = call_res.expect("pvault_evaluate_construct succeeds");
        if let Err(msg) = verify_mcp_audit_response_and_drilldowns(&mut mcp, &resp, mode_batch) {
            proptest::prop_assert!(false, "{msg}");
        }
    }
}

#[test]
fn regression_mcp_q60_dna_inline_compaction_max_chains_and_tools_list_budget() -> anyhow::Result<()>
{
    let fix = mcp_audit_prop_fixture();
    let mut mcp = crate::McpServer::with_shared(std::sync::Arc::clone(&fix.reader))
        .with_structure_vault(std::sync::Arc::clone(&fix.p3d));

    // 1. Q*60 (183 bp, high edit count) with emit_dna=true fits <= 8 KiB inline or spills to
    //    <= 6 KiB Executive Summary with full 183 bp DNA accessible via @a_xxxx/dna drill-down.
    let q60 = "Q".repeat(60);
    let q60_res = mcp.call_tool(
        "pvault_evaluate_construct",
        &serde_json::json!({
            "sequence": q60,
            "host": "e_coli",
            "emit_dna": true,
        }),
    )?;
    let q60_bytes = serde_json::to_string(&q60_res)?.len();
    assert!(
        q60_bytes <= crate::compaction::MAX_MCP_CONSTRUCT_AUDIT_BYTES,
        "Q*60 DNA response exceeded 8 KiB: {q60_bytes} B"
    );
    let opt_dna = if let Some(inline_dna) =
        q60_res["dna"]["chains"][0]["optimization"]["optimized_dna"].as_str()
    {
        inline_dna.to_owned()
    } else {
        let handle = q60_res["report_handle"]
            .as_str()
            .expect("spilled Q*60 must carry report_handle");
        let dna_doc =
            read_mcp_resource_json_doc(&mut mcp, &format!("pvault://audit/@{handle}/dna"))?;
        dna_doc["dna"]["chains"][0]["optimization"]["optimized_dna"]
            .as_str()
            .expect("Q*60 183 bp optimized_dna must be present in /dna drill-down")
            .to_owned()
    };
    assert_eq!(opt_dna.len(), 183);

    // 2. 20-chain input truncates safely at MAX_AUDIT_CHAINS=16 and respects MCP wire budget
    let twenty_chains = (0..20)
        .map(|i| format!(">c{i}\n{}", fix.seq_str))
        .collect::<Vec<_>>()
        .join("\n");
    let multi_res = mcp.call_tool(
        "pvault_evaluate_construct",
        &serde_json::json!({ "sequence": twenty_chains }),
    )?;
    verify_mcp_audit_response_and_drilldowns(&mut mcp, &multi_res, false)
        .map_err(anyhow::Error::msg)?;

    // 3. 128-variant batch spills cleanly with valid /leaderboard drilldown & meta
    let wt = fix.seq_str.as_bytes();
    let mut muts_128 = Vec::with_capacity(128);
    for i in 0..128usize {
        let pos1 = (i % wt.len().min(20)) + 1;
        let from = wt[pos1 - 1] as char;
        let to = if from == 'G' { 'P' } else { 'G' };
        muts_128.push(format!("m{i:03}={from}{pos1}{to}"));
    }
    let batch128_res = mcp.call_tool(
        "pvault_evaluate_construct",
        &serde_json::json!({
            "parent": "TRYP_BOVIN",
            "mutations": muts_128,
            "include_epistasis": true,
        }),
    )?;
    verify_mcp_audit_response_and_drilldowns(&mut mcp, &batch128_res, true)
        .map_err(anyhow::Error::msg)?;
    Ok(())
}

#[test]
fn regression_mcp_tools_list_budget_and_stage0_error_propagation() -> anyhow::Result<()> {
    let fix = mcp_audit_prop_fixture();
    let mut mcp = crate::McpServer::with_shared(std::sync::Arc::clone(&fix.reader))
        .with_structure_vault(std::sync::Arc::clone(&fix.p3d));

    // 1. Verify stdio & HTTP tools/list budgets (< 9,728 B stdio, < 9,216 B HTTP)
    let stdio_bytes = serde_json::to_string(&crate::protocol::list_tools_payload_for_transport(
        crate::protocol::McpTransportKind::LocalStdio,
    ))?
    .len();
    let http_bytes = serde_json::to_string(&crate::protocol::list_tools_payload_for_transport(
        crate::protocol::McpTransportKind::RemoteHttp,
    ))?
    .len();
    assert!(
        stdio_bytes < crate::protocol::MAX_LEAN_STDIO_TOOLS_LIST_BYTES,
        "stdio tools/list {stdio_bytes} B >= {} B",
        crate::protocol::MAX_LEAN_STDIO_TOOLS_LIST_BYTES
    );
    assert!(
        http_bytes < crate::protocol::MAX_LEAN_HTTP_TOOLS_LIST_BYTES,
        "HTTP tools/list {http_bytes} B >= {} B",
        crate::protocol::MAX_LEAN_HTTP_TOOLS_LIST_BYTES
    );

    // 5. Stage-0 error message propagation on MCP (INV-AUDIT-ADT-TRUST-4): never swallow into generic fallback
    for (bad_args, expect_substr) in [
        (
            serde_json::json!({ "sequence": "Met-Asn-Ile-Phe-Glu-Met-Leu-Arg" }),
            "3-letter",
        ),
        (
            serde_json::json!({ "sequence": "ENSP00000269305" }),
            "accession",
        ),
        (
            serde_json::json!({ "sequence": fix.seq_str, "translate_dna": true }),
            "DNA",
        ),
    ] {
        let err = mcp
            .call_tool("pvault_evaluate_construct", &bad_args)
            .expect_err("invalid input must fail closed");
        let msg = err.to_string();
        assert!(
            !msg.contains(
                "sequence must contain at least one canonical amino acid or valid coding DNA ORF"
            ),
            "MCP must propagate exact Stage-0 message instead of generic fallback: {msg}"
        );
        assert!(
            msg.to_ascii_lowercase()
                .contains(&expect_substr.to_ascii_lowercase()),
            "expected '{expect_substr}' in Stage-0 error message, got: {msg}"
        );
    }
    Ok(())
}

#[test]
fn audit_ki12_handle_id_bijective_parsing_and_random_capability_policy() -> anyhow::Result<()> {
    use crate::handle_store::{AuditHandlePolicy, AuditReportHandleId, AuditReportStore};
    use pvault_core::types::{ByteBudget, ItemCountCeiling};
    use std::sync::Arc;

    // 1. Sequential vs 16-hex RandomCapability strict bijective partition (zero ambiguity).
    let seq = AuditReportHandleId::new(1).expect("seq 1");
    assert_eq!(seq.to_string(), "a_0001");
    assert_eq!("a_0001".parse::<AuditReportHandleId>()?, seq);
    assert_eq!("@a_0001".parse::<AuditReportHandleId>()?, seq);
    assert!(!seq.is_random_capability());

    let cap = AuditReportHandleId::new_random_from_u64(0x0000_0000_0000_0001).expect("cap 1");
    assert_eq!(cap.to_string(), "a_0000000000000001");
    assert_eq!("a_0000000000000001".parse::<AuditReportHandleId>()?, cap);
    assert_eq!("@a_0000000000000001".parse::<AuditReportHandleId>()?, cap);
    assert!(cap.is_random_capability());
    assert_ne!(seq, cap);

    let minted = AuditReportHandleId::mint_random().expect("mint random");
    let minted_s = minted.to_string();
    assert!(minted_s.starts_with("a_") && minted_s.len() == 18);
    assert_eq!(minted_s.parse::<AuditReportHandleId>()?, minted);

    assert!("a_0000".parse::<AuditReportHandleId>().is_err());
    assert!("a_0000000000000000".parse::<AuditReportHandleId>().is_err());
    assert!(
        "a_1234567890abcdef0"
            .parse::<AuditReportHandleId>()
            .is_err()
    );
    assert!("a_zzzz".parse::<AuditReportHandleId>().is_err());

    // 2. RandomCapability policy rejects Sequential probes fail-closed and enforces pre-eviction
    //    max_bytes check so oversized entries never evict live handles.
    let mut store =
        AuditReportStore::with_limits(ItemCountCeiling::new_const(4), ByteBudget::new_const(512));
    let h_seq = store
        .insert_with_policy(
            AuditHandlePolicy::Enabled,
            Some("v".to_owned()),
            None,
            1,
            Arc::from(r#"{"k":1}"#),
        )
        .expect("seq insert");
    let h_cap = store
        .insert_with_policy(
            AuditHandlePolicy::RandomCapability,
            Some("v".to_owned()),
            None,
            1,
            Arc::from(r#"{"k":2}"#),
        )
        .expect("cap insert");
    assert!(h_cap.is_random_capability());
    assert!(
        store
            .get_with_policy(AuditHandlePolicy::RandomCapability, h_cap)
            .is_some()
    );
    assert!(
        store
            .get_with_policy(AuditHandlePolicy::RandomCapability, h_seq)
            .is_none(),
        "RandomCapability policy must reject Sequential handle probes fail-closed"
    );
    assert!(
        store
            .get_with_policy(AuditHandlePolicy::Disabled, h_cap)
            .is_none(),
        "Disabled policy must reject all reads"
    );

    // Oversized entry (> 512 B) must return None WITHOUT evicting h_seq or h_cap!
    let huge = "x".repeat(600);
    assert!(
        store
            .insert_with_policy(
                AuditHandlePolicy::RandomCapability,
                Some("v".to_owned()),
                None,
                1,
                Arc::from(huge),
            )
            .is_none()
    );
    assert_eq!(store.len(), 2);
    assert!(
        store
            .get_with_policy(AuditHandlePolicy::Enabled, h_seq)
            .is_some()
    );
    assert!(
        store
            .get_with_policy(AuditHandlePolicy::RandomCapability, h_cap)
            .is_some()
    );
    Ok(())
}

#[test]
fn audit_ki12_default_mcp_inline_trim_omits_chain_passed_and_unrequested_epistasis_preserving_raw()
-> anyhow::Result<()> {
    let fix = mcp_audit_prop_fixture();
    let mut mcp = crate::McpServer::with_shared(std::sync::Arc::clone(&fix.reader))
        .with_structure_vault(std::sync::Arc::clone(&fix.p3d))
        .with_audit_handle_policy(crate::AuditHandlePolicy::RandomCapability);

    // 1. Default single-protein call (include_epistasis omitted): omits chains[].epistasis and
    //    checks.chain_passed inline while fitting <= 8,192 B and keeping checks.skipped intact.
    let single_val = mcp.call_tool(
        "pvault_evaluate_construct",
        &serde_json::json!({ "sequence": fix.seq_str }),
    )?;
    let single_bytes = serde_json::to_string(&single_val)?.len();
    assert!(
        single_bytes <= crate::MAX_MCP_CONSTRUCT_AUDIT_BYTES,
        "Default single-protein MCP payload ({single_bytes} B) exceeded 8 KiB"
    );
    assert!(
        single_val["chains"][0].get("epistasis").is_none(),
        "Unrequested chains[].epistasis must be omitted on default MCP call"
    );
    assert!(
        single_val.get("checks").is_none() && single_val.get("status").is_none(),
        "Retired checks and status must be absent on MCP inline call"
    );

    // 2. Compact 5-variant batch call: fits <= 8,192 B with compact parent chain inline AND
    //    mints a working RandomCapability @a_<16-hex> handle whose /chain/1 retains full parent!
    let mut muts_5 = Vec::with_capacity(5);
    for (i, &wt_b) in fix.seq_str.as_bytes().iter().enumerate().take(5) {
        let pos1 = i + 1;
        let from = char::from(wt_b);
        let to = if from == 'A' { 'V' } else { 'A' };
        muts_5.push(format!("V{:02}={from}{pos1}{to}", i + 1));
    }
    let batch_val = mcp.call_tool(
        "pvault_evaluate_construct",
        &serde_json::json!({
            "parent": "TRYP_BOVIN",
            "mutations": muts_5,
        }),
    )?;
    let batch_bytes = serde_json::to_string(&batch_val)?.len();
    assert!(
        batch_bytes <= crate::MAX_MCP_CONSTRUCT_AUDIT_BYTES,
        "5-variant batch MCP payload ({batch_bytes} B) exceeded 8 KiB"
    );
    assert!(
        batch_val["chains"][0].get("epistasis").is_none(),
        "Unrequested batch chains[].epistasis must be omitted inline"
    );
    let handle = batch_val["report_handle"]
        .as_str()
        .expect("compacted batch inline must expose @a_<16-hex> recovery handle");
    assert!(handle.starts_with("a_") && handle.len() == 18);

    // Drill-down on the minted @a_<16-hex> handle recovers the full untrimmed parent chain!
    let drill_raw = mcp.handle_jsonrpc(crate::JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: serde_json::json!(99),
        method: "resources/read".to_owned(),
        params: serde_json::json!({ "uri": format!("pvault://audit/@{handle}/chain/1") }),
    })?;
    let drill_rpc: serde_json::Value = serde_json::from_str(&drill_raw)?;
    assert!(drill_rpc.get("error").is_none(), "drill error: {drill_rpc}");
    let chain_doc: serde_json::Value = serde_json::from_str(
        drill_rpc["result"]["contents"][0]["text"]
            .as_str()
            .expect("chain text"),
    )?;
    assert!(
        chain_doc["chain"].get("buffer_audit").is_some(),
        "Spilled /chain/1 must preserve full untrimmed parent buffer_audit"
    );
    Ok(())
}

#[test]
fn test_constellation_schema_example_drift_guard_both_transports() {
    for transport in [
        crate::McpTransportKind::RemoteHttp,
        crate::McpTransportKind::LocalStdio,
    ] {
        let payload = crate::protocol::list_tools_payload_for_transport(transport);
        let tools = payload["tools"].as_array().expect("tools array");
        let measure = tools
            .iter()
            .find(|t| t["name"].as_str() == Some("pvault_measure_3d_geometry"))
            .expect("pvault_measure_3d_geometry schema");
        let desc = measure["inputSchema"]["properties"]["constellation"]["description"]
            .as_str()
            .expect("constellation description");
        assert!(
            !desc.contains(":ca") && !desc.contains("H-D-S:4.5,6.0"),
            "stale broken constellation syntax found in {transport:?}: {desc}"
        );
        // Extract the example after "e.g. '" up to the closing "'".
        let (_, rest) = desc
            .split_once("e.g. '")
            .expect("constellation description must include e.g. '...' example");
        let (example, _) = rest
            .split_once('\'')
            .expect("constellation example must be single-quoted");
        pvault_3d::constellation::ConstellationSpec::parse(example).unwrap_or_else(|e| {
            panic!("schema example '{example}' in {transport:?} failed to parse: {e}")
        });
    }
}

fn build_cross_tool_contracts_server(
    tmp: &tempfile::TempDir,
) -> anyhow::Result<crate::McpServer<pvault_storage::backend::LocalMmapStorage>> {
    use pvault_core::types::{TopologyMode, VaultEntityKind};
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    // 20-aa realistic sequence containing Trp/Tyr for non-zero a280_01pct.
    let seq_a = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
    let seq_b = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKM";
    let sto_sp = format!(
        "# STOCKHOLM 1.0\n#=GF ID CarbAnhyd\n#=GF AC SP00001\nsp|P00918|CAH2_HUMAN {seq_a}\nsp|P00919|CAH3_HUMAN {seq_b}\n//\n"
    );
    let sto_pf = format!(
        "# STOCKHOLM 1.0\n#=GF ID Carb_anhydrase\n#=GF AC PF00194.25\nP00918/1-30 {seq_a}\nQ99999/1-30 {seq_b}\n//\n"
    );
    let sp_path = tmp.path().join("sprot.pvault");
    let pf_path = tmp.path().join("pfam.pvault");

    let mut w_sp = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(Cursor::new(sto_sp.as_bytes()), |c| w_sp.add_cluster(c))?;
    w_sp.finish(&sp_path)?;

    let mut w_pf =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(sto_pf.as_bytes()), |c| w_pf.add_cluster(c))?;
    w_pf.finish(&pf_path)?;

    let p3d_path = write_demo_p3d_fixture(tmp.path(), "1N8Z_B")?;
    let p3d = Arc::new(pvault_storage::p3d::StructureVaultReader::open(
        pvault_storage::p3d::LocalP3dMmapStorage::open(&p3d_path)?,
    )?);

    let r_sp = Arc::new(VaultReader::open(LocalMmapStorage::open(&sp_path)?)?);
    let r_pf = Arc::new(VaultReader::open(LocalMmapStorage::open(&pf_path)?)?);
    let svc_sp = VaultService::new(Arc::clone(&r_sp)).with_structure_vault(Arc::clone(&p3d));
    let svc_pf = VaultService::new(Arc::clone(&r_pf)).with_structure_vault(Arc::clone(&p3d));

    Ok(crate::McpServer::with_shared(Arc::clone(&r_sp))
        .with_default_vault_name("sprot")
        .with_structure_vault(p3d)
        .with_named_vault("sprot", svc_sp)
        .with_named_vault("pfam", svc_pf)
        .with_vault_group("all", vec!["sprot".to_owned(), "pfam".to_owned()])
        .with_vault_group("only_sp", vec!["sprot".to_owned()]))
}

#[test]
fn test_cross_tool_overview_domain_arch_guard_homolog_accession_and_a280_01pct()
-> anyhow::Result<()> {
    use serde_json::json;

    let tmp = tempfile::tempdir()?;
    let mut mcp = build_cross_tool_contracts_server(&tmp)?;

    // Item 3: vault_overview(vault="all") returns group aggregate + members with deduplicated .p3d conformations.
    let ov_all = mcp.call_tool("pvault_vault_overview", &json!({ "vault": "all" }))?;
    assert!(serde_json::to_string(&ov_all)?.len() < crate::MAX_MCP_RESPONSE_BYTES);
    assert_eq!(ov_all["vault_group"].as_str(), Some("all"));
    assert_eq!(ov_all["aggregate"]["total_sequences"].as_u64(), Some(4));
    assert_eq!(ov_all["aggregate"]["total_clusters"].as_u64(), Some(2));
    assert_eq!(ov_all["aggregate"]["total_conformations"].as_u64(), Some(1));
    assert_eq!(ov_all["members"].as_array().map(Vec::len), Some(2));

    // Single-vault overview remains unchanged.
    let ov_sp = mcp.call_tool("pvault_vault_overview", &json!({ "vault": "sprot" }))?;
    assert!(ov_sp.get("vault_group").is_none());
    assert_eq!(ov_sp["total_sequences"].as_u64(), Some(2));

    // Item 5: homolog_align auto-resolves bare UniProt stem ("P00918"), PDB chain ("1N8Z_B"), and raw AA.
    let h_stem = mcp.call_tool(
        "pvault_search_homologs",
        &json!({ "vault": "sprot", "mode": "homolog_align", "query": "P00918", "min_pct_id": 20 }),
    )?;
    assert!(
        h_stem["handle_id"]
            .as_str()
            .is_some_and(|h| h.starts_with("@h_"))
    );
    assert!(
        h_stem["resolved_query_accession"]
            .as_str()
            .is_some_and(|a| a.contains("P00918"))
    );
    let h_pdb = mcp.call_tool(
        "pvault_search_homologs",
        &json!({ "vault": "sprot", "mode": "homolog_align", "query": "1N8Z_B", "min_pct_id": 20 }),
    )?;
    assert_eq!(h_pdb["resolved_query_accession"].as_str(), Some("1N8Z_B"));

    let bad_q = mcp
        .call_tool(
            "pvault_search_homologs",
            &json!({ "vault": "sprot", "mode": "homolog_align", "query": "NOT_AN_ACC_999" }),
        )
        .expect_err("unknown non-AA non-accession token must fail cleanly");
    assert!(bad_q.to_string().contains("did not match any accession"));

    // Item 7: domain_architecture rejects Pfam family IDs with actionable hint.
    let pfam_err = mcp
        .call_tool(
            "pvault_lookup_accession",
            &json!({ "mode": "domain_architecture", "query": "PF00194" }),
        )
        .expect_err("Pfam ID must be rejected in domain_architecture");
    let pfam_msg = pfam_err.to_string();
    assert!(pfam_msg.contains("PF00194") && pfam_msg.contains("pvault_query"));

    // Item 8: canonical `a280_01pct` works; legacy `a280` / `a280_desc` fail closed.
    let q_ok = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM sprot WHERE a280_01pct >= 0.1 ORDER BY a280_01pct DESC SELECT accession, a280_01pct" }),
    )?;
    assert_eq!(q_ok["matched_seq_count"].as_u64(), Some(2));
    assert!(q_ok["records"][0]["a280_01pct"].is_number());
    assert!(q_ok["records"][0].get("a280").is_none());
    let lk_sp = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "sprot", "query": "P00918" }),
    )?;
    assert!(lk_sp["matches"][0]["biophysics"]["a280_01pct"].is_number());
    assert!(lk_sp["matches"][0]["biophysics"].get("a280").is_none());
    assert!(
        mcp.call_tool(
            "pvault_query",
            &json!({ "query": "FROM sprot WHERE a280 >= 0.1" })
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn test_cross_tool_federated_handles_fail_closed_and_artifact_resources() -> anyhow::Result<()> {
    use serde_json::json;

    let tmp = tempfile::tempdir()?;
    let mut mcp = build_cross_tool_contracts_server(&tmp)?;

    // Item 6: lookup_accession(vault="all") mints a wire "@h_..." handle preferring FullLengthProtein ("sprot").
    let lk_all = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "all", "query": "P00918" }),
    )?;
    let lk_h = lk_all["handle_id"]
        .as_str()
        .expect("federated lookup_accession must mint handle_id")
        .to_owned();
    assert!(lk_h.starts_with("@h_"), "expected leading '@': {lk_h}");
    assert_eq!(lk_all["handle_vault"].as_str(), Some("sprot"));

    // Federated `FROM all WHERE @h_...` narrows cleanly to handle's concrete vault ("sprot").
    let q_all = mcp.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM all WHERE {lk_h}") }),
    )?;
    assert_eq!(q_all["vault"].as_str(), Some("sprot"));
    assert_eq!(q_all["matched_seq_count"].as_u64(), Some(1));

    // Item 2: Non-default-vault handle in materialize_msa(target="@h_...", where="len >= 10") with vault omitted
    // routes via handle_hint first (no false cross-vault mismatch with default "sprot").
    let q_pf = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM pfam WHERE len >= 10" }),
    )?;
    let pf_h = q_pf["handle_id"].as_str().expect("pfam handle").to_owned();
    let msa_pf = mcp.call_tool(
        "pvault_materialize_msa",
        &json!({ "target": pf_h, "where": "len >= 10" }),
    )?;
    assert!(msa_pf["sequences_written"].as_u64().unwrap_or(0) >= 1);
    let art_uri = msa_pf["artifact_uri"]
        .as_str()
        .expect("materialize_msa must expose artifact_uri")
        .to_owned();
    assert!(art_uri.starts_with("pvault://artifact/r_0001?"));

    // Item 2: Missing handle NEVER falls through to family lookup.
    let miss_err = mcp
        .call_tool("pvault_materialize_msa", &json!({ "target": "@h_9999" }))
        .expect_err("unknown handle must fail closed");
    let miss_msg = miss_err.to_string();
    assert!(
        !miss_msg.contains("Unknown family accession"),
        "handle fell through to family lookup: {miss_msg}"
    );

    // Pre-optimizer fail-closed guards on contradictory conjunction and out-of-group handle.
    assert!(
        mcp.call_tool(
            "pvault_query",
            &json!({ "query": "FROM all WHERE (len > 100 AND len < 50) AND @h_9999" }),
        )
        .is_err()
    );
    assert!(
        mcp.call_tool(
            "pvault_query",
            &json!({ "query": format!("FROM only_sp WHERE {pf_h}") }),
        )
        .is_err()
    );
    assert!(
        mcp.call_tool(
            "pvault_query",
            &json!({ "query": format!("FROM all WHERE {lk_h} OR {pf_h}") }),
        )
        .is_err()
    );

    // Item 4: Pure-MCP resources/read on artifact_uri returns valid paged .a3m text <= 16,383 B.
    let rd_raw = mcp.handle_jsonrpc(crate::JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(77),
        method: "resources/read".to_owned(),
        params: json!({ "uri": art_uri }),
    })?;
    let rd_val: serde_json::Value = serde_json::from_str(&rd_raw)?;
    assert!(
        rd_val.get("error").is_none(),
        "artifact read failed: {rd_val}"
    );
    let art_text = rd_val["result"]["contents"][0]["text"]
        .as_str()
        .expect("artifact JSON text");
    assert!(art_text.len() <= crate::MAX_MCP_AUDIT_RESOURCE_BYTES);
    let art_doc: serde_json::Value = serde_json::from_str(art_text)?;
    assert!(
        art_doc["text"]
            .as_str()
            .is_some_and(|t| t.starts_with('>') && t.contains("P00918/1-30")),
        "expected pfam .a3m text in artifact_uri: {art_doc}"
    );
    Ok(())
}

#[test]
fn test_inspect_cluster_exposes_spatial_conservation_structure_accession() -> anyhow::Result<()> {
    let fix = mcp_audit_prop_fixture();
    let mut mcp = crate::McpServer::with_shared(std::sync::Arc::clone(&fix.reader))
        .with_structure_vault(std::sync::Arc::clone(&fix.p3d));
    let insp = mcp.call_tool(
        "pvault_inspect_cluster",
        &serde_json::json!({ "target": 0, "slice_subclade": true }),
    )?;
    assert!(
        insp["handle_id"]
            .as_str()
            .is_some_and(|h| h.starts_with("@h_")),
        "slice_subclade must mint wire @h_ handle"
    );
    assert!(
        insp["artifact_uri"]
            .as_str()
            .is_some_and(|u| u.starts_with("pvault://artifact/r_")),
        "slice_subclade must mint pvault://artifact/ URI"
    );
    let struct_acc = insp
        .pointer("/spatial_conservation/structure_accession")
        .and_then(serde_json::Value::as_str);
    assert!(
        struct_acc.is_some_and(|s| !s.is_empty()),
        "spatial_conservation.structure_accession must be populated when 3D structure resolves: {insp}"
    );
    Ok(())
}

#[test]
fn test_mcp_chainsaw_include_rescue_rejected_and_charge_curve_stripped() -> anyhow::Result<()> {
    let fix = mcp_audit_prop_fixture();
    let mut mcp = crate::McpServer::with_shared(std::sync::Arc::clone(&fix.reader))
        .with_structure_vault(std::sync::Arc::clone(&fix.p3d));

    // 1. MCP rejects retired `include_rescue` with a non-REST migration hint
    let err = mcp
        .call_tool(
            "pvault_evaluate_construct",
            &serde_json::json!({
                "sequence": fix.seq_str,
                "include_rescue": true,
            }),
        )
        .expect_err("MCP must reject retired include_rescue");
    let err_msg = err.to_string();
    assert!(
        err_msg.contains("include_rescue")
            && err_msg.contains("removed")
            && !err_msg.contains("REST"),
        "expected non-REST removal hint mentioning include_rescue, got: {err_msg}"
    );

    // 2. Item 25 + 10 + 21 + 24: MCP evaluate_construct wire output omits charge_curve_ph55_95,
    //    backup_orthologs, fasta_snippet, and n_to_c_charge_dipole_1d unconditionally.
    let resp = mcp.call_tool(
        "pvault_evaluate_construct",
        &serde_json::json!({
            "sequence": fix.seq_str,
        }),
    )?;
    let wire = serde_json::to_string(&resp)?;
    for forbidden in [
        "charge_curve_ph55_95",
        "backup_orthologs",
        "fasta_snippet",
        "n_to_c_charge_dipole_1d",
        "PROSS_RESCUE_SKIPPED",
    ] {
        assert!(
            !wire.contains(forbidden),
            "MCP evaluate_construct wire payload must omit '{forbidden}'"
        );
    }
    if let Some(skipped_arr) = resp["skipped"].as_array() {
        assert_eq!(
            resp["skipped_count"].as_u64(),
            Some(skipped_arr.len() as u64),
            "MCP inline skipped_count must match skipped.len()"
        );
    }
    Ok(())
}

#[test]
fn test_lane_a_mcp_materialize_msa_guards_and_lookup_omission() -> anyhow::Result<()> {
    use pvault_core::types::{TopologyMode, VaultEntityKind};
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::json;
    use std::io::Cursor;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let seq_a = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
    let seq_b = "MNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let sto_pf = format!(
        "# STOCKHOLM 1.0\n#=GF ID DOM1\n#=GF AC PF13738.1\nsp|Q8IWF2|FXRD2_HUMAN/34-63 {seq_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID DOM2\n#=GF AC PF32047.1\nsp|Q8IWF2|FXRD2_HUMAN/401-430 {seq_b}\n//\n"
    );
    let sto_sp = format!(
        "# STOCKHOLM 1.0\n#=GF ID FXRD2\n#=GF AC SP00001\nsp|Q8IWF2|FXRD2_HUMAN {seq_a}{seq_b}\n//\n"
    );
    let pf_path = tmp.path().join("pfam.pvault");
    let sp_path = tmp.path().join("sprot.pvault");
    let mut w_pf =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(sto_pf.as_bytes()), |c| w_pf.add_cluster(c))?;
    w_pf.finish(&pf_path)?;
    let mut w_sp = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(Cursor::new(sto_sp.as_bytes()), |c| w_sp.add_cluster(c))?;
    w_sp.finish(&sp_path)?;

    let r_pf = Arc::new(VaultReader::open(LocalMmapStorage::open(&pf_path)?)?);
    let r_sp = Arc::new(VaultReader::open(LocalMmapStorage::open(&sp_path)?)?);
    let mut mcp = crate::McpServer::with_shared(Arc::clone(&r_sp))
        .with_default_vault_name("sprot")
        .with_named_vault("sprot", VaultService::new(Arc::clone(&r_sp)))
        .with_named_vault("pfam", VaultService::new(Arc::clone(&r_pf)))
        .with_vault_group("all", vec!["sprot".to_owned(), "pfam".to_owned()]);

    let bad_mode = mcp
        .call_tool(
            "pvault_materialize_msa",
            &json!({ "target": format!(">A\n{seq_a}\n"), "mode": "colabfold_msa" }),
        )
        .expect_err("invalid mode string must fail closed");
    assert!(bad_mode.to_string().contains("unpaired"));

    let q_multi = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM pfam WHERE len >= 10" }),
    )?;
    let multi_h = q_multi["handle_id"].as_str().expect("handle").to_owned();
    // E64: provenance-free multi-cluster union handle auto-anchors on cluster 0 and aligns the
    // >= 30%-ID secondary cluster via sequence_1d_gotoh (both sequences share 20/30 aa = 66% ID).
    let multi_msa = mcp.call_tool("pvault_materialize_msa", &json!({ "target": multi_h }))?;
    assert_eq!(
        multi_msa["alignment_basis"].as_str(),
        Some("union_anchored_cross_cluster_a3m")
    );
    assert_eq!(
        multi_msa["anchor_origin"].as_str(),
        Some("auto_largest_cluster")
    );
    assert_eq!(multi_msa["anchor_cluster_id"].as_u64(), Some(0));
    assert_eq!(multi_msa["cluster_count"].as_u64(), Some(2));
    assert!(multi_msa["abstained_clusters"].is_null());

    let lk_pf = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "pfam", "query": "Q8IWF2" }),
    )?;
    assert_eq!(lk_pf["additional_domains_omitted"], json!(1));
    assert!(
        lk_pf["hint"]
            .as_str()
            .is_some_and(|h| h.contains("mode='domain_architecture'"))
    );

    let lk_all = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "all", "query": "Q8IWF2" }),
    )?;
    assert_eq!(lk_all["additional_domains_omitted"], json!(1));
    assert!(lk_all["hint"].as_str().is_some_and(|h| h.contains("pfam")));

    let export_path = tmp.path().join("q8iwf2.tsv");
    let lk_exp = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({
            "vault": "all",
            "query": "Q8IWF2",
            "output_path": export_path.to_string_lossy()
        }),
    )?;
    assert_eq!(lk_exp["additional_domains_omitted"], json!(1));
    assert!(lk_exp["hint"].as_str().is_some());
    Ok(())
}

#[test]
fn test_lane_a_mcp_under_budget_evaluate_construct_emits_drilldown() -> anyhow::Result<()> {
    use serde_json::json;
    use std::sync::Arc;

    let fix = mcp_audit_prop_fixture();
    let mut mcp_audit = crate::McpServer::with_shared(Arc::clone(&fix.reader))
        .with_structure_vault(Arc::clone(&fix.p3d));
    let wt1 = fix.seq_str.chars().next().expect("wt1");
    let to1 = if wt1 == 'A' { 'V' } else { 'A' };
    let mut_resp = mcp_audit.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "parent": fix.seq_str,
            "mutations": [format!("V01={wt1}1{to1}")],
        }),
    )?;
    let handle = mut_resp["report_handle"]
        .as_str()
        .expect("compact batch call must emit report_handle");
    let drill = mut_resp["drill_down"]
        .as_object()
        .expect("under-budget report_handle response must include drill_down");
    assert_eq!(
        drill.get("raw").and_then(serde_json::Value::as_str),
        Some(format!("pvault://audit/@{handle}/raw?offset=0").as_str())
    );
    let raw_bytes = serde_json::to_vec(&mut_resp)?.len();
    assert!(
        raw_bytes <= crate::MAX_MCP_CONSTRUCT_AUDIT_BYTES,
        "inline response with drill_down exceeded 8 KiB: {raw_bytes}"
    );
    Ok(())
}

const LANE_E_SEQ_SP: &str = concat!(
    "MKALIVLGLVLLSVTVQGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRW",
    "WCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"
);

fn build_lane_e_mcp_fixture(
    dir: &std::path::Path,
) -> anyhow::Result<crate::McpServer<pvault_storage::backend::LocalMmapStorage>> {
    use crate::McpServer;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence_with_gaps;
    use pvault_core::types::{
        CanonicalSpan0, ExperimentalResolution, Residue, StructureSource, TaxId, TopologyMode,
        VaultEntityKind,
    };
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::{CuratedSignalPeptideMode, VaultWriter};
    use pvault_test_utils::parse_stockholm_stream;
    use std::f32::consts::PI;
    use std::io::Cursor;
    use std::sync::Arc;

    let residues: Vec<Residue> = LANE_E_SEQ_SP
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();

    let sprot_path = dir.join("sprot.pvault");
    let sto_sp = format!(
        "# STOCKHOLM 1.0\n#=GF ID LYSC_CUR\n#=GF AC PF00062.1\n#=GS sp|Q8IWF2|LYSC_HUMAN DE TaxID=9606 Lysozyme [SIGNAL=1..18]\nsp|Q8IWF2|LYSC_HUMAN {LANE_E_SEQ_SP}\n//\n"
    );
    let mut w_sp = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein)
        .with_curated_signal_peptide_mode(CuratedSignalPeptideMode::SwissProtFtSignal);
    parse_stockholm_stream(Cursor::new(sto_sp.as_bytes()), |c| w_sp.add_cluster(c))?;
    w_sp.finish(&sprot_path)?;
    let r_sp = Arc::new(VaultReader::open(LocalMmapStorage::open(&sprot_path)?)?);

    let uniref_path = dir.join("uniref.pvault");
    let sto_ur = format!(
        "# STOCKHOLM 1.0\n#=GF ID UNIREF_CL\n#=GF AC UR00001\n#=GS UniRef100_Q8IWF2 DE TaxID=9606 Lysozyme\nUniRef100_Q8IWF2 {LANE_E_SEQ_SP}\n//\n"
    );
    let mut w_ur = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(Cursor::new(sto_ur.as_bytes()), |c| w_ur.add_cluster(c))?;
    w_ur.finish(&uniref_path)?;
    let r_ur = Arc::new(VaultReader::open(LocalMmapStorage::open(&uniref_path)?)?);

    let pfam_path = dir.join("pfam_a.pvault");
    let dom1 = &LANE_E_SEQ_SP[..60];
    let dom2 = &LANE_E_SEQ_SP[60..120];
    let sto_pf = format!(
        "# STOCKHOLM 1.0\n#=GF ID DomA\n#=GF AC PF00001.1\nQ8IWF2/1-60 {dom1}\n//\n# STOCKHOLM 1.0\n#=GF ID DomB\n#=GF AC PF00002.1\nQ8IWF2/61-120 {dom2}\n//\n"
    );
    let mut w_pf =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(sto_pf.as_bytes()), |c| w_pf.add_cluster(c))?;
    w_pf.finish(&pfam_path)?;
    let r_pf = Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?);

    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); residues.len()];
    let atoms = synthesize_ideal_backbone(&residues, &angles);
    let states_3di = extract_3di_sequence_with_gaps(&atoms, &[]);
    let p3d_path = dir.join("lane_e.p3d");
    let mut pw = StructureVaultWriter::new();
    for (acc, res_h) in [("1REX_A", 183_u16), ("2REX_A", 290_u16)] {
        let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
        pw.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: Some("Q8IWF2".to_owned()),
            description: format!("test {acc}"),
            tax_id: TaxId::new(9606),
            residues: residues.clone(),
            span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len())?).unwrap(),
            resolution: ExperimentalResolution::from_hundredths(res_h),
            source: StructureSource::WwPdb,
            col0_quality_q: 20,
            col1_worst_quality_q: 30,
            states_3di: states_3di.clone(),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);

    Ok(McpServer::with_shared(Arc::clone(&r_sp))
        .with_named_vault(
            "sprot",
            pvault_query::service::VaultService::new(Arc::clone(&r_sp))
                .with_structure_vault(Arc::clone(&p3d)),
        )
        .with_named_vault(
            "uniref",
            pvault_query::service::VaultService::new(Arc::clone(&r_ur))
                .with_structure_vault(Arc::clone(&p3d)),
        )
        .with_named_vault(
            "pfam_a",
            pvault_query::service::VaultService::new(Arc::clone(&r_pf))
                .with_structure_vault(Arc::clone(&p3d)),
        )
        .with_default_vault_name("sprot")
        .with_structure_vault(Arc::clone(&p3d)))
}

#[test]
fn test_lane_e_mcp_curated_sp_domain_arch_and_domain_slice_termini() -> anyhow::Result<()> {
    use serde_json::json;

    let tmp = tempfile::tempdir()?;
    let mut mcp = build_lane_e_mcp_fixture(tmp.path())?;

    // P0 #1: Curated sprot lookup emits has_signal_peptide + "curated"; uncurated uniref omits both
    let lk_sp = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "sprot", "query": "Q8IWF2", "mode": "exact" }),
    )?;
    assert_eq!(
        lk_sp["matches"][0]["biophysics"]["signal_peptide_provenance"].as_str(),
        Some("curated")
    );
    assert!(lk_sp["matches"][0]["biophysics"]["has_signal_peptide"].is_boolean());

    let lk_ur = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "uniref", "query": "UniRef100_Q8IWF2", "mode": "exact" }),
    )?;
    assert!(
        lk_ur["matches"][0]["biophysics"]["has_signal_peptide"].is_boolean(),
        "uncurated vault lookup must emit has_signal_peptide: {lk_ur}"
    );
    assert_eq!(
        lk_ur["matches"][0]["biophysics"]["signal_peptide_provenance"].as_str(),
        Some("predicted"),
        "uncurated vault lookup must emit signal_peptide_provenance='predicted': {lk_ur}"
    );

    // P1 #11c: DomainSlice inspect_cluster omits intact_n_term_count/intact_c_term_count
    let insp_pf = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "vault": "pfam_a", "target": 0 }),
    )?;
    assert!(insp_pf.get("intact_n_term_count").is_none());
    assert!(insp_pf.get("intact_c_term_count").is_none());
    let insp_sp = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "vault": "sprot", "target": 0 }),
    )?;
    assert!(insp_sp["intact_n_term_count"].is_u64());
    assert!(insp_sp["intact_c_term_count"].is_u64());

    // P1 #11d: domain_architecture with vault="all" scopes strictly to pfam_a + emits note
    let arch_all = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "all", "query": "Q8IWF2", "mode": "domain_architecture" }),
    )?;
    assert_eq!(arch_all["domain_count"].as_u64(), Some(2));
    assert!(
        arch_all["note"]
            .as_str()
            .is_some_and(|n| n.contains("pfam_a") && n.contains("sprot")),
        "domain_architecture(vault='all') must emit scoping note: {arch_all}"
    );
    let arch_sprot_only = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "sprot", "query": "Q8IWF2", "mode": "domain_architecture" }),
    )?;
    assert_eq!(arch_sprot_only["domain_count"].as_u64(), Some(0));
    assert!(arch_sprot_only.get("handle_id").is_none());
    assert!(arch_sprot_only["note"].is_string());
    Ok(())
}

#[test]
fn test_lane_e_mcp_structures_handles_clamping_resolution_coords_and_histograms()
-> anyhow::Result<()> {
    use serde_json::json;

    let tmp = tempfile::tempdir()?;
    let mut mcp = build_lane_e_mcp_fixture(tmp.path())?;

    // P1 #6, P1 #10a, P1 #11b: FROM structures mints non-null @h_xxxx on non-empty results, omits on empty, emits limit_clamped_from, rounds resolution
    let q_st = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM structures ORDER BY resolution_asc LIMIT 20" }),
    )?;
    assert!(
        q_st["handle_id"]
            .as_str()
            .is_some_and(|h| h.starts_with("@h_")),
        "non-empty FROM structures must mint a StructureOnly @h_xxxx handle: {q_st}"
    );
    let q_st_empty = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM structures WHERE accession = 'NO_SUCH_CHAIN_Z' LIMIT 4" }),
    )?;
    assert!(
        q_st_empty.get("handle_id").is_none(),
        "empty FROM structures must omit null handle_id: {q_st_empty}"
    );
    assert_eq!(q_st["limit"].as_u64(), Some(16));
    assert_eq!(q_st["limit_clamped_from"].as_u64(), Some(20));
    let chains = q_st["chains"].as_array().expect("chains");
    assert_eq!(
        serde_json::to_string(&chains[0]["resolution_angstroms"])?,
        "1.83"
    );
    assert_eq!(
        serde_json::to_string(&chains[1]["resolution_angstroms"])?,
        "2.9"
    );

    let q_unclamped = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM sprot LIMIT 8", "histograms": true }),
    )?;
    assert!(q_unclamped.get("limit_clamped_from").is_none());
    assert_eq!(
        q_unclamped["length_bucket_histogram"][1]["label"],
        "100-249"
    );
    assert_eq!(q_unclamped["length_bucket_histogram"][1]["count"], 1);

    // P2 #12 & P1 #6: search_homologs emits 1-based alignment coords; structural_3di omits matched_cluster_count & null handle_id
    let sh_1d = mcp.call_tool(
        "pvault_search_homologs",
        &json!({ "vault": "sprot", "mode": "homolog_align", "query": LANE_E_SEQ_SP, "min_pct_id": 20 }),
    )?;
    let hit_1d = &sh_1d["top_hits"][0];
    assert!(hit_1d["query_start"].as_u64().is_some_and(|v| v >= 1));
    assert!(hit_1d["query_end"].as_u64() >= hit_1d["query_start"].as_u64());
    assert!(hit_1d["target_start"].as_u64().is_some_and(|v| v >= 1));
    assert!(hit_1d["target_end"].as_u64() >= hit_1d["target_start"].as_u64());

    let sh_3di_fed = mcp.call_tool(
        "pvault_search_homologs",
        &json!({ "vault": "all", "mode": "structural_3di", "query": "1REX_A" }),
    )?;
    assert!(
        sh_3di_fed["handle_id"]
            .as_str()
            .is_some_and(|h| h.starts_with("@h_")),
        "single-p3d federated structural_3di must mint a StructureOnly @h_xxxx handle: {sh_3di_fed}"
    );
    assert!(
        sh_3di_fed.get("matched_cluster_count").is_none(),
        "structural_3di must omit matched_cluster_count: {sh_3di_fed}"
    );
    let hit_3di = &sh_3di_fed["top_hits"][0];
    assert!(hit_3di["query_start"].as_u64().is_some_and(|v| v >= 1));
    assert!(hit_3di["query_end"].as_u64() >= hit_3di["query_start"].as_u64());
    assert!(hit_3di["target_start"].as_u64().is_some_and(|v| v >= 1));
    assert!(hit_3di["target_end"].as_u64() >= hit_3di["target_start"].as_u64());
    assert_eq!(
        serde_json::to_string(&hit_3di["resolution_angstroms"])?,
        "1.83"
    );
    Ok(())
}

fn build_lane_g_mcp_fixture() -> anyhow::Result<(
    tempfile::TempDir,
    crate::McpServer<pvault_storage::backend::LocalMmapStorage>,
    String,
)> {
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let long_seq: String = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILS".repeat(8); // 304 aa (> 256)
    let short_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILS"; // 38 aa (<= 256)
    let padded_short = format!(
        "{short_seq}{}",
        "-".repeat(long_seq.len() - short_seq.len())
    );
    let sto1 = format!(
        "# STOCKHOLM 1.0\n#=GF ID LaneGFam\n#=GF AC PF90001.1\nLONG_1 {long_seq}\nLONG_CLONE_A {long_seq}\nLONG_CLONE_B {long_seq}\nSHORT_1 {padded_short}\n//\n"
    );
    let vp1 = tmp.path().join("sprot.pvault");
    let mut w1 =
        pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto1.as_bytes()), |c| w1.add_cluster(c))?;
    w1.finish(&vp1)?;
    let r1 = Arc::new(pvault_storage::reader::VaultReader::open(
        LocalMmapStorage::open(&vp1)?,
    )?);

    let sto2 =
        format!("# STOCKHOLM 1.0\n#=GF ID DomFam\n#=GF AC PF90002.1\nDOM_1 {short_seq}\n//\n");
    let vp2 = tmp.path().join("pfam.pvault");
    let mut w2 =
        pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto2.as_bytes()), |c| w2.add_cluster(c))?;
    w2.finish(&vp2)?;
    let r2 = Arc::new(pvault_storage::reader::VaultReader::open(
        LocalMmapStorage::open(&vp2)?,
    )?);

    let mcp = crate::McpServer::with_shared(Arc::clone(&r1))
        .with_named_vault(
            "sprot",
            pvault_query::service::VaultService::new(Arc::clone(&r1)),
        )
        .with_named_vault(
            "pfam",
            pvault_query::service::VaultService::new(Arc::clone(&r2)),
        )
        .with_default_vault_name("sprot");
    Ok((tmp, mcp, short_seq.to_owned()))
}

#[test]
fn lane_g_mcp_handle_hygiene_and_pdb_hint() -> anyhow::Result<()> {
    use serde_json::json;

    let (_tmp, mut mcp, short_seq) = build_lane_g_mcp_fixture()?;

    // 1. P2 #12: 0-hit lookup_accession (single-vault & vault="all") MUST NEVER mint a dead @h_xxxx handle.
    let before_handles = mcp.handles.stats().active_handles;
    let miss_single = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "sprot", "query": "NONEXISTENT_ACC_999" }),
    )?;
    assert_eq!(miss_single["matched_count"], 0);
    assert!(miss_single.get("handle_id").is_none());
    let miss_fed = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "all", "query": "NONEXISTENT_ACC_999" }),
    )?;
    assert_eq!(miss_fed["matched_count"], 0);
    assert!(miss_fed.get("handle_id").is_none());
    assert_eq!(mcp.handles.stats().active_handles, before_handles);

    // 2. P2 #13: 4-char PDB-like 0-hit queries emit executable FROM structures hint; non-PDB tokens do not.
    for (q, expected_sub) in [
        ("6FM1", "FROM structures WHERE accession ^= '6FM1'"),
        ("6FM1_A", "FROM structures WHERE accession = '6FM1_A'"),
    ] {
        let res = mcp.call_tool(
            "pvault_lookup_accession",
            &json!({ "vault": "all", "query": q }),
        )?;
        let hint = res["hint"]
            .as_str()
            .unwrap_or_else(|| panic!("expected PDB hint for '{q}': {res}"));
        assert!(hint.contains(expected_sub), "unexpected hint: {hint}");
        assert!(pvault_query::dsl::QueryStatement::parse(expected_sub).is_ok());
    }
    for non_pdb in ["EGFR", "0000"] {
        let res = mcp.call_tool(
            "pvault_lookup_accession",
            &json!({ "vault": "all", "query": non_pdb }),
        )?;
        assert!(res.get("hint").is_none());
    }

    // 3. P2 #12: Oversized result sets emit handle_omitted_reason on BOTH pvault_query & search_homologs.
    mcp.handles = crate::handle_store::ResultSetStore::with_limits(
        pvault_core::types::ItemCountCeiling::new_const(8),
        pvault_core::types::ByteBudget::new_const(16),
    );
    let q_cap = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM sprot WHERE len >= 10 LIMIT 2" }),
    )?;
    assert!(q_cap.get("handle_id").is_none());
    assert!(
        q_cap["handle_omitted_reason"]
            .as_str()
            .is_some_and(|r| r.contains("memory cap"))
    );
    let sh_cap = mcp.call_tool(
        "pvault_search_homologs",
        &json!({ "vault": "sprot", "mode": "homolog_align", "query": short_seq, "min_pct_id": 20 }),
    )?;
    assert!(sh_cap.get("handle_id").is_none());
    assert!(
        sh_cap["handle_omitted_reason"]
            .as_str()
            .is_some_and(|r| r.contains("memory cap"))
    );
    Ok(())
}

#[test]
fn lane_g_mcp_select_sequence_truncation_and_msa_drops() -> anyhow::Result<()> {
    use serde_json::json;

    let (_tmp, mut mcp, _short_seq) = build_lane_g_mcp_fixture()?;

    // 1. P2 #14: SELECT sequence clipping at 256 chars emits sequence_truncated=true & full_length; <=256 omits both.
    let q_seq = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM sprot WHERE accession IN ('LONG_1', 'SHORT_1') ORDER BY len_desc SELECT accession, sequence" }),
    )?;
    let recs = q_seq["records"].as_array().expect("records");
    assert_eq!(recs.len(), 2);
    assert_eq!(recs[0]["accession"], "LONG_1");
    assert_eq!(recs[0]["sequence_truncated"], true);
    assert_eq!(recs[0]["full_length"], 304);
    assert_eq!(recs[1]["accession"], "SHORT_1");
    assert!(recs[1].get("sequence_truncated").is_none());
    assert!(recs[1].get("full_length").is_none());

    // 2. P2 #14: pvault_materialize_msa emits cluster_member_count, dropped_count, and drop_reason on drops.
    let msa_dropped = mcp.call_tool(
        "pvault_materialize_msa",
        &json!({ "vault": "sprot", "target": "0", "where": "accession = 'LONG_1'" }),
    )?;
    assert_eq!(msa_dropped["cluster_member_count"], 4);
    assert_eq!(msa_dropped["dropped_count"], 3);
    assert!(
        msa_dropped["drop_reason"]
            .as_str()
            .is_some_and(|r| r.contains("where_or_constraint_filter"))
    );
    let msa_clean = mcp.call_tool(
        "pvault_materialize_msa",
        &json!({ "vault": "pfam", "target": "0" }),
    )?;
    assert_eq!(msa_clean["cluster_member_count"], 1);
    assert_eq!(msa_clean["dropped_count"], 0);
    assert!(msa_clean.get("drop_reason").is_none());
    assert_eq!(
        serde_json::to_string(&pvault_query::service::GeometryCoordinateFrame::Chain1Based)?,
        "\"chain_1based\""
    );
    assert_eq!(
        serde_json::to_string(&pvault_query::service::GeometryCoordinateFrame::CanonicalUniprot)?,
        "\"canonical_uniprot\""
    );
    Ok(())
}

#[test]
fn test_vault_overview_exposes_server_version_and_git_sha() -> anyhow::Result<()> {
    use serde_json::json;

    let tmp = tempfile::tempdir()?;
    let mut mcp_no_sha = build_cross_tool_contracts_server(&tmp)?;
    // Explicitly clear via "unknown" so ambient env vars cannot make this test flaky.
    mcp_no_sha = mcp_no_sha.with_git_sha("unknown");

    for args in [json!({ "vault": "sprot" }), json!({ "vault": "all" })] {
        let ov = mcp_no_sha.call_tool("pvault_vault_overview", &args)?;
        assert!(serde_json::to_string(&ov)?.len() < crate::MAX_MCP_RESPONSE_BYTES);
        assert_eq!(
            ov["server_version"].as_str(),
            Some(env!("CARGO_PKG_VERSION"))
        );
        assert!(
            ov.get("git_sha").is_none(),
            "git_sha must be omitted (not null) when unavailable: {ov}"
        );
    }

    let mut mcp_with_sha = mcp_no_sha.with_git_sha("  deadbeef1234  ");
    for args in [json!({ "vault": "sprot" }), json!({ "vault": "all" })] {
        let ov = mcp_with_sha.call_tool("pvault_vault_overview", &args)?;
        assert!(serde_json::to_string(&ov)?.len() < crate::MAX_MCP_RESPONSE_BYTES);
        assert_eq!(
            ov["server_version"].as_str(),
            Some(env!("CARGO_PKG_VERSION"))
        );
        assert_eq!(ov["git_sha"].as_str(), Some("deadbeef1234"));
    }
    Ok(())
}

fn build_non_pfam_hint_test_server(
    tmp: &tempfile::TempDir,
) -> anyhow::Result<crate::McpServer<pvault_storage::backend::LocalMmapStorage>> {
    use pvault_core::types::{TopologyMode, VaultEntityKind};
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    let sprot_path = tmp.path().join("sprot.pvault");
    let sprot_sto = "# STOCKHOLM 1.0\n#=GS sp|P00918|CAH2_HUMAN DE Carbonic anhydrase 2\nsp|P00918|CAH2_HUMAN ACDEFGHIKLMNPQRSTVWY\n//\n";
    let mut sw = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(Cursor::new(sprot_sto.as_bytes()), |mut c| {
        c.family_accession.clear();
        c.family_id_name.clear();
        sw.add_cluster(c)
    })?;
    sw.finish(&sprot_path)?;
    let sprot_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&sprot_path)?)?);
    assert_eq!(sprot_reader.metadata().family_count(), 0);
    assert!(sprot_reader.domain_sidecar().is_none());

    let uniref_path = tmp.path().join("uniref.pvault");
    let uniref_sto = "# STOCKHOLM 1.0\nUniRef50_Q11111 MNPQRSTVWYACDEFGHIKL\n//\n";
    let mut uw = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(Cursor::new(uniref_sto.as_bytes()), |mut c| {
        c.family_accession.clear();
        c.family_id_name.clear();
        uw.add_cluster(c)
    })?;
    uw.finish(&uniref_path)?;
    let uniref_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&uniref_path)?)?);

    let pfam_path = tmp.path().join("pfam_a.pvault");
    let pfam_sto = "# STOCKHOLM 1.0\n#=GF ID Pkinase\n#=GF AC PF00069.25\nP00533/1-20 ACDEFGHIKLMNPQRSTVWY\n//\n";
    let mut pw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(pfam_sto.as_bytes()), |c| pw.add_cluster(c))?;
    pw.finish(&pfam_path)?;
    let pfam_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?);
    assert!(pfam_reader.metadata().family_count() > 0);

    Ok(crate::McpServer::with_shared(Arc::clone(&sprot_reader))
        .with_default_vault_name("sprot")
        .with_named_vault("sprot", VaultService::new(sprot_reader))
        .with_named_vault("uniref", VaultService::new(uniref_reader))
        .with_named_vault("pfam_a", VaultService::new(pfam_reader)))
}

#[test]
fn test_query_non_pfam_family_pf5_zero_result_hint() -> anyhow::Result<()> {
    use serde_json::json;

    let tmp = tempfile::tempdir()?;
    let mut mcp = build_non_pfam_hint_test_server(&tmp)?;

    // Positive cases on non-Pfam vaults: single-vault, SELECT projection, GROUP BY cluster,
    // lowercase, versioned, IN-set, and federated non-Pfam vaults.
    for q in [
        "FROM sprot WHERE family = 'PF13738'",
        "FROM sprot WHERE family = 'pf13738' SELECT accession",
        "FROM sprot WHERE family = 'PF13738.3' GROUP BY cluster",
        "FROM sprot WHERE family IN ('P00001', 'PF13738') AND len >= 5",
        "FROM sprot UNION uniref WHERE family = 'PF13738'",
        "FROM sprot UNION uniref WHERE family = 'PF13738' GROUP BY cluster",
    ] {
        let res = mcp.call_tool("pvault_query", &json!({ "query": q }))?;
        assert_eq!(res["matched_seq_count"].as_u64(), Some(0), "query: {q}");
        let hint = res["hint"]
            .as_str()
            .unwrap_or_else(|| panic!("expected non-Pfam hint for `{q}`, got {res}"));
        assert!(
            hint.contains("FROM pfam_a WHERE family = 'PF13738'"),
            "hint mismatch for `{q}`: {hint}"
        );
    }

    // Negative controls: no hint on Pfam vault, negated predicates, non-PF5 literals, or non-zero hits.
    for q in [
        "FROM pfam_a WHERE family = 'PF99999'",
        "FROM sprot UNION pfam_a WHERE family = 'PF99999'",
        "FROM sprot WHERE family = 'P04637'",
        "FROM sprot WHERE family = 'PF1234'",
        "FROM sprot WHERE family = 'PF123456'",
        "FROM sprot WHERE family != 'PF13738' AND len > 9999",
        "FROM sprot WHERE NOT (family = 'PF13738') AND len > 9999",
        "FROM sprot WHERE family = 'sp|P00918|CAH2_HUMAN'",
    ] {
        let res = mcp.call_tool("pvault_query", &json!({ "query": q }))?;
        assert!(
            res.get("hint").is_none(),
            "unexpected hint emitted for `{q}`: {res}"
        );
    }
    Ok(())
}

struct InMemoryStagedResolver {
    handle: String,
    bundle: std::sync::Arc<pvault_query::service::StagedStructureBundle>,
}

impl pvault_query::service::StagedStructureResolver for InMemoryStagedResolver {
    fn resolve_staged_structure(
        &self,
        handle: &str,
    ) -> anyhow::Result<std::sync::Arc<pvault_query::service::StagedStructureBundle>> {
        if handle == self.handle {
            Ok(std::sync::Arc::clone(&self.bundle))
        } else {
            anyhow::bail!("Unknown or expired staged structure handle '{handle}'")
        }
    }
}

fn build_two_chain_staged_test_pdb() -> String {
    use core::f32::consts::PI;
    use std::fmt::Write as _;

    let seq_a: Vec<pvault_core::types::Residue> = b"ASGHDFGHIKLMNPQRSTVW"
        .iter()
        .filter_map(|&b| pvault_core::types::Residue::from_ascii(b))
        .collect();
    let seq_b: Vec<pvault_core::types::Residue> = b"MKVLWAALLVTFLAGCQAKV"
        .iter()
        .filter_map(|&b| pvault_core::types::Residue::from_ascii(b))
        .collect();
    let angles_a = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq_a.len()];
    let angles_b = vec![(-120.0 * PI / 180.0, 120.0 * PI / 180.0, PI); seq_b.len()];
    let atoms_a = pvault_3d::nerf::synthesize_ideal_backbone(&seq_a, &angles_a);
    let atoms_b = pvault_3d::nerf::synthesize_ideal_backbone(&seq_b, &angles_b);

    let mut pdb = String::new();
    let mut serial = 1u32;
    for (chain_id, seq, atoms) in [('A', &seq_a, &atoms_a), ('B', &seq_b, &atoms_b)] {
        for (idx, (res, bb)) in seq.iter().zip(atoms.iter()).enumerate() {
            let res_seq = idx + 1;
            let res3 = res.to_three_letter();
            for (atom_name, coord) in [
                (" N  ", bb.n),
                (" CA ", bb.ca),
                (" C  ", bb.c),
                (" O  ", bb.o),
            ] {
                let _ = writeln!(
                    pdb,
                    "ATOM  {serial:>5} {atom_name} {res3:>3} {chain_id}{res_seq:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 90.00           C",
                    coord[0], coord[1], coord[2]
                );
                serial += 1;
            }
            if *res != pvault_core::types::Residue::G {
                let cb = bb.cb;
                let _ = writeln!(
                    pdb,
                    "ATOM  {serial:>5}  CB  {res3:>3} {chain_id}{res_seq:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 90.00           C",
                    cb[0], cb[1], cb[2]
                );
                serial += 1;
            }
        }
        let _ = writeln!(pdb, "TER");
    }
    let _ = writeln!(pdb, "END");
    pdb
}

#[test]
fn test_measure_3d_geometry_staged_structure_handles() -> anyhow::Result<()> {
    use serde_json::json;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let pdb_text = build_two_chain_staged_test_pdb();
    let parsed =
        pvault_3d::pdb_ingest::parse_inline_structure_chains(&pdb_text, Some("design.pdb"))?;
    let bundle =
        Arc::new(pvault_query::service::StagedStructureBundle::from_parsed_inline(&parsed));
    let handle = "@s_0123456789abcdef";

    // Without resolver attached: crisp fail-closed error.
    let mut mcp_no_resolver = build_cross_tool_contracts_server(&tmp)?;
    let no_res_err = mcp_no_resolver
        .call_tool(
            "pvault_measure_3d_geometry",
            &json!({ "accession": handle }),
        )
        .expect_err("unattached staged resolver must fail closed");
    assert!(no_res_err.to_string().contains("StagedStructureResolver"));

    let mut mcp =
        mcp_no_resolver.with_staged_structure_resolver(Arc::new(InMemoryStagedResolver {
            handle: handle.to_owned(),
            bundle,
        }));

    // 1. Default chain A with residue_pairs + matching constellation + surface_geometry.
    let rep_a = mcp.call_tool(
        "pvault_measure_3d_geometry",
        &json!({
            "accession": handle,
            "residue_pairs": [[2, 4], [1, 5]],
            "constellation": "S-H:1.0..15.0"
        }),
    )?;
    assert!(serde_json::to_string(&rep_a)?.len() < crate::MAX_MCP_RESPONSE_BYTES);
    assert_eq!(rep_a["seq_len"].as_u64(), Some(20));
    assert_eq!(rep_a["coordinate_frame"].as_str(), Some("chain_1based"));
    let pairs = rep_a["pair_distances"].as_array().expect("pair_distances");
    assert_eq!(pairs.len(), 2);
    assert!(
        pairs[0]["ca_ca_angstroms"]
            .as_f64()
            .is_some_and(|d| d > 0.0)
    );
    assert!(
        pairs[0]["cb_cb_angstroms"]
            .as_f64()
            .is_some_and(|d| d > 0.0)
    );
    assert_eq!(rep_a["constellation_matched"].as_bool(), Some(true));
    assert!(
        !rep_a["constellation_matches"]
            .as_array()
            .expect("constellation_matches")
            .is_empty()
    );
    assert!(
        rep_a["surface_geometry"].is_object(),
        "expected surface_geometry on staged chain report: {rep_a}"
    );

    // 2. Explicit chain B selector + non-matching constellation.
    let rep_b = mcp.call_tool(
        "pvault_measure_3d_geometry",
        &json!({
            "accession": format!("{handle}#B"),
            "residue_pairs": [[1, 3]],
            "constellation": "S-H:2.0..4.0"
        }),
    )?;
    assert_eq!(rep_b["seq_len"].as_u64(), Some(20));
    assert_eq!(rep_b["constellation_matched"].as_bool(), Some(false));

    // 3. Crisp fail-closed errors: malformed handle (zero fallthrough), unknown handle, invalid chain.
    let bad_syntax = mcp
        .call_tool(
            "pvault_measure_3d_geometry",
            &json!({ "accession": "@s_bad" }),
        )
        .expect_err("malformed @s_ handle must fail closed");
    assert!(
        bad_syntax
            .to_string()
            .contains("Invalid staged structure handle")
    );

    let unknown_err = mcp
        .call_tool(
            "pvault_measure_3d_geometry",
            &json!({ "accession": "@s_fedcba9876543210" }),
        )
        .expect_err("unknown handle must fail closed");
    assert!(unknown_err.to_string().contains("Unknown or expired"));

    let bad_chain = mcp
        .call_tool(
            "pvault_measure_3d_geometry",
            &json!({ "accession": format!("{handle}#Z") }),
        )
        .expect_err("missing chain must fail closed");
    let bad_chain_msg = bad_chain.to_string();
    assert!(
        bad_chain_msg.contains("Chain 'Z' not found") && bad_chain_msg.contains("A, B"),
        "expected available chain listing, got: {bad_chain_msg}"
    );
    Ok(())
}

fn build_dense_two_chain_staged_pdb() -> String {
    use std::fmt::Write as _;

    let mut dense_pdb = String::new();
    let mut atom_serial = 1usize;
    let seq_dense: Vec<pvault_core::types::Residue> = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
        .bytes()
        .filter_map(pvault_core::types::Residue::from_ascii)
        .collect();
    let deg = core::f32::consts::PI / 180.0;
    let ang_dense = vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); seq_dense.len()];
    let bb_a = pvault_3d::nerf::synthesize_ideal_backbone(&seq_dense, &ang_dense);
    for (ch_lbl, dx) in [('A', 0.0_f32), ('B', 3.4_f32)] {
        for (idx, (r, a)) in seq_dense.iter().zip(&bb_a).enumerate() {
            let res_num = idx + 1;
            let res3 = match r {
                pvault_core::types::Residue::A => "ALA",
                pvault_core::types::Residue::C => "CYS",
                pvault_core::types::Residue::D => "ASP",
                pvault_core::types::Residue::E => "GLU",
                pvault_core::types::Residue::F => "PHE",
                pvault_core::types::Residue::G => "GLY",
                pvault_core::types::Residue::H => "HIS",
                pvault_core::types::Residue::I => "ILE",
                pvault_core::types::Residue::K => "LYS",
                pvault_core::types::Residue::L => "LEU",
                pvault_core::types::Residue::M => "MET",
                pvault_core::types::Residue::N => "ASN",
                pvault_core::types::Residue::P => "PRO",
                pvault_core::types::Residue::Q => "GLN",
                pvault_core::types::Residue::R => "ARG",
                pvault_core::types::Residue::S => "SER",
                pvault_core::types::Residue::T => "THR",
                pvault_core::types::Residue::V => "VAL",
                pvault_core::types::Residue::W => "TRP",
                _ => "TYR",
            };
            for (name, pt, elem) in [
                (" N  ", a.n, "N"),
                (" CA ", a.ca, "C"),
                (" C  ", a.c, "C"),
                (" O  ", a.o, "O"),
            ] {
                let _ = writeln!(
                    dense_pdb,
                    "ATOM  {atom_serial:>5} {name} {res3} {ch_lbl}{res_num:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00          {elem:>2}",
                    pt[0] + dx,
                    pt[1],
                    pt[2],
                );
                atom_serial += 1;
            }
            if *r != pvault_core::types::Residue::G {
                let _ = writeln!(
                    dense_pdb,
                    "ATOM  {atom_serial:>5}  CB  {res3} {ch_lbl}{res_num:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00           C",
                    a.cb[0] + dx,
                    a.cb[1],
                    a.cb[2],
                );
                atom_serial += 1;
            }
        }
        dense_pdb.push_str("TER\n");
    }
    dense_pdb.push_str("END\n");
    dense_pdb
}

#[test]
fn test_measure_3d_geometry_interchain_staged_spill_under_inv_5_1() -> anyhow::Result<()> {
    use serde_json::json;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let dense_pdb = build_dense_two_chain_staged_pdb();
    let dense_parsed =
        pvault_3d::pdb_ingest::parse_inline_structure_chains(&dense_pdb, Some("dense.pdb"))?;
    let dense_bundle =
        Arc::new(pvault_query::service::StagedStructureBundle::from_parsed_inline(&dense_parsed));
    let dense_handle = "@s_1234567890abcdef";
    let mut mcp_dense = build_cross_tool_contracts_server(&tmp)?.with_staged_structure_resolver(
        Arc::new(InMemoryStagedResolver {
            handle: dense_handle.to_owned(),
            bundle: dense_bundle,
        }),
    );
    let req_spill = json!({
        "jsonrpc": "2.0",
        "id": 91,
        "method": "tools/call",
        "params": {
            "name": "pvault_measure_3d_geometry",
            "arguments": {
                "accession": format!("{dense_handle}#A"),
                "partner": "B",
                "residue_pairs": [[1, 1]]
            }
        }
    });
    let resp_str = mcp_dense
        .handle_jsonrpc(serde_json::from_value(req_spill)?)
        .expect("response");
    assert!(
        resp_str.len() < crate::MAX_MCP_RESPONSE_BYTES,
        "MCP frame {} B must stay < {} B (INV-5.1)",
        resp_str.len(),
        crate::MAX_MCP_RESPONSE_BYTES
    );
    let resp_val: serde_json::Value = serde_json::from_str(&resp_str)?;
    let inner_str = resp_val["result"]["content"][0]["text"]
        .as_str()
        .expect("content text");
    let inner: serde_json::Value = serde_json::from_str(inner_str)?;
    let total_c = inner["total_interchain_contacts"]
        .as_u64()
        .expect("total_interchain_contacts");
    assert!(
        total_c > 64,
        "dense fixture must exceed 64 contacts, got {total_c}"
    );
    assert_eq!(inner["interchain_contacts_truncated"].as_bool(), Some(true));
    assert!(
        inner["interchain_contacts"]
            .as_array()
            .expect("contacts")
            .len()
            <= 64
    );
    let art_uri = inner["interchain_contacts_artifact_uri"]
        .as_str()
        .expect("pvault://artifact/r_* URI on >64 spill");
    assert!(art_uri.starts_with("pvault://artifact/r_"));

    // Retrieve spilled lossless artifact via resources/read
    let read_req = json!({
        "jsonrpc": "2.0",
        "id": 92,
        "method": "resources/read",
        "params": { "uri": art_uri }
    });
    let read_str = mcp_dense
        .handle_jsonrpc(serde_json::from_value(read_req)?)
        .expect("read response");
    assert!(read_str.len() < crate::MAX_MCP_RESPONSE_BYTES);
    let read_val: serde_json::Value = serde_json::from_str(&read_str)?;
    let chunk_env: serde_json::Value = serde_json::from_str(
        read_val["result"]["contents"][0]["text"]
            .as_str()
            .expect("text"),
    )?;
    assert_eq!(chunk_env["kind"].as_str(), Some("interchain_contacts"));
    assert!(
        chunk_env["text"]
            .as_str()
            .expect("artifact text")
            .contains("interchain_contacts")
    );
    Ok(())
}

fn build_exact_contact_count_staged_pdb(n_contacts: usize) -> String {
    use std::fmt::Write as _;

    let mut pdb = String::new();
    let mut serial = 1usize;
    for (ch_lbl, dx) in [('A', 0.0_f32), ('B', 3.4_f32)] {
        for idx in 0..n_contacts {
            let res_num = idx + 1;
            let z = f32::from(u16::try_from(idx).expect("idx fits u16")) * 8.0;
            for (name, pt, elem) in [
                (" N  ", [dx - 1.2, 0.0, z], "N"),
                (" CA ", [dx, 0.0, z], "C"),
                (" C  ", [dx + 1.2, 0.0, z], "C"),
                (" O  ", [dx + 1.2, 1.2, z], "O"),
                (" CB ", [dx, -1.5, z], "C"),
            ] {
                let _ = writeln!(
                    pdb,
                    "ATOM  {serial:>5} {name} ALA {ch_lbl}{res_num:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00          {elem:>2}",
                    pt[0], pt[1], pt[2],
                );
                serial += 1;
            }
        }
        pdb.push_str("TER\n");
    }
    pdb.push_str("END\n");
    pdb
}

#[test]
fn test_measure_3d_geometry_sub_64_contact_escaped_frame_emits_artifact_uri() -> anyhow::Result<()>
{
    use serde_json::json;
    use std::sync::Arc;

    // 61 contacts (<= 64 inline cap) + 6 residue_pairs: raw JSON sits around ~14 KiB
    // (< 14,848 B), but JSON-RPC TextContentOnly quote-escaping pushes the wire frame
    // past 16,384 B; tool_measure_3d_geometry MUST spill before compaction trims contacts.
    let tmp = tempfile::tempdir()?;
    let pdb = build_exact_contact_count_staged_pdb(61);
    let parsed = pvault_3d::pdb_ingest::parse_inline_structure_chains(&pdb, Some("sub64.pdb"))?;
    let bundle =
        Arc::new(pvault_query::service::StagedStructureBundle::from_parsed_inline(&parsed));
    let handle = "@s_abcdef0123456789";
    let mut mcp = build_cross_tool_contracts_server(&tmp)?.with_staged_structure_resolver(
        Arc::new(InMemoryStagedResolver {
            handle: handle.to_owned(),
            bundle,
        }),
    );
    let req = json!({
        "jsonrpc": "2.0",
        "id": 93,
        "method": "tools/call",
        "params": {
            "name": "pvault_measure_3d_geometry",
            "arguments": {
                "accession": format!("{handle}#A"),
                "partner": "B",
                "residue_pairs": [[1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [6, 6]]
            }
        }
    });
    let resp_str = mcp.handle_jsonrpc(serde_json::from_value(req)?)?;
    assert!(
        resp_str.len() < crate::MAX_MCP_RESPONSE_BYTES,
        "MCP frame {} B must stay < {} B (INV-5.1)",
        resp_str.len(),
        crate::MAX_MCP_RESPONSE_BYTES
    );
    let resp_val: serde_json::Value = serde_json::from_str(&resp_str)?;
    let inner: serde_json::Value = serde_json::from_str(
        resp_val["result"]["content"][0]["text"]
            .as_str()
            .expect("content text"),
    )?;
    let total_c = inner["total_interchain_contacts"]
        .as_u64()
        .expect("total_interchain_contacts");
    assert_eq!(total_c, 61, "exact 61-contact sub-cap fixture");
    assert_eq!(inner["interchain_contacts_truncated"].as_bool(), Some(true));
    let art_uri = inner["interchain_contacts_artifact_uri"]
        .as_str()
        .expect("sub-64 byte-compacted response MUST emit pvaut://artifact/r_* URI");
    assert!(art_uri.starts_with("pvault://artifact/r_"));

    // Reconstruct the full lossless artifact across paged resources/read chunks.
    let mut full_art_text = String::new();
    let (base_uri, _) = art_uri.split_once('?').unwrap_or((art_uri, ""));
    let mut next_offset: Option<u64> = Some(0);
    let mut page_id = 94u64;
    while let Some(off) = next_offset {
        let read_req = json!({
            "jsonrpc": "2.0",
            "id": page_id,
            "method": "resources/read",
            "params": { "uri": format!("{base_uri}?offset={off}&limit=12000") }
        });
        page_id += 1;
        let read_str = mcp.handle_jsonrpc(serde_json::from_value(read_req)?)?;
        assert!(read_str.len() < crate::MAX_MCP_RESPONSE_BYTES);
        let read_val: serde_json::Value = serde_json::from_str(&read_str)?;
        let env: serde_json::Value = serde_json::from_str(
            read_val["result"]["contents"][0]["text"]
                .as_str()
                .expect("artifact contents text"),
        )?;
        assert_eq!(env["kind"].as_str(), Some("interchain_contacts"));
        full_art_text.push_str(env["text"].as_str().expect("artifact text"));
        next_offset = if env["has_more"].as_bool() == Some(true) {
            env["next_offset"].as_u64()
        } else {
            None
        };
    }
    let full_art: serde_json::Value = serde_json::from_str(&full_art_text)?;
    assert_eq!(full_art["total_interchain_contacts"].as_u64(), Some(61));
    assert_eq!(
        full_art["interchain_contacts"]
            .as_array()
            .expect("full contacts")
            .len(),
        61
    );
    Ok(())
}

fn build_e59_multi_cluster_mcp_fixture() -> anyhow::Result<(
    tempfile::TempDir,
    crate::McpServer<pvault_storage::backend::LocalMmapStorage>,
    &'static str,
)> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let q_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID FamAlpha\n",
            "#=GF AC PF91001.1\n",
            "ALPHA_0/1-60 {q0}\n",
            "ALPHA_1/1-60 {q0_c1}\n",
            "ALPHA_2/1-60 {q0_c2}\n",
            "//\n",
            "# STOCKHOLM 1.0\n",
            "#=GF ID FamBeta\n",
            "#=GF AC PF91002.1\n",
            "BETA_0/1-60  {q1}\n",
            "BETA_1/1-60  {q1_c1}\n",
            "//\n",
            "# STOCKHOLM 1.0\n",
            "#=GF ID FamUnrelated\n",
            "#=GF AC PF91003.1\n",
            "UNREL_0/1-60 {unrel}\n",
            "//\n"
        ),
        q0 = q_seq,
        q0_c1 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVR",
        q0_c2 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKIR",
        q1 = "MKTAYIAKQRQISFVKSHFSKQLEERLGLIEVQAPILSKVGDGTQDNLSGAEKAVQVKIK",
        q1_c1 = "MKTAYIAKQRQISFVKSHFSKQLEERLGLIEVQAPILSKVGDGTQDNLSGAEKAVQVKIR",
        unrel = "WWWWWWWWWWCCCCCCCCCCPPPPPPPPPPGGGGGGGGGGDDDDDDDDDDHHHHHHHHHH",
    );
    let path = tmp.path().join("e59_mcp_e2e.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
    w.finish(&path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&path)?)?);
    Ok((tmp, crate::McpServer::with_shared(reader), q_seq))
}

#[test]
fn test_e59_mcp_end_to_end_multi_cluster_handle_continuity_and_max_id() -> anyhow::Result<()> {
    use serde_json::json;

    let (_tmp, mut mcp, q_seq) = build_e59_multi_cluster_mcp_fixture()?;

    // 1. Homolog search mints a multi-cluster handle with query provenance.
    let search_res = mcp.call_tool(
        "pvault_search_homologs",
        &json!({
            "query": q_seq,
            "mode": "homolog_align",
            "min_pct_id": 20,
            "min_cov": 20,
            "limit": 10
        }),
    )?;
    let h_search = search_res["handle_id"]
        .as_str()
        .expect("handle_id")
        .to_owned();
    assert!(search_res["matched_cluster_count"].as_u64().unwrap_or(0) >= 2);

    // 2a. Narrowing/non-eliminating AND query preserves query provenance.
    let q_and = mcp.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM default WHERE {h_search} AND len >= 50 LIMIT 5") }),
    )?;
    let h_and = q_and["handle_id"].as_str().expect("h_and").to_owned();

    // 2b. OR query drops query provenance -> E64 union handle auto-anchors on FamAlpha (largest
    //     surviving cluster = 3 seqs), admits FamBeta (>= 30% ID via sequence_1d_gotoh), and
    //     abstains FamUnrelated (< 30% ID without .p3d -> twilight_zone_no_3d_anchor).
    let q_or = mcp.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM default WHERE {h_search} OR len >= 50 LIMIT 5") }),
    )?;
    let h_or = q_or["handle_id"].as_str().expect("h_or").to_owned();
    let or_inspect = mcp.call_tool("pvault_inspect_cluster", &json!({ "target": h_or }))?;
    assert_eq!(
        or_inspect["alignment_basis"].as_str(),
        Some("union_anchored_cross_cluster_a3m")
    );
    assert_eq!(or_inspect["anchor_cluster_id"].as_u64(), Some(0));
    assert_eq!(
        or_inspect["anchor_origin"].as_str(),
        Some("auto_largest_cluster")
    );
    assert_eq!(
        or_inspect["abstained_clusters"]["twilight_zone_no_3d_anchor_count"].as_u64(),
        Some(1)
    );

    // 3. Cross-cluster inspect_cluster with slice_subclade=true uses query frame + LgGamma4Ml
    //    and mints a subclade handle preserving query provenance.
    let inspect_res = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "target": h_and, "slice_subclade": true }),
    )?;
    assert_eq!(
        inspect_res["alignment_basis"].as_str(),
        Some("query_anchored_cross_cluster_a3m")
    );
    assert!(inspect_res["saturated_pair_fraction"].is_number());
    assert!(inspect_res["cluster_count"].as_u64().unwrap_or(0) >= 2);
    assert!(inspect_res["conserved_columns_frame_accession"].is_string());
    let h_subclade = inspect_res["handle_id"]
        .as_str()
        .expect("subclade handle_id")
        .to_owned();

    // 4. Materialize MSA on the subclade handle with max_id=100 vs max_id=90 + fail-closed bounds.
    let msa_100 = mcp.call_tool(
        "pvault_materialize_msa",
        &json!({ "target": h_subclade, "max_sequences": 32, "max_id": 100 }),
    )?;
    let msa_90 = mcp.call_tool(
        "pvault_materialize_msa",
        &json!({ "target": h_subclade, "max_sequences": 32, "max_id": 90 }),
    )?;
    assert!(
        msa_100["sequences_written"].as_u64().unwrap_or(0)
            > msa_90["sequences_written"].as_u64().unwrap_or(0)
    );
    for bad_max_id in [49u64, 101u64] {
        assert!(
            mcp.call_tool(
                "pvault_materialize_msa",
                &json!({ "target": h_subclade, "max_id": bad_max_id }),
            )
            .is_err()
        );
    }
    Ok(())
}

fn make_synthetic_mass_spec_audit_report(
    ubq: &str,
) -> anyhow::Result<pvault_audit::ConstructAuditReportDto> {
    use pvault_audit::{
        AuditChecksLedgerDto, AuditScope, ChainMassSpecReportDto, ChainViabilityDto,
        ConstructAuditReportDto, ConstructCompartmentIntent, ConstructMassSpecReportDto,
        ConstructNoveltyStatus, EvidenceCoverageDto,
    };
    use pvault_core::biophysics::{
        DigestProteaseKind, MassSpecAnalysisRequest, MassSpecSequenceFrame, analyze_mass_spec,
    };

    let ms = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: ubq.to_owned(),
        observed_mass_da: Some(8564.84),
        digest_protease: Some(DigestProteaseKind::Trypsin),
        ..Default::default()
    })?;
    Ok(ConstructAuditReportDto {
        vault: None,
        audit_scope: AuditScope::default(),
        novelty_status: ConstructNoveltyStatus::NovelMonomer,
        intent: ConstructCompartmentIntent::Cytosolic,
        host: None,
        compartment_conflict: false,
        compartment_summary: String::new(),
        detected_conflicts: 0,
        partial_checks: 0,
        not_evaluated_checks: 0,
        observation_count: 0,
        skipped_count: 0,
        audit_checks: AuditChecksLedgerDto::default(),
        evidence_coverage: EvidenceCoverageDto::default(),
        template_caveats: Vec::new(),
        operon_pair_count: 0,
        paired_species_count: 0,
        complex_buffer_audit: None,
        covalent_complex_components: Vec::new(),
        cofactors: Vec::new(),
        shared_pdb_assemblies: Vec::new(),
        conflicts: Vec::new(),
        observations: Vec::new(),
        skipped: Vec::new(),
        chains: vec![ChainViabilityDto::new_stub(
            1,
            None,
            "ubq".to_owned(),
            ubq.len(),
            EvidenceCoverageDto::default(),
        )],
        batch_leaderboard_meta: None,
        batch_leaderboard: None,
        dms_window: None,
        dna: None,
        mass_spec: Some(ConstructMassSpecReportDto {
            chains: vec![ChainMassSpecReportDto {
                chain_id: 1,
                header: "ubq".to_owned(),
                intact_frame: MassSpecSequenceFrame::Expressed,
                digest_frame: Some(MassSpecSequenceFrame::Expressed),
                intact_frame_note: None,
                oligomer_source: None,
                analysis: Some(ms),
                skipped_reason: None,
            }],
            mass_spec_resource_uri: None,
        }),
    })
}

#[test]
fn test_evaluate_construct_mass_spec_opt_in_compaction_and_hints() -> anyhow::Result<()> {
    use crate::compaction::MAX_MCP_AUDIT_SUMMARY_BYTES;
    use crate::handle_store::{AuditHandlePolicy, AuditReportStore};
    use crate::tools::construct_wire::{
        AuditSpillPointers, AuditSummaryReason, build_executive_summary_under_budget,
        compact_mass_spec_report_for_inline_budget, maybe_register_audit_handle,
    };
    use pvault_core::biophysics::DigestProteaseKind;
    use serde_json::json;
    use std::sync::Arc;

    for key in [
        "mass_basis",
        "tolerance_da",
        "tolerance_ppm",
        "missed_cleavages",
        "carbamidomethyl_cys",
        "oligomer_copies",
        "cofactors",
    ] {
        let hint = crate::protocol::retired_mcp_field_hint("pvault_evaluate_construct", key);
        assert!(
            hint.is_some_and(|h| h.contains("/api/v1/biophysics/mass-spec")),
            "missing REST migration hint for retired MCP key '{key}'"
        );
    }

    let ubq = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
    let base_report = make_synthetic_mass_spec_audit_report(ubq)?;

    let mut no_ms_report = base_report.clone();
    no_ms_report.mass_spec = None;
    assert!(!serde_json::to_string(&no_ms_report)?.contains("mass_spec"));

    let mut store = AuditReportStore::new();
    let raw_json: Arc<str> = Arc::from(serde_json::to_string(&base_report)?);
    let disabled_handle = maybe_register_audit_handle(
        AuditHandlePolicy::Disabled,
        &mut store,
        &base_report,
        None,
        Arc::clone(&raw_json),
    );
    assert!(disabled_handle.is_none());
    let mut compacted_disabled = base_report.clone();
    compact_mass_spec_report_for_inline_budget(
        &mut compacted_disabled,
        disabled_handle.map(|h| format!("pvault://audit/@{h}/raw?offset=0")),
    );
    assert!(
        compacted_disabled
            .mass_spec
            .as_ref()
            .expect("mass_spec")
            .mass_spec_resource_uri
            .is_none()
    );

    let enabled_handle = maybe_register_audit_handle(
        AuditHandlePolicy::Enabled,
        &mut store,
        &base_report,
        None,
        raw_json,
    );
    assert!(enabled_handle.is_some());
    let mut compacted_enabled = base_report.clone();
    compact_mass_spec_report_for_inline_budget(
        &mut compacted_enabled,
        enabled_handle.map(|h| format!("pvault://audit/@{h}/raw?offset=0")),
    );
    assert!(
        compacted_enabled
            .mass_spec
            .as_ref()
            .expect("mass_spec")
            .mass_spec_resource_uri
            .as_deref()
            .is_some_and(|u| u.starts_with("pvault://audit/@a_"))
    );

    let exec = build_executive_summary_under_budget(
        &base_report,
        None,
        AuditSummaryReason::PayloadExceededBudget,
        AuditSpillPointers {
            report_handle: enabled_handle,
            report_path: None,
            download: None,
            report_bytes: 24_000,
        },
        &json!(1),
    )?;
    assert!(exec["mass_spec_summary"].is_object());
    assert!(serde_json::to_string(&exec)?.len() <= MAX_MCP_AUDIT_SUMMARY_BYTES);

    let params: crate::protocol::EvaluateConstructParams = serde_json::from_value(json!({
        "sequence": ubq,
        "observed_mass_da": 8564.84,
        "digest_protease": "trypsin"
    }))?;
    assert_eq!(params.observed_mass_da, Some(8564.84));
    assert_eq!(params.digest_protease, Some(DigestProteaseKind::Trypsin));
    Ok(())
}

#[test]
fn test_lane_b_sdp_empty_match_echo_isoform_fail_closed_and_motif_names() -> anyhow::Result<()> {
    use serde_json::json;

    let tmp = tempfile::tempdir()?;
    let mut mcp = build_lane_e_mcp_fixture(tmp.path())?;

    // 1. sdp_rules empty match fails fast naming applied rules and 0 sequences (never Invalid phylogenetic TreeNodeId).
    let sdp_err = mcp
        .call_tool(
            "pvault_inspect_cluster",
            &json!({ "vault": "sprot", "target": 0, "sdp_rules": "1=W,2=W" }),
        )
        .expect_err("empty SDP match must fail fast");
    let sdp_msg = sdp_err.to_string();
    assert!(
        sdp_msg.contains("1=W,2=W")
            && sdp_msg.contains("matched 0")
            && !sdp_msg.contains("Invalid phylogenetic TreeNodeId"),
        "unexpected SDP empty error: {sdp_msg}"
    );

    // 2. Degenerate empty where bitmap fails fast cleanly.
    let empty_where_err = mcp
        .call_tool(
            "pvault_inspect_cluster",
            &json!({ "vault": "sprot", "target": 0, "where": "len > 60000", "slice_subclade": true }),
        )
        .expect_err("empty where tree must fail fast");
    assert!(
        empty_where_err
            .to_string()
            .contains("empty phylogenetic tree")
            && !empty_where_err
                .to_string()
                .contains("Invalid phylogenetic TreeNodeId"),
        "unexpected empty tree error: {empty_where_err}"
    );
    Ok(())
}

#[test]
fn test_lane_b_isoform_fail_closed_provenance_and_motif_names() -> anyhow::Result<()> {
    use serde_json::json;

    let tmp = tempfile::tempdir()?;
    let mut mcp = build_lane_e_mcp_fixture(tmp.path())?;

    // 3. Explicit UniProt isoform fails closed under mode='exact' (both single-vault and vault='all').
    for vault_arg in ["sprot", "all"] {
        let iso_res = mcp.call_tool(
            "pvault_lookup_accession",
            &json!({ "vault": vault_arg, "query": "Q8IWF2-2", "mode": "exact" }),
        )?;
        assert_eq!(iso_res["matched_count"].as_u64(), Some(0), "{iso_res}");
        assert_eq!(iso_res["fallback_used"].as_bool(), Some(false), "{iso_res}");
        assert!(iso_res.get("matched_via").is_none(), "{iso_res}");
        assert!(
            iso_res["hint"]
                .as_str()
                .is_some_and(|h| h.contains("Q8IWF2-2")
                    && h.contains("Q8IWF2")
                    && h.contains("stem")),
            "expected actionable isoform hint: {iso_res}"
        );
    }

    // 4. True exact hit emits matched_via='exact', fallback_used=false; bare stem fallback emits matched_via='accession_stem', fallback_used=true.
    let exact_hit = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "sprot", "query": "sp|Q8IWF2|LYSC_HUMAN", "mode": "exact" }),
    )?;
    assert_eq!(exact_hit["matched_via"].as_str(), Some("exact"));
    assert_eq!(exact_hit["fallback_used"].as_bool(), Some(false));

    let sprot_stem_fb = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "sprot", "query": "Q8IWF2", "mode": "exact" }),
    )?;
    assert_eq!(
        sprot_stem_fb["matched_via"].as_str(),
        Some("accession_stem")
    );
    assert_eq!(sprot_stem_fb["fallback_used"].as_bool(), Some(true));

    // Inline and export_path parity for fail-closed isoform miss.
    let exp_path = tmp.path().join("isoform_miss.jsonl");
    let iso_exp = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({
            "vault": "sprot",
            "query": "Q8IWF2-2",
            "mode": "exact",
            "output_path": exp_path.to_string_lossy(),
        }),
    )?;
    assert_eq!(iso_exp["matched_count"].as_u64(), Some(0));
    assert_eq!(iso_exp["fallback_used"].as_bool(), Some(false));
    assert!(
        iso_exp["hint"]
            .as_str()
            .is_some_and(|h| h.contains("Q8IWF2-2"))
    );

    // 5. Non-isoform stem fallback via UniRef prefix emits fallback_used=true + hint.
    let stem_fb = mcp.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "uniref", "query": "Q8IWF2", "mode": "exact" }),
    )?;
    assert_eq!(stem_fb["matched_count"].as_u64(), Some(1), "{stem_fb}");
    assert_eq!(
        stem_fb["matched_via"].as_str(),
        Some("accession_stem"),
        "{stem_fb}"
    );
    assert_eq!(stem_fb["fallback_used"].as_bool(), Some(true), "{stem_fb}");
    assert!(
        stem_fb["hint"]
            .as_str()
            .is_some_and(|h| h.contains("accession_stem")),
        "{stem_fb}"
    );

    // 6. Matched motifs include concise human-readable `name` when motifs are present.
    if let Some(motifs) = exact_hit["matches"][0]["matched_motifs"].as_array() {
        for m in motifs {
            assert!(
                m["name"].as_str().is_some_and(|n| !n.is_empty()),
                "matched motif missing name: {m}"
            );
        }
    }
    Ok(())
}

fn build_mcp_query_frame_test_server(
    query_str: &str,
) -> anyhow::Result<(
    tempfile::TempDir,
    crate::McpServer<pvault_storage::backend::LocalMmapStorage>,
)> {
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let mut cent_70_bytes = query_str.as_bytes().to_vec();
    for pos in (3..57).step_by(3) {
        cent_70_bytes[pos] = if cent_70_bytes[pos] == b'W' {
            b'C'
        } else {
            b'W'
        };
    }
    let cent_70 = String::from_utf8(cent_70_bytes).expect("ascii");
    let para_cent = "MKTAYIAKQRQISFVKSHFSAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    let para_mem = "MKTAYIAKQRQISFVKSHFSAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAG";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID RasFam\n#=GF AC PF92001.1\nSLIME_CENT/1-60 {cent_70}\nEXACT_KRAS/1-60 {query_str}\n//\n# STOCKHOLM 1.0\n#=GF ID ParaFam\n#=GF AC PF92002.1\nPARA_CENT/1-60 {para_cent}\nPARA_MEM/1-60  {para_mem}\n//\n"
    );
    let tmp = tempfile::tempdir()?;
    let vp = tmp.path().join("mcp_query_frame.pvault");
    let mut writer =
        pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vp)?;
    let reader = std::sync::Arc::new(pvault_storage::reader::VaultReader::open(
        pvault_storage::backend::LocalMmapStorage::open(&vp)?,
    )?);
    Ok((tmp, crate::McpServer::with_shared(reader)))
}

#[test]
fn test_mcp_homolog_best_member_and_materialize_msa_query_frame_filter_and_hint()
-> anyhow::Result<()> {
    use serde_json::json;

    let query_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let (_tmp, mut mcp) = build_mcp_query_frame_test_server(query_str)?;

    let search_out = mcp.call_tool(
        "pvault_search_homologs",
        &json!({ "query": query_str, "mode": "homolog_align", "min_pct_id": 20 }),
    )?;
    let handle_id = search_out["handle_id"]
        .as_str()
        .expect("minted @h_xxxx handle")
        .to_owned();
    let hit0 = &search_out["top_hits"][0];
    assert_eq!(hit0["centroid_accession"].as_str(), Some("SLIME_CENT/1-60"));
    assert_eq!(
        hit0["best_member_accession"].as_str(),
        Some("EXACT_KRAS/1-60")
    );
    assert_eq!(hit0["best_member_pct_id"].as_u64(), Some(100));
    assert!(hit0["best_member_seq_id"].as_u64().is_some());

    let hinted = mcp.call_tool(
        "pvault_materialize_msa",
        &json!({ "target": handle_id, "where": "pct_id >= 40", "max_id": 100 }),
    )?;
    assert!(
        hinted["hint"]
            .as_str()
            .is_some_and(|h| h.contains("min_query_pct_id") && h.contains("min_query_cov")),
        "expected centroid-relative WHERE hint, got: {hinted}"
    );

    let filtered = mcp.call_tool(
        "pvault_materialize_msa",
        &json!({
            "target": handle_id,
            "where": "pct_id >= 40",
            "min_query_pct_id": 50,
            "max_id": 100
        }),
    )?;
    assert!(filtered.get("hint").is_none());
    assert!(filtered["query_filter_dropped_count"].as_u64().is_some());
    let a3m_preview = filtered["a3m_preview"].as_str().unwrap_or("");
    assert!(a3m_preview.contains("EXACT_KRAS"));
    assert!(!a3m_preview.contains("PARA_CENT"));
    assert!(!a3m_preview.contains("PARA_MEM"));

    let single_err = mcp
        .call_tool(
            "pvault_materialize_msa",
            &json!({ "target": 0, "min_query_pct_id": 50 }),
        )
        .expect_err("single-cluster target without query must reject min_query_pct_id");
    assert!(single_err.to_string().contains("query-anchored"));

    let cf_err = mcp
        .call_tool(
            "pvault_materialize_msa",
            &json!({ "target": format!(">Q\n{query_str}"), "min_query_cov": 70 }),
        )
        .expect_err("ColabFold FASTA target must reject min_query_cov");
    assert!(cf_err.to_string().contains("ColabFold"));
    Ok(())
}

type W2aP3dReaderArc = std::sync::Arc<
    pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
>;

fn build_w2a_p3d_archives(
    dir: &std::path::Path,
    seq_joined: &str,
) -> anyhow::Result<(W2aP3dReaderArc, W2aP3dReaderArc)> {
    use pvault_core::types::{
        CanonicalSpan0, CofactorCode, ExperimentalResolution, Residue, StructureSource, TaxId,
    };
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use std::sync::Arc;

    let res_joined: Vec<Residue> = seq_joined
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let deg = core::f32::consts::PI / 180.0;
    let helix_angles = vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); res_joined.len()];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&res_joined, &helix_angles);
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
    let mut frame_exp =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&res_joined, &atoms, None)?;
    frame_exp.quality_q = vec![37u8; res_joined.len()]; // B = 18.5 A^2
    let mut frame_pred = frame_exp.clone();
    frame_pred.quality_q = vec![96u8; res_joined.len()]; // pLDDT = 96
    let span =
        CanonicalSpan0::from_raw(0, u16::try_from(res_joined.len()).expect("len")).expect("span");

    let p3d_path = dir.join("structures.p3d");
    let mut p3d_w = StructureVaultWriter::new();
    p3d_w.add_chain(P3dChainInput {
        accession: "4C5O_H".to_owned(),
        secondary_accession: Some("SP_JOINED".to_owned()),
        description: "FAD oxidoreductase chain H".to_owned(),
        tax_id: TaxId::new(9606),
        residues: res_joined.clone(),
        span,
        resolution: ExperimentalResolution::from_angstroms(1.90),
        source: StructureSource::WwPdb,
        col0_quality_q: 37,
        col1_worst_quality_q: 37,
        states_3di: states_3di.clone(),
        state0_frame: frame_exp.clone(),
        variants: Vec::new(),
        bound_cofactors: vec![CofactorCode::from_ascii_trimmed("FAD").expect("FAD")],
        cofactor_contact_positions: vec![4, 8],
    })?;
    p3d_w.add_chain(P3dChainInput {
        accession: "4C5O_X".to_owned(),
        secondary_accession: None,
        description: "Apo structural twin chain X".to_owned(),
        tax_id: TaxId::new(9606),
        residues: res_joined.clone(),
        span,
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 96,
        col1_worst_quality_q: 96,
        states_3di: states_3di.clone(),
        state0_frame: frame_pred,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    p3d_w.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);

    let p3d_alt_path = dir.join("structures_alt.p3d");
    let mut p3d_alt_w = StructureVaultWriter::new();
    p3d_alt_w.add_chain(P3dChainInput {
        accession: "9ALT_A".to_owned(),
        secondary_accession: None,
        description: "Alternate p3d chain".to_owned(),
        tax_id: TaxId::new(9606),
        residues: res_joined,
        span,
        resolution: ExperimentalResolution::from_angstroms(2.10),
        source: StructureSource::WwPdb,
        col0_quality_q: 37,
        col1_worst_quality_q: 37,
        states_3di,
        state0_frame: frame_exp,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    p3d_alt_w.finish(&p3d_alt_path)?;
    let p3d_alt = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_alt_path,
    )?)?);
    Ok((p3d, p3d_alt))
}

type W2aStructureFixture = (
    crate::McpServer<pvault_storage::backend::LocalMmapStorage>,
    std::sync::Arc<
        pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    >,
    std::sync::Arc<
        pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    >,
);

fn build_w2a_structure_handles_fixture(
    dir: &std::path::Path,
) -> anyhow::Result<W2aStructureFixture> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    // 40-aa helical chain shared between sprot (SP_JOINED) and p3d (4C5O_H, FAD-bound; 4C5O_X, unjoined).
    let seq_joined = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let seq_other = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV";
    let sto_sp = format!(
        "# STOCKHOLM 1.0\n#=GF ID JoinedFam\n#=GF AC PF88001.1\nSP_JOINED/1-40 {seq_joined}\nSP_OTHER/1-40  {seq_other}\n//\n"
    );
    let sp_path = dir.join("sprot.pvault");
    let mut w_sp = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_sp.as_bytes()), |c| w_sp.add_cluster(c))?;
    w_sp.finish(&sp_path)?;
    let r_sp = Arc::new(VaultReader::open(LocalMmapStorage::open(&sp_path)?)?);

    // Second vault with NO joined sequences for unjoined structural_3di testing.
    let sto_unjoined = "# STOCKHOLM 1.0\n#=GF ID UnjoinedFam\n#=GF AC PF88002.1\nUNJ_ONLY/1-40 WWWWWWWWWWCCCCCCCCCCPPPPPPPPPPGGGGGGGGGG\n//\n";
    let unj_path = dir.join("unjoined.pvault");
    let mut w_unj = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_unjoined.as_bytes()), |c| {
        w_unj.add_cluster(c)
    })?;
    w_unj.finish(&unj_path)?;
    let r_unj = Arc::new(VaultReader::open(LocalMmapStorage::open(&unj_path)?)?);

    let (p3d, p3d_alt) = build_w2a_p3d_archives(dir, seq_joined)?;
    let svc_sp = pvault_query::service::VaultService::new(Arc::clone(&r_sp))
        .with_structure_vault(Arc::clone(&p3d));
    let svc_unj = pvault_query::service::VaultService::new(Arc::clone(&r_unj))
        .with_structure_vault(Arc::clone(&p3d));
    let mcp = crate::McpServer::with_shared(Arc::clone(&r_sp))
        .with_structure_vault(Arc::clone(&p3d))
        .with_named_vault("sprot", svc_sp)
        .with_named_vault("unjoined", svc_unj)
        .with_default_vault_name("sprot");
    Ok((mcp, p3d, p3d_alt))
}

#[test]
fn test_w2a_dual_structure_handles_boolean_and_unjoined() -> anyhow::Result<()> {
    use serde_json::json;

    let tmp = tempfile::tempdir()?;
    let (mut mcp, _p3d, _p3d_alt) = build_w2a_structure_handles_fixture(tmp.path())?;

    // 1. Single-vault structural_3di mints a Dual handle working in BOTH FROM structures AND FROM <vault>.
    let sh_dual = mcp.call_tool(
        "pvault_search_homologs",
        &json!({ "vault": "sprot", "mode": "structural_3di", "query": "4C5O_H", "limit": 10 }),
    )?;
    let h_dual = sh_dual["handle_id"]
        .as_str()
        .expect("dual @h_xxxx handle")
        .to_owned();
    let q_struct_and = mcp.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM structures WHERE {h_dual} AND cofactor = 'FAD'") }),
    )?;
    assert_eq!(q_struct_and["matched_chain_count"].as_u64(), Some(1));
    assert_eq!(q_struct_and["chains"][0]["accession"], "4C5O_H");
    let h_fad = q_struct_and["handle_id"]
        .as_str()
        .expect("FROM structures must mint StructureOnly handle")
        .to_owned();

    // Bare handle reuse in FROM structures must not mint a duplicate handle.
    let before_count = mcp.handles.stats().active_handles;
    let q_bare = mcp.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM structures WHERE {h_fad}") }),
    )?;
    assert_eq!(q_bare["handle_id"].as_str(), Some(h_fad.as_str()));
    assert_eq!(mcp.handles.stats().active_handles, before_count);

    // Boolean NOT combination in FROM structures: @h_dual AND NOT @h_fad -> 4C5O_X only.
    let q_not = mcp.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM structures WHERE {h_dual} AND NOT {h_fad}") }),
    )?;
    assert_eq!(q_not["matched_chain_count"].as_u64(), Some(1));
    assert_eq!(q_not["chains"][0]["accession"], "4C5O_X");

    // Same Dual handle works seamlessly in FROM sprot!
    let q_seq = mcp.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM sprot WHERE {h_dual}") }),
    )?;
    assert_eq!(q_seq["matched_seq_count"].as_u64(), Some(1));
    assert_eq!(q_seq["records"][0]["accession"], "SP_JOINED/1-40");

    // 2. Unjoined single-vault structural_3di mints StructureOnly handle (seq_bitmap empty, chain_bitmap non-empty).
    let sh_unj = mcp.call_tool(
        "pvault_search_homologs",
        &json!({ "vault": "unjoined", "mode": "structural_3di", "query": "4C5O_H", "limit": 10 }),
    )?;
    let h_struct_only = sh_unj["handle_id"]
        .as_str()
        .expect("unjoined structural_3di must mint StructureOnly handle")
        .to_owned();
    let q_unj_struct = mcp.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM structures WHERE {h_struct_only} AND cofactor = 'FAD'") }),
    )?;
    assert_eq!(q_unj_struct["matched_chain_count"].as_u64(), Some(1));

    // StructureOnly handle fails closed on sequence-space tools (FROM <vault>, inspect_cluster, structural_3di where=).
    for (tool, args) in [
        (
            "pvault_query",
            json!({ "query": format!("FROM sprot WHERE {h_struct_only}") }),
        ),
        ("pvault_inspect_cluster", json!({ "target": h_struct_only })),
        (
            "pvault_search_homologs",
            json!({ "vault": "sprot", "mode": "structural_3di", "query": "4C5O_H", "where": h_struct_only }),
        ),
    ] {
        let err = mcp
            .call_tool(tool, &args)
            .expect_err("StructureOnly handle must fail closed on sequence-space tool");
        assert!(
            err.to_string().contains("FROM structures"),
            "tool={tool} unexpected error: {err}"
        );
    }

    // 3. SeqOnly handle fails closed in FROM structures with crisp actionable hint.
    let q_seq_only = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM sprot WHERE len >= 20" }),
    )?;
    let h_seq_only = q_seq_only["handle_id"]
        .as_str()
        .expect("SeqOnly handle")
        .to_owned();
    let err_struct = mcp
        .call_tool(
            "pvault_query",
            &json!({ "query": format!("FROM structures WHERE {h_seq_only} AND cofactor = 'FAD'") }),
        )
        .expect_err("SeqOnly handle must fail closed in FROM structures");
    let msg = err_struct.to_string();
    assert!(
        msg.contains("has_3d = true") && msg.contains("structural_3di"),
        "expected actionable hint on SeqOnly handle in FROM structures, got: {msg}"
    );
    Ok(())
}

#[test]
fn test_w2a_structure_handles_policy_pointer_and_federation_isolation() -> anyhow::Result<()> {
    use serde_json::json;

    let tmp = tempfile::tempdir()?;
    let (mut mcp, p3d, p3d_alt) = build_w2a_structure_handles_fixture(tmp.path())?;

    let q_fad = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM structures WHERE cofactor = 'FAD'" }),
    )?;
    let h_fad = q_fad["handle_id"]
        .as_str()
        .expect("StructureOnly handle")
        .to_owned();

    // RandomCapability rejects sequential @h_0001; Disabled mints none; cross-.p3d fails closed.
    mcp.set_audit_handle_policy(crate::AuditHandlePolicy::RandomCapability);
    assert!(
        mcp.call_tool(
            "pvault_query",
            &json!({ "query": format!("FROM structures WHERE {h_fad}") }),
        )
        .is_err(),
        "RandomCapability policy must reject sequential handle in FROM structures"
    );
    let q_rand = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM structures WHERE cofactor = 'FAD'" }),
    )?;
    let h_rand = q_rand["handle_id"]
        .as_str()
        .expect("RandomCapability structure handle")
        .to_owned();
    assert!(h_rand.len() > 16);
    assert_eq!(
        mcp.call_tool(
            "pvault_query",
            &json!({ "query": format!("FROM structures WHERE {h_rand}") }),
        )?["matched_chain_count"]
            .as_u64(),
        Some(1)
    );
    mcp.set_audit_handle_policy(crate::AuditHandlePolicy::Disabled);
    let q_dis = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM structures LIMIT 2" }),
    )?;
    assert!(q_dis.get("handle_id").is_none());

    // Cross-.p3d pointer isolation: handle minted against p3d cannot be resolved against p3d_alt.
    mcp.set_audit_handle_policy(crate::AuditHandlePolicy::Enabled);
    let p3d_alt_ptr = std::sync::Arc::as_ptr(&p3d_alt) as usize;
    let p3d_ptr = std::sync::Arc::as_ptr(&p3d) as usize;
    assert_ne!(p3d_ptr, p3d_alt_ptr);
    let h_fad_id: crate::ResultSetHandleId = h_fad.parse()?;
    let cross_err = mcp
        .handles
        .get_for_structure_vault_with_policy(
            crate::AuditHandlePolicy::Enabled,
            h_fad_id,
            p3d_alt_ptr,
        )
        .expect_err("handle from p3d must fail closed against p3d_alt");
    assert!(cross_err.to_string().contains("different .p3d"));

    // Multi-.p3d federated structural_3di must omit handle_id (no cross-archive ordinal collision).
    let r_sp = mcp.service_for_vault(Some("sprot"))?.reader().clone();
    let r_unj = mcp.service_for_vault(Some("unjoined"))?.reader().clone();
    let mut mcp_multi = crate::McpServer::with_shared(std::sync::Arc::clone(&r_sp))
        .with_named_vault(
            "v1",
            pvault_query::service::VaultService::new(r_sp).with_structure_vault(p3d),
        )
        .with_named_vault(
            "v2",
            pvault_query::service::VaultService::new(r_unj).with_structure_vault(p3d_alt),
        )
        .with_default_vault_name("v1");
    let sh_multi = mcp_multi.call_tool(
        "pvault_search_homologs",
        &json!({ "vault": "all", "mode": "structural_3di", "query": "4C5O_H" }),
    )?;
    assert!(
        sh_multi.get("handle_id").is_none(),
        "multi-.p3d federated structural_3di must omit handle_id: {sh_multi}"
    );
    Ok(())
}

#[test]
fn test_w2a_select_sequence_single_row_untruncated_and_giant_cap() -> anyhow::Result<()> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::json;
    use std::io::Cursor;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let seq_400 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(10); // 400 aa (> 256, <= 4096)
    let seq_400_b = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRK".repeat(10); // 400 aa
    let seq_giant = "ACDEFGHIKLMNPQRSTVWY".repeat(225); // 4,500 aa (> 4,096)
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID MedFam\n#=GF AC PF88100.1\n\
         MED_A {seq_400}\n\
         MED_B {seq_400_b}\n\
         //\n\
         # STOCKHOLM 1.0\n#=GF ID GiantFam\n#=GF AC PF88101.1\n\
         TITIN_LIKE {seq_giant}\n\
         //\n"
    );
    let vp = tmp.path().join("seq_budget.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
    w.finish(&vp)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vp)?)?);
    let mut mcp = crate::McpServer::with_shared(Arc::clone(&reader))
        .with_named_vault(
            "sprot",
            pvault_query::service::VaultService::new(Arc::clone(&reader)),
        )
        .with_named_vault("mirror", pvault_query::service::VaultService::new(reader))
        .with_default_vault_name("sprot");

    // 1. Single-row LIMIT 1 returns full 400 aa inline without truncation.
    let q_one = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM sprot WHERE accession = 'MED_A' SELECT accession, sequence LIMIT 1" }),
    )?;
    let rec_one = &q_one["records"][0];
    assert_eq!(rec_one["sequence"].as_str(), Some(seq_400.as_str()));
    assert!(rec_one.get("sequence_truncated").is_none());

    // 2. Multi-row (returned_count == 2) keeps compact 256 aa truncation.
    let q_two = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM sprot WHERE accession IN ('MED_A', 'MED_B') SELECT accession, sequence LIMIT 2" }),
    )?;
    assert_eq!(q_two["records"][0]["sequence_truncated"], true);
    assert_eq!(q_two["records"][0]["full_length"], 400);

    // 3. Giant 4,500 aa single-row truncates cleanly at 4,096 aa with sequence_truncated=true and stays < 16 KiB.
    let q_giant = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM sprot WHERE accession = 'TITIN_LIKE' SELECT accession, sequence LIMIT 1" }),
    )?;
    let rec_giant = &q_giant["records"][0];
    assert_eq!(rec_giant["sequence_truncated"], true);
    assert_eq!(rec_giant["full_length"], 4500);
    assert!(
        rec_giant["sequence"]
            .as_str()
            .is_some_and(|s| s.starts_with(&seq_giant[..4096]) && s.contains("(+404 aa)"))
    );
    assert!(serde_json::to_vec(&q_giant)?.len() < crate::MAX_MCP_RESPONSE_BYTES);

    // 4. Federated single-row LIMIT 1 also returns full 400 aa inline without truncation.
    let q_fed_one = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM sprot UNION mirror WHERE accession = 'MED_A' SELECT accession, sequence LIMIT 1" }),
    )?;
    assert_eq!(
        q_fed_one["records"][0]["sequence"].as_str(),
        Some(seq_400.as_str())
    );
    assert!(q_fed_one["records"][0].get("sequence_truncated").is_none());
    Ok(())
}

#[test]
fn test_w2a_inspect_cluster_conservation_uri() -> anyhow::Result<()> {
    use serde_json::json;

    let tmp = tempfile::tempdir()?;
    let (mut mcp, _p3d, _p3d_alt) = build_w2a_structure_handles_fixture(tmp.path())?;

    // 1. Single-cluster pvault_inspect_cluster emits conservation_uri readable in 1 resources/read call with 3D context.
    let insp = mcp.call_tool("pvault_inspect_cluster", &json!({ "target": 0 }))?;
    let cons_uri = insp["conservation_uri"]
        .as_str()
        .expect("conservation_uri must be emitted on pvault_inspect_cluster")
        .to_owned();
    assert!(cons_uri.starts_with("pvault://artifact/r_"));
    let art_json = crate::resources::read_artifact_resource_payload_with_policy(
        &mut mcp.artifact_handles,
        mcp.audit_handle_policy,
        &cons_uri,
    )?;
    let art_env: serde_json::Value =
        serde_json::from_str(art_json["contents"][0]["text"].as_str().expect("text"))?;
    assert_eq!(art_env["kind"].as_str(), Some("cluster_conservation"));
    assert_eq!(
        art_env["mime_type"].as_str(),
        Some("text/tab-separated-values")
    );
    assert_eq!(art_env["has_more"].as_bool(), Some(false));
    let lines: Vec<&str> = art_env["text"].as_str().expect("tsv").lines().collect();
    assert_eq!(
        lines[0],
        "col\taa\tocc\th_bits\tcons\tres_3d\thse_up\tdssp\tquadrant"
    );
    assert_eq!(lines.len(), 41, "header + 40 columns");
    let col10_fields: Vec<&str> = lines[10].split('\t').collect();
    assert_eq!(col10_fields[0], "10");
    assert_eq!(col10_fields[5], "10");
    assert_eq!(col10_fields[7], "H");

    // Disabled policy omits conservation_uri cleanly.
    mcp.set_audit_handle_policy(crate::AuditHandlePolicy::Disabled);
    let insp_dis = mcp.call_tool("pvault_inspect_cluster", &json!({ "target": 0 }))?;
    assert!(insp_dis.get("conservation_uri").is_none());
    mcp.set_audit_handle_policy(crate::AuditHandlePolicy::Enabled);

    // 2. Query-anchored cross-cluster pvault_inspect_cluster also emits conservation_uri.
    let (_tmp_e59, mut mcp_e59, q_e59) = build_e59_multi_cluster_mcp_fixture()?;
    let sh_e59 = mcp_e59.call_tool(
        "pvault_search_homologs",
        &json!({ "query": q_e59, "mode": "homolog_align", "min_pct_id": 20, "min_cov": 20, "limit": 10 }),
    )?;
    let h_e59 = sh_e59["handle_id"].as_str().expect("e59 handle").to_owned();
    let insp_e59 = mcp_e59.call_tool("pvault_inspect_cluster", &json!({ "target": h_e59 }))?;
    let uri_e59 = insp_e59["conservation_uri"]
        .as_str()
        .expect("cross-cluster inspect must emit conservation_uri");
    assert!(uri_e59.starts_with("pvault://artifact/r_"));
    let art_e59 = crate::resources::read_artifact_resource_payload_with_policy(
        &mut mcp_e59.artifact_handles,
        mcp_e59.audit_handle_policy,
        uri_e59,
    )?;
    let env_e59: serde_json::Value =
        serde_json::from_str(art_e59["contents"][0]["text"].as_str().expect("text"))?;
    let lines_e59: Vec<&str> = env_e59["text"].as_str().expect("tsv").lines().collect();
    assert_eq!(lines_e59[0], "col\taa\tocc\th_bits\tcons");
    assert_eq!(lines_e59.len(), 61, "header + 60 query columns");
    Ok(())
}

#[test]
fn test_w2a_measure_3d_site_context_and_buried_cys_wire_cap() -> anyhow::Result<()> {
    use pvault_core::types::CanonicalPos1;
    use serde_json::json;

    let tmp = tempfile::tempdir()?;
    let (mut mcp, _p3d, _p3d_alt) = build_w2a_structure_handles_fixture(tmp.path())?;

    // 1. pvault_measure_3d_geometry emits r1_site / r2_site for both experimental (B=) and predicted (pLDDT=).
    let geom_exp = mcp.call_tool(
        "pvault_measure_3d_geometry",
        &json!({ "accession": "4C5O_H", "residue_pairs": [[10, 14]] }),
    )?;
    let p_exp = &geom_exp["pair_distances"][0];
    assert!(
        p_exp["r1_site"]
            .as_str()
            .is_some_and(|s| s.contains(",H,B=18.5"))
    );
    assert!(
        p_exp["r2_site"]
            .as_str()
            .is_some_and(|s| s.contains(",H,B=18.5"))
    );

    let geom_pred = mcp.call_tool(
        "pvault_measure_3d_geometry",
        &json!({ "accession": "4C5O_X", "residue_pairs": [[10, 14]] }),
    )?;
    let p_pred = &geom_pred["pair_distances"][0];
    assert!(
        p_pred["r1_site"]
            .as_str()
            .is_some_and(|s| s.contains(",H,pLDDT=96"))
    );
    assert!(serde_json::to_vec(&geom_exp)?.len() < crate::MAX_MCP_RESPONSE_BYTES);
    assert!(serde_json::to_vec(&geom_pred)?.len() < crate::MAX_MCP_RESPONSE_BYTES);

    // 2. Single-row FROM structures SELECT sequence returns full sequence inline without truncation.
    let q_st_seq = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM structures WHERE accession = '4C5O_H' SELECT accession, sequence LIMIT 1" }),
    )?;
    assert_eq!(q_st_seq["chains"][0]["accession"], "4C5O_H");
    assert_eq!(
        q_st_seq["chains"][0]["sequence"].as_str().map(str::len),
        Some(40)
    );
    assert!(q_st_seq["chains"][0].get("sequence_truncated").is_none());

    // 3. Wire-cap JSON serialization check: >32 buried_free_cysteine_positions truncates at 32 while preserving count.
    let mut sc = pvault_3d::SpatialConservationSummaryDto::<pvault_core::types::Canonical>::empty();
    sc.buried_free_cysteines_count = 40;
    sc.buried_free_cysteine_positions = (1u16..=40)
        .map(|p| CanonicalPos1::new(p).expect("pos"))
        .collect();
    let v_sc = serde_json::to_value(&sc)?;
    assert_eq!(v_sc["buried_free_cysteines_count"].as_u64(), Some(40));
    assert_eq!(
        v_sc["buried_free_cysteine_positions"]
            .as_array()
            .map(Vec::len),
        Some(32)
    );
    let surf = pvault_query::service::SurfaceGeometry3dDto::from_spatial_summary(&sc);
    assert_eq!(surf.buried_free_cysteine_positions.len(), 32);
    let v_surf = serde_json::to_value(&surf)?;
    assert_eq!(v_surf["buried_free_cysteines_count"].as_u64(), Some(40));
    assert_eq!(
        v_surf["buried_free_cysteine_positions"]
            .as_array()
            .map(Vec::len),
        Some(32)
    );
    Ok(())
}

fn build_wave12_contrast_mcp_fixture() -> anyhow::Result<(
    tempfile::TempDir,
    crate::McpServer<pvault_storage::backend::LocalMmapStorage>,
)> {
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID ContrastTestFam\n",
        "#=GF AC PF99998.1\n",
        "#=GS A1 OS Homo sapiens (OX=9606)\n",
        "#=GS A2 OS Homo sapiens (OX=9606)\n",
        "#=GS A3 OS Homo sapiens (OX=9606)\n",
        "#=GS A4 OS Homo sapiens (OX=9606)\n",
        "#=GS B1 OS Drosophila melanogaster (OX=7227)\n",
        "#=GS B2 OS Drosophila melanogaster (OX=7227)\n",
        "#=GS B3 OS Drosophila melanogaster (OX=7227)\n",
        "#=GS B4 OS Drosophila melanogaster (OX=7227)\n",
        "A1 ACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n",
        "A2 ACDEFGHIKLMNPQRSTVWYACDEFGHIKM\n",
        "A3 ACDEFGHIKLMNPQRSTVWYACDEFGHIKN\n",
        "A4 ACDEFGHIKLMNPQRSTVWYACDEFGHIKP\n",
        "B1 WWDEFGHIKLMNPQRSTVWYACDEFGHIKL\n",
        "B2 WWDEFGHIKLMNPQRSTVWYACDEFGHIKM\n",
        "B3 WWDEFGHIKLMNPQRSTVWYACDEFGHIKN\n",
        "B4 WWDEFGHIKLMNPQRSTVWYACDEFGHIKP\n",
        "//\n",
    );
    let tmp = tempfile::tempdir()?;
    let vp = tmp.path().join("wave12_mcp.pvault");
    let mut writer = VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vp)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vp)?)?;
    Ok((tmp, crate::McpServer::new(reader)))
}

#[test]
fn test_wave1_mcp_phylogeny_lg_max_leaves_altall_and_neff_basis() -> anyhow::Result<()> {
    use serde_json::json;

    let (_tmp, mut mcp) = build_wave12_contrast_mcp_fixture()?;

    // 1. Cluster inspect exposes cluster_neff + horvitz_thompson_cluster neff_basis.
    let insp = mcp.call_tool("pvault_inspect_cluster", &json!({ "target": 0 }))?;
    assert!(insp["cluster_neff"].is_number());
    assert_eq!(
        insp["neff_basis"].as_str(),
        Some("horvitz_thompson_cluster")
    );

    // 2. Single-cluster slice_subclade defaults to LgGamma4Ml, honors max_leaves, emits N<id>
    //    Newick, and spills internal_nodes + ambiguous_columns + Eick (2017) AltAll to artifact_uri.
    let slice = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "target": 0, "slice_subclade": true, "max_leaves": 4 }),
    )?;
    assert!(serde_json::to_vec(&slice)?.len() < MAX_MCP_RESPONSE_BYTES);
    assert_eq!(slice["metric"].as_str(), Some("lg_gamma4_ml"));
    assert!(slice["sampled_leaf_count"].as_u64().unwrap_or(0) <= 4);
    let nwk = slice["newick_preview"].as_str().expect("newick_preview");
    assert!(
        nwk.contains(")N"),
        "Expected alphanumeric N<id> internal Newick labels: {nwk}"
    );
    assert!(
        slice["ancestral_reconstruction"]
            .get("alt_all_fasta_sequence")
            .is_none(),
        "AltAll must spill to artifact_uri (0 B added to MCP inline wire)"
    );

    let art_uri = slice["artifact_uri"].as_str().expect("artifact_uri");
    let art_res = crate::resources::read_artifact_resource_payload_with_policy(
        &mut mcp.artifact_handles,
        mcp.audit_handle_policy,
        art_uri,
    )?;
    let art_env: serde_json::Value =
        serde_json::from_str(art_res["contents"][0]["text"].as_str().expect("text"))?;
    let bundle: serde_json::Value =
        serde_json::from_str(art_env["text"].as_str().expect("bundle json"))?;
    assert!(
        !bundle["internal_nodes"]
            .as_array()
            .expect("internal_nodes")
            .is_empty(),
        "spilled bundle must contain internal_nodes"
    );
    let asr_obj = &bundle["ancestral_reconstruction"];
    assert!(asr_obj["alt_all_fasta_sequence"].is_string());
    assert!(asr_obj["alt_all_substituted_count"].is_u64());
    assert!(
        asr_obj["alt_all_criterion"]
            .as_str()
            .is_some_and(|s| s.contains("Eick et al. 2017"))
    );
    assert!(asr_obj["ambiguous_columns"].is_array());
    Ok(())
}

#[test]
fn test_wave2_mcp_contrast_dispatch_matrix_and_frame_budget() -> anyhow::Result<()> {
    use serde_json::json;

    let (_tmp, mut mcp) = build_wave12_contrast_mcp_fixture()?;

    // 1. Single-cluster WHERE vs WHERE.
    let c_where = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({
            "target": 0,
            "where": "tax_id = 9606",
            "contrast_with": "tax_id = 7227"
        }),
    )?;
    assert!(serde_json::to_vec(&c_where)?.len() < MAX_MCP_RESPONSE_BYTES);
    assert_eq!(
        c_where["alignment_frame"].as_str(),
        Some("single_cluster_centroid")
    );
    assert!(
        c_where["top_sdps"][0]["jsd_bits"].as_f64().unwrap_or(0.0) > 0.99,
        "Columns 1-2 (A/C vs W/W) must achieve JSD ~ 1.0 bit"
    );
    assert!(
        c_where["artifact_uri"]
            .as_str()
            .is_some_and(|u| u.starts_with("pvault://artifact/r_"))
    );

    // 2. @h_A vs @h_B and @h_A vs WHERE.
    let qa = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default WHERE tax_id = 9606 LIMIT 10" }),
    )?;
    let qb = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default WHERE tax_id = 7227 LIMIT 10" }),
    )?;
    let ha = qa["handle_id"].as_str().expect("ha").to_owned();
    let hb = qb["handle_id"].as_str().expect("hb").to_owned();

    let c_handles = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "target": ha, "contrast_with": hb }),
    )?;
    assert!(serde_json::to_vec(&c_handles)?.len() < MAX_MCP_RESPONSE_BYTES);
    assert_eq!(c_handles["group_a"]["raw_count"].as_u64(), Some(4));
    assert_eq!(c_handles["group_b"]["raw_count"].as_u64(), Some(4));
    assert!(c_handles["top_sdps"][0]["jsd_bits"].as_f64().unwrap_or(0.0) > 0.99);

    let c_mixed = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "target": ha, "contrast_with": "tax_id = 7227" }),
    )?;
    assert!(c_mixed["top_sdps"][0]["jsd_bits"].as_f64().unwrap_or(0.0) > 0.99);

    // 3. Fail-closed dispatch guards.
    assert!(
        mcp.call_tool(
            "pvault_inspect_cluster",
            &json!({ "target": 0, "where": "tax_id = 9606", "contrast_with": "tax_id = 7227", "slice_subclade": true }),
        )
        .is_err()
    );
    assert!(
        mcp.call_tool(
            "pvault_inspect_cluster",
            &json!({ "target": 0, "contrast_with": "tax_id = 7227" }),
        )
        .is_err()
    );
    Ok(())
}

fn build_wave2_cross_cluster_contrast_mcp_fixture() -> anyhow::Result<(
    tempfile::TempDir,
    crate::McpServer<pvault_storage::backend::LocalMmapStorage>,
    &'static str,
)> {
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    // Two distinct clusters both sharing strong homology to the 40-aa query `q`, with a planted
    // query-frame SDP at 1-based column 5 (`C` in OX=9606 vs `W` in OX=7227) across BOTH clusters.
    let q = "MKVLCAIIVGACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID CrossFamA\n",
        "#=GF AC PF90001.1\n",
        "#=GS CA1 OS Homo sapiens (OX=9606)\n",
        "#=GS CA2 OS Homo sapiens (OX=9606)\n",
        "#=GS CB1 OS Drosophila melanogaster (OX=7227)\n",
        "#=GS CB2 OS Drosophila melanogaster (OX=7227)\n",
        "CA1 MKVLCAIIVGACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n",
        "CA2 MKVLCAIIVGACDEFGHIKLMNPQRSTVWYACDEFGHIKM\n",
        "CB1 MKVLWAIIVGACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n",
        "CB2 MKVLWAIIVGACDEFGHIKLMNPQRSTVWYACDEFGHIKM\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID CrossFamB\n",
        "#=GF AC PF90002.1\n",
        "#=GS DA1 OS Homo sapiens (OX=9606)\n",
        "#=GS DA2 OS Homo sapiens (OX=9606)\n",
        "#=GS DB1 OS Drosophila melanogaster (OX=7227)\n",
        "#=GS DB2 OS Drosophila melanogaster (OX=7227)\n",
        "DA1 MKVLCAIIVGACDEFGHIKLMNPQRSTVWYACDEFGHIKN\n",
        "DA2 MKVLCAIIVGACDEFGHIKLMNPQRSTVWYACDEFGHIKP\n",
        "DB1 MKVLWAIIVGACDEFGHIKLMNPQRSTVWYACDEFGHIKN\n",
        "DB2 MKVLWAIIVGACDEFGHIKLMNPQRSTVWYACDEFGHIKP\n",
        "//\n",
    );
    let tmp = tempfile::tempdir()?;
    let vp = tmp.path().join("wave2_cross_contrast.pvault");
    let mut writer = VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vp)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vp)?)?;
    Ok((tmp, crate::McpServer::new(reader), q))
}

#[test]
fn test_wave2_mcp_cross_cluster_contrast_and_disjoint_handle_guard() -> anyhow::Result<()> {
    use serde_json::json;

    let (_tmp, mut mcp, q) = build_wave2_cross_cluster_contrast_mcp_fixture()?;

    // 1. Homology search mints a multi-cluster handle with HandleQueryProvenance.
    let sh_all = mcp.call_tool(
        "pvault_search_homologs",
        &json!({ "query": q, "mode": "homolog_align", "min_pct_id": 20, "min_cov": 50, "limit": 20 }),
    )?;
    let h_all = sh_all["handle_id"].as_str().expect("h_all").to_owned();
    assert_eq!(sh_all["matched_cluster_count"].as_u64(), Some(2));

    let q_sub_a = mcp.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM default WHERE {h_all} AND tax_id = 9606 LIMIT 20") }),
    )?;
    let q_sub_b = mcp.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM default WHERE {h_all} AND tax_id = 7227 LIMIT 20") }),
    )?;
    let h1 = q_sub_a["handle_id"].as_str().expect("h1").to_owned();
    let h2 = q_sub_b["handle_id"].as_str().expect("h2").to_owned();
    assert_eq!(q_sub_a["matched_cluster_count"].as_u64(), Some(2));
    assert_eq!(q_sub_b["matched_cluster_count"].as_u64(), Some(2));

    // 2. Provenance-backed cross-cluster @h_A vs @h_B contrast (`contrast_handle_against_handle`).
    let c_cross = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "target": h1, "contrast_with": h2 }),
    )?;
    assert!(serde_json::to_vec(&c_cross)?.len() < MAX_MCP_RESPONSE_BYTES);
    assert_eq!(
        c_cross["alignment_frame"].as_str(),
        Some("cross_cluster_query")
    );
    assert_eq!(c_cross["top_sdps"][0]["col_1based"].as_u64(), Some(5));
    assert!(c_cross["top_sdps"][0]["jsd_bits"].as_f64().unwrap_or(0.0) > 0.99);
    assert!(
        c_cross["artifact_uri"]
            .as_str()
            .is_some_and(|u| u.starts_with("pvault://artifact/r_"))
    );

    // 3. Provenance-backed cross-cluster @h_A vs raw WHERE (`contrast_handle_against_where`).
    let c_mixed = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "target": h1, "contrast_with": "tax_id = 7227" }),
    )?;
    assert!(serde_json::to_vec(&c_mixed)?.len() < MAX_MCP_RESPONSE_BYTES);
    assert_eq!(
        c_mixed["alignment_frame"].as_str(),
        Some("cross_cluster_query")
    );
    assert_eq!(c_mixed["top_sdps"][0]["col_1based"].as_u64(), Some(5));
    assert!(c_mixed["top_sdps"][0]["jsd_bits"].as_f64().unwrap_or(0.0) > 0.99);

    // 4. E64: Disjoint homologous single-cluster handles (>= 30% ID) auto-anchor symmetrically
    //    into a unified cross_cluster_union_anchor contrast frame.
    let q_c0 = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default WHERE cluster_id = 0 LIMIT 10" }),
    )?;
    let q_c1 = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default WHERE cluster_id = 1 LIMIT 10" }),
    )?;
    let hc0 = q_c0["handle_id"].as_str().expect("hc0").to_owned();
    let hc1 = q_c1["handle_id"].as_str().expect("hc1").to_owned();
    let c_union = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "target": hc0, "contrast_with": hc1 }),
    )?;
    assert_eq!(
        c_union["alignment_frame"].as_str(),
        Some("cross_cluster_union_anchor")
    );
    assert_eq!(c_union["anchor_cluster_id"].as_u64(), Some(0));
    assert_eq!(
        c_union["anchor_origin"].as_str(),
        Some("auto_largest_cluster")
    );
    Ok(())
}

fn build_e64_mcp_3di_server() -> anyhow::Result<(
    tempfile::TempDir,
    crate::McpServer<pvault_storage::backend::LocalMmapStorage>,
)> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, StructureSource, TaxId, TopologyMode};
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::f32::consts::PI;
    use std::io::Cursor;
    use std::sync::Arc;

    let cl0_a = "MKTAYIAKQAQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNL";
    let cl0_b = "MKTAYIAKQWQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNV";
    let cl1_a = "WFHNPCDEMAHPWTGNRDGYKWVFFKMEPMQDWCNVMRKWFHNPCEKW";
    let cl1_b = "WFHNPCDEMWHPWTGNRDGYKWVFFKMEPMQDWCNVMRKWFHNPCEKR";
    let sto_joined = format!(
        "# STOCKHOLM 1.0\n#=GF ID FormI\n#=GF AC PF95001.1\n\
         #=GS P95001 OS Homo sapiens (OX=9606)\n#=GS P95002 OS Drosophila melanogaster (OX=7227)\n\
         P95001 {cl0_a}\nP95002 {cl0_b}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FormII\n#=GF AC PF95002.1\n\
         #=GS P95003 OS Homo sapiens (OX=9606)\n#=GS P95004 OS Drosophila melanogaster (OX=7227)\n\
         P95003 {cl1_a}\nP95004 {cl1_b}\n//\n"
    );
    let sto_unjoined = "# STOCKHOLM 1.0\n#=GF ID UnjoinedFam\n#=GF AC PF95999.1\nUNJOINED_1 AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n//\n";

    let tmp = tempfile::tempdir()?;
    let vp_joined = tmp.path().join("e64_joined.pvault");
    let vp_unjoined = tmp.path().join("e64_unjoined.pvault");
    let mut w1 = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_joined.as_bytes()), |c| w1.add_cluster(c))?;
    w1.finish(&vp_joined)?;
    let mut w2 = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_unjoined.as_bytes()), |c| w2.add_cluster(c))?;
    w2.finish(&vp_unjoined)?;

    let p3d_path = tmp.path().join("e64_mcp.p3d");
    let mut pw = StructureVaultWriter::new();
    let angles: Vec<(f32, f32, f32)> = (0..48)
        .map(|i| {
            if (22..=26).contains(&i) {
                (-90.0 * PI / 180.0, 120.0 * PI / 180.0, PI)
            } else {
                (-60.0 * PI / 180.0, -45.0 * PI / 180.0, PI)
            }
        })
        .collect();
    for (acc, seq_str, tax) in [("P95001", cl0_a, 9606u32), ("P95003", cl1_a, 9606u32)] {
        let res: Vec<pvault_core::types::Residue> = seq_str
            .bytes()
            .filter_map(pvault_core::types::Residue::from_ascii)
            .collect();
        let atoms = synthesize_ideal_backbone(&res, &angles);
        let frame0 = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None)?;
        let states_3di = extract_3di_sequence(&atoms);
        pw.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: None,
            description: format!("Fold {acc}"),
            tax_id: TaxId::new(tax),
            span: CanonicalSpan0::from_raw(0, 48).expect("span48"),
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 92,
            col1_worst_quality_q: 88,
            residues: res,
            states_3di,
            state0_frame: frame0,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    pw.finish(&p3d_path)?;

    let r_joined = Arc::new(VaultReader::open(LocalMmapStorage::open(&vp_joined)?)?);
    let r_unjoined = Arc::new(VaultReader::open(LocalMmapStorage::open(&vp_unjoined)?)?);
    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let svc_joined =
        VaultService::new(Arc::clone(&r_joined)).with_structure_vault(Arc::clone(&p3d));
    let svc_unjoined = VaultService::new(Arc::clone(&r_unjoined)).with_structure_vault(p3d);
    let mcp = crate::McpServer::with_shared(Arc::clone(&r_joined))
        .with_default_vault_name("joined")
        .with_named_vault("joined", svc_joined)
        .with_named_vault("unjoined", svc_unjoined);
    Ok((tmp, mcp))
}

#[test]
fn test_e64_mcp_structural_3di_dual_provenance_and_structure_only_guard() -> anyhow::Result<()> {
    use serde_json::json;
    let (_tmp, mut mcp) = build_e64_mcp_3di_server()?;

    let sh_3di = mcp.call_tool(
        "pvault_search_homologs",
        &json!({ "vault": "joined", "mode": "structural_3di", "query": "P95001", "limit": 10 }),
    )?;
    let h_3di = sh_3di["handle_id"]
        .as_str()
        .expect("Dual 3Di handle")
        .to_owned();
    let q_narrow = mcp.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM joined WHERE {h_3di} AND len >= 40 LIMIT 10") }),
    )?;
    let h_narrow = q_narrow["handle_id"]
        .as_str()
        .expect("narrowed 3Di handle")
        .to_owned();

    let insp_3di = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "vault": "joined", "target": h_narrow }),
    )?;
    assert!(serde_json::to_vec(&insp_3di)?.len() < MAX_MCP_RESPONSE_BYTES);
    assert_eq!(
        insp_3di["alignment_basis"].as_str(),
        Some("query_anchored_cross_cluster_a3m")
    );
    assert!(
        insp_3di["cluster_alignments"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|a| a["alignment_method"] == "joint_1d_3di"))
    );

    let msa_3di = mcp.call_tool(
        "pvault_materialize_msa",
        &json!({ "vault": "joined", "target": h_narrow, "max_sequences": 16 }),
    )?;
    assert!(serde_json::to_vec(&msa_3di)?.len() < MAX_MCP_RESPONSE_BYTES);
    assert_eq!(
        msa_3di["alignment_basis"].as_str(),
        Some("query_anchored_cross_cluster_a3m")
    );

    let contrast_3di = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "vault": "joined", "target": h_narrow, "contrast_with": "tax_id = 7227" }),
    )?;
    assert!(serde_json::to_vec(&contrast_3di)?.len() < MAX_MCP_RESPONSE_BYTES);
    assert_eq!(
        contrast_3di["alignment_frame"].as_str(),
        Some("cross_cluster_query")
    );

    let sh_unjoined = mcp.call_tool(
        "pvault_search_homologs",
        &json!({ "vault": "unjoined", "mode": "structural_3di", "query": "P95001", "limit": 10 }),
    )?;
    let h_struct_only = sh_unjoined["handle_id"]
        .as_str()
        .expect("StructureOnly handle")
        .to_owned();
    assert!(
        mcp.call_tool(
            "pvault_inspect_cluster",
            &json!({ "vault": "unjoined", "target": h_struct_only }),
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn test_e64_mcp_union_handle_slice_and_contrast() -> anyhow::Result<()> {
    use serde_json::json;
    let (_tmp, mut mcp) = build_e64_mcp_3di_server()?;

    let hc0 = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM joined WHERE cluster_id = 0 LIMIT 10" }),
    )?["handle_id"]
        .as_str()
        .expect("hc0")
        .to_owned();
    let hc1 = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM joined WHERE cluster_id = 1 LIMIT 10" }),
    )?["handle_id"]
        .as_str()
        .expect("hc1")
        .to_owned();
    let h_union = mcp.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM joined WHERE {hc0} OR {hc1} LIMIT 10") }),
    )?["handle_id"]
        .as_str()
        .expect("h_union")
        .to_owned();
    let u_slice = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "vault": "joined", "target": h_union, "slice_subclade": true }),
    )?;
    assert_eq!(
        u_slice["alignment_basis"].as_str(),
        Some("union_anchored_cross_cluster_a3m")
    );
    assert!(u_slice["newick_preview"].is_string());
    assert!(u_slice["handle_id"].is_string());
    let u_contrast = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "vault": "joined", "target": h_union, "contrast_with": "tax_id = 7227" }),
    )?;
    assert_eq!(
        u_contrast["alignment_frame"].as_str(),
        Some("cross_cluster_union_anchor")
    );
    Ok(())
}

#[test]
fn test_artifact_receipt_ttl_and_expires_at_consistent_across_all_download_url_tools()
-> anyhow::Result<()> {
    use crate::SunkArtifactReceipt;
    use crate::compaction::fit_tool_call_response;
    use serde_json::json;
    use std::sync::Arc;

    let (_tmp, base_mcp) = build_e64_mcp_3di_server()?;

    // 1. Local stdio transport: download_url, ttl_seconds, and expires_at are strictly omitted.
    let mut stdio_mcp = base_mcp;
    let stdio_msa = stdio_mcp.call_tool(
        "pvault_materialize_msa",
        &json!({ "vault": "joined", "target": 0 }),
    )?;
    assert!(stdio_msa.get("download_url").is_none());
    assert!(stdio_msa.get("ttl_seconds").is_none());
    assert!(stdio_msa.get("expires_at").is_none());

    let stdio_contrast = stdio_mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "vault": "joined", "target": 0, "where": "tax_id = 9606", "contrast_with": "tax_id = 7227" }),
    )?;
    assert!(stdio_contrast.get("download_url").is_none());
    assert!(stdio_contrast.get("ttl_seconds").is_none());
    assert!(stdio_contrast.get("expires_at").is_none());

    // 2. Remote HTTP transport: EVERY tool emitting download_url emits ttl_seconds + expires_at
    //    atomically and fits strictly under INV-5.1 (< 16,384 B).
    let expected_ttl = 1_800u64;
    let expected_exp = "2026-12-28T19:00:00Z";
    let (_tmp2, base_remote) = build_e64_mcp_3di_server()?;
    let mut remote = base_remote.with_artifact_sink(Arc::new(move |_bytes| {
        Some(SunkArtifactReceipt::with_ttl(
            "/result/download/mcp_test_receipt",
            expected_ttl,
            expected_exp,
        ))
    }));
    remote.set_artifact_base_origin(Some("https://pvault.example.org".to_owned()));

    let assert_receipt = |name: &str, val: &serde_json::Value| {
        assert_eq!(
            val["download_url"].as_str(),
            Some("https://pvault.example.org/result/download/mcp_test_receipt"),
            "{name}: missing or wrong download_url: {val}"
        );
        assert_eq!(
            val["ttl_seconds"].as_u64(),
            Some(expected_ttl),
            "{name}: missing or wrong ttl_seconds: {val}"
        );
        assert_eq!(
            val["expires_at"].as_str(),
            Some(expected_exp),
            "{name}: missing or wrong expires_at: {val}"
        );
        let frame = fit_tool_call_response(json!(1), val.clone()).expect("fit frame");
        assert!(
            frame.len() < MAX_MCP_RESPONSE_BYTES,
            "{name}: frame {} B >= {}",
            frame.len(),
            MAX_MCP_RESPONSE_BYTES
        );
    };

    // (a) pvault_materialize_msa (monomer)
    let msa_mono = remote.call_tool(
        "pvault_materialize_msa",
        &json!({ "vault": "joined", "target": 0 }),
    )?;
    assert_receipt("materialize_msa_monomer", &msa_mono);

    // (b) pvault_materialize_msa (ColabFold multimer tar.gz)
    let msa_multi = remote.call_tool(
        "pvault_materialize_msa",
        &json!({
            "vault": "joined",
            "target": ">A\nMKKLLVVAAGGGTTTSSSQQ\n>B\nACDEFGHIKLMNPQRSTVWY\n",
            "mode": "all"
        }),
    )?;
    assert_receipt("materialize_msa_multimer", &msa_multi);

    // (c) pvault_inspect_cluster (slice_subclade=true)
    let sub = remote.call_tool(
        "pvault_inspect_cluster",
        &json!({ "vault": "joined", "target": 0, "slice_subclade": true }),
    )?;
    assert_receipt("inspect_cluster_subclade", &sub);

    // (d) pvault_inspect_cluster (contrast_with)
    let contrast = remote.call_tool(
        "pvault_inspect_cluster",
        &json!({ "vault": "joined", "target": 0, "where": "tax_id = 9606", "contrast_with": "tax_id = 7227" }),
    )?;
    assert_receipt("inspect_cluster_contrast", &contrast);

    // (e) Direct write_or_sink_artifact helper paths used by exportable query/search/lookup envelopes
    let dest = remote.write_or_sink_artifact(None, b"col1\tcol2\n1\t2\n".to_vec())?;
    let (out_p, rec) = dest.into_parts();
    assert!(out_p.is_none());
    let mut obj = serde_json::Map::new();
    super::stamp_sunk_artifact_fields(&mut obj, rec.as_ref());
    assert_receipt(
        "stamp_sunk_artifact_fields",
        &serde_json::Value::Object(obj),
    );

    // (f) Unavailable / empty-URL sink fails closed with zero empty download_url or ttl_seconds
    let (_tmp3, base_fail) = build_e64_mcp_3di_server()?;
    let fail_remote = base_fail.with_artifact_sink(Arc::new(|_| None));
    let fail_dest = fail_remote.write_or_sink_artifact(None, b"data".to_vec())?;
    assert_eq!(fail_dest, super::ArtifactDestination::Unavailable);
    let mut empty_obj = serde_json::Map::new();
    let (_, none_rec) = fail_dest.into_parts();
    super::stamp_sunk_artifact_fields(&mut empty_obj, none_rec.as_ref());
    assert!(empty_obj.is_empty());

    Ok(())
}

#[test]
fn test_e63_mcp_ml_nni_outgroup_and_convergence_wire_budget_and_fail_closed() -> anyhow::Result<()>
{
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::json;
    use std::fmt::Write as _;
    use std::io::Cursor;

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID E63McpTest\n#=GF AC PF83900.1\n");
    let rows = [
        ("ING_A1", "WWWWWWWWWWWWWWWWAAAAACDEFGHIKLMNPQRSTVWY"),
        ("ING_A2", "WWWWWWWWWWWWWWWWAAAATCDEFGHIKLMNPQRSTVWY"),
        ("ING_A3", "WWWWWWWWWWWWWWWWAAAASCDEFGHIKLMNPQRSTVWY"),
        ("ING_B1", "FFFFFFFFFFFFFFFFVVVVVCDEFGHIKLMNPQRSTVWY"),
        ("ING_B2", "FFFFFFFFFFFFFFFFVVVVICDEFGHIKLMNPQRSTVWY"),
        ("ING_B3", "FFFFFFFFFFFFFFFFVVVVLCDEFGHIKLMNPQRSTVWY"),
        ("OUT_01", "YYYYYYYYYYYYYYYYDDDDDKLMNPQRSTVWYACDEFGH"),
        ("OUT_02", "YYYYYYYYYYYYYYYYDDDDEKLMNPQRSTVWYACDEFGH"),
    ];
    for (id, seq) in rows {
        let _ = writeln!(sto, "{id:<12} {seq}");
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("e63_mcp.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let mut mcp = crate::McpServer::new(reader);

    // 1. Default slice_subclade=true uses MlNni for M <= 128, emits log_likelihood + gamma_alpha + abayes_support in artifact
    let slice = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "target": 0, "slice_subclade": true, "outgroup": "OUT_01" }),
    )?;
    assert!(serde_json::to_vec(&slice)?.len() < MAX_MCP_RESPONSE_BYTES);
    assert_eq!(slice["algorithm"].as_str(), Some("ml_nni"));
    assert_eq!(slice["outgroup_rooted"].as_bool(), Some(true));
    assert_eq!(slice["outgroup_leaf_count"].as_u64(), Some(1));
    assert!(slice["log_likelihood"].as_f64().is_some());
    assert!(slice["gamma_alpha"].as_f64().is_some());

    // 2. scan_convergence=true stays strictly under INV-5.1 (< 16,384 B) and spills full tables to artifact_uri
    let conv = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "target": 0, "outgroup": "OUT_01", "scan_convergence": true }),
    )?;
    let conv_bytes = serde_json::to_vec(&conv).expect("serialize convergence response");
    let conv_wire = crate::tools::structure_3d::estimated_text_content_frame_bytes(&conv_bytes);
    assert!(
        conv_wire < MAX_MCP_RESPONSE_BYTES,
        "MCP convergence wire {conv_wire} must stay < {MAX_MCP_RESPONSE_BYTES} B (INV-5.1)"
    );
    assert_eq!(conv["outgroup_rooted"].as_bool(), Some(true));
    assert!(conv.get("convergence").is_some());
    assert!(conv["artifact_uri"].as_str().is_some());

    // 3. Fail-closed: contrast_with + outgroup without scan_convergence must error!
    let err_conflict = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "target": 0, "where": "len >= 10", "contrast_with": "len >= 10", "outgroup": "OUT_01" }),
    );
    assert!(
        err_conflict.is_err(),
        "contrast_with + outgroup without scan_convergence must fail closed"
    );

    // 4. Fail-closed: contrast_with + scan_convergence + node_id must error!
    let err_node = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({ "target": 0, "where": "len >= 10", "contrast_with": "len >= 10", "scan_convergence": true, "node_id": 0 }),
    );
    assert!(
        err_node.is_err(),
        "contrast_with + scan_convergence + node_id must fail closed"
    );
    Ok(())
}

#[test]
fn test_e63_mcp_single_cluster_where_cross_cluster_outgroup_scoping() -> anyhow::Result<()> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use serde_json::json;
    use std::io::Cursor;

    let sto = "\
# STOCKHOLM 1.0
#=GF ID E63TargetC0
#=GF AC PF83010.1
C0_A1        WWWWWWWWAAAACDEFGHIKLMNPQRSTVWYACDEFGHIK
C0_A2        WWWWWWWWAAATCDEFGHIKLMNPQRSTVWYACDEFGHIK
C0_B1        FFFFFFFFVVVVCDEFGHIKLMNPQRSTVWYACDEFGHIK
C0_B2        FFFFFFFFVVVICDEFGHIKLMNPQRSTVWYACDEFGHIK
//
# STOCKHOLM 1.0
#=GF ID E63OutgroupC1
#=GF AC PF83011.1
OG_C1_1      YYYYYYYYDDDDCDEFGHIKLMNPQRSTVWYACDEFGHIK
OG_C1_2      YYYYYYYYDDDECDEFGHIKLMNPQRSTVWYACDEFGHIK
//
# STOCKHOLM 1.0
#=GF ID E63UnrelatedC2
#=GF AC PF83012.1
C2_LEAK1     MMMMMMMMGGGGCDEFGHIKLMNPQRSTVWYACDEFGHIK
C2_LEAK2     MMMMMMMMGGGACDEFGHIKLMNPQRSTVWYACDEFGHIK
//
";
    let dir = tempfile::tempdir()?;
    let vault_path = dir.path().join("e63_mcp_cross_og.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let mut mcp = crate::McpServer::new(reader);

    // Mint an @h_xxxx handle for cluster 1 (the cross-cluster outgroup)
    let og_q = mcp.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default WHERE cluster_id = 1" }),
    )?;
    let og_handle = og_q["handle_id"]
        .as_str()
        .expect("outgroup handle")
        .to_owned();

    // Inspect single cluster 0 with vault-wide where='len >= 10' + cross-cluster outgroup handle.
    // Must promote to union of (cluster 0 & where) | og_handle = 6 sequences, NEVER leaking cluster 2!
    let res = mcp.call_tool(
        "pvault_inspect_cluster",
        &json!({
            "target": 0,
            "where": "len >= 10",
            "slice_subclade": true,
            "outgroup": og_handle
        }),
    )?;
    assert_eq!(res["outgroup_rooted"].as_bool(), Some(true));
    assert_eq!(res["outgroup_leaf_count"].as_u64(), Some(2));
    assert_eq!(
        res["subclade_seq_count"].as_u64(),
        Some(6),
        "Single-cluster target=0 + where + cross-cluster outgroup must NOT leak cluster 2 sequences: {res}"
    );
    Ok(())
}
