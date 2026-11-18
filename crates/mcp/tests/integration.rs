//! Single-binary integration tests for `pvault_mcp`.
#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]

use pvault_audit::{ChainSurfaceAuditDto, VaultAuditExt};
use pvault_core::types::TopologyMode;
use pvault_mcp::{
    JsonRpcRequest, MAX_MCP_RESPONSE_BYTES, MAX_MCP_TOOLS_LIST_BYTES, McpDispatchOutcome, McpServer,
};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::io::Cursor;

fn build_sample_stockholm() -> String {
    let mut out = String::new();
    for fam_idx in 0..3 {
        out.push_str("# STOCKHOLM 1.0\n");
        let _ = writeln!(out, "#=GF ID Family_{fam_idx}");
        let _ = writeln!(out, "#=GF AC PF{:05}.1", fam_idx + 1);
        for seq_idx in 0..16 {
            let seq = if seq_idx == 0 {
                "ACDEFGHIKLMNPQRSTVWY..ACDEFGHIKLMNPQRSTVWY".to_string()
            } else if seq_idx % 3 == 0 {
                "ACDEFGHIKLMNPQRSTVWY..---EFGHIKLMNPQRSTVWY".to_string()
            } else {
                "ACDEFGHIKLMNPQRSTVWYacACDEFGHIKLMNPQRSTVWY".to_string()
            };
            let ungapped_len = seq.bytes().filter(|&b| b != b'.' && b != b'-').count();
            let name = format!("SEQ_{fam_idx}_{seq_idx}/1-{ungapped_len}");
            let tax_id = if seq_idx % 2 == 0 { 9606 } else { 562 };
            let _ = writeln!(
                out,
                "#=GS {name} DE TaxID={tax_id} Sample protein {seq_idx}"
            );
            let _ = writeln!(out, "{name} {seq}");
        }
        out.push_str("//\n");
    }
    out
}

fn verify_handshake_and_scoped_search(
    server: &mut McpServer<LocalMmapStorage>,
) -> anyhow::Result<String> {
    let init_resp = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(1),
        method: "initialize".to_string(),
        params: json!({}),
    })?;
    assert!(init_resp.len() < MAX_MCP_RESPONSE_BYTES);

    let list_resp = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(2),
        method: "tools/list".to_string(),
        params: json!({}),
    })?;
    assert!(list_resp.len() < MAX_MCP_TOOLS_LIST_BYTES);
    let list_val: Value = serde_json::from_str(&list_resp)?;
    assert_eq!(
        list_val["result"]["tools"].as_array().map(Vec::len),
        Some(8)
    );

    let turn1_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(3),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_filter_metadata",
            "arguments": {
                "where": "tax_id = 9606 AND len >= 30"
            }
        }),
    })?;
    assert!(turn1_str.len() < MAX_MCP_RESPONSE_BYTES);
    let turn1_val: Value = serde_json::from_str(&turn1_str)?;
    let handle_1 = turn1_val["result"]["structuredContent"]["handle_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        turn1_val["result"]["structuredContent"]["matched_seq_count"].as_u64(),
        Some(24)
    );

    let turn2_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(4),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_filter_metadata",
            "arguments": {
                "where": format!("@{handle_1} AND motif = '[AC]-C-D-x(2)-G-H'")
            }
        }),
    })?;
    assert!(turn2_str.len() < MAX_MCP_RESPONSE_BYTES);
    let turn2_val: Value = serde_json::from_str(&turn2_str)?;
    let handle_2 = turn2_val["result"]["structuredContent"]["handle_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        turn2_val["result"]["structuredContent"]["matched_seq_count"].as_u64(),
        Some(24)
    );
    assert!(
        turn2_val["result"]["structuredContent"]["records"][0]["motif_spans"].is_array(),
        "motif_spans must be attached when motif = '...' is present in where"
    );
    Ok(handle_2)
}

fn verify_inspect_and_geometry_turns(
    server: &mut McpServer<LocalMmapStorage>,
) -> anyhow::Result<()> {
    let turn3_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(5),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_inspect_cluster",
            "arguments": {
                "cluster_id": 0
            }
        }),
    })?;
    assert!(turn3_str.len() < MAX_MCP_RESPONSE_BYTES);
    let turn3_val: Value = serde_json::from_str(&turn3_str)?;
    assert_eq!(
        turn3_val["result"]["structuredContent"]["member_count"].as_u64(),
        Some(16)
    );
    assert!(turn3_val["result"]["structuredContent"]["spatial_conservation"].is_object());

    let turn4_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(6),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_measure_3d_geometry",
            "arguments": {
                "seq_id": 0,
                "residue_pairs": [[2, 10], [5, 32]]
            }
        }),
    })?;
    assert!(turn4_str.len() < MAX_MCP_RESPONSE_BYTES);
    let turn4_val: Value = serde_json::from_str(&turn4_str)?;
    assert_eq!(
        turn4_val["result"]["structuredContent"]["pair_distances"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        turn4_val["result"]["structuredContent"]["pair_distances"][0]["r1"].as_u64(),
        Some(2),
        "echoed r1 must be 1-based"
    );
    assert_eq!(
        turn4_val["result"]["structuredContent"]["pair_distances"][0]["r2"].as_u64(),
        Some(10),
        "echoed r2 must be 1-based"
    );
    assert!(
        server
            .call_tool(
                "pvault_measure_3d_geometry",
                &json!({
                    "seq_id": 0,
                    "residue_pairs": [[0, 10]]
                }),
            )
            .is_err(),
        "0-based residue_pairs must be rejected by pvault_measure_3d_geometry"
    );
    assert!(
        turn4_val["result"]["structuredContent"]["conformation_comparison"]
            ["backbone_rmsd_angstroms"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert!(turn4_val["result"]["structuredContent"]["spatial_conservation"].is_object());
    Ok(())
}

fn verify_materialization_and_lookup_turns(
    server: &mut McpServer<LocalMmapStorage>,
    tmp_dir: &std::path::Path,
    handle_2: &str,
) -> anyhow::Result<()> {
    let a3m_out = tmp_dir.join("materialized.a3m");
    let turn5_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(7),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_materialize_msa",
            "arguments": {
                "handle_id_or_cluster_id": handle_2,
                "output_path": a3m_out.to_str().unwrap()
            }
        }),
    })?;
    assert!(turn5_str.len() < MAX_MCP_RESPONSE_BYTES);
    assert!(a3m_out.exists());
    let a3m_contents = std::fs::read_to_string(&a3m_out)?;
    assert_eq!(a3m_contents.lines().count(), 32);

    let turn6_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(8),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_lookup_accession",
            "arguments": {
                "query": "SEQ_1_",
                "mode": "prefix",
                "limit": 4
            }
        }),
    })?;
    assert!(turn6_str.len() < MAX_MCP_RESPONSE_BYTES);
    let turn6_val: Value = serde_json::from_str(&turn6_str)?;
    assert_eq!(
        turn6_val["result"]["structuredContent"]["matched_count"].as_u64(),
        Some(4)
    );
    assert!(
        turn6_val["result"]["structuredContent"]["matches"][0]["sequence"]
            .as_str()
            .is_some_and(|s| s.len() >= 30),
        "pvault_lookup_accession must return full sequence by default"
    );

    let sliced_a3m = tmp_dir.join("sliced_pf00002.a3m");
    let turn7_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(9),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_materialize_msa",
            "arguments": {
                "handle_id_or_cluster_id": "PF00002",
                "output_path": sliced_a3m.to_str().unwrap(),
                "where": "tax_id = 9606",
                "col_start": 0,
                "col_count": 10,
                "header_format": "accession"
            }
        }),
    })?;
    assert!(turn7_str.len() < MAX_MCP_RESPONSE_BYTES);
    let sliced_contents = std::fs::read_to_string(&sliced_a3m)?;
    let lines: Vec<&str> = sliced_contents.lines().collect();
    assert_eq!(lines.len(), 16);
    assert!(
        lines[0].starts_with(">SEQ_1_0/1-10"),
        "expected rebased 1-based column-sliced span header, got {}",
        lines[0]
    );
    assert_eq!(lines[1], "ACDEFGHIKL");
    for [hdr_line, seq_line] in lines.as_chunks::<2>().0 {
        let non_gap = seq_line.bytes().filter(|&b| b != b'-' && b != b'.').count();
        assert_eq!(non_gap, 10);
        assert!(hdr_line.contains("/1-10"), "unexpected header {hdr_line}");
    }
    Ok(())
}

fn verify_search_homologs_3di_where_and_ranked_exports(
    server: &mut McpServer<LocalMmapStorage>,
    tmp_dir: &std::path::Path,
) -> anyhow::Result<()> {
    // 1. Unfiltered 3Di search returns both chains (SEQ_0_0/1-40 with tax_id=9606 and SEQ_1_1/1-40 with tax_id=562)
    let all_3di = server.call_tool(
        "pvault_search_homologs",
        &json!({
            "mode": "structural_3di",
            "query": "SEQ_0_0/1-40",
            "include": ["sequence", "description"]
        }),
    )?;
    assert_eq!(all_3di["returned_count"].as_u64(), Some(2));

    // 2. 3Di search with where = "tax_id = 9606" filters top_hits to only SEQ_0_0/1-40
    let human_3di = server.call_tool(
        "pvault_search_homologs",
        &json!({
            "mode": "structural_3di",
            "query": "SEQ_0_0/1-40",
            "where": "tax_id = 9606"
        }),
    )?;
    assert_eq!(human_3di["matched_seq_count"].as_u64(), Some(1));
    assert_eq!(human_3di["returned_count"].as_u64(), Some(1));
    assert_eq!(
        human_3di["top_hits"][0]["accession"].as_str(),
        Some("SEQ_0_0/1-40")
    );
    assert_eq!(human_3di["top_hits"][0]["mean_plddt"].as_u64(), Some(92));
    assert!(human_3di["top_hits"][0].get("mean_b_factor").is_none());

    // 3. 3Di search with where = "tax_id = 562" filters top_hits to only SEQ_1_1/1-40 (experimental WwPdb -> mean_plddt elided)
    let ecoli_3di = server.call_tool(
        "pvault_search_homologs",
        &json!({
            "mode": "structural_3di",
            "query": "SEQ_0_0/1-40",
            "where": "tax_id = 562"
        }),
    )?;
    assert_eq!(ecoli_3di["matched_seq_count"].as_u64(), Some(1));
    assert_eq!(ecoli_3di["returned_count"].as_u64(), Some(1));
    assert_eq!(
        ecoli_3di["top_hits"][0]["accession"].as_str(),
        Some("SEQ_1_1/1-40")
    );
    assert!(ecoli_3di["top_hits"][0].get("mean_plddt").is_none());
    assert_eq!(
        ecoli_3di["top_hits"][0]["mean_b_factor"].as_f64(),
        Some(19.0)
    );
    let res_a = ecoli_3di["top_hits"][0]["resolution_angstroms"]
        .as_f64()
        .unwrap();
    assert!((res_a - 1.8).abs() < 1e-4, "expected 1.8, got {res_a}");

    verify_search_homologs_ranked_exports(server, tmp_dir)
}

fn verify_search_homologs_ranked_exports(
    server: &mut McpServer<LocalMmapStorage>,
    tmp_dir: &std::path::Path,
) -> anyhow::Result<()> {
    // 4. Ranked homolog_align exports (.tsv, .jsonl, .fasta) preserve alignment metrics and full sequences
    let hom_tsv = tmp_dir.join("homolog_ranked.tsv");
    let hom_exp = server.call_tool(
        "pvault_search_homologs",
        &json!({
            "mode": "homolog_align",
            "query": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
            "sort": "score_desc",
            "output_path": hom_tsv.to_str().unwrap()
        }),
    )?;
    assert_eq!(hom_exp["exported_rows"].as_u64(), Some(3));
    assert_eq!(hom_exp["sort"].as_str(), Some("score_desc"));
    let hom_tsv_text = std::fs::read_to_string(&hom_tsv)?;
    assert_eq!(hom_tsv_text.lines().count(), 4);
    assert!(
        hom_tsv_text
            .lines()
            .next()
            .unwrap()
            .contains("\tbit_score\te_value\t")
    );
    assert!(
        hom_tsv_text
            .lines()
            .nth(1)
            .unwrap()
            .contains("ACDEFGHIKLMNPQRSTVWY")
    );

    let hom_jsonl = tmp_dir.join("homolog_ranked.jsonl");
    server.call_tool(
        "pvault_search_homologs",
        &json!({
            "mode": "homolog_align",
            "query": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
            "output_path": hom_jsonl.to_str().unwrap()
        }),
    )?;
    let first_jsonl: Value =
        serde_json::from_str(std::fs::read_to_string(&hom_jsonl)?.lines().next().unwrap())?;
    assert!(first_jsonl["bit_score"].as_f64().is_some());
    assert!(
        first_jsonl["sequence"]
            .as_str()
            .is_some_and(|s| s.len() >= 40 && s.starts_with("ACDEFGHIKLMNPQRSTVWY"))
    );

    // 5. Ranked structural_3di export (.fasta and .tsv)
    let s3di_fasta = tmp_dir.join("struct_3di.fasta");
    let s3di_exp = server.call_tool(
        "pvault_search_homologs",
        &json!({
            "mode": "structural_3di",
            "query": "SEQ_0_0/1-40",
            "where": "tax_id = 9606",
            "output_path": s3di_fasta.to_str().unwrap()
        }),
    )?;
    assert_eq!(s3di_exp["exported_rows"].as_u64(), Some(1));
    let fasta_str = std::fs::read_to_string(&s3di_fasta)?;
    assert!(fasta_str.starts_with(">SEQ_0_0/1-40 "));
    assert!(fasta_str.contains("tm_score="));
    assert!(fasta_str.contains("ACDEFGHIKLMNPQRSTVWY"));
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end multi-turn agentic workflow and response size gate verification"
)]
fn test_multi_turn_agent_exploration_and_response_size_gate() -> anyhow::Result<()> {
    let raw_sto = build_sample_stockholm();
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(raw_sto.as_bytes()), |cluster| {
        writer.add_cluster(cluster)
    })?;

    let tmp_dir = std::env::temp_dir().join(format!("pvault_mcp_test_{}", std::process::id()));
    if tmp_dir.exists() {
        std::fs::remove_dir_all(&tmp_dir)?;
    }
    std::fs::create_dir_all(&tmp_dir)?;
    let vault_path = tmp_dir.join("agent_test.pvault");
    writer.finish(&vault_path)?;

    let storage = LocalMmapStorage::open(&vault_path)?;
    let reader = VaultReader::open(storage)?;

    // Build an authentic .p3d test structure vault for seq_id 0 (SEQ_0_0/1-40)
    let p3d_path = tmp_dir.join("agent_test.p3d");
    {
        use pvault_3d::conf_delta::ConformationDelta;
        use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
        use pvault_3d::state3di::extract_3di_sequence;
        use pvault_core::types::{CanonicalSpan0, SeqId, StructureSource, TaxId};
        use pvault_storage::p3d::{P3dChainInput, P3dVariantInput, StructureVaultWriter};
        use std::f32::consts::PI;

        let seq0_res = reader.decode_sequence(SeqId::new(0).unwrap())?;
        let len = seq0_res.len();
        let angles0: Vec<(f32, f32, f32)> = (0..len)
            .map(|_| (-60.0 * PI / 180.0, -45.0 * PI / 180.0, PI))
            .collect();
        let atoms0 = synthesize_ideal_backbone(&seq0_res, &angles0);
        let frame0 = AnchoredTorsionFrame::from_cartesian(&seq0_res, &atoms0, None)?;
        let mut angles1 = angles0;
        for a in &mut angles1[12..20] {
            a.0 += 0.25;
            a.1 -= 0.20;
        }
        let atoms1 = synthesize_ideal_backbone(&seq0_res, &angles1);
        let frame1 = AnchoredTorsionFrame::from_cartesian(&seq0_res, &atoms1, None)?;
        let delta1 = ConformationDelta::extract(&frame0, &frame1, 0)?;
        let states_3di = extract_3di_sequence(&atoms0);

        let mut p3d_writer = StructureVaultWriter::new();
        p3d_writer.add_chain(P3dChainInput {
            accession: "SEQ_0_0/1-40".to_owned(),
            secondary_accession: None,
            description: "Sample protein 0".to_owned(),
            tax_id: TaxId::new(9606),
            residues: seq0_res.clone(),
            span: CanonicalSpan0::from_raw(0, u16::try_from(len)?).unwrap(),
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 92,
            col1_worst_quality_q: 88,
            states_3di: states_3di.clone(),
            state0_frame: frame0.clone(),
            variants: vec![P3dVariantInput {
                delta: delta1,
                condition_dict_id: 1,
                source: StructureSource::AfdbSwissProt,
                mean_quality_q: 90,
            }],
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
        let seq1_res = reader.decode_sequence(SeqId::new(17).unwrap())?;
        let len1 = seq1_res.len();
        let angles_s1: Vec<(f32, f32, f32)> = (0..len1)
            .map(|_| (-60.0 * PI / 180.0, -45.0 * PI / 180.0, PI))
            .collect();
        let atoms_s1 = synthesize_ideal_backbone(&seq1_res, &angles_s1);
        let frame_s1 = AnchoredTorsionFrame::from_cartesian(&seq1_res, &atoms_s1, None)?;
        let states_3di_s1 = extract_3di_sequence(&atoms_s1);
        p3d_writer.add_chain(P3dChainInput {
            accession: "SEQ_1_1/1-40".to_owned(),
            secondary_accession: None,
            description: "Sample protein 1".to_owned(),
            tax_id: TaxId::new(562),
            residues: seq1_res,
            span: CanonicalSpan0::from_raw(0, u16::try_from(len1)?).unwrap(),
            resolution: pvault_core::types::ExperimentalResolution::from_hundredths(180),
            source: StructureSource::WwPdb,
            col0_quality_q: 38,
            col1_worst_quality_q: 44,
            states_3di: states_3di_s1,
            state0_frame: frame_s1,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
        p3d_writer.finish(&p3d_path)?;
    }
    let p3d_reader = std::sync::Arc::new(pvault_storage::p3d::StructureVaultReader::open(
        pvault_storage::p3d::LocalP3dMmapStorage::open(&p3d_path)?,
    )?);
    let mut server = McpServer::new(reader).with_structure_vault(p3d_reader);

    let handle_2 = verify_handshake_and_scoped_search(&mut server)?;
    verify_inspect_and_geometry_turns(&mut server)?;
    verify_materialization_and_lookup_turns(&mut server, &tmp_dir, &handle_2)?;
    verify_search_homologs_3di_where_and_ranked_exports(&mut server, &tmp_dir)?;

    // Verify pvault_vault_overview, pvault_synthesize_multimer_msa, and dedicated ASR/epistasis/construct tools
    let notif_outcome = server.dispatch_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: Value::Null,
        method: "notifications/initialized".to_string(),
        params: json!({}),
    })?;
    assert_eq!(notif_outcome, McpDispatchOutcome::NotificationAccepted);

    let ov_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(20),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_vault_overview",
            "arguments": {}
        }),
    })?;
    assert!(ov_str.len() < MAX_MCP_RESPONSE_BYTES);
    let ov_val: Value = serde_json::from_str(&ov_str)?;
    assert_eq!(
        ov_val["result"]["structuredContent"]["total_clusters"].as_u64(),
        Some(3)
    );

    let violations_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(21),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": {
                "cluster_id": 0,
                "construct_seq": "ACDEFWHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
            }
        }),
    })?;
    assert!(violations_str.len() < MAX_MCP_RESPONSE_BYTES);
    let violations_payload = unwrap_rpc_tool_payload(&violations_str)?;
    assert!(violations_payload["chains"][0]["construct_fitness"].is_object());
    assert!(
        violations_payload["chains"][0]["violations"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
    );

    let epistasis_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(210),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": {
                "cluster_id": 0,
                "construct_seq": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
                "include_epistasis": true
            }
        }),
    })?;
    assert!(epistasis_str.len() < MAX_MCP_RESPONSE_BYTES);
    let epistasis_payload = unwrap_rpc_tool_payload(&epistasis_str)?;
    assert!(epistasis_payload["chains"][0]["epistasis"]["top_couplings"].is_array());
    assert!(epistasis_payload["chains"][0]["construct_fitness"].is_object());

    let subclade_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(211),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_inspect_cluster",
            "arguments": {
                "cluster_id": 0,
                "slice_subclade": true,
                "node_id": 0
            }
        }),
    })?;
    assert!(subclade_str.len() < MAX_MCP_RESPONSE_BYTES);
    let subclade_val: Value = serde_json::from_str(&subclade_str)?;
    assert!(subclade_val["result"]["structuredContent"]["ancestral_reconstruction"].is_object());
    assert!(subclade_val["result"]["structuredContent"]["handle_id"].is_string());

    let multimer_path = tmp_dir.join("multimer.tar.gz");
    let multimer_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(22),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_materialize_msa",
            "arguments": {
                "fasta_query": ">A\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n>B\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n",
                "output_path": multimer_path.to_str().unwrap(),
                "subsampling": "hhfilter:90:16"
            }
        }),
    })?;
    assert!(multimer_str.len() < MAX_MCP_RESPONSE_BYTES);
    assert!(multimer_path.exists());

    // Verify RM-42 server-side boolean handle set algebra via 4-Tier WHERE DSL (@h_xxxx, OR, AND NOT, NOT clusters_of(@h_xxxx))
    let h_fam0_val = server.call_tool(
        "pvault_filter_metadata",
        &json!({ "where": "family = 'PF00001'" }),
    )?;
    let h_fam0 = h_fam0_val["handle_id"].as_str().unwrap().to_string();
    assert_eq!(h_fam0_val["matched_seq_count"].as_u64(), Some(16));
    assert_eq!(h_fam0_val["matched_cluster_count"].as_u64(), Some(1));

    let h_fam1_val = server.call_tool(
        "pvault_filter_metadata",
        &json!({ "where": "family = 'PF00002'" }),
    )?;
    let h_fam1 = h_fam1_val["handle_id"].as_str().unwrap().to_string();
    assert_eq!(h_fam1_val["matched_seq_count"].as_u64(), Some(16));

    // Union of PF00001 (16 seqs) and PF00002 (16 seqs) -> 32 seqs across 2 clusters
    let h_union_val = server.call_tool(
        "pvault_filter_metadata",
        &json!({
            "where": format!("@{h_fam0} OR @{h_fam1}")
        }),
    )?;
    let h_union = h_union_val["handle_id"].as_str().unwrap().to_string();
    assert_eq!(h_union_val["matched_seq_count"].as_u64(), Some(32));
    assert_eq!(h_union_val["matched_cluster_count"].as_u64(), Some(2));

    // Subtract PF00002 via AND NOT -> back to 16 seqs in 1 cluster
    let h_excl_val = server.call_tool(
        "pvault_filter_metadata",
        &json!({
            "where": format!("@{h_union} AND NOT @{h_fam1}")
        }),
    )?;
    assert_eq!(h_excl_val["matched_seq_count"].as_u64(), Some(16));
    assert_eq!(h_excl_val["matched_cluster_count"].as_u64(), Some(1));

    // Subset of PF00001 with tax_id=9606 (8 seqs out of 16 in cluster 0)
    let h_fam0_human_val = server.call_tool(
        "pvault_filter_metadata",
        &json!({
            "where": "family = 'PF00001' AND tax_id = 9606"
        }),
    )?;
    let h_fam0_human = h_fam0_human_val["handle_id"].as_str().unwrap().to_string();
    assert_eq!(h_fam0_human_val["matched_seq_count"].as_u64(), Some(8));
    assert_eq!(h_fam0_human_val["matched_cluster_count"].as_u64(), Some(1));

    // NOT clusters_of(@h_fam0_human) on h_fam0_human (8 seqs in cluster 0) must remove ALL 16 seqs of cluster 0 from h_union (32 -> 16)
    let h_excl_clusters_val = server.call_tool(
        "pvault_filter_metadata",
        &json!({
            "where": format!("@{h_union} AND NOT clusters_of(@{h_fam0_human})")
        }),
    )?;
    assert_eq!(h_excl_clusters_val["matched_seq_count"].as_u64(), Some(16));
    assert_eq!(
        h_excl_clusters_val["matched_cluster_count"].as_u64(),
        Some(1)
    );

    // Zero-recomputation paging on bare handle reference `@h_union`
    let page_val = server.call_tool(
        "pvault_filter_metadata",
        &json!({
            "where": format!("@{h_union}"),
            "offset": 0,
            "limit": 3
        }),
    )?;
    assert_eq!(page_val["handle_id"].as_str(), Some(h_union.as_str()));
    assert_eq!(page_val["records"].as_array().map(Vec::len), Some(3));
    assert_eq!(page_val["has_more"].as_bool(), Some(true));

    // Verify cross-vault handle isolation rejects applying a handle from vault A onto vault B
    let second_path = tmp_dir.join("second.pvault");
    std::fs::copy(&vault_path, &second_path)?;
    std::fs::copy(
        pvault_storage::format::pvpack_companion_path(&vault_path),
        pvault_storage::format::pvpack_companion_path(&second_path),
    )?;
    let second_reader =
        std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&second_path)?)?);
    let mut server = server.with_named_vault("other_vault", VaultService::new(second_reader));
    let cross_err_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(23),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_filter_metadata",
            "arguments": {
                "vault": "other_vault",
                "where": format!("@{handle_2}")
            }
        }),
    })?;
    let cross_err_val: Value = serde_json::from_str(&cross_err_str)?;
    assert_eq!(cross_err_val["error"]["code"].as_i64(), Some(-32000));
    assert!(
        cross_err_val["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("Cross-vault handle mismatch"))
    );

    let oversized_method = "x".repeat(MAX_MCP_RESPONSE_BYTES + 256);
    let trunc_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(99),
        method: oversized_method,
        params: json!({}),
    })?;
    assert!(trunc_str.len() < MAX_MCP_RESPONSE_BYTES);
    let trunc_val: Value = serde_json::from_str(&trunc_str)?;
    assert_eq!(
        trunc_val["result"]["structuredContent"]["truncated"].as_bool(),
        Some(true)
    );

    std::fs::remove_dir_all(&tmp_dir)?;
    Ok(())
}

#[test]
fn test_stage_b_adaptive_compaction_and_paging_handoff() -> anyhow::Result<()> {
    let mut wide_sto = String::from("# STOCKHOLM 1.0\n#=GF ID WideCompaction\n#=GF AC PF90999.1\n");
    let wide_seq = "ACDEFGHIKLMNPQRSTVWY".repeat(12);
    for seq_idx in 0..64 {
        let name = format!("WIDE_{seq_idx:03}/1-240");
        let _ = writeln!(
            wide_sto,
            "#=GS {name} DE TaxID=9606 Wide multidomain cytosolic test protein record {seq_idx} with rich metadata"
        );
        let _ = writeln!(wide_sto, "{name} {wide_seq}");
    }
    wide_sto.push_str("//\n");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(wide_sto.as_bytes()), |cluster| {
        writer.add_cluster(cluster)
    })?;

    let tmp_dir =
        std::env::temp_dir().join(format!("pvault_mcp_compaction_test_{}", std::process::id()));
    if tmp_dir.exists() {
        std::fs::remove_dir_all(&tmp_dir)?;
    }
    std::fs::create_dir_all(&tmp_dir)?;
    let vault_path = tmp_dir.join("compaction.pvault");
    writer.finish(&vault_path)?;

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let mut server = McpServer::new(reader);

    // Request limit=64 with wide 240-aa inline fields (`include: ["sequence", "biophysics", "description", "histograms"]`)
    // so dual-envelope (and raw 64-record array) exceeds 16,384 bytes,
    // triggering Stage B envelope deduplication + progressive array tail trimming.
    let resp_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(101),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_filter_metadata",
            "arguments": {
                "limit": 64,
                "sort": "soluble",
                "include": ["sequence", "biophysics", "description", "histograms"]
            }
        }),
    })?;
    assert!(
        resp_str.len() < MAX_MCP_RESPONSE_BYTES,
        "Stage B compacted frame ({}) must be strictly < {MAX_MCP_RESPONSE_BYTES}",
        resp_str.len()
    );
    let resp_val: Value = serde_json::from_str(&resp_str)?;
    assert!(
        resp_val["result"]["structuredContent"].is_null(),
        "Stage B must omit duplicate structuredContent"
    );
    let inner_text = resp_val["result"]["content"][0]["text"]
        .as_str()
        .expect("content[0].text present");
    let payload: Value = serde_json::from_str(inner_text)?;
    let handle_id = payload["handle_id"].as_str().expect("handle_id preserved");
    assert_eq!(payload["matched_seq_count"].as_u64(), Some(64));
    assert_eq!(payload["sort"].as_str(), Some("gravy_asc"));
    assert_eq!(payload["preview_truncated"].as_bool(), Some(true));
    assert_eq!(payload["has_more"].as_bool(), Some(true));
    let returned = payload["returned_count"].as_u64().expect("returned_count");
    assert!(returned > 0 && returned < 64);
    assert_eq!(
        payload["records"].as_array().map(Vec::len),
        Some(usize::try_from(returned).unwrap())
    );
    assert_eq!(payload["next_offset"].as_u64(), Some(returned));

    // Page continuation via @handle_id and next_offset
    let page2_val = server.call_tool(
        "pvault_filter_metadata",
        &json!({
            "where": format!("@{handle_id}"),
            "offset": returned,
            "limit": 4,
            "sort": "soluble"
        }),
    )?;
    assert_eq!(page2_val["handle_id"].as_str(), Some(handle_id));
    assert_eq!(page2_val["offset"].as_u64(), Some(returned));
    assert_eq!(page2_val["returned_count"].as_u64(), Some(4));

    std::fs::remove_dir_all(&tmp_dir)?;
    Ok(())
}

#[test]
fn test_smart_vault_routing_discovery_where_inspect_and_federated_search() -> anyhow::Result<()> {
    let raw_sto = build_sample_stockholm();
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(raw_sto.as_bytes()), |cluster| {
        writer.add_cluster(cluster)
    })?;

    let tmp_dir =
        std::env::temp_dir().join(format!("pvault_mcp_routing_test_{}", std::process::id()));
    if tmp_dir.exists() {
        std::fs::remove_dir_all(&tmp_dir)?;
    }
    std::fs::create_dir_all(&tmp_dir)?;
    let pfam_path = tmp_dir.join("pfam_a.pvault");
    writer.finish(&pfam_path)?;

    // Build a second vault without PF00001..PF00003 family names as the primary default vault
    let mut sprot_sto = String::new();
    sprot_sto.push_str("# STOCKHOLM 1.0\n#=GF ID SprotCluster\n");
    sprot_sto.push_str("#=GS SP_0/1-40 DE TaxID=9606 Human kinase\n");
    sprot_sto.push_str("SP_0/1-40 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n//\n");
    let mut sprot_writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sprot_sto.as_bytes()), |c| {
        sprot_writer.add_cluster(c)
    })?;
    let sprot_path = tmp_dir.join("sprot2503.pvault");
    sprot_writer.finish(&sprot_path)?;

    let sprot_reader =
        std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&sprot_path)?)?);
    let pfam_reader = std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?);

    let mut server = McpServer::with_shared(std::sync::Arc::clone(&sprot_reader))
        .with_default_vault_name("sprot2503")
        .with_named_vault("sprot2503", VaultService::new(sprot_reader))
        .with_named_vault("pfam_a", VaultService::new(pfam_reader))
        .with_vault_group("curated", vec!["sprot2503".to_owned(), "pfam_a".to_owned()]);

    // 1. Registered vault discovery in pvault_vault_overview
    let ov = server.call_tool("pvault_vault_overview", &json!({}))?;
    assert_eq!(ov["vault"].as_str(), Some("sprot2503"));
    assert_eq!(ov["default_vault"].as_str(), Some("sprot2503"));
    assert_eq!(ov["registered_vaults"], json!(["pfam_a", "sprot2503"]));
    assert!(ov["vault_groups"]["curated"].is_array());

    // 2. Smart default vault routing on pvault_inspect_cluster(family_name: "PF00001") + where scoping
    verify_federated_group_mcp_routing(&mut server)?;

    // 3. Smart default vault routing on pvault_filter_metadata(where: "family = 'PF00002'")
    let filt = server.call_tool(
        "pvault_filter_metadata",
        &json!({ "where": "family = 'PF00002'", "limit": 3, "sort": "len_asc" }),
    )?;
    assert_eq!(filt["vault"].as_str(), Some("pfam_a"));
    assert_eq!(filt["matched_seq_count"].as_u64(), Some(16));
    assert_eq!(filt["sort"].as_str(), Some("seq_len_asc"));

    // 4. Federated multi-vault motif filter + homolog sorting + wide output_path export
    let fed_prosite = server.call_tool(
        "pvault_filter_metadata",
        &json!({
            "vault": "all",
            "where": "motif = 'A-C-D-E'",
            "limit": 4,
            "sort": "len_desc"
        }),
    )?;
    assert_eq!(fed_prosite["vault"].as_str(), Some("all"));
    assert!(fed_prosite["handle_id"].is_null());
    assert_eq!(fed_prosite["sort"].as_str(), Some("seq_len_desc"));
    let hits = fed_prosite["records"].as_array().expect("records array");
    assert!(!hits.is_empty());
    assert!(hits[0]["accession"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(hits[0]["vault"].as_str().is_some());
    assert!(hits[0]["motif_spans"].is_array());

    let fed_homolog = server.call_tool(
        "pvault_search_homologs",
        &json!({
            "vault": "sprot2503,pfam_a",
            "mode": "homolog_align",
            "query": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
            "limit": 3,
            "sort": "members_desc",
            "include": ["sequence", "description"]
        }),
    )?;
    assert_eq!(fed_homolog["vault"].as_str(), Some("sprot2503,pfam_a"));
    assert_eq!(fed_homolog["sort"].as_str(), Some("members_desc"));
    let hom_hits = fed_homolog["top_hits"].as_array().unwrap();
    assert!(!hom_hits.is_empty());
    assert!(hom_hits[0]["sequence"].as_str().is_some());
    assert!(hom_hits[0]["description"].as_str().is_some());

    // 5. Wide file export (.tsv, .jsonl, .fasta) on pvault_filter_metadata and pvault_lookup_accession
    verify_wide_file_exports(&mut server, &tmp_dir)?;

    std::fs::remove_dir_all(&tmp_dir)?;
    Ok(())
}

fn verify_federated_group_mcp_routing<S: pvault_storage::backend::VaultStorage>(
    server: &mut McpServer<S>,
) -> anyhow::Result<()> {
    let insp_all = server.call_tool(
        "pvault_inspect_cluster",
        &json!({ "family_name": "PF00001" }),
    )?;
    assert_eq!(insp_all["vault"].as_str(), Some("pfam_a"));
    assert_eq!(insp_all["member_count"].as_u64(), Some(16));

    let insp_group = server.call_tool(
        "pvault_inspect_cluster",
        &json!({ "vault": "curated", "family_name": "PF00001" }),
    )?;
    assert_eq!(insp_group["vault"].as_str(), Some("pfam_a"));
    assert_eq!(insp_group["member_count"].as_u64(), Some(16));

    let fed_meta = server.call_tool(
        "pvault_filter_metadata",
        &json!({
            "vault": "curated",
            "where": "tax_id = 9606",
            "offset": 1,
            "limit": 3,
            "include": ["histograms"]
        }),
    )?;
    assert_eq!(fed_meta["vault"].as_str(), Some("curated"));
    assert_eq!(fed_meta["matched_seq_count"].as_u64(), Some(25));
    assert_eq!(fed_meta["matched_cluster_count"].as_u64(), Some(4));
    assert_eq!(fed_meta["offset"].as_u64(), Some(1));
    assert_eq!(fed_meta["returned_count"].as_u64(), Some(3));
    assert_eq!(fed_meta["has_more"].as_bool(), Some(true));
    assert_eq!(fed_meta["next_offset"].as_u64(), Some(4));
    assert!(fed_meta["length_bucket_histogram"].is_array());
    assert!(fed_meta["top_tax_ids"].is_array());

    let insp_human = server.call_tool(
        "pvault_inspect_cluster",
        &json!({ "family_name": "PF00001", "where": "tax_id = 9606" }),
    )?;
    assert_eq!(insp_human["vault"].as_str(), Some("pfam_a"));
    assert_eq!(insp_human["member_count"].as_u64(), Some(8));

    verify_mcp_explain_plans(server)
}

fn verify_mcp_explain_plans<S: pvault_storage::backend::VaultStorage>(
    server: &mut McpServer<S>,
) -> anyhow::Result<()> {
    // Federated standalone motif with `explain: true` must return QueryExplainPlanDto (< 4,096 B) without scanning motifs
    let fed_motif_explain = server.call_tool(
        "pvault_filter_metadata",
        &json!({
            "vault": "curated",
            "where": "motif = 'A-C-D'",
            "explain": true,
            "sort": "gravy_desc",
            "offset": 0,
            "limit": 10
        }),
    )?;
    assert!(fed_motif_explain.get("top_level_strategy").is_some());
    assert!(serde_json::to_string(&fed_motif_explain)?.len() <= 4_096);

    // Single-vault OR Top-K eligibility reflects effective inline/export pagination window
    let or_ok = server.call_tool(
        "pvault_filter_metadata",
        &json!({
            "vault": "pfam_a",
            "where": "(gravy >= 1.0 AND cys = 0) OR (gravy <= -0.5 AND len >= 10)",
            "explain": true,
            "sort": "gravy_desc",
            "offset": 0,
            "limit": 10
        }),
    )?;
    assert_eq!(
        or_ok["sort_plan"]["or_top_k_pushdown_eligible"].as_bool(),
        Some(true)
    );
    assert!(
        or_ok["or_branches"][0]["est_survival_permille"]
            .as_u64()
            .is_some()
    );

    let or_overflow_inline = server.call_tool(
        "pvault_filter_metadata",
        &json!({
            "vault": "pfam_a",
            "where": "(gravy >= 1.0 AND cys = 0) OR (gravy <= -0.5 AND len >= 10)",
            "explain": true,
            "sort": "gravy_desc",
            "offset": 49_995,
            "limit": 10
        }),
    )?;
    assert_eq!(
        or_overflow_inline["sort_plan"]["or_top_k_pushdown_eligible"].as_bool(),
        Some(false)
    );

    let or_overflow_export = server.call_tool(
        "pvault_filter_metadata",
        &json!({
            "vault": "pfam_a",
            "where": "(gravy >= 1.0 AND cys = 0) OR (gravy <= -0.5 AND len >= 10)",
            "explain": true,
            "sort": "gravy_desc",
            "output_path": "/tmp/explain_only_unused.fasta",
            "offset": 46_000,
            "limit": 5_000
        }),
    )?;
    assert_eq!(
        or_overflow_export["sort_plan"]["or_top_k_pushdown_eligible"].as_bool(),
        Some(false)
    );

    Ok(())
}

fn verify_wide_file_exports<S: pvault_storage::backend::VaultStorage>(
    server: &mut McpServer<S>,
    tmp_dir: &std::path::Path,
) -> anyhow::Result<()> {
    let tsv_path = tmp_dir.join("pf00001_wide.tsv");
    let export_res = server.call_tool(
        "pvault_filter_metadata",
        &json!({
            "vault": "pfam_a",
            "where": "family = 'PF00001'",
            "output_path": tsv_path.to_str().unwrap()
        }),
    )?;
    assert_eq!(export_res["exported_rows"].as_u64(), Some(16));
    assert_eq!(export_res["format"].as_str(), Some("tsv"));
    let tsv_text = std::fs::read_to_string(&tsv_path)?;
    assert_eq!(tsv_text.lines().count(), 17); // header + 16 rows
    assert!(tsv_text.lines().next().unwrap().ends_with("\tsequence"));

    let fasta_path = tmp_dir.join("lookup.fasta");
    let lookup_exp = server.call_tool(
        "pvault_lookup_accession",
        &json!({
            "vault": "pfam_a",
            "query": "SEQ_0_0",
            "output_path": fasta_path.to_str().unwrap()
        }),
    )?;
    assert_eq!(lookup_exp["exported_rows"].as_u64(), Some(1));
    assert_eq!(lookup_exp["format"].as_str(), Some("fasta"));
    let fasta_text = std::fs::read_to_string(&fasta_path)?;
    assert!(fasta_text.starts_with(">SEQ_0_0/1-40"));

    let fed_search_tsv = tmp_dir.join("fed_search.tsv");
    let fed_exp = server.call_tool(
        "pvault_search_homologs",
        &json!({
            "vault": "sprot2503,pfam_a",
            "mode": "homolog_align",
            "query": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
            "sort": "members_desc",
            "output_path": fed_search_tsv.to_str().unwrap()
        }),
    )?;
    assert_eq!(fed_exp["format"].as_str(), Some("tsv"));
    assert_eq!(fed_exp["sort"].as_str(), Some("members_desc"));
    assert!(fed_exp["exported_rows"].as_u64().is_some_and(|n| n >= 2));
    let fed_tsv_text = std::fs::read_to_string(&fed_search_tsv)?;
    assert!(
        fed_tsv_text
            .lines()
            .next()
            .unwrap()
            .contains("\tbit_score\te_value\t")
    );
    Ok(())
}

#[test]
fn test_mcp_jsonrpc_resources_templates_and_schema_reads() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("res_test.pvault");
    let sto = build_sample_stockholm();
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let storage = LocalMmapStorage::open(&vault_path)?;
    let reader = VaultReader::open(storage)?;
    let mut server = McpServer::new(reader);

    let list_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(101),
        method: "resources/list".to_string(),
        params: json!({}),
    })?;
    assert!(list_str.len() <= MAX_MCP_RESPONSE_BYTES);
    let list_json: Value = serde_json::from_str(&list_str)?;
    assert_eq!(
        list_json["result"]["resources"].as_array().unwrap().len(),
        8
    );

    let tmpl_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(102),
        method: "resources/templates/list".to_string(),
        params: json!({}),
    })?;
    assert!(tmpl_str.len() <= MAX_MCP_RESPONSE_BYTES);
    let tmpl_json: Value = serde_json::from_str(&tmpl_str)?;
    assert_eq!(
        tmpl_json["result"]["resourceTemplates"]
            .as_array()
            .unwrap()
            .len(),
        5
    );

    for uri in [
        "pvault://schema/where-dsl",
        "pvault://schema/where-dsl/tier3a",
        "pvault://schema/prosite-and-3di",
        "pvault://schema/sort-and-projections",
        "pvault://guides/workflows",
    ] {
        let read_str = server.handle_jsonrpc(JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: json!(103),
            method: "resources/read".to_string(),
            params: json!({ "uri": uri }),
        })?;
        assert!(
            read_str.len() <= MAX_MCP_RESPONSE_BYTES,
            "URI {uri} exceeded {MAX_MCP_RESPONSE_BYTES} B"
        );
        let read_json: Value = serde_json::from_str(&read_str)?;
        assert!(read_json["error"].is_null());
        assert_eq!(
            read_json["result"]["contents"][0]["uri"].as_str(),
            Some(uri)
        );
    }

    let bad_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(104),
        method: "resources/read".to_string(),
        params: json!({ "uri": "pvault://schema/nonexistent" }),
    })?;
    let bad_json: Value = serde_json::from_str(&bad_str)?;
    assert_eq!(bad_json["error"]["code"].as_i64(), Some(-32602));
    Ok(())
}

#[test]
fn test_wave3_surface_audit_dto_serde_wire_omission() -> anyhow::Result<()> {
    let zero_dto = ChainSurfaceAuditDto::default();
    let zero_json = serde_json::to_value(&zero_dto)?;
    assert!(zero_json.get("metal_coordinated_cysteines_count").is_none());
    assert!(zero_json.get("metal_coordinated_residues").is_none());
    let nonzero_dto = ChainSurfaceAuditDto {
        metal_coordinated_cysteines_count: 4,
        metal_coordinated_residues: [3u16, 6, 26, 30]
            .into_iter()
            .filter_map(pvault_core::types::ConstructPos1::new)
            .collect(),
        ..Default::default()
    };
    let nonzero_json = serde_json::to_value(&nonzero_dto)?;
    assert_eq!(nonzero_json["metal_coordinated_cysteines_count"], 4);
    assert!(nonzero_json.get("metal_coordinated_residues").is_none());
    Ok(())
}

fn build_wave3_mcp_kinb2_server(
    dir: &std::path::Path,
    kinb2: &str,
) -> anyhow::Result<McpServer<LocalMmapStorage>> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, CofactorCode, StructureSource, TaxId};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use std::f32::consts::PI;

    let vault_path = dir.join("wave3_mcp.pvault");
    let p3d_path = dir.join("structures.p3d");
    let kinb3_orth_row = format!(
        "{}{}----{}a",
        "-".repeat(177),
        "MNSQNPDDHEDTTVVGFEVPVSPVSSYNNVYSSTEDETRDPPAVPPHLQHSLLGNQGSME",
        "LAYAPQNVVLNHLYIENRDAPRSVVALGFSHRFRTKFVTVVIYKPVQR"
    );
    let sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID SnRK1_Beta\n#=GF AC PF04739.1\n",
            "#=GS KINB2_0/1-289 DE TaxID=3702\n",
            "#=GS KINB2_1/1-289 DE TaxID=3702\n",
            "#=GS KINB2_2/1-289 DE TaxID=3702\n",
            "#=GS KINB2_3/1-289 DE TaxID=3702\n",
            "#=GS KINB2_4/1-289 DE TaxID=3702\n",
            "#=GS KINB3_ORTH1/1-109 DE TaxID=81972\n",
            "#=GS KINB3_ORTH2/1-109 DE TaxID=3708\n",
            "KINB2_0/1-289     {kinb2}.\n",
            "KINB2_1/1-289     {kinb2}.\n",
            "KINB2_2/1-289     {kinb2}.\n",
            "KINB2_3/1-289     {kinb2}.\n",
            "KINB2_4/1-289     {kinb2}.\n",
            "KINB3_ORTH1/1-109 {kinb3_orth}\n",
            "KINB3_ORTH2/1-109 {kinb3_orth}\n//\n"
        ),
        kinb2 = kinb2,
        kinb3_orth = kinb3_orth_row
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let kinb2_res: Vec<pvault_core::types::Residue> = kinb2
        .bytes()
        .filter_map(pvault_core::types::Residue::from_ascii)
        .collect();
    let angles = vec![(-60.0 * PI / 180.0, -45.0 * PI / 180.0, PI); kinb2_res.len()];
    let atoms0 = synthesize_ideal_backbone(&kinb2_res, &angles);
    let frame0 = AnchoredTorsionFrame::from_cartesian(&kinb2_res, &atoms0, None)?;
    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer.add_chain(P3dChainInput {
        accession: "KINB2_0/1-289".to_owned(),
        secondary_accession: None,
        description: "KINB2".to_owned(),
        tax_id: TaxId::new(3702),
        residues: kinb2_res,
        span: CanonicalSpan0::from_raw(0, 289).unwrap(),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 91,
        col1_worst_quality_q: 86,
        states_3di: extract_3di_sequence(&atoms0),
        state0_frame: frame0,
        variants: Vec::new(),
        bound_cofactors: vec![CofactorCode::from_ascii_trimmed("BGC").unwrap()],
        cofactor_contact_positions: vec![90, 95, 110],
    })?;
    p3d_writer.finish(&p3d_path)?;

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let p3d_reader = std::sync::Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    Ok(McpServer::new(reader).with_structure_vault(p3d_reader))
}

#[test]
fn test_wave3_mcp_evaluate_construct_domain_envelope_longest_idr_and_cys_scrub_parity()
-> anyhow::Result<()> {
    let kinb2 = concat!(
        "MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPHSPRATQSP",
        "LMFAPQVPVLPLQRPDEIHIPNPSWMQSPSSLYEEASNEQGIPTMITWCHGGKEIAVEGS",
        "WDNWKTRSRLQRSGKDFTIMKVLPSGVYEYRFIVDGQWRHAPELPLARDDAGNTFNILDL",
        "QDYVPEDIQSISGFEPPQSPENSYSNLLLGAEDYSKEPPVVPPHLQMTLLNLPAANPDIP",
        "SPLPRPQHVILNHLYMQKGKSGPSVVALGSTHRFLAKYVTVVLYKSLQR"
    );
    let kinb3 = concat!(
        "MNSQNPDDHEDTTVVGFEVPVSPVSSYNNVYSSTEDETRDPPAVPPHLQHSLLGNQGSME",
        "LAYAPQNVVLNHLYIENRDAPRSVVALGFSHRFRTKFVTVVIYKPVQRRGSANV"
    );
    let flz1 = concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    );
    let gcn4 = "IEKLKKEIEKLKKEIEKLKKEIEKLKKEIEKLKKE";

    let tmp = tempfile::tempdir()?;
    let mut server = build_wave3_mcp_kinb2_server(tmp.path(), kinb2)?;

    let raw_kinb3 = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(201),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": { "cluster_id": 0, "construct_seq": kinb3 }
        }),
    })?;
    assert!(raw_kinb3.len() < MAX_MCP_RESPONSE_BYTES);
    assert!(!raw_kinb3.contains("metal_coordinated_residues"));
    let kinb3_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster_id": 0, "construct_seq": kinb3 }),
    )?;
    assert!(kinb3_val["chains"][0].get("violations").is_none());

    let kinb2_del = format!("{}{}", &kinb2[..139], &kinb2[155..]);
    let del_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster_id": 0, "construct_seq": kinb2_del }),
    )?;
    let viols = del_val["chains"][0]["violations"]
        .as_array()
        .expect("violations array");
    assert!(!viols.is_empty());
    assert!(viols.iter().any(|v| {
        v["defect_kind"].as_str() == Some("deleted")
            && v["query_pos_1based"]
                .as_u64()
                .is_some_and(|p| (1..=(kinb2_del.len() as u64)).contains(&p))
    }));

    let gcn4_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster_id": 0, "construct_seq": gcn4 }),
    )?;
    assert_eq!(gcn4_val["chains"][0]["longest_idr"].as_u64(), Some(0));
    let flz1_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster_id": 0, "construct_seq": flz1 }),
    )?;
    assert!(flz1_val["chains"][0]["longest_idr"].as_u64().unwrap_or(0) >= 45);
    Ok(())
}

fn build_wave4_mcp_server(
    dir: &std::path::Path,
    flz1: &str,
) -> anyhow::Result<(McpServer<LocalMmapStorage>, String)> {
    use std::fmt::Write as _;

    let alphabet = b"AEKLNQRVYH";
    let conserved_head = "MDGSGTGSSVKIADFGLS"; // col 8 = 'S' (non-functional), cols 9..18 = VKIADFGLS (@kinase_dfg, D at idx 13)
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID DeepKinase\n#=GF AC PF99044.1\n");
    let mut seq0 = String::new();
    for row in 0..36usize {
        let mut tail = String::with_capacity(42);
        for pos in 0..42usize {
            let idx = (row * 7 + pos * 3 + (row * pos) % 5) % alphabet.len();
            tail.push(alphabet[idx] as char);
        }
        let full = format!("{conserved_head}{tail}");
        if row == 0 {
            seq0.clone_from(&full);
        }
        let _ = writeln!(sto, "HOM_{row:02}/1-60 {full}");
    }
    let _ = write!(
        sto,
        "//\n# STOCKHOLM 1.0\n#=GF ID FLZ1_MCP\n#=GF AC PF04570.1\nQ9FGQ9/1-177 {flz1}\n//\n"
    );

    let vault_path = dir.join("wave4_mcp.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    Ok((McpServer::new(reader), seq0))
}

#[test]
fn test_wave4_mcp_evaluate_construct_severity_tier_and_znf_anchor_parity() -> anyhow::Result<()> {
    let flz1 = concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    );
    let tmp = tempfile::tempdir()?;
    let (mut server, seq0) = build_wave4_mcp_server(tmp.path(), flz1)?;

    // 1. Deep-clade (`neff >= 25`) conservative S9->T substitution (`!is_exact_vault_member`):
    // MUST emit status == "warning", error_count == 0, diagnostic CONSERVED_COLUMN_VIOLATIONS ("warning")!
    let mut seq_cons = seq0.into_bytes();
    seq_cons[8] = b'T';
    let seq_cons_str = String::from_utf8(seq_cons.clone())?;
    let raw_warn = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(401),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": { "cluster_id": 0, "construct_seq": seq_cons_str }
        }),
    })?;
    assert!(raw_warn.len() < MAX_MCP_RESPONSE_BYTES);
    let warn_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster_id": 0, "construct_seq": seq_cons_str }),
    )?;
    assert_eq!(warn_val["status"].as_str(), Some("warning"));
    assert_eq!(warn_val["error_count"].as_u64(), Some(0));
    assert!(
        warn_val["chains"][0]["violations"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
    );
    let warn_diags = warn_val["diagnostics"].as_array().expect("diagnostics");
    assert!(warn_diags.iter().any(|d| {
        d["code"].as_str() == Some("CONSERVED_COLUMN_VIOLATION")
            && d["severity"].as_str() == Some("warning")
    }));

    // 2. Catalytic `@kinase_dfg` Asp14 -> Glu (`BLOSUM62 = +2` on DFG active site):
    // MUST emit status == "error", error_count >= 1, diagnostic ULTRACONSERVED_VIOLATION ("error")!
    let mut seq_dfg_mut = seq_cons;
    seq_dfg_mut[8] = b'S';
    seq_dfg_mut[13] = b'E';
    let seq_dfg_str = String::from_utf8(seq_dfg_mut)?;
    let raw_err = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(402),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": { "cluster_id": 0, "construct_seq": seq_dfg_str }
        }),
    })?;
    assert!(raw_err.len() < MAX_MCP_RESPONSE_BYTES);
    let err_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster_id": 0, "construct_seq": seq_dfg_str }),
    )?;
    assert_eq!(err_val["status"].as_str(), Some("error"));
    assert!(err_val["error_count"].as_u64().unwrap_or(0) >= 1);
    let err_diags = err_val["diagnostics"].as_array().expect("diagnostics");
    assert!(err_diags.iter().any(|d| {
        d["code"].as_str() == Some("ULTRACONSERVED_VIOLATION")
            && d["severity"].as_str() == Some("error")
    }));

    // 3. FLZ1 (cluster 1, 1D-only without .p3d): hard-abstains from IDR cropping (1..=177) + emits SOLUBLE_CORE_CROP_SKIPPED!
    let raw_flz1 = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(403),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": { "cluster_id": 1, "construct_seq": flz1 }
        }),
    })?;
    assert!(raw_flz1.len() < MAX_MCP_RESPONSE_BYTES);
    let flz1_mcp = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster_id": 1, "construct_seq": flz1 }),
    )?;
    assert_eq!(
        flz1_mcp["chains"][0]["soluble_core_crop"]["crop_applied"].as_bool(),
        Some(false)
    );
    assert_eq!(
        flz1_mcp["chains"][0]["soluble_core_crop"]["recommended_span"]["start"].as_u64(),
        Some(1)
    );
    assert_eq!(
        flz1_mcp["chains"][0]["soluble_core_crop"]["recommended_span"]["end"].as_u64(),
        Some(177)
    );
    assert!(
        flz1_mcp["diagnostics"]
            .as_array()
            .expect("diagnostics")
            .iter()
            .any(|d| d["code"].as_str() == Some("SOLUBLE_CORE_CROP_SKIPPED"))
    );
    Ok(())
}

#[test]
fn test_wave6_mcp_evaluate_construct_3d_crop_and_cropped_buffer_audit() -> anyhow::Result<()> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, Residue, StructureSource, TaxId};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use std::f32::consts::PI;

    let flz1 = concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    );
    let tmp = tempfile::tempdir()?;
    let (server, _) = build_wave4_mcp_server(tmp.path(), flz1)?;

    let p3d_path = tmp.path().join("structures.p3d");
    let flz1_res: Vec<Residue> = flz1.bytes().filter_map(Residue::from_ascii).collect();
    let angles = vec![(-60.0 * PI / 180.0, -45.0 * PI / 180.0, PI); flz1_res.len()];
    let atoms0 = synthesize_ideal_backbone(&flz1_res, &angles);
    let mut frame0 = AnchoredTorsionFrame::from_cartesian(&flz1_res, &atoms0, None)?;
    frame0.quality_q = (0..flz1_res.len())
        .map(|idx| if (73..128).contains(&idx) { 88u8 } else { 32u8 })
        .collect();
    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer.add_chain(P3dChainInput {
        accession: "Q9FGQ9/1-177".to_owned(),
        secondary_accession: Some("Q9FGQ9".to_owned()),
        description: "FLZ1".to_owned(),
        tax_id: TaxId::new(3702),
        residues: flz1_res,
        span: CanonicalSpan0::from_raw(0, 177).unwrap(),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 88,
        col1_worst_quality_q: 32,
        states_3di: extract_3di_sequence(&atoms0),
        state0_frame: frame0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    p3d_writer.finish(&p3d_path)?;
    let p3d_reader = std::sync::Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let mut server_3d = server.with_structure_vault(p3d_reader);
    let flz1_3d_mcp = server_3d.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster_id": 1, "construct_seq": flz1 }),
    )?;
    assert_eq!(
        flz1_3d_mcp["chains"][0]["soluble_core_crop"]["crop_applied"].as_bool(),
        Some(true)
    );
    assert_eq!(
        flz1_3d_mcp["chains"][0]["soluble_core_crop"]["recommended_span"]["start"].as_u64(),
        Some(66),
        "micro-snap steps N-terminus from Tyr68 to Ser66 to avoid aromatic N-degron"
    );
    assert_eq!(
        flz1_3d_mcp["chains"][0]["soluble_core_crop"]["recommended_span"]["end"].as_u64(),
        Some(135),
        "micro-snap steps C-terminus from Glu134 (penultimate Ile133) to Arg135 to avoid hydrophobic C-plug"
    );
    assert!(flz1_3d_mcp["chains"][0]["cropped_buffer_audit"]["charge_epps_ph85"].is_number());
    assert_eq!(
        flz1_3d_mcp["chains"][0]["cropped_buffer_audit"]["charge_curve_ph55_95"]
            .as_array()
            .map(Vec::len),
        Some(17)
    );
    Ok(())
}

fn unwrap_rpc_tool_payload(rpc_str: &str) -> anyhow::Result<Value> {
    let parsed: Value = serde_json::from_str(rpc_str)?;
    if parsed["result"]["structuredContent"].is_object() {
        return Ok(parsed["result"]["structuredContent"].clone());
    }
    let text = parsed["result"]["content"][0]["text"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("missing content[0].text in MCP response"))?;
    Ok(serde_json::from_str(text)?)
}

#[test]
fn test_service_vs_mcp_evaluate_construct_pdom_linker_parity() -> anyhow::Result<()> {
    use pvault_audit::ConstructAuditQuery;

    let dom1 = "ACDEFGHIKLMNPQRSTVWY";
    let linker = "GGGGSGGGGSG";
    let dom2 = "YWVTSRQPNMLKIHGFEDCA";
    let full_seq = format!("{dom1}{linker}{dom2}");
    let fasta = format!(">P99999_HUMAN\n{full_seq}");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID DomN\n#=GF AC PF95001.1\nP99999_HUMAN/1-20 {dom1}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID DomC\n#=GF AC PF95002.1\nP99999_HUMAN/32-51 {dom2}\n//\n"
    );

    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("pdom_parity.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let reader = std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    assert!(reader.domain_sidecar().is_some());
    let svc = pvault_query::service::VaultService::new(std::sync::Arc::clone(&reader));
    let mut q = ConstructAuditQuery::new(&fasta);
    q.include_epistasis = true;
    q.max_active_cols = 8;
    let svc_report = svc.audit_construct(&q)?;
    assert_eq!(svc_report.chains[0].inter_domain_linkers.len(), 1);

    let mcp_reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let mut mcp = McpServer::new(mcp_reader);
    let mcp_val = mcp.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "fasta_query": fasta,
            "include_epistasis": true,
            "max_active_cols": 8,
        }),
    )?;
    let svc_linkers = serde_json::to_value(&svc_report.chains[0].inter_domain_linkers)?;
    assert_eq!(mcp_val["chains"][0]["inter_domain_linkers"], svc_linkers);
    assert_eq!(mcp_val["status"], serde_json::to_value(svc_report.status)?);
    Ok(())
}

#[test]
fn test_wave5_mcp_unanchored_info_tier_opt_in_rescue_and_16_chain_budget() -> anyhow::Result<()> {
    let flz1 = concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    );
    let tmp = tempfile::tempdir()?;
    let (mut server, seq0) = build_wave4_mcp_server(tmp.path(), flz1)?;

    // 1. Unanchored monomer (`fasta_query` without `cluster_id`) with catalytic D14->E substitution:
    // Because no explicit reference parent was specified, clade divergence emits `info` (`error_count == 0`).
    let mut unanchored_bytes = seq0.into_bytes();
    unanchored_bytes[13] = b'E';
    let unanchored_seq = String::from_utf8(unanchored_bytes)?;
    let unanchored_fasta = format!(">unanchored_homolog [COFACTOR=Mg(2+)]\n{unanchored_seq}");
    let raw_unanchored = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(501),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": { "fasta_query": unanchored_fasta }
        }),
    })?;
    assert!(raw_unanchored.len() < MAX_MCP_RESPONSE_BYTES);
    let unanchored_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "fasta_query": unanchored_fasta }),
    )?;
    assert_eq!(unanchored_val["error_count"].as_u64(), Some(0));
    assert!(unanchored_val["info_count"].as_u64().unwrap_or(0) >= 2);
    assert_eq!(unanchored_val["cluster_id"].as_u64(), Some(0));

    // 2. 16-chain heterocomplex stays strictly below 16,384 B (`INV-5.1`) over JSON-RPC.
    let mut fasta_16 = String::new();
    for idx in 0..16usize {
        use std::fmt::Write as _;
        let _ = writeln!(fasta_16, ">subunit_{idx:02}\n{unanchored_seq}");
    }
    let raw_16 = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(502),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": { "fasta_query": fasta_16 }
        }),
    })?;
    assert!(
        raw_16.len() < MAX_MCP_RESPONSE_BYTES,
        "16-chain MCP response exceeded {MAX_MCP_RESPONSE_BYTES} B: {} B",
        raw_16.len()
    );
    Ok(())
}

#[test]
fn test_wave1_mcp_dms_coordinate_frame_parity() -> anyhow::Result<()> {
    let flz1 = concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    );
    let tmp = tempfile::tempdir()?;
    let (mut server, seq0) = build_wave4_mcp_server(tmp.path(), flz1)?;
    let mut unanchored_bytes = seq0.into_bytes();
    unanchored_bytes[13] = b'E';
    let unanchored_seq = String::from_utf8(unanchored_bytes)?;

    // Cluster-only vs construct-native `scan_mutagenesis_span` coordinate_frame parity (< 4,096 B INV-5.1).
    let raw_cluster_dms = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(503),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": {
                "cluster_id": 0,
                "scan_mutagenesis_span": [1, 12]
            }
        }),
    })?;
    assert!(raw_cluster_dms.len() < MAX_MCP_RESPONSE_BYTES);
    let cluster_dms_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "cluster_id": 0,
            "scan_mutagenesis_span": { "start": 1, "end": 12 }
        }),
    )?;
    assert_eq!(
        cluster_dms_val["dms_window"]["coordinate_frame"].as_str(),
        Some("centroid")
    );
    assert_eq!(
        cluster_dms_val["dms_window"]["span"],
        json!({ "start": 1, "end": 12 })
    );
    assert_eq!(
        cluster_dms_val["dms_window"]["centroid_span"],
        json!({ "start": 1, "end": 12 })
    );

    let tagged_construct = format!("MHHHHHHSSGENLYFQG{unanchored_seq}");
    let raw_tagged_dms = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(504),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": {
                "cluster_id": 0,
                "construct_seq": tagged_construct,
                "scan_mutagenesis_span": [1, 25]
            }
        }),
    })?;
    assert!(raw_tagged_dms.len() < MAX_MCP_RESPONSE_BYTES);
    let tagged_dms_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "cluster_id": 0,
            "construct_seq": tagged_construct,
            "scan_mutagenesis_span": [1, 25]
        }),
    )?;
    assert_eq!(
        tagged_dms_val["dms_window"]["coordinate_frame"].as_str(),
        Some("construct")
    );
    assert_eq!(
        tagged_dms_val["dms_window"]["span"],
        json!({ "start": 1, "end": 25 })
    );
    assert_eq!(
        tagged_dms_val["dms_window"]["centroid_span"],
        json!({ "start": 1, "end": 8 })
    );
    Ok(())
}

#[test]
fn test_stage_b_mcp_mutagenesis_span_and_lookup_motif_wire() -> anyhow::Result<()> {
    let flz1 = concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    );
    let tmp = tempfile::tempdir()?;
    let (mut server, seq0) = build_wave4_mcp_server(tmp.path(), flz1)?;
    let tagged_construct = format!("MHHHHHHSSGENLYFQG{seq0}");

    // Tag-only DMS window (`1..=17`) emits `window_cols == 0` and omits/nulls `centroid_span` cleanly!
    let tag_only_dms_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "cluster_id": 0,
            "construct_seq": tagged_construct,
            "scan_mutagenesis_span": { "start": 1, "end": 17 }
        }),
    )?;
    assert_eq!(
        tag_only_dms_val["dms_window"]["coordinate_frame"].as_str(),
        Some("construct")
    );
    assert_eq!(tag_only_dms_val["dms_window"]["window_cols"], 0);
    assert!(tag_only_dms_val["dms_window"]["centroid_span"].is_null());

    // Malformed `scan_mutagenesis_span` fails closed across both object and array inputs!
    assert!(
        server
            .call_tool(
                "pvault_evaluate_construct",
                &json!({ "cluster_id": 0, "scan_mutagenesis_span": { "start": 0, "end": 5 } }),
            )
            .is_err()
    );
    assert!(
        server
            .call_tool(
                "pvault_evaluate_construct",
                &json!({ "cluster_id": 0, "scan_mutagenesis_span": [8, 5] }),
            )
            .is_err()
    );

    // `pvault_lookup_accession` inline compact motif emits `"span": {"start", "end"}` (`0` legacy start_pos/end_pos)!
    let lookup_hom0 = server.call_tool(
        "pvault_lookup_accession",
        &json!({
            "query": "HOM_00",
            "include": ["biophysics"]
        }),
    )?;
    let rec0 = &lookup_hom0["matches"][0];
    let matched_motifs = rec0["matched_motifs"]
        .as_array()
        .expect("HOM_00 has @kinase_dfg motif");
    assert!(!matched_motifs.is_empty());
    assert_eq!(matched_motifs[0]["span"], json!({ "start": 10, "end": 17 }));
    assert!(matched_motifs[0].get("start_pos").is_none());
    assert!(matched_motifs[0].get("end_pos").is_none());
    Ok(())
}

fn build_pvdom21_mcp_pfam_vault(tmp: &tempfile::TempDir) -> anyhow::Result<std::path::PathBuf> {
    use pvault_core::types::{PfamTier, TopologyMode};
    use std::fmt::Write as _;

    let mut seed_sto = String::new();
    let mut rp15_sto = String::new();
    let mut rp35_sto = String::new();
    let dom_seq = "ACDEFGHIKLMNPQRSTVWY";
    for locus_idx in 0..6u16 {
        let s1 = locus_idx * 25 + 1;
        let e1 = s1 + 19;
        let _ = writeln!(
            seed_sto,
            "# STOCKHOLM 1.0\n#=GF ID EgfrDom{locus_idx}\n#=GF AC PF80{locus_idx:03}.1\n#=GS EGFR_HUMAN/{s1}-{e1} AC P00533.2\nEGFR_HUMAN/{s1}-{e1} {dom_seq}\n//"
        );
        let (s_rp, e_rp) = (s1 + 1, e1 + 1);
        let _ = writeln!(
            rp15_sto,
            "# STOCKHOLM 1.0\n#=GF ID EgfrDom{locus_idx}\n#=GF AC PF80{locus_idx:03}.1\nP00533_HUMAN/{s_rp}-{e_rp} {dom_seq}\n//"
        );
        let _ = writeln!(
            rp35_sto,
            "# STOCKHOLM 1.0\n#=GF ID EgfrDom{locus_idx}\n#=GF AC PF80{locus_idx:03}.1\nP00533_HUMAN/{s1}-{e1} {dom_seq}\n//"
        );
    }
    for d in 0..140u16 {
        let s1 = d * 22 + 1;
        let e1 = s1 + 19;
        let _ = writeln!(
            seed_sto,
            "# STOCKHOLM 1.0\n#=GF ID TitinIg{d:03}\n#=GF AC PF81{d:03}.1\nTITIN_HUMAN/{s1}-{e1} {dom_seq}\n//"
        );
    }

    let pfam_path = tmp.path().join("pfam_a.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    for (sto, tier) in [
        (&seed_sto, PfamTier::Seed),
        (&rp15_sto, PfamTier::Rp15),
        (&rp35_sto, PfamTier::Rp35),
    ] {
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| {
            let tiers = vec![tier as u8; c.members.len()];
            vw.add_cluster_with_tiers(c, &tiers)
        })?;
    }
    vw.finish(&pfam_path)?;
    Ok(pfam_path)
}

#[test]
fn test_mcp_pvdom21_titin_140_domain_csr_pivot_cross_tier_mnemonic_and_canonical_span()
-> anyhow::Result<()> {
    use pvault_storage::metadata::{UniProtReferenceTable, set_global_uniprot_reference};
    use pvault_storage::pdom::upgrade_pdom_sidecar_atomic;

    let dat_bytes = concat!(
        "ID   EGFR_HUMAN              Reviewed;        1210 AA.\n",
        "AC   P00533;\n",
        "OS   Homo sapiens (Human).\n",
        "OX   NCBI_TaxID=9606;\n",
        "//\n",
    );
    let mut ref_tbl = UniProtReferenceTable::new();
    ref_tbl.parse_sprot_dat_reader(Cursor::new(dat_bytes.as_bytes()))?;
    let ref_tbl = std::sync::Arc::new(ref_tbl);
    set_global_uniprot_reference(Some(std::sync::Arc::clone(&ref_tbl)));

    let tmp = tempfile::tempdir()?;
    let pfam_path = build_pvdom21_mcp_pfam_vault(&tmp)?;
    let upgraded_pdom = tmp.path().join("upgraded.pdom");
    let up_stats = upgrade_pdom_sidecar_atomic(&pfam_path, Some(&ref_tbl), Some(&upgraded_pdom))?;
    assert_eq!(up_stats.num_loci, 146);

    let reader = std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?);
    let mut server = McpServer::with_shared(std::sync::Arc::clone(&reader))
        .with_default_vault_name("pfam_a")
        .with_named_vault("pfam_a", pvault_query::service::VaultService::new(reader));

    for vault_name in ["pfam_a", "pfam_a_seed", "pfam_a_rp15", "pfam_a_rp35"] {
        for query_tok in ["EGFR_HUMAN", "P00533"] {
            let res = server.call_tool(
                "pvault_lookup_accession",
                &json!({
                    "vault": vault_name,
                    "mode": "domain_architecture",
                    "query": query_tok
                }),
            )?;
            assert_eq!(res["domain_count"].as_u64(), Some(6));
            let dom0 = &res["domains"][0];
            let r_start = dom0["residue_span"]["start"].as_u64().expect("r_start");
            let c_start = dom0["canonical_span"]["start"].as_u64().expect("c_start");
            assert_eq!(c_start, r_start + 1);
        }
    }

    let raw_titin = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(601),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_lookup_accession",
            "arguments": {
                "vault": "pfam_a",
                "mode": "domain_architecture",
                "query": "TITIN_HUMAN"
            }
        }),
    })?;
    assert!(raw_titin.len() < MAX_MCP_RESPONSE_BYTES);
    let titin_json: Value = serde_json::from_str(&raw_titin)?;
    let titin_text = titin_json["result"]["content"][0]["text"].as_str().unwrap();
    let titin_val: Value = serde_json::from_str(titin_text)?;
    assert_eq!(titin_val["domain_count"].as_u64(), Some(140));
    assert_eq!(titin_val["returned_count"].as_u64(), Some(48));
    assert_eq!(titin_val["truncated"].as_bool(), Some(true));
    let handle_id = titin_val["handle_id"].as_str().expect("handle_id");
    let filtered = server.call_tool(
        "pvault_filter_metadata",
        &json!({ "vault": "pfam_a", "where": format!("@{handle_id}") }),
    )?;
    assert_eq!(filtered["matched_seq_count"].as_u64(), Some(140));

    set_global_uniprot_reference(None);
    Ok(())
}

fn build_mcp_3di_p3d(
    p3d_path: &std::path::Path,
    egfr_seq: &str,
) -> anyhow::Result<
    std::sync::Arc<
        pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    >,
> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{
        CanonicalSpan0, ExperimentalResolution, PolymerGapRun, Residue, StructureSource, TaxId,
    };
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use std::f32::consts::PI;

    let remote_fold_seq = "VVVVVVVVVVLLLLLLLLLLIIIIIIIIIIAAAAAAAAAASSSSSSSSSSTTTTTTTTTT";
    let orphan_pdb_b_seq = "KKKKKKKKKKRRRRRRRRRRDDDDDDDDDDEEEEEEEEEEGGGGGGGGGGNNNNNNNNNN";
    let gapped_1m17_seq = format!("{}{}", &egfr_seq[0..20], &egfr_seq[25..60]);
    let gap5 = Some(PolymerGapRun {
        atom_idx: 20,
        missing_residues: 5,
    });
    let mut pw = StructureVaultWriter::new();
    for (acc, sec, seq_s, src, gap) in [
        (
            "AF-P00533-F1",
            Some("EGFR_HUMAN"),
            egfr_seq,
            StructureSource::AfdbSwissProt,
            None,
        ),
        (
            "1M17_A",
            Some("P00533"),
            gapped_1m17_seq.as_str(),
            StructureSource::WwPdb,
            gap5,
        ),
        (
            "2GS2_A",
            Some("P00533"),
            egfr_seq,
            StructureSource::WwPdb,
            None,
        ),
        (
            "7REM_A",
            None,
            remote_fold_seq,
            StructureSource::WwPdb,
            None,
        ),
        (
            "8ORP_A",
            None,
            orphan_pdb_b_seq,
            StructureSource::WwPdb,
            None,
        ),
    ] {
        let res: Vec<Residue> = seq_s.bytes().filter_map(Residue::from_ascii).collect();
        let ang = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); res.len()];
        let atoms = synthesize_ideal_backbone(&res, &ang);
        let gaps: Vec<PolymerGapRun> = gap.into_iter().collect();
        let frame = AnchoredTorsionFrame::from_cartesian_with_gaps(&res, &atoms, None, &gaps)?;
        pw.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: sec.map(str::to_owned),
            description: format!("Chain {acc}"),
            tax_id: TaxId::new(9606),
            residues: res,
            span: CanonicalSpan0::from_raw(0, u16::try_from(seq_s.len())?).unwrap(),
            resolution: src
                .is_experimental()
                .then(|| ExperimentalResolution::from_hundredths(180))
                .flatten(),
            source: src,
            col0_quality_q: if src.is_experimental() { 34 } else { 94 },
            col1_worst_quality_q: if src.is_experimental() { 44 } else { 88 },
            states_3di: extract_3di_sequence(&atoms),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    pw.finish(p3d_path)?;
    Ok(std::sync::Arc::new(StructureVaultReader::open(
        LocalP3dMmapStorage::open(p3d_path)?,
    )?))
}

fn build_mcp_3di_server_fixture(
    tmp: &tempfile::TempDir,
) -> anyhow::Result<McpServer<LocalMmapStorage>> {
    use pvault_core::types::{PfamTier, TopologyMode};

    let egfr_seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let p3d = build_mcp_3di_p3d(&tmp.path().join("structures.p3d"), egfr_seq)?;

    let sprot_sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID EgfrFull\n#=GF AC PF90001.1\nsp|P00533|EGFR_HUMAN {egfr_seq}\n//\n"
    );
    let sprot_path = tmp.path().join("sprot2503.pvault");
    let mut sw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sprot_sto.as_bytes()), |c| sw.add_cluster(c))?;
    sw.finish(&sprot_path)?;

    let pfam_sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Pkinase\n#=GF AC PF00069.1\nP00533_HUMAN/1-30 {d1}\n//\n# STOCKHOLM 1.0\n#=GF ID Pkinase_Tyr\n#=GF AC PF07714.1\nP00533_HUMAN/31-60 {d2}\n//\n",
        d1 = &egfr_seq[0..30],
        d2 = &egfr_seq[30..60],
    );
    let pfam_path = tmp.path().join("pfam_a.pvault");
    let mut fw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(pfam_sto.as_bytes()), |c| {
        let tiers = vec![PfamTier::Seed as u8; c.members.len()];
        fw.add_cluster_with_tiers(c, &tiers)
    })?;
    fw.finish(&pfam_path)?;

    let sprot_reader =
        std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&sprot_path)?)?);
    let pfam_reader = std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?);
    Ok(McpServer::with_shared(std::sync::Arc::clone(&sprot_reader))
        .with_default_vault_name("sprot2503")
        .with_structure_vault(std::sync::Arc::clone(&p3d))
        .with_named_vault(
            "sprot2503",
            pvault_query::service::VaultService::new(sprot_reader)
                .with_structure_vault(std::sync::Arc::clone(&p3d)),
        )
        .with_named_vault(
            "pfam_a",
            pvault_query::service::VaultService::new(pfam_reader).with_structure_vault(p3d),
        ))
}

#[test]
fn test_mcp_3di_remote_fold_retention_cross_modality_dedup_pfam_handle_and_geometry_error_short_circuit()
-> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut server = build_mcp_3di_server_fixture(&tmp)?;

    let res_unfiltered = server.call_tool(
        "pvault_search_homologs",
        &json!({
            "vault": "pfam_a",
            "mode": "structural_3di",
            "query": "AF-P00533-F1",
            "limit": 10
        }),
    )?;
    let hits_unfiltered = res_unfiltered["top_hits"].as_array().expect("top_hits");
    assert_eq!(hits_unfiltered.len(), 5);
    assert!(hits_unfiltered.iter().any(|h| h["accession"] == "7REM_A"));
    let pfam_handle = res_unfiltered["handle_id"].as_str().expect("handle_id");
    let pfam_handle_check = server.call_tool(
        "pvault_filter_metadata",
        &json!({ "vault": "pfam_a", "where": format!("@{pfam_handle}") }),
    )?;
    assert_eq!(pfam_handle_check["matched_seq_count"].as_u64(), Some(2));

    let res_min25 = server.call_tool(
        "pvault_search_homologs",
        &json!({
            "vault": "pfam_a",
            "mode": "structural_3di",
            "query": "AF-P00533-F1",
            "min_pct_id": 25,
            "limit": 10
        }),
    )?;
    assert_eq!(res_min25["top_hits"].as_array().unwrap().len(), 3);

    let res_dedup = server.call_tool(
        "pvault_search_homologs",
        &json!({
            "vault": "sprot2503,pfam_a",
            "mode": "structural_3di",
            "query": "AF-P00533-F1",
            "dedup_by_protein": true,
            "limit": 10
        }),
    )?;
    let dedup_hits = res_dedup["top_hits"].as_array().unwrap();
    assert_eq!(dedup_hits.len(), 3);
    assert!(dedup_hits.iter().any(|h| h["accession"] == "7REM_A"));
    assert!(dedup_hits.iter().any(|h| h["accession"] == "8ORP_A"));

    let gap_err = server
        .call_tool(
            "pvault_measure_3d_geometry",
            &json!({
                "accession": "1M17_A",
                "residue_pairs": [[22, 30]]
            }),
        )
        .expect_err("gapped residue 22 on 1M17_A must short-circuit with UnmodeledPolymerGap");
    assert!(
        gap_err
            .to_string()
            .contains("unmodeled polymer gap 21..=25")
    );

    let ambig_err = server
        .call_tool(
            "pvault_measure_3d_geometry",
            &json!({
                "accession": "AF-P00533-F1",
                "constellation": "H-H:2.5..6.0, H-H:3.0..7.0"
            }),
        )
        .expect_err("ambiguous unnumbered H-H multi-clause constellation must fail");
    assert!(ambig_err.to_string().contains("explicit role indices"));
    Ok(())
}

fn build_mcp_multi_vault_measure_server(
    tmp: &tempfile::TempDir,
) -> anyhow::Result<McpServer<LocalMmapStorage>> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence_with_gaps;
    use pvault_core::types::{
        CanonicalSpan0, ExperimentalResolution, PfamTier, PolymerGapRun, Residue, StructureSource,
        TaxId, TopologyMode,
    };
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use std::f32::consts::PI;

    let egfr_seq = "MRPSGTAGAALLALLAALCPKETEFKKIKVLGSGAFGTVYKGLWIPEGEKVKIPVAIKEL";
    let tagged_1m17_str = format!("GSHMA{}{}", &egfr_seq[20..30], &egfr_seq[34..50]);
    let res_1m17: Vec<Residue> = tagged_1m17_str
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let ang = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); res_1m17.len()];
    let atoms = synthesize_ideal_backbone(&res_1m17, &ang);
    let gaps = [PolymerGapRun::new(15, 4)];
    let frame = AnchoredTorsionFrame::from_cartesian_with_gaps(&res_1m17, &atoms, None, &gaps)?;

    let p3d_path = tmp.path().join("structures.p3d");
    let mut pw = StructureVaultWriter::new();
    pw.add_chain(P3dChainInput {
        accession: "1M17_A".to_owned(),
        secondary_accession: Some("P00533".to_owned()),
        description: "Tagged EGFR kinase crystal".to_owned(),
        tax_id: TaxId::new(9606),
        residues: res_1m17.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(res_1m17.len())?).unwrap(),
        resolution: ExperimentalResolution::from_hundredths(260),
        source: StructureSource::WwPdb,
        col0_quality_q: 44,
        col1_worst_quality_q: 56,
        states_3di: extract_3di_sequence_with_gaps(&atoms, &gaps),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    pw.finish(&p3d_path)?;
    let p3d = std::sync::Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);

    let pfam_sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Pkinase_Tyr\n#=GF AC PF07714.1\nP00533/21-46 {}\n//\n",
        &egfr_seq[20..46]
    );
    let pfam_path = tmp.path().join("pfam_a.pvault");
    let mut fw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(pfam_sto.as_bytes()), |c| {
        let tiers = vec![PfamTier::Seed as u8; c.members.len()];
        fw.add_cluster_with_tiers(c, &tiers)
    })?;
    fw.finish(&pfam_path)?;

    let pad60 = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let sprot_sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID EgfrFull\n#=GF AC PF90001.1\nsp|P00533|EGFR_HUMAN {egfr_seq}\n//\n# STOCKHOLM 1.0\n#=GF ID Pad60\n#=GF AC PF90002.1\nsp|Q99999|PAD_HUMAN {pad60}\n//\n"
    );
    let sprot_path = tmp.path().join("sprot2503.pvault");
    let mut sw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sprot_sto.as_bytes()), |c| sw.add_cluster(c))?;
    sw.finish(&sprot_path)?;

    let pfam_reader = std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?);
    let sprot_reader =
        std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&sprot_path)?)?);
    Ok(McpServer::with_shared(std::sync::Arc::clone(&pfam_reader))
        .with_default_vault_name("pfam_a")
        .with_structure_vault(std::sync::Arc::clone(&p3d))
        .with_named_vault(
            "pfam_a",
            pvault_query::service::VaultService::new(pfam_reader)
                .with_structure_vault(std::sync::Arc::clone(&p3d)),
        )
        .with_named_vault(
            "sprot2503",
            pvault_query::service::VaultService::new(sprot_reader).with_structure_vault(p3d),
        ))
}

#[test]
fn test_mcp_measure_3d_geometry_multi_vault_full_length_first_and_domain_slice_tag_stripping()
-> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut server = build_mcp_multi_vault_measure_server(&tmp)?;
    let pdb_out = tmp.path().join("p00533_all.pdb");
    let res_all = server.call_tool(
        "pvault_measure_3d_geometry",
        &json!({
            "vault": "all",
            "accession": "P00533",
            "residue_pairs": [[21, 49]],
            "output_pdb_path": pdb_out.to_str().unwrap()
        }),
    )?;
    assert_eq!(res_all["accession"], "sp|P00533|EGFR_HUMAN");
    assert_eq!(res_all["canonical_span"]["start"], 21);
    assert_eq!(res_all["canonical_span"]["end"], 50);
    assert_eq!(res_all["pair_distances"][0]["r1"], 21);
    assert_eq!(res_all["pair_distances"][0]["r2"], 49);
    assert!(res_all["spatial_conservation"].is_object());
    let pdb_contents = std::fs::read_to_string(&pdb_out)?;
    assert!(
        pdb_contents.contains("LYS A  21") && pdb_contents.contains("GLU A  49"),
        "exported PDB via vault=all must use FullLengthProtein 21..=50 span, got:\n{pdb_contents}"
    );

    let oob_pfam = server
        .call_tool(
            "pvault_measure_3d_geometry",
            &json!({
                "vault": "pfam_a",
                "accession": "1M17_A",
                "residue_pairs": [[16, 25]]
            }),
        )
        .expect_err("1M17_A residue 16 on pfam_a must fail with OutOfCanonicalSpan");
    assert!(oob_pfam.to_string().contains("canonical span"));
    Ok(())
}

fn build_wave_a2_mcp_seed_server(
    dir: &std::path::Path,
) -> anyhow::Result<McpServer<LocalMmapStorage>> {
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID KinFam\n",
        "#=GF AC PF00069.1\n",
        "#=GS MEM0/1-40 DE TaxID=562 Cytosolic rep [SUBCELL=Cytoplasm]\n",
        "MEM0/1-40 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n",
        "#=GS MEM1/1-40 DE TaxID=9606 Human kinase (EC 2.7.11.1) [SUBCELL=Mitochondrion] [COFACTOR=Mg2+]\n",
        "MEM1/1-40 ACAEFGAIKLANPQASTVAYACAEFGAIKLANPQASTVAY\n",
        "#=GS MEM2/1-40 DE TaxID=10090 Mouse homolog\n",
        "MEM2/1-40 ACDEFGHIKLMNPQRSTVWYLLLLLLLLLLMNPQRSTVWY\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID OtherFam\n",
        "#=GF AC PF00001.1\n",
        "#=GS OTHER0/1-40 DE TaxID=7227 Fly protein\n",
        "OTHER0/1-40 STNQSTNQSTNQSTNQSTNQSTNQSTNQSTNQSTNQSTNQ\n",
        "//\n",
    );
    let primary_path = dir.join("primary.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(dir);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
    w.finish(&primary_path)?;

    let dom_sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID DomA\n",
        "#=GF AC PF00018.1\n",
        "#=GS SRC_HUMAN/1-20 DE SH3\n",
        "SRC_HUMAN/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID DomB\n",
        "#=GF AC PF00017.1\n",
        "#=GS SRC_HUMAN/28-47 DE SH2\n",
        "SRC_HUMAN/28-47 MNPQRSTVWYACDEFGHIKL\n",
        "//\n",
    );
    let dom_path = dir.join("pfam_companion.pvault");
    let mut dw = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(pvault_core::types::VaultEntityKind::DomainSlice)
        .with_spool_dir(dir);
    parse_stockholm_stream(Cursor::new(dom_sto.as_bytes()), |c| {
        dw.add_cluster_with_tiers(c, &[1u8])
    })?;
    dw.finish(&dom_path)?;

    let primary_reader =
        std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&primary_path)?)?);
    let dom_reader = std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&dom_path)?)?);
    assert!(dom_reader.domain_sidecar().is_some());

    Ok(McpServer::with_shared(primary_reader).with_domain_vault(dom_reader))
}

#[test]
fn test_wave_a2_unique_filtered_member_seed_unanchored_dms_and_domain_vault_isolation()
-> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut server = build_wave_a2_mcp_seed_server(tmp.path())?;
    assert!(
        !server
            .registered_vault_names()
            .iter()
            .any(|n| n.contains("pfam_companion")),
        "with_domain_vault must never pollute single-vault named_vaults catalog"
    );
    assert_eq!(server.service().domain_vaults().len(), 1);

    // Mint singleton handle `@h_xxxx` matching ONLY `MEM1` (`tax_id = 9606`, cardinality == 1)
    let filter_out = server.call_tool(
        "pvault_filter_metadata",
        &json!({ "where": "tax_id = 9606" }),
    )?;
    assert_eq!(filter_out["matched_seq_count"], 1);
    let handle_id = filter_out["handle_id"].as_str().unwrap().to_owned();

    // Evaluate construct from singleton `@h_xxxx` WITHOUT `construct_seq` or `cluster_id`!
    let eval_args = json!({
        "where": format!("@{handle_id}"),
        "scan_mutagenesis_span": [1, 10],
        "include_epistasis": true
    });
    let eval_raw = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(99),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": eval_args.clone()
        }),
    })?;
    assert!(eval_raw.len() < MAX_MCP_RESPONSE_BYTES);
    let sc = server.call_tool("pvault_evaluate_construct", &eval_args)?;
    let chain0 = &sc["chains"][0];

    // 1. Exact member annotations (`MEM1/1-40`, `SeqId == 1`, `Mitochondrion`, `EC 2.7.11.1`, `Mg2+`)
    assert_eq!(chain0["matched_seq_id"], 1);
    assert_eq!(chain0["matched_accession"], "MEM1/1-40");
    let compartments = chain0["compartment_hints"].as_array().unwrap();
    assert!(
        compartments
            .iter()
            .any(|v| v.as_str() == Some("Mitochondrion")),
        "expected Mitochondrion compartment hint from MEM1, got {compartments:?}"
    );
    let cofactors = chain0["cofactor_hints"].as_array().unwrap();
    assert!(cofactors.iter().any(|v| v.as_str() == Some("EC 2.7.11.1")));
    assert!(cofactors.iter().any(|v| v.as_str() == Some("Mg2+")));

    // 2. Unanchored parity (`< 90%` centroid identity abstains `construct_fitness` & keeps `apc_background_corrected` gating)
    assert!(
        chain0["construct_fitness"].is_null(),
        "divergent (<90% id) unanchored singleton seed must abstain construct_fitness: {chain0}"
    );
    assert_eq!(chain0["epistasis_gating_mode"], "apc_background_corrected");
    assert!(
        sc["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["code"] == "fitness_abstained_divergent_parent"
                || d["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("abstained"))),
        "expected fitness abstention diagnostic in {:?}",
        sc["diagnostics"]
    );

    // 3. Full active clade homolog background (`homolog_count == 3`, `neff > 1.0`, NOT N=1 degeneracy!)
    assert_eq!(chain0["homolog_count"], 3);
    assert!(
        chain0["neff"].as_f64().unwrap() > 1.0,
        "singleton handle seed must preserve full clade Neff > 1.0, got {}",
        chain0["neff"]
    );

    // 4. `dms_window` evaluated in `construct` coordinate frame!
    assert_eq!(sc["dms_window"]["coordinate_frame"], "construct");

    // 5. Explicit mismatched `cluster_id = 1` + `@h_xxxx` (member in cluster 0) MUST fail closed!
    let mismatch_err = server
        .call_tool(
            "pvault_evaluate_construct",
            &json!({
                "cluster_id": 1,
                "where": format!("@{handle_id}")
            }),
        )
        .expect_err("mismatched cluster_id + singleton handle must fail closed");
    assert!(mismatch_err.to_string().contains("belongs to cluster"));
    Ok(())
}

#[test]
fn test_mcp_pagination_exhaustion_and_lookup_non_silent_limit_truncation() -> anyhow::Result<()> {
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID LookupCap\n#=GF AC PF91234.1\n");
    let seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    for idx in 0..30u32 {
        let _ = writeln!(sto, "CAP_{idx:02}/1-40 {seq}");
    }
    sto.push_str("//\n");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |cluster| {
        writer.add_cluster(cluster)
    })?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("lookup_cap.pvault");
    writer.finish(&vault_path)?;

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let mut server = McpServer::new(reader);

    // 1. Lookup with explicit limit=12 must return all 12 matches (not silently truncated at 5!)
    let lk_12 = server.call_tool(
        "pvault_lookup_accession",
        &json!({ "query": "CAP_", "mode": "prefix", "limit": 12 }),
    )?;
    assert_eq!(lk_12["matched_count"].as_u64(), Some(12));
    assert_eq!(lk_12["returned_count"].as_u64(), Some(12));
    assert_eq!(lk_12["matches"].as_array().map(Vec::len), Some(12));
    assert!(lk_12.get("truncated").is_none());

    // 2. Lookup exceeding single-vault cap (30 > 25) must surface `truncated: true`
    let lk_30 = server.call_tool(
        "pvault_lookup_accession",
        &json!({ "query": "CAP_", "mode": "prefix", "limit": 30 }),
    )?;
    assert_eq!(lk_30["matched_count"].as_u64(), Some(25));
    assert_eq!(lk_30["returned_count"].as_u64(), Some(25));
    assert_eq!(lk_30["truncated"].as_bool(), Some(true));

    // 3. Pagination exhaustion & past-end offset must have `has_more: false` and NO `next_offset`
    let p_last = server.call_tool(
        "pvault_filter_metadata",
        &json!({ "offset": 24, "limit": 10 }),
    )?;
    assert_eq!(p_last["returned_count"].as_u64(), Some(6));
    assert_eq!(p_last["has_more"].as_bool(), Some(false));
    assert!(p_last.get("next_offset").is_none());

    let p_past_end = server.call_tool(
        "pvault_filter_metadata",
        &json!({ "offset": 30, "limit": 10 }),
    )?;
    assert_eq!(p_past_end["returned_count"].as_u64(), Some(0));
    assert_eq!(p_past_end["has_more"].as_bool(), Some(false));
    assert!(p_past_end.get("next_offset").is_none());

    Ok(())
}
