use super::common::{build_sample_stockholm, unwrap_rpc_tool_payload};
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
        Some(9)
    );

    let turn1_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(3),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_query",
            "arguments": {
                "query": "FROM default WHERE tax_id = 9606 AND len >= 30"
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
            "name": "pvault_query",
            "arguments": {
                "query": format!("FROM default WHERE {handle_1} AND motif = '[AC]-C-D-x(2)-G-H'")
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
                "target": 0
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
                "accession": 0,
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
                    "accession": 0,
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
    assert!(
        turn4_val["result"]["structuredContent"]
            .get("spatial_conservation")
            .is_none(),
        "pvault_measure_3d_geometry must omit spatial_conservation"
    );
    assert!(turn4_val["result"]["structuredContent"]["surface_geometry"].is_object());
    Ok(())
}

fn verify_union_handle_auto_anchor_turn(
    server: &mut McpServer<LocalMmapStorage>,
    handle_2: &str,
) -> anyhow::Result<()> {
    let multi_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(70),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_materialize_msa",
            "arguments": {
                "target": handle_2
            }
        }),
    })?;
    assert!(
        multi_str.len() < pvault_mcp::MAX_MCP_RESPONSE_BYTES,
        "multi-cluster union materialize_msa must stay < 16384 B"
    );
    let multi_val: Value = serde_json::from_str(&multi_str)?;
    let multi_sc = &multi_val["result"]["structuredContent"];
    assert_eq!(
        multi_sc["alignment_basis"].as_str(),
        Some("union_anchored_cross_cluster_a3m"),
        "expected union_anchored_cross_cluster_a3m, got: {multi_str}"
    );
    assert_eq!(multi_sc["anchor_cluster_id"].as_u64(), Some(0));
    assert_eq!(multi_sc["cluster_count"].as_u64(), Some(3));
    assert_eq!(
        multi_sc["cluster_alignments"][1]["alignment_method"].as_str(),
        Some("joint_1d_3di")
    );
    Ok(())
}

fn verify_materialization_and_lookup_turns(
    server: &mut McpServer<LocalMmapStorage>,
    tmp_dir: &std::path::Path,
    handle_2: &str,
) -> anyhow::Result<()> {
    verify_union_handle_auto_anchor_turn(server, handle_2)?;

    // Narrow to a single cluster before materializing .a3m.
    let single_q = server.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM default WHERE {handle_2} AND family = 'PF00001'") }),
    )?;
    let single_handle = single_q["handle_id"]
        .as_str()
        .expect("single-cluster handle")
        .to_owned();

    let a3m_out = tmp_dir.join("materialized.a3m");
    let turn5_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(7),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_materialize_msa",
            "arguments": {
                "target": single_handle,
                "output_path": a3m_out.to_str().unwrap()
            }
        }),
    })?;
    assert!(turn5_str.len() < MAX_MCP_RESPONSE_BYTES);
    assert!(a3m_out.exists());
    let a3m_contents = std::fs::read_to_string(&a3m_out)?;
    // MCP locks subsampling=hhfilter by default, deduplicating identical synthetic sequences.
    assert!(
        a3m_contents.lines().count() >= 2 && a3m_contents.starts_with('>'),
        "expected valid .a3m output, got: {a3m_contents}"
    );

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

    let filtered_a3m = tmp_dir.join("filtered_pf00002.a3m");
    let turn7_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(9),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_materialize_msa",
            "arguments": {
                "target": "PF00002",
                "output_path": filtered_a3m.to_str().unwrap(),
                "where": "tax_id = 9606"
            }
        }),
    })?;
    assert!(turn7_str.len() < MAX_MCP_RESPONSE_BYTES);
    let filtered_contents = std::fs::read_to_string(&filtered_a3m)?;
    let lines: Vec<&str> = filtered_contents.lines().collect();
    assert!(lines.len() >= 2 && lines.len() <= 16);
    assert!(
        lines[0].starts_with(">SEQ_1_0"),
        "expected accession header by default on MCP materialize_msa, got {}",
        lines[0]
    );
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
            "query": "SEQ_0_0/1-40"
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
            "output_path": hom_tsv.to_str().unwrap()
        }),
    )?;
    assert_eq!(hom_exp["exported_rows"].as_u64(), Some(3));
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
    verify_limit_zero_has_more_single_and_structures(&mut server)?;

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
                "cluster": 0,
                "sequence": "ACDEFWHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
            }
        }),
    })?;
    assert!(violations_str.len() < MAX_MCP_RESPONSE_BYTES);
    let violations_payload = unwrap_rpc_tool_payload(&violations_str)?;
    // Tiny 3-row identical-family fixture has Neff <= 1.5 -> singleton epistasis abstains cleanly!
    assert!(
        violations_payload["chains"][0]["construct_fitness"].is_null()
            && violations_payload["skipped"].as_array().is_some_and(|ds| ds
                .iter()
                .any(|d| d["code"].as_str() == Some("EPISTASIS_FITNESS_SKIPPED")))
    );
    assert!(violations_payload["chains"][0].get("violations").is_none());

    let epistasis_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(210),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": {
                "cluster": 0,
                "sequence": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
                "include_epistasis": true
            }
        }),
    })?;
    assert!(epistasis_str.len() < MAX_MCP_RESPONSE_BYTES);
    let epistasis_payload = unwrap_rpc_tool_payload(&epistasis_str)?;
    assert!(epistasis_payload["chains"][0]["epistasis"]["top_couplings"].is_array());
    assert!(epistasis_payload["chains"][0]["construct_fitness"].is_null());

    let subclade_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(211),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_inspect_cluster",
            "arguments": {
                "target": 0,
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
                "target": ">A\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n>B\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n",
                "output_path": multimer_path.to_str().unwrap()
            }
        }),
    })?;
    assert!(multimer_str.len() < MAX_MCP_RESPONSE_BYTES);
    assert!(multimer_path.exists());

    // Verify RM-42 server-side boolean handle set algebra via 4-Tier WHERE DSL (@h_xxxx, OR, AND NOT, NOT clusters_of(@h_xxxx))
    let h_fam0_val = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default WHERE family = 'PF00001'" }),
    )?;
    let h_fam0 = h_fam0_val["handle_id"].as_str().unwrap().to_string();
    assert_eq!(h_fam0_val["matched_seq_count"].as_u64(), Some(16));
    assert_eq!(h_fam0_val["matched_cluster_count"].as_u64(), Some(1));

    let h_fam1_val = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default WHERE family = 'PF00002'" }),
    )?;
    let h_fam1 = h_fam1_val["handle_id"].as_str().unwrap().to_string();
    assert_eq!(h_fam1_val["matched_seq_count"].as_u64(), Some(16));

    // Union of PF00001 (16 seqs) and PF00002 (16 seqs) -> 32 seqs across 2 clusters
    let h_union_val = server.call_tool(
        "pvault_query",
        &json!({
            "query": format!("FROM default WHERE {h_fam0} OR {h_fam1}")
        }),
    )?;
    let h_union = h_union_val["handle_id"].as_str().unwrap().to_string();
    assert_eq!(h_union_val["matched_seq_count"].as_u64(), Some(32));
    assert_eq!(h_union_val["matched_cluster_count"].as_u64(), Some(2));

    // Subtract PF00002 via AND NOT -> back to 16 seqs in 1 cluster
    let h_excl_val = server.call_tool(
        "pvault_query",
        &json!({
            "query": format!("FROM default WHERE {h_union} AND NOT {h_fam1}")
        }),
    )?;
    assert_eq!(h_excl_val["matched_seq_count"].as_u64(), Some(16));
    assert_eq!(h_excl_val["matched_cluster_count"].as_u64(), Some(1));

    // Subset of PF00001 with tax_id=9606 (8 seqs out of 16 in cluster 0)
    let h_fam0_human_val = server.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM default WHERE family = 'PF00001' AND tax_id = 9606"
        }),
    )?;
    let h_fam0_human = h_fam0_human_val["handle_id"].as_str().unwrap().to_string();
    assert_eq!(h_fam0_human_val["matched_seq_count"].as_u64(), Some(8));
    assert_eq!(h_fam0_human_val["matched_cluster_count"].as_u64(), Some(1));

    // NOT clusters_of(@h_fam0_human) on h_fam0_human (8 seqs in cluster 0) must remove ALL 16 seqs of cluster 0 from h_union (32 -> 16)
    let h_excl_clusters_val = server.call_tool(
        "pvault_query",
        &json!({
            "query": format!("FROM default WHERE {h_union} AND NOT clusters_of({h_fam0_human})")
        }),
    )?;
    assert_eq!(h_excl_clusters_val["matched_seq_count"].as_u64(), Some(16));
    assert_eq!(
        h_excl_clusters_val["matched_cluster_count"].as_u64(),
        Some(1)
    );

    // Zero-recomputation paging on bare handle reference `@h_union`
    let page_val = server.call_tool(
        "pvault_query",
        &json!({
            "query": format!("FROM default WHERE {h_union} LIMIT 3 OFFSET 0")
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
            "name": "pvault_query",
            "arguments": {
                "query": format!("FROM other_vault WHERE {handle_2}")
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
    let wide_seq = "ACDEFGHIKLMNPQRSTVWY".repeat(16);
    let long_desc = "Detailed cytosolic multidomain kinase test protein annotation ".repeat(14);
    for seq_idx in 0..64 {
        let name = format!("WIDE_{seq_idx:03}/1-320");
        let _ = writeln!(wide_sto, "#=GS {name} DE TaxID=9606 {long_desc} #{seq_idx}");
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

    // Request LIMIT 16 with wide inline fields (`SELECT accession, len, description, biophysics, sequence` + `histograms: true`)
    // so both dual-envelope and single-envelope exceed 16,384 bytes,
    // triggering Stage B envelope deduplication + progressive array tail trimming.
    let resp_str = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: json!(101),
        method: "tools/call".to_string(),
        params: json!({
            "name": "pvault_query",
            "arguments": {
                "query": "FROM default ORDER BY soluble LIMIT 16 SELECT accession, len, description, biophysics, sequence",
                "histograms": true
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
    assert!(returned > 0 && returned < 16);
    assert_eq!(
        payload["records"].as_array().map(Vec::len),
        Some(usize::try_from(returned).unwrap())
    );
    assert_eq!(payload["next_offset"].as_u64(), Some(returned));

    // Page continuation via @handle_id and next_offset
    let page2_val = server.call_tool(
        "pvault_query",
        &json!({
            "query": format!("FROM default WHERE {handle_id} ORDER BY soluble LIMIT 4 OFFSET {returned}")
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

    // 3. Smart default vault routing on pvault_query(FROM default WHERE family = 'PF00002' ...)
    let filt = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default WHERE family = 'PF00002' ORDER BY len_asc LIMIT 3" }),
    )?;
    assert_eq!(filt["vault"].as_str(), Some("pfam_a"));
    assert_eq!(filt["matched_seq_count"].as_u64(), Some(16));
    assert_eq!(filt["sort"].as_str(), Some("seq_len_asc"));

    // 4. Federated multi-vault motif filter + homolog sorting + wide output_path export
    let fed_prosite = server.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM all WHERE motif = 'A-C-D-E' ORDER BY len_desc LIMIT 4"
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

    // 4b. Federated GROUP BY cluster query via pvault_query
    let fed_clusters = server.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM curated WHERE tax_id = 9606 GROUP BY cluster ORDER BY matched_members_desc LIMIT 3",
            "histograms": true
        }),
    )?;
    assert_eq!(fed_clusters["kind"].as_str(), Some("clusters"));
    assert_eq!(fed_clusters["matched_seq_count"].as_u64(), Some(25));
    assert_eq!(fed_clusters["matched_cluster_count"].as_u64(), Some(4));
    assert_eq!(fed_clusters["returned_count"].as_u64(), Some(3));
    assert_eq!(fed_clusters["has_more"].as_bool(), Some(true));
    assert!(fed_clusters["length_bucket_histogram"].is_array());

    let fed_homolog = server.call_tool(
        "pvault_search_homologs",
        &json!({
            "vault": "sprot2503,pfam_a",
            "mode": "homolog_align",
            "query": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
            "limit": 3
        }),
    )?;
    assert_eq!(fed_homolog["vault"].as_str(), Some("sprot2503,pfam_a"));
    let hom_hits = fed_homolog["top_hits"].as_array().unwrap();
    assert!(!hom_hits.is_empty());
    assert!(hom_hits[0]["description"].as_str().is_some());

    // 5. Wide file export (.tsv, .jsonl, .fasta) on pvault_query and pvault_lookup_accession
    verify_wide_file_exports(&mut server, &tmp_dir)?;

    std::fs::remove_dir_all(&tmp_dir)?;
    Ok(())
}

fn verify_federated_group_mcp_routing<S: pvault_storage::backend::VaultStorage>(
    server: &mut McpServer<S>,
) -> anyhow::Result<()> {
    let insp_all = server.call_tool("pvault_inspect_cluster", &json!({ "target": "PF00001" }))?;
    assert_eq!(insp_all["vault"].as_str(), Some("pfam_a"));
    assert_eq!(insp_all["member_count"].as_u64(), Some(16));

    let insp_group = server.call_tool(
        "pvault_inspect_cluster",
        &json!({ "vault": "curated", "target": "PF00001" }),
    )?;
    assert_eq!(insp_group["vault"].as_str(), Some("pfam_a"));
    assert_eq!(insp_group["member_count"].as_u64(), Some(16));

    let fed_meta = server.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM curated WHERE tax_id = 9606 LIMIT 3 OFFSET 1",
            "histograms": true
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

    // M1: Federated `LIMIT 0` always reports `has_more: false` and omits `next_offset`
    // (preventing infinite pagination loops when `returned_count == 0`).
    let fed_lim0 = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM curated WHERE tax_id = 9606 LIMIT 0 OFFSET 2" }),
    )?;
    assert_eq!(fed_lim0["matched_seq_count"].as_u64(), Some(25));
    assert_eq!(fed_lim0["returned_count"].as_u64(), Some(0));
    assert_eq!(fed_lim0["has_more"].as_bool(), Some(false));
    assert!(fed_lim0.get("next_offset").is_none());

    let fed_lim0_end = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM curated WHERE tax_id = 9606 LIMIT 0 OFFSET 25" }),
    )?;
    assert_eq!(fed_lim0_end["has_more"].as_bool(), Some(false));
    assert!(fed_lim0_end.get("next_offset").is_none());

    let fed_lim0_empty = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM curated WHERE tax_id = 99999999 LIMIT 0" }),
    )?;
    assert_eq!(fed_lim0_empty["matched_seq_count"].as_u64(), Some(0));
    assert_eq!(fed_lim0_empty["has_more"].as_bool(), Some(false));
    assert!(fed_lim0_empty.get("next_offset").is_none());

    let insp_human = server.call_tool(
        "pvault_inspect_cluster",
        &json!({ "target": "PF00001", "where": "tax_id = 9606" }),
    )?;
    assert_eq!(insp_human["vault"].as_str(), Some("pfam_a"));
    assert_eq!(insp_human["member_count"].as_u64(), Some(8));

    verify_mcp_explain_rejected(server);
    Ok(())
}

fn verify_mcp_explain_rejected<S: pvault_storage::backend::VaultStorage>(
    server: &mut McpServer<S>,
) {
    // RM-168: `explain` is trimmed from MCP `pvault_query` and fails closed with a migration hint.
    let err = server
        .call_tool(
            "pvault_query",
            &json!({
                "query": "FROM curated WHERE motif = 'A-C-D' ORDER BY gravy_desc LIMIT 10 OFFSET 0",
                "explain": true
            }),
        )
        .expect_err("retired explain on MCP pvault_query must fail closed");
    assert!(err.to_string().contains("trimmed from MCP"));
}

fn verify_wide_file_exports<S: pvault_storage::backend::VaultStorage>(
    server: &mut McpServer<S>,
    tmp_dir: &std::path::Path,
) -> anyhow::Result<()> {
    let tsv_path = tmp_dir.join("pf00001_wide.tsv");
    let export_res = server.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM pfam_a WHERE family = 'PF00001'",
            "output_path": tsv_path.to_str().unwrap()
        }),
    )?;
    assert_eq!(export_res["exported_rows"].as_u64(), Some(16));
    assert_eq!(export_res["format"].as_str(), Some("tsv"));
    assert!(export_res["handle_id"].is_null());
    let tsv_text = std::fs::read_to_string(&tsv_path)?;
    assert_eq!(tsv_text.lines().count(), 17); // header + 16 rows
    assert!(tsv_text.lines().next().unwrap().ends_with("\tsequence"));

    let proj_tsv_path = tmp_dir.join("pf00001_projected.tsv");
    let proj_res = server.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM pfam_a WHERE family = 'PF00001' SELECT accession, len, tax_id LIMIT 5",
            "output_path": proj_tsv_path.to_str().unwrap()
        }),
    )?;
    assert_eq!(proj_res["exported_rows"].as_u64(), Some(5));
    let proj_text = std::fs::read_to_string(&proj_tsv_path)?;
    assert_eq!(proj_text.lines().next(), Some("accession\tlen\ttax_id"));
    assert_eq!(proj_text.lines().count(), 6);

    let cluster_tsv_path = tmp_dir.join("clusters_export.tsv");
    let cluster_res = server.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM pfam_a WHERE tax_id = 9606 GROUP BY cluster SELECT cluster_id, family_name, matched_members",
            "output_path": cluster_tsv_path.to_str().unwrap()
        }),
    )?;
    assert_eq!(cluster_res["exported_rows"].as_u64(), Some(3));
    let cluster_text = std::fs::read_to_string(&cluster_tsv_path)?;
    assert_eq!(
        cluster_text.lines().next(),
        Some("cluster_id\tfamily\tmatched_member_count")
    );
    assert_eq!(cluster_text.lines().count(), 4);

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
            "output_path": fed_search_tsv.to_str().unwrap()
        }),
    )?;
    assert_eq!(fed_exp["format"].as_str(), Some("tsv"));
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
        9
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
        12
    );

    for uri in [
        "pvault://schema/where-dsl",
        "pvault://schema/where-dsl/tier3a",
        "pvault://schema/prosite-and-3di",
        "pvault://schema/sort-and-projections",
        "pvault://guides/workflows",
        "pvault://guides/scientific-accuracy",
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
        "pvault_query",
        &json!({ "query": "FROM default LIMIT 10 OFFSET 24" }),
    )?;
    assert_eq!(p_last["returned_count"].as_u64(), Some(6));
    assert_eq!(p_last["has_more"].as_bool(), Some(false));
    assert!(p_last.get("next_offset").is_none());

    let p_past_end = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default LIMIT 10 OFFSET 30" }),
    )?;
    assert_eq!(p_past_end["returned_count"].as_u64(), Some(0));
    assert_eq!(p_past_end["has_more"].as_bool(), Some(false));
    assert!(p_past_end.get("next_offset").is_none());

    Ok(())
}

fn verify_limit_zero_has_more_single_and_structures<S: pvault_storage::backend::VaultStorage>(
    server: &mut McpServer<S>,
) -> anyhow::Result<()> {
    // 1. Single-vault unprojected (`format_filter_metadata_response`)
    let s_all = server.call_tool("pvault_query", &json!({ "query": "FROM default LIMIT 0" }))?;
    assert!(s_all["matched_seq_count"].as_u64().unwrap_or(0) > 0);
    assert_eq!(s_all["returned_count"].as_u64(), Some(0));
    assert_eq!(s_all["has_more"].as_bool(), Some(false));
    assert!(s_all.get("next_offset").is_none());

    let s_all_end = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default LIMIT 0 OFFSET 100" }),
    )?;
    assert_eq!(s_all_end["has_more"].as_bool(), Some(false));
    assert!(s_all_end.get("next_offset").is_none());

    // 2. Single-vault projected (`format_projected_single_vault_records`)
    let s_proj = server.call_tool(
        "pvault_query",
        &json!({ "query": "SELECT accession FROM default LIMIT 0 OFFSET 1" }),
    )?;
    assert_eq!(s_proj["returned_count"].as_u64(), Some(0));
    assert_eq!(s_proj["has_more"].as_bool(), Some(false));
    assert!(s_proj.get("next_offset").is_none());

    let s_proj_empty = server.call_tool(
        "pvault_query",
        &json!({ "query": "SELECT accession FROM default WHERE len > 60000 LIMIT 0" }),
    )?;
    assert_eq!(s_proj_empty["matched_seq_count"].as_u64(), Some(0));
    assert_eq!(s_proj_empty["has_more"].as_bool(), Some(false));
    assert!(s_proj_empty.get("next_offset").is_none());

    // 3. Cluster-grouped (`format_clusters_inline_envelope`)
    let c_lim0 = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default GROUP BY cluster LIMIT 0 OFFSET 1" }),
    )?;
    assert!(c_lim0["matched_cluster_count"].as_u64().unwrap_or(0) > 1);
    assert_eq!(c_lim0["returned_count"].as_u64(), Some(0));
    assert_eq!(c_lim0["has_more"].as_bool(), Some(false));
    assert!(c_lim0.get("next_offset").is_none());

    let c_lim0_end = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default GROUP BY cluster LIMIT 0 OFFSET 100" }),
    )?;
    assert_eq!(c_lim0_end["has_more"].as_bool(), Some(false));
    assert!(c_lim0_end.get("next_offset").is_none());

    // 4. Structures (`format_mcp_structures_inline_envelope`)
    let st_lim0 = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM structures LIMIT 0" }),
    )?;
    assert!(st_lim0["matched_chain_count"].as_u64().unwrap_or(0) > 0);
    assert_eq!(st_lim0["returned_count"].as_u64(), Some(0));
    assert_eq!(st_lim0["has_more"].as_bool(), Some(false));
    assert!(st_lim0.get("next_offset").is_none());

    let st_lim0_end = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM structures LIMIT 0 OFFSET 100" }),
    )?;
    assert_eq!(st_lim0_end["has_more"].as_bool(), Some(false));
    assert!(st_lim0_end.get("next_offset").is_none());

    verify_single_vault_select_vault_and_limit_zero_exports(server)
}

fn verify_single_vault_select_vault_and_limit_zero_exports<
    S: pvault_storage::backend::VaultStorage,
>(
    server: &mut McpServer<S>,
) -> anyhow::Result<()> {
    // 5. M3: Single-vault `SELECT ..., vault` stamps concrete vault name across sequences & clusters
    let s_vault = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default LIMIT 2 SELECT accession, vault" }),
    )?;
    let expected_vault = s_vault["vault"].as_str().expect("vault label").to_owned();
    let s_recs = s_vault["records"].as_array().expect("records array");
    assert!(!s_recs.is_empty());
    for rec in s_recs {
        assert_eq!(rec["vault"].as_str(), Some(expected_vault.as_str()));
    }

    let c_vault = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default GROUP BY cluster LIMIT 2 SELECT cluster_id, vault, matched_member_count" }),
    )?;
    let c_recs = c_vault["clusters"].as_array().expect("clusters array");
    assert!(!c_recs.is_empty());
    for rec in c_recs {
        assert_eq!(rec["vault"].as_str(), Some(expected_vault.as_str()));
    }

    // 6. M1 & M3: Single-vault export with `LIMIT 0` writes 0 data rows instead of clamping to 1,
    // and `LIMIT 2 SELECT accession, vault` stamps the concrete vault name in the exported TSV.
    let tmp_dir = tempfile::tempdir()?;
    let seq_exp_path = tmp_dir.path().join("limit0_seqs.tsv");
    let seq_exp = server.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM default LIMIT 0 SELECT accession, vault",
            "output_path": seq_exp_path.to_string_lossy()
        }),
    )?;
    assert_eq!(seq_exp["exported_rows"].as_u64(), Some(0));

    let cl_exp_path = tmp_dir.path().join("limit0_clusters.tsv");
    let cl_exp = server.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM default GROUP BY cluster LIMIT 0 SELECT cluster_id, vault",
            "output_path": cl_exp_path.to_string_lossy()
        }),
    )?;
    assert_eq!(cl_exp["exported_rows"].as_u64(), Some(0));

    let seq_exp2_path = tmp_dir.path().join("limit2_seqs_vault.tsv");
    let seq_exp2 = server.call_tool(
        "pvault_query",
        &json!({
            "query": "FROM default LIMIT 2 SELECT accession, vault",
            "output_path": seq_exp2_path.to_string_lossy()
        }),
    )?;
    assert_eq!(seq_exp2["exported_rows"].as_u64(), Some(2));
    let tsv_text = std::fs::read_to_string(&seq_exp2_path)?;
    assert!(
        tsv_text.contains(&format!("\t{expected_vault}")),
        "exported TSV must contain concrete vault name '{expected_vault}', got:\n{tsv_text}"
    );

    Ok(())
}

#[test]
fn test_wave2_mcp_default_vault_name_and_structure_vault_handle_resolution() -> anyhow::Result<()> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, Residue, StructureSource, TaxId};
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};
    use std::f32::consts::PI;
    use std::sync::Arc;

    let seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID CustomDef\n#=GF AC PF92001.1\n\
         #=GS sp|P99001|CUST_HUMAN DE Custom default protein OS=Homo sapiens OX=9606 PE=1 SV=1\n\
         sp|P99001|CUST_HUMAN {seq}\n//\n"
    );
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("custom_def.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);

    let p3d_path = tmp.path().join("custom_def.p3d");
    let res: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
    let ang = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); res.len()];
    let atoms = synthesize_ideal_backbone(&res, &ang);
    let frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None)?;
    let s3di = extract_3di_sequence(&atoms);
    let mut pw = StructureVaultWriter::new();
    pw.add_chain(P3dChainInput {
        accession: "AF-P99001-F1".to_owned(),
        secondary_accession: Some("P99001".to_owned()),
        description: "Custom default 3D".to_owned(),
        tax_id: TaxId::new(9606),
        residues: res.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(res.len())?).unwrap(),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 92,
        col1_worst_quality_q: 88,
        states_3di: s3di,
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open_path(&p3d_path)?);

    // 1. Single-vault `with_shared(...).with_structure_vault(...)` preserves default vault_name
    //    across `McpServer::service()` / `set_default_service` so minted handles resolve cleanly.
    let mut single_server =
        McpServer::with_shared(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));
    let single_mint = single_server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default WHERE len >= 30" }),
    )?;
    let single_h = single_mint["handle_id"]
        .as_str()
        .expect("expected minted handle_id")
        .to_owned();
    assert_eq!(single_mint["matched_seq_count"].as_u64(), Some(1));
    let single_reuse = single_server.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM default WHERE {single_h}") }),
    )?;
    assert_eq!(single_reuse["matched_seq_count"].as_u64(), Some(1));

    // 2. Custom `with_default_vault_name("sprot_custom").with_structure_vault(...)` + named vault
    //    stamps canonical `vault_name` onto both default_service and resolved targets.
    let mut server = McpServer::with_shared(Arc::clone(&reader))
        .with_default_vault_name("sprot_custom")
        .with_structure_vault(Arc::clone(&p3d))
        .with_named_vault(
            "sprot_custom",
            VaultService::new(reader).with_structure_vault(p3d),
        );
    let mint = server.call_tool(
        "pvault_query",
        &json!({ "query": "FROM default WHERE len >= 30" }),
    )?;
    let handle_id = mint["handle_id"]
        .as_str()
        .expect("expected minted handle_id")
        .to_owned();
    assert_eq!(mint["vault"].as_str(), Some("sprot_custom"));
    assert_eq!(mint["matched_seq_count"].as_u64(), Some(1));

    let reuse_def = server.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM default WHERE {handle_id}") }),
    )?;
    assert_eq!(reuse_def["matched_seq_count"].as_u64(), Some(1));

    let reuse_named = server.call_tool(
        "pvault_query",
        &json!({ "query": format!("FROM sprot_custom WHERE {handle_id}") }),
    )?;
    assert_eq!(reuse_named["matched_seq_count"].as_u64(), Some(1));
    Ok(())
}

#[test]
fn rm168_single_default_multi_vault_parent_accession_routes_to_owning_named_vault()
-> anyhow::Result<()> {
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let default_seq = "MKKLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLL";
    let named_seq = "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIK";
    let named_seq_b = "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIR";

    let sto_default = format!(
        "# STOCKHOLM 1.0\n#=GF ID DefaultOnly\n#=GF AC PF93001.1\n\
         #=GS P10001 DE Default protein\n\
         P10001 {default_seq}\n//\n"
    );
    let sto_named = format!(
        "# STOCKHOLM 1.0\n#=GF ID NamedOwner\n#=GF AC PF93002.1\n\
         #=GS P20002 DE Secondary named vault protein\n\
         #=GS P20003 DE Secondary homolog\n\
         P20002 {named_seq}\n\
         P20003 {named_seq_b}\n//\n"
    );

    let default_path = tmp.path().join("default_only.pvault");
    let mut w_def = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_default.as_bytes()), |c| {
        w_def.add_cluster(c)
    })?;
    w_def.finish(&default_path)?;

    let named_path = tmp.path().join("sprot_named.pvault");
    let mut w_named = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_named.as_bytes()), |c| {
        w_named.add_cluster(c)
    })?;
    w_named.finish(&named_path)?;

    let r_def = Arc::new(VaultReader::open(LocalMmapStorage::open(&default_path)?)?);
    let r_named = Arc::new(VaultReader::open(LocalMmapStorage::open(&named_path)?)?);
    let mut server = McpServer::with_shared(Arc::clone(&r_def))
        .with_default_vault_name("default_only")
        .with_named_vault("default_only", VaultService::new(r_def))
        .with_named_vault("sprot_named", VaultService::new(r_named));

    // Omitting `vault` must discover `P20002` inside `sprot_named` even though `default` is a
    // single vault (`group.len() == 1`).
    let res = server.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "parent": "P20002",
            "mutations": ["A2V", "ins5KDEL"]
        }),
    )?;
    let leaderboard = res["batch_leaderboard"]
        .as_array()
        .expect("batch_leaderboard for 2 mutations");
    assert_eq!(leaderboard.len(), 2);

    // Explicit `vault: "default_only"` must stay strictly scoped and fail closed on `P20002`.
    let scoped_err = server
        .call_tool(
            "pvault_evaluate_construct",
            &json!({
                "vault": "default_only",
                "parent": "P20002",
                "mutations": ["A2V"]
            }),
        )
        .expect_err("explicit vault must not cross-route to sprot_named");
    assert!(
        scoped_err.to_string().contains("P20002"),
        "expected error mentioning P20002, got: {scoped_err}"
    );
    Ok(())
}

#[test]
fn wave4b_req3_mcp_parent_routing_parity_accession_raw_and_orphan() -> anyhow::Result<()> {
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let default_seq = "MKKLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLL";
    let named_seq = "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIK";
    let named_seq_b = "MACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIR";
    let orphan_seq = "MWWWWWYYYYYFFFFFHHHHHKKKKKRRRRRDDDDDEEEEEQQQQQNNNNN";

    let sto_default = format!(
        "# STOCKHOLM 1.0\n#=GF ID DefaultOnly\n#=GF AC PF93101.1\n\
         #=GS P10001 DE Default protein\n\
         P10001 {default_seq}\n//\n"
    );
    let sto_named = format!(
        "# STOCKHOLM 1.0\n#=GF ID NamedOwner\n#=GF AC PF93102.1\n\
         #=GS P20002 DE Secondary named vault protein\n\
         #=GS P20003 DE Secondary homolog\n\
         P20002 {named_seq}\n\
         P20003 {named_seq_b}\n//\n"
    );

    let default_path = tmp.path().join("default_only.pvault");
    let mut w_def = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_default.as_bytes()), |c| {
        w_def.add_cluster(c)
    })?;
    w_def.finish(&default_path)?;

    let named_path = tmp.path().join("sprot_named.pvault");
    let mut w_named = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_named.as_bytes()), |c| {
        w_named.add_cluster(c)
    })?;
    w_named.finish(&named_path)?;

    let r_def = Arc::new(VaultReader::open(LocalMmapStorage::open(&default_path)?)?);
    let r_named = Arc::new(VaultReader::open(LocalMmapStorage::open(&named_path)?)?);
    let mut server = McpServer::with_shared(Arc::clone(&r_def))
        .with_default_vault_name("default_only")
        .with_named_vault("default_only", VaultService::new(r_def))
        .with_named_vault("sprot_named", VaultService::new(r_named));

    // 1. Accession parent="P20002" routes identically standalone vs mutations vs construct_seqs vs DMS
    let standalone_acc =
        server.call_tool("pvault_evaluate_construct", &json!({"parent": "P20002"}))?;
    let mut_acc = server.call_tool(
        "pvault_evaluate_construct",
        &json!({"parent": "P20002", "mutations": ["A2V"]}),
    )?;
    let seqs_acc = server.call_tool(
        "pvault_evaluate_construct",
        &json!({"parent": "P20002", "construct_seqs": [format!(">mut1\n{named_seq_b}")]}),
    )?;
    let dms_acc = server.call_tool(
        "pvault_evaluate_construct",
        &json!({"parent": "P20002", "scan_mutagenesis_span": [1, 10]}),
    )?;
    for (lbl, other) in [
        ("mutations", &mut_acc),
        ("construct_seqs", &seqs_acc),
        ("dms", &dms_acc),
    ] {
        assert_eq!(
            standalone_acc["chains"][0]["cluster_id"], other["chains"][0]["cluster_id"],
            "accession parent cluster_id mismatch for {lbl}"
        );
        assert_eq!(
            standalone_acc["chains"][0]["neff"], other["chains"][0]["neff"],
            "accession parent neff mismatch for {lbl}"
        );
    }

    // 2. Homologous raw-sequence parent under multi-vault selector ("all") matches standalone vs mutations
    let raw_standalone = server.call_tool(
        "pvault_evaluate_construct",
        &json!({"vault": "all", "parent": named_seq}),
    )?;
    let raw_mut = server.call_tool(
        "pvault_evaluate_construct",
        &json!({"vault": "all", "parent": named_seq, "mutations": ["A2V"]}),
    )?;
    assert_eq!(
        raw_standalone["chains"][0]["cluster_id"],
        raw_mut["chains"][0]["cluster_id"]
    );
    assert_eq!(
        raw_standalone["chains"][0]["neff"],
        raw_mut["chains"][0]["neff"]
    );

    // 3. Orphan raw-sequence parent under multi-vault selector ("all") must NOT fail closed on mutations
    let orphan_standalone = server.call_tool(
        "pvault_evaluate_construct",
        &json!({"vault": "all", "parent": orphan_seq}),
    )?;
    let orphan_mut = server.call_tool(
        "pvault_evaluate_construct",
        &json!({"vault": "all", "parent": orphan_seq, "mutations": ["W2A"]}),
    )?;
    assert_eq!(
        orphan_standalone["chains"][0]["cluster_id"],
        orphan_mut["chains"][0]["cluster_id"]
    );
    Ok(())
}
