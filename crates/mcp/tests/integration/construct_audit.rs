use super::common::build_wave4_mcp_server;
use pvault_audit::{ChainSurfaceAuditDto, VaultAuditExt};
use pvault_core::types::TopologyMode;
use pvault_mcp::{JsonRpcRequest, MAX_MCP_RESPONSE_BYTES, McpServer};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use serde_json::{Value, json};
use std::io::Cursor;

#[test]
fn test_wave3_surface_audit_dto_serde_wire_omission() -> anyhow::Result<()> {
    let zero_dto = ChainSurfaceAuditDto::default();
    let zero_json = serde_json::to_value(&zero_dto)?;
    assert!(zero_json.get("metal_coordinated_cysteines_count").is_none());
    assert!(zero_json.get("metal_coordinated_residues").is_none());
    assert!(zero_json.get("template_coverage_pct").is_none());
    let legacy_roundtrip: ChainSurfaceAuditDto = serde_json::from_value(zero_json)?;
    assert_eq!(legacy_roundtrip.template_coverage_pct, None);
    let nonzero_dto = ChainSurfaceAuditDto {
        metal_coordinated_cysteines_count: 4,
        metal_coordinated_residues: [3u16, 6, 26, 30]
            .into_iter()
            .filter_map(pvault_core::types::ConstructPos1::new)
            .collect(),
        template_coverage_pct: Some(84),
        ..Default::default()
    };
    let nonzero_json = serde_json::to_value(&nonzero_dto)?;
    assert_eq!(nonzero_json["metal_coordinated_cysteines_count"], 4);
    assert!(nonzero_json.get("metal_coordinated_residues").is_none());
    assert_eq!(nonzero_json["template_coverage_pct"], 84);
    let pop_roundtrip: ChainSurfaceAuditDto = serde_json::from_value(nonzero_json)?;
    assert_eq!(pop_roundtrip.template_coverage_pct, Some(84));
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
            "arguments": { "cluster": 0, "sequence": kinb3 }
        }),
    })?;
    assert!(raw_kinb3.len() < MAX_MCP_RESPONSE_BYTES);
    assert!(!raw_kinb3.contains("metal_coordinated_residues"));
    let kinb3_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster": 0, "sequence": kinb3 }),
    )?;
    assert!(kinb3_val["chains"][0].get("violations").is_none());

    let kinb2_del = format!("{}{}", &kinb2[..139], &kinb2[155..]);
    let del_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster": 0, "sequence": kinb2_del }),
    )?;
    let viols_val = if let Some(handle) = del_val["report_handle"].as_str() {
        let (_, ch_rpc) = read_mcp_resource_json(
            &mut server,
            166,
            &format!("pvault://audit/@{handle}/chain/1"),
        )?;
        let ch_doc: Value = serde_json::from_str(
            ch_rpc["result"]["contents"][0]["text"]
                .as_str()
                .expect("chain 1 text"),
        )?;
        ch_doc["chain"]["violations"].clone()
    } else {
        del_val["chains"][0]["violations"].clone()
    };
    let viols = viols_val.as_array().expect("violations array");
    assert!(!viols.is_empty());
    assert!(viols.iter().any(|v| {
        v["defect_kind"].as_str() == Some("deleted")
            && v["query_pos_1based"]
                .as_u64()
                .is_some_and(|p| (1..=(kinb2_del.len() as u64)).contains(&p))
    }));

    let gcn4_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster": 0, "sequence": gcn4 }),
    )?;
    assert_eq!(
        gcn4_val["chains"][0]["longest_idr"].as_u64().unwrap_or(0),
        0
    );
    let idr_1d = format!("PEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEP{flz1}");
    let flz1_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster": 0, "sequence": idr_1d }),
    )?;
    assert!(flz1_val["chains"][0]["longest_idr"].as_u64().unwrap_or(0) >= 45);
    assert!(
        flz1_val["issues"]
            .as_array()
            .expect("issues")
            .iter()
            .any(|d| d["code"].as_str() == Some("LONG_DISORDERED_SEGMENT")
                && d["severity"].as_str() == Some("info"))
    );
    Ok(())
}

#[test]
fn test_wave4_mcp_evaluate_construct_severity_tier_and_znf_anchor_parity() -> anyhow::Result<()> {
    let flz1 = concat!(
        "PEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEP",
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
            "arguments": { "cluster": 0, "sequence": seq_cons_str }
        }),
    })?;
    assert!(raw_warn.len() < MAX_MCP_RESPONSE_BYTES);
    let warn_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster": 0, "sequence": seq_cons_str }),
    )?;
    assert_eq!(warn_val["status"].as_str(), Some("warning"));
    assert_eq!(warn_val["error_count"].as_u64(), Some(0));
    assert!(
        warn_val["chains"][0]["violations"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
    );
    let warn_issues = warn_val["issues"].as_array().expect("issues");
    assert!(warn_issues.iter().any(|d| {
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
            "arguments": { "cluster": 0, "sequence": seq_dfg_str }
        }),
    })?;
    assert!(raw_err.len() < MAX_MCP_RESPONSE_BYTES);
    let err_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster": 0, "sequence": seq_dfg_str }),
    )?;
    assert_eq!(err_val["status"].as_str(), Some("error"));
    assert!(err_val["error_count"].as_u64().unwrap_or(0) >= 1);
    let err_issues = err_val["issues"].as_array().expect("issues");
    assert!(err_issues.iter().any(|d| {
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
            "arguments": { "cluster": 1, "sequence": flz1 }
        }),
    })?;
    assert!(raw_flz1.len() < MAX_MCP_RESPONSE_BYTES);
    let flz1_mcp = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "cluster": 1, "sequence": flz1 }),
    )?;
    assert!(
        !flz1_mcp["chains"][0]["soluble_core_crop"]["crop_applied"]
            .as_bool()
            .unwrap_or(false),
        "1D FLZ1 without .p3d must abstain from cropping"
    );
    assert_eq!(
        flz1_mcp["chains"][0]["soluble_core_crop"]["recommended_span"]["start"].as_u64(),
        Some(1)
    );
    assert_eq!(
        flz1_mcp["chains"][0]["soluble_core_crop"]["recommended_span"]["end"].as_u64(),
        Some(232)
    );
    assert!(
        flz1_mcp["checks"]["skipped"]
            .as_array()
            .expect("checks.skipped")
            .iter()
            .any(|d| d["code"].as_str() == Some("SOLUBLE_CORE_CROP_SKIPPED"))
    );
    Ok(())
}

fn synthesize_compact_core_with_extended_tails_mcp(
    residues: &[pvault_core::types::Residue],
    core_start0: usize,
    core_end0: usize,
) -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
    use pvault_3d::nerf::synthesize_ideal_backbone;
    use pvault_core::types::Residue;
    use std::f32::consts::PI;

    let ext = (-135.0_f32.to_radians(), 135.0_f32.to_radians(), PI);
    let helix = (-58.0_f32.to_radians(), -47.0_f32.to_radians(), PI);
    let mut angles = vec![ext; residues.len()];
    for a in &mut angles[core_start0..core_end0] {
        *a = helix;
    }
    let probe = vec![Residue::A; 53];
    let grid = [-120.0_f32, -90.0, -60.0, 0.0, 60.0, 90.0, 120.0];
    let mut best_turn = [helix; 3];
    let mut best_contacts = 0usize;
    'search: for &phi1 in &grid {
        for &psi1 in &grid {
            for &phi2 in &grid {
                for &psi2 in &grid {
                    let mut cand_ang = vec![helix; 53];
                    cand_ang[25] = (phi1.to_radians(), psi1.to_radians(), PI);
                    cand_ang[26] = (phi2.to_radians(), psi2.to_radians(), PI);
                    cand_ang[27] = (phi1.to_radians(), (-psi2).to_radians(), PI);
                    let cand = synthesize_ideal_backbone(&probe, &cand_ang);
                    let mut min_d2 = f32::INFINITY;
                    let mut contacts = 0usize;
                    for i in 2..24 {
                        for j in 29..51 {
                            let d2 = pvault_3d::nerf::dist_sq(cand[i].ca, cand[j].ca);
                            min_d2 = min_d2.min(d2);
                            if d2 <= 64.0 {
                                contacts += 1;
                            }
                        }
                    }
                    if min_d2 >= 14.0 && contacts > best_contacts {
                        best_contacts = contacts;
                        best_turn = [cand_ang[25], cand_ang[26], cand_ang[27]];
                        if best_contacts >= 28 {
                            break 'search;
                        }
                    }
                }
            }
        }
    }
    let mid = core_start0 + (core_end0 - core_start0) / 2;
    angles[mid..(mid + 3)].copy_from_slice(&best_turn);
    synthesize_ideal_backbone(residues, &angles)
}

fn read_chain1_inline_or_spilled(
    server: &mut McpServer<LocalMmapStorage>,
    payload: &Value,
    req_id: u64,
) -> anyhow::Result<Value> {
    if let Some(handle) = payload["report_handle"].as_str() {
        let (_, ch_rpc) =
            read_mcp_resource_json(server, req_id, &format!("pvault://audit/@{handle}/chain/1"))?;
        let ch_doc: Value = serde_json::from_str(
            ch_rpc["result"]["contents"][0]["text"]
                .as_str()
                .expect("chain 1 text"),
        )?;
        Ok(ch_doc["chain"].clone())
    } else {
        Ok(payload["chains"][0].clone())
    }
}

#[test]
fn test_wave6_mcp_evaluate_construct_3d_crop_and_cropped_buffer_audit() -> anyhow::Result<()> {
    use pvault_3d::nerf::AnchoredTorsionFrame;
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, Residue, StructureSource, TaxId};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };

    let flz1 = concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    );
    let tmp = tempfile::tempdir()?;
    let (server, _) = build_wave4_mcp_server(tmp.path(), flz1)?;

    let p3d_path = tmp.path().join("structures.p3d");
    let flz1_res: Vec<Residue> = flz1.bytes().filter_map(Residue::from_ascii).collect();
    let atoms0 = synthesize_compact_core_with_extended_tails_mcp(&flz1_res, 73, 128);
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
    let flz1_3d_out = tmp.path().join("flz1_3d_full_export.json");
    let flz1_3d_mcp = server_3d.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "cluster": 1,
            "sequence": flz1,
            "output_path": flz1_3d_out.to_string_lossy(),
        }),
    )?;
    assert!(
        serde_json::to_vec(&flz1_3d_mcp)?.len() <= pvault_mcp::MAX_MCP_CONSTRUCT_AUDIT_BYTES,
        "MCP evaluate_construct payload must stay <= 8,192 B"
    );
    let flz1_3d_chain0 = read_chain1_inline_or_spilled(&mut server_3d, &flz1_3d_mcp, 421)?;
    assert_eq!(
        flz1_3d_chain0["soluble_core_crop"]["crop_applied"].as_bool(),
        Some(true)
    );
    assert_eq!(
        flz1_3d_chain0["soluble_core_crop"]["recommended_span"]["start"].as_u64(),
        Some(66),
        "micro-snap steps N-terminus from Tyr68 to Ser66 to avoid aromatic N-degron"
    );
    assert_eq!(
        flz1_3d_chain0["soluble_core_crop"]["recommended_span"]["end"].as_u64(),
        Some(135),
        "micro-snap steps C-terminus from Glu134 (penultimate Ile133) to Arg135 to avoid hydrophobic C-plug"
    );
    assert!(flz1_3d_chain0["cropped_buffer_audit"]["charge_epps_ph85"].is_number());
    assert!(
        flz1_3d_chain0["protein_sol_score"].is_number(),
        "Cytosolic >= 20 aa construct must expose Protein-Sol score on MCP wire"
    );
    assert!(
        flz1_3d_chain0["cropped_buffer_audit"]
            .get("charge_curve_ph55_95")
            .is_none(),
        "Default MCP wire omits charge_curve_ph55_95 unless include_curves=true"
    );
    let flz1_3d_full: serde_json::Value = serde_json::from_slice(&std::fs::read(&flz1_3d_out)?)?;
    assert_eq!(
        flz1_3d_full["chains"][0]["soluble_core_crop"]["crop_applied"].as_bool(),
        Some(true),
        "output_path JSON export must preserve full normalized report"
    );
    Ok(())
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
            "sequence": fasta,
            "include_epistasis": true,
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

    // 1a. Unanchored single-point catalytic D14->E knockout (`98.3%` aligned-span ID, 1 sub,
    //     non-vault-member, H_emp = 0.00, occ = 1.00, functional @kinase_dfg site): under
    //     `INV-PR3-UNANCHORED-ACTIVE-SITE-4` (RW-2), escalates to `error_count == 1`.
    let mut unanchored_bytes = seq0.clone().into_bytes();
    unanchored_bytes[13] = b'E';
    let unanchored_seq = String::from_utf8(unanchored_bytes)?;
    let unanchored_fasta = format!(">unanchored_mutant [COFACTOR=Mg(2+)]\n{unanchored_seq}");
    let raw_unanchored = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(501),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": { "sequence": unanchored_fasta }
        }),
    })?;
    assert!(raw_unanchored.len() < MAX_MCP_RESPONSE_BYTES);
    let unanchored_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "sequence": unanchored_fasta }),
    )?;
    assert_eq!(unanchored_val["error_count"].as_u64(), Some(1));
    assert_eq!(unanchored_val["cluster_id"].as_u64(), Some(0));

    // 1b. Unanchored diverged natural homolog / pseudoenzyme (~78% aligned-span ID, >5 subs,
    //     carrying D14->E): 3-part WT guard blocks escalation (`error_count == 0`, `info_count >= 1`).
    let mut diverged_bytes = seq0.into_bytes();
    diverged_bytes[13] = b'E';
    for pos in [20, 23, 26, 29, 32, 35, 38, 41, 44, 47, 50, 53] {
        diverged_bytes[pos] = if diverged_bytes[pos] == b'A' {
            b'G'
        } else {
            b'A'
        };
    }
    let diverged_seq = String::from_utf8(diverged_bytes)?;
    let diverged_fasta = format!(">unanchored_homolog [COFACTOR=Mg(2+)]\n{diverged_seq}");
    let diverged_val = server.call_tool(
        "pvault_evaluate_construct",
        &json!({ "sequence": diverged_fasta }),
    )?;
    assert_eq!(diverged_val["error_count"].as_u64(), Some(0));
    assert!(diverged_val["info_count"].as_u64().unwrap_or(0) >= 1);
    assert!(
        diverged_val["issues"]
            .as_array()
            .expect("diverged issues")
            .iter()
            .any(|d| d["code"].as_str() == Some("CONSERVED_CLADE_DIVERGENCE_INFO")),
        "diverged homolog must still emit CONSERVED_CLADE_DIVERGENCE_INFO"
    );
    assert_eq!(diverged_val["cluster_id"].as_u64(), Some(0));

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
            "arguments": { "sequence": fasta_16 }
        }),
    })?;
    assert!(
        raw_16.len() <= pvault_mcp::MAX_MCP_CONSTRUCT_AUDIT_BYTES,
        "16-chain MCP response exceeded {} B: {} B",
        pvault_mcp::MAX_MCP_CONSTRUCT_AUDIT_BYTES,
        raw_16.len()
    );
    Ok(())
}

fn read_mcp_resource_json(
    server: &mut McpServer<LocalMmapStorage>,
    id: u64,
    uri: &str,
) -> anyhow::Result<(usize, Value)> {
    let raw = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(id),
        method: "resources/read".to_owned(),
        params: json!({ "uri": uri }),
    })?;
    let parsed: Value = serde_json::from_str(&raw)?;
    Ok((raw.len(), parsed))
}

fn unwrap_rpc_payload(raw_rpc: &str) -> anyhow::Result<Value> {
    let rpc: Value = serde_json::from_str(raw_rpc)?;
    Ok(rpc["result"]
        .get("structuredContent")
        .cloned()
        .unwrap_or_else(|| {
            serde_json::from_str(
                rpc["result"]["content"][0]["text"]
                    .as_str()
                    .expect("content text"),
            )
            .expect("parse text summary")
        }))
}

fn assert_audit_drilldown_resources(
    server: &mut McpServer<LocalMmapStorage>,
    handle: &str,
    spilled_bytes: &[u8],
) -> anyhow::Result<()> {
    for uri in [
        format!("pvault://audit/@{handle}/chain/1"),
        format!("pvault://audit/@{handle}/issues"),
        format!("pvault://audit/@{handle}/diagnostics"),
        format!("pvault://audit/@{handle}/variants"),
        format!("pvault://audit/@{handle}/leaderboard?offset=0&limit=32"),
        format!("pvault://audit/@{handle}/post_crop"),
        format!("pvault://audit/@{handle}/raw"),
        format!("pvault://audit/@{handle}/raw?offset=0&limit=512"),
    ] {
        let (n_bytes, parsed) = read_mcp_resource_json(server, 602, &uri)?;
        assert!(n_bytes <= pvault_mcp::MAX_MCP_AUDIT_RESOURCE_BYTES);
        assert!(
            parsed.get("error").is_none(),
            "resource {uri} failed: {parsed}"
        );
    }

    let (_, raw_full_rpc) =
        read_mcp_resource_json(server, 6025, &format!("pvault://audit/@{handle}/raw"))?;
    let raw_slice: Value = serde_json::from_str(
        raw_full_rpc["result"]["contents"][0]["text"]
            .as_str()
            .expect("raw text"),
    )?;
    assert_eq!(
        raw_slice["total_bytes"].as_u64(),
        Some(spilled_bytes.len() as u64)
    );
    let raw_chunk = raw_slice["chunk"].as_str().expect("chunk").as_bytes();
    assert!(!raw_chunk.is_empty());
    assert_eq!(
        raw_slice["returned_bytes"].as_u64(),
        Some(raw_chunk.len() as u64)
    );
    assert_eq!(
        raw_slice["has_more"].as_bool(),
        Some(raw_chunk.len() < spilled_bytes.len())
    );
    assert_eq!(raw_chunk, &spilled_bytes[..raw_chunk.len()]);

    let (_, missing_rpc) = read_mcp_resource_json(server, 603, "pvault://audit/@a_9999/issues")?;
    assert_eq!(missing_rpc["error"]["code"].as_i64(), Some(-32602));
    Ok(())
}

#[test]
fn test_pass2_mcp_summary_spill_and_all_drilldown_resources() -> anyhow::Result<()> {
    let flz1 = concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    );
    let tmp = tempfile::tempdir()?;
    let (mut server, seq0) = build_wave4_mcp_server(tmp.path(), flz1)?;
    let out_file = tmp.path().join("explicit_summary_spill.json");
    let wt1 = seq0.as_bytes()[0] as char;
    let alt1 = if wt1 == 'A' { 'V' } else { 'A' };
    let muts_128: Vec<String> = (0..128).map(|i| format!("V{i:03}={wt1}1{alt1}")).collect();

    let raw_sum = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(601),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": {
                "cluster": 0,
                "sequence": seq0,
                "mutations": muts_128,
                "scan_mutagenesis_span": [1, 20],
                "include_epistasis": true,
                "include_rescue": true,
                "output_path": out_file.to_string_lossy()
            }
        }),
    })?;
    assert!(raw_sum.len() <= pvault_mcp::MAX_MCP_AUDIT_SUMMARY_BYTES);
    let sc = unwrap_rpc_payload(&raw_sum)?;
    assert_eq!(
        sc["summary_reason"].as_str(),
        Some("payload_exceeded_budget")
    );
    assert_eq!(
        sc["report_path"].as_str(),
        Some(out_file.to_string_lossy().as_ref())
    );
    let spilled_bytes = std::fs::read(&out_file)?;
    assert_eq!(
        sc["report_bytes"].as_u64(),
        Some(spilled_bytes.len() as u64)
    );
    let spilled_json: Value = serde_json::from_slice(&spilled_bytes)?;
    assert!(spilled_json["chains"][0].get("buffer_audit").is_some());
    assert!(spilled_json.get("diagnostics").is_none());
    for issue in spilled_json["issues"].as_array().into_iter().flatten() {
        let obj = issue.as_object().expect("issue object");
        for forbidden in [
            "chain_header",
            "chain_length",
            "source_basis",
            "evidence_grade",
        ] {
            assert!(!obj.contains_key(forbidden));
        }
    }

    let handle = sc["report_handle"]
        .as_str()
        .expect("report_handle")
        .to_owned();
    assert!(handle.starts_with("a_"));
    assert_audit_drilldown_resources(&mut server, &handle, &spilled_bytes)
}

#[test]
fn test_pass2_mcp_audit_handle_lru_eviction_and_remote_sink_isolation() -> anyhow::Result<()> {
    let flz1 = concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    );
    let tmp = tempfile::tempdir()?;
    let (mut server, seq0) = build_wave4_mcp_server(tmp.path(), flz1)?;
    let wt1 = seq0.as_bytes()[0] as char;
    let alt1 = if wt1 == 'A' { 'V' } else { 'A' };
    let muts_64: Vec<String> = (0..64).map(|i| format!("V{i:02}={wt1}1{alt1}")).collect();

    let first = server.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "cluster": 0,
            "sequence": seq0,
            "mutations": muts_64,
            "scan_mutagenesis_span": [1, 20],
            "include_epistasis": true,
            "output_path": tmp.path().join("lru_first.json").to_string_lossy()
        }),
    )?;
    let first_handle = first["report_handle"].as_str().expect("handle").to_owned();
    let mut latest_handle = first_handle.clone();
    for step in 0..pvault_mcp::MAX_ACTIVE_AUDIT_HANDLES {
        let val = server.call_tool(
            "pvault_evaluate_construct",
            &json!({
                "cluster": 0,
                "sequence": seq0,
                "mutations": muts_64,
                "scan_mutagenesis_span": [1, 20],
                "include_epistasis": true,
                "output_path": tmp.path().join(format!("lru_{step}.json")).to_string_lossy()
            }),
        )?;
        latest_handle = val["report_handle"].as_str().expect("handle").to_owned();
    }
    let evicted_rpc: Value = serde_json::from_str(&server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(604),
        method: "resources/read".to_owned(),
        params: json!({ "uri": format!("pvault://audit/@{first_handle}/issues") }),
    })?)?;
    assert_eq!(evicted_rpc["error"]["code"].as_i64(), Some(-32602));
    let newest_rpc: Value = serde_json::from_str(&server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(605),
        method: "resources/read".to_owned(),
        params: json!({ "uri": format!("pvault://audit/@{latest_handle}/issues") }),
    })?)?;
    assert!(newest_rpc.get("error").is_none());

    let sink_called = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let sink_flag = std::sync::Arc::clone(&sink_called);
    let mut remote = McpServer::with_shared(std::sync::Arc::clone(&server.reader))
        .with_artifact_sink(std::sync::Arc::new(move |_bytes| {
            sink_flag.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            "/result/download/ticket-pass2".to_owned()
        }));
    remote.set_artifact_base_origin(Some("https://pvault.example.org".to_owned()));
    remote.set_audit_handle_policy(pvault_mcp::AuditHandlePolicy::Disabled);

    let forbidden_path = tmp.path().join("must_not_exist.json");
    let reject_rpc: Value = serde_json::from_str(&remote.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(606),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": {
                "cluster": 0,
                "sequence": seq0,
                "output_path": forbidden_path.to_string_lossy()
            }
        }),
    })?)?;
    assert_eq!(reject_rpc["error"]["code"].as_i64(), Some(-32000));
    assert!(
        reject_rpc["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("output_path")),
        "expected output_path rejection message: {reject_rpc}"
    );
    assert!(!forbidden_path.exists());

    let remote_val = remote.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "cluster": 0,
            "sequence": seq0,
            "mutations": muts_64,
            "scan_mutagenesis_span": [1, 20],
            "include_epistasis": true
        }),
    )?;
    assert_eq!(
        remote_val["download_url"].as_str(),
        Some("https://pvault.example.org/result/download/ticket-pass2")
    );
    assert!(remote_val.get("report_handle").is_none());
    assert_eq!(sink_called.load(std::sync::atomic::Ordering::SeqCst), 1);
    Ok(())
}

#[test]
fn test_pass2_mcp_16_chain_oversized_summary_strictly_under_8k_wire_envelope() -> anyhow::Result<()>
{
    use std::fmt::Write as _;

    let flz1 = concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    );
    let tmp = tempfile::tempdir()?;
    let (mut server, seq0) = build_wave4_mcp_server(tmp.path(), flz1)?;

    // Build 16 distinct heterogeneous chains with long headers so the full report exceeds 24 KiB
    // AND the Executive Summary JSON sits in the ~4.5-6.5 KiB band (where DualContentAndStructured
    // would exceed 8,192 B unless handle_tools_call enforces MAX_MCP_AUDIT_SUMMARY_BYTES - 1).
    let mut fasta_16 = String::new();
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    for idx in 0..16usize {
        let mut bytes = seq0.as_bytes().to_vec();
        bytes[13] = b'E';
        bytes[2] = alphabet[idx % alphabet.len()];
        bytes[5] = alphabet[(idx * 3 + 1) % alphabet.len()];
        let mutated = String::from_utf8(bytes)?;
        let _ = writeln!(
            fasta_16,
            ">subunit_{idx:02}_heterogeneous_complex_chain_with_descriptive_name_for_8k_gate\n{mutated}"
        );
    }

    let raw_frame = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(607),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": { "sequence": fasta_16 }
        }),
    })?;
    assert!(
        raw_frame.len() <= pvault_mcp::MAX_MCP_AUDIT_SUMMARY_BYTES,
        "16-chain Executive Summary JSON-RPC frame breached < 8,192 B: {} B",
        raw_frame.len()
    );
    let rpc: Value = serde_json::from_str(&raw_frame)?;
    let sc = rpc["result"]
        .get("structuredContent")
        .cloned()
        .unwrap_or_else(|| {
            serde_json::from_str(
                rpc["result"]["content"][0]["text"]
                    .as_str()
                    .expect("content text"),
            )
            .expect("parse text summary")
        });
    assert_eq!(
        sc["summary_reason"].as_str(),
        Some("payload_exceeded_budget")
    );
    assert_eq!(sc["chain_count"].as_u64(), Some(16));
    assert!(
        sc["report_bytes"].as_u64().unwrap_or(0) > pvault_mcp::MAX_MCP_CONSTRUCT_AUDIT_BYTES as u64
    );
    if let Some(rp) = sc["report_path"].as_str() {
        let _ = std::fs::remove_file(rp);
    }
    Ok(())
}

#[test]
fn test_wave2_pr6_mcp_dna_schema_budget_and_default_zero_overhead() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let ubq = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
    let (mut server, _seq0) = build_wave4_mcp_server(tmp.path(), ubq)?;

    let tools_list_raw = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(701),
        method: "tools/list".to_owned(),
        params: json!({}),
    })?;
    let tools_rpc: Value = serde_json::from_str(&tools_list_raw)?;
    let tools_min = serde_json::to_string(&tools_rpc["result"]["tools"])?;
    assert!(
        tools_min.len() < pvault_mcp::MAX_MCP_TOOLS_LIST_BYTES,
        "tools/list minified {} B must stay < {} B",
        tools_min.len(),
        pvault_mcp::MAX_MCP_TOOLS_LIST_BYTES
    );

    let default_val = server.call_tool("pvault_evaluate_construct", &json!({ "sequence": ubq }))?;
    assert!(
        default_val.get("dna").is_none(),
        "default emit_dna=false must omit dna field"
    );
    Ok(())
}

#[test]
fn test_wave2_pr6_mcp_dna_io_strict_16k_spill_and_resource_drilldown() -> anyhow::Result<()> {
    use pvault_core::dna::{
        DnaCodonHost, DnaOptimizeConfig, DnaOptimizeInput, optimize_coding_dna,
    };
    use pvault_core::types::Residue;

    let tmp = tempfile::tempdir()?;
    let ubq = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
    let (mut server, _seq0) = build_wave4_mcp_server(tmp.path(), ubq)?;

    // Large DNA optimization (> 18 KiB raw ATGC input + output) stays strictly < 16,384 B on
    // JSON-RPC wire AND spills losslessly to pvault://audit/@a_xxxx/dna with UTF-8 byte-chunk paging!
    let long_protein = ubq.repeat(40); // 3,040 aa -> 9,123 bp input + 9,123 bp output (> 18 KiB raw)
    let long_res: Vec<Residue> = long_protein
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let long_seed = optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &long_res,
        original_cds_dna: None,
        wt_protein_residues: None,
        config: DnaOptimizeConfig {
            host: DnaCodonHost::EColiK12,
            ..DnaOptimizeConfig::default()
        },
    })
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    let long_dna = long_seed.optimized_dna.expect("long dna");
    let raw_dna_rpc = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(702),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": {
                "sequence": long_dna,
                "host": "e_coli",
                "translate_dna": true,
                "emit_dna": true
            }
        }),
    })?;
    assert!(
        raw_dna_rpc.len() < pvault_mcp::MAX_MCP_RESPONSE_BYTES,
        "DNA MCP JSON-RPC frame {} B breached INV-5.1 < {} B",
        raw_dna_rpc.len(),
        pvault_mcp::MAX_MCP_RESPONSE_BYTES
    );
    let dna_rpc: Value = serde_json::from_str(&raw_dna_rpc)?;
    assert!(
        dna_rpc.get("error").is_none(),
        "unexpected error: {dna_rpc}"
    );
    let payload: Value = dna_rpc["result"]
        .get("structuredContent")
        .cloned()
        .unwrap_or_else(|| {
            serde_json::from_str(
                dna_rpc["result"]["content"][0]["text"]
                    .as_str()
                    .expect("content text"),
            )
            .expect("parse text")
        });
    let handle = payload["report_handle"]
        .as_str()
        .expect("DNA spill/inline must register a_xxxx handle");
    assert!(handle.starts_with("a_"), "unexpected handle: {handle}");

    // Verify pvault://audit/@a_xxxx/dna resource across summary, chunked seq, fna, gb, csv
    for uri in [
        format!("pvault://audit/@{handle}/dna?format=json&section=summary"),
        format!(
            "pvault://audit/@{handle}/dna?format=json&section=seq&chain_id=1&offset=0&limit=512"
        ),
        format!("pvault://audit/@{handle}/dna?format=fna&chain_id=1&offset=0&limit=512"),
        format!("pvault://audit/@{handle}/dna?format=gb&chain_id=1&offset=0&limit=512"),
        format!("pvault://audit/@{handle}/dna?format=csv&chain_id=1&offset=0&limit=512"),
    ] {
        let res_raw = server.handle_jsonrpc(JsonRpcRequest {
            jsonrpc: "2.0".to_owned(),
            id: json!(703),
            method: "resources/read".to_owned(),
            params: json!({ "uri": uri }),
        })?;
        assert!(
            res_raw.len() < pvault_mcp::MAX_MCP_RESPONSE_BYTES,
            "resource {uri} frame {} B breached < 16,384 B",
            res_raw.len()
        );
        let res_rpc: Value = serde_json::from_str(&res_raw)?;
        assert!(
            res_rpc.get("error").is_none(),
            "resource read failed for {uri}: {res_rpc}"
        );
        let text = res_rpc["result"]["contents"][0]["text"]
            .as_str()
            .expect("resource text");
        assert!(!text.is_empty());
    }

    if let Some(rp) = payload["report_path"].as_str() {
        let _ = std::fs::remove_file(rp);
    }
    Ok(())
}

#[test]
fn test_wave2_pr6_mcp_dna_remote_disabled_handle_spill_under_16k() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let ubq = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
    let (server, _seq0) = build_wave4_mcp_server(tmp.path(), ubq)?;
    let long_protein = ubq.repeat(60);

    let mut remote = McpServer::with_shared(std::sync::Arc::clone(&server.reader))
        .with_artifact_sink(std::sync::Arc::new(|_bytes| {
            "/result/download/dna-spill-ticket".to_owned()
        }));
    remote.set_artifact_base_origin(Some("https://pvault.example.org".to_owned()));
    remote.set_audit_handle_policy(pvault_mcp::AuditHandlePolicy::Disabled);

    let remote_frame = remote.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(704),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": {
                "sequence": long_protein,
                "host": "e_coli",
                "emit_dna": true
            }
        }),
    })?;
    assert!(
        remote_frame.len() < pvault_mcp::MAX_MCP_RESPONSE_BYTES,
        "remote disabled-handle DNA frame {} B breached < 16,384 B",
        remote_frame.len()
    );
    let remote_rpc: Value = serde_json::from_str(&remote_frame)?;
    let remote_payload: Value = remote_rpc["result"]
        .get("structuredContent")
        .cloned()
        .unwrap_or_else(|| {
            serde_json::from_str(
                remote_rpc["result"]["content"][0]["text"]
                    .as_str()
                    .expect("remote text"),
            )
            .expect("parse remote text")
        });
    assert!(remote_payload.get("report_handle").is_none());
    let has_spilled = remote_payload
        .get("dna")
        .and_then(|d| d["chains"].as_array())
        .is_some_and(|cs| {
            cs.iter()
                .any(|c| c["optimization"]["dna_spilled"].as_bool() == Some(true))
        })
        || remote_payload.get("summary_reason").is_some();
    if has_spilled {
        assert_eq!(
            remote_payload["download_url"].as_str(),
            Some("https://pvault.example.org/result/download/dna-spill-ticket"),
            "compacted/spilled remote DNA response must expose lossless download_url: {remote_payload}"
        );
    }
    Ok(())
}

#[test]
fn test_wave2_pr6_mcp_dna_summary_drilldown_uses_actual_chain_id_for_mixed_multimer()
-> anyhow::Result<()> {
    use pvault_core::dna::{
        DnaCodonHost, DnaOptimizeConfig, DnaOptimizeInput, optimize_coding_dna,
    };
    use pvault_core::types::Residue;

    let tmp = tempfile::tempdir()?;
    let ubq = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
    let (mut server, _seq0) = build_wave4_mcp_server(tmp.path(), ubq)?;

    // Chain 1 is a short valid CDS; Chain 2 is a large coding DNA chain (> 16 KiB) with
    // dna_input_mode="longest_orf" and emit_dna=false. Querying `?chain_id=2` verifies
    // drilldown_uris target actual chain_id=2 (never hardcoding chain_id=1) and emit section="dna".
    let short_cds = "ATGCAGATCTTCGTGAAGACCCTGACCGGCTAA";
    let long_protein = ubq.repeat(75); // 5,700 aa -> 17,103 bp CDS (forces summary spill)
    let long_res: Vec<Residue> = long_protein
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let long_dna = optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &long_res,
        original_cds_dna: None,
        wt_protein_residues: None,
        config: DnaOptimizeConfig {
            host: DnaCodonHost::EColiK12,
            ..DnaOptimizeConfig::default()
        },
    })
    .map_err(|e| anyhow::anyhow!("{e}"))?
    .optimized_dna
    .expect("long dna");

    let mixed_fasta = format!(">Chain1_ShortCds\n{short_cds}\n>Chain2_CodingDna\n{long_dna}");
    let call_raw = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(705),
        method: "tools/call".to_owned(),
        params: json!({
            "name": "pvault_evaluate_construct",
            "arguments": {
                "sequence": mixed_fasta,
                "host": "e_coli",
                "translate_dna": true,
                "emit_dna": false
            }
        }),
    })?;
    assert!(call_raw.len() < pvault_mcp::MAX_MCP_RESPONSE_BYTES);
    let call_rpc: Value = serde_json::from_str(&call_raw)?;
    let payload: Value = call_rpc["result"]
        .get("structuredContent")
        .cloned()
        .unwrap_or_else(|| {
            serde_json::from_str(
                call_rpc["result"]["content"][0]["text"]
                    .as_str()
                    .expect("content text"),
            )
            .expect("parse text")
        });
    let handle = payload["report_handle"]
        .as_str()
        .expect("mixed DNA audit registers report_handle");

    let sum_uri = format!("pvault://audit/@{handle}/dna?format=json&section=dna&chain_id=2");
    let sum_raw = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(706),
        method: "resources/read".to_owned(),
        params: json!({ "uri": sum_uri }),
    })?;
    assert!(sum_raw.len() < pvault_mcp::MAX_MCP_RESPONSE_BYTES);
    let sum_rpc: Value = serde_json::from_str(&sum_raw)?;
    let sum_text = sum_rpc["result"]["contents"][0]["text"]
        .as_str()
        .expect("summary text");
    let sum_json: Value = serde_json::from_str(sum_text)?;
    assert_eq!(sum_json["section"], json!("dna"));
    let uris = sum_json["drilldown_uris"]
        .as_array()
        .expect("spilled summary must include drilldown_uris");
    let seq_uri = uris[0].as_str().expect("seq drilldown uri");
    assert!(
        seq_uri.contains("chain_id=2"),
        "DNA summary drilldown_uris must target chain_id=2, got: {uris:?}"
    );
    assert!(
        !seq_uri.contains("chain_id=1"),
        "Must not hardcode chain_id=1 URI when chain_id=2 was requested: {uris:?}"
    );

    // Following the emitted drilldown URI must succeed!
    let drill_raw = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(707),
        method: "resources/read".to_owned(),
        params: json!({ "uri": seq_uri }),
    })?;
    let drill_rpc: Value = serde_json::from_str(&drill_raw)?;
    assert!(
        drill_rpc.get("error").is_none(),
        "Following emitted drilldown URI {seq_uri} failed: {drill_rpc}"
    );

    if let Some(rp) = payload["report_path"].as_str() {
        let _ = std::fs::remove_file(rp);
    }
    Ok(())
}
