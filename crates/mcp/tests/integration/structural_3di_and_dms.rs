use super::common::build_wave4_mcp_server;
use pvault_core::types::TopologyMode;
use pvault_mcp::{JsonRpcRequest, MAX_MCP_RESPONSE_BYTES, McpServer};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use serde_json::{Value, json};
use std::io::Cursor;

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

    // `pvault_lookup_accession` orthogonal `include`: `["biophysics"]` omits `matched_motifs`,
    // `["motifs"]` emits compact motifs without `biophysics`, and `["biophysics", "motifs"]` emits both
    // with `"span": {"start", "end"}` (`0` legacy start_pos/end_pos; `INV-LOOKUP-FASTPATH-1`).
    let lookup_bio_only = server.call_tool(
        "pvault_lookup_accession",
        &json!({
            "query": "HOM_00",
            "include": ["biophysics"]
        }),
    )?;
    assert!(lookup_bio_only["matches"][0].get("biophysics").is_some());
    assert!(
        lookup_bio_only["matches"][0]
            .get("matched_motifs")
            .is_none()
    );

    let lookup_motifs_only = server.call_tool(
        "pvault_lookup_accession",
        &json!({
            "query": "HOM_00",
            "include": ["motifs"]
        }),
    )?;
    assert!(lookup_motifs_only["matches"][0].get("biophysics").is_none());
    assert!(
        !lookup_motifs_only["matches"][0]["matched_motifs"]
            .as_array()
            .expect("HOM_00 motifs standalone")
            .is_empty()
    );

    let lookup_hom0 = server.call_tool(
        "pvault_lookup_accession",
        &json!({
            "query": "HOM_00",
            "include": ["biophysics", "motifs"]
        }),
    )?;
    let rec0 = &lookup_hom0["matches"][0];
    assert!(rec0.get("biophysics").is_some());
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
        "pvault_query",
        &json!({ "query": format!("FROM pfam_a WHERE @{handle_id}") }),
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
        "pvault_query",
        &json!({ "query": format!("FROM pfam_a WHERE @{pfam_handle}") }),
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
        "pvault_query",
        &json!({ "query": "FROM default WHERE tax_id = 9606" }),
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
    assert!(chain0.get("cofactor_hints").is_none());
    assert!(sc.get("cofactor_summary").is_none());
    let cofactors = chain0["cofactors"].as_array().unwrap();
    assert!(
        cofactors
            .iter()
            .any(|v| v["label"].as_str() == Some("EC 2.7.11.1"))
    );
    assert!(
        cofactors
            .iter()
            .any(|v| v["label"].as_str() == Some("Mg2+"))
    );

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
