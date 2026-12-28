//! Workspace Local File & Staged `@s_<16-hex>[#<chain>]` 3D Structure MCP Integration Tests
//! (`pvault_mcp::tests::staged_and_workspace_3d`).

use super::common::{build_sample_stockholm, unwrap_rpc_tool_payload};
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::pdb_ingest::parse_inline_structure_chains;
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};
use pvault_core::types::{CanonicalSpan0, Residue, StructureSource, TaxId, TopologyMode};
use pvault_mcp::protocol::McpTransportKind;
use pvault_mcp::{JsonRpcRequest, MAX_MCP_RESPONSE_BYTES, McpServer};
use pvault_query::service::{
    CANONICAL_VEP_MODEL_FILENAME, MappedPvvepModel, StagedStructureBundle, StagedStructureResolver,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use serde_json::json;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

const DENOVO_A: &str = "MDAQELAKRVKDLLEKAEQLGVKVEVDGEKVKVTFDPKTAEELAKKVKEILKKLGVEVKA";
const DENOVO_B: &str = "GSVLKKLDEAAKTVAEELKKAGVEVKVDGKTVTFNPKTAEELAKKVKE";

fn three_letter(r: Residue) -> &'static str {
    match r.to_ascii_upper() {
        b'A' => "ALA",
        b'C' => "CYS",
        b'D' => "ASP",
        b'E' => "GLU",
        b'F' => "PHE",
        b'G' => "GLY",
        b'H' => "HIS",
        b'I' => "ILE",
        b'K' => "LYS",
        b'L' => "LEU",
        b'M' => "MET",
        b'N' => "ASN",
        b'P' => "PRO",
        b'Q' => "GLN",
        b'R' => "ARG",
        b'S' => "SER",
        b'T' => "THR",
        b'V' => "VAL",
        b'W' => "TRP",
        b'Y' => "TYR",
        _ => "UNK",
    }
}

fn build_pdb(chains: &[(char, &str)]) -> String {
    let mut out = String::from("TITLE     ALPHAFOLD WORKSPACE DESIGN\n");
    let mut serial = 1usize;
    for (cid, seq) in chains {
        let res: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
        let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); res.len()];
        let atoms = synthesize_ideal_backbone(&res, &angles);
        for (idx, (r, bb)) in res.iter().zip(atoms.iter()).enumerate() {
            let rn = three_letter(*r);
            let rs = idx + 1;
            for (aname, elem, xyz) in [
                (" N  ", "N", bb.n),
                (" CA ", "C", bb.ca),
                (" C  ", "C", bb.c),
                (" O  ", "O", bb.o),
            ] {
                let _ = writeln!(
                    out,
                    "ATOM  {serial:5} {aname} {rn} {cid}{rs:4}    {:8.3}{:8.3}{:8.3}  1.00 91.00           {elem}",
                    xyz[0], xyz[1], xyz[2]
                );
                serial += 1;
            }
        }
        out.push_str("TER\n");
    }
    out.push_str("END\n");
    out
}

struct MapResolver(HashMap<String, Arc<StagedStructureBundle>>);

impl StagedStructureResolver for MapResolver {
    fn resolve_staged_structure(&self, handle: &str) -> anyhow::Result<Arc<StagedStructureBundle>> {
        self.0
            .get(handle)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("Unknown staged structure handle '{handle}'"))
    }
}

fn build_mcp_fixture(
    dir: &std::path::Path,
    transport: McpTransportKind,
) -> McpServer<LocalMmapStorage> {
    let sto = build_sample_stockholm();
    let vault_path = dir.join("sample.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse sto");
    writer.finish(&vault_path).expect("finish vault");
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open")).expect("vr");

    let p3d_path = dir.join("sample.p3d");
    let res_a: Vec<Residue> = DENOVO_A.bytes().filter_map(Residue::from_ascii).collect();
    let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); res_a.len()];
    let atoms = synthesize_ideal_backbone(&res_a, &angles);
    let states_3di = extract_3di_sequence(&atoms);
    let mut frame = AnchoredTorsionFrame::from_cartesian(&res_a, &atoms, None).expect("frame");
    frame.quality_q = vec![92u8; res_a.len()];
    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer
        .add_chain(P3dChainInput {
            accession: "1DNV_A".to_owned(),
            secondary_accession: None,
            description: "Synthetic helical fold".to_owned(),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, u16::try_from(res_a.len()).unwrap()).unwrap(),
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 92,
            col1_worst_quality_q: 92,
            residues: res_a,
            states_3di,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add p3d chain");
    p3d_writer.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(StructureVaultReader::open_path(&p3d_path).expect("open p3d"));

    let models_dir = dir.join("models");
    std::fs::create_dir_all(&models_dir).expect("mkdir models");
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec::default());
    let vep_path = models_dir.join(CANONICAL_VEP_MODEL_FILENAME);
    std::fs::write(&vep_path, buf.as_bytes()).expect("write pvvep");
    let vep = Arc::new(MappedPvvepModel::open(&vep_path).expect("open pvvep"));

    let srv = McpServer::new(reader)
        .with_structure_vault(p3d)
        .with_vep_model(vep);
    match transport {
        McpTransportKind::LocalStdio => srv,
        McpTransportKind::RemoteHttp => srv.with_artifact_sink(Arc::new(|_bytes| {
            Some(pvault_mcp::SunkArtifactReceipt::from_url(
                "/result/download/test",
            ))
        })),
    }
}

fn call_mcp_json(
    srv: &mut McpServer<LocalMmapStorage>,
    id: i64,
    tool_name: &str,
    arguments: &serde_json::Value,
) -> String {
    srv.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(id),
        method: "tools/call".to_owned(),
        params: json!({
            "name": tool_name,
            "arguments": arguments,
        }),
    })
    .expect("mcp jsonrpc response")
}

#[test]
fn stdio_mcp_reads_workspace_pdb_and_chain_suffix_for_3di_and_audit() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pdb = build_pdb(&[('A', DENOVO_A), ('B', DENOVO_B)]);
    let pdb_path = tmp.path().join("workspace_dimer.pdb");
    std::fs::write(&pdb_path, &pdb).expect("write pdb");

    let mut srv = build_mcp_fixture(tmp.path(), McpTransportKind::LocalStdio);

    // 1. pvault_search_homologs(mode="structural_3di") with local file path + #A chain suffix
    let search_resp = call_mcp_json(
        &mut srv,
        1,
        "pvault_search_homologs",
        &json!({
            "mode": "structural_3di",
            "query": format!("{}#A", pdb_path.display()),
            "limit": 5
        }),
    );
    assert!(search_resp.len() < MAX_MCP_RESPONSE_BYTES);
    let search_payload = unwrap_rpc_tool_payload(&search_resp).expect("unwrap search");
    assert!(
        search_payload["returned_count"].as_u64().unwrap_or(0) >= 1,
        "expected 3Di match on workspace PDB: {search_payload}"
    );

    // 2. pvault_evaluate_construct(parent="<file.pdb>#B") reads chain B and runs 3D audit
    let eval_resp = call_mcp_json(
        &mut srv,
        2,
        "pvault_evaluate_construct",
        &json!({
            "parent": format!("{}#B", pdb_path.display()),
            "include_epistasis": true
        }),
    );
    assert!(eval_resp.len() < MAX_MCP_RESPONSE_BYTES);
    let eval_payload = unwrap_rpc_tool_payload(&eval_resp).expect("unwrap eval");
    assert_eq!(eval_payload["chains"].as_array().map(Vec::len), Some(1));
    assert_eq!(
        eval_payload["chains"][0]["seq_len"].as_u64(),
        Some(DENOVO_B.len() as u64)
    );

    // 3. Missing local file fails closed with actionable hint
    let missing_resp: serde_json::Value = serde_json::from_str(&call_mcp_json(
        &mut srv,
        3,
        "pvault_evaluate_construct",
        &json!({
            "parent": "/nonexistent/missing_backbone.pdb"
        }),
    ))
    .expect("json");
    assert!(
        missing_resp["error"].is_object() || missing_resp["result"]["isError"] == true,
        "missing local file must fail closed: {missing_resp}"
    );
}

#[test]
fn remote_http_mcp_rejects_local_paths_and_resolves_staged_handles_and_inline_pdb() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pdb = build_pdb(&[('A', DENOVO_A), ('B', DENOVO_B)]);
    let parsed = parse_inline_structure_chains(&pdb, Some("dimer.pdb")).expect("parse");
    let bundle = Arc::new(StagedStructureBundle::from_parsed_inline(&parsed));
    let mut map = HashMap::new();
    map.insert("@s_0123456789abcdef".to_owned(), bundle);
    let resolver: Arc<dyn StagedStructureResolver> = Arc::new(MapResolver(map));

    let mut srv = build_mcp_fixture(tmp.path(), McpTransportKind::RemoteHttp)
        .with_staged_structure_resolver(resolver);

    // 1. RemoteHttp rejects local file paths pre-dispatch with /api/v1/structures/stage hint
    for (tool, arg_key, extra) in [
        (
            "pvault_search_homologs",
            "query",
            Some(("mode", "structural_3di")),
        ),
        ("pvault_evaluate_construct", "parent", None),
    ] {
        let mut args = serde_json::Map::new();
        args.insert(arg_key.to_owned(), json!("./local_design.pdb"));
        if let Some((k, v)) = extra {
            args.insert(k.to_owned(), json!(v));
        }
        let raw = call_mcp_json(&mut srv, 10, tool, &serde_json::Value::Object(args));
        assert!(
            raw.contains("/api/v1/structures/stage"),
            "{tool} on RemoteHttp must reject local paths with staging hint, got: {raw}"
        );
    }

    // 2. RemoteHttp resolves @s_<16-hex>#A on pvault_search_homologs
    let s_resp = call_mcp_json(
        &mut srv,
        11,
        "pvault_search_homologs",
        &json!({
            "mode": "structural_3di",
            "query": "@s_0123456789abcdef#A",
            "limit": 5
        }),
    );
    assert!(s_resp.len() < MAX_MCP_RESPONSE_BYTES);
    let s_payload = unwrap_rpc_tool_payload(&s_resp).expect("unwrap");
    assert!(
        s_payload["returned_count"].as_u64().unwrap_or(0) >= 1,
        "expected 3Di match via staged handle: {s_payload}"
    );

    // 3. RemoteHttp resolves @s_<16-hex>#B on pvault_evaluate_construct
    let e_resp = call_mcp_json(
        &mut srv,
        12,
        "pvault_evaluate_construct",
        &json!({
            "parent": "@s_0123456789abcdef#B"
        }),
    );
    assert!(e_resp.len() < MAX_MCP_RESPONSE_BYTES);
    let e_payload = unwrap_rpc_tool_payload(&e_resp).expect("unwrap");
    assert_eq!(
        e_payload["chains"][0]["seq_len"].as_u64(),
        Some(DENOVO_B.len() as u64)
    );

    // 4. Inline PDB text also works on RemoteHttp
    let i_resp = call_mcp_json(
        &mut srv,
        13,
        "pvault_evaluate_construct",
        &json!({
            "parent": build_pdb(&[('A', DENOVO_A)])
        }),
    );
    assert!(i_resp.len() < MAX_MCP_RESPONSE_BYTES);
    let i_payload = unwrap_rpc_tool_payload(&i_resp).expect("unwrap");
    assert_eq!(
        i_payload["chains"][0]["seq_len"].as_u64(),
        Some(DENOVO_A.len() as u64)
    );
}
