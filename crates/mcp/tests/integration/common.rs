use pvault_core::types::TopologyMode;
use pvault_mcp::McpServer;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use serde_json::Value;
use std::fmt::Write as _;
use std::io::Cursor;

pub(super) fn build_sample_stockholm() -> String {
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

pub(super) fn build_wave4_mcp_server(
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
            let mix = ((row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (pos as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            .rotate_left(17);
            let idx = usize::try_from(mix % (alphabet.len() as u64)).unwrap_or(0);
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

pub(super) fn unwrap_rpc_tool_payload(rpc_str: &str) -> anyhow::Result<Value> {
    let parsed: Value = serde_json::from_str(rpc_str)?;
    if parsed["result"]["structuredContent"].is_object() {
        return Ok(parsed["result"]["structuredContent"].clone());
    }
    let text = parsed["result"]["content"][0]["text"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("missing content[0].text in MCP response"))?;
    Ok(serde_json::from_str(text)?)
}
