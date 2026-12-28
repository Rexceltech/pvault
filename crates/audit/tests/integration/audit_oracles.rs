//! Relocated `audit_construct` oracle tests covering clone-cluster Neff abstention
//! (`EPI-1`/`AUD-1`).

use pvault_audit::{ConstructAuditQuery, VaultAuditExt};
use pvault_core::types::TopologyMode;
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

#[test]
fn test_epi1_aud1_clone_cluster_neff_via_audit_construct() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("clone_audit.pvault");
    let mut stockholm = String::from("# STOCKHOLM 1.0\n#=GF ID CloneFam\n#=GF AC PF99999.1\n");
    let wt_seq_str = "MKVLWALLVTFLAGCQAKVE";
    for idx in 0..200 {
        use std::fmt::Write as _;
        let _ = writeln!(stockholm, "CLONE_{idx:04}/1-20 {wt_seq_str}");
    }
    stockholm.push_str("//\n");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&path).unwrap();

    let storage = LocalMmapStorage::open(&path).unwrap();
    let reader = VaultReader::open(storage).unwrap();
    let service = VaultService::new(Arc::new(reader));
    let fasta = format!(">test_chain\n{wt_seq_str}\n");
    let query = ConstructAuditQuery::new(&fasta);
    let report = service.audit_construct(&query).unwrap();
    assert_eq!(report.chains.len(), 1);
    let eff_neff = report.chains[0]
        .msa_neff
        .or(report.chains[0].cluster_neff)
        .unwrap_or(0.0);
    assert!(
        eff_neff < 2.0,
        "ConstructAuditReport chain neff on 200 identical clones must be < 2.0, got {eff_neff:?}"
    );
}
