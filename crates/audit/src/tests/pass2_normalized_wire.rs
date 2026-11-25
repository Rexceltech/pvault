//! Pass 2 Fact-Normalized Canonical 4-Surface DTO (`audit-pass2-normalized-wire`) unit tests.

use super::super::dto::{AuditDetailLevel, ConstructAuditQuery};
use super::super::{AuditDiagnosticCode, ConstructAuditReportDto, VaultAuditExt};
use pvault_core::types::TopologyMode;
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

const T4L_SEQ: &str = concat!(
    "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITK",
    "DEAEKLFNQDVDAAVRGILRNAKLKPVYDSLDAVRRAALINMVFQMGETGVAGFTNSLRM",
    "LQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDAYKNL"
);

fn build_t4l_service(dir: &std::path::Path) -> VaultService<LocalMmapStorage> {
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID T4L_Fam\nP00720 {T4L_SEQ}\n//\n");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join("pass2_t4l.pvault");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    VaultService::new(reader)
}

fn assert_count_conservation(report: &ConstructAuditReportDto) {
    assert_eq!(
        report.error_count + report.warning_count + report.info_count,
        report.issues.len(),
        "severity counts must equal issues.len()"
    );
    assert_eq!(
        report.checks.pass_count(),
        report.pass_count,
        "checks.pass_count() must equal pass_count"
    );
    assert_eq!(
        report.checks.skipped.len(),
        report.skipped_count,
        "checks.skipped.len() must equal skipped_count"
    );
}

#[test]
fn pass2_count_conservation_and_checks_vs_issues_split() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_t4l_service(tmp.path());
    let fasta = format!(">t4l_wt\n{T4L_SEQ}");
    let report = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit");

    assert_count_conservation(&report);
    assert!(report.pass_count > 0, "expected at least one passing check");
    assert!(
        !report
            .checks
            .chain_passed_has(1, AuditDiagnosticCode::UltraconservedViolation)
    );
}

#[test]
fn pass2_homomer_stub_compression_and_resolve_chain_one_hop() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_t4l_service(tmp.path());
    let fasta = format!(">chainA\n{T4L_SEQ}\n>chainB\n{T4L_SEQ}\n");
    let report = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("homodimer audit");

    assert_count_conservation(&report);
    assert_eq!(report.chains.len(), 2);

    let canonical = &report.chains[0];
    let stub = &report.chains[1];
    assert_eq!(canonical.chain_id, 1);
    assert_eq!(canonical.identical_to_chain_id, None);
    assert!(canonical.buffer_audit.is_some());
    assert!(canonical.cleavage_profile.is_some());
    assert!(canonical.gravy.is_some());

    assert_eq!(stub.chain_id, 2);
    assert_eq!(stub.identical_to_chain_id, Some(1));
    assert!(
        stub.buffer_audit.is_none(),
        "homomer stub must omit buffer_audit"
    );
    assert!(
        stub.cleavage_profile.is_none(),
        "homomer stub must omit cleavage_profile"
    );
    assert!(
        stub.soluble_core_crop.is_none(),
        "homomer stub must omit soluble_core_crop"
    );
    assert!(
        stub.gravy.is_none(),
        "homomer stub must omit duplicated gravy"
    );
    assert!(
        stub.neff.is_none(),
        "homomer stub must omit duplicated neff"
    );

    let resolved = report.resolve_chain(2).expect("resolve_chain(2)");
    assert_eq!(resolved.chain_id, 1);
    assert!(resolved.buffer_audit.is_some());
}

#[test]
fn pass2_detail_and_include_curves_projection_matrix() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_t4l_service(tmp.path());
    let fasta = format!(">t4l_wt\n{T4L_SEQ}");

    let mut q_summary = ConstructAuditQuery::new(&fasta);
    q_summary.detail = AuditDetailLevel::Summary;
    q_summary.include_curves = false;
    let rep_summary = svc.audit_construct(&q_summary).expect("summary audit");
    assert_count_conservation(&rep_summary);
    assert!(rep_summary.chains[0].buffer_audit.is_none());
    assert!(rep_summary.chains[0].cleavage_profile.is_none());
    assert!(rep_summary.chains[0].soluble_core_crop.is_none());
    assert!(rep_summary.chains[0].recommended_variants.is_empty());

    let mut q_std_no_curves = ConstructAuditQuery::new(&fasta);
    q_std_no_curves.detail = AuditDetailLevel::Standard;
    q_std_no_curves.include_curves = false;
    let rep_std = svc.audit_construct(&q_std_no_curves).expect("std audit");
    assert_count_conservation(&rep_std);
    let std_buf = rep_std.chains[0]
        .buffer_audit
        .as_ref()
        .expect("std buffer_audit");
    assert!(
        std_buf.charge_curve_ph55_95.is_none(),
        "include_curves=false must omit 17-point charge curve"
    );
    let std_cp = rep_std.chains[0]
        .cleavage_profile
        .as_ref()
        .expect("std keeps cleavage_profile for expressed MW/A280");
    assert!(
        std_cp.mature_n_degron.is_none() || std_cp.n_degron_summary.is_some(),
        "stable N-degron should be compacted on Standard detail"
    );

    let mut q_std_curves = ConstructAuditQuery::new(&fasta);
    q_std_curves.detail = AuditDetailLevel::Standard;
    q_std_curves.include_curves = true;
    let rep_curves = svc
        .audit_construct(&q_std_curves)
        .expect("std+curves audit");
    let curve = rep_curves.chains[0]
        .buffer_audit
        .as_ref()
        .and_then(|b| b.charge_curve_ph55_95)
        .expect("include_curves=true must populate 17-point charge curve");
    assert!(curve.iter().all(|v| v.is_finite()));

    let mut q_full = ConstructAuditQuery::new(&fasta);
    q_full.detail = AuditDetailLevel::Full;
    q_full.include_curves = true;
    let rep_full = svc.audit_construct(&q_full).expect("full audit");
    assert_count_conservation(&rep_full);
    assert!(
        rep_full.chains[0]
            .buffer_audit
            .as_ref()
            .and_then(|b| b.charge_curve_ph55_95)
            .is_some()
    );
}
