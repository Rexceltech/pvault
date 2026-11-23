use super::fixtures::{build_polymorphic_audit_test_service, cspan};
use crate::{ConstructAuditQuery, VaultAuditExt as _};
use pvault_core::biophysics::{ConstructDiagnosticCategory, ConstructDiagnosticSeverity};
use pvault_core::epistasis::{BatchRankingMode, MutationalEffectClass};
use pvault_core::types::{ClusterId, TopologyMode};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

#[test]
fn test_wave3a_orphan_graceful_degradation_preserves_1d_audit_and_vault_aware_hints() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    // De novo / orphan protein sharing no Syncmer hits with the polymorphic fixture
    let orphan_seq = "MQWERTYIPASDFGHKLCVNMQWERTYIPASDFGHKLCVNMQWERTYIPASDFGHKLCVNM";
    let batch = vec![
        format!("orphan_wt:{orphan_seq}"),
        "orphan_m1:MAWERTYIPASDFGHKLCVNMQWERTYIPASDFGHKLCVNMQWERTYIPASDFGHKLCVNM".to_string(),
    ];

    // 1. On `uniref30_2601`, orphan audit + batch + DMS MUST succeed gracefully (preserving 1D audit),
    //    emit BATCH_RANKING_SKIPPED & DMS_SKIPPED, and NEVER suggest retrying `uniref30_2601`!
    let mut q_uniref = ConstructAuditQuery::new(orphan_seq).with_vault_name("uniref30_2601");
    q_uniref.batch_construct_seqs = Some(&batch);
    q_uniref.dms_span = Some(cspan(1, 10));
    let rep_u = svc
        .audit_construct(&q_uniref)
        .expect("orphan construct with batch+DMS must degrade gracefully instead of bailing");
    assert_eq!(rep_u.chains.len(), 1);
    assert_eq!(rep_u.chains[0].seq_len, orphan_seq.len());
    assert!(rep_u.batch_leaderboard.is_none());
    assert!(rep_u.dms_window.is_none());

    let batch_skip = rep_u
        .diagnostics
        .iter()
        .find(|d| d.code.as_str() == "BATCH_RANKING_SKIPPED")
        .expect("must emit BATCH_RANKING_SKIPPED");
    assert_eq!(batch_skip.severity, ConstructDiagnosticSeverity::Skipped);
    assert_eq!(
        batch_skip.category,
        ConstructDiagnosticCategory::EvolutionaryEpistasis
    );
    let rem_u = batch_skip.remediation.as_deref().unwrap_or("");
    assert!(
        !rem_u.contains("retry against a deeper vault"),
        "uniref30_2601 must never tell user to retry against uniref30_2601: {rem_u}"
    );
    assert!(
        rem_u.contains("No deeper homologs exist in 'uniref30_2601'"),
        "expected explicit uniref30_2601 explanation, got: {rem_u}"
    );

    let dms_skip = rep_u
        .diagnostics
        .iter()
        .find(|d| d.code.as_str() == "DMS_SKIPPED")
        .expect("must emit DMS_SKIPPED");
    assert_eq!(dms_skip.severity, ConstructDiagnosticSeverity::Skipped);
    assert_eq!(dms_skip.span, Some(cspan(1, 10)));
    assert!(rep_u.skipped_count >= 2);

    // 2. On `sprot2503`, remediation SHOULD recommend retrying against `uniref30_2601`.
    let mut q_sprot = ConstructAuditQuery::new(orphan_seq).with_vault_name("sprot2503");
    q_sprot.dms_span = Some(cspan(1, 10));
    let rep_s = svc
        .audit_construct(&q_sprot)
        .expect("sprot2503 orphan DMS degrades gracefully");
    let sprot_rem = rep_s
        .diagnostics
        .iter()
        .find(|d| d.code.as_str() == "DMS_SKIPPED")
        .and_then(|d| d.remediation.as_deref())
        .unwrap_or("");
    assert!(
        sprot_rem.contains("uniref30_2601"),
        "sprot2503 orphan DMS_SKIPPED should recommend uniref30_2601, got: {sprot_rem}"
    );

    // 3. Explicit input-validation errors STILL fail closed with `Err` even on orphan sequences!
    let mut q_bad_span = ConstructAuditQuery::new(orphan_seq).with_vault_name("uniref30_2601");
    q_bad_span.dms_span = Some(cspan(50, 90)); // end 90 > orphan_seq.len() (61)
    assert!(
        svc.audit_construct(&q_bad_span).is_err(),
        "out-of-bounds dms_span must still hard-fail even on orphan construct"
    );

    let empty_batch: Vec<String> = Vec::new();
    let mut q_empty_batch = ConstructAuditQuery::new(orphan_seq);
    q_empty_batch.batch_construct_seqs = Some(&empty_batch);
    assert!(svc.audit_construct(&q_empty_batch).is_err());

    let two_chains = format!(">c1\n{orphan_seq}\n>c2\n{orphan_seq}");
    let mut q_multi = ConstructAuditQuery::new(&two_chains);
    q_multi.dms_span = Some(cspan(1, 5));
    assert!(svc.audit_construct(&q_multi).is_err());
}

#[test]
fn test_wave3a_unnamed_uniref_vault_suppresses_uniref_retry_hint() {
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID UniRefSingleA\n",
        "#=GF AC UniRef30_Q99999\n",
        "UniRef100_Q99999 MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID UniRefSingleB\n",
        "#=GF AC UniRef30_Q99998\n",
        "UniRef100_Q99998 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n",
        "//\n",
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse sto");
    let tmp = tempfile::tempdir().expect("tmp");
    let vpath = tmp.path().join("custom_unnamed.pvault");
    writer.finish(&vpath).expect("finish");
    let reader = VaultReader::open(LocalMmapStorage::open(&vpath).expect("open")).expect("reader");
    let svc = VaultService::new(Arc::new(reader));

    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let mut q = ConstructAuditQuery::new(seq);
    q.dms_span = Some(cspan(1, 8));
    // Notice `q.vault_name` is `None`, but the vault has leading `UniRef*` accessions!
    let rep = svc.audit_construct(&q).expect("singleton graceful skip");
    let dms_skip = rep
        .diagnostics
        .iter()
        .find(|d| d.code.as_str() == "DMS_SKIPPED")
        .expect("DMS_SKIPPED");
    let rem = dms_skip.remediation.as_deref().unwrap_or("");
    assert!(
        !rem.contains("uniref30_2601"),
        "Unnamed UniRef vault must not suggest retrying uniref30_2601: {rem}"
    );
}

#[test]
fn test_wave3a_audit_construct_two_mode_batch_and_1based_top_defect_parity() {
    let (_tmp, svc, wt_seqs) = build_polymorphic_audit_test_service();
    let wt_seq = &wt_seqs[0];
    let mut mut_bytes = wt_seq.as_bytes().to_vec();
    // Mutate 1-based position 12 (0-based 11)
    mut_bytes[11] = if mut_bytes[11] == b'W' { b'A' } else { b'W' };
    let mut_seq = String::from_utf8(mut_bytes).expect("utf8");
    let outlier = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTL";
    let batch = vec![
        format!("wt:{wt_seq}"),
        format!("m12:{mut_seq}"),
        format!("gfp_out:{outlier}"),
    ];

    let mut q = ConstructAuditQuery::new(wt_seq).with_vault_name("sprot2503");
    q.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(ClusterId::ZERO));
    q.batch_construct_seqs = Some(&batch);
    let rep = svc.audit_construct(&q).expect("audit mode 1");
    let lb = rep.batch_leaderboard.as_ref().expect("leaderboard");
    assert_eq!(lb.len(), 3);
    assert_eq!(lb[0].ranking_mode, BatchRankingMode::ParentAnchored);
    assert_eq!(lb[0].construct_label, "wt");
    assert_eq!(
        lb[0].effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
    assert_eq!(lb[2].construct_label, "gfp_out");
    assert!(lb[2].is_unaligned_outlier);
    assert_eq!(lb[2].effect_class, None);
    assert_eq!(lb[2].top_defect, "UNALIGNED_OUTLIER");

    let m12_row = lb.iter().find(|e| e.construct_label == "m12").expect("m12");
    assert!(
        m12_row.top_defect.contains("12"),
        "Expected 1-based construct position 12 in top_defect, got {}",
        m12_row.top_defect
    );
}
