//! Relocated `audit_construct` oracle tests covering clone-cluster Neff abstention
//! (`EPI-1`/`AUD-1`) and full-length vs `DomainSlice` backup ortholog gating.

use pvault_audit::{ConstructAuditQuery, VaultAuditExt};
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{ClusterId, SequenceTermini, TopologyMode, VaultEntityKind};
use pvault_ingest::a3m_ingest::build_cluster_from_a3m_bytes;
use pvault_query::colabfold::ParalogPairingStrategy;
use pvault_query::reader::{ClusterSelector, VaultReader};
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
    assert!(
        report.chains[0].neff.unwrap_or(0.0) < 2.0,
        "ConstructAuditReport chain neff on 200 identical clones must be < 2.0, got {:?}",
        report.chains[0].neff
    );
}

#[test]
fn test_backup_ortholog_integrity_excludes_domain_slices_and_fragments() {
    let tmp = tempfile::tempdir().unwrap();
    let core_seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let mut core_m1 = core_seq.as_bytes().to_vec();
    core_m1[0] = b'V';
    let core_m1_str = std::str::from_utf8(&core_m1).unwrap();
    let a3m = format!(
        ">P70000_CENT Centroid without overhang TaxID=9606\n{core_seq}\n\
         >P70001_INTACT Intact full-length ortholog TaxID=10090\nmggs{core_m1_str}\n\
         >P70002_FRAG Truncated ortholog (Fragment) TaxID=7955\nmggs{core_m1_str}kdel\n\
         >P70003_CTAIL ER-retained ortholog TaxID=83333\n{core_m1_str}kdel\n"
    );
    let mut cl = build_cluster_from_a3m_bytes(a3m.as_bytes(), "PF88888.1")
        .unwrap()
        .unwrap();
    cl.members[0].termini = SequenceTermini::BOTH_INTACT;
    cl.members[1].termini = SequenceTermini::BOTH_INTACT;
    cl.members[2].termini = SequenceTermini::NONE;
    cl.members[3].termini = SequenceTermini::BOTH_INTACT;

    let full_path = tmp.path().join("overhang_full.pvault");
    let mut w_full = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    w_full.add_cluster(cl.clone()).unwrap();
    w_full.finish(&full_path).unwrap();

    let slice_path = tmp.path().join("overhang_slice.pvault");
    let mut w_slice =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    w_slice.add_cluster(cl).unwrap();
    w_slice.finish(&slice_path).unwrap();

    let full_svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&full_path).unwrap()).unwrap(),
    ));
    let slice_svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&slice_path).unwrap()).unwrap(),
    ));

    let cys_query = "CCDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVCC";
    let audit_slice = slice_svc
        .audit_construct(&ConstructAuditQuery {
            fasta_or_seq: cys_query,
            vault_name: Some("slice"),
            cluster_selector: Some(ClusterSelector::ById(ClusterId::ZERO)),
            parent: None,
            candidate_seqs: None,
            intent: ConstructCompartmentIntent::Cytosolic,
            host: pvault_core::biophysics::ExpressionHost::Auto,
            pairing_strategy: ParalogPairingStrategy::BestIdentity,
            pass_mode: HomologSearchPassMode::TwoPassAdaptive,
            max_active_cols: 16,
            top_k: 8,
            dms_top_k: None,
            include_epistasis: false,
            include_rescue: false,
            detail: pvault_audit::AuditDetailLevel::Standard,
            include_curves: false,
            batch_construct_seqs: None,
            mutations: None,
            dms_span: None,
            dna_input_mode: pvault_core::dna::DnaInputMode::Off,
            emit_dna: pvault_audit::DnaEmitMode::Off,
            avoid_enzymes: None,
        })
        .unwrap();
    assert!(
        audit_slice.chains[0].backup_orthologs.is_empty(),
        "DomainSlice vaults must never emit truncated slices as expressible backup_orthologs"
    );

    let audit_full = full_svc
        .audit_construct(&ConstructAuditQuery {
            fasta_or_seq: cys_query,
            vault_name: Some("full"),
            cluster_selector: Some(ClusterSelector::ById(ClusterId::ZERO)),
            parent: None,
            candidate_seqs: None,
            intent: ConstructCompartmentIntent::Cytosolic,
            host: pvault_core::biophysics::ExpressionHost::Auto,
            pairing_strategy: ParalogPairingStrategy::BestIdentity,
            pass_mode: HomologSearchPassMode::TwoPassAdaptive,
            max_active_cols: 16,
            top_k: 8,
            dms_top_k: None,
            include_epistasis: false,
            include_rescue: false,
            detail: pvault_audit::AuditDetailLevel::Standard,
            include_curves: false,
            batch_construct_seqs: None,
            mutations: None,
            dms_span: None,
            dna_input_mode: pvault_core::dna::DnaInputMode::Off,
            emit_dna: pvault_audit::DnaEmitMode::Off,
            avoid_enzymes: None,
        })
        .unwrap();
    assert!(!audit_full.chains[0].backup_orthologs.is_empty());
    for orth in &audit_full.chains[0].backup_orthologs {
        assert_ne!(
            orth.accession, "P70002_FRAG",
            "non-intact fragment must never be suggested as a backup ortholog"
        );
    }
}
