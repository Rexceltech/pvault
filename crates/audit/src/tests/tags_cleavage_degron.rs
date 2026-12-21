//! Domain 2: Tags, Signal Peptides, Cleavage, Pyroglutamate & Expression Host Tests.

use super::super::*;
use super::fixtures::*;
use super::{TestDiagCode, TestDiagnosticItem, flatten_check_emissions};
use crate::chain_eval::holo_propagate::upsert_cofactor_annotation_canonical;
use crate::chain_eval::{
    CladeEvalOutcome, FitnessEvalOutcome, ReferenceAccessionTier, ResolvedSignalPeptide,
    SurfaceCysEval, TradeoffConservationSignal,
};
use crate::diagnostics::{AuditConflictCode, AuditObservationCode, AuditSkippedCode};
use crate::dto::{
    CleavageMatureProfileDto, CofactorAnnotationDto, CofactorProvenance, ConstructAuditQuery,
    ConstructDomainSource,
};
use crate::terminal_arch::{SignalPeptideOrderStatus, TerminalArchitecture};
use crate::{AuditDetailLevel, AuditPolicyContext};
use pvault_core::biophysics::{
    BlockedProteaseSiteDto, CleavageEvalOptions, ConstructCompartmentIntent,
    ConstructDiagnosticCategory, DetectedTerminalTagDto, ExpressionHost, SignalPeptideOverride,
    TagTerminus, TerminalCapEvalRequest, TerminalTagKind,
    evaluate_cleavage_and_mature_profile_with_options, evaluate_isoelectric_buffer_audit,
    evaluate_target_core_boundary_caps, scan_terminal_engineering_cassettes,
};
use pvault_core::epistasis::{
    BatchRankingMode, MutationalEffectClass, parse_labeled_construct_sequence_tolerant,
};
use pvault_core::types::{
    ClusterId, CofactorClass, CofactorCode, ConstructPos1, DatasetProvenance, PolypeptideSlice,
    ProvenancePreset, RawSeqBiophys, Residue, StructureSource, TopologyMode, VaultEntityKind,
};
use pvault_query::reader::{ClusterSelector, VaultReader};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::{CuratedSignalPeptideMode, VaultWriter};
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

// =============================================================================
// Frames & Reviewed Reference Hints
// =============================================================================

fn open_custom_vault(
    path: &std::path::Path,
    mut writer: VaultWriter,
    sto: &str,
    mut on_cluster: impl FnMut(&mut pvault_storage::writer::IngestCluster),
) -> Arc<VaultReader<LocalMmapStorage>> {
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
        on_cluster(&mut c);
        writer.add_cluster(c)
    })
    .expect("parse stockholm");
    writer.finish(path).expect("finish vault");
    Arc::new(VaultReader::open(LocalMmapStorage::open(path).expect("mmap")).expect("open vault"))
}

fn build_unreviewed_primary_vault(dir: &std::path::Path) -> Arc<VaultReader<LocalMmapStorage>> {
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID UniRef30Fam\nUniRef100_UNK {INS_HUMAN_110}\n//\n");
    let w = VaultWriter::new(TopologyMode::Monolithic).with_provenance(
        DatasetProvenance::from_preset(ProvenancePreset::UniRef30, "2026_01"),
    );
    open_custom_vault(&dir.join("uniref30_2601.pvault"), w, &sto, |_| {})
}

fn build_curated_sprot_reference_vault(
    dir: &std::path::Path,
) -> (
    Arc<VaultReader<LocalMmapStorage>>,
    Vec<Residue>,
    Vec<Residue>,
) {
    let centroid_res = parse_res(INS_HUMAN_110);
    let mut member_res = centroid_res.clone();
    member_res[50] = Residue::A;
    let member_str: String = member_res.iter().map(|r| r.to_char()).collect();
    let (mut cent_bio, cent_ovf) = RawSeqBiophys::from_polypeptide_with_sp_override_and_overflow(
        PolypeptideSlice::full_length(&centroid_res),
        SignalPeptideOverride::curated_with_end(true, 24),
    );
    let (mut mem_bio, mem_ovf) = RawSeqBiophys::from_polypeptide_with_sp_override_and_overflow(
        PolypeptideSlice::full_length(&member_res),
        SignalPeptideOverride::curated_with_end(true, 24),
    );
    cent_bio.topology_q = pvault_core::types::pack_topology_q(1, 0, true);
    mem_bio.topology_q = pvault_core::types::pack_topology_q(0, 0, true);
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID SP_INS\n#=GF AC SP00001\n\
         #=GS sp|P01308|INS_HUMAN DE Insulin OS=Homo sapiens [SUBCELL=Secreted]\n\
         #=GS sp|P01309|INS_VAR DE Insulin variant OS=Homo sapiens [SUBCELL=Secreted]\n\
         sp|P01308|INS_HUMAN {INS_HUMAN_110}\nsp|P01309|INS_VAR {member_str}\n//\n"
    );
    let w = VaultWriter::new(TopologyMode::Monolithic)
        .with_provenance(DatasetProvenance::from_preset(
            ProvenancePreset::UniProtSwissProt,
            "2025_03",
        ))
        .with_curated_signal_peptide_mode(CuratedSignalPeptideMode::SwissProtFtSignal);
    let reader = open_custom_vault(&dir.join("sprot2503.pvault"), w, &sto, |c| {
        c.members[0].pre_biophys = Some(cent_bio);
        c.members[0].pre_biophys_overflow = cent_ovf;
        c.members[1].pre_biophys = Some(mem_bio);
        c.members[1].pre_biophys_overflow = mem_ovf;
    });
    assert!(reader.has_curated_signal_peptide());
    (reader, centroid_res, member_res)
}

fn build_companion_pdom_vault(dir: &std::path::Path) -> Arc<VaultReader<LocalMmapStorage>> {
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Insulin\n#=GF AC PF00049.1\nP01308.1/25-108 {}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID IsoformTail\n#=GF AC PF99999.1\nP01308.1/115-140 ACDEFGHIKLMNPQRSTVWYACDEFG\n//\n",
        &INS_HUMAN_110[24..108]
    );
    let w = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::DomainSlice)
        .with_provenance(DatasetProvenance::from_preset(
            ProvenancePreset::PfamA,
            "37.0",
        ));
    let reader = open_custom_vault(&dir.join("pfam_a.pvault"), w, &sto, |_| {});
    assert!(reader.domain_sidecar().is_some());
    reader
}

#[test]
fn test_reviewed_reference_hint_full_length_tagged_and_abstention() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let primary = build_unreviewed_primary_vault(tmp.path());
    let (sprot, centroid_res, member_res) = build_curated_sprot_reference_vault(tmp.path());
    let pfam = build_companion_pdom_vault(tmp.path());

    let standalone = VaultService::new(Arc::clone(&primary)).with_domain_vault(Arc::clone(&pfam));
    assert!(
        crate::AuditSvc(&standalone)
            .lookup_reviewed_reference_hint(&centroid_res, &centroid_res)
            .is_none()
    );

    let bridged = standalone.with_reviewed_reference_vault(sprot);
    let audit = crate::AuditSvc(&bridged);

    // 1. Full-length centroid & non-centroid member (read-only metadata only; zero SP/TM overrides)
    let full = audit
        .lookup_reviewed_reference_hint(&centroid_res, &centroid_res)
        .expect("centroid hint");
    assert_eq!(full.matched_accession, "sp|P01308|INS_HUMAN");
    assert_eq!(full.match_frame, ExactMemberMatchFrame::FullLengthVerbatim);
    assert_eq!(full.cargo_offset0, 0);
    assert!(
        full.compartment_hints
            .iter()
            .any(|h| h.eq_ignore_ascii_case("Secreted"))
    );
    assert_eq!(full.domains.len(), 1, "out-of-bounds isoform span dropped");
    assert_eq!(full.domains[0].span, cspan(25, 108));
    assert_eq!(full.domains[0].source, ConstructDomainSource::PfamPdom);
    assert_eq!(full.domains[0].label, "PF00049");

    let member = audit
        .lookup_reviewed_reference_hint(&member_res, &member_res)
        .expect("member hint");
    assert_eq!(member.matched_accession, "sp|P01309|INS_VAR");

    // 2. N-tagged rebasing, C-tagged isoform bound, and unrelated abstention
    let mut n_tagged = parse_res("MGSSHHHHHHSSG");
    let tag_len = u16::try_from(n_tagged.len()).expect("tag len");
    n_tagged.extend_from_slice(&centroid_res);
    let n_hint = audit
        .lookup_reviewed_reference_hint(&n_tagged, &centroid_res)
        .expect("N-tagged");
    assert_eq!(
        n_hint.match_frame,
        ExactMemberMatchFrame::NTermCassetteShifted
    );
    assert_eq!(n_hint.cargo_offset0, tag_len);
    assert_eq!(n_hint.domains.len(), 1);
    assert_eq!(n_hint.domains[0].span, cspan(25 + tag_len, 108 + tag_len));

    let mut c_tagged = centroid_res.clone();
    c_tagged.extend_from_slice(&parse_res("GSGSGSGSGSGSGSGSGSGSGSGSGSGSGS"));
    let c_hint = audit
        .lookup_reviewed_reference_hint(&c_tagged, &centroid_res)
        .expect("C-tagged");
    assert_eq!(
        c_hint.match_frame,
        ExactMemberMatchFrame::CTermCassetteStripped
    );
    assert_eq!(c_hint.cargo_offset0, 0);
    assert_eq!(
        c_hint.domains.len(),
        1,
        "native 1..=110 bound drops isoform 115..=140"
    );
    assert_eq!(c_hint.domains[0].span.end_1based(), 108);

    let unrelated = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    assert!(
        audit
            .lookup_reviewed_reference_hint(&unrelated, &unrelated)
            .is_none()
    );
    assert!(
        audit
            .lookup_reviewed_reference_hint(&unrelated, &centroid_res)
            .is_none()
    );
}

#[test]
fn test_reviewed_reference_hint_shifted_non_sp_cargo_preserves_exogenous_leader() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let unrelated = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let mut no_sp_bio = RawSeqBiophys::from_polypeptide_with_sp_override(
        PolypeptideSlice::full_length(&unrelated),
        SignalPeptideOverride::curated_flag(false),
    );
    no_sp_bio.topology_q = pvault_core::types::pack_topology_q(0, 0, false);
    let no_sp_sto = "# STOCKHOLM 1.0\n#=GF ID SP_CYTO\nsp|P00918|CAH2_HUMAN ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n//\n";
    let w = VaultWriter::new(TopologyMode::Monolithic)
        .with_provenance(DatasetProvenance::from_preset(
            ProvenancePreset::UniProtSwissProt,
            "2025_03",
        ))
        .with_curated_signal_peptide_mode(CuratedSignalPeptideMode::SwissProtFtSignal);
    let no_sp_reader =
        open_custom_vault(&tmp.path().join("sprot_nosp.pvault"), w, no_sp_sto, |c| {
            c.members[0].pre_biophys = Some(no_sp_bio);
        });
    let bridged = VaultService::new(build_unreviewed_primary_vault(tmp.path()))
        .with_reviewed_reference_vault(no_sp_reader);
    let mut igk_tagged = parse_res("METDTLLLWVLLLWVPGSTGDHHHHHHENLYFQG");
    igk_tagged.extend_from_slice(&unrelated);
    let hint = crate::AuditSvc(&bridged)
        .lookup_reviewed_reference_hint(&igk_tagged, &unrelated)
        .expect("shifted non-SP cargo hint");
    assert_eq!(
        hint.match_frame,
        ExactMemberMatchFrame::NTermCassetteShifted
    );
    assert_eq!(hint.matched_accession, "sp|P00918|CAH2_HUMAN");
}

// =============================================================================
// Pass1 Engine SSOT
// =============================================================================

#[test]
fn pass1_p0_1_blocked_protease_search_cargo_strips_tag_and_marks_p1_prime_scar() {
    let tagged = format!("MGSSHHHHHHENLYFQP{CANONICAL_T4L}");
    let res = parse_res(&tagged);
    let bounds = scan_terminal_engineering_cassettes(&res, None).search_cargo_bounds(&res);
    assert_eq!(
        bounds.n_p1_prime_scar,
        pvault_core::biophysics::NProteaseP1PrimeScar::BlockedPro
    );
    assert_eq!((bounds.start, bounds.end), (16, res.len()));
    assert_eq!(
        (res[bounds.start], res[bounds.start + 1]),
        (Residue::P, Residue::M)
    );

    let native_pm = parse_res(&format!("P{CANONICAL_T4L}"));
    assert_eq!(
        scan_terminal_engineering_cassettes(&native_pm, None)
            .search_cargo_bounds(&native_pm)
            .n_p1_prime_scar,
        pvault_core::biophysics::NProteaseP1PrimeScar::None
    );

    let svc = TestVaultBuilder::new()
        .single_seq_cluster("T4L_Fam", "P00720", CANONICAL_T4L)
        .build();
    let rep = audit_fasta(&svc, &format!(">blocked_t4l\n{tagged}"));
    assert_eq!(rep.chains[0].matched_accession.as_deref(), Some("P00720"));
    assert_has_code(
        &rep.all_diagnostics(),
        AuditConflictCode::BlockedProteaseCleavageSite,
        "blocked TEV",
    );
}

#[test]
fn pass1_p0_5_insulin_secreted_sp_junction_preserves_sp_and_no_27_110_crop() {
    let res = parse_res(INS_HUMAN_110);
    let poly = PolypeptideSlice::full_length(&res);
    let sp = SignalPeptideOverride::curated_with_end(true, 24);
    let clv = evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Secreted,
        CleavageEvalOptions {
            sp_override: sp,
            ..CleavageEvalOptions::default()
        },
    );
    let cap = evaluate_target_core_boundary_caps(
        &TerminalCapEvalRequest::new(poly, &clv).with_sp_override(sp),
    );
    assert!(!cap.hydrophobic_overhang);
    assert_eq!(cap.snapped_span.map(|s| s.start_1based()), Some(1));
}

#[test]
fn pass1_p0_7_reference_accession_tier_prefers_reviewed_swissprot_over_uniparc() {
    assert!(
        ReferenceAccessionTier::classify(Some("UniRef100_P00720"))
            < ReferenceAccessionTier::classify(Some("UniRef100_UPI000011231D"))
    );
    assert!(
        ReferenceAccessionTier::classify(Some("sp|P00720|LYS_BPT4"))
            < ReferenceAccessionTier::classify(Some("UniRef100_A0A2P2P943"))
    );
    assert!(
        ReferenceAccessionTier::classify(Some("UniRef100_A0A2P2P943"))
            < ReferenceAccessionTier::classify(Some("UniRef100_UPI000011231D"))
    );
}

#[test]
fn pass1_p1_1_affects_chain_rolls_complex_diagnostics_into_chain_status() {
    let diag = crate::AuditObservationDto::for_complex(
        AuditObservationCode::FeSClusterO2LabileWarn,
        "Fe-S cluster is O2-labile".to_owned(),
    )
    .with_chain_ids(vec![2]);
    assert!(!diag.affects_chain(1) && diag.affects_chain(2) && !diag.affects_chain(3));

    let single = crate::AuditConflictDto::for_chain(
        1,
        Vec::new(),
        AuditConflictCode::NucleotideLikeSequence,
        "DNA".to_owned(),
    );
    assert!(single.affects_chain(1) && !single.affects_chain(2));
}

#[test]
fn pass1_p1_5_cofactor_binding_span_disjoint_pockets_and_complex_clear() {
    let mut per_chain = Vec::new();
    let mg_kinase = CofactorAnnotationDto {
        binding_span: Some(cspan(720, 855)),
        ..CofactorAnnotationDto::new(
            "MG",
            CofactorClass::FoldingEssentialLigand,
            CofactorProvenance::PdbHolo,
            true,
        )
    };
    let mg_ecto = CofactorAnnotationDto {
        binding_span: Some(cspan(120, 180)),
        ..mg_kinase.clone()
    };
    upsert_cofactor_annotation_canonical(&mut per_chain, mg_kinase);
    upsert_cofactor_annotation_canonical(&mut per_chain, mg_ecto);
    assert_eq!(per_chain.len(), 2);

    let mut ch = make_minimal_chain_dto(&parse_res(CANONICAL_T4L));
    ch.cofactors = per_chain;
    let complex_cofs =
        crate::AuditSvc::<LocalMmapStorage>::collect_complex_cofactors_aggregated(&[
            summary_from_test_chain(&ch),
        ]);
    assert_eq!(complex_cofs.len(), 1);
    assert_eq!(complex_cofs[0].binding_span, None);
    assert_eq!(complex_cofs[0].chain_ids, vec![1]);
}

#[test]
fn pass1_p1_8_tolerant_batch_empty_dna_unaligned_and_aligned_ranking() {
    let (_, empty_res) =
        parse_labeled_construct_sequence_tolerant(">empty\n", 0).expect("empty ok");
    assert!(empty_res.is_empty());

    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID T4L_Fam\nP00720 {CANONICAL_T4L}\n");
    for i in 1..=16u8 {
        let mut_s = mutate_ascii(
            CANONICAL_T4L,
            &[(30 + usize::from(i), b'S'), (60 + usize::from(i), b'T')],
        );
        let _ = writeln!(sto, "T4L_M{i:02} {mut_s}");
    }
    sto.push_str("//\n");
    let svc = open_sto_vault(&sto);

    let dna_60 = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAGATGGCCATTGTAATGGGCCGC";
    let dead_t4l = mutate_ascii(CANONICAL_T4L, &[(10, b'A')]);
    let batch_inputs = vec![
        ">empty_first\n".to_owned(),
        format!(">t4l_wt\n{CANONICAL_T4L}"),
        format!(">t4l_e11a\n{dead_t4l}"),
        format!(">gfp_unaligned\n{CANONICAL_EGFP}"),
        format!(">dna_seq\n{dna_60}"),
    ];
    let wt_fasta = format!(">t4l_wt\n{CANONICAL_T4L}");
    let mut q = ConstructAuditQuery::new(&wt_fasta);
    q.batch_construct_seqs = Some(&batch_inputs);
    let rep = svc.audit_construct(&q).expect("audit tolerant batch");
    assert_has_code(
        &rep.all_diagnostics(),
        AuditConflictCode::EmptySequence,
        "leading empty batch",
    );

    let batch = rep.batch_leaderboard.as_ref().expect("batch leaderboard");
    let labels: Vec<&str> = batch.iter().map(|e| e.construct_label.as_str()).collect();
    assert_eq!(labels.len(), 5);
    let pos = |name: &str| labels.iter().position(|&l| l == name).expect(name);
    let (gfp_idx, dna_idx, empty_idx) = (pos("gfp_unaligned"), pos("dna_seq"), pos("empty_first"));
    assert!(gfp_idx < dna_idx && dna_idx < empty_idx);
    assert_eq!(batch[dna_idx].mutated_sites, 0);
    assert!(batch[dna_idx].evo_delta_e.is_none());
    assert!(batch[dna_idx].composite_score.is_none());
    assert_eq!(batch[empty_idx].mutated_sites, 0);
    assert!(batch[empty_idx].composite_score.is_none());
}

#[test]
fn pass1_p1_9_bare_pet28a_tag_and_short_super_hydrophobic_peptide() {
    let bare_tag = "MGSSHHHHHHSSGLVPRGSH";
    let clv = evaluate_cleavage_and_mature_profile_with_options(
        PolypeptideSlice::full_length(&parse_res(bare_tag)),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    assert!(
        clv.bare_cassette_protease_site
            .as_deref()
            .is_some_and(|s| s.contains("Thrombin"))
    );
    assert_eq!(clv.cleavage_pos, None);

    let svc = TestVaultBuilder::new()
        .single_seq_cluster("T4L_Fam", "P00720", CANONICAL_T4L)
        .build();
    let tag_rep = audit_fasta(&svc, &format!(">pet28a\n{bare_tag}"));
    assert!(
        !tag_rep
            .all_diagnostics()
            .iter()
            .any(|d| d.message.contains("no enzymatic cleavage site"))
    );

    let hydro_rep = audit_fasta(&svc, ">hydro14\nMKKLLVVAAIIFFW");
    assert!(hydro_rep.chains[0].gravy.unwrap_or(0.0) >= 1.0);

    let junk_rep = audit_fasta(&svc, ">junk40\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    assert_eq!(
        (
            junk_rep.chains[0].cluster_id,
            junk_rep.chains[0].matched_accession.as_deref()
        ),
        (None, None)
    );

    assert_coherent(&tag_rep, "pet28a");
    assert_coherent(&hydro_rep, "hydro14");
    assert_coherent(&junk_rep, "junk40");
}

#[test]
fn pass1_p0_5_secreted_native_sp_junction_exempts_ref_truncation() {
    use pvault_core::biophysics::{
        evaluate_cleavage_and_mature_profile_with_sp, is_native_secreted_sp_junction,
    };

    let sp24 = "MALWMRLLPLLALLALWGPDPALA";
    let sp_ov = SignalPeptideOverride::curated_with_end(true, 24);
    let res = parse_res(&format!(
        "{sp24}AVILFVDKSTQENPGRKSTQENPGRKSTQENPGRKSTQENPGRKSTQENPGRKSTQENPGDGS"
    ));
    let poly = PolypeptideSlice::full_length(&res);
    let clv_clean = evaluate_cleavage_and_mature_profile_with_sp(
        poly,
        ConstructCompartmentIntent::Secreted,
        sp_ov,
    );
    let cap_clean = evaluate_target_core_boundary_caps(
        &TerminalCapEvalRequest::new(poly, &clv_clean)
            .with_reference(Some(&res))
            .with_sp_override(sp_ov),
    );
    assert!(is_native_secreted_sp_junction(&clv_clean, 24));
    assert!(
        !cap_clean.has_cap_defect(),
        "Unexpected N-cut: {cap_clean:?}"
    );
    assert_eq!(
        cap_clean
            .snapped_span
            .map(|s| (s.start_1based(), s.end_1based())),
        Some((1, u16::try_from(res.len()).expect("len")))
    );
}

// =============================================================================
// RM-144 Expression Host Matrix & Guidance
// =============================================================================

fn audit_with_host(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
    intent: ConstructCompartmentIntent,
    host: impl Into<Option<ExpressionHost>>,
    detail: AuditDetailLevel,
) -> ConstructAuditReportDto {
    let mut q = ConstructAuditQuery::new(fasta);
    q.intent = intent;
    q.host = host.into();
    q.detail = detail;
    svc.audit_construct(&q).expect("audit_construct")
}

#[test]
fn rm144_full_5x3_host_compartment_matrix_and_coherence_pass() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let fasta = ">target_a\nMDEKTAYIAKQRQISFVKSHFCRQLEERLGLIEVQAPILCRVGDGTQDQLSGAEKNITAA";
    for host in [
        None,
        Some(ExpressionHost::EColi),
        Some(ExpressionHost::Mammalian),
        Some(ExpressionHost::Insect),
        Some(ExpressionHost::Yeast),
    ] {
        for intent in [
            ConstructCompartmentIntent::Cytosolic,
            ConstructCompartmentIntent::Secreted,
            ConstructCompartmentIntent::Membrane,
        ] {
            let report = audit_with_host(&svc, fasta, intent, host, AuditDetailLevel::Full);
            assert_eq!((report.host, report.intent), (host, intent));
            assert_coherent(&report, &format!("{host:?} x {intent:?}"));
        }
    }
}

#[test]
fn rm144_cytosolic_eukaryotic_hosts_forbid_ecoli_remediation() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let fasta = ">euk_cyto\nMVVVLLLIIIVVVLLLIIICVVVLLLIIIGQQQQQQQQQQQQQQQQQQQQQQQQQQQVVVLIIIVVV";
    for host in [
        ExpressionHost::Mammalian,
        ExpressionHost::Insect,
        ExpressionHost::Yeast,
    ] {
        let report = audit_with_host(
            &svc,
            fasta,
            ConstructCompartmentIntent::Cytosolic,
            host,
            AuditDetailLevel::Full,
        );
        let all = report.all_diagnostics();
        for d in &all {
            let text = &d.message;
            for forbidden in [
                "16-18",
                "16–18",
                "His6-MBP",
                "His6-SUMO",
                "SHuffle",
                "Origami",
                "ClpS",
            ] {
                assert!(
                    !text.contains(forbidden),
                    "{host:?} leaked {forbidden:?} in {}",
                    d.code.as_str()
                );
            }
        }
        assert_coherent(&report, "euk cyto");
    }
}

#[test]
fn rm144_secreted_nglyc_inventory_and_membrane_host_guidance() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();

    // 1. Secreted factual N-glycosylation sequon inventory is emitted for eukaryotic hosts and
    // suppressed for prokaryotic E. coli (`INV-W10-10`).
    let seq_sec = ">sec_glyc\nMDEKTAYIAKQRQISFVKSHFCRQLEERLGLIEVQAPILCRVGDGTQDQLSGAEKNITAA";
    let rep_ecoli = audit_with_host(
        &svc,
        seq_sec,
        ConstructCompartmentIntent::Secreted,
        ExpressionHost::EColi,
        AuditDetailLevel::Full,
    );
    assert!(
        rep_ecoli.chains[0].nglyc_sequon_spans.is_empty(),
        "EColi must suppress eukaryotic N-X-S/T nglyc_sequon_spans"
    );
    assert_coherent(&rep_ecoli, "sec nglyc ecoli");
    for host in [ExpressionHost::Yeast, ExpressionHost::Insect] {
        let rep = audit_with_host(
            &svc,
            seq_sec,
            ConstructCompartmentIntent::Secreted,
            host,
            AuditDetailLevel::Full,
        );
        assert!(
            !rep.chains[0].nglyc_sequon_spans.is_empty(),
            "{host:?} should report factual NIT sequon span"
        );
        assert_coherent(&rep, "sec nglyc");
    }

    // 2. Insect x Membrane -> TmTopologyConfirmed pass
    let seq_tm = ">tm_ins\nMDEKTAYIAKQRQISFVLLLLIIIIVVVVLLLLIIIIVVVVLLAAKKRRDEKTAYIAKQRQISFVK";
    let rep_tm = audit_with_host(
        &svc,
        seq_tm,
        ConstructCompartmentIntent::Membrane,
        ExpressionHost::Insect,
        AuditDetailLevel::Full,
    );
    assert!(rep_tm.chains[0].tm_helices >= 1);
    assert_no_conflict(
        &rep_tm,
        AuditConflictCode::NoTmInMembraneIntent,
        "insect mem",
    );
    assert_coherent(&rep_tm, "insect mem");
}

#[test]
fn rm144_fe_s_cofactor_host_remediation_hygiene() {
    // Fe-S O2-labile cofactor observation emits factual O2-sensitivity note without host prescriptions
    let mut fe_s_ann = CofactorAnnotationDto::new(
        "4Fe-4S",
        CofactorClass::ProstheticMetalOrRedox,
        CofactorProvenance::Motif1d,
        false,
    );
    fe_s_ann.chain_ids = vec![1];
    let mut out = DiagnosticSink::new();
    crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(
        std::slice::from_ref(&fe_s_ann),
        &[],
        &mut out,
    );
    let diags = flatten_check_emissions(&out.into_emissions(), &[]);
    assert_eq!(diags.len(), 1);
    assert_eq!(diags[0].code, AuditObservationCode::FeSClusterO2LabileWarn);
    assert!(!diags[0].message.contains("SHuffle"));
}

// =============================================================================
// Tag Frame SSOT (RW-*)
// =============================================================================

#[test]
fn rw6_his6_tev_gfp_internal_enlyfqs_emits_endogenous_protease_site_not_cterm_tev() {
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_FAM", "GFP_WT", CANONICAL_EGFP)
        .build();
    let mut gfp_mod = CANONICAL_EGFP.to_owned();
    let splice_at = gfp_mod.len() - 14;
    gfp_mod.replace_range(splice_at..(splice_at + 7), "ENLYFQS");
    let report = audit_fasta(&svc, &format!("MGSSHHHHHHSSGENLYFQS{}", &gfp_mod[1..]));
    assert_coherent(&report, "rw6");
    let cp = report.chains[0]
        .cleavage_profile
        .as_ref()
        .expect("cleavage_profile");
    assert_eq!(cp.c_cleavage_pos, None);
    assert_eq!(cp.n_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert_has_code(
        &report.all_diagnostics(),
        AuditConflictCode::InternalTagProteaseCollision,
        "rw6",
    );
    assert_no_code(
        &report.all_diagnostics(),
        AuditConflictCode::EndogenousProteaseCleavageSite,
        "rw6 exogenous tag protease must not emit ENDOGENOUS_PROTEASE_CLEAVAGE_SITE",
    );
}

#[test]
fn rw3_audit_construct_batch_panel_with_tagged_primary_parent() {
    let kras_core =
        "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLC";
    let wt_str = format!("{kras_core}GSGPSSGPSSGPSSGPSSGS");
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID KRAS_TEST\nKRAS_WT {wt_str}\n");
    for i in 0..30 {
        let mut_s = mutate_ascii(&wt_str, &[(30 + (i % 15), b"AILV"[i % 4])]);
        let _ = writeln!(sto, "HOM_{i} {mut_s}");
    }
    sto.push_str("//\n");
    let svc = open_sto_vault(&sto);

    let tagged_wt = format!("MGSSHHHHHHSSGENLYFQS{}", &wt_str[1..]);
    let g12d_str = mutate_ascii(&wt_str, &[(11, b'D')]);
    let batch = vec![
        format!(">wt\n{wt_str}"),
        format!(">his6_tev_wt\n{tagged_wt}"),
        format!(">idr_trunc\n{kras_core}"),
        format!(">g12d\n{g12d_str}"),
    ];
    let mut query = ConstructAuditQuery::new(&tagged_wt);
    query.batch_construct_seqs = Some(&batch);
    let report = svc.audit_construct(&query).expect("audit batch");
    assert_coherent(&report, "rw3 batch");

    let lb = report
        .batch_leaderboard
        .as_ref()
        .expect("batch leaderboard");
    let by = |name: &str| lb.iter().find(|e| e.construct_label == name).expect(name);
    let (r_wt, r_tag, r_idr, r_g12d) = (by("wt"), by("his6_tev_wt"), by("idr_trunc"), by("g12d"));
    assert_eq!(
        report
            .batch_leaderboard_meta
            .as_ref()
            .map(|m| m.ranking_mode),
        Some(BatchRankingMode::ParentAnchored)
    );
    assert!(
        (r_tag.composite_score.expect("tag score") - r_wt.composite_score.expect("wt score")).abs()
            < 1e-4,
        "tagged ties WT"
    );
    assert_eq!(r_tag.primary_edit.as_deref(), None);
    assert_eq!(
        r_idr.effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
    assert!(
        r_idr.composite_score > r_g12d.composite_score,
        "IDR trunc outranks G12D"
    );
}

#[test]
fn rw13_heterotagged_homodimer_permutation_invariance_and_true_paralog_separation() {
    let mut paralog = CANONICAL_EGFP.as_bytes().to_vec();
    for i in (10..200).step_by(8) {
        paralog[i] = if paralog[i] == b'A' { b'L' } else { b'A' };
    }
    let paralog_str = String::from_utf8(paralog).expect("utf8");
    let gfp_len_u16 = u16::try_from(CANONICAL_EGFP.len()).expect("len");
    let (_, mut p3d_chain) = build_wave6_p3d_vault_chain(
        "1GFL_A",
        CANONICAL_EGFP,
        1..=CANONICAL_EGFP.len(),
        (0, gfp_len_u16),
    );
    p3d_chain.source = StructureSource::WwPdb;
    let svc = TestVaultBuilder::new()
        .cluster_with_members(
            "GFP_FAM",
            &[("GFP_WT", CANONICAL_EGFP), ("GFP_PARALOG", &paralog_str)],
        )
        .p3d_chain(p3d_chain)
        .build();

    // 1. 1-aa Met1-delta heterotagged homodimer in both [A, B] and [B, A] orders
    let chain_a = format!("MGSSHHHHHHSSGENLYFQS{}", &CANONICAL_EGFP[1..]);
    let chain_b = format!("MWSHPQFEKGGGS{CANONICAL_EGFP}");
    let rep_ab = audit_fasta(
        &svc,
        &format!(">ChainA_His6TEV\n{chain_a}\n>ChainB_StrepII\n{chain_b}\n"),
    );
    let rep_ba = audit_fasta(
        &svc,
        &format!(">ChainB_StrepII\n{chain_b}\n>ChainA_His6TEV\n{chain_a}\n"),
    );
    for (label, rep) in [("AB", &rep_ab), ("BA", &rep_ba)] {
        assert_coherent(rep, label);
        assert_eq!(rep.chains.len(), 2);
        assert_eq!(
            (
                rep.chains[0].identical_to_chain_id,
                rep.chains[1].identical_to_chain_id
            ),
            (None, None)
        );
        assert_ne!(rep.chains[0].seq_len, rep.chains[1].seq_len);
        assert_no_observation(
            rep,
            AuditObservationCode::ParalogousSubunitCompetition,
            label,
        );
        assert_eq!(
            rep.chains[0].primary_template, rep.chains[1].primary_template,
            "{label} symmetric"
        );
    }
    assert_eq!(rep_ab.novelty_status, rep_ba.novelty_status);

    // 2. Equal-offset distinct N-tags and C-tags
    for (label, fasta) in [
        (
            "eq_n",
            format!(">StrepGFP\nMWSHPQFEK{CANONICAL_EGFP}\n>FlagGFP\nMDYKDDDDK{CANONICAL_EGFP}\n"),
        ),
        (
            "ctag",
            format!(">GFPHis\n{CANONICAL_EGFP}HHHHHH\n>GFPStrep\n{CANONICAL_EGFP}WSHPQFEK\n"),
        ),
    ] {
        let rep = audit_fasta(&svc, &fasta);
        assert_coherent(&rep, label);
        assert_eq!(
            (
                rep.chains[0].identical_to_chain_id,
                rep.chains[1].identical_to_chain_id
            ),
            (None, None)
        );
        assert_no_observation(
            &rep,
            AuditObservationCode::ParalogousSubunitCompetition,
            label,
        );
    }

    // 3. True competing paralogs on single-copy 1GFL_A still emit PARALOGOUS_SUBUNIT_COMPETITION
    let rep_paralog = audit_fasta(
        &svc,
        &format!(">GFP_WT\n{CANONICAL_EGFP}\n>GFP_PARALOG\n{paralog_str}\n"),
    );
    assert_has_observation(
        &rep_paralog,
        AuditObservationCode::ParalogousSubunitCompetition,
        "true paralogs",
    );
}

// =============================================================================
// Wave1A Hygiene & Batch Seeding
// =============================================================================

#[test]
fn wave1a_req3_iterative_n_terminal_cleavage_peel_his6_sumo_tev_gfp() {
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_Fam", "P42212", CANONICAL_EGFP)
        .build();
    let his_sumo_prefix = format!("MGSSHHHHHHSSGLVPRGSH{CANONICAL_SUMO}");
    assert_eq!(his_sumo_prefix.len(), 118);
    let rep = audit_fasta(&svc, &format!("{his_sumo_prefix}ENLYFQG{CANONICAL_EGFP}"));
    assert_eq!(rep.chains.len(), 1);
    let ch = &rep.chains[0];
    let cp = ch.cp();
    assert_eq!(ch.matched_accession.as_deref(), Some("P42212"));
    assert!(
        cp.detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term His-tag")
    );
    assert!(
        cp.detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term SUMO")
    );
    assert_eq!(
        cp.n_protease_site.as_deref(),
        Some("Ulp1 (SUMO GG↓X) -> TEV (ENLYFQ↓X)")
    );
    assert_eq!(cp.cleavage_pos.map(ConstructPos1::get), Some(124));
    assert_eq!(cp.mature_span.map(|s| s.start_1based()), Some(125));
    assert_eq!(cp.target_core_span.map(|s| s.start_1based()), Some(126));
    assert_eq!((cp.neo_n_terminus, cp.nt_pyroglutamate_risk), ('G', false));
    let diags = rep.all_diagnostics();
    assert_no_code(&diags, AuditObservationCode::NeoNtermPyroglutamate, "peel");
}

#[test]
fn wave1a_req4_conserved_cterm_ctag_guard_syua_wt_a53t_vs_engineered_gfp_epea() {
    let syua_ortholog_centroid = mutate_ascii(
        SYUA_HUMAN_WT,
        &[
            (10, b'R'),
            (20, b'S'),
            (35, b'A'),
            (50, b'Q'),
            (70, b'A'),
            (95, b'N'),
            (110, b'D'),
            (136, b'D'),
        ],
    );
    let syua_a53t = mutate_ascii(SYUA_HUMAN_WT, &[(52, b'T')]);
    let gfp_epea = format!("{CANONICAL_EGFP}EPEA");

    let mut gfp_sto = format!("# STOCKHOLM 1.0\n#=GF ID GFP_Fam\nP42212 {CANONICAL_EGFP}----\n");
    for i in 1..=8 {
        let mut_gfp = mutate_ascii(CANONICAL_EGFP, &[(10 + i * 5, b'A')]);
        let _ = writeln!(gfp_sto, "GFP_M{i} {mut_gfp}----");
    }
    let _ = writeln!(gfp_sto, "GFP_CONTAM {gfp_epea}\n//");

    let svc = TestVaultBuilder::new()
        .single_seq_cluster("Synuclein_UniRef", "SYUA_ORTH", &syua_ortholog_centroid)
        .stockholm(gfp_sto)
        .build();
    let has_ctag = |rep: &ConstructAuditReportDto| {
        rep.chains[0]
            .cp()
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term C-tag")
    };
    assert!(
        !has_ctag(&audit_fasta(&svc, SYUA_HUMAN_WT)),
        "SYUA WT suppresses C-tag"
    );
    assert!(
        !has_ctag(&audit_fasta(&svc, &syua_a53t)),
        "SYUA A53T suppresses C-tag"
    );
    assert!(
        has_ctag(&audit_fasta(&svc, &gfp_epea)),
        "engineered GFP-EPEA detects C-tag"
    );

    let syua_ext = format!("{SYUA_HUMAN_WT}GGG");
    let m1 = format!("{}---", mutate_ascii(SYUA_HUMAN_WT, &[(15, b'A')]));
    let m2 = format!("{}---", mutate_ascii(SYUA_HUMAN_WT, &[(25, b'S')]));
    let svc_ext = TestVaultBuilder::new()
        .cluster_with_members(
            "Synuclein_Ext",
            &[("SYUA_EXT", &syua_ext), ("SYUA_M1", &m1), ("SYUA_M2", &m2)],
        )
        .build();
    assert!(
        !has_ctag(&audit_fasta(&svc_ext, &syua_a53t)),
        "majority EPEA suppresses C-tag"
    );
    // N-terminally His6-TEV tagged SYUA-A53T exercises the Stage-1 n_s0 > 0 cache-bypass path
    // and must still suppress native C-terminal EPEA identically in Stage 4 (`INV-L9-EPEA-CACHE-1`).
    let tagged_syua_a53t = format!("MGSSHHHHHHSSGENLYFQG{syua_a53t}");
    assert!(
        !has_ctag(&audit_fasta(&svc_ext, &tagged_syua_a53t)),
        "N-tagged SYUA A53T must still suppress native C-terminal EPEA via Stage-4 fallback"
    );
}

#[test]
fn wave1a_req5_modal_cluster_cold_batch_seeding_and_explicit_cluster_preservation() {
    let a1 = mutate_ascii(CANONICAL_EGFP, &[(20, b'A')]);
    let a2 = mutate_ascii(CANONICAL_EGFP, &[(40, b'A'), (60, b'A')]);
    let a3 = mutate_ascii(CANONICAL_EGFP, &[(80, b'A'), (100, b'A'), (120, b'A')]);
    let b1 = mutate_ascii(SYUA_HUMAN_WT, &[(12, b'A')]);
    let b2 = mutate_ascii(SYUA_HUMAN_WT, &[(24, b'A')]);

    let svc = TestVaultBuilder::new()
        .cluster_with_members(
            "FamA_GFP",
            &[
                ("A_WT", CANONICAL_EGFP),
                ("A_M1", &a1),
                ("A_M2", &a2),
                ("A_M3", &a3),
            ],
        )
        .cluster_with_members(
            "FamB_SYUA",
            &[("B_WT", SYUA_HUMAN_WT), ("B_M1", &b1), ("B_M2", &b2)],
        )
        .build();

    let batch = [
        format!(">denovo_outlier\n{}", "W".repeat(80)),
        format!(">famB_single\n{SYUA_HUMAN_WT}"),
        format!(">famA_triple_mut\n{a3}"),
        format!(">famA_best_wt\n{CANONICAL_EGFP}"),
        format!(">famA_single_mut\n{a1}"),
    ];
    let mut q_cold = ConstructAuditQuery::new("");
    q_cold.batch_construct_seqs = Some(&batch);
    let rep = svc
        .audit_construct(&q_cold)
        .expect("cold modal batch seeding");
    assert_eq!(rep.chains.len(), 1);
    assert_eq!(rep.chains[0].cluster_id, Some(0));
    assert_eq!(rep.chains[0].header, "famA_best_wt");
    assert_eq!(rep.chains[0].seq_len, CANONICAL_EGFP.len());
    assert_eq!(rep.batch_leaderboard.as_ref().expect("lb").len(), 5);

    let mut q_explicit = ConstructAuditQuery::new("");
    q_explicit.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(1).expect("cid 1")));
    let rep_exp = svc
        .audit_construct(&q_explicit)
        .expect("explicit cluster seed");
    assert_eq!(rep_exp.chains.len(), 1);
    assert_eq!(
        (
            rep_exp.chains[0].header.as_str(),
            rep_exp.chains[0].cluster_id
        ),
        ("cluster_1_centroid", Some(1))
    );
}

// =============================================================================
// Wave2A Fusion Cargo Bifurcation
// =============================================================================

const UNIPARC_DEMETHYLASE_TAIL: &str = concat!(
    "MRTVKLDQPHWFYCASMNRTVKLDQPHWFYCASMNRTVKLDQPHWFYCASMNRTVKLDQPHWFYCASMN",
    "PQWERTYASDFGHKLMNPQWERTYASDFGHKLMNPQWERTYASDFGHKLMNPQWERTYASDFGHKLMNP",
    "LKHGFDSAYTREWQPLKHGFDSAYTREWQPLKHGFDSAYTREWQPLKHGFDSAYTREWQP"
);
const SECRETORY_SP_20: &str = "MYRMQLLSCIALSLALVTNS";

fn build_deep_polymorphic_stockholm_cluster(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
) -> String {
    StockholmClusterSpec::deep_polymorphic(fam_id, centroid_acc, centroid_seq, protected_cols0)
        .build()
}

fn assert_translated_surface_audit(
    ch: &ChainViabilityDto,
    expressed_str: &str,
    cargo_offset0: u16,
) {
    let expressed = expressed_str.as_bytes();
    let surf = ch.surface_audit.as_ref().expect("GFP 3D surface audit");
    assert!(!surf.exposed_free_cysteines.is_empty());
    for cys in &surf.exposed_free_cysteines {
        let p = cys.residue_1based.get();
        assert!(p > cargo_offset0 && expressed[usize::from(p - 1)] == b'C');
    }
}

#[test]
fn wave2a_his6_mbp_tev_gfp_bifurcates_without_pdom_and_translates_all_coords() {
    let gfp_wt = mutate_ascii(
        CANONICAL_EGFP,
        &[
            (119, b'N'),
            (120, b'L'),
            (121, b'T'),
            (140, b'K'),
            (141, b'E'),
            (142, b'E'),
            (143, b'K'),
            (144, b'E'),
        ],
    );
    let gfp_query = mutate_ascii(&gfp_wt, &[(29, b'W')]);
    let mbp_plasmid = format!("MGSSHHHHHHSSG{CANONICAL_MBP}GGGGSENLYFQG{UNIPARC_DEMETHYLASE_TAIL}");
    let mbp_plasmid_2 = mutate_ascii(&mbp_plasmid, &[(40, b'V'), (80, b'I')]);
    let gfp_len_u16 = u16::try_from(gfp_wt.len()).expect("len");
    let (_, mut p3d_gfp) =
        build_wave6_p3d_vault_chain("P42212", &gfp_wt, 1..=gfp_wt.len(), (0, gfp_len_u16));
    p3d_gfp.source = StructureSource::WwPdb;

    let svc = TestVaultBuilder::new()
        .cluster_with_members(
            "UPI0023674191_MBP_Plasmid",
            &[
                ("UPI0023674191", &mbp_plasmid),
                ("UPI0023674192", &mbp_plasmid_2),
            ],
        )
        .stockholm(build_deep_polymorphic_stockholm_cluster(
            "GFP_Family",
            "P42212",
            &gfp_wt,
            &[29],
        ))
        .p3d_chain(p3d_gfp)
        .build();

    let prefix = format!("MGSSHHHHHHSSG{CANONICAL_MBP}GGGGSENLYFQG");
    let expressed_str = format!("{prefix}{gfp_query}");
    let cargo_offset0 = u16::try_from(prefix.len()).expect("offset");
    let query = ConstructAuditQuery::new(&expressed_str);
    let report = svc.audit_construct(&query).expect("audit His6-MBP-TEV-GFP");
    let ch = &report.chains[0];

    assert_eq!(ch.seq_len, expressed_str.len());
    assert!(
        ch.cp()
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term His-tag")
    );
    assert!(
        ch.cp()
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term MBP")
    );
    assert_eq!(ch.cp().n_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert!(
        ch.cp().expressed_mw_da.expect("expressed mw") > 65_000.0
            && ch.cp().mature_mw_da.expect("mature mw") < 30_000.0
    );
    assert_eq!(
        (ch.matched_accession.as_deref(), ch.family_name.as_deref()),
        (Some("P42212"), Some("GFP_Family"))
    );
    assert!(ch.construct_fitness.is_none());

    assert_translated_surface_audit(ch, &expressed_str, cargo_offset0);
    // Factual nglyc_sequon_spans emits expressed-frame mature cargo coordinates cleanly.
    assert!(
        ch.nglyc_sequon_spans
            .iter()
            .all(|sp| sp.start_1based() > cargo_offset0)
    );
}

#[test]
fn wave2a_his6_sumo_ulp1_and_c_term_target_tev_mbp_bifurcate_cleanly() {
    let t4l_query = mutate_ascii(CANONICAL_T4L, &[(25, b'W')]);
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("MBP_Trap", "MBP_TRAP_01", CANONICAL_MBP)
        .stockholm(build_deep_polymorphic_stockholm_cluster(
            "T4L_Family",
            "P00720",
            CANONICAL_T4L,
            &[25],
        ))
        .build();

    // (a) N-terminal His6-SUMO-Ulp1-T4L
    let sumo_prefix = format!("MGSSHHHHHHSSG{CANONICAL_SUMO}");
    let sumo_rep = audit_fasta(&svc, &format!("{sumo_prefix}{t4l_query}"));
    let sumo_ch = &sumo_rep.chains[0];
    assert_eq!(sumo_ch.matched_accession.as_deref(), Some("P00720"));
    assert!(
        sumo_ch
            .cp()
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term His-tag")
    );
    assert!(
        sumo_ch
            .cp()
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term SUMO")
    );
    assert_eq!(
        sumo_ch.cp().n_protease_site.as_deref(),
        Some("Ulp1 (SUMO GG↓X)")
    );

    // (b) C-terminal Target-TEV-MBP (cargo_offset0 == 0)
    let cterm_expressed = format!("{t4l_query}GGGGSENLYFQG{CANONICAL_MBP}");
    let cterm_rep = audit_fasta(&svc, &cterm_expressed);
    let cterm_ch = &cterm_rep.chains[0];
    let cp = cterm_ch.cp();
    assert_eq!(cterm_ch.matched_accession.as_deref(), Some("P00720"));
    assert!(
        cp.detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term MBP")
    );
    assert_eq!(cp.n_protease_site, None);
    assert_eq!(cp.c_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert_eq!(
        cp.display_protease_sites().as_deref(),
        Some("C-term TEV (ENLYFQ↓X)")
    );
    let expected_c_cut = u16::try_from(t4l_query.len() + "GGGGSENLYFQ".len()).expect("cut");
    assert_eq!(
        cp.c_cleavage_pos.map(ConstructPos1::get),
        Some(expected_c_cut)
    );
    assert_eq!(
        cp.mature_span.map(|s| (s.start_1based(), s.end_1based())),
        Some((1, expected_c_cut))
    );
    assert_eq!(
        cp.target_core_span
            .map(|s| (s.start_1based(), s.end_1based())),
        Some((
            1,
            u16::try_from(t4l_query.len() + "GGGGS".len()).expect("core")
        ))
    );
    assert!(
        cp.expressed_mw_da.expect("expressed mw") > 55_000.0
            && cp.mature_mw_da.expect("mature mw") < 25_000.0
    );
    let expected_buf = evaluate_isoelectric_buffer_audit(&parse_res(
        &cterm_expressed[..usize::from(expected_c_cut)],
    ));
    assert_eq!(
        (cp.mature_pi, cterm_ch.buf().active_pi),
        (expected_buf.active_pi, cp.mature_pi)
    );
}

#[test]
fn wave2a_non_fusion_controls_are_never_falsely_stripped() {
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("MBP_Native", "P0AEX9", CANONICAL_MBP)
        .single_seq_cluster("GFP_Native", "P42212", CANONICAL_EGFP)
        .single_seq_cluster("T4L_Native", "P00720", CANONICAL_T4L)
        .build();

    let mbp_rep = audit_fasta(&svc, CANONICAL_MBP);
    assert_eq!(
        mbp_rep.chains[0].matched_accession.as_deref(),
        Some("P0AEX9")
    );
    assert!(
        !mbp_rep.chains[0]
            .cp()
            .detected_tags
            .iter()
            .any(|t| t.display_string().contains("MBP"))
    );

    let unc_rep = audit_fasta(&svc, &format!("{CANONICAL_MBP}GGGGSGGGGS{CANONICAL_EGFP}"));
    assert!(
        !unc_rep.chains[0]
            .cp()
            .detected_tags
            .iter()
            .any(|t| t.display_string().contains("MBP"))
    );

    let gfp_rep = audit_fasta(
        &svc,
        &format!("{CANONICAL_EGFP}GGGGSENLYFQG{CANONICAL_T4L}"),
    );
    assert_eq!(
        gfp_rep.chains[0].matched_accession.as_deref(),
        Some("P42212")
    );
    assert!(!gfp_rep.chains[0].cp().has_any_protease_site());
}

#[test]
fn wave2a_exogenous_sp_guards_and_windowed_dms_expressed_frame_parity() {
    let sto = build_deep_polymorphic_stockholm_cluster("GFP_Cyto", "P42212", CANONICAL_EGFP, &[29])
        .replacen(
            "#=GF ID GFP_Cyto\n",
            "#=GF ID GFP_Cyto\n#=GS P42212 DE GFP [SUBCELL=cytoplasm]\n",
            1,
        );
    let svc = open_sto_vault(&sto);

    let sec_rep = audit_with_intent(
        &svc,
        &format!("MGSSHHHHHHSSGLVPRGS{SECRETORY_SP_20}{CANONICAL_MBP}GGGGSENLYFQG{CANONICAL_EGFP}"),
        ConstructCompartmentIntent::Secreted,
    );
    assert!(
        sec_rep.chains[0].has_signal_peptide
            && sec_rep.chains[0].signal_peptide_cleavage_pos.is_some()
    );
    assert_has_code(
        &sec_rep.all_diagnostics(),
        AuditConflictCode::MisorderedTagBeforeSignalPeptide,
        "his-sp-mbp-gfp",
    );

    let cyto_rep = audit_fasta(
        &svc,
        &format!("{SECRETORY_SP_20}{CANONICAL_MBP}GGGGSENLYFQG{CANONICAL_EGFP}"),
    );
    assert!(cyto_rep.chains[0].has_signal_peptide);
    let cyto_diags = cyto_rep.all_diagnostics();
    assert_has_code(
        &cyto_diags,
        AuditConflictCode::SignalPeptideInCytosolic,
        "sp-mbp-gfp",
    );

    let prefix = format!("MGSSHHHHHHSSG{CANONICAL_MBP}GGGGSENLYFQG");
    let full_fusion = format!("{prefix}{CANONICAL_EGFP}");
    let offset0 = u16::try_from(prefix.len()).expect("offset");
    let mut dms_q = ConstructAuditQuery::new(&full_fusion);
    dms_q.dms_span = Some(cspan(offset0 + 10, offset0 + 25));
    let dms_rep = svc.audit_construct(&dms_q).expect("audit fusion with DMS");
    let dms = dms_rep.dms_window.as_ref().expect("expressed-frame DMS");
    assert!(dms.evaluated_single_mutants > 0);
    for m in &dms.top_single_mutants {
        let pos = m.construct_pos.expect("construct_pos").get();
        assert!(
            (offset0 + 10..=offset0 + 25).contains(&pos),
            "DMS pos {pos} out of expressed span"
        );
    }
}

#[test]
fn wave2a_short_cargo_c_term_fusions_recover_cleavage_from_n_cassette_collision() {
    let (cargo_40, cargo_35) = (&CANONICAL_T4L[..40], &CANONICAL_T4L[..35]);
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("MiniCargo", "MINI_01", cargo_40)
        .single_seq_cluster("MBP_Trap", "MBP_TRAP", CANONICAL_MBP)
        .build();

    // 1. Target(40)-TEV-MBP
    let rep1 = audit_fasta(&svc, &format!("{cargo_40}ENLYFQG{CANONICAL_MBP}"));
    let (ch1, cp1) = (&rep1.chains[0], rep1.chains[0].cp());
    assert_eq!(ch1.matched_accession.as_deref(), Some("MINI_01"));
    assert!(
        cp1.detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term MBP")
    );
    assert_eq!(
        (cp1.cleavage_pos, cp1.c_cleavage_pos.map(ConstructPos1::get)),
        (None, Some(46))
    );
    assert_eq!(cp1.n_protease_site, None);
    assert_eq!(cp1.c_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert_eq!(cp1.mature_span, Some(cspan(1, 46)));
    assert_eq!(cp1.target_core_span, Some(cspan(1, 40)));
    assert!(
        cp1.mature_mw_da.expect("mature mw") < 10_000.0
            && cp1.expressed_mw_da.expect("expressed mw") > 45_000.0
    );
    assert_eq!(ch1.buf().active_pi, cp1.mature_pi);

    // 2. His6(10)-Target(35)-TEV-MBP
    let rep2 = audit_fasta(&svc, &format!("MGSSHHHHHH{cargo_35}ENLYFQG{CANONICAL_MBP}"));
    let (ch2, cp2) = (&rep2.chains[0], rep2.chains[0].cp());
    assert!(
        cp2.detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term His-tag")
    );
    assert!(
        cp2.detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term MBP")
    );
    assert_eq!(
        (cp2.cleavage_pos, cp2.c_cleavage_pos.map(ConstructPos1::get)),
        (None, Some(51))
    );
    assert_eq!(cp2.n_protease_site, None);
    assert_eq!(cp2.c_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert_eq!(cp2.mature_span, Some(cspan(1, 51)));
    assert!(
        cp2.mature_mw_da.expect("mature mw") < 10_000.0
            && (ch2.buf().active_pi - cp2.mature_pi).abs() < 1e-4
    );

    // 3. His6-3C-Target(35)-TEV-MBP (dual cleavage inside 64-aa window)
    let rep3 = audit_fasta(
        &svc,
        &format!("MGSSHHHHHHLEVLFQGP{cargo_35}ENLYFQG{CANONICAL_MBP}"),
    );
    let (ch3, cp3) = (&rep3.chains[0], rep3.chains[0].cp());
    assert_eq!(
        (
            cp3.cleavage_pos.map(ConstructPos1::get),
            cp3.c_cleavage_pos.map(ConstructPos1::get)
        ),
        (Some(16), Some(59))
    );
    assert_eq!(cp3.n_protease_site.as_deref(), Some("HRV-3C (LEVLFQ↓GP)"));
    assert_eq!(cp3.c_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert_eq!(
        cp3.display_protease_sites().as_deref(),
        Some("HRV-3C (LEVLFQ↓GP) + C-term TEV (ENLYFQ↓X)")
    );
    assert!(
        cp3.detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term MBP")
    );
    assert_eq!(cp3.mature_span, Some(cspan(17, 59)));
    assert!(
        cp3.mature_mw_da.expect("mature mw") < 10_000.0
            && (ch3.buf().active_pi - cp3.mature_pi).abs() < 1e-4
    );
}

// =============================================================================
// Wetlab Canaries
// =============================================================================

const LYSOZYME_SP: &str = "MRSLLILVLCFLPLAALG";
const MATURE_LYSOZYME: &str = "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL";

fn egfp_core() -> &'static str {
    &CANONICAL_EGFP[2..]
}

fn builtin_mbp_prefix() -> String {
    format!("M{}GGGGSENLYFQG", &CANONICAL_MBP[..CANONICAL_MBP.len() - 4])
}

fn make_canary_p3d_chain(
    acc: &str,
    seq: &str,
    res_a: f32,
    offset: [f32; 3],
    cofactors: Vec<CofactorCode>,
    pocket_idx: Vec<u16>,
) -> P3dChainInput {
    let atoms = shift_atoms(
        &synthesize_compact_globular_backbone(&parse_res(seq)),
        offset,
    );
    let mut ch = TestP3dChainSpec::new(acc, seq)
        .description(acc)
        .tax_id(562)
        .resolution(res_a)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms))
        .build();
    ch.bound_cofactors = cofactors;
    ch.cofactor_contact_positions = pocket_idx;
    ch
}

#[test]
fn canary_p0_5_misordered_tags_and_fusions_before_signal_peptide_vs_valid_sp_before_tag() {
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("LYSC_Fam", "LYSC", MATURE_LYSOZYME)
        .build();
    let mbp_pre = builtin_mbp_prefix();

    for (label, prefix) in [
        ("MHHHHHH-SP", format!("MHHHHHH{LYSOZYME_SP}")),
        ("MGSSHHHHHHSSG-SP", format!("MGSSHHHHHHSSG{LYSOZYME_SP}")),
        ("MBP-TEV-SP", format!("{mbp_pre}{LYSOZYME_SP}")),
    ] {
        let rep = audit_with_intent(
            &svc,
            &format!(">{label}\n{prefix}{MATURE_LYSOZYME}\n"),
            ConstructCompartmentIntent::Secreted,
        );
        let diags = rep.all_diagnostics();
        assert_has_code(
            &diags,
            AuditConflictCode::MisorderedTagBeforeSignalPeptide,
            label,
        );
        let tags = &rep.chains[0].cp().detected_tags;
        assert!(
            tags.iter()
                .any(|t| t.kind == TerminalTagKind::SignalPeptide),
            "{label} SP tag"
        );
        for i in 0..tags.len() {
            for j in (i + 1)..tags.len() {
                let (a, b) = (tags[i].span, tags[j].span);
                assert!(
                    a.end_1based() < b.start_1based() || b.end_1based() < a.start_1based(),
                    "{label} overlap"
                );
            }
        }
    }

    let rep_valid = audit_with_intent(
        &svc,
        &format!(">SP_HIS6_LYSC\n{LYSOZYME_SP}HHHHHH{MATURE_LYSOZYME}\n"),
        ConstructCompartmentIntent::Secreted,
    );
    let valid_diags = rep_valid.all_diagnostics();
    assert!(rep_valid.chains[0].has_signal_peptide);
    assert_no_code(
        &valid_diags,
        AuditConflictCode::MisorderedTagBeforeSignalPeptide,
        "valid sp-tag",
    );
}

#[test]
fn canary_p1_4_blocked_protease_cleavage_site_p1_prime_pro_and_negative_controls() {
    let gfp = egfp_core();
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_Fam", "GFP", gfp)
        .build();

    let rep_blocked = audit_fasta(
        &svc,
        &format!(">HIS_TEV_PRO_GFP\nMGSSHHHHHHSSGENLYFQP{gfp}\n"),
    );
    let cp = rep_blocked.chains[0].cp();
    assert!(!cp.has_any_protease_site());
    assert_eq!(cp.blocked_protease_sites.len(), 1);
    assert_eq!(
        (
            cp.blocked_protease_sites[0].p1_prime,
            cp.blocked_protease_sites[0].motif_span
        ),
        (Residue::P, cspan(14, 19))
    );
    let blocked_diags = rep_blocked.all_diagnostics();
    let diag = find_code(
        &blocked_diags,
        AuditConflictCode::BlockedProteaseCleavageSite,
    )
    .expect("blocked");
    assert_eq!(
        (diag.kind, diag.span),
        (super::TestFindingKind::Conflict, Some(cspan(14, 19)))
    );
    assert!(diag.message.contains("position 20"), "{}", diag.message);

    let rep_clear = audit_fasta(
        &svc,
        &format!(">HIS_TEV_SER_GFP\nMGSSHHHHHHSSGENLYFQ{gfp}\n"),
    );
    assert!(
        rep_clear.chains[0].cp().has_any_protease_site()
            && rep_clear.chains[0].cp().blocked_protease_sites.is_empty()
    );
    assert_no_code(
        &rep_clear.all_diagnostics(),
        AuditConflictCode::BlockedProteaseCleavageSite,
        "clear",
    );

    let internal_seq = format!("{}IEGRP{}ENLYFQP{}", &gfp[..80], &gfp[80..150], &gfp[150..]);
    let rep_internal = audit_fasta(&svc, &format!(">INTERNAL_CTRL\n{internal_seq}\n"));
    assert!(
        rep_internal.chains[0]
            .cp()
            .blocked_protease_sites
            .is_empty()
    );
    assert_no_code(
        &rep_internal.all_diagnostics(),
        AuditConflictCode::BlockedProteaseCleavageSite,
        "internal",
    );
}

#[test]
fn canary_p2_8_flag_tag_atomic_span_excludes_enterokinase_and_preserves_target_nterm_s() {
    let gfp = egfp_core();
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_Fam", "GFP", gfp)
        .build();

    let rep = audit_fasta(&svc, &format!(">FLAG_GFP\nMDYKDDDDK{gfp}\n"));
    let cp = rep.chains[0].cp();
    assert!(cp.detected_tags.iter().any(|t| {
        t.kind == TerminalTagKind::Flag && t.terminus == TagTerminus::NTerm && t.span == cspan(2, 9)
    }));
    assert!(!cp.has_any_protease_site() && cp.blocked_protease_sites.is_empty());
    assert_eq!(
        cp.target_core_span
            .expect("target_core_span")
            .start_1based(),
        10
    );

    let rep_ek = audit_fasta(&svc, &format!(">EK_PRO_GFP\nMDDDDKP{gfp}\n"));
    assert_eq!(rep_ek.chains[0].cp().blocked_protease_sites.len(), 1);
    assert_eq!(
        rep_ek.chains[0].cp().blocked_protease_sites[0].motif_span,
        cspan(2, 6)
    );
    let ek_diags = rep_ek.all_diagnostics();
    let ek_diag =
        find_code(&ek_diags, AuditConflictCode::BlockedProteaseCleavageSite).expect("EK blocked");
    assert!(
        ek_diag.message.contains("position 7"),
        "{}",
        ek_diag.message
    );
}

fn make_homomer_symmetry_fixture() -> (TestVaultHandle, &'static str, String) {
    let seq_a = concat!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLCEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE"
    );
    let seq_b = String::from_utf8(
        seq_a
            .bytes()
            .enumerate()
            .map(|(i, b)| {
                if i % 3 == 0 {
                    if b == b'A' { b'E' } else { b'A' }
                } else {
                    b
                }
            })
            .collect(),
    )
    .expect("utf8");
    let (zn, amp) = (
        CofactorCode::from_ascii_const(b"ZN"),
        CofactorCode::from_ascii_const(b"AMP"),
    );
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("HomA", "HOMA_1", seq_a)
        .single_seq_cluster("HomB", "HOMB_1", &seq_b)
        .p3d_chains(vec![
            make_canary_p3d_chain(
                "11AS_A",
                seq_a,
                2.0,
                [0.0, 0.0, 0.0],
                vec![zn],
                vec![10, 12],
            ),
            make_canary_p3d_chain(
                "12AS_A",
                seq_a,
                1.5,
                [0.0, 5.2, 0.0],
                vec![zn, amp],
                vec![10, 12, 20],
            ),
            make_canary_p3d_chain("22BB_A", &seq_b, 1.8, [12.0, 0.0, 0.0], vec![zn], vec![15]),
        ])
        .build();
    (svc, seq_a, seq_b)
}

#[test]
fn canary_p0_6_homomer_symmetry_and_a2b2_hetero_fusion_separation() {
    let (svc, seq_a, seq_b) = make_homomer_symmetry_fixture();
    let rep_ab = audit_fasta(&svc, &format!(">11AS_A\n{seq_a}\n>12AS_A\n{seq_a}\n"));
    let rep_ba = audit_fasta(&svc, &format!(">12AS_A\n{seq_a}\n>11AS_A\n{seq_a}\n"));
    assert_eq!(
        (
            rep_ab.chains[0].identical_to_chain_id,
            rep_ab.chains[1].identical_to_chain_id
        ),
        (None, Some(1))
    );
    assert!(rep_ab.chains[1].surface_audit.is_none());
    assert_eq!(
        rep_ab.chains[0].surface_audit,
        rep_ab.resolve_chain(2).expect("#2").surface_audit
    );
    assert_eq!(
        rep_ab.chains[0].cofactors,
        rep_ab.resolve_chain(2).expect("#2").cofactors
    );
    assert_eq!(
        rep_ab.chains[0].surface_audit,
        rep_ba.chains[0].surface_audit
    );
    assert_eq!(rep_ab.chains[0].cofactors, rep_ba.chains[0].cofactors);

    let rep_a2b2 = audit_fasta(
        &svc,
        &format!(">A1\n{seq_a}\n>B1\n{seq_b}\n>A2\n{seq_a}\n>B2\n{seq_b}\n"),
    );
    assert_eq!(
        (
            rep_a2b2.chains[2].identical_to_chain_id,
            rep_a2b2.chains[3].identical_to_chain_id
        ),
        (Some(1), Some(2))
    );
    assert_eq!(
        rep_a2b2.chains[0].surface_audit,
        rep_a2b2.resolve_chain(3).expect("#3").surface_audit
    );
    assert_eq!(
        rep_a2b2.chains[1].surface_audit,
        rep_a2b2.resolve_chain(4).expect("#4").surface_audit
    );

    let rep_hf = audit_fasta(
        &svc,
        &format!(
            ">MBP_A\n{}{seq_a}\n>BARE_A\n{seq_a}\n",
            builtin_mbp_prefix()
        ),
    );
    assert_eq!(
        (
            rep_hf.chains[0].identical_to_chain_id,
            rep_hf.chains[1].identical_to_chain_id
        ),
        (None, None)
    );
    assert_ne!(rep_hf.chains[0].seq_len, rep_hf.chains[1].seq_len);
}

#[test]
fn canary_wire_adt_types_and_complex_chain_ids() {
    let diag = TestDiagnosticItem {
        kind: super::TestFindingKind::Conflict,
        category: ConstructDiagnosticCategory::TopologyAndIntent,
        chain_id: None,
        chain_ids: vec![1, 3],
        chain_header: None,
        span: Some(cspan(1, 50)),
        spans: vec![cspan(1, 50)],
        code: TestDiagCode::Conflict(AuditConflictCode::MultimerCompartmentConflict),
        message: "Compartment conflict".to_owned(),
        action_kind: Some(DiagnosticActionKind::StripSignal),
        action_payload: Some("25:50".to_owned()),
        posterior_probability: None,
        evidence_terms: Vec::new(),
    };
    assert_eq!(diag.code.as_str(), "MULTIMER_COMPARTMENT_CONFLICT");
    assert_eq!(
        diag.action_kind.map(DiagnosticActionKind::as_str),
        Some("strip_signal")
    );
    assert_eq!(diag.chain_ids, vec![1, 3]);
}

fn make_test_template_hit(
    acc: &str,
    cov_q: u8,
    pct_id: u8,
    aln_len: u32,
    bit_score: f32,
    tm: f32,
    span_len: u16,
) -> pvault_storage::p3d::P3dStructuralSearchHitDto {
    let end_u16 = u16::try_from(aln_len.max(1)).expect("aln_len");
    pvault_storage::p3d::P3dStructuralSearchHitDto {
        secondary_accession: None,
        description: String::new(),
        tax_id: Some(9606),
        mean_b_factor: Some(20.0),
        license: "CC0-1.0".to_owned(),
        alignment_score: 50,
        bit_score,
        e_value: 1e-3,
        pct_id_1d: pct_id,
        pct_id_3di: 20,
        cov_query: cov_q,
        cov_target: 10,
        query_span: cspan(1, end_u16),
        target_span: pvault_core::types::ModelAtomSpan1::from_raw_1based(1, end_u16)
            .expect("tspan"),
        aln_len,
        matches_1d: 10,
        mismatches_1d: 10,
        cigar: String::new(),
        tm_score: Some(tm),
        tm_score_query: None,
        superposed_rmsd_angstroms: Some(3.5),
        lddt: Some(0.5),
        fold_similarity_class: Some(pvault_3d::FoldSimilarityClass::from_tm_score(tm)),
        ..make_pdb_hit(1, acc, span_len)
    }
}

#[test]
fn canary_p0_1_template_bit_score_floor_and_no_spurious_multimer_cocomplex() {
    use pvault_query::service::colabfold::{min_template_hit_bit_score, passes_template_hit_gate};

    let spurious_6xre = make_test_template_hit("6XRE_A", 25, 18, 35, 18.0, 0.22, 1467);
    assert!(
        min_template_hit_bit_score(&spurious_6xre) >= 30.0
            && !passes_template_hit_gate(&spurious_6xre)
    );
    assert!(passes_template_hit_gate(&make_test_template_hit(
        "1N8Z_A", 45, 22, 90, 52.0, 0.62, 214
    )));
    assert!(passes_template_hit_gate(&make_test_template_hit(
        "1INS_A", 90, 85, 18, 34.0, 0.70, 21
    )));

    let p53_like = concat!(
        "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP",
        "DEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAK"
    );
    let gfp = egfp_core();
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_Fam", "GFP", gfp)
        .build();
    let mono_rep = audit_fasta(&svc, &format!(">P53\n{p53_like}\n"));
    let multi_rep = audit_fasta(
        &svc,
        &format!(">P53\n{p53_like}\n>GFP\n{gfp}\n>SYUA\n{SYUA_HUMAN_WT}\n"),
    );
    assert!(multi_rep.shared_pdb_assemblies.is_empty());

    let p53_finding_codes =
        |rep: &ConstructAuditReportDto| -> std::collections::BTreeSet<&'static str> {
            rep.conflicts
                .iter()
                .filter(|c| c.chain_id == Some(1) || c.chain_ids.as_slice() == [1])
                .map(|c| c.code.as_str())
                .chain(
                    rep.observations
                        .iter()
                        .filter(|o| o.chain_id == Some(1) || o.chain_ids.as_slice() == [1])
                        .map(|o| o.code.as_str()),
                )
                .collect()
        };
    let multi_codes = p53_finding_codes(&multi_rep);
    for code in p53_finding_codes(&mono_rep) {
        assert!(
            multi_codes.contains(code),
            "unrelated chains suppressed P53 finding {code}"
        );
    }
}

#[test]
fn canary_p0_2_and_p1_2_fitness_lockstep_and_wt_conservative_demotion() {
    let wt_base = "MKTAYIAKQHVALKQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ";
    assert_eq!(
        (wt_base.as_bytes()[9], wt_base.as_bytes()[10]),
        (b'H', b'V')
    );
    let mut sto =
        format!("# STOCKHOLM 1.0\n#=GF ID Cah2Fam\n#=GF AC PF99018.1\nCAH2_00 {wt_base}\n");
    let alts = *b"AEKDSTQNRG";
    for i in 1..60 {
        let mut seq = wt_base.as_bytes().to_vec();
        for k in 0..18 {
            let pos = 18 + ((i * 11 + k * 5 + (i / 3) * 3) % (wt_base.len() - 18));
            seq[pos] = alts[(i * 3 + k * 7) % alts.len()];
        }
        let _ = writeln!(sto, "CAH2_{i:02} {}", String::from_utf8(seq).expect("utf8"));
    }
    sto.push_str("//\n");
    let svc = open_sto_vault(&sto);

    // 1. P0-2: Active-site knockout H10A with pinned cluster_id stays Destabilizing + "Parent-anchored"
    let h10a_fasta = format!(">CAH2_H10A\n{}\n", mutate_ascii(wt_base, &[(9, b'A')]));
    let mut q_anchored = ConstructAuditQuery::new(&h10a_fasta);
    q_anchored.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep_anchored = svc.audit_construct(&q_anchored).expect("anchored H10A");
    assert_eq!(
        rep_anchored.chains[0]
            .construct_fitness
            .as_ref()
            .and_then(|f| f.effect_class),
        Some(MutationalEffectClass::EvolutionarilyIntolerant)
    );
    let anch_diags = rep_anchored.all_diagnostics();
    let fit_diag = find_code(
        &anch_diags,
        AuditObservationCode::EvolutionaryFitnessDestabilizing,
    )
    .expect("fitness destab");
    assert!(
        fit_diag.message.contains("Parent-anchored"),
        "{}",
        fit_diag.message
    );
}

#[test]
fn canary_p0_2_and_p2_1_reference_anchor_prose() {
    use pvault_core::epistasis::ConstructFitnessSummary;

    let chain = make_minimal_chain_dto(&parse_res(
        "MKTAYIAKQHVALKQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ",
    ));
    let emit_clade = |clade: CladeEvalOutcome, fitness: FitnessEvalOutcome| {
        TestDiagFixtureSpec::new(&chain)
            .clade(clade)
            .fitness(fitness)
            .surface_cys(SurfaceCysEval::Skipped)
            .emit()
    };

    let clade = CladeEvalOutcome::Audited {
        cluster_homologs: 20,
        neff: 12.0,
        aligned_pct_id: 95.0,
        aligned_span: None,
        unaudited_segments: Vec::new(),
        tradeoff_signal: TradeoffConservationSignal::None,
    };
    let clade_fitness = FitnessEvalOutcome::AbstainedLowCoverage {
        aligned_cov_pct: 60.8,
        reference: crate::chain_eval::ReferenceAnchor::MatchedClusterMember {
            member_acc: Some("UniRef100_P04637".to_owned()),
            centroid_acc: Some("UniRef100_Q99999".to_owned()),
            explicit_cluster: false,
        },
    };
    let diags = emit_clade(clade, clade_fitness);
    let cov_diag = find_code(&diags, AuditSkippedCode::EpistasisFitnessSkipped).expect("low cov");
    assert!(
        cov_diag
            .message
            .contains("cluster centroid 'UniRef100_Q99999' (matched member 'UniRef100_P04637')")
            && !cov_diag
                .message
                .contains("cluster centroid 'UniRef100_P04637'"),
        "{}",
        cov_diag.message
    );

    let unanchored_clade = CladeEvalOutcome::Audited {
        cluster_homologs: 20,
        neff: 12.0,
        aligned_pct_id: 98.0,
        aligned_span: None,
        unaudited_segments: Vec::new(),
        tradeoff_signal: TradeoffConservationSignal::None,
    };
    let unanchored_fitness = FitnessEvalOutcome::scored_from_summary_with_anchor(
        ConstructFitnessSummary {
            mutated_positions: 1,
            delta_e_indep: -4.2,
            delta_e_total: -4.2,
            effect_class: Some(MutationalEffectClass::EvolutionarilyIntolerant),
            reference_accession: Some("CAH2_00".to_owned()),
            reference_pct_id: 98.0,
            ..ConstructFitnessSummary::default()
        },
        crate::chain_eval::ReferenceAnchor::AutoClusterCentroid {
            centroid_acc: Some("CAH2_00".to_owned()),
        },
    );
    let unanchored_diags = emit_clade(unanchored_clade, unanchored_fitness);
    let unanch_fit = find_code(
        &unanchored_diags,
        AuditObservationCode::EvolutionaryFitnessDestabilizing,
    )
    .expect("unanch");
    assert!(
        !unanch_fit.message.contains("Parent-anchored"),
        "{}",
        unanch_fit.message
    );
}

fn build_chimeric_p3d_canary_service(
    dir: &std::path::Path,
    query_60: &str,
) -> VaultService<LocalMmapStorage> {
    use pvault_core::types::{REF_SEG_FLAG_PRIMARY_ACC, RawRefSeqSegment};

    let chimeric_100 = format!("{query_60}AEAAAKAEAAAKAEAAAKAEAAAKAEAAAKAEAAAKAEAA");
    let mut raw_chain = TestP3dChainSpec::new("6HUT_A", &chimeric_100)
        .secondary("P42212")
        .description("Chimeric GFP-cytochrome fusion")
        .tax_id(6100)
        .resolution(1.8)
        .geometry(TestBackboneGeometry::IdealHelix)
        .build();
    raw_chain.bound_cofactors = vec![CofactorCode::from_ascii_const(b"HEM")];
    raw_chain.cofactor_contact_positions = vec![72, 73, 74, 75, 76, 77];
    let mk_seg = |acc: &str, s: u16, e: u16, re: u16, flags: u8| RawRefSeqSegment {
        ref_accession: RawRefSeqSegment::encode_ref_accession(acc).expect(acc),
        chain_atom_start: s,
        chain_atom_end: e,
        ref_start_1based: 1,
        ref_end_1based: re,
        flags,
        reserved: [0; 7],
    };
    let prepared = StructureVaultWriter::prepare_chain_input(raw_chain)
        .expect("prepare chimeric")
        .with_ref_segments(vec![
            mk_seg("P42212", 0, 60, 60, REF_SEG_FLAG_PRIMARY_ACC),
            mk_seg("P99999", 60, 100, 40, 0),
        ]);
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID GfpChim\nP42212 {query_60}\n//\n");
    let vr = open_custom_vault(
        &dir.join("chim.pvault"),
        VaultWriter::new(TopologyMode::Monolithic),
        &sto,
        |_| {},
    );
    let p3d_path = dir.join("chim.p3d");
    let mut pw = StructureVaultWriter::new();
    pw.add_prepared_chain(prepared).expect("add prepared");
    pw.finish(&p3d_path).expect("finish p3d");
    let pr = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    VaultService::new(vr).with_structure_vault(pr)
}

#[test]
fn canary_p1_1_chimeric_pv3dref1_cofactor_isolation() {
    let query_60 = "MDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTGGEDGS";
    assert_eq!(query_60.len(), 60);
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_chimeric_p3d_canary_service(tmp.path(), query_60);

    let rep_full = audit_fasta(&svc, &format!(">WT_GFP60\n{query_60}\n"));
    assert!(
        !rep_full.chains[0]
            .cofactors
            .iter()
            .any(|c| c.label.contains("HEM") || c.label.to_ascii_lowercase().contains("heme"))
    );
}

#[test]
fn ha15_crystallographic_gtp_retains_non_gbox_pocket_without_asymmetric_gtpase_regex_veto() {
    let gtp = CofactorCode::from_ascii_const(b"GTP");
    // Human TG2-like non-G-box GTP-binding enzyme (no P-loop GxxxxGKS/T or NKxD) AND canonical H-Ras.
    let non_gbox_gtp = "MDKKYSIGLDIGTNSVGWAVITDEYKVPSKKFKVLGNTDRHSIKKNLIGALLFDSGETAEATRLKRTARRRYTRRKNRICYLQEIFSNEM";
    let gtpase = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSF";

    for (label, id, p3d_acc, seq, res_a, pocket) in [
        (
            "TG2_LIKE_NON_GBOX",
            "TG2L",
            "4PYG_A",
            non_gbox_gtp,
            2.0,
            vec![15, 16, 17, 18, 19, 20],
        ),
        (
            "HRAS_WT",
            "HRAS",
            "5P21_A",
            gtpase,
            1.5,
            vec![10, 11, 12, 13, 14, 15, 16],
        ),
    ] {
        let svc = TestVaultBuilder::new()
            .single_seq_cluster(&format!("{id}_Fam"), id, seq)
            .p3d_chain(make_canary_p3d_chain(
                p3d_acc,
                seq,
                res_a,
                [0.0, 0.0, 0.0],
                vec![gtp],
                pocket,
            ))
            .build();
        let rep = audit_fasta(&svc, &format!(">{label}\n{seq}\n"));
        assert!(
            rep.chains[0]
                .cofactors
                .iter()
                .any(|c| c.label.contains("GTP")),
            "{label} with conserved crystallographic GTP pocket must retain GTP"
        );
    }
}

// =============================================================================
// Terminal Architecture & Tag Cassette Outcome
// =============================================================================

fn term_arch_stub_chain(seq_len: usize) -> ChainViabilityDto {
    let mut ch = default_stub_chain("HIS_LYSC", seq_len);
    ch.has_signal_peptide = true;
    ch.signal_peptide_cleavage_pos = Some(cpos(25));
    ch
}

#[test]
fn misordered_sp_clamps_unclamped_tag_span_to_cleavage_pos() {
    fn build_arch(
        ch: &ChainViabilityDto,
        secreted: AuditPolicyContext,
        resolved_sp: ResolvedSignalPeptide,
    ) -> TerminalArchitecture<'_> {
        TerminalArchitecture::from_chain(ch, secreted, resolved_sp)
    }
    let mut chain = term_arch_stub_chain(154);
    chain.cleavage_profile = Some(CleavageMatureProfileDto {
        detected_tags: vec![DetectedTerminalTagDto {
            kind: TerminalTagKind::SignalPeptide,
            terminus: TagTerminus::NTerm,
            span: cspan(8, 29),
        }],
        ..CleavageMatureProfileDto::default()
    });
    let resolved_sp = ResolvedSignalPeptide::from_cleavage_pos(Some(cpos(25)));
    let secreted = AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted);
    let expected_misordered = SignalPeptideOrderStatus::MisorderedBehindTag {
        leading_tag_span: cspan(1, 7),
        sp_span: cspan(8, 25),
        cleavage_competence: crate::terminal_arch::SpCleavageCompetence::Cleavable,
    };

    let arch = build_arch(&chain, secreted, resolved_sp);
    assert_eq!(arch.signal_peptide, expected_misordered);
    let mut diags = DiagnosticSink::new();
    crate::diagnostics::append_signal_peptide_diagnostics(
        &chain,
        &arch,
        crate::chain_eval::biology::CompartmentHintFlags::NONE,
        None,
        crate::diagnostics::PvTopoLeaderEvidence::Unavailable,
        &mut diags,
    );
    let flat_diags = flatten_check_emissions(&diags.into_emissions(), std::slice::from_ref(&chain));
    let diag = find_code(
        &flat_diags,
        AuditConflictCode::MisorderedTagBeforeSignalPeptide,
    )
    .expect("misordered");
    assert_eq!(
        (diag.action_kind, diag.action_payload.as_deref()),
        (Some(DiagnosticActionKind::StripSignal), Some("26:154"))
    );

    chain.cleavage_profile = None;
    assert_eq!(
        build_arch(&chain, secreted, resolved_sp).signal_peptide,
        SignalPeptideOrderStatus::NativeLeading {
            span: cspan(1, 25),
            cleavage_competence: crate::terminal_arch::SpCleavageCompetence::Cleavable,
        }
    );
}

#[test]
fn tag_cassette_outcome_filters_signal_peptides_and_classifies_all_states() {
    let mk_tag = |kind, terminus, s, e| DetectedTerminalTagDto {
        kind,
        terminus,
        span: cspan(s, e),
    };
    let sp_tag = mk_tag(TerminalTagKind::SignalPeptide, TagTerminus::NTerm, 1, 20);
    let his_n = mk_tag(TerminalTagKind::HisTag, TagTerminus::NTerm, 1, 8);
    let his_c = mk_tag(TerminalTagKind::HisTag, TagTerminus::CTerm, 120, 125);
    let mk_cp = |tags: Vec<DetectedTerminalTagDto>,
                 n_site: Option<&str>,
                 c_site: Option<&str>,
                 blocked: Vec<BlockedProteaseSiteDto>| {
        CleavageMatureProfileDto {
            detected_tags: tags,
            n_protease_site: n_site.map(str::to_owned),
            c_protease_site: c_site.map(str::to_owned),
            blocked_protease_sites: blocked,
            ..CleavageMatureProfileDto::default()
        }
    };

    assert_eq!(
        TagCassetteOutcome::from_cleavage_profile(&mk_cp(
            vec![sp_tag],
            Some("Signal peptidase I"),
            None,
            vec![]
        )),
        TagCassetteOutcome::NoSyntheticTags
    );
    assert_eq!(
        TagCassetteOutcome::from_cleavage_profile(&mk_cp(vec![sp_tag], None, None, vec![])),
        TagCassetteOutcome::NoSyntheticTags
    );
    assert_eq!(
        TagCassetteOutcome::from_cleavage_profile(&mk_cp(
            vec![sp_tag, his_c],
            Some("Signal peptidase I"),
            None,
            vec![]
        )),
        TagCassetteOutcome::RetainedSyntheticTag {
            synthetic_tags: vec![his_c]
        }
    );
    // SP on N-term + synthetic protease on C-term must classify as CleavableSyntheticTag
    // (filtering "Signal peptidase I" strictly on n_protease_site, INV-AUDIT-PROTEASE-TERM-SPLIT-3).
    assert_eq!(
        TagCassetteOutcome::from_cleavage_profile(&mk_cp(
            vec![sp_tag, his_c],
            Some("Signal peptidase I"),
            Some("TEV (ENLYFQ↓X)"),
            vec![]
        )),
        TagCassetteOutcome::CleavableSyntheticTag {
            synthetic_tags: vec![his_c],
            protease_site: "C-term TEV (ENLYFQ↓X)".to_owned()
        }
    );
    assert_eq!(
        TagCassetteOutcome::from_cleavage_profile(&mk_cp(vec![his_n], None, None, vec![])),
        TagCassetteOutcome::RetainedSyntheticTag {
            synthetic_tags: vec![his_n]
        }
    );
    assert_eq!(
        TagCassetteOutcome::from_cleavage_profile(&mk_cp(
            vec![his_n],
            Some("TEV (ENLYFQ↓X)"),
            None,
            vec![]
        )),
        TagCassetteOutcome::CleavableSyntheticTag {
            synthetic_tags: vec![his_n],
            protease_site: "TEV (ENLYFQ↓X)".to_owned()
        }
    );
    let blocked_site = BlockedProteaseSiteDto {
        label: "TEV (ENLYFQ↓X)".to_owned(),
        terminus: TagTerminus::NTerm,
        motif_span: cspan(9, 14),
        p1_prime: Residue::P,
    };
    assert_eq!(
        TagCassetteOutcome::from_cleavage_profile(&mk_cp(
            vec![his_n, sp_tag],
            None,
            Some("HRV-3C (LEVLFQ↓GP)"),
            vec![blocked_site.clone()]
        )),
        TagCassetteOutcome::BlockedCleavageTag {
            synthetic_tags: vec![his_n],
            blocked_sites: vec![blocked_site]
        }
    );
}

#[test]
fn factor_xa_p1_prime_arg_and_pro_block_cleanly_and_disambiguate_from_hrv3c_rp() {
    let gfp = egfp_core();
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_Fam", "GFP", gfp)
        .build();

    // N-term IEGR|P, IDGR|P, IEGR|R, IDGR|R must all block (not cleave) with accurate prose
    for (tag, motif, p1, expected_substr) in [
        (
            "FXA_IEGR_P",
            "IEGR",
            Residue::P,
            "sterically blocked by 'P'",
        ),
        (
            "FXA_IDGR_P",
            "IDGR",
            Residue::P,
            "sterically blocked by 'P'",
        ),
        ("FXA_IEGR_R", "IEGR", Residue::R, "MEROPS S01.216"),
        ("FXA_IDGR_R", "IDGR", Residue::R, "MEROPS S01.216"),
    ] {
        let p1_ch = p1.to_char();
        let rep = audit_fasta(&svc, &format!(">{tag}\nMHHHHHHGGS{motif}{p1_ch}{gfp}\n"));
        let cp = rep.chains[0].cp();
        assert!(!cp.has_any_protease_site(), "{tag} must not cleave");
        assert_eq!(cp.blocked_protease_sites.len(), 1, "{tag} blocked site");
        assert_eq!(cp.blocked_protease_sites[0].p1_prime, p1, "{tag} p1'");
        assert_eq!(
            cp.blocked_protease_sites[0].label, "Factor Xa (IEGR↓X)",
            "{tag} label"
        );
        let diags = rep.all_diagnostics();
        let diag = find_code(&diags, AuditConflictCode::BlockedProteaseCleavageSite)
            .unwrap_or_else(|| panic!("{tag} must emit BLOCKED_PROTEASE_CLEAVAGE_SITE"));
        assert_eq!(diag.kind, super::TestFindingKind::Conflict);
        assert!(
            diag.message.contains(expected_substr),
            "{tag}: unexpected message '{}'",
            diag.message
        );
        assert!(
            !diag.message.contains("Cordingley"),
            "{tag}: must not emit HRV-3C prose: '{}'",
            diag.message
        );
    }

    // Factor Xa with non-blocking P1' (IEGR|A and IDGR|G) cleaves cleanly
    for (tag, motif, p1_ch) in [("FXA_IEGR_A", "IEGR", 'A'), ("FXA_IDGR_G", "IDGR", 'G')] {
        let rep = audit_fasta(&svc, &format!(">{tag}\nMHHHHHHGGS{motif}{p1_ch}{gfp}\n"));
        let cp = rep.chains[0].cp();
        assert_eq!(
            cp.n_protease_site.as_deref(),
            Some("Factor Xa (IEGR↓X)"),
            "{tag} must cleave"
        );
        assert!(cp.blocked_protease_sites.is_empty(), "{tag} not blocked");
    }

    // C-term IEGR|R followed by His6 also blocks
    let rep_c = audit_fasta(&svc, &format!(">C_FXA_R\n{gfp}GGSIEGRRHHHHHH\n"));
    let cp_c = rep_c.chains[0].cp();
    assert!(!cp_c.has_any_protease_site());
    assert_eq!(cp_c.blocked_protease_sites.len(), 1);
    assert_eq!(cp_c.blocked_protease_sites[0].p1_prime, Residue::R);
    assert_eq!(cp_c.blocked_protease_sites[0].terminus, TagTerminus::CTerm);

    // HRV-3C LEVLFQ|RP (p1_prime == R, p2_prime == P) must still emit Cordingley HRV-3C prose
    let rep_hrv_rp = audit_fasta(&svc, &format!(">HRV_RP\nMHHHHHHGGSLEVLFQRP{gfp}\n"));
    let hrv_diags = rep_hrv_rp.all_diagnostics();
    let hrv_diag = find_code(&hrv_diags, AuditConflictCode::BlockedProteaseCleavageSite)
        .expect("HRV-3C LEVLFQ|RP must block");
    assert!(
        hrv_diag.message.contains("Cordingley") && hrv_diag.message.contains("'RP'"),
        "unexpected HRV-3C RP message: {}",
        hrv_diag.message
    );
}

const CANONICAL_LEADER_MATRIX_CARGO: &str = concat!(
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    "AEVKLKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAF"
);

const CANONICAL_LEADER_MATRIX: [(
    &str,
    &str,
    pvault_core::biophysics::ExpressionLeaderKind,
    u16,
); 9] = [
    (
        "pelB",
        "MKYLLPTAAAGLLLLAAQPAMA",
        pvault_core::biophysics::ExpressionLeaderKind::PelB,
        22,
    ),
    (
        "OmpA",
        "MKKTAIAIAVALAGFATVAQA",
        pvault_core::biophysics::ExpressionLeaderKind::OmpA,
        21,
    ),
    (
        "IgK",
        "METDTLLLWVLLLWVPGSTG",
        pvault_core::biophysics::ExpressionLeaderKind::IgK,
        20,
    ),
    (
        "gp67",
        "MLLVNQSHQGFNKEHTSKMVSAIVLYVLLAAAAHSAFA",
        pvault_core::biophysics::ExpressionLeaderKind::Gp67,
        38,
    ),
    (
        "melittin",
        "MKFLVNVALVFMVVYISYIYA",
        pvault_core::biophysics::ExpressionLeaderKind::HoneybeeMelittin,
        21,
    ),
    (
        "MFa_Kex2_85",
        "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKR",
        pvault_core::biophysics::ExpressionLeaderKind::YeastMfAlphaPrepro,
        85,
    ),
    (
        "MFa_Kex2_Ste13_89",
        "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKREAEA",
        pvault_core::biophysics::ExpressionLeaderKind::YeastMfAlphaPrepro,
        89,
    ),
    (
        "CD33",
        "MPLLLLLPLLWAGALA",
        pvault_core::biophysics::ExpressionLeaderKind::Cd33,
        16,
    ),
    (
        "IL2",
        "MYRMQLLSCIALSLALVTNS",
        pvault_core::biophysics::ExpressionLeaderKind::Il2,
        20,
    ),
];

#[test]
fn exhaustive_8_canonical_leaders_by_5_hosts_by_3_intents_matrix() {
    const HOSTS: [Option<ExpressionHost>; 5] = [
        None,
        Some(ExpressionHost::EColi),
        Some(ExpressionHost::Mammalian),
        Some(ExpressionHost::Insect),
        Some(ExpressionHost::Yeast),
    ];
    const INTENTS: [ConstructCompartmentIntent; 3] = [
        ConstructCompartmentIntent::Cytosolic,
        ConstructCompartmentIntent::Secreted,
        ConstructCompartmentIntent::Membrane,
    ];

    let svc = TestVaultBuilder::new()
        .single_seq_cluster("Clean_Fam", "CLN", CANONICAL_LEADER_MATRIX_CARGO)
        .build();

    for (name, leader_seq, expected_kind, _expected_end) in CANONICAL_LEADER_MATRIX {
        let fasta = format!(">{name}_cargo\n{leader_seq}{CANONICAL_LEADER_MATRIX_CARGO}\n");
        for host in HOSTS {
            for intent in INTENTS {
                let mut q = ConstructAuditQuery::new(&fasta);
                q.intent = intent;
                q.host = host;
                let rep = svc
                    .audit_construct(&q)
                    .expect("audit leader x host x intent");
                let cp = rep.chains[0].cp();
                assert_eq!(
                    cp.canonical_leader,
                    Some(expected_kind),
                    "{name} ({host:?}, {intent:?}) canonical_leader"
                );
                let diags = rep.all_diagnostics();
                let is_mismatched = host.is_some_and(|h| h != expected_kind.expected_host());
                if intent == ConstructCompartmentIntent::Cytosolic {
                    assert_has_code(
                        &diags,
                        AuditConflictCode::SignalPeptideInCytosolic,
                        &format!("{name}/{host:?}/cytosolic"),
                    );
                    if is_mismatched {
                        assert_has_code(
                            &diags,
                            AuditConflictCode::HostExpressionIncompatibility,
                            &format!("{name}/{host:?}/cytosolic mismatch"),
                        );
                    } else {
                        assert_no_code(
                            &diags,
                            AuditConflictCode::HostExpressionIncompatibility,
                            &format!("{name}/{host:?}/cytosolic compatible"),
                        );
                    }
                } else if is_mismatched {
                    assert_has_code(
                        &diags,
                        AuditConflictCode::HostExpressionIncompatibility,
                        &format!("{name}/{host:?}/{intent:?} mismatch"),
                    );
                } else {
                    assert!(rep.chains[0].has_signal_peptide);
                    assert_no_code(
                        &diags,
                        AuditConflictCode::HostExpressionIncompatibility,
                        &format!("{name}/{host:?}/{intent:?} compatible"),
                    );
                }

                // INV-W14B-HOST-LEADER-NO-CLEAVE-4: host-incompatible canonical leaders withhold
                // SP cleavage completely (`n_protease_site == None && cleavage_pos == None`),
                // while compatible leaders report their canonical mechanism (Kex2/Ste13 for MFα).
                if intent != ConstructCompartmentIntent::Cytosolic {
                    if is_mismatched {
                        assert!(
                            cp.n_protease_site.is_none() && cp.cleavage_pos.is_none(),
                            "{name} ({host:?}, {intent:?}) mismatched leader must NOT cleave (got site={:?}, pos={:?})",
                            cp.n_protease_site,
                            cp.cleavage_pos
                        );
                    } else {
                        assert_eq!(
                            cp.n_protease_site.as_deref(),
                            Some(expected_kind.cleavage_mechanism_label()),
                            "{name} ({host:?}, {intent:?}) cleavage mechanism label"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn misordered_and_native_mf_alpha_kex2_label() {
    const CLEAN_CARGO: &str = concat!(
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
        "AEVKLKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAF"
    );
    const MFA: &str =
        "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKREAEA";

    let svc = TestVaultBuilder::new()
        .single_seq_cluster("Clean_Fam", "CLN", CLEAN_CARGO)
        .build();

    // Misordered His6-MFα under e_coli + Secreted emits MisorderedTagBeforeSignalPeptide
    let misordered_fasta = format!(">HIS6_MFA\nMGSSHHHHHHSSG{MFA}{CLEAN_CARGO}\n");
    let mut q_mis = ConstructAuditQuery::new(&misordered_fasta);
    q_mis.intent = ConstructCompartmentIntent::Secreted;
    q_mis.host = Some(ExpressionHost::EColi);
    let rep_mis = svc.audit_construct(&q_mis).expect("misordered MFα");
    assert_has_code(
        &rep_mis.all_diagnostics(),
        AuditConflictCode::MisorderedTagBeforeSignalPeptide,
        "misordered_mfa",
    );

    // Native S. cerevisiae MFα1 (WHWLQLKPGQPMY) reports Kex2 / Ste13 (trans-Golgi) under
    // compatible Yeast or omitted host; under incompatible E. coli (`INV-W14B-HOST-LEADER-NO-CLEAVE-4`),
    // eukaryotic MFα1 cleavage is withheld and HOST_EXPRESSION_INCOMPATIBILITY is emitted.
    let native_mfa1 = format!("{MFA}WHWLQLKPGQPMYKR{CLEAN_CARGO}");
    for host in [Some(ExpressionHost::Yeast), None] {
        let fasta = format!(">NATIVE_MFA1\n{native_mfa1}\n");
        let mut q = ConstructAuditQuery::new(&fasta);
        q.intent = ConstructCompartmentIntent::Secreted;
        q.host = host;
        let rep = svc.audit_construct(&q).expect("native MFα1");
        assert_eq!(
            rep.chains[0].cp().n_protease_site.as_deref(),
            Some("Kex2 / Ste13 (trans-Golgi)")
        );
    }
    let fasta_ecoli = format!(">NATIVE_MFA1\n{native_mfa1}\n");
    let mut q_ecoli = ConstructAuditQuery::new(&fasta_ecoli);
    q_ecoli.intent = ConstructCompartmentIntent::Secreted;
    q_ecoli.host = Some(ExpressionHost::EColi);
    let rep_ecoli = svc.audit_construct(&q_ecoli).expect("native MFα1 e_coli");
    assert_eq!(rep_ecoli.chains[0].cp().n_protease_site, None);
    assert!(rep_ecoli.has_conflict_code(AuditConflictCode::HostExpressionIncompatibility));
}

fn build_req4_mito_test_fixture() -> (String, String, TestVaultHandle) {
    let gpx4_mtp_leader = "MSLGRLCRLLKPALLCGALAAPGLAGT";
    let gpx4_mature_core = concat!(
        "CASRDDWRCARSMHEFSAKDIDGHMVNLDKYRGFVCIVTNVASQUGKTEVNYTQLVDLHARYAECGLRILAFPCNQF",
        "GKQEPGSNEEIKEFAAGYNVKFDMFSKICVNGDDAHPLWKWMKIQPKGKGILGNAIKWNFTKFLIDKNGCVVKRYGPM",
        "EEPLVIEKDLPHYF"
    )
    .replace('U', "C");
    let gpx4_mtp_full = format!("{gpx4_mtp_leader}{gpx4_mature_core}");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID GPX4_MITO\n#=GS P36969 DE GPX4 [SUBCELL=cytoplasm, mitochondrion]\nP36969 {gpx4_mtp_full}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID DUAL_SEC\n#=GS DUAL01 DE Dual [SUBCELL=mitochondrion, secreted]\nDUAL01 {gpx4_mtp_full}\n//\n"
    );
    (gpx4_mature_core, gpx4_mtp_full, open_sto_vault(&sto))
}

fn audit_req4_mito(
    svc: &VaultService<LocalMmapStorage>,
    seq: &str,
    intent: ConstructCompartmentIntent,
    host: impl Into<Option<ExpressionHost>>,
    cid: u32,
) -> ConstructAuditReportDto {
    let mut q = ConstructAuditQuery::new(seq);
    q.intent = intent;
    q.host = host.into();
    q.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(cid).expect("cid")));
    svc.audit_construct(&q).expect("audit")
}

#[test]
fn wave5a_req4_mitochondrial_transit_peptide_guard_under_secreted() {
    let (_, gpx4_mtp_full, svc_mito) = build_req4_mito_test_fixture();

    // 1. Native mTP under Secreted: suppresses fabricated SP, keeps intact mature_span, emits Info.
    let rep_sec = audit_req4_mito(
        &svc_mito,
        &gpx4_mtp_full,
        ConstructCompartmentIntent::Secreted,
        None,
        0,
    );
    assert_coherent(&rep_sec, "mito_secreted");
    assert!(
        !rep_sec.chains[0].has_signal_peptide
            && rep_sec.chains[0].signal_peptide_cleavage_pos.is_none()
    );
    assert_eq!(
        rep_sec.chains[0]
            .cp()
            .mature_span
            .map(|s| (s.start_1based(), s.end_1based())),
        Some((1, u16::try_from(gpx4_mtp_full.len()).expect("len")))
    );
    assert_has_code(
        &rep_sec.all_diagnostics(),
        AuditObservationCode::OrganelleLeaderCleavageWithheld,
        "mito_secreted",
    );

    // 2. Cytosolic also suppresses fabricated Sec/SPI on pure mitochondrial transit peptides
    //    (shared Stage-1 organelle leader classifier, emitting NON_SEC_SPI_LEADER_SKIPPED instead
    //    of SIGNAL_PEPTIDE_IN_CYTOSOLIC); 3. Dual-compartment ["mitochondrion","secreted"] keeps SP.
    let rep_cyto = audit_req4_mito(
        &svc_mito,
        &gpx4_mtp_full,
        ConstructCompartmentIntent::Cytosolic,
        None,
        0,
    );
    assert!(!rep_cyto.chains[0].has_signal_peptide);
    assert_no_code(
        &rep_cyto.all_diagnostics(),
        AuditConflictCode::SignalPeptideInCytosolic,
        "mito_cytosolic",
    );
    assert_no_code(
        &rep_cyto.all_diagnostics(),
        AuditObservationCode::OrganelleLeaderCleavageWithheld,
        "mito_cytosolic",
    );
    let rep_dual = audit_req4_mito(
        &svc_mito,
        &gpx4_mtp_full,
        ConstructCompartmentIntent::Secreted,
        None,
        1,
    );
    assert!(rep_dual.chains[0].has_signal_peptide);
    assert_no_code(
        &rep_dual.all_diagnostics(),
        AuditObservationCode::OrganelleLeaderCleavageWithheld,
        "dual_secreted",
    );
}

#[test]
fn wave5a_req4_mitochondrial_exogenous_leader_and_bifurcated_fusions() {
    let (gpx4_mature_core, gpx4_mtp_full, svc_mito) = build_req4_mito_test_fixture();

    // 4. Exogenous canonical IgK leader preserves IgK SP.
    let rep_igk = audit_req4_mito(
        &svc_mito,
        &format!("METDTLLLWVLLLWVPGSTG{gpx4_mature_core}"),
        ConstructCompartmentIntent::Secreted,
        None,
        0,
    );
    assert!(
        rep_igk.chains[0].has_signal_peptide
            && rep_igk.chains[0].cp().canonical_leader
                == Some(pvault_core::biophysics::ExpressionLeaderKind::IgK)
    );
    assert_no_code(
        &rep_igk.all_diagnostics(),
        AuditObservationCode::OrganelleLeaderCleavageWithheld,
        "igk_mito_fusion",
    );

    // 5. Bifurcated fusions: MBP-TEV-mTP suppresses cargo SP and emits shifted
    //    ORGANELLE_LEADER_CLEAVAGE_WITHHELD; MalE-MBP-TEV-mTP preserves exogenous MalE SP.
    let rep_mbp = audit_req4_mito(
        &svc_mito,
        &format!("MGSSHHHHHHSSG{CANONICAL_MBP}GGGGSENLYFQG{gpx4_mtp_full}"),
        ConstructCompartmentIntent::Secreted,
        None,
        0,
    );
    assert!(!rep_mbp.chains[0].has_signal_peptide);
    assert_has_code(
        &rep_mbp.all_diagnostics(),
        AuditObservationCode::OrganelleLeaderCleavageWithheld,
        "mbp_tev_mito",
    );
    let rep_male = audit_req4_mito(
        &svc_mito,
        &format!("MKIKTGARILALSALTTMMFSASALA{CANONICAL_MBP}GGGGSENLYFQG{gpx4_mtp_full}"),
        ConstructCompartmentIntent::Secreted,
        ExpressionHost::EColi,
        0,
    );
    assert!(rep_male.chains[0].has_signal_peptide);
    assert_no_code(
        &rep_male.all_diagnostics(),
        AuditObservationCode::OrganelleLeaderCleavageWithheld,
        "male_mbp_tev_mito",
    );
}
