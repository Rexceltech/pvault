//! Pass 1 Holistic 5-Stage Engine SSOT Consolidation (`audit-pass1-engine-ssot`) regression suite.

use super::super::chain_eval::holo_propagate::upsert_cofactor_annotation_canonical;
use super::super::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, CladeEvalOutcome, ComplexStoichiometryKind,
    CropDecision, DomainCompleteness, LinkerEvalOutcome, ReferenceAccessionTier,
    RescueTrackOutcome, SurfaceCysEval,
};
use super::super::coherence::check_report_coherence;
use super::super::diagnostics::{
    AuditDiagnosticCode, AuditedSlice, OneDDiagnosticsContext, OrthologComplexContext,
    emit_slice_diagnostics,
};
use super::super::dto::{CofactorAnnotationDto, CofactorProvenance, ConstructAuditQuery};
use super::super::surface_and_rescue::{ProssRescueAbstention, SerpRescueAbstention};
use super::super::{VaultAuditExt, parse_audit_chains_tolerant};
use super::fixtures::make_minimal_chain_dto;
use pvault_core::biophysics::{
    CleavageEvalOptions, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, ConstructPreFlightStatus, MembraneNTermTopology,
    PredictedSpClampPolicy, SignalPeptideOverride,
    evaluate_cleavage_and_mature_profile_with_options,
    evaluate_target_core_boundary_caps_with_sp_and_clamp, scan_terminal_engineering_cassettes,
};
use pvault_core::epistasis::parse_labeled_construct_sequence_tolerant;
use pvault_core::types::{
    CofactorClass, ConstructSpan1, FrameMaskRef, PolypeptideSlice, Residue, TopologyMode,
};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

const CANONICAL_T4L: &str = concat!(
    "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITK",
    "DEAEKLFNQDVDAAVRGILRNAKLKPVYDSLDAVRRAALINMVFQMGETGVAGFTNSLRM",
    "LQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDAYKNL"
);

const CANONICAL_EGFP: &str = concat!(
    "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
    "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKN",
    "GIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
);

const HUMAN_PREPROINSULIN_P01308: &str = concat!(
    "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAED",
    "LQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN"
);

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn cspan(s: u16, e: u16) -> ConstructSpan1 {
    ConstructSpan1::from_raw_1based(s, e).expect("valid span")
}

fn build_stockholm_service(dir: &std::path::Path, sto: &str) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join("pass1.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    VaultService::new(reader)
}

#[test]
fn pass1_p0_1_blocked_protease_search_cargo_strips_tag_and_marks_p1_prime_scar() {
    let tagged = format!("MGSSHHHHHHENLYFQP{CANONICAL_T4L}");
    let res = parse_res(&tagged);
    let scan = scan_terminal_engineering_cassettes(&res, None);
    let bounds = scan.search_cargo_bounds(&res);
    assert!(bounds.blocked_n_p1_prime_scar);
    assert_eq!(bounds.start, 16);
    assert_eq!(bounds.end, res.len());
    assert_eq!(res[bounds.start], Residue::P);
    assert_eq!(res[bounds.start + 1], Residue::M);

    let native_pm = parse_res(&format!("P{CANONICAL_T4L}"));
    let native_scan = scan_terminal_engineering_cassettes(&native_pm, None);
    assert!(
        !native_scan
            .search_cargo_bounds(&native_pm)
            .blocked_n_p1_prime_scar
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID T4L_Fam\nP00720 {CANONICAL_T4L}\n//\n");
    let svc = build_stockholm_service(tmp.path(), &sto);
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">blocked_t4l\n{tagged}"
        )))
        .expect("audit blocked TEV T4L");
    assert_eq!(rep.chains[0].matched_accession.as_deref(), Some("P00720"));
    assert!(
        rep.all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::BlockedProteaseCleavageSite)
    );
}

#[test]
fn pass1_p0_5_insulin_secreted_sp_junction_preserves_sp_and_no_27_110_crop() {
    let res = parse_res(HUMAN_PREPROINSULIN_P01308);
    let poly = PolypeptideSlice::full_length(&res);
    let sp = SignalPeptideOverride::Curated {
        has_signal_peptide: true,
        cleavage_end: core::num::NonZeroU16::new(24),
    };
    let opts = CleavageEvalOptions {
        sp_override: sp,
        ..CleavageEvalOptions::default()
    };
    let clv = evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Secreted,
        opts,
    );
    let cap = evaluate_target_core_boundary_caps_with_sp_and_clamp(
        poly,
        &clv,
        sp,
        PredictedSpClampPolicy::Unclamped,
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
    let diag = crate::AuditIssueDto::for_complex(
        crate::AuditIssueSeverity::Warning,
        ConstructDiagnosticCategory::ChemicalLiability,
        AuditDiagnosticCode::FeSClusterO2LabileWarn,
        "Fe-S cluster is O2-labile".to_owned(),
    )
    .with_chain_ids(vec![2]);
    assert!(!diag.affects_chain(1));
    assert!(diag.affects_chain(2));
    assert!(!diag.affects_chain(3));

    let single = crate::AuditIssueDto::for_chain(
        1,
        crate::AuditIssueSeverity::Error,
        ConstructDiagnosticCategory::InputValidation,
        None,
        AuditDiagnosticCode::NucleotideLikeSequence,
        "DNA".to_owned(),
    );
    assert!(single.affects_chain(1));
    assert!(!single.affects_chain(2));
}

#[test]
fn pass1_p1_2_pross_and_serp_share_membrane_and_non_globular_abstention() {
    let seq = parse_res(CANONICAL_T4L);
    let mut chain = make_minimal_chain_dto(&seq);
    chain.status = ConstructPreFlightStatus::Pass;

    for (pross_abs, serp_abs, needle) in [
        (
            ProssRescueAbstention::MembraneIntent,
            SerpRescueAbstention::MembraneIntent,
            "Membrane expression intent",
        ),
        (
            ProssRescueAbstention::NonGlobularFold,
            SerpRescueAbstention::NonGlobularFold,
            "non-globular",
        ),
    ] {
        let diags = emit_slice_diagnostics(&AuditedSlice {
            chain: &chain,
            vault_name: Some("uniref30_2601"),
            execution_mode: ChainAuditExecutionMode::FullProtein,
            policy: crate::AuditPolicyContext::new(
                ConstructCompartmentIntent::Membrane,
                pvault_core::biophysics::ExpressionHost::Auto,
                false,
                false,
            ),
            stoichiometry: ComplexStoichiometryKind::Monomer,
            ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
            biology: ChainBiologyClass::default(),
            liability_motifs: &[],
            nglyc_sites: &[],
            selenocysteine_positions: &[],
            raw_membrane_n_term_topology: MembraneNTermTopology::default(),
            quaternary_interface_mask: FrameMaskRef::empty(),
            post_sp_cys_count: 0,
            clade_outcome: &CladeEvalOutcome::NoCluster,
            fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
            pross_outcome: &RescueTrackOutcome::from_optional_abstention(
                Vec::new(),
                Some(pross_abs),
            ),
            serp_outcome: &RescueTrackOutcome::from_optional_abstention(Vec::new(), Some(serp_abs)),
            surface_cys_eval: &SurfaceCysEval::Skipped,
            domain_completeness: DomainCompleteness::NotApplicable,
            linker_eval: &LinkerEvalOutcome::Unannotated,
            crop_decision: &CropDecision::NotNeeded,
            one_d_ctx: OneDDiagnosticsContext::default(),
            slice_kind: crate::diagnostics::SliceKind::FullConstruct,
            pyrrolysine_positions: &[],
            bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
            organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
            suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        });
        let pross_row = diags
            .iter()
            .find(|d| d.code == AuditDiagnosticCode::ProssRescueSkipped)
            .expect("PROSS_RESCUE_SKIPPED");
        assert_eq!(pross_row.severity, ConstructDiagnosticSeverity::Skipped);
        assert!(pross_row.message.contains(needle));
        let serp_row = diags
            .iter()
            .find(|d| d.code == AuditDiagnosticCode::SerpRescueSkipped)
            .expect("SERP_RESCUE_SKIPPED");
        assert_eq!(serp_row.severity, ConstructDiagnosticSeverity::Skipped);
    }
}

#[test]
fn pass1_p1_5_cofactor_binding_span_disjoint_pockets_and_complex_clear() {
    let mut per_chain: Vec<CofactorAnnotationDto> = Vec::new();
    let mg_kinase = CofactorAnnotationDto {
        label: "MG".to_owned(),
        cofactor_class: CofactorClass::FoldingEssentialLigand,
        provenance: CofactorProvenance::PdbHolo,
        verified_3d: true,
        binding_span: Some(cspan(720, 855)),
        chain_ids: Vec::new(),
        bayesian_posterior: None,
    };
    let mg_ecto = CofactorAnnotationDto {
        binding_span: Some(cspan(120, 180)),
        ..mg_kinase.clone()
    };
    upsert_cofactor_annotation_canonical(&mut per_chain, mg_kinase);
    upsert_cofactor_annotation_canonical(&mut per_chain, mg_ecto);
    assert_eq!(per_chain.len(), 2);

    let seq = parse_res(CANONICAL_T4L);
    let mut ch = make_minimal_chain_dto(&seq);
    ch.cofactors = per_chain;
    let mut diags = Vec::new();
    let ch_summary = super::fixtures::summary_from_test_chain(&ch);
    let complex_cofs =
        crate::AuditSvc::<LocalMmapStorage>::collect_complex_cofactors(&[ch_summary], &mut diags);
    assert_eq!(complex_cofs.len(), 1);
    assert_eq!(complex_cofs[0].binding_span, None);
    assert_eq!(complex_cofs[0].chain_ids, vec![1]);
}

#[test]
fn pass1_p1_8_tolerant_batch_empty_dna_unaligned_and_aligned_ranking() {
    let (_, empty_res) =
        parse_labeled_construct_sequence_tolerant(">empty\n", 0).expect("empty ok");
    assert!(empty_res.is_empty());

    let tmp = tempfile::tempdir().expect("tempdir");
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID T4L_Fam\nP00720 {CANONICAL_T4L}\n");
    for i in 1..=16u8 {
        let mut s = CANONICAL_T4L.as_bytes().to_vec();
        s[30 + usize::from(i)] = b'S';
        s[60 + usize::from(i)] = b'T';
        let s_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "T4L_M{i:02} {s_str}");
    }
    sto.push_str("//\n");
    let svc = build_stockholm_service(tmp.path(), &sto);

    let dna_60 = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAGATGGCCATTGTAATGGGCCGC";
    let mut dead_t4l = CANONICAL_T4L.as_bytes().to_vec();
    dead_t4l[10] = b'A';
    let dead_t4l = String::from_utf8(dead_t4l).expect("ascii");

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
    assert!(
        rep.all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::EmptySequence),
        "Leading empty batch entry must emit non-fatal EmptySequence diagnostic"
    );
    let batch = rep.batch_leaderboard.as_ref().expect("batch leaderboard");
    let labels: Vec<&str> = batch.iter().map(|e| e.construct_label.as_str()).collect();
    assert_eq!(labels.len(), 5);
    let gfp_idx = labels
        .iter()
        .position(|&l| l == "gfp_unaligned")
        .expect("gfp");
    let dna_idx = labels.iter().position(|&l| l == "dna_seq").expect("dna");
    let empty_idx = labels
        .iter()
        .position(|&l| l == "empty_first")
        .expect("empty");
    assert!(gfp_idx < dna_idx && dna_idx < empty_idx);
    let dna_entry = &batch[dna_idx];
    assert_eq!(dna_entry.mutated_sites, 0);
    assert!(dna_entry.delta_log_odds.abs() < f32::EPSILON);
    assert!(dna_entry.composite_score.abs() < f32::EPSILON);
    let empty_entry = &batch[empty_idx];
    assert_eq!(empty_entry.mutated_sites, 0);
    assert!(empty_entry.composite_score.abs() < f32::EPSILON);
}

#[test]
fn pass1_p1_9_bare_pet28a_tag_and_short_super_hydrophobic_peptide() {
    let bare_tag = "MGSSHHHHHHSSGLVPRGSH";
    let res = parse_res(bare_tag);
    let clv = evaluate_cleavage_and_mature_profile_with_options(
        PolypeptideSlice::full_length(&res),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    assert!(
        clv.bare_cassette_protease_site
            .as_deref()
            .is_some_and(|s| s.contains("Thrombin"))
    );
    assert_eq!(clv.cleavage_pos, None);

    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID T4L_Fam\nP00720 {CANONICAL_T4L}\n//\n");
    let svc = build_stockholm_service(tmp.path(), &sto);

    let tag_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">pet28a\n{bare_tag}")))
        .expect("audit bare pET28a tag");
    assert!(
        !tag_rep
            .all_diagnostics()
            .iter()
            .any(|d| d.message.contains("no enzymatic cleavage site"))
    );

    let hydro_14 = "MKKLLVVAAIIFFW";
    let hydro_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">hydro14\n{hydro_14}")))
        .expect("audit 14-aa super-hydrophobic peptide");
    assert!(
        !hydro_rep
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::TerminalBoundaryCapPass)
    );
    assert!(hydro_rep.all_diagnostics().iter().any(|d| {
        d.message
            .contains("strongly hydrophobic / aggregation-prone")
    }));

    let junk_40 = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let junk_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">junk40\n{junk_40}")))
        .expect("audit unaligned 40-aa");
    assert_eq!(junk_rep.chains[0].cluster_id, None);
    assert_eq!(junk_rep.chains[0].matched_accession, None);

    assert!(check_report_coherence(&tag_rep).is_empty());
    assert!(check_report_coherence(&hydro_rep).is_empty());
    assert!(check_report_coherence(&junk_rep).is_empty());
}

#[test]
fn pass1_p1_9_parse_audit_chains_short_circuit_omits_biophysical_sub_audits() {
    let parsed =
        parse_audit_chains_tolerant(">tiny\nA\n>dna\nATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG");
    assert_eq!(parsed.chains.len(), 2);
}

fn run_secreted_sp_boundary_diags(
    ch: &crate::ChainViabilityDto,
) -> Vec<crate::ConstructDiagnosticItemDto> {
    use crate::tests::fixtures::derive_test_biology_class;
    emit_slice_diagnostics(&AuditedSlice {
        chain: ch,
        vault_name: None,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::new(
            ConstructCompartmentIntent::Secreted,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        stoichiometry: ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: derive_test_biology_class(ch),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::default(),
        quaternary_interface_mask: FrameMaskRef::empty(),
        post_sp_cys_count: 0,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        pross_outcome: &RescueTrackOutcome::NotRequested,
        serp_outcome: &RescueTrackOutcome::NotRequested,
        surface_cys_eval: &SurfaceCysEval::Skipped,
        domain_completeness: DomainCompleteness::NotApplicable,
        linker_eval: &LinkerEvalOutcome::Unannotated,
        crop_decision: &CropDecision::NotNeeded,
        one_d_ctx: OneDDiagnosticsContext::default(),
        slice_kind: crate::diagnostics::SliceKind::FullConstruct,
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
    })
}

#[test]
fn pass1_p0_5_secreted_native_sp_junction_exempts_ref_truncation_and_clamps_crop_action() {
    use crate::DiagnosticActionKind;
    use pvault_core::biophysics::{
        PredictedSpClampPolicy, SignalPeptideOverride,
        evaluate_cleavage_and_mature_profile_with_sp,
        evaluate_target_core_boundary_caps_with_reference_and_sp_clamp,
        is_native_secreted_sp_junction,
    };
    use pvault_core::types::ConstructPos1;
    let sp24 = "MALWMRLLPLLALLALWGPDPALA";
    let sp_ov = SignalPeptideOverride::Curated {
        has_signal_peptide: true,
        cleavage_end: core::num::NonZeroU16::new(24),
    };
    let eval_pair = |seq_str: &str| {
        let res = parse_res(seq_str);
        let poly = PolypeptideSlice::full_length(&res);
        let clv = evaluate_cleavage_and_mature_profile_with_sp(
            poly,
            ConstructCompartmentIntent::Secreted,
            sp_ov,
        );
        let cap = evaluate_target_core_boundary_caps_with_reference_and_sp_clamp(
            poly,
            &clv,
            Some(&res),
            sp_ov,
            PredictedSpClampPolicy::Unclamped,
        );
        (res, clv, cap)
    };
    let (full_clean, clv_clean, cap_clean) = eval_pair(&format!(
        "{sp24}AVILFVDKSTQENPGRKSTQENPGRKSTQENPGRKSTQENPGRKSTQENPGRKSTQENPGDGS"
    ));
    assert!(is_native_secreted_sp_junction(&clv_clean, 24));
    assert!(
        !cap_clean.has_cap_defect(),
        "Unexpected N-cut: {cap_clean:?}"
    );
    assert_eq!(
        cap_clean
            .snapped_span
            .map(|s| (s.start_1based(), s.end_1based())),
        Some((1, u16::try_from(full_clean.len()).expect("len")))
    );

    // Genuine C-terminal proline overhang on same SP->AVI construct: `CropCore` MUST keep `1:..`.
    let (full_bad_c, clv_bad_c, mut cap_bad_c) = eval_pair(&format!(
        "{sp24}AVILFVDKSTQENPGRKSTQENPGRKSTQENPGRKSTQENPGRKSTQENPGRGSPPPPPP"
    ));
    assert!(cap_bad_c.has_cap_defect());
    cap_bad_c.snapped_span = Some(cspan(27, 76));
    let mut chain = make_minimal_chain_dto(&full_bad_c);
    chain.has_signal_peptide = true;
    chain.signal_peptide_cleavage_pos = ConstructPos1::new(24);
    chain.cleavage_profile = Some(clv_bad_c);
    chain.boundary_cap_audit = Some(cap_bad_c);
    chain.soluble_core_crop.as_mut().expect("crop").crop_applied = false;
    let diags = run_secreted_sp_boundary_diags(&chain);
    let cap_diag = diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::TerminalBoundaryCap)
        .expect("C-term TERMINAL_BOUNDARY_CAP");
    assert_eq!(cap_diag.action_kind, Some(DiagnosticActionKind::CropCore));
    assert_eq!(cap_diag.action_payload.as_deref(), Some("1:76"));

    // If snapped_span only trimmed N-term (`27..=full_len`), Secreted omits `CropCore` altogether.
    let full_len_u16 = u16::try_from(full_bad_c.len()).expect("len");
    chain.boundary_cap_audit.as_mut().expect("cap").snapped_span = Some(cspan(27, full_len_u16));
    let diags_n_only = run_secreted_sp_boundary_diags(&chain);
    let cap_n_only = diags_n_only
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::TerminalBoundaryCap)
        .expect("N-only cap diag");
    assert_eq!(cap_n_only.action_kind, None);
    assert_eq!(cap_n_only.action_payload, None);
}
