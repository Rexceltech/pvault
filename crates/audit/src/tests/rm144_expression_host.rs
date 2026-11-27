//! Unit and end-to-end tests for RM-144: Orthogonal 2D Expression Context
//! (`ExpressionHost` x `ConstructCompartmentIntent`), `AuditPolicyContext`, host-conditioned
//! biophysics/remediation, and Coherence Rules 20-22.

use super::fixtures::{build_polymorphic_audit_test_service, make_minimal_chain_dto};
use crate::coherence::{CoherenceViolationKind, check_report_coherence};
use crate::diagnostics::AuditDiagnosticCode;
use crate::{
    AuditDetailLevel, AuditIssueDto, AuditIssueSeverity, AuditPolicyContext, CofactorAnnotationDto,
    CofactorClass, CofactorProvenance, ConstructAuditQuery, ConstructAuditReportDto, VaultAuditExt,
};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    EffectiveExpressionHost, ExpressionHost,
};
use pvault_core::types::Residue;

fn parse_seq(s: &str) -> Vec<Residue> {
    s.bytes()
        .map(|b| Residue::from_ascii(b).expect("canonical residue"))
        .collect()
}

fn mk_issue(
    severity: AuditIssueSeverity,
    category: ConstructDiagnosticCategory,
    code: AuditDiagnosticCode,
    message: &str,
    remediation: Option<&str>,
) -> AuditIssueDto {
    AuditIssueDto {
        severity,
        category,
        chain_id: Some(1),
        chain_ids: Vec::new(),
        span: None,
        code,
        message: message.to_owned(),
        remediation: remediation.map(str::to_owned),
        action_kind: None,
        action_payload: None,
        posterior_probability: None,
        evidence_terms: Vec::new(),
    }
}

#[test]
fn rm144_full_5x3_host_compartment_matrix_and_coherence_pass() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let fasta = ">target_a\nMDEKTAYIAKQRQISFVKSHFCRQLEERLGLIEVQAPILCRVGDGTQDQLSGAEKNITAA";

    for host in [
        ExpressionHost::Auto,
        ExpressionHost::EColi,
        ExpressionHost::Mammalian,
        ExpressionHost::Insect,
        ExpressionHost::Yeast,
    ] {
        for intent in [
            ConstructCompartmentIntent::Cytosolic,
            ConstructCompartmentIntent::Secreted,
            ConstructCompartmentIntent::Membrane,
        ] {
            let mut q = ConstructAuditQuery::new(fasta);
            q.intent = intent;
            q.host = host;
            q.detail = AuditDetailLevel::Full;
            let report = svc.audit_construct(&q).expect("audit construct");
            assert_eq!(report.host, host);
            assert_eq!(report.intent, intent);

            let eff = host.resolve_effective(intent);
            let ch = &report.chains[0];
            assert_eq!(
                ch.protein_sol_score.is_some(),
                eff.runs_ecoli_protein_sol(intent),
                "protein_sol_score mismatch for host={host:?}, intent={intent:?} (eff={eff:?})"
            );

            let violations = check_report_coherence(&report);
            assert!(
                violations.is_empty(),
                "Coherence failed for host={host:?}, intent={intent:?}: {violations:?}"
            );
        }
    }
}

#[test]
fn rm144_cytosolic_eukaryotic_hosts_skip_protein_sol_and_forbid_ecoli_remediation() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let fasta = ">euk_cyto\nMVVVLLLIIIVVVLLLIIICVVVLLLIIIGQQQQQQQQQQQQQQQQQQQQQQQQQQQVVVLIIIVVV";

    for host in [
        ExpressionHost::Mammalian,
        ExpressionHost::Insect,
        ExpressionHost::Yeast,
    ] {
        let mut q = ConstructAuditQuery::new(fasta);
        q.intent = ConstructCompartmentIntent::Cytosolic;
        q.host = host;
        q.detail = AuditDetailLevel::Full;
        let report = svc.audit_construct(&q).expect("audit cytosolic euk");

        assert_eq!(report.chains[0].protein_sol_score, None);
        if let Some(ref post_crop) = report.post_crop {
            assert!(!post_crop.issues.iter().any(|d| matches!(
                d.code,
                AuditDiagnosticCode::CytosolicExpressionSolubilityLow
                    | AuditDiagnosticCode::CytosolicExpressionSolubilityModerate
            )));
        }
        let all = report.all_diagnostics();
        assert!(
            all.iter().any(|d| {
                d.code == AuditDiagnosticCode::CytosolicExpressionSolubilitySkipped
                    && d.severity == ConstructDiagnosticSeverity::Skipped
            }),
            "{host:?} x Cytosolic must emit CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED"
        );
        assert!(!all.iter().any(|d| matches!(
            d.code,
            AuditDiagnosticCode::CytosolicExpressionSolubilityLow
                | AuditDiagnosticCode::CytosolicExpressionSolubilityModerate
                | AuditDiagnosticCode::CytosolicExpressionSolubilityPass
        )));
        for d in &all {
            let text = format!("{} {}", d.message, d.remediation.as_deref().unwrap_or(""));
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
                    "{host:?} x Cytosolic leaked E. coli token {forbidden:?} in {}: {text}",
                    d.code.as_str()
                );
            }
        }
        assert!(check_report_coherence(&report).is_empty());
    }
}

#[test]
fn rm144_ecoli_secreted_periplasmic_keeps_disulfide_and_skips_eukaryotic_nglyc() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let fasta = ">vhh_periplasm\nMEVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAANITWGQGTQVTVSS";

    let mut q = ConstructAuditQuery::new(fasta);
    q.intent = ConstructCompartmentIntent::Secreted;
    q.host = ExpressionHost::EColi;
    q.detail = AuditDetailLevel::Full;
    let report = svc.audit_construct(&q).expect("audit E. coli secreted");

    assert_eq!(report.chains[0].protein_sol_score, None);
    let all = report.all_diagnostics();
    assert!(all.iter().any(|d| {
        d.code == AuditDiagnosticCode::SecretedNglycSkipped
            && d.severity == ConstructDiagnosticSeverity::Skipped
            && d.message.contains("E. coli")
    }));
    assert!(
        !all.iter()
            .any(|d| d.code == AuditDiagnosticCode::SecretedNGlycosylation)
    );

    let missing_sp = all
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::MissingSignalPeptideInSecreted)
        .expect("EColi x Secreted missing SP");
    let rem = missing_sp.remediation.as_deref().unwrap_or("");
    assert!(rem.contains("PelB") && rem.contains("OmpA") && rem.contains("DsbA"));
    assert!(!rem.contains("IgK") && !rem.contains("CD33"));
    assert!(check_report_coherence(&report).is_empty());
}

#[test]
fn rm144_yeast_and_insect_secreted_and_membrane_host_guidance() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let seq_sec = ">sec_glyc\nMDEKTAYIAKQRQISFVKSHFCRQLEERLGLIEVQAPILCRVGDGTQDQLSGAEKNITAA";

    // Yeast x Secreted -> hyper-mannosylation + alpha-factor leader
    let mut q_yeast = ConstructAuditQuery::new(seq_sec);
    q_yeast.intent = ConstructCompartmentIntent::Secreted;
    q_yeast.host = ExpressionHost::Yeast;
    q_yeast.detail = AuditDetailLevel::Full;
    let rep_yeast = svc.audit_construct(&q_yeast).expect("yeast secreted");
    let yeast_diags = rep_yeast.all_diagnostics();
    let yeast_sp = yeast_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::MissingSignalPeptideInSecreted)
        .expect("yeast missing SP");
    assert!(
        yeast_sp
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("α-factor"))
    );
    let yeast_nglyc = yeast_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::SecretedNGlycosylation)
        .expect("yeast N-glyc");
    assert!(
        yeast_nglyc.message.contains("hyper-mannosylat")
            || yeast_nglyc
                .remediation
                .as_deref()
                .is_some_and(|r| r.contains("hyper-mannosylat"))
    );
    assert!(check_report_coherence(&rep_yeast).is_empty());

    // Insect x Secreted -> gp67/melittin + paucimannose note
    let mut q_ins = ConstructAuditQuery::new(seq_sec);
    q_ins.intent = ConstructCompartmentIntent::Secreted;
    q_ins.host = ExpressionHost::Insect;
    q_ins.detail = AuditDetailLevel::Full;
    let rep_ins = svc.audit_construct(&q_ins).expect("insect secreted");
    let ins_diags = rep_ins.all_diagnostics();
    let ins_sp = ins_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::MissingSignalPeptideInSecreted)
        .expect("insect missing SP");
    assert!(
        ins_sp
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("gp67") && r.contains("melittin"))
    );
    let ins_nglyc = ins_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::SecretedNGlycosylation)
        .expect("insect N-glyc");
    assert!(
        ins_nglyc.message.contains("paucimannose")
            || ins_nglyc
                .remediation
                .as_deref()
                .is_some_and(|r| r.contains("paucimannose"))
    );
    assert!(check_report_coherence(&rep_ins).is_empty());

    // Insect x Membrane -> Sf9/High Five baculovirus context
    let seq_tm = ">tm_ins\nMDEKTAYIAKQRQISFVLLLLIIIIVVVVLLLLIIIIVVVVLLAAKKRRDEKTAYIAKQRQISFVK";
    let mut q_tm = ConstructAuditQuery::new(seq_tm);
    q_tm.intent = ConstructCompartmentIntent::Membrane;
    q_tm.host = ExpressionHost::Insect;
    q_tm.detail = AuditDetailLevel::Full;
    let rep_tm = svc.audit_construct(&q_tm).expect("insect membrane");
    assert!(
        rep_tm
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::TmTopologyConfirmed)
    );
    assert!(check_report_coherence(&rep_tm).is_empty());
    // Also verify raw pre-compaction Pass prose directly names Insect (Sf9/High Five baculovirus)
    let raw_tm_diags = super::fixtures::build_test_chain_diagnostics_with_motifs_and_host(
        &rep_tm.chains[0],
        ConstructCompartmentIntent::Membrane,
        ExpressionHost::Insect,
        false,
        &[],
        &[],
        &[],
    );
    let tm_ok = raw_tm_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::TmTopologyConfirmed)
        .expect("Insect x Membrane raw TM_TOPOLOGY_CONFIRMED");
    assert!(tm_ok.message.contains("Sf9") && tm_ok.message.contains("baculovirus"));
}

#[test]
fn rm144_standard_wire_ndegron_compaction_and_homomer_buffer_cofactor_hygiene() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let pro_fasta = ">pro_only\nPDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLSGAEKNITAA";

    // Standard detail: EColi compacts eukaryotic-only Pro degron to P:stable (dropping detailed DTO);
    // Mammalian preserves full mature_n_degron DTO because Pro is destabilizing in eukaryotes.
    let mut q_ec = ConstructAuditQuery::new(pro_fasta);
    q_ec.host = ExpressionHost::EColi;
    q_ec.detail = AuditDetailLevel::Standard;
    let rep_ec = svc.audit_construct(&q_ec).expect("standard e_coli");
    let cp_ec = rep_ec.chains[0]
        .cleavage_profile
        .as_ref()
        .expect("cp e_coli");
    assert_eq!(cp_ec.n_degron_summary.as_deref(), Some("P:stable"));
    assert!(cp_ec.mature_n_degron.is_none());
    assert!(check_report_coherence(&rep_ec).is_empty());

    let mut q_mam = ConstructAuditQuery::new(pro_fasta);
    q_mam.host = ExpressionHost::Mammalian;
    q_mam.detail = AuditDetailLevel::Standard;
    let rep_mam = svc.audit_construct(&q_mam).expect("standard mammalian");
    let cp_mam = rep_mam.chains[0]
        .cleavage_profile
        .as_ref()
        .expect("cp mammalian");
    assert!(cp_mam.mature_n_degron.is_some());
    assert!(cp_mam.n_degron_summary.is_none());
    assert!(check_report_coherence(&rep_mam).is_empty());

    // Homomer COMPLEX_BUFFER_PH_CONFLICT: Mammalian x Cytosolic omits His6-SUMO / His6-MBP
    let acidic_res = parse_seq(&"MDEEEEDDDDEEEEDDDDAAAALLLLIIIIVVVVKKK".repeat(2));
    let mut ch1 = make_minimal_chain_dto(&acidic_res);
    ch1.protein_sol_score = None;
    let mut ch2 = ch1.clone();
    ch2.chain_id = 2;
    ch2.header = "H2".to_owned();
    ch2.identical_to_chain_id = Some(1);
    let mut diags_mam = Vec::new();
    let mut post_mam = Vec::new();
    crate::diagnostics::complex_buffer::evaluate_complex_colysis_ph_diagnostics_with_policy(
        &[ch1, ch2],
        crate::chain_eval::ComplexStoichiometryKind::Homomer,
        AuditPolicyContext::new(
            ConstructCompartmentIntent::Cytosolic,
            ExpressionHost::Mammalian,
            false,
            false,
        ),
        &mut diags_mam,
        &mut post_mam,
    );
    for d in &diags_mam {
        let text = format!("{} {}", d.message, d.remediation.as_deref().unwrap_or(""));
        assert!(!text.contains("His6-SUMO") && !text.contains("His6-MBP"));
    }

    // Fe-S O2-labile cofactor warning omits isc/suf & SHuffle under Mammalian, keeps under EColi
    let fe_s_ann = CofactorAnnotationDto {
        label: "4Fe-4S".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::Motif1d,
        verified_3d: false,
        binding_span: None,
        chain_ids: vec![1],
        bayesian_posterior: None,
    };
    let mut diags_fes_mam = Vec::new();
    crate::AuditSvc::<'_, pvault_storage::backend::LocalMmapStorage>::emit_classified_cofactor_diagnostics_with_host(
        std::slice::from_ref(&fe_s_ann),
        EffectiveExpressionHost::Mammalian,
        &mut diags_fes_mam,
    );
    let fes_mam_text: String = diags_fes_mam
        .iter()
        .map(|d| format!("{} {}", d.message, d.remediation.as_deref().unwrap_or("")))
        .collect::<Vec<_>>()
        .join(" ");
    assert!(!fes_mam_text.contains("isc/suf") && !fes_mam_text.contains("SHuffle"));

    let mut diags_fes_ec = Vec::new();
    crate::AuditSvc::<'_, pvault_storage::backend::LocalMmapStorage>::emit_classified_cofactor_diagnostics_with_host(
        &[fe_s_ann],
        EffectiveExpressionHost::EColi,
        &mut diags_fes_ec,
    );
    let fes_ec_text: String = diags_fes_ec
        .iter()
        .map(|d| format!("{} {}", d.message, d.remediation.as_deref().unwrap_or("")))
        .collect::<Vec<_>>()
        .join(" ");
    assert!(fes_ec_text.contains("isc/suf"));
}

#[test]
fn rm144_coherence_rules_20_21_22_negative_tripwires() {
    // Rule 20: EColi x Secreted with eukaryotic SECRETED_N_GLYCOSYLATION or IgK/Fc leak
    let rep_r20 = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Secreted,
        host: ExpressionHost::EColi,
        issues: vec![
            mk_issue(
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::ChemicalLiability,
                AuditDiagnosticCode::SecretedNGlycosylation,
                "N-glycosylation sequon detected",
                Some("Mutate N->Q"),
            ),
            mk_issue(
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::CleavageAndTermini,
                AuditDiagnosticCode::MissingSignalPeptideInSecreted,
                "Missing SP",
                Some("Prepend mammalian IgK leader"),
            ),
        ],
        ..ConstructAuditReportDto::default()
    };
    let v20 = check_report_coherence(&rep_r20);
    assert!(
        v20.iter()
            .filter(|v| v.kind == CoherenceViolationKind::EcoliSecretedEukaryoticNglyc)
            .count()
            >= 2
    );

    // Rule 21: Mammalian x Cytosolic with Protein-Sol score + E. coli 16-18 C advice
    let mut ch_bad = make_minimal_chain_dto(&parse_seq("MDEKTAYIAKQRQISFVK"));
    ch_bad.protein_sol_score = Some(0.32);
    let rep_r21 = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Cytosolic,
        host: ExpressionHost::Mammalian,
        chains: vec![ch_bad],
        issues: vec![mk_issue(
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            AuditDiagnosticCode::CytosolicExpressionSolubilityLow,
            "Low Protein-Sol score",
            Some("Fuse to His6-MBP and express at 16-18 °C"),
        )],
        ..ConstructAuditReportDto::default()
    };
    let v21 = check_report_coherence(&rep_r21);
    assert!(
        v21.iter()
            .filter(
                |v| v.kind == CoherenceViolationKind::HostMismatchedProteinSolOrProkaryoticAdvice
            )
            .count()
            >= 2
    );

    // Rule 22: EColi x Cytosolic citing GID4, and Mammalian x Cytosolic citing ClpS
    let rep_r22_ec = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Cytosolic,
        host: ExpressionHost::EColi,
        issues: vec![mk_issue(
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::CleavageAndTermini,
            AuditDiagnosticCode::NDegronHalfLifeRisk,
            "Eukaryotic Pro/N-degron (GID4) triggered",
            None,
        )],
        ..ConstructAuditReportDto::default()
    };
    assert!(
        check_report_coherence(&rep_r22_ec)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::HostMismatchedNDegron)
    );

    let rep_r22_mam = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Cytosolic,
        host: ExpressionHost::Mammalian,
        issues: vec![mk_issue(
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::CleavageAndTermini,
            AuditDiagnosticCode::NDegronHalfLifeRisk,
            "Bacterial ClpS/Aat recognition triggered",
            None,
        )],
        ..ConstructAuditReportDto::default()
    };
    assert!(
        check_report_coherence(&rep_r22_mam)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::HostMismatchedNDegron)
    );
}

#[test]
fn rm144_ecoli_periplasmic_homomer_buffer_polyq_and_rule20_carrier_tripwires() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();

    // 1. EColi x Secreted homomer COMPLEX_BUFFER_PH_CONFLICT uses periplasmic MBP/DsbC, never Fc/HSA or His6-SUMO
    let acidic_res = parse_seq(&"MDEEEEDDDDEEEEDDDDAAAALLLLIIIIVVVVKKK".repeat(2));
    let mut ch1 = make_minimal_chain_dto(&acidic_res);
    ch1.protein_sol_score = None;
    let mut ch2 = ch1.clone();
    ch2.chain_id = 2;
    ch2.header = "H2".to_owned();
    ch2.identical_to_chain_id = Some(1);
    let mut diags_ec_sec = Vec::new();
    let mut post_ec_sec = Vec::new();
    crate::diagnostics::complex_buffer::evaluate_complex_colysis_ph_diagnostics_with_policy(
        &[ch1, ch2],
        crate::chain_eval::ComplexStoichiometryKind::Homomer,
        AuditPolicyContext::new(
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::EColi,
            false,
            false,
        ),
        &mut diags_ec_sec,
        &mut post_ec_sec,
    );
    for d in &diags_ec_sec {
        let text = format!("{} {}", d.message, d.remediation.as_deref().unwrap_or(""));
        assert!(
            !text.contains("Fc/HSA") && !text.contains("His6-SUMO") && !text.contains("His6-MBP")
        );
        if d.code == AuditDiagnosticCode::ComplexBufferPhConflict {
            assert!(
                text.contains("MBP/DsbC"),
                "Expected periplasmic MBP/DsbC hint: {text}"
            );
        }
    }

    // 2. EColi x Secreted POLY_GLN_AMYLOID_RISK uses periplasmic MBP/DsbC, never cytosolic His6-SUMO
    let polyq_fasta = format!(">polyq_peri\nMDEKTAYIAK{}DEKTAYIAKQRQISFVK", "Q".repeat(40));
    let mut q_pq = ConstructAuditQuery::new(&polyq_fasta);
    q_pq.intent = ConstructCompartmentIntent::Secreted;
    q_pq.host = ExpressionHost::EColi;
    let rep_pq = svc.audit_construct(&q_pq).expect("ecoli secreted polyq");
    let pq_diag = rep_pq
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code == AuditDiagnosticCode::PolyGlnAmyloidRisk)
        .expect("POLY_GLN_AMYLOID_RISK");
    let pq_rem = pq_diag.remediation.as_deref().unwrap_or("");
    assert!(pq_rem.contains("periplasmic") && pq_rem.contains("MBP / DsbC"));
    assert!(!pq_rem.contains("His6-SUMO") && !pq_rem.contains("His6-MBP"));
    assert!(check_report_coherence(&rep_pq).is_empty());

    // 3. Rule 20 negative tripwire catches Fc/HSA and CD33 leaks under EColi
    let rep_fc_cd33 = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Secreted,
        host: ExpressionHost::EColi,
        issues: vec![
            mk_issue(
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::BufferAndIsoelectric,
                AuditDiagnosticCode::ComplexBufferPhConflict,
                "Buffer conflict",
                Some("Fuse an Fc/HSA carrier to shift monomer pI."),
            ),
            mk_issue(
                AuditIssueSeverity::Warning,
                ConstructDiagnosticCategory::CleavageAndTermini,
                AuditDiagnosticCode::MissingSignalPeptideInSecreted,
                "Missing SP",
                Some("Prepend a CD33 signal peptide."),
            ),
        ],
        ..ConstructAuditReportDto::default()
    };
    assert_eq!(
        check_report_coherence(&rep_fc_cd33)
            .iter()
            .filter(|v| v.kind == CoherenceViolationKind::EcoliSecretedEukaryoticNglyc)
            .count(),
        2
    );
}
