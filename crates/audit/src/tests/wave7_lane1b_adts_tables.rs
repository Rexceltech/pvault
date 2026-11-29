//! Wave 7 Lane 1B (`audit-lane1b-adts-tables`) Regression & Coherence Tests.
//!
//! Verifies all 6 Phase 0 ADT wiring & multi-factor diagnostic decision table requirements and
//! confirms zero violations under `pvault_audit::check_report_coherence` across Rules 1, 2, 4, 6, 7.

use super::super::chain_eval::{ComplexStoichiometryKind, StructuredLiabilityMotif};
use super::super::diagnostics::complex_buffer::{
    ComplexBufferDirective, reconcile_chain_isoelectric_cross_refs,
};
use super::super::diagnostics::{
    AuditDiagnosticCode, AuditedSlice, OneDDiagnosticsContext, emit_slice_diagnostics,
};
use super::super::dto::{
    ChainViabilityDto, ConstructAuditReportDto, ConstructDiagnosticItemDto, ConstructDomainSource,
    ConstructDomainSpanDto, ConstructNoveltyStatus, PdbSubunitMappingDto, SharedPdbAssemblyDto,
};
use super::super::multimer::MultimerPairingContext;
use super::super::{ConstructAuditQuery, VaultAuditExt, check_report_coherence};
use super::fixtures::{
    build_polymorphic_audit_test_service, build_test_chain_diagnostics,
    build_test_chain_diagnostics_with_motifs, cspan, derive_test_biology_class,
    make_minimal_chain_dto,
};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus, DetectedTerminalTagDto, InterDomainLinkerAuditDto,
    IsoelectricBufferAuditDto, LinkerClass, SignalPeptideProvenance, TagTerminus, TerminalTagKind,
    evaluate_isoelectric_buffer_audit,
};
use pvault_core::types::Residue;

fn parse_residues(seq: &str) -> Vec<Residue> {
    seq.bytes()
        .map(|b| Residue::from_ascii(b).expect("valid canonical amino acid"))
        .collect()
}

fn wrap_report_with_host(
    chains: Vec<ChainViabilityDto>,
    diagnostics: Vec<ConstructDiagnosticItemDto>,
    shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
    compartment_conflict: bool,
    host: pvault_core::biophysics::ExpressionHost,
) -> ConstructAuditReportDto {
    let (issues, checks) = crate::fasta_input::partition_raw_diagnostics(diagnostics);
    let mut report = ConstructAuditReportDto {
        vault: Some("test".to_owned()),
        intent: ConstructCompartmentIntent::Cytosolic,
        host,
        chains,
        issues,
        checks,
        novelty_status: ConstructNoveltyStatus::NovelComplex,
        shared_pdb_assemblies,
        compartment_conflict,
        ..ConstructAuditReportDto::default()
    };
    crate::fasta_input::recompute_normalized_report_counts_and_sort(&mut report);
    report
}

fn wrap_report(
    chains: Vec<ChainViabilityDto>,
    diagnostics: Vec<ConstructDiagnosticItemDto>,
    shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
    compartment_conflict: bool,
) -> ConstructAuditReportDto {
    wrap_report_with_host(
        chains,
        diagnostics,
        shared_pdb_assemblies,
        compartment_conflict,
        pvault_core::biophysics::ExpressionHost::Auto,
    )
}

/// Req 1: Pure `SignalPeptide` constructs (GPX4-like cytosolic) never emit
/// `RETAINED_AFFINITY_TAG_DETECTED` or `CLEAVABLE_TAG_DETECTED`, while mixed
/// `SignalPeptide + C-term HisTag` emits `RETAINED_AFFINITY_TAG_DETECTED` citing only `HisTag`.
#[test]
fn lane1b_req1_tag_cassette_outcome_separates_signal_peptide_from_affinity_tags() {
    // 1. GPX4-like cytosolic chain with uncleaved N-terminal SignalPeptide only
    let gpx4_like = parse_residues(
        "MSLGRLCRLLKPALLCGALAAPGLAGTMCASRDDWRCARSMHEFSAKDIDGHMVNLDKYRGFVCIVTNVASQCGKTEVNYTQLVDLHARYAECGLRILAFPCNQF",
    );
    let mut ch = make_minimal_chain_dto(&gpx4_like);
    ch.has_signal_peptide = true;
    ch.signal_peptide_cleavage_pos = pvault_core::types::ConstructPos1::new(25);
    ch.signal_peptide_provenance = Some(SignalPeptideProvenance::Predicted);
    if let Some(crop) = ch.soluble_core_crop.as_mut() {
        crop.signal_peptide_cleavage_pos = ch.signal_peptide_cleavage_pos;
        for ts in &mut crop.topology_spans {
            if ts.kind == pvault_core::biophysics::TopologySpanKind::SignalPeptide {
                ts.span = cspan(1, 25);
            }
        }
    }
    ch.cleavage_profile.as_mut().expect("cp").detected_tags = vec![DetectedTerminalTagDto {
        kind: TerminalTagKind::SignalPeptide,
        terminus: TagTerminus::NTerm,
        span: cspan(1, 25),
    }];
    ch.cleavage_profile.as_mut().expect("cp").protease_site = None;

    let diags =
        build_test_chain_diagnostics(&ch, ConstructCompartmentIntent::Cytosolic, false, &[], &[]);
    assert!(
        diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::SignalPeptideInCytosolic),
        "Expected SIGNAL_PEPTIDE_IN_CYTOSOLIC on cytosolic SP chain: {diags:?}"
    );
    assert!(
        !diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::RetainedAffinityTagDetected),
        "Pure SignalPeptide chain must NEVER emit RETAINED_AFFINITY_TAG_DETECTED: {diags:?}"
    );
    let report = wrap_report(vec![ch.clone()], diags, Vec::new(), false);
    assert!(
        check_report_coherence(&report).is_empty(),
        "Rule 1 coherence must pass: {:?}",
        check_report_coherence(&report)
    );

    // 2. Pure SignalPeptide + "Signal peptidase I" under Secreted intent -> neither Cleavable nor Retained tag
    let mut sec_sp = ch.clone();
    if let Some(cp) = sec_sp.cleavage_profile.as_mut() {
        cp.protease_site = Some("Signal peptidase I".to_owned());
        cp.mature_n_degron = None;
        cp.n_degron_summary = None;
    }
    let diags_sec = build_test_chain_diagnostics(
        &sec_sp,
        ConstructCompartmentIntent::Secreted,
        false,
        &[],
        &[],
    );
    assert!(
        !diags_sec.iter().any(|d| matches!(
            d.code,
            AuditDiagnosticCode::RetainedAffinityTagDetected
                | AuditDiagnosticCode::CleavableTagDetected
        )),
        "Pure SignalPeptide + Signal peptidase I must not emit synthetic tag diagnostics: {diags_sec:?}"
    );

    // 3. SignalPeptide + retained C-term HisTag + Signal peptidase I -> RETAINED_AFFINITY_TAG_DETECTED citing ONLY HisTag
    let mut sp_plus_his = sec_sp;
    sp_plus_his.protein_sol_score = None;
    let end_u16 = u16::try_from(gpx4_like.len()).expect("len u16");
    sp_plus_his
        .cleavage_profile
        .as_mut()
        .expect("cp")
        .detected_tags
        .push(DetectedTerminalTagDto {
            kind: TerminalTagKind::HisTag,
            terminus: TagTerminus::CTerm,
            span: cspan(end_u16 - 5, end_u16),
        });
    let diags_his = build_test_chain_diagnostics(
        &sp_plus_his,
        ConstructCompartmentIntent::Secreted,
        false,
        &[],
        &[],
    );
    let retained = diags_his
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::RetainedAffinityTagDetected)
        .expect("SP + retained C-term His6 must emit RETAINED_AFFINITY_TAG_DETECTED");
    assert!(
        retained.message.contains("His") && !retained.message.contains("Signal peptide"),
        "RETAINED_AFFINITY_TAG_DETECTED must list only synthetic tags, not Signal peptide: {}",
        retained.message
    );
    let mut report_his = wrap_report(vec![sp_plus_his], diags_his, Vec::new(), false);
    report_his.intent = ConstructCompartmentIntent::Secreted;
    assert!(check_report_coherence(&report_his).is_empty());
}

/// Req 2: Internal cargo protease motifs colliding with active engineered tag protease (`TEV`,
/// `HRV-3C`, `Thrombin`) emit `[WARNING] ENDOGENOUS_PROTEASE_CLEAVAGE_SITE`, including fail-closed
/// `span == None`, while tag-only sites, cross-protease sites, and cropped tag-free views stay clean.
#[test]
fn lane1b_req2_internal_tag_protease_collision_and_coherence_rule4() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();

    // 1. Full pipeline E2E: His6-TEV-TrxA with internal ENLYFQS strictly inside mature cargo (aa 91..=97 of 133)
    let seq_internal_tev = ">his6_tev_internal\nMGSSHHHHHHSSGENLYFQSSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYENLYFQSIGIPTLLLFKNGEVAATKVGALSKGQLKEFLDANLA";
    let rep_tev = svc
        .audit_construct(&ConstructAuditQuery::new(seq_internal_tev))
        .expect("audit His6-TEV with internal ENLYFQS");
    assert!(
        rep_tev
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::CleavableTagDetected),
        "Expected CLEAVABLE_TAG_DETECTED: {:?}",
        rep_tev.all_diagnostics()
    );
    let collision_diag = rep_tev
        .all_diagnostics().into_iter().find(|d| {
            d.code == AuditDiagnosticCode::EndogenousProteaseCleavageSite
                && d.severity == ConstructDiagnosticSeverity::Warning
                && d.message.contains("@tev_protease")
                && d.message.contains("TEV")
        })
        .unwrap_or_else(|| {
            panic!(
                "Internal @tev_protease must emit Warning ENDOGENOUS_PROTEASE_CLEAVAGE_SITE citing @tev_protease and TEV; motifs={:?}; cp={:?}; diags={:?}",
                rep_tev.chains[0].liability_motifs,
                rep_tev.chains[0].cleavage_profile,
                rep_tev.all_diagnostics()
            )
        });
    assert!(
        collision_diag
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("Switch") && r.contains("mutate")),
        "Unexpected collision remediation: {:?}",
        collision_diag.remediation
    );
    assert!(
        check_report_coherence(&rep_tev).is_empty(),
        "Rule 4 coherence must pass on His6-TEV internal collision: {:?}",
        check_report_coherence(&rep_tev)
    );

    // 2. Negative control: His6-TEV-TrxA with NO internal ENLYFQ site (only the N-term tag cleavage site)
    let seq_clean_tev = ">his6_tev_clean\nMGSSHHHHHHSSGENLYFQSSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYGIRGIPTLLLFKNGEVAATKVGALSKGQLKEFLDANLA";
    let rep_clean = svc
        .audit_construct(&ConstructAuditQuery::new(seq_clean_tev))
        .expect("audit clean His6-TEV");
    assert!(
        !rep_clean
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::EndogenousProteaseCleavageSite),
        "Tag's own N-term TEV site must NOT trigger internal protease collision: {:?}",
        rep_clean.all_diagnostics()
    );

    // 3. Cross-protease non-collision: His6-TEV carrying internal Thrombin (LVPRGS) must NOT collide with TEV
    let seq_cross = ">his6_tev_with_thrombin\nMGSSHHHHHHSSGENLYFQSSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYLVPRGSIGIPTL";
    let rep_cross = svc
        .audit_construct(&ConstructAuditQuery::new(seq_cross))
        .expect("audit His6-TEV with internal Thrombin");
    assert!(
        !rep_cross
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::EndogenousProteaseCleavageSite),
        "Internal Thrombin motif under active TEV tag must NOT false-trigger collision: {:?}",
        rep_cross.all_diagnostics()
    );
}

/// Req 2b: `HRV-3C` / `PreScission` + `Thrombin` active tag collisions and unlocalized
/// (`span == None`) fail-closed detection under `mature_span == Some(...)`.
#[test]
fn lane1b_req2_hrv3c_thrombin_and_unlocalized_span_fail_closed() {
    for (protease_label, handle, expected_tag) in [
        ("HRV-3C (LEVLFQ↓GP)", "hrv3c_prescission", "HRV-3C"),
        ("PreScission (LEVLFQ↓GP)", "hrv3c_protease", "HRV-3C"),
        ("Thrombin (LVPR↓GS)", "thrombin_site", "Thrombin"),
    ] {
        let res = parse_residues(&"A".repeat(80));
        let mut ch = make_minimal_chain_dto(&res);
        ch.cleavage_profile.as_mut().expect("cp").protease_site = Some(protease_label.to_owned());
        ch.cleavage_profile.as_mut().expect("cp").mature_span = Some(cspan(15, 80));
        // Unlocalized (span == None) with mature_span == Some(...) must fail closed!
        let motif_none = StructuredLiabilityMotif::from_parts(handle, "Protease Site", None);
        ch.liability_motifs = vec![motif_none.display.clone()];
        let diags = build_test_chain_diagnostics_with_motifs(
            &ch,
            ConstructCompartmentIntent::Cytosolic,
            false,
            &[motif_none],
            &[],
            &[],
        );
        assert!(
            diags.iter().any(|d| {
                d.code == AuditDiagnosticCode::EndogenousProteaseCleavageSite
                    && d.severity == ConstructDiagnosticSeverity::Warning
                    && d.message.contains(expected_tag)
            }),
            "Unlocalized (span == None) @{handle} with active {protease_label} must fail closed: {diags:?}"
        );
        let rep = wrap_report(vec![ch], diags, Vec::new(), false);
        assert!(
            check_report_coherence(&rep).is_empty(),
            "Rule 4 coherence must pass for {protease_label}: {:?}",
            check_report_coherence(&rep)
        );
    }
}

/// Req 3a: Exhaustive `LinkerClass` routing emits `INTER_DOMAIN_LINKER_LIABILITY` (never `PASS`)
/// for `HydrophobicCollapseRisk` (`Info` for natural domain-gap hinges like `OmpA`; `Warning` for
/// engineered synthetic hydrophobic linkers).
#[test]
fn lane1b_req3_hydrophobic_linker_class_routing_and_coherence_rule6() {
    let seq = parse_residues(&format!(
        "{}AAPVVAPAPAPAPEV{}",
        "A".repeat(40),
        "A".repeat(40)
    ));
    let linker_span = cspan(41, 55);

    // 1. OmpA-like natural 2-domain hydrophobic hinge -> Info INTER_DOMAIN_LINKER_LIABILITY (never PASS)
    let mut ompa = make_minimal_chain_dto(&seq);
    ompa.domains = vec![
        ConstructDomainSpanDto {
            span: cspan(1, 40),
            source: ConstructDomainSource::PfamPdom,
            label: "PF01389 OmpA barrel".to_owned(),
        },
        ConstructDomainSpanDto {
            span: cspan(56, 95),
            source: ConstructDomainSource::PfamPdom,
            label: "PF00691 OmpA_C".to_owned(),
        },
    ];
    ompa.inter_domain_linkers = vec![InterDomainLinkerAuditDto {
        span: linker_span,
        sequence: "AAPVVAPAPAPAPEV".to_owned(),
        linker_class: LinkerClass::HydrophobicCollapseRisk,
        protease_liability: None,
        end_to_end_distance_a: Some(25.0),
        is_geometrically_strained: false,
    }];
    let diags_ompa =
        build_test_chain_diagnostics(&ompa, ConstructCompartmentIntent::Membrane, false, &[], &[]);
    let ompa_diag = diags_ompa
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::InterDomainLinkerLiability)
        .expect("OmpA HydrophobicCollapseRisk must emit INTER_DOMAIN_LINKER_LIABILITY");
    assert_eq!(ompa_diag.severity, ConstructDiagnosticSeverity::Info);
    assert!(
        ompa_diag
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("(GGGGS)n") && r.contains("(EAAAK)n"))
    );
    assert!(
        !diags_ompa
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::InterDomainLinkerPass)
    );
    assert!(
        check_report_coherence(&wrap_report(vec![ompa], diags_ompa, Vec::new(), false)).is_empty()
    );

    // 2. Engineered synthetic hydrophobic linker (no 2 flanking natural domains) -> Warning
    let mut synth = make_minimal_chain_dto(&seq);
    synth.inter_domain_linkers = vec![InterDomainLinkerAuditDto {
        span: linker_span,
        sequence: "VLVLVLVLVLVLVLV".to_owned(),
        linker_class: LinkerClass::HydrophobicCollapseRisk,
        protease_liability: None,
        end_to_end_distance_a: None,
        is_geometrically_strained: false,
    }];
    let diags_synth = build_test_chain_diagnostics(
        &synth,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    let synth_diag = diags_synth
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::InterDomainLinkerLiability)
        .expect("Engineered HydrophobicCollapseRisk must emit INTER_DOMAIN_LINKER_LIABILITY");
    assert_eq!(synth_diag.severity, ConstructDiagnosticSeverity::Warning);
    assert!(
        !diags_synth
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::InterDomainLinkerPass)
    );
    assert!(
        check_report_coherence(&wrap_report(vec![synth], diags_synth, Vec::new(), false))
            .is_empty()
    );
}

/// Req 3b: Non-hydrophobic `LinkerClass` variants pass cleanly when unstrained & protease-free.
#[test]
fn lane1b_req3_non_hydrophobic_linker_classes_pass() {
    let seq = parse_residues(&format!(
        "{}GGGGSGGGGSGGGGS{}",
        "A".repeat(40),
        "A".repeat(40)
    ));
    let linker_span = cspan(41, 55);
    for cls in [
        LinkerClass::FlexibleGs,
        LinkerClass::RigidHelicalEaaak,
        LinkerClass::RigidProlinePapap,
        LinkerClass::NaturalInterdomain,
    ] {
        let mut ch = make_minimal_chain_dto(&seq);
        ch.inter_domain_linkers = vec![InterDomainLinkerAuditDto {
            span: linker_span,
            sequence: "GGGGSGGGGSGGGGS".to_owned(),
            linker_class: cls,
            protease_liability: None,
            end_to_end_distance_a: None,
            is_geometrically_strained: false,
        }];
        let d = build_test_chain_diagnostics(
            &ch,
            ConstructCompartmentIntent::Cytosolic,
            false,
            &[],
            &[],
        );
        assert!(
            d.iter().any(|item| {
                item.code == AuditDiagnosticCode::InterDomainLinkerPass
                    && item.severity == ConstructDiagnosticSeverity::Pass
            }),
            "LinkerClass::{cls:?} must emit INTER_DOMAIN_LINKER_PASS: {d:?}"
        );
    }
}

/// Req 4: Single-source N-degron prose eliminates the `HRV-3C` contradiction and forbids 1-aa
/// `G/S/A` spacers on `P1' = Pro` (requiring 2-aa `Gly-Ser` `ENLYFQ|GS` or `Met-Ala-Ala`) under
/// eukaryotic hosts (`Mammalian`).
#[test]
fn lane1b_req4_single_source_ndegron_prose_eliminates_p1_pro_and_hrv3c_contradictions() {
    use pvault_core::biophysics::ExpressionHost;
    let eval_host = |ch: &ChainViabilityDto, host: ExpressionHost| {
        super::fixtures::build_test_chain_diagnostics_with_motifs_and_host(
            ch,
            ConstructCompartmentIntent::Cytosolic,
            host,
            false,
            &[],
            &[],
            &[],
        )
    };
    let wrap_mam = |ch: ChainViabilityDto, diags: Vec<ConstructDiagnosticItemDto>| {
        wrap_report_with_host(
            vec![ch],
            diags,
            Vec::new(),
            false,
            ExpressionHost::Mammalian,
        )
    };
    // 1. Uninitiated P*50 (P1'=Pro, missing_met) under Mammalian (eukaryotic GID4 Pro/N-degron)
    let p50 = parse_residues(&"P".repeat(50));
    let mut ch_p50 = make_minimal_chain_dto(&p50);
    ch_p50.protein_sol_score = None;
    let diags_p50 = eval_host(&ch_p50, ExpressionHost::Mammalian);
    let nd_p50 = diags_p50
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::NDegronHalfLifeRisk)
        .expect("P*50 under Mammalian must emit N_DEGRON_HALF_LIFE_RISK");
    assert!(nd_p50.message.contains("ENLYFQ|SA") && nd_p50.message.contains("Met-Ala-Ala"));
    assert!(!nd_p50.message.contains("use TEV/HRV-3C"));
    assert!(check_report_coherence(&wrap_mam(ch_p50.clone(), diags_p50)).is_empty());

    // 2. Cleaved P1'=Pro under Mammalian: requires 2-aa Ser-Ala spacer, never 1-aa G/S/A spacer
    let pro_cargo = parse_residues("PDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLS");
    let mut ch_cpro = make_minimal_chain_dto(&pro_cargo);
    ch_cpro.protein_sol_score = None;
    ch_cpro.cleavage_profile.as_mut().expect("cp").cleavage_pos =
        pvault_core::types::ConstructPos1::new(10);
    ch_cpro.cleavage_profile.as_mut().expect("cp").protease_site = Some("SUMO/Ulp1".to_owned());
    let diags_cpro = eval_host(&ch_cpro, ExpressionHost::Mammalian);
    let nd_cpro = diags_cpro
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::NDegronHalfLifeRisk)
        .expect("Cleaved P1'=Pro under Mammalian must emit N_DEGRON_HALF_LIFE_RISK");
    let rem_cpro = nd_cpro.remediation.as_deref().unwrap_or("");
    assert!(rem_cpro.contains("2-aa Ser-Ala spacer") && rem_cpro.contains("ENLYFQ|SA"));
    assert!(!rem_cpro.contains("Insert a stabilizing Gly, Ser, or Ala spacer"));
    assert!(check_report_coherence(&wrap_mam(ch_cpro, diags_cpro)).is_empty());

    // 3. Real HRV-3C cleavage (LEVLFQ|GP -> P2'=Pro) under Mammalian advises TEV / avoid HRV-3C
    let hrv3c_seq =
        parse_residues("MGSSHHHHHHSSGLEVLFQGPDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLS");
    let mut ch_hrv = make_minimal_chain_dto(&hrv3c_seq);
    ch_hrv.protein_sol_score = None;
    let diags_hrv = eval_host(&ch_hrv, ExpressionHost::Mammalian);
    let nd_hrv = diags_hrv
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::NDegronHalfLifeRisk)
        .expect("HRV-3C LEVLFQ|GP under Mammalian must emit N_DEGRON_HALF_LIFE_RISK");
    assert!(
        nd_hrv
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("TEV") && r.contains("avoid HRV-3C"))
    );
    assert!(check_report_coherence(&wrap_mam(ch_hrv.clone(), diags_hrv)).is_empty());

    // 4. E. coli abstains from eukaryotic-only GID4 Pro/N-degron on both P*50 and HRV-3C scar
    for ch in [&ch_p50, &ch_hrv] {
        assert!(
            !eval_host(ch, ExpressionHost::EColi)
                .iter()
                .any(|d| d.code == AuditDiagnosticCode::NDegronHalfLifeRisk)
        );
    }

    // 5. Uninitiated Arg-starting insert (R*50) must also pass Rule 7 with zero HRV-3C contradiction
    let r50 = parse_residues(&"R".repeat(50));
    let ch_r50 = make_minimal_chain_dto(&r50);
    let diags_r50 = eval_host(&ch_r50, ExpressionHost::Auto);
    let rep_r50 = wrap_report(vec![ch_r50], diags_r50, Vec::new(), false);
    assert!(check_report_coherence(&rep_r50).is_empty());
}

fn make_test_shared_assembly(pdb_id: &str, mappings: &[(u32, u8)]) -> SharedPdbAssemblyDto {
    let max_pct_id_1d = mappings.iter().map(|&(_, p)| p).max().unwrap_or(0);
    SharedPdbAssemblyDto {
        pdb_id: pdb_id.to_owned(),
        max_pct_id_1d,
        max_cov_query: 100,
        max_tm_score: 0.98,
        subunit_mappings: mappings
            .iter()
            .enumerate()
            .map(|(idx, &(cid, pct))| PdbSubunitMappingDto {
                query_chain_id: cid,
                pdb_chain: format!("C{idx}"),
                template_accession: format!("{pdb_id}_C{idx}"),
                pct_id_1d: pct,
                tm_score: 0.98,
                cov_query: 100,
            })
            .collect(),
    }
}

fn make_compartment_chain(seq: &[Residue], id: u32, hint: &str) -> ChainViabilityDto {
    let mut ch = make_minimal_chain_dto(seq);
    ch.chain_id = id;
    ch.compartment_hints = vec![hint.to_owned()];
    ch
}

/// Req 5a: Verified `pct_id_1d >= 80` bridging co-complex (Barnase + Barstar) downgrades
/// `MULTIMER_COMPARTMENT_CONFLICT` from `Error` to `Info`, setting `compartment_conflict = false`.
#[test]
fn lane1b_req5_verified_cocomplex_downgrades_compartment_conflict_to_info() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let seq = parse_residues(&"A".repeat(60));
    let barnase = make_compartment_chain(&seq, 1, "secreted");
    let barstar = make_compartment_chain(&seq, 2, "cytoplasm");
    let audit_svc = crate::AuditSvc(&svc);

    let verified_asms = vec![make_test_shared_assembly("3DA7", &[(1, 100), (2, 100)])];
    let summaries_ok = [
        super::fixtures::summary_from_test_chain(&barnase),
        super::fixtures::summary_from_test_chain(&barstar),
    ];
    let mut diags_ok = Vec::new();
    let eval_ok = audit_svc.evaluate_complex_pairing_and_compartments(
        &summaries_ok,
        None,
        None,
        MultimerPairingContext {
            vault_name: Some("sprot2503.pvault"),
            is_uniref_vault: false,
            has_paralog_competition: false,
            unique_subunit_count: 2,
            total_chain_count: 2,
            shared_pdb_assemblies: &verified_asms,
            valid_indices: &[0, 1],
            valid_partition: None,
        },
        &mut diags_ok,
    );
    assert!(!eval_ok.compartment_conflict);
    let diag_ok = diags_ok
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::MultimerCompartmentConflict)
        .expect("Expected Info MULTIMER_COMPARTMENT_CONFLICT");
    assert_eq!(diag_ok.severity, ConstructDiagnosticSeverity::Info);
    assert!(diag_ok.message.contains("3DA7"));
    assert!(
        diag_ok
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("strip the secretory"))
    );
    let rep_ok = wrap_report(
        vec![barnase, barstar],
        diags_ok,
        verified_asms,
        eval_ok.compartment_conflict,
    );
    assert_eq!(rep_ok.status, ConstructPreFlightStatus::Pass);
    assert!(check_report_coherence(&rep_ok).is_empty());
}

/// Req 5b: Unverified (`< 80%`), non-bridging 3-chain, and 0-PDB cross-compartment pairs stay `Error`.
#[test]
fn lane1b_req5_unverified_or_non_bridging_compartment_conflicts_stay_error() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let seq = parse_residues(&"A".repeat(60));
    let barnase = make_compartment_chain(&seq, 1, "secreted");
    let barstar = make_compartment_chain(&seq, 2, "cytoplasm");
    let audit_svc = crate::AuditSvc(&svc);

    // 1. Subunit identity 79% < 80% -> Error
    let low_id_asms = vec![make_test_shared_assembly("3DA7", &[(1, 100), (2, 79)])];
    let summaries_bb = [
        super::fixtures::summary_from_test_chain(&barnase),
        super::fixtures::summary_from_test_chain(&barstar),
    ];
    let mut diags_low = Vec::new();
    let eval_low = audit_svc.evaluate_complex_pairing_and_compartments(
        &summaries_bb,
        None,
        None,
        MultimerPairingContext {
            vault_name: Some("sprot2503.pvault"),
            is_uniref_vault: false,
            has_paralog_competition: false,
            unique_subunit_count: 2,
            total_chain_count: 2,
            shared_pdb_assemblies: &low_id_asms,
            valid_indices: &[0, 1],
            valid_partition: None,
        },
        &mut diags_low,
    );
    assert!(eval_low.compartment_conflict);
    assert!(diags_low.iter().any(|d| {
        d.code == AuditDiagnosticCode::MultimerCompartmentConflict
            && d.severity == ConstructDiagnosticSeverity::Error
    }));

    // 2. 3-chain complex where PDB only bridges Intra1 + Intra2 (not Extra3) -> Error
    let intra1 = make_compartment_chain(&seq, 1, "cytoplasm");
    let intra2 = make_compartment_chain(&seq, 2, "nucleus");
    let extra3 = make_compartment_chain(&seq, 3, "secreted");
    let non_bridging = vec![make_test_shared_assembly("1ABC", &[(1, 100), (2, 100)])];
    let summaries_3 = [
        super::fixtures::summary_from_test_chain(&intra1),
        super::fixtures::summary_from_test_chain(&intra2),
        super::fixtures::summary_from_test_chain(&extra3),
    ];
    let mut diags_3 = Vec::new();
    let eval_3 = audit_svc.evaluate_complex_pairing_and_compartments(
        &summaries_3,
        None,
        None,
        MultimerPairingContext {
            vault_name: Some("sprot2503.pvault"),
            is_uniref_vault: false,
            has_paralog_competition: false,
            unique_subunit_count: 3,
            total_chain_count: 3,
            shared_pdb_assemblies: &non_bridging,
            valid_indices: &[0, 1, 2],
            valid_partition: None,
        },
        &mut diags_3,
    );
    assert!(eval_3.compartment_conflict);
    assert!(diags_3.iter().any(|d| {
        d.code == AuditDiagnosticCode::MultimerCompartmentConflict
            && d.severity == ConstructDiagnosticSeverity::Error
    }));

    // 3. Zero shared PDBs -> Error
    let mut diags_none = Vec::new();
    let eval_none = audit_svc.evaluate_complex_pairing_and_compartments(
        &summaries_bb,
        None,
        None,
        MultimerPairingContext {
            vault_name: Some("sprot2503.pvault"),
            is_uniref_vault: false,
            has_paralog_competition: false,
            unique_subunit_count: 2,
            total_chain_count: 2,
            shared_pdb_assemblies: &[],
            valid_indices: &[0, 1],
            valid_partition: None,
        },
        &mut diags_none,
    );
    assert!(eval_none.compartment_conflict);
    assert!(diags_none.iter().any(|d| {
        d.code == AuditDiagnosticCode::MultimerCompartmentConflict
            && d.severity == ConstructDiagnosticSeverity::Error
    }));
}

/// Req 6a: Updated `NO_TM_IN_MEMBRANE_INTENT` prose & `MKFLVLLFNQ` low-charge routing.
#[test]
fn lane1b_req6_omp_text_and_mkflvllfnq_low_charge_routing() {
    let soluble = parse_residues("MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let ch_sol = make_minimal_chain_dto(&soluble);
    let diags_mem = build_test_chain_diagnostics(
        &ch_sol,
        ConstructCompartmentIntent::Membrane,
        false,
        &[],
        &[],
    );
    let no_tm = diags_mem
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::NoTmInMembraneIntent)
        .expect("Soluble chain under Membrane intent must emit NO_TM_IN_MEMBRANE_INTENT");
    assert_eq!(
        no_tm.message,
        "0 α-helical transmembrane helices (Hessa ΔG_app) and no outer-membrane β-barrel signature detected under Membrane intent; sequence has a soluble globular hydropathy profile."
    );
    assert!(!no_tm.message.contains("are not detected"));

    // Short hydrophobic peptide MKFLVLLFNQ (pI ~8.75, Z ~+0.55) -> Info LOW_NET_CHARGE_PH74 (`INV-5`)
    let pep = parse_residues("MKFLVLLFNQ");
    let ch_pep = make_minimal_chain_dto(&pep);
    assert!(ch_pep.buf().active_pi > 7.90);
    assert!(ch_pep.buf().net_charge_ph74.abs() < 1.50);
    let diags_pep = build_test_chain_diagnostics(
        &ch_pep,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    let pep_buf = diags_pep
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::LowNetChargePh74)
        .expect("MKFLVLLFNQ must emit LOW_NET_CHARGE_PH74");
    assert_eq!(pep_buf.severity, ConstructDiagnosticSeverity::Info);
    assert!(!pep_buf.message.contains("Isoelectric precipitation zone"));
    assert!(
        !diags_pep
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::IsoelectricCrashPh74)
    );
}

/// Req 6b: Reflection-symmetric `BufferZoneVerdict` boundaries (`6.90`/`7.40`/`7.90`), empty-slice
/// pass, 2dp rounding-edge reconciliation, `NaN` fail-closed, and multimer cross-ref reconciliation.
#[test]
fn lane1b_req6_buffer_zone_verdict_symmetry_boundaries_and_multimer_reconciliation() {
    let soluble = parse_residues("MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");

    // 1. Symmetric active_pi == 7.90_f32 (non-empty curve, in_precipitation_zone == false) -> ISOELECTRIC_CRASH_PH74
    let mut ch_790 = make_minimal_chain_dto(&soluble);
    ch_790.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: 7.90_f32,
        net_charge_ph74: 2.50_f32,
        charge_curve_ph55_95: Some([2.50_f32; 17]),
        ..IsoelectricBufferAuditDto::default()
    });
    let diags_790 = build_test_chain_diagnostics(
        &ch_790,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    let crash_790 = diags_790
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::IsoelectricCrashPh74)
        .expect("active_pi == 7.90_f32 on non-empty curve must emit ISOELECTRIC_CRASH_PH74");
    assert_eq!(crash_790.severity, ConstructDiagnosticSeverity::Info);
    assert!(crash_790.message.contains("|7.40 - pI| <= 0.50"));

    // 2. Empty slice (active_pi == 7.0, is_empty_slice == true, in_precip == false) -> PASS
    let mut ch_empty = make_minimal_chain_dto(&soluble);
    ch_empty.buffer_audit = Some(evaluate_isoelectric_buffer_audit(&[]));
    let diags_empty = build_test_chain_diagnostics(
        &ch_empty,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    assert!(
        diags_empty
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::BufferSolubilityPh74Pass)
    );

    // 3. 2dp rounding boundary (in_precip == true, pI = 6.50, Z = -1.50) -> Info LOW_NET_CHARGE_PH74 (never PASS)
    let mut ch_round = make_minimal_chain_dto(&soluble);
    ch_round.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: true,
        active_pi: 6.50_f32,
        net_charge_ph74: -1.50_f32,
        charge_curve_ph55_95: Some([-1.496_f32; 17]),
        ..IsoelectricBufferAuditDto::default()
    });
    let diags_round = build_test_chain_diagnostics(
        &ch_round,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    assert!(diags_round.iter().any(|d| {
        d.code == AuditDiagnosticCode::LowNetChargePh74
            && d.severity == ConstructDiagnosticSeverity::Info
    }));
    assert!(
        !diags_round
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::BufferSolubilityPh74Pass)
    );

    // 4. NaN active_pi fails closed to Warning ISOELECTRIC_CRASH_PH74
    let mut ch_nan = make_minimal_chain_dto(&soluble);
    ch_nan.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: f32::NAN,
        net_charge_ph74: 3.0,
        ..IsoelectricBufferAuditDto::default()
    });
    let diags_nan = build_test_chain_diagnostics(
        &ch_nan,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    assert!(diags_nan.iter().any(|d| {
        d.code == AuditDiagnosticCode::IsoelectricCrashPh74
            && d.severity == ConstructDiagnosticSeverity::Warning
    }));
}

/// Req 6c: Multimer non-hydrophilic `LowNetChargeOnly` emits `Info LOW_NET_CHARGE_PH74` with
/// reconcilable complex co-lysis cross-references.
#[test]
fn lane1b_req6_multimer_low_net_charge_cross_ref_reconciliation() {
    let ch_pep = make_minimal_chain_dto(&parse_residues("MKFLVLLFNQ"));
    let pross = crate::chain_eval::RescueTrackOutcome::NotRequested;
    let serp = crate::chain_eval::RescueTrackOutcome::NotRequested;
    let surface_cys = crate::chain_eval::SurfaceCysEval::from_surface_audit(
        None,
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let linker_eval = crate::chain_eval::LinkerEvalOutcome::Unannotated;
    let crop_decision = crate::chain_eval::CropDecision::NotNeeded;
    let mut diags_multi = emit_slice_diagnostics(&AuditedSlice {
        chain: &ch_pep,
        vault_name: None,
        execution_mode: crate::chain_eval::ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::new(
            ConstructCompartmentIntent::Cytosolic,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        stoichiometry: ComplexStoichiometryKind::Heteromer,
        ortholog_ctx: crate::diagnostics::OrthologComplexContext::Heteromer {
            top_in_paired_species: false,
        },
        biology: derive_test_biology_class(&ch_pep),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: 0,
        clade_outcome: &crate::chain_eval::CladeEvalOutcome::NoCluster,
        fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        pross_outcome: &pross,
        serp_outcome: &serp,
        surface_cys_eval: &surface_cys,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        linker_eval: &linker_eval,
        crop_decision: &crop_decision,
        one_d_ctx: OneDDiagnosticsContext::default(),
        slice_kind: crate::diagnostics::SliceKind::FullConstruct,
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
    });
    reconcile_chain_isoelectric_cross_refs(
        &mut diags_multi,
        ComplexBufferDirective::NarrowWindow {
            ph_min: 6.50,
            ph_max: 6.75,
            optimal_ph: 6.60,
            recommended_buffer: "MES",
        },
    );
    let multi_low = diags_multi
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::LowNetChargePh74)
        .expect("Multimer low-charge subunit must emit Info LOW_NET_CHARGE_PH74");
    assert_eq!(multi_low.severity, ConstructDiagnosticSeverity::Info);
    assert_eq!(
        multi_low.category,
        ConstructDiagnosticCategory::BufferAndIsoelectric
    );
    assert!(
        multi_low
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("COMPLEX_BUFFER_PH_NARROW_WINDOW"))
    );
}
