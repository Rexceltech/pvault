use crate::coherence::*;
use crate::diagnostics::AuditDiagnosticCode;
use crate::dto::{
    AuditIssueDto, AuditIssueSeverity, ChainPassedChecksDto, ChainViabilityDto,
    ConstructAuditReportDto, ConstructDiagnosticItemDto, ConstructDomainSource,
    DiagnosticActionKind, PdbSubunitMappingDto, SharedPdbAssemblyDto,
    SynthesizedConstructVariantDto,
};
use pvault_core::biophysics::{
    CleavageMatureProfileDto, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, ConstructPreFlightStatus, DetectedTerminalTagDto,
    InterDomainLinkerAuditDto, IsoelectricBufferAuditDto, LinkerClass, TagTerminus,
    TerminalBoundaryCapAuditDto, TerminalTagKind, compute_soluble_core_crop,
};
use pvault_core::epistasis::{
    DmsDoubleMutantEntry, DmsSingleMutantEntry, DmsWindowTarget, WindowedDmsReport,
};
use pvault_core::types::{CentroidCol1, ConstructPos1, ConstructSpan1, PolypeptideSlice, Residue};
use pvault_query::service::ConstructRescueReportDto;

fn span(s: u16, e: u16) -> ConstructSpan1 {
    ConstructSpan1::from_raw_1based(s, e).expect("valid span")
}

fn pos(p: u16) -> ConstructPos1 {
    ConstructPos1::new(p).expect("valid pos")
}

fn minimal_chain(chain_id: u32) -> ChainViabilityDto {
    ChainViabilityDto {
        chain_id,
        identical_to_chain_id: None,
        header: format!("CHAIN_{chain_id}"),
        seq_len: 120,
        matched_accession: None,
        matched_seq_id: None,
        cluster_id: None,
        family_name: None,
        neff: Some(0.0),
        homolog_count: 0,
        has_signal_peptide: false,
        signal_peptide_provenance: None,
        signal_peptide_cleavage_pos: None,
        tm_helices: 0,
        coiled_coils: 0,
        longest_idr: 0,
        max_hydro_19: Some(0.0),
        gravy: Some(-0.3),
        cys_count: 0,
        aliphatic_index: Some(80.0),
        net_charge_ph74: Some(-4.0),
        protein_sol_score: Some(0.65),
        primary_template: None,
        status: ConstructPreFlightStatus::Pass,
        liability_motifs: Vec::new(),
        compartment_hints: Vec::new(),
        cofactors: Vec::new(),
        backup_orthologs: Vec::new(),
        cleavage_profile: Some(CleavageMatureProfileDto::default()),
        buffer_audit: Some(IsoelectricBufferAuditDto {
            in_precipitation_zone: false,
            active_pi: 5.5,
            net_charge_ph74: -4.0,
            ..IsoelectricBufferAuditDto::default()
        }),
        cropped_buffer_audit: None,
        boundary_cap_audit: Some(TerminalBoundaryCapAuditDto::default()),
        soluble_core_crop: Some(compute_soluble_core_crop(
            PolypeptideSlice::full_length(&[]),
        )),
        domains: Vec::new(),
        template_mutations: Vec::new(),
        putative_nglyc_positions: Vec::new(),
        inter_domain_linkers: Vec::new(),
        recommended_variants: Vec::new(),
        violations: Vec::new(),
        construct_fitness: None,
        surface_audit: None,
        construct_rescue: None,
        epistasis_gating_mode: None,
        epistasis: None,
    }
}

fn make_variant(
    variant_id: &str,
    isoelectric_point: f32,
    net_charge_ph74: f32,
) -> SynthesizedConstructVariantDto {
    SynthesizedConstructVariantDto {
        variant_id: variant_id.to_owned(),
        label: variant_id.to_owned(),
        rationale: String::new(),
        crop_span: span(1, 120),
        mature_span: None,
        mutations_applied: Vec::new(),
        mutation_count: 0,
        predicted_delta_sap_8a: 0.0,
        mw_da: 14_000.0,
        isoelectric_point,
        net_charge_ph74,
        gravy: -0.3,
        delta_gravy: 0.0,
        remaining_exposed_free_cys: 0,
        sequence: None,
        fasta_snippet: None,
    }
}

fn single_chain_report(chain: ChainViabilityDto) -> ConstructAuditReportDto {
    ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Cytosolic,
        chains: vec![chain],
        ..ConstructAuditReportDto::default()
    }
}

fn push_chain_pass(rep: &mut ConstructAuditReportDto, chain_id: u32, code: AuditDiagnosticCode) {
    if let Some(entry) = rep
        .checks
        .chain_passed
        .iter_mut()
        .find(|e| e.chain_id == chain_id)
    {
        entry.codes.push(code);
    } else {
        rep.checks.chain_passed.push(ChainPassedChecksDto {
            chain_id,
            codes: vec![code],
        });
    }
}

#[test]
fn empty_and_clean_reports_produce_zero_violations() {
    assert!(check_report_coherence(&ConstructAuditReportDto::default()).is_empty());

    let mut chain = minimal_chain(1);
    chain.cleavage_profile.as_mut().expect("cp").detected_tags = vec![DetectedTerminalTagDto {
        kind: TerminalTagKind::HisTag,
        terminus: TagTerminus::NTerm,
        span: span(1, 8),
    }];
    chain.inter_domain_linkers.push(InterDomainLinkerAuditDto {
        span: span(45, 54),
        sequence: "GGGGSGGGGS".to_owned(),
        linker_class: LinkerClass::FlexibleGs,
        protease_liability: None,
        end_to_end_distance_a: None,
        is_geometrically_strained: false,
    });
    chain
        .recommended_variants
        .push(make_variant("wt_cropped_core", 5.5, -4.0));
    chain
        .recommended_variants
        .push(make_variant("pross_conservative", 5.2, -5.0));

    let mut rep = single_chain_report(chain);
    push_chain_pass(
        &mut rep,
        1,
        AuditDiagnosticCode::RetainedAffinityTagDetected,
    );
    push_chain_pass(&mut rep, 1, AuditDiagnosticCode::InterDomainLinkerPass);
    assert!(check_report_coherence(&rep).is_empty());
}

#[test]
fn rule1_retained_affinity_tag_only_signal_peptide() {
    let mut chain = minimal_chain(1);
    chain.cleavage_profile.as_mut().expect("cp").detected_tags = vec![DetectedTerminalTagDto {
        kind: TerminalTagKind::SignalPeptide,
        terminus: TagTerminus::NTerm,
        span: span(1, 20),
    }];
    let mut rep = single_chain_report(chain);
    push_chain_pass(
        &mut rep,
        1,
        AuditDiagnosticCode::RetainedAffinityTagDetected,
    );
    let v = check_report_coherence(&rep);
    assert_eq!(v.len(), 1);
    assert_eq!(
        v[0].kind,
        CoherenceViolationKind::RetainedAffinityTagOnlySignalPeptide
    );
    assert_eq!(v[0].chain_id, Some(1));
}

#[test]
fn rule2_compartment_conflict_error_with_verified_co_complex_positive_and_negative() {
    let mut c1 = minimal_chain(1);
    c1.compartment_hints = vec!["Cytoplasm".to_owned()];
    let mut c2 = minimal_chain(2);
    c2.compartment_hints = vec!["Secreted".to_owned()];
    let mut c3 = minimal_chain(3);
    c3.compartment_hints = vec!["Cytoplasm".to_owned()];

    let conflict_diag = AuditIssueDto::for_complex(
        AuditIssueSeverity::Error,
        ConstructDiagnosticCategory::MultimerCoEvolution,
        AuditDiagnosticCode::MultimerCompartmentConflict,
        "Compartment mismatch".to_owned(),
    )
    .with_chain_ids(vec![1, 2, 3]);

    // Positive: both conflicting sides (1 intra + 2 extra) verified at >= 80% id in same PDB
    let mut rep_pos = ConstructAuditReportDto {
        chains: vec![c1.clone(), c2.clone()],
        issues: vec![conflict_diag.clone()],
        shared_pdb_assemblies: vec![SharedPdbAssemblyDto {
            pdb_id: "7XYZ".to_owned(),
            subunit_mappings: vec![
                PdbSubunitMappingDto {
                    query_chain_id: 1,
                    pdb_chain: "A".to_owned(),
                    template_accession: "7XYZ_A".to_owned(),
                    pct_id_1d: 92,
                    cov_query: 95,
                    tm_score: 0.91,
                },
                PdbSubunitMappingDto {
                    query_chain_id: 2,
                    pdb_chain: "B".to_owned(),
                    template_accession: "7XYZ_B".to_owned(),
                    pct_id_1d: 85,
                    cov_query: 90,
                    tm_score: 0.88,
                },
            ],
            max_pct_id_1d: 92,
            max_cov_query: 95,
            max_tm_score: 0.91,
        }],
        ..ConstructAuditReportDto::default()
    };
    let v_pos = check_report_coherence(&rep_pos);
    assert_eq!(v_pos.len(), 1);
    assert_eq!(
        v_pos[0].kind,
        CoherenceViolationKind::CompartmentConflictErrorWithVerifiedCoComplex
    );

    // Negative (a): 2-chain asymmetric identity (95% + 25%) -> NOT verified co-complex
    rep_pos.shared_pdb_assemblies[0].subunit_mappings[1].pct_id_1d = 25;
    assert!(
        check_report_coherence(&rep_pos).is_empty(),
        "asymmetric 95% + 25% PDB assembly must not flag verified co-complex"
    );

    // Negative (b): 3-chain partial same-compartment sub-assembly (1 intra + 3 intra in PDB, 2 extra excluded)
    let rep_partial_same = ConstructAuditReportDto {
        chains: vec![c1, c2, c3],
        issues: vec![conflict_diag],
        shared_pdb_assemblies: vec![SharedPdbAssemblyDto {
            pdb_id: "1A3N".to_owned(),
            subunit_mappings: vec![
                PdbSubunitMappingDto {
                    query_chain_id: 1,
                    pdb_chain: "A".to_owned(),
                    template_accession: "1A3N_A".to_owned(),
                    pct_id_1d: 98,
                    cov_query: 99,
                    tm_score: 0.95,
                },
                PdbSubunitMappingDto {
                    query_chain_id: 3,
                    pdb_chain: "B".to_owned(),
                    template_accession: "1A3N_B".to_owned(),
                    pct_id_1d: 96,
                    cov_query: 98,
                    tm_score: 0.94,
                },
            ],
            max_pct_id_1d: 98,
            max_cov_query: 99,
            max_tm_score: 0.95,
        }],
        ..ConstructAuditReportDto::default()
    };
    assert!(
        check_report_coherence(&rep_partial_same).is_empty(),
        "same-compartment intra+intra PDB sub-assembly must not falsely flag conflict with secreted chain #2"
    );
}

#[test]
fn rule3_pross_pass_on_membrane_omp_covers_pass_info_and_active_mutations() {
    // Case A: Cytosolic OMP + PROSS_SERP_RESCUE_NONE_NEEDED (Pass)
    let chain = minimal_chain(1);
    let mut rep_a = single_chain_report(chain.clone());
    rep_a.issues.push(AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        ConstructDiagnosticCategory::TopologyAndIntent,
        None,
        AuditDiagnosticCode::OmpBetaBarrelInCytosolic,
        "OMP in cytosolic".to_owned(),
    ));
    push_chain_pass(
        &mut rep_a,
        1,
        AuditDiagnosticCode::ProssSerpRescueNoneNeeded,
    );
    let v_a = check_report_coherence(&rep_a);
    assert_eq!(v_a.len(), 1);
    assert_eq!(v_a[0].kind, CoherenceViolationKind::ProssPassOnMembraneOmp);

    // Case B: Membrane OMP_BETA_BARREL_TOPOLOGY_CONFIRMED + PROSS_RESCUE_NONE_NEEDED (Info)
    let mut chain_b = chain;
    chain_b.protein_sol_score = None;
    let mut rep_b = single_chain_report(chain_b);
    rep_b.intent = ConstructCompartmentIntent::Membrane;
    push_chain_pass(
        &mut rep_b,
        1,
        AuditDiagnosticCode::OmpBetaBarrelTopologyConfirmed,
    );
    rep_b.issues.push(AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Info,
        ConstructDiagnosticCategory::EvolutionaryEpistasis,
        None,
        AuditDiagnosticCode::ProssRescueNoneNeeded,
        "PROSS none needed".to_owned(),
    ));
    let v_b = check_report_coherence(&rep_b);
    assert_eq!(v_b.len(), 1);
    assert_eq!(v_b[0].kind, CoherenceViolationKind::ProssPassOnMembraneOmp);

    // Case C: Secreted OMP + active pross_rescue_mutations
    let mut chain_c = minimal_chain(1);
    chain_c.protein_sol_score = None;
    chain_c.construct_rescue = Some(ConstructRescueReportDto {
        pross_rescue_mutations: vec![pvault_3d::ProssRescueMutationDto {
            position_1based: pos(40),
            wt_aa: 'L',
            target_aa: 'E',
            wt_sap_8a: 0.42,
            predicted_delta_sap_8a: -0.35,
            pssm_log2_odds: Some(1.2),
            homolog_freq_pct: Some(35),
            shannon_entropy_bits: Some(1.8),
            mpnn_ddg_log_odds: None,
        }],
        serp_patches: Vec::new(),
        pross_rescue_source: None,
        rescue_note: None,
    });
    let mut rep_c = single_chain_report(chain_c);
    rep_c.issues.push(AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        ConstructDiagnosticCategory::TopologyAndIntent,
        None,
        AuditDiagnosticCode::OmpBetaBarrelInSecreted,
        "OMP in secreted".to_owned(),
    ));
    let v_c = check_report_coherence(&rep_c);
    assert_eq!(v_c.len(), 1);
    assert_eq!(v_c[0].kind, CoherenceViolationKind::ProssPassOnMembraneOmp);
}

#[test]
fn rule4_uncaught_internal_tag_protease_ignores_unrelated_endogenous_sea() {
    let mut chain = minimal_chain(1);
    chain.cleavage_profile.as_mut().expect("cp").protease_site = Some("TEV (ENLYFQ↓X)".to_owned());
    chain.liability_motifs = vec![
        "@tev_protease (TEV Protease Cleavage Site [62..=68])".to_owned(),
        "@sea_autoproteolysis (SEA-Domain Autoproteolysis [88..=92])".to_owned(),
    ];
    let mut rep = single_chain_report(chain);
    push_chain_pass(&mut rep, 1, AuditDiagnosticCode::CleavableTagDetected);
    // Unrelated SEA endogenous autoproteolysis warning must NOT mask uncaught internal TEV site!
    rep.issues.push(AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        ConstructDiagnosticCategory::CleavageAndTermini,
        Some(span(88, 92)),
        AuditDiagnosticCode::EndogenousProteaseCleavageSite,
        "1 internal autoproteolytic processing motif(s) detected: @sea_autoproteolysis (SEA-Domain Autoproteolysis [88..=92])."
            .to_owned(),
    ));
    let v = check_report_coherence(&rep);
    assert_eq!(v.len(), 1);
    assert_eq!(
        v[0].kind,
        CoherenceViolationKind::UncaughtInternalTagProtease
    );

    // Once ENDOGENOUS_PROTEASE_CLEAVAGE_SITE cites @tev_protease, violation clears.
    rep.issues[0].message =
        "1 internal protease motif detected: @tev_protease (TEV [62..=68]).".to_owned();
    assert!(check_report_coherence(&rep).is_empty());

    // Also verifies HRV-3C (@hrv3c_prescission) and Thrombin (@thrombin_site).
    for (prot_site, motif) in [
        (
            "HRV-3C (LEVLFQ↓GP)",
            "@hrv3c_prescission (HRV-3C [45..=52])",
        ),
        ("Thrombin (LVPR↓GS)", "@thrombin_site (Thrombin [50..=55])"),
    ] {
        let mut ch = minimal_chain(1);
        ch.cleavage_profile.as_mut().expect("cp").protease_site = Some(prot_site.to_owned());
        ch.liability_motifs = vec![motif.to_owned()];
        let mut r = single_chain_report(ch);
        push_chain_pass(&mut r, 1, AuditDiagnosticCode::CleavableTagDetected);
        let res = check_report_coherence(&r);
        assert_eq!(res.len(), 1, "expected violation for {prot_site} / {motif}");
        assert_eq!(
            res[0].kind,
            CoherenceViolationKind::UncaughtInternalTagProtease
        );
    }
}

#[test]
fn rule5_synthesized_variant_induces_isoelectric_crash_positive_and_already_crashing_baseline() {
    // Positive: safe wt_cropped_core -> mutagenic variant pushes pI into [6.90, 7.90]
    let mut chain = minimal_chain(1);
    chain.recommended_variants = vec![
        make_variant("wt_cropped_core", 8.75, 2.5),
        make_variant("pross_aggressive", 7.40, 0.2),
    ];
    let v = check_report_coherence(&single_chain_report(chain));
    assert_eq!(v.len(), 1);
    assert_eq!(
        v[0].kind,
        CoherenceViolationKind::SynthesizedVariantInducesIsoelectricCrash
    );

    // Positive: steep-titration crash (pI = 7.10, Z = -2.0) also caught via BufferZoneVerdict!
    let mut chain_steep = minimal_chain(1);
    chain_steep.recommended_variants = vec![
        make_variant("wt_cropped_core", 5.80, -6.0),
        make_variant("serp_crystallography", 7.10, -2.0),
    ];
    let v_steep = check_report_coherence(&single_chain_report(chain_steep));
    assert_eq!(v_steep.len(), 1);
    assert_eq!(
        v_steep[0].kind,
        CoherenceViolationKind::SynthesizedVariantInducesIsoelectricCrash
    );

    // Negative: baseline is already IsoelectricCrash -> variant in crash zone is not newly induced
    let mut chain_already = minimal_chain(1);
    chain_already.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: true,
        active_pi: 7.35,
        net_charge_ph74: -0.2,
        ..IsoelectricBufferAuditDto::default()
    });
    chain_already.recommended_variants = vec![make_variant("cys_scrubbed", 7.35, -0.2)];
    assert!(check_report_coherence(&single_chain_report(chain_already)).is_empty());
}

#[test]
fn rule6_linker_pass_on_hydrophobic_collapse() {
    let mut chain = minimal_chain(1);
    chain.inter_domain_linkers.push(InterDomainLinkerAuditDto {
        span: span(40, 49),
        sequence: "VLVLGSLVLI".to_owned(),
        linker_class: LinkerClass::HydrophobicCollapseRisk,
        protease_liability: None,
        end_to_end_distance_a: None,
        is_geometrically_strained: false,
    });
    // Span-exact raw pre-finalization check
    let raw_pass = ConstructDiagnosticItemDto::for_chain(
        &chain,
        ConstructDiagnosticSeverity::Pass,
        ConstructDiagnosticCategory::CleavageAndTermini,
        Some(span(40, 49)),
        AuditDiagnosticCode::InterDomainLinkerPass,
        "Inter-domain linker pass".to_owned(),
    );
    let raw_v = check_raw_linker_pass_on_hydrophobic_collapse(&[chain.clone()], &[raw_pass]);
    assert_eq!(raw_v.len(), 1);
    assert_eq!(
        raw_v[0].kind,
        CoherenceViolationKind::LinkerPassOnHydrophobicCollapse
    );

    // Normalized wire check: catches both missing liability issue and spurious chain pass
    let mut rep = single_chain_report(chain);
    push_chain_pass(&mut rep, 1, AuditDiagnosticCode::InterDomainLinkerPass);
    let v = check_report_coherence(&rep);
    assert!(!v.is_empty());
    assert!(
        v.iter()
            .all(|x| x.kind == CoherenceViolationKind::LinkerPassOnHydrophobicCollapse)
    );
}

#[test]
fn rule7_n_degron_hrv3c_contradiction() {
    let mut chain = minimal_chain(1);
    chain.protein_sol_score = None;
    let mut rep = single_chain_report(chain);
    rep.host = pvault_core::biophysics::ExpressionHost::Mammalian;
    rep.issues.push(
        AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Info,
            ConstructDiagnosticCategory::CleavageAndTermini,
            Some(span(1, 2)),
            AuditDiagnosticCode::NDegronHalfLifeRisk,
            "Uninitiated cropped insert begins with destabilizing residue; prepend Met-Gly or use TEV/HRV-3C."
                .to_owned(),
        )
        .with_remediation(
            "Use TEV (ENLYFQ|G) leaving a stabilizing Gly scar (avoid HRV-3C, which leaves a Gly-Pro GID4 Pro/N-degron).",
        ),
    );
    let v = check_report_coherence(&rep);
    assert_eq!(v.len(), 1);
    assert_eq!(v[0].kind, CoherenceViolationKind::NDegronHrv3cContradiction);
}

#[test]
fn rule8_dms_scored_inside_stripped_tag_covers_singles_and_doubles() {
    let mut chain = minimal_chain(1);
    let cp = chain.cleavage_profile.as_mut().expect("cp");
    cp.cleavage_pos = Some(pos(14));
    cp.mature_span = Some(span(15, 120));
    let mut rep = single_chain_report(chain);
    rep.dms_window = Some(WindowedDmsReport {
        target: DmsWindowTarget::Construct { span: span(1, 25) },
        centroid_span: None,
        window_cols: 10,
        evaluated_single_mutants: 1,
        evaluated_double_mutants: 1,
        mutable_columns_count: 10,
        locked_columns_count: 0,
        locked_columns_hex: Some(String::new()),
        fitness_source: None,
        top_single_mutants: vec![DmsSingleMutantEntry {
            rank: 1,
            centroid_col: Some(CentroidCol1::new(5).expect("col")),
            construct_pos: Some(pos(10)),
            wt_aa: 'H',
            mut_aa: 'A',
            mutation_code: "H10A".to_owned(),
            composite_score: 0.5,
            delta_log_odds: 0.5,
            epistatic_penalty: 0.0,
            ultraconserved: false,
        }],
        top_double_mutants: vec![DmsDoubleMutantEntry {
            rank: 1,
            centroid_col_i: CentroidCol1::new(5).expect("col"),
            construct_pos_i: Some(pos(12)),
            wt_i: 'Q',
            mut_i: 'G',
            centroid_col_j: CentroidCol1::new(18).expect("col"),
            construct_pos_j: Some(pos(20)),
            wt_j: 'A',
            mut_j: 'V',
            mutation_code: "Q12G+A20V".to_owned(),
            composite_score: 0.7,
            delta_log_odds: 0.6,
            epistatic_synergy: 0.1,
            mutual_info_apc_bits: 0.25,
        }],
    });

    let v = check_report_coherence(&rep);
    assert_eq!(
        v.len(),
        2,
        "must flag both offending single and double mutants: {v:?}"
    );
    assert!(
        v.iter()
            .all(|x| x.kind == CoherenceViolationKind::DmsScoredInsideStrippedTag)
    );

    // Moving all positions inside mature_span (15..=120) clears violations.
    let dms = rep.dms_window.as_mut().expect("dms");
    dms.top_single_mutants[0].construct_pos = Some(pos(15));
    dms.top_double_mutants[0].construct_pos_i = Some(pos(16));
    assert!(check_report_coherence(&rep).is_empty());
}

#[test]
fn rule9_strip_signal_exceeds_cleavage_pos_positive_and_negative() {
    let mut chain = minimal_chain(1);
    chain.seq_len = 154;
    chain.has_signal_peptide = true;
    chain.signal_peptide_cleavage_pos = Some(pos(25));

    // Positive: MHHHHHH-Lysozyme 4-aa overshoot (`30:154` > `25 + 1 = 26`).
    let mut chain_sec = chain.clone();
    chain_sec.protein_sol_score = None;
    let mut rep = single_chain_report(chain_sec);
    rep.intent = ConstructCompartmentIntent::Secreted;
    rep.issues.push(
        AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::TopologyAndIntent,
            Some(span(1, 25)),
            AuditDiagnosticCode::MisorderedTagBeforeSignalPeptide,
            "Misordered tag before signal peptide".to_owned(),
        )
        .with_action(DiagnosticActionKind::StripSignal, "30:154"),
    );
    let v = check_report_coherence(&rep);
    assert_eq!(v.len(), 1);
    assert_eq!(
        v[0].kind,
        CoherenceViolationKind::StripSignalExceedsCleavagePos
    );

    // Positive: SignalPeptideInCytosolic overshoot (`27:154` > `26`).
    let mut rep_cyto = single_chain_report(chain);
    rep_cyto.issues.push(
        AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::TopologyAndIntent,
            Some(span(1, 25)),
            AuditDiagnosticCode::SignalPeptideInCytosolic,
            "SP retained under cytosolic intent".to_owned(),
        )
        .with_action(DiagnosticActionKind::StripSignal, "27:154"),
    );
    let v_cyto = check_report_coherence(&rep_cyto);
    assert_eq!(v_cyto.len(), 1);
    assert_eq!(
        v_cyto[0].kind,
        CoherenceViolationKind::StripSignalExceedsCleavagePos
    );

    // Negative: Exact boundary `26:154` (`cleavage_pos + 1`) passes cleanly.
    rep.issues[0].action_payload = Some("26:154".to_owned());
    assert!(check_report_coherence(&rep).is_empty());

    // Negative: Malformed payload does not panic and does not false-positive.
    rep.issues[0].action_payload = Some("bad_payload".to_owned());
    assert!(check_report_coherence(&rep).is_empty());
}

#[test]
fn rule10_crop_bisects_intact_domain_positive_negative_and_whole_precursor_sp() {
    use crate::dto::ConstructDomainSpanDto;
    use pvault_core::biophysics::SolubleCoreCropDto;

    // Positive: CYP3A4 PF00067 (38..=493) sliced at 242..=503 (excises 204 aa).
    let mut cyp = minimal_chain(1);
    cyp.seq_len = 503;
    cyp.domains.push(ConstructDomainSpanDto {
        span: span(38, 493),
        source: ConstructDomainSource::PfamPdom,
        label: "PF00067".to_owned(),
    });
    cyp.soluble_core_crop = Some(SolubleCoreCropDto {
        recommended_span: Some(span(242, 503)),
        crop_applied: true,
        trimmed_n_term_residues: 241,
        trimmed_c_term_residues: 0,
        signal_peptide_cleavage_pos: None,
        topology_spans: Vec::new(),
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    });
    let v_cyp = check_report_coherence(&single_chain_report(cyp.clone()));
    assert_eq!(v_cyp.len(), 1);
    assert_eq!(
        v_cyp[0].kind,
        CoherenceViolationKind::CropBisectsIntactDomain
    );

    let set_crop_start = |ch: &mut ChainViabilityDto, start1: u16, end1: u16| {
        let crop = ch.soluble_core_crop.as_mut().expect("crop");
        crop.recommended_span = Some(span(start1, end1));
        crop.trimmed_n_term_residues = start1 - 1;
    };

    // Negative: Clean terminal-TM crop `28..=503` leaves PF00067 intact.
    set_crop_start(&mut cyp, 28, 503);
    assert!(check_report_coherence(&single_chain_report(cyp.clone())).is_empty());

    // Negative: Small 19-aa fuzz (< 20 aa) inside domain passes cleanly; exact 20 aa fails.
    set_crop_start(&mut cyp, 57, 503);
    assert!(check_report_coherence(&single_chain_report(cyp.clone())).is_empty());
    set_crop_start(&mut cyp, 58, 503);
    assert_eq!(
        check_report_coherence(&single_chain_report(cyp.clone())).len(),
        1
    );

    // Negative: Disjoint second domain excluded intact (multi-domain receptor ectodomain crop).
    let mut rtk = minimal_chain(1);
    rtk.seq_len = 700;
    rtk.domains = vec![
        ConstructDomainSpanDto {
            span: span(30, 400),
            source: ConstructDomainSource::PfamPdom,
            label: "PF_ECTO".to_owned(),
        },
        ConstructDomainSpanDto {
            span: span(460, 690),
            source: ConstructDomainSource::PfamPdom,
            label: "PF_KINASE".to_owned(),
        },
    ];
    rtk.soluble_core_crop = Some(SolubleCoreCropDto {
        recommended_span: Some(span(25, 410)),
        crop_applied: true,
        trimmed_n_term_residues: 24,
        trimmed_c_term_residues: 290,
        signal_peptide_cleavage_pos: None,
        topology_spans: Vec::new(),
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    });
    assert!(check_report_coherence(&single_chain_report(rtk)).is_empty());

    // Negative (INV-W1B-SP-CLAMP-1): Whole-precursor [1..=seq_len] PfamPdom envelope with
    // pure 25-aa SP excision (`26..=220`) passes cleanly, while cutting 20 aa past SP (`46..=220`) fails.
    let mut hormone = minimal_chain(1);
    hormone.seq_len = 220;
    hormone.has_signal_peptide = true;
    hormone.signal_peptide_cleavage_pos = Some(pos(25));
    hormone.domains.push(ConstructDomainSpanDto {
        span: span(1, 220),
        source: ConstructDomainSource::PfamPdom,
        label: "PF00103".to_owned(),
    });
    hormone.soluble_core_crop = Some(SolubleCoreCropDto {
        recommended_span: Some(span(26, 220)),
        crop_applied: true,
        trimmed_n_term_residues: 25,
        trimmed_c_term_residues: 0,
        signal_peptide_cleavage_pos: Some(pos(25)),
        topology_spans: Vec::new(),
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    });
    assert!(check_report_coherence(&single_chain_report(hormone.clone())).is_empty());
    {
        let crop = hormone.soluble_core_crop.as_mut().expect("crop");
        crop.recommended_span = Some(span(46, 220));
        crop.trimmed_n_term_residues = 45;
    }
    let v_hormone = check_report_coherence(&single_chain_report(hormone));
    assert_eq!(v_hormone.len(), 1);
    assert_eq!(
        v_hormone[0].kind,
        CoherenceViolationKind::CropBisectsIntactDomain
    );
}

#[test]
fn rule11_crop_leaves_all_idr_positive_and_negative() {
    use pvault_core::biophysics::{
        DisorderSpanProvenance, SolubleCoreCropDto, TopologySpanDto, TopologySpanKind,
    };

    // Positive: 100%-IDR chain (Tau-like) cropped to 244..=372 while full chain is IDR.
    let mut tau = minimal_chain(1);
    tau.seq_len = 758;
    tau.longest_idr = 758;
    tau.soluble_core_crop = Some(SolubleCoreCropDto {
        recommended_span: Some(span(244, 372)),
        crop_applied: true,
        trimmed_n_term_residues: 243,
        trimmed_c_term_residues: 386,
        signal_peptide_cleavage_pos: None,
        topology_spans: vec![TopologySpanDto {
            kind: TopologySpanKind::LowComplexityIdr,
            span: span(1, 758),
            peak_score: 0.9,
            provenance: Some(DisorderSpanProvenance::Fallback1d),
            oligomer_state: None,
            heptad_stutters: None,
        }],
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    });
    let v_tau = check_report_coherence(&single_chain_report(tau.clone()));
    assert_eq!(v_tau.len(), 1);
    assert_eq!(v_tau[0].kind, CoherenceViolationKind::CropLeavesAllIdr);

    // Positive: empty topology_spans with longest_idr >= seq_len also catches all-IDR crop.
    let mut tau_empty_spans = tau.clone();
    tau_empty_spans
        .soluble_core_crop
        .as_mut()
        .expect("crop")
        .topology_spans
        .clear();
    assert_eq!(
        check_report_coherence(&single_chain_report(tau_empty_spans)).len(),
        1
    );

    // Negative: crop abstained (`crop_applied == false`) on 100%-IDR chain passes cleanly.
    tau.soluble_core_crop.as_mut().expect("crop").crop_applied = false;
    assert!(check_report_coherence(&single_chain_report(tau.clone())).is_empty());

    // Negative: partial IDR chain (`longest_idr < seq_len`) cropping IDR tail away passes cleanly.
    tau.longest_idr = 200;
    tau.soluble_core_crop.as_mut().expect("crop").crop_applied = true;
    assert!(check_report_coherence(&single_chain_report(tau)).is_empty());
}

fn make_serp_test_report(
    patch: pvault_3d::SerpPatchDto,
    muts: Vec<crate::dto::VariantMutationDto>,
) -> ConstructAuditReportDto {
    let mut ch = minimal_chain(1);
    ch.construct_rescue = Some(ConstructRescueReportDto {
        pross_rescue_mutations: Vec::new(),
        serp_patches: vec![patch],
        rescue_note: None,
        pross_rescue_source: None,
    });
    let mut v = make_variant("serp_crystallography", 5.5, -4.0);
    v.mutations_applied = muts;
    v.mutation_count = u16::try_from(v.mutations_applied.len()).expect("len");
    ch.recommended_variants = vec![v];
    single_chain_report(ch)
}

#[test]
fn rule12_serp_trevino_guard_hydrophilic_and_mixed_regimes() {
    use crate::dto::VariantMutationDto;
    use pvault_3d::SerpPatchDto;

    // 1. Hydrophilic unguarded regime (mean_sap < 0.65, guarded=false) with canonical K/E/Q -> A: PASS.
    let rep_hydrophilic = make_serp_test_report(
        SerpPatchDto {
            span: span(40, 44),
            motif: "KEQKK".to_owned(),
            mean_hse_up: 3.0,
            mean_sap_8a: 0.25,
            mean_shannon_entropy_bits: 1.8,
            trevino_solubility_guarded: false,
            suggested_substitutions: vec!["K40A".to_owned(), "E41A".to_owned()],
        },
        vec![
            VariantMutationDto {
                expressed_pos: pos(40),
                wt: Residue::K,
                alt: Residue::A,
            },
            VariantMutationDto {
                expressed_pos: pos(41),
                wt: Residue::E,
                alt: Residue::A,
            },
        ],
    );
    assert!(check_report_coherence(&rep_hydrophilic).is_empty());

    // 2. Per-residue mixed-guard regime (mean_sap < 0.65, guarded=true):
    //    K40A authorized by suggested_substitutions (E42 retained) -> PASS.
    let mixed_patch = SerpPatchDto {
        span: span(40, 42),
        motif: "KGE".to_owned(),
        mean_hse_up: 2.0,
        mean_sap_8a: 0.45,
        mean_shannon_entropy_bits: 1.8,
        trevino_solubility_guarded: true,
        suggested_substitutions: vec!["K40A".to_owned()],
    };
    let rep_mixed_ok = make_serp_test_report(
        mixed_patch.clone(),
        vec![VariantMutationDto {
            expressed_pos: pos(40),
            wt: Residue::K,
            alt: Residue::A,
        }],
    );
    assert!(check_report_coherence(&rep_mixed_ok).is_empty());

    //    Mutating retained E42 -> A without suggested_substitutions authorization -> FAIL.
    let rep_mixed_bad_e = make_serp_test_report(
        mixed_patch,
        vec![
            VariantMutationDto {
                expressed_pos: pos(40),
                wt: Residue::K,
                alt: Residue::A,
            },
            VariantMutationDto {
                expressed_pos: pos(42),
                wt: Residue::E,
                alt: Residue::A,
            },
        ],
    );
    let v_mixed = check_report_coherence(&rep_mixed_bad_e);
    assert_eq!(v_mixed.len(), 1);
    assert_eq!(
        v_mixed[0].kind,
        CoherenceViolationKind::SerpVariantIgnoresTrevinoGuard
    );

    //    Downgrading guarded K40S to K40A -> FAIL.
    let rep_downgrade = make_serp_test_report(
        SerpPatchDto {
            span: span(40, 43),
            motif: "KEQK".to_owned(),
            mean_hse_up: 3.0,
            mean_sap_8a: 0.50,
            mean_shannon_entropy_bits: 1.8,
            trevino_solubility_guarded: true,
            suggested_substitutions: vec!["K40S".to_owned(), "Q42T".to_owned()],
        },
        vec![VariantMutationDto {
            expressed_pos: pos(40),
            wt: Residue::K,
            alt: Residue::A,
        }],
    );
    assert_eq!(check_report_coherence(&rep_downgrade).len(), 1);
}

#[test]
fn rule12_serp_trevino_guard_window_hydrophobic_and_summary_abstention() {
    use crate::dto::VariantMutationDto;
    use pvault_3d::SerpPatchDto;

    // 1. Window-level hydrophobic regime (mean_sap >= 0.65): guarded=true with polar K->S, Q->T -> PASS.
    let rep_win_ok = make_serp_test_report(
        SerpPatchDto {
            span: span(50, 53),
            motif: "KEQK".to_owned(),
            mean_hse_up: 3.0,
            mean_sap_8a: 0.72,
            mean_shannon_entropy_bits: 1.8,
            trevino_solubility_guarded: true,
            suggested_substitutions: vec!["K50S".to_owned(), "Q52T".to_owned()],
        },
        vec![
            VariantMutationDto {
                expressed_pos: pos(50),
                wt: Residue::K,
                alt: Residue::S,
            },
            VariantMutationDto {
                expressed_pos: pos(52),
                wt: Residue::Q,
                alt: Residue::T,
            },
        ],
    );
    assert!(check_report_coherence(&rep_win_ok).is_empty());

    // 2. mean_sap >= 0.65 with guarded=false -> FAIL.
    let rep_win_unguarded = make_serp_test_report(
        SerpPatchDto {
            span: span(50, 53),
            motif: "KEQK".to_owned(),
            mean_hse_up: 3.0,
            mean_sap_8a: 0.65,
            mean_shannon_entropy_bits: 1.8,
            trevino_solubility_guarded: false,
            suggested_substitutions: vec!["K50S".to_owned()],
        },
        vec![VariantMutationDto {
            expressed_pos: pos(50),
            wt: Residue::K,
            alt: Residue::S,
        }],
    );
    let v_unguarded = check_report_coherence(&rep_win_unguarded);
    assert_eq!(v_unguarded.len(), 1);
    assert_eq!(
        v_unguarded[0].kind,
        CoherenceViolationKind::SerpVariantIgnoresTrevinoGuard
    );

    // 3. mean_sap >= 0.65, guarded=true, yet applied E51A -> FAIL.
    let rep_win_bad_mut = make_serp_test_report(
        SerpPatchDto {
            span: span(50, 53),
            motif: "KEQK".to_owned(),
            mean_hse_up: 3.0,
            mean_sap_8a: 0.80,
            mean_shannon_entropy_bits: 1.8,
            trevino_solubility_guarded: true,
            suggested_substitutions: vec!["K50S".to_owned()],
        },
        vec![VariantMutationDto {
            expressed_pos: pos(51),
            wt: Residue::E,
            alt: Residue::A,
        }],
    );
    assert_eq!(check_report_coherence(&rep_win_bad_mut).len(), 1);

    // 4. Summary mode (`construct_rescue == None`) abstains cleanly.
    let mut ch_summary = minimal_chain(1);
    ch_summary.construct_rescue = None;
    ch_summary.recommended_variants = vec![make_variant("serp_crystallography", 5.5, -4.0)];
    assert!(check_report_coherence(&single_chain_report(ch_summary)).is_empty());
}

#[test]
fn rule13_solubility_low_warning_with_enhancer_tag_positive_negative_and_post_crop_scoping() {
    use crate::dto::{AuditChecksSummaryDto, PostCropDeltaDto};
    use pvault_core::biophysics::{
        CleavageMatureProfileDto, DetectedTerminalTagDto, SolubleCoreCropDto, TagTerminus,
        TerminalTagKind,
    };

    let mk_crop = |rec: ConstructSpan1| SolubleCoreCropDto {
        recommended_span: Some(rec),
        crop_applied: true,
        trimmed_n_term_residues: rec.start_1based() - 1,
        trimmed_c_term_residues: 450 - rec.end_1based(),
        signal_peptide_cleavage_pos: None,
        topology_spans: Vec::new(),
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    };
    let mk_enhancer_chain = |rec_span: Option<ConstructSpan1>| {
        let mut ch = minimal_chain(1);
        ch.seq_len = 450;
        ch.cleavage_profile = Some(CleavageMatureProfileDto {
            detected_tags: vec![DetectedTerminalTagDto {
                kind: TerminalTagKind::Mbp,
                terminus: TagTerminus::NTerm,
                span: span(1, 200),
            }],
            ..CleavageMatureProfileDto::default()
        });
        ch.soluble_core_crop = rec_span.map(mk_crop);
        ch
    };
    let mk_sol_issue = |sev: AuditIssueSeverity, rem: &str| {
        AuditIssueDto::for_chain(
            1,
            sev,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            None,
            AuditDiagnosticCode::CytosolicExpressionSolubilityLow,
            "Low predicted solubility".to_owned(),
        )
        .with_remediation(rem)
    };

    // 1. Positive: Warning on raw report when MBP enhancer is attached -> violation.
    let mut rep_warn = single_chain_report(mk_enhancer_chain(None));
    rep_warn.issues.push(mk_sol_issue(
        AuditIssueSeverity::Warning,
        "Post-cleavage precipitation risk after MBP removal.",
    ));
    let v1 = check_report_coherence(&rep_warn);
    assert_eq!(v1.len(), 1);
    assert_eq!(
        v1[0].kind,
        CoherenceViolationKind::SolubilityLowWarningWithEnhancerTag
    );

    // 2. Positive: Info severity with stale "Fuse to an N-terminal solubility enhancer" remediation -> violation.
    let mut rep_stale = single_chain_report(mk_enhancer_chain(None));
    rep_stale.issues.push(mk_sol_issue(
        AuditIssueSeverity::Info,
        "Fuse to an N-terminal solubility enhancer (His6-MBP).",
    ));
    assert_eq!(
        check_report_coherence(&rep_stale)[0].kind,
        CoherenceViolationKind::SolubilityLowWarningWithEnhancerTag
    );

    // 3. Negative: Info severity + post-cleavage remediation passes cleanly.
    let mut rep_ok = single_chain_report(mk_enhancer_chain(None));
    rep_ok.issues.push(mk_sol_issue(
        AuditIssueSeverity::Info,
        "Monitor post-cleavage precipitation after MBP removal.",
    ));
    assert!(check_report_coherence(&rep_ok).is_empty());

    // 4. Post-crop scoping: when crop EXCISES MBP (`221..=450`), Warning in `post_crop` is VALID.
    let mut rep_excised = single_chain_report(mk_enhancer_chain(Some(span(221, 450))));
    rep_excised.post_crop = Some(PostCropDeltaDto {
        issues: vec![mk_sol_issue(AuditIssueSeverity::Warning, "Excised MBP.")],
        resolved_codes: Vec::new(),
        checks: AuditChecksSummaryDto::default(),
        evaluated_chain_ids: vec![1],
    });
    assert!(check_report_coherence(&rep_excised).is_empty());

    // 5. Post-crop scoping: when crop RETAINS MBP (`1..=435`), Warning in `post_crop` MUST FAIL.
    let mut rep_retained = single_chain_report(mk_enhancer_chain(Some(span(1, 435))));
    rep_retained.post_crop = Some(PostCropDeltaDto {
        issues: vec![mk_sol_issue(AuditIssueSeverity::Warning, "Retained MBP.")],
        resolved_codes: Vec::new(),
        checks: AuditChecksSummaryDto::default(),
        evaluated_chain_ids: vec![1],
    });
    assert_eq!(
        check_report_coherence(&rep_retained)[0].kind,
        CoherenceViolationKind::SolubilityLowWarningWithEnhancerTag
    );
}

#[test]
fn rule14_crop_span_frame_accounting_mismatch_positive_and_negative() {
    use pvault_core::biophysics::SolubleCoreCropDto;

    // 1. Positive: silent tag deletion (`recommended_span: 227..=435`, `trimmed_n: 0`, `trimmed_c: 15`, `seq_len: 450`).
    let mut ch = minimal_chain(1);
    ch.seq_len = 450;
    ch.soluble_core_crop = Some(SolubleCoreCropDto {
        recommended_span: Some(span(227, 435)),
        crop_applied: true,
        trimmed_n_term_residues: 0,
        trimmed_c_term_residues: 15,
        signal_peptide_cleavage_pos: None,
        topology_spans: Vec::new(),
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    });
    let v1 = check_report_coherence(&single_chain_report(ch.clone()));
    assert_eq!(v1.len(), 1);
    assert_eq!(
        v1[0].kind,
        CoherenceViolationKind::CropSpanFrameAccountingMismatch
    );

    // 2. Negative: cloneable crop preserving GST (`1..=435`, `trimmed_n: 0`, `trimmed_c: 15`) + valid `wt_cropped_core`.
    ch.soluble_core_crop = Some(SolubleCoreCropDto {
        recommended_span: Some(span(1, 435)),
        crop_applied: true,
        trimmed_n_term_residues: 0,
        trimmed_c_term_residues: 15,
        signal_peptide_cleavage_pos: None,
        topology_spans: Vec::new(),
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    });
    let mut wt_crop = make_variant("wt_cropped_core", 6.2, -3.0);
    wt_crop.crop_span = span(1, 435);
    wt_crop.mature_span = Some(span(227, 435));
    ch.recommended_variants = vec![wt_crop];
    assert!(check_report_coherence(&single_chain_report(ch.clone())).is_empty());

    // 3. Positive: `wt_cropped_core.mature_span` escapes `crop_span` -> violation.
    ch.recommended_variants[0].mature_span = Some(span(227, 450));
    let v3 = check_report_coherence(&single_chain_report(ch));
    assert_eq!(v3.len(), 1);
    assert_eq!(
        v3[0].kind,
        CoherenceViolationKind::CropSpanFrameAccountingMismatch
    );
}

#[test]
fn rule15_free_dithiol_on_occupied_3d_cys_positive_and_negative() {
    use crate::dto::ChainSurfaceAuditDto;
    use pvault_3d::DisulfideCysPairDto;

    let make_sa = |pairs: Vec<DisulfideCysPairDto>, metals: Vec<ConstructPos1>| {
        let pair_count = u16::try_from(pairs.len()).unwrap_or(0);
        ChainSurfaceAuditDto {
            max_sap_8a: 0.0,
            folded_surface_residues_count: 100,
            disulfide_pairs: pairs,
            disulfide_pairs_total_count: pair_count,
            interchain_disulfide_cysteines_count: 0,
            exposed_free_cysteines: Vec::new(),
            exposed_free_cysteines_total_count: 0,
            buried_free_cysteines_count: 0,
            metal_coordinated_cysteines_count: u16::try_from(metals.len()).unwrap_or(0),
            metal_coordinated_residues: metals,
            protected_interface_residues_count: 0,
            template_accession: None,
            template_source: None,
            template_coverage_pct: None,
            projected_domains: Vec::new(),
        }
    };

    // 1. Positive (disulfide-occupied endpoints 187 & 190 -> violation)
    let mut ch_ss = minimal_chain(1);
    ch_ss.seq_len = 220;
    ch_ss.liability_motifs = vec!["@free_dithiol_cx2c (Free Dithiol CxxC [187..=190])".to_owned()];
    ch_ss.surface_audit = Some(make_sa(
        vec![
            DisulfideCysPairDto {
                res_i_1based: ConstructPos1::new(187).expect("pos"),
                res_j_1based: ConstructPos1::new(201).expect("pos"),
                cb_distance_a: 3.9,
                ca_distance_a: 5.5,
            },
            DisulfideCysPairDto {
                res_i_1based: ConstructPos1::new(190).expect("pos"),
                res_j_1based: ConstructPos1::new(210).expect("pos"),
                cb_distance_a: 4.0,
                ca_distance_a: 5.6,
            },
        ],
        Vec::new(),
    ));
    let v_ss = check_report_coherence(&single_chain_report(ch_ss));
    assert_eq!(v_ss.len(), 1);
    assert_eq!(
        v_ss[0].kind,
        CoherenceViolationKind::FreeDithiolOnOccupied3dCys
    );

    // 2. Positive (metal-coordinated endpoints 48 & 51 -> violation)
    let mut ch_met = minimal_chain(1);
    ch_met.liability_motifs = vec!["@free_dithiol_cx2c (Free Dithiol CxxC [48..=51])".to_owned()];
    ch_met.surface_audit = Some(make_sa(
        Vec::new(),
        vec![
            ConstructPos1::new(48).expect("pos"),
            ConstructPos1::new(51).expect("pos"),
        ],
    ));
    let v_met = check_report_coherence(&single_chain_report(ch_met));
    assert_eq!(v_met.len(), 1);
    assert_eq!(
        v_met[0].kind,
        CoherenceViolationKind::FreeDithiolOnOccupied3dCys
    );

    // 3. Negative (only one endpoint occupied -> genuinely free dithiol half, allowed)
    let mut ch_half = minimal_chain(1);
    ch_half.liability_motifs = vec!["@free_dithiol_cx2c (Free Dithiol CxxC [48..=51])".to_owned()];
    ch_half.surface_audit = Some(make_sa(
        Vec::new(),
        vec![ConstructPos1::new(48).expect("pos")],
    ));
    assert!(check_report_coherence(&single_chain_report(ch_half)).is_empty());
}

#[test]
fn rule16_dms_mutant_on_locked_column_construct_and_centroid() {
    use pvault_core::epistasis::{
        DmsDoubleMutantEntry, DmsSingleMutantEntry, DmsWindowTarget, WindowedDmsReport,
    };
    use pvault_core::types::{CentroidCol1, CentroidColSpan1};

    // Construct frame: span 10..=15, bit 2 (pos 12) locked (`0x4`).
    let mut rep = single_chain_report(minimal_chain(1));
    rep.dms_window = Some(WindowedDmsReport {
        target: DmsWindowTarget::Construct { span: span(10, 15) },
        centroid_span: CentroidColSpan1::from_raw_1based(10, 15),
        window_cols: 6,
        evaluated_single_mutants: 95,
        evaluated_double_mutants: 0,
        mutable_columns_count: 5,
        locked_columns_count: 1,
        locked_columns_hex: Some("0x0000000000000004".to_owned()),
        top_single_mutants: vec![DmsSingleMutantEntry {
            rank: 1,
            centroid_col: CentroidCol1::new(12),
            construct_pos: ConstructPos1::new(12),
            wt_aa: 'G',
            mut_aa: 'A',
            mutation_code: "G12A".to_owned(),
            composite_score: 0.5,
            delta_log_odds: 0.5,
            epistatic_penalty: 0.0,
            ultraconserved: false,
        }],
        top_double_mutants: Vec::new(),
        fitness_source: None,
    });
    let v1 = check_report_coherence(&rep);
    assert_eq!(v1.len(), 1);
    assert_eq!(v1[0].kind, CoherenceViolationKind::DmsMutantOnLockedColumn);

    // Mutable position 13 (bit 3) passes cleanly.
    if let Some(dms) = rep.dms_window.as_mut() {
        dms.top_single_mutants[0].construct_pos = ConstructPos1::new(13);
        dms.top_single_mutants[0].centroid_col = CentroidCol1::new(13);
        dms.top_single_mutants[0].mutation_code = "A13V".to_owned();
    }
    assert!(check_report_coherence(&rep).is_empty());

    // Centroid frame double mutant touching locked bit 0 (col 20) triggers violation.
    rep.dms_window = Some(WindowedDmsReport {
        target: DmsWindowTarget::Centroid {
            span: CentroidColSpan1::from_raw_1based(20, 25).expect("cspan"),
        },
        centroid_span: CentroidColSpan1::from_raw_1based(20, 25),
        window_cols: 6,
        evaluated_single_mutants: 95,
        evaluated_double_mutants: 10,
        mutable_columns_count: 5,
        locked_columns_count: 1,
        locked_columns_hex: Some("0x0000000000000001".to_owned()),
        top_single_mutants: Vec::new(),
        top_double_mutants: vec![DmsDoubleMutantEntry {
            rank: 1,
            centroid_col_i: CentroidCol1::new(20).expect("col"),
            construct_pos_i: None,
            wt_i: 'G',
            mut_i: 'A',
            centroid_col_j: CentroidCol1::new(23).expect("col"),
            construct_pos_j: None,
            wt_j: 'L',
            mut_j: 'V',
            mutation_code: "G20A+L23V".to_owned(),
            composite_score: 0.4,
            delta_log_odds: 0.2,
            epistatic_synergy: 0.2,
            mutual_info_apc_bits: 0.3,
        }],
        fitness_source: None,
    });
    let v2 = check_report_coherence(&rep);
    assert_eq!(v2.len(), 1);
    assert_eq!(v2[0].kind, CoherenceViolationKind::DmsMutantOnLockedColumn);
}

#[test]
fn rule17_violation_cofactor_contact_without_cofactor_positive_and_negative() {
    use crate::dto::{
        CofactorAnnotationDto, CofactorProvenance, ConstructColumnViolationDto,
        ConstructDefectKind, SkippedCheckDto,
    };
    use pvault_core::types::{CentroidCol1, CofactorClass};
    use pvault_query::reader::ViolationSeverityTier;

    let mk_viol = |in_contact: bool| ConstructColumnViolationDto {
        centroid_col_1based: CentroidCol1::new(17).expect("col"),
        conserved_residue: "T".to_owned(),
        shannon_entropy_bits: 0.3,
        clade_occupancy: 0.98,
        in_cofactor_contact: in_contact,
        defect_kind: ConstructDefectKind::Substituted,
        query_pos_1based: ConstructPos1::new(17),
        actual_residue: Some("A".to_owned()),
        severity_tier: ViolationSeverityTier::ConservativeWarning,
        domain_attribution: None,
    };

    // 1. Positive: `in_cofactor_contact == true` with `cofactors: []` -> violation.
    let mut ch = minimal_chain(1);
    ch.violations = vec![mk_viol(true)];
    let v1 = check_report_coherence(&single_chain_report(ch.clone()));
    assert_eq!(v1.len(), 1);
    assert_eq!(
        v1[0].kind,
        CoherenceViolationKind::ViolationCofactorContactWithoutCofactor
    );

    // 2. Negative: backed by a verified cofactor and NOT skipped -> clean.
    ch.cofactors = vec![CofactorAnnotationDto {
        label: "MG (Mg2+)".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::PdbHolo,
        verified_3d: true,
        chain_ids: vec![1],
        binding_span: None,
        bayesian_posterior: None,
    }];
    let mut rep = single_chain_report(ch);
    assert!(check_report_coherence(&rep).is_empty());

    // 3. Positive: `COFACTOR_CHECK_SKIPPED` present even with a cofactor entry -> violation.
    rep.checks.skipped.push(SkippedCheckDto {
        code: AuditDiagnosticCode::CofactorCheckSkipped,
        chain_id: Some(1),
        reason: "no experimental holo structure".to_owned(),
    });
    let v3 = check_report_coherence(&rep);
    assert_eq!(v3.len(), 1);
    assert_eq!(
        v3[0].kind,
        CoherenceViolationKind::ViolationCofactorContactWithoutCofactor
    );
}

#[test]
fn rule34_violation_outside_target_core_positive_and_negative() {
    use crate::dto::{ConstructColumnViolationDto, ConstructDefectKind};
    use pvault_core::types::CentroidCol1;
    use pvault_query::reader::ViolationSeverityTier;

    let mk_viol = |qpos: u16| ConstructColumnViolationDto {
        centroid_col_1based: CentroidCol1::new(10).expect("col"),
        conserved_residue: "G".to_owned(),
        shannon_entropy_bits: 0.2,
        clade_occupancy: 0.99,
        in_cofactor_contact: false,
        defect_kind: ConstructDefectKind::Substituted,
        query_pos_1based: ConstructPos1::new(qpos),
        actual_residue: Some("A".to_owned()),
        severity_tier: ViolationSeverityTier::UltraconservedError,
        domain_attribution: None,
    };

    let mut ch = minimal_chain(1);
    ch.cleavage_profile.as_mut().expect("cp").target_core_span = Some(span(21, 110));

    // Inside target_core_span (21..=110) -> clean.
    ch.violations = vec![mk_viol(21), mk_viol(110)];
    assert!(check_report_coherence(&single_chain_report(ch.clone())).is_empty());

    // Pre-cleavage scar at pos 20 -> ViolationOutsideTargetCore.
    ch.violations = vec![mk_viol(20)];
    let v_pre = check_report_coherence(&single_chain_report(ch.clone()));
    assert_eq!(v_pre.len(), 1);
    assert_eq!(
        v_pre[0].kind,
        CoherenceViolationKind::ViolationOutsideTargetCore
    );
    assert_eq!(v_pre[0].chain_id, Some(1));

    // C-terminal post-cleavage residue at pos 111 -> ViolationOutsideTargetCore.
    ch.violations = vec![mk_viol(111)];
    let v_post = check_report_coherence(&single_chain_report(ch));
    assert_eq!(v_post.len(), 1);
    assert_eq!(
        v_post[0].kind,
        CoherenceViolationKind::ViolationOutsideTargetCore
    );
}

#[test]
fn rule27_cluster_pin_exemption_only_for_user_explicit_monomer() {
    use crate::dto::{ChainSurfaceAuditDto, ConstructNoveltyStatus};
    use pvault_core::types::{ClusterId, StructureSource};

    let mut ch = minimal_chain(1);
    ch.header = "CAH2_WT".to_owned();
    ch.primary_template = Some("4YWP_A".to_owned());
    ch.surface_audit = Some(ChainSurfaceAuditDto {
        template_accession: Some("4YWP_A".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        ..ChainSurfaceAuditDto::default()
    });
    let rep = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Cytosolic,
        novelty_status: ConstructNoveltyStatus::AlreadySolved,
        shared_pdb_assemblies: vec![SharedPdbAssemblyDto {
            pdb_id: "2FOU".to_owned(),
            subunit_mappings: vec![PdbSubunitMappingDto {
                query_chain_id: 1,
                pdb_chain: "A".to_owned(),
                template_accession: "2FOU_A".to_owned(),
                pct_id_1d: 100,
                cov_query: 100,
                tm_score: 0.99,
            }],
            max_pct_id_1d: 100,
            max_cov_query: 100,
            max_tm_score: 0.99,
        }],
        chains: vec![ch],
        ..ConstructAuditReportDto::default()
    };
    let cid = ClusterId::new(1).expect("cid");

    // Unpinned and AutoSeededForSuite MUST flag Rule 27 (SolvedPdbTemplateDrift).
    let v_none = check_report_coherence_for_pin(&rep, crate::ClusterPin::None);
    assert_eq!(v_none.len(), 1);
    assert_eq!(
        v_none[0].kind,
        CoherenceViolationKind::SolvedPdbTemplateDrift
    );

    let v_suite = check_report_coherence_for_pin(&rep, crate::ClusterPin::AutoSeededForSuite(cid));
    assert_eq!(v_suite.len(), 1);
    assert_eq!(
        v_suite[0].kind,
        CoherenceViolationKind::SolvedPdbTemplateDrift
    );

    // UserExplicit on a monomer intentionally overrides PDB promotion -> exempt from Rule 27.
    let v_user = check_report_coherence_for_pin(&rep, crate::ClusterPin::UserExplicit(cid));
    assert!(
        v_user.is_empty(),
        "UserExplicit monomer pin must exempt Rule 27 (got {v_user:?})"
    );
}
