use crate::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, ChainTopologyClass, CladeEvalOutcome,
    ComplexStoichiometryKind, FitnessEvalOutcome, IgBiologyClass, LinkerEvalOutcome,
    RescueTrackOutcome, ResolvedSignalPeptide, SurfaceCysEval,
};
use crate::coherence::*;
use crate::diagnostics::{
    AuditDiagnosticCode, AuditSuiteRequestFlags, AuditedSlice, OneDDiagnosticsContext,
    OrthologComplexContext, SliceKind, emit_slice_diagnostics,
};
use crate::dto::{
    AuditChecksSummaryDto, AuditIssueDto, AuditIssueSeverity, AuditPolicyContext,
    ChainPassedChecksDto, ChainViabilityDto, ConstructAuditReportDto, ConstructDiagnosticItemDto,
    ConstructDomainSource, DiagnosticActionKind, PdbSubunitMappingDto, PostCropDeltaDto,
    SharedPdbAssemblyDto, SynthesizedConstructVariantDto,
};
use crate::terminal_arch::TerminalArchitecture;
use pvault_core::biophysics::{
    CleavageMatureProfileDto, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructPreFlightStatus, DetectedTerminalTagDto, IsoelectricBufferAuditDto,
    MembraneNTermTopology, SignalPeptideProvenance, SolubleCoreCropDto, TagTerminus,
    TerminalBoundaryCapAuditDto, TerminalTagKind, compute_soluble_core_crop,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, FrameMaskRef, PolypeptideSlice, Residue};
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

fn sync_counts(rep: &mut ConstructAuditReportDto) {
    crate::fasta_input::recompute_normalized_report_counts_and_sort(rep);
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
    sync_counts(rep);
}

#[test]
fn empty_and_clean_reports_produce_zero_violations() {
    assert_eq!(core::mem::size_of::<CoherenceViolationKind>(), 1);
    assert_eq!(core::mem::size_of::<Option<CoherenceViolationKind>>(), 1);
    assert!(check_report_coherence(&ConstructAuditReportDto::default()).is_empty());

    let mut chain = minimal_chain(1);
    chain.cleavage_profile.as_mut().expect("cp").detected_tags = vec![DetectedTerminalTagDto {
        kind: TerminalTagKind::HisTag,
        terminus: TagTerminus::NTerm,
        span: span(1, 8),
    }];
    chain
        .recommended_variants
        .push(make_variant("wt_cropped_core", 5.5, -4.0));
    chain
        .recommended_variants
        .push(make_variant("pross_conservative", 5.2, -5.0));

    let mut rep = single_chain_report(chain);
    push_chain_pass(&mut rep, 1, AuditDiagnosticCode::InterDomainLinkerPass);
    assert!(check_report_coherence(&rep).is_empty());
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
    sync_counts(&mut rep_pos);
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
    let mut rep_partial_same = ConstructAuditReportDto {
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
    sync_counts(&mut rep_partial_same);
    assert!(
        check_report_coherence(&rep_partial_same).is_empty(),
        "same-compartment intra+intra PDB sub-assembly must not falsely flag conflict with secreted chain #2"
    );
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
    sync_counts(&mut rep);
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
    sync_counts(&mut rep_cyto);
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
    use pvault_core::biophysics::{DisorderSpanProvenance, TopologySpanDto, TopologySpanKind};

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
fn rule14_crop_span_frame_accounting_mismatch_positive_and_negative() {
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

// ============================================================================
// Wave 4 Consolidated End-to-End Wire-Contract Invariants (Rules 37-40)
// ============================================================================

#[test]
fn rule37_status_and_severity_count_consistency_including_summary_mode() {
    let mut rep = single_chain_report(minimal_chain(1));
    rep.issues.push(AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        ConstructDiagnosticCategory::BufferAndIsoelectric,
        None,
        AuditDiagnosticCode::LowNetChargePh74,
        "Low charge".to_owned(),
    ));
    // Desynced counts & status -> Rule 37 fires.
    let viols = check_report_coherence(&rep);
    assert!(
        viols
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::ReportStatusCountMismatch),
        "desynced warning_count / status must trigger Rule 37: {viols:?}"
    );

    // Syncing counts & status clears Rule 37, including after Summary compaction.
    sync_counts(&mut rep);
    assert!(check_report_coherence(&rep).is_empty());

    let mut summary_rep = rep;
    summary_rep.chains[0].soluble_core_crop = None;
    summary_rep.chains[0].cleavage_profile = None;
    summary_rep.chains[0].buffer_audit = None;
    assert!(
        check_report_coherence(&summary_rep).is_empty(),
        "Summary compaction must not trigger Rule 37"
    );
}

#[test]
fn rule38_invalid_coordinate_spans_across_issues_and_chains() {
    let mut rep = single_chain_report(minimal_chain(1));
    rep.issues.push(AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        ConstructDiagnosticCategory::CleavageAndTermini,
        Some(span(10, 150)), // seq_len is 120
        AuditDiagnosticCode::BlockedProteaseCleavageSite,
        "OOB span".to_owned(),
    ));
    sync_counts(&mut rep);
    let viols = check_report_coherence(&rep);
    assert_eq!(viols.len(), 1);
    assert_eq!(viols[0].kind, CoherenceViolationKind::InvalidCoordinateSpan);
}

#[test]
fn rule39_multimer_stoichiometry_and_buffer_consistency() {
    let c1 = minimal_chain(1);
    let mut c2 = minimal_chain(2);
    c2.identical_to_chain_id = Some(99); // dangling chain reference
    let mut rep = ConstructAuditReportDto {
        chains: vec![c1, c2],
        ..ConstructAuditReportDto::default()
    };
    let viols = check_report_coherence(&rep);
    assert!(
        viols
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::MultimerStoichiometryOrBufferInconsistent),
        "dangling identical_to_chain_id must trigger Rule 39: {viols:?}"
    );

    // Fix stoichiometry, then inject mutually exclusive ComplexBufferPhPass + ComplexBufferPhConflict
    rep.chains[1].identical_to_chain_id = Some(1);
    rep.issues.push(AuditIssueDto::for_complex(
        AuditIssueSeverity::Warning,
        ConstructDiagnosticCategory::BufferAndIsoelectric,
        AuditDiagnosticCode::ComplexBufferPhConflict,
        "Conflict".to_owned(),
    ));
    rep.checks
        .passed
        .push(AuditDiagnosticCode::ComplexBufferPhPass);
    sync_counts(&mut rep);
    let viols2 = check_report_coherence(&rep);
    assert!(
        viols2
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::MultimerStoichiometryOrBufferInconsistent),
        "simultaneous ComplexBufferPhPass + ComplexBufferPhConflict must trigger Rule 39: {viols2:?}"
    );
}

#[test]
fn rule40_post_crop_parity_presence_pass_and_bare_tag_info() {
    let mut rep = single_chain_report(minimal_chain(1));

    // 1. Presence-only Pass code (InterDomainLinkerPass) leaked into resolved_codes -> FAIL.
    rep.post_crop = Some(PostCropDeltaDto {
        evaluated_chain_ids: vec![1],
        resolved_codes: vec![ChainPassedChecksDto {
            chain_id: 1,
            codes: vec![AuditDiagnosticCode::InterDomainLinkerPass],
        }],
        ..PostCropDeltaDto::default()
    });
    let v_pass_leak = check_report_coherence(&rep);
    assert!(
        v_pass_leak
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::PostCropParityViolation),
        "presence-only Pass code in resolved_codes must fail Rule 40: {v_pass_leak:?}"
    );

    // 2. Legitimate Info-severity BareTagCassette (`RetainedAffinityTagDetected`) resolved on crop -> PASS!
    rep.issues = vec![AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Info,
        ConstructDiagnosticCategory::CleavageAndTermini,
        Some(span(1, 8)),
        AuditDiagnosticCode::RetainedAffinityTagDetected,
        "Retained His6 tag".to_owned(),
    )];
    rep.post_crop = Some(PostCropDeltaDto {
        evaluated_chain_ids: vec![1],
        resolved_codes: vec![ChainPassedChecksDto {
            chain_id: 1,
            codes: vec![AuditDiagnosticCode::RetainedAffinityTagDetected],
        }],
        ..PostCropDeltaDto::default()
    });
    sync_counts(&mut rep);
    assert!(
        check_report_coherence(&rep).is_empty(),
        "Info-severity RetainedAffinityTagDetected in raw issues may legitimately appear in resolved_codes"
    );
}

#[test]
fn rule40_post_crop_parity_whole_code_and_anchor_fallback() {
    let mut rep = single_chain_report(minimal_chain(1));

    // 3. Whole-code completeness (`k -> k-1` surviving identical row) -> PASS!
    let warn_a = AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        ConstructDiagnosticCategory::CleavageAndTermini,
        Some(span(10, 15)),
        AuditDiagnosticCode::BlockedProteaseCleavageSite,
        "Site A".to_owned(),
    );
    let warn_b = AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        ConstructDiagnosticCategory::CleavageAndTermini,
        Some(span(50, 55)),
        AuditDiagnosticCode::BlockedProteaseCleavageSite,
        "Site B".to_owned(),
    );
    rep.issues = vec![warn_a.clone(), warn_b];
    rep.post_crop = Some(PostCropDeltaDto {
        evaluated_chain_ids: vec![1],
        issues: vec![warn_a.clone()],
        resolved_codes: Vec::new(),
        checks: AuditChecksSummaryDto {
            chain_passed: vec![ChainPassedChecksDto {
                chain_id: 1,
                codes: vec![AuditDiagnosticCode::BufferSolubilityPh74Pass],
            }],
            ..AuditChecksSummaryDto::default()
        },
    });
    sync_counts(&mut rep);
    assert!(
        check_report_coherence(&rep).is_empty(),
        "whole-code completeness (2 -> 1 surviving row) must pass Rule 40"
    );

    // 4. Mandatory anchor fallback with NON-EMPTY resolved_codes (e.g., SP stripped + 1 persisting warning) -> PASS!
    let sp_warn = AuditIssueDto::for_chain(
        1,
        AuditIssueSeverity::Warning,
        ConstructDiagnosticCategory::TopologyAndIntent,
        Some(span(1, 20)),
        AuditDiagnosticCode::SignalPeptideInCytosolic,
        "SP in cytosolic".to_owned(),
    );
    rep.issues = vec![sp_warn, warn_a.clone()];
    rep.post_crop = Some(PostCropDeltaDto {
        evaluated_chain_ids: vec![1],
        issues: vec![warn_a],
        resolved_codes: vec![ChainPassedChecksDto {
            chain_id: 1,
            codes: vec![AuditDiagnosticCode::SignalPeptideInCytosolic],
        }],
        checks: AuditChecksSummaryDto::default(),
    });
    sync_counts(&mut rep);
    assert!(
        check_report_coherence(&rep).is_empty(),
        "anchor fallback with non-empty resolved_codes and 0 post-crop checks must pass Rule 40"
    );

    // 5. Genuine duplicate row (not anchor fallback because chain_passed is non-empty, and raw_count == pc_count == 1) -> FAIL!
    rep.post_crop
        .as_mut()
        .expect("pc")
        .checks
        .chain_passed
        .push(ChainPassedChecksDto {
            chain_id: 1,
            codes: vec![AuditDiagnosticCode::BufferSolubilityPh74Pass],
        });
    let v_dup = check_report_coherence(&rep);
    assert!(
        v_dup
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::PostCropParityViolation),
        "spurious un-deduplicated post-crop issue must fail Rule 40: {v_dup:?}"
    );
}

// ============================================================================
// Wave 4 Unit Tests: AuditedSlice, UnlocalizedCurated SP & ChainEvaluatedSummary
// ============================================================================

#[test]
fn w4_unlocalized_curated_sp_preserves_native_leading_sp_in_boundary_action() {
    let mut chain = minimal_chain(1);
    chain.has_signal_peptide = true;
    chain.signal_peptide_provenance = Some(SignalPeptideProvenance::Curated);
    chain.signal_peptide_cleavage_pos = None;
    let arch = TerminalArchitecture::from_chain(
        &chain,
        AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        ChainAuditExecutionMode::FullProtein,
        ChainTopologyClass::Globular,
        ResolvedSignalPeptide::ActiveUnlocalizedCurated,
        SliceKind::FullConstruct,
    );
    assert!(
        arch.preserves_native_leading_sp(),
        "UnlocalizedCurated SP must preserve native leading SP in TerminalArchitecture"
    );
    let cropped_arch = TerminalArchitecture::from_chain(
        &chain,
        AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        ChainAuditExecutionMode::FullProtein,
        ChainTopologyClass::Globular,
        ResolvedSignalPeptide::None,
        SliceKind::CroppedCore {
            crop_span: span(25, 120),
            raw_has_native_leading_sp: true,
        },
    );
    assert!(cropped_arch.preserves_native_leading_sp());
}

#[test]
fn w4_audited_slice_unified_emitter_pre_and_post_crop_set_diff() {
    let mut raw_chain = minimal_chain(1);
    raw_chain.has_signal_peptide = true;
    raw_chain.signal_peptide_cleavage_pos = Some(pos(20));
    raw_chain.signal_peptide_provenance = Some(SignalPeptideProvenance::Predicted);
    let mut cropped_chain = minimal_chain(1);
    cropped_chain.seq_len = 100;

    let make_slice = |ch: &ChainViabilityDto,
                      sp: ResolvedSignalPeptide,
                      slice_kind: SliceKind|
     -> Vec<ConstructDiagnosticItemDto> {
        emit_slice_diagnostics(&AuditedSlice {
            chain: ch,
            vault_name: Some("sprot2503"),
            execution_mode: ChainAuditExecutionMode::FullProtein,
            policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
            stoichiometry: ComplexStoichiometryKind::Monomer,
            ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
            biology: ChainBiologyClass {
                topology: ChainTopologyClass::Globular,
                signal_peptide: sp,
                ig_class: IgBiologyClass::None,
            },
            liability_motifs: &[],
            nglyc_sites: &[],
            selenocysteine_positions: &[],
            pyrrolysine_positions: &[],
            raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
            quaternary_interface_mask: FrameMaskRef::empty(),
            post_sp_cys_count: 0,
            clade_outcome: &CladeEvalOutcome::NoCluster,
            fitness_outcome: &FitnessEvalOutcome::NotApplicable,
            pross_outcome: &RescueTrackOutcome::NotRequested,
            serp_outcome: &RescueTrackOutcome::NotRequested,
            surface_cys_eval: &SurfaceCysEval::Skipped,
            domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
            linker_eval: &LinkerEvalOutcome::Unannotated,
            crop_decision: &crate::CropDecision::NotNeeded,
            one_d_ctx: OneDDiagnosticsContext::default(),
            bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
            organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
            suite_flags: AuditSuiteRequestFlags::default(),
            slice_kind,
        })
    };

    let raw_diags = make_slice(
        &raw_chain,
        ResolvedSignalPeptide::Active {
            cleavage_pos: pos(20),
            provenance: SignalPeptideProvenance::Predicted,
        },
        SliceKind::FullConstruct,
    );
    let post_diags = make_slice(
        &cropped_chain,
        ResolvedSignalPeptide::None,
        SliceKind::CroppedCore {
            crop_span: span(21, 120),
            raw_has_native_leading_sp: true,
        },
    );
    let diff = crate::diagnostics::dedup_post_crop_against_raw(&raw_diags, post_diags);
    assert!(
        diff.resolved_codes
            .contains(&AuditDiagnosticCode::SignalPeptideInCytosolic),
        "stripping SP in CroppedCore must resolve SIGNAL_PEPTIDE_IN_CYTOSOLIC: {:?}",
        diff.resolved_codes
    );
    assert!(
        diff.resolved_codes
            .iter()
            .all(|c| !c.is_presence_only_pass()),
        "resolved_codes must never contain presence-only Pass codes (INV-W1C-2)"
    );
}

#[test]
fn w4_chain_evaluated_summary_copy_and_short_circuit_zero_dto_readback() {
    let mut base = minimal_chain(1);
    base.compartment_hints = vec!["Secreted".to_owned()];
    base.has_signal_peptide = true;
    let summary = super::fixtures::summary_from_test_chain(&base);
    assert_eq!(
        crate::multimer::classify_chain_conflict_compartment_from_summary(&summary),
        crate::multimer::ChainConflictCompartment::PureExtracellular
    );
    let copy = summary.for_copy(2, "CHAIN_2_COPY".to_owned(), 1);
    assert_eq!(copy.chain_id, 2);
    assert_eq!(copy.identical_to_chain_id, Some(1));
    assert_eq!(copy.compartment_hints, summary.compartment_hints);
    assert_eq!(copy.covalent_heteromer, summary.covalent_heteromer);

    let sc = crate::ChainEvaluatedSummary::short_circuit(3, "SHORT".to_owned(), None);
    assert_eq!(sc.chain_id, 3);
    assert!(sc.cofactors.is_empty());
    assert_eq!(
        sc.covalent_heteromer,
        crate::diagnostics::complex_buffer::CovalentHeteromerEvidence::NONE
    );
}
