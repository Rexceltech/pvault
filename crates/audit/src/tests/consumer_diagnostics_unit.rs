//! Evicted unit tests for `diagnostics::complex_buffer` and `diagnostics::one_d_and_topology`
//! (Boy Scout eviction from consumer diagnostic megafiles).

use crate::ChainEvaluatedSummary;
use crate::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, ChainTopologyClass, ComplexStoichiometryKind,
    IgBiologyClass, RescueTrackOutcome, ResolvedSignalPeptide,
};
use crate::diagnostics::complex_buffer::{
    CovalentHeteromerEvidence, IgFabCovalentTier, evaluate_complex_colysis_ph_diagnostics,
    try_sum_covalent_group_audit,
};
use crate::diagnostics::{
    AuditDiagnosticCode, LowComplexityEntropyEvidence, OneDDiagnosticsContext, SliceKind,
    append_chain_boundary_cap_diagnostic, append_chain_pyrrolysine_diagnostic,
    append_secondary_small_molecule_ligand_note, append_secreted_nglyc_diagnostics,
    test_stub_chain,
};
use crate::dto::{
    AuditPolicyContext, ChainSurfaceAuditDto, ChainViabilityDto, ConstructDiagnosticItemDto,
    ConstructDomainSource, ConstructDomainSpanDto,
};
use crate::terminal_arch::TerminalArchitecture;
use pvault_3d::DisulfideCysPairDto;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticSeverity, IsoelectricBufferAuditDto,
    MembraneNTermTopology, evaluate_isoelectric_buffer_audit_with_masked_cys,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, Residue};

fn make_summary_with_seq(
    chain_id: u32,
    seq: &str,
    masked_cys: u16,
    cys_override: Option<u16>,
    domains: &[ConstructDomainSpanDto],
    biology: ChainBiologyClass,
    surf: Option<&ChainSurfaceAuditDto>,
) -> ChainEvaluatedSummary {
    let residues: Vec<Residue> = seq
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let buf = evaluate_isoelectric_buffer_audit_with_masked_cys(&residues, masked_cys);
    let cys_count = cys_override.unwrap_or_else(|| {
        u16::try_from(residues.iter().filter(|&&r| r == Residue::C).count()).unwrap_or(0)
    });
    let covalent_heteromer = CovalentHeteromerEvidence::from_stage_data(
        residues.len(),
        cys_count,
        domains,
        None,
        biology,
        surf,
        &RescueTrackOutcome::NotRequested,
    );
    let mut s = ChainEvaluatedSummary::short_circuit(chain_id, format!("chain{chain_id}"), None);
    s.biology = biology;
    s.buffer_audit = Some(buf);
    s.covalent_heteromer = covalent_heteromer;
    s
}

#[test]
fn covalent_interchain_disulfide_heterodimer_sums_charge_and_clears_ph74_conflict() {
    let hc_seq = format!("{}C{}", "AKR".repeat(30), "AG".repeat(15));
    let lc_seq = format!("{}C{}", "ADK".repeat(25), "AEK".repeat(25));
    let direct_ss_surf = ChainSurfaceAuditDto {
        interchain_disulfide_cysteines_count: 1,
        ..ChainSurfaceAuditDto::default()
    };
    let hc = make_summary_with_seq(
        1,
        &hc_seq,
        1,
        None,
        &[],
        ChainBiologyClass::default(),
        Some(&direct_ss_surf),
    );
    let lc = make_summary_with_seq(
        2,
        &lc_seq,
        1,
        None,
        &[],
        ChainBiologyClass::default(),
        Some(&direct_ss_surf),
    );
    assert!(
        lc.buffer_audit.expect("lc buf").in_precipitation_zone,
        "LC subunit must individually fall in pH 7.4 precipitation zone"
    );

    let mut diags = Vec::new();
    let mut post_diags = Vec::new();
    evaluate_complex_colysis_ph_diagnostics(
        &[hc, lc],
        ComplexStoichiometryKind::Heteromer,
        &mut diags,
        &mut post_diags,
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::ComplexBufferPhPass),
        "Covalent heterodimer clearing pH 7.40 must emit COMPLEX_BUFFER_PH_PASS: {diags:?}"
    );
    assert!(
        !diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::ComplexBufferPhConflict),
        "Covalent heterodimer clearing pH 7.40 must NOT emit COMPLEX_BUFFER_PH_CONFLICT"
    );
}

#[test]
fn verified_ig_fab_without_modeled_hinge_ss_sums_covalent_assembly() {
    let hc_seq = format!("{}{}", "AKR".repeat(35), "AGS".repeat(38));
    let lc_seq = format!("{}C{}", "ADK".repeat(35), "AEK".repeat(36));
    let fab_surf = ChainSurfaceAuditDto {
        disulfide_pairs_total_count: 2,
        disulfide_pairs: vec![
            DisulfideCysPairDto {
                res_i_1based: ConstructPos1::new(22).expect("22"),
                res_j_1based: ConstructPos1::new(92).expect("92"),
                cb_distance_a: 3.85,
                ca_distance_a: 5.40,
            },
            DisulfideCysPairDto {
                res_i_1based: ConstructPos1::new(140).expect("140"),
                res_j_1based: ConstructPos1::new(200).expect("200"),
                cb_distance_a: 3.85,
                ca_distance_a: 5.40,
            },
        ],
        protected_interface_residues_count: 75,
        ..ChainSurfaceAuditDto::default()
    };
    let fab_domains = vec![
        ConstructDomainSpanDto {
            span: ConstructSpan1::from_raw_1based(1, 112).expect("d1"),
            source: ConstructDomainSource::Domak3d,
            label: "Domain 1".to_owned(),
        },
        ConstructDomainSpanDto {
            span: ConstructSpan1::from_raw_1based(116, 214).expect("d2"),
            source: ConstructDomainSource::Domak3d,
            label: "Domain 2".to_owned(),
        },
    ];
    let hc = make_summary_with_seq(
        1,
        &hc_seq,
        4,
        Some(4),
        &fab_domains,
        ChainBiologyClass::default(),
        Some(&fab_surf),
    );
    let lc = make_summary_with_seq(
        2,
        &lc_seq,
        4,
        Some(5),
        &fab_domains,
        ChainBiologyClass::default(),
        Some(&fab_surf),
    );
    let mut diags = Vec::new();
    let mut post_diags = Vec::new();
    evaluate_complex_colysis_ph_diagnostics(
        &[hc, lc],
        ComplexStoichiometryKind::Heteromer,
        &mut diags,
        &mut post_diags,
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::ComplexBufferPhPass),
        "Verified 3D Ig Fab pair must sum covalent titration curve: {diags:?}"
    );
}

#[test]
fn singleton_direct_ss_falls_back_losslessly_to_explicit_ig_fab_even_without_rescue() {
    let hc_seq = format!("{}{}", "AKR".repeat(35), "AGS".repeat(38));
    let lc_seq = format!("{}C{}", "ADK".repeat(35), "AEK".repeat(36));
    let hc_surf = ChainSurfaceAuditDto {
        interchain_disulfide_cysteines_count: 1,
        disulfide_pairs_total_count: 2,
        protected_interface_residues_count: 75,
        ..ChainSurfaceAuditDto::default()
    };
    let lc_surf = ChainSurfaceAuditDto {
        interchain_disulfide_cysteines_count: 0,
        disulfide_pairs_total_count: 2,
        protected_interface_residues_count: 75,
        ..ChainSurfaceAuditDto::default()
    };
    let hc_bio = ChainBiologyClass {
        ig_class: IgBiologyClass::FabHeavy,
        ..ChainBiologyClass::default()
    };
    let lc_bio = ChainBiologyClass {
        ig_class: IgBiologyClass::FabLight,
        ..ChainBiologyClass::default()
    };
    let hc = make_summary_with_seq(1, &hc_seq, 5, Some(5), &[], hc_bio, Some(&hc_surf));
    let lc = make_summary_with_seq(2, &lc_seq, 4, Some(5), &[], lc_bio, Some(&lc_surf));
    assert!(hc.covalent_heteromer.has_direct_interchain_disulfide());
    assert_eq!(
        hc.covalent_heteromer.ig_fab_tier(),
        IgFabCovalentTier::Explicit
    );
    assert!(!lc.covalent_heteromer.has_direct_interchain_disulfide());
    assert_eq!(
        lc.covalent_heteromer.ig_fab_tier(),
        IgFabCovalentTier::Explicit
    );
    let mut diags = Vec::new();
    let mut post_diags = Vec::new();
    evaluate_complex_colysis_ph_diagnostics(
        &[hc, lc],
        ComplexStoichiometryKind::Heteromer,
        &mut diags,
        &mut post_diags,
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::ComplexBufferPhPass),
        "Singleton direct-SS HC + Explicit Ig LC must fall back losslessly to Pass 2 under --no-rescue: {diags:?}"
    );
}

#[test]
fn mixed_covalent_pair_plus_third_chain_expands_constituent_chain_ids_on_crash() {
    let neu_seq = format!("{}C{}", "ADK".repeat(25), "AEK".repeat(25));
    let basic_seq = "AKR".repeat(35);
    let direct_ss_surf = ChainSurfaceAuditDto {
        interchain_disulfide_cysteines_count: 1,
        ..ChainSurfaceAuditDto::default()
    };
    let c1 = make_summary_with_seq(
        1,
        &neu_seq,
        1,
        None,
        &[],
        ChainBiologyClass::default(),
        Some(&direct_ss_surf),
    );
    let c2 = make_summary_with_seq(
        2,
        &neu_seq,
        1,
        None,
        &[],
        ChainBiologyClass::default(),
        Some(&direct_ss_surf),
    );
    let c3 = make_summary_with_seq(
        3,
        &basic_seq,
        0,
        None,
        &[],
        ChainBiologyClass::default(),
        None,
    );
    let mut diags = Vec::new();
    let mut post_diags = Vec::new();
    evaluate_complex_colysis_ph_diagnostics(
        &[c1, c2, c3],
        ComplexStoichiometryKind::Heteromer,
        &mut diags,
        &mut post_diags,
    );
    let conflict = diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::ComplexBufferPhConflict)
        .expect("crashing covalent pair must emit COMPLEX_BUFFER_PH_CONFLICT");
    assert_eq!(
        conflict.chain_ids,
        vec![1, 2],
        "Crashed covalent species must expand all constituent chain IDs"
    );
}

#[test]
fn covalent_curve_summation_fails_closed_on_corrupted_or_zero_cancelled_curve() {
    let a = IsoelectricBufferAuditDto {
        charge_curve_ph55_95: Some([1.0; 17]),
        ..IsoelectricBufferAuditDto::default()
    };
    let b = IsoelectricBufferAuditDto {
        charge_curve_ph55_95: Some([-1.0; 17]),
        ..IsoelectricBufferAuditDto::default()
    };
    assert!(
        try_sum_covalent_group_audit(&[a, b]).is_none(),
        "Exact zero-cancelled curve must fail closed"
    );

    let mut curve = [1.0; 17];
    curve[8] = f32::NAN;
    let nan_audit = IsoelectricBufferAuditDto {
        charge_curve_ph55_95: Some(curve),
        ..IsoelectricBufferAuditDto::default()
    };
    assert!(
        try_sum_covalent_group_audit(&[a, nan_audit]).is_none(),
        "Non-finite curve must fail closed"
    );
}

#[test]
fn pyrrolysine_diagnostic_emits_uag_amber_recoding_note() {
    let chain = test_stub_chain(1, "MtmB", 100);
    let mut out = Vec::new();
    let pos = [ConstructPos1::new(42).expect("42")];
    append_chain_pyrrolysine_diagnostic(&chain, &pos, &mut out);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].code, AuditDiagnosticCode::PyrrolysineUagRecodingRisk);
    assert!(
        out[0].message.contains("pyrrolysine (O)")
            && out[0].message.contains("UAG")
            && out[0]
                .remediation
                .as_deref()
                .is_some_and(|r| r.contains("pylT") && r.contains("pylS")),
        "Unexpected pyrrolysine diagnostic: {:?}",
        out[0]
    );
}

#[test]
fn omp_beta_barrel_exempts_eukaryotic_er_nglyc_under_membrane_and_secreted() {
    let chain = test_stub_chain(1, "OmpF", 362);
    for intent in [
        ConstructCompartmentIntent::Membrane,
        ConstructCompartmentIntent::Secreted,
    ] {
        let mut out = Vec::new();
        append_secreted_nglyc_diagnostics(
            &chain,
            AuditPolicyContext::new(
                intent,
                pvault_core::biophysics::ExpressionHost::Auto,
                false,
                false,
            ),
            ChainTopologyClass::OuterMembraneBetaBarrel,
            MembraneNTermTopology::Indeterminate,
            &[],
            &mut out,
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].code, AuditDiagnosticCode::SecretedNglycSkipped);
        assert_eq!(out[0].severity, ConstructDiagnosticSeverity::Skipped);
        assert!(
            out[0]
                .message
                .to_ascii_lowercase()
                .contains("outer-membrane")
                && out[0].message.contains("β-barrel"),
            "Expected OMP β-barrel exemption copy: {}",
            out[0].message
        );
    }
}

fn run_boundary_cap_diag(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    ctx: OneDDiagnosticsContext,
) -> Vec<ConstructDiagnosticItemDto> {
    let biology = ChainBiologyClass {
        topology: ChainTopologyClass::Globular,
        signal_peptide: ResolvedSignalPeptide::None,
        ig_class: IgBiologyClass::None,
    };
    let term_arch = TerminalArchitecture::from_chain(
        chain,
        AuditPolicyContext::new(
            intent,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        ChainAuditExecutionMode::FullProtein,
        biology.topology,
        biology.signal_peptide,
        SliceKind::FullConstruct,
    );
    let mut out = Vec::new();
    append_chain_boundary_cap_diagnostic(chain, &term_arch, biology, ctx, &mut out);
    out
}

#[test]
fn low_complexity_homopolymer_abstains_from_terminal_boundary_cap() {
    let mut chain = test_stub_chain(1, "MC50", 51);
    chain.cys_count = 50;
    let helix_cut_seq = format!("{}{}", "A".repeat(20), "GDKAEQSKDG".repeat(4));
    let overhang_res: Vec<Residue> = helix_cut_seq
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let poly = pvault_core::types::PolypeptideSlice::full_length(&overhang_res);
    let cap_dto = pvault_core::biophysics::evaluate_terminal_boundary_caps(poly, 10, 60);
    assert!(cap_dto.hydrophobic_overhang || cap_dto.cuts_structured_element);
    let mut crop_dto = pvault_core::biophysics::compute_soluble_core_crop(poly);
    crop_dto.crop_applied = false;
    chain.cleavage_profile = Some(pvault_core::biophysics::CleavageMatureProfileDto::default());
    chain.soluble_core_crop = Some(crop_dto);
    chain.boundary_cap_audit = Some(cap_dto);

    let exact_ctx = OneDDiagnosticsContext {
        protein_sol_outcome: Some(
            pvault_core::biophysics::ProteinSolEvalOutcome::SkippedLowComplexity {
                shannon_entropy_bits: 0.21,
            },
        ),
        ..OneDDiagnosticsContext::default()
    };
    let out_exact = run_boundary_cap_diag(&chain, ConstructCompartmentIntent::Cytosolic, exact_ctx);
    assert_eq!(out_exact.len(), 1);
    assert_eq!(
        out_exact[0].code,
        AuditDiagnosticCode::TerminalBoundaryCapSkipped
    );
    assert!(out_exact[0].message.contains("0.21 bits"));

    let out_bound = run_boundary_cap_diag(
        &chain,
        ConstructCompartmentIntent::Secreted,
        OneDDiagnosticsContext::default(),
    );
    assert_eq!(out_bound.len(), 1);
    assert_eq!(
        out_bound[0].code,
        AuditDiagnosticCode::TerminalBoundaryCapSkipped
    );
    assert!(out_bound[0].message.contains("H < 0.50 bits"));
    assert_eq!(
        LowComplexityEntropyEvidence::resolve(&chain, OneDDiagnosticsContext::default()),
        Some(LowComplexityEntropyEvidence::ProvenCysHomopolymerBound)
    );

    chain.header = "Globular".to_owned();
    chain.cys_count = 1;
    let out_real = run_boundary_cap_diag(
        &chain,
        ConstructCompartmentIntent::Cytosolic,
        OneDDiagnosticsContext::default(),
    );
    assert_eq!(out_real.len(), 1);
    assert_eq!(out_real[0].code, AuditDiagnosticCode::TerminalBoundaryCap);
}

#[test]
fn secondary_small_molecule_ligand_note_emits_only_alongside_primary_cofactor() {
    use pvault_core::types::CofactorClass;

    let mut chain = test_stub_chain(1, "Enz", 300);
    chain.cofactors = vec![
        crate::dto::CofactorAnnotationDto {
            label: "Zn2+".to_owned(),
            cofactor_class: CofactorClass::ProstheticMetalOrRedox,
            provenance: crate::dto::CofactorProvenance::PdbHolo,
            verified_3d: true,
            binding_span: None,
            chain_ids: Vec::new(),
            bayesian_posterior: None,
        },
        crate::dto::CofactorAnnotationDto {
            label: "STI".to_owned(),
            cofactor_class: CofactorClass::SmallMoleculeLigandOrInhibitor,
            provenance: crate::dto::CofactorProvenance::PdbHolo,
            verified_3d: true,
            binding_span: None,
            chain_ids: Vec::new(),
            bayesian_posterior: None,
        },
    ];
    let mut out = Vec::new();
    append_secondary_small_molecule_ligand_note(&chain, SliceKind::FullConstruct, &mut out);
    assert_eq!(out.len(), 1);
    assert_eq!(
        out[0].code,
        AuditDiagnosticCode::CofactorSmallMoleculeLigandNote
    );
    assert!(out[0].message.contains("STI"));
    assert_eq!(out[0].severity, ConstructDiagnosticSeverity::Info);

    let mut no_primary = test_stub_chain(2, "Kinase", 300);
    no_primary.cofactors = vec![chain.cofactors[1].clone()];
    let mut out2 = Vec::new();
    append_secondary_small_molecule_ligand_note(&no_primary, SliceKind::FullConstruct, &mut out2);
    assert!(out2.is_empty());
}
