//! Focused unit & integration tests for PR 2B (`w2b-retirements-and-policy-hygiene`):
//! - `INV-1` (`RW-1`): Universal secreted-monomer Cys protection (`MultiCopy` hinge, `PF07654` +
//!   tail, low-pLDDT `< 70` loop, 16-entry DTO truncation fail-closed guard,
//!   `ODD_CYSTEINE_COUNT_SECRETED` unmodeled-loop guard, `cys_scrubbed` parity, and Rule 32).
//! - `INV-2` (`RW-4`): Monotone Type-I C-term TM `Secreted` orientation via canonical Bayesian
//!   fusion (`p_lumenal = sigma(log_odds)`, zero `TailAnchoredPrior`, `Membrane` non-regression).
//! - `INV-3` (`RW-8`): `ULTRACONSERVED_VIOLATION` `--parent` hint suppression when parent active.
//! - `INV-5`: Reflection-symmetric extreme pH 7.4 buffer demotion (`7.10`/`7.70`, `NaN` fail-closed).
//! - `INV-6`: Uniform ortholog rescue gating (`--include-rescue` / solubility / TM, OMP veto) &
//!   bounded candidate hygiene (`(Fragment)`, same-species truncation, pure IDP mature fraction,
//!   word-bounded `"porin"` vs. `"cyclosporin"`).
//! - `INV-7`: Antibody-gated Fab V-domain (`FR1..CDR3+FR4`) `SECRETED_N_GLYCOSYLATION` `Warning`
//!   vs. non-antibody `PF07686` (`V-set`) / `N297` / `C1-set` / `Membrane` `Info` PTM inventory.
//! - `INV-8` (`RW-11`): `ORPHAN_UNVERIFIED_NOVEL_FOLD` (`Info`) visibility vs. short peptides.

use super::super::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, ChainCopyStoichiometry, ChainTopologyClass,
    CladeEvalOutcome, ClassifiedNglycSite, ComplexStoichiometryKind, ContextualMotifContext,
    CropDecision, DomainCompleteness, FitnessEvalOutcome, IgBiologyClass,
    InterchainDisulfideCoverage, LinkerEvalOutcome, MonomericSecretedCysGuardReason,
    MotifStructuralExtras, NglycSiteRole, ReferenceAnchor, RescueTrackOutcome,
    ResolvedSignalPeptide, SurfaceCysEval, SurfaceCysEvalContext, Type1SecretedOrientationInput,
    UnmodeledSecretedCysGuard, apply_secreted_type1_cterm_tm_orientation,
    partition_chain_motifs_with_posteriors_and_extras,
};
use super::super::coherence::{CoherenceViolationKind, check_report_coherence};
use super::super::diagnostics::surface_and_evolution::{
    EvolutionaryDiagnosticsCtx, OrthologComplexContext, chain_warrants_ortholog_rescue,
};
use super::super::diagnostics::{
    AuditDiagnosticCode, AuditSuiteRequestFlags, ChainDiagnosticsInput, OneDDiagnosticsContext,
    build_single_chain_diagnostics,
};
use super::super::dto::{
    AuditIssueDto, AuditIssueSeverity, AuditPolicyContext, ChainSurfaceAuditDto,
    ConstructColumnViolationDto, ConstructDefectKind, ConstructDomainSource,
    ConstructDomainSpanDto, ProjectedDomainTemplateDto, SynthesizedConstructVariantDto,
    VariantMutationDto,
};
use super::super::variants::{
    VariantProtectedCys, VariantSynthesisContext, synthesize_variant_panel_with_protected_cys,
};
use super::super::*;
use super::fixtures::make_minimal_chain_dto;
use pvault_3d::ExposedFreeCysDto;
use pvault_core::biophysics::{
    BayesianDecisionTier, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, DecisionCostProfile, EvidenceTermKind, ExpressionHost,
    IsoelectricBufferAuditDto, LoopEvidenceInput, MembraneNTermTopology, SolubleCoreCropDto,
    TailAnchoredPrior, Tm3dSlabEvidence, TmHelixDomainContext, TmHelixEvidenceInput,
    TmInsertionContext, TmTopologyFusionInput, TopologySpanDto, TopologySpanKind,
    fuse_tm_helix_and_loop_sidedness,
};
use pvault_core::types::{
    CentroidCol0, CentroidCol1, ConstructPos1, ConstructSpan1, FrameMaskRef, LogoResidueCount,
    PolypeptideSlice, Residue, SequenceTermini, StructureSource,
};
use pvault_ingest::stockholm::parse_stockholm_stream;
use pvault_query::reader::{
    CladeConservationProfile, ColumnConservationStats, FoldabilityTier, VaultReader,
    ViolationSeverityTier,
};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use std::sync::Arc;

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn cpos(p: u16) -> ConstructPos1 {
    ConstructPos1::new(p).expect("non-zero 1-based pos")
}

fn cspan(s: u16, e: u16) -> ConstructSpan1 {
    ConstructSpan1::from_raw_1based(s, e).expect("valid span")
}

struct DiagTestCase<'a> {
    chain: &'a ChainViabilityDto,
    policy: AuditPolicyContext,
    biology: ChainBiologyClass,
    surface_cys_eval: &'a SurfaceCysEval,
    clade_outcome: &'a CladeEvalOutcome,
    fitness_outcome: &'a FitnessEvalOutcome,
    nglyc_sites: &'a [ClassifiedNglycSite],
    post_sp_cys_count: u16,
    execution_mode: ChainAuditExecutionMode,
    suite_flags: AuditSuiteRequestFlags,
    stoichiometry: ComplexStoichiometryKind,
}

fn run_diag_case(tc: &DiagTestCase<'_>) -> Vec<ConstructDiagnosticItemDto> {
    build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain: tc.chain,
        vault_name: Some("sprot2503"),
        execution_mode: tc.execution_mode,
        policy: tc.policy,
        stoichiometry: tc.stoichiometry,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: tc.biology,
        liability_motifs: &[],
        nglyc_sites: tc.nglyc_sites,
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: FrameMaskRef::empty(),
        post_sp_cys_count: tc.post_sp_cys_count,
        clade_outcome: tc.clade_outcome,
        fitness_outcome: tc.fitness_outcome,
        pross_outcome: &RescueTrackOutcome::NotRequested,
        serp_outcome: &RescueTrackOutcome::NotRequested,
        surface_cys_eval: tc.surface_cys_eval,
        domain_completeness: DomainCompleteness::Complete,
        linker_eval: &LinkerEvalOutcome::Unannotated,
        crop_decision: &CropDecision::NotNeeded,
        one_d_ctx: OneDDiagnosticsContext::default(),
        is_cropped_slice: false,
        raw_has_native_leading_sp: false,
        suite_flags: tc.suite_flags,
    })
}

fn make_igg_hc_with_hinge_and_c1() -> (Vec<Residue>, ConstructSpan1, ConstructPos1, ConstructPos1) {
    let mut seq = vec![Residue::A; 320];
    for (i, slot) in seq.iter_mut().enumerate() {
        *slot = match i % 5 {
            0 => Residue::D,
            1 => Residue::K,
            2 => Residue::S,
            3 => Residue::G,
            _ => Residue::E,
        };
    }
    // CH1 C1-set domain 120..=212, with interchain CH1 Cys220 in <= 8 aa C-terminal tail.
    seq[219] = Residue::C;
    // Canonical CPPCP core hinge at 226..=230 (Cys226, Cys229).
    seq[225] = Residue::C;
    seq[226] = Residue::P;
    seq[227] = Residue::P;
    seq[228] = Residue::C;
    seq[229] = Residue::P;
    // Unrelated verified non-protected free Cys at 50.
    seq[49] = Residue::C;
    (seq, cspan(120, 212), cpos(220), cpos(226))
}

fn mk_exposed(pos: ConstructPos1) -> ExposedFreeCysDto {
    ExposedFreeCysDto {
        residue_1based: pos,
        hse_up: 3,
        coord_8a: 4,
    }
}

fn make_unconserved_clade(len: usize) -> (CladeConservationProfile, Vec<Option<CentroidCol0>>) {
    let mut columns = Vec::with_capacity(len);
    let mut aligned = Vec::with_capacity(len);
    for i in 0..len {
        let mut aa_frequencies = [0.0_f32; 20];
        aa_frequencies[Residue::A.as_usize()] = 0.25;
        aa_frequencies[Residue::S.as_usize()] = 0.25;
        aa_frequencies[Residue::G.as_usize()] = 0.25;
        aa_frequencies[Residue::D.as_usize()] = 0.25;
        let col_idx = CentroidCol0::new(u16::try_from(i).expect("col")).expect("valid col");
        columns.push(ColumnConservationStats {
            col_idx,
            dominant_residue: Residue::A,
            non_gap_count: 20,
            occupancy: 0.95,
            shannon_entropy_bits: 2.0,
            smoothed_entropy_bits: 2.0,
            info_content_bits: 2.32,
            top_residues: [LogoResidueCount {
                residue: Residue::A,
                count: 20,
            }; 4],
            aa_frequencies,
            dms_delta_e: [0.0; 20],
        });
        aligned.push(Some(col_idx));
    }
    let centroid_residues = vec![Residue::A; len];
    (
        CladeConservationProfile {
            cluster_id: pvault_core::types::ClusterId::new(1).expect("cid"),
            matched_seq_count: 20,
            total_cluster_seqs: 20,
            neff: 25.0,
            neff_per_sqrt_len: 1.4,
            foldability_tier: FoldabilityTier::ModerateConfidence,
            centroid_residues,
            columns,
        },
        aligned,
    )
}

#[test]
fn w2b_inv1_rw1_multicopy_hinge_ig_constant_and_unmodeled_guard() {
    let (seq, c1_span, ch1_cys220, hinge_c226) = make_igg_hc_with_hinge_and_c1();
    let hinge_c229 = cpos(229);
    let surf_protected = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![
            mk_exposed(ch1_cys220),
            mk_exposed(hinge_c226),
            mk_exposed(hinge_c229),
        ],
        exposed_free_cysteines_total_count: 3,
        buried_free_cysteines_count: 1,
        template_source: Some(StructureSource::AlphaFold3),
        ..ChainSurfaceAuditDto::default()
    };
    let eval_protected = SurfaceCysEval::from_surface_audit_with_context(
        Some(&surf_protected),
        &SurfaceCysEvalContext {
            intent: ConstructCompartmentIntent::Secreted,
            cofactors: &[],
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MultimerNoCoComplexTemplate,
            ig_class: IgBiologyClass::FullIgHeavy,
            copy_stoichiometry: ChainCopyStoichiometry::MultiCopy,
            expressed_residues: &seq,
            putative_lowres_conserved_disulfides: &[],
            active_slice_span: None,
            monomeric_exposed_cys_1based: &[ch1_cys220, hinge_c226, hinge_c229],
            low_plddt_exposed_cys_1based: &[],
            ig_constant_spans: &[c1_span],
            unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::MonomericIgOrUnmodeledLoop,
        },
    );
    let mut chain = make_minimal_chain_dto(&seq);
    chain.surface_audit = Some(surf_protected);
    let diags = run_diag_case(&DiagTestCase {
        chain: &chain,
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        biology: ChainBiologyClass {
            ig_class: IgBiologyClass::FullIgHeavy,
            ..ChainBiologyClass::default()
        },
        surface_cys_eval: &eval_protected,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        nglyc_sites: &[],
        post_sp_cys_count: 5,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        suite_flags: AuditSuiteRequestFlags::default(),
        stoichiometry: ComplexStoichiometryKind::Heteromer,
    });
    let cys_d = diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::ExposedFreeCysteine3d)
        .expect("EXPOSED_FREE_CYSTEINE_3D emitted");
    assert_eq!(cys_d.severity, ConstructDiagnosticSeverity::Info);
    assert!(
        !cys_d
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("Ser/Ala")
    );
    let odd_d = diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::OddCysteineCountSecreted)
        .expect("ODD_CYSTEINE_COUNT_SECRETED emitted for 1 unmodeled Cys");
    assert_eq!(odd_d.severity, ConstructDiagnosticSeverity::Info);
    assert!(
        !odd_d
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("Ser/Ala")
    );
}

#[test]
fn w2b_inv1_rw1_low_plddt_and_16_entry_truncation_fail_closed() {
    let (seq, _, _, _) = make_igg_hc_with_hinge_and_c1();
    let preview_16: Vec<ExposedFreeCysDto> =
        (1u16..=16).map(|k| mk_exposed(cpos(k * 10))).collect();
    let preview_pos: Vec<ConstructPos1> = preview_16.iter().map(|c| c.residue_1based).collect();
    let surf_trunc = ChainSurfaceAuditDto {
        exposed_free_cysteines: preview_16,
        exposed_free_cysteines_total_count: 18,
        template_source: Some(StructureSource::AlphaFold3),
        ..ChainSurfaceAuditDto::default()
    };
    let eval_trunc = SurfaceCysEval::from_surface_audit_with_context(
        Some(&surf_trunc),
        &SurfaceCysEvalContext {
            intent: ConstructCompartmentIntent::Secreted,
            cofactors: &[],
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MonomerNotApplicable,
            ig_class: IgBiologyClass::None,
            copy_stoichiometry: ChainCopyStoichiometry::SingleCopy,
            expressed_residues: &seq,
            putative_lowres_conserved_disulfides: &[],
            active_slice_span: None,
            monomeric_exposed_cys_1based: &preview_pos,
            low_plddt_exposed_cys_1based: &preview_pos,
            ig_constant_spans: &[],
            unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::None,
        },
    );
    let mut chain_trunc = make_minimal_chain_dto(&seq);
    chain_trunc.surface_audit = Some(surf_trunc);
    let diags_trunc = run_diag_case(&DiagTestCase {
        chain: &chain_trunc,
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        biology: ChainBiologyClass::default(),
        surface_cys_eval: &eval_trunc,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        nglyc_sites: &[],
        post_sp_cys_count: 18,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        suite_flags: AuditSuiteRequestFlags::default(),
        stoichiometry: ComplexStoichiometryKind::Monomer,
    });
    let trunc_d = diags_trunc
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::ExposedFreeCysteine3d)
        .expect("truncated protected exposed Cys emits Info");
    assert_eq!(trunc_d.severity, ConstructDiagnosticSeverity::Info);
    assert!(
        !trunc_d
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("Ser/Ala")
    );
}

#[test]
fn w2b_inv1_rw1_mixed_protected_and_verified_free_cys_diagnostic() {
    let (seq, c1_span, ch1_cys220, hinge_c226) = make_igg_hc_with_hinge_and_c1();
    let free_c50 = cpos(50);
    let surf_mixed = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![
            mk_exposed(free_c50),
            mk_exposed(ch1_cys220),
            mk_exposed(hinge_c226),
        ],
        exposed_free_cysteines_total_count: 3,
        ..ChainSurfaceAuditDto::default()
    };
    let eval_mixed = SurfaceCysEval::from_surface_audit_with_context(
        Some(&surf_mixed),
        &SurfaceCysEvalContext {
            intent: ConstructCompartmentIntent::Secreted,
            cofactors: &[],
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MultimerNoCoComplexTemplate,
            ig_class: IgBiologyClass::FullIgHeavy,
            copy_stoichiometry: ChainCopyStoichiometry::MultiCopy,
            expressed_residues: &seq,
            putative_lowres_conserved_disulfides: &[],
            active_slice_span: None,
            monomeric_exposed_cys_1based: &[ch1_cys220, hinge_c226],
            low_plddt_exposed_cys_1based: &[],
            ig_constant_spans: &[c1_span],
            unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::None,
        },
    );
    let SurfaceCysEval::Audited {
        protected_monomeric_secreted_cys,
        ..
    } = &eval_mixed
    else {
        panic!("expected Audited");
    };
    assert!(protected_monomeric_secreted_cys.iter().any(|p| {
        p.pos == ch1_cys220
            && p.reason == MonomericSecretedCysGuardReason::IgConstantOrHingeMonomeric
    }));

    let mut chain_mixed = make_minimal_chain_dto(&seq);
    chain_mixed.surface_audit = Some(surf_mixed);
    let diags_mixed = run_diag_case(&DiagTestCase {
        chain: &chain_mixed,
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        biology: ChainBiologyClass {
            ig_class: IgBiologyClass::FullIgHeavy,
            ..ChainBiologyClass::default()
        },
        surface_cys_eval: &eval_mixed,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        nglyc_sites: &[],
        post_sp_cys_count: 3,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        suite_flags: AuditSuiteRequestFlags::default(),
        stoichiometry: ComplexStoichiometryKind::Heteromer,
    });
    let mixed_d = diags_mixed
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::ExposedFreeCysteine3d)
        .expect("mixed exposed Cys emits Warning");
    assert_eq!(mixed_d.severity, ConstructDiagnosticSeverity::Warning);
    let rem = mixed_d.remediation.as_deref().unwrap_or("");
    assert!(rem.contains("Cys50") && rem.contains("Ser/Ala") && rem.contains("Cys220"));
}

#[test]
fn w2b_inv1_rw1_cys_scrubbed_parity() {
    let (seq, _, ch1_cys220, hinge_c226) = make_igg_hc_with_hinge_and_c1();
    let hinge_c229 = cpos(229);
    let free_c50 = cpos(50);
    let surf_mixed = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![
            mk_exposed(free_c50),
            mk_exposed(ch1_cys220),
            mk_exposed(hinge_c226),
        ],
        exposed_free_cysteines_total_count: 3,
        ..ChainSurfaceAuditDto::default()
    };
    let (prof, aligned_cols) = make_unconserved_clade(seq.len());
    let crop = SolubleCoreCropDto {
        recommended_span: None,
        crop_applied: false,
        trimmed_n_term_residues: 0,
        trimmed_c_term_residues: 0,
        signal_peptide_cleavage_pos: None,
        rationale: Vec::new(),
        topology_spans: Vec::new(),
        removed_functional_motifs: Vec::new(),
    };
    let variants = synthesize_variant_panel_with_protected_cys(
        &VariantSynthesisContext {
            header: "TRASTUZUMAB_HC",
            raw_residues: &seq,
            raw_termini: SequenceTermini::BOTH_INTACT,
            intent: ConstructCompartmentIntent::Secreted,
            soluble_core_crop: &crop,
            crop_decision: &CropDecision::NotNeeded,
            surface_audit: Some(&surf_mixed),
            construct_rescue: None,
            clade_profile: Some(&prof),
            aligned_query_cols: Some(&aligned_cols),
            quaternary_interface_mask: FrameMaskRef::empty(),
            cofactor_pocket_mask: FrameMaskRef::empty(),
            include_mutagenic_rescue: true,
            raw_non_titratable_cys_masked: 0,
            cropped_non_titratable_cys_masked: 0,
            authoritative_baseline_verdict: None,
            cleaved_mature_span: None,
        },
        VariantProtectedCys {
            ig_class: IgBiologyClass::FullIgHeavy,
            putative_lowres_conserved_disulfides: &[],
            monomeric_secreted_protected_cys: &[ch1_cys220, hinge_c226, hinge_c229],
        },
    );
    let cys_var = variants
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("cys_scrubbed synthesized for genuine Cys50");
    let mutated: Vec<ConstructPos1> = cys_var
        .mutations_applied
        .iter()
        .map(|m| m.expressed_pos)
        .collect();
    assert_eq!(mutated, vec![free_c50]);
}

#[test]
fn w2b_inv1_rw1_coherence_rule32_multicopy_pf07654() {
    let (seq, c1_span, ch1_cys220, _) = make_igg_hc_with_hinge_and_c1();
    let mut bad_chain = make_minimal_chain_dto(&seq);
    bad_chain.domains = vec![ConstructDomainSpanDto {
        span: c1_span,
        label: "PF07654.22 (C1-set)".to_owned(),
        source: ConstructDomainSource::PfamPdom,
    }];
    bad_chain.surface_audit = Some(ChainSurfaceAuditDto {
        template_source: Some(StructureSource::AlphaFold3),
        ..ChainSurfaceAuditDto::default()
    });
    bad_chain.recommended_variants = vec![SynthesizedConstructVariantDto {
        variant_id: "cys_scrubbed".to_owned(),
        label: "cys_scrubbed".to_owned(),
        rationale: "test".to_owned(),
        crop_span: cspan(1, 320),
        mature_span: Some(cspan(1, 320)),
        mutations_applied: vec![VariantMutationDto {
            expressed_pos: ch1_cys220,
            wt: Residue::C,
            alt: Residue::S,
        }],
        mutation_count: 1,
        predicted_delta_sap_8a: 0.0,
        mw_da: 35_000.0,
        isoelectric_point: 7.0,
        net_charge_ph74: -2.0,
        gravy: -0.5,
        delta_gravy: 0.0,
        remaining_exposed_free_cys: 2,
        sequence: None,
        fasta_snippet: None,
    }];
    let bad_rep = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Secreted,
        chains: vec![bad_chain.clone(), bad_chain],
        ..ConstructAuditReportDto::default()
    };
    assert!(
        check_report_coherence(&bad_rep)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::CysScrubbedMutatesProtectedHingeCys)
    );
}

fn make_cys_scrubbed_variant(
    wt_seq: &[Residue],
    mut_pos: ConstructPos1,
) -> SynthesizedConstructVariantDto {
    let mut mut_seq = wt_seq.to_vec();
    mut_seq[mut_pos.to_0based().as_usize()] = Residue::S;
    let seq_str: String = mut_seq.iter().map(|r| r.to_char()).collect();
    let end = u16::try_from(wt_seq.len()).expect("len fits u16");
    SynthesizedConstructVariantDto {
        variant_id: "cys_scrubbed".to_owned(),
        label: "cys_scrubbed".to_owned(),
        rationale: "test".to_owned(),
        crop_span: cspan(1, end),
        mature_span: Some(cspan(1, end)),
        mutations_applied: vec![VariantMutationDto {
            expressed_pos: mut_pos,
            wt: Residue::C,
            alt: Residue::S,
        }],
        mutation_count: 1,
        predicted_delta_sap_8a: 0.0,
        mw_da: 35_000.0,
        isoelectric_point: 7.0,
        net_charge_ph74: -2.0,
        gravy: -0.5,
        delta_gravy: 0.0,
        remaining_exposed_free_cys: 2,
        sequence: Some(seq_str),
        fasta_snippet: None,
    }
}

#[test]
fn w2b_inv1_rw1_coherence_rule32_h1l1_cocomplex_ch1() {
    let (mut seq, c1_span, _, hinge_c226) = make_igg_hc_with_hinge_and_c1();
    let ch1_eng_c180 = cpos(180);
    seq[ch1_eng_c180.to_0based().as_usize()] = Residue::C;
    let mut lc = make_minimal_chain_dto(&seq[..120]);
    lc.chain_id = 2;

    let mut h1 = make_minimal_chain_dto(&seq);
    h1.domains = vec![ConstructDomainSpanDto {
        span: c1_span,
        label: "PF07654.22 (C1-set)".to_owned(),
        source: ConstructDomainSource::PfamPdom,
    }];
    h1.surface_audit = Some(ChainSurfaceAuditDto {
        template_source: Some(StructureSource::WwPdb),
        ..ChainSurfaceAuditDto::default()
    });
    h1.recommended_variants = vec![make_cys_scrubbed_variant(&seq, ch1_eng_c180)];
    let mut hinge_issue = AuditIssueDto::for_chain(
        h1.chain_id,
        AuditIssueSeverity::Warning,
        ConstructDiagnosticCategory::SurfaceAndDisulfide,
        None,
        AuditDiagnosticCode::ExposedFreeCysteine3d,
        "Verified exposed free Cys180; protected IgG hinge [Cys226, Cys229].".to_owned(),
    );
    hinge_issue.remediation =
        Some("Mutate verified Cys180 -> Ser/Ala; do not mutate hinge [Cys226, Cys229].".to_owned());
    let h1l1_ok = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Secreted,
        chains: vec![h1.clone(), lc.clone()],
        issues: vec![hinge_issue.clone()],
        ..ConstructAuditReportDto::default()
    };
    assert!(
        !check_report_coherence(&h1l1_ok)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::CysScrubbedMutatesProtectedHingeCys),
        "H1L1 co-complex CH1 verified mutation must not trigger false Rule 32 violation"
    );
    let mut h1_bad_hinge = h1;
    h1_bad_hinge.recommended_variants = vec![make_cys_scrubbed_variant(&seq, hinge_c226)];
    let h1l1_bad = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Secreted,
        chains: vec![h1_bad_hinge, lc],
        issues: vec![hinge_issue],
        ..ConstructAuditReportDto::default()
    };
    assert!(
        check_report_coherence(&h1l1_bad)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::CysScrubbedMutatesProtectedHingeCys),
        "H1L1 hinge Cys mutation must still trigger Rule 32"
    );
}

#[test]
fn w2b_inv1_rw1_coherence_rule32_composite_h2l2_cocomplex_ch1() {
    let (mut seq, c1_span, _, hinge_c226) = make_igg_hc_with_hinge_and_c1();
    let ch1_eng_c180 = cpos(180);
    let fc_c260 = cpos(260);
    seq[ch1_eng_c180.to_0based().as_usize()] = Residue::C;
    seq[fc_c260.to_0based().as_usize()] = Residue::C;
    let mut lc = make_minimal_chain_dto(&seq[..120]);
    lc.chain_id = 2;

    let mut comp = make_minimal_chain_dto(&seq);
    comp.domains = vec![
        ConstructDomainSpanDto {
            span: c1_span,
            label: "PF07654.22 (C1-set)".to_owned(),
            source: ConstructDomainSource::PfamPdom,
        },
        ConstructDomainSpanDto {
            span: cspan(240, 310),
            label: "PF07654.22 (C1-set)".to_owned(),
            source: ConstructDomainSource::PfamPdom,
        },
    ];
    comp.surface_audit = Some(ChainSurfaceAuditDto {
        template_source: Some(StructureSource::AlphaFold3),
        projected_domains: vec![
            ProjectedDomainTemplateDto {
                query_span: cspan(1, 222),
                template_accession: "1N8Z_B".to_owned(),
                template_source: Some(StructureSource::WwPdb),
                identity_pct: 99,
                mapped_residues: 222,
            },
            ProjectedDomainTemplateDto {
                query_span: cspan(230, 320),
                template_accession: "AF-P01857-F1".to_owned(),
                template_source: Some(StructureSource::AlphaFold3),
                identity_pct: 98,
                mapped_residues: 91,
            },
        ],
        ..ChainSurfaceAuditDto::default()
    });
    let mut comp_issue = AuditIssueDto::for_chain(
        comp.chain_id,
        AuditIssueSeverity::Warning,
        ConstructDiagnosticCategory::SurfaceAndDisulfide,
        None,
        AuditDiagnosticCode::ExposedFreeCysteine3d,
        "Verified exposed free Cys180; protected monomeric [Cys260].".to_owned(),
    );
    comp_issue.remediation = Some(
        "Mutate verified Cys180 -> Ser/Ala; do not mutate protected monomeric [Cys260].".to_owned(),
    );
    comp.recommended_variants = vec![make_cys_scrubbed_variant(&seq, ch1_eng_c180)];
    let h2l2_ok = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Secreted,
        chains: vec![comp.clone(), lc.clone()],
        issues: vec![comp_issue],
        ..ConstructAuditReportDto::default()
    };
    assert!(
        !check_report_coherence(&h2l2_ok)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::CysScrubbedMutatesProtectedHingeCys),
        "Composite H2L2 co-complex Fab CH1 mutation must not trigger false Rule 32 violation"
    );
    for bad_pos in [fc_c260, hinge_c226] {
        let mut comp_bad = comp.clone();
        comp_bad.recommended_variants = vec![make_cys_scrubbed_variant(&seq, bad_pos)];
        let rep_bad = ConstructAuditReportDto {
            intent: ConstructCompartmentIntent::Secreted,
            chains: vec![comp_bad, lc.clone()],
            ..ConstructAuditReportDto::default()
        };
        assert!(
            check_report_coherence(&rep_bad)
                .iter()
                .any(|v| v.kind == CoherenceViolationKind::CysScrubbedMutatesProtectedHingeCys),
            "Composite H2L2 monomeric/unmodeled Cys{bad_pos} mutation must still trigger Rule 32"
        );
    }
}

fn build_spike_like_cterm_tm(kr_n: usize, kr_c: usize) -> (Vec<Residue>, Vec<TopologySpanDto>) {
    let mut seq = vec![Residue::A; 200];
    for slot in &mut seq[155..177] {
        *slot = Residue::L;
    }
    for i in 0..kr_n {
        seq[154 - i] = Residue::K;
    }
    for i in 0..kr_c {
        seq[177 + i] = Residue::R;
    }
    let spans = vec![TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: cspan(156, 177),
        peak_score: 2.8,
        provenance: None,
        oligomer_state: None,
        heptad_stutters: None,
    }];
    (seq, spans)
}

#[test]
fn w2b_inv2_rw4_type1_cterm_tm_secreted_monotone_and_membrane_nonregression() {
    let deltas = [(3usize, 2usize), (2, 2), (2, 3), (2, 4), (2, 7)];
    let mut prev_p_for_ge_zero = 0.0_f32;
    for (kr_n, kr_c) in deltas {
        let (seq, spans) = build_spike_like_cterm_tm(kr_n, kr_c);
        let base_fusion = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
            helices: &[TmHelixEvidenceInput {
                hessa_dg_kcal: -2.8,
                slab_3d: Tm3dSlabEvidence::Unmodeled,
                domain_context: TmHelixDomainContext::None,
                insertion_context: TmInsertionContext::Standalone,
            }],
            loops: &[
                LoopEvidenceInput {
                    flanking_kr_count: u16::try_from(kr_n).expect("kr_n"),
                    flanking_window_len: 15,
                },
                LoopEvidenceInput {
                    flanking_kr_count: u16::try_from(kr_c).expect("kr_c"),
                    flanking_window_len: 15,
                },
            ],
            sp_posterior: 0.0,
            tail_anchored_prior: TailAnchoredPrior::TypeIvTailAnchor,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        let base_topo = match base_fusion.loops[0].tier {
            BayesianDecisionTier::ConfidentPositive => {
                MembraneNTermTopology::LumenalOrPeriplasmicOutside
            }
            BayesianDecisionTier::ConfidentNegative => MembraneNTermTopology::CytosolicInside,
            BayesianDecisionTier::AmbiguousAbstain => MembraneNTermTopology::Indeterminate,
        };
        let (sec_loops, sec_topo) = apply_secreted_type1_cterm_tm_orientation(
            &Type1SecretedOrientationInput {
                intent: ConstructCompartmentIntent::Secreted,
                resolved_sp: ResolvedSignalPeptide::None,
                cargo_residues: &seq,
                cargo_sp_end0: 0,
                topology_spans: &spans,
                rescued_tm_spans: &[],
            },
            base_fusion.loops.clone(),
            base_topo,
        );
        if kr_c < kr_n {
            assert_eq!(sec_topo, base_topo);
            assert!((sec_loops[0].p_lumenal - base_fusion.loops[0].p_lumenal).abs() < 1e-6);
            continue;
        }
        let p = sec_loops[0].p_lumenal;
        let expected_p = 1.0_f32 / (1.0_f32 + (-sec_loops[0].log_odds).exp());
        assert!((p - expected_p).abs() < 1e-5);
        assert!(
            !sec_loops[0]
                .evidence_terms
                .as_slice()
                .iter()
                .any(|t| t.kind == EvidenceTermKind::TailAnchoredPrior)
        );
        assert!(p >= prev_p_for_ge_zero - 1e-6);
        prev_p_for_ge_zero = p;
        assert_eq!(sec_topo, MembraneNTermTopology::LumenalOrPeriplasmicOutside);

        let (mem_loops, mem_topo) = apply_secreted_type1_cterm_tm_orientation(
            &Type1SecretedOrientationInput {
                intent: ConstructCompartmentIntent::Membrane,
                resolved_sp: ResolvedSignalPeptide::None,
                cargo_residues: &seq,
                cargo_sp_end0: 0,
                topology_spans: &spans,
                rescued_tm_spans: &[],
            },
            base_fusion.loops.clone(),
            base_topo,
        );
        assert_eq!(mem_topo, base_topo);
        assert!((mem_loops[0].p_lumenal - base_fusion.loops[0].p_lumenal).abs() < 1e-6);
    }
}

#[test]
fn w2b_inv3_rw8_ultraconserved_violation_parent_hint_suppression() {
    let seq = parse_res("MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let chain = make_minimal_chain_dto(&seq);
    let clade = CladeEvalOutcome::Evaluated {
        violations: vec![ConstructColumnViolationDto {
            query_pos_1based: Some(cpos(12)),
            centroid_col_1based: CentroidCol1::new(12).expect("col1"),
            conserved_residue: "G".to_owned(),
            actual_residue: Some("W".to_owned()),
            defect_kind: ConstructDefectKind::Substituted,
            shannon_entropy_bits: 0.05,
            clade_occupancy: 0.99,
            in_cofactor_contact: false,
            severity_tier: ViolationSeverityTier::UltraconservedError,
            domain_attribution: None,
        }],
        aligned_span: Some(cspan(1, 60)),
        unaudited_segments: Vec::new(),
        cluster_homologs: 50,
        aligned_homologs: 50,
        aligned_neff: 30.0,
        aligned_pct_id: 92.0,
    };

    let run = |has_parent: bool, fitness: &FitnessEvalOutcome| {
        run_diag_case(&DiagTestCase {
            chain: &chain,
            policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
            biology: ChainBiologyClass::default(),
            surface_cys_eval: &SurfaceCysEval::Skipped,
            clade_outcome: &clade,
            fitness_outcome: fitness,
            nglyc_sites: &[],
            post_sp_cys_count: 0,
            execution_mode: ChainAuditExecutionMode::FullProtein,
            suite_flags: AuditSuiteRequestFlags {
                has_explicit_parent: has_parent,
                ..AuditSuiteRequestFlags::default()
            },
            stoichiometry: ComplexStoichiometryKind::Monomer,
        })
        .into_iter()
        .find(|d| d.code == AuditDiagnosticCode::UltraconservedViolation)
        .and_then(|d| d.remediation)
        .expect("ULTRACONSERVED_VIOLATION emitted")
    };

    assert!(run(false, &FitnessEvalOutcome::NotApplicable).contains("pass --parent"));
    assert!(!run(true, &FitnessEvalOutcome::NotApplicable).contains("pass --parent"));
    let anchored = FitnessEvalOutcome::AbstainedLowIdentity {
        aligned_pct_id: 25.0,
        reference: ReferenceAnchor::ExplicitParent {
            label: "WT".to_owned(),
        },
    };
    assert!(!run(false, &anchored).contains("pass --parent"));
}

#[test]
fn w2b_inv5_ph74_buffer_demotion_symmetry_and_nan_fail_closed() {
    let seq = parse_res("MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let eval_buf = |active_pi: f32, z: f32, stoich: ComplexStoichiometryKind| {
        let mut ch = make_minimal_chain_dto(&seq);
        ch.buffer_audit = Some(IsoelectricBufferAuditDto {
            in_precipitation_zone: true,
            active_pi,
            net_charge_ph74: z,
            charge_curve_ph55_95: Some([z; 17]),
            recommended_acidic_buffer: Some("MES pH 6.0"),
            recommended_acidic_charge: Some(3.2),
            ..IsoelectricBufferAuditDto::default()
        });
        run_diag_case(&DiagTestCase {
            chain: &ch,
            policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
            biology: ChainBiologyClass::default(),
            surface_cys_eval: &SurfaceCysEval::Skipped,
            clade_outcome: &CladeEvalOutcome::NoCluster,
            fitness_outcome: &FitnessEvalOutcome::NotApplicable,
            nglyc_sites: &[],
            post_sp_cys_count: 0,
            execution_mode: ChainAuditExecutionMode::FullProtein,
            suite_flags: AuditSuiteRequestFlags::default(),
            stoichiometry: stoich,
        })
    };

    for pi in [7.10_f32, 7.70_f32] {
        let diags = eval_buf(pi, 0.40, ComplexStoichiometryKind::Monomer);
        let d = diags
            .iter()
            .find(|d| d.code == AuditDiagnosticCode::IsoelectricCrashPh74)
            .expect("extreme crash emitted");
        assert_eq!(d.severity, ConstructDiagnosticSeverity::Warning, "pi={pi}");
        assert!(d.remediation.as_deref().is_some_and(|r| r.contains("MES")));
    }

    for (pi, z) in [
        (7.05_f32, 0.40_f32),
        (7.75_f32, 0.40_f32),
        (7.40_f32, 1.10_f32),
    ] {
        let diags = eval_buf(pi, z, ComplexStoichiometryKind::Monomer);
        let d = diags
            .iter()
            .find(|d| d.code == AuditDiagnosticCode::IsoelectricCrashPh74)
            .expect("moderate crash emitted at Info");
        assert_eq!(
            d.severity,
            ConstructDiagnosticSeverity::Info,
            "pi={pi}, z={z}"
        );
        assert!(d.remediation.as_deref().is_some_and(|r| r.contains("MES")));
    }

    assert_eq!(
        eval_buf(7.40, 0.10, ComplexStoichiometryKind::Heteromer)
            .iter()
            .find(|d| d.code == AuditDiagnosticCode::IsoelectricCrashPh74)
            .expect("multimer crash")
            .severity,
        ConstructDiagnosticSeverity::Info
    );
    assert_eq!(
        eval_buf(f32::NAN, 0.0, ComplexStoichiometryKind::Monomer)
            .iter()
            .find(|d| d.code == AuditDiagnosticCode::IsoelectricCrashPh74)
            .expect("NaN crash")
            .severity,
        ConstructDiagnosticSeverity::Warning
    );
}

#[test]
fn w2b_inv6_ortholog_rescue_policy_gate_matrix() {
    let seq = parse_res("MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let clade = CladeEvalOutcome::NoCluster;
    let pross = RescueTrackOutcome::NotRequested;
    let serp = RescueTrackOutcome::NotRequested;
    let cys = SurfaceCysEval::Skipped;
    let make_ctx = |intent, include_rescue, topology, ig_class| EvolutionaryDiagnosticsCtx {
        vault_name: None,
        policy: AuditPolicyContext::new(intent, ExpressionHost::Auto, include_rescue, false),
        execution_mode: ChainAuditExecutionMode::FullProtein,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: ChainBiologyClass {
            topology,
            signal_peptide: ResolvedSignalPeptide::None,
            ig_class,
        },
        mature_post_sp_gravy: None,
        surface_cys_eval: &cys,
        clade_outcome: &clade,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        domain_completeness: DomainCompleteness::NotApplicable,
        pross_outcome: &pross,
        serp_outcome: &serp,
        has_batch_construct_seqs: false,
        has_dms_span: false,
        has_explicit_parent: false,
    };

    let mut passing = make_minimal_chain_dto(&seq);
    passing.protein_sol_score = Some(0.42);
    passing.gravy = Some(-0.30);
    passing.tm_helices = 0;
    assert!(!chain_warrants_ortholog_rescue(
        &passing,
        &make_ctx(
            ConstructCompartmentIntent::Cytosolic,
            false,
            ChainTopologyClass::Globular,
            IgBiologyClass::None,
        )
    ));
    assert!(chain_warrants_ortholog_rescue(
        &passing,
        &make_ctx(
            ConstructCompartmentIntent::Cytosolic,
            true,
            ChainTopologyClass::Globular,
            IgBiologyClass::None,
        )
    ));
    assert!(!chain_warrants_ortholog_rescue(
        &passing,
        &make_ctx(
            ConstructCompartmentIntent::Cytosolic,
            true,
            ChainTopologyClass::OuterMembraneBetaBarrel,
            IgBiologyClass::None,
        )
    ));
    assert!(!chain_warrants_ortholog_rescue(
        &passing,
        &make_ctx(
            ConstructCompartmentIntent::Secreted,
            true,
            ChainTopologyClass::Globular,
            IgBiologyClass::Vhh,
        )
    ));
}

#[test]
fn w2b_inv6_ortholog_candidate_hygiene_excludes_fragments_idp_and_porin() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let v_path = tmp.path().join("orth_hygiene.pvault");
    let wt =
        "MKTAYICKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEEAVQVKVKCLPDGQFEVVHSLAKWKRQQIAAALV";
    let frag =
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEEAVQVKVKALPDGQFEVVHSLAKWKRQQI-----";
    let same_sp_short =
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEEAVQVKVKALPDGQFEVVHSLAKWKRQ-------";
    let pure_idp =
        "MDEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEKEK";
    let porin =
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEEAVQVKVKALPDGQFEVVHSLAKWKRQQIAAALV";
    let cyclosporin =
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEEAVQVKVKALPDGQFEVVHSLAKWKRQQIAAALA";
    let sto = format!(
        "# STOCKHOLM 1.0\n\
         #=GF ID ORTH_HYG\n\
         #=GS WT_QUERY DE Target enzyme TaxID=9606\n\
         #=GS FRAG_OTHER DE Target enzyme (Fragment) TaxID=10090\n\
         #=GS SAME_SP_SHORT DE Target enzyme isoform TaxID=9606\n\
         #=GS PURE_IDP DE Disordered homolog TaxID=10090\n\
         #=GS OMP_PORIN DE Outer membrane porin F TaxID=562\n\
         #=GS SOL_CYCLOSPORIN DE Peptidyl-prolyl isomerase cyclosporin-binding TaxID=10090\n\
         WT_QUERY {wt}\n\
         FRAG_OTHER {frag}\n\
         SAME_SP_SHORT {same_sp_short}\n\
         PURE_IDP {pure_idp}\n\
         OMP_PORIN {porin}\n\
         SOL_CYCLOSPORIN {cyclosporin}\n\
         //\n"
    );
    let mut w = VaultWriter::new(pvault_core::types::TopologyMode::Monolithic)
        .with_entity_kind(pvault_core::types::VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(std::io::Cursor::new(sto.as_bytes()), |mut c| {
        for m in &mut c.members {
            m.termini = SequenceTermini::BOTH_INTACT;
        }
        w.add_cluster(c)
    })
    .expect("sto");
    w.finish(&v_path).expect("finish");
    let svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&v_path).expect("mmap")).expect("reader"),
    ));
    let fasta = format!(">WT_QUERY\n{wt}\n");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.include_rescue = true;
    let rep = svc.audit_construct(&q).expect("audit");
    let accs: Vec<&str> = rep.chains[0]
        .backup_orthologs
        .iter()
        .map(|o| o.accession.as_str())
        .collect();
    assert_eq!(accs, vec!["SOL_CYCLOSPORIN"]);
}

fn make_secreted_motif_ctx(residues: &[Residue]) -> ContextualMotifContext<'_> {
    ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(residues),
        intent: ConstructCompartmentIntent::Secreted,
        has_signal_peptide: false,
        sp_cleavage_pos: None,
        tm_helices: 0,
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        target_core_bounds: None,
        mature_span: None,
        topology_spans: &[],
        atoms0: None,
        gap_runs: &[],
        projection: None,
        states_3di: None,
        refuted_3d_metal_spans: &[],
        metal_coordinated_residues: &[],
        disulfide_bonded_residues: &[],
        redox_occupied_cys_1based: &[],
        has_full_cov_exp_pdb: false,
        verified_3d_cofactors: &[],
        pdom_sea_spans: &[],
        pdom_cofactors: &[],
        has_cytochrome_c_pdom: false,
    }
}

#[test]
fn w2b_inv7_secreted_nglyc_fab_v_domain_warning_vs_membrane_info() {
    let fab_str = concat!(
        "EVQLNESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAY",
        "LQMNSLRAEDTAVYYCSRWGGDGFYANDTWGQGTLVTVSSASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVS",
        "WNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKKVEPKSCDKTHTCPPCP"
    );
    let fab_res = parse_res(fab_str);
    let c1_span = cspan(121, 215);
    let part_fab = partition_chain_motifs_with_posteriors_and_extras(
        &[],
        &make_secreted_motif_ctx(&fab_res),
        &[],
        MotifStructuralExtras {
            pdom_ig_spans: &[c1_span],
            pdom_v_set_spans: &[],
            pdom_c1_set_spans: &[c1_span],
            ig_class: IgBiologyClass::FullIgHeavy,
            ..MotifStructuralExtras::default()
        },
    );
    assert!(
        part_fab
            .nglyc_sites
            .iter()
            .any(|s| s.span.start_1based() == 5 && s.role == NglycSiteRole::IgFabVariableDomain)
    );
    assert!(part_fab.nglyc_sites.iter().any(|s| {
        s.span.start_1based() > 100
            && s.span.start_1based() < 120
            && s.role == NglycSiteRole::IgFabVariableDomain
    }));
    assert!(
        part_fab
            .nglyc_sites
            .iter()
            .filter(|s| s.span.start_1based() >= 121)
            .all(|s| s.role == NglycSiteRole::Standard)
    );

    let chain_fab = make_minimal_chain_dto(&fab_res);
    let diags_fab_sec = run_diag_case(&DiagTestCase {
        chain: &chain_fab,
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        biology: ChainBiologyClass {
            ig_class: IgBiologyClass::FullIgHeavy,
            ..ChainBiologyClass::default()
        },
        surface_cys_eval: &SurfaceCysEval::Skipped,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        nglyc_sites: &part_fab.nglyc_sites,
        post_sp_cys_count: 0,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        suite_flags: AuditSuiteRequestFlags::default(),
        stoichiometry: ComplexStoichiometryKind::Monomer,
    });
    assert_eq!(
        diags_fab_sec
            .iter()
            .find(|d| d.code == AuditDiagnosticCode::SecretedNGlycosylation)
            .expect("Fab variable N-glyc")
            .severity,
        ConstructDiagnosticSeverity::Warning
    );

    let mut chain_bcr = chain_fab;
    chain_bcr.tm_helices = 1;
    let diags_bcr_mem = run_diag_case(&DiagTestCase {
        chain: &chain_bcr,
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Membrane),
        biology: ChainBiologyClass {
            ig_class: IgBiologyClass::FullIgHeavy,
            ..ChainBiologyClass::default()
        },
        surface_cys_eval: &SurfaceCysEval::Skipped,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        nglyc_sites: &part_fab.nglyc_sites,
        post_sp_cys_count: 0,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        suite_flags: AuditSuiteRequestFlags::default(),
        stoichiometry: ComplexStoichiometryKind::Monomer,
    });
    assert_eq!(
        diags_bcr_mem
            .iter()
            .find(|d| d.code == AuditDiagnosticCode::SecretedNGlycosylation)
            .expect("Membrane BCR N-glyc")
            .severity,
        ConstructDiagnosticSeverity::Info
    );
}

#[test]
fn w2b_inv7_non_antibody_pd1_vset_stays_info_ptm_inventory() {
    let pd1_res = parse_res(
        "MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSNATDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALV",
    );
    let part_pd1 = partition_chain_motifs_with_posteriors_and_extras(
        &[],
        &make_secreted_motif_ctx(&pd1_res),
        &[],
        MotifStructuralExtras {
            pdom_ig_spans: &[cspan(1, 88)],
            pdom_v_set_spans: &[cspan(1, 88)],
            pdom_c1_set_spans: &[],
            ig_class: IgBiologyClass::OtherIgDomain,
            ..MotifStructuralExtras::default()
        },
    );
    assert!(
        !part_pd1.nglyc_sites.is_empty()
            && part_pd1
                .nglyc_sites
                .iter()
                .all(|s| s.role == NglycSiteRole::Standard)
    );
    let diags_pd1 = run_diag_case(&DiagTestCase {
        chain: &make_minimal_chain_dto(&pd1_res),
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        biology: ChainBiologyClass {
            ig_class: IgBiologyClass::OtherIgDomain,
            ..ChainBiologyClass::default()
        },
        surface_cys_eval: &SurfaceCysEval::Skipped,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        nglyc_sites: &part_pd1.nglyc_sites,
        post_sp_cys_count: 0,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        suite_flags: AuditSuiteRequestFlags::default(),
        stoichiometry: ComplexStoichiometryKind::Monomer,
    });
    assert_eq!(
        diags_pd1
            .iter()
            .find(|d| d.code == AuditDiagnosticCode::SecretedNGlycosylation)
            .expect("PD-1 N-glyc Info")
            .severity,
        ConstructDiagnosticSeverity::Info
    );
}

#[test]
fn w2b_inv8_rw11_orphan_unverified_novel_fold_visibility_vs_short_peptide() {
    let seq = parse_res("MDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let chain = make_minimal_chain_dto(&seq);

    let orphan_diags = run_diag_case(&DiagTestCase {
        chain: &chain,
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
        biology: ChainBiologyClass::default(),
        surface_cys_eval: &SurfaceCysEval::Skipped,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        nglyc_sites: &[],
        post_sp_cys_count: 0,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        suite_flags: AuditSuiteRequestFlags::default(),
        stoichiometry: ComplexStoichiometryKind::Monomer,
    });
    let orphan = orphan_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::OrphanUnverifiedNovelFold)
        .expect("Orphan novel fold must emit ORPHAN_UNVERIFIED_NOVEL_FOLD");
    assert_eq!(orphan.severity, ConstructDiagnosticSeverity::Info);
    assert_eq!(
        orphan.category,
        ConstructDiagnosticCategory::StructuralNovelty
    );
    assert!(orphan.remediation.is_some());

    for (mode, clade) in [
        (
            ChainAuditExecutionMode::ShortPeptide1dOnly,
            CladeEvalOutcome::NoCluster,
        ),
        (
            ChainAuditExecutionMode::FullProtein,
            CladeEvalOutcome::EmptyWhereFilter,
        ),
    ] {
        let diags = run_diag_case(&DiagTestCase {
            chain: &chain,
            policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
            biology: ChainBiologyClass::default(),
            surface_cys_eval: &SurfaceCysEval::Skipped,
            clade_outcome: &clade,
            fitness_outcome: &FitnessEvalOutcome::NotApplicable,
            nglyc_sites: &[],
            post_sp_cys_count: 0,
            execution_mode: mode,
            suite_flags: AuditSuiteRequestFlags::default(),
            stoichiometry: ComplexStoichiometryKind::Monomer,
        });
        assert!(
            !diags
                .iter()
                .any(|d| d.code == AuditDiagnosticCode::OrphanUnverifiedNovelFold)
        );
    }
}
