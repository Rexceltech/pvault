//! Wave 1 Lane B regression tests: SP-clamp, OMP β-barrel & membrane topology,
//! Ig-V PROSS abstention & shared `SERp` colloidal charge guard, cofactor/motif
//! precision (`NH2`/`ACE`/`NME`/`FOR`, `PS00190`, dedup, CRM1 NES), conservative
//! DLVO buffer calibration, narrow co-lysis pH window, and backup ortholog hygiene.

use super::super::chain_eval::holo_propagate::{
    upsert_cofactor_annotation_canonical, validate_holo_chain_cofactors,
};
use super::super::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, ChainTopologyClass, CladeEvalOutcome,
    ContextualMotifContext, LinkerEvalOutcome, PrecomputedChainSpine, RescueTrackOutcome,
    SurfaceCysEval, partition_chain_motifs,
};
use super::super::crop_3d::{
    FourLayerCropInput, PredictedSpClampOutcome, apply_predicted_sp_clamp_to_crop,
    evaluate_predicted_sp_clamp, filter_compartment_implausible_removed_motifs,
    is_removed_functional_motif_compartment_plausible, resolve_4layer_3d_soluble_core_crop,
};
use super::super::diagnostics::{AuditedSlice, OrthologComplexContext, emit_slice_diagnostics};
use super::super::linkers_orthologs::{
    LabeledDomainSpan, TAX_ID_SYNTHETIC_CONSTRUCT, TAX_ID_UNIDENTIFIED,
    is_authoritative_ig_domain_chain_with_cues, is_excluded_ortholog_tax_id,
    is_within_ortholog_mature_length_window,
};
use super::super::surface_and_rescue::{
    PrecomputedChainSpineCore, ProssRescueAbstention, SerpRescueAbstention, SpineCoreBuildSpec,
    filter_serp_patches_colloidal_safe,
};
use super::super::*;
use super::fixtures::*;
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::{
    CleavageEvalOptions, ComplexSubunitTitrationInput, ConstructCompartmentIntent,
    ConstructDiagnosticSeverity, IsoelectricBufferAuditDto, MembraneNTermTopology,
    ProtectedCoreAnchor, RemovedFunctionalMotifDto, SignalPeptideOverride, TopologySpanDto,
    TopologySpanKind, compute_soluble_core_crop,
};
use pvault_core::types::{
    CofactorClass, CofactorCode, ConstructSpan1, PolypeptideSlice, Residue, StructureSource,
};
use pvault_query::prosite::{MotifCatalogSource, MotifCategory};
use pvault_query::service::MatchedCatalogMotifDto;
use pvault_storage::backend::LocalMmapStorage;

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn minimal_chain_dto(seq_len: u16) -> ChainViabilityDto {
    let seq = vec![Residue::A; usize::from(seq_len)];
    let mut dto = make_minimal_chain_dto(&seq);
    dto.gravy = Some(-0.35);
    dto.net_charge_ph74 = Some(-4.0);
    dto.protein_sol_score = Some(0.68);
    dto.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: 5.5,
        net_charge_ph74: -4.0,
        ..IsoelectricBufferAuditDto::default()
    });
    dto
}

fn default_diagnostics_input<'a>(
    chain: &'a ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    biology: ChainBiologyClass,
    pross_outcome: &'a RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    serp_outcome: &'a RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
) -> AuditedSlice<'a> {
    AuditedSlice {
        chain,
        vault_name: None,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::new(
            intent,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology,
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: 0,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        pross_outcome,
        serp_outcome,
        surface_cys_eval: &SurfaceCysEval::Skipped,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        linker_eval: &LinkerEvalOutcome::Unannotated,
        crop_decision: &crate::CropDecision::NotNeeded,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        slice_kind: crate::diagnostics::SliceKind::FullConstruct,
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
        one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
    }
}

fn build_empty_spine(poly: PolypeptideSlice<'_>) -> PrecomputedChainSpine {
    let len = poly.residues().len();
    let core = PrecomputedChainSpineCore::build_with_spec(SpineCoreBuildSpec {
        construct_slice: poly,
        pre_resolved_3d: None,
        afdb_disorder_track: None,
        sp_override: SignalPeptideOverride::Predicted,
        curated_stored_tm_helices: None,
        propagated_metal_cys_construct_indices: &[],
        vetted_cofactor_contacts: crate::chain_eval::holo_propagate::VettedCofactorContacts::empty(
        ),
        vetted_primary_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryAtomContacts::empty(),
        direct_primary_verified_cofactors: &[],
    });
    PrecomputedChainSpine {
        matched_motifs: Vec::new(),
        pre_resolved_3d: None,
        core,
        quaternary_interface_mask: pvault_core::types::FrameMask::falses(len),
        interchain_3d_mask: pvault_core::types::FrameMask::falses(len),
        interchain_disulfide_mask: pvault_core::types::FrameMask::falses(len),
        cofactor_pocket_mask: pvault_core::types::FrameMask::falses(len),
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::empty(),
        vetted_primary_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryAtomContactsBuf::empty(),
        direct_primary_verified_cofactors: Vec::new(),
        propagated_metal_cys_construct_indices: Vec::new(),
        verified_3d_cofactors: Vec::new(),
        verified_3d_cofactor_spans: Vec::new(),
        has_shared_3d_co_complex: false,
    }
}

#[test]
fn w1b_req1_predicted_sp_clamp_respects_pdom_and_disulfide_and_retracts_below_15() {
    let domain_pf00062 = [LabeledDomainSpan {
        span: [19, 130],
        family_name: Some("PF00062".to_owned()),
    }];
    let disulf_cys24 = [ProtectedCoreAnchor::disulfide_bridge(24, 100, 147)];

    // LYSC_CHICK-like: predicted SP 1..22 slices 4 aa into PF00062 [19..=130] -> clamped to 18
    assert_eq!(
        evaluate_predicted_sp_clamp(cpos(22), 147, &domain_pf00062, &disulf_cys24),
        PredictedSpClampOutcome::Clamped {
            raw_cleavage_pos: cpos(22),
            new_cleavage_pos: cpos(18),
        }
    );

    // Without .pdom, Cys24 3D disulfide imposes >=2 aa margin -> max_sp_end = 24 - 3 = 21
    assert_eq!(
        evaluate_predicted_sp_clamp(cpos(23), 147, &[], &disulf_cys24),
        PredictedSpClampOutcome::Clamped {
            raw_cleavage_pos: cpos(23),
            new_cleavage_pos: cpos(21),
        }
    );

    // Domain starting at aa 10 -> max_sp_end = 9 < 15 -> retracted completely
    let early_dom = [LabeledDomainSpan {
        span: [10, 120],
        family_name: Some("PF_EARLY".to_owned()),
    }];
    assert_eq!(
        evaluate_predicted_sp_clamp(cpos(20), 147, &early_dom, &[]),
        PredictedSpClampOutcome::RetractedBelowMinLength {
            raw_cleavage_pos: cpos(20),
        }
    );

    // Sub-domain starting at aa 1 (`[1..=120]` in 147 aa chain -> `0 < 15`) and 3D disulfide at
    // aa <= 2 (`0 < 15`) both retract, while a whole-sequence `[1..=147]` full-precursor envelope
    // (e.g. `Q14118/1-895` Stockholm record) does not erase a real SP.
    let nterm_dom = [LabeledDomainSpan {
        span: [1, 120],
        family_name: Some("PF_NTERM".to_owned()),
    }];
    assert_eq!(
        evaluate_predicted_sp_clamp(cpos(20), 147, &nterm_dom, &[]),
        PredictedSpClampOutcome::RetractedBelowMinLength {
            raw_cleavage_pos: cpos(20),
        }
    );
    let full_precursor_env = [LabeledDomainSpan {
        span: [1, 147],
        family_name: Some("PF_FULL".to_owned()),
    }];
    assert_eq!(
        evaluate_predicted_sp_clamp(cpos(20), 147, &full_precursor_env, &[]),
        PredictedSpClampOutcome::Unchanged
    );
    let nterm_disulf = [ProtectedCoreAnchor::disulfide_bridge(2, 50, 147)];
    assert_eq!(
        evaluate_predicted_sp_clamp(cpos(20), 147, &[], &nterm_disulf),
        PredictedSpClampOutcome::RetractedBelowMinLength {
            raw_cleavage_pos: cpos(20),
        }
    );

    // Apply clamped outcome directly to SolubleCoreCropDto and verify rebased span & rationale
    let seq = parse_res(&"M".repeat(147));
    let poly = PolypeptideSlice::full_length(&seq);
    let mut crop = compute_soluble_core_crop(poly);
    crop.crop_applied = true;
    crop.recommended_span = ConstructSpan1::from_raw_1based(23, 147);
    crop.trimmed_n_term_residues = 22;
    crop.trimmed_c_term_residues = 0;
    crop.signal_peptide_cleavage_pos = Some(cpos(22));
    crop.topology_spans = vec![TopologySpanDto {
        kind: TopologySpanKind::SignalPeptide,
        span: cspan(1, 22),
        peak_score: 22.0,
        heptad_stutters: None,
        oligomer_state: None,
        provenance: None,
    }];
    crop.rationale = vec![
        "Trimmed N-terminal secretory signal peptide (aa 1..22) for cytosolic expression."
            .to_owned(),
    ];
    apply_predicted_sp_clamp_to_crop(
        &mut crop,
        PredictedSpClampOutcome::Clamped {
            raw_cleavage_pos: cpos(22),
            new_cleavage_pos: cpos(18),
        },
        poly,
    );
    assert_eq!(crop.signal_peptide_cleavage_pos, Some(cpos(18)));
    assert_eq!(
        crop.recommended_span,
        ConstructSpan1::from_raw_1based(19, 147)
    );
    assert_eq!(crop.trimmed_n_term_residues, 18);
    assert!(
        crop.rationale[0].contains("clamped before domain/disulfide"),
        "Rationale must reflect domain/disulfide clamping: {:?}",
        crop.rationale
    );
}

#[test]
fn w1b_req1_omp_beta_barrel_cytosolic_warning_and_crop_block() {
    let seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(4));
    let poly = PolypeptideSlice::full_length(&seq);
    let chain = minimal_chain_dto(u16::try_from(seq.len()).expect("len"));
    let bio = ChainBiologyClass {
        topology: ChainTopologyClass::OuterMembraneBetaBarrel,
        ..ChainBiologyClass::default()
    };
    let pross = RescueTrackOutcome::NotRequested;
    let serp = RescueTrackOutcome::NotRequested;
    let diags = emit_slice_diagnostics(&default_diagnostics_input(
        &chain,
        ConstructCompartmentIntent::Cytosolic,
        bio,
        &pross,
        &serp,
    ));
    assert!(
        diags.iter().any(|d| {
            d.code.as_str() == "OMP_BETA_BARREL_IN_CYTOSOLIC"
                && d.severity == ConstructDiagnosticSeverity::Warning
        }),
        "OMP beta-barrel under Cytosolic intent must emit Warning OMP_BETA_BARREL_IN_CYTOSOLIC: {diags:?}"
    );
    assert!(
        !diags
            .iter()
            .any(|d| d.code.as_str() == "CYTOSOLIC_SOLUBLE_TOPOLOGY_PASS"),
        "OMP beta-barrel must NEVER emit CYTOSOLIC_SOLUBLE_TOPOLOGY_PASS: {diags:?}"
    );

    // 4-layer soluble core crop must refuse to crop an OMP beta-barrel
    let spine = build_empty_spine(poly);
    let mut base_crop = compute_soluble_core_crop(poly);
    base_crop.crop_applied = true;
    base_crop.recommended_span = ConstructSpan1::from_raw_1based(22, 160);
    base_crop.trimmed_n_term_residues = 21;
    let cargo_cleavage = pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let out = resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Cytosolic,
        topology_class: ChainTopologyClass::OuterMembraneBetaBarrel,
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        has_signal_peptide: true,
        base_crop,
        pre_abstention_reason: None,
        spine: &spine,
        admitted_domains: &[],
        clade_profile: None,
        aligned_query_cols: None,
        cargo_cleavage_profile: &cargo_cleavage,
    });
    assert!(
        !out.crop.crop_applied,
        "OMP beta-barrel soluble-core crop must be blocked: {:?}",
        out.crop
    );
    assert!(
        out.abstention_reason
            .as_deref()
            .is_some_and(|r| r.to_ascii_lowercase().contains("outer-membrane β-barrel")),
        "Expected OMP beta-barrel crop abstention reason: {:?}",
        out.abstention_reason
    );
}

#[test]
fn w1b_req1_multipass_tm_residual_fragment_gate_and_membrane_intent_hygiene() {
    // 1. Multi-pass GPCR-like construct (2 TM helices + hydrophobic residual C-term 97..=156)
    //    must NOT be cropped to the hydrophobic residual fragment under Cytosolic intent.
    let mut seq = parse_res(&"DKEQRNST".repeat(12)); // 96 aa prefix
    seq.extend(parse_res(
        "LLLLVVVVIIIIFFFFWWWWLLLLVVVVIIIIFFFFWWWWLLLLVVVVIIIIFFFFWWWW",
    )); // 60 aa hydrophobic residual
    let poly = PolypeptideSlice::full_length(&seq);
    let seq_len_u16 = u16::try_from(seq.len()).expect("len");
    let mut base_crop = compute_soluble_core_crop(poly);
    base_crop.crop_applied = true;
    base_crop.recommended_span = ConstructSpan1::from_raw_1based(97, seq_len_u16);
    base_crop.trimmed_n_term_residues = 96;
    base_crop.trimmed_c_term_residues = 0;
    base_crop.topology_spans = vec![
        TopologySpanDto {
            kind: TopologySpanKind::TransmembraneHelix,
            span: cspan(10, 30),
            peak_score: 2.2,
            heptad_stutters: None,
            oligomer_state: None,
            provenance: None,
        },
        TopologySpanDto {
            kind: TopologySpanKind::TransmembraneHelix,
            span: cspan(50, 70),
            peak_score: 2.3,
            heptad_stutters: None,
            oligomer_state: None,
            provenance: None,
        },
    ];
    base_crop.rationale = vec!["Excised 2 TM helices.".to_owned()];

    let spine = build_empty_spine(poly);
    let cargo_cleavage = pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let out = resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Cytosolic,
        topology_class: ChainTopologyClass::MultiPassTm,
        raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        has_signal_peptide: false,
        base_crop: base_crop.clone(),
        pre_abstention_reason: None,
        spine: &spine,
        admitted_domains: &[],
        clade_profile: None,
        aligned_query_cols: None,
        cargo_cleavage_profile: &cargo_cleavage,
    });
    assert!(
        !out.crop.crop_applied,
        "Hydrophobic TM7+H8-like residual fragment must not be recommended as a soluble core crop: {:?}",
        out.crop
    );
    assert!(
        out.abstention_reason
            .as_deref()
            .is_some_and(|r| r.contains("residual fragment") && r.contains("Membrane")),
        "Expected multi-pass TM abstention message: {:?}",
        out.abstention_reason
    );
}

#[test]
fn w1b_req1_membrane_intent_skips_globular_pass_and_n_out_myristoylation() {
    let myrist_motif = RemovedFunctionalMotifDto {
        motif_id: "myristoylation_n_gly".to_owned(),
        name: "N-terminal Myristoylation Site".to_owned(),
        span: cspan(1, 7),
    };
    let seq = parse_res(&"DKEQRNST".repeat(20));
    let mut base_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq));
    let mut mem_chain = minimal_chain_dto(160);
    mem_chain.tm_helices = 6;
    mem_chain.gravy = Some(0.48);
    mem_chain.longest_idr = 10;
    base_crop.removed_functional_motifs = vec![myrist_motif.clone()];
    mem_chain.soluble_core_crop = Some(base_crop);

    let pross = RescueTrackOutcome::NotRequested;
    let serp = RescueTrackOutcome::NotRequested;
    let mut input = default_diagnostics_input(
        &mem_chain,
        ConstructCompartmentIntent::Membrane,
        ChainBiologyClass::default(),
        &pross,
        &serp,
    );
    input.raw_membrane_n_term_topology = MembraneNTermTopology::LumenalOrPeriplasmicOutside;
    let diags = emit_slice_diagnostics(&input);
    assert!(
        !diags
            .iter()
            .any(|d| d.code.as_str() == "GLOBULAR_ORDER_AND_HYDROPATHY_PASS"),
        "Membrane intent must NOT emit GLOBULAR_ORDER_AND_HYDROPATHY_PASS: {diags:?}"
    );
    assert!(
        !diags.iter().any(|d| {
            d.code.as_str() == "CROP_EXCISES_FUNCTIONAL_MOTIF"
                && d.message.contains("myristoylation_n_gly")
        }),
        "N_out Membrane protein must suppress cytosolic myristoylation_n_gly crop warning: {diags:?}"
    );

    // Confirm compartment plausibility helper explicitly distinguishes N_out vs N_in
    assert!(!is_removed_functional_motif_compartment_plausible(
        &myrist_motif,
        &mem_chain.crop().topology_spans,
        ConstructCompartmentIntent::Membrane,
        MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        false,
    ));
    assert!(is_removed_functional_motif_compartment_plausible(
        &myrist_motif,
        &mem_chain.crop().topology_spans,
        ConstructCompartmentIntent::Membrane,
        MembraneNTermTopology::CytosolicInside,
        false,
    ));
    let mut motif_crop = mem_chain.crop().clone();
    filter_compartment_implausible_removed_motifs(
        &mut motif_crop,
        ConstructCompartmentIntent::Membrane,
        MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        false,
    );
    assert!(motif_crop.removed_functional_motifs.is_empty());
}

#[test]
fn w1b_req2_ig_v_detection_pross_abstention_shared_serp_colloidal_guard_and_none_needed() {
    // 1. Trastuzumab scFv (VH-(GGGGS)3-VL) with zero .pdom hits is detected as Ig-V
    let trastuzumab_scfv = parse_res(concat!(
        "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
        "GGGGSGGGGSGGGGS",
        "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK"
    ));
    assert!(
        is_authoritative_ig_domain_chain_with_cues(
            false,
            &[],
            &[],
            &trastuzumab_scfv,
            &[Some("UniRef100_B0AZK4 Single-chain Fv fragment")],
        ),
        "Trastuzumab scFv must be detected as Ig-V even when .pdom is absent"
    );
    // Negative controls: FabI, Ig-binding protein, Fc receptor, and UniProt base-36 accessions embedding VHH/SCFV
    let generic_seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(4));
    assert!(!is_authoritative_ig_domain_chain_with_cues(
        false,
        &[],
        &[],
        &generic_seq,
        &[
            Some("Enoyl-[acyl-carrier-protein] reductase [NADH] FabI"),
            Some("Immunoglobulin G-binding protein G"),
            Some("High affinity immunoglobulin gamma Fc receptor I"),
            Some("Q9VHH3"),
            Some(">sp|Q9VHH3|DROS_MEL"),
            Some("A0A0SCFV1"),
        ],
    ));
    // Delimited VHH / scFv tokens must still match
    assert!(is_authoritative_ig_domain_chain_with_cues(
        false,
        &[],
        &[],
        &generic_seq,
        &[Some("anti-GFP-VHH")],
    ));
    assert!(is_authoritative_ig_domain_chain_with_cues(
        false,
        &[],
        &[],
        &generic_seq,
        &[Some("VHH_nb")],
    ));

    // 2. Shared ColloidalChargeGuard applied to SERp blocks basic-construct K->A patch that drops |Z_74| < 1.50
    let mut basic_seq = parse_res("MAAAAKAAAAKAAAAKAAAADAAAAEAAAAKAAAAKAAAAKAAAAEAAAADAAAA");
    basic_seq.extend(parse_res("AAAAEAAAADAAAAKAAAAKAAAAKAAAA"));
    let wt_audit = pvault_core::biophysics::evaluate_isoelectric_buffer_audit(&basic_seq);
    assert!(
        !wt_audit.in_precipitation_zone && wt_audit.net_charge_ph74 > 1.5,
        "Test fixture must start outside the pH 7.40 crash zone with modest positive charge: {wt_audit:?}"
    );
    let crashing_patch = pvault_3d::SerpPatchDto {
        span: cspan(6, 11),
        motif: "KAAAAK".to_owned(),
        mean_hse_up: 3.0,
        mean_sap_8a: 0.25,
        mean_shannon_entropy_bits: 2.1,
        trevino_solubility_guarded: false,
        suggested_substitutions: vec!["K6A".to_owned(), "K11A".to_owned()],
    };
    let (accepted, all_blocked) =
        filter_serp_patches_colloidal_safe(&basic_seq, 0, &[crashing_patch], 3);
    assert!(
        accepted.is_empty() && all_blocked,
        "SERp patch dropping construct into pH 7.40 precipitation zone must be blocked by ColloidalChargeGuard: accepted={accepted:?}, all_blocked={all_blocked}"
    );
}

#[test]
fn w1b_req2_pross_ig_v_serp_colloidal_and_none_needed_diagnostics() {
    let chain = minimal_chain_dto(240);
    let pross_ig = RescueTrackOutcome::Skipped(ProssRescueAbstention::AntibodyIgV);
    let serp_colloidal = RescueTrackOutcome::Skipped(SerpRescueAbstention::ColloidalChargeBlocked);
    let diags_ig = emit_slice_diagnostics(&default_diagnostics_input(
        &chain,
        ConstructCompartmentIntent::Secreted,
        ChainBiologyClass {
            ig_class: crate::chain_eval::IgBiologyClass::Vhh,
            ..ChainBiologyClass::default()
        },
        &pross_ig,
        &serp_colloidal,
    ));
    assert!(
        diags_ig.iter().any(|d| {
            d.code.as_str() == "PROSS_RESCUE_SKIPPED"
                && d.message.contains("somatic hypermutation")
                && d.message.contains("CDR")
        }),
        "AntibodyIgV must emit PROSS_RESCUE_SKIPPED naming somatic hypermutation & CDRs: {diags_ig:?}"
    );
    assert!(
        diags_ig.iter().any(|d| {
            d.code.as_str() == "SERP_RESCUE_SKIPPED"
                && d.message.contains("pH 7.40 isoelectric precipitation zone")
        }),
        "SERp colloidal charge block must emit SERP_RESCUE_SKIPPED: {diags_ig:?}"
    );

    let pross_none = RescueTrackOutcome::NoneNeeded;
    let serp_none = RescueTrackOutcome::NoneNeeded;
    let diags_both_none = emit_slice_diagnostics(&default_diagnostics_input(
        &chain,
        ConstructCompartmentIntent::Cytosolic,
        ChainBiologyClass::default(),
        &pross_none,
        &serp_none,
    ));
    assert!(
        diags_both_none.iter().any(|d| {
            d.code.as_str() == "PROSS_SERP_RESCUE_NONE_NEEDED"
                && d.severity == ConstructDiagnosticSeverity::Pass
        }),
        "Both PROSS & SERp NoneNeeded must emit Pass PROSS_SERP_RESCUE_NONE_NEEDED: {diags_both_none:?}"
    );
    let diags_pross_only_none = emit_slice_diagnostics(&default_diagnostics_input(
        &chain,
        ConstructCompartmentIntent::Cytosolic,
        ChainBiologyClass::default(),
        &pross_none,
        &serp_colloidal,
    ));
    assert!(
        diags_pross_only_none.iter().any(|d| {
            d.code.as_str() == "PROSS_RESCUE_NONE_NEEDED"
                && d.severity == ConstructDiagnosticSeverity::Info
        }),
        "PROSS NoneNeeded (while SERp is Skipped/Proposed, e.g. CAH2 H94A) must emit explicit Info PROSS_RESCUE_NONE_NEEDED: {diags_pross_only_none:?}"
    );
}

#[test]
fn w1b_req3_terminal_cap_runtime_exclusion() {
    // Runtime validation excludes NH2/ACE/NME/FOR even if present in an older structures.p3d
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV");
    let atoms: Vec<BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "i < 40 fits in f32")]
            let x = (i as f32) * 3.8;
            BackboneResidueAtoms {
                n: [x - 0.5, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 0.5, 0.0, 0.0],
                o: [x + 0.5, 1.0, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    let mut holo_ctx = build_synthetic_precomputed_3d(&seq, atoms, None);
    holo_ctx.resolved_3d.structure_source = Some(StructureSource::WwPdb);
    holo_ctx.resolved_3d.primary_accession = Some("1MBP_A".to_owned());
    holo_ctx.resolved_3d.bound_cofactors = vec![
        CofactorCode::from_ascii_const(b"NH2"),
        CofactorCode::from_ascii_const(b"ACE"),
        CofactorCode::from_ascii_const(b"NME"),
        CofactorCode::from_ascii_const(b"FOR"),
    ];
    let holo_res = validate_holo_chain_cofactors(&holo_ctx, &seq, true);
    assert!(
        holo_res.verified_cofactors.is_empty(),
        "Runtime holo validation must drop NH2/ACE/NME/FOR terminal caps: {:?}",
        holo_res.verified_cofactors
    );
}

#[test]
fn w1b_req3_heme_c_cxxch_gating_and_oracle19_apo_preservation() {
    // Cytochrome c CxxCH (`PS00190`) is gated on PF00034/CL0022 or 3D holo heme,
    // while other curated PROSITE apo motifs (`PS00086`) remain intact (Oracle 19).
    let egfr_like = parse_res("MKTAYIAKCAACHKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ");
    let poly = PolypeptideSlice::full_length(&egfr_like);
    let heme_c_motif = MatchedCatalogMotifDto {
        id: "heme_c_cxxch".to_owned(),
        handle: "@heme_c_cxxch".to_owned(),
        name: "Cytochrome c Heme-Binding Site (CxxCH)".to_owned(),
        pattern: "C-x(2)-C-H".to_owned(),
        category: MotifCategory::CofactorMetal,
        category_label: "Cofactor/Metal".to_owned(),
        source: MotifCatalogSource::Curated,
        description: "Cytochrome c covalent heme-binding signature".to_owned(),
        is_3di: false,
        secondary_id: Some("PS00190".to_owned()),
        spans: vec![cspan(9, 13)],
        high_frequency: false,
    };
    let p450_motif = MatchedCatalogMotifDto {
        id: "PS00086".to_owned(),
        handle: "@PS00086".to_owned(),
        name: "Cytochrome P450 cysteine heme-iron ligand signature".to_owned(),
        pattern: "[FW]-[SGNH]-x-[GD]-{F}-[RKHPT]-{P}-C-[LIVMFAP]-[GAD]".to_owned(),
        category: MotifCategory::CofactorMetal,
        category_label: "Cofactor/Metal".to_owned(),
        source: MotifCatalogSource::Prosite,
        description: "Cytochrome P450 cysteine heme-iron ligand signature".to_owned(),
        is_3di: false,
        secondary_id: Some("PS00086".to_owned()),
        spans: vec![cspan(20, 29)],
        high_frequency: false,
    };
    let mut ctx = ContextualMotifContext {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Secreted,
        has_signal_peptide: true,
        sp_cleavage_pos: Some(cpos(18)),
        tm_helices: 0,
        raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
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
    };
    let no_cytc = partition_chain_motifs(&[heme_c_motif.clone(), p450_motif], &ctx);
    assert!(
        !no_cytc
            .cofactors
            .iter()
            .any(|c| c.label.contains("Heme (c-type)")),
        "Bare CxxCH without PF00034/CL0022 or 3D heme must be suppressed: {:?}",
        no_cytc.cofactors
    );
    assert!(
        no_cytc
            .cofactors
            .iter()
            .any(|c| c.label.to_ascii_lowercase().contains("heme")),
        "Other curated PROSITE apo cofactor motifs (PS00086) must remain intact for Oracle 19: {:?}",
        no_cytc.cofactors
    );

    ctx.has_cytochrome_c_pdom = true;
    let with_cytc = partition_chain_motifs(&[heme_c_motif], &ctx);
    assert!(
        with_cytc
            .cofactors
            .iter()
            .any(|c| c.label.contains("Cytochrome c")),
        "PF00034/CL0022 cytochrome c domain must retain Cytochrome c CxxCH cofactor: {:?}",
        with_cytc.cofactors
    );
}

#[test]
fn w1b_req3_canonical_cofactor_dedup_verified_wording_and_crm1_nes_gating() {
    // 1. Permutation-invariant canonical chemical-group dedup preserves co-bound PdbHolo ligands
    let motif_heme = CofactorAnnotationDto {
        label: "Heme (b-type)".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::Motif1d,
        verified_3d: false,

        chain_ids: Vec::new(),
        binding_span: None,
        bayesian_posterior: None,
    };
    let pdb_hem = CofactorAnnotationDto {
        label: "HEM".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::PdbHolo,
        verified_3d: true,

        chain_ids: Vec::new(),
        binding_span: None,
        bayesian_posterior: None,
    };
    let pdb_hec = CofactorAnnotationDto {
        label: "HEC".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::PdbHolo,
        verified_3d: true,

        chain_ids: Vec::new(),
        binding_span: None,
        bayesian_posterior: None,
    };
    let mut order_a = Vec::new();
    upsert_cofactor_annotation_canonical(&mut order_a, motif_heme.clone());
    upsert_cofactor_annotation_canonical(&mut order_a, pdb_hem.clone());
    let mut order_b = Vec::new();
    upsert_cofactor_annotation_canonical(&mut order_b, pdb_hem);
    upsert_cofactor_annotation_canonical(&mut order_b, motif_heme.clone());
    assert_eq!(order_a.len(), 1);
    assert_eq!(order_a, order_b);
    assert_eq!(order_a[0].label, "HEM");
    assert_eq!(order_a[0].provenance, CofactorProvenance::PdbHolo);
    // Co-bound distinct PdbHolo ligands (HEM + HEC) both preserved
    upsert_cofactor_annotation_canonical(&mut order_a, pdb_hec);
    assert_eq!(order_a.len(), 2);

    // Exact-match provenance upgrade MUST evict lower-provenance peers in the same canonical group
    // across all insertion permutations (`INV-W1B-COFACTOR-MOTIF-7`).
    let zn_m1 = CofactorAnnotationDto {
        label: "Zn2+ / structural metal".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::Motif1d,
        verified_3d: false,

        chain_ids: Vec::new(),
        binding_span: None,
        bayesian_posterior: None,
    };
    let zn_m2 = CofactorAnnotationDto {
        label: "Zn2+".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::Motif1d,
        verified_3d: false,

        chain_ids: Vec::new(),
        binding_span: None,
        bayesian_posterior: None,
    };
    let zn_g3d = CofactorAnnotationDto {
        label: "Zn2+ / structural metal".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::Geometry3d,
        verified_3d: true,

        chain_ids: Vec::new(),
        binding_span: None,
        bayesian_posterior: None,
    };
    let mut zn_fwd = Vec::new();
    for a in [zn_m1.clone(), zn_m2.clone(), zn_g3d.clone()] {
        upsert_cofactor_annotation_canonical(&mut zn_fwd, a);
    }
    let mut zn_rev = Vec::new();
    for a in [zn_g3d.clone(), zn_m2, zn_m1] {
        upsert_cofactor_annotation_canonical(&mut zn_rev, a);
    }
    assert_eq!(zn_fwd, vec![zn_g3d.clone()]);
    assert_eq!(zn_rev, vec![zn_g3d]);
}

#[test]
fn w1b_req3_rule3_equal_provenance_dedup_and_heteronuclear_mofes() {
    // Rule 3 (`INV-W1B-COFACTOR-MOTIF-7`): equal-provenance non-PdbHolo synonyms resolve via
    // deterministic `(label.len(), label)` total order in both insertion orders, while
    // heteronuclear `[Mo-3Fe-4S]` stays distinct from homonuclear `[4Fe-4S]`.
    let heme_short = CofactorAnnotationDto {
        label: "Heme c".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::Motif1d,
        verified_3d: false,

        chain_ids: Vec::new(),
        binding_span: None,
        bayesian_posterior: None,
    };
    let heme_long = CofactorAnnotationDto {
        label: "Cytochrome c Heme-Binding CxxCH".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::Motif1d,
        verified_3d: false,

        chain_ids: Vec::new(),
        binding_span: None,
        bayesian_posterior: None,
    };
    let mut h_fwd = Vec::new();
    upsert_cofactor_annotation_canonical(&mut h_fwd, heme_short.clone());
    upsert_cofactor_annotation_canonical(&mut h_fwd, heme_long.clone());
    let mut h_rev = Vec::new();
    upsert_cofactor_annotation_canonical(&mut h_rev, heme_long);
    upsert_cofactor_annotation_canonical(&mut h_rev, heme_short.clone());
    assert_eq!(h_fwd, vec![heme_short.clone()]);
    assert_eq!(h_rev, vec![heme_short]);

    let fes_rad_sam = CofactorAnnotationDto {
        label: "4Fe-4S cluster (Radical SAM)".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::Motif1d,
        verified_3d: false,

        chain_ids: Vec::new(),
        binding_span: None,
        bayesian_posterior: None,
    };
    let nifq_mo_fes = CofactorAnnotationDto {
        label: "NifQ [Mo-3Fe-4S] Cofactor Cluster".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::Motif1d,
        verified_3d: false,

        chain_ids: Vec::new(),
        binding_span: None,
        bayesian_posterior: None,
    };
    let mut mofes_fwd = Vec::new();
    upsert_cofactor_annotation_canonical(&mut mofes_fwd, fes_rad_sam.clone());
    upsert_cofactor_annotation_canonical(&mut mofes_fwd, nifq_mo_fes.clone());
    let mut mofes_rev = Vec::new();
    upsert_cofactor_annotation_canonical(&mut mofes_rev, nifq_mo_fes.clone());
    upsert_cofactor_annotation_canonical(&mut mofes_rev, fes_rad_sam.clone());
    assert_eq!(mofes_fwd.len(), 2);
    assert_eq!(mofes_rev.len(), 2);
    assert!(mofes_fwd.contains(&fes_rad_sam) && mofes_fwd.contains(&nifq_mo_fes));
    assert!(mofes_rev.contains(&fes_rad_sam) && mofes_rev.contains(&nifq_mo_fes));
}

#[test]
fn w1b_req3_unverified_1d_cofactor_wording() {
    let motif_heme = CofactorAnnotationDto {
        label: "Heme (b-type)".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::Motif1d,
        verified_3d: false,

        chain_ids: Vec::new(),
        binding_span: None,
        bayesian_posterior: None,
    };

    // 4. Unverified 1D cofactor bucket MUST NOT claim "verified"
    let mut cof_diags = Vec::new();
    crate::AuditSvc::<LocalMmapStorage>::emit_classified_cofactor_diagnostics(
        &[motif_heme],
        &mut cof_diags,
    );
    assert_eq!(cof_diags.len(), 1);
    assert!(
        !cof_diags[0].message.contains("Structurally coordinated")
            && !cof_diags[0].message.contains("3D verified"),
        "Unverified 1D cofactor must not claim 3D verification: {}",
        cof_diags[0].message
    );
    assert!(
        cof_diags[0].message.contains("unverified in 3D"),
        "Expected unverified 1D candidate wording: {}",
        cof_diags[0].message
    );
}

#[test]
fn w1b_req3_crm1_nes_compartment_gating() {
    let nes_ecto_motif = RemovedFunctionalMotifDto {
        motif_id: "nuclear_export_nes".to_owned(),
        name: "CRM1 Leucine-Rich Nuclear Export (NES)".to_owned(),
        span: cspan(30, 42),
    };
    let nes_ic_motif = RemovedFunctionalMotifDto {
        motif_id: "nuclear_export_nes".to_owned(),
        name: "CRM1 Leucine-Rich Nuclear Export (NES)".to_owned(),
        span: cspan(80, 92),
    };
    let tm_span = [TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: cspan(45, 65),
        peak_score: 2.2,
        heptad_stutters: None,
        oligomer_state: None,
        provenance: None,
    }];

    // 1. Secreted intent suppresses CRM1 NES completely
    assert!(!is_removed_functional_motif_compartment_plausible(
        &nes_ecto_motif,
        &[],
        ConstructCompartmentIntent::Secreted,
        MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        true,
    ));

    // 2. Type-I Membrane protein (EGFR-like: SP + TM1 at 45..=65, N_out):
    //    ectodomain NES [30..=42] upstream of TM1 is suppressed, intracellular NES [80..=92] is retained.
    assert!(!is_removed_functional_motif_compartment_plausible(
        &nes_ecto_motif,
        &tm_span,
        ConstructCompartmentIntent::Membrane,
        MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        true,
    ));
    assert!(is_removed_functional_motif_compartment_plausible(
        &nes_ic_motif,
        &tm_span,
        ConstructCompartmentIntent::Membrane,
        MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        true,
    ));

    // 3. Cytosolic intent without SP retains CRM1 NES
    assert!(is_removed_functional_motif_compartment_plausible(
        &nes_ecto_motif,
        &[],
        ConstructCompartmentIntent::Cytosolic,
        MembraneNTermTopology::Indeterminate,
        false,
    ));

    // 4. Filter helper removes ectodomain NES from crop.removed_functional_motifs while retaining cytosolic NES
    let seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(3));
    let mut crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq));
    crop.topology_spans = tm_span.to_vec();
    crop.removed_functional_motifs = vec![nes_ecto_motif, nes_ic_motif.clone()];
    filter_compartment_implausible_removed_motifs(
        &mut crop,
        ConstructCompartmentIntent::Membrane,
        MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        true,
    );
    assert_eq!(crop.removed_functional_motifs, vec![nes_ic_motif]);
}

#[test]
fn w1b_req4_dlvo_buffer_calibration_narrow_colysis_window_and_ortholog_hygiene() {
    // 1. Ubiquitin-like chain: |7.40 - pI| > 0.50, |Z| < 1.50, protein_sol >= 0.55, gravy < -0.20 -> Info LOW_NET_CHARGE_PH74
    let mut ubq_chain = minimal_chain_dto(76);
    ubq_chain.gravy = Some(-0.49);
    ubq_chain.protein_sol_score = Some(0.66);
    ubq_chain.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: true,
        active_pi: 6.56,
        net_charge_ph74: -0.95,
        ..IsoelectricBufferAuditDto::default()
    });
    let pross = RescueTrackOutcome::NotRequested;
    let serp = RescueTrackOutcome::NotRequested;
    let diags_ubq = emit_slice_diagnostics(&default_diagnostics_input(
        &ubq_chain,
        ConstructCompartmentIntent::Cytosolic,
        ChainBiologyClass::default(),
        &pross,
        &serp,
    ));
    assert!(
        diags_ubq.iter().any(|d| {
            d.code.as_str() == "LOW_NET_CHARGE_PH74"
                && d.severity == ConstructDiagnosticSeverity::Info
        }),
        "Hydrophilic high-solubility low-charge chain must emit Info LOW_NET_CHARGE_PH74: {diags_ubq:?}"
    );
    assert!(
        !diags_ubq
            .iter()
            .any(|d| d.code.as_str() == "ISOELECTRIC_CRASH_PH74"),
        "Ubiquitin-like chain must not emit Warning ISOELECTRIC_CRASH_PH74: {diags_ubq:?}"
    );

    // Poorly soluble distant-pI low-charge chain (FLZ1-like, pI=6.56 clears pH 7.40 by > 0.50)
    // is demoted to Info buffer-selection hint (`INV-5`), routed accurately to LOW_NET_CHARGE_PH74.
    let mut flz1_chain = ubq_chain;
    flz1_chain.protein_sol_score = Some(0.42);
    let diags_flz1 = emit_slice_diagnostics(&default_diagnostics_input(
        &flz1_chain,
        ConstructCompartmentIntent::Cytosolic,
        ChainBiologyClass::default(),
        &pross,
        &serp,
    ));
    assert!(
        diags_flz1.iter().any(|d| {
            d.code.as_str() == "LOW_NET_CHARGE_PH74"
                && d.severity == ConstructDiagnosticSeverity::Info
                && d.remediation.is_some()
        }),
        "Poorly soluble distant-pI low-charge chain must emit Info LOW_NET_CHARGE_PH74 with buffer hint: {diags_flz1:?}"
    );
    assert!(
        !diags_flz1
            .iter()
            .any(|d| d.code.as_str() == "ISOELECTRIC_CRASH_PH74")
    );

    // 2. Hemoglobin-like complex emits Info COMPLEX_BUFFER_PH_NARROW_WINDOW
    let hba = parse_res(
        "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR",
    );
    let hbb = parse_res(
        "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH",
    );
    let hb_subunits = [
        ComplexSubunitTitrationInput::from_mature_residues(0, &hba, 0),
        ComplexSubunitTitrationInput::from_mature_residues(1, &hbb, 0),
    ];
    let hb_diag = crate::diagnostics::complex_buffer::build_complex_colysis_ph_diagnostic(
        2,
        &hb_subunits,
        crate::chain_eval::ComplexStoichiometryKind::Heteromer,
    );
    assert_eq!(hb_diag.code.as_str(), "COMPLEX_BUFFER_PH_NARROW_WINDOW");
    assert_eq!(hb_diag.severity, ConstructDiagnosticSeverity::Info);
    assert!(
        hb_diag
            .message
            .contains("working narrow crash-free co-lysis window")
            && hb_diag.message.contains("MES"),
        "Unexpected Hemoglobin narrow window message: {}",
        hb_diag.message
    );

    // 3. Backup ortholog hygiene: exclude tax_id 32630/32644 and enforce +/-15% mature length window
    assert!(is_excluded_ortholog_tax_id(TAX_ID_SYNTHETIC_CONSTRUCT));
    assert!(is_excluded_ortholog_tax_id(TAX_ID_UNIDENTIFIED));
    assert!(!is_excluded_ortholog_tax_id(9606));
    assert!(!is_excluded_ortholog_tax_id(562));

    assert!(is_within_ortholog_mature_length_window(170, 200)); // exactly 85%
    assert!(is_within_ortholog_mature_length_window(230, 200)); // exactly 115%
    assert!(!is_within_ortholog_mature_length_window(169, 200)); // < 85% (short fragment)
    assert!(!is_within_ortholog_mature_length_window(231, 200)); // > 115% (fusion)
}
