//! Evicted unit tests for `chain_eval::domain_cover`, `chain_eval` SP-Cys posterior, and
//! `diagnostics::surface_and_evolution` (Boy Scout eviction from megafiles).

use crate::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, ChainTopologyClass, CladeEvalOutcome,
    DomainCompleteness, DomainScopedFitnessGuards, FitnessAnchoringMode, FitnessUnanchoredGuard,
    MultiDomainFitnessAccumulator, MultiDomainFitnessInput, RescueTrackOutcome,
    ResolvedSignalPeptide, SurfaceCysEval, build_buried_structured_core_centroid_states,
    build_multidomain_fitness_outcome, fused_sp_cys_cleavage_posterior,
    has_high_confidence_core_deletion,
};
use crate::diagnostics::surface_and_evolution::{
    DisulfideCytosolicActionPolicy, EvolutionaryDiagnosticsCtx, OrthologComplexContext,
    chain_warrants_ortholog_rescue, format_homolog_complex_coverage_range_note,
    format_pross_skip_message,
};
use crate::dto::{
    AuditPolicyContext, ConstructColumnViolationDto, ConstructDefectKind, PdbSubunitMappingDto,
    SharedPdbAssemblyDto,
};
use crate::surface_and_rescue::ProssRescueAbstention;
use pvault_core::biophysics::{
    BayesianDecisionTier, ConstructCompartmentIntent, EvidenceTrail, NTermSpVsTm1Posterior,
    ResolvedSignalPeptide as CoreResolvedSp, SignalPeptideHmmPosterior, SignalPeptideProvenance,
};
use pvault_core::epistasis::{ConstructFitnessSummary, MutationalEffectClass};
use pvault_core::types::{CanonicalSpan0, CentroidCol1, ConstructPos1, P3dChainId, Residue};
use pvault_query::reader::{Centroid3dCoreState, ViolationSeverityTier};
use pvault_query::service::discovery::PrecomputedCluster3d;
use std::f32::consts::PI;

fn make_compact_3d_bundle(seq: &[Residue], plddt: Vec<u8>) -> PrecomputedCluster3d {
    let deg = PI / 180.0;
    let n = seq.len();
    let angles = vec![(-57.0 * deg, -47.0 * deg, PI); n];
    let mut atoms = pvault_3d::nerf::synthesize_ideal_backbone(seq, &angles);
    let offsets = [
        [5.2f32, 0.0, 0.0],
        [-5.2, 0.0, 0.0],
        [0.0, 5.2, 0.0],
        [0.0, -5.2, 0.0],
    ];
    for (layer, off) in offsets.iter().enumerate() {
        let start = (layer + 1) * 16;
        if start + 16 > n {
            break;
        }
        for k in 0..16 {
            let ref_at = atoms[k];
            let dst = &mut atoms[start + k];
            let shift = [
                ref_at.ca[0] + off[0] - dst.ca[0],
                ref_at.ca[1] + off[1] - dst.ca[1],
                ref_at.ca[2] + off[2] - dst.ca[2],
            ];
            for pt in [&mut dst.n, &mut dst.ca, &mut dst.c, &mut dst.o, &mut dst.cb] {
                pt[0] += shift[0];
                pt[1] += shift[1];
                pt[2] += shift[2];
            }
        }
    }
    let mut frame0 =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).expect("frame");
    frame0.quality_q = plddt;
    PrecomputedCluster3d {
        rep_residues: seq.to_vec(),
        resolved_3d: pvault_storage::p3d::ResolvedSequenceEnsemble3D {
            source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                chain_id: P3dChainId::new(0).expect("cid"),
            },
            structure_source: Some(pvault_core::types::StructureSource::AlphaFold3),
            license: None,
            chain_residues: seq.to_vec(),
            ensemble: pvault_storage::p3d::StoredEnsemble3D {
                state0: frame0,
                variant_deltas: Vec::new(),
            },
            states_3di: None,
            span: CanonicalSpan0::from_raw(0, u16::try_from(n).unwrap_or(u16::MAX)),
            full_chain_len: u16::try_from(n).ok(),
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: Some(90),
            mean_b_factor: None,
            resolution_angstroms: None,
            primary_accession: Some("AF-CORE-F1".to_owned()),
            secondary_accession: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        atoms0: atoms,
    }
}

#[test]
fn wave3b_buried_core_mask_requires_dssp_hse_plddt_and_strict_bijection() {
    let seq = vec![Residue::A; 80];
    let p3d_high = make_compact_3d_bundle(&seq, vec![90u8; 80]);
    let states_high = build_buried_structured_core_centroid_states(&p3d_high, &seq);
    assert_eq!(states_high.len(), 80);
    let buried_central = states_high[2..14]
        .iter()
        .filter(|&&s| s == Centroid3dCoreState::StructuredBuried)
        .count();
    assert!(
        buried_central >= 4,
        "packed central helix must yield >= 4 buried structured core columns, got {buried_central}"
    );

    let p3d_low = make_compact_3d_bundle(&seq, vec![55u8; 80]);
    let states_low = build_buried_structured_core_centroid_states(&p3d_low, &seq);
    assert!(states_low.iter().all(|&s| s == Centroid3dCoreState::None));

    let deg = PI / 180.0;
    let straight_atoms =
        pvault_3d::nerf::synthesize_ideal_backbone(&seq, &vec![(-57.0 * deg, -47.0 * deg, PI); 80]);
    let mut p3d_surface = make_compact_3d_bundle(&seq, vec![90u8; 80]);
    p3d_surface.atoms0 = straight_atoms;
    let states_surface = build_buried_structured_core_centroid_states(&p3d_surface, &seq);
    assert!(
        !states_surface.contains(&Centroid3dCoreState::StructuredBuried),
        "solvent-exposed helix (HSE-up <= 12) must not be flagged as buried core"
    );
    assert!(
        states_surface.contains(&Centroid3dCoreState::StructuredExposed),
        "reliable solvent-exposed helix should classify as StructuredExposed"
    );

    let mut p3d_mismatch = make_compact_3d_bundle(&seq, vec![90u8; 80]);
    p3d_mismatch.resolved_3d.chain_residues.clear();
    p3d_mismatch
        .rep_residues
        .extend_from_slice(&[Residue::A; 10]);
    assert!(
        build_buried_structured_core_centroid_states(&p3d_mismatch, &seq).is_empty(),
        "active_3d_residues.len() != atoms0.len() must fail closed"
    );
}

#[test]
fn wave3b_ultraconserved_internal_deletion_promotes_effect_class_in_both_modes() {
    let viol = ConstructColumnViolationDto {
        centroid_col_1based: CentroidCol1::new(11).expect("col1"),
        conserved_residue: "V".to_owned(),
        shannon_entropy_bits: 1.1,
        clade_occupancy: 0.95,
        in_cofactor_contact: false,
        defect_kind: ConstructDefectKind::Deleted,
        query_pos_1based: ConstructPos1::new(10),
        actual_residue: None,
        severity_tier: ViolationSeverityTier::UltraconservedError,
        domain_attribution: None,
    };
    assert!(has_high_confidence_core_deletion(
        &[viol],
        FitnessAnchoringMode::ExplicitParent
    ));

    let mut neutral_acc = MultiDomainFitnessAccumulator::default();
    neutral_acc.push(&ConstructFitnessSummary {
        mutated_positions: 0,
        delta_e_indep: 0.0,
        delta_e_epistatic: 0.0,
        delta_e_total: 0.0,
        effect_class: Some(MutationalEffectClass::NearlyNeutral),
        reference_accession: None,
        reference_pct_id: 96.0,
        mpnn_3d_delta_e: None,
        fitness_source: None,
        fitness_scope: None,
        unscored_out_of_domain_positions: Vec::new(),
    });
    let unanchored = build_multidomain_fitness_outcome(MultiDomainFitnessInput {
        any_evaluated: true,
        max_domain_neff: 25.0,
        aligned_pct_id: 96.0,
        mature_len: 100,
        mature_fitness_aligned_cols: 100,
        scored_span: pvault_core::types::ConstructSpan1::from_raw_1based(1, 100),
        unaudited_segments: &[],
        scope_guards: DomainScopedFitnessGuards::default(),
        primary_centroid_acc: Some("P62593".to_owned()),
        acc_fitness: neutral_acc.clone(),
        unanchored_guard: FitnessUnanchoredGuard {
            anchoring: FitnessAnchoringMode::Unanchored,
            has_ultraconserved_error: false,
            has_unanchored_impossible_site: false,
            has_unanchored_ultraconserved_deletion: true,
        },
    });
    assert_eq!(
        unanchored.scored().and_then(|f| f.effect_class),
        Some(MutationalEffectClass::Destabilizing)
    );
    let anchored = build_multidomain_fitness_outcome(MultiDomainFitnessInput {
        any_evaluated: true,
        max_domain_neff: 25.0,
        aligned_pct_id: 96.0,
        mature_len: 100,
        mature_fitness_aligned_cols: 100,
        scored_span: pvault_core::types::ConstructSpan1::from_raw_1based(1, 100),
        unaudited_segments: &[],
        scope_guards: DomainScopedFitnessGuards::default(),
        primary_centroid_acc: Some("P62593".to_owned()),
        acc_fitness: neutral_acc,
        unanchored_guard: FitnessUnanchoredGuard {
            anchoring: FitnessAnchoringMode::ExplicitParent,
            has_ultraconserved_error: false,
            has_unanchored_impossible_site: false,
            has_unanchored_ultraconserved_deletion: true,
        },
    });
    assert_eq!(
        anchored.scored().and_then(|f| f.effect_class),
        Some(MutationalEffectClass::Destabilizing)
    );

    let zero_mature = build_multidomain_fitness_outcome(MultiDomainFitnessInput {
        any_evaluated: true,
        max_domain_neff: 25.0,
        aligned_pct_id: 96.0,
        mature_len: 0,
        mature_fitness_aligned_cols: 0,
        scored_span: None,
        unaudited_segments: &[],
        scope_guards: DomainScopedFitnessGuards::default(),
        primary_centroid_acc: Some("P62593".to_owned()),
        acc_fitness: MultiDomainFitnessAccumulator::default(),
        unanchored_guard: FitnessUnanchoredGuard {
            anchoring: FitnessAnchoringMode::ExplicitParent,
            has_ultraconserved_error: false,
            has_unanchored_impossible_site: false,
            has_unanchored_ultraconserved_deletion: false,
        },
    });
    assert_eq!(
        zero_mature,
        crate::chain_eval::FitnessEvalOutcome::NotApplicable
    );
}

fn mk_hmm(p_sp: f32, cleavage_tail_p_at_24: f32) -> SignalPeptideHmmPosterior {
    let mut cdf = [0.0_f32; 65];
    let pre_24 = (p_sp - cleavage_tail_p_at_24).clamp(0.0, p_sp);
    for slot in &mut cdf[20..=23] {
        *slot = pre_24;
    }
    for slot in &mut cdf[24..] {
        *slot = p_sp;
    }
    SignalPeptideHmmPosterior {
        p_sp,
        p_tm1_anchor: (1.0 - p_sp).max(0.0),
        map_cleavage_pos: Some(20),
        cleavage_cdf_prefix: cdf,
    }
}

fn mk_fused(p_sp: f32) -> NTermSpVsTm1Posterior {
    NTermSpVsTm1Posterior {
        p_sp,
        p_tm1_anchor: (1.0 - p_sp).max(0.0),
        p_cytosolic: 0.0,
        sp_bg_log_odds: 0.0,
        tm1_bg_log_odds: 0.0,
        sp_tier: if p_sp >= 0.50 {
            BayesianDecisionTier::ConfidentPositive
        } else {
            BayesianDecisionTier::ConfidentNegative
        },
        tm1_tier: BayesianDecisionTier::ConfidentNegative,
        map_cleavage_pos: Some(20),
        sp_evidence_terms: EvidenceTrail::new(),
        tm1_evidence_terms: EvidenceTrail::new(),
    }
}

#[test]
fn fused_sp_cys_posterior_blocks_retracted_proline_and_tm1_refuted_leaders() {
    let hmm_high = mk_hmm(0.95, 0.70);
    let fused_high = mk_fused(0.95);
    let pro_blocked = fused_sp_cys_cleavage_posterior(
        24,
        ResolvedSignalPeptide::Absent(SignalPeptideProvenance::Predicted),
        CoreResolvedSp {
            has_signal_peptide: false,
            cleavage_end: 0,
            provenance: SignalPeptideProvenance::Predicted,
        },
        &hmm_high,
        &fused_high,
    );
    assert_eq!(pro_blocked, 0.0);

    let retracted = fused_sp_cys_cleavage_posterior(
        24,
        ResolvedSignalPeptide::Absent(SignalPeptideProvenance::Predicted),
        CoreResolvedSp {
            has_signal_peptide: true,
            cleavage_end: 20,
            provenance: SignalPeptideProvenance::Predicted,
        },
        &hmm_high,
        &fused_high,
    );
    assert_eq!(retracted, 0.0);

    let hmm_tm1 = mk_hmm(0.65, 0.65);
    let fused_tm1 = mk_fused(0.10);
    let tm1_refuted = fused_sp_cys_cleavage_posterior(
        24,
        ResolvedSignalPeptide::Absent(SignalPeptideProvenance::Predicted),
        CoreResolvedSp {
            has_signal_peptide: false,
            cleavage_end: 0,
            provenance: SignalPeptideProvenance::Predicted,
        },
        &hmm_tm1,
        &fused_tm1,
    );
    assert!(tm1_refuted <= 0.11, "expected <= 0.11, got {tm1_refuted}");

    let active = fused_sp_cys_cleavage_posterior(
        24,
        ResolvedSignalPeptide::Active {
            cleavage_pos: ConstructPos1::new(20).expect("pos"),
            provenance: SignalPeptideProvenance::Predicted,
        },
        CoreResolvedSp {
            has_signal_peptide: true,
            cleavage_end: 20,
            provenance: SignalPeptideProvenance::Predicted,
        },
        &hmm_high,
        &fused_high,
    );
    assert!((active - 0.70).abs() < 1e-5, "expected ~0.70, got {active}");
}

#[test]
fn outer_membrane_beta_barrel_pross_abstention_formats_scientific_copy() {
    let outcome = RescueTrackOutcome::Skipped(ProssRescueAbstention::OuterMembraneBetaBarrel);
    let msg = format_pross_skip_message(&outcome, Some("uniref30_2601"), true)
        .expect("OuterMembraneBetaBarrel must emit PROSS skip message");
    assert!(
        msg.contains("outer-membrane") && msg.contains("β-barrel") && msg.contains("lipid-facing"),
        "unexpected OMP PROSS abstention copy: {msg}"
    );
}

#[test]
fn disulfide_in_cytosolic_action_policy_suppresses_secreted_switch_on_omp_tm_and_cytosolic_authority()
 {
    let omp_bio = ChainBiologyClass {
        topology: ChainTopologyClass::OuterMembraneBetaBarrel,
        signal_peptide: ResolvedSignalPeptide::None,
        ig_class: crate::chain_eval::IgBiologyClass::None,
    };
    let soluble_bio = ChainBiologyClass {
        topology: ChainTopologyClass::Globular,
        signal_peptide: ResolvedSignalPeptide::None,
        ig_class: crate::chain_eval::IgBiologyClass::None,
    };
    let mut ompa = crate::diagnostics::test_stub_chain(1, "OmpA", 346);
    assert_eq!(
        DisulfideCytosolicActionPolicy::classify(&ompa, omp_bio),
        DisulfideCytosolicActionPolicy::SuppressActionMembraneOrOmp
    );

    let mut tm_chain = crate::diagnostics::test_stub_chain(2, "SingleTM", 200);
    tm_chain.tm_helices = 1;
    assert_eq!(
        DisulfideCytosolicActionPolicy::classify(&tm_chain, soluble_bio),
        DisulfideCytosolicActionPolicy::SuppressActionMembraneOrOmp
    );

    let mut sod1 = crate::diagnostics::test_stub_chain(3, "SOD1", 154);
    sod1.compartment_hints = vec!["cytoplasm".to_owned()];
    assert_eq!(
        DisulfideCytosolicActionPolicy::classify(&sod1, soluble_bio),
        DisulfideCytosolicActionPolicy::SuppressActionCytosolicAuthority
    );

    ompa.compartment_hints = vec!["secreted".to_owned()];
    assert_eq!(
        DisulfideCytosolicActionPolicy::classify(&ompa, soluble_bio),
        DisulfideCytosolicActionPolicy::SwitchToSecreted
    );
}

#[test]
fn ortholog_rescue_gate_suppresses_healthy_soluble_and_omp_but_triggers_on_defects() {
    let omp_bio = ChainBiologyClass {
        topology: ChainTopologyClass::OuterMembraneBetaBarrel,
        signal_peptide: ResolvedSignalPeptide::None,
        ig_class: crate::chain_eval::IgBiologyClass::None,
    };
    let soluble_bio = ChainBiologyClass {
        topology: ChainTopologyClass::Globular,
        signal_peptide: ResolvedSignalPeptide::None,
        ig_class: crate::chain_eval::IgBiologyClass::None,
    };
    let clade = CladeEvalOutcome::NoCluster;
    let pross = RescueTrackOutcome::NotRequested;
    let serp = RescueTrackOutcome::NotRequested;
    let cys_skipped = SurfaceCysEval::Skipped;
    let make_ctx = |intent, biology| EvolutionaryDiagnosticsCtx {
        vault_name: None,
        policy: AuditPolicyContext::new(
            intent,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        execution_mode: ChainAuditExecutionMode::FullProtein,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology,
        mature_post_sp_gravy: None,
        surface_cys_eval: &cys_skipped,
        clade_outcome: &clade,
        mpnn_3d_fitness_outcome: None,
        domain_completeness: DomainCompleteness::NotApplicable,
        pross_outcome: &pross,
        serp_outcome: &serp,
        has_batch_construct_seqs: false,
        has_dms_span: false,
    };

    let mut healthy_soluble = crate::diagnostics::test_stub_chain(1, "GFP", 238);
    healthy_soluble.cys_count = 2;
    healthy_soluble.gravy = Some(-0.45);
    healthy_soluble.protein_sol_score = Some(0.62);
    let cyto_ctx = make_ctx(ConstructCompartmentIntent::Cytosolic, soluble_bio);
    assert!(!chain_warrants_ortholog_rescue(
        &healthy_soluble,
        &cyto_ctx,
        &[]
    ));

    let mut healthy_omp = crate::diagnostics::test_stub_chain(2, "OmpF", 362);
    healthy_omp.gravy = Some(-0.20);
    healthy_omp.surface_audit = Some(crate::dto::ChainSurfaceAuditDto {
        max_sap_8a: 1.80,
        ..crate::dto::ChainSurfaceAuditDto::default()
    });
    let omp_ctx = make_ctx(ConstructCompartmentIntent::Membrane, omp_bio);
    assert!(!chain_warrants_ortholog_rescue(&healthy_omp, &omp_ctx, &[]));

    let mut insoluble = healthy_soluble;
    insoluble.protein_sol_score = Some(0.30);
    assert!(chain_warrants_ortholog_rescue(&insoluble, &cyto_ctx, &[]));
}

#[test]
fn homolog_complex_coverage_range_formats_min_max_when_chains_differ() {
    let asm = SharedPdbAssemblyDto {
        pdb_id: "1FIN".to_owned(),
        subunit_mappings: vec![
            PdbSubunitMappingDto {
                query_chain_id: 1,
                pdb_chain: "A".to_owned(),
                template_accession: "1FIN_A".to_owned(),
                pct_id_1d: 99,
                cov_query: 100,
                tm_score: 0.98,
            },
            PdbSubunitMappingDto {
                query_chain_id: 2,
                pdb_chain: "B".to_owned(),
                template_accession: "1FIN_B".to_owned(),
                pct_id_1d: 99,
                cov_query: 60,
                tm_score: 0.96,
            },
        ],
        max_pct_id_1d: 99,
        max_cov_query: 100,
        max_tm_score: 0.98,
    };
    let note = "Homologous experimental PDB complex 1FIN spans 2/2 chains (99% max id, 100% query coverage).";
    let formatted = format_homolog_complex_coverage_range_note(note, Some(&asm));
    assert!(
        formatted.contains("60..100% query coverage"),
        "Expected min..max coverage range, got: {formatted}"
    );
}
