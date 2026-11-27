//! Wave S3b regression suite (`RM-133`): PROSS depth/WT-rebasing, cofactor stereochemistry
//! honesty (`PdbHolo` vs `Geometry3d`), compartment/topology (`CompartmentHintClass`, Type-I
//! Cytosolic non-leakage, Kutay 1993 Type-IV tail-anchored `N_in`, Nilsson 1993 asymmetric
//! `14/12 aa` N-glyc clearance), DOMAK `> 60 aa` coil connectors, and multimer 0-disulfide
//! abstention.

use super::fixtures::{build_synthetic_precomputed_3d, cpos, cspan, place_atom_with_cb};
use crate::chain_eval::{
    ComplexStoichiometryKind, InterchainDisulfideCoverage, ProssDeepCladeEvidence,
    SolubleCropAbstentionReason, SurfaceCysEval,
};
use crate::domak_3d::{Domak3dInput, segment_domains_domak_3d};
use crate::dto::{ChainSurfaceAuditDto, CofactorAnnotationDto, CofactorProvenance};
use crate::linkers_orthologs::CompartmentHintClass;
use crate::projection::{AtomEvolutionaryPriorInput, build_atom_evolutionary_priors_with_input};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, MembraneNTermTopology, ProtectedCoreAnchor, SignalPeptideOverride,
    TopologySpanDto, TopologySpanKind, compute_soluble_core_crop_with_anchors_sp_and_intent,
    is_within_tm_clearance_1based, predict_membrane_n_term_topology,
};
use pvault_core::types::{CentroidCol0, ClusterId, CofactorClass, PolypeptideSlice, Residue};
use pvault_query::reader::{CladeConservationProfile, ColumnConservationStats, FoldabilityTier};

fn parse_aa(seq: &str) -> Vec<Residue> {
    seq.bytes().filter_map(Residue::from_ascii).collect()
}

#[test]
fn s3b_pross_depth_threshold_and_wt_rebasing_with_serp_msa_preservation() {
    // Hydrophobic surface patch: centroid_aa = Ala (50%), query wt_residue = Leu (5%), Glu = 45%.
    // Rebased against query WT (`dms_delta_e[E] - dms_delta_e[L] > 0`), L->E MUST be accepted
    // at Neff = 25.0 >= 20.0, whereas at Neff = 15.0 < 20.0 PROSS abstains cleanly while SERp
    // retains `has_msa_coverage == true`.
    let seq = parse_aa("LVWFILVWFILVWFILVWFILVWFILVWFI");
    let atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test len = 30")]
            let x = (i as f32) * 18.0;
            place_atom_with_cb([x, 0.0, 0.0])
        })
        .collect();
    let p3d = build_synthetic_precomputed_3d(&seq, atoms, None);
    let (_, mut hoisted) = crate::surface_and_rescue::build_single_sequence_clade_and_hoisted(&seq);
    hoisted.sampled_rows = 40;
    let cid = ClusterId::new(1).expect("cid");

    let build_clade = |neff: f32| CladeConservationProfile {
        cluster_id: cid,
        matched_seq_count: 40,
        total_cluster_seqs: 40,
        neff,
        neff_per_sqrt_len: 2.0,
        foldability_tier: FoldabilityTier::InsufficientShallow,
        centroid_residues: vec![Residue::A; seq.len()],
        columns: (0..seq.len())
            .map(|idx| {
                let mut counts = [0u32; Residue::COUNT];
                counts[Residue::A.as_usize()] = 20;
                counts[Residue::E.as_usize()] = 18;
                counts[seq[idx].as_usize()] += 2;
                ColumnConservationStats::from_counts(
                    CentroidCol0::try_from_usize(idx).expect("col"),
                    &counts,
                    40,
                    Residue::A,
                )
            })
            .collect(),
    };

    let shallow_clade = build_clade(15.0);
    assert!(ProssDeepCladeEvidence::try_new(15.0, 40).is_none());
    let shallow_priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &seq,
        construct_residues: &seq,
        residue_map: None,
        clade_profile: &shallow_clade,
        hoisted: &hoisted,
        resolved_3d: &p3d.resolved_3d,
        projection: None,
        quaternary_interface_mask: None,
        cofactor_pocket_mask: None,
        construct_topology_exclude_mask: None,
        atom_topology_exclude_mask: None,
        metal_coordinated_construct_positions: None,
    });
    assert!(
        shallow_priors.iter().all(|p| p.has_msa_coverage),
        "SERp must retain has_msa_coverage on [5.0, 20.0)"
    );
    assert!(
        shallow_priors
            .iter()
            .all(|p| p.aa_log2_odds.iter().all(|&v| !v.is_finite())),
        "PROSS aa_log2_odds must abstain cleanly when Neff = 15.0 < 20.0"
    );

    let deep_clade = build_clade(25.0);
    assert!(ProssDeepCladeEvidence::try_new(25.0, 40).is_some());
    let deep_priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &seq,
        construct_residues: &seq,
        residue_map: None,
        clade_profile: &deep_clade,
        hoisted: &hoisted,
        resolved_3d: &p3d.resolved_3d,
        projection: None,
        quaternary_interface_mask: None,
        cofactor_pocket_mask: None,
        construct_topology_exclude_mask: None,
        atom_topology_exclude_mask: None,
        metal_coordinated_construct_positions: None,
    });
    let wt0 = seq[0].as_usize();
    assert!(
        deep_priors[0].aa_log2_odds[wt0].abs() < 1e-4,
        "Self-substitution rebased log-odds must be ~0.0, got {}",
        deep_priors[0].aa_log2_odds[wt0]
    );
    assert!(
        deep_priors[0].aa_log2_odds[Residue::E.as_usize()] > 1.0,
        "Stabilizing E vs rare WT Leu must have strongly positive rebased log-odds, got {}",
        deep_priors[0].aa_log2_odds[Residue::E.as_usize()]
    );
    assert!(
        deep_priors[0].aa_log2_odds[Residue::W.as_usize()] < -0.5,
        "Unobserved/deleterious Trp vs WT must have negative rebased log-odds"
    );
}

#[test]
fn s3b_cofactor_verified_3d_contract_and_compartment_hint_classification() {
    assert!(CofactorProvenance::PdbHolo.is_verified_3d());
    assert!(!CofactorProvenance::Geometry3d.is_verified_3d());
    assert!(!CofactorProvenance::Motif1d.is_verified_3d());

    assert_eq!(
        CompartmentHintClass::classify(&["intracellular".to_owned()]),
        CompartmentHintClass::PureCytoplasmic
    );
    assert_eq!(
        CompartmentHintClass::classify(&["Cytoplasm".to_owned(), "Nucleus".to_owned()]),
        CompartmentHintClass::PureCytoplasmic
    );
    assert_eq!(
        CompartmentHintClass::classify(&["intracellular".to_owned(), "membrane".to_owned()]),
        CompartmentHintClass::MixedOrUnknown
    );
    assert_eq!(
        CompartmentHintClass::classify(&["Mitochondrion".to_owned()]),
        CompartmentHintClass::PureIntracellularOrganelle
    );
    assert_eq!(
        CompartmentHintClass::classify(&["Secreted".to_owned()]),
        CompartmentHintClass::PureExtracellular
    );
}

#[test]
fn s3b_type1_cytosolic_non_leakage_and_type4_tail_anchored_topology() {
    // 1. Type-I (SP + 1 TM) with short 12-aa cytosolic tail: Cytosolic intent MUST NOT leak ectodomain.
    let mut seq = Vec::new();
    seq.extend(parse_aa("MKTLLLLLLVVVVLLALA")); // 18-aa SP
    for _ in 0..8 {
        seq.extend(parse_aa("DKSEVQTGPNALRHIY")); // 128-aa hydrophilic globular ectodomain
    }
    seq.extend(parse_aa("LILILVLILVLILVLILVLILV")); // 22-aa TM helix
    seq.extend(parse_aa("KKRRSSDDGGAA")); // 12-aa short cytosolic tail
    let sp_ov = SignalPeptideOverride::curated_with_end(true, 18);
    let crop_cyto = compute_soluble_core_crop_with_anchors_sp_and_intent(
        PolypeptideSlice::full_length(&seq),
        &[],
        sp_ov,
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(
        !crop_cyto.crop_applied,
        "Type-I Cytosolic with short 12-aa tail must abstain instead of leaking ectodomain: {crop_cyto:?}"
    );
    let crop_sec = compute_soluble_core_crop_with_anchors_sp_and_intent(
        PolypeptideSlice::full_length(&seq),
        &[],
        sp_ov,
        ConstructCompartmentIntent::Secreted,
    );
    assert!(
        crop_sec.crop_applied
            && crop_sec
                .recommended_span
                .is_some_and(|s| s.end_1based() <= 152),
        "Type-I Secreted must still isolate the pre-TM1 ectodomain: {crop_sec:?}"
    );

    let anchor = ProtectedCoreAnchor::folded_3d_core(170, 240, 260);
    assert_eq!(anchor.core_start_pos(), 170);
    assert_eq!(anchor.core_end_pos(), 240);

    // 2. Kutay et al. (1993) Type-IV tail-anchored protein (0 SP, 1 TM terminating <= 30 aa from C-term,
    //    >= 30 aa N-flank) -> N_in (`CytosolicInside`) even with equal K+R counts!
    let mut ta_seq = vec![Residue::A; 120];
    for r in &mut ta_seq[85..107] {
        *r = Residue::L;
    }
    let ta_tm = [TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: cspan(86, 107),
        peak_score: 2.5,
        heptad_stutters: None,
        oligomer_state: None,
        provenance: None,
    }];
    assert_eq!(
        predict_membrane_n_term_topology(&ta_seq, &ta_tm, false),
        MembraneNTermTopology::CytosolicInside,
        "Type-IV tail-anchored (13-aa C-tail <= 30 aa, 85-aa N-flank >= 30 aa) must classify N_in"
    );

    // 3. Asymmetric Nilsson & von Heijne (1993) + Popov (1997): >= 14 aa N-flank, >= 12 aa C-flank.
    let tm100 = [TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: cspan(100, 120),
        peak_score: 2.5,
        heptad_stutters: None,
        oligomer_state: None,
        provenance: None,
    }];
    assert!(is_within_tm_clearance_1based(87, &tm100)); // 13 aa upstream -> blocked
    assert!(!is_within_tm_clearance_1based(86, &tm100)); // 14 aa upstream -> cleared
    assert!(is_within_tm_clearance_1based(131, &tm100)); // 11 aa downstream -> blocked
    assert!(!is_within_tm_clearance_1based(132, &tm100)); // 12 aa downstream -> cleared
}

#[test]
fn s3b_domak_long_coil_connector_and_multimer_0_disulfide_abstention() {
    // 1. DOMAK > 60 aa non-core coil connector flanked by two verified >= 50 aa folded globules:
    //    60-aa globule A (0..60), 75-aa extended coil connector (60..135), 60-aa globule B (135..195).
    let mut atoms = Vec::with_capacity(195);
    for i in 0..60usize {
        #[expect(clippy::cast_precision_loss, reason = "i < 60")]
        let fi = i as f32;
        let x = (fi % 6.0) * 3.8;
        let y = ((fi / 6.0).floor() % 5.0) * 3.8;
        let z = (fi / 30.0).floor() * 3.8;
        atoms.push(place_atom_with_cb([x, y, z]));
    }
    for i in 0..75usize {
        #[expect(clippy::cast_precision_loss, reason = "i < 75")]
        let x = 25.0 + (i as f32) * 3.8;
        atoms.push(place_atom_with_cb([x, 0.0, 0.0]));
    }
    for i in 0..60usize {
        #[expect(clippy::cast_precision_loss, reason = "i < 60")]
        let fi = i as f32;
        let x = 320.0 + (fi % 6.0) * 3.8;
        let y = ((fi / 6.0).floor() % 5.0) * 3.8;
        let z = (fi / 30.0).floor() * 3.8;
        atoms.push(place_atom_with_cb([x, y, z]));
    }
    let atom_to_construct: Vec<Option<pvault_core::types::ConstructPos0>> = (0..atoms.len())
        .map(pvault_core::types::ConstructPos0::try_from_usize)
        .collect();
    let doms = segment_domains_domak_3d(&Domak3dInput {
        atoms: &atoms,
        residues: None,
        quality: pvault_3d::PerResidue3dQuality::Unannotated,
        gap_runs: &[],
        atom_to_construct: &atom_to_construct,
        construct_len: atoms.len(),
        construct_residues: None,
    });
    assert_eq!(
        doms.len(),
        2,
        "DOMAK must split two 60-aa folded globules separated by a 75-aa (> 60 aa) coil connector: {doms:?}"
    );
    assert!(
        doms[0][0] <= 5 && doms[0][1] < doms[1][0] && doms[1][1] >= 190,
        "Expected two disjoint flanking domains covering both globules, got {doms:?}"
    );

    // 2. Multimer 0-disulfide abstention: Cys-bearing multimer without shared 3D co-complex
    //    records MultimerNoCoComplexTemplate so diagnostics emit SKIPPED instead of 0-disulfide PASS.
    let zero_ss_surf = ChainSurfaceAuditDto::default();
    let cov_unverified =
        InterchainDisulfideCoverage::resolve(ComplexStoichiometryKind::Heteromer, 4, false);
    assert_eq!(
        cov_unverified,
        InterchainDisulfideCoverage::MultimerNoCoComplexTemplate
    );
    let eval_unverified = SurfaceCysEval::from_surface_audit_with_coverage(
        Some(&zero_ss_surf),
        ConstructCompartmentIntent::Cytosolic,
        &[],
        cov_unverified,
    );
    assert!(
        matches!(
            eval_unverified,
            SurfaceCysEval::Audited {
                interchain_disulfide_coverage:
                    InterchainDisulfideCoverage::MultimerNoCoComplexTemplate,
                ..
            }
        ),
        "Cys-bearing multimer lacking shared 3D co-complex must record MultimerNoCoComplexTemplate: {eval_unverified:?}"
    );
    let cov_zero_cys =
        InterchainDisulfideCoverage::resolve(ComplexStoichiometryKind::Heteromer, 0, false);
    assert_eq!(
        cov_zero_cys,
        InterchainDisulfideCoverage::MonomerNotApplicable
    );
    let cov_verified =
        InterchainDisulfideCoverage::resolve(ComplexStoichiometryKind::Heteromer, 4, true);
    assert_eq!(
        cov_verified,
        InterchainDisulfideCoverage::CoComplexEvaluated
    );

    let msg = SolubleCropAbstentionReason::NoFoldedCytosolicCore.as_message();
    assert!(msg.contains("Type I"));
    let _cof = CofactorAnnotationDto {
        label: "Heme (HEM)".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::PdbHolo,
        verified_3d: true,

        chain_ids: Vec::new(),
        binding_span: None,
        bayesian_posterior: None,
    };
    assert_eq!(cpos(1).get(), 1);
}
