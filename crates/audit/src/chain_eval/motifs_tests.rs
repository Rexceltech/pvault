use super::*;
use crate::tests::fixtures::make_surface_audit;

#[test]
fn test_oxidizing_compartment_guard_on_speculative_geometry3d_metal() {
    // Disulfide-rich secreted ectodomain (SP + 5 disulfides) with speculative 2-Cys Geometry3d
    // call must NOT announce "Zn2+ / structural metal" without PdbHolo or conserved C4 shell.
    let mut cofactors = Vec::new();
    let sa_spec = make_surface_audit(5, 2);
    merge_extra_cofactors(
        &mut cofactors,
        Vec::new(),
        &ExtraCofactorMergeCtx {
            surface_audit: Some(&sa_spec),
            has_signal_peptide: true,
            clade_neff: Some(5.0),
            has_full_cov_resolved_exp_pdb: false,
        },
    );
    assert!(
        cofactors.is_empty(),
        "Speculative Geometry3d metal on disulfide-rich secreted ectodomain must be suppressed"
    );

    // Conserved 4-Cys tetrahedral shell (Neff >= 20) IS preserved even with signal peptide.
    let sa_c4 = make_surface_audit(4, 4);
    merge_extra_cofactors(
        &mut cofactors,
        Vec::new(),
        &ExtraCofactorMergeCtx {
            surface_audit: Some(&sa_c4),
            has_signal_peptide: true,
            clade_neff: Some(35.0),
            has_full_cov_resolved_exp_pdb: false,
        },
    );
    assert_eq!(cofactors.len(), 1);
    assert_eq!(cofactors[0].provenance, CofactorProvenance::Geometry3d);

    // Cytosolic protein (no signal peptide) with 2-Cys C2H2 zinc finger IS preserved.
    let mut cyto_cofactors = Vec::new();
    merge_extra_cofactors(
        &mut cyto_cofactors,
        Vec::new(),
        &ExtraCofactorMergeCtx {
            surface_audit: Some(&sa_spec),
            has_signal_peptide: false,
            clade_neff: Some(5.0),
            has_full_cov_resolved_exp_pdb: false,
        },
    );
    assert_eq!(cyto_cofactors.len(), 1);
    assert_eq!(cyto_cofactors[0].provenance, CofactorProvenance::Geometry3d);
}

#[test]
fn test_cmm3_single_cys_hx3h_spillover_rejected_and_two_cys_preserved() {
    let mut cofactors_1 = Vec::new();
    let sa_1 = make_surface_audit(0, 1);
    merge_extra_cofactors(
        &mut cofactors_1,
        Vec::new(),
        &ExtraCofactorMergeCtx {
            surface_audit: Some(&sa_1),
            has_signal_peptide: false,
            clade_neff: Some(50.0),
            has_full_cov_resolved_exp_pdb: false,
        },
    );
    assert!(
        cofactors_1.is_empty(),
        "metal_coordinated_cysteines_count == 1 (HxxxH spillover) must NOT emit Zn2+ / structural metal"
    );

    let mut cofactors_2 = Vec::new();
    let sa_2 = make_surface_audit(0, 2);
    merge_extra_cofactors(
        &mut cofactors_2,
        Vec::new(),
        &ExtraCofactorMergeCtx {
            surface_audit: Some(&sa_2),
            has_signal_peptide: false,
            clade_neff: Some(50.0),
            has_full_cov_resolved_exp_pdb: false,
        },
    );
    assert_eq!(cofactors_2.len(), 1);
    assert_eq!(cofactors_2[0].provenance, CofactorProvenance::Geometry3d);
}

#[test]
fn test_apo_oxidizing_1_span_level_cytosolic_sidedness_guard() {
    use pvault_core::prosite::MotifCatalogSource;
    use pvault_query::prosite::{MatchedCatalogMotifDto, MotifCategory};

    static TYPE1_TM: [TopologySpanDto; 1] = [TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: match ConstructSpan1::from_raw_1based(50, 70) {
            Some(s) => s,
            None => unreachable!(),
        },
        peak_score: 2.5,
        heptad_stutters: None,
        oligomer_state: None,
        provenance: None,
    }];

    let seq: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .cycle()
        .take(120)
        .map(|&b| Residue::from_ascii(b).expect("valid aa"))
        .collect();
    let poly = PolypeptideSlice::full_length(&seq);
    let mk_motif = |id: &str, name: &str, s: u16, e: u16| MatchedCatalogMotifDto {
        id: id.to_owned(),
        secondary_id: None,
        handle: format!("@{id}"),
        name: name.to_owned(),
        pattern: String::new(),
        category: MotifCategory::CofactorMetal,
        category_label: "Cofactor/Metal".to_owned(),
        source: MotifCatalogSource::Curated,
        description: String::new(),
        is_3di: false,
        high_frequency: false,
        spans: vec![ConstructSpan1::from_raw_1based(s, e).expect("span")],
    };
    let mk_ctx = |topo_spans: &'static [TopologySpanDto]| ContextualMotifContext {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Cytosolic,
        has_signal_peptide: true,
        tm_helices: u8::try_from(topo_spans.len()).unwrap_or(0),
        raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        topology_spans: topo_spans,
        ..ContextualMotifContext::default()
    };

    // 1. Pure secreted SP+ protein (0 TMs): uncorroborated Motif1d suppressed
    let gata_ecto = mk_motif("gata_zinc_finger", "GATA / FCS-Like C4 Zinc Finger", 30, 55);
    assert!(
        partition_chain_motifs(&[gata_ecto], &mk_ctx(&[]))
            .cofactors
            .is_empty()
    );

    // 2. Type-I TM (SP + TM 50..=70, N-term outside): ecto, straddle, intramembrane suppressed;
    //    strictly cytosolic RING (80..=110) preserved.
    let type1_ctx = mk_ctx(&TYPE1_TM);
    for (s, e, desc) in [
        (20, 40, "ectodomain"),
        (60, 85, "TM-straddling"),
        (52, 68, "intramembrane"),
    ] {
        let m = mk_motif("ring_finger_c3hc4", "RING Finger C3HC4 Zinc Finger", s, e);
        assert!(
            partition_chain_motifs(&[m], &type1_ctx)
                .cofactors
                .is_empty(),
            "{desc} Motif1d must be suppressed"
        );
    }
    let ring_cyto = mk_motif(
        "ring_finger_c3hc4",
        "RING Finger C3HC4 Zinc Finger",
        80,
        110,
    );
    let preserved = partition_chain_motifs(&[ring_cyto], &type1_ctx);
    assert_eq!(preserved.cofactors.len(), 1);
}

#[test]
fn bayesian_nglyc_respects_loop_sidedness_posteriors_and_disjoint_3d_cofactor_merge() {
    use pvault_core::biophysics::{BayesianDecisionTier, EvidenceTrail, LoopSidednessPosterior};

    // 150-aa single-pass membrane protein with two N-X-T sequons:
    // aa 20..22 (loop 0, N-side) and aa 100..102 (loop 1, C-side) across TM 50..70.
    let mut seq = vec![Residue::A; 150];
    seq[19] = Residue::N;
    seq[20] = Residue::G;
    seq[21] = Residue::T;
    seq[99] = Residue::N;
    seq[100] = Residue::G;
    seq[101] = Residue::T;
    let tm = [TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: ConstructSpan1::from_raw_1based(50, 70).expect("valid tm"),
        peak_score: 2.0,
        provenance: None,
        oligomer_state: None,
        heptad_stutters: None,
    }];
    // Loop 0: AmbiguousAbstain (p=0.50); Loop 1: ConfidentNegative (p=0.05, cytosolic)
    let loop_posts = [
        LoopSidednessPosterior {
            p_lumenal: 0.50,
            log_odds: 0.0,
            tier: BayesianDecisionTier::AmbiguousAbstain,
            evidence_terms: EvidenceTrail::new(),
        },
        LoopSidednessPosterior {
            p_lumenal: 0.05,
            log_odds: -2.94,
            tier: BayesianDecisionTier::ConfidentNegative,
            evidence_terms: EvidenceTrail::new(),
        },
    ];
    let ctx = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&seq),
        intent: ConstructCompartmentIntent::Membrane,
        tm_helices: 1,
        raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        topology_spans: &tm,
        loop_sidedness_posteriors: &loop_posts,
        ..ContextualMotifContext::default()
    };
    let part = partition_chain_motifs(&[], &ctx);
    // Loop 1 cytosolic site excluded; Loop 0 uncertain site retained with AmbiguousAbstain
    assert_eq!(part.nglyc_sites.len(), 1);
    assert_eq!(part.nglyc_sites[0].span.start_1based(), 20);
    assert_eq!(
        part.nglyc_sites[0].loop_sidedness_tier,
        BayesianDecisionTier::AmbiguousAbstain
    );
}

#[test]
fn class1_oxidoreductase_cxxxxc_hexapeptide_and_ig_constant_tail_predicates() {
    let gsr: Vec<Residue> = b"GGTCVNVGCVPK"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    // Order-invariant match at 1-based positions 4..=9 (`CVNVGC`).
    assert!(matches_class1_oxidoreductase_cxxxxc_hexapeptide(&gsr, 4, 9));
    assert!(matches_class1_oxidoreductase_cxxxxc_hexapeptide(&gsr, 9, 4));
    // Wrong spacing, zero/OOB index, and non-matching hexapeptide must return false.
    assert!(!matches_class1_oxidoreductase_cxxxxc_hexapeptide(
        &gsr, 4, 8
    ));
    assert!(!matches_class1_oxidoreductase_cxxxxc_hexapeptide(
        &gsr, 0, 5
    ));
    assert!(!matches_class1_oxidoreductase_cxxxxc_hexapeptide(
        &gsr, 8, 13
    ));
    let non_match: Vec<Residue> = b"GGTCANAGCVPK"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    assert!(!matches_class1_oxidoreductase_cxxxxc_hexapeptide(
        &non_match, 4, 9
    ));

    let sp = ConstructSpan1::from_raw_1based(110, 206).expect("valid span");
    let pos = |p: u16| pvault_core::types::ConstructPos1::new(p).expect("pos");
    assert!(!is_in_ig_constant_or_tail(&[sp], pos(109)));
    assert!(is_in_ig_constant_or_tail(&[sp], pos(110)));
    assert!(is_in_ig_constant_or_tail(&[sp], pos(206)));
    assert!(is_in_ig_constant_or_tail(&[sp], pos(214)));
    assert!(!is_in_ig_constant_or_tail(&[sp], pos(215)));
}
