use super::*;
use crate::tests::fixtures::{make_synthetic_p3d_with_quality as make_synthetic_p3d, parse_res};

#[test]
fn raykhel_kdelr_signals_fire_strictly_under_eukaryotic_secreted_intent_at_exact_c_terminus() {
    let base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ";
    let validated = [
        ("KDEL", ErRetentionSignalKind::Kdel),
        ("HDEL", ErRetentionSignalKind::Hdel),
        ("RDEL", ErRetentionSignalKind::Rdel),
        ("KEEL", ErRetentionSignalKind::Keel),
        ("QDEL", ErRetentionSignalKind::Qdel),
        ("ADEL", ErRetentionSignalKind::Adel),
        ("SDEL", ErRetentionSignalKind::Sdel),
    ];
    let with_kdel = parse_res(&format!("{base}KDEL"));
    let non_terminal = parse_res(&format!("{base}KDELG"));
    let plain = parse_res(base);

    for host in [
        EffectiveExpressionHost::Mammalian,
        EffectiveExpressionHost::Insect,
        EffectiveExpressionHost::Yeast,
        EffectiveExpressionHost::Unspecified,
    ] {
        for (tetrapeptide, expected_kind) in validated {
            let seq = parse_res(&format!("{base}{tetrapeptide}"));
            let hit = detect_c_terminal_er_retention_motif(
                &seq,
                0,
                ConstructCompartmentIntent::Secreted,
                host,
            )
            .unwrap_or_else(|| {
                panic!("{tetrapeptide} under eukaryotic Secreted ({host:?}) must trigger")
            });
            assert_eq!(hit.kind, expected_kind);
            assert_eq!(hit.label(), tetrapeptide);
            assert_eq!(
                (hit.motif_span.start_1based(), hit.motif_span.end_1based()),
                (34, 37)
            );
        }
    }

    // Reject unvalidated PS00014 tails (SNEL, AQEL) and non-KDELR KDEA even under Mammalian Secreted.
    for rejected in ["SNEL", "AQEL", "KDEA"] {
        let seq = parse_res(&format!("{base}{rejected}"));
        assert_eq!(
            detect_c_terminal_er_retention_motif(
                &seq,
                0,
                ConstructCompartmentIntent::Secreted,
                EffectiveExpressionHost::Mammalian,
            ),
            None,
            "{rejected} must NOT trigger Raykhel (2007) KDELR warning"
        );
    }

    // Never fires under E. coli, Cytosolic, Membrane, non-terminal KDELG, or absent motif.
    assert_eq!(
        detect_c_terminal_er_retention_motif(
            &with_kdel,
            0,
            ConstructCompartmentIntent::Secreted,
            EffectiveExpressionHost::EColi,
        ),
        None
    );
    assert_eq!(
        detect_c_terminal_er_retention_motif(
            &with_kdel,
            0,
            ConstructCompartmentIntent::Cytosolic,
            EffectiveExpressionHost::Mammalian,
        ),
        None
    );
    assert_eq!(
        detect_c_terminal_er_retention_motif(
            &with_kdel,
            0,
            ConstructCompartmentIntent::Membrane,
            EffectiveExpressionHost::Mammalian,
        ),
        None
    );
    assert_eq!(
        detect_c_terminal_er_retention_motif(
            &non_terminal,
            0,
            ConstructCompartmentIntent::Secreted,
            EffectiveExpressionHost::Mammalian,
        ),
        None
    );
    assert_eq!(
        detect_c_terminal_er_retention_motif(
            &plain,
            0,
            ConstructCompartmentIntent::Secreted,
            EffectiveExpressionHost::Mammalian,
        ),
        None
    );
}

#[test]
fn polymer_gap_run_atom_idx_boundary_semantics_are_exact() {
    let gaps = vec![
        pvault_3d::PolymerGapRun {
            atom_idx: 5,
            missing_residues: 4,
        },
        pvault_3d::PolymerGapRun {
            atom_idx: 50,
            missing_residues: 6,
        },
        pvault_3d::PolymerGapRun {
            atom_idx: 51,
            missing_residues: 7,
        },
    ];
    let (pre, post) = compute_pre_post_internal_template_gaps(&gaps, 60, 5, 50);
    assert_eq!(pre, 4);
    assert_eq!(post, 7);
}

#[test]
fn cropped_span_projection_resolves_excised_overhang_and_kdel() {
    let seq = parse_res("MLSRAVCGTSRQLAPVLGYLGSRQKHSLPDLPYDYGALEPHINAQIMQLHHSKHHKDEL");
    let audit = OrganelleTargetingAudit {
        pdb_n_overhang: ExperimentalNTermOverhangOutcome::Detected {
            overhang_span: ConstructSpan1::from_raw_1based(1, 24).expect("span"),
            mature_boundary_1based: ConstructPos1::new(25).expect("pos"),
            template_pct_id: 98,
            template_accession: "1LUV_A".to_owned(),
            has_organelle_hint: true,
        },
        er_retention: Some(ErRetentionMotifHit {
            motif_span: ConstructSpan1::from_raw_1based(56, 59).expect("kdel"),
            kind: ErRetentionSignalKind::Kdel,
        }),
    };
    // Cropping both N-overhang and C-terminal KDEL resolves both.
    let cropped_both = audit.for_cropped_span(
        &seq,
        ConstructSpan1::from_raw_1based(25, 55).expect("core"),
        ConstructCompartmentIntent::Secreted,
        EffectiveExpressionHost::Mammalian,
    );
    assert_eq!(
        cropped_both.pdb_n_overhang,
        ExperimentalNTermOverhangOutcome::NoneDetected
    );
    assert_eq!(cropped_both.er_retention, None);

    // Retaining N-overhang and KDEL preserves both.
    let retained = audit.for_cropped_span(
        &seq,
        ConstructSpan1::from_raw_1based(1, 59).expect("full"),
        ConstructCompartmentIntent::Secreted,
        EffectiveExpressionHost::Mammalian,
    );
    assert!(matches!(
        retained.pdb_n_overhang,
        ExperimentalNTermOverhangOutcome::Detected { .. }
    ));
    assert!(retained.er_retention.is_some());
}

#[test]
fn multi_domain_tie_breaking_is_permutation_invariant() {
    let a = ExpDomainBoundarySummary {
        min_q0: 24,
        pct_id_1d: 95,
        aligned_pairs: 120,
        net_n_end0: 24,
        template_accession: "1AAA_A".to_owned(),
    };
    let b = ExpDomainBoundarySummary {
        template_accession: "1BBB_A".to_owned(),
        ..a.clone()
    };
    assert_eq!(
        select_n_most_boundary(&[a.clone(), b.clone()]).map(|s| s.template_accession.as_str()),
        Some("1AAA_A")
    );
    assert_eq!(
        select_n_most_boundary(&[b, a]).map(|s| s.template_accession.as_str()),
        Some("1AAA_A")
    );
}

fn make_synthetic_afdb_track(res: &[Residue], quality_q: Vec<u8>) -> AfdbDisorderTrack {
    let p3d = make_synthetic_p3d(res, StructureSource::AfdbSwissProt, "AF-TEST-F1", quality_q);
    let proj = AtomConstructProjection::build(&p3d, res);
    AfdbDisorderTrack {
        p3d: std::sync::Arc::new(p3d),
        projection: proj,
    }
}

fn make_test_eval_input<'a>(
    expressed_residues: &'a [Residue],
    cleavage_profile: &'a CleavageMatureProfileDto,
    frame: CargoToExpressedFrame,
    structural_model: &'a ChainStructuralModel,
    afdb_disorder_track: Option<&'a AfdbDisorderTrack>,
    secondary_experimental_ref: Option<&'a SecondaryExperimentalRef>,
) -> OrganelleEvalInput<'a> {
    OrganelleEvalInput {
        chain_kind: super::super::EvaluatedChainKind::FullProtein,
        expressed_residues,
        intent: ConstructCompartmentIntent::Cytosolic,
        effective_host: EffectiveExpressionHost::EColi,
        biology: ChainBiologyClass {
            topology: ChainTopologyClass::Globular,
            signal_peptide: super::super::biology::ResolvedSignalPeptide::Absent,
            ig_class: super::super::biology::IgBiologyClass::None,
            compartment_flags: CompartmentHintFlags::NONE,
            complexity: super::super::biology::SequenceComplexityClass::Normal,
            authoritative_kingdom: TaxonomicKingdom::Unknown,
            taxonomic_kingdom: TaxonomicKingdom::Unknown,
        },
        cleavage_profile,
        builtin_fusion: None,
        frame,
        structural_model,
        spine_projection: None,
        afdb_disorder_track,
        secondary_experimental_ref,
        domains: &[],
        taxonomic_kingdom: TaxonomicKingdom::Metazoa,
    }
}

#[test]
fn afdb_unannotated_plddt_sentinel_does_not_veto_overhang_while_high_plddt_does() {
    let seq_str =
        "MLSRAVCGTSRQLAPVLGYLGSRQKHSLPDLPYDYGALEPHINAQIMQLHHSKHHAAYVNNLNVTEEKYQEALAKGDVTAQIALQPALK";
    let res = parse_res(seq_str);
    let n = res.len();
    let frame = CargoToExpressedFrame::from_fusion(None, n);
    let cleavage = CleavageMatureProfileDto::default();
    let empty_model = ChainStructuralModel::default();

    let sentinel_track = make_synthetic_afdb_track(
        &res,
        vec![pvault_core::types::UNANNOTATED_PLDDT_SENTINEL; n],
    );
    let inp_sentinel = make_test_eval_input(
        &res,
        &cleavage,
        frame,
        &empty_model,
        Some(&sentinel_track),
        None,
    );
    assert!(!is_overhang_covered_by_folded_domain(0, 24, &inp_sentinel));

    let folded_track = make_synthetic_afdb_track(&res, vec![85u8; n]);
    let inp_folded = make_test_eval_input(
        &res,
        &cleavage,
        frame,
        &empty_model,
        Some(&folded_track),
        None,
    );
    assert!(is_overhang_covered_by_folded_domain(0, 24, &inp_folded));
}

fn make_test_projected_domain(
    cargo: &[Residue],
    tpl: std::sync::Arc<PrecomputedCluster3d>,
    s0: usize,
    e0: usize,
) -> crate::structural_model::ProjectedDomain3d {
    let proj = AtomConstructProjection::build(&tpl, &cargo[s0..e0]);
    let atom_len = tpl.atoms0.len();
    crate::structural_model::ProjectedDomain3d {
        topology: crate::structural_model::DomainTopologySpan::Contiguous(
            ConstructSpan1::from_raw_1based(
                u16::try_from(s0 + 1).expect("u16"),
                u16::try_from(e0).expect("u16"),
            )
            .expect("span"),
        ),
        residue_map: crate::structural_model::DomainResidueMap::contiguous(s0, e0),
        template: tpl,
        projection: proj,
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::empty(),
        verified_cofactor_spans: Vec::new(),
        propagated_metal_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse: Vec::new(),
        max_sap_8a: 0.0,
        atom_topo_mask: pvault_core::types::FrameMask::falses(atom_len),
        fold_authority: crate::crop_3d::GlobularFoldAuthority::GlobularCompact,
    }
}

fn make_test_sumo_fusion(fusion_len: usize, expressed_len: usize) -> BuiltInFusionTagHit {
    BuiltInFusionTagHit {
        kind: pvault_core::biophysics::BuiltInFusionTagKind::Sumo,
        tag_label: "SUMO",
        protease_label: "Ulp1",
        terminus: FusionTagTerminus::NTerm,
        tag_span_1based: ConstructSpan1::from_raw_1based(1, 20).expect("tag span"),
        scissile_cut_0based: fusion_len,
        motif_recognition_end_0based: fusion_len,
        cargo_span_1based: ConstructSpan1::from_raw_1based(
            u16::try_from(fusion_len + 1).expect("u16"),
            u16::try_from(expressed_len).expect("u16"),
        )
        .expect("cargo span"),
        identity_pct: 100,
    }
}

#[test]
fn mature_pdb_9gyr_overhang_reports_template_id_and_suppresses_cytosolic_nuclear() {
    let fusion_prefix = "MGSSHHHHHHSSGLVPRGSH";
    let preseq = "MAATTALSTMVSTTSAFTSGAKATLPSSSL";
    let mature_core = "KHSLPDLPYDYGALEPHINAQIMQLHHSKHHAAYVNNLNVTEEKYQEALAKGDVTAQIALQPALK";
    let expressed = parse_res(&format!("{fusion_prefix}{preseq}{mature_core}"));
    let cargo = parse_res(&format!("{preseq}{mature_core}"));
    let (pre_len, cargo_len) = (preseq.len(), cargo.len());
    let fusion_hit = make_test_sumo_fusion(fusion_prefix.len(), expressed.len());
    let frame = CargoToExpressedFrame::from_fusion(Some(fusion_hit), expressed.len());
    let cleavage = CleavageMatureProfileDto::default();
    let (n_dom_res, c_dom_res) = (&cargo[..pre_len], &cargo[pre_len..]);
    let c_afdb = std::sync::Arc::new(make_synthetic_p3d(
        c_dom_res,
        StructureSource::AfdbSwissProt,
        "AF-CDOM-F1",
        vec![90u8; c_dom_res.len()],
    ));
    let sec_pdb_p3d = std::sync::Arc::new(make_synthetic_p3d(
        c_dom_res,
        StructureSource::WwPdb,
        "9GYR_A",
        vec![20u8; c_dom_res.len()],
    ));
    let sec_ref = SecondaryExperimentalRef {
        projection: AtomConstructProjection::build(&sec_pdb_p3d, &cargo),
        p3d: std::sync::Arc::clone(&sec_pdb_p3d),
    };

    let n_afdb_dis = std::sync::Arc::new(make_synthetic_p3d(
        n_dom_res,
        StructureSource::AfdbSwissProt,
        "AF-NDOM-DIS",
        vec![40u8; n_dom_res.len()],
    ));
    let mut model_dis = ChainStructuralModel {
        primary_template: Some(std::sync::Arc::clone(&c_afdb)),
        domains: vec![
            make_test_projected_domain(&cargo, n_afdb_dis, 0, pre_len),
            make_test_projected_domain(&cargo, std::sync::Arc::clone(&c_afdb), pre_len, cargo_len),
        ],
        ..ChainStructuralModel::default()
    };
    model_dis.rebase_construct_positions(frame.cargo_offset0(), expressed.len());

    let mut inp = make_test_eval_input(
        &expressed,
        &cleavage,
        frame,
        &model_dis,
        None,
        Some(&sec_ref),
    );
    inp.builtin_fusion = Some(fusion_hit);
    let res = evaluate_corroborated_organelle_targeting(&inp);
    assert!(matches!(
        res.pdb_n_overhang,
        ExperimentalNTermOverhangOutcome::Detected {
            overhang_span,
            ref template_accession,
            has_organelle_hint: false,
            ..
        } if overhang_span.start_1based() == 21
            && overhang_span.end_1based() == 50
            && template_accession == "9GYR_A"
    ));

    // Curated pure Cytoplasm / Nucleus suppresses natural disordered N-terminus.
    inp.biology.compartment_flags =
        CompartmentHintFlags::from_hint_strings(&["Cytoplasm".to_owned()]);
    assert_eq!(
        evaluate_corroborated_organelle_targeting(&inp).pdb_n_overhang,
        ExperimentalNTermOverhangOutcome::NoneDetected
    );

    // Curated Chloroplast sets has_organelle_hint = true.
    inp.biology.compartment_flags =
        CompartmentHintFlags::from_hint_strings(&["Chloroplast".to_owned()]);
    assert!(matches!(
        evaluate_corroborated_organelle_targeting(&inp).pdb_n_overhang,
        ExperimentalNTermOverhangOutcome::Detected {
            has_organelle_hint: true,
            ..
        }
    ));
}
