use super::*;
use pvault_core::biophysics::pvtopo::{MembraneCrossingOrientation, PvTopoPrediction};

fn make_mock_pred(
    len: usize,
    primary_class: TopoProteinClass,
    sorting_signal: Option<PvTopoSortingSignal>,
    alpha_tm_spans: Vec<PvTopoSpan>,
    beta_omp_spans: Vec<PvTopoSpan>,
    state_path: Vec<CrfState>,
) -> PvTopoPrediction {
    let mut state_posteriors = vec![[0.0f32; PVTOPO_NUM_CRF_STATES]; len];
    for (i, &st) in state_path.iter().enumerate() {
        state_posteriors[i][st.index()] = 0.92;
        state_posteriors[i][CrfState::Inside.index()] += 0.04;
        state_posteriors[i][CrfState::Outside.index()] += 0.04;
    }
    PvTopoPrediction {
        primary_class,
        sorting_signal,
        cleavage_end0: sorting_signal.map(|s| s.cleavage_end0),
        alpha_tm_spans,
        beta_omp_spans,
        state_path,
        state18_path: Vec::new(),
        latent_state_path: Vec::new(),
        state_posteriors,
        cs_posteriors: Vec::new(),
        emissions: Vec::new(),
        class_posteriors: [0.0f32; 8],
        loc10: pvault_core::biophysics::pvtopo::Loc10Prediction::default(),
        mem_assoc4: pvault_core::biophysics::pvtopo::MemAssoc4Prediction::default(),
        regime: ModalityRegime::Seq1dOnly,
        temperature: 1.0,
        log_z: 0.0,
        class_confidence: 0.92,
    }
}

#[test]
fn pvtopo_spine_cache_rebases_cargo_coordinates_for_short_n_tag() {
    // 60-aa cargo with Sec/SPI 1..=20 and TM1 30..=50 shifted by +10 aa N-tag into 70-aa eval_chain.
    let mut path = vec![CrfState::Outside; 60];
    for st in &mut path[..20] {
        *st = CrfState::SecSpi;
    }
    for st in &mut path[29..50] {
        *st = CrfState::AlphaTmOutToIn;
    }
    for st in &mut path[50..] {
        *st = CrfState::Inside;
    }
    let pred = make_mock_pred(
        60,
        TopoProteinClass::AlphaTm,
        Some(PvTopoSortingSignal {
            kind: TopoSortingKind::SecSpi,
            cleavage_end0: 20,
        }),
        vec![PvTopoSpan {
            start_1based: 30,
            end_1based: 50,
            orientation: MembraneCrossingOrientation::OutToIn,
        }],
        Vec::new(),
        path,
    );
    let cache = PvTopoSpineCache::from_cargo_prediction(&pred, 10, 70, None);
    assert_eq!(cache.cleavage_end0, Some(30));
    assert_eq!(
        cache.sp_override(),
        SignalPeptideOverride::NeuralPredicted {
            cleavage_end: NonZeroU16::new(30)
        }
    );
    assert_eq!(cache.alpha_tm_spans.len(), 1);
    assert_eq!(cache.alpha_tm_spans[0].start_1based(), 40);
    assert_eq!(cache.alpha_tm_spans[0].end_1based(), 60);
    assert_eq!(cache.state_path.len(), 70);
    assert_eq!(cache.state_path[45], CrfState::AlphaTmOutToIn);
}

#[test]
fn pvtopo_spine_cache_derives_crf_loop_orientation_and_organelle_transit() {
    // Type-II TM protein: Inside 0..10, AlphaTmInToOut 10..30, Outside 30..50.
    let mut path = vec![CrfState::Inside; 50];
    for st in &mut path[10..30] {
        *st = CrfState::AlphaTmInToOut;
    }
    for st in &mut path[30..] {
        *st = CrfState::Outside;
    }
    let pred = make_mock_pred(
        50,
        TopoProteinClass::AlphaTm,
        None,
        vec![PvTopoSpan {
            start_1based: 11,
            end_1based: 30,
            orientation: MembraneCrossingOrientation::InToOut,
        }],
        Vec::new(),
        path,
    );
    let cache = PvTopoSpineCache::from_cargo_prediction(&pred, 0, 50, None);
    assert_eq!(
        cache.n_term_membrane_topology(
            &cache.alpha_tm_spans,
            false,
            DisulfideSidednessAnchor::None
        ),
        MembraneNTermTopology::CytosolicInside
    );

    // Mitochondrial transit peptide (mTP 1..=25) -> cleavage_end0 is None (not Sec/SPI),
    // organelle_transit_span is Some(1..=25).
    let mut mtp_path = vec![CrfState::Inside; 50];
    for st in &mut mtp_path[..25] {
        *st = CrfState::Mtp;
    }
    let mtp_pred = make_mock_pred(
        50,
        TopoProteinClass::Mtp,
        Some(PvTopoSortingSignal {
            kind: TopoSortingKind::Mtp,
            cleavage_end0: 25,
        }),
        Vec::new(),
        Vec::new(),
        mtp_path,
    );
    let mtp_cache = PvTopoSpineCache::from_cargo_prediction(&mtp_pred, 0, 50, None);
    assert!(!mtp_cache.has_sec_spi());
    let empty_ctx = OrganelleTransitGateCtx {
        taxonomic_kingdom: crate::chain_eval::biology::TaxonomicKingdom::Metazoa,
        compartment_hints: &[],
        experimental_modeled_proj: None,
        pfam_domain_spans: &[],
    };
    assert_eq!(
        mtp_cache.evaluate_organelle_transit_verdict(&empty_ctx),
        OrganelleTransitVerdict::Accepted {
            kind: TopoSortingKind::Mtp,
            span: ConstructSpan1::from_raw_1based(1, 25).expect("span"),
        }
    );
}

#[test]
fn pvtopo_3d_refutation_preserves_exposed_1tm_and_refutes_buried_globular_or_beta_omp() {
    // Exposed 1-TM receptor helix (e.g. EGFR) and unmodeled C-terminal anchors must be preserved.
    assert!(!is_pvtopo_alpha_span_refuted_by_3d_env(
        TmSpan3dEnvironment::ExposedLipidBeltOrTmBundle,
        false
    ));
    assert!(!is_pvtopo_alpha_span_refuted_by_3d_env(
        TmSpan3dEnvironment::Unmodeled,
        false
    ));
    assert!(!is_pvtopo_alpha_span_refuted_by_3d_env(
        TmSpan3dEnvironment::InsufficientFlankContext,
        false
    ));
    // Buried globular/solenoid helices (Huntingtin HEAT repeats), folded loops (CYP3A4 F-G), and
    // RM-177 β-barrel contradictions MUST refute false α-TM calls.
    assert!(is_pvtopo_alpha_span_refuted_by_3d_env(
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell,
        false
    ));
    assert!(is_pvtopo_alpha_span_refuted_by_3d_env(
        TmSpan3dEnvironment::NonSpanningLoop,
        false
    ));
    assert!(is_pvtopo_alpha_span_refuted_by_3d_env(
        TmSpan3dEnvironment::ExposedLipidBeltOrTmBundle,
        true
    ));
}

#[test]
fn pvtopo_tls_scratch_is_deterministic_and_reentrant_safe() {
    use pvault_core::biophysics::pvtopo::build_synthetic_pvtopo05_buf;

    let dilations = [1u16, 2, 4, 8, 16, 32];
    let temps = [1.0_f32; 4];
    let buf = build_synthetic_pvtopo05_buf(1, 32, 2, &dilations, temps).expect("synthetic pvtopo");
    let view = buf.as_view().expect("view");
    let seq: Vec<Residue> = (0u32..48)
        .map(|i| Residue::from_u8((i % 20) as u8).unwrap_or(Residue::A))
        .collect();
    let inp = PvTopoInput::from_residues(&seq);

    let pred_a = with_tls_pvtopo_scratch(|sc| {
        // Re-entrant nested call on same thread must cleanly use fallback local scratch without panicking.
        let nested =
            with_tls_pvtopo_scratch(|inner| infer_pvtopo(&view, &inp, inner).expect("nested"));
        let outer = infer_pvtopo(&view, &inp, sc).expect("outer");
        assert_eq!(nested.state_path, outer.state_path);
        assert_eq!(nested.state_posteriors, outer.state_posteriors);
        outer
    });
    let pred_b = with_tls_pvtopo_scratch(|sc| infer_pvtopo(&view, &inp, sc).expect("second"));
    assert_eq!(pred_a.state_path, pred_b.state_path);
    assert_eq!(pred_a.state_posteriors, pred_b.state_posteriors);
}

#[test]
fn pvtopo_type1_sp_plus_tm1_preserves_independent_marginals_and_bypasses_signalp_temp() {
    use pvault_core::biophysics::{
        BayesianDecisionTier, NtermEvidenceSource, project_nterm_topology_diagnostic_evidence,
    };

    // Type-I membrane protein: Sec/SPI 1..=20 (p=0.95) followed by TM1 35..=55 (p=0.95).
    let mut path = vec![CrfState::Outside; 70];
    for st in &mut path[..20] {
        *st = CrfState::SecSpi;
    }
    for st in &mut path[34..55] {
        *st = CrfState::AlphaTmOutToIn;
    }
    for st in &mut path[55..] {
        *st = CrfState::Inside;
    }
    let mut pred = make_mock_pred(
        70,
        TopoProteinClass::AlphaTm,
        Some(PvTopoSortingSignal {
            kind: TopoSortingKind::SecSpi,
            cleavage_end0: 20,
        }),
        vec![PvTopoSpan {
            start_1based: 35,
            end_1based: 55,
            orientation: MembraneCrossingOrientation::OutToIn,
        }],
        Vec::new(),
        path,
    );
    pred.state_posteriors[0][CrfState::SecSpi.index()] = 0.95;
    pred.state_posteriors[0][CrfState::Inside.index()] = 0.03;
    pred.state_posteriors[0][CrfState::Outside.index()] = 0.02;
    pred.state_posteriors[45][CrfState::AlphaTmOutToIn.index()] = 0.95;
    pred.state_posteriors[45][CrfState::Inside.index()] = 0.03;
    pred.state_posteriors[45][CrfState::Outside.index()] = 0.02;

    let cache = PvTopoSpineCache::from_cargo_prediction(&pred, 0, 70, None);
    let nterm = cache.nterm_topology_evidence(false);
    assert_eq!(nterm.source, NtermEvidenceSource::Pvtopo04);
    assert!(
        (nterm.p_sp - 0.95).abs() <= 1e-5,
        "p_sp must stay 0.95, got {}",
        nterm.p_sp
    );
    assert!(
        (nterm.p_tm1 - 0.95).abs() <= 1e-5,
        "p_tm1 must NOT be crushed to 1.0 - p_sp = 0.05, got {}",
        nterm.p_tm1
    );
    assert_eq!(nterm.sp_tier, BayesianDecisionTier::ConfidentPositive);
    assert_eq!(nterm.tm1_tier, BayesianDecisionTier::ConfidentPositive);

    let wire = project_nterm_topology_diagnostic_evidence(&nterm, false);
    assert_eq!(wire.evidence_terms.len(), 1);
    assert_eq!(
        wire.evidence_terms[0].source,
        pvault_core::biophysics::PVTOPO04_EVIDENCE_SOURCE
    );
    assert!(
        (wire.posterior_probability.expect("pvtopo p") - 0.95).abs() <= 1e-3,
        "PVTOPO04 must bypass SignalP-HMM T=1.0982"
    );

    let compat = cache.sp_vs_tm1_posterior(false);
    assert!(compat.is_pvtopo04());
    assert!((compat.p_sp - 0.95).abs() <= 1e-5);
    assert!((compat.p_tm1_anchor - 0.95).abs() <= 1e-5);
}

#[test]
fn standalone_pvtopo_rm177_hybrid_handles_refutation_unsorted_beta_barrel_and_rescue() {
    use pvault_3d::MembraneSlabClass;
    use pvault_core::biophysics::pvtopo::{
        CrfState, MembraneCrossingOrientation, ModalityRegime, PVTOPO_NUM_CRF_STATES,
        PvTopoPrediction, PvTopoSpan, TopoProteinClass,
    };

    let residues: Vec<Residue> = "AAAAAKKKKKLLLLLLLLLLLLLLLLLLLLKKKKKAAAAA"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let mut high_post = vec![[0.0f32; PVTOPO_NUM_CRF_STATES]; residues.len()];
    for row in &mut high_post[10..30] {
        row[CrfState::AlphaTmOutToIn.index()] = 0.90;
    }
    let pred_alpha = PvTopoPrediction {
        primary_class: TopoProteinClass::AlphaTm,
        sorting_signal: None,
        cleavage_end0: None,
        alpha_tm_spans: vec![PvTopoSpan {
            start_1based: 11,
            end_1based: 30,
            orientation: MembraneCrossingOrientation::OutToIn,
        }],
        beta_omp_spans: Vec::new(),
        state_path: vec![CrfState::Inside; residues.len()],
        state18_path: Vec::new(),
        latent_state_path: Vec::new(),
        emissions: Vec::new(),
        state_posteriors: high_post,
        cs_posteriors: Vec::new(),
        class_posteriors: [0.0f32; 8],
        loc10: pvault_core::biophysics::pvtopo::Loc10Prediction::default(),
        mem_assoc4: pvault_core::biophysics::pvtopo::MemAssoc4Prediction::default(),
        regime: ModalityRegime::Seq1dMsa3d,
        temperature: 1.0,
        log_z: 0.0,
        class_confidence: 0.9,
    };

    // 1. NonSpanningLoop (<16 Å end-to-end Cα span over >=15 modeled atoms) refutes PVTOPO alpha span,
    //    even with a trailing gap strictly after the last modeled residue inside the span.
    let mut loop_ca = vec![None; residues.len()];
    for (idx, slot) in loop_ca.iter_mut().enumerate().take(29).skip(10) {
        let angle = (idx as f32) * 0.3;
        *slot = Some([angle.cos() * 4.0, angle.sin() * 4.0, 0.0]);
    }
    let mut gap_after = vec![false; residues.len()];
    gap_after[28] = true; // gap after last modeled residue q0=28; q0=29 unmodeled
    let slab_loop = StandaloneMembraneSlab3d {
        class: MembraneSlabClass::Soluble,
        proj_spans: Vec::new(),
        modeled_ca: loop_ca,
        modeled_sc_dir: vec![None; residues.len()],
        is_globular_structured: vec![true; residues.len()],
        crosses_gap_after: gap_after,
    };
    let res_loop = evaluate_pvtopo_rm177_hybrid_standalone(&residues, &pred_alpha, &slab_loop);
    assert!(!res_loop.pred_alpha);
    assert!(res_loop.alpha_spans.is_empty());

    // 2. Permutation-invariant BetaOmp barrel-envelope contradiction (unsorted beta_spans!).
    let sp_28_36 = ConstructSpan1::from_raw_1based(28, 36).expect("span");
    let sp_5_12 = ConstructSpan1::from_raw_1based(5, 12).expect("span");
    let sp_11_30 = ConstructSpan1::from_raw_1based(11, 30).expect("span");
    assert!(span_contradicted_by_beta_barrel_spans(
        sp_11_30,
        &[sp_28_36, sp_5_12]
    ));
    let slab_omp =
        StandaloneMembraneSlab3d::minimal(MembraneSlabClass::BetaOmp, vec![sp_28_36, sp_5_12]);
    let res_omp = evaluate_pvtopo_rm177_hybrid_standalone(&residues, &pred_alpha, &slab_omp);
    assert!(!res_omp.pred_alpha);
    assert!(res_omp.pred_beta);
    assert_eq!(res_omp.beta_spans, vec![sp_28_36, sp_5_12]);

    // 3. BetaOmp neural rescue when RM-177 returns Soluble (rm177_alpha_spans is empty).
    let pred_beta = PvTopoPrediction {
        primary_class: TopoProteinClass::BetaOmp,
        alpha_tm_spans: Vec::new(),
        beta_omp_spans: vec![PvTopoSpan {
            start_1based: 5,
            end_1based: 14,
            orientation: MembraneCrossingOrientation::InToOut,
        }],
        ..pred_alpha
    };
    let slab_sol = StandaloneMembraneSlab3d::minimal(MembraneSlabClass::Soluble, Vec::new());
    let res_beta_rescue = evaluate_pvtopo_rm177_hybrid_standalone(&residues, &pred_beta, &slab_sol);
    assert!(res_beta_rescue.pred_beta);
    assert_eq!(
        res_beta_rescue.beta_spans,
        vec![ConstructSpan1::from_raw_1based(5, 14).expect("span")]
    );
}

#[test]
fn ha6_pvtopo_neural_span_without_hessa_and_beta_omp_exclusivity() {
    use pvault_3d::MembraneSlabClass;
    use pvault_core::biophysics::pvtopo::{
        CrfState, MembraneCrossingOrientation, ModalityRegime, PVTOPO_NUM_CRF_STATES,
        PvTopoPrediction, PvTopoSpan, TopoProteinClass,
    };

    // Weak-Hessa neural PVTOPO01 α-TM span (e.g. polar/charged pore helix with no negative-ΔG
    // 1D Hessa window) MUST survive hybrid evaluation when not 3D-refuted, and enforce strict
    // AlphaTm/BetaOmp mutual exclusivity.
    let polar_residues = vec![Residue::E; 40];
    let slab_sol = StandaloneMembraneSlab3d::minimal(MembraneSlabClass::Soluble, Vec::new());
    let mut high_post = vec![[0.0f32; PVTOPO_NUM_CRF_STATES]; 40];
    for row in &mut high_post[10..30] {
        row[CrfState::AlphaTmInToOut.index()] = 0.90;
    }
    let pred_polar_alpha = PvTopoPrediction {
        primary_class: TopoProteinClass::AlphaTm,
        sorting_signal: None,
        cleavage_end0: None,
        alpha_tm_spans: vec![PvTopoSpan {
            start_1based: 11,
            end_1based: 30,
            orientation: MembraneCrossingOrientation::InToOut,
        }],
        beta_omp_spans: Vec::new(),
        state_path: vec![CrfState::Inside; 40],
        state18_path: Vec::new(),
        latent_state_path: Vec::new(),
        emissions: Vec::new(),
        state_posteriors: high_post,
        cs_posteriors: Vec::new(),
        class_posteriors: [0.0f32; 8],
        loc10: pvault_core::biophysics::pvtopo::Loc10Prediction::default(),
        mem_assoc4: pvault_core::biophysics::pvtopo::MemAssoc4Prediction::default(),
        regime: ModalityRegime::Seq1dMsa3d,
        temperature: 1.0,
        log_z: 0.0,
        class_confidence: 0.9,
    };
    let res_polar_alpha =
        evaluate_pvtopo_rm177_hybrid_standalone(&polar_residues, &pred_polar_alpha, &slab_sol);
    assert!(
        res_polar_alpha.pred_alpha,
        "Neural PVTOPO01 α-TM span must NOT be killed by legacy 1D Hessa re-gating when unrefuted in 3D"
    );
    assert!(!res_polar_alpha.pred_beta);
    assert_eq!(
        res_polar_alpha.alpha_spans,
        vec![ConstructSpan1::from_raw_1based(11, 30).expect("span")]
    );
    // Mutual exclusivity SSOT check: when alpha spans are non-empty, resolve_hybrid_beta_omp is false.
    assert!(!resolve_hybrid_beta_omp(1, 0, true, true));
    assert!(resolve_hybrid_beta_omp(0, 0, true, false));
    assert!(resolve_hybrid_beta_omp(0, 0, false, true));
    assert!(!resolve_hybrid_beta_omp(0, 1, false, true));
}

#[test]
fn lane_b_p1_3_von_heijne_sp_cleavage_snapping_and_blocked_controls() {
    use pvault_core::biophysics::pvtopo::{
        CrfState, ModalityRegime, PVTOPO_NUM_CRF_STATES, PvTopoPrediction, PvTopoSortingSignal,
        TopoProteinClass, TopoSortingKind,
    };

    let parse = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    };
    let mk_pred = |len: usize, raw_end: u16, p_sp: f32| -> PvTopoPrediction {
        let mut state_posteriors = vec![[0.0_f32; PVTOPO_NUM_CRF_STATES]; len];
        let mut state_path = vec![CrfState::Outside; len];
        let end = usize::from(raw_end).min(len);
        for i in 0..end {
            state_posteriors[i][CrfState::SecSpi.index()] = p_sp;
            state_posteriors[i][CrfState::Outside.index()] = 1.0 - p_sp;
            state_path[i] = CrfState::SecSpi;
        }
        for row in &mut state_posteriors[end..] {
            row[CrfState::Outside.index()] = 1.0;
        }
        PvTopoPrediction {
            primary_class: TopoProteinClass::SecSpi,
            sorting_signal: Some(PvTopoSortingSignal {
                kind: TopoSortingKind::SecSpi,
                cleavage_end0: raw_end,
            }),
            cleavage_end0: Some(raw_end),
            alpha_tm_spans: Vec::new(),
            beta_omp_spans: Vec::new(),
            state_path,
            state18_path: Vec::new(),
            latent_state_path: Vec::new(),
            state_posteriors,
            cs_posteriors: Vec::new(),
            emissions: Vec::new(),
            class_posteriors: [0.0f32; 8],
            loc10: pvault_core::biophysics::pvtopo::Loc10Prediction::default(),
            mem_assoc4: pvault_core::biophysics::pvtopo::MemAssoc4Prediction::default(),
            regime: ModalityRegime::Seq1dOnly,
            temperature: 1.0,
            log_z: 0.0,
            class_confidence: p_sp,
        }
    };

    // 1. Real Q8IWF2 (FOXRED2_HUMAN): raw argmax 29 lands on P29; snaps cleanly to true 26 (A-L-S | V).
    let q8iwf2 = parse("MGLSAAAPLWGPPGLLLAIALHPALSVPPRRDYCVLGAGPAGLQMAYFLQRAGRDYAVFE");
    let pred_q8 = mk_pred(q8iwf2.len(), 29, 0.94);
    assert_eq!(
        validated_sec_spi_cleavage_end_with_residues(&pred_q8, Some(&q8iwf2)),
        Some(26),
        "Q8IWF2 raw 29 (P29) must snap to canonical 1..26 A-L-S"
    );

    // 2. Real Q9P2K2 (TXNDC16_HUMAN): raw argmax 25 lands on P23 at -3; snaps cleanly to true 27 (V-N-S | L).
    let q9p2k2 = parse("MFSGFNVFRVGISFVIMCIFYMPTVNSLPELSPQKYFSTLQPGKASLAYFCQADSPRTSV");
    let pred_q9 = mk_pred(q9p2k2.len(), 25, 0.92);
    assert_eq!(
        validated_sec_spi_cleavage_end_with_residues(&pred_q9, Some(&q9p2k2)),
        Some(27),
        "Q9P2K2 raw 25 (P23 at -3) must snap to canonical 1..27 V-N-S"
    );

    // 3. Real Q3USW5 (FXRD2_MOUSE): raw argmax 20 lands on P20; snaps to valid 17 (A-V-C) or 18 (V-C-S).
    let q3usw5 = parse("MGPSGLLVALALHLAVCSRPHRDYCVLGAGPAGLQMAAFLHRAGRDYEVFERESAPGSFF");
    let pred_q3 = mk_pred(q3usw5.len(), 20, 0.91);
    let q3_snapped =
        validated_sec_spi_cleavage_end_with_residues(&pred_q3, Some(&q3usw5)).expect("snapped");
    assert!(
        matches!(q3_snapped, 17 | 18),
        "Q3USW5 raw 20 (P20) must snap to 17 (A-V-C) or 18 (V-C-S), got {q3_snapped}"
    );
    assert!(
        pvault_core::biophysics::detect_spase_i_cleavage_block_at(&q3usw5, q3_snapped).is_none()
    );

    // 4. Genuine cleavage-blocked mutant (all Prolines across ±3 window): MUST NOT snap (stays 22).
    let blocked_pro = parse("MLLLLLLLLLLLLLLLLLPPPPPPPPPKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAK");
    let pred_blk = mk_pred(blocked_pro.len(), 22, 0.95);
    assert_eq!(
        validated_sec_spi_cleavage_end_with_residues(&pred_blk, Some(&blocked_pro)),
        Some(22),
        "genuine cleavage-blocked poly-Pro mutant must remain unsnapped at 22"
    );

    // 5. Hydrophobic h-region L/I + P1'==Pro guard: blocked site surrounded only by L-L-L or A-L-A|P
    //    must NOT snap onto a biochemically non-cleavable position.
    let h_region_only = parse("MLLLLLLLLLLLLLLLLLLLPRPRPRPKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAK");
    let pred_h = mk_pred(h_region_only.len(), 21, 0.95);
    assert_eq!(
        validated_sec_spi_cleavage_end_with_residues(&pred_h, Some(&h_region_only)),
        Some(21),
        "blocked site next to L-L-L h-region must not snap into hydrophobic L-L-L"
    );

    // 6. Short/truncated state_posteriors guard: must never panic and still snap via von Heijne LR.
    let mut pred_short = mk_pred(q8iwf2.len(), 29, 0.94);
    pred_short.state_posteriors.truncate(5);
    assert_eq!(
        validated_sec_spi_cleavage_end_with_residues(&pred_short, Some(&q8iwf2)),
        Some(26),
        "short state_posteriors must safely fall back without panicking"
    );
}

#[test]
fn lane_d_p0_2_sp_snap_posterior_floor_aligned_to_0_50() {
    let parse = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("canonical residue"))
            .collect()
    };
    let mk_pred = |len: usize, raw_end: u16, p_sp: f32| -> PvTopoPrediction {
        let mut state_path = vec![CrfState::Outside; len];
        let mut state_posteriors = vec![[0.0f32; PVTOPO_NUM_CRF_STATES]; len];
        let end_u = usize::from(raw_end).min(len);
        for i in 0..end_u {
            state_path[i] = CrfState::SecSpi;
            state_posteriors[i][CrfState::SecSpi.index()] = p_sp;
            state_posteriors[i][CrfState::Outside.index()] = (1.0 - p_sp).max(0.0);
        }
        for row in state_posteriors.iter_mut().skip(end_u) {
            row[CrfState::Outside.index()] = 0.95;
            row[CrfState::SecSpi.index()] = 0.05;
        }
        PvTopoPrediction {
            primary_class: TopoProteinClass::SecSpi,
            sorting_signal: Some(PvTopoSortingSignal {
                kind: TopoSortingKind::SecSpi,
                cleavage_end0: raw_end,
            }),
            cleavage_end0: Some(raw_end),
            alpha_tm_spans: Vec::new(),
            beta_omp_spans: Vec::new(),
            state_path,
            state18_path: Vec::new(),
            latent_state_path: Vec::new(),
            state_posteriors,
            cs_posteriors: Vec::new(),
            emissions: Vec::new(),
            class_posteriors: [0.0f32; 8],
            loc10: pvault_core::biophysics::pvtopo::Loc10Prediction::default(),
            mem_assoc4: pvault_core::biophysics::pvtopo::MemAssoc4Prediction::default(),
            regime: ModalityRegime::Seq1dOnly,
            temperature: 1.0,
            log_z: 0.0,
            class_confidence: p_sp,
        }
    };

    // 1. Real Q9P2K2 (TXNDC16_HUMAN) at p_sec_spi = 0.60 in [0.50, 0.80):
    //    raw argmax 25 (P23 at -3) snaps cleanly to canonical 1..27 (V-N-S | L).
    let q9p2k2 = parse("MFSGFNVFRVGISFVIMCIFYMPTVNSLPELSPQKYFSTLQPGKASLAYFCQADSPRTSV");
    let pred_q9_mid = mk_pred(q9p2k2.len(), 25, 0.60);
    assert_eq!(
        validated_sec_spi_cleavage_end_with_residues(&pred_q9_mid, Some(&q9p2k2)),
        Some(27),
        "Q9P2K2 at p_sec_spi=0.60 in [0.50, 0.80) must snap 25 -> 27 (V-N-S | L)"
    );

    // 2. Negative control: genuine poly-Pro cleavage-blocked SP at p_sec_spi = 0.60 stays blocked.
    let blocked_pro = parse("MLLLLLLLLLLLLLLLLLPPPPPPPPPKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAK");
    let pred_blk_mid = mk_pred(blocked_pro.len(), 22, 0.60);
    assert_eq!(
        validated_sec_spi_cleavage_end_with_residues(&pred_blk_mid, Some(&blocked_pro)),
        Some(22),
        "genuine cleavage-blocked poly-Pro mutant at p_sec_spi=0.60 must remain unsnapped at 22"
    );
    assert!(
        pvault_core::biophysics::detect_spase_i_cleavage_block_at(&blocked_pro, 22).is_some(),
        "unsnapped cleavage-blocked mutant must still trigger SIGNAL_PEPTIDE_CLEAVAGE_BLOCKED"
    );

    // 3. Sub-0.50 posterior (0.42): rejected by Stage-1 gate AND must NOT snap raw argmax.
    let q8iwf2 = parse("MGLSAAAPLWGPPGLLLAIALHPALSVPPRRDYCVLGAGPAGLQMAYFLQRAGRDYAVFE");
    let pred_low = mk_pred(q8iwf2.len(), 29, 0.42);
    assert_eq!(
        validated_sec_spi_cleavage_end_with_residues(&pred_low, Some(&q8iwf2)),
        None,
        "sub-0.50 posterior must be rejected by validated_sec_spi_cleavage_end_with_residues"
    );
    assert_eq!(
        snap_sec_spi_cleavage_if_blocked(&pred_low, &q8iwf2, 29, 0.42),
        29,
        "sub-0.50 posterior must not snap raw argmax"
    );
}

fn make_mock_subloc_cache() -> PvTopoSpineCache {
    use pvault_core::biophysics::pvtopo::{
        Loc10Prediction, LocMotifSpan, MemAssoc4Prediction, MembraneAssociationKind,
        SubcellularCompartment,
    };

    let mut loc10 = Loc10Prediction::default();
    loc10.probs[SubcellularCompartment::Nucleus.index()] = 0.88;
    loc10.probs[SubcellularCompartment::Cytoplasm.index()] = 0.42;
    loc10.probs[SubcellularCompartment::Er.index()] = 0.15;
    loc10.motif_spans[SubcellularCompartment::Nucleus.index()] = Some(LocMotifSpan {
        start_1based: 5,
        end_1based: 19,
        attention_mass: 0.71,
    });
    loc10.motif_spans[SubcellularCompartment::Cytoplasm.index()] = Some(LocMotifSpan {
        start_1based: 40,
        end_1based: 54,
        attention_mass: 0.33,
    });
    // Sub-threshold compartment motif span must be omitted cleanly.
    loc10.motif_spans[SubcellularCompartment::Er.index()] = Some(LocMotifSpan {
        start_1based: 1,
        end_1based: 15,
        attention_mass: 0.12,
    });
    let mut mem4 = MemAssoc4Prediction::default();
    mem4.probs[MembraneAssociationKind::Soluble.index()] = 0.94;
    mem4.probs[MembraneAssociationKind::Peripheral.index()] = 0.11;

    let mut pred = make_mock_pred(
        80,
        TopoProteinClass::Globular,
        None,
        Vec::new(),
        Vec::new(),
        vec![CrfState::Inside; 80],
    );
    pred.loc10 = loc10;
    pred.mem_assoc4 = mem4;
    // Small N-terminal tag (`His6-TEV`, cargo_offset_in_eval = 14) in 94-aa eval_chain.
    PvTopoSpineCache::from_cargo_prediction(&pred, 14, 94, None)
}

#[test]
fn rm197_subcellular_localization_expressed_frame_rebasing_and_compaction() {
    use crate::chain_eval::frames::CargoToExpressedFrame;
    use crate::dto::{
        ChainViabilityDto, EvidenceCoverageDto, MembraneAssociationKindDto,
        SubcellularCompartmentDto,
    };
    use pvault_core::biophysics::pvtopo::SubcellularCompartment;
    use pvault_core::biophysics::{BuiltInFusionTagHit, BuiltInFusionTagKind, FusionTagTerminus};

    let cache = make_mock_subloc_cache();
    let mut dto = cache.to_subcellular_localization_dto();
    assert_eq!(dto.top_compartments.len(), 2);
    assert_eq!(
        dto.top_compartments[0].compartment,
        SubcellularCompartmentDto::Nucleus
    );
    assert_eq!(
        dto.top_compartments[0].motif_span,
        ConstructSpan1::from_raw_1based(19, 33)
    );
    assert_eq!(
        dto.top_compartments[1].motif_span,
        ConstructSpan1::from_raw_1based(54, 68)
    );
    assert_eq!(dto.compartments.len(), 10);
    assert_eq!(dto.membrane_associations.len(), 4);
    assert_eq!(
        dto.primary_membrane_association,
        MembraneAssociationKindDto::Soluble
    );
    assert!(
        dto.compartments[SubcellularCompartment::Er.index()]
            .motif_span
            .is_none(),
        "sub-0.30 compartment must not emit motif_span"
    );

    // Built-in N-terminal fusion (`SUMO`, eval_offset0 = 100) => total shift = +114 aa.
    let fusion = BuiltInFusionTagHit {
        kind: BuiltInFusionTagKind::Sumo,
        tag_label: "N-term SUMO",
        terminus: FusionTagTerminus::NTerm,
        tag_span_1based: ConstructSpan1::from_raw_1based(1, 98).expect("tag"),
        cargo_span_1based: ConstructSpan1::from_raw_1based(101, 194).expect("cargo"),
        protease_label: "Ulp1",
        scissile_cut_0based: 98,
        motif_recognition_end_0based: 100,
        identity_pct: 100,
    };
    CargoToExpressedFrame::from_fusion(Some(fusion), 194).rebase_subcellular_localization(&mut dto);
    assert_eq!(
        dto.top_compartments[0].motif_span,
        ConstructSpan1::from_raw_1based(119, 133)
    );
    assert_eq!(
        dto.top_compartments[1].motif_span,
        ConstructSpan1::from_raw_1based(154, 168)
    );
    assert_eq!(
        dto.compartments[SubcellularCompartment::Nucleus.index()].motif_span,
        ConstructSpan1::from_raw_1based(119, 133)
    );

    // Out-of-bounds span after rebasing is dropped fail-closed.
    let mut oob_dto = cache.to_subcellular_localization_dto();
    CargoToExpressedFrame::from_fusion(Some(fusion), 150)
        .rebase_subcellular_localization(&mut oob_dto);
    assert!(oob_dto.top_compartments[1].motif_span.is_none());

    // Compact summary clears full 10+4 vectors and caps top_compartments <= 2.
    let mut compact = dto.clone();
    assert!(compact.compact_to_summary());
    assert!(compact.compartments.is_empty() && compact.membrane_associations.is_empty());
    assert!(compact.top_compartments.len() <= 2);

    // IdenticalCopy homomer stub omits subcellular_localization (`None`).
    let mut rep_chain = ChainViabilityDto::new_stub(
        2,
        Some(1),
        "COPY".to_owned(),
        194,
        EvidenceCoverageDto::none(),
    );
    rep_chain.subcellular_localization = Some(dto);
    assert!(
        rep_chain
            .to_homomer_stub()
            .subcellular_localization
            .is_none()
    );
}

#[test]
fn rm197_subcellular_localization_end_to_end_abstentions_and_argmax_fallback() {
    use crate::VaultAuditExt;
    use crate::dto::{AuditDetailLevel, SubcellularCompartmentDto, SubcellularLocalizationDto};
    use pvault_core::biophysics::pvtopo::{
        Loc10Prediction, MemAssoc4Prediction, MembraneAssociationKind, SubcellularCompartment,
    };

    // All compartments < 0.30 still retains single argmax compartment with deterministic tie-break.
    let mut low_loc = Loc10Prediction::default();
    low_loc.probs[SubcellularCompartment::Mitochondrion.index()] = 0.22;
    low_loc.probs[SubcellularCompartment::Golgi.index()] = 0.22;
    let mut mem4 = MemAssoc4Prediction::default();
    mem4.probs[MembraneAssociationKind::Soluble.index()] = 0.94;
    let low_dto = SubcellularLocalizationDto::from_pvtopo_predictions(&low_loc, &mem4, 80);
    assert_eq!(low_dto.top_compartments.len(), 1);
    assert_eq!(
        low_dto.top_compartments[0].compartment,
        SubcellularCompartmentDto::Mitochondrion
    );

    // End-to-end vault audit: `--allow-no-topo` and short chains (< 19 aa) omit
    // `subcellular_localization`, whereas loaded `PVTOPO05` emits it without adding
    // compartment conflicts.
    let seq50 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let handle_no_topo = crate::tests::fixtures::TestVaultBuilder::new()
        .single_seq_cluster("RM197_LOC", "S1", seq50)
        .build();
    let svc_no_topo = handle_no_topo.service.with_topo_disabled_by_flag();
    let mut q_no_topo = crate::ConstructAuditQuery::new(seq50);
    q_no_topo.detail = AuditDetailLevel::Standard;
    let rep_no_topo = svc_no_topo
        .audit_construct(&q_no_topo)
        .expect("audit without topo");
    assert!(
        rep_no_topo.chains[0].subcellular_localization.is_none(),
        "--allow-no-topo must omit subcellular_localization"
    );
    assert!(
        rep_no_topo
            .skipped
            .iter()
            .any(|s| s.code == crate::AuditSkippedCode::TopoDisabledByFlagSkipped),
        "--allow-no-topo must preserve TOPO_DISABLED_BY_FLAG_SKIPPED"
    );

    let handle_with_topo = crate::tests::fixtures::TestVaultBuilder::new()
        .single_seq_cluster("RM197_LOC", "S1", seq50)
        .build();
    let topo_dir = tempfile::tempdir().expect("tempdir");
    let topo = crate::tests::fixtures::write_tiny_pvtopo01_model(topo_dir.path());
    let svc_with_topo = handle_with_topo.service.with_topo_model(topo);
    let rep_short = svc_with_topo
        .audit_construct(&crate::ConstructAuditQuery::new("MKTAYIAKQRQISFV"))
        .expect("short audit");
    assert!(
        rep_short.chains[0].subcellular_localization.is_none(),
        "short chain (< 19 aa) must omit subcellular_localization"
    );

    let rep_with_topo = svc_with_topo
        .audit_construct(&crate::ConstructAuditQuery::new(seq50))
        .expect("full audit with synthetic PVTOPO05");
    let subloc = rep_with_topo.chains[0]
        .subcellular_localization
        .as_ref()
        .expect("loaded PVTOPO05 must populate subcellular_localization");
    assert_eq!(subloc.compartments.len(), 10);
    assert_eq!(subloc.membrane_associations.len(), 4);
    assert!(!subloc.top_compartments.is_empty());
    assert!(
        !rep_with_topo.compartment_conflict,
        "LOC10 surfacing must not inject new compartment_conflict triggers"
    );
}
