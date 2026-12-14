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
        state_posteriors,
        emissions: vec![[0.0f32; PVTOPO_NUM_CRF_STATES]; len],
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
    assert!(cache.p_cleaved_before(15, false) > 0.8);
    assert!(cache.p_cleaved_before(35, false) < 0.1);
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
        selenocysteine_positions: &[],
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
    use pvault_core::biophysics::pvtopo::build_synthetic_a1_pvtopo_buf;

    let dilations = [1u16, 2, 4, 8, 16, 32];
    let temps = [1.0_f32; 4];
    let buf = build_synthetic_a1_pvtopo_buf(1, 32, 2, &dilations, temps).expect("synthetic pvtopo");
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
        project_sp_cys_retained_diagnostic_evidence,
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
    assert_eq!(nterm.source, NtermEvidenceSource::Pvtopo01V2);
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
    assert_eq!(wire.evidence_terms[0].source, "pvtopo01_v2");
    assert!(
        (wire.posterior_probability.expect("pvtopo p") - 0.95).abs() <= 1e-3,
        "PVTOPO01 v2 must bypass SignalP-HMM T=1.0982"
    );

    // Out-of-scope diagnostics_view.rs adapter `sp_vs_tm1_posterior` must also avoid simplex crush
    // and Type-I logit collapse inside `project_sp_cys_retained_diagnostic_evidence`.
    let compat = cache.sp_vs_tm1_posterior(false);
    assert!(compat.is_pvtopo01_v2());
    assert!((compat.p_sp - 0.95).abs() <= 1e-5);
    assert!((compat.p_tm1_anchor - 0.95).abs() <= 1e-5);
    let sp_cys = project_sp_cys_retained_diagnostic_evidence(&compat, 0.25, 19);
    assert_eq!(sp_cys.evidence_terms[0].source, "pvtopo01_v2");
    assert!(
        sp_cys.evidence_terms[0].delta_log_odds < -2.5,
        "Type-I SP+TM1 must not collapse leader_term to 0.0: got {}",
        sp_cys.evidence_terms[0].delta_log_odds
    );
}
