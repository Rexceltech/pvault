use super::*;
use crate::linkers_orthologs::{LabeledDomainSpan, PreDomakPdomResult};
use pvault_core::biophysics::{
    BayesianDecisionTier, DecisionCostProfile, Tm3dSlabEvidence, TmHelixDomainContext,
    TmHelixEvidenceInput, TmInsertionContext, TopologySpanDto, fuse_single_tm_helix_posterior,
};

fn mk_tm(start: u16, end: u16, peak_score: f32) -> TopologySpanDto {
    TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: pvault_core::types::ConstructSpan1::from_raw_1based(start, end).expect("valid span"),
        peak_score,
        provenance: None,
        heptad_stutters: None,
    }
}

#[test]
fn bilayer_span_geometry_distinguishes_tm_helix_from_surface_hairpin() {
    let mk_atom = |ca: [f32; 3]| TmCoreAtom {
        q0: 0,
        ca,
        sc_dir: [0.0; 3],
        kd_tenths: 0,
        has_sc_dir: false,
    };
    let straight_tm = [
        mk_atom([0.0, 0.0, 0.0]),
        mk_atom([0.0, 0.0, 14.25]),
        mk_atom([0.0, 0.0, 28.5]),
    ];
    let surface_loop = [
        mk_atom([0.0, 0.0, 0.0]),
        mk_atom([6.0, 4.0, 8.0]),
        mk_atom([11.5, 0.0, 0.0]),
    ];
    assert!(span_ca_end_to_end_sq(&straight_tm) >= MAX_NON_SPANNING_LOOP_SQ);
    assert!(span_ca_end_to_end_sq(&surface_loop) < MAX_NON_SPANNING_LOOP_SQ);
}

#[test]
fn cyp3a4_marginal_internal_helix_inside_pf00067_pruned_while_n_anchor_and_gpcr_preserved() {
    let pdom_cyp = PreDomakPdomResult {
        spans: vec![LabeledDomainSpan {
            span: ConstructSpan1::from_raw_1based(38, 493).expect("span"),
            family_name: Some("PF00067".to_owned()),
            canonical_len_bounds: None,
        }],
        ..PreDomakPdomResult::default()
    };
    let cyp_tms = [mk_tm(7, 27, 2.11), mk_tm(219, 241, -0.48)];
    let empty_spine = PrecomputedChainSpine::empty_short_circuit(503);
    let cyp_seq = vec![Residue::A; 503];
    let cyp_cache = Tm3dChainEvalCache::build(&cyp_seq, &cyp_tms, &empty_spine);

    let ctx_n_anchor =
        classify_tm_helix_domain_context(0, Tm3dSlabEvidence::Unmodeled, &pdom_cyp, &cyp_cache);
    let ctx_internal = classify_tm_helix_domain_context(
        1,
        Tm3dSlabEvidence::DisprovedSolubleNonSlab,
        &pdom_cyp,
        &cyp_cache,
    );
    assert_eq!(ctx_n_anchor, TmHelixDomainContext::None);
    assert_eq!(ctx_internal, TmHelixDomainContext::InsideGlobularPfam);

    let post_internal = fuse_single_tm_helix_posterior(
        TmHelixEvidenceInput {
            hessa_dg_kcal: 0.48,
            domain_context: ctx_internal,
            slab_3d: Tm3dSlabEvidence::DisprovedSolubleNonSlab,
            insertion_context: TmInsertionContext::Standalone,
        },
        DecisionCostProfile::HighFpCostWarningOrCrop,
    );
    assert_eq!(
        post_internal.calibrated,
        pvault_core::biophysics::CalibratedPosterior::Abstained
    );
    assert_eq!(post_internal.tier, BayesianDecisionTier::AmbiguousAbstain);
    assert_eq!(
        post_internal.heuristic_verdict,
        pvault_core::biophysics::HeuristicDecisionVerdict::Unlikely
    );

    // Multi-pass 7TM GPCR Pfam (`PF00001` with >=2 strong TMs inside) MUST NOT be labeled globular
    let pdom_gpcr = PreDomakPdomResult {
        spans: vec![LabeledDomainSpan {
            span: ConstructSpan1::from_raw_1based(35, 340).expect("span"),
            family_name: Some("PF00001".to_owned()),
            canonical_len_bounds: None,
        }],
        ..PreDomakPdomResult::default()
    };
    let gpcr_tms = [
        mk_tm(39, 61, 1.80),
        mk_tm(70, 92, 1.50),
        mk_tm(108, 129, 1.40),
        mk_tm(307, 328, -4.01),
    ];
    let gpcr_cache = Tm3dChainEvalCache::build(&cyp_seq, &gpcr_tms, &empty_spine);
    let ctx_gpcr =
        classify_tm_helix_domain_context(3, Tm3dSlabEvidence::Unmodeled, &pdom_gpcr, &gpcr_cache);
    assert_eq!(ctx_gpcr, TmHelixDomainContext::None);
}

#[test]
fn loop_kr_windows_extract_15aa_flanks_for_positive_inside_bp() {
    let mut seq = vec![Residue::A; 120];
    // Cytosolic-like K/R enrichment flanking TM1 on the C-side (aa 61..75)
    for slot in &mut seq[60..70] {
        *slot = Residue::K;
    }
    let tms = [mk_tm(40, 60, 2.0)];
    let loops = collect_loop_kr_evidence_inputs(&seq, &tms, 0);
    assert_eq!(loops.len(), 2);
    assert_eq!(loops[0].flanking_kr_count, 0);
    assert_eq!(loops[0].flanking_window_len, 15);
    assert_eq!(loops[1].flanking_kr_count, 10);
    assert_eq!(loops[1].flanking_window_len, 15);
}

#[test]
fn loop_sidedness_bp_rescues_polar_tm7_and_avoids_suppressed_sp_lumenal_bias() {
    use crate::chain_eval::biology::ResolvedSignalPeptide;
    use pvault_core::biophysics::MembraneNTermTopology;

    // 7-TM GPCR with polar 3D-rescued TM7 (`peak_score = -4.01`, `dg = +4.01`): passing
    // `rescued_tm_spans = &[[307, 328]]` promotes TM7 to `CorroboratedByBundleSlab` so
    // loop-7 flips cleanly to cytosolic (`p_lumenal < 0.20`) instead of attenuating to 0.50.
    let mut gpcr = vec![Residue::A; 380];
    // Positive-inside K/R enrichment on intracellular loops 2, 4, 6 (cytosolic)
    for &(s, e) in &[(62usize, 69usize), (130, 145), (225, 250), (330, 342)] {
        for slot in &mut gpcr[s..e] {
            *slot = Residue::K;
        }
    }
    let gpcr_tms = [
        mk_tm(39, 61, 1.80),
        mk_tm(70, 92, 1.50),
        mk_tm(108, 129, 1.40),
        mk_tm(149, 167, 0.80),
        mk_tm(205, 223, 0.90),
        mk_tm(271, 292, 1.10),
        mk_tm(307, 328, -4.01),
    ];
    let empty_spine = PrecomputedChainSpine::empty_short_circuit(gpcr.len());
    let (loops, n_topo) = evaluate_chain_tm_loop_sidedness_posteriors(
        &ChainLoopSidednessInput {
            cargo_slice: PolypeptideSlice::full_length(&gpcr),
            expressed_slice: PolypeptideSlice::full_length(&gpcr),
            topology_spans: &gpcr_tms,
            rescued_tm_spans: &[ConstructSpan1::from_raw_1based(307, 328).expect("span")],
            resolved_sp: ResolvedSignalPeptide::Absent,
            expressed_sp_override: SignalPeptideOverride::Predicted,
            cargo_sp_end0: 0,
            lipobox_guard: pvault_core::biophysics::LipoboxGuardMode::EnabledProkaryotic,
            spine: &empty_spine,
        },
        &mut None,
    );
    assert_eq!(n_topo, MembraneNTermTopology::LumenalOrPeriplasmicOutside);
    assert_eq!(loops.len(), 8);
    assert_eq!(
        loops[0].calibrated,
        pvault_core::biophysics::CalibratedPosterior::Abstained
    );
    assert_eq!(loops[0].tier, BayesianDecisionTier::AmbiguousAbstain);
    assert_eq!(
        loops[0].heuristic_verdict,
        pvault_core::biophysics::HeuristicDecisionVerdict::Likely
    );
    assert_eq!(
        loops[7].heuristic_verdict,
        pvault_core::biophysics::HeuristicDecisionVerdict::Unlikely
    );

    // SuppressedCytoplasmic SP with 0 TMs must inject exact `sp_posterior = 0.0` (not `0.20`)
    let igk_like: Vec<Residue> =
        "METDTLLLWVLLLWVPGSTGDIVLTQSPASLAVSLGQRATISCRASESVDSYGNSFMHWYQQKPGQPPKLLIYLASN"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("res"))
            .collect();
    let sp_spine = PrecomputedChainSpine::empty_short_circuit(igk_like.len());
    let (retracted_loops, retracted_topo) = evaluate_chain_tm_loop_sidedness_posteriors(
        &ChainLoopSidednessInput {
            cargo_slice: PolypeptideSlice::full_length(&igk_like),
            expressed_slice: PolypeptideSlice::full_length(&igk_like),
            topology_spans: &[],
            rescued_tm_spans: &[],
            resolved_sp: ResolvedSignalPeptide::Absent,
            expressed_sp_override: SignalPeptideOverride::curated_flag(false),
            cargo_sp_end0: 0,
            lipobox_guard: pvault_core::biophysics::LipoboxGuardMode::EnabledProkaryotic,
            spine: &sp_spine,
        },
        &mut None,
    );
    assert_eq!(retracted_topo, MembraneNTermTopology::Indeterminate);
    assert_eq!(retracted_loops.len(), 1);
    assert!(
        retracted_loops[0].p_lumenal < 0.01,
        "Retracted SP must inject sp_posterior=0.0, got {}",
        retracted_loops[0].p_lumenal
    );
}

#[test]
fn polymer_gap_run_boundary_semantics_avoid_leading_fp_and_catch_trailing_break() {
    // Per `raw_p3d/mod.rs`, `PolymerGapRun::atom_idx` is the 0-based atom immediately
    // AFTER the break (between `atom_idx - 1` and `atom_idx`).
    let leading_gap = [pvault_3d::PolymerGapRun {
        atom_idx: 10,
        missing_residues: 5,
    }];
    // Span covering modeled atoms 10..=20: gap immediately BEFORE atom 10 must NOT cross span
    for a in 11..=20 {
        assert!(!span_transition_crosses_gap(a - 1, a, &leading_gap));
    }
    // Gap immediately BEFORE final atom 20 (`atom_idx == 20`) MUST be detected at (19 -> 20)
    let trailing_gap = [pvault_3d::PolymerGapRun {
        atom_idx: 20,
        missing_residues: 4,
    }];
    assert!(!span_transition_crosses_gap(18, 19, &trailing_gap));
    assert!(span_transition_crosses_gap(19, 20, &trailing_gap));
}

#[test]
fn cached_slab_ssot_corroborates_alpha_and_disproves_beta_barrel_collision() {
    use super::super::tm_slab::{
        DualTrackMembraneSlabs3d, ProjectedMembraneSlab3d, ProjectedSlabSpan,
    };
    use pvault_3d::MembraneSlabClass;

    let seq = vec![Residue::A; 160];
    let tms = [mk_tm(20, 42, 1.8), mk_tm(90, 112, 1.5)];

    let mut alpha_spine = PrecomputedChainSpine::empty_short_circuit(seq.len());
    alpha_spine.core.membrane_slabs_3d = DualTrackMembraneSlabs3d {
        primary: Some(ProjectedMembraneSlab3d {
            class: MembraneSlabClass::AlphaTm,
            spans: vec![ProjectedSlabSpan {
                span: ConstructSpan1::from_raw_1based(21, 41).expect("s"),
                tilt_deg: 12.0,
                has_internal_polymer_gap: false,
            }],
        }),
        afdb: None,
        has_omp_beta_barrel_3d: false,
    };
    let alpha_cache = Tm3dChainEvalCache::build(&seq, &tms, &alpha_spine);
    assert_eq!(
        classify_tm_helix_3d_slab_evidence(0, &[], &alpha_cache),
        Tm3dSlabEvidence::CorroboratedByBundleSlab
    );
    assert_eq!(
        classify_tm_helix_3d_slab_evidence(1, &[], &alpha_cache),
        Tm3dSlabEvidence::Unmodeled
    );

    let mut beta_spine = PrecomputedChainSpine::empty_short_circuit(seq.len());
    beta_spine.core.membrane_slabs_3d = DualTrackMembraneSlabs3d {
        primary: Some(ProjectedMembraneSlab3d {
            class: MembraneSlabClass::BetaOmp,
            spans: vec![
                ProjectedSlabSpan {
                    span: ConstructSpan1::from_raw_1based(18, 30).expect("s1"),
                    tilt_deg: 32.0,
                    has_internal_polymer_gap: false,
                },
                ProjectedSlabSpan {
                    span: ConstructSpan1::from_raw_1based(110, 125).expect("s2"),
                    tilt_deg: 32.0,
                    has_internal_polymer_gap: false,
                },
            ],
        }),
        afdb: None,
        has_omp_beta_barrel_3d: true,
    };
    let beta_cache = Tm3dChainEvalCache::build(&seq, &tms, &beta_spine);
    assert_eq!(
        classify_tm_helix_3d_slab_evidence(0, &[], &beta_cache),
        Tm3dSlabEvidence::DisprovedSolubleNonSlab
    );
    assert_eq!(
        classify_tm_helix_3d_slab_evidence(1, &[], &beta_cache),
        Tm3dSlabEvidence::DisprovedSolubleNonSlab
    );
}

#[test]
fn pdom_span_is_modeled_globular_3d_rejects_nan_ca_coordinates() {
    use crate::projection::AtomConstructProjection;
    use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
    use pvault_core::types::{ConstructPos0, ModelAtomIdx0, P3dChainId, SequenceTermini};
    use pvault_query::service::discovery::PrecomputedCluster3d;
    use pvault_storage::p3d::{
        EnsembleResolutionSource, ResolvedSequenceEnsemble3D, StoredEnsemble3D,
    };
    use std::sync::Arc;

    let len = 220usize;
    let seq = vec![Residue::A; len];
    let valid_atoms: Vec<BackboneResidueAtoms> = (0..len)
        .map(|i| {
            let x = (i as f32) * 3.8;
            BackboneResidueAtoms {
                n: [x - 1.2, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.2, 0.0, 0.0],
                o: [x + 1.2, 1.2, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    let mut frame0 = AnchoredTorsionFrame::from_cartesian(&seq, &valid_atoms, None)
        .expect("valid cartesian frame");
    frame0.quality_q = vec![88u8; len];
    let mut nan_atoms = valid_atoms;
    for atom in &mut nan_atoms {
        atom.ca = [f32::NAN; 3];
    }
    let p3d = PrecomputedCluster3d::new(
        seq.clone(),
        ResolvedSequenceEnsemble3D {
            source: EnsembleResolutionSource::LinkedStructureVault {
                chain_id: P3dChainId::new(0).expect("chain_id"),
            },
            structure_source: Some(pvault_core::types::StructureSource::AlphaFold3),
            license: None,
            chain_residues: seq.clone(),
            ensemble: StoredEnsemble3D {
                state0: frame0,
                variant_deltas: Vec::new(),
            },
            states_3di: None,
            span: None,
            full_chain_len: u16::try_from(len).ok(),
            termini: SequenceTermini::BOTH_INTACT,
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: Some(88),
            mean_b_factor: None,
            resolution_angstroms: None,
            primary_accession: None,
            secondary_accession: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
            ligand_contacts: Vec::new(),
            disulfide_pairs: Vec::new(),
            interchain_disulfide_positions: Vec::new(),
        },
        nan_atoms,
    );
    let proj = AtomConstructProjection {
        construct_to_atom: (0..len)
            .map(|i| Some(ModelAtomIdx0::try_from_usize(i).expect("atom")))
            .collect(),
        atom_to_construct: (0..len)
            .map(|i| Some(ConstructPos0::try_from_usize(i).expect("pos")))
            .collect(),
        is_identity: true,
        template_gap_runs: Vec::new(),
    };
    let mut spine = PrecomputedChainSpine::empty_short_circuit(len);
    spine.pre_resolved_3d = Some(Arc::new(p3d));
    spine.core.projection = Some(proj);

    let sp_dom = ConstructSpan1::from_raw_1based(10, 210).expect("span");
    let pdom = PreDomakPdomResult {
        spans: vec![LabeledDomainSpan {
            span: sp_dom,
            family_name: Some("PF99999".to_owned()),
            canonical_len_bounds: None,
        }],
        ..PreDomakPdomResult::default()
    };
    let tm = [mk_tm(80, 100, 1.0)];
    let cache = Tm3dChainEvalCache::build(&seq, &tm, &spine);
    assert_eq!(
        classify_tm_helix_domain_context(0, Tm3dSlabEvidence::Unmodeled, &pdom, &cache),
        TmHelixDomainContext::InsideGlobularPfam,
        "NaN Cα template must stay InsideGlobularPfam, never InsidePfamAnd3dGlobular"
    );
}

#[test]
fn exposed_single_pass_tm_inside_modeled_pfam_not_falsely_pruned_and_no_3d_double_count() {
    let seq = vec![Residue::L; 220];
    let sp_dom = ConstructSpan1::from_raw_1based(10, 210).expect("span");
    let pdom = PreDomakPdomResult {
        spans: vec![LabeledDomainSpan {
            span: sp_dom,
            family_name: Some("PF12345".to_owned()),
            canonical_len_bounds: None,
        }],
        ..PreDomakPdomResult::default()
    };
    let spine = PrecomputedChainSpine::empty_short_circuit(seq.len());

    // 1. Exposed single-pass TM (`ExposedLipidBeltOrTmBundle`) inside a modeled Pfam domain
    //    must NOT be escalated to `InsidePfamAnd3dGlobular`, and must be preserved (not pruned)
    //    across Hessa ΔG in [-1.6, -1.0] kcal/mol under uncalibrated T = 1.0 (`HA-12`).
    for dg in [-1.6_f32, -1.5, -1.0] {
        let tms = [mk_tm(80, 100, -dg)];
        let mut cache = Tm3dChainEvalCache::build(&seq, &tms, &spine);
        cache.resolved_envs[0] = TmSpan3dEnvironment::ExposedLipidBeltOrTmBundle;
        let slab = classify_tm_helix_3d_slab_evidence(0, &[], &cache);
        assert_eq!(slab, Tm3dSlabEvidence::Unmodeled);
        let dom_ctx = classify_tm_helix_domain_context(0, slab, &pdom, &cache);
        assert_eq!(
            dom_ctx,
            TmHelixDomainContext::InsideGlobularPfam,
            "ExposedLipidBeltOrTmBundle must never escalate to InsidePfamAnd3dGlobular"
        );
        let post = fuse_single_tm_helix_posterior(
            TmHelixEvidenceInput {
                hessa_dg_kcal: dg,
                domain_context: dom_ctx,
                slab_3d: slab,
                insertion_context: TmInsertionContext::Standalone,
            },
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        assert_ne!(
            post.tier,
            BayesianDecisionTier::ConfidentNegative,
            "Exposed single-pass TM at ΔG={dg} must not be falsely pruned (p_tm={})",
            post.p_tm
        );
    }

    // 2. Verified 3D burial (`BuriedInHydrophilicGlobularShell`) inside Pfam DOES escalate to
    //    `InsidePfamAnd3dGlobular` when `slab_3d == Unmodeled`, while `NonSpanningLoop`
    //    (`DisprovedSolubleNonSlab`) caps domain context to 1D `InsideGlobularPfam` (no 3D double-count).
    let tms = [mk_tm(80, 100, 0.5)];
    let mut buried_cache = Tm3dChainEvalCache::build(&seq, &tms, &spine);
    buried_cache.resolved_envs[0] = TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell;
    assert_eq!(
        classify_tm_helix_domain_context(0, Tm3dSlabEvidence::Unmodeled, &pdom, &buried_cache),
        TmHelixDomainContext::InsidePfamAnd3dGlobular
    );
    assert_eq!(
        classify_tm_helix_domain_context(
            0,
            Tm3dSlabEvidence::DisprovedSolubleNonSlab,
            &pdom,
            &buried_cache,
        ),
        TmHelixDomainContext::InsideGlobularPfam,
        "DisprovedSolubleNonSlab must prevent 3D double-counting in domain_context"
    );

    let mut loop_cache = Tm3dChainEvalCache::build(&seq, &tms, &spine);
    loop_cache.resolved_envs[0] = TmSpan3dEnvironment::NonSpanningLoop;
    let loop_slab = classify_tm_helix_3d_slab_evidence(0, &[], &loop_cache);
    assert_eq!(loop_slab, Tm3dSlabEvidence::DisprovedSolubleNonSlab);
    assert_eq!(
        classify_tm_helix_domain_context(0, loop_slab, &pdom, &loop_cache),
        TmHelixDomainContext::InsideGlobularPfam
    );
}

#[test]
fn tm_3d_cache_matches_spans_reuses_unchanged_and_invalidates_changed() {
    let seq = vec![Residue::A; 180];
    let spine = PrecomputedChainSpine::empty_short_circuit(seq.len());
    let spans_v1 = vec![mk_tm(20, 42, 1.8), mk_tm(90, 112, 1.5)];
    let spans_same = vec![mk_tm(20, 42, 1.8), mk_tm(90, 112, 1.5)];
    let spans_peak_changed = vec![mk_tm(20, 42, 1.8), mk_tm(90, 112, 1.4)];
    let spans_pruned = vec![mk_tm(20, 42, 1.8)];

    let mut slot: Option<Tm3dChainEvalCache<'_>> = None;
    let ptr_first = std::ptr::from_ref(
        Tm3dChainEvalCache::ensure_for_spans(&mut slot, &seq, &spans_v1, &spine)
            .tm_spans
            .as_ref(),
    );
    assert!(slot.as_ref().is_some_and(|c| c.matches_spans(&spans_same)));
    assert!(
        !slot
            .as_ref()
            .is_some_and(|c| c.matches_spans(&spans_peak_changed))
    );
    assert!(
        !slot
            .as_ref()
            .is_some_and(|c| c.matches_spans(&spans_pruned))
    );

    // Unchanged spans reuse the existing allocation without rebuilding.
    let ptr_reused = std::ptr::from_ref(
        Tm3dChainEvalCache::ensure_for_spans(&mut slot, &seq, &spans_same, &spine)
            .tm_spans
            .as_ref(),
    );
    assert_eq!(ptr_first, ptr_reused);

    // Pruned spans invalidate and rebuild cleanly.
    let rebuilt = Tm3dChainEvalCache::ensure_for_spans(&mut slot, &seq, &spans_pruned, &spine);
    assert_eq!(rebuilt.tm_spans.len(), 1);
    assert!(rebuilt.matches_spans(&spans_pruned));
}

#[test]
fn resolve_loop_bp_sp_posterior_is_smooth_without_discontinuous_080_020_clamping() {
    use crate::chain_eval::biology::ResolvedSignalPeptide;
    use pvault_core::biophysics::resolve_signal_peptide_posterior_residues;

    // Cytosolic globular sequence with non-trivial low SP posterior (no artificial 0.80 jump when
    // active, and smooth passthrough below CHOW_LOW_COST_INFO_POSITIVE_MIN when absent).
    let seq: Vec<Residue> = "MGSAKRDEQSTNGHIKLMNPQALVVMGSAKRDEQSTNGHIKLMNPQALVV"
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("res"))
        .collect();
    let spine = PrecomputedChainSpine::empty_short_circuit(seq.len());
    let expected_raw = resolve_signal_peptide_posterior_residues(
        PolypeptideSlice::full_length(&seq),
        SignalPeptideOverride::Predicted,
    )
    .posterior
    .p_sp;
    let p_absent = resolve_loop_bp_sp_posterior(&ChainLoopSidednessInput {
        cargo_slice: PolypeptideSlice::full_length(&seq),
        expressed_slice: PolypeptideSlice::full_length(&seq),
        topology_spans: &[],
        rescued_tm_spans: &[],
        resolved_sp: ResolvedSignalPeptide::Absent,
        expressed_sp_override: SignalPeptideOverride::Predicted,
        cargo_sp_end0: 0,
        lipobox_guard: pvault_core::biophysics::LipoboxGuardMode::EnabledProkaryotic,
        spine: &spine,
    });
    assert!(
        (p_absent - expected_raw).abs() < 1e-6,
        "Sub-threshold absent SP must pass smooth raw p_sp={expected_raw}, got {p_absent}"
    );
    let p_active_raw = resolve_loop_bp_sp_posterior(&ChainLoopSidednessInput {
        cargo_slice: PolypeptideSlice::full_length(&seq),
        expressed_slice: PolypeptideSlice::full_length(&seq),
        topology_spans: &[],
        rescued_tm_spans: &[],
        resolved_sp: ResolvedSignalPeptide::from_cleavage_pos(Some(
            pvault_core::types::ConstructPos1::new(20).expect("20"),
        )),
        expressed_sp_override: SignalPeptideOverride::Predicted,
        cargo_sp_end0: 20,
        lipobox_guard: pvault_core::biophysics::LipoboxGuardMode::EnabledProkaryotic,
        spine: &spine,
    });
    assert!(
        (p_active_raw - expected_raw).abs() < 1e-6,
        "Active SP must NOT discontinuously jump to 0.80: expected {expected_raw}, got {p_active_raw}"
    );
}

#[test]
fn resolve_loop_bp_sp_posterior_prefers_pvtopo_over_signalp_hmm() {
    use crate::chain_eval::biology::ResolvedSignalPeptide;
    use crate::chain_eval::pvtopo::PvTopoSpineCache;
    use pvault_core::biophysics::LipoboxGuardMode;
    use pvault_core::biophysics::pvtopo::{
        CrfState, ModalityRegime, PVTOPO_NUM_CRF_STATES, PvTopoPrediction, PvTopoSortingSignal,
        TopoProteinClass, TopoSortingKind,
    };

    // Cytosolic globular sequence where legacy SignalP-HMM gives p_sp ~ 0.0, while synthetic
    // PVTOPO01 predicts a high-confidence Sec/SPI signal peptide (p_sec_spi = 0.92).
    let seq: Vec<Residue> = "MGSAKRDEQSTNGHIKLMNPQALVVMGSAKRDEQSTNGHIKLMNPQALVV"
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("res"))
        .collect();
    let len = seq.len();
    let mut state_posteriors = vec![[0.0_f32; PVTOPO_NUM_CRF_STATES]; len];
    let mut state_path = vec![CrfState::Outside; len];
    for i in 0..20 {
        state_posteriors[i][CrfState::SecSpi as usize] = 0.92;
        state_posteriors[i][CrfState::Outside as usize] = 0.08;
        state_path[i] = CrfState::SecSpi;
    }
    for post in &mut state_posteriors[20..] {
        post[CrfState::Outside as usize] = 1.0;
    }
    let pred = PvTopoPrediction {
        primary_class: TopoProteinClass::SecSpi,
        sorting_signal: Some(PvTopoSortingSignal {
            kind: TopoSortingKind::SecSpi,
            cleavage_end0: 20,
        }),
        cleavage_end0: Some(20),
        alpha_tm_spans: Vec::new(),
        beta_omp_spans: Vec::new(),
        state_path,
        state18_path: Vec::new(),
        latent_state_path: Vec::new(),
        state_posteriors,
        cs_posteriors: Vec::new(),
        emissions: Vec::new(),
        class_posteriors: [0.0_f32; 8],
        loc10: pvault_core::biophysics::pvtopo::Loc10Prediction::default(),
        mem_assoc4: pvault_core::biophysics::pvtopo::MemAssoc4Prediction::default(),
        regime: ModalityRegime::Seq1dOnly,
        temperature: 1.0,
        log_z: 0.0,
        class_confidence: 0.92,
    };
    let pvtopo_cache = PvTopoSpineCache::from_cargo_prediction(&pred, 0, len, None);
    let mut spine = PrecomputedChainSpine::empty_short_circuit(len);
    spine.pvtopo = Some(pvtopo_cache);

    // 1. Active SP: must return PVTOPO01's 0.92 posterior rather than legacy SignalP-HMM's ~0.0.
    let p_active = resolve_loop_bp_sp_posterior(&ChainLoopSidednessInput {
        cargo_slice: PolypeptideSlice::full_length(&seq),
        expressed_slice: PolypeptideSlice::full_length(&seq),
        topology_spans: &[],
        rescued_tm_spans: &[],
        resolved_sp: ResolvedSignalPeptide::from_cleavage_pos(Some(
            pvault_core::types::ConstructPos1::new(20).expect("20"),
        )),
        expressed_sp_override: SignalPeptideOverride::Predicted,
        cargo_sp_end0: 20,
        lipobox_guard: LipoboxGuardMode::DisabledUnknownOrEukaryotic,
        spine: &spine,
    });
    assert!(
        (p_active - 0.92).abs() < 1e-4,
        "PVTOPO01-active loop BP must read PVTOPO01 p_sec_spi (0.92), got {p_active}"
    );

    // 2. Retracted SP (`ResolvedSignalPeptide::Absent` while PVTOPO01 called SP): must inject 0.0.
    let p_retracted = resolve_loop_bp_sp_posterior(&ChainLoopSidednessInput {
        cargo_slice: PolypeptideSlice::full_length(&seq),
        expressed_slice: PolypeptideSlice::full_length(&seq),
        topology_spans: &[],
        rescued_tm_spans: &[],
        resolved_sp: ResolvedSignalPeptide::Absent,
        expressed_sp_override: SignalPeptideOverride::Predicted,
        cargo_sp_end0: 0,
        lipobox_guard: LipoboxGuardMode::DisabledUnknownOrEukaryotic,
        spine: &spine,
    });
    assert!(
        p_retracted.abs() < 1e-6,
        "Retracted PVTOPO01 SP must inject exact 0.0 into loop BP, got {p_retracted}"
    );
}
