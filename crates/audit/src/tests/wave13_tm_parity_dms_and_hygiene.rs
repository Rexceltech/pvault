//! Wave 13 Calibrated TM Conflict Gate, Cytosolic Bacterial Leaders, `TemplateHoloOverlapOutcome`,
//! `OutsidePrimary3dDomain`, Single-vs-Batch Guard Parity, NMR Core Gate, & Hygiene Unit + Property
//! Tests (`INV-W13-1`..`INV-W13-8`).

use crate::audit_ledger::AuditCheckStatus;
use crate::chain_eval::holo_propagate::SecretoryRedoxContext;
use crate::chain_eval::spine::tm_helix_posterior_passes_admission;
use crate::chain_eval::{
    AuditSuiteRequest, ChainBayesianEvidence, CladeEvalOutcome, ComplexStoichiometryKind,
    DomainCompleteness, EvaluatedChainKind, FitnessEvalOutcome, FitnessVerdict,
    MembraneZeroTmPolicy, OneDDiagnosticsContext, SingleConstructGuardReconcileInput,
    SurfaceCysEval, reconcile_single_construct_structural_guards_core,
};
use crate::diagnostics::multimer::{
    ChainCofactorAuditState, ChainCofactorEvidenceInput, CofactorTemplateAuthority,
    emit_complex_cofactor_diagnostics,
};
use crate::diagnostics::{
    AuditConflictCode, AuditObservationCode, AuditSkippedCode, AuditedSlice, DiagnosticSink,
    PvTopoLeaderEvidence, TopoAuditSkipState, VepAuditSkipState, emit_slice_diagnostics,
};
use crate::dto::{AuditPolicyContext, ConstructAuditQuery, ConstructNoveltyStatus};
use crate::fasta_input::{RawToExpressedCoordMap, parse_audit_chains_tolerant};
use crate::projection::AtomConstructProjection;
use crate::structural_model::{
    ChainStructuralModel, Domain3dModality, DomainResidueMap, DomainTopologySpan,
    ExcisedDisulfidePartnerEntry, ProjectedDomain3d, TemplateHoloOverlapOutcome,
};
use crate::surface_and_rescue::{AfdbDisorderTrack, evaluate_nmr_afdb_idp_crosscheck};
use crate::tests::fixtures::{
    build_synthetic_precomputed_3d, cpos, cspan, default_surface_audit, derive_test_biology_class,
    make_minimal_chain_dto, open_sto_p3d_vault_unwarmed, parse_res,
};
use crate::tests::{TestDiagCode, TestDiagnosticItem, flatten_check_emissions};
use crate::{DiagnosticActionKind, VaultAuditExt};
use proptest::prelude::*;
use pvault_3d::BrokenDisulfideCause;
use pvault_core::biophysics::pvtopo::{PvTopoSortingSignal, TopoSortingKind};
use pvault_core::biophysics::{
    BayesianDecisionTier, ConstructCompartmentIntent, EvidenceTrail, ExpressionHost,
    NtermEvidenceSource, TmHelixPosterior,
};
use pvault_core::epistasis::{
    BatchRankingMode, BatchStruct3dStatus, ConstructFitnessSummary, EffectClassStructuralGuards,
    FitnessSource, MutationalEffectClass, ParentAnchoredAxisScores, PerResidue3dSiteTrack,
    Residue3dSiteEntry, ResidueBurialClass, ResidueDsspClass, ScoredBatchEntrySpec, Site1dFlags,
    UnscoredBatchEntrySpec, scored_batch_rank_entry, unscored_batch_rank_entry,
};
use pvault_core::types::{Construct, Residue, StructureSource};
use std::sync::Arc;

fn emit_slice_with_one_d_and_bayes(
    chain: &crate::dto::ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    host: Option<ExpressionHost>,
    stoichiometry: ComplexStoichiometryKind,
    bayesian_evidence: &ChainBayesianEvidence,
    pvtopo_leader_evidence: PvTopoLeaderEvidence,
) -> Vec<TestDiagnosticItem> {
    let coord_map = RawToExpressedCoordMap::identity(chain.seq_len);
    let mut policy = AuditPolicyContext::for_intent(intent);
    policy.host = host;
    let emissions = emit_slice_diagnostics(&AuditedSlice {
        chain,
        vault_depth: crate::chain_eval::VaultDepthClass::CuratedReference,
        chain_kind: EvaluatedChainKind::FullProtein,
        policy,
        stoichiometry,
        buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask::EMPTY,
        mature_charge_input: None,
        disulfide_redox: crate::chain_eval::outcomes::DisulfideRedoxAuthority::No3dSurface,
        suite: AuditSuiteRequest::default(),
        biology: derive_test_biology_class(chain),
        one_d_ctx: OneDDiagnosticsContext::default(),
        tm_spans: &[],
        liability_motifs: &[],
        selenocysteine_positions: &[],
        pyrrolysine_positions: &[],
        coord_map: &coord_map,
        parent_domain_slice_span: None,
        bayesian_evidence: *bayesian_evidence,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        surface_cys_eval: &SurfaceCysEval::Skipped,
        domain_completeness: DomainCompleteness::Complete,
        severed_pfam_domain_label: None,
        membrane_zero_tm_policy: MembraneZeroTmPolicy::ConflictSwitchToCytosolic,
        vep_skip: VepAuditSkipState::ActiveOrNotApplicable,
        topo_skip: TopoAuditSkipState::ActiveOrNotApplicable,
        pvtopo_leader_evidence,
        has_resolved_3d_template: false,
        effective_vep_len: u16::try_from(chain.seq_len).unwrap_or(u16::MAX),
        vep_model_label: None,
        nmr_afdb_idp_summary: None,
        c_term_kdel_motif: None,
        excised_active_sites: &[],
    })
    .into_emissions();
    flatten_check_emissions(&emissions, std::slice::from_ref(chain))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// `INV-W13-TM-POSTERIOR-SSOT-1` + `INV-W1-PVTOPO-TM-AUTHORITY-3`: `TM_IN_CYTOSOLIC` and
    /// `TM_ANCHOR_IN_SECRETED` MUST NEVER fire when `TmHelixPosterior` is `< 0.50`, non-finite,
    /// `ConfidentNegative`, or heuristic `Unlikely`, while true `>= 0.50` TMs still fire AND any
    /// withheld TM conflict on `tm_helices >= 1` emits an explicit `TOPOLOGY_CHECK_SKIPPED`
    /// witness (zero silent drop).
    #[test]
    fn prop_w13_tm_conflict_never_fires_below_half_or_abstained(
        p_raw in prop_oneof![
            0.0_f32..0.499_9_f32,
            Just(0.044_f32),
            Just(0.000_09_f32),
            Just(0.50_f32),
            0.501_f32..=1.0_f32,
            Just(f32::NAN),
            Just(f32::INFINITY),
        ],
        tier_idx in 0u8..3u8,
        verdict_idx in 0u8..3u8,
        is_secreted in any::<bool>(),
    ) {
        let tier = match tier_idx {
            0 => BayesianDecisionTier::ConfidentNegative,
            1 => BayesianDecisionTier::AmbiguousAbstain,
            _ => BayesianDecisionTier::ConfidentPositive,
        };
        let heuristic_verdict = match verdict_idx {
            0 => pvault_core::biophysics::HeuristicDecisionVerdict::Unlikely,
            1 => pvault_core::biophysics::HeuristicDecisionVerdict::Indeterminate,
            _ => pvault_core::biophysics::HeuristicDecisionVerdict::Likely,
        };
        let calibrated = if p_raw.is_finite() {
            pvault_core::biophysics::CalibratedPosterior::from_precalibrated_prob(
                f64::from(p_raw),
                false,
            )
        } else {
            pvault_core::biophysics::CalibratedPosterior::Abstained
        };
        let post = TmHelixPosterior {
            p_tm: p_raw,
            log_odds: if p_raw.is_finite() { p_raw - 0.5 } else { f32::NAN },
            calibrated,
            tier,
            heuristic_verdict,
            evidence_terms: EvidenceTrail::new(),
        };
        let admitted = tm_helix_posterior_passes_admission(&post);
        if !p_raw.is_finite()
            || p_raw < 0.50
            || tier == BayesianDecisionTier::ConfidentNegative
            || heuristic_verdict == pvault_core::biophysics::HeuristicDecisionVerdict::Unlikely
        {
            prop_assert!(!admitted);
        } else {
            prop_assert!(admitted);
        }

        let seq = parse_res(&"ACDEFGHIKLMNPQRSTVWY".repeat(4));
        let mut chain = make_minimal_chain_dto(&seq);
        chain.tm_helices = 1;
        let intent = if is_secreted {
            ConstructCompartmentIntent::Secreted
        } else {
            ConstructCompartmentIntent::Cytosolic
        };
        let flat = emit_slice_with_one_d_and_bayes(
            &chain,
            intent,
            None,
            ComplexStoichiometryKind::Monomer,
            &ChainBayesianEvidence {
                nterm_topology: None,
                topology_predictor_source: NtermEvidenceSource::Pvtopo05,
                strongest_tm_helix: Some(post),
            },
            PvTopoLeaderEvidence::EvaluatedNoNonSecSpiLeader,
        );
        let target_code = if is_secreted {
            TestDiagCode::Conflict(AuditConflictCode::TmAnchorInSecreted)
        } else {
            TestDiagCode::Conflict(AuditConflictCode::TmInCytosolic)
        };
        let fired = flat.iter().any(|d| d.code == target_code);
        prop_assert_eq!(fired, admitted);
        if !admitted {
            prop_assert!(
                flat.iter().any(|d| d.code == TestDiagCode::Skipped(AuditSkippedCode::TopologyCheckSkipped)),
                "withheld TM conflict on tm_helices=1 MUST emit TopologyCheckSkipped witness (zero silent drop)"
            );
        }
    }

    /// `INV-W13-TEMPLATE-HOLO-OVERLAP-3` (`A3`): `TruncatedHoloTemplate` is entered strictly iff
    /// `!has_annotations && !has_excised_active_sites && holo_overlap == NonOverlappingTruncated`;
    /// `OverlappingVettedOut` (`HSA 1N5U_A`) NEVER claims ligands did not overlap the construct.
    #[test]
    fn prop_w13_template_holo_overlap_3state_partition(
        has_annotations in any::<bool>(),
        has_excised in any::<bool>(),
        overlap_idx in 0u8..3u8,
        high_res_apo in any::<bool>(),
    ) {
        let holo_overlap = match overlap_idx {
            0 => TemplateHoloOverlapOutcome::None,
            1 => TemplateHoloOverlapOutcome::NonOverlappingTruncated,
            _ => TemplateHoloOverlapOutcome::OverlappingVettedOut,
        };
        let template_authority = if high_res_apo {
            CofactorTemplateAuthority::ExperimentalHighResApo
        } else {
            CofactorTemplateAuthority::PredictedOrNo3d
        };
        let state = ChainCofactorAuditState::from_evidence(ChainCofactorEvidenceInput {
            surface_state: if has_annotations {
                crate::diagnostics::multimer::ObservedCofactorSurfaceState::BiologicalAnnotated
            } else {
                crate::diagnostics::multimer::ObservedCofactorSurfaceState::None
            },
            has_excised_active_sites: has_excised,
            has_ligand_contact_disruptions: false,
            holo_overlap,
            template_authority,
            pocket_occupancy: crate::structural_model::PocketOccupancyAuthority::ApoUnoccupied,
        });
        let expect_truncated = !has_annotations
            && !has_excised
            && holo_overlap == TemplateHoloOverlapOutcome::NonOverlappingTruncated;
        prop_assert_eq!(state == ChainCofactorAuditState::TruncatedHoloTemplate, expect_truncated);
        if holo_overlap == TemplateHoloOverlapOutcome::OverlappingVettedOut {
            prop_assert_ne!(state, ChainCofactorAuditState::TruncatedHoloTemplate);
        }
    }

    /// `INV-W13-OUTSIDE-PRIMARY-3D-5` (`A5`): strict `BatchStruct3dStatus` precedence
    /// `CovalentPtmGap > UnmodeledBackboneGap > OutsidePrimary3dDomain > TemplateMismatchAbstained > None`,
    /// with `OutsidePrimary3dDomain` strictly disjoint from `UnmodeledBackboneGap`.
    #[test]
    fn prop_w13_outside_primary_3d_domain_precedence_and_disjointness(
        has_ptm in any::<bool>(),
        has_unmodeled in any::<bool>(),
        has_outside_primary in any::<bool>(),
        has_mismatch in any::<bool>(),
    ) {
        let mut guards = EffectClassStructuralGuards::EMPTY;
        if has_ptm {
            guards = guards.with_covalent_ptm_gap();
        }
        let unmodeled_3d_sites = if has_unmodeled {
            vec![cpos(72)]
        } else {
            Vec::new()
        };
        let site_annotation = pvault_core::epistasis::BatchSiteAnnotation {
            site: Some("surf,H".to_owned()),
            guards,
        };
        let scored = scored_batch_rank_entry(ScoredBatchEntrySpec {
            construct_idx: 0,
            construct_label: "L344R".to_owned(),
            ranking_mode: BatchRankingMode::ParentAnchored,
            mutated_sites: 1,
            scored_edit_count: 1,
            scores: ParentAnchoredAxisScores {
                evo_delta_e: Some(-4.2),
                delta_e_epistatic: Some(0.0),
                delta_e_epi_struct3d: None,
                delta_e_epi_evo: None,
                struct3d_delta_e: None,
                composite_score: Some(-4.2),
            },
            ultraconserved_violations: 0,
            effect_class: Some(MutationalEffectClass::EvolutionarilyIntolerant),
            unscored_positions: Vec::new(),
            primary_edit: None,
            disulfide_break_site: None,
            disulfide_break_individual_score: None,
            site_annotation: site_annotation.clone(),
            delta_mass_da: None,
            unmodeled_3d_sites: unmodeled_3d_sites.clone(),
            has_outside_primary_3d_domain: has_outside_primary,
            has_template_mismatch_abstained: has_mismatch,
        });
        let unscored = unscored_batch_rank_entry(UnscoredBatchEntrySpec {
            construct_idx: 0,
            construct_label: "L344R".to_owned(),
            status: pvault_core::epistasis::BatchVariantStatus::UnscoredOutsideCoverage,
            mutated_sites: 1,
            ultraconserved_violations: 0,
            unscored_positions: vec![cpos(344)],
            delta_mass_da: None,
            unmodeled_3d_sites,
            has_outside_primary_3d_domain: has_outside_primary,
            has_template_mismatch_abstained: has_mismatch,
            site_annotation,
        });
        let expected = if has_ptm {
            Some(BatchStruct3dStatus::CovalentPtmGap)
        } else if has_unmodeled {
            Some(BatchStruct3dStatus::UnmodeledBackboneGap)
        } else if has_outside_primary {
            Some(BatchStruct3dStatus::OutsidePrimary3dDomain)
        } else if has_mismatch {
            Some(BatchStruct3dStatus::TemplateMismatchAbstained)
        } else {
            None
        };
        prop_assert_eq!(scored.struct3d_status, expected);
        prop_assert_eq!(unscored.struct3d_status, expected);
    }
}

#[test]
fn wave13_a2_cytosolic_tat_and_sec_spii_emit_strip_signal_conflict_and_preserve_controls() {
    let seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(3));
    let chain = make_minimal_chain_dto(&seq);

    for (kind, cleav, label) in [
        (TopoSortingKind::Tat, 39u16, "Tat"),
        (TopoSortingKind::SecSpii, 20u16, "Sec/SPII"),
    ] {
        let flat = emit_slice_with_one_d_and_bayes(
            &chain,
            ConstructCompartmentIntent::Cytosolic,
            Some(ExpressionHost::EColi),
            ComplexStoichiometryKind::Monomer,
            &ChainBayesianEvidence::default(),
            PvTopoLeaderEvidence::EvaluatedNonSecSpiLeader {
                signal: PvTopoSortingSignal {
                    kind,
                    cleavage_end0: cleav,
                },
                posterior: 0.91,
            },
        );
        let sp_conf = flat
            .iter()
            .find(|d| d.code == TestDiagCode::Conflict(AuditConflictCode::SignalPeptideInCytosolic))
            .unwrap_or_else(|| {
                panic!("expected SIGNAL_PEPTIDE_IN_CYTOSOLIC for {label}: {flat:?}")
            });
        assert_eq!(sp_conf.action_kind, Some(DiagnosticActionKind::StripSignal));
        assert_eq!(sp_conf.span, Some(cspan(1, cleav)));
        assert!(sp_conf.message.contains(label), "{}", sp_conf.message);
        assert!(
            !flat
                .iter()
                .any(|d| d.code == TestDiagCode::Skipped(AuditSkippedCode::NonSecSpiLeaderSkipped)),
            "cytosolic bacterial leader conflict must not also emit NON_SEC_SPI_LEADER_SKIPPED"
        );

        let low_p = emit_slice_with_one_d_and_bayes(
            &chain,
            ConstructCompartmentIntent::Cytosolic,
            Some(ExpressionHost::EColi),
            ComplexStoichiometryKind::Monomer,
            &ChainBayesianEvidence::default(),
            PvTopoLeaderEvidence::EvaluatedNonSecSpiLeader {
                signal: PvTopoSortingSignal {
                    kind,
                    cleavage_end0: cleav,
                },
                posterior: 0.42,
            },
        );
        assert!(
            !low_p.iter().any(|d| {
                d.code == TestDiagCode::Conflict(AuditConflictCode::SignalPeptideInCytosolic)
            }),
            "sub-0.50 {label} leader must not emit SIGNAL_PEPTIDE_IN_CYTOSOLIC"
        );
    }
}

#[test]
fn wave13_a2_non_cytosolic_bacterial_and_organelle_leaders_preserve_skipped_controls() {
    let seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(3));
    let chain = make_minimal_chain_dto(&seq);
    for (kind, cleav, label) in [
        (TopoSortingKind::Tat, 39u16, "Tat"),
        (TopoSortingKind::SecSpii, 20u16, "Sec/SPII"),
    ] {
        for intent in [
            ConstructCompartmentIntent::Secreted,
            ConstructCompartmentIntent::Membrane,
        ] {
            let non_cyto = emit_slice_with_one_d_and_bayes(
                &chain,
                intent,
                Some(ExpressionHost::EColi),
                ComplexStoichiometryKind::Monomer,
                &ChainBayesianEvidence::default(),
                PvTopoLeaderEvidence::EvaluatedNonSecSpiLeader {
                    signal: PvTopoSortingSignal {
                        kind,
                        cleavage_end0: cleav,
                    },
                    posterior: 0.91,
                },
            );
            assert!(
                non_cyto.iter().any(|d| {
                    d.code == TestDiagCode::Skipped(AuditSkippedCode::NonSecSpiLeaderSkipped)
                }),
                "{label} under {intent:?} must retain NON_SEC_SPI_LEADER_SKIPPED"
            );
            assert!(
                !non_cyto.iter().any(|d| {
                    d.code == TestDiagCode::Conflict(AuditConflictCode::SignalPeptideInCytosolic)
                }),
                "{label} under {intent:?} must never emit SIGNAL_PEPTIDE_IN_CYTOSOLIC"
            );
        }
    }

    for kind in [TopoSortingKind::Mtp, TopoSortingKind::Ctp] {
        let org = emit_slice_with_one_d_and_bayes(
            &chain,
            ConstructCompartmentIntent::Cytosolic,
            Some(ExpressionHost::Mammalian),
            ComplexStoichiometryKind::Monomer,
            &ChainBayesianEvidence::default(),
            PvTopoLeaderEvidence::EvaluatedNonSecSpiLeader {
                signal: PvTopoSortingSignal {
                    kind,
                    cleavage_end0: 25,
                },
                posterior: 0.95,
            },
        );
        assert!(
            !org.iter().any(|d| {
                d.code == TestDiagCode::Conflict(AuditConflictCode::SignalPeptideInCytosolic)
            }),
            "{kind:?} must never trigger bacterial SIGNAL_PEPTIDE_IN_CYTOSOLIC"
        );
        assert!(
            org.iter().any(|d| {
                d.code
                    == TestDiagCode::Conflict(AuditConflictCode::OrganelleTransitPeptideInCytosolic)
            }),
            "{kind:?} under Cytosolic must emit ORGANELLE_TRANSIT_PEPTIDE_IN_CYTOSOLIC"
        );
        assert!(
            !org.iter().any(|d| {
                d.code == TestDiagCode::Skipped(AuditSkippedCode::NonSecSpiLeaderSkipped)
            }),
            "{kind:?} cytosolic hard conflict must suppress contradictory NON_SEC_SPI_LEADER_SKIPPED"
        );
    }
}

#[test]
fn wave13_a3_and_a4_holo_overlap_multimer_host_parity_and_a12_edge_cases() {
    assert_eq!(core::mem::size_of::<TemplateHoloOverlapOutcome>(), 1);
    assert_eq!(
        core::mem::size_of::<Option<TemplateHoloOverlapOutcome>>(),
        1
    );

    let state_hsa = ChainCofactorAuditState::from_evidence(ChainCofactorEvidenceInput {
        surface_state: crate::diagnostics::multimer::ObservedCofactorSurfaceState::None,
        has_excised_active_sites: false,
        has_ligand_contact_disruptions: false,
        holo_overlap: TemplateHoloOverlapOutcome::OverlappingVettedOut,
        template_authority: CofactorTemplateAuthority::ExperimentalHighResApo,
        pocket_occupancy: crate::structural_model::PocketOccupancyAuthority::ApoUnoccupied,
    });
    assert_eq!(state_hsa, ChainCofactorAuditState::ExperimentalHighResApo);

    let seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(3));
    let chain = make_minimal_chain_dto(&seq);
    let mut sink = DiagnosticSink::new();
    emit_complex_cofactor_diagnostics(&[], &[(1, state_hsa)], &mut sink);
    let flat = flatten_check_emissions(&sink.into_emissions(), std::slice::from_ref(&chain));
    let skip = flat
        .iter()
        .find(|d| d.code == TestDiagCode::Skipped(AuditSkippedCode::CofactorCheckSkipped))
        .expect("COFACTOR_CHECK_SKIPPED");
    assert!(
        !skip
            .message
            .contains("did not overlap the modeled construct"),
        "HSA vetted-out ligands must never claim non-overlap: {}",
        skip.message
    );

    // A4: Monomer vs. multimer HOST_COMPATIBILITY_SKIPPED parity on EPO-like native SP + partner.
    let epo_like = "MGVHECPAWLWLLLSLLSLPLGLPVLGAPPRLICDSRVLERYLLEAKEAENITTGCAEHCSLNENITVPDTKVNFYAWKRMEVGQQAVEVWQGLALLSEAVLRGQALLVNSSQPWEPLQLHVDKAVSGLRSLTTLLRALGAQKEAISPPDAASAAPLRTITADTFRKLFRVYSNFLRGKLKLYTGEACRTGDR";
    let partner = "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLKGGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKVVDVLDSIKTKGKSADFTNFDPRGLLPESLDYWTYPGSLTTPP";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID TinyFam\nEPO_1 {epo_like}\n//\n");
    let vault = open_sto_p3d_vault_unwarmed(&sto, Vec::new());
    let mut q_mono = ConstructAuditQuery::new(epo_like);
    q_mono.intent = ConstructCompartmentIntent::Secreted;
    q_mono.host = Some(ExpressionHost::Mammalian);
    let rep_mono = vault.service.audit_construct(&q_mono).expect("mono");

    let multi_fasta = format!(">EPO\n{epo_like}\n>CA2\n{partner}\n");
    let mut q_multi = ConstructAuditQuery::new(&multi_fasta);
    q_multi.intent = ConstructCompartmentIntent::Secreted;
    q_multi.host = Some(ExpressionHost::Mammalian);
    let rep_multi = vault.service.audit_construct(&q_multi).expect("multi");

    assert_eq!(
        rep_mono.audit_checks.leader_and_host,
        AuditCheckStatus::Partial
    );
    assert_eq!(
        rep_multi.audit_checks.leader_and_host,
        AuditCheckStatus::Partial
    );
    let mono_skip = rep_mono
        .skipped
        .iter()
        .find(|s| s.code == AuditSkippedCode::NativeLeaderHostUnmodeled && s.chain_id == Some(1))
        .expect("mono NATIVE_LEADER_HOST_UNMODELED");
    let multi_skip = rep_multi
        .skipped
        .iter()
        .find(|s| s.code == AuditSkippedCode::NativeLeaderHostUnmodeled && s.chain_id == Some(1))
        .expect("multi NATIVE_LEADER_HOST_UNMODELED");
    assert_eq!(mono_skip.reason, multi_skip.reason);
    assert!(
        mono_skip.reason.contains("HSA"),
        "canonical leader list must mention HSA: {}",
        mono_skip.reason
    );

    // A12: Ambiguous B/Z/J/X omits gravy/aliphatic_index/max_hydro_19; short 24-aa HSA SP does
    // not report NovelMonomer.
    let ambig_seq = format!("MKTAYIAKQRB{}", "QISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(2));
    let mut q_ambig = ConstructAuditQuery::new(&ambig_seq);
    q_ambig.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_ambig = vault.service.audit_construct(&q_ambig).expect("ambig");
    assert_eq!(rep_ambig.chains[0].gravy, None);
    assert_eq!(rep_ambig.chains[0].aliphatic_index, None);
    assert_eq!(rep_ambig.chains[0].max_hydro_19, None);

    let mut q_short = ConstructAuditQuery::new("MKWVTFISLLFLFSSAYSRGVFRR");
    q_short.intent = ConstructCompartmentIntent::Secreted;
    q_short.host = Some(ExpressionHost::Mammalian);
    let rep_short = vault.service.audit_construct(&q_short).expect("short");
    assert_ne!(
        rep_short.novelty_status,
        ConstructNoveltyStatus::NovelMonomer
    );
}

#[test]
fn wave13_a5_and_a6_single_construct_secondary_domain_and_parent_fitness_3d_parity() {
    assert_eq!(core::mem::size_of::<BatchStruct3dStatus>(), 1);
    assert_eq!(core::mem::size_of::<Option<BatchStruct3dStatus>>(), 1);
    assert_eq!(
        BatchStruct3dStatus::OutsidePrimary3dDomain.as_str(),
        "outside_primary_3d_domain"
    );
    assert_eq!(
        serde_json::to_string(&BatchStruct3dStatus::OutsidePrimary3dDomain).expect("ser"),
        "\"outside_primary_3d_domain\""
    );

    let parent = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(2));
    let mut mut_secondary = parent.clone();
    mut_secondary[60] = Residue::W;
    assert_ne!(mut_secondary[60], parent[60]);
    let mut track = PerResidue3dSiteTrack::empty(parent.len());
    track.entries[60] = Residue3dSiteEntry {
        burial: Some(ResidueBurialClass::Surface),
        dssp: Some(ResidueDsspClass::Helix),
        flags: Site1dFlags::EMPTY,
        interface_dist_tenths: 61,
        ..Residue3dSiteEntry::default()
    };
    assert!(track.has_modeled_3d_at_0based(60));
    assert!(!track.has_modeled_3d_at_0based(10));

    let mut sum_sec = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_total: -4.8,
        struct3d_delta_e: None,
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        effect_class: Some(MutationalEffectClass::MsaDisfavoredUnmodeled3d),
        ..Default::default()
    };
    let mut verd_sec = FitnessVerdict::DeleteriousWarning;
    reconcile_single_construct_structural_guards_core(
        &SingleConstructGuardReconcileInput {
            expressed: &mut_secondary,
            parent: &parent,
            site_track: &track,
            domains: &[],
            parent_fitness_3d: None,
            p3d_reader: None,
            redox_ctx: SecretoryRedoxContext::ReducingIntracellular,
            unblended_msa_total: Some(-4.8),
            stage2_guards: EffectClassStructuralGuards::UNMODELED_3D_GAP,
        },
        &mut sum_sec,
        &mut verd_sec,
    );
    assert_eq!(
        sum_sec.effect_class,
        Some(MutationalEffectClass::EvolutionarilyIntolerant),
        "secondary-domain crystal site must not stay MsaDisfavoredUnmodeled3d"
    );

    let mut mut_idr = parent.clone();
    mut_idr[10] = Residue::W;
    assert_ne!(mut_idr[10], parent[10]);
    let mut sum_idr = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_total: -4.8,
        struct3d_delta_e: None,
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        effect_class: Some(MutationalEffectClass::MsaDisfavoredUnmodeled3d),
        ..Default::default()
    };
    let mut verd_idr = FitnessVerdict::DeleteriousWarning;
    reconcile_single_construct_structural_guards_core(
        &SingleConstructGuardReconcileInput {
            expressed: &mut_idr,
            parent: &parent,
            site_track: &track,
            domains: &[],
            parent_fitness_3d: None,
            p3d_reader: None,
            redox_ctx: SecretoryRedoxContext::ReducingIntracellular,
            unblended_msa_total: Some(-4.8),
            stage2_guards: EffectClassStructuralGuards::UNMODELED_3D_GAP,
        },
        &mut sum_idr,
        &mut verd_idr,
    );
    assert_eq!(
        sum_idr.effect_class,
        Some(MutationalEffectClass::MsaDisfavoredUnmodeled3d),
        "true unmodeled IDR site must keep MsaDisfavoredUnmodeled3d"
    );
}

#[test]
fn wave13_a6_parent_fitness_3d_disulfide_guard_triggers_without_domains() {
    let mut ss_parent = vec![Residue::A; 40];
    ss_parent[10] = Residue::C;
    ss_parent[20] = Residue::C;
    let mut ss_atoms = pvault_3d::nerf::synthesize_ideal_backbone(
        &ss_parent,
        &vec![(-1.0_f32, -0.8_f32, std::f32::consts::PI); 40],
    );
    ss_atoms[10].ca = [0.0, 0.0, 0.0];
    ss_atoms[10].cb = [1.5, 0.0, 0.0];
    ss_atoms[20].ca = [5.2, 0.0, 0.0];
    ss_atoms[20].cb = [3.7, 0.0, 0.0];
    let ss_tpl = build_synthetic_precomputed_3d(&ss_parent, ss_atoms, None);
    let mut ss_mut = ss_parent.clone();
    ss_mut[10] = Residue::A;
    let mut sum_ss = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_total: -0.2,
        struct3d_delta_e: Some(0.1),
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        effect_class: Some(MutationalEffectClass::NearlyNeutral),
        ..Default::default()
    };
    let mut verd_ss = FitnessVerdict::NeutralOrBeneficial;
    reconcile_single_construct_structural_guards_core(
        &SingleConstructGuardReconcileInput {
            expressed: &ss_mut,
            parent: &ss_parent,
            site_track: &PerResidue3dSiteTrack::empty(40),
            domains: &[],
            parent_fitness_3d: Some(&ss_tpl),
            p3d_reader: None,
            redox_ctx: SecretoryRedoxContext::OxidizingSecretory,
            unblended_msa_total: Some(-0.2),
            stage2_guards: EffectClassStructuralGuards::EMPTY,
        },
        &mut sum_ss,
        &mut verd_ss,
    );
    assert_eq!(
        sum_ss.effect_class,
        Some(MutationalEffectClass::Destabilizing3d),
        "parent_fitness_3d disulfide knockout must lock even when domains is empty"
    );
}

#[test]
fn wave13_a8_and_a9_excised_coord_frame_and_non_iupac_spans() {
    let mut model = ChainStructuralModel {
        excised_disulfide_partners: vec![ExcisedDisulfidePartnerEntry {
            construct_cys_1based: cpos(121),
            construct_partner_pos1: Some(cpos(75)),
            template_partner_atom_1based: 52,
            template_accession: "1LHY_A".to_owned(),
            cause: BrokenDisulfideCause::MutatedToNonCys,
            mutant_residue: Some(Residue::A),
        }],
        ..ChainStructuralModel::default()
    };
    model.rebase_construct_positions(10, 300);
    assert_eq!(
        model.excised_disulfide_partners[0].construct_cys_1based,
        cpos(131)
    );
    assert_eq!(
        model.excised_disulfide_partners[0].construct_partner_pos1,
        Some(cpos(85))
    );

    let seq = parse_res(&format!("M{}C{}", "A".repeat(120), "V".repeat(40)));
    let mut chain = make_minimal_chain_dto(&seq);
    chain.surface_audit = Some(crate::dto::ChainSurfaceAuditDto {
        folded_surface_residues_count: 162,
        ..default_surface_audit()
    });
    let mut surface_cys = SurfaceCysEval::from_surface_audit(
        chain.surface_audit.as_ref(),
        ConstructCompartmentIntent::Secreted,
        &[],
    );
    if let SurfaceCysEval::Audited {
        excised_disulfide_partners,
        ..
    } = &mut surface_cys
    {
        *excised_disulfide_partners = vec![ExcisedDisulfidePartnerEntry {
            construct_cys_1based: cpos(121),
            construct_partner_pos1: Some(cpos(75)),
            template_partner_atom_1based: 52,
            template_accession: "1LHY_A".to_owned(),
            cause: BrokenDisulfideCause::MutatedToNonCys,
            mutant_residue: Some(Residue::A),
        }];
    }
    let coord_map = RawToExpressedCoordMap::identity(chain.seq_len);
    let emissions = emit_slice_diagnostics(&AuditedSlice {
        chain: &chain,
        vault_depth: crate::chain_eval::VaultDepthClass::CuratedReference,
        chain_kind: EvaluatedChainKind::FullProtein,
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        stoichiometry: ComplexStoichiometryKind::Monomer,
        buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask::EMPTY,
        mature_charge_input: None,
        disulfide_redox: crate::chain_eval::outcomes::DisulfideRedoxAuthority::No3dSurface,
        suite: AuditSuiteRequest::default(),
        biology: derive_test_biology_class(&chain),
        one_d_ctx: OneDDiagnosticsContext::default(),
        tm_spans: &[],
        liability_motifs: &[],
        selenocysteine_positions: &[],
        pyrrolysine_positions: &[],
        coord_map: &coord_map,
        parent_domain_slice_span: None,
        bayesian_evidence: ChainBayesianEvidence::default(),
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        surface_cys_eval: &surface_cys,
        domain_completeness: DomainCompleteness::Complete,
        severed_pfam_domain_label: None,
        membrane_zero_tm_policy: MembraneZeroTmPolicy::ConflictSwitchToCytosolic,
        vep_skip: VepAuditSkipState::ActiveOrNotApplicable,
        topo_skip: TopoAuditSkipState::ActiveOrNotApplicable,
        pvtopo_leader_evidence: PvTopoLeaderEvidence::Unavailable,
        has_resolved_3d_template: true,
        effective_vep_len: u16::try_from(chain.seq_len).unwrap_or(u16::MAX),
        vep_model_label: None,
        nmr_afdb_idp_summary: None,
        c_term_kdel_motif: None,
        excised_active_sites: &[],
    })
    .into_emissions();
    let flat = flatten_check_emissions(&emissions, std::slice::from_ref(&chain));
    let exc_msg = &flat
        .iter()
        .find(|d| d.code == TestDiagCode::Conflict(AuditConflictCode::ExcisedDisulfidePartner))
        .expect("EXCISED_DISULFIDE_PARTNER")
        .message;
    assert!(
        exc_msg.contains(
            "Cys121 (native partner construct Cys75 [template Cys52 in 1LHY_A] mutated to A)"
        ),
        "expected construct-first coordinates in EXCISED_DISULFIDE_PARTNER, got: {exc_msg}"
    );
}

#[test]
fn wave13_a9_non_iupac_stripped_spans_match_contiguous_runs_and_clamp_tail() {
    let dirty = parse_audit_chains_tolerant(">dirty\nMKTAYIAKQR123QISFVKSHFSRQ");
    let stripped = dirty
        .observations
        .iter()
        .find(|o| o.code == AuditObservationCode::NonIupacCharactersStripped)
        .expect("NON_IUPAC_CHARACTERS_STRIPPED");
    assert_eq!(stripped.spans, vec![cspan(11, 13)]);
    assert!(
        stripped.message.contains("11, 12, 13"),
        "{}",
        stripped.message
    );

    let tail_dirty = parse_audit_chains_tolerant(">tail\nMKTAYIAKQR123");
    let tail_obs = tail_dirty
        .observations
        .iter()
        .find(|o| o.code == AuditObservationCode::NonIupacCharactersStripped)
        .expect("tail obs");
    assert_eq!(tail_obs.spans, vec![cspan(10, 10)]);
    assert!(
        tail_obs
            .message
            .contains("raw input position(s) 11, 12, 13")
            && tail_obs.message.contains("expressed-sequence anchor(s)"),
        "expected raw-vs-expressed anchor framing, got: {}",
        tail_obs.message
    );

    // Nearby stripped runs separated by fewer residues than Run 1's length merge into strictly
    // disjoint sorted spans (never emitting overlapping [11..=13], [12..=13]).
    let nearby = parse_audit_chains_tolerant(">nearby\nMKTAYIAKQR123Q456VS");
    let nearby_obs = nearby
        .observations
        .iter()
        .find(|o| o.code == AuditObservationCode::NonIupacCharactersStripped)
        .expect("nearby obs");
    assert!(
        nearby_obs
            .spans
            .windows(2)
            .all(|w| w[0].end_1based() < w[1].start_1based()),
        "merged stripped spans must be strictly sorted and disjoint: {:?}",
        nearby_obs.spans
    );
    assert_eq!(nearby_obs.spans, vec![cspan(11, 13)]);
}

#[test]
fn wave13_r1_tm_non_finite_fail_closed_and_insertion_context_ssot() {
    use crate::chain_eval::PrecomputedChainSpine;
    use crate::chain_eval::spine::{
        apply_3d_tm_corroboration_and_globular_filter, resolve_tm_insertion_context,
    };
    use crate::linkers_orthologs::PreDomakPdomResult;
    use pvault_core::biophysics::{
        BiophysicsSummaryDto, SignalPeptideOverride, SolubleCoreCropDto, Tm3dSlabEvidence,
        TmHelixDomainContext, TmInsertionContext, TopologySpanDto, TopologySpanKind,
        compute_soluble_core_crop,
    };
    use pvault_core::types::PolypeptideSlice;

    let mk_tm = |s: u16, e: u16, peak: f32| TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: cspan(s, e),
        peak_score: peak,
        provenance: None,
        heptad_stutters: None,
    };

    // 1. Finding 1: NaN peak_score MUST fail closed even inside a MultiPassCooperative bundle.
    let seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(3));
    let spine = PrecomputedChainSpine::empty_short_circuit(seq.len());
    let mut crop = SolubleCoreCropDto {
        recommended_span: Some(cspan(1, u16::try_from(seq.len()).expect("len"))),
        topology_spans: vec![
            mk_tm(10, 30, 3.0),
            mk_tm(45, 65, 3.0),
            mk_tm(80, 100, f32::NAN),
        ],
        ..compute_soluble_core_crop(PolypeptideSlice::full_length(&[]))
    };
    let mut bio = BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::full_length(&seq));
    bio.tm_helices = 3;
    let _ = apply_3d_tm_corroboration_and_globular_filter(
        PolypeptideSlice::full_length(&seq),
        ConstructCompartmentIntent::Cytosolic,
        SignalPeptideOverride::curated_flag(false),
        &PreDomakPdomResult::default(),
        &spine,
        &mut crop,
        &mut bio,
    );
    assert_eq!(
        bio.tm_helices, 2,
        "NaN peak_score TM span must fail closed even under MultiPassCooperative"
    );

    // 2. Finding 2a: Two 3D-disproved soluble helices (domain = None per INV-TM-3D-BURIAL-MUTEX)
    //    MUST NOT trigger MultiPassCooperative for a third weak unmodeled span.
    let disproved_spans = [mk_tm(10, 30, 2.0), mk_tm(40, 60, 2.0), mk_tm(80, 100, -0.3)];
    let disproved_slabs = [
        Tm3dSlabEvidence::DisprovedSolubleNonSlab,
        Tm3dSlabEvidence::DisprovedSolubleNonSlab,
        Tm3dSlabEvidence::Unmodeled,
    ];
    let no_doms = [TmHelixDomainContext::None; 3];
    assert_eq!(
        resolve_tm_insertion_context(
            &disproved_spans,
            &disproved_slabs,
            &no_doms,
            Some(&[false; 3])
        ),
        TmInsertionContext::Standalone,
        "DisprovedSolubleNonSlab helices must never boost weak spans into MultiPassCooperative"
    );

    // 3. Finding 2b: A 2-TM cooperative pair (1 RM-177 / primary anchor + 1 polar Hessa Fig. 4
    //    helix at ΔG = +0.5 kcal/mol, peak_score = -0.5) resolves MultiPassCooperative.
    let pair_spans = [mk_tm(10, 30, 2.0), mk_tm(50, 70, -0.5)];
    let pair_slabs = [Tm3dSlabEvidence::Unmodeled; 2];
    let pair_doms = [TmHelixDomainContext::None; 2];
    assert_eq!(
        resolve_tm_insertion_context(&pair_spans, &pair_slabs, &pair_doms, Some(&[true, false])),
        TmInsertionContext::MultiPassCooperative,
        "2-TM cooperative pair (1 RM-177 anchor + 1 polar helix) must resolve MultiPassCooperative"
    );
}

#[test]
fn wave13_b2_nmr_afdb_idp_crosscheck_paired_positive_and_disulfide_negative_controls() {
    let len = 110usize;
    let idp_seq = vec![Residue::A; len];
    let mut rod_atoms = pvault_3d::nerf::synthesize_ideal_backbone(
        &idp_seq,
        &vec![(-1.0_f32, -0.8_f32, std::f32::consts::PI); len],
    );
    for (i, a) in rod_atoms.iter_mut().enumerate() {
        let x = (i as f32) * 3.8;
        a.ca = [x, 0.0, 0.0];
        a.cb = [x, 1.5, 0.0];
    }
    let mut nmr_tpl_raw = build_synthetic_precomputed_3d(&idp_seq, rod_atoms.clone(), None);
    nmr_tpl_raw.resolved_3d.structure_source = Some(StructureSource::WwPdb);
    nmr_tpl_raw.resolved_3d.primary_accession = Some("1XQ8_A".to_owned());
    let nmr_tpl = Arc::new(nmr_tpl_raw);
    let nmr_dom = ProjectedDomain3d {
        topology: DomainTopologySpan::Contiguous(cspan(1, 110)),
        residue_map: DomainResidueMap::identity(len),
        template: Arc::clone(&nmr_tpl),
        projection: AtomConstructProjection::<Construct>::identity(len),
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::default(),
        vetted_metal_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContactsBuf::empty(),
        verified_cofactor_spans: Vec::new(),
        direct_fes_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse: Vec::new(),
        modality: Domain3dModality::ExperimentalNmr { heteromeric: false },
        sibling_apo_corroboration: crate::chain_eval::holo_propagate::SiblingApoCorroboration::None,
        exp_pdb_cofactor_census:
            crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary::default(),
    };
    let mut afdb_tpl = build_synthetic_precomputed_3d(&idp_seq, rod_atoms, None);
    afdb_tpl.resolved_3d.structure_source = Some(StructureSource::AfdbSwissProt);
    afdb_tpl.resolved_3d.ensemble.state0.quality_q = vec![35u8; len];
    let afdb_track = AfdbDisorderTrack {
        p3d: Arc::new(afdb_tpl),
        projection: AtomConstructProjection::<Construct>::identity(len),
    };

    let pos =
        evaluate_nmr_afdb_idp_crosscheck(std::slice::from_ref(&nmr_dom), Some(&afdb_track), len, 0);
    assert!(
        pos.is_some(),
        "monomeric NMR IDP with 0 disulfides and low AFDB pLDDT must fire"
    );

    let neg_ss =
        evaluate_nmr_afdb_idp_crosscheck(std::slice::from_ref(&nmr_dom), Some(&afdb_track), len, 3);
    assert!(
        neg_ss.is_none(),
        "disulfide-crosslinked NMR fold (>= 2 disulfides, e.g., P01308 2KQP_A) must NOT fire"
    );
}
