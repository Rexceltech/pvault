//! Wave 10 VEP UX, epistemic guardrails, SSOT cleanups, and property tests
//! (`INV-W10-1`..`INV-W10-11`).

use super::fixtures::{
    cspan, default_surface_audit, make_minimal_chain_dto, parse_res, summary_from_test_chain,
};
use crate::audit_ledger::{
    AuditCheckModality, AuditCheckStatus, AuditScope, EpistemicLedgerContext,
    conflict_ledger_modality, finalize_epistemic_ledger, skipped_ledger_modality,
};
use crate::chain_eval::biology::CompartmentHintFlags;
use crate::chain_eval::excised_active_site::is_holo_metal_site_ablated;
use crate::chain_eval::pvvep::count_ultraconserved_del_span_violations;
use crate::diagnostics::{
    AuditConflictCode, AuditObservationCode, AuditSkippedCode, DiagnosticSink, PvTopoLeaderEvidence,
};
use crate::dto::{
    AuditConflictDto, AuditObservationDto, AuditPolicyContext, ChainViabilityDto,
    ConstructAuditReportDto, ConstructNoveltyStatus, EvidenceCoverageDto, SkippedCheckDto,
};
use crate::multimer::{PdbNoveltyEvaluation, reconcile_post_stage2_novelty};
use crate::projection::AtomConstructProjection;
use crate::search_seed::ExactProbeScarHints;
use crate::terminal_arch::{SignalPeptideOrderStatus, TerminalArchitecture};
use crate::{AuditSvc, ComplexStoichiometryKind};
use pvault_core::biophysics::pvtopo::{PvTopoSortingSignal, TopoSortingKind};
use pvault_core::biophysics::{ConstructCompartmentIntent, ExpressionHost, NProteaseP1PrimeScar};
use pvault_core::epistasis::{
    BatchLeaderboardMeta, BatchRankingMode, BatchVariantStatus, ConstructBatchRankEntry,
    ConstructMutationEvent, FitnessSource, MutationalEffectClass,
};
use pvault_core::search::gapped_alignment_pct_id;
use pvault_core::types::{ConstructPos0, ModelAtomIdx0, PolymerGapRun, Residue};
use pvault_storage::backend::LocalMmapStorage;

fn make_gapped_projection_with_gap_runs(
    atoms_len: usize,
    construct_len: usize,
    pairs: &[(usize, usize)],
    gap_runs: Vec<PolymerGapRun>,
) -> AtomConstructProjection {
    let mut atom_to_construct = vec![None; atoms_len];
    let mut construct_to_atom = vec![None; construct_len];
    for &(q_idx, a_idx) in pairs {
        atom_to_construct[a_idx] = ConstructPos0::try_from_usize(q_idx);
        construct_to_atom[q_idx] = ModelAtomIdx0::try_from_usize(a_idx);
    }
    AtomConstructProjection {
        atom_to_construct,
        construct_to_atom,
        is_identity: false,
        template_gap_runs: gap_runs,
    }
}

proptest::proptest! {
    /// Property Test #2 (`INV-W10-4`): Any alignment with >= 1 internal gap (ins/del) strictly
    /// yields `pct_id_1d < 100`, while a 100%-identical WT construct aligned to a crystal with a
    /// `PolymerGapRun` missing-density loop retains `pct_id_1d == 100`; any excised active-site
    /// or disulfide-partner chain downgrades `AlreadySolved`.
    #[test]
    fn prop_gapped_pct_id_and_already_solved_exclusion(
        left_len in 10usize..=40,
        right_len in 10usize..=40,
        gap_len in 1usize..=8,
        is_deletion in proptest::bool::ANY,
    ) {
        let aligned = left_len + right_len;
        proptest::prop_assert!(gapped_alignment_pct_id(aligned, aligned + gap_len) < 100);
        proptest::prop_assert_eq!(gapped_alignment_pct_id(aligned, aligned), 100);

        let (atoms_len, construct_len, pairs) = if is_deletion {
            let mut p = Vec::with_capacity(aligned);
            for i in 0..left_len {
                p.push((i, i));
            }
            for i in 0..right_len {
                p.push((left_len + i, left_len + gap_len + i));
            }
            (aligned + gap_len, aligned, p)
        } else {
            let mut p = Vec::with_capacity(aligned);
            for i in 0..left_len {
                p.push((i, i));
            }
            for i in 0..right_len {
                p.push((left_len + gap_len + i, left_len + i));
            }
            (aligned, aligned + gap_len, p)
        };
        let tpl = vec![Residue::A; atoms_len];
        let qry = vec![Residue::A; construct_len];
        let proj = make_gapped_projection_with_gap_runs(atoms_len, construct_len, &pairs, Vec::new());
        let cov = proj.projected_identity_and_coverage(&tpl, &qry, 0);
        proptest::prop_assert!(
            cov.pct_id_1d < 100,
            "internal gap must strictly yield pct_id_1d < 100, got {}",
            cov.pct_id_1d
        );

        if !is_deletion {
            let crystal_proj = make_gapped_projection_with_gap_runs(
                atoms_len,
                construct_len,
                &pairs,
                vec![PolymerGapRun {
                    atom_idx: u16::try_from(left_len).expect("left_len"),
                    missing_residues: u16::try_from(gap_len).expect("gap_len"),
                }],
            );
            let crystal_cov = crystal_proj.projected_identity_and_coverage(&tpl, &qry, 0);
            proptest::prop_assert_eq!(crystal_cov.pct_id_1d, 100);
        }

        let ch = ChainViabilityDto::new_stub(1, None, "q1".to_owned(), 100, EvidenceCoverageDto::default());
        let mut summary = summary_from_test_chain(&ch);
        summary.has_excised_active_site_or_disulfide = true;
        let mut novelty = PdbNoveltyEvaluation {
            novelty_status: ConstructNoveltyStatus::AlreadySolved,
            novelty_note: "already solved".to_owned(),
            homolog_denom_clause: None,
            shared_pdb_assemblies: Vec::new(),
            resolved_assembly_chains: std::collections::BTreeMap::new(),
            unrebased_cargo_cov_query: std::collections::BTreeMap::new(),
            paralog_competitions: Vec::new(),
            monomer_assembly_outcome: crate::multimer::MonomerAssemblyOutcome::None,
        };
        reconcile_post_stage2_novelty(
            ComplexStoichiometryKind::Monomer,
            &[summary],
            &mut novelty,
        );
        proptest::prop_assert_ne!(novelty.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    }

    /// Property Test #3 (`INV-W10-5`): Indel `ultraconserved_violations` exact popcount over
    /// arbitrary `DelSpan { start1, end1 }` and arbitrary ultraconserved bitmask.
    #[test]
    fn prop_indel_ultraconserved_violations_exact_popcount(
        mask in proptest::collection::vec(proptest::bool::ANY, 1..=64),
        cargo_offset0 in 0usize..=10,
        start_off in 0usize..=70,
        span_len in 0usize..=20,
    ) {
        let start1 = u16::try_from(start_off + 1).expect("start1");
        let end1 = u16::try_from(start_off + 1 + span_len).expect("end1");
        let events = [ConstructMutationEvent::DelSpan { start1, end1 }];
        let got = count_ultraconserved_del_span_violations(
            &events,
            cargo_offset0,
            mask.len(),
            |pos| mask[pos],
        );
        let expected: usize = (usize::from(start1 - 1)..=usize::from(end1 - 1))
            .filter_map(|exp0| exp0.checked_sub(cargo_offset0))
            .filter(|&pos| pos < mask.len() && mask[pos])
            .count();
        proptest::prop_assert_eq!(usize::from(got), expected);
    }

    /// Property Test #4 (`INV-W10-2`): Epistemic ledger monotonicity (`Conflict` dominates
    /// `Partial`/`NotEvaluated`) & witness inequality (`skipped_count >= partial_checks +
    /// not_evaluated_checks`) across arbitrary 1..=4 chain reports.
    #[test]
    fn prop_epistemic_ledger_monotonicity_and_witness_invariant(
        chain_count in 1usize..=4,
        conflict_idxs in proptest::collection::vec(0usize..AuditConflictCode::ALL.len(), 0..=6),
        obs_idxs in proptest::collection::vec(0usize..AuditObservationCode::ALL.len(), 0..=6),
        skip_idxs in proptest::collection::vec(0usize..AuditSkippedCode::ALL.len(), 0..=6),
    ) {
        let chains: Vec<ChainViabilityDto> = (1..=chain_count)
            .map(|i| {
                ChainViabilityDto::new_stub(
                    u32::try_from(i).expect("cid"),
                    None,
                    format!("c{i}"),
                    80,
                    EvidenceCoverageDto::default(),
                )
            })
            .collect();
        let mut rep = ConstructAuditReportDto {
            chains,
            ..ConstructAuditReportDto::default()
        };
        for idx in conflict_idxs {
            let code = AuditConflictCode::ALL[idx];
            rep.conflicts
                .push(AuditConflictDto::for_chain(1, Vec::new(), code, "c".to_owned()));
        }
        for idx in obs_idxs {
            let code = AuditObservationCode::ALL[idx];
            rep.observations
                .push(AuditObservationDto::for_chain(1, Vec::new(), code, "o".to_owned()));
        }
        for idx in skip_idxs {
            let code = AuditSkippedCode::ALL[idx];
            rep.skipped.push(SkippedCheckDto::for_chain(1, code, "s"));
        }
        let scope = if chain_count >= 2 {
            AuditScope::MultimerConstructFull
        } else {
            AuditScope::SingleConstructFull
        };
        finalize_epistemic_ledger(
            &mut rep,
            Vec::new(),
            EpistemicLedgerContext {
                scope,
                valid_1d_chain_count: chain_count,
                any_experimental_cofactor_authority: false,
                apo_predicted_cofactor_authority:
                    crate::audit_ledger::ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
            },
        );

        proptest::prop_assert!(
            rep.skipped_count >= rep.partial_checks + rep.not_evaluated_checks
        );
        let modalities: Vec<AuditCheckModality> = if chain_count >= 2 {
            AuditCheckModality::ALL.to_vec()
        } else {
            AuditCheckModality::CORE_EIGHT.to_vec()
        };
        for modality in modalities {
            let status = rep.audit_checks.get(modality);
            let has_conflict = rep
                .conflicts
                .iter()
                .any(|c| conflict_ledger_modality(c.code) == modality);
            let has_skip = rep
                .skipped
                .iter()
                .any(|s| skipped_ledger_modality(s.code) == modality);
            if has_conflict {
                proptest::prop_assert_eq!(status, Some(AuditCheckStatus::Conflict));
            }
            if matches!(
                status,
                Some(AuditCheckStatus::Partial | AuditCheckStatus::NotEvaluated)
            ) {
                proptest::prop_assert!(has_skip);
            }
        }
    }

    /// Property Test #5 (`INV-W10-7`): On a `<= 4`-donor `verified_3d` metal site, losing any
    /// canonical sidechain donor (`{H, C, D, E}` -> non-donor) triggers ablation, while WT and
    /// conservative donor-to-donor swaps (`retained == total`) do not false-positive.
    #[test]
    fn prop_metal_donor_excision_conservatism(
        total_donors in 2u16..=4,
        lost_donors in 1u16..=4,
        canonical_ablated in proptest::bool::ANY,
    ) {
        let retained_loss = total_donors.saturating_sub(lost_donors.min(total_donors));
        proptest::prop_assert!(!is_holo_metal_site_ablated(
            true,
            total_donors,
            total_donors,
            false,
        ));
        if canonical_ablated && retained_loss < total_donors {
            proptest::prop_assert!(is_holo_metal_site_ablated(
                true,
                total_donors,
                retained_loss,
                true,
            ));
        }
        if !canonical_ablated {
            proptest::prop_assert!(!is_holo_metal_site_ablated(
                true,
                total_donors,
                retained_loss,
                false,
            ));
        }
    }
}

#[test]
fn wave10_sod1_eukaryotic_cytosolic_disulfide_downgrades_to_observation_only_for_eukaryotic_host() {
    let sod1_res = vec![Residue::A; 154];
    let mut base_chain = make_minimal_chain_dto(&sod1_res);
    base_chain.header = "SOD1_HUMAN".to_owned();
    base_chain.has_signal_peptide = false;
    let mut surf = default_surface_audit();
    surf.disulfide_pairs_total_count = 1;
    surf.disulfide_pairs = vec![pvault_3d::DisulfideCysPairDto {
        res_i_1based: pvault_core::types::ConstructPos1::new(57).expect("57"),
        res_j_1based: pvault_core::types::ConstructPos1::new(146).expect("146"),
        cb_distance_a: 3.85,
        ca_distance_a: 5.20,
    }];
    base_chain.surface_audit = Some(surf);

    let run_for_host = |host: Option<ExpressionHost>, hints: &[&str], pfam_label: Option<&str>| {
        let mut ch = base_chain.clone();
        ch.compartment_hints = hints.iter().map(|s| (*s).to_owned()).collect();
        if let Some(label) = pfam_label {
            ch.domains = vec![crate::dto::ConstructDomainSpanDto {
                span: cspan(1, 154),
                source: crate::dto::ConstructDomainSource::PfamPdom,
                label: label.to_owned(),
            }];
        }
        let raw = super::fixtures::TestDiagFixtureSpec::new(&ch)
            .intent(ConstructCompartmentIntent::Cytosolic)
            .host(host)
            .emit_raw();
        crate::diagnostics::partition_check_emissions(raw)
    };

    // HA-15: Only verified Cu/Zn-SOD (PF00080 / Sod_Cu) eukaryotic PureCytoplasmic chains
    // downgrade cytosolic structural disulfides to NativeCytosolicDisulfide.
    for host in [
        ExpressionHost::Mammalian,
        ExpressionHost::Yeast,
        ExpressionHost::Insect,
    ] {
        let (conflicts, obs, _) = run_for_host(Some(host), &["cytoplasm"], Some("PF00080.24"));
        assert!(
            conflicts.is_empty(),
            "{host:?} + PureCytoplasmic + PF00080 must downgrade disulfide to observation, got {conflicts:?}"
        );
        assert!(
            obs.iter()
                .any(|o| o.code == AuditObservationCode::NativeCytosolicDisulfide),
            "{host:?} + PF00080 must emit NativeCytosolicDisulfide observation"
        );

        let (non_sod_conflicts, non_sod_obs, _) = run_for_host(Some(host), &["cytoplasm"], None);
        assert!(
            non_sod_conflicts
                .iter()
                .any(|c| c.code == AuditConflictCode::DisulfideInCytosolic),
            "{host:?} non-SOD1 PureCytoplasmic chain must retain hard DisulfideInCytosolic conflict"
        );
        assert!(
            !non_sod_obs
                .iter()
                .any(|o| o.code == AuditObservationCode::NativeCytosolicDisulfide),
            "{host:?} non-SOD1 chain must NOT emit NativeCytosolicDisulfide"
        );
    }

    for (label, host, hints, pfam) in [
        (
            "ecoli_sod1",
            Some(ExpressionHost::EColi),
            &["cytoplasm"][..],
            Some("PF00080"),
        ),
        (
            "omitted_host_sod1",
            None,
            &["cytoplasm"][..],
            Some("PF00080"),
        ),
        (
            "secreted_in_mammalian",
            Some(ExpressionHost::Mammalian),
            &["secreted"][..],
            Some("PF00080"),
        ),
    ] {
        let (conflicts, _, _) = run_for_host(host, hints, pfam);
        assert!(
            conflicts
                .iter()
                .any(|c| c.code == AuditConflictCode::DisulfideInCytosolic),
            "{label} must retain hard DisulfideInCytosolic conflict"
        );
    }
}

#[test]
fn wave10_pvtopo_gpx1_suppresses_false_non_sec_spi_leader_skipped() {
    let gpx1_res = vec![Residue::A; 203];
    let mut ch = make_minimal_chain_dto(&gpx1_res);
    ch.header = "GPX1_HUMAN".to_owned();
    ch.unmodeled_3d_spans = vec![cspan(1, 11)];
    let arch = TerminalArchitecture {
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
        blocked_protease_sites: &[],
        signal_peptide: SignalPeptideOrderStatus::Absent,
    };
    let flags = CompartmentHintFlags::from_hint_strings(&[
        "cytoplasm".to_owned(),
        "mitochondrion".to_owned(),
    ]);

    let mut sink_glob = DiagnosticSink::new();
    crate::diagnostics::append_signal_peptide_diagnostics(
        &ch,
        &arch,
        flags,
        None,
        PvTopoLeaderEvidence::EvaluatedNoNonSecSpiLeader,
        &mut sink_glob,
    );
    let (_, _, skipped_glob) =
        crate::diagnostics::partition_check_emissions(sink_glob.into_emissions());
    assert!(
        !skipped_glob
            .iter()
            .any(|s| s.code == AuditSkippedCode::NonSecSpiLeaderSkipped),
        "PVTOPO01 globular GPX1 must not emit NonSecSpiLeaderSkipped"
    );

    let mut sink_mtp = DiagnosticSink::new();
    crate::diagnostics::append_signal_peptide_diagnostics(
        &ch,
        &arch,
        flags,
        None,
        PvTopoLeaderEvidence::EvaluatedNonSecSpiLeader {
            signal: PvTopoSortingSignal {
                kind: TopoSortingKind::Mtp,
                cleavage_end0: 27,
            },
            posterior: 0.92,
        },
        &mut sink_mtp,
    );
    let (conflicts_mtp, _, skipped_mtp) =
        crate::diagnostics::partition_check_emissions(sink_mtp.into_emissions());
    assert!(
        conflicts_mtp
            .iter()
            .any(|c| c.code == AuditConflictCode::OrganelleTransitPeptideInCytosolic),
        "PVTOPO01 mTP prediction under Cytosolic must emit OrganelleTransitPeptideInCytosolic"
    );
    assert!(
        !skipped_mtp
            .iter()
            .any(|s| s.code == AuditSkippedCode::NonSecSpiLeaderSkipped),
        "PVTOPO01 cytosolic mTP conflict must suppress contradictory NonSecSpiLeaderSkipped"
    );
    assert!(
        skipped_mtp
            .iter()
            .any(|s| s.code == AuditSkippedCode::CleavageCheckSkipped),
        "PVTOPO01 cytosolic mTP conflict must still emit CleavageCheckSkipped"
    );
}

#[test]
fn wave10_his6_tev_p1_prime_blocked_pro_probes_met1_cargo_identically() {
    let cargo_no_met = "SHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILN";
    let with_p = parse_res(&format!("P{cargo_no_met}"));
    let expected_with_m = parse_res(&format!("M{cargo_no_met}"));

    let variants = AuditSvc::<LocalMmapStorage>::build_exact_probe_variants(
        &with_p,
        ExactProbeScarHints {
            n_p1_prime_scar: NProteaseP1PrimeScar::BlockedPro,
            n_term_cassette_stripped: true,
        },
    );
    assert!(
        variants.iter().any(|(_, seq)| seq == &expected_with_m),
        "BlockedPro P1' scar (ENLYFQP) must probe M + cargo identically to cleavable ENLYFQG"
    );
}

#[test]
fn wave10_batch_leaderboard_meta_msa_neff_and_epistemic_note_contract() {
    let row_unmodeled = ConstructBatchRankEntry {
        rank: Some(1),
        construct_idx: 0,
        construct_label: "P72R".to_owned(),
        status: BatchVariantStatus::Scored,
        mutated_sites: 1,
        composite_score: Some(-2.4),
        evo_delta_e: Some(-2.4),
        delta_e_epistatic: Some(0.0),
        delta_e_epi_struct3d: None,
        delta_e_epi_evo: None,
        struct3d_delta_e: None,
        ultraconserved_violations: 0,
        effect_class: Some(MutationalEffectClass::MsaDisfavoredUnmodeled3d),
        unscored_positions: Vec::new(),
        primary_edit: Some("P72R (-2.40)".to_owned()),
        site: None,
        delta_mass_da: None,
        breaks_3d_disulfide: false,
        struct3d_status: None,
        unmodeled_3d_sites: Vec::new(),
    };
    let note =
        BatchLeaderboardMeta::build_epistemic_note(FitnessSource::PvvepDual3dEvo, &[row_unmodeled]);
    assert!(
        note.is_some(),
        "MsaDisfavoredUnmodeled3d row must emit epistemic_note"
    );

    let row_modeled = ConstructBatchRankEntry {
        rank: Some(1),
        construct_idx: 0,
        construct_label: "R273H".to_owned(),
        status: BatchVariantStatus::Scored,
        mutated_sites: 1,
        composite_score: Some(-3.1),
        evo_delta_e: Some(-3.1),
        delta_e_epistatic: Some(0.0),
        delta_e_epi_struct3d: None,
        delta_e_epi_evo: None,
        struct3d_delta_e: Some(-0.2),
        ultraconserved_violations: 1,
        effect_class: Some(MutationalEffectClass::EvolutionarilyIntolerant),
        unscored_positions: Vec::new(),
        primary_edit: Some("R273H (-3.10)".to_owned()),
        site: None,
        delta_mass_da: None,
        breaks_3d_disulfide: false,
        struct3d_status: None,
        unmodeled_3d_sites: Vec::new(),
    };
    assert!(
        BatchLeaderboardMeta::build_epistemic_note(
            FitnessSource::PvvepDual3dEvo,
            std::slice::from_ref(&row_modeled),
        )
        .is_none(),
        "Modeled dual-3D-evo batch without unmodeled rows must omit epistemic_note"
    );
    assert!(
        BatchLeaderboardMeta::build_epistemic_note(
            FitnessSource::PvvepEvoOnly,
            std::slice::from_ref(&row_modeled),
        )
        .is_some(),
        "MSA-only batch must emit epistemic_note"
    );

    let meta = BatchLeaderboardMeta {
        ranking_mode: BatchRankingMode::ParentAnchored,
        fitness_source: FitnessSource::PvvepDual3dEvo,
        msa_neff: Some(42.5),
        vep_model: Some("pvvep07".to_owned()),
        multi_mutant_mode: None,
        epistemic_note: note,
        score_unit: Some(BatchLeaderboardMeta::SCORE_UNIT_CALIBRATED_NATS.to_owned()),
        score_thresholds_nats: Some(pvault_core::epistasis::ScoreThresholdsNatsDto::canonical()),
        site_legend: None,
    };
    let json = serde_json::to_value(&meta).expect("ser meta");
    assert!(json.get("msa_neff").is_some(), "wire key must be msa_neff");
    assert!(
        json.get("neff").is_none(),
        "legacy wire key neff must be retired"
    );
    assert!(json.get("epistemic_note").is_some());
    let thresh = json
        .get("score_thresholds_nats")
        .expect("score_thresholds_nats must serialize on BatchLeaderboardMeta");
    assert!(
        (thresh["deleterious_composite_nats"].as_f64().unwrap() + std::f64::consts::LN_2).abs()
            < 1e-4
    );
    assert!((thresh["destabilizing_3d_nats"].as_f64().unwrap() + 1.0).abs() < 1e-6);
    assert!((thresh["favored_consensus_nats"].as_f64().unwrap() - 0.5).abs() < 1e-6);
}
