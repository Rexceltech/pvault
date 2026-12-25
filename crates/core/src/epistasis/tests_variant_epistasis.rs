//! Targeted unit tests for Phase 3 (`audit-variant-epistasis`):
//! - `Bug 1.6` (`INV-1`): Explicit `mutations` edit preservation without Gotoh re-alignment
//!   (flank-homologous deletions + tagged expressed parent rebasing).
//! - `Bug 1.7` (`INV-2`): Deletion-masked kept-column parent anchor baseline across
//!   `AnalyticalMsaFallback`, `evaluate_forced_parent_scores_into`, `Auto`, and `SelfGlocal`.
//! - `Gap 2.1` (`INV-3`): Potts pairwise couplings in `batch_leaderboard` + `0.0 ULP` streaming parity.
//! - `Gap 2.2` (`INV-5`, `INV-6`): 7-state `MutationalEffectClass`, `CovalentPtmGap`,
//!   `Unmodeled3d`, and bounded monotonic `DiscordantMsa3d`.

use super::*;
use crate::test_helpers::parse_seq;
use crate::types::{ClusterId, Residue};

fn build_uniform_test_table(
    centroid: &[Residue],
    neff: f32,
    non_cent_indep: f32,
    non_cent_epi: f32,
) -> HoistedClusterEpistasisTable {
    let m = centroid.len();
    let mut masks = vec![[SampledRowBitmask::default(); 21]; m];
    for r in 0..64 {
        for (c, &res) in centroid.iter().enumerate() {
            if let Some(aa_idx) = canonical_aa_index(res) {
                masks[c][aa_idx].set(r);
            }
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    let mut dms = vec![[non_cent_indep; 20]; m];
    let mut dms_epi = vec![[non_cent_epi; 20]; m];
    for (c, &res) in centroid.iter().enumerate() {
        if let Some(aa_idx) = canonical_aa_index(res) {
            dms[c][aa_idx] = 0.0;
            dms_epi[c][aa_idx] = 0.0;
        }
    }
    let mut table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.to_vec(),
        sampled_rows: 64,
        effective_neff: neff,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: vec![false; m],
        dominant_residues: centroid.to_vec(),
        epistasis_report: ColumnEpistasisReport {
            cluster_id: ClusterId::new(901).expect("cid"),
            evaluated_seqs: 64,
            active_columns: u16::try_from(m).expect("m fits u16"),
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::DeferUntilGatingResolved,
    });
    table.dms_delta_e_epistatic = dms_epi;
    table
}

fn build_coupled_potts_table(
    len: usize,
    col_a: usize,
    col_b: usize,
) -> HoistedClusterEpistasisTable {
    let mut centroid = vec![Residue::L; len];
    centroid[col_a] = Residue::A;
    centroid[col_b] = Residue::K;
    for (i, slot) in centroid.iter_mut().enumerate() {
        if i != col_a && i != col_b {
            *slot = Residue::ALL[(i * 3 + 1) % 20];
        }
    }
    let n_rows = 128usize;
    let mut masks = vec![[SampledRowBitmask::default(); 21]; len];
    for r in 0..n_rows {
        for (c, &cent_aa) in centroid.iter().enumerate() {
            let aa = if c == col_a {
                if r < 64 { Residue::A } else { Residue::V }
            } else if c == col_b {
                if r < 64 { Residue::K } else { Residue::E }
            } else if r % 17 == c % 17 {
                Residue::ALL[(cent_aa.as_usize() + 1) % 20]
            } else {
                cent_aa
            };
            if let Some(idx) = canonical_aa_index(aa) {
                masks[c][idx].set(r);
            }
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    let mut dms = vec![[-2.0f32; 20]; len];
    for (c, &aa) in centroid.iter().enumerate() {
        dms[c][aa.as_usize()] = 0.0;
    }
    dms[col_a][Residue::V.as_usize()] = -0.4;
    dms[col_b][Residue::E.as_usize()] = -0.5;
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: u16::try_from(n_rows).expect("rows"),
        effective_neff: 128.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: vec![false; len],
        dominant_residues: centroid,
        epistasis_report: ColumnEpistasisReport {
            cluster_id: ClusterId::new(902).expect("cid"),
            evaluated_seqs: u32::try_from(n_rows).expect("rows"),
            active_columns: u16::try_from(len).expect("len"),
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: vec![ColumnEpistasisCoupling {
                col_i: EpistasisColIndex::from_centroid_col0(
                    crate::types::CentroidCol0::new(u16::try_from(col_a).expect("col_a"))
                        .expect("col0"),
                ),
                col_j: EpistasisColIndex::from_centroid_col0(
                    crate::types::CentroidCol0::new(u16::try_from(col_b).expect("col_b"))
                        .expect("col0"),
                ),
                raw_mi_bits: 0.9,
                mi_apc_bits: 0.75,
                potts_frob_apc: None,
                distance_angstroms: None,
            }],
        },
        apc_init: ApcMiInitMode::ComputeIfDeep,
    })
    .with_potts_from_bitmasks(64, PottsSolverConfig::default());
    assert!(
        table.potts_model().is_some(),
        "Neff=128 coupled table must solve PottsDirectCouplingModel"
    );
    table
}

#[test]
fn bug_1_6_explicit_deletion_preserves_exact_span_without_gotoh_shift() {
    // Construct a flank-homologous deletion trap mimicking P04637 `del365-390`:
    // positions 25..=34 (1-based) have flanking repeat `HSS` at 25..=27 and `DSS` at 35..=37
    // so Gotoh DP prefers shifting the gap right by +3 and fabricating H25D.
    let wt_str = "ACDEFGHIKLMNPQRSTVWYACDEHSSQWEKLMNDSSVWYACDEFGHIKLMNPQRSTVWY";
    let wt = parse_seq(wt_str);
    let table = build_uniform_test_table(&wt, 100.0, -2.0, -0.5);

    let specs = vec!["WT=A1A".to_owned(), "DEL25_34=del25-34".to_owned()];
    let mat = materialize_mutation_specs_with_edits(&specs, &wt).expect("materialize");
    assert_eq!(mat.records.len(), 2);
    assert_eq!(mat.alignments.len(), 2);

    // 1. MSA batch with explicit_edits preserves exact del(25..=34), mutated_sites == 10.
    let res = table
        .evaluate_construct_batch_with_options(
            &mat.records,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&wt),
                explicit_edits: Some(&mat.alignments),
                ..BatchEvalOptions::default()
            },
        )
        .expect("msa batch");
    let del_row = res
        .entries
        .iter()
        .find(|e| e.construct_label == "DEL25_34")
        .expect("DEL25_34");
    assert_eq!(del_row.mutated_sites, 10);
    let top = del_row.primary_edit.as_deref().unwrap_or("");
    assert!(
        top.contains("del25-34 (-10aa"),
        "Expected exact HGVS del25-34 (-10aa) without Gotoh shift, got {top:?}"
    );
    assert!(
        !top.contains("27^28") && !top.contains("H25D"),
        "Gotoh fabricated shift/substitution leaked into primary_edit: {top:?}"
    );
}

#[test]
fn bug_1_6_tagged_expressed_parent_rebases_cargo_and_cassette_edits() {
    let tag_str = "MGSSHHHHHHSSGENLYFQG"; // 20 aa
    let cargo_str = "ACDEFGHIKLMNPQRSTVWYACDEHSSQWEKLMNDSSVWYACDEFGHIKLMNPQRSTVWY";
    let expressed_str = format!("{tag_str}{cargo_str}");
    let expressed = parse_seq(&expressed_str);
    let cargo = parse_seq(cargo_str);
    let table = build_uniform_test_table(&cargo, 100.0, -2.0, -0.5);

    // Edit 1: cassette substitution Q19A inside ENLYFQG; Edit 2: cargo deletion del45-54 (25..34 in cargo).
    let specs = vec!["CASS_Q19A=Q19A".to_owned(), "CARGO_DEL=del45-54".to_owned()];
    let mat = materialize_mutation_specs_with_edits(&specs, &expressed).expect("materialize");

    let res = table
        .evaluate_construct_batch_with_options(
            &mat.records,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&cargo),
                expressed_parent_residues: Some(&expressed),
                explicit_edits: Some(&mat.alignments),
                ..BatchEvalOptions::default()
            },
        )
        .expect("tagged msa batch");
    let cass = res
        .entries
        .iter()
        .find(|e| e.construct_label == "CASS_Q19A")
        .expect("CASS_Q19A");
    assert_eq!(cass.status, BatchVariantStatus::UnscoredOutsideCoverage);
    assert_eq!(cass.mutated_sites, 1);
    assert_eq!(cass.unscored_positions.len(), 1);
    assert_eq!(cass.unscored_positions[0].get(), 19);

    let del = res
        .entries
        .iter()
        .find(|e| e.construct_label == "CARGO_DEL")
        .expect("CARGO_DEL");
    assert_eq!(del.status, BatchVariantStatus::Scored);
    assert_eq!(del.mutated_sites, 10);
    assert!(
        del.primary_edit
            .as_deref()
            .unwrap_or("")
            .contains("del45-54 (-10aa"),
        "Tagged expressed cargo deletion must report expressed HGVS del45-54 (-10aa), got {:?}",
        del.primary_edit
    );
}

fn build_diverged_parent_fixture() -> (
    Vec<Residue>,
    HoistedClusterEpistasisTable,
    MaterializedMutationBatch,
) {
    // 100-aa centroid; parent differs from centroid at 25 sites in the C-terminal half (55..80)
    // so full-length parent has large negative pure_msa_indep and effective_msa_epi vs centroid.
    let centroid: Vec<Residue> = (0..100).map(|i| Residue::ALL[i % 20]).collect();
    let mut parent = centroid.clone();
    for slot in &mut parent[55..80] {
        *slot = Residue::ALL[(slot.as_usize() + 5) % 20];
    }
    let table = build_uniform_test_table(&centroid, 120.0, -3.0, -2.5);

    let p10_wt = parent[9].to_char();
    let p10_alt = if p10_wt == 'W' { 'A' } else { 'W' };
    let specs = vec![
        "WT=A1A".to_owned(),
        "DEL50_100=del50-100".to_owned(),
        format!("SUB10={p10_wt}10{p10_alt}"),
    ];
    let mat = materialize_mutation_specs_with_edits(&specs, &parent).expect("mat");
    (parent, table, mat)
}

#[test]
fn bug_1_7_deletion_anchor_msa_and_streaming_parity() {
    let (parent, table, mat) = build_diverged_parent_fixture();

    let msa_opts = BatchEvalOptions {
        parent_policy: BatchParentPolicy::ForcedVariantParent(&parent),
        explicit_edits: Some(&mat.alignments),
        ..BatchEvalOptions::default()
    };
    let eval = table.prepare_batch_evaluator(msa_opts);
    let msa_res = eval.evaluate_batch(&mat.records).expect("msa batch");
    let del_msa = msa_res
        .entries
        .iter()
        .find(|e| e.construct_label == "DEL50_100")
        .expect("DEL50_100");
    assert_eq!(
        del_msa.delta_e_epistatic,
        Some(0.0),
        "Pure deletion must never gain phantom positive delta_e_epistatic"
    );
    assert!(
        del_msa.evo_delta_e.expect("evo") <= 0.0,
        "Pure deletion evo_delta_e must be <= 0.0, got {:?}",
        del_msa.evo_delta_e
    );
    assert!(
        del_msa.composite_score.expect("comp") <= 0.0,
        "Pure deletion composite_score must be <= 0.0, got {:?}",
        del_msa.composite_score
    );
    let mut streamed = Vec::new();
    eval.evaluate_forced_parent_scores_into(&mat.records, &mut streamed)
        .expect("streamed");
    for entry in &msa_res.entries {
        let got = streamed[usize::from(entry.construct_idx)];
        let exp = f64::from(entry.composite_score.expect("scored"));
        assert_eq!(got.to_bits(), exp.to_bits(), "0.0 ULP streaming parity");
    }
}

#[test]
fn bug_1_7_deletion_anchor_auto_and_self_glocal() {
    let (parent, table, mat) = build_diverged_parent_fixture();

    for policy in [
        BatchParentPolicy::ForcedVariantParent(&parent),
        BatchParentPolicy::Auto,
    ] {
        let res = table
            .evaluate_construct_batch_with_options(
                &mat.records,
                BatchEvalOptions {
                    parent_policy: policy,
                    explicit_edits: Some(&mat.alignments),
                    ..BatchEvalOptions::default()
                },
            )
            .expect("msa batch");
        let del = res
            .entries
            .iter()
            .find(|e| e.construct_label == "DEL50_100")
            .expect("DEL50_100");
        assert_eq!(del.delta_e_epistatic, Some(0.0));
        assert!(del.evo_delta_e.expect("evo") <= 0.0);
        assert!(del.composite_score.expect("comp") <= 0.0);
    }

    let truncated: Vec<Residue> = parent[..49].to_vec();
    let single =
        table.evaluate_construct_relative_to_parent_glocal_with_3d(&truncated, &parent, None);
    assert_eq!(single.delta_e_epistatic, 0.0);
    assert!(single.delta_e_indep <= 0.0);
    assert!(single.delta_e_total <= 0.0);
}

#[test]
fn gap_2_1_potts_pairwise_batch_coupling_and_0_ulp_streaming_parity() {
    let table = build_coupled_potts_table(32, 8, 22);
    let wt = table.centroid_residues.clone();
    let potts = table.potts_model().expect("solved potts");
    let expected_dj = potts.shrunk_multi_mutant_delta_j_bits(&[
        (8, Residue::A, Residue::V),
        (22, Residue::K, Residue::E),
    ]);
    assert!(
        expected_dj.abs() > 1e-3,
        "Coupled (A,K)/(V,E) column pair must have non-zero Potts Delta J, got {expected_dj}"
    );

    let specs = vec![
        "WT=A9A".to_owned(),
        "S1=A9V".to_owned(),
        "S2=K23E".to_owned(),
        "DBL=A9V:K23E".to_owned(),
    ];
    let mat = materialize_mutation_specs_with_edits(&specs, &wt).expect("mat");

    // 1. PottsPairwise (MsaOnly) + 0.0 ULP streaming parity.
    let eval_on = table.prepare_batch_evaluator(BatchEvalOptions {
        parent_policy: BatchParentPolicy::ForcedVariantParent(&wt),
        pairwise_epistasis: BatchPairwiseEpistasisMode::PottsPairwise,
        explicit_edits: Some(&mat.alignments),
        ..BatchEvalOptions::default()
    });
    let on_res = eval_on.evaluate_batch(&mat.records).expect("potts on");
    assert_eq!(
        on_res.meta.multi_mutant_mode,
        Some(BatchMultiMutantMode::PairwiseCoupled)
    );
    let s1 = on_res
        .entries
        .iter()
        .find(|e| e.construct_label == "S1")
        .expect("S1");
    let s2 = on_res
        .entries
        .iter()
        .find(|e| e.construct_label == "S2")
        .expect("S2");
    let dbl = on_res
        .entries
        .iter()
        .find(|e| e.construct_label == "DBL")
        .expect("DBL");
    assert_eq!(s1.delta_e_epistatic, Some(0.0));
    assert_eq!(s2.delta_e_epistatic, Some(0.0));
    let expected_dj_nats = expected_dj * core::f32::consts::LN_2;
    assert!(
        (dbl.delta_e_epistatic.expect("epi") - expected_dj_nats).abs() <= 1e-5,
        "Double-mutant delta_e_epistatic must equal shrunk_multi_mutant_delta_j_bits * LN_2"
    );
    let additive_comp = s1.composite_score.expect("s1") + s2.composite_score.expect("s2");
    assert!(
        ((dbl.composite_score.expect("dbl") - additive_comp) - expected_dj_nats).abs() <= 1e-5,
        "Double-mutant composite_score must add exact Potts Delta J in nats"
    );
    let mut streamed = Vec::new();
    eval_on
        .evaluate_forced_parent_scores_into(&mat.records, &mut streamed)
        .expect("streamed");
    for entry in &on_res.entries {
        let got = streamed[usize::from(entry.construct_idx)];
        let exp = f64::from(entry.composite_score.expect("scored"));
        assert_eq!(
            got.to_bits(),
            exp.to_bits(),
            "0.0 ULP Potts streaming parity"
        );
    }

    // 2. Disabled mode stays AdditiveSingleSite with exact 0.0 pairwise delta.
    let off_res = table
        .evaluate_construct_batch_with_options(
            &mat.records,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&wt),
                pairwise_epistasis: BatchPairwiseEpistasisMode::Disabled,
                explicit_edits: Some(&mat.alignments),
                ..BatchEvalOptions::default()
            },
        )
        .expect("potts off");
    assert_eq!(
        off_res.meta.multi_mutant_mode,
        Some(BatchMultiMutantMode::AdditiveSingleSite)
    );
    let dbl_off = off_res
        .entries
        .iter()
        .find(|e| e.construct_label == "DBL")
        .expect("DBL off");
    assert_eq!(dbl_off.delta_e_epistatic, Some(0.0));
    assert!((dbl_off.composite_score.expect("dbl_off") - additive_comp).abs() <= 1e-5);
}

#[test]
fn gap_2_2_effect_class_7_state_order_and_discordance_guards() {
    let ordered = [
        (MutationalEffectClass::Destabilizing3d, "destabilizing_3d"),
        (
            MutationalEffectClass::ActiveSiteDisruption,
            "active_site_disruption",
        ),
        (
            MutationalEffectClass::EvolutionarilyIntolerant,
            "evolutionarily_intolerant",
        ),
        (
            MutationalEffectClass::MsaDisfavoredUnmodeled3d,
            "msa_disfavored_unmodeled_3d",
        ),
        (MutationalEffectClass::CovalentPtmGap, "covalent_ptm_gap"),
        (MutationalEffectClass::DiscordantMsa3d, "discordant_msa_3d"),
        (MutationalEffectClass::Unmodeled3d, "unmodeled_3d"),
        (MutationalEffectClass::NearlyNeutral, "nearly_neutral"),
        (
            MutationalEffectClass::MsaFavoredUnmodeled3d,
            "msa_favored_unmodeled_3d",
        ),
        (
            MutationalEffectClass::FavoredConsensus3d,
            "favored_consensus_3d",
        ),
    ];
    for pair in ordered.windows(2) {
        assert!(pair[0].0 < pair[1].0);
    }
    for (variant, expected) in ordered {
        assert_eq!(variant.as_str(), expected);
        let json = serde_json::to_string(&variant).expect("ser");
        assert_eq!(json, format!("\"{expected}\""));
        assert_eq!(
            serde_json::from_str::<MutationalEffectClass>(&json).expect("de"),
            variant
        );
    }

    let empty = EffectClassStructuralGuards::EMPTY;
    // Direction A: N239Y/F64L-like rigid-backbone steric clash on evolutionarily neutral/favorable site.
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -0.4,
            msa_total_delta_e: Some(0.2),
            struct3d_delta_e: Some(-1.4),
            fitness_source: FitnessSource::PvvepDual3dEvo,
            guards: empty,
        }),
        MutationalEffectClass::DiscordantMsa3d
    );
    // Catastrophic 3D clash ceiling (composite < -2.0) transitions monotonically to Destabilizing3d.
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -2.5,
            msa_total_delta_e: Some(0.2),
            struct3d_delta_e: Some(-4.0),
            fitness_source: FitnessSource::PvvepDual3dEvo,
            guards: empty,
        }),
        MutationalEffectClass::Destabilizing3d
    );
    // Direction B: strong evolutionary intolerance masked by favorable apo 3D without metal lock.
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -0.3,
            msa_total_delta_e: Some(-2.5),
            struct3d_delta_e: Some(1.2),
            fitness_source: FitnessSource::PvvepDual3dEvo,
            guards: empty,
        }),
        MutationalEffectClass::DiscordantMsa3d
    );
    // Verified metal-ligand hard lock prevents softening Direction B.
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -0.3,
            msa_total_delta_e: Some(-2.5),
            struct3d_delta_e: Some(1.2),
            fitness_source: FitnessSource::PvvepDual3dEvo,
            guards: empty.with_metal_ligand(),
        }),
        MutationalEffectClass::EvolutionarilyIntolerant
    );
    // Confirmed 3D unfolding takes precedence over CovalentPtmGap (e.g. S65T:V163P).
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -7.0,
            msa_total_delta_e: Some(-2.0),
            struct3d_delta_e: Some(-5.0),
            fitness_source: FitnessSource::PvvepDual3dEvo,
            guards: empty.with_covalent_ptm_gap(),
        }),
        MutationalEffectClass::Destabilizing3d
    );
    // General unmodeled 3D gap prevents false NearlyNeutral certification, and strong MSA
    // disfavoring in an unmodeled 3D/IDR region emits MsaDisfavoredUnmodeled3d (`INV-W10-1`).
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -0.2,
            msa_total_delta_e: Some(-0.2),
            struct3d_delta_e: None,
            fitness_source: FitnessSource::PvvepDual3dEvo,
            guards: empty.with_unmodeled_3d_gap(),
        }),
        MutationalEffectClass::Unmodeled3d
    );
}

#[test]
fn wave10_unmodeled_3d_gap_separates_msa_disfavored_from_modeled_evolutionarily_intolerant() {
    let empty = EffectClassStructuralGuards::EMPTY;
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -2.0,
            msa_total_delta_e: Some(-2.0),
            struct3d_delta_e: None,
            fitness_source: FitnessSource::PvvepDual3dEvo,
            guards: empty.with_unmodeled_3d_gap(),
        }),
        MutationalEffectClass::MsaDisfavoredUnmodeled3d
    );
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -2.0,
            msa_total_delta_e: Some(-2.0),
            struct3d_delta_e: Some(-0.2),
            fitness_source: FitnessSource::PvvepDual3dEvo,
            guards: empty,
        }),
        MutationalEffectClass::EvolutionarilyIntolerant
    );
}

proptest::proptest! {
    /// Property Test #1 (`INV-W10-1`, amended by `INV-W11-DISCORDANT-3D-STABILIZING-8`):
    /// Exact 8-step piecewise epistemic separation of `MutationalEffectClass::classify`.
    #[test]
    fn prop_effect_class_epistemic_separation(
        comp_tenths in -80i16..=40i16,
        msa_tenths in proptest::option::of(-80i16..=40i16),
        s3d_tenths in proptest::option::of(-80i16..=40i16),
        src_idx in 0u8..4u8,
        guard_bits in 0u8..32u8,
    ) {
        let composite_score = f32::from(comp_tenths) * 0.1;
        let msa_total_delta_e = msa_tenths.map(|v| f32::from(v) * 0.1);
        let struct3d_delta_e = s3d_tenths.map(|v| f32::from(v) * 0.1);
        let fitness_source = match src_idx {
            0 => FitnessSource::PvvepDual3dEvo,
            1 => FitnessSource::PvvepEvoOnly,
            2 => FitnessSource::Pvvep3dOnly,
            _ => FitnessSource::AnalyticalMsaFallback,
        };
        let mut guards = EffectClassStructuralGuards::EMPTY;
        if (guard_bits & 1) != 0 {
            guards = guards.with_disulfide_break();
        }
        if (guard_bits & 2) != 0 {
            guards = guards.with_metal_ligand();
        }
        if (guard_bits & 4) != 0 {
            guards = guards.with_covalent_ptm_gap();
        }
        if (guard_bits & 8) != 0 {
            guards = guards.with_unmodeled_3d_gap();
        }
        if (guard_bits & 16) != 0 {
            guards = guards.with_active_site();
        }

        let cls = MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score,
            msa_total_delta_e,
            struct3d_delta_e,
            fitness_source,
            guards,
        });

        // 0. Active-site or direct metal-ligand disruption with composite < DELETERIOUS_COMPOSITE_NATS
        //    (and no disulfide break) takes precedence over 3D destabilization (`INV-W11B-ACTIVE-SITE-CLASS-2`).
        if composite_score < MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS
            && !guards.breaks_3d_disulfide()
            && (guards.hits_active_site() || guards.hits_metal_ligand())
        {
            proptest::prop_assert_eq!(cls, MutationalEffectClass::ActiveSiteDisruption);
            proptest::prop_assert!(cls.is_deleterious());
        }

        // 1. Unmodeled 3D gap + composite < DELETERIOUS_COMPOSITE_NATS + no 3D score + no hard lock/PTM/active-site
        //    + non-3D-only must classify as MsaDisfavoredUnmodeled3d.
        if composite_score < MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS
            && struct3d_delta_e.is_none()
            && fitness_source != FitnessSource::Pvvep3dOnly
            && guards.has_unmodeled_3d_gap()
            && !guards.breaks_3d_disulfide()
            && !guards.hits_metal_ligand()
            && !guards.hits_active_site()
            && !guards.hits_covalent_ptm_gap()
        {
            proptest::prop_assert_eq!(cls, MutationalEffectClass::MsaDisfavoredUnmodeled3d);
            proptest::prop_assert!(!cls.is_deleterious());
        }

        // 2. Strong stabilizing 3D (>= 1.0 nat) + strongly intolerant MSA (< DELETERIOUS_COMPOSITE_NATS)
        //    in dual mode without disulfide/PTM/metal/active-site locks -> DiscordantMsa3d even if composite < DELETERIOUS_COMPOSITE_NATS.
        let strong_dir_b_discordant = fitness_source == FitnessSource::PvvepDual3dEvo
            && msa_total_delta_e.is_some_and(|m| m < MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS)
            && struct3d_delta_e
                .is_some_and(|d| d >= MutationalEffectClass::DISCORDANT_DIR_B_STRONG_STRUCT3D_NATS)
            && !guards.breaks_3d_disulfide()
            && !guards.hits_covalent_ptm_gap()
            && !guards.hits_metal_ligand()
            && !guards.hits_active_site();
        if strong_dir_b_discordant {
            proptest::prop_assert_eq!(cls, MutationalEffectClass::DiscordantMsa3d);
        }

        // 3. Modeled 3D (>= DELETERIOUS_STRUCT3D_NATS) + composite < DELETERIOUS_COMPOSITE_NATS + no disulfide/PTM/active-site/metal lock
        //    + non-3D-only + not strong Direction-B discordant -> EvolutionarilyIntolerant.
        if composite_score < MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS
            && struct3d_delta_e.is_some_and(|d| d >= MutationalEffectClass::DELETERIOUS_STRUCT3D_NATS)
            && fitness_source != FitnessSource::Pvvep3dOnly
            && !guards.breaks_3d_disulfide()
            && !guards.hits_active_site()
            && !guards.hits_metal_ligand()
            && !guards.hits_covalent_ptm_gap()
            && !strong_dir_b_discordant
        {
            proptest::prop_assert_eq!(cls, MutationalEffectClass::EvolutionarilyIntolerant);
            proptest::prop_assert!(cls.is_deleterious());
        }

        // 4. Catalytic active-site / metal-ligand lock under dual-mode intolerant MSA (< DELETERIOUS_COMPOSITE_NATS)
        //    with non-destabilizing 3D (>= DELETERIOUS_STRUCT3D_NATS) -> ActiveSiteDisruption when composite < DELETERIOUS_COMPOSITE_NATS,
        //    or EvolutionarilyIntolerant when composite >= DELETERIOUS_COMPOSITE_NATS.
        if fitness_source == FitnessSource::PvvepDual3dEvo
            && msa_total_delta_e.is_some_and(|m| m < MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS)
            && struct3d_delta_e.is_some_and(|d| d >= MutationalEffectClass::DELETERIOUS_STRUCT3D_NATS)
            && !guards.breaks_3d_disulfide()
            && !guards.hits_covalent_ptm_gap()
            && (guards.hits_metal_ligand() || guards.hits_active_site())
        {
            let expected = if composite_score < MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS {
                MutationalEffectClass::ActiveSiteDisruption
            } else {
                MutationalEffectClass::EvolutionarilyIntolerant
            };
            proptest::prop_assert_eq!(cls, expected);
            proptest::prop_assert!(cls.is_deleterious());
        }

        // 5. Conservative/neutral substitutions (msa >= DELETERIOUS_COMPOSITE_NATS && composite >= DELETERIOUS_COMPOSITE_NATS && s3d >= DELETERIOUS_STRUCT3D_NATS)
        //    at active-site/metal sites must NEVER be forced to deleterious classes.
        if composite_score >= MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS
            && msa_total_delta_e
                .is_none_or(|m| m >= MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS)
            && struct3d_delta_e.is_none_or(|d| d >= MutationalEffectClass::DELETERIOUS_STRUCT3D_NATS)
            && !guards.breaks_3d_disulfide()
            && !guards.hits_covalent_ptm_gap()
        {
            proptest::prop_assert!(!cls.is_deleterious());
        }
    }
}

#[test]
fn bug_1_6_explicit_edits_preserve_cargo_met1_del_and_precleaved_cargo_parity() {
    let tag_str = "MGSSHHHHHHSSGENLYFQG"; // 20 aa
    let full_cargo_str = "MCDEFGHIKLMNPQRSTVWYACDEHSSQWEKLMNDSSVWYACDEFGHIKLMNPQRSTVWY";
    let full_cargo = parse_seq(full_cargo_str);
    let table = build_uniform_test_table(&full_cargo, 100.0, -2.5, -0.5);

    // (a) Tagged construct whose cargo starts with M (pos 21): explicit del21 MUST NOT be erased
    //     by InitiatorMetNormalization when Global deletion scope penalizes col 0.
    let expressed_with_m = parse_seq(&format!("{tag_str}{full_cargo_str}"));
    let specs_a = vec!["DEL_M21=del21".to_owned()];
    let mat_a = materialize_mutation_specs_with_edits(&specs_a, &expressed_with_m).expect("mat_a");
    let res_a = table
        .evaluate_construct_batch_with_options(
            &mat_a.records,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&expressed_with_m),
                explicit_edits: Some(&mat_a.alignments),
                ..BatchEvalOptions::default()
            },
        )
        .expect("res_a");
    let del_m21 = &res_a.entries[0];
    assert_eq!(del_m21.mutated_sites, 1);
    assert!(
        del_m21.evo_delta_e.expect("evo") < 0.0,
        "explicit cargo Met1 deletion must not be silently erased by initiator_norm, got {:?}",
        del_m21.evo_delta_e
    );

    // (b) Pre-cleaved cargo lacking native Met1 (`cargo_no_m1`) wrapped in His6-TEV tag:
    //     cargo substitution must keep `cand.at_col[0] == parent.at_col[0] == None` (no phantom M1).
    let cargo_no_m1_str = &full_cargo_str[1..];
    let cargo_no_m1 = parse_seq(cargo_no_m1_str);
    let expressed_no_m1 = parse_seq(&format!("{tag_str}{cargo_no_m1_str}"));
    let specs_b = vec!["WT_CTRL=C21C".to_owned(), "SUB_D22A=D22A".to_owned()];
    let mat_b = materialize_mutation_specs_with_edits(&specs_b, &expressed_no_m1).expect("mat_b");
    let res_b = table
        .evaluate_construct_batch_with_options(
            &mat_b.records,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&cargo_no_m1),
                expressed_parent_residues: Some(&expressed_no_m1),
                explicit_edits: Some(&mat_b.alignments),
                ..BatchEvalOptions::default()
            },
        )
        .expect("res_b");
    let wt_b = res_b
        .entries
        .iter()
        .find(|e| e.construct_label == "WT_CTRL")
        .expect("WT_CTRL");
    let sub_b = res_b
        .entries
        .iter()
        .find(|e| e.construct_label == "SUB_D22A")
        .expect("SUB_D22A");
    assert_eq!(
        wt_b.evo_delta_e,
        Some(0.0),
        "pre-cleaved cargo WT control must not gain phantom Met1 credit"
    );
    let (exp_indep, exp_epi) = table.site_delta_e_parts(2, Residue::A);
    let exp_evo = (exp_indep + exp_epi) * core::f32::consts::LN_2;
    assert!(
        (sub_b.evo_delta_e.expect("sub evo") - exp_evo).abs() < 1e-4,
        "pre-cleaved cargo substitution must match exact site_delta_e without phantom Met1 bias (got {:?}, expected {exp_evo})",
        sub_b.evo_delta_e
    );
}

#[test]
fn wave2_req1_dms_window_batch_and_suite_potts_double_mutant_msa_parity() {
    let table = build_coupled_potts_table(20, 4, 8);
    assert!(table.potts_model().is_some(), "Potts model must be solved");
    let mut parent = table.centroid_residues.clone();
    parent[12] = if parent[12] == Residue::G {
        Residue::S
    } else {
        Residue::G
    };
    let mut dbl = parent.clone();
    dbl[4] = Residue::V;
    dbl[8] = Residue::E;
    let to_s = |v: &[Residue]| v.iter().map(|r| r.to_char()).collect::<String>();
    let batch = vec![
        format!("WT:{}", to_s(&parent)),
        format!("DBL:{}", to_s(&dbl)),
    ];

    let batch_msa = table
        .evaluate_construct_batch_with_options(
            &batch,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&parent),
                pairwise_epistasis: BatchPairwiseEpistasisMode::PottsPairwise,
                ..BatchEvalOptions::default()
            },
        )
        .expect("MsaOnly batch");
    let b_dbl = batch_msa
        .entries
        .iter()
        .find(|e| e.construct_label == "DBL")
        .expect("DBL");
    let b_comp = b_dbl.composite_score.expect("batch score");
    assert!(
        b_dbl.delta_e_epistatic.is_some_and(f32::is_finite),
        "MsaOnly Potts batch must compute finite pairwise epistasis for A5V+K9E: {b_dbl:?}"
    );
    let suite_msa = table
        .evaluate_suite(&HoistedConstructSuiteRequest {
            base_residues: Some(&parent),
            include_single_fitness: false,
            batch_construct_seqs: Some(&batch),
            dms_span: None,
            dms_top_k: 20,
        })
        .expect("evaluate_suite");
    let s_dbl = suite_msa
        .batch_leaderboard
        .as_deref()
        .expect("suite leaderboard")
        .iter()
        .find(|e| e.construct_label == "DBL")
        .expect("suite DBL");
    let s_comp = s_dbl.composite_score.expect("suite score");
    assert!(
        (s_comp - b_comp).abs() <= 1e-3,
        "MsaOnly evaluate_suite ({s_comp}) vs batch ({b_comp}) mismatch"
    );
}

#[test]
fn wave2_req1_batch_potts_pmi_fallback() {
    let mut table = build_coupled_potts_table(20, 4, 8);
    table.potts_state = super::evaluator::PottsTableState::Abstained(
        super::potts::PottsSolverRegime::AbstainedLowNeff,
    );
    let fallback = table
        .score_pairwise_epistasis_delta_bits(
            super::evaluator::PairwiseEpistasisSite {
                col_idx: 4,
                ref_aa: Residue::A,
                mut_aa: Residue::V,
            },
            super::evaluator::PairwiseEpistasisSite {
                col_idx: 8,
                ref_aa: Residue::K,
                mut_aa: Residue::E,
            },
        )
        .expect("fallback PMI score");
    assert!(
        !fallback.used_potts
            && fallback.raw_delta_j_bits.is_finite()
            && fallback.raw_delta_j_bits > 0.0,
        "Potts-unsolved fallback must use Horovitz-Fersht PMI: {fallback:?}"
    );
}

#[test]
fn wave2_req2_disulfide_penalty_monotonicity_and_streaming_parity() {
    let centroid = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN");
    let mut parent = centroid.clone();
    parent[6] = Residue::C;
    let mut table = build_uniform_test_table(&centroid, 128.0, -2.0, 0.0);
    table.dms_delta_e[6][Residue::C.as_usize()] = -2.5;
    table.dms_delta_e[6][centroid[6].as_usize()] = 0.0;
    table.dms_delta_e[10][Residue::A.as_usize()] = -0.3;

    let mut c7_sub = parent.clone();
    c7_sub[6] = centroid[6];
    let mut mild_sub = parent.clone();
    mild_sub[10] = Residue::A;
    let to_s = |v: &[Residue]| v.iter().map(|r| r.to_char()).collect::<String>();
    let batch = vec![
        format!("WT:{}", to_s(&parent)),
        format!("C7_SUB:{}", to_s(&c7_sub)),
        format!("MILD:{}", to_s(&mild_sub)),
    ];
    let mut track = PerResidue3dSiteTrack::empty(parent.len());
    track.entries[6].flags.set(Site1dFlags::DISULFIDE);

    let opts = BatchEvalOptions {
        parent_policy: BatchParentPolicy::ForcedVariantParent(&parent),
        site_track: Some(&track),
        ..BatchEvalOptions::default()
    };
    let res = table
        .evaluate_construct_batch_with_options(&batch, opts)
        .expect("batch");
    let c7 = res
        .entries
        .iter()
        .find(|e| e.construct_label == "C7_SUB")
        .expect("C7_SUB");
    let c7_score = c7.composite_score.expect("score");
    assert!(c7.breaks_3d_disulfide && c7_score <= types::DISULFIDE_BREAK_MAX_COMPOSITE_NATS);
    assert_eq!(
        c7.effect_class,
        Some(MutationalEffectClass::Destabilizing3d)
    );
    let expected_td = format!("C7{} (SS-break, {c7_score:+.2})", centroid[6].to_char());
    assert_eq!(c7.primary_edit.as_deref(), Some(expected_td.as_str()));
    for w in res.entries.windows(2) {
        assert!(w[0].composite_score.expect("hi") >= w[1].composite_score.expect("lo"));
    }

    let prepared = table.prepare_batch_evaluator(opts);
    let mut stream_scores = Vec::new();
    prepared
        .evaluate_forced_parent_scores_into(&batch, &mut stream_scores)
        .expect("streaming");
    assert_eq!(stream_scores[1].to_bits(), f64::from(c7_score).to_bits());
}

#[test]
fn wave2_req2_del1_23_masked_indel_sign_coherence_merge_and_cliff_free_core_crossing() {
    let cent_str = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let centroid = parse_seq(cent_str);
    let table = build_uniform_test_table(&centroid, 128.0, -2.5, 0.0);
    // Zero-substitution parent carrying a 2-aa internal deletion (cols 8..10) so col_baselines is
    // empty while parent.indel_indep_bits < 0.
    let mut parent = centroid[..8].to_vec();
    parent.extend_from_slice(&centroid[10..]);
    let mat = materialize_mutation_specs_with_edits(
        &[
            "DEL_1_15=del1-15".to_owned(),
            "DEL_1_23=del1-23".to_owned(),
            "DEL_1_30=del1-30".to_owned(),
        ],
        &parent,
    )
    .expect("materialize");
    let core_span = types::span0_from_inclusive(20, centroid.len() - 1).expect("core span");
    let res = table
        .evaluate_construct_batch_with_options(
            &mat.records,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&parent),
                explicit_edits: Some(&mat.alignments),
                parent_folded_core_cols: Some(core_span),
                ..BatchEvalOptions::default()
            },
        )
        .expect("batch");
    let by_lbl = |lbl: &str| {
        res.entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect(lbl)
    };
    let (d15, d23, d30) = (by_lbl("DEL_1_15"), by_lbl("DEL_1_23"), by_lbl("DEL_1_30"));
    let (s15, s23, s30) = (
        d15.composite_score.expect("s15"),
        d23.composite_score.expect("s23"),
        d30.composite_score.expect("s30"),
    );
    assert!(
        s15 <= 0.0 && s23 <= 0.0 && s30 <= 0.0,
        "scores=({s15}, {s23}, {s30})"
    );
    assert!(
        s30 <= s23 + 1e-4 && s23 <= s15 + 1e-4,
        "d15={s15} d23={s23} d30={s30}"
    );
    let expected_s23_str = format!("{s23:+.2}");
    assert!(
        d23.primary_edit
            .as_deref()
            .is_some_and(|pe| pe.starts_with("del1-23 (-23aa, ") && pe.contains(&expected_s23_str)),
        "del1-23 primary_edit {:?} must match HGVS del1-23 and composite_score {expected_s23_str}",
        d23.primary_edit
    );

    // Multi-deletion merge: parent has two disjoint deletions (cols 8..10 and 16..18); candidate
    // bridges them into a single longer gap.
    let mut parent2 = centroid[..8].to_vec();
    parent2.extend_from_slice(&centroid[10..16]);
    parent2.extend_from_slice(&centroid[18..]);
    let mat2 = materialize_mutation_specs_with_edits(&["BRIDGE=del9-14".to_owned()], &parent2)
        .expect("bridge");
    let res2 = table
        .evaluate_construct_batch_with_options(
            &mat2.records,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&parent2),
                explicit_edits: Some(&mat2.alignments),
                ..BatchEvalOptions::default()
            },
        )
        .expect("bridge batch");
    let bridge = res2.entries.first().expect("bridge entry");
    let bs = bridge.composite_score.expect("bridge score");
    assert!(
        bs <= 0.0,
        "multi-deletion merge must stay non-positive: {bs}"
    );
    let bs_str = format!("{bs:+.2}");
    assert!(
        bridge
            .primary_edit
            .as_deref()
            .is_some_and(|t| t.starts_with("del9-14 (-6aa, ") && t.contains(&bs_str)),
        "bridge primary_edit {:?} must equal composite_score {bs_str}",
        bridge.primary_edit
    );
}

#[test]
fn wave2_req2_self_glocal_truncation_abutting_parent_deletion_is_non_positive() {
    let centroid = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let table = build_uniform_test_table(&centroid, 128.0, -2.5, 0.0);

    // 1. N-terminal truncation abutting a parent internal deletion [10..=11]:
    //    parent = centroid[0..10] + centroid[12..60]; construct = centroid[12..60].
    let mut parent_n = centroid[..10].to_vec();
    parent_n.extend_from_slice(&centroid[12..]);
    let cand_n = centroid[12..].to_vec();
    let fit_n =
        table.evaluate_construct_relative_to_parent_glocal_with_3d(&cand_n, &parent_n, None);
    assert!(
        fit_n.delta_e_indep <= 0.0 && fit_n.delta_e_total <= 0.0,
        "N-term SelfGlocal truncation abutting parent deletion must be non-positive: {fit_n:?}"
    );

    // 2. Symmetric C-terminal truncation abutting a parent internal deletion [48..=49]:
    //    parent = centroid[0..48] + centroid[50..60]; construct = centroid[0..48].
    let mut parent_c = centroid[..48].to_vec();
    parent_c.extend_from_slice(&centroid[50..]);
    let cand_c = centroid[..48].to_vec();
    let fit_c =
        table.evaluate_construct_relative_to_parent_glocal_with_3d(&cand_c, &parent_c, None);
    assert!(
        fit_c.delta_e_indep <= 0.0 && fit_c.delta_e_total <= 0.0,
        "C-term SelfGlocal truncation abutting parent deletion must be non-positive: {fit_c:?}"
    );
}

#[test]
fn wave2_req5_span0_from_inclusive_fail_closed() {
    assert!(types::span0_from_inclusive::<crate::types::CentroidCol>(5, 3).is_none());
    let ok = types::span0_from_inclusive::<crate::types::CentroidCol>(2, 5).expect("valid span");
    assert_eq!(ok.start_usize(), 2);
    assert_eq!(ok.end_usize(), 6);
}

#[test]
fn opt_eval_parity_10state_unmodeled_precedence_and_dual_tower_agreement() {
    use super::FitnessSource;
    use super::types::{
        EffectClassStructuralGuards, MutationalEffectClass as C, MutationalEffectClassInput as I,
    };

    let empty = EffectClassStructuralGuards::EMPTY;
    let unmodeled = empty.with_unmodeled_3d_gap();

    let cases = [
        // Unmodeled IDR positive site (Q52N / H296C) -> MsaFavoredUnmodeled3d (never FavoredConsensus3d).
        (
            1.2,
            Some(1.2),
            None,
            FitnessSource::PvvepDual3dEvo,
            unmodeled,
            C::MsaFavoredUnmodeled3d,
        ),
        // Mixed partial unmodeled multi-mutant -> Unmodeled3d.
        (
            1.0,
            Some(0.8),
            Some(0.8),
            FitnessSource::PvvepDual3dEvo,
            unmodeled,
            C::Unmodeled3d,
        ),
        // Pure EvoOnly / AnalyticalMsaFallback positive -> MsaFavoredUnmodeled3d.
        (
            0.85,
            Some(0.85),
            None,
            FitnessSource::PvvepEvoOnly,
            empty,
            C::MsaFavoredUnmodeled3d,
        ),
        (
            0.85,
            Some(0.85),
            None,
            FitnessSource::AnalyticalMsaFallback,
            empty,
            C::MsaFavoredUnmodeled3d,
        ),
        // Dual-tower disagreement (Y236F: struct3d +3.51 vs evo -0.009) -> NearlyNeutral.
        (
            0.85,
            Some(-0.009),
            Some(3.51),
            FitnessSource::PvvepDual3dEvo,
            empty,
            C::NearlyNeutral,
        ),
        (
            0.75,
            Some(1.5),
            Some(-0.05),
            FitnessSource::PvvepDual3dEvo,
            empty,
            C::NearlyNeutral,
        ),
        // Dual-tower agreement + composite > +0.50 nats -> FavoredConsensus3d.
        (
            0.501,
            Some(0.40),
            Some(0.60),
            FitnessSource::PvvepDual3dEvo,
            empty,
            C::FavoredConsensus3d,
        ),
        // Exact +0.50 and -LN_2 deleterious boundary checks.
        (
            0.50,
            Some(0.50),
            Some(0.50),
            FitnessSource::PvvepDual3dEvo,
            empty,
            C::NearlyNeutral,
        ),
        (
            -0.693,
            Some(-0.693),
            Some(-0.2),
            FitnessSource::PvvepDual3dEvo,
            empty,
            C::NearlyNeutral,
        ),
        (
            -0.694,
            Some(-0.694),
            Some(-0.2),
            FitnessSource::PvvepDual3dEvo,
            empty,
            C::EvolutionarilyIntolerant,
        ),
    ];
    for (comp, evo, s3d, src, guards, expected) in cases {
        assert_eq!(
            C::classify(I {
                composite_score: comp,
                msa_total_delta_e: evo,
                struct3d_delta_e: s3d,
                fitness_source: src,
                guards,
            }),
            expected
        );
    }
}

#[test]
fn opt_eval_parity_epistemic_note_covers_msa_favored_unmodeled_3d() {
    use super::FitnessSource;
    use super::site_context::{BatchLeaderboardMeta, BatchVariantStatus};
    use super::types::{ConstructBatchRankEntry, MutationalEffectClass};

    let entry = ConstructBatchRankEntry {
        rank: Some(1),
        construct_idx: 0,
        construct_label: "Q52N".to_owned(),
        status: BatchVariantStatus::Scored,
        mutated_sites: 1,
        composite_score: Some(1.2),
        evo_delta_e: Some(1.2),
        delta_e_epistatic: Some(0.0),
        delta_e_epi_struct3d: None,
        delta_e_epi_evo: None,
        struct3d_delta_e: None,
        ultraconserved_violations: 0,
        effect_class: Some(MutationalEffectClass::MsaFavoredUnmodeled3d),
        unscored_positions: Vec::new(),
        primary_edit: None,
        site: None,
        delta_mass_da: None,
        breaks_3d_disulfide: false,
        struct3d_status: None,
        unmodeled_3d_sites: Vec::new(),
    };
    let note = BatchLeaderboardMeta::build_epistemic_note(FitnessSource::PvvepDual3dEvo, &[entry])
        .expect("MsaFavoredUnmodeled3d must emit unmodeled-3D epistemic note");
    assert!(
        note.contains("Unmodeled/IDR") && note.contains("cross-species MSA"),
        "epistemic note must disclose unmodeled-3D MSA-only scope: {note}"
    );
}
