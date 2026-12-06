//! Targeted unit tests for Phase 3 (`audit-variant-epistasis`):
//! - `Bug 1.6` (`INV-1`): Explicit `mutations` edit preservation without Gotoh re-alignment
//!   (flank-homologous deletions + tagged expressed parent rebasing across MSA & orphan MPNN).
//! - `Bug 1.7` (`INV-2`): Deletion-masked kept-column parent anchor baseline across `MsaOnly`,
//!   `MsaPlusMpnn3d`, `evaluate_forced_parent_scores_into`, `Auto`, and `SelfGlocal`.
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

fn build_synthetic_mpnn_ddg(len: usize, seed_shift: f32) -> Vec<[f32; 20]> {
    (0..len)
        .map(|i| {
            let mut row = [0.0f32; 20];
            for (a, slot) in row.iter_mut().enumerate() {
                let raw = ((i * 7 + a * 13) % 19) as f32 - 9.0;
                *slot = (raw * 0.25) + seed_shift;
            }
            row
        })
        .collect()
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
    let top = del_row.top_defect.as_deref().unwrap_or("");
    assert!(
        top.contains("DEL 24^25 (-10aa"),
        "Expected exact del(25..=34) junction DEL 24^25 (-10aa) without Gotoh shift, got {top:?}"
    );
    assert!(
        !top.contains("27^28") && !top.contains("H25D"),
        "Gotoh fabricated shift/substitution leaked into top_defect: {top:?}"
    );

    // 2. Orphan Mpnn3dOnly batch with explicit_edits preserves exact del(25..=34), mutated_sites == 10.
    let ref_to_atom: Vec<Option<usize>> = (0..wt.len()).map(Some).collect();
    let ddg = build_synthetic_mpnn_ddg(wt.len(), 0.0);
    let mpnn_res = evaluate_mpnn_3d_only_batch_with_3d_options(
        &wt,
        &ref_to_atom,
        &ddg,
        &mat.records,
        Mpnn3dOnlyOptions {
            explicit_edits: Some(&mat.alignments),
            ..Mpnn3dOnlyOptions::default()
        },
    )
    .expect("orphan mpnn batch");
    let mpnn_del = mpnn_res
        .entries
        .iter()
        .find(|e| e.construct_label == "DEL25_34")
        .expect("DEL25_34");
    assert_eq!(mpnn_del.mutated_sites, 10);
    let mpnn_top = mpnn_del.top_defect.as_deref().unwrap_or("");
    assert!(
        mpnn_top.contains("24^25") || mpnn_top.contains("25..=34") || mpnn_top.contains("25-34"),
        "Orphan MPNN batch must preserve exact del(25..=34), got {mpnn_top:?}"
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
        del.top_defect
            .as_deref()
            .unwrap_or("")
            .contains("DEL 44^45 (-10aa"),
        "Tagged expressed cargo deletion must report expressed junction DEL 44^45 (-10aa), got {:?}",
        del.top_defect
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
        del_msa.msa_delta_e.expect("msa") <= 0.0,
        "Pure deletion msa_delta_e must be <= 0.0, got {:?}",
        del_msa.msa_delta_e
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
fn bug_1_7_deletion_anchor_mpnn_auto_and_self_glocal() {
    let (parent, table, mat) = build_diverged_parent_fixture();

    let col_map: Vec<Option<usize>> = (0..100).map(Some).collect();
    let ddg = build_synthetic_mpnn_ddg(100, -0.5);
    let scale = MpnnEnsembleScale {
        sigma_msa: 2.0,
        sigma_mpnn: 1.0,
        alpha: 2.0,
        shared_pairs: 1000,
        mapped_positions: 100,
        total_aligned_positions: 100,
        msa_context: MsaFusionContext::new_sanitized(120.0, 0.75),
        gemme_w_epi: 0.4,
    };
    let mpnn_ctx = BatchMpnnContext {
        scale,
        col_to_mpnn_atom: &col_map,
        ref_to_mpnn_atom: Some(&col_map),
        ddg_log_odds: &ddg,
        atom_reliability: None,
        model_label: Some("ProteinMPNN"),
        site_safety: EpistasisSiteSafetyContext::default(),
    };
    for policy in [
        BatchParentPolicy::ForcedVariantParent(&parent),
        BatchParentPolicy::Auto,
    ] {
        let res = table
            .evaluate_construct_batch_with_options(
                &mat.records,
                BatchEvalOptions {
                    parent_policy: policy,
                    mpnn_context: Some(mpnn_ctx),
                    explicit_edits: Some(&mat.alignments),
                    ..BatchEvalOptions::default()
                },
            )
            .expect("mpnn batch");
        let del = res
            .entries
            .iter()
            .find(|e| e.construct_label == "DEL50_100")
            .expect("DEL50_100");
        assert_eq!(del.delta_e_epistatic, Some(0.0));
        assert!(del.msa_delta_e.expect("msa") <= 0.0);
        assert!(del.composite_score.expect("comp") <= 0.0);
        assert!(
            del.mpnn_3d_delta_e.unwrap_or(0.0).abs() <= 1e-5,
            "Pure deletion must have 0.0 mpnn_3d_delta_e drift under {policy:?}, got {:?}",
            del.mpnn_3d_delta_e
        );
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
    assert!(
        (dbl.delta_e_epistatic.expect("epi") - expected_dj).abs() <= 1e-5,
        "Double-mutant delta_e_epistatic must equal shrunk_multi_mutant_delta_j_bits"
    );
    let additive_comp = s1.composite_score.expect("s1") + s2.composite_score.expect("s2");
    assert!(
        ((dbl.composite_score.expect("dbl") - additive_comp) - expected_dj).abs() <= 1e-5,
        "Double-mutant composite_score must add exact Potts Delta J"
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
            MutationalEffectClass::EvolutionarilyIntolerant,
            "evolutionarily_intolerant",
        ),
        (MutationalEffectClass::CovalentPtmGap, "covalent_ptm_gap"),
        (MutationalEffectClass::DiscordantMsa3d, "discordant_msa_3d"),
        (MutationalEffectClass::Unmodeled3d, "unmodeled_3d"),
        (MutationalEffectClass::NearlyNeutral, "nearly_neutral"),
        (MutationalEffectClass::Beneficial, "beneficial"),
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
            mpnn_3d_delta_e: Some(-1.4),
            fitness_source: FitnessSource::MsaPlusMpnn3d,
            guards: empty,
        }),
        MutationalEffectClass::DiscordantMsa3d
    );
    // Catastrophic 3D clash ceiling (composite < -2.0) transitions monotonically to Destabilizing3d.
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -2.5,
            msa_total_delta_e: Some(0.2),
            mpnn_3d_delta_e: Some(-4.0),
            fitness_source: FitnessSource::MsaPlusMpnn3d,
            guards: empty,
        }),
        MutationalEffectClass::Destabilizing3d
    );
    // Direction B: strong evolutionary intolerance masked by favorable apo MPNN without metal lock.
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -0.3,
            msa_total_delta_e: Some(-2.5),
            mpnn_3d_delta_e: Some(1.2),
            fitness_source: FitnessSource::MsaPlusMpnn3d,
            guards: empty,
        }),
        MutationalEffectClass::DiscordantMsa3d
    );
    // Verified metal-ligand hard lock prevents softening Direction B.
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -0.3,
            msa_total_delta_e: Some(-2.5),
            mpnn_3d_delta_e: Some(1.2),
            fitness_source: FitnessSource::MsaPlusMpnn3d,
            guards: empty.with_metal_ligand(),
        }),
        MutationalEffectClass::EvolutionarilyIntolerant
    );
    // Confirmed 3D unfolding takes precedence over CovalentPtmGap (e.g. S65T:V163P).
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -7.0,
            msa_total_delta_e: Some(-2.0),
            mpnn_3d_delta_e: Some(-5.0),
            fitness_source: FitnessSource::MsaPlusMpnn3d,
            guards: empty.with_covalent_ptm_gap(),
        }),
        MutationalEffectClass::Destabilizing3d
    );
    // General unmodeled 3D gap prevents false NearlyNeutral certification, but yields to strong MSA intolerance.
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -0.2,
            msa_total_delta_e: Some(-0.2),
            mpnn_3d_delta_e: None,
            fitness_source: FitnessSource::MsaPlusMpnn3d,
            guards: empty.with_unmodeled_3d_gap(),
        }),
        MutationalEffectClass::Unmodeled3d
    );
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -2.0,
            msa_total_delta_e: Some(-2.0),
            mpnn_3d_delta_e: None,
            fitness_source: FitnessSource::MsaPlusMpnn3d,
            guards: empty.with_unmodeled_3d_gap(),
        }),
        MutationalEffectClass::EvolutionarilyIntolerant
    );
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
        del_m21.msa_delta_e.expect("msa") < 0.0,
        "explicit cargo Met1 deletion must not be silently erased by initiator_norm, got {:?}",
        del_m21.msa_delta_e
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
        wt_b.msa_delta_e,
        Some(0.0),
        "pre-cleaved cargo WT control must not gain phantom Met1 credit"
    );
    let (exp_indep, _) = table.site_delta_e_parts(2, Residue::A);
    assert!(
        (sub_b.msa_delta_e.expect("sub msa") - exp_indep).abs() < 1e-4,
        "pre-cleaved cargo substitution must match exact site_delta_e without phantom Met1 bias (got {:?}, expected {exp_indep})",
        sub_b.msa_delta_e
    );
}

#[test]
fn bug_1_6_untagged_orphan_mpnn_preserves_terminal_insertions() {
    let wt = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEHSSQWEKLMNDSSVWYACDEFGHIKLMNPQRSTVWY");
    let ref_to_atom: Vec<Option<usize>> = (0..wt.len()).map(Some).collect();
    let ddg = build_synthetic_mpnn_ddg(wt.len(), 0.0);
    let specs = vec![
        "N_EXT=ins0GGG".to_owned(),
        format!("C_EXT=ins{}GGG", wt.len()),
    ];
    let mat = materialize_mutation_specs_with_edits(&specs, &wt).expect("mat");
    let res = evaluate_mpnn_3d_only_batch_with_3d_options(
        &wt,
        &ref_to_atom,
        &ddg,
        &mat.records,
        Mpnn3dOnlyOptions {
            explicit_edits: Some(&mat.alignments),
            ..Mpnn3dOnlyOptions::default()
        },
    )
    .expect("mpnn batch");
    for lbl in ["N_EXT", "C_EXT"] {
        let entry = res
            .entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .expect(lbl);
        assert_eq!(
            entry.status,
            BatchVariantStatus::UnscoredOutsideCoverage,
            "{lbl} pure terminal insertion must report UnscoredOutsideCoverage"
        );
        assert_eq!(
            entry.mutated_sites, 3,
            "{lbl} must preserve all 3 inserted residues"
        );
        assert_ne!(
            entry.top_defect.as_deref(),
            Some("WT"),
            "{lbl} must never be misreported as WT"
        );
    }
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

    let dms_msa = table
        .scan_windowed_dms_with_options(Some(&parent), 5, 9, 20, None, None)
        .expect("dms scan");
    let dms_dbl = dms_msa
        .top_double_mutants
        .iter()
        .find(|d| d.mutation_code == "A5V+K9E")
        .expect("A5V+K9E double in dms_window (MsaOnly)");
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
        (dms_dbl.composite_score - b_comp).abs() <= 1e-3,
        "MsaOnly dms_window ({}) vs batch ({b_comp}) mismatch",
        dms_dbl.composite_score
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
fn wave2_req1_dms_window_batch_potts_double_mutant_mpnn3d_and_pmi_fallback() {
    let mut table = build_coupled_potts_table(20, 4, 8);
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

    let ddg = build_synthetic_mpnn_ddg(parent.len(), -0.1);
    let mapping: Vec<Option<usize>> = (0..parent.len()).map(Some).collect();
    let rel = vec![
        SiteFusionReliability {
            hse_up: 14,
            confidence: SiteStructuralConfidence::ExperimentalOrdered,
            membrane: SiteMembraneContext::SOLUBLE,
            circular_variance: OptionalUnitQ8::NONE,
            patch_conservation: OptionalUnitQ8::NONE,
        };
        parent.len()
    ];
    let mpnn_ctx = BatchMpnnContext {
        scale: MpnnEnsembleScale {
            sigma_msa: 1.4,
            sigma_mpnn: 1.0,
            alpha: 1.2,
            shared_pairs: parent.len() * 19,
            mapped_positions: parent.len(),
            total_aligned_positions: parent.len(),
            msa_context: MsaFusionContext::new_sanitized(128.0, 1.0),
            gemme_w_epi: 0.0,
        },
        col_to_mpnn_atom: &mapping,
        ref_to_mpnn_atom: Some(&mapping),
        ddg_log_odds: &ddg,
        atom_reliability: Some(&rel),
        model_label: Some("ProteinMPNN"),
        site_safety: EpistasisSiteSafetyContext::default(),
    };
    let dms_3d = table
        .scan_windowed_dms_with_options(Some(&parent), 5, 9, 20, None, Some(mpnn_ctx))
        .expect("dms 3d");
    let dms_dbl_3d = dms_3d
        .top_double_mutants
        .iter()
        .find(|d| d.mutation_code == "A5V+K9E")
        .expect("A5V+K9E double in dms_window (MsaPlusMpnn3d)");
    let batch_3d = table
        .evaluate_construct_batch_with_options(
            &batch,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&parent),
                mpnn_context: Some(mpnn_ctx),
                pairwise_epistasis: BatchPairwiseEpistasisMode::PottsPairwise,
                ..BatchEvalOptions::default()
            },
        )
        .expect("MsaPlusMpnn3d batch");
    let b_dbl_3d = batch_3d
        .entries
        .iter()
        .find(|e| e.construct_label == "DBL")
        .expect("DBL 3D");
    assert!(
        (dms_dbl_3d.composite_score - b_dbl_3d.composite_score.expect("3D score")).abs() <= 1e-3,
        "MsaPlusMpnn3d dms_window ({}) vs batch ({:?}) mismatch",
        dms_dbl_3d.composite_score,
        b_dbl_3d.composite_score
    );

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
            super::evaluator::PairwiseMpnnSiteWeights::default(),
            super::evaluator::PairwiseMpnnSiteWeights::default(),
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
fn wave2_req2_disulfide_penalty_monotonicity_orphan_mpnn_and_streaming_parity() {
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
    assert!(c7.breaks_3d_disulfide && c7_score <= types::DISULFIDE_BREAK_MAX_COMPOSITE_BITS);
    assert_eq!(
        c7.effect_class,
        Some(MutationalEffectClass::Destabilizing3d)
    );
    let expected_td = format!("C7{} (SS-break, {c7_score:+.2})", centroid[6].to_char());
    assert_eq!(c7.top_defect.as_deref(), Some(expected_td.as_str()));
    for w in res.entries.windows(2) {
        assert!(w[0].composite_score.expect("hi") >= w[1].composite_score.expect("lo"));
    }

    let prepared = table.prepare_batch_evaluator(opts);
    let mut stream_scores = Vec::new();
    prepared
        .evaluate_forced_parent_scores_into(&batch, &mut stream_scores)
        .expect("streaming");
    assert_eq!(stream_scores[1].to_bits(), f64::from(c7_score).to_bits());

    let ref_to_atom: Vec<Option<usize>> = (0..parent.len()).map(Some).collect();
    let mut ddg = vec![[0.0f32; 20]; parent.len()];
    ddg[6][centroid[6].as_usize()] = 1.8;
    let mpnn_res = evaluate_mpnn_3d_only_batch_with_3d_options(
        &parent,
        &ref_to_atom,
        &ddg,
        &batch,
        Mpnn3dOnlyOptions {
            site_track: Some(&track),
            ..Mpnn3dOnlyOptions::default()
        },
    )
    .expect("orphan mpnn batch");
    let mc7 = mpnn_res
        .entries
        .iter()
        .find(|e| e.construct_label == "C7_SUB")
        .expect("mpnn C7_SUB");
    assert!(mc7.breaks_3d_disulfide);
    assert!(mc7.composite_score.expect("mpnn score") <= types::DISULFIDE_BREAK_MAX_COMPOSITE_BITS);
    assert!(
        mc7.top_defect
            .as_deref()
            .is_some_and(|t| t.contains("SS-break"))
    );
    for w in mpnn_res.entries.windows(2) {
        assert!(w[0].composite_score.expect("hi") >= w[1].composite_score.expect("lo"));
    }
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
        d23.top_defect
            .as_deref()
            .is_some_and(|td| td.contains(&expected_s23_str)),
        "del1-23 top_defect {:?} must match composite_score {expected_s23_str}",
        d23.top_defect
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
            .top_defect
            .as_deref()
            .is_some_and(|t| t.contains(&bs_str)),
        "bridge top_defect {:?} must equal composite_score {bs_str}",
        bridge.top_defect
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
