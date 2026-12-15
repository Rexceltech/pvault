use super::*;
use pvault_core::biophysics::pvvep::{
    DualGraphTensors, IndelRegisterPolicy, Pvvep07DefaultIndelMode, Pvvep07FusionConfig,
    Pvvep07TowerOutput,
};

fn residues_from_ascii(s: &str) -> Vec<Residue> {
    s.bytes()
        .map(|b| Residue::from_ascii(b).expect("canonical residue"))
        .collect()
}

fn empty_tower_output(l: usize) -> Pvvep07TowerOutput {
    Pvvep07TowerOutput {
        seq_len: l,
        k_neighbors: 0,
        h_i: vec![[0.0_f32; 20]; l],
        j_ij: Vec::new(),
        hopfield: None,
        indel_hmm_logits: vec![[-1.0_f32, -1.0, -1.0, -1.0]; l],
        ins_aa_logits: vec![[0.0_f32; 20]; l],
        graph: DualGraphTensors {
            seq_len: l,
            k_neighbors: 0,
            nbr_idx: Vec::new(),
            edge_mask: Vec::new(),
            has_3d_edge: Vec::new(),
            rev_edge_slot: Vec::new(),
            apc_mi_val: Vec::new(),
        },
    }
}

fn synthetic_v5_landscape(seq: &str, with_evo: bool, with_3d: bool) -> PvvepProteinLandscape {
    let ref_residues = residues_from_ascii(seq);
    let l = ref_residues.len();
    let wt_aa = residues_to_aa_u8(&ref_residues);
    let wt_ascii: Vec<u8> = ref_residues.iter().map(|r| r.to_char() as u8).collect();
    let make_matrix = |pos_val: f32, neg_val: f32| {
        let mut m = vec![[0.0_f32; 20]; l];
        for (i, row) in m.iter_mut().enumerate() {
            let wt = usize::from(wt_aa[i]);
            for (a, slot) in row.iter_mut().enumerate() {
                if a != wt {
                    *slot = if a == 0 { pos_val } else { neg_val };
                }
            }
        }
        m
    };
    let s3d_tilde = with_3d.then(|| make_matrix(1.2, -0.8));
    let s_msa_tilde = with_evo.then(|| make_matrix(0.5, -1.1));
    let alpha_3d = vec![
        if with_3d {
            if with_evo { 0.4_f32 } else { 1.0_f32 }
        } else {
            0.0_f32
        };
        l
    ];
    let beta_evo = vec![
        if with_evo {
            if with_3d { 0.6_f32 } else { 1.0_f32 }
        } else {
            0.0_f32
        };
        l
    ];
    let mut fused_single_de = vec![[0.0_f32; 20]; l];
    for i in 0..l {
        for a in 0..20 {
            let v3 = s3d_tilde.as_ref().map_or(0.0, |m| m[i][a]);
            let ve = s_msa_tilde.as_ref().map_or(0.0, |m| m[i][a]);
            fused_single_de[i][a] = alpha_3d[i] * v3 + beta_evo[i] * ve;
        }
    }
    let s3d_tower = with_3d.then(|| empty_tower_output(l));
    let evo_tower = with_evo.then(|| empty_tower_output(l));
    let struct3d_cond_logits = s3d_tower.as_ref().map(|t| t.h_i.clone());
    let evo_cond_logits = evo_tower.as_ref().map(|t| t.h_i.clone());
    let fused = Pvvep07FusedOutput {
        seq_len: l,
        rms_min_scale: Pvvep07FusionConfig::default().rms_min_scale,
        indel_reg_policy: IndelRegisterPolicy::default(),
        default_indel_mode: Pvvep07DefaultIndelMode::HybridS2,
        fusion_indel_phys3d_alpha: 0.0,
        s3d_potts_temp: 1.0,
        evo_potts_temp: 1.0,
        struct3d: s3d_tower,
        evo: evo_tower,
        sigma_3d: with_3d.then_some(1.5_f32),
        sigma_evo: with_evo.then_some(2.0_f32),
        alpha_3d,
        beta_evo,
        pillar_3d_nn_scale: vec![if with_3d { 1.0_f32 } else { 0.0_f32 }; l],
        pillar_evo_nn_scale: vec![if with_evo { 1.0_f32 } else { 0.0_f32 }; l],
        s_3d_tilde: s3d_tilde,
        s_msa_tilde,
        fused_single_de,
        cached_wt_aa: wt_aa.clone(),
        struct3d_cond_logits,
        evo_cond_logits,
    };
    let fitness_source = match (with_3d, with_evo) {
        (true, true) => FitnessSource::PvvepDual3dEvo,
        (false, true) => FitnessSource::PvvepEvoOnly,
        (true, false) => FitnessSource::Pvvep3dOnly,
        (false, false) => FitnessSource::AnalyticalMsaFallback,
    };
    PvvepProteinLandscape {
        ref_residues,
        wt_aa,
        wt_ascii,
        neural: LandscapeNeuralOutput::V7(Box::new(fused)),
        default_indel_mode: Pvvep07DefaultIndelMode::HybridS2,
        ref_to_atom: (0..l).map(Some).collect(),
        struct3d_col_covered: vec![with_3d; l],
        msa_col_covered: vec![with_evo; l],
        analytical_msa: None,
        analytical_3d: None,
        cofactor_blind_atom_mask: vec![false; l],
        template_mismatch_atom_mask: vec![false; l],
        fitness_source,
        vep_model_label: "PVVEP07".to_owned(),
        neff: if with_evo { 25.0 } else { 1.0 },
    }
}

#[test]
fn landscape_decomposed_units_and_safety_masks_hold() {
    let mut land = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", true, true);
    // Exact WT -> 0.0
    let wt = land.score_substitutions(&[]).expect("wt score");
    assert_eq!(wt.delta_e_total, 0.0);
    assert_eq!(wt.struct3d_delta_e, Some(0.0));
    assert_eq!(wt.evo_indep_bits, Some(0.0));

    // Single mutant: M1A (alt = 0 -> positive 3D + positive evo)
    let m1a = land.score_substitutions(&[(0, 0)]).expect("M1A score");
    assert!(m1a.delta_e_total > 0.0);
    assert_eq!(m1a.delta_e_epistatic, 0.0);
    assert!((m1a.struct3d_delta_e.expect("3d nats") - 1.8).abs() < 1e-4);
    assert!(
        (m1a.evo_indep_bits.expect("evo bits") - (0.5 * 2.0 * core::f32::consts::LOG2_E)).abs()
            < 1e-3
    );

    // Cofactor-blind atom mask clamps positive apo-3D credit to 0.0.
    land.cofactor_blind_atom_mask[0] = true;
    let m1a_blind = land.score_substitutions(&[(0, 0)]).expect("cofactor blind");
    assert_eq!(m1a_blind.struct3d_delta_e, Some(0.0));

    // Template-mismatch mask under dual-tower falls back to Evo pillar alone.
    land.cofactor_blind_atom_mask[0] = false;
    land.template_mismatch_atom_mask[1] = true;
    let d2a = land
        .score_substitutions(&[(1, 0)])
        .expect("template mismatch dual");
    assert!(d2a.has_template_mismatch_abstained);
    assert_eq!(d2a.struct3d_delta_e, None);
    assert!(d2a.evo_indep_bits.is_some());

    // Template-mismatch mask under 3D-only abstains cleanly (`None`).
    let mut land_3d = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", false, true);
    land_3d.template_mismatch_atom_mask[1] = true;
    assert!(land_3d.score_substitutions(&[(1, 0)]).is_none());
}

#[test]
fn landscape_indel_and_windowed_dms_respect_locks_and_redox_note() {
    let land = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", true, true);
    let del_seq = residues_from_ascii("MDEFGHIKLMQRSTVWYD");
    let del_bits = land.score_indel_bits(&del_seq, false).expect("indel score");
    assert!(del_bits.is_finite());

    let mut locked = vec![false; 20];
    locked[2] = true; // Lock position 3 (1-based)
    let report = scan_pvvep_windowed_dms(&PvvepWindowedDmsRequest {
        landscape: &land,
        target_frame: PvvepDmsTargetFrame::Construct,
        span_start_1idx: 1,
        span_end_1idx: 5,
        top_k: 10,
        hoisted: None,
        extra_locked_construct_mask: Some(&locked),
        redox_regime: CompartmentRedoxRegime::OxidizingDisulfide,
    })
    .expect("dms report");
    assert_eq!(report.fitness_source, Some(FitnessSource::PvvepDual3dEvo));
    assert_eq!(report.locked_positions, vec![3]);
    assert_eq!(report.mutable_columns_count, 4);
    assert!(!report.top_single_mutants.is_empty());
    assert!(
        report
            .top_single_mutants
            .iter()
            .all(|m| m.construct_pos.map(ConstructPos1::get) != Some(3))
    );
}

#[test]
fn template_mismatch_fail_closed_and_dms_unaligned_accounting() {
    // 1. Dual-tower site with template mismatch AND uncovered MSA column must abstain (`None`).
    let mut land = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", true, true);
    land.template_mismatch_atom_mask[1] = true;
    land.msa_col_covered[1] = false;
    assert!(
        land.score_substitutions(&[(1, 0)]).is_none(),
        "template mismatch on MSA-uncovered column must abstain cleanly"
    );
    assert!(!land.can_score_site(1));

    // 2. Site uncovered by both MSA and 3D (unmodeled) must be classified into `unaligned_positions`
    //    and excluded from `mutable_columns_count` in windowed DMS even when `has_evo() == true`.
    land.msa_col_covered[3] = false;
    land.ref_to_atom[3] = None;
    assert!(!land.can_score_site(3));

    let dms = scan_pvvep_windowed_dms(&PvvepWindowedDmsRequest {
        landscape: &land,
        target_frame: PvvepDmsTargetFrame::Construct,
        span_start_1idx: 1,
        span_end_1idx: 5,
        top_k: 10,
        hoisted: None,
        extra_locked_construct_mask: None,
        redox_regime: CompartmentRedoxRegime::ReducingCytosol,
    })
    .expect("dms report");
    assert_eq!(dms.unaligned_positions, vec![2, 4]);
    assert_eq!(dms.window_cols, 3);
    assert_eq!(dms.mutable_columns_count, 3);
    assert_eq!(dms.locked_columns_count, 0);
    assert_eq!(
        usize::from(dms.window_cols) + dms.unaligned_positions.len(),
        5
    );
    assert_eq!(dms.evaluated_single_mutants, 3 * 19);
}

#[test]
fn multi_mutant_primary_edit_selects_worst_site_and_uses_nats_for_3d_only() {
    let mut land_3d = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", false, true);
    // Construct a benign first mutation (pos 0 -> A = +0.5 nats) and a catastrophic second
    // mutation (pos 1 -> A = -4.0 nats) under `Pvvep3dOnly`.
    if let LandscapeNeuralOutput::V7(ref mut fused) = land_3d.neural {
        fused.sigma_3d = Some(1.0);
        fused.alpha_3d.fill(1.0);
        fused.beta_evo.fill(0.0);
        fused.fused_single_de[0][0] = 0.5;
        fused.fused_single_de[1][0] = -4.0;
        if let Some(ref mut s3d) = fused.s_3d_tilde {
            s3d[0][0] = 0.5;
            s3d[1][0] = -4.0;
        }
    }
    let ref_res = land_3d.ref_residues.clone();
    let muts = [(0usize, 0u8), (1usize, 0u8)];
    let combined = land_3d
        .score_substitutions(&muts)
        .expect("3d-only double mutant");
    let primary = select_batch_substitution_primary_edit(
        &land_3d,
        &ref_res,
        None,
        SiteTrackFrameSpan {
            raw_parent_len: ref_res.len(),
            cargo_offset0: 0,
            cargo_len: ref_res.len(),
        },
        &muts,
        &combined,
    )
    .0
    .expect("primary edit");
    let rendered = primary.render();
    // Must blame catastrophic site 2 (D2A) rather than benign first mutation M1A, and display
    // exact nat units (-4.00 nats), NOT bit-scaled (-5.77 nats).
    assert!(
        rendered.contains("D2A") && rendered.contains("-4.00 nats"),
        "expected D2A (-4.00 nats), got: {rendered}"
    );
}

#[test]
fn pvvep_msa_stage_ctx_intersects_candidate_and_universe_masks() {
    use pvault_storage::backend::LocalMmapStorage;

    let mut cand = roaring::RoaringBitmap::new();
    cand.extend([1u32, 2, 3, 4]);
    let mut univ = roaring::RoaringBitmap::new();
    univ.extend([3u32, 4, 5, 6]);

    let both =
        PvvepMsaStageCtx::<LocalMmapStorage>::intersect_filtered_seqs(Some(&cand), Some(&univ))
            .expect("intersection");
    assert_eq!(both.iter().collect::<Vec<_>>(), vec![3, 4]);

    let univ_only =
        PvvepMsaStageCtx::<LocalMmapStorage>::intersect_filtered_seqs(None, Some(&univ))
            .expect("universe only");
    assert_eq!(univ_only.iter().collect::<Vec<_>>(), vec![3, 4, 5, 6]);
    assert!(PvvepMsaStageCtx::<LocalMmapStorage>::intersect_filtered_seqs(None, None).is_none());
}

fn build_tagged_disulfide_test_track(len: usize) -> pvault_core::epistasis::PerResidue3dSiteTrack {
    use pvault_core::epistasis::{PerResidue3dSiteTrack, Residue3dSiteEntry};

    let mut track = PerResidue3dSiteTrack {
        entries: vec![Residue3dSiteEntry::default(); len],
    };
    track.entries[24].flags = Site1dFlags::DISULFIDE;
    track.entries[24].disulfide_partner_pos1 = ConstructPos1::new(34);
    track.entries[33].flags = Site1dFlags::DISULFIDE;
    track.entries[33].disulfide_partner_pos1 = ConstructPos1::new(25);
    track.entries[21].flags = Site1dFlags::DISULFIDE; // inter-chain half-cystine (partner = None)
    track
}

#[test]
fn batch_leaderboard_normalizes_tagged_parent_preserves_disulfide_locks_and_dedups_redox() {
    use pvault_core::biophysics::{ConstructCompartmentIntent, DISULFIDE_BOND_H2_MONO_DA};
    use pvault_core::epistasis::DISULFIDE_BREAK_MAX_COMPOSITE_BITS;

    let tag = "MGSSHHHHHHSSGENLYFQG"; // 20-aa N-terminal His6-TEV cassette
    let cargo = "MDEFCGHIKLMNPCRSTVWY"; // 20-aa cargo: Cys at cargo 5 & 14 (expressed 25 & 34)
    let expressed = format!("{tag}{cargo}");
    let expressed_res = residues_from_ascii(&expressed);
    let land = synthetic_v5_landscape(cargo, true, true);
    let track = build_tagged_disulfide_test_track(expressed_res.len());

    let seqs = vec![
        format!("wt_tagged:{expressed}"),
        format!("c25a:{tag}MDEFAGHIKLMNPCRSTVWY"),
        format!("c25a_c34a:{tag}MDEFAGHIKLMNPARSTVWY"),
        format!("interchain_d22a:{tag}MAEFCGHIKLMNPCRSTVWY"),
        format!("del_c25:{tag}MDEFGHIKLMNPCRSTVWY"),
    ];
    let query = ConstructAuditQuery {
        intent: ConstructCompartmentIntent::Secreted,
        ..ConstructAuditQuery::new(&expressed)
    };
    let (_meta, entries) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land,
        query: &query,
        seqs: &seqs,
        expressed_parent_residues: Some(&expressed_res),
        site_track: Some(&track),
        invalid_entry_indices: &[],
        explicit_edits: None,
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: None,
    })
    .expect("batch eval succeeds")
    .expect("stays in ParentAnchored");
    let by_label = |lbl: &str| {
        entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .unwrap_or_else(|| panic!("missing entry {lbl}"))
    };

    // 1. Exact tagged WT scores 0.0 bits, 0.0 Da, 0 mutations.
    let wt = by_label("wt_tagged");
    assert_eq!(wt.status, BatchVariantStatus::Scored);
    assert_eq!(
        (wt.mutated_sites, wt.composite_score, wt.delta_mass_da),
        (0, Some(0.0), Some(0.0))
    );

    // 2. Single disulfide break C25A receives expressed-frame penalty & Destabilizing3d + 1 H2 Da.
    let c25a = by_label("c25a");
    assert!(
        c25a.composite_score
            .is_some_and(|s| s <= DISULFIDE_BREAK_MAX_COMPOSITE_BITS)
    );
    assert_eq!(
        c25a.effect_class,
        Some(MutationalEffectClass::Destabilizing3d)
    );
    assert!(
        c25a.primary_edit
            .as_deref()
            .is_some_and(|p| p.contains("C25A"))
    );
    let expected_c_to_a = monoisotopic_mass_da_for_residues(&[Residue::A]).unwrap_or(0.0)
        - monoisotopic_mass_da_for_residues(&[Residue::C]).unwrap_or(0.0);
    assert!(
        (c25a.delta_mass_da.expect("c25a dm") - (expected_c_to_a + DISULFIDE_BOND_H2_MONO_DA))
            .abs()
            < 1e-2
    );

    // 3. Double-partner disulfide break (C25A + C34A) deduplicates to 1 broken bond (+2.01565 Da).
    let both = by_label("c25a_c34a");
    let expected_both_dm = 2.0 * expected_c_to_a + DISULFIDE_BOND_H2_MONO_DA;
    assert!((both.delta_mass_da.expect("double dm") - expected_both_dm).abs() < 1e-2);

    // 4. Inter-chain disulfide flag (partner = None) contributes 0 intra-chain H2 redox delta.
    let ic = by_label("interchain_d22a");
    let expected_d_to_a = monoisotopic_mass_da_for_residues(&[Residue::A]).unwrap_or(0.0)
        - monoisotopic_mass_da_for_residues(&[Residue::D]).unwrap_or(0.0);
    assert!((ic.delta_mass_da.expect("interchain dm") - expected_d_to_a).abs() < 1e-2);

    // 5. Deletion hitting C25 emits expressed-frame `del25` and applies disulfide penalty.
    let del = by_label("del_c25");
    assert_eq!(del.status, BatchVariantStatus::Scored);
    assert!(
        del.composite_score
            .is_some_and(|s| s <= DISULFIDE_BREAK_MAX_COMPOSITE_BITS)
    );
    assert!(
        del.primary_edit
            .as_deref()
            .is_some_and(|p| p.contains("25"))
    );
}

#[test]
fn batch_leaderboard_classifies_empty_nucleotide_and_unaligned_outliers() {
    let cargo = "MDEFGHIKLMNPQRSTVWYD";
    let land = synthetic_v5_landscape(cargo, true, true);
    let seqs = vec![
        format!("wt:{cargo}"),
        "empty:".to_owned(),
        "dna_input:ATGCGTACGTAGCTAGCTAGCGATCGAT".to_owned(),
        "unrelated:WWWWWWWWWWWWWWWWWWWW".to_owned(),
    ];
    let query = ConstructAuditQuery::new(cargo);
    let (_meta, entries) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land,
        query: &query,
        seqs: &seqs,
        expressed_parent_residues: None,
        site_track: None,
        invalid_entry_indices: &[],
        explicit_edits: None,
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: None,
    })
    .expect("batch eval succeeds")
    .expect("stays in ParentAnchored");

    let by_label = |lbl: &str| {
        entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .unwrap_or_else(|| panic!("missing entry {lbl}"))
    };
    assert_eq!(by_label("wt").status, BatchVariantStatus::Scored);
    assert_eq!(by_label("wt").rank, Some(1));

    let empty = by_label("empty");
    assert_eq!(
        empty.status,
        BatchVariantStatus::Outlier(BatchOutlierKind::EmptySequence)
    );
    assert_eq!(empty.rank, None);
    assert_eq!(empty.delta_mass_da, None);

    let dna = by_label("dna_input");
    assert_eq!(
        dna.status,
        BatchVariantStatus::Outlier(BatchOutlierKind::NucleotideLike)
    );
    assert_eq!(dna.rank, None);

    let unrel = by_label("unrelated");
    assert_eq!(
        unrel.status,
        BatchVariantStatus::Outlier(BatchOutlierKind::UnalignedOutlier)
    );
    assert_eq!(unrel.rank, None);
}

fn eval_v5_evo_m1a_bits(
    v5_view: &pvault_core::biophysics::pvvep::Pvvep07WeightsView<'_>,
    wt_aa: &[u8],
    bundle: &pvault_query::dms_scoring::vep_features::EvoV5FeatureBundle,
) -> f64 {
    let inp = Pvvep07ProteinInput {
        seq_len: wt_aa.len(),
        crop_start: 0,
        orig_len: wt_aa.len(),
        struct_3d: None,
        struct_3d_extra: None,
        evo_msa: Some(bundle.as_v5_input()),
        regime_override: None,
    };
    let mut v5_scratch = Pvvep07Scratch::new();
    let evo =
        run_pvvep07_evo_forward(v5_view, &inp, Some(wt_aa), &mut v5_scratch).expect("evo forward");
    let fused =
        fuse_pvvep07_towers(None, Some(evo), wt_aa, &inp, v5_view.config().fusion).expect("fuse");
    fused
        .score_substitutions_decomposed(wt_aa, &[(0, 0)])
        .delta_e_total_bits
}

fn build_gamma_test_vault_and_model(
    wt: &str,
    boltz_wt_gamma0: f32,
) -> (
    tempfile::TempDir,
    VaultReader<pvault_storage::backend::LocalMmapStorage>,
    MappedPvvepModel,
) {
    use pvault_core::biophysics::pvvep::{SyntheticPvvep07Spec, build_synthetic_pvvep07_buf};
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID GAMMA_TEST\nWT {wt}\n\
         H1 MDEFGHIKLMNPQRSTVWYA\nH2 MDEFGHIKLMNPQRSTAWYK\n\
         H3 MDEFGHIKLMAPQRSTVWYK\nH4 MDEFGHIKAMNPQRSTVWYK\n//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse sto");
    let vault_path = tmp.path().join("gamma.pvault");
    writer.finish(&vault_path).expect("finish vault");
    let reader =
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("open vault");

    let model_path = tmp.path().join("v5_gamma025.pvvep");
    let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        hidden_dim: 16,
        s3d_num_layers: 0,
        evo_num_layers: 1,
        k_neighbors: 4,
        partner_k_neighbors: 2,
        evo_use_gauss_dca_skip: false,
        boltz_wt_gamma0,
        seed: 0x6A44_A025,
        ..SyntheticPvvep07Spec::default()
    });
    std::fs::write(&model_path, buf.as_bytes()).expect("write model");
    let model = MappedPvvepModel::open(&model_path).expect("open model");
    (tmp, reader, model)
}

#[test]
fn build_v5_landscape_applies_boltz_wt_gamma0_once_matching_vep_parity() {
    let wt = "MDEFGHIKLMNPQRSTVWYK";
    let (_tmp, reader, model) = build_gamma_test_vault_and_model(wt, 0.25);

    let ref_res = residues_from_ascii(wt);
    let msa_ctx = PvvepMsaStageCtx {
        reader: &reader,
        env_vaults: &[],
        primary_cluster_id: ClusterId::new(0),
        filtered_seqs: None,
        pinned_seq_id: None,
        pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
        precomputed_primary_hits: None,
    };
    let mut cache = ChainVepCache::default();
    let land = cache
        .get_or_build_landscape(&PvvepLandscapeRequest {
            model: &model,
            ref_residues: &ref_res,
            p3d: None,
            msa_ctx: Some(&msa_ctx),
            allow_msa: true,
            allow_3d: false,
        })
        .expect("landscape builds");
    let audit_m1a = land.score_substitutions(&[(0, 0)]).expect("audit M1A");

    let pool_params = PooledEpistasisParams {
        primary_cluster_id: ClusterId::new(0),
        max_seqs_per_cluster: MAX_VEP_V4_POOL_ROWS - 1,
        potts_policy: PottsSolvePolicy::Skip,
        pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
        excised_host_policy: ExcisedHostSearchPolicy::ExpandIfShallow,
        ..PooledEpistasisParams::default()
    };
    let pool = stage_pooled_sequence_msa_with_env_vaults(&reader, &[], &ref_res, &pool_params)
        .expect("staged pool");
    let mut ref_msa_scratch = VepPhyloMsaScratch::new();
    let (single_bundle, _) = summarize_evo_v5_from_staged_pool(
        &ref_res,
        &pool,
        0.0_f32,
        false,
        ref_msa_scratch.mi_scratch_mut(),
    )
    .expect("single bundle");
    let (double_bundle, _) = summarize_evo_v5_from_staged_pool(
        &ref_res,
        &pool,
        0.25_f32,
        false,
        ref_msa_scratch.mi_scratch_mut(),
    )
    .expect("double bundle");
    let PvvepAnyWeightsView::V7(v5_view) = model.view().expect("v5 view") else {
        panic!("expected v5");
    };
    let wt_aa = residues_to_aa_u8(&ref_res);
    let single_bits = eval_v5_evo_m1a_bits(&v5_view, &wt_aa, &single_bundle);
    let double_bits = eval_v5_evo_m1a_bits(&v5_view, &wt_aa, &double_bundle);
    assert_eq!(
        audit_m1a.delta_e_total.to_bits(),
        PvvepProteinLandscape::f64_to_clean_f32(single_bits).to_bits(),
        "audit landscape must match single-applied boltz_wt_gamma0 bit-for-bit"
    );
    assert_ne!(
        single_bits.to_bits(),
        double_bits.to_bits(),
        "sanity check: double-applied boltz_wt_gamma0=0.25 must be measurably distinct"
    );
}

#[test]
fn mixed_unmodeled_3d_and_msa_overhang_masks_prevent_score_leakage() {
    let mut land = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", true, true);
    // Pos 0: modeled 3D + MSA covered.
    // Pos 1: unmodeled 3D gap (`alpha_3d[1] = 0.0`, `ref_to_atom[1] = None`), but carries
    //        fabricated non-zero `s_3d_tilde[1]` and a non-zero `j_ij` coupling to pos 0!
    // Pos 2: 3D-covered, MSA-uncovered overhang (`msa_col_covered[2] = false`, `alpha_3d[2] > 0`,
    //        `beta_evo[2] > 0`, fabricated non-zero `s_msa_tilde[2]`).
    land.ref_to_atom[1] = None;
    land.struct3d_col_covered[1] = false;
    land.msa_col_covered[2] = false;
    if let LandscapeNeuralOutput::V7(ref mut fused) = land.neural {
        fused.alpha_3d[1] = 0.0;
        fused.beta_evo[1] = 1.0;
        fused.alpha_3d[2] = 1.0;
        fused.beta_evo[2] = 0.5;
        if let Some(ref mut s3d) = fused.s_3d_tilde {
            s3d[1][0] = -5.0; // fabricated unmodeled 3D score that MUST NOT leak
        }
        if let Some(ref mut smsa) = fused.s_msa_tilde {
            smsa[2][0] = 3.5; // fabricated empty-MSA score that MUST NOT leak
        }
        fused.fused_single_de[2][0] = 1.2;
        // Inject a strong synthetic 3D pairwise edge (0 <-> 1) to verify epistasis filtering.
        let l = fused.seq_len;
        let mut s3d_tower = empty_tower_output(l);
        s3d_tower.k_neighbors = 1;
        s3d_tower.graph.k_neighbors = 1;
        s3d_tower.graph.nbr_idx = vec![0u32; l];
        s3d_tower.graph.edge_mask = vec![false; l];
        s3d_tower.graph.has_3d_edge = vec![false; l];
        s3d_tower.graph.rev_edge_slot = vec![-1i16; l];
        s3d_tower.graph.apc_mi_val = vec![0.0_f32; l];
        s3d_tower.j_ij = vec![0.0_f32; l * 400];
        s3d_tower.graph.nbr_idx[0] = 1;
        s3d_tower.graph.edge_mask[0] = true;
        s3d_tower.graph.nbr_idx[1] = 0;
        s3d_tower.graph.edge_mask[1] = true;
        s3d_tower.j_ij[0..400].fill(-9.0);
        s3d_tower.j_ij[400..800].fill(-9.0);
        fused.struct3d = Some(s3d_tower);

        // 1. `struct3d_single_de_nats` must zero out the unmodeled (`alpha_3d[1] == 0.0`) row.
        let ddg = fused.struct3d_single_de_nats().expect("ddg matrix");
        assert!(ddg[1].iter().all(|&v| v == 0.0));
        assert!(ddg[0][0] != 0.0);
    }

    // 2. Mixed `[modeled=0, unmodeled=1]` double mutant MUST match `[modeled=0]` `struct3d_delta_e`
    //    bit-for-bit (zero single-site or pairwise epistasis leakage from unmodeled site 1).
    let single_0 = land.score_substitutions(&[(0, 0)]).expect("single pos 0");
    let mixed_01 = land
        .score_substitutions(&[(0, 0), (1, 0)])
        .expect("mixed pos 0+1");
    assert_eq!(
        mixed_01.struct3d_delta_e.map(f32::to_bits),
        single_0.struct3d_delta_e.map(f32::to_bits),
        "unmodeled 3D site must never leak into struct3d_delta_e"
    );

    // 3. 3D-covered, MSA-uncovered overhang at pos 2 MUST suppress `evo_indep_bits`/`evo_total_bits`
    //    and clamp to `<= 0.0` (not fabricated empty-MSA `evo_tot = +3.5`) when cofactor-blind.
    let overhang = land.score_substitutions(&[(2, 0)]).expect("overhang pos 2");
    assert_eq!(overhang.evo_indep_bits, None);
    assert_eq!(overhang.evo_total_bits, None);
    assert!(overhang.struct3d_delta_e.is_some());

    land.cofactor_blind_atom_mask[2] = true;
    let overhang_blind = land
        .score_substitutions(&[(2, 0)])
        .expect("cofactor-blind overhang pos 2");
    assert_eq!(overhang_blind.evo_indep_bits, None);
    assert_eq!(overhang_blind.evo_total_bits, None);
    assert!(
        overhang_blind.delta_e_total <= 0.0,
        "cofactor-blind 3D overhang must clamp delta_e_total <= 0.0, got {}",
        overhang_blind.delta_e_total
    );
    assert!(
        overhang_blind.struct3d_delta_e.is_some_and(|v| v <= 0.0),
        "cofactor-blind 3D overhang must clamp struct3d_delta_e <= 0.0, got {:?}",
        overhang_blind.struct3d_delta_e
    );
}

#[test]
fn single_tower_3d_only_and_evo_only_mask_uncovered_sites_and_report_unscored_positions() {
    // 1. Single-tower `Pvvep3dOnly` (`alpha_3d = [1.0; L]`): unmodeled pos 1 MUST NOT leak into
    //    `delta_e_total`, `delta_e_epistatic`, `struct3d_delta_e`, or `struct3d_single_de_nats`.
    let mut land_3d = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", false, true);
    land_3d.ref_to_atom[1] = None;
    land_3d.struct3d_col_covered[1] = false;
    if let LandscapeNeuralOutput::V7(ref mut fused) = land_3d.neural {
        assert_eq!(fused.alpha_3d[1], 1.0);
        if let Some(ref mut s3d) = fused.s_3d_tilde {
            s3d[1][0] = -7.5;
        }
        fused.fused_single_de[1][0] = -7.5;
        let l = fused.seq_len;
        let mut s3d_tower = empty_tower_output(l);
        s3d_tower.k_neighbors = 1;
        s3d_tower.graph.k_neighbors = 1;
        s3d_tower.graph.nbr_idx = vec![0u32; l];
        s3d_tower.graph.edge_mask = vec![false; l];
        s3d_tower.graph.has_3d_edge = vec![false; l];
        s3d_tower.graph.rev_edge_slot = vec![-1i16; l];
        s3d_tower.graph.apc_mi_val = vec![0.0_f32; l];
        s3d_tower.j_ij = vec![0.0_f32; l * 400];
        s3d_tower.graph.nbr_idx[0] = 1;
        s3d_tower.graph.edge_mask[0] = true;
        s3d_tower.graph.nbr_idx[1] = 0;
        s3d_tower.graph.edge_mask[1] = true;
        s3d_tower.j_ij[0..800].fill(-6.0);
        fused.struct3d = Some(s3d_tower);
        let masked_ddg = fused
            .struct3d_single_de_nats_with_mask(Some(&land_3d.struct3d_col_covered))
            .expect("ddg");
        assert!(masked_ddg[1].iter().all(|&v| v == 0.0));
    }
    let s0 = land_3d.score_substitutions(&[(0, 0)]).expect("modeled 0");
    let s01 = land_3d
        .score_substitutions(&[(0, 0), (1, 0)])
        .expect("mixed 0+1");
    assert_eq!(s01.delta_e_total.to_bits(), s0.delta_e_total.to_bits());
    assert_eq!(s01.delta_e_epistatic, 0.0);
    assert_eq!(
        s01.struct3d_delta_e.map(f32::to_bits),
        s0.struct3d_delta_e.map(f32::to_bits)
    );

    // 2. Single-tower `PvvepEvoOnly` (`beta_evo = [1.0; L]`): MSA-uncovered pos 1 MUST NOT leak
    //    into `delta_e_total` and batch entry MUST report `unscored_positions = [2]`, `scored_edit_count = 1`.
    let mut land_evo = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", true, false);
    land_evo.msa_col_covered[1] = false;
    if let LandscapeNeuralOutput::V7(ref mut fused) = land_evo.neural {
        assert_eq!(fused.beta_evo[1], 1.0);
        if let Some(ref mut smsa) = fused.s_msa_tilde {
            smsa[1][0] = -8.0;
        }
        fused.fused_single_de[1][0] = -8.0;
    }
    let e0 = land_evo.score_substitutions(&[(0, 0)]).expect("covered 0");
    let e01 = land_evo
        .score_substitutions(&[(0, 0), (1, 0)])
        .expect("mixed 0+1");
    assert_eq!(e01.delta_e_total.to_bits(), e0.delta_e_total.to_bits());
    assert_eq!(
        e01.evo_total_bits.map(f32::to_bits),
        e0.evo_total_bits.map(f32::to_bits)
    );

    let seqs = vec!["double:AAEFGHIKLMNPQRSTVWYD".to_owned()];
    let query = ConstructAuditQuery::new("MDEFGHIKLMNPQRSTVWYD");
    let (_meta, entries) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land_evo,
        query: &query,
        seqs: &seqs,
        expressed_parent_residues: None,
        site_track: None,
        invalid_entry_indices: &[],
        explicit_edits: None,
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: None,
    })
    .expect("batch")
    .expect("ParentAnchored");
    assert_eq!(entries[0].mutated_sites, 2);
    assert_eq!(
        entries[0].unscored_positions,
        vec![ConstructPos1::new(2).expect("pos2")]
    );
    assert!(
        entries[0]
            .primary_edit
            .as_deref()
            .is_some_and(|p| p.contains("M1A"))
    );
}

#[test]
fn batch_leaderboard_honors_explicit_edits_for_cassette_only_and_flank_homologous_deletions() {
    use pvault_core::epistasis::materialize_mutation_specs_with_edits;

    let tag = "MGSSHHHHHHSSGENLYFQG"; // 20-aa His6-TEV (Q19 at expressed pos 19)
    // Cargo (30 aa) with identical flanking `AAAA` repeat spanning expressed 25..=38 so Gotoh DP
    // / prefix-suffix matching would shift `del25-34` without `explicit_edits`.
    let cargo = "MDEFAAAAAAAAAAAAAAGHIKLMNPQRST";
    let expressed = format!("{tag}{cargo}");
    let expressed_res = residues_from_ascii(&expressed);
    let land = synthetic_v5_landscape(cargo, true, true);

    let specs = vec!["CASS_Q19A=Q19A".to_owned(), "FLANK_DEL=del25-34".to_owned()];
    let materialized =
        materialize_mutation_specs_with_edits(&specs, &expressed_res).expect("materialize specs");
    let query = ConstructAuditQuery::new(&expressed);
    let (_meta, entries) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land,
        query: &query,
        seqs: &materialized.records,
        expressed_parent_residues: Some(&expressed_res),
        site_track: None,
        invalid_entry_indices: &[],
        explicit_edits: Some(&materialized.alignments),
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: None,
    })
    .expect("batch eval")
    .expect("ParentAnchored");

    let cass = entries
        .iter()
        .find(|e| e.construct_label == "CASS_Q19A")
        .expect("CASS_Q19A");
    assert_eq!(cass.status, BatchVariantStatus::UnscoredOutsideCoverage);
    assert_eq!(cass.mutated_sites, 1);
    assert_eq!(
        cass.unscored_positions,
        vec![ConstructPos1::new(19).expect("pos19")]
    );
    assert_eq!(cass.composite_score, None);

    let del = entries
        .iter()
        .find(|e| e.construct_label == "FLANK_DEL")
        .expect("FLANK_DEL");
    assert_eq!(del.status, BatchVariantStatus::Scored);
    assert_eq!(del.mutated_sites, 10);
    assert!(
        del.primary_edit
            .as_deref()
            .is_some_and(|p| p.contains("del25-34")),
        "expected exact flank-homologous del25-34 without shift, got {:?}",
        del.primary_edit
    );
}

fn make_test_hoisted_table(
    centroid: &[Residue],
    locked_col0: usize,
) -> HoistedClusterEpistasisTable {
    use pvault_core::epistasis::{
        ApcMiInitMode, ColumnEpistasisReport, EpistasisCoordinateFrame, HoistedEpistasisBuildInput,
        SampledRowBitmask,
    };

    let len = centroid.len();
    let mut col_residue_masks = vec![[SampledRowBitmask::default(); 21]; len];
    for (col_idx, &res) in centroid.iter().enumerate() {
        let aa_idx = res.as_usize().min(20);
        for row in 0..8 {
            col_residue_masks[col_idx][aa_idx].set(row);
        }
    }
    let mut ultraconserved_flags = vec![false; len];
    ultraconserved_flags[locked_col0] = true;
    HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.to_vec(),
        sampled_rows: 8,
        effective_neff: 8.0,
        col_residue_masks,
        dms_delta_e: vec![[-1.0; 20]; len],
        ultraconserved_flags,
        dominant_residues: centroid.to_vec(),
        epistasis_report: ColumnEpistasisReport {
            cluster_id: ClusterId::ZERO,
            evaluated_seqs: 8,
            active_columns: 0,
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::ComputeIfDeep,
    })
}

#[test]
fn pvvep_windowed_dms_enforces_column_accounting_centroid_contract_and_ultraconserved_locks() {
    use crate::diagnostics::input_and_suite::BatchDmsDiagOutcome;

    let seq = "MDEFGHIKLMNPQRSTVWYD";
    // 1. All-unscoreable DMS window yields `window_cols == 0` -> `DmsWindowUnaligned`.
    let mut all_unaligned = synthetic_v5_landscape(seq, false, true);
    for i in 0..4 {
        all_unaligned.ref_to_atom[i] = None;
        all_unaligned.struct3d_col_covered[i] = false;
    }
    let empty_dms = scan_pvvep_windowed_dms(&PvvepWindowedDmsRequest {
        landscape: &all_unaligned,
        target_frame: PvvepDmsTargetFrame::Construct,
        span_start_1idx: 1,
        span_end_1idx: 4,
        top_k: 10,
        hoisted: None,
        extra_locked_construct_mask: None,
        redox_regime: CompartmentRedoxRegime::ReducingCytosol,
    })
    .expect("empty dms report");
    assert_eq!(
        (
            empty_dms.window_cols,
            empty_dms.mutable_columns_count,
            empty_dms.locked_columns_count
        ),
        (0, 0, 0)
    );
    assert_eq!(empty_dms.unaligned_positions, vec![1, 2, 3, 4]);
    let diag = BatchDmsDiagOutcome::from_dms_report(
        None,
        ConstructSpan1::from_raw_1based(1, 4).expect("span"),
        &empty_dms,
    );
    assert!(matches!(
        diag,
        Some(BatchDmsDiagOutcome::DmsWindowUnaligned { .. })
    ));

    // 2. Cluster-centroid & clustered-construct DMS with ultraconserved col 3 locked.
    let cent_res = residues_from_ascii(seq);
    let hoisted = make_test_hoisted_table(&cent_res, 2); // 1-based col 3
    let land = synthetic_v5_landscape(seq, true, true);
    let expected_cspan = CentroidColSpan1::from_raw_1based(1, 5).expect("cspan");

    let cent_dms = scan_pvvep_windowed_dms(&PvvepWindowedDmsRequest {
        landscape: &land,
        target_frame: PvvepDmsTargetFrame::Centroid,
        span_start_1idx: 1,
        span_end_1idx: 5,
        top_k: 20,
        hoisted: Some(&hoisted),
        extra_locked_construct_mask: None,
        redox_regime: CompartmentRedoxRegime::ReducingCytosol,
    })
    .expect("centroid dms");
    assert_eq!(
        cent_dms.target,
        DmsWindowTarget::Centroid {
            span: expected_cspan
        }
    );
    assert_eq!(cent_dms.centroid_span, Some(expected_cspan));
    assert_eq!(
        (
            cent_dms.window_cols,
            cent_dms.locked_columns_count,
            cent_dms.mutable_columns_count
        ),
        (5, 1, 4)
    );
    assert_eq!(cent_dms.locked_positions, vec![3]);
    assert!(cent_dms.top_single_mutants.iter().all(|m| {
        m.construct_pos.is_none()
            && m.centroid_col.is_some()
            && m.centroid_col.map(CentroidCol1::get) != Some(3)
    }));

    let con_dms = scan_pvvep_windowed_dms(&PvvepWindowedDmsRequest {
        landscape: &land,
        target_frame: PvvepDmsTargetFrame::Construct,
        span_start_1idx: 1,
        span_end_1idx: 5,
        top_k: 20,
        hoisted: Some(&hoisted),
        extra_locked_construct_mask: None,
        redox_regime: CompartmentRedoxRegime::ReducingCytosol,
    })
    .expect("construct dms");
    assert_eq!(con_dms.centroid_span, Some(expected_cspan));
    assert_eq!(con_dms.locked_positions, vec![3]);
    assert_eq!(con_dms.window_cols, 5);
    assert!(con_dms.top_single_mutants.iter().all(|m| {
        m.construct_pos.is_some()
            && m.centroid_col.is_some()
            && m.construct_pos.map(ConstructPos1::get) != Some(3)
    }));
}

fn find_entry<'a>(
    entries: &'a [ConstructBatchRankEntry],
    label: &str,
) -> &'a ConstructBatchRankEntry {
    entries
        .iter()
        .find(|e| e.construct_label == label)
        .expect(label)
}

fn make_238aa_gfp_like_seq() -> String {
    // 238-aa non-repetitive synthetic protein with S at 1-based 65, G at 67, D at 100, K at 238.
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let mut bytes = Vec::with_capacity(238);
    for i in 0..238 {
        bytes.push(alphabet[(i * 7 + (i / 11) * 3) % 20]);
    }
    bytes[64] = b'S'; // pos 65 -> S65
    bytes[66] = b'G'; // pos 67 -> G67
    bytes[99] = b'D'; // pos 100 -> D100
    bytes[237] = b'K'; // pos 238 -> K238
    String::from_utf8(bytes).expect("ascii")
}

#[test]
fn batch_leaderboard_multi_event_decomposes_disconnected_sub_and_del_without_bounding_box() {
    use pvault_core::epistasis::materialize_mutation_specs_with_edits;

    let parent = make_238aa_gfp_like_seq();
    let parent_res = residues_from_ascii(&parent);
    let land = synthetic_v5_landscape(&parent, true, true);

    let specs = vec![
        "SUB_S65T=S65T".to_owned(),
        "DEL_238=del238".to_owned(),
        "COMBO=S65T:del238".to_owned(),
    ];
    let mat = materialize_mutation_specs_with_edits(&specs, &parent_res).expect("materialize");
    let query = ConstructAuditQuery::new(&parent);

    // 1. `mutations` path (`explicit_edits = Some`)
    let (_m1, entries_mut) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land,
        query: &query,
        seqs: &mat.records,
        expressed_parent_residues: Some(&parent_res),
        site_track: None,
        invalid_entry_indices: &[],
        explicit_edits: Some(&mat.alignments),
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: None,
    })
    .expect("batch mut")
    .expect("ParentAnchored");

    // 2. `construct_seqs` path (`explicit_edits = None`)
    let (_m2, entries_seq) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land,
        query: &query,
        seqs: &mat.records,
        expressed_parent_residues: Some(&parent_res),
        site_track: None,
        invalid_entry_indices: &[],
        explicit_edits: None,
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: None,
    })
    .expect("batch seq")
    .expect("ParentAnchored");

    for (mode, entries) in [
        ("mutations", &entries_mut),
        ("construct_seqs", &entries_seq),
    ] {
        let s_sub = entries
            .iter()
            .find(|e| e.construct_label == "SUB_S65T")
            .expect("SUB_S65T")
            .composite_score
            .expect("sub score");
        let s_del = entries
            .iter()
            .find(|e| e.construct_label == "DEL_238")
            .expect("DEL_238")
            .composite_score
            .expect("del score");
        let combo = entries
            .iter()
            .find(|e| e.construct_label == "COMBO")
            .expect("COMBO");
        let s_combo = combo.composite_score.expect("combo score");
        assert_eq!(combo.mutated_sites, 2, "{mode}: S65T:del238 mutated_sites");
        assert!(
            (s_combo - (s_sub + s_del)).abs() < 1e-4,
            "{mode}: expected decomposed score(S65T:del238)={s_combo} == score(S65T)({s_sub}) + score(del238)({s_del})"
        );
    }

    // Confirm naive 174-aa bounding-box would have produced a wildly different score.
    let (_lbl, combo_res) =
        parse_labeled_construct_sequence_tolerant(&mat.records[2], 2).expect("parse COMBO");
    let bbox_score = land
        .score_indel_bits(&combo_res, false)
        .expect("bbox score");
    let decomp_score = find_entry(&entries_mut, "COMBO")
        .composite_score
        .expect("combo score");
    assert!(
        (bbox_score - decomp_score).abs() > 10.0,
        "174-aa bounding-box ({bbox_score}) must be wildly different from decomposed ({decomp_score})"
    );
}

#[test]
fn batch_leaderboard_mutations_vs_construct_seqs_parity_and_terminal_tail_ultraconserved_guard() {
    use pvault_core::epistasis::materialize_mutation_specs_with_edits;

    let parent = make_238aa_gfp_like_seq();
    let parent_res = residues_from_ascii(&parent);
    let mut land = synthetic_v5_landscape(&parent, true, true);
    // Mark C-terminal tail [230..238) (1-based 231..=238) as unmodeled in 3D under PvvepDual3dEvo.
    for i in 230..238 {
        land.ref_to_atom[i] = None;
        land.struct3d_col_covered[i] = false;
    }

    // Hoisted table with ultraconserved flags at canonical core G67 (idx 66), internal core D100
    // (idx 99), AND unmodeled C-term tail pos 235 (idx 234).
    let mut hoisted = make_test_hoisted_table(&parent_res, 66);
    hoisted.ultraconserved_flags[99] = true;
    hoisted.ultraconserved_flags[234] = true;

    let specs = vec![
        "SUB_G67A=G67A".to_owned(),
        "TAIL_DEL=del231-238".to_owned(),
        "CORE_DEL=del100".to_owned(),
        "MIXED_UC=G67A:del238".to_owned(),
    ];
    let mat = materialize_mutation_specs_with_edits(&specs, &parent_res).expect("materialize");
    let query = ConstructAuditQuery::new(&parent);

    let (_m1, entries_mut) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land,
        query: &query,
        seqs: &mat.records,
        expressed_parent_residues: Some(&parent_res),
        site_track: None,
        invalid_entry_indices: &[],
        explicit_edits: Some(&mat.alignments),
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: Some(&hoisted),
    })
    .expect("batch mut")
    .expect("ParentAnchored");

    let (_m2, entries_seq) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land,
        query: &query,
        seqs: &mat.records,
        expressed_parent_residues: Some(&parent_res),
        site_track: None,
        invalid_entry_indices: &[],
        explicit_edits: None,
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: Some(&hoisted),
    })
    .expect("batch seq")
    .expect("ParentAnchored");

    for label in ["SUB_G67A", "TAIL_DEL", "CORE_DEL", "MIXED_UC"] {
        let a = find_entry(&entries_mut, label);
        let b = find_entry(&entries_seq, label);
        assert_eq!(
            a.mutated_sites, b.mutated_sites,
            "{label}: mutated_sites parity"
        );
        assert_eq!(
            a.ultraconserved_violations, b.ultraconserved_violations,
            "{label}: ultraconserved_violations parity"
        );
        assert_eq!(
            a.composite_score.map(f32::to_bits),
            b.composite_score.map(f32::to_bits),
            "{label}: composite_score parity"
        );
    }

    assert_eq!(find_entry(&entries_mut, "TAIL_DEL").mutated_sites, 8);
    assert_eq!(find_entry(&entries_seq, "TAIL_DEL").mutated_sites, 8);
    assert_eq!(
        find_entry(&entries_mut, "TAIL_DEL").ultraconserved_violations,
        0,
        "unmodeled 3D terminal tail del231-238 must not trigger ultraconserved_violations"
    );
    assert_eq!(
        find_entry(&entries_mut, "SUB_G67A").ultraconserved_violations,
        1,
        "canonical ultraconserved G67A must report 1 violation"
    );
    assert_eq!(
        find_entry(&entries_mut, "CORE_DEL").ultraconserved_violations,
        1,
        "internal modeled-3D ultraconserved core deletion del100 must report 1 violation"
    );
    assert_eq!(
        find_entry(&entries_mut, "MIXED_UC").ultraconserved_violations,
        1,
        "IndelOrMixed G67A:del238 must pass subs into count_ultraconserved_violations"
    );
}

#[test]
fn unified_mdi_landscape_bypasses_bolt_on_analytical_bits() {
    use pvault_core::biophysics::pvvep::score_pvvep07_indel_edit_span_unified_mdi;

    let seq = "MDEFGHIKLMNPQRSTVWYD";
    let mut land_no_an = synthetic_v5_landscape(seq, true, true);
    land_no_an.default_indel_mode = Pvvep07DefaultIndelMode::UnifiedMdi;
    if let LandscapeNeuralOutput::V7(ref mut fused) = land_no_an.neural {
        fused.default_indel_mode = Pvvep07DefaultIndelMode::UnifiedMdi;
    }

    let mut land_with_an = synthetic_v5_landscape(seq, true, true);
    land_with_an.default_indel_mode = Pvvep07DefaultIndelMode::UnifiedMdi;
    if let LandscapeNeuralOutput::V7(ref mut fused) = land_with_an.neural {
        fused.default_indel_mode = Pvvep07DefaultIndelMode::UnifiedMdi;
    }
    land_with_an.analytical_msa = Some(OwnedVepAnalyticalMsa {
        profiles: vec![
            pvault_core::epistasis::ColumnIndelProfile {
                match_occupancy: 0.95,
                del_open_bits: -4.0,
                del_extend_bits: -0.6,
                del_close_bits: -1.2,
                junction_co_occ: 0.95,
                match_info_bits: 1.8,
                ins_open_bits: -5.0,
                ins_extend_bits: -1.0,
                ins_close_bits: -1.0,
            };
            seq.len()
        ],
        cov_start: 0,
        cov_end: seq.len(),
        r_msa: 0.95,
    });

    let del_res = residues_from_ascii("MDEFGHKLMNPQRSTVWYD"); // del I7
    let b_no_an = land_no_an
        .score_indel_bits(&del_res, false)
        .expect("UnifiedMdi without analytical");
    let b_with_an = land_with_an
        .score_indel_bits(&del_res, false)
        .expect("UnifiedMdi with analytical");
    assert_eq!(
        b_no_an.to_bits(),
        b_with_an.to_bits(),
        "UnifiedMdi must bypass bolt-on 2.0 * analytical_bits completely"
    );

    // Exact match against `score_pvvep07_indel_edit_span_unified_mdi * fused.scale_bits()`
    // (`INV-V70-UNIT-HOMOGENEITY-1`: single-tower `sigma_t / sigma_t = 1` exact bit recovery).
    if let LandscapeNeuralOutput::V7(ref fused) = land_no_an.neural {
        let expected_z =
            score_pvvep07_indel_edit_span_unified_mdi(fused, &land_no_an.wt_aa, (6, 7), b"");
        let expected_bits =
            PvvepProteinLandscape::f64_to_clean_f32(expected_z * fused.scale_bits());
        assert_eq!(b_no_an.to_bits(), expected_bits.to_bits());

        // Equal-length replacement routed through `score_indel_span_bits` must match
        // `score_substitutions_decomposed_with_masks` identically.
        let mut repl_res = residues_from_ascii(seq);
        repl_res[5] = Residue::A;
        repl_res[6] = Residue::W;
        let eq_bits = land_no_an
            .score_indel_span_bits(5, 7, &repl_res[5..7], false)
            .expect("equal-length replacement bits");
        let decomp = land_no_an
            .score_substitutions(&[(5, Residue::A.as_u8()), (6, Residue::W.as_u8())])
            .expect("decomposed substitution bits");
        assert!(
            (f64::from(eq_bits) - f64::from(decomp.delta_e_total)).abs() < 1e-5,
            "equal-length indel span ({eq_bits}) must match substitution scorer ({})",
            decomp.delta_e_total
        );
    } else {
        panic!("expected V5 landscape");
    }

    // Non-unit temperature calibration (`T_s3d = 1.314, T_evo = 2.255`): `score_indel_bits` must
    // scale by calibrated `sigma_cal_ref_nats() * LOG2_E`, never inflated by uncalibrated `sigma_ref`.
    let mut land_cal = synthetic_v5_landscape(seq, true, false);
    if let LandscapeNeuralOutput::V7(ref mut fused) = land_cal.neural {
        fused.default_indel_mode = Pvvep07DefaultIndelMode::UnifiedMdi;
        fused.s3d_potts_temp = 1.314;
        fused.evo_potts_temp = 2.255;
    }
    land_cal.default_indel_mode = Pvvep07DefaultIndelMode::UnifiedMdi;
    let b_cal = land_cal
        .score_indel_bits(&del_res, false)
        .expect("calibrated UnifiedMdi indel");
    if let LandscapeNeuralOutput::V7(ref fused) = land_cal.neural {
        let z_cal = score_pvvep07_indel_edit_span_unified_mdi(fused, &land_cal.wt_aa, (6, 7), b"");
        let expected_cal = PvvepProteinLandscape::f64_to_clean_f32(
            z_cal * fused.sigma_cal_ref_nats() * core::f64::consts::LOG2_E,
        );
        assert_eq!(b_cal.to_bits(), expected_cal.to_bits());
    }
}

#[test]
fn inv_w25_hybrid_s2_unit_parity_between_dms_z_and_audit_bits() {
    use pvault_core::biophysics::pvvep::score_pvvep07_indel_edit_span;
    use pvault_core::epistasis::{ColumnIndelProfile, score_analytical_indel_edit_bits};
    use pvault_query::dms_scoring::vep::VEP_HYBRID_INDEL_ANALYTICAL_WEIGHT;

    let seq = "MDEFGHIKLMNPQRSTVWYD";
    let mut land = synthetic_v5_landscape(seq, true, true);
    land.default_indel_mode = Pvvep07DefaultIndelMode::HybridS2;
    if let LandscapeNeuralOutput::V7(ref mut fused) = land.neural {
        fused.default_indel_mode = Pvvep07DefaultIndelMode::HybridS2;
        fused.sigma_3d = Some(4.0_f32);
        fused.sigma_evo = Some(3.0_f32);
        fused.s3d_potts_temp = 1.314_f32;
        fused.evo_potts_temp = 2.255_f32;
    }
    let profiles = vec![
        ColumnIndelProfile {
            match_occupancy: 0.95,
            del_open_bits: -4.0,
            del_extend_bits: -0.6,
            del_close_bits: -1.2,
            junction_co_occ: 0.95,
            match_info_bits: 1.8,
            ins_open_bits: -5.0,
            ins_extend_bits: -1.0,
            ins_close_bits: -1.0,
        };
        seq.len()
    ];
    land.analytical_msa = Some(OwnedVepAnalyticalMsa {
        profiles: profiles.clone(),
        cov_start: 0,
        cov_end: seq.len(),
        r_msa: 0.95,
    });

    let del_res = residues_from_ascii("MDEFGHKLMNPQRSTVWYD"); // del I7
    let audit_bits = land
        .score_indel_bits(&del_res, false)
        .expect("HybridS2 audit bits");
    if let LandscapeNeuralOutput::V7(ref fused) = land.neural {
        let z_potts = score_pvvep07_indel_edit_span(fused, &land.wt_aa, (6, 7), b"");
        let analytical_bits = score_analytical_indel_edit_bits(
            &land.ref_residues,
            (6, 7),
            &[],
            Some((profiles.as_slice(), 0, seq.len())),
            0.95,
            None,
        );
        let sigma_cal_ref = fused
            .sigma_cal_ref_nats()
            .max(f64::from(fused.rms_min_scale));
        let dms_z = z_potts
            + VEP_HYBRID_INDEL_ANALYTICAL_WEIGHT * (core::f64::consts::LN_2 * analytical_bits)
                / sigma_cal_ref;
        let dms_converted_bits = dms_z * fused.scale_bits();
        assert!(
            (f64::from(audit_bits) - dms_converted_bits).abs() < 1e-5,
            "HybridS2 audit bits ({audit_bits}) must equal dms z * scale_bits ({dms_converted_bits})"
        );
    } else {
        panic!("expected V7 landscape");
    }
}

#[test]
fn wave11b_batch_chromophore_indel_abstains_under_3d_only_and_preserves_non_triad_indel() {
    use pvault_core::epistasis::{BatchStruct3dStatus, PerResidue3dSiteTrack, Site1dFlags};

    // 20-aa GFP-like sequence with `[STG]YG` chromophore triad at 0-based 9..=11 (`SYG`, 1-based 10..=12).
    let wt = "MDEFGHIKLSYGPQRSTVWY";
    let wt_res = residues_from_ascii(wt);
    let land_3d_only = synthetic_v5_landscape(wt, false, true);
    assert!(!land_3d_only.has_evo());
    assert!(land_3d_only.has_3d());
    let mut track = PerResidue3dSiteTrack::empty(wt_res.len());
    for entry in &mut track.entries[9..=11] {
        entry.flags = Site1dFlags::COVALENT_PTM_CHROMOPHORE;
    }

    let seqs = vec![
        format!("wt:{wt}"),
        "y11del:MDEFGHIKLSGPQRSTVWY".to_owned(), // deletes Y11 inside triad -> fail-closed
        "ins10_11a:MDEFGHIKLSAYGPQRSTVWY".to_owned(), // strictly internal ins inside triad -> fail-closed
        "del_outside:MDEFGHKLSYGPQRSTVWY".to_owned(), // deletes I7 outside triad -> stays scored
    ];
    let query = ConstructAuditQuery::new(wt);
    let (_meta, entries) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land_3d_only,
        query: &query,
        seqs: &seqs,
        expressed_parent_residues: Some(&wt_res),
        site_track: Some(&track),
        invalid_entry_indices: &[],
        explicit_edits: None,
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: None,
    })
    .expect("batch eval succeeds")
    .expect("stays ParentAnchored");

    let by_label = |lbl: &str| {
        entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .unwrap_or_else(|| panic!("missing entry {lbl}"))
    };
    for lbl in ["y11del", "ins10_11a"] {
        let row = by_label(lbl);
        assert_eq!(
            row.status,
            BatchVariantStatus::UnscoredOutsideCoverage,
            "{lbl} under Pvvep3dOnly must fail closed to UnscoredOutsideCoverage"
        );
        assert_eq!(row.rank, None);
        assert_eq!(row.composite_score, None);
        assert_eq!(row.struct3d_delta_e, None);
        assert_eq!(row.effect_class, None);
        assert_eq!(
            row.struct3d_status,
            Some(BatchStruct3dStatus::CovalentPtmGap)
        );
    }
    let outside = by_label("del_outside");
    assert_eq!(
        outside.status,
        BatchVariantStatus::Scored,
        "non-triad deletion must still be scored under Pvvep3dOnly"
    );
    assert!(outside.composite_score.is_some());
}

#[test]
fn wave13_r1_mixed_secondary_domain_sub_and_unmodeled_idr_indel_prefers_unmodeled_gap() {
    use pvault_core::epistasis::{
        BatchStruct3dStatus, PerResidue3dSiteTrack, ResidueBurialClass, ResidueDsspClass,
    };

    // 25-aa dual-modality landscape: primary 3D covers only 0-based 5..=14; secondary projected
    // domain covers 18..=24 in `site_track`; 0..=4 is a true unmodeled IDR gap.
    let wt = "MDEFGHIKLMNPQRSTVWYACDEFG";
    let wt_res = residues_from_ascii(wt);
    let mut land = synthetic_v5_landscape(wt, true, true);
    for pos0 in 0..wt_res.len() {
        let in_primary = (5..=14).contains(&pos0);
        if !in_primary {
            land.ref_to_atom[pos0] = None;
            if pos0 < land.struct3d_col_covered.len() {
                land.struct3d_col_covered[pos0] = false;
            }
        }
    }
    let mut track = PerResidue3dSiteTrack::empty(wt_res.len());
    for entry in &mut track.entries[18..] {
        entry.burial = Some(ResidueBurialClass::Surface);
        entry.dssp = Some(ResidueDsspClass::Helix);
    }

    // 1. Pure secondary-domain sub at pos1=20 (0-based 19, Y->W) -> OutsidePrimary3dDomain.
    let mut pure_sec = wt_res.clone();
    pure_sec[19] = Residue::W;
    // 2. Mixed secondary-domain sub (pos1=20) + unmodeled IDR deletion (pos1=2..=3, D/E) ->
    //    UnmodeledBackboneGap MUST take strict precedence over OutsidePrimary3dDomain!
    let mut mixed_idr_del = pure_sec.clone();
    mixed_idr_del.drain(1..=2);
    // 3. Pure secondary-domain deletion (pos1=22, D) -> OutsidePrimary3dDomain.
    let mut pure_sec_del = wt_res.clone();
    pure_sec_del.remove(21);

    let to_str = |r: &[Residue]| r.iter().map(|a| a.to_char()).collect::<String>();
    let seqs = vec![
        format!("wt:{wt}"),
        format!("sec_sub:{}", to_str(&pure_sec)),
        format!("mixed_idr_del:{}", to_str(&mixed_idr_del)),
        format!("sec_del:{}", to_str(&pure_sec_del)),
    ];
    let query = ConstructAuditQuery::new(wt);
    let (_meta, entries) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land,
        query: &query,
        seqs: &seqs,
        expressed_parent_residues: Some(&wt_res),
        site_track: Some(&track),
        invalid_entry_indices: &[],
        explicit_edits: None,
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: None,
    })
    .expect("batch eval")
    .expect("ParentAnchored");

    let by_label = |lbl: &str| {
        entries
            .iter()
            .find(|e| e.construct_label == lbl)
            .unwrap_or_else(|| panic!("missing {lbl}"))
    };
    assert_eq!(
        by_label("sec_sub").struct3d_status,
        Some(BatchStruct3dStatus::OutsidePrimary3dDomain)
    );
    assert_eq!(
        by_label("sec_del").struct3d_status,
        Some(BatchStruct3dStatus::OutsidePrimary3dDomain)
    );
    let mixed = by_label("mixed_idr_del");
    assert_eq!(
        mixed.struct3d_status,
        Some(BatchStruct3dStatus::UnmodeledBackboneGap),
        "mixed secondary-domain sub + unmodeled IDR deletion must obey UnmodeledBackboneGap > OutsidePrimary3dDomain: {mixed:?}"
    );
    assert!(
        !mixed.unmodeled_3d_sites.is_empty(),
        "unmodeled IDR deletion positions must populate unmodeled_3d_sites"
    );
}
