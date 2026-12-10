use super::*;
use pvault_core::biophysics::pvvep::{
    DualGraphTensors, IndelRegisterPolicy, Pvvep05DefaultIndelMode, Pvvep05FusionConfig,
    Pvvep05TowerOutput,
};

fn residues_from_ascii(s: &str) -> Vec<Residue> {
    s.bytes()
        .map(|b| Residue::from_ascii(b).expect("canonical residue"))
        .collect()
}

fn empty_tower_output(l: usize) -> Pvvep05TowerOutput {
    Pvvep05TowerOutput {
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
    let fused = Pvvep05FusedOutput {
        seq_len: l,
        rms_min_scale: Pvvep05FusionConfig::default().rms_min_scale,
        indel_reg_policy: IndelRegisterPolicy::default(),
        struct3d: with_3d.then(|| empty_tower_output(l)),
        evo: with_evo.then(|| empty_tower_output(l)),
        sigma_3d: with_3d.then_some(1.5_f32),
        sigma_evo: with_evo.then_some(2.0_f32),
        alpha_3d,
        beta_evo,
        s_3d_tilde: s3d_tilde,
        s_msa_tilde,
        fused_single_de,
    };
    let struct3d_single_de_nats = fused.struct3d_single_de_nats();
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
        neural: LandscapeNeuralOutput::V5(Box::new(fused)),
        default_indel_mode: Pvvep05DefaultIndelMode::HybridS2,
        struct3d_single_de_nats,
        ref_to_atom: (0..l).map(Some).collect(),
        msa_col_covered: vec![with_evo; l],
        analytical_msa: None,
        analytical_3d: None,
        cofactor_blind_atom_mask: vec![false; l],
        template_mismatch_atom_mask: vec![false; l],
        fitness_source,
        vep_model_label: "PVVEP05".to_owned(),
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
    let report = scan_pvvep_windowed_dms(
        &land,
        1,
        5,
        10,
        Some(&locked),
        CompartmentRedoxRegime::OxidizingDisulfide,
    )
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
    assert!(land.pross_vep_guidance().is_some());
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

    let dms = scan_pvvep_windowed_dms(
        &land,
        1,
        5,
        10,
        None,
        CompartmentRedoxRegime::ReducingCytosol,
    )
    .expect("dms report");
    assert_eq!(dms.unaligned_positions, vec![2, 4]);
    assert_eq!(dms.mutable_columns_count, 3);
    assert_eq!(dms.evaluated_single_mutants, 3 * 19);
}

#[test]
fn multi_mutant_primary_edit_selects_worst_site_and_uses_nats_for_3d_only() {
    let mut land_3d = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", false, true);
    // Construct a benign first mutation (pos 0 -> A = +0.5 nats) and a catastrophic second
    // mutation (pos 1 -> A = -4.0 nats) under `Pvvep3dOnly`.
    if let LandscapeNeuralOutput::V5(ref mut fused) = land_3d.neural {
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
    let primary = select_batch_substitution_primary_edit(&land_3d, &ref_res, 0, &muts, &combined)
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
