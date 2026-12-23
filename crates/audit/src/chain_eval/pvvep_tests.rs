use super::*;
use pvault_core::biophysics::pvvep::{
    DualGraphTensors, IndelRegisterPolicy, Pvvep07TowerOutput, Pvvep08FusionConfig,
    Pvvep08FusionMode, PvvepStruct3dInput, PvvepStructureModality,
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
    let make_tower = |pos_val: f32, neg_val: f32| {
        let mut t = empty_tower_output(l);
        for (i, row) in t.h_i.iter_mut().enumerate() {
            let wt = usize::from(wt_aa[i]);
            for (a, slot) in row.iter_mut().enumerate() {
                if a != wt {
                    *slot = if a == 0 { pos_val } else { neg_val };
                }
            }
        }
        t
    };
    let s3d_tower = with_3d.then(|| make_tower(1.2, -0.8));
    let evo_tower = with_evo.then(|| make_tower(0.5, -1.1));
    let coords = vec![0.0_f32; l * 12];
    let coord_mask = vec![true; l];
    let has_msa_col = vec![true; l];
    let input = Pvvep07ProteinInput {
        seq_len: l,
        crop_start: 0,
        orig_len: l,
        struct_3d: with_3d.then_some(PvvepStruct3dInput {
            coord_n_ca_c_o: &coords,
            coord_mask: &coord_mask,
            dssp_3di_u8: None,
            hse_up_down: None,
            plddt: None,
            modality: PvvepStructureModality::Experimental,
            resolution_hundredths: 200,
        }),
        struct_3d_extra: None,
        evo_msa: with_evo.then_some(pvault_core::biophysics::pvvep::Pvvep07EvoMsaInput {
            shell_profiles_u8: [None; 5],
            shell_log1p_neff: [3.5, 2.5, 1.5, 0.0, 0.0],
            tier_neff: 25.0,
            tier_scalars: None,
            has_msa_col: &has_msa_col,
            tkf91_indel_f16: None,
            evo_clade_jump_u8: None,
            evo_clade_depth_u8: None,
            boltz_loo_b4_f16: None,
            boltz_loo_b16_f16: None,
            e_ind_wtfree_f16: None,
            apc_mi: None,
            gauss_dca: None,
            gauss_dca_j_pairs: None,
            has_gauss_dca: false,
            prod_gemme_delta_e: None,
        }),
        regime_override: None,
    };
    let fused = fuse_pvvep08_towers(
        s3d_tower,
        evo_tower,
        &wt_aa,
        &input,
        Pvvep08FusionConfig {
            fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
            s3d_potts_temp: 1.0,
            evo_potts_temp: 1.0,
            fusion_indel_phys3d_alpha: 0.0,
            indel_reg_policy: IndelRegisterPolicy::default(),
            ..Pvvep08FusionConfig::default()
        },
    )
    .expect("valid synthetic PVVEP08 landscape");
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
        fused: Box::new(fused),
        ref_to_atom: (0..l).map(Some).collect(),
        struct3d_col_covered: vec![with_3d; l],
        msa_col_covered: vec![with_evo; l],
        analytical_3d: None,
        gnm_dynamics_f16: None,
        gnm_valid_components: 0,
        gnm_max_component_size: 0,
        cofactor_blind_atom_mask: vec![false; l],
        template_mismatch_atom_mask: vec![false; l],
        fitness_source,
        vep_model_label: "PVVEP08".to_owned(),
        neff: if with_evo { 25.0 } else { 1.0 },
        msa_source: if with_evo {
            crate::dto::MsaSourceKind::SingleCluster
        } else {
            crate::dto::MsaSourceKind::None
        },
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
    assert!(
        (m1a.struct3d_delta_e.expect("3d bits") - (1.2 * core::f32::consts::LOG2_E)).abs() < 1e-3
    );
    assert!(
        (m1a.evo_indep_bits.expect("evo bits") - (0.5 * core::f32::consts::LOG2_E)).abs() < 1e-3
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
fn commit3_unit_homogeneous_bits_3_number_breakdown_and_threshold_parity() {
    use pvault_core::epistasis::{
        EffectClassStructuralGuards, FitnessSource, MutationalEffectClass,
        MutationalEffectClassInput,
    };

    // 1. Single-construct summary carries all 3 unit-homogeneous bits fields under Dual,
    //    omits evo_delta_e under Pvvep3dOnly, and omits struct3d_delta_e under PvvepEvoOnly.
    let land_dual = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", true, true);
    let mut query = land_dual.ref_residues.clone();
    query[0] = Residue::A;
    let res_dual = score_single_construct_on_landscape(
        &land_dual,
        &query,
        0,
        Some("REF".to_owned()),
        &[],
        pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic,
        None,
    )
    .expect("dual score");
    assert_eq!(res_dual.summary.evo_delta_e, res_dual.evo_total_bits);
    assert!(
        (res_dual.summary.struct3d_delta_e.expect("3d bits") - (1.2 * core::f32::consts::LOG2_E))
            .abs()
            < 1e-3
    );
    assert!(
        (res_dual.summary.evo_delta_e.expect("evo bits") - (0.5 * core::f32::consts::LOG2_E)).abs()
            < 1e-3
    );

    let land_3d = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", false, true);
    let res_3d = score_single_construct_on_landscape(
        &land_3d,
        &query,
        0,
        Some("REF".to_owned()),
        &[],
        pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic,
        None,
    )
    .expect("3d-only score");
    assert_eq!(res_3d.summary.evo_delta_e, None);
    assert!(res_3d.summary.struct3d_delta_e.is_some());

    let land_evo = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", true, false);
    let res_evo = score_single_construct_on_landscape(
        &land_evo,
        &query,
        0,
        Some("REF".to_owned()),
        &[],
        pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic,
        None,
    )
    .expect("evo-only score");
    assert!(res_evo.summary.evo_delta_e.is_some());
    assert_eq!(res_evo.summary.struct3d_delta_e, None);

    // 2. LOG2_E-scaled threshold boundary invariance (0 flips vs legacy nats cutoffs).
    let eps = 1e-3_f32;
    assert_eq!(
        MutationalEffectClass::deleterious_for_struct3d(
            Some(-core::f32::consts::LOG2_E - eps),
            false
        ),
        MutationalEffectClass::Destabilizing3d
    );
    assert_eq!(
        MutationalEffectClass::deleterious_for_struct3d(
            Some(-core::f32::consts::LOG2_E + eps),
            false
        ),
        MutationalEffectClass::EvolutionarilyIntolerant
    );
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -0.4,
            msa_total_delta_e: Some(-2.5),
            struct3d_delta_e: Some(0.5 * core::f32::consts::LOG2_E + eps),
            fitness_source: FitnessSource::PvvepDual3dEvo,
            guards: EffectClassStructuralGuards::EMPTY,
        }),
        MutationalEffectClass::DiscordantMsa3d
    );
    assert_eq!(
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: -0.4,
            msa_total_delta_e: Some(-2.5),
            struct3d_delta_e: Some(0.5 * core::f32::consts::LOG2_E - eps),
            fitness_source: FitnessSource::PvvepDual3dEvo,
            guards: EffectClassStructuralGuards::EMPTY,
        }),
        MutationalEffectClass::NearlyNeutral
    );
}

#[test]
fn landscape_indel_and_windowed_dms_respect_locks_and_redox_note() {
    let land = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", true, true);
    let del_seq = residues_from_ascii("MDEFGHIKLMQRSTVWYD");
    let del_bits = land.score_indel_bits(&del_seq).expect("indel score");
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
    {
        let fused = land_3d.fused.as_mut();
        fused.alpha_3d.fill(1.0);
        fused.beta_evo.fill(0.0);
        fused.fused_single_de_nats[0][0] = 0.5;
        fused.fused_single_de_nats[1][0] = -4.0;
        let wt0 = usize::from(land_3d.wt_aa[0]);
        let wt1 = usize::from(land_3d.wt_aa[1]);
        if let Some(ref mut c3) = fused.struct3d_cond_w {
            c3[0][0] = c3[0][wt0] + 0.5;
            c3[1][0] = c3[1][wt1] - 4.0;
        }
        if let Some(ref mut r3) = fused.struct3d_cond_raw {
            r3[0][0] = r3[0][wt0] + 0.5;
            r3[1][0] = r3[1][wt1] - 4.0;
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
    // exact calibrated bit units (-4.0 * LOG2_E ≈ -5.77 bits).
    assert!(
        rendered.contains("D2A") && rendered.contains("-5.77 bits"),
        "expected D2A (-5.77 bits), got: {rendered}"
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
        layer2_ctx: None,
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
        layer2_ctx: None,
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

fn eval_v8_evo_m1a_bits(
    v8_view: &pvault_core::biophysics::pvvep::Pvvep08WeightsView<'_>,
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
    let mut v8_scratch = Pvvep07Scratch::new();
    let evo = run_pvvep08_evo_forward(v8_view, &inp, &mut v8_scratch).expect("evo forward");
    let fused =
        fuse_pvvep08_towers(None, Some(evo), wt_aa, &inp, v8_view.config().fusion).expect("fuse");
    fused
        .score_substitutions_decomposed(wt_aa, &[(0, 0)])
        .delta_e_total_bits
}

fn build_v8_evo_test_vault_and_model(
    wt: &str,
) -> (
    tempfile::TempDir,
    VaultReader<pvault_storage::backend::LocalMmapStorage>,
    MappedPvvepModel,
) {
    use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID V8_EVO_TEST\nWT {wt}\n\
         H1 MDEFGHIKLMNPQRSTVWYA\nH2 MDEFGHIKLMNPQRSTAWYK\n\
         H3 MDEFGHIKLMAPQRSTVWYK\nH4 MDEFGHIKAMNPQRSTVWYK\n//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse sto");
    let vault_path = tmp.path().join("v8_evo.pvault");
    writer.finish(&vault_path).expect("finish vault");
    let reader =
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("open vault");

    let model_path = tmp.path().join("v8_evo.pvvep");
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        s3d_hidden_dim: 16,
        evo_hidden_dim: 16,
        s3d_num_layers: 0,
        evo_num_layers: 1,
        s3d_k_neighbors: 4,
        evo_k_neighbors: 4,
        partner_k_neighbors: 2,
        evo_use_gauss_dca_skip: false,
        seed: 0x6A44_A025,
        ..SyntheticPvvep08Spec::default()
    });
    std::fs::write(&model_path, buf.as_bytes()).expect("write model");
    let model = MappedPvvepModel::open(&model_path).expect("open model");
    (tmp, reader, model)
}

#[test]
fn build_v8_landscape_matches_direct_evo_forward_parity() {
    let wt = "MDEFGHIKLMNPQRSTVWYK";
    let (_tmp, reader, model) = build_v8_evo_test_vault_and_model(wt);

    let ref_res = residues_from_ascii(wt);
    let msa_ctx = PvvepMsaStageCtx {
        reader: &reader,
        env_vaults: &[],
        primary_cluster_id: ClusterId::new(0),
        filtered_seqs: None,
        pinned_seq_id: None,
        pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
        precomputed_primary_hits: None,
        pool_scope: MsaPoolScope::MultiClusterPooled,
    };
    let mut cache = ChainVepCache::default();
    let land = cache
        .get_or_build_landscape(&PvvepLandscapeRequest::unwindowed(
            &model,
            &ref_res,
            None,
            Some(&msa_ctx),
            true,
            false,
        ))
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
    let wt_free_bundle = summarize_evo_v5_from_staged_pool(
        &ref_res,
        &pool,
        0.0_f32,
        ref_msa_scratch.mi_scratch_mut(),
    )
    .expect("wt-free bundle");
    let v8_view = model.view().expect("v8 view");
    let wt_aa = residues_to_aa_u8(&ref_res);
    let expected_bits = eval_v8_evo_m1a_bits(&v8_view, &wt_aa, &wt_free_bundle);
    assert_eq!(
        audit_m1a.delta_e_total.to_bits(),
        PvvepProteinLandscape::f64_to_clean_f32(expected_bits).to_bits(),
        "audit PVVEP08 landscape must match direct EvoTowerV6 forward pass bit-for-bit"
    );
}

#[test]
fn mixed_unmodeled_3d_and_msa_overhang_masks_prevent_score_leakage() {
    let mut land = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", true, true);
    // Pos 0: modeled 3D + MSA covered.
    // Pos 1: unmodeled 3D gap (`alpha_3d[1] = 0.0`, `ref_to_atom[1] = None`), but carries
    //        fabricated non-zero 3D score and a non-zero `j_ij` coupling to pos 0!
    // Pos 2: 3D-covered, MSA-uncovered overhang (`msa_col_covered[2] = false`, `alpha_3d[2] > 0`,
    //        `beta_evo[2] > 0`, fabricated non-zero Evo score).
    land.ref_to_atom[1] = None;
    land.struct3d_col_covered[1] = false;
    land.msa_col_covered[2] = false;
    {
        let fused = land.fused.as_mut();
        fused.alpha_3d[1] = 0.0;
        fused.beta_evo[1] = 1.0;
        fused.alpha_3d[2] = 1.0;
        fused.beta_evo[2] = 0.5;
        let wt1 = usize::from(land.wt_aa[1]);
        let wt2 = usize::from(land.wt_aa[2]);
        if let Some(ref mut r3) = fused.struct3d_cond_raw {
            r3[1][0] = r3[1][wt1] - 5.0; // fabricated unmodeled 3D score that MUST NOT leak
        }
        if let Some(ref mut c3) = fused.struct3d_cond_w {
            c3[1][0] = c3[1][wt1] - 5.0;
            c3[2][0] = c3[2][wt2] + 1.2;
        }
        if let Some(ref mut re) = fused.evo_cond_raw {
            re[2][0] = re[2][wt2] + 3.5; // fabricated empty-MSA score that MUST NOT leak
        }
        if let Some(ref mut ce) = fused.evo_cond_w {
            ce[2][0] = ce[2][wt2] + 3.5;
        }
        fused.fused_single_de_nats[2][0] = 1.2;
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

        // 1. Unmodeled site 1 (`struct3d_col_covered[1] == false`) must abstain on `struct3d_total_nats`.
        let unmodeled_only = fused.score_substitutions_decomposed_with_masks(
            &land.wt_aa,
            &[(1, 0)],
            Some(&land.struct3d_col_covered),
            None,
        );
        assert_eq!(unmodeled_only.struct3d_total_nats, None);
        let modeled_only = fused.score_substitutions_decomposed_with_masks(
            &land.wt_aa,
            &[(0, 0)],
            Some(&land.struct3d_col_covered),
            None,
        );
        assert!(modeled_only.struct3d_total_nats.is_some_and(|v| v != 0.0));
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
    {
        let fused = land_3d.fused.as_mut();
        assert_eq!(fused.alpha_3d[1], 1.0);
        let wt1 = usize::from(land_3d.wt_aa[1]);
        if let Some(ref mut r3) = fused.struct3d_cond_raw {
            r3[1][0] = r3[1][wt1] - 7.5;
        }
        if let Some(ref mut c3) = fused.struct3d_cond_w {
            c3[1][0] = c3[1][wt1] - 7.5;
        }
        fused.fused_single_de_nats[1][0] = -7.5;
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
        let unmodeled_3d = fused.score_substitutions_decomposed_with_masks(
            &land_3d.wt_aa,
            &[(1, 0)],
            Some(&land_3d.struct3d_col_covered),
            None,
        );
        assert_eq!(unmodeled_3d.struct3d_total_nats, None);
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

    // 2. Single-tower `PvvepEvoOnly` (`beta_evo = [m_evo; L]` > 0): MSA-uncovered pos 1 MUST NOT leak
    //    into `delta_e_total` and batch entry MUST report `unscored_positions = [2]`, `scored_edit_count = 1`.
    let mut land_evo = synthetic_v5_landscape("MDEFGHIKLMNPQRSTVWYD", true, false);
    land_evo.msa_col_covered[1] = false;
    {
        let fused = land_evo.fused.as_mut();
        assert!(fused.beta_evo[1] > 0.0 && fused.beta_evo[1] <= 1.0);
        let wt1 = usize::from(land_evo.wt_aa[1]);
        if let Some(ref mut re) = fused.evo_cond_raw {
            re[1][0] = re[1][wt1] - 8.0;
        }
        if let Some(ref mut ce) = fused.evo_cond_w {
            ce[1][0] = ce[1][wt1] - 8.0;
        }
        fused.fused_single_de_nats[1][0] = -8.0;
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
        layer2_ctx: None,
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
        layer2_ctx: None,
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

    let mut parent = make_238aa_gfp_like_seq();
    parent.replace_range(65..67, "YG");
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
        layer2_ctx: None,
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
        layer2_ctx: None,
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

    // Wave 27 (`INV-W27-UNIFIED-DELINS-FORWARD-2`): passing the raw 174-aa bounding-box sequence
    // directly to `UnifiedMdi` (`score_indel_bits`) now recovers `S65T + del238` via exact O(del_len)
    // prefix-suffix min-mismatch placement rather than suffering a bogus 174-aa double-gap-open
    // collapse (`> 10` bits divergence).
    let (_lbl, combo_res) =
        parse_labeled_construct_sequence_tolerant(&mat.records[2], 2).expect("parse COMBO");
    let bbox_score = land.score_indel_bits(&combo_res).expect("bbox score");
    let decomp_score = find_entry(&entries_mut, "COMBO")
        .composite_score
        .expect("combo score");
    assert!(
        bbox_score.is_finite() && (bbox_score - decomp_score).abs() < 10.0,
        "Wave 27 raw 174-aa bounding-box ({bbox_score}) must recover S65T+del238 cleanly near decomposed ({decomp_score}) without 174-aa double-gap collapse"
    );
}

fn build_unmodeled_tail_layer2_ctx(
    len: usize,
    unmodeled: core::ops::Range<usize>,
) -> AuditIndelLayer2Context {
    let mut structured_3d_mask = vec![true; len];
    for slot in &mut structured_3d_mask[unmodeled] {
        *slot = false;
    }
    AuditIndelLayer2Context::build(&OverhangMaskBuildInput {
        cargo_len: len,
        cargo_offset0: 0,
        structured_3d_mask: &structured_3d_mask,
        afdb_low_plddt_mask: &vec![false; len],
        pfam_spans_expressed: &[],
        tm_spans_expressed: &[],
        has_beta_omp: false,
        idr_spans_expressed: &[],
        predicted_leader: None,
    })
}

#[test]
fn batch_leaderboard_mutations_vs_construct_seqs_parity_and_terminal_tail_ultraconserved_guard() {
    use pvault_core::epistasis::materialize_mutation_specs_with_edits;

    let mut parent = make_238aa_gfp_like_seq();
    parent.replace_range(65..67, "YG");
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
    let layer2_ctx = build_unmodeled_tail_layer2_ctx(parent_res.len(), 230..238);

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
        layer2_ctx: Some(&layer2_ctx),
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
        layer2_ctx: Some(&layer2_ctx),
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
fn unified_mdi_landscape_matches_wire_bits_and_equal_len_substitutions() {
    use pvault_core::biophysics::pvvep::score_pvvep08_indel_edit_span_unified_mdi_nats;

    let seq = "MDEFGHIKLMNPQRSTVWYD";
    let land = synthetic_v5_landscape(seq, true, true);
    let del_res = residues_from_ascii("MDEFGHKLMNPQRSTVWYD"); // del I7
    let b_del = land
        .score_indel_bits(&del_res)
        .expect("UnifiedMdi deletion bits");

    let expected_nats =
        score_pvvep08_indel_edit_span_unified_mdi_nats(&land.fused, &land.wt_aa, (6, 7), b"");
    let expected_bits =
        PvvepProteinLandscape::f64_to_clean_f32(expected_nats * core::f64::consts::LOG2_E);
    assert_eq!(b_del.to_bits(), expected_bits.to_bits());

    // Equal-length replacement routed through `score_indel_span_bits` must match
    // `score_substitutions_decomposed_with_masks` identically.
    let mut repl_res = residues_from_ascii(seq);
    repl_res[5] = Residue::A;
    repl_res[6] = Residue::W;
    let eq_bits = land
        .score_indel_span_bits(5, 7, &repl_res[5..7])
        .expect("equal-length replacement bits");
    let decomp = land
        .score_substitutions(&[(5, Residue::A.as_u8()), (6, Residue::W.as_u8())])
        .expect("decomposed substitution bits");
    assert!(
        (f64::from(eq_bits) - f64::from(decomp.delta_e_total)).abs() < 1e-5,
        "equal-length indel span ({eq_bits}) must match substitution scorer ({})",
        decomp.delta_e_total
    );

    // Non-unit temperature calibration (`T_s3d = 1.314, T_evo = 2.255`): `score_indel_bits` must
    // scale calibrated physical nats by exact `LOG2_E`.
    let mut land_cal = synthetic_v5_landscape(seq, true, false);
    land_cal.fused.s3d_potts_temp = 1.314;
    land_cal.fused.evo_potts_temp = 2.255;
    let b_cal = land_cal
        .score_indel_bits(&del_res)
        .expect("calibrated UnifiedMdi indel");
    let nats_cal = score_pvvep08_indel_edit_span_unified_mdi_nats(
        &land_cal.fused,
        &land_cal.wt_aa,
        (6, 7),
        b"",
    );
    let expected_cal =
        PvvepProteinLandscape::f64_to_clean_f32(nats_cal * core::f64::consts::LOG2_E);
    assert_eq!(b_cal.to_bits(), expected_cal.to_bits());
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
        layer2_ctx: None,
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
        layer2_ctx: None,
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

fn make_helical_test_atoms(len: usize) -> Vec<BackboneResidueAtoms> {
    (0..len)
        .map(|i| {
            let t = i as f32;
            let ang = t * 1.745_329_3_f32;
            let r = 2.3_f32;
            let cx = r * ang.cos();
            let cy = r * ang.sin();
            let cz = 1.5_f32 * t;
            BackboneResidueAtoms {
                n: [cx - 0.5, cy - 0.4, cz - 0.5],
                ca: [cx, cy, cz],
                c: [cx + 0.5, cy + 0.4, cz + 0.5],
                o: [cx + 0.9, cy + 0.7, cz + 0.8],
                cb: [cx - 0.2, cy + 1.4, cz + 0.3],
            }
        })
        .collect()
}

fn build_v8_test_vault_and_p3d(
    wt: &str,
) -> (
    tempfile::TempDir,
    VaultReader<pvault_storage::backend::LocalMmapStorage>,
    PrecomputedCluster3d,
) {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let tmp = tempfile::tempdir().expect("tempdir");
    let wt_bytes = wt.as_bytes();
    let mut h1 = wt_bytes.to_vec();
    h1[wt.len() - 1] = b'A';
    let mut h2 = wt_bytes.to_vec();
    h2[wt.len() - 3] = b'A';
    let mut h3 = wt_bytes.to_vec();
    h3[wt.len() / 2] = b'V';
    let mut h4 = wt_bytes.to_vec();
    h4[2] = b'L';
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID V8_AUDIT_TEST\nWT {wt}\nH1 {}\nH2 {}\nH3 {}\nH4 {}\n//\n",
        std::str::from_utf8(&h1).expect("utf8"),
        std::str::from_utf8(&h2).expect("utf8"),
        std::str::from_utf8(&h3).expect("utf8"),
        std::str::from_utf8(&h4).expect("utf8"),
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse sto");
    let vault_path = tmp.path().join("v8_test.pvault");
    writer.finish(&vault_path).expect("finish vault");
    let reader =
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("open vault");

    let ref_res = residues_from_ascii(wt);
    let atoms = make_helical_test_atoms(ref_res.len());
    let mut p3d = crate::tests::fixtures::build_synthetic_precomputed_3d(&ref_res, atoms, None);
    p3d.resolved_3d.structure_source = Some(pvault_core::types::StructureSource::WwPdb);
    p3d.resolved_3d.resolution_angstroms = Some(1.6);
    (tmp, reader, p3d)
}

fn write_synthetic_v8_model(
    path: &std::path::Path,
    spec: pvault_core::biophysics::pvvep::SyntheticPvvep08Spec,
) -> MappedPvvepModel {
    let buf = pvault_core::biophysics::pvvep::build_synthetic_pvvep08_buf(spec);
    std::fs::write(path, buf.as_bytes()).expect("write synthetic pvvep08");
    MappedPvvepModel::open(path).expect("open synthetic pvvep08")
}

fn base_v8_test_spec(seed: u64) -> pvault_core::biophysics::pvvep::SyntheticPvvep08Spec {
    use pvault_core::biophysics::pvvep::{
        Pvvep08FusionMode, Pvvep08IndelPhysMode, SyntheticPvvep08Spec,
    };
    SyntheticPvvep08Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        s3d_hidden_dim: 16,
        evo_hidden_dim: 16,
        s3d_num_layers: 1,
        evo_num_layers: 1,
        s3d_k_neighbors: 4,
        evo_k_neighbors: 4,
        partner_k_neighbors: 2,
        evo_use_gauss_dca_skip: false,
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        indel_phys_mode: Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos,
        fusion_indel_phys3d_alpha: 1.0,
        seed,
        ..SyntheticPvvep08Spec::default()
    }
}

fn v8_test_msa_ctx(
    reader: &VaultReader<pvault_storage::backend::LocalMmapStorage>,
) -> PvvepMsaStageCtx<'_, pvault_storage::backend::LocalMmapStorage> {
    PvvepMsaStageCtx {
        reader,
        env_vaults: &[],
        primary_cluster_id: ClusterId::new(0),
        filtered_seqs: None,
        pinned_seq_id: None,
        pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
        precomputed_primary_hits: None,
        pool_scope: MsaPoolScope::MultiClusterPooled,
    }
}

fn build_v8_dual_req<'a>(
    model: &'a MappedPvvepModel,
    ref_residues: &'a [Residue],
    p3d: &'a PrecomputedCluster3d,
    msa_ctx: &'a PvvepMsaStageCtx<'a, pvault_storage::backend::LocalMmapStorage>,
) -> PvvepLandscapeRequest<'a, pvault_storage::backend::LocalMmapStorage> {
    PvvepLandscapeRequest::unwindowed(model, ref_residues, Some(p3d), Some(msa_ctx), true, true)
}

#[test]
fn pvvep08_chain_cache_dispatches_dual_3d_and_evo_landscapes() {
    use pvault_core::biophysics::pvvep::SyntheticPvvep08Spec;

    let wt = "MDEFGHIKLMNPQRSTVWYK";
    let ref_res = residues_from_ascii(wt);
    let (tmp, reader, p3d) = build_v8_test_vault_and_p3d(wt);
    let msa_ctx = v8_test_msa_ctx(&reader);
    let base_v8 = base_v8_test_spec(0x0082_C201);

    let dual_model = write_synthetic_v8_model(&tmp.path().join("v8_dual.pvvep"), base_v8);
    let s3d_only_model = write_synthetic_v8_model(
        &tmp.path().join("v8_3d.pvvep"),
        SyntheticPvvep08Spec {
            num_members_evo: 0,
            evo_num_layers: 0,
            ..base_v8
        },
    );
    let evo_only_model = write_synthetic_v8_model(
        &tmp.path().join("v8_evo.pvvep"),
        SyntheticPvvep08Spec {
            num_members_3d: 0,
            s3d_num_layers: 0,
            ..base_v8
        },
    );

    let mut cache = ChainVepCache::default();
    let land_dual = cache
        .get_or_build_landscape(&build_v8_dual_req(&dual_model, &ref_res, &p3d, &msa_ctx))
        .expect("V8 Dual landscape must build (zero silent fallback)");
    assert_eq!(land_dual.vep_model_label, "PVVEP08");
    assert_eq!(land_dual.fitness_source, FitnessSource::PvvepDual3dEvo);
    assert!(land_dual.analytical_3d.is_some());

    let land_3d = cache
        .get_or_build_landscape(&build_v8_dual_req(
            &s3d_only_model,
            &ref_res,
            &p3d,
            &msa_ctx,
        ))
        .expect("V8 3D-only landscape");
    assert_eq!(land_3d.vep_model_label, "PVVEP08");
    assert_eq!(land_3d.fitness_source, FitnessSource::Pvvep3dOnly);
    assert!(land_3d.analytical_3d.is_some() && land_3d.msa_col_covered.is_empty());

    let land_evo = cache
        .get_or_build_landscape(&build_v8_dual_req(
            &evo_only_model,
            &ref_res,
            &p3d,
            &msa_ctx,
        ))
        .expect("V8 Evo-only landscape");
    assert_eq!(land_evo.vep_model_label, "PVVEP08");
    assert_eq!(land_evo.fitness_source, FitnessSource::PvvepEvoOnly);
    assert!(land_evo.analytical_3d.is_none() && land_evo.struct3d_col_covered.is_empty());
}

#[test]
fn pvvep08_chain_cache_content_addressed_keys_isolate_c1_c2_and_recalibrated_same_path() {
    use pvault_core::biophysics::pvvep::{Pvvep08IndelPhysMode, SyntheticPvvep08Spec};

    let wt = "MDEFGHIKLMNPQRSTVWYK";
    let ref_res = residues_from_ascii(wt);
    let (tmp, reader, p3d) = build_v8_test_vault_and_p3d(wt);
    let msa_ctx = v8_test_msa_ctx(&reader);
    let base_v8 = base_v8_test_spec(0x0082_C201);

    let alt_path = tmp.path().join("v8_temp_alt.pvvep");
    let alt_model = write_synthetic_v8_model(
        &alt_path,
        SyntheticPvvep08Spec {
            s3d_potts_temp: 1.75,
            ..base_v8
        },
    );

    let shared_path = tmp.path().join("same_slot.pvvep");
    let c1_model = write_synthetic_v8_model(
        &shared_path,
        SyntheticPvvep08Spec {
            indel_phys_mode: Pvvep08IndelPhysMode::C1V721,
            ..base_v8
        },
    );
    let c2_stage = tmp.path().join("same_slot_c2.tmp");
    let _ = write_synthetic_v8_model(&c2_stage, base_v8);
    std::fs::rename(&c2_stage, &shared_path).expect("atomic swap");
    let c2_model = MappedPvvepModel::open(&shared_path).expect("open swapped C2");
    assert_eq!(c1_model.file_bytes(), c2_model.file_bytes());

    let mut cache = ChainVepCache::default();
    let land_c1 = cache
        .get_or_build_landscape(&build_v8_dual_req(&c1_model, &ref_res, &p3d, &msa_ctx))
        .expect("C1");
    let land_alt = cache
        .get_or_build_landscape(&build_v8_dual_req(&alt_model, &ref_res, &p3d, &msa_ctx))
        .expect("alt temp");
    assert_eq!(land_alt.vep_model_label, "PVVEP08");
    assert!(!Arc::ptr_eq(&land_c1, &land_alt));

    let land_c2 = cache
        .get_or_build_landscape(&build_v8_dual_req(&c2_model, &ref_res, &p3d, &msa_ctx))
        .expect("C2");
    assert!(
        !Arc::ptr_eq(&land_c1, &land_c2),
        "C1 and C2 at identical path must not alias"
    );
    assert_eq!(land_c1.fused.indel_phys_mode, Pvvep08IndelPhysMode::C1V721);
    assert_eq!(
        land_c2.fused.indel_phys_mode,
        Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos
    );
}

#[test]
fn pvvep08_landscape_substitutions_safety_masks_and_unmodeled_leakage() {
    let wt = "MDEFGHIKLMNPQRSTVWYK";
    let ref_res = residues_from_ascii(wt);
    let (tmp, reader, p3d) = build_v8_test_vault_and_p3d(wt);
    let msa_ctx = v8_test_msa_ctx(&reader);
    let model = write_synthetic_v8_model(
        &tmp.path().join("v8_masks.pvvep"),
        base_v8_test_spec(0x0082_AA11),
    );
    let mut cache = ChainVepCache::default();
    let land_arc = cache
        .get_or_build_landscape(&build_v8_dual_req(&model, &ref_res, &p3d, &msa_ctx))
        .expect("V8 landscape");
    drop(cache);
    let mut land = Arc::try_unwrap(land_arc).ok().expect("unique landscape");

    let wt_sc = land.score_substitutions(&[]).expect("wt");
    assert_eq!(wt_sc.delta_e_total, 0.0);
    assert_eq!(wt_sc.struct3d_delta_e, Some(0.0));
    assert_eq!(wt_sc.evo_indep_bits, Some(0.0));

    let s0 = land.score_substitutions(&[(0, 0)]).expect("M1A");
    let s01 = land.score_substitutions(&[(0, 0), (3, 1)]).expect("double");
    assert!(s0.delta_e_total.is_finite() && s0.struct3d_delta_e.is_some());
    assert!(s0.evo_total_bits.is_some() && s01.delta_e_total.is_finite());

    land.template_mismatch_atom_mask = vec![false; ref_res.len()];
    land.template_mismatch_atom_mask[0] = true;
    let mm = land
        .score_substitutions(&[(0, 0)])
        .expect("template mismatch");
    assert!(mm.has_template_mismatch_abstained && mm.struct3d_delta_e.is_none());
    assert_eq!(
        mm.delta_e_total.to_bits(),
        mm.evo_total_bits.expect("evo").to_bits()
    );
    land.template_mismatch_atom_mask[0] = false;

    land.ref_to_atom[3] = None;
    land.struct3d_col_covered[3] = false;
    land.msa_col_covered[3] = false;
    assert!(!land.can_score_site(3));
    assert!(land.score_substitutions(&[(3, 1)]).is_none());
    let mixed = land
        .score_substitutions(&[(0, 0), (3, 1)])
        .expect("mixed covered+uncovered");
    assert_eq!(mixed.delta_e_total.to_bits(), s0.delta_e_total.to_bits());
    assert_eq!(mixed.delta_e_epistatic, 0.0);
    assert_eq!(
        mixed.struct3d_delta_e.map(f32::to_bits),
        s0.struct3d_delta_e.map(f32::to_bits)
    );
    assert_eq!(
        mixed.evo_total_bits.map(f32::to_bits),
        s0.evo_total_bits.map(f32::to_bits)
    );

    land.msa_col_covered[2] = false;
    land.cofactor_blind_atom_mask = vec![false; ref_res.len()];
    land.cofactor_blind_atom_mask[2] = true;
    {
        let fused = land.fused.as_mut();
        fused.fused_single_de_nats[2][0] = 2.5;
        if let Some(ref mut c3) = fused.struct3d_cond_w {
            let wt2 = usize::from(land.wt_aa[2]);
            c3[2][0] = c3[2][wt2] + 2.5 * f64::from(fused.s3d_potts_temp);
        }
        if let Some(ref mut raw3) = fused.struct3d_cond_raw {
            let wt2 = usize::from(land.wt_aa[2]);
            raw3[2][0] = raw3[2][wt2] + 3.0;
        }
    }
    let blind = land
        .score_substitutions(&[(2, 0)])
        .expect("cofactor-blind overhang");
    assert_eq!(blind.evo_indep_bits, None);
    assert_eq!(blind.evo_total_bits, None);
    assert!(blind.delta_e_total <= 0.0 && blind.struct3d_delta_e.is_some_and(|v| v <= 0.0));
}

#[test]
fn pvvep08_landscape_indels_wire_bits_equal_len_parity_and_c1_vs_c2_propagation() {
    use pvault_core::biophysics::pvvep::{Pvvep08IndelPhysMode, SyntheticPvvep08Spec};

    let wt = "MDEFGHIKLMNPQRSTVWYK";
    let ref_res = residues_from_ascii(wt);
    let (tmp, reader, p3d) = build_v8_test_vault_and_p3d(wt);
    let msa_ctx = v8_test_msa_ctx(&reader);
    let make_spec = |mode: Pvvep08IndelPhysMode| SyntheticPvvep08Spec {
        indel_phys_mode: mode,
        indel_reg_half_win: 1,
        s3d_potts_temp: 1.314,
        evo_potts_temp: 2.255,
        ..base_v8_test_spec(0x0082_D1E1)
    };
    let c1_model = write_synthetic_v8_model(
        &tmp.path().join("v8_c1.pvvep"),
        make_spec(Pvvep08IndelPhysMode::C1V721),
    );
    let c2_model = write_synthetic_v8_model(
        &tmp.path().join("v8_c2.pvvep"),
        make_spec(Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos),
    );
    let mut cache = ChainVepCache::default();
    let land_c1 = cache
        .get_or_build_landscape(&build_v8_dual_req(&c1_model, &ref_res, &p3d, &msa_ctx))
        .expect("C1 landscape");
    let land_c2 = cache
        .get_or_build_landscape(&build_v8_dual_req(&c2_model, &ref_res, &p3d, &msa_ctx))
        .expect("C2 landscape");

    let del_bits = land_c2.score_indel_span_bits(5, 7, &[]).expect("del bits");
    let ins_res = residues_from_ascii("AV");
    let ins_bits = land_c2
        .score_indel_span_bits(8, 8, &ins_res)
        .expect("ins bits");
    let delins_bits = land_c2
        .score_indel_span_bits(5, 8, &ins_res)
        .expect("delins bits");
    assert!(del_bits.is_finite() && ins_bits.is_finite() && delins_bits.is_finite());

    let fused_c2 = &land_c2.fused;
    let bundle = land_c2
        .analytical_3d
        .as_ref()
        .map(OwnedAnalyticalIndel3d::as_bundle);
    let expected_del_nats =
        pvault_core::biophysics::pvvep::score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
            fused_c2,
            &land_c2.wt_aa,
            (5, 7),
            b"",
            bundle
                .as_ref()
                .map(|b| (land_c2.ref_residues.as_slice(), b)),
        );
    let expected_del_bits =
        PvvepProteinLandscape::f64_to_clean_f32(expected_del_nats * core::f64::consts::LOG2_E);
    assert_eq!(del_bits.to_bits(), expected_del_bits.to_bits());

    let repl = residues_from_ascii("AW");
    let eq_bits = land_c2
        .score_indel_span_bits(5, 7, &repl)
        .expect("equal-length replacement bits");
    let sub_bits = land_c2
        .score_substitutions(&[(5, Residue::A.as_u8()), (6, Residue::W.as_u8())])
        .expect("sub bits");
    assert!(
        (f64::from(eq_bits) - f64::from(sub_bits.delta_e_total)).abs() < 1e-5,
        "V8 equal-length indel ({eq_bits}) must match substitution scorer ({})",
        sub_bits.delta_e_total
    );

    let c1_ins_bits = land_c1
        .score_indel_span_bits(8, 8, &ins_res)
        .expect("C1 ins bits");
    assert_ne!(
        c1_ins_bits.to_bits(),
        ins_bits.to_bits(),
        "C1 ({c1_ins_bits}) vs C2 ({ins_bits}) indel_phys_mode must propagate through ChainVepCache"
    );
}

#[test]
fn pvvep08_real_frozen_v82_poe_c2_fold1_smoke_test() {
    let rel = "data/vep-models/pvvep08_v80_fold1_runs/evo_v6_d160_238d_v80_clean_fold1/v82_candidates/pvvep08_v82_poe_c2_fold1.pvvep";
    let candidates = [
        std::path::PathBuf::from("/build").join(rel),
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .join(rel),
    ];
    let Some(model_path) = candidates.into_iter().find(|p| p.is_file()) else {
        eprintln!("skipping real v8.2 smoke test: frozen model not present in CI");
        return;
    };

    let model = MappedPvvepModel::open(&model_path).expect("open frozen v8.2 model");
    let desc = model.descriptor();
    assert_eq!(desc.format, "PVVEP08");
    assert_eq!(
        desc.version,
        pvault_core::biophysics::pvvep::PVVEP08_VERSION
    );
    assert!(desc.has_struct3d && desc.has_evo);

    let wt = "MDEFGHIKLMNPQRSTVWYACDEFGHIKLMNP";
    let ref_res = residues_from_ascii(wt);
    let (_tmp, reader, p3d) = build_v8_test_vault_and_p3d(wt);
    let msa_ctx = PvvepMsaStageCtx {
        reader: &reader,
        env_vaults: &[],
        primary_cluster_id: ClusterId::new(0),
        filtered_seqs: None,
        pinned_seq_id: None,
        pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
        precomputed_primary_hits: None,
        pool_scope: MsaPoolScope::MultiClusterPooled,
    };

    let mut cache = ChainVepCache::default();
    let land_3d = cache
        .get_or_build_landscape::<pvault_storage::backend::LocalMmapStorage>(
            &PvvepLandscapeRequest::unwindowed(&model, &ref_res, Some(&p3d), None, false, true),
        )
        .expect("real v8.2 3D-only landscape");
    assert_eq!(land_3d.vep_model_label, "PVVEP08");
    assert_eq!(land_3d.fitness_source, FitnessSource::Pvvep3dOnly);
    let s3d = land_3d
        .score_substitutions(&[(5, Residue::A.as_u8())])
        .expect("real v8.2 3D sub");
    assert!(s3d.delta_e_total.is_finite() && s3d.struct3d_delta_e.is_some());

    let land_dual = cache
        .get_or_build_landscape(&PvvepLandscapeRequest::unwindowed(
            &model,
            &ref_res,
            Some(&p3d),
            Some(&msa_ctx),
            true,
            true,
        ))
        .expect("real v8.2 Dual landscape");
    assert_eq!(land_dual.vep_model_label, "PVVEP08");
    assert_eq!(land_dual.fitness_source, FitnessSource::PvvepDual3dEvo);
    let sdual = land_dual
        .score_substitutions(&[(5, Residue::A.as_u8()), (10, Residue::W.as_u8())])
        .expect("real v8.2 dual multi-mutant");
    assert!(
        sdual.delta_e_total.is_finite()
            && sdual.struct3d_delta_e.is_some()
            && sdual.evo_total_bits.is_some()
    );
    let del_bits = land_dual
        .score_indel_span_bits(6, 8, &[])
        .expect("real v8.2 deletion");
    let ins_bits = land_dual
        .score_indel_span_bits(12, 12, &residues_from_ascii("EG"))
        .expect("real v8.2 insertion");
    assert!(del_bits.is_finite() && ins_bits.is_finite());
}

fn test_aa3(r: Residue) -> &'static str {
    match r.to_ascii_upper() {
        b'A' => "ALA",
        b'C' => "CYS",
        b'D' => "ASP",
        b'E' => "GLU",
        b'F' => "PHE",
        b'G' => "GLY",
        b'H' => "HIS",
        b'I' => "ILE",
        b'K' => "LYS",
        b'L' => "LEU",
        b'M' => "MET",
        b'N' => "ASN",
        b'P' => "PRO",
        b'Q' => "GLN",
        b'R' => "ARG",
        b'S' => "SER",
        b'T' => "THR",
        b'V' => "VAL",
        b'W' => "TRP",
        b'Y' => "TYR",
        _ => "UNK",
    }
}

fn make_inline_exp_pdb(chains: &[(char, &str, [f32; 3])]) -> String {
    use std::fmt::Write as _;
    let mut out = String::from("EXPDTA    X-RAY DIFFRACTION\n");
    let mut serial = 1usize;
    for &(cid, seq, shift) in chains {
        let res = residues_from_ascii(seq);
        let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); res.len()];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&res, &angles);
        for (idx, (r, bb)) in res.iter().zip(atoms.iter()).enumerate() {
            let rn = test_aa3(*r);
            let rs = idx + 1;
            for (aname, elem, xyz) in [
                (" N  ", "N", bb.n),
                (" CA ", "C", bb.ca),
                (" C  ", "C", bb.c),
                (" O  ", "O", bb.o),
            ] {
                let _ = writeln!(
                    out,
                    "ATOM  {serial:5} {aname} {rn} {cid}{rs:4}    {:8.3}{:8.3}{:8.3}  1.00 20.00           {elem}",
                    xyz[0] + shift[0],
                    xyz[1] + shift[1],
                    xyz[2] + shift[2],
                );
                serial += 1;
            }
        }
        let _ = writeln!(out, "TER");
    }
    out.push_str("END\n");
    out
}

#[test]
fn chain_vep_cache_isolates_monomer_vs_complex_and_shifted_partners() {
    use pvault_3d::pdb_ingest::parse_inline_structure_chains;
    use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};
    use pvault_query::service::discovery::{PrecomputedCluster3d, SameFrameBundleId};

    let seq_a = "MDAQELAKRVKDLLEKAEQLGVKVEVDGEKVKVTFDPKTAEELAKKVKEI";
    let seq_b = "GSVLKKLDEAAKTVAEELKKAGVEVKVDGKTVTFNPKTAEELAKKVKEIL";
    let ref_res = residues_from_ascii(seq_a);

    let parsed_mono =
        parse_inline_structure_chains(&make_inline_exp_pdb(&[('A', seq_a, [0.0, 0.0, 0.0])]), None)
            .expect("parse mono");
    let p3d_mono = PrecomputedCluster3d::from_inline_chain(&parsed_mono.chains[0]);
    assert!(p3d_mono.inline_oligomer_context().is_none());
    assert_eq!(p3d_mono.inline_oligomer_hash(), (0, 0));

    let parsed_c1 = parse_inline_structure_chains(
        &make_inline_exp_pdb(&[('A', seq_a, [0.0, 0.0, 0.0]), ('B', seq_b, [5.5, 0.0, 0.0])]),
        None,
    )
    .expect("parse c1");
    let bid_c1 = SameFrameBundleId::from_parsed_inline_structure(&parsed_c1);
    let p3d_c1 = PrecomputedCluster3d::from_inline_chain_in_bundle(&parsed_c1.chains, 0, bid_c1)
        .expect("c1 bundle");

    let parsed_c2 = parse_inline_structure_chains(
        &make_inline_exp_pdb(&[('A', seq_a, [0.0, 0.0, 0.0]), ('B', seq_b, [7.2, 0.8, 0.0])]),
        None,
    )
    .expect("parse c2");
    let bid_c2 = SameFrameBundleId::from_parsed_inline_structure(&parsed_c2);
    let p3d_c2 = PrecomputedCluster3d::from_inline_chain_in_bundle(&parsed_c2.chains, 0, bid_c2)
        .expect("c2 bundle");

    assert_ne!(p3d_c1.inline_oligomer_hash(), (0, 0));
    assert_ne!(p3d_c1.inline_oligomer_hash(), p3d_c2.inline_oligomer_hash());

    let tmp = tempfile::tempdir().expect("tempdir");
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec::default());
    let vep_path = tmp.path().join("pvvep08.pvvep");
    std::fs::write(&vep_path, buf.as_bytes()).expect("write vep");
    let model = MappedPvvepModel::open(&vep_path).expect("open vep");

    let mut cache = ChainVepCache::default();
    assert!(cache.resolve_or_cache_oligomer_context(&p3d_mono).is_none());
    let rel_mono = cache.base_atom_reliability(&p3d_mono).to_vec();
    let land_mono = cache
        .get_or_build_landscape::<pvault_storage::backend::LocalMmapStorage>(
            &PvvepLandscapeRequest::unwindowed(
                &model,
                &ref_res,
                Some(&p3d_mono),
                None,
                false,
                true,
            ),
        )
        .expect("monomer landscape");

    let ctx_c1 = cache
        .resolve_or_cache_oligomer_context(&p3d_c1)
        .expect("c1 oligomer context");
    assert!(ctx_c1.interface_mask.is_some() && ctx_c1.partner_context.is_some());
    assert_ne!(rel_mono, cache.base_atom_reliability(&p3d_c1));
    let land_c1 = cache
        .get_or_build_landscape::<pvault_storage::backend::LocalMmapStorage>(
            &PvvepLandscapeRequest::unwindowed(&model, &ref_res, Some(&p3d_c1), None, false, true),
        )
        .expect("c1 landscape");
    assert!(!Arc::ptr_eq(&land_mono, &land_c1));
    assert_eq!(cache.cached_landscape_count(), 2);

    let land_c2 = cache
        .get_or_build_landscape::<pvault_storage::backend::LocalMmapStorage>(
            &PvvepLandscapeRequest::unwindowed(&model, &ref_res, Some(&p3d_c2), None, false, true),
        )
        .expect("c2 landscape");
    assert!(!Arc::ptr_eq(&land_c1, &land_c2));

    let any_diff = |a: &PvvepProteinLandscape, b: &PvvepProteinLandscape| {
        (0..ref_res.len()).any(|pos| {
            let sa = a.score_substitutions(&[(pos, Residue::W.as_u8())]);
            let sb = b.score_substitutions(&[(pos, Residue::W.as_u8())]);
            match (sa, sb) {
                (Some(va), Some(vb)) => va.delta_e_total.to_bits() != vb.delta_e_total.to_bits(),
                _ => false,
            }
        })
    };
    assert!(
        any_diff(&land_mono, &land_c1),
        "contacting inline partner must measurably change PVVEP landscape vs. monomer"
    );
    assert!(
        any_diff(&land_c1, &land_c2),
        "shifted partner geometry must produce distinct PVVEP landscape (no cache collision)"
    );
}

#[test]
fn lane_b_p1_23_construct_fitness_highlights_use_expressed_coordinates_for_sp_and_fusions() {
    use pvault_core::epistasis::{VepTopCompensatoryPairDto, VepTopStabilizingPickDto};

    // 1. Cleaved signal peptide (`1..27`) followed by 20-aa mature core (`28..47`):
    //    `top_stabilizing` and `top_compensatory_pairs` must emit expressed 1-based positions
    //    (28..=47) whose WT amino acids match `expressed[pos1 - 1]` verbatim.
    let sp_27 = "MGLSAAAPLWGPPGLLLAIALHPALSV"; // len = 27
    let mature_20 = "DEFGHIKLMNPQRSTVWYAC"; // len = 20
    let expressed_str = format!("{sp_27}{mature_20}");
    let expressed: Vec<Residue> = expressed_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let mut land = synthetic_v5_landscape(mature_20, true, true);
    // Add a strong stabilizing coupling edge between mature pos0 = 2 ('F' -> expressed 30) and
    // mature pos0 = 5 ('I' -> expressed 33) on the evo tower so top_compensatory_pairs populates.
    if let Some(evo) = land.fused.evo.as_mut() {
        let l = mature_20.len();
        evo.k_neighbors = 1;
        evo.graph.k_neighbors = 1;
        evo.graph.nbr_idx = vec![0; l];
        evo.graph.edge_mask = vec![false; l];
        evo.graph.has_3d_edge = vec![false; l];
        evo.graph.rev_edge_slot = vec![0; l];
        evo.graph.apc_mi_val = vec![0.0; l];
        evo.j_ij = vec![0.0_f32; l * 400];
        evo.graph.nbr_idx[2] = 5;
        evo.graph.edge_mask[2] = true;
        evo.graph.rev_edge_slot[2] = 0;
        evo.graph.nbr_idx[5] = 2;
        evo.graph.edge_mask[5] = true;
        evo.graph.rev_edge_slot[5] = 0;
        let a_w = usize::from(Residue::W.as_u8());
        let a_y = usize::from(Residue::Y.as_u8());
        evo.h_i[2][a_w] = 3.5;
        evo.h_i[5][a_y] = 2.8;
        evo.j_ij[2 * 400 + a_w * 20 + a_y] = 2.5;
        evo.j_ij[5 * 400 + a_y * 20 + a_w] = 2.5;
    }

    let res = score_single_construct_on_landscape(
        &land,
        &expressed[27..],
        27,
        Some("SP_REF".to_owned()),
        &[],
        pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic,
        None,
    )
    .expect("scored");
    assert!(
        !res.summary.top_stabilizing.is_empty(),
        "expected stabilizing picks in expressed coordinates"
    );
    for pick in &res.summary.top_stabilizing {
        let bytes = pick.mutation.as_bytes();
        let wt = bytes[0] as char;
        let pos1: usize = pick.mutation[1..bytes.len() - 1].parse().expect("pos1");
        assert!(
            pos1 >= 28 && pos1 <= expressed.len(),
            "pick {} leaked mature coordinate below SP cleavage offset 27",
            pick.mutation
        );
        assert_eq!(
            expressed[pos1 - 1].to_char(),
            wt,
            "pick {} WT letter must match expressed_seq[{}]",
            pick.mutation,
            pos1 - 1
        );
    }
    assert!(
        !res.summary.top_compensatory_pairs.is_empty(),
        "expected compensatory pairs in expressed coordinates"
    );
    for pair in &res.summary.top_compensatory_pairs {
        for part in pair.pair.split(':') {
            let bytes = part.as_bytes();
            let wt = bytes[0] as char;
            let pos1: usize = part[1..bytes.len() - 1].parse().expect("pos1");
            assert!(
                pos1 >= 28 && pos1 <= expressed.len(),
                "pair {} leaked mature coordinate",
                pair.pair
            );
            assert_eq!(expressed[pos1 - 1].to_char(), wt);
        }
    }

    // 2. Bifurcated N-terminal fusion (`offset0 = 100`, e.g. SUMO/MBP-TEV-Cargo) rebasing via
    //    `frames::rebase_compact_fitness_highlights`.
    let mut stab = vec![
        VepTopStabilizingPickDto {
            mutation: "F30W".to_owned(),
            delta_e_bits: 2.1,
        },
        VepTopStabilizingPickDto {
            mutation: "A999G".to_owned(), // overflows expressed_len -> dropped
            delta_e_bits: 1.0,
        },
    ];
    let mut pairs = vec![VepTopCompensatoryPairDto {
        pair: "F30W:I33Y".to_owned(),
        epistatic_delta_e_bits: 1.2,
        total_delta_e_bits: 3.3,
    }];
    crate::chain_eval::frames::rebase_compact_fitness_highlights(&mut stab, &mut pairs, 100, 200);
    assert_eq!(stab.len(), 1);
    assert_eq!(stab[0].mutation, "F130W");
    assert_eq!(pairs.len(), 1);
    assert_eq!(pairs[0].pair, "F130W:I133Y");
}

fn configure_uniform_wt_margins(
    land: &mut PvvepProteinLandscape,
    s3d_wt_logit: f32,
    evo_wt_logit: f32,
) {
    let l = land.ref_residues.len();
    land.fused.alpha_3d.fill(0.5);
    land.fused.beta_evo.fill(0.5);
    land.fused.c_3d.fill(0.5);
    land.fused.m_evo.fill(0.5);
    for i in 0..l {
        let wi = usize::from(land.wt_aa[i]);
        if let Some(s3d) = land.fused.struct3d.as_mut() {
            s3d.h_i[i] = [0.0; 20];
            s3d.h_i[i][wi] = s3d_wt_logit;
            s3d.indel_hmm_logits[i] = [0.0, -2.2, -0.6, -1.6];
        }
        if let Some(evo) = land.fused.evo.as_mut() {
            evo.h_i[i] = [0.0; 20];
            evo.h_i[i][wi] = evo_wt_logit;
            evo.indel_hmm_logits[i] = [0.0, -2.2, -0.6, -1.6];
        }
        if let Some(cond) = land.fused.struct3d_cond_w.as_mut() {
            let w = f64::from(land.fused.alpha_3d[i]);
            cond[i] = [0.0; 20];
            cond[i][wi] = w * f64::from(s3d_wt_logit);
        }
        if let Some(cond) = land.fused.evo_cond_w.as_mut() {
            let w = f64::from(land.fused.beta_evo[i]);
            cond[i] = [0.0; 20];
            cond[i][wi] = w * f64::from(evo_wt_logit);
        }
        for a in 0..20 {
            let s_diff = if a == wi {
                0.0
            } else {
                -f64::from(s3d_wt_logit)
            };
            let e_diff = if a == wi {
                0.0
            } else {
                -f64::from(evo_wt_logit)
            };
            land.fused.fused_single_de_nats[i][a] = f64::from(land.fused.alpha_3d[i]) * s_diff
                + f64::from(land.fused.beta_evo[i]) * e_diff;
        }
    }
}

fn make_diverse_protein_ascii(len: usize, seed: u64) -> String {
    const AA: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";
    let mut s = String::with_capacity(len);
    let mut x = seed;
    for i in 0..len {
        if i == 0 {
            s.push('M');
            continue;
        }
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let idx = usize::try_from((x >> 33) % 20).unwrap_or(0);
        s.push(AA[idx] as char);
    }
    s
}

fn set_site_wt_logits(
    land: &mut PvvepProteinLandscape,
    idx: usize,
    s3d_wt_logit: f32,
    evo_wt_logit: f32,
) {
    let wi = usize::from(land.wt_aa[idx]);
    if let Some(s3d) = land.fused.struct3d.as_mut() {
        s3d.h_i[idx][wi] = s3d_wt_logit;
    }
    if let Some(evo) = land.fused.evo.as_mut() {
        evo.h_i[idx][wi] = evo_wt_logit;
    }
    if let Some(cond) = land.fused.struct3d_cond_w.as_mut() {
        cond[idx][wi] = f64::from(land.fused.alpha_3d[idx]) * f64::from(s3d_wt_logit);
    }
    if let Some(cond) = land.fused.evo_cond_w.as_mut() {
        cond[idx][wi] = f64::from(land.fused.beta_evo[idx]) * f64::from(evo_wt_logit);
    }
    for (a, slot) in land.fused.fused_single_de_nats[idx].iter_mut().enumerate() {
        let s_diff = if a == wi {
            0.0
        } else {
            -f64::from(s3d_wt_logit)
        };
        let e_diff = if a == wi {
            0.0
        } else {
            -f64::from(evo_wt_logit)
        };
        *slot = f64::from(land.fused.alpha_3d[idx]) * s_diff
            + f64::from(land.fused.beta_evo[idx]) * e_diff;
    }
}

#[test]
fn rm187_gfp_p42212_overhang_pdb_and_afdb_ranks_above_chromophore_core() {
    use pvault_core::epistasis::materialize_mutation_specs_with_edits;

    let mut parent = make_238aa_gfp_like_seq();
    parent.replace_range(65..67, "YG");
    let parent_res = residues_from_ascii(&parent);
    let mut land = synthetic_v5_landscape(&parent, true, true);
    configure_uniform_wt_margins(&mut land, 2.0, 2.0);
    for &idx in &[65usize, 66usize] {
        set_site_wt_logits(&mut land, idx, 6.5, 6.5);
    }
    for i in 230..238 {
        set_site_wt_logits(&mut land, i, 0.6, 0.8);
        land.ref_to_atom[i] = None;
        land.struct3d_col_covered[i] = false;
    }

    let mut hoisted = make_test_hoisted_table(&parent_res, 66);
    hoisted.ultraconserved_flags[234] = true;
    let specs = vec![
        "DEL238=del238".to_owned(),
        "DEL231_238=del231-238".to_owned(),
        "G67A=G67A".to_owned(),
        "Y66A=Y66A".to_owned(),
    ];
    let mat = materialize_mutation_specs_with_edits(&specs, &parent_res).expect("mat");
    let query = ConstructAuditQuery::new(&parent);

    // Test both experimental PDB (unmodeled 231..238) and AFDB low-pLDDT < 70 tail variants.
    let mut structured_3d = vec![true; parent_res.len()];
    for slot in &mut structured_3d[230..238] {
        *slot = false;
    }
    let afdb_low_plddt: Vec<bool> = (0..parent_res.len()).map(|i| i >= 230).collect();
    for (mode, low_plddt_mask) in [
        ("exp_pdb", vec![false; parent_res.len()]),
        ("afdb_low_plddt", afdb_low_plddt),
    ] {
        let layer2_ctx = AuditIndelLayer2Context::build(&OverhangMaskBuildInput {
            cargo_len: parent_res.len(),
            cargo_offset0: 0,
            structured_3d_mask: &structured_3d,
            afdb_low_plddt_mask: &low_plddt_mask,
            pfam_spans_expressed: &[ConstructSpan1::from_raw_1based(5, 229).expect("pfam")],
            tm_spans_expressed: &[],
            has_beta_omp: false,
            idr_spans_expressed: &[],
            predicted_leader: None,
        });
        assert!(
            layer2_ctx.confirmed_terminal_overhang[230..238]
                .iter()
                .all(|&b| b),
            "{mode}: GFP 231..238 must be confirmed_terminal_overhang"
        );
        let (_meta, entries) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
            landscape: &land,
            query: &query,
            seqs: &mat.records,
            expressed_parent_residues: Some(&parent_res),
            site_track: None,
            invalid_entry_indices: &[],
            explicit_edits: Some(&mat.alignments),
            is_explicit_parent_anchor: true,
            hoisted_for_ultraconserved: Some(&hoisted),
            layer2_ctx: Some(&layer2_ctx),
        })
        .expect("eval")
        .expect("ParentAnchored");

        let s_del238 = find_entry(&entries, "DEL238").composite_score.expect("238");
        let s_del_tail = find_entry(&entries, "DEL231_238")
            .composite_score
            .expect("231-238");
        let s_g67a = find_entry(&entries, "G67A").composite_score.expect("G67A");
        let s_y66a = find_entry(&entries, "Y66A").composite_score.expect("Y66A");
        assert!(
            s_del238 > s_g67a && s_del238 > s_y66a && s_del_tail > s_g67a && s_del_tail > s_y66a,
            "{mode}: inert GFP tail trims (del238={s_del238}, del231-238={s_del_tail}) must rank cleanly above lethal chromophore core (G67A={s_g67a}, Y66A={s_y66a})"
        );
        assert!(s_del_tail <= s_del238 + 1e-5 && s_del238 <= 0.0);
        assert_eq!(
            find_entry(&entries, "DEL231_238").ultraconserved_violations,
            0
        );
    }
}

#[test]
fn rm187_cftr_p13569_internal_core_deletion_unattenuated() {
    use pvault_core::epistasis::materialize_mutation_specs_with_edits;

    let mut parent = make_diverse_protein_ascii(160, 0xCF78_1356);
    parent.replace_range(79..80, "F");
    let parent_res = residues_from_ascii(&parent);
    let mut land = synthetic_v5_landscape(&parent, true, true);
    configure_uniform_wt_margins(&mut land, 3.0, 3.0);

    let layer2_ctx = AuditIndelLayer2Context::build(&OverhangMaskBuildInput {
        cargo_len: parent_res.len(),
        cargo_offset0: 0,
        structured_3d_mask: &vec![true; parent_res.len()],
        afdb_low_plddt_mask: &vec![false; parent_res.len()],
        pfam_spans_expressed: &[ConstructSpan1::from_raw_1based(10, 150).expect("pfam")],
        tm_spans_expressed: &[],
        has_beta_omp: false,
        idr_spans_expressed: &[],
        predicted_leader: None,
    });
    let specs = vec!["DEL_F508_LIKE=del80".to_owned()];
    let mat = materialize_mutation_specs_with_edits(&specs, &parent_res).expect("mat");
    let query = ConstructAuditQuery::new(&parent);

    let (_m0, entries_none) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land,
        query: &query,
        seqs: &mat.records,
        expressed_parent_residues: Some(&parent_res),
        site_track: None,
        invalid_entry_indices: &[],
        explicit_edits: Some(&mat.alignments),
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: None,
        layer2_ctx: None,
    })
    .expect("eval none")
    .expect("ParentAnchored");
    let (_m1, entries_l2) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land,
        query: &query,
        seqs: &mat.records,
        expressed_parent_residues: Some(&parent_res),
        site_track: None,
        invalid_entry_indices: &[],
        explicit_edits: Some(&mat.alignments),
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: None,
        layer2_ctx: Some(&layer2_ctx),
    })
    .expect("eval l2")
    .expect("ParentAnchored");

    let s0 = entries_none[0].composite_score.expect("s0");
    let s1 = entries_l2[0].composite_score.expect("s1");
    assert_eq!(
        s0.to_bits(),
        s1.to_bits(),
        "internal CFTR core del must be 0 ULP unattenuated"
    );
    assert!(
        s1 < -1.5
            && entries_l2[0]
                .effect_class
                .is_some_and(MutationalEffectClass::is_deleterious),
        "internal CFTR core del must remain strongly deleterious, got {s1}"
    );
}

#[test]
fn rm187_tp53_p04637_tad1_del1_30_retains_strong_warning_with_and_without_pfam() {
    use pvault_core::epistasis::materialize_mutation_specs_with_edits;

    let parent = make_diverse_protein_ascii(180, 0x0007_0531);
    let parent_res = residues_from_ascii(&parent);
    let mut land = synthetic_v5_landscape(&parent, true, true);
    configure_uniform_wt_margins(&mut land, 0.4, 0.8);
    // Conserved TAD1 F19/W23/L26-like hydrophobic transactivation motif inside 1..30.
    for &idx in &[18usize, 22, 25] {
        let wi = usize::from(land.wt_aa[idx]);
        if let Some(evo) = land.fused.evo.as_mut() {
            evo.h_i[idx][wi] = 4.5;
        }
        if let Some(cond) = land.fused.evo_cond_w.as_mut() {
            cond[idx][wi] = f64::from(land.fused.beta_evo[idx]) * 4.5;
        }
    }
    let mut structured_3d = vec![true; parent_res.len()];
    let mut afdb_low = vec![false; parent_res.len()];
    for i in 0..30 {
        structured_3d[i] = false;
        afdb_low[i] = true;
        land.ref_to_atom[i] = None;
        land.struct3d_col_covered[i] = false;
    }

    let specs = vec!["TAD1_DEL=del1-30".to_owned()];
    let mat = materialize_mutation_specs_with_edits(&specs, &parent_res).expect("mat");
    let query = ConstructAuditQuery::new(&parent);

    let pf08563 = [ConstructSpan1::from_raw_1based(6, 29).expect("pf08563")];
    for (label, pfam_spans) in [("with_PF08563", &pf08563[..]), ("without_Pfam", &[][..])] {
        let layer2_ctx = AuditIndelLayer2Context::build(&OverhangMaskBuildInput {
            cargo_len: parent_res.len(),
            cargo_offset0: 0,
            structured_3d_mask: &structured_3d,
            afdb_low_plddt_mask: &afdb_low,
            pfam_spans_expressed: pfam_spans,
            tm_spans_expressed: &[],
            has_beta_omp: false,
            idr_spans_expressed: &[],
            predicted_leader: None,
        });
        let (_meta, entries) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
            landscape: &land,
            query: &query,
            seqs: &mat.records,
            expressed_parent_residues: Some(&parent_res),
            site_track: None,
            invalid_entry_indices: &[],
            explicit_edits: Some(&mat.alignments),
            is_explicit_parent_anchor: true,
            hoisted_for_ultraconserved: None,
            layer2_ctx: Some(&layer2_ctx),
        })
        .expect("eval")
        .expect("ParentAnchored");
        let score = entries[0].composite_score.expect("score");
        assert!(
            score < -1.0,
            "TP53 TAD1 del1-30 ({label}) must retain strong warning (< -1.0 bits), got {score}"
        );
    }
}

fn build_lysozyme_sp_fixture() -> (
    String,
    Vec<Residue>,
    PvvepProteinLandscape,
    pvault_core::epistasis::PerResidue3dSiteTrack,
    HoistedClusterEpistasisTable,
    AuditIndelLayer2Context,
) {
    use pvault_core::epistasis::{PerResidue3dSiteTrack, Residue3dSiteEntry, Site1dFlags};
    let parent = make_diverse_protein_ascii(148, 0x1750_2780);
    let parent_res = residues_from_ascii(&parent);
    let mut land = synthetic_v5_landscape(&parent, true, true);
    configure_uniform_wt_margins(&mut land, 2.5, 2.5);
    let mut structured_3d = vec![true; parent_res.len()];
    let mut entries_track = vec![Residue3dSiteEntry::default(); parent_res.len()];
    for i in 0..18 {
        structured_3d[i] = false;
        land.ref_to_atom[i] = None;
        land.struct3d_col_covered[i] = false;
        entries_track[i].flags = Site1dFlags::SP;
    }
    let track = PerResidue3dSiteTrack {
        entries: entries_track,
    };
    let mut hoisted = make_test_hoisted_table(&parent_res, 50);
    hoisted.ultraconserved_flags[5] = true;
    let leader = AuditPredictedLeaderSpan {
        kind: AuditPredictedLeaderKind::SecSpi,
        end_1based: ConstructPos1::new(18).expect("18"),
    };
    let layer2_ctx = AuditIndelLayer2Context::build(&OverhangMaskBuildInput {
        cargo_len: parent_res.len(),
        cargo_offset0: 0,
        structured_3d_mask: &structured_3d,
        afdb_low_plddt_mask: &vec![false; parent_res.len()],
        pfam_spans_expressed: &[ConstructSpan1::from_raw_1based(19, 148).expect("pf00062")],
        tm_spans_expressed: &[],
        has_beta_omp: false,
        idr_spans_expressed: &[],
        predicted_leader: Some(leader),
    });
    (parent, parent_res, land, track, hoisted, layer2_ctx)
}

#[test]
fn rm187_lysozyme_p00698_cytosolic_sp_excision_vs_secreted_and_mature_penetration() {
    use pvault_core::biophysics::ConstructCompartmentIntent;
    use pvault_core::epistasis::materialize_mutation_specs_with_edits;

    let (parent, parent_res, land, track, hoisted, layer2_ctx) = build_lysozyme_sp_fixture();
    assert!(
        layer2_ctx.confirmed_terminal_overhang[0..18]
            .iter()
            .all(|&b| !b),
        "predicted SP must be excluded from confirmed_terminal_overhang"
    );

    let specs = vec![
        "DEL_SP=del1-18".to_owned(),
        "DEL_SP_M1=del2-18".to_owned(),
        "DEL_MATURE=del1-50".to_owned(),
    ];
    let mat = materialize_mutation_specs_with_edits(&specs, &parent_res).expect("mat");

    let eval_with_intent = |intent| {
        let mut q = ConstructAuditQuery::new(&parent);
        q.intent = intent;
        evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
            landscape: &land,
            query: &q,
            seqs: &mat.records,
            expressed_parent_residues: Some(&parent_res),
            site_track: Some(&track),
            invalid_entry_indices: &[],
            explicit_edits: Some(&mat.alignments),
            is_explicit_parent_anchor: true,
            hoisted_for_ultraconserved: Some(&hoisted),
            layer2_ctx: Some(&layer2_ctx),
        })
        .expect("eval")
        .expect("ParentAnchored")
    };
    let (meta_cyto, entries_cyto) = eval_with_intent(ConstructCompartmentIntent::Cytosolic);
    for lbl in ["DEL_SP", "DEL_SP_M1"] {
        let e = find_entry(&entries_cyto, lbl);
        assert_eq!(e.composite_score, Some(0.0));
        assert_eq!(e.effect_class, Some(MutationalEffectClass::NearlyNeutral));
        assert_eq!((e.struct3d_status, e.ultraconserved_violations), (None, 0));
        assert!(e.unmodeled_3d_sites.is_empty());
        assert!(e.site.as_deref().is_some_and(|s| s.contains("SP") && s.contains("cytosolic_leader_excision_exempt")));
        assert!(
            e.primary_edit
                .as_deref()
                .is_some_and(|p| p.contains("leader_excised, +0.00"))
        );
    }
    assert!(
        meta_cyto
            .epistemic_note
            .as_deref()
            .is_some_and(|n| n.contains("Sec/SPI signal peptide") && n.contains("cytosolic"))
    );

    let (meta_sec, entries_sec) = eval_with_intent(ConstructCompartmentIntent::Secreted);
    for lbl in ["DEL_SP", "DEL_SP_M1"] {
        let e = find_entry(&entries_sec, lbl);
        assert!(e.composite_score.expect("sec") < -5.0);
        assert!(
            !e.site
                .as_deref()
                .unwrap_or("")
                .contains("cytosolic_leader_excision_exempt")
        );
    }
    assert!(
        !meta_sec
            .epistemic_note
            .as_deref()
            .unwrap_or("")
            .contains("exempt from trafficking-loss")
    );
    let cyto_del50 = find_entry(&entries_cyto, "DEL_MATURE")
        .composite_score
        .expect("c50");
    let sec_del50 = find_entry(&entries_sec, "DEL_MATURE")
        .composite_score
        .expect("s50");
    assert!(cyto_del50 < -5.0 && cyto_del50 > sec_del50);
}

#[test]
fn rm187_sod2_tfr1_and_erfad_batch_and_single_construct_parity() {
    use pvault_core::biophysics::ConstructCompartmentIntent;
    use pvault_core::epistasis::materialize_mutation_specs_with_edits;

    // 1. SOD2 (P04179): mTP 1..24 exempt under Cytosolic, penalized under Secreted.
    let sod2 = make_diverse_protein_ascii(160, 0x50D2_0417);
    let sod2_res = residues_from_ascii(&sod2);
    let mut land_sod2 = synthetic_v5_landscape(&sod2, true, true);
    configure_uniform_wt_margins(&mut land_sod2, 2.2, 2.4);
    let sod2_ctx = AuditIndelLayer2Context::build(&OverhangMaskBuildInput {
        cargo_len: sod2_res.len(),
        cargo_offset0: 0,
        structured_3d_mask: &vec![true; sod2_res.len()],
        afdb_low_plddt_mask: &vec![false; sod2_res.len()],
        pfam_spans_expressed: &[ConstructSpan1::from_raw_1based(25, 160).expect("pf")],
        tm_spans_expressed: &[],
        has_beta_omp: false,
        idr_spans_expressed: &[],
        predicted_leader: Some(AuditPredictedLeaderSpan {
            kind: AuditPredictedLeaderKind::Mtp,
            end_1based: ConstructPos1::new(24).expect("24"),
        }),
    });
    let sod2_mat =
        materialize_mutation_specs_with_edits(&["DEL_MTP=del1-24".to_owned()], &sod2_res)
            .expect("sod2 mat");
    let mut q_sod2 = ConstructAuditQuery::new(&sod2);
    q_sod2.intent = ConstructCompartmentIntent::Cytosolic;
    let (_, e_sod2_cyto) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land_sod2,
        query: &q_sod2,
        seqs: &sod2_mat.records,
        expressed_parent_residues: Some(&sod2_res),
        site_track: None,
        invalid_entry_indices: &[],
        explicit_edits: Some(&sod2_mat.alignments),
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: None,
        layer2_ctx: Some(&sod2_ctx),
    })
    .expect("sod2 cyto")
    .expect("ParentAnchored");
    assert_eq!(e_sod2_cyto[0].composite_score, Some(0.0));
    assert_eq!(
        e_sod2_cyto[0].effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
    assert!(
        e_sod2_cyto[0]
            .site
            .as_deref()
            .is_some_and(|s| s.contains("mTP") && s.contains("cytosolic_leader_excision_exempt"))
    );
    q_sod2.intent = ConstructCompartmentIntent::Secreted;
    let (_, e_sod2_sec) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land_sod2,
        query: &q_sod2,
        seqs: &sod2_mat.records,
        expressed_parent_residues: Some(&sod2_res),
        site_track: None,
        invalid_entry_indices: &[],
        explicit_edits: Some(&sod2_mat.alignments),
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: None,
        layer2_ctx: Some(&sod2_ctx),
    })
    .expect("sod2 sec")
    .expect("ParentAnchored");
    assert!(e_sod2_sec[0].composite_score.expect("sec") < -5.0);
}

#[test]
fn rm187_tfr1_p02786_partial_pdb_batch_unattenuated_and_ultraconserved() {
    use pvault_core::epistasis::materialize_mutation_specs_with_edits;

    let tfr1 = make_diverse_protein_ascii(260, 0x7F81_0278);
    let tfr1_res = residues_from_ascii(&tfr1);
    let mut land_tfr1 = synthetic_v5_landscape(&tfr1, true, true);
    configure_uniform_wt_margins(&mut land_tfr1, 2.0, 2.2);
    let mut tfr1_structured = vec![true; tfr1_res.len()];
    for i in 0..121 {
        tfr1_structured[i] = false;
        land_tfr1.ref_to_atom[i] = None;
        land_tfr1.struct3d_col_covered[i] = false;
    }
    let tfr1_ctx = AuditIndelLayer2Context::build(&OverhangMaskBuildInput {
        cargo_len: tfr1_res.len(),
        cargo_offset0: 0,
        structured_3d_mask: &tfr1_structured,
        afdb_low_plddt_mask: &vec![false; tfr1_res.len()],
        pfam_spans_expressed: &[ConstructSpan1::from_raw_1based(122, 260).expect("pf")],
        tm_spans_expressed: &[ConstructSpan1::from_raw_1based(68, 88).expect("tm")],
        has_beta_omp: false,
        idr_spans_expressed: &[],
        predicted_leader: None,
    });
    assert!(
        tfr1_ctx.confirmed_terminal_overhang[0..121]
            .iter()
            .all(|&b| !b),
        "TfR1 partial PDB 1..121 (TM 68..88 + >=30aa uncorroborated PDB gap) must NOT be overhang"
    );
    let mut tfr1_hoisted = make_test_hoisted_table(&tfr1_res, 75);
    tfr1_hoisted.ultraconserved_flags[75] = true;
    let tfr1_mat =
        materialize_mutation_specs_with_edits(&["DEL_TM_STALK=del1-121".to_owned()], &tfr1_res)
            .expect("tfr1 mat");
    let q_tfr1 = ConstructAuditQuery::new(&tfr1);
    let (_, e_tfr1_l2) = evaluate_pvvep_batch_leaderboard(&PvvepBatchEvalInput {
        landscape: &land_tfr1,
        query: &q_tfr1,
        seqs: &tfr1_mat.records,
        expressed_parent_residues: Some(&tfr1_res),
        site_track: None,
        invalid_entry_indices: &[],
        explicit_edits: Some(&tfr1_mat.alignments),
        is_explicit_parent_anchor: true,
        hoisted_for_ultraconserved: Some(&tfr1_hoisted),
        layer2_ctx: Some(&tfr1_ctx),
    })
    .expect("tfr1")
    .expect("ParentAnchored");
    assert!(e_tfr1_l2[0].composite_score.expect("tfr1 score") < -10.0);
    assert!(e_tfr1_l2[0].ultraconserved_violations >= 1);
}

#[test]
fn rm187_erfad_q8iwf2_del1_26_and_del2_26_single_construct_parity() {
    use pvault_core::biophysics::ConstructCompartmentIntent;

    let erfad = make_diverse_protein_ascii(180, 0xE8FA_D812);
    let erfad_res = residues_from_ascii(&erfad);
    let mut land_erfad = synthetic_v5_landscape(&erfad, true, true);
    configure_uniform_wt_margins(&mut land_erfad, 2.2, 2.5);
    let erfad_ctx = AuditIndelLayer2Context::build(&OverhangMaskBuildInput {
        cargo_len: erfad_res.len(),
        cargo_offset0: 0,
        structured_3d_mask: &vec![true; erfad_res.len()],
        afdb_low_plddt_mask: &vec![false; erfad_res.len()],
        pfam_spans_expressed: &[ConstructSpan1::from_raw_1based(30, 180).expect("pf")],
        tm_spans_expressed: &[],
        has_beta_omp: false,
        idr_spans_expressed: &[],
        predicted_leader: Some(AuditPredictedLeaderSpan {
            kind: AuditPredictedLeaderKind::SecSpi,
            end_1based: ConstructPos1::new(26).expect("26"),
        }),
    });
    let erfad_del1_26 = erfad_res[26..].to_vec();
    let mut erfad_del2_26 = Vec::with_capacity(erfad_res.len() - 25);
    erfad_del2_26.push(Residue::M);
    erfad_del2_26.extend_from_slice(&erfad_res[26..]);

    for (label, var_seq) in [("del1-26", &erfad_del1_26), ("del2-26", &erfad_del2_26)] {
        let single_cyto = score_single_construct_on_landscape(
            &land_erfad,
            var_seq,
            0,
            Some("Q8IWF2".to_owned()),
            &[],
            ConstructCompartmentIntent::Cytosolic,
            Some(&erfad_ctx),
        )
        .expect("single cyto");
        assert_eq!(
            single_cyto.summary.delta_e_total, 0.0,
            "ERFAD {label} single cyto"
        );
        assert_eq!(
            single_cyto.summary.effect_class,
            Some(MutationalEffectClass::NearlyNeutral)
        );
        let single_sec = score_single_construct_on_landscape(
            &land_erfad,
            var_seq,
            0,
            Some("Q8IWF2".to_owned()),
            &[],
            ConstructCompartmentIntent::Secreted,
            Some(&erfad_ctx),
        )
        .expect("single sec");
        assert!(
            single_sec.summary.delta_e_total < -5.0,
            "ERFAD {label} single secreted must retain full penalty, got {}",
            single_sec.summary.delta_e_total
        );
    }
}

#[test]
fn rca1_terminal_indel_edit_count_and_identity_conservation_law() {
    use pvault_core::biophysics::ConstructCompartmentIntent;

    let mut rng = 0x1357_2468_u32;
    let wt_res: Vec<Residue> = (0usize..120)
        .map(|_| {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            Residue::from_u8(u8::try_from((rng >> 16) % 20).expect("aa")).expect("aa")
        })
        .collect();
    let wt_str: String = wt_res.iter().map(|r| r.to_char()).collect();
    let land = synthetic_v5_landscape(&wt_str, true, true);
    let score = |q: &[Residue], intent: ConstructCompartmentIntent| {
        score_single_construct_on_landscape(
            &land,
            q,
            0,
            Some("WT_REF".to_owned()),
            &[],
            intent,
            None,
        )
        .expect("scored")
    };

    // 1. Pure 23-aa N-terminal deletion -> mutated_positions == 23, pct_id = 97/120 = 80.8%.
    let res_n23 = score(&wt_res[23..], ConstructCompartmentIntent::Secreted);
    assert_eq!(res_n23.summary.mutated_positions, 23);
    assert!((res_n23.summary.reference_pct_id - 80.8).abs() < 0.05);

    // 2. Pure 20-aa C-terminal deletion -> mutated_positions == 20, pct_id = 100/120 = 83.3%.
    let res_c20 = score(&wt_res[..100], ConstructCompartmentIntent::Cytosolic);
    assert_eq!(res_c20.summary.mutated_positions, 20);
    assert!((res_c20.summary.reference_pct_id - 83.3).abs() < 0.05);

    // 3. 23-aa N-terminal deletion + 1 interior substitution -> mutated_positions == 24, pct_id = 80.0%.
    let mut del_n23_sub = wt_res[23..].to_vec();
    del_n23_sub[30] = if del_n23_sub[30] == Residue::A {
        Residue::W
    } else {
        Residue::A
    };
    let res_mixed = score(&del_n23_sub, ConstructCompartmentIntent::Secreted);
    assert_eq!(res_mixed.summary.mutated_positions, 24);
    assert!((res_mixed.summary.reference_pct_id - 80.0).abs() < 0.05);

    // 4. Pure 3-aa internal deletion -> mutated_positions == 3, pct_id = 97.5%.
    let mut del_int3 = wt_res[..50].to_vec();
    del_int3.extend_from_slice(&wt_res[53..]);
    let res_int3 = score(&del_int3, ConstructCompartmentIntent::Cytosolic);
    assert_eq!(res_int3.summary.mutated_positions, 3);
    assert!((res_int3.summary.reference_pct_id - 97.5).abs() < 0.05);

    // 5. Pure 5-aa C-terminal insertion -> mutated_positions == 5, pct_id = 96.0%.
    let mut ins_c5 = wt_res.clone();
    ins_c5.extend_from_slice(&residues_from_ascii("GSGSG"));
    let res_ins5 = score(&ins_c5, ConstructCompartmentIntent::Cytosolic);
    assert_eq!(res_ins5.summary.mutated_positions, 5);
    assert!((res_ins5.summary.reference_pct_id - 96.0).abs() < 0.05);

    // 6. Exact WT -> mutated_positions == 0, reference_pct_id == 100.0, delta_e == 0.0.
    let res_wt = score(&wt_res, ConstructCompartmentIntent::Secreted);
    assert_eq!(res_wt.summary.mutated_positions, 0);
    assert_eq!(res_wt.summary.reference_pct_id, 100.0);
    assert_eq!(res_wt.summary.delta_e_total, 0.0);
    assert_eq!(
        res_wt.summary.effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
}

#[test]
fn rca2_glocal_vep_pre_bounds_crop_invariance_and_cytosolic_secreted_parity() {
    use crate::chain_eval::AlignedExplicitParentSlice;
    use crate::chain_eval::outcomes::ExpressedLeaderContext;
    use pvault_core::biophysics::ConstructCompartmentIntent;

    let mut rng = 0x2468_ace0_u32;
    let parent_res: Vec<Residue> = (0usize..260)
        .map(|_| {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            Residue::from_u8(u8::try_from((rng >> 16) % 20).expect("aa")).expect("aa")
        })
        .collect();
    let sp_leader = Some(AuditPredictedLeaderSpan {
        kind: AuditPredictedLeaderKind::SecSpi,
        end_1based: ConstructPos1::new(23).expect("23"),
    });

    // 1. CA2[:90]-style 170-aa C-terminal truncation -> severe non-leader crop (omitted_c_aa == 170).
    let aln_c170 = AlignedExplicitParentSlice::for_test(0, 89, 0, 89);
    let pre_c170 = resolve_glocal_vep_pre_bounds(&ExplicitParentSliceBoundsInput {
        mature_len: 90,
        parent_residues: &parent_res,
        aln: &aln_c170,
        intent: ConstructCompartmentIntent::Cytosolic,
        parent_leader: None,
        expressed_leader: ExpressedLeaderContext::default(),
    });
    assert_eq!(pre_c170.glocal_crop.omitted_n_aa, 0);
    assert_eq!(pre_c170.glocal_crop.omitted_c_aa, 170);
    assert!(pre_c170.glocal_crop.has_severe_non_leader_crop());

    // 2. CA2[:240]-style 20-aa short C-terminal deletion -> retained (omitted_c_aa == 0).
    let aln_c20 = AlignedExplicitParentSlice::for_test(0, 239, 0, 239);
    let pre_c20 = resolve_glocal_vep_pre_bounds(&ExplicitParentSliceBoundsInput {
        mature_len: 240,
        parent_residues: &parent_res,
        aln: &aln_c20,
        intent: ConstructCompartmentIntent::Cytosolic,
        parent_leader: None,
        expressed_leader: ExpressedLeaderContext::default(),
    });
    assert_eq!(pre_c20.p_hi_pre, 259);
    assert!(!pre_c20.glocal_crop.has_severe_non_leader_crop());

    // 3. Monotonic post-leader truncation at p_lo = 80 (in [le+30, 100]) under BOTH Secreted & Cytosolic:
    //    must glocal-crop with omitted_n_aa == 57 and retain_secreted_leader == false (no 100->101 cliff).
    let aln_p80 = AlignedExplicitParentSlice::for_test(0, 179, 80, 259);
    for intent in [
        ConstructCompartmentIntent::Secreted,
        ConstructCompartmentIntent::Membrane,
        ConstructCompartmentIntent::Cytosolic,
    ] {
        let pre_p80 = resolve_glocal_vep_pre_bounds(&ExplicitParentSliceBoundsInput {
            mature_len: 180,
            parent_residues: &parent_res,
            aln: &aln_p80,
            intent,
            parent_leader: sp_leader,
            expressed_leader: ExpressedLeaderContext::default(),
        });
        assert_eq!(pre_p80.p_lo_pre, 80, "intent {intent:?}");
        assert!(!pre_p80.retain_secreted_leader, "intent {intent:?}");
        assert_eq!(pre_p80.glocal_crop.omitted_n_aa, 57, "intent {intent:?}");
        assert!(pre_p80.glocal_crop.has_severe_non_leader_crop());
    }
}
