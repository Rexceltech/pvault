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
