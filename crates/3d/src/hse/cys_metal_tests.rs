//! Unit tests for 3D Cysteine `SG` disulfide pairing, Harding (2004/2006) tetrahedral metal
//! coordination, MSA `{Cys, His}` conservation gating, and holo-His non-double-dipping.

use super::*;
use crate::hse::cys_metal_solver::{
    DonorShell, accepts_single_donor_geometry, resolve_donor_sphere,
};
use crate::hse::{MsaMetalLigandConservation, compute_spatial_conservation_hse_sap_with_input};
use crate::nerf::{QuantizedAngle, cross, dihedral_angle, normalize};
use crate::sidechain::{DEFAULT_UNMODELED_CHI_Q, reconstruct_cys_sg, reconstruct_his_nd1_ne2};

fn scaffold_atoms(n: usize) -> Vec<BackboneResidueAtoms> {
    (0..n)
        .map(|k| {
            #[expect(clippy::cast_precision_loss, reason = "test chain length n <= 64")]
            let x = (k as f32) * 20.0 + 100.0;
            BackboneResidueAtoms {
                n: [x - 1.2, -0.8, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.2, -0.8, 0.0],
                o: [x + 1.2, -2.0, 0.0],
                cb: [x, 1.521, 0.0],
            }
        })
        .collect()
}

/// Constructs an exact Engh & Huber Cys backbone (`||CB - SG|| = 1.808 Å`, `angle(CA, CB, SG) = 114.1 deg`,
/// `angle(CB, SG, metal) = 107.0 deg`) whose reconstructed `SG` lands bit-exact on `metal + r_sg * unit_from_metal`.
fn build_cys_with_target_sg(
    metal: [f32; 3],
    unit_from_metal: [f32; 3],
    r_sg: f32,
) -> (BackboneResidueAtoms, f32) {
    let u = normalize(unit_from_metal);
    let ref_v = if u[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let t1 = normalize(cross(u, ref_v));
    let t2 = cross(u, t1);
    let sg_target = [
        metal[0] + r_sg * u[0],
        metal[1] + r_sg * u[1],
        metal[2] + r_sg * u[2],
    ];
    // Place CB at exact 1.808 Å from SG with angle(CB, SG, metal) = 107 deg:
    // vector SG->M is -u; unit SG->CB = -cos(107 deg)*(-u) + sin(107 deg)*t1 = +0.2924*u + 0.9563*t1
    let theta_m = 107.0_f32.to_radians();
    let d_sg_cb = [
        -theta_m.cos() * u[0] + theta_m.sin() * t1[0],
        -theta_m.cos() * u[1] + theta_m.sin() * t1[1],
        -theta_m.cos() * u[2] + theta_m.sin() * t1[2],
    ];
    let cb = [
        sg_target[0] + 1.808 * d_sg_cb[0],
        sg_target[1] + 1.808 * d_sg_cb[1],
        sg_target[2] + 1.808 * d_sg_cb[2],
    ];
    // Place CA at exact 1.521 Å from CB with interior angle(CA, CB, SG) = 114.1 deg:
    // unit CB->SG = -d_sg_cb; perpendicular in (u, t1) plane = p_perp
    let cb_to_sg = [-d_sg_cb[0], -d_sg_cb[1], -d_sg_cb[2]];
    let p_perp = cross(t2, cb_to_sg);
    let alpha = 114.1_f32.to_radians();
    let cb_to_ca = [
        alpha.cos() * cb_to_sg[0] + alpha.sin() * p_perp[0],
        alpha.cos() * cb_to_sg[1] + alpha.sin() * p_perp[1],
        alpha.cos() * cb_to_sg[2] + alpha.sin() * p_perp[2],
    ];
    let ca = [
        cb[0] + 1.521 * cb_to_ca[0],
        cb[1] + 1.521 * cb_to_ca[1],
        cb[2] + 1.521 * cb_to_ca[2],
    ];
    // Place N and C non-collinearly off CA at Engh & Huber 1.458 Å / 1.525 Å
    let n = [
        ca[0] + 0.50 * cb_to_ca[0] + 1.37 * t2[0],
        ca[1] + 0.50 * cb_to_ca[1] + 1.37 * t2[1],
        ca[2] + 0.50 * cb_to_ca[2] + 1.37 * t2[2],
    ];
    let c = [
        ca[0] + 0.50 * cb_to_ca[0] - 1.44 * t2[0],
        ca[1] + 0.50 * cb_to_ca[1] - 1.44 * t2[1],
        ca[2] + 0.50 * cb_to_ca[2] - 1.44 * t2[2],
    ];
    let o = [
        c[0] + 1.23 * cb_to_ca[0],
        c[1] + 1.23 * cb_to_ca[1],
        c[2] + 1.23 * cb_to_ca[2],
    ];
    let bb = BackboneResidueAtoms { n, ca, c, o, cb };
    let exact_chi1 = dihedral_angle(n, ca, cb, sg_target);
    (bb, exact_chi1)
}

fn build_frame_with_chis(
    seq: &[Residue],
    atoms: &[BackboneResidueAtoms],
    chis: &[[f32; 4]],
) -> AnchoredTorsionFrame {
    AnchoredTorsionFrame::from_cartesian(seq, atoms, Some(chis)).expect("synthetic torsion frame")
}

fn build_tetrahedral_c4_zn_fixture() -> (
    Vec<Residue>,
    Vec<BackboneResidueAtoms>,
    AnchoredTorsionFrame,
    [usize; 4],
) {
    let mut seq = vec![Residue::A; 30];
    let cys_idxs = [2usize, 5, 18, 21];
    for &i in &cys_idxs {
        seq[i] = Residue::C;
    }
    let zn = [0.0f32, 0.0, 0.0];
    let tet_dirs = [
        [1.0f32, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    let mut atoms = scaffold_atoms(seq.len());
    let mut chis = vec![[0.0f32; 4]; seq.len()];
    for (slot, &idx) in cys_idxs.iter().enumerate() {
        let (bb, chi1) = build_cys_with_target_sg(zn, tet_dirs[slot], 2.35);
        atoms[idx] = bb;
        chis[idx][0] = chi1;
        let sg = reconstruct_cys_sg(&bb, chi1).expect("SG");
        assert!(
            (dist_sq(sg, zn).sqrt() - 2.35).abs() < 0.02,
            "Expected exact Zn-SG = 2.35 A, got {:.3}",
            dist_sq(sg, zn).sqrt()
        );
    }
    let frame = build_frame_with_chis(&seq, &atoms, &chis);
    (seq, atoms, frame, cys_idxs)
}

#[test]
fn test_sg_reduced_metal_cxxc_tetrahedral_site() {
    let (seq, atoms, frame, cys_idxs) = build_tetrahedral_c4_zn_fixture();
    // Reduced tetrahedral C4 Zn site: d(SG, SG) ~ 3.84 A -> 0 disulfides, 4 MetalCoordinated!
    let (spots, sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame),
        ..HseSapInput::new(&atoms)
    });
    assert!(sum.disulfide_pairs.is_empty());
    assert_eq!(sum.metal_coordinated_cysteines_count, 4);
    for &idx in &cys_idxs {
        assert_eq!(
            spots[idx].cys_redox_state,
            Some(CysRedoxState::MetalCoordinated)
        );
    }
}

#[test]
fn test_msa_metal_conservation_gate_and_holo_bypass() {
    let (seq, atoms, frame, cys_idxs) = build_tetrahedral_c4_zn_fixture();
    let mut high_freq = vec![f32::NAN; seq.len()];
    for &idx in &cys_idxs {
        high_freq[idx] = 0.90;
    }
    let (_, msa_ok) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame),
        msa_metal_ligand_conservation: Some(MsaMetalLigandConservation {
            neff: 40.0,
            cys_his_freq_per_atom: &high_freq,
        }),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(msa_ok.metal_coordinated_cysteines_count, 4);

    let mut low_freq = high_freq.clone();
    low_freq[21] = 0.30;
    let (_, msa_one_rej) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame),
        msa_metal_ligand_conservation: Some(MsaMetalLigandConservation {
            neff: 40.0,
            cys_his_freq_per_atom: &low_freq,
        }),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(msa_one_rej.metal_coordinated_cysteines_count, 3);
    assert!(
        !msa_one_rej
            .metal_coordinated_residues
            .iter()
            .any(|p| p.get() == 22)
    );

    low_freq[18] = 0.30;
    let (_, msa_rej) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame),
        msa_metal_ligand_conservation: Some(MsaMetalLigandConservation {
            neff: 40.0,
            cys_his_freq_per_atom: &low_freq,
        }),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(msa_rej.metal_coordinated_cysteines_count, 0);

    let (_, msa_shallow) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame),
        msa_metal_ligand_conservation: Some(MsaMetalLigandConservation {
            neff: 10.0,
            cys_his_freq_per_atom: &low_freq,
        }),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(msa_shallow.metal_coordinated_cysteines_count, 4);

    let mut holo_mask = vec![false; seq.len()];
    for &idx in &cys_idxs {
        holo_mask[idx] = true;
    }
    let (_, holo_override) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame),
        motif_metal_ligand_mask: Some(&holo_mask),
        motif_binuclear_ligand_mask: Some(&holo_mask),
        msa_metal_ligand_conservation: Some(MsaMetalLigandConservation {
            neff: 40.0,
            cys_his_freq_per_atom: &low_freq,
        }),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(holo_override.metal_coordinated_cysteines_count, 4);
}

#[test]
fn test_disulfide_first_blocks_egf_ladder_false_metal_and_planar_rejection() {
    // Two covalent disulfides (2-14 and 5-18) with exact SG-SG = 2.04 A stacked 3.8 A apart:
    // disulfide-first SG pairing must claim both bridges and emit 0 metal cysteines.
    let mut seq = vec![Residue::A; 24];
    for &i in &[2usize, 5, 14, 18] {
        seq[i] = Residue::C;
    }
    let mut atoms = scaffold_atoms(seq.len());
    let mut chis = vec![[0.0f32; 4]; seq.len()];
    let (bb2, chi2) = build_cys_with_target_sg([0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 1.02);
    let (bb14, chi14) = build_cys_with_target_sg([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.02);
    let (bb5, chi5) = build_cys_with_target_sg([0.0, 3.8, 0.0], [-1.0, 0.0, 0.0], 1.02);
    let (bb18, chi18) = build_cys_with_target_sg([0.0, 3.8, 0.0], [1.0, 0.0, 0.0], 1.02);
    atoms[2] = bb2;
    chis[2][0] = chi2;
    atoms[14] = bb14;
    chis[14][0] = chi14;
    atoms[5] = bb5;
    chis[5][0] = chi5;
    atoms[18] = bb18;
    chis[18][0] = chi18;
    let frame = build_frame_with_chis(&seq, &atoms, &chis);

    let (_, sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(sum.disulfide_pairs.len(), 2);
    assert_eq!(sum.metal_coordinated_cysteines_count, 0);
    assert!(sum.metal_coordinated_residues.is_empty());

    let sg_mask = detect_covalent_sg_disulfide_cys_mask(
        &HseSapInput {
            residues: Some(&seq),
            chi_frame: Some(&frame),
            ..HseSapInput::new(&atoms)
        },
        None,
    );
    assert!(sg_mask[2] && sg_mask[5] && sg_mask[14] && sg_mask[18]);

    // Collinear/planar 4-Cys square (angles 90 & 180 deg -> violates <= 140 deg tetrahedral bound!)
    let planar_dirs = [
        [1.0f32, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    for (slot, &idx) in [2usize, 5, 14, 18].iter().enumerate() {
        let (bb, chi1) = build_cys_with_target_sg([0.0, 0.0, 0.0], planar_dirs[slot], 2.35);
        atoms[idx] = bb;
        chis[idx][0] = chi1;
    }
    let planar_frame = build_frame_with_chis(&seq, &atoms, &chis);
    let (_, planar_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&planar_frame),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(
        planar_sum.metal_coordinated_cysteines_count, 0,
        "Square-planar/collinear 180-deg Cys arrangement must fail tetrahedral [80, 140] deg gate"
    );
}

#[test]
fn test_holo_his_cannot_double_dip_and_mutated_native_residues_falls_back() {
    let mut seq = vec![Residue::A; 26];
    seq[2] = Residue::C;
    seq[5] = Residue::C;
    seq[18] = Residue::H;
    seq[22] = Residue::H;
    let zn = [0.0f32, 0.0, 0.0];
    let tet_dirs = [
        [1.0f32, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    let mut atoms = scaffold_atoms(seq.len());
    let mut chis = vec![[0.0f32; 4]; seq.len()];
    for (slot, &idx) in [2usize, 5].iter().enumerate() {
        let (bb, chi1) = build_cys_with_target_sg(zn, tet_dirs[slot], 2.35);
        atoms[idx] = bb;
        chis[idx][0] = chi1;
    }
    for (slot, &idx) in [18usize, 22].iter().enumerate() {
        let u = normalize(tet_dirs[slot + 2]);
        let cb = [u[0] * 3.5, u[1] * 3.5, u[2] * 3.5];
        let ca = [u[0] * 5.0, u[1] * 5.0, u[2] * 5.0];
        atoms[idx] = BackboneResidueAtoms {
            n: [ca[0] - 1.2, ca[1] + 0.5, ca[2]],
            ca,
            c: [ca[0] + 1.2, ca[1] + 0.5, ca[2]],
            o: [ca[0] + 1.2, ca[1] + 1.7, ca[2]],
            cb,
        };
        chis[idx] = [-1.1, core::f32::consts::FRAC_PI_3, 0.0, 0.0];
    }
    let frame = build_frame_with_chis(&seq, &atoms, &chis);
    assert!(try_reconstruct_his_nd1_ne2_from_frame(&atoms[18], &frame, seq.len(), 18).is_none());

    let mut holo_his_only = vec![false; seq.len()];
    holo_his_only[18] = true;
    holo_his_only[22] = true;
    let (_, sum_no_dip) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame),
        motif_metal_ligand_mask: Some(&holo_his_only),
        motif_binuclear_ligand_mask: Some(&holo_his_only),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(
        sum_no_dip.metal_coordinated_cysteines_count, 0,
        "Step-1 holo-assigned His must not double-dip into Step-3 clique with unassigned Cys"
    );
    assert_eq!(
        sum_no_dip
            .metal_coordinated_residues
            .iter()
            .map(|p| p.get())
            .collect::<Vec<_>>(),
        vec![19, 23]
    );

    // Flipped-imidazole His (lone pair pointing away from metal) is rejected by heavy-donor mode
    let mut his_bb = atoms[18];
    his_bb.n = [atoms[18].ca[0], atoms[18].ca[1] + 1.45, atoms[18].ca[2]];
    if let Some(his_donors) = reconstruct_his_nd1_ne2(&his_bb, -1.1, -1.3) {
        let away_metal = [
            his_donors.nd1[0] - 2.05 * his_donors.nd1_lone_pair[0],
            his_donors.nd1[1] - 2.05 * his_donors.nd1_lone_pair[1],
            his_donors.nd1[2] - 2.05 * his_donors.nd1_lone_pair[2],
        ];
        let node = MetalLigandNode {
            seq_idx: 18,
            is_cys: false,
            ca: his_bb.ca,
            cb: his_bb.cb,
            unit_dir: [0.0, 0.0, 1.0],
            donors: LigandDonorAtoms::HisWithImidazole(his_donors),
        };
        let sphere = resolve_donor_sphere(&node, DonorShell::HisNd1);
        let dir = sub(away_metal, sphere.center());
        let inv = 1.0 / dot(dir, dir).sqrt();
        let u_dm = [dir[0] * inv, dir[1] * inv, dir[2] * inv];
        assert!(
            !accepts_single_donor_geometry(&node, sphere, 2.05, u_dm, away_metal),
            "His imidazole facing away from candidate metal must be rejected by lone-pair gate"
        );
    }

    let mut native = seq.clone();
    native[2] = Residue::A;
    let input_mut = HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame),
        native_residues: Some(&native),
        ..HseSapInput::new(&atoms)
    };
    assert!(resolve_cys_sg_at(&input_mut, Some(&frame), 2).is_none());
    assert_eq!(
        DEFAULT_UNMODELED_CHI_Q,
        QuantizedAngle::from_radians(core::f32::consts::FRAC_PI_3)
    );
}

#[test]
fn test_sg_disulfide_resolves_nan_or_collapsed_cb_without_nan_leak() {
    let mut seq = vec![Residue::A; 20];
    seq[2] = Residue::C;
    seq[10] = Residue::C;
    let mut atoms = scaffold_atoms(seq.len());
    let mut chis = vec![[0.0f32; 4]; seq.len()];
    // Build Cys 2 on a valid (N, CA, C) triad whose virtual CB matches `reconstruct_cys_sg`,
    // then place Cys 10 so d(SG2, SG10) = 2.05 A exactly.
    let bb_a_base = BackboneResidueAtoms {
        n: [-1.20, -0.80, 0.0],
        ca: [0.0, 0.0, 0.0],
        c: [1.20, -0.80, 0.0],
        o: [1.20, -2.00, 0.0],
        cb: [0.0, 0.0, 0.0],
    };
    let chi_a = -1.05f32;
    let sg_a = reconstruct_cys_sg(&bb_a_base, chi_a).expect("SG via virtual CB");
    let (bb_b, chi_b) = build_cys_with_target_sg(sg_a, [0.0, 0.0, 1.0], 2.05);
    for corrupt_cb in [[f32::NAN; 3], bb_a_base.ca] {
        atoms[2] = BackboneResidueAtoms {
            cb: corrupt_cb,
            ..bb_a_base
        };
        atoms[10] = bb_b;
        chis[2][0] = chi_a;
        chis[10][0] = chi_b;
        let frame = build_frame_with_chis(&seq, &atoms, &chis);
        let (_, sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
            residues: Some(&seq),
            chi_frame: Some(&frame),
            ..HseSapInput::new(&atoms)
        });
        assert_eq!(sum.disulfide_pairs.len(), 1);
        assert!(
            sum.disulfide_pairs[0].cb_distance_a.is_finite()
                && sum.disulfide_pairs[0].ca_distance_a.is_finite(),
            "DisulfideCysPairDto distances must remain finite when raw bb.cb is NaN or collapsed"
        );
    }
}
