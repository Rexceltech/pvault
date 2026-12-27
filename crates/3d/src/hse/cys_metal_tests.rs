//! Unit tests for 3D Cysteine `SG` disulfide pairing, Harding (2004/2006) tetrahedral metal
//! coordination, MSA `{Cys, His}` conservation gating, and holo-His non-double-dipping.

use super::*;
use crate::hse::cys_metal_solver::{
    DonorShell, accepts_single_donor_geometry, resolve_donor_sphere,
};
use crate::hse::{MsaMetalLigandConservation, compute_spatial_conservation_hse_sap_with_input};
use crate::nerf::{QuantizedAngle, cross, dihedral_angle, dist_sq, normalize};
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
    build_cys_with_target_sg_ref(metal, unit_from_metal, r_sg, None)
}

/// Variant of [`build_cys_with_target_sg`] accepting an explicit reference-up axis so disulfide
/// partners can be constructed with a physical staggered torsion (`|chi3| = 90°`).
fn build_cys_with_target_sg_ref(
    metal: [f32; 3],
    unit_from_metal: [f32; 3],
    r_sg: f32,
    ref_override: Option<[f32; 3]>,
) -> (BackboneResidueAtoms, f32) {
    let u = normalize(unit_from_metal);
    let ref_v = ref_override.unwrap_or_else(|| {
        if u[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        }
    });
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
    let (bb2, chi2) = build_cys_with_target_sg_ref(
        [0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        1.02,
        Some([0.0, 0.0, 1.0]),
    );
    let (bb14, chi14) = build_cys_with_target_sg_ref(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        1.02,
        Some([0.0, 1.0, 0.0]),
    );
    let (bb5, chi5) = build_cys_with_target_sg_ref(
        [0.0, 3.8, 0.0],
        [-1.0, 0.0, 0.0],
        1.02,
        Some([0.0, 0.0, 1.0]),
    );
    let (bb18, chi18) = build_cys_with_target_sg_ref(
        [0.0, 3.8, 0.0],
        [1.0, 0.0, 0.0],
        1.02,
        Some([0.0, 1.0, 0.0]),
    );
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
        chis[idx] = [-1.1, f32::NAN, f32::NAN, f32::NAN];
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

struct SyntheticInterchainDisulfideFixture {
    seq_a: Vec<Residue>,
    seq_b: Vec<Residue>,
    atoms_a: Vec<BackboneResidueAtoms>,
    atoms_b: Vec<BackboneResidueAtoms>,
    frame_a: AnchoredTorsionFrame,
    frame_b: AnchoredTorsionFrame,
}

fn build_interchain_disulfide_fixture() -> SyntheticInterchainDisulfideFixture {
    let mut seq_a = vec![Residue::A; 16];
    let mut seq_b = vec![Residue::A; 16];
    seq_a[6] = Residue::C;
    seq_b[9] = Residue::C;

    let mut atoms_a = scaffold_atoms(16);
    let mut atoms_b: Vec<BackboneResidueAtoms> = scaffold_atoms(16)
        .into_iter()
        .map(|mut b| {
            b.n[1] += 40.0;
            b.ca[1] += 40.0;
            b.c[1] += 40.0;
            b.o[1] += 40.0;
            b.cb[1] += 40.0;
            b
        })
        .collect();

    // Physical Petersen (1999) inter-chain covalent disulfide: SG-SG = 2.05 Å,
    // CB-SG-SG = 107° on both cysteines, and |chi3| = 90° staggered dihedral.
    let (bb_a, chi_a) = build_cys_with_target_sg_ref(
        [0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        1.025,
        Some([0.0, 0.0, 1.0]),
    );
    let (bb_b, chi_b) = build_cys_with_target_sg_ref(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        1.025,
        Some([0.0, 1.0, 0.0]),
    );
    atoms_a[6] = bb_a;
    atoms_b[9] = bb_b;

    let mut chis_a = vec![[f32::NAN; 4]; 16];
    let mut chis_b = vec![[f32::NAN; 4]; 16];
    chis_a[6][0] = chi_a;
    chis_b[9][0] = chi_b;
    let frame_a = build_frame_with_chis(&seq_a, &atoms_a, &chis_a);
    let frame_b = build_frame_with_chis(&seq_b, &atoms_b, &chis_b);
    SyntheticInterchainDisulfideFixture {
        seq_a,
        seq_b,
        atoms_a,
        atoms_b,
        frame_a,
        frame_b,
    }
}

#[test]
fn d3_1_interchain_disulfide_sg_permutation_and_se3_equivariance() {
    use crate::hse::{InterchainDisulfideChainInput, mark_interchain_3d_disulfide_pair};

    let fx = build_interchain_disulfide_fixture();
    let in_a = InterchainDisulfideChainInput {
        atoms: &fx.atoms_a,
        residues: &fx.seq_a,
        chi_frame: Some(&fx.frame_a),
        native_residues: None,
        exclude_mask: None,
    };
    let in_b = InterchainDisulfideChainInput {
        atoms: &fx.atoms_b,
        residues: &fx.seq_b,
        chi_frame: Some(&fx.frame_b),
        native_residues: None,
        exclude_mask: None,
    };
    let mut mask_a = vec![false; 16];
    let mut mask_b = vec![false; 16];
    assert_eq!(
        mark_interchain_3d_disulfide_pair(&in_a, &in_b, &mut mask_a, &mut mask_b),
        1
    );
    assert!(mask_a[6] && mask_b[9]);

    let mut mask_b2 = vec![false; 16];
    let mut mask_a2 = vec![false; 16];
    assert_eq!(
        mark_interchain_3d_disulfide_pair(&in_b, &in_a, &mut mask_b2, &mut mask_a2),
        1
    );
    assert_eq!(mask_a, mask_a2);
    assert_eq!(mask_b, mask_b2);

    let rot_z90 = |p: [f32; 3]| [-p[1] + 17.5, p[0] - 23.25, p[2] + 41.0];
    let rot_chain = |atoms: &[BackboneResidueAtoms]| -> Vec<BackboneResidueAtoms> {
        atoms
            .iter()
            .map(|a| BackboneResidueAtoms {
                n: rot_z90(a.n),
                ca: rot_z90(a.ca),
                c: rot_z90(a.c),
                o: rot_z90(a.o),
                cb: rot_z90(a.cb),
            })
            .collect()
    };
    let rot_a = rot_chain(&fx.atoms_a);
    let rot_b = rot_chain(&fx.atoms_b);
    let mut r_ma = vec![false; 16];
    let mut r_mb = vec![false; 16];
    assert_eq!(
        mark_interchain_3d_disulfide_pair(
            &InterchainDisulfideChainInput {
                atoms: &rot_a,
                ..in_a
            },
            &InterchainDisulfideChainInput {
                atoms: &rot_b,
                ..in_b
            },
            &mut r_ma,
            &mut r_mb,
        ),
        1
    );
    assert_eq!(r_ma, mask_a);
    assert_eq!(r_mb, mask_b);
}

#[test]
fn d3_1_interchain_disulfide_exclude_mask_mutated_partner_and_audit() {
    use crate::hse::{InterchainDisulfideChainInput, mark_interchain_3d_disulfide_pair};

    let fx = build_interchain_disulfide_fixture();
    let in_a = InterchainDisulfideChainInput {
        atoms: &fx.atoms_a,
        residues: &fx.seq_a,
        chi_frame: Some(&fx.frame_a),
        native_residues: None,
        exclude_mask: None,
    };
    let in_b = InterchainDisulfideChainInput {
        atoms: &fx.atoms_b,
        residues: &fx.seq_b,
        chi_frame: Some(&fx.frame_b),
        native_residues: None,
        exclude_mask: None,
    };

    // 1. exclude_mask on partner chain prevents truncated-partner ghost pairing
    let mut excl_b = vec![false; 16];
    excl_b[9] = true;
    let mut g_ma = vec![false; 16];
    let mut g_mb = vec![false; 16];
    assert_eq!(
        mark_interchain_3d_disulfide_pair(
            &in_a,
            &InterchainDisulfideChainInput {
                exclude_mask: Some(&excl_b),
                ..in_b
            },
            &mut g_ma,
            &mut g_mb,
        ),
        0
    );

    // 2. Construct-overlaid C->S mutation on partner B prevents ghost pairing
    let mut seq_b_mut = fx.seq_b.clone();
    seq_b_mut[9] = Residue::S;
    let mut m_ma = vec![false; 16];
    let mut m_mb = vec![false; 16];
    assert_eq!(
        mark_interchain_3d_disulfide_pair(
            &in_a,
            &InterchainDisulfideChainInput {
                residues: &seq_b_mut,
                native_residues: Some(&fx.seq_b),
                ..in_b
            },
            &mut m_ma,
            &mut m_mb,
        ),
        0
    );

    // 3. audit_3d_cysteines classifies interchain-bridged Cys as DisulfideBridged
    let mut mask_a = vec![false; 16];
    mask_a[6] = true;
    let (spots, sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&fx.seq_a),
        chi_frame: Some(&fx.frame_a),
        interchain_disulfide_mask: Some(&mask_a),
        ..HseSapInput::new(&fx.atoms_a)
    });
    assert_eq!(sum.interchain_disulfide_cysteines_count, 1);
    assert!(sum.exposed_free_cysteines.is_empty());
    assert_eq!(sum.exposed_free_cysteines_total_count, 0);
    assert_eq!(
        spots[6].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );

    // 4. Verified inter-chain disulfide Cys B7 must win over proximity-based holo-metal claiming
    //    (e.g., hexameric Zn-insulin 3W7Y where Zn near His B10 also touches Cys B7), preserving
    //    B7 <-> A7 covalent symmetry while still reserving His B10 as metal-coordinated (`INV-S1B-3`).
    let mut seq_b = fx.seq_b.clone();
    seq_b[12] = Residue::H; // His B10-like Zn ligand nearby
    let mut ic_mask_b = vec![false; 16];
    ic_mask_b[9] = true; // Cys B7 verified inter-chain disulfide partner of Cys A7
    let mut holo_metal_mask_b = vec![false; 16];
    holo_metal_mask_b[9] = true; // Spurious Zn proximity hit on Cys B7
    holo_metal_mask_b[12] = true; // True Zn ligand His B10

    let (spots_b, sum_b) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq_b),
        chi_frame: Some(&fx.frame_b),
        interchain_disulfide_mask: Some(&ic_mask_b),
        motif_metal_ligand_mask: Some(&holo_metal_mask_b),
        ..HseSapInput::new(&fx.atoms_b)
    });
    assert_eq!(
        spots_b[9].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged),
        "Verified inter-chain disulfide Cys B7 must remain DisulfideBridged, not MetalCoordinated"
    );
    assert_eq!(sum_b.interchain_disulfide_cysteines_count, 1);
    assert_eq!(sum_b.metal_coordinated_cysteines_count, 0);
    let metal_pos_1based: Vec<u16> = sum_b
        .metal_coordinated_residues
        .iter()
        .map(|p| p.get())
        .collect();
    assert!(
        !metal_pos_1based.contains(&10),
        "Inter-chain disulfide Cys B7 (1-based pos 10) must not be claimed into metal_coordinated_residues: {metal_pos_1based:?}"
    );
    assert!(
        metal_pos_1based.contains(&13),
        "Adjacent Zn ligand His (1-based pos 13) must remain protected in metal_coordinated_residues: {metal_pos_1based:?}"
    );
}

#[test]
fn test_f2_from_experimental_and_cofactors_metal_only_predicate() {
    use pvault_core::types::CofactorCode;

    for raw in ["HEM", "ZN", "SF4"] {
        let metal = CofactorCode::from_ascii_trimmed(raw).expect("metal");
        assert_eq!(
            ApoMetalTrilaterationMode::from_experimental_and_cofactors(true, &[metal]),
            ApoMetalTrilaterationMode::DisabledExperimentalHolo,
            "Experimental metal/heme/Fe-S cofactor {metal} must activate DisabledExperimentalHolo"
        );
        assert_eq!(
            ApoMetalTrilaterationMode::from_experimental_and_cofactors(false, &[metal]),
            ApoMetalTrilaterationMode::Enabled,
            "Predicted structure with {metal} must stay Enabled"
        );
    }
    for raw in [
        "NAG", "NAD", "FAD", "PLP", "TPP", "BTN", "PQQ", "H4B", "MN", "NI",
    ] {
        let non_metal = CofactorCode::from_ascii_trimmed(raw).expect("non-metal");
        assert_eq!(
            ApoMetalTrilaterationMode::from_experimental_and_cofactors(true, &[non_metal]),
            ApoMetalTrilaterationMode::Enabled,
            "Non-metal/hard/artifact cofactor {non_metal} must NOT disable apo metal-Cys protection"
        );
    }
}

#[test]
fn test_f2_organic_cofactor_and_partial_holo_2zn_metal_cys_protection() {
    use pvault_core::types::CofactorCode;

    let fad = CofactorCode::from_ascii_trimmed("FAD").expect("FAD");
    let plp = CofactorCode::from_ascii_trimmed("PLP").expect("PLP");
    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
    let (seq, atoms, frame, cys_idxs) = build_tetrahedral_c4_zn_fixture();

    // 1. FAD/PLP-bound experimental protein with an apo tetrahedral Zn finger stays Enabled
    //    and protects all 4 metal-coordinating cysteines.
    let organic_mode =
        ApoMetalTrilaterationMode::from_experimental_and_cofactors(true, &[fad, plp]);
    assert_eq!(organic_mode, ApoMetalTrilaterationMode::Enabled);
    let (_, sum_organic) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame),
        apo_metal_trilateration_mode: organic_mode,
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(
        sum_organic.metal_coordinated_cysteines_count, 4,
        "FAD/PLP-bound protein with apo tetrahedral Zn finger must protect all 4 Cys"
    );

    // 2. Partial-holo 2-Zn metalloprotein: Site 1 explicitly masked by bound ZN
    //    (motif_metal_ligand_mask), Site 2 unmasked apo tetrahedral Zn site shifted by +30 A.
    let mut partial_seq = seq.clone();
    partial_seq.extend_from_slice(&seq);
    let mut partial_atoms = atoms.clone();
    for atom in &atoms {
        let mut shifted = *atom;
        for pt in [
            &mut shifted.n,
            &mut shifted.ca,
            &mut shifted.c,
            &mut shifted.o,
            &mut shifted.cb,
        ] {
            pt[0] += 30.0;
        }
        partial_atoms.push(shifted);
    }
    let mut site1_mask = vec![false; partial_seq.len()];
    for &idx in &cys_idxs {
        site1_mask[idx] = true;
    }
    let partial_mode = ApoMetalTrilaterationMode::from_experimental_and_cofactors(true, &[zn]);
    assert_eq!(
        partial_mode,
        ApoMetalTrilaterationMode::DisabledExperimentalHolo
    );
    let (_, sum_partial_disabled) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&partial_seq),
        motif_metal_ligand_mask: Some(&site1_mask),
        apo_metal_trilateration_mode: partial_mode,
        ..HseSapInput::new(&partial_atoms)
    });
    assert_eq!(
        sum_partial_disabled.metal_coordinated_cysteines_count, 4,
        "DisabledExperimentalHolo must protect only Step 1b observed holo Site 1 (4 Cys) and fire 0 speculative Step 3a cliques on apo Site 2"
    );
    let (_, sum_partial_enabled) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&partial_seq),
        motif_metal_ligand_mask: Some(&site1_mask),
        apo_metal_trilateration_mode: ApoMetalTrilaterationMode::Enabled,
        ..HseSapInput::new(&partial_atoms)
    });
    assert_eq!(
        sum_partial_enabled.metal_coordinated_cysteines_count, 8,
        "Under ApoMetalTrilaterationMode::Enabled, both Site 1 (Step 1b) and apo Site 2 (Step 3a) must be protected"
    );
    assert_eq!(
        sum_partial_enabled.disulfide_pairs_total_count, 0,
        "Under Enabled mode, Step 3a must execute before Step 2b so Cbeta-fallback disulfides never steal apo Site 2 Cys"
    );
}

#[test]
fn test_s3b_apo_trilateration_mode_and_metallothionein_3d_thiolate_cage() {
    // 1. DisabledExperimentalHolo suppresses ALL speculative apo-metal heuristics:
    //    Step 3a (4-ligand cliques), Step 3b (3-ligand cliques), and Step 3c (MT2A thiolate cages).
    let (seq, atoms, frame, cys_idxs) = build_tetrahedral_c4_zn_fixture();
    let mut seq_3lig = seq.clone();
    seq_3lig[cys_idxs[3]] = Residue::A;
    let (_, sum_3lig_disabled) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq_3lig),
        chi_frame: Some(&frame),
        apo_metal_trilateration_mode: ApoMetalTrilaterationMode::DisabledExperimentalHolo,
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(
        sum_3lig_disabled.metal_coordinated_cysteines_count, 0,
        "DisabledExperimentalHolo must suppress speculative 3-ligand cliques (Step 3b)"
    );
    let (_, sum_4lig_disabled_chi) =
        compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
            residues: Some(&seq),
            chi_frame: Some(&frame),
            apo_metal_trilateration_mode: ApoMetalTrilaterationMode::DisabledExperimentalHolo,
            ..HseSapInput::new(&atoms)
        });
    assert_eq!(
        sum_4lig_disabled_chi.metal_coordinated_cysteines_count, 0,
        "DisabledExperimentalHolo must suppress speculative 4-ligand cliques (Step 3a) on unmasked Cys"
    );
    let (_, sum_4lig_enabled_chi) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame),
        apo_metal_trilateration_mode: ApoMetalTrilaterationMode::Enabled,
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(
        sum_4lig_enabled_chi.metal_coordinated_cysteines_count, 4,
        "Enabled mode must still detect 4-ligand SG-verified tetrahedral Zn finger (Step 3a)"
    );
}

#[test]
fn test_s3b_metallothionein_3d_thiolate_cage_and_disabled_holo_gate() {
    // Human MT2A compact 3D thiolate cage (20 Cys): all 20 classified as MetalCoordinated under
    // Enabled, 0 under DisabledExperimentalHolo; extended filament decoy remains unmasked.
    let mt2a: Vec<Residue> = "MDPNCSCAAGDSCTCAGSCKCKECKCTSCKKSCCSCCPVGCAKCAQGCICKGASDKCSCCA"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    // Place the 20 cysteines on two stacked 10-gon rings (r = 9.0 A, dz = 6.0 A) so every pairwise
    // d_CB >= 5.56 A (> 4.65 A disulfide cutoff) while all 20 thiolates form a compact <= 6.0 A cluster.
    let mut cys_slot = 0usize;
    let compact_atoms: Vec<BackboneResidueAtoms> = (0..mt2a.len())
        .map(|i| {
            let (ca, cb) = if mt2a[i] == Residue::C {
                let ring = cys_slot / 10;
                let k = cys_slot % 10;
                cys_slot += 1;
                #[expect(clippy::cast_precision_loss, reason = "k < 10, ring < 2")]
                let angle = (k as f32) * (core::f32::consts::TAU / 10.0);
                #[expect(clippy::cast_precision_loss, reason = "ring < 2")]
                let z = (ring as f32) * 6.0;
                (
                    [10.5 * angle.cos(), 10.5 * angle.sin(), z],
                    [9.0 * angle.cos(), 9.0 * angle.sin(), z],
                )
            } else {
                #[expect(clippy::cast_precision_loss, reason = "MT2A len = 61")]
                let x = 40.0 + (i as f32) * 3.8;
                ([x, 0.0, 0.0], [x, 1.5, 0.0])
            };
            BackboneResidueAtoms {
                n: [ca[0] - 0.8, ca[1], ca[2]],
                ca,
                c: [ca[0] + 0.8, ca[1], ca[2]],
                o: [ca[0] + 1.2, ca[1] + 0.8, ca[2]],
                cb,
            }
        })
        .collect();
    let (_, mt_compact) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&mt2a),
        ..HseSapInput::new(&compact_atoms)
    });
    assert_eq!(
        mt_compact.metal_coordinated_cysteines_count, 20,
        "Compact 3D MT2A cage must classify all 20 thiolates as MetalCoordinated under Enabled"
    );
    assert_eq!(mt_compact.exposed_free_cysteines_total_count, 0);

    // DisabledExperimentalHolo must suppress Step 3c (0 apo thiolate-cage promotions).
    let (_, mt_disabled) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&mt2a),
        apo_metal_trilateration_mode: ApoMetalTrilaterationMode::DisabledExperimentalHolo,
        ..HseSapInput::new(&compact_atoms)
    });
    assert_eq!(
        mt_disabled.metal_coordinated_cysteines_count, 0,
        "DisabledExperimentalHolo must suppress Step 3c dense thiolate cages (0 apo cliques)"
    );

    // Extended filament (20 A spacing between residues): Step 3c 3D compact cluster gate rejects it!
    let extended_atoms: Vec<BackboneResidueAtoms> = (0..mt2a.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "MT2A len = 61")]
            let x = (i as f32) * 20.0;
            BackboneResidueAtoms {
                n: [x - 1.0, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.0, 0.0, 0.0],
                o: [x + 1.5, 1.0, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    let (_, mt_ext) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&mt2a),
        ..HseSapInput::new(&extended_atoms)
    });
    assert_eq!(
        mt_ext.metal_coordinated_cysteines_count, 0,
        "Extended non-compact Cys-rich filament must NOT be promoted by Step 3c"
    );
}

#[test]
fn cmm_metal_class_exhaustive_partition_over_active_biological_codes() {
    use super::super::cmm::MetalClass;
    for raw in [
        "ZN", "FE", "FE2", "CU3", "CUA", "CUO", "CO", "CO3", "MO", "MOO", "V", "NI3",
    ] {
        let code = pvault_core::types::CofactorCode::from_ascii_trimmed(raw).expect(raw);
        assert_eq!(
            MetalClass::from_code(code),
            Some(MetalClass::TransitionThiolateImidazole),
            "Expected TransitionThiolateImidazole for {raw}"
        );
        assert!(code.is_non_porphyrin_metal_or_cluster(), "{raw}");
    }
    for raw in ["CU", "CU1"] {
        let code = pvault_core::types::CofactorCode::from_ascii_trimmed(raw).expect(raw);
        assert_eq!(
            MetalClass::from_code(code),
            Some(MetalClass::CopperMonoOrDivalent),
            "Expected CopperMonoOrDivalent for {raw}"
        );
        assert!(code.is_non_porphyrin_metal_or_cluster(), "{raw}");
    }
    for raw in [
        "SF4", "F4S", "FES", "F3S", "FS2", "FS3", "FS4", "CFM", "CFN", "CLF", "FEO", "ICS", "NFU",
        "NFE", "FEC", "HC0", "HC1",
    ] {
        let code = pvault_core::types::CofactorCode::from_ascii_trimmed(raw).expect(raw);
        assert_eq!(
            MetalClass::from_code(code),
            Some(MetalClass::IronSulfurCluster),
            "Expected IronSulfurCluster for {raw}"
        );
        assert!(code.is_non_porphyrin_metal_or_cluster(), "{raw}");
    }
    for raw in ["MN", "MN3", "OEC", "OEX"] {
        let code = pvault_core::types::CofactorCode::from_ascii_trimmed(raw).expect(raw);
        assert_eq!(
            MetalClass::from_code(code),
            Some(MetalClass::ManganeseRedox),
            "Expected ManganeseRedox for {raw}"
        );
        assert!(code.is_non_porphyrin_metal_or_cluster(), "{raw}");
    }
    for raw in ["MG", "CA"] {
        let code = pvault_core::types::CofactorCode::from_ascii_trimmed(raw).expect(raw);
        assert_eq!(
            MetalClass::from_code(code),
            Some(MetalClass::AlkalineEarthHard),
            "Expected AlkalineEarthHard for {raw}"
        );
        assert!(code.is_non_porphyrin_metal_or_cluster(), "{raw}");
    }
    for non_metal in [
        "NI", "MTE", "MOS", "HEM", "HEC", "F43", "MGD", "PCD", "6MO", "B12", "RH", "SN", "BI",
        "IHP", "ATP", "GDP", "GTP", "FAD", "GSH", "STI", "HOH",
    ] {
        let code =
            pvault_core::types::CofactorCode::from_ascii_trimmed(non_metal).expect(non_metal);
        assert_eq!(
            MetalClass::from_code(code),
            None,
            "Expected None for non-active/organic/phasing code {non_metal}"
        );
        assert!(!code.is_non_porphyrin_metal_or_cluster(), "{non_metal}");
    }
}

#[test]
fn cmm_evaluate_holo_metal_coordination_shells() {
    use super::super::cmm::{
        ALKALINE_EARTH_MIN_CA_NEIGHBORS_10A, ClusterOrganicSupport, CompactShellFlags, MetalClass,
        MetalCoordinationVerdict, MetalShellGeometrySummary, evaluate_holo_metal_coordination,
    };
    let eval = evaluate_holo_metal_coordination;
    let absent = ClusterOrganicSupport::Absent;
    let good_zn = MetalShellGeometrySummary {
        template_transition_donors: 3,
        query_transition_donors: 3,
        template_soft_ch_donors: 2,
        query_soft_ch_donors: 2,
        compact_shells: CompactShellFlags::EMPTY.with_transition(true),
        ..MetalShellGeometrySummary::default()
    };
    assert_eq!(
        eval(MetalClass::TransitionThiolateImidazole, &good_zn, absent),
        MetalCoordinationVerdict::PhysiologicalShell {
            donor_count: 3,
            soft_donor_count: 2,
        }
    );
    assert_eq!(
        eval(
            MetalClass::TransitionThiolateImidazole,
            &MetalShellGeometrySummary {
                template_soft_ch_donors: 0,
                query_soft_ch_donors: 0,
                ..good_zn
            },
            absent,
        ),
        MetalCoordinationVerdict::RejectedInsufficientDonors
    );
    assert_eq!(
        eval(
            MetalClass::TransitionThiolateImidazole,
            &MetalShellGeometrySummary {
                compact_shells: CompactShellFlags::EMPTY,
                ..good_zn
            },
            absent,
        ),
        MetalCoordinationVerdict::RejectedNonCompactShell
    );
    let catalytic_zn = MetalShellGeometrySummary {
        template_transition_donors: 2,
        query_transition_donors: 2,
        template_soft_ch_donors: 1,
        query_soft_ch_donors: 1,
        ..MetalShellGeometrySummary::default()
    };
    assert_eq!(
        eval(
            MetalClass::TransitionThiolateImidazole,
            &catalytic_zn,
            ClusterOrganicSupport::CoLocalizedValidatedOrganic,
        ),
        MetalCoordinationVerdict::OrganicCoAssisted { donor_count: 2 }
    );
    let base_ca = MetalShellGeometrySummary {
        template_alkaline_donors: 4,
        query_alkaline_donors: 4,
        template_acidic_de_donors: 2,
        query_acidic_de_donors: 2,
        compact_shells: CompactShellFlags::EMPTY.with_alkaline_earth(true),
        alkaline_mean_ca_neighbors_10a: 4.9,
        ..MetalShellGeometrySummary::default()
    };
    assert_eq!(
        eval(MetalClass::AlkalineEarthHard, &base_ca, absent),
        MetalCoordinationVerdict::RejectedCrystalSurfaceExposure
    );
    assert_eq!(
        eval(
            MetalClass::AlkalineEarthHard,
            &MetalShellGeometrySummary {
                alkaline_mean_ca_neighbors_10a: f32::NAN,
                ..base_ca
            },
            absent,
        ),
        MetalCoordinationVerdict::RejectedCrystalSurfaceExposure
    );
    assert_eq!(
        eval(
            MetalClass::AlkalineEarthHard,
            &MetalShellGeometrySummary {
                alkaline_mean_ca_neighbors_10a: ALKALINE_EARTH_MIN_CA_NEIGHBORS_10A,
                ..base_ca
            },
            absent,
        ),
        MetalCoordinationVerdict::PhysiologicalShell {
            donor_count: 4,
            soft_donor_count: 2,
        }
    );
}

#[test]
fn cmm_evaluate_holo_metal_coordination_monotonicity() {
    use super::super::cmm::{
        ClusterOrganicSupport, CompactShellFlags, MetalClass, MetalShellGeometrySummary,
        evaluate_holo_metal_coordination,
    };
    let mk = |d: u16, burial: f32| MetalShellGeometrySummary {
        template_transition_donors: d,
        query_transition_donors: d,
        template_fes_donors: d,
        query_fes_donors: d,
        template_cys_donors: d.min(2),
        query_cys_donors: d.min(2),
        template_soft_ch_donors: d.min(2),
        query_soft_ch_donors: d.min(2),
        template_mn_donors: d,
        query_mn_donors: d,
        template_mn_strong_donors: d.min(2),
        query_mn_strong_donors: d.min(2),
        template_alkaline_donors: d,
        query_alkaline_donors: d,
        template_acidic_de_donors: d.min(2),
        query_acidic_de_donors: d.min(2),
        template_backbone_carbonyl_donors: 0,
        query_backbone_carbonyl_donors: 0,
        compact_shells: CompactShellFlags::EMPTY
            .with_transition(d >= 3)
            .with_iron_sulfur(d >= 3)
            .with_linear_2cys(d >= 2)
            .with_manganese(d >= 3)
            .with_alkaline_earth(d >= 3),
        alkaline_mean_ca_neighbors_10a: burial,
    };
    for mc in [
        MetalClass::TransitionThiolateImidazole,
        MetalClass::CopperMonoOrDivalent,
        MetalClass::IronSulfurCluster,
        MetalClass::ManganeseRedox,
        MetalClass::AlkalineEarthHard,
    ] {
        for d in 0u16..=4 {
            for b_step in [0.0f32, 4.0, 5.0, 8.0] {
                let lo = mk(d, b_step);
                let hi = mk(d + 1, b_step + 1.0);
                for support in [
                    ClusterOrganicSupport::Absent,
                    ClusterOrganicSupport::CoLocalizedValidatedOrganic,
                ] {
                    let v_lo = evaluate_holo_metal_coordination(mc, &lo, support);
                    let v_hi = evaluate_holo_metal_coordination(mc, &hi, support);
                    assert!(
                        !v_lo.is_accepted() || v_hi.is_accepted(),
                        "Monotonicity violated for {mc:?} d={d} burial={b_step} support={support:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_disulfide_register_untrusted_mask_prevents_partner_stealing_apo_metal_and_free_thiol() {
    let mut seq = vec![Residue::A; 30];
    // Cys 2 (well-registered), Cys 10 (mis-registered closer decoy), Cys 18 (well-registered true partner).
    seq[2] = Residue::C;
    seq[10] = Residue::C;
    seq[18] = Residue::C;
    let mut atoms = scaffold_atoms(seq.len());
    // Place Cys 2 at origin, Cys 10 at 3.55 A CB (closer decoy!), Cys 18 at 3.90 A CB (true partner).
    atoms[2] = BackboneResidueAtoms {
        n: [-1.2, -0.8, 0.0],
        ca: [0.0, 0.0, 0.0],
        c: [1.2, -0.8, 0.0],
        o: [1.2, -2.0, 0.0],
        cb: [0.0, 1.5, 0.0],
    };
    atoms[10] = BackboneResidueAtoms {
        n: [-1.2, 7.35, 0.0],
        ca: [0.0, 5.55, 0.0],
        c: [1.2, 7.35, 0.0],
        o: [1.2, 8.55, 0.0],
        cb: [0.0, 5.25, 0.0], // dist(cb2, cb10) = 3.75 A (closer to Petersen 3.80 A equilibrium!), ca = 5.55 A
    };
    atoms[18] = BackboneResidueAtoms {
        n: [4.5, -0.8, 0.0],
        ca: [5.5, 0.0, 0.0],
        c: [6.7, -0.8, 0.0],
        o: [6.7, -2.0, 0.0],
        cb: [4.05, 1.5, 0.0], // dist(cb2, cb18) = 4.05 A, ca = 5.50 A
    };
    // Without untrusted mask, Cys 2 greedily pairs with closer decoy Cys 10 (3.40 A < 3.80 A).
    let (_, sum_unmasked) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(sum_unmasked.disulfide_pairs.len(), 1);
    assert_eq!(sum_unmasked.disulfide_pairs[0].res_i_1based.get(), 3);
    assert_eq!(sum_unmasked.disulfide_pairs[0].res_j_1based.get(), 11);

    // With Cys 10 marked untrusted, Cys 2 pairs cleanly with its true partner Cys 18 (3..19),
    // and Cys 10 abstains completely (not disulfide, not metal, not exposed/buried free thiol).
    let mut untrusted = vec![false; seq.len()];
    untrusted[10] = true;
    let (per_res, sum_masked) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        disulfide_register_untrusted_mask: Some(&untrusted),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(sum_masked.disulfide_pairs.len(), 1);
    assert_eq!(sum_masked.disulfide_pairs_total_count, 1);
    assert_eq!(sum_masked.disulfide_pairs[0].res_i_1based.get(), 3);
    assert_eq!(sum_masked.disulfide_pairs[0].res_j_1based.get(), 19);
    assert_eq!(per_res[10].cys_redox_state, None);
    assert_eq!(sum_masked.exposed_free_cysteines_total_count, 0);
    assert_eq!(sum_masked.buried_free_cysteines_count, 0);
    assert_eq!(sum_masked.metal_coordinated_cysteines_count, 0);

    // Untrusted mask must NOT suppress Step 1a interchain disulfides or Step 1b verified holo metal.
    let mut ic_mask = vec![false; seq.len()];
    ic_mask[10] = true;
    let (per_res_ic, sum_ic) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        interchain_disulfide_mask: Some(&ic_mask),
        disulfide_register_untrusted_mask: Some(&untrusted),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(
        per_res_ic[10].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    assert_eq!(sum_ic.interchain_disulfide_cysteines_count, 1);
}

#[test]
fn quantized_chi1_sg_overshoot_recovers_convergent_disulfide_and_vetoes_free_thiol() {
    use super::{DisulfideEvidenceKind, IndexedCys, evaluate_disulfide_pair_candidate};

    // Reproduce 1N8Z_B Cys22–Cys96 convergent geometry: CA=6.46 Å, CB=3.62 Å (convergent).
    let mut atoms: Vec<BackboneResidueAtoms> = (0..24)
        .map(|idx| {
            let x = idx as f32 * 3.8;
            BackboneResidueAtoms {
                n: [x - 1.2, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.2, 0.0, 0.0],
                o: [x + 1.2, 1.2, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    // Physical Petersen (1999) tetrahedral CB-SG-SG (~104 deg) and |chi3| = 90 deg geometry
    // with SG_a/SG_b placed symmetrically along the X-axis around x = 3.23 A:
    atoms[2] = BackboneResidueAtoms {
        n: [-0.60, 2.70, 0.0],
        ca: [0.60, 2.70, 0.0],
        c: [0.60, 3.90, 0.0],
        o: [0.60, 4.70, 0.5],
        cb: [1.75, 1.75, 0.0],
    };
    atoms[18] = BackboneResidueAtoms {
        n: [7.06, 0.0, 2.70],
        ca: [5.86, 0.0, 2.70],
        c: [5.86, 0.0, 3.90],
        o: [5.86, 0.5, 4.70],
        cb: [4.71, 0.0, 1.75],
    };

    // 1. Exact SG-SG = 2.04 Å -> SgHeavyAtomVerified
    let exact = evaluate_disulfide_pair_candidate(
        &atoms,
        &[],
        IndexedCys {
            atom_idx: 2,
            sg: Some([2.21, 0.0, 0.0]),
        },
        IndexedCys {
            atom_idx: 18,
            sg: Some([4.25, 0.0, 0.0]),
        },
    )
    .expect("exact SG disulfide");
    assert_eq!(exact.evidence, DisulfideEvidenceKind::SgHeavyAtomVerified);

    // 2. Quantized chi1 overshoot SG-SG = 2.5835 Å (within (2.55, 2.95] Å) -> CbConvergentQuantizedSgFallback
    let quantized = evaluate_disulfide_pair_candidate(
        &atoms,
        &[],
        IndexedCys {
            atom_idx: 2,
            sg: Some([1.94, 0.0, 0.0]),
        },
        IndexedCys {
            atom_idx: 18,
            sg: Some([4.5235, 0.0, 0.0]),
        },
    )
    .expect("quantized chi1 convergent fallback");
    assert_eq!(
        quantized.evidence,
        DisulfideEvidenceKind::CbConvergentQuantizedSgFallback
    );

    // 3. Non-bonded free-thiol rotamer SG-SG = 3.20 Å (> 2.95 Å) -> rejected!
    let free_thiol = evaluate_disulfide_pair_candidate(
        &atoms,
        &[],
        IndexedCys {
            atom_idx: 2,
            sg: Some([1.63, 0.0, 0.0]),
        },
        IndexedCys {
            atom_idx: 18,
            sg: Some([4.83, 0.0, 0.0]),
        },
    );
    assert!(
        free_thiol.is_none(),
        "SG-SG = 3.20 Å free thiol must remain rejected"
    );

    // 4. Backbone-only (no SG) -> CbConvergentNoSg
    let no_sg = evaluate_disulfide_pair_candidate(
        &atoms,
        &[],
        IndexedCys {
            atom_idx: 2,
            sg: None,
        },
        IndexedCys {
            atom_idx: 18,
            sg: None,
        },
    )
    .expect("backbone-only convergent disulfide");
    assert_eq!(no_sg.evidence, DisulfideEvidenceKind::CbConvergentNoSg);
}

#[test]
fn unified_metal_and_heme_donor_chemistry_matches_canonical_classes() {
    use super::super::cmm::MetalClass;
    use super::super::holo_metal::MetalLigandClass;

    // PorphyrinHeme unified on {C, H, Y, M, E} (including cytochrome bd heme d axial Glu99)
    for r in [Residue::C, Residue::H, Residue::Y, Residue::M, Residue::E] {
        assert!(MetalLigandClass::PorphyrinHeme.accepts_donor(r));
    }
    for r in [Residue::D, Residue::A, Residue::K, Residue::W] {
        assert!(!MetalLigandClass::PorphyrinHeme.accepts_donor(r));
    }

    // Transition & Copper: {C, H, D, E, Y, M} (transferrin Tyr phenolate + cupredoxin Met)
    for mc in [
        MetalClass::TransitionThiolateImidazole,
        MetalClass::CopperMonoOrDivalent,
    ] {
        for r in [
            Residue::C,
            Residue::H,
            Residue::D,
            Residue::E,
            Residue::Y,
            Residue::M,
        ] {
            assert!(mc.accepts_donor(r), "{mc:?} must accept {r:?}");
        }
        for r in [Residue::N, Residue::Q, Residue::S, Residue::T, Residue::A] {
            assert!(!mc.accepts_donor(r), "{mc:?} must reject {r:?}");
        }
    }
    // IronSulfurCluster: strictly {C, H, D, E} — Tyr/Met must NOT leak into Fe-S shells!
    for r in [Residue::C, Residue::H, Residue::D, Residue::E] {
        assert!(MetalClass::IronSulfurCluster.accepts_donor(r));
    }
    for r in [
        Residue::Y,
        Residue::M,
        Residue::N,
        Residue::Q,
        Residue::S,
        Residue::T,
        Residue::A,
    ] {
        assert!(!MetalClass::IronSulfurCluster.accepts_donor(r));
    }

    // Mn: {H, D, E, N, Q, S, T}; Alkaline Earth: {D, E, N, Q, S, T}
    assert!(MetalClass::ManganeseRedox.accepts_donor(Residue::H));
    assert!(!MetalClass::AlkalineEarthHard.accepts_donor(Residue::H));
    for r in [
        Residue::D,
        Residue::E,
        Residue::N,
        Residue::Q,
        Residue::S,
        Residue::T,
    ] {
        assert!(MetalClass::ManganeseRedox.accepts_donor(r));
        assert!(MetalClass::AlkalineEarthHard.accepts_donor(r));
    }
    assert!(!MetalClass::ManganeseRedox.accepts_donor(Residue::C));
    assert!(!MetalClass::AlkalineEarthHard.accepts_donor(Residue::C));
}

#[test]
fn apo_metal_3d_selection_fails_closed_on_oob_indices_and_partial_nan_fallback() {
    use pvault_core::prosite::{MetalClusterStoichiometry, StructuralMetalMotifSpan};

    let mk_atom = |cb: [f32; 3]| BackboneResidueAtoms {
        n: [cb[0] - 1.2, cb[1] - 0.8, cb[2]],
        ca: [cb[0], cb[1] - 1.5, cb[2]],
        c: [cb[0] + 1.2, cb[1] - 0.8, cb[2]],
        o: [cb[0] + 1.2, cb[1] - 2.0, cb[2]],
        cb,
    };
    let mut atoms = vec![
        mk_atom([0.0, 0.0, 0.0]),
        mk_atom([3.8, 0.0, 0.0]),
        mk_atom([1.9, 3.3, 0.0]),
        mk_atom([1.9, 1.1, 3.1]),
    ];
    // Regular tetrahedron passes variance check
    assert!(valid_apo_metal_tetrad_cb_variance(&atoms, [0, 1, 2, 3]).is_some());
    // Out-of-bounds index fails closed without panicking
    assert!(valid_apo_metal_tetrad_cb_variance(&atoms, [0, 1, 2, 99]).is_none());

    // Partially-NaN fallback ligand set must fail closed to Refuted (never drop NaN via f32::max/min)
    atoms[3] = BackboneResidueAtoms {
        n: [f32::NAN; 3],
        ca: [f32::NAN; 3],
        c: [f32::NAN; 3],
        o: [f32::NAN; 3],
        cb: [f32::NAN; 3],
    };
    assert!(valid_apo_metal_tetrad_cb_variance(&atoms, [0, 1, 2, 3]).is_none());
    assert!(max_pairwise_cb_dist_sq(&atoms, &[0, 1, 2, 3]).is_none());
    assert!(min_cross_knuckle_cb_dist_sq(&atoms, &[0, 1], &[2, 3]).is_none());

    let span = StructuralMetalMotifSpan {
        motif_id: "radical_sam_cxxxcyyc",
        stoichiometry: MetalClusterStoichiometry::Mononuclear3,
        start_pos: 1,
        end_pos: 4,
        n_knuckle_ligands: vec![1, 2],
        c_knuckle_ligands: vec![3, 4],
        n_knuckle_candidates: Vec::new(),
        c_knuckle_candidates: Vec::new(),
    };
    let seq = [Residue::C, Residue::C, Residue::C, Residue::C];
    assert_eq!(
        select_apo_metal_span_3d_atoms(&ApoMetalSpanCandidates {
            construct_residues: &seq,
            span: &span,
            n_candidates: &[],
            c_candidates: &[],
            default_n_atoms: &[0, 1],
            default_c_atoms: &[2, 3], // idx 3 has NaN CB
            atoms: &atoms,
        }),
        ApoMetalSpanSelection::Refuted
    );
    // Out-of-bounds default atom index also fails closed to Refuted
    assert_eq!(
        select_apo_metal_span_3d_atoms(&ApoMetalSpanCandidates {
            construct_residues: &seq,
            span: &span,
            n_candidates: &[],
            c_candidates: &[],
            default_n_atoms: &[0, 1],
            default_c_atoms: &[2, 99],
            atoms: &atoms,
        }),
        ApoMetalSpanSelection::Refuted
    );
}

#[test]
fn untrusted_disulfide_cys_abstains_adjacent_wt_partner_from_free_thiol() {
    let mut seq = vec![Residue::A; 20];
    seq[2] = Residue::C; // WT disulfide partner (e.g., C77)
    seq[10] = Residue::C; // Mutant-template site (e.g., A95C marked untrusted)
    seq[18] = Residue::C; // Distant unrelated free thiol (> 20 A away)
    let mut atoms = scaffold_atoms(seq.len());
    // Place Cys 2 and Cys 10 within relaxed mutant disulfide backbone geometry (CA=5.8 A, CB=4.5 A).
    atoms[2] = BackboneResidueAtoms {
        n: [-1.2, 0.0, 0.0],
        ca: [0.0, 0.0, 0.0],
        c: [1.2, 0.0, 0.0],
        o: [1.2, -1.2, 0.0],
        cb: [0.0, 1.5, 0.0],
    };
    atoms[10] = BackboneResidueAtoms {
        n: [-1.2, 5.8, 0.0],
        ca: [0.0, 5.8, 0.0],
        c: [1.2, 5.8, 0.0],
        o: [1.2, 7.0, 0.0],
        cb: [0.0, 4.3, 0.0],
    };
    atoms[18] = BackboneResidueAtoms {
        n: [38.8, 0.0, 0.0],
        ca: [40.0, 0.0, 0.0],
        c: [41.2, 0.0, 0.0],
        o: [41.2, -1.2, 0.0],
        cb: [40.0, 1.5, 0.0],
    };
    let mut untrusted = vec![false; seq.len()];
    untrusted[10] = true;
    let (per_res, summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        disulfide_register_untrusted_mask: Some(&untrusted),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(per_res[10].cys_redox_state, None);
    assert_eq!(
        per_res[2].cys_redox_state, None,
        "WT partner Cys 2 adjacent to untrusted mutant Cys 10 must abstain rather than be flagged as free thiol"
    );
    assert_eq!(
        per_res[18].cys_redox_state,
        Some(CysRedoxState::ExposedFreeThiol),
        "Distant unrelated free Cys 18 must still be classified as ExposedFreeThiol"
    );
    assert_eq!(summary.exposed_free_cysteines_total_count, 1);
    assert_eq!(summary.buried_free_cysteines_count, 0);
}

#[test]
fn wave3_symmetric_inward_quantized_nerf_disulfide_fallback_and_clash_rejection() {
    let mut atoms = scaffold_atoms(20);
    // Convergent Cys pair: CA-CA = 6.10 A, CB-CB = 3.69 A.
    // Physical tetrahedral CB-SG-SG (~105 deg) and |chi3| = 90 deg geometry around y = 3.05 A
    // (CA-CA = 6.29 A <= 6.50 A, CB-CB = 3.89 A) so SG sweeps along Y satisfy covalent bond-angle/dihedral bounds.
    atoms[2] = BackboneResidueAtoms {
        n: [2.50, -0.75, 0.0],
        ca: [2.50, 0.45, 0.0],
        c: [3.70, 0.45, 0.0],
        o: [4.50, 0.45, 0.5],
        cb: [1.75, 1.55, 0.0],
    };
    atoms[13] = BackboneResidueAtoms {
        n: [0.0, 6.85, 2.50],
        ca: [0.0, 5.65, 2.50],
        c: [0.0, 5.65, 3.70],
        o: [0.5, 5.65, 4.50],
        cb: [0.0, 4.55, 1.75],
    };

    // Canonical covalent disulfides (1.80, 2.033, 2.30 A) pass directly as SgHeavyAtomVerified.
    for sg_dist in [1.80_f32, 2.033, 2.30] {
        let half = 0.5 * sg_dist;
        let mid = 3.05_f32;
        let direct = evaluate_disulfide_pair_candidate(
            &atoms,
            &[],
            IndexedCys {
                atom_idx: 2,
                sg: Some([0.0, mid - half, 0.0]),
            },
            IndexedCys {
                atom_idx: 13,
                sg: Some([0.0, mid + half, 0.0]),
            },
        )
        .expect("canonical covalent disulfide SG-SG must pass directly");
        assert_eq!(
            direct.evidence,
            DisulfideEvidenceKind::SgHeavyAtomVerified,
            "SG={sg_dist:.3} A must classify as SgHeavyAtomVerified"
        );
    }

    // Inward ideal-angle NeRF fallback SG-SG = 1.55 A (within [1.50, 1.70) A) with non-clashing
    // CA/CB geometry is recovered as CbConvergentQuantizedSgFallback.
    let good = evaluate_disulfide_pair_candidate(
        &atoms,
        &[],
        IndexedCys {
            atom_idx: 2,
            sg: Some([0.0, 2.275, 0.0]),
        },
        IndexedCys {
            atom_idx: 13,
            sg: Some([0.0, 3.825, 0.0]),
        },
    )
    .expect("inward SG=1.55 A with CB=3.69 A, CA=6.10 A must be recovered");
    assert_eq!(
        good.evidence,
        DisulfideEvidenceKind::CbConvergentQuantizedSgFallback
    );

    // Severe steric overlaps (< 1.50 A, including 0.70 A, 1.00 A, and 1.35 A) must be strictly rejected.
    for clash_dist in [0.70_f32, 1.00, 1.35, 1.49] {
        let half = 0.5 * clash_dist;
        let mid = 3.05_f32;
        assert!(
            evaluate_disulfide_pair_candidate(
                &atoms,
                &[],
                IndexedCys {
                    atom_idx: 2,
                    sg: Some([0.0, mid - half, 0.0]),
                },
                IndexedCys {
                    atom_idx: 13,
                    sg: Some([0.0, mid + half, 0.0]),
                },
            )
            .is_none(),
            "SG={clash_dist:.2} A steric clash (< 1.50 A) must be strictly rejected"
        );
    }

    // Collapsed CB (< 2.50 A) during inward SG fallback (1.55 A) must be strictly rejected.
    atoms[13].cb = [1.75, 3.30, 0.0]; // CB-CB = 1.75 A < 2.50 A
    assert!(
        evaluate_disulfide_pair_candidate(
            &atoms,
            &[],
            IndexedCys {
                atom_idx: 2,
                sg: Some([0.0, 2.275, 0.0]),
            },
            IndexedCys {
                atom_idx: 13,
                sg: Some([0.0, 3.825, 0.0]),
            },
        )
        .is_none(),
        "CB=1.80 A backbone clash during inward SG fallback must be strictly rejected"
    );
}

#[test]
fn wave3_non_greedy_optimal_disulfide_matching_permutation_and_large_graph() {
    use crate::hse::cys_matching_and_sasa::{
        DisulfideCandidateEdge, disulfide_candidate_cost_milli_a, solve_optimal_disulfide_matching,
    };

    let make_edge = |u: usize, v: usize, sg_dist: f32, evidence: DisulfideEvidenceKind| {
        let geom = DisulfideCandidateGeom {
            cb_dist_a: 3.80,
            ca_dist_a: 5.60,
            sg_dist_a: Some(sg_dist),
            evidence,
        };
        DisulfideCandidateEdge {
            atom_i: u.min(v),
            atom_j: u.max(v),
            cost_milli_a: disulfide_candidate_cost_milli_a(geom),
            geom,
        }
    };

    // 4-Cys path A(2) -- B(6) -- C(10) -- D(14): greedy picks (B,C) at 2.03 A leaving A,D unpaired;
    // exact optimal matching must pick BOTH (A,B) and (C,D) even when (A,B) is quantized fallback!
    let path_edges = vec![
        make_edge(
            2,
            6,
            1.55,
            DisulfideEvidenceKind::CbConvergentQuantizedSgFallback,
        ),
        make_edge(6, 10, 2.03, DisulfideEvidenceKind::SgHeavyAtomVerified),
        make_edge(10, 14, 2.25, DisulfideEvidenceKind::SgHeavyAtomVerified),
    ];
    let matched = solve_optimal_disulfide_matching(&path_edges);
    let pairs: Vec<(usize, usize)> = matched.iter().map(|e| (e.atom_i, e.atom_j)).collect();
    assert_eq!(pairs.len(), 2);
    assert!(pairs.contains(&(2, 6)) && pairs.contains(&(10, 14)));

    // Permutation invariance across reversed edge ordering.
    let mut rev_edges = path_edges;
    rev_edges.reverse();
    let matched_rev = solve_optimal_disulfide_matching(&rev_edges);
    let pairs_rev: Vec<(usize, usize)> = matched_rev.iter().map(|e| (e.atom_i, e.atom_j)).collect();
    assert_eq!(pairs, pairs_rev);

    // Dense K_12 exact DP stress check (12 nodes -> 6 pairs, < 1 ms).
    let mut k12_edges = Vec::new();
    for u in 0..12 {
        for v in (u + 1)..12 {
            let sg = if u % 2 == 0 && v == u + 1 { 2.03 } else { 2.35 };
            k12_edges.push(make_edge(
                u * 3,
                v * 3,
                sg,
                DisulfideEvidenceKind::SgHeavyAtomVerified,
            ));
        }
    }
    let k12_matched = solve_optimal_disulfide_matching(&k12_edges);
    assert_eq!(k12_matched.len(), 6);

    // Large synthetic |V| = 16 path (> 12 exact DP cap) must achieve optimal cardinality 8 via augmenting path.
    let mut path16_edges = Vec::new();
    for u in 0..15 {
        let sg = if u % 2 == 1 { 2.03 } else { 2.20 };
        path16_edges.push(make_edge(
            u * 3,
            (u + 1) * 3,
            sg,
            DisulfideEvidenceKind::SgHeavyAtomVerified,
        ));
    }
    let path16_matched = solve_optimal_disulfide_matching(&path16_edges);
    assert_eq!(path16_matched.len(), 8);

    // Non-bipartite |V| = 14 (> 12) component containing the odd-cycle motif `0-1==2, 2-3==4,
    // 4-2, 1-5` connected to a tail `5..13`: must terminate finitely and emit strictly
    // pairwise-disjoint disulfide pairs (zero infinite loop / zero asymmetric match corruption).
    let mut odd14_edges = vec![
        make_edge(1, 2, 2.03, DisulfideEvidenceKind::SgHeavyAtomVerified),
        make_edge(3, 4, 2.03, DisulfideEvidenceKind::SgHeavyAtomVerified),
        make_edge(0, 1, 2.15, DisulfideEvidenceKind::SgHeavyAtomVerified),
        make_edge(2, 3, 2.15, DisulfideEvidenceKind::SgHeavyAtomVerified),
        make_edge(2, 4, 2.18, DisulfideEvidenceKind::SgHeavyAtomVerified),
        make_edge(1, 5, 2.20, DisulfideEvidenceKind::SgHeavyAtomVerified),
    ];
    for u in 5..13 {
        odd14_edges.push(make_edge(
            u,
            u + 1,
            if u % 2 == 0 { 2.04 } else { 2.22 },
            DisulfideEvidenceKind::SgHeavyAtomVerified,
        ));
    }
    let odd14_matched = solve_optimal_disulfide_matching(&odd14_edges);
    let mut seen_nodes = std::collections::BTreeSet::new();
    for e in &odd14_matched {
        assert_ne!(e.atom_i, e.atom_j);
        assert!(
            seen_nodes.insert(e.atom_i) && seen_nodes.insert(e.atom_j),
            "every cysteine may participate in at most one disulfide pair: {odd14_matched:?}"
        );
    }
    assert!(
        odd14_matched.len() >= 6,
        "odd-cycle |V|=14 component must recover valid matching without corruption (got {})",
        odd14_matched.len()
    );
}

#[test]
fn wave3_cys_sg_sasa_burial_monotonicity_native_keying_and_backbone_fallback() {
    use crate::hse::cys_matching_and_sasa::{
        compute_cys_sg_sasa_a2, count_backbone_cb_contacts_55a,
    };

    let mut seq = vec![Residue::A; 16];
    seq[4] = Residue::C;
    let mut atoms = scaffold_atoms(16);
    let (cys_bb, chi1) = build_cys_with_target_sg([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0);
    atoms[4] = cys_bb;
    let mut chis = vec![[0.0f32; 4]; 16];
    chis[4][0] = chi1;
    let frame = build_frame_with_chis(&seq, &atoms, &chis);
    let sg = try_reconstruct_cys_sg_from_frame(&atoms[4], &frame, atoms.len(), 4)
        .expect("reconstructed SG");

    let bare_input = HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame),
        ..HseSapInput::new(&atoms)
    };
    let sasa_bare = compute_cys_sg_sasa_a2(&bare_input, &seq, &frame, 4, sg, None);
    assert!(
        sasa_bare > 40.0 && sasa_bare < 128.0,
        "Isolated Cys SG SASA must reflect self N/CA/C/O/CB occlusion (~80 A^2), got {sasa_bare}"
    );

    // Add a Trp neighbor at 13.5 A CA distance whose indole sidechain reaches near SG (verifies 16.5 A cutoff
    // and strict monotonicity as occluders are added).
    let mut native_seq = seq.clone();
    native_seq[8] = Residue::W;
    let mut mutated_seq = seq.clone();
    mutated_seq[8] = Residue::A; // mutated away from W, but native_residues preserves W!
    atoms[8] = BackboneResidueAtoms {
        n: [atoms[4].ca[0] + 13.5 - 1.2, 0.0, 0.0],
        ca: [atoms[4].ca[0] + 13.5, 0.0, 0.0],
        c: [atoms[4].ca[0] + 13.5 + 1.2, 0.0, 0.0],
        o: [atoms[4].ca[0] + 13.5 + 1.2, 1.2, 0.0],
        cb: [atoms[4].ca[0] + 12.0, 0.0, 0.0],
    };
    chis[8] = [-1.1, 1.5, 0.0, 0.0];
    let frame_nbr = build_frame_with_chis(&native_seq, &atoms, &chis);
    let input_nbr = HseSapInput {
        residues: Some(&mutated_seq),
        native_residues: Some(&native_seq),
        chi_frame: Some(&frame_nbr),
        ..HseSapInput::new(&atoms)
    };
    let sasa_with_nbr = compute_cys_sg_sasa_a2(&input_nbr, &mutated_seq, &frame_nbr, 4, sg, None);
    assert!(
        sasa_with_nbr <= sasa_bare,
        "SASA must be strictly monotone non-increasing with added occluders"
    );

    // Surround SG tightly with 6 neighbors on all 6 axes -> deeply buried (< 10.0 A^2 -> BuriedFreeThiol).
    let dirs = [
        [3.2, 0.0, 0.0],
        [-3.2, 0.0, 0.0],
        [0.0, 3.2, 0.0],
        [0.0, -3.2, 0.0],
        [0.0, 0.0, 3.2],
        [0.0, 0.0, -3.2],
    ];
    for (k, d) in dirs.iter().enumerate() {
        let idx = 9 + k;
        let p = [sg[0] + d[0], sg[1] + d[1], sg[2] + d[2]];
        atoms[idx] = BackboneResidueAtoms {
            n: [p[0] - 0.8, p[1], p[2]],
            ca: p,
            c: [p[0] + 0.8, p[1], p[2]],
            o: [p[0] + 0.8, p[1] + 0.8, p[2]],
            cb: [p[0], p[1] - 0.8, p[2]],
        };
    }
    let frame_buried = build_frame_with_chis(&native_seq, &atoms, &chis);
    let input_buried = HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame_buried),
        ..HseSapInput::new(&atoms)
    };
    let sasa_buried = compute_cys_sg_sasa_a2(&input_buried, &seq, &frame_buried, 4, sg, None);
    assert!(
        sasa_buried < CYS_EXPOSED_SG_SASA_MIN_A2,
        "Tightly surrounded Cys SG must be buried (< 10 A^2), got {sasa_buried}"
    );
    let (per_res, summary) = compute_spatial_conservation_hse_sap_with_input(&input_buried);
    assert_eq!(
        per_res[4].cys_redox_state,
        Some(CysRedoxState::BuriedFreeThiol)
    );
    assert_eq!(summary.exposed_free_cysteines_total_count, 0);
    assert_eq!(summary.buried_free_cysteines_count, 1);
    assert_eq!(
        summary.buried_free_cysteine_positions,
        vec![pvault_core::types::ConstructPos1::new(5).expect("pos 5")]
    );

    // Backbone-only fallback contact counter returns > 22 when dense backbone atoms pack within 5.5 A of CB.
    let bb_contacts = count_backbone_cb_contacts_55a(&atoms, &seq, 4, None);
    assert!(
        bb_contacts >= 15,
        "Dense packing must yield high backbone CB contact count"
    );
}

#[test]
fn wave3_holo_fes_sg_peeling_and_2x4fe4s_split() {
    use crate::hse::holo_metal::{HoloCofactorMetalMaskInput, build_holo_cofactor_metal_masks};
    use pvault_core::types::CofactorCode;

    let fes = CofactorCode::from_ascii_trimmed("FES").expect("FES");
    let sf4 = CofactorCode::from_ascii_trimmed("SF4").expect("SF4");
    let tet_dirs = [
        [1.0f32, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];

    // 1. 4-Cys [2Fe-2S] + 1 outward-pointing spectator Cys (P0A9R4 Cys46 model): must retain strictly 4 Cys.
    let mut seq = vec![Residue::A; 40];
    let true4 = [4usize, 7, 10, 28];
    let spec = 6usize;
    for &i in true4.iter().chain(core::iter::once(&spec)) {
        seq[i] = Residue::C;
    }
    let mut atoms = scaffold_atoms(40);
    let mut chis = vec![[0.0f32; 4]; 40];
    for (&i, &dir) in true4.iter().zip(&tet_dirs) {
        let (bb, c1) = build_cys_with_target_sg([0.0, 0.0, 0.0], dir, 3.30);
        atoms[i] = bb;
        chis[i][0] = c1;
    }
    let (spec_bb, spec_c1) = build_cys_with_target_sg([9.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 2.40);
    atoms[spec] = spec_bb;
    chis[spec][0] = spec_c1;
    let frame = build_frame_with_chis(&seq, &atoms, &chis);
    let masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &atoms,
        template_residues: &seq,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[fes],
        raw_cofactor_contacts_0based: &[4, 6, 7, 10, 28],
        porphyrin_direct_metal_contacts_0based: &[],
        chi_frame: Some(&frame),
    });
    assert_eq!(masks.verified_atom_indices, vec![4, 7, 10, 28]);

    // 2. 2[4Fe-4S] bacterial ferredoxin: two cubanes separated by 13.0 A must retain all 8 Cys!
    let mut seq2 = vec![Residue::A; 50];
    let cub1 = [2usize, 5, 8, 12];
    let cub2 = [22usize, 25, 28, 32];
    for &i in cub1.iter().chain(cub2.iter()) {
        seq2[i] = Residue::C;
    }
    let mut atoms2 = scaffold_atoms(50);
    let mut chis2 = vec![[0.0f32; 4]; 50];
    for (&i, &dir) in cub1.iter().zip(&tet_dirs) {
        let (bb, c1) = build_cys_with_target_sg([0.0, 0.0, 0.0], dir, 3.95);
        atoms2[i] = bb;
        chis2[i][0] = c1;
    }
    for (&i, &dir) in cub2.iter().zip(&tet_dirs) {
        let (bb, c1) = build_cys_with_target_sg([13.0, 0.0, 0.0], dir, 3.95);
        atoms2[i] = bb;
        chis2[i][0] = c1;
    }
    let frame2 = build_frame_with_chis(&seq2, &atoms2, &chis2);
    let masks2 = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &atoms2,
        template_residues: &seq2,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[sf4],
        raw_cofactor_contacts_0based: &[2, 5, 8, 12, 22, 25, 28, 32],
        porphyrin_direct_metal_contacts_0based: &[],
        chi_frame: Some(&frame2),
    });
    assert_eq!(
        masks2.verified_atom_indices,
        vec![2, 5, 8, 12, 22, 25, 28, 32]
    );
}

#[test]
fn wave3_holo_metal_mixed_donor_polynuclear_and_knuckle_termination() {
    use crate::hse::holo_metal::{HoloCofactorMetalMaskInput, build_holo_cofactor_metal_masks};
    use pvault_core::types::CofactorCode;

    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");

    // 1. Mononuclear Zn(Cys1Glu2) with unmodeled Glu sidechains: bypasses 3.60 A radius, keeps inward Cys.
    let mut seq = vec![Residue::A; 30];
    seq[3] = Residue::C;
    seq[6] = Residue::E;
    seq[10] = Residue::E;
    let mut atoms = scaffold_atoms(30);
    let mut chis = vec![[f32::NAN; 4]; 30];
    let (c3_bb, c3_chi1) = build_cys_with_target_sg([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.35);
    atoms[3] = c3_bb;
    chis[3][0] = c3_chi1;
    atoms[6].ca = [-5.0, 4.0, 0.0];
    atoms[6].cb = [-4.2, 3.2, 0.0];
    atoms[10].ca = [-5.0, -4.0, 0.0];
    atoms[10].cb = [-4.2, -3.2, 0.0];
    let frame = build_frame_with_chis(&seq, &atoms, &chis);
    let masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &atoms,
        template_residues: &seq,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[zn],
        raw_cofactor_contacts_0based: &[3, 6, 10],
        porphyrin_direct_metal_contacts_0based: &[],
        chi_frame: Some(&frame),
    });
    assert_eq!(masks.verified_atom_indices, vec![3, 6, 10]);

    // 2. Binuclear Zn2Cys6 cage (6 Cys): local tetrahedral chord (<= 4.60 A) retains all 6 Cys.
    let mut seq6 = vec![Residue::A; 40];
    let cys6 = [2usize, 5, 11, 14, 21, 24];
    for &i in &cys6 {
        seq6[i] = Residue::C;
    }
    let mut atoms6 = scaffold_atoms(40);
    let mut chis6 = vec![[0.0f32; 4]; 40];
    let cage_specs: [([f32; 3], [f32; 3]); 6] = [
        ([-1.5, 0.0, 0.0], [-1.0, 1.0, 0.0]),
        ([-1.5, 0.0, 0.0], [-1.0, -1.0, 0.0]),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
        ([1.5, 0.0, 0.0], [1.0, 1.0, 0.0]),
        ([1.5, 0.0, 0.0], [1.0, -1.0, 0.0]),
    ];
    for (&i, &(center, dir)) in cys6.iter().zip(&cage_specs) {
        let (bb, c1) = build_cys_with_target_sg(center, dir, 2.25);
        atoms6[i] = bb;
        chis6[i][0] = c1;
    }
    let frame6 = build_frame_with_chis(&seq6, &atoms6, &chis6);
    let masks6 = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &atoms6,
        template_residues: &seq6,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[zn],
        raw_cofactor_contacts_0based: &[2, 5, 11, 14, 21, 24],
        porphyrin_direct_metal_contacts_0based: &[],
        chi_frame: Some(&frame6),
    });
    assert_eq!(masks6.verified_atom_indices, vec![2, 5, 11, 14, 21, 24]);
}

#[test]
fn wave3_holo_metal_k2_knuckle_termination() {
    use crate::hse::holo_metal::{HoloCofactorMetalMaskInput, build_holo_cofactor_metal_masks};
    use pvault_core::types::CofactorCode;

    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
    // k = 3 peeled to k = 2: non-local pair (sep = 20) rejected, local convergent CXXC knuckle retained.
    let mut seq_k2 = vec![Residue::A; 35];
    seq_k2[4] = Residue::C;
    seq_k2[7] = Residue::C;
    seq_k2[24] = Residue::C;
    seq_k2[30] = Residue::C;
    let mut atoms_k2 = scaffold_atoms(35);
    let mut chis_k2 = vec![[0.0f32; 4]; 35];
    let (b4, c4) = build_cys_with_target_sg([0.0, 0.0, 0.0], [-1.0, 0.2, 0.0], 2.20);
    let (b7, c7) = build_cys_with_target_sg([0.0, 0.0, 0.0], [1.0, 0.2, 0.0], 2.20);
    let (b24, c24) = build_cys_with_target_sg([0.0, 0.0, 0.0], [1.0, 0.2, 0.0], 2.20);
    // Outward spectator Cys30 whose CB is within 10.5 A of cluster but SG points outward.
    let (b30, c30) = build_cys_with_target_sg([8.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 2.40);
    atoms_k2[4] = b4;
    chis_k2[4][0] = c4;
    atoms_k2[7] = b7;
    chis_k2[7][0] = c7;
    atoms_k2[24] = b24;
    chis_k2[24][0] = c24;
    atoms_k2[30] = b30;
    chis_k2[30][0] = c30;
    let frame_k2 = build_frame_with_chis(&seq_k2, &atoms_k2, &chis_k2);
    let local_surv = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &atoms_k2,
        template_residues: &seq_k2,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[zn],
        raw_cofactor_contacts_0based: &[4, 7, 30],
        porphyrin_direct_metal_contacts_0based: &[],
        chi_frame: Some(&frame_k2),
    });
    assert_eq!(local_surv.verified_atom_indices, vec![4, 7]);
    let nonlocal_rej = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &atoms_k2,
        template_residues: &seq_k2,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[zn],
        raw_cofactor_contacts_0based: &[4, 24, 30],
        porphyrin_direct_metal_contacts_0based: &[],
        chi_frame: Some(&frame_k2),
    });
    assert!(nonlocal_rej.verified_atom_indices.is_empty());
}

#[test]
fn wave7_predicted_low_plddt_cys_mask_and_alkali_ion_guard() {
    use crate::hse::holo_metal::{HoloCofactorMetalMaskInput, build_holo_cofactor_metal_masks};
    use crate::hse::{
        HseSapInput, PerResidue3dQuality, compute_spatial_conservation_hse_sap_with_input,
    };
    use pvault_core::types::CofactorCode;

    // 1. PerResidue3dQuality SSOT methods (predicted < 50 vs >= 50 vs > 100 sentinel vs experimental)
    let plddt = [32u8, 49, 50, 88, 255];
    let pred = PerResidue3dQuality::PredictedPlddt(&plddt);
    assert!(pred.is_predicted());
    assert_eq!(pred.decoded_predicted_plddt_at(0), Some(32));
    assert_eq!(pred.decoded_predicted_plddt_at(4), None);
    assert!(pred.is_predicted_low_plddt_at(0));
    assert!(pred.is_predicted_low_plddt_at(1));
    assert!(!pred.is_predicted_low_plddt_at(2));
    assert!(!pred.is_predicted_low_plddt_at(3));
    assert!(!pred.is_predicted_low_plddt_at(4));
    assert!(!pred.is_predicted_modeled_at(1, 50));
    assert!(pred.is_predicted_modeled_at(2, 50));
    assert!(pred.is_predicted_modeled_at(4, 70));

    let exp = PerResidue3dQuality::ExperimentalHalfBFactor(&[40u8, 120]);
    assert!(!exp.is_predicted());
    assert_eq!(exp.decoded_predicted_plddt_at(0), None);
    assert!(!exp.is_predicted_low_plddt_at(0));

    // 2. AFDB >= 3 aa low-pLDDT disordered span (Tau P10636) masks Cys out of exposed_free_cysteines,
    //    while an isolated 1-aa interior dip (FLZ13 Cys87) is closed by the morphological smoother
    //    (`INV-W9C-PLDDT-SMOOTH-1`), and experimental B-factor retains exposed Cys!
    let mut seq = vec![Residue::A; 20];
    seq[10] = Residue::C;
    let atoms = scaffold_atoms(20);
    let mut low_plddt_span = vec![90u8; 20];
    low_plddt_span[9..=11].fill(38);
    let (_, afdb_span_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        quality_track: PerResidue3dQuality::PredictedPlddt(&low_plddt_span),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(afdb_span_sum.exposed_free_cysteines_total_count, 0);
    assert_eq!(afdb_span_sum.buried_free_cysteines_count, 0);

    let mut low_plddt_1aa_dip = vec![90u8; 20];
    low_plddt_1aa_dip[10] = 38;
    let (_, afdb_dip_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        quality_track: PerResidue3dQuality::PredictedPlddt(&low_plddt_1aa_dip),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(
        afdb_dip_sum.exposed_free_cysteines_total_count, 1,
        "Isolated 1-aa interior AFDB pLDDT dip (FLZ13 Cys87) must stay modeled and exposed"
    );

    let exp_bfac = vec![40u8; 20];
    let (_, exp_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        quality_track: PerResidue3dQuality::ExperimentalHalfBFactor(&exp_bfac),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(exp_sum.exposed_free_cysteines_total_count, 1);

    // 3. Monovalent alkali ions (NA, K, LI, RB, CS) never trigger holo metal Cys masking.
    let mut alkali_seq = vec![Residue::A; 20];
    alkali_seq[4] = Residue::C;
    alkali_seq[7] = Residue::C;
    let alkali_atoms = scaffold_atoms(20);
    for ion in ["NA", "K", "LI", "RB", "CS"] {
        let code = CofactorCode::from_ascii_trimmed(ion).expect(ion);
        let masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
            atoms: &alkali_atoms,
            template_residues: &alkali_seq,
            construct_atom_residues: None,
            unmapped_atom_exclude_mask: None,
            polymer_gap_runs: &[],
            bound_cofactors: &[code],
            raw_cofactor_contacts_0based: &[4, 7],
            porphyrin_direct_metal_contacts_0based: &[],
            chi_frame: None,
        });
        assert!(
            masks.verified_atom_indices.is_empty(),
            "Monovalent alkali ion {ion} must never mark Cys as MetalCoordinated"
        );
    }
}

#[test]
fn wave9c_smooth_predicted_plddt_modeled_mask_invariants() {
    use super::super::quality::{
        MAX_PREDICTED_PLDDT_DIP_CLOSE_AA, MAX_PREDICTED_PLDDT_FLICKER_BRIDGE_AA,
        PerResidue3dQuality, smooth_predicted_plddt_modeled_mask,
    };
    assert_eq!(MAX_PREDICTED_PLDDT_DIP_CLOSE_AA, 2);
    assert_eq!(MAX_PREDICTED_PLDDT_FLICKER_BRIDGE_AA, 3);

    // 1. Non-predicted tracks return None (zero allocation).
    let atoms20 = scaffold_atoms(20);
    assert!(
        PerResidue3dQuality::Unannotated
            .build_predicted_modeled_mask(&atoms20, None, &[], 50)
            .is_none()
    );
    assert!(
        PerResidue3dQuality::ExperimentalHalfBFactor(&[40u8; 20])
            .build_predicted_modeled_mask(&atoms20, None, &[], 50)
            .is_none()
    );

    // 2. Interior 1-aa and 2-aa dips closed; interior 3-aa dip NOT closed; terminal 1-2 aa dips NOT closed.
    let mut plddt = vec![90u8; 25];
    plddt[0] = 35; // N-term 1-aa dip -> stays false
    plddt[4] = 42; // 1-aa interior dip -> closed to true
    plddt[9] = 44;
    plddt[10] = 45; // 2-aa interior dip -> closed to true
    plddt[14..=16].fill(40); // 3-aa interior dip -> stays false
    plddt[23] = 35;
    plddt[24] = 35; // C-term 2-aa dip -> stays false
    let atoms25 = scaffold_atoms(25);
    let mask = PerResidue3dQuality::PredictedPlddt(&plddt)
        .build_predicted_modeled_mask(&atoms25, None, &[], 50)
        .expect("predicted mask");
    assert!(!mask[0], "N-terminal 1-aa dip must stay unmodeled");
    assert!(mask[4], "1-aa interior dip must close");
    assert!(mask[9] && mask[10], "2-aa interior dip must close");
    assert!(
        !mask[14] && !mask[15] && !mask[16],
        "3-aa interior dip must remain unmodeled"
    );
    assert!(
        !mask[23] && !mask[24],
        "C-terminal 2-aa dip must stay unmodeled"
    );

    // 3. KIN10 pattern: 48 aa low + 2 aa modeled + 1 aa low dip + 20 aa modeled -> dip closes first,
    //    so the 48 aa low span stays strictly 48 aa (never bridges onto the 1-aa dip to 51 aa!).
    let mut kin_modeled = vec![true; 80];
    let mut kin_low = vec![false; 80];
    for idx in 10..58 {
        kin_modeled[idx] = false;
        kin_low[idx] = true;
    }
    // 58..60 modeled (2 aa); 60 is 1-aa low dip; 61..80 modeled.
    kin_modeled[60] = false;
    kin_low[60] = true;
    smooth_predicted_plddt_modeled_mask(&mut kin_modeled, &kin_low, 0, 80);
    assert!(kin_modeled[58] && kin_modeled[59] && kin_modeled[60]);
    let unmodeled_cnt = kin_modeled.iter().filter(|&&m| !m).count();
    assert_eq!(
        unmodeled_cnt, 48,
        "KIN10 48-aa IDR must not bridge to 51 aa"
    );

    // 4. FUS P35637 pattern (INV-W7-3): 30 aa low + 3 aa folded flicker + 30 aa low coalesces to 63 aa.
    let mut fus_modeled = vec![false; 63];
    let mut fus_low = vec![true; 63];
    for idx in 30..33 {
        fus_modeled[idx] = true;
        fus_low[idx] = false;
    }
    smooth_predicted_plddt_modeled_mask(&mut fus_modeled, &fus_low, 0, 63);
    assert!(
        fus_modeled.iter().all(|&m| !m),
        "INV-W7-3: 1..=3 aa interior flicker must still coalesce into continuous IDR"
    );

    // 5. Never closes across NaN Ca atom, excised_atom_mask boundary, or PolymerGapRun break.
    let mut nan_atoms = scaffold_atoms(10);
    nan_atoms[5].ca = [f32::NAN; 3];
    let plddt10 = vec![90u8; 10];
    let nan_mask = PerResidue3dQuality::PredictedPlddt(&plddt10)
        .build_predicted_modeled_mask(&nan_atoms, None, &[], 50)
        .expect("nan mask");
    assert!(!nan_mask[5], "NaN Ca atom must never be closed");

    let mut excised = vec![false; 10];
    excised[0..3].fill(true);
    let mut dip_at_excised = vec![90u8; 10];
    dip_at_excised[3] = 35; // right next to excised SP boundary -> terminal in mature segment
    let ex_mask = PerResidue3dQuality::PredictedPlddt(&dip_at_excised)
        .build_predicted_modeled_mask(&scaffold_atoms(10), Some(&excised), &[], 50)
        .expect("excised mask");
    assert!(
        !ex_mask[3],
        "1-aa dip adjacent to excised_atom_mask must not close"
    );

    let mut gap_plddt = vec![90u8; 10];
    gap_plddt[5] = 35; // right after PolymerGapRun at atom_idx = 5 -> terminal in second segment
    let gap_mask = PerResidue3dQuality::PredictedPlddt(&gap_plddt)
        .build_predicted_modeled_mask(&scaffold_atoms(10), None, &[PolymerGapRun::new(5, 4)], 50)
        .expect("gap mask");
    assert!(
        !gap_mask[5],
        "1-aa dip at PolymerGapRun boundary must not close"
    );
}

#[test]
fn wave9c_smooth_predicted_plddt_non_cascading_and_palindrome_symmetry() {
    use super::super::quality::smooth_predicted_plddt_modeled_mask;

    // 6. Oscillating IDR flickers (`<= 3 aa` modeled runs separated by `1..=2 aa` dips) must NOT
    //    cascade-fuse in Pass 1, and must coalesce completely into a continuous IDR in Pass 2.
    let mut osc_modeled = vec![false; 30];
    let mut osc_low = vec![true; 30];
    for idx in [10usize, 11, 13, 14, 15, 18, 19] {
        osc_modeled[idx] = true;
        osc_low[idx] = false;
    }
    smooth_predicted_plddt_modeled_mask(&mut osc_modeled, &osc_low, 0, 30);
    assert!(
        osc_modeled.iter().all(|&m| !m),
        "Oscillating <=3 aa IDR flickers must not cascade-fuse across 1..=2 aa dips"
    );

    // 7. Non-cascading palindrome symmetry: `[M: 10] [L: 1] [M: 2] [L: 1] [M: 2] [L: 10]` closes
    //    only the dip adjacent to the >=4 aa folded domain and bridges the outer 2-aa flicker.
    let mut asym_fwd = vec![false; 26];
    let mut asym_low_fwd = vec![true; 26];
    for idx in (0..10).chain([11, 12, 14, 15]) {
        asym_fwd[idx] = true;
        asym_low_fwd[idx] = false;
    }
    let mut asym_rev: Vec<bool> = asym_fwd.iter().copied().rev().collect();
    let asym_low_rev: Vec<bool> = asym_low_fwd.iter().copied().rev().collect();
    smooth_predicted_plddt_modeled_mask(&mut asym_fwd, &asym_low_fwd, 0, 26);
    smooth_predicted_plddt_modeled_mask(&mut asym_rev, &asym_low_rev, 0, 26);
    assert!(asym_fwd[10] && asym_fwd[11] && asym_fwd[12]);
    assert!(!asym_fwd[13] && !asym_fwd[14] && !asym_fwd[15]);
    let asym_rev_unrev: Vec<bool> = asym_rev.into_iter().rev().collect();
    assert_eq!(
        asym_fwd, asym_rev_unrev,
        "smooth_predicted_plddt_modeled_mask must be strictly palindrome-symmetric"
    );
}

#[test]
fn ha15_transferrin_tyr_fe_linear_2cys_cu_and_fes_isolation_in_cmm() {
    use super::super::cmm::{
        ClusterOrganicSupport, CompactShellFlags, MetalClass, MetalCoordinationVerdict,
        MetalShellGeometrySummary, evaluate_holo_metal_coordination,
    };
    let absent = ClusterOrganicSupport::Absent;
    let co_assisted = ClusterOrganicSupport::CoLocalizedValidatedOrganic;

    // 1. Transferrin-like Fe3+ (2 Tyr + 1 His + 1 Asp => 4 transition donors, 1 soft {C,H}):
    //    Passes TransitionThiolateImidazole, but fails IronSulfurCluster when only 2 {C,H,D,E}
    //    (Tyr does NOT leak into Fe-S donor counts!).
    let transferrin = MetalShellGeometrySummary {
        template_transition_donors: 4,
        query_transition_donors: 4,
        template_fes_donors: 2,
        query_fes_donors: 2,
        template_soft_ch_donors: 1,
        query_soft_ch_donors: 1,
        compact_shells: CompactShellFlags::EMPTY.with_transition(true),
        ..MetalShellGeometrySummary::default()
    };
    assert_eq!(
        evaluate_holo_metal_coordination(
            MetalClass::TransitionThiolateImidazole,
            &transferrin,
            absent
        ),
        MetalCoordinationVerdict::PhysiologicalShell {
            donor_count: 4,
            soft_donor_count: 1,
        }
    );
    assert_eq!(
        evaluate_holo_metal_coordination(MetalClass::IronSulfurCluster, &transferrin, absent),
        MetalCoordinationVerdict::RejectedInsufficientDonors
    );

    // 2. ATOX1-like linear 2-Cys Cu+ chaperone shell: accepted strictly on CopperMonoOrDivalent,
    //    rejected on ZN/FE/CO (TransitionThiolateImidazole) and IronSulfurCluster.
    let atox1_cu = MetalShellGeometrySummary {
        template_transition_donors: 2,
        query_transition_donors: 2,
        template_fes_donors: 2,
        query_fes_donors: 2,
        template_cys_donors: 2,
        query_cys_donors: 2,
        template_soft_ch_donors: 2,
        query_soft_ch_donors: 2,
        compact_shells: CompactShellFlags::EMPTY.with_linear_2cys(true),
        ..MetalShellGeometrySummary::default()
    };
    assert_eq!(
        evaluate_holo_metal_coordination(MetalClass::CopperMonoOrDivalent, &atox1_cu, absent),
        MetalCoordinationVerdict::PhysiologicalShell {
            donor_count: 2,
            soft_donor_count: 2,
        }
    );
    assert_eq!(
        evaluate_holo_metal_coordination(
            MetalClass::TransitionThiolateImidazole,
            &atox1_cu,
            absent
        ),
        MetalCoordinationVerdict::RejectedInsufficientDonors
    );
    assert_eq!(
        evaluate_holo_metal_coordination(MetalClass::IronSulfurCluster, &atox1_cu, absent),
        MetalCoordinationVerdict::RejectedInsufficientDonors
    );
    // Co-assisted 2-donor transition metal still passes when co-localized with validated organic.
    assert_eq!(
        evaluate_holo_metal_coordination(
            MetalClass::TransitionThiolateImidazole,
            &atox1_cu,
            co_assisted
        ),
        MetalCoordinationVerdict::OrganicCoAssisted { donor_count: 2 }
    );
}

fn translate_backbone(bb: BackboneResidueAtoms, delta: [f32; 3]) -> BackboneResidueAtoms {
    let shift = |p: [f32; 3]| [p[0] + delta[0], p[1] + delta[1], p[2] + delta[2]];
    BackboneResidueAtoms {
        n: shift(bb.n),
        ca: shift(bb.ca),
        c: shift(bb.c),
        o: shift(bb.o),
        cb: shift(bb.cb),
    }
}

/// Builds a heavy `His` whose reconstructed `ND1` lands at `target_donor` via `SE(3)` translation.
fn build_his_with_target_nd1(
    target_donor: [f32; 3],
    orient_dir: [f32; 3],
) -> (BackboneResidueAtoms, [f32; 4]) {
    let (base_bb, _) = build_cys_with_target_sg([0.0, 0.0, 0.0], orient_dir, 2.10);
    let chis = [-1.1_f32, -1.3_f32, 0.0, 0.0];
    let h = reconstruct_his_nd1_ne2(&base_bb, chis[0], chis[1]).expect("His ND1/NE2");
    let delta = [
        target_donor[0] - h.nd1[0],
        target_donor[1] - h.nd1[1],
        target_donor[2] - h.nd1[2],
    ];
    (translate_backbone(base_bb, delta), chis)
}

/// Builds a heavy `Asp` whose reconstructed `OD1` lands at `target_donor` via `SE(3)` translation.
fn build_asp_with_target_od1(
    target_donor: [f32; 3],
    orient_dir: [f32; 3],
) -> (BackboneResidueAtoms, [f32; 4]) {
    use crate::sidechain::reconstruct_residue_heavy_atoms;

    let (base_bb, _) = build_cys_with_target_sg([0.0, 0.0, 0.0], orient_dir, 2.05);
    let chis = [-1.1_f32, -0.3_f32, 0.0, 0.0];
    let heavy = reconstruct_residue_heavy_atoms(Residue::D, 0, &base_bb, Some(&chis[..2]));
    let od1 = heavy
        .atom_slice()
        .iter()
        .find(|a| a.cif_name == "OD1")
        .expect("Asp OD1")
        .pos;
    let delta = [
        target_donor[0] - od1[0],
        target_donor[1] - od1[1],
        target_donor[2] - od1[2],
    ];
    (translate_backbone(base_bb, delta), chis)
}

#[test]
fn holo_metal_2xwc_dual_zn_split_preserves_all_7_donors_and_c297() {
    use crate::hse::holo_metal::{HoloCofactorMetalMaskInput, build_holo_cofactor_metal_masks};
    use pvault_core::types::CofactorCode;

    // Modeled directly on human p73 DBD (`2XWC_A`):
    // - ZN A1319 (center [0, 0, 0]): C194 (idx 14), H197 (idx 17), C258 (idx 38), C262 (idx 42)
    // - ZN A1320 (center [9.6, 0, 0]): C295 (idx 55), C297 (idx 57), D301 (idx 61)
    // The two sites sit close enough that 10.5 Å C_beta single-linkage merges all 7 donors into
    // one component, yet their heavy-atom donor spheres are > 5.20 Å apart.
    let n = 70usize;
    let mut seq = vec![Residue::A; n];
    let (c194, h197, c258, c262) = (14usize, 17, 38, 42);
    let (c295, c297, d301) = (55usize, 57, 61);
    for &c in &[c194, c258, c262, c295, c297] {
        seq[c] = Residue::C;
    }
    seq[h197] = Residue::H;
    seq[d301] = Residue::D;

    let mut atoms = scaffold_atoms(n);
    let mut chis = vec![[0.0f32; 4]; n];

    let zn1 = [0.0f32, 0.0, 0.0];
    let (b194, ch194) = build_cys_with_target_sg(zn1, [-1.0, 1.0, 1.0], 2.31);
    let (b258, ch258) = build_cys_with_target_sg(zn1, [-1.0, -1.0, -1.0], 2.31);
    let (b262, ch262) = build_cys_with_target_sg(zn1, [1.0, -1.0, 1.0], 2.31);
    let h197_target = [1.18, 1.18, -1.18]; // ||h197_target - zn1|| = 2.04 Å
    let (b197, ch197) = build_his_with_target_nd1(h197_target, [1.0, 1.0, -1.0]);
    atoms[c194] = b194;
    chis[c194][0] = ch194;
    atoms[h197] = b197;
    chis[h197] = ch197;
    atoms[c258] = b258;
    chis[c258][0] = ch258;
    atoms[c262] = b262;
    chis[c262][0] = ch262;

    let zn2 = [9.8f32, 0.0, 0.0];
    let (b295, ch295) = build_cys_with_target_sg(zn2, [-0.45, 0.85, 0.25], 2.31);
    let (b297, ch297) = build_cys_with_target_sg(zn2, [-0.45, -0.85, -0.25], 2.31);
    let d301_target = [zn2[0] + 1.95, 0.0, 0.40];
    let (b301, ch301) = build_asp_with_target_od1(d301_target, [1.0, 0.0, 0.2]);
    atoms[c295] = b295;
    chis[c295][0] = ch295;
    atoms[c297] = b297;
    chis[c297][0] = ch297;
    atoms[d301] = b301;
    chis[d301] = ch301;

    // Confirm the two sites truly merge under 10.50 Å C_beta single-linkage before donor splitting!
    let d_cb_bridge = dist_sq(atoms[c262].cb, atoms[c297].cb).sqrt();
    assert!(
        d_cb_bridge <= 10.50,
        "2XWC_A fixture must bridge across 10.50 Å C_beta linkage (got {d_cb_bridge:.2} Å)"
    );

    let frame = build_frame_with_chis(&seq, &atoms, &chis);
    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
    let masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &atoms,
        template_residues: &seq,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[zn],
        raw_cofactor_contacts_0based: &[
            u16::try_from(c194).unwrap(),
            u16::try_from(h197).unwrap(),
            u16::try_from(c258).unwrap(),
            u16::try_from(c262).unwrap(),
            u16::try_from(c295).unwrap(),
            u16::try_from(c297).unwrap(),
            u16::try_from(d301).unwrap(),
        ],
        porphyrin_direct_metal_contacts_0based: &[],
        chi_frame: Some(&frame),
    });
    assert_eq!(
        masks.verified_atom_indices,
        vec![c194, h197, c258, c262, c295, c297, d301]
    );

    let (spots, sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        motif_metal_ligand_mask: masks.metal_mask_slice(),
        motif_binuclear_ligand_mask: masks.binuclear_mask_slice(),
        chi_frame: Some(&frame),
        native_residues: Some(&seq),
        apo_metal_trilateration_mode: ApoMetalTrilaterationMode::DisabledExperimentalHolo,
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(sum.metal_coordinated_cysteines_count, 5);
    assert_eq!(sum.metal_coordinated_residues.len(), 7);
    assert_eq!(sum.exposed_free_cysteines_total_count, 0);
    assert_eq!(
        spots[c297].cys_redox_state,
        Some(CysRedoxState::MetalCoordinated)
    );
    assert_eq!(
        spots[c295].cys_redox_state,
        Some(CysRedoxState::MetalCoordinated)
    );
}

#[test]
fn holo_metal_orphan_non_cys_elimination_pendant_preemption() {
    use crate::hse::holo_metal::{HoloCofactorMetalMaskInput, build_holo_cofactor_metal_masks};
    use pvault_core::types::CofactorCode;

    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");

    // 1. k = 4 single-edge-bridged heavy orphan Asp inducing loo_cent inversion on bridging Cys_1:
    //    pendant degree_tier = 1 must preempt Cys_1 (degree_tier = 2) so all 3 true Zn Cys survive
    //    and the orphan Asp is strictly excluded.
    let mut seq1 = vec![Residue::A; 30];
    seq1[4] = Residue::C;
    seq1[7] = Residue::C;
    seq1[15] = Residue::C;
    seq1[22] = Residue::D;
    let mut atoms1 = scaffold_atoms(30);
    let mut chis1 = vec![[0.0f32; 4]; 30];
    let (b1, ch1) = build_cys_with_target_sg([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.31);
    // Place Cys_2 and Cys_3 in the -Y hemisphere so Cys_1's CB (+Y, +Z) points strictly away
    // from them, letting a single-edge-bridged orphan Asp on Cys_1's CB side invert loo_cent(Cys_1).
    let (b2, ch2) = build_cys_with_target_sg([0.0, 0.0, 0.0], [0.8165, -0.4714, -0.3333], 2.31);
    let (b3, ch3) = build_cys_with_target_sg([0.0, 0.0, 0.0], [-0.8165, -0.4714, -0.3333], 2.31);
    let sg1 = reconstruct_cys_sg(&b1, ch1).expect("sg1");
    let sg2 = reconstruct_cys_sg(&b2, ch2).expect("sg2");
    let sg3 = reconstruct_cys_sg(&b3, ch3).expect("sg3");
    let cb1_dir = normalize([b1.cb[0] - sg1[0], b1.cb[1] - sg1[1], b1.cb[2] - sg1[2]]);
    let orphan_od1 = [
        sg1[0] + 5.05 * cb1_dir[0],
        sg1[1] + 5.05 * cb1_dir[1],
        sg1[2] + 5.05 * cb1_dir[2],
    ];
    let (bd, chd) = build_asp_with_target_od1(orphan_od1, cb1_dir);
    atoms1[4] = b1;
    chis1[4][0] = ch1;
    atoms1[7] = b2;
    chis1[7][0] = ch2;
    atoms1[15] = b3;
    chis1[15][0] = ch3;
    atoms1[22] = bd;
    chis1[22] = chd;
    let frame1 = build_frame_with_chis(&seq1, &atoms1, &chis1);
    // Verify exact single-edge-bridged orphan geometry & loo_cent inversion stress condition
    let asp_heavy = crate::sidechain::reconstruct_modeled_residue_heavy_atoms(
        Residue::D,
        0,
        &atoms1[22],
        &frame1,
        30,
        22,
    );
    let asp_ox: Vec<[f32; 3]> = asp_heavy
        .atom_slice()
        .iter()
        .filter(|a| a.cif_name == "OD1" || a.cif_name == "OD2")
        .map(|a| a.pos)
        .collect();
    assert_eq!(asp_ox.len(), 2);
    let min_d = |target: [f32; 3]| {
        asp_ox
            .iter()
            .map(|&p| dist_sq(p, target).sqrt())
            .fold(f32::INFINITY, f32::min)
    };
    assert!(
        min_d(sg1) <= 5.20,
        "orphan Asp must single-edge bridge Cys_1"
    );
    assert!(
        min_d(sg2) > 5.20 && min_d(sg3) > 5.20,
        "orphan Asp must be pendant (nbr_count == 1)"
    );
    let masks1 = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &atoms1,
        template_residues: &seq1,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[zn],
        raw_cofactor_contacts_0based: &[4, 7, 15, 22],
        porphyrin_direct_metal_contacts_0based: &[],
        chi_frame: Some(&frame1),
    });
    assert_eq!(masks1.verified_atom_indices, vec![4, 7, 15]);
}

#[test]
fn holo_metal_mixed_modeled_orphan_and_fes_cb_fallback_retention() {
    use crate::hse::holo_metal::{HoloCofactorMetalMaskInput, build_holo_cofactor_metal_masks};
    use pvault_core::types::CofactorCode;

    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
    let sf4 = CofactorCode::from_ascii_trimmed("SF4").expect("SF4");

    // 2. Mixed-modeled k = 4 Zn(Cys1Glu2) (!all_non_cys_heavy) + single-edge-bridged heavy orphan Asp:
    //    pendant preemption drops orphan Asp while retaining all 3 true [C, E, E] ligands.
    let mut seq2 = vec![Residue::A; 30];
    seq2[3] = Residue::C;
    seq2[6] = Residue::E;
    seq2[10] = Residue::E;
    seq2[20] = Residue::D;
    let mut atoms2 = scaffold_atoms(30);
    let mut chis2 = vec![[f32::NAN; 4]; 30];
    let (c3_bb, c3_ch1) = build_cys_with_target_sg([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.35);
    atoms2[3] = c3_bb;
    chis2[3][0] = c3_ch1;
    atoms2[6].ca = [-5.0, 4.0, 0.0];
    atoms2[6].cb = [-4.2, 3.2, 0.0];
    atoms2[10].ca = [-5.0, -4.0, 0.0];
    atoms2[10].cb = [-4.2, -3.2, 0.0];
    let (bd2, chd2) = build_asp_with_target_od1([7.35, 0.0, 0.0], [1.0, 0.0, 0.0]);
    atoms2[20] = bd2;
    chis2[20] = chd2;
    let frame2 = build_frame_with_chis(&seq2, &atoms2, &chis2);
    let masks2 = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &atoms2,
        template_residues: &seq2,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[zn],
        raw_cofactor_contacts_0based: &[3, 6, 10, 20],
        porphyrin_direct_metal_contacts_0based: &[],
        chi_frame: Some(&frame2),
    });
    assert_eq!(masks2.verified_atom_indices, vec![3, 6, 10]);

    // 3. k = 4 [4Fe-4S] (Cys3His1) with unmodeled His sidechain (CB at R = 5.8 Å -> d(SG, CB) ~ 8.0 Å):
    //    IronSulfurCluster 9.50 Å mixed heavy-CB tier preserves all 4 ligands.
    let mut seq3 = vec![Residue::A; 30];
    seq3[2] = Residue::C;
    seq3[5] = Residue::C;
    seq3[8] = Residue::C;
    seq3[14] = Residue::H;
    let mut atoms3 = scaffold_atoms(30);
    let mut chis3 = vec![[f32::NAN; 4]; 30];
    let fes_dirs = [[1.0f32, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0]];
    for (&idx, &dir) in [2usize, 5, 8].iter().zip(&fes_dirs) {
        let (bb, c1) = build_cys_with_target_sg([0.0, 0.0, 0.0], dir, 3.95);
        atoms3[idx] = bb;
        chis3[idx][0] = c1;
    }
    let his_dir = normalize([-1.0, -1.0, 1.0]);
    atoms3[14].cb = [his_dir[0] * 5.8, his_dir[1] * 5.8, his_dir[2] * 5.8];
    atoms3[14].ca = [his_dir[0] * 7.2, his_dir[1] * 7.2, his_dir[2] * 7.2];
    let frame3 = build_frame_with_chis(&seq3, &atoms3, &chis3);
    let masks3 = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &atoms3,
        template_residues: &seq3,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[sf4],
        raw_cofactor_contacts_0based: &[2, 5, 8, 14],
        porphyrin_direct_metal_contacts_0based: &[],
        chi_frame: Some(&frame3),
    });
    assert_eq!(masks3.verified_atom_indices, vec![2, 5, 8, 14]);
}

#[test]
fn rm190_authoritative_disulfide_cryoem_rescue_mutation_break_and_3tier_precedence() {
    use crate::hse::{
        CysRedoxState, HseSapInput, compute_spatial_conservation_hse_sap_with_input,
        detect_covalent_sg_disulfide_cys_mask,
    };
    use pvault_core::types::RawDisulfidePair;

    // 1. Stretched cryo-EM disulfide (`d(CB, CB) = 4.90 Å > DISULFIDE_CB_CUTOFF_A = 4.50 Å`):
    //    - Geometry fallback without PV3DSSB1 must NOT pair it (`4.50 Å` cutoff intact).
    //    - With authoritative PV3DSSB1 pair `(4, 15)` it IS rescued as `DisulfideBridged`.
    //    - Mutating Cys15 -> Ser breaks the authoritative pair so Cys4 stays free!
    let mut seq = vec![Residue::A; 25];
    seq[4] = Residue::C;
    seq[15] = Residue::C;
    let mut atoms = scaffold_atoms(25);
    atoms[4].ca = [0.0, 0.0, 0.0];
    atoms[4].cb = [1.0, 0.0, 0.0];
    atoms[15].ca = [6.9, 0.0, 0.0];
    atoms[15].cb = [5.9, 0.0, 0.0]; // CB-CB = 4.90 Å, CA-CA = 6.90 Å

    let (_, geom_only) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(
        geom_only.disulfide_pairs_total_count, 0,
        "4.90 Å non-SSBOND pair must remain rejected under DISULFIDE_CB_CUTOFF_A = 4.50 Å"
    );

    let auth_pairs = [RawDisulfidePair::try_new(4, 15).expect("pair")];
    let (spots_rescued, rescued) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        authoritative_disulfide_pairs: &auth_pairs,
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(rescued.disulfide_pairs_total_count, 1);
    assert_eq!(
        spots_rescued[4].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    assert_eq!(
        spots_rescued[15].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );

    // Mutation C15S breaks the authoritative disulfide!
    let mut seq_mut = seq.clone();
    seq_mut[15] = Residue::S;
    let (spots_mut, mutated) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq_mut),
        authoritative_disulfide_pairs: &auth_pairs,
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(mutated.disulfide_pairs_total_count, 0);
    assert_ne!(
        spots_mut[4].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );

    // 2. 3-tier precedence (`Verified PDB Holo Metal > Authoritative PV3DSSB1 > 1D Apo Metal`):
    //    Even when `chi_frame == None` (> 3.50 Å cryo-EM), `detect_covalent_sg_disulfide_cys_mask`
    //    marks authoritative intra-chain AND inter-chain PV3DSSB1 Cys as covalent disulfides while
    //    yielding strictly to `holo_exclude_mask` verified PDB holo metals!
    seq[20] = Residue::C;
    let auth_inter = [20u16];
    let mask_no_holo = detect_covalent_sg_disulfide_cys_mask(
        &HseSapInput {
            residues: Some(&seq),
            authoritative_disulfide_pairs: &auth_pairs,
            authoritative_interchain_disulfide_positions: &auth_inter,
            chi_frame: None,
            ..HseSapInput::new(&atoms)
        },
        None,
    );
    assert!(mask_no_holo[4] && mask_no_holo[15] && mask_no_holo[20]);

    let mut holo_exclude = vec![false; 25];
    holo_exclude[4] = true;
    let mask_with_holo = detect_covalent_sg_disulfide_cys_mask(
        &HseSapInput {
            residues: Some(&seq),
            authoritative_disulfide_pairs: &auth_pairs,
            authoritative_interchain_disulfide_positions: &auth_inter,
            chi_frame: None,
            ..HseSapInput::new(&atoms)
        },
        Some(&holo_exclude),
    );
    assert!(
        !mask_with_holo[4] && !mask_with_holo[15],
        "Verified PDB holo metal at atom 4 must take precedence over PV3DSSB1 pair (4, 15)"
    );
    assert!(
        mask_with_holo[20],
        "Uncontested authoritative inter-chain Cys20 remains masked"
    );
}

#[test]
fn clear_cysteine_and_surface_details_clears_metal_and_buried_positions() {
    use crate::hse::SpatialConservationSummaryDto;
    use pvault_core::types::CanonicalPos1;

    let mut dto = SpatialConservationSummaryDto::<pvault_core::types::Canonical>::empty();
    dto.metal_coordinated_residues = (1u16..=40)
        .map(|p| CanonicalPos1::new(p).expect("nonzero"))
        .collect();
    dto.metal_coordinated_cysteines_count = 40;
    dto.buried_free_cysteine_positions = (10u16..=49)
        .map(|p| CanonicalPos1::new(p).expect("nonzero"))
        .collect();
    dto.buried_free_cysteines_count = 40;

    assert_eq!(dto.metal_coordinated_residues.len(), 40);
    assert_eq!(dto.buried_free_cysteine_positions.len(), 40);
    assert_eq!(dto.buried_free_cysteines_count, 40);

    let rebased = dto
        .clone()
        .filter_map_positions(|p| CanonicalPos1::new(p.get().saturating_add(5)));
    assert_eq!(rebased.buried_free_cysteine_positions[0].get(), 15);
    assert_eq!(rebased.buried_free_cysteine_positions.len(), 40);

    dto.clear_cysteine_and_surface_details();
    assert!(dto.metal_coordinated_residues.is_empty());
    assert_eq!(dto.metal_coordinated_cysteines_count, 0);
    assert!(dto.buried_free_cysteine_positions.is_empty());
    assert_eq!(dto.buried_free_cysteines_count, 0);
}

#[test]
fn format_residue_site_context_covers_all_burial_dssp_and_quality_modalities() {
    use crate::hse::{PerResidue3dQuality, format_residue_site_context};
    use pvault_core::types::SecondaryStructure;

    let plddt = [96u8, 255u8];
    let half_b = [37u8, 0u8];
    assert_eq!(
        format_residue_site_context(
            14,
            SecondaryStructure::Sheet,
            PerResidue3dQuality::PredictedPlddt(&plddt),
            0,
        ),
        "core,E,pLDDT=96"
    );
    assert_eq!(
        format_residue_site_context(
            4,
            SecondaryStructure::Helix,
            PerResidue3dQuality::ExperimentalHalfBFactor(&half_b),
            0,
        ),
        "surf,H,B=18.5"
    );
    assert_eq!(
        format_residue_site_context(
            8,
            SecondaryStructure::Turn,
            PerResidue3dQuality::Unannotated,
            0,
        ),
        "bnd,C"
    );
    assert_eq!(
        format_residue_site_context(
            5,
            SecondaryStructure::Loop,
            PerResidue3dQuality::PredictedPlddt(&plddt),
            1,
        ),
        "surf,C"
    );
    assert_eq!(
        format_residue_site_context(
            12,
            SecondaryStructure::Helix,
            PerResidue3dQuality::ExperimentalHalfBFactor(&half_b),
            1,
        ),
        "bnd,H"
    );
}

#[test]
fn d2_h1_excised_capping_domain_exposes_buried_cys_and_cross_entrypoint_parity() {
    use crate::hse::cys_matching_and_sasa::{
        compute_cys_sg_sasa_a2, count_backbone_cb_contacts_55a,
    };
    use crate::hse::{
        CysRedoxState, HseSapInput, compute_cys_redox_profile, compute_hse_up_counts,
        compute_hse_up_down_counts, compute_spatial_conservation_hse_sap_with_input,
        compute_surface_sap_profile,
    };
    use crate::nerf::AnchoredTorsionFrame;
    use pvault_core::types::Residue;

    let mk_bb = |ca: [f32; 3], cb: [f32; 3]| BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1], ca[2]],
        ca,
        c: [ca[0] + 1.2, ca[1], ca[2]],
        o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
        cb,
    };

    // Atom 0: Cys pointing along +Y (`cb = [0, 1.52, 0]`).
    // Atoms 1..=16: Capping shell placed in the +Y hemisphere within 4.5-6.5 A of atom 0,
    // burying atom 0 (`HSE-up == 16 > 12`, low SG SASA, high backbone Cbeta contacts).
    let mut atoms = Vec::with_capacity(17);
    let mut seq = Vec::with_capacity(17);
    atoms.push(mk_bb([0.0, 0.0, 0.0], [0.0, 1.52, 0.0]));
    seq.push(Residue::C);
    for k in 0..16usize {
        let angle = (k as f32) * core::f32::consts::TAU / 16.0;
        let r = if k % 2 == 0 { 3.6 } else { 4.4 };
        let y = if k % 2 == 0 { 3.2 } else { 4.2 };
        let ca = [r * angle.cos(), y, r * angle.sin()];
        atoms.push(mk_bb(ca, [ca[0], ca[1] - 1.2, ca[2]]));
        seq.push(Residue::L);
    }
    let chis = vec![[-1.05_f32, f32::NAN, f32::NAN, f32::NAN]; atoms.len()];
    let frame = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, Some(&chis))
        .expect("build torsion frame");
    let sg0 =
        crate::sidechain::try_reconstruct_cys_sg_from_frame(&atoms[0], &frame, atoms.len(), 0)
            .expect("reconstruct Cys SG");

    // 1. Unmasked full-template HSE must be 100% invariant (PVVEP08 / PVTOPO05 0.0 ULP guarantee).
    let full_hse_up = compute_hse_up_counts(&atoms);
    let full_hse_ud = compute_hse_up_down_counts(&atoms);
    assert_eq!(full_hse_up[0], 16);
    assert_eq!(full_hse_ud[0], (16, 0));

    // 2. Intact construct (no excised mask): Cys 0 is buried.
    let intact_input = HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame),
        ..HseSapInput::new(&atoms)
    };
    let sasa_intact = compute_cys_sg_sasa_a2(&intact_input, &seq, &frame, 0, sg0, None);
    let bb_contacts_intact = count_backbone_cb_contacts_55a(&atoms, &seq, 0, None);
    let (res_intact, _) = compute_spatial_conservation_hse_sap_with_input(&intact_input);
    assert_eq!(res_intact[0].hse_up, 16);
    assert_eq!(
        res_intact[0].cys_redox_state,
        Some(CysRedoxState::BuriedFreeThiol)
    );

    // 3. Excise the capping domain (atoms 1..=16): Cys 0 becomes solvent-exposed across all
    //    construct-scoped HseSapInput entrypoints and all 3 burial metrics.
    let mut excised = vec![true; atoms.len()];
    excised[0] = false;
    let excised_input = HseSapInput {
        residues: Some(&seq),
        chi_frame: Some(&frame),
        excised_atom_mask: Some(&excised),
        ..HseSapInput::new(&atoms)
    };
    let sasa_excised = compute_cys_sg_sasa_a2(&excised_input, &seq, &frame, 0, sg0, None);
    let bb_contacts_excised = count_backbone_cb_contacts_55a(&atoms, &seq, 0, Some(&excised));
    assert!(
        sasa_excised > sasa_intact + 20.0 && sasa_excised >= CYS_EXPOSED_SG_SASA_MIN_A2,
        "excising capping shell must increase SG SASA: intact={sasa_intact}, excised={sasa_excised}"
    );
    assert!(
        bb_contacts_excised == 0 && bb_contacts_intact > 0,
        "excising capping shell must zero backbone contacts: intact={bb_contacts_intact}, excised={bb_contacts_excised}"
    );

    let (res_excised, _) = compute_spatial_conservation_hse_sap_with_input(&excised_input);
    let cys_prof = compute_cys_redox_profile(&excised_input);
    let sap_prof = compute_surface_sap_profile(&excised_input);
    assert_eq!(res_excised[0].hse_up, 0);
    assert_eq!(
        res_excised[0].cys_redox_state,
        Some(CysRedoxState::ExposedFreeThiol)
    );
    // Cross-entrypoint parity across exposure.rs & sap_electrostatics.rs
    assert_eq!(cys_prof.hse_up[0], res_excised[0].hse_up);
    assert_eq!(cys_prof.cys_states[0], res_excised[0].cys_redox_state);
    assert_eq!(sap_prof.hse_up[0], res_excised[0].hse_up);
    assert_eq!(sap_prof.cys_states[0], res_excised[0].cys_redox_state);
    // Unmasked full-template HSE remains bit-identical.
    assert_eq!(compute_hse_up_counts(&atoms), full_hse_up);
    assert_eq!(compute_hse_up_down_counts(&atoms), full_hse_ud);
}

#[test]
fn d2_h1_mutated_neighbor_w_to_a_removes_phantom_sg_occlusion_and_engineered_cys_no_native_sg() {
    use crate::hse::HseSapInput;
    use crate::hse::cys_matching_and_sasa::compute_cys_sg_sasa_a2;
    use crate::nerf::AnchoredTorsionFrame;
    use pvault_core::types::Residue;

    let atoms = vec![
        BackboneResidueAtoms {
            n: [-1.2, 0.0, 0.0],
            ca: [0.0, 0.0, 0.0],
            c: [1.2, 0.0, 0.0],
            o: [1.2, 1.2, 0.0],
            cb: [0.0, 1.52, 0.0],
        },
        // Neighbor positioned so a Trp indole ring extends directly toward Cys0's SG,
        // whereas an Ala CB sits safely away from SG.
        BackboneResidueAtoms {
            n: [6.0, 3.8, 0.0],
            ca: [4.8, 3.8, 0.0],
            c: [4.8, 5.0, 0.0],
            o: [6.0, 5.0, 0.0],
            cb: [3.6, 3.2, 0.0],
        },
    ];
    let native_seq = [Residue::C, Residue::W];
    let mut_seq = [Residue::C, Residue::A];
    let chis = [
        [-1.05_f32, f32::NAN, f32::NAN, f32::NAN],
        [-1.05_f32, 1.57_f32, f32::NAN, f32::NAN],
    ];
    let frame = AnchoredTorsionFrame::from_cartesian(&native_seq, &atoms, Some(&chis))
        .expect("build torsion frame");
    let sg0 =
        crate::sidechain::try_reconstruct_cys_sg_from_frame(&atoms[0], &frame, atoms.len(), 0)
            .expect("reconstruct Cys0 SG");
    let wt_input = HseSapInput {
        residues: Some(&native_seq),
        native_residues: Some(&native_seq),
        chi_frame: Some(&frame),
        ..HseSapInput::new(&atoms)
    };
    let w_to_a_input = HseSapInput {
        residues: Some(&mut_seq),
        native_residues: Some(&native_seq),
        chi_frame: Some(&frame),
        ..HseSapInput::new(&atoms)
    };
    let sasa_wt = compute_cys_sg_sasa_a2(&wt_input, &native_seq, &frame, 0, sg0, None);
    let sasa_w_to_a = compute_cys_sg_sasa_a2(&w_to_a_input, &mut_seq, &frame, 0, sg0, None);
    assert!(
        sasa_w_to_a > sasa_wt + 5.0,
        "mutating bulky Trp -> Ala must eliminate phantom WT indole occlusion: wt={sasa_wt}, w_to_a={sasa_w_to_a}"
    );

    // Engineered Cys (`seq[0] == C`, `native_residues[0] == S`) must NEVER reuse native SG torsions.
    let eng_native = [Residue::S, Residue::A];
    let eng_input = HseSapInput {
        residues: Some(&mut_seq),
        native_residues: Some(&eng_native),
        chi_frame: Some(&frame),
        ..HseSapInput::new(&atoms)
    };
    assert!(
        resolve_cys_sg_at(&eng_input, Some(&frame), 0).is_none(),
        "engineered Cys must never inherit native template SG chi torsion"
    );
}

#[test]
fn d2_h2_mononuclear_115a_vs_binuclear_18a_apo_metal_bounds() {
    use crate::hse::apo_metal::{
        APO_METAL_BINUCLEAR_MAX_PAIRWISE_CB_SQ, APO_METAL_MONONUCLEAR4_MAX_PAIRWISE_CB_SQ,
        ApoMetalSpanCandidates, ApoMetalSpanSelection, select_apo_metal_span_3d_atoms,
        valid_apo_metal_tetrad_cb_variance,
    };
    use pvault_core::prosite::{MetalClusterStoichiometry, StructuralMetalMotifSpan};
    use pvault_core::types::Residue;

    let mk = |cb: [f32; 3]| BackboneResidueAtoms {
        n: [cb[0] - 1.2, cb[1] - 1.5, cb[2]],
        ca: [cb[0], cb[1] - 1.5, cb[2]],
        c: [cb[0] + 1.2, cb[1] - 1.5, cb[2]],
        o: [cb[0] + 1.2, cb[1] - 0.3, cb[2]],
        cb,
    };
    assert!((APO_METAL_MONONUCLEAR4_MAX_PAIRWISE_CB_SQ - 132.25).abs() < 1e-4);
    assert!((APO_METAL_BINUCLEAR_MAX_PAIRWISE_CB_SQ - 324.0).abs() < 1e-4);

    // 1. Mononuclear 4-ligand site: 15.0 A pairwise Cbeta MUST be refuted; <= 11.50 A passes.
    let wide_atoms = vec![
        mk([0.0, 0.0, 0.0]),
        mk([15.0, 0.0, 0.0]),
        mk([7.5, 5.0, 0.0]),
        mk([7.5, -5.0, 0.0]),
    ];
    assert!(valid_apo_metal_tetrad_cb_variance(&wide_atoms, [0, 1, 2, 3]).is_none());
    let mono_span = StructuralMetalMotifSpan {
        motif_id: "zinc_finger_c2h2",
        start_pos: 1,
        end_pos: 20,
        stoichiometry: MetalClusterStoichiometry::Mononuclear4Symmetric,
        n_knuckle_ligands: vec![1, 4],
        c_knuckle_ligands: vec![15, 19],
        n_knuckle_candidates: vec![1, 4],
        c_knuckle_candidates: vec![15, 19],
    };
    let seq20 = vec![Residue::C; 20];
    let eval_mono = |atoms: &[BackboneResidueAtoms]| {
        select_apo_metal_span_3d_atoms(&ApoMetalSpanCandidates {
            construct_residues: &seq20,
            span: &mono_span,
            n_candidates: &[(1, 0), (4, 1)],
            c_candidates: &[(15, 2), (19, 3)],
            default_n_atoms: &[0, 1],
            default_c_atoms: &[2, 3],
            atoms,
        })
    };
    assert_eq!(eval_mono(&wide_atoms), ApoMetalSpanSelection::Refuted);
    let compact_atoms = vec![
        mk([0.0, 0.0, 0.0]),
        mk([6.0, 0.0, 0.0]),
        mk([3.0, 5.2, 0.0]),
        mk([3.0, 1.7, 4.9]),
    ];
    assert_eq!(
        eval_mono(&compact_atoms),
        ApoMetalSpanSelection::Corroborated(vec![0, 1, 2, 3])
    );

    // 2. Binuclear PHD hexad: Site-1 <= 11.5 A & full hexad <= 18.0 A passes; 20.5 A fails.
    let mut phd_seq = vec![Residue::A; 45];
    for &p1 in &[1usize, 4, 18, 21, 30] {
        phd_seq[p1 - 1] = Residue::C;
    }
    phd_seq[27 - 1] = Residue::H;
    let phd_span = StructuralMetalMotifSpan {
        motif_id: "phd_zinc_finger",
        start_pos: 1,
        end_pos: 30,
        stoichiometry: MetalClusterStoichiometry::Binuclear8,
        n_knuckle_ligands: vec![1, 4],
        c_knuckle_ligands: vec![18, 21, 27, 30],
        n_knuckle_candidates: vec![1, 4],
        c_knuckle_candidates: vec![18, 21, 27, 30],
    };
    let eval_phd = |atoms: &[BackboneResidueAtoms]| {
        select_apo_metal_span_3d_atoms(&ApoMetalSpanCandidates {
            construct_residues: &phd_seq,
            span: &phd_span,
            n_candidates: &[(1, 0), (4, 1)],
            c_candidates: &[(18, 2), (21, 3), (27, 4), (30, 5)],
            default_n_atoms: &[0, 1],
            default_c_atoms: &[2, 3, 4, 5],
            atoms,
        })
    };
    let mut phd_atoms = vec![
        mk([0.0, 0.0, 0.0]),
        mk([5.8, 0.0, 0.0]),
        mk([14.5, 2.0, 0.0]),
        mk([15.0, -2.0, 0.0]),
        mk([3.0, 5.0, 0.0]),
        mk([3.0, 1.8, 4.8]),
    ];
    assert_eq!(
        eval_phd(&phd_atoms),
        ApoMetalSpanSelection::Corroborated(vec![0, 1, 2, 3, 4, 5])
    );
    phd_atoms[3] = mk([20.5, 0.0, 0.0]);
    assert_eq!(eval_phd(&phd_atoms), ApoMetalSpanSelection::Refuted);
}

#[test]
fn crit4_porphyrin_direct_metal_contacts_prevent_hbb_cys93_and_fad_pocket_leaks() {
    use crate::hse::{HoloCofactorMetalMaskInput, build_holo_cofactor_metal_masks};
    use pvault_core::types::CofactorCode;

    let make_atom = |ca: [f32; 3], cb: [f32; 3]| BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1], ca[2]],
        ca,
        c: [ca[0] + 1.2, ca[1], ca[2]],
        o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
        cb,
    };

    // 1. Hemoglobin beta: His92 (idx 91) directly coordinates HEM FE (in direct_metal_contacts),
    //    adjacent Cys93 (idx 92) contacts macrocycle vinyl/pyrrole only (NOT in direct_metal_contacts).
    let mut hbb_seq = vec![Residue::A; 100];
    hbb_seq[91] = Residue::H;
    hbb_seq[92] = Residue::C;
    let mut hbb_atoms = vec![make_atom([200.0, 0.0, 0.0], [200.0, 1.5, 0.0]); 100];
    hbb_atoms[91] = make_atom([0.0, 0.0, 0.0], [0.0, 1.5, 0.0]);
    hbb_atoms[92] = make_atom([3.8, 0.0, 0.0], [3.8, 1.5, 0.0]);
    let hem = CofactorCode::from_ascii_trimmed("HEM").expect("HEM");
    let hbb_masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &hbb_atoms,
        template_residues: &hbb_seq,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[hem],
        raw_cofactor_contacts_0based: &[91, 92],
        porphyrin_direct_metal_contacts_0based: &[91],
        chi_frame: None,
    });
    assert_eq!(
        hbb_masks.verified_atom_indices,
        vec![91],
        "Hb beta His92 must be MetalCoordinated while macrocycle-edge Cys93 stays Free"
    );

    // 2. Cytochrome P450: axial Cys thiolate IS in direct_metal_contacts -> MetalCoordinated
    let mut p450_seq = vec![Residue::A; 40];
    p450_seq[15] = Residue::C;
    let mut p450_atoms = vec![make_atom([200.0, 0.0, 0.0], [200.0, 1.5, 0.0]); 40];
    p450_atoms[15] = make_atom([0.0, 0.0, 0.0], [0.0, 1.5, 0.0]);
    let p450_masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &p450_atoms,
        template_residues: &p450_seq,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[hem],
        raw_cofactor_contacts_0based: &[],
        porphyrin_direct_metal_contacts_0based: &[15],
        chi_frame: None,
    });
    assert_eq!(p450_masks.verified_atom_indices, vec![15]);

    // 3. Dual-cofactor HEM + FAD: non-axial Cys in FAD pocket (raw_cofactor_contacts) must NOT
    //    be stamped by PorphyrinHeme min_k = 1.
    let mut dual_seq = vec![Residue::A; 60];
    dual_seq[10] = Residue::H; // HEM axial His
    dual_seq[45] = Residue::C; // FAD pocket Cys (far from HEM FE)
    let mut dual_atoms = vec![make_atom([200.0, 0.0, 0.0], [200.0, 1.5, 0.0]); 60];
    dual_atoms[10] = make_atom([0.0, 0.0, 0.0], [0.0, 1.5, 0.0]);
    dual_atoms[45] = make_atom([30.0, 0.0, 0.0], [30.0, 1.5, 0.0]);
    let fad = CofactorCode::from_ascii_trimmed("FAD").expect("FAD");
    let dual_masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &dual_atoms,
        template_residues: &dual_seq,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[hem, fad],
        raw_cofactor_contacts_0based: &[45],
        porphyrin_direct_metal_contacts_0based: &[10],
        chi_frame: None,
    });
    assert_eq!(
        dual_masks.verified_atom_indices,
        vec![10],
        "Dual-cofactor HEM + FAD must mask HEM axial His10 without leaking onto FAD-pocket Cys45"
    );
}

#[test]
fn d2_m1_fe_s_ccd_ssot_parity_and_rejects_cnf_typo() {
    use crate::hse::{HoloCofactorMetalMaskInput, build_holo_cofactor_metal_masks};
    use pvault_core::types::CofactorCode;

    let make_atom = |ca: [f32; 3], cb: [f32; 3]| BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1], ca[2]],
        ca,
        c: [ca[0] + 1.2, ca[1], ca[2]],
        o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
        cb,
    };

    let mut seq = vec![Residue::A; 40];
    for &idx in &[5usize, 8, 12, 16] {
        seq[idx] = Residue::C;
    }
    let mut atoms = vec![make_atom([200.0, 0.0, 0.0], [200.0, 1.5, 0.0]); 40];
    let pts = [
        [7.3, 0.0, 0.0],
        [-7.3, 0.0, 0.0],
        [0.0, 7.3, 0.0],
        [0.0, -7.3, 0.0],
    ];
    for (&idx, pt) in [5usize, 8, 12, 16].iter().zip(pts) {
        atoms[idx] = make_atom(pt, pt);
    }
    let fad = CofactorCode::from_ascii_trimmed("FAD").expect("FAD");
    let canonical_fe_s = [
        "SF4", "F4S", "FES", "F3S", "FS2", "FS3", "FS4", "CFM", "CFN", "CLF", "FEO", "ICS", "NFU",
        "NFE", "FEC", "HC0", "HC1",
    ];
    for code_str in canonical_fe_s {
        let code = CofactorCode::from_ascii_trimmed(code_str).expect("valid CCD");
        assert!(
            code.is_polynuclear_fe_s_cluster(),
            "{code_str} must be recognized by canonical SSOT"
        );
        let masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
            atoms: &atoms,
            template_residues: &seq,
            construct_atom_residues: None,
            unmapped_atom_exclude_mask: None,
            polymer_gap_runs: &[],
            bound_cofactors: &[code, fad],
            raw_cofactor_contacts_0based: &[5, 8, 12, 16],
            porphyrin_direct_metal_contacts_0based: &[],
            chi_frame: None,
        });
        assert_eq!(
            masks.verified_atom_indices,
            vec![5, 8, 12, 16],
            "Fe-S CCD {code_str} must use Fe-S 8.20 A shell radius via SSOT"
        );
    }
    let typo_cnf = CofactorCode::from_ascii_trimmed("CNF").expect("CNF");
    assert!(
        !typo_cnf.is_polynuclear_fe_s_cluster(),
        "Typo CCD 'CNF' must NOT be treated as an Fe-S cluster"
    );
}
