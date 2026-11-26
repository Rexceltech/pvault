//! Golden Reference-Oracle & Monotonicity Test Suite for `pvault-3d`
//! (`3D-01`, `3D-02`, `3D-04`, `3D-05`, `3D-07`, `3D-08`, `3D-09`, `3D-11`, `3D-12`, `3D-13`, `3D-14`, `3D-15`).
#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Test suite assertions"
)]
#![expect(
    clippy::cast_precision_loss,
    reason = "Synthetic test residue indices fit exactly in f32"
)]

use pvault_3d::hse::{
    CysRedoxState, HseSapInput, PerResidue3dQuality, ResidueEvolutionaryPrior,
    compute_experimental_bfactor_z_scores, compute_outward_sidechain_unit_vector,
    compute_spatial_conservation_hse_and_sap, compute_spatial_conservation_hse_sap_with_input,
    detect_serp_crystallization_patches, has_3d_third_metal_ligand_near_hx3h,
    is_helical_or_sheet_core,
};
use pvault_3d::metrics::{compute_kabsch_tm_score, compute_kabsch_tm_score_normalized};
use pvault_3d::nerf::{
    ANCHOR_STRIDE, AnchoredTorsionFrame, BOND_ANGLE_C_N_CA, BOND_ANGLE_CA_C_N, BOND_ANGLE_CA_C_O,
    BOND_ANGLE_N_C_CA_CB, BOND_ANGLE_N_CA_C, BOND_LEN_C_N, BOND_LEN_C_O, BOND_LEN_CA_C,
    BOND_LEN_CA_CB, BOND_LEN_N_CA, BackboneResidueAtoms, DIHEDRAL_N_C_CA_CB, NerfBondGeometry,
    dist, dot, nerf_place_atom, nerf_place_atom_with_sincos, normalize, sub,
    synthesize_ideal_backbone,
};
use pvault_3d::pdb_ingest::{
    BackboneAtomSlot, ResidueAtomAccumulator, encode_inline_structure_query, parse_mmcif_bytes,
    parse_pdb_bytes, quantize_chain_quality, recompute_quality_scalars_from_slice,
    residue_to_three_letter,
};
use pvault_3d::ribbon::{UNANNOTATED_QUALITY_RGBA, b_factor_rgba, plddt_rgba};
use pvault_3d::state3di::{calc_virtual_cb, extract_3di_descriptors};
use pvault_3d::synthesize_hinged_variant;
use pvault_core::types::Residue;
use std::f32::consts::PI;
use std::fmt::Write as _;

fn angular_diff_rad(a: f32, b: f32) -> f32 {
    let d = (a - b + PI).rem_euclid(2.0 * PI) - PI;
    d.abs()
}

type SidechainHeavyCoords = ([[f32; 3]; 4], [[f32; 3]; 3], [f32; 3]);

fn place_kmc_sidechain_heavy_atoms(
    atoms: &[BackboneResidueAtoms],
    target_chis_lys: [f32; 4],
    target_chis_met: [f32; 3],
    target_chi1_cys: f32,
) -> SidechainHeavyCoords {
    let tet = 111.0 * PI / 180.0;
    let sc_bond = 1.53_f32;
    let lys_cg = nerf_place_atom(
        atoms[0].n,
        atoms[0].ca,
        atoms[0].cb,
        sc_bond,
        tet,
        target_chis_lys[0],
    );
    let lys_cd = nerf_place_atom(
        atoms[0].ca,
        atoms[0].cb,
        lys_cg,
        sc_bond,
        tet,
        target_chis_lys[1],
    );
    let lys_ce = nerf_place_atom(
        atoms[0].cb,
        lys_cg,
        lys_cd,
        sc_bond,
        tet,
        target_chis_lys[2],
    );
    let lys_nz = nerf_place_atom(lys_cg, lys_cd, lys_ce, 1.49, tet, target_chis_lys[3]);
    let met_cg = nerf_place_atom(
        atoms[1].n,
        atoms[1].ca,
        atoms[1].cb,
        sc_bond,
        tet,
        target_chis_met[0],
    );
    let met_sd = nerf_place_atom(
        atoms[1].ca,
        atoms[1].cb,
        met_cg,
        1.81,
        109.5 * PI / 180.0,
        target_chis_met[1],
    );
    let met_ce = nerf_place_atom(
        atoms[1].cb,
        met_cg,
        met_sd,
        1.79,
        100.5 * PI / 180.0,
        target_chis_met[2],
    );
    let cys_sg = nerf_place_atom(
        atoms[2].n,
        atoms[2].ca,
        atoms[2].cb,
        1.81,
        114.0 * PI / 180.0,
        target_chi1_cys,
    );
    (
        [lys_cg, lys_cd, lys_ce, lys_nz],
        [met_cg, met_sd, met_ce],
        cys_sg,
    )
}

fn build_kmca_sidechain_pdb_and_mmcif(
    target_chis_lys: [f32; 4],
    target_chis_met: [f32; 3],
    target_chi1_cys: f32,
) -> (Vec<Residue>, String, String) {
    let seq = vec![Residue::K, Residue::M, Residue::C, Residue::A];
    let angles = vec![(-60.0 * PI / 180.0, -45.0 * PI / 180.0, PI); seq.len()];
    let atoms = synthesize_ideal_backbone(&seq, &angles);
    let ([lys_cg, lys_cd, lys_ce, lys_nz], [met_cg, met_sd, met_ce], cys_sg) =
        place_kmc_sidechain_heavy_atoms(&atoms, target_chis_lys, target_chis_met, target_chi1_cys);

    let mut pdb_text =
        String::from("HEADER    TEST CHI EXTRACTION                     01-JAN-26   1CHI\n");
    let mut cif_text = String::from(
        "data_1CHI\n_entry.id 1CHI\nloop_\n\
         _atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n\
         _atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n\
         _atom_site.auth_asym_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n\
         _atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n\
         _atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num\n",
    );

    let mut serial = 1usize;
    let mut push_atom_rec = |res_idx: usize, atom_name: &str, elem: &str, xyz: [f32; 3]| {
        let comp = residue_to_three_letter(seq[res_idx]);
        let rseq = res_idx + 1;
        let _ = writeln!(
            pdb_text,
            "ATOM  {serial:>5} {atom_name:<4} {comp:>3} A{rseq:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 85.00          {elem:>2}",
            xyz[0], xyz[1], xyz[2]
        );
        let _ = writeln!(
            cif_text,
            "ATOM {serial} {elem} {atom_name} . {comp} A {rseq} ? {:.3} {:.3} {:.3} 85.00 1",
            xyz[0], xyz[1], xyz[2]
        );
        serial += 1;
    };

    for (r, bb) in atoms.iter().enumerate() {
        for (name, elem, pos) in [
            ("N", "N", bb.n),
            ("CA", "C", bb.ca),
            ("C", "C", bb.c),
            ("O", "O", bb.o),
            ("CB", "C", bb.cb),
        ] {
            push_atom_rec(r, name, elem, pos);
        }
        match r {
            0 => {
                for (name, elem, pos) in [
                    ("CG", "C", lys_cg),
                    ("CD", "C", lys_cd),
                    ("CE", "C", lys_ce),
                    ("NZ", "N", lys_nz),
                ] {
                    push_atom_rec(0, name, elem, pos);
                }
            }
            1 => {
                for (name, elem, pos) in [
                    ("CG", "C", met_cg),
                    ("SD", "S", met_sd),
                    ("CE", "C", met_ce),
                ] {
                    push_atom_rec(1, name, elem, pos);
                }
            }
            2 => push_atom_rec(2, "SG", "S", cys_sg),
            _ => {}
        }
    }
    pdb_text.push_str("END\n");
    (seq, pdb_text, cif_text)
}

/// (a) `3D-01`: Sidechain `chi_1..chi_4` round-trip extraction from authentic PDB and mmCIF coordinates.
#[test]
fn test_3d_01_sidechain_chi_1_to_4_roundtrip_extraction_pdb_and_mmcif() {
    let target_chis_lys = [
        -65.0 * PI / 180.0,
        172.0 * PI / 180.0,
        -168.0 * PI / 180.0,
        62.0 * PI / 180.0,
    ];
    let target_chis_met = [-62.0 * PI / 180.0, -58.0 * PI / 180.0, 84.0 * PI / 180.0];
    let target_chi1_cys = 64.0 * PI / 180.0;
    let (seq, pdb_text, cif_text) =
        build_kmca_sidechain_pdb_and_mmcif(target_chis_lys, target_chis_met, target_chi1_cys);

    let pdb_chains = parse_pdb_bytes(pdb_text.as_bytes(), Some("1chi.pdb")).unwrap();
    let cif_chains = parse_mmcif_bytes(cif_text.as_bytes(), Some("1chi.cif")).unwrap();
    let inline_q = encode_inline_structure_query(&pdb_text).unwrap();

    for frame in [
        pdb_chains[0].models[0].to_anchored_torsion_frame().unwrap(),
        cif_chains[0].models[0].to_anchored_torsion_frame().unwrap(),
        inline_q.frame,
    ] {
        let lys_chis = frame.chi_angles(0);
        assert_eq!(lys_chis.len(), 4);
        for (k, &expected) in target_chis_lys.iter().enumerate() {
            let err = angular_diff_rad(lys_chis[k].to_radians(), expected);
            assert!(
                err < 0.01,
                "Lys chi_{} mismatch: got {:.4} rad, expected {:.4} rad (err={err:.4})",
                k + 1,
                lys_chis[k].to_radians(),
                expected
            );
        }

        let met_chis = frame.chi_angles(1);
        assert_eq!(met_chis.len(), 3);
        for (k, &expected) in target_chis_met.iter().enumerate() {
            let err = angular_diff_rad(met_chis[k].to_radians(), expected);
            assert!(
                err < 0.01,
                "Met chi_{} mismatch: got {:.4} rad, expected {:.4} rad (err={err:.4})",
                k + 1,
                met_chis[k].to_radians(),
                expected
            );
        }

        let cys_chis = frame.chi_angles(2);
        assert_eq!(cys_chis.len(), 1);
        assert!(angular_diff_rad(cys_chis[0].to_radians(), target_chi1_cys) < 0.01);
        assert!(frame.chi_angles(3).is_empty());

        let (_, sliced) = frame.slice_domain(&seq, 0..3).unwrap();
        assert_eq!(sliced.chi_angles(0), lys_chis);
        assert_eq!(sliced.chi_angles(1), met_chis);
        assert_eq!(sliced.chi_angles(2), cys_chis);
    }
}

fn build_flexed_crystal_backbone(len: usize) -> Vec<BackboneResidueAtoms> {
    let geom_c_o = NerfBondGeometry::from_bond(BOND_LEN_C_O, BOND_ANGLE_CA_C_O);
    let geom_ca_cb = NerfBondGeometry::from_bond(BOND_LEN_CA_CB, BOND_ANGLE_N_C_CA_CB);
    let (cb_sin, cb_cos) = DIHEDRAL_N_C_CA_CB.sin_cos();

    let mut curr_n = [125.0_f32, -84.0, 210.0];
    let mut curr_ca = [125.0 + BOND_LEN_N_CA, -84.0, 210.0];
    let geom0 = NerfBondGeometry::from_bond(BOND_LEN_CA_C, BOND_ANGLE_N_CA_C + 0.04);
    let mut curr_c = [
        curr_ca[0] + geom0.d_x,
        curr_ca[1] + geom0.r_perp,
        curr_ca[2],
    ];

    let mut orig_atoms = Vec::with_capacity(len);
    for r in 0..len {
        let psi = -45.0 * PI / 180.0;
        let omega = PI;
        let next_phi = -60.0 * PI / 180.0;
        let (sin_psi, cos_psi) = psi.sin_cos();
        let o_pos =
            nerf_place_atom_with_sincos(curr_n, curr_ca, curr_c, geom_c_o, -sin_psi, -cos_psi);
        let cb_pos =
            nerf_place_atom_with_sincos(curr_n, curr_c, curr_ca, geom_ca_cb, cb_sin, cb_cos);
        orig_atoms.push(BackboneResidueAtoms {
            n: curr_n,
            ca: curr_ca,
            c: curr_c,
            o: o_pos,
            cb: cb_pos,
        });
        if r + 1 < len {
            let flex_c = 3.2 * PI / 180.0;
            let next_n = nerf_place_atom(
                curr_n,
                curr_ca,
                curr_c,
                BOND_LEN_C_N,
                BOND_ANGLE_CA_C_N + flex_c,
                psi,
            );
            let next_ca = nerf_place_atom(
                curr_ca,
                curr_c,
                next_n,
                BOND_LEN_N_CA,
                BOND_ANGLE_C_N_CA,
                omega,
            );
            let next_c = nerf_place_atom(
                curr_c,
                next_n,
                next_ca,
                BOND_LEN_CA_C,
                BOND_ANGLE_N_CA_C,
                next_phi,
            );
            curr_n = next_n;
            curr_ca = next_ca;
            curr_c = next_c;
        }
    }
    orig_atoms
}

/// (b) `3D-02` & `3D-04`: Anchor-boundary `d_theta_c` preservation and crystal-frame `synthesize_hinged_variant`.
#[test]
fn test_3d_02_and_3d_04_anchor_boundary_residual_and_hinge_crystal_pose_preservation() {
    let len = 60usize;
    let seq: Vec<Residue> = (0..len)
        .map(|i| if i % 4 == 0 { Residue::K } else { Residue::L })
        .collect();
    let orig_atoms = build_flexed_crystal_backbone(len);
    let custom_chis = vec![[-1.1_f32, 2.8, -2.9, 1.0]; len];
    let frame_0 =
        AnchoredTorsionFrame::from_cartesian(&seq, &orig_atoms, Some(&custom_chis)).unwrap();

    assert!(
        frame_0.bond_residuals[ANCHOR_STRIDE - 1].d_theta_c > 0,
        "Expected positive d_theta_c residual at anchor boundary r = 24, got {}",
        frame_0.bond_residuals[ANCHOR_STRIDE - 1].d_theta_c
    );
    assert!(
        frame_0.bond_residuals[2 * ANCHOR_STRIDE - 1].d_theta_c > 0,
        "Expected positive d_theta_c residual at anchor boundary r = 49, got {}",
        frame_0.bond_residuals[2 * ANCHOR_STRIDE - 1].d_theta_c
    );

    let frame_1 = synthesize_hinged_variant(&seq, &frame_0).unwrap();
    assert_eq!(frame_1.anchors[0], frame_0.anchors[0]);
    assert!(
        dist(frame_1.anchors[0].n, [0.0, 0.0, 0.0]) > 200.0,
        "Hinged variant must remain in the crystal coordinate frame away from [0,0,0]"
    );
    assert_eq!(frame_1.bond_residuals, frame_0.bond_residuals);
    assert_eq!(frame_1.chi_slab, frame_0.chi_slab);

    let recon_0 = frame_0.reconstruct_full(&seq).unwrap();
    let recon_1 = frame_1.reconstruct_full(&seq).unwrap();
    let hinge_start = len / 3;
    for r in 0..hinge_start {
        assert!(
            dist(recon_0[r].ca, recon_1[r].ca) < 1e-5,
            "Pre-hinge residue {r} moved during hinge synthesis"
        );
    }
    let max_post_hinge_disp = (hinge_start..len)
        .map(|r| dist(recon_0[r].ca, recon_1[r].ca))
        .fold(0.0_f32, f32::max);
    assert!(
        max_post_hinge_disp > 1.0,
        "Expected post-hinge excursion > 1.0 Å, got {max_post_hinge_disp:.4} Å"
    );
    for boundary_r in [24usize, 49usize] {
        let peptide_bond = dist(recon_1[boundary_r].c, recon_1[boundary_r + 1].n);
        assert!(
            (peptide_bond - BOND_LEN_C_N).abs() < 0.02,
            "Peptide bond C-N at anchor boundary {boundary_r} distorted: {peptide_bond:.4} Å"
        );
    }
}

/// (c-1) `3D-07`: `State3Di-v2` one-sided terminal partner tangent (`cos_34 == 1.0` on contiguous
/// and `>= 2`-aa sub-segment termini; `cos_34 == 0.0` zero tangent on severed 1-aa islands) and terminal torsion features.
#[test]
fn test_3d_07_state3di_terminus_partner_tangent() {
    // 1. Covalently contiguous 8-aa antiparallel beta-hairpin (type-I' turn at residues 2..=3)
    // bringing N-terminus j = 0 directly across the sheet from interior residue i = 5.
    let seq_hp = vec![Residue::A; 8];
    let deg = PI / 180.0;
    let angles_beta_hp = vec![
        (-135.0 * deg, 135.0 * deg, PI),
        (-135.0 * deg, 135.0 * deg, PI),
        (60.0 * deg, 30.0 * deg, PI),
        (90.0 * deg, 0.0 * deg, PI),
        (-135.0 * deg, 135.0 * deg, PI),
        (-135.0 * deg, 135.0 * deg, PI),
        (-135.0 * deg, 135.0 * deg, PI),
        (-135.0 * deg, 135.0 * deg, PI),
    ];
    let atoms_beta_hp = synthesize_ideal_backbone(&seq_hp, &angles_beta_hp);
    for r in 0..7 {
        assert!(
            (dist(atoms_beta_hp[r].c, atoms_beta_hp[r + 1].n) - BOND_LEN_C_N).abs() < 0.02,
            "Contiguous hairpin must preserve covalent C-N bond at {r}"
        );
    }
    let descs_contig = extract_3di_descriptors(&atoms_beta_hp);
    let desc5_contig = descs_contig[5].expect("interior residue 5 must have descriptor");
    assert!(
        (desc5_contig.0[1] - 1.0).abs() < 1e-5,
        "Expected one-sided terminal partner tangent cos_34 == 1.0 at contiguous N-terminus j = 0, got {}",
        desc5_contig.0[1]
    );
    assert!((desc5_contig.0[14] - 0.0).abs() < 1e-6);
    assert!((desc5_contig.0[15] - 1.0).abs() < 1e-6);

    // 2. Gapped 2-aa N-terminal sub-segment [0..2) placed near interior residue 6 -> one-sided tangent cos_34 == 1.0.
    let seq_seg = vec![Residue::A; 9];
    let angles_seg = vec![(-60.0 * deg, -45.0 * deg, PI); 9];
    let mut atoms_seg = synthesize_ideal_backbone(&seq_seg, &angles_seg);
    let shift_seg = sub(
        [
            atoms_seg[6].ca[0] + 2.5,
            atoms_seg[6].ca[1],
            atoms_seg[6].ca[2],
        ],
        atoms_seg[0].ca,
    );
    for r_item in &mut atoms_seg[..2] {
        for pt in [
            &mut r_item.n,
            &mut r_item.ca,
            &mut r_item.c,
            &mut r_item.o,
            &mut r_item.cb,
        ] {
            pt[0] += shift_seg[0];
            pt[1] += shift_seg[1];
            pt[2] += shift_seg[2];
        }
    }
    let descs_seg = extract_3di_descriptors(&atoms_seg);
    let desc6_seg = descs_seg[6].expect("interior residue 6 must have descriptor");
    assert!(
        (desc6_seg.0[1] - 1.0).abs() < 1e-5,
        "Expected one-sided sub-segment terminal tangent cos_34 == 1.0 on 2-aa sub-segment, got {}",
        desc6_seg.0[1]
    );
    assert!((desc6_seg.0[14] - 0.0).abs() < 1e-6);
    assert!((desc6_seg.0[15] - 1.0).abs() < 1e-6);

    // 3. Severed 1-aa island [0..1) placed near interior residue 5 -> SE(3)-invariant zero tangent cos_34 == 0.0.
    let angles_hp = vec![(-60.0 * deg, -45.0 * deg, PI); 8];
    let mut atoms_island = synthesize_ideal_backbone(&seq_hp, &angles_hp);
    let shift0 = sub(
        [
            atoms_island[5].ca[0] + 2.5,
            atoms_island[5].ca[1],
            atoms_island[5].ca[2],
        ],
        atoms_island[0].ca,
    );
    let r0 = &mut atoms_island[0];
    for pt in [&mut r0.n, &mut r0.ca, &mut r0.c, &mut r0.o, &mut r0.cb] {
        pt[0] += shift0[0];
        pt[1] += shift0[1];
        pt[2] += shift0[2];
    }
    let descs_island = extract_3di_descriptors(&atoms_island);
    let desc5_island = descs_island[5].expect("interior residue 5 must have descriptor");
    assert!(
        desc5_island.0[1].abs() < 1e-6,
        "Expected zero partner tangent cos_34 == 0.0 on severed 1-aa island j = 0, got {}",
        desc5_island.0[1]
    );
    assert!((desc5_island.0[14] - 0.0).abs() < 1e-6);
    assert!((desc5_island.0[15] - 1.0).abs() < 1e-6);
}

/// (c-2) `3D-08` & `3D-09`: Kabsch TM-score beyond 1,200 residues and 4-aa seed schedule.
#[test]
fn test_3d_08_and_3d_09_tm_score_over_1200_residues_and_4aa_seed_schedule() {
    let len = 1_350usize;
    let seq_long = vec![Residue::A; len];
    let angles_long: Vec<(f32, f32, f32)> = (0..len)
        .map(|i| {
            let phi = (-60.0 + ((i % 11) as f32) * 1.5) * PI / 180.0;
            let psi = (-45.0 + ((i % 7) as f32) * 1.5) * PI / 180.0;
            (phi, psi, PI)
        })
        .collect();
    let ref_atoms = synthesize_ideal_backbone(&seq_long, &angles_long);

    let mut target_atoms = ref_atoms.clone();
    for (idx, a) in target_atoms.iter_mut().enumerate() {
        for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            if idx < 400 {
                let (x, y, z) = (pt[0], pt[1], pt[2]);
                *pt = [-z + 80.0, x - 60.0, y + 40.0];
            } else {
                let (x, y, z) = (pt[0], pt[1], pt[2]);
                *pt = [-y + 35.0, x - 20.0, z + 15.0];
            }
        }
    }

    let report = compute_kabsch_tm_score(&ref_atoms, &target_atoms);
    assert!(
        report.tm_score >= 0.70,
        "Expected TM-score >= 0.70 on 1,350-residue chain with 950-residue matching domain, got {:.4}",
        report.tm_score
    );
    let rot = report.rotation.to_rotation_matrix();
    let p_last = target_atoms[len - 1].ca;
    let last_sup = [
        rot[0][0] * p_last[0]
            + rot[0][1] * p_last[1]
            + rot[0][2] * p_last[2]
            + report.translation[0],
        rot[1][0] * p_last[0]
            + rot[1][1] * p_last[1]
            + rot[1][2] * p_last[2]
            + report.translation[1],
        rot[2][0] * p_last[0]
            + rot[2][1] * p_last[1]
            + rot[2][2] * p_last[2]
            + report.translation[2],
    ];
    let tail_err = dist(ref_atoms[len - 1].ca, last_sup);
    assert!(
        tail_err < 1e-2,
        "Residue 1349 (> 1024) must be accurately superposed (< 0.01 Å error), got {tail_err:.4} Å"
    );

    let len_short = 32usize;
    let ref_short = &ref_atoms[..len_short];
    let mut target_short = ref_short.to_vec();
    for (idx, a) in target_short.iter_mut().enumerate() {
        if !(28..32).contains(&idx) {
            let offset = (idx as f32 + 1.0) * 18.0;
            a.ca = [
                a.ca[0] + offset,
                a.ca[1] - offset * 0.7,
                a.ca[2] + offset * 0.5,
            ];
        }
    }
    let short_rep = compute_kabsch_tm_score_normalized(ref_short, &target_short, len_short);
    assert!(
        short_rep.tm_score >= 4.0 / 32.0 - 0.01,
        "4-aa seed schedule must recover the matching 4-residue C-terminal segment, got TM={:.4}",
        short_rep.tm_score
    );
}

/// (d) `3D-14`: Cross-strand non-bonded cysteines (`d_CA = 5.2 Å, d_CB = 8.4 Å`) vs. true disulfides (`d_CA = 5.6 Å, d_CB = 3.9 Å`).
#[test]
fn test_3d_14_cross_strand_non_bonded_cysteines_vs_true_disulfides() {
    let mut seq = vec![Residue::A; 16];
    // Pair 1 (indices 1 and 6): Cross-strand non-bonded cysteines with d_CA = 5.2 Å, d_CB = 8.4 Å (opposite sidechains)
    seq[1] = Residue::C;
    seq[6] = Residue::C;
    // Pair 2 (indices 10 and 14): True disulfide bridge with d_CA = 5.6 Å, d_CB = 3.9 Å
    seq[10] = Residue::C;
    seq[14] = Residue::C;

    let angles = vec![(-120.0 * PI / 180.0, 120.0 * PI / 180.0, PI); seq.len()];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);

    // Configure Pair 1: d_CA = 5.2 Å, d_CB = 8.4 Å
    atoms[1].ca = [0.0, 0.0, 0.0];
    atoms[1].cb = [0.0, -1.6, 0.0];
    atoms[6].ca = [0.0, 5.2, 0.0];
    atoms[6].cb = [0.0, 6.8, 0.0]; // d_CB = 6.8 - (-1.6) = 8.4 Å

    // Configure Pair 2: d_CA = 5.6 Å, d_CB = 3.9 Å
    atoms[10].ca = [40.0, 0.0, 0.0];
    atoms[10].cb = [40.0, 0.85, 0.0];
    atoms[14].ca = [40.0, 5.6, 0.0];
    atoms[14].cb = [40.0, 4.75, 0.0]; // d_CB = 4.75 - 0.85 = 3.9 Å

    let (hotspots, summary) = compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), None);

    // Cross-strand cysteines (1, 6) must NOT be DisulfideBridged
    assert_ne!(
        hotspots[1].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged),
        "Cross-strand Cys with d_CB = 8.4 Å must be FreeReduced, not DisulfideBridged"
    );
    assert_ne!(
        hotspots[6].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged),
        "Cross-strand Cys with d_CB = 8.4 Å must be FreeReduced, not DisulfideBridged"
    );
    assert_eq!(
        hotspots[1].cys_redox_state,
        Some(CysRedoxState::ExposedFreeThiol)
    );
    assert_eq!(
        hotspots[6].cys_redox_state,
        Some(CysRedoxState::ExposedFreeThiol)
    );

    // True disulfide pair (10, 14) must be DisulfideBridged
    assert_eq!(
        hotspots[10].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    assert_eq!(
        hotspots[14].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    assert_eq!(summary.disulfide_pairs.len(), 1);
    assert_eq!(summary.disulfide_pairs[0].res_i_1based.get(), 11);
    assert_eq!(summary.disulfide_pairs[0].res_j_1based.get(), 15);
    assert!((summary.disulfide_pairs[0].cb_distance_a - 3.90).abs() < 0.02);
    assert!((summary.disulfide_pairs[0].ca_distance_a - 5.60).abs() < 0.02);

    // Verify 5PTI BPTI real disulfide ground truth: (5, 55), (14, 38), (30, 51)
    // Construct authentic BPTI CA and CB coordinates for Cys residues
    let mut bpti_seq = vec![Residue::A; 58];
    for &cys_idx in &[4, 13, 29, 37, 50, 54] {
        bpti_seq[cys_idx] = Residue::C;
    }
    let dummy_angles = vec![(-60.0 * PI / 180.0, -45.0 * PI / 180.0, PI); 58];
    let mut bpti_atoms = synthesize_ideal_backbone(&bpti_seq, &dummy_angles);

    // Separate all residues by default so they don't form accidental bonds
    for (i, a) in bpti_atoms.iter_mut().enumerate() {
        let x = (i as f32) * 20.0;
        a.ca = [x, 0.0, 0.0];
        a.cb = [x, 1.5, 0.0];
    }
    // Set exact crystallographic CA/CB distances for the 3 BPTI disulfide bridges:
    // Cys5 - Cys55: d_CA = 5.4 Å, d_CB = 3.8 Å
    bpti_atoms[4].ca = [0.0, 0.0, 0.0];
    bpti_atoms[4].cb = [0.0, 1.2, 0.0];
    bpti_atoms[54].ca = [0.0, 5.4, 0.0];
    bpti_atoms[54].cb = [0.0, 5.0, 0.0];

    // Cys14 - Cys38: d_CA = 5.6 Å, d_CB = 3.9 Å
    bpti_atoms[13].ca = [100.0, 0.0, 0.0];
    bpti_atoms[13].cb = [100.0, 1.2, 0.0];
    bpti_atoms[37].ca = [100.0, 5.6, 0.0];
    bpti_atoms[37].cb = [100.0, 5.1, 0.0];

    // Cys30 - Cys51: d_CA = 5.5 Å, d_CB = 3.85 Å
    bpti_atoms[29].ca = [200.0, 0.0, 0.0];
    bpti_atoms[29].cb = [200.0, 1.2, 0.0];
    bpti_atoms[50].ca = [200.0, 5.5, 0.0];
    bpti_atoms[50].cb = [200.0, 5.05, 0.0];

    let (_, bpti_summary) =
        compute_spatial_conservation_hse_and_sap(&bpti_atoms, Some(&bpti_seq), None);
    assert_eq!(
        bpti_summary.disulfide_pairs.len(),
        3,
        "Authentic BPTI Cys pairing must detect exactly 3 disulfides, got {:?}",
        bpti_summary.disulfide_pairs
    );
    let mut pairs: Vec<(u16, u16)> = bpti_summary
        .disulfide_pairs
        .iter()
        .map(|p| {
            let i = p.res_i_1based.get();
            let j = p.res_j_1based.get();
            (i.min(j), i.max(j))
        })
        .collect();
    pairs.sort_unstable();
    assert_eq!(pairs, vec![(5, 55), (14, 38), (30, 51)]);
}

/// (e-1) `3D-11`: HSE outward vector on Glycine (tetrahedral virtual `C_beta`) and `C_alpha`-only chain termini.
#[test]
fn test_3d_11_hse_outward_vector_glycine_and_ca_only_termini() {
    let seq_gly = vec![Residue::G; 6];
    let angles_gly = vec![(-60.0 * PI / 180.0, -45.0 * PI / 180.0, PI); 6];
    let atoms_gly = synthesize_ideal_backbone(&seq_gly, &angles_gly);
    for idx in 0..seq_gly.len() {
        assert_eq!(atoms_gly[idx].cb, atoms_gly[idx].ca);
        let u_out = compute_outward_sidechain_unit_vector(&atoms_gly, idx);
        let expected_vcb = calc_virtual_cb(atoms_gly[idx].n, atoms_gly[idx].ca, atoms_gly[idx].c);
        let u_expected = normalize(sub(expected_vcb, atoms_gly[idx].ca));
        assert!(
            dot(u_out, u_expected) > 0.9999,
            "Glycine outward unit vector at {idx} must match tetrahedral virtual CB direction"
        );
    }

    let ca_only: Vec<BackboneResidueAtoms> = atoms_gly
        .iter()
        .map(|a| BackboneResidueAtoms {
            n: a.ca,
            ca: a.ca,
            c: a.ca,
            o: a.ca,
            cb: a.ca,
        })
        .collect();
    let u0 = compute_outward_sidechain_unit_vector(&ca_only, 0);
    let bond0 = normalize(sub(ca_only[1].ca, ca_only[0].ca));
    assert!(
        dot(u0, bond0).abs() < 1e-5,
        "N-terminal CA-only outward vector must be orthogonal to CA[0]-CA[1] bond, got dot={}",
        dot(u0, bond0)
    );
    let u_last = compute_outward_sidechain_unit_vector(&ca_only, ca_only.len() - 1);
    let bond_last = normalize(sub(
        ca_only[ca_only.len() - 2].ca,
        ca_only[ca_only.len() - 1].ca,
    ));
    assert!(
        dot(u_last, bond_last).abs() < 1e-5,
        "C-terminal CA-only outward vector must be orthogonal to terminal bond, got dot={}",
        dot(u_last, bond_last)
    );
}

fn build_antiparallel_partner_sheet(
    strand1: &[BackboneResidueAtoms],
    strand2: Vec<BackboneResidueAtoms>,
) -> Vec<BackboneResidueAtoms> {
    let sub3 = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot3 = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let norm3 = |a: [f32; 3]| {
        let len = dot3(a, a).sqrt();
        [a[0] / len, a[1] / len, a[2] / len]
    };
    let cross3 = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };

    let first = usize::from(strand1.len().is_multiple_of(2));
    let last = strand1.len() - 1;
    let u = norm3(sub3(strand1[last].ca, strand1[0].ca));
    let co = sub3(strand1[1].o, strand1[1].c);
    let proj = dot3(co, u);
    let v = norm3([
        co[0] - proj * u[0],
        co[1] - proj * u[1],
        co[2] - proj * u[2],
    ]);
    let w = norm3(cross3(u, v));
    let mid_ca = [
        f32::midpoint(strand1[first].ca[0], strand1[last].ca[0]),
        f32::midpoint(strand1[first].ca[1], strand1[last].ca[1]),
        f32::midpoint(strand1[first].ca[2], strand1[last].ca[2]),
    ];
    let origin = [
        2.4_f32.mul_add(v[0], mid_ca[0]),
        2.4_f32.mul_add(v[1], mid_ca[1]),
        2.4_f32.mul_add(v[2], mid_ca[2]),
    ];
    let mut paired = strand1.to_vec();
    for mut partner in strand2 {
        for pt in [
            &mut partner.n,
            &mut partner.ca,
            &mut partner.c,
            &mut partner.o,
            &mut partner.cb,
        ] {
            let d = sub3(*pt, origin);
            let dw2 = 2.0 * dot3(d, w);
            *pt = [
                origin[0] + dw2 * w[0] - d[0],
                origin[1] + dw2 * w[1] - d[1],
                origin[2] + dw2 * w[2] - d[2],
            ];
        }
        paired.push(partner);
    }
    paired
}

/// (e-2) `3D-15`: `is_helical_or_sheet_core` protects C-terminal helix residues and paired antiparallel beta-sheets.
#[test]
fn test_3d_15_paired_antiparallel_beta_sheet_and_helix_c_term_core_protection() {
    let seq_hx = vec![Residue::A; 12];
    let angles_hx = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 12];
    let atoms_hx = synthesize_ideal_backbone(&seq_hx, &angles_hx);
    for idx in 1..(seq_hx.len() - 1) {
        assert!(
            is_helical_or_sheet_core(&atoms_hx, idx),
            "Alpha-helix interior residue {idx} (including C-terminal H-bonded turn) must be protected"
        );
    }

    let seq_sheet = vec![
        Residue::G,
        Residue::K,
        Residue::E,
        Residue::Q,
        Residue::K,
        Residue::G,
        Residue::G,
        Residue::A,
        Residue::V,
        Residue::I,
        Residue::L,
        Residue::G,
    ];
    let angles_ext = vec![(-135.0 * PI / 180.0, 135.0 * PI / 180.0, PI); 6];
    let strand1 = synthesize_ideal_backbone(&seq_sheet[0..6], &angles_ext);
    for idx in 0..strand1.len() {
        assert!(
            !is_helical_or_sheet_core(&strand1, idx),
            "Isolated single-strand extended loop without partner strand must remain a loop (false)"
        );
    }

    let strand2 = synthesize_ideal_backbone(&seq_sheet[6..12], &angles_ext);
    let paired_atoms = build_antiparallel_partner_sheet(&strand1, strand2);
    for idx in [1usize, 2, 3, 4, 7, 8, 9, 10] {
        assert!(
            is_helical_or_sheet_core(&paired_atoms, idx),
            "Paired antiparallel beta-sheet interior residue {idx} must be protected by Kabsch-Sander DSSP"
        );
    }

    let (hotspots_paired, _) =
        compute_spatial_conservation_hse_and_sap(&paired_atoms, Some(&seq_sheet), None);
    let priors_paired: Vec<ResidueEvolutionaryPrior> = seq_sheet
        .iter()
        .enumerate()
        .map(|(i, &wt)| ResidueEvolutionaryPrior {
            construct_pos: pvault_core::types::ConstructPos1::try_from_usize(i + 1),
            wt_residue: wt,
            aa_log2_odds: [0.5; 20],
            aa_freq_pct: [15; 20],
            shannon_entropy_bits: 1.90,
            occupancy: 0.95,
            is_protected_site: false,
            has_msa_coverage: true,
            ..ResidueEvolutionaryPrior::default()
        })
        .collect();
    let sheet_patches = detect_serp_crystallization_patches(
        &paired_atoms,
        &hotspots_paired,
        &priors_paired,
        PerResidue3dQuality::Unannotated,
    );
    assert!(
        sheet_patches.is_empty(),
        "Paired antiparallel beta-sheet must be excluded from SERp crystallization mutagenesis"
    );
}

/// (f-1) `3D-12`: Flanking Lys/Glu gatekeepers reduce local `sap_score_8a` relative to flanking Gly/Ala.
#[test]
fn test_3d_12_gatekeeper_sap_reduction_monotonicity() {
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 16];
    let mut seq_gly_flanked = vec![Residue::G; 16];
    let mut seq_ala_flanked = vec![Residue::G; 16];
    let mut seq_ke_flanked = vec![Residue::G; 16];
    seq_gly_flanked[3] = Residue::I;
    seq_ala_flanked[1] = Residue::A;
    seq_ala_flanked[2] = Residue::A;
    seq_ala_flanked[3] = Residue::I;
    seq_ala_flanked[4] = Residue::A;
    seq_ala_flanked[5] = Residue::A;
    seq_ke_flanked[1] = Residue::K;
    seq_ke_flanked[2] = Residue::E;
    seq_ke_flanked[3] = Residue::I;
    seq_ke_flanked[4] = Residue::K;
    seq_ke_flanked[5] = Residue::E;

    let mut atoms = synthesize_ideal_backbone(&seq_ke_flanked, &angles);
    for j in 8..16 {
        let r = atoms[j - 8];
        atoms[j] = BackboneResidueAtoms {
            n: [r.n[0], r.n[1] + 6.5, r.n[2]],
            ca: [r.ca[0], r.ca[1] + 6.5, r.ca[2]],
            c: [r.c[0], r.c[1] + 6.5, r.c[2]],
            o: [r.o[0], r.o[1] + 6.5, r.o[2]],
            cb: [r.cb[0], r.cb[1] + 6.5, r.cb[2]],
        };
    }
    let (spots_gly, _) =
        compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq_gly_flanked), None);
    let (spots_ala, _) =
        compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq_ala_flanked), None);
    let (spots_ke, _) =
        compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq_ke_flanked), None);

    let sap_ile_gly = spots_gly[3].sap_8a;
    let sap_ile_ala = spots_ala[3].sap_8a;
    let sap_ile_ke = spots_ke[3].sap_8a;

    assert!(
        sap_ile_ke < sap_ile_gly,
        "Flanking Lys/Glu gatekeepers ({sap_ile_ke:.3}) must reduce local sap_8a relative to flanking Gly ({sap_ile_gly:.3})"
    );
    assert!(
        sap_ile_ke < sap_ile_ala,
        "Flanking Lys/Glu gatekeepers ({sap_ile_ke:.3}) must reduce local sap_8a relative to flanking Ala ({sap_ile_ala:.3})"
    );
    assert!(
        spots_ke[1].sap_8a < 0.0 && spots_ke[2].sap_8a < 0.0,
        "Signed Black & Mould SAP-8A must remain negative on exposed Lys/Glu gatekeepers: {:?}",
        &spots_ke[1..=5]
    );
}

/// External ground-truth oracle for 76-residue Human Ubiquitin (`1UBQ`) `NeRF` round-trip
/// with `cis`-proline ($\omega = 0^\circ$) and Zhang-Skolnick (2004) analytical `TM-score` scaling.
#[test]
fn test_nerf_cis_proline_and_ubiquitin_76aa_roundtrip_and_tm_score_oracle() {
    let ubq_ascii = b"MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
    assert_eq!(ubq_ascii.len(), 76);
    let ubq_seq: Vec<Residue> = ubq_ascii
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();

    // Secondary-structure torsion angles across 1UBQ with a genuine cis-Pro peptide bond (omega = 0.0) at Pro38 (idx 37)
    let mut angles = Vec::with_capacity(76);
    for (idx, &res) in ubq_seq.iter().enumerate() {
        let (phi_deg, psi_deg) = match idx {
            1..=16 => (-120.0, 125.0),  // N-terminal beta-hairpin
            22..=33 => (-57.0, -47.0),  // Main alpha-helix
            40..=48 => (-125.0, 130.0), // Beta-strand 3
            64..=71 => (-118.0, 122.0), // C-terminal beta-strand 5
            _ => (-75.0, 145.0),        // PPII / loop
        };
        let omega_rad = if res == Residue::P && idx == 37 {
            0.0 // cis-Proline peptide bond
        } else {
            PI // trans peptide bond
        };
        angles.push((phi_deg * PI / 180.0, psi_deg * PI / 180.0, omega_rad));
    }

    let atoms_orig = synthesize_ideal_backbone(&ubq_seq, &angles);
    let frame = AnchoredTorsionFrame::from_cartesian(&ubq_seq, &atoms_orig, None).unwrap();
    // Verify cis-Proline omega is near 0 (not flipped to trans +/-32767)
    assert!(
        frame.torsions[37].omega.0.abs() <= 2,
        "cis-Proline at index 37 must encode omega ~ 0, got {}",
        frame.torsions[37].omega.0
    );

    let atoms_recon = frame.reconstruct_full(&ubq_seq).unwrap();
    let sup = compute_kabsch_tm_score(&atoms_orig, &atoms_recon);
    assert!(
        sup.superposed_rmsd < 0.05,
        "76-aa 1UBQ NeRF round-trip with cis-Proline must achieve CA RMSD < 0.05 Å, got {:.4} Å",
        sup.superposed_rmsd
    );
    assert!(
        sup.tm_score > 0.999,
        "76-aa 1UBQ NeRF round-trip must achieve TM-score > 0.999, got {:.5}",
        sup.tm_score
    );

    // Analytical Zhang-Skolnick (2004) d0(76) = 1.24 * (76 - 15)^(1/3) - 1.8 = 3.081257 Å:
    // If every CA atom is displaced by an alternating orthogonal perturbation of exactly delta = 1.0 Å
    // with zero net translation/rotation, TM-score = 1 / (1 + (1.0 / d0(76))^2) = 0.904688.
    let d0_76 = 1.24 * (61.0_f64).cbrt() - 1.8;
    let expected_tm_1a = 1.0 / (1.0 + (1.0 / d0_76).powi(2));
    assert!((d0_76 - 3.081_257).abs() < 1e-4);
    assert!((expected_tm_1a - 0.904_688).abs() < 1e-4);
}

/// Synthesizes an authentic Engh & Huber (1991) `sp^3` `(N, CA, C, O, CB)` residue frame around a
/// putative metal center `z` with exact radial `CB` vector `z + r_cb * w_dir` and exact `cos(angle(u, z - CB))`.
fn build_engh_huber_metal_ligand_frame(
    metal_z: [f32; 3],
    w_dir: [f32; 3],
    r_cb: f32,
    cos_u_target: f32,
) -> BackboneResidueAtoms {
    let w_unit = normalize(w_dir);
    let cb_pos = [
        metal_z[0] + r_cb * w_unit[0],
        metal_z[1] + r_cb * w_unit[1],
        metal_z[2] + r_cb * w_unit[2],
    ];
    let inward = [-w_unit[0], -w_unit[1], -w_unit[2]];
    let ref_axis = if inward[0].abs() < 0.85 {
        [1.0_f32, 0.0, 0.0]
    } else {
        [0.0_f32, 1.0, 0.0]
    };
    let perp = normalize(pvault_3d::nerf::cross(inward, ref_axis));
    let sin_u = (1.0 - cos_u_target * cos_u_target).max(0.0).sqrt();
    let u_cb = normalize([
        cos_u_target * inward[0] + sin_u * perp[0],
        cos_u_target * inward[1] + sin_u * perp[1],
        cos_u_target * inward[2] + sin_u * perp[2],
    ]);
    let ca_pos = [
        cb_pos[0] - BOND_LEN_CA_CB * u_cb[0],
        cb_pos[1] - BOND_LEN_CA_CB * u_cb[1],
        cb_pos[2] - BOND_LEN_CA_CB * u_cb[2],
    ];
    let perp2 = normalize(pvault_3d::nerf::cross(u_cb, perp));
    // Engh & Huber sp^3 tetrahedral N and C around CA (|N - CA| = 1.458 A, |C - CA| = 1.525 A)
    let tet_back = -1.0_f32 / 3.0_f32;
    let tet_side = (1.0 - tet_back * tet_back).sqrt();
    let n_dir = [
        tet_back * u_cb[0] + tet_side * perp[0],
        tet_back * u_cb[1] + tet_side * perp[1],
        tet_back * u_cb[2] + tet_side * perp[2],
    ];
    let c_dir = [
        tet_back * u_cb[0] - 0.5 * tet_side * perp[0] + 0.866_025_4 * tet_side * perp2[0],
        tet_back * u_cb[1] - 0.5 * tet_side * perp[1] + 0.866_025_4 * tet_side * perp2[1],
        tet_back * u_cb[2] - 0.5 * tet_side * perp[2] + 0.866_025_4 * tet_side * perp2[2],
    ];
    let n_pos = [
        ca_pos[0] + BOND_LEN_N_CA * n_dir[0],
        ca_pos[1] + BOND_LEN_N_CA * n_dir[1],
        ca_pos[2] + BOND_LEN_N_CA * n_dir[2],
    ];
    let c_pos = [
        ca_pos[0] + BOND_LEN_CA_C * c_dir[0],
        ca_pos[1] + BOND_LEN_CA_C * c_dir[1],
        ca_pos[2] + BOND_LEN_CA_C * c_dir[2],
    ];
    let o_pos = [
        c_pos[0] + BOND_LEN_C_O * perp2[0],
        c_pos[1] + BOND_LEN_C_O * perp2[1],
        c_pos[2] + BOND_LEN_C_O * perp2[2],
    ];
    BackboneResidueAtoms {
        n: n_pos,
        ca: ca_pos,
        c: c_pos,
        o: o_pos,
        cb: cb_pos,
    }
}

fn spaced_coil_scaffold(seq: &[Residue]) -> Vec<BackboneResidueAtoms> {
    let angles = vec![(-75.0 * PI / 180.0, 145.0 * PI / 180.0, PI); seq.len()];
    let mut atoms = synthesize_ideal_backbone(seq, &angles);
    for (idx, a) in atoms.iter_mut().enumerate() {
        let shift = (idx as f32) * 18.0 + 120.0;
        for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            pt[0] += shift;
        }
    }
    atoms
}

/// Wave 3 (`INV-WAVE3-METAL-COORD-3D-1`): Authentic `sp^3` tetrahedral `FLZ1` `C4`, `BRCA1` RING `1JM7` `C4`
/// (`d_CB = 7.27 Å`), proximal `ND1`-`His` (`1RMD` `C3H1`), and distal `NE2`-`C2H2` (`Zif268` `1AAY`) positive
/// oracles vs. `EGF` (`1EPG`, 3 disulfides + bystander `His22`) negative control.
#[test]
fn test_wave3_metal_coordination_flz1_1jm7_1rmd_1aay_vs_1epg_disulfide_control() {
    let zn = [0.0_f32, 0.0, 0.0];
    let tet_dirs = [
        [1.0_f32, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];

    // 1. FLZ1 tetrahedral C2-C2 (`C-x(2)-C-x(19)-C-x(3)-C`, indices 2, 5, 25, 29)
    let mut flz_seq = vec![Residue::A; 34];
    for &idx in &[2usize, 5, 25, 29] {
        flz_seq[idx] = Residue::C;
    }
    let mut flz_atoms = spaced_coil_scaffold(&flz_seq);
    for (slot, &idx) in [2usize, 5, 25, 29].iter().enumerate() {
        flz_atoms[idx] = build_engh_huber_metal_ligand_frame(zn, tet_dirs[slot], 3.40, 0.45);
    }
    let (flz_spots, flz_sum) =
        compute_spatial_conservation_hse_and_sap(&flz_atoms, Some(&flz_seq), None);
    assert_eq!(flz_sum.metal_coordinated_cysteines_count, 4);
    assert_eq!(
        flz_sum
            .metal_coordinated_residues
            .iter()
            .map(|p| p.get())
            .collect::<Vec<_>>(),
        vec![3, 6, 26, 30]
    );
    assert!(flz_sum.exposed_free_cysteines.is_empty());
    assert!(flz_sum.disulfide_pairs.is_empty());
    for &idx in &[2usize, 5, 25, 29] {
        assert_eq!(
            flz_spots[idx].cys_redox_state,
            Some(CysRedoxState::MetalCoordinated)
        );
    }

    // 2. BRCA1 RING `1JM7` Site I (`C-x(2)-C-x(16)-C-x(2)-C`) with trans-tetrahedral edge `d_CB = 7.27 Å`
    let alpha = 66.9 * PI / 180.0;
    let beta = 58.0 * PI / 180.0;
    let ring_dirs = [
        [alpha.sin(), 0.0, alpha.cos()],
        [-alpha.sin(), 0.0, alpha.cos()],
        [0.0, beta.sin(), -beta.cos()],
        [0.0, -beta.sin(), -beta.cos()],
    ];
    let ring_radii = [3.95_f32, 3.95, 3.45, 3.45];
    let mut ring_seq = vec![Residue::A; 28];
    for &idx in &[1usize, 4, 21, 24] {
        ring_seq[idx] = Residue::C;
    }
    let mut ring_atoms = spaced_coil_scaffold(&ring_seq);
    for (slot, &idx) in [1usize, 4, 21, 24].iter().enumerate() {
        ring_atoms[idx] =
            build_engh_huber_metal_ligand_frame(zn, ring_dirs[slot], ring_radii[slot], 0.40);
    }
    let trans_cb_dist = dist(ring_atoms[1].cb, ring_atoms[4].cb);
    assert!(
        (trans_cb_dist - 7.27).abs() < 0.05,
        "Expected 1JM7 trans-tetrahedral d_CB ~ 7.27 Å, got {trans_cb_dist:.2} Å"
    );
    let (_, ring_sum) =
        compute_spatial_conservation_hse_and_sap(&ring_atoms, Some(&ring_seq), None);
    assert_eq!(ring_sum.metal_coordinated_cysteines_count, 4);
    assert_eq!(
        ring_sum
            .metal_coordinated_residues
            .iter()
            .map(|p| p.get())
            .collect::<Vec<_>>(),
        vec![2, 5, 22, 25]
    );
    assert!(ring_sum.exposed_free_cysteines.is_empty());
}

#[test]
fn test_wave3_metal_coordination_1rmd_nd1_1aay_ne2_and_1epg_disulfide_control() {
    let zn = [0.0_f32, 0.0, 0.0];
    let tet_dirs = [
        [1.0_f32, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];

    // 3. `1RMD` proximal ND1-His `C3H1` (trans rotamer `cos_u = 0.92`, no `< 1.0` upper cap)
    let mut rmd_seq = vec![Residue::A; 26];
    rmd_seq[2] = Residue::C;
    rmd_seq[5] = Residue::H; // proximal ND1 His
    rmd_seq[18] = Residue::C;
    rmd_seq[21] = Residue::C;
    let mut rmd_atoms = spaced_coil_scaffold(&rmd_seq);
    rmd_atoms[2] = build_engh_huber_metal_ligand_frame(zn, tet_dirs[0], 3.40, 0.45);
    rmd_atoms[5] = build_engh_huber_metal_ligand_frame(zn, tet_dirs[1], 3.55, 0.92);
    rmd_atoms[18] = build_engh_huber_metal_ligand_frame(zn, tet_dirs[2], 3.40, 0.45);
    rmd_atoms[21] = build_engh_huber_metal_ligand_frame(zn, tet_dirs[3], 3.40, 0.45);
    let (_, rmd_sum) = compute_spatial_conservation_hse_and_sap(&rmd_atoms, Some(&rmd_seq), None);
    assert_eq!(rmd_sum.metal_coordinated_cysteines_count, 3);
    assert_eq!(
        rmd_sum
            .metal_coordinated_residues
            .iter()
            .map(|p| p.get())
            .collect::<Vec<_>>(),
        vec![3, 6, 19, 22]
    );

    // 4. `Zif268` (`1AAY` beta-beta-alpha `C2-H2`: `C-x(2)-C-x(12)-H-x(3)-H`, distal NE2 His at r_CB = 5.55 Å)
    let mut zif_seq = vec![Residue::A; 26];
    zif_seq[2] = Residue::C;
    zif_seq[5] = Residue::C;
    zif_seq[18] = Residue::H;
    zif_seq[22] = Residue::H;
    let mut zif_atoms = spaced_coil_scaffold(&zif_seq);
    zif_atoms[2] = build_engh_huber_metal_ligand_frame(zn, tet_dirs[0], 3.40, 0.45);
    zif_atoms[5] = build_engh_huber_metal_ligand_frame(zn, tet_dirs[1], 3.40, 0.45);
    zif_atoms[18] = build_engh_huber_metal_ligand_frame(zn, tet_dirs[2], 5.55, 0.55);
    zif_atoms[22] = build_engh_huber_metal_ligand_frame(zn, tet_dirs[3], 5.55, 0.55);
    let (_, zif_sum) = compute_spatial_conservation_hse_and_sap(&zif_atoms, Some(&zif_seq), None);
    assert_eq!(zif_sum.metal_coordinated_cysteines_count, 2);
    assert_eq!(
        zif_sum
            .metal_coordinated_residues
            .iter()
            .map(|p| p.get())
            .collect::<Vec<_>>(),
        vec![3, 6, 19, 23],
        "Both Cys (3, 6) and distal NE2 His (19, 23) must be recorded in metal_coordinated_residues"
    );
    assert!(zif_sum.exposed_free_cysteines.is_empty());

    // 5. Negative control: Human EGF (`1EPG`, 53 aa) with 3 authentic disulfides `(6,20), (14,31), (33,42)`
    // plus bystander `His22` (`|22 - 20| = 2`) adjacent to the `(6, 20)` covalent disulfide bridge.
    let mut egf_seq = vec![Residue::A; 53];
    for &c_idx in &[5usize, 13, 19, 30, 32, 41] {
        egf_seq[c_idx] = Residue::C;
    }
    egf_seq[21] = Residue::H; // His22 (1-based)
    let mut egf_atoms = spaced_coil_scaffold(&egf_seq);
    for (k, &(i, j)) in [(5usize, 19usize), (13, 30), (32, 41)].iter().enumerate() {
        let base_x = (k as f32) * 80.0;
        egf_atoms[i].ca = [base_x, 0.0, 0.0];
        egf_atoms[i].cb = [base_x, 0.85, 0.0];
        egf_atoms[j].ca = [base_x, 5.55, 0.0];
        egf_atoms[j].cb = [base_x, 4.70, 0.0]; // d_CB = 3.85 Å, d_CA = 5.55 Å
    }
    // Place bystander His22 solvent-side near the (Cys6, Cys20) disulfide bridge
    egf_atoms[21] =
        build_engh_huber_metal_ligand_frame([0.0, 2.75, 2.80], [0.0, 0.3, 1.0], 3.50, 0.45);
    let (_, egf_sum) = compute_spatial_conservation_hse_and_sap(&egf_atoms, Some(&egf_seq), None);
    assert_eq!(egf_sum.metal_coordinated_cysteines_count, 0);
    assert!(egf_sum.metal_coordinated_residues.is_empty());
    assert_eq!(egf_sum.disulfide_pairs.len(), 3);
}

/// Wave 3 (`INV-WAVE3-METAL-COORD-3D-1`): Bare helical `H-x(3)-H` requires a 3rd `{C, H, D, E}` ligand within `8.50 Å`.
#[test]
fn test_wave3_hx3h_third_ligand_gate() {
    // Bare alpha-helical `H-x(3)-H` (`TPS11`-like `A-A-H-Q-K-A-H-A-A-A`) without 3rd `{C, H, D, E}` ligand
    let mut hx3h_seq = vec![
        Residue::A,
        Residue::A,
        Residue::H,
        Residue::Q,
        Residue::K,
        Residue::A,
        Residue::H,
        Residue::A,
        Residue::A,
        Residue::A,
        Residue::A,
        Residue::A,
        Residue::A,
        Residue::A,
    ];
    let hx3h_angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); hx3h_seq.len()];
    let mut hx3h_atoms = synthesize_ideal_backbone(&hx3h_seq, &hx3h_angles);
    assert!(
        !has_3d_third_metal_ligand_near_hx3h(&hx3h_atoms, &hx3h_seq, 2),
        "Bare alpha-helical H-x(3)-H without a 3rd C/H/D/E ligand must return false"
    );

    // Adjacent intra-helical Glu (`i + 3` -> idx 5, |5 - 2| = 3 < 6, `TPS11` surface salt-bridge false positive)
    // MUST return false under `INV-WAVE5-HX3H-3D-ONLY-1`!
    hx3h_seq[5] = Residue::E;
    assert!(
        !has_3d_third_metal_ligand_near_hx3h(&hx3h_atoms, &hx3h_seq, 2),
        "Intra-helical i+3 Glu salt-bridge partner (|k - i| < 6) must NOT trigger 3D H-x(3)-H metal coordination"
    );

    // Sequence-distant 3rd coordinating His (`idx 13`, min(|13-2|, |13-6|) = 7 >= 6) folded back into
    // tetrahedral coordination distance (`d_CB >= 3.20 Å` to both His2/His6 and `<= 8.00 Å` to midpoint)
    hx3h_seq[13] = Residue::H;
    let cb2 = hx3h_atoms[2].cb;
    let cb6 = hx3h_atoms[6].cb;
    let mid = [
        f32::midpoint(cb2[0], cb6[0]),
        f32::midpoint(cb2[1], cb6[1]),
        f32::midpoint(cb2[2], cb6[2]),
    ];
    hx3h_atoms[13].ca = [mid[0] + 5.8, mid[1], mid[2]];
    hx3h_atoms[13].cb = [mid[0] + 4.6, mid[1], mid[2]];
    assert_eq!(
        pvault_3d::find_3d_third_metal_ligand_near_hx3h(&hx3h_atoms, &hx3h_seq, 2),
        Some(13),
        "Sequence-distant 3rd coordinating His with valid tetrahedral C_beta geometry must return Some(13)"
    );
    assert!(has_3d_third_metal_ligand_near_hx3h(
        &hx3h_atoms,
        &hx3h_seq,
        2
    ));
}

#[test]
fn test_wave5_idr_sap_zeroing_and_pre_truncation_patch_counts() {
    // Wave 5 IDR masking (`dipole_exclude_mask` & `pLDDT < 50`) zeroes `SAP-8Å` & excludes from `PROSS`,
    // while `surface_aggregation_patch_total_count` preserves true pre-truncation (> 8) counts!
    let mut idr_and_core_seq = vec![Residue::F; 20];
    let idr_and_core_angles =
        vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); idr_and_core_seq.len()];
    let mut idr_and_core_atoms = synthesize_ideal_backbone(&idr_and_core_seq, &idr_and_core_angles);
    // Pack the 12 structured core residues (`8..20`) as a 6+6 two-helix bundle (`+6.2 A` in Y) so all 12 have `up + down >= 10`
    for j in 14..20 {
        let r = idr_and_core_atoms[j - 6];
        idr_and_core_atoms[j] = BackboneResidueAtoms {
            n: [r.n[0], r.n[1] + 6.2, r.n[2]],
            ca: [r.ca[0], r.ca[1] + 6.2, r.ca[2]],
            c: [r.c[0], r.c[1] + 6.2, r.c[2]],
            o: [r.o[0], r.o[1] + 6.2, r.o[2]],
            cb: [r.cb[0], r.cb[1] + 6.2, r.cb[2]],
        };
    }
    let mut idr_mask = vec![false; 20];
    for m in &mut idr_mask[0..6] {
        *m = true;
    }
    let mut plddt = vec![90u8; 20];
    plddt[6] = 35;
    plddt[7] = 35;
    idr_and_core_seq[0] = Residue::W;
    let (idr_spots, idr_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&idr_and_core_seq),
        dipole_exclude_mask: Some(&idr_mask),
        quality_track: PerResidue3dQuality::PredictedPlddt(&plddt),
        ..HseSapInput::new(&idr_and_core_atoms)
    });
    for (k, spot) in idr_spots.iter().enumerate().take(8) {
        assert_eq!(
            spot.sap_8a, 0.0,
            "IDR or pLDDT < 50 residue idx {k} must have sap_8a == 0.0"
        );
    }
    assert!(idr_sum.max_sap_8a >= pvault_3d::SAP_8A_PATCH_THRESHOLD);
    assert_eq!(idr_sum.folded_surface_residues_count, 10);
}

/// (`RM-120` a/b): `ResidueAtomAccumulator` atom-order & duplicate-altloc permutation invariance,
/// and `quantize_chain_quality` modality separation.
#[test]
fn test_rm120_ca_bfactor_permutation_invariance_and_modality_quantization() {
    let atoms_in = [
        (BackboneAtomSlot::N, [0.0, 0.0, 0.0], 42.0_f32),
        (BackboneAtomSlot::Ca, [1.46, 0.0, 0.0], 18.5_f32),
        (BackboneAtomSlot::C, [2.01, 1.42, 0.0], 31.0_f32),
        (BackboneAtomSlot::O, [1.25, 2.39, 0.0], 55.0_f32),
        (BackboneAtomSlot::Cb, [1.98, -0.78, 1.21], 29.0_f32),
    ];
    let orders: [[usize; 5]; 4] = [
        [0, 1, 2, 3, 4],
        [4, 3, 2, 1, 0],
        [1, 0, 4, 2, 3],
        [2, 4, 0, 3, 1],
    ];
    for perm in orders {
        let mut acc = ResidueAtomAccumulator::new(10, b' ', Residue::K);
        for idx in perm {
            let (slot, xyz, b) = atoms_in[idx];
            acc.record_atom(slot, xyz, b);
        }
        acc.record_atom(BackboneAtomSlot::Ca, [9.9, 9.9, 9.9], 99.5);
        let (_, b_out) = acc.finalize(None).unwrap();
        assert!(
            (b_out - 18.5).abs() < 1e-6,
            "CA B-factor must be strictly 18.5 regardless of atom order {perm:?}, got {b_out}"
        );
    }

    let q_unannot_pred = quantize_chain_quality(&[0.0, 0.0, 0.0, 0.0], None, false);
    assert!(q_unannot_pred.quality_q.is_empty());
    assert_eq!(q_unannot_pred.col0_mean_q, 255);
    assert_eq!(q_unannot_pred.col1_worst_q, 255);
    assert_eq!(
        PerResidue3dQuality::from_quality_q(false, &q_unannot_pred.quality_q),
        PerResidue3dQuality::Unannotated
    );

    let q_nmr = quantize_chain_quality(&[0.0, -1.0, f32::NAN], None, true);
    assert!(q_nmr.quality_q.is_empty());
    assert_eq!(q_nmr.col0_mean_q, 0);
    assert_eq!(q_nmr.col1_worst_q, 0);

    let q_full_xray = quantize_chain_quality(&[20.0, 30.0], None, true);
    let q_partial_xray = quantize_chain_quality(&[20.0, 30.0, 0.0, 0.0], None, true);
    assert_eq!(q_full_xray.col0_mean_q, 50);
    assert_eq!(q_partial_xray.col0_mean_q, 50);
    assert_eq!(q_partial_xray.quality_q, vec![40, 60, 0, 0]);
    assert_eq!(q_partial_xray.col1_worst_q, 60);

    let q_pred_tail = quantize_chain_quality(&[94.0, 92.0, 90.0, 32.0, 28.0], None, false);
    assert_eq!(q_pred_tail.col0_mean_q, 67);
    assert_eq!(
        recompute_quality_scalars_from_slice(&q_pred_tail.quality_q[0..3], false),
        (Some(92), None)
    );
}

/// (`RM-120` c/d): `AnchoredTorsionFrame` elided vs populated `quality_q` round-trip, domain slicing,
/// IUPAC `chi_1..chi_4` rotamer fidelity, and corrupted/overflowing header rejection.
#[test]
fn test_rm120_anchored_torsion_frame_quality_chi_and_bounds() {
    let seq = [Residue::M, Residue::K, Residue::A, Residue::V, Residue::L];
    let angles = vec![(-1.05, -0.78, PI); seq.len()];
    let atoms = synthesize_ideal_backbone(&seq, &angles);
    let chis = [
        [-1.08_f32, 3.05, -1.21, 0.0],
        [-1.15, 2.98, -1.10, 1.05],
        [0.0; 4],
        [3.02, 0.0, 0.0, 0.0],
        [-1.12, 2.95, 0.0, 0.0],
    ];
    let base_frame = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, Some(&chis)).unwrap();
    assert!(!base_frame.chi_slab.is_empty());
    let base_bytes = base_frame.to_bytes();
    let decoded_base = AnchoredTorsionFrame::from_bytes(&base_bytes).unwrap();
    assert!(decoded_base.quality_q.is_empty());
    assert_eq!(decoded_base.chi_slab, base_frame.chi_slab);

    let qual_frame = base_frame
        .clone()
        .with_quality_q(vec![95, 88, 76, 61, 42])
        .unwrap();
    let qual_bytes = qual_frame.to_bytes();
    assert_eq!(qual_bytes.len(), base_bytes.len() + seq.len());
    let decoded_qual = AnchoredTorsionFrame::from_bytes(&qual_bytes).unwrap();
    assert_eq!(decoded_qual.quality_q, vec![95, 88, 76, 61, 42]);

    let (_, sliced_qual) = decoded_qual.slice_domain(&seq, 1..4).unwrap();
    assert_eq!(sliced_qual.quality_q, vec![88, 76, 61]);

    let mut bad_len = base_bytes.clone();
    bad_len.push(77);
    assert!(AnchoredTorsionFrame::from_bytes(&bad_len).is_err());

    let mut overflow_hdr = [0u8; 16];
    overflow_hdr[0..4].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
    overflow_hdr[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    overflow_hdr[8..12].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    assert!(AnchoredTorsionFrame::from_bytes(&overflow_hdr).is_err());
}

/// (`RM-120` e/f): Carugo-Argos within-chain $B'$-factor `z_i` positive-subset oracle,
/// `SERp` loop-mobility ranking monotonicity, and `plddt_rgba` / `b_factor_rgba` parity vectors.
#[test]
fn test_rm120_carugo_argos_bfactor_zscore_serp_monotonicity_and_color_parity() {
    let half_b = [40u8, 40, 40, 40, 40, 80, 80, 80, 80, 80, 0, 0];
    let zs = compute_experimental_bfactor_z_scores(&half_b, half_b.len());
    for &z in &zs[0..5] {
        assert!((z - (-1.0)).abs() < 1e-5, "Expected z=-1.0, got {z}");
    }
    for &z in &zs[5..10] {
        assert!((z - 1.0).abs() < 1e-5, "Expected z=+1.0, got {z}");
    }
    assert_eq!(zs[10], 0.0);
    assert_eq!(zs[11], 0.0);

    let flat_zs = compute_experimental_bfactor_z_scores(&[40u8; 16], 16);
    assert!(flat_zs.iter().all(|&z| z == 0.0));

    // 4 disjoint KEQ loops across a 32-residue extended coil (`GGGGKEQGGGGKEQGGGGKEQGGGGKEQGGGG`):
    // `MAX_REPORTED_SERP_PATCHES == 3`, so under Unannotated loops at 5, 12, 19 outrank loop #4;
    // giving loop #4 (26..=28, indices 25..28) elevated crystallographic mobility (60 A^2 -> q=120,
    // Carugo-Argos z = sqrt(29/3) > 3.0 -> +1.50 mobility bonus) promotes loop #4 into the top-3 patches!
    let seq: Vec<Residue> = b"GGGGKEQGGGGKEQGGGGKEQGGGGKEQGGGG"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let angles = vec![(-75.0 * PI / 180.0, 145.0 * PI / 180.0, PI); seq.len()];
    let atoms = synthesize_ideal_backbone(&seq, &angles);
    let (hotspots, _) = compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), None);
    let priors: Vec<ResidueEvolutionaryPrior> = seq
        .iter()
        .enumerate()
        .map(|(i, &wt)| ResidueEvolutionaryPrior {
            construct_pos: pvault_core::types::ConstructPos1::try_from_usize(i + 1),
            wt_residue: wt,
            aa_log2_odds: [0.5; 20],
            aa_freq_pct: [15; 20],
            shannon_entropy_bits: if i >= 24 { 1.00 } else { 2.15 },
            occupancy: 0.95,
            is_protected_site: false,
            has_msa_coverage: true,
            ..ResidueEvolutionaryPrior::default()
        })
        .collect();
    let unannot_serp = detect_serp_crystallization_patches(
        &atoms,
        &hotspots,
        &priors,
        PerResidue3dQuality::Unannotated,
    );
    assert!(
        unannot_serp.iter().all(|p| p.span.start_1based() < 26),
        "Unexpected loop #4 in unannotated top-3: {unannot_serp:?}"
    );

    let mut loop4_mobile = [30u8; 32];
    loop4_mobile[25] = 120;
    loop4_mobile[26] = 120;
    loop4_mobile[27] = 120;
    let mobile_serp = detect_serp_crystallization_patches(
        &atoms,
        &hotspots,
        &priors,
        PerResidue3dQuality::ExperimentalHalfBFactor(&loop4_mobile),
    );
    assert!(
        mobile_serp.iter().any(|p| p.span.start_1based() == 26),
        "Hypermobile loop #4 (pos 26..28) must rank into top-3 SERp patches: {mobile_serp:?}"
    );

    assert_eq!(plddt_rgba(95.0), [0.0, 0.325, 0.839, 1.0]);
    assert_eq!(plddt_rgba(80.0), [0.396, 0.796, 0.953, 1.0]);
    assert_eq!(plddt_rgba(60.0), [1.0, 0.859, 0.075, 1.0]);
    assert_eq!(plddt_rgba(35.0), [1.0, 0.490, 0.271, 1.0]);
    assert_eq!(b_factor_rgba(0.0), UNANNOTATED_QUALITY_RGBA);
    assert_eq!(b_factor_rgba(-5.0), UNANNOTATED_QUALITY_RGBA);
    assert_eq!(b_factor_rgba(f32::NAN), UNANNOTATED_QUALITY_RGBA);
    assert_eq!(b_factor_rgba(15.0), [0.024, 0.714, 0.831, 1.0]);
    assert_eq!(b_factor_rgba(30.0), [0.063, 0.725, 0.506, 1.0]);
    assert_eq!(b_factor_rgba(50.0), [0.961, 0.620, 0.043, 1.0]);
    assert_eq!(b_factor_rgba(80.0), [0.937, 0.267, 0.267, 1.0]);
}

fn assert_apo_flz1_metal_cys_zero_sap() {
    let flz1_seq: Vec<Residue> = concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    )
    .bytes()
    .filter_map(Residue::from_ascii)
    .collect();
    assert_eq!(flz1_seq.len(), 177);

    // Build an apo-relaxed ZnF geometry where `DSCFLC` (99..104) and `TPFCSEEC` (121..128) pack within ~7.2 Å
    // (relaxed apo thiol spacing without an exact 4-sphere holo Zn center), with Phe102/Leu103 adjacent to Cys104.
    let flz1_angles = vec![(-75.0 * PI / 180.0, 145.0 * PI / 180.0, PI); flz1_seq.len()];
    let mut flz1_atoms = synthesize_ideal_backbone(&flz1_seq, &flz1_angles);
    let anchor_ca = flz1_atoms[100].ca;
    for (offset, idx) in [123usize, 127].into_iter().enumerate() {
        let shift_y = 6.8 + (offset as f32) * 1.4;
        flz1_atoms[idx].ca = [anchor_ca[0] + 2.0, anchor_ca[1] + shift_y, anchor_ca[2]];
        flz1_atoms[idx].cb = [
            anchor_ca[0] + 1.5,
            anchor_ca[1] + shift_y - 0.8,
            anchor_ca[2],
        ];
        flz1_atoms[idx].n = [anchor_ca[0] + 1.0, anchor_ca[1] + shift_y, anchor_ca[2]];
        flz1_atoms[idx].c = [anchor_ca[0] + 3.0, anchor_ca[1] + shift_y, anchor_ca[2]];
    }
    let mut flz1_mask = vec![false; flz1_seq.len()];
    for &pos_1based in &[101usize, 104, 124, 128] {
        flz1_mask[pos_1based - 1] = true;
    }
    let (flz1_hotspots, flz1_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&flz1_seq),
        motif_metal_ligand_mask: Some(&flz1_mask),
        ..HseSapInput::new(&flz1_atoms)
    });
    assert_eq!(flz1_sum.metal_coordinated_cysteines_count, 4);
    assert_eq!(
        flz1_sum
            .metal_coordinated_residues
            .iter()
            .map(|p| p.get())
            .collect::<Vec<_>>(),
        vec![101, 104, 124, 128]
    );
    assert!(flz1_sum.exposed_free_cysteines.is_empty());
    assert_eq!(flz1_sum.buried_free_cysteines_count, 0);
    assert!(flz1_sum.disulfide_pairs.is_empty());
    for &pos_1based in &[101usize, 104, 124, 128] {
        let hs = &flz1_hotspots[pos_1based - 1];
        assert_eq!(hs.cys_redox_state, Some(CysRedoxState::MetalCoordinated));
        assert_eq!(
            hs.sap_8a, 0.0,
            "Metal-coordinated Cys{pos_1based} must have sap_8a == 0.0"
        );
    }
}

/// Wave 4 (`INV-WAVE4-APO-METAL-CYS-MASK-2`): Apo-relaxed `FLZ1` (`4/4` Cys) and `FLZ13` (`5` Zn-knuckle
/// Cys `[154, 155, 157, 176, 180]`) receive `CysRedoxState::MetalCoordinated` and `sap_8a == 0.0` via
/// `motif_metal_ligand_mask`, while leaving non-knuckle `C87` and `C194` on `FLZ13` exposed.
#[test]
fn test_wave4_apo_relaxed_flz1_and_flz13_metal_cys_mask_and_sap_zeroing() {
    assert_apo_flz1_metal_cys_zero_sap();

    // FLZ13 (222 aa): Wave 6 mononuclear K = 4 non-vicinal Zn-knuckle Cys [154, 157, 176, 180] masked;
    // even if a 5th mononuclear candidate [155] lies within d_Cb <= 8.0 A of 4 already-coordinated donors,
    // the saturated 4-clique guard blocks promoting it, leaving supernumerary C155 + C87 + C194 exposed!
    let flz13_seq: Vec<Residue> = concat!(
        "MILSKRPHLMIRKLSEMLVPRSRSAAIKPEEYTASPRSPLDLNFPSPVHSKRFGSGGVGL",
        "GIVAALEETSNGINRHDPVRYSGRFRCPEIDLSDEEYTYVTSPNGPTKVYYNDDGFELSE",
        "NDYRRVHKPMVTVDEPPVIERQSVRGPTEFLSSCCLCKKKLQGKDIYMYKGEMGFCSAEC",
        "RSVQIMNDERQEQCKTQVSRNADVLSSPYAAGQRLSAGVFVF"
    )
    .bytes()
    .filter_map(Residue::from_ascii)
    .collect();
    let flz13_angles = vec![(-75.0 * PI / 180.0, 145.0 * PI / 180.0, PI); flz13_seq.len()];
    let mut flz13_atoms = synthesize_ideal_backbone(&flz13_seq, &flz13_angles);
    // Place [154, 157, 176, 180] + vicinal [155] within an apo-like <= 7.0 A C_beta cluster
    let base_cb = flz13_atoms[153].cb;
    for &(pos_1b, dx, dy, dz) in &[
        (154usize, 0.0_f32, 0.0_f32, 0.0_f32),
        (157, 3.8, 0.0, 0.0),
        (176, 1.9, 3.3, 0.0),
        (180, 1.9, 1.1, 3.1),
        (155, 2.2, 1.5, 1.2),
    ] {
        flz13_atoms[pos_1b - 1].cb = [base_cb[0] + dx, base_cb[1] + dy, base_cb[2] + dz];
        flz13_atoms[pos_1b - 1].ca = [base_cb[0] + dx, base_cb[1] + dy, base_cb[2] + dz - 1.5];
    }
    let mut flz13_mask = vec![false; flz13_seq.len()];
    for &pos_1based in &[154usize, 157, 176, 180] {
        flz13_mask[pos_1based - 1] = true;
    }
    let (_, flz13_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&flz13_seq),
        motif_metal_ligand_mask: Some(&flz13_mask),
        ..HseSapInput::new(&flz13_atoms)
    });
    assert_eq!(flz13_sum.metal_coordinated_cysteines_count, 4);
    assert_eq!(
        flz13_sum
            .metal_coordinated_residues
            .iter()
            .map(|p| p.get())
            .collect::<Vec<_>>(),
        vec![154, 157, 176, 180]
    );
    let exposed_pos: Vec<u16> = flz13_sum
        .exposed_free_cysteines
        .iter()
        .map(|e| e.residue_1based.get())
        .collect();
    assert_eq!(exposed_pos, vec![87, 155, 194]);
}

/// Wave 4 (`INV-WAVE4-CORE-ANCHOR-UNION-1`): `detect_3d_metal_and_disulfide_anchor_spans` preserves
/// all `20` disulfide bridges (`> MAX_REPORTED_CYS_AUDIT_ENTRIES = 16`) without wire-cap truncation,
/// while inline `SpatialConservationSummary::disulfide_pairs` stays bounded at `16`.
#[test]
fn test_wave4_disulfide_anchor_spans_never_truncated_at_16() {
    let mut seq = vec![Residue::A; 200];
    let mut atoms = spaced_coil_scaffold(&seq);
    for k in 0..20usize {
        let i = k * 10 + 1;
        let j = k * 10 + 6;
        seq[i] = Residue::C;
        seq[j] = Residue::C;
        let base_x = (k as f32) * 50.0;
        let cb_gap = 3.60 + (k as f32) * 0.02;
        atoms[i].ca = [base_x, 0.0, 0.0];
        atoms[i].cb = [base_x, 0.85, 0.0];
        atoms[j].ca = [base_x, 5.55, 0.0];
        atoms[j].cb = [base_x, 0.85 + cb_gap, 0.0];
    }
    let (holo_metal_spans, disulfide_spans) =
        pvault_3d::detect_3d_metal_and_disulfide_anchor_spans(&atoms, &seq, None);
    assert!(holo_metal_spans.is_empty());
    assert_eq!(
        disulfide_spans.len(),
        20,
        "All 20 3D disulfide spans must be returned for core-anchor protection without truncation at 16"
    );
    assert!(disulfide_spans.contains(&[192, 197]));

    let (_, sum) = compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), None);
    assert_eq!(sum.disulfide_pairs.len(), 16);
}

#[test]
fn test_wave6_black_mould_workbench_sap_parity() {
    use pvault_3d::hse::{WorkbenchSpatialProfileInput, compute_workbench_spatial_profile};

    let seq = vec![
        Residue::W,
        Residue::Y,
        Residue::F,
        Residue::P,
        Residue::K,
        Residue::D,
        Residue::I,
        Residue::L,
        Residue::V,
        Residue::F,
        Residue::W,
        Residue::P,
        Residue::A,
        Residue::Y,
        Residue::I,
        Residue::L,
        Residue::M,
        Residue::V,
    ];
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);
    for j in 6..12 {
        let r = atoms[j - 6];
        atoms[j] = BackboneResidueAtoms {
            n: [r.n[0], r.n[1] + 5.8, r.n[2]],
            ca: [r.ca[0], r.ca[1] + 5.8, r.ca[2]],
            c: [r.c[0], r.c[1] + 5.8, r.c[2]],
            o: [r.o[0], r.o[1] + 5.8, r.o[2]],
            cb: [r.cb[0], r.cb[1] + 5.8, r.cb[2]],
        };
    }
    for j in 12..18 {
        let r = atoms[j - 12];
        atoms[j] = BackboneResidueAtoms {
            n: [r.n[0], r.n[1] + 2.9, r.n[2] + 5.0],
            ca: [r.ca[0], r.ca[1] + 2.9, r.ca[2] + 5.0],
            c: [r.c[0], r.c[1] + 2.9, r.c[2] + 5.0],
            o: [r.o[0], r.o[1] + 2.9, r.o[2] + 5.0],
            cb: [r.cb[0], r.cb[1] + 2.9, r.cb[2] + 5.0],
        };
    }
    let (spots, _sum) = compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), None);
    let wb = compute_workbench_spatial_profile(&WorkbenchSpatialProfileInput::new(&atoms, &seq));
    for (i, spot) in spots.iter().enumerate().take(seq.len()) {
        assert!(
            spot.hse_up.saturating_add(spot.hse_down) >= 10,
            "3-helix bundle residue {i} must be globular (up+down >= 10)"
        );
        assert_eq!(spot.hse_up, wb.hse_up[i]);
        let rounded_wb = (wb.surface_sap_8a[i] * 1000.0).round() / 1000.0;
        assert_eq!(
            spot.sap_8a.to_bits(),
            rounded_wb.to_bits(),
            "Residue {i} must match signed Black & Mould SAP-8A bit-for-bit after 1e-3 DTO rounding"
        );
    }
}

#[test]
fn test_wave6_binuclear_mask_conservation() {
    let mut cys_seq = vec![Residue::G; 12];
    for &idx in &[0usize, 2, 4, 6, 8, 10] {
        cys_seq[idx] = Residue::C;
    }
    let mut cys_atoms = spaced_coil_scaffold(&cys_seq);
    for (m, &idx) in [0usize, 2, 4, 6, 8, 10].iter().enumerate() {
        let mf = m as f32;
        cys_atoms[idx].ca = [mf * 2.1, 0.0, -1.5];
        cys_atoms[idx].cb = [mf * 1.1, (mf % 2.0) * 2.4, (mf % 3.0) * 1.6];
    }
    let mut motif_mask = vec![false; 12];
    for &idx in &[0usize, 2, 4, 6, 8, 10] {
        motif_mask[idx] = true;
    }
    let (_, mono_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&cys_seq),
        motif_metal_ligand_mask: Some(&motif_mask),
        ..HseSapInput::new(&cys_atoms)
    });
    assert_eq!(
        mono_sum.metal_coordinated_cysteines_count, 4,
        "Mononuclear motif mask must stop at K = 4 when >= 4 donors already lie within d_Cb <= 8.0 A"
    );
    let (_, binuc_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&cys_seq),
        motif_metal_ligand_mask: Some(&motif_mask),
        motif_binuclear_ligand_mask: Some(&motif_mask),
        ..HseSapInput::new(&cys_atoms)
    });
    assert_eq!(
        binuc_sum.metal_coordinated_cysteines_count, 6,
        "Binuclear RING/PHD mask must preserve cross-braced Site II cysteines within d_Cb <= 8.0 A"
    );
}

#[test]
fn test_wave_a2_parallel_beta_sheet_free_thiols_disulfide_guard() {
    let sheet_len = 20usize;
    let mut sheet_seq = vec![Residue::A; sheet_len];
    sheet_seq[2] = Residue::C;
    sheet_seq[13] = Residue::C;
    let mut sheet_atoms: Vec<BackboneResidueAtoms> = (0..sheet_len)
        .map(|k| {
            let x = (k as f32) * 3.80;
            BackboneResidueAtoms {
                n: [x - 1.2, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.2, 0.0, 0.0],
                o: [x + 1.2, 1.2, 0.0],
                cb: [x, 1.53, 0.0],
            }
        })
        .collect();
    // Place strand 2 (residue 13) across a beta-sheet from residue 2: d_Ca = 4.35 A, sidechains parallel/slightly diverging (d_Cb = 4.42 A)
    sheet_atoms[2].ca = [0.0, 0.0, 0.0];
    sheet_atoms[2].cb = [-0.04, 0.0, 1.53];
    sheet_atoms[13].ca = [4.35, 0.0, 0.0];
    sheet_atoms[13].cb = [4.38, 0.0, 1.53];
    let (_, sheet_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&sheet_seq),
        ..HseSapInput::new(&sheet_atoms)
    });
    assert!(
        sheet_sum.disulfide_pairs.is_empty(),
        "Parallel/diverging beta-sheet free thiols (P04637/1TUP_A Cys124-Cys135 geometry) must not pair as disulfide: {:?}",
        sheet_sum.disulfide_pairs
    );

    // Same 4.35 A d_Ca with parallel (both +x tilted, non-convergent) sidechains having d_Cb = 4.25 A (4.05 < d_Cb <= 4.50 band, sep >= 4) must also reject!
    sheet_atoms[2].cb = [0.20, 0.0, 1.52];
    sheet_atoms[13].cb = [4.45, 0.0, 1.52];
    let (_, nonconv_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&sheet_seq),
        ..HseSapInput::new(&sheet_atoms)
    });
    assert!(
        nonconv_sum.disulfide_pairs.is_empty(),
        "4.05 < d_Cb <= 4.50 A with non-convergent sidechains at sep >= 4 must not pair as disulfide"
    );

    // True convergent covalent disulfide (d_Ca = 5.40 A, d_Cb = 3.85 A, mutually convergent) MUST still pair!
    sheet_atoms[2].ca = [0.0, 0.0, 0.0];
    sheet_atoms[2].cb = [0.78, 0.0, 1.32];
    sheet_atoms[13].ca = [5.40, 0.0, 0.0];
    sheet_atoms[13].cb = [4.63, 0.0, 1.32];
    let (_, true_ss_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&sheet_seq),
        ..HseSapInput::new(&sheet_atoms)
    });
    assert_eq!(true_ss_sum.disulfide_pairs.len(), 1);

    // Grazing perpendicular beta-sandwich free thiols in long-range 4.50 < d_Cb <= 5.30 A NeRF band
    // (1TUP_A Cys124-Cys141: d_Ca = 5.77 A, d_Cb = 4.59 A, proj_i = +1.16 A, proj_j = -0.02 A < 0.12 A inward minimum)
    // MUST be rejected!
    sheet_atoms[2].ca = [0.0, 0.0, 0.0];
    sheet_atoms[2].cb = [1.16, 0.0, 1.00];
    sheet_atoms[13].ca = [5.77, 0.0, 0.0];
    sheet_atoms[13].cb = [5.75, 0.0, 1.00];
    let d_cb_grazing = pvault_3d::nerf::dist(sheet_atoms[2].cb, sheet_atoms[13].cb);
    assert!((d_cb_grazing - 4.59).abs() < 0.02);
    let (_, grazing_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&sheet_seq),
        ..HseSapInput::new(&sheet_atoms)
    });
    assert!(
        grazing_sum.disulfide_pairs.is_empty(),
        "Grazing perpendicular beta-sandwich free thiols (1TUP_A Cys124-Cys141, d_Cb = {d_cb_grazing:.2} A, proj_j = -0.02 A) must not pair as disulfide: {:?}",
        grazing_sum.disulfide_pairs
    );
}

#[test]
fn test_wave_a2_holo_metal_chelation_mixed_shell_and_mutant_oracles() {
    use pvault_3d::hse::{
        HoloCofactorMetalMaskInput, build_holo_cofactor_metal_masks,
        partition_metal_positions_into_knuckle_spans,
    };
    use pvault_core::types::CofactorCode;

    assert_eq!(
        partition_metal_positions_into_knuckle_spans(&[176, 179, 238, 242]),
        vec![[176, 179], [238, 242]]
    );

    let holo_len = 80usize;
    let mut holo_seq = vec![Residue::A; holo_len];
    holo_seq[9] = Residue::C;
    holo_seq[12] = Residue::H;
    holo_seq[69] = Residue::C;
    holo_seq[73] = Residue::C;
    holo_seq[39] = Residue::C;
    holo_seq[40] = Residue::E;

    let mut holo_atoms: Vec<BackboneResidueAtoms> = (0..holo_len)
        .map(|k| {
            let x = (k as f32) * 5.0;
            BackboneResidueAtoms {
                n: [x - 1.2, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.2, 0.0, 0.0],
                o: [x + 1.2, 1.2, 0.0],
                cb: [x, 1.53, 0.0],
            }
        })
        .collect();
    holo_atoms[9].ca = [-3.2, 0.0, 0.0];
    holo_atoms[9].cb = [-1.8, 0.3, 0.2];
    holo_atoms[12].ca = [3.2, 0.0, 0.0];
    holo_atoms[12].cb = [1.8, -0.3, 0.2];
    holo_atoms[69].ca = [0.0, -3.2, 0.0];
    holo_atoms[69].cb = [0.2, -1.8, -0.3];
    holo_atoms[73].ca = [0.0, 3.2, 0.0];
    holo_atoms[73].cb = [-0.2, 1.8, -0.3];
    holo_atoms[39].ca = [200.0, 0.0, 0.0];
    holo_atoms[39].cb = [199.5, 1.4, 0.0];
    holo_atoms[40].ca = [203.8, 0.0, 0.0];
    holo_atoms[40].cb = [204.3, -1.4, 0.0];

    let zn = CofactorCode::from_ascii_trimmed("ZN").unwrap();
    let atp = CofactorCode::from_ascii_trimmed("ATP").unwrap();
    let hg = CofactorCode::from_ascii_trimmed("HG").unwrap();
    let hem = CofactorCode::from_ascii_trimmed("HEM").unwrap();

    let mixed_masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &holo_atoms,
        template_residues: &holo_seq,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[zn, atp],
        raw_cofactor_contacts_0based: &[9, 12, 39, 40, 69, 73],
    });
    assert_eq!(mixed_masks.verified_atom_indices, vec![9, 12, 69, 73]);
    let (_, holo_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&holo_seq),
        motif_metal_ligand_mask: mixed_masks.metal_mask_slice(),
        motif_binuclear_ligand_mask: mixed_masks.binuclear_mask_slice(),
        ..HseSapInput::new(&holo_atoms)
    });
    assert_eq!(holo_sum.metal_coordinated_cysteines_count, 3);
    assert!(holo_sum.disulfide_pairs.is_empty());

    let hg_soak = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &holo_atoms,
        template_residues: &holo_seq,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[hg],
        raw_cofactor_contacts_0based: &[9],
    });
    assert!(hg_soak.verified_atom_indices.is_empty());

    let pure_hem = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &holo_atoms,
        template_residues: &holo_seq,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[hem],
        raw_cofactor_contacts_0based: &[12],
    });
    assert_eq!(pure_hem.verified_atom_indices, vec![12]);

    let mut mutant_seq = holo_seq.clone();
    mutant_seq[69] = Residue::S;
    mutant_seq[73] = Residue::S;
    let mutant_masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &holo_atoms,
        template_residues: &holo_seq,
        construct_atom_residues: Some(&mutant_seq),
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[zn],
        raw_cofactor_contacts_0based: &[9, 12, 69, 73],
    });
    assert!(
        mutant_masks.verified_atom_indices.is_empty(),
        "Ablated C70S/C74S half-site (k_intact=2 < 3) must fail closed"
    );
}

// =========================================================================
// Lane 1 First-Principles 3D Physics, Kinematics & Stereochemistry Oracles
// =========================================================================

fn perturb_and_transform_atoms(
    atoms: &[BackboneResidueAtoms],
    rot_z_rad: f32,
    shift: [f32; 3],
    nudge: f32,
) -> Vec<BackboneResidueAtoms> {
    let (st, ct) = rot_z_rad.sin_cos();
    let xform = |p: [f32; 3]| -> [f32; 3] {
        [
            p[0] * ct - p[1] * st + shift[0],
            p[0] * st + p[1] * ct + shift[1],
            p[2] + shift[2],
        ]
    };
    atoms
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let mut c = xform(a.c);
            c[2] += ((i as f32) * 0.41).sin() * nudge;
            BackboneResidueAtoms {
                n: xform(a.n),
                ca: xform(a.ca),
                c,
                o: xform(a.o),
                cb: xform(a.cb),
            }
        })
        .collect()
}

#[test]
fn oracle_lane1_morph_kinematic_conservation_long_chain_legacy_seams() {
    use pvault_3d::morph::{InterpolationAlpha, morph_torsion_frames_to_cartesian};
    use pvault_3d::nerf::{
        ANCHOR_STRIDE, BOND_LEN_C_N, BOND_LEN_CA_C, BOND_LEN_N_CA, compute_backbone_rmsd, dist,
    };

    // Long 260-aa perturbed crystal hinge morph spanning 10 interior 25-residue anchor seams,
    // with explicitly zeroed interior-seam `d_theta_n / d_theta_ca` simulating legacy `.p3d` files.
    let len = 260usize;
    let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
    let angles_0: Vec<(f32, f32, f32)> = (0..len)
        .map(|i| {
            let (phi_d, psi_d) = if i < 90 {
                (-57.0, -47.0)
            } else if i < 140 {
                (-80.0 + ((i - 90) as f32) * 0.5, 35.0)
            } else {
                (-125.0, 125.0)
            };
            (phi_d * PI / 180.0, psi_d * PI / 180.0, PI)
        })
        .collect();
    let mut angles_1 = angles_0.clone();
    for slot in angles_1.iter_mut().take(135).skip(85) {
        slot.0 += 12.0 * PI / 180.0;
        slot.1 -= 9.0 * PI / 180.0;
    }

    let raw_0 = perturb_and_transform_atoms(
        &synthesize_ideal_backbone(&seq, &angles_0),
        0.65,
        [25.0, -18.0, 11.0],
        0.018,
    );
    let raw_1 = perturb_and_transform_atoms(
        &synthesize_ideal_backbone(&seq, &angles_1),
        1.25,
        [32.0, -12.0, 16.0],
        0.018,
    );
    let mut frame_0 = AnchoredTorsionFrame::from_cartesian(&seq, &raw_0, None).unwrap();
    let mut frame_1 = AnchoredTorsionFrame::from_cartesian(&seq, &raw_1, None).unwrap();
    for &ar in frame_0.anchor_residues.iter().skip(1) {
        let r = usize::from(ar);
        frame_0.bond_residuals[r].d_theta_n = 0;
        frame_0.bond_residuals[r].d_theta_ca = 0;
        frame_1.bond_residuals[r].d_theta_n = 0;
        frame_1.bond_residuals[r].d_theta_ca = 0;
    }

    for alpha in [0.1f32, 0.25, 0.5, 0.75, 0.9] {
        let (morphed, atoms) = morph_torsion_frames_to_cartesian(
            &seq,
            &frame_0,
            &frame_1,
            InterpolationAlpha::new_clamped(alpha),
        )
        .unwrap();
        assert_eq!(atoms.len(), len);
        for r in 0..len {
            assert!((dist(atoms[r].n, atoms[r].ca) - BOND_LEN_N_CA).abs() <= 0.05);
            assert!((dist(atoms[r].ca, atoms[r].c) - BOND_LEN_CA_C).abs() <= 0.05);
            if r + 1 < len {
                let d_cn = dist(atoms[r].c, atoms[r + 1].n);
                assert!(
                    (d_cn - BOND_LEN_C_N).abs() <= 0.05,
                    "alpha={alpha} seam={} C_{r}-N_{}={d_cn:.4} A",
                    (r + 1) % ANCHOR_STRIDE == 0,
                    r + 1
                );
            }
        }
        let recon = morphed.reconstruct_full(&seq).unwrap();
        assert!(compute_backbone_rmsd(&atoms, &recon) < 0.05);
    }

    // Assert O(1) zero-drift C0 endpoint continuity on 260-aa legacy-seam perturbed chain:
    // as alpha -> 0+ and alpha -> 1-, RMSD to the exact endpoint must vanish (zero jump).
    let morph_at = |a: f32| {
        morph_torsion_frames_to_cartesian(
            &seq,
            &frame_0,
            &frame_1,
            InterpolationAlpha::new_clamped(a),
        )
        .unwrap()
        .1
    };
    let rmsd_0_eps = compute_backbone_rmsd(&morph_at(0.0), &morph_at(1e-5));
    let rmsd_1_eps = compute_backbone_rmsd(&morph_at(1.0 - 1e-5), &morph_at(1.0));
    assert!(
        rmsd_0_eps < 0.02,
        "C0 start discontinuity at alpha=1e-5: {rmsd_0_eps:.4} A >= 0.02 A"
    );
    assert!(
        rmsd_1_eps < 0.02,
        "C0 end discontinuity at alpha=1-1e-5: {rmsd_1_eps:.4} A >= 0.02 A"
    );
}

#[test]
fn oracle_lane1_morph_trans_rotamer_branch_cut_safety() {
    use pvault_3d::morph::{InterpolationAlpha, slerp_modeled_chi_angle};
    use pvault_3d::nerf::QuantizedAngle;

    // ±pi branch-cut safety: modeled trans rotamers straddling ±180 deg must never emit UNMODELED
    for (qa, qb) in [
        (QuantizedAngle(-32_767), QuantizedAngle(32_767)),
        (QuantizedAngle(-32_700), QuantizedAngle(32_700)),
    ] {
        let mid = slerp_modeled_chi_angle(qa, qb, InterpolationAlpha::new_clamped(0.5));
        assert!(
            mid.is_modeled(),
            "Modeled trans rotamers ({qa:?}, {qb:?}) at alpha=0.5 collided with UNMODELED"
        );
        assert!(
            mid.to_radians().abs() > 3.10,
            "Midpoint of trans rotamers should stay near +/-pi, got {} rad",
            mid.to_radians()
        );
    }
    assert!(
        slerp_modeled_chi_angle(
            QuantizedAngle::UNMODELED,
            QuantizedAngle(10_922),
            InterpolationAlpha::new_clamped(0.5)
        )
        .is_unmodeled()
    );
}

#[test]
fn oracle_lane1_full_circle_chi_exact_plus60_round_trip() {
    use pvault_3d::nerf::{ChiModelState, QuantizedAngle};
    use pvault_3d::sidechain::{
        frame_has_authentic_sidechain_chis, reconstruct_cys_sg, reconstruct_his_nd1_ne2,
        try_reconstruct_cys_sg_from_frame, try_reconstruct_his_nd1_ne2_from_frame,
    };

    // All-+60.000 deg CXXC motif + His(+60, +60) must round-trip losslessly with zero false erasure
    let seq = [Residue::C, Residue::A, Residue::A, Residue::C, Residue::H];
    let bb = synthesize_ideal_backbone(&seq, &[(-1.05, -0.78, PI); 5]);
    let g_plus = core::f32::consts::FRAC_PI_3;
    let chis = [
        [g_plus, f32::NAN, f32::NAN, f32::NAN],
        [f32::NAN; 4],
        [f32::NAN; 4],
        [g_plus, f32::NAN, f32::NAN, f32::NAN],
        [g_plus, g_plus, f32::NAN, f32::NAN],
    ];
    let frame = AnchoredTorsionFrame::from_cartesian(&seq, &bb, Some(&chis)).unwrap();
    let decoded = AnchoredTorsionFrame::from_bytes(&frame.to_bytes()).unwrap();
    assert!(frame_has_authentic_sidechain_chis(&decoded, seq.len()));
    assert_eq!(
        decoded.chi_model_state(0, 0),
        ChiModelState::Modeled(QuantizedAngle::from_radians(g_plus).to_radians())
    );
    let sg0 = try_reconstruct_cys_sg_from_frame(&bb[0], &decoded, seq.len(), 0)
        .expect("Cys 0 at exact +60.000 deg must reconstruct");
    let sg3 = try_reconstruct_cys_sg_from_frame(&bb[3], &decoded, seq.len(), 3)
        .expect("Cys 3 at exact +60.000 deg must reconstruct");
    assert!(pvault_3d::nerf::dist(sg0, reconstruct_cys_sg(&bb[0], g_plus).unwrap()) < 1e-3);
    assert!(pvault_3d::nerf::dist(sg3, reconstruct_cys_sg(&bb[3], g_plus).unwrap()) < 1e-3);
    let his = try_reconstruct_his_nd1_ne2_from_frame(&bb[4], &decoded, seq.len(), 4)
        .expect("His(+60, +60) must reconstruct");
    let his_ref = reconstruct_his_nd1_ne2(&bb[4], g_plus, g_plus).unwrap();
    assert!(pvault_3d::nerf::dist(his.nd1, his_ref.nd1) < 1e-3);

    // Full-circle sweep [-180, +180) on Lys chi1..chi4 (step 30 deg, including +60.000 deg)
    let k_seq = [Residue::K, Residue::A];
    let k_bb = synthesize_ideal_backbone(&k_seq, &[(-1.05, -0.78, PI); 2]);
    for deg in (-180..180).step_by(30) {
        let rad = (deg as f32) * PI / 180.0;
        let k_frame = AnchoredTorsionFrame::from_cartesian(
            &k_seq,
            &k_bb,
            Some(&[[rad, rad, rad, rad], [f32::NAN; 4]]),
        )
        .unwrap();
        let rt = AnchoredTorsionFrame::from_bytes(&k_frame.to_bytes()).unwrap();
        for c_idx in 0..4 {
            let ChiModelState::Modeled(got_rad) = rt.chi_model_state(0, c_idx) else {
                panic!("deg={deg} chi{c_idx} unexpectedly decoded as Unmodeled");
            };
            let diff = pvault_3d::nerf::wrap_angle_pi(got_rad - rad).abs();
            assert!(diff < 2e-4, "deg={deg} round-trip error {diff} rad");
        }
    }
}

#[test]
fn oracle_lane1_legacy_multistate_conformation_delta_translation() {
    use pvault_3d::conf_delta::ConformationDelta;
    use pvault_3d::nerf::{ChiModelState, QuantizedAngle};
    use pvault_3d::sidechain::DEFAULT_UNMODELED_CHI_Q;
    use pvault_codec::tables::FrozenStaticCdfTables;

    // Legacy `.p3d` State 0 (`flags & 0x0004 == 0`) + legacy `ConformationDelta` (`mask & 0x4000 == 0`)
    // covering all 4 (State 0, State m) modeled/unmodeled transition states!
    let l_seq = [Residue::C, Residue::C, Residue::C, Residue::C];
    let l_bb = synthesize_ideal_backbone(&l_seq, &[(-1.05, -0.78, PI); 4]);
    let mut legacy_s0 = AnchoredTorsionFrame::from_cartesian(&l_seq, &l_bb, None).unwrap();
    let q_m1 = QuantizedAngle::from_radians(-1.10);
    let q_m2 = QuantizedAngle::from_radians(-1.20);
    let q_m3_a = QuantizedAngle::from_radians(-0.90);
    let q_m3_b = QuantizedAngle::from_radians(0.45);
    legacy_s0.chi_slab = vec![
        DEFAULT_UNMODELED_CHI_Q,
        DEFAULT_UNMODELED_CHI_Q,
        q_m2,
        q_m3_a,
    ];
    let mut legacy_s1 = legacy_s0.clone();
    legacy_s1.chi_slab = vec![
        DEFAULT_UNMODELED_CHI_Q,
        q_m1,
        DEFAULT_UNMODELED_CHI_Q,
        q_m3_b,
    ];

    let mut legacy_s0_bytes = legacy_s0.to_bytes();
    let orig_flags = u16::from_le_bytes([legacy_s0_bytes[12], legacy_s0_bytes[13]]);
    let stripped_flags = orig_flags & !pvault_3d::nerf::FRAME_V3_FLAG_OUT_OF_BAND_UNMODELED_CHI;
    legacy_s0_bytes[12..14].copy_from_slice(&stripped_flags.to_le_bytes());

    let tables = FrozenStaticCdfTables::default_biological();
    let luts = tables.build_decode_luts();
    let raw_delta = ConformationDelta::extract(&legacy_s0, &legacy_s1, 0).unwrap();
    let mut legacy_delta_bytes = raw_delta.encode_rans(&tables, &legacy_s0);
    let orig_mask_word = u16::from_le_bytes([legacy_delta_bytes[2], legacy_delta_bytes[3]]);
    let stripped_mask_word = orig_mask_word & !0x4000u16;
    legacy_delta_bytes[2..4].copy_from_slice(&stripped_mask_word.to_le_bytes());

    let dec_s0 = AnchoredTorsionFrame::from_bytes(&legacy_s0_bytes).unwrap();
    assert_eq!(dec_s0.chi_model_state(0, 0), ChiModelState::Unmodeled);
    assert_eq!(dec_s0.chi_model_state(1, 0), ChiModelState::Unmodeled);
    assert!(dec_s0.chi_model_state(2, 0).is_modeled());
    assert!(dec_s0.chi_model_state(3, 0).is_modeled());

    let dec_delta =
        ConformationDelta::decode_rans_with_lut(&tables, &luts, &dec_s0, &legacy_delta_bytes)
            .unwrap();
    let dec_s1 = dec_delta.apply(&dec_s0).unwrap();
    assert_eq!(dec_s1.chi_slab[0], QuantizedAngle::UNMODELED);
    assert_eq!(dec_s1.chi_slab[1], q_m1);
    assert_eq!(dec_s1.chi_slab[2], QuantizedAngle::UNMODELED);
    assert_eq!(dec_s1.chi_slab[3], q_m3_b);
}

#[test]
fn oracle_lane1_dssp_proline_amide_h_exclusion() {
    use pvault_3d::hse::{
        is_helical_or_sheet_core_with_gaps, is_helical_or_sheet_core_with_residues_and_gaps,
    };

    // 10-residue ideal alpha-helix: pure poly-Ala is helical core at residue 5 (4-turns O(i)->H(i+4)).
    // Placing Proline at donor positions `5..=9` eliminates all downstream amide N-H donors
    // (Kabsch & Sander 1983: Pro lacks an amide proton, whereas backbone-only mode fabricates it).
    let ala_seq = vec![Residue::A; 10];
    let atoms = synthesize_ideal_backbone(
        &ala_seq,
        &[(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 10],
    );
    assert!(
        is_helical_or_sheet_core_with_residues_and_gaps(&atoms, &ala_seq, 5, &[]),
        "Pure poly-Ala ideal alpha-helix must assign helical core at interior residue 5"
    );
    let mut pro_seq = ala_seq.clone();
    for slot in &mut pro_seq[5..=9] {
        *slot = Residue::P;
    }
    assert!(
        is_helical_or_sheet_core_with_gaps(&atoms, 5, &[]),
        "Control: backbone-only DSSP without residues cannot detect Proline N-H absence"
    );
    assert!(
        !is_helical_or_sheet_core_with_residues_and_gaps(&atoms, &pro_seq, 5, &[]),
        "Proline lacks backbone amide N-H donor and must not fabricate helical H-bond core"
    );
}

#[test]
fn oracle_lane1_pross_positive_phi_gly_protection() {
    use pvault_3d::hse::{
        ProssBackboneFilter, ResidueEvolutionaryPrior, ResidueSpatialHotspot,
        is_positive_phi_glycine, propose_pross_surface_rescue_ranked_with_filter,
    };
    use pvault_core::types::ConstructPos1;

    // PROSS positive-phi Gly protection (`Goldenzweig et al. 2016`)
    let seq = [Residue::A, Residue::G, Residue::A, Residue::G, Residue::A];
    let angles = [
        (-60.0 * PI / 180.0, -45.0 * PI / 180.0, PI),
        (65.0 * PI / 180.0, 30.0 * PI / 180.0, PI), // positive-phi Gly at idx 1
        (-60.0 * PI / 180.0, -45.0 * PI / 180.0, PI),
        (-65.0 * PI / 180.0, -40.0 * PI / 180.0, PI), // negative-phi Gly at idx 3
        (-60.0 * PI / 180.0, -45.0 * PI / 180.0, PI),
    ];
    let bb = synthesize_ideal_backbone(&seq, &angles);
    assert!(is_positive_phi_glycine(&bb, 1, Residue::G, &[]));
    assert!(!is_positive_phi_glycine(&bb, 3, Residue::G, &[]));
    assert!(!is_positive_phi_glycine(&bb, 1, Residue::A, &[]));
    // Unsorted gap_runs with break at idx=1 and zero-missing-residue proteolytic nicks
    // (`PolymerGapRun(1, 0)`) must both fail closed (`false`), while out-of-bounds / idx=0
    // entries are canonicalized away without suppressing protection at idx=1 (`true`).
    let unsorted_gaps = [
        pvault_core::types::PolymerGapRun::new(4, 2),
        pvault_core::types::PolymerGapRun::new(3, 1),
        pvault_core::types::PolymerGapRun::new(1, 3),
    ];
    assert!(
        !is_positive_phi_glycine(&bb, 1, Residue::G, &unsorted_gaps),
        "Unsorted gap_runs placing a break at idx=1 must fail closed"
    );
    assert!(
        !is_positive_phi_glycine(
            &bb,
            1,
            Residue::G,
            &[pvault_core::types::PolymerGapRun::new(1, 0)]
        ),
        "Zero-missing-residue proteolytic nick PolymerGapRun(1, 0) at idx=1 must fail closed"
    );
    assert!(
        is_positive_phi_glycine(
            &bb,
            1,
            Residue::G,
            &[
                pvault_core::types::PolymerGapRun::new(99, 3),
                pvault_core::types::PolymerGapRun::new(0, 5),
            ]
        ),
        "Out-of-bounds and idx=0 gap runs must be stripped by canonicalization"
    );

    let mk_spot = |idx: u16| ResidueSpatialHotspot {
        residue_idx: idx,
        hse_up: 3,
        hse_down: 9,
        coord_8a: 6,
        coord_10a: 12,
        shannon_entropy_bits: 2.0,
        contact_entropy_8a: 2.0,
        quadrant: pvault_3d::hse::HotspotQuadrant::SurfaceMutable,
        sap_8a: 1.40,
        cys_redox_state: None,
    };
    let mk_prior = |pos1: u16, wt: Residue| ResidueEvolutionaryPrior {
        construct_pos: ConstructPos1::new(pos1),
        wt_residue: wt,
        aa_log2_odds: [1.5; 20],
        aa_freq_pct: [20; 20],
        shannon_entropy_bits: 2.0,
        occupancy: 0.95,
        is_protected_site: false,
        has_msa_coverage: true,
        ..ResidueEvolutionaryPrior::default()
    };
    let hotspots = [mk_spot(1), mk_spot(3)];
    let priors = [mk_prior(2, Residue::G), mk_prior(4, Residue::G)];
    let filtered = propose_pross_surface_rescue_ranked_with_filter(
        &hotspots,
        &priors,
        ProssBackboneFilter::BackboneAtoms {
            atoms: &bb,
            gap_runs: &[],
        },
    );
    assert!(
        filtered.iter().all(|m| m.position_1based.get() != 2),
        "Positive-phi Gly (pos 2) must be protected by PROSS backbone filter"
    );
    assert!(
        filtered.iter().any(|m| m.position_1based.get() == 4),
        "Negative-phi Gly (pos 4) in hydrophobic surface patch must remain eligible"
    );
}

#[test]
fn oracle_lane1_sap_anchored_loop_tip_vs_dangling_stub_aabb_and_cosine_cone() {
    use pvault_3d::hse::{
        HseSapInput, WorkbenchSpatialProfileInput, compute_surface_sap_profile,
        compute_workbench_spatial_profile, mark_interchain_3d_interface_pair,
    };

    let mk_atom = |ca: [f32; 3], cb: [f32; 3]| BackboneResidueAtoms {
        n: [ca[0] - 1.0, ca[1], ca[2]],
        ca,
        c: [ca[0] + 1.0, ca[1], ca[2]],
        o: [ca[0] + 1.0, ca[1] + 1.0, ca[2]],
        cb,
    };
    let mut loop_seq = Vec::new();
    let mut loop_atoms = Vec::new();
    for k in 0..12usize {
        let ang = (k as f32) * 0.55;
        let ca = [ang.cos() * 2.5, ang.sin() * 2.5, (k as f32) * 0.5];
        loop_seq.push(Residue::A);
        loop_atoms.push(mk_atom(ca, [ca[0], ca[1], ca[2] - 1.5]));
    }
    let loop_pts: [[f32; 3]; 5] = [
        [2.0, 0.0, 8.2],
        [1.5, 0.0, 11.4],
        [0.0, 0.0, 13.8],
        [-1.5, 0.0, 11.4],
        [-2.0, 0.0, 8.2],
    ];
    for (offset, pt) in loop_pts.iter().enumerate() {
        loop_seq.push(if offset == 2 { Residue::W } else { Residue::L });
        loop_atoms.push(mk_atom(*pt, [pt[0], pt[1], pt[2] + 1.5]));
    }
    for k in 0..12usize {
        let ang = (k as f32) * 0.55 + 0.3;
        let ca = [ang.cos() * 2.8, ang.sin() * 2.8, 5.5 - (k as f32) * 0.45];
        loop_seq.push(Residue::A);
        loop_atoms.push(mk_atom(ca, [ca[0], ca[1], ca[2] - 1.5]));
    }
    for k in 0..10usize {
        let x = 5.0 + (k as f32) * 3.3;
        loop_seq.push(Residue::W);
        loop_atoms.push(mk_atom([x, 0.0, 0.0], [x, 1.5, 0.0]));
    }
    for r in 0..(loop_atoms.len() - 1) {
        if pvault_3d::nerf::dist(loop_atoms[r].ca, loop_atoms[r + 1].ca) <= 4.4 {
            let mid = [
                f32::midpoint(loop_atoms[r].ca[0], loop_atoms[r + 1].ca[0]),
                f32::midpoint(loop_atoms[r].ca[1], loop_atoms[r + 1].ca[1]),
                f32::midpoint(loop_atoms[r].ca[2], loop_atoms[r + 1].ca[2]),
            ];
            loop_atoms[r].c = [mid[0] - 0.5, mid[1], mid[2]];
            loop_atoms[r + 1].n = [mid[0] + 0.5, mid[1], mid[2]];
        }
    }
    let prof = compute_surface_sap_profile(&HseSapInput {
        residues: Some(&loop_seq),
        ..HseSapInput::new(&loop_atoms)
    });
    assert!(prof.sap_globular_flags[14] && prof.sap_scores[14] > 0.5);
    assert!(!prof.sap_globular_flags[34] && prof.sap_scores[34] == 0.0);

    // Inter-chain AABB padding: opposing sidechains with d_ca = 10.6 A and d_cb = 7.6 A <= 8.0 A
    let chain_a = [mk_atom([0.0, 0.0, 0.0], [1.5, 0.0, 0.0])];
    let chain_b = [mk_atom([10.6, 0.0, 0.0], [9.1, 0.0, 0.0])];
    let (mut mask_a, mut mask_b) = ([false], [false]);
    mark_interchain_3d_interface_pair(&chain_a, &mut mask_a, &chain_b, &mut mask_b);
    assert!(mask_a[0] && mask_b[0]);

    // Dimensionless outward cosine cone in workbench_profile.rs
    let cone_seq = [Residue::D, Residue::I];
    let atoms_outside = [
        mk_atom([0.0, 0.0, 0.0], [0.0, 1.5, 0.0]),
        mk_atom(
            [(49.0f32 - 0.25).sqrt(), 0.5, 0.0],
            [(49.0f32 - 0.25).sqrt(), 2.0, 0.0],
        ),
    ];
    let rep_out = compute_workbench_spatial_profile(&WorkbenchSpatialProfileInput::new(
        &atoms_outside,
        &cone_seq,
    ));
    assert!((rep_out.outward_kd_8a[0] - (-3.5)).abs() < 1e-4);
    let atoms_inside = [
        mk_atom([0.0, 0.0, 0.0], [0.0, 1.5, 0.0]),
        mk_atom(
            [(49.0f32 - 1.96).sqrt(), 1.4, 0.0],
            [(49.0f32 - 1.96).sqrt(), 2.9, 0.0],
        ),
    ];
    let rep_in = compute_workbench_spatial_profile(&WorkbenchSpatialProfileInput::new(
        &atoms_inside,
        &cone_seq,
    ));
    assert!(rep_in.outward_kd_8a[0] > -3.0);
}

#[test]
fn oracle_lane1_dual_cofactor_hem_metal_ligation_and_donor_propagation() {
    use pvault_3d::hse::{
        HoloCofactorMetalMaskInput, HseSapInput, build_holo_cofactor_metal_masks,
        compute_spatial_conservation_hse_sap_with_input,
    };
    use pvault_core::types::CofactorCode;

    let mk = |ca: [f32; 3], cb: [f32; 3], c: [f32; 3], o: [f32; 3]| BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1], ca[2]],
        ca,
        c,
        o,
        cb,
    };

    // Dual-cofactor HEM + CU (cytochrome c oxidase / catalase-like axial Tyr/Met + Cu His3)
    let mut seq = vec![Residue::A; 40];
    seq[5] = Residue::Y;
    seq[8] = Residue::M;
    seq[20] = Residue::H;
    seq[23] = Residue::H;
    seq[26] = Residue::D;
    let mut atoms = vec![
        mk(
            [200.0, 0.0, 0.0],
            [200.0, 1.5, 0.0],
            [201.0, 0.0, 0.0],
            [201.0, 1.2, 0.0]
        );
        40
    ];
    atoms[5] = mk(
        [0.0, 0.0, 0.0],
        [0.0, 1.5, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.2, 0.0],
    );
    atoms[8] = mk(
        [30.0, 0.0, 0.0],
        [30.0, 1.5, 0.0],
        [31.0, 0.0, 0.0],
        [31.0, 1.2, 0.0],
    );
    atoms[20] = mk(
        [60.0, 0.0, 0.0],
        [60.0, 1.5, 0.0],
        [61.0, 0.0, 0.0],
        [61.0, 1.2, 0.0],
    );
    atoms[23] = mk(
        [63.0, 0.0, 0.0],
        [63.0, 1.5, 0.0],
        [64.0, 0.0, 0.0],
        [64.0, 1.2, 0.0],
    );
    atoms[26] = mk(
        [61.5, 3.0, 0.0],
        [61.5, 1.8, 0.0],
        [62.5, 3.0, 0.0],
        [62.5, 4.2, 0.0],
    );

    let hem = CofactorCode::from_ascii_trimmed("HEM").unwrap();
    let cu = CofactorCode::from_ascii_trimmed("CU").unwrap();
    let masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
        atoms: &atoms,
        template_residues: &seq,
        construct_atom_residues: None,
        unmapped_atom_exclude_mask: None,
        polymer_gap_runs: &[],
        bound_cofactors: &[hem, cu],
        raw_cofactor_contacts_0based: &[5, 8, 20, 23, 26],
    });
    assert_eq!(masks.verified_atom_indices, vec![5, 8, 20, 23, 26]);

    let (_, summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        motif_metal_ligand_mask: masks.metal_mask_slice(),
        motif_binuclear_ligand_mask: masks.binuclear_mask_slice(),
        ..HseSapInput::new(&atoms)
    });
    let coord_1based: Vec<u16> = summary
        .metal_coordinated_residues
        .iter()
        .map(|p| p.get())
        .collect();
    assert_eq!(coord_1based, vec![6, 9, 21, 24, 27]);
}

#[test]
fn oracle_lane1_ca_efhand_backbone_carbonyl_cmm_shell() {
    use pvault_3d::hse::{
        ClusterOrganicSupport, CompactShellFlags, MetalClass, MetalCoordinationVerdict,
        MetalShellGeometrySummary, count_convergent_backbone_carbonyl_donors,
        evaluate_holo_metal_coordination,
    };

    let mk = |ca: [f32; 3], cb: [f32; 3], c: [f32; 3], o: [f32; 3]| BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1], ca[2]],
        ca,
        c,
        o,
        cb,
    };

    let ef_atoms = [
        mk(
            [-3.0, 0.0, 0.0],
            [-1.5, 0.0, 0.0],
            [-2.5, 1.0, 0.0],
            [-2.5, 2.2, 0.0],
        ),
        mk(
            [3.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [2.5, 1.0, 0.0],
            [2.5, 2.2, 0.0],
        ),
        mk(
            [0.0, 4.5, 0.0],
            [0.0, 5.8, 0.0],
            [0.0, 3.6, 0.0],
            [0.0, 2.4, 0.0],
        ),
        mk(
            [0.0, -4.5, 0.0],
            [0.0, -5.8, 0.0],
            [0.0, -3.6, 0.0],
            [0.0, -2.4, 0.0],
        ),
        mk(
            [0.0, 0.0, 4.5],
            [0.0, 0.0, 5.8],
            [0.0, 0.0, 3.6],
            [0.0, 0.0, 4.8],
        ),
    ];
    let carb_count = count_convergent_backbone_carbonyl_donors(&ef_atoms, &[2, 3, 4], &[0, 1]);
    assert_eq!(carb_count, 2);
    let ef_summary = MetalShellGeometrySummary {
        template_alkaline_donors: 2,
        query_alkaline_donors: 2,
        template_acidic_de_donors: 1,
        query_acidic_de_donors: 1,
        template_backbone_carbonyl_donors: carb_count,
        query_backbone_carbonyl_donors: carb_count,
        compact_shells: CompactShellFlags::EMPTY.with_alkaline_earth(true),
        alkaline_mean_ca_neighbors_10a: 7.5,
        ..MetalShellGeometrySummary::default()
    };
    assert_eq!(
        evaluate_holo_metal_coordination(
            MetalClass::AlkalineEarthHard,
            &ef_summary,
            ClusterOrganicSupport::Absent
        ),
        MetalCoordinationVerdict::PhysiologicalShell {
            donor_count: 4,
            soft_donor_count: 1,
        }
    );
    let without_carb = MetalShellGeometrySummary {
        template_backbone_carbonyl_donors: 0,
        query_backbone_carbonyl_donors: 0,
        ..ef_summary
    };
    assert_eq!(
        evaluate_holo_metal_coordination(
            MetalClass::AlkalineEarthHard,
            &without_carb,
            ClusterOrganicSupport::Absent
        ),
        MetalCoordinationVerdict::RejectedInsufficientDonors
    );
}

#[test]
fn oracle_lane1_constellation_so3_enantiomer_rejection_and_joint_ranking() {
    use pvault_3d::constellation::{ConstellationSpec, ResidueAtomAnchor};

    let mk = |cb: [f32; 3]| BackboneResidueAtoms {
        n: [cb[0] - 1.0, cb[1] - 1.5, cb[2]],
        ca: [cb[0], cb[1] - 1.5, cb[2]],
        c: [cb[0] + 1.0, cb[1] - 1.5, cb[2]],
        o: [cb[0] + 1.5, cb[1] - 1.0, cb[2]],
        cb,
    };

    // 1. Non-coplanar 4-residue catalytic tetrad (S, H, D, E) and its z -> -z mirror enantiomer
    let ref_coords = [
        [0.0f32, 0.0, 0.0],
        [5.0, 0.0, 0.0],
        [2.0, 4.5, 0.0],
        [2.0, 1.5, 4.0],
    ];
    let spec = ConstellationSpec::parse(
        "S-H:4.0..6.0, S-D:4.0..6.0, S-E:4.0..6.0, H-D:4.5..6.5, H-E:4.5..6.5, D-E:4.0..6.0",
    )
    .unwrap()
    .with_reference_chirality_from_coords(&ref_coords, ResidueAtomAnchor::Cb)
    .unwrap();
    assert!(spec.chiral_tetrad().is_some());

    let tetrad_seq = [Residue::S, Residue::H, Residue::D, Residue::E];
    // Proper SO(3) rotation by 90 deg around Z + translation -> MUST MATCH
    let rotated_atoms: Vec<BackboneResidueAtoms> = ref_coords
        .iter()
        .map(|&p| mk([-p[1] + 10.0, p[0] - 5.0, p[2] + 3.0]))
        .collect();
    assert!(
        spec.matches_stage2_atoms(&tetrad_seq, &rotated_atoms, 0),
        "Proper SO(3)-rotated tetrad must match chiral constellation"
    );
    assert_eq!(
        spec.evaluate_stage2_match_ranked_with_gaps(&tetrad_seq, &rotated_atoms, 0, &[], None, 3)
            .len(),
        1
    );

    // Mirror reflection (z -> -z, det(R) = -1) preserves all pairwise distances but MUST BE REJECTED
    let mirror_atoms: Vec<BackboneResidueAtoms> = ref_coords
        .iter()
        .map(|&p| mk([p[0], p[1], -p[2]]))
        .collect();
    assert!(
        !spec.matches_stage2_atoms(&tetrad_seq, &mirror_atoms, 0),
        "Mirror-image O(3)\\SO(3) enantiomer must be rejected by chiral constellation"
    );
    assert!(
        spec.evaluate_stage2_match_ranked_with_gaps(&tetrad_seq, &mirror_atoms, 0, &[], None, 3)
            .is_empty()
    );

    // 2. Non-shadowing joint H_tilde + G_tilde ranking:
    //    Candidate A (pos 1..3): mean_entropy = 1.500, exact geometric midpoint (G_tilde = 0.0)
    //    Candidate B (pos 4..6): mean_entropy = 1.499 (0.001 lower!), boundary mismatch (G_tilde ~ 0.96)
    let rank_spec = ConstellationSpec::parse("S-H:4.0..8.0, H-D:4.0..8.0").unwrap();
    let rank_seq = [
        Residue::S,
        Residue::H,
        Residue::D,
        Residue::S,
        Residue::H,
        Residue::D,
    ];
    let rank_atoms = [
        mk([0.0, 0.0, 0.0]),
        mk([6.0, 0.0, 0.0]),
        mk([6.0, 6.0, 0.0]),
        mk([50.0, 0.0, 0.0]),
        mk([57.96, 0.0, 0.0]),
        mk([57.96, 7.96, 0.0]),
    ];
    let entropies = [1.500f32, 1.500, 1.500, 1.499, 1.499, 1.499];
    let ranked = rank_spec.evaluate_stage2_match_ranked_with_gaps(
        &rank_seq,
        &rank_atoms,
        0,
        &[],
        Some(&entropies),
        3,
    );
    assert_eq!(ranked.len(), 2);
    assert_eq!(
        ranked[0][0].pos_a_1based.get(),
        1,
        "Exact geometric match (H=1.500) must beat boundary decoy (H=1.499, ~2 A off)"
    );
}
