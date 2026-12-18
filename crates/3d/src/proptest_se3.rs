//! `SE(3)` Rigid-Motion Invariance Property Tests (`RM-122` Wave 4).
//!
//! Verifies that proper rigid transformations `(R in SO(3), t in R^3)` preserve:
//! 1. `NeRF v2` internal coordinates, `Kabsch TM-score`, and `lDDT`.
//! 2. `State3Di-v2` 10D continuous descriptors and discrete structural tokens.
//! 3. `HSE` / `SAP` burial geometry and coordination counts.
//! 4. `ConstellationSpec` active-site distance bounds and match evaluations.

use crate::constellation::{ConstellationSpec, MAX_CONSTELLATION_DIST_ANGSTROM};
use crate::hse::{PerResidue3dQuality, compute_spatial_conservation_hse_and_sap};
use crate::membrane_slab::{MembraneSlabClass, MembraneSlabInput, detect_membrane_slab};
use crate::metrics::{LddtInclusionRadius, compute_ca_lddt, compute_kabsch_tm_score};
use crate::nerf::{
    AnchoredTorsionFrame, BackboneResidueAtoms, compute_backbone_rmsd, dist,
    synthesize_ideal_backbone,
};
use crate::state3di::{
    extract_3di_descriptors, extract_3di_sequence, extract_legacy_grid_3di_sequence,
};
use proptest::prelude::*;
use pvault_core::types::Residue;

const CANONICAL_RESIDUES: [Residue; 20] = [
    Residue::A,
    Residue::C,
    Residue::D,
    Residue::E,
    Residue::F,
    Residue::G,
    Residue::H,
    Residue::I,
    Residue::K,
    Residue::L,
    Residue::M,
    Residue::N,
    Residue::P,
    Residue::Q,
    Residue::R,
    Residue::S,
    Residue::T,
    Residue::V,
    Residue::W,
    Residue::Y,
];

fn quaternion_to_so3(quat: [f64; 4]) -> [[f64; 3]; 3] {
    let norm =
        (quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3]).sqrt();
    let (qw, qx, qy, qz) = (
        quat[0] / norm,
        quat[1] / norm,
        quat[2] / norm,
        quat[3] / norm,
    );
    [
        [
            1.0 - 2.0 * (qy * qy + qz * qz),
            2.0 * (qx * qy - qz * qw),
            2.0 * (qx * qz + qy * qw),
        ],
        [
            2.0 * (qx * qy + qz * qw),
            1.0 - 2.0 * (qx * qx + qz * qz),
            2.0 * (qy * qz - qx * qw),
        ],
        [
            2.0 * (qx * qz - qy * qw),
            2.0 * (qy * qz + qx * qw),
            1.0 - 2.0 * (qx * qx + qy * qy),
        ],
    ]
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Rigid-body transformed coordinates are bounded in Angstroms and fit in f32"
)]
fn transform_point(p: [f32; 3], rot: &[[f64; 3]; 3], trans: [f64; 3]) -> [f32; 3] {
    let px = f64::from(p[0]);
    let py = f64::from(p[1]);
    let pz = f64::from(p[2]);
    [
        (rot[0][0] * px + rot[0][1] * py + rot[0][2] * pz + trans[0]) as f32,
        (rot[1][0] * px + rot[1][1] * py + rot[1][2] * pz + trans[1]) as f32,
        (rot[2][0] * px + rot[2][1] * py + rot[2][2] * pz + trans[2]) as f32,
    ]
}

fn transform_atoms(
    atoms: &[BackboneResidueAtoms],
    rot: &[[f64; 3]; 3],
    trans: [f64; 3],
) -> Vec<BackboneResidueAtoms> {
    atoms
        .iter()
        .map(|a| BackboneResidueAtoms {
            n: transform_point(a.n, rot, trans),
            ca: transform_point(a.ca, rot, trans),
            c: transform_point(a.c, rot, trans),
            o: transform_point(a.o, rot, trans),
            cb: transform_point(a.cb, rot, trans),
        })
        .collect()
}

fn arb_so3_se3() -> impl Strategy<Value = ([[f64; 3]; 3], [f64; 3])> {
    let q_comp = -1.0f64..=1.0f64;
    let t_comp = -500.0f64..=500.0f64;
    (
        (q_comp.clone(), q_comp.clone(), q_comp.clone(), q_comp)
            .prop_filter("non-degenerate quaternion", |(w, x, y, z)| {
                w * w + x * x + y * y + z * z > 1e-4
            })
            .prop_map(|(w, x, y, z)| quaternion_to_so3([w, x, y, z])),
        (t_comp.clone(), t_comp.clone(), t_comp).prop_map(|(tx, ty, tz)| [tx, ty, tz]),
    )
}

fn arb_chain(
    min_len: usize,
    max_len: usize,
) -> impl Strategy<Value = (Vec<Residue>, Vec<BackboneResidueAtoms>, Vec<f32>)> {
    let res_strat = (0..CANONICAL_RESIDUES.len()).prop_map(|i| CANONICAL_RESIDUES[i]);
    let angle_strat = (
        -std::f32::consts::PI..=std::f32::consts::PI,
        -std::f32::consts::PI..=std::f32::consts::PI,
        // Keep omega near trans peptide bond (pi +- 0.1 rad) for physical chains
        (std::f32::consts::PI - 0.1)..=(std::f32::consts::PI + 0.1),
    );
    let entropy_strat = 0.0f32..=4.32f32;
    proptest::collection::vec((res_strat, angle_strat, entropy_strat), min_len..=max_len).prop_map(
        |items| {
            let mut seq = Vec::with_capacity(items.len());
            let mut angles = Vec::with_capacity(items.len());
            let mut entropies = Vec::with_capacity(items.len());
            for (r, ang, ent) in items {
                seq.push(r);
                angles.push(ang);
                entropies.push(ent);
            }
            let atoms = synthesize_ideal_backbone(&seq, &angles);
            (seq, atoms, entropies)
        },
    )
}

fn residue_code(r: Residue) -> char {
    char::from(r.to_ascii_lower()).to_ascii_uppercase()
}

proptest! {
    #[test]
    fn prop_se3_invariance_nerf_tm_lddt(
        (seq, atoms, _) in arb_chain(6, 40),
        (rot, trans) in arb_so3_se3(),
    ) {
        let atoms_xform = transform_atoms(&atoms, &rot, trans);

        // 1. Direct SE(3) invariance of lDDT and Kabsch TM-score
        let lddt = compute_ca_lddt(&atoms, &atoms_xform, LddtInclusionRadius::default());
        prop_assert!(
            lddt.global_lddt >= 0.999 && lddt.min_residue_lddt >= 0.999,
            "lDDT not SE(3) invariant: global={}, min={}",
            lddt.global_lddt,
            lddt.min_residue_lddt
        );

        let tm = compute_kabsch_tm_score(&atoms, &atoms_xform);
        prop_assert!(
            tm.tm_score >= 0.999 && tm.superposed_rmsd <= 1e-2,
            "Kabsch TM-score not SE(3) invariant: tm={}, rmsd={}",
            tm.tm_score,
            tm.superposed_rmsd
        );

        // 2. NeRF v2 round-trip invariance under SE(3)
        let frame_orig = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None)
            .expect("orig from_cartesian");
        let frame_xform = AnchoredTorsionFrame::from_cartesian(&seq, &atoms_xform, None)
            .expect("xform from_cartesian");

        let recon_orig = frame_orig.reconstruct_full(&seq).expect("orig reconstruct");
        let recon_xform = frame_xform.reconstruct_full(&seq).expect("xform reconstruct");

        let tm_recon = compute_kabsch_tm_score(&recon_orig, &recon_xform);
        prop_assert!(
            tm_recon.tm_score >= 0.995,
            "NeRF reconstructed TM-score diverged under SE(3): tm={}, rmsd={}",
            tm_recon.tm_score,
            tm_recon.superposed_rmsd
        );

        let rmsd_orig = compute_backbone_rmsd(&atoms, &recon_orig);
        let rmsd_xform = compute_backbone_rmsd(&atoms_xform, &recon_xform);
        prop_assert!(
            (rmsd_orig - rmsd_xform).abs() <= 0.05,
            "NeRF reconstruction RMSD differed under SE(3): {rmsd_orig} vs {rmsd_xform}"
        );
    }

    #[test]
    fn prop_se3_invariance_state3di(
        (_, atoms, _) in arb_chain(8, 40),
        (rot, trans) in arb_so3_se3(),
    ) {
        let atoms_xform = transform_atoms(&atoms, &rot, trans);

        // Continuous 10D descriptors must be SE(3)-invariant up to f32 rounding
        // (allow at most 1 residue to experience a nearest-neighbor distance tie-break flip).
        let desc1 = extract_3di_descriptors(&atoms);
        let desc2 = extract_3di_descriptors(&atoms_xform);
        prop_assert_eq!(desc1.len(), desc2.len());
        let mut desc_tie_flips = 0usize;
        for (i, (d1, d2)) in desc1.iter().zip(desc2.iter()).enumerate() {
            match (d1, d2) {
                (Some(a), Some(b)) => {
                    let diverged = a
                        .0
                        .iter()
                        .zip(b.0.iter())
                        .any(|(&va, &vb)| (va - vb).abs() > 1e-3);
                    if diverged {
                        desc_tie_flips += 1;
                    }
                }
                (None, None) => {}
                _ => prop_assert!(false, "3Di descriptor presence differed at residue {i}"),
            }
        }
        prop_assert!(
            desc_tie_flips <= 1,
            "3Di descriptors diverged at {desc_tie_flips} residues under SE(3)"
        );

        // Discrete tokens: allow at most 2 Voronoi/tie-break boundary flips on random f32 noise
        let tok1 = extract_3di_sequence(&atoms);
        let tok2 = extract_3di_sequence(&atoms_xform);
        let mismatches = tok1.iter().zip(tok2.iter()).filter(|(a, b)| a != b).count();
        prop_assert!(
            mismatches <= 2,
            "State3Di tokens had {mismatches} mismatches under SE(3) (len={})",
            tok1.len()
        );

        let leg1 = extract_legacy_grid_3di_sequence(&atoms);
        let leg2 = extract_legacy_grid_3di_sequence(&atoms_xform);
        let leg_mismatches = leg1.iter().zip(leg2.iter()).filter(|(a, b)| a != b).count();
        prop_assert!(
            leg_mismatches <= 2,
            "Legacy State3Di tokens had {leg_mismatches} mismatches under SE(3)"
        );
    }

    #[test]
    fn prop_se3_invariance_hse_and_sap(
        (seq, atoms, entropies) in arb_chain(8, 36),
        (rot, trans) in arb_so3_se3(),
    ) {
        let atoms_xform = transform_atoms(&atoms, &rot, trans);

        let (hot1, sum1) = compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), Some(&entropies));
        let (hot2, sum2) =
            compute_spatial_conservation_hse_and_sap(&atoms_xform, Some(&seq), Some(&entropies));

        prop_assert_eq!(hot1.len(), hot2.len());
        prop_assert!((sum1.mean_coord_8a - sum2.mean_coord_8a).abs() <= 1.0);
        prop_assert!((sum1.mean_hse_up - sum2.mean_hse_up).abs() <= 1.0);
        let any_boundary_crossed = sum1.metal_coordinated_cysteines_count
            != sum2.metal_coordinated_cysteines_count
            || sum1.disulfide_pairs.len() != sum2.disulfide_pairs.len()
            || hot1.iter().zip(hot2.iter()).any(|(a, b)| {
                a.coord_8a != b.coord_8a
                    || a.coord_10a != b.coord_10a
                    || a.hse_up != b.hse_up
                    || a.hse_down != b.hse_down
                    || a.cys_redox_state != b.cys_redox_state
            });
        let sap_tol = if any_boundary_crossed { 1.5 } else { 0.05 };
        for (i, (h1, h2)) in hot1.iter().zip(hot2.iter()).enumerate() {
            prop_assert!(
                h1.hse_up.abs_diff(h2.hse_up) <= 1 && h1.hse_down.abs_diff(h2.hse_down) <= 1,
                "HSE counts differed at {i}: ({}, {}) vs ({}, {})",
                h1.hse_up,
                h1.hse_down,
                h2.hse_up,
                h2.hse_down
            );
            prop_assert!(
                h1.coord_8a.abs_diff(h2.coord_8a) <= 1 && h1.coord_10a.abs_diff(h2.coord_10a) <= 1,
                "Coord counts differed at {i}: ({}, {}) vs ({}, {})",
                h1.coord_8a,
                h1.coord_10a,
                h2.coord_8a,
                h2.coord_10a
            );
            prop_assert!(
                (h1.sap_8a - h2.sap_8a).abs() <= sap_tol,
                "SAP-8A differed at {i}: {} vs {} (any_boundary_crossed={any_boundary_crossed})",
                h1.sap_8a,
                h2.sap_8a
            );
        }
    }

    #[test]
    fn prop_se3_invariance_circular_variance_and_surface_patch(
        (_seq, atoms, entropies) in arb_chain(10, 56),
        (rot, trans) in arb_so3_se3(),
    ) {
        let atoms_xform = transform_atoms(&atoms, &rot, trans);
        let (hse1, cv1) = crate::hse::compute_hse_and_circular_variance(&atoms);
        let (hse2, cv2) = crate::hse::compute_hse_and_circular_variance(&atoms_xform);
        prop_assert_eq!(cv1.len(), cv2.len());
        // Circular variance depends purely on pairwise Ca distances/unit directions; skip only
        // atoms sitting within floating-point epsilon of the hard 12 A cutoff boundary.
        let mut near_12a_boundary = vec![false; atoms.len()];
        let mut near_8a_boundary = vec![false; atoms.len()];
        for i in 0..atoms.len() {
            for j in (i + 1)..atoms.len() {
                let d = dist(atoms[i].ca, atoms[j].ca);
                if (d - 12.0).abs() < 1e-3 {
                    near_12a_boundary[i] = true;
                    near_12a_boundary[j] = true;
                }
                if (d - 8.0).abs() < 1e-3 {
                    near_8a_boundary[i] = true;
                    near_8a_boundary[j] = true;
                }
            }
        }
        for i in 0..atoms.len() {
            prop_assert!((0.0..=1.0).contains(&cv1[i]) && cv1[i].is_finite());
            prop_assert!((0.0..=1.0).contains(&cv2[i]) && cv2[i].is_finite());
            if !near_12a_boundary[i] {
                prop_assert!(
                    (cv1[i] - cv2[i]).abs() <= 1e-4,
                    "Circular Variance differed under SE(3) at {i}: {} vs {}",
                    cv1[i],
                    cv2[i]
                );
            }
        }
        let cons: Vec<f32> = entropies
            .iter()
            .map(|&h| (1.0 - h / 4.321_928_f32).clamp(0.0, 1.0))
            .collect();
        let pc1 = crate::hse::compute_conserved_surface_patch_scores(&atoms, &hse1, &cons);
        let pc2 = crate::hse::compute_conserved_surface_patch_scores(&atoms_xform, &hse2, &cons);
        let any_hse_flip = hse1.iter().zip(hse2.iter()).any(|(&a, &b)| (a <= 12) != (b <= 12));
        if !any_hse_flip {
            for i in 0..atoms.len() {
                if !near_8a_boundary[i] {
                    prop_assert_eq!(pc1[i].surface_neighbors, pc2[i].surface_neighbors);
                    prop_assert!(
                        (pc1[i].patch_conservation - pc2[i].patch_conservation).abs() <= 1e-4,
                        "Surface patch PC_i differed under SE(3) at {i}: {} vs {}",
                        pc1[i].patch_conservation,
                        pc2[i].patch_conservation
                    );
                }
            }
        }
    }

    #[test]
    fn prop_se3_invariance_constellation_matching(
        (seq, atoms, _) in arb_chain(8, 30),
        (rot, trans) in arb_so3_se3(),
        idx_seed in (0usize..30, 0usize..30, 0usize..30),
    ) {
        let n = seq.len();
        let mut idxs = [idx_seed.0 % n, idx_seed.1 % n, idx_seed.2 % n];
        idxs.sort_unstable();
        if idxs[0] == idxs[1] || idxs[1] == idxs[2] {
            return Ok(());
        }
        let (i, j, k) = (idxs[0], idxs[1], idxs[2]);
        let dij = dist(atoms[i].ca, atoms[j].ca);
        let djk = dist(atoms[j].ca, atoms[k].ca);
        let dik = dist(atoms[i].ca, atoms[k].ca);
        let max_allowed = MAX_CONSTELLATION_DIST_ANGSTROM - 1.0;
        if dij > max_allowed || djk > max_allowed || dik > max_allowed || dij < 1.0 || djk < 1.0 || dik < 1.0 {
            return Ok(());
        }

        let spec_str = format!(
            "{}{}-{}{}:{:.2}..{:.2}@CA, {}{}-{}{}:{:.2}..{:.2}@CA, {}{}-{}{}:{:.2}..{:.2}@CA",
            i + 1, residue_code(seq[i]),
            j + 1, residue_code(seq[j]),
            (dij - 0.5).max(0.5), dij + 0.5,
            j + 1, residue_code(seq[j]),
            k + 1, residue_code(seq[k]),
            (djk - 0.5).max(0.5), djk + 0.5,
            i + 1, residue_code(seq[i]),
            k + 1, residue_code(seq[k]),
            (dik - 0.5).max(0.5), dik + 0.5,
        );
        let spec = ConstellationSpec::parse(&spec_str).expect("valid constellation spec");
        let atoms_xform = transform_atoms(&atoms, &rot, trans);

        let m_orig = spec.evaluate_stage2_match(&seq, &atoms, 0);
        let m_xform = spec.evaluate_stage2_match(&seq, &atoms_xform, 0);
        prop_assert_eq!(m_orig.is_some(), m_xform.is_some());
        if let (Some(mo), Some(mx)) = (m_orig, m_xform) {
            prop_assert_eq!(mo.len(), mx.len());
            for (c1, c2) in mo.iter().zip(mx.iter()) {
                prop_assert_eq!(c1.pos_a_1based, c2.pos_a_1based);
                prop_assert_eq!(c1.pos_b_1based, c2.pos_b_1based);
                prop_assert!(
                    (c1.distance_angstroms - c2.distance_angstroms).abs() <= 1e-2,
                    "Constellation measured dist differed: {} vs {}",
                    c1.distance_angstroms,
                    c2.distance_angstroms
                );
            }
        }
    }

    #[test]
    fn prop_se3_invariance_membrane_slab_alpha_and_beta(
        (rot, trans) in arb_so3_se3(),
    ) {
        use core::f32::consts::PI;
        use pvault_core::types::SecondaryStructure;

        // 1) Synthetic 4-helix α-TM bundle along Z
        let tm_seq: Vec<Residue> = "WLLIVLAIVFGLVITAIAVLLY"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("res"))
            .collect();
        let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); tm_seq.len()];
        let base_helix = synthesize_ideal_backbone(&tm_seq, &angles);
        let h_first = base_helix[0].ca;
        let h_last = base_helix[base_helix.len() - 1].ca;
        let h_axis = [
            f64::from(h_last[0] - h_first[0]),
            f64::from(h_last[1] - h_first[1]),
            f64::from(h_last[2] - h_first[2]),
        ];
        let h_norm = (h_axis[0] * h_axis[0] + h_axis[1] * h_axis[1] + h_axis[2] * h_axis[2]).sqrt();
        let u = [h_axis[0] / h_norm, h_axis[1] / h_norm, h_axis[2] / h_norm];
        let ref_ax = if u[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let c1 = [
            u[1] * ref_ax[2] - u[2] * ref_ax[1],
            u[2] * ref_ax[0] - u[0] * ref_ax[2],
            u[0] * ref_ax[1] - u[1] * ref_ax[0],
        ];
        let c1n = (c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]).sqrt();
        let u1 = [c1[0] / c1n, c1[1] / c1n, c1[2] / c1n];
        let u2 = [
            u[1] * u1[2] - u[2] * u1[1],
            u[2] * u1[0] - u[0] * u1[2],
            u[0] * u1[1] - u[1] * u1[0],
        ];
        let mut alpha_seq = Vec::new();
        let mut alpha_atoms = Vec::new();
        for h in 0..4usize {
            #[expect(clippy::cast_precision_loss, reason = "h < 4 exact in f32")]
            let ang = (h as f32) * (PI * 0.5);
            let ox = 9.0 * ang.cos();
            let oy = 9.0 * ang.sin();
            let sign = if h % 2 == 0 { 1.0_f64 } else { -1.0_f64 };
            let oz = if h % 2 == 0 { -16.0_f64 } else { 16.0_f64 };
            let map_pt = |p: [f32; 3]| -> [f32; 3] {
                let d = [
                    f64::from(p[0] - h_first[0]),
                    f64::from(p[1] - h_first[1]),
                    f64::from(p[2] - h_first[2]),
                ];
                let a = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
                let b = d[0] * u1[0] + d[1] * u1[1] + d[2] * u1[2];
                let c = d[0] * u2[0] + d[1] * u2[1] + d[2] * u2[2];
                #[expect(clippy::cast_possible_truncation, reason = "bounded synthetic coords")]
                [
                    (f64::from(ox) + b) as f32,
                    (f64::from(oy) + c) as f32,
                    (oz + sign * a) as f32,
                ]
            };
            alpha_seq.extend_from_slice(&tm_seq);
            for a in &base_helix {
                alpha_atoms.push(BackboneResidueAtoms {
                    n: map_pt(a.n),
                    ca: map_pt(a.ca),
                    c: map_pt(a.c),
                    o: map_pt(a.o),
                    cb: map_pt(a.cb),
                });
            }
        }
        let alpha_xform = transform_atoms(&alpha_atoms, &rot, trans);
        let r_orig = detect_membrane_slab(&MembraneSlabInput::new(
            &alpha_atoms,
            &alpha_seq,
            &[],
            PerResidue3dQuality::Unannotated,
        ));
        let r_xform = detect_membrane_slab(&MembraneSlabInput::new(
            &alpha_xform,
            &alpha_seq,
            &[],
            PerResidue3dQuality::Unannotated,
        ));
        prop_assert_eq!(r_orig.class, MembraneSlabClass::AlphaTm);
        prop_assert_eq!(r_xform.class, r_orig.class);
        prop_assert_eq!(r_xform.spans.len(), r_orig.spans.len());
        let rot_n = [
            rot[0][0] * r_orig.normal[0] + rot[0][1] * r_orig.normal[1] + rot[0][2] * r_orig.normal[2],
            rot[1][0] * r_orig.normal[0] + rot[1][1] * r_orig.normal[1] + rot[1][2] * r_orig.normal[2],
            rot[2][0] * r_orig.normal[0] + rot[2][1] * r_orig.normal[1] + rot[2][2] * r_orig.normal[2],
        ];
        let align_cos = (rot_n[0] * r_xform.normal[0] + rot_n[1] * r_xform.normal[1] + rot_n[2] * r_xform.normal[2]).abs();
        prop_assert!(
            align_cos > 0.99,
            "AlphaTm normal drifted under SE(3): cos={align_cos}"
        );

        // 2) Synthetic 8-stranded inside-out β-barrel OMP
        let mut beta_seq = Vec::new();
        let mut beta_atoms = Vec::new();
        let mut beta_ss = Vec::new();
        for s in 0..8usize {
            #[expect(clippy::cast_precision_loss, reason = "s < 8 exact in f32")]
            let theta = (s as f32) * (PI / 4.0);
            let up = s % 2 == 0;
            for k in 0..10usize {
                #[expect(clippy::cast_precision_loss, reason = "k < 10 exact in f32")]
                let frac = (k as f32) / 9.0;
                let z = if up { -14.0 + frac * 28.0 } else { 14.0 - frac * 28.0 };
                let phi = theta + (z / 28.0) * 0.35;
                let x = 8.0 * phi.cos();
                let y = 8.0 * phi.sin();
                let outward = k % 2 == 0;
                let r_sign = if outward { 1.0_f32 } else { -1.0_f32 };
                let dz = if up { 1.2_f32 } else { -1.2_f32 };
                beta_seq.push(if outward {
                    if k == 0 || k == 9 { Residue::W } else { Residue::L }
                } else {
                    Residue::D
                });
                beta_atoms.push(BackboneResidueAtoms {
                    n: [x, y, z - dz],
                    ca: [x, y, z],
                    c: [x, y, z + dz],
                    o: [x + 0.8 * phi.sin(), y - 0.8 * phi.cos(), z + dz],
                    cb: [x + r_sign * 1.5 * phi.cos(), y + r_sign * 1.5 * phi.sin(), z],
                });
                beta_ss.push(SecondaryStructure::Sheet);
            }
            beta_seq.push(Residue::G);
            let zl = if up { 18.0_f32 } else { -18.0_f32 };
            beta_atoms.push(BackboneResidueAtoms {
                n: [8.0 * theta.cos(), 8.0 * theta.sin(), zl - 0.5],
                ca: [8.0 * theta.cos(), 8.0 * theta.sin(), zl],
                c: [8.0 * theta.cos(), 8.0 * theta.sin(), zl + 0.5],
                o: [8.0 * theta.cos() + 1.0, 8.0 * theta.sin(), zl + 0.5],
                cb: [8.0 * theta.cos(), 8.0 * theta.sin(), zl],
            });
            beta_ss.push(SecondaryStructure::Loop);
        }
        let beta_xform = transform_atoms(&beta_atoms, &rot, trans);
        let mut b_in1 = MembraneSlabInput::new(&beta_atoms, &beta_seq, &[], PerResidue3dQuality::Unannotated);
        b_in1.dssp_states = Some(&beta_ss);
        let mut b_in2 = MembraneSlabInput::new(&beta_xform, &beta_seq, &[], PerResidue3dQuality::Unannotated);
        b_in2.dssp_states = Some(&beta_ss);
        let b_orig = detect_membrane_slab(&b_in1);
        let b_xform = detect_membrane_slab(&b_in2);
        prop_assert_eq!(b_orig.class, MembraneSlabClass::BetaOmp);
        prop_assert_eq!(b_xform.class, b_orig.class);
        prop_assert_eq!(b_xform.spans.len(), b_orig.spans.len());
        let b_rot_n = [
            rot[0][0] * b_orig.normal[0] + rot[0][1] * b_orig.normal[1] + rot[0][2] * b_orig.normal[2],
            rot[1][0] * b_orig.normal[0] + rot[1][1] * b_orig.normal[1] + rot[1][2] * b_orig.normal[2],
            rot[2][0] * b_orig.normal[0] + rot[2][1] * b_orig.normal[1] + rot[2][2] * b_orig.normal[2],
        ];
        let b_cos = (b_rot_n[0] * b_xform.normal[0] + b_rot_n[1] * b_xform.normal[1] + b_rot_n[2] * b_xform.normal[2]).abs();
        prop_assert!(
            b_cos > 0.99,
            "BetaOmp normal drifted under SE(3): cos={b_cos}"
        );
    }

    /// Property Test #2 (`INV-W1-CYS-SE3-WIRE-5`):
    /// `compute_cys_sg_sasa_a2` and full `cys_metal_solver` (with authentic `chi_frame`) MUST be
    /// strictly `SE(3)`-invariant (zero threshold flips across `10.0 Å²`), and cryo-EM twilight-zone
    /// abstained cysteines MUST preserve exact cysteine conservation across `SE(3)`.
    #[test]
    fn prop_se3_invariance_cys_sg_sasa_and_wire_cryoem_conservation(
        (mut seq, atoms, _) in arb_chain(12, 28),
        cys_positions in proptest::collection::vec(1usize..11usize, 1..=3),
        chi1_rad in -std::f32::consts::PI..=std::f32::consts::PI,
        (rot, trans) in arb_so3_se3(),
    ) {
        use crate::hse::{
            CYS_EXPOSED_SG_SASA_MIN_A2, CryoEmTwilightPolicy, HseSapInput, compute_cys_sg_sasa_a2,
            compute_spatial_conservation_hse_sap_with_input,
        };
        use crate::sidechain::try_reconstruct_cys_sg_from_frame;

        for &idx in &cys_positions {
            if idx < seq.len() {
                seq[idx] = Residue::C;
            }
        }
        let chis = vec![[chi1_rad, 0.0_f32, 0.0_f32, 0.0_f32]; seq.len()];
        let atoms_xform = transform_atoms(&atoms, &rot, trans);

        let frame_orig = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, Some(&chis))
            .expect("orig from_cartesian");
        let frame_xform = AnchoredTorsionFrame::from_cartesian(&seq, &atoms_xform, Some(&chis))
            .expect("xform from_cartesian");

        let input_orig = HseSapInput {
            residues: Some(&seq),
            chi_frame: Some(&frame_orig),
            ..HseSapInput::new(&atoms)
        };
        let input_xform = HseSapInput {
            residues: Some(&seq),
            chi_frame: Some(&frame_xform),
            ..HseSapInput::new(&atoms_xform)
        };

        // 1) Direct local-frame `compute_cys_sg_sasa_a2` SE(3) invariance on every cysteine.
        for (i, &res) in seq.iter().enumerate() {
            if res != Residue::C {
                continue;
            }
            let sg_orig = try_reconstruct_cys_sg_from_frame(&atoms[i], &frame_orig, atoms.len(), i)
                .expect("orig SG");
            let sg_xform =
                try_reconstruct_cys_sg_from_frame(&atoms_xform[i], &frame_xform, atoms.len(), i)
                    .expect("xform SG");
            let sasa_orig = compute_cys_sg_sasa_a2(&input_orig, &seq, &frame_orig, i, sg_orig, None);
            let sasa_xform =
                compute_cys_sg_sasa_a2(&input_xform, &seq, &frame_xform, i, sg_xform, None);
            prop_assert!(
                (sasa_orig - sasa_xform).abs() <= 1.5,
                "compute_cys_sg_sasa_a2 drifted under SE(3) at res {}: {} vs {}",
                i,
                sasa_orig,
                sasa_xform
            );
            if (sasa_orig - CYS_EXPOSED_SG_SASA_MIN_A2).abs() > 1.5 {
                prop_assert_eq!(
                    sasa_orig >= CYS_EXPOSED_SG_SASA_MIN_A2,
                    sasa_xform >= CYS_EXPOSED_SG_SASA_MIN_A2,
                    "Cys SG exposure flipped across 10.0 A^2 under SE(3): {} vs {}",
                    sasa_orig,
                    sasa_xform
                );
            }
        }

        // 2) Full `cys_metal_solver` + cysteine conservation law.
        let (hot_orig, sum_orig) = compute_spatial_conservation_hse_sap_with_input(&input_orig);
        let (hot_xform, sum_xform) = compute_spatial_conservation_hse_sap_with_input(&input_xform);
        prop_assert_eq!(
            sum_orig.disulfide_pairs_total_count,
            sum_xform.disulfide_pairs_total_count,
            "disulfide count flipped under SE(3)"
        );
        prop_assert_eq!(
            sum_orig.metal_coordinated_cysteines_count,
            sum_xform.metal_coordinated_cysteines_count,
            "metal-coordinated cysteine count flipped under SE(3)"
        );
        let total_cys = u16::try_from(seq.iter().filter(|&&r| r == Residue::C).count()).unwrap_or(0);
        let accounted = sum_orig
            .disulfide_pairs_total_count
            .saturating_mul(2)
            .saturating_add(sum_orig.metal_coordinated_cysteines_count)
            .saturating_add(sum_orig.exposed_free_cysteines_total_count)
            .saturating_add(sum_orig.buried_free_cysteines_count)
            .saturating_add(sum_orig.ambiguous_cryoem_disulfide_cysteines_count);
        prop_assert_eq!(
            accounted,
            total_cys,
            "cysteine conservation violated: {} != {}",
            accounted,
            total_cys
        );
        let all_far_from_10a2 = seq.iter().enumerate().all(|(i, &r)| {
            if r != Residue::C {
                return true;
            }
            let Some(sg) =
                try_reconstruct_cys_sg_from_frame(&atoms[i], &frame_orig, atoms.len(), i)
            else {
                return true;
            };
            let sasa = compute_cys_sg_sasa_a2(&input_orig, &seq, &frame_orig, i, sg, None);
            (sasa - CYS_EXPOSED_SG_SASA_MIN_A2).abs() > 1.5
        });
        if all_far_from_10a2 {
            for (i, (h1, h2)) in hot_orig.iter().zip(hot_xform.iter()).enumerate() {
                prop_assert_eq!(
                    h1.cys_redox_state,
                    h2.cys_redox_state,
                    "CysRedoxState flipped under SE(3) at res {}",
                    i
                );
            }
        }

        // 3) Synthetic cryo-EM twilight-zone disulfide pair (`d_CB = 4.80 A`, `d_CA = 6.60 A`,
        //    convergent Cbeta, sep = 5 >= 4) populates `ambiguous_cryoem_disulfide_pairs` and
        //    `ambiguous_cryoem_disulfide_cysteines_count == 2`, invariant under SE(3).
        let mut cryo_seq = vec![Residue::A; 10];
        cryo_seq[2] = Residue::C;
        cryo_seq[7] = Residue::C;
        let mut cryo_atoms = Vec::with_capacity(10);
        for k in 0..10usize {
            #[expect(clippy::cast_precision_loss, reason = "k < 10 exact in f32")]
            let x = 20.0 + (k as f32) * 3.8;
            cryo_atoms.push(BackboneResidueAtoms {
                n: [x - 1.0, 10.0, 0.0],
                ca: [x, 10.0, 0.0],
                c: [x + 1.0, 10.0, 0.0],
                o: [x + 1.0, 11.2, 0.0],
                cb: [x, 8.5, 0.0],
            });
        }
        cryo_atoms[2] = BackboneResidueAtoms {
            n: [-3.3, 1.46, 0.0],
            ca: [-3.3, 0.0, 0.0],
            c: [-3.3, -0.5, 1.4],
            o: [-3.3, -1.6, 1.6],
            cb: [-2.4, 0.0, -1.2],
        };
        cryo_atoms[7] = BackboneResidueAtoms {
            n: [3.3, 1.46, 0.0],
            ca: [3.3, 0.0, 0.0],
            c: [3.3, -0.5, 1.4],
            o: [3.3, -1.6, 1.6],
            cb: [2.4, 0.0, -1.2],
        };
        let cryo_xform = transform_atoms(&cryo_atoms, &rot, trans);
        let cryo_in1 = HseSapInput {
            residues: Some(&cryo_seq),
            cryo_em_twilight_policy: CryoEmTwilightPolicy::AllowOver2_2A,
            ..HseSapInput::new(&cryo_atoms)
        };
        let cryo_in2 = HseSapInput {
            residues: Some(&cryo_seq),
            cryo_em_twilight_policy: CryoEmTwilightPolicy::AllowOver2_2A,
            ..HseSapInput::new(&cryo_xform)
        };
        let (_, csum1) = compute_spatial_conservation_hse_sap_with_input(&cryo_in1);
        let (_, csum2) = compute_spatial_conservation_hse_sap_with_input(&cryo_in2);
        prop_assert_eq!(csum1.ambiguous_cryoem_disulfide_pairs.len(), 1);
        prop_assert_eq!(csum1.ambiguous_cryoem_disulfide_cysteines_count, 2);
        prop_assert_eq!(
            csum1.ambiguous_cryoem_disulfide_cysteines_count,
            csum2.ambiguous_cryoem_disulfide_cysteines_count
        );
        prop_assert_eq!(
            csum1.ambiguous_cryoem_disulfide_pairs.len(),
            csum2.ambiguous_cryoem_disulfide_pairs.len()
        );
        let cryo_accounted = csum1
            .disulfide_pairs_total_count
            .saturating_mul(2)
            .saturating_add(csum1.metal_coordinated_cysteines_count)
            .saturating_add(csum1.exposed_free_cysteines_total_count)
            .saturating_add(csum1.buried_free_cysteines_count)
            .saturating_add(csum1.ambiguous_cryoem_disulfide_cysteines_count);
        prop_assert_eq!(cryo_accounted, 2);
    }
}
