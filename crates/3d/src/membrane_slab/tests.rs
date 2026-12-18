#![expect(
    clippy::cast_precision_loss,
    reason = "Deterministic synthetic 3D geometry unit tests"
)]

use super::*;
use crate::nerf::synthesize_ideal_backbone;
use core::f32::consts::PI;

fn make_oriented_helix(
    seq: &[Residue],
    origin: [f32; 3],
    axis_dir: [f32; 3],
) -> Vec<BackboneResidueAtoms> {
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
    let mut atoms = synthesize_ideal_backbone(seq, &angles);
    if atoms.len() < 2 {
        return atoms;
    }
    let first = atoms[0].ca;
    let last = atoms[atoms.len() - 1].ca;
    let raw_axis = [
        f64::from(last[0] - first[0]),
        f64::from(last[1] - first[1]),
        f64::from(last[2] - first[2]),
    ];
    let src_axis = normalize_f64(raw_axis).expect("non-degenerate helix axis");
    let target = normalize_f64([
        f64::from(axis_dir[0]),
        f64::from(axis_dir[1]),
        f64::from(axis_dir[2]),
    ])
    .expect("target axis");

    let (u1, u2) = scoring::orthonormal_tangent_basis_f64(src_axis);
    let (t1, t2) = scoring::orthonormal_tangent_basis_f64(target);

    let transform = |pt: [f32; 3]| -> [f32; 3] {
        let delta = [
            f64::from(pt[0] - first[0]),
            f64::from(pt[1] - first[1]),
            f64::from(pt[2] - first[2]),
        ];
        let proj_ax = dot_f64(delta, src_axis);
        let proj_t1 = dot_f64(delta, u1);
        let proj_t2 = dot_f64(delta, u2);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "synthetic coordinates within +/- 200 A fit in f32"
        )]
        [
            (f64::from(origin[0]) + proj_ax * target[0] + proj_t1 * t1[0] + proj_t2 * t2[0]) as f32,
            (f64::from(origin[1]) + proj_ax * target[1] + proj_t1 * t1[1] + proj_t2 * t2[1]) as f32,
            (f64::from(origin[2]) + proj_ax * target[2] + proj_t1 * t1[2] + proj_t2 * t2[2]) as f32,
        ]
    };

    for atom in &mut atoms {
        atom.n = transform(atom.n);
        atom.ca = transform(atom.ca);
        atom.c = transform(atom.c);
        atom.o = transform(atom.o);
        atom.cb = transform(atom.cb);
    }
    atoms
}

fn build_synthetic_alpha_bundle(
    include_polar_tm: bool,
) -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
    let mut seq = Vec::new();
    let mut atoms = Vec::new();
    let tm_hydro: Vec<Residue> = "WLLIVLAIVFGLVITAIAVLLY"
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("res"))
        .collect();
    let tm_polar: Vec<Residue> = "STNQSTNQAAGSTNQSTNQAST"
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("res"))
        .collect();
    let loop_res = [Residue::G, Residue::S, Residue::K, Residue::D, Residue::G];

    let n_helices = if include_polar_tm { 5usize } else { 4usize };
    let radius = 9.0_f32;
    for h in 0..n_helices {
        let angle = (h as f32) * (2.0 * PI / (n_helices as f32));
        let x = radius * angle.cos();
        let y = radius * angle.sin();
        let (z0, dir) = if h % 2 == 0 {
            (-16.0_f32, [0.0, 0.0, 1.0])
        } else {
            (16.0_f32, [0.0, 0.0, -1.0])
        };
        let h_seq = if include_polar_tm && h == n_helices - 1 {
            &tm_polar
        } else {
            &tm_hydro
        };
        let h_atoms = make_oriented_helix(h_seq, [x, y, z0], dir);
        seq.extend_from_slice(h_seq);
        atoms.extend_from_slice(&h_atoms);

        if h + 1 < n_helices {
            let z_loop = if h % 2 == 0 { 22.0_f32 } else { -22.0_f32 };
            for (k, &r) in loop_res.iter().enumerate() {
                let lx = x + (k as f32) * 1.5;
                seq.push(r);
                atoms.push(BackboneResidueAtoms {
                    n: [lx - 0.5, y, z_loop],
                    ca: [lx, y, z_loop],
                    c: [lx + 0.5, y, z_loop],
                    o: [lx + 0.5, y + 1.0, z_loop],
                    cb: [lx, y + 1.5, z_loop],
                });
            }
        }
    }
    (seq, atoms)
}

#[derive(Copy, Clone)]
struct BetaBarrelSynthSpec {
    n_strands: usize,
    radius_a: f32,
    inside_out: bool,
    all_parallel: bool,
    attach_soluble_domain: bool,
}

fn build_synthetic_beta_barrel(
    spec: BetaBarrelSynthSpec,
) -> (
    Vec<Residue>,
    Vec<BackboneResidueAtoms>,
    Vec<SecondaryStructure>,
) {
    let strand_len = 10usize;
    let mut seq = Vec::new();
    let mut atoms = Vec::new();
    let mut ss = Vec::new();

    for s in 0..spec.n_strands {
        let theta = (s as f32) * (2.0 * PI / (spec.n_strands as f32));
        let going_up = spec.all_parallel || (s % 2 == 0);
        for k in 0..strand_len {
            let frac = (k as f32) / ((strand_len - 1) as f32);
            let z = if going_up {
                -14.0 + frac * 28.0
            } else {
                14.0 - frac * 28.0
            };
            // Slight 30 deg barrel shear along azimuth
            let shear = (z / 28.0) * 0.35;
            let phi = theta + shear;
            let x = spec.radius_a * phi.cos();
            let y = spec.radius_a * phi.sin();
            let outward = (k % 2) == 0;
            let rad_sign = if outward { 1.0_f32 } else { -1.0_f32 };
            let ux = phi.cos();
            let uy = phi.sin();
            let cb = [x + rad_sign * 1.5 * ux, y + rad_sign * 1.5 * uy, z];
            let step_z = if going_up { 1.2_f32 } else { -1.2_f32 };
            let res = if spec.inside_out {
                if outward {
                    if k == 0 || k == strand_len - 1 {
                        Residue::W
                    } else if k % 4 == 0 {
                        Residue::L
                    } else {
                        Residue::V
                    }
                } else if k % 3 == 0 {
                    Residue::D
                } else {
                    Residue::K
                }
            } else if outward {
                if k % 2 == 0 { Residue::D } else { Residue::K }
            } else {
                Residue::L
            };
            seq.push(res);
            atoms.push(BackboneResidueAtoms {
                n: [x, y, z - step_z],
                ca: [x, y, z],
                c: [x, y, z + step_z],
                o: [x + 0.8 * uy, y - 0.8 * ux, z + step_z],
                cb,
            });
            ss.push(SecondaryStructure::Sheet);
        }
        // Short 2-aa loop connecting strands (break peptide distance deliberately only if needed;
        // here keep loop outside Sheet SS so strand segmentation is exact).
        let z_loop = if going_up { 18.0_f32 } else { -18.0_f32 };
        for m in 0..2usize {
            let x = spec.radius_a * theta.cos();
            let y = spec.radius_a * theta.sin();
            seq.push(Residue::G);
            atoms.push(BackboneResidueAtoms {
                n: [x, y, z_loop + (m as f32)],
                ca: [x, y, z_loop + (m as f32) + 0.5],
                c: [x, y, z_loop + (m as f32) + 1.0],
                o: [x + 1.0, y, z_loop + (m as f32) + 1.0],
                cb: [x, y, z_loop + (m as f32) + 0.5],
            });
            ss.push(SecondaryStructure::Loop);
        }
    }

    if spec.attach_soluble_domain {
        // Distant soluble periplasmic β-sheet domain offset by +45 Å in Z and +30 Å in X
        for s in 0..4usize {
            for k in 0..7usize {
                let x = 35.0 + (s as f32) * 4.8;
                let y = (k as f32) * 3.2;
                let z = 45.0_f32;
                seq.push(if k % 2 == 0 { Residue::E } else { Residue::K });
                atoms.push(BackboneResidueAtoms {
                    n: [x, y - 1.0, z],
                    ca: [x, y, z],
                    c: [x, y + 1.0, z],
                    o: [x + 1.0, y + 1.0, z],
                    cb: [x, y, z + 1.5],
                });
                ss.push(SecondaryStructure::Sheet);
            }
            seq.push(Residue::G);
            atoms.push(BackboneResidueAtoms {
                n: [35.0, 24.0, 46.0],
                ca: [35.0, 25.0, 46.0],
                c: [35.0, 26.0, 46.0],
                o: [36.0, 26.0, 46.0],
                cb: [35.0, 25.0, 46.0],
            });
            ss.push(SecondaryStructure::Loop);
        }
    }

    (seq, atoms, ss)
}

#[test]
fn detects_multipass_alpha_tm_bundle_and_rescues_packed_polar_helix() {
    let (seq, atoms) = build_synthetic_alpha_bundle(true);
    let res = detect_membrane_slab(&MembraneSlabInput::new(
        &atoms,
        &seq,
        &[],
        PerResidue3dQuality::Unannotated,
    ));
    assert_eq!(res.class, MembraneSlabClass::AlphaTm);
    assert_eq!(
        res.spans.len(),
        5,
        "Expected all 4 hydrophobic helices + 1 bundle-packed polar pore helix"
    );
    assert!(
        res.normal[2].abs() > 0.95,
        "Bilayer normal should align with Z axis, got {:?}",
        res.normal
    );
    assert!(res.half_thickness_a >= 11.0 && res.half_thickness_a <= 17.0);
    let labels = res
        .to_atom_membrane_labels(&atoms)
        .expect("membrane labels for AlphaTm");
    assert_eq!(labels.len(), atoms.len());
    assert!(labels.contains(&MembraneResidueLabel::Buried));
    assert!(labels.contains(&MembraneResidueLabel::Soluble));
}

#[test]
fn detects_8_16_and_19_stranded_beta_barrels_and_isolates_multidomain_omp() {
    for (n_strands, radius_a, attach_soluble) in [
        (8usize, 8.0_f32, false),
        (16usize, 15.0_f32, true),
        (19usize, 17.5_f32, false), // Odd-stranded VDAC-like barrel with 1 parallel closure seam
    ] {
        let (seq, atoms, ss) = build_synthetic_beta_barrel(BetaBarrelSynthSpec {
            n_strands,
            radius_a,
            inside_out: true,
            all_parallel: false,
            attach_soluble_domain: attach_soluble,
        });
        let mut inp = MembraneSlabInput::new(&atoms, &seq, &[], PerResidue3dQuality::Unannotated);
        inp.dssp_states = Some(&ss);
        let res = detect_membrane_slab(&inp);
        assert_eq!(
            res.class,
            MembraneSlabClass::BetaOmp,
            "Failed to classify {n_strands}-stranded inside-out β-barrel (attach_soluble={attach_soluble})"
        );
        assert_eq!(res.spans.len(), n_strands);
        assert!(
            res.normal[2].abs() > 0.95,
            "Barrel axis should align with Z, got {:?}",
            res.normal
        );
    }
}

#[test]
fn rejects_soluble_inside_in_beta_barrel_and_all_parallel_tim_barrel() {
    // GFP/lipocalin decoy: hydrophobic interior, hydrophilic/charged exterior
    let (seq_gfp, atoms_gfp, ss_gfp) = build_synthetic_beta_barrel(BetaBarrelSynthSpec {
        n_strands: 11,
        radius_a: 11.0,
        inside_out: false,
        all_parallel: false,
        attach_soluble_domain: false,
    });
    let mut inp_gfp =
        MembraneSlabInput::new(&atoms_gfp, &seq_gfp, &[], PerResidue3dQuality::Unannotated);
    inp_gfp.dssp_states = Some(&ss_gfp);
    assert_eq!(
        detect_membrane_slab(&inp_gfp).class,
        MembraneSlabClass::Soluble,
        "Soluble inside-in GFP-like β-barrel must classify Soluble"
    );

    // All-parallel TIM-like decoy even if hydrophobic outside
    let (seq_tim, atoms_tim, ss_tim) = build_synthetic_beta_barrel(BetaBarrelSynthSpec {
        n_strands: 8,
        radius_a: 8.5,
        inside_out: true,
        all_parallel: true,
        attach_soluble_domain: false,
    });
    let mut inp_tim =
        MembraneSlabInput::new(&atoms_tim, &seq_tim, &[], PerResidue3dQuality::Unannotated);
    inp_tim.dssp_states = Some(&ss_tim);
    assert_eq!(
        detect_membrane_slab(&inp_tim).class,
        MembraneSlabClass::Soluble,
        "All-parallel β-barrel must fail antiparallel ring alternation guard"
    );
}

#[test]
fn rejects_buried_hydrophobic_helix_inside_hydrophilic_globular_shell() {
    let tm_hydro: Vec<Residue> = "LLIVLAIVFGLVITAIAVLLIA"
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("res"))
        .collect();
    let mut seq = tm_hydro.clone();
    let mut atoms = make_oriented_helix(&tm_hydro, [0.0, 0.0, -16.0], [0.0, 0.0, 1.0]);

    // Surround the central hydrophobic helix tightly (radius 5.5-8.5 Å) with hydrophilic charged
    // helices & shell residues so every core helix atom has high HSE-up (> 12) and the exterior
    // of the globule is strongly hydrophilic.
    let shell_res = [Residue::D, Residue::E, Residue::K, Residue::R, Residue::Q];
    for ring in 0..10usize {
        let angle = (ring as f32) * (2.0 * PI / 10.0);
        for z_idx in 0..8usize {
            let z = -18.0 + (z_idx as f32) * 5.0;
            for &rad in &[6.0_f32, 9.0_f32] {
                let x = rad * angle.cos();
                let y = rad * angle.sin();
                seq.push(shell_res[(ring + z_idx) % shell_res.len()]);
                atoms.push(BackboneResidueAtoms {
                    n: [x, y, z - 1.0],
                    ca: [x, y, z],
                    c: [x, y, z + 1.0],
                    o: [x + 0.8, y, z + 1.0],
                    cb: [x + 1.5 * angle.cos(), y + 1.5 * angle.sin(), z],
                });
            }
        }
    }

    let res = detect_membrane_slab(&MembraneSlabInput::new(
        &atoms,
        &seq,
        &[],
        PerResidue3dQuality::Unannotated,
    ));
    assert_eq!(
        res.class,
        MembraneSlabClass::Soluble,
        "Buried hydrophobic helix inside hydrophilic globular shell must classify Soluble"
    );
    assert!(res.to_atom_membrane_labels(&atoms).is_none());
}

#[test]
fn rejects_surface_amphipathic_helix_decoy() {
    // Classic amphipathic surface helix (alternating charged/polar and hydrophobic every ~3.6 aa)
    let amph: Vec<Residue> = "KELLKDLLEKLLKDLLEKLLKDLLEKLLKD"
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("res"))
        .collect();
    let atoms = make_oriented_helix(&amph, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    let res = detect_membrane_slab(&MembraneSlabInput::new(
        &atoms,
        &amph,
        &[],
        PerResidue3dQuality::Unannotated,
    ));
    assert_eq!(
        res.class,
        MembraneSlabClass::Soluble,
        "Charged amphipathic surface helix must classify Soluble"
    );
}

#[test]
fn handles_empty_quality_gating_and_gap_runs() {
    assert_eq!(
        detect_membrane_slab(&MembraneSlabInput::new(
            &[],
            &[],
            &[],
            PerResidue3dQuality::Unannotated
        ))
        .class,
        MembraneSlabClass::Soluble
    );

    let (seq, atoms) = build_synthetic_alpha_bundle(false);
    let low_plddt = vec![45u8; atoms.len()];
    assert_eq!(
        detect_membrane_slab(&MembraneSlabInput::new(
            &atoms,
            &seq,
            &[],
            PerResidue3dQuality::PredictedPlddt(&low_plddt),
        ))
        .class,
        MembraneSlabClass::Soluble,
        "Low-pLDDT (<70) AFDB chains must abstain as Soluble"
    );
    let exp_bfactors = vec![40u8; atoms.len()];
    assert_eq!(
        detect_membrane_slab(&MembraneSlabInput::new(
            &atoms,
            &seq,
            &[],
            PerResidue3dQuality::ExperimentalHalfBFactor(&exp_bfactors),
        ))
        .class,
        MembraneSlabClass::AlphaTm,
        "Experimental B-factor q=40 (20 A^2) must NOT be gated by AFDB pLDDT >= 70"
    );

    let gap = [PolymerGapRun {
        atom_idx: 11,
        missing_residues: 3,
    }];
    let gapped = detect_membrane_slab(&MembraneSlabInput::new(
        &atoms,
        &seq,
        &gap,
        PerResidue3dQuality::Unannotated,
    ));
    assert!(
        gapped
            .spans
            .iter()
            .all(|s| !(s.start_1based <= 11 && s.end_1based >= 12)),
        "PolymerGapRun at atom_idx=11 must never be bridged across a single slab span"
    );
}

#[test]
fn handles_nan_and_extreme_1e12_coords_without_oom_on_both_branches() {
    let (seq, atoms) = build_synthetic_alpha_bundle(false);

    let mut extreme_alpha_atoms = atoms.clone();
    let mut extreme_alpha_seq = seq.clone();
    extreme_alpha_seq.push(Residue::A);
    extreme_alpha_atoms.push(BackboneResidueAtoms {
        n: [1.0e12, 0.0, 0.0],
        ca: [1.0e12, 0.0, 0.0],
        c: [1.0e12, 0.0, 0.0],
        o: [1.0e12, 1.0, 0.0],
        cb: [1.0e12, 1.5, 0.0],
    });
    let _ = detect_membrane_slab(&MembraneSlabInput::new(
        &extreme_alpha_atoms,
        &extreme_alpha_seq,
        &[],
        PerResidue3dQuality::Unannotated,
    ));

    let (mut beta_seq, mut beta_atoms, mut beta_ss) =
        build_synthetic_beta_barrel(BetaBarrelSynthSpec {
            n_strands: 8,
            radius_a: 8.0,
            inside_out: true,
            all_parallel: false,
            attach_soluble_domain: false,
        });
    beta_seq.push(Residue::L);
    beta_atoms.push(BackboneResidueAtoms {
        n: [0.0, 0.0, 1.0e12],
        ca: [0.0, 0.0, 1.0e12],
        c: [0.0, 0.0, 1.0e12],
        o: [1.0, 0.0, 1.0e12],
        cb: [1.5, 0.0, 1.0e12],
    });
    beta_ss.push(SecondaryStructure::Sheet);
    let mut inp_ext_b = MembraneSlabInput::new(
        &beta_atoms,
        &beta_seq,
        &[],
        PerResidue3dQuality::Unannotated,
    );
    inp_ext_b.dssp_states = Some(&beta_ss);
    let _ = detect_membrane_slab(&inp_ext_b);

    let mut nan_atoms = atoms;
    nan_atoms[0].ca = [f32::NAN; 3];
    let nan_res = detect_membrane_slab(&MembraneSlabInput::new(
        &nan_atoms,
        &seq,
        &[],
        PerResidue3dQuality::Unannotated,
    ));
    assert!(nan_res.slab_orientation_score.is_finite());
    assert!(nan_res.z_center_a.is_finite());
}

#[test]
fn beta_prefilter_does_not_bridge_single_helix_between_strands() {
    // 7-stranded barrel where every strand is separated from the next by a single continuous
    // 1-aa Helix residue: `has_possible_beta_barrel_strands` must keep all 7 strands distinct
    // (1:1 parity with `beta_barrel::extract_sheet_strands`) rather than merging them into 1.
    let mut seq = Vec::new();
    let mut atoms = Vec::new();
    let mut ss = Vec::new();
    let n_strands = 7u8;
    let strand_len = 8u8;
    for s in 0..n_strands {
        let angle = f32::from(s) * (std::f32::consts::TAU / f32::from(n_strands));
        let dir = if s % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
        let r = 8.0_f32;
        let cx = r * angle.cos();
        let cy = r * angle.sin();
        for k in 0..strand_len {
            let z = dir * (-11.5 + f32::from(k) * 3.3);
            let ca = [cx, cy, z];
            seq.push(if k % 2 == 0 { Residue::L } else { Residue::Q });
            atoms.push(BackboneResidueAtoms {
                n: [ca[0], ca[1], ca[2] - 0.8 * dir],
                ca,
                c: [ca[0], ca[1], ca[2] + 0.8 * dir],
                o: [ca[0] + 0.5, ca[1], ca[2] + 0.8 * dir],
                cb: [ca[0] + angle.cos(), ca[1] + angle.sin(), ca[2]],
            });
            ss.push(SecondaryStructure::Sheet);
        }
        if s + 1 < n_strands {
            // Place a peptide-continuous 1-aa Helix bridge between adjacent strands.
            let last_c = atoms.last().expect("prev atom").c;
            seq.push(Residue::G);
            atoms.push(BackboneResidueAtoms {
                n: [last_c[0] + 0.5, last_c[1], last_c[2]],
                ca: [last_c[0] + 1.0, last_c[1], last_c[2]],
                c: [last_c[0] + 1.5, last_c[1], last_c[2]],
                o: [last_c[0] + 1.5, last_c[1] + 0.5, last_c[2]],
                cb: [last_c[0] + 1.0, last_c[1] + 1.0, last_c[2]],
            });
            ss.push(SecondaryStructure::Helix);
        }
    }
    let valid_mask = vec![true; atoms.len()];
    let cont_prev = vec![true; atoms.len()];
    assert!(
        has_possible_beta_barrel_strands(&atoms, &valid_mask, &ss, &cont_prev),
        "1-aa Helix separator must not merge adjacent Sheet strands in Cauchy-Schwarz prefilter"
    );
}

#[test]
fn slab_prefix_sum_exact_z_reflection_symmetry_on_flanking_belt_boundary() {
    use super::scoring::{ProjectedSample, SlabSweepScratch, sweep_1d_slab_window};

    // Place symmetric core anchors near the inner boundaries `±(h - 0.5)` (`core_e = 10.0` each,
    // pinning optimal `z_center_rel = 0.0` so the sweep cannot slide the slab center to capture an
    // interior aromatic as a belt residue) plus a single aromatic W/Y/F weight (`aro_e = 5.0`)
    // either strictly inside the flanking belt `[z_c - h - band, z_c - h)` / `[z_c + h, z_c + h + band)`
    // or strictly inside the hydrophobic core.
    let build_samples = |half_thick: usize, aro_z: f64| -> Vec<ProjectedSample> {
        #[expect(clippy::cast_precision_loss, reason = "half_thick <= 20")]
        let core_edge = (half_thick as f64) - 0.5;
        vec![
            ProjectedSample {
                z: -21.5,
                core_e: 0.0,
                aro_e: 0.0,
            },
            ProjectedSample {
                z: -core_edge,
                core_e: 10.0,
                aro_e: 0.0,
            },
            ProjectedSample {
                z: core_edge,
                core_e: 10.0,
                aro_e: 0.0,
            },
            ProjectedSample {
                z: aro_z,
                core_e: 0.0,
                aro_e: 5.0,
            },
            ProjectedSample {
                z: 21.5,
                core_e: 0.0,
                aro_e: 0.0,
            },
        ]
    };

    for (half_thick, aro_offset, expected_score) in [
        // Flanking belt for h=14, band=3 around z_c=0: [-17, -14) and [+14, +17)
        (14usize, 14.5_f64, 25.0_f32),
        (14usize, 16.5_f64, 25.0_f32),
        // Inside core (|z| = 11.5 < 14): must NOT receive belt aro_e bonus
        (14usize, 11.5_f64, 20.0_f32),
        // Small half-thickness h=2, band=3: belts [-5, -2) and [+2, +5)
        (2usize, 4.5_f64, 25.0_f32),
        (2usize, 2.5_f64, 25.0_f32),
    ] {
        let mut scratch_lo = SlabSweepScratch {
            samples: build_samples(half_thick, -aro_offset),
            ..SlabSweepScratch::default()
        };
        let win_lo = sweep_1d_slab_window(&mut scratch_lo, &[half_thick], 1.0);

        let mut scratch_hi = SlabSweepScratch {
            samples: build_samples(half_thick, aro_offset),
            ..SlabSweepScratch::default()
        };
        let win_hi = sweep_1d_slab_window(&mut scratch_hi, &[half_thick], 1.0);

        assert!(
            (win_lo.score - expected_score).abs() < 1e-5,
            "lower belt z=-{aro_offset} (h={half_thick}) must score {expected_score}, got {}",
            win_lo.score
        );
        assert!(
            (win_lo.score - win_hi.score).abs() < 1e-5,
            "z <-> -z reflection broke symmetry for h={half_thick}, z=+/-{aro_offset}: lo={} vs hi={}",
            win_lo.score,
            win_hi.score
        );
    }

    // Boundary edge case `c == h + 1` where bin 0 lies strictly in the lower flanking belt
    // (`z_origin = -15.0`, `c = 15`, `h = 14`, `band = 3` -> `core = [1, 29)`, `lo_belt = [0, 1)`).
    let mut scratch_bin0 = SlabSweepScratch {
        samples: vec![
            ProjectedSample {
                z: -14.5,
                core_e: 0.0,
                aro_e: 4.0,
            },
            ProjectedSample {
                z: -0.5,
                core_e: 5.0,
                aro_e: 0.0,
            },
            ProjectedSample {
                z: 0.5,
                core_e: 5.0,
                aro_e: 0.0,
            },
            ProjectedSample {
                z: 14.5,
                core_e: 0.0,
                aro_e: 0.0,
            },
        ],
        ..SlabSweepScratch::default()
    };
    let win_bin0 = sweep_1d_slab_window(&mut scratch_bin0, &[14], 1.0);
    assert!(
        (win_bin0.score - 14.0).abs() < 1e-5,
        "bin 0 in lower flanking belt must contribute 4.0 (expected 14.0, got {})",
        win_bin0.score
    );
}

#[test]
fn slab_prefix_sum_strictly_disjoint_core_and_belts_and_exact_width() {
    use super::scoring::{
        ProjectedSample, SlabSweepScratch, interface_transfer_energy_kcal,
        sweep_1d_slab_exact_two_pointer, sweep_1d_slab_window, transfer_energy_kcal,
    };

    let trp_core = transfer_energy_kcal(Residue::W); // +2.09 kcal/mol
    let trp_aro = interface_transfer_energy_kcal(Residue::W); // +1.85 kcal/mol
    let max_single_trp = trp_core.max(trp_aro);

    // 1. Single Trp swept across z in [-20, +20] must NEVER contribute core_e + aro_e (= 3.94);
    //    contribution at any z must be <= max(core_e, aro_e) = 2.09 in BOTH prefix-sum and two-pointer.
    for bin_w in [1.0_f64, 2.0_f64] {
        for &h_a in &[11usize, 14, 17] {
            for z_step in -20..=20 {
                let z = f64::from(z_step) + 0.25;
                let samples = vec![
                    ProjectedSample {
                        z: -25.0,
                        core_e: 0.0,
                        aro_e: 0.0,
                    },
                    ProjectedSample {
                        z,
                        core_e: trp_core,
                        aro_e: trp_aro,
                    },
                    ProjectedSample {
                        z: 25.0,
                        core_e: 0.0,
                        aro_e: 0.0,
                    },
                ];
                let mut scratch = SlabSweepScratch {
                    samples: samples.clone(),
                    ..SlabSweepScratch::default()
                };
                let win_p = sweep_1d_slab_window(&mut scratch, &[h_a], bin_w);
                assert!(
                    win_p.score <= max_single_trp + 1e-5,
                    "Single Trp at z={z} (bin_w={bin_w}, h={h_a}) double-counted: {} > {max_single_trp}",
                    win_p.score
                );

                let mut exact = samples;
                let win_e = sweep_1d_slab_exact_two_pointer(&mut exact, &[h_a]);
                assert!(
                    win_e.score <= max_single_trp + 1e-5,
                    "Two-pointer single Trp at z={z} (h={h_a}) double-counted: {} > {max_single_trp}",
                    win_e.score
                );
            }
        }
    }

    // 2. Exact 2 * half_thickness_a slab width (zero +1 bin inflation):
    //    Place two strong core weights at z = -14.5 and z = +14.5 (separation = 29.0 A > 28.0 A).
    //    At h_a = 14 (nominal width 28.0 A), BOTH 1.0 A and 2.0 A prefix-sum sweeps must NEVER
    //    capture both residues simultaneously in the core (previously 2.0 A bins spanned 30.0 A!).
    for bin_w in [1.0_f64, 2.0_f64] {
        let mut scratch = SlabSweepScratch {
            samples: vec![
                ProjectedSample {
                    z: -14.5,
                    core_e: 10.0,
                    aro_e: 0.0,
                },
                ProjectedSample {
                    z: 14.5,
                    core_e: 10.0,
                    aro_e: 0.0,
                },
            ],
            ..SlabSweepScratch::default()
        };
        let win = sweep_1d_slab_window(&mut scratch, &[14], bin_w);
        assert!(
            (win.score - 10.0).abs() < 1e-5,
            "28 A slab (bin_w={bin_w}) must capture at most one of z=+/-14.5 (29 A apart), got {}",
            win.score
        );
    }

    // 3. Two core weights at z = -13.5 and z = +13.5 (separation = 27.0 A < 28.0 A) MUST both fit
    //    inside the exact 28 A core at both 1.0 A and 2.0 A bin widths, centered at z = 0.0.
    for bin_w in [1.0_f64, 2.0_f64] {
        let mut scratch = SlabSweepScratch {
            samples: vec![
                ProjectedSample {
                    z: -13.5,
                    core_e: 10.0,
                    aro_e: 0.0,
                },
                ProjectedSample {
                    z: 13.5,
                    core_e: 10.0,
                    aro_e: 0.0,
                },
            ],
            ..SlabSweepScratch::default()
        };
        let win = sweep_1d_slab_window(&mut scratch, &[14], bin_w);
        assert!(
            (win.score - 20.0).abs() < 1e-5,
            "28 A slab (bin_w={bin_w}) must capture both z=+/-13.5 (27 A apart), got {}",
            win.score
        );
        assert!(
            win.z_center_rel.abs() < 1e-6,
            "Symmetric core z=+/-13.5 (bin_w={bin_w}) must center exactly at 0.0, got {}",
            win.z_center_rel
        );
    }
}

#[test]
fn slab_prefix_sum_matches_exact_two_pointer_sweep() {
    use super::scoring::{
        ProjectedSample, SlabSweepScratch, sweep_1d_slab_exact_two_pointer, sweep_1d_slab_window,
    };

    let sample = |z: f64, core_e: f32, aro_e: f32| ProjectedSample { z, core_e, aro_e };
    let base_samples = vec![
        sample(-21.5, -1.0, 0.0),
        sample(-15.5, 0.0, 1.5),
        sample(-14.5, 0.5, 2.25),
        sample(-6.5, 3.0, 0.0),
        sample(-0.5, 2.0, 0.0),
        sample(0.5, 2.0, 0.0),
        sample(6.5, 2.5, 0.0),
        sample(14.5, 0.5, 1.75),
        sample(15.5, 0.0, 1.25),
        sample(21.5, -1.0, 0.0),
    ];
    let half_thicknesses = [11usize, 12, 13, 14, 15, 16, 17];
    let reflect_samples = |src: &[ProjectedSample], neg: bool| -> Vec<ProjectedSample> {
        src.iter()
            .map(|s| ProjectedSample {
                z: if neg { -s.z } else { s.z },
                ..*s
            })
            .collect()
    };

    let mut prefix_scores = [0.0_f32; 2];
    let mut exact_scores = [0.0_f32; 2];
    for (idx, reflect) in [false, true].into_iter().enumerate() {
        let samples = reflect_samples(&base_samples, reflect);
        let mut scratch = SlabSweepScratch {
            samples: samples.clone(),
            ..SlabSweepScratch::default()
        };
        let win_prefix = sweep_1d_slab_window(&mut scratch, &half_thicknesses, 1.0);
        let mut exact_samples = samples;
        let win_exact = sweep_1d_slab_exact_two_pointer(&mut exact_samples, &half_thicknesses);
        assert!(
            (win_prefix.score - win_exact.score).abs() <= 1.0 + 1e-4,
            "prefix-sum ({}) and two-pointer ({}) diverged unexpectedly (reflect={reflect})",
            win_prefix.score,
            win_exact.score
        );
        prefix_scores[idx] = win_prefix.score;
        exact_scores[idx] = win_exact.score;
    }
    assert!(
        (prefix_scores[0] - prefix_scores[1]).abs() < 1e-5,
        "prefix-sum z <-> -z asymmetry: {} vs {}",
        prefix_scores[0],
        prefix_scores[1]
    );
    assert!(
        (exact_scores[0] - exact_scores[1]).abs() < 1e-5,
        "two-pointer z <-> -z asymmetry: {} vs {}",
        exact_scores[0],
        exact_scores[1]
    );
}

#[test]
fn wimley_white_1999_whole_residue_table_exact_values_and_hessa_polarity() {
    use super::scoring::{interface_transfer_energy_kcal, transfer_energy_kcal};

    // Verbatim negated dG_woct from White & Wimley (1999) Table 2 AND verbatim negated dG_wif
    // from Wimley & White (1996) Nat. Struct. Biol. 3:842-848 Table 1 across ALL 20 amino acids
    // (physiological pH 7.4 charged D-/E-/K+/R+ and neutral H0; A6), paired with negated Hessa
    // et al. (2007) Nature 450:1026 Table 1 center-of-membrane energies for polarity verification.
    let expected: [(Residue, f32, f32, f32); 20] = [
        (Residue::A, -0.50, -0.17, -0.11),
        (Residue::C, 0.02, 0.24, 0.13),
        (Residue::D, -3.64, -1.23, -3.49),
        (Residue::E, -3.63, -2.02, -2.68),
        (Residue::F, 1.71, 1.13, 0.32),
        (Residue::G, -1.15, -0.01, -0.74),
        (Residue::H, -0.11, -0.17, -2.06),
        (Residue::I, 1.12, 0.31, 0.60),
        (Residue::K, -2.80, -0.99, -2.71),
        (Residue::L, 1.25, 0.56, 0.55),
        (Residue::M, 0.67, 0.23, 0.10),
        (Residue::N, -0.85, -0.42, -2.05),
        (Residue::P, -0.14, -0.45, -2.23),
        (Residue::Q, -0.77, -0.58, -2.36),
        (Residue::R, -1.81, -0.81, -2.58),
        (Residue::S, -0.46, -0.13, -0.84),
        (Residue::T, -0.25, -0.14, -0.52),
        (Residue::V, 0.46, -0.07, 0.31),
        (Residue::W, 2.09, 1.85, -0.30),
        (Residue::Y, 0.71, 0.94, -0.68),
    ];

    let mut ww_vals = [0.0_f64; 20];
    let mut hessa_vals = [0.0_f64; 20];
    for (i, &(res, exp_oct, exp_iface, neg_hessa)) in expected.iter().enumerate() {
        let got_oct = transfer_energy_kcal(res);
        let got_iface = interface_transfer_energy_kcal(res);
        assert!(
            (got_oct - exp_oct).abs() < 1e-6,
            "WW99 octanol-to-water mismatch for {res:?}: got {got_oct}, expected {exp_oct}"
        );
        assert!(
            (got_iface - exp_iface).abs() < 1e-6,
            "WW96 interface mismatch for {res:?}: got {got_iface}, expected {exp_iface}"
        );
        ww_vals[i] = f64::from(got_oct);
        hessa_vals[i] = f64::from(neg_hessa);
    }
    // Non-canonical residues must fail safe to 0.0
    assert!((transfer_energy_kcal(Residue::X)).abs() < 1e-6);
    assert!((interface_transfer_energy_kcal(Residue::X)).abs() < 1e-6);

    // Verify positive Pearson correlation against negated Hessa (2007) biological membrane scale
    let mean_ww = ww_vals.iter().sum::<f64>() / 20.0;
    let mean_hessa = hessa_vals.iter().sum::<f64>() / 20.0;
    let cov: f64 = ww_vals
        .iter()
        .zip(&hessa_vals)
        .map(|(&w, &h)| (w - mean_ww) * (h - mean_hessa))
        .sum();
    let var_ww: f64 = ww_vals.iter().map(|&w| (w - mean_ww).powi(2)).sum();
    let var_hessa: f64 = hessa_vals.iter().map(|&h| (h - mean_hessa).powi(2)).sum();
    let r = cov / (var_ww * var_hessa).sqrt();
    assert!(
        r > 0.80,
        "Expected strong positive polarity correlation with negated Hessa 2007, got r = {r:.4}"
    );
}

#[test]
fn beta_barrel_validation_never_double_counts_outward_trp_core_and_belt() {
    use super::scoring::{interface_transfer_energy_kcal, transfer_energy_kcal};

    let (mut seq, atoms, ss) = build_synthetic_beta_barrel(BetaBarrelSynthSpec {
        n_strands: 8,
        radius_a: 8.0,
        inside_out: true,
        all_parallel: false,
        attach_soluble_domain: false,
    });
    // Replace every outward lipid-facing strand residue (L/V/W) with Trp so any core+belt
    // overlap at the ±h boundary would inflate energy above max(core_e, aro_e) per residue.
    let mut n_outward_trp = 0usize;
    for res in &mut seq {
        if matches!(*res, Residue::L | Residue::V | Residue::W) {
            *res = Residue::W;
            n_outward_trp += 1;
        }
    }
    let mut inp = MembraneSlabInput::new(&atoms, &seq, &[], PerResidue3dQuality::Unannotated);
    inp.dssp_states = Some(&ss);
    let res = detect_membrane_slab(&inp);
    assert_eq!(res.class, MembraneSlabClass::BetaOmp);
    assert_eq!(res.spans.len(), 8);

    let max_per_trp =
        transfer_energy_kcal(Residue::W).max(interface_transfer_energy_kcal(Residue::W));
    let max_total = (n_outward_trp as f32) * max_per_trp + 1e-3;
    assert!(
        res.slab_orientation_score <= max_total,
        "β-barrel slab_orientation_score {} exceeded non-double-counted ceiling {} ({} outward Trp × {})",
        res.slab_orientation_score,
        max_total,
        n_outward_trp,
        max_per_trp
    );
    let max_per_strand = ((n_outward_trp / 8) as f32) * max_per_trp + 1e-3;
    for span in &res.spans {
        assert!(
            span.lipid_exposure_score <= max_per_strand,
            "β-barrel span {}..={} score {} exceeded per-strand Trp ceiling {}",
            span.start_1based,
            span.end_1based,
            span.lipid_exposure_score,
            max_per_strand
        );
    }
}

#[test]
fn beta_barrel_girdle_uses_single_phase_tyr_interface_and_preserves_polar_penalties() {
    use super::scoring::{interface_transfer_energy_kcal, transfer_energy_kcal};

    let (mut seq, atoms, ss) = build_synthetic_beta_barrel(BetaBarrelSynthSpec {
        n_strands: 8,
        radius_a: 8.0,
        inside_out: true,
        all_parallel: false,
        attach_soluble_domain: false,
    });
    // Replace outward hydrophobic/aromatic residues with Tyr (core_e=0.71, aro_e=0.94):
    // single-phase interfacial rim `[half_h - 1.5, half_h]` grants `max(0.71, 0.94) = 0.94`
    // without ever summing `0.71 + 0.94 = 1.65`, while a polar-faced barrel (Asp/Glu outward)
    // retains its negative `core_e` penalties and is strictly rejected as Soluble.
    let mut n_outward_tyr = 0usize;
    for res in &mut seq {
        if matches!(*res, Residue::L | Residue::V | Residue::W) {
            *res = Residue::Y;
            n_outward_tyr += 1;
        }
    }
    let mut inp_tyr = MembraneSlabInput::new(&atoms, &seq, &[], PerResidue3dQuality::Unannotated);
    inp_tyr.dssp_states = Some(&ss);
    let res_tyr = detect_membrane_slab(&inp_tyr);
    assert_eq!(res_tyr.class, MembraneSlabClass::BetaOmp);
    let max_per_tyr =
        transfer_energy_kcal(Residue::Y).max(interface_transfer_energy_kcal(Residue::Y));
    assert!(
        res_tyr.slab_orientation_score <= (n_outward_tyr as f32) * max_per_tyr + 1e-3,
        "Tyr β-barrel slab_orientation_score {} exceeded single-phase ceiling {}",
        res_tyr.slab_orientation_score,
        (n_outward_tyr as f32) * max_per_tyr
    );

    let seq_polar: Vec<Residue> = seq
        .iter()
        .map(|&r| if r == Residue::Y { Residue::D } else { r })
        .collect();
    let mut inp_polar =
        MembraneSlabInput::new(&atoms, &seq_polar, &[], PerResidue3dQuality::Unannotated);
    inp_polar.dssp_states = Some(&ss);
    let res_polar = detect_membrane_slab(&inp_polar);
    assert_eq!(
        res_polar.class,
        MembraneSlabClass::Soluble,
        "Outward Asp-substituted β-barrel must preserve negative polar core_e and classify Soluble"
    );
}

#[test]
fn a6_explicit_sp_cleavage_end0_replaces_hidden_1d_signalp_scan() {
    // Construct a single-pass transmembrane helix whose N-terminal 24 residues resemble a
    // canonical secretory signal peptide (MK + hydrophobic h-region + A-X-A cleavage motif),
    // followed by a polar non-helical tail.
    let sp_like = b"MKWLLIVLAIVFGLVITAIAVLAQ";
    let mut seq = Vec::with_capacity(64);
    for &b in sp_like {
        seq.push(Residue::from_ascii(b).expect("valid aa"));
    }
    seq.extend(std::iter::repeat_n(Residue::S, 40));
    let mut atoms = make_oriented_helix(&seq[..sp_like.len()], [0.0, 0.0, -18.0], [0.0, 0.0, 1.0]);
    for i in 0..40usize {
        let x = 8.0 + (i as f32) * 2.5;
        let z = 24.0 + ((i % 4) as f32) * 0.6;
        let ca = [x, 0.0, z];
        atoms.push(BackboneResidueAtoms {
            n: [ca[0] - 0.5, -0.5, z - 0.4],
            ca,
            c: [ca[0] + 0.5, 0.5, z + 0.4],
            o: [ca[0] + 0.5, 1.2, z + 0.4],
            cb: [ca[0], 1.5, z],
        });
    }
    let mut ss = vec![SecondaryStructure::Helix; sp_like.len()];
    ss.extend(std::iter::repeat_n(SecondaryStructure::Loop, 40));

    // 1. With `sp_cleavage_end0: None` (e.g. N-truncated mature 3D slice), no hidden 1D SignalP
    //    scan fires, so the N-terminal hydrophobic helix is evaluated faithfully in 3D.
    let mut inp_none = MembraneSlabInput::new(&atoms, &seq, &[], PerResidue3dQuality::Unannotated);
    inp_none.dssp_states = Some(&ss);
    let res_none = detect_membrane_slab(&inp_none);
    assert_eq!(
        res_none.class,
        MembraneSlabClass::AlphaTm,
        "sp_cleavage_end0: None must NOT silently strip N-terminal helix via hidden 1D SignalP"
    );

    // 2. With explicit `sp_cleavage_end0: Some(24)` from a caller knowing intact Met1 precursor,
    //    residues 0..24 are cleanly excluded and the remaining polar tail classifies Soluble.
    let mut inp_sp = inp_none;
    inp_sp.sp_cleavage_end0 = Some(24);
    let res_sp = detect_membrane_slab(&inp_sp);
    assert_eq!(
        res_sp.class,
        MembraneSlabClass::Soluble,
        "Explicit sp_cleavage_end0: Some(24) must exclude N-terminal SP helix"
    );
}
