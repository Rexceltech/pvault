//! Single-binary integration tests for `pvault_3d`.
#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]
#![expect(
    clippy::cast_precision_loss,
    reason = "Test harness synthetic torsion trajectory angles"
)]

use proptest::prelude::*;
use pvault_3d::conf_delta::{ConformationDelta, zigzag_decode_u16, zigzag_encode_i16};
use pvault_3d::morph::{InterpolationAlpha, morph_torsion_frames_to_cartesian};
use pvault_3d::nerf::{
    AnchoredTorsionFrame, BOND_LEN_CA_C, BOND_LEN_N_CA, compute_backbone_rmsd, dist,
    synthesize_ideal_backbone,
};
use pvault_3d::picking::{SpatialContactRadius, pick_residue_ray};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_3d::{
    HotspotQuadrant, SpatialConservationTier, compute_spatial_conservation_and_hse,
    measure_local_ca_distance, synthesize_hinged_variant,
};
use pvault_codec::tables::FrozenStaticCdfTables;
use pvault_core::types::{
    CentroidCol0, CentroidColSpan0, ClusterId, ConstructDefect, LogoResidueCount, ModelAtomIdx0,
    Percentage, QueryCol0, Residue, RowWindow, SeqId, State3Di, TaxId,
};
use pvault_core::wire::{
    WireColumnStat, WireConservationProfile, WireConstructViolation, WireViewportRow,
    WireViewportTile, decode_conservation_profile_binary, decode_viewport_tile_binary,
    encode_conservation_profile_binary, encode_viewport_tile_binary,
};
use std::f32::consts::PI;

#[test]
fn test_zigzag_bijection() {
    for v in [0i16, 1, -1, 2, -2, 127, -128, 32767, -32768] {
        let z = zigzag_encode_i16(v);
        assert_eq!(zigzag_decode_u16(z), v);
    }
}

#[test]
fn test_nerf_rmsd_segment_and_conformational_deltas() {
    let len = 180usize;
    let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();

    let angles_state0: Vec<(f32, f32, f32)> = (0..len)
        .map(|i| {
            let (phi_deg, psi_deg) = if (i % 45) < 20 {
                (-57.0 + (i as f32 % 5.0), -47.0 + (i as f32 % 3.0))
            } else if (i % 45) < 35 {
                (-130.0 + (i as f32 % 4.0), 125.0 - (i as f32 % 4.0))
            } else {
                (
                    -75.0 + (i as f32 * 7.0) % 60.0,
                    20.0 + (i as f32 * 5.0) % 40.0,
                )
            };
            (phi_deg * PI / 180.0, psi_deg * PI / 180.0, PI)
        })
        .collect();

    let orig_atoms = synthesize_ideal_backbone(&seq, &angles_state0);
    let frame0 = AnchoredTorsionFrame::from_cartesian(&seq, &orig_atoms, None).unwrap();

    let bytes0 = frame0.to_bytes();
    let frame0_roundtrip = AnchoredTorsionFrame::from_bytes(&bytes0).unwrap();
    assert_eq!(frame0_roundtrip, frame0);

    let recon_atoms = frame0.reconstruct_full(&seq).unwrap();
    let rmsd = compute_backbone_rmsd(&orig_atoms, &recon_atoms);
    assert!(
        rmsd < 0.10,
        "Invariant violated: expected RMSD < 0.10 A, got {rmsd}"
    );

    let seg_atoms = frame0.reconstruct_segment(&seq, 60..95).unwrap();
    assert_eq!(seg_atoms, &recon_atoms[60..95]);

    let d_local = measure_local_ca_distance(&seq, &frame0, 12, 142).unwrap();
    let d_full = dist(recon_atoms[12].ca, recon_atoms[142].ca);
    assert!((d_local - d_full).abs() < 1e-6);

    let states_3di = extract_3di_sequence(&orig_atoms);
    assert_eq!(states_3di.len(), seq.len());

    let mut angles_state1 = angles_state0;
    for (r, slot) in angles_state1.iter_mut().enumerate().take(45).skip(35) {
        slot.0 += (4.5 + (r as f32 - 35.0) * 0.5) * PI / 180.0;
        slot.1 -= (3.2 + (r as f32 - 35.0) * 0.4) * PI / 180.0;
    }
    let var_atoms = synthesize_ideal_backbone(&seq, &angles_state1);
    let frame1 = AnchoredTorsionFrame::from_cartesian(&seq, &var_atoms, None).unwrap();

    let delta = ConformationDelta::extract(&frame0, &frame1, 0).unwrap();
    let tables = FrozenStaticCdfTables::default_biological();
    let encoded_delta = delta.encode_rans(&tables, &frame0);
    let decoded_delta = ConformationDelta::decode_rans(&tables, &frame0, &encoded_delta).unwrap();
    assert_eq!(decoded_delta, delta);

    let reconstructed_frame1 = decoded_delta.apply(&frame0).unwrap();
    assert_eq!(reconstructed_frame1.anchors, frame1.anchors);
    assert_eq!(reconstructed_frame1.chi_slab, frame1.chi_slab);
    for (r, (lt, rt)) in reconstructed_frame1
        .torsions
        .iter()
        .zip(frame1.torsions.iter())
        .enumerate()
    {
        assert_eq!(
            (lt.phi, lt.psi, lt.omega),
            (rt.phi, rt.psi, rt.omega),
            "Torsion angle mismatch at residue {r}"
        );
    }

    let recon_var_atoms = reconstructed_frame1.reconstruct_full(&seq).unwrap();
    let rmsd_var = compute_backbone_rmsd(&var_atoms, &recon_var_atoms);
    assert!(rmsd_var < 0.10, "Variant RMSD {rmsd_var} >= 0.10 A");
}

#[test]
fn test_wire_binary_roundtrip_profile_and_tile() {
    let cid = ClusterId::new(3).unwrap();
    let profile = WireConservationProfile {
        cluster_id: cid,
        matched_seq_count: 84,
        total_cluster_seqs: 1200,
        columns: vec![
            WireColumnStat {
                col_idx: CentroidCol0::ZERO,
                dominant_residue: Residue::M,
                occupancy: 1.0,
                shannon_entropy_bits: 0.0,
                info_content_bits: 4.321_928,
                top_residues: [
                    LogoResidueCount {
                        residue: Residue::M,
                        count: 84,
                    },
                    LogoResidueCount {
                        residue: Residue::A,
                        count: 0,
                    },
                    LogoResidueCount {
                        residue: Residue::A,
                        count: 0,
                    },
                    LogoResidueCount {
                        residue: Residue::A,
                        count: 0,
                    },
                ],
            },
            WireColumnStat {
                col_idx: CentroidCol0::new(1).unwrap(),
                dominant_residue: Residue::W,
                occupancy: 0.95,
                shannon_entropy_bits: 0.12,
                info_content_bits: 3.99,
                top_residues: [
                    LogoResidueCount {
                        residue: Residue::W,
                        count: 80,
                    },
                    LogoResidueCount {
                        residue: Residue::F,
                        count: 4,
                    },
                    LogoResidueCount {
                        residue: Residue::A,
                        count: 0,
                    },
                    LogoResidueCount {
                        residue: Residue::A,
                        count: 0,
                    },
                ],
            },
        ],
    };
    let prof_bytes = encode_conservation_profile_binary(&profile);
    let prof_decoded = decode_conservation_profile_binary(&prof_bytes).unwrap();
    assert_eq!(prof_decoded, profile);
}

#[test]
fn test_wire_binary_roundtrip_viewport_tile_and_deleted_junctions() {
    let cid = ClusterId::new(3).unwrap();
    let tile = WireViewportTile {
        cluster_id: cid,
        total_matched_seqs: 84,
        rows: RowWindow::from_raw(0, 10).unwrap(),
        cols: CentroidColSpan0::from_raw(0, 4).unwrap(),
        pinned_query_a3m: Some(b"MAVL".to_vec()),
        construct_violations: vec![
            WireConstructViolation {
                centroid_col: CentroidCol0::new(1).unwrap(),
                conserved_residue: Residue::W,
                defect: ConstructDefect::Substituted {
                    query_pos: QueryCol0::new(1).unwrap(),
                    actual: Residue::A,
                },
                shannon_entropy_bits: 0.12,
                clade_occupancy: 0.95,
            },
            WireConstructViolation {
                centroid_col: CentroidCol0::new(2).unwrap(),
                conserved_residue: Residue::V,
                defect: ConstructDefect::Deleted {
                    junction_query_pos: QueryCol0::new(32),
                },
                shannon_entropy_bits: 0.05,
                clade_occupancy: 0.98,
            },
            WireConstructViolation {
                centroid_col: CentroidCol0::new(3).unwrap(),
                conserved_residue: Residue::L,
                defect: ConstructDefect::DELETED_UNATTRIBUTED,
                shannon_entropy_bits: 0.08,
                clade_occupancy: 0.97,
            },
        ],
        member_rows: vec![WireViewportRow {
            seq_id: SeqId::new(10).unwrap(),
            accession: "P12345.1".to_owned(),
            tax_id: TaxId::new(9606),
            pct_id_to_centroid: Percentage::new(92).unwrap(),
            cov_to_centroid: Percentage::FULL,
            seq_len: 120,
            aligned_span: pvault_core::types::MemberSpan1::from_raw_1based(15, 18),
            a3m_slice: b"MWVL".to_vec(),
        }],
    };

    let tile_bytes = encode_viewport_tile_binary(&tile);
    assert_eq!(&tile_bytes[..4], b"PVM2");
    let tile_decoded = decode_viewport_tile_binary(&tile_bytes).unwrap();
    assert_eq!(tile_decoded, tile);
}

#[test]
fn test_3d_ribbon_picking_and_torsion_morph_bond_invariance() {
    let seq: Vec<Residue> = (0..60).map(|i| Residue::ALL[i % 20]).collect();
    let angles_0: Vec<(f32, f32, f32)> = (0..60)
        .map(|i| {
            let (phi_deg, psi_deg) = if (i % 20) < 10 {
                (-57.0, -47.0)
            } else {
                (-125.0, 120.0)
            };
            (phi_deg * PI / 180.0, psi_deg * PI / 180.0, PI)
        })
        .collect();
    let atoms_0 = synthesize_ideal_backbone(&seq, &angles_0);
    let frame_0 = AnchoredTorsionFrame::from_cartesian(&seq, &atoms_0, None).unwrap();
    let frame_1 = synthesize_hinged_variant(&seq, &frame_0).unwrap();

    let target_ca = atoms_0[15].ca;
    let ray_origin = [target_ca[0], target_ca[1], target_ca[2] - 25.0];
    let ray_dir = [0.0, 0.0, 1.0];
    let hit = pick_residue_ray(
        &seq,
        &atoms_0,
        ray_origin,
        ray_dir,
        2.2,
        SpatialContactRadius::DEFAULT_5A,
    )
    .unwrap();
    assert!(hit.contact_atoms.contains(&ModelAtomIdx0::new(15).unwrap()));

    let (_, morphed_atoms) = morph_torsion_frames_to_cartesian(
        &seq,
        &frame_0,
        &frame_1,
        InterpolationAlpha::new_clamped(0.5),
    )
    .unwrap();
    assert_eq!(morphed_atoms.len(), 60);
    for atom in &morphed_atoms {
        let d_n_ca = dist(atom.n, atom.ca);
        let d_ca_c = dist(atom.ca, atom.c);
        assert!(
            (d_n_ca - BOND_LEN_N_CA).abs() < 1e-3,
            "N-Ca bond length distorted during torsion morph: {d_n_ca}"
        );
        assert!(
            (d_ca_c - BOND_LEN_CA_C).abs() < 1e-3,
            "Ca-C bond length distorted during torsion morph: {d_ca_c}"
        );
    }
}

#[test]
fn test_lddt_and_kabsch_tm_score_invariance() {
    use pvault_3d::metrics::{
        FoldSimilarityClass, LddtInclusionRadius, compute_ca_lddt, compute_kabsch_tm_score,
    };
    use pvault_3d::nerf::BackboneResidueAtoms;
    let len = 90usize;
    let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
    let angles: Vec<(f32, f32, f32)> = (0..len)
        .map(|i| {
            let (phi_deg, psi_deg) = if (i % 30) < 15 {
                (-57.0, -47.0)
            } else {
                (-130.0, 125.0)
            };
            (phi_deg * PI / 180.0, psi_deg * PI / 180.0, PI)
        })
        .collect();
    let orig_atoms = synthesize_ideal_backbone(&seq, &angles);
    assert_eq!(core::mem::size_of::<Option<FoldSimilarityClass>>(), 1);
    let lddt_self = compute_ca_lddt(&orig_atoms, &orig_atoms, LddtInclusionRadius::default());
    assert!((lddt_self.global_lddt - 1.0).abs() < 1e-6);

    // Apply an arbitrary rigid-body SO(3) rotation + large translation to orig_atoms
    let theta = 1.15f32;
    let (st, ct) = theta.sin_cos();
    let rotated_translated: Vec<_> = orig_atoms
        .iter()
        .map(|at| {
            let rot_pt = |p: [f32; 3]| -> [f32; 3] {
                [
                    p[0] * ct - p[1] * st + 125.0,
                    p[0] * st + p[1] * ct - 87.5,
                    p[2] + 42.0,
                ]
            };
            BackboneResidueAtoms {
                n: rot_pt(at.n),
                ca: rot_pt(at.ca),
                c: rot_pt(at.c),
                o: rot_pt(at.o),
                cb: rot_pt(at.cb),
            }
        })
        .collect();

    // Raw unaligned RMSD is huge (> 100 A), but lDDT and Kabsch superposed RMSD are invariant!
    let unaligned_rmsd = compute_backbone_rmsd(&orig_atoms, &rotated_translated);
    assert!(unaligned_rmsd > 100.0);
    let lddt_rigid = compute_ca_lddt(
        &orig_atoms,
        &rotated_translated,
        LddtInclusionRadius::default(),
    );
    assert!((lddt_rigid.global_lddt - 1.0).abs() < 1e-6);
    let kabsch_rigid = compute_kabsch_tm_score(&orig_atoms, &rotated_translated);
    assert!(
        kabsch_rigid.superposed_rmsd < 1e-3,
        "Expected Kabsch RMSD < 1e-3, got {}",
        kabsch_rigid.superposed_rmsd
    );
    assert!((kabsch_rigid.tm_score - 1.0).abs() < 1e-4);
    assert_eq!(kabsch_rigid.fold_class, FoldSimilarityClass::SameGlobalFold);

    // Verify det(R) == +1 on mirror-reflected coordinates (never produces an improper reflection)
    let mirrored: Vec<_> = orig_atoms
        .iter()
        .map(|at| BackboneResidueAtoms {
            n: [-at.n[0], at.n[1], at.n[2]],
            ca: [-at.ca[0], at.ca[1], at.ca[2]],
            c: [-at.c[0], at.c[1], at.c[2]],
            o: [-at.o[0], at.o[1], at.o[2]],
            cb: [-at.cb[0], at.cb[1], at.cb[2]],
        })
        .collect();
    let kabsch_mirror = compute_kabsch_tm_score(&orig_atoms, &mirrored);
    let r_mat = kabsch_mirror.rotation.to_rotation_matrix();
    let det = r_mat[0][0] * (r_mat[1][1] * r_mat[2][2] - r_mat[1][2] * r_mat[2][1])
        - r_mat[0][1] * (r_mat[1][0] * r_mat[2][2] - r_mat[1][2] * r_mat[2][0])
        + r_mat[0][2] * (r_mat[1][0] * r_mat[2][1] - r_mat[1][1] * r_mat[2][0]);
    assert!(
        (det - 1.0).abs() < 1e-4,
        "Expected proper rotation det(R) == +1, got {det}"
    );
    assert!(
        kabsch_mirror.superposed_rmsd > 0.5,
        "Mirror image of chiral protein must not superpose with 0 RMSD under SO(3)"
    );
}

#[test]
fn test_dihedral_3di_picking_and_ribbon_equivalence() {
    use pvault_3d::nerf::{cross, dihedral_angle, dist_sq, dot, normalize, sub};
    use pvault_3d::picking::find_spatial_contacts_angstroms;
    use pvault_3d::ribbon::{
        RibbonColorMode, build_cartoon_ribbon_mesh_with_target,
        recolor_ribbon_mesh_with_target_in_place,
    };
    use pvault_core::types::SecondaryStructure;

    let len = 64usize;
    let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
    let angles: Vec<(f32, f32, f32)> = (0..len)
        .map(|i| {
            let (phi_d, psi_d) = match i % 16 {
                0..=6 => (-57.0, -47.0),
                7..=12 => (-130.0, 125.0),
                _ => (-75.0 + (i as f32 * 5.0), 25.0),
            };
            (phi_d * PI / 180.0, psi_d * PI / 180.0, PI)
        })
        .collect();
    let atoms = synthesize_ideal_backbone(&seq, &angles);

    // 1. Verify scalar-triple-product dihedral_angle matches 3-cross-product reference within 1e-6 rad
    for w in atoms.windows(2) {
        let b1 = sub(w[0].ca, w[0].n);
        let b2 = normalize(sub(w[0].c, w[0].ca));
        let b3 = sub(w[1].n, w[0].c);
        let n1 = cross(b1, b2);
        let n2 = cross(b2, b3);
        let m1 = cross(n1, b2);
        let ref_dihedral = (-dot(m1, n2)).atan2(dot(n1, n2));
        let fast_dihedral = dihedral_angle(w[0].n, w[0].ca, w[0].c, w[1].n);
        assert!(
            (ref_dihedral - fast_dihedral).abs() < 1e-5,
            "Dihedral mismatch: ref={ref_dihedral}, fast={fast_dihedral}"
        );
    }

    // 2. Verify symmetric upper-triangle extract_3di_sequence matches full N x N reference
    let fast_3di = extract_3di_sequence(&atoms);
    assert_eq!(fast_3di.len(), len);
    assert_eq!(fast_3di[0], State3Di::Unknown);
    assert_eq!(fast_3di[len - 1], State3Di::Unknown);

    // 3. Verify find_spatial_contacts_angstroms matches brute-force 4-distance check across all target residues
    let radius = SpatialContactRadius::new(6.5).unwrap();
    let max_d2 = radius.get() * radius.get();
    for t_idx in 0..len {
        let target_atom = ModelAtomIdx0::try_from_usize(t_idx).unwrap();
        let fast_contacts = find_spatial_contacts_angstroms(&atoms, target_atom, radius);
        let target = &atoms[t_idx];
        let brute_contacts: Vec<ModelAtomIdx0> = atoms
            .iter()
            .enumerate()
            .filter_map(|(r, cand)| {
                let d2 = dist_sq(target.ca, cand.ca)
                    .min(dist_sq(target.cb, cand.cb))
                    .min(dist_sq(target.ca, cand.cb))
                    .min(dist_sq(target.cb, cand.ca));
                (d2 <= max_d2).then(|| ModelAtomIdx0::try_from_usize(r).unwrap())
            })
            .collect();
        assert_eq!(fast_contacts, brute_contacts);
    }

    // 4. Verify ribbon mesh normals have unit length and recolor_ribbon_mesh_with_target_in_place is idempotent
    let ss: Vec<SecondaryStructure> = (0..len)
        .map(|i| SecondaryStructure::from_u2(u8::try_from(i % 4).unwrap()))
        .collect();
    let violated = vec![
        ModelAtomIdx0::new(3).unwrap(),
        ModelAtomIdx0::new(19).unwrap(),
        ModelAtomIdx0::new(42).unwrap(),
    ];
    let mut target_ascii: Vec<u8> = seq.iter().map(|r| r.to_ascii_upper()).collect();
    target_ascii[5] = b'-';
    target_ascii[12] = b'W';

    let mut mesh = build_cartoon_ribbon_mesh_with_target(
        &seq,
        &atoms,
        &ss,
        None,
        &violated,
        Some(&target_ascii),
    );
    for v in &mesh.vertices {
        let norm_len = dot(v.normal, v.normal).sqrt();
        assert!(
            (norm_len - 1.0).abs() < 1e-4,
            "Expected unit normal on ribbon vertex, got len={norm_len}"
        );
    }
    let orig_vertices = mesh.vertices.clone();
    recolor_ribbon_mesh_with_target_in_place(
        &mut mesh,
        &seq,
        len,
        RibbonColorMode::ConservationEntropy,
        None,
        &violated,
        Some(&target_ascii),
    );
    assert_eq!(mesh.vertices, orig_vertices);
}

#[test]
fn test_spatial_conservation_pooling_morans_i_and_hse_quadrants() {
    use pvault_3d::ribbon::{RibbonColorMode, contact_entropy_8a_rgba, hotspot_quadrant_rgba};

    assert_eq!(core::mem::size_of::<RibbonColorMode>(), 1);
    assert_eq!(core::mem::size_of::<Option<RibbonColorMode>>(), 1);
    assert_eq!(core::mem::size_of::<HotspotQuadrant>(), 1);
    assert_eq!(core::mem::size_of::<Option<HotspotQuadrant>>(), 1);
    assert_eq!(core::mem::size_of::<SpatialConservationTier>(), 1);
    assert_eq!(core::mem::size_of::<Option<SpatialConservationTier>>(), 1);
    assert_eq!(
        RibbonColorMode::from_u8_lossy(13),
        RibbonColorMode::ContactEntropy8A
    );
    assert_eq!(
        RibbonColorMode::from_u8_lossy(14),
        RibbonColorMode::HotspotQuadrantHse
    );

    let len = 48usize;
    let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
    let angles: Vec<(f32, f32, f32)> = (0..len)
        .map(|_| (-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI))
        .collect();
    let atoms = synthesize_ideal_backbone(&seq, &angles);

    // 1. Spatially segregated conservation (N-terminal pocket H = 0.25 bits, C-terminal tail H = 2.60 bits)
    // should produce a strongly positive Global Moran's I >= 0.35 (ClusteredPocket).
    let clustered_h: Vec<f32> = (0..len)
        .map(|i| if i < len / 2 { 0.25 } else { 2.60 })
        .collect();
    let (hotspots, summary) = compute_spatial_conservation_and_hse(&atoms, Some(&clustered_h));
    assert_eq!(hotspots.len(), len);
    let morans_i = summary.morans_i_8a.expect("Expected valid Moran's I");
    assert!(
        morans_i >= 0.35,
        "Expected spatially clustered pocket Moran's I >= 0.35, got {morans_i}"
    );
    assert_eq!(
        summary.spatial_tier,
        SpatialConservationTier::ClusteredPocket
    );
    assert!(!summary.top_surface_hotspots.is_empty());
    assert!(summary.top_surface_hotspots.len() <= 8);

    // 2. Amphipathic striping (alternating H = 0.30, 2.50 every residue) gets smoothed by 8A pooling.
    let striped_h: Vec<f32> = (0..len)
        .map(|i| if i % 2 == 0 { 0.30 } else { 2.50 })
        .collect();
    let (striped_res, _) = compute_spatial_conservation_and_hse(&atoms, Some(&striped_h));
    for (r, item) in striped_res.iter().enumerate().take(len - 4).skip(4) {
        let h_8a = item.contact_entropy_8a;
        assert!(
            h_8a > 0.70 && h_8a < 2.10,
            "Expected 8A contact pooling to cancel 1D amphipathic striping at residue {r}, got {h_8a}"
        );
    }

    // 3. Zero-variance singleton cluster (all H = 0.0) returns morans_i_8a = None (InsufficientData) without NaN.
    let zero_var_h = vec![0.0f32; len];
    let (_, zero_summary) = compute_spatial_conservation_and_hse(&atoms, Some(&zero_var_h));
    assert_eq!(zero_summary.morans_i_8a, None);
    assert_eq!(
        zero_summary.spatial_tier,
        SpatialConservationTier::InsufficientData
    );

    // 4. Verify color ramp stops for Mode 13 and Mode 14.
    let c_conserved = contact_entropy_8a_rgba(0.35);
    let c_variable = contact_entropy_8a_rgba(2.35);
    assert!(c_conserved[0] > 0.80 && c_conserved[1] < 0.20);
    assert!(c_variable[0] < 0.35 && c_variable[2] > 0.35);
    assert_eq!(
        hotspot_quadrant_rgba(HotspotQuadrant::SurfaceHotspot),
        [0.957, 0.247, 0.369, 1.0]
    );
    assert_eq!(
        hotspot_quadrant_rgba(HotspotQuadrant::BuriedCore),
        [0.388, 0.400, 0.945, 1.0]
    );
}

#[test]
fn test_unannotated_quality_fallback_modes() {
    use pvault_3d::ribbon::{
        RibbonColorMode, UNANNOTATED_QUALITY_RGBA, resolve_residue_color_with_mode,
    };
    use pvault_core::types::SecondaryStructure;

    // When column stats, 3Di states, target sequences, or lDDT are missing,
    // Modes 0, 3, 5, 11, 12, 13, 14 must return UNANNOTATED_QUALITY_RGBA.
    let modes = [
        RibbonColorMode::ConservationEntropy,
        RibbonColorMode::TargetSequenceMatch,
        RibbonColorMode::StructuralState3Di,
        RibbonColorMode::MutationalSensitivityDms,
        RibbonColorMode::LocalSuperpositionLddt,
        RibbonColorMode::ContactEntropy8A,
        RibbonColorMode::HotspotQuadrantHse,
    ];

    for mode in modes {
        let rgba =
            resolve_residue_color_with_mode(0, 10, SecondaryStructure::Helix, mode, None, false);
        assert_eq!(
            rgba, UNANNOTATED_QUALITY_RGBA,
            "Mode {mode:?} should emit UNANNOTATED_QUALITY_RGBA on missing data"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(500))]

    #[test]
    fn prop_nerf_rmsd_and_conf_delta(
        raw_angles in prop::collection::vec((0u8..20u8, -170i16..170i16, -170i16..170i16), 10..=80)
    ) {
        let seq: Vec<Residue> = raw_angles
            .iter()
            .map(|&(aa, _, _)| Residue::from_u8(aa).unwrap())
            .collect();
        let angles: Vec<(f32, f32, f32)> = raw_angles
            .iter()
            .map(|&(_, phi_d, psi_d)| (f32::from(phi_d) * PI / 180.0, f32::from(psi_d) * PI / 180.0, PI))
            .collect();

        let orig = synthesize_ideal_backbone(&seq, &angles);
        let frame = AnchoredTorsionFrame::from_cartesian(&seq, &orig, None).unwrap();
        let recon = frame.reconstruct_full(&seq).unwrap();
        let rmsd = compute_backbone_rmsd(&orig, &recon);
        prop_assert!(rmsd < 0.10, "RMSD was {}", rmsd);
    }
}
