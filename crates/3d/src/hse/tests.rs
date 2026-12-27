use super::exposure::{
    ResidueHseFrame, accumulate_entropy_8a_pair, accumulate_hse_and_coord_8a_mapped_for_mask,
    accumulate_hse_and_coord_8a_unmapped, accumulate_hse_span_with_hook,
    init_entropy_mapping_with_mask,
};
use super::*;
use crate::nerf::{BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_core::types::Residue;
use std::f32::consts::PI;

#[test]
fn test_hotspot_quadrant_uses_3d_pooled_8a_with_isolated_1d_fallback() {
    let len = 48usize;
    let seq = vec![Residue::A; len];
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); len];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);

    let last = &mut atoms[len - 1];
    for pt in [
        &mut last.n,
        &mut last.ca,
        &mut last.c,
        &mut last.o,
        &mut last.cb,
    ] {
        pt[0] += 100.0;
        pt[1] += 100.0;
        pt[2] += 100.0;
    }

    // Variable background (H = 3.00) with a conserved 8 Å 3D pocket around residue 5
    // (neighbors 2..=8 at H = 0.20, residue 5 itself at H = 1.65 -> non-hotspot in 1D,
    // pooled into SurfaceHotspot in 3D via Ord & Getis G_i* >= 1.6448536) plus an
    // isolated invariant residue at +100 Å (H = 0.0 -> G_i*(3D) == G_i*(1D) >= 1.6448536).
    let mut entropies = vec![3.00f32; len];
    for h in &mut entropies[2..=8] {
        *h = 0.20;
    }
    entropies[5] = 1.65;
    entropies[len - 1] = 0.0;

    let (hotspots, _) = compute_spatial_conservation_and_hse(&atoms, Some(&entropies));
    let res5 = &hotspots[5];
    assert!(res5.coord_8a > 0);
    assert!(res5.contact_entropy_8a < res5.shannon_entropy_bits);
    assert_eq!(res5.quadrant, HotspotQuadrant::SurfaceHotspot);

    let isolated = &hotspots[len - 1];
    assert_eq!(isolated.coord_8a, 0);
    assert_eq!(isolated.quadrant, HotspotQuadrant::SurfaceHotspot);
}

#[test]
fn test_disulfide_vs_exposed_free_cys_and_sap8a_patches() {
    let mut seq = vec![Residue::I; 18];
    seq[1] = Residue::C;
    seq[6] = Residue::C;
    seq[10] = Residue::C;
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);
    // Pack the second 9-residue helical half parallel to the first (`+6.5 A` in Y) so globular `up + down >= 10`
    for j in 9..18 {
        let r = atoms[j - 9];
        atoms[j] = BackboneResidueAtoms {
            n: [r.n[0], r.n[1] + 6.5, r.n[2]],
            ca: [r.ca[0], r.ca[1] + 6.5, r.ca[2]],
            c: [r.c[0], r.c[1] + 6.5, r.c[2]],
            o: [r.o[0], r.o[1] + 6.5, r.o[2]],
            cb: [r.cb[0], r.cb[1] + 6.5, r.cb[2]],
        };
    }
    // Bring Cys 2 (idx 1) and Cys 7 (idx 6) within 3.8 A C_beta distance to form a disulfide bridge
    atoms[6].cb = [atoms[1].cb[0] + 3.6, atoms[1].cb[1], atoms[1].cb[2]];
    atoms[6].ca = [atoms[1].ca[0] + 5.2, atoms[1].ca[1], atoms[1].ca[2]];

    let (hotspots, summary) = compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), None);
    assert_eq!(summary.disulfide_pairs.len(), 1);
    assert_eq!(summary.disulfide_pairs[0].res_i_1based.get(), 2);
    assert_eq!(summary.disulfide_pairs[0].res_j_1based.get(), 7);
    assert_eq!(
        hotspots[1].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    assert_eq!(
        hotspots[6].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    assert_eq!(summary.exposed_free_cysteines.len(), 1);
    assert_eq!(summary.exposed_free_cysteines[0].residue_1based.get(), 11);
    assert_eq!(
        hotspots[10].cys_redox_state,
        Some(CysRedoxState::ExposedFreeThiol)
    );
    assert!(summary.max_sap_8a > SAP_8A_PATCH_THRESHOLD);
}

#[test]
fn test_hse_block_aabb_bit_exact_equivalence_across_lengths() {
    for len in [0usize, 1, 15, 16, 17, 47, 48, 49, 128, 393] {
        let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
        let angles: Vec<(f32, f32, f32)> = (0..len)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "test length <= 393 fits in f32")]
                let fi = i as f32;
                (
                    -1.05 + (fi * 0.03).sin() * 0.25,
                    -0.78 + (fi * 0.03).cos() * 0.25,
                    PI,
                )
            })
            .collect();
        let atoms = synthesize_ideal_backbone(&seq, &angles);
        let entropies: Vec<f32> = (0..len)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "test length <= 393 fits in f32")]
                let fi = i as f32;
                0.35 + (fi * 0.17).sin().abs() * 2.2
            })
            .collect();

        // Unmapped path equivalence against full-span reference
        let mut frames_pruned: Vec<ResidueHseFrame> = (0..len)
            .map(|i| ResidueHseFrame {
                ca: atoms[i].ca,
                unit_dir: compute_outward_sidechain_unit_vector(&atoms, i),
                up: 0,
                down: 0,
                c8: 0,
            })
            .collect();
        let mut frames_ref = frames_pruned.clone();
        accumulate_hse_and_coord_8a_unmapped(&mut frames_pruned);
        for i in 0..len {
            let (head, tail) = frames_ref.split_at_mut(i + 1);
            accumulate_hse_span_with_hook::<false, _>(
                i,
                i + 1,
                &mut head[i],
                tail,
                &[],
                &mut |_, _, _, _, _| {},
            );
        }
        for i in 0..len {
            assert_eq!(frames_pruned[i].up, frames_ref[i].up);
            assert_eq!(frames_pruned[i].down, frames_ref[i].down);
            assert_eq!(frames_pruned[i].c8, frames_ref[i].c8);
        }

        // Mapped path bit-for-bit IEEE-754 equivalence
        let mut frames_mapped_pruned: Vec<ResidueHseFrame> = (0..len)
            .map(|i| ResidueHseFrame {
                ca: atoms[i].ca,
                unit_dir: compute_outward_sidechain_unit_vector(&atoms, i),
                up: 0,
                down: 0,
                c8: 0,
            })
            .collect();
        let mut frames_mapped_ref = frames_mapped_pruned.clone();
        let mut map_pruned = init_entropy_mapping_with_mask(len, Some(&entropies), None);
        let mut map_ref = init_entropy_mapping_with_mask(len, Some(&entropies), None);
        let (m_num_p, m_w_p) = accumulate_hse_and_coord_8a_mapped_for_mask(
            &mut frames_mapped_pruned,
            &mut map_pruned,
            None,
        );
        let mut moran_ref = (0.0f64, 0.0f64);
        for i in 0..len {
            let (head, tail) = frames_mapped_ref.split_at_mut(i + 1);
            accumulate_hse_span_with_hook::<false, _>(
                i,
                i + 1,
                &mut head[i],
                tail,
                &[],
                &mut |idx_i, idx_j, d_sq, _, _| {
                    accumulate_entropy_8a_pair(idx_i, idx_j, d_sq, &mut map_ref, &mut moran_ref);
                },
            );
        }
        assert_eq!(m_num_p.to_bits(), moran_ref.0.to_bits());
        assert_eq!(m_w_p.to_bits(), moran_ref.1.to_bits());
        for i in 0..len {
            assert_eq!(frames_mapped_pruned[i].up, frames_mapped_ref[i].up);
            assert_eq!(frames_mapped_pruned[i].down, frames_mapped_ref[i].down);
            assert_eq!(frames_mapped_pruned[i].c8, frames_mapped_ref[i].c8);
            assert_eq!(
                map_pruned.weighted_h_sum[i].to_bits(),
                map_ref.weighted_h_sum[i].to_bits()
            );
            assert_eq!(
                map_pruned.weight_sum[i].to_bits(),
                map_ref.weight_sum[i].to_bits()
            );
            assert_eq!(
                map_pruned.weight_sq_sum[i].to_bits(),
                map_ref.weight_sq_sum[i].to_bits()
            );
        }
    }
}

#[test]
fn test_rm116_quaternary_interface_masking_and_sap_suppression() {
    let mut seq = vec![Residue::A; 34];
    for r in &mut seq[5..10] {
        *r = Residue::K;
    }
    for r in &mut seq[10..24] {
        *r = Residue::I;
    }
    for r in &mut seq[24..29] {
        *r = Residue::E;
    }
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
    let atoms = synthesize_ideal_backbone(&seq, &angles);

    let (_, summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        ..HseSapInput::new(&atoms)
    });
    assert!(summary.max_sap_8a > SAP_8A_PATCH_THRESHOLD);

    // Verify quaternary interface mask suppresses SAP-8A on masked residues
    let mut mask = vec![false; seq.len()];
    for m in &mut mask[10..24] {
        *m = true;
    }
    let (_, masked_summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        quaternary_interface_mask: Some(&mask),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(masked_summary.protected_interface_residues_count, 14);
    assert!(
        masked_summary.max_sap_8a < SAP_8A_PATCH_THRESHOLD,
        "All hydrophobic Ile residues were masked as quaternary interface, so max_sap_8a must drop"
    );

    // Verify mark_interchain_3d_interface_pair marks close inter-chain contacts
    let mut mask_a = vec![false; atoms.len()];
    let mut mask_b = vec![false; atoms.len()];
    let mut atoms_b = atoms.clone();
    for a in &mut atoms_b {
        a.ca[0] += 6.0;
        a.cb[0] += 6.0;
    }
    mark_interchain_3d_interface_pair(&atoms, &mut mask_a, &atoms_b, &mut mask_b);
    assert!(mask_a.iter().any(|&b| b));
    assert!(mask_b.iter().any(|&b| b));
}

#[test]
fn test_nerf_orientation_gated_disulfide_vs_diverging_strands_cxxc_and_tm_mask() {
    let mut seq = vec![Residue::A; 16];
    seq[1] = Residue::C;
    seq[8] = Residue::C;
    seq[11] = Residue::C;
    seq[14] = Residue::C;
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);

    // Case 1: Convergent NeRF-reconstructed disulfide at |i - j| = 7 (idx 1 & 8),
    // d(CA) = 5.60 A, d(CB) = 4.40 A (<= 4.50 A tight Wave D2 cutoff), with C_alpha->C_beta
    // vectors pointing toward each other.
    atoms[1].ca = [0.0, 0.0, 0.0];
    atoms[1].cb = [0.60, 1.38, 0.0];
    atoms[8].ca = [5.60, 0.0, 0.0];
    atoms[8].cb = [5.00, 1.38, 0.0];

    // Case 2: CXXC metal motif (|11 - 14| = 3) with d(CB) = 4.45 A (> 4.20 A short-sep cutoff) must NOT pair
    atoms[11].ca = [20.0, 0.0, 0.0];
    atoms[11].cb = [20.2, 1.50, 0.0];
    atoms[14].ca = [24.85, 0.0, 0.0];
    atoms[14].cb = [24.65, 1.50, 0.0];

    let mut interface_mask = vec![false; seq.len()];
    interface_mask[14] = true; // Mask Cys15 as quaternary interface residue

    let (hotspots, summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        quaternary_interface_mask: Some(&interface_mask),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(summary.disulfide_pairs.len(), 1);
    assert_eq!(summary.disulfide_pairs[0].res_i_1based.get(), 2);
    assert_eq!(summary.disulfide_pairs[0].res_j_1based.get(), 9);
    assert_eq!(
        hotspots[1].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    assert_eq!(
        hotspots[8].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    assert_eq!(
        hotspots[14].cys_redox_state,
        Some(CysRedoxState::BuriedFreeThiol),
        "Quaternary-interface-masked cysteine must be classified as BuriedFreeThiol, not ExposedFreeThiol"
    );
    assert!(
        !summary
            .exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 15)
    );

    // Case 2b: excised_atom_mask excludes Cys BEFORE pairing, leaves cys_redox_state = None,
    // does not increment buried_free_cysteines_count or protected_interface_residues_count
    let mut excised_mask = vec![false; seq.len()];
    excised_mask[8] = true; // Exclude partner Cys9 into excised SP/tag
    excised_mask[14] = true; // Exclude Cys15 into excised SP/tag
    let (topo_hotspots, topo_summary) =
        compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
            residues: Some(&seq),
            excised_atom_mask: Some(&excised_mask),
            ..HseSapInput::new(&atoms)
        });
    assert_eq!(topo_summary.protected_interface_residues_count, 0);
    assert!(
        topo_summary.disulfide_pairs.is_empty(),
        "Excluded Cys9 must not pair across compartments with active Cys2"
    );
    assert_eq!(topo_hotspots[8].cys_redox_state, None);
    assert_eq!(topo_hotspots[14].cys_redox_state, None);
    assert!(
        !topo_summary
            .exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 9 || c.residue_1based.get() == 15)
    );

    // Case 3: Diverging antiparallel beta-strand cysteines at d(CA) = 4.70 A, d(CB) = 5.10 A must be rejected
    atoms[1].ca = [0.0, 0.0, 0.0];
    atoms[1].cb = [-0.20, 1.50, 0.0];
    atoms[8].ca = [4.70, 0.0, 0.0];
    atoms[8].cb = [4.90, 1.50, 0.0];
    let (_, summary_diverging) = compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), None);
    assert!(
        summary_diverging.disulfide_pairs.is_empty(),
        "Diverging beta-strand cysteines with d(CB) > d(CA) + 0.30 A must not pair as a disulfide"
    );

    // Verify is_alpha_helical_i_i4_segment accepts alpha-helix and rejects extended beta-strand
    let helix_atoms = synthesize_ideal_backbone(
        &[Residue::A; 8],
        &[(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 8],
    );
    let sheet_atoms = synthesize_ideal_backbone(
        &[Residue::A; 8],
        &[(-120.0 * PI / 180.0, 120.0 * PI / 180.0, PI); 8],
    );
    assert!(is_alpha_helical_i_i4_segment(&helix_atoms, 0));
    assert!(!is_alpha_helical_i_i4_segment(&sheet_atoms, 0));
}

#[test]
fn test_membrane_tm_mask_counts_buried_free_cys_and_respects_excised_precedence() {
    let mut seq = vec![Residue::A; 16];
    seq[1] = Residue::C;
    seq[8] = Residue::C;
    seq[14] = Residue::C;
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);
    atoms[1].ca = [0.0, 0.0, 0.0];
    atoms[1].cb = [0.60, 1.38, 0.0];
    atoms[8].ca = [5.60, 0.0, 0.0];
    atoms[8].cb = [5.00, 1.38, 0.0];
    atoms[14].ca = [24.85, 0.0, 0.0];
    atoms[14].cb = [24.65, 1.50, 0.0];

    let mut tm_mask = vec![false; seq.len()];
    tm_mask[14] = true;
    let (tm_hotspots, tm_summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        membrane_tm_atom_mask: Some(&tm_mask),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(tm_summary.disulfide_pairs.len(), 1);
    assert_eq!(
        tm_hotspots[14].cys_redox_state,
        Some(CysRedoxState::BuriedFreeThiol)
    );
    assert!(
        !tm_summary
            .exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 15)
    );
    assert_eq!(tm_summary.buried_free_cysteines_count, 1);

    // Overlap precedence: excised_atom_mask takes precedence over membrane_tm_atom_mask.
    let mut excised_mask = vec![false; seq.len()];
    excised_mask[14] = true;
    let (overlap_hotspots, overlap_summary) =
        compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
            residues: Some(&seq),
            excised_atom_mask: Some(&excised_mask),
            membrane_tm_atom_mask: Some(&tm_mask),
            ..HseSapInput::new(&atoms)
        });
    assert_eq!(overlap_hotspots[14].cys_redox_state, None);
    assert_eq!(overlap_summary.buried_free_cysteines_count, 0);
}

#[test]
fn test_partition_cofactor_contact_clusters_separates_distant_pockets() {
    let mk_atom = |x: f32| BackboneResidueAtoms {
        n: [x - 1.0, 0.0, 0.0],
        ca: [x, 0.0, 0.0],
        c: [x + 1.0, 0.0, 0.0],
        o: [x + 1.5, 1.0, 0.0],
        cb: [x, 1.5, 0.0],
    };
    let atoms = vec![
        mk_atom(0.0),
        mk_atom(4.0),
        mk_atom(8.0),
        mk_atom(30.0),
        mk_atom(35.0),
    ];
    let clusters = partition_cofactor_contact_clusters(&atoms, &[4, 0, 2, 3, 1, 0, 99]);
    assert_eq!(clusters.len(), 2);
    assert_eq!(clusters[0], vec![0, 1, 2]);
    assert_eq!(clusters[1], vec![3, 4]);
}

const HSE_PROD_FILES: [(&str, &str); 23] = [
    ("mod.rs", include_str!("mod.rs")),
    ("apo_metal.rs", include_str!("apo_metal.rs")),
    ("fold_authority.rs", include_str!("fold_authority.rs")),
    ("contacts.rs", include_str!("contacts.rs")),
    ("coord_mode.rs", include_str!("coord_mode.rs")),
    (
        "cys_matching_and_sasa.rs",
        include_str!("cys_matching_and_sasa.rs"),
    ),
    ("disulfide_geom.rs", include_str!("disulfide_geom.rs")),
    ("dto.rs", include_str!("dto.rs")),
    ("excised_disulfide.rs", include_str!("excised_disulfide.rs")),
    ("exposure.rs", include_str!("exposure.rs")),
    ("backbone_geom.rs", include_str!("backbone_geom.rs")),
    (
        "first_shell_verify.rs",
        include_str!("first_shell_verify.rs"),
    ),
    ("holo_metal.rs", include_str!("holo_metal.rs")),
    ("holo_metal_sg.rs", include_str!("holo_metal_sg.rs")),
    (
        "interchain_disulfide.rs",
        include_str!("interchain_disulfide.rs"),
    ),
    (
        "sap_electrostatics.rs",
        include_str!("sap_electrostatics.rs"),
    ),
    ("shrake_rupley.rs", include_str!("shrake_rupley.rs")),
    ("cys_metal.rs", include_str!("cys_metal.rs")),
    (
        "authoritative_disulfide.rs",
        include_str!("authoritative_disulfide.rs"),
    ),
    ("cys_metal_solver.rs", include_str!("cys_metal_solver.rs")),
    ("thiolate_cluster.rs", include_str!("thiolate_cluster.rs")),
    ("quality.rs", include_str!("quality.rs")),
    ("workbench_profile.rs", include_str!("workbench_profile.rs")),
];

#[test]
fn test_hse_submodule_export_totality_degenerate_boundaries_and_line_budgets() {
    // 1. Verify production submodule line budgets (strictly <= 900 lines each)
    for (name, src) in HSE_PROD_FILES {
        let lines = src.lines().count();
        assert!(
            lines <= 900,
            "hse/{name} has {lines} lines, exceeding the 900-line modularization ceiling"
        );
    }

    // 2. Verify all public constants & re-exports resolve via crate::hse::*
    assert_eq!(crate::hse::MAX_REPORTED_HOTSPOTS, 8);
    assert_eq!(crate::hse::MAX_REPORTED_CYS_AUDIT_ENTRIES, 32);
    assert!((crate::hse::HOTSPOT_GETIS_ORD_G_STAR_Z_THRESHOLD - 1.644_853_6).abs() < 1e-6);
    assert_eq!(crate::hse::HOTSPOT_HSE_UP_THRESHOLD, 10);
    assert_eq!(crate::hse::SURFACE_LIABILITY_HSE_UP_MAX, 12);
    assert!((crate::hse::SAP_8A_PATCH_THRESHOLD - 0.50).abs() < 1e-6);
    assert!((crate::hse::DISULFIDE_CB_CUTOFF_A - 4.50).abs() < 1e-6);
    assert!((crate::hse::DISULFIDE_CB_NERF_MAX_A - 4.50).abs() < 1e-6);
    assert!((crate::hse::DISULFIDE_CB_SHORT_SEP_MAX_A - 4.20).abs() < 1e-6);
    assert!((crate::hse::DISULFIDE_CA_CUTOFF_A - 6.50).abs() < 1e-6);

    // 3. Verify degenerate n = 0, n = 1, NaN/Inf entropies, short B-factors, and u16 saturation
    let (empty_spots, empty_sum) = compute_spatial_conservation_and_hse(&[], None);
    assert!(empty_spots.is_empty());
    assert_eq!(
        empty_sum.spatial_tier,
        SpatialConservationTier::InsufficientData
    );
    assert_eq!(empty_sum.morans_i_8a, None);
    assert_eq!(empty_sum.max_sap_8a, 0.0);
    assert_eq!(
        compute_outward_sidechain_unit_vector(&[], 0),
        [0.0, 1.0, 0.0]
    );
    assert!(!is_residue_in_alpha_helix_3d(&[], 0));
    assert!(!is_helical_or_sheet_core(&[], 0));
    assert!(!has_3d_third_metal_ligand_near_hx3h(&[], &[], 0));
    assert_eq!(
        detect_3d_metal_and_disulfide_anchor_spans(&[], &[], None),
        (Vec::new(), Vec::new())
    );

    let degen_atom = BackboneResidueAtoms {
        n: [0.0, 0.0, 0.0],
        ca: [0.0, 0.0, 0.0],
        c: [0.0, 0.0, 0.0],
        o: [0.0, 0.0, 0.0],
        cb: [0.0, 0.0, 0.0],
    };
    assert_eq!(
        compute_outward_sidechain_unit_vector(&[degen_atom], 0),
        [0.0, 1.0, 0.0]
    );
    let (nan_spots, nan_sum) =
        compute_spatial_conservation_and_hse(&[degen_atom], Some(&[f32::NAN, f32::INFINITY]));
    assert_eq!(nan_spots.len(), 1);
    assert!(nan_spots[0].shannon_entropy_bits.is_finite());
    assert_eq!(nan_sum.morans_i_8a, None);

    assert_eq!(
        compute_experimental_bfactor_z_scores(&[40; 5], 5),
        vec![0.0; 5]
    );
    assert_eq!(
        compute_experimental_bfactor_z_scores(&[40; 12], 12),
        vec![0.0; 12]
    );
    assert_eq!(saturating_1based_u16(0), 1);
    assert_eq!(saturating_1based_u16(65_534), 65_535);
    assert_eq!(saturating_1based_u16(100_000), u16::MAX);
}

#[test]
fn test_workbench_spatial_profile_block_aabb_parity_and_masked_flanks() {
    // Compare 80-aa chain (CaBlockAabb active at len >= 64) against 60-aa threshold behavior
    let len = 80usize;
    let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
    let angles: Vec<(f32, f32, f32)> = (0..len)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test index <= 80 fits in f32")]
            let fi = i as f32;
            (
                -1.05 + (fi * 0.05).sin() * 0.20,
                -0.78 + (fi * 0.05).cos() * 0.20,
                PI,
            )
        })
        .collect();
    let atoms = synthesize_ideal_backbone(&seq, &angles);
    let entropies: Vec<f32> = (0..len)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test index <= 80 fits in f32")]
            let fi = i as f32;
            0.25 + (fi * 0.13).sin().abs() * 2.1
        })
        .collect();
    let dms: Vec<f32> = (0..len)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test index <= 80 fits in f32")]
            let fi = i as f32;
            -3.5 + (fi * 0.11).cos() * 2.5
        })
        .collect();
    let mut mapped_mask = vec![true; len];
    for flag in &mut mapped_mask[0..6] {
        *flag = false;
    }

    let report = compute_workbench_spatial_profile(&WorkbenchSpatialProfileInput {
        atoms: &atoms,
        active_residues: &seq,
        shannon_entropies: Some(&entropies),
        mapped_mask: Some(&mapped_mask),
        residue_to_msa_col: None,
        dms_scores: Some(&dms),
        sap_mode: SapComputeMode::Enabled,
    });

    assert_eq!(report.contact_entropy_8a.len(), len);
    assert_eq!(report.dms_delta_e_8a.len(), len);
    assert_eq!(report.sphere_kd_8a.len(), len);
    assert_eq!(report.outward_kd_8a.len(), len);
    assert_eq!(report.surface_sap_8a.len(), len);
    assert_eq!(report.surface_sap_1d.len(), len);
    assert_eq!(report.hse_up.len(), len);
    assert_eq!(report.hse_down.len(), len);
    assert_eq!(report.coord_8a.len(), len);
    assert_eq!(report.coord_10a.len(), len);
    assert_eq!(report.quadrant.len(), len);
    assert_eq!(report.quadrant_1d.len(), len);
    assert!(report.morans_i_8a.is_some());
    assert!(report.surface_sap_8a.iter().all(|v| v.is_finite()));
    assert!(report.sphere_kd_8a.iter().all(|v| v.is_finite()));
    assert!(report.dms_delta_e_8a.iter().all(|v| v.is_finite()));
    // Flanking unmapped residues must never appear in top_surface_hotspots
    for item in &report.top_surface_hotspots {
        assert!(item.res_idx0 >= 6);
    }
}

#[test]
fn test_gapped_cys80_cys95_disulfide_and_broken_helix_contiguity_guards() {
    use pvault_core::types::PolymerGapRun;

    let mut seq = vec![Residue::A; 8];
    seq[3] = Residue::C;
    seq[4] = Residue::C;
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 8];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);
    assert!(is_alpha_helical_i_i4_segment(&atoms, 1));
    assert!(is_helical_or_sheet_core(&atoms, 3));

    // Separate 4-residue segments 0..4 and 4..8 across a 14-residue missing loop (81..=94),
    // bringing Cys80 (idx 3) and Cys95 (idx 4) into canonical disulfide geometry (d_CB = 3.9 A, d_CA = 5.6 A).
    let base_ca = atoms[3].ca;
    let base_cb = atoms[3].cb;
    let shift = [
        (base_ca[0] + 5.6) - atoms[4].ca[0],
        base_ca[1] - atoms[4].ca[1],
        base_ca[2] - atoms[4].ca[2],
    ];
    for at in &mut atoms[4..] {
        for pt in [&mut at.n, &mut at.ca, &mut at.c, &mut at.o, &mut at.cb] {
            pt[0] += shift[0];
            pt[1] += shift[1];
            pt[2] += shift[2];
        }
    }
    atoms[4].cb = [base_cb[0] + 3.9, base_cb[1], base_cb[2]];

    let gaps = [PolymerGapRun {
        atom_idx: 4,
        missing_residues: 14,
    }];
    // Window 1..=5 straddles the break between 3 and 4 -> neither 4-aa half forms a 5-aa helix core
    assert!(!is_alpha_helical_i_i4_segment_with_gaps(&atoms, 1, &gaps));
    assert!(!is_alpha_helical_i_i4_segment(&atoms, 1));
    assert!(!is_helical_or_sheet_core_with_gaps(&atoms, 3, &gaps));

    let (hotspots, summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        polymer_gap_runs: &gaps,
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(summary.disulfide_pairs.len(), 1);
    // DTO indices remain strictly in Domain 3 (ModelAtomPos1: 4 and 5)
    assert_eq!(summary.disulfide_pairs[0].res_i_1based.get(), 4);
    assert_eq!(summary.disulfide_pairs[0].res_j_1based.get(), 5);
    assert_eq!(summary.exposed_free_cysteines_total_count, 0);
    assert_eq!(
        hotspots[3].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    assert_eq!(
        hotspots[4].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    let (_, ss_spans) =
        detect_3d_metal_and_disulfide_anchor_spans_with_gaps(&atoms, &seq, None, None, &gaps);
    assert_eq!(
        ss_spans,
        vec![pvault_core::types::ModelAtomSpan1::from_raw_1based(4, 5).expect("valid span")]
    );
}

fn make_gapped_antiparallel_sheet() -> Vec<BackboneResidueAtoms> {
    use crate::math::{cross, dot, normalize, sub};

    let deg = PI / 180.0;
    let strand_seq = vec![Residue::V; 5];
    let strand_angles = vec![(-135.0 * deg, 135.0 * deg, PI); 5];
    let strand_a = synthesize_ideal_backbone(&strand_seq, &strand_angles);
    let u = normalize(sub(strand_a[4].ca, strand_a[0].ca));
    let co = sub(strand_a[2].o, strand_a[2].c);
    let proj = dot(co, u);
    let v = normalize([
        co[0] - proj * u[0],
        co[1] - proj * u[1],
        co[2] - proj * u[2],
    ]);
    let w = normalize(cross(u, v));
    let mid_ca = [
        f32::midpoint(strand_a[0].ca[0], strand_a[4].ca[0]),
        f32::midpoint(strand_a[0].ca[1], strand_a[4].ca[1]),
        f32::midpoint(strand_a[0].ca[2], strand_a[4].ca[2]),
    ];
    let origin = [
        2.4_f32.mul_add(v[0], mid_ca[0]),
        2.4_f32.mul_add(v[1], mid_ca[1]),
        2.4_f32.mul_add(v[2], mid_ca[2]),
    ];
    let mut gapped_sheet = strand_a.clone();
    for mut partner in strand_a {
        for pt in [
            &mut partner.n,
            &mut partner.ca,
            &mut partner.c,
            &mut partner.o,
            &mut partner.cb,
        ] {
            let d = sub(*pt, origin);
            let dw2 = 2.0 * dot(d, w);
            *pt = [
                origin[0] + dw2 * w[0] - d[0],
                origin[1] + dw2 * w[1] - d[1],
                origin[2] + dw2 * w[2] - d[2],
            ];
        }
        gapped_sheet.push(partner);
    }
    gapped_sheet
}

#[test]
fn test_nicked_helix_and_gapped_beta_hairpin_core_guards() {
    use pvault_core::types::PolymerGapRun;

    let seq_hx = vec![Residue::A; 8];
    let deg = PI / 180.0;
    let angles_hx = vec![(-57.0 * deg, -47.0 * deg, PI); 8];
    let mut nicked_hx = synthesize_ideal_backbone(&seq_hx, &angles_hx);
    assert!(is_alpha_helical_i_i4_segment(&nicked_hx, 1));
    assert!(is_helical_or_sheet_core(&nicked_hx, 3));
    nicked_hx[3].c = [
        nicked_hx[4].n[0] + 3.1,
        nicked_hx[4].n[1],
        nicked_hx[4].n[2],
    ];
    assert!(
        crate::nerf::dist(nicked_hx[3].ca, nicked_hx[4].ca) <= 4.5,
        "CA-CA remains <= 4.5 A while C-N is nicked (> 2.5 A)"
    );
    assert!(!is_alpha_helical_i_i4_segment(&nicked_hx, 1));
    assert!(!is_helical_or_sheet_core(&nicked_hx, 3));

    let gapped_sheet = make_gapped_antiparallel_sheet();
    let sheet_gap = [PolymerGapRun::new(5, 3)];
    assert!(
        is_helical_or_sheet_core_with_gaps(&gapped_sheet, 2, &sheet_gap),
        "beta-strand interior residue adjacent to unmodeled turn must pair across gap via Kabsch-Sander H-bonds"
    );
    let dssp =
        crate::dssp::compute_dssp_secondary_structure_with_gaps(&gapped_sheet, None, &sheet_gap);
    assert_eq!(dssp.states[2], crate::SecondaryStructure::Sheet);
}

#[test]
fn test_uncanonicalized_gap_runs_isolation() {
    use crate::constellation::ConstellationSpec;
    use crate::state3di::extract_3di_sequence_with_gaps;
    use pvault_core::types::PolymerGapRun;

    let gapped_sheet = make_gapped_antiparallel_sheet();
    let messy_gaps = [
        PolymerGapRun::new(0, 9),
        PolymerGapRun::new(99, 5),
        PolymerGapRun::new(3, 1),
        PolymerGapRun::new(1, 0),
        PolymerGapRun::new(3, 2),
    ];
    let canon_gaps = [PolymerGapRun::new(1, 0), PolymerGapRun::new(3, 3)];
    assert_eq!(
        extract_3di_sequence_with_gaps(&gapped_sheet, &messy_gaps),
        extract_3di_sequence_with_gaps(&gapped_sheet, &canon_gaps)
    );
    assert_eq!(
        is_helical_or_sheet_core_with_gaps(&gapped_sheet, 2, &messy_gaps),
        is_helical_or_sheet_core_with_gaps(&gapped_sheet, 2, &canon_gaps)
    );
    let spec = ConstellationSpec::parse("1V-7V:3.0..12.0").unwrap();
    let val_seq = [Residue::V; 6];
    assert_eq!(
        spec.matches_stage1_residues_with_gaps(&val_seq, 0, &messy_gaps),
        spec.matches_stage1_residues_with_gaps(&val_seq, 0, &canon_gaps)
    );
    assert_eq!(
        spec.evaluate_stage2_match_with_gaps(&val_seq, &gapped_sheet, 0, &messy_gaps),
        spec.evaluate_stage2_match_with_gaps(&val_seq, &gapped_sheet, 0, &canon_gaps)
    );
}

#[test]
fn test_wave6_long_range_ca_contact_mask_and_dual_cropped_propka_domain() {
    let n = 80usize;
    let mut seq = vec![Residue::A; n];
    // Acidic N-tail (0..20) + basic folded core (20..80) so MatureRaw vs CroppedCore pI_3D diverge cleanly.
    for r in &mut seq[0..20] {
        *r = Residue::E;
    }
    for r in &mut seq[25..35] {
        *r = Residue::K;
    }
    let mut atoms: Vec<BackboneResidueAtoms> = (0..n)
        .map(|idx| {
            #[expect(clippy::cast_precision_loss, reason = "test index <= 80 fits in f32")]
            let x = (idx as f32) * 15.0;
            BackboneResidueAtoms {
                n: [x - 1.0, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.0, 0.0, 0.0],
                o: [x + 1.5, 1.0, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    // Bring core atom 22 and atom 60 within 5.5 A (|60 - 22| = 38 >= 12 -> anchored!).
    atoms[60].ca = [atoms[22].ca[0], 5.5, 0.0];
    // Bring spaghetti N-tail atom 2 (pLDDT = 35 < 50) within 5.0 A of core atom 40 -> must NOT anchor either!
    atoms[2].ca = [atoms[40].ca[0], -5.0, 0.0];
    // Bring short-range neighbor atom 52 within 4.5 A of isolated core atom 48 (|52 - 48| = 4 < 12) -> must NOT anchor either!
    atoms[52].ca = [atoms[48].ca[0] + 4.5, 0.0, 0.0];

    let mut plddt = vec![88u8; n];
    for q in &mut plddt[0..20] {
        *q = 35;
    }
    let mask_aabb = compute_long_range_ca_contact_mask(
        &atoms,
        &[],
        PerResidue3dQuality::PredictedPlddt(&plddt),
        12,
        8.0,
    );
    assert!(mask_aabb[22] && mask_aabb[60]);
    assert!(
        !mask_aabb[2] && !mask_aabb[40],
        "pLDDT < 50 spaghetti tail atom 2 must neither self-anchor nor anchor core atom 40"
    );
    assert!(
        !mask_aabb[48] && !mask_aabb[52],
        "Short-range |i - j| = 4 < 12 contact must not anchor"
    );

    // Also verify < 64 direct scan path agrees identically on a 48-atom slice (atoms 20..68).
    let mask_short = compute_long_range_ca_contact_mask(
        &atoms[20..68],
        &[],
        PerResidue3dQuality::PredictedPlddt(&plddt[20..68]),
        12,
        8.0,
    );
    assert!(mask_short[2] && mask_short[40]);
    assert!(!mask_short[28] && !mask_short[32]);
}

#[test]
fn test_wave6_variable_spacer_tetrahedral_zn_cage_retains_bystander_thiol() {
    // Same-start variable-spacer C-knuckle `C1-A-A-C4-A(15)-C20-A-A-C23-A-A-C26`:
    // when `(Cys1, Cys4, Cys20, Cys23)` form a 3D tetrahedral Zn2+ cage and `Cys26` is an exposed
    // bystander thiol 18 Å away, `{1, 4, 20, 23}` are MetalCoordinated (4) and `Cys26` is ExposedFreeThiol (1).
    let zn_seq: Vec<Residue> = "CAACAAAAAAAAAAAAAAACAACAAC"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let mut zn_atoms: Vec<BackboneResidueAtoms> = (0..zn_seq.len())
        .map(|idx| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "test index <= 26 fits exactly in f32"
            )]
            let x = 30.0 + (idx as f32) * 15.0;
            BackboneResidueAtoms {
                n: [x - 1.0, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.0, 0.0, 0.0],
                o: [x + 1.5, 1.0, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    let s = 1.0_f32 / 3.0_f32.sqrt();
    let tet_dirs = [[s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]];
    for (&res_idx, &u) in [0_usize, 3, 19, 22].iter().zip(&tet_dirs) {
        let cb = [3.40 * u[0], 3.40 * u[1], 3.40 * u[2]];
        let ca = [4.93 * u[0], 4.93 * u[1], 4.93 * u[2]];
        zn_atoms[res_idx] = BackboneResidueAtoms {
            n: [ca[0] - 0.8, ca[1], ca[2]],
            ca,
            c: [ca[0] + 0.8, ca[1], ca[2]],
            o: [ca[0] + 1.2, ca[1] + 0.8, ca[2]],
            cb,
        };
    }
    // Place 5th bystander Cys26 (idx 25) adjacent to the Zn2+ cage (r_cb = 3.60 Å, HSE_up <= 12):
    // disjoint tetrahedral 4-clique selection commits {1, 4, 20, 23} and leaves Cys26 as ExposedFreeThiol.
    zn_atoms[25] = BackboneResidueAtoms {
        n: [-0.8, 0.0, 5.13],
        ca: [0.0, 0.0, 5.13],
        c: [0.8, 0.0, 5.13],
        o: [1.2, 0.8, 5.13],
        cb: [0.0, 0.0, 3.60],
    };
    let (zn_hotspots, zn_summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&zn_seq),
        ..HseSapInput::new(&zn_atoms)
    });
    assert_eq!(zn_summary.metal_coordinated_cysteines_count, 4);
    assert_eq!(zn_summary.exposed_free_cysteines_total_count, 1);
    for idx in [0_usize, 3, 19, 22] {
        assert_eq!(
            zn_hotspots[idx].cys_redox_state,
            Some(CysRedoxState::MetalCoordinated)
        );
    }
    assert_eq!(
        zn_hotspots[25].cys_redox_state,
        Some(CysRedoxState::ExposedFreeThiol)
    );
    assert!(
        zn_summary
            .exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 26),
        "Bystander Cys26 must remain ExposedFreeThiol while Cys20 is MetalCoordinated"
    );
}

fn build_hse_coord_mode_fixture() -> (Vec<Residue>, Vec<BackboneResidueAtoms>, Vec<bool>) {
    let mut seq = vec![Residue::I; 32];
    seq[1] = Residue::C;
    seq[6] = Residue::C;
    seq[13] = Residue::C;
    seq[18..=24].fill(Residue::E);
    seq[28] = Residue::H;
    seq[29] = Residue::H;

    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);
    for j in 16..32 {
        let r = atoms[j - 16];
        atoms[j] = BackboneResidueAtoms {
            n: [r.n[0], r.n[1] + 6.5, r.n[2]],
            ca: [r.ca[0], r.ca[1] + 6.5, r.ca[2]],
            c: [r.c[0], r.c[1] + 6.5, r.c[2]],
            o: [r.o[0], r.o[1] + 6.5, r.o[2]],
            cb: [r.cb[0], r.cb[1] + 6.5, r.cb[2]],
        };
    }
    atoms[6].cb = [atoms[1].cb[0] + 3.6, atoms[1].cb[1], atoms[1].cb[2]];
    atoms[6].ca = [atoms[1].ca[0] + 5.2, atoms[1].ca[1], atoms[1].ca[2]];

    let mut metal_mask = vec![false; 32];
    metal_mask[28] = true;
    metal_mask[29] = true;
    (seq, atoms, metal_mask)
}

#[test]
fn test_hse_coordinate_mode_polymer_rebased_shifts_all_six_1based_lists_and_keeps_0based_idx() {
    use super::dto::HseCoordinateMode;
    use crate::nerf::PolymerGapRun;

    let (seq, atoms, metal_mask) = build_hse_coord_mode_fixture();

    let mut entropies = vec![2.80f32; 32];
    for h in &mut entropies[3..=7] {
        *h = 0.10;
    }
    for h in &mut entropies[17..=21] {
        *h = 0.15;
    }
    let gaps = [PolymerGapRun::new(10, 10)];
    let origin = 40u16;
    let map_expected =
        |dense_pos: pvault_core::types::ConstructPos1| -> pvault_core::types::ConstructPos1 {
            let idx0 = dense_pos.get() - 1;
            let gap_add = if idx0 >= 10 { 10 } else { 0 };
            pvault_core::types::ConstructPos1::new(origin + idx0 + gap_add + 1).unwrap()
        };

    let (_, dense_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        col_entropies: Some(&entropies),
        polymer_gap_runs: &gaps,
        motif_metal_ligand_mask: Some(&metal_mask),
        coord_mode: HseCoordinateMode::DenseModelAtom1Based,
        ..HseSapInput::new(&atoms)
    });
    let (_, reb_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        col_entropies: Some(&entropies),
        polymer_gap_runs: &gaps,
        motif_metal_ligand_mask: Some(&metal_mask),
        coord_mode: HseCoordinateMode::PolymerRebased {
            origin_0based: origin,
        },
        ..HseSapInput::new(&atoms)
    });

    assert!(!dense_sum.top_surface_hotspots.is_empty());
    assert!(!dense_sum.disulfide_pairs.is_empty());
    assert!(!dense_sum.exposed_free_cysteines.is_empty());
    assert!(!dense_sum.metal_coordinated_residues.is_empty());

    for (d, r) in dense_sum
        .top_surface_hotspots
        .iter()
        .zip(&reb_sum.top_surface_hotspots)
    {
        assert_eq!(r.residue_num, map_expected(d.residue_num));
    }
    for (d, r) in dense_sum
        .disulfide_pairs
        .iter()
        .zip(&reb_sum.disulfide_pairs)
    {
        assert_eq!(r.res_i_1based, map_expected(d.res_i_1based));
        assert_eq!(r.res_j_1based, map_expected(d.res_j_1based));
    }
    for (d, r) in dense_sum
        .exposed_free_cysteines
        .iter()
        .zip(&reb_sum.exposed_free_cysteines)
    {
        assert_eq!(r.residue_1based, map_expected(d.residue_1based));
    }
    let expected_metals: Vec<pvault_core::types::ConstructPos1> = dense_sum
        .metal_coordinated_residues
        .iter()
        .map(|&m| map_expected(m))
        .collect();
    assert_eq!(reb_sum.metal_coordinated_residues, expected_metals);
}

#[test]
fn test_workbench_profile_non_globular_sap_and_dms_proxy() {
    // 1. Non-globular extended 4-aa peptide (A-K-K-A) has coord_10a < 10 -> surface_sap_8a must be 0.0.
    let seq = [Residue::A, Residue::K, Residue::K, Residue::A];
    let atoms = vec![
        BackboneResidueAtoms {
            n: [-1.0, 0.0, 0.0],
            ca: [0.0, 0.0, 0.0],
            c: [1.0, 0.0, 0.0],
            o: [1.0, 1.0, 0.0],
            cb: [0.0, -1.5, 0.0],
        },
        BackboneResidueAtoms {
            n: [4.0, 0.0, 0.0],
            ca: [5.0, 0.0, 0.0],
            c: [6.0, 0.0, 0.0],
            o: [6.0, 1.0, 0.0],
            cb: [5.0, -1.5, 0.0],
        },
        BackboneResidueAtoms {
            n: [9.0, 0.0, 0.0],
            ca: [10.0, 0.0, 0.0],
            c: [11.0, 0.0, 0.0],
            o: [11.0, 1.0, 0.0],
            cb: [10.0, 1.5, 0.0],
        },
        BackboneResidueAtoms {
            n: [14.0, 0.0, 0.0],
            ca: [15.0, 0.0, 0.0],
            c: [16.0, 0.0, 0.0],
            o: [16.0, 1.0, 0.0],
            cb: [15.0, -1.5, 0.0],
        },
    ];
    let dms_only = [-2.0_f32, -1.0, -0.5, -3.0];
    let rep = compute_workbench_spatial_profile(
        &WorkbenchSpatialProfileInput::new(&atoms, &seq).with_dms_scores(&dms_only),
    );
    assert!(
        rep.surface_sap_8a.iter().all(|&s| s == 0.0),
        "Non-globular peptide (coord_10a < 10) must zero surface_sap_8a: {:?}",
        rep.surface_sap_8a
    );
    // dms_scores must be pooled even when shannon_entropies is None
    let w_01 = (-25.0_f32 / 36.0).exp();
    let expected_dms_0 = (-2.0 - w_01) / (1.0 + w_01);
    assert!(
        (rep.dms_delta_e_8a[0] - expected_dms_0).abs() < 1e-5,
        "Expected pooled dms_delta_e_8a {expected_dms_0} without shannon_entropies, got {}",
        rep.dms_delta_e_8a[0]
    );

    // 2. Canonical conservation_dms_proxy checks clamping & scaling
    assert!((conservation_dms_proxy(0.0, 1.0) - (-4.321_928 * 1.4)).abs() < 1e-5);
    assert!((conservation_dms_proxy(1.0, 0.5) - (-(4.321_928 - 1.0) * 1.4 * 0.5)).abs() < 1e-5);
    assert_eq!(conservation_dms_proxy(f32::NAN, 1.0), 0.0);
}

#[test]
fn test_max_sap_8a_matches_eligible_surface_aggregation_patch_predicate() {
    // Construct a 15-residue globular slab (all coord_10a >= 10, outward sidechains along +Z):
    // Pro[0] sits at (0, 0, 0) flanked by exposed Ile[1] at (-6.0, 0, 0) and Trp[2] at (+6.0, 0, 0)
    // (d(Ile[1], Trp[2]) = 12.0 A > 8.0 A), with 12 buried Asp neighbors below (z = -4.0..-6.0 A)
    // providing globular coord_10a >= 10 while keeping hse_up <= 4 for all three surface residues.
    // Pro[0] accumulates SAP from both Ile[1] and Trp[2] (raw sap_8a > 0.90), while neither
    // Ile[1] nor Trp[2] sees the other (> 8.0 A) so both stay < 0.85.
    let mut seq = vec![Residue::G; 15];
    seq[0] = Residue::P;
    seq[1] = Residue::V;
    seq[2] = Residue::V;
    let mk_atom = |ca: [f32; 3], cb_dz: f32| BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1], ca[2] - 0.8],
        ca,
        c: [ca[0] + 1.2, ca[1], ca[2] - 0.8],
        o: [ca[0] + 1.5, ca[1] + 0.5, ca[2] - 1.2],
        cb: [ca[0], ca[1], ca[2] + cb_dz],
    };
    let mut atoms = vec![
        mk_atom([0.0, 0.0, 0.0], 1.5),
        mk_atom([-5.2, 0.0, 0.0], 1.5),
        mk_atom([5.2, 0.0, 0.0], 1.5),
    ];
    // 12 globular-core Gly residues tightly beneath the surface plane (`z = -3.8 A`) so
    // Pro[0], Val[1], and Val[2] all achieve coord_10a >= 12 (`sap_globular == true`)
    // while keeping their hse_up <= 4.
    let base_xy = [
        [-3.5_f32, -2.0],
        [-3.5, 2.0],
        [-2.0, -2.0],
        [-2.0, 2.0],
        [-0.8, -1.5],
        [-0.8, 1.5],
        [0.8, -1.5],
        [0.8, 1.5],
        [2.0, -2.0],
        [2.0, 2.0],
        [3.5, -2.0],
        [3.5, 2.0],
    ];
    for [x, y] in base_xy {
        atoms.push(mk_atom([x, y, -3.8], -1.5));
    }

    let (hotspots, summary) = compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), None);
    assert!(
        hotspots[0].sap_8a >= SAP_8A_PATCH_THRESHOLD,
        "Test precondition: exposed Pro[0] must achieve raw sap_8a >= {SAP_8A_PATCH_THRESHOLD}, got {} (up={}, down={})",
        hotspots[0].sap_8a,
        hotspots[0].hse_up,
        hotspots[0].hse_down
    );
    assert!(
        hotspots[1].sap_8a < SAP_8A_PATCH_THRESHOLD && hotspots[2].sap_8a < SAP_8A_PATCH_THRESHOLD,
        "Test precondition: flanking Val[1] ({}) and Val[2] ({}) must stay < {SAP_8A_PATCH_THRESHOLD}",
        hotspots[1].sap_8a,
        hotspots[2].sap_8a
    );
    assert!(
        summary.max_sap_8a < SAP_8A_PATCH_THRESHOLD,
        "INV-SAP-MAX-PATCH-PARITY-1: max_sap_8a ({}) must exclude non-patch-center Pro[0] ({}) and stay < {SAP_8A_PATCH_THRESHOLD}",
        summary.max_sap_8a,
        hotspots[0].sap_8a
    );
    let expected_eligible_max = hotspots[1].sap_8a.max(hotspots[2].sap_8a);
    assert_eq!(summary.max_sap_8a, expected_eligible_max);
}

fn build_convex_protrusion_and_idr_fixture() -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
    let mut seq = vec![Residue::A; 26];
    for r in &mut seq[0..6] {
        *r = Residue::E;
    }
    for r in &mut seq[18..26] {
        *r = Residue::K;
    }
    let make_atom = |ca: [f32; 3], cb: [f32; 3]| BackboneResidueAtoms {
        n: [ca[0] - 1.0, ca[1], ca[2]],
        ca,
        c: [ca[0] + 1.0, ca[1], ca[2]],
        o: [ca[0] + 1.0, ca[1] + 1.0, ca[2]],
        cb,
    };
    let mut atoms = Vec::with_capacity(seq.len());
    atoms.push(make_atom([0.0, 0.0, 0.0], [0.0, 1.5, 0.0]));
    let lower_pts: [[f32; 3]; 17] = [
        [2.5, -3.5, 0.0],
        [-2.5, -3.5, 0.0],
        [0.0, -3.5, 2.5],
        [0.0, -3.5, -2.5],
        [3.0, -4.5, 3.0],
        [-3.0, -4.5, 3.0],
        [3.0, -4.5, -3.0],
        [-3.0, -4.5, -3.0],
        [4.5, -5.0, 0.0],
        [-4.5, -5.0, 0.0],
        [0.0, -5.0, 4.5],
        [0.0, -5.0, -4.5],
        [2.0, -6.5, 2.0],
        [-2.0, -6.5, 2.0],
        [2.0, -6.5, -2.0],
        [-2.0, -6.5, -2.0],
        [0.0, -7.5, 0.0],
    ];
    for pt in lower_pts {
        atoms.push(make_atom(pt, [pt[0], pt[1] - 1.5, pt[2]]));
    }
    for k in 0u8..8 {
        let x = 40.0 + f32::from(k) * 3.8;
        atoms.push(make_atom([x, 0.0, 0.0], [x, 1.5, 0.0]));
    }
    (seq, atoms)
}

#[test]
fn test_oracle_surface_sap_profile_retains_convex_folded_protrusion_and_excludes_idr_tail() {
    let (seq, atoms) = build_convex_protrusion_and_idr_fixture();
    let mut plddt = vec![96u8; seq.len()];
    for q in &mut plddt[18..26] {
        *q = 60;
    }

    let prof = compute_surface_sap_profile(&HseSapInput {
        residues: Some(&seq),
        quality_track: PerResidue3dQuality::PredictedPlddt(&plddt),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(prof.hse_up[0], 0);
    assert!(prof.sap_globular_flags[0]);
    assert!(!prof.sap_globular_flags[21]);
}

#[test]
fn rca2_disulfide_pairs_total_count_exceeds_inline_cap_of_16() {
    // 36 well-separated disulfide pairs (C-C at 4.0 A CB-CB; pairs separated by 30 A in X,
    // sequence separation >= 5 via 4 inert Alanines between paired Cysteines).
    let mut seq = Vec::new();
    let mut atoms = Vec::new();
    for pair_idx in 0..36usize {
        #[expect(
            clippy::cast_precision_loss,
            reason = "pair_idx < 36 fits exactly in f32"
        )]
        let base_x = (pair_idx as f32) * 30.0;
        // First Cys of pair
        seq.push(Residue::C);
        atoms.push(BackboneResidueAtoms {
            n: [base_x - 1.0, 0.0, 0.0],
            ca: [base_x, 0.0, 0.0],
            c: [base_x + 1.0, 0.0, 0.0],
            o: [base_x + 1.5, 0.5, 0.0],
            cb: [base_x, 1.5, 0.0],
        });
        // 4 spacer Alanines far away in Y so |i - j| == 5 >= MIN_DISULFIDE_SEQ_SEP
        for sp in 0..4usize {
            #[expect(clippy::cast_precision_loss, reason = "sp < 4 fits exactly in f32")]
            let y = 50.0 + (sp as f32) * 5.0;
            seq.push(Residue::A);
            atoms.push(BackboneResidueAtoms {
                n: [base_x - 1.0, y, 0.0],
                ca: [base_x, y, 0.0],
                c: [base_x + 1.0, y, 0.0],
                o: [base_x + 1.5, y + 0.5, 0.0],
                cb: [base_x, y + 1.5, 0.0],
            });
        }
        // Second Cys of pair: CB at [base_x, 5.5, 0.0] -> 4.0 A CB-CB, CA at [base_x, 5.2, 0.0] -> 5.2 A CA-CA
        seq.push(Residue::C);
        atoms.push(BackboneResidueAtoms {
            n: [base_x - 1.0, 5.2, 0.0],
            ca: [base_x, 5.2, 0.0],
            c: [base_x + 1.0, 5.2, 0.0],
            o: [base_x + 1.5, 5.7, 0.0],
            cb: [base_x, 5.5, 0.0],
        });
    }
    let (_, summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(
        summary.disulfide_pairs.len(),
        32,
        "Default WireCapped disulfide_pairs must cap at MAX_REPORTED_CYS_AUDIT_ENTRIES (32)"
    );
    assert_eq!(
        summary.disulfide_pairs_total_count, 36,
        "disulfide_pairs_total_count must report the full 36 detected disulfide pairs"
    );
    let (_, untruncated) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        cys_list_limit: CysAuditListLimit::Untruncated,
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(
        untruncated.disulfide_pairs.len(),
        36,
        "Untruncated channel must deliver all 36 intra-chain disulfide pairs"
    );
    assert_eq!(untruncated.disulfide_pairs_total_count, 36);
}

#[test]
fn test_surface_sap_profile_matches_spatial_conservation_hse_and_sap_parity() {
    let mut atoms = Vec::new();
    let mut seq = Vec::new();
    for i in 0..24usize {
        #[expect(clippy::cast_precision_loss, reason = "i < 24 fits exactly in f32")]
        let base_x = (i as f32) * 1.4;
        let base_y = if i < 12 { 0.0 } else { 18.0 };
        let res = if i < 10 {
            Residue::D
        } else if i == 10 || i == 11 {
            Residue::A
        } else if i < 16 {
            Residue::R
        } else {
            Residue::V
        };
        seq.push(res);
        atoms.push(BackboneResidueAtoms {
            n: [base_x - 0.5, base_y, 0.0],
            ca: [base_x, base_y, 0.0],
            c: [base_x + 0.5, base_y, 0.0],
            o: [base_x + 0.5, base_y + 0.8, 0.0],
            cb: [base_x, base_y + 1.5, 0.0],
        });
    }
    let input = HseSapInput {
        residues: Some(&seq),
        ..HseSapInput::new(&atoms)
    };
    let (hotspots, _summary) = compute_spatial_conservation_hse_sap_with_input(&input);
    let prof = compute_surface_sap_profile(&input);
    assert_eq!(prof.sap_scores.len(), seq.len());
    for (i, h) in hotspots.iter().enumerate() {
        assert_eq!(prof.hse_up[i], h.hse_up);
        let rounded_sap = (prof.sap_scores[i] * 1000.0).round() / 1000.0;
        assert!((rounded_sap - h.sap_8a).abs() < 1e-4);
    }
}

#[test]
fn test_wave_d2_tight_backbone_disulfide_cutoff() {
    // INV-D2-DISULFIDE-METAL-PRECEDENCE-1: backbone-only d(CB) = 5.19 A (> 4.50 A) is rejected
    let mut seq = vec![Residue::A; 16];
    seq[1] = Residue::C;
    seq[8] = Residue::C;
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);
    atoms[1].ca = [0.0, 0.0, 0.0];
    atoms[1].cb = [0.205, 1.50, 0.0];
    atoms[8].ca = [5.60, 0.0, 0.0];
    atoms[8].cb = [5.395, 1.50, 0.0];
    let (_, summary_wide) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        ..HseSapInput::new(&atoms)
    });
    assert!(
        summary_wide.disulfide_pairs.is_empty(),
        "Backbone-only d(CB) = 5.19 A (> 4.50 A) must be rejected without exact chi1 SG-SG"
    );
}

#[test]
fn hse_ref_segment_rebased_excludes_foreign_fusion_atoms_and_guards_empty_target() {
    use crate::hse::HseCoordinateMode;
    use pvault_core::types::{REF_SEG_FLAG_PRIMARY_ACC, RawRefSeqSegment, RefSegmentTarget};

    // 10 target P07550 residues (ALA, pos 100..=109) + 10 foreign P00720 fusion residues (CYS + hydrophobic ILE/PHE/VAL)
    let mut seq = vec![Residue::A; 10];
    seq.extend_from_slice(&[
        Residue::C,
        Residue::I,
        Residue::F,
        Residue::V,
        Residue::W,
        Residue::I,
        Residue::F,
        Residue::V,
        Residue::L,
        Residue::C,
    ]);
    let mut atoms = synthesize_ideal_backbone(
        &seq,
        &vec![(-120.0 * PI / 180.0, 120.0 * PI / 180.0, PI); seq.len()],
    );
    // Arrange target atoms in a line and foreign atoms nearby so foreign atoms are exposed
    for (i, a) in atoms.iter_mut().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "i < 20 fits exactly in f32")]
        let x = (i as f32) * 3.8;
        a.ca = [x, 0.0, 0.0];
        a.cb = [x, 1.5, 0.0];
    }
    let entropies = vec![0.4f32; seq.len()];
    let segs = [
        RawRefSeqSegment {
            ref_accession: RawRefSeqSegment::encode_ref_accession("P07550").expect("P07550"),
            chain_atom_start: 0,
            chain_atom_end: 10,
            ref_start_1based: 100,
            ref_end_1based: 109,
            flags: REF_SEG_FLAG_PRIMARY_ACC,
            reserved: [0; 7],
        },
        RawRefSeqSegment {
            ref_accession: RawRefSeqSegment::encode_ref_accession("P00720").expect("P00720"),
            chain_atom_start: 10,
            chain_atom_end: 20,
            ref_start_1based: 2,
            ref_end_1based: 11,
            flags: 0,
            reserved: [0; 7],
        },
    ];

    let (_spots, summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        col_entropies: Some(&entropies),
        coord_mode: HseCoordinateMode::RefSegmentRebased {
            ref_segments: &segs,
            target: RefSegmentTarget::ExactAccession("P07550"),
        },
        ..HseSapInput::new(&atoms)
    });

    // Foreign CYS residues (indices 10 & 19 in P00720) must be completely excluded!
    assert!(
        summary.exposed_free_cysteines.is_empty(),
        "Foreign fusion free CYS must not leak into target summary: {:?}",
        summary.exposed_free_cysteines
    );
    assert_eq!(summary.exposed_free_cysteines_total_count, 0);
    assert_eq!(summary.buried_free_cysteines_count, 0);
    // Total quadrant count must strictly equal the 10 target P07550 atoms, never 20
    let total_quads = summary.quadrant_counts.surface_hotspot
        + summary.quadrant_counts.buried_core
        + summary.quadrant_counts.surface_mutable
        + summary.quadrant_counts.buried_variable;
    assert_eq!(total_quads, 10);
    // Every emitted hotspot must lie strictly within canonical 100..=109
    for h in &summary.top_surface_hotspots {
        assert!(
            (100..=109).contains(&h.residue_num.get()),
            "Hotspot {} outside P07550 canonical range 100..=109",
            h.residue_num.get()
        );
    }

    // Empty target match (included_count == 0) must return finite zeros and zero NaNs!
    let (_empty_spots, empty_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        col_entropies: Some(&entropies),
        coord_mode: HseCoordinateMode::RefSegmentRebased {
            ref_segments: &segs,
            target: RefSegmentTarget::ExactAccession("NO_SUCH_ACC"),
        },
        ..HseSapInput::new(&atoms)
    });
    assert!(empty_sum.mean_hse_up.is_finite() && empty_sum.mean_hse_up == 0.0);
    assert!(empty_sum.mean_coord_8a.is_finite() && empty_sum.mean_coord_8a == 0.0);
    assert!(empty_sum.max_sap_8a.is_finite() && empty_sum.max_sap_8a == 0.0);
    assert!(empty_sum.morans_i_8a.is_none());
    assert!(empty_sum.top_surface_hotspots.is_empty());
    assert!(empty_sum.exposed_free_cysteines.is_empty());
}

#[test]
fn rm153_compute_hse_up_counts_and_site_fusion_reliability_track_parity() {
    use pvault_core::epistasis::{SiteMembraneContext, SiteStructuralConfidence};

    let atoms: Vec<BackboneResidueAtoms> = (0..40)
        .map(|i| {
            let t = i as f32 * 0.9;
            let ca = [t.cos() * 4.5, t.sin() * 4.5, i as f32 * 1.5];
            let n = [ca[0] - 1.2, ca[1] - 0.5, ca[2] - 0.4];
            let c = [ca[0] + 1.2, ca[1] + 0.5, ca[2] + 0.4];
            let cb = [ca[0] + t.cos() * 1.5, ca[1] + t.sin() * 1.5, ca[2]];
            BackboneResidueAtoms {
                n,
                ca,
                c,
                o: [c[0], c[1] + 1.2, c[2]],
                cb,
            }
        })
        .collect();

    let hse_fast = compute_hse_up_counts(&atoms);
    let (hotspots, _) = compute_spatial_conservation_and_hse(&atoms, None);
    let hse_full: Vec<u8> = hotspots.iter().map(|h| h.hse_up).collect();
    assert_eq!(hse_fast, hse_full);
    assert!(compute_hse_up_counts(&[]).is_empty());

    let mut plddt = vec![88u8; atoms.len()];
    plddt[0] = 0;
    plddt[1] = 255; // unannotated sentinel
    let mut tm_mask = vec![false; atoms.len()];
    tm_mask[10..20].fill(true);
    let track = build_site_fusion_reliability_track(&SiteFusionTrackInput {
        tm_atom_mask: Some(&tm_mask),
        ..SiteFusionTrackInput::new(&atoms, PerResidue3dQuality::PredictedPlddt(&plddt))
    });
    assert_eq!(track.len(), atoms.len());
    assert_eq!(
        track[0].confidence,
        SiteStructuralConfidence::PredictedPlddt(0)
    );
    assert_eq!(track[0].confidence.confidence_factor(), 0.0);
    assert_eq!(
        track[1].confidence,
        SiteStructuralConfidence::PredictedPlddt(255)
    );
    assert_eq!(track[1].confidence.confidence_factor(), 0.0);
    assert_eq!(track[12].membrane, SiteMembraneContext::TRANSMEMBRANE_HELIX);
    assert_eq!(track[2].membrane, SiteMembraneContext::SOLUBLE);
    assert_eq!(track[12].hse_up, hse_fast[12]);
    assert!(track[12].circular_variance.is_some());

    // Ideal alpha-helix on an unannotated NMR template keeps interior residues ExperimentalOrdered (c_3D == 1.0),
    // while synthetic non-H-bonded > 5 aa experimental coils map cleanly to ExperimentalLongCoil.
    let deg = PI / 180.0;
    let helix_seq = vec![Residue::A; 16];
    let helix_angles = vec![(-57.0 * deg, -47.0 * deg, PI); 16];
    let helix_atoms = synthesize_ideal_backbone(&helix_seq, &helix_angles);
    let nmr_helix_track = build_site_fusion_reliability_track(&SiteFusionTrackInput {
        residues: Some(&helix_seq),
        ..SiteFusionTrackInput::new(&helix_atoms, PerResidue3dQuality::Unannotated)
    });
    for slot in &nmr_helix_track[2..14] {
        assert_eq!(
            slot.confidence,
            SiteStructuralConfidence::ExperimentalOrdered
        );
        assert_eq!(slot.membrane, SiteMembraneContext::SOLUBLE);
    }
}

fn mk_test_ca_atom(ca: [f32; 3]) -> BackboneResidueAtoms {
    BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1], ca[2]],
        ca,
        c: [ca[0] + 1.2, ca[1], ca[2]],
        o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
        cb: [ca[0], ca[1] - 1.5, ca[2]],
    }
}

#[test]
fn rm156_circular_variance_geometry_ordering_and_degenerate_guards() {
    // 1. Symmetric octahedron around origin -> exact CV == 1.0 at center, convex tips CV < 0.5.
    let oct_atoms = vec![
        mk_test_ca_atom([0.0, 0.0, 0.0]),
        mk_test_ca_atom([5.0, 0.0, 0.0]),
        mk_test_ca_atom([-5.0, 0.0, 0.0]),
        mk_test_ca_atom([0.0, 5.0, 0.0]),
        mk_test_ca_atom([0.0, -5.0, 0.0]),
        mk_test_ca_atom([0.0, 0.0, 5.0]),
        mk_test_ca_atom([0.0, 0.0, -5.0]),
    ];
    let cv_oct = compute_circular_variance(&oct_atoms);
    assert!(
        (cv_oct[0] - 1.0).abs() < 1e-5,
        "isotropic sphere center must yield CV == 1.0, got {}",
        cv_oct[0]
    );

    // 2. Concave hemisphere vs. convex tip ordering.
    let mut concave = vec![mk_test_ca_atom([0.0, 0.0, 0.0])];
    for &(x, y, z) in &[
        (5.0, 0.0, -1.0),
        (-5.0, 0.0, -1.0),
        (0.0, 5.0, -1.0),
        (0.0, -5.0, -1.0),
        (0.0, 0.0, -5.0),
        (3.5, 3.5, 1.5),
        (-3.5, -3.5, 1.5),
    ] {
        concave.push(mk_test_ca_atom([x, y, z]));
    }
    let cv_concave = compute_circular_variance(&concave)[0];

    let convex = vec![
        mk_test_ca_atom([0.0, 0.0, 0.0]),
        mk_test_ca_atom([1.0, 0.0, -5.0]),
        mk_test_ca_atom([-1.0, 0.0, -5.0]),
        mk_test_ca_atom([0.0, 1.0, -5.0]),
        mk_test_ca_atom([0.0, -1.0, -5.0]),
        mk_test_ca_atom([0.0, 0.0, -7.0]),
    ];
    let cv_convex = compute_circular_variance(&convex)[0];
    assert!(
        cv_oct[0] > cv_concave && cv_concave > cv_convex && cv_convex > 0.0,
        "expected CV ordering buried ({}) > concave ({}) > convex ({}) > 0",
        cv_oct[0],
        cv_concave,
        cv_convex
    );

    // 3. Isolated, coincident, and NaN atoms fail closed cleanly to 0.0.
    let deg_atoms = vec![
        mk_test_ca_atom([0.0, 0.0, 0.0]),
        mk_test_ca_atom([0.0, 0.0, 0.0]),
        mk_test_ca_atom([50.0, 0.0, 0.0]),
        mk_test_ca_atom([f32::NAN, 0.0, 0.0]),
    ];
    assert_eq!(compute_circular_variance(&deg_atoms), vec![0.0; 4]);
    assert!(compute_circular_variance(&[]).is_empty());
}

#[test]
fn rm156_circular_variance_aabb_parity_large_chain() {
    let n = 64usize;
    let chain: Vec<BackboneResidueAtoms> = (0..n)
        .map(|i| {
            let t = i as f32 * 0.45;
            mk_test_ca_atom([5.5 * t.cos(), 5.5 * t.sin(), i as f32 * 1.4])
        })
        .collect();
    let (hse_fused, cv_aabb) = compute_hse_and_circular_variance(&chain);
    assert_eq!(hse_fused, compute_hse_up_counts(&chain));
    for (i, &cv_val) in cv_aabb.iter().enumerate() {
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        let mut sz = 0.0_f64;
        let mut cnt = 0u32;
        for (j, atom_j) in chain.iter().enumerate() {
            if i == j {
                continue;
            }
            let d = [
                atom_j.ca[0] - chain[i].ca[0],
                atom_j.ca[1] - chain[i].ca[1],
                atom_j.ca[2] - chain[i].ca[2],
            ];
            let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if d2 > 1e-8 && d2 <= 144.0 {
                let inv = 1.0_f64 / f64::from(d2).sqrt();
                sx += f64::from(d[0]) * inv;
                sy += f64::from(d[1]) * inv;
                sz += f64::from(d[2]) * inv;
                cnt += 1;
            }
        }
        let expected_f64 = if cnt == 0 {
            0.0_f64
        } else {
            (1.0 - (sx * sx + sy * sy + sz * sz).sqrt() / f64::from(cnt)).clamp(0.0, 1.0)
        };
        assert!(
            (f64::from(cv_val) - expected_f64).abs() < 1e-6,
            "CV CaBlockAabb mismatch at {i}: {cv_val} vs {expected_f64}"
        );
    }
}

fn build_rm156_patch_fixture() -> (Vec<BackboneResidueAtoms>, [u8; 9], [f32; 9]) {
    let atoms = vec![
        mk_test_ca_atom([0.0, 0.0, 0.0]),
        mk_test_ca_atom([4.5, 0.0, 0.0]),
        mk_test_ca_atom([0.0, 4.5, 0.0]),
        mk_test_ca_atom([4.5, 4.5, 0.0]),
        mk_test_ca_atom([2.0, 2.0, -4.0]),
        mk_test_ca_atom([2.0, 2.0, 4.0]),
        mk_test_ca_atom([40.0, 0.0, 0.0]),
        mk_test_ca_atom([44.5, 0.0, 0.0]),
        mk_test_ca_atom([42.0, 0.0, -4.0]),
    ];
    let hse_up = [4u8, 4, 4, 4, 18, 4, 4, 4, 18];
    let cons = [0.70_f32, 0.95, 0.92, 0.90, 1.0, f32::NAN, 0.10, 0.10, 1.0];
    (atoms, hse_up, cons)
}

#[test]
fn rm156_conserved_surface_patch_isolation_and_buried_core_exclusion() {
    let (atoms, hse_up, cons) = build_rm156_patch_fixture();
    let scores = compute_conserved_surface_patch_scores(&atoms, &hse_up, &cons);
    assert_eq!(scores[4], SurfacePatchScore::ZERO);
    assert_eq!(scores[5], SurfacePatchScore::ZERO);
    assert_eq!(scores[8], SurfacePatchScore::ZERO);
    assert_eq!(scores[6].surface_neighbors, 1);
    assert!(
        (scores[6].patch_conservation - 0.10).abs() < 1e-5,
        "buried core must not bleed into variable surface PC_i, got {}",
        scores[6].patch_conservation
    );
    assert_eq!(scores[0].surface_neighbors, 3);
    assert!(
        scores[0].patch_conservation > CONSERVED_SURFACE_PATCH_PROTECTION_THRESHOLD,
        "rim residue inside conserved 3D patch must exceed protection threshold, got {}",
        scores[0].patch_conservation
    );
}

#[test]
fn rm156_conserved_surface_patch_rescue_protection_and_occupancy_gate() {
    let (atoms, hse_up, cons) = build_rm156_patch_fixture();
    let hotspots: Vec<ResidueSpatialHotspot> = hse_up
        .iter()
        .enumerate()
        .map(|(i, &up)| ResidueSpatialHotspot {
            residue_idx: u16::try_from(i).expect("idx"),
            hse_up: up,
            hse_down: 6,
            coord_8a: 4,
            coord_10a: 6,
            shannon_entropy_bits: 1.5,
            contact_entropy_8a: 1.5,
            quadrant: HotspotQuadrant::SurfaceMutable,
            sap_8a: 1.10,
            cys_redox_state: None,
        })
        .collect();
    let mk_priors = || -> Vec<ResidueEvolutionaryPrior> {
        cons.iter()
            .enumerate()
            .map(|(i, &c)| ResidueEvolutionaryPrior {
                construct_pos: pvault_core::types::ConstructPos1::try_from_usize(i + 1),
                wt_residue: Residue::L,
                aa_log2_odds: [1.0; 20],
                aa_freq_pct: [20; 20],
                shannon_entropy_bits: if i < 4 { 0.8 } else { 3.5 },
                occupancy: if i == 5 { 0.30 } else { 0.95 },
                is_protected_site: false,
                has_msa_coverage: true,
                t_jet: if i == 5 {
                    pvault_core::epistasis::OptionalUnitQ8::from_unit_f32(1.0)
                } else if c.is_finite() {
                    pvault_core::epistasis::OptionalUnitQ8::from_unit_f32(c)
                } else {
                    pvault_core::epistasis::OptionalUnitQ8::NONE
                },
            })
            .collect()
    };

    let mut shallow_priors = mk_priors();
    assert_eq!(
        mark_conserved_surface_patch_protected_priors(
            &atoms,
            &hotspots,
            &mut shallow_priors,
            12.0,
            20
        ),
        0
    );
    assert!(shallow_priors.iter().all(|p| !p.is_protected_site));

    let mut deep_priors = mk_priors();
    let locked = mark_conserved_surface_patch_protected_priors(
        &atoms,
        &hotspots,
        &mut deep_priors,
        45.0,
        50,
    );
    assert_eq!(locked, 4);
    for (idx, prior) in deep_priors.iter().enumerate().take(4) {
        assert!(
            prior.is_protected_site,
            "conserved patch atom {idx} must be protected"
        );
    }
    assert!(
        !deep_priors[5].is_protected_site,
        "low-occupancy loop (occ=0.30) must not be locked despite t_jet=1.0"
    );
    assert!(!deep_priors[6].is_protected_site);
    assert!(!deep_priors[7].is_protected_site);
}

#[test]
fn rm156_experimental_long_coil_modality_and_mobile_precedence() {
    use pvault_core::epistasis::SiteStructuralConfidence;
    use pvault_core::types::PolymerGapRun;

    let deg = PI / 180.0;
    let seq = vec![Residue::A; 10];
    let coil_angles = vec![(-120.0 * deg, 120.0 * deg, PI); 10];
    let coil_atoms = synthesize_ideal_backbone(&seq, &coil_angles);

    // 1. Experimental template: 10-aa contiguous coil triggers ExperimentalLongCoil(10).
    let half_b = vec![40u8; 10]; // uniform 20 A^2 (not mobile)
    let exp_track = build_site_fusion_reliability_track(&SiteFusionTrackInput {
        residues: Some(&seq),
        ..SiteFusionTrackInput::new(
            &coil_atoms,
            PerResidue3dQuality::ExperimentalHalfBFactor(&half_b),
        )
    });
    assert!(
        exp_track
            .iter()
            .all(|s| s.confidence == SiteStructuralConfidence::ExperimentalLongCoil(10))
    );

    // 2. Inserting a PolymerGapRun at idx 5 splits 10-aa coil into two 5-aa coils (<= 5) -> ExperimentalOrdered!
    let gap = [PolymerGapRun::new(5, 3)];
    let split_track = build_site_fusion_reliability_track(&SiteFusionTrackInput {
        residues: Some(&seq),
        gap_runs: &gap,
        ..SiteFusionTrackInput::new(
            &coil_atoms,
            PerResidue3dQuality::ExperimentalHalfBFactor(&half_b),
        )
    });
    assert!(
        split_track
            .iter()
            .all(|s| s.confidence == SiteStructuralConfidence::ExperimentalOrdered)
    );

    // 3. Predicted AFDB model NEVER emits ExperimentalLongCoil (retains PredictedPlddt).
    let plddt = vec![85u8; 10];
    let pred_track = build_site_fusion_reliability_track(&SiteFusionTrackInput {
        residues: Some(&seq),
        ..SiteFusionTrackInput::new(&coil_atoms, PerResidue3dQuality::PredictedPlddt(&plddt))
    });
    assert!(
        pred_track
            .iter()
            .all(|s| s.confidence == SiteStructuralConfidence::PredictedPlddt(85))
    );
}

#[test]
fn test_mark_interchain_interface_contacts_dual_aabb_cb_and_overlay() {
    use pvault_core::epistasis::{SiteFusionReliability, SiteMembraneContext};

    let make_atom = |ca: [f32; 3], cb: [f32; 3]| BackboneResidueAtoms {
        n: [ca[0] - 1.45, ca[1], ca[2]],
        ca,
        c: [ca[0] + 1.52, ca[1], ca[2]],
        o: [ca[0] + 1.52, ca[1] + 1.23, ca[2]],
        cb,
    };

    // Build >= 64 partner atoms (activating dual CaBlockAabb) far away except atom 55, whose
    // Ca is 9.8 A away from self[0].ca (> 8.0 A) while its Cb faces self[0].cb at 6.8 A (<= 8.0 A).
    let mut partner: Vec<BackboneResidueAtoms> = (0..64)
        .map(|j| {
            let x = 200.0 + (j as f32) * 4.0;
            make_atom([x, 0.0, 0.0], [x, 1.5, 0.0])
        })
        .collect();
    partner[55] = make_atom([9.8, 0.0, 0.0], [8.3, 0.0, 0.0]);
    partner[10] = make_atom([f32::NAN, 0.0, 0.0], [f32::NAN, 0.0, 0.0]);

    let self_atoms = vec![
        make_atom([0.0, 0.0, 0.0], [1.5, 0.0, 0.0]), // Cb-Cb = 6.8 A <= 8.0, Ca-Ca = 9.8 A > 8.0 -> HIT
        make_atom([0.0, 50.0, 0.0], [0.0, 51.5, 0.0]), // far -> MISS
        make_atom([f32::NAN, 0.0, 0.0], [f32::NAN, 0.0, 0.0]), // non-finite -> MISS (fail-closed)
    ];

    let mut mask = vec![false; self_atoms.len()];
    assert!(mark_interchain_interface_contacts(
        &self_atoms,
        &partner,
        OLIGOMER_INTERFACE_CONTACT_CUTOFF_A,
        &mut mask
    ));
    assert_eq!(mask, vec![true, false, false]);

    let mut rel = vec![
        SiteFusionReliability {
            membrane: SiteMembraneContext::TRANSMEMBRANE_HELIX,
            ..SiteFusionReliability::NEUTRAL
        },
        SiteFusionReliability::NEUTRAL,
        SiteFusionReliability::NEUTRAL,
    ];
    overlay_oligomeric_interface_onto_reliability(&mask, &mut rel);
    assert_eq!(
        rel[0].membrane,
        SiteMembraneContext::TRANSMEMBRANE_OLIGOMER_INTERFACE
    );
    assert_eq!(rel[1].membrane, SiteMembraneContext::SOLUBLE);
    assert_eq!(rel[2].membrane, SiteMembraneContext::SOLUBLE);
}

#[test]
fn quality_exp_bfactor_z_scores_modality_dispatch() {
    // PerResidue3dQuality::exp_bfactor_z_scores modality dispatch
    let half_b = [40u8, 40, 40, 40, 40, 80, 80, 80, 80, 80];
    assert!(
        PerResidue3dQuality::Unannotated
            .exp_bfactor_z_scores(10)
            .is_none()
    );
    assert!(
        PerResidue3dQuality::PredictedPlddt(&half_b)
            .exp_bfactor_z_scores(10)
            .is_none()
    );
    assert_eq!(
        PerResidue3dQuality::ExperimentalHalfBFactor(&half_b).exp_bfactor_z_scores(10),
        Some(compute_experimental_bfactor_z_scores(&half_b, 10))
    );
}

#[test]
fn test_hse_up_down_counts_ignores_nan_residues_in_short_and_aabb_paths() {
    let mk = |ca: [f32; 3]| BackboneResidueAtoms {
        n: [ca[0] - 1.0, ca[1], ca[2]],
        ca,
        c: [ca[0] + 1.0, ca[1], ca[2]],
        o: [ca[0] + 1.0, ca[1] + 1.0, ca[2]],
        cb: [ca[0], ca[1] + 1.5, ca[2]],
    };
    let nan_atom = BackboneResidueAtoms {
        n: [f32::NAN; 3],
        ca: [f32::NAN; 3],
        c: [f32::NAN; 3],
        o: [f32::NAN; 3],
        cb: [f32::NAN; 3],
    };

    // Short path (< CA_BLOCK_MIN_CHAIN_LEN)
    let clean = vec![
        mk([0.0, 0.0, 0.0]),
        mk([0.0, 5.0, 0.0]),
        mk([0.0, -5.0, 0.0]),
    ];
    let clean_hse = compute_hse_up_down_counts(&clean);
    let mut with_nan = clean.clone();
    with_nan.push(nan_atom);
    let nan_hse = compute_hse_up_down_counts(&with_nan);
    assert_eq!(&nan_hse[..3], &clean_hse[..3]);
    assert_eq!(nan_hse[3], (0, 0));

    // AABB path (>= CA_BLOCK_MIN_CHAIN_LEN)
    let long_clean: Vec<BackboneResidueAtoms> =
        (0..70).map(|k| mk([k as f32 * 3.8, 0.0, 0.0])).collect();
    let long_clean_hse = compute_hse_up_down_counts(&long_clean);
    let mut long_nan = long_clean;
    long_nan.push(nan_atom);
    let long_nan_hse = compute_hse_up_down_counts(&long_nan);
    assert_eq!(&long_nan_hse[..70], &long_clean_hse[..70]);
    assert_eq!(long_nan_hse[70], (0, 0));
}

#[test]
fn wave5a_req7a_find_excised_native_disulfide_partners_exact_matching_and_controls() {
    let mk_atom = |ca: [f32; 3], cb: [f32; 3]| BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1], ca[2]],
        ca,
        c: [ca[0] + 1.2, ca[1], ca[2]],
        o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
        cb,
    };
    // 10-residue native template with a covalent disulfide between atom 1 (Cys) and atom 8 (Cys):
    // Cα-Cα = 5.2 Å, Cβ-Cβ = 3.8 Å (canonical Petersen et al. 1999 geometry).
    let mut atoms: Vec<BackboneResidueAtoms> = (0..10)
        .map(|k| mk_atom([k as f32 * 4.5, 20.0, 0.0], [k as f32 * 4.5, 21.5, 0.0]))
        .collect();
    atoms[1] = mk_atom([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    atoms[8] = mk_atom([5.2, 0.0, 0.0], [4.8, 0.0, 0.0]);
    let mut native_residues = vec![Residue::A; 10];
    native_residues[1] = Residue::C;
    native_residues[8] = Residue::C;

    let check = |atoms: &[BackboneResidueAtoms],
                 native: &[Residue],
                 unpaired: &[usize],
                 unmapped: &[bool],
                 construct_res: Option<&[Option<Residue>]>| {
        find_excised_native_disulfide_partners(&ExcisedDisulfidePartnerInput {
            atoms,
            native_residues: native,
            gap_runs: &[],
            chi_frame: None,
            mapped_unpaired_cys_atoms: unpaired,
            unmapped_atom_mask: unmapped,
            construct_residue_at_atom: construct_res,
            authoritative_disulfide_pairs: &[],
        })
    };

    // 1. Excised partner (atom 8 unmapped): must report `ExcisedByTruncation` for `(1, 8)`.
    let mut unmapped_excised = vec![false; 10];
    unmapped_excised[8] = true;
    unmapped_excised[9] = true;
    assert_eq!(
        check(&atoms, &native_residues, &[1], &unmapped_excised, None),
        vec![BrokenNativeDisulfidePartner {
            retained_cys_atom_idx: 1,
            partner_atom_idx: 8,
            cause: BrokenDisulfideCause::ExcisedByTruncation,
            mutant_residue: None,
        }]
    );

    // 2a. Unanchored / low-ID ortholog (`construct_residue_at_atom = None`) with mapped partner:
    //     must abstain cleanly (`INV-W8-1`).
    let unmapped_none = vec![false; 10];
    assert!(
        check(&atoms, &native_residues, &[1], &unmapped_none, None).is_empty(),
        "Mapped partner without high-ID/parent construct residues must NOT be flagged"
    );

    // 2b. High-ID / parent-anchored point substitution (`C->A` at atom 8 leaving Cys at atom 1
    //     orphaned): must report `MutatedToNonCys { mutant_residue: Some(Residue::A) }`.
    let mut construct_at_atom: Vec<Option<Residue>> =
        native_residues.iter().copied().map(Some).collect();
    construct_at_atom[8] = Some(Residue::A);
    assert_eq!(
        check(
            &atoms,
            &native_residues,
            &[1],
            &unmapped_none,
            Some(&construct_at_atom)
        ),
        vec![BrokenNativeDisulfidePartner {
            retained_cys_atom_idx: 1,
            partner_atom_idx: 8,
            cause: BrokenDisulfideCause::MutatedToNonCys,
            mutant_residue: Some(Residue::A),
        }]
    );

    // 2c. Double knockout of BOTH partners of the same bond (`C->A` at both 1 and 8): neither is
    //     in `mapped_unpaired_cys_atoms`, so zero orphaned thiol fires (`INV-W8-1`).
    construct_at_atom[1] = Some(Residue::A);
    assert!(
        check(
            &atoms,
            &native_residues,
            &[],
            &unmapped_none,
            Some(&construct_at_atom)
        )
        .is_empty(),
        "Double knockout of both partners must emit zero orphaned-thiol conflict"
    );

    // 3. Exact 1-to-1 matching guard: if native template has a third Cys at atom 5 strictly
    //    closer to ideal 3.80 Å with atom 8 than atom 1 (CB-CB 3.80 Å vs 4.50 Å), exact matching
    //    pairs (5, 8) so atom 1 must NOT falsely claim atom 8 as its excised partner.
    atoms[1] = mk_atom([0.0, 0.0, 0.0], [0.3, 0.0, 0.0]); // CB dist to atom 8 = 4.50 Å
    atoms[5] = mk_atom([5.2, 5.0, 0.0], [4.8, 3.8, 0.0]); // CB dist to atom 8 = 3.80 Å (ideal)
    native_residues[5] = Residue::C;
    let contested = check(&atoms, &native_residues, &[1], &unmapped_excised, None);
    assert!(
        contested.is_empty(),
        "Native partner already covalently paired to a closer native Cys must NOT falsely match atom 1: {contested:?}"
    );
}

proptest::proptest! {
    #[test]
    fn wave12_cys_pair_geometry_verdict_intrachain_interchain_parity_and_twilight_monotonicity(
        cb_dist in 2.60f32..=5.80f32,
        sep in 1usize..=20usize,
    ) {
        use crate::hse::{
            CryoEmTwilightPolicy, CysPairGeometryVerdict, CysPairSeparation,
            DISULFIDE_CB_CRYOEM_TWILIGHT_MAX_A, DISULFIDE_CB_CUTOFF_A,
            evaluate_cys_pair_geometry,
        };
        let ca_dist = (cb_dist + 1.40).min(7.20);
        let half_ca = ca_dist * 0.5;
        let half_cb = cb_dist * 0.5;
        let a = BackboneResidueAtoms {
            n: [-half_ca - 1.2, 0.8, 0.0],
            ca: [-half_ca, 0.0, 0.0],
            c: [-half_ca - 1.2, -0.8, 0.0],
            o: [-half_ca - 2.2, -0.8, 0.0],
            cb: [-half_cb, 0.0, 0.0],
        };
        let b = BackboneResidueAtoms {
            n: [half_ca + 1.2, 0.8, 0.0],
            ca: [half_ca, 0.0, 0.0],
            c: [half_ca + 1.2, -0.8, 0.0],
            o: [half_ca + 2.2, -0.8, 0.0],
            cb: [half_cb, 0.0, 0.0],
        };

        // 1. Strict policy (<= 2.20 A / AFDB / NMR): NEVER emits CryoEmTwilightAmbiguous.
        let strict_intra = evaluate_cys_pair_geometry(
            &a,
            &b,
            None,
            None,
            CysPairSeparation::Intrachain { effective_sep: sep },
            CryoEmTwilightPolicy::StrictCutoffOnly,
        );
        let strict_is_twilight = matches!(
            strict_intra,
            CysPairGeometryVerdict::CryoEmTwilightAmbiguous { .. }
        );
        proptest::prop_assert!(!strict_is_twilight);

        // 2. Cryo-EM twilight policy (> 2.20 A):
        let twi_intra = evaluate_cys_pair_geometry(
            &a,
            &b,
            None,
            None,
            CysPairSeparation::Intrachain { effective_sep: sep },
            CryoEmTwilightPolicy::AllowOver2_2A,
        );
        let twi_inter = evaluate_cys_pair_geometry(
            &a,
            &b,
            None,
            None,
            CysPairSeparation::Interchain,
            CryoEmTwilightPolicy::AllowOver2_2A,
        );
        if sep >= 4 {
            // Intrachain (sep >= 4) and Interchain verdicts must match identically.
            proptest::prop_assert_eq!(twi_intra, twi_inter);
        }
        if cb_dist <= DISULFIDE_CB_CUTOFF_A - 0.02 && sep >= 4 {
            let is_verified = matches!(twi_intra, CysPairGeometryVerdict::VerifiedDisulfide(_));
            proptest::prop_assert!(is_verified);
        } else if cb_dist > DISULFIDE_CB_CUTOFF_A + 0.02
            && cb_dist <= DISULFIDE_CB_CRYOEM_TWILIGHT_MAX_A - 0.02
        {
            if sep == 1 || sep == 3 {
                // Adjacent C-C and reduced C-x-x-C must NEVER enter cryo-EM twilight abstention.
                proptest::prop_assert_eq!(twi_intra, CysPairGeometryVerdict::NotDisulfide);
            } else {
                let is_twilight = matches!(
                    twi_intra,
                    CysPairGeometryVerdict::CryoEmTwilightAmbiguous { .. }
                );
                proptest::prop_assert!(is_twilight);
            }
        } else if cb_dist > DISULFIDE_CB_CRYOEM_TWILIGHT_MAX_A + 0.05 {
            proptest::prop_assert_eq!(twi_intra, CysPairGeometryVerdict::NotDisulfide);
        }

        // 3. Divergent Cβ vectors pointing away from each other must always return NotDisulfide.
        let a_div = BackboneResidueAtoms {
            cb: [-half_ca - 1.5, 0.0, 0.0],
            ..a
        };
        let b_div = BackboneResidueAtoms {
            cb: [half_ca + 1.5, 0.0, 0.0],
            ..b
        };
        let div_verdict = evaluate_cys_pair_geometry(
            &a_div,
            &b_div,
            None,
            None,
            CysPairSeparation::Intrachain {
                effective_sep: sep.max(4),
            },
            CryoEmTwilightPolicy::AllowOver2_2A,
        );
        proptest::prop_assert_eq!(div_verdict, CysPairGeometryVerdict::NotDisulfide);
    }
}

#[test]
fn wave12_first_shell_verify_fails_closed_without_authentic_sidechain_chis() {
    use crate::hse::verify_soft_ch_first_shell_excludes_carboxylates;
    use crate::nerf::AnchoredTorsionFrame;
    use pvault_core::types::Residue;

    let atoms = vec![
        BackboneResidueAtoms {
            n: [0.0, 0.0, 0.0],
            ca: [1.4, 0.0, 0.0],
            c: [2.0, 1.3, 0.0],
            o: [2.0, 2.5, 0.0],
            cb: [1.9, -0.8, 1.1],
        };
        4
    ];
    let residues = [Residue::H, Residue::H, Residue::H, Residue::E];
    // Synthetic frame without authentic sidechain chi angles must fail closed (return false)
    // so non-His/Cys carboxylates are never dropped without 3D heavy-atom verification.
    let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
    assert!(!verify_soft_ch_first_shell_excludes_carboxylates(
        &atoms,
        &residues,
        &frame,
        &[0, 1, 2],
        &[3],
    ));
}

#[test]
fn wave1b_disulfide_cosine_normalization_at_0_25_boundary_and_degenerate_cb() {
    use crate::hse::{
        CryoEmTwilightPolicy, CysPairGeometryVerdict, CysPairSeparation, evaluate_cys_pair_geometry,
    };

    // Place CA_a at (0,0,0), CA_b at (5.80,0,0) so d_CA = 5.80 A.
    // Residue B points strongly inward along -x: CB_b = (5.80 - 1.521, 0, 0) = (4.279, 0, 0),
    // so proj_b_cos = -1.0 < 0.25.
    // Residue A has |CB_a - CA_a| = 1.521 A at angle theta from +x axis:
    //   - At theta = 102 deg: cos(102 deg) = -0.2079 > -0.25 (MUST PASS dimensionless check!),
    //     whereas the old unnormalized dot product was 1.521 * (-0.2079) = -0.3162 < -0.25!
    //     Check d_CB = sqrt((4.279 - 1.521*cos(102))^2 + (1.521*sin(102))^2) = 4.83 A <= 5.15
    //     and d_CB = 4.83 <= d_CA - 0.15 = 5.65 A!
    //   - At theta = 106 deg: cos(106 deg) = -0.2756 < -0.25 (MUST FAIL!).
    let mk_atom = |ca: [f32; 3], cb: [f32; 3]| BackboneResidueAtoms {
        n: [ca[0] - 1.0, ca[1] + 0.8, ca[2]],
        ca,
        c: [ca[0] + 1.0, ca[1] - 0.8, ca[2]],
        o: [ca[0] + 1.8, ca[1] - 0.8, ca[2]],
        cb,
    };
    let atom_b = mk_atom([5.80, 0.0, 0.0], [5.80 - 1.521, 0.0, 0.0]);
    let cb_at_deg = |deg: f32| {
        let rad = deg.to_radians();
        [1.521 * rad.cos(), 1.521 * rad.sin(), 0.0]
    };

    let a_102 = mk_atom([0.0, 0.0, 0.0], cb_at_deg(102.0));
    let v_102 = evaluate_cys_pair_geometry(
        &a_102,
        &atom_b,
        None,
        None,
        CysPairSeparation::Intrachain { effective_sep: 6 },
        CryoEmTwilightPolicy::AllowOver2_2A,
    );
    assert!(
        matches!(
            v_102,
            CysPairGeometryVerdict::CryoEmTwilightAmbiguous { .. }
        ),
        "cos(102 deg) = -0.208 > -0.25 must pass dimensionless twilight check, got {v_102:?}"
    );

    let a_106 = mk_atom([0.0, 0.0, 0.0], cb_at_deg(106.0));
    let v_106 = evaluate_cys_pair_geometry(
        &a_106,
        &atom_b,
        None,
        None,
        CysPairSeparation::Intrachain { effective_sep: 6 },
        CryoEmTwilightPolicy::AllowOver2_2A,
    );
    assert_eq!(
        v_106,
        CysPairGeometryVerdict::NotDisulfide,
        "cos(106 deg) = -0.276 < -0.25 must fail twilight check"
    );

    // Degenerate zero-length CA == CB must fail closed (not yield proj_cos = 0.0 > -0.25).
    let a_degen = mk_atom([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let v_degen = evaluate_cys_pair_geometry(
        &a_degen,
        &atom_b,
        None,
        None,
        CysPairSeparation::Intrachain { effective_sep: 6 },
        CryoEmTwilightPolicy::AllowOver2_2A,
    );
    assert_eq!(
        v_degen,
        CysPairGeometryVerdict::NotDisulfide,
        "Degenerate CA == CB must fail closed in twilight convergence check"
    );
}

#[test]
fn wave1b_disulfide_heavy_atom_cb_sg_sg_angle_and_chi3_validation() {
    use crate::hse::{
        CryoEmTwilightPolicy, CysPairGeometryVerdict, CysPairSeparation, DisulfideEvidenceKind,
        evaluate_cys_pair_geometry,
    };

    // Place SG_a at (0, 0, 0), SG_b at (2.033, 0, 0) (ideal Petersen 1999 bond length).
    // Place CB_a at angle theta_a from +x (SG_a -> SG_b), length d_CS = 1.81 A in the xy plane,
    // and CB_b at angle theta_b from -x (SG_b -> SG_a), rotated around x by dihedral chi3_deg.
    let eval_with_angles = |theta_a_deg: f32, theta_b_deg: f32, chi3_deg: f32| {
        let sg_a = [0.0_f32, 0.0, 0.0];
        let sg_b = [2.033_f32, 0.0, 0.0];
        let d_cs = 1.81_f32;
        let ta = theta_a_deg.to_radians();
        let tb = theta_b_deg.to_radians();
        let chi = chi3_deg.to_radians();
        let cb_a = [d_cs * ta.cos(), d_cs * ta.sin(), 0.0];
        let r_b = d_cs * tb.sin();
        let cb_b = [sg_b[0] - d_cs * tb.cos(), r_b * chi.cos(), r_b * chi.sin()];
        // Place CA outward from CB by 1.52 A so backbone distances stay within [3.0, 6.5] A.
        let ca_a = [cb_a[0] - 0.8, cb_a[1] + 1.2, cb_a[2]];
        let ca_b = [
            cb_b[0] + 0.8,
            cb_b[1] + 1.2 * chi.cos(),
            cb_b[2] + 1.2 * chi.sin(),
        ];
        let mk = |ca: [f32; 3], cb: [f32; 3]| BackboneResidueAtoms {
            n: [ca[0] - 1.0, ca[1] + 0.5, ca[2]],
            ca,
            c: [ca[0] + 1.0, ca[1] - 0.5, ca[2]],
            o: [ca[0] + 1.8, ca[1] - 0.5, ca[2]],
            cb,
        };
        let a = mk(ca_a, cb_a);
        let b = mk(ca_b, cb_b);
        evaluate_cys_pair_geometry(
            &a,
            &b,
            Some(sg_a),
            Some(sg_b),
            CysPairSeparation::Intrachain { effective_sep: 8 },
            CryoEmTwilightPolicy::StrictCutoffOnly,
        )
    };

    // 1. Canonical first-principles symmetric Petersen (1999) envelope
    //    (CB-SG-SG in [75, 135], |chi3| in [30, 150]) MUST PASS as Tier 0 SgHeavyAtomVerified.
    for (ta, tb, chi3) in [
        (104.0, 104.0, -87.0),
        (104.0, 104.0, 97.0),
        (82.0, 128.0, 45.0),
        (125.0, 80.0, -135.0),
        (76.0, 134.0, 32.0),
        (134.0, 76.0, -148.0),
    ] {
        let v = eval_with_angles(ta, tb, chi3);
        assert!(
            matches!(
                v,
                CysPairGeometryVerdict::VerifiedDisulfide(g)
                    if g.evidence == DisulfideEvidenceKind::SgHeavyAtomVerified
            ),
            "Valid disulfide (theta_a={ta}, theta_b={tb}, chi3={chi3}) must pass SgHeavyAtomVerified, got {v:?}"
        );
    }

    // 2. Out-of-envelope angle/torsion (planar cis |chi3| < 30, planar trans |chi3| > 150,
    //    acute CB-SG-SG < 75, or collinear > 135) MUST fail closed to NotDisulfide whenever
    //    real SG coordinates are present (never demoting to passing QuantizedFallback, CA-8).
    for (ta, tb, chi3, label) in [
        (104.0, 104.0, 0.0, "planar cis-eclipsed chi3=0"),
        (104.0, 104.0, 20.0, "cis-eclipsed chi3=20"),
        (104.0, 104.0, 165.0, "trans-eclipsed chi3=165"),
        (104.0, 104.0, 180.0, "planar trans-eclipsed chi3=180"),
        (60.0, 104.0, 90.0, "acute CB-SG-SG=60"),
        (150.0, 104.0, -90.0, "obtuse CB-SG-SG=150"),
    ] {
        let v = eval_with_angles(ta, tb, chi3);
        assert_eq!(
            v,
            CysPairGeometryVerdict::NotDisulfide,
            "Out-of-envelope heavy-atom disulfide ({label}) must fail closed to NotDisulfide, got {v:?}"
        );
    }
}

#[test]
fn wave2_disulfide_fallback_clash_degenerate_and_divergent_fail_closed() {
    use crate::hse::{
        CryoEmTwilightPolicy, CysPairGeometryVerdict, CysPairSeparation, evaluate_cys_pair_geometry,
    };

    // Universal steric backbone clash floor (d_CB < 2.50 A) and degenerate zero-length CB-SG
    // MUST fail closed to NotDisulfide even when d_SG = 2.033 A:
    let mk_atom = |ca: [f32; 3], cb: [f32; 3]| BackboneResidueAtoms {
        n: [ca[0] - 1.0, ca[1] + 0.5, ca[2]],
        ca,
        c: [ca[0] + 1.0, ca[1] - 0.5, ca[2]],
        o: [ca[0] + 1.8, ca[1] - 0.5, ca[2]],
        cb,
    };
    let clash_a = mk_atom([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    let clash_b = mk_atom([3.2, 0.0, 0.0], [2.2, 0.0, 0.0]); // d_CB = 1.2 A < 2.50 A, convergent!
    let v_clash = evaluate_cys_pair_geometry(
        &clash_a,
        &clash_b,
        Some([0.0, 1.5, 0.0]),
        Some([2.033, 1.5, 0.0]),
        CysPairSeparation::Intrachain { effective_sep: 8 },
        CryoEmTwilightPolicy::StrictCutoffOnly,
    );
    assert_eq!(
        v_clash,
        CysPairGeometryVerdict::NotDisulfide,
        "Steric backbone clash (d_CB = 1.2 A < 2.50 A) must fail closed even at d_SG = 2.033 A"
    );

    // Degenerate zero-length CB-SG (sg_a == cb_a) must fail closed (Rejected -> NotDisulfide):
    let conv_a = mk_atom([0.0, 0.0, 0.0], [1.5, 0.0, 0.0]);
    let conv_b_ok = mk_atom([6.5, 0.0, 0.0], [5.0, 0.0, 0.0]); // d_CB = 3.5 A, convergent
    let v_degen = evaluate_cys_pair_geometry(
        &conv_a,
        &conv_b_ok,
        Some(conv_a.cb), // zero-length CB-SG vector!
        Some([conv_a.cb[0] + 2.033, 0.0, 0.0]),
        CysPairSeparation::Intrachain { effective_sep: 8 },
        CryoEmTwilightPolicy::StrictCutoffOnly,
    );
    assert_eq!(
        v_degen,
        CysPairGeometryVerdict::NotDisulfide,
        "Degenerate zero-length CB-SG vector must fail closed to NotDisulfide"
    );

    // Divergent rotamer d_SG = 3.20 A (> 2.95 A) must stay hard-rejected even on convergent CB-CB:
    let v_divergent = evaluate_cys_pair_geometry(
        &conv_a,
        &conv_b_ok,
        Some([1.5, 1.8, 0.0]),
        Some([4.7, 1.8, 0.0]), // d_SG = 3.20 A > 2.95 A
        CysPairSeparation::Intrachain { effective_sep: 8 },
        CryoEmTwilightPolicy::StrictCutoffOnly,
    );
    assert_eq!(
        v_divergent,
        CysPairGeometryVerdict::NotDisulfide,
        "Divergent thiol rotamer (d_SG = 3.20 A > 2.95 A) must stay hard-rejected"
    );
}

#[test]
fn wave1b_disulfide_ssot_3tier_rank_key_eliminates_inversion() {
    use crate::hse::{DisulfideCandidateGeom, DisulfideEvidenceKind, DisulfidePairRankKey};

    let ideal_verified = DisulfideCandidateGeom {
        cb_dist_a: 3.80,
        ca_dist_a: 5.40,
        sg_dist_a: Some(2.033),
        evidence: DisulfideEvidenceKind::SgHeavyAtomVerified,
    };
    let compressed_verified = DisulfideCandidateGeom {
        cb_dist_a: 3.60,
        ca_dist_a: 5.20,
        sg_dist_a: Some(1.72),
        evidence: DisulfideEvidenceKind::SgHeavyAtomVerified,
    };
    let compressed_fallback = DisulfideCandidateGeom {
        cb_dist_a: 3.80,
        ca_dist_a: 5.40,
        sg_dist_a: Some(1.52),
        evidence: DisulfideEvidenceKind::CbConvergentQuantizedSgFallback,
    };
    let closer_fallback = DisulfideCandidateGeom {
        cb_dist_a: 3.80,
        ca_dist_a: 5.40,
        sg_dist_a: Some(2.58),
        evidence: DisulfideEvidenceKind::CbConvergentQuantizedSgFallback,
    };
    let no_sg_ideal_cb = DisulfideCandidateGeom {
        cb_dist_a: 3.80,
        ca_dist_a: 5.40,
        sg_dist_a: None,
        evidence: DisulfideEvidenceKind::CbConvergentNoSg,
    };
    let no_sg_compressed_cb = DisulfideCandidateGeom {
        cb_dist_a: 2.50,
        ca_dist_a: 4.50,
        sg_dist_a: None,
        evidence: DisulfideEvidenceKind::CbConvergentNoSg,
    };

    // Tier 0: ideal 2.033 A beats compressed 1.72 A
    assert!(ideal_verified.rank_key() < compressed_verified.rank_key());
    // Tier 0 strictly beats Tier 1 (even if Tier 1 has shorter raw SG 1.52 A)
    assert!(compressed_verified.rank_key() < compressed_fallback.rank_key());
    assert!(ideal_verified.rank_key() < compressed_fallback.rank_key());
    // Tier 1 strictly beats Tier 2 (even when Tier 2 has ideal CB = 3.80 A, 0 mA deviation!)
    assert!(compressed_fallback.rank_key() < no_sg_ideal_cb.rank_key());
    assert!(closer_fallback.rank_key() < no_sg_ideal_cb.rank_key());
    // Within Tier 1: closer to 2.033 A (|1.52-2.033|=0.513 < |2.58-2.033|=0.547) wins
    assert!(compressed_fallback.rank_key() < closer_fallback.rank_key());
    // Within Tier 2: ideal CB = 3.80 A strictly beats sterically compressed CB = 2.50 A
    assert!(no_sg_ideal_cb.rank_key() < no_sg_compressed_cb.rank_key());
    assert!(
        DisulfidePairRankKey::from_cb_distance(3.80) < DisulfidePairRankKey::from_cb_distance(2.50)
    );
    // Multi-edge bitmask DP lexicographic dominance across 6 edges (k <= 12):
    assert!(
        6 * compressed_verified.rank_key().dp_cost_milli_a()
            < compressed_fallback.rank_key().dp_cost_milli_a()
    );
    assert!(
        6 * closer_fallback.rank_key().dp_cost_milli_a()
            < no_sg_ideal_cb.rank_key().dp_cost_milli_a()
    );
}

fn build_test_cys_with_target_sg(
    anchor: [f32; 3],
    dir: [f32; 3],
    r_sg: f32,
    ref_v: [f32; 3],
) -> (BackboneResidueAtoms, f32) {
    use crate::math::{cross, normalize};
    use crate::nerf::dihedral_angle;

    let u = normalize(dir);
    let t1 = normalize(cross(u, ref_v));
    let t2 = cross(u, t1);
    let sg = [
        anchor[0] + r_sg * u[0],
        anchor[1] + r_sg * u[1],
        anchor[2] + r_sg * u[2],
    ];
    let theta = 107.0_f32.to_radians();
    let d_sg_cb = [
        -theta.cos() * u[0] + theta.sin() * t1[0],
        -theta.cos() * u[1] + theta.sin() * t1[1],
        -theta.cos() * u[2] + theta.sin() * t1[2],
    ];
    let cb = [
        sg[0] + 1.808 * d_sg_cb[0],
        sg[1] + 1.808 * d_sg_cb[1],
        sg[2] + 1.808 * d_sg_cb[2],
    ];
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
    (bb, dihedral_angle(n, ca, cb, sg))
}

#[test]
fn wave1b_interchain_disulfide_prefers_ideal_verified_over_compressed_fallback() {
    use crate::hse::{InterchainDisulfideChainInput, mark_interchain_3d_disulfide_pair};
    use crate::nerf::AnchoredTorsionFrame;
    use pvault_core::types::Residue;

    let build_chi_frame = |atoms: &[BackboneResidueAtoms], chi1_rads: &[f32]| {
        let res = vec![Residue::C; atoms.len()];
        let chis: Vec<[f32; 4]> = chi1_rads
            .iter()
            .map(|&c1| [c1, f32::NAN, f32::NAN, f32::NAN])
            .collect();
        AnchoredTorsionFrame::from_cartesian(&res, atoms, Some(&chis)).expect("frame")
    };

    // Chain A Cys0 at SG_A = [0, 0, 0] with CB offset along +y.
    let (a0, chi_a0) =
        build_test_cys_with_target_sg([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 1.0, [0.0, 0.0, 1.0]);
    let atoms_a = [a0];
    let frame_a = build_chi_frame(&atoms_a, &[chi_a0]);

    // Chain B Cys1 (ideal verified): SG at [+2.033, 0, 0], CB along +z (|chi3| = 90 deg, d_SG = 2.033 A).
    let (b_ideal, chi_ideal) =
        build_test_cys_with_target_sg([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.033, [0.0, 1.0, 0.0]);
    // Chain B Cys0 (compressed fallback): SG at [+1.58, 0, 0], CB along -z (|chi3| = 90 deg, d_SG = 1.58 A).
    let (b_fb, chi_fb) =
        build_test_cys_with_target_sg([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.58, [0.0, -1.0, 0.0]);
    // Put fallback FIRST in Chain B (index 0) and ideal SECOND (index 1) so index order favors fallback!
    let atoms_b = [b_fb, b_ideal];
    let res_b = [Residue::C, Residue::C];
    let frame_b = build_chi_frame(&atoms_b, &[chi_fb, chi_ideal]);

    let mut mask_a = [false; 1];
    let mut mask_b = [false; 2];
    let res_a = [Residue::C];
    let pairs = mark_interchain_3d_disulfide_pair(
        &InterchainDisulfideChainInput {
            atoms: &atoms_a,
            residues: &res_a,
            chi_frame: Some(&frame_a),
            native_residues: None,
            exclude_mask: None,
        },
        &InterchainDisulfideChainInput {
            atoms: &atoms_b,
            residues: &res_b,
            chi_frame: Some(&frame_b),
            native_residues: None,
            exclude_mask: None,
        },
        &mut mask_a,
        &mut mask_b,
    );
    assert_eq!(pairs, 1);
    assert!(mask_a[0]);
    assert!(
        mask_b[1] && !mask_b[0],
        "Ideal 2.033 A SgHeavyAtomVerified partner (idx 1) must beat compressed 1.58 A fallback (idx 0): mask_b={mask_b:?}"
    );
}

#[test]
fn wave_d_canonical_all_atom_sap_gly_x_gly_and_interchain_occlusion() {
    use super::{
        AllAtomChainInput, SapRadiusMode, compute_all_atom_sap_complex,
        gly_x_gly_sidechain_saa_ref_a2,
    };
    use crate::nerf::sub;

    let ref_saa = gly_x_gly_sidechain_saa_ref_a2();
    assert_eq!(ref_saa[Residue::G.as_usize()], 0.0);
    for aa in Residue::ALL.iter().copied().take(20) {
        if aa != Residue::G {
            let area = ref_saa[aa.as_usize()];
            assert!(
                area.is_finite() && (25.0..300.0).contains(&area),
                "Gly-{aa:?}-Gly sidechain reference SAA out of physical range: {area}"
            );
        }
    }
    assert!(
        ref_saa[Residue::W.as_usize()] > ref_saa[Residue::F.as_usize()]
            && ref_saa[Residue::F.as_usize()] > ref_saa[Residue::A.as_usize()]
    );

    let deg = PI / 180.0;
    let ext3 = [(-135.0 * deg, 135.0 * deg, 180.0 * deg); 3];
    let gfg = [Residue::G, Residue::F, Residue::G];
    let grg = [Residue::G, Residue::R, Residue::G];
    let bb_gfg = synthesize_ideal_backbone(&gfg, &ext3);
    let bb_grg = synthesize_ideal_backbone(&grg, &ext3);
    let sap_gfg = compute_all_atom_sap_complex(
        &[AllAtomChainInput {
            atoms: &bb_gfg,
            residues: &gfg,
            chi_frame: None,
            native_residues: None,
            excised_mask: None,
        }],
        &[SapRadiusMode::R5A, SapRadiusMode::R8A, SapRadiusMode::R10A],
    );
    let sap_grg = compute_all_atom_sap_complex(
        &[AllAtomChainInput {
            atoms: &bb_grg,
            residues: &grg,
            chi_frame: None,
            native_residues: None,
            excised_mask: None,
        }],
        &[SapRadiusMode::R8A],
    );
    let phe_r8 = sap_gfg.chain_scores(1, 0)[1];
    let arg_r8 = sap_grg.chain_scores(0, 0)[1];
    assert!((0.35..=0.505).contains(&phe_r8), "got phe_r8={phe_r8}");
    assert!((-0.51..-0.35).contains(&arg_r8), "got arg_r8={arg_r8}");

    let mut bb_occluder = bb_gfg.clone();
    let shift_dir = sub(bb_gfg[1].cb, bb_gfg[1].ca);
    let norm =
        (shift_dir[0] * shift_dir[0] + shift_dir[1] * shift_dir[1] + shift_dir[2] * shift_dir[2])
            .sqrt()
            .max(1e-6);
    let offset = [
        shift_dir[0] / norm * 4.5,
        shift_dir[1] / norm * 4.5,
        shift_dir[2] / norm * 4.5,
    ];
    for at in &mut bb_occluder {
        for pt in [&mut at.n, &mut at.ca, &mut at.c, &mut at.o, &mut at.cb] {
            pt[0] += offset[0];
            pt[1] += offset[1];
            pt[2] += offset[2];
        }
    }
    let ggg = [Residue::G, Residue::G, Residue::G];
    let sap_complex = compute_all_atom_sap_complex(
        &[
            AllAtomChainInput {
                atoms: &bb_gfg,
                residues: &gfg,
                chi_frame: None,
                native_residues: None,
                excised_mask: None,
            },
            AllAtomChainInput {
                atoms: &bb_occluder,
                residues: &ggg,
                chi_frame: None,
                native_residues: None,
                excised_mask: None,
            },
        ],
        &[SapRadiusMode::R8A],
    );
    let phe_occluded = sap_complex.chain_scores(0, 0)[1];
    assert!(
        phe_occluded < phe_r8,
        "Inter-chain Gly partner occlusion must strictly decrease Phe SAP-8A ({phe_occluded} < {phe_r8})"
    );
}

#[test]
fn wave_d_canonical_all_atom_sap_outliers_disabled_mode_and_color_parity() {
    use super::{
        AllAtomChainInput, SapComputeMode, SapRadiusMode, compute_all_atom_sap_complex,
        compute_cys_redox_profile,
    };
    use crate::ribbon::surface_sap_rgba;

    let deg = PI / 180.0;
    let gfg = [Residue::G, Residue::F, Residue::G];
    let bb_gfg = synthesize_ideal_backbone(&gfg, &[(-135.0 * deg, 135.0 * deg, 180.0 * deg); 3]);
    let mut long_atoms = bb_gfg.clone();
    let mut long_res = gfg.to_vec();
    let mut far_atom = bb_gfg[1];
    for pt in [
        &mut far_atom.n,
        &mut far_atom.ca,
        &mut far_atom.c,
        &mut far_atom.o,
        &mut far_atom.cb,
    ] {
        pt[0] += 600.0;
    }
    long_atoms.push(far_atom);
    long_res.push(Residue::L);
    let mut bad_atom = bb_gfg[1];
    bad_atom.ca = [f32::NAN, 1.0e9, f32::INFINITY];
    bad_atom.cb = [f32::NAN, 1.0e9, f32::INFINITY];
    long_atoms.push(bad_atom);
    long_res.push(Residue::I);
    let sap_long = compute_all_atom_sap_complex(
        &[AllAtomChainInput {
            atoms: &long_atoms,
            residues: &long_res,
            chi_frame: None,
            native_residues: None,
            excised_mask: None,
        }],
        &[SapRadiusMode::R8A],
    );
    assert!(sap_long.chain_scores(0, 0).iter().all(|v| v.is_finite()));

    let cys_seq = [Residue::A, Residue::C, Residue::F, Residue::L, Residue::C];
    let cys_atoms = synthesize_ideal_backbone(&cys_seq, &[(-1.0, -0.8, PI); 5]);
    let inp_en = HseSapInput {
        atoms: &cys_atoms,
        residues: Some(&cys_seq),
        sap_mode: SapComputeMode::Enabled,
        ..HseSapInput::new(&cys_atoms)
    };
    let inp_dis = HseSapInput {
        sap_mode: SapComputeMode::Disabled,
        ..inp_en
    };
    let (spots_en, _) = compute_spatial_conservation_hse_sap_with_input(&inp_en);
    let (spots_dis, sum_dis) = compute_spatial_conservation_hse_sap_with_input(&inp_dis);
    let redox_only = compute_cys_redox_profile(&inp_en);
    assert!(spots_dis.iter().all(|s| s.sap_8a == 0.0));
    assert_eq!(sum_dis.max_sap_8a, 0.0);
    for i in 0..cys_seq.len() {
        assert_eq!(spots_en[i].hse_up, spots_dis[i].hse_up);
        assert_eq!(spots_en[i].hse_up, redox_only.hse_up[i]);
        assert_eq!(spots_en[i].cys_redox_state, spots_dis[i].cys_redox_state);
        assert_eq!(spots_en[i].cys_redox_state, redox_only.cys_states[i]);
    }

    assert_eq!(surface_sap_rgba(0.50), surface_sap_rgba(1.50));
    assert_eq!(surface_sap_rgba(-0.50), surface_sap_rgba(-1.50));
    assert_ne!(surface_sap_rgba(0.25), surface_sap_rgba(0.50));
}

fn make_lane_a_tailed_helix_fixture() -> (Vec<Residue>, Vec<BackboneResidueAtoms>, Vec<u8>, Vec<f32>)
{
    let n = 44usize;
    let mut seq = vec![Residue::A; n];
    seq[0] = Residue::M;
    seq[2] = Residue::C;
    seq[14] = Residue::C;
    seq[18] = Residue::Q;
    seq[40] = Residue::C;
    let atoms: Vec<BackboneResidueAtoms> = (0..n)
        .map(|i| {
            let ca = if (10..34).contains(&i) {
                let k = (i - 10) as f32;
                let angle = k * 1.1;
                [angle.cos() * 4.2, angle.sin() * 4.2, k * 0.7]
            } else if i < 10 {
                [-30.0 - (10 - i) as f32 * 3.8, 0.0, 0.0]
            } else {
                [30.0 + (i - 34) as f32 * 3.8, 0.0, 0.0]
            };
            BackboneResidueAtoms {
                n: [ca[0] - 1.1, ca[1] - 0.4, ca[2]],
                ca,
                c: [ca[0] + 1.1, ca[1] + 0.4, ca[2]],
                o: [ca[0] + 1.1, ca[1] + 1.5, ca[2]],
                cb: [ca[0], ca[1] - 1.5, ca[2] + 0.2],
            }
        })
        .collect();
    let mut plddt = vec![92u8; n];
    plddt[0..10].fill(40);
    plddt[4] = 75;
    plddt[5] = 76;
    plddt[34..n].fill(42);
    let mut entropies = vec![3.2f32; n];
    entropies[0] = 0.0;
    entropies[4] = 0.0;
    entropies[18] = 0.05;
    entropies[19] = 0.10;
    entropies[40] = 0.0;
    (seq, atoms, plddt, entropies)
}

#[test]
fn lane_a_low_plddt_tail_masking_sap_floor_invariance_and_cys_truncation() {
    use pvault_core::types::{Canonical, CentroidCol1};

    let (seq, atoms, plddt, entropies) = make_lane_a_tailed_helix_fixture();
    let n = seq.len();
    let cols: Vec<Option<CentroidCol1>> = (0..n)
        .map(|i| CentroidCol1::new(u16::try_from(i + 1).expect("col")))
        .collect();

    let (_, sum70) = super::compute_spatial_conservation_hse_sap_in_with_centroid_cols::<Canonical>(
        &HseSapInput {
            residues: Some(&seq),
            col_entropies: Some(&entropies),
            quality_track: PerResidue3dQuality::PredictedPlddt(&plddt),
            min_predicted_plddt: 70,
            coord_mode: HseCoordinateMode::PolymerRebased { origin_0based: 374 },
            ..HseSapInput::new(&atoms)
        },
        Some(&cols),
    );
    let total_quads = sum70.quadrant_counts.surface_hotspot
        + sum70.quadrant_counts.buried_core
        + sum70.quadrant_counts.surface_mutable
        + sum70.quadrant_counts.buried_variable;
    assert_eq!(total_quads, 24);
    for h in &sum70.top_surface_hotspots {
        assert!((385..=408).contains(&h.residue_num.get()));
        assert!(h.centroid_col_1based.is_some());
        assert!(h.aa.is_some());
    }
    assert_eq!(sum70.exposed_free_cysteines_total_count, 1);
    assert_eq!(sum70.exposed_free_cysteines[0].residue_1based.get(), 389);
    assert!(!sum70.exposed_free_cysteines_truncated);

    let plddt_mid = vec![60u8; n];
    let mut hydro_seq = vec![Residue::L; n];
    hydro_seq[14] = Residue::W;
    let (_, sum_sap50) =
        super::compute_spatial_conservation_hse_sap_in::<Canonical>(&HseSapInput {
            residues: Some(&hydro_seq),
            quality_track: PerResidue3dQuality::PredictedPlddt(&plddt_mid),
            min_predicted_plddt: 50,
            ..HseSapInput::new(&atoms)
        });
    assert_eq!(sum_sap50.folded_surface_residues_count, 0);
    assert_eq!(sum_sap50.max_sap_8a, 0.0);

    let mut trunc = sum70.clone();
    trunc.exposed_free_cysteines_total_count = 3;
    trunc.truncate_exposed_free_cysteines(1);
    assert!(trunc.exposed_free_cysteines_truncated);
    trunc.disulfide_pairs_total_count = 4;
    trunc.truncate_disulfide_pairs(1);
    assert!(trunc.disulfide_pairs_truncated);
    trunc.clear_cysteine_and_surface_details();
    assert!(!trunc.exposed_free_cysteines_truncated);
    assert!(!trunc.disulfide_pairs_truncated);
    assert_eq!(trunc.exposed_free_cysteines_total_count, 0);
    assert_eq!(trunc.disulfide_pairs_total_count, 0);

    let tm_mask = vec![true; n];
    let (_, sum_tm) = super::compute_spatial_conservation_hse_sap_in::<Canonical>(&HseSapInput {
        residues: Some(&seq),
        col_entropies: Some(&entropies),
        quality_track: PerResidue3dQuality::PredictedPlddt(&plddt),
        min_predicted_plddt: 70,
        membrane_tm_atom_mask: Some(&tm_mask),
        ..HseSapInput::new(&atoms)
    });
    let tm_quads = sum_tm.quadrant_counts.surface_hotspot
        + sum_tm.quadrant_counts.buried_core
        + sum_tm.quadrant_counts.surface_mutable
        + sum_tm.quadrant_counts.buried_variable;
    assert_eq!(tm_quads, 24);
}

fn build_deep_superfamily_hotspot_fixture() -> (Vec<Residue>, Vec<BackboneResidueAtoms>, Vec<f32>) {
    let n = 60usize;
    let seq = vec![Residue::A; n];
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); n];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);
    atoms[0] = BackboneResidueAtoms {
        n: [-1.2, 0.0, 0.0],
        ca: [0.0, 0.0, 0.0],
        c: [0.0, 1.2, 0.0],
        o: [0.0, 2.2, 0.0],
        cb: [1.5, 0.0, 0.0],
    };
    let buried_shell: [[f32; 3]; 12] = [
        [3.8, 0.0, 0.0],
        [4.2, 2.5, 0.0],
        [4.2, -2.5, 0.0],
        [4.2, 0.0, 2.5],
        [4.2, 0.0, -2.5],
        [6.5, 2.0, 2.0],
        [6.5, -2.0, 2.0],
        [6.5, 2.0, -2.0],
        [6.5, -2.0, -2.0],
        [7.5, 0.0, 0.0],
        [5.5, 4.0, 0.0],
        [5.5, -4.0, 0.0],
    ];
    for (k, ca) in buried_shell.iter().enumerate() {
        atoms[1 + k] = BackboneResidueAtoms {
            n: [ca[0] - 1.2, ca[1], ca[2]],
            ca: *ca,
            c: [ca[0] + 1.2, ca[1], ca[2]],
            o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
            cb: [ca[0] - 1.5, ca[1], ca[2]],
        };
    }
    let surface_coords: [[f32; 3]; 8] = [
        [0.0, 35.0, 0.0],
        [3.8, 35.0, 0.0],
        [0.0, 38.8, 0.0],
        [3.8, 38.8, 0.0],
        [8.5, 35.0, 0.0],
        [8.5, 38.8, 0.0],
        [-4.8, 35.0, 0.0],
        [-4.8, 38.8, 0.0],
    ];
    for (k, ca) in surface_coords.iter().enumerate() {
        atoms[20 + k] = BackboneResidueAtoms {
            n: [ca[0] - 1.2, ca[1], ca[2]],
            ca: *ca,
            c: [ca[0] + 1.2, ca[1], ca[2]],
            o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
            cb: [ca[0], ca[1], ca[2] + 1.5],
        };
    }
    for (k, slot) in atoms.iter_mut().enumerate().skip(28) {
        #[expect(clippy::cast_precision_loss, reason = "test index k < 60 fits in f32")]
        let x = ((k - 28) as f32) * 4.5;
        let ca = [x, -30.0, 50.0];
        *slot = BackboneResidueAtoms {
            n: [ca[0] - 1.2, ca[1], ca[2]],
            ca,
            c: [ca[0] + 1.2, ca[1], ca[2]],
            o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
            cb: [ca[0], ca[1], ca[2] + 1.5],
        };
    }
    let mut entropies = vec![3.40f32; n];
    entropies[0..5].fill(0.80);
    entropies[20..24].fill(0.90);
    (seq, atoms, entropies)
}

#[test]
fn getis_ord_g_star_deep_superfamily_recovery_and_cross_surface_flank_parity() {
    let (seq, atoms, entropies) = build_deep_superfamily_hotspot_fixture();
    let n = seq.len();

    let (spots, sum) =
        compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), Some(&entropies));
    assert!(spots[0].hse_up > HOTSPOT_HSE_UP_THRESHOLD);
    assert_eq!(spots[0].quadrant, HotspotQuadrant::BuriedCore);
    assert!(sum.quadrant_counts.buried_core >= 1);
    for (idx, spot) in spots.iter().enumerate().take(24).skip(20) {
        assert!(
            spot.contact_entropy_8a > 1.20,
            "Surface pocket residue {idx} must have H_8a > 1.20 bits (got {:.3})",
            spot.contact_entropy_8a
        );
        assert_eq!(spot.quadrant, HotspotQuadrant::SurfaceHotspot);
    }
    assert!(sum.quadrant_counts.surface_hotspot >= 4);
    assert!(
        sum.top_surface_hotspots
            .iter()
            .any(|h| (21..=24).contains(&h.residue_num.get()))
    );

    let mut mapped_mask = vec![true; n];
    mapped_mask[24] = false;
    mapped_mask[25] = false;
    let mut masked_entropies = entropies.clone();
    masked_entropies[24] = f32::NAN;
    masked_entropies[25] = f32::NAN;
    let (spots_m, sum_m) =
        compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), Some(&masked_entropies));
    let wb_m = compute_workbench_spatial_profile(&WorkbenchSpatialProfileInput {
        atoms: &atoms,
        active_residues: &seq,
        shannon_entropies: Some(&entropies),
        mapped_mask: Some(&mapped_mask),
        residue_to_msa_col: None,
        dms_scores: None,
        sap_mode: SapComputeMode::Disabled,
    });
    assert_eq!(wb_m.quadrant_counts, sum_m.quadrant_counts);
    assert_eq!(
        wb_m.quadrant,
        spots_m
            .iter()
            .map(|r| r.quadrant.as_u8())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        wb_m.top_surface_hotspots
            .iter()
            .map(|h| h.res_idx0 + 1)
            .collect::<Vec<_>>(),
        sum_m
            .top_surface_hotspots
            .iter()
            .map(|h| h.residue_num.get())
            .collect::<Vec<_>>()
    );
}

#[test]
fn getis_ord_g_star_textbook_oracle_affine_invariance_and_monomorphic_degeneracy() {
    use super::exposure::{
        accumulate_hse_and_coord_8a_mapped_for_mask, build_hse_frames, compute_getis_ord_g_star_3d,
        init_entropy_mapping_with_mask,
    };

    let (seq, atoms, entropies) = build_deep_superfamily_hotspot_fixture();
    let n = seq.len();
    let (spots, sum) =
        compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), Some(&entropies));

    let mut frames_oracle = build_hse_frames(&atoms);
    let mut map_oracle = init_entropy_mapping_with_mask(n, Some(&entropies), None);
    let _ = accumulate_hse_and_coord_8a_mapped_for_mask(&mut frames_oracle, &mut map_oracle, None);
    let x_info: Vec<f64> = entropies
        .iter()
        .map(|&h| 4.321_928_f64 - f64::from(h))
        .collect();
    #[expect(clippy::cast_precision_loss, reason = "n == 60 is exact in f64")]
    let n_f64 = n as f64;
    let mean_x = x_info.iter().sum::<f64>() / n_f64;
    let s_x = (x_info.iter().map(|&x| (x - mean_x).powi(2)).sum::<f64>() / n_f64).sqrt();
    for i in 0..n {
        let mut sum_wx = 0.0f64;
        let mut sum_w = 0.0f64;
        let mut sum_w2 = 0.0f64;
        for j in 0..n {
            let w = if i == j {
                1.0f64
            } else {
                let d_sq = crate::nerf::dist_sq(atoms[i].ca, atoms[j].ca);
                if d_sq <= 64.0 && d_sq > 1e-8 {
                    f64::from((-d_sq / 36.0).exp())
                } else {
                    0.0
                }
            };
            sum_wx += w * x_info[j];
            sum_w += w;
            sum_w2 += w * w;
        }
        let expected_g = (sum_wx - mean_x * sum_w)
            / (s_x * ((n_f64 * sum_w2 - sum_w * sum_w) / (n_f64 - 1.0)).sqrt());
        let actual_g = f64::from(compute_getis_ord_g_star_3d(&map_oracle, i));
        assert!(
            (actual_g - expected_g).abs() < 1e-5,
            "Textbook Ord & Getis G_i* mismatch at i={i}: actual={actual_g:.6} expected={expected_g:.6}"
        );
    }

    let affine_entropies: Vec<f32> = entropies.iter().map(|&h| 0.65 * h + 1.40).collect();
    let (spots_aff, sum_aff) =
        compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), Some(&affine_entropies));
    assert_eq!(sum_aff.quadrant_counts, sum.quadrant_counts);
    assert_eq!(
        spots_aff.iter().map(|r| r.quadrant).collect::<Vec<_>>(),
        spots.iter().map(|r| r.quadrant).collect::<Vec<_>>()
    );
    assert_eq!(
        sum_aff
            .top_surface_hotspots
            .iter()
            .map(|h| h.residue_num)
            .collect::<Vec<_>>(),
        sum.top_surface_hotspots
            .iter()
            .map(|h| h.residue_num)
            .collect::<Vec<_>>()
    );

    let seq128 = vec![Residue::A; 128];
    let angles128 = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 128];
    let atoms128 = synthesize_ideal_backbone(&seq128, &angles128);
    for flat_h in [0.0_f32, 2.30_f32] {
        let flat = vec![flat_h; 128];
        let (_, flat_sum) =
            compute_spatial_conservation_hse_and_sap(&atoms128, Some(&seq128), Some(&flat));
        assert_eq!(flat_sum.morans_i_8a, None);
        assert_eq!(flat_sum.quadrant_counts.surface_hotspot, 0);
        assert_eq!(flat_sum.quadrant_counts.buried_core, 0);
        assert!(flat_sum.top_surface_hotspots.is_empty());
    }
    let (_, small2_sum) = compute_spatial_conservation_hse_and_sap(
        &atoms128[..2],
        Some(&seq128[..2]),
        Some(&[0.0, 3.8]),
    );
    assert_eq!(small2_sum.morans_i_8a, None);
    assert_eq!(small2_sum.quadrant_counts.surface_hotspot, 0);
    assert_eq!(small2_sum.quadrant_counts.buried_core, 0);
    assert!(small2_sum.top_surface_hotspots.is_empty());
}
