use super::*;
use crate::nerf::AnchoredTorsionFrame;
use crate::surface::SURFACE_SHELL_ALPHA;
use pvault_core::types::CentroidCol0;
use pvault_core::wire::WireColumnStat;

fn make_helix_ca_trace(n: usize) -> Vec<[f32; 3]> {
    (0..n)
        .map(|i| {
            let theta = (i as f32) * 1.745_329_3;
            [2.3 * theta.cos(), 2.3 * theta.sin(), (i as f32) * 1.5]
        })
        .collect()
}

fn make_sheet_ca_trace(n: usize) -> Vec<[f32; 3]> {
    (0..n)
        .map(|i| {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            [(i as f32) * 3.3, 0.7 * sign, 0.0]
        })
        .collect()
}

#[test]
fn synthesize_backbone_preserves_engh_huber_bond_lengths_and_angle() {
    let seq = [
        Residue::M,
        Residue::K,
        Residue::G,
        Residue::W,
        Residue::P,
        Residue::E,
        Residue::R,
        Residue::V,
    ];
    let ca = [
        [0.0, 0.0, 0.0],
        [3.8, 0.0, 0.0],
        [3.8, 3.8, 0.0],
        [3.8, 3.8, 3.8],
        [7.59, 3.81, 3.8],
        [11.38, 3.82, 3.8],
        [13.0, 7.1, 2.9],
        [16.5, 6.2, 1.8],
    ];
    let atoms = synthesize_backbone_from_ca_trace(&seq, &ca);
    assert_eq!(atoms.len(), seq.len());

    for (i, a) in atoms.iter().enumerate() {
        let v_n = sub(a.n, a.ca);
        let v_c = sub(a.c, a.ca);
        let v_o = sub(a.o, a.c);
        let d_n = dot(v_n, v_n).sqrt();
        let d_c = dot(v_c, v_c).sqrt();
        let d_o = dot(v_o, v_o).sqrt();
        assert!((d_n - 1.458).abs() < 1e-4);
        assert!((d_c - 1.525).abs() < 1e-4);
        assert!((d_o - 1.231).abs() < 1e-4);
        let cos_ncac = dot(v_n, v_c) / (d_n * d_c);
        let angle_deg = cos_ncac.clamp(-1.0, 1.0).acos().to_degrees();
        assert!((angle_deg - 111.2).abs() < 1e-2);

        let v_cb = sub(a.cb, a.ca);
        let d_cb = dot(v_cb, v_cb).sqrt();
        if seq[i] == Residue::G {
            assert!(d_cb < 1e-6);
        } else if seq[i] == Residue::P {
            assert!((d_cb - 1.530).abs() < 1e-4);
        } else {
            assert!((d_cb - 1.521).abs() < 1e-4);
        }
    }
}

#[test]
fn mode5_structural_state_3di_uses_3d_geometry_not_1d_residue_index() {
    let n = 16usize;
    let seq = vec![Residue::A; n];
    let ss_helix = vec![SecondaryStructure::Helix; n];
    let ss_sheet = vec![SecondaryStructure::Sheet; n];
    let helix_atoms = synthesize_backbone_from_ca_trace(&seq, &make_helix_ca_trace(n));
    let sheet_atoms = synthesize_backbone_from_ca_trace(&seq, &make_sheet_ca_trace(n));

    let helix_mesh = build_ribbon_mesh(
        &RibbonMeshSpec::new(&seq, &helix_atoms, &ss_helix)
            .with_color_mode(RibbonColorMode::StructuralState3Di),
    );
    let sheet_mesh = build_ribbon_mesh(
        &RibbonMeshSpec::new(&seq, &sheet_atoms, &ss_sheet)
            .with_color_mode(RibbonColorMode::StructuralState3Di),
    );

    let helix_colors: Vec<[f32; 4]> = (2..n - 2)
        .map(|r| {
            helix_mesh
                .vertices
                .iter()
                .find(|v| usize::from(v.model_atom_idx) == r)
                .map_or([0.0; 4], |v| v.color_rgba)
        })
        .collect();
    let sheet_colors: Vec<[f32; 4]> = (2..n - 2)
        .map(|r| {
            sheet_mesh
                .vertices
                .iter()
                .find(|v| usize::from(v.model_atom_idx) == r)
                .map_or([0.0; 4], |v| v.color_rgba)
        })
        .collect();

    assert_ne!(helix_colors, sheet_colors);
}

fn build_test_stats_10(seq: &[Residue; 10]) -> Vec<WireColumnStat> {
    (0..seq.len())
        .map(|i| {
            let h = if i < 5 { 0.20 } else { 2.15 };
            WireColumnStat {
                col_idx: CentroidCol0::try_from_usize(i).unwrap_or(CentroidCol0::ZERO),
                dominant_residue: seq[i],
                occupancy: 0.95,
                shannon_entropy_bits: h,
                info_content_bits: 4.321_928 - h,
                top_residues: [pvault_core::types::LogoResidueCount {
                    residue: seq[i],
                    count: 10,
                }; 4],
            }
        })
        .collect()
}

#[test]
fn all_four_representations_match_in_place_recolor_across_all_15_modes() {
    let n = 10usize;
    let seq = [
        Residue::M,
        Residue::R,
        Residue::D,
        Residue::W,
        Residue::C,
        Residue::P,
        Residue::G,
        Residue::Y,
        Residue::K,
        Residue::E,
    ];
    let ss = vec![SecondaryStructure::Helix; n];
    let atoms = synthesize_backbone_from_ca_trace(&seq, &make_helix_ca_trace(n));
    let frame = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None).expect("valid frame");
    let stats = build_test_stats_10(&seq);
    let plddt: Vec<f32> = (0..n).map(|i| 48.0 + (i as f32) * 5.0).collect();
    let lddt: Vec<f32> = (0..n).map(|i| 0.42 + (i as f32) * 0.05).collect();
    let dms: Vec<f32> = (0..n).map(|i| -3.6 + (i as f32) * 0.35).collect();
    let focus = [
        ModelAtomIdx0::new(1).expect("valid"),
        ModelAtomIdx0::new(7).expect("valid"),
    ];
    let violated = [ModelAtomIdx0::new(3).expect("valid")];
    let mut target_ascii: Vec<u8> = seq.iter().map(|r| r.to_ascii_upper()).collect();
    target_ascii[6] = b'-';
    target_ascii[8] = b'F';

    for rep in [
        StructureRepMode::Cartoon,
        StructureRepMode::Stick,
        StructureRepMode::Sphere,
        StructureRepMode::Surface,
    ] {
        let mut base_mesh = build_scene_representation_mesh(
            &SceneMeshSpec::new(&seq, &atoms, &ss)
                .with_rep_mode(rep)
                .with_chi_frame(&frame)
                .with_col_stats(&stats)
                .with_dms_scores(&dms)
                .with_plddt_per_res(&plddt)
                .with_lddt_per_res(&lddt)
                .with_focus_atoms(&focus)
                .with_violated_atoms(&violated)
                .with_target_aligned_ascii(&target_ascii),
        );
        assert!(!base_mesh.vertices.is_empty());
        assert!(!base_mesh.indices.is_empty());
        if rep == StructureRepMode::Surface {
            assert!(base_mesh.opaque_index_count > 0);
            assert!((base_mesh.opaque_index_count as usize) < base_mesh.indices.len());
            assert!(
                base_mesh
                    .vertices
                    .iter()
                    .any(|v| (v.flags & VERTEX_FLAG_SURFACE) != 0
                        && (v.color_rgba[3] - SURFACE_SHELL_ALPHA).abs() < 1e-6)
            );
        } else {
            assert_eq!(
                base_mesh.opaque_index_count as usize,
                base_mesh.indices.len()
            );
        }

        for raw_mode in 0..=14u8 {
            let mode = RibbonColorMode::from_u8_lossy(raw_mode);
            for pooling_3d in [false, true] {
                let spec = SceneMeshSpec::new(&seq, &atoms, &ss)
                    .with_rep_mode(rep)
                    .with_color_mode(mode)
                    .with_spatial_pooling_3d(pooling_3d)
                    .with_chi_frame(&frame)
                    .with_col_stats(&stats)
                    .with_dms_scores(&dms)
                    .with_plddt_per_res(&plddt)
                    .with_lddt_per_res(&lddt)
                    .with_focus_atoms(&focus)
                    .with_violated_atoms(&violated)
                    .with_target_aligned_ascii(&target_ascii);
                let direct = build_scene_representation_mesh(&spec);
                recolor_ribbon_mesh_in_place(&mut base_mesh, &spec);
                assert_eq!(
                    direct.vertices, base_mesh.vertices,
                    "Mismatch between direct build and in-place recolor for {rep:?} {mode:?} pooling={pooling_3d}"
                );
            }
        }
    }
}

#[test]
fn sidechain_heteroatom_preserves_property_scale_and_accents_structural_modes() {
    let base = [0.10_f32, 0.80, 0.40, 1.0];
    // Property mode (ConservationEntropy = 0): sidechain heteroatom must preserve base_rgba bit-for-bit
    assert_eq!(
        apply_heteroatom_cpk_accent(
            base,
            VertexHeteroatomTag::SidechainN,
            RibbonColorMode::ConservationEntropy,
            StructureRepMode::Stick,
        ),
        base
    );
    // Property mode: main-chain N receives subtle 0.12 orientation cue
    let main_n_prop = apply_heteroatom_cpk_accent(
        base,
        VertexHeteroatomTag::MainChainN,
        RibbonColorMode::ConservationEntropy,
        StructureRepMode::Stick,
    );
    assert_ne!(main_n_prop, base);
    assert!((main_n_prop[2] - (base[2] * 0.88 + 0.965 * 0.12)).abs() < 1e-5);

    // Structural mode (SecondaryStructure = 1): sidechain N receives strong CPK blue (0.88 stick, 0.85 sphere)
    let sc_n_stick = apply_heteroatom_cpk_accent(
        base,
        VertexHeteroatomTag::SidechainN,
        RibbonColorMode::SecondaryStructure,
        StructureRepMode::Stick,
    );
    let sc_n_sphere = apply_heteroatom_cpk_accent(
        base,
        VertexHeteroatomTag::SidechainN,
        RibbonColorMode::SecondaryStructure,
        StructureRepMode::Sphere,
    );
    assert!(sc_n_stick[2] > 0.85);
    assert!(sc_n_sphere[2] > 0.82 && sc_n_sphere[2] < sc_n_stick[2]);
}

#[test]
fn unmapped_flanking_residues_preserve_native_sidechains_and_neutral_target_match() {
    // 6-residue chain: flanking W (0) and K (5) are unmapped; central M G P E (1..5) are mapped
    let seq = [
        Residue::W,
        Residue::M,
        Residue::G,
        Residue::P,
        Residue::E,
        Residue::K,
    ];
    let ca = make_helix_ca_trace(seq.len());
    let atoms = synthesize_backbone_from_ca_trace(&seq, &ca);
    let ss = classify_ca_secondary_structure(&atoms);
    let mapped_mask = [false, true, true, true, true, false];
    // Even if target_aligned_ascii carries 'A' on unmapped indices 0 and 5, mapped_col_mask
    // must preserve native W/K heavy sidechains and neutral TargetSequenceMatch color.
    let target_ascii = *b"AMGPDA";

    let spec_sphere_native = RibbonMeshSpec::new(&seq, &atoms, &ss)
        .with_rep_mode(StructureRepMode::Sphere)
        .with_color_mode(RibbonColorMode::TargetSequenceMatch)
        .with_mapped_col_mask(&mapped_mask);
    let mesh_native = build_scene_representation_mesh(&spec_sphere_native);

    let spec_sphere_target = RibbonMeshSpec::new(&seq, &atoms, &ss)
        .with_rep_mode(StructureRepMode::Sphere)
        .with_color_mode(RibbonColorMode::TargetSequenceMatch)
        .with_mapped_col_mask(&mapped_mask)
        .with_target_aligned_ascii(&target_ascii);
    let mesh_target = build_scene_representation_mesh(&spec_sphere_target);

    let col0_verts_native: Vec<&RibbonVertex> = mesh_native
        .vertices
        .iter()
        .filter(|v| v.model_atom_idx == 0)
        .collect();
    let col0_verts_target: Vec<&RibbonVertex> = mesh_target
        .vertices
        .iter()
        .filter(|v| v.model_atom_idx == 0)
        .collect();
    // Native W has 14 heavy atoms (many more sphere vertices than Alanine's 5 heavy atoms)
    assert_eq!(col0_verts_target.len(), col0_verts_native.len());
    for v in &col0_verts_target {
        assert_eq!(
            v.flags & VERTEX_FLAG_TARGET_SUB,
            0,
            "Unmapped flanking residue must not receive VERTEX_FLAG_TARGET_SUB"
        );
        // Mode 3 (TargetSequenceMatch) on unmapped column renders UNANNOTATED_QUALITY_RGBA on carbon atoms
        if VertexHeteroatomTag::from_flags_byte(v.flags) == VertexHeteroatomTag::NoneOrCarbon {
            assert_eq!(v.color_rgba, UNANNOTATED_QUALITY_RGBA);
        }
    }
    // Mapped substitution at residue 4 (E -> D) receives VERTEX_FLAG_TARGET_SUB
    assert!(
        mesh_target
            .vertices
            .iter()
            .filter(|v| v.model_atom_idx == 4)
            .all(|v| (v.flags & VERTEX_FLAG_TARGET_SUB) != 0)
    );
}

#[test]
fn cartoon_ribbon_splits_across_chain_breaks_and_skips_isolated_singletons() {
    let n = 14usize;
    let seq = vec![Residue::A; n];
    let ss = vec![SecondaryStructure::Helix; n];
    let mut ca = make_helix_ca_trace(n);
    // Introduce an 18.0 A missing-density crystal break between residue 5 and residue 6.
    for pt in &mut ca[6..] {
        pt[0] += 18.0;
    }
    let atoms = synthesize_backbone_from_ca_trace(&seq, &ca);
    assert!(dist(atoms[5].ca, atoms[6].ca) > 15.0);

    let mesh = build_ribbon_mesh(&RibbonMeshSpec::new(&seq, &atoms, &ss));
    assert!(!mesh.vertices.is_empty());
    assert!(!mesh.indices.is_empty());
    // Both sub-segments (0..=5 and 6..14) must emit ribbon vertices.
    assert!(mesh.vertices.iter().any(|v| v.model_atom_idx == 5));
    assert!(mesh.vertices.iter().any(|v| v.model_atom_idx == 6));

    // Zero triangles may bridge segment A (model_atom_idx <= 5) and segment B (model_atom_idx >= 6).
    for &tri in mesh.indices.as_chunks::<3>().0 {
        let a = mesh.vertices[tri[0] as usize].model_atom_idx;
        let b = mesh.vertices[tri[1] as usize].model_atom_idx;
        let c = mesh.vertices[tri[2] as usize].model_atom_idx;
        let in_first = usize::from(a <= 5) + usize::from(b <= 5) + usize::from(c <= 5);
        assert!(
            in_first == 0 || in_first == 3,
            "Triangle ({a}, {b}, {c}) bridged across 18 A chain break at 5 -> 6"
        );
    }
    // Zero Cartoon Ca-Ca BondImpostorInstances may span > 5.0 A across (5, 6).
    for bond in &mesh.bond_impostors {
        let d = dist(bond.start, bond.end);
        assert!(
            d <= 5.0,
            "Cartoon BondImpostorInstance bridged across chain break with length {d:.2} A"
        );
    }

    // Isolated 1-residue fragment at index 6 flanked by two 20 A breaks:
    let mut ca_singleton = make_helix_ca_trace(n);
    ca_singleton[6][0] += 20.0;
    for pt in &mut ca_singleton[7..] {
        pt[0] += 40.0;
    }
    let atoms_singleton = synthesize_backbone_from_ca_trace(&seq, &ca_singleton);
    let cartoon_singleton = build_ribbon_mesh(&RibbonMeshSpec::new(&seq, &atoms_singleton, &ss));
    for v in &cartoon_singleton.vertices {
        assert!(
            v.position.iter().all(|x| x.is_finite()) && v.normal.iter().all(|x| x.is_finite()),
            "Singleton fragment must never emit NaN positions or normals"
        );
        assert_ne!(
            v.model_atom_idx, 6,
            "Isolated 1-residue fragment must not emit degenerate spline rings without focus sticks"
        );
    }
    // Stick representation still renders heavy atoms for the isolated singleton residue 6.
    let stick_singleton = build_ribbon_mesh(
        &RibbonMeshSpec::new(&seq, &atoms_singleton, &ss).with_rep_mode(StructureRepMode::Stick),
    );
    assert!(
        stick_singleton
            .vertices
            .iter()
            .any(|v| v.model_atom_idx == 6)
    );
}

#[test]
fn short_target_aligned_ascii_treats_trailing_residues_as_unmapped_gaps() {
    let seq = [
        Residue::M,
        Residue::K,
        Residue::A,
        Residue::V,
        Residue::W,
        Residue::R,
    ];
    let atoms = synthesize_backbone_from_ca_trace(&seq, &make_helix_ca_trace(seq.len()));
    let ss = classify_ca_secondary_structure(&atoms);
    // Short target (length 3 < 6): index 0 matches M, index 1 substitutes K->E, index 2 is '-',
    // and trailing indices 3..6 must render as TargetColumnClass::Gap (not fallback to native).
    let short_target = b"ME-";
    let spec = RibbonMeshSpec::new(&seq, &atoms, &ss)
        .with_rep_mode(StructureRepMode::Sphere)
        .with_color_mode(RibbonColorMode::TargetSequenceMatch)
        .with_target_aligned_ascii(short_target);
    let mesh = build_scene_representation_mesh(&spec);

    // Index 1 (substitution K -> E) must carry VERTEX_FLAG_TARGET_SUB
    assert!(
        mesh.vertices
            .iter()
            .filter(|v| v.model_atom_idx == 1)
            .all(|v| (v.flags & VERTEX_FLAG_TARGET_SUB) != 0)
    );
    // Trailing index 4 (native W, outside short_target) must NOT carry VERTEX_FLAG_TARGET_SUB
    // and must render identical slate-grey TargetColumnClass::Gap RGBA ([0.34, 0.40, 0.50, 1.0])
    // to explicit gap index 2 ('-'), rather than Identity teal or unannotated fallback.
    let explicit_gap_rgba = mesh
        .vertices
        .iter()
        .find(|v| {
            v.model_atom_idx == 2
                && VertexHeteroatomTag::from_flags_byte(v.flags)
                    == VertexHeteroatomTag::NoneOrCarbon
        })
        .expect("explicit gap carbon vertex")
        .color_rgba;
    assert_eq!(explicit_gap_rgba, [0.34, 0.40, 0.50, 1.0]);
    for v in mesh.vertices.iter().filter(|v| v.model_atom_idx == 4) {
        assert_eq!(v.flags & VERTEX_FLAG_TARGET_SUB, 0);
        if VertexHeteroatomTag::from_flags_byte(v.flags) == VertexHeteroatomTag::NoneOrCarbon {
            assert_eq!(v.color_rgba, explicit_gap_rgba);
        }
    }
}
