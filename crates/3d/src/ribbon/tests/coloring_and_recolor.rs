use super::super::*;
use super::{build_test_stats_10, make_helix_ca_trace};
use crate::nerf::AnchoredTorsionFrame;
use crate::surface::SURFACE_SHELL_ALPHA;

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
