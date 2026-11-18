use super::super::*;
use super::{make_helix_ca_trace, make_sheet_ca_trace};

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
