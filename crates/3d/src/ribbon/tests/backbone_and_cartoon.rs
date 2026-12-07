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

fn make_authentic_nerf_helix(n: usize) -> Vec<BackboneResidueAtoms> {
    use crate::nerf::{
        BOND_ANGLE_C_N_CA, BOND_ANGLE_CA_C_N, BOND_ANGLE_CA_C_O, BOND_ANGLE_N_C_CA_CB,
        BOND_ANGLE_N_CA_C, BOND_LEN_C_N, BOND_LEN_C_O, BOND_LEN_CA_C, BOND_LEN_CA_CB,
        BOND_LEN_N_CA, DIHEDRAL_N_C_CA_CB, NerfBondGeometry, nerf_place_atom_with_sincos,
    };
    let phi = (-57.0_f32).to_radians();
    let psi = (-47.0_f32).to_radians();
    let omega = core::f32::consts::PI;
    let (phi_s, phi_c) = phi.sin_cos();
    let (psi_s, psi_c) = psi.sin_cos();
    let (omg_s, omg_c) = omega.sin_cos();
    let (o_s, o_c) = (psi + core::f32::consts::PI).sin_cos();
    let (cb_s, cb_c) = DIHEDRAL_N_C_CA_CB.sin_cos();

    let g_cn = NerfBondGeometry::from_bond(BOND_LEN_C_N, BOND_ANGLE_CA_C_N);
    let g_nca = NerfBondGeometry::from_bond(BOND_LEN_N_CA, BOND_ANGLE_C_N_CA);
    let g_cac = NerfBondGeometry::from_bond(BOND_LEN_CA_C, BOND_ANGLE_N_CA_C);
    let g_co = NerfBondGeometry::from_bond(BOND_LEN_C_O, BOND_ANGLE_CA_C_O);
    let g_cb = NerfBondGeometry::from_bond(BOND_LEN_CA_CB, BOND_ANGLE_N_C_CA_CB);

    let n0 = [0.0_f32, 0.0, 0.0];
    let ca0 = [BOND_LEN_N_CA, 0.0, 0.0];
    let ang = core::f32::consts::PI - BOND_ANGLE_N_CA_C;
    let c0 = [
        BOND_LEN_N_CA + BOND_LEN_CA_C * ang.cos(),
        BOND_LEN_CA_C * ang.sin(),
        0.0,
    ];
    let o0 = nerf_place_atom_with_sincos(n0, ca0, c0, g_co, o_s, o_c);
    let cb0 = nerf_place_atom_with_sincos(n0, c0, ca0, g_cb, cb_s, cb_c);
    let mut atoms = Vec::with_capacity(n);
    atoms.push(BackboneResidueAtoms {
        n: n0,
        ca: ca0,
        c: c0,
        o: o0,
        cb: cb0,
    });
    for _ in 1..n {
        let prev = atoms[atoms.len() - 1];
        let ni = nerf_place_atom_with_sincos(prev.n, prev.ca, prev.c, g_cn, psi_s, psi_c);
        let cai = nerf_place_atom_with_sincos(prev.ca, prev.c, ni, g_nca, omg_s, omg_c);
        let ci = nerf_place_atom_with_sincos(prev.c, ni, cai, g_cac, phi_s, phi_c);
        let oi = nerf_place_atom_with_sincos(ni, cai, ci, g_co, o_s, o_c);
        let cbi = nerf_place_atom_with_sincos(ni, ci, cai, g_cb, cb_s, cb_c);
        atoms.push(BackboneResidueAtoms {
            n: ni,
            ca: cai,
            c: ci,
            o: oi,
            cb: cbi,
        });
    }
    atoms
}

fn assert_all_triangles_finite_and_outward(mesh: &RibbonMesh, label: &str) {
    assert!(!mesh.vertices.is_empty(), "{label}: mesh has no vertices");
    assert!(!mesh.indices.is_empty(), "{label}: mesh has no indices");
    for (idx, v) in mesh.vertices.iter().enumerate() {
        assert!(
            v.position.iter().all(|x| x.is_finite()),
            "{label}: non-finite vertex position at {idx}"
        );
        let n_len = dot(v.normal, v.normal).sqrt();
        assert!(
            n_len.is_finite() && (n_len - 1.0).abs() < 1e-3,
            "{label}: non-unit normal len={n_len} at vertex {idx}"
        );
    }
    let mut inverted = 0usize;
    let mut total = 0usize;
    for &tri in mesh.indices.as_chunks::<3>().0 {
        let v0 = mesh.vertices[tri[0] as usize];
        let v1 = mesh.vertices[tri[1] as usize];
        let v2 = mesh.vertices[tri[2] as usize];
        let e1 = sub(v1.position, v0.position);
        let e2 = sub(v2.position, v0.position);
        let geo = crate::nerf::cross(e1, e2);
        let area2 = dot(geo, geo).sqrt();
        if area2 < 1e-7 {
            continue;
        }
        total += 1;
        let avg_vn = [
            v0.normal[0] + v1.normal[0] + v2.normal[0],
            v0.normal[1] + v1.normal[1] + v2.normal[1],
            v0.normal[2] + v1.normal[2] + v2.normal[2],
        ];
        if dot(geo, avg_vn) <= 0.0 {
            inverted += 1;
        }
    }
    assert!(total > 0, "{label}: zero non-degenerate triangles");
    assert_eq!(
        inverted, 0,
        "{label}: {inverted}/{total} triangles have inverted winding vs vertex normals"
    );
}

fn ring_width_and_top_normal(mesh: &RibbonMesh, ring_idx: usize) -> (f32, [f32; 3], [f32; 3]) {
    let base = ring_idx * super::super::primitives::PROFILE_VERTS_PER_RING;
    let v_top_r = mesh.vertices[base];
    let v_left_upper = mesh.vertices[base + 3];
    let v_right_lower = mesh.vertices[base + 9];
    let v_right_upper = mesh.vertices[base + 10];
    let width = dist(v_left_upper.position, v_right_upper.position);
    let center = [
        f32::midpoint(v_left_upper.position[0], v_right_lower.position[0]),
        f32::midpoint(v_left_upper.position[1], v_right_lower.position[1]),
        f32::midpoint(v_left_upper.position[2], v_right_lower.position[2]),
    ];
    (width, v_top_r.normal, center)
}

fn ring_frame_tangent_and_normal(mesh: &RibbonMesh, ring_idx: usize) -> ([f32; 3], [f32; 3]) {
    let base = ring_idx * super::super::primitives::PROFILE_VERTS_PER_RING;
    let v_top_r = mesh.vertices[base];
    let v_top_l = mesh.vertices[base + 1];
    let v_left_upper = mesh.vertices[base + 3];
    let v_right_upper = mesh.vertices[base + 10];
    let binorm = normalize(sub(v_right_upper.position, v_left_upper.position));
    // Sum of top-right and top-left normals cancels +/- binormal weight across all flatness in [0, 1].
    let normal = normalize([
        v_top_r.normal[0] + v_top_l.normal[0],
        v_top_r.normal[1] + v_top_l.normal[1],
        v_top_r.normal[2] + v_top_l.normal[2],
    ]);
    // T x N = B => N x B = T
    let tangent = normalize(crate::nerf::cross(normal, binorm));
    (tangent, normal)
}

fn parallel_transport_twist_deg(t0: [f32; 3], n0: [f32; 3], t1: [f32; 3], n1: [f32; 3]) -> f32 {
    let c = dot(t0, t1);
    let n0_trans = if 1.0 + c > 1e-6 {
        let k = dot(n0, t1) / (1.0 + c);
        normalize([
            n0[0] - k * (t0[0] + t1[0]),
            n0[1] - k * (t0[1] + t1[1]),
            n0[2] - k * (t0[2] + t1[2]),
        ])
    } else {
        [-n0[0], -n0[1], -n0[2]]
    };
    dot(n0_trans, n1).clamp(-1.0, 1.0).acos().to_degrees()
}

#[test]
fn nerf_alpha_helix_22aa_zero_inverted_triangles_outward_radial_and_flat_broad_faces() {
    let n = 22usize;
    let seq = vec![Residue::A; n];
    let ss = vec![SecondaryStructure::Helix; n];
    let atoms = make_authentic_nerf_helix(n);
    let mesh = build_ribbon_mesh(&RibbonMeshSpec::new(&seq, &atoms, &ss));
    assert_all_triangles_finite_and_outward(&mesh, "22aa NeRF helix");

    let subdivs = super::super::primitives::CARTOON_SUBDIVS;
    let ring_count = (n - 1) * subdivs + 1;
    // Exact termini arrival: ring 0 and final ring centers match CA[0] and CA[n-1].
    let (_, _, c0) = ring_width_and_top_normal(&mesh, 0);
    let (_, _, c_end) = ring_width_and_top_normal(&mesh, ring_count - 1);
    assert!(
        dist(c0, atoms[0].ca) < 1e-3,
        "N-term ring center deviated from CA[0]: {}",
        dist(c0, atoms[0].ca)
    );
    assert!(
        dist(c_end, atoms[n - 1].ca) < 1e-3,
        "C-term ring center deviated from CA[n-1]: {}",
        dist(c_end, atoms[n - 1].ca)
    );

    // Consecutive ring top-normal rotation stays bounded (< 25 deg/substep) with flat top normals.
    let axis = normalize(sub(atoms[n - 2].ca, atoms[1].ca));

    let mut prev_top_n: Option<[f32; 3]> = None;
    for ring in 0..ring_count {
        let base = ring * super::super::primitives::PROFILE_VERTS_PER_RING;
        let top_r = mesh.vertices[base].normal;
        let top_l = mesh.vertices[base + 1].normal;
        let bot_l = mesh.vertices[base + 6].normal;
        let bot_r = mesh.vertices[base + 7].normal;
        // Decoupled flat broad face normals: top_r == top_l and bot == -top.
        assert!(
            dot(top_r, top_l) > 0.999,
            "Top broad face not flat at ring {ring}"
        );
        assert!(
            dot(bot_l, bot_r) > 0.999,
            "Bottom broad face not flat at ring {ring}"
        );
        assert!(
            dot(top_r, bot_l) < -0.999,
            "Bottom normal not antiparallel to top at ring {ring}"
        );

        if let Some(prev) = prev_top_n {
            let deg = dot(prev, top_r).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(
                deg < 25.0,
                "Excessive ring normal jump {deg:.2} deg at ring {ring}"
            );
        }
        prev_top_n = Some(top_r);

        // Interior helix rings point radially outward from the local helix axis (4-res turn center).
        if ring >= subdivs * 2 && ring <= ring_count - subdivs * 2 {
            let (_, _, center) = ring_width_and_top_normal(&mesh, ring);
            let r_approx = (ring / subdivs).clamp(2, n - 3);
            let mut local_axis_pt = [0.0_f32; 3];
            for atom in &atoms[(r_approx - 1)..=(r_approx + 2)] {
                local_axis_pt[0] += atom.ca[0] * 0.25;
                local_axis_pt[1] += atom.ca[1] * 0.25;
                local_axis_pt[2] += atom.ca[2] * 0.25;
            }
            let rel = sub(center, local_axis_pt);
            let proj = dot(rel, axis);
            let radial = normalize([
                rel[0] - proj * axis[0],
                rel[1] - proj * axis[1],
                rel[2] - proj * axis[2],
            ]);
            let d_rad = dot(top_r, radial);
            assert!(
                d_rad > 0.85,
                "Interior helix normal not radially outward (dot={d_rad:.3}) at ring {ring}"
            );
        }
    }
}

#[test]
fn ca_only_helix_22aa_matches_outward_radial_orientation_with_zero_inversions() {
    let n = 22usize;
    let seq = vec![Residue::A; n];
    let ss = vec![SecondaryStructure::Helix; n];
    let atoms = synthesize_backbone_from_ca_trace(&seq, &make_helix_ca_trace(n));
    let mesh = build_ribbon_mesh(&RibbonMeshSpec::new(&seq, &atoms, &ss));
    assert_all_triangles_finite_and_outward(&mesh, "22aa CA-only helix");

    let subdivs = super::super::primitives::CARTOON_SUBDIVS;
    let ring_count = (n - 1) * subdivs + 1;
    for ring in (subdivs * 2)..(ring_count - subdivs * 2) {
        let (_, top_n, center) = ring_width_and_top_normal(&mesh, ring);
        let radial = normalize([center[0], center[1], 0.0]);
        let d_rad = dot(top_n, radial);
        assert!(
            d_rad > 0.85,
            "CA-only helix normal should point radially outward (dot={d_rad:.3}) at ring {ring}"
        );
    }
}

#[test]
fn mixed_ss_transitions_sheet_arrowhead_and_target_gap_easing() {
    let n = 24usize;
    let seq = vec![Residue::A; n];
    let mut ca = Vec::with_capacity(n);
    for i in 0..n {
        let x = (i as f32) * 3.2;
        let y = if (4..12).contains(&i) {
            2.1 * ((i as f32) * 1.65).sin()
        } else if (14..20).contains(&i) {
            if i % 2 == 0 { 0.65 } else { -0.65 }
        } else {
            0.3 * ((i as f32) * 0.5).sin()
        };
        let z = if (4..12).contains(&i) {
            2.1 * ((i as f32) * 1.65).cos()
        } else {
            0.0
        };
        ca.push([x, y, z]);
    }
    let atoms = synthesize_backbone_from_ca_trace(&seq, &ca);
    let mut ss = vec![SecondaryStructure::Loop; n];
    ss[4..12].fill(SecondaryStructure::Helix);
    ss[14..20].fill(SecondaryStructure::Sheet);
    // Include a target gap inside the coil tail (residue 22).
    let mut target = vec![b'A'; n];
    target[22] = b'-';

    let mesh = build_ribbon_mesh(
        &RibbonMeshSpec::new(&seq, &atoms, &ss).with_target_aligned_ascii(&target),
    );
    assert_all_triangles_finite_and_outward(&mesh, "Mixed Coil-Helix-Coil-Sheet-Coil");

    let subdivs = super::super::primitives::CARTOON_SUBDIVS;
    let ring_count = (n - 1) * subdivs + 1;
    // Check Coil -> Helix transition (residue 3 -> 4): width rises smoothly across multiple substeps.
    let w_coil = ring_width_and_top_normal(&mesh, 3 * subdivs).0;
    let w_mid = ring_width_and_top_normal(&mesh, 3 * subdivs + subdivs / 2).0;
    let w_helix = ring_width_and_top_normal(&mesh, 4 * subdivs).0;
    assert!(
        w_coil < w_mid && w_mid < w_helix,
        "Coil->Helix width should ease monotonically: coil={w_coil:.2}, mid={w_mid:.2}, helix={w_helix:.2}"
    );

    // Check Sheet -> Coil arrowhead (residue 19 -> 20): crisp flare (> 1.4x sheet) tapering to coil.
    let arrow_start = 19 * subdivs;
    let w_sheet = ring_width_and_top_normal(&mesh, arrow_start).0;
    let w_peak = ring_width_and_top_normal(&mesh, arrow_start + 1).0;
    let w_tip = ring_width_and_top_normal(&mesh, arrow_start + subdivs).0;
    assert!(
        w_peak > w_sheet * 1.4,
        "Sheet arrowhead should flare: sheet={w_sheet:.2}, peak={w_peak:.2}"
    );
    assert!(
        (w_tip - w_coil).abs() < 0.2,
        "Sheet arrowhead tip should taper cleanly to coil width: tip={w_tip:.2}, coil={w_coil:.2}"
    );

    // Check smooth target-gap easing (residue 21 -> 22): monotonic narrowing, no snap.
    let w_pre_gap = ring_width_and_top_normal(&mesh, 21 * subdivs).0;
    let w_mid_gap = ring_width_and_top_normal(&mesh, 21 * subdivs + subdivs / 2).0;
    let w_in_gap = ring_width_and_top_normal(&mesh, 22 * subdivs).0;
    assert!(
        w_pre_gap > w_mid_gap && w_mid_gap > w_in_gap,
        "Target gap transition should ease monotonically: pre={w_pre_gap:.2}, mid={w_mid_gap:.2}, gap={w_in_gap:.2}"
    );
    assert!(ring_count > 0);
}

#[test]
fn branch_cut_coil_transition_and_antiparallel_sheet_arrowhead_regression() {
    // 1. Helix -> Coil -> Helix + Sheet spanning > 2 turns so Bishop roll angles cross +/- pi.
    let n = 34usize;
    let seq = vec![Residue::A; n];
    let mut atoms = make_authentic_nerf_helix(n);
    let mut ss = vec![SecondaryStructure::Helix; n];
    ss[10..14].fill(SecondaryStructure::Loop);
    ss[24..27].fill(SecondaryStructure::Loop);
    ss[27..31].fill(SecondaryStructure::Sheet);
    ss[31..34].fill(SecondaryStructure::Loop);

    // Force an antiparallel peptide-plane normal on residue 31 (post-sheet coil) and a
    // degenerate zero-area peptide plane on residue 29 inside the sheet.
    let r30 = atoms[30];
    let p30_dir = sub(r30.o, r30.c);
    atoms[31].c = [
        atoms[31].ca[0] + (r30.c[0] - r30.ca[0]),
        atoms[31].ca[1] + (r30.c[1] - r30.ca[1]),
        atoms[31].ca[2] + (r30.c[2] - r30.ca[2]),
    ];
    atoms[31].o = [
        atoms[31].c[0] - p30_dir[0],
        atoms[31].c[1] - p30_dir[1],
        atoms[31].c[2] - p30_dir[2],
    ];
    // Degenerate collinear (CA, C, O) on residue 29 -> zero peptide cross product;
    // missing carbonyl O ([f32::NAN; 3]) on residue 28 -> must never cascade NaN across segment.
    atoms[28].o = [f32::NAN; 3];
    atoms[29].o = atoms[29].c;

    let mesh = build_ribbon_mesh(&RibbonMeshSpec::new(&seq, &atoms, &ss));
    assert_all_triangles_finite_and_outward(&mesh, "Branch-cut + antiparallel sheet arrowhead");

    let subdivs = super::super::primitives::CARTOON_SUBDIVS;
    // Verify total integrated parallel-transport twist across the coil [10..14] stays strictly
    // on the shortest arc (<= 180 deg) with zero spurious ~360 deg branch-cut corkscrewing.
    let mut coil_twist_sum_deg = 0.0_f32;
    for ring in (10 * subdivs)..(14 * subdivs) {
        let (t0, n0) = ring_frame_tangent_and_normal(&mesh, ring);
        let (t1, n1) = ring_frame_tangent_and_normal(&mesh, ring + 1);
        let twist_deg = parallel_transport_twist_deg(t0, n0, t1, n1);
        assert!(
            twist_deg < 15.0,
            "Spurious twist jump {twist_deg:.1} deg in coil ring {ring}"
        );
        coil_twist_sum_deg += twist_deg;
    }
    assert!(
        coil_twist_sum_deg <= 185.0,
        "Spurious ~360 deg branch-cut corkscrew across coil: {coil_twist_sum_deg:.1} deg"
    );

    // Verify Coil -> Sheet entry (last Helix anchor k=23*8+3 to first Sheet anchor k=26*8+4)
    // takes <= 90 deg total twist (Bishop-basis Sheet run sign selection).
    let mut sheet_entry_twist_deg = 0.0_f32;
    for ring in (23 * subdivs + 3)..(26 * subdivs + 4) {
        let (t0, n0) = ring_frame_tangent_and_normal(&mesh, ring);
        let (t1, n1) = ring_frame_tangent_and_normal(&mesh, ring + 1);
        sheet_entry_twist_deg += parallel_transport_twist_deg(t0, n0, t1, n1);
    }
    assert!(
        sheet_entry_twist_deg <= 90.5,
        "Coil -> Sheet entry exceeded 90 deg minimum sign twist: {sheet_entry_twist_deg:.1} deg"
    );

    // Verify Sheet -> Coil arrowhead (res 30 -> 31) has bounded step twist (< 15 deg).
    for ring in (30 * subdivs)..(31 * subdivs) {
        let (t0, n0) = ring_frame_tangent_and_normal(&mesh, ring);
        let (t1, n1) = ring_frame_tangent_and_normal(&mesh, ring + 1);
        let twist_deg = parallel_transport_twist_deg(t0, n0, t1, n1);
        assert!(
            twist_deg < 15.0,
            "Arrowhead twisted by {twist_deg:.1} deg at ring {ring} under antiparallel post-sheet normal"
        );
    }

    // Isolated 1-residue DSSP BetaBridge flanked by Coil with antiparallel post-bridge normal.
    let mut ss_bridge = vec![SecondaryStructure::Loop; 8];
    ss_bridge[4] = SecondaryStructure::Sheet;
    let bridge_atoms = atoms[26..34].to_vec();
    let bridge_seq = vec![Residue::A; 8];
    let bridge_mesh =
        build_ribbon_mesh(&RibbonMeshSpec::new(&bridge_seq, &bridge_atoms, &ss_bridge));
    assert_all_triangles_finite_and_outward(&bridge_mesh, "Isolated 1-res BetaBridge");
}

#[test]
fn degenerate_two_residue_and_collinear_segments_remain_finite_and_capped() {
    let seq2 = [Residue::A, Residue::A];
    let ca2 = [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]];
    let atoms2 = synthesize_backbone_from_ca_trace(&seq2, &ca2);
    let ss2 = [SecondaryStructure::Helix, SecondaryStructure::Helix];
    let mesh2 = build_ribbon_mesh(&RibbonMeshSpec::new(&seq2, &atoms2, &ss2));
    assert_all_triangles_finite_and_outward(&mesh2, "2-residue collinear helix");

    // Verify end-caps emitted: (subdivs + 1) * 12 ring verts + 2 * 9 cap verts.
    let expected_verts = (super::super::primitives::CARTOON_SUBDIVS + 1)
        * super::super::primitives::PROFILE_VERTS_PER_RING
        + 18;
    assert_eq!(mesh2.vertices.len(), expected_verts);

    // Direct Helix -> Sheet transition without coil linker.
    let seq6 = vec![Residue::A; 6];
    let atoms6 = make_authentic_nerf_helix(6);
    let ss6 = [
        SecondaryStructure::Helix,
        SecondaryStructure::Helix,
        SecondaryStructure::Helix,
        SecondaryStructure::Sheet,
        SecondaryStructure::Sheet,
        SecondaryStructure::Sheet,
    ];
    let mesh6 = build_ribbon_mesh(&RibbonMeshSpec::new(&seq6, &atoms6, &ss6));
    assert_all_triangles_finite_and_outward(&mesh6, "Direct Helix->Sheet transition");
}

#[test]
fn all_four_representations_emit_outward_ccw_winding() {
    let n = 10usize;
    let seq = vec![Residue::A; n];
    let ss = vec![SecondaryStructure::Helix; n];
    let atoms = make_authentic_nerf_helix(n);
    for mode in [
        StructureRepMode::Cartoon,
        StructureRepMode::Stick,
        StructureRepMode::Sphere,
        StructureRepMode::Surface,
    ] {
        let mesh = build_ribbon_mesh(&RibbonMeshSpec::new(&seq, &atoms, &ss).with_rep_mode(mode));
        assert_all_triangles_finite_and_outward(&mesh, &format!("StructureRepMode::{mode:?}"));
    }
}
