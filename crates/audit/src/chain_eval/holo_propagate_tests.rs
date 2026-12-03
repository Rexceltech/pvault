use super::*;
use pvault_core::types::{CanonicalCofactorGroup, CofactorCode, Construct, Residue};

fn make_atom(x: f32, y: f32, z: f32) -> pvault_3d::nerf::BackboneResidueAtoms {
    pvault_test_utils::make_backbone_atom_at_ca([x, y, z], -1.4)
}

#[test]
fn tier1_6mo_pgd_colocalized_single_ligand_verified_and_standalone_6mo_rejected() {
    let code_6mo = CofactorCode::from_ascii_trimmed("6MO").expect("6MO");
    let code_pgd = CofactorCode::from_ascii_trimmed("PGD").expect("PGD");
    assert_eq!(
        code_6mo.canonical_group(),
        Some(CanonicalCofactorGroup::Molybdopterin)
    );
    assert_eq!(
        code_pgd.canonical_group(),
        Some(CanonicalCofactorGroup::Molybdopterin)
    );
    assert!(is_colocalized_molybdopterin_mo_center(code_6mo));
    assert!(is_organic_non_heme_cofactor(code_pgd));
    assert!(!is_organic_non_heme_cofactor(code_6mo));

    // 12-residue synthetic pocket: Ser5 coordinates 6MO, atoms 0..8 coordinate PGD (spatially
    // co-localized within 4.5 A), and atom 11 is far away (60 A) for a standalone 6MO check.
    let mut atoms0 = Vec::new();
    for i in 0..11 {
        atoms0.push(make_atom((i as f32) * 1.5, 0.0, 0.0));
    }
    atoms0.push(make_atom(60.0, 0.0, 0.0));
    let seq = vec![
        Residue::A,
        Residue::G,
        Residue::V,
        Residue::L,
        Residue::I,
        Residue::S, // Ser5 coordinating 6MO
        Residue::T,
        Residue::N,
        Residue::D,
        Residue::K,
        Residue::R,
        Residue::S, // distant Ser11
    ];
    let proj = AtomConstructProjection::<Construct>::identity(seq.len());
    let template_sg_disulfide_mask = vec![false; seq.len()];
    let env = SiteEvalEnv {
        atoms0: &atoms0,
        template_residues: &seq,
        template_sg_disulfide_mask: &template_sg_disulfide_mask,
        construct_residues: &seq,
        proj: &proj,
        is_propagated_template: false,
        gsh_guard: GshRedoxGuard::default(),
        ca_blocks: std::cell::OnceCell::new(),
    };

    let make_pgd_site = || ResolvedLigandSite {
        code: code_pgd,
        chemistry: RawLigandChemistryDesc::default(),
        atoms: Cow::Owned(vec![0, 1, 2, 3, 4, 5, 6, 7]),
        originally_empty_contacts: false,
    };
    let colocalized_6mo = ResolvedLigandSite {
        code: code_6mo,
        chemistry: RawLigandChemistryDesc::default(),
        atoms: Cow::Owned(vec![5]),
        originally_empty_contacts: false,
    };
    let sites_coloc = vec![make_pgd_site(), colocalized_6mo];
    let (accepted_coloc, organic_coloc) = evaluate_resolved_sites(&sites_coloc, &env);
    assert_eq!(organic_coloc, vec![0]);
    assert!(
        accepted_coloc.iter().any(|a| a.code == code_pgd),
        "PGD pterin site must validate: {accepted_coloc:?}"
    );
    assert!(
        accepted_coloc
            .iter()
            .any(|a| a.code == code_6mo && a.co_assisted_only),
        "Co-localized 1-ligand Ser192-style 6MO must validate alongside PGD: {accepted_coloc:?}"
    );

    // Standalone distant 6MO without a spatially co-localized pterin MUST NOT validate.
    let distant_6mo = ResolvedLigandSite {
        code: code_6mo,
        chemistry: RawLigandChemistryDesc::default(),
        atoms: Cow::Owned(vec![11]),
        originally_empty_contacts: false,
    };
    let (accepted_distant, _) = evaluate_resolved_sites(&[make_pgd_site(), distant_6mo], &env);
    assert!(
        !accepted_distant.iter().any(|a| a.code == code_6mo),
        "Non-colocalized 6MO must be rejected: {accepted_distant:?}"
    );
    let standalone_6mo = ResolvedLigandSite {
        code: code_6mo,
        chemistry: RawLigandChemistryDesc::default(),
        atoms: Cow::Owned(vec![5]),
        originally_empty_contacts: false,
    };
    let (accepted_alone, _) = evaluate_resolved_sites(&[standalone_6mo], &env);
    assert!(
        accepted_alone.is_empty(),
        "Standalone 6MO without pterin cofactor must be rejected: {accepted_alone:?}"
    );
}

#[test]
fn metal_valence_delegation_matches_classify_and_lazily_checks_organic_co_assist() {
    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
    let mg = CofactorCode::from_ascii_trimmed("MG").expect("MG");
    let fad = CofactorCode::from_ascii_trimmed("FAD").expect("FAD");
    let unknown = RawLigandChemistryDesc {
        min_dist_tenth_a: LIGAND_MIN_DIST_UNKNOWN,
        ..RawLigandChemistryDesc::default()
    };
    let strong_3 = RawLigandChemistryDesc {
        min_dist_tenth_a: 21,
        donor_atom_count: 3,
        his_asp_glu_donors: 2,
        ..RawLigandChemistryDesc::default()
    };
    let weak_1 = RawLigandChemistryDesc {
        min_dist_tenth_a: 22,
        donor_atom_count: 1,
        his_asp_glu_donors: 1,
        ..RawLigandChemistryDesc::default()
    };
    let zero = RawLigandChemistryDesc {
        min_dist_tenth_a: 22,
        ..RawLigandChemistryDesc::default()
    };
    let check = |code, chem, assist_val: bool, expect_ok: bool, expect_probed: bool| {
        let mut probed = false;
        let got = metal_entry_qualifies_with_lazy_co_assist(code, chem, || {
            probed = true;
            assist_val
        });
        assert_eq!(got, expect_ok, "code={code:?} assist={assist_val}");
        assert_eq!(probed, expect_probed, "lazy probe mismatch for {code:?}");
    };
    check(fad, zero, false, true, false);
    check(mg, unknown, false, true, false);
    check(mg, strong_3, false, true, false);
    check(zn, strong_3, false, true, false);
    check(zn, weak_1, true, false, false);
    check(mg, zero, true, false, false);
    check(mg, weak_1, true, true, true);
    check(mg, weak_1, false, false, true);
}

#[test]
fn alkaline_ca_neighbors_10a_block_aabb_matches_linear_scan_large_and_nonfinite() {
    let n = 450usize;
    let mut atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..n)
        .map(|i| {
            let angle = (i as f32) * 0.37;
            let r = ((i % 19) as f32) * 2.4;
            let z = ((i / 19) as f32) * 3.9;
            let ca = [r * angle.cos(), r * angle.sin(), z];
            pvault_3d::nerf::BackboneResidueAtoms {
                n: [ca[0] - 1.0, ca[1], ca[2]],
                ca,
                c: [ca[0] + 1.0, ca[1], ca[2]],
                o: [ca[0] + 1.0, ca[1] + 1.0, ca[2]],
                cb: [ca[0], ca[1] + 1.5, ca[2]],
            }
        })
        .collect();
    // Exact 10.0 Å boundary neighbor plus NaN/Inf atoms inside populated blocks.
    atoms0[300].ca = [atoms0[40].ca[0] + 10.0, atoms0[40].ca[1], atoms0[40].ca[2]];
    atoms0[45].ca = [f32::NAN, 1.0, 2.0];
    atoms0[180].ca = [f32::NEG_INFINITY, 0.0, 0.0];
    let blocks = pvault_3d::state3di::CaBlockAabb::from_points_with(&atoms0, |a| a.ca);

    let donors = [40usize, 120, 240, 399];
    let linear = compute_alkaline_mean_ca_neighbors_10a(&atoms0, &donors, None);
    let pruned = compute_alkaline_mean_ca_neighbors_10a(&atoms0, &donors, Some(&blocks));
    assert_eq!(
        pruned.to_bits(),
        linear.to_bits(),
        "0-ULP CaBlockAabb parity failed: pruned={pruned} linear={linear}"
    );
    assert!(pruned > 0.0);

    // Non-finite donor anchor must return exact 0.0 in both modes.
    let nonfinite_donors = [40usize, 45];
    assert_eq!(
        compute_alkaline_mean_ca_neighbors_10a(&atoms0, &nonfinite_donors, Some(&blocks)).to_bits(),
        0.0f32.to_bits()
    );
    assert_eq!(
        compute_alkaline_mean_ca_neighbors_10a(&atoms0, &nonfinite_donors, None).to_bits(),
        0.0f32.to_bits()
    );

    // Regression test for FMA (dist_sq) vs. non-FMA (CaBlockAabb::min_dist_sq_to_point)
    // 2-ULP rounding divergence right on the 100.0 Å² boundary:
    //   dist_sq(b, origin) == 100.0 (0x42c8_0000), while non-FMA block distance == 100.000015 (0x42c8_0002).
    let origin = [0.0_f32, 0.0, 0.0];
    let fma_boundary = [
        f32::from_bits(0x40b8_c075),
        f32::from_bits(0x40b8_c089),
        f32::from_bits(0x40b8_c09d),
    ];
    assert!(
        dist_sq(fma_boundary, origin) <= ALKALINE_BURIAL_CA_RADIUS_SQ,
        "FMA dist_sq must accept exact 100.0 boundary counterexample"
    );
    let far = [1000.0_f32, 1000.0, 1000.0];
    let mut fma_atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..n)
        .map(|_| pvault_3d::nerf::BackboneResidueAtoms {
            n: far,
            ca: far,
            c: far,
            o: far,
            cb: far,
        })
        .collect();
    fma_atoms[40].ca = origin;
    // Isolate the FMA boundary point in its own 16-atom block (block 25 = atoms 400..416)
    // with all other block atoms >= fma_boundary so block.min == fma_boundary.
    fma_atoms[400].ca = fma_boundary;
    let fma_blocks = pvault_3d::state3di::CaBlockAabb::from_points_with(&fma_atoms, |a| a.ca);
    assert!(
        fma_blocks[25].min_dist_sq_to_point(origin) > ALKALINE_BURIAL_CA_RADIUS_SQ,
        "block 25 non-FMA min_dist_sq_to_point must exceed 100.0 to exercise FMA prune margin"
    );
    let fma_linear = compute_alkaline_mean_ca_neighbors_10a(&fma_atoms, &[40], None);
    let fma_pruned = compute_alkaline_mean_ca_neighbors_10a(&fma_atoms, &[40], Some(&fma_blocks));
    assert_eq!(fma_linear.to_bits(), 1.0_f32.to_bits());
    assert_eq!(
        fma_pruned.to_bits(),
        fma_linear.to_bits(),
        "FMA/non-FMA 2-ULP rounding must never falsely prune a 10.0 Å boundary neighbor"
    );
}

fn mk_cofactor(label: &str, cofactor_class: CofactorClass) -> crate::dto::CofactorAnnotationDto {
    crate::dto::CofactorAnnotationDto {
        label: label.to_owned(),
        cofactor_class,
        provenance: crate::dto::CofactorProvenance::PdbHolo,
        verified_3d: false,
        binding_span: None,
        chain_ids: Vec::new(),
        bayesian_posterior: None,
        pdb_holo_occupancy: None,
        fe_s_ligation_support: crate::dto::FeSLigationSupport::default(),
    }
}

#[test]
fn soft_thiolate_metal_cage_parity_and_negative_controls() {
    let surf_2 = crate::tests::fixtures::make_surface_audit(0, 2);
    let surf_1 = crate::tests::fixtures::make_surface_audit(0, 1);
    let surf_3 = crate::tests::fixtures::make_surface_audit(0, 3);
    assert!(has_soft_thiolate_metal_cage(&[], &surf_3));
    assert!(!has_soft_thiolate_metal_cage(
        &[mk_cofactor("ZN", CofactorClass::ProstheticMetalOrRedox)],
        &surf_1
    ));
    for pos in [
        "ZN",
        "Zn(2+)",
        "CD",
        "CU",
        "CUA",
        "FE",
        "Fe2+/Fe3+",
        "Cu+/Cu2+",
        "Zn2+/Cu2+",
        "rubredoxin",
    ] {
        let c = [mk_cofactor(pos, CofactorClass::ProstheticMetalOrRedox)];
        assert!(
            has_soft_thiolate_metal_cage(&c, &surf_2),
            "expected soft-thiolate metal match for {pos}"
        );
    }
    // Non-ProstheticMetalOrRedox class must be rejected even for ZN.
    let transient_zn = [mk_cofactor("ZN", CofactorClass::FoldingEssentialLigand)];
    assert!(!has_soft_thiolate_metal_cage(&transient_zn, &surf_2));

    // Non-thiolate metals and generic non-heme/di-iron must be rejected.
    for neg in ["non-heme iron", "di-iron", "iron", "MG", "CA", "MN", "ATP"] {
        let c = [mk_cofactor(neg, CofactorClass::ProstheticMetalOrRedox)];
        assert!(
            !has_soft_thiolate_metal_cage(&c, &surf_2),
            "unexpected soft-thiolate match for {neg}"
        );
    }
}

#[test]
fn flavin_and_nad_cofactor_predicates_match_canonical_groups() {
    assert!(has_flavin_prosthetic_cofactor(&[mk_cofactor(
        "FAD",
        CofactorClass::ProstheticMetalOrRedox
    )]));
    assert!(has_flavin_prosthetic_cofactor(&[mk_cofactor(
        "FMN",
        CofactorClass::ProstheticMetalOrRedox
    )]));
    assert!(!has_flavin_prosthetic_cofactor(&[mk_cofactor(
        "NAD",
        CofactorClass::FoldingEssentialLigand
    )]));
    assert!(has_nad_cofactor(&[mk_cofactor(
        "NAD",
        CofactorClass::FoldingEssentialLigand
    )]));
    assert!(has_nad_cofactor(&[mk_cofactor(
        "NAD(P)",
        CofactorClass::FoldingEssentialLigand
    )]));
    assert!(!has_nad_cofactor(&[mk_cofactor(
        "FAD",
        CofactorClass::ProstheticMetalOrRedox
    )]));
}
