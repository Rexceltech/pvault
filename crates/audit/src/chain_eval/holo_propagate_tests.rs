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
    assert!(is_metal_coassist_organic_cofactor(code_pgd));
    assert!(!is_metal_coassist_organic_cofactor(code_6mo));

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
        redox_ctx: SecretoryRedoxContext::ReducingIntracellular,
        chi_frame: None,
        canon_gaps: &[],
        glycan_core_sites: &[],
        is_heteromeric_assembly1: false,
        census: None,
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
    let mut sites_coloc = vec![make_pgd_site(), colocalized_6mo];
    let (accepted_coloc, organic_coloc) = evaluate_resolved_sites(&mut sites_coloc, &env);
    assert_eq!(organic_coloc, vec![0]);
    assert!(
        accepted_coloc.iter().any(|a| a.code == code_pgd),
        "PGD pterin site must validate: {accepted_coloc:?}"
    );
    assert!(
        accepted_coloc.iter().any(|a| a.code == code_6mo),
        "Co-localized 1-ligand Ser192-style 6MO must validate alongside PGD: {accepted_coloc:?}"
    );

    let distant_6mo = ResolvedLigandSite {
        code: code_6mo,
        chemistry: RawLigandChemistryDesc::default(),
        atoms: Cow::Owned(vec![11]),
        originally_empty_contacts: false,
    };
    let mut sites_distant = [make_pgd_site(), distant_6mo];
    let (accepted_distant, _) = evaluate_resolved_sites(&mut sites_distant, &env);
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
    let mut sites_alone = [standalone_6mo];
    let (accepted_alone, _) = evaluate_resolved_sites(&mut sites_alone, &env);
    assert!(
        accepted_alone.is_empty(),
        "Standalone 6MO without pterin cofactor must be rejected: {accepted_alone:?}"
    );
}

fn make_2fou_like_sites() -> (
    Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    Vec<Residue>,
    Vec<ResolvedLigandSite<'static>>,
) {
    let b22 = CofactorCode::from_ascii_trimmed("B22").expect("B22");
    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
    let cu = CofactorCode::from_ascii_trimmed("CU").expect("CU");
    // Construct mirroring CA2 (`2FOU_A`):
    // - Atoms 0..3: N-terminal pocket contacting inhibitor `B22` + crystal-soaked 1-donor `CU` (`His0`, `His1`)
    // - Atoms 6..9: Catalytic `ZN` triad (`His6`, `His7`, `His8`)
    let atoms0 = vec![
        make_atom(0.0, 0.0, 0.0),  // 0: H (B22 + CU contact)
        make_atom(3.2, 0.0, 0.0),  // 1: H (B22 contact)
        make_atom(1.6, 2.5, 0.0),  // 2: D (B22 contact)
        make_atom(10.0, 0.0, 0.0), // 3: A
        make_atom(15.0, 0.0, 0.0), // 4: A
        make_atom(20.0, 0.0, 0.0), // 5: A
        make_atom(30.0, 0.0, 0.0), // 6: H (ZN catalytic triad)
        make_atom(33.5, 0.0, 0.0), // 7: H (ZN catalytic triad)
        make_atom(31.7, 3.0, 0.0), // 8: H (ZN catalytic triad)
    ];
    let seq = vec![
        Residue::H,
        Residue::H,
        Residue::D,
        Residue::A,
        Residue::A,
        Residue::A,
        Residue::H,
        Residue::H,
        Residue::H,
    ];
    let sites = vec![
        ResolvedLigandSite {
            code: b22,
            chemistry: RawLigandChemistryDesc {
                donor_atom_count: 3,
                cys_donors: 0,
                his_asp_glu_donors: 2,
                min_dist_tenth_a: 25,
                flags: 0,
                reserved: 0,
            },
            atoms: Cow::Owned(vec![0, 1, 2]),
            originally_empty_contacts: false,
        },
        ResolvedLigandSite {
            code: cu,
            chemistry: RawLigandChemistryDesc {
                donor_atom_count: 1,
                cys_donors: 0,
                his_asp_glu_donors: 1,
                min_dist_tenth_a: 22,
                flags: 0,
                reserved: 0,
            },
            atoms: Cow::Owned(vec![0, 1]),
            originally_empty_contacts: false,
        },
        ResolvedLigandSite {
            code: zn,
            chemistry: RawLigandChemistryDesc {
                donor_atom_count: 3,
                cys_donors: 0,
                his_asp_glu_donors: 3,
                min_dist_tenth_a: 21,
                flags: pvault_core::types::LIGAND_FLAG_COORD_VALENCE_VERIFIED,
                reserved: 0,
            },
            atoms: Cow::Owned(vec![6, 7, 8]),
            originally_empty_contacts: false,
        },
    ];
    (atoms0, seq, sites)
}

#[test]
fn gap2_4_inhibitor_b22_excluded_from_metal_atom_contacts_and_cu_coassistance() {
    let b22 = CofactorCode::from_ascii_trimmed("B22").expect("B22");
    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
    let cu = CofactorCode::from_ascii_trimmed("CU").expect("CU");
    assert_eq!(
        b22.classify_cofactor(),
        Some(CofactorClass::SmallMoleculeLigandOrInhibitor)
    );
    let (atoms0, seq, mut sites) = make_2fou_like_sites();
    let proj = AtomConstructProjection::<Construct>::identity(seq.len());
    let template_sg_disulfide_mask = vec![false; seq.len()];
    let env = SiteEvalEnv {
        atoms0: &atoms0,
        template_residues: &seq,
        template_sg_disulfide_mask: &template_sg_disulfide_mask,
        construct_residues: &seq,
        proj: &proj,
        redox_ctx: SecretoryRedoxContext::ReducingIntracellular,
        chi_frame: None,
        canon_gaps: &[],
        glycan_core_sites: &[],
        is_heteromeric_assembly1: false,
        census: None,
        ca_blocks: std::cell::OnceCell::new(),
    };
    let (accepted, coassist_organic) = evaluate_resolved_sites(&mut sites, &env);
    assert!(
        coassist_organic.is_empty(),
        "SmallMoleculeLigandOrInhibitor B22 must NEVER enter organic co-assist list: {coassist_organic:?}"
    );
    assert!(
        !accepted.iter().any(|a| a.code == cu),
        "Crystal-soaked 1-donor CU must NOT be co-assisted by inhibitor B22: {accepted:?}"
    );
    let mut out = ValidatedHoloCofactorResult::empty(seq.len());
    finalize_accepted_sites(&sites, &accepted, &env, &mut out);
    assert!(out.verified_cofactors.contains(&zn));
    assert!(!out.verified_cofactors.contains(&b22));
    assert!(!out.verified_cofactors.contains(&cu));
    assert_eq!(
        out.vetted_primary_metal_atom_contacts.as_slice(),
        &[6, 7, 8],
        "vetted_primary_metal_atom_contacts must contain ONLY catalytic ZN atoms [6, 7, 8], excluding B22 atoms [0, 1, 2]"
    );
    assert_eq!(out.vetted_construct_contacts.as_slice(), &[6, 7, 8]);
}

#[test]
fn project_atoms_to_target_acc_canonical_span_accounts_for_internal_polymer_gaps() {
    use pvault_core::types::{PolymerGapRun, RawRefSeqSegment};

    // Single `RawRefSeqSegment` covering modeled atoms [0..100) with a 50-aa internal missing loop
    // immediately after modeled atom 49 (so atoms 0..=49 map to UniProt 1..=50 and atoms 50..=99
    // map to UniProt 101..=150 under INV-PV3DREF1-BIJECTION-2).
    let acc = RawRefSeqSegment::encode_ref_accession("P04637").expect("encode acc");
    let seg = RawRefSeqSegment {
        ref_accession: acc,
        chain_atom_start: 0,
        chain_atom_end: 100,
        ref_start_1based: 1,
        ref_end_1based: 150,
        flags: 1,
        reserved: [0; 7],
    };
    let gap_runs = [PolymerGapRun {
        atom_idx: 50,
        missing_residues: 50,
    }];

    // C-terminal pocket contacts at atoms [60, 70, 80] must project to true UniProt 111..=131
    // (NOT gap-blind 61..=81), maintaining exact coordinate-frame homogeneity with
    // `target_acc_canonical_span_for_segments` (1..=150).
    let full_seg_span = target_acc_canonical_span_for_segments(&[seg], &acc).expect("seg span");
    assert_eq!(full_seg_span, (1, 150));

    let cterm_lig_span =
        project_atoms_to_target_acc_canonical_span(&[seg], &gap_runs, &acc, &[60, 70, 80])
            .expect("cterm lig span");
    assert_eq!(cterm_lig_span, (111, 131));

    // Must NOT leak onto an excised N-terminal domain spanning UniProt 1..=90 (which gap-blind
    // 61..=81 would have falsely overlapped), and MUST overlap a C-terminal domain 105..=150.
    assert!(!spans_overlap_1based(cterm_lig_span, (1, 90)));
    assert!(spans_overlap_1based(cterm_lig_span, (105, 150)));
}

#[test]
fn wave5a_req2_sibling_prosthetic_consensus_and_atomic_same_site_metal_guard() {
    // 1. Sibling prosthetic consensus predicate (`>= 50%` on 2-3 PDBs, OR `>= 4 PDBs && >= 25%`).
    assert!(passes_sibling_prosthetic_consensus(2, 3)); // 66.7%
    assert!(passes_sibling_prosthetic_consensus(51, 106)); // SOD1 CU: 48.1% >= 25%, >= 4 PDBs
    assert!(passes_sibling_prosthetic_consensus(4, 16)); // exact 25% with 4 PDBs
    assert!(!passes_sibling_prosthetic_consensus(3, 12)); // 25% but < 4 PDBs
    assert!(!passes_sibling_prosthetic_consensus(2, 189)); // HSA HEM: 1.1%
    assert!(!passes_sibling_prosthetic_consensus(1, 2)); // single PDB

    // 2. VerifiedFamilyMask skips already-verified Zinc while keeping missing Copper eligible.
    let zn = CofactorCode::from_ascii_const(b"ZN");
    let cu = CofactorCode::from_ascii_const(b"CU");
    let mask = VerifiedFamilyMask::from_verified_codes(&[zn]);
    assert!(mask.contains_family(CofactorOccupancyFamily::from_code(zn)));
    assert!(!mask.contains_family(CofactorOccupancyFamily::from_code(cu)));

    // 3. Atomic construct-space same-site metal guard:
    //    - Primary Zn site occupies His64 (pos 63), His72 (pos 71), His81 (pos 80), Asp84 (pos 83).
    //    - Bridged Cu site shares His64 (pos 63) + 3 distinct donors His47 (46), His49 (48), His121 (120) -> ADMITS.
    //    - Isomorphous Co2+ soaked into the same Zn donor shell (shares 3/4, only 1 unique) -> REJECTS.
    let mut state = OccupiedMetalConstructState {
        occupied: vec![false; 154],
        any_occupied: true,
    };
    for &p in &[63usize, 71, 80, 83] {
        state.occupied[p] = true;
    }
    assert!(
        state.has_disjoint_donors(&[46, 48, 63, 120]),
        "Bridged heterobimetallic Cu site with 3 unoccupied construct donors must pass"
    );
    assert!(
        !state.has_disjoint_donors(&[63, 71, 80, 99]),
        "Same-site isomorphous substitution with only 1 unoccupied donor must be rejected"
    );
    assert!(
        !state.has_disjoint_donors(&[63, 71, 80, 83]),
        "Identical donor shell substitution must be rejected"
    );
    state.mark_admitted(&[46, 48, 63, 120]);
    assert!(
        !state.has_disjoint_donors(&[46, 48, 63, 120]),
        "Second sibling competing for the just-admitted Cu site must be rejected"
    );
}

#[test]
fn ha15_classify_metal_valence_transferrin_linear_cu_coassisted_and_fes_ssot() {
    use pvault_core::types::{LIGAND_FLAG_HAS_BACKBONE_DONOR, RawLigandChemistryDesc};

    // 1. Transferrin-like Fe3+ (2 Tyr + 1 His + 1 Asp -> 4 sidechain donors, primary_sc = 2,
    //    or 2 Tyr + 1 His -> 3 sidechain donors, primary_sc = 1, !has_backbone_donor).
    let fe = CofactorCode::from_ascii_const(b"FE");
    let transferrin_2tyr_1his = RawLigandChemistryDesc {
        min_dist_tenth_a: 20,
        donor_atom_count: 3,
        cys_donors: 0,
        his_asp_glu_donors: 1,
        flags: 0,
        ..RawLigandChemistryDesc::default()
    };
    assert_eq!(
        classify_metal_valence(fe, transferrin_2tyr_1his, false),
        MetalValenceDecision::VerifiedHeavyAtom
    );
    // Surface crystal salt (1 His + 2 backbone O) must STILL be rejected!
    let surface_salt = RawLigandChemistryDesc {
        flags: LIGAND_FLAG_HAS_BACKBONE_DONOR,
        ..transferrin_2tyr_1his
    };
    assert_eq!(
        classify_metal_valence(fe, surface_salt, false),
        MetalValenceDecision::RejectedCrystalSalt
    );

    // 2. Co-assisted 2-donor transition metal unshadows cmm.rs OrganicCoAssisted.
    let zn = CofactorCode::from_ascii_const(b"ZN");
    let coassisted_zn = RawLigandChemistryDesc {
        min_dist_tenth_a: 21,
        donor_atom_count: 2,
        cys_donors: 1,
        his_asp_glu_donors: 1,
        flags: 0,
        ..RawLigandChemistryDesc::default()
    };
    assert_eq!(
        classify_metal_valence(zn, coassisted_zn, false),
        MetalValenceDecision::RejectedCrystalSalt
    );
    assert_eq!(
        classify_metal_valence(zn, coassisted_zn, true),
        MetalValenceDecision::CoAssistedHeavyAtom
    );

    // 3. Linear 2-Cys Cu+ chaperone (`CU`/`CU1`) passes VerifiedLinear2CysCu; ZN does NOT.
    let cu = CofactorCode::from_ascii_const(b"CU");
    let cu1 = CofactorCode::from_ascii_const(b"CU1");
    let atox1_chem = RawLigandChemistryDesc {
        min_dist_tenth_a: 22,
        donor_atom_count: 2,
        cys_donors: 2,
        his_asp_glu_donors: 0,
        flags: 0,
        ..RawLigandChemistryDesc::default()
    };
    assert_eq!(
        classify_metal_valence(cu, atox1_chem, false),
        MetalValenceDecision::VerifiedLinear2CysCu
    );
    assert_eq!(
        classify_metal_valence(cu1, atox1_chem, false),
        MetalValenceDecision::VerifiedLinear2CysCu
    );
    assert_eq!(
        classify_metal_valence(zn, atox1_chem, false),
        MetalValenceDecision::RejectedCrystalSalt
    );

    // 4. Fe-S 3-Cys recovery uses CofactorCode::is_polynuclear_fe_s_cluster() SSOT (`F4S`/`FS4`/`FS3`/`ICS`).
    let fes_chem = RawLigandChemistryDesc {
        min_dist_tenth_a: 23,
        donor_atom_count: 3,
        cys_donors: 3,
        his_asp_glu_donors: 0,
        flags: 0,
        ..RawLigandChemistryDesc::default()
    };
    for ccd in ["SF4", "F3S", "F4S", "FS4", "FS3", "ICS", "NFU"] {
        let code = CofactorCode::from_ascii_trimmed(ccd).expect(ccd);
        assert_eq!(
            classify_metal_valence(code, fes_chem, false),
            MetalValenceDecision::VerifiedFeS3Cys,
            "{ccd} must pass VerifiedFeS3Cys"
        );
    }
}
