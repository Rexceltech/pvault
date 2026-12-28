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
        glycan_core_presence: SugarChainPresence::NoGlycanCore,
        is_heteromeric_assembly1: false,
        biotin_corroborated: false,
        census: None,
        ca_blocks: std::cell::OnceCell::new(),
    };

    let mk_6mo = |pos: u16| ResolvedLigandSite {
        code: code_6mo,
        chemistry: RawLigandChemistryDesc::default(),
        atoms: Cow::Owned(vec![pos]),
        direct_metal_atoms: Cow::Owned(vec![pos]),
        direct_metal_atoms_complete: true,
        originally_empty_contacts: false,
    };
    let make_pgd_site = || ResolvedLigandSite {
        code: code_pgd,
        chemistry: RawLigandChemistryDesc::default(),
        atoms: Cow::Owned(vec![0, 1, 2, 3, 4, 5, 6, 7]),
        direct_metal_atoms: Cow::Borrowed(&[]),
        direct_metal_atoms_complete: true,
        originally_empty_contacts: false,
    };
    let mut sites_coloc = vec![make_pgd_site(), mk_6mo(5)];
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

    let mut sites_distant = [make_pgd_site(), mk_6mo(11)];
    let (accepted_distant, _) = evaluate_resolved_sites(&mut sites_distant, &env);
    assert!(
        !accepted_distant
            .iter()
            .any(|a| a.code == code_6mo && a.tier.is_vetted_holo()),
        "Non-colocalized 6MO must NOT be vetted as ProstheticOrVettedMetal: {accepted_distant:?}"
    );
    let mut sites_alone = [mk_6mo(5)];
    let (accepted_alone, _) = evaluate_resolved_sites(&mut sites_alone, &env);
    assert!(
        !accepted_alone.iter().any(|a| a.tier.is_vetted_holo()),
        "Standalone 6MO without pterin cofactor must NOT be vetted as ProstheticOrVettedMetal: {accepted_alone:?}"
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
            direct_metal_atoms: Cow::Borrowed(&[]),
            direct_metal_atoms_complete: true,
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
            direct_metal_atoms: Cow::Owned(vec![0, 1]),
            direct_metal_atoms_complete: true,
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
            direct_metal_atoms: Cow::Owned(vec![6, 7, 8]),
            direct_metal_atoms_complete: true,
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
        glycan_core_presence: SugarChainPresence::NoGlycanCore,
        is_heteromeric_assembly1: false,
        biotin_corroborated: false,
        census: None,
        ca_blocks: std::cell::OnceCell::new(),
    };
    let (accepted, coassist_organic) = evaluate_resolved_sites(&mut sites, &env);
    assert!(
        coassist_organic.is_empty(),
        "SmallMoleculeLigandOrInhibitor B22 must NEVER enter organic co-assist list: {coassist_organic:?}"
    );
    assert!(
        accepted
            .iter()
            .any(|a| a.code == b22 && a.tier == CofactorEvidenceTier::SmallMoleculeOrInhibitor),
        "Inhibitor B22 must surface transparently as SmallMoleculeOrInhibitor: {accepted:?}"
    );
    assert!(
        accepted
            .iter()
            .any(|a| a.code == cu && a.tier == CofactorEvidenceTier::LowOccupancyOrUnvettedMetal),
        "Crystal-soaked 1-donor CU must surface transparently as LowOccupancyOrUnvettedMetal (not vetted): {accepted:?}"
    );
    let mut out = ValidatedHoloCofactorResult::empty(seq.len());
    finalize_accepted_sites(&sites, &accepted, &env, &mut out);
    assert!(out.verified_cofactors.contains(&zn));
    assert!(!out.verified_cofactors.contains(&b22));
    assert!(!out.verified_cofactors.contains(&cu));
    assert!(
        out.verified_cofactor_spans
            .iter()
            .any(|o| o.code == b22 && o.tier == CofactorEvidenceTier::SmallMoleculeOrInhibitor)
    );
    assert!(out.verified_cofactor_spans.iter().any(|o| o.code == cu
        && o.tier == CofactorEvidenceTier::LowOccupancyOrUnvettedMetal
        && o.chemistry.donor_atom_count == 1));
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

#[test]
fn wave14a_glycan_ssot_excludes_distal_gal_on_fc_and_preserves_free_sugar_pocket() {
    use pvault_3d::nerf::BackboneResidueAtoms;
    use pvault_core::types::{RawLigandChemistryDesc, Residue};

    // Build a compact 60-residue buried globular shell (mean Cα neighbors >= 16 within 10 Å)
    // with zero N-X-[S/T] sequons near the contact pocket so only `SugarChainPresence` differs.
    let mut atoms0 = Vec::with_capacity(60);
    for i in 0..60usize {
        let ring = (i % 12) as f32;
        let layer = (i / 12) as f32;
        let angle = ring * std::f32::consts::TAU / 12.0;
        let ca = [angle.cos() * 3.5, angle.sin() * 3.5, layer * 1.8];
        atoms0.push(BackboneResidueAtoms {
            n: [ca[0] - 0.5, ca[1], ca[2]],
            ca,
            c: [ca[0] + 0.5, ca[1], ca[2]],
            o: [ca[0] + 0.5, ca[1] + 0.5, ca[2]],
            cb: [ca[0], ca[1] + 0.5, ca[2]],
        });
    }
    let template_residues = vec![Residue::A; 60];
    let contact_atoms = [24u16, 26, 28, 30];
    let gal = CofactorCode::from_ascii_const(b"GAL");
    let non_covalent_gal = RawLigandChemistryDesc {
        min_dist_tenth_a: 28,
        donor_atom_count: 3,
        flags: 0,
        ..RawLigandChemistryDesc::default()
    };

    // 1. 5JII_B IgG1 Fc-like distal GAL (>15 A away from Asn297 / NAG core, modeled by empty
    //    spatial `glycan_core_sites` + `HasGlycanCore`): MUST be excluded on BOTH primary
    //    (`spatial: Some(...)`) and sibling (`spatial: None`) SSOT paths!
    assert!(
        is_excluded_site_sugar_3d(&SiteSugarGateCtx {
            code: gal,
            chemistry: non_covalent_gal,
            contact_atoms: &contact_atoms,
            glycan_core_presence: SugarChainPresence::HasGlycanCore,
            spatial: Some(SiteSugarSpatialCtx {
                atoms0: &atoms0,
                template_residues: &template_residues,
                canon_gaps: &[],
                glycan_core_sites: &[],
                ca_blocks: None,
            }),
        }),
        "Primary path must exclude distal GAL whenever the chain carries a glycan core (5JII_B Fc bug)"
    );
    assert!(
        is_excluded_site_sugar_3d(&SiteSugarGateCtx {
            code: gal,
            chemistry: non_covalent_gal,
            contact_atoms: &contact_atoms,
            glycan_core_presence: SugarChainPresence::HasGlycanCore,
            spatial: None,
        }),
        "Sibling path must identically exclude distal GAL on glycan-core-bearing chains"
    );

    // 2. Genuine free monosaccharide enzyme/lectin (`NoGlycanCore`, buried non-covalent >= 3
    //    contacts, distant from any N-X-[S/T] sequon): MUST be preserved on BOTH paths!
    assert!(
        !is_excluded_site_sugar_3d(&SiteSugarGateCtx {
            code: gal,
            chemistry: non_covalent_gal,
            contact_atoms: &contact_atoms,
            glycan_core_presence: SugarChainPresence::NoGlycanCore,
            spatial: Some(SiteSugarSpatialCtx {
                atoms0: &atoms0,
                template_residues: &template_residues,
                canon_gaps: &[],
                glycan_core_sites: &[],
                ca_blocks: None,
            }),
        }),
        "Primary path must preserve genuine non-covalent buried free GAL enzyme/lectin pocket"
    );
    assert!(
        !is_excluded_site_sugar_3d(&SiteSugarGateCtx {
            code: gal,
            chemistry: non_covalent_gal,
            contact_atoms: &contact_atoms,
            glycan_core_presence: SugarChainPresence::NoGlycanCore,
            spatial: None,
        }),
        "Sibling path must identically preserve genuine free GAL pocket when NoGlycanCore"
    );
}

fn add_chimeric_glycan_p3d_chain(
    writer: &mut pvault_storage::p3d::StructureVaultWriter,
    seq_len: usize,
    seg_a: pvault_core::types::RawRefSeqSegment,
    seg_b: pvault_core::types::RawRefSeqSegment,
    nag: CofactorCode,
    gal: CofactorCode,
) {
    use pvault_core::types::{RawLigandChemistryDesc, Residue};

    let seq_full = vec![Residue::A; seq_len];
    let angles = vec![
        (
            -58.0_f32.to_radians(),
            -47.0_f32.to_radians(),
            std::f32::consts::PI,
        );
        seq_len
    ];
    let helix_atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq_full, &angles);
    let mut state0_frame =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&seq_full, &helix_atoms, None)
            .expect("frame");
    state0_frame.quality_q = vec![20; seq_len];
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&helix_atoms);
    let chain_input = pvault_storage::p3d::P3dChainInput {
        accession: "CHIM_A".to_owned(),
        secondary_accession: Some("P11111".to_owned()),
        description: "Wave 14A chimeric glycan test".to_owned(),
        tax_id: pvault_core::types::TaxId::new(9606),
        residues: seq_full,
        span: pvault_core::types::CanonicalSpan0::from_raw(0, 40).expect("span"),
        resolution: pvault_core::types::ExperimentalResolution::from_angstroms(1.80),
        source: pvault_core::types::StructureSource::WwPdb,
        col0_quality_q: 20,
        col1_worst_quality_q: 20,
        states_3di,
        state0_frame,
        variants: Vec::new(),
        bound_cofactors: vec![nag, gal],
        cofactor_contact_positions: Vec::new(),
    };
    let prepared = pvault_storage::p3d::StructureVaultWriter::prepare_chain_input(chain_input)
        .expect("prepare")
        .with_ligand_contacts(vec![
            pvault_core::types::P3dLigandContactInput {
                code: nag,
                chemistry: RawLigandChemistryDesc {
                    min_dist_tenth_a: 14,
                    donor_atom_count: 1,
                    flags: pvault_core::types::LIGAND_FLAG_COVALENT_LINK,
                    ..RawLigandChemistryDesc::default()
                },
                contact_positions: vec![25, 26, 27], // exclusively on fusion partner P22222!
                direct_metal_contact_positions: Vec::new(),
            },
            pvault_core::types::P3dLigandContactInput {
                code: gal,
                chemistry: RawLigandChemistryDesc {
                    min_dist_tenth_a: 28,
                    donor_atom_count: 3,
                    flags: 0,
                    ..RawLigandChemistryDesc::default()
                },
                contact_positions: vec![5, 10, 15], // on target P11111!
                direct_metal_contact_positions: Vec::new(),
            },
        ])
        .with_ref_segments(vec![seg_a, seg_b]);
    writer
        .add_prepared_chain(prepared)
        .expect("add_prepared_chain");
}

#[test]
fn wave14a_glycan_ssot_chimeric_chain_scopes_to_target_acc_in_unsliced_coords() {
    // Chimeric chain isolation: `resolve_chain_glycan_core_presence` checks unsliced
    // `chain_ref_segments(chain_id)` so NAG on fusion partner B does not falsely tag target A
    // as `HasGlycanCore`, while NAG on target A (even outside a subrange slice) DOES tag target A.
    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("glycan_chimera.p3d");
    let mut writer = pvault_storage::p3d::StructureVaultWriter::new();
    let acc_a = pvault_core::types::RawRefSeqSegment::encode_ref_accession("P11111")
        .expect("encode P11111");
    let acc_b = pvault_core::types::RawRefSeqSegment::encode_ref_accession("P22222")
        .expect("encode P22222");
    let seg_a = pvault_core::types::RawRefSeqSegment {
        ref_accession: acc_a,
        chain_atom_start: 0,
        chain_atom_end: 20,
        ref_start_1based: 1,
        ref_end_1based: 20,
        flags: pvault_core::types::REF_SEG_FLAG_PRIMARY_ACC,
        reserved: [0; 7],
    };
    let seg_b = pvault_core::types::RawRefSeqSegment {
        ref_accession: acc_b,
        chain_atom_start: 20,
        chain_atom_end: 40,
        ref_start_1based: 1,
        ref_end_1based: 20,
        flags: 0,
        reserved: [0; 7],
    };
    add_chimeric_glycan_p3d_chain(
        &mut writer,
        40,
        seg_a,
        seg_b,
        CofactorCode::from_ascii_const(b"NAG"),
        CofactorCode::from_ascii_const(b"GAL"),
    );
    writer.finish(&p3d_path).expect("finish");
    let reader = pvault_storage::p3d::StructureVaultReader::open(
        pvault_storage::p3d::LocalP3dMmapStorage::open(&p3d_path).expect("open mmap"),
    )
    .expect("open");
    let cid = reader
        .resolve_primary_chain_id_for_selector("CHIM_A")
        .expect("CHIM_A");
    let view = reader.index_view();
    let soa = view.soa_3d();
    let c_idx = cid.get() as usize;
    assert_eq!(
        resolve_chain_glycan_core_presence(&soa, c_idx, Some(&acc_a)),
        SugarChainPresence::NoGlycanCore,
        "NAG exclusively on fusion partner P22222 must NOT poison target P11111"
    );
    assert_eq!(
        resolve_chain_glycan_core_presence(&soa, c_idx, Some(&acc_b)),
        SugarChainPresence::HasGlycanCore,
        "NAG on fusion partner P22222 must tag P22222 as HasGlycanCore"
    );
    assert_eq!(
        resolve_chain_glycan_core_presence(&soa, c_idx, None),
        SugarChainPresence::HasGlycanCore,
        "Unscoped chain query sees NAG on full chain"
    );
}

fn push_glycan_test_shell(
    x0: f32,
    atoms0: &mut Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    seq: &mut Vec<pvault_core::types::Residue>,
) {
    for k in 0u8..40 {
        let x = x0 + f32::from(k % 5) * 1.2;
        let y = f32::from((k / 5) % 4) * 1.2 - 1.8;
        let z = f32::from(k / 20) * 1.2 - 0.6;
        atoms0.push(pvault_3d::nerf::BackboneResidueAtoms {
            n: [x - 0.4, y, z],
            ca: [x, y, z],
            c: [x + 0.4, y, z],
            o: [x + 0.4, y + 0.8, z],
            cb: [x, y, z],
        });
        seq.push(pvault_core::types::Residue::A);
    }
}

#[test]
fn wave14a_glycan_tree_closure_excludes_distal_gal_bridged_by_sequon_man_and_keeps_distant_gal() {
    use pvault_core::types::{RawLigandChemistryDesc, Residue};
    use std::borrow::Cow;

    let mut atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms> = Vec::new();
    let mut seq: Vec<Residue> = Vec::new();
    for (idx, res) in [Residue::N, Residue::S, Residue::T].into_iter().enumerate() {
        let x = f32::from(u8::try_from(idx).expect("idx")) * 1.5;
        atoms0.push(pvault_3d::nerf::BackboneResidueAtoms {
            n: [x - 0.5, 0.0, 0.0],
            ca: [x, 0.0, 0.0],
            c: [x + 0.5, 0.0, 0.0],
            o: [x + 0.5, 1.0, 0.0],
            cb: [x, 0.0, 0.0],
        });
        seq.push(res);
    }
    atoms0.push(pvault_3d::nerf::BackboneResidueAtoms {
        n: [9.0, 0.0, 0.0],
        ca: [9.5, 0.0, 0.0],
        c: [10.0, 0.0, 0.0],
        o: [10.0, 1.0, 0.0],
        cb: [9.5, 0.0, 0.0],
    });
    seq.push(Residue::R);
    push_glycan_test_shell(22.0, &mut atoms0, &mut seq);
    push_glycan_test_shell(60.0, &mut atoms0, &mut seq);

    let man = CofactorCode::from_ascii_const(b"MAN");
    let gal = CofactorCode::from_ascii_const(b"GAL");
    let non_cov = RawLigandChemistryDesc {
        donor_atom_count: 8,
        cys_donors: 0,
        his_asp_glu_donors: 1,
        min_dist_tenth_a: 26,
        flags: pvault_core::types::LIGAND_FLAG_HAS_BACKBONE_DONOR,
        reserved: 0,
    };
    let man_atoms: [u16; 1] = [3];
    let distal_gal_atoms: [u16; 4] = [4, 5, 6, 7];
    let distant_gal_atoms: [u16; 4] = [44, 45, 46, 47];
    let tree_sites = collect_glycan_tree_sites(
        &atoms0,
        &seq,
        &[],
        Vec::new(),
        [
            (man, non_cov, Cow::Borrowed(&man_atoms[..])),
            (gal, non_cov, Cow::Borrowed(&distal_gal_atoms[..])),
            (gal, non_cov, Cow::Borrowed(&distant_gal_atoms[..])),
        ],
    );
    let is_excluded = |sites: &[u16]| {
        is_excluded_site_sugar_3d(&SiteSugarGateCtx {
            code: gal,
            chemistry: non_cov,
            contact_atoms: sites,
            glycan_core_presence: SugarChainPresence::NoGlycanCore,
            spatial: Some(SiteSugarSpatialCtx {
                atoms0: &atoms0,
                template_residues: &seq,
                canon_gaps: &[],
                glycan_core_sites: &tree_sites,
                ca_blocks: None,
            }),
        })
    };
    assert!(
        is_excluded(&distal_gal_atoms),
        "Distal N-glycan GAL bridged by sequon-anchored MAN (12.5 A <= 18 A) must be excluded even with NAG purged"
    );
    assert!(
        !is_excluded(&distant_gal_atoms),
        "Independent distant free GAL active site (>35 A away from N-glycan tree) must remain preserved"
    );
}

fn build_buried_track_b_chain(
    residues: Vec<Residue>,
    ligand_contacts: Vec<pvault_storage::p3d::P3dLigandContactInput>,
) -> pvault_query::service::discovery::PrecomputedCluster3d {
    use pvault_core::types::{CanonicalSpan0, CofactorCode, LicenseKind, StructureSource};
    use pvault_storage::p3d::{EnsembleResolutionSource, ResolvedSequenceEnsemble3D};

    let n = residues.len();
    let mut atoms0 = Vec::with_capacity(n);
    for i in 0..n {
        let ca = match i {
            0 => [1.8, 0.0, 0.0],
            1 => [0.0, 1.8, 0.0],
            2 => [0.0, 0.0, 1.8],
            k => {
                let ang = (k as f32) * 0.7;
                let z = if k % 2 == 0 { 4.2 } else { -4.2 };
                [5.0 * ang.cos(), 5.0 * ang.sin(), z]
            }
        };
        atoms0.push(make_atom(ca[0], ca[1], ca[2]));
    }
    let state0 = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms0, None)
        .expect("frame");
    let bound_cofactors: Vec<CofactorCode> = ligand_contacts.iter().map(|l| l.code).collect();
    let cofactor_contact_positions: Vec<u16> = ligand_contacts
        .iter()
        .flat_map(|l| l.contact_positions.iter().copied())
        .collect();
    let resolved_3d = ResolvedSequenceEnsemble3D {
        source: EnsembleResolutionSource::InlineStructure,
        structure_source: Some(StructureSource::WwPdb),
        license: Some(LicenseKind::Cc0PublicDomain),
        chain_residues: residues.clone(),
        ensemble: pvault_storage::p3d::StoredEnsemble3D {
            state0,
            variant_deltas: Vec::new(),
        },
        states_3di: None,
        span: CanonicalSpan0::from_raw(0, u16::try_from(n).expect("len")),
        full_chain_len: Some(u16::try_from(n).expect("len")),
        termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        ref_segments: Vec::new(),
        seqres_n_lead: 0,
        seqres_c_tail: 0,
        mean_plddt: None,
        mean_b_factor: Some(15.0),
        resolution_angstroms: Some(1.6),
        primary_accession: Some("8RUC_A".to_owned()),
        secondary_accession: None,
        bound_cofactors,
        cofactor_contact_positions,
        ligand_contacts,
        disulfide_pairs: Vec::new(),
        interchain_disulfide_positions: Vec::new(),
    };
    pvault_query::service::discovery::PrecomputedCluster3d::new(residues, resolved_3d, atoms0)
}

fn eval_single_track_b_site(
    p3d: &pvault_query::service::discovery::PrecomputedCluster3d,
    template_res: &[Residue],
    construct_res: &[Residue],
    code: CofactorCode,
    chemistry: RawLigandChemistryDesc,
) -> Vec<AcceptedSite> {
    let proj =
        crate::projection::AtomConstructProjection::<Construct>::identity(template_res.len());
    let sg_mask = vec![false; template_res.len()];
    let env = SiteEvalEnv {
        atoms0: &p3d.atoms0,
        template_residues: template_res,
        template_sg_disulfide_mask: &sg_mask,
        construct_residues: construct_res,
        proj: &proj,
        redox_ctx: SecretoryRedoxContext::ReducingIntracellular,
        chi_frame: None,
        canon_gaps: &[],
        glycan_core_sites: &[],
        glycan_core_presence: SugarChainPresence::NoGlycanCore,
        is_heteromeric_assembly1: false,
        biotin_corroborated: false,
        census: None,
        ca_blocks: std::cell::OnceCell::new(),
    };
    let mut sites = vec![ResolvedLigandSite {
        code,
        chemistry,
        atoms: Cow::Owned(vec![0, 1, 2]),
        direct_metal_atoms: Cow::Owned(vec![0, 1, 2]),
        direct_metal_atoms_complete: true,
        originally_empty_contacts: false,
    }];
    evaluate_resolved_sites(&mut sites, &env).0
}

#[test]
fn test_track_b_rubisco_kcx_mg_vetting_and_k201a_excised_parity() {
    use crate::chain_eval::excised_active_site::{
        ExcisedActiveSiteKind, detect_excised_metal_or_catalytic_sites,
    };
    use crate::projection::AtomConstructProjection;
    use pvault_storage::p3d::P3dLigandContactInput;

    let mut rubisco_seq = vec![Residue::A; 24];
    rubisco_seq[0] = Residue::K;
    rubisco_seq[1] = Residue::D;
    rubisco_seq[2] = Residue::E;
    let mg_code = CofactorCode::from_ascii_trimmed("MG").expect("MG");
    let mg_chem = RawLigandChemistryDesc {
        donor_atom_count: 3,
        cys_donors: 0,
        his_asp_glu_donors: 3,
        min_dist_tenth_a: 21,
        flags: 0x04,
        reserved: 0,
    };
    let p3d = build_buried_track_b_chain(
        rubisco_seq.clone(),
        vec![P3dLigandContactInput {
            code: mg_code,
            chemistry: mg_chem,
            contact_positions: vec![0, 1, 2],
            direct_metal_contact_positions: vec![0, 1, 2],
        }],
    );
    let wt_acc = eval_single_track_b_site(&p3d, &rubisco_seq, &rubisco_seq, mg_code, mg_chem);
    assert!(
        wt_acc.iter().any(|o| o.code == mg_code
            && o.tier == crate::dto::CofactorEvidenceTier::ProstheticOrVettedMetal),
        "WT Rubisco KCX+D+E must vet MG as ProstheticOrVettedMetal: {wt_acc:?}"
    );
    let mut k201a_seq = rubisco_seq.clone();
    k201a_seq[0] = Residue::A;
    let mut_acc = eval_single_track_b_site(&p3d, &rubisco_seq, &k201a_seq, mg_code, mg_chem);
    assert!(
        !mut_acc.iter().any(|o| o.code == mg_code
            && o.tier == crate::dto::CofactorEvidenceTier::ProstheticOrVettedMetal),
        "K201A must lose MG ProstheticOrVettedMetal vetting"
    );
    let proj = AtomConstructProjection::<Construct>::identity(rubisco_seq.len());
    let excised = detect_excised_metal_or_catalytic_sites::<
        pvault_storage::backend::LocalMmapStorage,
    >(None, &p3d, &proj, &k201a_seq, None);
    assert!(
        excised
            .iter()
            .any(|e| e.kind == ExcisedActiveSiteKind::HoloMetalSite && e.site_label == "MG"),
        "K201A must emit ExcisedActiveSiteKind::HoloMetalSite for MG: {excised:?}"
    );
}

#[test]
fn test_track_b_2cys_1sec_sf4_verified_fes3cys_and_incomplete_fail_closed() {
    use crate::chain_eval::excised_active_site::{
        ExcisedActiveSiteKind, detect_excised_metal_or_catalytic_sites,
    };
    use crate::projection::AtomConstructProjection;
    use pvault_storage::p3d::P3dLigandContactInput;

    let mut sec_seq = vec![Residue::A; 24];
    sec_seq[0] = Residue::C;
    sec_seq[1] = Residue::C;
    sec_seq[2] = Residue::U;
    let sf4_code = CofactorCode::from_ascii_trimmed("SF4").expect("SF4");
    let sf4_chem = RawLigandChemistryDesc {
        donor_atom_count: 3,
        cys_donors: 3,
        his_asp_glu_donors: 0,
        min_dist_tenth_a: 23,
        flags: 0x04,
        reserved: 0,
    };
    let sf4_p3d = build_buried_track_b_chain(
        sec_seq.clone(),
        vec![P3dLigandContactInput {
            code: sf4_code,
            chemistry: sf4_chem,
            contact_positions: vec![0, 1, 2],
            direct_metal_contact_positions: vec![0, 1, 2],
        }],
    );
    let sf4_wt = eval_single_track_b_site(&sf4_p3d, &sec_seq, &sec_seq, sf4_code, sf4_chem);
    assert!(
        sf4_wt.iter().any(|o| o.code == sf4_code
            && o.tier == crate::dto::CofactorEvidenceTier::ProstheticOrVettedMetal),
        "2 Cys + 1 Sec SF4 must vet via VerifiedFeS3Cys: {sf4_wt:?}"
    );
    let mut sec_u2a = sec_seq.clone();
    sec_u2a[2] = Residue::A;
    let sf4_mut = eval_single_track_b_site(&sf4_p3d, &sec_seq, &sec_u2a, sf4_code, sf4_chem);
    assert!(
        !sf4_mut.iter().any(|o| o.code == sf4_code
            && o.tier == crate::dto::CofactorEvidenceTier::ProstheticOrVettedMetal),
        "U->A on 2 Cys + 1 Sec SF4 must lose ProstheticOrVettedMetal vetting"
    );
    let proj = AtomConstructProjection::<Construct>::identity(sec_seq.len());
    let excised = detect_excised_metal_or_catalytic_sites::<
        pvault_storage::backend::LocalMmapStorage,
    >(None, &sf4_p3d, &proj, &sec_u2a, None);
    assert!(
        excised
            .iter()
            .any(|e| e.kind == ExcisedActiveSiteKind::HoloMetalSite && e.site_label == "SF4"),
        "U->A on 2 Cys + 1 Sec SF4 must emit ExcisedActiveSiteKind::HoloMetalSite: {excised:?}"
    );

    // Fail-closed negative controls: incomplete direct_metal_atoms & polyatomic SF4 never promote K.
    let mg_code = CofactorCode::from_ascii_trimmed("MG").expect("MG");
    let rubisco_like = [Residue::K, Residue::D, Residue::E];
    assert!(
        resolve_credited_modified_acidic_atoms(&ModifiedAcidicDirectMetalInput {
            code: mg_code,
            chemistry: RawLigandChemistryDesc {
                donor_atom_count: 3,
                cys_donors: 0,
                his_asp_glu_donors: 3,
                min_dist_tenth_a: 21,
                flags: 0x04,
                reserved: 0,
            },
            direct_metal_atoms: &[0, 1, 2],
            direct_metal_atoms_complete: false,
            template_residues: &rubisco_like,
        })
        .is_empty()
    );
    assert!(
        resolve_credited_modified_acidic_atoms(&ModifiedAcidicDirectMetalInput {
            code: sf4_code,
            chemistry: RawLigandChemistryDesc {
                his_asp_glu_donors: 3,
                ..sf4_chem
            },
            direct_metal_atoms: &[0, 1, 2],
            direct_metal_atoms_complete: true,
            template_residues: &rubisco_like,
        })
        .is_empty()
    );
}
