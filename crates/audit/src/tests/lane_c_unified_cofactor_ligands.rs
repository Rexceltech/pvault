//! Unified factual cofactor & ligand model regression tests (`lane-c-unified-cofactor-ligands`,
//! `INV-C1`..`INV-C7`).

use super::super::*;
use super::fixtures::{
    KRAS_188, LigandContactSpec, TestBackboneGeometry, TestP3dChainSpec, TestP3dChainSpecExt,
    TestVaultHandle, assert_coherent, assert_has_code, assert_no_code, audit_fasta,
    build_synthetic_precomputed_3d, make_assembly_meta, make_lig_contact, mutate_ascii, parse_res,
    place_atom_with_cb, synthesize_compact_core_with_extended_tails, write_p3d_vault_with_ligands,
    write_stockholm_pvault,
};
use crate::AuditCheckStatus;
use crate::chain_eval::excised_active_site::{
    ExcisedActiveSiteEntry, ExcisedActiveSiteKind,
    detect_excised_metal_or_catalytic_sites_with_parent,
};
use crate::chain_eval::holo_propagate::{
    ExpPdbCofactorCensusSummary, ObservedHoloLigand, PdbHoloOccupancy, SiblingApoCorroboration,
    VettedCofactorContactsBuf, VettedPrimaryMetalAtomContactsBuf,
    upsert_cofactor_annotation_canonical,
};
use crate::chain_eval::strip_excised_cofactors_for_chain;
use crate::dto::{
    CofactorAnnotationDto, CofactorEvidenceTier, CofactorProvenance, FeSLigationSupport,
};
use crate::projection::AtomConstructProjection;
use crate::structural_model::{
    ChainStructuralModel, Domain3dModality, DomainResidueMap, DomainTopologySpan, ProjectedDomain3d,
};
use crate::surface_and_rescue::apply_vetted_cofactor_pocket_tags;
use pvault_core::types::{
    CofactorClass, CofactorCode, ConstructSpan1, FrameMask, LIGAND_FLAG_COORD_VALENCE_VERIFIED,
    LIGAND_FLAG_HAS_BACKBONE_DONOR, P3D_NO_ASSEMBLY_ENTRY, P3dLigandContactInput,
    RawLigandChemistryDesc, RawRefSeqSegment, StructureSource,
};
use pvault_query::service::VaultService;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use std::sync::Arc;

fn mk_lig(
    code: &[u8],
    donors: (u8, u8, u8),
    dist_tenth_a: u8,
    flags: u16,
    contacts: Vec<u16>,
) -> P3dLigandContactInput {
    make_lig_contact(LigandContactSpec {
        code: CofactorCode::from_ascii_const(code),
        donor_atom_count: donors.0,
        cys_donors: donors.1,
        his_asp_glu_donors: donors.2,
        min_dist_tenth_a: dist_tenth_a,
        flags,
        contact_positions: contacts,
    })
}

fn build_pv3dcof2_svc(
    sto: &str,
    chains_with_ligs: Vec<(P3dChainInput, Vec<P3dLigandContactInput>)>,
) -> TestVaultHandle {
    let tmp = tempfile::tempdir().expect("lane_c tempdir");
    let reader = write_stockholm_pvault(tmp.path(), "lane_c", sto).expect("write pv");
    let p3d =
        write_p3d_vault_with_ligands(tmp.path(), "lane_c", chains_with_ligs).expect("write p3d");
    TestVaultHandle {
        _tmp: tmp,
        service: VaultService::new(reader).with_structure_vault(p3d),
    }
}

fn build_pocket_chain(
    acc: &str,
    secondary: &str,
    seq: &str,
    res_angstroms: f32,
    cofactors: Vec<CofactorCode>,
    contacts: Vec<u16>,
    pocket_coords: &[(usize, [f32; 3])],
) -> P3dChainInput {
    let res = parse_res(seq);
    let mut atoms = synthesize_compact_core_with_extended_tails(&res, 0, res.len());
    for &(idx, cb) in pocket_coords {
        atoms[idx] = place_atom_with_cb(cb);
    }
    TestP3dChainSpec::new(acc, seq)
        .secondary(secondary)
        .resolution(res_angstroms)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms))
        .cofactors(cofactors, contacts)
        .build()
}

fn build_gtp_mg_disruption_fixture(seq: &str) -> TestVaultHandle {
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID GtpDisrupt\nP07437 {seq}\n//\n");
    let ch = build_pocket_chain(
        "8V2J_B",
        "P07437",
        seq,
        1.90,
        vec![
            CofactorCode::from_ascii_const(b"GTP"),
            CofactorCode::from_ascii_const(b"MG"),
        ],
        vec![10, 12, 14, 16, 17, 19],
        &[
            (10, [0.0, 0.0, 0.0]),
            (12, [3.0, 0.0, 0.0]),
            (14, [1.5, 3.0, 0.0]),
            (16, [2.0, 2.0, 2.5]),
            (17, [3.5, 2.0, 2.5]),
            (19, [4.5, 0.5, 1.5]),
        ],
    );
    let ligs = vec![
        mk_lig(b"GTP", (5, 0, 1), 27, 0, vec![10, 12, 14, 19]),
        mk_lig(
            b"MG",
            (2, 0, 1),
            21,
            LIGAND_FLAG_HAS_BACKBONE_DONOR,
            vec![16, 17],
        ),
    ];
    build_pv3dcof2_svc(&sto, vec![(ch, ligs)])
}

fn mk_cof_dto(
    label: &str,
    class: CofactorClass,
    tier: CofactorEvidenceTier,
    in_prim: bool,
    occ: Option<(u16, u16)>,
    chem: RawLigandChemistryDesc,
    cids: Vec<u32>,
) -> CofactorAnnotationDto {
    let mut dto = CofactorAnnotationDto {
        label: label.to_owned(),
        cofactor_class: class,
        tier,
        provenance: if tier == CofactorEvidenceTier::FamilyOrSequencePrior {
            CofactorProvenance::Motif1d
        } else {
            CofactorProvenance::PdbHolo
        },
        verified_3d: tier != CofactorEvidenceTier::FamilyOrSequencePrior,
        in_primary_template: in_prim,
        pdb_occupancy: None,
        donor_count: None,
        cys_donors: None,
        min_dist_a: None,
        binding_span: None,
        chain_ids: cids,
        pdb_holo_occupancy: occ.map(|(h, t)| PdbHoloOccupancy {
            holo_entries: h,
            total_entries: t,
        }),
        chemistry: chem,
        fe_s_ligation_support: FeSLigationSupport::VerifiedOrMotifSupported,
    };
    dto.sync_wire_facts();
    dto
}

// Real-world `8V2J_B`-like heteromeric primary holo PDB (`GTP + MG`): both `GTP` and `MG` surface
// with `verified_3d: true`, `pdb_holo`, `in_primary_template: true`, chemistry facts populated,
// zero demotion of `MG` to `motif_1d`, and zero `COFACTOR_CHECK_SKIPPED`.
#[test]
fn lane_c_8v2j_b_heteromeric_gtp_mg_both_surfaced_no_skip() {
    let seq = &KRAS_188[..80];
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID TubulinBeta\nP07437 {seq}\n//\n");
    let ch = build_pocket_chain(
        "8V2J_B",
        "P07437",
        seq,
        2.10,
        vec![
            CofactorCode::from_ascii_const(b"GTP"),
            CofactorCode::from_ascii_const(b"MG"),
        ],
        vec![10, 12, 16, 17],
        &[
            (10, [0.0, 0.0, 0.0]),
            (12, [3.0, 0.0, 0.0]),
            (16, [2.0, 2.5, 0.0]),
            (17, [3.5, 2.5, 1.0]),
        ],
    );
    let ligs = vec![
        mk_lig(b"GTP", (5, 0, 1), 27, 0, vec![10, 12]),
        mk_lig(
            b"MG",
            (2, 0, 1),
            21,
            LIGAND_FLAG_HAS_BACKBONE_DONOR,
            vec![16, 17],
        ),
    ];
    let tmp = tempfile::tempdir().expect("8v2j");
    let reader = write_stockholm_pvault(tmp.path(), "8v2j", &sto).expect("pv");
    let p_path = tmp.path().join("8v2j.p3d");
    let mut pw = StructureVaultWriter::new();
    let prep = StructureVaultWriter::prepare_chain_input(ch)
        .expect("prep")
        .with_ligand_contacts(ligs)
        .with_assembly_entry(make_assembly_meta(2, 2), P3D_NO_ASSEMBLY_ENTRY);
    pw.add_prepared_chain(prep).expect("add");
    pw.finish(&p_path).expect("finish");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p_path).expect("open")).expect("r"),
    );
    let svc = TestVaultHandle {
        _tmp: tmp,
        service: VaultService::new(reader).with_structure_vault(p3d),
    };
    let rep = audit_fasta(&svc, &format!(">P07437_8V2J_B\n{seq}"));
    assert_coherent(&rep, "8V2J_B");

    let gtp = rep.chains[0]
        .cofactors
        .iter()
        .find(|c| c.label == "GTP")
        .expect("8V2J_B GTP must not be dropped");
    assert_eq!(
        gtp.tier,
        CofactorEvidenceTier::CatalyticNucleotideOrSubstrate
    );
    assert_eq!(gtp.provenance, CofactorProvenance::PdbHolo);
    assert!(gtp.verified_3d && gtp.in_primary_template);
    assert_eq!(gtp.donor_count, Some(5));
    assert_eq!(gtp.min_dist_a, Some(2.7));
    let gtp_json = serde_json::to_string(gtp).expect("serialize gtp");
    assert!(
        gtp_json.contains("\"min_dist_a\":2.7,"),
        "min_dist_a must serialize cleanly to 1 decimal place without f32 tail: {gtp_json}"
    );

    let mg = rep.chains[0]
        .cofactors
        .iter()
        .find(|c| c.label == "MG")
        .expect("8V2J_B co-localized MG must surface");
    assert_eq!(mg.tier, CofactorEvidenceTier::ProstheticOrVettedMetal);
    assert_eq!(mg.provenance, CofactorProvenance::PdbHolo);
    assert!(mg.verified_3d && mg.in_primary_template);
    assert_eq!(mg.donor_count, Some(2));
    assert_eq!(mg.min_dist_a, Some(2.1));

    assert_no_code(
        &rep.all_diagnostics(),
        AuditSkippedCode::CofactorCheckSkipped,
        "8V2J_B",
    );
}

// Real-world `6FM1_A`-like phage `PurZ` (`ATP + DGP + MG`) and `1QF5_A`-like `PurA`
// (`IMP + GDP + MG`): all 3 ligands surface with `verified_3d: true`, `pdb_holo`,
// `in_primary_template: true`, zero silent drop of `DGP`/`GDP`, and zero `COFACTOR_CHECK_SKIPPED`.
#[test]
fn lane_c_6fm1_a_purz_and_1qf5_a_pura_all_three_ligands_surfaced() {
    let seq = &KRAS_188[..80];
    let cases: [(&str, &str, &[u8], &[u8]); 2] = [
        ("6FM1_A", "G3FFN6", b"ATP", b"DGP"),
        ("1QF5_A", "P0A7D4", b"IMP", b"GDP"),
    ];
    for (pdb_acc, uniprot, nuc1, nuc2) in cases {
        let sto = format!("# STOCKHOLM 1.0\n#=GF ID Fam_{pdb_acc}\n{uniprot} {seq}\n//\n");
        let ch = build_pocket_chain(
            pdb_acc,
            uniprot,
            seq,
            1.90,
            vec![
                CofactorCode::from_ascii_const(nuc1),
                CofactorCode::from_ascii_const(nuc2),
                CofactorCode::from_ascii_const(b"MG"),
            ],
            vec![10, 12, 14, 16, 17, 19],
            &[
                (10, [0.0, 0.0, 0.0]),
                (12, [3.0, 0.0, 0.0]),
                (14, [1.5, 3.0, 0.0]),
                (16, [2.0, 2.0, 2.5]),
                (17, [3.5, 2.0, 2.5]),
                (19, [4.5, 0.5, 1.5]),
            ],
        );
        let ligs = vec![
            mk_lig(nuc1, (5, 0, 1), 27, 0, vec![10, 12]),
            mk_lig(nuc2, (4, 0, 1), 28, 0, vec![14, 19]),
            mk_lig(
                b"MG",
                (2, 0, 1),
                21,
                LIGAND_FLAG_HAS_BACKBONE_DONOR,
                vec![16, 17],
            ),
        ];
        let svc = build_pv3dcof2_svc(&sto, vec![(ch, ligs)]);
        let rep = audit_fasta(&svc, &format!(">{pdb_acc}\n{seq}"));
        assert_coherent(&rep, pdb_acc);
        for code_bytes in [nuc1, nuc2] {
            let label = std::str::from_utf8(code_bytes).expect("utf8");
            let entry = rep.chains[0]
                .cofactors
                .iter()
                .find(|c| c.label == label)
                .unwrap_or_else(|| panic!("{pdb_acc}: {label} must not be silently dropped"));
            assert_eq!(
                entry.tier,
                CofactorEvidenceTier::CatalyticNucleotideOrSubstrate
            );
            assert_eq!(entry.provenance, CofactorProvenance::PdbHolo);
            assert!(entry.verified_3d && entry.in_primary_template);
        }
        let mg = rep.chains[0]
            .cofactors
            .iter()
            .find(|c| c.label == "MG")
            .unwrap_or_else(|| panic!("{pdb_acc}: MG must surface"));
        assert_eq!(mg.tier, CofactorEvidenceTier::ProstheticOrVettedMetal);
        assert_eq!(mg.provenance, CofactorProvenance::PdbHolo);
        assert!(mg.verified_3d && mg.in_primary_template);
        assert_no_code(
            &rep.all_diagnostics(),
            AuditSkippedCode::CofactorCheckSkipped,
            pdb_acc,
        );
    }
}

// `2FOU`-like primary holo PDB (`ZN` vetted 3-His + `B22` inhibitor + 1-donor `CU` crystal salt):
// `ZN` drives supplementation & metal mask; `B22` is `SmallMoleculeOrInhibitor`; 1-donor `CU` is
// `LowOccupancyOrUnvettedMetal` with zero hints and zero Cys-metal shielding leakage.
#[test]
fn lane_c_2fou_zn_b22_cu_transparent_tiering_and_cys_isolation() {
    let mut seq_b = KRAS_188.as_bytes()[..70].to_vec();
    for b in &mut seq_b {
        if *b == b'C' {
            *b = b'A';
        }
    }
    (seq_b[20], seq_b[24], seq_b[30], seq_b[50]) = (b'H', b'H', b'H', b'C');
    let seq = String::from_utf8(seq_b).expect("utf8");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID Cah2Fam\nP00918 {seq}\n//\n");
    let ch = build_pocket_chain(
        "2FOU_A",
        "P00918",
        &seq,
        1.50,
        vec![
            CofactorCode::from_ascii_const(b"ZN"),
            CofactorCode::from_ascii_const(b"B22"),
            CofactorCode::from_ascii_const(b"CU"),
        ],
        vec![4, 20, 22, 24, 30, 32, 50],
        &[
            (20, [0.0, 0.0, 0.0]),
            (24, [2.5, 0.0, 0.0]),
            (30, [1.2, 2.2, 0.0]),
            (4, [15.0, 0.0, 0.0]),
            (22, [17.0, 0.5, 0.0]),
            (32, [16.0, 2.0, 0.0]),
            (50, [35.0, 0.0, 0.0]),
        ],
    );
    let ligs = vec![
        mk_lig(
            b"ZN",
            (3, 0, 3),
            20,
            LIGAND_FLAG_COORD_VALENCE_VERIFIED,
            vec![20, 24, 30],
        ),
        mk_lig(b"B22", (4, 0, 1), 25, 0, vec![4, 22, 32]),
        mk_lig(b"CU", (1, 1, 0), 23, 0, vec![50]),
    ];
    let svc = build_pv3dcof2_svc(&sto, vec![(ch, ligs)]);
    let rep = audit_fasta(&svc, &format!(">CAH2_2FOU\n{seq}"));
    assert_coherent(&rep, "2FOU");

    let cofs = &rep.chains[0].cofactors;
    let zn = cofs.iter().find(|c| c.label == "ZN").expect("ZN");
    assert_eq!(zn.tier, CofactorEvidenceTier::ProstheticOrVettedMetal);
    assert!(zn.in_primary_template && zn.verified_3d);
    assert_eq!(zn.donor_count, Some(3));

    let b22 = cofs.iter().find(|c| c.label == "B22").expect("B22");
    assert_eq!(b22.tier, CofactorEvidenceTier::SmallMoleculeOrInhibitor);
    assert!(b22.in_primary_template && b22.verified_3d);

    let cu = cofs.iter().find(|c| c.label == "CU").expect("CU");
    assert_eq!(cu.tier, CofactorEvidenceTier::LowOccupancyOrUnvettedMetal);
    assert!(cu.in_primary_template && cu.verified_3d);
    assert_eq!(cu.donor_count, Some(1));
    assert_eq!(cu.cys_donors, Some(1));
    assert_eq!(cu.min_dist_a, Some(2.3));

    let hint = rep
        .observations
        .iter()
        .find(|o| o.code == AuditObservationCode::CofactorSupplementationHint)
        .expect("ZN supplementation hint");
    assert!(hint.message.contains("ZN"));
    assert!(!hint.message.contains("CU") && !hint.message.contains("B22"));

    let surf = rep.chains[0].surface_audit.as_ref().expect("surface_audit");
    assert!(
        !surf
            .metal_coordinated_residues
            .iter()
            .any(|p| p.get() == 51),
        "1-donor CU salt must never mask free Cys51: {:?}",
        surf.metal_coordinated_residues
    );
}

struct LowOccFixtureCase {
    tag: &'static str,
    acc: &'static str,
    code_bytes: &'static [u8],
    donors: (u8, u8, u8),
    flags: u16,
}

// `1N5U`-like low-occupancy carrier `HEM` (`1/10`) & `LYSC`-like low-occupancy additive `ATP`
// (`1/10`): surfaced factually as `LowOccupancyOrUnvettedMetal` with `"1/10"`, zero hints, and
// identical monomer & multimer `COFACTOR_CHECK_SKIPPED`.
#[test]
fn lane_c_low_occupancy_1n5u_hem_and_lysc_atp_monomer_multimer_parity() {
    let mut seq_b = KRAS_188.as_bytes()[..65].to_vec();
    seq_b[20] = b'H';
    let seq = String::from_utf8(seq_b).expect("utf8");

    let cases = [
        LowOccFixtureCase {
            tag: "1N5U_HEM",
            acc: "P02768",
            code_bytes: b"HEM",
            donors: (4, 0, 1),
            flags: LIGAND_FLAG_COORD_VALENCE_VERIFIED,
        },
        LowOccFixtureCase {
            tag: "LYSC_ATP",
            acc: "P00698",
            code_bytes: b"ATP",
            donors: (5, 0, 1),
            flags: 0,
        },
    ];
    for c in cases {
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID Fam_{}\n{} {seq}\n//\n",
            c.tag, c.acc
        );
        let mut chains_with_ligs = Vec::new();
        let holo_ch = build_pocket_chain(
            "1HOL_A",
            c.acc,
            &seq,
            1.40,
            vec![CofactorCode::from_ascii_const(c.code_bytes)],
            vec![18, 20, 22, 24],
            &[
                (18, [0.0, 0.0, 0.0]),
                (20, [2.5, 0.0, 0.0]),
                (22, [1.2, 2.2, 0.0]),
                (24, [3.2, 2.0, 0.5]),
            ],
        );
        chains_with_ligs.push((
            holo_ch,
            vec![mk_lig(
                c.code_bytes,
                c.donors,
                24,
                c.flags,
                vec![18, 20, 22, 24],
            )],
        ));
        for i in 1..12u8 {
            let apo = build_pocket_chain(
                &format!("2A{i:02}_A"),
                c.acc,
                &seq,
                1.80,
                Vec::new(),
                Vec::new(),
                &[],
            );
            chains_with_ligs.push((apo, Vec::new()));
        }
        let svc = build_pv3dcof2_svc(&sto, chains_with_ligs);
        let code_str = std::str::from_utf8(c.code_bytes).expect("utf8");

        for (mode, fasta) in [
            ("monomer", format!(">{}\n{seq}", c.tag)),
            (
                "multimer",
                format!(">{}_A\n{seq}\n>{}_B\n{seq}", c.tag, c.tag),
            ),
        ] {
            let rep = audit_fasta(&svc, &fasta);
            assert_coherent(&rep, &format!("{}_{mode}", c.tag));
            let cf = rep.chains[0]
                .cofactors
                .iter()
                .find(|x| x.label == code_str)
                .unwrap_or_else(|| panic!("{} ({mode}): {code_str} must surface", c.tag));
            assert_eq!(cf.tier, CofactorEvidenceTier::LowOccupancyOrUnvettedMetal);
            assert!(cf.in_primary_template && cf.verified_3d);
            assert_eq!(cf.pdb_occupancy.as_deref(), Some("1/12"));
            assert!(!rep.has_observation_code(AuditObservationCode::CofactorSupplementationHint));
            assert!(!rep.has_observation_code(AuditObservationCode::CofactorSubstrateNote));
            assert!(!rep.has_observation_code(AuditObservationCode::CofactorBufferStabilityHint));
            assert_has_code(
                &rep.all_diagnostics(),
                AuditSkippedCode::CofactorCheckSkipped,
                &format!("{}_{mode}", c.tag),
            );
            // INV-W16-COFACTOR-SKIP-HOLO-HONESTY-1: experimental holo crystal with surfaced
            // `pdb_holo` low-occupancy/unvetted ligand maps `cofactors_and_metals` to `Partial`
            // (never `"apo"` and never `NotEvaluated`).
            assert_eq!(
                rep.audit_checks.cofactors_and_metals,
                AuditCheckStatus::Partial
            );
        }
    }
}

// Monotonicity & standalone `MG` burial guard (`INV-C3`): mutating sole catalytic `MG` alkaline
// donor demotes `MG` to `LowOccupancyOrUnvettedMetal`, and unburied 2-donor standalone `MG` stays
// `LowOccupancyOrUnvettedMetal`.
#[test]
fn lane_c_mg_donor_monotonicity_and_unburied_standalone_mg() {
    let seq = &KRAS_188[..80];
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID MgMono\nP01116 {seq}\n//\n");

    let ch_co = build_pocket_chain(
        "5VQ2_A",
        "P01116",
        seq,
        1.70,
        vec![
            CofactorCode::from_ascii_const(b"GTP"),
            CofactorCode::from_ascii_const(b"MG"),
        ],
        vec![10, 12, 16],
        &[
            (10, [0.0, 0.0, 0.0]),
            (12, [3.0, 0.0, 0.0]),
            (16, [2.0, 2.5, 0.0]),
        ],
    );
    let ligs_co = vec![
        mk_lig(b"GTP", (4, 0, 1), 27, 0, vec![10, 12]),
        mk_lig(b"MG", (1, 0, 1), 21, 0, vec![16]),
    ];
    let svc_co = build_pv3dcof2_svc(&sto, vec![(ch_co, ligs_co)]);
    let wt_rep = audit_fasta(&svc_co, &format!(">WT\n{seq}"));
    let wt_mg = wt_rep.chains[0]
        .cofactors
        .iter()
        .find(|c| c.label == "MG")
        .expect("WT MG");
    assert_eq!(wt_mg.tier, CofactorEvidenceTier::ProstheticOrVettedMetal);

    let mut_seq = mutate_ascii(seq, &[(16, b'A')]);
    let mut_rep = audit_fasta(&svc_co, &format!(">S17A\n{mut_seq}"));
    assert!(
        !mut_rep.chains[0]
            .cofactors
            .iter()
            .any(|c| c.label == "MG" && c.tier.is_biological_cofactor()),
        "Mutating sole catalytic MG alkaline donor S17A must remove MG from biological tiers: {:?}",
        mut_rep.chains[0].cofactors
    );
    assert!(
        mut_rep.has_conflict_code(AuditConflictCode::ExcisedMetalOrCatalyticSite)
            || mut_rep.chains[0]
                .cofactors
                .iter()
                .any(|c| c.label == "MG"
                    && c.tier == CofactorEvidenceTier::LowOccupancyOrUnvettedMetal),
        "Mutating sole catalytic MG donor must either flag EXCISED_METAL_OR_CATALYTIC_SITE or demote MG"
    );

    let mut standalone_seq = seq.as_bytes().to_vec();
    (standalone_seq[15], standalone_seq[16]) = (b'D', b'E');
    let standalone_s = String::from_utf8(standalone_seq).expect("utf8");
    let sto_st = format!("# STOCKHOLM 1.0\n#=GF ID MgSolo\nQ9SOLO {standalone_s}\n//\n");
    let ch_st = build_pocket_chain(
        "6SOL_A",
        "Q9SOLO",
        &standalone_s,
        1.70,
        vec![CofactorCode::from_ascii_const(b"MG")],
        vec![15, 16],
        &[(15, [80.0, 0.0, 0.0]), (16, [83.0, 0.0, 0.0])],
    );
    let ligs_st = vec![mk_lig(b"MG", (2, 0, 2), 21, 0, vec![15, 16])];
    let svc_st = build_pv3dcof2_svc(&sto_st, vec![(ch_st, ligs_st)]);
    let rep_st = audit_fasta(&svc_st, &format!(">SOLO_MG\n{standalone_s}"));
    let solo_mg = rep_st.chains[0]
        .cofactors
        .iter()
        .find(|c| c.label == "MG")
        .expect("standalone unburied MG surfaces transparently");
    assert_eq!(
        solo_mg.tier,
        CofactorEvidenceTier::LowOccupancyOrUnvettedMetal
    );
}

// Template-side `LIGAND_CONTACT_DISRUPTED` (`INV-C6`) Rule A monotonicity & ledger coherence.
#[test]
fn lane_c_ligand_contact_disrupted_rule_a_monotonicity_and_ledger() {
    let seq = &KRAS_188[..80];
    // Use a GTP-only primary template so no Source-A metal excision co-fires Conflict, isolating
    // `LIGAND_CONTACT_DISRUPTED` -> `COFACTOR_CHECK_SKIPPED` suppression -> `Observation`.
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID GtpOnlyDisrupt\nP07437 {seq}\n//\n");
    let ch = build_pocket_chain(
        "8V2J_B",
        "P07437",
        seq,
        1.90,
        vec![CofactorCode::from_ascii_const(b"GTP")],
        vec![10, 12, 14, 19],
        &[
            (10, [0.0, 0.0, 0.0]),
            (12, [3.0, 0.0, 0.0]),
            (14, [1.5, 3.0, 0.0]),
            (19, [4.5, 0.5, 1.5]),
        ],
    );
    let svc = build_pv3dcof2_svc(
        &sto,
        vec![(
            ch,
            vec![mk_lig(b"GTP", (5, 0, 1), 27, 0, vec![10, 12, 14, 19])],
        )],
    );

    let rep_wt = audit_fasta(&svc, &format!(">WT\n{seq}"));
    assert_no_code(
        &rep_wt.all_diagnostics(),
        AuditObservationCode::LigandContactDisrupted,
        "wt",
    );

    let rule_a_seq = mutate_ascii(seq, &[(10, b'W'), (12, b'W')]);
    let rep_a = audit_fasta(&svc, &format!(">RULE_A\n{rule_a_seq}"));
    assert_coherent(&rep_a, "rule_a");
    assert_has_code(
        &rep_a.all_diagnostics(),
        AuditObservationCode::LigandContactDisrupted,
        "rule_a",
    );
    assert_no_code(
        &rep_a.all_diagnostics(),
        AuditSkippedCode::CofactorCheckSkipped,
        "rule_a",
    );
    assert_eq!(
        rep_a.audit_checks.cofactors_and_metals,
        AuditCheckStatus::Observation
    );

    let rule_a_distal = mutate_ascii(&rule_a_seq, &[(65, b'A'), (67, b'A'), (69, b'A')]);
    let rep_a_distal = audit_fasta(&svc, &format!(">RULE_A_DISTAL\n{rule_a_distal}"));
    assert_has_code(
        &rep_a_distal.all_diagnostics(),
        AuditObservationCode::LigandContactDisrupted,
        "rule_a_distal",
    );
}

// Template-side `LIGAND_CONTACT_DISRUPTED` (`INV-C6`) Rule B explicit parent-anchored point
// mutation sensitivity, tag invariance, unanchored ortholog safety, and mismatched-parent guard.
#[test]
fn lane_c_ligand_contact_disrupted_rule_b_parent_anchor_and_wt_guards() {
    let seq = &KRAS_188[..80];
    let svc = build_gtp_mg_disruption_fixture(seq);
    let single_pt = mutate_ascii(seq, &[(10, b'W')]);

    // Unanchored 97%-ID ortholog (1/4 GTP contacts changed = 75% exact): ZERO FP.
    let rep_unanchored = audit_fasta(&svc, &format!(">ORTHO_97\n{single_pt}"));
    assert_no_code(
        &rep_unanchored.all_diagnostics(),
        AuditObservationCode::LigandContactDisrupted,
        "unanchored_97",
    );

    // Explicit parent-anchored user point mutation at GTP contact fires Rule B.
    let user_mut_fasta = format!(">USER_MUT\n{single_pt}");
    let mut q_rule_b = ConstructAuditQuery::new(&user_mut_fasta);
    q_rule_b.parent = Some(seq);
    let rep_b = svc.audit_construct(&q_rule_b).expect("rule_b");
    assert_has_code(
        &rep_b.all_diagnostics(),
        AuditObservationCode::LigandContactDisrupted,
        "rule_b",
    );

    // N-terminal His6-TEV tag on intact WT stays silent; tag + contact point mutation fires Rule B.
    let tagged_wt_fasta = format!(">TAGGED_WT\nMGSSHHHHHHSSGENLYFQG{seq}");
    let mut q_tagged_wt = ConstructAuditQuery::new(&tagged_wt_fasta);
    q_tagged_wt.parent = Some(seq);
    let rep_tagged_wt = svc.audit_construct(&q_tagged_wt).expect("tagged_wt");
    assert_no_code(
        &rep_tagged_wt.all_diagnostics(),
        AuditObservationCode::LigandContactDisrupted,
        "tagged_wt",
    );

    let tagged_mut_fasta = format!(">TAGGED_MUT\nMGSSHHHHHHSSGENLYFQG{single_pt}");
    let mut q_tagged_mut = ConstructAuditQuery::new(&tagged_mut_fasta);
    q_tagged_mut.parent = Some(seq);
    let rep_tagged_mut = svc.audit_construct(&q_tagged_mut).expect("tagged_mut");
    assert_has_code(
        &rep_tagged_mut.all_diagnostics(),
        AuditObservationCode::LigandContactDisrupted,
        "tagged_mut",
    );

    // Mismatched/unrelated explicit parent (`parent_cov.pct_id_1d < 85%`): Rule B abstains.
    let unrelated_parent = "M".repeat(seq.len());
    let bad_parent_fasta = format!(">MISMATCH_PARENT\n{single_pt}");
    let mut q_bad_parent = ConstructAuditQuery::new(&bad_parent_fasta);
    q_bad_parent.parent = Some(&unrelated_parent);
    let rep_bad_parent = svc.audit_construct(&q_bad_parent).expect("bad_parent");
    assert_no_code(
        &rep_bad_parent.all_diagnostics(),
        AuditObservationCode::LigandContactDisrupted,
        "mismatched_parent",
    );
}

// Chimeric `ref_segments` scoping excludes fusion-partner `GTP` from `LIGAND_CONTACT_DISRUPTED`.
#[test]
fn lane_c_source_c_chimera_ref_segments_scoping() {
    let target_dom = &KRAS_188[..60];
    let partner_dom = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGST";
    let full_chimera = format!("{target_dom}{partner_dom}");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID ChimFam\nP11111 {target_dom}\n//\n");

    let ch = build_pocket_chain(
        "9CHM_A",
        "P11111",
        &full_chimera,
        1.90,
        vec![CofactorCode::from_ascii_const(b"GTP")],
        vec![70, 72, 74],
        &[
            (70, [0.0, 0.0, 0.0]),
            (72, [3.0, 0.0, 0.0]),
            (74, [1.5, 2.5, 0.0]),
        ],
    );
    let mut acc_t = [0u8; 16];
    acc_t[..6].copy_from_slice(b"P11111");
    let mut acc_p = [0u8; 16];
    acc_p[..6].copy_from_slice(b"P22222");
    let segs = vec![
        RawRefSeqSegment {
            ref_accession: acc_t,
            chain_atom_start: 0,
            chain_atom_end: 60,
            ref_start_1based: 1,
            ref_end_1based: 60,
            flags: 1,
            reserved: [0; 7],
        },
        RawRefSeqSegment {
            ref_accession: acc_p,
            chain_atom_start: 60,
            chain_atom_end: 120,
            ref_start_1based: 1,
            ref_end_1based: 60,
            flags: 0,
            reserved: [0; 7],
        },
    ];
    let tmp = tempfile::tempdir().expect("chim");
    let reader = write_stockholm_pvault(tmp.path(), "chim", &sto).expect("pv");
    let p_path = tmp.path().join("chim.p3d");
    let mut pw = StructureVaultWriter::new();
    let prep = StructureVaultWriter::prepare_chain_input(ch)
        .expect("prep")
        .with_ligand_contacts(vec![mk_lig(b"GTP", (4, 0, 1), 27, 0, vec![70, 72, 74])])
        .with_ref_segments(segs);
    pw.add_prepared_chain(prep).expect("add");
    pw.finish(&p_path).expect("finish");
    let p3d_r = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p_path).expect("open")).expect("r"),
    );
    let svc = TestVaultHandle {
        _tmp: tmp,
        service: VaultService::new(reader).with_structure_vault(p3d_r),
    };
    let rep = audit_fasta(&svc, &format!(">TARGET_ONLY\n{target_dom}"));
    assert_no_code(
        &rep.all_diagnostics(),
        AuditObservationCode::LigandContactDisrupted,
        "chimera_partner_gtp_excluded",
    );
}

// Intact backbone-only P-loop `MG` on a 90%-ID ortholog emits zero `LIGAND_CONTACT_DISRUPTED`.
#[test]
fn lane_c_source_c_backbone_only_ploop_mg_ortholog_wt_safe() {
    let mut seq_b = KRAS_188.as_bytes()[..60].to_vec();
    (seq_b[15], seq_b[16]) = (b'G', b'G');
    let tpl_s = String::from_utf8(seq_b).expect("utf8");
    let ortho_s = mutate_ascii(
        &tpl_s,
        &[
            (40, b'A'),
            (41, b'A'),
            (42, b'A'),
            (43, b'A'),
            (44, b'A'),
            (45, b'A'),
        ],
    );
    let dir2 = tempfile::tempdir().expect("bb_mg");
    let ch_bb = build_pocket_chain(
        "7BBM_A",
        "Q9BBMG",
        &tpl_s,
        1.80,
        vec![
            CofactorCode::from_ascii_const(b"GTP"),
            CofactorCode::from_ascii_const(b"MG"),
        ],
        vec![10, 12, 15, 16],
        &[
            (10, [0.0, 0.0, 0.0]),
            (12, [3.0, 0.0, 0.0]),
            (15, [2.0, 2.0, 0.0]),
            (16, [3.5, 2.0, 0.0]),
        ],
    );
    let p3d_reader = write_p3d_vault_with_ligands(
        dir2.path(),
        "bb",
        vec![(
            ch_bb,
            vec![
                mk_lig(b"GTP", (4, 0, 1), 27, 0, vec![10, 12]),
                mk_lig(
                    b"MG",
                    (2, 0, 0),
                    21,
                    LIGAND_FLAG_HAS_BACKBONE_DONOR,
                    vec![15, 16],
                ),
            ],
        )],
    )
    .expect("p3d");
    let tpl_res = parse_res(&tpl_s);
    let mut atoms = synthesize_compact_core_with_extended_tails(&tpl_res, 0, tpl_res.len());
    for (idx, cb) in [
        (10, [0.0, 0.0, 0.0]),
        (12, [3.0, 0.0, 0.0]),
        (15, [2.0, 2.0, 0.0]),
        (16, [3.5, 2.0, 0.0]),
    ] {
        atoms[idx] = place_atom_with_cb(cb);
    }
    let mut p3d = build_synthetic_precomputed_3d(&tpl_res, atoms, None);
    p3d.resolved_3d.structure_source = Some(StructureSource::WwPdb);
    p3d.resolved_3d.primary_accession = Some("7BBM_A".to_owned());
    p3d.resolved_3d.bound_cofactors = vec![
        CofactorCode::from_ascii_const(b"GTP"),
        CofactorCode::from_ascii_const(b"MG"),
    ];
    p3d.resolved_3d.cofactor_contact_positions = vec![10, 12, 15, 16];
    let q_res = parse_res(&ortho_s);
    let proj = AtomConstructProjection::build(&p3d, &q_res);
    let hits = detect_excised_metal_or_catalytic_sites_with_parent(
        Some(p3d_reader.as_ref()),
        &p3d,
        &proj,
        &q_res,
        None,
        None,
    );
    assert!(
        !hits
            .iter()
            .any(|h| h.kind == ExcisedActiveSiteKind::CatalyticLigandContact),
        "Intact backbone-only P-loop MG ortholog must not emit LIGAND_CONTACT_DISRUPTED: {hits:?}"
    );
}

// `INV-C4`: `strip_excised_cofactors_for_chain` clears `cofactor_pocket_mask` even when `B22`
// (`SmallMoleculeOrInhibitor`) or `CU` (`LowOccupancyOrUnvettedMetal`) remain on the chain.
#[test]
fn lane_c_strip_excised_clears_pocket_mask_when_only_transparent_ligands_remain() {
    let mut cofs = vec![
        mk_cof_dto(
            "ZN",
            CofactorClass::ProstheticMetalOrRedox,
            CofactorEvidenceTier::ProstheticOrVettedMetal,
            true,
            None,
            RawLigandChemistryDesc::UNKNOWN,
            Vec::new(),
        ),
        mk_cof_dto(
            "B22",
            CofactorClass::SmallMoleculeLigandOrInhibitor,
            CofactorEvidenceTier::SmallMoleculeOrInhibitor,
            true,
            None,
            RawLigandChemistryDesc::UNKNOWN,
            Vec::new(),
        ),
        mk_cof_dto(
            "CU",
            CofactorClass::ProstheticMetalOrRedox,
            CofactorEvidenceTier::LowOccupancyOrUnvettedMetal,
            true,
            None,
            RawLigandChemistryDesc::UNKNOWN,
            Vec::new(),
        ),
    ];
    let mut model = ChainStructuralModel {
        verified_3d_cofactors: vec![CofactorCode::from_ascii_const(b"ZN")],
        cofactor_pocket_mask: FrameMask::from_vec(vec![true; 50]),
        excised_active_sites: vec![ExcisedActiveSiteEntry {
            kind: ExcisedActiveSiteKind::HoloMetalSite,
            template_accession: "2FOU_A".to_owned(),
            site_label: "ZN".to_owned(),
            retained_donors: 0,
            total_donors: 3,
            spans: Vec::new(),
        }],
        ..ChainStructuralModel::default()
    };
    let cleared = strip_excised_cofactors_for_chain(&mut cofs, &mut model);
    assert!(cleared);
    assert!(
        model
            .cofactor_pocket_mask
            .as_bool_slice()
            .iter()
            .all(|&b| !b)
    );
    assert!(!cofs.iter().any(|c| c.label == "ZN"));
    assert!(cofs.iter().any(|c| c.label == "B22"));
    assert!(cofs.iter().any(|c| c.label == "CU"));
}

// `INV-C4`: `apply_vetted_cofactor_pocket_tags` NEVER leaks `SmallMoleculeOrInhibitor` (`B22`)
// or `LowOccupancyOrUnvettedMetal` (`CU`) into `PerResidue3dSiteTrack::cofactor_ccd`.
#[test]
fn lane_c_apply_vetted_cofactor_pocket_tags_blocks_non_vetted_tiers() {
    let seq = &KRAS_188[..50];
    let dir = tempfile::tempdir().expect("site_track");
    let ch = build_pocket_chain(
        "2FOU_T",
        "P00918",
        seq,
        1.50,
        vec![
            CofactorCode::from_ascii_const(b"B22"),
            CofactorCode::from_ascii_const(b"CU"),
        ],
        vec![5, 10, 20],
        &[
            (5, [0.0, 0.0, 0.0]),
            (10, [2.0, 0.0, 0.0]),
            (20, [20.0, 0.0, 0.0]),
        ],
    );
    let reader = write_p3d_vault_with_ligands(
        dir.path(),
        "track",
        vec![(
            ch,
            vec![
                mk_lig(b"B22", (4, 0, 1), 25, 0, vec![5, 10]),
                mk_lig(b"CU", (1, 0, 1), 23, 0, vec![20]),
            ],
        )],
    )
    .expect("p3d");
    let q_res = parse_res(seq);
    let atoms = synthesize_compact_core_with_extended_tails(&q_res, 0, q_res.len());
    let mut p3d_raw = build_synthetic_precomputed_3d(&q_res, atoms, None);
    p3d_raw.resolved_3d.structure_source = Some(StructureSource::WwPdb);
    p3d_raw.resolved_3d.primary_accession = Some("2FOU_T".to_owned());
    let p3d = Arc::new(p3d_raw);
    let proj = AtomConstructProjection::build(&p3d, &q_res);
    let dom = ProjectedDomain3d {
        topology: DomainTopologySpan::Contiguous(
            ConstructSpan1::from_raw_1based(1, u16::try_from(q_res.len()).expect("len"))
                .expect("span"),
        ),
        residue_map: DomainResidueMap::identity(q_res.len()),
        modality: Domain3dModality::classify(&p3d, false),
        template: p3d,
        projection: proj,
        vetted_cofactor_contacts: VettedCofactorContactsBuf::default(),
        vetted_metal_atom_contacts: VettedPrimaryMetalAtomContactsBuf::default(),
        verified_cofactor_spans: vec![
            ObservedHoloLigand {
                code: CofactorCode::from_ascii_const(b"B22"),
                tier: CofactorEvidenceTier::SmallMoleculeOrInhibitor,
                in_primary_template: true,
                binding_span: None,
                pdb_holo_occupancy: None,
                chemistry: RawLigandChemistryDesc::UNKNOWN,
            },
            ObservedHoloLigand {
                code: CofactorCode::from_ascii_const(b"CU"),
                tier: CofactorEvidenceTier::LowOccupancyOrUnvettedMetal,
                in_primary_template: true,
                binding_span: None,
                pdb_holo_occupancy: None,
                chemistry: RawLigandChemistryDesc::UNKNOWN,
            },
        ],
        direct_fes_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse: Vec::new(),
        sibling_apo_corroboration: SiblingApoCorroboration::None,
        exp_pdb_cofactor_census: ExpPdbCofactorCensusSummary::default(),
    };
    let mut track = pvault_core::epistasis::PerResidue3dSiteTrack::empty(q_res.len());
    let mut best_rank = vec![None; q_res.len()];
    apply_vetted_cofactor_pocket_tags(Some(&reader), &dom, &[], &mut best_rank, &mut track);
    assert!(
        track.entries.iter().all(|e| e.cofactor_ccd.is_none()),
        "Non-vetted tiers must never leak into PerResidue3dSiteTrack"
    );
}

// `INV-C5` algebraic semilattice laws: commutativity, associativity across all 6 permutations of
// mixed (`UNKNOWN` + `LowOccupancyOrUnvettedMetal` + vetted) triples, idempotence, and zero
// lower-tier chemistry/occupancy/`in_primary_template` leakage.
#[test]
fn lane_c_inv_c5_semilattice_algebra_laws() {
    let fold_all = |items: &[CofactorAnnotationDto]| -> Vec<CofactorAnnotationDto> {
        let mut acc = Vec::new();
        for item in items {
            upsert_cofactor_annotation_canonical(&mut acc, item.clone());
        }
        acc
    };

    let vetted_unknown = mk_cof_dto(
        "ZN",
        CofactorClass::ProstheticMetalOrRedox,
        CofactorEvidenceTier::ProstheticOrVettedMetal,
        false,
        Some((4, 5)),
        RawLigandChemistryDesc::UNKNOWN,
        vec![1],
    );
    let unvetted_salt = mk_cof_dto(
        "ZN",
        CofactorClass::ProstheticMetalOrRedox,
        CofactorEvidenceTier::LowOccupancyOrUnvettedMetal,
        true,
        Some((1, 10)),
        RawLigandChemistryDesc {
            donor_atom_count: 1,
            cys_donors: 1,
            his_asp_glu_donors: 0,
            min_dist_tenth_a: 21,
            flags: 0,
            reserved: 0,
        },
        vec![2],
    );
    let vetted_3his = mk_cof_dto(
        "ZN",
        CofactorClass::ProstheticMetalOrRedox,
        CofactorEvidenceTier::ProstheticOrVettedMetal,
        true,
        Some((3, 4)),
        RawLigandChemistryDesc {
            donor_atom_count: 3,
            cys_donors: 0,
            his_asp_glu_donors: 3,
            min_dist_tenth_a: 20,
            flags: LIGAND_FLAG_COORD_VALENCE_VERIFIED,
            reserved: 0,
        },
        vec![3],
    );

    let perms = [
        [&vetted_unknown, &unvetted_salt, &vetted_3his],
        [&vetted_unknown, &vetted_3his, &unvetted_salt],
        [&unvetted_salt, &vetted_unknown, &vetted_3his],
        [&unvetted_salt, &vetted_3his, &vetted_unknown],
        [&vetted_3his, &vetted_unknown, &unvetted_salt],
        [&vetted_3his, &unvetted_salt, &vetted_unknown],
    ];
    let baseline = fold_all(&[
        vetted_unknown.clone(),
        unvetted_salt.clone(),
        vetted_3his.clone(),
    ]);
    assert_eq!(baseline.len(), 1);
    let win = &baseline[0];
    assert_eq!(win.tier, CofactorEvidenceTier::ProstheticOrVettedMetal);
    assert_eq!(win.donor_count, Some(3));
    assert_eq!(win.cys_donors, Some(0));
    assert!(win.cys_donors.unwrap_or(0) <= win.donor_count.unwrap_or(0));
    assert_eq!(win.chain_ids, vec![1, 2, 3]);
    for p in perms {
        let out = fold_all(&[p[0].clone(), p[1].clone(), p[2].clone()]);
        assert_eq!(out, baseline, "INV-C5 join must be permutation-invariant");
    }

    let ab = fold_all(&[vetted_unknown.clone(), unvetted_salt.clone()]);
    let ba = fold_all(&[unvetted_salt, vetted_unknown]);
    assert_eq!(
        ab, ba,
        "INV-C5 commutativity on vetted_unknown vs unvetted_salt"
    );
    assert_eq!(ab.len(), 1);
    assert_eq!(ab[0].tier, CofactorEvidenceTier::ProstheticOrVettedMetal);
    assert!(!ab[0].in_primary_template);
    assert_eq!(ab[0].donor_count, None);
    assert_eq!(ab[0].pdb_occupancy.as_deref(), Some("4/5"));

    let idem = fold_all(&[vetted_3his.clone(), vetted_3his.clone()]);
    assert_eq!(idem, vec![vetted_3his]);
}

// `INV-C2` Stage-3 sibling contract: primary apo crystal recovers vetted `ZN` from sibling with
// `in_primary_template: false`, while sibling `B22` and 1-donor `CU` never materialize.
#[test]
fn lane_c_stage3_sibling_recovery_in_primary_false_and_no_non_vetted_leak() {
    let mut seq_b = KRAS_188.as_bytes()[..65].to_vec();
    (seq_b[20], seq_b[24], seq_b[30]) = (b'H', b'H', b'H');
    let seq = String::from_utf8(seq_b).expect("utf8");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID SibFam\nQ9SIB1 {seq}\n//\n");
    let primary_apo =
        build_pocket_chain("1APO_A", "Q9SIB1", &seq, 1.20, Vec::new(), Vec::new(), &[]);
    let mk_sib = |acc: &str| {
        let ch = build_pocket_chain(
            acc,
            "Q9SIB1",
            &seq,
            2.10,
            vec![
                CofactorCode::from_ascii_const(b"ZN"),
                CofactorCode::from_ascii_const(b"B22"),
                CofactorCode::from_ascii_const(b"CU"),
            ],
            vec![4, 20, 24, 30, 50],
            &[
                (20, [0.0, 0.0, 0.0]),
                (24, [2.5, 0.0, 0.0]),
                (30, [1.2, 2.2, 0.0]),
                (4, [15.0, 0.0, 0.0]),
                (50, [30.0, 0.0, 0.0]),
            ],
        );
        let ligs = vec![
            mk_lig(
                b"ZN",
                (3, 0, 3),
                20,
                LIGAND_FLAG_COORD_VALENCE_VERIFIED,
                vec![20, 24, 30],
            ),
            mk_lig(b"B22", (4, 0, 1), 25, 0, vec![4]),
            mk_lig(b"CU", (1, 0, 1), 23, 0, vec![50]),
        ];
        (ch, ligs)
    };
    let svc_sib = build_pv3dcof2_svc(
        &sto,
        vec![
            (primary_apo, Vec::new()),
            mk_sib("2HOL_A"),
            mk_sib("3HOL_A"),
        ],
    );
    let rep_sib = audit_fasta(&svc_sib, &format!(">SIB_TEST\n{seq}"));
    assert_coherent(&rep_sib, "stage3_sibling");
    let sib_zn = rep_sib.chains[0]
        .cofactors
        .iter()
        .find(|c| c.label == "ZN")
        .expect("Stage-3 sibling must recover vetted ZN");
    assert_eq!(sib_zn.tier, CofactorEvidenceTier::ProstheticOrVettedMetal);
    assert!(
        !sib_zn.in_primary_template,
        "Stage-3 sibling-recovered ZN must carry in_primary_template == false"
    );
    assert!(
        !rep_sib.chains[0]
            .cofactors
            .iter()
            .any(|c| c.label == "B22" || c.label == "CU"),
        "Stage-3 sibling must NEVER leak B22 or unvetted CU into primary chain: {:?}",
        rep_sib.chains[0].cofactors
    );
}

// `INV-C4` (`direct_primary_verified_cofactors`): vetted `MG` appears in `verified_cofactors`
// and `verified_cofactor_spans` (`ProstheticOrVettedMetal`) while remaining strictly excluded
// from `direct_primary_verified_cofactors` (reserved for Cys-coordinating physiological metals).
#[test]
fn lane_c_vetted_mg_excluded_from_direct_primary_verified_cofactors() {
    let seq = &KRAS_188[..60];
    let q_res = parse_res(seq);
    let mut atoms = synthesize_compact_core_with_extended_tails(&q_res, 0, q_res.len());
    for (idx, cb) in [
        (10, [0.0, 0.0, 0.0]),
        (12, [3.0, 0.0, 0.0]),
        (16, [2.0, 2.5, 0.0]),
        (17, [3.5, 2.5, 1.0]),
    ] {
        atoms[idx] = place_atom_with_cb(cb);
    }
    let dir = tempfile::tempdir().expect("mg_direct");
    let ch = build_pocket_chain(
        "8V2J_M",
        "P07437",
        seq,
        1.90,
        vec![
            CofactorCode::from_ascii_const(b"GTP"),
            CofactorCode::from_ascii_const(b"MG"),
        ],
        vec![10, 12, 16, 17],
        &[
            (10, [0.0, 0.0, 0.0]),
            (12, [3.0, 0.0, 0.0]),
            (16, [2.0, 2.5, 0.0]),
            (17, [3.5, 2.5, 1.0]),
        ],
    );
    let reader = write_p3d_vault_with_ligands(
        dir.path(),
        "mg_dir",
        vec![(
            ch,
            vec![
                mk_lig(b"GTP", (5, 0, 1), 27, 0, vec![10, 12]),
                mk_lig(
                    b"MG",
                    (2, 0, 1),
                    21,
                    LIGAND_FLAG_HAS_BACKBONE_DONOR,
                    vec![16, 17],
                ),
            ],
        )],
    )
    .expect("p3d");
    let mut p3d = build_synthetic_precomputed_3d(&q_res, atoms, None);
    p3d.resolved_3d.structure_source = Some(StructureSource::WwPdb);
    p3d.resolved_3d.primary_accession = Some("8V2J_M".to_owned());
    p3d.resolved_3d.bound_cofactors = vec![
        CofactorCode::from_ascii_const(b"GTP"),
        CofactorCode::from_ascii_const(b"MG"),
    ];
    p3d.resolved_3d.cofactor_contact_positions = vec![10, 12, 16, 17];
    let holo = crate::chain_eval::holo_propagate::validate_direct_template_cofactors(
        &p3d,
        Some(reader.as_ref()),
        &q_res,
        crate::chain_eval::holo_propagate::SecretoryRedoxContext::ReducingIntracellular,
        false,
    );
    let mg_code = CofactorCode::from_ascii_const(b"MG");
    assert!(holo.verified_cofactors.contains(&mg_code));
    assert!(
        holo.verified_cofactor_spans.iter().any(|e| {
            e.code == mg_code && e.tier == CofactorEvidenceTier::ProstheticOrVettedMetal
        })
    );
    assert!(
        !holo.direct_primary_verified_cofactors.contains(&mg_code),
        "Non-Cys-coordinating MG must never enter direct_primary_verified_cofactors: {:?}",
        holo.direct_primary_verified_cofactors
    );
}

// `INV-C3`/`INV-C6`: a low-occupancy (`1/12`) additive `ATP` failing 10% substrate consensus
// must not co-assist `2/12` `MG` into emitting `LIGAND_CONTACT_DISRUPTED`.
#[test]
fn lane_c_source_c_rejects_low_occ_substrate_coassist() {
    let mut seq_alk = KRAS_188.as_bytes()[..65].to_vec();
    (seq_alk[16], seq_alk[17]) = (b'S', b'V');
    let seq_alk_s = String::from_utf8(seq_alk).expect("utf8");
    let sto_alk = format!("# STOCKHOLM 1.0\n#=GF ID LowSubMg\nQ9LOW1 {seq_alk_s}\n//\n");
    let mut chains = Vec::new();
    let prim = build_pocket_chain(
        "1PR1_A",
        "Q9LOW1",
        &seq_alk_s,
        1.40,
        vec![
            CofactorCode::from_ascii_const(b"ATP"),
            CofactorCode::from_ascii_const(b"MG"),
        ],
        vec![10, 12, 16, 17],
        &[
            (10, [0.0, 0.0, 0.0]),
            (12, [3.0, 0.0, 0.0]),
            (16, [2.0, 2.5, 0.0]),
            (17, [3.5, 2.5, 0.0]),
        ],
    );
    chains.push((
        prim,
        vec![
            mk_lig(b"ATP", (5, 0, 1), 27, 0, vec![10, 12]),
            mk_lig(
                b"MG",
                (2, 0, 1),
                21,
                LIGAND_FLAG_HAS_BACKBONE_DONOR,
                vec![16, 17],
            ),
        ],
    ));
    let sib_mg = build_pocket_chain(
        "2MG1_A",
        "Q9LOW1",
        &seq_alk_s,
        1.80,
        vec![CofactorCode::from_ascii_const(b"MG")],
        vec![16, 17],
        &[(16, [2.0, 2.5, 0.0]), (17, [3.5, 2.5, 0.0])],
    );
    chains.push((
        sib_mg,
        vec![mk_lig(
            b"MG",
            (2, 0, 1),
            21,
            LIGAND_FLAG_HAS_BACKBONE_DONOR,
            vec![16, 17],
        )],
    ));
    for i in 1..11u8 {
        chains.push((
            build_pocket_chain(
                &format!("3A{i:02}_A"),
                "Q9LOW1",
                &seq_alk_s,
                1.90,
                Vec::new(),
                Vec::new(),
                &[],
            ),
            Vec::new(),
        ));
    }
    let svc_a = build_pv3dcof2_svc(&sto_alk, chains);
    let mut_mg_only = mutate_ascii(&seq_alk_s, &[(16, b'A'), (17, b'W')]);
    let fasta_a = format!(">MUT_MG\n{mut_mg_only}");
    let mut q_a = ConstructAuditQuery::new(&fasta_a);
    q_a.parent = Some(&seq_alk_s);
    let rep_a = svc_a.audit_construct(&q_a).expect("low_occ_atp_mg");
    assert_no_code(
        &rep_a.all_diagnostics(),
        AuditObservationCode::LigandContactDisrupted,
        "low_occ_atp_must_not_coassist_mg",
    );
}

// `INV-C3`/`INV-C6`: a 0-donor `RejectedCrystalSalt` `MG` near a valid substrate with
// `explicit_parent` mutating a non-donor contact must not emit `LIGAND_CONTACT_DISRUPTED`.
#[test]
fn lane_c_source_c_rejects_zero_donor_mg_salt_with_parent() {
    let mut seq_b = KRAS_188.as_bytes()[..65].to_vec();
    (seq_b[16], seq_b[17]) = (b'A', b'V');
    let seq = String::from_utf8(seq_b).expect("utf8");
    let sto_b = format!("# STOCKHOLM 1.0\n#=GF ID ZeroDonorMg\nQ9ZDM1 {seq}\n//\n");
    let ch_b = build_pocket_chain(
        "4ZD1_A",
        "Q9ZDM1",
        &seq,
        1.70,
        vec![
            CofactorCode::from_ascii_const(b"GTP"),
            CofactorCode::from_ascii_const(b"MG"),
        ],
        vec![10, 12, 16, 17],
        &[
            (10, [0.0, 0.0, 0.0]),
            (12, [3.0, 0.0, 0.0]),
            (16, [2.0, 2.5, 0.0]),
            (17, [3.5, 2.5, 0.0]),
        ],
    );
    let svc_b = build_pv3dcof2_svc(
        &sto_b,
        vec![(
            ch_b,
            vec![
                mk_lig(b"GTP", (5, 0, 1), 27, 0, vec![10, 12]),
                mk_lig(b"MG", (0, 0, 0), 34, 0, vec![16, 17]),
            ],
        )],
    );
    let mut_b = mutate_ascii(&seq, &[(16, b'W')]);
    let fasta_b = format!(">ZERO_DONOR_MUT\n{mut_b}");
    let mut q_b = ConstructAuditQuery::new(&fasta_b);
    q_b.parent = Some(&seq);
    let rep_b = svc_b.audit_construct(&q_b).expect("zero_donor_mg");
    assert_no_code(
        &rep_b.all_diagnostics(),
        AuditObservationCode::LigandContactDisrupted,
        "zero_donor_mg_salt_must_not_emit",
    );
}

// Stage-3 same-site metal-occupancy exclusion with primary `MG` (`INV-C4` + `MIN_DISJOINT_SIBLING_METAL_DONORS`):
// a primary experimental PDB with vetted `GTP + MG` at donor shell `{16, 17, 19}` blocks same-site
// isomorphous sibling `MN` soaks at `{16, 17, 19}` while still admitting a disjoint sibling `ZN`
// at `{42, 45, 49}`.
#[test]
fn lane_c_primary_mg_blocks_same_site_sibling_mn_soak_and_admits_disjoint_zn() {
    let mut seq_b = KRAS_188.as_bytes()[..70].to_vec();
    (seq_b[16], seq_b[17], seq_b[19]) = (b'D', b'E', b'H');
    (seq_b[42], seq_b[45], seq_b[49]) = (b'H', b'H', b'H');
    let seq = String::from_utf8(seq_b).expect("utf8");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID MgIsoGuard\nQ9MG01 {seq}\n//\n");
    let coords = [
        (10, [0.0, 0.0, 0.0]),
        (12, [3.0, 0.0, 0.0]),
        (16, [2.0, 2.5, 0.0]),
        (17, [3.5, 2.5, 0.0]),
        (19, [2.5, 4.0, 0.5]),
        (42, [30.0, 0.0, 0.0]),
        (45, [32.5, 0.0, 0.0]),
        (49, [31.2, 2.2, 0.0]),
    ];
    let prim = build_pocket_chain(
        "1MG0_A",
        "Q9MG01",
        &seq,
        1.40,
        vec![
            CofactorCode::from_ascii_const(b"GTP"),
            CofactorCode::from_ascii_const(b"MG"),
        ],
        vec![10, 12, 16, 17, 19],
        &coords,
    );
    let prim_ligs = vec![
        mk_lig(b"GTP", (5, 0, 1), 27, 0, vec![10, 12]),
        mk_lig(
            b"MG",
            (3, 0, 3),
            21,
            LIGAND_FLAG_HAS_BACKBONE_DONOR,
            vec![16, 17, 19],
        ),
    ];
    let mk_sib = |acc: &str| {
        let ch = build_pocket_chain(
            acc,
            "Q9MG01",
            &seq,
            1.90,
            vec![
                CofactorCode::from_ascii_const(b"MN"),
                CofactorCode::from_ascii_const(b"ZN"),
            ],
            vec![16, 17, 19, 42, 45, 49],
            &coords,
        );
        let ligs = vec![
            mk_lig(
                b"MN",
                (3, 0, 3),
                21,
                LIGAND_FLAG_COORD_VALENCE_VERIFIED,
                vec![16, 17, 19],
            ),
            mk_lig(
                b"ZN",
                (3, 0, 3),
                20,
                LIGAND_FLAG_COORD_VALENCE_VERIFIED,
                vec![42, 45, 49],
            ),
        ];
        (ch, ligs)
    };
    let svc = build_pv3dcof2_svc(
        &sto,
        vec![(prim, prim_ligs), mk_sib("2MN1_A"), mk_sib("3MN2_A")],
    );
    let rep = audit_fasta(&svc, &format!(">MG_ISO\n{seq}"));
    assert_coherent(&rep, "primary_mg_iso");
    let cofs = &rep.chains[0].cofactors;
    assert!(
        cofs.iter()
            .any(|c| c.label == "MG" && c.tier == CofactorEvidenceTier::ProstheticOrVettedMetal),
        "Primary MG must be retained: {cofs:?}"
    );
    assert!(
        !cofs.iter().any(|c| c.label == "MN"),
        "Same-site sibling MN soak on primary MG donor shell must be rejected: {cofs:?}"
    );
    let zn = cofs
        .iter()
        .find(|c| c.label == "ZN")
        .expect("Disjoint sibling ZN site must still be recovered");
    assert_eq!(zn.tier, CofactorEvidenceTier::ProstheticOrVettedMetal);
    assert!(!zn.in_primary_template);
}

// `INV-C3`/`INV-C6`: free monosaccharide (`GLC`) near a 1-2 donor `MG` must not co-assist `MG`
// into emitting `LIGAND_CONTACT_DISRUPTED` (aligning Source C with `is_metal_coassist_organic_cofactor`).
#[test]
fn lane_c_source_c_monosaccharide_glc_does_not_coassist_mg() {
    let mut seq_b = KRAS_188.as_bytes()[..65].to_vec();
    seq_b[16] = b'S';
    let seq = String::from_utf8(seq_b).expect("utf8");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID GlcMg\nQ9GLC1 {seq}\n//\n");
    let ch = build_pocket_chain(
        "5GL1_A",
        "Q9GLC1",
        &seq,
        1.70,
        vec![
            CofactorCode::from_ascii_const(b"GLC"),
            CofactorCode::from_ascii_const(b"MG"),
        ],
        vec![10, 12, 16, 17],
        &[
            (10, [0.0, 0.0, 0.0]),
            (12, [3.0, 0.0, 0.0]),
            (16, [2.0, 2.5, 0.0]),
            (17, [3.5, 2.5, 0.0]),
        ],
    );
    let svc = build_pv3dcof2_svc(
        &sto,
        vec![(
            ch,
            vec![
                mk_lig(b"GLC", (4, 0, 1), 27, 0, vec![10, 12]),
                mk_lig(
                    b"MG",
                    (2, 0, 1),
                    21,
                    LIGAND_FLAG_HAS_BACKBONE_DONOR,
                    vec![16, 17],
                ),
            ],
        )],
    );
    let mut_mg = mutate_ascii(&seq, &[(16, b'A'), (17, b'W')]);
    let fasta = format!(">GLC_MG_MUT\n{mut_mg}");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.parent = Some(&seq);
    let rep = svc.audit_construct(&q).expect("glc_mg");
    assert_no_code(
        &rep.all_diagnostics(),
        AuditObservationCode::LigandContactDisrupted,
        "free_glc_must_not_coassist_mg",
    );
}
