//! End-to-End `RM-190` (`PV3DSSB1` authoritative mmCIF/PDB disulfides & `EXPOSED_FREE_CYSTEINE_3D`
//! re-enablement) and `CRIT-4` (`PV3DCOF2` porphyrin direct-metal coordination isolation) tests.

use super::fixtures::{
    LigandContactSpec, TestBackboneGeometry, TestP3dChainSpec, TestP3dChainSpecExt,
    assert_coherent, make_deep_cluster_sto, make_lig_contact, mutate_ascii, open_sto_vault,
    parse_res, place_atom_with_cb, synthesize_compact_globular_backbone, write_stockholm_pvault,
};
use crate::diagnostics::{AuditConflictCode, AuditObservationCode};
use crate::mass_spec::ConstructMassSpecQuery;
use crate::{ConstructAuditQuery, VaultAuditExt};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::types::{CofactorCode, RawDisulfidePair, StructureSource};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, P3dLigandContactInput, StructureVaultReader,
    StructureVaultWriter,
};
use std::fmt::Write as _;
use std::sync::Arc;

fn diverse_non_cys_seq(len: usize, seed: usize) -> String {
    const NON_CYS_ALPH: &[u8; 19] = b"ADEFGHIKLMNPQRSTVWY";
    let mut state = (seed as u64).wrapping_mul(6_364_136_223_846_793_005) ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        if idx == 0 {
            out.push(b'M');
            continue;
        }
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push(NON_CYS_ALPH[usize::try_from((state >> 33) % 19).unwrap_or(0)]);
    }
    String::from_utf8(out).expect("ascii")
}

struct FullChainRecord {
    chain: P3dChainInput,
    ligands: Vec<P3dLigandContactInput>,
    disulfide_pairs: Vec<RawDisulfidePair>,
    interchain_disulfide_positions: Vec<u16>,
}

fn open_custom_p3d_service(
    sto: &str,
    records: Vec<FullChainRecord>,
) -> (tempfile::TempDir, VaultService<LocalMmapStorage>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let vr = write_stockholm_pvault(dir.path(), "unit", sto).expect("write pvault");
    let p3d_path = dir.path().join("unit.p3d");
    let mut writer = StructureVaultWriter::new();
    for rec in records {
        let mut prepared = StructureVaultWriter::prepare_chain_input(rec.chain).expect("prepare");
        if !rec.ligands.is_empty() {
            prepared = prepared.with_ligand_contacts(rec.ligands);
        }
        if !rec.disulfide_pairs.is_empty() || !rec.interchain_disulfide_positions.is_empty() {
            prepared =
                prepared.with_disulfides(rec.disulfide_pairs, rec.interchain_disulfide_positions);
        }
        writer.add_prepared_chain(prepared).expect("add prepared");
    }
    writer.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d"))
            .expect("reader"),
    );
    let svc = VaultService::new(vr).with_structure_vault(p3d);
    (dir, svc)
}

fn build_rm190_cryoem_fixture() -> (String, String, Vec<BackboneResidueAtoms>) {
    // 96-aa construct: (14, 34) stretched 4.85 Å cryo-EM disulfide, 54 inter-chain Cys, 74 exposed free Cys
    let mut bytes = diverse_non_cys_seq(96, 1901).into_bytes();
    for &idx in &[14usize, 34, 54, 74] {
        bytes[idx] = b'C';
    }
    let wt_seq = String::from_utf8(bytes).expect("ascii");
    let wt_res = parse_res(&wt_seq);
    let sto = make_deep_cluster_sto("RM190_FAM", "P99190", &wt_seq, &[14, 34, 54, 74]);
    let mut atoms = synthesize_compact_globular_backbone(&wt_res);
    atoms[14] = place_atom_with_cb([40.0, 0.0, 0.0]);
    atoms[34] = place_atom_with_cb([44.85, 0.0, 0.0]);
    atoms[54] = place_atom_with_cb([0.0, 45.0, 0.0]);
    atoms[74] = place_atom_with_cb([0.0, -45.0, 0.0]);
    (wt_seq, sto, atoms)
}

#[test]
fn rm190_pv3dssb1_rescues_cryoem_disulfide_gates_exposed_cys_and_breaks_on_mutation() {
    let (wt_seq, sto, atoms) = build_rm190_cryoem_fixture();
    let pdb_ssbond = TestP3dChainSpec::new("8GGM_A", &wt_seq)
        .secondary("P99190")
        .source(StructureSource::WwPdb)
        .resolution(2.80)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms))
        .build();
    let (_dir, svc_pdb) = open_custom_p3d_service(
        &sto,
        vec![FullChainRecord {
            chain: pdb_ssbond,
            ligands: Vec::new(),
            disulfide_pairs: vec![RawDisulfidePair {
                res_i: 14,
                res_j: 34,
            }],
            interchain_disulfide_positions: vec![54],
        }],
    );

    let mut q = ConstructAuditQuery::new(&wt_seq);
    q.intent = ConstructCompartmentIntent::Secreted;
    let rep_pdb = svc_pdb.audit_construct(&q).expect("pdb ssbond audit");
    assert_coherent(&rep_pdb, "rm190_pdb_ssbond");
    let surf = rep_pdb.chains[0].surface_audit.as_ref().expect("surface");
    assert_eq!(surf.disulfide_pairs_total_count, 1);
    assert_eq!(surf.interchain_disulfide_cysteines_count, 1);
    assert_eq!(surf.exposed_free_cysteines_total_count, 1);
    assert_eq!(surf.exposed_free_cysteines[0].residue_1based.get(), 75);
    let obs = rep_pdb
        .observations
        .iter()
        .find(|o| o.code == AuditObservationCode::ExposedFreeCysteine3d)
        .expect("authoritative experimental PDB must emit EXPOSED_FREE_CYSTEINE_3D");
    assert_eq!(obs.spans.len(), 1);
    assert_eq!(obs.spans[0].start_1based(), 75);

    // Mutating Cys14 -> Ser breaks authoritative (14, 34) pair cleanly
    let mut_seq = mutate_ascii(&wt_seq, &[(14, b'S')]);
    let mut q_mut = ConstructAuditQuery::new(&mut_seq);
    q_mut.intent = ConstructCompartmentIntent::Secreted;
    let rep_mut = svc_pdb.audit_construct(&q_mut).expect("mutated cys audit");
    assert_coherent(&rep_mut, "rm190_mutated_cys");
    let surf_mut = rep_mut.chains[0]
        .surface_audit
        .as_ref()
        .expect("mut surface");
    assert_eq!(surf_mut.disulfide_pairs_total_count, 0);
    assert_eq!(surf_mut.exposed_free_cysteines_total_count, 2);
}

#[test]
fn rm190_exposed_free_cys_emits_on_zero_ssbond_pdb_but_never_on_lowres_or_afdb() {
    let (wt_seq, sto, atoms) = build_rm190_cryoem_fixture();
    let mut q = ConstructAuditQuery::new(&wt_seq);
    q.intent = ConstructCompartmentIntent::Secreted;

    // 1. High-res PDB with 0 PV3DSSB1 pairs: emits EXPOSED_FREE_CYSTEINE_3D, keeps 4.50 Å cutoff
    let pdb_zero = TestP3dChainSpec::new("8GGN_A", &wt_seq)
        .secondary("P99190")
        .source(StructureSource::WwPdb)
        .resolution(2.10)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms.clone()))
        .build();
    let (_d1, svc_zero) = open_custom_p3d_service(
        &sto,
        vec![FullChainRecord {
            chain: pdb_zero,
            ligands: Vec::new(),
            disulfide_pairs: Vec::new(),
            interchain_disulfide_positions: Vec::new(),
        }],
    );
    let rep_zero = svc_zero.audit_construct(&q).expect("zero ssbond pdb");
    assert_coherent(&rep_zero, "rm190_zero_ssbond_pdb");
    assert_eq!(
        rep_zero.chains[0]
            .surface_audit
            .as_ref()
            .expect("surface")
            .disulfide_pairs_total_count,
        0
    );
    assert!(rep_zero.has_observation_code(AuditObservationCode::ExposedFreeCysteine3d));

    // 2. Low-res PDB (`4.20 Å` -> `SidechainAuthority::AbstainLowRes`) abstains cleanly
    let pdb_lowres = TestP3dChainSpec::new("8GGL_A", &wt_seq)
        .secondary("P99190")
        .source(StructureSource::WwPdb)
        .resolution(4.20)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms.clone()))
        .build();
    let (_d2, svc_lowres) = open_custom_p3d_service(
        &sto,
        vec![FullChainRecord {
            chain: pdb_lowres,
            ligands: Vec::new(),
            disulfide_pairs: Vec::new(),
            interchain_disulfide_positions: Vec::new(),
        }],
    );
    let rep_lowres = svc_lowres.audit_construct(&q).expect("lowres pdb");
    assert_coherent(&rep_lowres, "rm190_lowres_pdb");
    assert!(!rep_lowres.has_observation_code(AuditObservationCode::ExposedFreeCysteine3d));

    // 3. AFDB predicted template never emits EXPOSED_FREE_CYSTEINE_3D
    let afdb = TestP3dChainSpec::new("AF-P99190-F1", &wt_seq)
        .secondary("P99190")
        .source(StructureSource::AfdbSwissProt)
        .no_resolution()
        .quality(95)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms))
        .build();
    let (_d3, svc_afdb) = open_custom_p3d_service(
        &sto,
        vec![FullChainRecord {
            chain: afdb,
            ligands: Vec::new(),
            disulfide_pairs: Vec::new(),
            interchain_disulfide_positions: Vec::new(),
        }],
    );
    let rep_afdb = svc_afdb.audit_construct(&q).expect("afdb");
    assert_coherent(&rep_afdb, "rm190_afdb");
    assert!(!rep_afdb.has_observation_code(AuditObservationCode::ExposedFreeCysteine3d));
}

#[test]
fn rm190_native_ms_applies_disulfide_mass_shift_strictly_on_oxidizing_intent_preserving_tier1_reduced()
 {
    let mut bytes = diverse_non_cys_seq(96, 1902).into_bytes();
    for &idx in &[14usize, 34, 54, 74] {
        bytes[idx] = b'C';
    }
    let wt_seq = String::from_utf8(bytes).expect("ascii");
    let wt_res = parse_res(&wt_seq);
    let sto = make_deep_cluster_sto("RM190_MS", "P99192", &wt_seq, &[14, 34, 54, 74]);
    let mut atoms = synthesize_compact_globular_backbone(&wt_res);
    atoms[14] = place_atom_with_cb([40.0, 0.0, 0.0]);
    atoms[34] = place_atom_with_cb([44.80, 0.0, 0.0]);
    atoms[54] = place_atom_with_cb([55.0, 0.0, 0.0]);
    atoms[74] = place_atom_with_cb([59.80, 0.0, 0.0]);

    let pdb_chain = TestP3dChainSpec::new("7MS1_A", &wt_seq)
        .secondary("P99192")
        .source(StructureSource::WwPdb)
        .resolution(2.10)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms))
        .build();
    let (_dir, svc) = open_custom_p3d_service(
        &sto,
        vec![FullChainRecord {
            chain: pdb_chain,
            ligands: Vec::new(),
            disulfide_pairs: vec![
                RawDisulfidePair {
                    res_i: 14,
                    res_j: 34,
                },
                RawDisulfidePair {
                    res_i: 54,
                    res_j: 74,
                },
            ],
            interchain_disulfide_positions: Vec::new(),
        }],
    );

    let reduced_avg = pvault_core::biophysics::ElementalFormula::from_composition(
        &pvault_core::biophysics::AaComposition::from_residues(&wt_res),
    )
    .expect("exact mass")
    .to_summary_dto()
    .average_da;

    let mut q_sec = ConstructAuditQuery::new(&wt_seq);
    q_sec.intent = ConstructCompartmentIntent::Secreted;
    q_sec.mass_spec = Some(ConstructMassSpecQuery {
        observed_mass_da: Some(reduced_avg - 2.0 * 2.015_88),
        ..ConstructMassSpecQuery::default()
    });
    let rep_sec = svc.audit_construct(&q_sec).expect("secreted ms audit");
    assert_coherent(&rep_sec, "rm190_native_ms_secreted");
    let tier1_sec = rep_sec.chains[0]
        .exact_mass
        .as_ref()
        .expect("tier1 exact_mass")
        .expressed
        .average_da;
    assert!((tier1_sec - reduced_avg).abs() < 1e-6);
    let native_sec = &rep_sec.mass_spec.as_ref().expect("mass_spec").chains[0]
        .analysis
        .as_ref()
        .expect("analysis")
        .native_ms_stoichiometry[0];
    assert!(
        (native_sec.average_mass_da - (reduced_avg - 2.0 * 2.015_88)).abs() < 0.02,
        "expected Secreted native-MS apo mass ~{}, got {}",
        reduced_avg - 2.0 * 2.015_88,
        native_sec.average_mass_da
    );

    let mut q_cyto = ConstructAuditQuery::new(&wt_seq);
    q_cyto.intent = ConstructCompartmentIntent::Cytosolic;
    q_cyto.mass_spec = Some(ConstructMassSpecQuery {
        observed_mass_da: Some(reduced_avg),
        ..ConstructMassSpecQuery::default()
    });
    let rep_cyto = svc.audit_construct(&q_cyto).expect("cytosolic ms audit");
    assert_coherent(&rep_cyto, "rm190_native_ms_cytosolic");
    assert!(rep_cyto.has_conflict_code(AuditConflictCode::DisulfideInCytosolic));
    let native_cyto = &rep_cyto.mass_spec.as_ref().expect("mass_spec").chains[0]
        .analysis
        .as_ref()
        .expect("analysis")
        .native_ms_stoichiometry[0];
    assert!(
        (native_cyto.average_mass_da - reduced_avg).abs() < 0.02,
        "Cytosolic native-MS must apply 0 Da disulfide shift, got {} vs reduced {}",
        native_cyto.average_mass_da,
        reduced_avg
    );
}

fn build_crit4_heme_fixture() -> (String, String, Vec<BackboneResidueAtoms>) {
    let mut bytes = diverse_non_cys_seq(96, 4004).into_bytes();
    bytes[30] = b'H';
    bytes[31] = b'C';
    bytes[60] = b'C';
    let wt_seq = String::from_utf8(bytes).expect("ascii");
    let wt_res = parse_res(&wt_seq);
    let sto = make_deep_cluster_sto("CRIT4_FAM", "P99404", &wt_seq, &[30, 31, 60]);
    let mut atoms = synthesize_compact_globular_backbone(&wt_res);
    atoms[30] = place_atom_with_cb([42.0, 0.0, 0.0]);
    atoms[31] = place_atom_with_cb([46.0, 2.0, 0.0]);
    atoms[60] = place_atom_with_cb([0.0, -45.0, 0.0]);
    (wt_seq, sto, atoms)
}

#[test]
fn crit4_end_to_end_audit_hbb_cys93_p450_axial_cys_and_dual_hem_fad_pocket_isolation() {
    let (wt_seq, sto, atoms) = build_crit4_heme_fixture();

    // 1. Hemoglobin β + dual-cofactor FAD: HEM axial Fe contacts ONLY His30, leaving Cys31 & Cys60 free
    let mut hem_hbb = make_lig_contact(LigandContactSpec {
        code: CofactorCode::from_ascii_const(b"HEM"),
        donor_atom_count: 1,
        cys_donors: 0,
        his_asp_glu_donors: 1,
        min_dist_tenth_a: 21,
        flags: 0,
        contact_positions: vec![30, 31],
    });
    hem_hbb.direct_metal_contact_positions = vec![30];
    let fad = make_lig_contact(LigandContactSpec {
        code: CofactorCode::from_ascii_const(b"FAD"),
        donor_atom_count: 2,
        cys_donors: 1,
        his_asp_glu_donors: 0,
        min_dist_tenth_a: 32,
        flags: 0,
        contact_positions: vec![60],
    });
    let hbb_chain = TestP3dChainSpec::new("2DN1_B", &wt_seq)
        .secondary("P99404")
        .source(StructureSource::WwPdb)
        .resolution(1.25)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms.clone()))
        .cofactors(
            vec![
                CofactorCode::from_ascii_const(b"HEM"),
                CofactorCode::from_ascii_const(b"FAD"),
            ],
            vec![30, 31, 60],
        )
        .build();
    let (_d1, svc_hbb) = open_custom_p3d_service(
        &sto,
        vec![FullChainRecord {
            chain: hbb_chain,
            ligands: vec![hem_hbb, fad],
            disulfide_pairs: Vec::new(),
            interchain_disulfide_positions: Vec::new(),
        }],
    );
    let rep_hbb = svc_hbb
        .audit_construct(&ConstructAuditQuery::new(&wt_seq))
        .expect("hbb audit");
    assert_coherent(&rep_hbb, "crit4_hbb_hem_fad");
    let surf_hbb = rep_hbb.chains[0]
        .surface_audit
        .as_ref()
        .expect("hbb surface");
    assert_eq!(surf_hbb.metal_coordinated_cysteines_count, 0);
    assert_eq!(surf_hbb.exposed_free_cysteines_total_count, 2);
    assert!(rep_hbb.has_observation_code(AuditObservationCode::ExposedFreeCysteine3d));

    // 2. Cytochrome P450: HEM axial Fe thiolate directly coordinates Cys31 (`direct_metal = [31]`)
    let mut hem_p450 = make_lig_contact(LigandContactSpec {
        code: CofactorCode::from_ascii_const(b"HEM"),
        donor_atom_count: 1,
        cys_donors: 1,
        his_asp_glu_donors: 0,
        min_dist_tenth_a: 23,
        flags: 0,
        contact_positions: vec![30, 31],
    });
    hem_p450.direct_metal_contact_positions = vec![31];
    let p450_chain = TestP3dChainSpec::new("2CPP_A", &wt_seq)
        .secondary("P99404")
        .source(StructureSource::WwPdb)
        .resolution(1.63)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms))
        .cofactors(vec![CofactorCode::from_ascii_const(b"HEM")], vec![30, 31])
        .build();
    let (_d2, svc_p450) = open_custom_p3d_service(
        &sto,
        vec![FullChainRecord {
            chain: p450_chain,
            ligands: vec![hem_p450],
            disulfide_pairs: Vec::new(),
            interchain_disulfide_positions: Vec::new(),
        }],
    );
    let rep_p450 = svc_p450
        .audit_construct(&ConstructAuditQuery::new(&wt_seq))
        .expect("p450 audit");
    assert_coherent(&rep_p450, "crit4_p450");
    let surf_p450 = rep_p450.chains[0]
        .surface_audit
        .as_ref()
        .expect("p450 surface");
    assert_eq!(surf_p450.metal_coordinated_cysteines_count, 1);
    assert_eq!(surf_p450.exposed_free_cysteines_total_count, 1);
    assert_eq!(surf_p450.exposed_free_cysteines[0].residue_1based.get(), 61);
}

fn synthesize_inline_hbb_ssbond_mmcif(seq: &str) -> String {
    let mut cif = String::from(
        "data_INLINE_HBB_SS\n\
         _refine.ls_d_res_high 1.80\n\
         loop_\n\
         _struct_conn.id\n\
         _struct_conn.conn_type_id\n\
         _struct_conn.ptnr1_label_asym_id\n\
         _struct_conn.ptnr1_label_seq_id\n\
         _struct_conn.ptnr1_symmetry\n\
         _struct_conn.ptnr2_label_asym_id\n\
         _struct_conn.ptnr2_label_seq_id\n\
         _struct_conn.ptnr2_symmetry\n\
         disulf1 disulf A 4 1_555 A 9 1_555\n\
         loop_\n\
         _atom_site.group_PDB\n\
         _atom_site.id\n\
         _atom_site.type_symbol\n\
         _atom_site.label_atom_id\n\
         _atom_site.label_comp_id\n\
         _atom_site.label_asym_id\n\
         _atom_site.label_seq_id\n\
         _atom_site.auth_asym_id\n\
         _atom_site.auth_seq_id\n\
         _atom_site.Cartn_x\n\
         _atom_site.Cartn_y\n\
         _atom_site.Cartn_z\n\
         _atom_site.B_iso_or_equiv\n",
    );
    let mut aid = 1u32;
    for (idx, &b) in seq.as_bytes().iter().enumerate() {
        let seq_id = idx + 1;
        let comp = match b {
            b'M' => "MET",
            b'C' => "CYS",
            b'H' => "HIS",
            _ => "ALA",
        };
        let (x, y, z) = match seq_id {
            4 => (20.0_f32, 0.0_f32, 0.0_f32),
            9 => (24.90_f32, 0.0_f32, 0.0_f32),
            18 => (40.0_f32, 0.0_f32, 0.0_f32),
            19 => (46.0_f32, 0.0_f32, 0.0_f32),
            _ => ((idx as f32) * 3.8, 12.0, 0.0),
        };
        for &(atom_name, elem, [ax, ay, az]) in &[
            ("N", "N", [x - 1.2, y, z]),
            ("CA", "C", [x, y, z]),
            ("C", "C", [x + 1.2, y, z]),
            ("O", "O", [x + 1.2, y + 1.2, z]),
            ("CB", "C", [x, y - 1.5, z]),
        ] {
            let _ = writeln!(
                cif,
                "ATOM {aid} {elem} {atom_name} {comp} A {seq_id} A {seq_id} {ax:.3} {ay:.3} {az:.3} 20.0"
            );
            aid += 1;
        }
        if seq_id == 18 {
            let _ = writeln!(
                cif,
                "ATOM {aid} N NE2 HIS A 18 A 18 40.000 -3.500 0.000 20.0"
            );
            aid += 1;
        } else if seq_id == 19 {
            let _ = writeln!(
                cif,
                "ATOM {aid} S SG CYS A 19 A 19 46.000 -3.000 0.000 20.0"
            );
            aid += 1;
        }
    }
    let _ = writeln!(
        cif,
        "HETATM {aid} FE FE HEM B . B 201 40.000 -5.600 0.000 18.0"
    );
    aid += 1;
    let _ = writeln!(
        cif,
        "HETATM {aid} C CAB HEM B . B 201 45.000 -6.000 0.000 18.0"
    );
    cif
}

#[test]
fn rm190_and_crit4_inline_mmcif_parent_preserves_ssbond_and_direct_metal_isolation() {
    let seq = "MAACAAAACAAACAAAAHCAAAAA";
    let cif = synthesize_inline_hbb_ssbond_mmcif(seq);
    let sto = make_deep_cluster_sto("INLINE_FAM", "P99199", seq, &[3, 8, 17, 18]);
    let svc = open_sto_vault(&sto);
    let mut q = ConstructAuditQuery::new(seq);
    q.parent = Some(&cif);
    q.intent = ConstructCompartmentIntent::Secreted;
    let rep = svc.service.audit_construct(&q).expect("inline cif audit");
    assert_coherent(&rep, "rm190_crit4_inline_mmcif");
    let surf = rep.chains[0]
        .surface_audit
        .as_ref()
        .expect("inline surface_audit");
    assert_eq!(surf.disulfide_pairs_total_count, 1);
    assert_eq!(surf.metal_coordinated_cysteines_count, 0);
    assert!(
        surf.exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 19)
    );
    assert!(rep.has_observation_code(AuditObservationCode::ExposedFreeCysteine3d));
}

#[test]
fn rm190_composite_pdb_domain_exposed_free_cys_survives_32_item_wire_cap() {
    use crate::cys_partition::{Cysteine3dPartition, Cysteine3dPartitionInput, RedoxCxxcScope};
    use pvault_3d::ExposedFreeCysDto;
    use pvault_core::types::{ConstructPos1, ConstructSpan1, Residue};

    let seq = vec![Residue::C; 45];
    let modeled_mask = vec![true; 45];
    let abstained_low_res_mask = vec![false; 45];
    let interchain_disulfide_mask = vec![false; 45];
    let mut auth_mask = vec![false; 45];
    auth_mask[39] = true; // 1-based residue 40
    let mut exposed_cands = Vec::new();
    for pos1 in 1u16..=35 {
        exposed_cands.push(ExposedFreeCysDto {
            residue_1based: ConstructPos1::new(pos1).expect("pos1"),
            hse_up: 1,
            coord_8a: 2,
        });
    }
    exposed_cands.push(ExposedFreeCysDto {
        residue_1based: ConstructPos1::new(40).expect("pos40"),
        hse_up: 0,
        coord_8a: 1,
    });

    let redox_scope = RedoxCxxcScope::default();
    let part = Cysteine3dPartition::partition(&Cysteine3dPartitionInput {
        expressed_residues: &seq,
        mature_span: ConstructSpan1::from_raw_1based(1, 45).expect("span"),
        modeled_mask: &modeled_mask,
        abstained_low_res_mask: &abstained_low_res_mask,
        metal_coordinated_positions: &[],
        interchain_disulfide_mask: &interchain_disulfide_mask,
        raw_disulfide_pairs: &[],
        ambiguous_cryoem_disulfide_pairs: &[],
        authoritative_ssbond_mask: &auth_mask,
        raw_exposed_free_cys: &exposed_cands,
        redox_scope: &redox_scope,
    });
    assert_eq!(part.exposed_free_cysteines.len(), 32);
    assert_eq!(part.exposed_free_cysteines_total_count, 36);
    assert_eq!(part.authoritative_exposed_free_cysteines_total_count, 1);
    assert_eq!(part.authoritative_exposed_free_cysteines.len(), 1);
    assert_eq!(
        part.authoritative_exposed_free_cysteines[0]
            .residue_1based
            .get(),
        40
    );
}

#[test]
fn crit4_inline_heme_chain_preserves_rebased_ligand_entries_and_direct_metal_extraction() {
    use crate::chain_eval::holo_propagate::{
        extract_direct_metal_cof2_atom_contacts, rebased_chain_ligand_entries,
    };
    use pvault_3d::pdb_ingest::parse_inline_structure_chains;
    use pvault_query::service::discovery::PrecomputedCluster3d;
    use pvault_storage::p3d::LocalP3dMmapStorage;

    // Inline mmCIF with HEM FE 2.1 Å from His18 (idx 17) and vinyl C 3.3 Å from Cys19 (idx 18),
    // parsed directly into `PrecomputedCluster3d::from_inline_chain` (`p3d_chain_id() == None`).
    let seq = "MAACAAAACAAACAAAAHCAAAAA";
    let cif = synthesize_inline_hbb_ssbond_mmcif(seq);
    let parsed = parse_inline_structure_chains(&cif, None).expect("parse inline mmcif");
    let chain = parsed.chains.into_iter().next().expect("chain A");
    let inline_p3d = PrecomputedCluster3d::from_inline_chain(&chain);
    assert!(inline_p3d.p3d_chain_id().is_none());

    // Build an unrelated live `.p3d` reader to prove inline uploads work identically BOTH when
    // `p3d_reader = None` AND when `p3d_reader = Some(&live_reader)`!
    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("unrelated.p3d");
    let mut writer = StructureVaultWriter::new();
    let dummy = TestP3dChainSpec::new("9DUM_A", seq).build();
    writer.add_chain(dummy).expect("add dummy");
    writer.finish(&p3d_path).expect("finish");
    let live_reader =
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open"))
            .expect("reader");

    for reader_opt in [None, Some(&live_reader)] {
        let entries = rebased_chain_ligand_entries(reader_opt, &inline_p3d);
        assert_eq!(entries.len(), 1, "inline HEM entry must not be dropped");
        assert_eq!(entries[0].code, CofactorCode::from_ascii_const(b"HEM"));
        assert_eq!(entries[0].contact_positions.as_ref(), &[17, 18]);
        assert_eq!(
            entries[0].direct_metal_contact_positions.as_ref(),
            &[17],
            "only axial His18 (idx 17) is a direct metal contact; macrocycle-edge Cys19 (idx 18) excluded"
        );

        let (codes, contacts) = extract_direct_metal_cof2_atom_contacts(reader_opt, &inline_p3d)
            .expect("inline direct metal contacts must resolve");
        assert_eq!(codes, vec![CofactorCode::from_ascii_const(b"HEM")]);
        assert!(contacts.as_ref().non_porphyrin_slice().is_empty());
        assert_eq!(
            contacts.as_ref().porphyrin_direct_metal_slice(),
            &[17],
            "inline porphyrin direct metal slice must contain His18 (17) and exclude Cys19 (18)"
        );
    }
}

#[test]
fn crit4_sliced_subrange_and_unresolved_offset_parity_across_some_and_none_reader() {
    use crate::chain_eval::holo_propagate::{
        classify_template_pocket_occupancy, extract_direct_metal_cof2_atom_contacts,
        rebased_chain_ligand_entries,
    };
    use crate::structural_model::PocketOccupancyAuthority;
    use pvault_core::types::P3dChainId;
    use pvault_query::service::discovery::P3dChainSliceFrame;

    // 80-aa fusion chain:
    // - N-terminal partner (0..20) binds out-of-slice `FAD` at positions [5, 8]
    // - C-terminal domain (20..70) binds in-slice `HEM` at positions [40, 41] (`direct_metal = [40]`)
    let mut bytes = diverse_non_cys_seq(80, 4242).into_bytes();
    bytes[40] = b'H';
    bytes[41] = b'C';
    let full_seq = String::from_utf8(bytes).expect("ascii");
    let sto = make_deep_cluster_sto("SLICED_FAM", "P99424", &full_seq, &[40, 41]);
    let mut hem = make_lig_contact(LigandContactSpec {
        code: CofactorCode::from_ascii_const(b"HEM"),
        donor_atom_count: 1,
        cys_donors: 0,
        his_asp_glu_donors: 1,
        min_dist_tenth_a: 21,
        flags: 0,
        contact_positions: vec![40, 41],
    });
    hem.direct_metal_contact_positions = vec![40];
    let fad = make_lig_contact(LigandContactSpec {
        code: CofactorCode::from_ascii_const(b"FAD"),
        donor_atom_count: 2,
        cys_donors: 0,
        his_asp_glu_donors: 1,
        min_dist_tenth_a: 28,
        flags: 0,
        contact_positions: vec![5, 8],
    });
    let full_chain = TestP3dChainSpec::new("7SLI_A", &full_seq)
        .source(StructureSource::WwPdb)
        .resolution(1.90)
        .cofactors(
            vec![
                CofactorCode::from_ascii_const(b"FAD"),
                CofactorCode::from_ascii_const(b"HEM"),
            ],
            vec![5, 8, 40, 41],
        )
        .build();
    let (_dir, svc) = open_custom_p3d_service(
        &sto,
        vec![FullChainRecord {
            chain: full_chain,
            ligands: vec![fad, hem],
            disulfide_pairs: Vec::new(),
            interchain_disulfide_positions: Vec::new(),
        }],
    );
    let reader = svc.structure_vault().expect("attached p3d reader").as_ref();

    // 1. Subrange 20..70 (start_0based = 20 > 0): FAD dropped, HEM rebased to [20, 21] / direct [20]
    let sliced = svc
        .load_p3d_chain_sliced_as_precomputed(P3dChainId::new(0).expect("chain 0"), 20, 50)
        .expect("sliced precomputed");
    assert_eq!(
        sliced.resolved_3d.bound_cofactors,
        vec![CofactorCode::from_ascii_const(b"HEM")],
        "slice_to_range must drop out-of-slice fusion-partner FAD from bound_cofactors"
    );
    assert_eq!(sliced.resolved_3d.ligand_contacts.len(), 1);
    assert_eq!(
        sliced.resolved_3d.ligand_contacts[0].contact_positions,
        vec![20, 21]
    );
    assert_eq!(
        sliced.resolved_3d.ligand_contacts[0].direct_metal_contact_positions,
        vec![20]
    );

    for reader_opt in [Some(reader), None] {
        let entries = rebased_chain_ligand_entries(reader_opt, &sliced);
        assert_eq!(entries.len(), 1, "no double-rebasing and no phantom FAD");
        assert_eq!(entries[0].code, CofactorCode::from_ascii_const(b"HEM"));
        assert_eq!(entries[0].contact_positions.as_ref(), &[20, 21]);
        assert_eq!(entries[0].direct_metal_contact_positions.as_ref(), &[20]);
        let (codes, metal) =
            extract_direct_metal_cof2_atom_contacts(reader_opt, &sliced).expect("sliced metal");
        assert_eq!(codes, vec![CofactorCode::from_ascii_const(b"HEM")]);
        assert_eq!(metal.as_ref().porphyrin_direct_metal_slice(), &[20]);
        assert_eq!(
            classify_template_pocket_occupancy(&sliced, reader_opt),
            PocketOccupancyAuthority::HoloBiologicalOccupied
        );
    }

    // 2. `SubrangeUnresolvedOffset` fails closed under BOTH `Some(reader)` and `None`
    let unresolved = sliced.with_slice_frame(P3dChainSliceFrame::SubrangeUnresolvedOffset);
    for reader_opt in [Some(reader), None] {
        assert!(rebased_chain_ligand_entries(reader_opt, &unresolved).is_empty());
        assert!(extract_direct_metal_cof2_atom_contacts(reader_opt, &unresolved).is_none());
    }
}
