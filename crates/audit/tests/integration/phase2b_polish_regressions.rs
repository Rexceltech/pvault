//! Phase 2b (`audit-phase2-polish`) end-to-end integration tests:
//! - Item 1a: `P07550` 6-disulfide MW/A280 parity on `Membrane` intent (single authoritative 3D
//!   mature disulfide count; zero `DefaultByIntent` fallback; reduced `expressed_*` preserved).
//! - Item 2: `P04637` `6XRE_M` (`4.6 Å` cryo-EM) resolution gate on `exp_apo_negative` + bounded
//!   same-accession sibling `PV3DCOF2` prosthetic consensus (`ZN` -> `verified_3d: true`,
//!   `pdb_holo_occupancy`, and `MetalCoordinated` Cys protection; inhibitor/salt isolation intact).
//! - Item 3: `His6-TEV-R-<cargo>` vs `His6-TEV-G-<cargo>` Stage-2 `construct_fitness` parity while
//!   preserving `mature_span` starting at `R`.
//! - Item 5 & 6: Option C `sequence=<WT>` vs `parent=<WT>` bit-for-bit parity + multi-chain Rayon
//!   deterministic repeatability.
//! - Items 7–11: `HOST_EXPRESSION_INCOMPATIBILITY` (canonical leaders only, zero native-SP guessing),
//!   `EXPOSED_FREE_CYSTEINE_3D` (`Info` all intents), `ISOELECTRIC_CRASH_PH74` (`Info`) +
//!   `COMPLEX_BUFFER_PH_MISMATCH` (`Warning`), and `LONG_UNMODELED_OR_DISORDERED_3D` (`Info`,
//!   `>= 50 aa`, zero 1D fallback).

use crate::common::{
    ExperimentalP3dChainSpec, LigandContactSpec, TestBackboneGeometry, TestP3dChainSpec,
    TestP3dChainSpecExt, assert_coherent, build_deep_stockholm_cluster,
    build_deep_stockholm_cluster_cys_preserved, build_sto_p3d_service, build_sto_vault_service,
    make_experimental_chain_from_atoms, make_lig_contact, mutate_ascii, parse_res,
    place_atom_with_cb, synthesize_globular_backbone,
};
use pvault_audit::{
    AuditConflictCode, AuditObservationCode, AuditSkippedCode, CofactorProvenance,
    ConstructAuditQuery, VaultAuditExt,
};
use pvault_core::biophysics::{AaComposition, ConstructCompartmentIntent, ExpressionHost};
use pvault_core::epistasis::MutationalEffectClass;
use pvault_core::types::{CofactorCode, RawRefSeqSegment, Residue};
use pvault_storage::p3d::{StructureVaultReader, StructureVaultWriter};
use std::fmt::Write as _;
use std::sync::Arc;

const P53_DBD_LIKE_WT: &str = concat!(
    "SSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPP",
    "GTRVRAMAIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFR",
    "HSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVR",
    "VCACPGRDRRTEEENLRKKGEPHHELPPGSTKRALPNNT"
);

const CAH2_CARGO_120: &str = concat!(
    "SHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILN",
    "NGHAFNVEFDDSQDKAVLKGGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLV"
);

fn make_ref_seg(
    acc: &str,
    atom_start: u16,
    atom_end: u16,
    ref_start_1based: u16,
    ref_end_1based: u16,
) -> RawRefSeqSegment {
    RawRefSeqSegment {
        ref_accession: RawRefSeqSegment::encode_ref_accession(acc).expect("encode acc"),
        chain_atom_start: atom_start,
        chain_atom_end: atom_end,
        ref_start_1based,
        ref_end_1based,
        flags: 1,
        reserved: [0; 7],
    }
}

#[test]
fn item1a_membrane_13cys_3d_2_disulfides_zero_mw_a280_contradiction() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut wt_chars: Vec<char> = concat!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "VLLLLVLLLLVLLLLVLLLLVLLLVAGDQFEVVHSLAKWRQTIQELGKVDFATGYPLNSR",
        "KVDELAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKA"
    )
    .chars()
    .collect();
    for pos0 in [9, 24, 39, 54, 85, 92, 99, 106, 113, 120, 127, 134, 141] {
        wt_chars[pos0] = 'C';
    }
    let wt: String = wt_chars.into_iter().collect();
    let wt_res = parse_res(&wt);
    assert_eq!(wt_res.iter().filter(|&&r| r == Residue::C).count(), 13);

    // Place 2 exact disulfide pairs: (9, 24) and (39, 54) at 3.8 A Cb-Cb; spread all other atoms
    // far apart so exactly 2 disulfide pairs are proven in 3D.
    let mut atoms = Vec::with_capacity(wt.len());
    for i in 0..wt.len() {
        atoms.push(place_atom_with_cb([(i as f32) * 14.0, 0.0, 0.0]));
    }
    atoms[9] = place_atom_with_cb([500.0, 100.0, 0.0]);
    atoms[24] = place_atom_with_cb([503.8, 100.0, 0.0]);
    atoms[39] = place_atom_with_cb([600.0, 100.0, 0.0]);
    atoms[54] = place_atom_with_cb([603.8, 100.0, 0.0]);

    let sto = build_deep_stockholm_cluster_cys_preserved("GPCR_MEM", "P07550", &wt, &[]);
    let p3d_chain = make_experimental_chain_from_atoms(ExperimentalP3dChainSpec {
        accession: "6KR8_A",
        secondary_accession: Some("P07550"),
        seq: &wt,
        atoms: &atoms,
        resolution_a: 2.20,
        cofactors: Vec::new(),
        cofactor_contacts: Vec::new(),
    });
    let svc = build_sto_p3d_service(tmp.path(), &sto, vec![p3d_chain]);

    let mut q = ConstructAuditQuery::new(&wt);
    q.intent = ConstructCompartmentIntent::Membrane;
    let rep = svc.audit_construct(&q).expect("membrane audit");
    assert_coherent("item1a_membrane_13cys", &rep);

    let chain = &rep.chains[0];
    let sa = chain.surface_audit.as_ref().expect("surface_audit");
    assert_eq!(sa.disulfide_pairs_total_count, 2);
    let cp = chain.cleavage_profile.as_ref().expect("cleavage_profile");
    let em = chain.exact_mass.as_ref().expect("exact_mass");
    let expected_mat_avg = em
        .mature_reduced
        .as_ref()
        .map_or(em.expressed.average_da, |m| m.average_da);

    assert!(
        (f64::from(cp.mature_mw_da.expect("mature_mw_da")) - expected_mat_avg).abs() <= 0.01,
        "Membrane mature_mw_da ({:?}) must match reduced exact_mass ({expected_mat_avg}) within 0.01 Da",
        cp.mature_mw_da
    );
    let expected_a280_reduced =
        AaComposition::from_residues(&wt_res).extinction_coeff_280_reduced();
    assert_eq!(
        cp.mature_a280_molar, expected_a280_reduced,
        "Wave 15A: Membrane mature_a280_molar must remain strictly reduced Pace A280"
    );
    assert!(
        (f64::from(cp.expressed_mw_da.expect("expressed_mw_da")) - em.expressed.average_da).abs()
            <= 0.01,
        "INV-CORE-EXPRESSED-REDUCED-6: expressed_mw_da must stay reduced"
    );
}

fn build_high_neff_stockholm(fam_id: &str, centroid_acc: &str, centroid_seq: &str) -> String {
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n{centroid_acc} {centroid_seq}\n");
    for row in 0..36usize {
        let mut s = centroid_seq.as_bytes().to_vec();
        for (pos, b) in s.iter_mut().enumerate() {
            let h = ((row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (pos as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            .rotate_left(19);
            if h.is_multiple_of(3) {
                *b = alphabet[usize::try_from((h >> 8) % 20).unwrap_or(0)];
            }
        }
        let seq_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "DIV_{row:02} {seq_str}");
    }
    sto.push_str("//\n");
    sto
}

struct SiblingLigandBundle {
    cofs: Vec<CofactorCode>,
    contacts: Vec<u16>,
    ligs: Vec<pvault_storage::p3d::P3dLigandContactInput>,
}

fn prepare_p53_sibling_chain(
    acc: &str,
    seq: &str,
    at: &[pvault_3d::nerf::BackboneResidueAtoms],
    res_a: f32,
    seg: RawRefSeqSegment,
    bundle: SiblingLigandBundle,
) -> pvault_storage::p3d::PreparedP3dChain {
    let ch = TestP3dChainSpec::new(acc, seq)
        .secondary("P04637")
        .description(&format!("Experimental {acc}"))
        .resolution(res_a)
        .geometry(TestBackboneGeometry::CustomAtoms(at.to_vec()))
        .cofactors(bundle.cofs, bundle.contacts)
        .build();
    let prep = StructureVaultWriter::prepare_chain_input(ch)
        .expect("prepare p3d chain")
        .with_ref_segments(vec![seg]);
    if bundle.ligs.is_empty() {
        prep
    } else {
        prep.with_ligand_contacts(bundle.ligs)
    }
}

fn build_rep_4hje_contaminated_bundle(
    dbd_atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
    dbd_seq: &str,
    dbd_donor_atoms: &[u16],
) -> (
    Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    SiblingLigandBundle,
) {
    let zn = CofactorCode::from_ascii_const(b"ZN");
    let cu = CofactorCode::from_ascii_const(b"CU");
    let b22 = CofactorCode::from_ascii_const(b"B22");
    let dbd_extra_cys: Vec<u16> = parse_res(dbd_seq)
        .iter()
        .enumerate()
        .filter(|&(_, &r)| r == Residue::C)
        .map(|(i, _)| u16::try_from(i).expect("u16"))
        .filter(|a| !dbd_donor_atoms.contains(a))
        .take(3)
        .collect();
    assert_eq!(dbd_extra_cys.len(), 3);
    let mut rep_atoms = dbd_atoms.to_vec();
    let cu_coords = [
        [900.0, 200.0, 0.0],
        [903.7, 200.0, 0.0],
        [901.85, 203.2, 0.0],
    ];
    for (&local_a, &xyz) in dbd_extra_cys.iter().zip(&cu_coords) {
        rep_atoms[usize::from(local_a)] = place_atom_with_cb(xyz);
    }
    let mut contacts = dbd_donor_atoms.to_vec();
    contacts.extend_from_slice(&dbd_extra_cys);
    let bundle = SiblingLigandBundle {
        cofs: vec![zn, cu, b22],
        contacts,
        ligs: vec![
            make_lig_contact(LigandContactSpec {
                code: zn,
                donor_atom_count: 4,
                cys_donors: 4,
                his_asp_glu_donors: 0,
                min_dist_tenth_a: 23,
                flags: 0,
                contact_positions: dbd_donor_atoms.to_vec(),
            }),
            make_lig_contact(LigandContactSpec {
                code: cu,
                donor_atom_count: 3,
                cys_donors: 3,
                his_asp_glu_donors: 0,
                min_dist_tenth_a: 22,
                flags: 0,
                contact_positions: dbd_extra_cys.clone(),
            }),
            make_lig_contact(LigandContactSpec {
                code: b22,
                donor_atom_count: 1,
                cys_donors: 1,
                his_asp_glu_donors: 0,
                min_dist_tenth_a: 31,
                flags: 0,
                contact_positions: vec![dbd_extra_cys[0]],
            }),
        ],
    };
    (rep_atoms, bundle)
}

fn build_item2_p53_sibling_p3d_fixture(
    dir: &std::path::Path,
    full_wt: &str,
    dbd_start0: usize,
    dbd_seq: &str,
    dbd_donor_atoms: &[u16],
) -> Arc<StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>> {
    let mut full_atoms = Vec::with_capacity(full_wt.len());
    for i in 0..full_wt.len() {
        let angle = (i as f32) * 0.35;
        full_atoms.push(place_atom_with_cb([
            (i as f32) * 3.8,
            angle.sin() * 14.0,
            angle.cos() * 14.0,
        ]));
    }
    let tet_coords = [
        [800.0, 200.0, 0.0],
        [803.7, 200.0, 0.0],
        [801.85, 203.2, 0.0],
        [801.85, 201.1, 3.0],
    ];
    for (&local_a, &xyz) in dbd_donor_atoms.iter().zip(&tet_coords) {
        full_atoms[dbd_start0 + usize::from(local_a)] = place_atom_with_cb(xyz);
    }
    let dbd_atoms = &full_atoms[dbd_start0..dbd_start0 + dbd_seq.len()];
    let full_len_u16 = u16::try_from(full_wt.len()).expect("len");
    let dbd_start1 = u16::try_from(dbd_start0 + 1).expect("s1");
    let dbd_len_u16 = u16::try_from(dbd_seq.len()).expect("dbd len");
    let full_ref = make_ref_seg("P04637", 0, full_len_u16, 1, full_len_u16);
    let dbd_ref = make_ref_seg(
        "P04637",
        0,
        dbd_len_u16,
        dbd_start1,
        dbd_start1 + dbd_len_u16 - 1,
    );
    let tad_peptide_ref = make_ref_seg("P04637", 0, 20, 1, 20);
    let zn = CofactorCode::from_ascii_const(b"ZN");
    let empty_ligs = || SiblingLigandBundle {
        cofs: Vec::new(),
        contacts: Vec::new(),
        ligs: Vec::new(),
    };
    let zn_only_ligs = || SiblingLigandBundle {
        cofs: vec![zn],
        contacts: dbd_donor_atoms.to_vec(),
        ligs: vec![make_lig_contact(LigandContactSpec {
            code: zn,
            donor_atom_count: 4,
            cys_donors: 4,
            his_asp_glu_donors: 0,
            min_dist_tenth_a: 23,
            flags: 0,
            contact_positions: dbd_donor_atoms.to_vec(),
        })],
    };
    let (rep_4hje_atoms, rep_4hje_bundle) =
        build_rep_4hje_contaminated_bundle(dbd_atoms, dbd_seq, dbd_donor_atoms);

    let p3d_path = dir.join("p53_sibs.p3d");
    let mut writer = StructureVaultWriter::new();
    for prep in [
        prepare_p53_sibling_chain("6XRE_M", full_wt, &full_atoms, 4.60, full_ref, empty_ligs()),
        prepare_p53_sibling_chain("2OCJ_A", dbd_seq, dbd_atoms, 2.05, dbd_ref, zn_only_ligs()),
        prepare_p53_sibling_chain("1TUP_B", dbd_seq, dbd_atoms, 2.20, dbd_ref, zn_only_ligs()),
        prepare_p53_sibling_chain(
            "4HJE_A",
            dbd_seq,
            &rep_4hje_atoms,
            1.90,
            dbd_ref,
            rep_4hje_bundle,
        ),
        prepare_p53_sibling_chain("7BWN_A", dbd_seq, dbd_atoms, 4.50, dbd_ref, empty_ligs()),
        prepare_p53_sibling_chain(
            "1YCR_B",
            &full_wt[..20],
            &full_atoms[..20],
            1.80,
            tad_peptide_ref,
            empty_ligs(),
        ),
    ] {
        writer.add_prepared_chain(prep).expect("add prepared chain");
    }
    writer.finish(&p3d_path).expect("finish p3d");
    Arc::new(StructureVaultReader::open_path(&p3d_path).expect("open p3d"))
}

#[test]
fn item2_low_res_cryoem_sibling_zn_consensus_promotes_holo_and_protects_cys() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Mirror real full-length P04637 (N-term TAD + DBD + C-term CTD) so 4.6A cryo-EM `6XRE_M`
    // covers 100% (FullCoverage) while DBD crystals `2OCJ_A`/`1TUP_B`/`4HJE_A` cover ~60% (PartialCoverage).
    let n_tad = "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAP";
    let c_ctd = "KKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD";
    let full_wt = format!("{n_tad}{P53_DBD_LIKE_WT}{c_ctd}");
    let dbd_start0 = n_tad.len();
    let dbd_res = parse_res(P53_DBD_LIKE_WT);
    let dbd_donor_atoms: Vec<u16> = dbd_res
        .iter()
        .enumerate()
        .filter(|&(_, &r)| r == Residue::C)
        .map(|(i, _)| u16::try_from(i).expect("u16"))
        .take(4)
        .collect();
    assert_eq!(dbd_donor_atoms.len(), 4);

    let p3d_reader = build_item2_p53_sibling_p3d_fixture(
        tmp.path(),
        &full_wt,
        dbd_start0,
        P53_DBD_LIKE_WT,
        &dbd_donor_atoms,
    );
    let sto = build_deep_stockholm_cluster_cys_preserved("P53_FAM", "P04637", &full_wt, &[]);
    let svc =
        build_sto_vault_service(tmp.path(), "p53_vault", &sto).with_structure_vault(p3d_reader);
    svc.prewarm_p3d_join_index();

    // Pillar A: unpinned full-length p53 prefers high-res X-ray DBD (`4HJE_A`) over 4.6 Å `6XRE_M`.
    let unpinned_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&full_wt))
        .expect("p53 unpinned audit");
    assert_coherent("item2_p53_unpinned_prefers_highres_dbd", &unpinned_rep);
    assert_eq!(
        unpinned_rep.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("4HJE_A")
    );
    // Explicit `>6XRE_M` pin exercises low-res sibling Zn consensus (`3/3 PDB`) + Pillar D guard.
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">6XRE_M\n{full_wt}\n")))
        .expect("p53 pinned 6XRE_M audit");
    assert_coherent("item2_p53_6xre_sibling_zn", &rep);
    let chain = &rep.chains[0];
    let sa = chain.surface_audit.as_ref().expect("surface_audit");
    assert_eq!(sa.template_accession.as_deref(), Some("6XRE_M"));
    assert!(rep.has_skipped_code(AuditSkippedCode::Surface3dSkipped));
    let zn_cof = chain
        .cofactors
        .iter()
        .find(|c| c.label.contains("Zn") || c.label.contains("ZN"))
        .expect("ZN cofactor must be rescued by same-accession sibling consensus");
    assert!(zn_cof.verified_3d, "Sibling-rescued ZN must be verified_3d");
    assert_eq!(zn_cof.provenance, CofactorProvenance::PdbHolo);
    let hint_msg = rep
        .observations
        .iter()
        .find(|i| i.code == AuditObservationCode::CofactorSupplementationHint)
        .map_or("", |i| i.message.as_str());
    assert!(
        hint_msg.contains("3/3 PDB"),
        "COFACTOR_SUPPLEMENTATION_HINT must report 3/3 PDB holo occupancy (excluding ion-blind 4.5A cryo-EM and unrelated TAD apo), got: {hint_msg}"
    );

    // Pillar D (> 3.50 Å): low-res `6XRE_M` abstains from free-Cys exposure while strictly
    // protecting only the 4 consensus ZN-coordinating cysteines (not the 3 CU/B22 cysteines).
    assert_eq!(
        sa.metal_coordinated_cysteines_count, 4,
        "Only the 4 consensus ZN donors may be classified MetalCoordinated (CU/B22 must not mask extra Cys)"
    );
    assert!(
        sa.exposed_free_cysteines.is_empty(),
        "Pillar D (> 3.50 Å) must abstain from exposed_free_cysteines on 4.6 Å 6XRE_M"
    );

    // INV-3 / INV-CORE-METAL-INHIBITOR-ISO-4 isolation: co-crystallized non-consensus `CU`
    // (1/3 PDB) and inhibitor `B22` on highest-res representative `4HJE_A` MUST NOT leak into
    // `chain.cofactors` during sibling rescue onto `6XRE_M`, and `B22` never leaks on `4HJE_A`.
    assert!(
        !chain
            .cofactors
            .iter()
            .any(|cf| cf.label.contains("CU") || cf.label.contains("B22")),
        "pinned_6xre: non-consensus CU and inhibitor B22 must not leak into cofactors: {:?}",
        chain.cofactors
    );
    assert!(
        unpinned_rep.chains[0]
            .cofactors
            .iter()
            .any(|cf| cf.label.contains("ZN") || cf.label.contains("Zn")),
        "unpinned_4hje must retain physiological ZN cofactor"
    );
    let b22 = unpinned_rep.chains[0]
        .cofactors
        .iter()
        .find(|cf| cf.label == "B22")
        .expect("unpinned_4hje must surface primary inhibitor B22 transparently");
    assert_eq!(
        b22.tier,
        pvault_audit::CofactorEvidenceTier::SmallMoleculeOrInhibitor,
        "unpinned_4hje B22 must be SmallMoleculeOrInhibitor (never biological)"
    );
}

#[test]
fn item3_his6_tev_r_vs_g_stage2_fitness_parity_preserves_mature_span() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = build_high_neff_stockholm("CAH2_FAM", "P00918", CAH2_CARGO_120);
    let svc = build_sto_vault_service(tmp.path(), "tev_scar", &sto);

    let seq_g = format!("MGSSHHHHHHSSGENLYFQG{CAH2_CARGO_120}");
    let seq_r = format!("MGSSHHHHHHSSGENLYFQR{CAH2_CARGO_120}");
    let mut q_g = ConstructAuditQuery::new(&seq_g);
    q_g.parent = Some("P00918");
    let mut q_r = ConstructAuditQuery::new(&seq_r);
    q_r.parent = Some("P00918");
    let rep_g = svc.audit_construct(&q_g).expect("His6-TEV-G audit");
    let rep_r = svc.audit_construct(&q_r).expect("His6-TEV-R audit");
    assert_coherent("item3_tev_g", &rep_g);
    assert_coherent("item3_tev_r", &rep_r);

    let cg = &rep_g.chains[0];
    let cr = &rep_r.chains[0];
    assert_eq!(cg.cluster_id, cr.cluster_id, "Identical cluster_id");
    let fg = cg.construct_fitness.as_ref().expect("TEV-G fitness");
    let fr = cr.construct_fitness.as_ref().expect("TEV-R fitness");
    assert_eq!(fg.mutated_positions, 0);
    assert_eq!(fr.mutated_positions, 0);
    assert_eq!(fg.effect_class, Some(MutationalEffectClass::NearlyNeutral));
    assert_eq!(fr.effect_class, Some(MutationalEffectClass::NearlyNeutral));
    assert!((fg.delta_e_total - fr.delta_e_total).abs() <= 1e-6);

    let cpr = cr.cleavage_profile.as_ref().expect("TEV-R cleavage");
    assert_eq!(
        cpr.neo_n_terminus, 'R',
        "His6-TEV-R must preserve physical mature_span starting at P1' Arg"
    );
    assert_eq!(
        cpr.mature_span.map(|s| s.start_1based()),
        Some(20),
        "His6-TEV-R mature_span must begin at residue 20 ('R')"
    );
}

#[test]
fn item5_option_c_sequence_vs_parent_parity_and_item6_multichain_rayon_determinism() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let chain_b = mutate_ascii(P53_DBD_LIKE_WT, &[(5, b'A'), (20, b'L')]);
    let chain_c = mutate_ascii(CAH2_CARGO_120, &[(3, b'A'), (15, b'V'), (40, b'I')]);
    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("CAH2_FAM", "P00918", CAH2_CARGO_120, &[]),
        build_deep_stockholm_cluster("P53_FAM", "P04637", P53_DBD_LIKE_WT, &[]),
    );
    let svc = build_sto_vault_service(tmp.path(), "optc_rayon", &sto);

    let rep_seq = svc
        .audit_construct(&ConstructAuditQuery::new(CAH2_CARGO_120))
        .expect("sequence audit");
    let mut q_par = ConstructAuditQuery::new("");
    q_par.parent = Some("P00918");
    let rep_par = svc.audit_construct(&q_par).expect("parent audit");
    assert_eq!(
        serde_json::to_string(&rep_seq.chains[0].construct_fitness).expect("ser"),
        serde_json::to_string(&rep_par.chains[0].construct_fitness).expect("ser"),
        "Option C must keep sequence=<WT> and parent=<WT> bit-identical"
    );
    assert_eq!(
        rep_seq.chains[0].cluster_neff, rep_par.chains[0].cluster_neff,
        "Option C must keep sequence=<WT> and parent=<WT> cluster_neff identical"
    );
    assert_eq!(
        rep_seq.chains[0].msa_neff, rep_par.chains[0].msa_neff,
        "Option C must keep sequence=<WT> and parent=<WT> msa_neff identical"
    );

    let fasta_4 =
        format!(">c1\n{CAH2_CARGO_120}\n>c2\n{P53_DBD_LIKE_WT}\n>c3\n{chain_b}\n>c4\n{chain_c}\n");
    let r1 = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_4))
        .expect("rayon run 1");
    let r2 = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_4))
        .expect("rayon run 2");
    assert_coherent("item6_multichain_rayon", &r1);
    assert_eq!(
        serde_json::to_string(&r1).expect("ser r1"),
        serde_json::to_string(&r2).expect("ser r2"),
        "Multi-chain Rayon parallel evaluation must be 100% byte-deterministic"
    );
}

#[test]
fn items7_and_10_native_sp_negative_and_isoelectric_buffer_hazards() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // Item 7 negative: Native non-canonical eukaryotic SP under explicit `host = EColi` must NEVER
    // emit `HOST_EXPRESSION_INCOMPATIBILITY` (zero native-SP taxonomy guessing).
    let native_sp_seq = format!("MAALLLLVVVLLLAAAPALA{CAH2_CARGO_120}");
    let sto_sp = build_deep_stockholm_cluster("NATIVE_SP", "P99901", CAH2_CARGO_120, &[]);
    let svc_sp = build_sto_vault_service(tmp.path(), "native_sp", &sto_sp);
    let mut q_sp = ConstructAuditQuery::new(&native_sp_seq);
    q_sp.intent = ConstructCompartmentIntent::Secreted;
    q_sp.host = Some(ExpressionHost::EColi);
    let rep_sp = svc_sp.audit_construct(&q_sp).expect("native sp audit");
    assert!(
        !rep_sp
            .conflicts
            .iter()
            .any(|i| i.code == AuditConflictCode::HostExpressionIncompatibility),
        "Native non-canonical SP must NOT trigger HOST_EXPRESSION_INCOMPATIBILITY"
    );

    // Item 10: Single-chain near-pH-7.4 pI emits `ISOELECTRIC_CRASH_PH74`, and 3-subunit
    // heteromer spanning pIs ~6.45, ~7.40, ~8.25 (covering all of [6.00, 8.50]) emits
    // `COMPLEX_BUFFER_PH_MISMATCH`. Use interspersed `H` residues to avoid poly-His tag/SEG hits.
    let pi_low = format!("M{}{}", "AAALLLVVVGGG".repeat(5), "EEEDDDHKKKRRR");
    let pi_mid = format!("M{}{}", "AALHVGAALHVG".repeat(10), "EEEDDDKKKRRR");
    let pi_high = format!("M{}{}", "AAALLLVVVGGG".repeat(5), "EEDDDKKKRRR");
    let rep_mid = svc_sp
        .audit_construct(&ConstructAuditQuery::new(&pi_mid))
        .expect("pi_mid audit");
    let mid_pi = rep_mid.chains[0]
        .buffer_audit
        .as_ref()
        .expect("buffer_audit")
        .active_pi;
    assert!(
        (mid_pi - 7.4).abs() <= 0.50,
        "Test sequence pi_mid must fall in [6.90, 7.90], got {mid_pi}"
    );
    let crash_issues: Vec<_> = rep_mid
        .observations
        .iter()
        .filter(|i| i.code == AuditObservationCode::IsoelectricCrashPh74)
        .collect();
    assert_eq!(crash_issues.len(), 1);

    let fasta_3 = format!(">sub1\n{pi_low}\n>sub2\n{pi_mid}\n>sub3\n{pi_high}\n");
    let rep_3 = svc_sp
        .audit_construct(&ConstructAuditQuery::new(&fasta_3))
        .expect("3-chain conflict audit");
    let conflict_issues: Vec<_> = rep_3
        .observations
        .iter()
        .filter(|i| i.code == AuditObservationCode::ComplexBufferPhMismatch)
        .collect();
    assert_eq!(
        conflict_issues.len(),
        1,
        "3-subunit complex covering [6.00..8.50] must emit COMPLEX_BUFFER_PH_MISMATCH (pIs: {:?})",
        rep_3
            .chains
            .iter()
            .map(|c| c.buffer_audit.as_ref().map(|b| b.active_pi))
            .collect::<Vec<_>>()
    );

    // Homomer MUST NOT emit COMPLEX_BUFFER_PH_MISMATCH
    let fasta_homo = format!(">h1\n{pi_mid}\n>h2\n{pi_mid}\n");
    let rep_homo = svc_sp
        .audit_construct(&ConstructAuditQuery::new(&fasta_homo))
        .expect("homomer audit");
    assert!(
        !rep_homo
            .observations
            .iter()
            .any(|i| i.code == AuditObservationCode::ComplexBufferPhMismatch),
        "Homomer must NOT emit COMPLEX_BUFFER_PH_MISMATCH"
    );
}

#[test]
fn items9_and_11_exposed_free_cys_and_long_unmodeled_3d_info_gates() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto_sp = build_deep_stockholm_cluster("NATIVE_SP", "P99901", CAH2_CARGO_120, &[]);
    let svc_sp = build_sto_vault_service(tmp.path(), "native_sp", &sto_sp);

    let tail_60 = "GSDQEPSQAKTSGSDQEPSQAKTSGSDQEPSQAKTSGSDQEPSQAKTSGSDQEPSQAKTS";
    let with_tail = format!("{CAH2_CARGO_120}{tail_60}");
    let atoms_120 = synthesize_globular_backbone(&parse_res(CAH2_CARGO_120));
    // Place two exposed surface positions cleanly on the outer shell for Item 9.
    let mut atoms_120_cys = atoms_120.clone();
    atoms_120_cys[30] = place_atom_with_cb([200.0, 0.0, 0.0]);
    atoms_120_cys[90] = place_atom_with_cb([220.0, 0.0, 0.0]);
    let dir_tail = tmp.path().join("tail3d");
    std::fs::create_dir_all(&dir_tail).expect("mkdir");
    let sto_tail = build_deep_stockholm_cluster("CAH2_TAIL", "P00918", CAH2_CARGO_120, &[]);
    let p3d_120 = make_experimental_chain_from_atoms(ExperimentalP3dChainSpec {
        accession: "2CBA_A",
        secondary_accession: Some("P00918"),
        seq: CAH2_CARGO_120,
        atoms: &atoms_120,
        resolution_a: 1.54,
        cofactors: Vec::new(),
        cofactor_contacts: Vec::new(),
    });
    let svc_tail = build_sto_p3d_service(&dir_tail, &sto_tail, vec![p3d_120]);
    let rep_tail = svc_tail
        .audit_construct(&ConstructAuditQuery::new(&with_tail))
        .expect("tail 3d audit");
    assert_coherent("item11_long_unmodeled_3d", &rep_tail);
    let long_unmod: Vec<_> = rep_tail
        .observations
        .iter()
        .filter(|i| i.code == AuditObservationCode::LongUnmodeledOrDisordered3d)
        .collect();
    assert_eq!(
        long_unmod.len(),
        1,
        "60-aa unmodeled 3D tail must emit LONG_UNMODELED_OR_DISORDERED_3D"
    );

    // 1D-only (no 3D vault) must emit ZERO LONG_UNMODELED_OR_DISORDERED_3D.
    let rep_tail_1d = svc_sp
        .audit_construct(&ConstructAuditQuery::new(&with_tail))
        .expect("tail 1d audit");
    assert!(
        !rep_tail_1d
            .observations
            .iter()
            .any(|i| i.code == AuditObservationCode::LongUnmodeledOrDisordered3d),
        "1D-only chain (surface_audit = None) must NOT emit LONG_UNMODELED_OR_DISORDERED_3D"
    );

    // Item 9: Exposed free Cys emits observation across all 3 intents without Surface3dSkipped.
    let mut cys_seq_chars: Vec<char> = CAH2_CARGO_120.chars().collect();
    cys_seq_chars[30] = 'C';
    cys_seq_chars[90] = 'C';
    let cys_seq: String = cys_seq_chars.into_iter().collect();
    let dir_cys = tmp.path().join("cys3d");
    std::fs::create_dir_all(&dir_cys).expect("mkdir");
    let sto_cys = build_deep_stockholm_cluster_cys_preserved("CYS_FAM", "P88801", &cys_seq, &[]);
    let p3d_cys = make_experimental_chain_from_atoms(ExperimentalP3dChainSpec {
        accession: "8CYS_A",
        secondary_accession: Some("P88801"),
        seq: &cys_seq,
        atoms: &atoms_120_cys,
        resolution_a: 1.80,
        cofactors: Vec::new(),
        cofactor_contacts: Vec::new(),
    });
    let svc_cys = build_sto_p3d_service(&dir_cys, &sto_cys, vec![p3d_cys]);
    for intent in [
        ConstructCompartmentIntent::Cytosolic,
        ConstructCompartmentIntent::Secreted,
        ConstructCompartmentIntent::Membrane,
    ] {
        let mut q = ConstructAuditQuery::new(&cys_seq);
        q.intent = intent;
        let rep = svc_cys.audit_construct(&q).expect("cys 3d audit");
        let sa = rep.chains[0]
            .surface_audit
            .as_ref()
            .expect("factual 3D surface_audit");
        assert!(
            sa.exposed_free_cysteines_total_count >= 1,
            "factual surface_audit must retain exposed free Cys on {intent:?}"
        );
        assert!(
            !rep.has_skipped_code(AuditSkippedCode::Surface3dSkipped),
            "3D surface audit must not trigger SURFACE_3D_SKIPPED on {intent:?}"
        );
    }
}
