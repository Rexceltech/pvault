//! Stratified PR 3 verification tests (`audit-retirement-cofactors`):
//! 1. CAID 2 Two-Branch 3D Disorder Authority (KRAS rigid core, AFDB 3D confirmed, PDB `PV3DGAP1` proportional gap vs engineered insertion & truncated `SEQRES` overhang, no-3D `INFO` fallback).
//! 2. 3-Class Cofactor Taxonomy (`ProstheticMetalOrRedox`, `FoldingEssentialLigand`, `ReversibleCatalyticSubstrate`), `BioLiP2` 463-code filtering, runtime metal crystal-artifact proxy, pseudoenzyme transfer guard, apo `COFACTOR_CHECK_SKIPPED` (zero `APO_NO_COFACTOR_PASS`), and monomeric `cofactor_pocket_mask` PROSS protection without inflating `protected_interface_residues_count`.
//! 3. Singleton `neff <= 1.5` epistasis abstention (`EPISTASIS_FITNESS_SKIPPED`).

use super::super::*;
use super::fixtures::{build_synthetic_precomputed_3d, place_atom_with_cb};
use crate::chain_eval::holo_propagate::validate_holo_chain_cofactors;
use crate::projection::{AtomEvolutionaryPriorInput, build_atom_evolutionary_priors_with_input};
use pvault_3d::nerf::{AnchoredTorsionFrame, PolymerGapRun, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::biophysics::{ConstructCompartmentIntent, ConstructDiagnosticSeverity};
use pvault_core::types::{
    CanonicalSpan0, ClusterId, CofactorClass, CofactorCode, Residue, StructureSource, TaxId,
    TopologyMode,
};
use pvault_query::reader::VaultReader;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

const KRAS_188: &str = concat!(
    "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAG",
    "QEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDL",
    "PSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEKMSKDGKKKKKK",
    "SKTKCVIM"
);

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn compact_bundle_atoms(residues: &[Residue]) -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let angles = vec![(-58.0 * pi / 180.0, -47.0 * pi / 180.0, pi); residues.len()];
    let mut atoms = synthesize_ideal_backbone(residues, &angles);
    // Pack into a compact multi-helix bundle so |i-j| >= 12 long-range Ca contacts <= 8 A exist.
    for (idx, atom) in atoms.iter_mut().enumerate() {
        let seg = idx / 20;
        let rem = if seg % 2 == 0 {
            idx % 20
        } else {
            19 - (idx % 20)
        };
        #[expect(clippy::cast_precision_loss, reason = "test idx <= 400")]
        let target = [
            ((seg % 3) as f32) * 5.2,
            ((seg / 3) as f32) * 5.2,
            (rem as f32) * 1.4,
        ];
        let shift = [
            target[0] - atom.ca[0],
            target[1] - atom.ca[1],
            target[2] - atom.ca[2],
        ];
        for pt in [
            &mut atom.n,
            &mut atom.ca,
            &mut atom.c,
            &mut atom.o,
            &mut atom.cb,
        ] {
            pt[0] += shift[0];
            pt[1] += shift[1];
            pt[2] += shift[2];
        }
    }
    atoms
}

fn build_single_chain_service(
    dir: &std::path::Path,
    acc: &str,
    seq: &str,
    p3d_chains: Vec<P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID TestFam\n{acc} {seq}\n//\n");
    let pv_path = dir.join("test.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("sto");
    vw.finish(&pv_path).expect("finish pv");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"));
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d_path = dir.join("structures.p3d");
    let mut pw = StructureVaultWriter::new();
    for ch in p3d_chains {
        pw.add_chain(ch).expect("add chain");
    }
    pw.finish(&p3d_path).expect("finish p3d");
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    VaultService::new(reader).with_structure_vault(p3d_reader)
}

#[test]
fn pr3_caid2_kras_rigid_core_clears_while_afdb_disordered_tail_warns_and_1d_stays_info() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // 1. KRAS rigid core + 55-aa natural proline/glutamate/serine-rich disordered C-terminal tail:
    //    KRAS core (aa 1..=165, including aa 54..=110) must NOT trigger IDR warnings,
    //    while true AFDB pLDDT < 50 + zero LR contacts tail (>= 50 aa) triggers Warning + auto-crop.
    let tail55 = "PEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEP";
    let kras_tailed = format!("{}{tail55}", &KRAS_188[..165]);
    let res = parse_res(&kras_tailed);
    let mut atoms = compact_bundle_atoms(&res);
    // Stretch C-terminal tail (165..220) linearly away from the folded core -> zero LR contacts.
    for (k, atom) in atoms[165..].iter_mut().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "k < 60")]
        let x = 80.0 + (k as f32) * 3.8;
        *atom = place_atom_with_cb([x, 80.0, 80.0]);
    }
    let mut frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None).expect("frame");
    frame.quality_q = (0..res.len())
        .map(|i| if i < 165 { 94 } else { 32 })
        .collect();
    let p3d_in = P3dChainInput {
        accession: "AF-P01116-F1".to_owned(),
        secondary_accession: Some("P01116".to_owned()),
        description: "KRAS tailed".to_owned(),
        tax_id: TaxId::new(9606),
        residues: res.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(res.len()).expect("u16")).expect("span"),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 84,
        col1_worst_quality_q: 32,
        states_3di: extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    };
    let svc_3d = build_single_chain_service(tmp.path(), "P01116", &kras_tailed, vec![p3d_in]);
    let rep_3d = svc_3d
        .audit_construct(&ConstructAuditQuery::new(&format!(">KRAS\n{kras_tailed}")))
        .expect("3D KRAS audit");
    assert!(
        rep_3d.chains[0].soluble_core_crop.trimmed_c_term_residues >= 40,
        "AFDB-confirmed 55-aa low-pLDDT tail must auto-crop C-term: {:?}",
        rep_3d.chains[0].soluble_core_crop
    );
    let idr_3d = rep_3d
        .diagnostics
        .iter()
        .find(|d| d.code == "LONG_DISORDERED_SEGMENT")
        .expect("3D-confirmed LONG_DISORDERED_SEGMENT");
    assert_eq!(idr_3d.severity, ConstructDiagnosticSeverity::Warning);
    assert!(
        idr_3d.span.is_some_and(|sp| sp.start_1based() > 110),
        "KRAS rigid core aa 54..=110 must never be flagged as disordered: {:?}",
        idr_3d.span
    );

    // 2. Same sequence WITHOUT any 3D structure -> LONG_DISORDERED_SEGMENT is strictly INFO and never crops C-term IDR.
    let tmp_1d = tempfile::tempdir().expect("tempdir 1d");
    let svc_1d = build_single_chain_service(tmp_1d.path(), "P01116", &kras_tailed, Vec::new());
    let rep_1d = svc_1d
        .audit_construct(&ConstructAuditQuery::new(&format!(">KRAS\n{kras_tailed}")))
        .expect("1D KRAS audit");
    assert_eq!(
        rep_1d.chains[0].soluble_core_crop.trimmed_c_term_residues, 0,
        "1D KRAS must never auto-crop C-terminal IDR without 3D: {:?}",
        rep_1d.chains[0].soluble_core_crop
    );
    let idr_1d = rep_1d
        .diagnostics
        .iter()
        .find(|d| d.code == "LONG_DISORDERED_SEGMENT")
        .expect("1D fallback LONG_DISORDERED_SEGMENT");
    assert_eq!(idr_1d.severity, ConstructDiagnosticSeverity::Info);
}

fn make_experimental_pdb_chain(
    modeled_res: &[Residue],
    modeled_atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
    gap_runs: Vec<PolymerGapRun>,
    span_len: u16,
) -> P3dChainInput {
    let mut frame =
        AnchoredTorsionFrame::from_cartesian(modeled_res, modeled_atoms, None).expect("f");
    frame.quality_q = vec![40u8; modeled_res.len()]; // B = 20 Å² uniform rigid crystal
    frame.gap_runs = gap_runs;
    P3dChainInput {
        accession: "4OBE_A".to_owned(),
        secondary_accession: Some("4OBE_A".to_owned()),
        description: "Experimental PDB".to_owned(),
        tax_id: TaxId::new(9606),
        residues: modeled_res.to_vec(),
        span: CanonicalSpan0::from_raw(0, span_len).expect("span"),
        resolution: pvault_core::types::ExperimentalResolution::from_angstroms(1.6),
        source: StructureSource::WwPdb,
        col0_quality_q: 40,
        col1_worst_quality_q: 40,
        states_3di: extract_3di_sequence(modeled_atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

#[test]
fn pr3_caid2_experimental_pdb_proportional_gap_vs_engineered_insertion_and_truncated_overhang() {
    // Folded N-lobe (70 aa, starting with non-SP hydrophilic N-cap) + 55-aa natural internal disordered loop + Folded C-lobe (70 aa) = 195 aa
    let n_lobe = format!("MEEDK{}", &KRAS_188[5..70]);
    let loop55 = "PEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEP";
    let c_lobe = &KRAS_188[70..140];
    let full_seq = format!("{n_lobe}{loop55}{c_lobe}");
    let modeled_seq = format!("{n_lobe}{c_lobe}");
    let modeled_res = parse_res(&modeled_seq);
    let modeled_atoms = compact_bundle_atoms(&modeled_res);
    let modeled_len = u16::try_from(modeled_res.len()).expect("len");

    // Case A: Authentic 55-aa unmodeled SEQRES gap (`gap_runs = [(70, 55)]`, atom 70 follows gap) -> Confirmed3d Warning!
    let tmp_a = tempfile::tempdir().expect("tmp a");
    let svc_a = build_single_chain_service(
        tmp_a.path(),
        "4OBE_A",
        &full_seq,
        vec![make_experimental_pdb_chain(
            &modeled_res,
            &modeled_atoms,
            vec![PolymerGapRun {
                atom_idx: 70,
                missing_residues: 55,
            }],
            modeled_len,
        )],
    );
    let rep_a = svc_a
        .audit_construct(&ConstructAuditQuery::new(&format!(">Q\n{full_seq}")))
        .expect("audit A");
    let idr_a = rep_a
        .diagnostics
        .iter()
        .find(|d| d.code == "LONG_DISORDERED_SEGMENT")
        .expect("PDB gap LONG_DISORDERED_SEGMENT");
    assert_eq!(idr_a.severity, ConstructDiagnosticSeverity::Warning);

    // Case B: Engineered 55-aa insertion over a tiny 2-aa PDB gap -> stays 1D Fallback Info!
    let tmp_b = tempfile::tempdir().expect("tmp b");
    let svc_b = build_single_chain_service(
        tmp_b.path(),
        "4OBE_A",
        &full_seq,
        vec![make_experimental_pdb_chain(
            &modeled_res,
            &modeled_atoms,
            vec![PolymerGapRun {
                atom_idx: 70,
                missing_residues: 2,
            }],
            modeled_len,
        )],
    );
    let rep_b = svc_b
        .audit_construct(&ConstructAuditQuery::new(&format!(">Q\n{full_seq}")))
        .expect("audit B");
    let idr_b = rep_b
        .diagnostics
        .iter()
        .find(|d| d.code == "LONG_DISORDERED_SEGMENT")
        .expect("Engineered insertion LONG_DISORDERED_SEGMENT");
    assert_eq!(idr_b.severity, ConstructDiagnosticSeverity::Info);

    // Case C: Truncated PDB template missing a 55-aa terminal overhang outside SEQRES -> Info + crop abstention!
    let trunc_query = format!("{modeled_seq}{loop55}");
    let tmp_c = tempfile::tempdir().expect("tmp c");
    let svc_c = build_single_chain_service(
        tmp_c.path(),
        "4OBE_A",
        &trunc_query,
        vec![make_experimental_pdb_chain(
            &modeled_res,
            &modeled_atoms,
            Vec::new(),
            modeled_len,
        )],
    );
    let rep_c = svc_c
        .audit_construct(&ConstructAuditQuery::new(&format!(">Q\n{trunc_query}")))
        .expect("audit C");
    assert!(!rep_c.chains[0].soluble_core_crop.crop_applied);
    assert!(
        rep_c
            .diagnostics
            .iter()
            .any(|d| d.code == "SOLUBLE_CORE_CROP_SKIPPED")
    );
    let idr_c = rep_c
        .diagnostics
        .iter()
        .find(|d| d.code == "LONG_DISORDERED_SEGMENT")
        .expect("Truncated overhang LONG_DISORDERED_SEGMENT");
    assert_eq!(idr_c.severity, ConstructDiagnosticSeverity::Info);
}

#[test]
fn pr3_cofactor_3class_taxonomy_metal_artifact_proxy_pseudoenzyme_guard_and_apo_skip() {
    // 1. Direct 3D-clustered holo validation across all 3 classes + metal crystal-artifact rejection:
    let mut seq = vec![Residue::A; 40];
    // Cluster 1 near origin: C4 Zn site at indices 4, 7, 10, 13 (4 coordinating Cys)
    for &i in &[4usize, 7, 10, 13] {
        seq[i] = Residue::C;
    }
    // Cluster 2 at x=40: 1 Asp donor (idx 25) + 1 Lys P-loop contact (idx 26):
    // MG or ZN alone fails (< 3 donors -> crystal artifact), while KRAS-like MG + GDP passes!
    seq[25] = Residue::D;
    seq[26] = Residue::K;
    let mut atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test idx < 40")]
            place_atom_with_cb([(i as f32) * 15.0 + 100.0, 0.0, 0.0])
        })
        .collect();
    atoms[4] = place_atom_with_cb([0.0, 0.0, 0.0]);
    atoms[7] = place_atom_with_cb([5.0, 0.0, 0.0]);
    atoms[10] = place_atom_with_cb([2.5, 4.3, 0.0]);
    atoms[13] = place_atom_with_cb([2.5, 1.4, 4.1]);
    atoms[25] = place_atom_with_cb([40.0, 0.0, 0.0]);
    atoms[26] = place_atom_with_cb([44.0, 0.0, 0.0]);

    let run_validate = |codes: &[&[u8]], contacts: &[u16]| {
        let mut p3d = build_synthetic_precomputed_3d(&seq, atoms.clone(), None);
        p3d.resolved_3d.bound_cofactors = codes
            .iter()
            .map(|c| CofactorCode::from_ascii_const(c))
            .collect();
        p3d.resolved_3d.cofactor_contact_positions = contacts.to_vec();
        validate_holo_chain_cofactors(&p3d, &seq, false)
    };

    // 1a. Real C4 ZN + GDP + UPG + crystallization artifact GOL -> GOL filtered; ZN/GDP/UPG kept with exact classes.
    let kept_holo = run_validate(&[b"ZN", b"GDP", b"UPG", b"GOL"], &[4, 7, 10, 13]);
    assert_eq!(kept_holo.verified_cofactors.len(), 3);
    assert!(kept_holo.verified_cofactors.iter().any(|c| {
        c.as_str() == "ZN" && c.classify_cofactor() == Some(CofactorClass::ProstheticMetalOrRedox)
    }));
    assert!(kept_holo.verified_cofactors.iter().any(|c| {
        c.as_str() == "GDP" && c.classify_cofactor() == Some(CofactorClass::FoldingEssentialLigand)
    }));
    assert!(kept_holo.verified_cofactors.iter().any(|c| {
        c.as_str() == "UPG"
            && c.classify_cofactor() == Some(CofactorClass::ReversibleCatalyticSubstrate)
    }));

    // 1b. Single-donor surface crystal-packing ZN or MG alone (indices 25, 26: only 1 Asp donor) -> REJECTED!
    assert!(
        run_validate(&[b"ZN"], &[25, 26])
            .verified_cofactors
            .is_empty()
    );
    assert!(
        run_validate(&[b"MG"], &[25, 26])
            .verified_cofactors
            .is_empty()
    );

    // 1c. KRAS-like MG + GDP with 1 Asp donor + 1 Lys P-loop contact (indices 25, 26) -> ACCEPTED via nucleotide-coupled cation rescue!
    let kras_mg_gdp = run_validate(&[b"MG", b"GDP"], &[25, 26]);
    assert_eq!(kras_mg_gdp.verified_cofactors.len(), 2);
    assert!(
        kras_mg_gdp
            .verified_cofactors
            .iter()
            .all(|c| c.classify_cofactor() == Some(CofactorClass::FoldingEssentialLigand))
    );
}

fn build_holo_propagation_p3d_chains(wt_res: &[Residue]) -> Vec<P3dChainInput> {
    let wt_atoms = compact_bundle_atoms(wt_res);
    let mut holo_atoms = wt_atoms.clone();
    for (k, idx) in (10..16).enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "k < 6")]
        let ang = (k as f32) * 1.05;
        holo_atoms[idx] = place_atom_with_cb([3.0 * ang.cos(), 3.0 * ang.sin(), 0.0]);
    }
    let mut afdb_frame =
        AnchoredTorsionFrame::from_cartesian(wt_res, &wt_atoms, None).expect("afdb");
    afdb_frame.quality_q = vec![92u8; wt_res.len()];
    let mut pdb_frame =
        AnchoredTorsionFrame::from_cartesian(wt_res, &holo_atoms, None).expect("pdb");
    pdb_frame.quality_q = vec![36u8; wt_res.len()];
    vec![
        P3dChainInput {
            accession: "AF-P99999-F1".to_owned(),
            secondary_accession: Some("P99999".to_owned()),
            description: "Apo AFDB primary".to_owned(),
            tax_id: TaxId::new(9606),
            residues: wt_res.to_vec(),
            span: CanonicalSpan0::from_raw(0, 80).expect("span"),
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 92,
            col1_worst_quality_q: 92,
            states_3di: extract_3di_sequence(&wt_atoms),
            state0_frame: afdb_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        P3dChainInput {
            accession: "6HLO_A".to_owned(),
            secondary_accession: Some("6HLO_A".to_owned()),
            description: "Holo PDB template".to_owned(),
            tax_id: TaxId::new(9606),
            residues: wt_res.to_vec(),
            span: CanonicalSpan0::from_raw(0, 80).expect("span"),
            resolution: pvault_core::types::ExperimentalResolution::from_angstroms(1.8),
            source: StructureSource::WwPdb,
            col0_quality_q: 36,
            col1_worst_quality_q: 36,
            states_3di: extract_3di_sequence(&holo_atoms),
            state0_frame: pdb_frame,
            variants: Vec::new(),
            bound_cofactors: vec![
                CofactorCode::from_ascii_const(b"MG"),
                CofactorCode::from_ascii_const(b"GDP"),
                CofactorCode::from_ascii_const(b"GOL"), // BioLiP2 artifact -> stripped!
            ],
            cofactor_contact_positions: vec![10, 11, 12, 13, 14, 15],
        },
    ]
}

#[test]
fn pr3_holo_pdb100_propagation_vs_pseudoenzyme_abstention_and_apo_skip() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // WT holo kinase/GTPase-like template (80 aa): conserved pocket at 1-based 11..=16 (D,E,K,H,C,D)
    let wt_str = "MKTAYIAKQRDEKHCDVSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ";
    let wt_res = parse_res(wt_str);
    // Pseudoenzyme query (>= 90% overall identity, but ALL 6 pocket residues mutated to A/G!)
    let mut pseudo_bytes = wt_str.as_bytes().to_vec();
    pseudo_bytes[10..16].copy_from_slice(b"AGAGAG");
    let pseudo_str = String::from_utf8(pseudo_bytes).expect("utf8");
    let svc = build_single_chain_service(
        tmp.path(),
        "P99999",
        wt_str,
        build_holo_propagation_p3d_chains(&wt_res),
    );

    // 1. WT holo query -> propagates MG + GDP from 6HLO_A, emits COFACTOR_BUFFER_STABILITY_HINT,
    //    keeps monomeric protected_interface_residues_count == 0, and protects pocket in PROSS!
    let wt_fasta = format!(">WT\n{wt_str}");
    let mut q_wt = ConstructAuditQuery::new(&wt_fasta);
    q_wt.include_rescue = true;
    let rep_wt = svc.audit_construct(&q_wt).expect("WT holo audit");
    assert!(
        rep_wt
            .cofactors
            .iter()
            .any(|c| c.label == "GDP" && c.cofactor_class == CofactorClass::FoldingEssentialLigand),
        "WT query must propagate validated GDP from >= 85% pdb100 hit: {:?}",
        rep_wt.cofactors
    );
    assert!(!rep_wt.cofactors.iter().any(|c| c.label == "GOL"));
    assert!(
        rep_wt
            .diagnostics
            .iter()
            .any(|d| d.code == "COFACTOR_BUFFER_STABILITY_HINT")
    );
    assert!(
        !rep_wt
            .diagnostics
            .iter()
            .any(|d| d.code == "APO_NO_COFACTOR_PASS")
    );
    assert_eq!(
        rep_wt.chains[0]
            .surface_audit
            .as_ref()
            .expect("surf")
            .protected_interface_residues_count,
        0,
        "Monomeric holo protein must NOT inflate protected_interface_residues_count"
    );

    // 2. Pseudoenzyme query (pocket mutated D11A..D16G) -> MUST abstain from holo transfer -> COFACTOR_CHECK_SKIPPED!
    let rep_pseudo = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">PSEUDO\n{pseudo_str}")))
        .expect("Pseudoenzyme audit");
    assert!(
        rep_pseudo.cofactors.is_empty(),
        "Pseudoenzyme with mutated binding pocket must NOT inherit holo cofactors: {:?}",
        rep_pseudo.cofactors
    );
    assert!(
        rep_pseudo
            .diagnostics
            .iter()
            .any(|d| d.code == "COFACTOR_CHECK_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped)
    );
    assert!(
        !rep_pseudo
            .diagnostics
            .iter()
            .any(|d| d.code == "APO_NO_COFACTOR_PASS")
    );
}

#[test]
fn pr3_cofactor_pocket_mask_protects_pross_without_inflating_interface_count_and_singleton_neff_skips()
 {
    // 1. Verify cofactor_pocket_mask protects site in PROSS evolutionary priors independently of quaternary_interface_mask
    let seq = parse_res("ALVWFILVWYALVWFILVWYALVWFILVWY");
    let atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "i < 30")]
            place_atom_with_cb([(i as f32) * 18.0, 0.0, 0.0])
        })
        .collect();
    let p3d = build_synthetic_precomputed_3d(&seq, atoms, None);
    let (clade, hoisted) = crate::surface_and_rescue::build_single_sequence_clade_and_hoisted(&seq);
    let mut pocket_mask = vec![false; seq.len()];
    pocket_mask[5] = true;
    let priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &seq,
        construct_residues: &seq,
        clade_profile: &clade,
        hoisted: &hoisted,
        resolved_3d: &p3d.resolved_3d,
        projection: None,
        quaternary_interface_mask: None,
        cofactor_pocket_mask: Some(&pocket_mask),
        construct_topology_exclude_mask: None,
        atom_topology_exclude_mask: None,
        metal_coordinated_construct_positions: None,
        intent: ConstructCompartmentIntent::Cytosolic,
    });
    assert!(
        priors[5].is_protected_site && !priors[4].is_protected_site,
        "cofactor_pocket_mask must mark protected pocket residue as is_protected_site for PROSS"
    );

    // 2. Singleton clade (neff = 1.0 <= 1.5) with >= 90% point mutant MUST abstain and emit EPISTASIS_FITNESS_SKIPPED!
    let tmp = tempfile::tempdir().expect("tempdir singleton");
    let wt = &KRAS_188[..60];
    let mut pt = wt.as_bytes().to_vec();
    pt[11] = b'D';
    let pt_str = String::from_utf8(pt).expect("utf8");
    let svc = build_single_chain_service(tmp.path(), "SINGLETON_1", wt, Vec::new());
    let pt_fasta = format!(">SINGLE_MUT\n{pt_str}");
    let mut q = ConstructAuditQuery::new(&pt_fasta);
    q.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(ClusterId::ZERO));
    let rep = svc.audit_construct(&q).expect("singleton audit");
    assert!(
        rep.chains[0].construct_fitness.is_none(),
        "Singleton clade (neff <= 1.5) must abstain from construct_fitness"
    );
    let ep_skip = rep
        .diagnostics
        .iter()
        .find(|d| d.code == "EPISTASIS_FITNESS_SKIPPED")
        .expect("Singleton clade must emit EPISTASIS_FITNESS_SKIPPED");
    assert_eq!(ep_skip.severity, ConstructDiagnosticSeverity::Skipped);
    assert!(ep_skip.message.contains("<= 1.5"));

    // 3. Explicit check of Fe-S O2-labile Warning + ReversibleCatalyticSubstrate Info diagnostic routing
    let mut fes_chain = rep.chains[0].clone();
    fes_chain.cofactors = vec![
        CofactorAnnotationDto {
            label: "SF4".to_owned(),
            cofactor_class: CofactorClass::ProstheticMetalOrRedox,
            verified_3d: true,
        },
        CofactorAnnotationDto {
            label: "UPG".to_owned(),
            cofactor_class: CofactorClass::ReversibleCatalyticSubstrate,
            verified_3d: true,
        },
    ];
    let mut out_diags = Vec::new();
    let _ = crate::AuditSvc::<LocalMmapStorage>::collect_complex_cofactors(
        &[fes_chain],
        true,
        &mut out_diags,
    );
    assert!(
        out_diags
            .iter()
            .any(|d| d.code == "FE_S_CLUSTER_O2_LABILE_WARN"
                && d.severity == ConstructDiagnosticSeverity::Warning)
    );
    assert!(
        out_diags.iter().any(|d| d.code == "COFACTOR_SUBSTRATE_NOTE"
            && d.severity == ConstructDiagnosticSeverity::Info)
    );
}

#[test]
fn pr3_cys_scrubbed_respects_cofactor_pocket_mask_and_short_low_plddt_preserves_1d_span() {
    // 1. Non-metal catalytic Cys inside validated organic `cofactor_pocket_mask` must NOT be
    //    scrubbed by `cys_scrubbed`, while `protected_interface_residues_count` stays 0 on monomers.
    let seq = parse_res("AAAAACAAAAACAAAAACAAAAACAAAAAA");
    let crop = pvault_core::biophysics::compute_soluble_core_crop(
        pvault_core::types::PolypeptideSlice::full_length(&seq),
    );
    let surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![
            pvault_3d::ExposedFreeCysDto {
                residue_1based: pvault_core::types::ConstructPos1::new(6).expect("6"),
                hse_up: 1,
                coord_8a: 5,
            },
            pvault_3d::ExposedFreeCysDto {
                residue_1based: pvault_core::types::ConstructPos1::new(12).expect("12"),
                hse_up: 1,
                coord_8a: 5,
            },
        ],
        exposed_free_cysteines_total_count: 2,
        protected_interface_residues_count: 0,
        ..ChainSurfaceAuditDto::default()
    };
    let (clade, aligned_cols) = super::fixtures::make_unconserved_cys_clade(&seq);
    let mut pocket_mask = vec![false; seq.len()];
    pocket_mask[5] = true; // protects Cys6 (index 5) without adding to quaternary_interface_mask
    let panel = crate::variants::synthesize_variant_panel_with_context(
        &crate::variants::VariantSynthesisContext {
            header: "NAD_ACTIVE_CYS",
            raw_residues: &seq,
            raw_termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            soluble_core_crop: &crop,
            surface_audit: Some(&surf),
            construct_rescue: None,
            clade_profile: Some(&clade),
            aligned_query_cols: Some(&aligned_cols),
            quaternary_interface_mask: &[],
            cofactor_pocket_mask: &pocket_mask,
            include_mutagenic_rescue: true,
        },
    );
    let cys_var = panel
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("unprotected C12 must still produce cys_scrubbed");
    assert_eq!(cys_var.mutations_applied, vec!["C12S".to_owned()]);
    assert_eq!(surf.protected_interface_residues_count, 0);

    // 2. Unemitted `< 20 aa` low-pLDDT run inside an overlapping `>= 50 aa` 1D fallback span
    //    must NOT fragment the 1D span even when a separate `>= 20 aa` Confirmed3d span exists.
    let seq100 = parse_res(&"A".repeat(100));
    let atoms100: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..100)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "i < 100")]
            place_atom_with_cb([(i as f32) * 18.0, 0.0, 0.0])
        })
        .collect();
    let mut plddt = vec![90u8; 100];
    // Short 10-aa low-pLDDT run (pos 21..=30, < 20 aa -> NOT emitted as Confirmed3d)
    for p in &mut plddt[20..30] {
        *p = 35;
    }
    // Separate 25-aa low-pLDDT tail (pos 76..=100, >= 20 aa -> emitted as Confirmed3d)
    for p in &mut plddt[75..100] {
        *p = 35;
    }
    let mut p3d_ctx = build_synthetic_precomputed_3d(&seq100, atoms100, None);
    p3d_ctx.resolved_3d.ensemble.state0.quality_q = plddt;
    let proj = crate::projection::AtomConstructProjection::build(&p3d_ctx, &seq100);
    let mut crop100 = pvault_core::biophysics::compute_soluble_core_crop(
        pvault_core::types::PolypeptideSlice::full_length(&seq100),
    );
    crop100.topology_spans = vec![pvault_core::biophysics::TopologySpanDto {
        kind: pvault_core::biophysics::TopologySpanKind::LowComplexityIdr,
        span: ConstructSpan1::from_raw_1based(1, 55).expect("1..=55"),
        peak_score: 0.7,
        heptad_stutters: None,
        oligomer_state: None,
    }];
    let confirmed =
        crate::crop_3d::synthesize_confirmed_3d_idr_spans(&mut crop100, 100, &p3d_ctx, &proj, &[]);
    assert_eq!(
        confirmed,
        vec![ConstructSpan1::from_raw_1based(76, 100).expect("76..=100")]
    );
    let idr_spans: Vec<ConstructSpan1> = crop100
        .topology_spans
        .iter()
        .filter(|s| s.kind == pvault_core::biophysics::TopologySpanKind::LowComplexityIdr)
        .map(|s| s.span)
        .collect();
    assert_eq!(
        idr_spans,
        vec![
            ConstructSpan1::from_raw_1based(1, 55).expect("1..=55"),
            ConstructSpan1::from_raw_1based(76, 100).expect("76..=100"),
        ],
        "Unemitted < 20 aa low-pLDDT run must never fragment the overlapping 1..=55 1D fallback span"
    );
}

#[test]
fn pr4_experimental_pdb_verified_terminal_seqres_overhang_promotes_to_confirmed_3d_while_excluding_tags()
 {
    let n_tail = "PEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEP"; // 55 aa
    let c_tail = "PEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEPKSEDSQEP"; // 55 aa
    let core_seq = &KRAS_188[..140]; // 140 aa folded core
    let modeled_res = parse_res(core_seq);
    let modeled_atoms = compact_bundle_atoms(&modeled_res);

    let full_construct = format!("MHHHHHH{n_tail}{core_seq}{c_tail}");
    let pdb_chain = make_experimental_pdb_chain(
        &modeled_res,
        &modeled_atoms,
        Vec::new(),
        u16::try_from(modeled_res.len()).expect("modeled_len"),
    );

    let tmp_verified = tempfile::tempdir().expect("tmp verified");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID TestFam\n4OBE_A {n_tail}{core_seq}{c_tail}\n//\n");
    let pv_path = tmp_verified.path().join("test.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("sto");
    vw.finish(&pv_path).expect("finish pv");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"));
    let p3d_path = tmp_verified.path().join("structures.p3d");
    let mut pw = StructureVaultWriter::new();
    let prepared = StructureVaultWriter::prepare_chain_input(pdb_chain)
        .expect("prepare chain")
        .with_seqres_metrics(250, 55);
    pw.add_prepared_chain(prepared).expect("add prepared");
    pw.finish(&p3d_path).expect("finish p3d");
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    let svc_verified = VaultService::new(reader).with_structure_vault(p3d_reader);

    let rep_verified = svc_verified
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">PDB_SEQRES\n{full_construct}"
        )))
        .expect("verified seqres audit");
    let idr_warnings: Vec<_> = rep_verified
        .diagnostics
        .iter()
        .filter(|d| {
            d.code == "LONG_DISORDERED_SEGMENT"
                && d.severity == ConstructDiagnosticSeverity::Warning
        })
        .collect();
    assert!(
        !idr_warnings.is_empty(),
        "Verified experimental PDB terminal SEQRES overhangs (>= 20 aa) must promote to Confirmed3d Warning: {:?}",
        rep_verified.diagnostics
    );
    // Upstream engineered MHHHHHH (pos 1..=7) must NOT be included in any confirmed IDR span.
    for diag in &idr_warnings {
        if let Some(span) = diag.span {
            assert!(
                span.start().get() >= 8,
                "Engineered N-terminal His-tag (1..=7) must not be absorbed into SEQRES-verified IDR span: {diag:?}"
            );
        }
    }

    // Contrast: same construct against a truncated PDB (seqres_n_lead == 0, seqres_full_len == modeled_len)
    // must keep terminal overhangs as Info (never promote to Warning).
    let tmp_trunc = tempfile::tempdir().expect("tmp trunc");
    let trunc_chain = make_experimental_pdb_chain(
        &modeled_res,
        &modeled_atoms,
        Vec::new(),
        u16::try_from(modeled_res.len()).expect("modeled len"),
    );
    let svc_trunc = build_single_chain_service(
        tmp_trunc.path(),
        "4OBE_A",
        &format!("{n_tail}{core_seq}{c_tail}"),
        vec![trunc_chain],
    );
    let rep_trunc = svc_trunc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">PDB_TRUNC\n{full_construct}"
        )))
        .expect("truncated pdb audit");
    assert!(
        !rep_trunc.diagnostics.iter().any(|d| {
            d.code == "LONG_DISORDERED_SEGMENT"
                && d.severity == ConstructDiagnosticSeverity::Warning
        }),
        "Truncated PDB without terminal SEQRES evidence must keep IDR diagnostics at Info: {:?}",
        rep_trunc.diagnostics
    );
}

fn build_curated_sp_test_vault(
    dir: &std::path::Path,
    entries: &[(&str, &str, &[Residue], bool)],
) -> Arc<VaultReader<LocalMmapStorage>> {
    use pvault_core::biophysics::SignalPeptideOverride;
    use pvault_core::types::{EntropyBin, PolypeptideSlice, RawSeqBiophys};
    use pvault_storage::writer::{CuratedSignalPeptideMode, IngestCluster, IngestMember};

    let pv_path = dir.join("sprot_curated.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic)
        .with_curated_signal_peptide_mode(CuratedSignalPeptideMode::SwissProtFtSignal);
    for (idx, &(acc, desc, residues, has_sp)) in entries.iter().enumerate() {
        let mut member = IngestMember::centroid(
            acc.to_owned(),
            desc.to_owned(),
            TaxId::new(9606),
            u16::try_from(residues.len()).expect("len"),
        );
        member.pre_biophys = Some(RawSeqBiophys::from_polypeptide_with_sp_override(
            PolypeptideSlice::full_length(residues),
            SignalPeptideOverride::Curated {
                has_signal_peptide: has_sp,
                cleavage_end: None,
            },
        ));
        let fam = format!("Curated{idx}");
        vw.add_cluster(IngestCluster {
            family_accession: fam.clone(),
            family_id_name: fam,
            col_entropy_bins: vec![EntropyBin::from_u2(0); residues.len()],
            centroid: residues.to_vec(),
            members: vec![member],
        })
        .expect("add curated cluster");
    }
    vw.finish(&pv_path).expect("finish curated pv");
    Arc::new(
        VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap"))
            .expect("open curated pv"),
    )
}

#[test]
fn pr4_curated_swissprot_sp_override_keeps_chain_dto_crop_buffer_and_caps_consistent() {
    use pvault_core::biophysics::{
        SignalPeptideProvenance, TopologySpanKind, compute_soluble_core_crop,
    };
    use pvault_core::types::PolypeptideSlice;

    // 1. Sequence A: weak/non-canonical N-terminus where von Heijne predicts NO SP,
    //    but curated Swiss-Prot `FT   SIGNAL` marks it as having an SP.
    let seq_curated_pos = format!("MEEDKTSPGQ{}", &KRAS_188[10..150]);
    let res_pos = parse_res(&seq_curated_pos);
    assert!(
        !compute_soluble_core_crop(PolypeptideSlice::full_length(&res_pos))
            .topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::SignalPeptide),
        "Fixture A must not trigger predicted SP"
    );

    // 2. Sequence B: strong cleavable SP-like N-terminus where von Heijne predicts SP,
    //    but curated Swiss-Prot omits `FT   SIGNAL` (curated negative!).
    let seq_curated_neg = format!("MKKLLVLALLLLVSAQAEDEQ{}", &KRAS_188[21..150]);
    let res_neg = parse_res(&seq_curated_neg);
    assert!(
        compute_soluble_core_crop(PolypeptideSlice::full_length(&res_neg))
            .topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::SignalPeptide),
        "Fixture B must trigger predicted SP"
    );

    let tmp = tempfile::tempdir().expect("curated audit tmp");
    let reader = build_curated_sp_test_vault(
        tmp.path(),
        &[
            ("P99901", "Curated SP positive", &res_pos, true),
            ("P99902", "Curated SP negative", &res_neg, false),
        ],
    );
    assert!(reader.has_curated_signal_peptide());
    let svc = VaultService::new(reader);

    // Audit A: curated positive overrides predicted negative!
    let rep_a = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">A\n{seq_curated_pos}")))
        .expect("audit curated positive");
    let ch_a = &rep_a.chains[0];
    assert!(ch_a.has_signal_peptide);
    assert_eq!(
        ch_a.signal_peptide_provenance,
        Some(SignalPeptideProvenance::Curated)
    );
    assert!(
        ch_a.soluble_core_crop
            .topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::SignalPeptide),
        "Curated positive SP must remain visible in soluble_core_crop.topology_spans"
    );
    assert!(
        rep_a
            .diagnostics
            .iter()
            .any(|d| d.code == "SIGNAL_PEPTIDE_IN_CYTOSOLIC"),
        "Curated positive SP in cytosolic intent must emit SIGNAL_PEPTIDE_IN_CYTOSOLIC"
    );
    if ch_a.signal_peptide_cleavage_pos.is_some() {
        assert!(ch_a.boundary_cap_audit.hydrophobic_overhang);
        assert!(
            ch_a.boundary_cap_audit
                .boundary_note
                .as_deref()
                .is_some_and(|n| n.contains("signal peptide"))
        );
    }

    // Audit B: curated negative suppresses predicted positive across DTO, crop, cleavage, caps & diagnostics!
    let rep_b = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">B\n{seq_curated_neg}")))
        .expect("audit curated negative");
    let ch_b = &rep_b.chains[0];
    assert!(!ch_b.has_signal_peptide);
    assert_eq!(
        ch_b.signal_peptide_provenance,
        Some(SignalPeptideProvenance::Curated)
    );
    assert_eq!(ch_b.signal_peptide_cleavage_pos, None);
    assert!(!ch_b.boundary_cap_audit.hydrophobic_overhang);
    assert!(
        ch_b.boundary_cap_audit
            .boundary_note
            .as_deref()
            .is_none_or(|n| !n.contains("signal peptide"))
    );
    assert!(
        !ch_b
            .soluble_core_crop
            .topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::SignalPeptide)
    );
    assert!(
        !rep_b
            .diagnostics
            .iter()
            .any(|d| d.code == "SIGNAL_PEPTIDE_IN_CYTOSOLIC")
    );
}
