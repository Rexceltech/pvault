use super::super::{Geometry3dQuery, VaultService};
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::types::{
    CanonicalSpan0, P3dChainId, Residue, SeqId, StructureSource, TaxId, TopologyMode,
};
use pvault_storage::p3d::format::P3dChainInput;
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::p3d::writer::StructureVaultWriter;
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
use std::sync::Arc;

#[test]
fn partial_length_experimental_pdb_construct_admitted_in_p3djoin_and_evaluated() {
    let dir = tempfile::tempdir().unwrap();
    let pvault_path = dir.path().join("uniprot_test.pvault");
    let p3d_path = dir.path().join("pdb_test.p3d");

    // Full-length 60-aa sequence in .pvault (`sp|P04637|P53_HUMAN`), while the experimental PDB
    // chain (`1TUP_A`) only covers residues 11..=40 (30 aa, `0 < span_len < seq_len`).
    let full_seq_bytes = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let full_residues: Vec<Residue> = full_seq_bytes
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let construct_residues = full_residues[10..40].to_vec();

    let mut v_writer = VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(dir.path());
    v_writer
        .add_cluster(IngestCluster {
            family_accession: "sp|P04637|P53_HUMAN".to_owned(),
            family_id_name: String::new(),
            centroid: full_residues.clone(),
            col_entropy_bins: Vec::new(),
            members: vec![IngestMember::centroid(
                "sp|P04637|P53_HUMAN".to_owned(),
                "Cellular tumor antigen p53 OS=Homo sapiens OX=9606 GN=TP53 PE=1 SV=4".to_owned(),
                TaxId::new(9606),
                u16::try_from(full_residues.len()).unwrap(),
            )],
        })
        .unwrap();
    v_writer.finish(&pvault_path).unwrap();

    let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); construct_residues.len()];
    let atoms = synthesize_ideal_backbone(&construct_residues, &angles);
    let states_3di = extract_3di_sequence(&atoms);
    let state0_frame =
        AnchoredTorsionFrame::from_cartesian(&construct_residues, &atoms, None).unwrap();

    let mut p3d_writer = StructureVaultWriter::new().with_spool_dir(dir.path());
    p3d_writer
        .add_chain(P3dChainInput {
            accession: "1TUP_A".to_owned(),
            secondary_accession: Some("P04637".to_owned()),
            description: "TUMOR SUPPRESSOR P53 COMPLEXED WITH DNA".to_owned(),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(10, u16::try_from(construct_residues.len()).unwrap())
                .unwrap(),
            resolution: None,
            source: StructureSource::WwPdb,
            col0_quality_q: 40,
            col1_worst_quality_q: 48,
            residues: construct_residues.clone(),
            states_3di,
            state0_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .unwrap();
    p3d_writer.finish(&p3d_path).unwrap();

    let v_reader = Arc::new(
        VaultReader::open(pvault_storage::backend::LocalMmapStorage::open(&pvault_path).unwrap())
            .unwrap(),
    );
    let p3d_reader = Arc::new(StructureVaultReader::open_path(&p3d_path).unwrap());
    let svc = VaultService::new(v_reader).with_structure_vault(p3d_reader);

    // 1. `.p3djoin` must admit SeqId(0) -> P3dChainId(0) even though span_len (30) < seq_len (60).
    let resolved_chain = svc.resolve_p3d_chain_for_seq(SeqId::new(0).unwrap());
    assert_eq!(resolved_chain.map(|e| e.chain_id), P3dChainId::new(0));

    // 2. `measure_3d_by_accession` must succeed over the 30-aa construct without a 60 vs 30 length error.
    let geom = svc.measure_3d_by_accession("P04637", Vec::new()).unwrap();
    assert_eq!(geom.seq_len, 30);

    // 3. `export_sequence_pdb` must succeed and emit ATOM lines for the 30-aa construct.
    let pdb_text = svc.export_sequence_pdb(SeqId::new(0).unwrap(), 0).unwrap();
    assert!(pdb_text.contains("ATOM      1  N   "));
}

fn make_synthetic_p3d_chain(
    acc: &str,
    sec: &str,
    seq: &[Residue],
    src: StructureSource,
    res_ang: Option<f32>,
    plddt: u8,
) -> P3dChainInput {
    use pvault_core::types::ExperimentalResolution;
    let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); seq.len()];
    let atoms = synthesize_ideal_backbone(seq, &angles);
    let states_3di = extract_3di_sequence(&atoms);
    let state0_frame = AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).unwrap();
    let col0_q = if src.is_experimental() { 40 } else { plddt };
    P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: Some(sec.to_owned()),
        description: format!("Chain {acc}"),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).unwrap()).unwrap(),
        resolution: res_ang.and_then(ExperimentalResolution::from_angstroms),
        source: src,
        col0_quality_q: col0_q,
        col1_worst_quality_q: col0_q,
        residues: seq.to_vec(),
        states_3di,
        state0_frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

#[test]
fn coverage_tier_priority_ranks_full_length_and_folded_domains_ahead_of_high_res_peptide_fragments()
{
    use pvault_storage::p3d::ChainCoverageTier;

    assert_eq!(
        ChainCoverageTier::from_lengths(393, Some(393)),
        ChainCoverageTier::FullOrNearFull
    );
    assert_eq!(
        ChainCoverageTier::from_lengths(197, Some(393)),
        ChainCoverageTier::FoldedDomain
    );
    assert_eq!(
        ChainCoverageTier::from_lengths(14, Some(393)),
        ChainCoverageTier::PeptideFragment
    );

    let dir = tempfile::tempdir().unwrap();
    let p3d_path = dir.path().join("p53_tier.p3d");
    let full_residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .cycle()
        .take(100)
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();

    let mut p3d_writer = StructureVaultWriter::new().with_spool_dir(dir.path());
    p3d_writer
        .add_chain(make_synthetic_p3d_chain(
            "9C5S_A",
            "P04637",
            &full_residues[0..14],
            StructureSource::WwPdb,
            Some(1.10),
            85,
        ))
        .unwrap();
    p3d_writer
        .add_chain(make_synthetic_p3d_chain(
            "8RBC_A",
            "P04637",
            &full_residues[20..70],
            StructureSource::WwPdb,
            Some(2.10),
            80,
        ))
        .unwrap();
    p3d_writer
        .add_chain(make_synthetic_p3d_chain(
            "P04637",
            "P53_HUMAN",
            &full_residues,
            StructureSource::AfdbSwissProt,
            None,
            75,
        ))
        .unwrap();
    p3d_writer.finish(&p3d_path).unwrap();

    let p3d_reader = Arc::new(StructureVaultReader::open_path(&p3d_path).unwrap());
    let top_resolved = p3d_reader
        .resolve_and_load_chain_by_selector("sp|P04637|P53_HUMAN")
        .unwrap();
    assert_eq!(top_resolved.accession, "P04637");
    assert_eq!(top_resolved.residues.len(), 100);

    let linked_from_primary =
        p3d_reader.resolve_linked_chains(&top_resolved, Some("sp|P04637|P53_HUMAN"));
    assert_eq!(
        linked_from_primary
            .iter()
            .map(|h| h.accession.as_str())
            .collect::<Vec<_>>(),
        vec!["P04637", "8RBC_A", "9C5S_A"]
    );
    assert_eq!(linked_from_primary[0].chain_id, top_resolved.chain_id.get());

    let domain_cid_sel = format!("chain_{}", linked_from_primary[1].chain_id);
    let switched_domain = p3d_reader
        .resolve_and_load_chain_by_selector(&domain_cid_sel)
        .unwrap();
    assert_eq!(switched_domain.accession, "8RBC_A");
    let linked_from_sibling =
        p3d_reader.resolve_linked_chains(&switched_domain, Some(&domain_cid_sel));
    assert_eq!(
        linked_from_sibling
            .iter()
            .map(|h| h.accession.as_str())
            .collect::<Vec<_>>(),
        vec!["P04637", "8RBC_A", "9C5S_A"]
    );
}

fn write_gapped_pfam_and_p3d_fixture(
    pvault_path: &std::path::Path,
    p3d_path: &std::path::Path,
    spool_dir: &std::path::Path,
) -> (Vec<Residue>, Vec<Residue>) {
    use pvault_3d::state3di::extract_3di_sequence_with_gaps;
    use pvault_core::types::PolymerGapRun;

    let canonical_120: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .cycle()
        .take(120)
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let mut modeled_82 = canonical_120[24..80].to_vec();
    modeled_82.extend_from_slice(&canonical_120[94..120]);
    let dom_post_26 = canonical_120[94..120].to_vec();
    let dom_straddle_96 = canonical_120[24..120].to_vec();

    let mut v_writer = VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(spool_dir);
    for (fam_acc, fam_name, centroid, member_acc, seq_len) in [
        (
            "PF99991.1",
            "PostGapDom",
            &dom_post_26,
            "GAP1_HUMAN/95-120",
            26u16,
        ),
        (
            "PF99992.1",
            "StraddleDom",
            &dom_straddle_96,
            "GAP1_HUMAN/25-120",
            96u16,
        ),
        (
            "PF99993.1",
            "CrossGapSub",
            &modeled_82[50..62].to_vec(),
            "GAP1_HUMAN",
            12u16,
        ),
    ] {
        v_writer
            .add_cluster(IngestCluster {
                family_accession: fam_acc.to_owned(),
                family_id_name: fam_name.to_owned(),
                centroid: centroid.clone(),
                col_entropy_bins: Vec::new(),
                members: vec![IngestMember::centroid(
                    member_acc.to_owned(),
                    fam_name.to_owned(),
                    TaxId::new(9606),
                    seq_len,
                )],
            })
            .unwrap();
    }
    v_writer.finish(pvault_path).unwrap();

    let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); 82];
    let mut atoms = synthesize_ideal_backbone(&modeled_82[..56], &angles[..56]);
    let mut seg_b = synthesize_ideal_backbone(&modeled_82[56..], &angles[56..]);
    let shift = [
        atoms[55].c[0] + 18.0 - seg_b[0].n[0],
        atoms[55].c[1] - seg_b[0].n[1],
        atoms[55].c[2] - seg_b[0].n[2],
    ];
    for a in &mut seg_b {
        for p in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o] {
            for (coord, delta) in p.iter_mut().zip(shift) {
                *coord += delta;
            }
        }
    }
    atoms.extend(seg_b);
    let gap_runs = [PolymerGapRun {
        atom_idx: 56,
        missing_residues: 14,
    }];
    let states_3di = extract_3di_sequence_with_gaps(&atoms, &gap_runs);
    let state0_frame =
        AnchoredTorsionFrame::from_cartesian_with_gaps(&modeled_82, &atoms, None, &gap_runs)
            .unwrap();
    let mut p3d_writer = StructureVaultWriter::new().with_spool_dir(spool_dir);
    p3d_writer
        .add_chain(P3dChainInput {
            accession: "1GAP_A".to_owned(),
            secondary_accession: Some("GAP1_HUMAN".to_owned()),
            description: "Gapped experimental crystal chain".to_owned(),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(24, 82).unwrap(),
            resolution: None,
            source: StructureSource::WwPdb,
            col0_quality_q: 40,
            col1_worst_quality_q: 48,
            residues: modeled_82,
            states_3di,
            state0_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .unwrap();
    p3d_writer.finish(p3d_path).unwrap();
    (dom_post_26, dom_straddle_96)
}

#[test]
fn p3djoin_v7_resolves_post_gap_and_straddling_pfam_domains() {
    let dir = tempfile::tempdir().unwrap();
    let pvault_path = dir.path().join("pfam_gap_test.pvault");
    let p3d_path = dir.path().join("pdb_gap_test.p3d");
    let (dom_post_26, dom_straddle_96) =
        write_gapped_pfam_and_p3d_fixture(&pvault_path, &p3d_path, dir.path());

    let v_reader = Arc::new(
        VaultReader::open(pvault_storage::backend::LocalMmapStorage::open(&pvault_path).unwrap())
            .unwrap(),
    );
    let p3d_reader = Arc::new(StructureVaultReader::open_path(&p3d_path).unwrap());
    let svc = VaultService::new(v_reader).with_structure_vault(p3d_reader);

    // SeqId(0) (`GAP1_HUMAN/95-120`) must be certified exact 1D-equiv at `s0 = 56, chain_atom_len = 26`!
    let j0 = svc
        .resolve_p3d_chain_for_seq(SeqId::new(0).unwrap())
        .unwrap();
    assert!(j0.is_exact_1d_equiv());
    assert_eq!(j0.chain_start_0based, 56);
    assert_eq!(j0.chain_atom_len, 26);
    let ens0 = svc
        .resolve_sequence_ensemble_3d(SeqId::new(0).unwrap(), &dom_post_26)
        .unwrap();
    assert_eq!(ens0.span.unwrap().start_1based(), 95);
    assert_eq!(ens0.chain_residues, dom_post_26);
    let geo0 = svc
        .measure_3d_geometry(&Geometry3dQuery::new(SeqId::new(0).unwrap(), Vec::new()))
        .unwrap();
    assert!(
        geo0.polymer_gap_runs.is_empty(),
        "contiguous post-gap domain slice must have empty polymer_gap_runs"
    );

    // SeqId(1) (`GAP1_HUMAN/25-120`) straddles the 14-aa missing loop: must be admitted with
    // `HAS_INTERNAL_GAPS` (`!is_exact_1d_equiv()`, `chain_atom_len == 82`) and resolve the 82 modeled residues cleanly!
    let j1 = svc
        .resolve_p3d_chain_for_seq(SeqId::new(1).unwrap())
        .unwrap();
    assert!(!j1.is_exact_1d_equiv());
    assert!(j1.flags.has_internal_gaps());
    assert_eq!(j1.chain_atom_len, 82);
    let ens1 = svc
        .resolve_sequence_ensemble_3d(SeqId::new(1).unwrap(), &dom_straddle_96)
        .unwrap();
    assert_eq!(ens1.span.unwrap().start_1based(), 25);
    assert_eq!(ens1.chain_residues.len(), 82);
    let geo1 = svc
        .measure_3d_geometry(&Geometry3dQuery::new(SeqId::new(1).unwrap(), Vec::new()))
        .unwrap();
    assert_eq!(
        geo1.polymer_gap_runs,
        vec![pvault_core::types::PolymerGapRun::new(56, 14)],
        "Geometry3dReportDto must expose canonicalized polymer_gap_runs for CLI/MCP/SDK/REST parity"
    );

    // SeqId(2) (`GAP1_HUMAN`, 12-aa unranged substring matching `modeled_82[50..62]` across
    // `atom_idx = 56`) must NOT be joined or sliced across the internal missing-density loop!
    let cross_gap_12: Vec<Residue> = b"KLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"[..12]
        .iter()
        .enumerate()
        .map(|(k, _)| {
            let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
            let idx = if 50 + k < 56 {
                24 + 50 + k
            } else {
                38 + 50 + k
            };
            Residue::from_ascii(alphabet[(idx * 7 + (idx / 20) * 3) % 20]).unwrap()
        })
        .collect();
    assert!(
        svc.resolve_p3d_chain_for_seq(SeqId::new(2).unwrap())
            .is_none(),
        "cross-gap 12-aa non-homologous fragment must be rejected by .p3djoin v8"
    );
    assert!(
        svc.resolve_sequence_ensemble_3d(SeqId::new(2).unwrap(), &cross_gap_12)
            .is_err(),
        "cross-gap 12-aa fragment must not resolve any 3D ensemble"
    );
}

#[test]
fn pv3dgap1_retains_zero_missing_physical_breaks_and_resolves_explicit_nicked_domain() {
    use pvault_3d::state3di::extract_3di_sequence_with_gaps;
    use pvault_core::types::PolymerGapRun;

    let dir = tempfile::tempdir().unwrap();
    let pvault_path = dir.path().join("nick_pfam.pvault");
    let p3d_path = dir.path().join("nick_pdb.p3d");
    let seq20: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();

    let mut v_writer = VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(dir.path());
    v_writer
        .add_cluster(IngestCluster {
            family_accession: "PF99994.1".to_owned(),
            family_id_name: "NickedDom".to_owned(),
            centroid: seq20.clone(),
            col_entropy_bins: Vec::new(),
            members: vec![IngestMember::centroid(
                "NICK_HUMAN/1-20".to_owned(),
                "NickedDom".to_owned(),
                TaxId::new(9606),
                20,
            )],
        })
        .unwrap();
    v_writer.finish(&pvault_path).unwrap();

    let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); 20];
    let mut atoms = synthesize_ideal_backbone(&seq20[..10], &angles[..10]);
    let mut seg_b = synthesize_ideal_backbone(&seq20[10..], &angles[10..]);
    let shift = [
        atoms[9].c[0] + 12.0 - seg_b[0].n[0],
        atoms[9].c[1] - seg_b[0].n[1],
        atoms[9].c[2] - seg_b[0].n[2],
    ];
    for a in &mut seg_b {
        for p in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o] {
            for (coord, delta) in p.iter_mut().zip(shift) {
                *coord += delta;
            }
        }
    }
    atoms.extend(seg_b);
    let state0_frame = AnchoredTorsionFrame::from_cartesian(&seq20, &atoms, None).unwrap();
    assert_eq!(state0_frame.gap_runs, vec![PolymerGapRun::new(10, 0)]);
    let states_3di = extract_3di_sequence_with_gaps(&atoms, &state0_frame.gap_runs);

    let mut p3d_writer = StructureVaultWriter::new().with_spool_dir(dir.path());
    p3d_writer
        .add_chain(P3dChainInput {
            accession: "1NCK_A".to_owned(),
            secondary_accession: Some("NICK_HUMAN".to_owned()),
            description: "Nicked crystal chain with 0 missing polymer residues".to_owned(),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, 20).unwrap(),
            resolution: None,
            source: StructureSource::WwPdb,
            col0_quality_q: 36,
            col1_worst_quality_q: 44,
            residues: seq20.clone(),
            states_3di,
            state0_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .unwrap();
    p3d_writer.finish(&p3d_path).unwrap();

    let p3d_reader = Arc::new(StructureVaultReader::open_path(&p3d_path).unwrap());
    assert_eq!(
        p3d_reader.index_view().soa_3d().chain_gap_runs(0),
        &[PolymerGapRun::new(10, 0)],
        "PV3DGAP1 must retain missing_residues == 0 physical peptide breaks"
    );

    let v_reader = Arc::new(
        VaultReader::open(pvault_storage::backend::LocalMmapStorage::open(&pvault_path).unwrap())
            .unwrap(),
    );
    let svc = VaultService::new(v_reader).with_structure_vault(p3d_reader);
    let j0 = svc
        .resolve_p3d_chain_for_seq(SeqId::new(0).unwrap())
        .unwrap();
    assert!(
        !j0.is_exact_1d_equiv() && j0.flags.has_internal_gaps(),
        "nicked chain with physical break must carry HAS_INTERNAL_GAPS and not EXACT_1D_EQUIV"
    );
    let ens = svc
        .resolve_sequence_ensemble_3d(SeqId::new(0).unwrap(), &seq20)
        .unwrap();
    assert_eq!(ens.chain_residues, seq20);
    assert_eq!(
        ens.ensemble.state0.gap_runs,
        vec![PolymerGapRun::new(10, 0)]
    );
}
