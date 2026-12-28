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

    // 2. `measure_3d_by_accession` must succeed over the 30-aa construct reporting full `seq_len == 60`
    //    and `modeled_len == 30` (`INV-GEOM-SEQ-LEN-PARITY-1`).
    let geom = svc.measure_3d_by_accession("P04637", Vec::new()).unwrap();
    assert_eq!(geom.seq_len, 60);
    assert_eq!(geom.modeled_len, 30);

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

#[derive(Copy, Clone)]
struct TestHitSpec<'a> {
    cid: u32,
    src: &'a str,
    pct_id: u8,
    cov: u8,
    res: Option<f32>,
    b_fac: Option<f32>,
    plddt: Option<u8>,
    tm: f32,
}

fn rank_test_hit(spec: TestHitSpec<'_>) -> super::TemplateRankKey {
    use pvault_core::types::{ConstructSpan1, ModelAtomSpan1};
    let hit = pvault_storage::p3d::P3dStructuralSearchHitDto {
        chain_id: spec.cid,
        accession: format!("HIT_{}", spec.cid),
        secondary_accession: None,
        description: String::new(),
        tax_id: None,
        span_len: 100,
        mean_plddt: spec.plddt,
        mean_b_factor: spec.b_fac,
        resolution_angstroms: spec.res,
        source: spec.src.to_owned(),
        license: String::new(),
        alignment_score: 100,
        bit_score: 100.0,
        e_value: 1e-10,
        pct_id_1d: spec.pct_id,
        pct_id_3di: spec.pct_id,
        cov_query: spec.cov,
        cov_target: spec.cov,
        query_span: ConstructSpan1::from_raw_1based(1, 100).unwrap(),
        target_span: ModelAtomSpan1::from_raw_1based(1, 100).unwrap(),
        aln_len: 100,
        matches_1d: u16::from(spec.pct_id),
        mismatches_1d: u16::from(100 - spec.pct_id),
        gap_opens: 0,
        cigar: "100M".to_owned(),
        tm_score: Some(spec.tm),
        tm_score_query: Some(spec.tm),
        superposed_rmsd_angstroms: None,
        lddt: None,
        fold_similarity_class: Some(pvault_3d::FoldSimilarityClass::SameGlobalFold),
        fold_probability: Some(0.99),
    };
    super::TemplateRankKey::from_structural_hit(
        &hit,
        None,
        u16::from(spec.cov),
        spec.cov,
        hit.cov_target,
    )
}

#[test]
fn template_rank_key_coarse_tiers_and_accuracy_priority() {
    use super::{FoldedCoreCompleteTier, TemplateCoverageTier, TemplateIdentityTier};

    for (pct, tier) in [
        (100, TemplateIdentityTier::IdenticalOrPointMutant),
        (95, TemplateIdentityTier::IdenticalOrPointMutant),
        (94, TemplateIdentityTier::CloseHomolog),
        (85, TemplateIdentityTier::CloseHomolog),
        (84, TemplateIdentityTier::ModerateHomolog),
        (70, TemplateIdentityTier::ModerateHomolog),
        (69, TemplateIdentityTier::DistantHomolog),
    ] {
        assert_eq!(TemplateIdentityTier::from_pct_id(pct), tier);
    }
    for (aa, cov, tier) in [
        (200, 100, TemplateCoverageTier::PrimaryConstructCover),
        (199, 51, TemplateCoverageTier::PrimaryConstructCover),
        (30, 50, TemplateCoverageTier::PrimaryConstructCover),
        (131, 24, TemplateCoverageTier::FoldedSubdomain),
        (40, 15, TemplateCoverageTier::FoldedSubdomain),
        (39, 24, TemplateCoverageTier::ShortPeptideOrFragment),
        (16, 3, TemplateCoverageTier::ShortPeptideOrFragment),
    ] {
        assert_eq!(TemplateCoverageTier::from_aligned_and_pct(aa, cov), tier);
    }
    assert_eq!(
        FoldedCoreCompleteTier::from_pct(70),
        FoldedCoreCompleteTier::FoldedCoreComplete
    );
    assert_eq!(
        FoldedCoreCompleteTier::from_pct(69),
        FoldedCoreCompleteTier::SubCoreCoverage
    );
}

#[test]
fn template_rank_key_five_level_accuracy_tier_ordering() {
    use super::StructuralAccuracyTier;
    let mk = |cid, src, cov, res, plddt| {
        rank_test_hit(TestHitSpec {
            cid,
            src,
            pct_id: 100,
            cov,
            res,
            b_fac: res.map(|_| 25.0),
            plddt,
            tm: 0.90,
        })
    };
    let k_x18_cov95 = mk(8, "pdb100", 95, Some(1.80), None);
    let k_x18 = mk(1, "pdb100", 90, Some(1.80), None);
    let k_x18_mut99 = k_x18.with_coverage_and_identity(99, 90, 90, 90);
    let k_x24 = mk(2, "pdb100", 95, Some(2.40), None);
    let k_x30 = mk(3, "pdb100", 95, Some(3.00), None);
    let k_afdb_hi = mk(5, "afdb_swissprot", 100, None, Some(95));
    let k_nmr = mk(4, "pdb100", 100, None, None);
    let k_em46 = mk(6, "pdb100", 79, Some(4.60), None);
    let k_afdb_lo = mk(7, "afdb_swissprot", 100, None, Some(55));

    assert_eq!(
        k_x18.authority.pre_species.accuracy_tier,
        StructuralAccuracyTier::HighResExperimental
    );
    assert_eq!(
        k_x24.authority.pre_species.accuracy_tier,
        StructuralAccuracyTier::HighResExperimental
    );
    assert_eq!(
        k_x30.authority.pre_species.accuracy_tier,
        StructuralAccuracyTier::MediumResExperimental
    );
    assert_eq!(
        k_afdb_hi.authority.pre_species.accuracy_tier,
        StructuralAccuracyTier::HighConfidencePredicted
    );
    assert_eq!(
        k_nmr.authority.pre_species.accuracy_tier,
        StructuralAccuracyTier::UsableSidechainLowResOrNmrExperimental
    );
    assert_eq!(
        k_em46.authority.pre_species.accuracy_tier,
        StructuralAccuracyTier::UnresolvedSidechainLowResExperimental
    );
    assert_eq!(
        k_afdb_lo.authority.pre_species.accuracy_tier,
        StructuralAccuracyTier::LowConfidencePredicted
    );
    // Within equal HighResExperimental + FullBidirectional (`>= 80%`): atomic disulfide-authority
    // structures (`<= 2.20 Å`: `k_x18_cov95`, `k_x18`, `k_x18_mut99`) strictly precede twilight-zone
    // `> 2.20 Å` structures (`k_x24`, `INV-W14A-DISULFIDE-RES-RANK-5`), while equal disulfide tier
    // preserves `ExactWt` before `NonExact` and higher coverage before sharper sub-tier resolution.
    assert!(
        k_x18_cov95 < k_x18
            && k_x18 < k_x18_mut99
            && k_x18_mut99 < k_x24
            && k_x24 < k_x30
            && k_x30 < k_afdb_hi
            && k_afdb_hi < k_nmr
            && k_nmr < k_em46
            && k_em46 < k_afdb_lo
    );
}

#[test]
fn template_rank_key_exact_wt_tier_and_species_before_pct_id() {
    // Phase 2b Item 1b (`P07550` `6KR8_A` vs `7DHI_R`):
    // 1. 100%-WT (`ExactWt`) still beats <100% mutant within equal DisulfideResolutionTier.
    let k_wt100_cross = rank_test_hit(TestHitSpec {
        cid: 10,
        src: "pdb100",
        pct_id: 100,
        cov: 90,
        res: Some(2.20),
        b_fac: Some(25.0),
        plddt: None,
        tm: 0.90,
    })
    .with_partner_species_class(super::AssemblyPartnerSpeciesClass::CrossSpeciesHeteromer);
    let k_mut99_same = rank_test_hit(TestHitSpec {
        cid: 11,
        src: "pdb100",
        pct_id: 99,
        cov: 90,
        res: Some(2.30),
        b_fac: Some(15.0),
        plddt: None,
        tm: 0.95,
    });
    assert!(
        k_wt100_cross < k_mut99_same,
        "100%-WT crystal must still strictly beat 99% mutant within equal DisulfideResolutionTier"
    );

    // 2. Among <100% engineered GPCR templates, SameSpeciesOrMonomer (6KR8_A, 96% ID, 2.40 A)
    //    still strictly beats CrossSpeciesHeteromer (7DHI_R, 99% ID, 2.10 A) because
    //    `with_partner_species_class` demotes CrossSpeciesHeteromer to TwilightOrLower
    //    (`INV-3D-MONOMER-EXOGENOUS-GUARD-1`, `INV-W14A-DISULFIDE-RES-RANK-5`).
    let k_6kr8 = rank_test_hit(TestHitSpec {
        cid: 12,
        src: "pdb100",
        pct_id: 96,
        cov: 75,
        res: Some(2.40),
        b_fac: Some(30.0),
        plddt: None,
        tm: 0.88,
    });
    let k_7dhi = rank_test_hit(TestHitSpec {
        cid: 13,
        src: "pdb100",
        pct_id: 99,
        cov: 70,
        res: Some(2.10),
        b_fac: Some(22.0),
        plddt: None,
        tm: 0.90,
    })
    .with_partner_species_class(super::AssemblyPartnerSpeciesClass::CrossSpeciesHeteromer);
    assert!(
        k_6kr8 < k_7dhi,
        "SameSpeciesOrMonomer <100% template (6KR8_A) must beat CrossSpeciesHeteromer <100% template (7DHI_R)"
    );
    assert!(
        k_6kr8.monomer_authority_tier() < k_7dhi.monomer_authority_tier(),
        "MonomerAuthorityTier must agree with TemplateRankKey across Phase A/B/C/Stage-5"
    );
    assert!(
        k_6kr8.with_coverage_and_identity(100, 100, 100, 100) <= k_6kr8
            && k_7dhi.with_coverage_and_identity(100, 100, 100, 100) <= k_7dhi,
        "lb_key (pct_id = 100) <= exact_key branch-and-bound soundness must hold"
    );
}

#[test]
fn template_rank_key_modality_pure_quality_and_degenerate_resolutions() {
    use super::StructuralAccuracyTier;

    let k_ann = rank_test_hit(TestHitSpec {
        cid: 10,
        src: "pdb100",
        pct_id: 100,
        cov: 90,
        res: Some(2.00),
        b_fac: Some(40.0),
        plddt: None,
        tm: 0.70,
    });
    let k_unann = rank_test_hit(TestHitSpec {
        cid: 11,
        src: "pdb100",
        pct_id: 100,
        cov: 90,
        res: Some(2.00),
        b_fac: None,
        plddt: None,
        tm: 0.99,
    });
    assert!(k_ann < k_unann);

    for bad_res in [Some(f32::NAN), Some(f32::INFINITY), Some(0.0), Some(-1.5)] {
        let k = rank_test_hit(TestHitSpec {
            cid: 20,
            src: "pdb100",
            pct_id: 100,
            cov: 95,
            res: bad_res,
            b_fac: None,
            plddt: None,
            tm: 0.90,
        });
        assert_eq!(
            k.authority.pre_species.accuracy_tier,
            StructuralAccuracyTier::UsableSidechainLowResOrNmrExperimental
        );
        assert_eq!(k.tie.resolution_hundredths_key, u16::MAX);
    }
}

fn write_tiered_ensemble_pvault(
    dir: &std::path::Path,
    seqs: &[Vec<Residue>; 3],
) -> std::path::PathBuf {
    let pvault_path = dir.join("tiered.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(dir);
    for (idx, (fam, acc)) in [("FAM0", "P90001"), ("FAM1", "P90002"), ("FAM2", "P90003")]
        .into_iter()
        .enumerate()
    {
        let seq = &seqs[idx];
        vw.add_cluster(IngestCluster {
            family_accession: fam.to_owned(),
            family_id_name: fam.to_owned(),
            centroid: seq.clone(),
            col_entropy_bins: Vec::new(),
            members: vec![IngestMember::centroid(
                acc.to_owned(),
                fam.to_owned(),
                TaxId::new(9606),
                u16::try_from(seq.len()).unwrap(),
            )],
        })
        .unwrap();
    }
    vw.finish(&pvault_path).unwrap();
    pvault_path
}

fn write_tiered_ensemble_p3d(
    dir: &std::path::Path,
    seqs: &[Vec<Residue>; 3],
) -> std::path::PathBuf {
    let p3d_path = dir.join("tiered.p3d");
    let mut seq0_mut = seqs[0].clone();
    seq0_mut[40] = Residue::W;
    let mut nmr_chain = make_synthetic_p3d_chain(
        "2KQP_A",
        "P90002",
        &seqs[1][24..110],
        StructureSource::WwPdb,
        None,
        0,
    );
    nmr_chain.span = CanonicalSpan0::from_raw(24, 86).unwrap();
    nmr_chain.col0_quality_q = 0;
    nmr_chain.col1_worst_quality_q = 0;
    let mut half_chain = make_synthetic_p3d_chain(
        "3DOM_A",
        "P90003",
        &seqs[2][20..70],
        StructureSource::WwPdb,
        Some(1.40),
        32,
    );
    half_chain.span = CanonicalSpan0::from_raw(20, 50).unwrap();

    let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
    for ch in [
        make_synthetic_p3d_chain(
            "AF-P90001-F1",
            "P90001",
            &seqs[0],
            StructureSource::AfdbSwissProt,
            None,
            95,
        ),
        make_synthetic_p3d_chain(
            "1XRY_A",
            "P90001",
            &seq0_mut,
            StructureSource::WwPdb,
            Some(1.80),
            36,
        ),
        make_synthetic_p3d_chain(
            "AF-P90002-F1",
            "P90002",
            &seqs[1],
            StructureSource::AfdbSwissProt,
            None,
            90,
        ),
        nmr_chain,
        make_synthetic_p3d_chain(
            "AF-P90003-F1",
            "P90003",
            &seqs[2],
            StructureSource::AfdbSwissProt,
            None,
            90,
        ),
        half_chain,
    ] {
        pw.add_chain(ch).unwrap();
    }
    pw.finish(&p3d_path).unwrap();
    p3d_path
}

#[test]
fn resolve_sequence_ensemble_3d_prefers_high_res_mutant_and_high_conf_afdb_over_nmr() {
    let dir = tempfile::tempdir().unwrap();
    let base110: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .cycle()
        .take(110)
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let seq2: Vec<Residue> = b"KLMNPQRSTVWYACDEFGHI"
        .iter()
        .cycle()
        .take(100)
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let seqs = [base110[..100].to_vec(), base110, seq2];
    let pv_path = write_tiered_ensemble_pvault(dir.path(), &seqs);
    let p3d_path = write_tiered_ensemble_p3d(dir.path(), &seqs);
    let v_reader = Arc::new(
        VaultReader::open(pvault_storage::backend::LocalMmapStorage::open(&pv_path).unwrap())
            .unwrap(),
    );
    let svc = VaultService::new(v_reader).with_structure_vault(Arc::new(
        StructureVaultReader::open_path(&p3d_path).unwrap(),
    ));

    // High-resolution experimental crystal (<= 2.50 Å) strictly beats HighConfidencePredicted AFDB.
    let ens0 = svc
        .resolve_sequence_ensemble_3d(SeqId::new(0).unwrap(), &seqs[0])
        .unwrap();
    assert_eq!(ens0.primary_accession.as_deref(), Some("1XRY_A"));

    // HighConfidencePredicted AFDB (pLDDT >= 70) strictly beats NMR (res == None) per Pillar A.
    let ens1 = svc
        .resolve_sequence_ensemble_3d(SeqId::new(1).unwrap(), &seqs[1])
        .unwrap();
    assert_eq!(ens1.primary_accession.as_deref(), Some("AF-P90002-F1"));

    // 50%-coverage high-resolution experimental crystal (PrimaryConstructCover + HighResExperimental,
    // analogous to p53 1.68 Å DBD at 51% coverage) strictly beats HighConfidencePredicted AFDB.
    let ens2 = svc
        .resolve_sequence_ensemble_3d(SeqId::new(2).unwrap(), &seqs[2])
        .unwrap();
    assert_eq!(ens2.primary_accession.as_deref(), Some("3DOM_A"));
}

#[test]
fn resolve_sequence_ensemble_3d_by_seq_hash_prefers_high_conf_afdb_over_low_res_cryoem_and_nmr() {
    let dir = tempfile::tempdir().unwrap();
    let seq: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .cycle()
        .take(120)
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let p3d_path = dir.path().join("by_seq_hash_accuracy.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir.path());
    pw.add_chain(make_synthetic_p3d_chain(
        "6XRE_M",
        "P90100",
        &seq,
        StructureSource::WwPdb,
        Some(4.60),
        20,
    ))
    .unwrap();
    pw.add_chain(make_synthetic_p3d_chain(
        "1XQ8_A",
        "P90100",
        &seq,
        StructureSource::WwPdb,
        None,
        0,
    ))
    .unwrap();
    pw.add_chain(make_synthetic_p3d_chain(
        "AF-P90100-F1",
        "P90100",
        &seq,
        StructureSource::AfdbSwissProt,
        None,
        78,
    ))
    .unwrap();
    pw.finish(&p3d_path).unwrap();

    let reader = StructureVaultReader::open_path(&p3d_path).unwrap();
    let seq_hash = pvault_core::types::SeqHash64::compute(&seq);
    let resolved = reader
        .resolve_and_load_matching_chain(pvault_storage::p3d::ChainLookupQuery {
            seq_hash,
            accession: Some("P90100"),
            target_residues: &seq,
        })
        .unwrap()
        .expect("exact-sequence hit must resolve");
    assert_eq!(
        resolved.accession.as_str(),
        "AF-P90100-F1",
        "HighConfidencePredicted AFDB (pLDDT >= 70) must strictly beat 4.6 Å cryo-EM and NMR on BySeqHash"
    );

    // Adding a <= 3.20 Å experimental crystal must beat AFDB on the same exact sequence.
    let p3d_with_xray = dir.path().join("by_seq_hash_with_xray.p3d");
    let mut pw2 = StructureVaultWriter::new().with_spool_dir(dir.path());
    pw2.add_chain(make_synthetic_p3d_chain(
        "AF-P90100-F1",
        "P90100",
        &seq,
        StructureSource::AfdbSwissProt,
        None,
        92,
    ))
    .unwrap();
    pw2.add_chain(make_synthetic_p3d_chain(
        "2OCJ_A",
        "P90100",
        &seq,
        StructureSource::WwPdb,
        Some(2.80),
        30,
    ))
    .unwrap();
    pw2.finish(&p3d_with_xray).unwrap();
    let reader2 = StructureVaultReader::open_path(&p3d_with_xray).unwrap();
    let resolved2 = reader2
        .resolve_and_load_matching_chain(pvault_storage::p3d::ChainLookupQuery {
            seq_hash,
            accession: Some("P90100"),
            target_residues: &seq,
        })
        .unwrap()
        .expect("exact-sequence hit with crystal must resolve");
    assert_eq!(
        resolved2.accession.as_str(),
        "2OCJ_A",
        "MediumResExperimental (<= 3.20 Å) crystal must strictly beat HighConfidencePredicted AFDB on BySeqHash"
    );
}

fn make_holo_rank_test_ctx(
    cid: u32,
    res_a: f32,
    cofactors: &[&[u8]],
) -> crate::service::discovery::PrecomputedCluster3d {
    use pvault_core::types::{CofactorCode, P3dChainId};
    use pvault_storage::p3d::{
        EnsembleResolutionSource, ResolvedSequenceEnsemble3D, StoredEnsemble3D,
    };

    let resolved = ResolvedSequenceEnsemble3D {
        source: EnsembleResolutionSource::LinkedStructureVault {
            chain_id: P3dChainId::new(cid).unwrap(),
        },
        structure_source: Some(StructureSource::WwPdb),
        license: None,
        chain_residues: Vec::new(),
        ensemble: StoredEnsemble3D {
            state0: pvault_3d::nerf::AnchoredTorsionFrame {
                anchors: Vec::new(),
                anchor_residues: Vec::new(),
                gap_runs: Vec::new(),
                torsions: Vec::new(),
                chi_offsets: Vec::new(),
                chi_slab: Vec::new(),
                bond_residuals: Vec::new(),
                quality_q: Vec::new(),
            },
            variant_deltas: Vec::new(),
        },
        states_3di: None,
        span: None,
        full_chain_len: Some(120),
        termini: pvault_core::types::SequenceTermini::NONE,
        ref_segments: Vec::new(),
        seqres_n_lead: 0,
        seqres_c_tail: 0,
        mean_plddt: None,
        mean_b_factor: Some(20.0),
        resolution_angstroms: Some(res_a),
        primary_accession: Some(format!("1TST_{cid}")),
        secondary_accession: None,
        bound_cofactors: cofactors
            .iter()
            .map(|b| CofactorCode::from_ascii_const(b))
            .collect(),
        cofactor_contact_positions: Vec::new(),
        ligand_contacts: Vec::new(),
        disulfide_pairs: Vec::new(),
        interchain_disulfide_positions: Vec::new(),
    };
    crate::service::discovery::PrecomputedCluster3d::new(Vec::new(), resolved, Vec::new())
}

#[test]
fn template_rank_key_decouples_cofactor_from_geometry_and_breaks_same_res_ties() {
    let apo_18 = make_holo_rank_test_ctx(1, 1.8, &[]);
    let hem_20 = make_holo_rank_test_ctx(2, 2.0, &[b"HEM".as_slice()]);
    let adp_mg_21 = make_holo_rank_test_ctx(3, 2.1, &[b"ADP".as_slice(), b"MG".as_slice()]);
    let bare_mg_20 = make_holo_rank_test_ctx(4, 2.0, &[b"MG".as_slice()]);
    let bare_mg_18 = make_holo_rank_test_ctx(5, 1.8, &[b"MG".as_slice()]);
    let inhibitor_20 = make_holo_rank_test_ctx(6, 2.0, &[b"OAS".as_slice()]);
    let gsh_20 = make_holo_rank_test_ctx(7, 2.0, &[b"GSH".as_slice()]);
    let gsh_18 = make_holo_rank_test_ctx(8, 1.8, &[b"GSH".as_slice()]);

    let k_apo_18 = super::TemplateRankKey::from_precomputed_3d(&apo_18, 100, 190, 95, 100);
    let k_hem_20 = super::TemplateRankKey::from_precomputed_3d(&hem_20, 100, 190, 95, 100);
    let k_adp_mg_21 = super::TemplateRankKey::from_precomputed_3d(&adp_mg_21, 100, 190, 95, 100);
    let k_bare_mg_20 = super::TemplateRankKey::from_precomputed_3d(&bare_mg_20, 100, 190, 95, 100);
    let k_bare_mg_18 = super::TemplateRankKey::from_precomputed_3d(&bare_mg_18, 100, 190, 95, 100);
    let k_inhib_20 = super::TemplateRankKey::from_precomputed_3d(&inhibitor_20, 100, 190, 95, 100);
    let k_gsh_20 = super::TemplateRankKey::from_precomputed_3d(&gsh_20, 100, 190, 95, 100);
    let k_gsh_18 = super::TemplateRankKey::from_precomputed_3d(&gsh_18, 100, 190, 95, 100);

    // Wave 3 Pillar A: not_physiological_organic_holo removed — higher-resolution apo crystal
    // strictly beats lower-resolution HEM or ADP+MG co-crystals (preventing HSA 1N5U / Calmodulin 9PCQ hijack).
    assert!(
        k_apo_18 < k_hem_20,
        "Higher-res WT apo (1.8 A) must strictly beat lower-res HEM co-crystal (2.0 A)"
    );
    assert!(
        k_apo_18 < k_adp_mg_21,
        "Higher-res WT apo (1.8 A) must strictly beat lower-res ADP+MG co-crystal (2.1 A)"
    );
    assert!(
        k_gsh_20.tie.bio_holo_priority == super::BioHoloPriority::BioHolo && k_apo_18 < k_gsh_20,
        "Lower-res GSH (2.0 A) must NOT outrank better-resolution WT apo (1.8 A)"
    );
    assert!(
        k_gsh_18 < k_apo_18,
        "Biological cofactor GSH (1.8 A) still breaks exact same-resolution ties ahead of apo"
    );
    assert!(
        k_apo_18 < k_bare_mg_20,
        "Bare monoatomic MG (2.0 A) must NOT outrank better-resolution apo (1.8 A)"
    );
    assert!(
        k_bare_mg_18 < k_apo_18,
        "Bare biological MG (1.8 A) must break exact same-resolution tie ahead of apo (1.8 A)"
    );
    assert!(
        k_apo_18 < k_inhib_20,
        "Inhibitor-only OAS crystal (2.0 A) must NOT outrank apo (1.8 A)"
    );
}

#[test]
fn issue_1_3_template_rank_key_wt_beats_fru_tre_mutant_and_preserves_resolution_order() {
    let apo_18 = make_holo_rank_test_ctx(1, 1.8, &[]);
    let akg_20 = make_holo_rank_test_ctx(2, 2.0, &[b"AKG".as_slice()]);
    let adp_mg_21 = make_holo_rank_test_ctx(3, 2.1, &[b"ADP".as_slice(), b"MG".as_slice()]);
    let mutant_4ywp_145 = make_holo_rank_test_ctx(
        7,
        1.45,
        &[b"FRU".as_slice(), b"GLC".as_slice(), b"ZN".as_slice()],
    );
    let mutant_4ywp_110 = make_holo_rank_test_ctx(
        8,
        1.10,
        &[b"FRU".as_slice(), b"GLC".as_slice(), b"ZN".as_slice()],
    );
    let mutant_tre_110 = make_holo_rank_test_ctx(9, 1.10, &[b"TRE".as_slice(), b"ZN".as_slice()]);
    let wt_2fou_099 = make_holo_rank_test_ctx(
        10,
        0.99,
        &[b"B22".as_slice(), b"CU".as_slice(), b"ZN".as_slice()],
    );
    let wt_2fou_180 = make_holo_rank_test_ctx(
        11,
        1.80,
        &[b"B22".as_slice(), b"CU".as_slice(), b"ZN".as_slice()],
    );
    let holo_hem_20 = make_holo_rank_test_ctx(12, 2.00, &[b"HEM".as_slice()]);
    let wt_2nwd_104 = make_holo_rank_test_ctx(13, 1.04, &[]);
    let mut_1hnl_180 = make_holo_rank_test_ctx(14, 1.80, &[b"GSH".as_slice()]);

    let k_apo_18 = super::TemplateRankKey::from_precomputed_3d(&apo_18, 100, 190, 95, 100);
    let k_4ywp_145 = super::TemplateRankKey::from_precomputed_3d(&mutant_4ywp_145, 97, 196, 98, 98);
    let k_4ywp_110 = super::TemplateRankKey::from_precomputed_3d(&mutant_4ywp_110, 97, 196, 98, 98);
    let k_tre_110 = super::TemplateRankKey::from_precomputed_3d(&mutant_tre_110, 97, 196, 98, 98);
    let k_2fou_099 = super::TemplateRankKey::from_precomputed_3d(&wt_2fou_099, 100, 200, 100, 100);
    let k_2fou_180 = super::TemplateRankKey::from_precomputed_3d(&wt_2fou_180, 100, 200, 100, 100);
    let k_akg_mut_97 = super::TemplateRankKey::from_precomputed_3d(&akg_20, 97, 196, 98, 98);
    let k_adp_mg_mut_97 = super::TemplateRankKey::from_precomputed_3d(&adp_mg_21, 97, 196, 98, 98);
    let k_hem_mut_97 = super::TemplateRankKey::from_precomputed_3d(&holo_hem_20, 97, 196, 98, 98);
    let k_2nwd_wt_104 =
        super::TemplateRankKey::from_precomputed_3d(&wt_2nwd_104, 100, 200, 100, 100);
    let k_1hnl_mut_99 =
        super::TemplateRankKey::from_precomputed_3d(&mut_1hnl_180, 99, 200, 100, 100);

    assert!(
        k_2nwd_wt_104 < k_1hnl_mut_99,
        "100%-WT 2NWD_X (1.04 A, apo) must strictly beat 99% C77A mutant 1HNL_A (1.80 A, GSH)"
    );
    assert!(
        k_2fou_099 < k_4ywp_145,
        "100%-WT 2FOU_A (0.99 A) must beat 97%-mutant 4YWP_A (1.45 A)"
    );
    assert!(
        k_2fou_180 < k_4ywp_110,
        "100%-WT 2FOU_A (1.80 A) must beat higher-res 97%-mutant 4YWP_A (1.10 A)"
    );
    assert!(
        k_2fou_180 < k_tre_110,
        "100%-WT 2FOU_A (1.80 A) must beat higher-res 97%-mutant carrying cryoprotectant TRE"
    );
    assert!(
        k_apo_18 < k_akg_mut_97 && k_apo_18 < k_adp_mg_mut_97 && k_apo_18 < k_hem_mut_97,
        "100%-WT apo must strictly outrank 97% mutant crystals regardless of bound ligands"
    );
}

fn translate_backbone(atoms: &mut [pvault_3d::nerf::BackboneResidueAtoms], delta: [f32; 3]) {
    for a in atoms {
        for p in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            p[0] += delta[0];
            p[1] += delta[1];
            p[2] += delta[2];
        }
    }
}

fn append_mmcif_backbone_rows(
    cif: &mut String,
    atom_id: &mut u32,
    residues: &[Residue],
    atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
    label_seq_start: usize,
    auth_seq_start: i32,
    bfactor: f32,
) {
    use core::fmt::Write as _;
    for (i, (&res, bb)) in residues.iter().zip(atoms.iter()).enumerate() {
        let comp = match res {
            Residue::D => "ASP",
            Residue::N => "ASN",
            Residue::G => "GLY",
            Residue::C => "CYS",
            _ => "ALA",
        };
        let lseq = label_seq_start + i;
        let aseq = auth_seq_start + i32::try_from(i).expect("i32");
        for (sym, name, p) in [
            ("N", "N", bb.n),
            ("C", "CA", bb.ca),
            ("C", "C", bb.c),
            ("O", "O", bb.o),
            ("C", "CB", bb.cb),
        ] {
            let _ = writeln!(
                cif,
                "ATOM {atom_id} {sym} {name} . {comp} A 1 {lseq} ? {:.4} {:.4} {:.4} {bfactor:.2} A {aseq} 1",
                p[0], p[1], p[2]
            );
            *atom_id += 1;
        }
    }
}

fn write_synthetic_2rh1_mmcif(path: &std::path::Path) {
    // ADRB2 (P07550) 29..=230 (202 aa, Asp113 at local idx 84)
    // + T4L (P00720) 2..=161 (160 aa, shifted +60 A away so naive linear atom 264 is >60 A from Asp113)
    // + ADRB2 (P07550) 263..=342 (80 aa, Asn293 at local idx 30 placed at exact 15.38 A CA-CA from Asp113)
    let mut seg1_res = vec![Residue::A; 202];
    seg1_res[84] = Residue::D; // Canonical P07550 Asp113
    let seg2_res = vec![Residue::A; 160]; // Foreign T4L (P00720)
    let mut seg3_res = vec![Residue::A; 80];
    seg3_res[30] = Residue::N; // Canonical P07550 Asn293

    let helix = (-1.05f32, -0.78f32, core::f32::consts::PI);
    let strand = (-2.10f32, 2.25f32, core::f32::consts::PI);
    let mut seg1_atoms = synthesize_ideal_backbone(&seg1_res, &vec![helix; seg1_res.len()]);
    let asp113_ca = seg1_atoms[84].ca;
    translate_backbone(
        &mut seg1_atoms,
        [-asp113_ca[0], -asp113_ca[1], -asp113_ca[2]],
    );

    let mut seg2_atoms = synthesize_ideal_backbone(&seg2_res, &vec![strand; seg2_res.len()]);
    let t4l_origin = seg2_atoms[0].ca;
    translate_backbone(
        &mut seg2_atoms,
        [60.0 - t4l_origin[0], 60.0 - t4l_origin[1], -t4l_origin[2]],
    );

    let mut seg3_atoms = synthesize_ideal_backbone(&seg3_res, &vec![helix; seg3_res.len()]);
    let asn293_ca = seg3_atoms[30].ca;
    translate_backbone(
        &mut seg3_atoms,
        [15.38 - asn293_ca[0], -asn293_ca[1], -asn293_ca[2]],
    );

    let mut cif = String::from(
        "data_2RH1\n_entry.id 2RH1\n_refine.ls_d_res_high 2.40\n\
loop_\n_struct_ref.id\n_struct_ref.entity_id\n_struct_ref.db_name\n_struct_ref.db_code\n_struct_ref.pdbx_db_accession\n\
1 1 UNP ADRB2_HUMAN P07550\n\
2 1 UNP LYS_BPT4 P00720\n\
loop_\n_struct_ref_seq.align_id\n_struct_ref_seq.ref_id\n_struct_ref_seq.pdbx_strand_id\n_struct_ref_seq.seq_align_beg\n_struct_ref_seq.seq_align_end\n_struct_ref_seq.db_align_beg\n_struct_ref_seq.db_align_end\n\
1 1 A 1 202 29 230\n\
2 2 A 203 362 2 161\n\
3 1 A 363 442 263 342\n\
loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_model_num\n",
    );
    let mut atom_id = 1u32;
    append_mmcif_backbone_rows(&mut cif, &mut atom_id, &seg1_res, &seg1_atoms, 1, 29, 25.0);
    append_mmcif_backbone_rows(
        &mut cif,
        &mut atom_id,
        &seg2_res,
        &seg2_atoms,
        203,
        1002,
        25.0,
    );
    append_mmcif_backbone_rows(
        &mut cif,
        &mut atom_id,
        &seg3_res,
        &seg3_atoms,
        363,
        263,
        25.0,
    );
    std::fs::write(path, cif).expect("write 2RH1 mmcif");
}

fn write_synthetic_epitope_fusion_mmcif(path: &std::path::Path) {
    // High-res (1.50 A) short epitope fusion: only 20 aa of P07550 (29..=48) fused to 200 aa of Q9CRIR (1..=200)
    // Total chain span_len = 220 aa, but P07550 effective target_atom_len = 20 aa! Must NEVER outrank 2RH1_A or AFDB.
    let seg1_res = vec![Residue::A; 20];
    let seg2_res = vec![Residue::A; 200];
    let helix = (-1.05f32, -0.78f32, core::f32::consts::PI);
    let seg1_atoms = synthesize_ideal_backbone(&seg1_res, &vec![helix; seg1_res.len()]);
    let mut seg2_atoms = synthesize_ideal_backbone(&seg2_res, &vec![helix; seg2_res.len()]);
    translate_backbone(&mut seg2_atoms, [40.0, 0.0, 0.0]);

    let mut cif = String::from(
        "data_9EPI\n_entry.id 9EPI\n_refine.ls_d_res_high 1.50\n\
loop_\n_struct_ref.id\n_struct_ref.entity_id\n_struct_ref.db_name\n_struct_ref.db_code\n_struct_ref.pdbx_db_accession\n\
1 1 UNP ADRB2_HUMAN P07550\n\
2 1 UNP CARRIER_SYN Q9CRIR\n\
loop_\n_struct_ref_seq.align_id\n_struct_ref_seq.ref_id\n_struct_ref_seq.pdbx_strand_id\n_struct_ref_seq.seq_align_beg\n_struct_ref_seq.seq_align_end\n_struct_ref_seq.db_align_beg\n_struct_ref_seq.db_align_end\n\
1 1 A 1 20 29 48\n\
2 2 A 21 220 1 200\n\
loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_model_num\n",
    );
    let mut atom_id = 1u32;
    append_mmcif_backbone_rows(&mut cif, &mut atom_id, &seg1_res, &seg1_atoms, 1, 29, 15.0);
    append_mmcif_backbone_rows(&mut cif, &mut atom_id, &seg2_res, &seg2_atoms, 21, 1, 15.0);
    std::fs::write(path, cif).expect("write 9EPI mmcif");
}

fn write_synthetic_afdb_p07550_mmcif(path: &std::path::Path) {
    // Full-length 413-aa AFDB model for P07550 (Asp113 and Asn293 placed 15.60 A apart)
    let mut seq = vec![Residue::A; 413];
    seq[112] = Residue::D;
    seq[292] = Residue::N;
    let helix = (-1.05f32, -0.78f32, core::f32::consts::PI);
    let mut atoms = synthesize_ideal_backbone(&seq, &vec![helix; seq.len()]);
    // Place Asp113 at origin and Asn293 at (15.60, 0, 0) via segment translation on the C-half
    let d113 = atoms[112].ca;
    translate_backbone(&mut atoms[..250], [-d113[0], -d113[1], -d113[2]]);
    let n293 = atoms[292].ca;
    translate_backbone(&mut atoms[250..], [15.60 - n293[0], -n293[1], -n293[2]]);

    let mut cif = String::from(
        "data_AF-P07550-F1-model_v4\n_entry.id AF-P07550-F1\n\
loop_\n_struct_ref.id\n_struct_ref.entity_id\n_struct_ref.db_name\n_struct_ref.db_code\n_struct_ref.pdbx_db_accession\n\
1 1 UNP ADRB2_HUMAN P07550\n\
loop_\n_struct_ref_seq.align_id\n_struct_ref_seq.ref_id\n_struct_ref_seq.pdbx_strand_id\n_struct_ref_seq.seq_align_beg\n_struct_ref_seq.seq_align_end\n_struct_ref_seq.db_align_beg\n_struct_ref_seq.db_align_end\n\
1 1 A 1 413 1 413\n\
loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_model_num\n",
    );
    let mut atom_id = 1u32;
    append_mmcif_backbone_rows(&mut cif, &mut atom_id, &seq, &atoms, 1, 1, 92.0);
    std::fs::write(path, cif).expect("write AFDB P07550 mmcif");
}

fn build_s4a_chimeric_p3d_readers(
    dir: &std::path::Path,
) -> (Arc<StructureVaultReader>, Arc<StructureVaultReader>) {
    use pvault_ingest::p3d_ingest::{P3dIngestOptions, ingest_3d_path, merge_p3d_vaults};
    use pvault_storage::p3d::format::P3D_VERSION;

    let pdb_dir = dir.join("wwpdb");
    let afdb_dir = dir.join("afdb");
    std::fs::create_dir_all(&pdb_dir).expect("mkdir wwpdb");
    std::fs::create_dir_all(&afdb_dir).expect("mkdir afdb");

    write_synthetic_2rh1_mmcif(&pdb_dir.join("2rh1.cif"));
    write_synthetic_epitope_fusion_mmcif(&pdb_dir.join("9epi.cif"));
    write_synthetic_afdb_p07550_mmcif(&afdb_dir.join("AF-P07550-F1-model_v4.cif"));

    // Synthetic SIFTS TSV attempting to stamp 2RH1_A with span_start=29; merge-3d MUST preserve PV3DREF1 & keep span_start=0!
    let sifts_path = dir.join("pdb_chain_uniprot.tsv");
    std::fs::write(
        &sifts_path,
        "# SIFTS test\nPDB\tCHAIN\tSP_PRIMARY\tRES_BEG\tRES_END\tPDB_BEG\tPDB_END\tSP_BEG\tSP_END\n2rh1\tA\tP07550\t1\t442\t29\t342\t29\t342\n",
    )
    .expect("write sifts");

    let wwpdb_p3d = dir.join("wwpdb.p3d");
    let afdb_p3d = dir.join("afdb.p3d");
    let merged_p3d = dir.join("merged_v5.p3d");
    ingest_3d_path(
        &pdb_dir,
        &wwpdb_p3d,
        &P3dIngestOptions {
            source_override: Some(StructureSource::WwPdb),
            ..P3dIngestOptions::default()
        },
    )
    .expect("ingest wwpdb");
    ingest_3d_path(
        &afdb_dir,
        &afdb_p3d,
        &P3dIngestOptions {
            source_override: Some(StructureSource::AfdbSwissProt),
            ..P3dIngestOptions::default()
        },
    )
    .expect("ingest afdb");

    let merge_stats = merge_p3d_vaults(
        &[wwpdb_p3d.clone(), afdb_p3d],
        &merged_p3d,
        &P3dIngestOptions {
            sifts_uniprot_tsv: Some(sifts_path),
            ..P3dIngestOptions::default()
        },
    )
    .expect("merge p3d v5");
    assert_eq!(merge_stats.num_chains, 3);

    let merged_reader =
        Arc::new(StructureVaultReader::open_path(&merged_p3d).expect("open merged"));
    assert_eq!(merged_reader.index_view().header().version, P3D_VERSION);
    assert!(merged_reader.index_view().soa_3d().has_ref_seq_sub_arena());
    let wwpdb_reader = Arc::new(StructureVaultReader::open_path(&wwpdb_p3d).expect("open wwpdb"));
    (merged_reader, wwpdb_reader)
}

fn eval_chimeric_chain_geometry(
    chain: &pvault_storage::p3d::ResolvedP3dChain,
    accession: &str,
    contact_pairs: &[pvault_storage::p3d::ResidueContactQuery],
    ref_segment_target: pvault_core::types::RefSegmentTarget<'_>,
) -> anyhow::Result<pvault_storage::p3d::Geometry3dReportDto> {
    pvault_storage::p3d::evaluate_3d_geometry_report_rebased(
        pvault_storage::p3d::GeometryReportEvalInput {
            seq_id: chain.chain_id.get(),
            accession: accession.to_owned(),
            coordinate_frame: pvault_storage::p3d::GeometryCoordinateFrame::CanonicalUniprot,
            origin_0based: chain.span.start().get(),
            full_seq_len: None,
            seq_residues: &chain.residues,
            ensemble: &chain.ensemble,
            precomputed_3di: Some(&chain.states_3di),
            contact_pairs,
            col_entropies: None,
            atom_to_centroid_col: None,
            is_experimental: true,
            termini: chain.termini,
            signal_peptide_override: pvault_core::biophysics::SignalPeptideOverride::Predicted,
            bound_cofactors: &chain.bound_cofactors,
            raw_cofactor_contacts_0based: &chain.cofactor_contact_positions,
            porphyrin_direct_metal_contacts_0based: &[],
            authoritative_disulfide_pairs: &chain.disulfide_pairs,
            authoritative_interchain_disulfide_positions: &chain.interchain_disulfide_positions,
            ref_segments: &chain.ref_segments,
            ref_segment_target,
        },
    )
}

fn assert_standalone_2rh1_chimeric_geometry(
    p3d_reader: &StructureVaultReader,
    p3d_only_wwpdb: &StructureVaultReader,
) {
    use pvault_core::types::{CanonicalSpan1, RefSegmentTarget};
    use pvault_storage::p3d::{GeometryCoordError, ResidueContactQuery};

    let c_2rh1 = p3d_reader
        .resolve_and_load_chain_by_selector("2RH1_A")
        .expect("load 2RH1_A");
    assert_eq!(c_2rh1.ref_segments.len(), 3);
    assert_eq!(
        c_2rh1.span.start().get(),
        0,
        "merge-3d --sifts-uniprot MUST keep chimeric span_start == 0"
    );

    let q_113_293 = ResidueContactQuery::from_1based(113, 293).expect("113-293");
    let q_113_245 = ResidueContactQuery::from_1based(113, 245).expect("113-245");
    let q_10_20 = ResidueContactQuery::from_1based(10, 20).expect("10-20");

    let rep_2rh1 = eval_chimeric_chain_geometry(
        &c_2rh1,
        &c_2rh1.accession,
        &[q_113_293],
        RefSegmentTarget::PrimaryAccession,
    )
    .expect("measure 2RH1_A Asp113-Asn293");
    assert_eq!(
        rep_2rh1.canonical_span,
        CanonicalSpan1::from_raw_1based(29, 342),
        "2RH1_A canonical_span must be 29..=342, never fabricating > 413"
    );
    let ca_dist = rep_2rh1.pair_distances[0].ca_ca_angstroms;
    assert!(
        (ca_dist - 15.38).abs() < 0.15,
        "2RH1_A Asp113-Asn293 must measure true ADRB2 distance ~15.38 A (NOT ~50+ A into T4L), got {ca_dist:.2} A"
    );

    let err_245 = eval_chimeric_chain_geometry(
        &c_2rh1,
        &c_2rh1.accession,
        &[q_113_245],
        RefSegmentTarget::PrimaryAccession,
    )
    .expect_err("Excised ICL3 residue 245 must fail closed");
    assert_eq!(
        err_245.downcast_ref::<GeometryCoordError>(),
        Some(&GeometryCoordError::UnmodeledPolymerGap {
            requested_1based: 245,
            gap_start_1based: 231,
            gap_end_1based: 262,
        }),
        "Excised ICL3 residue 245 must return UnmodeledPolymerGap 231..=262"
    );

    let c_t4l = p3d_reader
        .resolve_and_load_chain_by_selector("P00720")
        .expect("resolve P00720 via PV3DREF1 reverse acc_index");
    let rep_t4l = eval_chimeric_chain_geometry(
        &c_t4l,
        "P00720",
        &[q_10_20],
        RefSegmentTarget::AccessionOrPrimary("P00720"),
    )
    .expect("measure P00720");
    assert_eq!(
        rep_t4l.canonical_span,
        CanonicalSpan1::from_raw_1based(2, 161),
        "P00720 reverse lookup must project T4L span 2..=161"
    );
    assert!(rep_t4l.pair_distances[0].ca_ca_angstroms.is_finite());

    let best_wwpdb = p3d_only_wwpdb
        .resolve_and_load_chain_by_selector("P07550")
        .expect("resolve P07550 in wwpdb-only p3d");
    assert_eq!(
        best_wwpdb.accession, "2RH1_A",
        "High-res 20aa epitope fusion 9EPI_A (220aa total) MUST NOT hijack P07550 ranking over 2RH1_A (282aa target)"
    );
}

fn assert_joined_chimeric_constellations_and_linear_isolation(
    svc_wwpdb: &VaultService<pvault_storage::backend::LocalMmapStorage>,
    adrb2_full: &[Residue],
) {
    // Linear-consumer isolation: default `resolve_sequence_ensemble_3d` and `export_sequence_pdb`
    // MUST NOT leak T4L fusion atoms (202-aa single monotonic ADRB2 segment only!).
    let linear_res = svc_wwpdb
        .resolve_sequence_ensemble_3d(SeqId::new(0).expect("seq0"), adrb2_full)
        .expect("linear resolve");
    assert!(
        linear_res.chain_residues.len() <= 202,
        "Linear consumer resolve_sequence_ensemble_3d must isolate chimeric T4L fusion (got {} residues, expected <= 202)",
        linear_res.chain_residues.len()
    );
    let pdb_export = svc_wwpdb
        .export_sequence_pdb(SeqId::new(0).expect("seq0"), 0)
        .expect("export_sequence_pdb");
    assert!(pdb_export.contains("ATOM"));

    // Constellation search parity across bare `WHERE triad = ...` and `WHERE chain(triad = ...)`
    // on the chimeric 2RH1_A chain!
    let expr_bare =
        crate::dsl::FilterExpr::parse("triad = '113D-293N:14.0..17.0'").expect("parse bare triad");
    let bm_bare = svc_wwpdb
        .evaluate_filter_expr(&expr_bare)
        .expect("eval bare triad");
    assert!(bm_bare.contains(0));
    assert!(!bm_bare.contains(1));

    let expr_chain = crate::dsl::FilterExpr::parse("chain(triad = '113D-293N:14.0..17.0')")
        .expect("parse chain triad");
    let bm_chain = svc_wwpdb
        .evaluate_filter_expr(&expr_chain)
        .expect("eval chain triad");
    assert!(bm_chain.contains(0));

    // Excised ICL3 245-anchored constellation MUST NOT match!
    let expr_gap =
        crate::dsl::FilterExpr::parse("triad = '113D-245A:0.0..50.0'").expect("parse gap triad");
    let bm_gap = svc_wwpdb
        .evaluate_filter_expr(&expr_gap)
        .expect("eval gap triad");
    assert!(!bm_gap.contains(0));
}

#[test]
fn wave_s4a_2rh1_chimeric_end_to_end_merge_3d_ranking_constellation_and_linear_isolation() {
    use pvault_core::types::{CanonicalSpan1, VaultEntityKind};
    use pvault_storage::p3d::{GeometryCoordError, ResidueContactQuery};

    let dir = tempfile::tempdir().expect("tempdir");
    let (p3d_reader, p3d_only_wwpdb) = build_s4a_chimeric_p3d_readers(dir.path());
    assert_standalone_2rh1_chimeric_geometry(&p3d_reader, &p3d_only_wwpdb);

    // Full-length .pvault (P07550 413aa + P00720 164aa) with .p3djoin attached
    let pvault_path = dir.path().join("sprot_chimera.pvault");
    let mut adrb2_full = vec![Residue::A; 413];
    adrb2_full[112] = Residue::D;
    adrb2_full[292] = Residue::N;
    let t4l_full = vec![Residue::A; 164];
    let mut v_writer = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein)
        .with_spool_dir(dir.path());
    v_writer
        .add_cluster(IngestCluster {
            family_accession: "sp|P07550|ADRB2_HUMAN".to_owned(),
            family_id_name: String::new(),
            centroid: adrb2_full.clone(),
            col_entropy_bins: Vec::new(),
            members: vec![IngestMember::centroid(
                "sp|P07550|ADRB2_HUMAN".to_owned(),
                "Beta-2 adrenergic receptor OS=Homo sapiens OX=9606 GN=ADRB2".to_owned(),
                TaxId::new(9606),
                u16::try_from(adrb2_full.len()).expect("u16"),
            )],
        })
        .expect("add P07550");
    v_writer
        .add_cluster(IngestCluster {
            family_accession: "sp|P00720|LYS_BPT4".to_owned(),
            family_id_name: String::new(),
            centroid: t4l_full.clone(),
            col_entropy_bins: Vec::new(),
            members: vec![IngestMember::centroid(
                "sp|P00720|LYS_BPT4".to_owned(),
                "Endolysin OS=Escherichia phage T4".to_owned(),
                TaxId::new(10665),
                u16::try_from(t4l_full.len()).expect("u16"),
            )],
        })
        .expect("add P00720");
    v_writer.finish(&pvault_path).expect("finish pvault");

    let v_reader = Arc::new(
        VaultReader::open(
            pvault_storage::backend::LocalMmapStorage::open(&pvault_path).expect("open pvault"),
        )
        .expect("reader"),
    );

    let q_113_293 = ResidueContactQuery::from_1based(113, 293).expect("113-293");
    let q_113_245 = ResidueContactQuery::from_1based(113, 245).expect("113-245");
    let q_10_20 = ResidueContactQuery::from_1based(10, 20).expect("10-20");

    let svc_wwpdb =
        VaultService::new(Arc::clone(&v_reader)).with_structure_vault(Arc::clone(&p3d_only_wwpdb));
    let geom_p07550 = svc_wwpdb
        .measure_3d_by_accession("P07550", vec![q_113_293])
        .expect("measure P07550 via p3djoin");
    assert_eq!(
        geom_p07550.canonical_span,
        CanonicalSpan1::from_raw_1based(29, 342)
    );
    let ca_joined = geom_p07550.pair_distances[0].ca_ca_angstroms;
    assert!((ca_joined - 15.38).abs() < 0.15);
    let err_joined_245 = svc_wwpdb
        .measure_3d_by_accession("P07550", vec![q_113_245])
        .expect_err("Excised ICL3 245 via p3djoin must fail closed");
    assert_eq!(
        err_joined_245.downcast_ref::<GeometryCoordError>(),
        Some(&GeometryCoordError::UnmodeledPolymerGap {
            requested_1based: 245,
            gap_start_1based: 231,
            gap_end_1based: 262,
        })
    );
    let geom_p00720 = svc_wwpdb
        .measure_3d_by_accession("P00720", vec![q_10_20])
        .expect("measure P00720 via p3djoin");
    assert_eq!(
        geom_p00720.canonical_span,
        CanonicalSpan1::from_raw_1based(2, 161)
    );
    assert!(geom_p00720.pair_distances[0].ca_ca_angstroms.is_finite());

    // Co-resident ranking parity (standalone .p3d vs .p3djoin) + epitope anti-hijack
    let svc_merged =
        VaultService::new(Arc::clone(&v_reader)).with_structure_vault(Arc::clone(&p3d_reader));
    let best_merged_standalone = p3d_reader
        .resolve_and_load_chain_by_selector("P07550")
        .expect("standalone merged P07550");
    let best_merged_join = svc_merged
        .resolve_p3d_chain_for_seq(SeqId::new(0).expect("seq0"))
        .expect("p3djoin merged P07550");
    let best_join_acc = p3d_reader
        .metadata()
        .get_accession(SeqId::new(best_merged_join.chain_id.get()).expect("cid"))
        .expect("acc");
    assert_ne!(best_merged_standalone.accession, "9EPI_A");
    assert_ne!(best_join_acc, "9EPI_A");
    assert_eq!(best_merged_standalone.accession, best_join_acc);

    assert_joined_chimeric_constellations_and_linear_isolation(&svc_wwpdb, &adrb2_full);
}

struct Pass1HitSpec<'a> {
    cid: u32,
    acc: &'a str,
    src: StructureSource,
    res: Option<f32>,
    pct_id_1d: u8,
    cov_q: u8,
    cov_t: u8,
    span_len: u16,
    tm: f32,
}

fn make_pass1_rank_hit(s: &Pass1HitSpec<'_>) -> pvault_storage::p3d::P3dStructuralSearchHitDto {
    pvault_storage::p3d::P3dStructuralSearchHitDto {
        chain_id: s.cid,
        accession: s.acc.to_owned(),
        secondary_accession: None,
        description: String::new(),
        tax_id: None,
        span_len: s.span_len,
        mean_plddt: (!s.src.is_experimental()).then_some(95),
        mean_b_factor: s.src.is_experimental().then_some(20.0),
        resolution_angstroms: s.res,
        source: s.src.as_str().to_owned(),
        license: String::new(),
        alignment_score: 500,
        bit_score: 200.0,
        e_value: 1e-30,
        pct_id_1d: s.pct_id_1d,
        pct_id_3di: 90,
        cov_query: s.cov_q,
        cov_target: s.cov_t,
        query_span: pvault_core::types::ConstructSpan1::from_raw_1based(1, 100).expect("span"),
        target_span: pvault_core::types::ModelAtomSpan1::from_raw_1based(1, s.span_len)
            .expect("tspan"),
        aln_len: u32::from(s.span_len),
        matches_1d: s.span_len,
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: String::new(),
        tm_score: Some(s.tm),
        tm_score_query: Some(s.tm),
        superposed_rmsd_angstroms: Some(1.0),
        lddt: Some(0.95),
        fold_similarity_class: Some(pvault_3d::FoldSimilarityClass::SameGlobalFold),
        fold_probability: Some(0.99),
    }
}

#[test]
fn pass1_template_rank_key_bidirectional_completeness_tiers() {
    use crate::service::structure3d::TemplateRankKey;

    let rank = |s: Pass1HitSpec<'_>| {
        TemplateRankKey::from_structural_hit(
            &make_pass1_rank_hit(&s),
            None,
            s.span_len,
            s.cov_q,
            s.cov_t,
        )
    };
    let k_3fi5 = rank(Pass1HitSpec {
        cid: 1,
        acc: "3FI5_A",
        src: StructureSource::WwPdb,
        res: Some(1.8),
        pct_id_1d: 100,
        cov_q: 100,
        cov_t: 100,
        span_len: 164,
        tm: 0.99,
    });
    let k_4wtv = rank(Pass1HitSpec {
        cid: 2,
        acc: "4WTV_A",
        src: StructureSource::WwPdb,
        res: Some(1.5),
        pct_id_1d: 100,
        cov_q: 100,
        cov_t: 42,
        span_len: 400,
        tm: 0.99,
    });
    assert!(k_3fi5 < k_4wtv);

    let k_exp_multidom = rank(Pass1HitSpec {
        cid: 3,
        acc: "1EXP_A",
        src: StructureSource::WwPdb,
        res: Some(2.0),
        pct_id_1d: 100,
        cov_q: 100,
        cov_t: 21,
        span_len: 1200,
        tm: 0.95,
    });
    let k_afdb = rank(Pass1HitSpec {
        cid: 4,
        acc: "AF-P99999-F1",
        src: StructureSource::AfdbSwissProt,
        res: None,
        pct_id_1d: 100,
        cov_q: 100,
        cov_t: 100,
        span_len: 250,
        tm: 0.99,
    });
    assert!(k_exp_multidom < k_afdb);

    let k_1xq8 = rank(Pass1HitSpec {
        cid: 5,
        acc: "1XQ8_A",
        src: StructureSource::WwPdb,
        res: None,
        pct_id_1d: 100,
        cov_q: 100,
        cov_t: 100,
        span_len: 140,
        tm: 0.95,
    });
    let k_9ic7 = rank(Pass1HitSpec {
        cid: 6,
        acc: "9IC7_n",
        src: StructureSource::WwPdb,
        res: Some(1.9),
        pct_id_1d: 95,
        cov_q: 70,
        cov_t: 100,
        span_len: 98,
        tm: 0.95,
    });
    // Under Wave 3 Pillar A: 1.9 A HighResExperimental (9IC7_n) beats NMR (1XQ8_A) in accuracy_tier!
    assert!(k_9ic7 < k_1xq8);
}

#[test]
fn pass1_template_rank_key_branch_and_bound_lb_soundness() {
    use crate::service::structure3d::{TemplateRankKey, optimistic_target_cov_pct};

    for &(construct_len, span_len, aligned_pairs, pct_id, tm_score) in &[
        (164u32, 164u32, 164u32, 100u8, 0.99f32),
        (171, 164, 158, 96, 0.92),
        (164, 400, 160, 98, 0.85),
        (250, 1200, 240, 100, 0.91),
        (140, 98, 95, 94, 0.77),
        (526, 131, 125, 100, 0.90),
    ] {
        let opt_aligned = u16::try_from(construct_len.min(span_len)).expect("u16");
        let opt_cov_q =
            u8::try_from(((construct_len.min(span_len) * 100) / construct_len).min(100))
                .expect("pct");
        let opt_cov_t = optimistic_target_cov_pct(span_len, construct_len);
        let exact_aligned = u16::try_from(aligned_pairs).expect("u16");
        let exact_cov_q =
            u8::try_from(((aligned_pairs * 100) / construct_len).min(100)).expect("pct");
        let exact_cov_t = u8::try_from(((aligned_pairs * 100) / span_len).min(100)).expect("pct");
        let hit = make_pass1_rank_hit(&Pass1HitSpec {
            cid: 7,
            acc: "1TST_A",
            src: StructureSource::WwPdb,
            res: Some(1.8),
            pct_id_1d: pct_id,
            cov_q: exact_cov_q,
            cov_t: exact_cov_t,
            span_len: u16::try_from(span_len).expect("u16"),
            tm: tm_score,
        });
        let mut lb_hit = hit.clone();
        lb_hit.pct_id_1d = 100;
        let lb_key =
            TemplateRankKey::from_structural_hit(&lb_hit, None, opt_aligned, opt_cov_q, opt_cov_t);
        let exact_key = TemplateRankKey::from_structural_hit(
            &hit,
            None,
            exact_aligned,
            exact_cov_q,
            exact_cov_t,
        );
        assert!(lb_key <= exact_key);
    }
}

#[test]
fn wave3_pillar_a_template_rank_key_p53_fus_and_same_species_heteromer() {
    use super::{AssemblyPartnerSpeciesClass, TemplateCoverageTier, TemplateRankKey};

    // 1. p53 (P04637, 393 aa): 1.68 A X-ray DBD (2XWR_A, 199 aa = 51% cov) beats 4.6 A cryo-EM 6XRE_M (79%) and AFDB (pLDDT=75).
    let k_2xwr = TemplateRankKey::from_structural_hit(
        &make_pass1_rank_hit(&Pass1HitSpec {
            cid: 101,
            acc: "2XWR_A",
            src: StructureSource::WwPdb,
            res: Some(1.68),
            pct_id_1d: 100,
            cov_q: 51,
            cov_t: 100,
            span_len: 199,
            tm: 0.90,
        }),
        None,
        199,
        51,
        100,
    );
    let k_6xre = TemplateRankKey::from_structural_hit(
        &make_pass1_rank_hit(&Pass1HitSpec {
            cid: 102,
            acc: "6XRE_M",
            src: StructureSource::WwPdb,
            res: Some(4.60),
            pct_id_1d: 100,
            cov_q: 79,
            cov_t: 100,
            span_len: 310,
            tm: 0.92,
        }),
        None,
        310,
        79,
        100,
    );
    assert!(
        k_2xwr < k_6xre,
        "1.68 A p53 DBD (51%) must beat 4.6 A cryo-EM 6XRE_M (79%)"
    );

    // 2. FUS (P35637, 526 aa): folded domain 6SNJ (24% / 131 aa) beats 3% peptide 4FDD (16 aa),
    //    while 100% AFDB (pLDDT >= 70) beats both < 50% fragments in PrimaryConstructCover!
    let k_6snj = TemplateRankKey::from_structural_hit(
        &make_pass1_rank_hit(&Pass1HitSpec {
            cid: 103,
            acc: "6SNJ_A",
            src: StructureSource::WwPdb,
            res: Some(2.0),
            pct_id_1d: 100,
            cov_q: 24,
            cov_t: 100,
            span_len: 131,
            tm: 0.85,
        }),
        None,
        131,
        24,
        100,
    );
    let k_4fdd = TemplateRankKey::from_structural_hit(
        &make_pass1_rank_hit(&Pass1HitSpec {
            cid: 104,
            acc: "4FDD_B",
            src: StructureSource::WwPdb,
            res: Some(1.6),
            pct_id_1d: 100,
            cov_q: 3,
            cov_t: 100,
            span_len: 16,
            tm: 0.60,
        }),
        None,
        16,
        3,
        100,
    );
    assert_eq!(
        k_6snj.authority.pre_species.coverage_tier,
        TemplateCoverageTier::FoldedSubdomain
    );
    assert_eq!(
        k_4fdd.authority.pre_species.coverage_tier,
        TemplateCoverageTier::ShortPeptideOrFragment
    );
    assert!(
        k_6snj < k_4fdd,
        "FUS 24% folded domain 6SNJ must beat 3% peptide 4FDD"
    );

    // 3. 4-tier AssemblyPartnerSpeciesClass: Standalone monomer (1EXR_A) < SameSpeciesHeteromer
    //    (1DXT_B / 9PCQ_B00A) < NonAssembly1AsuCopy (1UIW_F) < CrossSpeciesHeteromer (7DHI_R).
    let mut k_mono = k_2xwr;
    k_mono.authority.partner_species_class = AssemblyPartnerSpeciesClass::SameSpeciesOrMonomer;
    let mut k_same_het = k_2xwr;
    k_same_het.authority.partner_species_class = AssemblyPartnerSpeciesClass::SameSpeciesHeteromer;
    let mut k_non_asm1 = k_2xwr;
    k_non_asm1.authority.partner_species_class = AssemblyPartnerSpeciesClass::NonAssembly1AsuCopy;
    let mut k_cross_het = k_2xwr;
    k_cross_het.authority.partner_species_class =
        AssemblyPartnerSpeciesClass::CrossSpeciesHeteromer;
    assert!(k_mono < k_same_het && k_same_het < k_non_asm1 && k_non_asm1 < k_cross_het);
}

#[test]
fn wave4c_b1_template_rank_key_coverage_before_resolution_hbb_regression() {
    use super::AssemblyPartnerSpeciesClass;

    // B1 P68871 HBB regression: 1DXT_B (100% cov, 1.70 A, SameSpeciesHeteromer) must beat
    // both 1UIW_B (99% cov, 1.50 A, SameSpeciesHeteromer) and 1UIW_F (98% cov, 1.50 A,
    // NonAssembly1AsuCopy) in Phase A TemplateRankKey AND Phase B/Stage 5 TemplatePostIdentityTieKey.
    let mut k_1dxt_b = rank_test_hit(TestHitSpec {
        cid: 870_677,
        src: "pdb100",
        pct_id: 100,
        cov: 100,
        res: Some(1.70),
        b_fac: Some(18.0),
        plddt: None,
        tm: 1.0,
    });
    k_1dxt_b.authority.partner_species_class = AssemblyPartnerSpeciesClass::SameSpeciesHeteromer;
    let mut k_1uiw_b = rank_test_hit(TestHitSpec {
        cid: 509_827,
        src: "pdb100",
        pct_id: 100,
        cov: 99,
        res: Some(1.50),
        b_fac: Some(12.0),
        plddt: None,
        tm: 0.995,
    });
    k_1uiw_b.authority.partner_species_class = AssemblyPartnerSpeciesClass::SameSpeciesHeteromer;
    let mut k_1uiw_f = rank_test_hit(TestHitSpec {
        cid: 525_212,
        src: "pdb100",
        pct_id: 100,
        cov: 98,
        res: Some(1.50),
        b_fac: Some(12.0),
        plddt: None,
        tm: 0.994,
    });
    k_1uiw_f.authority.partner_species_class = AssemblyPartnerSpeciesClass::NonAssembly1AsuCopy;
    assert!(
        k_1dxt_b < k_1uiw_b && k_1uiw_b < k_1uiw_f,
        "1DXT_B (100% cov, 1.70 A) must beat 1UIW_B (99% cov, 1.50 A) and 1UIW_F (NonAssembly1AsuCopy)"
    );
    assert!(
        k_1dxt_b.post_identity_tie_key() < k_1uiw_b.post_identity_tie_key(),
        "TemplatePostIdentityTieKey must agree strictly with TemplateRankKey (coverage before sub-tier resolution)"
    );
}

fn mk_test_asm1_op(
    src_ord: u32,
    rot_3x3: [f32; 9],
    trans: [f32; 3],
    label: &str,
) -> pvault_core::types::RawAssemblyOp {
    use pvault_core::types::{ASM_OP_BIOMT_ASSEMBLY1, ASM_OP_CONFORMER_RMSD_OK, RawAssemblyOp};
    RawAssemblyOp {
        rot_3x3,
        trans,
        source_chain_id: src_ord,
        mate_chain_label: RawAssemblyOp::encode_mate_chain_label(label),
        flags: ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK,
        assembly_id: 1,
        reserved: [0; 6],
    }
}

fn build_rm162_asm2_test_vault(
    p3d_path: &std::path::Path,
) -> (
    Vec<pvault_core::types::Residue>,
    pvault_storage::p3d::reader::StructureVaultReader<
        pvault_storage::p3d::backend::LocalP3dMmapStorage,
    >,
) {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, CanonicalSpan0,
        ExperimentalResolution, RawChainAssemblyMeta, Residue, StructureSource, TaxId,
    };
    use pvault_storage::p3d::P3dChainInput;
    use pvault_storage::p3d::backend::LocalP3dMmapStorage;
    use pvault_storage::p3d::reader::StructureVaultReader;
    use pvault_storage::p3d::writer::StructureVaultWriter;

    let deg = core::f32::consts::PI / 180.0;
    let seq: Vec<Residue> = (0..24).map(|i| Residue::ALL[i % 20]).collect();
    let angles = vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); seq.len()];
    let mut base_atoms = synthesize_ideal_backbone(&seq, &angles);
    for a in &mut base_atoms {
        for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            pt[0] += 120.0;
            pt[1] += 40.0;
        }
    }
    let state0 = AnchoredTorsionFrame::from_cartesian(&seq, &base_atoms, None).expect("encode");
    let states_3di = pvault_3d::extract_3di_sequence_with_gaps(&base_atoms, &[]);

    let id_rot = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let c_x = base_atoms.iter().map(|a| a.ca[0]).sum::<f32>() / (base_atoms.len() as f32);
    let c_y = base_atoms.iter().map(|a| a.ca[1]).sum::<f32>() / (base_atoms.len() as f32);
    let (s, co) = 0.001_f32.sin_cos();
    let near_rot = [co, -s, 0.0, s, co, 0.0, 0.0, 0.0, 1.0];
    let near_trans = [c_x - (co * c_x - s * c_y), c_y - (s * c_x + co * c_y), 0.0];
    let dup_self_ops = [
        mk_test_asm1_op(0, id_rot, [0.0, 0.0, 0.0], "A"),
        mk_test_asm1_op(0, near_rot, near_trans, "A#2"),
    ];

    let mut ops_30 = vec![mk_test_asm1_op(1, id_rot, [0.0, 0.0, 0.0], "B")];
    for idx in 1..28usize {
        ops_30.push(mk_test_asm1_op(
            1,
            id_rot,
            [0.0, (idx as f32) * 150.0, 0.0],
            &format!("B#{idx}"),
        ));
    }
    let shift_tail_to_head = [
        base_atoms[2].ca[0] - base_atoms[20].ca[0] + 5.5,
        base_atoms[2].ca[1] - base_atoms[20].ca[1],
        base_atoms[2].ca[2] - base_atoms[20].ca[2],
    ];
    ops_30.push(mk_test_asm1_op(1, id_rot, shift_tail_to_head, "B#28"));
    ops_30.push(mk_test_asm1_op(1, id_rot, [0.0, 5000.0, 0.0], "B#29"));
    let trunc_ops = [mk_test_asm1_op(0, id_rot, [0.0, 0.0, 0.0], "A")];

    let mut pw = StructureVaultWriter::new();
    let eid_dup = pw.register_assembly_entry(&dup_self_ops).expect("eid dup");
    let eid_30 = pw.register_assembly_entry(&ops_30).expect("eid 30");
    let eid_trunc = pw.register_assembly_entry(&trunc_ops).expect("eid trunc");
    let asm_flags = CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1;
    let specs = [
        ("1DUP_A", 2u16, Some(eid_dup)),
        ("1BIG_B", 30u16, Some(eid_30)),
        ("1MON_C", 1u16, None),
        ("1TRN_D", 2u16, Some(eid_trunc)),
    ];
    for (acc, copies, eid_opt) in specs {
        let mut prep = StructureVaultWriter::prepare_chain_input_with_license(
            P3dChainInput {
                accession: acc.to_owned(),
                secondary_accession: None,
                description: acc.to_owned(),
                tax_id: TaxId::new(9606),
                residues: seq.clone(),
                span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).expect("len"))
                    .expect("span"),
                resolution: ExperimentalResolution::from_hundredths(180),
                source: StructureSource::WwPdb,
                col0_quality_q: 36,
                col1_worst_quality_q: 44,
                states_3di: states_3di.clone(),
                state0_frame: state0.clone(),
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            },
            None,
        )
        .expect("prep");
        prep.common.assembly_meta = RawChainAssemblyMeta {
            assembly1_homomer_copies: copies,
            assembly1_total_chains: copies,
            flags: asm_flags,
            reserved: [0; 3],
        };
        if let Some(eid) = eid_opt {
            prep.common.assembly_entry_id = eid;
        }
        pw.add_prepared_chain(prep).expect("add");
    }
    pw.finish(p3d_path).expect("finish");
    let reader = StructureVaultReader::open(LocalP3dMmapStorage::open(p3d_path).expect("open"))
        .expect("reader");
    (seq, reader)
}

#[test]
fn compute_pv3dasm2_oligomer_interface_mask_full_assembly_dedup_and_cropped_homomer() {
    use crate::service::structure3d::compute_pv3dasm2_oligomer_interface_mask;
    use pvault_core::types::P3dChainId;

    let tmp = tempfile::tempdir().expect("tempdir");
    let (seq, reader) = build_rm162_asm2_test_vault(&tmp.path().join("rm162_asm2.p3d"));
    let cid_for = |acc: &str| -> P3dChainId {
        let sid = reader.metadata().lookup_accession(acc).expect("lookup acc");
        P3dChainId::new(sid.get()).expect("cid")
    };

    // 1. Far-from-origin duplicate self-op must NOT self-collide (returns None).
    let cid_dup = cid_for("1DUP_A");
    let atoms_dup = reader
        .load_chain(cid_dup)
        .expect("load dup")
        .ensemble
        .state0
        .reconstruct_full(&seq)
        .expect("recon dup");
    assert_eq!(
        compute_pv3dasm2_oligomer_interface_mask(&reader, cid_dup, &atoms_dup),
        None
    );

    // 2. Non-anchor partner at op index 28 (past 24) MUST be detected!
    let cid_big = cid_for("1BIG_B");
    let atoms_big = reader
        .load_chain(cid_big)
        .expect("load big")
        .ensemble
        .state0
        .reconstruct_full(&seq)
        .expect("recon big");
    let mask_full = compute_pv3dasm2_oligomer_interface_mask(&reader, cid_big, &atoms_big)
        .expect("partner at op index 28 must be detected");
    assert!(
        mask_full[2],
        "atom 2 must contact translated partner atom 20"
    );
    assert!(
        !mask_full.iter().all(|&b| b),
        "non-interface residues must remain false"
    );

    // 3. Cropped homomer sub-slice [0..10] MUST still detect partner's un-sliced tail atom 20!
    let mask_cropped = compute_pv3dasm2_oligomer_interface_mask(&reader, cid_big, &atoms_big[..10])
        .expect("cropped homomer must decode full partner chain");
    assert_eq!(mask_cropped.len(), 10);
    assert!(
        mask_cropped[2],
        "cropped atom 2 must detect contact with full partner atom 20"
    );

    // 4. Monomer returns None (0.0 ULP unchanged).
    let cid_mon = cid_for("1MON_C");
    assert_eq!(
        compute_pv3dasm2_oligomer_interface_mask(&reader, cid_mon, &atoms_big),
        None
    );

    // 5. Truncated assembly missing self-op fails closed to None.
    let cid_trn = cid_for("1TRN_D");
    assert_eq!(
        compute_pv3dasm2_oligomer_interface_mask(&reader, cid_trn, &atoms_big),
        None
    );
}

#[test]
fn resolve_pv3dasm2_oligomer_context_crops_partners_enforces_budget_and_monomer_fast_exit() {
    use crate::service::structure3d::resolve_pv3dasm2_oligomer_context;
    use pvault_core::types::P3dChainId;

    let tmp = tempfile::tempdir().expect("tempdir");
    let (seq, reader) = build_rm162_asm2_test_vault(&tmp.path().join("rm164_asm2.p3d"));
    let cid_for = |acc: &str| -> P3dChainId {
        let sid = reader.metadata().lookup_accession(acc).expect("lookup acc");
        P3dChainId::new(sid.get()).expect("cid")
    };

    let cid_big = cid_for("1BIG_B");
    let atoms_big = reader
        .load_chain(cid_big)
        .expect("load big")
        .ensemble
        .state0
        .reconstruct_full(&seq)
        .expect("recon big");

    // 1. Monomer fast-exits None with zero partner context.
    let cid_mon = cid_for("1MON_C");
    assert!(resolve_pv3dasm2_oligomer_context(&reader, cid_mon, &atoms_big, 2048).is_none());

    // 2. Duplicate self-op must NOT produce self-collision partner context.
    let cid_dup = cid_for("1DUP_A");
    let atoms_dup = reader
        .load_chain(cid_dup)
        .expect("load dup")
        .ensemble
        .state0
        .reconstruct_full(&seq)
        .expect("recon dup");
    assert!(resolve_pv3dasm2_oligomer_context(&reader, cid_dup, &atoms_dup, 2048).is_none());

    // 3. Multi-chain complex produces both interface_mask (<= 8 A) and cropped partner_context (<= 15 A).
    let ctx = resolve_pv3dasm2_oligomer_context(&reader, cid_big, &atoms_big, 2048)
        .expect("complex context");
    let mask = ctx.interface_mask.as_deref().expect("interface mask");
    assert!(mask[2]);
    let partner = ctx.partner_context.as_ref().expect("partner context");
    assert!(!partner.is_empty());
    assert!(
        partner.len() < seq.len(),
        "15 A crop should exclude distant partner residues"
    );
    assert!(partner.chain_ids.iter().all(|&cid| cid >= 1));
    assert_eq!(partner.atoms.len(), partner.residues.len());
    assert_eq!(partner.atoms.len(), partner.chain_ids.len());
    assert_eq!(partner.atoms.len(), partner.partner_orig_res_idx.len());
    assert!(ctx.partners_evaluated >= 1);

    // 4. Tight budget strictly caps partner_len <= max_total - target_len (closest residues first).
    let tight =
        resolve_pv3dasm2_oligomer_context(&reader, cid_big, &atoms_big, atoms_big.len() + 3)
            .expect("tight budget context");
    assert!(tight.interface_mask.is_some());
    let tight_partner = tight.partner_context.as_ref().expect("tight partner");
    assert_eq!(tight_partner.len(), 3);

    // 5. Exhausted budget (target_len >= max_total) fails closed to partner_context = None while
    //    preserving the 8 A interface_mask.
    let zero_budget =
        resolve_pv3dasm2_oligomer_context(&reader, cid_big, &atoms_big, atoms_big.len())
            .expect("zero budget context");
    assert!(zero_budget.interface_mask.is_some());
    assert!(zero_budget.partner_context.is_none());
}

fn build_ki11a_test_pvtax(dir: &std::path::Path) -> pvault_storage::taxonomy::TaxPvtaxView {
    use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};
    use std::fmt::Write as _;

    const NODES: &[(u32, u32, &str, &str)] = &[
        (1, 1, "no rank", "root"),
        (131_567, 1, "no rank", "cellular organisms"),
        (2, 131_567, "superkingdom", "Bacteria"),
        (562, 2, "species", "Escherichia coli"),
        (83333, 562, "strain", "Escherichia coli K-12"),
        (1901, 2, "species", "Streptomyces clavuligerus"),
        (2759, 131_567, "superkingdom", "Eukaryota"),
        (9606, 2759, "species", "Homo sapiens"),
    ];
    let (mut nodes, mut names) = (String::new(), String::new());
    for &(tid, parent, rank, name) in NODES {
        let _ = writeln!(nodes, "{tid}\t|\t{parent}\t|\t{rank}\t|");
        let _ = writeln!(names, "{tid}\t|\t{name}\t|\t\t|\tscientific name\t|");
    }
    let taxdump = dir.join("ki11a_taxdump");
    std::fs::create_dir_all(&taxdump).expect("mkdir");
    std::fs::write(taxdump.join("nodes.dmp"), nodes).expect("nodes");
    std::fs::write(taxdump.join("names.dmp"), names).expect("names");
    let tax_path = dir.join("ki11a.pvtax");
    TaxPvtaxBuilder::build_to_file(
        &TaxonomyInputSource::detect(&taxdump).expect("detect"),
        &tax_path,
        "2026_12",
    )
    .expect("build pvtax");
    TaxPvtaxView::open(
        &tax_path,
        pvault_storage::format::IntegrityPolicy::VerifyAllCrc32c,
    )
    .expect("open pvtax")
}

fn build_ki11a_asm2_test_vault(
    p3d_path: &std::path::Path,
) -> (
    Vec<pvault_core::types::Residue>,
    pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
) {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, CanonicalSpan0,
        ExperimentalResolution, RawChainAssemblyMeta, Residue, StructureSource, TaxId,
    };
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };

    let seq: Vec<Residue> = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let torsions = vec![
        (
            -57.0_f32.to_radians(),
            -47.0_f32.to_radians(),
            core::f32::consts::PI,
        );
        seq.len()
    ];
    let atoms = synthesize_ideal_backbone(&seq, &torsions);
    let state0 = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None).expect("frame");
    let states_3di = extract_3di_sequence(&atoms);
    let id_rot = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let near_shift = [5.5, 0.0, 0.0];

    let mut pw = StructureVaultWriter::new();
    // cids: 0=9Q0C_A (562, 1.78A), 1=9Q0C_B (1901 BLIP), 2=1XPB_A (562 monomer, 1.90A),
    //       3=2LOW_A (562 monomer, 3.20A), 4=1HMR_A (9606, 1.85A), 5=1HMR_B (9606),
    //       6=1STR_A (562, 1.85A), 7=1STR_B (83333 strain of 562).
    let eid_cross = pw
        .register_assembly_entry(&[
            mk_test_asm1_op(0, id_rot, [0.0; 3], "A"),
            mk_test_asm1_op(1, id_rot, near_shift, "B"),
        ])
        .expect("eid_cross");
    let eid_same = pw
        .register_assembly_entry(&[
            mk_test_asm1_op(4, id_rot, [0.0; 3], "A"),
            mk_test_asm1_op(5, id_rot, near_shift, "B"),
        ])
        .expect("eid_same");
    let eid_strain = pw
        .register_assembly_entry(&[
            mk_test_asm1_op(6, id_rot, [0.0; 3], "A"),
            mk_test_asm1_op(7, id_rot, near_shift, "B"),
        ])
        .expect("eid_strain");

    let asm_flags = CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1;
    let specs: [(&str, u32, u16, u16, Option<u32>); 8] = [
        ("9Q0C_A", 562, 178, 2, Some(eid_cross)),
        ("9Q0C_B", 1901, 178, 2, Some(eid_cross)),
        ("1XPB_A", 562, 190, 1, None),
        ("2LOW_A", 562, 320, 1, None),
        ("1HMR_A", 9606, 185, 2, Some(eid_same)),
        ("1HMR_B", 9606, 185, 2, Some(eid_same)),
        ("1STR_A", 562, 185, 2, Some(eid_strain)),
        ("1STR_B", 83333, 185, 2, Some(eid_strain)),
    ];
    for (acc, tax, res_h, total_chains, eid_opt) in specs {
        let mut prep = StructureVaultWriter::prepare_chain_input_with_license(
            P3dChainInput {
                accession: acc.to_owned(),
                secondary_accession: None,
                description: acc.to_owned(),
                tax_id: TaxId::new(tax),
                residues: seq.clone(),
                span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).expect("len"))
                    .expect("span"),
                resolution: ExperimentalResolution::from_hundredths(res_h),
                source: StructureSource::WwPdb,
                col0_quality_q: 36,
                col1_worst_quality_q: 44,
                states_3di: states_3di.clone(),
                state0_frame: state0.clone(),
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            },
            None,
        )
        .expect("prep");
        prep.common.assembly_meta = RawChainAssemblyMeta {
            assembly1_homomer_copies: 1,
            assembly1_total_chains: total_chains,
            flags: asm_flags,
            reserved: [0; 3],
        };
        if let Some(eid) = eid_opt {
            prep.common.assembly_entry_id = eid;
        }
        pw.add_prepared_chain(prep).expect("add");
    }
    pw.finish(p3d_path).expect("finish");
    let reader = StructureVaultReader::open(LocalP3dMmapStorage::open(p3d_path).expect("open"))
        .expect("reader");
    (seq, reader)
}

#[test]
fn ki11a_monomer_template_rank_key_policy() {
    use crate::service::structure3d::{
        MonomerAssemblyPreference, TemplateRankKey, TemplateRankingPolicy,
        chain_has_cross_species_assembly1_partner,
    };
    use pvault_core::types::P3dChainId;

    let tmp = tempfile::tempdir().expect("tempdir");
    let tax = build_ki11a_test_pvtax(tmp.path());
    let (_seq, reader) = build_ki11a_asm2_test_vault(&tmp.path().join("ki11a_rank.p3d"));
    let cid_for = |acc: &str| -> P3dChainId {
        let sid = reader.metadata().lookup_accession(acc).expect("acc");
        P3dChainId::new(sid.get()).expect("cid")
    };
    let (cid_cross, cid_mono, cid_low, cid_same, cid_strain) = (
        cid_for("9Q0C_A"),
        cid_for("1XPB_A"),
        cid_for("2LOW_A"),
        cid_for("1HMR_A"),
        cid_for("1STR_A"),
    );

    assert!(chain_has_cross_species_assembly1_partner(
        &reader,
        cid_cross,
        Some(&tax)
    ));
    assert!(!chain_has_cross_species_assembly1_partner(
        &reader,
        cid_mono,
        Some(&tax)
    ));
    assert!(!chain_has_cross_species_assembly1_partner(
        &reader,
        cid_same,
        Some(&tax)
    ));
    assert!(!chain_has_cross_species_assembly1_partner(
        &reader,
        cid_strain,
        Some(&tax)
    ));
    assert!(chain_has_cross_species_assembly1_partner(
        &reader, cid_strain, None
    ));

    let view = reader.index_view();
    let mono_pol = TemplateRankingPolicy::new(
        &reader,
        Some(&tax),
        MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
    );
    let neut_pol =
        TemplateRankingPolicy::new(&reader, Some(&tax), MonomerAssemblyPreference::Neutral);
    let key = |cid, pct_id, cov, pol| {
        TemplateRankKey::from_p3d_chain_in_view(cid, &view, pct_id, 100, cov, cov)
            .with_ranking_policy(cid, pol)
    };
    assert!(key(cid_mono, 100, 100, mono_pol) < key(cid_cross, 100, 100, mono_pol));
    assert!(key(cid_cross, 100, 100, neut_pol) < key(cid_mono, 100, 100, neut_pol));
    assert!(key(cid_cross, 100, 100, mono_pol) < key(cid_low, 100, 100, mono_pol));
    assert!(key(cid_same, 100, 100, mono_pol) < key(cid_cross, 100, 100, mono_pol));
    assert!(key(cid_strain, 100, 100, mono_pol) < key(cid_cross, 100, 100, mono_pol));
    assert!(key(cid_mono, 100, 100, mono_pol) < key(cid_same, 100, 100, mono_pol));
    for cid in [cid_cross, cid_mono, cid_low, cid_same, cid_strain] {
        for pol in [mono_pol, neut_pol] {
            assert!(key(cid, 100, 100, pol) <= key(cid, 96, 92, pol));
        }
    }
}

#[test]
fn ki11a_monomer_exogenous_partner_filter() {
    use crate::service::structure3d::{
        AssemblyPartnerFilter, compute_pv3dasm2_oligomer_interface_mask_with_filter,
        resolve_pv3dasm2_oligomer_context_with_filter,
    };
    use pvault_core::types::P3dChainId;

    let tmp = tempfile::tempdir().expect("tempdir");
    let tax = build_ki11a_test_pvtax(tmp.path());
    let (seq, reader) = build_ki11a_asm2_test_vault(&tmp.path().join("ki11a_filter.p3d"));
    let cid_for = |acc: &str| -> P3dChainId {
        let sid = reader.metadata().lookup_accession(acc).expect("acc");
        P3dChainId::new(sid.get()).expect("cid")
    };
    let (cid_cross, cid_same, cid_strain) =
        (cid_for("9Q0C_A"), cid_for("1HMR_A"), cid_for("1STR_A"));
    let load_atoms = |cid: P3dChainId| {
        reader
            .load_chain(cid)
            .expect("load")
            .ensemble
            .state0
            .reconstruct_full(&seq)
            .expect("recon")
    };
    let (atoms_cross, atoms_same, atoms_strain) = (
        load_atoms(cid_cross),
        load_atoms(cid_same),
        load_atoms(cid_strain),
    );

    assert!(
        resolve_pv3dasm2_oligomer_context_with_filter(
            &reader,
            cid_cross,
            &atoms_cross,
            2048,
            AssemblyPartnerFilter::IncludeAllAssembly1Partners,
            Some(&tax),
        )
        .is_some()
    );
    assert!(
        resolve_pv3dasm2_oligomer_context_with_filter(
            &reader,
            cid_cross,
            &atoms_cross,
            2048,
            AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
            Some(&tax),
        )
        .is_none()
    );
    assert!(
        compute_pv3dasm2_oligomer_interface_mask_with_filter(
            &reader,
            cid_cross,
            &atoms_cross,
            AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
            Some(&tax),
        )
        .is_none()
    );
    for (cid, atoms) in [(cid_same, &atoms_same), (cid_strain, &atoms_strain)] {
        assert!(
            resolve_pv3dasm2_oligomer_context_with_filter(
                &reader,
                cid,
                atoms,
                2048,
                AssemblyPartnerFilter::ExcludeCrossSpeciesPartners,
                Some(&tax),
            )
            .is_some()
        );
    }
}

#[test]
fn pinned_view_ranking_and_with_coverage_and_identity_exact_parity() {
    use super::{
        MonomerAssemblyPreference, TemplateRankKey, TemplateRankingPolicy,
        chain_has_cross_species_assembly1_partner,
        chain_has_cross_species_assembly1_partner_in_view,
    };
    use pvault_core::types::P3dChainId;

    let tmp = tempfile::tempdir().expect("tempdir");
    let tax = build_ki11a_test_pvtax(tmp.path());
    let (_seq, reader) = build_ki11a_asm2_test_vault(&tmp.path().join("l6_pinned_parity.p3d"));
    let p3d_view = reader.index_view();
    let policy = TemplateRankingPolicy::new(
        &reader,
        Some(&tax),
        MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
    );

    for acc in ["9Q0C_A", "1HMR_A", "1STR_A"] {
        let sid = reader.metadata().lookup_accession(acc).expect("acc");
        let cid = P3dChainId::new(sid.get()).expect("cid");
        assert_eq!(
            chain_has_cross_species_assembly1_partner(&reader, cid, Some(&tax)),
            chain_has_cross_species_assembly1_partner_in_view(
                &p3d_view,
                reader.metadata(),
                cid,
                Some(&tax)
            ),
            "pinned-view cross-species check must match reader wrapper for {acc}"
        );
        let base = TemplateRankKey::from_p3d_chain_in_view(cid, &p3d_view, 88, 72, 72, 65)
            .with_ranking_policy_in_view(cid, &p3d_view, policy);
        let legacy = TemplateRankKey::from_p3d_chain_in_view(cid, &p3d_view, 88, 72, 72, 65)
            .with_ranking_policy(cid, policy);
        assert_eq!(base, legacy);

        for &(pct_id, aa, cov, cov_t) in &[
            (0u8, 0u16, 0u8, 0u8),
            (40, 20, 20, 69),
            (40, 50, 24, 69),
            (70, 80, 79, 70),
            (85, 80, 80, 80),
            (95, 100, 100, 100),
            (255, 255, 255, 255),
        ] {
            let derived = base.with_coverage_and_identity(pct_id, aa, cov, cov_t);
            let fresh =
                TemplateRankKey::from_p3d_chain_in_view(cid, &p3d_view, pct_id, aa, cov, cov_t)
                    .with_ranking_policy_in_view(cid, &p3d_view, policy);
            assert_eq!(
                derived, fresh,
                "with_coverage_and_identity must match fresh key for ({pct_id}, {aa}, {cov}, {cov_t})"
            );
        }
    }

    // Verify JoinEntryRankCtx::select_best_index matches full sort_by_key across all permutations.
    let entries: Vec<crate::service::P3dJoinEntry> = ["9Q0C_A", "1HMR_A", "1STR_A"]
        .into_iter()
        .enumerate()
        .map(|(i, acc)| {
            let sid = reader.metadata().lookup_accession(acc).expect("acc");
            let cid = P3dChainId::new(sid.get()).expect("cid");
            let len = p3d_view.chain_entry(cid).expect("entry").span_len;
            crate::service::P3dJoinEntry {
                pvault_seq_id: 0,
                chain_id: cid,
                seq_start_0based: 0,
                chain_start_0based: 0,
                chain_atom_len: len.saturating_sub(u16::try_from(i * 2).unwrap_or(0)),
                flags: if i == 1 {
                    crate::p3d_join::P3dJoinFlags::NEAR_EXACT_MUTANT
                } else {
                    crate::p3d_join::P3dJoinFlags::EXACT_1D_EQUIV
                },
            }
        })
        .collect();
    let rank_ctx = super::resolve::JoinEntryRankCtx {
        p3d_view: &p3d_view,
        explicit_dom_s0: 0,
        target_len: Some(60),
        ref_target: None,
        contact_pairs: &[],
    };
    for perm in [
        [0usize, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let permuted: Vec<_> = perm.into_iter().map(|i| entries[i]).collect();
        let best_idx = rank_ctx.select_best_index(&permuted);
        let mut sorted = permuted.clone();
        sorted.sort_by_key(|&e| rank_ctx.full_rank_key(e));
        assert_eq!(
            permuted[best_idx].chain_id, sorted[0].chain_id,
            "select_best_index must match sort_by_key winner for perm {perm:?}"
        );
    }
}

#[derive(Copy, Clone)]
struct Wave4cAsmChainSpec<'a> {
    acc: &'a str,
    sec: &'a str,
    seq: &'a [Residue],
    tax: u32,
    res: Option<f32>,
    asm_meta: pvault_core::types::RawChainAssemblyMeta,
    eid: Option<u32>,
}

fn push_wave4c_asm_chain(pw: &mut StructureVaultWriter, s: Wave4cAsmChainSpec<'_>) {
    let mut input =
        make_synthetic_p3d_chain(s.acc, s.sec, s.seq, StructureSource::WwPdb, s.res, 20);
    input.tax_id = TaxId::new(s.tax);
    let mut prep =
        StructureVaultWriter::prepare_chain_input_with_license(input, None).expect("prep");
    prep.common.assembly_meta = s.asm_meta;
    if let Some(id) = s.eid {
        prep.common.assembly_entry_id = id;
    }
    pw.add_prepared_chain(prep).expect("add");
}

fn build_wave4c_b1_assembly_p3d(
    dir: &std::path::Path,
) -> (StructureVaultReader, Vec<Residue>, Vec<Residue>) {
    use crate::service::colabfold::template_resolver::MIN_SP_MATURE_PROBE_LEN;
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
    };

    let p3d_path = dir.join("wave4c_b1_assembly.p3d");
    let parse_aa =
        |b: &[u8]| -> Vec<Residue> { b.iter().filter_map(|&c| Residue::from_ascii(c)).collect() };
    let seq147 = parse_aa(b"MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH");
    let mature_hewl = parse_aa(b"KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL");
    let short_mature: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .cycle()
        .take(MIN_SP_MATURE_PROBE_LEN.saturating_sub(1))
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();

    let id_rot = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
    let eid_dxt = pw
        .register_assembly_entry(&[
            mk_test_asm1_op(0, id_rot, [0.0; 3], "A"),
            mk_test_asm1_op(1, id_rot, [5.5, 0.0, 0.0], "B"),
        ])
        .expect("eid_dxt");
    let eid_uiw = pw
        .register_assembly_entry(&[mk_test_asm1_op(2, id_rot, [0.0; 3], "A")])
        .expect("eid_uiw");

    let mk_meta = |hom: u16, tot: u16, flags: u8| RawChainAssemblyMeta {
        assembly1_homomer_copies: hom,
        assembly1_total_chains: tot,
        flags,
        reserved: [0; 3],
    };
    let in_asm1 = mk_meta(
        1,
        2,
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
    );
    let not_in_asm1 = mk_meta(0, 4, CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META);
    let no_meta = mk_meta(0, 0, 0);
    let add = |pw: &mut StructureVaultWriter,
               (acc, sec, seq, tax, res): (&str, &str, &[Residue], u32, Option<f32>),
               asm_meta,
               eid| {
        push_wave4c_asm_chain(
            pw,
            Wave4cAsmChainSpec {
                acc,
                sec,
                seq,
                tax,
                res,
                asm_meta,
                eid,
            },
        );
    };
    add(
        &mut pw,
        ("1DXT_A", "P69905", &seq147[..141], 9606, Some(1.70)),
        in_asm1,
        Some(eid_dxt),
    );
    add(
        &mut pw,
        ("1DXT_B", "P68871", &seq147, 9606, Some(1.70)),
        in_asm1,
        Some(eid_dxt),
    );
    add(
        &mut pw,
        ("1UIW_A", "P69905", &seq147[..141], 9606, Some(1.50)),
        in_asm1,
        Some(eid_uiw),
    );
    add(
        &mut pw,
        ("1UIW_F", "P68871", &seq147[2..], 9606, Some(1.50)),
        not_in_asm1,
        Some(eid_uiw),
    );
    add(
        &mut pw,
        ("2VB1_A", "P00698", &mature_hewl, 9031, Some(0.65)),
        no_meta,
        None,
    );
    add(
        &mut pw,
        ("9SHT_A", "P99999", &short_mature, 9606, Some(1.20)),
        no_meta,
        None,
    );
    pw.finish(&p3d_path).expect("finish p3d");
    (
        StructureVaultReader::open_path(&p3d_path).expect("open p3d"),
        mature_hewl,
        short_mature,
    )
}

#[test]
fn wave4c_b1_non_assembly1_asu_copy_demoted() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (reader, _, _) = build_wave4c_b1_assembly_p3d(dir.path());
    let view = reader.index_view();
    let cid_of = |acc: &str| {
        P3dChainId::new(reader.metadata().lookup_accession(acc).expect(acc).get()).expect("cid")
    };
    let (cid_dxt_b, cid_uiw_f, cid_2vb1) = (cid_of("1DXT_B"), cid_of("1UIW_F"), cid_of("2VB1_A"));

    let policy = super::TemplateRankingPolicy::new(
        &reader,
        None,
        super::MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
    );
    let k_dxt =
        super::TemplateRankKey::from_p3d_chain_in_view(cid_dxt_b, &view, 100, 147, 100, 100)
            .with_ranking_policy_in_view(cid_dxt_b, &view, policy);
    let k_uiw_f =
        super::TemplateRankKey::from_p3d_chain_in_view(cid_uiw_f, &view, 100, 145, 98, 100)
            .with_ranking_policy_in_view(cid_uiw_f, &view, policy);
    let k_2vb1_no_meta =
        super::TemplateRankKey::from_p3d_chain_in_view(cid_2vb1, &view, 100, 129, 100, 100)
            .with_ranking_policy_in_view(cid_2vb1, &view, policy);

    assert_eq!(
        k_dxt.authority.partner_species_class,
        super::AssemblyPartnerSpeciesClass::SameSpeciesHeteromer
    );
    assert_eq!(
        k_uiw_f.authority.partner_species_class,
        super::AssemblyPartnerSpeciesClass::NonAssembly1AsuCopy,
        "has_assembly1_meta() && !in_assembly1() must classify as NonAssembly1AsuCopy"
    );
    assert_eq!(
        k_2vb1_no_meta.authority.partner_species_class,
        super::AssemblyPartnerSpeciesClass::SameSpeciesOrMonomer,
        "!has_assembly1_meta() must stay SameSpeciesOrMonomer"
    );
    assert!(
        k_dxt < k_uiw_f,
        "Assembly-1 full-coverage 1DXT_B (100% cov, 1.70 A) must strictly outrank non-Assembly-1 truncated 1UIW_F (98% cov, 1.50 A)"
    );
}

#[test]
fn wave4c_b1_initiator_met_seq_hash_probed() {
    use crate::service::colabfold::template_resolver::{
        MIN_SP_MATURE_PROBE_LEN, SeqHashProbePolicy, for_each_seq_hash_p3d_candidate,
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let (reader, mature_hewl, short_mature) = build_wave4c_b1_assembly_p3d(dir.path());
    let cid_of = |acc: &str| {
        P3dChainId::new(reader.metadata().lookup_accession(acc).expect(acc).get()).expect("cid")
    };
    let (cid_2vb1, cid_short) = (cid_of("2VB1_A"), cid_of("9SHT_A"));

    let mut m_hewl = Vec::with_capacity(mature_hewl.len() + 1);
    m_hewl.push(Residue::M);
    m_hewl.extend_from_slice(&mature_hewl);
    let mut found_raw_only = Vec::new();
    for_each_seq_hash_p3d_candidate(&reader, &m_hewl, SeqHashProbePolicy::RawOnly, |cid| {
        found_raw_only.push(cid);
    });
    assert!(!found_raw_only.contains(&cid_2vb1));

    let mut found_mature = Vec::new();
    for_each_seq_hash_p3d_candidate(
        &reader,
        &m_hewl,
        SeqHashProbePolicy::raw_and_sp_mature(None),
        |cid| found_mature.push(cid),
    );
    assert!(found_mature.contains(&cid_2vb1));

    let mut m_short = Vec::with_capacity(short_mature.len() + 1);
    m_short.push(Residue::M);
    m_short.extend_from_slice(&short_mature);
    assert!(m_short.len() <= MIN_SP_MATURE_PROBE_LEN);
    let mut found_short = Vec::new();
    for_each_seq_hash_p3d_candidate(
        &reader,
        &m_short,
        SeqHashProbePolicy::raw_and_sp_mature(None),
        |cid| found_short.push(cid),
    );
    assert!(!found_short.contains(&cid_short));
}

#[test]
fn wave14a_disulfide_resolution_tier_ranks_atomic_over_twilight_and_guards_exogenous() {
    use super::{
        AssemblyPartnerSpeciesClass, DISULFIDE_TWILIGHT_RESOLUTION_MAX_HUNDREDTHS,
        DisulfideResolutionTier, TemplateRankKey,
    };

    let mk_hit = |cid: u32,
                  src: &str,
                  res: Option<f32>,
                  plddt: Option<u8>,
                  b_fac: Option<f32>,
                  pct_id: u8,
                  cov_q: u8,
                  cov_t: u8|
     -> TemplateRankKey {
        rank_test_hit(TestHitSpec {
            cid,
            src,
            pct_id,
            cov: cov_q,
            res,
            b_fac,
            plddt,
            tm: 0.95,
        })
        .with_coverage_and_identity(pct_id, u16::from(cov_q), cov_q, cov_t)
    };

    // 1. Compile-time / runtime synchronization with pvault-3d cryo-EM disulfide twilight threshold.
    assert!(
        (f32::from(DISULFIDE_TWILIGHT_RESOLUTION_MAX_HUNDREDTHS) / 100.0
            - pvault_3d::CRYOEM_DISULFIDE_TWILIGHT_MIN_RES_A)
            .abs()
            < 1e-6,
        "DISULFIDE_TWILIGHT_RESOLUTION_MAX_HUNDREDTHS must match CRYOEM_DISULFIDE_TWILIGHT_MIN_RES_A (2.20 A)"
    );
    assert_eq!(
        DisulfideResolutionTier::from_modality_resolution(true, 220),
        DisulfideResolutionTier::AtomicUnambiguous
    );
    assert_eq!(
        DisulfideResolutionTier::from_modality_resolution(true, 221),
        DisulfideResolutionTier::TwilightOrLower
    );
    assert_eq!(
        DisulfideResolutionTier::from_modality_resolution(true, 0),
        DisulfideResolutionTier::TwilightOrLower,
        "NMR / unannotated resolution (0) must map to TwilightOrLower"
    );
    assert_eq!(
        DisulfideResolutionTier::from_modality_resolution(false, 150),
        DisulfideResolutionTier::TwilightOrLower,
        "Predicted AFDB/ESMFold templates must always map to TwilightOrLower"
    );

    // 2. TFRC: 1.85 A X-ray `6OKD_B` (97% ID, 81% cov, SameSpeciesHeteromer) strictly outranks
    //    2.40 A cryo-EM twilight `11QC_A` (100% ID ExactWt, 84% cov, SameSpeciesOrMonomer).
    let mut k_6okd_b = mk_hit(101, "wwPDB", Some(1.85), None, Some(25.0), 97, 81, 100);
    k_6okd_b.authority.partner_species_class = AssemblyPartnerSpeciesClass::SameSpeciesHeteromer;
    let k_11qc_a = mk_hit(102, "wwPDB", Some(2.40), None, Some(30.0), 100, 84, 100);
    assert!(
        k_6okd_b < k_11qc_a,
        "1.85 A atomic X-ray 6OKD_B must strictly beat 2.40 A twilight 11QC_A"
    );
    assert!(
        !k_6okd_b
            .pre_species_authority_tier()
            .matches_above_exact_wt(k_11qc_a.pre_species_authority_tier()),
        "matches_above_exact_wt must distinguish AtomicUnambiguous (1.85 A) from TwilightOrLower (2.40 A)"
    );

    // 3. P0-3a preserved: 3FI5_A (2.35 A, cov_t=100%) still strictly beats 4WTV_A (1.90 A, cov_t=42%).
    let k_3fi5 = mk_hit(201, "wwPDB", Some(2.35), None, Some(28.0), 100, 95, 100);
    let k_4wtv = mk_hit(202, "wwPDB", Some(1.90), None, Some(22.0), 100, 95, 42);
    assert!(
        k_3fi5 < k_4wtv,
        "P0-3a: StandaloneMatch 3FI5_A (2.35 A, cov_t=100%) must still beat PartialOrFusionHost 4WTV_A (1.90 A, cov_t=42%)"
    );

    // 4. P1-4 preserved: 2.40 A 95%/95% full-length crystal still strictly beats 1.90 A 55%/100% partial fragment.
    let k_full_240 = mk_hit(301, "wwPDB", Some(2.40), None, Some(28.0), 100, 95, 95);
    let k_partial_190 = mk_hit(302, "wwPDB", Some(1.90), None, Some(20.0), 100, 55, 100);
    assert!(
        k_full_240 < k_partial_190,
        "P1-4: 2.40 A 95%/95% full-length crystal must still beat 1.90 A 55% partial fragment"
    );

    // 5. ADRB2 preserved: 9Q3L_A (2.50 A) still beats 9U9V_R (2.85 A) and AFDB pLDDT 90.
    let k_9q3l = mk_hit(401, "wwPDB", Some(2.50), None, Some(35.0), 98, 82, 90);
    let k_9u9v = mk_hit(402, "wwPDB", Some(2.85), None, Some(40.0), 98, 82, 90);
    let k_afdb = mk_hit(403, "AFDB-SwissProt", None, Some(90), None, 100, 100, 100);
    assert!(k_9q3l < k_9u9v);
    assert!(k_9q3l < k_afdb);

    // 6. SOD2 preserved: 8VJ5_A (1.76 A, 100% WT) still beats 1PL4_A (1.47 A, 99% NonExact).
    let k_8vj5 = mk_hit(501, "wwPDB", Some(1.76), None, Some(20.0), 100, 90, 100);
    let k_1pl4 = mk_hit(502, "wwPDB", Some(1.47), None, Some(18.0), 99, 90, 100);
    assert!(
        k_8vj5 < k_1pl4,
        "Within AtomicUnambiguous (<= 2.20 A), ExactWt 8VJ5_A (1.76 A) must still beat NonExact 1PL4_A (1.47 A)"
    );
}

#[test]
fn wave14a_disulfide_resolution_tier_demotes_non_asm1_under_monomer_policy() {
    use super::{
        AssemblyPartnerSpeciesClass, DisulfideResolutionTier, MonomerAssemblyPreference,
        TemplateRankKey, TemplateRankingPolicy,
    };

    // INV-3D-MONOMER-EXOGENOUS-GUARD-1 preserved via `with_ranking_policy_in_view`:
    // `NonAssembly1AsuCopy` (1UIW_F, 1.50 A) is demoted to `TwilightOrLower` under
    // `PreferSameSpeciesOrMonomer`, so a native 2.40 A monomer strictly outranks it.
    let dir = tempfile::tempdir().expect("tempdir");
    let (reader, _, _) = build_wave4c_b1_assembly_p3d(dir.path());
    let view = reader.index_view();
    let cid_uiw_f = P3dChainId::new(
        reader
            .metadata()
            .lookup_accession("1UIW_F")
            .expect("1UIW_F")
            .get(),
    )
    .expect("cid");
    let policy = TemplateRankingPolicy::new(
        &reader,
        None,
        MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
    );
    let k_uiw_f_policy =
        TemplateRankKey::from_p3d_chain_in_view(cid_uiw_f, &view, 100, 145, 98, 100)
            .with_ranking_policy_in_view(cid_uiw_f, &view, policy);
    assert_eq!(
        k_uiw_f_policy.authority.partner_species_class,
        AssemblyPartnerSpeciesClass::NonAssembly1AsuCopy
    );
    assert_eq!(
        k_uiw_f_policy
            .pre_species_authority_tier()
            .disulfide_resolution_tier,
        DisulfideResolutionTier::TwilightOrLower,
        "NonAssembly1AsuCopy (1.50 A) must be demoted to TwilightOrLower under PreferSameSpeciesOrMonomer"
    );
    let k_native_240 = rank_test_hit(TestHitSpec {
        cid: 999,
        src: "wwPDB",
        pct_id: 100,
        cov: 98,
        res: Some(2.40),
        b_fac: Some(30.0),
        plddt: None,
        tm: 0.95,
    })
    .with_coverage_and_identity(100, 98, 98, 100);
    assert!(
        k_native_240 < k_uiw_f_policy,
        "Native 2.40 A monomer must strictly outrank 1.50 A NonAssembly1AsuCopy under PreferSameSpeciesOrMonomer"
    );
}

fn shift_ideal_helix_atoms(seq: &[Residue], dx: f32) -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
    let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); seq.len()];
    let mut atoms = pvault_3d::nerf::synthesize_ideal_backbone(seq, &angles);
    if dx != 0.0 {
        for atom in &mut atoms {
            for p in [
                &mut atom.n,
                &mut atom.ca,
                &mut atom.c,
                &mut atom.o,
                &mut atom.cb,
            ] {
                p[0] += dx;
            }
        }
    }
    atoms
}

#[test]
fn build_same_frame_oligomer_context_experimental_budget_gaps_and_distant_chain() {
    use super::{
        SameFramePartnerChain, SameFrameSelfChain, build_same_frame_oligomer_context,
        hash_oligomer_context_128,
    };
    use pvault_3d::PerResidue3dQuality;

    let seq_a: Vec<Residue> = "MDAQELAKRVKDLLEKAEQLGVKVEVDGEKVKVTFDPKTA"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let seq_b: Vec<Residue> = "GSVLKKLDEAAKTVAEELKKAGVEVKVDGKTVTFNPKTAE"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let atoms_a = shift_ideal_helix_atoms(&seq_a, 0.0);
    let atoms_b_close = shift_ideal_helix_atoms(&seq_b, 5.5);
    let atoms_c_far = shift_ideal_helix_atoms(&seq_b, 155.5);

    let self_desc = SameFrameSelfChain {
        atoms: &atoms_a,
        quality: PerResidue3dQuality::Unannotated,
    };
    // 1. Distant non-contacting chain yields 0 interface marks and 0 partner residues.
    let far_partner = SameFramePartnerChain {
        atoms: &atoms_c_far,
        residues: &seq_b,
        gap_runs: &[],
        quality: PerResidue3dQuality::Unannotated,
        chain_label: "C",
    };
    let far_ctx =
        build_same_frame_oligomer_context(&self_desc, &[far_partner], atoms_a.len() + 256)
            .expect("evaluated distant partner");
    assert_eq!(far_ctx.partners_evaluated, 1);
    assert!(far_ctx.interface_mask.is_none());
    assert!(far_ctx.interface_contacts.is_none());
    assert!(far_ctx.partner_context.is_none());

    // 2. Contacting experimental partner populates 8 A interface mask/contacts + 15 A crop.
    let exp_q = vec![40u8; seq_b.len()];
    let close_partner = SameFramePartnerChain {
        atoms: &atoms_b_close,
        residues: &seq_b,
        gap_runs: &[],
        quality: PerResidue3dQuality::ExperimentalHalfBFactor(&exp_q),
        chain_label: "B",
    };
    let ctx = build_same_frame_oligomer_context(
        &self_desc,
        &[close_partner, far_partner],
        atoms_a.len() + 256,
    )
    .expect("contacting complex");
    let mask = ctx.interface_mask.as_deref().expect("interface mask");
    assert!(mask.iter().any(|&m| m));
    let contacts = ctx.interface_contacts.as_deref().expect("contacts");
    assert!(
        contacts
            .iter()
            .flatten()
            .any(|(tag, dist)| tag.as_str() == "B" && *dist <= 80),
        "expected chain B <= 8.0 A interface contact"
    );
    let partner = ctx.partner_context.as_ref().expect("partner context");
    assert!(!partner.is_empty() && partner.len() <= 256);
    assert!(partner.chain_ids.iter().all(|&cid| cid == 1));
    assert_ne!(hash_oligomer_context_128(&ctx), (0, 0));
    assert_ne!(
        hash_oligomer_context_128(&ctx),
        hash_oligomer_context_128(&far_ctx)
    );

    // 3. Tight and exhausted max_total_residues budgets.
    let tight = build_same_frame_oligomer_context(&self_desc, &[close_partner], atoms_a.len() + 4)
        .expect("tight budget");
    assert!(tight.interface_mask.is_some());
    assert_eq!(
        tight.partner_context.as_ref().expect("tight partner").len(),
        4
    );

    let zero_budget =
        build_same_frame_oligomer_context(&self_desc, &[close_partner], atoms_a.len())
            .expect("zero budget");
    assert!(zero_budget.interface_mask.is_some());
    assert!(zero_budget.partner_context.is_none());
}

#[test]
fn build_same_frame_oligomer_context_predicted_plddt_guard_and_fail_safe_sentinels() {
    use super::{SameFramePartnerChain, SameFrameSelfChain, build_same_frame_oligomer_context};
    use pvault_3d::PerResidue3dQuality;
    use pvault_3d::nerf::synthesize_ideal_backbone;
    use pvault_core::types::UNANNOTATED_PLDDT_SENTINEL;

    let seq: Vec<Residue> = "MDAQELAKRVKDLLEKAEQLGVKVEVDGEKVKVTFDPKTA"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); seq.len()];
    let atoms_a = synthesize_ideal_backbone(&seq, &angles);
    let mut atoms_b = synthesize_ideal_backbone(&seq, &angles);
    for atom in &mut atoms_b {
        for p in [
            &mut atom.n,
            &mut atom.ca,
            &mut atom.c,
            &mut atom.o,
            &mut atom.cb,
        ] {
            p[0] += 5.5;
        }
    }

    let high_q = vec![88u8; seq.len()];
    let low_q = vec![35u8; seq.len()];
    let sentinel_q = vec![UNANNOTATED_PLDDT_SENTINEL; seq.len()];

    let self_pred = SameFrameSelfChain {
        atoms: &atoms_a,
        quality: PerResidue3dQuality::PredictedPlddt(&high_q),
    };

    // 1. All-disordered partner (pLDDT = 35 < 50) contributes 0 contacts and 0 partner residues.
    let low_partner = SameFramePartnerChain {
        atoms: &atoms_b,
        residues: &seq,
        gap_runs: &[],
        quality: PerResidue3dQuality::PredictedPlddt(&low_q),
        chain_label: "B",
    };
    let low_ctx = build_same_frame_oligomer_context(&self_pred, &[low_partner], seq.len() + 256);
    assert!(
        low_ctx.is_none(),
        "all-disordered pLDDT < 50 partner must produce None (0 contacts, 0 partner residues)"
    );

    // 2. Interior disordered dip on partner emits exact PolymerGapRun while retaining ordered flanks.
    let mut mixed_q = vec![88u8; seq.len()];
    for q in &mut mixed_q[10..15] {
        *q = 30;
    }
    let mixed_partner = SameFramePartnerChain {
        atoms: &atoms_b,
        residues: &seq,
        gap_runs: &[],
        quality: PerResidue3dQuality::PredictedPlddt(&mixed_q),
        chain_label: "B",
    };
    let mixed_ctx =
        build_same_frame_oligomer_context(&self_pred, &[mixed_partner], seq.len() + 256)
            .expect("mixed pLDDT partner");
    let mixed_p = mixed_ctx.partner_context.as_ref().expect("mixed partner");
    assert!(
        !mixed_p
            .partner_orig_res_idx
            .iter()
            .any(|&idx| (10..15).contains(&idx)),
        "pLDDT < 50 residues 10..15 must be excluded from partner_context"
    );
    assert!(
        !mixed_p.partner_gap_runs.is_empty(),
        "excluded interior low-pLDDT partner span must emit PolymerGapRun"
    );

    // 3. UNANNOTATED_PLDDT_SENTINEL (255) and Unannotated fail safe to retained contacts.
    let sentinel_partner = SameFramePartnerChain {
        atoms: &atoms_b,
        residues: &seq,
        gap_runs: &[],
        quality: PerResidue3dQuality::PredictedPlddt(&sentinel_q),
        chain_label: "B",
    };
    let sentinel_ctx =
        build_same_frame_oligomer_context(&self_pred, &[sentinel_partner], seq.len() + 256)
            .expect("sentinel partner fails safe");
    assert!(sentinel_ctx.interface_mask.is_some());
    assert!(sentinel_ctx.partner_context.is_some());
}

fn mk_rm196_test_chain(
    acc: &str,
    sec: Option<&str>,
    res: &[Residue],
    atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
    asm_meta_and_eid: Option<(pvault_core::types::RawChainAssemblyMeta, u32)>,
) -> pvault_storage::p3d::writer::PreparedP3dChain {
    use pvault_3d::nerf::AnchoredTorsionFrame;
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, StructureSource, TaxId};
    use pvault_storage::p3d::P3dChainInput;
    use pvault_storage::p3d::writer::StructureVaultWriter;

    let state0 = AnchoredTorsionFrame::from_cartesian(res, atoms, None).expect("state0");
    let states_3di = pvault_3d::extract_3di_sequence_with_gaps(atoms, &[]);
    let mut prep = StructureVaultWriter::prepare_chain_input_with_license(
        P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: sec.map(str::to_owned),
            description: acc.to_owned(),
            tax_id: TaxId::new(9606),
            residues: res.to_vec(),
            span: CanonicalSpan0::from_raw(0, u16::try_from(res.len()).expect("len"))
                .expect("span"),
            resolution: ExperimentalResolution::from_hundredths(180),
            source: if acc == "P90009" {
                StructureSource::AfdbSwissProt
            } else {
                StructureSource::WwPdb
            },
            col0_quality_q: 36,
            col1_worst_quality_q: 44,
            states_3di,
            state0_frame: state0,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        None,
    )
    .expect("prep");
    if let Some((meta, eid)) = asm_meta_and_eid {
        prep.common.assembly_meta = meta;
        prep.common.assembly_entry_id = eid;
    }
    prep
}

fn build_rm196_multicopy_test_service(
    tmp: &std::path::Path,
) -> VaultService<pvault_storage::backend::LocalMmapStorage> {
    use pvault_3d::nerf::synthesize_ideal_backbone;
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
        TopologyMode,
    };
    use pvault_storage::{
        backend::LocalMmapStorage,
        p3d::{
            backend::LocalP3dMmapStorage, reader::StructureVaultReader,
            writer::StructureVaultWriter,
        },
        reader::VaultReader,
        writer::VaultWriter,
    };
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let deg = core::f32::consts::PI / 180.0;
    let seq_a: Vec<Residue> = "MKTAYIAKQRQISFVKSHFS"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let seq_b: Vec<Residue> = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let angles_a = vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); seq_a.len()];
    let angles_b = vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); seq_b.len()];
    let atoms_a = synthesize_ideal_backbone(&seq_a, &angles_a);
    let mut atoms_b = synthesize_ideal_backbone(&seq_b, &angles_b);
    for a in &mut atoms_b {
        for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            pt[0] += 4.2;
        }
    }
    let mut atoms_c_asu = synthesize_ideal_backbone(&seq_a, &angles_a);
    for a in &mut atoms_c_asu {
        for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            pt[1] += 4.4;
        }
    }

    let id_rot = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let asm_ops = [
        mk_test_asm1_op(0, id_rot, [0.0, 0.0, 0.0], "A"),
        mk_test_asm1_op(0, id_rot, [0.0, -4.3, 0.0], "A#2"),
        mk_test_asm1_op(1, id_rot, [0.0, 0.0, 0.0], "B"),
        mk_test_asm1_op(1, id_rot, [-8.4, 0.0, 0.0], "B#2"),
    ];
    let mut pw = StructureVaultWriter::new();
    let eid = pw.register_assembly_entry(&asm_ops).expect("eid");
    let asm_meta = RawChainAssemblyMeta {
        assembly1_total_chains: 4,
        assembly1_homomer_copies: 2,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    for (acc, up, seq, atoms, asm) in [
        (
            "9TST_A",
            Some("P90001"),
            &seq_a,
            &atoms_a,
            Some((asm_meta, eid)),
        ),
        (
            "9TST_B",
            Some("P90002"),
            &seq_b,
            &atoms_b,
            Some((asm_meta, eid)),
        ),
        ("9TST_C", None, &seq_a, &atoms_c_asu, None),
        ("8OTH_A", None, &seq_a, &atoms_a, None),
        ("P90009", Some("P90009"), &seq_a, &atoms_a, None),
    ] {
        pw.add_prepared_chain(mk_rm196_test_chain(acc, up, seq, atoms, asm))
            .expect("add chain");
    }

    let p3d_path = tmp.join("rm196.p3d");
    pw.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open"))
            .expect("reader"),
    );

    let sto =
        "# STOCKHOLM 1.0\n#=GF ID TestFam\n#=GF AC PF99001.1\nP90001 MKTAYIAKQRQISFVKSHFS\n//\n";
    let v_path = tmp.join("rm196.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("sto");
    vw.finish(&v_path).expect("finish pvault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&v_path).expect("vopen")).expect("vreader"),
    );
    VaultService::new(reader).with_structure_vault(p3d)
}

#[test]
fn rm196_interchain_bioassembly1_multicopy_asu_fallback_and_cross_chain_pairs() {
    use crate::service::{PartnerGeometrySpec, ResidueContactQuery};
    use pvault_storage::p3d::GeometryCoordError;

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_rm196_multicopy_test_service(tmp.path());

    // 1. Multi-copy heteromeric + homomeric BioAssembly 1 scan with partner="*"
    let wild_spec = PartnerGeometrySpec::parse(Some("*"), Some(5.0))
        .expect("spec")
        .expect("some");
    let rep_wild = svc
        .measure_3d_by_accession_with_options("9TST_A", Vec::new(), None, Some(wild_spec))
        .expect("wildcard scan");
    assert_eq!(rep_wild.partner_accession.as_deref(), Some("*"));
    assert_eq!(rep_wild.interface_cutoff_a, Some(5.0));
    let mut seen_labels: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    let mut seen_keys: std::collections::BTreeSet<(&str, u16, u16)> =
        std::collections::BTreeSet::new();
    for c in &rep_wild.interchain_contacts {
        seen_labels.insert(&c.partner_chain);
        assert!(
            seen_keys.insert((
                &c.partner_chain,
                c.r_self_1based.get(),
                c.r_partner_1based.get()
            )),
            "duplicate contact key for {c:?}"
        );
    }
    assert!(seen_labels.contains("B"), "missing B: {seen_labels:?}");
    assert!(
        seen_labels.contains("B#sym1"),
        "missing disambiguated 2nd heteromer copy B#sym1: {seen_labels:?}"
    );
    assert!(
        seen_labels.contains("A#sym1"),
        "missing homomer mate A#sym1: {seen_labels:?}"
    );

    // 2. Specific partner "C" (outside BioAssembly 1, same PDB 9TST) uses ASU identity fallback!
    let asu_spec = PartnerGeometrySpec::parse(Some("C"), Some(5.5))
        .expect("spec")
        .expect("some");
    let rep_asu = svc
        .measure_3d_by_accession_with_options("9TST_A", Vec::new(), None, Some(asu_spec))
        .expect("ASU fallback");
    assert_eq!(rep_asu.partner_accession.as_deref(), Some("9TST_C"));
    assert!(!rep_asu.interchain_contacts.is_empty());

    // 3. Cross-PDB partner fails closed with IncompatiblePartnerFrame!
    let cross_pdb = PartnerGeometrySpec::parse(Some("8OTH_A"), None)
        .expect("spec")
        .expect("some");
    let err_cross = svc
        .measure_3d_by_accession_with_options("9TST_A", Vec::new(), None, Some(cross_pdb))
        .expect_err("cross-PDB must fail closed");
    assert!(matches!(
        err_cross.downcast_ref::<GeometryCoordError>(),
        Some(GeometryCoordError::IncompatiblePartnerFrame { .. })
    ));

    // 4. Missing partner fails closed with PartnerChainNotFound!
    let missing_spec = PartnerGeometrySpec::parse(Some("ZZZ"), None)
        .expect("spec")
        .expect("some");
    let err_missing = svc
        .measure_3d_by_accession_with_options("9TST_A", Vec::new(), None, Some(missing_spec))
        .expect_err("missing partner must fail closed");
    assert!(matches!(
        err_missing.downcast_ref::<GeometryCoordError>(),
        Some(GeometryCoordError::PartnerChainNotFound { .. })
    ));

    // 5. Cross-chain r1-only coverage isolation: SeqId(0) (20-aa P90001) paired with 30-aa B,
    //    requesting cross-chain pair (5, 28) where r2=28 > self.seq_len=20!
    let b_spec = PartnerGeometrySpec::parse(Some("B"), Some(5.0))
        .expect("spec")
        .expect("some");
    let pair_cross = vec![ResidueContactQuery::from_1based(5, 28).expect("pair")];
    let q_cross =
        Geometry3dQuery::new(SeqId::new(0).expect("sid0"), pair_cross).with_partner(b_spec);
    let rep_cross = svc
        .measure_3d_geometry(&q_cross)
        .expect("r1-only coverage cross-chain pair");
    assert_eq!(rep_cross.pair_distances.len(), 1);
    assert_eq!(rep_cross.pair_distances[0].r1.get(), 5);
    assert_eq!(rep_cross.pair_distances[0].r2.get(), 28);
    assert_eq!(
        rep_cross.pair_distances[0].partner_chain.as_deref(),
        Some("B")
    );
    assert!(rep_cross.pair_distances[0].min_heavy_atom_dist_a.is_some());
}

#[test]
fn rm196_afdb_monomer_with_pdb_partner_fails_closed_incompatible_frame() {
    use crate::service::PartnerGeometrySpec;
    use pvault_storage::p3d::GeometryCoordError;

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_rm196_multicopy_test_service(tmp.path());
    for afdb_sel in ["AF-P90009-F1-model_v4", "P90009"] {
        let pdb_partner = PartnerGeometrySpec::parse(Some("9TST_B"), None)
            .expect("spec")
            .expect("some");
        let err_afdb_pdb = svc
            .measure_3d_by_accession_with_options(afdb_sel, Vec::new(), None, Some(pdb_partner))
            .expect_err("AFDB monomer + PDB partner must fail closed");
        assert!(
            matches!(
                err_afdb_pdb.downcast_ref::<GeometryCoordError>(),
                Some(GeometryCoordError::IncompatiblePartnerFrame { .. })
            ),
            "expected IncompatiblePartnerFrame for {afdb_sel}, got: {err_afdb_pdb:#}"
        );
    }
}

#[test]
fn rm196_live_structures_p3d_interchain_accuracy_gaps_and_latency() {
    use crate::service::PartnerGeometrySpec;
    use pvault_storage::p3d::backend::LocalP3dMmapStorage;
    use pvault_storage::p3d::reader::StructureVaultReader;

    let env_path = std::env::var_os("PVAULT_TEST_STRUCTURES_P3D").map(std::path::PathBuf::from);
    let candidates: Vec<std::path::PathBuf> = env_path
        .into_iter()
        .chain([
            std::path::PathBuf::from("/build/data/structures.p3d"),
            std::path::PathBuf::from("data/structures.p3d"),
            std::path::PathBuf::from("../data/structures.p3d"),
            std::path::PathBuf::from("../../data/structures.p3d"),
            std::path::PathBuf::from("../../../data/structures.p3d"),
        ])
        .collect();
    let Some(p3d_path) = candidates.iter().find(|p| p.is_file()) else {
        return;
    };
    let p3d = StructureVaultReader::open(
        LocalP3dMmapStorage::open(p3d_path).expect("open live structures.p3d"),
    )
    .expect("live structures.p3d reader");

    if p3d.metadata().lookup_accession("1JFF_A").is_some()
        && p3d.metadata().lookup_accession("1JFF_B").is_some()
    {
        let spec = PartnerGeometrySpec::parse(Some("B"), Some(4.5))
            .expect("spec")
            .expect("some");
        let t0 = std::time::Instant::now();
        let rep =
            super::measure_p3d_chain_geometry_with_options(&p3d, "1JFF_A", &[], None, Some(&spec))
                .expect("1JFF_A <-> B");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(!rep.interchain_contacts.is_empty());
        assert!(
            rep.interchain_contacts
                .iter()
                .all(|c| c.min_heavy_atom_dist_a <= 4.5 && c.partner_chain == "B")
        );
        let spec_a = PartnerGeometrySpec::parse(Some("A"), Some(4.5))
            .expect("spec")
            .expect("some");
        let rep_rev = super::measure_p3d_chain_geometry_with_options(
            &p3d,
            "1JFF_B",
            &[],
            None,
            Some(&spec_a),
        )
        .expect("1JFF_B <-> A");
        assert_eq!(
            rep.interchain_contacts.len(),
            rep_rev.interchain_contacts.len(),
            "1JFF A<->B and B<->A contact counts must match reciprocally"
        );
        eprintln!(
            "[RM-196 live] 1JFF_A<->B: {} contacts in {:.2} ms (closest: {}{}:{} <-> {}:{}{}:{} {:.3} A)",
            rep.interchain_contacts.len(),
            elapsed_ms,
            rep.interchain_contacts[0].self_res,
            rep.interchain_contacts[0].r_self_1based,
            rep.interchain_contacts[0].self_atom,
            rep.interchain_contacts[0].partner_chain,
            rep.interchain_contacts[0].partner_res,
            rep.interchain_contacts[0].r_partner_1based,
            rep.interchain_contacts[0].partner_atom,
            rep.interchain_contacts[0].min_heavy_atom_dist_a,
        );
    }

    if p3d.metadata().lookup_accession("5GAF_Z").is_some()
        && p3d.metadata().lookup_accession("5GAF_i").is_some()
    {
        let spec = PartnerGeometrySpec::parse(Some("i"), Some(4.5))
            .expect("spec")
            .expect("some");
        let rep =
            super::measure_p3d_chain_geometry_with_options(&p3d, "5GAF_Z", &[], None, Some(&spec))
                .expect("5GAF_Z <-> i");
        assert_eq!(rep.partner_accession.as_deref(), Some("5GAF_i"));
    }

    for gap_acc in ["7NVN_T", "7X0S_R"] {
        if p3d.metadata().lookup_accession(gap_acc).is_some() {
            let rep =
                super::measure_p3d_chain_geometry_with_options(&p3d, gap_acc, &[], None, None)
                    .expect("gap-chain geometry");
            assert_eq!(rep.unresolved_spans.len(), rep.polymer_gap_runs.len());
            for (span, raw) in rep.unresolved_spans.iter().zip(rep.polymer_gap_runs.iter()) {
                assert_eq!(span.missing_len, raw.missing_residues);
                assert_eq!(
                    u32::from(span.end_1based.get()) - u32::from(span.start_1based.get()) + 1,
                    u32::from(span.missing_len)
                );
            }
        }
    }
}

fn build_rm196_tagged_p3djoin_test_service(
    tmp: &std::path::Path,
) -> VaultService<pvault_storage::backend::LocalMmapStorage> {
    use pvault_3d::nerf::synthesize_ideal_backbone;
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, RawChainAssemblyMeta,
        TopologyMode,
    };
    use pvault_storage::{
        backend::LocalMmapStorage,
        p3d::{
            backend::LocalP3dMmapStorage, reader::StructureVaultReader,
            writer::StructureVaultWriter,
        },
        reader::VaultReader,
        writer::VaultWriter,
    };
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let deg = core::f32::consts::PI / 180.0;
    let canon_str = "MKTAYIAKQRQISFVKSHFSRQLE";
    let tagged_str = format!("GSPE{canon_str}");
    let tagged_seq: Vec<Residue> = tagged_str.bytes().filter_map(Residue::from_ascii).collect();
    let angles = vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); tagged_seq.len()];
    let atoms_a = synthesize_ideal_backbone(&tagged_seq, &angles);
    let mut atoms_b = synthesize_ideal_backbone(&tagged_seq, &angles);
    for a in &mut atoms_b {
        for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            pt[0] += 4.1;
        }
    }

    let id_rot = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let asm_ops = [
        mk_test_asm1_op(0, id_rot, [0.0, 0.0, 0.0], "A"),
        mk_test_asm1_op(1, id_rot, [0.0, 0.0, 0.0], "B"),
    ];
    let mut pw = StructureVaultWriter::new();
    let eid = pw.register_assembly_entry(&asm_ops).expect("eid");
    let asm_meta = RawChainAssemblyMeta {
        assembly1_total_chains: 2,
        assembly1_homomer_copies: 2,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    pw.add_prepared_chain(mk_rm196_test_chain(
        "9TAG_A",
        Some("P91111"),
        &tagged_seq,
        &atoms_a,
        Some((asm_meta, eid)),
    ))
    .expect("add A");
    pw.add_prepared_chain(mk_rm196_test_chain(
        "9TAG_B",
        Some("P91111"),
        &tagged_seq,
        &atoms_b,
        Some((asm_meta, eid)),
    ))
    .expect("add B");
    let p3d_path = tmp.join("tagged.p3d");
    pw.finish(&p3d_path).expect("finish p3d");

    let sto =
        format!("# STOCKHOLM 1.0\n#=GF ID TagFam\n#=GF AC PF99111.1\nP91111 {canon_str}\n//\n");
    let v_path = tmp.join("tagged.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("sto");
    vw.finish(&v_path).expect("finish pvault");

    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&v_path).expect("vo")).expect("vr"));
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("po")).expect("pr"),
    );
    VaultService::new(reader).with_structure_vault(p3d)
}

#[test]
fn rm196_symmetric_p3djoin_tag_stripping_preserves_homomer_and_heteromer_reciprocity() {
    use crate::service::PartnerGeometrySpec;

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_rm196_tagged_p3djoin_test_service(tmp.path());

    let spec_b = PartnerGeometrySpec::parse(Some("B"), Some(5.0))
        .expect("sb")
        .expect("some");
    let rep_ab = svc
        .measure_3d_by_accession_with_options("9TAG_A", Vec::new(), None, Some(spec_b))
        .expect("A->B");
    let spec_a = PartnerGeometrySpec::parse(Some("A"), Some(5.0))
        .expect("sa")
        .expect("some");
    let rep_ba = svc
        .measure_3d_by_accession_with_options("9TAG_B", Vec::new(), None, Some(spec_a))
        .expect("B->A");
    assert_eq!(rep_ab.seq_len, 24);
    assert_eq!(rep_ab.modeled_len, 24);
    assert_eq!(rep_ba.seq_len, 24);
    assert_eq!(rep_ba.modeled_len, 24);
    assert!(!rep_ab.interchain_contacts.is_empty());
    let pairs_ab: std::collections::BTreeSet<(u16, u16, u32)> = rep_ab
        .interchain_contacts
        .iter()
        .map(|c| {
            assert!(c.r_self_1based.get() <= 24 && c.r_partner_1based.get() <= 24);
            (
                c.r_self_1based.get(),
                c.r_partner_1based.get(),
                c.min_heavy_atom_dist_a.to_bits(),
            )
        })
        .collect();
    let pairs_ba_swapped: std::collections::BTreeSet<(u16, u16, u32)> = rep_ba
        .interchain_contacts
        .iter()
        .map(|c| {
            (
                c.r_partner_1based.get(),
                c.r_self_1based.get(),
                c.min_heavy_atom_dist_a.to_bits(),
            )
        })
        .collect();
    assert_eq!(
        pairs_ab, pairs_ba_swapped,
        "Symmetric .p3djoin canonicalization must guarantee exact A<->B contact reciprocity"
    );
}
