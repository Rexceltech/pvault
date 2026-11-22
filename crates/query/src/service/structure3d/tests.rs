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
        tm_score: spec.tm,
        superposed_rmsd_angstroms: None,
        lddt: None,
        fold_similarity_class: "same_fold".to_owned(),
    };
    super::TemplateRankKey::from_structural_hit(&hit, None, spec.cov)
}

#[test]
fn template_rank_key_coarse_tiers_and_nmr_priority() {
    use super::{StructuralAccuracyTier, TemplateCoverageTier, TemplateIdentityTier};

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
    for (cov, tier) in [
        (100, TemplateCoverageTier::FoldedCoreComplete),
        (70, TemplateCoverageTier::FoldedCoreComplete),
        (69, TemplateCoverageTier::SubstantialDomain),
        (50, TemplateCoverageTier::SubstantialDomain),
        (49, TemplateCoverageTier::PartialFragment),
    ] {
        assert_eq!(TemplateCoverageTier::from_pct(cov), tier);
    }

    let k_x18 = rank_test_hit(TestHitSpec {
        cid: 1,
        src: "pdb100",
        pct_id: 99,
        cov: 90,
        res: Some(1.80),
        b_fac: Some(20.0),
        plddt: None,
        tm: 0.90,
    });
    let k_x24 = rank_test_hit(TestHitSpec {
        cid: 2,
        src: "pdb100",
        pct_id: 100,
        cov: 95,
        res: Some(2.40),
        b_fac: Some(18.0),
        plddt: None,
        tm: 0.95,
    });
    let k_x30 = rank_test_hit(TestHitSpec {
        cid: 3,
        src: "pdb100",
        pct_id: 100,
        cov: 95,
        res: Some(3.00),
        b_fac: Some(40.0),
        plddt: None,
        tm: 0.92,
    });
    let k_nmr = rank_test_hit(TestHitSpec {
        cid: 4,
        src: "pdb100",
        pct_id: 99,
        cov: 78,
        res: None,
        b_fac: None,
        plddt: None,
        tm: 0.85,
    });
    let k_afdb = rank_test_hit(TestHitSpec {
        cid: 5,
        src: "afdb_swissprot",
        pct_id: 100,
        cov: 100,
        res: None,
        b_fac: None,
        plddt: Some(95),
        tm: 0.99,
    });

    assert_eq!(
        k_x18.accuracy_tier,
        StructuralAccuracyTier::HighResExperimental
    );
    assert_eq!(
        k_x24.accuracy_tier,
        StructuralAccuracyTier::HighResExperimental
    );
    assert_eq!(
        k_x30.accuracy_tier,
        StructuralAccuracyTier::OtherExperimental
    );
    assert_eq!(
        k_nmr.accuracy_tier,
        StructuralAccuracyTier::OtherExperimental
    );
    assert_eq!(k_afdb.accuracy_tier, StructuralAccuracyTier::Predicted);
    assert!(k_x18 < k_x24 && k_x24 < k_x30 && k_x30 < k_nmr && k_nmr < k_afdb);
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
        assert_eq!(k.accuracy_tier, StructuralAccuracyTier::OtherExperimental);
        assert_eq!(k.resolution_hundredths_key, u16::MAX);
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
fn resolve_sequence_ensemble_3d_prefers_high_res_mutant_and_nmr_proinsulin_over_afdb() {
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

    let ens0 = svc
        .resolve_sequence_ensemble_3d(SeqId::new(0).unwrap(), &seqs[0])
        .unwrap();
    assert_eq!(ens0.primary_accession.as_deref(), Some("1XRY_A"));

    let ens1 = svc
        .resolve_sequence_ensemble_3d(SeqId::new(1).unwrap(), &seqs[1])
        .unwrap();
    assert_eq!(ens1.primary_accession.as_deref(), Some("2KQP_A"));

    let ens2 = svc
        .resolve_sequence_ensemble_3d(SeqId::new(2).unwrap(), &seqs[2])
        .unwrap();
    assert_eq!(ens2.primary_accession.as_deref(), Some("AF-P90003-F1"));
}

#[test]
fn template_rank_key_prefers_physiological_organic_holo_and_breaks_same_res_metal_ties() {
    use pvault_core::types::{CofactorCode, P3dChainId};
    use pvault_storage::p3d::{
        EnsembleResolutionSource, ResolvedSequenceEnsemble3D, StoredEnsemble3D,
    };

    let make_ctx = |cid: u32, res_a: f32, cofactors: &[&[u8]]| {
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
        };
        crate::service::discovery::PrecomputedCluster3d {
            rep_residues: Vec::new(),
            resolved_3d: resolved,
            atoms0: Vec::new(),
        }
    };

    let apo_18 = make_ctx(1, 1.8, &[]);
    let akg_20 = make_ctx(2, 2.0, &[b"AKG".as_slice()]);
    let adp_mg_21 = make_ctx(3, 2.1, &[b"ADP".as_slice(), b"MG".as_slice()]);
    let bare_mg_20 = make_ctx(4, 2.0, &[b"MG".as_slice()]);
    let bare_mg_18 = make_ctx(5, 1.8, &[b"MG".as_slice()]);
    let inhibitor_20 = make_ctx(6, 2.0, &[b"OAS".as_slice()]);

    let k_apo_18 = super::TemplateRankKey::from_precomputed_3d(&apo_18, 100, 95);
    let k_akg_20 = super::TemplateRankKey::from_precomputed_3d(&akg_20, 100, 95);
    let k_adp_mg_21 = super::TemplateRankKey::from_precomputed_3d(&adp_mg_21, 100, 95);
    let k_bare_mg_20 = super::TemplateRankKey::from_precomputed_3d(&bare_mg_20, 100, 95);
    let k_bare_mg_18 = super::TemplateRankKey::from_precomputed_3d(&bare_mg_18, 100, 95);
    let k_inhib_20 = super::TemplateRankKey::from_precomputed_3d(&inhibitor_20, 100, 95);

    assert!(
        k_akg_20 < k_apo_18,
        "High-res physiological AKG cosubstrate holo (2.0 A) must beat apo (1.8 A)"
    );
    assert!(
        k_adp_mg_21 < k_apo_18,
        "High-res nucleotide-chelated ADP+MG holo (2.1 A) must beat apo (1.8 A)"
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
