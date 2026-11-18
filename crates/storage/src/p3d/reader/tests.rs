use super::*;
use crate::p3d::ChainLookupQuery;
use crate::p3d::format::P3dChainInput;
use crate::p3d::writer::StructureVaultWriter;
use pvault_3d::nerf::synthesize_ideal_backbone;
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::types::TaxId;
use pvault_core::types::{CanonicalSpan0, ExperimentalResolution};

#[test]
fn test_structure_vault_reader_lazy_source_breakdown() {
    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("lazy_sources.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());

    let residues: Vec<Residue> = b"ACDEF"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
    let atoms = synthesize_ideal_backbone(&residues, &angles);
    let states_3di = extract_3di_sequence(&atoms);
    let state0_frame =
        AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
    let span = CanonicalSpan0::from_raw(0, 5).expect("non-zero");

    writer
        .add_chain(P3dChainInput {
            accession: "1ABC_A".to_owned(),
            secondary_accession: Some("TEST_HUMAN".to_owned()),
            description: "Experimental structure".to_owned(),
            tax_id: TaxId::new(9606),
            span,
            resolution: ExperimentalResolution::from_angstroms(1.8),
            source: StructureSource::WwPdb,
            col0_quality_q: 36,
            col1_worst_quality_q: 44,
            residues,
            states_3di,
            state0_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add_chain");
    writer.finish(&p3d_path).expect("finish");

    let reader = StructureVaultReader::open_path(&p3d_path).expect("open_path");
    assert!(
        reader.source_breakdown.get().is_none(),
        "source_breakdown must remain uninitialized immediately after open"
    );
    assert!(reader.has_experimental_structures());
    assert!(
        reader.source_breakdown.get().is_some(),
        "source_breakdown must be initialized after querying has_experimental_structures"
    );
    let breakdown = reader.source_breakdown();
    assert_eq!(breakdown.len(), 1);
    assert_eq!(breakdown[0].source_id, StructureSource::WwPdb.as_str());
    assert_eq!(breakdown[0].chain_count, 1);
}

fn build_mixed_modality_123_reader() -> (tempfile::TempDir, StructureVaultReader) {
    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("mixed_modality_123.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());

    let residues: Vec<Residue> = b"ACDEFG"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
    let atoms = synthesize_ideal_backbone(&residues, &angles);
    let states_3di = extract_3di_sequence(&atoms);
    let state0_frame =
        AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");

    for idx in 0..123u16 {
        let (acc, src, col0_q, col1_q, res) = match idx {
            0..=119 => (
                format!("SHARED_{idx:03}"),
                StructureSource::AfdbSwissProt,
                92,
                85,
                None,
            ),
            120 => (
                "SHARED_NMR_1".to_owned(),
                StructureSource::WwPdb,
                0,
                0,
                None,
            ),
            121 => (
                "SHARED_HIGHB_1".to_owned(),
                StructureSource::WwPdb,
                90,
                110,
                ExperimentalResolution::from_angstroms(2.6),
            ),
            _ => (
                "SHARED_EXP_1".to_owned(),
                StructureSource::WwPdb,
                36,
                44,
                ExperimentalResolution::from_angstroms(1.8),
            ),
        };
        writer
            .add_chain(P3dChainInput {
                accession: acc,
                secondary_accession: None,
                description: "Shared family test construct".to_owned(),
                tax_id: TaxId::new(9606),
                span: CanonicalSpan0::from_raw(idx, 6).expect("span"),
                resolution: res,
                source: src,
                col0_quality_q: col0_q,
                col1_worst_quality_q: col1_q,
                residues: residues.clone(),
                states_3di: states_3di.clone(),
                state0_frame: state0_frame.clone(),
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })
            .expect("add_chain");
    }
    writer.finish(&p3d_path).expect("finish");
    let reader = StructureVaultReader::open_path(&p3d_path).expect("open_path");
    (dir, reader)
}

#[test]
fn test_search_chains_filtered_scans_past_100_predicted_and_prefix_gate() {
    let (_dir, reader) = build_mixed_modality_123_reader();
    // Empty-query scan must look past the 120 leading predicted chains to find chain_id == 122
    let hits_empty = reader.search_chains_filtered("", None, Some(25.0), 10);
    assert_eq!(hits_empty.len(), 1);
    assert_eq!(hits_empty[0].accession, "SHARED_EXP_1");
    assert_eq!(hits_empty[0].chain_id, 122);
    assert_eq!(hits_empty[0].mean_b_factor, Some(18.0));
    assert_eq!(hits_empty[0].mean_plddt, None);

    // Prefix scan must also look past >100 leading "SHARED_" predicted chains when gated
    let hits_prefix = reader.search_chains_filtered("SHARED_", None, Some(25.0), 10);
    assert_eq!(hits_prefix.len(), 1);
    assert_eq!(hits_prefix[0].accession, "SHARED_EXP_1");
    assert_eq!(hits_prefix[0].chain_id, 122);
}

#[test]
fn test_search_chains_filtered_with_mask_scans_past_100_and_reports_exact_count() {
    let (_dir, reader) = build_mixed_modality_123_reader();
    let mut bm = roaring::RoaringBitmap::new();
    bm.insert(108);
    bm.insert(121);
    bm.insert(122);
    let (matched_all, hits_capped) =
        reader.search_chains_filtered_with_mask(&P3dChainMetadataSearchSpec {
            query: "",
            min_plddt: None,
            max_b_factor: None,
            candidate_chains: Some(&bm),
            limit: 2,
        });
    assert_eq!(matched_all, 3);
    assert_eq!(hits_capped.len(), 2);
    assert_eq!(hits_capped[0].chain_id, 108);
    assert_eq!(hits_capped[1].chain_id, 121);

    let (matched_exp, hits_exp) =
        reader.search_chains_filtered_with_mask(&P3dChainMetadataSearchSpec {
            query: "",
            min_plddt: None,
            max_b_factor: Some(25.0),
            candidate_chains: Some(&bm),
            limit: 10,
        });
    assert_eq!(matched_exp, 1);
    assert_eq!(hits_exp.len(), 1);
    assert_eq!(hits_exp[0].chain_id, 122);
}

fn make_ideal_test_chain(
    accession: &str,
    secondary: Option<&str>,
    span_start: u16,
    residues: Vec<Residue>,
    res_angstroms: f32,
) -> P3dChainInput {
    let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
    let atoms = synthesize_ideal_backbone(&residues, &angles);
    let states_3di = extract_3di_sequence(&atoms);
    let state0_frame =
        AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
    let len_u16 = u16::try_from(residues.len()).expect("len u16");
    P3dChainInput {
        accession: accession.to_owned(),
        secondary_accession: secondary.map(str::to_owned),
        description: format!("Synthetic construct {accession}"),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(span_start, len_u16).expect("span"),
        resolution: ExperimentalResolution::from_angstroms(res_angstroms),
        source: StructureSource::WwPdb,
        col0_quality_q: 30,
        col1_worst_quality_q: 40,
        residues,
        states_3di,
        state0_frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

#[test]
fn test_partial_chain_span_start_domain_slicing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("partial_span_domains.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());

    let res_201: Vec<Residue> = (0..201usize)
        .map(|idx| Residue::ALL[(idx * 7 + 3) % 20])
        .collect();
    let res_100 = res_201[..100].to_vec();
    writer
        .add_chain(make_ideal_test_chain(
            "P12345",
            Some("TEST_HUMAN"),
            99,
            res_201.clone(),
            1.5,
        ))
        .expect("add chain 0");
    writer
        .add_chain(make_ideal_test_chain(
            "Q99999",
            None,
            99,
            res_100.clone(),
            1.8,
        ))
        .expect("add chain 1");
    writer.finish(&p3d_path).expect("finish");

    let reader = StructureVaultReader::open_path(&p3d_path).expect("open_path");
    assert_eq!(
        reader.resolve_matching_chain_ids_for_accession("P12345/120-219", 100),
        vec![P3dChainId::new(0).expect("cid")]
    );
    assert_eq!(
        reader.resolve_matching_chain_ids_for_accession("TEST_HUMAN/201-300", 100),
        vec![P3dChainId::new(0).expect("cid")]
    );
    assert!(
        reader
            .resolve_matching_chain_ids_for_accession("P12345/50-149", 100)
            .is_empty()
    );
    assert!(
        reader
            .resolve_matching_chain_ids_for_accession("P12345/250-349", 100)
            .is_empty()
    );

    let dom_120_219 = &res_201[20..120];
    let resolved_dom = reader
        .resolve_and_load_matching_chain(ChainLookupQuery {
            seq_hash: pvault_core::types::SeqHash64::compute(dom_120_219),
            accession: Some("P12345/120-219"),
            target_residues: dom_120_219,
        })
        .expect("lookup")
        .expect("matched domain");
    assert_eq!(resolved_dom.span.start().get(), 119);
    assert_eq!(resolved_dom.span.len_u16(), 100);
    assert_eq!(resolved_dom.residues, dom_120_219);

    let rejected_eq_len = reader
        .resolve_and_load_matching_chain(ChainLookupQuery {
            seq_hash: pvault_core::types::SeqHash64::compute(&res_100),
            accession: Some("Q99999/50-149"),
            target_residues: &res_100,
        })
        .expect("lookup");
    assert!(rejected_eq_len.is_none());

    let exact_eq_len = reader
        .resolve_and_load_matching_chain(ChainLookupQuery {
            seq_hash: pvault_core::types::SeqHash64::compute(&res_100),
            accession: Some("Q99999/100-199"),
            target_residues: &res_100,
        })
        .expect("lookup")
        .expect("in-bounds equal-length domain");
    assert_eq!(exact_eq_len.span.start().get(), 99);
    assert_eq!(exact_eq_len.span.len_u16(), 100);

    let sel_ok = reader
        .resolve_and_load_chain_by_selector("P12345/120-219")
        .expect("selector 120-219");
    assert_eq!(sel_ok.span.start().get(), 119);
    assert_eq!(sel_ok.residues, dom_120_219);
    assert!(
        reader
            .resolve_and_load_chain_by_selector("P12345/50-149")
            .is_err()
    );
    assert!(
        reader
            .resolve_and_load_chain_by_selector("P12345/250-349")
            .is_err()
    );
}

#[test]
fn test_tandem_repeat_explicit_domain_confinement() {
    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("tandem_repeat.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());

    let mut wt_repeat = Vec::with_capacity(76);
    wt_repeat.push(Residue::M);
    for idx in 1..76usize {
        wt_repeat.push(Residue::ALL[(idx * 5 + 1) % 20]);
    }
    let mut tandem_152 = wt_repeat.clone();
    tandem_152[0] = Residue::W;
    tandem_152.extend_from_slice(&wt_repeat);
    writer
        .add_chain(make_ideal_test_chain(
            "P0CG48",
            Some("UBC_HUMAN"),
            0,
            tandem_152,
            1.4,
        ))
        .expect("add chain");
    writer.finish(&p3d_path).expect("finish");

    let reader = StructureVaultReader::open_path(&p3d_path).expect("open_path");
    let repeat_resolved = reader
        .resolve_and_load_matching_chain(ChainLookupQuery {
            seq_hash: pvault_core::types::SeqHash64::compute(&wt_repeat),
            accession: Some("UBC_HUMAN/1-76"),
            target_residues: &wt_repeat,
        })
        .expect("repeat lookup")
        .expect("repeat 1 resolved");
    assert_eq!(repeat_resolved.span.start().get(), 0);
    assert_eq!(repeat_resolved.residues[0], Residue::W);
}

#[test]
fn test_resolve_and_load_matching_chain_strips_expression_tags_and_rejects_collisions() {
    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("tag_and_collision.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());

    let tag_gspef: Vec<Residue> = b"GSPEF"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let cah2_wt: Vec<Residue> = (0..60usize)
        .map(|i| Residue::ALL[(i * 7 + 2) % 20])
        .collect();
    let mut chain_6s9z = tag_gspef.clone();
    chain_6s9z.extend_from_slice(&cah2_wt);
    writer
        .add_chain(make_ideal_test_chain(
            "6S9Z_A",
            Some("P00918"),
            0,
            chain_6s9z,
            1.3,
        ))
        .expect("add 6S9Z_A");

    let egfr_wt: Vec<Residue> = (0..120usize)
        .map(|i| Residue::ALL[(i * 11 + (i / 17) * 3 + 3) % 20])
        .collect();
    let mut chain_1m17 = b"GSHMA"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect::<Vec<_>>();
    chain_1m17.extend_from_slice(&egfr_wt[40..90]);
    writer
        .add_chain(make_ideal_test_chain(
            "1M17_A",
            Some("P00533"),
            35,
            chain_1m17,
            1.6,
        ))
        .expect("add 1M17_A");

    let rpb1_unrelated: Vec<Residue> = (0..90usize)
        .map(|i| Residue::ALL[(i * 3 + 9) % 20])
        .collect();
    writer
        .add_chain(make_ideal_test_chain(
            "7OBR_A",
            Some("O15514"),
            0,
            rpb1_unrelated,
            2.8,
        ))
        .expect("add 7OBR_A");
    writer.finish(&p3d_path).expect("finish");

    let reader = StructureVaultReader::open_path(&p3d_path).expect("open_path");

    // 1. `6S9Z_A` (`GSPEF` + `CAH2[1..=60]`) -> strips 5-aa tag and keeps canonical `origin_0based == 0`!
    let cah2_res = reader
        .resolve_and_load_matching_chain(ChainLookupQuery {
            seq_hash: pvault_core::types::SeqHash64::compute(&cah2_wt),
            accession: Some("sp|P00918|CAH2_HUMAN"),
            target_residues: &cah2_wt,
        })
        .expect("lookup P00918")
        .expect("6S9Z_A certified");
    assert_eq!(cah2_res.span.start().get(), 0);
    assert_eq!(cah2_res.span.len_u16(), 60);
    assert_eq!(cah2_res.residues, cah2_wt);

    // 2. `1M17_A` (`GSHMA` + `EGFR[41..=90]`) -> strips 5-aa tag and rebases `origin_0based == 40`!
    let egfr_res = reader
        .resolve_and_load_matching_chain(ChainLookupQuery {
            seq_hash: pvault_core::types::SeqHash64::compute(&egfr_wt),
            accession: Some("sp|P00533|EGFR_HUMAN"),
            target_residues: &egfr_wt,
        })
        .expect("lookup P00533")
        .expect("1M17_A certified");
    assert_eq!(egfr_res.span.start().get(), 40);
    assert_eq!(egfr_res.span.len_u16(), 50);
    assert_eq!(egfr_res.residues, &egfr_wt[40..90]);

    // 3. `RPAB4_HUMAN` (`O15514`) colliding on multi-subunit cryo-EM `7OBR_A` (`full_len > target_len` or `< target_len`) -> rejected (`None`)!
    let rpab4_wt: Vec<Residue> = (0..45usize)
        .map(|i| Residue::ALL[(i * 13 + 1) % 20])
        .collect();
    let collided = reader
        .resolve_and_load_matching_chain(ChainLookupQuery {
            seq_hash: pvault_core::types::SeqHash64::compute(&rpab4_wt),
            accession: Some("sp|O15514|RPAB4_HUMAN"),
            target_residues: &rpab4_wt,
        })
        .expect("lookup O15514");
    assert!(collided.is_none());
}
