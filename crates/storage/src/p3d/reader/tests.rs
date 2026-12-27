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

#[test]
fn test_p3d_v7_plain_release_dates_and_rejects_stale_v6_v5_v4_v3() {
    use crate::p3d::format::{CrossTableJoinKey, P3D_HEADER_OFFSET, P3D_VERSION};
    use pvault_core::types::StructureReleaseDate;

    let dir = tempfile::tempdir().expect("tempdir");
    // Vault with no assembly, chimeric segment, or disulfide metadata omits PV3DASM2, PV3DREF1, and PV3DSSB1 (0 B overhead)
    let plain_path = dir.path().join("plain_v7.p3d");
    let seq_a: Vec<Residue> = (0..25usize).map(|i| Residue::ALL[i % 20]).collect();
    let seq_b: Vec<Residue> = (0..25usize).map(|i| Residue::ALL[(i + 3) % 20]).collect();
    let rel_date = StructureReleaseDate::parse_iso_ymd("1996-03-08").expect("1996-03-08");
    let mut plain_writer = StructureVaultWriter::new();
    plain_writer
        .add_chain_with_release_date(
            make_ideal_test_chain("1PLN_A", None, 0, seq_a, 1.8),
            Some(rel_date),
        )
        .expect("add dated plain");
    plain_writer
        .add_chain(make_ideal_test_chain("1PLN_B", None, 0, seq_b, 2.2))
        .expect("add undated plain");
    plain_writer.finish(&plain_path).expect("finish plain");
    let plain_reader = StructureVaultReader::open_path(&plain_path).expect("open plain");
    assert_eq!(plain_reader.index_view().header().version, P3D_VERSION);
    assert_eq!(P3D_VERSION, 7);
    assert!(!plain_reader.index_view().soa_3d().has_assembly_sub_arena());
    assert!(!plain_reader.index_view().soa_3d().has_ref_seq_sub_arena());
    assert!(!plain_reader.has_disulfide_sub_arena());
    let summary = plain_reader.index_view().soa_3d().summarize_release_dates();
    assert_eq!(summary.populated_chains, 1);
    assert_eq!(summary.total_chains, 2);
    assert_eq!(summary.min_date, Some(rel_date));
    assert_eq!(summary.max_date, Some(rel_date));

    let hits_a = plain_reader.resolve_join(CrossTableJoinKey::ByAccession("1PLN_A"));
    assert_eq!(hits_a.len(), 1);
    let mut loaded_a = plain_reader.load_chain(hits_a[0]).expect("load 1PLN_A");
    assert_eq!(loaded_a.release_date, Some(rel_date));
    assert!(loaded_a.slice_to_range(2..20));
    assert_eq!(
        loaded_a.release_date,
        Some(rel_date),
        "slice_to_range must preserve release_date"
    );

    let hits_b = plain_reader.resolve_join(CrossTableJoinKey::ByAccession("1PLN_B"));
    assert_eq!(hits_b.len(), 1);
    let loaded_b = plain_reader.load_chain(hits_b[0]).expect("load 1PLN_B");
    assert_eq!(loaded_b.release_date, None);
    let cid0 = P3dChainId::new(0).expect("cid0");
    assert!(plain_reader.chain_assembly_meta(cid0).is_none());
    assert!(plain_reader.assembly_ops_for_chain(cid0).is_empty());
    assert!(plain_reader.chain_ref_segments(cid0).is_empty());
    assert!(plain_reader.chain_intra_disulfide_pairs(cid0).is_empty());
    assert!(
        plain_reader
            .chain_interchain_disulfide_positions(cid0)
            .is_empty()
    );

    // Reject stale v6, v5, v4, and v3 headers cleanly with an actionable v7 / PV3DSOA4 / --raw-p3d re-ingest hint
    let plain_bytes = std::fs::read(&plain_path).expect("read plain bytes");
    for stale_ver in [3u8, 4u8, 5u8, 6u8] {
        let mut stale_bytes = plain_bytes.clone();
        stale_bytes[P3D_HEADER_OFFSET + 8] = stale_ver;
        let stale_path = dir.path().join(format!("stale_v{stale_ver}.p3d"));
        std::fs::write(&stale_path, &stale_bytes).expect("write stale p3d");
        for err in [
            StructureVaultReader::open_path(&stale_path)
                .err()
                .expect("stale p3d version must fail closed on open_path"),
            StructureVaultReader::open_path_for_merge(&stale_path)
                .err()
                .expect("stale p3d version must fail closed on open_path_for_merge"),
        ] {
            let msg = format!("{err:#}");
            assert!(
                msg.contains("P3D_VERSION = 7")
                    && msg.contains("PV3DSOA4")
                    && msg.contains("ingest-3d")
                    && msg.contains("--raw-p3d"),
                "stale v{stale_ver} error must include actionable v7/PV3DSOA4/--raw-p3d re-ingest hint, got: {msg}"
            );
        }
    }
}

#[test]
fn test_p3d_v4_assembly_sub_arena_roundtrip_and_sort_remap() {
    use pvault_core::types::{
        ASM_OP_BIOMT_ASSEMBLY1, ASM_OP_CONFORMER_RMSD_OK, CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META,
        CHAIN_ASM_FLAG_IN_ASSEMBLY1, P3D_NO_ASSEMBLY_ENTRY, RawAssemblyOp, RawChainAssemblyMeta,
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let seq_a: Vec<Residue> = (0..25usize).map(|i| Residue::ALL[i % 20]).collect();
    let seq_b: Vec<Residue> = (0..25usize).map(|i| Residue::ALL[(i + 7) % 20]).collect();
    let seq_m: Vec<Residue> = (0..25usize).map(|i| Residue::ALL[(i + 13) % 20]).collect();

    // Two-chain heterodimer sharing 1 PV3DASM2 entry + 1 monomer (P3D_NO_ASSEMBLY_ENTRY) + 1 unreferenced entry compacted away
    let asm_path = dir.path().join("hetero_v4.p3d");
    let meta_hetero = RawChainAssemblyMeta {
        assembly1_homomer_copies: 1,
        assembly1_total_chains: 2,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let meta_mono = RawChainAssemblyMeta {
        assembly1_homomer_copies: 1,
        assembly1_total_chains: 1,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let id_rot = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let z180_rot = [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0];
    let flags = ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK;
    let shared_ops = [
        RawAssemblyOp {
            rot_3x3: id_rot,
            trans: [0.0; 3],
            source_chain_id: 0,
            mate_chain_label: RawAssemblyOp::encode_mate_chain_label("A"),
            flags,
            assembly_id: 1,
            reserved: [0; 6],
        },
        RawAssemblyOp {
            rot_3x3: z180_rot,
            trans: [12.0, 0.0, 0.0],
            source_chain_id: 1,
            mate_chain_label: RawAssemblyOp::encode_mate_chain_label("B#2"),
            flags,
            assembly_id: 1,
            reserved: [0; 6],
        },
    ];

    let mut writer = StructureVaultWriter::new();
    // Register an unreferenced dead entry first to verify compaction drops it cleanly
    let _dead_eid = writer
        .register_assembly_entry(&shared_ops[..1])
        .expect("register dead entry");
    let shared_eid = writer
        .register_assembly_entry(&shared_ops)
        .expect("register shared entry");
    for (acc, seq, meta, eid) in [
        ("1HET_A", seq_a, meta_hetero, shared_eid),
        ("1HET_B", seq_b, meta_hetero, shared_eid),
        ("1MON_A", seq_m, meta_mono, P3D_NO_ASSEMBLY_ENTRY),
    ] {
        let prep = StructureVaultWriter::prepare_chain_input(make_ideal_test_chain(
            acc, None, 0, seq, 1.9,
        ))
        .expect("prep")
        .with_assembly_entry(meta, eid);
        writer.add_prepared_chain(prep).expect("add chain");
    }
    writer.finish(&asm_path).expect("finish hetero_v4");

    let reader = StructureVaultReader::open_path(&asm_path).expect("open hetero_v4");
    assert!(reader.index_view().soa_3d().has_assembly_sub_arena());
    assert_eq!(
        reader.assembly_entry_count(),
        1,
        "unreferenced entry must be compacted and 1HET_A/1HET_B must share 1 entry"
    );
    let cid_a = reader
        .resolve_and_load_chain_by_selector("1HET_A")
        .expect("find 1HET_A")
        .chain_id;
    let cid_b = reader
        .resolve_and_load_chain_by_selector("1HET_B")
        .expect("find 1HET_B")
        .chain_id;
    let cid_m = reader
        .resolve_and_load_chain_by_selector("1MON_A")
        .expect("find 1MON_A")
        .chain_id;
    assert_eq!(reader.chain_assembly_meta(cid_a), Some(meta_hetero));
    assert_eq!(reader.chain_assembly_meta(cid_b), Some(meta_hetero));
    assert_eq!(reader.chain_assembly_meta(cid_m), Some(meta_mono));
    assert_eq!(reader.assembly_entry_id(cid_a), Some(0));
    assert_eq!(reader.assembly_entry_id(cid_b), Some(0));
    assert_eq!(reader.assembly_entry_id(cid_m), None);
    let ops_shared = reader.assembly_ops_for_entry(0);
    assert_eq!(ops_shared.len(), 2);
    assert_eq!(reader.assembly_ops_for_chain(cid_a), ops_shared);
    assert_eq!(reader.assembly_ops_for_chain(cid_b), ops_shared);
    assert!(reader.assembly_ops_for_chain(cid_m).is_empty());
    assert_eq!(ops_shared[0].source_chain_id, cid_a.get());
    assert_eq!(ops_shared[1].source_chain_id, cid_b.get());
}

#[test]
fn test_p3d_v4_assembly_writer_fail_closed_parity() {
    use pvault_core::types::{
        ASM_OP_BIOMT_ASSEMBLY1, CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        MAX_ASSEMBLY1_OPS_PER_ENTRY, P3D_SELF_SOURCE_CHAIN_ID, RawAssemblyOp, RawChainAssemblyMeta,
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let seq_a: Vec<Residue> = (0..25usize).map(|i| Residue::ALL[i % 20]).collect();
    let meta_hetero = RawChainAssemblyMeta {
        assembly1_homomer_copies: 1,
        assembly1_total_chains: 2,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let bad_path = dir.path().join("bad_v4.p3d");
    let refl_op = RawAssemblyOp {
        rot_3x3: [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        trans: [0.0; 3],
        source_chain_id: P3D_SELF_SOURCE_CHAIN_ID,
        mate_chain_label: RawAssemblyOp::encode_mate_chain_label("A#2"),
        flags: ASM_OP_BIOMT_ASSEMBLY1,
        assembly_id: 1,
        reserved: [0; 6],
    };
    let mut bad_refl_w = StructureVaultWriter::new();
    bad_refl_w
        .add_chain_with_assembly(
            make_ideal_test_chain("1BAD_A", None, 0, seq_a.clone(), 2.0),
            meta_hetero,
            vec![refl_op],
        )
        .expect("stage");
    assert!(bad_refl_w.finish(&bad_path).is_err());

    let oob_op = RawAssemblyOp {
        rot_3x3: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        trans: [0.0; 3],
        source_chain_id: 99,
        mate_chain_label: RawAssemblyOp::encode_mate_chain_label("Z"),
        flags: ASM_OP_BIOMT_ASSEMBLY1,
        assembly_id: 1,
        reserved: [0; 6],
    };
    let mut bad_oob_w = StructureVaultWriter::new();
    bad_oob_w
        .add_chain_with_assembly(
            make_ideal_test_chain("1OOB_A", None, 0, seq_a.clone(), 2.0),
            meta_hetero,
            vec![oob_op],
        )
        .expect("stage");
    assert!(bad_oob_w.finish(&bad_path).is_err());

    let valid_self_op = RawAssemblyOp {
        rot_3x3: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        trans: [5.0, 0.0, 0.0],
        source_chain_id: P3D_SELF_SOURCE_CHAIN_ID,
        mate_chain_label: RawAssemblyOp::encode_mate_chain_label("A#2"),
        flags: ASM_OP_BIOMT_ASSEMBLY1,
        assembly_id: 1,
        reserved: [0; 6],
    };
    let mut bad_cap_w = StructureVaultWriter::new();
    assert!(
        bad_cap_w
            .add_chain_with_assembly(
                make_ideal_test_chain("1CAP_A", None, 0, seq_a, 2.0),
                meta_hetero,
                vec![valid_self_op; MAX_ASSEMBLY1_OPS_PER_ENTRY + 1],
            )
            .is_err()
    );
    assert!(!bad_path.exists());
}

#[test]
fn test_afdb_model_selector_isoform_and_v6_matrix() {
    use crate::p3d::format::AfdbModelSelector;

    let s1 = AfdbModelSelector::parse("AF-P08644-2-F1-model_v6").expect("isoform F1 v6");
    assert_eq!(s1.ac, "P08644-2");
    assert_eq!(s1.fragment_num, 1);
    assert_eq!(s1.domain_range_1based, None);

    let s2 =
        AfdbModelSelector::parse("AF-P08644-2-F2-model_v6/10-200").expect("isoform F2 v6 range");
    assert_eq!(s2.ac, "P08644-2");
    assert_eq!(s2.fragment_num, 2);
    assert_eq!(
        s2.domain_range_1based.map(|(a, b)| (a.get(), b.get())),
        Some((10, 200))
    );

    let s3 = AfdbModelSelector::parse("P08644-2-F2").expect("bare isoform F2");
    assert_eq!(s3.ac, "P08644-2");
    assert_eq!(s3.fragment_num, 2);

    let s4 = AfdbModelSelector::parse("P08644-2-F1/5-100").expect("bare isoform F1 range");
    assert_eq!(s4.ac, "P08644-2");
    assert_eq!(s4.fragment_num, 1);
    assert_eq!(
        s4.domain_range_1based.map(|(a, b)| (a.get(), b.get())),
        Some((5, 100))
    );

    let canon = AfdbModelSelector::parse("AF-P08644-F1-model_v6").expect("canonical F1 v6");
    assert_eq!(canon.ac, "P08644");
    assert_eq!(canon.fragment_num, 1);

    // Invalid zero-prefixed isoform must be rejected.
    assert!(AfdbModelSelector::parse("AF-P08644-0-F1-model_v6").is_none());
    assert!(AfdbModelSelector::parse("P08644-02-F1").is_none());
}

#[test]
fn test_p3d_state0_seqres_roundtrip_slice_zeroing_and_corrupt_fail_closed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let seq: Vec<Residue> = (0..40usize).map(|i| Residue::ALL[i % 20]).collect();

    // Valid experimental chain with 25-aa N-lead and 30-aa C-tail (40 + 25 + 30 = 95)
    let mut valid_chain = StructureVaultWriter::prepare_chain_input(make_ideal_test_chain(
        "1SEQ_A",
        None,
        25,
        seq.clone(),
        2.0,
    ))
    .expect("prepare valid")
    .with_seqres_metrics(95, 25);
    valid_chain.common.full_chain_len = 250; // canonical UniProt length differs from construct SEQRES

    // Corrupted/overflowing SEQRES (lead + modeled = 30 + 40 = 70 > seqres_full_len = 50)
    let bad_chain = StructureVaultWriter::prepare_chain_input(make_ideal_test_chain(
        "1BAD_A", None, 0, seq, 2.0,
    ))
    .expect("prepare bad")
    .with_seqres_metrics(50, 30);

    let p3d_path = dir.path().join("seqres_test.p3d");
    let mut writer = StructureVaultWriter::new();
    writer.add_prepared_chain(valid_chain).expect("add valid");
    writer.add_prepared_chain(bad_chain).expect("add bad");
    writer.finish(&p3d_path).expect("finish");

    let reader = StructureVaultReader::open_path(&p3d_path).expect("open");
    let mut loaded = reader
        .resolve_and_load_chain_by_selector("1SEQ_A")
        .expect("load 1SEQ_A");
    assert_eq!(loaded.seqres_full_len, 95);
    assert_eq!(loaded.seqres_n_lead, 25);
    assert_eq!(loaded.seqres_c_tail, 30);
    assert!(
        loaded.full_chain_len >= loaded.seqres_full_len,
        "Unsliced experimental chain full_chain_len ({}) must be >= seqres_full_len ({})",
        loaded.full_chain_len,
        loaded.seqres_full_len
    );

    // Single-ended C-slice (0..35) keeps seqres_n_lead while zeroing seqres_c_tail and seqres_full_len.
    let mut n_kept = loaded.clone();
    assert!(n_kept.slice_to_range(0..35));
    assert_eq!(n_kept.seqres_n_lead, 25);
    assert_eq!(n_kept.seqres_c_tail, 0);
    assert_eq!(n_kept.seqres_full_len, 0);

    // Interior sub-domain slice (5..35) must zero all SEQRES terminal overhangs and seqres_full_len.
    assert!(loaded.slice_to_range(5..35));
    assert_eq!(loaded.seqres_n_lead, 0);
    assert_eq!(loaded.seqres_c_tail, 0);
    assert_eq!(loaded.seqres_full_len, 0);

    // Corrupted/overflowing State-0 SEQRES fields must fail closed to (0, 0, 0).
    let loaded_bad = reader
        .resolve_and_load_chain_by_selector("1BAD_A")
        .expect("load 1BAD_A");
    assert_eq!(loaded_bad.seqres_full_len, 0);
    assert_eq!(loaded_bad.seqres_n_lead, 0);
    assert_eq!(loaded_bad.seqres_c_tail, 0);
}

fn make_test_chimeric_ref_segments() -> Vec<pvault_core::types::RawRefSeqSegment> {
    use pvault_core::types::{REF_SEG_FLAG_PRIMARY_ACC, RawRefSeqSegment};
    vec![
        RawRefSeqSegment {
            ref_accession: RawRefSeqSegment::encode_ref_accession("P07550").expect("P07550"),
            chain_atom_start: 0,
            chain_atom_end: 10,
            ref_start_1based: 29,
            ref_end_1based: 38,
            flags: REF_SEG_FLAG_PRIMARY_ACC,
            reserved: [0; 7],
        },
        RawRefSeqSegment {
            ref_accession: RawRefSeqSegment::encode_ref_accession("P00720").expect("P00720"),
            chain_atom_start: 10,
            chain_atom_end: 20,
            ref_start_1based: 2,
            ref_end_1based: 11,
            flags: 0,
            reserved: [0; 7],
        },
        RawRefSeqSegment {
            ref_accession: RawRefSeqSegment::encode_ref_accession("P07550").expect("P07550"),
            chain_atom_start: 20,
            chain_atom_end: 30,
            ref_start_1based: 263,
            ref_end_1based: 272,
            flags: REF_SEG_FLAG_PRIMARY_ACC,
            reserved: [0; 7],
        },
    ]
}

#[test]
fn test_p3d_v5_ref_segments_roundtrip_slice_clipping_and_origin_rebase() {
    use pvault_core::types::{
        REF_SEG_FLAG_PRIMARY_ACC, RefSegmentTarget, effective_target_atom_len_for_segments,
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let seq: Vec<Residue> = (0..30usize).map(|i| Residue::ALL[i % 20]).collect();
    let chain = StructureVaultWriter::prepare_chain_input(make_ideal_test_chain(
        "2RH1_A",
        Some("P07550"),
        0,
        seq,
        2.4,
    ))
    .expect("prepare chimeric")
    .with_ref_segments(make_test_chimeric_ref_segments());

    let p3d_path = dir.path().join("chimeric_v5.p3d");
    let mut writer = StructureVaultWriter::new();
    writer.add_prepared_chain(chain).expect("add chimeric");
    writer.finish(&p3d_path).expect("finish");

    let reader = StructureVaultReader::open_path(&p3d_path).expect("open");
    assert!(reader.index_view().soa_3d().has_ref_seq_sub_arena());
    let cid0 = P3dChainId::new(0).expect("cid0");
    let segs = reader.chain_ref_segments(cid0);
    assert_eq!(segs.len(), 3);
    let sub = reader.index_view().soa_3d().ref_seq_sub_arena();
    assert_eq!(
        sub.chain_ids_for_ref_accession("P07550")
            .collect::<Vec<_>>(),
        vec![0]
    );
    assert_eq!(
        effective_target_atom_len_for_segments(
            segs,
            30,
            RefSegmentTarget::ExactAccession("P07550")
        ),
        20
    );
    assert_eq!(
        sub.chain_ids_for_ref_accession("P00720")
            .collect::<Vec<_>>(),
        vec![0]
    );
    assert_eq!(
        effective_target_atom_len_for_segments(
            segs,
            30,
            RefSegmentTarget::ExactAccession("P00720")
        ),
        10
    );

    // Slice 5..25 spans all 3 segments and must rebase chain_atom_* & ref_* accurately
    let mut loaded = reader
        .resolve_and_load_chain_by_selector("2RH1_A")
        .expect("load 2RH1_A");
    assert_eq!(loaded.ref_segments.len(), 3);
    assert!(loaded.slice_to_range(5..25));
    assert_eq!(loaded.ref_segments.len(), 3);
    assert_eq!(
        (
            loaded.ref_segments[0].chain_atom_start,
            loaded.ref_segments[0].chain_atom_end,
            loaded.ref_segments[0].ref_start_1based,
            loaded.ref_segments[0].ref_end_1based
        ),
        (0, 5, 34, 38)
    );
    assert_eq!(
        (
            loaded.ref_segments[1].chain_atom_start,
            loaded.ref_segments[1].chain_atom_end,
            loaded.ref_segments[1].ref_start_1based,
            loaded.ref_segments[1].ref_end_1based
        ),
        (5, 15, 2, 11)
    );
    assert_eq!(
        (
            loaded.ref_segments[2].chain_atom_start,
            loaded.ref_segments[2].chain_atom_end,
            loaded.ref_segments[2].ref_start_1based,
            loaded.ref_segments[2].ref_end_1based
        ),
        (15, 20, 263, 267)
    );

    // Slice strictly inside P00720 fusion (atoms 7..13 of sliced chain -> orig 12..18 -> ref 4..9)
    let mut single_seg = loaded.clone();
    assert!(single_seg.slice_to_range(7..13));
    assert_eq!(single_seg.ref_segments.len(), 1);
    assert_eq!(single_seg.ref_segments[0].ref_accession_str(), "P00720");
    assert_ne!(
        single_seg.ref_segments[0].flags & REF_SEG_FLAG_PRIMARY_ACC,
        0
    );
    assert_eq!(single_seg.span.start().get(), 3);

    // set_canonical_origin_0based must clear ref_segments cleanly
    assert!(loaded.set_canonical_origin_0based(100));
    assert!(loaded.ref_segments.is_empty());
    assert_eq!(loaded.span.start().get(), 100);
}

fn build_pv3dcof2_test_holo_vault(dir: &std::path::Path) -> std::path::PathBuf {
    use pvault_core::types::{
        CofactorCode, LIGAND_FLAG_COORD_VALENCE_VERIFIED, LIGAND_FLAG_COVALENT_LINK,
        LIGAND_FLAG_INTERCHAIN_BRIDGE, P3dLigandContactInput, RawLigandChemistryDesc,
    };
    let holo_path = dir.join("holo_cof2.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir);
    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
    let b22 = CofactorCode::from_ascii_trimmed("B22").expect("B22");
    let hec = CofactorCode::from_ascii_trimmed("HEC").expect("HEC");
    let zn_chem = RawLigandChemistryDesc {
        donor_atom_count: 3,
        cys_donors: 0,
        his_asp_glu_donors: 3,
        min_dist_tenth_a: 21,
        flags: LIGAND_FLAG_COORD_VALENCE_VERIFIED,
        reserved: 0,
    };
    let b22_chem = RawLigandChemistryDesc {
        donor_atom_count: 4,
        cys_donors: 0,
        his_asp_glu_donors: 1,
        min_dist_tenth_a: 18,
        flags: LIGAND_FLAG_COVALENT_LINK | LIGAND_FLAG_INTERCHAIN_BRIDGE,
        reserved: 0,
    };
    let rich_seq: Vec<Residue> = (0..30).map(|i| Residue::ALL[(i * 3 + 1) % 20]).collect();
    writer
        .add_chain_with_ligand_contacts(
            make_ideal_test_chain("1CAH_A", Some("P00918"), 0, rich_seq, 1.5),
            vec![
                P3dLigandContactInput {
                    code: zn,
                    chemistry: zn_chem,
                    contact_positions: vec![4, 8, 12],
                    direct_metal_contact_positions: vec![4, 8, 12],
                },
                P3dLigandContactInput {
                    code: b22,
                    chemistry: b22_chem,
                    contact_positions: vec![12, 20, 24],
                    direct_metal_contact_positions: Vec::new(),
                },
            ],
        )
        .expect("add rich chain");

    let legacy_seq: Vec<Residue> = (0..20).map(|i| Residue::ALL[(i * 5 + 2) % 20]).collect();
    let mut legacy_chain = make_ideal_test_chain("1CYC_A", None, 0, legacy_seq, 1.8);
    legacy_chain.bound_cofactors = vec![hec];
    legacy_chain.cofactor_contact_positions = vec![3, 7];
    writer.add_chain(legacy_chain).expect("add legacy chain");
    writer.finish(&holo_path).expect("finish holo");
    holo_path
}

#[test]
fn test_pv3dcof2_storage_roundtrip_slice_and_apo_omission() {
    use pvault_core::types::{
        CofactorCode, LIGAND_FLAG_COORD_VALENCE_VERIFIED, LIGAND_FLAG_COVALENT_LINK,
        LIGAND_FLAG_INTERCHAIN_BRIDGE, RawLigandChemistryDesc,
    };

    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Apo vault must omit PV3DCOF2 sub-arena completely (0 B overhead).
    let apo_path = dir.path().join("apo.p3d");
    let mut apo_writer = StructureVaultWriter::new().with_spool_dir(dir.path());
    let apo_seq: Vec<Residue> = (0..24).map(|i| Residue::ALL[i % 20]).collect();
    apo_writer
        .add_chain(make_ideal_test_chain("AF-APO1", None, 0, apo_seq, 0.0))
        .expect("add apo");
    apo_writer.finish(&apo_path).expect("finish apo");
    let apo_reader = StructureVaultReader::open_path(&apo_path).expect("open apo");
    assert!(!apo_reader.index_view().soa_3d().has_cofactor_sub_arena());
    assert!(
        apo_reader
            .chain_ligand_entries(P3dChainId::new(0).expect("id"))
            .is_empty()
    );

    // 2. Holo vault combining rich PV3DCOF2 entries + legacy P3dChainInput fallback.
    let holo_path = build_pv3dcof2_test_holo_vault(dir.path());
    let reader = StructureVaultReader::open_path(&holo_path).expect("open holo");
    assert!(reader.index_view().soa_3d().has_cofactor_sub_arena());

    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
    let b22 = CofactorCode::from_ascii_trimmed("B22").expect("B22");
    let hec = CofactorCode::from_ascii_trimmed("HEC").expect("HEC");
    let cah_cid = reader
        .resolve_primary_chain_id_for_selector("1CAH_A")
        .expect("1CAH_A present");
    let entries = reader.chain_ligand_entries(cah_cid);
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].code, b22);
    assert_eq!(
        entries[0].chemistry.flags,
        LIGAND_FLAG_COVALENT_LINK | LIGAND_FLAG_INTERCHAIN_BRIDGE
    );
    assert_eq!(entries[0].contact_positions, &[12, 20, 24]);
    assert_eq!(entries[1].code, zn);
    assert_eq!(
        entries[1].chemistry.flags,
        LIGAND_FLAG_COORD_VALENCE_VERIFIED
    );
    assert_eq!(entries[1].contact_positions, &[4, 8, 12]);
    assert_eq!(entries[1].direct_metal_contact_positions, &[4, 8, 12]);
    assert!(entries[0].direct_metal_contact_positions.is_empty());
    assert_eq!(reader.chain_cofactors(cah_cid), vec![b22, zn]);
    assert_eq!(reader.chain_ligand_entries_iter(cah_cid).len(), 2);

    let mut loaded = reader.load_chain(cah_cid).expect("load 1CAH_A");
    assert_eq!(loaded.cofactor_contact_positions, vec![4, 8, 12, 20, 24]);
    assert!(loaded.slice_to_range(6..22));
    assert_eq!(loaded.cofactor_contact_positions, vec![2, 6, 14]);
    assert_eq!(loaded.ligand_contacts[0].contact_positions, vec![6, 14]);
    assert_eq!(loaded.ligand_contacts[1].contact_positions, vec![2, 6]);
    assert_eq!(
        loaded.ligand_contacts[1].direct_metal_contact_positions,
        vec![2, 6]
    );

    let cyc_cid = reader
        .resolve_primary_chain_id_for_selector("1CYC_A")
        .expect("1CYC_A present");
    let cyc_entries = reader.chain_ligand_entries(cyc_cid);
    assert_eq!(cyc_entries.len(), 1);
    assert_eq!(cyc_entries[0].code, hec);
    assert_eq!(cyc_entries[0].chemistry, RawLigandChemistryDesc::UNKNOWN);
    assert_eq!(cyc_entries[0].contact_positions, &[3, 7]);
}

#[test]
fn test_pv3dcof2_legacy_v1_fail_closed_actionable_error() {
    use pvault_core::types::{PV3D_COFACTOR_LEGACY_V1_MAGIC, PV3D_COFACTOR_MAGIC};

    let dir = tempfile::tempdir().expect("tempdir");
    let holo_path = build_pv3dcof2_test_holo_vault(dir.path());
    let mut raw_bytes = std::fs::read(&holo_path).expect("read holo.p3d");
    let magic_pos = raw_bytes
        .windows(8)
        .position(|w| w == PV3D_COFACTOR_MAGIC)
        .expect("PV3DCOF2 magic must exist in holo.p3d");
    raw_bytes[magic_pos..magic_pos + 8].copy_from_slice(&PV3D_COFACTOR_LEGACY_V1_MAGIC);
    let legacy_path = dir.path().join("legacy_v1.p3d");
    std::fs::write(&legacy_path, &raw_bytes).expect("write legacy_v1.p3d");
    std::fs::copy(
        crate::format::p3d_p1d_companion_path(&holo_path),
        crate::format::p3d_p1d_companion_path(&legacy_path),
    )
    .expect("copy p1d");
    std::fs::copy(
        crate::format::p3d_pack_companion_path(&holo_path),
        crate::format::p3d_pack_companion_path(&legacy_path),
    )
    .expect("copy pack");

    let Err(err) = StructureVaultReader::open_path(&legacy_path) else {
        panic!("legacy PV3DCOF1 vault must fail closed on open");
    };
    let msg = err.to_string();
    assert!(
        msg.contains("PV3DCOF1") && msg.contains("PV3DCOF2") && msg.contains("pvault ingest-3d"),
        "Expected actionable PV3DCOF2 / pvault ingest-3d error, got: {msg}"
    );
}

fn build_state0_hinge_test_p3d(dir: &std::path::Path) -> std::path::PathBuf {
    let p3d_path = dir.join("state0_hinge_parity.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir);
    let seq: Vec<Residue> = (0..32usize)
        .map(|i| Residue::ALL[(i * 5 + 1) % 20])
        .collect();
    let angles_s0 = vec![(-1.05f32, -0.75f32, core::f32::consts::PI); seq.len()];
    let mut angles_s1 = angles_s0.clone();
    for angle in &mut angles_s1[12..20] {
        angle.0 = -2.2;
        angle.1 = 2.1;
    }
    let atoms_s0 = synthesize_ideal_backbone(&seq, &angles_s0);
    let atoms_s1 = synthesize_ideal_backbone(&seq, &angles_s1);
    let states_3di = extract_3di_sequence(&atoms_s0);
    let state0_frame = AnchoredTorsionFrame::from_cartesian(&seq, &atoms_s0, None).expect("state0");
    let state1_frame = AnchoredTorsionFrame::from_cartesian(&seq, &atoms_s1, None).expect("state1");
    let delta1 = pvault_3d::conf_delta::ConformationDelta::extract(&state0_frame, &state1_frame, 0)
        .expect("extract delta1");
    writer
        .add_chain(P3dChainInput {
            accession: "1HNG_A".to_owned(),
            secondary_accession: Some("HINGE_HUMAN".to_owned()),
            description: "Multi-conformation hinge test chain".to_owned(),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, 32).expect("span"),
            resolution: ExperimentalResolution::from_angstroms(1.9),
            source: StructureSource::WwPdb,
            col0_quality_q: 30,
            col1_worst_quality_q: 40,
            residues: seq.clone(),
            states_3di,
            state0_frame,
            variants: vec![crate::p3d::format::P3dVariantInput {
                delta: delta1,
                condition_dict_id: 0,
                source: StructureSource::WwPdb,
                mean_quality_q: 30,
            }],
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add multi-conf");
    writer
        .add_chain(make_ideal_test_chain("1SGL_A", None, 0, seq, 2.0))
        .expect("add single-conf");
    writer.finish(&p3d_path).expect("finish");
    p3d_path
}

#[test]
fn test_p3d_load_chain_state0_hinge_metrics_and_prefetch_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = build_state0_hinge_test_p3d(dir.path());
    let reader = StructureVaultReader::open_path(&p3d_path).expect("open");
    let cid_multi = reader
        .resolve_primary_chain_id_for_selector("1HNG_A")
        .expect("1HNG_A");
    let cid_single = reader
        .resolve_primary_chain_id_for_selector("1SGL_A")
        .expect("1SGL_A");

    // 1. Batched State-0 prefetch and < 16 GiB demote_cold_extents no-op must succeed cleanly.
    reader.prefetch_state0_frames(&[cid_multi, cid_single]);
    reader
        .storage()
        .demote_cold_extents(&[pvault_core::types::ByteExtent::new(
            pvault_core::types::ShardId::MONOLITHIC,
            0,
            64,
        )]);

    // 2. load_chain_state0 vs load_chain exact State-0 parity.
    let full = reader.load_chain(cid_multi).expect("load_chain");
    let s0 = reader
        .load_chain_state0(cid_multi)
        .expect("load_chain_state0");
    assert_eq!(full.ensemble.variant_deltas.len(), 1);
    assert!(s0.ensemble.variant_deltas.is_empty());
    assert_eq!(s0.state_roles.len(), 1);
    assert_eq!(s0.accession, full.accession);
    assert_eq!(s0.secondary_accession, full.secondary_accession);
    assert_eq!(s0.residues, full.residues);
    assert_eq!(s0.states_3di, full.states_3di);
    assert_eq!(s0.termini, full.termini);
    assert_eq!(s0.bound_cofactors, full.bound_cofactors);
    assert_eq!(s0.ref_segments, full.ref_segments);
    assert_eq!(
        s0.ensemble.state0.to_bytes(),
        full.ensemble.state0.to_bytes()
    );
    if reader.companion_p1d().index_view().soa_biophys().is_some() {
        assert!(
            s0.description.is_empty(),
            "load_chain_state0 must skip .p1d.pvpack description when soa_biophys is present"
        );
    }

    // 3. chain_hinge_metrics_with_view exact parity vs separate active count & RMSD calls.
    let view = reader.index_view();
    let multi_metrics = reader
        .chain_hinge_metrics_with_view(&view, cid_multi)
        .expect("multi hinge metrics");
    let multi_count = reader
        .chain_active_hinge_residues_with_view(&view, cid_multi)
        .expect("multi count");
    let multi_rmsd = reader
        .chain_hinge_backbone_rmsd_with_view(&view, cid_multi)
        .expect("multi rmsd");
    assert!(multi_metrics.active_hinge_residues > 0);
    assert!(multi_metrics.hinge_backbone_rmsd > 0.0);
    assert_eq!(multi_metrics.active_hinge_residues, multi_count);
    assert_eq!(
        multi_metrics.hinge_backbone_rmsd.to_bits(),
        multi_rmsd.to_bits()
    );

    let single_metrics = reader
        .chain_hinge_metrics_with_view(&view, cid_single)
        .expect("single hinge metrics");
    assert_eq!(single_metrics.active_hinge_residues, 0);
    assert_eq!(
        single_metrics.hinge_backbone_rmsd.to_bits(),
        0.0f32.to_bits()
    );
}

#[test]
fn test_p3d_v7_pv3dssb1_disulfide_sub_arena_roundtrip_slice_and_legacy_soa3_reject() {
    use pvault_core::types::RawDisulfidePair;

    let dir = tempfile::tempdir().expect("tempdir");
    let ssb_path = dir.path().join("disulf_v7.p3d");
    let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());
    let mut seq_exp = vec![Residue::A; 30];
    for &idx in &[2usize, 6, 12, 18, 22] {
        seq_exp[idx] = Residue::C;
    }
    let seq_afdb: Vec<Residue> = (0..24).map(|i| Residue::ALL[(i * 7 + 1) % 20]).collect();

    // Unordered + duplicate inputs must canonicalize cleanly during build_disulfide_sub_arena.
    writer
        .add_chain_with_disulfides(
            make_ideal_test_chain("1SSB_A", Some("P12345"), 0, seq_exp, 2.0),
            vec![
                RawDisulfidePair {
                    res_i: 18,
                    res_j: 6,
                },
                RawDisulfidePair {
                    res_i: 2,
                    res_j: 12,
                },
                RawDisulfidePair {
                    res_i: 6,
                    res_j: 18,
                },
            ],
            vec![22, 22, 99],
        )
        .expect("add disulfide chain");
    writer
        .add_chain(make_ideal_test_chain("AF-DIS0", None, 0, seq_afdb, 0.0))
        .expect("add disulfide-free AFDB chain");
    writer.finish(&ssb_path).expect("finish v7 ssb");

    let reader = StructureVaultReader::open_path(&ssb_path).expect("open v7 ssb");
    assert!(reader.has_disulfide_sub_arena());
    let ssb_view = reader.disulfide_sub_arena().expect("PV3DSSB1 present");
    assert_eq!(ssb_view.num_disulfide_chains(), 1);
    assert_eq!(ssb_view.total_intra_pairs(), 2);
    assert_eq!(ssb_view.total_inter_positions(), 1);

    let exp_cid = reader
        .resolve_primary_chain_id_for_selector("1SSB_A")
        .expect("1SSB_A present");
    let af_cid = reader
        .resolve_primary_chain_id_for_selector("AF-DIS0")
        .expect("AF-DIS0 present");
    assert_eq!(
        reader.chain_intra_disulfide_pairs(exp_cid),
        &[
            RawDisulfidePair {
                res_i: 2,
                res_j: 12
            },
            RawDisulfidePair {
                res_i: 6,
                res_j: 18
            },
        ]
    );
    assert_eq!(reader.chain_interchain_disulfide_positions(exp_cid), &[22]);
    assert!(reader.chain_intra_disulfide_pairs(af_cid).is_empty());
    assert!(
        reader
            .chain_interchain_disulfide_positions(af_cid)
            .is_empty()
    );

    let mut loaded = reader.load_chain(exp_cid).expect("load 1SSB_A");
    assert_eq!(loaded.disulfide_pairs.len(), 2);
    assert_eq!(loaded.interchain_disulfide_positions, vec![22]);
    // Slice 5..25 drops (2, 12) (res_i < 5), rebases (6, 18) -> (1, 13) and inter 22 -> 17.
    assert!(loaded.slice_to_range(5..25));
    assert_eq!(
        loaded.disulfide_pairs,
        vec![RawDisulfidePair {
            res_i: 1,
            res_j: 13
        }]
    );
    assert_eq!(loaded.interchain_disulfide_positions, vec![17]);
    assert_legacy_soa3_magic_fails_closed(&ssb_path, dir.path());
}

fn assert_legacy_soa3_magic_fails_closed(src_p3d: &std::path::Path, dir: &std::path::Path) {
    use pvault_core::types::{PV3D_SOA_LEGACY_V3_MAGIC, PV3D_SOA_MAGIC};

    let mut raw_bytes = std::fs::read(src_p3d).expect("read v7 bytes");
    let soa_pos = raw_bytes
        .windows(8)
        .position(|w| w == PV3D_SOA_MAGIC)
        .expect("PV3DSOA4 magic present");
    raw_bytes[soa_pos..soa_pos + 8].copy_from_slice(&PV3D_SOA_LEGACY_V3_MAGIC);
    let legacy_soa3_path = dir.join("legacy_soa3.p3d");
    std::fs::write(&legacy_soa3_path, &raw_bytes).expect("write legacy_soa3");
    std::fs::copy(
        crate::format::p3d_p1d_companion_path(src_p3d),
        crate::format::p3d_p1d_companion_path(&legacy_soa3_path),
    )
    .expect("copy p1d");
    std::fs::copy(
        crate::format::p3d_pack_companion_path(src_p3d),
        crate::format::p3d_pack_companion_path(&legacy_soa3_path),
    )
    .expect("copy pack");
    let err = StructureVaultReader::open_path(&legacy_soa3_path)
        .err()
        .expect("PV3DSOA3 must fail closed");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("PV3DSOA3")
            && msg.contains("PV3DSOA4")
            && msg.contains("P3D_VERSION = 7")
            && msg.contains("--raw-p3d"),
        "Expected actionable PV3DSOA3->PV3DSOA4 error, got: {msg}"
    );
}
