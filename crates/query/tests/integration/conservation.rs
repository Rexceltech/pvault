use pvault_core::types::{
    CentroidCol0, CentroidColSpan0, ClusterId, ConstructDefect, QueryCol0, Residue, RowWindow,
    TopologyMode,
};
use pvault_query::reader::conservation::ColumnConservationStats;
use pvault_query::reader::{
    VaultConservationExt, VaultEpistasisExt, VaultExportExt, VaultLookupExt, VaultReader,
    VaultSearchExt, VaultTreeExt, VaultViewportExt, ViewportQuery,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;

#[test]
fn test_zero_occupancy_entropy_small_clade_gate_and_pinned_a3m_insertions() {
    let zero_counts = [0u32; Residue::COUNT];
    let zero_stat = ColumnConservationStats::from_counts(
        CentroidCol0::new(0).unwrap(),
        &zero_counts,
        10,
        Residue::A,
    );
    assert_eq!(zero_stat.non_gap_count, 0);
    assert!((zero_stat.occupancy - 0.0).abs() < 1e-6);
    assert!((zero_stat.shannon_entropy_bits - 20.0f32.log2()).abs() < 1e-5);
    assert!((zero_stat.info_content_bits - 0.0).abs() < 1e-6);

    let sto_small = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID SmallFam\n",
        "#=GF AC PF99991.1\n",
        "S1/1-10 ACDEFGHIKL\n",
        "S2/1-10 ACDEFGHIKL\n",
        "S3/1-10 ACDEFGHIKL\n",
        "S4/1-10 ACDEFGHIKL\n",
        "//\n"
    );
    let tmp = tempfile::tempdir().unwrap();
    let small_path = tmp.path().join("small.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_small.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&small_path).unwrap();
    let small_reader = VaultReader::open(LocalMmapStorage::open(&small_path).unwrap()).unwrap();
    let cid0 = ClusterId::new(0).unwrap();
    let small_prof = small_reader
        .compute_filtered_column_profile(cid0, None)
        .unwrap();
    assert_eq!(small_prof.matched_seq_count, 4);
    assert_eq!(small_prof.columns[0].non_gap_count, 4);

    let construct_q: Vec<Residue> = b"MMWCDEGGFGHIKL"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let vp_small = small_reader
        .reconstruct_cluster_viewport(&ViewportQuery {
            cluster_id: cid0,
            filtered_seqs: None,
            rows: RowWindow::DEFAULT_60,
            cols: CentroidColSpan0::from_raw(0, 10),
            pinned_query: Some(&construct_q),
            clade_profile: Some(&small_prof),
        })
        .unwrap();
    assert!(
        vp_small.construct_violations.is_empty(),
        "Clade with < 5 non-gap observations must not emit ConstructViolations"
    );
    let pinned_str = std::str::from_utf8(vp_small.pinned_query_a3m.as_ref().unwrap()).unwrap();
    assert_eq!(pinned_str, "mmWCDEggFGHIKL");
    let recovered: Vec<Residue> = pinned_str
        .bytes()
        .filter(|&b| b != b'-')
        .map(|b| Residue::from_ascii(b).unwrap())
        .collect();
    assert_eq!(recovered, construct_q);

    // 5 genuinely diverse (< 80% pairwise identity) sequences conserving cols 0..6 ('ACDEFG') ->
    // neff_col == 5.0 satisfies `is_ultraconserved()` and emits `ConstructViolation` at col 0.
    let sto_five = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID FiveFam\n",
        "#=GF AC PF99992.1\n",
        "S1/1-10 ACDEFGHIKL\n",
        "S2/1-10 ACDEFGYMNP\n",
        "S3/1-10 ACDEFGQRST\n",
        "S4/1-10 ACDEFGVWYA\n",
        "S5/1-10 ACDEFGHMWV\n",
        "//\n"
    );
    let five_path = tmp.path().join("five.pvault");
    let mut writer5 = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_five.as_bytes()), |c| writer5.add_cluster(c)).unwrap();
    writer5.finish(&five_path).unwrap();
    let five_reader = VaultReader::open(LocalMmapStorage::open(&five_path).unwrap()).unwrap();
    let five_prof = five_reader
        .compute_filtered_column_profile(cid0, None)
        .unwrap();
    let vp_five = five_reader
        .reconstruct_cluster_viewport(&ViewportQuery {
            cluster_id: cid0,
            filtered_seqs: None,
            rows: RowWindow::DEFAULT_60,
            cols: CentroidColSpan0::from_raw(0, 10),
            pinned_query: Some(&construct_q),
            clade_profile: Some(&five_prof),
        })
        .unwrap();
    assert!(vp_five.construct_violations.iter().any(|v| {
        v.centroid_col == CentroidCol0::new(0).unwrap()
            && v.conserved_residue == Residue::A
            && v.defect
                == ConstructDefect::Substituted {
                    query_pos: QueryCol0::new(2).unwrap(),
                    actual: Residue::W,
                }
    }));
}

#[test]
fn test_pinned_query_span_meta_and_scrolled_slice_boundaries() {
    let sto_small = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID SmallFam\n",
        "#=GF AC PF99991.1\n",
        "S1/1-10 ACDEFGHIKL\n",
        "S2/1-10 ACDEFGHIKL\n",
        "//\n"
    );
    let tmp = tempfile::tempdir().unwrap();
    let small_path = tmp.path().join("pinned_small.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_small.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&small_path).unwrap();
    let reader = VaultReader::open(LocalMmapStorage::open(&small_path).unwrap()).unwrap();
    let cid0 = ClusterId::new(0).unwrap();

    let construct_q: Vec<Residue> = b"MMWCDEGGFGHIKL"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let vp_full = reader
        .reconstruct_cluster_viewport(&ViewportQuery {
            cluster_id: cid0,
            filtered_seqs: None,
            rows: RowWindow::DEFAULT_60,
            cols: CentroidColSpan0::from_raw(0, 10),
            pinned_query: Some(&construct_q),
            clade_profile: None,
        })
        .unwrap();
    let span = vp_full
        .pinned_query_span
        .expect("pinned_query_span must be populated");
    assert_eq!(span.aligned_span.start_1based(), 3);
    assert_eq!(span.aligned_span.end_1based(), 14);
    assert_eq!(span.query_len.get(), 14);
    assert_eq!(span.slice_query_offset, 0);

    let vp_scrolled = reader
        .reconstruct_cluster_viewport(&ViewportQuery {
            cluster_id: cid0,
            filtered_seqs: None,
            rows: RowWindow::DEFAULT_60,
            cols: CentroidColSpan0::from_raw(4, 6),
            pinned_query: Some(&construct_q),
            clade_profile: None,
        })
        .unwrap();
    let scrolled_str = std::str::from_utf8(vp_scrolled.pinned_query_a3m.as_ref().unwrap()).unwrap();
    assert_eq!(
        scrolled_str, "FGHIKL",
        "post-column insertion at c_pos=4 (attached to col 3) must not leak into scrolled slice starting at col 4"
    );
    let scrolled_span = vp_scrolled.pinned_query_span.unwrap();
    assert_eq!(scrolled_span.aligned_span.start_1based(), 3);
    assert_eq!(scrolled_span.aligned_span.end_1based(), 14);
    assert_eq!(scrolled_span.slice_query_offset, 8);
}

#[test]
fn test_storage_discovery_and_epistasis_asr_invariants() {
    use pvault_query::prosite::PrositePattern;
    use pvault_query::reader::{
        AsrSubstitutionModel, ClusterFacetFilter, ColumnConstraint, MsaExportQuery,
        MsaHeaderFormat, MsaSubsamplingMode, MutationalEffectClass, TreeBuildQuery,
    };
    use std::num::NonZeroU32;

    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID DomA\n",
        "#=GF AC PF10001.1\n",
        "EGFR_HUMAN/10-21 ACDEFGHIKLMN\n",
        "EGFR_MOUSE/10-21 ACDEFGHIKLMN\n",
        "EGFR_YEAST/10-21 WCDEFGHIKLMY\n",
        "EGFR_ECOLI/10-21 WCDEFGHIKLMY\n",
        "EGFR_DANRE/10-21 ACDEFGHIKLMN\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID DomB\n",
        "#=GF AC PF10002.1\n",
        "EGFR_HUMAN/50-61 PQRSTVWYACDE\n",
        "EGFR_MOUSE/50-61 PQRSTVWYACDE\n",
        "//\n"
    );
    let tmp = tempfile::tempdir().unwrap();
    let vault_path = tmp.path().join("disc.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&vault_path).unwrap();

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap();
    let cid0 = ClusterId::new(0).unwrap();

    // 1. Domain Architecture Stitching (ordered N-to-C)
    let arch = reader.resolve_domain_architecture("EGFR_HUMAN").unwrap();
    assert_eq!(arch.uniprot_stem, "EGFR_HUMAN");
    assert_eq!(arch.bricks.len(), 2);
    assert_eq!(arch.bricks[0].family_name, "PF10001");
    assert_eq!(arch.bricks[1].family_name, "PF10002");

    // 2. SDP Column Constraints
    let all_bm = reader
        .filter_cluster_members(cid0, &ClusterFacetFilter::default())
        .unwrap();
    let rules = ColumnConstraint::parse_rule_list("1W, 12Y, !2G").unwrap();
    let sdp_bm = reader
        .filter_cluster_by_column_constraints(cid0, &all_bm, &rules)
        .unwrap();
    assert_eq!(sdp_bm.len(), 2);

    // 3. Deep Member PROSITE Scan
    let pat = PrositePattern::compile("W-C-D-E").unwrap();
    let member_hits = reader
        .scan_cluster_members_prosite(cid0, &pat, None)
        .unwrap();
    assert_eq!(member_hits.len(), 2);
    assert_eq!(member_hits[0].spans[0].start_pos.get(), 1);
    assert_eq!(member_hits[0].spans[0].end_pos.get(), 4);

    // 4. Neff & HHfilter / AF-Cluster Subsampling
    let prof = reader.compute_filtered_column_profile(cid0, None).unwrap();
    assert!(prof.neff >= 1.0 && prof.neff <= 5.0);
    let export_q = MsaExportQuery {
        cluster_id: cid0,
        max_rows: NonZeroU32::new(3),
        header_format: MsaHeaderFormat::Accession,
        ..Default::default()
    };
    let hh_rows = reader
        .export_cluster_a3m_subsampled(
            &export_q,
            MsaSubsamplingMode::parse_spec("hhfilter:90:3", 3).unwrap(),
        )
        .unwrap();
    assert!(!hh_rows.is_empty() && hh_rows.len() <= 3);

    // 5. APC-Corrected MI Epistasis & Construct Fitness (Delta E)
    let epi = reader.compute_column_epistasis(cid0, None, 12, 8).unwrap();
    assert!(!epi.top_couplings.is_empty());
    assert_eq!(
        (
            epi.top_couplings[0].col_i.raw(),
            epi.top_couplings[0].col_j.raw()
        ),
        (0, 11)
    );
    let bad_construct: Vec<Residue> = b"GGGGGGGGGGGG"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let fit = reader
        .evaluate_construct_fitness(cid0, &prof, &bad_construct)
        .unwrap();
    assert!(fit.delta_e_total < -1.0);
    assert_eq!(
        fit.effect_class,
        Some(MutationalEffectClass::EvolutionarilyIntolerant)
    );

    // 6. Ancestral Sequence Reconstruction (ASR)
    let tree = reader
        .compute_cluster_phylogeny(&TreeBuildQuery::new(cid0))
        .unwrap();
    let root_id = tree.root.unwrap();
    let asr = tree
        .reconstruct_ancestral_node(root_id, AsrSubstitutionModel::default())
        .unwrap();
    assert_eq!(asr.ancestral_fasta_sequence.len(), 12);
    assert!(asr.mean_posterior_prob > 0.5 && asr.mean_posterior_prob <= 1.0);
}

fn s3a_base40_seq() -> String {
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    (0..40)
        .map(|i| alphabet[(i * 3 + 1) % 20] as char)
        .collect()
}

#[test]
fn test_s3a_vault_ekeberg_neff_clones_mixtures_and_paralog_burst() {
    use std::fmt::Write as _;

    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let base40 = s3a_base40_seq();
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID Clones100\n#=GF AC PF88001.1\n");
    for i in 0..100 {
        let _ = writeln!(sto, "C0_{i:03}/1-40 {base40}");
    }
    sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID ClonesPlusDiverse\n#=GF AC PF88002.1\n");
    for i in 0..100 {
        let _ = writeln!(sto, "C1_CLONE_{i:03}/1-40 {base40}");
    }
    for k in 1..=19 {
        let div: String = (0..40)
            .map(|i| alphabet[((i * 3 + 1) + k) % 20] as char)
            .collect();
        let _ = writeln!(sto, "C1_DIV_{k:02}/1-40 {div}");
    }
    sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID ParalogBurst\n#=GF AC PF88003.1\n");
    let _ = writeln!(sto, "C2_CENT/1-40 {base40}");
    let paralog40: String = (0..40)
        .map(|i| {
            let idx = (i * 3 + 1) % 20;
            alphabet[if i < 20 { (idx + 1) % 20 } else { idx }] as char
        })
        .collect();
    for i in 0..100 {
        let _ = writeln!(sto, "C2_PARA_{i:03}/1-40 {paralog40}");
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir().unwrap();
    let vault_path = tmp.path().join("s3a_neff.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&vault_path).unwrap();

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap();
    let prof0 = reader
        .compute_filtered_column_profile(ClusterId::new(0).unwrap(), None)
        .unwrap();
    let prof1 = reader
        .compute_filtered_column_profile(ClusterId::new(1).unwrap(), None)
        .unwrap();
    let prof2 = reader
        .compute_filtered_column_profile(ClusterId::new(2).unwrap(), None)
        .unwrap();
    assert!(
        (prof0.neff - 1.0).abs() < 1e-5,
        "clones neff={}",
        prof0.neff
    );
    assert!((prof1.neff - 20.0).abs() < 1e-4, "mix neff={}", prof1.neff);
    assert!(
        (prof2.neff - 2.0).abs() < 1e-5,
        "paralog burst neff={}",
        prof2.neff
    );
}

#[test]
fn test_s3a_vault_empirical_plan7_insertions_and_pvep_roundtrip() {
    use pvault_core::epistasis::{HoistedClusterEpistasisTable, encode_epistasis_table_binary};
    use std::fmt::Write as _;

    // 40-aa family where all 40 cols have 100% match occupancy, 15/40 (< 50% consensus) members carry a 3-aa
    // internal loop insertion after col 20 (plus leading/trailing overhangs ignored), and col 10 has 0 insertions.
    let base40 = s3a_base40_seq();
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID LoopInsertionFam\n#=GF AC PF88004.1\n");
    let _ = writeln!(sto, "INS_00/1-40 ..{}...{}..", &base40[..21], &base40[21..]);
    for i in 1..40 {
        if i <= 15 {
            let _ = writeln!(
                sto,
                "INS_{i:02}/1-47 aa{}ggg{}tt",
                &base40[..21],
                &base40[21..]
            );
        } else {
            let _ = writeln!(
                sto,
                "INS_{i:02}/1-40 ..{}...{}..",
                &base40[..21],
                &base40[21..]
            );
        }
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir().unwrap();
    let vault_path = tmp.path().join("s3a_ins.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&vault_path).unwrap();

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap();
    let cid = ClusterId::new(0).unwrap();
    let prof = reader.compute_filtered_column_profile(cid, None).unwrap();
    let hoisted = reader
        .build_hoisted_epistasis_table(cid, &prof, None, None)
        .unwrap()
        .with_effective_neff(40.0);
    let ins_counts = hoisted.column_insertion_counts();
    assert_eq!(ins_counts.len(), 40);
    assert_eq!(ins_counts[20].ins_open_rows, 15);
    assert_eq!(ins_counts[20].ins_total_residues, 45);
    assert_eq!(ins_counts[10].ins_open_rows, 0);
    assert_eq!(ins_counts[0].ins_open_rows, 0);
    assert_eq!(ins_counts[39].ins_open_rows, 0);

    let wt = reader.unpack_centroid_profile(cid).unwrap().residues;
    let make_ins = |after_col: usize| -> Vec<Residue> {
        let mut s = wt[..=after_col].to_vec();
        s.extend_from_slice(&[Residue::G, Residue::G, Residue::G]);
        s.extend_from_slice(&wt[(after_col + 1)..]);
        s
    };
    let fit_loop = hoisted.evaluate_construct_residues(&make_ins(20));
    let fit_core = hoisted.evaluate_construct_residues(&make_ins(10));
    assert!(
        fit_loop.delta_e_indep > fit_core.delta_e_indep + 4.0,
        "Empirical loop insertion ({}) must be strongly milder than core insertion ({})",
        fit_loop.delta_e_indep,
        fit_core.delta_e_indep
    );
    assert_eq!(fit_loop.delta_e_epistatic.to_bits(), 0.0f32.to_bits());
    assert_eq!(fit_core.delta_e_epistatic.to_bits(), 0.0f32.to_bits());

    let wire = encode_epistasis_table_binary(&hoisted);
    let decoded = HoistedClusterEpistasisTable::decode_wire_bytes(&wire).unwrap();
    assert_eq!(decoded, hoisted);
    let fit_loop_decoded = decoded.evaluate_construct_residues(&make_ins(20));
    assert_eq!(
        fit_loop_decoded.delta_e_indep.to_bits(),
        fit_loop.delta_e_indep.to_bits()
    );
}

#[test]
fn test_resolve_domain_architecture_and_single_seq_o1_zero_bucket_scan() {
    use pvault_core::types::SeqId;
    use pvault_query::reader::lookup::build_single_seq_domain_architecture;
    use pvault_storage::config::QueryBudgetScope;

    let pfam_sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID C1_1\n",
        "#=GF AC PF00130.1\n",
        "sp|P05130|KPCA_HUMAN/10-21 ACDEFGHIKLMN\n",
        "tr|Q5YFH4|Q5YFH4_9VIRU/5-16 MNPQRSTVWYAC\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID Pkinase\n",
        "#=GF AC PF00069.1\n",
        "sp|P05130|KPCA_HUMAN/40-51 PQRSTVWYACDE\n",
        "//\n"
    );
    let u30_sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID UniRef100_P80972\n",
        "#=GF AC UniRef100_P80972\n",
        "UniRef100_P80972 ACDEFGHIKLMNPQRSTVWY\n",
        "//\n"
    );

    let tmp = tempfile::tempdir().unwrap();
    let pfam_path = tmp.path().join("pfam_pipe.pvault");
    let u30_path = tmp.path().join("uniref30.pvault");
    for (path, sto) in [(&pfam_path, pfam_sto), (&u30_path, u30_sto)] {
        let mut w = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c)).unwrap();
        w.finish(path).unwrap();
    }

    let pfam_reader = VaultReader::open(LocalMmapStorage::open(&pfam_path).unwrap()).unwrap();
    let u30_reader = VaultReader::open(LocalMmapStorage::open(&u30_path).unwrap()).unwrap();
    assert!(u30_reader.metadata().is_exclusively_uniref100());

    let _scope = QueryBudgetScope::enter();
    // UniRef100-prefixed query stitches sp|P05130|KPCA_HUMAN bricks in O(log B) with 0 bucket scans
    let arch = pfam_reader
        .resolve_domain_architecture("UniRef100_P05130")
        .unwrap();
    assert_eq!(arch.uniprot_stem, "P05130");
    assert_eq!(arch.bricks.len(), 2);
    assert_eq!(arch.bricks[0].family_name, "PF00130");
    assert_eq!(arch.bricks[1].family_name, "PF00069");

    // Missing canonical accession on sp|/tr| vault returns empty with 0 bucket scans
    let miss = pfam_reader
        .resolve_domain_architecture("UniRef100_P80972")
        .unwrap();
    assert!(miss.bricks.is_empty());

    // O(1) single-seq builder matches resolve_domain_architecture field-for-field
    let sid0 = SeqId::new(0).unwrap();
    let direct = build_single_seq_domain_architecture(&u30_reader, sid0, "UniRef100_P80972")
        .expect("single-seq domain architecture");
    let via_stem = u30_reader
        .resolve_domain_architecture("UniRef100_P80972")
        .unwrap();
    assert_eq!(direct, via_stem);
    assert_eq!(direct.uniprot_stem, "P80972");
    assert_eq!(direct.bricks.len(), 1);
    assert_eq!(direct.bricks[0].accession, "UniRef100_P80972");
    assert_eq!(QueryBudgetScope::accumulate_accession_buckets(0), 0);
}

#[test]
fn test_pdom_seed_resolution_preserves_lowercase_global_uniprot_ref_lookup() {
    use pvault_storage::config::QueryBudgetScope;
    use pvault_storage::metadata::{UniProtReferenceTable, set_global_uniprot_reference};

    struct ResetGlobalRef;
    impl Drop for ResetGlobalRef {
        fn drop(&mut self) {
            set_global_uniprot_reference(None);
        }
    }
    let _reset = ResetGlobalRef;

    let dat = concat!(
        "ID   EGFR_HUMAN              Reviewed;        1210 AA.\n",
        "AC   P00533;\n",
        "GN   Name=EGFR;\n",
        "OX   NCBI_TaxID=9606;\n",
        "PE   1: Evidence at protein level;\n",
        "//\n"
    );
    let mut ref_tbl = UniProtReferenceTable::new();
    ref_tbl.parse_sprot_dat_reader(dat.as_bytes()).unwrap();
    set_global_uniprot_reference(Some(std::sync::Arc::new(ref_tbl)));

    let bare_entry_sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID Furin-like\n",
        "#=GF AC PF00757.1\n",
        "EGFR_HUMAN/10-21 ACDEFGHIKLMN\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID Pkinase_Tyr\n",
        "#=GF AC PF07714.1\n",
        "EGFR_HUMAN/50-61 PQRSTVWYACDE\n",
        "//\n"
    );
    let pipe_sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID Pkinase_Tyr\n",
        "#=GF AC PF07714.1\n",
        "sp|P00533|EGFR_HUMAN/50-61 PQRSTVWYACDE\n",
        "//\n"
    );
    let tmp = tempfile::tempdir().unwrap();
    let bare_path = tmp.path().join("egfr_bare.pvault");
    let pipe_path = tmp.path().join("egfr_pipe.pvault");
    for (path, sto) in [(&bare_path, bare_entry_sto), (&pipe_path, pipe_sto)] {
        let mut w = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c)).unwrap();
        w.finish(path).unwrap();
    }

    let bare_reader = VaultReader::open(LocalMmapStorage::open(&bare_path).unwrap()).unwrap();
    let pipe_reader = VaultReader::open(LocalMmapStorage::open(&pipe_path).unwrap()).unwrap();

    let _scope = QueryBudgetScope::enter();
    let arch_entry = bare_reader
        .resolve_domain_architecture("egfr_human")
        .unwrap();
    assert_eq!(arch_entry.bricks.len(), 2);
    assert_eq!(arch_entry.bricks[0].family_name, "PF00757");
    assert_eq!(arch_entry.bricks[1].family_name, "PF07714");

    let arch_ac = pipe_reader.resolve_domain_architecture("p00533").unwrap();
    assert_eq!(arch_ac.bricks.len(), 1);
    assert_eq!(arch_ac.bricks[0].accession, "sp|P00533|EGFR_HUMAN/50-61");
    assert_eq!(QueryBudgetScope::accumulate_accession_buckets(0), 0);
}
