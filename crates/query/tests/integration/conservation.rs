use pvault_core::types::{
    CentroidPos, ClusterId, ColumnWindow, ConstructDefect, QueryPos, Residue, RowWindow,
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
    let zero_stat =
        ColumnConservationStats::from_counts(CentroidPos(0), &zero_counts, 10, Residue::A);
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
            cols: ColumnWindow::from_raw(CentroidPos(0), 10),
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

    let sto_five = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID FiveFam\n",
        "#=GF AC PF99992.1\n",
        "S1/1-10 ACDEFGHIKL\n",
        "S2/1-10 ACDEFGHIKL\n",
        "S3/1-10 ACDEFGHIKL\n",
        "S4/1-10 ACDEFGHIKL\n",
        "S5/1-10 ACDEFGHIKL\n",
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
            cols: ColumnWindow::from_raw(CentroidPos(0), 10),
            pinned_query: Some(&construct_q),
            clade_profile: Some(&five_prof),
        })
        .unwrap();
    assert!(vp_five.construct_violations.iter().any(|v| {
        v.centroid_col == CentroidPos(0)
            && v.conserved_residue == Residue::A
            && v.defect
                == ConstructDefect::Substituted {
                    query_pos: QueryPos(2),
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
            cols: ColumnWindow::from_raw(CentroidPos(0), 10),
            pinned_query: Some(&construct_q),
            clade_profile: None,
        })
        .unwrap();
    let span = vp_full
        .pinned_query_span
        .expect("pinned_query_span must be populated");
    assert_eq!(span.aligned_start_1based.get(), 3);
    assert_eq!(span.aligned_end_1based.get(), 14);
    assert_eq!(span.query_len.get(), 14);
    assert_eq!(span.slice_query_offset, QueryPos(0));

    let vp_scrolled = reader
        .reconstruct_cluster_viewport(&ViewportQuery {
            cluster_id: cid0,
            filtered_seqs: None,
            rows: RowWindow::DEFAULT_60,
            cols: ColumnWindow::from_raw(CentroidPos(4), 6),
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
    assert_eq!(scrolled_span.aligned_start_1based.get(), 3);
    assert_eq!(scrolled_span.aligned_end_1based.get(), 14);
    assert_eq!(scrolled_span.slice_query_offset, QueryPos(8));
}

#[test]
fn test_storage_discovery_and_epistasis_asr_invariants() {
    use pvault_core::types::CentroidPos;
    use pvault_query::prosite::PrositePattern;
    use pvault_query::reader::{
        AsrSubstitutionModel, ClusterFacetFilter, ColumnConstraint, MsaExportQuery,
        MsaHeaderFormat, MsaProjectionMode, MsaSubsamplingMode, MutationalEffectClass,
        TreeBuildQuery,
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
        mode: MsaProjectionMode::CentroidAnchored,
        filter: ClusterFacetFilter::default(),
        cols: None,
        max_rows: NonZeroU32::new(3),
        header_format: MsaHeaderFormat::Accession,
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
        (epi.top_couplings[0].col_i, epi.top_couplings[0].col_j),
        (CentroidPos(0), CentroidPos(11))
    );
    let bad_construct: Vec<Residue> = b"GGGGGGGGGGGG"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let fit = reader
        .evaluate_construct_fitness(cid0, &prof, &bad_construct)
        .unwrap();
    assert!(fit.delta_e_total < -1.0);
    assert_eq!(fit.effect_class, MutationalEffectClass::Destabilizing);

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
