//! 4-tier WHERE filter, motif budget, and cluster/taxonomy rollup tests (`pvault_query::service::tests::filter`).

use super::*;

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end 4-tier DSL, biophysics, and pagination verification suite"
)]
fn test_rm42_boolean_algebra_in_query_service() -> anyhow::Result<()> {
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamA\n",
        "#=GF AC PF00100.1\n",
        "#=GS A1/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS A2/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS A3/1-20 DE Tax=Mus musculus TaxID=10090\n",
        "A1/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "A2/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "A3/1-20 ACDEFGHIKLMNPQRSTVWF\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamB\n",
        "#=GF AC PF00200.1\n",
        "#=GS B1/1-20 DE Tax=Danio rerio TaxID=7955\n",
        "#=GS B2/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "B1/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "B2/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "//\n"
    );
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("rm42_service.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(reader);

    // 1. Expand single member (seq 1 in cluster 0) to full cluster 0 (seqs 0, 1, 2)
    let mut seed_a2 = RoaringBitmap::new();
    seed_a2.insert(1);
    let expanded = service.expand_bitmap_to_clusters(&seed_a2);
    assert_eq!(expanded.iter().collect::<Vec<_>>(), vec![0, 1, 2]);
    assert_eq!(
        service
            .reader()
            .clusters_for_bitmap(&expanded)
            .iter()
            .collect::<Vec<_>>(),
        vec![0]
    );

    // 2. Pure complement: NOT bitmap starts from full vault (0..5)
    let mut excl_bm = RoaringBitmap::new();
    excl_bm.insert(0);
    excl_bm.insert(3);
    let rep_not = service.filter_metadata_with_summary(&MetadataFilterSpec::new(
        FilterExpr::Bitmap(crate::dsl::ScopedBitmap::vault_seqs(None, excl_bm)).negated(),
    ))?;
    assert_eq!(rep_not.bitmap.iter().collect::<Vec<_>>(), vec![1, 2, 4]);
    assert_eq!(rep_not.summary.matched_seq_count, 3);

    // 3. Cluster-level exclusion (`NOT clusters_of(...)`) + `OR` (with out-of-bounds ID clamped)
    let mut union_with_oob = RoaringBitmap::new();
    union_with_oob.insert(0);
    union_with_oob.insert(999);
    let expr_cluster_not_plus_union = FilterExpr::ClustersOf(Box::new(FilterExpr::Bitmap(
        crate::dsl::ScopedBitmap::vault_seqs(None, seed_a2.clone()),
    )))
    .negated()
    .or(FilterExpr::Bitmap(crate::dsl::ScopedBitmap::vault_seqs(
        None,
        union_with_oob.clone(),
    )));
    let rep_cluster_not_plus_union = service
        .filter_metadata_with_summary(&MetadataFilterSpec::new(expr_cluster_not_plus_union))?;
    // Cluster 0 (0, 1, 2) excluded leaving (3, 4), then unioned with (0, 999) clamped to 0..5 -> (0, 3, 4)
    assert_eq!(
        rep_cluster_not_plus_union.bitmap.iter().collect::<Vec<_>>(),
        vec![0, 3, 4]
    );
    assert_eq!(rep_cluster_not_plus_union.summary.matched_seq_count, 3);

    // 4. Pure bitmap clamped to `0..num_seqs`
    let rep_pure_union = service.filter_metadata_with_summary(&MetadataFilterSpec::new(
        FilterExpr::Bitmap(crate::dsl::ScopedBitmap::vault_seqs(None, union_with_oob)),
    ))?;
    assert_eq!(rep_pure_union.bitmap.iter().collect::<Vec<_>>(), vec![0]);

    // 5. Pre-search pruning in `search_prosite_with_bitmap` and `search_homologs_with_bitmap`:
    // Excluding cluster 0 via `NOT clusters_of(@h_seed)` prevents cluster 0 from being matched or aligned!
    let limit = core::num::NonZeroU32::new(10).unwrap();
    let parsed_where =
        FilterExpr::parse("NOT clusters_of(@h_seed)")?.resolve_handles(&mut |h| {
            assert_eq!(h, "h_seed");
            Ok(crate::dsl::ScopedBitmap::vault_seqs(None, seed_a2.clone()))
        })?;
    let prosite_pruned = service.search_prosite_with_bitmap(
        "A-C-D-E",
        &MetadataFilterSpec::new(parsed_where.clone()),
        limit,
    )?;
    assert_eq!(
        prosite_pruned.matched_bitmap.iter().collect::<Vec<_>>(),
        vec![3, 4]
    );

    let homolog_pruned = service.search_homologs_with_bitmap(
        "ACDEFGHIKLMNPQRSTVWY",
        Percentage::new(80).unwrap(),
        &MetadataFilterSpec::new(parsed_where),
        limit,
    )?;
    assert_eq!(homolog_pruned.dto.matched_cluster_count, 1);
    assert_eq!(homolog_pruned.dto.clusters[0].cluster_id, 1);
    assert_eq!(
        homolog_pruned.matched_bitmap.iter().collect::<Vec<_>>(),
        vec![3, 4]
    );

    // 6. Test 4-tier WHERE evaluation + pagination (`offset` & `limit`)
    let bio_spec = MetadataFilterSpec::parse_where(Some(
        "cluster_size >= 2 AND conserved_pct >= 50.0 AND cys = 1 AND gravy < 0.0",
    ))?
    .with_page(FilterPageRequest::new_interactive(1, Some(2)));
    let bio_rep = service.filter_metadata_with_summary(&bio_spec)?;
    assert_eq!(bio_rep.summary.matched_seq_count, 5);
    assert_eq!(bio_rep.summary.offset, 1);
    assert_eq!(bio_rep.summary.limit, 2);
    assert!(bio_rep.summary.has_more);
    assert_eq!(bio_rep.summary.records.len(), 2);
    assert_eq!(bio_rep.summary.records[0].seq_id.get(), 1);
    assert_eq!(bio_rep.summary.records[1].seq_id.get(), 2);
    assert_eq!(bio_rep.summary.records[0].biophysics.cys_count, 1);

    // 7. Verify INV-FUSION-SEMANTIC-EQUIVALENCE: fused multi-predicate AND produces bit-identical
    // bitmaps to unfused pairwise intersections.
    let single_preds = [
        "len IN 15..25",
        "cluster_size >= 2",
        "centroid_len >= 18",
        "conserved_pct >= 50.0",
        "pct_id >= 80",
        "cov >= 80",
        "cys = 1",
        "pi BETWEEN 4.0 AND 10.0",
        "gravy < 0.0",
    ];
    let combined_where = single_preds.join(" AND ");
    let fused_bm = service.evaluate_filter_expr(&FilterExpr::parse(&combined_where)?)?;
    let mut unfused_bm: Option<RoaringBitmap> = None;
    for p_str in single_preds {
        let single_bm = service.evaluate_filter_expr(&FilterExpr::parse(p_str)?)?;
        unfused_bm = Some(match unfused_bm {
            Some(acc) => acc & single_bm,
            None => single_bm,
        });
    }
    assert_eq!(fused_bm, unfused_bm.unwrap());

    // 8. Verify INV-GALLOP-CLUSTER-CURSOR on sparse, single-cluster, and multi-cluster bitmaps
    let mut sparse_bm = RoaringBitmap::new();
    sparse_bm.insert(1);
    sparse_bm.insert(4);
    assert_eq!(service.reader().count_clusters_for_bitmap(&sparse_bm), 2);
    assert_eq!(
        service
            .reader()
            .clusters_for_bitmap(&sparse_bm)
            .iter()
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(
        service
            .reader()
            .expand_bitmap_to_clusters(&sparse_bm)
            .iter()
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4]
    );

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end verification of 1D PROSITE motifs, 3Di structural motifs, MW/Aliphatic Index, and multi-state hinge predicates"
)]
fn test_dsl_motifs_biophysics_and_hinge_predicates() -> anyhow::Result<()> {
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, StructureSource};
    use pvault_storage::p3d::{
        P3dChainInput, P3dVariantInput, StructureVaultReader, StructureVaultWriter,
    };

    // FamA: A1/A2/A3 have N-x-[ST] glycosylation site ("NQST" -> N-Q-S at pos 12..14) and A3 has C-terminal F.
    // FamB: B1/B2 replace N-Q-S-T with A-Q-R-A (de-glycosylated) and have higher Aliphatic Index (extra A/V/L).
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamA\n",
        "#=GF AC PF00100.1\n",
        "#=GS A1/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS A2/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS A3/1-20 DE Tax=Mus musculus TaxID=10090\n",
        "A1/1-20 ACDEFGHIKLMNQSTPVVWY\n",
        "A2/1-20 ACDEFGHIKLMNQSTPVVWY\n",
        "A3/1-20 ACDEFGHIKLMNQSTPVVWF\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamB\n",
        "#=GF AC PF00200.1\n",
        "#=GS B1/1-20 DE Tax=Danio rerio TaxID=7955\n",
        "#=GS B2/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "B1/1-20 ACDEFGHIKLMAQRAPVVLL\n",
        "B2/1-20 AADEFGHIKLMAQRAPVVLL\n",
        "//\n"
    );

    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("motifs_test.pvault");
    let p3d_path = tmp.path().join("motifs_test.p3d");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let pvault_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let seq0_res = pvault_reader.decode_sequence(SeqId::new(0).unwrap())?;
    let seq3_res = pvault_reader.decode_sequence(SeqId::new(3).unwrap())?;

    // Chain 0 (A1/1-20, seq 0): 2 conformations with 0.35 rad hinge perturbation
    let ens0 = build_test_ensemble(&seq0_res, 0.35)?;
    let states0_3di = extract_3di_sequence(&ens0.state0.reconstruct_full(&seq0_res)?);
    let span20 = CanonicalSpan0::from_raw(0, 20).unwrap();

    // Chain 1 (B1/1-20, seq 3): 1 conformation only (single-state static structure)
    let ens3 = build_test_ensemble(&seq3_res, 0.0)?;
    let mut states3_3di = vec![pvault_core::types::State3Di::S0; 20];
    states3_3di[0] = pvault_core::types::State3Di::S2; // 'D'
    states3_3di[1] = pvault_core::types::State3Di::S3; // 'E'
    states3_3di[2] = pvault_core::types::State3Di::S4; // 'F'

    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer.add_chain(P3dChainInput {
        accession: "A1/1-20".to_owned(),
        secondary_accession: None,
        description: "Multi-state chain A1".to_owned(),
        tax_id: TaxId::new(9606),
        residues: seq0_res.clone(),
        span: span20,
        resolution: Some(ExperimentalResolution::from_hundredths(180).unwrap()),
        source: StructureSource::WwPdb,
        col0_quality_q: 40,
        col1_worst_quality_q: 48,
        states_3di: states0_3di,
        state0_frame: ens0.state0,
        variants: vec![P3dVariantInput {
            delta: ens0.variant_deltas[0].clone(),
            condition_dict_id: 1,
            source: StructureSource::WwPdb,
            mean_quality_q: 42,
        }],
        bound_cofactors: vec![pvault_core::types::CofactorCode::from_ascii_trimmed("ZN").unwrap()],
        cofactor_contact_positions: vec![0, 2],
    })?;
    p3d_writer.add_chain(P3dChainInput {
        accession: "B1/1-20".to_owned(),
        secondary_accession: None,
        description: "Single-state chain B1".to_owned(),
        tax_id: TaxId::new(7955),
        residues: seq3_res.clone(),
        span: span20,
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 88,
        col1_worst_quality_q: 82,
        states_3di: states3_3di,
        state0_frame: ens3.state0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    p3d_writer.finish(&p3d_path)?;

    let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let service = VaultService::new(pvault_reader).with_structure_vault(p3d_reader);
    let cofactor_zn_bm = service.evaluate_filter_expr(&FilterExpr::parse("cofactor = 'ZN'")?)?;
    assert_eq!(cofactor_zn_bm.iter().collect::<Vec<u32>>(), vec![0, 1]);
    let cofactor_in_bm =
        service.evaluate_filter_expr(&FilterExpr::parse("cofactor IN ('ZN', 'ATP')")?)?;
    assert_eq!(cofactor_in_bm.iter().collect::<Vec<u32>>(), vec![0, 1]);

    // 1. 1D PROSITE motif: `motif != "N-x-[ST]"` selects only FamB (seqs 3, 4)
    let deglyco = service.evaluate_filter_expr(&FilterExpr::parse("motif != 'N-x-[ST]'")?)?;
    assert_eq!(deglyco.iter().collect::<Vec<_>>(), vec![3, 4]);

    let anchored = service.evaluate_filter_expr(&FilterExpr::parse(
        "motif = 'A-C-D-E-F-G-H-I' AND motif != 'N-x-[ST]'",
    )?)?;
    assert_eq!(anchored.iter().collect::<Vec<_>>(), vec![3]);

    // Verify `cys = 0` + `motif` on non-centroid member B2 (seq 4 has cys=0, while centroid B1 has cys=1)
    // and verify `only_centroids` Syncmer-anchored motif evaluation (`INV-NO-SILENT-CENTROID-FALLBACK`).
    let cys_zero_bm = service.evaluate_filter_expr(&FilterExpr::parse("cys = 0")?)?;
    assert_eq!(cys_zero_bm.iter().collect::<Vec<_>>(), vec![4]);
    let fused_cys_zero_deglyco =
        service.evaluate_filter_expr(&FilterExpr::parse("cys = 0 AND motif != 'N-x-[ST]'")?)?;
    assert_eq!(fused_cys_zero_deglyco, &cys_zero_bm & &deglyco);
    assert_eq!(fused_cys_zero_deglyco.iter().collect::<Vec<_>>(), vec![4]);

    let centroid_anchored = service.evaluate_filter_expr(&FilterExpr::parse(
        "is_centroid = true AND motif = 'A-C-D-E-F-G-H-I-K-L-M-A-Q-R-A-P-V-V-L-L' AND motif != 'N-x-[ST]'",
    )?)?;
    assert_eq!(centroid_anchored.iter().collect::<Vec<_>>(), vec![3]);
    let fused_len_biophys_motif = service.evaluate_filter_expr(&FilterExpr::parse(
        "motif != 'N-x-[ST]' AND cys = 0 AND gravy < 2.0 AND len = 18..22",
    )?)?;
    assert_eq!(fused_len_biophys_motif.iter().collect::<Vec<_>>(), vec![4]);

    // 2. Exact member C-terminal residue (`V-W-F` only in seq 2, `P-V-V-W-Y` in seqs 0, 1 pushes min_pro=1, min_trp_tyr=2)
    let exact_vwf = service.evaluate_filter_expr(&FilterExpr::parse("motif = 'V-W-F'")?)?;
    assert_eq!(exact_vwf.iter().collect::<Vec<_>>(), vec![2]);
    let exact_pvvwy =
        service.evaluate_filter_expr(&FilterExpr::parse("motif = 'C-x(13)-P-V-V-W-Y'")?)?;
    assert_eq!(exact_pvvwy.iter().collect::<Vec<_>>(), vec![0, 1]);

    // 3. MW and Aliphatic Index in WHERE and BiophysicsSummaryDto
    let b_ai = service.filter_metadata_with_summary(&MetadataFilterSpec::parse_where(Some(
        "aliphatic_index >= 80.0 AND mw = 1500..3000",
    ))?)?;
    assert_eq!(b_ai.bitmap.iter().collect::<Vec<_>>(), vec![3, 4]);
    assert!(b_ai.summary.records[0].biophysics.mw_da > 2000.0);
    assert!(b_ai.summary.records[0].biophysics.aliphatic_index >= 80.0);

    // 4. 3Di structural motif (`motif_3di = "D-E-F"` matches chain 1 -> seq 3 by accession)
    let m3di = service.evaluate_filter_expr(&FilterExpr::parse("motif_3di = 'D-E-F'")?)?;
    assert_eq!(m3di.iter().collect::<Vec<_>>(), vec![3]);

    // 5. Multi-state hinge predicates (`hinge_residues` & `hinge_rmsd`, `INV-P3D-HINGE-NULL-PARITY-7`):
    // Chain 0 (seq 0 & seq 1 via SeqHash64) has 2 conformations with active hinge residues > 0 and RMSD > 0.
    // Chain 1 (seq 3) has only 1 conformation -> NULL (excluded from positive `= 0`, matched by `!= 0.0`).
    let hinge_active = service.evaluate_filter_expr(&FilterExpr::parse(
        "hinge_residues >= 1 AND hinge_rmsd > 0.05",
    )?)?;
    assert_eq!(hinge_active.iter().collect::<Vec<_>>(), vec![0, 1]);

    let hinge_zero = service.evaluate_filter_expr(&FilterExpr::parse(
        "has_3d = true AND hinge_residues = 0 AND hinge_rmsd = 0.0",
    )?)?;
    assert!(hinge_zero.is_empty());

    let hinge_null_neg = service.evaluate_filter_expr(&FilterExpr::parse(
        "has_3d = true AND conformations = 1 AND hinge_rmsd != 0.0",
    )?)?;
    assert_eq!(hinge_null_neg.iter().collect::<Vec<_>>(), vec![3]);

    Ok(())
}

#[test]
fn test_materialize_filtered_cluster_page_range_a_and_range_b_singletons() -> anyhow::Result<()> {
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID MultiFamA\n",
        "#=GF AC PF00101.1\n",
        "#=GS M1_HUMAN/1-12 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS M2_HUMAN/1-12 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS M3_MOUSE/1-12 DE Tax=Mus musculus TaxID=10090\n",
        "M1_HUMAN/1-12 ACDEFGHIKLMN\n",
        "M2_HUMAN/1-12 ACDEFGHIKLMN\n",
        "M3_MOUSE/1-12 ACDEFGHIKLMQ\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SingleFamB\n",
        "#=GF AC PF00102.1\n",
        "#=GS S1_HUMAN/1-10 DE Tax=Homo sapiens TaxID=9606\n",
        "S1_HUMAN/1-10 MNPQRSTVWY\n",
        "//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("cluster_page.pvault");
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(reader);

    let expr = FilterExpr::parse("tax_id = 9606")?;
    let bm = service.evaluate_filter_expr(&expr)?;
    assert_eq!(bm.len(), 3);

    let clusters_by_matched = service.materialize_filtered_cluster_page(
        &bm,
        0,
        10,
        FilterClusterSortOrder::MatchedMembersDesc,
    );
    assert_eq!(clusters_by_matched.len(), 2);
    assert_eq!(clusters_by_matched[0].cluster_id.get(), 0);
    assert_eq!(clusters_by_matched[0].matched_member_count, 2);
    assert_eq!(clusters_by_matched[0].member_count, 3);
    assert_eq!(clusters_by_matched[1].cluster_id.get(), 1);
    assert_eq!(clusters_by_matched[1].matched_member_count, 1);
    assert_eq!(clusters_by_matched[1].member_count, 1);

    let clusters_by_id =
        service.materialize_filtered_cluster_page(&bm, 1, 1, FilterClusterSortOrder::ClusterIdAsc);
    assert_eq!(clusters_by_id.len(), 1);
    assert_eq!(clusters_by_id[0].cluster_id.get(), 1);
    assert_eq!(clusters_by_id[0].centroid_accession, "S1_HUMAN/1-10");

    Ok(())
}

#[test]
fn test_exact_motif_candidate_budget_guard_and_len_soa_fusion() -> anyhow::Result<()> {
    use crate::dsl::FilterExpr;
    use crate::prosite::PrositePattern;
    use pvault_core::biophysics::eval_u16_range_mask64;
    use pvault_storage::config::{
        DEFAULT_MAX_EXACT_DELTA_CANDIDATES, DEFAULT_MAX_EXACT_SCAN_CANDIDATES,
    };

    // 1. Verify 64-wide u16 range mask helper across full 64-element and tail slices
    let lens: Vec<u16> = (50..130).collect();
    let mask64 = eval_u16_range_mask64(&lens[..64], 60, 75);
    assert_eq!(mask64.count_ones(), 16);
    for (bit, &len_val) in lens.iter().enumerate().take(64) {
        let in_range = ((mask64 >> bit) & 1) != 0;
        assert_eq!(in_range, (60..=75).contains(&len_val));
    }
    let tail_mask = eval_u16_range_mask64(&lens[64..], 114, 125);
    assert_eq!(tail_mask.count_ones(), 12);

    // 2. Verify fast-error candidate guard rejects oversized unanchored candidate sets
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID TestBudgetFam\n",
        "#=GF AC PF00099.1\n",
        "P99901/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "P99902/1-20 AADEFGHIKLMAPQRSAVWL\n",
        "//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("budget_test.pvault");
    writer.finish(&vault_path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(reader);
    let pat = PrositePattern::compile("N-x-[ST]")?;
    crate::dsl::eval::fused::motif_eval::enforce_exact_scan_candidate_budget(
        DEFAULT_MAX_EXACT_DELTA_CANDIDATES,
        DEFAULT_MAX_EXACT_DELTA_CANDIDATES,
    )
    .expect("exact delta boundary must be accepted");
    let err_delta = crate::dsl::eval::fused::motif_eval::enforce_exact_scan_candidate_budget(
        DEFAULT_MAX_EXACT_DELTA_CANDIDATES + 1,
        DEFAULT_MAX_EXACT_DELTA_CANDIDATES + 1,
    )
    .expect_err("oversized delta candidate set must fail fast");
    let msg_delta = err_delta.to_string();
    assert!(
        msg_delta.contains("exceeding the interactive exact-scan budget")
            && msg_delta.contains("is_centroid = true")
            && msg_delta.contains("even in default quantized mode")
            && !msg_delta.contains("use default float_precision = quantized"),
        "unexpected quantized error message: {msg_delta}"
    );
    let err_exact =
        crate::dsl::eval::fused::motif_eval::enforce_exact_scan_candidate_budget_with_limits_and_precision(
            DEFAULT_MAX_EXACT_DELTA_CANDIDATES + 1,
            DEFAULT_MAX_EXACT_DELTA_CANDIDATES + 1,
            DEFAULT_MAX_EXACT_SCAN_CANDIDATES,
            DEFAULT_MAX_EXACT_DELTA_CANDIDATES,
            crate::dsl::ast::FilterFloatPrecision::Exact,
        )
        .expect_err("oversized EXACT candidate set must fail fast");
    let msg_exact = err_exact.to_string();
    assert!(
        msg_exact.contains("PRECISION EXACT was requested")
            && msg_exact.contains("switch to default float_precision = quantized"),
        "unexpected EXACT error message: {msg_exact}"
    );
    crate::dsl::eval::fused::motif_eval::enforce_exact_scan_candidate_budget(
        DEFAULT_MAX_EXACT_SCAN_CANDIDATES,
        0,
    )
    .expect("up to DEFAULT_MAX_EXACT_SCAN_CANDIDATES centroid/singleton candidates must be accepted when delta_cands == 0");
    let err_total = crate::dsl::eval::fused::motif_eval::enforce_exact_scan_candidate_budget(
        DEFAULT_MAX_EXACT_SCAN_CANDIDATES + 1,
        0,
    )
    .expect_err("oversized total candidate set must fail fast");
    assert!(
        err_total
            .to_string()
            .contains("exceeding the interactive exact-scan budget")
    );
    let _ = &pat;

    // 3. Verify fused seq_len_bounds + SoaBiophysView scan matches separate evaluation
    let separate_len = service.evaluate_filter_expr(&FilterExpr::parse("len = 4..30")?)?;
    let separate_biophys =
        service.evaluate_filter_expr(&FilterExpr::parse("cys >= 0 AND gravy < 5.0")?)?;
    let fused = service.evaluate_filter_expr(&FilterExpr::parse(
        "cys >= 0 AND gravy < 5.0 AND len = 4..30",
    )?)?;
    assert_eq!(fused, &separate_len & &separate_biophys);

    Ok(())
}

#[test]
fn test_rm79_motif_biophysics_and_swar_oracle_parity() -> anyhow::Result<()> {
    use crate::dsl::FilterExpr;
    use crate::prosite::PrositePattern;

    let rm79_sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID Rm79Fam1\n",
        "#=GF AC PF09901.1\n",
        "P90001/1-24 MIVLDAAKRRWWWWYYYYACDEFG\n",
        "P90002/1-24 MIVLEAARKKWWWWYYYYACDEFG\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID Rm79Fam2\n",
        "#=GF AC PF09902.1\n",
        "P90003/1-20 LIVFWAVILLIVFWAVILLI\n",
        "P90004/1-20 WWWWWAVILWWWWWAVILWW\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID Rm79Fam3\n",
        "#=GF AC PF09903.1\n",
        "P90005 MAAAAAAAAKRR\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID Rm79Fam4\n",
        "#=GF AC PF09904.1\n",
        "P90006_SLICE/2-13 MAAAAAAAAKRR\n",
        "//\n",
    );
    let mut rm79_writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(rm79_sto.as_bytes()), |mut c| {
        for m in &mut c.members {
            if !m.accession.contains('/') {
                m.termini = pvault_core::types::SequenceTermini::BOTH_INTACT;
            }
        }
        rm79_writer.add_cluster(c)
    })?;
    let tmp = tempfile::tempdir()?;
    let rm79_path = tmp.path().join("rm79_parity.pvault");
    rm79_writer.finish(&rm79_path)?;
    let rm79_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&rm79_path)?)?);
    let rm79_service = VaultService::new(Arc::clone(&rm79_reader));
    let num_seqs = rm79_reader.metadata().num_seqs();

    for motif_raw in [
        "[LIVM]-x(2)-[DE]-x(3)-[RK]",
        "[LIVMFW](4)-[AVIL](3)-[LIVMFW](5)-[AVIL](3)-[LIVMFW](4)",
        "<M-x(8,10)-[RK](2)>",
        "W(4)-Y(4)",
        "[DE]-x-[RK]",
    ] {
        let pat = PrositePattern::compile(motif_raw)?;
        let mut oracle_bm = roaring::RoaringBitmap::new();
        for raw_id in 0..num_seqs {
            let sid = pvault_core::types::SeqId::new(raw_id).unwrap();
            let residues = rm79_reader.decode_sequence(sid)?;
            let termini = rm79_reader.seq_termini_at(sid);
            if pat.is_match(pvault_core::types::PolypeptideSlice::with_termini(
                &residues, termini,
            )) {
                oracle_bm.insert(raw_id);
            }
        }
        let dsl_str = format!("motif = '{motif_raw}'");
        let actual_bm = rm79_service.evaluate_filter_expr(&FilterExpr::parse(&dsl_str)?)?;
        assert_eq!(
            actual_bm, oracle_bm,
            "RM-79 motif bitmap mismatch against brute-force oracle for {motif_raw}"
        );
    }

    Ok(())
}

#[test]
fn test_companion_pvtax_clade_predicates_and_superkingdom_summary() -> anyhow::Result<()> {
    use pvault_core::types::ProvenancePreset;
    use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxonomyInputSource};

    let tmp = tempfile::tempdir()?;
    let taxdump_dir = tmp.path().join("taxdump");
    std::fs::create_dir_all(&taxdump_dir)?;
    std::fs::write(
        taxdump_dir.join("nodes.dmp"),
        "1\t|\t1\t|\tno rank\t|\n\
         2\t|\t1\t|\tsuperkingdom\t|\n\
         562\t|\t2\t|\tspecies\t|\n\
         83333\t|\t562\t|\tstrain\t|\n\
         2759\t|\t1\t|\tsuperkingdom\t|\n\
         40674\t|\t2759\t|\tclass\t|\n\
         9606\t|\t40674\t|\tspecies\t|\n\
         10090\t|\t40674\t|\tspecies\t|\n",
    )?;
    std::fs::write(
        taxdump_dir.join("names.dmp"),
        "1\t|\troot\t|\t\t|\tscientific name\t|\n\
         2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
         562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n\
         83333\t|\tEscherichia coli K-12\t|\t\t|\tscientific name\t|\n\
         2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
         40674\t|\tMammalia\t|\t\t|\tscientific name\t|\n\
         9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n\
         10090\t|\tMus musculus\t|\t\t|\tscientific name\t|\n",
    )?;

    let pvtax_path = tmp.path().join("tax.pvtax");
    let source = TaxonomyInputSource::detect(&taxdump_dir)?;
    TaxPvtaxBuilder::build_to_file(&source, &pvtax_path, "2026_01")?;

    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID CladeFam\n",
        "#=GF AC PF00123.1\n",
        "#=GS SEQ_HUMAN DE Human TaxID=9606\n",
        "#=GS SEQ_MOUSE DE Mouse TaxID=10090\n",
        "#=GS SEQ_ECOLI DE EcoliK12 TaxID=83333\n",
        "SEQ_HUMAN ACDEFGHIKLMNPQRSTVWY\n",
        "SEQ_MOUSE ACDEFGHIKLMNPQRSTVWF\n",
        "SEQ_ECOLI ACDEFGHIKLMNPQRSTVWA\n",
        "//\n",
    );
    let pvault_path = tmp.path().join("clade_test.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(tmp.path());
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&pvault_path)?;

    // VaultReader::open auto-discovers `tax.pvtax` in `tmp.path()`
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);
    let service = VaultService::new(reader);

    let overview = service.vault_overview();
    let tax_prov = overview
        .companion_taxonomy_provenance
        .expect("companion tax.pvtax provenance must be present");
    assert_eq!(tax_prov.preset, ProvenancePreset::NcbiTaxonomy);
    assert_eq!(tax_prov.release_version, "2026_01");

    // `clade = 'Mammalia'` and `clade = 40674` match seq 0 (9606) and seq 1 (10090)
    let mam_by_name = service.filter_metadata_with_summary(&MetadataFilterSpec::parse_where(
        Some("clade = 'Mammalia'"),
    )?)?;
    assert_eq!(mam_by_name.bitmap.iter().collect::<Vec<_>>(), vec![0, 1]);
    let mam_by_id = service
        .filter_metadata_with_summary(&MetadataFilterSpec::parse_where(Some("clade = 40674"))?)?;
    assert_eq!(mam_by_id.bitmap, mam_by_name.bitmap);

    // `clade = 'Bacteria'` matches seq 2 (83333 E. coli K-12)
    let bac = service.filter_metadata_with_summary(&MetadataFilterSpec::parse_where(Some(
        "clade = 'Bacteria'",
    ))?)?;
    assert_eq!(bac.bitmap.iter().collect::<Vec<_>>(), vec![2]);

    // Unconstrained filter summary reports `top_superkingdoms` (Eukaryota: 2, Bacteria: 1) when histograms requested
    let all_rep = service.filter_metadata_with_summary(
        &MetadataFilterSpec::parse_where(None)?.with_page(
            FilterPageRequest::default()
                .with_histograms(crate::dsl::FilterHistogramPolicy::IncludeHistograms),
        ),
    )?;
    assert_eq!(all_rep.summary.top_superkingdoms.len(), 2);
    assert_eq!(all_rep.summary.top_superkingdoms[0].tax_id.get(), 2759);
    assert_eq!(
        all_rep.summary.top_superkingdoms[0].taxon_label,
        "Eukaryota"
    );
    assert_eq!(all_rep.summary.top_superkingdoms[0].count, 2);
    assert_eq!(all_rep.summary.top_superkingdoms[1].tax_id.get(), 2);
    assert_eq!(all_rep.summary.top_superkingdoms[1].taxon_label, "Bacteria");
    assert_eq!(all_rep.summary.top_superkingdoms[1].count, 1);

    Ok(())
}

#[test]
fn test_centroid_subset_cluster_count_fastpath_and_non_run_bitmaps() -> anyhow::Result<()> {
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamA\n",
        "#=GF AC PF00001.1\n",
        "A1_HUMAN/1-12  ACDEFGHIKLMN\n",
        "A2_HUMAN/1-12  ACDEFGHIKLMP\n",
        "A3_MOUSE/1-12  ACDEFGHIKLMQ\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamB\n",
        "#=GF AC PF00002.1\n",
        "B1_HUMAN/1-12  WVPQRSTVWYAC\n",
        "B2_ECOLI/1-12  WVPQRSTVWYAD\n",
        "//\n",
    );

    let tmp = tempfile::tempdir()?;
    let pvault_path = tmp.path().join("centroid_fastpath.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&pvault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);
    let service = VaultService::new(Arc::clone(&reader));

    let centroid_spec = MetadataFilterSpec::parse_where(Some("is_centroid = true AND len >= 10"))?;
    assert!(centroid_spec.expr.is_centroid_subset());
    let centroid_rep = service.filter_metadata_with_summary(&centroid_spec)?;
    assert_eq!(centroid_rep.summary.matched_seq_count, 2);
    assert_eq!(
        centroid_rep.summary.matched_cluster_count,
        reader.count_clusters_for_bitmap(&centroid_rep.bitmap)
    );
    assert!(!centroid_rep.bitmap.clone().remove_run_compression());

    let motif_centroid_spec =
        MetadataFilterSpec::parse_where(Some("is_centroid = true AND motif = 'A-C-D'"))?;
    assert!(motif_centroid_spec.expr.is_centroid_subset());
    let motif_rep = service.filter_metadata_with_summary(&motif_centroid_spec)?;
    assert_eq!(motif_rep.summary.matched_seq_count, 1);
    assert_eq!(motif_rep.summary.matched_cluster_count, 1);

    let non_centroid_spec = MetadataFilterSpec::parse_where(Some("len >= 10"))?;
    assert!(!non_centroid_spec.expr.is_centroid_subset());
    let all_rep = service.filter_metadata_with_summary(&non_centroid_spec)?;
    assert_eq!(all_rep.summary.matched_seq_count, 5);
    assert_eq!(all_rep.summary.matched_cluster_count, 2);
    assert!(!all_rep.bitmap.clone().remove_run_compression());

    Ok(())
}

fn assert_precomputed_biophys_cluster_counts<S: pvault_storage::backend::VaultStorage>(
    service: &VaultService<S>,
    reader: &VaultReader<S>,
) -> anyhow::Result<()> {
    for biophys_q in [
        "pi <= 5.5 AND charge < -1.0 AND gravy < -0.2",
        "pi <= 10.0 AND charge < 10.0 AND gravy < 5.0",
        "pi <= 10.0",
        "pro >= 1 AND a280_01pct = 0.0..5.0 AND fcr = 0.0..1.0 AND max_hydro_19 <= 4.5",
    ] {
        let spec = MetadataFilterSpec::parse_where(Some(biophys_q))?;
        let (bm, cnt_src) = service.evaluate_filter_expr_with_cluster_count(&spec.expr)?;
        let expected_clusters = reader.count_clusters_for_bitmap(&bm);
        assert_eq!(
            cnt_src,
            crate::dsl::ClusterCountSource::Precomputed(expected_clusters),
            "Expected Precomputed({expected_clusters}) for pure biophysics query {biophys_q:?}"
        );
        let rep = service.filter_metadata_with_summary(&spec)?;
        assert_eq!(rep.summary.matched_cluster_count, expected_clusters);
    }
    Ok(())
}

#[test]
fn test_high_cardinality_cluster_size_singleton_pruning_and_precomputed_cluster_count()
-> anyhow::Result<()> {
    use crate::reader::SingletonScanPolicy;
    use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxonomyInputSource};

    let tmp = tempfile::tempdir()?;
    let taxdump_dir = tmp.path().join("taxdump");
    std::fs::create_dir_all(&taxdump_dir)?;
    std::fs::write(
        taxdump_dir.join("nodes.dmp"),
        "1\t|\t1\t|\tno rank\t|\n2\t|\t1\t|\tsuperkingdom\t|\n562\t|\t2\t|\tspecies\t|\n\
         2759\t|\t1\t|\tsuperkingdom\t|\n9606\t|\t2759\t|\tspecies\t|\n10090\t|\t2759\t|\tspecies\t|\n",
    )?;
    std::fs::write(
        taxdump_dir.join("names.dmp"),
        "1\t|\troot\t|\t\t|\tscientific name\t|\n2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
         562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
         9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n10090\t|\tMus musculus\t|\t\t|\tscientific name\t|\n",
    )?;
    TaxPvtaxBuilder::build_to_file(
        &TaxonomyInputSource::detect(&taxdump_dir)?,
        &tmp.path().join("tax.pvtax"),
        "2026_01",
    )?;

    let sto = "# STOCKHOLM 1.0\n#=GF ID FamFive\n#=GF AC PF00010.1\n\
        #=GS F1 DE TaxID=9606\n#=GS F2 DE TaxID=9606\n#=GS F3 DE TaxID=9606\n#=GS F4 DE TaxID=10090\n#=GS F5 DE TaxID=562\n\
        F1 ACDEFGHIKLMN\nF2 ACDEFGHIKLMP\nF3 ACDEFGHIKLMQ\nF4 ACDEFGHIKLMR\nF5 ACDEFGHIKLMS\n//\n\
        # STOCKHOLM 1.0\n#=GF ID FamTwo\n#=GF AC PF00020.1\n#=GS T1 DE TaxID=9606\n#=GS T2 DE TaxID=562\n\
        T1 WVPQRSTVWYAC\nT2 WVPQRSTVWYAD\n//\n\
        # STOCKHOLM 1.0\n#=GF ID SingOne\n#=GF AC PF00030.1\n#=GS S1 DE TaxID=10090\nS1 MNPQRSTVWYAC\n//\n\
        # STOCKHOLM 1.0\n#=GF ID SingTwo\n#=GF AC PF00040.1\n#=GS S2 DE TaxID=562\nS2 HIKLMNPQRSTV\n//\n";

    let pvault_path = tmp.path().join("cluster_opt.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic).with_spool_dir(tmp.path());
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&pvault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvault_path)?)?);
    assert_eq!(reader.index_view().header().num_clusters, 4);
    assert_eq!(reader.index_view().header().num_multi_clusters, 2);

    let out_inc = reader.filter_by_cluster_predicate_with_policy_opt(
        None,
        SingletonScanPolicy::IncludeSingletons,
        |_cid, cmeta| cmeta.member_count >= 2,
    );
    let out_skip = reader.filter_by_cluster_predicate_with_policy_opt(
        None,
        SingletonScanPolicy::SkipSingletons,
        |_cid, cmeta| cmeta.member_count >= 2,
    );
    assert_eq!(out_skip.bitmap, out_inc.bitmap);
    assert_eq!(out_skip.matched_cluster_count, 2);
    assert_eq!(
        out_skip.matched_cluster_count,
        reader.count_clusters_for_bitmap(&out_skip.bitmap)
    );

    let service = VaultService::new(Arc::clone(&reader));
    for (q, expected_seqs, expected_clusters) in [
        ("cluster_size >= 5", 5, 1),
        ("cluster_size >= 2", 7, 2),
        ("cluster_size = 1", 2, 2),
        ("cluster_size >= 2 AND pct_id >= 50", 7, 2),
    ] {
        let spec = MetadataFilterSpec::parse_where(Some(q))?;
        let (bm, cnt_src) = service.evaluate_filter_expr_with_cluster_count(&spec.expr)?;
        assert_eq!(
            cnt_src,
            crate::dsl::ClusterCountSource::Precomputed(expected_clusters),
            "Expected Precomputed({expected_clusters}) for query {q:?}"
        );
        let rep = service.filter_metadata_with_summary(&spec)?;
        assert_eq!(rep.bitmap, bm);
        assert_eq!(rep.summary.matched_seq_count, expected_seqs);
        assert_eq!(rep.summary.matched_cluster_count, expected_clusters);
        assert_eq!(
            rep.summary.matched_cluster_count,
            reader.count_clusters_for_bitmap(&rep.bitmap)
        );
        assert!(!rep.bitmap.clone().remove_run_compression());
    }

    assert_precomputed_biophys_cluster_counts(&service, &reader)?;
    assert_ge5_histogram_inclusion_and_skip(&service)?;
    Ok(())
}

fn assert_ge5_histogram_inclusion_and_skip(
    service: &VaultService<LocalMmapStorage>,
) -> anyhow::Result<()> {
    let ge5_rep = service.filter_metadata_with_summary(
        &MetadataFilterSpec::parse_where(Some("cluster_size >= 5"))?.with_page(
            FilterPageRequest::default()
                .with_histograms(crate::dsl::FilterHistogramPolicy::IncludeHistograms),
        ),
    )?;
    assert_eq!(ge5_rep.summary.top_superkingdoms.len(), 2);
    assert_eq!(ge5_rep.summary.top_superkingdoms[0].tax_id.get(), 2759);
    assert_eq!(ge5_rep.summary.top_superkingdoms[0].count, 4);
    assert_eq!(ge5_rep.summary.top_superkingdoms[1].tax_id.get(), 2);
    assert_eq!(ge5_rep.summary.top_superkingdoms[1].count, 1);

    // Default FilterHistogramPolicy::SkipHistograms skips length_bucket_histogram, top_tax_ids,
    // and top_superkingdoms while preserving matched_seq_count, matched_cluster_count, and records.
    let skip_spec = MetadataFilterSpec::parse_where(Some("cluster_size >= 5"))?
        .with_page(FilterPageRequest::new_interactive(0, Some(10)));
    let skip_rep = service.filter_metadata_with_summary(&skip_spec)?;
    assert_eq!(skip_rep.summary.matched_seq_count, 5);
    assert_eq!(skip_rep.summary.matched_cluster_count, 1);
    assert_eq!(skip_rep.summary.records.len(), 5);
    assert_eq!(
        skip_rep.summary.length_bucket_histogram,
        [0; pvault_core::types::LengthBucket::COUNT]
    );
    assert!(skip_rep.summary.top_tax_ids.is_empty());
    assert!(skip_rep.summary.top_superkingdoms.is_empty());
    Ok(())
}

/// Builds a deterministic synthetic multi-family Stockholm corpus with family-specific residue
/// biases (acidic, basic, hydrophobic, cysteine-rich, aromatic) and lengths spanning `20..=219`.
fn synthetic_skewed_stockholm(num_families: usize) -> String {
    use std::fmt::Write as _;
    const BIASES: [&[u8]; 6] = [
        b"ACDEFGHIKLMNPQRSTVWY",
        b"DDEEDEAGSTNQDE",
        b"KKRRKRAGSTNQKR",
        b"LLIIVVFFMAGLIV",
        b"CCCSAGTCNQCPCG",
        b"WWYYFFHAGSWYFH",
    ];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 33
    };
    let mut out = String::new();
    for fam in 0..num_families {
        let bias = BIASES[fam % BIASES.len()];
        let len = 20 + usize::try_from(next() % 200).unwrap();
        let members = 1 + usize::try_from(next() % 6).unwrap();
        let _ = writeln!(out, "# STOCKHOLM 1.0");
        let _ = writeln!(out, "#=GF ID SynFam{fam}");
        let _ = writeln!(out, "#=GF AC PF{:05}.1", 10_000 + fam);
        for m in 0..members {
            let seq: String = (0..len)
                .map(|_| char::from(bias[usize::try_from(next()).unwrap() % bias.len()]))
                .collect();
            let _ = writeln!(out, "S{fam}x{m}/1-{len} {seq}");
        }
        let _ = writeln!(out, "//");
    }
    out
}

/// `RM-95` bit-identity oracle: every conjunction evaluated through the histogram-driven planner
/// (empirical predicate reordering, selectivity-ordered zone plans, biophys-before-`seq_len` window
/// ordering, and broad Pass-0 bitmap deferral) must equal the intersection of its atoms evaluated
/// independently (`INV-HIST-PRED-ORDER-2`, `INV-HIST-LEN-VS-BIOPHYS-WINDOW-3`, `INV-HIST-CROSSOVER-4`).
#[test]
fn test_rm95_histogram_planner_conjunctions_match_independent_atom_oracle() -> anyhow::Result<()> {
    use crate::dsl::FilterExpr;

    let sto = synthetic_skewed_stockholm(240);
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("rm95_oracle.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let num_seqs = reader.metadata().num_seqs();
    assert!(num_seqs > 400, "synthetic corpus too small: {num_seqs}");
    let stats = reader.column_stats();
    assert!(stats.seq_len_cdf.sample_count() > 0);
    assert!(stats.cluster_size_cdf.sample_count() > 0);
    let service = VaultService::new(Arc::clone(&reader));

    let broad_seq_range = format!("seq_id = 0..{}", num_seqs * 9 / 10);
    let cases: Vec<Vec<String>> = vec![
        vec![
            "pi <= 6.0".into(),
            "charge < -1.0".into(),
            "gravy < -0.2".into(),
        ],
        vec!["len = 20..200".into(), "cys >= 4".into()],
        vec!["len = 150..170".into(), "pi = 4.0..9.0".into()],
        vec![
            "len = 30..120".into(),
            "cys = 0".into(),
            "gravy < 0.0".into(),
        ],
        vec![
            "is_centroid = true".into(),
            "gravy < 0.5".into(),
            "len = 20..100".into(),
        ],
        vec![
            "cluster_size >= 3".into(),
            "aromatic_pct >= 20".into(),
            "len = 40..220".into(),
        ],
        vec![
            broad_seq_range.clone(),
            "len = 205..219".into(),
            "cys >= 1".into(),
        ],
        vec![broad_seq_range, "cys >= 10".into(), "gravy > 1.0".into()],
    ];
    for atoms in &cases {
        let mut oracle: Option<roaring::RoaringBitmap> = None;
        for atom in atoms {
            let bm = service.evaluate_filter_expr(&FilterExpr::parse(atom)?)?;
            oracle = Some(match oracle {
                Some(acc) => acc & bm,
                None => bm,
            });
        }
        let oracle = oracle.unwrap_or_default();
        let conj = atoms.join(" AND ");
        let actual = service.evaluate_filter_expr(&FilterExpr::parse(&conj)?)?;
        assert_eq!(actual, oracle, "RM-95 planner result mismatch for `{conj}`");
    }
    Ok(())
}

fn build_rm81_multi_domain_vault()
-> anyhow::Result<(tempfile::TempDir, Arc<VaultReader<LocalMmapStorage>>)> {
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID SH2\n",
        "#=GF AC PF00017.28\n",
        "P00519_HUMAN/120-200 ACDEFGHIKLMNPQRSTVWY\n",
        "P12931_HUMAN/151-248 ACDEFGHIKLMNPQRSTVWF\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SH3_1\n",
        "#=GF AC PF00018.32\n",
        "P00519_HUMAN/215-275 MNPQRSTVWYACDEFGHIKL\n",
        "P12931_HUMAN/84-145  MNPQRSTVWYACDEFGHIKM\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID Pkinase\n",
        "#=GF AC PF00069.29\n",
        "P00519_HUMAN/290-540 HIKLMNPQRSTVWYACDEFG\n",
        "P12931_HUMAN/270-520 HIKLMNPQRSTVWYACDEFH\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID WD40\n",
        "#=GF AC PF00400.36\n",
        "Q13547_HUMAN/10-49   WVPQRSTVWYACDEFGHIKL\n",
        "Q13547_HUMAN/55-94   WVPQRSTVWYACDEFGHIKM\n",
        "//\n",
    );

    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("rm81_arch.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    Ok((tmp, reader))
}

#[test]
fn test_rm81_pdom_protein_csr_and_domain_arch_dsl() -> anyhow::Result<()> {
    let (_tmp, reader) = build_rm81_multi_domain_vault()?;
    let dom = reader
        .domain_sidecar()
        .expect("Expected .pdom sidecar for domain-sliced Stockholm clusters");
    assert!(
        dom.has_protein_csr(),
        "Expected PDOM_FLAG_PROTEIN_CSR in .pdom"
    );
    assert_eq!(dom.num_proteins(), 3);

    // P12931_HUMAN has SH3 (84-145) before SH2 (151-248) before Pkinase (270-520)
    let src_sh2_sid = reader
        .metadata()
        .lookup_accession("P12931_HUMAN/151-248")
        .unwrap();
    let src_sh3_sid = reader
        .metadata()
        .lookup_accession("P12931_HUMAN/84-145")
        .unwrap();
    let src_pk_sid = reader
        .metadata()
        .lookup_accession("P12931_HUMAN/270-520")
        .unwrap();
    let src_pid = dom.protein_id_for_seq(src_sh2_sid).unwrap();
    assert_eq!(
        dom.protein_loci(src_pid)
            .iter()
            .map(|l| l.rep_seq_id)
            .collect::<Vec<_>>(),
        vec![src_sh3_sid.get(), src_sh2_sid.get(), src_pk_sid.get()],
        "Expected N-to-C env_start sorting in protein_loci"
    );

    let abl_sh2_sid = reader
        .metadata()
        .lookup_accession("P00519_HUMAN/120-200")
        .unwrap();
    let abl_sh3_sid = reader
        .metadata()
        .lookup_accession("P00519_HUMAN/215-275")
        .unwrap();
    let abl_pk_sid = reader
        .metadata()
        .lookup_accession("P00519_HUMAN/290-540")
        .unwrap();

    let service = VaultService::new(Arc::clone(&reader));

    // 1. Exact accession & short-name architecture match on P00519_HUMAN (SH2 -> SH3_1 -> Pkinase)
    for q in [
        "arch = 'PF00017~PF00018~PF00069'",
        "arch = 'SH2~SH3_1~Pkinase'",
        "arch = 'SH2->SH3_1->Pkinase'",
    ] {
        let bm = service.evaluate_filter_expr(&FilterExpr::parse(q)?)?;
        let mut expected = vec![abl_sh2_sid.get(), abl_sh3_sid.get(), abl_pk_sid.get()];
        expected.sort_unstable();
        assert_eq!(
            bm.iter().collect::<Vec<_>>(),
            expected,
            "Mismatch for `{q}`"
        );
    }

    // 2. Intersection with `AND family = 'PF00017'` isolates the SH2 domain within that architecture
    let sh2_only = service.evaluate_filter_expr(&FilterExpr::parse(
        "arch = 'SH2~SH3_1~Pkinase' AND family = 'PF00017'",
    )?)?;
    assert_eq!(sh2_only.iter().collect::<Vec<_>>(), vec![abl_sh2_sid.get()]);

    // 3. Quantified wildcard gap `SH3_1~*{1}~Pkinase` uniquely matches P12931_HUMAN (SH3_1 -> SH2 -> Pkinase),
    // while unquantified `SH3_1~*~Pkinase` matches both P12931_HUMAN and P00519_HUMAN's (SH3_1 -> Pkinase) suffix.
    let wildcard_one_bm =
        service.evaluate_filter_expr(&FilterExpr::parse("arch = 'SH3_1~*{1}~Pkinase'")?)?;
    let mut expected_wc_one = vec![src_sh3_sid.get(), src_sh2_sid.get(), src_pk_sid.get()];
    expected_wc_one.sort_unstable();
    assert_eq!(wildcard_one_bm.iter().collect::<Vec<_>>(), expected_wc_one);

    let wildcard_any_bm =
        service.evaluate_filter_expr(&FilterExpr::parse("arch = 'SH3_1~*~Pkinase'")?)?;
    // Protein-scoped `arch` emission (`INV-ARCH-PROTEIN-SCOPED-7`) returns ALL active domains of
    // both matching proteins (`P00519_HUMAN` and `P12931_HUMAN`).
    let mut expected_wc_any = vec![
        abl_sh2_sid.get(),
        abl_sh3_sid.get(),
        abl_pk_sid.get(),
        src_sh3_sid.get(),
        src_sh2_sid.get(),
        src_pk_sid.get(),
    ];
    expected_wc_any.sort_unstable();
    assert_eq!(wildcard_any_bm.iter().collect::<Vec<_>>(), expected_wc_any);

    // 4. Repetition quantifier `WD40{2}` and `PF00400{2,3}` match Q13547_HUMAN
    let wd_bm = service.evaluate_filter_expr(&FilterExpr::parse("arch = 'WD40{2}'")?)?;
    assert_eq!(wd_bm.len(), 2);
    let wd_range_bm = service.evaluate_filter_expr(&FilterExpr::parse("arch = 'PF00400{2,3}'")?)?;
    assert_eq!(wd_range_bm, wd_bm);

    // 5. Linker gap bounds: P00519_HUMAN SH2 (120..200) -> SH3_1 (215..275) has linker gap = 215 - 200 - 1 = 14 aa
    // Protein-scoped emission yields all 3 domain slices of P00519_HUMAN.
    let gap_ok =
        service.evaluate_filter_expr(&FilterExpr::parse("arch = 'SH2-[10..20]->SH3_1'")?)?;
    assert_eq!(gap_ok.len(), 3);
    let gap_miss =
        service.evaluate_filter_expr(&FilterExpr::parse("arch = 'SH2-[30..60]->SH3_1'")?)?;
    assert!(gap_miss.is_empty());

    Ok(())
}

struct Rm80TestCorpus {
    _tmp: tempfile::TempDir,
    service: VaultService<LocalMmapStorage>,
    decoded_seqs: Vec<(Vec<Residue>, pvault_core::types::SequenceTermini)>,
}

fn build_rm80_test_corpus() -> anyhow::Result<Rm80TestCorpus> {
    use pvault_core::types::SequenceTermini;

    let mut sto = synthetic_skewed_stockholm(80);
    // Append short-chain clusters (L = 16 <= W = 24) to exercise the L <= W opposite-terminus
    // piecewise bound in `push_terminal_window_soa_bounds` (`INV-TERMINAL-SOA-SOUNDNESS`):
    // - SHORT_POS (16 aa): 3 R/K + 1 D -> net charge ~ +1.80 (in [1.7, 2.0]).
    // - SHORT_NEG (16 aa): 3 D/E + 1 K -> net charge ~ -2.20 (in [-2.3, -2.0]).
    sto.push_str(concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID SHORT_POS\n",
        "#=GF AC PF99901.1\n",
        "#=GS SPOS/1-16 DE Tax=Homo sapiens TaxID=9606\n",
        "SPOS/1-16 ARKDAAAAAAAAAAAA\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SHORT_NEG\n",
        "#=GF AC PF99902.1\n",
        "#=GS SNEG/1-16 DE Tax=Homo sapiens TaxID=9606\n",
        "SNEG/1-16 ADEKAAAAAAAAAAAA\n",
        "//\n",
    ));
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("rm80_terminal.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    let mut c_idx = 0usize;
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
        for (m_idx, m) in c.members.iter_mut().enumerate() {
            m.termini = if m.accession.starts_with("SPOS") || m.accession.starts_with("SNEG") {
                SequenceTermini::BOTH_INTACT
            } else {
                match (c_idx + m_idx) % 8 {
                    5 => SequenceTermini::INTACT_N,
                    6 => SequenceTermini::INTACT_C,
                    7 => SequenceTermini::NONE,
                    _ => SequenceTermini::BOTH_INTACT,
                }
            };
        }
        c_idx += 1;
        writer.add_cluster(c)
    })?;
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let num_seqs = reader.metadata().num_seqs();
    let service = VaultService::new(Arc::clone(&reader));

    let mut decoded_seqs = Vec::with_capacity(num_seqs as usize);
    for raw_id in 0..num_seqs {
        let sid = pvault_core::types::SeqId::new(raw_id).unwrap();
        decoded_seqs.push((reader.decode_sequence(sid)?, reader.seq_termini_at(sid)));
    }
    Ok(Rm80TestCorpus {
        _tmp: tmp,
        service,
        decoded_seqs,
    })
}

#[test]
fn test_rm80_terminal_biophysics_predicates_and_soa_prefilter_parity() -> anyhow::Result<()> {
    use crate::dsl::FilterExpr;
    use pvault_core::biophysics::{
        TerminalMetricKind, TerminusKind, eval_terminal_biophysics_residues,
    };

    let Rm80TestCorpus {
        _tmp,
        service,
        decoded_seqs,
    } = build_rm80_test_corpus()?;
    let inf = f32::INFINITY;
    let ninf = f32::NEG_INFINITY;
    let nt = TerminusKind::NTerm;
    let ct = TerminusKind::CTerm;
    let gr = TerminalMetricKind::Gravy;
    let ch = TerminalMetricKind::NetChargePh74;
    let queries = [
        ("n_term_gravy >= 1.2", nt, gr, 24u8, 1.2f32, inf, None),
        ("c_term_gravy(16) <= -1.0", ct, gr, 16, ninf, -1.0, None),
        ("n_term_charge(20) >= 3.0", nt, ch, 20, 3.0, inf, None),
        ("c_term_charge(12) <= -3.0", ct, ch, 12, ninf, -3.0, None),
        (
            "len <= 90 AND n_term_gravy(16) >= 1.5",
            nt,
            gr,
            16,
            1.5,
            inf,
            Some(90u16),
        ),
        (
            "len <= 80 AND c_term_charge(16) <= -4.0",
            ct,
            ch,
            16,
            ninf,
            -4.0,
            Some(80),
        ),
        (
            "len <= 24 AND c_term_charge(24) >= 1.75",
            ct,
            ch,
            24,
            1.75,
            inf,
            Some(24),
        ),
        (
            "len <= 24 AND n_term_charge(24) <= -2.15",
            nt,
            ch,
            24,
            ninf,
            -2.15,
            Some(24),
        ),
        (
            "len <= 25 AND c_term_charge(24) >= 1.75",
            ct,
            ch,
            24,
            1.75,
            inf,
            Some(25),
        ),
        (
            "len <= 25 AND n_term_charge(24) <= -2.15",
            nt,
            ch,
            24,
            ninf,
            -2.15,
            Some(25),
        ),
    ];

    for (q, terminus, metric, win_len, min_v, max_v, max_len_opt) in queries {
        let mut oracle = roaring::RoaringBitmap::new();
        for (idx, (seq, termini)) in decoded_seqs.iter().enumerate() {
            if !terminus.is_intact_in(*termini) {
                continue;
            }
            if let Some(max_l) = max_len_opt
                && seq.len() > usize::from(max_l)
            {
                continue;
            }
            let m = eval_terminal_biophysics_residues(seq, terminus, win_len, *termini);
            let val = m.metric_value(metric);
            if val >= min_v - 1e-5 && val <= max_v + 1e-5 {
                oracle.insert(u32::try_from(idx).unwrap());
            }
        }
        let actual = service.evaluate_filter_expr(&FilterExpr::parse(q)?)?;
        assert_eq!(actual, oracle, "RM-80 oracle mismatch for `{q}`");
    }

    Ok(())
}

#[test]
fn test_lane2e_accession_prefix_deferred_description_and_candidate_arch_seeding()
-> anyhow::Result<()> {
    let (_tmp, reader) = build_rm81_multi_domain_vault()?;
    let service = VaultService::new(Arc::clone(&reader));

    // 1. Accession prefix (`accession ^= 'P00519'`) returns all 3 domains of P00519_HUMAN
    let p00519_bm = service.evaluate_filter_expr(&FilterExpr::parse("accession ^= 'P00519'")?)?;
    assert_eq!(p00519_bm.len(), 3);
    let not_p00519_bm =
        service.evaluate_filter_expr(&FilterExpr::parse("accession !^= 'P00519'")?)?;
    assert_eq!(not_p00519_bm.len(), 5);

    // 2. Candidate-seeded wildcard domain architecture (`accession ^= 'P00519' AND arch = '*{1}~*{1}~*{1}'`)
    let seeded_arch_bm = service.evaluate_filter_expr(&FilterExpr::parse(
        "accession ^= 'P00519' AND arch = '*{1}~*{1}~*{1}'",
    )?)?;
    assert_eq!(seeded_arch_bm, p00519_bm);

    // 3. Deferred cold description scan after 1D SIMD Pass 1 / Pass 2 / SoaBiophysView filters
    let sto_desc = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID CasFam\n",
        "#=GF AC PF90001.1\n",
        "#=GS UniRef100_P90001 DE CRISPR-associated endonuclease Cas9 TaxID=9606\n",
        "#=GS UniRef100_P90002 DE CRISPR-associated endonuclease fragment TaxID=9606\n",
        "UniRef100_P90001 ACDEFGHIKLMNPQRSTVWY\n",
        "UniRef100_P90002 ACDEFGHIKLMNPQRSTVWF\n",
        "//\n",
    );
    let tmp_d = tempfile::tempdir()?;
    let desc_vault = tmp_d.path().join("desc_defer.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_desc.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&desc_vault)?;
    let desc_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&desc_vault)?)?);
    let desc_service = VaultService::new(desc_reader);

    let uniref_prefix_bm = desc_service
        .evaluate_filter_expr(&FilterExpr::parse("accession ^= 'UniRef100_P90001'")?)?;
    assert_eq!(uniref_prefix_bm.len(), 1);
    let bare_prefix_bm =
        desc_service.evaluate_filter_expr(&FilterExpr::parse("accession ^= 'P9000'")?)?;
    assert_eq!(bare_prefix_bm.len(), 2);

    let fused_desc_simd = desc_service.evaluate_filter_expr(&FilterExpr::parse(
        "is_centroid = true AND len = 20 AND gravy < 0.0 AND description ~= 'endonuclease' AND description !~= 'fragment'",
    )?)?;
    assert_eq!(fused_desc_simd.len(), 1);
    assert!(fused_desc_simd.contains(0));

    // 4. Verify `is_centroid = true AND motif = ... AND description ~= ...` evaluates `is_centroid`
    //    and `accession ~= ...` deferral (`INV-ACC-CONTAINS-CAND-PRUNE` & `INV-MOTIF-BUDGET-CONFIG`).
    let centroid_motif_desc = desc_service.evaluate_filter_expr(&FilterExpr::parse(
        "is_centroid = true AND motif = 'C-D-E' AND description ~= 'Cas9' AND accession ~= 'P90001'",
    )?)?;
    assert_eq!(centroid_motif_desc.len(), 1);
    assert!(centroid_motif_desc.contains(0));

    crate::dsl::eval::fused::motif_eval::enforce_exact_scan_candidate_budget_with_limits(
        1024, 256, 1024, 256,
    )?;
    let custom_err =
        crate::dsl::eval::fused::motif_eval::enforce_exact_scan_candidate_budget_with_limits(
            1025, 256, 1024, 256,
        )
        .expect_err("custom total exact-scan candidate ceiling must fail fast");
    assert!(custom_err.to_string().contains("1024 total candidates"));

    Ok(())
}

#[test]
fn test_e6_e7_e8_e9_multi_column_sort_abs_pro_pct_and_arch_in() -> anyhow::Result<()> {
    let (_tmp, reader) = build_rm81_multi_domain_vault()?;
    let service = VaultService::new(Arc::clone(&reader));

    // E6: Multi-column `FilterSortChain` wire format vs SQL-style parity + duplicate metric rejection
    let chain_wire =
        FilterSortChain::parse_str("gravy_asc,len_asc,seq_id_asc").expect("valid wire chain");
    let chain_sql =
        FilterSortChain::parse_str("gravy ASC, len ASC, seq_id ASC").expect("valid SQL chain");
    assert_eq!(chain_wire.as_slice(), chain_sql.as_slice());
    assert!(
        FilterSortChain::parse_str("gravy_asc,gravy_desc").is_none(),
        "duplicate metric family must be rejected"
    );
    assert!(
        FilterSortChain::parse_str("gravy_asc,len_asc,pi_asc,charge_asc,mw_asc").is_none(),
        ">4 sort keys must be rejected"
    );

    let expr_all = FilterExpr::parse("len >= 10")?;
    let all_bm = service.evaluate_filter_expr(&expr_all)?;
    let page_wire = service.materialize_filter_page(
        &all_bm,
        FilterPageRequest::new_interactive(0, Some(8)).with_sort_chain(chain_wire),
    )?;
    let page_sql = service.materialize_filter_page(
        &all_bm,
        FilterPageRequest::new_interactive(0, Some(8)).with_sort_chain(chain_sql),
    )?;
    assert_eq!(page_wire.len(), 8);
    assert_eq!(
        page_wire.iter().map(|r| r.seq_id).collect::<Vec<_>>(),
        page_sql.iter().map(|r| r.seq_id).collect::<Vec<_>>()
    );

    // E7: `ABS(field - target) <= tol` sugar matches exact `BETWEEN` expansion
    let abs_pi = service.evaluate_filter_expr(&FilterExpr::parse("ABS(pi - 6.5) <= 2.0")?)?;
    let btw_pi = service.evaluate_filter_expr(&FilterExpr::parse("pi BETWEEN 4.5 AND 8.5")?)?;
    assert_eq!(abs_pi, btw_pi);

    let abs_gravy =
        service.evaluate_filter_expr(&FilterExpr::parse("ABS(gravy - -0.5) <= 0.6")?)?;
    let btw_gravy =
        service.evaluate_filter_expr(&FilterExpr::parse("gravy BETWEEN -1.1 AND 0.1")?)?;
    assert_eq!(abs_gravy, btw_gravy);

    let abs_len = service.evaluate_filter_expr(&FilterExpr::parse("ABS(len - 20) <= 2")?)?;
    let btw_len = service.evaluate_filter_expr(&FilterExpr::parse("len BETWEEN 18 AND 22")?)?;
    assert_eq!(abs_len, btw_len);

    // E8: `pro_pct` canonical field (`WVPQRSTVWYACDEFGHIKL` has 1 Pro in 20 aa = 5.0%)
    let pro_bm = service.evaluate_filter_expr(&FilterExpr::parse("pro_pct >= 5.0")?)?;
    assert_eq!(pro_bm.len(), 8);
    let pro_gt5 = service.evaluate_filter_expr(&FilterExpr::parse("pro_pct > 5.1")?)?;
    assert_eq!(pro_gt5.len(), 0);
    for sort_token in [
        "pro_pct_desc",
        "pro_pct_asc",
        "fcr_desc",
        "cys_pct_desc",
        "aromatic_pct_desc",
    ] {
        let chain = FilterSortChain::parse_str(sort_token).expect("valid E8 sort token");
        let page = service.materialize_filter_page(
            &all_bm,
            FilterPageRequest::new_interactive(0, Some(4)).with_sort_chain(chain),
        )?;
        assert_eq!(page.len(), 4);
    }

    // E9: `arch IN (...)` and `arch NOT IN (...)` set membership via `dom.pdom` (`INV-ARCH-PROTEIN-SCOPED-7`)
    let arch_in =
        service.evaluate_filter_expr(&FilterExpr::parse("arch IN ('PF00017', 'PF00400')")?)?;
    // Matching proteins: P00519_HUMAN (3 domains), P12931_HUMAN (3 domains), Q13547_HUMAN (2 domains) = 8 domain rows
    assert_eq!(arch_in.len(), 8);

    let arch_wd40_only =
        service.evaluate_filter_expr(&FilterExpr::parse("arch IN ('PF00400')")?)?;
    assert_eq!(arch_wd40_only.len(), 2);

    let arch_not_wd40 =
        service.evaluate_filter_expr(&FilterExpr::parse("arch NOT IN ('PF00400')")?)?;
    assert_eq!(arch_not_wd40.len(), 6);

    Ok(())
}

#[test]
fn test_multi_key_quantized_bucket_boundary_tie_retention_and_pagination() -> anyhow::Result<()> {
    // All 3 sequences fall in quantized bucket gravy_q == 146, but have distinct exact GRAVY
    // values (0.6391 < 0.6550 < 0.6591) and inverted lengths (23, 20, 22).
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID BucketTieA\n",
        "#=GF AC PF91001.1\n",
        "SEQ_A AAAAAAAAAAAGGGGGGGGGGGT\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID BucketTieB\n",
        "#=GF AC PF91002.1\n",
        "SEQ_B AAAAAAAAAAGGGGGGGGGY\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID BucketTieC\n",
        "#=GF AC PF91003.1\n",
        "SEQ_C AAAAAAAAAAAGGGGGGGGGGY\n",
        "//\n",
    );
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("bucket_tie.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(reader);

    let chain = FilterSortChain::parse_str("gravy_asc,len_asc").expect("valid chain");
    let all_bm = service.evaluate_filter_expr(&FilterExpr::All)?;
    // Exact mode resolves intra-bucket GRAVY differences (0.6391 < 0.6550 < 0.6591 -> [0, 1, 2]).
    let full_exact = service.materialize_filter_page(
        &all_bm,
        FilterPageRequest::new_interactive(0, Some(3))
            .with_sort_chain(chain)
            .with_float_precision(crate::dsl::FilterFloatPrecision::Exact),
    )?;
    let exact_ids: Vec<u32> = full_exact.iter().map(|r| r.seq_id.get()).collect();
    assert_eq!(exact_ids, vec![0, 1, 2]);
    for offset in 0..3u64 {
        let single = service.materialize_filter_page(
            &all_bm,
            FilterPageRequest::new_interactive(offset, Some(1))
                .with_sort_chain(chain)
                .with_float_precision(crate::dsl::FilterFloatPrecision::Exact),
        )?;
        assert_eq!(single.len(), 1);
        assert_eq!(
            single[0].seq_id.get(),
            exact_ids[usize::try_from(offset).unwrap()],
            "Exact pagination mismatch at offset={offset}"
        );
    }

    // Quantized mode treats all 3 as tied on `gravy_q == 146` and breaks ties via `len_asc`
    // (20 < 22 < 23 -> [1, 2, 0]) with strict monotonic pagination and zero reshuffling.
    let full_quant = service.materialize_filter_page(
        &all_bm,
        FilterPageRequest::new_interactive(0, Some(3)).with_sort_chain(chain),
    )?;
    let quant_ids: Vec<u32> = full_quant.iter().map(|r| r.seq_id.get()).collect();
    assert_eq!(quant_ids, vec![1, 2, 0]);
    for offset in 0..3u64 {
        let single = service.materialize_filter_page(
            &all_bm,
            FilterPageRequest::new_interactive(offset, Some(1)).with_sort_chain(chain),
        )?;
        assert_eq!(single.len(), 1);
        assert_eq!(
            single[0].seq_id.get(),
            quant_ids[usize::try_from(offset).unwrap()],
            "Quantized pagination mismatch at offset={offset}"
        );
    }

    Ok(())
}

#[test]
fn test_explain_tiny_probe_and_or_topk_exactness() -> anyhow::Result<()> {
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID OptA\n",
        "#=GF AC PF92001.1\n",
        "#=GS S1/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS S2/1-20 DE Tax=Mus musculus TaxID=10090\n",
        "S1/1-20 IIIIIIIIIIVVVVVVVVVV\n",
        "S2/1-20 DDDDDDDDDDEEEEEEEEEE\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID OptB\n",
        "#=GF AC PF92002.1\n",
        "#=GS S3/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS S4/1-20 DE Tax=Danio rerio TaxID=7955\n",
        "S3/1-20 AAAAAAAAAACCCCCCCCCC\n",
        "S4/1-20 KKKKKKKKKKRRRRRRRRRR\n",
        "//\n"
    );
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("opt_explain_topk.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(reader);

    // 1. Explain plan inspection across FusedAndPipeline & OrDisjunction
    let fused_spec =
        MetadataFilterSpec::parse_where(Some("tax_id = 9606 AND len >= 10 AND gravy > 0"))?;
    let explain = service.explain_filter_metadata(&fused_spec, None, None);
    assert_eq!(
        explain.top_level_strategy,
        crate::dsl::ExplainTopLevelStrategy::FusedAndPipeline
    );
    let fused_info = explain.fused_and.expect("fused_and explain");
    assert!(!fused_info.passes.pass0_tier0.is_empty());
    assert!(!fused_info.passes.pass2_3a_biophys_1d.is_empty());

    // 2. Tiny-candidate probe (<= 128) matches full scan
    let tiny_bm = service.filter_metadata(&fused_spec)?;
    assert_eq!(tiny_bm.iter().collect::<Vec<_>>(), vec![0, 2]);

    // 3. OR Top-K pushdown equivalence + deduplication across overlapping branches
    let or_expr =
        FilterExpr::parse("(tax_id = 9606 AND gravy > -1.0) OR (len = 20 AND gravy <= 5.0)")?;
    let page = FilterPageRequest::new_interactive(0, Some(2)).with_sort(FilterSortOrder::GravyDesc);
    let pushed_ids = service.select_sorted_page_raw_ids_for_expr(&or_expr, None, page)?;
    let union_bm = service.evaluate_filter_expr(&or_expr)?;
    let full_ids = service.select_sorted_page_raw_ids_with_expr(&union_bm, page, Some(&or_expr))?;
    assert_eq!(pushed_ids, full_ids);

    // 4. Out-of-order OR tie-breaking: Branch 1 (cheaper/tighter or earlier) matches raw_id=2,
    // Branch 2 matches raw_id=0 with identical GRAVY bucket -> raw_id=0 must still win SeqIdAsc tie-break!
    let tie_expr =
        FilterExpr::parse("(seq_id = 2 AND gravy >= -5.0) OR (seq_id = 0 AND gravy >= -5.0)")?;
    for lim in [1u16, 2] {
        let tie_page =
            FilterPageRequest::new_interactive(0, Some(lim)).with_sort(FilterSortOrder::GravyAsc);
        let pushed_tie = service.select_sorted_page_raw_ids_for_expr(&tie_expr, None, tie_page)?;
        let union_tie = service.evaluate_filter_expr(&tie_expr)?;
        let full_tie =
            service.select_sorted_page_raw_ids_with_expr(&union_tie, tie_page, Some(&tie_expr))?;
        assert_eq!(
            pushed_tie, full_tie,
            "OR tie-break parity failed for limit={lim}"
        );
    }

    Ok(())
}

#[test]
fn test_tier0_index_advisor_cardinalities_and_cold_explain() -> anyhow::Result<()> {
    // 1. All-reviewed vault with gene annotations: verify exact-0 short-circuiting & 0-based FamilyId(0)
    let sto_rev = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamZero\n",
        "#=GF AC PF93000.1\n",
        "#=GS sp|P00001|G1_HUMAN/1-20 DE SubName: Full=Alpha GN=TP53 PE=1 SV=1 TaxID=9606\n",
        "#=GS sp|P00002|G2_HUMAN/1-20 DE SubName: Full=Alpha GN=TP53 PE=1 SV=1 TaxID=9606\n",
        "#=GS sp|P00003|G3_HUMAN/1-20 DE SubName: Full=Alpha GN=BRCA1 PE=1 SV=1 TaxID=9606\n",
        "sp|P00001|G1_HUMAN/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "sp|P00002|G2_HUMAN/1-20 ACDEFGHIKLMNPQRSTVWF\n",
        "sp|P00003|G3_HUMAN/1-20 ACDEFGHIKLMNPQRSTVWL\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamOne\n",
        "#=GF AC PF93001.1\n",
        "#=GS sp|P00004|G4_MOUSE/1-20 DE SubName: Full=Beta GN=EGFR PE=2 SV=1 TaxID=10090\n",
        "sp|P00004|G4_MOUSE/1-20 VVVVVVVVVVLLLLLLLLLL\n",
        "//\n"
    );
    let tmp = tempfile::tempdir()?;
    let rev_path = tmp.path().join("advisor_rev.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_rev.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&rev_path)?;
    let rev_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&rev_path)?)?);
    let rev_svc = VaultService::new(Arc::clone(&rev_reader));

    // 0-based FamilyId(0) -> ClusterId(0) has exact member_count == 3; FamilyId(2) is out-of-bounds -> 0
    let fam0_plan = rev_svc.explain_filter_metadata(
        &MetadataFilterSpec::parse_where(Some("family_id = 0 AND len >= 10"))?,
        None,
        None,
    );
    let fam0_t0 = &fam0_plan.fused_and.as_ref().unwrap().passes.pass0_tier0;
    assert_eq!(fam0_t0[0].cardinality_hint, 3);

    let oob_plan = rev_svc.explain_filter_metadata(
        &MetadataFilterSpec::parse_where(Some("reviewed = true AND family_id = 2 AND len >= 10"))?,
        None,
        None,
    );
    let oob_t0 = &oob_plan.fused_and.as_ref().unwrap().passes.pass0_tier0;
    assert_eq!(
        oob_t0[0].cardinality_hint, 0,
        "out-of-bounds family_id = num_clusters must sort first with cardinality_hint == 0"
    );
    assert!(oob_t0[0].expr.contains("family_id"));

    // All 4 sequences are `sp|` reviewed -> `reviewed = false` has exact cardinality_hint == 0 and sorts before `tax_id = 9606`
    let unrev_plan = rev_svc.explain_filter_metadata(
        &MetadataFilterSpec::parse_where(Some("tax_id = 9606 AND reviewed = false AND len >= 10"))?,
        None,
        None,
    );
    let unrev_t0 = &unrev_plan.fused_and.as_ref().unwrap().passes.pass0_tier0;
    assert_eq!(unrev_t0[0].cardinality_hint, 0);
    assert!(unrev_t0[0].expr.contains("reviewed = false"));
    assert_eq!(
        rev_svc
            .filter_metadata(&MetadataFilterSpec::parse_where(Some(
                "tax_id = 9606 AND reviewed = false AND len >= 10"
            ))?)?
            .len(),
        0
    );

    // 2. IdentityClusterCentroid vault (`#=GF ID` equal to centroid accession -> Section 4 family_names is empty):
    // `family = '...'` must return a positive heuristic (> 0) without scanning acc_bucket_arena.
    let sto_ident = "# STOCKHOLM 1.0\n#=GF ID CENT_A/1-20\nCENT_A/1-20 ACDEFGHIKLMNPQRSTVWY\nMEM_A/1-20 ACDEFGHIKLMNPQRSTVWF\n//\n";
    let ident_path = tmp.path().join("advisor_ident.pvault");
    let mut w_ident = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_ident.as_bytes()), |c| {
        w_ident.add_cluster(c)
    })?;
    w_ident.finish(&ident_path)?;
    let ident_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&ident_path)?)?);
    assert_eq!(
        ident_reader.metadata().family_mapping_mode(),
        pvault_storage::metadata::FamilyMappingMode::IdentityClusterCentroid
    );
    let ident_svc = VaultService::new(ident_reader);
    let ident_plan = ident_svc.explain_filter_metadata(
        &MetadataFilterSpec::parse_where(Some("family = 'CENT_A/1-20' AND len >= 10"))?,
        None,
        None,
    );
    let ident_t0 = &ident_plan.fused_and.as_ref().unwrap().passes.pass0_tier0;
    assert!(
        ident_t0[0].cardinality_hint >= 1,
        "IdentityClusterCentroid family predicate must report positive heuristic cardinality"
    );

    Ok(())
}

fn build_large_p3d_schedule_fixture(
    dir: &std::path::Path,
) -> anyhow::Result<VaultService<LocalMmapStorage>> {
    use pvault_core::types::{CanonicalSpan0, CofactorCode, StructureSource};
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};

    let vault_path = dir.join("p3d_sched.pvault");
    let p3d_path = dir.join("p3d_sched.p3d");
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID SchedFam\n#=GF AC PF94001.1\n");
    for i in 0..40u32 {
        use std::fmt::Write as _;
        let seq = if i < 2 {
            "IIIIIIIIIIVVVVVVVVVV"
        } else {
            "ACDEFGHIKLMNPQRSTVWY"
        };
        let _ = writeln!(sto, "P{i:05}/1-20 {seq}");
    }
    sto.push_str("//\n");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let pvault_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let seq0_res = pvault_reader.decode_sequence(SeqId::new(0).unwrap())?;
    let ens0 = build_test_ensemble(&seq0_res, 0.0)?;
    let mut states_3di = extract_3di_sequence(&ens0.state0.reconstruct_full(&seq0_res)?);
    states_3di[0] = pvault_core::types::State3Di::S2;
    states_3di[1] = pvault_core::types::State3Di::S3;
    states_3di[2] = pvault_core::types::State3Di::S4;
    let span20 = CanonicalSpan0::from_raw(0, 20).unwrap();

    let mut p3d_writer = StructureVaultWriter::new();
    for i in 0..300u32 {
        let acc = if i < 40 {
            format!("P{i:05}")
        } else {
            format!("Q{i:05}")
        };
        let cofs = if i == 0 {
            vec![CofactorCode::from_ascii_trimmed("ZN").unwrap()]
        } else {
            Vec::new()
        };
        let cof_pos = if i == 0 { vec![0, 2] } else { Vec::new() };
        p3d_writer.add_chain(P3dChainInput {
            accession: acc,
            secondary_accession: None,
            description: "Chain".to_owned(),
            tax_id: TaxId::new(9606),
            residues: seq0_res.clone(),
            span: span20,
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 90,
            col1_worst_quality_q: 85,
            states_3di: states_3di.clone(),
            state0_frame: ens0.state0.clone(),
            variants: Vec::new(),
            bound_cofactors: cofs,
            cofactor_contact_positions: cof_pos,
        })?;
    }
    p3d_writer.finish(&p3d_path)?;

    let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    Ok(VaultService::new(pvault_reader).with_structure_vault(p3d_reader))
}

#[test]
fn test_or_broadest_first_and_p3d_bidirectional_schedule() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let cold_svc = build_large_p3d_schedule_fixture(tmp.path())?;

    // 1. Cold EXPLAIN must NOT trigger .p3djoin build (`INV-EXPLAIN-ZERO-SCAN`)
    assert!(cold_svc.prebuilt_p3d_join_bitmaps().is_none());
    let _cold_explain = cold_svc.explain_filter_metadata(
        &MetadataFilterSpec::parse_where(Some("cofactor = 'ZN' AND len >= 10"))?,
        None,
        None,
    );
    assert!(
        cold_svc.prebuilt_p3d_join_bitmaps().is_none(),
        "explain_filter_metadata must never trigger a cold .p3djoin build"
    );

    // Warm .p3djoin via a normal query and verify Fix 3 & Fix 4 schedules
    let zn_bm =
        cold_svc.evaluate_filter_expr(&FilterExpr::parse("cofactor = 'ZN' AND len >= 10")?)?;
    assert_eq!(zn_bm.len(), 1);
    let zn_sid = SeqId::new(zn_bm.min().unwrap()).unwrap();
    assert_eq!(
        cold_svc.reader().metadata().get_accession(zn_sid)?,
        "P00000/1-20"
    );
    assert!(cold_svc.prebuilt_p3d_join_bitmaps().is_some());

    // 2. Fix 4: Sharp .p3d (`cofactor = 'ZN'`: 1/300 chains) + broad 1D -> `HoistBeforePass12`
    let sharp_3d_plan = cold_svc.explain_filter_metadata(
        &MetadataFilterSpec::parse_where(Some("cofactor = 'ZN' AND len >= 10 AND gravy >= -4.0"))?,
        None,
        None,
    );
    let sharp_fused = sharp_3d_plan.fused_and.as_ref().unwrap();
    assert_eq!(
        sharp_fused.p3d_schedule,
        crate::dsl::ExplainP3dSchedule::HoistBeforePass12
    );
    assert!(sharp_fused.est_p3d_survival_permille.is_some());
    assert_eq!(sharp_fused.est_p3d_survivor_chains, Some(1));

    // 3. Fix 4: Selective Tier-0 point-probe (`seq_id = 0`) + broad .p3d (`plddt >= 50`) -> `SeedAccInPass0ThenDefer`
    let probe_plan = cold_svc.explain_filter_metadata(
        &MetadataFilterSpec::parse_where(Some("seq_id = 0 AND len >= 10 AND plddt >= 50"))?,
        None,
        None,
    );
    assert_eq!(
        probe_plan.fused_and.as_ref().unwrap().p3d_schedule,
        crate::dsl::ExplainP3dSchedule::SeedAccInPass0ThenDefer
    );

    // 4. Fix 4: Cold 3Di motif (`motif_3di = 'C-D-E'`) + 1D filter -> `SeedAccInPass0ThenDefer`
    let cold_3di_plan = cold_svc.explain_filter_metadata(
        &MetadataFilterSpec::parse_where(Some("len >= 10 AND motif_3di = 'C-D-E'"))?,
        None,
        None,
    );
    assert_eq!(
        cold_3di_plan.fused_and.as_ref().unwrap().p3d_schedule,
        crate::dsl::ExplainP3dSchedule::SeedAccInPass0ThenDefer
    );

    // 5. Fix 3: Cold-tail same-tier `OR` orders broader hot branch (`gravy >= -4.0`) ahead of
    //    narrow cold description branch (`gravy >= 3.0 AND description ~= 'Chain'`) for complement pruning,
    //    while pure hot planar `OR` orders narrower branch first to keep `union_bm` L2/L3-resident.
    let cold_or_plan = cold_svc.explain_filter_metadata(
        &MetadataFilterSpec::parse_where(Some(
            "(gravy >= 3.0 AND description ~= 'Chain') OR (gravy >= -4.0 AND len >= 10)",
        ))?,
        None,
        None,
    );
    assert_eq!(cold_or_plan.or_branches.len(), 2);
    assert!(
        cold_or_plan.or_branches[0].est_survival_permille
            >= cold_or_plan.or_branches[1].est_survival_permille,
        "ComplementBroadestFirst must order higher-survival branch ahead of cold description branch: {:?}",
        cold_or_plan.or_branches
    );

    let hot_or_plan = cold_svc.explain_filter_metadata(
        &MetadataFilterSpec::parse_where(Some(
            "(gravy >= 3.0 AND cys = 0) OR (gravy >= -4.0 AND len >= 10)",
        ))?,
        None,
        None,
    );
    assert_eq!(hot_or_plan.or_branches.len(), 2);
    assert!(
        hot_or_plan.or_branches[0].est_survival_permille
            <= hot_or_plan.or_branches[1].est_survival_permille,
        "Pure hot planar OR must order smaller L2/L3-resident bitmap branch first: {:?}",
        hot_or_plan.or_branches
    );

    Ok(())
}

fn build_biolip2_purity_fixture(
    dir: &std::path::Path,
) -> anyhow::Result<VaultService<LocalMmapStorage>> {
    use pvault_core::types::{CanonicalSpan0, CofactorCode, StructureSource};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use std::f32::consts::PI;
    use std::fmt::Write as _;

    let seqs = [
        ("P_ZN/1-20", "ACDEFGHIKLMNPQRSTVWY"),
        ("P_GOL/1-20", "CDEFGHIKLMNPQRSTVWYA"),
        ("P_NAG/1-20", "DEFGHIKLMNPQRSTVWYAC"),
        ("P_MIX/1-20", "EFGHIKLMNPQRSTVWYACD"),
    ];
    let mut sto = String::new();
    for (idx, (acc, seq)) in seqs.iter().enumerate() {
        let _ = write!(
            sto,
            "# STOCKHOLM 1.0\n#=GF ID CofPure{idx}\n#=GF AC PF95{idx:03}.1\n{acc} {seq}\n//\n"
        );
    }
    let pv_path = dir.join("biolip2_pure.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&pv_path)?;
    let pv_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);

    let p3d_path = dir.join("biolip2_pure.p3d");
    let mut pw = StructureVaultWriter::new();
    let chain_cofs: [&[&str]; 4] = [&["ZN"], &["GOL"], &["NAG"], &["ZN", "GOL"]];
    for ((acc, seq_str), cofs) in seqs.iter().zip(chain_cofs.iter()) {
        let residues: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
        let angles = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); residues.len()];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
        let frame = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
        let span = CanonicalSpan0::from_raw(0, 20).expect("span20");
        pw.add_chain(P3dChainInput {
            accession: acc.split('/').next().unwrap().to_owned(),
            secondary_accession: None,
            description: "BioLiP2 purity chain".to_owned(),
            tax_id: TaxId::new(9606),
            residues,
            span,
            resolution: None,
            source: StructureSource::WwPdb,
            col0_quality_q: 40,
            col1_worst_quality_q: 50,
            states_3di: pvault_3d::state3di::extract_3di_sequence(&atoms),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: cofs
                .iter()
                .filter_map(|c| CofactorCode::from_ascii_trimmed(c))
                .collect(),
            cofactor_contact_positions: vec![2, 5, 9],
        })?;
    }
    pw.finish(&p3d_path)?;
    let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    Ok(VaultService::new(pv_reader).with_structure_vault(p3d_reader))
}

#[test]
fn test_biolip2_artifact_purity_across_where_cofactor_dsl_and_3d_geometry() -> anyhow::Result<()> {
    use crate::dsl::{FieldPredicate, PredicatePolarity};
    use pvault_core::types::CofactorCode;

    let tmp = tempfile::tempdir()?;
    let svc = build_biolip2_purity_fixture(tmp.path())?;

    // 1. Parser rejects BioLiP2 artifacts (`GOL`, `NAG`) AND direct AST evaluation upholds
    //    `eval(cofactor = <artifact>) == empty` and `eval(cofactor != <artifact>) == U` (`INV-5`).
    assert!(FilterExpr::parse("cofactor = 'GOL'").is_err());
    assert!(FilterExpr::parse("cofactor = 'NAG'").is_err());
    let make_cof = |code: &str, polarity: PredicatePolarity| {
        FilterExpr::Pred(FieldPredicate::StructureCofactor {
            cofactors: vec![CofactorCode::from_ascii_trimmed(code).expect("ccd")],
            wildcard_any: false,
            polarity,
        })
    };
    assert!(
        svc.evaluate_filter_expr(&make_cof("GOL", PredicatePolarity::Positive))?
            .is_empty()
    );
    assert!(
        svc.evaluate_filter_expr(&make_cof("NAG", PredicatePolarity::Positive))?
            .is_empty()
    );
    assert_eq!(
        svc.evaluate_filter_expr(&make_cof("GOL", PredicatePolarity::Negated))?
            .len(),
        4
    );

    // 2. Wildcard excludes artifact-only chains (`P_GOL`, `P_NAG`) and retains `P_ZN` & `P_MIX`
    let any_bio = svc.evaluate_filter_expr(&FilterExpr::parse("cofactor = '*'")?)?;
    let zn_bm = svc.evaluate_filter_expr(&FilterExpr::parse("cofactor = 'ZN'")?)?;
    assert_eq!(any_bio.len(), 2);
    assert_eq!(zn_bm, any_bio);
    assert!(zn_bm.is_subset(&any_bio));

    // 3. Direct accession `measure_3d_by_accession` emits zero BioLiP2 artifacts and clears artifact-only contacts
    let gol_geom = svc.measure_3d_by_accession("P_GOL", Vec::new())?;
    assert!(gol_geom.bound_cofactors.is_empty());
    let mix_geom = svc.measure_3d_by_accession("P_MIX", Vec::new())?;
    assert_eq!(mix_geom.bound_cofactors, vec!["ZN".to_owned()]);

    // 4. `resolve_sequence_ensemble_3d` clears artifact-only contact positions
    let gol_sid = svc
        .reader()
        .metadata()
        .lookup_accession("P_GOL/1-20")
        .expect("P_GOL sid");
    let gol_seq = svc.reader().decode_sequence(gol_sid)?;
    let gol_ens = svc.resolve_sequence_ensemble_3d(gol_sid, &gol_seq)?;
    assert!(gol_ens.bound_cofactors.is_empty());
    assert!(gol_ens.cofactor_contact_positions.is_empty());
    Ok(())
}

fn build_cluster_group_by_test_catalog() -> anyhow::Result<(
    tempfile::TempDir,
    VaultService<LocalMmapStorage>,
    crate::service::VaultCatalog<LocalMmapStorage>,
)> {
    use std::fmt::Write as _;

    let tmp = tempfile::tempdir()?;
    let mut sto_a = String::new();
    for i in 0..520usize {
        let _ = writeln!(sto_a, "# STOCKHOLM 1.0");
        let _ = writeln!(sto_a, "#=GF ID FamA_{i}");
        let _ = writeln!(sto_a, "#=GF AC PF{:05}.1", i + 1);
        let _ = writeln!(
            sto_a,
            "#=GS A{i}/1-12 DE Cluster {i} desc Tax=Homo sapiens TaxID=9606"
        );
        let _ = writeln!(sto_a, "A{i}/1-12 ACDEFGHIKLMN");
        if i == 0 {
            let _ = writeln!(
                sto_a,
                "#=GS A0B/1-12 DE Second member Tax=Homo sapiens TaxID=9606"
            );
            let _ = writeln!(sto_a, "A0B/1-12 ACDEFGHIKLMM");
        }
        let _ = writeln!(sto_a, "//");
    }
    let path_a = tmp.path().join("va.pvault");
    let mut wa = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_a.as_bytes()), |c| wa.add_cluster(c))?;
    wa.finish(&path_a)?;

    let sto_b = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamB\n",
        "#=GF AC PF09999.1\n",
        "#=GS B1/1-20 DE Beta one Tax=Homo sapiens TaxID=9606\n",
        "#=GS B2/1-20 DE Beta two Tax=Homo sapiens TaxID=9606\n",
        "#=GS B3/1-20 DE Beta three Tax=Homo sapiens TaxID=9606\n",
        "B1/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "B2/1-20 ACDEFGHIKLMNPQRSTVWF\n",
        "B3/1-20 ACDEFGHIKLMNPQRSTVWL\n",
        "//\n"
    );
    let path_b = tmp.path().join("vb.pvault");
    let mut wb = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_b.as_bytes()), |c| wb.add_cluster(c))?;
    wb.finish(&path_b)?;

    let svc_a = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &path_a,
    )?)?));
    let svc_b = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &path_b,
    )?)?));
    let mut catalog = crate::service::VaultCatalog::new("va", svc_a.clone());
    catalog.insert_named_vault("va", svc_a.clone());
    catalog.insert_named_vault("vb", svc_b);
    Ok((tmp, svc_a, catalog))
}

#[test]
fn test_query_statement_group_by_cluster_exec_and_projection() -> anyhow::Result<()> {
    use crate::dsl::FilterHistogramPolicy;
    use crate::service::{
        QueryStatementExecOptions, QueryStatementOutcome, format_projected_cluster_tsv_cell,
        project_cluster_records,
    };

    let (_tmp, _svc_a, catalog) = build_cluster_group_by_test_catalog()?;

    let out = catalog.execute_query_statement(
        "FROM va UNION vb WHERE tax_id = 9606 GROUP BY cluster ORDER BY matched_members DESC LIMIT 3 SELECT vault, cluster_id, centroid_accession, matched_member_count",
        QueryStatementExecOptions::default(),
    )?;
    let QueryStatementOutcome::Clusters(rep) = out else {
        panic!("expected Clusters outcome");
    };
    assert!(!rep.histograms_included && rep.summary.top_tax_ids.is_empty());
    assert_eq!(
        (rep.summary.matched_cluster_count, rep.clusters.len()),
        (521, 3)
    );
    assert_eq!(
        (
            rep.clusters[0].vault.as_deref(),
            rep.clusters[0].matched_member_count
        ),
        (Some("vb"), 3)
    );
    assert!(rep.clusters[0].centroid_description.is_empty());
    assert_eq!(
        (
            rep.clusters[1].vault.as_deref(),
            rep.clusters[1].matched_member_count
        ),
        (Some("va"), 2)
    );
    assert_eq!(
        project_cluster_records(
            &rep.clusters[..1],
            &[
                crate::dsl::SelectColumn::ClusterId,
                crate::dsl::SelectColumn::CentroidAccession,
                crate::dsl::SelectColumn::MatchedMemberCount,
            ],
        )
        .len(),
        1
    );
    assert_eq!(
        format_projected_cluster_tsv_cell(
            &rep.clusters[0],
            crate::dsl::SelectColumn::MatchedMemberCount
        ),
        "3"
    );

    let QueryStatementOutcome::Clusters(rep_hist) = catalog.execute_query_statement(
        "FROM va WHERE tax_id = 9606 GROUP BY cluster LIMIT 2",
        QueryStatementExecOptions {
            histograms: FilterHistogramPolicy::IncludeHistograms,
            ..Default::default()
        },
    )?
    else {
        panic!("expected Clusters outcome");
    };
    assert!(rep_hist.histograms_included && !rep_hist.summary.top_tax_ids.is_empty());
    Ok(())
}

#[test]
fn test_query_statement_group_by_cluster_export_streaming_and_explain() -> anyhow::Result<()> {
    use crate::dsl::{ExplainExecutionMode, FilterDescriptionPolicy};
    use crate::service::{
        ClusterPageMaterializeOpts, FederatedClusterFilterPageRequest, QueryStatementExecOptions,
        QueryStatementOutcome,
    };

    let (_tmp, svc_a, catalog) = build_cluster_group_by_test_catalog()?;

    let bm_a = svc_a.evaluate_filter_expr(&FilterExpr::parse("tax_id = 9606")?)?;
    let (exported_520, _) = svc_a.materialize_filtered_cluster_page_with_opts(
        &bm_a,
        ClusterPageMaterializeOpts::bounded_export(
            0,
            600,
            5_000,
            FilterClusterSortOrder::ClusterIdAsc,
            FilterDescriptionPolicy::SkipDescription,
        ),
    );
    assert_eq!(exported_520.len(), 520);
    assert!(
        exported_520
            .iter()
            .all(|c| c.centroid_description.is_empty())
    );

    let group = catalog.resolve_query_vault_targets(&["va".to_owned(), "vb".to_owned()])?;
    let fed_export = group.materialize_filtered_cluster_page(
        &MetadataFilterSpec::parse_where(Some("tax_id = 9606"))?,
        FederatedClusterFilterPageRequest::new_bounded_export(
            0,
            600,
            5_000,
            FilterClusterSortOrder::MatchedMembersDesc,
            FilterDescriptionPolicy::SkipDescription,
        ),
    )?;
    assert_eq!(
        (fed_export.len(), fed_export[0].matched_member_count),
        (521, 3)
    );

    let mut streamed_total = 0usize;
    svc_a.for_each_matched_cluster_chunk(
        &bm_a,
        10,
        100,
        FilterDescriptionPolicy::SkipDescription,
        |chunk| {
            streamed_total += chunk.len();
            Ok(core::ops::ControlFlow::Continue(()))
        },
    )?;
    assert_eq!(streamed_total, 510);

    // Early Break(()) aborts immediately after first chunk (e.g. BrokenPipe on stdout)
    let mut early_chunks = 0usize;
    let mut early_rows = 0usize;
    svc_a.for_each_matched_cluster_chunk(
        &bm_a,
        0,
        50,
        FilterDescriptionPolicy::SkipDescription,
        |chunk| {
            early_chunks += 1;
            early_rows += chunk.len();
            Ok(core::ops::ControlFlow::Break(()))
        },
    )?;
    assert_eq!((early_chunks, early_rows), (1, 50));

    let QueryStatementOutcome::Explain { plan, .. } = catalog.execute_query_statement(
        "FROM va UNION vb WHERE len >= 10 GROUP BY cluster ORDER BY members DESC",
        QueryStatementExecOptions {
            explain: true,
            explain_mode: ExplainExecutionMode::SummaryFreeExport,
            ..Default::default()
        },
    )?
    else {
        panic!("expected Explain");
    };
    let sp = plan.sort_plan.as_ref().expect("cluster sort_plan");
    assert_eq!(sp.sort_chain, "members_desc");
    assert!(!sp.or_top_k_pushdown_eligible);
    Ok(())
}

fn build_authority_test_pvault(vault_path: &std::path::Path, curated: bool) -> anyhow::Result<()> {
    use pvault_core::types::{
        EntropyBin, RawSeqBiophys, Residue, TaxId, TopologyMode, pack_topology_q,
    };
    use pvault_storage::writer::{
        CuratedSignalPeptideMode, IngestCluster, IngestMember, VaultWriter,
    };

    let parse_res =
        |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
    let seq_plain = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let seq_idr = parse_res(&"GGSS".repeat(100));
    let seq_tm16 = parse_res(&"LLLLLLLLLLLLLLLLLLLLLKDKDKDKDKDKD".repeat(16));
    let seq_cc8 = parse_res(&format!("{}{}", "LKELEEK".repeat(5), "PPPPPGGGGGPPPPP").repeat(8));

    let mut synthetic_override = RawSeqBiophys::from_polypeptide(
        pvault_core::types::PolypeptideSlice::full_length(&seq_plain),
    );
    synthetic_override.topology_q = pack_topology_q(4, 5, true);
    synthetic_override.longest_idr = 123;

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    if curated {
        writer =
            writer.with_curated_signal_peptide_mode(CuratedSignalPeptideMode::SwissProtFtSignal);
    }
    for (idx, (acc, res, pre_biophys)) in [
        ("S_AUTH_OVERRIDE", seq_plain, Some(synthetic_override)),
        ("S_IDR_OVF", seq_idr, None),
        ("S_TM16_OVF", seq_tm16, None),
        ("S_CC8_OVF", seq_cc8, None),
    ]
    .into_iter()
    .enumerate()
    {
        let seq_len = u16::try_from(res.len())?;
        let mut member = IngestMember::centroid(
            acc.to_owned(),
            format!("Desc {acc}"),
            TaxId::new(9606),
            seq_len,
        );
        member.pre_biophys = pre_biophys;
        writer.add_cluster(IngestCluster {
            family_accession: format!("PF9000{idx}"),
            family_id_name: format!("Fam{idx}"),
            col_entropy_bins: vec![EntropyBin::Conserved; res.len()],
            centroid: res,
            members: vec![member],
        })?;
    }
    writer.finish(vault_path)
}

fn verify_single_authority_pvault(
    vault_path: &std::path::Path,
    curated: bool,
) -> anyhow::Result<()> {
    use crate::dsl::{
        FilterExpr, FilterFloatPrecision, FilterPageRequest, FilterSortOrder, MetadataFilterSpec,
    };
    use crate::service::VaultService;
    use pvault_core::biophysics::SignalPeptideProvenance;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use std::sync::Arc;

    build_authority_test_pvault(vault_path, curated)?;
    let svc = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        vault_path,
    )?)?));
    let expected_prov = if curated {
        SignalPeptideProvenance::Curated
    } else {
        SignalPeptideProvenance::Predicted
    };
    let q_rep = svc.filter_metadata_with_summary(
        &MetadataFilterSpec::new(FilterExpr::All).with_page(
            FilterPageRequest::new(0, 10, FilterSortOrder::CoiledCoilsDesc)
                .with_float_precision(FilterFloatPrecision::Quantized),
        ),
    )?;
    let e_rep = svc.filter_metadata_with_summary(
        &MetadataFilterSpec::new(FilterExpr::All).with_page(
            FilterPageRequest::new(0, 10, FilterSortOrder::CoiledCoilsDesc)
                .with_float_precision(FilterFloatPrecision::Exact),
        ),
    )?;
    assert_eq!(
        (q_rep.summary.records.len(), e_rep.summary.records.len()),
        (4, 4)
    );

    let mut prev_cc = u8::MAX;
    for (qr, er) in q_rep.summary.records.iter().zip(&e_rep.summary.records) {
        assert_eq!(qr.accession, er.accession);
        assert_eq!(
            (
                qr.biophysics.tm_helices,
                qr.biophysics.coiled_coils,
                qr.biophysics.longest_idr,
                qr.biophysics.has_signal_peptide,
                qr.biophysics.signal_peptide_provenance,
            ),
            (
                er.biophysics.tm_helices,
                er.biophysics.coiled_coils,
                er.biophysics.longest_idr,
                er.biophysics.has_signal_peptide,
                Some(expected_prov),
            )
        );
        assert_eq!(er.biophysics.signal_peptide_provenance, Some(expected_prov));
        assert!(er.biophysics.coiled_coils <= prev_cc);
        prev_cc = er.biophysics.coiled_coils;
    }

    let auth_row = e_rep
        .summary
        .records
        .iter()
        .find(|r| r.accession == "S_AUTH_OVERRIDE")
        .expect("S_AUTH_OVERRIDE present");
    assert_eq!(
        (
            auth_row.biophysics.tm_helices,
            auth_row.biophysics.coiled_coils,
            auth_row.biophysics.longest_idr,
            auth_row.biophysics.has_signal_peptide,
        ),
        (4, 5, 123, true)
    );

    verify_single_authority_sentinels(&svc)
}

fn verify_single_authority_sentinels(
    svc: &crate::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
) -> anyhow::Result<()> {
    use crate::dsl::{
        FilterExpr, FilterFloatPrecision, FilterPageRequest, FilterSortOrder, MetadataFilterSpec,
    };

    struct SentinelCheck {
        where_clause: &'static str,
        expected_acc: &'static str,
        predicate: fn(&pvault_core::biophysics::BiophysicsSummaryDto) -> bool,
    }
    let sentinel_checks = [
        SentinelCheck {
            where_clause: "coiled_coils >= 8",
            expected_acc: "S_CC8_OVF",
            predicate: |b| b.coiled_coils >= 8,
        },
        SentinelCheck {
            where_clause: "tm_helices >= 15",
            expected_acc: "S_TM16_OVF",
            predicate: |b| b.tm_helices >= 15,
        },
        SentinelCheck {
            where_clause: "longest_idr >= 255",
            expected_acc: "S_IDR_OVF",
            predicate: |b| b.longest_idr >= 255,
        },
    ];
    for check in sentinel_checks {
        let expr = FilterExpr::parse(check.where_clause)?;
        let rep = svc.filter_metadata_with_summary(
            &MetadataFilterSpec::new(expr).with_page(
                FilterPageRequest::new(0, 10, FilterSortOrder::SeqIdAsc)
                    .with_float_precision(FilterFloatPrecision::Exact),
            ),
        )?;
        assert!(
            rep.summary
                .records
                .iter()
                .any(|r| r.accession == check.expected_acc)
        );
        for rec in &rep.summary.records {
            assert!((check.predicate)(&rec.biophysics));
        }
    }
    Ok(())
}

fn build_authority_test_p3d(tmp: &std::path::Path) -> anyhow::Result<std::path::PathBuf> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, Residue, StructureSource, TaxId};
    use pvault_storage::p3d::{P3dChainInput, StructureVaultWriter};

    let parse_res =
        |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
    let seq_plain = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let seq_idr = parse_res(&"GGSS".repeat(100));

    let p3d_path = tmp.join("authority_p3d.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(tmp);
    for (acc, res) in [("P3D_PLAIN", seq_plain), ("P3D_IDR", seq_idr)] {
        let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); res.len()];
        let atoms = synthesize_ideal_backbone(&res, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let state0_frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None)?;
        let len_u16 = u16::try_from(res.len())?;
        pw.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: None,
            description: format!("Chain {acc}"),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 90,
            col1_worst_quality_q: 85,
            residues: res,
            states_3di,
            state0_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    pw.finish(&p3d_path)?;
    Ok(p3d_path)
}

#[test]
fn test_section6_single_authority_exact_hydration_curated_uncurated_overflow_and_p3d()
-> anyhow::Result<()> {
    use crate::dsl::QueryStatement;
    use crate::service::{
        QueryStatementExecOptions, QueryStatementOutcome, execute_structures_query_statement,
    };
    use pvault_core::biophysics::SignalPeptideProvenance;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    verify_single_authority_pvault(&tmp.path().join("uncurated_authority.pvault"), false)?;
    verify_single_authority_pvault(&tmp.path().join("curated_authority.pvault"), true)?;

    let p3d_path = build_authority_test_p3d(tmp.path())?;
    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let q_raw = "FROM structures SELECT accession, tm_helices, coiled_coils, longest_idr, has_signal_peptide, pi PRECISION QUANTIZED";
    let e_raw = "FROM structures SELECT accession, tm_helices, coiled_coils, longest_idr, has_signal_peptide, pi PRECISION EXACT";
    let QueryStatementOutcome::Structures(q_p3d) =
        execute_structures_query_statement::<LocalMmapStorage>(
            &p3d,
            &[],
            &QueryStatement::parse(q_raw)?,
            q_raw,
            QueryStatementExecOptions::default(),
        )?
    else {
        panic!("expected Structures outcome (quantized)");
    };
    let QueryStatementOutcome::Structures(e_p3d) =
        execute_structures_query_statement::<LocalMmapStorage>(
            &p3d,
            &[],
            &QueryStatement::parse(e_raw)?,
            e_raw,
            QueryStatementExecOptions::default(),
        )?
    else {
        panic!("expected Structures outcome (exact)");
    };
    assert_eq!((q_p3d.chains.len(), e_p3d.chains.len()), (2, 2));
    for (qc, ec) in q_p3d.chains.iter().zip(&e_p3d.chains) {
        assert_eq!(qc.accession, ec.accession);
        let qb = qc.biophysics.as_ref().expect("quantized p3d biophysics");
        let eb = ec.biophysics.as_ref().expect("exact p3d biophysics");
        assert_eq!(
            (
                qb.tm_helices,
                qb.coiled_coils,
                qb.longest_idr,
                qb.has_signal_peptide,
                qb.signal_peptide_provenance,
            ),
            (
                eb.tm_helices,
                eb.coiled_coils,
                eb.longest_idr,
                eb.has_signal_peptide,
                Some(SignalPeptideProvenance::Predicted),
            )
        );
        assert_eq!(
            eb.signal_peptide_provenance,
            Some(SignalPeptideProvenance::Predicted)
        );
    }
    Ok(())
}

fn build_wave3_x_rich_vault() -> anyhow::Result<(
    tempfile::TempDir,
    Arc<VaultReader<LocalMmapStorage>>,
    VaultService<LocalMmapStorage>,
)> {
    let seq_i_19x_5r = format!("I{}RRRRR", "X".repeat(19));
    let seq_r_19x_5i = format!("R{}IIIII", "X".repeat(19));
    let seq_20x_5r = format!("{}RRRRR", "X".repeat(20));
    let seq_20x_5i = format!("{}IIIII", "X".repeat(20));
    let seq_r_19x = format!("R{}", "X".repeat(19));
    let seq_i_19x = format!("I{}", "X".repeat(19));
    let seq_5r_19x_i = format!("RRRRR{}I", "X".repeat(19));
    let seq_5i_19x_r = format!("IIIII{}R", "X".repeat(19));

    let sto = format!(
        "# STOCKHOLM 1.0\n\
         #=GF AC PF90001.1\n\
         #=GS X1_HUMAN/1-25 AC P90001\n\
         #=GS X2_HUMAN/1-25 AC P90002\n\
         X1_HUMAN/1-25 {seq_i_19x_5r}\n\
         X2_HUMAN/1-25 {seq_r_19x_5i}\n\
         //\n\
         #=GF AC PF90002.1\n\
         #=GS X3_HUMAN/1-25 AC P90003\n\
         #=GS X4_HUMAN/1-25 AC P90004\n\
         X3_HUMAN/1-25 {seq_20x_5r}\n\
         X4_HUMAN/1-25 {seq_20x_5i}\n\
         //\n\
         #=GF AC PF90003.1\n\
         #=GS X5_HUMAN/1-20 AC P90005\n\
         X5_HUMAN/1-20 {seq_r_19x}\n\
         //\n\
         #=GF AC PF90004.1\n\
         #=GS X6_HUMAN/1-20 AC P90006\n\
         X6_HUMAN/1-20 {seq_i_19x}\n\
         //\n\
         #=GF AC PF90005.1\n\
         #=GS X7_HUMAN/1-25 AC P90007\n\
         X7_HUMAN/1-25 {seq_5r_19x_i}\n\
         //\n\
         #=GF AC PF90006.1\n\
         #=GS X8_HUMAN/1-25 AC P90008\n\
         X8_HUMAN/1-25 {seq_5i_19x_r}\n\
         //\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("wave3_x_rich_terminal.pvault");
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(Arc::clone(&reader));
    Ok((tmp, reader, service))
}

fn assert_terminal_gravy_oracle(
    service: &VaultService<LocalMmapStorage>,
    decoded: &[(
        Vec<pvault_core::types::Residue>,
        pvault_core::types::SequenceTermini,
    )],
    q: &str,
    terminus: pvault_core::biophysics::TerminusKind,
    bounds: (f32, f32),
    max_l: usize,
) -> anyhow::Result<()> {
    use crate::dsl::FilterExpr;
    use pvault_core::biophysics::{TerminalMetricKind, eval_terminal_biophysics_residues};

    let mut oracle = roaring::RoaringBitmap::new();
    for (idx, (seq, termini)) in decoded.iter().enumerate() {
        if !terminus.is_intact_in(*termini) || seq.len() > max_l {
            continue;
        }
        let val = eval_terminal_biophysics_residues(seq, terminus, 20, *termini)
            .metric_value(TerminalMetricKind::Gravy);
        if val >= bounds.0 && val <= bounds.1 {
            oracle.insert(u32::try_from(idx).unwrap());
        }
    }
    let actual = service.evaluate_filter_expr(&FilterExpr::parse(q)?)?;
    assert_eq!(
        actual, oracle,
        "X-rich terminal GRAVY SoA mismatch for `{q}`"
    );
    Ok(())
}

#[test]
fn test_wave3_terminal_gravy_x_rich_soa_soundness() -> anyhow::Result<()> {
    use pvault_core::biophysics::TerminusKind as Tk;

    let (_tmp, reader, service) = build_wave3_x_rich_vault()?;
    let decoded: Vec<_> = (0..reader.metadata().num_seqs())
        .map(|raw_id| {
            let sid = pvault_core::types::SeqId::new(raw_id).unwrap();
            (
                reader.decode_sequence(sid).unwrap(),
                reader.seq_termini_at(sid),
            )
        })
        .collect();

    let inf = f32::INFINITY;
    let ninf = f32::NEG_INFINITY;
    for (q, tk, bounds, max_l) in [
        (
            "len <= 30 AND n_term_gravy(20) >= 0.2",
            Tk::NTerm,
            (0.2, inf),
            30,
        ),
        (
            "len <= 30 AND n_term_gravy(20) <= -0.2",
            Tk::NTerm,
            (ninf, -0.2),
            30,
        ),
        (
            "len <= 30 AND n_term_gravy(20) >= 0.0",
            Tk::NTerm,
            (0.0, inf),
            30,
        ),
        (
            "len <= 30 AND n_term_gravy(20) <= 0.0",
            Tk::NTerm,
            (ninf, 0.0),
            30,
        ),
        (
            "len <= 20 AND n_term_gravy(20) >= -0.5",
            Tk::NTerm,
            (-0.5, inf),
            20,
        ),
        (
            "len <= 20 AND n_term_gravy(20) <= 0.5",
            Tk::NTerm,
            (ninf, 0.5),
            20,
        ),
        (
            "len <= 30 AND c_term_gravy(20) >= 0.2",
            Tk::CTerm,
            (0.2, inf),
            30,
        ),
        (
            "len <= 30 AND c_term_gravy(20) <= -0.2",
            Tk::CTerm,
            (ninf, -0.2),
            30,
        ),
        (
            "len <= 30 AND n_term_gravy(20) >= 3.0",
            Tk::NTerm,
            (3.0, inf),
            30,
        ),
    ] {
        assert_terminal_gravy_oracle(&service, &decoded, q, tk, bounds, max_l)?;
    }
    Ok(())
}

#[test]
fn test_wave3_cluster_id_desc_reverse_ordinal_and_streaming() -> anyhow::Result<()> {
    use crate::dsl::{FilterClusterSortOrder, FilterDescriptionPolicy, FilterExpr};
    use crate::service::discovery::validate_cluster_sort_window;

    let (_tmp, _reader, service) = build_wave3_x_rich_vault()?;
    assert!(
        validate_cluster_sort_window(100_000, 50, FilterClusterSortOrder::ClusterIdDesc).is_ok()
    );

    let all_bm = service.evaluate_filter_expr(&FilterExpr::All)?;
    let asc = service.materialize_filtered_cluster_page(
        &all_bm,
        0,
        100,
        FilterClusterSortOrder::ClusterIdAsc,
    );
    let expected_desc: Vec<(u32, u32)> = asc
        .iter()
        .rev()
        .map(|c| (c.cluster_id.get(), c.matched_member_count))
        .collect();
    assert_eq!(expected_desc.len(), 6);

    for offset in 0..=7u64 {
        for limit in [0u16, 1, 2, 3, 5, 10] {
            let page = service.materialize_filtered_cluster_page(
                &all_bm,
                offset,
                limit,
                FilterClusterSortOrder::ClusterIdDesc,
            );
            let actual: Vec<(u32, u32)> = page
                .iter()
                .map(|c| (c.cluster_id.get(), c.matched_member_count))
                .collect();
            let start = usize::try_from(offset).unwrap().min(expected_desc.len());
            let end = start
                .saturating_add(usize::from(limit))
                .min(expected_desc.len());
            assert_eq!(
                actual,
                expected_desc[start..end],
                "cluster_id_desc page mismatch at offset={offset}, limit={limit}"
            );
        }
    }

    for offset in 0..=6u64 {
        let mut streamed = Vec::new();
        service.for_each_matched_cluster_chunk_with_order(
            &all_bm,
            offset,
            2,
            FilterClusterSortOrder::ClusterIdDesc,
            FilterDescriptionPolicy::SkipDescription,
            |chunk| {
                streamed.extend(
                    chunk
                        .into_iter()
                        .map(|c| (c.cluster_id.get(), c.matched_member_count)),
                );
                Ok(core::ops::ControlFlow::Continue(()))
            },
        )?;
        let start = usize::try_from(offset).unwrap().min(expected_desc.len());
        assert_eq!(
            streamed,
            expected_desc[start..],
            "cluster_id_desc reverse stream mismatch at offset={offset}"
        );
    }

    let mut aborted = Vec::new();
    service.for_each_matched_cluster_chunk_with_order(
        &all_bm,
        0,
        2,
        FilterClusterSortOrder::ClusterIdDesc,
        FilterDescriptionPolicy::SkipDescription,
        |chunk| {
            aborted.extend(chunk.into_iter().map(|c| c.cluster_id.get()));
            Ok(core::ops::ControlFlow::Break(()))
        },
    )?;
    assert_eq!(aborted, vec![expected_desc[0].0, expected_desc[1].0]);
    Ok(())
}

#[test]
fn test_wave4b_bjellqvist_v2_pro_intact_c_terminal_soa_zero_fn() -> anyhow::Result<()> {
    use crate::dsl::{FilterExpr, MetadataFilterSpec};
    use pvault_core::biophysics::{
        TerminalMetricKind, TerminusKind, eval_terminal_biophysics_residues,
    };
    use pvault_core::types::{EntropyBin, SequenceTermini, TaxId, TopologyMode};
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};

    // Counterexample from BjellqvistPi-v2 plan review:
    // N-truncated fragment (`INTACT_C`, `has_intact_n_term() == false`) starting with `Pro`
    // (`Q74_N_TERM_MAX = +0.9012`, L=15 <= W=24): `c_term_charge(24)` omits N-term (+0.3618 <= 0.37),
    // while Section 6 whole-chain `net_charge_ph74` includes Pro N-term (+1.2630 -> charge_q=+3 -> +1.50).
    let pro_seq: Vec<Residue> = b"PKKDHHHHHHHHHHA"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let expected_c_charge = eval_terminal_biophysics_residues(
        &pro_seq,
        TerminusKind::CTerm,
        24,
        SequenceTermini::INTACT_C,
    )
    .metric_value(TerminalMetricKind::NetChargePh74);
    assert!(
        expected_c_charge <= 0.37,
        "test precondition: expected c_term_charge(24) <= 0.37, got {expected_c_charge}"
    );

    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("pro_intact_c.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    let mut member = IngestMember::centroid(
        "PRO_FRAG_1".to_owned(),
        "Pro N-truncated fragment".to_owned(),
        TaxId::new(9606),
        u16::try_from(pro_seq.len())?,
    );
    member.termini = SequenceTermini::INTACT_C;
    writer.add_cluster(IngestCluster {
        family_accession: "PF99991.1".to_owned(),
        family_id_name: "PRO_INTACT_C".to_owned(),
        col_entropy_bins: vec![EntropyBin::Conserved; pro_seq.len()],
        centroid: pro_seq,
        members: vec![member],
    })?;
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(reader);
    let rep = service.filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::parse(
        "len <= 15 AND c_term_charge(24) <= 0.37",
    )?))?;
    assert!(
        rep.bitmap.contains(0),
        "DSL Section 6 SoA prefilter must NOT false-negative prune INTACT_C Pro-initiated sequence"
    );
    Ok(())
}

#[test]
fn test_from_structures_multikey_sort_preserves_primary_sort_and_lossless_sort_chain()
-> anyhow::Result<()> {
    use crate::dsl::{
        ExplainExecutionMode, FilterDescriptionPolicy, FilterHistogramPolicy, FilterSortChain,
        FilterSortOrder, QueryStatement,
    };
    use crate::service::{
        QueryStatementExecOptions, QueryStatementOutcome, execute_structures_query_statement,
    };
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, P3dChainId, Residue, StructureSource, TaxId};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };

    let tmp = tempfile::tempdir()?;
    let p3d_path = tmp.path().join("multikey_structures.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(tmp.path());
    for (acc, seq_str, plddt_q, tax) in [
        ("ST_A", "ACDEFGHIKLMNPQRSTVWY", 90u8, 9606u32),
        ("ST_B", "ACDEFGHIKLMNPQRSTVWY", 70u8, 511_145_u32),
        ("ST_C", "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL", 80u8, 9606u32),
    ] {
        let residues: Vec<Residue> = seq_str
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        let mut frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
        frame.quality_q = vec![plddt_q; residues.len()];
        pw.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: None,
            description: format!("chain {acc}"),
            tax_id: TaxId::new(tax),
            span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len())?).expect("span"),
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: plddt_q,
            col1_worst_quality_q: plddt_q,
            states_3di: extract_3di_sequence(&atoms),
            residues,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);

    let raw = "FROM structures ORDER BY len_desc, plddt_asc LIMIT 10";
    let stmt = QueryStatement::parse(raw)?;
    let outcome = execute_structures_query_statement::<LocalMmapStorage>(
        &p3d,
        &[],
        &stmt,
        raw,
        QueryStatementExecOptions {
            explain: false,
            default_limit: 10,
            max_limit: 100,
            histograms: FilterHistogramPolicy::SkipHistograms,
            explain_mode: ExplainExecutionMode::SummaryWithCounts,
            default_description_policy: FilterDescriptionPolicy::SkipDescription,
        },
    )?;
    let QueryStatementOutcome::Structures(rep) = outcome else {
        panic!("expected Structures outcome");
    };
    assert_eq!(rep.sort, FilterSortOrder::SeqLenDesc);
    assert_eq!(
        rep.sort_chain,
        FilterSortChain::parse_str("len_desc,plddt_asc").expect("chain")
    );
    assert_eq!(rep.sort_chain.format_wire(), "seq_len_desc,plddt_asc");
    let accs: Vec<&str> = rep.chains.iter().map(|c| c.accession.as_str()).collect();
    assert_eq!(accs, vec!["ST_C", "ST_B", "ST_A"]);
    assert_eq!(rep.chains[0].tax_id, TaxId::new(9606));
    assert_eq!(rep.chains[1].tax_id, TaxId::new(511_145));
    assert_eq!(
        rep.chains[0].chain_id.to_string(),
        P3dChainId::get(rep.chains[0].chain_id).to_string()
    );
    Ok(())
}
