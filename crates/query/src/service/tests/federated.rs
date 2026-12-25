//! Sorting parity, federated top-K deduplication (`CrossVaultDedupSet`), and `VaultProvenancePolicy` tests (`pvault_query::service::tests::federated`).

use super::*;
use crate::service::discovery::CrossVaultDedupSet;

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Exhaustive bitwise parity test across all 24 FilterSortOrder variants on Range A + Range B"
)]
fn test_all_24_filter_sort_orders_bitwise_parity_with_oracle() -> anyhow::Result<()> {
    use crate::dsl::{FilterPageRequest, FilterSortOrder};
    use pvault_core::biophysics::member_mw_deca_da;

    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID MultiFamA\n",
        "#=GF AC PF00201.1\n",
        "A1_HUMAN/1-16 ACDEFGHIKLMNPQRS\n",
        "A2_HUMAN/1-15 ACDEFGHIKLMNPQR-\n",
        "A3_MOUSE/1-14 ACDEFGHIKLMNPQ--\n",
        "A4_RAT/1-16   CCCCCCCCCCCCCCCC\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID MultiFamB\n",
        "#=GF AC PF00202.1\n",
        "B1_HUMAN/1-12 WWWWWWWWWWWW\n",
        "B2_MOUSE/1-12 DDDDDDDDDDDD\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SingleC\n",
        "#=GF AC PF00203.1\n",
        "S1_HUMAN/1-10 KKKKKKKKKK\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SingleD\n",
        "#=GF AC PF00204.1\n",
        "S2_MOUSE/1-20 VVVVVVVVVVIIIIIIIIII\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SingleE\n",
        "#=GF AC PF00205.1\n",
        "S3_YEAST/1-8  GGGGGGGG\n",
        "//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("sort_parity.pvault");
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(Arc::clone(&reader));
    let view = reader.index_view();

    let all_bm = service.evaluate_filter_expr(&FilterExpr::All)?;
    assert_eq!(all_bm.len(), 9);

    let all_sorts = [
        FilterSortOrder::SeqIdAsc,
        FilterSortOrder::SeqIdDesc,
        FilterSortOrder::SeqLenAsc,
        FilterSortOrder::SeqLenDesc,
        FilterSortOrder::PctIdDesc,
        FilterSortOrder::PctIdAsc,
        FilterSortOrder::CovDesc,
        FilterSortOrder::ClusterSizeDesc,
        FilterSortOrder::ClusterSizeAsc,
        FilterSortOrder::GravyAsc,
        FilterSortOrder::GravyDesc,
        FilterSortOrder::PiAsc,
        FilterSortOrder::PiDesc,
        FilterSortOrder::ChargeAsc,
        FilterSortOrder::ChargeDesc,
        FilterSortOrder::AliphaticIndexDesc,
        FilterSortOrder::AliphaticIndexAsc,
        FilterSortOrder::SeqEntropyDesc,
        FilterSortOrder::SeqEntropyAsc,
        FilterSortOrder::CysCountAsc,
        FilterSortOrder::CysCountDesc,
        FilterSortOrder::MwAsc,
        FilterSortOrder::MwDesc,
        FilterSortOrder::A280Desc,
        FilterSortOrder::LongestIdrAsc,
        FilterSortOrder::LongestIdrDesc,
        FilterSortOrder::TmHelicesAsc,
        FilterSortOrder::TmHelicesDesc,
        FilterSortOrder::CoiledCoilsAsc,
        FilterSortOrder::CoiledCoilsDesc,
        FilterSortOrder::CysPctAsc,
        FilterSortOrder::CysPctDesc,
        FilterSortOrder::AromaticPctAsc,
        FilterSortOrder::AromaticPctDesc,
        FilterSortOrder::ProPctAsc,
        FilterSortOrder::ProPctDesc,
        FilterSortOrder::FcrAsc,
        FilterSortOrder::FcrDesc,
        FilterSortOrder::CovAsc,
        FilterSortOrder::A280Asc,
        FilterSortOrder::CentroidLenAsc,
        FilterSortOrder::CentroidLenDesc,
    ];

    let i8_biased = |v: i8| -> u32 { u32::from(v.cast_unsigned() ^ 0x80) };
    let oracle_key = |sort: FilterSortOrder, raw_id: u32| -> u64 {
        let sid = SeqId::new(raw_id).unwrap();
        let cid = view.cluster_id_for_seq(sid).unwrap();
        let cmeta = view.cluster_meta(cid).unwrap();
        let entry = view
            .seq_entry_in_cluster(cid, cmeta.first_seq_id, sid)
            .unwrap();
        let biophys = view.seq_biophys(sid).unwrap();
        let zone = view.cluster_biophys_zone(cid).unwrap();
        let primary: u32 = match sort {
            FilterSortOrder::SeqIdAsc => raw_id,
            FilterSortOrder::SeqIdDesc => !raw_id,
            FilterSortOrder::SeqLenAsc => u32::from(entry.seq_len),
            FilterSortOrder::SeqLenDesc => u32::from(!entry.seq_len),
            FilterSortOrder::PctIdDesc => u32::from(!entry.pct_id_to_centroid),
            FilterSortOrder::PctIdAsc => u32::from(entry.pct_id_to_centroid),
            FilterSortOrder::CovDesc => u32::from(!entry.cov_to_centroid),
            FilterSortOrder::ClusterSizeDesc => !cmeta.member_count,
            FilterSortOrder::ClusterSizeAsc => cmeta.member_count,
            FilterSortOrder::GravyAsc => i8_biased(biophys.gravy_q),
            FilterSortOrder::GravyDesc => !i8_biased(biophys.gravy_q),
            FilterSortOrder::PiAsc => u32::from(biophys.pi_q),
            FilterSortOrder::PiDesc => u32::from(!biophys.pi_q),
            FilterSortOrder::ChargeAsc => i8_biased(biophys.charge_q),
            FilterSortOrder::ChargeDesc => !i8_biased(biophys.charge_q),
            FilterSortOrder::AliphaticIndexDesc => u32::from(!biophys.ai_q),
            FilterSortOrder::AliphaticIndexAsc => u32::from(biophys.ai_q),
            FilterSortOrder::SeqEntropyDesc => u32::from(!biophys.entropy_q),
            FilterSortOrder::SeqEntropyAsc => u32::from(biophys.entropy_q),
            FilterSortOrder::CysCountAsc => u32::from(biophys.cys),
            FilterSortOrder::CysCountDesc => u32::from(!biophys.cys),
            FilterSortOrder::MwAsc => {
                u32::from(member_mw_deca_da(entry.seq_len, zone.mean_res_mass_q))
            }
            FilterSortOrder::MwDesc => {
                u32::from(!member_mw_deca_da(entry.seq_len, zone.mean_res_mass_q))
            }
            FilterSortOrder::A280Desc => u32::from(!biophys.a280_q),
            FilterSortOrder::LongestIdrAsc => u32::from(biophys.longest_idr),
            FilterSortOrder::LongestIdrDesc => u32::from(!biophys.longest_idr),
            FilterSortOrder::TmHelicesAsc => {
                u32::from(pvault_core::types::unpack_topology_tm(biophys.topology_q))
            }
            FilterSortOrder::TmHelicesDesc => {
                u32::from(!pvault_core::types::unpack_topology_tm(biophys.topology_q))
            }
            FilterSortOrder::CoiledCoilsAsc => {
                u32::from(pvault_core::types::unpack_topology_cc(biophys.topology_q))
            }
            FilterSortOrder::CoiledCoilsDesc => {
                u32::from(!pvault_core::types::unpack_topology_cc(biophys.topology_q))
            }
            FilterSortOrder::CysPctAsc => u32::from(crate::dsl::eval::sort::exact_residue_pct_bp(
                u16::from(biophys.cys),
                entry.seq_len,
            )),
            FilterSortOrder::CysPctDesc => 10_000u32.saturating_sub(u32::from(
                crate::dsl::eval::sort::exact_residue_pct_bp(u16::from(biophys.cys), entry.seq_len),
            )),
            FilterSortOrder::AromaticPctAsc => u32::from(biophys.aromatic_pct_q),
            FilterSortOrder::AromaticPctDesc => u32::from(!biophys.aromatic_pct_q),
            FilterSortOrder::ProPctAsc => u32::from(crate::dsl::eval::sort::exact_residue_pct_bp(
                u16::from(biophys.pro),
                entry.seq_len,
            )),
            FilterSortOrder::ProPctDesc => 10_000u32.saturating_sub(u32::from(
                crate::dsl::eval::sort::exact_residue_pct_bp(u16::from(biophys.pro), entry.seq_len),
            )),
            FilterSortOrder::FcrAsc => u32::from(biophys.fcr_q),
            FilterSortOrder::FcrDesc => u32::from(!biophys.fcr_q),
            FilterSortOrder::CovAsc => u32::from(entry.cov_to_centroid),
            FilterSortOrder::A280Asc => u32::from(biophys.a280_q),
            FilterSortOrder::CentroidLenAsc => u32::from(cmeta.centroid_len),
            FilterSortOrder::CentroidLenDesc => u32::from(!cmeta.centroid_len),
            FilterSortOrder::PlddtDesc
            | FilterSortOrder::PlddtAsc
            | FilterSortOrder::ResolutionAsc
            | FilterSortOrder::ResolutionDesc
            | FilterSortOrder::HingeRmsdDesc
            | FilterSortOrder::HingeRmsdAsc
            | FilterSortOrder::HelixPctDesc
            | FilterSortOrder::HelixPctAsc
            | FilterSortOrder::SheetPctDesc
            | FilterSortOrder::SheetPctAsc => {
                unreachable!("p3d sort keys are Wave-3 and tested separately")
            }
        };
        (u64::from(primary) << 32) | u64::from(raw_id)
    };

    for sort in all_sorts {
        let mut expected_all: Vec<u32> = all_bm.iter().collect();
        expected_all.sort_by_key(|&id| oracle_key(sort, id));

        for &(offset, limit) in &[(0u64, 9u16), (0, 4), (2, 4), (5, 10), (0, 0), (9, 5)] {
            let page = FilterPageRequest::new(offset, limit, sort);
            let actual = service.select_sorted_page_raw_ids(&all_bm, page)?;
            let start = usize::try_from(offset).unwrap().min(expected_all.len());
            let end = start
                .saturating_add(usize::from(limit))
                .min(expected_all.len());
            assert_eq!(
                actual,
                &expected_all[start..end],
                "Sort parity mismatch for sort={sort:?}, offset={offset}, limit={limit}"
            );
        }
    }

    Ok(())
}

#[test]
fn test_homolog_sort_clusters_permutation_parity_with_ties() {
    use crate::service::{HomologClusterHitDto, HomologSortOrder};

    let make_hit = |i: u32| -> HomologClusterHitDto {
        let score = 100 + ((i * 7) % 15).cast_signed();
        let bit_score = (score as f32) * 0.5 + ((i % 3) as f32) * 0.25;
        let e_value = match i % 6 {
            0 => 0.0,
            1 => 1e-50,
            2 => 1e-20,
            3 => 1e-5,
            4 => 0.01,
            _ => 1.5,
        };
        HomologClusterHitDto {
            vault: Some(if i.is_multiple_of(2) {
                "vault_a".to_owned()
            } else {
                "vault_b".to_owned()
            }),
            cluster_id: (200 - i) % 37,
            family_name: None,
            centroid_seq_id: i,
            centroid_accession: format!("ACC_{i}"),
            centroid_description: String::new(),
            centroid_tax_id: Some(9606),
            centroid_taxon_label: None,
            alignment_score: score,
            bit_score,
            e_value,
            pct_id_to_query: u8::try_from(50 + (i % 10)).unwrap_or(50),
            pct_id_aligned: 60,
            core_pct_id: 60,
            cov_query: u8::try_from(70 + (i % 8)).unwrap_or(70),
            cov_target: 75,
            query_span: pvault_core::types::ConstructSpan1::from_raw_1based(1, 100)
                .expect("1..=100"),
            centroid_span: pvault_core::types::CentroidColSpan1::from_raw_1based(1, 100)
                .expect("1..=100"),
            centroid_len: u16::try_from(120 + (i % 12)).unwrap_or(120),
            aln_len: 100,
            matches_1d: 60,
            mismatches_1d: 40,
            gap_opens: 0,
            cigar: "100M".to_owned(),
            member_count: 1 + (i % 20),
            has_3d: false,
            exact_member_match: false,
            exact_member_seq_id: None,
            exact_member_accession: None,
            best_member_seq_id: None,
            best_member_accession: None,
            best_member_pct_id: None,
        }
    };

    let base_hits: Vec<HomologClusterHitDto> = (0..120).map(make_hit).collect();
    for order in [
        HomologSortOrder::ScoreDesc,
        HomologSortOrder::PctIdDesc,
        HomologSortOrder::CovQueryDesc,
        HomologSortOrder::MemberCountDesc,
        HomologSortOrder::CentroidLenAsc,
        HomologSortOrder::CentroidLenDesc,
    ] {
        // Compare N=120 (compact key-index + cycle permutation path) against reference sort_by
        let mut actual = base_hits.clone();
        order.sort_clusters(&mut actual);

        let mut expected = base_hits.clone();
        expected.sort_by(|a, b| {
            let mut pair = [a.clone(), b.clone()];
            order.sort_clusters(&mut pair);
            if pair[0].centroid_seq_id == a.centroid_seq_id {
                core::cmp::Ordering::Less
            } else {
                core::cmp::Ordering::Greater
            }
        });

        let actual_ids: Vec<u32> = actual.iter().map(|h| h.centroid_seq_id).collect();
        let expected_ids: Vec<u32> = expected.iter().map(|h| h.centroid_seq_id).collect();
        assert_eq!(
            actual_ids, expected_ids,
            "HomologSortOrder::{order:?} parity mismatch"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Exhaustive bitwise parity test across all 8 FilterClusterSortOrder variants on Range A + Range B + federated merge"
)]
fn test_all_8_filter_cluster_sort_orders_bitwise_parity_with_oracle() -> anyhow::Result<()> {
    use crate::dsl::{FilterClusterSortOrder, MAX_SORT_WINDOW};
    use crate::service::discovery::{
        FederatedClusterFilterPageRequest, federated_filter_clusters_with_summary,
        validate_cluster_sort_window,
    };

    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID MultiFamA\n",
        "#=GF AC PF00301.1\n",
        "#=GS A1_HUMAN/1-16 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS A2_HUMAN/1-15 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS A3_MOUSE/1-14 DE Tax=Mus musculus TaxID=10090\n",
        "A1_HUMAN/1-16 ACDEFGHIKLMNPQRS\n",
        "A2_HUMAN/1-15 ACDEFGHIKLMNPQR-\n",
        "A3_MOUSE/1-14 ACDEFGHIKLMNPQ--\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID MultiFamB\n",
        "#=GF AC PF00302.1\n",
        "#=GS B1_HUMAN/1-12 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS B2_HUMAN/1-12 DE Tax=Homo sapiens TaxID=9606\n",
        "#=GS B3_HUMAN/1-12 DE Tax=Homo sapiens TaxID=9606\n",
        "B1_HUMAN/1-12 WWWWWWWWWWWW\n",
        "B2_HUMAN/1-12 DDDDDDDDDDDD\n",
        "B3_HUMAN/1-12 EEEEEEEEEEEE\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SingleC\n",
        "#=GF AC PF00303.1\n",
        "#=GS S1_HUMAN/1-10 DE Tax=Homo sapiens TaxID=9606\n",
        "S1_HUMAN/1-10 KKKKKKKKKK\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SingleD\n",
        "#=GF AC PF00304.1\n",
        "#=GS S2_HUMAN/1-20 DE Tax=Homo sapiens TaxID=9606\n",
        "S2_HUMAN/1-20 VVVVVVVVVVIIIIIIIIII\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SingleE\n",
        "#=GF AC PF00305.1\n",
        "#=GS S3_MOUSE/1-8 DE Tax=Mus musculus TaxID=10090\n",
        "S3_MOUSE/1-8  GGGGGGGG\n",
        "//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("cluster_sort_parity.pvault");
    writer.finish(&vault_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let service = VaultService::new(Arc::clone(&reader));
    let human_bm = service.evaluate_filter_expr(&FilterExpr::parse("tax_id = 9606")?)?;
    let all_bm = service.evaluate_filter_expr(&FilterExpr::All)?;

    let cluster_sorts = [
        FilterClusterSortOrder::ClusterIdAsc,
        FilterClusterSortOrder::ClusterIdDesc,
        FilterClusterSortOrder::MatchedMembersDesc,
        FilterClusterSortOrder::MatchedMembersAsc,
        FilterClusterSortOrder::MembersDesc,
        FilterClusterSortOrder::MembersAsc,
        FilterClusterSortOrder::CentroidLenDesc,
        FilterClusterSortOrder::CentroidLenAsc,
    ];

    for bm in [&human_bm, &all_bm] {
        let baseline_all = service.materialize_filtered_cluster_page(
            bm,
            0,
            100,
            FilterClusterSortOrder::ClusterIdAsc,
        );
        for csort in cluster_sorts {
            let mut expected = baseline_all.clone();
            expected.sort_by(|a, b| csort.compare_records(a, b));

            for &(offset, limit) in &[(0u64, 10u16), (0, 2), (1, 2), (2, 5), (0, 0), (10, 3)] {
                let actual = service.materialize_filtered_cluster_page(bm, offset, limit, csort);
                let start = usize::try_from(offset).unwrap().min(expected.len());
                let end = start.saturating_add(usize::from(limit)).min(expected.len());
                let actual_pairs: Vec<(u32, u32)> = actual
                    .iter()
                    .map(|r| (r.cluster_id.get(), r.matched_member_count))
                    .collect();
                let expected_pairs: Vec<(u32, u32)> = expected[start..end]
                    .iter()
                    .map(|r| (r.cluster_id.get(), r.matched_member_count))
                    .collect();
                assert_eq!(
                    actual_pairs, expected_pairs,
                    "Cluster sort parity mismatch for csort={csort:?}, offset={offset}, limit={limit}"
                );
            }
        }
    }

    // Federated two-vault ordinal parity for `ClusterIdDesc` (unbounded, reverse-vault order
    // matching `seq_id_desc`) + ranked merge parity & MAX_SORT_WINDOW guard for `MembersAsc`.
    let services = vec![("vault_a", service.clone()), ("vault_b", service.clone())];
    let spec = MetadataFilterSpec::new(FilterExpr::parse("tax_id = 9606")?);
    let (_, fed_base) = federated_filter_clusters_with_summary(
        &services,
        &spec,
        FederatedClusterFilterPageRequest::new(0, 100, FilterClusterSortOrder::ClusterIdAsc),
    )?;
    assert!(
        validate_cluster_sort_window(MAX_SORT_WINDOW, 1, FilterClusterSortOrder::ClusterIdDesc)
            .is_ok(),
        "ClusterIdDesc is an unbounded ordinal sort and must allow deep pagination past MAX_SORT_WINDOW"
    );
    let expected_desc: Vec<(Option<&str>, u32, u32)> = fed_base
        .iter()
        .rev()
        .map(|r| (r.vault.as_deref(), r.cluster_id.get(), r.member_count))
        .collect();
    let (_, actual_desc) = federated_filter_clusters_with_summary(
        &services,
        &spec,
        FederatedClusterFilterPageRequest::new(1, 5, FilterClusterSortOrder::ClusterIdDesc),
    )?;
    let actual_desc_keys: Vec<(Option<&str>, u32, u32)> = actual_desc
        .iter()
        .map(|r| (r.vault.as_deref(), r.cluster_id.get(), r.member_count))
        .collect();
    assert_eq!(
        actual_desc_keys,
        expected_desc[1..6],
        "Federated ClusterIdDesc must preserve reverse-vault ordinal order without interleaving"
    );
    let summary_free_desc = federated_materialize_filtered_cluster_page(
        &services,
        &spec,
        FederatedClusterFilterPageRequest::new(1, 5, FilterClusterSortOrder::ClusterIdDesc),
    )?;
    let sf_desc_keys: Vec<(Option<&str>, u32, u32)> = summary_free_desc
        .iter()
        .map(|r| (r.vault.as_deref(), r.cluster_id.get(), r.member_count))
        .collect();
    assert_eq!(sf_desc_keys, expected_desc[1..6]);

    assert!(
        validate_cluster_sort_window(MAX_SORT_WINDOW, 1, FilterClusterSortOrder::MembersAsc)
            .is_err()
    );
    let mut expected_members = fed_base.clone();
    expected_members.sort_by(|a, b| FilterClusterSortOrder::MembersAsc.compare_records(a, b));
    let (_, actual_members) = federated_filter_clusters_with_summary(
        &services,
        &spec,
        FederatedClusterFilterPageRequest::new(1, 5, FilterClusterSortOrder::MembersAsc),
    )?;
    let actual_members_keys: Vec<(Option<&str>, u32, u32)> = actual_members
        .iter()
        .map(|r| (r.vault.as_deref(), r.cluster_id.get(), r.member_count))
        .collect();
    let expected_members_keys: Vec<(Option<&str>, u32, u32)> = expected_members[1..6]
        .iter()
        .map(|r| (r.vault.as_deref(), r.cluster_id.get(), r.member_count))
        .collect();
    assert_eq!(
        actual_members_keys, expected_members_keys,
        "Federated cluster sort parity mismatch for MembersAsc"
    );

    Ok(())
}

#[test]
fn test_topk_u64_selector_merge_associativity_and_parity() {
    use pvault_core::sort::TopKU64Selector;

    let mut seq_sel = TopKU64Selector::with_capacity(16);
    let mut part_a = TopKU64Selector::with_capacity(16);
    let mut part_b = TopKU64Selector::with_capacity(16);
    let mut part_c = TopKU64Selector::with_capacity(16);

    for raw_id in 0..600_u32 {
        let primary = ((raw_id.wrapping_mul(2_654_435_761)) >> 24) % 37;
        seq_sel.push(primary, raw_id);
        match raw_id % 3 {
            0 => part_a.push(primary, raw_id),
            1 => part_b.push(primary, raw_id),
            _ => part_c.push(primary, raw_id),
        }
    }

    let merged = part_a.merge(part_b).merge(part_c);
    assert_eq!(
        seq_sel.clone().into_page(0, 16),
        merged.clone().into_page(0, 16)
    );
    assert_eq!(
        seq_sel.into_id_sorted_usize_vec(),
        merged.into_id_sorted_usize_vec()
    );
}

#[test]
fn test_cross_vault_dedup_set_and_vault_provenance_policy() -> anyhow::Result<()> {
    let mut dedup = CrossVaultDedupSet::with_capacity(4);
    assert!(dedup.insert("P99901/1-20", 20));
    assert!(
        !dedup.insert("P99901/1-20", 20),
        "duplicate (accession, seq_len) must be rejected without allocating"
    );
    assert!(
        dedup.insert("P99901/1-20", 21),
        "distinct seq_len for same accession must be retained"
    );

    let sto_a = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamA\n",
        "#=GF AC PF00101.1\n",
        "SHARED_ACC/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "ONLY_A/1-20     ACDEFGHIKLMNPQRSTVWF\n",
        "//\n"
    );
    let sto_b = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamB\n",
        "#=GF AC PF00102.1\n",
        "SHARED_ACC/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "ONLY_B/1-20     ACDEFGHIKLMNPQRSTVWA\n",
        "//\n"
    );
    let tmp = tempfile::tempdir()?;
    let path_a = tmp.path().join("vault_a.pvault");
    let path_b = tmp.path().join("vault_b.pvault");

    let mut w_a = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_a.as_bytes()), |c| w_a.add_cluster(c))?;
    w_a.finish(&path_a)?;

    let mut w_b = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_b.as_bytes()), |c| w_b.add_cluster(c))?;
    w_b.finish(&path_b)?;

    let svc_a = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &path_a,
    )?)?));
    let svc_b = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &path_b,
    )?)?));

    // Single-target OmitWhenSingleVault leaves `record.vault == None`
    let single_targets = ResolvedVaultTargets::single("vault_a", svc_a.clone())
        .with_provenance_policy(VaultProvenancePolicy::OmitWhenSingleVault);
    let single_hits = single_targets.lookup(
        LookupQuery::AccessionPrefix {
            prefix: "SHARED",
            limit: NonZeroU32::new(10).unwrap(),
        },
        FederatedDedupMode::DeduplicateByAccessionAndLength,
        crate::service::LookupEnrichment::FastSoa,
    )?;
    assert_eq!(single_hits.len(), 1);
    assert_eq!(single_hits[0].vault, None);

    // Multi-target AlwaysTagVaultName deduplicates SHARED_ACC/1-20 and stamps `record.vault == Some(...)`
    let multi_targets = ResolvedVaultTargets::new(
        "group_ab",
        vec![("vault_a".to_owned(), svc_a), ("vault_b".to_owned(), svc_b)],
    );
    let multi_hits = multi_targets.lookup(
        LookupQuery::AccessionPrefix {
            prefix: "",
            limit: NonZeroU32::new(10).unwrap(),
        },
        FederatedDedupMode::DeduplicateByAccessionAndLength,
        crate::service::LookupEnrichment::FastSoa,
    )?;
    assert_eq!(
        multi_hits.len(),
        3,
        "SHARED_ACC/1-20 must be deduplicated across vault_a and vault_b"
    );
    assert!(multi_hits.iter().all(|r| r.vault.is_some()));

    Ok(())
}

#[test]
fn test_federated_homolog_search_similarity_sorting_and_seed_bridging() -> anyhow::Result<()> {
    use crate::reader::HomologSearchParams;
    use crate::service::discovery::federated_search_homologs;
    use pvault_core::search::HomologSearchPassMode;

    // Vault A has a close homolog (100% identity) and a moderate homolog (75% identity) that bridges
    // to a more distant companion homolog in Vault B.
    let sto_a = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamExact\n",
        "#=GF AC PF00901.1\n",
        "EXACT_A/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamBridge\n",
        "#=GF AC PF00902.1\n",
        "BRIDGE_A/1-20 ACDEFGHIKLMNPQRSAAAA\n",
        "//\n"
    );
    let sto_b = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID FamComp\n",
        "#=GF AC PF00903.1\n",
        "COMP_B/1-20 ACDEFGHIKLMNAAAAAAAA\n",
        "//\n"
    );
    let tmp = tempfile::tempdir()?;
    let path_a = tmp.path().join("hom_a.pvault");
    let path_b = tmp.path().join("hom_b.pvault");

    let mut w_a = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_a.as_bytes()), |c| w_a.add_cluster(c))?;
    w_a.finish(&path_a)?;

    let mut w_b = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_b.as_bytes()), |c| w_b.add_cluster(c))?;
    w_b.finish(&path_b)?;

    let svc_a = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &path_a,
    )?)?));
    let svc_b = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &path_b,
    )?)?));

    let services = vec![("vault_a", svc_a), ("vault_b", svc_b)];
    let params = HomologSearchParams {
        min_pct_id: 50,
        pass_mode: HomologSearchPassMode::TwoPassAdaptive,
        ..HomologSearchParams::default()
    };
    let dto = federated_search_homologs(
        &services,
        "ACDEFGHIKLMNPQRSTVWY",
        &params,
        &MetadataFilterSpec::default(),
        NonZeroU32::new(10).unwrap(),
        FederatedDedupMode::DeduplicateByAccessionAndLength,
    )?;

    assert_eq!(dto.clusters.len(), 3);
    // Verify descending similarity ordering: EXACT_A (100%) -> BRIDGE_A (80%) -> COMP_B (65%)
    assert_eq!(dto.clusters[0].centroid_accession, "EXACT_A/1-20");
    assert_eq!(dto.clusters[1].centroid_accession, "BRIDGE_A/1-20");
    assert_eq!(dto.clusters[2].centroid_accession, "COMP_B/1-20");
    assert!(dto.clusters[0].alignment_score >= dto.clusters[1].alignment_score);
    assert!(dto.clusters[1].alignment_score >= dto.clusters[2].alignment_score);
    Ok(())
}

#[test]
fn test_coverage_aware_range_ids_two_pass_and_hhfilter_export_decile_waterfill()
-> anyhow::Result<()> {
    use crate::colabfold::select_coverage_aware_range_ids;
    use crate::reader::{MsaExportQuery, MsaHeaderFormat, MsaSubsamplingMode, VaultExportExt};
    use std::fmt::Write as _;

    // Build a multi-member cluster with 40 members spanning high -> lower identity to centroid
    let base_seq = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID LargeDecileFam\n#=GF AC PF00999.1\n");
    for i in 0..40usize {
        let mut seq = base_seq.to_vec();
        // Mutate up to i/2 positions to create an identity gradient across deciles
        seq[..(i / 2).min(20)].fill(b'A');
        let s_str = std::str::from_utf8(&seq).unwrap();
        let _ = writeln!(sto, "MEM_{i:02}/1-40 {s_str}");
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("decile.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&path)?;

    let reader = VaultReader::open(LocalMmapStorage::open(&path)?)?;
    let cid = ClusterId::new(0).unwrap();
    let meta = reader.index_view().cluster_meta(cid).unwrap();
    let empty_bm = RoaringBitmap::new();

    let sel = select_coverage_aware_range_ids(&reader, cid, &meta, 100, 12, &empty_bm);
    assert_eq!(sel.len(), 12);
    assert_eq!(
        sel[0], meta.first_seq_id,
        "Centroid must always be anchored first"
    );
    assert!(
        sel.windows(2).all(|w| w[0] < w[1]),
        "Two-pass coverage-aware selection must emit strictly ascending SeqIds"
    );

    let rows = reader.export_cluster_a3m_subsampled(
        &MsaExportQuery {
            cluster_id: cid,
            max_rows: NonZeroU32::new(16),
            header_format: MsaHeaderFormat::Accession,
            ..Default::default()
        },
        MsaSubsamplingMode::MaxDiversityHhfilter {
            max_seq_identity: Percentage::new(90).unwrap(),
            target_depth: std::num::NonZeroU16::new(8).unwrap(),
        },
    )?;
    let centroid_seq_id = SeqId::new(meta.first_seq_id).unwrap();
    let expected_hdr = reader.format_member_a3m_header(centroid_seq_id, MsaHeaderFormat::Accession);
    // Strict HH-suite3 -id 90 never backfills rejected >90% sequences when fewer than target_depth
    // mutually non-redundant members exist in the 40-aa cluster.
    assert!(
        (2..=8).contains(&rows.len()),
        "Expected 2..=8 strictly <=90%-id rows, got {}",
        rows.len()
    );
    assert_eq!(rows[0].seq_id, Some(centroid_seq_id));
    assert_eq!(rows[0].header, expected_hdr);
    for i in 0..rows.len() {
        for j in (i + 1)..rows.len() {
            let id =
                pvault_core::simd::a3m_match_identity_pct(&rows[i].a3m_ascii, &rows[j].a3m_ascii);
            assert!(
                id <= 90,
                "Strict hhfilter -id 90 violated by pair ({i}, {j}): {id}%"
            );
        }
    }
    Ok(())
}

#[test]
fn test_federated_tandem_repeat_preserves_disjoint_spans_and_deduplicates_seq_counts()
-> anyhow::Result<()> {
    use crate::reader::HomologSearchParams;
    use crate::service::discovery::federated_search_homologs;

    let repeat_unit = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID WD40_Repeat\n#=GF AC PF00400.1\nREP1_HUMAN/1-56 {repeat_unit}\nREP2_MOUSE/1-56 {repeat_unit}\n//\n"
    );
    let tmp = tempfile::tempdir()?;
    let path_a = tmp.path().join("rep_a.pvault");
    let path_b = tmp.path().join("rep_b.pvault");

    let mut w_a = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w_a.add_cluster(c))?;
    w_a.finish(&path_a)?;

    let mut w_b = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w_b.add_cluster(c))?;
    w_b.finish(&path_b)?;

    let svc_a = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &path_a,
    )?)?));
    let svc_b = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &path_b,
    )?)?));

    let query = format!("{repeat_unit}GGGGSGGGGSGG{repeat_unit}");
    let single = svc_a.search_homologs_with_params(
        &query,
        &HomologSearchParams {
            min_pct_id: 30,
            ..Default::default()
        },
        &MetadataFilterSpec::default(),
        NonZeroU32::new(10).unwrap(),
    )?;
    assert_eq!(single.dto.clusters.len(), 2);
    assert_eq!(
        single.dto.total_homolog_seqs, 2,
        "Repeat cluster member_count (2) must be counted once in total_homolog_seqs"
    );
    assert_eq!(single.matched_bitmap.len(), 2);

    let services = vec![("vault_a", svc_a), ("vault_b", svc_b)];
    let fed = federated_search_homologs(
        &services,
        &query,
        &HomologSearchParams {
            min_pct_id: 30,
            ..Default::default()
        },
        &MetadataFilterSpec::default(),
        NonZeroU32::new(10).unwrap(),
        FederatedDedupMode::DeduplicateByAccessionAndLength,
    )?;
    assert_eq!(
        fed.clusters.len(),
        2,
        "Cross-vault dedup must collapse identical repeat spans across vaults while preserving both disjoint repeats"
    );
    let mut spans: Vec<(u16, u16)> = fed
        .clusters
        .iter()
        .map(|c| (c.query_span.start_1based(), c.query_span.end_1based()))
        .collect();
    spans.sort_unstable();
    assert_eq!(spans, vec![(1, 56), (69, 124)]);
    Ok(())
}

#[test]
fn test_federated_multikey_offset_pagination_zero_duplicates() -> anyhow::Result<()> {
    use crate::dsl::{FilterExpr, FilterPageRequest, FilterSortChain, FilterSortOrder};
    use std::collections::HashSet;
    use std::fmt::Write as _;

    let tmp = tempfile::tempdir()?;
    let build_vault = |name: &str,
                       len_base: usize,
                       acid_bias: bool|
     -> anyhow::Result<VaultService<LocalMmapStorage>> {
        let mut sto = String::new();
        for i in 0..45usize {
            let core = if acid_bias { "DEDK" } else { "ALVG" };
            let seq = format!("{}{}", core.repeat(5 + (i % 7)), "A".repeat(len_base + i));
            let _ = writeln!(
                sto,
                "# STOCKHOLM 1.0\n#=GF ID {name}Fam{i}\n#=GF AC PF97{i:03}.1\n#=GS {name}_{i:02} DE Seq {i} TaxID=9606\n{name}_{i:02} {seq}\n//"
            );
        }
        let path = tmp.path().join(format!("{name}.pvault"));
        let mut w = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
        w.finish(&path)?;
        Ok(VaultService::new(Arc::new(VaultReader::open(
            LocalMmapStorage::open(&path)?,
        )?)))
    };

    let svc_a = build_vault("VA", 10, true)?;
    let svc_b = build_vault("VB", 12, false)?;
    let services = [("vault_a", svc_a), ("vault_b", svc_b)];

    for wire in ["tm_helices_asc,len_desc", "gravy_asc,len_desc"] {
        let chain = FilterSortChain::parse_str(wire).unwrap();
        let full_spec = MetadataFilterSpec::new(FilterExpr::All)
            .with_page(FilterPageRequest::new(0, 75, chain.primary()).with_sort_chain(chain));
        let full = federated_filter_metadata_with_summary(&services, &full_spec)?.records;
        assert_eq!(full.len(), 75);

        let page0_spec = MetadataFilterSpec::new(FilterExpr::All)
            .with_page(FilterPageRequest::new(0, 5, chain.primary()).with_sort_chain(chain));
        let page0 = federated_filter_metadata_with_summary(&services, &page0_spec)?.records;

        let page70 = FilterPageRequest::new(70, 5, chain.primary()).with_sort_chain(chain);
        let page70_spec = MetadataFilterSpec::new(FilterExpr::All).with_page(page70);
        let sum70 = federated_filter_metadata_with_summary(&services, &page70_spec)?.records;
        let mat70 = federated_materialize_filtered_seq_page(&services, &page70_spec, page70)?;
        let fasta70 = String::from_utf8(federated_export_filtered_fasta(
            &services,
            &page70_spec,
            page70,
        )?)?;
        let fasta_accs: Vec<&str> = fasta70
            .lines()
            .filter_map(|l| l.strip_prefix('>'))
            .map(|h| h.split_whitespace().next().unwrap_or(""))
            .collect();

        let expected: Vec<(&str, u32)> = full[70..75]
            .iter()
            .map(|r| (r.accession.as_str(), r.seq_id.get()))
            .collect();
        let actual_sum: Vec<(&str, u32)> = sum70
            .iter()
            .map(|r| (r.accession.as_str(), r.seq_id.get()))
            .collect();
        let actual_mat: Vec<(&str, u32)> = mat70
            .iter()
            .map(|r| (r.accession.as_str(), r.seq_id.get()))
            .collect();
        assert_eq!(actual_sum, expected, "{wire}: offset=70 summary mismatch");
        assert_eq!(
            actual_mat, expected,
            "{wire}: offset=70 materialize mismatch"
        );
        assert_eq!(
            fasta_accs,
            full[70..75]
                .iter()
                .map(|r| r.accession.as_str())
                .collect::<Vec<_>>(),
            "{wire}: offset=70 FASTA mismatch"
        );

        let page0_accs: HashSet<&str> = page0.iter().map(|r| r.accession.as_str()).collect();
        for rec in &sum70 {
            assert!(
                !page0_accs.contains(rec.accession.as_str()),
                "{wire}: offset=70 duplicated Page-1 record {}",
                rec.accession
            );
        }
    }

    // P2-7: 1-key non-default sort_chain honored as single sort SSOT
    let p27_chain = FilterSortChain::from_single(FilterSortOrder::SeqLenDesc);
    let p27_page = FilterPageRequest {
        offset: 0,
        limit: 5,
        sort_chain: p27_chain,
        ..FilterPageRequest::default()
    };
    let p27 = federated_filter_metadata_with_summary(
        &services,
        &MetadataFilterSpec::new(FilterExpr::All).with_page(p27_page),
    )?;
    assert_eq!(p27.sort, FilterSortOrder::SeqLenDesc);
    assert!(p27.records.windows(2).all(|w| w[0].seq_len >= w[1].seq_len));
    Ok(())
}

fn strip_pvovf1_for_federated_legacy_test(
    src_vault_path: &std::path::Path,
    dst_vault_path: &std::path::Path,
) -> anyhow::Result<()> {
    use pvault_core::types::{PVOVF_BIOPHYS_MAGIC, SectionKind};
    use pvault_storage::format::{
        RAW_FOOTER_CRC_BYTES, RawFooter, RawHeader, RawPvpackFooter, RawPvpackHeader,
        compute_header_crc32c, compute_pvpack_footer_crc32c, compute_pvpack_header_crc32c,
        pvpack_companion_path,
    };

    let mut vault_bytes = std::fs::read(src_vault_path)?;
    let hdr_len = core::mem::size_of::<RawHeader>();
    let mut hdr: RawHeader = bytemuck::pod_read_unaligned(&vault_bytes[..hdr_len]);
    let sec6 = hdr.descriptor_mut(SectionKind::BiophysIndex);
    let s6_start = usize::try_from(sec6.offset)?;
    let s6_len = usize::try_from(sec6.byte_len)?;
    let s6_slice = &vault_bytes[s6_start..s6_start + s6_len];
    let ovf_rel = (0..s6_len / 64)
        .rev()
        .map(|i| i * 64)
        .find(|&pos| s6_slice[pos..pos + 8] == PVOVF_BIOPHYS_MAGIC)
        .ok_or_else(|| anyhow::anyhow!("PVOVF1 magic not found"))?;
    sec6.byte_len = u64::try_from(ovf_rel)?;
    sec6.crc32c = crc32c::crc32c(&s6_slice[..ovf_rel]);
    let new_hdr_crc = compute_header_crc32c(&hdr);
    hdr.descriptor_mut(SectionKind::Header).crc32c = new_hdr_crc;
    vault_bytes[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));
    let ftr_start = vault_bytes.len() - 64;
    let mut ftr: RawFooter = bytemuck::pod_read_unaligned(&vault_bytes[ftr_start..]);
    ftr.header_crc32c = new_hdr_crc;
    ftr.footer_crc32c = crc32c::crc32c(&bytemuck::bytes_of(&ftr)[..RAW_FOOTER_CRC_BYTES]);
    vault_bytes[ftr_start..].copy_from_slice(bytemuck::bytes_of(&ftr));
    std::fs::write(dst_vault_path, &vault_bytes)?;

    let src_pack = pvpack_companion_path(src_vault_path);
    if src_pack.exists() {
        let mut pack_bytes = std::fs::read(&src_pack)?;
        let mut pack_hdr: RawPvpackHeader = bytemuck::pod_read_unaligned(&pack_bytes[..64]);
        pack_hdr.header_crc32c = new_hdr_crc;
        pack_hdr.pack_header_crc32c = compute_pvpack_header_crc32c(&pack_hdr);
        pack_bytes[..64].copy_from_slice(bytemuck::bytes_of(&pack_hdr));
        let pack_ftr_start = pack_bytes.len() - 64;
        let mut pack_ftr: RawPvpackFooter =
            bytemuck::pod_read_unaligned(&pack_bytes[pack_ftr_start..]);
        pack_ftr.header_crc32c = new_hdr_crc;
        pack_ftr.footer_crc32c = compute_pvpack_footer_crc32c(&pack_ftr);
        pack_bytes[pack_ftr_start..].copy_from_slice(bytemuck::bytes_of(&pack_ftr));
        std::fs::write(pvpack_companion_path(dst_vault_path), &pack_bytes)?;
    }
    Ok(())
}

fn write_single_chain_afdb_p3d(
    p3d_path: &std::path::Path,
    acc: &str,
    sec: &str,
    seq: &str,
    plddt: u8,
) -> anyhow::Result<
    Arc<pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>>,
> {
    use core::f32::consts::PI;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, Residue, StructureSource, TaxId};
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};

    let residues: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
    let ang = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); residues.len()];
    let atoms = synthesize_ideal_backbone(&residues, &ang);
    let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?
        .with_quality_q(vec![plddt; residues.len()])?;
    let mut pw = StructureVaultWriter::new();
    pw.add_chain(P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: Some(sec.to_owned()),
        description: format!("Fed 3D {acc}"),
        tax_id: TaxId::new(9606),
        residues: residues.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len())?).unwrap(),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: plddt,
        col1_worst_quality_q: plddt.saturating_sub(5),
        states_3di: extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    pw.finish(p3d_path)?;
    Ok(Arc::new(StructureVaultReader::open_path(p3d_path)?))
}

#[test]
fn test_federated_p3d_sort_and_mixed_pvovf1_legacy_sentinel_parity() -> anyhow::Result<()> {
    use crate::dsl::{FilterExpr, FilterPageRequest, FilterSortChain, FilterSortOrder};

    let tmp = tempfile::tempdir()?;

    // 1. Mixed PVOVF1 vault (IDR=304) + Legacy vault with SINGLE sentinel row (IDR=400)
    let idr_304 = "GSQN".repeat(76);
    let idr_400 = "GSQN".repeat(100);
    let short_seq = "ACDEFGHIKLMNPQRSTVWY".repeat(3);

    let p_ovf = tmp.path().join("fed_ovf.pvault");
    let sto_ovf = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID OvfV1\n#=GF AC PF98001.1\nOVF_304 {idr_304}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID OvfV2\n#=GF AC PF98002.1\nOVF_SHORT {short_seq}\n//\n"
        ),
        idr_304 = idr_304,
        short_seq = short_seq,
    );
    let mut w1 = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_ovf.as_bytes()), |c| w1.add_cluster(c))?;
    w1.finish(&p_ovf)?;

    let p_leg_src = tmp.path().join("fed_leg_src.pvault");
    let p_leg = tmp.path().join("fed_leg.pvault");
    let sto_leg = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID LegV1\n#=GF AC PF98003.1\nLEG_400 {idr_400}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID LegV2\n#=GF AC PF98004.1\nLEG_SHORT {short_seq}\n//\n"
        ),
        idr_400 = idr_400,
        short_seq = short_seq,
    );
    let mut w2 = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_leg.as_bytes()), |c| w2.add_cluster(c))?;
    w2.finish(&p_leg_src)?;
    strip_pvovf1_for_federated_legacy_test(&p_leg_src, &p_leg)?;

    let p3d_reader = write_single_chain_afdb_p3d(
        &tmp.path().join("fed_only_one.p3d"),
        "AF-OVF_SHORT-F1",
        "OVF_SHORT",
        &short_seq,
        90,
    )?;
    let svc_ovf = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &p_ovf,
    )?)?))
    .with_structure_vault(p3d_reader);
    let svc_leg = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &p_leg,
    )?)?));
    assert!(
        svc_leg
            .reader()
            .index_view()
            .soa_biophys()
            .unwrap()
            .overflow()
            .is_none()
    );

    let services = [("v_ovf", svc_ovf), ("v_leg", svc_leg)];

    // Mixed PVOVF1 + legacy single-sentinel IDR sort: LEG_400 MUST beat OVF_304!
    let idr_res = federated_filter_metadata_with_summary(
        &services,
        &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
            0,
            10,
            FilterSortOrder::LongestIdrDesc,
        )),
    )?;
    assert_eq!(idr_res.records[0].accession, "LEG_400");
    assert_eq!(idr_res.records[1].accession, "OVF_304");

    // Heterogeneous federated .p3d sort (one vault has .p3d, one has none): OVF_SHORT ranks #1!
    let p3d_res = federated_filter_metadata_with_summary(
        &services,
        &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
            0,
            10,
            FilterSortOrder::PlddtDesc,
        )),
    )?;
    assert_eq!(p3d_res.records[0].accession, "OVF_SHORT");

    // Federated continuous f32 + .p3d tail sort (`gravy_asc,plddt_desc`): tied GRAVY between OVF_SHORT and LEG_SHORT must pick OVF_SHORT!
    let chain_gp = FilterSortChain::parse_str("gravy_asc,plddt_desc").unwrap();
    let gp_res = federated_filter_metadata_with_summary(
        &services,
        &MetadataFilterSpec::parse_where(Some("len = 60"))?
            .with_page(FilterPageRequest::new(0, 10, chain_gp.primary()).with_sort_chain(chain_gp)),
    )?;
    assert_eq!(gp_res.records.len(), 2);
    assert_eq!(gp_res.records[0].accession, "OVF_SHORT");
    assert_eq!(gp_res.records[1].accession, "LEG_SHORT");
    Ok(())
}

fn build_pfam_and_unannotated_arch_services(
    dir: &std::path::Path,
) -> anyhow::Result<(
    VaultService<LocalMmapStorage>,
    VaultService<LocalMmapStorage>,
)> {
    use pvault_core::types::Residue;
    use pvault_storage::writer::{IngestCluster, IngestMember};

    let sto_pfam = concat!(
        "# STOCKHOLM 1.0\n#=GF ID SH2\n#=GF AC PF00017.1\n",
        "#=GS P00519/1-20 DE Abl SH2 TaxID=9606\n",
        "P00519/1-20 ACDEFGHIKLMNPQRSTVWY\n//\n",
        "# STOCKHOLM 1.0\n#=GF ID Pkinase\n#=GF AC PF00069.1\n",
        "#=GS P00519/30-50 DE Abl Kinase TaxID=9606\n",
        "P00519/30-50 ACDEFGHIKLMNPQRSTVWY\n//\n",
        "# STOCKHOLM 1.0\n#=GF ID OtherFam\n#=GF AC PF00999.1\n",
        "#=GS Q99999/1-40 DE Other TaxID=9606\n",
        "Q99999/1-40 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n//\n"
    );
    let pfam_path = dir.join("arch_pfam.pvault");
    let mut wp = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_pfam.as_bytes()), |c| wp.add_cluster(c))?;
    wp.finish(&pfam_path)?;

    let unann_path = dir.join("arch_unann.pvault");
    let mut wu = VaultWriter::new(TopologyMode::Monolithic);
    for (acc, seq_str) in [
        ("UNANN_SHORT", "ACDEFGHIKLMNPQRSTVWY"),
        ("UNANN_LONG", "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"),
    ] {
        let residues: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
        let seq_len = u16::try_from(residues.len())?;
        wu.add_cluster(IngestCluster {
            family_accession: String::new(),
            family_id_name: String::new(),
            centroid: residues,
            col_entropy_bins: Vec::new(),
            members: vec![IngestMember::centroid(
                acc.to_owned(),
                format!("Unannotated {acc}"),
                pvault_core::types::TaxId::new(9606),
                seq_len,
            )],
        })?;
    }
    wu.finish(&unann_path)?;

    let svc_pfam = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &pfam_path,
    )?)?));
    let svc_unann = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &unann_path,
    )?)?));
    assert!(svc_pfam.reader().metadata().family_count() > 0);
    assert_eq!(svc_unann.reader().metadata().family_count(), 0);
    Ok((svc_pfam, svc_unann))
}

#[test]
fn test_federated_domain_arch_kleene_three_valued_and_all_unsupported() -> anyhow::Result<()> {
    use crate::dsl::{FilterClusterSortOrder, FilterPageRequest, FilterSortOrder};
    use crate::service::FederatedClusterFilterPageRequest;

    let tmp = tempfile::tempdir()?;
    let (svc_pfam, svc_unann) = build_pfam_and_unannotated_arch_services(tmp.path())?;

    let mixed = [("pfam", svc_pfam), ("unann", svc_unann.clone())];
    let page = FilterPageRequest::new(0, 20, FilterSortOrder::SeqIdAsc);

    // 1. Positive `arch = 'PF00017~PF00069'` succeeds across mixed vaults (unann contributes 0)
    let pos_spec =
        MetadataFilterSpec::parse_where(Some("arch = 'PF00017~PF00069'"))?.with_page(page);
    let pos_sum = federated_filter_metadata_with_summary(&mixed, &pos_spec)?;
    assert_eq!(pos_sum.matched_seq_count, 2);
    assert!(
        pos_sum
            .records
            .iter()
            .all(|r| r.vault.as_deref() == Some("pfam"))
    );
    let (pos_csum, _) = federated_filter_clusters_with_summary(
        &mixed,
        &pos_spec,
        FederatedClusterFilterPageRequest::new(0, 10, FilterClusterSortOrder::ClusterIdAsc),
    )?;
    assert_eq!(pos_csum.matched_seq_count, 2);
    let pos_mat = federated_materialize_filtered_seq_page(&mixed, &pos_spec, page)?;
    assert_eq!(pos_mat.len(), 2);
    let pos_fasta = String::from_utf8(federated_export_filtered_fasta(&mixed, &pos_spec, page)?)?;
    assert!(pos_fasta.contains("P00519/1-20"));

    // 2. Kleene 3-valued negation: `NOT (arch = ...)`, `arch != ...`, `NOT clusters_of(arch = ...)` -> 0 from unann!
    for clause in [
        "NOT (arch = 'PF00017~PF00069')",
        "arch != 'PF00017~PF00069'",
        "NOT clusters_of(arch = 'PF00017~PF00069')",
    ] {
        let neg = federated_filter_metadata_with_summary(
            &mixed,
            &MetadataFilterSpec::parse_where(Some(clause))?.with_page(page),
        )?;
        assert!(
            neg.records
                .iter()
                .all(|r| r.vault.as_deref() != Some("unann")),
            "Kleene 3-valued logic violated for '{clause}': unannotated vault leaked rows"
        );
    }

    // 3. `arch = ... OR len >= 30` -> unann contributes ONLY UNANN_LONG
    let or_res = federated_filter_metadata_with_summary(
        &mixed,
        &MetadataFilterSpec::parse_where(Some("arch = 'PF00017~PF00069' OR len >= 30"))?
            .with_page(page),
    )?;
    let unann_or: Vec<&str> = or_res
        .records
        .iter()
        .filter(|r| r.vault.as_deref() == Some("unann"))
        .map(|r| r.accession.as_str())
        .collect();
    assert_eq!(unann_or, vec!["UNANN_LONG"]);

    // 4. `NOT (len >= 30 AND arch = 'PF00017~PF00069')` -> De Morgan -> unann contributes ONLY UNANN_SHORT (`len < 30`)
    let dm_res = federated_filter_metadata_with_summary(
        &mixed,
        &MetadataFilterSpec::parse_where(Some("NOT (len >= 30 AND arch = 'PF00017~PF00069')"))?
            .with_page(page),
    )?;
    let unann_dm: Vec<&str> = dm_res
        .records
        .iter()
        .filter(|r| r.vault.as_deref() == Some("unann"))
        .map(|r| r.accession.as_str())
        .collect();
    assert_eq!(unann_dm, vec!["UNANN_SHORT"]);

    // 5. All vaults unannotated -> must error!
    let all_unann = [("u1", svc_unann.clone()), ("u2", svc_unann)];
    assert!(federated_filter_metadata_with_summary(&all_unann, &pos_spec).is_err());
    Ok(())
}

#[test]
fn test_federated_fagin_exact_top_tax_ids_superkingdoms_and_skip_histograms() -> anyhow::Result<()>
{
    use crate::dsl::{
        FilterClusterSortOrder, FilterExpr, FilterHistogramPolicy, FilterPageRequest,
        FilterSortOrder,
    };
    use crate::service::FederatedClusterFilterPageRequest;
    use std::fmt::Write as _;

    let tmp = tempfile::tempdir()?;

    // Build Vault A & Vault B where taxon 9999 is ranked #17 (count=4) in EACH vault,
    // behind 16 vault-local taxa of count=5 each! Globally 9999 has count=8 (#1 overall!).
    let build_fagin_vault =
        |name: &str, local_tax_base: u32| -> anyhow::Result<VaultService<LocalMmapStorage>> {
            let mut sto = String::new();
            let mut idx = 0usize;
            for t in 0..16u32 {
                let tid = local_tax_base + t;
                let _ = writeln!(
                    sto,
                    "# STOCKHOLM 1.0\n#=GF ID {name}T{t}\n#=GF AC PF99{idx:03}.1"
                );
                for m in 0..5usize {
                    let _ = writeln!(sto, "#=GS {name}_T{t}_M{m} DE Local TaxID={tid}");
                }
                for m in 0..5usize {
                    let _ = writeln!(sto, "{name}_T{t}_M{m} ACDEFGHIKLMNPQRSTVWY");
                }
                let _ = writeln!(sto, "//");
                idx += 1;
            }
            // Global hidden winner: TaxID=9999 with 4 seqs in each vault (#17 locally, #1 globally = 8!)
            let _ = writeln!(
                sto,
                "# STOCKHOLM 1.0\n#=GF ID {name}Hidden\n#=GF AC PF99{idx:03}.1"
            );
            for m in 0..4usize {
                let _ = writeln!(sto, "#=GS {name}_WIN_{m} DE Hidden TaxID=9999");
            }
            for m in 0..4usize {
                let _ = writeln!(sto, "{name}_WIN_{m} ACDEFGHIKLMNPQRSTVWY");
            }
            let _ = writeln!(sto, "//");
            idx += 1;
            // Tie-break test taxon: TaxID=500 (smaller ascending tax_id than 1000+/2000+) with 3 seqs in each vault (=6 globally, #2!)
            let _ = writeln!(
                sto,
                "# STOCKHOLM 1.0\n#=GF ID {name}Tie\n#=GF AC PF99{idx:03}.1"
            );
            for m in 0..3usize {
                let _ = writeln!(sto, "#=GS {name}_TIE_{m} DE Tie TaxID=500");
            }
            for m in 0..3usize {
                let _ = writeln!(sto, "{name}_TIE_{m} ACDEFGHIKLMNPQRSTVWY");
            }
            let _ = writeln!(sto, "//");

            let path = tmp.path().join(format!("{name}.pvault"));
            let mut w = VaultWriter::new(TopologyMode::Monolithic);
            parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
            w.finish(&path)?;
            Ok(VaultService::new(Arc::new(VaultReader::open(
                LocalMmapStorage::open(&path)?,
            )?)))
        };

    let svc_a = build_fagin_vault("FA", 1001)?;
    let svc_b = build_fagin_vault("FB", 2001)?;
    let services = [("fa", svc_a), ("fb", svc_b)];

    // 1. Protein summary endpoint: Fagin expands past L=16 and finds 9999 (count=8) #1 & 500 (count=6) #2!
    let inc_spec = MetadataFilterSpec::new(FilterExpr::All).with_page(
        FilterPageRequest::new(0, 5, FilterSortOrder::SeqIdAsc)
            .with_histograms(FilterHistogramPolicy::IncludeHistograms),
    );
    let sum = federated_filter_metadata_with_summary(&services, &inc_spec)?;
    assert_eq!(sum.top_tax_ids.len(), 5);
    assert_eq!(sum.top_tax_ids[0].tax_id.get(), 9999);
    assert_eq!(sum.top_tax_ids[0].count, 8);
    assert_eq!(sum.top_tax_ids[1].tax_id.get(), 500);
    assert_eq!(sum.top_tax_ids[1].count, 6);
    assert_eq!(sum.top_tax_ids[2].tax_id.get(), 1001);
    assert_eq!(sum.top_tax_ids[2].count, 5);
    assert!(sum.length_bucket_histogram.iter().sum::<u32>() > 0);

    // 2. Cluster summary endpoint shares exact same Fagin path!
    let (csum, _) = federated_filter_clusters_with_summary(
        &services,
        &inc_spec,
        FederatedClusterFilterPageRequest::new(0, 5, FilterClusterSortOrder::ClusterIdAsc),
    )?;
    assert_eq!(csum.top_tax_ids, sum.top_tax_ids);
    assert_eq!(csum.length_bucket_histogram, sum.length_bucket_histogram);

    // 3. SkipHistograms skips all histogram/tax work cleanly
    let skip_spec = MetadataFilterSpec::new(FilterExpr::All).with_page(
        FilterPageRequest::new(0, 5, FilterSortOrder::SeqIdAsc)
            .with_histograms(FilterHistogramPolicy::SkipHistograms),
    );
    let skipped = federated_filter_metadata_with_summary(&services, &skip_spec)?;
    assert!(skipped.top_tax_ids.is_empty());
    assert!(skipped.top_superkingdoms.is_empty());
    assert_eq!(
        skipped.length_bucket_histogram,
        [0; pvault_core::types::LengthBucket::COUNT]
    );
    Ok(())
}

fn build_h4_l3_test_vaults(
    dir: &std::path::Path,
) -> anyhow::Result<(
    VaultService<pvault_storage::backend::LocalMmapStorage>,
    VaultService<pvault_storage::backend::LocalMmapStorage>,
)> {
    use pvault_core::types::{EntropyBin, Residue, TaxId, TopologyMode};
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
    use std::io::Cursor;

    let unann_path = dir.join("unann.pvault");
    let mut w1 = VaultWriter::new(TopologyMode::Monolithic);
    let seq_res: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    for (acc, desc, tid) in [
        ("UNANN_HUM", "Human test protein", 9606u32),
        ("UNANN_MUS", "Mouse test protein", 10090u32),
        ("UNANN_ECO", "Ecoli test protein", 562u32),
    ] {
        w1.add_cluster(IngestCluster {
            family_accession: String::new(),
            family_id_name: String::new(),
            col_entropy_bins: vec![EntropyBin::Conserved; seq_res.len()],
            centroid: seq_res.clone(),
            members: vec![IngestMember::centroid(
                acc.to_owned(),
                desc.to_owned(),
                TaxId::new(tid),
                u16::try_from(seq_res.len()).expect("len"),
            )],
        })?;
    }
    w1.finish(&unann_path)?;
    let unann_svc = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &unann_path,
    )?)?));

    let pfam_sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID Pkinase_v1\n",
        "#=GF AC PF00069.1\n",
        "#=GS P00533/1-20 DE Kinase1 TaxID=9606\n",
        "#=GS P00534/1-20 DE Kinase2 TaxID=9606\n",
        "P00533/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "P00534/1-20 ACDEFGHIKLMNPQRSTVWA\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID Pkinase_v2\n",
        "#=GF AC PF00069.2\n",
        "#=GS P00535/1-20 DE Kinase3 TaxID=10090\n",
        "#=GS P00536/1-20 DE Kinase4 TaxID=10090\n",
        "P00535/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "P00536/1-20 ACDEFGHIKLMNPQRSTVWC\n",
        "//\n",
        "# STOCKHOLM 1.0\n",
        "#=GF ID SH2_dom\n",
        "#=GF AC PF00017.1\n",
        "#=GS P00537/1-20 DE SH2_1 TaxID=562\n",
        "#=GS P00538/1-20 DE SH2_2 TaxID=562\n",
        "P00537/1-20 ACDEFGHIKLMNPQRSTVWY\n",
        "P00538/1-20 ACDEFGHIKLMNPQRSTVWD\n",
        "//\n",
    );
    let pfam_path = dir.join("pfam.pvault");
    let mut w2 = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(pfam_sto.as_bytes()), |c| w2.add_cluster(c))?;
    w2.finish(&pfam_path)?;
    let pfam_svc = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &pfam_path,
    )?)?));
    Ok((unann_svc, pfam_svc))
}

#[test]
fn test_dsl_audit_h4_mixed_union_protein_kleene_3vl() -> anyhow::Result<()> {
    use crate::dsl::{FilterExpr, FilterPageRequest, FilterSortOrder};
    use crate::service::{MetadataFilterSpec, federated_filter_metadata_with_summary};

    let tmp = tempfile::tempdir()?;
    let (unann_svc, pfam_svc) = build_h4_l3_test_vaults(tmp.path())?;

    let services = [("unann", unann_svc), ("pfam", pfam_svc)];
    let q_not_prot = MetadataFilterSpec::new(FilterExpr::parse(
        "NOT protein(tax_id = 9606 AND arch = 'PF00069')",
    )?)
    .with_page(FilterPageRequest::new(0, 50, FilterSortOrder::SeqIdAsc));
    let q_not_plain = MetadataFilterSpec::new(FilterExpr::parse(
        "NOT (tax_id = 9606 AND arch = 'PF00069')",
    )?)
    .with_page(FilterPageRequest::new(0, 50, FilterSortOrder::SeqIdAsc));
    let sum_prot = federated_filter_metadata_with_summary(&services, &q_not_prot)?;
    let sum_plain = federated_filter_metadata_with_summary(&services, &q_not_plain)?;
    assert_eq!(
        sum_prot.matched_seq_count, sum_plain.matched_seq_count,
        "eval(NOT protein(P)) must equal eval(NOT (P)) in mixed-catalog UNION"
    );
    let unann_hits: Vec<&str> = sum_prot
        .records
        .iter()
        .filter(|r| r.vault.as_deref() == Some("unann"))
        .map(|r| r.accession.as_str())
        .collect();
    assert_eq!(
        unann_hits.len(),
        2,
        "expected 2 non-human unann hits, got {unann_hits:?}"
    );

    let q_not_arch = MetadataFilterSpec::new(FilterExpr::parse("NOT protein(arch = 'PF00069')")?)
        .with_page(FilterPageRequest::new(0, 50, FilterSortOrder::SeqIdAsc));
    let sum_not_arch = federated_filter_metadata_with_summary(&services, &q_not_arch)?;
    assert!(
        !sum_not_arch
            .records
            .iter()
            .any(|r| r.vault.as_deref() == Some("unann")),
        "unannotated vault must emit 0 hits for NOT protein(arch = 'PF00069')"
    );
    Ok(())
}

#[test]
fn test_dsl_audit_l3_library_hazards() -> anyhow::Result<()> {
    use crate::dsl::{FilterClusterSortOrder, FilterExpr};
    use crate::service::VaultCatalog;

    let tmp = tempfile::tempdir()?;
    let (unann_svc, pfam_svc) = build_h4_l3_test_vaults(tmp.path())?;

    // L3.1: `ClusterIdAsc` early break returns `None` for exact_total; full scan returns `Some(3)`
    let all_pfam_bm = pfam_svc.evaluate_filter_expr(&FilterExpr::All)?;
    let (keys_early, exact_early) = pfam_svc.select_ranked_cluster_top_k_keys_with_count(
        &all_pfam_bm,
        1,
        FilterClusterSortOrder::ClusterIdAsc,
    );
    assert_eq!(keys_early.len(), 1);
    assert_eq!(
        exact_early, None,
        "ClusterIdAsc early break must return None instead of truncated count"
    );
    let (keys_full, exact_full) = pfam_svc.select_ranked_cluster_top_k_keys_with_count(
        &all_pfam_bm,
        10,
        FilterClusterSortOrder::ClusterIdAsc,
    );
    assert_eq!(keys_full.len(), 3);
    assert_eq!(exact_full, Some(3));

    // L3.2: `resolve_single_arch_family_target` resolves all sibling families for stem `PF00069`
    let arch_stem_bm = pfam_svc.evaluate_filter_expr(&FilterExpr::parse("arch = 'PF00069'")?)?;
    let fam_stem_bm = pfam_svc.evaluate_filter_expr(&FilterExpr::parse("family = 'PF00069'")?)?;
    assert_eq!(
        arch_stem_bm.len(),
        4,
        "arch = 'PF00069' must match all 4 seqs across sibling PF00069.1 and PF00069.2"
    );
    assert_eq!(arch_stem_bm, fam_stem_bm);

    // L3.3: `resolve_query_vault_targets` deduplicates label_parts in lockstep with targets
    let mut catalog = VaultCatalog::new("unann", unann_svc.clone());
    catalog.insert_named_vault("unann", unann_svc);
    catalog.insert_named_vault("pfam", pfam_svc);
    let dup_resolved =
        catalog.resolve_query_vault_targets(&["unann".to_owned(), "unann".to_owned()])?;
    assert_eq!(dup_resolved.targets.len(), 1);
    assert_eq!(dup_resolved.target_label, "unann");

    Ok(())
}

#[test]
fn test_wave3_federated_explain_order_invariance_and_heterogeneous_strategy() -> anyhow::Result<()>
{
    use crate::dsl::{ExplainTopLevelStrategy, MetadataFilterSpec};
    use crate::service::discovery::federated_explain_filter_metadata;

    let tmp = tempfile::tempdir()?;
    let (unann_svc, pfam_svc) = build_h4_l3_test_vaults(tmp.path())?;
    let order_ab = vec![("unann", unann_svc.clone()), ("pfam", pfam_svc.clone())];
    let order_ba = vec![("pfam", pfam_svc), ("unann", unann_svc)];

    // 1. Heterogeneous K3 arch queries must produce identical top-level EXPLAIN DTO regardless
    //    of vault declaration order, with `top_level_strategy == FederatedHeterogeneous`.
    for (raw_q, expected_opt) in [
        ("arch = 'PF00069'", "arch = 'PF00069'"),
        (
            "arch = 'PF00069' OR tax_id = 9606",
            "arch = 'PF00069' OR tax_id = 9606",
        ),
    ] {
        let spec = MetadataFilterSpec::parse_where(Some(raw_q))?;
        let plan_ab = federated_explain_filter_metadata(&order_ab, Some("u"), &spec, Some(raw_q))?;
        let plan_ba = federated_explain_filter_metadata(&order_ba, Some("u"), &spec, Some(raw_q))?;
        assert_eq!(
            plan_ab.top_level_strategy,
            ExplainTopLevelStrategy::FederatedHeterogeneous,
            "expected FederatedHeterogeneous for `{raw_q}`"
        );
        assert_eq!(plan_ab.top_level_strategy, plan_ba.top_level_strategy);
        assert_eq!(plan_ab.raw_where, plan_ba.raw_where);
        assert_eq!(plan_ab.optimized_where, expected_opt);
        assert_eq!(plan_ab.optimized_where, plan_ba.optimized_where);
        assert!(!plan_ab.short_circuited_empty);
        assert_eq!(plan_ab.short_circuited_empty, plan_ba.short_circuited_empty);
        assert_eq!(plan_ab.applied_rewrites, plan_ba.applied_rewrites);
        assert_eq!(plan_ab.inferred_len_bounds, plan_ba.inferred_len_bounds);
        assert_eq!(plan_ab.num_seqs, plan_ba.num_seqs);
        assert_eq!(plan_ab.num_clusters, plan_ba.num_clusters);
        assert_eq!(plan_ab.sort_plan, plan_ba.sort_plan);
        assert_eq!(plan_ab.federated_vaults.len(), 2);
        assert_eq!(plan_ba.federated_vaults.len(), 2);
    }

    // 2. Also verify `raw_where = None` derives top-level `raw_where` from `spec.expr` without
    //    inheriting Vault #0's K3-rewritten expression.
    let spec_none = MetadataFilterSpec::parse_where(Some("arch = 'PF00069' OR tax_id = 9606"))?;
    let plan_none_ab = federated_explain_filter_metadata(&order_ab, Some("u"), &spec_none, None)?;
    let plan_none_ba = federated_explain_filter_metadata(&order_ba, Some("u"), &spec_none, None)?;
    assert_eq!(plan_none_ab.raw_where, "arch = 'PF00069' OR tax_id = 9606");
    assert_eq!(plan_none_ab.raw_where, plan_none_ba.raw_where);
    assert_eq!(plan_none_ab.optimized_where, plan_none_ba.optimized_where);

    // 3. Homogeneous query preserves shared `FusedAndPipeline` strategy (not FederatedHeterogeneous)
    let homo_spec = MetadataFilterSpec::parse_where(Some("len >= 5 AND gravy < 5.0"))?;
    let homo_ab = federated_explain_filter_metadata(
        &order_ab,
        Some("u"),
        &homo_spec,
        Some("len >= 5 AND gravy < 5.0"),
    )?;
    let homo_ba = federated_explain_filter_metadata(
        &order_ba,
        Some("u"),
        &homo_spec,
        Some("len >= 5 AND gravy < 5.0"),
    )?;
    assert_eq!(
        homo_ab.top_level_strategy,
        ExplainTopLevelStrategy::FusedAndPipeline
    );
    assert_eq!(homo_ab.top_level_strategy, homo_ba.top_level_strategy);
    assert_eq!(homo_ab.optimized_where, homo_ba.optimized_where);
    Ok(())
}
