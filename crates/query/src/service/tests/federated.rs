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
    let oracle_key =
        |sort: FilterSortOrder, raw_id: u32| -> u64 {
            let sid = SeqId::new(raw_id).unwrap();
            let cid = view.cluster_id_for_seq(sid).unwrap();
            let cmeta = view.cluster_meta(cid).unwrap();
            let entry = view
                .seq_entry_in_cluster(cid, cmeta.first_seq_id, sid)
                .unwrap();
            let biophys = view.seq_biophys(sid).unwrap();
            let zone = view.cluster_biophys_zone(cid).unwrap();
            let primary: u32 =
                match sort {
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
                    FilterSortOrder::CysPctAsc => u32::from(
                        pvault_core::biophysics::member_pro_pct_q(biophys.cys, entry.seq_len),
                    ),
                    FilterSortOrder::CysPctDesc => u32::from(
                        !pvault_core::biophysics::member_pro_pct_q(biophys.cys, entry.seq_len),
                    ),
                    FilterSortOrder::AromaticPctAsc => u32::from(biophys.aromatic_pct_q),
                    FilterSortOrder::AromaticPctDesc => u32::from(!biophys.aromatic_pct_q),
                    FilterSortOrder::ProPctAsc => u32::from(
                        pvault_core::biophysics::member_pro_pct_q(biophys.pro, entry.seq_len),
                    ),
                    FilterSortOrder::ProPctDesc => u32::from(
                        !pvault_core::biophysics::member_pro_pct_q(biophys.pro, entry.seq_len),
                    ),
                    FilterSortOrder::FcrAsc => u32::from(biophys.fcr_q),
                    FilterSortOrder::FcrDesc => u32::from(!biophys.fcr_q),
                    FilterSortOrder::CovAsc => u32::from(entry.cov_to_centroid),
                    FilterSortOrder::A280Asc => u32::from(biophys.a280_q),
                    FilterSortOrder::CentroidLenAsc => u32::from(cmeta.centroid_len),
                    FilterSortOrder::CentroidLenDesc => u32::from(!cmeta.centroid_len),
                    FilterSortOrder::PlddtDesc
                    | FilterSortOrder::ResolutionAsc
                    | FilterSortOrder::HingeRmsdDesc
                    | FilterSortOrder::HelixPctDesc
                    | FilterSortOrder::SheetPctDesc => {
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
    reason = "Exhaustive bitwise parity test across all 6 FilterClusterSortOrder variants on Range A + Range B"
)]
fn test_all_6_filter_cluster_sort_orders_bitwise_parity_with_oracle() -> anyhow::Result<()> {
    use crate::dsl::FilterClusterSortOrder;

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
        FilterClusterSortOrder::MatchedMembersDesc,
        FilterClusterSortOrder::MatchedMembersAsc,
        FilterClusterSortOrder::MembersDesc,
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
            expected.sort_by(|a, b| {
                let primary = match csort {
                    FilterClusterSortOrder::ClusterIdAsc => a.cluster_id.cmp(&b.cluster_id),
                    FilterClusterSortOrder::MatchedMembersDesc => {
                        b.matched_member_count.cmp(&a.matched_member_count)
                    }
                    FilterClusterSortOrder::MatchedMembersAsc => {
                        a.matched_member_count.cmp(&b.matched_member_count)
                    }
                    FilterClusterSortOrder::MembersDesc => b.member_count.cmp(&a.member_count),
                    FilterClusterSortOrder::CentroidLenDesc => b.centroid_len.cmp(&a.centroid_len),
                    FilterClusterSortOrder::CentroidLenAsc => a.centroid_len.cmp(&b.centroid_len),
                };
                primary.then_with(|| a.cluster_id.cmp(&b.cluster_id))
            });

            for &(offset, limit) in &[(0u64, 10u16), (0, 2), (1, 2), (2, 5), (0, 0), (10, 3)] {
                let actual = service.materialize_filtered_cluster_page(bm, offset, limit, csort);
                let start = usize::try_from(offset).unwrap().min(expected.len());
                let end = start.saturating_add(usize::from(limit)).min(expected.len());
                let actual_pairs: Vec<(u32, u32)> = actual
                    .iter()
                    .map(|r| (r.cluster_id, r.matched_member_count))
                    .collect();
                let expected_pairs: Vec<(u32, u32)> = expected[start..end]
                    .iter()
                    .map(|r| (r.cluster_id, r.matched_member_count))
                    .collect();
                assert_eq!(
                    actual_pairs, expected_pairs,
                    "Cluster sort parity mismatch for csort={csort:?}, offset={offset}, limit={limit}"
                );
            }
        }
    }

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
    assert_eq!(rows.len(), 8);
    assert_eq!(rows[0].seq_id, Some(centroid_seq_id));
    assert_eq!(rows[0].header, expected_hdr);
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
