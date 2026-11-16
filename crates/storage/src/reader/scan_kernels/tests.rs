use super::*;

#[test]
fn roaring_run_accumulator_matches_scalar_insert_across_container_boundaries() {
    let mut acc = RoaringRunAccumulator::new();
    let mut expected = RoaringBitmap::new();
    let mut seq_lens = vec![0u16; 140_000];
    for (i, slot) in seq_lens.iter_mut().enumerate() {
        *slot = if i % 3 == 0 || (65_500..65_600).contains(&i) {
            120
        } else {
            20
        };
        if *slot >= 80 && *slot <= 350 {
            expected.insert(u32::try_from(i).expect("fits in u32"));
        }
    }
    let iv = SeqLenInterval::try_new(80, 350).expect("valid interval");
    // Exercise unaligned spans and container boundary crossings (0..70_000 and 70_000..140_000).
    acc.flush_seq_len_bounds_span(&seq_lens, iv, 0, 17);
    acc.flush_seq_len_bounds_span(&seq_lens, iv, 17, 65_539);
    acc.flush_seq_len_bounds_span(&seq_lens, iv, 65_539, 140_000);
    let actual = acc.finish();
    assert_eq!(actual, expected);
}

#[test]
fn roaring_run_accumulator_interleaved_runs_and_blocks_preserve_bits() {
    let mut acc = RoaringRunAccumulator::new();
    let mut expected = RoaringBitmap::new();

    acc.push_range(10, 25);
    expected.insert_range(10..25);

    acc.push_chunk64_mask(64, 0xAA55_AA55_AA55_AA55);
    for bit in 0..64u32 {
        if (0xAA55_AA55_AA55_AA55u64 >> bit) & 1 != 0 {
            expected.insert(64 + bit);
        }
    }

    acc.push_id(65_535);
    expected.insert(65_535);
    acc.push_chunk64_mask(65_536, 0xF0F0_0F0F);
    for bit in 0..64u32 {
        if (0xF0F0_0F0Fu64 >> bit) & 1 != 0 {
            expected.insert(65_536 + bit);
        }
    }

    let actual = acc.finish();
    assert_eq!(actual, expected);
}

#[test]
fn roaring_run_accumulator_intra_container_alternation_and_dirty_bounds_preserve_bits() {
    let mut acc = RoaringRunAccumulator::new();
    let mut expected = RoaringBitmap::new();

    // Within container 0 (0..65_536), alternate disjoint AllMatch ranges and SomeMayMatch masks.
    acc.push_range(3, 19);
    expected.insert_range(3..19);

    acc.push_range(70, 210);
    expected.insert_range(70..210);

    acc.push_chunk64_mask(256, 0x8000_0000_0000_0001);
    expected.insert(256);
    expected.insert(256 + 63);

    acc.push_range(310, 420);
    expected.insert_range(310..420);

    // Straddle container 0 -> container 1 -> container 2 with a multi-container range,
    // then follow with a chunk64 mask and another range inside container 2.
    acc.push_range(65_500, 131_100);
    expected.insert_range(65_500..131_100);

    acc.push_chunk64_mask(131_200, 0x5555_AAAA_5555_AAAA);
    for bit in 0..64u32 {
        if (0x5555_AAAA_5555_AAAAu64 >> bit) & 1 != 0 {
            expected.insert(131_200 + bit);
        }
    }

    acc.push_range(131_300, 131_900);
    expected.insert_range(131_300..131_900);

    let actual = acc.finish();
    assert_eq!(actual, expected);
}

#[test]
fn reduce_disjoint_roaring_shards_matches_bitor_even_with_increasing_cardinality() {
    let mut s0 = RoaringBitmap::new();
    s0.insert(12);

    let mut s1 = RoaringBitmap::new();
    s1.insert_range(65_536..65_600);

    let mut s2 = RoaringBitmap::new();
    s2.insert_range(131_072..140_000);

    let mut s3 = RoaringBitmap::new();
    for id in (200_000..260_000).step_by(3) {
        s3.insert(id);
    }

    let mut expected = RoaringBitmap::new();
    for bm in [&s0, &s1, &s2, &s3] {
        expected |= bm;
    }

    let actual = reduce_disjoint_roaring_shards(vec![
        s0.clone(),
        RoaringBitmap::new(),
        s1.clone(),
        s2.clone(),
        s3.clone(),
    ]);
    assert_eq!(actual, expected);

    let pair_ab = merge_disjoint_roaring_pair(
        s0,
        merge_disjoint_roaring_pair(s1, merge_disjoint_roaring_pair(s2, s3)),
    );
    assert_eq!(pair_ab, expected);
}

#[test]
fn roaring_run_accumulator_push_id_coalesces_consecutive_ids_via_run_range() {
    let mut acc = RoaringRunAccumulator::new();
    let mut expected = RoaringBitmap::new();
    for id in [10u32, 11, 12, 13, 65_535, 65_536, 65_537, 200_000, 200_001] {
        acc.push_id(id);
        expected.insert(id);
    }
    assert_eq!(acc.finish(), expected);
}

#[test]
fn cluster_superblock_summary_bounds_pruning_preserves_matches() {
    use pvault_core::types::RawClusterDecodeMeta;

    let mut clusters = Vec::with_capacity(2_048);
    let mut seq_offsets = Vec::with_capacity(2_049);
    let mut centroid_lens = Vec::with_capacity(2_048);
    let mut decode_meta = Vec::with_capacity(2_048);
    let mut cur_seq = 0u32;
    for i in 0..2_048u32 {
        let member_count = if i < 1_024 { 2 } else { 300 };
        let centroid_len = if i < 1_024 { 100 } else { 250 };
        seq_offsets.push(cur_seq);
        centroid_lens.push(centroid_len);
        decode_meta.push(RawClusterDecodeMeta::default());
        clusters.push(RawClusterMeta {
            first_seq_id: cur_seq,
            member_count,
            centroid_len,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        });
        cur_seq += member_count;
    }
    seq_offsets.push(cur_seq);
    let delta_checkpoints = vec![0u64; 2_048usize.div_ceil(64)];
    let view = ClusterDirView::new(
        &seq_offsets,
        &centroid_lens,
        &decode_meta,
        &delta_checkpoints,
        &[],
    );

    let sbs: Vec<ClusterSuperblockSummary> = clusters
        .chunks(CLUSTER_SUPERBLOCK_STEP)
        .map(ClusterSuperblockSummary::from_cluster_chunk)
        .collect();
    assert_eq!(sbs.len(), 2);
    assert_eq!(
        sbs[0],
        ClusterSuperblockSummary {
            max_member_count: 2,
            min_centroid_len: 100,
            max_centroid_len: 100
        }
    );
    assert_eq!(
        sbs[1],
        ClusterSuperblockSummary {
            max_member_count: 300,
            min_centroid_len: 250,
            max_centroid_len: 250
        }
    );

    let bounds = ClusterMetaBounds {
        min_members: 256,
        max_members: u32::MAX,
        min_centroid_len: 200,
        max_centroid_len: 300,
    };
    assert!(bounds.is_selective_for_range_a());
    assert!(!bounds.matches_superblock(sbs[0]));
    assert!(bounds.matches_superblock(sbs[1]));

    let cfg = ClusterPass1ScanConfig {
        cluster_bounds: bounds,
        has_residual_pred: false,
        singleton_policy: SingletonScanPolicy::SkipSingletons,
    };
    let with_sb = filter_cluster_slice_full(view, &sbs, 0, cfg, &|_, _| true);
    let without_sb = filter_cluster_slice_full(view, &[], 0, cfg, &|_, _| true);
    assert_eq!(with_sb.bitmap, without_sb.bitmap);
    assert_eq!(with_sb.matched_cluster_count, 1_024);
}

fn build_singleton_soa_buffer(
    num_seqs: usize,
) -> (Vec<pvault_core::types::RawSoaBiophysHeader>, usize) {
    use pvault_core::types::{
        BiophysicsColumnId, PVSOA_BIOPHYS_MAGIC, RawBiophysColumnDesc, RawSoaBiophysHeader,
        aligned_cluster_termini_zones_byte_len, soa_cluster_termini_zones_offset,
        soa_intact_c_term_bits_offset, soa_intact_n_term_bits_offset,
    };

    let hdr_len = core::mem::size_of::<RawSoaBiophysHeader>();
    let zones_off = hdr_len + BiophysicsColumnId::COUNT * num_seqs;
    let n_bits_off = soa_intact_n_term_bits_offset(num_seqs, 0, 0);
    let c_bits_off = soa_intact_c_term_bits_offset(num_seqs, 0, 0);
    let cz_off = soa_cluster_termini_zones_offset(num_seqs, 0, 0);
    let total_len = cz_off + aligned_cluster_termini_zones_byte_len(0);
    let mut aligned: Vec<RawSoaBiophysHeader> =
        vec![bytemuck::Zeroable::zeroed(); total_len.div_ceil(hdr_len)];
    let buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned)[..total_len];
    let mut columns = [RawBiophysColumnDesc::default(); BiophysicsColumnId::COUNT];
    for (i, desc) in columns.iter_mut().enumerate() {
        desc.column_id = u8::try_from(i).expect("fits");
        desc.offset = (hdr_len + i * num_seqs) as u64;
        desc.byte_len = u32::try_from(num_seqs).expect("fits");
    }
    let hdr = RawSoaBiophysHeader {
        magic: PVSOA_BIOPHYS_MAGIC,
        num_seqs: num_seqs as u64,
        num_multi_clusters: 0,
        zones_offset: zones_off as u64,
        columns,
        intact_n_term_bits_offset: n_bits_off as u64,
        intact_c_term_bits_offset: c_bits_off as u64,
        cluster_termini_zones_offset: cz_off as u64,
        reserved: [0; 8],
    };
    buf[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));
    (aligned, total_len)
}

#[test]
fn zone_coalesce_state_64_seq_window_interleaved_clusters_parity() {
    use pvault_core::biophysics::BiophysicsMetric;
    use pvault_core::types::RawSoaBiophysHeader;

    let num_seqs = 128usize;
    let hdr_len = core::mem::size_of::<RawSoaBiophysHeader>();
    let (mut aligned, total_len) = build_singleton_soa_buffer(num_seqs);
    let buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned)[..total_len];

    let mut seq_lens = vec![0u16; num_seqs];
    for k in 0..num_seqs {
        buf[hdr_len + k] = if k % 2 == 0 { 120 } else { 10 }; // IsoelectricPoint
        seq_lens[k] = if k % 3 == 0 { 150 } else { 40 };
    }
    let soa = SoaBiophysView::from_bytes(buf, num_seqs, 0).expect("valid SoaBiophysView");
    let preds = [CompiledBiophysPredicate::from_predicate(
        BiophysicsMetric::IsoelectricPoint,
        |pi| pi >= 5.0,
    )];

    // Interleave small SomeMayMatch ([0..5), [8..14), [20..30)), NoneMatch ([5..8), [14..20)),
    // and AllMatch ([30..42), [50..70)) spans across the 64-sequence window boundary.
    let some_spans = [0usize..5, 8..14, 20..30];
    let all_spans = [30usize..42, 50..70];
    let make_cmeta = |r: &core::ops::Range<usize>| RawClusterMeta {
        first_seq_id: u32::try_from(r.start).expect("fits"),
        member_count: u32::try_from(r.len()).expect("fits"),
        centroid_len: 100,
        delta_shard_id: 0,
        delta_block_len: 0,
        delta_block_offset: 0,
        centroid_data_offset: 0,
    };

    for bounds in [None, SeqLenInterval::try_new(100, 200)] {
        let cfg = SoaBiophysScanConfig {
            compiled_biophys: &preds,
            seq_len_bounds: bounds,
            cluster_bounds: ClusterMetaBounds::FULL,
            member_bounds: MemberSimilarityBounds::FULL,
            termini: TerminiScanFilter::FULL,
            flags: SoaScanFlags::empty(),
        };
        let mut state = ZoneCoalesceState::new(&[]);
        for sp in &some_spans {
            let offsets = [
                u32::try_from(sp.start).expect("fits"),
                u32::try_from(sp.end).expect("fits"),
            ];
            state.push_some_may_match_cluster_run(&offsets, 0, 1, &soa, &seq_lens, cfg);
        }
        for sp in &all_spans {
            state.push_all_match(&make_cmeta(sp), &soa, &seq_lens, cfg);
        }
        let actual = state.finish(&soa, &seq_lens, cfg);

        let mut expected = RoaringBitmap::new();
        let mut expected_clusters = 0u64;
        for sp in &some_spans {
            let mut c_matched = false;
            for idx in sp.clone() {
                if cfg.matches_seq_len(seq_lens[idx])
                    && soa.evaluate_member(&preds, idx, seq_lens[idx])
                {
                    expected.insert(u32::try_from(idx).expect("fits"));
                    c_matched = true;
                }
            }
            if c_matched {
                expected_clusters += 1;
            }
        }
        for sp in &all_spans {
            let mut c_matched = false;
            for idx in sp.clone() {
                if cfg.matches_seq_len(seq_lens[idx]) {
                    expected.insert(u32::try_from(idx).expect("fits"));
                    c_matched = true;
                }
            }
            if c_matched {
                expected_clusters += 1;
            }
        }
        assert_eq!(actual.bitmap, expected, "Mismatch for bounds={bounds:?}");
        assert_eq!(
            actual.matched_cluster_count, expected_clusters,
            "Cluster count mismatch for bounds={bounds:?}"
        );
    }
}

#[test]
fn roaring_run_accumulator_sparse_multi_run_flushes_without_block_words_and_spills_on_overflow() {
    let mut acc = RoaringRunAccumulator::new();
    let mut expected = RoaringBitmap::new();

    // Push 10 disjoint sparse runs and 2 sparse chunk64 masks inside container 0 (total <= 64 runs, <= 256 elems)
    for i in 0..10u32 {
        let s = i * 20;
        let e = s + 4;
        acc.push_range(s, e);
        expected.insert_range(s..e);
    }
    acc.push_chunk64_mask(512, 0b1010_0101);
    for bit in [0u32, 2, 5, 7] {
        expected.insert(512 + bit);
    }
    assert!(
        !acc.block_dirty && acc.fragments.is_empty(),
        "Sparse container runs (<= 64 runs, <= 256 elems) must stay on stack without dirtying block_words"
    );
    let actual_sparse = acc.finish();
    assert_eq!(actual_sparse, expected);

    // Now exceed MAX_SPARSE_MULTI_RUN_ELEMS (256) in a single container and verify seamless spill to block_words
    let mut dense_acc = RoaringRunAccumulator::new();
    let mut dense_expected = RoaringBitmap::new();
    dense_acc.push_range(10, 150);
    dense_expected.insert_range(10..150);
    dense_acc.push_range(200, 360);
    dense_expected.insert_range(200..360);
    assert!(
        dense_acc.block_dirty,
        "> 256 multi-run elements in one container must spill cleanly to block_words"
    );
    assert_eq!(dense_acc.finish(), dense_expected);
}

fn build_test_soa_zone_buffer(
    num_seqs: usize,
    num_clusters: usize,
) -> (Vec<pvault_core::types::RawSoaBiophysHeader>, usize) {
    use pvault_core::types::{
        BIOPHYS_ZONE_U8_COLUMN_COUNT, BiophysicsColumnId, PVSOA_BIOPHYS_MAGIC,
        RawBiophysColumnDesc, RawSoaBiophysHeader, aligned_cluster_termini_zones_byte_len,
        aligned_member_u8_col_byte_len, aligned_zone_mw_byte_len, soa_biophys_zones_offset,
        soa_cluster_termini_zones_offset, soa_intact_c_term_bits_offset,
        soa_intact_n_term_bits_offset,
    };

    let hdr_len = core::mem::size_of::<RawSoaBiophysHeader>();
    let col_stride = aligned_member_u8_col_byte_len(num_seqs);
    let zones_offset = soa_biophys_zones_offset(num_seqs, num_seqs);
    let n_bits_off = soa_intact_n_term_bits_offset(num_seqs, num_clusters, num_seqs);
    let c_bits_off = soa_intact_c_term_bits_offset(num_seqs, num_clusters, num_seqs);
    let cz_off = soa_cluster_termini_zones_offset(num_seqs, num_clusters, num_seqs);
    let total_len = cz_off + aligned_cluster_termini_zones_byte_len(num_clusters);
    let mut aligned = vec![bytemuck::Zeroable::zeroed(); total_len.div_ceil(hdr_len)];
    let buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned)[..total_len];
    let mut columns = [RawBiophysColumnDesc::default(); BiophysicsColumnId::COUNT];
    for (i, desc) in columns.iter_mut().enumerate() {
        desc.column_id = u8::try_from(i).expect("fits");
        if i == BiophysicsColumnId::MeanResidueMass.as_usize() {
            desc.offset = zones_offset as u64;
            desc.byte_len = 0;
        } else {
            desc.offset = (hdr_len + i * col_stride) as u64;
            desc.byte_len = u32::try_from(num_seqs).expect("fits");
        }
    }
    let hdr = RawSoaBiophysHeader {
        magic: PVSOA_BIOPHYS_MAGIC,
        num_seqs: num_seqs as u64,
        num_multi_clusters: num_clusters as u64,
        zones_offset: zones_offset as u64,
        columns,
        intact_n_term_bits_offset: n_bits_off as u64,
        intact_c_term_bits_offset: c_bits_off as u64,
        cluster_termini_zones_offset: cz_off as u64,
        reserved: [0; 8],
    };
    buf[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));

    let c_stride = aligned_member_u8_col_byte_len(num_clusters);
    let mw_stride = aligned_zone_mw_byte_len(num_clusters);
    let max_cols_off = zones_offset + BIOPHYS_ZONE_U8_COLUMN_COUNT * c_stride;
    let min_mw_off = max_cols_off + BIOPHYS_ZONE_U8_COLUMN_COUNT * c_stride;
    let max_mw_off = min_mw_off + mw_stride;
    let mass_off = max_mw_off + mw_stride;

    for c in 0..num_clusters {
        let p_lo = u8::try_from((c * 19) % 200).expect("fits");
        buf[zones_offset + c] = p_lo;
        buf[max_cols_off + c] = p_lo.saturating_add(10);
        buf[zones_offset + c_stride + c] = 10;
        buf[max_cols_off + c_stride + c] = 240;
        let mw_lo = u16::try_from(1000 + (c * 37) % 5000).expect("fits");
        let mw_hi = mw_lo.saturating_add(400);
        buf[min_mw_off + c * 2..min_mw_off + c * 2 + 2].copy_from_slice(&mw_lo.to_le_bytes());
        buf[max_mw_off + c * 2..max_mw_off + c * 2 + 2].copy_from_slice(&mw_hi.to_le_bytes());
        buf[mass_off + c] = 110;
    }
    (aligned, total_len)
}

#[test]
fn evaluate_zone_chunk64_and_low_selectivity_cdf_bypass_match_scalar_oracle() {
    use pvault_core::biophysics::{BiophysicsMetric, CompiledBiophysPredicate};
    use pvault_core::column_stats::{ColumnCdf256, VaultColumnStats};
    use pvault_core::types::{BIOPHYS_ZONE_U8_COLUMN_COUNT, BiophysicsColumnId, ZoneMatch};

    const NUM_CLUSTERS: usize = 150;
    const NUM_SEQS: usize = 300;
    let (aligned, total_len) = build_test_soa_zone_buffer(NUM_SEQS, NUM_CLUSTERS);
    let buf: &[u8] = &bytemuck::cast_slice(&aligned)[..total_len];
    let soa = SoaBiophysView::from_bytes(buf, NUM_SEQS, NUM_CLUSTERS).expect("valid Soa");

    let preds = [
        CompiledBiophysPredicate::from_predicate(BiophysicsMetric::IsoelectricPoint, |pi| {
            (5.0..=7.5).contains(&pi)
        }),
        CompiledBiophysPredicate::from_predicate(BiophysicsMetric::Gravy, |g| {
            (-0.5..=0.5).contains(&g)
        }),
        CompiledBiophysPredicate::from_predicate(BiophysicsMetric::MolecularWeightDa, |mw| {
            (20_000.0..=45_000.0).contains(&mw)
        }),
    ];

    // 1. Verify evaluate_zone_chunk64 matches scalar evaluate_zone_at across all 150 clusters
    let mut c_base = 0usize;
    while c_base < NUM_CLUSTERS {
        let chunk_len = (NUM_CLUSTERS - c_base).min(64);
        let (alive, all_m) =
            soa.evaluate_zone_chunk64(&preds, c_base, chunk_len, u64::MAX, u64::MAX);
        for bit in 0..chunk_len {
            let expected = soa.evaluate_zone_at(&preds, c_base + bit);
            let is_alive = (alive & (1u64 << bit)) != 0;
            let is_all = (all_m & (1u64 << bit)) != 0;
            match expected {
                ZoneMatch::NoneMatch => {
                    assert!(!is_alive && !is_all, "cluster {} should skip", c_base + bit);
                }
                ZoneMatch::AllMatch => {
                    assert!(
                        is_alive && is_all,
                        "cluster {} should all-match",
                        c_base + bit
                    );
                }
                ZoneMatch::SomeMayMatch => {
                    assert!(
                        is_alive && !is_all,
                        "cluster {} should scan members",
                        c_base + bit
                    );
                }
            }
        }
        c_base += 64;
    }

    // 2. Verify active_zone_predicate_mask skips Col 1 (GRAVY, < 15% decided) while keeping Col 0 & MW
    let mut stats = VaultColumnStats::default();
    for col in 0..BIOPHYS_ZONE_U8_COLUMN_COUNT {
        let col_id = BiophysicsColumnId::ALL[col];
        let mut min_hist = [0u16; 256];
        let mut max_hist = [0u16; 256];
        for &v in soa.zone_min_col(col_id) {
            min_hist[usize::from(v)] += 1;
        }
        for &v in soa.zone_max_col(col_id) {
            max_hist[usize::from(v)] += 1;
        }
        stats.zone_min_cdf[col] = ColumnCdf256::from_histogram(&min_hist);
        stats.zone_max_cdf[col] = ColumnCdf256::from_histogram(&max_hist);
    }
    let mask = CompiledBiophysPredicate::active_zone_predicate_mask(&preds, Some(&stats));
    assert_ne!(
        mask & (1u64 << 0),
        0,
        "Leading pI predicate must stay active"
    );
    assert_eq!(
        mask & (1u64 << 1),
        0,
        "Non-leading wide GRAVY zone predicate (< 15% decided) must be bypassed"
    );
    assert_ne!(mask & (1u64 << 2), 0, "MW zone predicate must stay active");
}

#[test]
fn member_similarity_bounds_simd64_matches_scalar_across_multi_chunk_cluster() {
    use pvault_core::types::ClusterDeltaOffset;

    let member_count = 140usize;
    let first_seq_id = 10usize;
    let total_seqs = first_seq_id + member_count;
    let seq_lens = vec![150u16; total_seqs];
    // Suppose cluster_idx = 3, so nc_start = (first_seq_id + 1) - (3 + 1) = 7
    let cluster_idx = 3usize;
    let nc_total = (total_seqs - cluster_idx - 1) + 16;
    let delta_lens = vec![12u16; nc_total];
    let pct_id: Vec<u8> = (0..nc_total)
        .map(|i| u8::try_from((i * 29) % 101).expect("fits"))
        .collect();
    let cov: Vec<u8> = (0..nc_total)
        .map(|i| u8::try_from((i * 43) % 101).expect("fits"))
        .collect();
    let checkpoints = vec![ClusterDeltaOffset(0); nc_total.div_ceil(16)];
    let seq_dir =
        crate::format::SeqDirView::new(&seq_lens, &delta_lens, &pct_id, &cov, &checkpoints);

    for exclude_centroids in [false, true] {
        let bounds = MemberSimilarityBounds {
            min_pct_id: 40,
            max_pct_id: 92,
            min_cov: 55,
            max_cov: 98,
            exclude_centroids,
        };
        let mut offset = 0usize;
        while offset < member_count {
            let chunk_len = (member_count - offset).min(64);
            let cur = first_seq_id + offset;
            let mask =
                bounds.evaluate_cluster_chunk64(seq_dir, cluster_idx, first_seq_id, cur, chunk_len);
            for bit in 0..chunk_len {
                let m_idx = offset + bit;
                let expected = if m_idx == 0 {
                    bounds.matches_centroid()
                } else {
                    let nc_idx = (first_seq_id + m_idx) - (cluster_idx + 1);
                    (bounds.min_pct_id..=bounds.max_pct_id).contains(&pct_id[nc_idx])
                        && (bounds.min_cov..=bounds.max_cov).contains(&cov[nc_idx])
                };
                let actual = (mask & (1u64 << bit)) != 0;
                assert_eq!(
                    actual, expected,
                    "Mismatch at m_idx={m_idx} (exclude_centroids={exclude_centroids})"
                );
            }
            offset += 64;
        }
    }
}
