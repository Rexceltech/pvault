use super::*;
use pvault_core::search::{SyncmerBucketId, extract_open_syncmers_residues};
use pvault_core::types::RawClusterMeta;

#[test]
fn test_packed_syncmer_score_multi_hit_and_saturation() {
    assert_eq!(core::mem::size_of::<Option<SyncmerHitWeight>>(), 1);
    let w_max = SyncmerHitWeight::from_postings_len(1, 1_320_000);
    assert_eq!(w_max.get(), 32);
    // Rare vs common bucket IDF differentiation on 1.32M corpus (CA-2: unclipped 1..=32)
    let w_rare = SyncmerHitWeight::from_postings_len(50, 1_320_000);
    let w_mid = SyncmerHitWeight::from_postings_len(5_000, 1_320_000);
    assert!(
        w_rare.get() > w_mid.get() + 8,
        "rare bucket (df=50, w={}) must strictly outweight df=5000 (w={})",
        w_rare.get(),
        w_mid.get()
    );
    let w_min = SyncmerHitWeight::from_postings_len(1_000_000, 1_000);
    assert_eq!(w_min.get(), 1);

    let mut score = PackedSyncmerScore::EMPTY;
    assert!(score.is_empty());
    assert!(!score.meets_min_hits(1));
    assert!(!score.meets_min_hits(2));

    // Single rare bucket hit (weight = 32) must NOT satisfy min_hits = 2!
    score = score.record_hit(w_max);
    assert!(!score.is_empty());
    assert!(score.meets_min_hits(1));
    assert!(!score.meets_min_hits(2));
    assert_eq!(score.ranking_key(), 32);

    // Second distinct bucket hit sets bit 15 (0x8000) and satisfies min_hits = 2
    score = score.record_hit(w_min);
    assert!(score.meets_min_hits(2));
    assert_eq!(score.ranking_key(), 0x8000 | 0x0021);

    // Verify 15-bit score does NOT saturate at 127 (32 * 20 = 640 preserved exactly)
    let mut mid_score = PackedSyncmerScore::EMPTY;
    for _ in 0..20 {
        mid_score = mid_score.record_hit(w_max);
    }
    assert_eq!(mid_score.raw_idf_score(), 640);
    assert!(mid_score.is_multi_hit());

    // Saturate 15-bit score without overflowing or clearing bit 15
    for _ in 0..1_100 {
        score = score.record_hit(w_max);
    }
    assert!(score.meets_min_hits(2));
    assert_eq!(score.ranking_key(), 0xFFFF);
}

#[test]
fn test_evaluate_shard_candidate_gate_and_smaller_side_parity() {
    let clusters: Vec<RawClusterMeta> = (0..32u32)
        .map(|c| RawClusterMeta {
            first_seq_id: c * 10,
            member_count: 10,
            centroid_len: if c % 3 == 0 { 15 } else { 120 },
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        })
        .collect();

    let mut bm = roaring::RoaringBitmap::new();
    // Insert multiple sequences in cluster 2 ([20..30)), cluster 3 ([30..40), centroid_len=15),
    // and cluster 17 ([170..180))
    bm.insert(21);
    bm.insert(27);
    bm.insert(35);
    bm.insert(174);

    assert_eq!(
        evaluate_shard_candidate_gate(&clusters, 0, 32, None),
        ShardCandidateGate::Unconstrained
    );
    assert_eq!(
        evaluate_shard_candidate_gate(&clusters, 4, 10, Some(&bm)),
        ShardCandidateGate::Empty
    );
    assert_eq!(
        evaluate_shard_candidate_gate(&clusters, 0, 32, Some(&bm)),
        ShardCandidateGate::Active {
            seq_count: std::num::NonZeroU64::new(4).expect("non-zero"),
            start_seq: 0,
            end_seq: 320,
        }
    );

    let mut state = SyncmerThreadScratch::new();
    let w = SyncmerHitWeight::from_postings_len(10, 1_000);
    let run0_ids: Vec<u16> = (0..20u16).collect();
    let run1_ids = [1u16, 2, 3, 17, 25];
    let shard_runs = [
        ShardRunSlice {
            local_ids: &run0_ids,
            weight: w,
        },
        ShardRunSlice {
            local_ids: &run1_ids,
            weight: w,
        },
    ];
    state.accumulate_shard_runs(&shard_runs, 2);

    let mut shard_hits = pvault_core::sort::TopKU64Selector::with_capacity(16);
    let ctx = SyncmerShardQueryCtx {
        index: &clusters,
        min_syncmer_hits: 2,
        min_centroid_len: 50,
        max_centroid_len: 250,
        candidate_seqs: Some(&bm),
        excluded_clusters: None,
        q_eff: 120,
    };
    collect_shard_hits_by_candidates(
        &ctx,
        0,
        clusters.len(),
        &state,
        &bm,
        (0, 320),
        &mut shard_hits,
    );
    // Only clusters 2 and 17 satisfy: in `bm`, >= 2 syncmer hits, and centroid_len in 50..=250
    // (cluster 3 has centroid_len=15 < 50). Each is emitted once despite cluster 2 having 2 seqs in `bm`.
    assert_eq!(shard_hits.into_id_sorted_usize_vec(), vec![2, 17]);
}

#[test]
fn test_syncmer_thread_scratch_generation_wraparound_and_two_run_fast_path() {
    assert_eq!(core::mem::size_of::<StampedSyncmerScore>(), 4);
    let mut scratch = SyncmerThreadScratch::new();
    let w0 = SyncmerHitWeight::from_postings_len(5, 100_000);
    let w1 = SyncmerHitWeight::from_postings_len(500, 100_000);

    // 1. Test 2-run linear intersection vs general multi-hit accumulator
    let r0 = [3u16, 9, 15, 42, 100, 512];
    let r1 = [1u16, 9, 20, 42, 512, 999];
    let runs_linear = [
        ShardRunSlice {
            local_ids: &r0,
            weight: w0,
        },
        ShardRunSlice {
            local_ids: &r1,
            weight: w1,
        },
    ];
    scratch.accumulate_shard_runs(&runs_linear, 2);
    assert_eq!(scratch.qualified_slice(), &[9, 42, 512]);
    let expected_combined = PackedSyncmerScore::EMPTY.record_hit(w0).record_hit(w1);
    for &cid in &[9usize, 42, 512] {
        assert_eq!(scratch.score_at(cid), expected_combined);
    }
    assert_eq!(scratch.score_at(3), PackedSyncmerScore::EMPTY);
    scratch.advance_generation();
    assert_eq!(scratch.score_at(9), PackedSyncmerScore::EMPTY);

    // 2. Test 2-run galloping intersection (> 8x length ratio) vs multi-hit accumulator
    let small = [17u16, 250, 4096];
    let large: Vec<u16> = (0..5000u16).step_by(2).chain([17u16]).collect();
    let mut sorted_large = large;
    sorted_large.sort_unstable();
    sorted_large.dedup();
    let runs_gallop = [
        ShardRunSlice {
            local_ids: &small,
            weight: w0,
        },
        ShardRunSlice {
            local_ids: &sorted_large,
            weight: w1,
        },
    ];
    scratch.accumulate_shard_runs(&runs_gallop, 2);
    assert_eq!(scratch.qualified_slice(), &[17, 250, 4096]);
    for &cid in &[17usize, 250, 4096] {
        assert_eq!(scratch.score_at(cid), expected_combined);
    }
    scratch.advance_generation();
}

#[test]
fn test_syncmer_thread_scratch_multi_hit_and_generation_wraparound() {
    let mut scratch = SyncmerThreadScratch::new();
    let w0 = SyncmerHitWeight::from_postings_len(5, 100_000);
    let w1 = SyncmerHitWeight::from_postings_len(500, 100_000);

    // 3. Test 4-run and 10-run multi-hit parity across shard cluster range
    let stripe_runs_data: [Vec<u16>; 10] = [
        vec![5, 8191, 8192, 16384, 32768, 65535],
        vec![5, 100, 8192, 24576, 65535],
        vec![100, 8191, 16384, 40000],
        vec![5, 8192, 50000],
        vec![200, 16384, 65535],
        vec![300, 24576],
        vec![400, 32768],
        vec![500, 40000],
        vec![600, 50000],
        vec![700, 65535],
    ];
    let stripe_runs: Vec<ShardRunSlice<'_>> = stripe_runs_data
        .iter()
        .enumerate()
        .map(|(i, ids)| ShardRunSlice {
            local_ids: ids.as_slice(),
            weight: if i % 2 == 0 { w0 } else { w1 },
        })
        .collect();
    scratch.accumulate_shard_runs(&stripe_runs[..4], 2);
    let mut qual4 = scratch.qualified_slice().to_vec();
    qual4.sort_unstable();
    assert_eq!(qual4, vec![5, 100, 8191, 8192, 16384, 65535]);
    assert_eq!(
        scratch.score_at(5),
        PackedSyncmerScore::EMPTY
            .record_hit(w0)
            .record_hit(w1)
            .record_hit(w1)
    );
    scratch.advance_generation();

    // All 10 runs across all 8 8,192-cluster stripes
    scratch.accumulate_shard_runs(&stripe_runs, 2);
    let mut striped_qual = scratch.qualified_slice().to_vec();
    striped_qual.sort_unstable();
    assert_eq!(
        striped_qual,
        vec![5, 100, 8191, 8192, 16384, 24576, 32768, 40000, 50000, 65535]
    );
    assert_eq!(
        scratch.score_at(65535),
        PackedSyncmerScore::EMPTY
            .record_hit(w0)
            .record_hit(w1)
            .record_hit(w0)
            .record_hit(w1)
    );
    scratch.advance_generation();

    // 4. Test u16::MAX -> 1 wraparound clears stale entries so generation 1 never aliases
    scratch.cur_gen = u16::MAX;
    let single_stripe_runs = [
        ShardRunSlice {
            local_ids: &[5, 100],
            weight: w0,
        },
        ShardRunSlice {
            local_ids: &[5, 200],
            weight: w1,
        },
        ShardRunSlice {
            local_ids: &[300],
            weight: w0,
        },
    ];
    scratch.accumulate_shard_runs(&single_stripe_runs, 2);
    assert_eq!(scratch.qualified_slice(), &[5]);
    scratch.advance_generation();
    assert_eq!(scratch.cur_gen, 1);
    assert!(
        scratch
            .entries
            .iter()
            .all(|&e| e == StampedSyncmerScore::EMPTY)
    );
    assert_eq!(scratch.score_at(5), PackedSyncmerScore::EMPTY);
}

#[test]
fn test_query_syncmer_shortlist_batch_matches_sequential_per_query_shortlists() {
    use pvault_core::search::extract_open_syncmers_residues;
    use pvault_core::types::Residue;

    let parse_seq =
        |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
    let c0 = parse_seq("MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCP");
    let c1 = parse_seq("MGDVEKGKKIFIMKCSQCHTVEKGGKHKTGPNLHGLFGRKTGQAPGYSYTAANKNKGII");
    let c2 = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVW");
    let centroids = [&c0[..], &c1[..], &c2[..]];

    let mut sink = SyncmerIndexSink::new();
    let mut clusters = Vec::new();
    let mut buckets_buf = Vec::new();
    for (i, c) in centroids.iter().enumerate() {
        let first_seq_id = u32::try_from(i).expect("fits") * 10;
        let centroid_len = u16::try_from(c.len()).expect("fits");
        extract_open_syncmers_residues(c, &mut buckets_buf);
        sink.append_cluster(first_seq_id, centroid_len, &buckets_buf, None)
            .expect("append_cluster");
        clusters.push(RawClusterMeta {
            first_seq_id,
            member_count: 10,
            centroid_len,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        });
    }

    let index_bytes = sink
        .build_single_shard_in_memory()
        .expect("build in memory");
    let view = SyncmerIndexView::from_validated(&index_bytes).expect("valid SyncmerIndexView");

    let mut b0 = Vec::new();
    let mut b1 = Vec::new();
    let mut b2 = Vec::new();
    extract_open_syncmers_residues(&c0, &mut b0);
    extract_open_syncmers_residues(&c1, &mut b1);
    extract_open_syncmers_residues(&c2, &mut b2);

    let specs = [
        SyncmerBatchQuerySpec {
            buckets: &b0,
            query_len: c0.len(),
            centroid_len_bounds: None,
            excluded_clusters: None,
            shortlist_gate: 1,
        },
        SyncmerBatchQuerySpec {
            buckets: &b1,
            query_len: c1.len(),
            centroid_len_bounds: None,
            excluded_clusters: None,
            shortlist_gate: 1,
        },
        SyncmerBatchQuerySpec {
            buckets: &b2,
            query_len: c2.len(),
            centroid_len_bounds: None,
            excluded_clusters: None,
            shortlist_gate: 1,
        },
    ];

    let expected: Vec<Option<Vec<usize>>> = specs
        .iter()
        .map(|sp| query_syncmer_shortlist_for_spec(view, sp, &clusters, None))
        .collect();

    let actual = query_syncmer_shortlist_batch(view, &specs, &clusters, None);
    assert_eq!(actual, expected);
}

#[test]
fn test_query_syncmer_shortlist_with_bounds_recalls_short_repeat_centroid_above_gate() {
    let mut sink = SyncmerIndexSink::new();
    let mut clusters: Vec<RawClusterMeta> = Vec::new();
    let repeat_unit: Vec<pvault_core::types::Residue> =
        b"MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYL"
            .iter()
            .map(|&b| pvault_core::types::Residue::from_ascii(b).expect("ascii"))
            .collect();
    assert_eq!(repeat_unit.len(), 55);

    let mut buckets_buf = Vec::new();
    // Cluster 0: 55-aa repeat unit centroid.
    extract_open_syncmers_residues(&repeat_unit, &mut buckets_buf);
    sink.append_cluster(0, 55, &buckets_buf, None)
        .expect("append repeat cluster");
    clusters.push(RawClusterMeta {
        first_seq_id: 0,
        member_count: 10,
        centroid_len: 55,
        delta_shard_id: 0,
        delta_block_len: 0,
        delta_block_offset: 0,
        centroid_data_offset: 0,
    });

    // Add 9 unrelated 180-aa decoy clusters so total_clusters (10) > shortlist_gate (2).
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    for decoy_idx in 1..10u32 {
        let decoy: Vec<pvault_core::types::Residue> = (0..180usize)
            .map(|p| {
                let b = alphabet[(p * 7 + decoy_idx as usize * 3) % alphabet.len()];
                pvault_core::types::Residue::from_ascii(b).expect("ascii")
            })
            .collect();
        extract_open_syncmers_residues(&decoy, &mut buckets_buf);
        sink.append_cluster(decoy_idx * 10, 180, &buckets_buf, None)
            .expect("append decoy");
        clusters.push(RawClusterMeta {
            first_seq_id: decoy_idx * 10,
            member_count: 10,
            centroid_len: 180,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        });
    }

    let index_bytes = sink
        .build_single_shard_in_memory()
        .expect("build in memory");
    let view = SyncmerIndexView::from_validated(&index_bytes).expect("valid SyncmerIndexView");

    // Build a 180-aa tandem-repeat query: 3x 55-aa repeat + 15-aa GS linker.
    let mut query = Vec::with_capacity(180);
    query.extend_from_slice(&repeat_unit);
    query.extend(
        b"GGGGSGGGGS"
            .iter()
            .map(|&b| pvault_core::types::Residue::from_ascii(b).expect("ascii")),
    );
    query.extend_from_slice(&repeat_unit);
    query.extend(
        b"GGGGS"
            .iter()
            .map(|&b| pvault_core::types::Residue::from_ascii(b).expect("ascii")),
    );
    query.extend_from_slice(&repeat_unit);
    assert_eq!(query.len(), 180);

    // Default homolog_centroid_len_bounds(180) = (72, 450), which filters out the 55-aa repeat!
    let default_shortlist = query_syncmer_shortlist_with_gate(view, &query, &clusters, None, 2)
        .expect("shortlist active");
    assert!(
        !default_shortlist.contains(&0),
        "default Stage-0 bounds (72..=450) prune 55-aa repeat centroid on 180-aa query"
    );

    // Explicit fallback bounds (20, 450) propagate through Stage-0 and recall cluster 0!
    let rescued_shortlist =
        query_syncmer_shortlist_with_bounds(view, &query, &clusters, None, (20, 450), 2)
            .expect("shortlist active");
    assert!(
        rescued_shortlist.contains(&0),
        "explicit (20..=450) Stage-0 bounds must recall 55-aa repeat centroid"
    );
}

#[test]
fn compact_syncmer_run_header_roundtrips_1_2_and_3_word_classes() {
    // Class 1: 1-word header (1 <= count <= 15 && shard_id < 0x0FFF)
    for &shard_id in &[0u16, 1, 42, 0x0FFE] {
        for count in 1..=15usize {
            let (buf, len) = encode_syncmer_run_header(shard_id, count);
            assert_eq!(len, 1);
            let mut words = Vec::with_capacity(len + count);
            words.extend_from_slice(&buf[..len]);
            for c in 0..count {
                words.push(u16::try_from(c).expect("fits"));
            }
            let (dec_shard, dec_count, hdr_words) =
                decode_syncmer_run_header(&words, 0).expect("decode 1-word");
            assert_eq!(dec_shard, shard_id);
            assert_eq!(dec_count, count);
            assert_eq!(hdr_words, 1);
        }
    }

    // Class 2: 2-word header (count > 15 && shard_id < 0x0FFF)
    for &shard_id in &[0u16, 7, 0x0FFE] {
        for &count in &[16usize, 17, 255, 4096, 65_536] {
            let (buf, len) = encode_syncmer_run_header(shard_id, count);
            assert_eq!(len, 2);
            let (dec_shard, dec_count, hdr_words) =
                decode_syncmer_run_header(&buf[..len], 0).expect("decode 2-word");
            assert_eq!(dec_shard, shard_id);
            assert_eq!(dec_count, count);
            assert_eq!(hdr_words, 2);
        }
    }

    // Class 3: 3-word header (shard_id >= 0x0FFF)
    for &shard_id in &[0x0FFFu16, 0x1000, u16::MAX] {
        for &count in &[1usize, 15, 16, 1024, 65_536] {
            let (buf, len) = encode_syncmer_run_header(shard_id, count);
            assert_eq!(len, 3);
            let (dec_shard, dec_count, hdr_words) =
                decode_syncmer_run_header(&buf[..len], 0).expect("decode 3-word");
            assert_eq!(dec_shard, shard_id);
            assert_eq!(dec_count, count);
            assert_eq!(hdr_words, 3);
        }
    }
}

#[test]
fn accumulate_multi_hit_runs_branchless_clamping_and_gen_wrap() {
    let mut scratch = SyncmerThreadScratch::new();
    let w1 = SyncmerHitWeight(std::num::NonZeroU8::new(1).expect("nz 1"));
    let w16 = SyncmerHitWeight(std::num::NonZeroU8::new(16).expect("nz 16"));
    let r0 = [10u16, 20, 30];
    let r1 = [20u16, 30, 40, 50, 60, 70];
    let r2 = [30u16, 50];
    let runs = [
        ShardRunSlice {
            local_ids: &r0,
            weight: w1,
        },
        ShardRunSlice {
            local_ids: &r1,
            weight: w16,
        },
        ShardRunSlice {
            local_ids: &r2,
            weight: w16,
        },
    ];

    for _ in 0..260 {
        scratch.advance_generation();
        scratch.accumulate_multi_hit_runs(&runs);
        let mut qual = scratch.qualified_slice().to_vec();
        qual.sort_unstable();
        assert_eq!(qual, vec![20, 30, 50]);
        assert_eq!(scratch.score_at(40).raw_idf_score(), 16);
        assert!(scratch.score_at(40).is_single_hit());
        assert_eq!(scratch.score_at(20).raw_idf_score(), 17);
        assert!(scratch.score_at(20).meets_min_hits(2));
        assert_eq!(scratch.score_at(30).raw_idf_score(), 33);
        assert!(scratch.score_at(30).meets_min_hits(2));
        assert_eq!(scratch.score_at(50).raw_idf_score(), 32);
        assert!(scratch.score_at(50).meets_min_hits(2));
    }

    // Verify no premature 7-bit saturation (10 * 16 = 160 preserved) and exact 15-bit saturation at 32,767.
    let heavy_ids = [7u16, 9u16];
    let heavy_runs = [ShardRunSlice {
        local_ids: &heavy_ids,
        weight: w16,
    }; 10];
    scratch.advance_generation();
    scratch.accumulate_multi_hit_runs(&heavy_runs);
    assert_eq!(scratch.score_at(7).raw_idf_score(), 160);
    assert!(scratch.score_at(7).meets_min_hits(2));

    let w32 = SyncmerHitWeight(std::num::NonZeroU8::new(32).expect("nz 32"));
    let sat_runs = vec![
        ShardRunSlice {
            local_ids: &heavy_ids,
            weight: w32,
        };
        1_100
    ];
    scratch.advance_generation();
    scratch.accumulate_multi_hit_runs(&sat_runs);
    assert_eq!(scratch.score_at(7).raw_idf_score(), 32_767);
    assert!(scratch.score_at(7).meets_min_hits(2));
}

#[test]
fn test_prosite_strict_anchors_selectivity_gate_envdb_thresholds() {
    let mut sink = SyncmerIndexSink::new();
    let b_heavy = SyncmerBucketId::new(100).expect("valid bucket");
    let b_light = SyncmerBucketId::new(200).expect("valid bucket");
    let b_empty = SyncmerBucketId::new(300).expect("valid bucket");

    // Insert 4,000 clusters into b_heavy (words > 4,000) and 50 clusters into b_light.
    for cid in 0..4_000u32 {
        let mut buckets = vec![b_heavy];
        if cid < 50 {
            buckets.push(b_light);
        }
        sink.append_cluster(cid, 40, &buckets, None)
            .expect("append cluster");
    }
    let bytes = sink
        .build_single_shard_in_memory()
        .expect("build single shard");
    let view = SyncmerIndexView::from_validated(&bytes).expect("valid view");

    // 1. Small vaults (< 65,536 clusters) never bail out.
    assert!(prosite_strict_anchors_within_selectivity_gate(
        view,
        &[b_heavy],
        10_000
    ));
    // 2. Large vault (70,000 clusters): 5% threshold = 3,500 words -> b_heavy (>4,000) bails out!
    assert!(!prosite_strict_anchors_within_selectivity_gate(
        view,
        &[b_heavy],
        70_000
    ));
    // 3. Large vault (70,000 clusters): b_light (~52 words <= 3,500) passes!
    assert!(prosite_strict_anchors_within_selectivity_gate(
        view,
        &[b_light],
        70_000
    ));
    // 4. Multi-anchor with 1 light + 1 heavy passes because min_words is ~52 <= 25%.
    assert!(prosite_strict_anchors_within_selectivity_gate(
        view,
        &[b_heavy, b_light],
        70_000
    ));
    // 5. Empty bucket always passes (instant 0-hit short-circuit regardless of vault size).
    assert!(prosite_strict_anchors_within_selectivity_gate(
        view,
        &[b_empty],
        200_000_000
    ));
    // 6. Empty anchor slice always returns false.
    assert!(!prosite_strict_anchors_within_selectivity_gate(
        view,
        &[],
        10_000
    ));

    // 7. Tier 1B disjunctive sum-of-words selectivity gate (`INV-MOTIF-DISJUNCTIVE-SYNCMER-HITTING-SET-8`):
    //    - Small vault (< 65,536) passes even with heavy bucket.
    assert!(prosite_disjunctive_anchors_within_selectivity_gate(
        view,
        &[b_heavy, b_light],
        10_000
    ));
    //    - Large vault (70,000, 5% = 3,500): heavy + light (> 4,050) bails out; light + empty (~52) passes!
    assert!(!prosite_disjunctive_anchors_within_selectivity_gate(
        view,
        &[b_heavy, b_light],
        70_000
    ));
    assert!(prosite_disjunctive_anchors_within_selectivity_gate(
        view,
        &[b_light, b_empty],
        70_000
    ));
    //    - All-empty disjunctive set passes (0-hit short-circuit regardless of vault size).
    assert!(prosite_disjunctive_anchors_within_selectivity_gate(
        view,
        &[b_empty],
        200_000_000
    ));
    assert!(!prosite_disjunctive_anchors_within_selectivity_gate(
        view,
        &[],
        10_000
    ));
}

#[test]
fn test_query_syncmer_shortlist_empty_buckets_returns_authoritative_empty_above_gate() {
    use pvault_core::search::extract_open_syncmers_residues;
    use pvault_core::types::Residue;

    let parse_seq =
        |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
    let c0 = parse_seq("MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCP");
    let c1 = parse_seq("MGDVEKGKKIFIMKCSQCHTVEKGGKHKTGPNLHGLFGRKTGQAPGYSYTAANKNKGII");
    let c2 = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVW");

    let mut sink = SyncmerIndexSink::new();
    let mut clusters = Vec::new();
    let mut buckets_buf = Vec::new();
    for (i, c) in [&c0[..], &c1[..], &c2[..]].iter().enumerate() {
        let first_seq_id = u32::try_from(i).expect("fits") * 10;
        let centroid_len = u16::try_from(c.len()).expect("fits");
        extract_open_syncmers_residues(c, &mut buckets_buf);
        sink.append_cluster(first_seq_id, centroid_len, &buckets_buf, None)
            .expect("append_cluster");
        clusters.push(RawClusterMeta {
            first_seq_id,
            member_count: 10,
            centroid_len,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        });
    }
    let index_bytes = sink
        .build_single_shard_in_memory()
        .expect("build in memory");
    let view = SyncmerIndexView::from_validated(&index_bytes).expect("valid SyncmerIndexView");

    // 1. Above gate (`total_clusters = 3 > shortlist_gate = 2`) with `query_len >= 16` and empty
    //    buckets (0-syncmer spec / ambiguous `X` run) as well as unindexed homopolymer: BOTH
    //    single-spec and batch return `Some(vec![])`, NOT `None`.
    let homopolymer = parse_seq(&"A".repeat(30));
    let empty_spec_above_gate = SyncmerBatchQuerySpec {
        buckets: &[],
        query_len: 30,
        centroid_len_bounds: None,
        excluded_clusters: None,
        shortlist_gate: 2,
    };
    assert_eq!(
        query_syncmer_shortlist_for_spec(view, &empty_spec_above_gate, &clusters, None),
        Some(Vec::new())
    );
    assert_eq!(
        query_syncmer_shortlist_with_bounds(view, &homopolymer, &clusters, None, (10, 120), 2),
        Some(Vec::new())
    );

    // 2. Below gate (`total_clusters <= shortlist_gate`) and short query (`query_len < 16`):
    //    still return `None` consistently across single-spec and batch.
    let small_vault_spec = SyncmerBatchQuerySpec {
        buckets: &[],
        query_len: 30,
        centroid_len_bounds: None,
        excluded_clusters: None,
        shortlist_gate: 3,
    };
    let short_query_spec = SyncmerBatchQuerySpec {
        buckets: &[],
        query_len: 10,
        centroid_len_bounds: None,
        excluded_clusters: None,
        shortlist_gate: 2,
    };
    let specs = [empty_spec_above_gate, small_vault_spec, short_query_spec];
    let batch = query_syncmer_shortlist_batch(view, &specs, &clusters, None);
    let seq: Vec<Option<Vec<usize>>> = specs
        .iter()
        .map(|sp| query_syncmer_shortlist_for_spec(view, sp, &clusters, None))
        .collect();
    assert_eq!(batch, vec![Some(Vec::new()), None, None]);
    assert_eq!(batch, seq);
}

fn best_cross_group_3di_sub(st: pvault_core::types::State3Di) -> pvault_core::types::State3Di {
    use pvault_core::blosum::FOLDSEEK_3DI_SCORES;
    use pvault_core::search::Structural3DiGroup;
    use pvault_core::types::State3Di;

    let g0 = Structural3DiGroup::from_state3di(st);
    let row = &FOLDSEEK_3DI_SCORES[st.as_usize()];
    State3Di::ALL
        .iter()
        .copied()
        .take(20)
        .filter(|&cand| Structural3DiGroup::from_state3di(cand) != g0)
        .max_by_key(|&cand| row[cand.as_usize()])
        .unwrap_or(st)
}

#[test]
fn test_scored_syncmer_3di_expansion_recalls_remote_homolog() {
    use pvault_core::search::{
        ScoredSyncmerBucket, State3DiNeighborExpansionConfig, SyncmerSeedKind,
        extract_open_syncmers_3di,
    };
    use pvault_core::types::State3Di;

    let query_3di: Vec<State3Di> = [
        0usize, 4, 6, 7, 12, 14, 16, 18, 1, 3, 5, 8, 10, 13, 15, 17, 2, 6, 12, 7, 4, 17, 16, 18,
    ]
    .into_iter()
    .map(|i| State3Di::ALL[i])
    .collect();
    // Remote structural homolog with cross-group high-scoring substitutions derived from FOLDSEEK_3DI_SCORES
    let mut remote_homolog = query_3di.clone();
    for pos in [1usize, 4, 6, 18, 20] {
        remote_homolog[pos] = best_cross_group_3di_sub(query_3di[pos]);
    }

    let decoys: Vec<Vec<State3Di>> = (0..8)
        .map(|k| {
            (0..24)
                .map(|p| State3Di::ALL[(k * 7 + p * 3) % 20])
                .collect()
        })
        .collect();

    let mut sink = SyncmerIndexSink::new();
    let mut clusters = Vec::new();
    let mut bbuf = Vec::new();

    let mut all_seqs: Vec<&[State3Di]> = Vec::new();
    all_seqs.push(&remote_homolog);
    for d in &decoys {
        all_seqs.push(d);
    }
    for (cid, seq) in all_seqs.iter().enumerate() {
        extract_open_syncmers_3di(seq, &mut bbuf);
        let c_u32 = u32::try_from(cid).expect("u32");
        let len_u16 = u16::try_from(seq.len()).expect("u16");
        sink.append_cluster(c_u32, len_u16, &bbuf, None)
            .expect("append");
        clusters.push(RawClusterMeta {
            first_seq_id: c_u32,
            member_count: 1,
            centroid_len: len_u16,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        });
    }
    let bytes = sink.build_single_shard_in_memory().expect("build");
    let view = SyncmerIndexView::from_validated(&bytes).expect("view");

    // 1. Exact-only Stage 0 misses the remote homolog (`cid = 0`), while matrix-expanded Stage 0 recalls it!
    let mut exact_q = Vec::new();
    extract_open_syncmers_3di(&query_3di, &mut exact_q);
    let exact_hits = query_syncmer_shortlist_from_buckets(
        view,
        &exact_q,
        query_3di.len(),
        &clusters,
        None,
        None,
        4,
    )
    .expect("exact shortlist");
    assert!(
        !exact_hits.contains(&0),
        "remote homolog should share 0 exact 3Di syncmers in this fixture"
    );

    let mut spec = State3DiSyncmerQuerySpec::new(&query_3di);
    spec.shortlist_gate = 4;
    spec.expansion_cfg = State3DiNeighborExpansionConfig::default();
    let expanded_hits =
        query_syncmer_3di_expanded_shortlist(view, &spec, &clusters, None).expect("expanded");
    assert!(
        expanded_hits.contains(&0),
        "matrix-expanded 3Di Stage 0 must recall remote homolog cid=0: {expanded_hits:?}"
    );

    // 2. Exact-only ScoredSyncmerQuerySpec matches query_syncmer_shortlist_from_buckets bit-for-bit.
    let scored_exact: Vec<ScoredSyncmerBucket> = exact_q
        .iter()
        .map(|&bucket| ScoredSyncmerBucket {
            bucket,
            seed_kind: SyncmerSeedKind::Exact,
        })
        .collect();
    let scored_spec = ScoredSyncmerQuerySpec {
        buckets: &scored_exact,
        query_len: query_3di.len(),
        centroid_len_bounds: None,
        excluded_clusters: None,
        shortlist_gate: 4,
        frequency_guard: SyncmerNeighborFrequencyGuard {
            max_neighbor_postings_words: 0,
        },
    };
    let scored_exact_hits =
        query_syncmer_shortlist_from_scored_buckets(view, &scored_spec, &clusters, None)
            .expect("scored exact");
    assert_eq!(scored_exact_hits, exact_hits);
}

#[test]
fn test_scored_syncmer_frequency_guard_post_guard_min_hits_and_weights() {
    use pvault_core::search::{ScoredSyncmerBucket, SyncmerSeedKind};

    struct LargeVaultProxy<'a> {
        inner: &'a [RawClusterMeta],
        virtual_total: usize,
    }
    impl SyncmerClusterIndex for LargeVaultProxy<'_> {
        fn num_clusters(&self) -> usize {
            self.virtual_total
        }
        fn cluster_centroid_len(&self, cid: pvault_core::types::ClusterId) -> Option<u16> {
            self.inner.cluster_centroid_len(cid)
        }
        fn cluster_seq_id_range(
            &self,
            cid: pvault_core::types::ClusterId,
        ) -> core::ops::Range<u32> {
            self.inner.cluster_seq_id_range(cid)
        }
    }

    let mut big_sink = SyncmerIndexSink::new();
    let b_exact = SyncmerBucketId::new(10).expect("bucket");
    let b_noisy: Vec<SyncmerBucketId> = (20..35)
        .map(|i| SyncmerBucketId::new(i).expect("bucket"))
        .collect();
    let mut big_clusters = Vec::with_capacity(256);
    for cid in 0..256usize {
        let c_u32 = u32::try_from(cid).expect("u32");
        let mut bs = Vec::new();
        if cid == 42 {
            bs.push(b_exact);
        }
        if cid < 200 {
            bs.extend_from_slice(&b_noisy);
        }
        big_sink
            .append_cluster(c_u32, 40, &bs, None)
            .expect("append");
        big_clusters.push(RawClusterMeta {
            first_seq_id: c_u32,
            member_count: 1,
            centroid_len: 40,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        });
    }
    let big_bytes = big_sink
        .build_single_shard_in_memory()
        .expect("build big single shard");
    let big_view = SyncmerIndexView::from_validated(&big_bytes).expect("big view");
    let large_proxy = LargeVaultProxy {
        inner: &big_clusters,
        virtual_total: 70_000,
    };
    let mut mixed = vec![ScoredSyncmerBucket {
        bucket: b_exact,
        seed_kind: SyncmerSeedKind::Exact,
    }];
    for &b in &b_noisy {
        mixed.push(ScoredSyncmerBucket {
            bucket: b,
            seed_kind: SyncmerSeedKind::NeighborModerate,
        });
    }
    let guard_spec = ScoredSyncmerQuerySpec {
        buckets: &mixed,
        query_len: 40,
        centroid_len_bounds: None,
        excluded_clusters: None,
        shortlist_gate: 64,
        frequency_guard: SyncmerNeighborFrequencyGuard {
            max_neighbor_postings_words: 10,
        },
    };
    let hits =
        query_syncmer_shortlist_from_scored_buckets(big_view, &guard_spec, &large_proxy, None)
            .expect("post-guard shortlist");
    assert_eq!(
        hits,
        vec![42],
        "pruning noisy neighbors must not starve exact-seed hit cid=42 via min_syncmer_hits=2"
    );

    let w_rare = SyncmerHitWeight::from_postings_len(1, 10_000);
    assert_eq!(w_rare.get(), 26); // floor(2 * log2(10_000)) = floor(26.575) = 26
    assert_eq!(w_rare.scaled_by_quarter(4).get(), 26);
    assert_eq!(w_rare.scaled_by_quarter(3).get(), 20);
    assert_eq!(w_rare.scaled_by_quarter(2).get(), 13);
    assert!(SyncmerHitWeight::UNIT.scaled_by_quarter(1).get() >= 1);
}

#[test]
fn test_ca2_bm25_length_norm_and_lossless_l2_preprune_parity() {
    // 1. Compact domain (c_len=150) outranks long multi-domain chain (c_len=1200) at equal raw IDF!
    let w20 = SyncmerHitWeight(std::num::NonZeroU8::new(20).expect("nz 20"));
    let multi_score = PackedSyncmerScore::EMPTY.record_hit(w20).record_hit(w20); // raw = 40
    let single_score = PackedSyncmerScore::EMPTY.record_hit(w20); // raw = 20
    let p_compact = reader::compute_stage0_rank_primary(multi_score, 150, 150);
    let p_long = reader::compute_stage0_rank_primary(multi_score, 1_200, 150);
    let p_single_compact = reader::compute_stage0_rank_primary(single_score, 50, 150);
    assert!(
        p_compact < p_long,
        "compact domain must have strictly smaller (better) rank key ({p_compact}) than long chain ({p_long})"
    );
    assert!(
        p_long < p_single_compact,
        "multi-hit long chain ({p_long}) must ALWAYS strictly outrank single-hit compact chain ({p_single_compact})"
    );

    // 2. Lossless L2 pre-pruning parity: whenever exact key < threshold for any c_len >= min_c_len,
    //    passes_stage0_shard_upper_bound MUST return true (0 false negatives)!
    let q_eff = 150u32;
    let min_c_len = 60u16;
    let min_denom = u64::from(min_c_len) + (u64::from(q_eff) << 1);
    for &thr_raw in &[20u16, 45, 120, 400] {
        for thr_multi in [false, true] {
            let thr_score = PackedSyncmerScore(
                thr_raw
                    | if thr_multi {
                        PackedSyncmerScore::MULTI_HIT_MASK
                    } else {
                        0
                    },
            );
            let thr_primary = reader::compute_stage0_rank_primary(thr_score, 200, q_eff);
            let threshold = (u64::from(thr_primary) << 32) | 0x01F4_u64;
            for &cand_raw in &[10u16, 25, 45, 90, 200, 600] {
                for cand_multi in [false, true] {
                    let cand_score = PackedSyncmerScore(
                        cand_raw
                            | if cand_multi {
                                PackedSyncmerScore::MULTI_HIT_MASK
                            } else {
                                0
                            },
                    );
                    for &c_idx in &[100u32, 500, 900] {
                        let pre_ok = reader::passes_stage0_shard_upper_bound(
                            cand_score, c_idx, min_denom, threshold,
                        );
                        for &c_len in &[60u16, 120, 200, 500, 1_500] {
                            let exact_p =
                                reader::compute_stage0_rank_primary(cand_score, c_len, q_eff);
                            let exact_key = (u64::from(exact_p) << 32) | u64::from(c_idx);
                            if exact_key < threshold {
                                assert!(
                                    pre_ok,
                                    "L2 pre-prune false negative! cand=({cand_raw},{cand_multi}) c_idx={c_idx} c_len={c_len} thr=({thr_raw},{thr_multi})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_scored_syncmer_adaptive_sparse_fallback_recovers_single_hit_below_multi_hit() {
    use pvault_core::search::{ScoredSyncmerBucket, SyncmerSeedKind};

    struct VirtualLargeIndex<'a> {
        inner: &'a [RawClusterMeta],
        virtual_total: usize,
    }
    impl SyncmerClusterIndex for VirtualLargeIndex<'_> {
        fn num_clusters(&self) -> usize {
            self.virtual_total
        }
        fn cluster_centroid_len(&self, cid: pvault_core::types::ClusterId) -> Option<u16> {
            self.inner.cluster_centroid_len(cid)
        }
        fn cluster_seq_id_range(
            &self,
            cid: pvault_core::types::ClusterId,
        ) -> core::ops::Range<u32> {
            self.inner.cluster_seq_id_range(cid)
        }
    }

    let mut sink = SyncmerIndexSink::new();
    let buckets: Vec<SyncmerBucketId> = (100..114)
        .map(|i| SyncmerBucketId::new(i).expect("bucket"))
        .collect();
    let mut clusters = Vec::with_capacity(64);
    for cid in 0..64usize {
        let c_u32 = u32::try_from(cid).expect("u32");
        let mut bs = Vec::new();
        if cid == 5 {
            // Multi-hit target (matches 2 query syncmer buckets)
            bs.push(buckets[0]);
            bs.push(buckets[1]);
        } else if cid == 19 {
            // Remote single-syncmer-hit target (matches only 1 query bucket)
            bs.push(buckets[2]);
        } else if cid < 16 {
            // Populate buckets[3..14] so >= 12 buckets are non-empty on a >65,536-cluster vault
            bs.push(buckets[3 + (cid % 11)]);
        }
        sink.append_cluster(c_u32, 60, &bs, None).expect("append");
        clusters.push(RawClusterMeta {
            first_seq_id: c_u32,
            member_count: 1,
            centroid_len: 60,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        });
    }
    let bytes = sink.build_single_shard_in_memory().expect("build");
    let view = SyncmerIndexView::from_validated(&bytes).expect("view");
    let large = VirtualLargeIndex {
        inner: &clusters,
        virtual_total: 70_000,
    };
    let scored_buckets: Vec<ScoredSyncmerBucket> = buckets
        .iter()
        .map(|&bucket| ScoredSyncmerBucket {
            bucket,
            seed_kind: SyncmerSeedKind::Exact,
        })
        .collect();
    let spec = ScoredSyncmerQuerySpec {
        buckets: &scored_buckets,
        query_len: 60,
        centroid_len_bounds: None,
        excluded_clusters: None,
        shortlist_gate: 32,
        frequency_guard: SyncmerNeighborFrequencyGuard::default_for_corpus(70_000),
    };
    let hits = query_syncmer_shortlist_from_scored_buckets(view, &spec, &large, None)
        .expect("adaptive shortlist");
    assert!(
        hits.contains(&5) && hits.contains(&19),
        "adaptive 2->1 sparse Stage-0 fallback must retain multi-hit cid=5 AND recover single-hit cid=19: {hits:?}"
    );
}

#[test]
fn query_syncmer_shortlist_score_ranked_prefers_high_ordinal_exact_over_low_ordinal_partial() {
    let query_str = concat!(
        "MCAARLAAAAAAAQSVYAFSARPLAGGEPVSLGSLRGKVLLIENVASLUGTTVRDYTQMN",
        "ELQRRLGPRGLVVLGFPCNQFGHQENAKNEEILNSLKYVRPGGGFEPNFMLFEKCEVNGA"
    )
    .replace('U', "C");
    let query: Vec<pvault_core::types::Residue> = query_str
        .bytes()
        .map(|b| pvault_core::types::Residue::from_ascii(b).expect("ascii"))
        .collect();
    let mut query_buckets = Vec::new();
    extract_open_syncmers_residues(&query, &mut query_buckets);
    assert!(query_buckets.len() >= 10, "expected >= 10 query syncmers");

    let mut sink = SyncmerIndexSink::new();
    let mut clusters: Vec<RawClusterMeta> = Vec::new();
    // Low ordinals 0..19: partial homologs matching only the first 4 syncmers.
    let partial_buckets = &query_buckets[..4];
    for cid in 0..19u32 {
        sink.append_cluster(cid, 120, partial_buckets, None)
            .expect("append partial");
        clusters.push(RawClusterMeta {
            first_seq_id: cid,
            member_count: 1,
            centroid_len: 120,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        });
    }
    // High ordinal 19: exact 100% match sharing all query syncmers.
    sink.append_cluster(19, 120, &query_buckets, None)
        .expect("append exact");
    clusters.push(RawClusterMeta {
        first_seq_id: 19,
        member_count: 1,
        centroid_len: 120,
        delta_shard_id: 0,
        delta_block_len: 0,
        delta_block_offset: 0,
        centroid_data_offset: 0,
    });

    let bytes = sink.build_single_shard_in_memory().expect("build");
    let view = SyncmerIndexView::from_validated(&bytes).expect("view");
    let ranked = query_syncmer_shortlist_score_ranked_from_buckets(
        view,
        &query_buckets,
        query.len(),
        &clusters,
        4,
    )
    .expect("score-ranked shortlist");
    assert_eq!(ranked.len(), 4);
    assert_eq!(
        ranked[0], 19,
        "high-ordinal exact match cid=19 must sort first by syncmer score: {ranked:?}"
    );
}
