use super::super::*;

/// Reduces a vector of pairwise-disjoint `RoaringBitmap` shards ordered by ascending `SeqId`
/// into a single `RoaringBitmap` via `roaring::MultiOps::symmetric_difference` (`INV-MONOTONIC-SHARD-REDUCE`).
///
/// Because the shards cover mutually disjoint sequence ID intervals (`S_i \cap S_j = \emptyset`),
/// their symmetric difference is mathematically identical to their union while preserving iterator
/// order and appending containers at the tail in amortized $O(1)$ without $O(C)$ cardinality scans
/// or $O(K \cdot M)$ front-insertion container shifts.
#[inline]
fn reduce_disjoint_roaring_shards(shards: Vec<RoaringBitmap>) -> RoaringBitmap {
    shards
        .into_iter()
        .fold(RoaringBitmap::new(), merge_disjoint_roaring_pair)
}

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
