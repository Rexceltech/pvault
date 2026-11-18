use super::*;

use pvault_core::biophysics::member_mw_deca_da;
use pvault_core::types::RawClusterMeta;
use pvault_storage::format::ClusterDirView;
use pvault_storage::reader::{CLUSTER_SUPERBLOCK_STEP, ClusterSuperblockSummary};

use super::cluster_rank::ClusterSizeDescScanState;
use super::planar_u8::{push_planar_biophys_scalar, push_planar_biophys_slice};
use super::seq_len_mw::{
    mw_can_beat_threshold, push_mw_constant_mass_slice, push_mw_slice, push_seq_len_scalar,
    push_seq_len_slice,
};

fn contiguous_raw_id_range(
    bitmap: &RoaringBitmap,
    upper_bound: usize,
) -> Option<(u32, std::ops::Range<usize>)> {
    match classify_bitmap_scan(bitmap, upper_bound) {
        BitmapScanStrategy::SingleContiguousRange { start_id, range } => Some((start_id, range)),
        BitmapScanStrategy::ContiguousRuns | BitmapScanStrategy::SparseElements => None,
    }
}

fn push_mw_scalar(
    sel: &mut TopKU64Selector,
    seq_lens_slice: &[u16],
    mass_slice: &[u8],
    start_id: u32,
    dir: SortDirection,
) {
    let n = seq_lens_slice.len().min(mass_slice.len());
    for (i, (&seq_len, &mass_q)) in seq_lens_slice[..n]
        .iter()
        .zip(mass_slice[..n].iter())
        .enumerate()
    {
        if !mw_can_beat_threshold(seq_len, dir, sel.threshold_primary_u32()) {
            continue;
        }
        let mw = member_mw_deca_da(seq_len, mass_q);
        let primary = dir.to_u16_primary(mw);
        let raw_id = start_id.saturating_add(u32::try_from(i).unwrap_or(u32::MAX));
        sel.push(primary, raw_id);
    }
}

#[test]
fn contiguous_raw_id_range_detects_intervals_and_rejects_gaps() {
    let empty = RoaringBitmap::new();
    assert_eq!(contiguous_raw_id_range(&empty, 100), Some((0, 0..0)));

    let mut single = RoaringBitmap::new();
    single.insert(42);
    assert_eq!(contiguous_raw_id_range(&single, 100), Some((42, 42..43)));
    assert_eq!(contiguous_raw_id_range(&single, 10), Some((42, 10..10)));

    let mut iv = RoaringBitmap::new();
    iv.insert_range(100..250);
    assert_eq!(contiguous_raw_id_range(&iv, 500), Some((100, 100..250)));
    assert_eq!(contiguous_raw_id_range(&iv, 200), Some((100, 100..200)));

    iv.remove(150);
    assert_eq!(contiguous_raw_id_range(&iv, 500), None);
}

#[test]
fn should_use_length_strata_respects_vault_size_contiguity_and_density() {
    let mut iv = RoaringBitmap::new();
    iv.insert_range(0..100_000);
    // Contiguous intervals or vaults with <= 4,194,304 sequences never use length strata:
    assert!(!should_use_length_strata(&iv, 100_000, true));
    assert!(!should_use_length_strata(&iv, 1_646_105, false));
    assert!(!should_use_length_strata(&iv, 10_000_000, true));

    // Non-contiguous bitmap covering >= 1/64 of a large vault uses length strata:
    let mut gapped = RoaringBitmap::new();
    gapped.insert_range(0..1_000_000);
    gapped.insert_range(2_000_000..2_568_494);
    assert!(should_use_length_strata(&gapped, 61_297_620, false));

    // Sparse non-contiguous bitmap (< 1/64 of vault) scans directly:
    let mut sparse_gapped = RoaringBitmap::new();
    sparse_gapped.insert_range(0..170_000);
    sparse_gapped.insert_range(1_000_000..1_170_775);
    assert!(!should_use_length_strata(
        &sparse_gapped,
        474_208_719,
        false
    ));
}

#[test]
fn classify_bitmap_scan_distinguishes_contiguous_runs_from_sparse_bitmaps() {
    let mut iv = RoaringBitmap::new();
    iv.insert_range(10..500);
    assert!(matches!(
        classify_bitmap_scan(&iv, 1_000),
        BitmapScanStrategy::SingleContiguousRange {
            start_id: 10,
            range
        } if range == (10..500)
    ));

    let mut runs = RoaringBitmap::new();
    runs.insert_range(100..500);
    runs.insert_range(1_000..1_400);
    assert!(matches!(
        classify_bitmap_scan(&runs, 2_000),
        BitmapScanStrategy::ContiguousRuns
    ));

    // Clustered runs with span / len ~ 32 (like Pfam Seed, 16 < span/len <= 256)
    // must be classified as ContiguousRuns by the 8-run probe:
    let mut clustered = RoaringBitmap::new();
    for cluster_idx in 0..20u32 {
        let start = cluster_idx * 1_600;
        clustered.insert_range(start..start + 50);
    }
    assert!(matches!(
        classify_bitmap_scan(&clustered, 40_000),
        BitmapScanStrategy::ContiguousRuns
    ));

    let mut sparse = RoaringBitmap::new();
    for raw_id in (0..100_000u32).step_by(20) {
        sparse.insert(raw_id);
    }
    assert!(matches!(
        classify_bitmap_scan(&sparse, 100_000),
        BitmapScanStrategy::SparseElements
    ));
}

#[test]
fn mw_can_beat_threshold_never_rejects_capable_sequence_lengths() {
    for seq_len in [1u16, 16, 64, 256, 1_024, 4_096, 16_384] {
        let max_actual = member_mw_deca_da(seq_len, 255);
        let min_actual = member_mw_deca_da(seq_len, 0);
        assert!(mw_can_beat_threshold(
            seq_len,
            SortDirection::Desc,
            u32::from(!max_actual)
        ));
        assert!(mw_can_beat_threshold(
            seq_len,
            SortDirection::Asc,
            u32::from(min_actual)
        ));
    }
}

#[test]
fn push_planar_biophys_slice_simd_cutoff_matches_scalar_hist() {
    let mut col = vec![128u8; 512];
    col[3] = 5;
    col[67] = 2;
    col[199] = 250;
    col[411] = 254;
    for dir in [SortDirection::Asc, SortDirection::Desc] {
        let mut h_simd = TopKHist256::with_capacity(10);
        push_planar_biophys_slice(&mut h_simd, &col, 1_000, dir, 0);

        let mut h_ref = TopKHist256::with_capacity(10);
        for (i, &val) in col.iter().enumerate() {
            h_ref.push(dir.to_u8_bucket(val), 1_000 + u32::try_from(i).unwrap(), 0);
        }
        assert_eq!(h_simd.into_page(0, 10), h_ref.into_page(0, 10));
    }
}

#[test]
fn push_seq_len_and_mw_slice_simd_cutoff_matches_scalar() {
    let mut lens = vec![150u16; 512];
    lens[5] = 12;
    lens[77] = 8;
    lens[213] = 2_400;
    lens[399] = 4_800;
    let mut masses = vec![103u8; 512];
    masses[5] = 40;
    masses[213] = 220;
    let uniform_masses = vec![110u8; 512];

    for dir in [SortDirection::Asc, SortDirection::Desc] {
        let mut s_simd = TopKU64Selector::with_capacity(10);
        push_seq_len_slice(&mut s_simd, &lens, 500, dir);
        let mut s_ref = TopKU64Selector::with_capacity(10);
        push_seq_len_scalar(&mut s_ref, &lens, 500, dir);
        assert_eq!(s_simd.into_page(0, 10), s_ref.into_page(0, 10));

        let mut mw_simd = TopKU64Selector::with_capacity(10);
        push_mw_slice(&mut mw_simd, &lens, &masses, 500, dir);
        let mut mw_ref = TopKU64Selector::with_capacity(10);
        push_mw_scalar(&mut mw_ref, &lens, &masses, 500, dir);
        assert_eq!(mw_simd.into_page(0, 10), mw_ref.into_page(0, 10));

        let mut mw_const = TopKU64Selector::with_capacity(10);
        push_mw_constant_mass_slice(&mut mw_const, &lens, 110, 500, dir);
        let mut mw_const_ref = TopKU64Selector::with_capacity(10);
        push_mw_slice(&mut mw_const_ref, &lens, &uniform_masses, 500, dir);
        assert_eq!(mw_const.into_page(0, 10), mw_const_ref.into_page(0, 10));
    }

    // Also verify 16-element SIMD tail loops on medium slices (lengths 16..63 and 64 + 16..63):
    for test_len in [8usize, 16, 23, 32, 47, 48, 63, 80, 95, 111] {
        let sub_lens = &lens[..test_len];
        let sub_masses = &masses[..test_len];
        let sub_uniform = &uniform_masses[..test_len];
        for dir in [SortDirection::Asc, SortDirection::Desc] {
            let mut h_simd = TopKHist256::with_capacity(5);
            push_planar_biophys_slice(&mut h_simd, sub_masses, 200, dir, 0);
            let mut h_ref = TopKHist256::with_capacity(5);
            push_planar_biophys_scalar(&mut h_ref, sub_masses, 200, dir, 0);
            assert_eq!(h_simd.into_page(0, 5), h_ref.into_page(0, 5));

            let mut s_simd = TopKU64Selector::with_capacity(5);
            push_seq_len_slice(&mut s_simd, sub_lens, 200, dir);
            let mut s_ref = TopKU64Selector::with_capacity(5);
            push_seq_len_scalar(&mut s_ref, sub_lens, 200, dir);
            assert_eq!(s_simd.into_page(0, 5), s_ref.into_page(0, 5));

            let mut mw_simd = TopKU64Selector::with_capacity(5);
            push_mw_slice(&mut mw_simd, sub_lens, sub_masses, 200, dir);
            let mut mw_ref = TopKU64Selector::with_capacity(5);
            push_mw_scalar(&mut mw_ref, sub_lens, sub_masses, 200, dir);
            assert_eq!(mw_simd.into_page(0, 5), mw_ref.into_page(0, 5));

            let mut mw_const = TopKU64Selector::with_capacity(5);
            push_mw_constant_mass_slice(&mut mw_const, sub_lens, 110, 200, dir);
            let mut mw_const_ref = TopKU64Selector::with_capacity(5);
            push_mw_slice(&mut mw_const_ref, sub_lens, sub_uniform, 200, dir);
            assert_eq!(mw_const.into_page(0, 5), mw_const_ref.into_page(0, 5));
        }
    }
}

#[test]
fn cluster_size_desc_superblock_skipping_parity() {
    use pvault_core::types::RawClusterDecodeMeta;

    let mut clusters = Vec::with_capacity(2_048);
    let mut seq_offsets = Vec::with_capacity(2_049);
    let mut centroid_lens = Vec::with_capacity(2_048);
    let mut decode_meta = Vec::with_capacity(2_048);
    let mut cur_seq = 0u32;
    for i in 0..2_048u32 {
        let member_count = if i == 10 {
            50
        } else if i == 1_500 {
            40
        } else {
            2
        };
        seq_offsets.push(cur_seq);
        centroid_lens.push(100);
        decode_meta.push(RawClusterDecodeMeta::default());
        clusters.push(RawClusterMeta {
            first_seq_id: cur_seq,
            member_count,
            centroid_len: 100,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        });
        cur_seq += member_count;
    }
    seq_offsets.push(cur_seq);
    let delta_checkpoints = vec![0u64; 2_048usize.div_ceil(64)];
    let cluster_view = ClusterDirView::new(
        &seq_offsets,
        &centroid_lens,
        &decode_meta,
        &delta_checkpoints,
        &[],
    );
    let multi_end = u64::from(cur_seq);
    let seq_lens_len = cur_seq as usize;
    let superblocks: Vec<ClusterSuperblockSummary> = clusters
        .chunks(CLUSTER_SUPERBLOCK_STEP)
        .map(ClusterSuperblockSummary::from_cluster_chunk)
        .collect();

    let mut bm = RoaringBitmap::new();
    bm.insert_range(0..cur_seq);

    let run_scan = |sbs: &[ClusterSuperblockSummary]| -> Vec<u32> {
        let mut bm_iter = bm.iter();
        let peeked = bm_iter.next();
        let mut state = ClusterSizeDescScanState {
            multi_end,
            seq_lens_len,
            bm_iter,
            peeked,
            sel: TopKU64Selector::with_capacity(25),
            range_a_matches: 0,
        };
        if sbs.is_empty() {
            let _ = state.eval_block(cluster_view);
        } else {
            for (sb_idx, &sb) in sbs.iter().enumerate() {
                let Some(cur_raw) = state.peeked else {
                    break;
                };
                if u64::from(cur_raw) >= state.multi_end || cur_raw as usize >= state.seq_lens_len {
                    break;
                }
                let start = sb_idx * CLUSTER_SUPERBLOCK_STEP;
                let end = (start + CLUSTER_SUPERBLOCK_STEP).min(cluster_view.len());
                let block = cluster_view.subslice(start..end);
                if !sb.max_member_count >= state.sel.threshold_primary_u32() {
                    if !block.is_empty() {
                        let block_end = block.seq_offsets()[block.len()];
                        if cur_raw < block_end {
                            state.bm_iter.advance_to(block_end);
                            state.peeked = state.bm_iter.next();
                        }
                    }
                    continue;
                }
                if !state.eval_block(block) {
                    break;
                }
            }
        }
        state.sel.into_page(0, 25)
    };

    assert_eq!(run_scan(&superblocks), run_scan(&[]));
}

#[test]
fn topk_page_output_raw_and_ranked_parity() {
    let mut hist = TopKHist256::with_capacity(6);
    for (idx, bucket) in [40u8, 12, 40, 5, 99, 12, 1].into_iter().enumerate() {
        let raw_id = u32::try_from(idx + 100).unwrap();
        hist.push(bucket, raw_id, 0);
    }
    let slice = SortPageSlice {
        k: 6,
        offset: 1,
        take_count: 4,
    };
    let hist_clone = {
        let mut h = TopKHist256::with_capacity(6);
        for (idx, bucket) in [40u8, 12, 40, 5, 99, 12, 1].into_iter().enumerate() {
            let raw_id = u32::try_from(idx + 100).unwrap();
            h.push(bucket, raw_id, 0);
        }
        h
    };
    let raw = RawSeqIds::finish_hist256(hist, slice);
    let ranked = RankedSeqIds::finish_hist256(hist_clone, slice);
    assert_eq!(ranked.iter().map(|r| r.raw_seq_id).collect::<Vec<_>>(), raw);
    assert!(
        ranked
            .windows(2)
            .all(|w| (w[0].primary_rank, w[0].raw_seq_id) <= (w[1].primary_rank, w[1].raw_seq_id))
    );

    let mut sel_raw = TopKU64Selector::with_capacity(5);
    let mut sel_ranked = TopKU64Selector::with_capacity(5);
    for (raw_id, prio) in [(10, 500u32), (20, 100), (30, 500), (40, 200), (50, 50)] {
        sel_raw.push(prio, raw_id);
        sel_ranked.push(prio, raw_id);
    }
    let sel_slice = SortPageSlice {
        k: 5,
        offset: 0,
        take_count: 4,
    };
    let s_raw = RawSeqIds::finish_u64_selector(sel_raw, sel_slice);
    let s_ranked = RankedSeqIds::finish_u64_selector(sel_ranked, sel_slice);
    assert_eq!(
        s_ranked.iter().map(|r| r.raw_seq_id).collect::<Vec<_>>(),
        s_raw
    );
    assert_eq!(s_raw, vec![50, 20, 40, 10]);
}
