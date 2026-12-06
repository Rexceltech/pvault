use super::*;

use pvault_core::types::RawClusterMeta;
use pvault_storage::format::ClusterDirView;
use pvault_storage::reader::{CLUSTER_SUPERBLOCK_STEP, ClusterSuperblockSummary};

use super::cluster_rank::ClusterSizeDescScanState;
use super::planar_u8::{push_planar_biophys_scalar, push_planar_biophys_slice};
use super::seq_len_mw::{
    mw_can_beat_threshold, push_mw_constant_mass_slice, push_mw_slice, push_seq_len_scalar,
    push_seq_len_slice, unclamped_mw_da_legacy,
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
        let mw_da = unclamped_mw_da_legacy(seq_len, mass_q);
        let primary = dir.to_u32_primary(mw_da);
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
        let max_actual = unclamped_mw_da_legacy(seq_len, 255);
        let min_actual = unclamped_mw_da_legacy(seq_len, 0);
        assert!(mw_can_beat_threshold(
            seq_len,
            SortDirection::Desc,
            !max_actual
        ));
        assert!(mw_can_beat_threshold(
            seq_len,
            SortDirection::Asc,
            min_actual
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

fn strip_pvovf1_to_legacy_vault(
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
        .ok_or_else(|| anyhow::anyhow!("PVOVF1 magic not found in Section 6"))?;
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

fn build_overflow_test_services(
    dir: &std::path::Path,
) -> anyhow::Result<(
    crate::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    crate::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
)> {
    use pvault_core::types::TopologyMode;
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use std::fmt::Write as _;
    use std::io::Cursor;
    use std::sync::Arc;

    // 1. MW overflow + long low-MW poly-Gly (< 655,350 Da, seq_len >= 3491, absent from PVOVF1::MwDa)
    let mw_giant_1 = "W".repeat(5_800); // ~1.08 MDa
    let mw_giant_2 = "W".repeat(4_200); // ~782 kDa
    let mw_poly_gly = "G".repeat(3_600); // ~205 kDa (len >= 3491, NOT in PVOVF1::MwDa!)
    let mw_mid_trp = "W".repeat(1_800); // ~335 kDa (len < 3491, > poly_gly)

    // 2. Cys count & Cys% overflow
    let cys_400_500 = format!("{}{}", "C".repeat(400), "A".repeat(100)); // 400 Cys, 80%
    let cys_300_500 = format!("{}{}", "C".repeat(300), "A".repeat(200)); // 300 Cys, 60%
    let cys_260_500 = format!("{}{}", "C".repeat(260), "A".repeat(240)); // 260 Cys, 52%
    let cys_110_200 = format!("{}{}", "C".repeat(110), "A".repeat(90)); // 110 Cys, 55% (between 52% and 60%)
    let cys_250_500 = format!("{}{}", "C".repeat(250), "A".repeat(250)); // 250 Cys (non-sentinel)

    // 3. Longest IDR overflow (> 255, SEG20 H_20 = 2.00 <= 2.20 bits using 4-letter neutral "GSQN")
    let idr_400_long = format!("{}WWWWFFFFIIIIVVVVLLLLMMMM", "GSQN".repeat(100)); // IDR 400, len 424
    let idr_320_mid = format!("{}WWWWFFFFIIIIVVVV", "GSQN".repeat(80)); // IDR 320, len 336
    let idr_272_short = "GSQN".repeat(68); // IDR 272, len 272 (shortest of 255+!)

    // 4. TM helices (>= 15) & Coiled-coils (>= 7) overflow
    let tm_unit = "LLLLIIIIVVVVLLLLIIIIKKKKD";
    let tm_19 = tm_unit.repeat(19);
    let tm_16 = format!("{}GGGGSSSSGGGGSSSSGGGGSSSSG", tm_unit.repeat(16));
    let tm_15 = format!("{}GGGGSSSSGGGGSSSS", tm_unit.repeat(15));
    let cc_unit = format!("{}{}", "LKELEEK".repeat(5), "PPPPPGGGGGPPPPP");
    let cc_10 = cc_unit.repeat(10);
    let cc_8 = cc_unit.repeat(8);
    let cc_7 = cc_unit.repeat(7);

    // 5. Dual-ended Charge overflow (< -63.2 and > +63.2) & ProPct overflow (>= 255 Pro)
    let chg_neg_120 = "D".repeat(120);
    let chg_neg_80 = "D".repeat(80);
    let chg_pos_130 = "K".repeat(130);
    let chg_pos_85 = "K".repeat(85);
    let pro_300_400 = format!("{}{}", "P".repeat(300), "A".repeat(100)); // 75% Pro, 300 Pro
    let pro_260_500 = format!("{}{}", "P".repeat(260), "A".repeat(240)); // 52% Pro, 260 Pro
    let small_neutral = "ACDEFGHIKLMNPQRSTVWY".to_owned();

    let entries = [
        ("MW_GIANT_1", &mw_giant_1),
        ("MW_GIANT_2", &mw_giant_2),
        ("MW_POLY_GLY", &mw_poly_gly),
        ("MW_MID_TRP", &mw_mid_trp),
        ("CYS_400_80PCT", &cys_400_500),
        ("CYS_300_60PCT", &cys_300_500),
        ("CYS_260_52PCT", &cys_260_500),
        ("CYS_110_55PCT", &cys_110_200),
        ("CYS_250_50PCT", &cys_250_500),
        ("IDR_400_LONG", &idr_400_long),
        ("IDR_320_MID", &idr_320_mid),
        ("IDR_272_SHORT", &idr_272_short),
        ("TM_19", &tm_19),
        ("TM_16", &tm_16),
        ("TM_15", &tm_15),
        ("CC_10", &cc_10),
        ("CC_8", &cc_8),
        ("CC_7", &cc_7),
        ("CHG_NEG_120", &chg_neg_120),
        ("CHG_NEG_80", &chg_neg_80),
        ("CHG_POS_130", &chg_pos_130),
        ("CHG_POS_85", &chg_pos_85),
        ("PRO_300_75PCT", &pro_300_400),
        ("PRO_260_52PCT", &pro_260_500),
        ("SMALL_NEUTRAL", &small_neutral),
    ];

    let mut sto = String::new();
    for (idx, (acc, seq)) in entries.iter().enumerate() {
        let _ = writeln!(
            sto,
            "# STOCKHOLM 1.0\n#=GF ID OvfFam{idx}\n#=GF AC PF91{idx:03}.1\n#=GS {acc} DE Test {acc} TaxID=9606\n{acc} {seq}\n//"
        );
    }

    let pvovf1_path = dir.join("ovf_pvovf1.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
    w.finish(&pvovf1_path)?;

    let legacy_path = dir.join("ovf_legacy.pvault");
    strip_pvovf1_to_legacy_vault(&pvovf1_path, &legacy_path)?;

    let r_ovf = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvovf1_path)?)?);
    let r_leg = Arc::new(VaultReader::open(LocalMmapStorage::open(&legacy_path)?)?);
    assert!(
        r_ovf
            .index_view()
            .soa_biophys()
            .unwrap()
            .overflow()
            .is_some()
    );
    assert!(
        r_leg
            .index_view()
            .soa_biophys()
            .unwrap()
            .overflow()
            .is_none()
    );

    Ok((
        crate::service::VaultService::new(r_ovf),
        crate::service::VaultService::new(r_leg),
    ))
}

fn query_sorted_accs(
    svc: &crate::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    where_clause: Option<&str>,
    sort: FilterSortOrder,
) -> anyhow::Result<Vec<String>> {
    use crate::dsl::{FilterPageRequest, MetadataFilterSpec};
    let recs = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::parse_where(where_clause)?
                .with_page(FilterPageRequest::new(0, 10, sort)),
        )?
        .summary
        .records;
    Ok(recs.into_iter().map(|r| r.accession).collect())
}

fn assert_single_key_overflow_monotonicity(
    label: &str,
    svc: &crate::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
) -> anyhow::Result<()> {
    use crate::dsl::{FilterExpr, FilterPageRequest, MetadataFilterSpec};
    for sort in [
        FilterSortOrder::MwDesc,
        FilterSortOrder::LongestIdrDesc,
        FilterSortOrder::TmHelicesDesc,
        FilterSortOrder::CoiledCoilsDesc,
        FilterSortOrder::CysCountDesc,
        FilterSortOrder::A280Desc,
        FilterSortOrder::ChargeAsc,
        FilterSortOrder::ChargeDesc,
    ] {
        let full = svc
            .filter_metadata_with_summary(
                &MetadataFilterSpec::new(FilterExpr::All)
                    .with_page(FilterPageRequest::new(0, 6, sort)),
            )?
            .summary
            .records;
        let p1 = svc
            .filter_metadata_with_summary(
                &MetadataFilterSpec::new(FilterExpr::All)
                    .with_page(FilterPageRequest::new(0, 3, sort)),
            )?
            .summary
            .records;
        let p2 = svc
            .filter_metadata_with_summary(
                &MetadataFilterSpec::new(FilterExpr::All)
                    .with_page(FilterPageRequest::new(3, 3, sort)),
            )?
            .summary
            .records;
        let concat_ids: Vec<u32> = p1.iter().chain(&p2).map(|r| r.seq_id.get()).collect();
        let full_ids: Vec<u32> = full.iter().map(|r| r.seq_id.get()).collect();
        assert_eq!(
            concat_ids, full_ids,
            "{label}: cross-page monotonicity violated for {sort:?}"
        );
    }
    Ok(())
}

#[test]
fn test_pvovf1_and_legacy_single_key_overflow_exactness_and_monotonicity() -> anyhow::Result<()> {
    use crate::dsl::{FilterPageRequest, MetadataFilterSpec};

    let tmp = tempfile::tempdir()?;
    let (svc_ovf, svc_leg) = build_overflow_test_services(tmp.path())?;

    for (label, svc) in [("pvovf1", &svc_ovf), ("legacy", &svc_leg)] {
        assert_eq!(
            query_sorted_accs(svc, Some("accession ^= 'MW_'"), FilterSortOrder::MwDesc)?,
            ["MW_GIANT_1", "MW_GIANT_2", "MW_MID_TRP", "MW_POLY_GLY"],
            "{label}: MwDesc"
        );
        assert_eq!(
            query_sorted_accs(svc, Some("accession ^= 'MW_'"), FilterSortOrder::MwAsc)?,
            ["MW_POLY_GLY", "MW_MID_TRP", "MW_GIANT_2", "MW_GIANT_1"],
            "{label}: MwAsc"
        );
        assert_eq!(
            query_sorted_accs(
                svc,
                Some("accession ^= 'CYS_' AND cys >= 250"),
                FilterSortOrder::CysCountAsc,
            )?,
            [
                "CYS_250_50PCT",
                "CYS_260_52PCT",
                "CYS_300_60PCT",
                "CYS_400_80PCT"
            ],
            "{label}: tail-Asc CysCount"
        );
        if label == "pvovf1" {
            assert_eq!(
                query_sorted_accs(
                    svc,
                    Some("accession ^= 'CYS_'"),
                    FilterSortOrder::CysPctDesc
                )?,
                [
                    "CYS_400_80PCT",
                    "CYS_300_60PCT",
                    "CYS_110_55PCT",
                    "CYS_260_52PCT",
                    "CYS_250_50PCT"
                ],
                "CysPctDesc exact PVOVF1::Cys"
            );
        }
        assert_eq!(
            query_sorted_accs(
                svc,
                Some("accession ^= 'CHG_' OR accession = 'SMALL_NEUTRAL'"),
                FilterSortOrder::ChargeAsc,
            )?,
            [
                "CHG_NEG_120",
                "CHG_NEG_80",
                "SMALL_NEUTRAL",
                "CHG_POS_85",
                "CHG_POS_130"
            ],
            "{label}: ChargeAsc"
        );
        assert_eq!(
            query_sorted_accs(
                svc,
                Some("accession ^= 'CHG_' OR accession = 'SMALL_NEUTRAL'"),
                FilterSortOrder::ChargeDesc,
            )?,
            [
                "CHG_POS_130",
                "CHG_POS_85",
                "SMALL_NEUTRAL",
                "CHG_NEG_80",
                "CHG_NEG_120"
            ],
            "{label}: ChargeDesc"
        );

        assert_single_key_overflow_monotonicity(label, svc)?;

        let or_spec =
            MetadataFilterSpec::parse_where(Some("(cys >= 100 AND cys <= 250) OR (cys >= 255)"))?
                .with_page(FilterPageRequest::new(0, 4, FilterSortOrder::CysCountDesc));
        let or_pushed = svc.materialize_filtered_seq_page_for_expr(&or_spec.expr, or_spec.page)?;
        let or_summary = svc.filter_metadata_with_summary(&or_spec)?.summary.records;
        let or_accs: Vec<&str> = or_pushed.iter().map(|r| r.accession.as_str()).collect();
        assert_eq!(
            or_accs,
            [
                "CYS_400_80PCT",
                "CYS_300_60PCT",
                "CYS_260_52PCT",
                "CYS_250_50PCT"
            ],
            "{label}: OR Top-K pushdown must not prune overflow branch"
        );
        assert_eq!(
            or_pushed.iter().map(|r| r.seq_id).collect::<Vec<_>>(),
            or_summary.iter().map(|r| r.seq_id).collect::<Vec<_>>()
        );
    }

    Ok(())
}

fn query_chain_accs(
    svc: &crate::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    where_clause: &str,
    wire: &str,
) -> anyhow::Result<Vec<String>> {
    use crate::dsl::{FilterPageRequest, FilterSortChain, MetadataFilterSpec};
    let chain = FilterSortChain::parse_str(wire).unwrap();
    let recs = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::parse_where(Some(where_clause))?
                .with_page(FilterPageRequest::new(0, 10, chain.primary()).with_sort_chain(chain)),
        )?
        .summary
        .records;
    Ok(recs.into_iter().map(|r| r.accession).collect())
}

#[test]
fn test_multi_key_overflow_materialized_order_and_legacy_parity() -> anyhow::Result<()> {
    use crate::dsl::{FilterPageRequest, FilterSortChain, MetadataFilterSpec};

    let tmp = tempfile::tempdir()?;
    let (svc_ovf, svc_leg) = build_overflow_test_services(tmp.path())?;

    for (label, svc) in [("pvovf1", &svc_ovf), ("legacy", &svc_leg)] {
        assert_eq!(
            query_sorted_accs(
                svc,
                Some("accession ^= 'IDR_'"),
                FilterSortOrder::LongestIdrDesc
            )?,
            ["IDR_400_LONG", "IDR_320_MID", "IDR_272_SHORT"],
            "{label}: single-key longest_idr_desc"
        );
        assert_eq!(
            query_chain_accs(svc, "accession ^= 'IDR_'", "longest_idr_desc,len_asc")?,
            ["IDR_400_LONG", "IDR_320_MID", "IDR_272_SHORT"],
            "{label}: longest_idr_desc,len_asc"
        );
        assert_eq!(
            query_chain_accs(svc, "accession ^= 'TM_'", "tm_helices_desc,len_asc")?,
            ["TM_19", "TM_16", "TM_15"],
            "{label}: tm_helices_desc,len_asc"
        );
        assert_eq!(
            query_chain_accs(svc, "accession ^= 'CC_'", "coiled_coils_desc,len_asc")?,
            ["CC_10", "CC_8", "CC_7"],
            "{label}: coiled_coils_desc,len_asc"
        );

        for wire in ["longest_idr_desc,gravy_asc", "gravy_asc,longest_idr_desc"] {
            let chain = FilterSortChain::parse_str(wire).unwrap();
            let page = FilterPageRequest::new(0, 10, chain.primary()).with_sort_chain(chain);
            let spec =
                MetadataFilterSpec::parse_where(Some("accession ^= 'IDR_'"))?.with_page(page);
            let recs_sum = svc.filter_metadata_with_summary(&spec)?.summary.records;
            let recs_mat = svc.materialize_filtered_seq_page_for_expr(&spec.expr, page)?;
            assert_eq!(
                recs_sum.iter().map(|r| r.seq_id).collect::<Vec<_>>(),
                recs_mat.iter().map(|r| r.seq_id).collect::<Vec<_>>(),
                "{label}: summary vs materialize parity failed for {wire}"
            );
            if wire == "longest_idr_desc,gravy_asc" {
                assert_eq!(
                    recs_sum
                        .iter()
                        .map(|r| r.accession.as_str())
                        .collect::<Vec<_>>(),
                    ["IDR_400_LONG", "IDR_320_MID", "IDR_272_SHORT"],
                    "{label}: {wire} exact IDR order"
                );
            }
        }

        let chain_tm_asc = FilterSortChain::parse_str("tm_helices_asc,len_desc").unwrap();
        let mk_tm_asc = svc
            .filter_metadata_with_summary(
                &MetadataFilterSpec::new(crate::dsl::FilterExpr::All).with_page(
                    FilterPageRequest::new(0, 5, chain_tm_asc.primary())
                        .with_sort_chain(chain_tm_asc),
                ),
            )?
            .summary
            .records;
        assert_eq!(mk_tm_asc.len(), 5);
        assert!(
            mk_tm_asc.windows(2).all(|w| (
                w[0].biophysics.tm_helices,
                std::cmp::Reverse(w[0].seq_len)
            ) <= (
                w[1].biophysics.tm_helices,
                std::cmp::Reverse(w[1].seq_len)
            )),
            "{label}: tm_helices_asc,len_desc must be globally monotonic on non-sentinel rows"
        );
    }

    Ok(())
}

struct SyntheticP3dChainSpec<'a> {
    acc: &'a str,
    sec: &'a str,
    seq: &'a str,
    source: pvault_core::types::StructureSource,
    resolution_hundredths: Option<u16>,
    col0_q: u8,
    quality_q: Vec<u8>,
    hinge_rad: Option<f32>,
}

fn build_synthetic_p3d_chain(
    spec: SyntheticP3dChainSpec<'_>,
    ss_fn: impl Fn(usize) -> pvault_core::types::SecondaryStructure,
) -> anyhow::Result<pvault_storage::p3d::P3dChainInput> {
    use core::f32::consts::PI;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, Residue, TaxId};
    use pvault_storage::p3d::{P3dChainInput, P3dVariantInput};

    let res: Vec<Residue> = spec.seq.bytes().filter_map(Residue::from_ascii).collect();
    let ang = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); res.len()];
    let atoms = synthesize_ideal_backbone(&res, &ang);
    let mut frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None)?;
    for (i, t) in frame.torsions.iter_mut().enumerate() {
        t.packed_meta = t.packed_meta.with_secondary_structure(ss_fn(i));
    }
    if !spec.quality_q.is_empty() {
        frame = frame.with_quality_q(spec.quality_q)?;
    }
    let variants = if let Some(rad) = spec.hinge_rad {
        let mut alt_ang = ang;
        let mid = alt_ang.len() / 2;
        for pair in &mut alt_ang[mid..] {
            pair.0 += rad;
        }
        let alt_atoms = synthesize_ideal_backbone(&res, &alt_ang);
        let alt_frame = AnchoredTorsionFrame::from_cartesian(&res, &alt_atoms, None)?;
        let delta = pvault_3d::conf_delta::ConformationDelta::extract(&frame, &alt_frame, 0)?;
        vec![P3dVariantInput {
            delta,
            condition_dict_id: 1,
            source: spec.source,
            mean_quality_q: spec.col0_q,
        }]
    } else {
        Vec::new()
    };
    let s3di = extract_3di_sequence(&atoms);
    Ok(P3dChainInput {
        accession: spec.acc.to_owned(),
        secondary_accession: Some(spec.sec.to_owned()),
        description: format!("Synthetic {}", spec.acc),
        tax_id: TaxId::new(9606),
        residues: res.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(res.len())?).unwrap(),
        resolution: spec
            .resolution_hundredths
            .and_then(ExperimentalResolution::from_hundredths),
        source: spec.source,
        col0_quality_q: spec.col0_q,
        col1_worst_quality_q: spec.col0_q.saturating_sub(5),
        states_3di: s3di,
        state0_frame: frame,
        variants,
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
}

struct P3dArchiveRow<'a> {
    acc: &'a str,
    sec: &'a str,
    seq: &'a str,
    source: pvault_core::types::StructureSource,
    res_h: Option<u16>,
    col0_q: u8,
    q_len: usize,
    hinge_rad: Option<f32>,
    ss_mode: u8,
}

fn ss_for_test_mode(mode: u8, idx: usize) -> pvault_core::types::SecondaryStructure {
    use pvault_core::types::SecondaryStructure;
    match mode {
        1 => {
            if idx < 48 {
                SecondaryStructure::Helix
            } else {
                SecondaryStructure::Sheet
            }
        }
        2 => {
            if idx < 54 {
                SecondaryStructure::Helix
            } else {
                SecondaryStructure::Loop
            }
        }
        3 => SecondaryStructure::Sheet,
        4 => {
            if idx < 30 {
                SecondaryStructure::Helix
            } else {
                SecondaryStructure::Sheet
            }
        }
        5 => SecondaryStructure::Loop,
        _ => SecondaryStructure::Helix,
    }
}

fn p3d_pred_row<'a>(
    acc: &'a str,
    sec: &'a str,
    seq: &'a str,
    col0_q: u8,
    hinge_rad: Option<f32>,
    ss_mode: u8,
) -> P3dArchiveRow<'a> {
    P3dArchiveRow {
        acc,
        sec,
        seq,
        source: pvault_core::types::StructureSource::AfdbSwissProt,
        res_h: None,
        col0_q,
        q_len: seq.len(),
        hinge_rad,
        ss_mode,
    }
}

fn p3d_exp_row<'a>(
    acc: &'a str,
    sec: &'a str,
    seq: &'a str,
    res_h: Option<u16>,
    col0_q: u8,
    q_len: usize,
    ss_mode: u8,
) -> P3dArchiveRow<'a> {
    P3dArchiveRow {
        acc,
        sec,
        seq,
        source: pvault_core::types::StructureSource::WwPdb,
        res_h,
        col0_q,
        q_len,
        hinge_rad: None,
        ss_mode,
    }
}

fn write_p3d_sort_test_archive(
    p3d_path: &std::path::Path,
    seq_base: &str,
    seq_hydro: &str,
    seq_polar: &str,
    seq_long: &str,
) -> anyhow::Result<()> {
    use pvault_storage::p3d::StructureVaultWriter;

    let rows = [
        p3d_pred_row("AF-P_PRED_HI-F1", "P_PRED_HI", seq_hydro, 70, None, 1),
        p3d_pred_row("AF-P_PRED_HI-F2", "P_PRED_HI", seq_hydro, 95, None, 2),
        p3d_pred_row("AF-P_PRED_LO-F1", "P_PRED_LO", seq_polar, 64, None, 3),
        p3d_exp_row("1AAA_A", "P_EXP_140", seq_base, Some(140), 99, 60, 4),
        p3d_exp_row("2BBB_A", "P_EXP_280", seq_long, Some(280), 40, 80, 5),
        p3d_exp_row("3NMR_A", "P_NMR_NO_RES", seq_base, None, 0, 0, 5),
        p3d_pred_row(
            "AF-P_HINGE_BIG-F1",
            "P_HINGE_BIG",
            seq_hydro,
            80,
            Some(0.65),
            6,
        ),
        p3d_pred_row(
            "AF-P_HINGE_SML-F1",
            "P_HINGE_SML",
            seq_polar,
            80,
            Some(0.18),
            6,
        ),
    ];
    let mut pw = StructureVaultWriter::new();
    for row in rows {
        let quality_q = if row.q_len == 0 {
            Vec::new()
        } else {
            vec![row.col0_q; row.q_len]
        };
        let ss_mode = row.ss_mode;
        pw.add_chain(build_synthetic_p3d_chain(
            SyntheticP3dChainSpec {
                acc: row.acc,
                sec: row.sec,
                seq: row.seq,
                source: row.source,
                resolution_hundredths: row.res_h,
                col0_q: row.col0_q,
                quality_q,
                hinge_rad: row.hinge_rad,
            },
            move |i| ss_for_test_mode(ss_mode, i),
        )?)?;
    }
    pw.finish(p3d_path)
}

fn build_p3d_sort_test_services(
    dir: &std::path::Path,
) -> anyhow::Result<(
    crate::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    crate::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
)> {
    use pvault_core::types::TopologyMode;
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::StructureVaultReader;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use std::io::Cursor;
    use std::sync::Arc;

    let seq_base = "ACDEFGHIKLMNPQRSTVWY".repeat(3);
    let seq_hydro = "IVLFMAIVLFMAIVLFMAIV".repeat(3);
    let seq_polar = "DEDEDEKRDEDEDEKRDEDE".repeat(3);
    let seq_no3d = "MNQSTACDEFGHIKLPRVWY".repeat(3);
    let seq_long = "ACDEFGHIKLMNPQRSTVWY".repeat(4);

    let sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID P3dFam\n#=GF AC PF92001.1\n",
            "P_PRED_HI {seq_hydro}\n",
            "P_PRED_LO {seq_polar}\n",
            "P_EXP_140 {seq_base}\n",
            "P_NMR_NO_RES {seq_base}\n",
            "P_HINGE_BIG {seq_hydro}\n",
            "P_HINGE_SML {seq_polar}\n",
            "P_NO_3D {seq_no3d}\n",
            "//\n",
            "# STOCKHOLM 1.0\n#=GF ID P3dFamLong\n#=GF AC PF92002.1\n",
            "P_EXP_280 {seq_long}\n",
            "//\n"
        ),
        seq_base = seq_base,
        seq_hydro = seq_hydro,
        seq_polar = seq_polar,
        seq_no3d = seq_no3d,
        seq_long = seq_long,
    );
    let pv_path = dir.join("p3d_sort.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&pv_path)?;

    let p3d_path = dir.join("p3d_sort.p3d");
    write_p3d_sort_test_archive(&p3d_path, &seq_base, &seq_hydro, &seq_polar, &seq_long)?;

    let pv_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);
    let p3d_reader = Arc::new(StructureVaultReader::open_path(&p3d_path)?);
    let svc_no_3d = crate::service::VaultService::new(Arc::clone(&pv_reader));
    let svc = crate::service::VaultService::new(pv_reader).with_structure_vault(p3d_reader);
    Ok((svc_no_3d, svc))
}

#[test]
fn test_p3d_five_sort_orders_modality_and_multikey() -> anyhow::Result<()> {
    use crate::dsl::{FilterExpr, FilterPageRequest, FilterSortChain, MetadataFilterSpec};

    let tmp = tempfile::tempdir()?;
    let (svc_no_3d, svc) = build_p3d_sort_test_services(tmp.path())?;

    // 0. Without .p3d attached, all 5 .p3d sorts degrade cleanly to seq_id ASC
    let no3d_recs = svc_no_3d
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
                0,
                10,
                FilterSortOrder::PlddtDesc,
            )),
        )?
        .summary
        .records;
    assert!(no3d_recs.windows(2).all(|w| w[0].seq_id < w[1].seq_id));

    // 1. plddt_desc: predicted only (95 > 80 == 80 > 64), experimental & no-3D strictly last
    let plddt = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
                0,
                10,
                FilterSortOrder::PlddtDesc,
            )),
        )?
        .summary
        .records;
    let plddt_accs: Vec<&str> = plddt.iter().map(|r| r.accession.as_str()).collect();
    assert_eq!(plddt_accs[0], "P_PRED_HI");
    assert_eq!(&plddt_accs[1..3], &["P_HINGE_BIG", "P_HINGE_SML"]);
    assert_eq!(plddt_accs[3], "P_PRED_LO");
    assert_eq!(
        &plddt_accs[4..],
        &["P_EXP_140", "P_NMR_NO_RES", "P_NO_3D", "P_EXP_280"]
    );

    // 2. resolution_asc: experimental with res > 0 only (1.40 A < 2.80 A); NMR & predicted last
    let res = svc
        .filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::All).with_page(
            FilterPageRequest::new(0, 10, FilterSortOrder::ResolutionAsc),
        ))?
        .summary
        .records;
    assert_eq!(res[0].accession, "P_EXP_140");
    assert_eq!(res[1].accession, "P_EXP_280");
    assert!(res[2..].windows(2).all(|w| w[0].seq_id < w[1].seq_id));

    // 3. hinge_rmsd_desc: 2-conformer chains only (BIG > SML), single-conformer & no-3D last
    let hinge = svc
        .filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::All).with_page(
            FilterPageRequest::new(0, 10, FilterSortOrder::HingeRmsdDesc),
        ))?
        .summary
        .records;
    assert_eq!(hinge[0].accession, "P_HINGE_BIG");
    assert_eq!(hinge[1].accession, "P_HINGE_SML");
    assert!(hinge[2..].windows(2).all(|w| w[0].seq_id < w[1].seq_id));

    // 4. sheet_pct_desc (`P_NO_3D` strictly last)
    let sheet = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
                0,
                10,
                FilterSortOrder::SheetPctDesc,
            )),
        )?
        .summary
        .records;
    assert_eq!(sheet[0].accession, "P_PRED_LO");
    assert_eq!(sheet[1].accession, "P_EXP_140");
    assert_eq!(sheet.last().unwrap().accession, "P_NO_3D");

    // 5. Multi-key .p3d chains in BOTH orders
    let c_pg = FilterSortChain::parse_str("plddt_desc,gravy_asc").unwrap();
    let pg = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All)
                .with_page(FilterPageRequest::new(0, 10, c_pg.primary()).with_sort_chain(c_pg)),
        )?
        .summary
        .records;
    assert_eq!(pg[0].accession, "P_PRED_HI");
    assert_eq!(pg[1].accession, "P_HINGE_SML");
    assert_eq!(pg[2].accession, "P_HINGE_BIG");

    let c_gp = FilterSortChain::parse_str("gravy_asc,plddt_desc").unwrap();
    let gp_page = FilterPageRequest::new(0, 10, c_gp.primary()).with_sort_chain(c_gp);
    let gp_sum = svc
        .filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::All).with_page(gp_page))?
        .summary
        .records;
    let gp_mat = svc.materialize_filtered_seq_page_for_expr(&FilterExpr::All, gp_page)?;
    assert_eq!(
        gp_sum.iter().map(|r| r.seq_id).collect::<Vec<_>>(),
        gp_mat.iter().map(|r| r.seq_id).collect::<Vec<_>>()
    );
    assert_eq!(gp_sum[0].accession, "P_HINGE_SML");
    assert_eq!(gp_sum[1].accession, "P_PRED_LO");
    Ok(())
}

#[test]
fn test_p3d_domain_slice_v9_and_1n_sibling_retention() -> anyhow::Result<()> {
    use crate::dsl::{FilterExpr, FilterPageRequest, MetadataFilterSpec};
    use pvault_core::types::{
        PfamTier, SecondaryStructure, StructureSource, TopologyMode, VaultEntityKind,
    };
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{StructureVaultReader, StructureVaultWriter};
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use std::io::Cursor;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let parent_seq = "ACDEFGHIKLMNPQRSTVWY".repeat(6);
    let mut slice_q = vec![92u8; 120];
    for slot in &mut slice_q[40..86] {
        *slot = 66;
    }
    let slice_p3d_path = tmp.path().join("dom_slice.p3d");
    let mut spw = StructureVaultWriter::new();
    spw.add_chain(build_synthetic_p3d_chain(
        SyntheticP3dChainSpec {
            acc: "AF-DOMPARENT-F1",
            sec: "DOMPARENT",
            seq: &parent_seq,
            source: StructureSource::AfdbSwissProt,
            resolution_hundredths: None,
            col0_q: 82,
            quality_q: slice_q,
            hinge_rad: None,
        },
        |i| {
            if (40..86).contains(&i) {
                SecondaryStructure::Sheet
            } else {
                SecondaryStructure::Helix
            }
        },
    )?)?;
    spw.finish(&slice_p3d_path)?;
    let slice_p3d = Arc::new(StructureVaultReader::open_path(&slice_p3d_path)?);

    let helix_sub = &parent_seq[0..40];
    let beta_sub = &parent_seq[40..86];
    let pfam_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID BetaDom\n#=GF AC PF93001.1\nDOMPARENT/41-86 {beta_sub}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID HelixDom\n#=GF AC PF93002.1\nDOMPARENT/1-40 {helix_sub}\n//\n",
        ),
        beta_sub = beta_sub,
        helix_sub = helix_sub,
    );
    let pfam_path = tmp.path().join("dom_slice.pvault");
    let mut fw =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(pfam_sto.as_bytes()), |c| {
        let tiers = vec![PfamTier::Seed as u8; c.members.len()];
        fw.add_cluster_with_tiers(c, &tiers)
    })?;
    fw.finish(&pfam_path)?;
    let pfam_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?);
    let pfam_svc = crate::service::VaultService::new(pfam_reader).with_structure_vault(slice_p3d);
    pfam_svc.rebuild_and_save_p3d_join_sidecar()?;
    pfam_svc.load_prebuilt_p3d_join_sidecar()?;

    let dom_plddt = pfam_svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
                0,
                10,
                FilterSortOrder::PlddtDesc,
            )),
        )?
        .summary
        .records;
    assert_eq!(
        dom_plddt.len(),
        2,
        "1:N sibling domains must both be retained"
    );
    assert_eq!(dom_plddt[0].accession, "DOMPARENT/1-40");
    assert_eq!(dom_plddt[1].accession, "DOMPARENT/41-86");

    let dom_sheet = pfam_svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
                0,
                10,
                FilterSortOrder::SheetPctDesc,
            )),
        )?
        .summary
        .records;
    assert_eq!(dom_sheet[0].accession, "DOMPARENT/41-86");
    assert_eq!(dom_sheet[1].accession, "DOMPARENT/1-40");
    Ok(())
}

#[test]
fn test_effective_sort_chain_single_key_override_p2_7() -> anyhow::Result<()> {
    use crate::dsl::{FilterExpr, FilterPageRequest, FilterSortChain, MetadataFilterSpec};
    use pvault_core::types::TopologyMode;
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use std::io::Cursor;
    use std::sync::Arc;

    // 1. Unit assertion on FilterPageRequest::effective_sort_chain & single sort_chain SSOT
    let one_key_chain = FilterSortChain::from_single(FilterSortOrder::SeqLenDesc);
    let req = FilterPageRequest {
        offset: 0,
        limit: 10,
        sort_chain: one_key_chain,
        ..FilterPageRequest::default()
    };
    assert_eq!(req.sort(), FilterSortOrder::SeqLenDesc);
    assert_eq!(req.effective_sort_chain(), one_key_chain);
    assert_eq!(
        req.effective_sort_chain().primary(),
        FilterSortOrder::SeqLenDesc
    );

    // 2. End-to-end execution respects 1-key sort_chain even when `page.sort == SeqIdAsc`
    let tmp = tempfile::tempdir()?;
    let sto = concat!(
        "# STOCKHOLM 1.0\n#=GF ID FamP27A\n#=GF AC PF94001.1\n",
        "SHORT_1 ACDEFGHIKL\n",
        "//\n",
        "# STOCKHOLM 1.0\n#=GF ID FamP27B\n#=GF AC PF94002.1\n",
        "LONG_2 ACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n",
        "//\n"
    );
    let p = tmp.path().join("p27.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
    w.finish(&p)?;
    let svc = crate::service::VaultService::new(Arc::new(VaultReader::open(
        LocalMmapStorage::open(&p)?,
    )?));
    let summary = svc
        .filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::All).with_page(req))?
        .summary;
    assert_eq!(summary.sort, FilterSortOrder::SeqLenDesc);
    assert_eq!(summary.records[0].accession, "LONG_2");
    assert_eq!(summary.records[1].accession, "SHORT_1");
    Ok(())
}

#[test]
fn test_legacy_charge_dual_sentinel_no_starvation() -> anyhow::Result<()> {
    use crate::dsl::{FilterExpr, FilterPageRequest, MetadataFilterSpec};
    use pvault_core::types::TopologyMode;
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use std::fmt::Write as _;
    use std::io::Cursor;
    use std::sync::Arc;

    let tmp = tempfile::tempdir()?;
    let mut sto = String::new();
    // 8 strongly basic (+charge, raw_u8 == 255) sequences with LOWER seq_ids (0..8)
    for i in 0..8usize {
        let seq = "K".repeat(80 + i * 5);
        let _ = writeln!(
            sto,
            "# STOCKHOLM 1.0\n#=GF ID PosFam{i}\n#=GF AC PF961{i:02}.1\nPOS_{i} {seq}\n//"
        );
    }
    // 3 strongly acidic (-charge, raw_u8 <= 1) sequences with HIGHER seq_ids (8..11)
    for (idx, len) in [(0usize, 80usize), (1, 120), (2, 100)] {
        let seq = "D".repeat(len);
        let _ = writeln!(
            sto,
            "# STOCKHOLM 1.0\n#=GF ID NegFam{idx}\n#=GF AC PF962{idx:02}.1\nNEG_{len} {seq}\n//"
        );
    }

    let src_path = tmp.path().join("chg_src.pvault");
    let leg_path = tmp.path().join("chg_legacy.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c))?;
    w.finish(&src_path)?;
    strip_pvovf1_to_legacy_vault(&src_path, &leg_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&leg_path)?)?);
    let view = reader.index_view();
    let soa = view.soa_biophys().expect("soa");
    assert!(soa.overflow().is_none());

    let mut all_bm = RoaringBitmap::new();
    all_bm.insert_range(0..11);

    // Direct collector check with tiny cap=4 (< 8 preceding opposite-sign sentinels):
    let head_only = collect_legacy_sentinel_ids(
        &soa,
        &all_bm,
        OverflowSortSpec::Charge,
        SortDirection::Asc,
        LegacySentinelScope::HeadOnly,
        4,
    );
    assert_eq!(
        head_only,
        vec![8, 9, 10],
        "HeadOnly must skip all 8 preceding +charge sentinels and collect all 3 -charge head sentinels"
    );

    let both_sides = collect_legacy_sentinel_ids(
        &soa,
        &all_bm,
        OverflowSortSpec::Charge,
        SortDirection::Asc,
        LegacySentinelScope::Both,
        4,
    );
    assert_eq!(
        both_sides,
        vec![8, 9, 10, 0, 1, 2, 3],
        "Both must give head sentinels an independent budget so preceding tail sentinels cannot starve them"
    );

    // End-to-end legacy ChargeAsc & ChargeDesc verification
    let svc = crate::service::VaultService::new(reader);
    let asc = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
                0,
                3,
                FilterSortOrder::ChargeAsc,
            )),
        )?
        .summary
        .records;
    assert_eq!(
        asc.iter().map(|r| r.accession.as_str()).collect::<Vec<_>>(),
        ["NEG_120", "NEG_100", "NEG_80"]
    );
    let desc = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(FilterPageRequest::new(
                0,
                3,
                FilterSortOrder::ChargeDesc,
            )),
        )?
        .summary
        .records;
    assert_eq!(
        desc.iter()
            .map(|r| r.accession.as_str())
            .collect::<Vec<_>>(),
        ["POS_7", "POS_6", "POS_5"]
    );
    Ok(())
}

#[test]
fn test_p3d_reverse_five_sort_orders_nulls_last_exact_and_structures() -> anyhow::Result<()> {
    use crate::dsl::{FilterExpr, FilterPageRequest, FilterSortChain, MetadataFilterSpec};

    let tmp = tempfile::tempdir()?;
    let (_svc_no_3d, svc) = build_p3d_sort_test_services(tmp.path())?;
    let run_accs = |order: FilterSortOrder| -> anyhow::Result<Vec<String>> {
        Ok(svc
            .filter_metadata_with_summary(
                &MetadataFilterSpec::new(FilterExpr::All)
                    .with_page(FilterPageRequest::new(0, 10, order)),
            )?
            .summary
            .records
            .into_iter()
            .map(|r| r.accession)
            .collect())
    };

    let plddt_asc = run_accs(FilterSortOrder::PlddtAsc)?;
    // `P_PRED_LO` (64) < `P_PRED_HI` (min(70, 95)=70) < `P_HINGE_BIG` (80) == `P_HINGE_SML` (80);
    // experimental & no-3D strictly NULLS LAST.
    assert_eq!(plddt_asc[0], "P_PRED_LO");
    assert_eq!(plddt_asc[1], "P_PRED_HI");
    assert_eq!(&plddt_asc[2..4], &["P_HINGE_BIG", "P_HINGE_SML"]);
    assert_eq!(
        &plddt_asc[4..],
        &["P_EXP_140", "P_NMR_NO_RES", "P_NO_3D", "P_EXP_280"]
    );

    let res_desc = run_accs(FilterSortOrder::ResolutionDesc)?;
    assert_eq!(res_desc[0], "P_EXP_280");
    assert_eq!(res_desc[1], "P_EXP_140");

    let hinge_asc = run_accs(FilterSortOrder::HingeRmsdAsc)?;
    assert_eq!(hinge_asc[0], "P_HINGE_SML");
    assert_eq!(hinge_asc[1], "P_HINGE_BIG");

    let sheet_asc = run_accs(FilterSortOrder::SheetPctAsc)?;
    assert_eq!(sheet_asc.last().map(String::as_str), Some("P_NO_3D"));
    assert_ne!(sheet_asc[0], "P_PRED_LO");
    assert_eq!(
        run_accs(FilterSortOrder::HelixPctAsc)?
            .last()
            .map(String::as_str),
        Some("P_NO_3D")
    );

    let c_exact_rev = FilterSortChain::parse_str("hinge_rmsd_asc,gravy_asc").unwrap();
    let exact_rev_page = FilterPageRequest::new(0, 10, c_exact_rev.primary())
        .with_sort_chain(c_exact_rev)
        .with_float_precision(crate::dsl::FilterFloatPrecision::Exact);
    let exact_rev = svc
        .filter_metadata_with_summary(
            &MetadataFilterSpec::new(FilterExpr::All).with_page(exact_rev_page),
        )?
        .summary
        .records;
    assert_eq!(exact_rev[0].accession, "P_HINGE_SML");
    assert_eq!(exact_rev[1].accession, "P_HINGE_BIG");

    let struct_stmt =
        crate::dsl::QueryStatement::parse("FROM structures ORDER BY hinge_rmsd_asc LIMIT 10")?;
    let crate::service::QueryStatementOutcome::Structures(struct_rep) =
        crate::service::execute_structures_query_statement(
            svc.structure_vault().expect("p3d"),
            &[&svc],
            &struct_stmt,
            "FROM structures ORDER BY hinge_rmsd_asc LIMIT 10",
            crate::service::QueryStatementExecOptions::default(),
        )?
    else {
        panic!("expected Structures outcome");
    };
    assert_eq!(struct_rep.chains[0].accession, "AF-P_HINGE_SML-F1");
    assert_eq!(struct_rep.chains[1].accession, "AF-P_HINGE_BIG-F1");
    assert!(struct_rep.chains[0].hinge_rmsd.unwrap() <= struct_rep.chains[1].hinge_rmsd.unwrap());
    assert!(
        struct_rep.chains[2..]
            .iter()
            .all(|c| c.hinge_rmsd.is_none())
    );
    Ok(())
}

fn build_sort_window_test_service(
    dir: &std::path::Path,
) -> anyhow::Result<(
    crate::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
    std::sync::Arc<
        pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    >,
)> {
    use pvault_core::types::{CanonicalSpan0, Residue, StructureSource, TaxId, TopologyMode};
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use std::io::Cursor;
    use std::sync::Arc;

    let sto = concat!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\n#=GF AC PF97001.1\nSEQ_A ACDEFGHIKLMNPQRSTVWY\n//\n",
        "# STOCKHOLM 1.0\n#=GF ID FamB\n#=GF AC PF97002.1\nSEQ_B KKKKKRRRRRDDDDDEEEEE\n//\n"
    );
    let vp = dir.join("win.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&vp)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vp)?)?);

    let p3d_path = dir.join("win.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
    let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
    let state0_frame =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
    pw.add_chain(P3dChainInput {
        accession: "SEQ_A".to_owned(),
        secondary_accession: None,
        description: "win p3d chain".to_owned(),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(0, 20).expect("span"),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 90,
        col1_worst_quality_q: 85,
        residues,
        states_3di,
        state0_frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open_path(&p3d_path)?);
    let svc = crate::service::VaultService::new(reader).with_structure_vault(Arc::clone(&p3d));
    Ok((svc, p3d))
}

#[test]
fn test_max_sort_window_enforced_before_offset_ge_total_and_empty_short_circuits()
-> anyhow::Result<()> {
    use crate::dsl::{
        FilterExpr, FilterFloatPrecision, FilterPageRequest, FilterSortChain, MAX_SORT_WINDOW,
        MetadataFilterSpec,
    };

    let tmp = tempfile::tempdir()?;
    let (svc, p3d) = build_sort_window_test_service(tmp.path())?;
    let ranked_chains = [
        FilterSortChain::from_single(FilterSortOrder::GravyAsc),
        FilterSortChain::parse_str("gravy_asc,len_asc").unwrap(),
        FilterSortChain::from_single(FilterSortOrder::PlddtAsc),
    ];

    for chain in ranked_chains {
        for prec in [FilterFloatPrecision::Quantized, FilterFloatPrecision::Exact] {
            for (offset, limit) in [
                (u64::MAX, 1u16),
                (u64::MAX, 0u16),
                (MAX_SORT_WINDOW, 1u16),
                (MAX_SORT_WINDOW + 1, 0u16),
            ] {
                let page = FilterPageRequest::new(offset, limit, chain.primary())
                    .with_sort_chain(chain)
                    .with_float_precision(prec);
                let spec = MetadataFilterSpec::new(FilterExpr::All).with_page(page);
                let err = svc.filter_metadata_with_summary(&spec).unwrap_err();
                assert!(err.to_string().contains("MAX_SORT_WINDOW"), "{err}");
                assert!(
                    svc.materialize_filtered_seq_page_for_expr(&FilterExpr::Empty, page)
                        .is_err()
                );
                assert!(
                    crate::service::select_sorted_p3d_chain_ids(
                        &p3d,
                        &RoaringBitmap::new(),
                        page,
                        chain
                    )
                    .is_err()
                );
            }
            for (offset, limit) in [(0u64, 0u16), (MAX_SORT_WINDOW, 0u16)] {
                let page = FilterPageRequest::new(offset, limit, chain.primary())
                    .with_sort_chain(chain)
                    .with_float_precision(prec);
                let rep = svc.filter_metadata_with_summary(
                    &MetadataFilterSpec::new(FilterExpr::All).with_page(page),
                )?;
                assert_eq!(rep.summary.matched_seq_count, 2);
                assert!(rep.summary.records.is_empty());
            }
        }
    }
    Ok(())
}

#[test]
fn test_max_sort_window_ordinal_federated_and_cluster_parity() -> anyhow::Result<()> {
    use crate::dsl::{
        FilterClusterSortOrder, FilterExpr, FilterPageRequest, FilterSortChain, MetadataFilterSpec,
    };

    let tmp = tempfile::tempdir()?;
    let (svc, p3d) = build_sort_window_test_service(tmp.path())?;
    for ord in [FilterSortOrder::SeqIdAsc, FilterSortOrder::SeqIdDesc] {
        for limit in [0u16, 1u16] {
            let page = FilterPageRequest::new(u64::MAX, limit, ord);
            let rep = svc.filter_metadata_with_summary(
                &MetadataFilterSpec::new(FilterExpr::All).with_page(page),
            )?;
            assert!(rep.summary.records.is_empty());
            assert!(
                crate::service::select_sorted_p3d_chain_ids(
                    &p3d,
                    &RoaringBitmap::new(),
                    page,
                    FilterSortChain::from_single(ord),
                )?
                .is_empty()
            );
        }
    }

    let services = vec![("v1".to_owned(), svc.clone()), ("v2".to_owned(), svc)];
    let bad_page = FilterPageRequest::new(u64::MAX, 1, FilterSortOrder::GravyAsc);
    let bad_spec = MetadataFilterSpec::new(FilterExpr::All).with_page(bad_page);
    assert!(
        crate::service::federated_materialize_filtered_seq_page(&services, &bad_spec, bad_page)
            .is_err()
    );
    assert!(
        crate::service::federated_export_filtered_fasta(&services, &bad_spec, bad_page).is_err()
    );
    let bad_zero = FilterPageRequest::new(u64::MAX, 0, FilterSortOrder::GravyAsc);
    assert!(
        crate::service::federated_materialize_filtered_seq_page(&services, &bad_spec, bad_zero)
            .is_err()
    );
    assert!(
        crate::service::validate_cluster_sort_window(
            u64::MAX,
            0,
            FilterClusterSortOrder::MatchedMembersDesc
        )
        .is_err()
    );
    assert!(
        crate::service::validate_cluster_sort_window(
            0,
            0,
            FilterClusterSortOrder::MatchedMembersDesc
        )
        .is_ok()
    );
    assert!(
        crate::service::validate_cluster_sort_window(
            u64::MAX,
            1,
            FilterClusterSortOrder::ClusterIdAsc
        )
        .is_ok()
    );
    Ok(())
}

struct McRevChainSpec {
    chain_acc: &'static str,
    prot_acc: &'static str,
    seq: &'static str,
    is_pred: bool,
    q0: u8,
    res_h: Option<u16>,
}

const MC_REV_CHAINS: [McRevChainSpec; 6] = [
    McRevChainSpec {
        chain_acc: "AF-SINGLE_P-F1",
        prot_acc: "SINGLE_P",
        seq: "ACDEFGHIKLMNPQRSTVWY",
        is_pred: true,
        q0: 75,
        res_h: None,
    },
    McRevChainSpec {
        chain_acc: "1SGL_A",
        prot_acc: "SINGLE_P",
        seq: "ACDEFGHIKLMNPQRSTVWY",
        is_pred: false,
        q0: 30,
        res_h: Some(220),
    },
    McRevChainSpec {
        chain_acc: "AF-MULTI_P-F1",
        prot_acc: "MULTI_P",
        seq: "KLMNPQRSTVWYACDEFGHI",
        is_pred: true,
        q0: 92,
        res_h: None,
    },
    McRevChainSpec {
        chain_acc: "AF-MULTI_P-F2",
        prot_acc: "MULTI_P",
        seq: "KLMNPQRSTVWYACDEFGHI",
        is_pred: true,
        q0: 55,
        res_h: None,
    },
    McRevChainSpec {
        chain_acc: "1MLT_A",
        prot_acc: "MULTI_P",
        seq: "KLMNPQRSTVWYACDEFGHI",
        is_pred: false,
        q0: 30,
        res_h: Some(140),
    },
    McRevChainSpec {
        chain_acc: "2MLT_A",
        prot_acc: "MULTI_P",
        seq: "KLMNPQRSTVWYACDEFGHI",
        is_pred: false,
        q0: 30,
        res_h: Some(360),
    },
];

fn build_multichain_reverse_p3d_service(
    dir: &std::path::Path,
) -> anyhow::Result<crate::service::VaultService<pvault_storage::backend::LocalMmapStorage>> {
    use pvault_core::types::{
        CanonicalSpan0, ExperimentalResolution, Residue, StructureSource, TaxId, TopologyMode,
    };
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use std::io::Cursor;
    use std::sync::Arc;

    let sto = concat!(
        "# STOCKHOLM 1.0\n#=GF ID F1\n#=GF AC PF98001.1\nSINGLE_P ACDEFGHIKLMNPQRSTVWY\n//\n",
        "# STOCKHOLM 1.0\n#=GF ID F2\n#=GF AC PF98002.1\nMULTI_P KLMNPQRSTVWYACDEFGHI\n//\n",
        "# STOCKHOLM 1.0\n#=GF ID F3\n#=GF AC PF98003.1\nNO_3D_P WYVTSRQPNMLKIHGFEDCA\n//\n"
    );
    let vp = dir.join("mc_rev.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&vp)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vp)?)?);

    let p3d_path = dir.join("mc_rev.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
    for spec in MC_REV_CHAINS {
        let residues: Vec<Residue> = spec.seq.bytes().filter_map(Residue::from_ascii).collect();
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(
            &residues,
            &vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()],
        );
        let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
        let frame = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
        let source = if spec.is_pred {
            StructureSource::AfdbSwissProt
        } else {
            StructureSource::WwPdb
        };
        let resolution = spec.res_h.and_then(ExperimentalResolution::from_hundredths);
        pw.add_chain(P3dChainInput {
            accession: spec.chain_acc.to_owned(),
            secondary_accession: Some(spec.prot_acc.to_owned()),
            description: "mc".to_owned(),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, 20).expect("span"),
            resolution,
            source,
            col0_quality_q: spec.q0,
            col1_worst_quality_q: spec.q0,
            residues,
            states_3di,
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    pw.finish(&p3d_path)?;
    let svc = crate::service::VaultService::new(reader)
        .with_structure_vault(Arc::new(StructureVaultReader::open_path(&p3d_path)?));
    svc.rebuild_and_save_p3d_join_sidecar()?;
    svc.load_prebuilt_p3d_join_sidecar()?;
    Ok(svc)
}

#[test]
fn test_multichain_reverse_p3d_sort_and_missing_dssp_abs_null_safety() -> anyhow::Result<()> {
    use crate::dsl::{FilterExpr, FilterPageRequest, MetadataFilterSpec};

    let tmp = tempfile::tempdir()?;
    let svc = build_multichain_reverse_p3d_service(tmp.path())?;

    for order in [
        FilterSortOrder::PlddtAsc,
        FilterSortOrder::PlddtDesc,
        FilterSortOrder::ResolutionAsc,
        FilterSortOrder::ResolutionDesc,
    ] {
        let recs = svc
            .filter_metadata_with_summary(
                &MetadataFilterSpec::new(FilterExpr::All)
                    .with_page(FilterPageRequest::new(0, 10, order)),
            )?
            .summary
            .records;
        let accs: Vec<&str> = recs.iter().map(|r| r.accession.as_str()).collect();
        assert_eq!(accs, vec!["MULTI_P", "SINGLE_P", "NO_3D_P"], "{order:?}");
    }

    let h50 = svc.evaluate_filter_expr(&FilterExpr::parse("ABS(helix_pct - 50.0) <= 50.0")?)?;
    let h60 = svc.evaluate_filter_expr(&FilterExpr::parse("ABS(helix_pct - 50.0) <= 60.0")?)?;
    let h_bet = svc.evaluate_filter_expr(&FilterExpr::parse("helix_pct BETWEEN 0.0 AND 100.0")?)?;
    assert!(h50 == h_bet && h60 == h_bet && !h50.contains(2));
    Ok(())
}

#[test]
fn test_filter_histogram_policy_skip_default_and_sort_chain_single_ssot() {
    use crate::dsl::{FilterHistogramPolicy, FilterPageRequest, FilterSortChain, FilterSortOrder};

    assert_eq!(
        FilterHistogramPolicy::default(),
        FilterHistogramPolicy::SkipHistograms
    );
    let all_ctors = [
        FilterPageRequest::default(),
        FilterPageRequest::new(0, 20, FilterSortOrder::SeqLenDesc),
        FilterPageRequest::new_interactive(0, Some(20)),
        FilterPageRequest::summary_only(),
    ];
    for req in all_ctors {
        assert_eq!(
            req.histograms,
            FilterHistogramPolicy::SkipHistograms,
            "all FilterPageRequest constructors must default to SkipHistograms"
        );
    }

    let chain = FilterSortChain::parse_str("len_desc,gravy_asc").expect("chain");
    let req = FilterPageRequest::default().with_sort_chain(chain);
    assert_eq!(req.sort(), FilterSortOrder::SeqLenDesc);
    assert_eq!(req.effective_sort_chain(), chain);

    let single = req.with_sort(FilterSortOrder::PiAsc);
    assert_eq!(single.sort(), FilterSortOrder::PiAsc);
    assert_eq!(
        single.effective_sort_chain(),
        FilterSortChain::from_single(FilterSortOrder::PiAsc)
    );
}
