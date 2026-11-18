//! Unit tests for `pvault_core::types::raw_p3d`.

use super::*;

#[test]
fn test_soa_structure3d_and_cofactor_validated_view_parity() {
    let num_chains = 4usize;
    let cof_hdr = RawCofactorSubArenaHeader {
        magic: PV3D_COFACTOR_MAGIC,
        num_cofactors: 2,
        num_contact_chains: 2,
        total_chain_cofactors: 2,
        total_contact_positions: 2,
        bitmap_arena_byte_len: 0,
        reserved: 0,
    };
    let mut cofactor_raw = Vec::new();
    cofactor_raw.extend_from_slice(bytemuck::bytes_of(&cof_hdr));
    let codes = [
        CofactorCode::from_ascii_trimmed("HEM").expect("HEM"),
        CofactorCode::from_ascii_trimmed("ZN").expect("ZN"),
    ];
    cofactor_raw.extend_from_slice(bytemuck::cast_slice(&codes));
    cofactor_raw.extend_from_slice(bytemuck::cast_slice(&[0u32, 0, 0])); // cofactor_bitmap_offsets
    cofactor_raw.extend_from_slice(bytemuck::cast_slice(&[0u32, 2])); // contact_chain_ids
    cofactor_raw.extend_from_slice(bytemuck::cast_slice(&[0u32, 1, 2])); // chain_cofactor_offsets
    cofactor_raw.extend_from_slice(bytemuck::cast_slice(&[0u32, 1, 2])); // chain_pos_offsets
    cofactor_raw.extend_from_slice(bytemuck::cast_slice(&[1u16, 0])); // chain_cofactor_ids
    cofactor_raw.extend_from_slice(bytemuck::cast_slice(&[10u16, 42])); // chain_contact_positions
    let aligned_cof_len = (cofactor_raw.len() + 63) & !63;
    let mut cof_aligned: Vec<RawSoaStructure3dHeader> =
        vec![bytemuck::Zeroable::zeroed(); aligned_cof_len / 64];
    let cofactor_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut cof_aligned);
    cofactor_bytes[..cofactor_raw.len()].copy_from_slice(&cofactor_raw);

    let full_cof = CofactorSubArenaView::from_sub_slice(cofactor_bytes, num_chains)
        .expect("valid cofactor sub-arena");
    let fast_cof = CofactorSubArenaView::from_validated_sub_slice(cofactor_bytes, num_chains)
        .expect("valid fast cofactor sub-arena");
    assert_eq!(full_cof.cofactor_codes, fast_cof.cofactor_codes);
    assert_eq!(full_cof.contact_chain_ids, fast_cof.contact_chain_ids);
    assert!(
        CofactorSubArenaView::from_validated_sub_slice(cofactor_bytes, 2).is_none(),
        "Out-of-range contact_chain_id >= expected_num_chains must be rejected"
    );

    let col_stride = aligned_p3d_u8_col_byte_len(num_chains);
    let hdr_len = core::mem::size_of::<RawSoaStructure3dHeader>();
    let u16_stride = aligned_p3d_u16_col_byte_len(num_chains);
    let mut u8_col_offsets = [0u32; Structure3dColumnId::BASE_U8_COL_COUNT];
    for (i, slot) in u8_col_offsets.iter_mut().enumerate() {
        *slot = u32::try_from(hdr_len + i * col_stride).expect("fits");
    }
    let resolution_offset = u32::try_from(hdr_len + 6 * col_stride).expect("fits");
    let conf_count_offset = u32::try_from(hdr_len + 6 * col_stride + u16_stride).expect("fits");
    let license_col_offset =
        u32::try_from(hdr_len + 6 * col_stride + 2 * u16_stride).expect("fits");
    let cof_off = expected_soa_structure3d_byte_len(num_chains);
    let total_len = cof_off + cofactor_bytes.len();
    let mut buf_aligned: Vec<RawSoaStructure3dHeader> =
        vec![bytemuck::Zeroable::zeroed(); total_len.div_ceil(64)];
    let buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut buf_aligned)[..total_len];
    let hdr = RawSoaStructure3dHeader {
        magic: PV3D_SOA_MAGIC,
        num_chains: num_chains as u64,
        u8_col_offsets,
        resolution_offset,
        conf_count_offset,
        license_col_offset,
        cofactor_arena_offset: u32::try_from(cof_off).expect("fits"),
        cofactor_index_byte_len: u32::try_from(cofactor_bytes.len()).expect("fits"),
        gap_arena_offset: 0,
    };
    buf[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));
    buf[cof_off..cof_off + cofactor_bytes.len()].copy_from_slice(cofactor_bytes);

    let v_full = SoaStructure3dView::from_bytes(buf, num_chains).expect("from_bytes");
    let v_fast =
        SoaStructure3dView::from_validated_bytes(buf, num_chains).expect("from_validated_bytes");
    assert_eq!(v_full.num_chains(), v_fast.num_chains());
    assert_eq!(
        v_full.cofactors.contact_chain_ids,
        v_fast.cofactors.contact_chain_ids
    );
    assert_eq!(
        v_full.summarize_licenses(),
        vec![(LicenseKind::Cc0PublicDomain, 4)],
        "Unannotated license column bytes (0) must fall back to source default (WwPdb -> CC0-1.0)"
    );
}

fn build_modality_test_soa_fixture() -> (Vec<RawSoaStructure3dHeader>, usize, usize) {
    use crate::column_stats::{ColumnCdf256, P3dColumnStats, p3d_joint_quality_histogram_bins};

    let num_chains = 5usize;
    let col_stride = aligned_p3d_u8_col_byte_len(num_chains);
    let hdr_len = core::mem::size_of::<RawSoaStructure3dHeader>();
    let u16_stride = aligned_p3d_u16_col_byte_len(num_chains);
    let mut u8_col_offsets = [0u32; Structure3dColumnId::BASE_U8_COL_COUNT];
    for (i, slot) in u8_col_offsets.iter_mut().enumerate() {
        *slot = u32::try_from(hdr_len + i * col_stride).expect("fits");
    }
    let resolution_offset = u32::try_from(hdr_len + 6 * col_stride).expect("fits");
    let conf_count_offset = u32::try_from(hdr_len + 6 * col_stride + u16_stride).expect("fits");
    let license_col_offset =
        u32::try_from(hdr_len + 6 * col_stride + 2 * u16_stride).expect("fits");
    let base_soa_len = expected_soa_structure3d_byte_len(num_chains);
    let stats_bytes_len = core::mem::size_of::<RawP3dColumnStats>();
    let full_len = base_soa_len + stats_bytes_len;

    let mut aligned_words: Vec<RawSoaStructure3dHeader> =
        vec![bytemuck::Zeroable::zeroed(); full_len.div_ceil(64)];
    let raw_buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned_words)[..full_len];
    let hdr = RawSoaStructure3dHeader {
        magic: PV3D_SOA_MAGIC,
        num_chains: num_chains as u64,
        u8_col_offsets,
        resolution_offset,
        conf_count_offset,
        license_col_offset,
        cofactor_arena_offset: 0,
        cofactor_index_byte_len: 0,
        gap_arena_offset: 0,
    };
    raw_buf[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));
    let col0 = [37u8, 170, 0, 92, UNANNOTATED_PLDDT_SENTINEL];
    let col1 = [90u8, 220, 0, 68, UNANNOTATED_PLDDT_SENTINEL];
    let col2 = [
        StructureSource::WwPdb.as_u8(),
        StructureSource::WwPdb.as_u8(),
        StructureSource::WwPdb.as_u8(),
        StructureSource::AfdbSwissProt.as_u8(),
        StructureSource::Custom.as_u8(),
    ];
    raw_buf[u8_col_offsets[0] as usize..u8_col_offsets[0] as usize + num_chains]
        .copy_from_slice(&col0);
    raw_buf[u8_col_offsets[1] as usize..u8_col_offsets[1] as usize + num_chains]
        .copy_from_slice(&col1);
    raw_buf[u8_col_offsets[2] as usize..u8_col_offsets[2] as usize + num_chains]
        .copy_from_slice(&col2);

    let mut stats = P3dColumnStats::EMPTY;
    let mut mean_plddt_h = [0u16; 256];
    let mut min_plddt_h = [0u16; 256];
    let mut mean_bf_h = [0u16; 256];
    let mut max_bf_h = [0u16; 256];
    let mut helix_h = [0u16; 256];
    for (is_exp, c0, c1, count) in [(true, 40u8, 60u8, 140usize), (false, 90, 75, 860)] {
        let (mp, mnp, mb, mxb) = p3d_joint_quality_histogram_bins(is_exp, c0, c1);
        for _ in 0..count {
            mean_plddt_h[usize::from(mp)] += 1;
            min_plddt_h[usize::from(mnp)] += 1;
            mean_bf_h[usize::from(mb)] += 1;
            max_bf_h[usize::from(mxb)] += 1;
            helix_h[80] += 1;
        }
    }
    stats.u8_col_cdf[0] = ColumnCdf256::from_histogram(&mean_plddt_h);
    stats.u8_col_cdf[1] = ColumnCdf256::from_histogram(&min_plddt_h);
    stats.u8_col_cdf[3] = ColumnCdf256::from_histogram(&helix_h);
    stats.mean_bfactor_cdf = ColumnCdf256::from_histogram(&mean_bf_h);
    stats.max_bfactor_cdf = ColumnCdf256::from_histogram(&max_bf_h);
    raw_buf[base_soa_len..full_len]
        .copy_from_slice(bytemuck::bytes_of(&RawP3dColumnStats::from_stats(stats)));
    (aligned_words, num_chains, base_soa_len)
}

#[test]
fn test_soa_section4_tail_bounds_and_modality_simd_parity() {
    let (aligned_words, num_chains, base_soa_len) = build_modality_test_soa_fixture();
    let full_len = base_soa_len + core::mem::size_of::<RawP3dColumnStats>();
    let raw_buf: &[u8] = &bytemuck::cast_slice(&aligned_words)[..full_len];

    let view_no_tail =
        SoaStructure3dView::from_bytes(&raw_buf[..base_soa_len], num_chains).expect("0 tail");
    assert!(view_no_tail.column_stats().is_none());
    let view_legacy_tail = SoaStructure3dView::from_bytes(
        &raw_buf[..base_soa_len + LEGACY_RAW_P3D_COLUMN_STATS_BYTES],
        num_chains,
    )
    .expect("5184 legacy tail");
    assert!(view_legacy_tail.column_stats().is_none());
    assert!(
        SoaStructure3dView::from_bytes(&raw_buf[..base_soa_len + 64], num_chains).is_none(),
        "Corrupt/unexpected Section 4 tail length must fail closed"
    );

    let view = SoaStructure3dView::from_bytes(raw_buf, num_chains).expect("6208 tail");
    assert!(view.column_stats().is_some());
    assert_eq!(view.predicted_mean_plddt_at(0), None);
    assert_eq!(view.experimental_mean_bfactor_at(0), Some(18.5));
    assert_eq!(view.experimental_mean_bfactor_at(2), None);
    assert_eq!(view.predicted_mean_plddt_at(3), Some(92));
    assert_eq!(view.predicted_mean_plddt_at(4), None);

    let pred_plddt80 = CompiledStructure3dPredicate::from_u8_domain_with_modality(
        Structure3dColumnId::MeanPlddt,
        P3dQualityModality::PredictedOnly,
        0,
        100,
        |q| q >= 80,
    );
    assert_eq!(
        pred_plddt80.evaluate_soa_chunk64(&view, 0, num_chains),
        1u64 << 3
    );
    for i in 0..num_chains {
        assert_eq!(pred_plddt80.evaluate_chain(&view, i), i == 3);
    }

    let pred_bf_le40 = CompiledStructure3dPredicate::from_u8_domain_with_modality(
        Structure3dColumnId::MeanPlddt,
        P3dQualityModality::ExperimentalNonZero,
        1,
        255,
        |q| f32::from(q) * 0.5 <= 40.0,
    );
    assert_eq!(
        pred_bf_le40.evaluate_soa_chunk64(&view, 0, num_chains),
        1u64 << 0
    );
    for i in 0..num_chains {
        assert_eq!(pred_bf_le40.evaluate_chain(&view, i), i == 0);
    }

    let pred_helix =
        CompiledStructure3dPredicate::from_u8_domain(Structure3dColumnId::HelixPct, 200, |q| {
            f32::from(q) * 0.5 >= 20.0
        });
    assert_eq!(pred_bf_le40.est_survival_permille(view.column_stats()), 140);
    assert_eq!(pred_helix.est_survival_permille(view.column_stats()), 1000);
}

#[test]
fn test_polymer_gap_sub_arena_and_canonical_domain_translation() {
    let gaps = [PolymerGapRun::new(56, 14)];
    // Modeled: 25..=80 (r = 0..=55), missing loop 81..=94 (14 aa), 95..=120 (r = 56..=81)
    assert_eq!(polymer_offset_0based_slice(&gaps, 0), 0);
    assert_eq!(polymer_offset_0based_slice(&gaps, 55), 55);
    assert_eq!(polymer_offset_0based_slice(&gaps, 56), 70);
    assert_eq!(polymer_offset_0based_slice(&gaps, 81), 95);
    assert_eq!(polymer_span_len_slice(&gaps, 82), 96);
    assert_eq!(polymer_sep_slice(&gaps, 55, 56), 15);
    assert!(has_gap_run_at_slice(&gaps, 56));
    assert!(!has_gap_run_at_slice(&gaps, 55));

    assert_eq!(
        translate_canonical_1based_exact(24, 82, &gaps, 95, 120),
        Some(56..82)
    );
    assert_eq!(
        translate_canonical_1based_exact(24, 82, &gaps, 95, 106),
        Some(56..68)
    );
    assert_eq!(
        translate_canonical_1based_exact(24, 82, &gaps, 25, 80),
        Some(0..56)
    );
    assert_eq!(
        translate_canonical_1based_exact(24, 82, &gaps, 25, 120),
        None,
        "Domain spanning missing internal loop must not claim exact 1:1 span"
    );
    assert_eq!(
        translate_canonical_1based_modeled_subspan(24, 82, &gaps, 25, 120),
        Some(0..82)
    );
    assert_eq!(
        translate_canonical_1based_modeled_subspan(24, 82, &gaps, 85, 120),
        Some(56..82)
    );
    assert_eq!(
        translate_canonical_1based_modeled_subspan(24, 82, &gaps, 82, 90),
        None
    );
    assert_eq!(
        translate_canonical_1based_modeled_subspan(24, 82, &gaps, 200, 250),
        None
    );

    let mut raw = Vec::new();
    let raw_unpadded_len = core::mem::size_of::<RawPolymerGapSubArenaHeader>() + 4 + 8 + 4;
    let padded_len = (raw_unpadded_len + 63) & !63;
    let gap_hdr = RawPolymerGapSubArenaHeader {
        magic: PV3D_GAP_MAGIC,
        num_gapped_chains: 1,
        total_gap_runs: 1,
        padded_byte_len: u32::try_from(padded_len).expect("fits"),
        reserved: [0; 3],
    };
    raw.extend_from_slice(bytemuck::bytes_of(&gap_hdr));
    raw.extend_from_slice(bytemuck::cast_slice(&[2u32]));
    raw.extend_from_slice(bytemuck::cast_slice(&[0u32, 1]));
    raw.extend_from_slice(bytemuck::cast_slice(&gaps));
    raw.resize(padded_len, 0);
    let mut aligned_words: Vec<RawSoaStructure3dHeader> =
        vec![bytemuck::Zeroable::zeroed(); padded_len / 64];
    bytemuck::cast_slice_mut::<_, u8>(&mut aligned_words).copy_from_slice(&raw);
    let sub_bytes: &[u8] = bytemuck::cast_slice(&aligned_words);
    let gv = PolymerGapSubArenaView::from_sub_slice(sub_bytes, 4).expect("valid gap sub-arena");
    assert!(gv.present);
    assert_eq!(gv.gap_chain_ids, &[2]);
    assert_eq!(gv.gap_runs, &gaps);
    assert!(PolymerGapSubArenaView::from_sub_slice(sub_bytes, 2).is_none());
}
