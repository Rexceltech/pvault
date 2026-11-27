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

fn build_test_assembly_sub_arena_bytes(
    metas: &[RawChainAssemblyMeta],
    chain_to_entry: &[u32],
    entry_op_offsets: &[u32],
    ops: &[RawAssemblyOp],
) -> Vec<RawSoaStructure3dHeader> {
    let num_chains = metas.len();
    let num_entries = entry_op_offsets.len().saturating_sub(1);
    let total_ops = ops.len();
    let layout =
        expected_assembly_sub_arena_layout(num_chains, num_entries, total_ops).expect("layout");
    let hdr = RawAssemblyOpSubArenaHeader {
        magic: PV3D_ASSEMBLY_MAGIC,
        num_chains: u32::try_from(num_chains).expect("fits"),
        num_entries: u32::try_from(num_entries).expect("fits"),
        total_ops: u32::try_from(total_ops).expect("fits"),
        flags: 0,
        padded_byte_len: layout.padded_byte_len as u64,
        reserved: [0; 4],
    };
    let mut blocks: Vec<RawSoaStructure3dHeader> =
        vec![bytemuck::Zeroable::zeroed(); layout.padded_byte_len / 64];
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut blocks);
    bytes[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
    bytes[layout.meta_start..layout.meta_end].copy_from_slice(bytemuck::cast_slice(metas));
    bytes[layout.chain_to_entry_start..layout.chain_to_entry_end]
        .copy_from_slice(bytemuck::cast_slice(chain_to_entry));
    bytes[layout.offsets_start..layout.offsets_end]
        .copy_from_slice(bytemuck::cast_slice(entry_op_offsets));
    bytes[layout.ops_start..layout.ops_end].copy_from_slice(bytemuck::cast_slice(ops));
    blocks
}

fn sample_rot_z_op() -> RawAssemblyOp {
    RawAssemblyOp {
        rot_3x3: [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        trans: [10.0, -5.0, 2.0],
        source_chain_id: 0,
        mate_chain_label: RawAssemblyOp::encode_mate_chain_label("A#2"),
        flags: ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK,
        assembly_id: 1,
        reserved: [0; 6],
    }
}

#[test]
fn test_assembly_sub_arena_pod_layout_validation_and_se3_transform() {
    assert_eq!(core::mem::size_of::<RawAssemblyOpSubArenaHeader>(), 64);
    assert_eq!(core::mem::align_of::<RawAssemblyOpSubArenaHeader>(), 64);
    assert_eq!(core::mem::size_of::<RawChainAssemblyMeta>(), 8);
    assert_eq!(core::mem::align_of::<RawChainAssemblyMeta>(), 4);
    assert_eq!(core::mem::size_of::<RawAssemblyOp>(), 64);
    assert_eq!(core::mem::align_of::<RawAssemblyOp>(), 64);

    let op = sample_rot_z_op();
    assert!(op.is_valid_proper_se3());
    assert!(op.is_valid_for_chain_count(3));
    assert!(!op.is_valid_for_chain_count(0));
    assert_eq!(op.mate_chain_label_str(), "A#2");

    let mut out = Vec::new();
    apply_se3_transform_coords(&[[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], &op, &mut out);
    assert!((out[0][0] - 8.0).abs() < 1e-5);
    assert!((out[0][1] - -4.0).abs() < 1e-5);
    assert!((out[0][2] - 5.0).abs() < 1e-5);
    assert_eq!(out[1], [10.0, -5.0, 2.0]);

    let metas = [
        RawChainAssemblyMeta {
            assembly1_homomer_copies: 2,
            assembly1_total_chains: 2,
            flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
            reserved: [0; 3],
        },
        RawChainAssemblyMeta {
            assembly1_homomer_copies: 2,
            assembly1_total_chains: 2,
            flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
            reserved: [0; 3],
        },
        RawChainAssemblyMeta {
            assembly1_homomer_copies: 0,
            assembly1_total_chains: 2,
            flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META,
            reserved: [0; 3],
        },
    ];
    let c2e = [0u32, 0, P3D_NO_ASSEMBLY_ENTRY];
    let offsets = [0u32, 1];
    let ops = [op];
    let blocks = build_test_assembly_sub_arena_bytes(&metas, &c2e, &offsets, &ops);
    let sub_bytes: &[u8] = bytemuck::cast_slice(&blocks);

    let view = AssemblySubArenaView::from_sub_slice(sub_bytes, 3).expect("valid PV3DASM2");
    assert!(view.is_present());
    assert_eq!(view.entry_count(), 1);
    assert_eq!(view.chain_meta(0), Some(metas[0]));
    assert_eq!(view.chain_meta(2), Some(metas[2]));
    assert_eq!(view.chain_meta(3), None);
    assert_eq!(view.entry_id_for_chain(0), Some(0));
    assert_eq!(view.entry_id_for_chain(1), Some(0));
    assert_eq!(view.entry_id_for_chain(2), None);
    assert_eq!(view.ops_for_entry(0), &[op]);
    assert_eq!(view.ops_for_chain(0), &[op]);
    assert_eq!(view.ops_for_chain(1), &[op]);
    assert!(view.ops_for_chain(2).is_empty());

    let fast_view =
        AssemblySubArenaView::from_validated_sub_slice(sub_bytes, 3).expect("validated view");
    assert_eq!(fast_view.ops_for_chain(1), &[op]);
    assert_eq!(fast_view.entry_id_for_chain(0), Some(0));
}

#[test]
fn test_assembly_sub_arena_fail_closed_rejections() {
    let op = sample_rot_z_op();
    let metas = [
        RawChainAssemblyMeta {
            assembly1_homomer_copies: 2,
            assembly1_total_chains: 2,
            flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
            reserved: [0; 3],
        },
        RawChainAssemblyMeta {
            assembly1_homomer_copies: 0,
            assembly1_total_chains: 2,
            flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META,
            reserved: [0; 3],
        },
    ];
    let c2e = [0u32, P3D_NO_ASSEMBLY_ENTRY];
    let offsets = [0u32, 1];
    let blocks = build_test_assembly_sub_arena_bytes(&metas, &c2e, &offsets, &[op]);
    let sub_bytes: &[u8] = bytemuck::cast_slice(&blocks);

    // Wrong chain count & truncated buffer rejected
    assert!(AssemblySubArenaView::from_sub_slice(sub_bytes, 3).is_none());
    assert!(AssemblySubArenaView::from_sub_slice(&sub_bytes[..sub_bytes.len() - 64], 2).is_none());

    // Bad / stale PV3DASM1 magic rejected
    let mut bad_magic = blocks.clone();
    bytemuck::cast_slice_mut::<_, u8>(&mut bad_magic)[..8].copy_from_slice(b"PV3DASM1");
    assert!(AssemblySubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_magic), 2).is_none());

    // Non-zero inter-array padding in all 3 gaps rejected
    let layout = expected_assembly_sub_arena_layout(2, 1, 1).expect("layout");
    for pad_pos in [
        layout.meta_end,
        layout.chain_to_entry_end,
        layout.offsets_end,
    ] {
        let mut bad_pad = blocks.clone();
        bytemuck::cast_slice_mut::<_, u8>(&mut bad_pad)[pad_pos] = 1;
        assert!(AssemblySubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_pad), 2).is_none());
    }

    // Out-of-range chain_to_entry rejected
    let bad_c2e =
        build_test_assembly_sub_arena_bytes(&metas, &[1, P3D_NO_ASSEMBLY_ENTRY], &offsets, &[op]);
    assert!(AssemblySubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_c2e), 2).is_none());

    // Empty 0-op entry rejected
    let bad_empty = build_test_assembly_sub_arena_bytes(&metas, &[0, 1], &[0, 0, 1], &[op]);
    assert!(AssemblySubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_empty), 2).is_none());

    // num_entries > num_chains rejected
    let bad_many_entries =
        build_test_assembly_sub_arena_bytes(&metas, &[0, 1], &[0, 1, 2, 3], &[op, op, op]);
    assert!(
        AssemblySubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_many_entries), 2).is_none()
    );

    // Reflection, NaN, out-of-bounds source_chain_id rejected
    let mut refl_op = op;
    refl_op.rot_3x3 = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    assert!(
        AssemblySubArenaView::from_sub_slice(
            bytemuck::cast_slice(&build_test_assembly_sub_arena_bytes(
                &metas,
                &c2e,
                &offsets,
                &[refl_op],
            )),
            2,
        )
        .is_none()
    );

    let mut nan_op = op;
    nan_op.trans[0] = f32::NAN;
    assert!(
        AssemblySubArenaView::from_sub_slice(
            bytemuck::cast_slice(&build_test_assembly_sub_arena_bytes(
                &metas,
                &c2e,
                &offsets,
                &[nan_op],
            )),
            2,
        )
        .is_none()
    );

    let mut oob_op = op;
    oob_op.source_chain_id = 2;
    assert!(
        AssemblySubArenaView::from_sub_slice(
            bytemuck::cast_slice(&build_test_assembly_sub_arena_bytes(
                &metas,
                &c2e,
                &offsets,
                &[oob_op],
            )),
            2,
        )
        .is_none()
    );

    // > MAX_ASSEMBLY1_OPS_PER_ENTRY (128) ops in one entry rejected
    let many_ops = vec![op; MAX_ASSEMBLY1_OPS_PER_ENTRY + 1];
    let many_offsets = [0u32, u32::try_from(many_ops.len()).expect("fits")];
    let bad_cap = build_test_assembly_sub_arena_bytes(&metas, &c2e, &many_offsets, &many_ops);
    assert!(AssemblySubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_cap), 2).is_none());
}

#[test]
fn test_soa_view_rejects_stale_pv3dasm1_even_at_column_stats_tail_size() {
    // Regression test for Axis 2: a stats-less stale `PV3DASM1` payload whose total byte length
    // matches `size_of::<RawP3dColumnStats>()` (`6,208 B` or legacy `5,184 B`) must fail closed
    // instead of falling through to the magic-less `RawP3dColumnStats` tail check.
    let num_chains = 2usize;
    let base_len = expected_soa_structure3d_byte_len(num_chains);
    for stale_tail_len in [5_184usize, core::mem::size_of::<RawP3dColumnStats>()] {
        let total_len = base_len + stale_tail_len;
        let mut blocks: Vec<RawSoaStructure3dHeader> =
            vec![bytemuck::Zeroable::zeroed(); total_len / 64];
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut blocks);
        let col_bytes = aligned_p3d_u8_col_byte_len(num_chains);
        let mut u8_offs = [0u32; 6];
        let mut cursor = core::mem::size_of::<RawSoaStructure3dHeader>();
        for off in &mut u8_offs {
            *off = u32::try_from(cursor).expect("fits");
            cursor += col_bytes;
        }
        let res_off = u32::try_from(cursor).expect("fits");
        cursor += aligned_p3d_u16_col_byte_len(num_chains);
        let conf_off = u32::try_from(cursor).expect("fits");
        cursor += aligned_p3d_u16_col_byte_len(num_chains);
        let lic_off = u32::try_from(cursor).expect("fits");
        cursor += col_bytes;
        assert_eq!(cursor, base_len);

        let hdr = RawSoaStructure3dHeader {
            magic: PV3D_SOA_MAGIC,
            num_chains: u64::try_from(num_chains).expect("fits"),
            u8_col_offsets: u8_offs,
            resolution_offset: res_off,
            conf_count_offset: conf_off,
            license_col_offset: lic_off,
            cofactor_arena_offset: 0,
            cofactor_index_byte_len: 0,
            gap_arena_offset: 0,
        };
        bytes[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
        bytes[base_len..base_len + 8].copy_from_slice(b"PV3DASM1");
        assert!(
            SoaStructure3dView::from_bytes(bytes, num_chains).is_none(),
            "stale PV3DASM1 payload of {stale_tail_len} B must fail closed"
        );
    }
}

#[test]
fn test_biolip2_463_artifact_table_invariants() {
    assert_eq!(BIOLIP2_ARTIFACT_CODES.len(), 463);
    assert!(
        BIOLIP2_ARTIFACT_CODES.windows(2).all(|w| w[0] < w[1]),
        "BIOLIP2_ARTIFACT_CODES must be strictly sorted ascending with zero duplicates"
    );
    assert!(
        WATER_AND_UNKNOWN_CCD_CODES.windows(2).all(|w| w[0] < w[1]),
        "WATER_AND_UNKNOWN_CCD_CODES must be strictly sorted ascending"
    );
    assert!(
        ENDOGENOUS_SUBSTRATE_CCD_CODES
            .windows(2)
            .all(|w| w[0] < w[1]),
        "ENDOGENOUS_SUBSTRATE_CCD_CODES must be strictly sorted ascending with zero duplicates"
    );
    for code in BIOLIP2_ARTIFACT_CODES {
        if BIOLIP2_BIOLOGICAL_RESCUE_CODES.binary_search(&code).is_ok() {
            assert!(!code.is_crystallographic_solvent_or_buffer());
            assert_eq!(
                code.classify_cofactor(),
                Some(CofactorClass::FoldingEssentialLigand)
            );
            continue;
        }
        assert!(code.is_crystallographic_solvent_or_buffer());
        assert_eq!(code.classify_cofactor(), None);
        assert!(!code.is_non_porphyrin_metal_or_cluster());
        assert!(!code.is_porphyrin_heme());
    }
    for code in ENDOGENOUS_SUBSTRATE_CCD_CODES {
        assert!(!code.is_crystallographic_solvent_or_buffer());
        assert_eq!(
            code.classify_cofactor(),
            Some(CofactorClass::ReversibleCatalyticSubstrate),
            "Every ENDOGENOUS_SUBSTRATE_CCD_CODES entry ({code}) must be disjoint from artifacts/prosthetic/folding"
        );
    }
    for bio in [
        "2ME", "AZI", "ZN", "MG", "GDP", "GCP", "ATP", "HEM", "SF4", "FAD", "NAD", "UPG", "VDO",
    ] {
        let code = CofactorCode::from_ascii_trimmed(bio).expect("valid code");
        assert!(!code.is_crystallographic_solvent_or_buffer());
        assert!(code.classify_cofactor().is_some());
    }
    for art in [
        "NAG", "CDL", "3PE", "NI", "W", "GOL", "SO4", "HOH", "WAT", "UNK", "CIT", "SUC",
    ] {
        let code = CofactorCode::from_ascii_trimmed(art).expect("valid code");
        assert!(code.is_crystallographic_solvent_or_buffer());
        assert_eq!(code.classify_cofactor(), None);
    }
}

#[test]
fn test_cofactor_class_four_way_totality_and_hints() {
    let cases = [
        ("ZN", CofactorClass::ProstheticMetalOrRedox),
        ("SF4", CofactorClass::ProstheticMetalOrRedox),
        ("HEM", CofactorClass::ProstheticMetalOrRedox),
        ("FAD", CofactorClass::ProstheticMetalOrRedox),
        ("MG", CofactorClass::FoldingEssentialLigand),
        ("GDP", CofactorClass::FoldingEssentialLigand),
        ("GTP", CofactorClass::FoldingEssentialLigand),
        ("GNP", CofactorClass::FoldingEssentialLigand),
        ("GSP", CofactorClass::FoldingEssentialLigand),
        ("GCP", CofactorClass::FoldingEssentialLigand),
        ("UDP", CofactorClass::ReversibleCatalyticSubstrate),
        ("UPG", CofactorClass::ReversibleCatalyticSubstrate),
        ("ATP", CofactorClass::ReversibleCatalyticSubstrate),
        ("NAD", CofactorClass::ReversibleCatalyticSubstrate),
        ("SAM", CofactorClass::ReversibleCatalyticSubstrate),
        ("COA", CofactorClass::ReversibleCatalyticSubstrate),
        ("G6P", CofactorClass::ReversibleCatalyticSubstrate),
        ("GDS", CofactorClass::ReversibleCatalyticSubstrate),
        ("VDO", CofactorClass::SmallMoleculeLigandOrInhibitor),
        ("STI", CofactorClass::SmallMoleculeLigandOrInhibitor),
        ("VEM", CofactorClass::SmallMoleculeLigandOrInhibitor),
        ("PG3", CofactorClass::SmallMoleculeLigandOrInhibitor),
    ];
    for (ccd, expected) in cases {
        let code = CofactorCode::from_ascii_trimmed(ccd).expect("valid code");
        assert_eq!(
            code.classify_cofactor(),
            Some(expected),
            "Unexpected CofactorClass for CCD {ccd}"
        );
    }
    assert_eq!(
        classify_cofactor_hint("4Fe-4S cluster"),
        CofactorClass::ProstheticMetalOrRedox
    );
    assert_eq!(
        classify_cofactor_hint("Mg2+"),
        CofactorClass::FoldingEssentialLigand
    );
    assert_eq!(
        classify_cofactor_hint("GCP"),
        CofactorClass::FoldingEssentialLigand
    );
    assert_eq!(
        classify_cofactor_hint("UDP-glucose"),
        CofactorClass::ReversibleCatalyticSubstrate
    );
    assert_eq!(
        classify_cofactor_hint("Ni2+"),
        CofactorClass::ProstheticMetalOrRedox
    );
    assert_eq!(
        classify_cofactor_hint("Ni2+ (Coenzyme F430)"),
        CofactorClass::ProstheticMetalOrRedox
    );
    // Raw crystallographic IMAC artifact CCD `NI` and unrelated substrings must NOT match Ni2+
    assert_eq!(
        classify_cofactor_hint("NI"),
        CofactorClass::SmallMoleculeLigandOrInhibitor
    );
    assert_eq!(
        classify_cofactor_hint("nicotinamide"),
        CofactorClass::SmallMoleculeLigandOrInhibitor
    );
    assert_eq!(
        classify_cofactor_hint("VDO"),
        CofactorClass::SmallMoleculeLigandOrInhibitor
    );
    assert_eq!(
        classify_cofactor_hint("synthetic kinase inhibitor"),
        CofactorClass::SmallMoleculeLigandOrInhibitor
    );
}

#[test]
fn wave1b_polymer_terminal_caps_and_pfam_family_helpers() {
    // Sortedness invariant for binary_search on POLYMER_TERMINAL_CAP_CCD_CODES
    assert!(
        POLYMER_TERMINAL_CAP_CCD_CODES
            .windows(2)
            .all(|w| w[0] < w[1])
    );

    for cap in ["NH2", "ACE", "NME", "FOR"] {
        let code = CofactorCode::from_ascii_trimmed(cap).expect("valid CCD");
        assert!(code.is_polymer_terminal_cap(), "{cap} must be terminal cap");
        assert!(
            code.is_non_biological_hetatm(),
            "{cap} must be excluded by is_non_biological_hetatm()"
        );
        assert_eq!(
            CofactorCode::from_hetatm_comp_id(cap),
            None,
            "{cap} must be rejected at HETATM ingest"
        );
        assert_eq!(
            code.classify_cofactor(),
            None,
            "{cap} must be excluded at runtime classification"
        );
    }

    // Oracle 8 BioLiP2 invariance: NH2 and NME are NOT in BioLiP2 ligand_list and MUST stay false
    // on `is_crystallographic_solvent_or_buffer()` while `ACE`/`FOR` remain true.
    assert!(
        !CofactorCode::from_ascii_trimmed("NH2")
            .expect("NH2")
            .is_crystallographic_solvent_or_buffer()
    );
    assert!(
        !CofactorCode::from_ascii_trimmed("NME")
            .expect("NME")
            .is_crystallographic_solvent_or_buffer()
    );
    assert!(
        CofactorCode::from_ascii_trimmed("ACE")
            .expect("ACE")
            .is_crystallographic_solvent_or_buffer()
    );
    assert!(
        CofactorCode::from_ascii_trimmed("FOR")
            .expect("FOR")
            .is_crystallographic_solvent_or_buffer()
    );

    // Biological ligands unaffected
    for bio in ["HEM", "ZN", "ATP", "FAD"] {
        let code = CofactorCode::from_ascii_trimmed(bio).expect("valid bio CCD");
        assert!(!code.is_polymer_terminal_cap());
        assert!(!code.is_non_biological_hetatm());
        assert_eq!(CofactorCode::from_hetatm_comp_id(bio), Some(code));
        assert!(code.classify_cofactor().is_some());
    }

    // CL0193 OMP beta-barrel clan and Cytochrome c families/clan
    assert!(is_pfam_outer_membrane_beta_barrel("PF01389"));
    assert!(is_pfam_outer_membrane_beta_barrel("CL0193"));
    assert!(!is_pfam_outer_membrane_beta_barrel("PF00062"));

    assert!(is_pfam_cytochrome_c_family("PF00034"));
    assert!(is_pfam_cytochrome_c_family("CL0022"));
    assert!(is_pfam_cytochrome_c_family("PF00034.23"));
    assert!(!is_pfam_cytochrome_c_family("PF01030"));

    assert!(is_pfam_physiological_ni_family("PF00449"));
    assert!(is_pfam_physiological_ni_family("PF00449.26"));
    assert!(is_pfam_physiological_ni_family("Urease_alpha"));
    assert!(is_pfam_physiological_ni_family("HoxH"));
    assert!(!is_pfam_physiological_ni_family("PF00903"));
    assert!(!is_pfam_physiological_ni_family("PF01979"));
    assert!(!is_pfam_physiological_ni_family("PF01402"));
}

#[repr(C, align(64))]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Aligned64Block([u8; 64]);

fn build_test_pv3dref1_arena(
    mut hdr: crate::types::RawRefSeqSegmentSubArenaHeader,
    cids: &[u32],
    offs: &[u32],
    segments: &[crate::types::RawRefSeqSegment],
    acc_idx: &[crate::types::RawRefAccessionEntry],
) -> Vec<Aligned64Block> {
    let mut raw = Vec::new();
    raw.extend_from_slice(&[0u8; 64]);
    raw.extend_from_slice(bytemuck::cast_slice(cids));
    while !raw.len().is_multiple_of(64) {
        raw.push(0);
    }
    raw.extend_from_slice(bytemuck::cast_slice(offs));
    while !raw.len().is_multiple_of(64) {
        raw.push(0);
    }
    raw.extend_from_slice(bytemuck::cast_slice(segments));
    while !raw.len().is_multiple_of(64) {
        raw.push(0);
    }
    raw.extend_from_slice(bytemuck::cast_slice(acc_idx));
    while !raw.len().is_multiple_of(64) {
        raw.push(0);
    }
    hdr.padded_byte_len = raw.len() as u64;
    raw[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
    let n_blocks = raw.len() / 64;
    let mut aligned = vec![Aligned64Block([0u8; 64]); n_blocks];
    bytemuck::cast_slice_mut::<Aligned64Block, u8>(&mut aligned).copy_from_slice(&raw);
    aligned
}

fn sample_pv3dref1_fixture() -> (
    crate::types::RawRefSeqSegmentSubArenaHeader,
    [u32; 1],
    [u32; 2],
    [crate::types::RawRefSeqSegment; 3],
    [crate::types::RawRefAccessionEntry; 2],
) {
    use crate::types::{
        PV3D_REF_SEG_MAGIC, REF_SEG_FLAG_PRIMARY_ACC, RawRefAccessionEntry, RawRefSeqSegment,
        RawRefSeqSegmentSubArenaHeader,
    };
    let p07550 = RawRefSeqSegment::encode_ref_accession("P07550").expect("P07550");
    let p00720 = RawRefSeqSegment::encode_ref_accession("P00720").expect("P00720");
    let segs = [
        RawRefSeqSegment {
            ref_accession: p07550,
            chain_atom_start: 0,
            chain_atom_end: 20,
            ref_start_1based: 29,
            ref_end_1based: 48,
            flags: REF_SEG_FLAG_PRIMARY_ACC,
            reserved: [0; 7],
        },
        RawRefSeqSegment {
            ref_accession: p00720,
            chain_atom_start: 20,
            chain_atom_end: 35,
            ref_start_1based: 2,
            ref_end_1based: 16,
            flags: 0,
            reserved: [0; 7],
        },
        RawRefSeqSegment {
            ref_accession: p07550,
            chain_atom_start: 35,
            chain_atom_end: 50,
            ref_start_1based: 263,
            ref_end_1based: 277,
            flags: REF_SEG_FLAG_PRIMARY_ACC,
            reserved: [0; 7],
        },
    ];
    let acc_index = [
        RawRefAccessionEntry {
            ref_accession: p00720,
            chain_id: 2,
            reserved: 0,
        },
        RawRefAccessionEntry {
            ref_accession: p07550,
            chain_id: 2,
            reserved: 0,
        },
    ];
    let hdr = RawRefSeqSegmentSubArenaHeader {
        magic: PV3D_REF_SEG_MAGIC,
        num_chains: 4,
        num_ref_chains: 1,
        total_segments: 3,
        num_acc_entries: 2,
        padded_byte_len: 0,
        flags: 0,
        reserved: [0; 7],
    };
    (hdr, [2u32], [0u32, 3u32], segs, acc_index)
}

#[test]
fn scope40_hard_retirement_and_pv3dref1_pod_layout_invariants() {
    use crate::types::{
        ProvenancePreset, RawRefAccessionEntry, RawRefSeqSegment, RawRefSeqSegmentSubArenaHeader,
        StructureSource,
    };
    assert_eq!(StructureSource::from_u8(4), None);
    assert_eq!(StructureSource::ALL.len(), 7);
    assert!(
        !StructureSource::ALL
            .iter()
            .any(|s| s.as_str().to_ascii_lowercase().contains("scope"))
    );
    assert_eq!(ProvenancePreset::parse_cli("scope40"), None);
    assert_eq!(ProvenancePreset::parse_cli("scop40"), None);

    assert_eq!(core::mem::size_of::<RawRefSeqSegmentSubArenaHeader>(), 64);
    assert_eq!(core::mem::align_of::<RawRefSeqSegmentSubArenaHeader>(), 64);
    assert_eq!(core::mem::size_of::<RawRefSeqSegment>(), 32);
    assert_eq!(core::mem::align_of::<RawRefSeqSegment>(), 32);
    assert_eq!(core::mem::size_of::<RawRefAccessionEntry>(), 24);
    assert_eq!(core::mem::align_of::<RawRefAccessionEntry>(), 8);
}

#[test]
fn pv3dref1_sub_arena_roundtrip_and_coordinate_translation() {
    use crate::types::{
        CanonicalPosError, REF_SEG_FLAG_PRIMARY_ACC, RawRefSeqSegment, RefSegmentTarget,
        RefSeqSubArenaView, canonical_envelope_1based_with_segments,
        canonical_pos_1based_for_atom_with_segments, effective_target_atom_len_for_segments,
        translate_canonical_pos_1based_with_segments,
    };

    let (valid_hdr, chain_ids, seg_offsets, segs, acc_index) = sample_pv3dref1_fixture();
    let valid_buf =
        build_test_pv3dref1_arena(valid_hdr, &chain_ids, &seg_offsets, &segs, &acc_index);
    let view = RefSeqSubArenaView::from_sub_slice(bytemuck::cast_slice(&valid_buf), 4)
        .expect("valid PV3DREF1 must parse");
    assert_eq!(view.chain_ref_segments(2).len(), 3);
    assert!(view.chain_ref_segments(0).is_empty());
    assert_eq!(
        view.chain_ids_for_ref_accession("P07550")
            .collect::<Vec<_>>(),
        vec![2]
    );
    assert_eq!(
        view.chain_ids_for_ref_accession("P00720")
            .collect::<Vec<_>>(),
        vec![2]
    );
    assert_eq!(
        effective_target_atom_len_for_segments(
            view.chain_ref_segments(2),
            50,
            RefSegmentTarget::ExactAccession("P07550")
        ),
        35
    );
    assert_eq!(
        effective_target_atom_len_for_segments(
            view.chain_ref_segments(2),
            50,
            RefSegmentTarget::ExactAccession("P00720")
        ),
        15
    );
    assert!(!view.contains_ref_accession("Q99999"));

    let p_target = RefSegmentTarget::ExactAccession("P07550");
    assert_eq!(
        canonical_envelope_1based_with_segments(0, 50, &[], &segs, p_target),
        Some((29, 277))
    );
    assert_eq!(
        translate_canonical_pos_1based_with_segments(0, 50, &[], &segs, p_target, 35),
        Ok(6)
    );
    assert_eq!(
        translate_canonical_pos_1based_with_segments(0, 50, &[], &segs, p_target, 265),
        Ok(37)
    );
    assert_eq!(
        translate_canonical_pos_1based_with_segments(0, 50, &[], &segs, p_target, 150),
        Err(CanonicalPosError::UnmodeledPolymerGap {
            requested_1based: 150,
            gap_start_1based: 49,
            gap_end_1based: 262,
        })
    );
    assert_eq!(
        canonical_pos_1based_for_atom_with_segments(0, 50, &[], &segs, p_target, 25),
        None
    );

    let p07550 = RawRefSeqSegment::encode_ref_accession("P07550").expect("P07550");
    let tandem = [
        RawRefSeqSegment {
            ref_accession: p07550,
            chain_atom_start: 0,
            chain_atom_end: 10,
            ref_start_1based: 10,
            ref_end_1based: 19,
            flags: REF_SEG_FLAG_PRIMARY_ACC,
            reserved: [0; 7],
        },
        RawRefSeqSegment {
            ref_accession: p07550,
            chain_atom_start: 10,
            chain_atom_end: 20,
            ref_start_1based: 15,
            ref_end_1based: 24,
            flags: REF_SEG_FLAG_PRIMARY_ACC,
            reserved: [0; 7],
        },
    ];
    assert_eq!(
        translate_canonical_pos_1based_with_segments(0, 20, &[], &tandem, p_target, 16),
        Err(CanonicalPosError::AmbiguousCanonicalPos {
            requested_1based: 16,
        })
    );
}

#[test]
fn pv3dref1_corruption_fail_closed_matrix() {
    use crate::types::{
        MAX_REF_SEGMENTS_PER_CHAIN, REF_SEG_FLAG_PRIMARY_ACC, RawRefSeqSegment,
        RawRefSeqSegmentSubArenaHeader, RefSeqSubArenaView,
    };

    let (valid_hdr, chain_ids, seg_offsets, segs, acc_index) = sample_pv3dref1_fixture();
    let p07550 = RawRefSeqSegment::encode_ref_accession("P07550").expect("P07550");

    let mut bad_magic = valid_hdr;
    bad_magic.magic = *b"PV3DREF2";
    let b = build_test_pv3dref1_arena(bad_magic, &chain_ids, &seg_offsets, &segs, &acc_index);
    assert!(RefSeqSubArenaView::from_sub_slice(bytemuck::cast_slice(&b), 4).is_none());

    let mut bad_res = valid_hdr;
    bad_res.reserved[0] = 1;
    let b = build_test_pv3dref1_arena(bad_res, &chain_ids, &seg_offsets, &segs, &acc_index);
    assert!(RefSeqSubArenaView::from_sub_slice(bytemuck::cast_slice(&b), 4).is_none());

    let swapped_acc = [acc_index[1], acc_index[0]];
    let b = build_test_pv3dref1_arena(valid_hdr, &chain_ids, &seg_offsets, &segs, &swapped_acc);
    assert!(RefSeqSubArenaView::from_sub_slice(bytemuck::cast_slice(&b), 4).is_none());

    let mut no_primary = segs;
    for s in &mut no_primary {
        s.flags = 0;
    }
    let b = build_test_pv3dref1_arena(valid_hdr, &chain_ids, &seg_offsets, &no_primary, &acc_index);
    assert!(RefSeqSubArenaView::from_sub_slice(bytemuck::cast_slice(&b), 4).is_none());

    let mut dup_primary = segs;
    dup_primary[1].flags = REF_SEG_FLAG_PRIMARY_ACC;
    let b = build_test_pv3dref1_arena(
        valid_hdr,
        &chain_ids,
        &seg_offsets,
        &dup_primary,
        &acc_index,
    );
    assert!(RefSeqSubArenaView::from_sub_slice(bytemuck::cast_slice(&b), 4).is_none());

    let too_many_n = MAX_REF_SEGMENTS_PER_CHAIN + 1;
    let too_many_segs: Vec<RawRefSeqSegment> = (0..too_many_n)
        .map(|i| {
            let s = u16::try_from(i * 2).expect("u16");
            RawRefSeqSegment {
                ref_accession: p07550,
                chain_atom_start: s,
                chain_atom_end: s + 2,
                ref_start_1based: s + 1,
                ref_end_1based: s + 2,
                flags: REF_SEG_FLAG_PRIMARY_ACC,
                reserved: [0; 7],
            }
        })
        .collect();
    let too_many_hdr = RawRefSeqSegmentSubArenaHeader {
        total_segments: u32::try_from(too_many_n).expect("u32"),
        num_acc_entries: 1,
        ..valid_hdr
    };
    let b = build_test_pv3dref1_arena(
        too_many_hdr,
        &[2],
        &[0, u32::try_from(too_many_n).expect("u32")],
        &too_many_segs,
        &[acc_index[1]],
    );
    assert!(RefSeqSubArenaView::from_sub_slice(bytemuck::cast_slice(&b), 4).is_none());
}
