//! Unit tests for `pvault_core::types::raw_p3d`.

use super::*;

struct TestCof2Fixture<'a> {
    codes: &'a [CofactorCode],
    descs: &'a [RawLigandChemistryDesc],
    bitmap_offsets: &'a [u32],
    contact_chain_ids: &'a [u32],
    chain_cofactor_offsets: &'a [u32],
    ligand_pos_offsets: &'a [u32],
    chain_cofactor_ids: &'a [u16],
    ligand_contact_positions: &'a [u16],
    direct_metal_pos_offsets: &'a [u32],
    direct_metal_contact_positions: &'a [u16],
    bitmap_arena: &'a [u8],
}

fn encode_test_pv3dcof2(fx: &TestCof2Fixture<'_>) -> Vec<Aligned64Block> {
    let mut hdr = RawCofactorSubArenaHeader {
        magic: PV3D_COFACTOR_MAGIC,
        num_cofactors: u32::try_from(fx.codes.len()).expect("fits"),
        num_contact_chains: u32::try_from(fx.contact_chain_ids.len()).expect("fits"),
        total_chain_cofactors: u32::try_from(fx.chain_cofactor_ids.len()).expect("fits"),
        total_contact_positions: u32::try_from(fx.ligand_contact_positions.len()).expect("fits"),
        bitmap_arena_byte_len: u32::try_from(fx.bitmap_arena.len()).expect("fits"),
        flags: 0,
        padded_byte_len: 0,
        total_direct_metal_positions: u32::try_from(fx.direct_metal_contact_positions.len())
            .expect("fits"),
        reserved_u32: 0,
        reserved: [0; 2],
    };
    let layout = expected_cofactor_sub_arena_layout(&hdr).expect("layout");
    hdr.padded_byte_len = layout.padded_byte_len as u64;
    let mut aligned: Vec<Aligned64Block> =
        vec![bytemuck::Zeroable::zeroed(); layout.padded_byte_len / 64];
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned);
    bytes[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
    bytes[layout.codes.0..layout.codes.1].copy_from_slice(bytemuck::cast_slice(fx.codes));
    bytes[layout.chemistry_descs.0..layout.chemistry_descs.1]
        .copy_from_slice(bytemuck::cast_slice(fx.descs));
    bytes[layout.bitmap_offsets.0..layout.bitmap_offsets.1]
        .copy_from_slice(bytemuck::cast_slice(fx.bitmap_offsets));
    bytes[layout.contact_chain_ids.0..layout.contact_chain_ids.1]
        .copy_from_slice(bytemuck::cast_slice(fx.contact_chain_ids));
    bytes[layout.chain_cofactor_offsets.0..layout.chain_cofactor_offsets.1]
        .copy_from_slice(bytemuck::cast_slice(fx.chain_cofactor_offsets));
    bytes[layout.ligand_pos_offsets.0..layout.ligand_pos_offsets.1]
        .copy_from_slice(bytemuck::cast_slice(fx.ligand_pos_offsets));
    bytes[layout.chain_cofactor_ids.0..layout.chain_cofactor_ids.1]
        .copy_from_slice(bytemuck::cast_slice(fx.chain_cofactor_ids));
    bytes[layout.ligand_contact_positions.0..layout.ligand_contact_positions.1]
        .copy_from_slice(bytemuck::cast_slice(fx.ligand_contact_positions));
    bytes[layout.direct_metal_pos_offsets.0..layout.direct_metal_pos_offsets.1]
        .copy_from_slice(bytemuck::cast_slice(fx.direct_metal_pos_offsets));
    bytes[layout.direct_metal_contact_positions.0..layout.direct_metal_contact_positions.1]
        .copy_from_slice(bytemuck::cast_slice(fx.direct_metal_contact_positions));
    bytes[layout.bitmap_arena.0..layout.bitmap_arena.1].copy_from_slice(fx.bitmap_arena);
    aligned
}

fn build_test_soa_buf_with_cofactor(
    num_chains: usize,
    cofactor_bytes: &[u8],
) -> (Vec<Aligned64Block>, usize, usize) {
    let hdr_len = core::mem::size_of::<RawSoaStructure3dHeader>();
    let cof_off = expected_soa_structure3d_byte_len(num_chains);
    let total_len = cof_off + cofactor_bytes.len();
    let mut buf_aligned: Vec<Aligned64Block> =
        vec![bytemuck::Zeroable::zeroed(); total_len.div_ceil(64)];
    let buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut buf_aligned)[..total_len];
    let (hdr, total_len_u64) = RawSoaStructure3dHeader::build_checked(
        num_chains as u64,
        cofactor_bytes.len() as u64,
        0,
        0,
        0,
        0,
    )
    .expect("valid v7 header");
    assert_eq!(usize::try_from(total_len_u64).expect("fits"), total_len);
    assert_eq!(
        usize::try_from(hdr.cofactor_arena_offset).expect("fits"),
        cof_off
    );
    buf[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));
    buf[cof_off..cof_off + cofactor_bytes.len()].copy_from_slice(cofactor_bytes);
    (buf_aligned, total_len, cof_off)
}

#[test]
fn test_soa_structure3d_and_cofactor_validated_view_parity() {
    let num_chains = 4usize;
    let codes = [
        CofactorCode::from_ascii_trimmed("HEM").expect("HEM"),
        CofactorCode::from_ascii_trimmed("ZN").expect("ZN"),
    ];
    let zn_desc = RawLigandChemistryDesc {
        donor_atom_count: 3,
        cys_donors: 0,
        his_asp_glu_donors: 3,
        min_dist_tenth_a: 21,
        flags: LIGAND_FLAG_COORD_VALENCE_VERIFIED,
        reserved: 0,
    };
    let hem_desc = RawLigandChemistryDesc {
        donor_atom_count: 4,
        cys_donors: 1,
        his_asp_glu_donors: 1,
        min_dist_tenth_a: 18,
        flags: LIGAND_FLAG_COVALENT_LINK,
        reserved: 0,
    };
    let cof_aligned = encode_test_pv3dcof2(&TestCof2Fixture {
        codes: &codes,
        descs: &[zn_desc, hem_desc],
        bitmap_offsets: &[0, 0, 0],
        contact_chain_ids: &[0, 2],
        chain_cofactor_offsets: &[0, 1, 2],
        ligand_pos_offsets: &[0, 1, 2],
        chain_cofactor_ids: &[1, 0],
        ligand_contact_positions: &[10, 42],
        direct_metal_pos_offsets: &[0, 1, 2],
        direct_metal_contact_positions: &[10, 42],
        bitmap_arena: &[],
    });
    let cofactor_bytes: &[u8] = bytemuck::cast_slice(&cof_aligned);

    let full_cof = CofactorSubArenaView::from_sub_slice(cofactor_bytes, num_chains)
        .expect("valid cofactor sub-arena");
    let fast_cof = CofactorSubArenaView::from_validated_sub_slice(cofactor_bytes, num_chains)
        .expect("valid fast cofactor sub-arena");
    assert_eq!(full_cof.cofactor_codes, fast_cof.cofactor_codes);
    assert_eq!(full_cof.contact_chain_ids, fast_cof.contact_chain_ids);
    assert_eq!(
        full_cof.chain_ligand_entries(0),
        vec![LigandContactEntry {
            code: codes[1],
            chemistry: zn_desc,
            contact_positions: &[10],
            direct_metal_contact_positions: &[10],
        }]
    );
    assert_eq!(
        fast_cof.chain_ligand_entries(2),
        vec![LigandContactEntry {
            code: codes[0],
            chemistry: hem_desc,
            contact_positions: &[42],
            direct_metal_contact_positions: &[42],
        }]
    );
    assert!(
        CofactorSubArenaView::from_validated_sub_slice(cofactor_bytes, 2).is_none(),
        "Out-of-range contact_chain_id >= expected_num_chains must be rejected"
    );

    let (mut buf_aligned, total_len, cof_off) =
        build_test_soa_buf_with_cofactor(num_chains, cofactor_bytes);
    let buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut buf_aligned)[..total_len];

    let v_full = SoaStructure3dView::from_bytes(buf, num_chains).expect("from_bytes");
    let v_fast =
        SoaStructure3dView::from_validated_bytes(buf, num_chains).expect("from_validated_bytes");
    assert_eq!(v_full.num_chains(), v_fast.num_chains());
    assert_eq!(
        v_full.cofactors.contact_chain_ids,
        v_fast.cofactors.contact_chain_ids
    );
    assert!(!SoaStructure3dView::detect_legacy_cofactor_v1_magic(buf));
    assert_eq!(
        v_full.summarize_licenses(),
        vec![(LicenseKind::Cc0PublicDomain, 4)],
        "Unannotated license column bytes (0) must fall back to source default (WwPdb -> CC0-1.0)"
    );

    // Patching magic to legacy PV3DCOF1 must fail closed and trigger explicit v1 detection.
    buf[cof_off..cof_off + 8].copy_from_slice(&PV3D_COFACTOR_LEGACY_V1_MAGIC);
    assert!(SoaStructure3dView::detect_legacy_cofactor_v1_magic(buf));
    assert!(SoaStructure3dView::from_bytes(buf, num_chains).is_none());
    assert!(SoaStructure3dView::from_validated_bytes(buf, num_chains).is_none());
}

#[test]
fn test_pv3dcof2_odd_count_64b_alignment_matrix() {
    let counts = [1usize, 2, 3, 5, 7];
    for &num_cof in &counts {
        let codes: Vec<CofactorCode> = (0..num_cof)
            .map(|i| CofactorCode::from_ascii_trimmed(&format!("L{i:02}")).expect("code"))
            .collect();
        let bitmap_offsets = vec![0u32; num_cof + 1];
        for &num_contact_chains in &counts {
            let contact_chain_ids: Vec<u32> = (0..num_contact_chains)
                .map(|c| u32::try_from(c * 2).expect("fits"))
                .collect();
            for &ligs_per_chain in &[1usize, 2, 3] {
                let eff_ligs = ligs_per_chain.min(num_cof);
                let total_ligs = num_contact_chains * eff_ligs;
                let mut chain_cofactor_offsets = Vec::with_capacity(num_contact_chains + 1);
                let mut chain_cofactor_ids = Vec::with_capacity(total_ligs);
                let mut descs = Vec::with_capacity(total_ligs);
                let mut ligand_pos_offsets = Vec::with_capacity(total_ligs + 1);
                let mut ligand_contact_positions = Vec::new();
                let mut direct_metal_pos_offsets = Vec::with_capacity(total_ligs + 1);
                let mut direct_metal_contact_positions = Vec::new();
                chain_cofactor_offsets.push(0);
                ligand_pos_offsets.push(0);
                direct_metal_pos_offsets.push(0);

                for c in 0..num_contact_chains {
                    for l in 0..eff_ligs {
                        chain_cofactor_ids.push(u16::try_from(l).expect("fits"));
                        descs.push(RawLigandChemistryDesc {
                            donor_atom_count: u8::try_from((c + l) % 5).expect("fits"),
                            cys_donors: 1,
                            his_asp_glu_donors: 1,
                            min_dist_tenth_a: 23,
                            flags: LIGAND_FLAG_HAS_BACKBONE_DONOR,
                            reserved: 0,
                        });
                        let n_pos = (c + l) % 4; // covers 0, 1, 2, 3 positions
                        for p in 0..n_pos {
                            let pos_val = u16::try_from(p * 3 + l).expect("fits");
                            ligand_contact_positions.push(pos_val);
                            if p % 2 == 0 {
                                direct_metal_contact_positions.push(pos_val);
                            }
                        }
                        ligand_pos_offsets
                            .push(u32::try_from(ligand_contact_positions.len()).expect("fits"));
                        direct_metal_pos_offsets.push(
                            u32::try_from(direct_metal_contact_positions.len()).expect("fits"),
                        );
                    }
                    chain_cofactor_offsets
                        .push(u32::try_from(chain_cofactor_ids.len()).expect("fits"));
                }

                let aligned = encode_test_pv3dcof2(&TestCof2Fixture {
                    codes: &codes,
                    descs: &descs,
                    bitmap_offsets: &bitmap_offsets,
                    contact_chain_ids: &contact_chain_ids,
                    chain_cofactor_offsets: &chain_cofactor_offsets,
                    ligand_pos_offsets: &ligand_pos_offsets,
                    chain_cofactor_ids: &chain_cofactor_ids,
                    ligand_contact_positions: &ligand_contact_positions,
                    direct_metal_pos_offsets: &direct_metal_pos_offsets,
                    direct_metal_contact_positions: &direct_metal_contact_positions,
                    bitmap_arena: &[0xAAu8; 5],
                });
                // Fix bitmap_offsets tail to match 5-byte dummy arena
                let mut aligned_mut = aligned;
                let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned_mut);
                let hdr: RawCofactorSubArenaHeader = *bytemuck::from_bytes(&bytes[..64]);
                let layout = expected_cofactor_sub_arena_layout(&hdr).expect("layout");
                let bm_offs: &mut [u32] = bytemuck::cast_slice_mut(
                    &mut bytes[layout.bitmap_offsets.0..layout.bitmap_offsets.1],
                );
                *bm_offs.last_mut().expect("last") = 5;

                let expected_chains = num_contact_chains * 2 + 1;
                let full = CofactorSubArenaView::from_sub_slice(bytes, expected_chains)
                    .expect("full odd-count PV3DCOF2 must validate");
                let fast = CofactorSubArenaView::from_validated_sub_slice(bytes, expected_chains)
                    .expect("fast odd-count PV3DCOF2 must validate");
                assert_eq!(full.cofactor_codes.len(), num_cof);
                assert_eq!(fast.contact_chain_ids.len(), num_contact_chains);
                for (ci, &cid) in contact_chain_ids.iter().enumerate() {
                    let entries = full.chain_ligand_entries(cid as usize);
                    assert_eq!(entries.len(), eff_ligs);
                    assert_eq!(entries, fast.chain_ligand_entries(cid as usize));
                    assert_eq!(entries[0].code, codes[0]);
                    assert_eq!(
                        entries[0].chemistry.donor_atom_count,
                        u8::try_from(ci % 5).expect("fits")
                    );
                }
            }
        }
    }
}

#[test]
fn test_pv3dcof2_corruption_and_legacy_v1_rejection() {
    let codes = [
        CofactorCode::from_ascii_trimmed("ATP").expect("ATP"),
        CofactorCode::from_ascii_trimmed("ZN").expect("ZN"),
    ];
    let base = encode_test_pv3dcof2(&TestCof2Fixture {
        codes: &codes,
        descs: &[
            RawLigandChemistryDesc::UNKNOWN,
            RawLigandChemistryDesc::UNKNOWN,
        ],
        bitmap_offsets: &[0, 0, 0],
        contact_chain_ids: &[0],
        chain_cofactor_offsets: &[0, 2],
        ligand_pos_offsets: &[0, 2, 4],
        chain_cofactor_ids: &[0, 1],
        ligand_contact_positions: &[3, 7, 1, 7],
        direct_metal_pos_offsets: &[0, 0, 2],
        direct_metal_contact_positions: &[1, 7],
        bitmap_arena: &[],
    });
    let base_bytes: &[u8] = bytemuck::cast_slice(&base);
    let view = CofactorSubArenaView::from_sub_slice(base_bytes, 4).expect("valid base");
    assert_eq!(view.chain_cofactor_contact_positions(0), &[3, 7, 1, 7]);
    assert_eq!(
        view.chain_cofactor_contact_positions_union(0),
        vec![1, 3, 7],
        "chain union must sort and deduplicate shared residues across ligands"
    );

    // 1. Legacy PV3DCOF1 magic rejected
    let mut bad_magic = base.clone();
    bytemuck::cast_slice_mut::<_, u8>(&mut bad_magic)[..8]
        .copy_from_slice(&PV3D_COFACTOR_LEGACY_V1_MAGIC);
    assert!(CofactorSubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_magic), 4).is_none());

    // 2. Non-zero inter-array padding rejected
    let mut bad_pad = base.clone();
    let hdr: RawCofactorSubArenaHeader =
        *bytemuck::from_bytes(&bytemuck::cast_slice::<_, u8>(&bad_pad)[..64]);
    let layout = expected_cofactor_sub_arena_layout(&hdr).expect("layout");
    bytemuck::cast_slice_mut::<_, u8>(&mut bad_pad)[layout.codes.1] = 1;
    assert!(CofactorSubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_pad), 4).is_none());

    // 3. Unknown flags bit in RawLigandChemistryDesc rejected
    let mut bad_flags = base.clone();
    let descs_mut: &mut [RawLigandChemistryDesc] = bytemuck::cast_slice_mut(
        &mut bytemuck::cast_slice_mut::<_, u8>(&mut bad_flags)
            [layout.chemistry_descs.0..layout.chemistry_descs.1],
    );
    descs_mut[0].flags = 1 << 12;
    assert!(CofactorSubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_flags), 4).is_none());

    // 4. Non-zero reserved in RawLigandChemistryDesc rejected
    let mut bad_res = base.clone();
    let descs_mut: &mut [RawLigandChemistryDesc] = bytemuck::cast_slice_mut(
        &mut bytemuck::cast_slice_mut::<_, u8>(&mut bad_res)
            [layout.chemistry_descs.0..layout.chemistry_descs.1],
    );
    descs_mut[1].reserved = 1;
    assert!(CofactorSubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_res), 4).is_none());

    // 5. Duplicate per-chain chain_cofactor_ids rejected
    let mut dup_lig = base.clone();
    let ids_mut: &mut [u16] = bytemuck::cast_slice_mut(
        &mut bytemuck::cast_slice_mut::<_, u8>(&mut dup_lig)
            [layout.chain_cofactor_ids.0..layout.chain_cofactor_ids.1],
    );
    ids_mut[1] = 0;
    assert!(CofactorSubArenaView::from_sub_slice(bytemuck::cast_slice(&dup_lig), 4).is_none());

    // 6. Unsorted per-ligand contact positions rejected
    let mut bad_pos = base.clone();
    let pos_mut: &mut [u16] = bytemuck::cast_slice_mut(
        &mut bytemuck::cast_slice_mut::<_, u8>(&mut bad_pos)
            [layout.ligand_contact_positions.0..layout.ligand_contact_positions.1],
    );
    pos_mut[0] = 9;
    assert!(CofactorSubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_pos), 4).is_none());

    // 7. Direct-metal position not in contact_positions (subset invariant violation) rejected
    let mut bad_dm = base.clone();
    let dm_mut: &mut [u16] = bytemuck::cast_slice_mut(
        &mut bytemuck::cast_slice_mut::<_, u8>(&mut bad_dm)
            [layout.direct_metal_contact_positions.0..layout.direct_metal_contact_positions.1],
    );
    dm_mut[0] = 2; // ZN contacts are [1, 7], so 2 violates direct ⊆ contacts
    assert!(CofactorSubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_dm), 4).is_none());

    // 8. Non-zero padding after direct_metal_pos_offsets rejected
    let mut bad_dm_pad = base;
    bytemuck::cast_slice_mut::<_, u8>(&mut bad_dm_pad)[layout.direct_metal_pos_offsets.1] = 1;
    assert!(CofactorSubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_dm_pad), 4).is_none());
}

fn build_modality_test_soa_fixture() -> (Vec<Aligned64Block>, usize, usize) {
    use crate::column_stats::{ColumnCdf256, P3dColumnStats, p3d_joint_quality_histogram_bins};

    let num_chains = 5usize;
    let hdr_len = core::mem::size_of::<RawSoaStructure3dHeader>();
    let base_soa_len = expected_soa_structure3d_byte_len(num_chains);
    let stats_bytes_len = core::mem::size_of::<RawP3dColumnStats>();
    let full_len = base_soa_len + stats_bytes_len;

    let mut aligned_words: Vec<Aligned64Block> =
        vec![bytemuck::Zeroable::zeroed(); full_len.div_ceil(64)];
    let raw_buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned_words)[..full_len];
    let (hdr, _) = RawSoaStructure3dHeader::build_checked(num_chains as u64, 0, 0, 0, 0, 0)
        .expect("valid v7 header");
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
    let off0 = usize::try_from(
        hdr.u8_col_offset(Structure3dColumnId::MeanPlddt)
            .expect("off0"),
    )
    .expect("fits");
    let off1 = usize::try_from(
        hdr.u8_col_offset(Structure3dColumnId::MinPlddt)
            .expect("off1"),
    )
    .expect("fits");
    let off2 = usize::try_from(
        hdr.u8_col_offset(Structure3dColumnId::SourceKind)
            .expect("off2"),
    )
    .expect("fits");
    raw_buf[off0..off0 + num_chains].copy_from_slice(&col0);
    raw_buf[off1..off1 + num_chains].copy_from_slice(&col1);
    raw_buf[off2..off2 + num_chains].copy_from_slice(&col2);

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

    let mut gap_hdr = RawPolymerGapSubArenaHeader {
        magic: PV3D_GAP_MAGIC,
        num_gapped_chains: 1,
        total_gap_runs: 1,
        flags: 0,
        reserved_u32: 0,
        padded_byte_len: 0,
        reserved: [0; 4],
    };
    let layout = expected_polymer_gap_sub_arena_layout(&gap_hdr).expect("layout");
    gap_hdr.padded_byte_len = layout.padded_byte_len as u64;
    let mut aligned_words: Vec<Aligned64Block> =
        vec![bytemuck::Zeroable::zeroed(); layout.padded_byte_len / 64];
    let raw_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned_words);
    raw_bytes[..64].copy_from_slice(bytemuck::bytes_of(&gap_hdr));
    raw_bytes[layout.chain_ids.0..layout.chain_ids.1]
        .copy_from_slice(bytemuck::cast_slice(&[2u32]));
    raw_bytes[layout.run_offsets.0..layout.run_offsets.1]
        .copy_from_slice(bytemuck::cast_slice(&[0u32, 1]));
    raw_bytes[layout.gap_runs.0..layout.gap_runs.1].copy_from_slice(bytemuck::cast_slice(&gaps));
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
) -> Vec<Aligned64Block> {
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
    let mut blocks: Vec<Aligned64Block> =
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
    // matches `size_of::<RawP3dColumnStats>()` (`6,208 B`) must fail closed
    // instead of falling through to the magic-less `RawP3dColumnStats` tail check.
    let num_chains = 2usize;
    let base_len = expected_soa_structure3d_byte_len(num_chains);
    let stale_tail_len = core::mem::size_of::<RawP3dColumnStats>();
    let total_len = base_len + stale_tail_len;
    let mut blocks: Vec<Aligned64Block> = vec![bytemuck::Zeroable::zeroed(); total_len / 64];
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut blocks);
    let (hdr, _) = RawSoaStructure3dHeader::build_checked(num_chains as u64, 0, 0, 0, 0, 0)
        .expect("valid v7 header");
    bytes[..core::mem::size_of::<RawSoaStructure3dHeader>()]
        .copy_from_slice(bytemuck::bytes_of(&hdr));
    bytes[base_len..base_len + 8].copy_from_slice(b"PV3DASM1");
    assert!(
        SoaStructure3dView::from_bytes(bytes, num_chains).is_none(),
        "stale PV3DASM1 payload of {stale_tail_len} B must fail closed"
    );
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
    // Crystallographic buffer/cryoprotectant sugars (`FRU`, `TRE`) stay orthogonal to the 463-code
    // BioLiP2 artifact table while being excluded from `ENDOGENOUS_SUBSTRATE_CCD_CODES` so they
    // classify as non-cofactor small molecules rather than physiological organic holo substrates.
    for buffer_sugar in ["FRU", "TRE"] {
        let code = CofactorCode::from_ascii_trimmed(buffer_sugar).expect("valid code");
        assert!(ENDOGENOUS_SUBSTRATE_CCD_CODES.binary_search(&code).is_err());
        assert!(!code.is_crystallographic_solvent_or_buffer());
        assert_eq!(
            code.classify_cofactor(),
            Some(CofactorClass::SmallMoleculeLigandOrInhibitor)
        );
    }
}

#[test]
fn test_ccd_tables_pairwise_orthogonality_and_terminal_cap_role() {
    // INV-W1B-CCD-ORTHOGONALITY-4: Exhaustive pairwise set-orthogonality and subset invariants
    // across all static CCD classification tables.
    assert!(
        COVALENT_GLYCAN_CCD_CODES.windows(2).all(|w| w[0] < w[1]),
        "COVALENT_GLYCAN_CCD_CODES must be strictly sorted ascending"
    );
    assert!(
        POTENTIAL_GLYCAN_SUGAR_CCD_CODES
            .windows(2)
            .all(|w| w[0] < w[1]),
        "POTENTIAL_GLYCAN_SUGAR_CCD_CODES must be strictly sorted ascending"
    );
    assert_eq!(BIOLIP2_ARTIFACT_CODES.len(), 463);

    // 1. COVALENT_GLYCAN_CCD_CODES is strictly disjoint from every other table.
    for code in COVALENT_GLYCAN_CCD_CODES {
        assert!(BIOLIP2_ARTIFACT_CODES.binary_search(&code).is_err());
        assert!(WATER_AND_UNKNOWN_CCD_CODES.binary_search(&code).is_err());
        assert!(POLYMER_TERMINAL_CAP_CCD_CODES.binary_search(&code).is_err());
        assert!(STANDARD_AND_D_AA_CCD_CODES.binary_search(&code).is_err());
        assert!(ENDOGENOUS_SUBSTRATE_CCD_CODES.binary_search(&code).is_err());
        assert!(
            POTENTIAL_GLYCAN_SUGAR_CCD_CODES
                .binary_search(&code)
                .is_err()
        );
        assert!(code.is_obligate_covalent_glycan());
        assert!(!code.is_potential_glycan_sugar());
        assert!(code.is_covalent_glycan_monosaccharide());
    }

    // 2. POTENTIAL_GLYCAN_SUGAR_CCD_CODES is a strict subset of ENDOGENOUS_SUBSTRATE_CCD_CODES
    //    and strictly disjoint from BIOLIP2_ARTIFACT_CODES & COVALENT_GLYCAN_CCD_CODES.
    for code in POTENTIAL_GLYCAN_SUGAR_CCD_CODES {
        assert!(
            ENDOGENOUS_SUBSTRATE_CCD_CODES.binary_search(&code).is_ok(),
            "{code} must belong to ENDOGENOUS_SUBSTRATE_CCD_CODES"
        );
        assert!(BIOLIP2_ARTIFACT_CODES.binary_search(&code).is_err());
        assert!(COVALENT_GLYCAN_CCD_CODES.binary_search(&code).is_err());
        assert!(POLYMER_TERMINAL_CAP_CCD_CODES.binary_search(&code).is_err());
        assert!(STANDARD_AND_D_AA_CCD_CODES.binary_search(&code).is_err());
        assert!(WATER_AND_UNKNOWN_CCD_CODES.binary_search(&code).is_err());
        assert!(!code.is_obligate_covalent_glycan());
        assert!(code.is_potential_glycan_sugar());
        assert!(code.is_covalent_glycan_monosaccharide());
    }

    // 3. BioLiP2-listed obligate N-/O-glycan core anchors (NAG, NDG, NGA) remain excluded by
    //    BIOLIP2_ARTIFACT_CODES AND satisfy is_obligate_covalent_glycan() + is_covalent_glycan_monosaccharide().
    for core_glycan in ["NAG", "NDG", "NGA"] {
        let code = CofactorCode::from_ascii_trimmed(core_glycan).expect("valid code");
        assert!(BIOLIP2_ARTIFACT_CODES.binary_search(&code).is_ok());
        assert!(code.is_crystallographic_solvent_or_buffer());
        assert!(code.is_obligate_covalent_glycan());
        assert!(!code.is_potential_glycan_sugar());
        assert!(code.is_covalent_glycan_monosaccharide());
        assert_eq!(code.classify_cofactor(), None);
    }

    // 4. ENDOGENOUS_SUBSTRATE_CCD_CODES & STANDARD_AND_D_AA_CCD_CODES disjointness.
    for code in ENDOGENOUS_SUBSTRATE_CCD_CODES {
        assert!(BIOLIP2_ARTIFACT_CODES.binary_search(&code).is_err());
        assert!(WATER_AND_UNKNOWN_CCD_CODES.binary_search(&code).is_err());
        assert!(POLYMER_TERMINAL_CAP_CCD_CODES.binary_search(&code).is_err());
        assert!(STANDARD_AND_D_AA_CCD_CODES.binary_search(&code).is_err());
        assert!(COVALENT_GLYCAN_CCD_CODES.binary_search(&code).is_err());
    }
    for code in STANDARD_AND_D_AA_CCD_CODES {
        assert!(BIOLIP2_ARTIFACT_CODES.binary_search(&code).is_err());
        assert!(WATER_AND_UNKNOWN_CCD_CODES.binary_search(&code).is_err());
        assert!(POLYMER_TERMINAL_CAP_CCD_CODES.binary_search(&code).is_err());
        assert!(ENDOGENOUS_SUBSTRATE_CCD_CODES.binary_search(&code).is_err());
        assert!(COVALENT_GLYCAN_CCD_CODES.binary_search(&code).is_err());
    }

    // 5. POLYMER_TERMINAL_CAP_CCD_CODES exact intersection with BIOLIP2_ARTIFACT_CODES is {ACE, FOR},
    //    disjoint from all other tables, and ALL 4 map unambiguously to CcdChemicalRole::PolymerTerminalCap.
    let mut cap_biolip_overlap: Vec<String> = Vec::new();
    for code in POLYMER_TERMINAL_CAP_CCD_CODES {
        assert!(WATER_AND_UNKNOWN_CCD_CODES.binary_search(&code).is_err());
        assert!(STANDARD_AND_D_AA_CCD_CODES.binary_search(&code).is_err());
        assert!(ENDOGENOUS_SUBSTRATE_CCD_CODES.binary_search(&code).is_err());
        assert!(COVALENT_GLYCAN_CCD_CODES.binary_search(&code).is_err());
        assert_eq!(
            code.chemical_role(),
            CcdChemicalRole::PolymerTerminalCap,
            "Terminal cap {code} must map unambiguously to CcdChemicalRole::PolymerTerminalCap"
        );
        if BIOLIP2_ARTIFACT_CODES.binary_search(&code).is_ok() {
            cap_biolip_overlap.push(code.as_str().to_owned());
        }
    }
    assert_eq!(cap_biolip_overlap, vec!["ACE", "FOR"]);
}

#[test]
fn test_ccd_chemical_role_excludes_standard_d_aa_orthogonally() {
    // Sortedness and disjointness of the static .rodata table (polymer PTMs are excluded at mmCIF
    // ingest time by RM-174 polymer-entity filtering, so no manual COVALENT_PTM_CCD_CODES blocklist).
    assert!(
        STANDARD_AND_D_AA_CCD_CODES.windows(2).all(|w| w[0] < w[1]),
        "STANDARD_AND_D_AA_CCD_CODES must be strictly sorted ASCII"
    );
    for code in STANDARD_AND_D_AA_CCD_CODES {
        assert!(
            !code.is_crystallographic_solvent_or_buffer(),
            "STANDARD_AND_D_AA_CCD_CODES ({code}) must stay orthogonal to BioLiP2 463 artifact table"
        );
        assert_eq!(
            code.chemical_role(),
            CcdChemicalRole::StandardOrDPolymerMonomer
        );
        assert!(code.is_non_biological_hetatm());
        assert_eq!(code.classify_cofactor(), None);
        assert_eq!(CofactorCode::from_hetatm_comp_id(code.as_str()), None);
    }
    // Specific stress-test regressions (racemic 5JBY D-amino acids, free THR/PRO)
    for excluded in [
        "DAL", "DAR", "DAS", "DHI", "DLY", "DSN", "DTH", "DTY", "THR", "PRO",
    ] {
        let code = CofactorCode::from_ascii_trimmed(excluded).expect("valid");
        assert!(
            code.is_non_biological_hetatm(),
            "{excluded} must be excluded"
        );
        assert_eq!(
            code.classify_cofactor(),
            None,
            "{excluded} must classify None"
        );
        assert_eq!(CofactorCode::from_hetatm_comp_id(excluded), None);
    }
    // Biological ligands including AZI, 2ME, VDO, HEM, ZN, MG remain preserved
    for bio in ["AZI", "2ME", "VDO", "HEM", "ZN", "MG", "ATP", "FAD", "NAD"] {
        let code = CofactorCode::from_ascii_trimmed(bio).expect("valid");
        assert!(
            !code.is_non_biological_hetatm(),
            "{bio} must remain biological"
        );
        assert!(
            code.classify_cofactor().is_some(),
            "{bio} must classify Some"
        );
        assert_eq!(CofactorCode::from_hetatm_comp_id(bio), Some(code));
    }
}

#[test]
fn test_ligand_site_rank_key_total_order_metal_gt_bio_organic_gt_exogenous() {
    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
    let hem = CofactorCode::from_ascii_trimmed("HEM").expect("HEM");
    let b22 = CofactorCode::from_ascii_trimmed("B22").expect("B22");
    let fes = CofactorCode::from_ascii_trimmed("FES").expect("FES");
    let pin = CofactorCode::from_ascii_trimmed("PIN").expect("PIN");

    let sparse_metal = RawLigandChemistryDesc {
        donor_atom_count: 3,
        cys_donors: 0,
        his_asp_glu_donors: 3,
        min_dist_tenth_a: 21,
        flags: LIGAND_FLAG_COORD_VALENCE_VERIFIED,
        reserved: 0,
    };
    let dense_organic = RawLigandChemistryDesc {
        donor_atom_count: 14,
        cys_donors: 0,
        his_asp_glu_donors: 4,
        min_dist_tenth_a: 28,
        flags: 0,
        reserved: 0,
    };

    let zn_key = LigandSiteRankKey::for_entry(zn, sparse_metal, 3, 0);
    let hem_key = LigandSiteRankKey::for_entry(hem, dense_organic, 20, 0);
    let b22_key = LigandSiteRankKey::for_entry(b22, dense_organic, 30, 0);
    assert!(
        zn_key > hem_key && hem_key > b22_key && zn_key > b22_key,
        "Strict chemical precedence must hold regardless of contact count: ZN > HEM > B22 (got zn={zn_key:?}, hem={hem_key:?}, b22={b22_key:?})"
    );

    let fes_key = LigandSiteRankKey::for_entry(fes, sparse_metal, 4, 0);
    let pin_key = LigandSiteRankKey::for_entry(pin, dense_organic, 18, 0);
    assert!(
        fes_key > pin_key,
        "Fe-S metallocluster must strictly outrank exogenous ligand: FES > PIN"
    );

    // Intra-code multi-instance election still preserves higher-valence & lower-instance-key tie-break.
    let unverified_zn = LigandSiteRankKey::for_entry(zn, RawLigandChemistryDesc::UNKNOWN, 10, 0);
    let verified_zn_late = LigandSiteRankKey::for_entry(zn, sparse_metal, 3, 9);
    let verified_zn_early = LigandSiteRankKey::for_entry(zn, sparse_metal, 3, 1);
    assert!(verified_zn_early > verified_zn_late && verified_zn_late > unverified_zn);

    // Intra-chain exogenous pocket still beats inter-chain bridge crystal contact.
    let bridge_b22 = RawLigandChemistryDesc {
        flags: LIGAND_FLAG_INTERCHAIN_BRIDGE,
        ..dense_organic
    };
    let b22_bridge_key = LigandSiteRankKey::for_entry(b22, bridge_b22, 40, 0);
    assert!(b22_key > b22_bridge_key);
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
        ("DGP", CofactorClass::ReversibleCatalyticSubstrate),
        ("DTP", CofactorClass::ReversibleCatalyticSubstrate),
        ("DCP", CofactorClass::ReversibleCatalyticSubstrate),
        ("GMP", CofactorClass::ReversibleCatalyticSubstrate),
        ("XMP", CofactorClass::ReversibleCatalyticSubstrate),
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

#[test]
fn wave9b_a3_is_pfam_redox_cxxc_fold_families() {
    // Wave 9b A3: 19 verified Pfam-A redox-fold allowlist vs non-redox exclusions.
    for acc in [
        "CL0172",
        "PF00085",
        "PF00085.24",
        "PF00085 (Thioredoxin)",
        "Thioredoxin",
        "PF00462",
        "PF01323",
        "PF00578",
        "PF10417",
        "PF08534",
        "PF02600",
        "PF04777",
        "PF00070",
        "PF07992",
        "PF02852",
        "PF05768",
        "PF13098",
        "PF13192",
        "PF13462",
        "PF13848",
        "PF13899",
        "PF13905",
        "PF14595",
    ] {
        assert!(
            is_pfam_redox_cxxc_fold(acc),
            "{acc} must match is_pfam_redox_cxxc_fold"
        );
    }
    for non_redox in [
        "PF18811",
        "PF00930",
        "PF00326",
        "PF02056",
        "PF03598",
        "PF01269",
        "PF01505",
        "PF02622",
        "PF04099",
        "PF14591",
        "PF00069",
        "PF18811 (DPP_IV_N)",
        "",
    ] {
        assert!(
            !is_pfam_redox_cxxc_fold(non_redox),
            "{non_redox} must NOT match is_pfam_redox_cxxc_fold"
        );
    }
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

#[test]
fn canonical_cofactor_group_ssot_recognizes_molybdopterin_6mo_pgd_without_breaking_biolip2() {
    assert_eq!(core::mem::size_of::<CanonicalCofactorGroup>(), 1);
    assert_eq!(core::mem::size_of::<Option<CanonicalCofactorGroup>>(), 1);
    for ccd in ["PGD", "6MO", "MGD", "MCD", "MCN", "MSS", "MD1", "MO"] {
        let code = CofactorCode::from_ascii_trimmed(ccd).expect("valid ccd");
        assert_eq!(
            code.canonical_group(),
            Some(CanonicalCofactorGroup::Molybdopterin),
            "{ccd} must map to CanonicalCofactorGroup::Molybdopterin"
        );
        assert_eq!(
            code.classify_cofactor(),
            Some(CofactorClass::ProstheticMetalOrRedox),
            "{ccd} must classify as prosthetic redox cofactor"
        );
    }
    // Critical INV-COF2-CHEM-SHELL-5 / TorA Ser192 guardrail: 6MO must NOT enter
    // is_non_porphyrin_metal_or_cluster() / is_structural_transition_metal().
    let six_mo = CofactorCode::from_ascii_trimmed("6MO").expect("6MO");
    assert!(!six_mo.is_structural_transition_metal());
    assert!(!six_mo.is_non_porphyrin_metal_or_cluster());
    assert!(!six_mo.is_coordinating_metal_or_cluster());
    // BioLiP2 crystallization artifact invariance: MOS, MTE, MYR, PAM, PLM remain artifacts.
    for art in ["MOS", "MTE", "MYR", "PAM", "PLM"] {
        let code = CofactorCode::from_ascii_trimmed(art).expect("valid art");
        assert!(
            code.is_crystallographic_solvent_or_buffer(),
            "{art} must remain a BioLiP2 artifact"
        );
    }
}

#[test]
fn raw_assembly_op_is_exact_identity_bounds() {
    let mut id_op = RawAssemblyOp {
        rot_3x3: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        trans: [0.0, -0.0, 0.0],
        source_chain_id: 0,
        mate_chain_label: RawAssemblyOp::encode_mate_chain_label("A"),
        flags: ASM_OP_BIOMT_ASSEMBLY1,
        assembly_id: 1,
        reserved: [0; 6],
    };
    assert!(id_op.is_exact_identity());

    // Composed SE(3) roundoff within 1e-6 remains identity
    id_op.rot_3x3[0] = 1.0 - 5e-7;
    id_op.trans[2] = 5e-7;
    assert!(id_op.is_exact_identity());

    // Non-trivial rotation or translation > 1e-6 rejected
    let mut moved = id_op;
    moved.trans[0] = 1e-5;
    assert!(!moved.is_exact_identity());
    assert!(!sample_rot_z_op().is_exact_identity());

    // Non-finite fails closed
    let mut nan_op = id_op;
    nan_op.rot_3x3[4] = f32::NAN;
    assert!(!nan_op.is_exact_identity());
    let mut inf_op = id_op;
    inf_op.trans[1] = f32::INFINITY;
    assert!(!inf_op.is_exact_identity());
}

#[test]
fn structure_release_date_exhaustive_calendar_bijection_and_boundaries() {
    assert_eq!(core::mem::size_of::<StructureReleaseDate>(), 2);
    assert_eq!(core::mem::size_of::<Option<StructureReleaseDate>>(), 2);

    assert_eq!(StructureReleaseDate::from_days_since_epoch(0), None);
    assert_eq!(StructureReleaseDate::parse_iso_ymd("1970-01-01"), None);
    assert_eq!(StructureReleaseDate::parse_iso_ymd("1969-12-31"), None);
    assert_eq!(StructureReleaseDate::parse_iso_ymd("2149-06-07"), None);
    assert_eq!(StructureReleaseDate::parse_iso_ymd("1900-02-29"), None);
    assert_eq!(StructureReleaseDate::parse_iso_ymd("2023-02-29"), None);
    assert_eq!(StructureReleaseDate::parse_iso_ymd("2100-02-29"), None);
    assert_eq!(StructureReleaseDate::parse_iso_ymd("2024-04-31"), None);
    assert_eq!(StructureReleaseDate::parse_iso_ymd("2024-00-10"), None);
    assert_eq!(StructureReleaseDate::parse_iso_ymd("2024-13-01"), None);
    assert_eq!(StructureReleaseDate::parse_iso_ymd("2024-02-30"), None);
    assert_eq!(
        StructureReleaseDate::parse_iso_ymd("2024-02-29T00:00:00Z"),
        None
    );
    assert_eq!(StructureReleaseDate::parse_iso_ymd("?"), None);
    assert_eq!(StructureReleaseDate::parse_iso_ymd("."), None);

    let min_d = StructureReleaseDate::parse_iso_ymd("1970-01-02").expect("min");
    assert_eq!(min_d, StructureReleaseDate::MIN);
    assert_eq!(min_d.days_since_epoch(), 1);
    assert_eq!(&min_d.format_iso_bytes(), b"1970-01-02");

    let max_d = StructureReleaseDate::parse_iso_ymd("2149-06-06").expect("max");
    assert_eq!(max_d, StructureReleaseDate::MAX);
    assert_eq!(max_d.days_since_epoch(), u16::MAX);
    assert_eq!(&max_d.format_iso_bytes(), b"2149-06-06");

    for known in [
        "1976-05-19",
        "1996-03-08",
        "2000-02-29",
        "2024-02-29",
        "2026-12-05",
    ] {
        let parsed = StructureReleaseDate::parse_iso_ymd(known).expect(known);
        assert_eq!(parsed.to_string(), known);
    }

    // Exhaustive full-range bijection and strict lexicographic monotonicity across all 65,535 days
    let mut prev_iso = [0u8; 10];
    for raw in 1..=u16::MAX {
        let d = StructureReleaseDate::from_days_since_epoch(raw).expect("non-zero");
        let (y, m, day) = d.to_ymd();
        let roundtrip = StructureReleaseDate::from_ymd(i32::from(y), m, day).expect("valid ymd");
        assert_eq!(roundtrip, d);
        let iso = d.format_iso_bytes();
        let iso_str = core::str::from_utf8(&iso).expect("ascii");
        assert_eq!(StructureReleaseDate::parse_iso_ymd(iso_str), Some(d));
        if raw > 1 {
            assert!(
                iso > prev_iso,
                "ISO date formatting must be strictly monotonic at day {raw}"
            );
        }
        prev_iso = iso;
    }
}

#[test]
fn structure_release_date_pdb_dd_mmm_yy_pivot_and_validation() {
    assert_eq!(
        StructureReleaseDate::parse_pdb_dd_mmm_yy("01-JAN-71").map(|d| d.to_string()),
        Some("1971-01-01".to_owned())
    );
    assert_eq!(
        StructureReleaseDate::parse_pdb_dd_mmm_yy("08-MAR-96").map(|d| d.to_string()),
        Some("1996-03-08".to_owned())
    );
    assert_eq!(
        StructureReleaseDate::parse_pdb_dd_mmm_yy("31-DEC-99").map(|d| d.to_string()),
        Some("1999-12-31".to_owned())
    );
    assert_eq!(
        StructureReleaseDate::parse_pdb_dd_mmm_yy("29-FEB-00").map(|d| d.to_string()),
        Some("2000-02-29".to_owned())
    );
    assert_eq!(
        StructureReleaseDate::parse_pdb_dd_mmm_yy("24-feb-09").map(|d| d.to_string()),
        Some("2009-02-24".to_owned())
    );
    assert_eq!(
        StructureReleaseDate::parse_pdb_dd_mmm_yy("31-DEC-70").map(|d| d.to_string()),
        Some("2070-12-31".to_owned())
    );
    assert_eq!(StructureReleaseDate::parse_pdb_dd_mmm_yy("29-FEB-01"), None);
    assert_eq!(StructureReleaseDate::parse_pdb_dd_mmm_yy("31-APR-96"), None);
    assert_eq!(StructureReleaseDate::parse_pdb_dd_mmm_yy("08-XXX-96"), None);
    assert_eq!(
        StructureReleaseDate::parse_pdb_dd_mmm_yy("1996-03-08"),
        None
    );
}

#[test]
fn soa_v7_release_date_column_zero_copy_and_fail_closed_validation() {
    // 1. Empty vault (num_chains == 0)
    let (empty_hdr, empty_len) =
        RawSoaStructure3dHeader::build_checked(0, 0, 0, 0, 0, 0).expect("empty v7 header");
    assert_eq!(empty_len, 128);
    let empty_view =
        SoaStructure3dView::from_bytes(bytemuck::bytes_of(&empty_hdr), 0).expect("empty v7");
    assert!(empty_view.release_date_days().is_empty());
    assert_eq!(empty_view.release_date(0), None);
    assert_eq!(
        empty_view.summarize_release_dates(),
        ReleaseDateSummary::default()
    );

    // 2. Populated chains + release_date_days roundtrip + summary
    let (mut aligned_words, num_chains, base_soa_len) = build_modality_test_soa_fixture();
    let d_old = StructureReleaseDate::parse_iso_ymd("1996-03-08").expect("old");
    let d_new = StructureReleaseDate::parse_iso_ymd("2024-02-29").expect("new");
    let hdr_copy: RawSoaStructure3dHeader = *bytemuck::from_bytes(
        &bytemuck::cast_slice::<_, u8>(&aligned_words)
            [..core::mem::size_of::<RawSoaStructure3dHeader>()],
    );
    let rel_off = usize::try_from(hdr_copy.release_date_offset).expect("fits");
    let raw_mut: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned_words)[..base_soa_len];
    raw_mut[rel_off..rel_off + 2].copy_from_slice(&d_new.days_since_epoch().to_le_bytes());
    raw_mut[rel_off + 4..rel_off + 6].copy_from_slice(&d_old.days_since_epoch().to_le_bytes());
    let view = SoaStructure3dView::from_bytes(raw_mut, num_chains).expect("valid PV3DSOA4");
    assert_eq!(view.release_date(0), Some(d_new));
    assert_eq!(view.release_date(1), None);
    assert_eq!(view.release_date(2), Some(d_old));
    assert_eq!(view.release_date(num_chains), None);
    let summary = view.summarize_release_dates();
    assert_eq!(summary.populated_chains, 2);
    assert_eq!(summary.total_chains, num_chains as u64);
    assert_eq!(summary.min_date, Some(d_old));
    assert_eq!(summary.max_date, Some(d_new));

    // 3. Fail-closed on retired PV3DSOA2 and PV3DSOA3 magic
    let mut legacy_v2 = aligned_words.clone();
    bytemuck::cast_slice_mut::<_, u8>(&mut legacy_v2)[..8]
        .copy_from_slice(&PV3D_SOA_LEGACY_V2_MAGIC);
    let legacy_v2_bytes: &[u8] = &bytemuck::cast_slice(&legacy_v2)[..base_soa_len];
    assert!(SoaStructure3dView::detect_legacy_soa_v2_magic(
        legacy_v2_bytes
    ));
    assert!(SoaStructure3dView::from_bytes(legacy_v2_bytes, num_chains).is_none());

    let mut legacy_v3 = aligned_words.clone();
    bytemuck::cast_slice_mut::<_, u8>(&mut legacy_v3)[..8]
        .copy_from_slice(&PV3D_SOA_LEGACY_V3_MAGIC);
    let legacy_v3_bytes: &[u8] = &bytemuck::cast_slice(&legacy_v3)[..base_soa_len];
    assert!(SoaStructure3dView::detect_legacy_soa_v3_magic(
        legacy_v3_bytes
    ));
    assert!(SoaStructure3dView::from_bytes(legacy_v3_bytes, num_chains).is_none());

    // 4. Fail-closed on misaligned / bad release_date_offset or license_col_offset == 0
    let mut bad_rel = aligned_words.clone();
    let mut bad_rel_hdr = hdr_copy;
    bad_rel_hdr.release_date_offset += 2;
    bytemuck::cast_slice_mut::<_, u8>(&mut bad_rel)
        [..core::mem::size_of::<RawSoaStructure3dHeader>()]
        .copy_from_slice(bytemuck::bytes_of(&bad_rel_hdr));
    assert!(
        SoaStructure3dView::from_bytes(&bytemuck::cast_slice(&bad_rel)[..base_soa_len], num_chains)
            .is_none()
    );
    let mut zero_lic = aligned_words;
    let mut zero_lic_hdr = hdr_copy;
    zero_lic_hdr.license_col_offset = 0;
    bytemuck::cast_slice_mut::<_, u8>(&mut zero_lic)
        [..core::mem::size_of::<RawSoaStructure3dHeader>()]
        .copy_from_slice(bytemuck::bytes_of(&zero_lic_hdr));
    assert!(
        SoaStructure3dView::from_bytes(
            &bytemuck::cast_slice(&zero_lic)[..base_soa_len],
            num_chains
        )
        .is_none()
    );
}

#[test]
fn rm148_soa_v7_u64_offset_arithmetic_exceeds_u32_max_without_allocating() {
    // 500,000,000 chains -> base SoA spans > 6.5 GiB (far beyond u32::MAX = 4,294,967,295 B).
    let n_chains: u64 = 500_000_000;
    let base = expected_soa_base_offsets_u64(n_chains).expect("u64 base offsets must not overflow");
    assert_eq!(base.u8_cols_offset, 128);
    assert!(
        base.base_soa_end > u64::from(u32::MAX),
        "base_soa_end ({}) must exceed u32::MAX",
        base.base_soa_end
    );
    assert!(base.license_col_offset > u64::from(u32::MAX));
    assert_eq!(base.base_soa_end % 64, 0);

    let sub_len = 64 * 1024_u64;
    let (hdr, total_end) = RawSoaStructure3dHeader::build_checked(
        n_chains, sub_len, sub_len, sub_len, sub_len, sub_len,
    )
    .expect("v7 header must represent > 4 GiB offsets");
    let cof_off = base.base_soa_end;
    let gap_off = cof_off + sub_len;
    let asm_off = gap_off + sub_len;
    let ref_off = asm_off + sub_len;
    let ssb_off = ref_off + sub_len;
    assert_eq!(hdr.cofactor_arena_offset, cof_off);
    assert_eq!(hdr.gap_arena_offset, gap_off);
    assert_eq!(hdr.assembly_arena_offset, asm_off);
    assert_eq!(hdr.ref_arena_offset, ref_off);
    assert_eq!(hdr.disulfide_arena_offset, ssb_off);
    assert_eq!(total_end, ssb_off + sub_len);
    assert_eq!(
        hdr.u8_col_offset(Structure3dColumnId::LicenseKind),
        Some(base.license_col_offset)
    );
    assert!(expected_soa_structure3d_byte_len_u64(u64::MAX).is_none());
}

#[test]
fn rm190_pv3dssb1_disulfide_sub_arena_roundtrip_and_fail_closed_matrix() {
    let cids = [1u32, 3u32];
    let intra_offs = [0u32, 2u32, 2u32];
    let inter_offs = [0u32, 1u32, 3u32];
    let intra_pairs = [
        RawDisulfidePair::try_new(5, 22).expect("pair"),
        RawDisulfidePair::try_new(10, 40).expect("pair"),
    ];
    let inter_positions = [31u16, 4u16, 19u16];
    let mut hdr = RawDisulfideSubArenaHeader {
        magic: PV3D_DISULFIDE_MAGIC,
        num_disulfide_chains: 2,
        total_intra_pairs: 2,
        total_inter_positions: 3,
        flags: 0,
        padded_byte_len: 0,
        reserved: [0; 4],
    };
    let layout = expected_disulfide_sub_arena_layout(&hdr).expect("layout");
    hdr.padded_byte_len = layout.padded_byte_len as u64;
    let mut blocks: Vec<Aligned64Block> =
        vec![bytemuck::Zeroable::zeroed(); layout.padded_byte_len / 64];
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut blocks);
    bytes[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
    bytes[layout.chain_ids.0..layout.chain_ids.1].copy_from_slice(bytemuck::cast_slice(&cids));
    bytes[layout.intra_pair_offsets.0..layout.intra_pair_offsets.1]
        .copy_from_slice(bytemuck::cast_slice(&intra_offs));
    bytes[layout.inter_pos_offsets.0..layout.inter_pos_offsets.1]
        .copy_from_slice(bytemuck::cast_slice(&inter_offs));
    bytes[layout.intra_pairs.0..layout.intra_pairs.1]
        .copy_from_slice(bytemuck::cast_slice(&intra_pairs));
    bytes[layout.inter_positions.0..layout.inter_positions.1]
        .copy_from_slice(bytemuck::cast_slice(&inter_positions));

    let sub_bytes: &[u8] = bytemuck::cast_slice(&blocks);
    let full = DisulfideSubArenaView::from_sub_slice(sub_bytes, 5).expect("valid PV3DSSB1");
    let fast =
        DisulfideSubArenaView::from_validated_sub_slice(sub_bytes, 5).expect("fast PV3DSSB1");
    assert!(full.is_present());
    assert_eq!(full.num_disulfide_chains(), 2);
    assert_eq!(full.total_intra_pairs(), 2);
    assert_eq!(full.total_inter_positions(), 3);
    assert_eq!(full.chain_disulfides(0), (&[][..], &[][..]));
    assert_eq!(full.chain_disulfides(1), (&intra_pairs[..], &[31u16][..]));
    assert_eq!(full.chain_disulfides(3), (&[][..], &[4u16, 19u16][..]));
    assert_eq!(fast.chain_disulfides(1), full.chain_disulfides(1));
    assert_eq!(fast.chain_disulfides(3), full.chain_disulfides(3));

    // Embed PV3DSSB1 inside a full PV3DSOA4 Section 4 buffer
    let num_chains = 5usize;
    let base_len = expected_soa_structure3d_byte_len(num_chains);
    let total_len = base_len + sub_bytes.len();
    let mut soa_blocks: Vec<Aligned64Block> =
        vec![bytemuck::Zeroable::zeroed(); total_len.div_ceil(64)];
    let soa_bytes: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut soa_blocks)[..total_len];
    let (soa_hdr, soa_total_u64) = RawSoaStructure3dHeader::build_checked(
        num_chains as u64,
        0,
        0,
        0,
        0,
        sub_bytes.len() as u64,
    )
    .expect("soa hdr");
    assert_eq!(usize::try_from(soa_total_u64).expect("fits"), total_len);
    assert_eq!(
        usize::try_from(soa_hdr.disulfide_arena_offset).expect("fits"),
        base_len
    );
    soa_bytes[..128].copy_from_slice(bytemuck::bytes_of(&soa_hdr));
    soa_bytes[base_len..].copy_from_slice(sub_bytes);
    let soa_view = SoaStructure3dView::from_bytes(soa_bytes, num_chains).expect("soa with ssb1");
    assert!(soa_view.has_disulfide_sub_arena());
    assert_eq!(soa_view.chain_intra_disulfide_pairs(1), &intra_pairs);
    assert_eq!(soa_view.chain_interchain_disulfide_positions(3), &[4, 19]);

    // Fail-closed corruption checks:
    // 1. Out-of-bounds chain id
    assert!(DisulfideSubArenaView::from_sub_slice(sub_bytes, 3).is_none());
    // 2. Non-zero inter-array padding
    let mut bad_pad = blocks.clone();
    bytemuck::cast_slice_mut::<_, u8>(&mut bad_pad)[layout.chain_ids.1] = 1;
    assert!(DisulfideSubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_pad), 5).is_none());
    // 3. Invalid pair (res_i >= res_j)
    let mut bad_pair = blocks.clone();
    let pairs_mut: &mut [RawDisulfidePair] = bytemuck::cast_slice_mut(
        &mut bytemuck::cast_slice_mut::<_, u8>(&mut bad_pair)
            [layout.intra_pairs.0..layout.intra_pairs.1],
    );
    pairs_mut[0] = RawDisulfidePair {
        res_i: 22,
        res_j: 22,
    };
    assert!(DisulfideSubArenaView::from_sub_slice(bytemuck::cast_slice(&bad_pair), 5).is_none());
    // 4. Empty chain (0 intra and 0 inter) rejected
    let mut empty_chain = blocks;
    let inter_offs_mut: &mut [u32] = bytemuck::cast_slice_mut(
        &mut bytemuck::cast_slice_mut::<_, u8>(&mut empty_chain)
            [layout.inter_pos_offsets.0..layout.inter_pos_offsets.1],
    );
    inter_offs_mut[1] = 3; // chain 3 now has 0 intra and 0 inter!
    assert!(DisulfideSubArenaView::from_sub_slice(bytemuck::cast_slice(&empty_chain), 5).is_none());
}

#[test]
fn p3d_chain_id_serde_roundtrip_display_and_u32_max_rejection() {
    let cid = P3dChainId::new(42).expect("valid P3dChainId");
    assert_eq!(cid.to_string(), "42");
    let json = serde_json::to_string(&cid).expect("serialize P3dChainId");
    assert_eq!(json, "42");
    let decoded: P3dChainId = serde_json::from_str(&json).expect("deserialize P3dChainId");
    assert_eq!(decoded, cid);

    // Niche sentinel u32::MAX must fail closed during deserialization.
    let err = serde_json::from_str::<P3dChainId>(&u32::MAX.to_string());
    assert!(err.is_err(), "u32::MAX must be rejected for P3dChainId");
    assert_eq!(core::mem::size_of::<Option<P3dChainId>>(), 4);
}

#[test]
fn wave12_cofactor_code_ssot_redox_mn_alkaline_earth_and_polyatomic_prosthetic_disjointness() {
    // 1. Standalone redox Mn2+/Mn3+ classifies as ProstheticMetalOrRedox (SOD2 P04179), while
    //    alkaline-earth Mg2+/Ca2+ stay FoldingEssentialLigand.
    for mn in ["MN", "MN3"] {
        let code = CofactorCode::from_ascii_trimmed(mn).expect("valid mn");
        assert!(code.is_redox_manganese_metal());
        assert!(!code.is_alkaline_earth_cation());
        assert_eq!(
            code.classify_cofactor(),
            Some(CofactorClass::ProstheticMetalOrRedox)
        );
        assert!(code.is_monoatomic_biological_metal());
        assert!(!code.is_polyatomic_prosthetic_cofactor());
    }
    for ae in ["MG", "CA"] {
        let code = CofactorCode::from_ascii_trimmed(ae).expect("valid ae");
        assert!(code.is_alkaline_earth_cation());
        assert!(!code.is_redox_manganese_metal());
        assert_eq!(
            code.classify_cofactor(),
            Some(CofactorClass::FoldingEssentialLigand)
        );
        assert!(code.is_monoatomic_biological_metal());
        assert!(!code.is_polyatomic_prosthetic_cofactor());
    }
    // Divalent nucleotide-bridge cations: MG and MN only (not ZN/CA/MN3).
    assert!(
        CofactorCode::from_ascii_trimmed("MG")
            .expect("MG")
            .is_divalent_nucleotide_bridge_cation()
    );
    assert!(
        CofactorCode::from_ascii_trimmed("MN")
            .expect("MN")
            .is_divalent_nucleotide_bridge_cation()
    );
    assert!(
        !CofactorCode::from_ascii_trimmed("ZN")
            .expect("ZN")
            .is_divalent_nucleotide_bridge_cation()
    );
    assert!(
        !CofactorCode::from_ascii_trimmed("CA")
            .expect("CA")
            .is_divalent_nucleotide_bridge_cation()
    );
    // 2. Polyatomic organic prosthetic cofactors (heme/flavin/PLP/etc.) are strictly disjoint from
    //    monoatomic biological metals and classify as ProstheticMetalOrRedox.
    for poly in ["HEM", "HEC", "FAD", "FMN", "PLP", "PQQ", "SF4"] {
        let code = CofactorCode::from_ascii_trimmed(poly).expect("valid poly");
        assert!(code.is_polyatomic_prosthetic_cofactor(), "{poly}");
        assert!(!code.is_monoatomic_biological_metal(), "{poly}");
        assert_eq!(
            code.classify_cofactor(),
            Some(CofactorClass::ProstheticMetalOrRedox)
        );
    }
    // 3. Pure Mn2+ Pfam hints (SOD2 PF00081 / PF02777) classify as ProstheticMetalOrRedox while
    //    Mg2+ stays FoldingEssentialLigand.
    assert_eq!(
        classify_cofactor_hint("Mn2+"),
        CofactorClass::ProstheticMetalOrRedox
    );
    assert_eq!(
        classify_cofactor_hint("Mg2+"),
        CofactorClass::FoldingEssentialLigand
    );
}

#[test]
fn ha15_cofactor_code_ssot_total_consistency_and_word_boundary_hints() {
    use super::CcdChemicalRole;

    // 1. Polynuclear Fe-S & exotic redox clusters (OEC/OEX/CUA/CUO/ICS/NFU/NFE/FEC/HC0/HC1/NI3)
    //    must classify consistently across chemical_role, classify_cofactor, canonical_group,
    //    and is_non_porphyrin_metal_or_cluster.
    for ccd in [
        "SF4", "F4S", "FES", "F3S", "FS2", "FS3", "FS4", "CFM", "CFN", "CLF", "FEO", "ICS", "NFU",
        "NFE", "FEC", "HC0", "HC1",
    ] {
        let code = CofactorCode::from_ascii_trimmed(ccd).expect(ccd);
        assert_eq!(
            code.chemical_role(),
            CcdChemicalRole::BiologicalCofactor,
            "{ccd}"
        );
        assert_eq!(
            code.classify_cofactor(),
            Some(CofactorClass::ProstheticMetalOrRedox),
            "{ccd}"
        );
        assert_eq!(
            code.canonical_group(),
            Some(CanonicalCofactorGroup::IronSulfur),
            "{ccd}"
        );
        assert!(code.is_polynuclear_fe_s_cluster(), "{ccd}");
        assert!(code.is_non_porphyrin_metal_or_cluster(), "{ccd}");
        assert!(!code.is_monoatomic_biological_metal(), "{ccd}");
    }

    for (ccd, expected_group, is_mono) in [
        ("OEC", CanonicalCofactorGroup::Manganese, false),
        ("OEX", CanonicalCofactorGroup::Manganese, false),
        ("MN", CanonicalCofactorGroup::Manganese, true),
        ("MN3", CanonicalCofactorGroup::Manganese, true),
        ("CUA", CanonicalCofactorGroup::Copper, false),
        ("CUO", CanonicalCofactorGroup::Copper, false),
        ("CU", CanonicalCofactorGroup::Copper, true),
        ("CU1", CanonicalCofactorGroup::Copper, true),
        ("NI3", CanonicalCofactorGroup::Nickel, true),
        ("ZN", CanonicalCofactorGroup::Zinc, true),
        ("FE", CanonicalCofactorGroup::Iron, true),
    ] {
        let code = CofactorCode::from_ascii_trimmed(ccd).expect(ccd);
        assert_eq!(
            code.chemical_role(),
            CcdChemicalRole::BiologicalCofactor,
            "{ccd}"
        );
        assert_eq!(
            code.classify_cofactor(),
            Some(CofactorClass::ProstheticMetalOrRedox),
            "{ccd}"
        );
        assert_eq!(code.canonical_group(), Some(expected_group), "{ccd}");
        assert!(code.is_non_porphyrin_metal_or_cluster(), "{ccd}");
        assert_eq!(code.is_monoatomic_biological_metal(), is_mono, "{ccd}");
    }

    // 2. Polyatomic organic/macrocycle prosthetic cofactors (F43, MGD, PCD, 6MO, HEM):
    //    BiologicalCofactor + ProstheticMetalOrRedox, NOT non_porphyrin_metal_or_cluster.
    for (ccd, expected_group) in [
        ("F43", CanonicalCofactorGroup::Nickel),
        ("MGD", CanonicalCofactorGroup::Molybdopterin),
        ("PCD", CanonicalCofactorGroup::Molybdopterin),
        ("6MO", CanonicalCofactorGroup::Molybdopterin),
        ("HEM", CanonicalCofactorGroup::Heme),
    ] {
        let code = CofactorCode::from_ascii_trimmed(ccd).expect(ccd);
        assert_eq!(
            code.chemical_role(),
            CcdChemicalRole::BiologicalCofactor,
            "{ccd}"
        );
        assert_eq!(
            code.classify_cofactor(),
            Some(CofactorClass::ProstheticMetalOrRedox),
            "{ccd}"
        );
        assert_eq!(code.canonical_group(), Some(expected_group), "{ccd}");
        assert!(!code.is_non_porphyrin_metal_or_cluster(), "{ccd}");
    }
}

#[test]
fn ha15_cofactor_code_ssot_ligands_artifacts_and_phasing_metals() {
    use super::CcdChemicalRole;

    // 3. Folding-essential ligands including IHP & GTP, and endogenous substrate ATP.
    for ccd in ["IHP", "GTP", "GDP", "MG", "CA"] {
        let code = CofactorCode::from_ascii_trimmed(ccd).expect(ccd);
        assert_eq!(
            code.chemical_role(),
            CcdChemicalRole::BiologicalCofactor,
            "{ccd}"
        );
        assert_eq!(
            code.classify_cofactor(),
            Some(CofactorClass::FoldingEssentialLigand),
            "{ccd}"
        );
    }
    let atp = CofactorCode::from_ascii_trimmed("ATP").expect("ATP");
    assert_eq!(atp.chemical_role(), CcdChemicalRole::BiologicalCofactor);
    assert_eq!(
        atp.classify_cofactor(),
        Some(CofactorClass::ReversibleCatalyticSubstrate)
    );

    // 4. BioLiP2 artifacts (NI, MTE, MOS) return None uniformly; phasing metals (RH, SN, BI)
    //    are ExogenousLigand and NOT non_porphyrin_metal_or_cluster.
    for art in ["NI", "MTE", "MOS"] {
        let code = CofactorCode::from_ascii_trimmed(art).expect(art);
        assert_eq!(
            code.chemical_role(),
            CcdChemicalRole::ArtifactOrSolvent,
            "{art}"
        );
        assert_eq!(code.classify_cofactor(), None, "{art}");
        assert_eq!(code.canonical_group(), None, "{art}");
        assert!(!code.is_non_porphyrin_metal_or_cluster(), "{art}");
    }
    for phase in ["RH", "SN", "BI"] {
        let code = CofactorCode::from_ascii_trimmed(phase).expect(phase);
        assert_eq!(
            code.chemical_role(),
            CcdChemicalRole::ExogenousLigand,
            "{phase}"
        );
        assert_eq!(
            code.classify_cofactor(),
            Some(CofactorClass::SmallMoleculeLigandOrInhibitor),
            "{phase}"
        );
        assert!(!code.is_non_porphyrin_metal_or_cluster(), "{phase}");
    }
}

#[test]
fn ha15_biolip2_word_boundary_cofactor_hints() {
    // ASCII word-boundary matching in classify_cofactor_hint rejects substring decoys while
    // preserving true biological cofactor hints.
    for decoy in [
        "",
        "   ",
        "environment",
        "sample",
        "campaign",
        "coagulation",
        "platinum",
        "canadian",
        "faded",
    ] {
        assert_eq!(
            classify_cofactor_hint(decoy),
            CofactorClass::SmallMoleculeLigandOrInhibitor,
            "Decoy hint {decoy:?} must fail closed to SmallMoleculeLigandOrInhibitor"
        );
    }
    for (hint, expected) in [
        ("4Fe-4S cluster", CofactorClass::ProstheticMetalOrRedox),
        ("iron", CofactorClass::ProstheticMetalOrRedox),
        ("iron-sulfur", CofactorClass::ProstheticMetalOrRedox),
        ("Zn2+", CofactorClass::ProstheticMetalOrRedox),
        ("Cu+", CofactorClass::ProstheticMetalOrRedox),
        ("Ni(2+)", CofactorClass::ProstheticMetalOrRedox),
        ("GTP/GDP", CofactorClass::FoldingEssentialLigand),
        ("SAM", CofactorClass::ReversibleCatalyticSubstrate),
        ("AMP", CofactorClass::ReversibleCatalyticSubstrate),
        ("NAD(P)", CofactorClass::ReversibleCatalyticSubstrate),
        (
            "S-adenosyl-L-methionine",
            CofactorClass::ReversibleCatalyticSubstrate,
        ),
    ] {
        assert_eq!(
            classify_cofactor_hint(hint),
            expected,
            "Real hint {hint:?} must classify as {expected:?}"
        );
    }
}
