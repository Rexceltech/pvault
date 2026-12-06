use super::*;
use crate::format::{HEADER_PAGE_BYTES, IntegrityPolicy, compute_sidecar_header_crc32c};
use bytemuck::Zeroable;
use pvault_core::packed::packed_5bit_byte_len;
use pvault_core::types::{
    PV3D_SIDECAR_MAGIC, RawConformationEntry, RawP3dChainEntry, STATE3DI_CHECKPOINT_STRIDE,
    SidecarKind, expected_soa_structure3d_byte_len,
};
use pvault_core::types::{
    PV3D_SOA_MAGIC, RawSoaStructure3dHeader, ShardId, Structure3dColumnId,
    aligned_p3d_u8_col_byte_len, aligned_p3d_u16_col_byte_len,
};

#[repr(C, align(64))]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct AlignedCacheLine([u8; 64]);

fn populate_synthetic_p3d_soa_section(buf: &mut [u8], soa_offset: usize, num_chains: usize) {
    let u8_col_bytes = aligned_p3d_u8_col_byte_len(num_chains);
    let u16_col_bytes = aligned_p3d_u16_col_byte_len(num_chains);
    let base_off = core::mem::size_of::<RawSoaStructure3dHeader>();
    let mut u8_col_offsets = [0u32; Structure3dColumnId::BASE_U8_COL_COUNT];
    for (i, slot) in u8_col_offsets.iter_mut().enumerate() {
        *slot = u32::try_from(base_off + i * u8_col_bytes).expect("fits in u32");
    }
    let resolution_offset =
        u32::try_from(base_off + Structure3dColumnId::BASE_U8_COL_COUNT * u8_col_bytes)
            .expect("fits in u32");
    let conf_count_offset = u32::try_from(
        base_off + Structure3dColumnId::BASE_U8_COL_COUNT * u8_col_bytes + u16_col_bytes,
    )
    .expect("fits in u32");
    let release_date_offset = u32::try_from(
        base_off + Structure3dColumnId::BASE_U8_COL_COUNT * u8_col_bytes + 2 * u16_col_bytes,
    )
    .expect("fits in u32");
    let license_col_offset = u32::try_from(
        base_off + Structure3dColumnId::BASE_U8_COL_COUNT * u8_col_bytes + 3 * u16_col_bytes,
    )
    .expect("fits in u32");
    let soa_hdr = RawSoaStructure3dHeader {
        magic: PV3D_SOA_MAGIC,
        num_chains: num_chains as u64,
        u8_col_offsets,
        resolution_offset,
        conf_count_offset,
        release_date_offset,
        license_col_offset,
        cofactor_arena_offset: 0,
        gap_arena_offset: 0,
    };
    buf[soa_offset..soa_offset + base_off].copy_from_slice(bytemuck::bytes_of(&soa_hdr));
    let conf_count_col_off = soa_offset + (conf_count_offset as usize);
    for idx in 0..num_chains {
        let off = conf_count_col_off + idx * 2;
        buf[off..off + 2].copy_from_slice(&1u16.to_le_bytes());
    }
}

fn populate_synthetic_p3d_chain_and_conf_dirs(
    buf: &mut [u8],
    chain_dir_offset: usize,
    conf_dir_offset: usize,
    num_chains: usize,
) {
    for idx in 0..num_chains {
        let chain_entry = RawP3dChainEntry {
            seq_hash64: (idx as u64) + 1,
            first_conf_id: u32::try_from(idx).expect("fits in u32"),
            span_start: 0,
            span_len: 16,
        };
        let c_off = chain_dir_offset + idx * core::mem::size_of::<RawP3dChainEntry>();
        buf[c_off..c_off + core::mem::size_of::<RawP3dChainEntry>()]
            .copy_from_slice(bytemuck::bytes_of(&chain_entry));

        let (frame_byte_len, reserved) = RawConformationEntry::encode_frame_byte_len_and_license(
            64,
            StructureSource::AfdbSwissProt.default_license_kind(),
        );
        let conf_entry = RawConformationEntry {
            seq_id: u32::try_from(idx).expect("fits in u32"),
            parent_conf_id: u32::MAX,
            condition_dict_id: 0,
            source_kind: StructureSource::AfdbSwissProt.as_u8(),
            mean_quality_q: 90,
            frame_shard_id: ShardId::MONOLITHIC.get(),
            frame_byte_len,
            frame_offset: 64,
            reserved,
        };
        let f_off = conf_dir_offset + idx * core::mem::size_of::<RawConformationEntry>();
        buf[f_off..f_off + core::mem::size_of::<RawConformationEntry>()]
            .copy_from_slice(bytemuck::bytes_of(&conf_entry));
    }
}

fn build_synthetic_p3d_index_bytes(num_chains: usize) -> Vec<AlignedCacheLine> {
    let chain_dir_offset = HEADER_PAGE_BYTES;
    let chain_dir_bytes = num_chains * core::mem::size_of::<RawP3dChainEntry>();
    let conf_dir_offset = (chain_dir_offset + chain_dir_bytes + 63) & !63;
    let conf_dir_bytes = num_chains * core::mem::size_of::<RawConformationEntry>();
    let s3di_offset = (conf_dir_offset + conf_dir_bytes + 63) & !63;

    let num_cps = num_chains.div_ceil(STATE3DI_CHECKPOINT_STRIDE);
    let cp_byte_len = num_cps * core::mem::size_of::<u64>();
    let cp_aligned_len = (cp_byte_len + 63) & !63;
    let s3di_per_chain = packed_5bit_byte_len(16);
    let s3di_data_len = num_chains * s3di_per_chain;
    let s3di_total_bytes = (cp_aligned_len + s3di_data_len + 63) & !63;

    let soa_offset = (s3di_offset + s3di_total_bytes + 63) & !63;
    let soa_bytes = expected_soa_structure3d_byte_len(num_chains);
    let total_len = (soa_offset + soa_bytes + 4095) & !4095;

    let mut aligned_lines = vec![AlignedCacheLine([0u8; 64]); total_len / 64];
    let buf: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned_lines);

    populate_synthetic_p3d_chain_and_conf_dirs(buf, chain_dir_offset, conf_dir_offset, num_chains);

    for cp_idx in 0..num_cps {
        let cp_val = (cp_idx * STATE3DI_CHECKPOINT_STRIDE * s3di_per_chain) as u64;
        let off = s3di_offset + cp_idx * 8;
        buf[off..off + 8].copy_from_slice(&cp_val.to_le_bytes());
    }

    populate_synthetic_p3d_soa_section(buf, soa_offset, num_chains);

    let make_desc = |off: usize, len: usize| RawSectionDescriptor {
        shard_id: ShardId::MONOLITHIC.get(),
        pad: 0,
        crc32c: crc32c::crc32c(&buf[off..off + len]),
        offset: off as u64,
        byte_len: len as u64,
    };

    let mut p3d_hdr = RawP3dHeader {
        magic: P3D_MAGIC,
        version: P3D_VERSION,
        pad: [0; 7],
        flags: P3D_FLAG_HAS_PACKED_RESIDUES,
        num_chains: num_chains as u64,
        num_conformations: num_chains as u64,
        section_descriptors: [
            RawSectionDescriptor {
                shard_id: ShardId::MONOLITHIC.get(),
                pad: 0,
                crc32c: 0,
                offset: P3D_HEADER_OFFSET as u64,
                byte_len: core::mem::size_of::<RawP3dHeader>() as u64,
            },
            make_desc(chain_dir_offset, chain_dir_bytes),
            make_desc(conf_dir_offset, conf_dir_bytes),
            make_desc(s3di_offset, s3di_total_bytes),
            make_desc(soa_offset, soa_bytes),
            RawSectionDescriptor {
                shard_id: ShardId::MONOLITHIC.get(),
                pad: 0,
                crc32c: 0,
                offset: 64,
                byte_len: 0,
            },
        ],
        global_rans_cdfs: FrozenStaticCdfTables::zeroed(),
        syncmer_3di_descriptor: RawSectionDescriptor {
            shard_id: ShardId::MONOLITHIC.get(),
            pad: 0,
            crc32c: 0,
            offset: 0,
            byte_len: 0,
        },
    };
    let hdr_crc = compute_p3d_header_crc32c(&p3d_hdr);
    p3d_hdr.section_descriptors[0].crc32c = hdr_crc;
    let hdr_end = P3D_HEADER_OFFSET + core::mem::size_of::<RawP3dHeader>();
    buf[P3D_HEADER_OFFSET..hdr_end].copy_from_slice(bytemuck::bytes_of(&p3d_hdr));

    let mut sidecar = SidecarHeader {
        sidecar_magic: PV3D_SIDECAR_MAGIC,
        sidecar_kind: SidecarKind::Structure3d.as_u16(),
        section_count: u16::try_from(P3dSectionKind::PRIMARY_DESCRIPTOR_COUNT)
            .expect("fits in u16"),
        parent_p1d_crc32c: 0,
        parent_dataset_uuid: [0; 16],
        expected_num_seqs: u32::try_from(num_chains).expect("fits in u32"),
        flags: 0,
        payload_crc32c: hdr_crc,
        header_crc32c: 0,
        reserved: [0; 16],
    };
    sidecar.header_crc32c = compute_sidecar_header_crc32c(&sidecar);
    buf[..P3D_HEADER_OFFSET].copy_from_slice(bytemuck::bytes_of(&sidecar));
    aligned_lines
}

#[test]
fn fast_open_boundary_validates_large_vault_and_verify_all_catches_interior_corruption() {
    let num_chains = MAX_FAST_OPEN_FULL_VALIDATE_CHAINS + 16;
    let mut aligned_lines = build_synthetic_p3d_index_bytes(num_chains);
    let buf: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned_lines);

    assert!(
        P3dPinnedIndexView::parse_and_validate(buf, IntegrityPolicy::HeaderOnlyFastOpen).is_ok()
    );
    assert!(P3dPinnedIndexView::parse_and_validate(buf, IntegrityPolicy::VerifyAllCrc32c).is_ok());

    // Corrupt the last chain's seq_hash64 -> FastOpen boundary check must reject it in O(1)!
    let last_chain_off =
        HEADER_PAGE_BYTES + (num_chains - 1) * core::mem::size_of::<RawP3dChainEntry>();
    let saved_last = buf[last_chain_off..last_chain_off + 8].to_vec();
    buf[last_chain_off..last_chain_off + 8].fill(0);
    let err_last = P3dPinnedIndexView::parse_and_validate(buf, IntegrityPolicy::HeaderOnlyFastOpen)
        .err()
        .expect("corrupted last chain must fail HeaderOnlyFastOpen");
    assert!(err_last.to_string().contains("has zero SeqHash64"));
    buf[last_chain_off..last_chain_off + 8].copy_from_slice(&saved_last);

    // Corrupt an interior chain (idx = 500) and recompute ChainJoinDir CRC32C so section CRC passes:
    // HeaderOnlyFastOpen skips interior chain 500, while VerifyAllCrc32c catches it!
    let mid_chain_off = HEADER_PAGE_BYTES + 500 * core::mem::size_of::<RawP3dChainEntry>();
    buf[mid_chain_off..mid_chain_off + 8].fill(0);
    let chain_dir_bytes = num_chains * core::mem::size_of::<RawP3dChainEntry>();
    let new_chain_crc =
        crc32c::crc32c(&buf[HEADER_PAGE_BYTES..HEADER_PAGE_BYTES + chain_dir_bytes]);
    let hdr_end = P3D_HEADER_OFFSET + core::mem::size_of::<RawP3dHeader>();
    let mut hdr: RawP3dHeader = *bytemuck::from_bytes(&buf[P3D_HEADER_OFFSET..hdr_end]);
    hdr.section_descriptors[1].crc32c = new_chain_crc;
    let new_hdr_crc = compute_p3d_header_crc32c(&hdr);
    hdr.section_descriptors[0].crc32c = new_hdr_crc;
    buf[P3D_HEADER_OFFSET..hdr_end].copy_from_slice(bytemuck::bytes_of(&hdr));
    let mut sidecar: SidecarHeader = *bytemuck::from_bytes(&buf[..P3D_HEADER_OFFSET]);
    sidecar.payload_crc32c = new_hdr_crc;
    sidecar.header_crc32c = compute_sidecar_header_crc32c(&sidecar);
    buf[..P3D_HEADER_OFFSET].copy_from_slice(bytemuck::bytes_of(&sidecar));

    assert!(
        P3dPinnedIndexView::parse_and_validate(buf, IntegrityPolicy::HeaderOnlyFastOpen).is_ok()
    );
    let err_mid = P3dPinnedIndexView::parse_and_validate(buf, IntegrityPolicy::VerifyAllCrc32c)
        .err()
        .expect("VerifyAllCrc32c must catch interior chain 500 corruption");
    assert!(err_mid.to_string().contains("Chain 500 has zero SeqHash64"));
}

#[test]
fn accession_domain_query_parses_uniprot_pipe_and_uniref_prefixes() {
    let sp = AccessionDomainQuery::parse("sp|Q6GZX4|001R_FRG3G");
    assert_eq!(sp.raw_query, "sp|Q6GZX4|001R_FRG3G");
    assert_eq!(sp.stem_without_range, "001R_FRG3G");
    assert_eq!(sp.bare_accession, "Q6GZX4");
    assert_eq!(sp.domain_range_1based, None);
    assert_eq!(
        sp.join_probes(),
        ["sp|Q6GZX4|001R_FRG3G", "001R_FRG3G", "Q6GZX4", "001R"]
    );

    let tr = AccessionDomainQuery::parse("tr|A0A1R0GM38.1|A0A1R0GM38_9FUNG/10-80");
    assert_eq!(tr.stem_without_range, "A0A1R0GM38_9FUNG");
    assert_eq!(tr.bare_accession, "A0A1R0GM38");
    assert_eq!(
        tr.domain_range_1based.map(|(s, e)| (s.get(), e.get())),
        Some((10, 80))
    );
}

#[test]
fn resolve_companion_p3d_path_prefers_structures_p3d() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let vault_path = dir.join("pfam_a.pvault");
    std::fs::write(&vault_path, b"dummy")?;

    let legacy_stem = dir.join("pfam_a.p3d");
    std::fs::write(&legacy_stem, b"1234567890")?;
    let other_large = dir.join("afdb_swissprot.p3d");
    std::fs::write(&other_large, b"12345678901234567890")?;

    // Without structures.p3d, exact <stem>.p3d wins over larger unrelated .p3d
    assert_eq!(
        resolve_companion_p3d_path(&vault_path, None),
        Some(legacy_stem)
    );

    // Once structures.p3d exists, it takes canonical priority
    let canonical = dir.join("structures.p3d");
    std::fs::write(&canonical, b"1234")?;
    assert_eq!(
        resolve_companion_p3d_path(&vault_path, None),
        Some(canonical.clone())
    );
    assert_eq!(
        resolve_companion_p3d_path(&vault_path, Some(dir)),
        Some(canonical)
    );
    Ok(())
}

#[test]
fn afdb_model_selector_zero_copy_16byte_and_file_guard() {
    use super::{AfdbModelSelector, P3dChainSelector, has_structure_file_extension};

    assert_eq!(core::mem::size_of::<P3dChainSelector<'_>>(), 16);

    let f1 = AfdbModelSelector::parse("AF-P04637-F1-model_v4").expect("parse AF v4 F1");
    assert_eq!(f1.ac, "P04637");
    assert_eq!(f1.fragment_num, 1);
    assert_eq!(f1.domain_range_1based, None);
    let mut buf = [0u8; 32];
    assert_eq!(f1.format_literal_afdb_key(&mut buf), Some("AF-P04637-F1"));
    assert_eq!(f1.format_tile_key(&mut buf), None);
    assert_eq!(f1.format_canonical_ac(&mut buf), Some("P04637"));

    let f2_ranged =
        AfdbModelSelector::parse("AF-Q15746-F2-model_v6/1500-1720").expect("parse AF v6 F2");
    assert_eq!(f2_ranged.ac, "Q15746");
    assert_eq!(f2_ranged.fragment_num, 2);
    assert_eq!(
        f2_ranged
            .domain_range_1based
            .map(|(s, e)| (s.get(), e.get())),
        Some((1500, 1720))
    );
    assert_eq!(
        f2_ranged.format_literal_afdb_key(&mut buf),
        Some("AF-Q15746-F2")
    );
    assert_eq!(f2_ranged.format_tile_key(&mut buf), Some("Q15746-F2"));
    assert_eq!(f2_ranged.format_canonical_ac(&mut buf), None);

    // Bare `<AC>-F<N>[-model_v<M>][/s1-e1]` parses iff `<AC>` is a canonical UniProt accession
    let bare_f2 = AfdbModelSelector::parse("Q15746-F2/1500-1560").expect("parse bare tile F2");
    assert_eq!(bare_f2.ac, "Q15746");
    assert_eq!(bare_f2.fragment_num, 2);
    assert_eq!(
        bare_f2.domain_range_1based.map(|(s, e)| (s.get(), e.get())),
        Some((1500, 1560))
    );
    for non_tile in ["P04637-2", "143B_HUMAN", "2J0H_A", "ACDEFGHIKLMNPQRSTVWY"] {
        assert!(
            AfdbModelSelector::parse(non_tile).is_none(),
            "{non_tile} must not parse as AfdbModelSelector"
        );
    }

    // File extensions must never parse as AfdbModelSelector and must trigger file-path guard
    for path_like in [
        "AF-P04637-F1-model_v4.pdb",
        "AF-P04637-F1-model_v4.cif",
        "AF-P04637-F1-model_v4.mmcif.gz",
    ] {
        assert!(has_structure_file_extension(path_like));
        assert!(AfdbModelSelector::parse(path_like).is_none());
    }
    assert!(AfdbModelSelector::parse("AF-P04637-F0-model_v4").is_none());
    assert!(AfdbModelSelector::parse("AF-NOT_UNIPROT-F1").is_none());
    assert!(AfdbModelSelector::parse("AF-P04637-F1-model_v").is_none());
}
