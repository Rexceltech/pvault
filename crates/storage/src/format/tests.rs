use super::*;
use bytemuck::Zeroable;
use pvault_core::types::{PDOM_FLAG_PROTEIN_CSR, RawDomSidecarDirectory};
use pvault_core::types::{SectionKind, SidecarHeader};

#[repr(C, align(64))]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct AlignedCacheLine([u8; 64]);

#[test]
fn test_domain_sidecar_random_access_relative_spans_with_and_without_protein_csr() {
    let mut parent_header = RawHeader::zeroed();
    parent_header.magic = PVAULT_MAGIC;
    parent_header.num_seqs = 3;
    parent_header.dataset_uuid = [0x42; 16];
    parent_header.descriptor_mut(SectionKind::Header).crc32c = 0xDEAD_BEEF;

    let domain_bounds = [[1u16, 50], [10, 80], [5, 40]];
    let family_ids = [1u32, 2, 1];
    let tier_masks = [0b11u8, 0b10, 0b01];
    let seq_to_protein_id = [0u32, 0, 1];
    let unaligned_raw = build_dom_sidecar_bytes_with_proteins(
        &parent_header,
        &domain_bounds,
        &family_ids,
        &tier_masks,
        &seq_to_protein_id,
        2,
    );
    let mut aligned_lines = vec![AlignedCacheLine::zeroed(); unaligned_raw.len().div_ceil(64)];
    let raw: &mut [u8] = &mut bytemuck::cast_slice_mut::<AlignedCacheLine, u8>(&mut aligned_lines)
        [..unaligned_raw.len()];
    raw.copy_from_slice(&unaligned_raw);

    let view_with_csr = DomainSidecarView::parse_and_validate(
        raw,
        &parent_header,
        IntegrityPolicy::VerifyAllCrc32c,
    )
    .expect("valid .pdom with protein CSR");
    assert!(view_with_csr.has_protein_csr());
    let [span0, span1] = view_with_csr.random_access_relative_spans(raw.len());
    let dir = view_with_csr.directory();
    let bitmap_end =
        usize::try_from(dir.full_bitmap_offset).expect("fits") + (dir.full_bitmap_len as usize);
    assert_eq!(span0.start, 192);
    assert_eq!(
        span0.end,
        usize::try_from(dir.seed_bitmap_offset).expect("fits")
    );
    assert!(span0.end <= bitmap_end);
    assert!(bitmap_end <= span1.start);
    assert_eq!(
        span1.start,
        usize::try_from(dir.seq_to_protein_id_offset).expect("fits")
    );
    assert_eq!(span1.end, raw.len());
    assert_eq!(view_with_csr.num_families(), 3);
    assert_eq!(view_with_csr.family_canonical_len_bounds(0), None);
    assert_eq!(view_with_csr.family_canonical_len_bounds(1), Some((36, 36)));
    assert_eq!(view_with_csr.family_canonical_len_bounds(2), Some((71, 71)));

    // Clear PDOM_FLAG_PROTEIN_CSR in directory and recompute CRCs to test legacy/no-CSR path.
    let mut dir_no_csr: RawDomSidecarDirectory = *bytemuck::from_bytes(&raw[64..192]);
    dir_no_csr.flags &= !PDOM_FLAG_PROTEIN_CSR;
    raw[64..192].copy_from_slice(bytemuck::bytes_of(&dir_no_csr));
    let payload_crc = crc32c::crc32c(&raw[64..]);
    let mut hdr_no_csr: SidecarHeader = *bytemuck::from_bytes(&raw[..64]);
    hdr_no_csr.flags &= !PDOM_FLAG_PROTEIN_CSR;
    hdr_no_csr.payload_crc32c = payload_crc;
    hdr_no_csr.header_crc32c = compute_sidecar_header_crc32c(&hdr_no_csr);
    raw[..64].copy_from_slice(bytemuck::bytes_of(&hdr_no_csr));

    let view_no_csr = DomainSidecarView::parse_and_validate(
        raw,
        &parent_header,
        IntegrityPolicy::VerifyAllCrc32c,
    )
    .expect("valid .pdom without protein CSR");
    assert!(!view_no_csr.has_protein_csr());
    let [no_csr_span0, no_csr_span1] = view_no_csr.random_access_relative_spans(raw.len());
    assert_eq!(no_csr_span0, span0);
    assert_eq!(no_csr_span1, 0..0);
    assert!(no_csr_span1.is_empty());
    assert_eq!(view_no_csr.family_canonical_len_bounds(1), Some((36, 36)));
    assert_eq!(view_no_csr.family_canonical_len_bounds(2), Some((71, 71)));
}

#[test]
fn test_section6_biophys_algo_fingerprint_strict_and_merge_enforcement_pvault() {
    use crate::backend::LocalMmapStorage;
    use crate::reader::VaultReader;
    use crate::writer::{IngestCluster, IngestMember, VaultWriter};
    use pvault_core::types::{
        CURRENT_BIOPHYS_ALGO_FINGERPRINT, EntropyBin, Residue, TaxId, TopologyMode,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let expected_hex = format!("0x{CURRENT_BIOPHYS_ALGO_FINGERPRINT:016x}");
    let vault_path = tmp.path().join("fp_test.pvault");
    let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let seq_len = u16::try_from(residues.len()).expect("len fits u16");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    writer
        .add_cluster(IngestCluster {
            family_accession: "PF00001".to_owned(),
            family_id_name: "FamFP".to_owned(),
            col_entropy_bins: vec![EntropyBin::Conserved; residues.len()],
            centroid: residues,
            members: vec![IngestMember::centroid(
                "P00001".to_owned(),
                "Fingerprint test protein".to_owned(),
                TaxId::new(9606),
                seq_len,
            )],
        })
        .expect("add_cluster");
    writer.finish(&vault_path).expect("finish .pvault");

    {
        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open"))
            .expect("Strict open of freshly written .pvault");
        let soa = reader
            .index_view()
            .soa_biophys()
            .expect("SoaBiophysView present");
        assert_eq!(
            soa.biophys_algo_fingerprint(),
            CURRENT_BIOPHYS_ALGO_FINGERPRINT
        );
    }

    let stale_fp = CURRENT_BIOPHYS_ALGO_FINGERPRINT ^ 1;
    let stale_hex = format!("0x{stale_fp:016x}");
    for (bad_fp, expected_needle) in [(0u64, "legacy unstamped"), (stale_fp, stale_hex.as_str())] {
        rewrite_vault_biophys_algo_fingerprint(&vault_path, bad_fp).expect("rewrite fp");
        let err = LocalMmapStorage::open(&vault_path)
            .err()
            .expect("Strict open must reject mismatched biophys_algo_fingerprint")
            .to_string();
        assert!(
            err.contains(expected_needle)
                && err.contains(&expected_hex)
                && err.contains("pvault ingest"),
            "unexpected error for fp={bad_fp:#018x}: {err}"
        );
        let merge_reader = VaultReader::open_for_merge(
            LocalMmapStorage::open_for_merge(&vault_path).expect("open_for_merge"),
        )
        .expect("VaultReader::open_for_merge");
        assert!(
            merge_reader.index_view().soa_biophys().is_none(),
            "from_validated must keep soa_biophys == None for stale merge input"
        );
    }
}

#[test]
fn test_section6_biophys_algo_fingerprint_strict_and_merge_enforcement_p3d() {
    use crate::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{
        CURRENT_BIOPHYS_ALGO_FINGERPRINT, CanonicalSpan0, Residue, StructureSource, TaxId,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let expected_hex = format!("0x{CURRENT_BIOPHYS_ALGO_FINGERPRINT:016x}");
    let p3d_path = tmp.path().join("fp_test.p3d");
    let p3d_res: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); p3d_res.len()];
    let atoms = synthesize_ideal_backbone(&p3d_res, &angles);
    let states_3di = extract_3di_sequence(&atoms);
    let state0_frame = AnchoredTorsionFrame::from_cartesian(&p3d_res, &atoms, None).expect("frame");
    let mut pw = StructureVaultWriter::new().with_spool_dir(tmp.path());
    pw.add_chain(P3dChainInput {
        accession: "P00002".to_owned(),
        secondary_accession: None,
        description: "P3D fingerprint test chain".to_owned(),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(0, 20).expect("span"),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 92,
        col1_worst_quality_q: 88,
        residues: p3d_res,
        states_3di,
        state0_frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
    .expect("add_chain");
    pw.finish(&p3d_path).expect("finish .p3d");

    {
        let p3d =
            StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open .p3d"))
                .expect("Strict open of fresh .p3d");
        let p1d_soa = p3d
            .companion_p1d()
            .index_view()
            .soa_biophys()
            .expect("companion .p1d SoaBiophysView");
        assert_eq!(
            p1d_soa.biophys_algo_fingerprint(),
            CURRENT_BIOPHYS_ALGO_FINGERPRINT
        );
    }

    let stale_fp = CURRENT_BIOPHYS_ALGO_FINGERPRINT ^ 1;
    let stale_hex = format!("0x{stale_fp:016x}");
    for (bad_fp, expected_needle) in [(0u64, "legacy unstamped"), (stale_fp, stale_hex.as_str())] {
        rewrite_p3d_p1d_biophys_algo_fingerprint(&p3d_path, bad_fp).expect("rewrite p3d fp");
        let err = StructureVaultReader::open(
            LocalP3dMmapStorage::open(&p3d_path).expect("open .p3d outer"),
        )
        .err()
        .expect("Strict StructureVaultReader::open must reject mismatched .p3d.p1d fingerprint")
        .to_string();
        assert!(
            err.contains(expected_needle) && err.contains(&expected_hex),
            "unexpected .p3d error for fp={bad_fp:#018x}: {err}"
        );
        let merge_p3d = StructureVaultReader::open_for_merge(
            LocalP3dMmapStorage::open_for_merge(&p3d_path).expect("open_for_merge .p3d"),
        )
        .expect("StructureVaultReader::open_for_merge must allow stale .p3d.p1d");
        assert!(
            merge_p3d
                .companion_p1d()
                .index_view()
                .soa_biophys()
                .is_none()
        );
    }
}
