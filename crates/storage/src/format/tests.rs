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
    let tier_masks = [0b111u8, 0b010, 0b001];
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
        usize::try_from(dir.rp35_bitmap_offset).expect("fits") + (dir.rp35_bitmap_len as usize);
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
}
