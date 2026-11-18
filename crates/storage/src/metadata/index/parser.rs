//! Section 4 (`MetadataArena`) Binary Header & Span Deserialization (`pvault_storage::metadata::index::parser`).

use super::{
    AccSectionSpans, AttributeBitmapSpans, ColdPayloadSource, CsrBitmapArenaSpans,
    FamilySectionSpans, HeaderPageSpans, MetadataHeaderInfo, MetadataIndex, MetadataIndexData,
    NEXT_METADATA_INDEX_INSTANCE_ID, PodSectionSpan, TaxAuxSpans, TaxSectionSpans,
};
use crate::metadata::csr::ZeroCopyStringTable;
use crate::metadata::io::{read_pod_span, read_span, read_span_u64, read_u32};
use crate::metadata::{
    AsciiFenceKey64, BitmapIndexEntryV2, FamilyMappingMode, HeaderPageCodec,
    HeaderPageTrigramBloom256, LcpSkipLen, META_FLAG_ACC_TRIGRAM_BLOOM,
    META_FLAG_DFS_RANK_ORDERED_TAX, META_FLAG_PAGE_TRIGRAM_BLOOM, META_FLAG_TAX_SPECIES_LUT,
};
use bytes::Bytes;
use core::ops::Range;
use pvault_core::types::{LengthBucket, ProteinExistence, SubcellularLocation};
use std::sync::atomic::Ordering;

impl MetadataIndex {
    #[inline]
    fn read_pod_section_span<T: bytemuck::Pod>(
        bytes: &[u8],
        cursor: &mut usize,
    ) -> anyhow::Result<PodSectionSpan<T>> {
        let (byte_range, count) = read_pod_span::<T>(bytes, cursor)?;
        Ok(PodSectionSpan::new(byte_range, count))
    }

    fn parse_checked_trigram_bloom_span<T: bytemuck::Pod>(
        bytes: &[u8],
        cursor: &mut usize,
        enabled: bool,
        expected_count: usize,
        section_label: &str,
    ) -> anyhow::Result<PodSectionSpan<T>> {
        if !enabled {
            return Ok(PodSectionSpan::empty());
        }
        let span = Self::read_pod_section_span::<T>(bytes, cursor)?;
        anyhow::ensure!(
            span.len() == expected_count,
            "{section_label} count {} does not match expected count {expected_count}",
            span.len()
        );
        Ok(span)
    }

    fn parse_acc_trigram_bloom_span(
        bytes: &[u8],
        cursor: &mut usize,
        meta_flags: u16,
        acc_bucket_offsets_count: usize,
    ) -> anyhow::Result<PodSectionSpan<u64>> {
        Self::parse_checked_trigram_bloom_span::<u64>(
            bytes,
            cursor,
            (meta_flags & META_FLAG_ACC_TRIGRAM_BLOOM) != 0,
            acc_bucket_offsets_count.saturating_sub(1),
            "acc_bucket_trigram_bloom",
        )
    }

    fn parse_page_trigram_bloom_span(
        bytes: &[u8],
        cursor: &mut usize,
        meta_flags: u16,
        page_dir_count: usize,
        page_arena_span: &Range<usize>,
    ) -> anyhow::Result<PodSectionSpan<HeaderPageTrigramBloom256>> {
        let expected_header_pages = if page_dir_count == 0 {
            0
        } else if page_arena_span.is_empty() {
            page_dir_count
        } else {
            page_dir_count.saturating_sub(1)
        };
        Self::parse_checked_trigram_bloom_span::<HeaderPageTrigramBloom256>(
            bytes,
            cursor,
            (meta_flags & META_FLAG_PAGE_TRIGRAM_BLOOM) != 0,
            expected_header_pages,
            "page_trigram_bloom",
        )
    }

    fn read_acc_section_spans(
        bytes: &[u8],
        cursor: &mut usize,
        meta_flags: u16,
    ) -> anyhow::Result<AccSectionSpans> {
        let bucket_offsets = Self::read_pod_section_span::<u64>(bytes, cursor)?;
        let sb_lcp_lens = Self::read_pod_section_span::<LcpSkipLen>(bytes, cursor)?;
        let sb_first_keys = ZeroCopyStringTable::from_v2_csr(bytes, cursor)?;
        let bucket_fences = Self::read_pod_section_span::<AsciiFenceKey64>(bytes, cursor)?;
        let bucket_trigram_bloom =
            Self::parse_acc_trigram_bloom_span(bytes, cursor, meta_flags, bucket_offsets.len())?;
        let bucket_arena_span = read_span_u64(bytes, cursor)?;
        let seq_to_acc_slot = Self::read_pod_section_span::<u32>(bytes, cursor)?;
        let species_dict = ZeroCopyStringTable::from_v2_csr(bytes, cursor)?;
        Ok(AccSectionSpans {
            bucket_offsets,
            sb_lcp_lens,
            sb_first_keys,
            bucket_fences,
            bucket_trigram_bloom,
            bucket_arena_span,
            seq_to_acc_slot,
            species_dict,
        })
    }

    fn read_csr_bitmap_arena_spans(
        bytes: &[u8],
        cursor: &mut usize,
    ) -> anyhow::Result<CsrBitmapArenaSpans> {
        let names = ZeroCopyStringTable::from_v2_csr(bytes, cursor)?;
        let bitmap_offsets = Self::read_pod_section_span::<u64>(bytes, cursor)?;
        let bitmap_arena_span = read_span_u64(bytes, cursor)?;
        Ok(CsrBitmapArenaSpans {
            names,
            bitmap_offsets,
            bitmap_arena_span,
        })
    }

    pub(super) fn parse_metadata_index_data(raw_bytes: Bytes) -> anyhow::Result<MetadataIndexData> {
        let bytes = &raw_bytes[..];
        let mut cursor = 0usize;
        let header = Self::read_metadata_header(bytes, &mut cursor)?;
        let acc = Self::read_acc_section_spans(bytes, &mut cursor, header.meta_flags)?;

        let seq_tax_u16 = Self::read_pod_section_span::<u16>(bytes, &mut cursor)?;
        let seq_tax_u32 = Self::read_pod_section_span::<u32>(bytes, &mut cursor)?;
        let tax_dir = Self::read_pod_section_span::<BitmapIndexEntryV2>(bytes, &mut cursor)?;
        let family_dir = Self::read_pod_section_span::<BitmapIndexEntryV2>(bytes, &mut cursor)?;
        let bitmap_arena_span = read_span_u64(bytes, &mut cursor)?;
        let tax_organism_names = ZeroCopyStringTable::from_v2_csr(bytes, &mut cursor)?;
        let tax_aux =
            Self::read_tax_lut_and_dfs_spans(bytes, &mut cursor, header.meta_flags, tax_dir.len())?;

        let attr_spans = Self::read_attribute_bitmap_spans(bytes, &mut cursor)?;
        let gene = Self::read_csr_bitmap_arena_spans(bytes, &mut cursor)?;
        let ec = Self::read_csr_bitmap_arena_spans(bytes, &mut cursor)?;

        let family_names = ZeroCopyStringTable::from_v2_csr(bytes, &mut cursor)?;
        let family_name_order = Self::read_pod_section_span::<u32>(bytes, &mut cursor)?;

        let page_dir = Self::read_pod_section_span::<u64>(bytes, &mut cursor)?;
        let page_arena_span = read_span_u64(bytes, &mut cursor)?;
        let page_trigram_bloom = Self::parse_page_trigram_bloom_span(
            bytes,
            &mut cursor,
            header.meta_flags,
            page_dir.len(),
            &page_arena_span,
        )?;

        Ok(MetadataIndexData {
            instance_id: NEXT_METADATA_INDEX_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            raw_bytes,
            header,
            acc,
            tax: TaxSectionSpans {
                seq_tax_u16,
                seq_tax_u32,
                tax_dir,
                organism_names: tax_organism_names,
                aux: tax_aux,
            },
            family: FamilySectionSpans {
                family_dir,
                bitmap_arena_span,
                family_names,
                family_name_order,
            },
            attr_spans,
            gene,
            ec,
            pages: HeaderPageSpans {
                dir: page_dir,
                arena_span: page_arena_span,
                trigram_bloom: page_trigram_bloom,
            },
            cold_payload_source: ColdPayloadSource::None,
            taxonomy: None,
        })
    }

    fn read_metadata_header(
        bytes: &[u8],
        cursor: &mut usize,
    ) -> anyhow::Result<MetadataHeaderInfo> {
        let num_seqs = read_u32(bytes, cursor)?;
        let &codec_byte = bytes
            .get(*cursor)
            .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading HeaderPageCodec"))?;
        let &fam_mode_byte = bytes
            .get(*cursor + 1)
            .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading FamilyMappingMode"))?;
        *cursor += 2;
        let page_codec = HeaderPageCodec::decode_versioned_tag(codec_byte)
            .ok_or_else(|| anyhow::anyhow!("Unknown HeaderPageCodec {codec_byte}"))?;
        if (fam_mode_byte & 0xC0) != 0 {
            anyhow::bail!("Unknown FamilyMappingMode {fam_mode_byte}");
        }
        let family_mapping_mode = FamilyMappingMode::from_u8(fam_mode_byte & 0x03)
            .ok_or_else(|| anyhow::anyhow!("Unknown FamilyMappingMode {fam_mode_byte}"))?;
        let meta_flags: u16 = u16::from(fam_mode_byte & 0x3C) << 7;
        Ok(MetadataHeaderInfo {
            num_seqs,
            page_codec,
            family_mapping_mode,
            meta_flags,
        })
    }

    fn read_attribute_bitmap_spans(
        bytes: &[u8],
        cursor: &mut usize,
    ) -> anyhow::Result<AttributeBitmapSpans> {
        let mut length: [Range<usize>; LengthBucket::COUNT] = core::array::from_fn(|_| 0..0);
        for slot in &mut length {
            *slot = read_span(bytes, cursor)?;
        }
        let mut pe: [Range<usize>; ProteinExistence::COUNT] = core::array::from_fn(|_| 0..0);
        for slot in &mut pe {
            *slot = read_span(bytes, cursor)?;
        }
        let reviewed = read_span(bytes, cursor)?;
        let mut location: [Range<usize>; SubcellularLocation::COUNT] =
            core::array::from_fn(|_| 0..0);
        for slot in &mut location {
            *slot = read_span(bytes, cursor)?;
        }
        Ok(AttributeBitmapSpans {
            length,
            pe,
            reviewed,
            location,
        })
    }

    fn read_tax_lut_and_dfs_spans(
        bytes: &[u8],
        cursor: &mut usize,
        meta_flags: u16,
        tax_dir_count: usize,
    ) -> anyhow::Result<TaxAuxSpans> {
        let species_lut = Self::read_optional_tax_u32_span(
            bytes,
            cursor,
            (meta_flags & META_FLAG_TAX_SPECIES_LUT) != 0,
            tax_dir_count,
            "tax_rank_to_species_id",
        )?;
        let dfs_ranks = Self::read_optional_tax_u32_span(
            bytes,
            cursor,
            (meta_flags & META_FLAG_DFS_RANK_ORDERED_TAX) != 0,
            tax_dir_count,
            "tax_dir_dfs_ranks",
        )?;
        Ok(TaxAuxSpans {
            species_lut,
            dfs_ranks,
        })
    }

    fn read_optional_tax_u32_span(
        bytes: &[u8],
        cursor: &mut usize,
        enabled: bool,
        tax_dir_count: usize,
        label: &str,
    ) -> anyhow::Result<PodSectionSpan<u32>> {
        if !enabled {
            return Ok(PodSectionSpan::empty());
        }
        let span = Self::read_pod_section_span::<u32>(bytes, cursor)?;
        if span.len() != tax_dir_count {
            anyhow::bail!(
                "MetadataIndex {label} count {} != tax_dir_count {tax_dir_count}",
                span.len()
            );
        }
        Ok(span)
    }
}
