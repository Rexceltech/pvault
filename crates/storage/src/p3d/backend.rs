//! Memory-Mapped Storage Backend for `.p3d` Structural Vaults (`pvault_storage::p3d::backend`).

use super::format::{P3D_MAGIC, P3dPinnedIndexView, RawP3dFooter};
use crate::backend::{MAX_STARTUP_WILLNEED_BYTES, MmapSliceOwner, VaultStorage};
use crate::format::{IntegrityPolicy, p3d_pack_companion_path, validate_pvpack_envelope};
use crate::metadata::MetadataIndex;
use bytes::Bytes;
use memmap2::{Advice, Mmap};
use pvault_core::types::{ByteExtent, P3dSectionKind};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// Memory-mapped read-only storage backend for `.p3d` + `.p3d.pack` Structural Vault files.
pub struct LocalP3dMmapStorage {
    index_path: std::path::PathBuf,
    mmap: Arc<Mmap>,
    index_byte_len: usize,
    pack_mmap: Arc<Mmap>,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit .p3d section offsets map directly into 64-bit virtual address space"
)]
impl LocalP3dMmapStorage {
    /// Opens and validates a `.p3d` Structural Vault file via `mmap`.
    pub fn open(file_path: &Path) -> anyhow::Result<Self> {
        let file = File::open(file_path)?;
        #[expect(unsafe_code, reason = "Mmap::map over immutable .p3d snapshot")]
        // SAFETY: `.p3d` files are immutable analytical snapshots written atomically via rename.
        let mmap = Arc::new(unsafe { Mmap::map(&file)? });

        if mmap.len() < 64 {
            anyhow::bail!("P3D file too small (< 64B footer)");
        }
        let footer_start = mmap.len() - 64;
        let footer: RawP3dFooter = bytemuck::pod_read_unaligned(&mmap[footer_start..]);
        if footer.magic != P3D_MAGIC {
            anyhow::bail!("P3D tail footer magic mismatch");
        }
        let expected_footer_crc = crc32c::crc32c(&mmap[footer_start..footer_start + 36]);
        if footer.footer_crc32c != expected_footer_crc {
            anyhow::bail!("P3D tail footer CRC32C mismatch");
        }

        let index_byte_len = footer.index_total_bytes as usize;
        if index_byte_len > footer_start {
            anyhow::bail!("P3D footer index_total_bytes exceeds file size");
        }

        let view = P3dPinnedIndexView::parse_and_validate(
            &mmap[..index_byte_len],
            IntegrityPolicy::HeaderOnlyFastOpen,
        )?;
        let header = view.header();
        if footer.header_crc32c != header.descriptor(P3dSectionKind::Header).crc32c {
            anyhow::bail!("P3D footer header_crc32c does not match Section 0 Header crc32c");
        }
        if footer.num_chains != header.num_chains
            || footer.num_conformations != header.num_conformations
        {
            anyhow::bail!("P3D footer chain/conformation counts do not match Section 0 Header");
        }

        Self::apply_p3d_section_madvise(&mmap, &view);

        let pack_path = p3d_pack_companion_path(file_path);
        let pack_file = File::open(&pack_path).map_err(|e| {
            anyhow::anyhow!(
                "Failed to open companion cold conformation pack {} for {}: {e}",
                pack_path.display(),
                file_path.display()
            )
        })?;
        #[expect(
            unsafe_code,
            reason = "Mmap::map over immutable companion .p3d.pack snapshot"
        )]
        // SAFETY: `.p3d.pack` companion files are immutable analytical snapshots written atomically via rename.
        let pack_mmap = Arc::new(unsafe { Mmap::map(&pack_file)? });
        let expected_payload_crc = header.descriptor(P3dSectionKind::ConformationArena).crc32c;
        let expected_bio_digest = view
            .provenance_view()
            .and_then(|v| v.biological_content_digest)
            .map(pvault_core::types::BiologicalContentDigest::to_bytes);
        validate_pvpack_envelope(
            &pack_mmap,
            footer.header_crc32c,
            expected_payload_crc,
            footer.num_chains,
            footer.num_conformations,
            expected_bio_digest,
        )?;
        MmapSliceOwner::advise_random_span(&pack_mmap, 0, pack_mmap.len());

        let hot_dir_bytes = header.descriptor(P3dSectionKind::ChainMetadataArena).offset as usize;
        let willneed_len = hot_dir_bytes
            .min(index_byte_len)
            .min(MAX_STARTUP_WILLNEED_BYTES);
        let _ = mmap.advise_range(Advice::WillNeed, 0, willneed_len);

        Ok(Self {
            index_path: file_path.to_path_buf(),
            mmap,
            index_byte_len,
            pack_mmap,
        })
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit .p3d section offsets map directly into 64-bit virtual address space"
    )]
    fn apply_p3d_section_madvise(mmap: &Arc<Mmap>, view: &P3dPinnedIndexView<'_>) {
        let header = view.header();
        for kind in [
            P3dSectionKind::ChainJoinDir,
            P3dSectionKind::ConformationDir,
            P3dSectionKind::State3DiArena,
        ] {
            let desc = header.descriptor(kind);
            MmapSliceOwner::advise_hugepage_span(
                mmap,
                desc.offset as usize,
                desc.byte_len as usize,
            );
        }

        let meta_desc = header.descriptor(P3dSectionKind::ChainMetadataArena);
        let meta_off = meta_desc.offset as usize;
        let meta_len = meta_desc.byte_len as usize;
        if meta_len > 0
            && meta_off.saturating_add(meta_len) <= mmap.len()
            && let Ok(meta_idx) = MetadataIndex::from_owned_bytes(MmapSliceOwner::slice_bytes(
                mmap, meta_off, meta_len,
            ))
        {
            let page_span = meta_idx.page_arena_relative_span();
            if page_span.start > 0 {
                MmapSliceOwner::advise_hugepage_span(mmap, meta_off, page_span.start);
            }
            if page_span.end > page_span.start {
                MmapSliceOwner::advise_random_span(
                    mmap,
                    meta_off.saturating_add(page_span.start),
                    page_span.len(),
                );
            }
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit .p3d section and extent offsets map directly into 64-bit virtual address space"
)]
impl VaultStorage for LocalP3dMmapStorage {
    #[inline]
    fn index_bytes(&self) -> &[u8] {
        &self.mmap[..self.index_byte_len]
    }

    #[inline]
    fn local_index_path(&self) -> Option<&Path> {
        Some(&self.index_path)
    }

    #[inline]
    fn metadata_arena_bytes(&self) -> Bytes {
        let view = P3dPinnedIndexView::from_validated(self.index_bytes());
        let desc = view.header().descriptor(P3dSectionKind::ChainMetadataArena);
        let offset = desc.offset as usize;
        let len = desc.byte_len as usize;
        if len == 0 || offset.saturating_add(len) > self.index_byte_len {
            return Bytes::new();
        }
        MmapSliceOwner::slice_bytes(&self.mmap, offset, len)
    }

    #[inline]
    fn external_page_pack_bytes(&self) -> Option<Bytes> {
        Some(MmapSliceOwner::slice_bytes(
            &self.pack_mmap,
            0,
            self.pack_mmap.len(),
        ))
    }

    #[inline]
    fn fetch_extent(&self, extent: ByteExtent) -> anyhow::Result<Bytes> {
        MmapSliceOwner::fetch_validated_extent(&self.pack_mmap, extent)
    }

    fn fetch_extents(&self, extents: &[ByteExtent]) -> anyhow::Result<Vec<Bytes>> {
        MmapSliceOwner::advise_willneed_extents_coalesced(
            core::slice::from_ref(&self.pack_mmap),
            extents,
        );
        extents.iter().map(|&e| self.fetch_extent(e)).collect()
    }

    #[inline]
    fn advise_sequential_centroids(&self, enable: bool) {
        let view = P3dPinnedIndexView::from_validated(self.index_bytes());
        let desc = view.header().descriptor(P3dSectionKind::State3DiArena);
        MmapSliceOwner::advise_sequential_span(
            &self.mmap,
            desc.offset as usize,
            desc.byte_len as usize,
            enable,
        );
    }

    #[inline]
    fn demote_cold_payload_pages(&self) {
        MmapSliceOwner::advise_cold_span(&self.pack_mmap, 0, self.pack_mmap.len());
    }
}
