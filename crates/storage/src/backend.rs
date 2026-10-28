//! Unified Storage Abstraction (`pvault_storage::backend`).
//!
//! Architecture & Invariants:
//! - `VaultStorage` exposes synchronous `index_bytes()`, `fetch_extent()`, and `fetch_extents()`.
//! - **Backend 1 (`LocalMmapStorage`):** Maps Monolithic `.pvault` files or Sharded `.pvault/` bundles
//!   via `memmap2::Mmap`, pins index sections via `madvise(WillNeed)`, and implements `fetch_extent`
//!   in $O(1)$ time with **zero heap allocation** using `Bytes::from_owner` wrapping an `Arc<Mmap>`
//!   slice projection.
//! - **Backend 2 (`ObjectStoreCachedStorage`):** Built on the `object_store` crate + a bounded
//!   in-memory LRU slab cache + `< 64 KB` HTTP Range Coalescing (`GetOptions { range }`), with built-in
//!   request counter instrumentation to prove 1-RTT cluster MSA retrieval.

use crate::format::{
    CACHE_LINE_ALIGN, IntegrityPolicy, PVAULT_MAGIC, PinnedIndexView, RawFooter, RawHeader,
    dom_sidecar_companion_path, pvpack_companion_path, validate_pvpack_envelope,
};
use crate::metadata::MetadataIndex;
use bytes::Bytes;
use memmap2::{Advice, Mmap};
use object_store::path::Path as ObjectPath;
use object_store::{GetOptions, GetRange, ObjectStore, ObjectStoreExt};
use pvault_core::types::{ByteExtent, SectionKind, ShardId};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Unified synchronous storage abstraction for `.pvault` v1.1 containers.
pub trait VaultStorage: Send + Sync {
    /// Zero-copy slice access to the 64-byte-aligned pinned index sections (`Sections 0..=4` + `Section 6`).
    fn index_bytes(&self) -> &[u8];

    /// Zero-copy `Bytes` projection of Section 4 (`MetadataArena`) so `MetadataIndex::from_owned_bytes`
    /// can open in `< 50 µs` without allocating or copying multi-hundred-megabyte metadata arenas.
    fn metadata_arena_bytes(&self) -> Bytes {
        let view = PinnedIndexView::from_validated(self.index_bytes());
        Bytes::copy_from_slice(view.metadata_arena())
    }

    /// Optional zero-copy `Bytes` projection of the companion `.pvpack` cold payload so `MetadataIndex` can resolve external compressed
    /// 128-sequence header pages.
    fn external_page_pack_bytes(&self) -> Option<Bytes> {
        None
    }

    /// Optional local filesystem path of the primary index file (`.pvault` or `.p3d`) when backed by
    /// `LocalMmapStorage` or `LocalP3dMmapStorage`, enabling companion sidecar path derivation (e.g. `.p3djoin`).
    fn local_index_path(&self) -> Option<&Path> {
        None
    }

    /// Optional zero-copy slice of the companion `.pdom` domain/tier sidecar when present on disk.
    fn dom_sidecar_bytes(&self) -> Option<&[u8]> {
        None
    }

    /// Returns the [`crate::metadata::index::ColdPayloadSource`] for resolving external
    /// 128-sequence compressed header pages in `Monolithic` mode.
    fn cold_payload_source(&self) -> crate::metadata::index::ColdPayloadSource {
        match self.external_page_pack_bytes() {
            Some(bytes) => crate::metadata::index::ColdPayloadSource::MappedPvpack(bytes),
            None => crate::metadata::index::ColdPayloadSource::None,
        }
    }

    /// Zero-copy slice borrow of `extent` when backed by an in-process memory map (`LocalMmapStorage`).
    /// Returns `Ok(None)` for remote/cached backends (`ObjectStoreCachedStorage`), which fall back to `fetch_extent`.
    #[inline]
    fn borrow_extent(&self, _extent: ByteExtent) -> anyhow::Result<Option<&[u8]>> {
        Ok(None)
    }

    /// Fetch a single contiguous payload extent (e.g., 1 sequence delta or 1 whole cluster MSA block).
    fn fetch_extent(&self, extent: ByteExtent) -> anyhow::Result<Bytes>;

    /// Batch-fetch multiple extents (coalesces adjacent S3 ranges within 64KB; triggers `madvise` on `mmap`).
    fn fetch_extents(&self, extents: &[ByteExtent]) -> anyhow::Result<Vec<Bytes>>;

    /// Advises the OS kernel that Section 3 (`CentroidArena` / `State3DiArena`) will be scanned
    /// sequentially (`enable = true` -> `MADV_SEQUENTIAL`) or restored to normal (`enable = false` -> `MADV_NORMAL`).
    fn advise_sequential_centroids(&self, _enable: bool) {}

    /// Demotes cold payload pages in Section 5 (`DeltaArena` / `ConformationArena`) via `MADV_COLD`
    /// after bulk multi-cluster/archive exports so one-shot payload reads do not evict hot index pages.
    fn demote_cold_payload_pages(&self) {}
}

/// 64-byte CPU cache-line block used to back `AlignedIndexBytes` so heap-buffered pinned index slices
/// in `ObjectStoreCachedStorage` always satisfy `align(64)`.
#[repr(C, align(64))]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct CacheLineBlock([u8; CACHE_LINE_ALIGN]);

const _: () = assert!(core::mem::size_of::<CacheLineBlock>() == CACHE_LINE_ALIGN);
const _: () = assert!(core::mem::align_of::<CacheLineBlock>() == CACHE_LINE_ALIGN);

/// Owns a 64-byte (`CACHE_LINE_ALIGN`) aligned byte buffer for in-memory pinned index sections.
pub struct AlignedIndexBytes {
    blocks: Vec<CacheLineBlock>,
    byte_len: usize,
}

impl AlignedIndexBytes {
    #[must_use]
    pub fn from_slice(src: &[u8]) -> Self {
        let block_count = src.len().div_ceil(CACHE_LINE_ALIGN).max(1);
        let mut blocks = vec![CacheLineBlock([0u8; CACHE_LINE_ALIGN]); block_count];
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut blocks);
        dst[..src.len()].copy_from_slice(src);
        Self {
            blocks,
            byte_len: src.len(),
        }
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        let bytes: &[u8] = bytemuck::cast_slice(&self.blocks);
        &bytes[..self.byte_len]
    }
}

/// Zero-copy owner wrapper around `Arc<Mmap>` implementing `AsRef<[u8]>` so `Bytes::from_owner`
/// can project an arbitrary byte sub-range without copying or allocating heap memory.
pub(crate) struct MmapSliceOwner {
    mmap: Arc<Mmap>,
    offset: usize,
    len: usize,
}

impl MmapSliceOwner {
    #[inline]
    pub(crate) fn slice_bytes(mmap: &Arc<Mmap>, offset: usize, len: usize) -> Bytes {
        if len == 0 {
            return Bytes::new();
        }
        Bytes::from_owner(Self {
            mmap: Arc::clone(mmap),
            offset,
            len,
        })
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit .pvault/.p3d extent offsets map directly into 64-bit virtual address space"
    )]
    pub(crate) fn fetch_validated_extent(
        mmap: &Arc<Mmap>,
        extent: ByteExtent,
    ) -> anyhow::Result<Bytes> {
        if extent.len == 0 {
            return Ok(Bytes::new());
        }
        let offset = extent.offset as usize;
        let len = extent.len as usize;
        if offset.saturating_add(len) > mmap.len() {
            anyhow::bail!(
                "Extent ({offset}..{}) out of bounds for shard {:?} (len {})",
                offset + len,
                extent.shard,
                mmap.len()
            );
        }
        Ok(Self::slice_bytes(mmap, offset, len))
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit .pvault/.p3d extent offsets map directly into 64-bit virtual address space"
    )]
    pub(crate) fn advise_willneed_extent(mmap: &Arc<Mmap>, extent: ByteExtent) {
        if extent.len > 0 {
            let off = extent.offset as usize;
            let len = extent.len as usize;
            if off.saturating_add(len) <= mmap.len() {
                let _ = mmap.advise_range(Advice::WillNeed, off, len);
            }
        }
    }

    /// Maximum gap (`16 KiB` = 4 pages) across which adjacent `ByteExtent`s are merged into a
    /// single `madvise(MADV_WILLNEED)` syscall to amortize `mm->mmap_lock` contention.
    const WILLNEED_COALESCE_GAP_BYTES: u64 = 16 * 1024;

    /// Coalesces overlapping or nearby (`<= 16 KiB` gap) extents per shard and issues merged
    /// `MADV_WILLNEED` syscalls.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit .pvault/.p3d extent offsets map directly into 64-bit virtual address space"
    )]
    pub(crate) fn advise_willneed_extents_coalesced(shards: &[Arc<Mmap>], extents: &[ByteExtent]) {
        if extents.is_empty() {
            return;
        }
        if extents.len() == 1 {
            let ext = extents[0];
            if let Some(mmap) = shards.get(ext.shard.get() as usize) {
                Self::advise_willneed_extent(mmap, ext);
            }
            return;
        }

        let is_sorted = extents
            .windows(2)
            .all(|w| (w[0].shard.get(), w[0].offset) <= (w[1].shard.get(), w[1].offset));
        let sorted_owned: Vec<ByteExtent>;
        let ordered: &[ByteExtent] = if is_sorted {
            extents
        } else {
            let mut v = extents.to_vec();
            v.sort_unstable_by_key(|e| (e.shard.get(), e.offset));
            sorted_owned = v;
            &sorted_owned
        };

        let mut i = 0usize;
        while i < ordered.len() {
            let first = ordered[i];
            if first.len == 0 {
                i += 1;
                continue;
            }
            let shard_id = first.shard;
            let span_start = first.offset;
            let mut span_end = span_start.saturating_add(u64::from(first.len));
            i += 1;
            while i < ordered.len() {
                let next = ordered[i];
                if next.shard != shard_id {
                    break;
                }
                if next.len == 0 {
                    i += 1;
                    continue;
                }
                if next.offset <= span_end.saturating_add(Self::WILLNEED_COALESCE_GAP_BYTES) {
                    let next_end = next.offset.saturating_add(u64::from(next.len));
                    if next_end > span_end {
                        span_end = next_end;
                    }
                    i += 1;
                } else {
                    break;
                }
            }
            if let Some(mmap) = shards.get(shard_id.get() as usize) {
                let off = span_start as usize;
                let len = (span_end - span_start) as usize;
                if len > 0 && off.saturating_add(len) <= mmap.len() {
                    let _ = mmap.advise_range(Advice::WillNeed, off, len);
                }
            }
        }
    }

    /// Minimum byte span (`2 MiB`) eligible for `MADV_HUGEPAGE` 2 MiB PMD promotion.
    pub(crate) const MIN_HUGEPAGE_SPAN_BYTES: usize = 2 * 1024 * 1024;

    /// Advises the kernel that `[offset..offset + len)` is accessed randomly (`MADV_RANDOM`),
    /// disabling the 32-page (`128 KiB`) speculative readahead window.
    #[inline]
    pub(crate) fn advise_random_span(mmap: &Mmap, offset: usize, len: usize) {
        if len > 0 && offset.saturating_add(len) <= mmap.len() {
            let _ = mmap.advise_range(Advice::Random, offset, len);
        }
    }

    /// Advises the kernel that `[offset..offset + len)` is a hot contiguous index array eligible
    /// for 2 MiB Transparent Huge Pages (`MADV_HUGEPAGE`) when `len >= 2 MiB`.
    #[inline]
    pub(crate) fn advise_hugepage_span(mmap: &Mmap, offset: usize, len: usize) {
        #[cfg(target_os = "linux")]
        if len >= Self::MIN_HUGEPAGE_SPAN_BYTES && offset.saturating_add(len) <= mmap.len() {
            let _ = mmap.advise_range(Advice::HugePage, offset, len);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (mmap, offset, len);
    }

    /// Advises the kernel that `[offset..offset + len)` will be scanned sequentially (`MADV_SEQUENTIAL`)
    /// or restored to normal (`MADV_NORMAL`).
    #[inline]
    pub(crate) fn advise_sequential_span(mmap: &Mmap, offset: usize, len: usize, enable: bool) {
        if len > 0 && offset.saturating_add(len) <= mmap.len() {
            let advice = if enable {
                Advice::Sequential
            } else {
                Advice::Normal
            };
            let _ = mmap.advise_range(advice, offset, len);
        }
    }

    /// Advises the Linux kernel to demote `[offset..offset + len)` to the inactive LRU list
    /// via `MADV_COLD` without evicting pages unless memory pressure arises.
    #[inline]
    pub(crate) fn advise_cold_span(mmap: &Mmap, offset: usize, len: usize) {
        #[cfg(target_os = "linux")]
        if len > 0 && offset.saturating_add(len) <= mmap.len() {
            const PAGE_BYTES: usize = 4096;
            let base_addr = mmap.as_ptr() as usize + offset;
            let misalign = base_addr & (PAGE_BYTES - 1);
            let aligned_ptr = (base_addr - misalign) as *mut core::ffi::c_void;
            let aligned_len = len.saturating_add(misalign);
            #[expect(
                unsafe_code,
                reason = "MADV_COLD is a non-destructive page-cache LRU demotion hint over validated Mmap bounds"
            )]
            // SAFETY: `aligned_ptr..aligned_ptr + aligned_len` lies within the page-aligned `Mmap` allocation,
            // and `LinuxCold` (`MADV_COLD`) is a non-destructive kernel LRU aging hint.
            let _ = unsafe {
                rustix::mm::madvise(aligned_ptr, aligned_len, rustix::mm::Advice::LinuxCold)
            };
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (mmap, offset, len);
    }
}

impl AsRef<[u8]> for MmapSliceOwner {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.mmap[self.offset..self.offset + self.len]
    }
}

/// Backend 1: Linux native `mmap` storage supporting both Monolithic `.pvault` + `.pvpack` pairs
/// and Sharded `.pvault/` local directories.
pub struct LocalMmapStorage {
    index_path: std::path::PathBuf,
    index_mmap: Arc<Mmap>,
    index_byte_len: usize,
    /// In Monolithic mode, `delta_shards[0]` maps the companion `<stem>.pvpack` cold payload file.
    /// In Sharded mode, `delta_shards[s]` maps `deltas/shard_{s:04}.pack`.
    delta_shards: Vec<Arc<Mmap>>,
    external_page_pack: Option<Arc<Mmap>>,
    dom_sidecar_mmap: Option<Arc<Mmap>>,
}

/// Maximum byte span pre-warmed via `MADV_WILLNEED` during `LocalMmapStorage::open` and `LocalP3dMmapStorage::open`.
/// Pre-warms 100% of `Sections 0..=3` for `Pfam-A.{seed, rp15, rp35}` (`19..281 MiB`) while preventing
/// multi-tens-of-gigabytes vaults (`uniref30_2302` at `12.16 GiB` `Sections 0..=3`) from triggering a
/// startup `NVMe` readahead/eviction storm inside bounded Kubernetes cgroups.
pub(crate) const MAX_STARTUP_WILLNEED_BYTES: usize = 512 * 1024 * 1024;

#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit .pvault section offsets map directly into 64-bit virtual address space"
)]
impl LocalMmapStorage {
    /// Opens a Monolithic `.pvault` (or directory containing `core.p1d`) and its companion `.pvpack` using `mmap`.
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let resolved = if path.is_dir() && path.join("core.p1d").is_file() {
            path.join("core.p1d")
        } else {
            path.to_path_buf()
        };
        Self::open_monolithic(&resolved)
    }

    /// Applies section-aware `MADV_HUGEPAGE` and `MADV_RANDOM` hints across `.pvault` index sections.
    fn apply_index_section_madvise(mmap: &Arc<Mmap>, view: &PinnedIndexView<'_>) {
        let header = view.header();
        for kind in [
            SectionKind::ClusterDir,
            SectionKind::SeqDir,
            SectionKind::CentroidArena,
            SectionKind::SyncmerIndex,
            SectionKind::BiophysIndex,
        ] {
            let desc = header.descriptor(kind);
            MmapSliceOwner::advise_hugepage_span(
                mmap,
                desc.offset as usize,
                desc.byte_len as usize,
            );
        }

        let meta_desc = header.descriptor(SectionKind::MetadataArena);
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

    fn open_monolithic(file_path: &Path) -> anyhow::Result<Self> {
        let file = File::open(file_path)?;
        #[expect(
            unsafe_code,
            reason = "Mmap::map over immutable monolithic .pvault snapshot"
        )]
        // SAFETY: `.pvault` files are immutable analytical snapshots written atomically via rename.
        let mmap = unsafe { Mmap::map(&file)? };

        if mmap.len() < 64 {
            anyhow::bail!("Monolithic .pvault file too small (< 64B footer)");
        }
        let footer_start = mmap.len() - 64;
        let footer: RawFooter = *bytemuck::try_from_bytes(&mmap[footer_start..])
            .map_err(|e| anyhow::anyhow!("Invalid tail footer: {e}"))?;
        if footer.magic != PVAULT_MAGIC {
            anyhow::bail!("Monolithic tail footer magic mismatch");
        }
        let expected_footer_crc = crc32c::crc32c(&mmap[footer_start..footer_start + 44]);
        if footer.footer_crc32c != expected_footer_crc {
            anyhow::bail!("Monolithic tail footer CRC32C mismatch");
        }

        let index_byte_len = footer.index_total_bytes as usize;
        if index_byte_len > footer_start {
            anyhow::bail!("Footer index_total_bytes exceeds file size");
        }

        let arc_mmap = Arc::new(mmap);

        // Validate header & footer CRC32C and section alignment/bounds in O(1) time
        let view = PinnedIndexView::parse_and_validate(
            &arc_mmap[..index_byte_len],
            IntegrityPolicy::HeaderOnlyFastOpen,
        )?;
        Self::apply_index_section_madvise(&arc_mmap, &view);

        let pack_path = pvpack_companion_path(file_path);
        let pack_file = File::open(&pack_path).map_err(|e| {
            anyhow::anyhow!(
                "Failed to open companion cold payload {} for {}: {e}",
                pack_path.display(),
                file_path.display()
            )
        })?;
        #[expect(
            unsafe_code,
            reason = "Mmap::map over immutable companion .pvpack cold payload"
        )]
        // SAFETY: `.pvpack` companion files are immutable analytical snapshots written atomically via rename.
        let pack_mmap = Arc::new(unsafe { Mmap::map(&pack_file)? });
        let expected_payload_crc = view.header().descriptor(SectionKind::DeltaArena).crc32c;
        let expected_bio_digest = view
            .provenance_view()
            .and_then(|v| v.biological_content_digest)
            .map(pvault_core::types::BiologicalContentDigest::to_bytes);
        validate_pvpack_envelope(
            &pack_mmap,
            footer.header_crc32c,
            expected_payload_crc,
            footer.num_seqs,
            footer.num_clusters,
            expected_bio_digest,
        )?;
        MmapSliceOwner::advise_random_span(&pack_mmap, 0, pack_mmap.len());

        let hot_dir_bytes = view.header().descriptor(SectionKind::MetadataArena).offset as usize;
        let willneed_len = hot_dir_bytes
            .min(index_byte_len)
            .min(MAX_STARTUP_WILLNEED_BYTES);
        let _ = arc_mmap.advise_range(Advice::WillNeed, 0, willneed_len);

        let dom_path = dom_sidecar_companion_path(file_path);
        let dom_sidecar_mmap = if dom_path.is_file() {
            let dom_file = File::open(&dom_path)?;
            #[expect(
                unsafe_code,
                reason = "Mmap::map over immutable companion .pdom sidecar"
            )]
            // SAFETY: `.pdom` companion sidecars are immutable analytical snapshots written atomically via rename.
            let m = Arc::new(unsafe { Mmap::map(&dom_file)? });
            let _ = crate::format::DomainSidecarView::parse_and_validate(
                &m,
                view.header(),
                IntegrityPolicy::HeaderOnlyFastOpen,
            )?;
            Some(m)
        } else {
            None
        };

        Ok(Self {
            index_path: file_path.to_path_buf(),
            index_mmap: Arc::clone(&arc_mmap),
            index_byte_len,
            delta_shards: vec![Arc::clone(&pack_mmap)],
            external_page_pack: Some(pack_mmap),
            dom_sidecar_mmap,
        })
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit .pvault section and shard offsets map directly into 64-bit virtual address space"
)]
impl VaultStorage for LocalMmapStorage {
    #[inline]
    fn index_bytes(&self) -> &[u8] {
        &self.index_mmap[..self.index_byte_len]
    }

    #[inline]
    fn local_index_path(&self) -> Option<&Path> {
        Some(&self.index_path)
    }

    #[inline]
    fn dom_sidecar_bytes(&self) -> Option<&[u8]> {
        self.dom_sidecar_mmap.as_deref().map(Mmap::as_ref)
    }

    #[inline]
    fn metadata_arena_bytes(&self) -> Bytes {
        let view = PinnedIndexView::from_validated(self.index_bytes());
        let desc = view.header().descriptor(SectionKind::MetadataArena);
        let offset = desc.offset as usize;
        let len = desc.byte_len as usize;
        if len == 0 || offset.saturating_add(len) > self.index_byte_len {
            return Bytes::new();
        }
        MmapSliceOwner::slice_bytes(&self.index_mmap, offset, len)
    }

    #[inline]
    fn external_page_pack_bytes(&self) -> Option<Bytes> {
        self.external_page_pack
            .as_ref()
            .map(|m| MmapSliceOwner::slice_bytes(m, 0, m.len()))
    }

    #[inline]
    fn borrow_extent(&self, extent: ByteExtent) -> anyhow::Result<Option<&[u8]>> {
        if extent.len == 0 {
            return Ok(Some(&[]));
        }
        let shard_idx = extent.shard.get() as usize;
        let mmap = self
            .delta_shards
            .get(shard_idx)
            .ok_or_else(|| anyhow::anyhow!("Delta shard {shard_idx} not found"))?;
        let offset = extent.offset as usize;
        let len = extent.len as usize;
        let slice = mmap
            .get(offset..offset.saturating_add(len))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Extent ({offset}..{}) out of bounds for shard {:?} (len {})",
                    offset + len,
                    extent.shard,
                    mmap.len()
                )
            })?;
        Ok(Some(slice))
    }

    #[inline]
    fn fetch_extent(&self, extent: ByteExtent) -> anyhow::Result<Bytes> {
        if extent.len == 0 {
            return Ok(Bytes::new());
        }
        let shard_idx = extent.shard.get() as usize;
        let mmap = self
            .delta_shards
            .get(shard_idx)
            .ok_or_else(|| anyhow::anyhow!("Delta shard {shard_idx} not found"))?;
        MmapSliceOwner::fetch_validated_extent(mmap, extent)
    }

    fn fetch_extents(&self, extents: &[ByteExtent]) -> anyhow::Result<Vec<Bytes>> {
        // Trigger coalesced kernel readahead (`MADV_WILLNEED`) across all target extents before returning views
        MmapSliceOwner::advise_willneed_extents_coalesced(&self.delta_shards, extents);
        extents.iter().map(|&e| self.fetch_extent(e)).collect()
    }

    #[inline]
    fn advise_sequential_centroids(&self, enable: bool) {
        let view = PinnedIndexView::from_validated(self.index_bytes());
        let desc = view.header().descriptor(SectionKind::CentroidArena);
        MmapSliceOwner::advise_sequential_span(
            &self.index_mmap,
            desc.offset as usize,
            view.centroid_aa_arena().len(),
            enable,
        );
    }

    #[inline]
    fn demote_cold_payload_pages(&self) {
        for shard in &self.delta_shards {
            MmapSliceOwner::advise_cold_span(shard, 0, shard.len());
        }
    }
}

/// Bounded in-memory LRU slab cache for `ObjectStoreCachedStorage`, keyed directly by `ByteExtent`.
struct BoundedExtentCache {
    max_bytes: usize,
    current_bytes: usize,
    map: HashMap<ByteExtent, Bytes>,
    order: VecDeque<ByteExtent>,
}

impl BoundedExtentCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            current_bytes: 0,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&self, key: &ByteExtent) -> Option<Bytes> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: ByteExtent, val: Bytes) {
        if val.len() > self.max_bytes || self.max_bytes == 0 {
            return;
        }
        if self.map.contains_key(&key) {
            return;
        }
        while self.current_bytes + val.len() > self.max_bytes {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.map.remove(&oldest) {
                self.current_bytes = self.current_bytes.saturating_sub(removed.len());
            }
        }
        self.current_bytes += val.len();
        self.order.push_back(key);
        self.map.insert(key, val);
    }
}

struct ObjectStoreExtentPool {
    store: Arc<dyn ObjectStore>,
    prefix: String,
    is_monolithic: bool,
    cache: Mutex<BoundedExtentCache>,
    range_get_counter: AtomicUsize,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit ObjectStore Range offsets map directly into 64-bit host slice indices"
)]
impl ObjectStoreExtentPool {
    fn delta_object_path(&self, shard_id: u16) -> ObjectPath {
        if self.is_monolithic {
            let pack_prefix = if let Some(stem) = self.prefix.strip_suffix(".pvault") {
                format!("{stem}.pvpack")
            } else {
                format!("{}.pvpack", self.prefix)
            };
            ObjectPath::from(pack_prefix)
        } else if self.prefix.is_empty() {
            ObjectPath::from(format!("deltas/shard_{shard_id:04}.pack"))
        } else {
            ObjectPath::from(format!("{}/deltas/shard_{shard_id:04}.pack", self.prefix))
        }
    }

    fn fetch_raw_range(&self, shard_id: u16, start: u64, end: u64) -> anyhow::Result<Bytes> {
        let obj_path = self.delta_object_path(shard_id);
        self.range_get_counter.fetch_add(1, Ordering::SeqCst);
        let store = Arc::clone(&self.store);
        let bytes = run_async(async {
            let opts = GetOptions {
                range: Some(GetRange::Bounded(start..end)),
                ..Default::default()
            };
            store.get_opts(&obj_path, opts).await?.bytes().await
        })?;
        let expected_len = (end - start) as usize;
        if bytes.len() != expected_len {
            anyhow::bail!(
                "Short Range GET on {obj_path}: expected {expected_len} bytes, got {}",
                bytes.len()
            );
        }
        Ok(bytes)
    }

    fn fetch_extent(&self, extent: ByteExtent) -> anyhow::Result<Bytes> {
        if extent.len == 0 {
            return Ok(Bytes::new());
        }
        if let Some(cached) = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&extent)
        {
            return Ok(cached);
        }
        let bytes = self.fetch_raw_range(
            extent.shard.get(),
            extent.offset,
            extent.offset + u64::from(extent.len),
        )?;
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(extent, bytes.clone());
        Ok(bytes)
    }
}

/// Backend 2: S3 / `MinIO` / GCS / HTTP `ObjectStore` backend with 64-byte-aligned local manifest
/// pinning (`AlignedIndexBytes`), `< 64 KB` HTTP Range Coalescing, bounded LRU block caching,
/// and instrumented HTTP Range GET counters.
pub struct ObjectStoreCachedStorage {
    pool: Arc<ObjectStoreExtentPool>,
    index_bytes: AlignedIndexBytes,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit ObjectStore Range offsets map directly into 64-bit host slice indices"
)]
impl ObjectStoreCachedStorage {
    pub const COALESCE_GAP_BYTES: u64 = 64 * 1024; // 64 KB
    pub const DEFAULT_CACHE_BYTES: usize = 256 * 1024 * 1024; // 256 MB

    /// Opens a `.pvault` bundle or monolithic object from an `ObjectStore` at `prefix`.
    pub fn open(
        store: Arc<dyn ObjectStore>,
        prefix: &str,
        cache_capacity_bytes: usize,
    ) -> anyhow::Result<Self> {
        let clean_prefix = prefix.trim_matches('/').to_string();

        // Try loading `_manifest.idx` (Sharded mode) first; fall back to monolithic object
        let manifest_path = if clean_prefix.is_empty() {
            ObjectPath::from("_manifest.idx")
        } else {
            ObjectPath::from(format!("{clean_prefix}/_manifest.idx"))
        };

        let (raw_index_bytes, is_monolithic) = if let Ok(bytes) =
            run_async(async { store.get(&manifest_path).await?.bytes().await })
        {
            (AlignedIndexBytes::from_slice(&bytes), false)
        } else {
            // Monolithic mode: fetch Section 0 Header first to read total index bytes, then fetch index
            let obj_path = ObjectPath::from(clean_prefix.as_str());
            let header_len = core::mem::size_of::<RawHeader>() as u64;
            let header_bytes = run_async(async {
                let opts = GetOptions {
                    range: Some(GetRange::Bounded(0..header_len)),
                    ..Default::default()
                };
                store.get_opts(&obj_path, opts).await?.bytes().await
            })?;
            let aligned_hdr = AlignedIndexBytes::from_slice(&header_bytes);
            let header: &RawHeader = bytemuck::try_from_bytes(aligned_hdr.as_slice())
                .map_err(|e| anyhow::anyhow!("Invalid monolithic header on ObjectStore: {e}"))?;
            let biophys_desc = header.descriptor(SectionKind::BiophysIndex);
            let index_end = crate::format::align_up(
                (biophys_desc.offset + biophys_desc.byte_len) as usize,
                crate::format::PAGE_ALIGN,
            ) as u64;
            let idx_bytes = run_async(async {
                let opts = GetOptions {
                    range: Some(GetRange::Bounded(0..index_end)),
                    ..Default::default()
                };
                store.get_opts(&obj_path, opts).await?.bytes().await
            })?;
            (AlignedIndexBytes::from_slice(&idx_bytes), true)
        };

        // Validate pinned index sections & CRC32C over the 64-byte-aligned buffer
        let _ = PinnedIndexView::parse_and_validate(
            raw_index_bytes.as_slice(),
            IntegrityPolicy::VerifyAllCrc32c,
        )?;

        Ok(Self {
            pool: Arc::new(ObjectStoreExtentPool {
                store,
                prefix: clean_prefix,
                is_monolithic,
                cache: Mutex::new(BoundedExtentCache::new(cache_capacity_bytes)),
                range_get_counter: AtomicUsize::new(0),
            }),
            index_bytes: raw_index_bytes,
        })
    }

    /// Returns the total number of HTTP `Range` GET requests issued to the underlying `ObjectStore`.
    #[inline]
    #[must_use]
    pub fn range_get_count(&self) -> usize {
        self.pool.range_get_counter.load(Ordering::SeqCst)
    }

    /// Resets the instrumented HTTP `Range` GET counter to 0 (used in 1-RTT verification tests).
    #[inline]
    pub fn reset_range_get_count(&self) {
        self.pool.range_get_counter.store(0, Ordering::SeqCst);
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit coalesced Range offsets map directly into 64-bit host slice indices"
)]
impl VaultStorage for ObjectStoreCachedStorage {
    #[inline]
    fn index_bytes(&self) -> &[u8] {
        self.index_bytes.as_slice()
    }

    #[inline]
    fn cold_payload_source(&self) -> crate::metadata::index::ColdPayloadSource {
        if self.pool.is_monolithic {
            let pool = Arc::clone(&self.pool);
            crate::metadata::index::ColdPayloadSource::RemoteExtentFetcher(Arc::new(move |ext| {
                pool.fetch_extent(ext)
            }))
        } else {
            crate::metadata::index::ColdPayloadSource::None
        }
    }

    fn fetch_extent(&self, extent: ByteExtent) -> anyhow::Result<Bytes> {
        self.pool.fetch_extent(extent)
    }

    fn fetch_extents(&self, extents: &[ByteExtent]) -> anyhow::Result<Vec<Bytes>> {
        if extents.is_empty() {
            return Ok(Vec::new());
        }

        let mut results: Vec<Option<Bytes>> = vec![None; extents.len()];
        let mut missing: Vec<(usize, ByteExtent)> = Vec::new();

        {
            let cache = self
                .pool
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (i, &ext) in extents.iter().enumerate() {
                if ext.len == 0 {
                    results[i] = Some(Bytes::new());
                    continue;
                }
                if let Some(hit) = cache.get(&ext) {
                    results[i] = Some(hit);
                } else {
                    missing.push((i, ext));
                }
            }
        }

        if missing.is_empty() {
            return Ok(results.into_iter().map(Option::unwrap_or_default).collect());
        }

        // Sort missing extents by `(shard, offset)` and coalesce any separated by `< 64 KB`
        missing.sort_unstable_by_key(|&(_, ext)| (ext.shard.get(), ext.offset));

        let mut group_start = 0usize;
        while group_start < missing.len() {
            let shard_id = missing[group_start].1.shard;
            let raw_shard = shard_id.get();
            let span_start = missing[group_start].1.offset;
            let mut span_end = span_start + u64::from(missing[group_start].1.len);
            let mut group_end = group_start + 1;

            while group_end < missing.len() {
                let next_ext = missing[group_end].1;
                if next_ext.shard != shard_id {
                    break;
                }
                if next_ext.offset <= span_end + Self::COALESCE_GAP_BYTES {
                    let next_end = next_ext.offset + u64::from(next_ext.len);
                    if next_end > span_end {
                        span_end = next_end;
                    }
                    group_end += 1;
                } else {
                    break;
                }
            }

            // Issue a single coalesced HTTP Range GET covering `span_start..span_end`
            let coalesced_bytes = self.pool.fetch_raw_range(raw_shard, span_start, span_end)?;

            let mut cache = self
                .pool
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for &(orig_idx, ext) in &missing[group_start..group_end] {
                let rel_start = (ext.offset - span_start) as usize;
                let rel_end = rel_start + (ext.len as usize);
                let slice_bytes = coalesced_bytes.slice(rel_start..rel_end);
                if let Some(s) = ShardId::new(raw_shard) {
                    cache.insert(ByteExtent::new(s, ext.offset, ext.len), slice_bytes.clone());
                }
                results[orig_idx] = Some(slice_bytes);
            }

            group_start = group_end;
        }

        Ok(results.into_iter().map(Option::unwrap_or_default).collect())
    }
}

/// Bridges async `object_store` operations for synchronous `VaultStorage` callers, whether called
/// from outside a Tokio runtime or from inside a multi-threaded Tokio runtime.
fn run_async<T, E, F>(fut: F) -> anyhow::Result<T>
where
    F: std::future::Future<Output = Result<T, E>>,
    E: std::error::Error + Send + Sync + 'static,
{
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        Ok(tokio::task::block_in_place(|| handle.block_on(fut))?)
    } else {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        Ok(rt.block_on(fut)?)
    }
}
