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
    BiophysSchemaPolicy, CACHE_LINE_ALIGN, IntegrityPolicy, PVAULT_MAGIC, PinnedIndexView,
    RAW_FOOTER_CRC_BYTES, RawFooter, RawHeader, dom_sidecar_companion_path, pvpack_companion_path,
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

/// Explicit kernel page-cache readahead hint for cold-pack (`.p3d.pack` / `.pvpack`) streaming
/// transitions during `merge-3d` (`INV-P3D-SEQUENTIAL-PACK-IO`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AccessPatternHint {
    /// Promote the cold pack mapping to `MADV_SEQUENTIAL` (aggressive speculative readahead + drop-behind)
    /// for the duration of a full-pack streaming pass.
    Sequential,
    /// Restore the cold pack mapping to `MADV_RANDOM` (zero speculative readahead) after streaming finishes.
    RestoreRandom,
}

/// Unified synchronous storage abstraction for `.pvault` v1.1 containers.
pub trait VaultStorage: Send + Sync {
    /// Zero-copy slice access to the 64-byte-aligned pinned index sections (`Sections 0..=4` + `Section 6`).
    fn index_bytes(&self) -> &[u8];

    /// Zero-copy `Bytes` projection of Section 4 (`MetadataArena`) so `MetadataIndex::from_owned_bytes`
    /// can open in `< 50 µs` without allocating or copying multi-hundred-megabyte metadata arenas.
    fn metadata_arena_bytes(&self) -> Bytes;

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

    /// Issues a sorted, page-coalesced asynchronous `MADV_WILLNEED` prefetch burst across
    /// cold `.pvpack` payload extents (`INV-PHASE2-PREFETCH-AND-PROJECTION`).
    fn advise_willneed_extents(&self, _extents: &[ByteExtent]) {}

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
#[derive(Clone)]
pub struct AlignedIndexBytes {
    blocks: Arc<[CacheLineBlock]>,
    byte_len: usize,
}

struct AlignedIndexSliceOwner {
    blocks: Arc<[CacheLineBlock]>,
    offset: usize,
    len: usize,
}

impl AsRef<[u8]> for AlignedIndexSliceOwner {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        let bytes: &[u8] = bytemuck::cast_slice(&self.blocks);
        &bytes[self.offset..self.offset + self.len]
    }
}

impl AlignedIndexBytes {
    #[must_use]
    pub fn from_slice(src: &[u8]) -> Self {
        let block_count = src.len().div_ceil(CACHE_LINE_ALIGN).max(1);
        let mut blocks = vec![CacheLineBlock([0u8; CACHE_LINE_ALIGN]); block_count];
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut blocks);
        dst[..src.len()].copy_from_slice(src);
        Self {
            blocks: Arc::from(blocks),
            byte_len: src.len(),
        }
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        let bytes: &[u8] = bytemuck::cast_slice(&self.blocks);
        &bytes[..self.byte_len]
    }

    /// Projects a sub-range `[offset..offset + len]` as a zero-copy [`Bytes`] view backed by `self.blocks`.
    #[inline]
    #[must_use]
    pub fn slice_bytes(&self, offset: usize, len: usize) -> Bytes {
        if len == 0
            || offset
                .checked_add(len)
                .is_none_or(|end| end > self.byte_len)
        {
            return Bytes::new();
        }
        Bytes::from_owner(AlignedIndexSliceOwner {
            blocks: Arc::clone(&self.blocks),
            offset,
            len,
        })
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

    /// OS virtual memory base page size (`4096 B`) used for page-safe interior `MADV_DONTNEED`
    /// eviction on cold-pack streaming (`INV-P3D-SEQUENTIAL-PACK-IO`).
    pub(crate) const PAGE_ALIGN_BYTES: usize = 4096;

    /// Computes the page-aligned interior byte range `(page_start, page_len)` within `[abs_start..abs_end)`
    /// by rounding `abs_start` up to `4096 B` and `abs_end` down to `4096 B`.
    ///
    /// Used strictly by `advise_dontneed_interior_page_safe` so partial cold-pack eviction windows
    /// never drop an unaligned neighbor page. Returns `None` if `[abs_start..abs_end)` does not
    /// contain at least one complete 4 KiB page (`page_start >= page_end`).
    #[inline]
    #[must_use]
    pub(crate) const fn page_safe_interior_range(
        abs_start: usize,
        abs_end: usize,
    ) -> Option<(usize, usize)> {
        let page_mask = Self::PAGE_ALIGN_BYTES - 1;
        let page_start = abs_start.saturating_add(page_mask) & !page_mask;
        let page_end = abs_end & !page_mask;
        if page_start < page_end {
            Some((page_start, page_end - page_start))
        } else {
            None
        }
    }

    /// Advises the kernel that `[offset..offset + len)` is accessed randomly (`MADV_RANDOM`),
    /// disabling the speculative readahead window on cold pack files (`.pvpack`, `.p3d.pack`).
    #[inline]
    pub(crate) fn advise_random_span(mmap: &Mmap, offset: usize, len: usize) {
        if len > 0 && offset.saturating_add(len) <= mmap.len() {
            let _ = mmap.advise_range(Advice::Random, offset, len);
        }
    }

    /// Applies a whole-file [`AccessPatternHint`] (`MADV_SEQUENTIAL` or `MADV_RANDOM`) across
    /// `(0, mmap.len())` on a cold-pack mapping (`.p3d.pack` / `.pvpack`), preserving a single
    /// contiguous VMA even when the file length is 64-byte rather than 4 KiB page-aligned
    /// (`INV-P3D-SEQUENTIAL-PACK-IO`, `INV-MADVISE-2TIER-WHOLE-FILE-THP-1`).
    #[inline]
    pub(crate) fn advise_whole_file_access_pattern(mmap: &Mmap, hint: AccessPatternHint) {
        if !mmap.is_empty() {
            let advice = match hint {
                AccessPatternHint::Sequential => Advice::Sequential,
                AccessPatternHint::RestoreRandom => Advice::Random,
            };
            let _ = mmap.advise_range(advice, 0, mmap.len());
        }
    }

    /// Issues `MADV_WILLNEED` for `[offset..offset + len)` up to the remaining `*budget_rem` bytes,
    /// decrementing `*budget_rem` by the prefetched byte length (`INV-MADVISE-STARTUP-BUDGET-3`).
    #[inline]
    pub(crate) fn advise_willneed_with_budget(
        mmap: &Mmap,
        offset: usize,
        len: usize,
        budget_rem: &mut usize,
    ) {
        if len == 0 || *budget_rem == 0 || offset >= mmap.len() {
            return;
        }
        let avail = mmap.len().saturating_sub(offset);
        let clamped_len = len.min(avail).min(*budget_rem);
        if clamped_len > 0 {
            let _ = mmap.advise_range(Advice::WillNeed, offset, clamped_len);
            *budget_rem -= clamped_len;
        }
    }

    /// Advises the kernel that `[offset..offset + len)` is a hot contiguous index or sidecar
    /// mapping eligible for 2 MiB Transparent Huge Pages (`MADV_HUGEPAGE`) when `len >= 2 MiB`
    /// (`INV-MADVISE-2TIER-WHOLE-FILE-THP-1`).
    #[inline]
    pub(crate) fn advise_hugepage_span(mmap: &Mmap, offset: usize, len: usize) {
        #[cfg(target_os = "linux")]
        if len >= Self::MIN_HUGEPAGE_SPAN_BYTES && offset.saturating_add(len) <= mmap.len() {
            let _ = mmap.advise_range(Advice::HugePage, offset, len);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (mmap, offset, len);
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

    /// Evicts page-aligned interior pages within `[abs_start..abs_end)` of a read-only `Mmap`
    /// via `MADV_DONTNEED` (`INV-P3D-SEQUENTIAL-PACK-IO`).
    #[inline]
    pub(crate) fn advise_dontneed_interior_page_safe(
        mmap: &Mmap,
        abs_start: usize,
        abs_end: usize,
    ) {
        #[cfg(target_os = "linux")]
        if let Some((page_start, page_len)) =
            Self::page_safe_interior_range(abs_start, abs_end.min(mmap.len()))
            && page_start.saturating_add(page_len) <= mmap.len()
        {
            let ptr = (mmap.as_ptr() as usize + page_start) as *mut core::ffi::c_void;
            #[expect(
                unsafe_code,
                reason = "MADV_DONTNEED over read-only file-backed Mmap simply drops clean page-cache PTEs; subsequent accesses re-fault from the backing file"
            )]
            // SAFETY: `mmap` is a read-only file-backed `Mmap` (`MAP_PRIVATE` / `PROT_READ`),
            // and `page_start..page_start + page_len` is 4 KiB page-aligned within `mmap`.
            let _ = unsafe { rustix::mm::madvise(ptr, page_len, rustix::mm::Advice::DontNeed) };
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (mmap, abs_start, abs_end);
    }
}

impl AsRef<[u8]> for MmapSliceOwner {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.mmap[self.offset..self.offset + self.len]
    }
}

/// Advises the OS kernel that `[offset..offset + len)` inside `mmap` is a hot contiguous lookup
/// table eligible for 2 MiB Transparent Huge Pages (`MADV_HUGEPAGE`) when `len >= 2 MiB`
/// (`INV-SIDECAR-THP-TLB-1`).
#[inline]
pub fn advise_hugepage_mmap_span(mmap: &Mmap, offset: usize, len: usize) {
    MmapSliceOwner::advise_hugepage_span(mmap, offset, len);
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
/// Pre-warms compact lookup directories across `Pfam-A` and `UniRef30`/`ColabFold` while preventing
/// multi-tens-of-gigabytes random-access payload arenas from triggering a startup `NVMe` readahead/eviction
/// storm inside bounded Kubernetes cgroups (`INV-MADVISE-STARTUP-BUDGET-3`).
pub(crate) const MAX_STARTUP_WILLNEED_BYTES: usize = 512 * 1024 * 1024;

#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit .pvault section offsets map directly into 64-bit virtual address space"
)]
impl LocalMmapStorage {
    /// Opens a Monolithic `.pvault` (or directory containing `core.p1d`) and its companion `.pvpack` using `mmap`.
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        Self::open_with_biophys_policy(path, BiophysSchemaPolicy::Strict, true)
    }

    /// Opens a Monolithic `.pvault` and its companion `.pvpack` using `mmap` without attaching
    /// any companion `.pdom` sidecar (used by `upgrade_pdom_sidecar_atomic` when upgrading or
    /// refreshing a `PVDOM23` `.pdom` sidecar).
    pub fn open_without_dom_sidecar(path: &Path) -> anyhow::Result<Self> {
        Self::open_with_biophys_policy(path, BiophysSchemaPolicy::Strict, false)
    }

    /// Opens an input `.p3d.p1d` (or `.pvault`) for zero-redecode `merge-3d` schema migration,
    /// tolerating a stale `Section 6 (SoaBiophysIndex)` layout while keeping all header, footer,
    /// `.pvpack` envelope, and Sections 1–5 validations strict.
    pub fn open_for_merge(path: &Path) -> anyhow::Result<Self> {
        Self::open_with_biophys_policy(path, BiophysSchemaPolicy::IgnoreMismatchForMerge, true)
    }

    fn open_with_biophys_policy(
        path: &Path,
        biophys_policy: BiophysSchemaPolicy,
        attach_dom_sidecar: bool,
    ) -> anyhow::Result<Self> {
        let resolved = if path.is_dir() && path.join("core.p1d").is_file() {
            path.join("core.p1d")
        } else {
            path.to_path_buf()
        };
        Self::open_monolithic(&resolved, biophys_policy, attach_dom_sidecar)
    }

    /// Applies Tier-1 whole-file `MADV_NORMAL` + `MADV_HUGEPAGE` (`INV-MADVISE-2TIER-WHOLE-FILE-THP-1`)
    /// strictly before prioritized, budget-bounded (`MAX_STARTUP_WILLNEED_BYTES = 512 MiB`) startup
    /// `MADV_WILLNEED` directory warming (`INV-MADVISE-STARTUP-BUDGET-3`).
    fn apply_index_section_madvise(mmap: &Arc<Mmap>, view: &PinnedIndexView<'_>) {
        // 1. Whole-file `MADV_HUGEPAGE` strictly BEFORE startup `MADV_WILLNEED` so Linux 6.x
        // allocates 2 MiB large folios immediately on open with 1 single contiguous VMA.
        MmapSliceOwner::advise_hugepage_span(mmap, 0, mmap.len());

        let header = view.header();
        let hdr_desc = header.descriptor(SectionKind::Header);
        let cluster_desc = header.descriptor(SectionKind::ClusterDir);
        let seq_dir_off = header.descriptor(SectionKind::SeqDir).offset as usize;
        let seq_spans = view.seq_dir_relative_spans();
        let centroid_off = header.descriptor(SectionKind::CentroidArena).offset as usize;
        let (_, ckpt_span, _) = view.centroid_arena_relative_spans();
        let syncmer_off = header.descriptor(SectionKind::SyncmerIndex).offset as usize;
        let syncmer_dir_span = view.syncmer_index().map(|sv| sv.relative_spans().0);
        let biophys_off = header.descriptor(SectionKind::BiophysIndex).offset as usize;
        let biophys_zones_span = view.soa_biophys().map(|bv| bv.zones_relative_span());

        // 2. Prioritized, budget-bounded (`MAX_STARTUP_WILLNEED_BYTES = 512 MiB`) startup
        // `MADV_WILLNEED` across compact lookup directories and checkpoint tables.
        let mut budget_rem = MAX_STARTUP_WILLNEED_BYTES;
        let priority_spans = [
            (hdr_desc.offset as usize, hdr_desc.byte_len as usize),
            syncmer_dir_span.as_ref().map_or((0, 0), |dir_span| {
                (syncmer_off.saturating_add(dir_span.start), dir_span.len())
            }),
            (cluster_desc.offset as usize, cluster_desc.byte_len as usize),
            biophys_zones_span.as_ref().map_or((0, 0), |zones_span| {
                (
                    biophys_off.saturating_add(zones_span.start),
                    zones_span.len(),
                )
            }),
            (
                seq_dir_off.saturating_add(seq_spans.seq_lens.start),
                seq_spans.seq_lens.len(),
            ),
            (
                centroid_off.saturating_add(ckpt_span.start),
                ckpt_span.len(),
            ),
        ];
        for (off, len) in priority_spans {
            MmapSliceOwner::advise_willneed_with_budget(mmap, off, len, &mut budget_rem);
        }

        let meta_desc = header.descriptor(SectionKind::MetadataArena);
        let meta_off = meta_desc.offset as usize;
        let meta_len = meta_desc.byte_len as usize;
        if budget_rem > 0
            && meta_len > 0
            && meta_off.saturating_add(meta_len) <= mmap.len()
            && let Ok(meta_idx) = MetadataIndex::from_owned_bytes(MmapSliceOwner::slice_bytes(
                mmap, meta_off, meta_len,
            ))
        {
            for dir_span in meta_idx.willneed_dir_relative_spans() {
                MmapSliceOwner::advise_willneed_with_budget(
                    mmap,
                    meta_off.saturating_add(dir_span.start),
                    dir_span.len(),
                    &mut budget_rem,
                );
            }
        }
    }

    fn open_monolithic(
        file_path: &Path,
        biophys_policy: BiophysSchemaPolicy,
        attach_dom_sidecar: bool,
    ) -> anyhow::Result<Self> {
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
        let allow_legacy = matches!(biophys_policy, BiophysSchemaPolicy::IgnoreMismatchForMerge);
        let valid_footer_magic = footer.magic == PVAULT_MAGIC
            || (allow_legacy && footer.magic == pvault_core::types::PVAULT30_LEGACY_MAGIC);
        if !valid_footer_magic {
            anyhow::bail!("Monolithic tail footer magic mismatch");
        }
        let expected_footer_crc =
            crc32c::crc32c(&mmap[footer_start..footer_start + RAW_FOOTER_CRC_BYTES]);
        if footer.footer_crc32c != expected_footer_crc {
            anyhow::bail!("Monolithic tail footer CRC32C mismatch");
        }

        let index_byte_len = footer.index_total_bytes as usize;
        if index_byte_len > footer_start {
            anyhow::bail!("Footer index_total_bytes exceeds file size");
        }

        let arc_mmap = Arc::new(mmap);

        // Validate header & footer CRC32C and section alignment/bounds in O(1) time
        let view = PinnedIndexView::parse_and_validate_with_biophys_policy(
            &arc_mmap[..index_byte_len],
            IntegrityPolicy::HeaderOnlyFastOpen,
            biophys_policy,
        )?;
        if view.header().magic != footer.magic {
            anyhow::bail!("Monolithic header/footer magic mismatch");
        }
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
        crate::format::validate_pvpack_envelope_with_policy(
            &pack_mmap,
            footer.header_crc32c,
            expected_payload_crc,
            footer.num_seqs,
            footer.num_clusters,
            expected_bio_digest,
            biophys_policy,
        )?;
        MmapSliceOwner::advise_random_span(&pack_mmap, 0, pack_mmap.len());

        let dom_path = dom_sidecar_companion_path(file_path);
        let dom_sidecar_mmap = if attach_dom_sidecar && dom_path.is_file() {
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
            MmapSliceOwner::advise_hugepage_span(&m, 0, m.len());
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
    fn cold_payload_source(&self) -> crate::metadata::index::ColdPayloadSource {
        match &self.external_page_pack {
            Some(m) => crate::metadata::index::ColdPayloadSource::MappedPvpackMmap {
                bytes: MmapSliceOwner::slice_bytes(m, 0, m.len()),
                mmap: Arc::clone(m),
            },
            None => crate::metadata::index::ColdPayloadSource::None,
        }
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
    fn advise_willneed_extents(&self, extents: &[ByteExtent]) {
        MmapSliceOwner::advise_willneed_extents_coalesced(&self.delta_shards, extents);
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
    fn metadata_arena_bytes(&self) -> Bytes {
        let view = PinnedIndexView::from_validated(self.index_bytes());
        let desc = view.header().descriptor(SectionKind::MetadataArena);
        self.index_bytes
            .slice_bytes(desc.offset as usize, desc.byte_len as usize)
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

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::biophysics::{BiophysicsMetric, CompiledBiophysPredicate};
    use pvault_core::types::BiophysicsColumnId;

    #[test]
    fn test_page_safe_interior_range_invariants() {
        // Exact 4 KiB page boundaries are preserved unchanged.
        assert_eq!(
            MmapSliceOwner::page_safe_interior_range(4096, 12288),
            Some((4096, 8192))
        );
        // 64B-aligned boundaries inside shared 4 KiB pages round inward (`abs_start` up, `abs_end` down).
        assert_eq!(
            MmapSliceOwner::page_safe_interior_range(4160, 12352),
            Some((8192, 4096))
        );
        // Sub-spans smaller than one full interior 4 KiB page return `None` so boundary pages are never clobbered.
        assert_eq!(MmapSliceOwner::page_safe_interior_range(4160, 8191), None);
        assert_eq!(MmapSliceOwner::page_safe_interior_range(4096, 4096), None);
        assert_eq!(MmapSliceOwner::page_safe_interior_range(5000, 4096), None);
    }

    #[test]
    fn test_biophys_column_mask_from_compiled_predicates() {
        let preds = [
            CompiledBiophysPredicate::from_mw_deca_intervals(vec![(1000, 4000)]),
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::Gravy, |v| v >= 0.1),
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::IsoelectricPoint, |v| {
                v <= 7.5
            }),
        ];
        let mask = CompiledBiophysPredicate::column_mask(&preds);
        assert!(mask.contains(BiophysicsColumnId::MeanResidueMass));
        assert!(mask.contains(BiophysicsColumnId::Gravy));
        assert!(mask.contains(BiophysicsColumnId::IsoelectricPoint));
        assert!(!mask.contains(BiophysicsColumnId::CysCount));
        assert!(!mask.contains(BiophysicsColumnId::AliphaticIndex));
    }

    fn build_test_madvise_cluster() -> crate::writer::IngestCluster {
        use crate::writer::{IngestCluster, IngestMember};
        use pvault_core::types::{EntropyBin, Residue, SequenceDelta, TaxId};

        let centroid: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        IngestCluster {
            family_accession: "PF00001".to_owned(),
            family_id_name: "TestFam1".to_owned(),
            col_entropy_bins: vec![EntropyBin::Conserved; centroid.len()],
            centroid,
            members: vec![
                IngestMember::centroid(
                    "SEQ1_HUMAN/1-20".to_owned(),
                    "Homo sapiens".to_owned(),
                    TaxId::new(9606),
                    20,
                ),
                IngestMember::aligned_member(
                    "SEQ2_MOUSE/1-20".to_owned(),
                    "Mus musculus".to_owned(),
                    TaxId::new(10090),
                    20,
                    95,
                    100,
                    SequenceDelta {
                        start_pos: 0,
                        ops: Vec::new(),
                    },
                ),
            ],
        }
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "synthetic test vault section byte lengths fit in usize"
    )]
    fn test_subspan_layout_invariants_on_vault() -> anyhow::Result<()> {
        use crate::writer::VaultWriter;
        use pvault_core::types::TopologyMode;

        let dir = tempfile::tempdir()?;
        let vault_path = dir.path().join("test_madvise.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        writer.add_cluster(build_test_madvise_cluster())?;
        writer.finish(&vault_path)?;

        let storage = LocalMmapStorage::open(&vault_path)?;
        let view = PinnedIndexView::from_validated(storage.index_bytes());
        let header = view.header();

        let seq_dir_len = header.descriptor(SectionKind::SeqDir).byte_len as usize;
        let seq_spans = view.seq_dir_relative_spans();
        assert_eq!(seq_spans.seq_lens.start, 0);
        assert_eq!(seq_spans.seq_lens.end, seq_spans.member_delta_lens.start);
        assert_eq!(
            seq_spans.member_delta_lens.end,
            seq_spans.member_similarity_cols.start
        );
        assert_eq!(
            seq_spans.member_similarity_cols.end,
            seq_spans.checkpoints.start
        );
        assert_eq!(seq_spans.checkpoints.end, seq_dir_len);

        let centroid_len = header.descriptor(SectionKind::CentroidArena).byte_len as usize;
        let (aa_span, ckpt_span, entropy_span) = view.centroid_arena_relative_spans();
        assert_eq!(aa_span.start, 0);
        assert!(aa_span.end <= ckpt_span.start);
        assert!(ckpt_span.end <= entropy_span.start);
        assert!(entropy_span.end <= centroid_len);

        let meta_len = header.descriptor(SectionKind::MetadataArena).byte_len as usize;
        let meta_idx = MetadataIndex::from_owned_bytes(storage.metadata_arena_bytes())?;
        let willneed_spans = meta_idx.willneed_dir_relative_spans();
        assert_eq!(willneed_spans[0].start, 0);
        for w in willneed_spans.windows(2) {
            assert!(w[0].start <= w[0].end);
            assert!(w[0].end <= w[1].start);
        }
        assert!(willneed_spans[4].end <= meta_len);

        let syncmer_view = view
            .syncmer_index()
            .ok_or_else(|| anyhow::anyhow!("missing SyncmerIndex"))?;
        let (s_dir, s_postings) = syncmer_view.relative_spans();
        assert_eq!(s_dir.start, 0);
        assert_eq!(s_dir.end, s_postings.start);
        assert!(s_postings.end <= header.descriptor(SectionKind::SyncmerIndex).byte_len as usize);

        let biophys_view = view
            .soa_biophys()
            .ok_or_else(|| anyhow::anyhow!("missing BiophysIndex"))?;
        let all_cols = biophys_view.all_columns_relative_span();
        let zones = biophys_view.zones_relative_span();
        assert!(all_cols.end <= zones.start);
        assert!(zones.end <= header.descriptor(SectionKind::BiophysIndex).byte_len as usize);
        for col in BiophysicsColumnId::ALL {
            let cs = biophys_view.column_relative_span(col);
            assert!(cs.start >= all_cols.start && cs.end <= all_cols.end);
        }

        // Verify AlignedIndexBytes::slice_bytes projects a zero-copy Bytes view with identical pointer address.
        let aligned = AlignedIndexBytes::from_slice(storage.index_bytes());
        let meta_desc = header.descriptor(SectionKind::MetadataArena);
        let projected = aligned.slice_bytes(meta_desc.offset as usize, meta_desc.byte_len as usize);
        let expected_ptr = aligned.as_slice()[meta_desc.offset as usize..].as_ptr();
        assert_eq!(projected.as_ptr(), expected_ptr);
        assert_eq!(projected.len(), meta_desc.byte_len as usize);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    struct SmapsRangeSummary {
        matched_vmas: usize,
        flags: std::collections::BTreeSet<String>,
    }

    #[cfg(target_os = "linux")]
    fn parse_smaps_range_summary(
        addr_start: usize,
        addr_end: usize,
    ) -> anyhow::Result<SmapsRangeSummary> {
        assert!(addr_start < addr_end, "smaps query range must be non-empty");
        let smaps = std::fs::read_to_string("/proc/self/smaps")?;
        let mut flags = std::collections::BTreeSet::new();
        let mut in_matching_vma = false;
        let mut matched_vmas = 0usize;

        for line in smaps.lines() {
            if let Some(first_tok) = line.split_whitespace().next()
                && !first_tok.ends_with(':')
                && let Some((start_hex, end_hex)) = first_tok.split_once('-')
                && let (Ok(vma_start), Ok(vma_end)) = (
                    usize::from_str_radix(start_hex, 16),
                    usize::from_str_radix(end_hex, 16),
                )
            {
                in_matching_vma = vma_start < addr_end && vma_end > addr_start;
                if in_matching_vma {
                    matched_vmas += 1;
                }
                continue;
            }
            if in_matching_vma && let Some(rest) = line.strip_prefix("VmFlags:") {
                for tok in rest.split_whitespace() {
                    flags.insert(tok.to_owned());
                }
            }
        }
        anyhow::ensure!(
            matched_vmas > 0,
            "no /proc/self/smaps VMA overlapped 0x{addr_start:x}..0x{addr_end:x}"
        );
        Ok(SmapsRangeSummary {
            matched_vmas,
            flags,
        })
    }

    #[cfg(target_os = "linux")]
    fn assert_single_vma_whole_file_thp(
        addr_start: usize,
        byte_len: usize,
        min_expected_bytes: usize,
        label: &str,
    ) -> anyhow::Result<()> {
        assert!(
            byte_len >= min_expected_bytes,
            "{label} must be >= {min_expected_bytes} B for THP verification, got {byte_len} B"
        );
        let summary = parse_smaps_range_summary(addr_start, addr_start + byte_len)?;
        assert_eq!(
            summary.matched_vmas, 1,
            "{label} must map as 1 contiguous VMA without sub-span splitting, got {} VMAs (VmFlags={:?})",
            summary.matched_vmas, summary.flags
        );
        assert!(
            summary.flags.contains("hg"),
            "{label} must carry VM_HUGEPAGE (hg), got VmFlags={:?}",
            summary.flags
        );
        assert!(
            !summary.flags.contains("rr"),
            "{label} must have 0 MADV_RANDOM (rr) VMAs, got VmFlags={:?}",
            summary.flags
        );
        assert!(
            !summary.flags.contains("sr"),
            "{label} must have 0 MADV_SEQUENTIAL (sr) VMAs, got VmFlags={:?}",
            summary.flags
        );
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn assert_single_vma_cold_pack_state(
        addr_start: usize,
        byte_len: usize,
        expected: AccessPatternHint,
        label: &str,
    ) -> anyhow::Result<()> {
        let summary = parse_smaps_range_summary(addr_start, addr_start + byte_len)?;
        assert_eq!(
            summary.matched_vmas, 1,
            "{label} must remain 1 contiguous VMA, got {} VMAs (VmFlags={:?})",
            summary.matched_vmas, summary.flags
        );
        match expected {
            AccessPatternHint::RestoreRandom => {
                assert!(
                    summary.flags.contains("rr") && !summary.flags.contains("sr"),
                    "{label} must carry rr without sr, got VmFlags={:?}",
                    summary.flags
                );
            }
            AccessPatternHint::Sequential => {
                assert!(
                    summary.flags.contains("sr") && !summary.flags.contains("rr"),
                    "{label} must carry sr without rr, got VmFlags={:?}",
                    summary.flags
                );
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn build_multi_page_test_pvault(vault_path: &Path) -> anyhow::Result<()> {
        use crate::writer::{IngestCluster, IngestMember, VaultWriter};
        use pvault_core::types::{EntropyBin, Residue, SequenceDelta, TaxId, TopologyMode};

        let unit: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        // 1,600 clusters x 2,000 aa yields >= 4.5 MiB `.pvault` (SyncmerIndex + CentroidArena) in < 100 ms.
        let centroid: Vec<Residue> = unit.iter().copied().cycle().take(2_000).collect();
        let entropy_bins = vec![EntropyBin::Conserved; centroid.len()];

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        for c in 0u32..1_600 {
            let members = vec![
                IngestMember::centroid(
                    format!("C{c:04}_HUMAN/1-2000"),
                    "Homo sapiens".to_owned(),
                    TaxId::new(9606),
                    2_000,
                ),
                IngestMember::aligned_member(
                    format!("C{c:04}_M00_MOUSE/1-2000"),
                    "Mus musculus".to_owned(),
                    TaxId::new(10090),
                    2_000,
                    95,
                    100,
                    SequenceDelta {
                        start_pos: 0,
                        ops: Vec::new(),
                    },
                ),
            ];
            writer.add_cluster(IngestCluster {
                family_accession: format!("PF{c:05}"),
                family_id_name: format!("TestFam{c}"),
                col_entropy_bins: entropy_bins.clone(),
                centroid: centroid.clone(),
                members,
            })?;
        }
        writer.finish(vault_path)?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn build_multi_page_test_p3d(dir: &Path) -> anyhow::Result<std::path::PathBuf> {
        use crate::p3d::{P3dChainInput, StructureVaultWriter};
        use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
        use pvault_3d::state3di::extract_3di_sequence;
        use pvault_core::types::{CanonicalSpan0, Residue, StructureSource, TaxId};

        let p3d_path = dir.join("whole_file_thp_test.p3d");
        let unit: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        // 2,400 chains x 1,600 aa yields >= 4.5 MiB `.p3d` (Syncmer3DiIndex + State3DiArena) in < 200 ms.
        let residues: Vec<Residue> = unit.iter().copied().cycle().take(1_600).collect();
        let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let state0_frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
        let span = CanonicalSpan0::from_raw(0, 1_600)
            .ok_or_else(|| anyhow::anyhow!("invalid synthetic 1600-residue span"))?;

        let mut writer = StructureVaultWriter::new().with_spool_dir(dir);
        for i in 0u32..2_400 {
            writer.add_chain(P3dChainInput {
                accession: format!("P{i:05}"),
                secondary_accession: None,
                description: format!("Whole-file THP P3D smaps test chain {i}"),
                tax_id: TaxId::new(9606),
                span,
                resolution: None,
                source: StructureSource::AfdbSwissProt,
                col0_quality_q: 92,
                col1_worst_quality_q: 88,
                residues: residues.clone(),
                states_3di: states_3di.clone(),
                state0_frame: state0_frame.clone(),
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })?;
        }
        writer.finish(&p3d_path)?;
        Ok(p3d_path)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_linux_smaps_whole_file_thp_hot_indexes_and_random_cold_packs() -> anyhow::Result<()> {
        use crate::p3d::LocalP3dMmapStorage;

        const FOUR_MIB: usize = 4 * 1024 * 1024;

        let dir = tempfile::tempdir()?;
        let vault_path = dir.path().join("whole_file_thp_test.pvault");
        build_multi_page_test_pvault(&vault_path)?;

        let storage = LocalMmapStorage::open(&vault_path)?;
        assert_single_vma_whole_file_thp(
            storage.index_mmap.as_ptr() as usize,
            storage.index_mmap.len(),
            FOUR_MIB,
            ".pvault",
        )?;

        let pack_bytes = storage
            .external_page_pack_bytes()
            .ok_or_else(|| anyhow::anyhow!("missing .pvpack bytes"))?;
        assert_single_vma_cold_pack_state(
            pack_bytes.as_ptr() as usize,
            pack_bytes.len(),
            AccessPatternHint::RestoreRandom,
            ".pvpack",
        )?;

        let p3d_path = build_multi_page_test_p3d(dir.path())?;
        let p3d_storage = LocalP3dMmapStorage::open(&p3d_path)?;
        assert_single_vma_whole_file_thp(
            p3d_storage.index_bytes().as_ptr() as usize,
            p3d_storage.index_bytes().len() + 64,
            FOUR_MIB,
            ".p3d",
        )?;

        let p3d_pack = p3d_storage
            .external_page_pack_bytes()
            .ok_or_else(|| anyhow::anyhow!("missing .p3d.pack bytes"))?;
        let p3d_pack_start = p3d_pack.as_ptr() as usize;
        assert_single_vma_cold_pack_state(
            p3d_pack_start,
            p3d_pack.len(),
            AccessPatternHint::RestoreRandom,
            ".p3d.pack (open)",
        )?;
        p3d_storage.advise_pack_access(AccessPatternHint::Sequential);
        assert_single_vma_cold_pack_state(
            p3d_pack_start,
            p3d_pack.len(),
            AccessPatternHint::Sequential,
            ".p3d.pack (sequential streaming)",
        )?;
        p3d_storage.advise_pack_access(AccessPatternHint::RestoreRandom);
        assert_single_vma_cold_pack_state(
            p3d_pack_start,
            p3d_pack.len(),
            AccessPatternHint::RestoreRandom,
            ".p3d.pack (restored random)",
        )?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_linux_smaps_whole_file_thp_pvtax_and_sidecar_span() -> anyhow::Result<()> {
        use crate::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};

        const FOUR_MIB: usize = 4 * 1024 * 1024;

        let dir = tempfile::tempdir()?;
        let taxdump_dir = dir.path().join("taxdump");
        std::fs::create_dir_all(&taxdump_dir)?;
        // max_tax_id = 1_100_000 produces a >= 4.4 MiB Section 3 lookup table in < 5 ms.
        std::fs::write(
            taxdump_dir.join("nodes.dmp"),
            "1\t|\t1\t|\tno rank\t|\n\
             2\t|\t1\t|\tsuperkingdom\t|\n\
             1100000\t|\t2\t|\tspecies\t|\n",
        )?;
        std::fs::write(
            taxdump_dir.join("names.dmp"),
            "1\t|\troot\t|\t\t|\tscientific name\t|\n\
             2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
             1100000\t|\tSynthetic microbe\t|\t\t|\tscientific name\t|\n",
        )?;
        let source = TaxonomyInputSource::detect(&taxdump_dir)?;
        let pvtax_path = dir.path().join("tax.pvtax");
        TaxPvtaxBuilder::build_to_file(&source, &pvtax_path, "2026_12")?;

        let pvtax = TaxPvtaxView::open(&pvtax_path, IntegrityPolicy::HeaderOnlyFastOpen)?;
        let pvtax_bytes = pvtax.backing_bytes();
        assert_single_vma_whole_file_thp(
            pvtax_bytes.as_ptr() as usize,
            pvtax_bytes.len(),
            FOUR_MIB,
            "tax.pvtax",
        )?;

        // Verify whole-file THP on a >= 4 MiB `.pdom`-sized sidecar via `advise_hugepage_mmap_span`.
        let sidecar_path = dir.path().join("sparse_4mib.sidecar");
        let sidecar_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&sidecar_path)?;
        sidecar_file.set_len(FOUR_MIB as u64 + 64)?;
        #[expect(
            unsafe_code,
            reason = "Mmap::map over immutable sparse tempfile for /proc/self/smaps THP verification"
        )]
        // SAFETY: `sidecar_file` is an exclusive temp file never mutated or truncated after `set_len`.
        let sidecar_mmap = unsafe { Mmap::map(&sidecar_file)? };
        advise_hugepage_mmap_span(&sidecar_mmap, 0, sidecar_mmap.len());
        assert_single_vma_whole_file_thp(
            sidecar_mmap.as_ptr() as usize,
            sidecar_mmap.len(),
            FOUR_MIB,
            "whole-file sidecar (non-4KiB tail)",
        )?;
        Ok(())
    }
}
