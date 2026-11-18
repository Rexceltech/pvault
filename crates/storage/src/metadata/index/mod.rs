//! Read-Only Section 4 `MetadataIndex` Query Engine (`pvault_storage::metadata::index`).

mod accession_scans;
mod cursor;
mod description_scans;
mod scans;
mod tax_summary;

pub use crate::metadata::accession::{
    DecodedAccessionStemEntry, SpeciesNamespacePresence, UniProtPipePrefixPresence,
    UniRef100PrefixPresence, extract_uniprot_protein_stem, parse_accession_residue_span,
};
pub use crate::metadata::csr::ZeroCopyStringTable;
pub use cursor::SortedStemJoinCursor;
pub(crate) use scans::contains_ascii_case_insensitive;
pub use scans::{DescriptionScanTerm, ScanTermPolarity};
pub use tax_summary::{
    SuperkingdomRankLut, SuperkingdomSlot, TaxRankCount, TaxonSummaryEntry, TaxonomicSummary,
};

use crate::metadata::csr::{cmp_ascii_case_insensitive, family_stem};
use crate::metadata::io::{read_pod_span, read_span, read_span_u64, read_u32};
use crate::metadata::page_builder::{
    decode_page_slot_from_cursor_with, expand_normalized_description_into,
};
use crate::metadata::page_slot_codec::{find_rep_sentinel, find_tax_sentinel};
use crate::metadata::{
    AsciiFenceKey64, BitmapIndexEntryV2, FamilyMappingMode, HeaderPageCodec,
    HeaderPageTrigramBloom256, LcpSkipLen, META_FLAG_ACC_TRIGRAM_BLOOM,
    META_FLAG_DFS_RANK_ORDERED_TAX, META_FLAG_PAGE_TRIGRAM_BLOOM, META_FLAG_TAX_SPECIES_LUT,
    SuperblockIdx,
};
use bytes::Bytes;
use core::cell::RefCell;
use core::num::{NonZeroU32, NonZeroU64};
use core::ops::Range;
use parking_lot::Mutex;
use pvault_core::types::{
    ByteExtent, EcNumber, FamilyId, GeneSymbol, LengthBucket, ProteinExistence, SeqId, ShardId,
    SubcellularLocation, TaxId,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Niche-optimized 8-byte key for [`BoundedBitmapCache`] (`Option<BitmapCacheKey>` is 8 bytes).
/// Packs a non-zero domain tag (`1 = Taxonomy`, `2 = Family`) in bits `32..64` and the `NonMaxU32`
/// raw identifier (`0..u32::MAX`) in bits `0..32`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BitmapCacheKey(NonZeroU64);

const _: () = assert!(core::mem::size_of::<Option<BitmapCacheKey>>() == 8);

impl BitmapCacheKey {
    const DOMAIN_TAX: u64 = 1 << 32;
    const DOMAIN_FAMILY: u64 = 2 << 32;
    const DOMAIN_CLADE: u64 = 3 << 32;

    #[inline]
    #[must_use]
    pub const fn for_tax(tax_id: TaxId) -> Self {
        let raw = Self::DOMAIN_TAX | (tax_id.get() as u64);
        match NonZeroU64::new(raw) {
            Some(nz) => Self(nz),
            None => unreachable!(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn for_family(family_id: FamilyId) -> Self {
        let raw = Self::DOMAIN_FAMILY | (family_id.get() as u64);
        match NonZeroU64::new(raw) {
            Some(nz) => Self(nz),
            None => unreachable!(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn for_clade(clade_tax_id: TaxId) -> Self {
        let raw = Self::DOMAIN_CLADE | (clade_tax_id.get() as u64);
        match NonZeroU64::new(raw) {
            Some(nz) => Self(nz),
            None => unreachable!(),
        }
    }

    #[inline]
    #[must_use]
    const fn shard_index(self) -> usize {
        ((self.0.get().wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 60) as usize
    }
}

#[derive(Debug, Default)]
struct BitmapCacheSet {
    entries: [Option<(BitmapCacheKey, u64, Arc<RoaringBitmap>)>; 4],
    hand: u8,
}

impl BitmapCacheSet {
    const fn new() -> Self {
        Self {
            entries: [None, None, None, None],
            hand: 0,
        }
    }

    #[inline]
    fn get(&self, key: BitmapCacheKey) -> Option<Arc<RoaringBitmap>> {
        for slot in &self.entries {
            if let Some((k, _, bm)) = slot
                && *k == key
            {
                return Some(Arc::clone(bm));
            }
        }
        None
    }

    #[inline]
    fn get_len(&self, key: BitmapCacheKey) -> Option<u64> {
        for slot in &self.entries {
            if let Some((k, len, _)) = slot
                && *k == key
            {
                return Some(*len);
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, key: BitmapCacheKey, len: u64, bm: Arc<RoaringBitmap>) {
        for slot in &mut self.entries {
            if let Some((k, existing_len, existing)) = slot
                && *k == key
            {
                *existing_len = len;
                *existing = bm;
                return;
            }
        }
        for slot in &mut self.entries {
            if slot.is_none() {
                *slot = Some((key, len, bm));
                return;
            }
        }
        let idx = (self.hand & 3) as usize;
        self.entries[idx] = Some((key, len, bm));
        self.hand = self.hand.wrapping_add(1) & 3;
    }
}

/// Fixed-capacity (`64` entries across `16` 4-way associative shards), bounded-memory
/// (`<= 256 KiB` serialized size per entry, `<= 16 MiB` total ceiling) concurrent cache
/// for deserialized taxonomy and family `RoaringBitmap`s.
#[derive(Debug)]
pub(super) struct BoundedBitmapCache {
    sets: [Mutex<BitmapCacheSet>; 16],
}

impl Default for BoundedBitmapCache {
    fn default() -> Self {
        Self::new()
    }
}

impl BoundedBitmapCache {
    pub(super) const MAX_CACHEABLE_SERIALIZED_BYTES: usize = 256 * 1024;
    pub(super) const MAX_CACHEABLE_CLADE_SERIALIZED_BYTES: usize = 64 * 1024 * 1024;

    #[inline]
    #[must_use]
    pub(super) const fn new() -> Self {
        Self {
            sets: [const { Mutex::new(BitmapCacheSet::new()) }; 16],
        }
    }

    #[inline]
    pub(super) fn get(&self, key: BitmapCacheKey) -> Option<Arc<RoaringBitmap>> {
        self.sets[key.shard_index()].lock().get(key)
    }

    #[inline]
    pub(super) fn get_len(&self, key: BitmapCacheKey) -> Option<u64> {
        self.sets[key.shard_index()].lock().get_len(key)
    }

    #[inline]
    pub(super) fn insert(&self, key: BitmapCacheKey, bm: Arc<RoaringBitmap>) {
        let len = bm.len();
        self.sets[key.shard_index()].lock().insert(key, len, bm);
    }
}

/// High-16-bit container key range (`(seq_id >> 16) as u16`) for zero-allocation Roaring
/// descriptive header pre-gating (`INV-ROARING-HEADER-KEY-MONOTONIC`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RoaringKeyRange {
    pub min_key: u16,
    pub max_key: u16,
}

impl RoaringKeyRange {
    #[inline]
    #[must_use]
    pub fn from_bitmap(bm: &RoaringBitmap) -> Option<Self> {
        let min_seq = bm.min()?;
        let max_seq = bm.max()?;
        Some(Self {
            min_key: (min_seq >> 16) as u16,
            max_key: (max_seq >> 16) as u16,
        })
    }

    #[inline]
    #[must_use]
    pub const fn from_seq_id(raw_seq_id: u32) -> Self {
        let key = (raw_seq_id >> 16) as u16;
        Self {
            min_key: key,
            max_key: key,
        }
    }
}

pub(in crate::metadata) use pvault_core::column_stats::{
    CardinalityEstimate, estimate_roaring_cardinality_from_byte_len,
    roaring_serialized_cardinality_header_only, roaring_serialized_descriptive_header,
};

#[inline]
#[must_use]
pub(in crate::metadata) fn roaring_serialized_cardinality(bytes: &[u8]) -> Option<u64> {
    roaring_serialized_cardinality_header_only(bytes).or_else(|| {
        RoaringBitmap::deserialize_unchecked_from(bytes)
            .ok()
            .map(|bm| bm.len())
    })
}

/// Checks in $O(\log C_{\text{containers}})$ time with **zero heap allocations** whether a
/// serialized `RoaringBitmap` slice contains at least one container whose 16-bit key falls in
/// `key_range.min_key..=key_range.max_key` (`INV-ROARING-HEADER-KEY-MONOTONIC`).
///
/// Conservatively returns `true` if `bytes` uses a non-standard header encoding so callers
/// fall back to `RoaringBitmap::deserialize_from` with zero false negatives.
#[inline]
#[must_use]
pub(in crate::metadata) fn roaring_serialized_has_key_in_range(
    bytes: &[u8],
    key_range: RoaringKeyRange,
) -> bool {
    let Some(desc_hdr) = roaring_serialized_descriptive_header(bytes) else {
        return true;
    };
    let chunks = desc_hdr.as_chunks::<4>().0;
    let (Some(first), Some(last)) = (chunks.first(), chunks.last()) else {
        return false;
    };
    if key_range.min_key > key_range.max_key {
        return false;
    }
    let first_key = u16::from_le_bytes([first[0], first[1]]);
    let last_key = u16::from_le_bytes([last[0], last[1]]);
    if key_range.max_key < first_key || key_range.min_key > last_key {
        return false;
    }
    let idx = chunks.partition_point(|c| u16::from_le_bytes([c[0], c[1]]) < key_range.min_key);
    idx < chunks.len() && u16::from_le_bytes([chunks[idx][0], chunks[idx][1]]) <= key_range.max_key
}

/// Niche-optimized 8-byte sequential `TaxId` lookup cache for [`MetadataIndex::seq_tax_id_cached`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SeqTaxRankCache {
    rank_idx_plus_one: Option<NonZeroU32>,
    tax_id: Option<TaxId>,
}

const _: () = assert!(core::mem::size_of::<SeqTaxRankCache>() == 8);

/// Partitioned relative byte spans inside Section 4 (`MetadataArena`) for access-pattern
/// specific `madvise` hints (`INV-MADVISE-SUBSPAN-LAYOUT-2`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MetadataMadviseSpans {
    /// 5 contiguous directory and planar spans (`MADV_HUGEPAGE` when `>= 2 MiB`).
    pub hugepage_spans: [Range<usize>; 5],
    /// 4 sparse random-access arenas (`MADV_RANDOM` on page-aligned interior).
    pub random_spans: [Range<usize>; 4],
    /// 5 compact directory spans eligible for startup `MADV_WILLNEED` prefetching
    /// (excludes `seq_tax_u16`, `seq_tax_u32`, and `page_trigram_bloom` planar arrays).
    pub willneed_dir_spans: [Range<usize>; 5],
}

static NEXT_METADATA_INDEX_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

struct TlsHeaderPageCache {
    instance_id: u64,
    page_idx: u32,
    cursor: (u16, u32),
    buf: Vec<u8>,
}

impl TlsHeaderPageCache {
    const fn new() -> Self {
        Self {
            instance_id: 0,
            page_idx: u32::MAX,
            cursor: (0, 0),
            buf: Vec::new(),
        }
    }
}

thread_local! {
    static TLS_DECOMPRESSED_HEADER_PAGE: RefCell<TlsHeaderPageCache> = const { RefCell::new(TlsHeaderPageCache::new()) };
}

/// Closed domain sum type representing the backing source for external cold 128-sequence
/// compressed header pages in `Monolithic` mode.
#[derive(Clone, Default)]
pub enum ColdPayloadSource {
    #[default]
    None,
    /// Zero-copy `Bytes`-backed `.pvpack` payload.
    MappedPvpack(Bytes),
    /// Zero-copy `mmap`-backed `.pvpack` payload (`LocalMmapStorage`) retaining the OS `Mmap`
    /// handle for safe `MADV_WILLNEED` chunk readahead (`INV-DESC-CHUNK-PREFETCH-EXACT`).
    MappedPvpackMmap {
        bytes: Bytes,
        mmap: Arc<memmap2::Mmap>,
    },
    /// On-demand range fetcher backed by `ObjectStoreCachedStorage` (or any remote extent provider).
    RemoteExtentFetcher(Arc<dyn Fn(ByteExtent) -> anyhow::Result<Bytes> + Send + Sync>),
}

impl ColdPayloadSource {
    #[inline]
    #[must_use]
    pub(crate) const fn has_mmap(&self) -> bool {
        matches!(self, Self::MappedPvpackMmap { .. })
    }

    #[inline]
    pub(crate) fn advise_willneed_range(&self, offset: usize, len: usize) {
        if let Self::MappedPvpackMmap { mmap, .. } = self
            && len > 0
            && offset.saturating_add(len) <= mmap.len()
        {
            let _ = mmap.advise_range(memmap2::Advice::WillNeed, offset, len);
        }
    }

    #[inline]
    pub(crate) fn advise_access_pattern(&self, hint: crate::backend::AccessPatternHint) {
        if let Self::MappedPvpackMmap { mmap, .. } = self {
            crate::backend::MmapSliceOwner::advise_access_pattern_interior_page_safe(
                mmap,
                0,
                mmap.len(),
                hint,
            );
        }
    }
}

impl core::fmt::Debug for ColdPayloadSource {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::None => f.write_str("ColdPayloadSource::None"),
            Self::MappedPvpack(b) | Self::MappedPvpackMmap { bytes: b, .. } => f
                .debug_tuple("ColdPayloadSource::MappedPvpack")
                .field(&b.len())
                .finish(),
            Self::RemoteExtentFetcher(_) => {
                f.write_str("ColdPayloadSource::RemoteExtentFetcher(..)")
            }
        }
    }
}

/// Zero-cost typed section descriptor over a `bytemuck::Pod` array in Section 4 (`MetadataArena`).
pub(super) struct PodSectionSpan<T> {
    pub byte_range: Range<usize>,
    pub count: usize,
    _marker: core::marker::PhantomData<T>,
}

impl<T> Clone for PodSectionSpan<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            byte_range: self.byte_range.clone(),
            count: self.count,
            _marker: core::marker::PhantomData,
        }
    }
}

impl<T> Default for PodSectionSpan<T> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<T> core::fmt::Debug for PodSectionSpan<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PodSectionSpan")
            .field("byte_range", &self.byte_range)
            .field("count", &self.count)
            .finish()
    }
}

impl<T> PodSectionSpan<T> {
    #[inline]
    pub(super) const fn new(byte_range: Range<usize>, count: usize) -> Self {
        Self {
            byte_range,
            count,
            _marker: core::marker::PhantomData,
        }
    }

    #[inline]
    pub(super) const fn empty() -> Self {
        Self::new(0..0, 0)
    }

    #[inline]
    pub(super) const fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub(super) const fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub(super) fn raw_bytes<'a>(&self, buf: &'a [u8]) -> Option<&'a [u8]> {
        (self.count > 0)
            .then(|| buf.get(self.byte_range.clone()))
            .flatten()
    }

    #[inline]
    pub(super) fn slice<'a>(&self, buf: &'a [u8]) -> &'a [T]
    where
        T: bytemuck::Pod,
    {
        self.raw_bytes(buf)
            .and_then(|raw| bytemuck::try_cast_slice(raw).ok())
            .unwrap_or(&[])
    }

    #[inline]
    pub(super) fn get_pod(&self, buf: &[u8], idx: usize) -> Option<T>
    where
        T: bytemuck::Pod,
    {
        if idx >= self.count {
            return None;
        }
        let elem_size = core::mem::size_of::<T>();
        let start = self.byte_range.start + idx * elem_size;
        let bytes = buf.get(start..start + elem_size)?;
        Some(bytemuck::pod_read_unaligned(bytes))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MetadataHeaderInfo {
    pub(super) num_seqs: u32,
    pub(super) page_codec: HeaderPageCodec,
    pub(super) family_mapping_mode: FamilyMappingMode,
    pub(super) meta_flags: u16,
}

#[derive(Clone, Debug, Default)]
pub(super) struct AttributeBitmapSpans {
    pub(super) length: [Range<usize>; LengthBucket::COUNT],
    pub(super) pe: [Range<usize>; ProteinExistence::COUNT],
    pub(super) reviewed: Range<usize>,
    pub(super) location: [Range<usize>; SubcellularLocation::COUNT],
}

#[derive(Clone, Debug, Default)]
pub(super) struct TaxAuxSpans {
    pub(super) species_lut: PodSectionSpan<u32>,
    pub(super) dfs_ranks: PodSectionSpan<u32>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct AccSectionSpans {
    pub(super) bucket_offsets: PodSectionSpan<u64>,
    pub(super) sb_lcp_lens: PodSectionSpan<LcpSkipLen>,
    pub(super) sb_first_keys: ZeroCopyStringTable,
    pub(super) bucket_fences: PodSectionSpan<AsciiFenceKey64>,
    pub(super) bucket_trigram_bloom: PodSectionSpan<u64>,
    pub(super) bucket_arena_span: Range<usize>,
    pub(super) seq_to_acc_slot: PodSectionSpan<u32>,
    pub(super) species_dict: ZeroCopyStringTable,
}

#[derive(Clone, Debug, Default)]
pub(super) struct TaxSectionSpans {
    pub(super) seq_tax_u16: PodSectionSpan<u16>,
    pub(super) seq_tax_u32: PodSectionSpan<u32>,
    pub(super) tax_dir: PodSectionSpan<BitmapIndexEntryV2>,
    pub(super) organism_names: ZeroCopyStringTable,
    pub(super) aux: TaxAuxSpans,
}

#[derive(Clone, Debug, Default)]
pub(super) struct FamilySectionSpans {
    pub(super) family_dir: PodSectionSpan<BitmapIndexEntryV2>,
    pub(super) bitmap_arena_span: Range<usize>,
    pub(super) family_names: ZeroCopyStringTable,
    pub(super) family_name_order: PodSectionSpan<u32>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct CsrBitmapArenaSpans {
    pub(super) names: ZeroCopyStringTable,
    pub(super) bitmap_offsets: PodSectionSpan<u64>,
    pub(super) bitmap_arena_span: Range<usize>,
}

impl CsrBitmapArenaSpans {
    #[inline]
    pub(super) fn bitmap_slice_at<'a>(&self, raw_bytes: &'a [u8], idx: usize) -> Option<&'a [u8]> {
        let start_u64 = self.bitmap_offsets.get_pod(raw_bytes, idx)?;
        let end_u64 = self.bitmap_offsets.get_pod(raw_bytes, idx + 1)?;
        if end_u64 <= start_u64 {
            return None;
        }
        let base = self.bitmap_arena_span.start;
        let start = base.checked_add(usize::try_from(start_u64).ok()?)?;
        let end = base.checked_add(usize::try_from(end_u64).ok()?)?;
        if end > self.bitmap_arena_span.end {
            return None;
        }
        raw_bytes.get(start..end)
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct HeaderPageSpans {
    pub(super) dir: PodSectionSpan<u64>,
    pub(super) arena_span: Range<usize>,
    pub(super) trigram_bloom: PodSectionSpan<HeaderPageTrigramBloom256>,
}

/// Cohesive immutable deserialized layout for [`MetadataIndex`].
#[derive(Clone, Debug, Default)]
pub(super) struct MetadataIndexData {
    pub(super) instance_id: u64,
    pub(super) raw_bytes: Bytes,
    pub(super) header: MetadataHeaderInfo,
    pub(super) acc: AccSectionSpans,
    pub(super) tax: TaxSectionSpans,
    pub(super) family: FamilySectionSpans,
    pub(super) attr_spans: AttributeBitmapSpans,
    pub(super) gene: CsrBitmapArenaSpans,
    pub(super) ec: CsrBitmapArenaSpans,
    pub(super) pages: HeaderPageSpans,
    pub(super) cold_payload_source: ColdPayloadSource,
    pub(super) taxonomy: Option<Arc<crate::taxonomy::TaxPvtaxView>>,
}

pub(super) type SuperkingdomBitmapList = Arc<[(TaxId, Arc<RoaringBitmap>)]>;

/// Zero-copy view over Section 4 (`Metadata & Bitmap Index Arena`) that opens in `< 5 µs`
/// without copying byte arenas, scanning UTF-8 strings, or allocating inverse permutation tables.
#[derive(Debug)]
pub struct MetadataIndex {
    pub(super) data: MetadataIndexData,
    length_bitmaps: [OnceLock<RoaringBitmap>; LengthBucket::COUNT],
    length_cardinalities: [OnceLock<u64>; LengthBucket::COUNT],
    pe_bitmaps: [OnceLock<RoaringBitmap>; ProteinExistence::COUNT],
    pe_cardinalities: [OnceLock<u64>; ProteinExistence::COUNT],
    reviewed_bitmap: OnceLock<RoaringBitmap>,
    reviewed_cardinality: OnceLock<u64>,
    location_bitmaps: [OnceLock<RoaringBitmap>; SubcellularLocation::COUNT],
    location_cardinalities: [OnceLock<u64>; SubcellularLocation::COUNT],
    tax_desc_cardinality_order: OnceLock<Arc<[(u32, u32)]>>,
    top_tax_bitmaps: OnceLock<Arc<[OnceLock<RoaringBitmap>]>>,
    pub(super) superkingdom_rank_lut: OnceLock<Arc<SuperkingdomRankLut>>,
    pub(super) superkingdom_bitmaps: OnceLock<SuperkingdomBitmapList>,
    superkingdom_cardinalities: OnceLock<Arc<[(TaxId, u64)]>>,
    hot_bitmaps: BoundedBitmapCache,
}

impl Default for MetadataIndex {
    fn default() -> Self {
        Self {
            data: MetadataIndexData::default(),
            length_bitmaps: core::array::from_fn(|_| OnceLock::new()),
            length_cardinalities: core::array::from_fn(|_| OnceLock::new()),
            pe_bitmaps: core::array::from_fn(|_| OnceLock::new()),
            pe_cardinalities: core::array::from_fn(|_| OnceLock::new()),
            reviewed_bitmap: OnceLock::new(),
            reviewed_cardinality: OnceLock::new(),
            location_bitmaps: core::array::from_fn(|_| OnceLock::new()),
            location_cardinalities: core::array::from_fn(|_| OnceLock::new()),
            tax_desc_cardinality_order: OnceLock::new(),
            top_tax_bitmaps: OnceLock::new(),
            superkingdom_rank_lut: OnceLock::new(),
            superkingdom_bitmaps: OnceLock::new(),
            superkingdom_cardinalities: OnceLock::new(),
            hot_bitmaps: BoundedBitmapCache::new(),
        }
    }
}

impl Clone for MetadataIndex {
    fn clone(&self) -> Self {
        let tax_desc_cardinality_order = OnceLock::new();
        if let Some(order) = self.tax_desc_cardinality_order.get() {
            let _ = tax_desc_cardinality_order.set(Arc::clone(order));
        }
        let top_tax_bitmaps = OnceLock::new();
        if let Some(top) = self.top_tax_bitmaps.get() {
            let _ = top_tax_bitmaps.set(Arc::clone(top));
        }
        let superkingdom_rank_lut = OnceLock::new();
        if let Some(lut) = self.superkingdom_rank_lut.get() {
            let _ = superkingdom_rank_lut.set(Arc::clone(lut));
        }
        let superkingdom_bitmaps = OnceLock::new();
        if let Some(sk) = self.superkingdom_bitmaps.get() {
            let _ = superkingdom_bitmaps.set(Arc::clone(sk));
        }
        let superkingdom_cardinalities = OnceLock::new();
        if let Some(sk_cards) = self.superkingdom_cardinalities.get() {
            let _ = superkingdom_cardinalities.set(Arc::clone(sk_cards));
        }
        let reviewed_bitmap = OnceLock::new();
        if let Some(bm) = self.reviewed_bitmap.get() {
            let _ = reviewed_bitmap.set(bm.clone());
        }
        let reviewed_cardinality = OnceLock::new();
        if let Some(&c) = self.reviewed_cardinality.get() {
            let _ = reviewed_cardinality.set(c);
        }
        Self {
            data: self.data.clone(),
            length_bitmaps: core::array::from_fn(|i| {
                let lock = OnceLock::new();
                if let Some(bm) = self.length_bitmaps[i].get() {
                    let _ = lock.set(bm.clone());
                }
                lock
            }),
            length_cardinalities: core::array::from_fn(|i| {
                let lock = OnceLock::new();
                if let Some(&c) = self.length_cardinalities[i].get() {
                    let _ = lock.set(c);
                }
                lock
            }),
            pe_bitmaps: core::array::from_fn(|i| {
                let lock = OnceLock::new();
                if let Some(bm) = self.pe_bitmaps[i].get() {
                    let _ = lock.set(bm.clone());
                }
                lock
            }),
            pe_cardinalities: core::array::from_fn(|i| {
                let lock = OnceLock::new();
                if let Some(&c) = self.pe_cardinalities[i].get() {
                    let _ = lock.set(c);
                }
                lock
            }),
            reviewed_bitmap,
            reviewed_cardinality,
            location_bitmaps: core::array::from_fn(|i| {
                let lock = OnceLock::new();
                if let Some(bm) = self.location_bitmaps[i].get() {
                    let _ = lock.set(bm.clone());
                }
                lock
            }),
            location_cardinalities: core::array::from_fn(|i| {
                let lock = OnceLock::new();
                if let Some(&c) = self.location_cardinalities[i].get() {
                    let _ = lock.set(c);
                }
                lock
            }),
            tax_desc_cardinality_order,
            top_tax_bitmaps,
            superkingdom_rank_lut,
            superkingdom_bitmaps,
            superkingdom_cardinalities,
            hot_bitmaps: BoundedBitmapCache::new(),
        }
    }
}

/// Maximum candidate bitmap cardinality for zero-deserialization `RoaringView::contains` probing.
pub const ROARING_VIEW_PROBE_MAX_CANDIDATES: u64 = 4_096;

/// Filters sorted `candidates` against a zero-copy `RoaringView` without heap-deserializing it.
#[inline]
#[must_use]
pub fn filter_bitmap_by_view(
    candidates: &RoaringBitmap,
    view: &pvault_core::roaring_view::RoaringView<'_>,
) -> RoaringBitmap {
    if candidates.is_empty() || view.is_empty() {
        return RoaringBitmap::new();
    }
    RoaringBitmap::from_sorted_iter(candidates.iter().filter(|&id| view.contains(id)))
        .unwrap_or_default()
}

/// Filters sorted `candidates`, retaining only IDs absent from `view` without deserializing it.
#[inline]
#[must_use]
pub fn filter_bitmap_excluding_view(
    candidates: &RoaringBitmap,
    view: &pvault_core::roaring_view::RoaringView<'_>,
) -> RoaringBitmap {
    if candidates.is_empty() {
        return RoaringBitmap::new();
    }
    if view.is_empty() {
        return candidates.clone();
    }
    RoaringBitmap::from_sorted_iter(candidates.iter().filter(|&id| !view.contains(id)))
        .unwrap_or_default()
}

/// Filters sorted `candidates`, retaining IDs present in any of `views` without deserializing them.
#[inline]
#[must_use]
pub fn filter_bitmap_by_any_view(
    candidates: &RoaringBitmap,
    views: &[pvault_core::roaring_view::RoaringView<'_>],
) -> RoaringBitmap {
    if candidates.is_empty() || views.is_empty() {
        return RoaringBitmap::new();
    }
    RoaringBitmap::from_sorted_iter(
        candidates
            .iter()
            .filter(|&id| views.iter().any(|v| v.contains(id))),
    )
    .unwrap_or_default()
}

/// Filters sorted `candidates`, retaining IDs absent from all `views` without deserializing them.
#[inline]
#[must_use]
pub fn filter_bitmap_excluding_all_views(
    candidates: &RoaringBitmap,
    views: &[pvault_core::roaring_view::RoaringView<'_>],
) -> RoaringBitmap {
    if candidates.is_empty() {
        return RoaringBitmap::new();
    }
    if views.is_empty() {
        return candidates.clone();
    }
    RoaringBitmap::from_sorted_iter(
        candidates
            .iter()
            .filter(|&id| !views.iter().any(|v| v.contains(id))),
    )
    .unwrap_or_default()
}

impl MetadataIndex {
    pub const SEQS_PER_HEADER_PAGE: usize = 128;
    pub(in crate::metadata) const CACHED_TOP_TAX_BITMAPS: usize = 4_096;

    /// Deserializes `MetadataIndex` by copying a borrowed Section 4 byte slice into an owned `Bytes`
    /// buffer (intended for standalone or in-memory test buffers; use [`Self::from_owned_bytes`] for
    /// zero-copy `mmap` opening).
    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        Self::from_owned_bytes(Bytes::copy_from_slice(bytes))
    }

    /// Zero-copy constructor over an owned `Bytes` view of Section 4 (`MetadataArena`).
    /// Parses only the section header and byte-span offsets in $O(1)$ time with zero heap
    /// allocations.
    pub fn from_owned_bytes(raw_bytes: Bytes) -> anyhow::Result<Self> {
        if raw_bytes.is_empty() {
            return Ok(Self::default());
        }
        let data = Self::parse_metadata_index_data(raw_bytes)?;
        Ok(Self {
            data,
            length_bitmaps: core::array::from_fn(|_| OnceLock::new()),
            length_cardinalities: core::array::from_fn(|_| OnceLock::new()),
            pe_bitmaps: core::array::from_fn(|_| OnceLock::new()),
            pe_cardinalities: core::array::from_fn(|_| OnceLock::new()),
            reviewed_bitmap: OnceLock::new(),
            reviewed_cardinality: OnceLock::new(),
            location_bitmaps: core::array::from_fn(|_| OnceLock::new()),
            location_cardinalities: core::array::from_fn(|_| OnceLock::new()),
            tax_desc_cardinality_order: OnceLock::new(),
            top_tax_bitmaps: OnceLock::new(),
            superkingdom_rank_lut: OnceLock::new(),
            superkingdom_bitmaps: OnceLock::new(),
            superkingdom_cardinalities: OnceLock::new(),
            hot_bitmaps: BoundedBitmapCache::new(),
        })
    }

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

    fn parse_metadata_index_data(raw_bytes: Bytes) -> anyhow::Result<MetadataIndexData> {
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

    /// Attaches a [`ColdPayloadSource`] so `with_seq_page_line` resolves compressed
    /// 128-sequence header pages from the companion `.pvpack` file or remote extent store via
    /// self-describing `page_dir` entries.
    #[inline]
    #[must_use]
    pub fn with_cold_payload_source(mut self, source: ColdPayloadSource) -> Self {
        self.data.cold_payload_source = source;
        self
    }

    /// Convenience wrapper attaching an optional mapped `.pvpack` byte buffer.
    #[inline]
    #[must_use]
    pub fn with_external_page_pack(self, pack: Option<Bytes>) -> Self {
        match pack {
            Some(bytes) => self.with_cold_payload_source(ColdPayloadSource::MappedPvpack(bytes)),
            None => self.with_cold_payload_source(ColdPayloadSource::None),
        }
    }

    /// Attaches a companion [`crate::taxonomy::TaxPvtaxView`] side-table (`RM-89`).
    #[inline]
    pub fn set_taxonomy(&mut self, pvtax: Arc<crate::taxonomy::TaxPvtaxView>) {
        self.data.taxonomy = Some(pvtax);
        self.superkingdom_rank_lut = OnceLock::new();
        self.superkingdom_bitmaps = OnceLock::new();
        self.superkingdom_cardinalities = OnceLock::new();
    }

    /// Builder-style attachment for a companion [`crate::taxonomy::TaxPvtaxView`] side-table (`RM-89`).
    #[inline]
    #[must_use]
    pub fn with_taxonomy(mut self, pvtax: Arc<crate::taxonomy::TaxPvtaxView>) -> Self {
        self.data.taxonomy = Some(pvtax);
        self.superkingdom_rank_lut = OnceLock::new();
        self.superkingdom_bitmaps = OnceLock::new();
        self.superkingdom_cardinalities = OnceLock::new();
        self
    }

    /// Returns the attached companion [`crate::taxonomy::TaxPvtaxView`], if present.
    #[inline]
    #[must_use]
    pub fn taxonomy(&self) -> Option<&Arc<crate::taxonomy::TaxPvtaxView>> {
        self.data.taxonomy.as_ref()
    }

    #[inline]
    #[must_use]
    pub const fn num_seqs(&self) -> u32 {
        self.data.header.num_seqs
    }

    #[inline]
    #[must_use]
    pub const fn page_codec(&self) -> HeaderPageCodec {
        self.data.header.page_codec
    }

    #[inline]
    #[must_use]
    pub const fn family_mapping_mode(&self) -> FamilyMappingMode {
        self.data.header.family_mapping_mode
    }

    /// Returns the Section 4 (`MetadataArena`) feature flags decoded from `fam_mode_byte`.
    #[inline]
    #[must_use]
    pub const fn meta_flags(&self) -> u16 {
        self.data.header.meta_flags
    }

    /// Returns whether `tax_dir` is ordered by `(dfs_rank(ncbi_tax_id), ncbi_tax_id)` and accompanied by
    /// `tax_dir_dfs_ranks: [u32; U]` (`RM-101`, `INV-PVTAX-DFS-RANK-JOIN`).
    #[inline]
    #[must_use]
    pub const fn has_dfs_rank_ordered_tax(&self) -> bool {
        (self.data.header.meta_flags & META_FLAG_DFS_RANK_ORDERED_TAX) != 0
            && self.data.tax.aux.dfs_ranks.len() == self.data.tax.tax_dir.len()
            && !self.data.tax.tax_dir.is_empty()
    }

    /// Returns whether `tax_rank_to_species_id: [u32; U]` is persisted in Section 4 (`RM-103`,
    /// `INV-MULTIMER-SPECIES-LUT`).
    #[inline]
    #[must_use]
    pub const fn has_tax_species_lut(&self) -> bool {
        (self.data.header.meta_flags & META_FLAG_TAX_SPECIES_LUT) != 0
            && self.data.tax.aux.species_lut.len() == self.data.tax.tax_dir.len()
            && !self.data.tax.tax_dir.is_empty()
    }

    /// Returns the relative byte span (`start..end`) of the front-coded `acc_bucket_arena`
    /// inside Section 4 (`MetadataArena`).
    #[inline]
    #[must_use]
    pub fn acc_bucket_arena_relative_span(&self) -> Range<usize> {
        self.data.acc.bucket_arena_span.clone()
    }

    /// Returns the relative byte span (`start..end`) of the compressed 128-sequence `page_arena`
    /// inside Section 4 (`MetadataArena`).
    #[inline]
    #[must_use]
    pub fn page_arena_relative_span(&self) -> Range<usize> {
        self.data.pages.arena_span.clone()
    }

    /// Returns the Section 4 (`MetadataArena`) sub-span geometry partitioned by access pattern
    /// (`INV-MADVISE-SUBSPAN-LAYOUT-2`):
    /// - `hugepage_spans`: 5 contiguous directory and planar spans (`MADV_HUGEPAGE` if `>= 2 MiB`).
    /// - `random_spans`: 4 sparse random-access arenas (`MADV_RANDOM`, page-safe interior rounding).
    /// - `willneed_dir_spans`: 5 compact directory spans eligible for startup `MADV_WILLNEED`
    ///   (excluding the large `seq_tax_u16`, `seq_tax_u32`, and `page_trigram_bloom` planar arrays).
    #[inline]
    #[must_use]
    pub fn madvise_relative_spans(&self) -> MetadataMadviseSpans {
        let d = &self.data;
        let tail_end = d
            .pages
            .trigram_bloom
            .byte_range
            .end
            .max(d.pages.arena_span.end);
        MetadataMadviseSpans {
            hugepage_spans: [
                0..d.acc.bucket_arena_span.start,
                d.acc.seq_to_acc_slot.byte_range.end..d.family.bitmap_arena_span.start,
                d.family.bitmap_arena_span.end..d.gene.bitmap_arena_span.start,
                d.ec.bitmap_arena_span.end..d.pages.arena_span.start,
                d.pages.arena_span.end..tail_end,
            ],
            random_spans: [
                d.acc.bucket_arena_span.start..d.acc.seq_to_acc_slot.byte_range.end,
                d.family.bitmap_arena_span.clone(),
                d.gene.bitmap_arena_span.start..d.ec.bitmap_arena_span.end,
                d.pages.arena_span.clone(),
            ],
            willneed_dir_spans: [
                0..d.acc.bucket_arena_span.start,
                d.acc.seq_to_acc_slot.byte_range.end..d.tax.seq_tax_u16.byte_range.start,
                d.tax.seq_tax_u32.byte_range.end..d.family.bitmap_arena_span.start,
                d.family.bitmap_arena_span.end..d.gene.bitmap_arena_span.start,
                d.ec.bitmap_arena_span.end..d.pages.arena_span.start,
            ],
        }
    }

    /// Returns the number of entries in `page_offsets` (`0` when all prose descriptions are empty and `page_offsets` was elided).
    #[inline]
    #[must_use]
    pub const fn header_page_dir_count(&self) -> usize {
        self.data.pages.dir.len()
    }

    /// Returns the number of 128-sequence `HeaderPage`s in this index (`0` when `page_dir_count == 0`,
    /// `page_dir_count` in `.pvpack` external cold pack mode, or `page_dir_count - 1` in inline mode).
    #[inline]
    #[must_use]
    pub const fn header_page_count(&self) -> usize {
        let dir_count = self.data.pages.dir.len();
        if dir_count == 0 {
            0
        } else if self.data.pages.arena_span.start >= self.data.pages.arena_span.end {
            dir_count
        } else {
            dir_count.saturating_sub(1)
        }
    }

    /// Returns the number of front-coded accession buckets in `acc_bucket_arena`.
    #[inline]
    #[must_use]
    pub const fn bucket_count(&self) -> usize {
        self.data.acc.bucket_offsets.len().saturating_sub(1)
    }

    /// Returns the 64-bit case-insensitive ASCII trigram Bloom mask for front-coded accession
    /// bucket `bucket_idx`, or `u64::MAX` (fail-open) if absent (`RM-99`, `INV-ACC-TRIGRAM-BLOOM`).
    #[inline]
    #[must_use]
    pub fn bucket_trigram_bloom(&self, bucket_idx: usize) -> u64 {
        self.data
            .acc
            .bucket_trigram_bloom
            .get_pod(&self.data.raw_bytes, bucket_idx)
            .unwrap_or(u64::MAX)
    }

    /// Returns the 256-bit dual-hash case-insensitive ASCII trigram Bloom signature for 128-sequence
    /// `HeaderPage` `page_idx`, or `HeaderPageTrigramBloom256::ALL_ONES` (fail-open) if absent
    /// (`RM-100`, `INV-HEADER-PAGE-TRIGRAM-BLOOM`).
    #[inline]
    #[must_use]
    pub fn page_trigram_bloom(&self, page_idx: usize) -> HeaderPageTrigramBloom256 {
        self.data
            .pages
            .trigram_bloom
            .get_pod(&self.data.raw_bytes, page_idx)
            .unwrap_or(HeaderPageTrigramBloom256::ALL_ONES)
    }

    /// Returns whether `species_dict` interns any `<STEM>_<SPECIES>` identifiers.
    #[inline]
    #[must_use]
    pub const fn species_namespace_presence(&self) -> SpeciesNamespacePresence {
        if self.data.acc.species_dict.is_empty() {
            SpeciesNamespacePresence::Absent
        } else {
            SpeciesNamespacePresence::Present
        }
    }

    /// Returns the number of sorted entries in `family_name_order`.
    #[inline]
    #[must_use]
    pub const fn family_name_order_len(&self) -> usize {
        self.data.family.family_name_order.len()
    }

    /// Returns `(family_idx, family_name_str)` at sorted rank `order_pos` in `family_name_order`.
    #[inline]
    #[must_use]
    pub fn sorted_family_name_at(&self, order_pos: usize) -> Option<(u32, &str)> {
        let fam_idx = self.family_order_entry(order_pos)?;
        let name = self.family_name_by_index(fam_idx as usize)?;
        Some((fam_idx, name))
    }

    #[inline]
    pub(in crate::metadata) fn bucket_offset(&self, idx: usize) -> Option<u64> {
        self.data
            .acc
            .bucket_offsets
            .get_pod(&self.data.raw_bytes, idx)
    }

    /// Returns the number of 64-bucket superblocks in the Section 4 fence directory (`RM-65` Part 1).
    #[inline]
    #[must_use]
    pub const fn superblock_count(&self) -> usize {
        self.data.acc.sb_lcp_lens.len()
    }

    #[inline]
    #[must_use]
    pub(in crate::metadata) fn superblock_lcp_len(&self, sb: SuperblockIdx) -> LcpSkipLen {
        self.data
            .acc
            .sb_lcp_lens
            .slice(&self.data.raw_bytes)
            .get(sb.as_usize())
            .copied()
            .unwrap_or(LcpSkipLen(0))
    }

    #[inline]
    #[must_use]
    pub(in crate::metadata) fn superblock_first_acc_bytes(
        &self,
        sb: SuperblockIdx,
    ) -> Option<&[u8]> {
        self.data
            .acc
            .sb_first_keys
            .get_bytes(&self.data.raw_bytes, sb.as_usize())
    }

    #[inline]
    #[must_use]
    pub(in crate::metadata) fn bucket_fence(&self, bucket_idx: usize) -> AsciiFenceKey64 {
        self.data
            .acc
            .bucket_fences
            .get_pod(&self.data.raw_bytes, bucket_idx)
            .unwrap_or_default()
    }

    /// Returns the total number of distinct indexed `TaxId` entries in `tax_dir`.
    #[inline]
    #[must_use]
    pub const fn tax_count(&self) -> usize {
        self.data.tax.tax_dir.len()
    }

    /// Returns the `(TaxId, byte_len)` entry at sorted rank `idx` in `tax_dir`.
    #[inline]
    #[must_use]
    pub fn tax_entry_by_index(&self, idx: usize) -> Option<(TaxId, u32)> {
        let entry = self.tax_dir_entry(idx)?;
        let tid = TaxId::new(entry.key_id)?;
        Some((tid, entry.byte_len))
    }

    #[inline]
    pub(in crate::metadata) const fn tax_dir_count(&self) -> usize {
        self.data.tax.tax_dir.len()
    }

    /// Computes the CRC32C checksum over the raw `tax_dir` bytes for Section 5 vault identity matching.
    #[inline]
    #[must_use]
    pub fn tax_dir_crc32c(&self) -> u32 {
        self.data
            .tax
            .tax_dir
            .raw_bytes(&self.data.raw_bytes)
            .map_or(0, crc32c::crc32c)
    }

    #[inline]
    pub(crate) fn seq_tax_u16_raw_slice(&self) -> Option<&[u8]> {
        self.data.tax.seq_tax_u16.raw_bytes(&self.data.raw_bytes)
    }

    #[inline]
    pub(crate) fn seq_tax_u32_raw_slice(&self) -> Option<&[u8]> {
        self.data.tax.seq_tax_u32.raw_bytes(&self.data.raw_bytes)
    }

    #[inline]
    pub(in crate::metadata) fn tax_dir_entry(&self, idx: usize) -> Option<BitmapIndexEntryV2> {
        self.data.tax.tax_dir.get_pod(&self.data.raw_bytes, idx)
    }

    #[inline]
    pub(super) fn page_offset_range(&self, idx: usize) -> Option<(u64, u64)> {
        let start = self.data.pages.dir.get_pod(&self.data.raw_bytes, idx)?;
        let end = self.data.pages.dir.get_pod(&self.data.raw_bytes, idx + 1)?;
        Some((start, end))
    }

    #[inline]
    pub(crate) fn page_external_pack_span(&self, idx: usize) -> Option<(usize, usize)> {
        let entry = self.data.pages.dir.get_pod(&self.data.raw_bytes, idx)?;
        let pack_off = usize::try_from(entry & 0x0000_0FFF_FFFF_FFFF).ok()?;
        let comp_len = usize::try_from(entry >> 44).ok()?;
        Some((pack_off, comp_len))
    }

    #[inline]
    fn family_order_entry(&self, pos: usize) -> Option<u32> {
        self.data
            .family
            .family_name_order
            .get_pod(&self.data.raw_bytes, pos)
    }

    #[inline]
    pub(super) const fn use_u24_seq_id(&self) -> bool {
        self.data.header.num_seqs <= 0x00FF_FFFF
    }

    /// Returns the external `.pvpack` [`ByteExtent`] backing the 128-sequence compressed header page
    /// for `seq_id` when header pages are stored externally (`page_arena_span.is_empty()`), or `None`
    /// when headers are inline or `seq_id` is out of bounds (`INV-PHASE2-PREFETCH-AND-PROJECTION`).
    #[inline]
    #[must_use]
    pub fn external_header_page_extent(&self, seq_id: SeqId) -> Option<ByteExtent> {
        let idx = seq_id.get() as usize;
        if idx >= self.data.header.num_seqs as usize
            || !self.data.pages.arena_span.is_empty()
            || self.data.pages.dir.is_empty()
        {
            return None;
        }
        let page_idx = idx / Self::SEQS_PER_HEADER_PAGE;
        let (pack_off, comp_len) = self.page_external_pack_span(page_idx)?;
        if comp_len == 0 {
            return None;
        }
        let len_u32 = u32::try_from(comp_len).ok()?;
        Some(ByteExtent::new(
            ShardId::MONOLITHIC,
            pack_off as u64,
            len_u32,
        ))
    }

    /// Decompresses the 128-sequence binary-encoded header page `page_idx` into `out`,
    /// returning `Ok(true)` if the page is non-empty or `Ok(false)` if the page is empty.
    pub(in crate::metadata) fn decompress_header_page_into(
        &self,
        page_idx: usize,
        out: &mut Vec<u8>,
    ) -> anyhow::Result<bool> {
        let fetched_remote: Bytes;
        let page: &[u8] = if self.data.pages.arena_span.is_empty() {
            let (pack_off, comp_len) = self
                .page_external_pack_span(page_idx)
                .ok_or_else(|| anyhow::anyhow!("Header page {page_idx} out of bounds"))?;
            if comp_len == 0 {
                return Ok(false);
            }
            match &self.data.cold_payload_source {
                ColdPayloadSource::MappedPvpack(pack)
                | ColdPayloadSource::MappedPvpackMmap { bytes: pack, .. } => {
                    let end = pack_off
                        .checked_add(comp_len)
                        .ok_or_else(|| anyhow::anyhow!("Header page end overflow"))?;
                    pack.get(pack_off..end).ok_or_else(|| {
                        anyhow::anyhow!("External header page slice out of bounds")
                    })?
                }
                ColdPayloadSource::RemoteExtentFetcher(fetcher) => {
                    let extent = ByteExtent::new(
                        ShardId::MONOLITHIC,
                        pack_off as u64,
                        u32::try_from(comp_len)?,
                    );
                    fetched_remote = fetcher(extent)?;
                    &fetched_remote[..]
                }
                ColdPayloadSource::None => {
                    anyhow::bail!(
                        "External cold payload source required to read monolithic header page {page_idx}"
                    );
                }
            }
        } else {
            let (start_u64, end_u64) = self
                .page_offset_range(page_idx)
                .ok_or_else(|| anyhow::anyhow!("Header page {page_idx} out of bounds"))?;
            if end_u64 <= start_u64 {
                return Ok(false);
            }
            let base = self.data.pages.arena_span.start;
            let start = base
                .checked_add(usize::try_from(start_u64)?)
                .ok_or_else(|| anyhow::anyhow!("Header page start overflow"))?;
            let end = base
                .checked_add(usize::try_from(end_u64)?)
                .ok_or_else(|| anyhow::anyhow!("Header page end overflow"))?;
            if end > self.data.pages.arena_span.end {
                anyhow::bail!("Header page slice out of bounds");
            }
            self.data
                .raw_bytes
                .get(start..end)
                .ok_or_else(|| anyhow::anyhow!("Header page slice out of bounds"))?
        };
        self.data
            .header
            .page_codec
            .decompress_into(page, 64 * 1024, out)?;
        Ok(true)
    }

    /// Decompresses the 128-sequence binary-encoded header page for `seq_id` and invokes `f(accession, raw_description)`
    /// in $O(1)$ time (`~2.4 µs`, `0 B` persistent RAM), with a 1-slot thread-local page cache for sequential cluster scans.
    fn with_seq_page_line<R, F>(&self, seq_id: SeqId, f: F) -> anyhow::Result<R>
    where
        F: FnOnce(&str, &str) -> R,
    {
        let idx = seq_id.get() as usize;
        if idx >= self.data.header.num_seqs as usize {
            anyhow::bail!("SeqId {} out of bounds", seq_id.get());
        }
        if self.data.pages.dir.is_empty() {
            return Ok(f("", ""));
        }
        let (page_idx, line_idx) = (
            idx / Self::SEQS_PER_HEADER_PAGE,
            idx % Self::SEQS_PER_HEADER_PAGE,
        );
        let page_idx_u32 = u32::try_from(page_idx)?;
        let inst_id = self.data.instance_id;
        let raw_all = &self.data.raw_bytes[..];

        TLS_DECOMPRESSED_HEADER_PAGE.with(|cell| {
            let mut guard = cell.borrow_mut();
            let cache = &mut *guard;
            if inst_id != 0 && cache.instance_id == inst_id && cache.page_idx == page_idx_u32 {
                return decode_page_slot_from_cursor_with(
                    &cache.buf,
                    line_idx,
                    &mut cache.cursor,
                    |i| self.data.acc.species_dict.get(raw_all, i),
                    f,
                );
            }

            cache.instance_id = 0;
            cache.cursor = (0, 0);
            if !self.decompress_header_page_into(page_idx, &mut cache.buf)? {
                return Ok(f("", ""));
            }
            cache.instance_id = inst_id;
            cache.page_idx = page_idx_u32;
            decode_page_slot_from_cursor_with(
                &cache.buf,
                line_idx,
                &mut cache.cursor,
                |i| self.data.acc.species_dict.get(raw_all, i),
                f,
            )
        })
    }

    /// Advises the OS kernel on the access pattern for the backing `.pvpack` cold header pack
    /// (`AccessPatternHint::Sequential` during bulk streaming or `AccessPatternHint::RestoreRandom` on drop).
    #[inline]
    pub fn advise_cold_pack_access(&self, hint: crate::backend::AccessPatternHint) {
        self.data.cold_payload_source.advise_access_pattern(hint);
    }

    #[inline]
    pub(in crate::metadata) fn raw_seq_to_acc_slot_u32(&self, seq_idx: usize) -> Option<u32> {
        self.data
            .acc
            .seq_to_acc_slot
            .get_pod(&self.data.raw_bytes, seq_idx)
    }

    #[inline]
    pub(in crate::metadata) fn seq_to_acc_slot_entry(
        &self,
        seq_idx: usize,
    ) -> Option<(usize, usize)> {
        let packed = self.raw_seq_to_acc_slot_u32(seq_idx)?;
        let bucket_idx = (packed >> 7) as usize;
        let slot_in_bucket = (packed & 0x7F) as usize;
        Some((bucket_idx, slot_in_bucket))
    }

    #[inline]
    pub(in crate::metadata) fn resolve_accession_slot_into(
        &self,
        bucket_idx: usize,
        target_slot: usize,
        out: &mut String,
    ) -> bool {
        out.clear();
        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |i: usize| self.data.acc.species_dict.get(raw_all, i);
        let mut resolved = false;
        self.scan_bucket_raw(bucket_idx, target_slot + 1, |slot, stem_bytes, raw_slot| {
            if slot == target_slot {
                crate::metadata::accession::format_decoded_accession_slot(
                    stem_bytes, raw_slot, sp_lookup, out,
                );
                resolved = true;
                false
            } else {
                true
            }
        });
        resolved
    }

    #[inline]
    pub(in crate::metadata) fn resolve_accession_into(
        &self,
        seq_id: SeqId,
        out: &mut String,
    ) -> bool {
        out.clear();
        let idx = seq_id.get() as usize;
        if idx >= self.data.header.num_seqs as usize {
            return false;
        }
        let Some((bucket_idx, target_slot)) = self.seq_to_acc_slot_entry(idx) else {
            return false;
        };
        self.resolve_accession_slot_into(bucket_idx, target_slot, out)
    }

    /// Reconstructs the exact accession string for `seq_id` in $O(1)$ time (`< 500 ns`) directly
    /// from `seq_to_acc_slot` and `acc_bucket_arena` without touching `HeaderPages` (`INV-P2-PROSE-DESC`).
    pub fn get_accession(&self, seq_id: SeqId) -> anyhow::Result<String> {
        let idx = seq_id.get() as usize;
        if idx >= self.data.header.num_seqs as usize {
            anyhow::bail!("SeqId {} out of bounds", seq_id.get());
        }
        let (bucket_idx, target_slot) = self
            .seq_to_acc_slot_entry(idx)
            .ok_or_else(|| anyhow::anyhow!("Missing seq_to_acc_slot for SeqId {}", seq_id.get()))?;
        let mut full_str = String::with_capacity(32);
        if self.resolve_accession_slot_into(bucket_idx, target_slot, &mut full_str) {
            Ok(full_str)
        } else {
            anyhow::bail!(
                "Failed to decode accession slot {target_slot} in bucket {bucket_idx} for SeqId {}",
                seq_id.get()
            )
        }
    }

    /// Decompresses the 128-sequence prose header page for `seq_id` and returns its description string
    /// (returning `Ok(String::new())` in $O(1)$ when `page_dir_count == 0`, `INV-P2-PROSE-DESC`).
    pub fn get_description(&self, seq_id: SeqId) -> anyhow::Result<String> {
        let idx = seq_id.get() as usize;
        if idx >= self.data.header.num_seqs as usize {
            anyhow::bail!("SeqId {} out of bounds", seq_id.get());
        }
        if self.data.pages.dir.is_empty() {
            return Ok(String::new());
        }
        self.with_seq_page_line(seq_id, |_, raw_desc| {
            if raw_desc.is_empty() {
                return String::new();
            }
            let needs_acc = find_rep_sentinel(raw_desc.as_bytes()).is_some();
            let acc_cow = if needs_acc {
                self.get_accession(seq_id).unwrap_or_default()
            } else {
                String::new()
            };
            self.expand_seq_description(seq_id, &acc_cow, raw_desc)
        })
    }

    /// Returns `(accession, description)` for `seq_id` (`INV-P2-PROSE-DESC`).
    pub fn get_header(&self, seq_id: SeqId) -> anyhow::Result<(String, String)> {
        let acc = self.get_accession(seq_id)?;
        if self.data.pages.dir.is_empty() {
            return Ok((acc, String::new()));
        }
        let desc = self.with_seq_page_line(seq_id, |_, raw_desc| {
            if raw_desc.is_empty() {
                String::new()
            } else {
                self.expand_seq_description(seq_id, &acc, raw_desc)
            }
        })?;
        Ok((acc, desc))
    }

    #[inline]
    fn expand_seq_description(&self, seq_id: SeqId, acc: &str, raw_desc: &str) -> String {
        let mut out = String::new();
        let _ = self.expand_seq_description_into(seq_id, acc, raw_desc, &mut out);
        if out.is_empty() && !raw_desc.is_empty() {
            raw_desc.to_string()
        } else {
            out
        }
    }

    #[inline]
    pub(in crate::metadata) fn expand_seq_description_into<'a>(
        &self,
        seq_id: SeqId,
        acc: &str,
        raw_desc: &'a str,
        out: &'a mut String,
    ) -> &'a str {
        let raw_bytes = raw_desc.as_bytes();
        let has_tax_sentinel = find_tax_sentinel(raw_bytes).is_some();
        let has_rep_sentinel = find_rep_sentinel(raw_bytes).is_some();
        if !has_tax_sentinel && !has_rep_sentinel {
            out.clear();
            return raw_desc;
        }
        let tax_id_and_org = has_tax_sentinel
            .then(|| self.seq_tax_id_and_rank(seq_id))
            .flatten()
            .and_then(|(tid, maybe_rank)| {
                let org = match maybe_rank {
                    Some(rank_idx) => self
                        .data
                        .tax
                        .organism_names
                        .get(&self.data.raw_bytes[..], rank_idx),
                    None => self.tax_organism_name(tid),
                }?;
                (!org.is_empty()).then_some((tid, org))
            });
        expand_normalized_description_into(acc, raw_desc, tax_id_and_org, out);
        out.as_str()
    }

    #[inline]
    pub(in crate::metadata) const fn has_seq_tax_sidecar(&self) -> bool {
        !self.data.tax.seq_tax_u16.is_empty() || !self.data.tax.seq_tax_u32.is_empty()
    }

    #[inline]
    pub(in crate::metadata) fn seq_tax_rank_idx(&self, seq_raw: u32) -> Option<usize> {
        let idx = seq_raw as usize;
        let tax_count = self.data.tax.tax_dir.len();
        if self.data.tax.seq_tax_u16.is_empty() {
            let rank = self
                .data
                .tax
                .seq_tax_u32
                .get_pod(&self.data.raw_bytes, idx)?;
            let rank_idx = usize::try_from(rank.checked_sub(1)?).ok()?;
            (rank_idx < tax_count).then_some(rank_idx)
        } else {
            let rank = self
                .data
                .tax
                .seq_tax_u16
                .get_pod(&self.data.raw_bytes, idx)?;
            let rank_idx = usize::from(rank.checked_sub(1)?);
            (rank_idx < tax_count).then_some(rank_idx)
        }
    }

    #[inline]
    fn seq_tax_id_and_rank(&self, seq_id: SeqId) -> Option<(TaxId, Option<usize>)> {
        let rank_idx = self.seq_tax_rank_idx(seq_id.get())?;
        let raw = self.tax_dir_entry(rank_idx)?.key_id;
        Some((TaxId::new(raw)?, Some(rank_idx)))
    }

    #[inline]
    pub(in crate::metadata) fn seq_tax_organism_bytes(&self, seq_id: SeqId) -> Option<&[u8]> {
        let rank_idx = self.seq_tax_rank_idx(seq_id.get())?;
        let bytes = self
            .data
            .tax
            .organism_names
            .get_bytes(&self.data.raw_bytes[..], rank_idx)?;
        (!bytes.is_empty()).then_some(bytes)
    }

    /// Returns the `TaxId` for `seq_id` in $O(1)$ time (niche-optimized 4-byte `Option<TaxId>`).
    #[inline]
    #[must_use]
    pub fn seq_tax_id(&self, seq_id: SeqId) -> Option<TaxId> {
        self.seq_tax_id_and_rank(seq_id).map(|(tid, _)| tid)
    }

    #[inline]
    fn tax_dfs_rank_at(&self, rank_idx: usize) -> Option<u32> {
        self.data
            .tax
            .aux
            .dfs_ranks
            .get_pod(&self.data.raw_bytes, rank_idx)
    }

    #[inline]
    fn tax_species_id_at(&self, rank_idx: usize) -> Option<TaxId> {
        self.data
            .tax
            .aux
            .species_lut
            .get_pod(&self.data.raw_bytes, rank_idx)
            .and_then(TaxId::new)
    }

    /// Returns the species-normalized `TaxId` for `seq_id` in $O(1)$ time via Section 4's
    /// `tax_rank_to_species_id` LUT (`0` parent hops) when `META_FLAG_TAX_SPECIES_LUT` is set,
    /// falling back to `TaxPvtaxView::normalize_to_species` (`RM-103`, `INV-MULTIMER-SPECIES-LUT`).
    #[inline]
    #[must_use]
    pub fn species_tax_id_for_seq(&self, seq_id: SeqId) -> Option<TaxId> {
        let rank_idx = self.seq_tax_rank_idx(seq_id.get())?;
        if self.has_tax_species_lut() {
            return self.tax_species_id_at(rank_idx);
        }
        let raw = self.tax_dir_entry(rank_idx)?.key_id;
        let raw_tid = TaxId::new(raw)?;
        Some(
            self.data
                .taxonomy
                .as_ref()
                .and_then(|pvtax| pvtax.normalize_to_species(raw_tid))
                .unwrap_or(raw_tid),
        )
    }

    /// Maps an inclusive `DfsRank` clade interval `[subtree_start_rank, subtree_end_rank]` to the
    /// half-open `0`-based `tax_dir` index range `rank_lo..rank_hi` in $O(\log U)$ time via two
    /// binary searches over `tax_dir_dfs_ranks` (`RM-101`, `INV-PVTAX-DFS-RANK-JOIN`).
    ///
    /// Returns `None` if `META_FLAG_DFS_RANK_ORDERED_TAX` is not set on this `MetadataArena`.
    #[inline]
    #[must_use]
    pub fn tax_dir_rank_range(
        &self,
        subtree_start_rank: u32,
        subtree_end_rank: u32,
    ) -> Option<Range<usize>> {
        if !self.has_dfs_rank_ordered_tax() {
            return None;
        }
        if subtree_start_rank > subtree_end_rank {
            return Some(0..0);
        }
        let count = self.data.tax.aux.dfs_ranks.len();
        let (mut left, mut right) = (0usize, count);
        while left < right {
            let mid = left + (right - left) / 2;
            let dfs = self.tax_dfs_rank_at(mid)?;
            if dfs < subtree_start_rank {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        let rank_lo = left;
        let (mut left_hi, mut right_hi) = (rank_lo, count);
        while left_hi < right_hi {
            let mid = left_hi + (right_hi - left_hi) / 2;
            let dfs = self.tax_dfs_rank_at(mid)?;
            if dfs <= subtree_end_rank {
                left_hi = mid + 1;
            } else {
                right_hi = mid;
            }
        }
        Some(rank_lo..left_hi)
    }

    fn find_tax_dir_entry(&self, tax_id: TaxId) -> Option<(BitmapIndexEntryV2, usize)> {
        let raw_key = tax_id.get();
        if !self.has_dfs_rank_ordered_tax() {
            return self.binary_search_bitmap_dir_with_rank(&self.data.tax.tax_dir, raw_key);
        }
        let target_dfs = self
            .data
            .taxonomy
            .as_ref()
            .and_then(|pvtax| pvtax.dfs_rank(tax_id))
            .map_or(u32::MAX, crate::taxonomy::DfsRank::get);
        let tax_dir_count = self.data.tax.tax_dir.len();
        let (mut left, mut right) = (0usize, tax_dir_count);
        while left < right {
            let mid = left + (right - left) / 2;
            let mid_dfs = self.tax_dfs_rank_at(mid)?;
            let entry = self.tax_dir_entry(mid)?;
            match (mid_dfs, entry.key_id).cmp(&(target_dfs, raw_key)) {
                std::cmp::Ordering::Less => left = mid + 1,
                std::cmp::Ordering::Greater => right = mid,
                std::cmp::Ordering::Equal => return Some((entry, mid)),
            }
        }
        if self.data.taxonomy.is_none() {
            for idx in 0..tax_dir_count {
                let entry = self.tax_dir_entry(idx)?;
                if entry.key_id == raw_key {
                    return Some((entry, idx));
                }
            }
        }
        None
    }

    /// Resolves `Option<TaxId>` for `seq_id` using a caller-maintained [`SeqTaxRankCache`] to
    /// skip `tax_dir` entry reads when consecutive sequences share the same 1-based taxon rank.
    #[inline]
    #[must_use]
    pub fn seq_tax_id_cached(&self, seq_id: SeqId, cache: &mut SeqTaxRankCache) -> Option<TaxId> {
        let rank_idx = self.seq_tax_rank_idx(seq_id.get())?;
        let rank_nz = u32::try_from(rank_idx)
            .ok()
            .and_then(|r| r.checked_add(1))
            .and_then(NonZeroU32::new)?;
        if cache.rank_idx_plus_one == Some(rank_nz) {
            return cache.tax_id;
        }
        let tax_id = self
            .tax_dir_entry(rank_idx)
            .and_then(|e| TaxId::new(e.key_id));
        cache.rank_idx_plus_one = Some(rank_nz);
        cache.tax_id = tax_id;
        tax_id
    }

    #[inline]
    pub(in crate::metadata) fn tax_organism_name_by_rank(&self, rank_idx: usize) -> Option<&str> {
        let org = self
            .data
            .tax
            .organism_names
            .get(&self.data.raw_bytes[..], rank_idx)?;
        (!org.is_empty()).then_some(org)
    }

    /// Returns the canonical organism name (e.g. `"Homo sapiens"`) for `tax_id` in $O(\log N_{\text{tax}})$
    /// zero-copy time directly from Section 4's `tax_organism_names` CSR dictionary.
    #[must_use]
    pub fn tax_organism_name(&self, tax_id: TaxId) -> Option<&str> {
        if self.data.tax.organism_names.is_empty()
            || tax_id.get() >= crate::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE
        {
            return None;
        }
        let (_, rank_idx) = self.find_tax_dir_entry(tax_id)?;
        self.tax_organism_name_by_rank(rank_idx)
    }

    /// Formats a canonical display label (`"<Organism> (<TaxId>)"`, `"UniProt:<Mnemonic> (<TaxId>)"`, or `"TaxId:<TaxId>"`)
    /// for `tax_id` using `tax_organism_names` with fallback to [`crate::metadata::CANONICAL_UNIPROT_ORGANISMS`]
    /// and synthetic base-36 mnemonic decoding.
    #[must_use]
    pub fn taxon_display_label(&self, tax_id: TaxId) -> String {
        let raw = tax_id.get();
        if let Some(org_name) = self
            .tax_organism_name(tax_id)
            .or_else(|| {
                self.data
                    .taxonomy
                    .as_ref()
                    .and_then(|pvtax| pvtax.scientific_name(tax_id))
            })
            .or_else(|| crate::metadata::canonical_organism_name_for_tax_id(tax_id))
        {
            return format!("{org_name} ({raw})");
        }
        if let Some(mnemonic) = crate::metadata::decode_synthetic_mnemonic_tax_id(tax_id) {
            return format!("UniProt:{mnemonic} ({raw})");
        }
        format!("TaxId:{raw}")
    }

    /// Evaluates a taxonomic clade selector (`clade = 'Mammalia'`, `clade_id = 40674`) into a
    /// cached `Arc<RoaringBitmap>` of matching `SeqId`s (`RM-89`, `INV-RM89-CLADE-EVAL-2`).
    ///
    /// # Errors
    /// Returns an actionable error if no companion `tax.pvtax` side-table is attached to this vault.
    pub fn eval_clade_bitmap(
        &self,
        selector: &crate::taxonomy::CladeSelector,
    ) -> anyhow::Result<Arc<RoaringBitmap>> {
        self.eval_clade_bitmap_with_fallback(selector, None)
    }

    /// Evaluates a taxonomic clade selector using either this index's attached `tax.pvtax` or an
    /// explicit `fallback_pvtax` (e.g. propagated from a parent `.pvault` to `.p3d.p1d`).
    ///
    /// # Errors
    /// Returns an actionable error if neither this index nor `fallback_pvtax` provides `tax.pvtax`.
    pub fn eval_clade_bitmap_with_fallback(
        &self,
        selector: &crate::taxonomy::CladeSelector,
        fallback_pvtax: Option<&crate::taxonomy::TaxPvtaxView>,
    ) -> anyhow::Result<Arc<RoaringBitmap>> {
        let Some(pvtax) = self.data.taxonomy.as_deref().or(fallback_pvtax) else {
            anyhow::bail!(
                "Cannot evaluate clade filter {selector:?}: no companion tax.pvtax taxonomy side-table is loaded for this vault. Run `pvault ingest-taxonomy` to build data/tax.pvtax."
            );
        };
        let Some((clade_tax_id, euler, _sci_name)) = pvtax.resolve_clade(selector) else {
            return Ok(Arc::new(RoaringBitmap::new()));
        };
        for (sk_id, sk_bm) in self.superkingdom_bitmaps() {
            if *sk_id == clade_tax_id {
                return Ok(Arc::clone(sk_bm));
            }
        }
        let cache_key = BitmapCacheKey::for_clade(clade_tax_id);
        if let Some(cached) = self.hot_bitmaps.get(cache_key) {
            return Ok(cached);
        }

        let (plan, rank_bitset) = self.build_clade_eval_plan(pvtax, euler);
        let bm = self.execute_clade_eval_plan(plan, &rank_bitset);
        let arc = Arc::new(bm);
        if arc.serialized_size() <= BoundedBitmapCache::MAX_CACHEABLE_CLADE_SERIALIZED_BYTES {
            self.hot_bitmaps.insert(cache_key, Arc::clone(&arc));
        }
        Ok(arc)
    }

    /// Filters a candidate `RoaringBitmap` against a single [`crate::taxonomy::CladeSelector`] without
    /// cloning multi-megabyte cached clade bitmaps or triggering a full-vault clade union when `candidates`
    /// is already selective (`<= 65,536` sequences) and `seq_tax` + `DFS` rank ordering are available.
    ///
    /// # Errors
    /// Returns an actionable error if no companion `tax.pvtax` side-table is attached to this vault.
    pub fn try_filter_candidates_by_clade(
        &self,
        candidates: &RoaringBitmap,
        selector: &crate::taxonomy::CladeSelector,
        invert: bool,
    ) -> anyhow::Result<Option<RoaringBitmap>> {
        const SMALL_CANDIDATE_CLADE_PROBE_CAP: u64 = 65_536;

        let Some(pvtax) = self.data.taxonomy.as_ref() else {
            anyhow::bail!(
                "Cannot evaluate clade filter {selector:?}: no companion tax.pvtax taxonomy side-table is loaded for this vault. Run `pvault ingest-taxonomy` to build data/tax.pvtax."
            );
        };
        if candidates.is_empty() {
            return Ok(Some(RoaringBitmap::new()));
        }
        let Some((clade_tax_id, euler, _)) = pvtax.resolve_clade(selector) else {
            return Ok(Some(if invert {
                candidates.clone()
            } else {
                RoaringBitmap::new()
            }));
        };
        if let Some(sks) = self.superkingdom_bitmaps.get()
            && let Some((_, sk_bm)) = sks.iter().find(|(id, _)| *id == clade_tax_id)
        {
            return Ok(Some(if invert {
                candidates - sk_bm.as_ref()
            } else {
                candidates & sk_bm.as_ref()
            }));
        }
        if let Some(cached) = self
            .hot_bitmaps
            .get(BitmapCacheKey::for_clade(clade_tax_id))
        {
            return Ok(Some(if invert {
                candidates - cached.as_ref()
            } else {
                candidates & cached.as_ref()
            }));
        }
        if self.has_dfs_rank_ordered_tax()
            && self.has_seq_tax_sidecar()
            && candidates.len() <= SMALL_CANDIDATE_CLADE_PROBE_CAP
            && let Some(rank_range) = self.tax_dir_rank_range(euler.start.get(), euler.end.get())
        {
            return Ok(Some(self.filter_candidates_by_tax_rank_range(
                candidates, rank_range, invert,
            )));
        }
        Ok(None)
    }

    fn filter_candidates_by_tax_rank_range(
        &self,
        candidates: &RoaringBitmap,
        rank_range: Range<usize>,
        invert: bool,
    ) -> RoaringBitmap {
        if rank_range.is_empty() {
            return if invert {
                candidates.clone()
            } else {
                RoaringBitmap::new()
            };
        }
        let mut run_bm = crate::metadata::builder::MonotonicRunBitmap::new();
        for seq_raw in candidates {
            let in_clade = self
                .seq_tax_rank_idx(seq_raw)
                .is_some_and(|rank_idx| rank_range.contains(&rank_idx));
            if in_clade != invert {
                run_bm.push_monotonic(seq_raw);
            }
        }
        run_bm.into_bitmap()
    }

    fn build_clade_eval_plan(
        &self,
        pvtax: &crate::taxonomy::TaxPvtaxView,
        euler: crate::taxonomy::EulerInterval,
    ) -> (crate::taxonomy::CladeEvalPlan, Vec<u64>) {
        let planar_bytes = if !self.data.tax.seq_tax_u16.is_empty() {
            (self.data.tax.seq_tax_u16.len() as u64).saturating_mul(2)
        } else if !self.data.tax.seq_tax_u32.is_empty() {
            (self.data.tax.seq_tax_u32.len() as u64).saturating_mul(4)
        } else {
            0
        };
        if let Some(rank_range) = self.tax_dir_rank_range(euler.start.get(), euler.end.get()) {
            let match_count = rank_range.len();
            if match_count == 0 {
                return (crate::taxonomy::CladeEvalPlan::Empty, Vec::new());
            }
            if match_count == 1 {
                return (
                    crate::taxonomy::CladeEvalPlan::SingleTaxon(rank_range.start),
                    Vec::new(),
                );
            }
            let mut total_bitmap_bytes = 0u64;
            for rank_idx in rank_range.clone() {
                if let Some(entry) = self.tax_dir_entry(rank_idx) {
                    total_bitmap_bytes =
                        total_bitmap_bytes.saturating_add(u64::from(entry.byte_len));
                }
            }
            if match_count > 512
                && planar_bytes > 0
                && total_bitmap_bytes.saturating_mul(8) >= planar_bytes
            {
                return (
                    crate::taxonomy::CladeEvalPlan::DensePlanarScan(euler),
                    Vec::new(),
                );
            }
            return (
                crate::taxonomy::CladeEvalPlan::SparseMultiUnion(rank_range.collect()),
                Vec::new(),
            );
        }

        let max_real_tax_id = pvtax.max_tax_id();
        let n_tax = self.tax_dir_count();
        let mut matching_ranks = Vec::new();
        let mut total_bitmap_bytes = 0u64;
        for rank_idx in 0..n_tax {
            let Some(entry) = self.tax_dir_entry(rank_idx) else {
                break;
            };
            if entry.key_id > max_real_tax_id {
                continue;
            }
            if let Some(tid) = TaxId::new(entry.key_id)
                && let Some(dfs) = pvtax.dfs_rank(tid)
                && euler.contains(dfs)
            {
                matching_ranks.push(rank_idx);
                total_bitmap_bytes = total_bitmap_bytes.saturating_add(u64::from(entry.byte_len));
            }
        }
        let use_dense_scan = matching_ranks.len() > 512
            && planar_bytes > 0
            && total_bitmap_bytes.saturating_mul(8) >= planar_bytes;
        let bits = if use_dense_scan {
            let mut bits = vec![0u64; (n_tax + 1).div_ceil(64)];
            for &rank_idx in &matching_ranks {
                let r1 = rank_idx + 1;
                bits[r1 >> 6] |= 1u64 << (r1 & 63);
            }
            bits
        } else {
            Vec::new()
        };
        let plan = if matching_ranks.is_empty() {
            crate::taxonomy::CladeEvalPlan::Empty
        } else if matching_ranks.len() == 1 {
            crate::taxonomy::CladeEvalPlan::SingleTaxon(matching_ranks[0])
        } else if use_dense_scan {
            crate::taxonomy::CladeEvalPlan::DensePlanarScan(euler)
        } else {
            crate::taxonomy::CladeEvalPlan::SparseMultiUnion(matching_ranks)
        };
        (plan, bits)
    }

    fn scan_clade_planar_range(&self, rank_range: Range<usize>) -> RoaringBitmap {
        let Ok(r1_lo) = u32::try_from(rank_range.start + 1) else {
            return RoaringBitmap::new();
        };
        let Ok(r1_hi) = u32::try_from(rank_range.end) else {
            return RoaringBitmap::new();
        };
        let mut run_bm = crate::metadata::builder::MonotonicRunBitmap::new();
        if let Some(slice) = self.data.tax.seq_tax_u16.raw_bytes(&self.data.raw_bytes) {
            let lo_u16 = u16::try_from(r1_lo).unwrap_or(u16::MAX);
            let hi_u16 = u16::try_from(r1_hi).unwrap_or(u16::MAX);
            for (seq_idx, chunk) in slice.as_chunks::<2>().0.iter().enumerate() {
                let r1 = u16::from_le_bytes(*chunk);
                if r1 >= lo_u16 && r1 <= hi_u16 {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "seq_idx < num_seqs <= u32::MAX"
                    )]
                    run_bm.push_monotonic(seq_idx as u32);
                }
            }
        } else if let Some(slice) = self.data.tax.seq_tax_u32.raw_bytes(&self.data.raw_bytes) {
            for (seq_idx, chunk) in slice.as_chunks::<4>().0.iter().enumerate() {
                let r1 = u32::from_le_bytes(*chunk);
                if r1 >= r1_lo && r1 <= r1_hi {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "seq_idx < num_seqs <= u32::MAX"
                    )]
                    run_bm.push_monotonic(seq_idx as u32);
                }
            }
        }
        run_bm.into_bitmap()
    }

    fn execute_clade_eval_plan(
        &self,
        plan: crate::taxonomy::CladeEvalPlan,
        rank_bitset: &[u64],
    ) -> RoaringBitmap {
        match plan {
            crate::taxonomy::CladeEvalPlan::Empty => RoaringBitmap::new(),
            crate::taxonomy::CladeEvalPlan::SingleTaxon(rank_idx) => {
                self.bitmap_for_tax_rank(rank_idx).unwrap_or_default()
            }
            crate::taxonomy::CladeEvalPlan::SparseMultiUnion(ranks) => {
                use roaring::MultiOps;
                if ranks.len() >= 256 {
                    ranks
                        .par_chunks(64)
                        .filter_map(|chunk| {
                            let mut bms: Vec<RoaringBitmap> = chunk
                                .iter()
                                .filter_map(|&r| self.bitmap_for_tax_rank(r))
                                .collect();
                            match bms.len() {
                                0 => None,
                                1 => bms.pop(),
                                _ => Some(bms.union()),
                            }
                        })
                        .reduce(RoaringBitmap::new, |mut acc, bm| {
                            acc |= bm;
                            acc
                        })
                } else {
                    let mut bitmaps: Vec<RoaringBitmap> = ranks
                        .into_iter()
                        .filter_map(|r| self.bitmap_for_tax_rank(r))
                        .collect();
                    match bitmaps.len() {
                        0 => RoaringBitmap::new(),
                        1 => bitmaps.pop().unwrap_or_default(),
                        _ => bitmaps.union(),
                    }
                }
            }
            crate::taxonomy::CladeEvalPlan::DensePlanarScan(interval) => {
                if let Some(rank_range) =
                    self.tax_dir_rank_range(interval.start.get(), interval.end.get())
                {
                    return self.scan_clade_planar_range(rank_range);
                }
                let mut run_bm = crate::metadata::builder::MonotonicRunBitmap::new();
                if let Some(slice) = self.data.tax.seq_tax_u16.raw_bytes(&self.data.raw_bytes) {
                    for (seq_idx, chunk) in slice.as_chunks::<2>().0.iter().enumerate() {
                        let r1 = usize::from(u16::from_le_bytes(*chunk));
                        if r1 > 0 && (rank_bitset[r1 >> 6] & (1u64 << (r1 & 63))) != 0 {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "seq_idx < num_seqs <= u32::MAX"
                            )]
                            run_bm.push_monotonic(seq_idx as u32);
                        }
                    }
                } else if let Some(slice) =
                    self.data.tax.seq_tax_u32.raw_bytes(&self.data.raw_bytes)
                {
                    for (seq_idx, chunk) in slice.as_chunks::<4>().0.iter().enumerate() {
                        let r1 = u32::from_le_bytes(*chunk) as usize;
                        if r1 > 0 && (rank_bitset[r1 >> 6] & (1u64 << (r1 & 63))) != 0 {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "seq_idx < num_seqs <= u32::MAX"
                            )]
                            run_bm.push_monotonic(seq_idx as u32);
                        }
                    }
                }
                run_bm.into_bitmap()
            }
        }
    }

    #[inline]
    fn bitmap_slice_for_entry(&self, entry: BitmapIndexEntryV2) -> Option<&[u8]> {
        let rel_offset = usize::try_from(entry.offset).ok()?;
        let start = self
            .data
            .family
            .bitmap_arena_span
            .start
            .checked_add(rel_offset)?;
        let end = start.checked_add(entry.byte_len as usize)?;
        if end > self.data.family.bitmap_arena_span.end {
            return None;
        }
        self.data.raw_bytes.get(start..end)
    }

    #[inline]
    fn deserialize_non_run_bitmap(slice: &[u8]) -> Option<RoaringBitmap> {
        const ROARING_SERIAL_COOKIE_WITH_RUNS: u16 = 12347;
        let mut bm = RoaringBitmap::deserialize_unchecked_from(slice).ok()?;
        let has_runs = slice
            .first_chunk::<2>()
            .is_none_or(|&lo| u16::from_le_bytes(lo) == ROARING_SERIAL_COOKIE_WITH_RUNS);
        if has_runs {
            bm.remove_run_compression();
        }
        Some(bm)
    }

    #[inline]
    fn deserialize_entry_bitmap(&self, entry: BitmapIndexEntryV2) -> Option<RoaringBitmap> {
        Self::deserialize_non_run_bitmap(self.bitmap_slice_for_entry(entry)?)
    }

    fn deserialize_dir_bitmap_arc_cached(
        &self,
        cache_key: BitmapCacheKey,
        dir: &PodSectionSpan<BitmapIndexEntryV2>,
        key: u32,
    ) -> Option<Arc<RoaringBitmap>> {
        if let Some(cached) = self.hot_bitmaps.get(cache_key) {
            return Some(cached);
        }
        let (entry, _) = self.binary_search_bitmap_dir_with_rank(dir, key)?;
        let raw_slice = self.bitmap_slice_for_entry(entry)?;
        let bm = Arc::new(Self::deserialize_non_run_bitmap(raw_slice)?);
        if raw_slice.len() <= BoundedBitmapCache::MAX_CACHEABLE_SERIALIZED_BYTES {
            self.hot_bitmaps.insert(cache_key, Arc::clone(&bm));
        }
        Some(bm)
    }

    fn binary_search_bitmap_dir_with_rank(
        &self,
        dir: &PodSectionSpan<BitmapIndexEntryV2>,
        key: u32,
    ) -> Option<(BitmapIndexEntryV2, usize)> {
        let (mut left, mut right) = (0usize, dir.len());
        while left < right {
            let mid = left + (right - left) / 2;
            let entry = dir.get_pod(&self.data.raw_bytes, mid)?;
            match entry.key_id.cmp(&key) {
                std::cmp::Ordering::Less => left = mid + 1,
                std::cmp::Ordering::Greater => right = mid,
                std::cmp::Ordering::Equal => return Some((entry, mid)),
            }
        }
        None
    }

    /// Returns a shared `Arc<RoaringBitmap>` of `SeqId`s belonging to `tax_id` in $O(1)$ time on cache
    /// hit or $O(\log K)$ on first access, caching bitmaps `<= 256 KiB` in [`BoundedBitmapCache`].
    #[must_use]
    pub fn bitmap_for_tax_arc(&self, tax_id: TaxId) -> Option<Arc<RoaringBitmap>> {
        let cache_key = BitmapCacheKey::for_tax(tax_id);
        if let Some(cached) = self.hot_bitmaps.get(cache_key) {
            return Some(cached);
        }
        let (entry, _) = self.find_tax_dir_entry(tax_id)?;
        let raw_slice = self.bitmap_slice_for_entry(entry)?;
        let bm = Arc::new(Self::deserialize_non_run_bitmap(raw_slice)?);
        if raw_slice.len() <= BoundedBitmapCache::MAX_CACHEABLE_SERIALIZED_BYTES {
            self.hot_bitmaps.insert(cache_key, Arc::clone(&bm));
        }
        Some(bm)
    }

    /// Decodes the `RoaringBitmap` of `SeqId`s belonging to `tax_id` on demand in $O(\log K)$ time.
    #[must_use]
    pub fn bitmap_for_tax(&self, tax_id: TaxId) -> Option<RoaringBitmap> {
        let arc = self.bitmap_for_tax_arc(tax_id)?;
        Some(Arc::unwrap_or_clone(arc))
    }

    /// Decodes the `RoaringBitmap` for sorted `tax_dir` rank `rank_idx` in $O(1)$ directory lookup time
    /// without running binary search or polluting [`BoundedBitmapCache`].
    #[inline]
    #[must_use]
    pub fn bitmap_for_tax_rank(&self, rank_idx: usize) -> Option<RoaringBitmap> {
        let entry = self.tax_dir_entry(rank_idx)?;
        self.deserialize_entry_bitmap(entry)
    }

    /// Borrows a zero-copy [`pvault_core::roaring_view::RoaringView`] for sorted `tax_dir` rank
    /// `rank_idx` directly from the `mmap`'d bitmap arena with **zero heap allocation**.
    #[inline]
    #[must_use]
    pub fn tax_bitmap_view_by_rank(
        &self,
        rank_idx: usize,
    ) -> Option<pvault_core::roaring_view::RoaringView<'_>> {
        let entry = self.tax_dir_entry(rank_idx)?;
        let slice = self.bitmap_slice_for_entry(entry)?;
        pvault_core::roaring_view::RoaringView::parse(slice)
    }

    /// Computes the exact sequence count (`u64`) for sorted `tax_dir` rank `rank_idx` directly from the
    /// serialized Roaring container header in $O(\text{containers})$ time with **zero heap allocation**
    /// (`INV-ROARING-HEADER-CARDINALITY`).
    #[inline]
    #[must_use]
    pub fn tax_bitmap_cardinality_by_rank(&self, rank_idx: usize) -> Option<u64> {
        let entry = self.tax_dir_entry(rank_idx)?;
        roaring_serialized_cardinality(self.bitmap_slice_for_entry(entry)?)
    }

    /// Checks in $O(\log C_{\text{containers}})$ time with **zero heap allocation** whether the
    /// serialized `RoaringBitmap` at sorted `tax_dir` rank `rank_idx` contains any container in
    /// `key_range` (`INV-ROARING-HEADER-KEY-MONOTONIC`).
    #[inline]
    #[must_use]
    pub fn tax_bitmap_has_key_range_by_rank(
        &self,
        rank_idx: usize,
        key_range: RoaringKeyRange,
    ) -> bool {
        let Some(entry) = self.tax_dir_entry(rank_idx) else {
            return false;
        };
        let Some(slice) = self.bitmap_slice_for_entry(entry) else {
            return false;
        };
        roaring_serialized_has_key_in_range(slice, key_range)
    }

    /// Returns `(total_vault_cardinality, rank_idx_u32)` pairs sorted in descending order of
    /// `total_vault_cardinality` (with ascending `rank_idx` tie-breaker) for Zipf branch-and-bound
    /// top-$K$ taxonomy counting (`INV-P3-SUMMARY-AND-FUSED-EVAL`).
    ///
    /// When `has_seq_tax_sidecar()` is true, branch-and-bound never probes beyond
    /// [`Self::CACHED_TOP_TAX_BITMAPS`] (`128`) and only inspects `cutoff` up to
    /// `2 * CACHED_TOP_TAX_BITMAPS` (`256`), so `select_nth_unstable_by` retains only the top
    /// `257` entries (`2 KiB` instead of `12.1 MB` for `1.52M` taxa in `uniref30_2601`).
    #[inline]
    pub(in crate::metadata) fn tax_desc_cardinality_order(&self) -> &[(u32, u32)] {
        self.tax_desc_cardinality_order.get_or_init(|| {
            let n = self.tax_dir_count();
            let extract_pair = |rank_idx: usize| -> Option<(u32, u32)> {
                let card = u32::try_from(self.tax_bitmap_cardinality_by_rank(rank_idx)?)
                    .unwrap_or(u32::MAX);
                let rank_u32 = u32::try_from(rank_idx).ok()?;
                (card > 0).then_some((card, rank_u32))
            };
            let mut pairs: Vec<(u32, u32)> = if n >= 65_536 {
                (0..n).into_par_iter().filter_map(extract_pair).collect()
            } else {
                (0..n).filter_map(extract_pair).collect()
            };
            let cmp_desc =
                |a: &(u32, u32), b: &(u32, u32)| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1));
            let retain_cap = Self::CACHED_TOP_TAX_BITMAPS * 2 + 1;
            if self.has_seq_tax_sidecar() && pairs.len() > retain_cap {
                pairs.select_nth_unstable_by(retain_cap - 1, cmp_desc);
                pairs.truncate(retain_cap);
            }
            pairs.sort_unstable_by(cmp_desc);
            Arc::from(pairs)
        })
    }

    /// Returns a cached reference to the deserialized `RoaringBitmap` for the `desc_pos`-th largest
    /// taxon (`desc_pos < CACHED_TOP_TAX_BITMAPS`) without per-query allocation or deserialization.
    #[inline]
    pub(in crate::metadata) fn top_tax_bitmap_at_desc_pos(
        &self,
        desc_pos: usize,
        rank_idx: usize,
    ) -> Option<&RoaringBitmap> {
        let slots = self.top_tax_bitmaps.get_or_init(|| {
            let cap = self.tax_dir_count().min(Self::CACHED_TOP_TAX_BITMAPS);
            let vec: Vec<OnceLock<RoaringBitmap>> = (0..cap).map(|_| OnceLock::new()).collect();
            Arc::from(vec)
        });
        let slot = slots.get(desc_pos)?;
        Some(slot.get_or_init(|| self.bitmap_for_tax_rank(rank_idx).unwrap_or_default()))
    }

    #[inline]
    #[must_use]
    pub const fn family_dir_count(&self) -> usize {
        self.data.family.family_dir.len()
    }

    #[inline]
    pub(in crate::metadata) fn family_dir_entry(&self, idx: usize) -> Option<BitmapIndexEntryV2> {
        self.data
            .family
            .family_dir
            .get_pod(&self.data.raw_bytes, idx)
    }

    /// Checks in $O(\log C_{\text{containers}})$ time with **zero heap allocation** whether the
    /// serialized `RoaringBitmap` at sorted `family_dir` rank `rank_idx` contains any container in
    /// `key_range` (`INV-ROARING-HEADER-KEY-MONOTONIC`).
    #[inline]
    #[must_use]
    pub fn family_bitmap_has_key_range_by_rank(
        &self,
        rank_idx: usize,
        key_range: RoaringKeyRange,
    ) -> bool {
        let Some(entry) = self.family_dir_entry(rank_idx) else {
            return false;
        };
        let Some(slice) = self.bitmap_slice_for_entry(entry) else {
            return false;
        };
        roaring_serialized_has_key_in_range(slice, key_range)
    }

    /// Decodes `(FamilyId, RoaringBitmap)` for sorted `family_dir` rank `rank_idx` in $O(1)$
    /// directory lookup time without binary search or polluting [`BoundedBitmapCache`].
    #[inline]
    #[must_use]
    pub fn bitmap_for_family_rank(&self, rank_idx: usize) -> Option<(FamilyId, RoaringBitmap)> {
        let entry = self.family_dir_entry(rank_idx)?;
        let fid = FamilyId::new(entry.key_id)?;
        let bm = self.deserialize_entry_bitmap(entry)?;
        Some((fid, bm))
    }

    /// Returns a shared `Arc<RoaringBitmap>` of `SeqId`s belonging to `family_id` when `family_dir`
    /// is present (`GeneralDisjointBitmaps` mode), caching bitmaps `<= 256 KiB` in [`BoundedBitmapCache`].
    #[must_use]
    pub fn bitmap_for_family_arc(&self, family_id: FamilyId) -> Option<Arc<RoaringBitmap>> {
        self.deserialize_dir_bitmap_arc_cached(
            BitmapCacheKey::for_family(family_id),
            &self.data.family.family_dir,
            family_id.get(),
        )
    }

    /// Decodes the `RoaringBitmap` of `SeqId`s belonging to `family_id` on demand in $O(\log F)$ time
    /// when `family_dir` is present (`GeneralDisjointBitmaps` mode).
    #[must_use]
    pub fn bitmap_for_family(&self, family_id: FamilyId) -> Option<RoaringBitmap> {
        let arc = self.bitmap_for_family_arc(family_id)?;
        Some(Arc::unwrap_or_clone(arc))
    }

    /// Resolves a family accession/name (e.g. `"PF00001"` or versioned `"PF00001.25"`) to its `FamilyId`
    /// in $O(\log N)$ time via zero-allocation binary search over `family_name_order`.
    #[must_use]
    pub fn resolve_family_name(&self, name: &str) -> Option<FamilyId> {
        let order_len = self.data.family.family_name_order.len();
        if order_len == 0 {
            return None;
        }
        let (query_stem, raw_all) = (family_stem(name), &self.data.raw_bytes[..]);
        let (mut left, mut right) = (0usize, order_len);
        while left < right {
            let mid = left + (right - left) / 2;
            let fam_idx = self.family_order_entry(mid)? as usize;
            let cand_name = self.data.family.family_names.get(raw_all, fam_idx)?;
            if cmp_ascii_case_insensitive(family_stem(cand_name), query_stem).is_lt() {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        let mut first_stem_match: Option<FamilyId> = None;
        for pos in left..order_len {
            let fam_idx = self.family_order_entry(pos)?;
            let cand_name = self
                .data
                .family
                .family_names
                .get(raw_all, fam_idx as usize)?;
            if !family_stem(cand_name).eq_ignore_ascii_case(query_stem) {
                break;
            }
            first_stem_match = first_stem_match.or_else(|| FamilyId::new(fam_idx));
            if cand_name.eq_ignore_ascii_case(name) {
                return FamilyId::new(fam_idx);
            }
        }
        first_stem_match
    }

    /// Resolves all `FamilyId`s matching a secondary accession or family name (exact or stem match)
    /// in $O(\log N + k)$ time over `family_name_order` (`INV-P3-SECONDARY-ACC`).
    #[must_use]
    pub fn resolve_all_family_names(&self, name: &str) -> Vec<FamilyId> {
        let mut out = Vec::new();
        let order_len = self.data.family.family_name_order.len();
        if order_len == 0 {
            return out;
        }
        let (query_stem, raw_all) = (family_stem(name), &self.data.raw_bytes[..]);
        let (mut left, mut right) = (0usize, order_len);
        while left < right {
            let mid = left + (right - left) / 2;
            let Some(fam_idx) = self.family_order_entry(mid) else {
                break;
            };
            let Some(cand_name) = self.data.family.family_names.get(raw_all, fam_idx as usize)
            else {
                break;
            };
            if cmp_ascii_case_insensitive(family_stem(cand_name), query_stem).is_lt() {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        for pos in left..order_len {
            let Some(fam_idx) = self.family_order_entry(pos) else {
                break;
            };
            let Some(cand_name) = self.data.family.family_names.get(raw_all, fam_idx as usize)
            else {
                break;
            };
            if !family_stem(cand_name).eq_ignore_ascii_case(query_stem) {
                break;
            }
            if let Some(fid) = FamilyId::new(fam_idx) {
                out.push(fid);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Returns the `RoaringBitmap` for a `LengthBucket` (lazily deserialized on first access).
    #[inline]
    #[must_use]
    pub fn bitmap_for_length_bucket(&self, bucket: LengthBucket) -> &RoaringBitmap {
        let idx = bucket.as_usize();
        self.length_bitmaps[idx].get_or_init(|| {
            self.data
                .raw_bytes
                .get(self.data.attr_spans.length[idx].clone())
                .filter(|s| !s.is_empty())
                .and_then(Self::deserialize_non_run_bitmap)
                .unwrap_or_default()
        })
    }

    /// Returns the serialized byte length of the `RoaringBitmap` for `bucket` in $O(1)$ time
    /// without deserializing it (`INV-LENGTH-BUCKET-PARTITION`).
    #[inline]
    #[must_use]
    pub fn length_bitmap_byte_len(&self, bucket: LengthBucket) -> usize {
        self.data.attr_spans.length[bucket.as_usize()].len()
    }

    /// Returns the `RoaringBitmap` for a [`ProteinExistence`] level (`0..=5`, lazily deserialized on first access).
    #[inline]
    #[must_use]
    pub fn bitmap_for_pe(&self, pe: ProteinExistence) -> &RoaringBitmap {
        let idx = pe.as_usize();
        self.pe_bitmaps[idx].get_or_init(|| {
            self.data
                .raw_bytes
                .get(self.data.attr_spans.pe[idx].clone())
                .filter(|s| !s.is_empty())
                .and_then(Self::deserialize_non_run_bitmap)
                .unwrap_or_default()
        })
    }

    /// Returns the `RoaringBitmap` of reviewed/seed sequences (lazily deserialized on first access).
    #[inline]
    #[must_use]
    pub fn bitmap_for_reviewed(&self) -> &RoaringBitmap {
        self.reviewed_bitmap.get_or_init(|| {
            self.data
                .raw_bytes
                .get(self.data.attr_spans.reviewed.clone())
                .filter(|s| !s.is_empty())
                .and_then(Self::deserialize_non_run_bitmap)
                .unwrap_or_default()
        })
    }

    /// Returns the `RoaringBitmap` for a [`SubcellularLocation`] compartment (lazily deserialized on first access).
    #[inline]
    #[must_use]
    pub fn bitmap_for_location(&self, loc: SubcellularLocation) -> &RoaringBitmap {
        let idx = loc.as_usize();
        self.location_bitmaps[idx].get_or_init(|| {
            self.data
                .raw_bytes
                .get(self.data.attr_spans.location[idx].clone())
                .filter(|s| !s.is_empty())
                .and_then(Self::deserialize_non_run_bitmap)
                .unwrap_or_default()
        })
    }

    /// Borrows a zero-copy [`pvault_core::roaring_view::RoaringView`] for `tax_id`.
    #[inline]
    #[must_use]
    pub fn tax_bitmap_view(
        &self,
        tax_id: TaxId,
    ) -> Option<pvault_core::roaring_view::RoaringView<'_>> {
        let (entry, _) = self.find_tax_dir_entry(tax_id)?;
        let slice = self.bitmap_slice_for_entry(entry)?;
        pvault_core::roaring_view::RoaringView::parse(slice)
    }

    /// Borrows a zero-copy [`pvault_core::roaring_view::RoaringView`] for `family_id`.
    #[inline]
    #[must_use]
    pub fn family_bitmap_view(
        &self,
        family_id: FamilyId,
    ) -> Option<pvault_core::roaring_view::RoaringView<'_>> {
        let (entry, _) =
            self.binary_search_bitmap_dir_with_rank(&self.data.family.family_dir, family_id.get())?;
        let slice = self.bitmap_slice_for_entry(entry)?;
        pvault_core::roaring_view::RoaringView::parse(slice)
    }

    /// Borrows a zero-copy [`pvault_core::roaring_view::RoaringView`] for `reviewed = true`.
    #[inline]
    #[must_use]
    pub fn reviewed_bitmap_view(&self) -> Option<pvault_core::roaring_view::RoaringView<'_>> {
        let slice = self
            .data
            .raw_bytes
            .get(self.data.attr_spans.reviewed.clone())
            .filter(|s| !s.is_empty())?;
        pvault_core::roaring_view::RoaringView::parse(slice)
    }

    /// Borrows a zero-copy [`pvault_core::roaring_view::RoaringView`] for `pe`.
    #[inline]
    #[must_use]
    pub fn pe_bitmap_view(
        &self,
        pe: ProteinExistence,
    ) -> Option<pvault_core::roaring_view::RoaringView<'_>> {
        let slice = self
            .data
            .raw_bytes
            .get(self.data.attr_spans.pe[pe.as_usize()].clone())
            .filter(|s| !s.is_empty())?;
        pvault_core::roaring_view::RoaringView::parse(slice)
    }

    /// Borrows a zero-copy [`pvault_core::roaring_view::RoaringView`] for `loc`.
    #[inline]
    #[must_use]
    pub fn location_bitmap_view(
        &self,
        loc: SubcellularLocation,
    ) -> Option<pvault_core::roaring_view::RoaringView<'_>> {
        let slice = self
            .data
            .raw_bytes
            .get(self.data.attr_spans.location[loc.as_usize()].clone())
            .filter(|s| !s.is_empty())?;
        pvault_core::roaring_view::RoaringView::parse(slice)
    }

    /// Borrows a zero-copy [`pvault_core::roaring_view::RoaringView`] for `bucket`.
    #[inline]
    #[must_use]
    pub fn length_bucket_bitmap_view(
        &self,
        bucket: LengthBucket,
    ) -> Option<pvault_core::roaring_view::RoaringView<'_>> {
        let slice = self
            .data
            .raw_bytes
            .get(self.data.attr_spans.length[bucket.as_usize()].clone())
            .filter(|s| !s.is_empty())?;
        pvault_core::roaring_view::RoaringView::parse(slice)
    }

    #[inline]
    fn attr_span_exact_cardinality(&self, span: Range<usize>) -> u64 {
        let Some(slice) = self.data.raw_bytes.get(span) else {
            return 0;
        };
        if slice.is_empty() {
            return 0;
        }
        roaring_serialized_cardinality(slice).unwrap_or(0)
    }

    /// Returns the exact sequence cardinality of `reviewed = true` (`attr_spans.reviewed`, resident
    /// in `willneed_dir_spans`) in $O(1)$ after first memoized Roaring descriptive-header read
    /// (`INV-TIER0-DIR-CARDINALITY-O1`, `INV-ROARING-HEADER-CARDINALITY`).
    #[inline]
    #[must_use]
    pub fn reviewed_cardinality(&self) -> u64 {
        *self.reviewed_cardinality.get_or_init(|| {
            self.reviewed_bitmap.get().map_or_else(
                || self.attr_span_exact_cardinality(self.data.attr_spans.reviewed.clone()),
                RoaringBitmap::len,
            )
        })
    }

    /// Returns the exact sequence cardinality of [`ProteinExistence`] `pe` (`attr_spans.pe`,
    /// resident in `willneed_dir_spans`) without decoding container payloads.
    #[inline]
    #[must_use]
    pub fn pe_cardinality(&self, pe: ProteinExistence) -> u64 {
        let idx = pe.as_usize();
        *self.pe_cardinalities[idx].get_or_init(|| {
            self.pe_bitmaps[idx].get().map_or_else(
                || self.attr_span_exact_cardinality(self.data.attr_spans.pe[idx].clone()),
                RoaringBitmap::len,
            )
        })
    }

    /// Returns the exact sequence cardinality of [`SubcellularLocation`] `loc` (`attr_spans.location`,
    /// resident in `willneed_dir_spans`) without decoding container payloads.
    #[inline]
    #[must_use]
    pub fn location_cardinality(&self, loc: SubcellularLocation) -> u64 {
        let idx = loc.as_usize();
        *self.location_cardinalities[idx].get_or_init(|| {
            self.location_bitmaps[idx].get().map_or_else(
                || self.attr_span_exact_cardinality(self.data.attr_spans.location[idx].clone()),
                RoaringBitmap::len,
            )
        })
    }

    /// Returns the exact sequence cardinality of [`LengthBucket`] `bucket` (`attr_spans.length`,
    /// resident in `willneed_dir_spans`) without decoding container payloads.
    #[inline]
    #[must_use]
    pub fn length_bucket_cardinality(&self, bucket: LengthBucket) -> u64 {
        let idx = bucket.as_usize();
        *self.length_cardinalities[idx].get_or_init(|| {
            self.length_bitmaps[idx].get().map_or_else(
                || self.attr_span_exact_cardinality(self.data.attr_spans.length[idx].clone()),
                RoaringBitmap::len,
            )
        })
    }

    #[inline]
    fn resident_superkingdom_cardinality(&self, tax_id: TaxId) -> Option<u64> {
        let sks = self.superkingdom_bitmaps.get()?;
        let cards = self.superkingdom_cardinalities.get_or_init(|| {
            sks.iter()
                .map(|(id, bm)| (*id, bm.len()))
                .collect::<Vec<_>>()
                .into()
        });
        cards
            .iter()
            .find_map(|(id, len)| (*id == tax_id).then_some(*len))
    }

    /// Estimates the sequence cardinality for `tax_id` in $O(\log K)$ time using already-resident
    /// caches (`BoundedBitmapCache`, `superkingdom_bitmaps.get()`) or `tax_dir` `byte_len` without
    /// faulting `MADV_RANDOM` `bitmap_arena_span` pages (`INV-TIER0-DIR-CARDINALITY-O1`).
    #[must_use]
    pub fn tax_cardinality_estimate(&self, tax_id: TaxId) -> CardinalityEstimate {
        if let Some(cached_len) = self.hot_bitmaps.get_len(BitmapCacheKey::for_tax(tax_id)) {
            return CardinalityEstimate::exact(cached_len);
        }
        if let Some(sk_len) = self.resident_superkingdom_cardinality(tax_id) {
            return CardinalityEstimate::exact(sk_len);
        }
        let Some((entry, _)) = self.find_tax_dir_entry(tax_id) else {
            return CardinalityEstimate::exact(0);
        };
        if entry.byte_len == 0 {
            return CardinalityEstimate::exact(0);
        }
        CardinalityEstimate::heuristic(estimate_roaring_cardinality_from_byte_len(
            u64::from(entry.byte_len),
            u64::from(self.num_seqs()),
        ))
    }

    /// Estimates the sequence cardinality for `family_id` under `FamilyMappingMode::GeneralDisjointBitmaps`
    /// using `BoundedBitmapCache` or `family_dir` `byte_len` without faulting `MADV_RANDOM` pages.
    #[must_use]
    pub fn family_bitmap_cardinality_estimate(&self, family_id: FamilyId) -> CardinalityEstimate {
        if let Some(cached_len) = self
            .hot_bitmaps
            .get_len(BitmapCacheKey::for_family(family_id))
        {
            return CardinalityEstimate::exact(cached_len);
        }
        let Some((entry, _)) =
            self.binary_search_bitmap_dir_with_rank(&self.data.family.family_dir, family_id.get())
        else {
            return CardinalityEstimate::exact(0);
        };
        if entry.byte_len == 0 {
            return CardinalityEstimate::exact(0);
        }
        CardinalityEstimate::heuristic(estimate_roaring_cardinality_from_byte_len(
            u64::from(entry.byte_len),
            u64::from(self.num_seqs()),
        ))
    }

    fn csr_dict_cardinality_estimate(
        &self,
        arena: &CsrBitmapArenaSpans,
        canonical_key: &[u8],
    ) -> CardinalityEstimate {
        let raw_all = &self.data.raw_bytes[..];
        let count = arena.names.len();
        let (mut left, mut right) = (0usize, count);
        while left < right {
            let mid = left + (right - left) / 2;
            let Some(cand) = arena.names.get(raw_all, mid) else {
                return CardinalityEstimate::exact(0);
            };
            match cand.as_bytes().cmp(canonical_key) {
                std::cmp::Ordering::Less => left = mid + 1,
                std::cmp::Ordering::Greater => right = mid,
                std::cmp::Ordering::Equal => {
                    let Some(start) = arena.bitmap_offsets.get_pod(raw_all, mid) else {
                        return CardinalityEstimate::exact(0);
                    };
                    let Some(end) = arena.bitmap_offsets.get_pod(raw_all, mid + 1) else {
                        return CardinalityEstimate::exact(0);
                    };
                    if end <= start {
                        return CardinalityEstimate::exact(0);
                    }
                    return CardinalityEstimate::heuristic(
                        estimate_roaring_cardinality_from_byte_len(
                            end - start,
                            u64::from(self.num_seqs()),
                        ),
                    );
                }
            }
        }
        CardinalityEstimate::exact(0)
    }

    /// Estimates the sequence cardinality for an exact EC number (e.g. `"2.4.1.15"`) in $O(\log E)$
    /// directory-only time without faulting `ec.bitmap_arena_span` (`INV-TIER0-DIR-CARDINALITY-O1`).
    #[must_use]
    pub fn ec_cardinality_estimate(&self, ec_str: &str) -> CardinalityEstimate {
        let Some(query) = EcNumber::from_ascii_token(ec_str.trim()) else {
            return CardinalityEstimate::exact(0);
        };
        self.csr_dict_cardinality_estimate(&self.data.ec, query.as_str().as_bytes())
    }

    /// Estimates the sequence cardinality for an exact gene symbol (case-insensitive) in $O(\log G)$
    /// directory-only time without faulting `gene.bitmap_arena_span` (`INV-TIER0-DIR-CARDINALITY-O1`).
    #[must_use]
    pub fn gene_cardinality_estimate(&self, symbol: &str) -> CardinalityEstimate {
        let Some(query) = GeneSymbol::from_ascii_token(symbol.trim()) else {
            return CardinalityEstimate::exact(0);
        };
        self.csr_dict_cardinality_estimate(&self.data.gene, query.as_str().as_bytes())
    }

    /// Estimates the sequence cardinality for a taxonomic clade selector in $O(\log T)$ bounded
    /// directory time (`<= 32` stratified `tax_dir` samples) without triggering `superkingdom_bitmaps`
    /// lazy scans or `MADV_RANDOM` arena faults (`INV-TIER0-DIR-CARDINALITY-O1`, `INV-EXPLAIN-ZERO-SCAN`).
    ///
    /// Returns `None` when no `tax.pvtax` companion is attached or `tax_dir` is not DFS-rank ordered.
    #[must_use]
    pub fn clade_cardinality_estimate(
        &self,
        selector: &crate::taxonomy::CladeSelector,
    ) -> Option<CardinalityEstimate> {
        const MAX_STRATIFIED_CLADE_SAMPLES: usize = 32;

        let pvtax = self.data.taxonomy.as_ref()?;
        let Some((clade_tax_id, euler, _)) = pvtax.resolve_clade(selector) else {
            return Some(CardinalityEstimate::exact(0));
        };
        if let Some(sk_len) = self.resident_superkingdom_cardinality(clade_tax_id) {
            return Some(CardinalityEstimate::exact(sk_len));
        }
        if let Some(cached_len) = self
            .hot_bitmaps
            .get_len(BitmapCacheKey::for_clade(clade_tax_id))
        {
            return Some(CardinalityEstimate::exact(cached_len));
        }
        let rank_range = self.tax_dir_rank_range(euler.start.get(), euler.end.get())?;
        let match_count = rank_range.len();
        if match_count == 0 {
            return Some(CardinalityEstimate::exact(0));
        }
        let num_seqs = u64::from(self.num_seqs());
        if num_seqs == 0 {
            return Some(CardinalityEstimate::exact(0));
        }
        let samples = match_count.min(MAX_STRATIFIED_CLADE_SAMPLES);
        let mut sampled_seqs = 0u64;
        for i in 0..samples {
            let rank_idx = if samples == match_count {
                rank_range.start + i
            } else {
                rank_range.start + (i * (match_count - 1)) / (samples - 1)
            };
            if let Some(entry) = self.tax_dir_entry(rank_idx)
                && entry.byte_len > 0
            {
                sampled_seqs = sampled_seqs.saturating_add(
                    estimate_roaring_cardinality_from_byte_len(u64::from(entry.byte_len), num_seqs),
                );
            }
        }
        if sampled_seqs == 0 && samples == match_count {
            return Some(CardinalityEstimate::exact(0));
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "extrapolated count is clamped to num_seqs <= u32::MAX <= u64::MAX"
        )]
        let extrapolated = ((u128::from(sampled_seqs) * (match_count as u128)) / (samples as u128))
            .min(u128::from(num_seqs)) as u64;
        Some(CardinalityEstimate::heuristic(extrapolated.max(1)))
    }

    /// Returns the total number of distinct indexed EC numbers in `ec_names`.
    #[inline]
    #[must_use]
    pub const fn ec_count(&self) -> usize {
        self.data.ec.names.len()
    }

    /// Returns the sorted EC number string at `idx` in $O(1)$ zero-copy time.
    #[inline]
    #[must_use]
    pub fn ec_name_at(&self, idx: usize) -> Option<&str> {
        self.data.ec.names.get(&self.data.raw_bytes[..], idx)
    }

    #[inline]
    fn ec_bitmap_slice_at(&self, idx: usize) -> Option<&[u8]> {
        self.data.ec.bitmap_slice_at(&self.data.raw_bytes, idx)
    }

    /// Decodes the `RoaringBitmap` for the EC number at sorted directory index `idx` in $O(1)$
    /// lookup time, pre-gating its serialized Roaring header against `key_range` when provided.
    #[inline]
    #[must_use]
    pub fn bitmap_for_ec_index(
        &self,
        idx: usize,
        key_range: Option<RoaringKeyRange>,
    ) -> Option<RoaringBitmap> {
        let slice = self.ec_bitmap_slice_at(idx)?;
        if let Some(kr) = key_range
            && !roaring_serialized_has_key_in_range(slice, kr)
        {
            return Some(RoaringBitmap::new());
        }
        Self::deserialize_non_run_bitmap(slice)
    }

    /// Resolves an exact EC number (e.g. `"2.4.1.15"`) in $O(\log E)$ zero-allocation binary
    /// search time over `ec_names` and decodes its `RoaringBitmap`.
    #[must_use]
    pub fn bitmap_for_ec(
        &self,
        ec_str: &str,
        key_range: Option<RoaringKeyRange>,
    ) -> Option<RoaringBitmap> {
        let query = EcNumber::from_ascii_token(ec_str.trim())?;
        let query_str = query.as_str();
        let raw_all = &self.data.raw_bytes[..];
        let count = self.data.ec.names.len();
        let (mut left, mut right) = (0usize, count);
        while left < right {
            let mid = left + (right - left) / 2;
            let cand = self.data.ec.names.get(raw_all, mid)?;
            match cand.as_bytes().cmp(query_str.as_bytes()) {
                std::cmp::Ordering::Less => left = mid + 1,
                std::cmp::Ordering::Greater => right = mid,
                std::cmp::Ordering::Equal => {
                    return self.bitmap_for_ec_index(mid, key_range);
                }
            }
        }
        None
    }

    /// Resolves an EC number class/subclass prefix (e.g. `"2.4.1."` or `"2.4.*"`) in
    /// $O(\log E + k)$ time via contiguous range scan over sorted `ec_names`.
    #[must_use]
    pub fn bitmap_for_ec_prefix(
        &self,
        prefix: &str,
        key_range: Option<RoaringKeyRange>,
    ) -> RoaringBitmap {
        use roaring::MultiOps;

        let trimmed = prefix
            .trim()
            .strip_prefix("EC:")
            .or_else(|| prefix.trim().strip_prefix("ec:"))
            .or_else(|| prefix.trim().strip_prefix("EC="))
            .or_else(|| prefix.trim().strip_prefix("ec="))
            .unwrap_or_else(|| prefix.trim());
        let clean = trimmed.trim_end_matches('*').trim_end_matches('-');
        if clean.is_empty() {
            return RoaringBitmap::new();
        }
        let prefix_bytes = clean.as_bytes();
        let raw_all = &self.data.raw_bytes[..];
        let count = self.data.ec.names.len();
        let (mut left, mut right) = (0usize, count);
        while left < right {
            let mid = left + (right - left) / 2;
            let Some(cand) = self.data.ec.names.get(raw_all, mid) else {
                break;
            };
            if cand.as_bytes() < prefix_bytes {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        let mut bitmaps = Vec::new();
        for idx in left..count {
            let Some(cand) = self.data.ec.names.get(raw_all, idx) else {
                break;
            };
            if !cand.as_bytes().starts_with(prefix_bytes) {
                break;
            }
            // If `clean` did not end with `.`, require either exact equality or `.` boundary
            // so `ec ^= "2.4"` matches `2.4.1.15` and `2.4.-` but not `2.40.1.1`.
            let rem = &cand.as_bytes()[prefix_bytes.len()..];
            if !prefix_bytes.ends_with(b".") && !rem.is_empty() && rem[0] != b'.' {
                continue;
            }
            if let Some(bm) = self.bitmap_for_ec_index(idx, key_range)
                && !bm.is_empty()
            {
                bitmaps.push(bm);
            }
        }
        match bitmaps.len() {
            0 => RoaringBitmap::new(),
            1 => bitmaps.pop().unwrap_or_default(),
            _ => bitmaps.union(),
        }
    }

    /// Returns the total number of distinct indexed gene symbols in `gene_names`.
    #[inline]
    #[must_use]
    pub const fn gene_count(&self) -> usize {
        self.data.gene.names.len()
    }

    /// Returns the sorted gene symbol at `idx` in $O(1)$ zero-copy time.
    #[inline]
    #[must_use]
    pub fn gene_name_at(&self, idx: usize) -> Option<&str> {
        self.data.gene.names.get(&self.data.raw_bytes[..], idx)
    }

    #[inline]
    fn gene_bitmap_slice_at(&self, idx: usize) -> Option<&[u8]> {
        self.data.gene.bitmap_slice_at(&self.data.raw_bytes, idx)
    }

    /// Decodes the `RoaringBitmap` for the gene at sorted directory index `idx` in $O(1)$ lookup
    /// time, pre-gating its serialized Roaring header against `key_range` when provided.
    #[inline]
    #[must_use]
    pub fn bitmap_for_gene_index(
        &self,
        idx: usize,
        key_range: Option<RoaringKeyRange>,
    ) -> Option<RoaringBitmap> {
        let slice = self.gene_bitmap_slice_at(idx)?;
        if let Some(kr) = key_range
            && !roaring_serialized_has_key_in_range(slice, kr)
        {
            return Some(RoaringBitmap::new());
        }
        Self::deserialize_non_run_bitmap(slice)
    }

    /// Resolves an exact gene symbol (case-insensitive, e.g. `"TP53"` or `"dnaK"`) in $O(\log G)$
    /// zero-allocation binary search time over `gene_names` and decodes its `RoaringBitmap`
    /// (`INV-P3-GENE-PE-INDEX`).
    #[must_use]
    pub fn bitmap_for_gene(
        &self,
        symbol: &str,
        key_range: Option<RoaringKeyRange>,
    ) -> Option<RoaringBitmap> {
        let query = GeneSymbol::from_ascii_token(symbol.trim())?;
        let query_str = query.as_str();
        let raw_all = &self.data.raw_bytes[..];
        let count = self.data.gene.names.len();
        let (mut left, mut right) = (0usize, count);
        while left < right {
            let mid = left + (right - left) / 2;
            let cand = self.data.gene.names.get(raw_all, mid)?;
            match cand.as_bytes().cmp(query_str.as_bytes()) {
                std::cmp::Ordering::Less => left = mid + 1,
                std::cmp::Ordering::Greater => right = mid,
                std::cmp::Ordering::Equal => {
                    return self.bitmap_for_gene_index(mid, key_range);
                }
            }
        }
        None
    }

    /// Resolves a gene symbol prefix (case-insensitive, e.g. `"BRCA"` for `gene = 'BRCA*'`) in
    /// $O(\log G + k)$ time via contiguous range scan over sorted `gene_names`, pre-gating each
    /// matching gene's serialized Roaring header against `key_range` when provided (`INV-P3-GENE-PE-INDEX`).
    #[must_use]
    pub fn bitmap_for_gene_prefix(
        &self,
        prefix: &str,
        key_range: Option<RoaringKeyRange>,
    ) -> RoaringBitmap {
        use roaring::MultiOps;

        let Some(query) = GeneSymbol::from_ascii_token(prefix.trim()) else {
            return RoaringBitmap::new();
        };
        let prefix_bytes = query.as_bytes();
        let raw_all = &self.data.raw_bytes[..];
        let count = self.data.gene.names.len();
        let (mut left, mut right) = (0usize, count);
        while left < right {
            let mid = left + (right - left) / 2;
            let Some(cand) = self.data.gene.names.get(raw_all, mid) else {
                break;
            };
            if cand.as_bytes() < prefix_bytes {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        let mut bitmaps = Vec::new();
        for idx in left..count {
            let Some(cand) = self.data.gene.names.get(raw_all, idx) else {
                break;
            };
            if !cand.as_bytes().starts_with(prefix_bytes) {
                break;
            }
            if let Some(bm) = self.bitmap_for_gene_index(idx, key_range)
                && !bm.is_empty()
            {
                bitmaps.push(bm);
            }
        }
        match bitmaps.len() {
            0 => RoaringBitmap::new(),
            1 => bitmaps.pop().unwrap_or_default(),
            _ => bitmaps.union(),
        }
    }

    /// Returns the family name for a `FamilyId` in $O(1)$ zero-copy time.
    #[inline]
    #[must_use]
    pub fn family_name(&self, family_id: FamilyId) -> Option<&str> {
        self.family_name_by_index(family_id.get() as usize)
    }

    /// Returns the family name at `idx` in $O(1)$ zero-copy time.
    #[inline]
    #[must_use]
    pub fn family_name_by_index(&self, idx: usize) -> Option<&str> {
        self.data
            .family
            .family_names
            .get(&self.data.raw_bytes[..], idx)
    }

    /// Returns the total number of indexed family names in `family_names` CSR.
    #[inline]
    #[must_use]
    pub const fn family_count(&self) -> usize {
        self.data.family.family_names.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bitmap_cache_key_niche_and_zero_id_support() {
        assert_eq!(core::mem::size_of::<Option<BitmapCacheKey>>(), 8);
        let tax0 = TaxId::new(0).expect("TaxId(0) is valid NonMaxU32");
        let fam0 = FamilyId::new(0).expect("FamilyId(0) is valid NonMaxU32");
        let kt0 = BitmapCacheKey::for_tax(tax0);
        let kf0 = BitmapCacheKey::for_family(fam0);
        assert_ne!(kt0, kf0);

        let cache = BoundedBitmapCache::new();
        let mut bm = RoaringBitmap::new();
        bm.insert(42);
        cache.insert(kt0, Arc::new(bm.clone()));
        assert!(cache.get(kf0).is_none());
        let hit = cache.get(kt0).expect("cached tax0");
        assert_eq!(hit.as_ref(), &bm);
    }

    #[test]
    fn test_roaring_serialized_cardinality_header_only_parity() -> anyhow::Result<()> {
        let mut cases: Vec<RoaringBitmap> = Vec::new();
        // 1. Empty bitmap
        cases.push(RoaringBitmap::new());
        // 2. Single array container
        let mut arr_bm = RoaringBitmap::new();
        arr_bm.insert(7);
        arr_bm.insert(1024);
        cases.push(arr_bm);
        // 3. Dense bitset container (> 4,096 elements in chunk 0)
        let mut bitset_bm = RoaringBitmap::new();
        for i in 0..5000u32 {
            bitset_bm.insert(i * 2);
        }
        cases.push(bitset_bm);
        // 4. Multi-container mixed array + bitset across > 4 chunks (NO_OFFSET_THRESHOLD)
        let mut multi_bm = RoaringBitmap::new();
        multi_bm.insert_range(100..60_000);
        for chunk in 1..10u32 {
            multi_bm.insert(chunk * 65_536 + chunk);
        }
        cases.push(multi_bm);

        let mut buf = Vec::new();
        for bm in &cases {
            buf.clear();
            bm.serialize_into(&mut buf)?;
            assert_eq!(
                roaring_serialized_cardinality_header_only(&buf),
                Some(bm.len()),
                "Header cardinality mismatch for len={}",
                bm.len()
            );
            assert_eq!(roaring_serialized_cardinality(&buf), Some(bm.len()));
        }
        assert_eq!(roaring_serialized_cardinality_header_only(&[]), None);
        assert_eq!(roaring_serialized_cardinality_header_only(&[0, 1, 2]), None);
        Ok(())
    }

    #[test]
    fn test_roaring_view_parity_all_containers_and_runs() -> anyhow::Result<()> {
        use pvault_core::roaring_view::RoaringView;

        let mut cases: Vec<RoaringBitmap> = Vec::new();
        cases.push(RoaringBitmap::new());

        // Single array container (< 4 containers)
        let mut small_arr = RoaringBitmap::new();
        small_arr.extend([3, 17, 1024, 65_535]);
        cases.push(small_arr);

        // Dense bitset container (> 4096 elems)
        let mut bitset = RoaringBitmap::new();
        for i in 0..5000u32 {
            bitset.insert(i * 2);
        }
        cases.push(bitset);

        // Run-compressed < 4 containers (NO_OFFSET_THRESHOLD path)
        let mut run_small = RoaringBitmap::new();
        run_small.insert_range(100..60_000);
        run_small.insert_range(70_000..70_500);
        run_small.optimize();
        cases.push(run_small);

        // Mixed Array + Bitset + Run across >= 4 containers
        let mut mixed = RoaringBitmap::new();
        mixed.insert_range(10..50_000);
        for i in 0..4500u32 {
            mixed.insert(65_536 + i * 3);
        }
        for c in 2..12u32 {
            mixed.insert(c * 65_536 + c * 17);
        }
        mixed.optimize();
        cases.push(mixed);

        // Non-run version of mixed
        let mut mixed_nonrun = cases.last().expect("mixed").clone();
        mixed_nonrun.remove_run_compression();
        cases.push(mixed_nonrun);

        let mut bufs: Vec<Vec<u8>> = Vec::with_capacity(cases.len());
        for bm in &cases {
            let mut buf = Vec::new();
            bm.serialize_into(&mut buf)?;
            bufs.push(buf);
        }

        for (i, (bm_a, buf_a)) in cases.iter().zip(bufs.iter()).enumerate() {
            let view_a = RoaringView::parse(buf_a).expect("parse view_a");
            assert_eq!(view_a.len(), bm_a.len(), "len mismatch on case {i}");
            assert_eq!(view_a.is_empty(), bm_a.is_empty());

            for probe in [
                0u32, 3, 17, 100, 1024, 59_999, 65_535, 65_536, 70_250, 500_000,
            ] {
                assert_eq!(
                    view_a.contains(probe),
                    bm_a.contains(probe),
                    "contains({probe}) mismatch on case {i}"
                );
            }

            for (j, (bm_b, buf_b)) in cases.iter().zip(bufs.iter()).enumerate() {
                let view_b = RoaringView::parse(buf_b).expect("parse view_b");
                assert_eq!(
                    view_a.intersection_len(&view_b),
                    bm_a.intersection_len(bm_b),
                    "intersection_len mismatch for ({i}, {j})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_roaring_serialized_has_key_in_range() -> anyhow::Result<()> {
        let mut bm = RoaringBitmap::new();
        // Insert elements in container keys 2, 5, and 12
        bm.insert(2 * 65_536 + 10);
        bm.insert(5 * 65_536 + 999);
        bm.insert(12 * 65_536 + 42);
        let mut buf = Vec::new();
        bm.serialize_into(&mut buf)?;

        assert!(!roaring_serialized_has_key_in_range(
            &buf,
            RoaringKeyRange {
                min_key: 0,
                max_key: 1
            }
        ));
        assert!(roaring_serialized_has_key_in_range(
            &buf,
            RoaringKeyRange {
                min_key: 1,
                max_key: 2
            }
        ));
        assert!(!roaring_serialized_has_key_in_range(
            &buf,
            RoaringKeyRange {
                min_key: 3,
                max_key: 4
            }
        ));
        assert!(roaring_serialized_has_key_in_range(
            &buf,
            RoaringKeyRange {
                min_key: 4,
                max_key: 6
            }
        ));
        assert!(!roaring_serialized_has_key_in_range(
            &buf,
            RoaringKeyRange {
                min_key: 6,
                max_key: 11
            }
        ));
        assert!(roaring_serialized_has_key_in_range(
            &buf,
            RoaringKeyRange {
                min_key: 12,
                max_key: 12
            }
        ));
        assert!(!roaring_serialized_has_key_in_range(
            &buf,
            RoaringKeyRange {
                min_key: 13,
                max_key: 20
            }
        ));
        // Unrecognized header conservatively returns true
        assert!(roaring_serialized_has_key_in_range(
            &[0, 1],
            RoaringKeyRange {
                min_key: 0,
                max_key: 0
            }
        ));
        Ok(())
    }

    fn build_synthetic_test_pvtax() -> anyhow::Result<Arc<crate::taxonomy::TaxPvtaxView>> {
        use crate::format::IntegrityPolicy;
        use crate::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};

        let tmp = tempfile::tempdir()?;
        let taxdump_dir = tmp.path().join("taxdump");
        std::fs::create_dir_all(&taxdump_dir)?;
        std::fs::write(
            taxdump_dir.join("nodes.dmp"),
            "1\t|\t1\t|\tno rank\t|\n\
2\t|\t1\t|\tsuperkingdom\t|\n\
562\t|\t2\t|\tspecies\t|\n\
83333\t|\t562\t|\tstrain\t|\n\
2759\t|\t1\t|\tsuperkingdom\t|\n\
4932\t|\t2759\t|\tspecies\t|\n\
559292\t|\t4932\t|\tstrain\t|\n\
40674\t|\t2759\t|\tclass\t|\n\
9606\t|\t40674\t|\tspecies\t|\n\
10090\t|\t40674\t|\tspecies\t|\n",
        )?;
        std::fs::write(
            taxdump_dir.join("names.dmp"),
            "1\t|\troot\t|\t\t|\tscientific name\t|\n\
2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n\
83333\t|\tEscherichia coli K-12\t|\t\t|\tscientific name\t|\n\
2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
4932\t|\tSaccharomyces cerevisiae\t|\t\t|\tscientific name\t|\n\
559292\t|\tSaccharomyces cerevisiae S288C\t|\t\t|\tscientific name\t|\n\
40674\t|\tMammalia\t|\t\t|\tscientific name\t|\n\
9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n\
10090\t|\tMus musculus\t|\t\t|\tscientific name\t|\n",
        )?;

        let source = TaxonomyInputSource::detect(&taxdump_dir)?;
        let pvtax_path = tmp.path().join("tax.pvtax");
        let _ = TaxPvtaxBuilder::build_to_file(&source, &pvtax_path, "2026_01")?;
        Ok(Arc::new(TaxPvtaxView::open(
            &pvtax_path,
            IntegrityPolicy::VerifyAllCrc32c,
        )?))
    }

    #[test]
    fn test_rm101_dfs_rank_ordered_tax_and_rm103_species_lut() -> anyhow::Result<()> {
        use crate::metadata::{CsrStringSpool, StreamingMetadataBuilder};
        use crate::taxonomy::CladeSelector;

        let pvtax = build_synthetic_test_pvtax()?;

        let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        builder.set_taxonomy_fallback(Arc::clone(&pvtax));
        let entries = [
            ("P001_ECOLI", "OS=Escherichia coli K-12 OX=83333", 83_333u32),
            (
                "P002_YEAST",
                "OS=Saccharomyces cerevisiae S288C OX=559292",
                559_292u32,
            ),
            ("P003_HUMAN", "OS=Homo sapiens OX=9606", 9_606u32),
            ("P004_MOUSE", "OS=Mus musculus OX=10090", 10_090u32),
            ("P005_ECOLI", "OS=Escherichia coli OX=562", 562u32),
        ];
        for (acc, desc, raw_tax) in entries {
            builder.push_sequence(acc, desc, TaxId::new(raw_tax), None, 120)?;
        }
        let mut raw_sec4 = builder.finish(CsrStringSpool::new())?;

        // Open WITHOUT attaching `pvtax` first to verify persisted `tax_rank_to_species_id` (`RM-103`)
        // and `tax_dir_dfs_ranks` (`RM-101`).
        let idx_no_pvtax = MetadataIndex::from_bytes(&raw_sec4)?;
        assert!(idx_no_pvtax.has_dfs_rank_ordered_tax());
        assert!(idx_no_pvtax.has_tax_species_lut());
        assert_eq!(
            idx_no_pvtax.meta_flags(),
            META_FLAG_ACC_TRIGRAM_BLOOM
                | META_FLAG_PAGE_TRIGRAM_BLOOM
                | META_FLAG_DFS_RANK_ORDERED_TAX
                | META_FLAG_TAX_SPECIES_LUT
        );

        // RM-103: `species_tax_id_for_seq` normalizes strains 83333 -> 562 and 559292 -> 4932 in O(1)
        // directly from Section 4's `tax_rank_to_species_id` LUT (0 parent hops, no pvtax required!).
        assert_eq!(
            idx_no_pvtax
                .species_tax_id_for_seq(SeqId::new(0).expect("s0"))
                .map(TaxId::get),
            Some(562)
        );
        assert_eq!(
            idx_no_pvtax
                .species_tax_id_for_seq(SeqId::new(1).expect("s1"))
                .map(TaxId::get),
            Some(4932)
        );
        assert_eq!(
            idx_no_pvtax
                .species_tax_id_for_seq(SeqId::new(2).expect("s2"))
                .map(TaxId::get),
            Some(9606)
        );
        assert_eq!(
            idx_no_pvtax
                .species_tax_id_for_seq(SeqId::new(3).expect("s3"))
                .map(TaxId::get),
            Some(10090)
        );

        // Attach `pvtax` and verify RM-101 `tax_dir_rank_range` and `eval_clade_bitmap`.
        let idx = idx_no_pvtax.with_taxonomy(Arc::clone(&pvtax));
        let (_, mammalia_euler, _) = pvtax
            .resolve_clade(&CladeSelector::ByName("Mammalia".to_string()))
            .expect("Mammalia clade");
        let mammalia_range = idx
            .tax_dir_rank_range(mammalia_euler.start.get(), mammalia_euler.end.get())
            .expect("DfsRank range");
        assert_eq!(mammalia_range.len(), 2);

        let mammalia_bm = idx.eval_clade_bitmap(&CladeSelector::ByName("Mammalia".to_string()))?;
        let mammalia_seqs: Vec<u32> = mammalia_bm.iter().collect();
        assert_eq!(mammalia_seqs, vec![2, 3]);

        let iters = 100_000u128;
        let s0 = SeqId::new(0).expect("s0");
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            std::hint::black_box(idx.species_tax_id_for_seq(s0));
        }
        let rm103_ps = (t0.elapsed().as_nanos() * 1_000) / iters;
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            std::hint::black_box(
                idx.tax_dir_rank_range(mammalia_euler.start.get(), mammalia_euler.end.get()),
            );
        }
        let rm101_ps = (t1.elapsed().as_nanos() * 1_000) / iters;
        println!(
            "[BENCH RM-103/RM-101] species_tax_id_for_seq: {rm103_ps} ps/call | tax_dir_rank_range: {rm101_ps} ps/call"
        );

        // Verify point lookups (`bitmap_for_tax` and `tax_organism_name`) across non-monotonic raw TaxIds.
        for (expected_seq, raw_tax, expected_org) in [
            (0u32, 83_333u32, "Escherichia coli K-12"),
            (1u32, 559_292u32, "Saccharomyces cerevisiae S288C"),
            (2u32, 9_606u32, "Homo sapiens"),
            (3u32, 10_090u32, "Mus musculus"),
            (4u32, 562u32, "Escherichia coli"),
        ] {
            let tid = TaxId::new(raw_tax).expect("tid");
            let bm = idx.bitmap_for_tax(tid).expect("bitmap_for_tax");
            assert!(bm.contains(expected_seq));
            assert_eq!(idx.tax_organism_name(tid), Some(expected_org));
        }

        // Verify reserved high bits `0xC0` in `fam_mode_byte` (`bytes[5]`) fail closed.
        raw_sec4[5] |= 0x80;
        assert!(MetadataIndex::from_bytes(&raw_sec4).is_err());
        Ok(())
    }

    #[test]
    fn test_rm99_rm100_accession_and_page_trigram_bloom_scans() -> anyhow::Result<()> {
        use crate::metadata::{
            CsrStringSpool, HeaderPageCodec, META_FLAG_ACC_TRIGRAM_BLOOM,
            META_FLAG_PAGE_TRIGRAM_BLOOM, StreamingMetadataBuilder, ascii_upper_trigram_mask_64,
            ascii_upper_trigram_mask_256,
        };

        assert_eq!(ascii_upper_trigram_mask_64(b"AB"), 0);
        assert_eq!(
            ascii_upper_trigram_mask_64(b"kin"),
            ascii_upper_trigram_mask_64(b"KIN")
        );
        assert!(ascii_upper_trigram_mask_256(b"ab").is_zero());
        let mask_kinase = ascii_upper_trigram_mask_256(b"kinase");
        let mask_upper = ascii_upper_trigram_mask_256(b"KINASE");
        assert_eq!(mask_kinase, mask_upper);
        assert!(!mask_kinase.is_zero());

        // Build a 300-sequence metadata index where:
        // - Page 0 (0..128) has all empty descriptions (exercises leading_empty_page_count backfill!)
        // - Page 1 (128..256) has descriptions on a few slots including Tax= and RepID= sentinels
        // - Page 2 (256..300) has distinct descriptions
        let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Zstd);
        for i in 0..300u32 {
            let acc = if i == 42 {
                "UniRef100_P00533_HUMAN".to_string()
            } else if i == 199 {
                "sp|Q9Y6K9|IKKA_HUMAN".to_string()
            } else {
                format!("A0A{i:05}_ECOLI")
            };
            let desc = if i < 128 {
                ""
            } else if i == 150 {
                "Epidermal growth factor receptor tyrosine kinase n=1 Tax=Homo sapiens TaxID=9606 RepID=P00533_HUMAN"
            } else if i == 275 {
                "ATP-dependent DNA helicase RecQ"
            } else {
                "Uncharacterized cytosolic protein"
            };
            let tid = if i == 150 { TaxId::new(9606) } else { None };
            builder.push_sequence(&acc, desc, tid, None, 120)?;
        }

        let raw_bytes = Bytes::from(builder.finish(CsrStringSpool::new())?);
        let idx = MetadataIndex::from_owned_bytes(raw_bytes)?;
        assert_ne!(idx.meta_flags() & META_FLAG_ACC_TRIGRAM_BLOOM, 0);
        assert_ne!(idx.meta_flags() & META_FLAG_PAGE_TRIGRAM_BLOOM, 0);
        assert_eq!(idx.header_page_count(), 3);
        // Page 0 was all empty, so its 256-bit trigram Bloom must be ZERO
        assert!(idx.page_trigram_bloom(0).is_zero());
        assert!(!idx.page_trigram_bloom(1).is_zero());
        assert!(!idx.page_trigram_bloom(2).is_zero());

        // RM-99: scan_accession_contains (case-insensitive, >=3 and <3 needles)
        let acc_hits = idx.scan_accession_contains("p00533");
        assert_eq!(acc_hits.iter().collect::<Vec<u32>>(), vec![42]);
        let ikka_hits = idx.scan_accession_contains("ikka_hum");
        assert_eq!(ikka_hits.iter().collect::<Vec<u32>>(), vec![199]);

        // RM-100: scan_description_contains (including expanded Tax=Homo sapiens and RepID=)
        let kinase_hits = idx.scan_description_contains("tyrosine kinase")?;
        assert_eq!(kinase_hits.iter().collect::<Vec<u32>>(), vec![150]);
        let sapiens_hits = idx.scan_description_contains("homo sapiens")?;
        assert_eq!(sapiens_hits.iter().collect::<Vec<u32>>(), vec![150]);
        let helicase_hits = idx.scan_description_contains("helicase recq")?;
        assert_eq!(helicase_hits.iter().collect::<Vec<u32>>(), vec![275]);
        let none_hits = idx.scan_description_contains("nonexistent_trigram_xyz")?;
        assert!(none_hits.is_empty());
        Ok(())
    }

    #[test]
    fn test_rm99_rm100_bloom_pruning_benchmark() -> anyhow::Result<()> {
        use crate::metadata::{CsrStringSpool, HeaderPageCodec, StreamingMetadataBuilder};

        // Timing benchmark over 4,096 sequences (32 buckets x 128, 32 Zstd pages x 128)
        let mut bench_builder = StreamingMetadataBuilder::new(HeaderPageCodec::Zstd);
        for i in 0..4_096u32 {
            let acc = if i == 2_048 {
                "UniRef100_P00533_HUMAN".to_string()
            } else {
                format!("A0A{:06X}_ECOLI", i.wrapping_mul(2_654_435_761) & 0xFF_FFFF)
            };
            let desc = if i == 2_048 {
                "Epidermal growth factor receptor tyrosine kinase"
            } else {
                "Uncharacterized conserved bacterial membrane protein"
            };
            bench_builder.push_sequence(&acc, desc, None, None, 200)?;
        }
        let bench_idx = MetadataIndex::from_owned_bytes(Bytes::from(
            bench_builder.finish(CsrStringSpool::new())?,
        ))?;

        let t0 = std::time::Instant::now();
        let mut legacy_acc_hits = RoaringBitmap::new();
        for raw_id in 0..bench_idx.num_seqs() {
            if let Some(sid) = SeqId::new(raw_id)
                && let Ok(a) = bench_idx.get_accession(sid)
                && a.to_ascii_uppercase().contains("P00533")
            {
                legacy_acc_hits.insert(raw_id);
            }
        }
        let legacy_acc_us = t0.elapsed().as_micros();

        let t1 = std::time::Instant::now();
        let bloom_acc_hits = bench_idx.scan_accession_contains("P00533");
        let bloom_acc_us = t1.elapsed().as_micros();
        assert_eq!(bloom_acc_hits, legacy_acc_hits);

        let t2 = std::time::Instant::now();
        let unpruned_desc_hits = bench_idx.scan_description_with_candidates(
            HeaderPageTrigramBloom256::ZERO,
            None,
            &[DescriptionScanTerm::contains_with_polarity(
                "TYROSINE KINASE",
                ScanTermPolarity::Positive,
            )],
        )?;
        let unpruned_desc_us = t2.elapsed().as_micros();

        let t3 = std::time::Instant::now();
        let bloom_desc_hits = bench_idx.scan_description_contains("tyrosine kinase")?;
        let bloom_desc_us = t3.elapsed().as_micros();
        assert_eq!(bloom_desc_hits, unpruned_desc_hits);
        eprintln!(
            "[BENCH RM-99/RM-100 4096 seqs] acc_legacy={legacy_acc_us}us vs acc_bloom={bloom_acc_us}us | desc_unpruned={unpruned_desc_us}us vs desc_bloom={bloom_desc_us}us"
        );

        Ok(())
    }

    #[test]
    fn test_pod_section_span_slice_and_unaligned_get_pod() {
        let empty = PodSectionSpan::<u64>::default();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert!(empty.slice(&[1, 2, 3, 4]).is_empty());
        assert_eq!(empty.get_pod(&[1, 2, 3, 4], 0), None);

        // 1-byte aligned LcpSkipLen slice
        let raw_lcp = [7u8, 12u8, 19u8];
        let lcp_span = PodSectionSpan::<LcpSkipLen>::new(0..3, 3);
        assert!(!lcp_span.is_empty());
        assert_eq!(lcp_span.len(), 3);
        assert_eq!(
            lcp_span.slice(&raw_lcp),
            &[LcpSkipLen(7), LcpSkipLen(12), LcpSkipLen(19)]
        );

        // Intentionally odd (1-byte shifted) offset for u64 to prove unaligned get_pod safety
        let mut unaligned_buf = vec![0xFFu8];
        unaligned_buf.extend_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
        unaligned_buf.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        let u64_span = PodSectionSpan::<u64>::new(1..17, 2);
        assert_eq!(
            u64_span.get_pod(&unaligned_buf, 0),
            Some(0x0102_0304_0506_0708u64)
        );
        assert_eq!(
            u64_span.get_pod(&unaligned_buf, 1),
            Some(0x1122_3344_5566_7788u64)
        );
        assert_eq!(u64_span.get_pod(&unaligned_buf, 2), None);
    }

    #[test]
    fn test_multi_key_ec_and_gene_prefix_bitmap_union_retains_overlapping_seq() -> anyhow::Result<()>
    {
        use crate::metadata::{CsrStringSpool, HeaderPageCodec, StreamingMetadataBuilder};

        let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Zstd);
        builder.push_sequence(
            "SEQ0",
            "Kinase OS=Homo sapiens OX=9606 GN=BRCA1 EC=2.4.1.15",
            TaxId::new(9606),
            None,
            100,
        )?;
        builder.push_sequence(
            "SEQ1",
            "Kinase OS=Homo sapiens OX=9606 GN=BRCA2 EC=2.4.1.16",
            TaxId::new(9606),
            None,
            100,
        )?;
        builder.push_sequence(
            "SEQ2",
            "Kinase OS=Homo sapiens OX=9606 GN=BRCA2 EC=2.4.1.16",
            TaxId::new(9606),
            None,
            100,
        )?;
        let mut raw = builder.finish(CsrStringSpool::new())?;

        let mut bm_12 = Vec::new();
        RoaringBitmap::from_iter([1u32, 2u32]).serialize_into(&mut bm_12)?;
        let mut bm_01 = Vec::new();
        RoaringBitmap::from_iter([0u32, 1u32]).serialize_into(&mut bm_01)?;
        assert_eq!(bm_12.len(), bm_01.len());

        let mut patched = 0usize;
        for pos in 0..=raw.len().saturating_sub(bm_12.len()) {
            if raw[pos..pos + bm_12.len()] == bm_12[..] {
                raw[pos..pos + bm_01.len()].copy_from_slice(&bm_01);
                patched += 1;
            }
        }
        assert!(
            patched >= 2,
            "expected gene BRCA2 and EC 2.4.1.16 bitmaps to be patched, got {patched}"
        );

        let idx = MetadataIndex::from_owned_bytes(Bytes::from(raw))?;
        let ec_hits = idx.bitmap_for_ec_prefix("2.4", None);
        assert!(
            ec_hits.contains(0),
            "SeqId(0) indexed under both EC 2.4.1.15 and 2.4.1.16 must be retained"
        );
        assert_eq!(ec_hits.iter().collect::<Vec<_>>(), vec![0, 1]);

        let gene_hits = idx.bitmap_for_gene_prefix("BRCA", None);
        assert!(
            gene_hits.contains(0),
            "SeqId(0) indexed under both BRCA1 and BRCA2 must be retained"
        );
        assert_eq!(gene_hits.iter().collect::<Vec<_>>(), vec![0, 1]);
        Ok(())
    }
}
