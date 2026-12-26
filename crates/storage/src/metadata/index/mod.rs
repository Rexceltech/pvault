//! Read-Only Section 4 `MetadataIndex` Query Engine (`pvault_storage::metadata::index`).

mod accession_scans;
mod clade;
mod cursor;
mod description_scans;
mod parser;
mod postings;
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
    MAX_SUPERKINGDOM_SLOTS, SuperkingdomRankLut, SuperkingdomSlot, TaxRankCount, TaxonSummaryEntry,
    TaxonomicSummary,
};

use crate::metadata::page_builder::{
    decode_page_slot_from_cursor_with, expand_normalized_description_into,
};
use crate::metadata::page_slot_codec::{find_rep_sentinel, find_tax_sentinel};
use crate::metadata::{
    AsciiFenceKey64, BitmapIndexEntryV2, FamilyMappingMode, HeaderPageCodec,
    HeaderPageTrigramBloom256, LcpSkipLen, META_FLAG_DFS_RANK_ORDERED_TAX,
    META_FLAG_TAX_SPECIES_LUT, SuperblockIdx,
};
use bytes::Bytes;
use core::cell::RefCell;
use core::num::{NonZeroU32, NonZeroU64};
use core::ops::Range;
use parking_lot::Mutex;
use pvault_core::types::{
    ByteExtent, FamilyId, LengthBucket, ProteinExistence, SeqId, ShardId, SubcellularLocation,
    TaxId,
};
use roaring::RoaringBitmap;
use std::sync::atomic::AtomicU64;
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

pub(super) static NEXT_METADATA_INDEX_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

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
    pub(crate) fn advise_willneed_ranges(
        &self,
        ranges: &[(usize, usize)],
        policy: crate::os_io::CoalescePolicy,
    ) {
        if let Self::MappedPvpackMmap { mmap, .. } = self {
            crate::os_io::advise_mmap_ranges(
                mmap,
                ranges,
                crate::os_io::ExtentAdvice::WillNeed,
                policy,
            );
        }
    }

    #[inline]
    pub(crate) fn advise_access_pattern(&self, hint: crate::backend::AccessPatternHint) {
        if let Self::MappedPvpackMmap { mmap, .. } = self {
            crate::backend::MmapSliceOwner::advise_whole_file_access_pattern(mmap, hint);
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
    pub(super) length_bitmaps: [OnceLock<RoaringBitmap>; LengthBucket::COUNT],
    pub(super) length_cardinalities: [OnceLock<u64>; LengthBucket::COUNT],
    pub(super) pe_bitmaps: [OnceLock<RoaringBitmap>; ProteinExistence::COUNT],
    pub(super) pe_cardinalities: [OnceLock<u64>; ProteinExistence::COUNT],
    pub(super) reviewed_bitmap: OnceLock<RoaringBitmap>,
    pub(super) reviewed_cardinality: OnceLock<u64>,
    pub(super) location_bitmaps: [OnceLock<RoaringBitmap>; SubcellularLocation::COUNT],
    pub(super) location_cardinalities: [OnceLock<u64>; SubcellularLocation::COUNT],
    pub(super) tax_desc_cardinality_order: OnceLock<Arc<[(u32, u32)]>>,
    pub(super) top_tax_bitmaps: OnceLock<Arc<[OnceLock<RoaringBitmap>]>>,
    pub(super) superkingdom_rank_lut: OnceLock<Arc<SuperkingdomRankLut>>,
    pub(super) superkingdom_bitmaps: OnceLock<SuperkingdomBitmapList>,
    pub(super) superkingdom_cardinalities: OnceLock<Arc<[(TaxId, u64)]>>,
    pub(super) hot_bitmaps: BoundedBitmapCache,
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

    /// Detaches any companion [`crate::taxonomy::TaxPvtaxView`] side-table from this index,
    /// resetting cached superkingdom LUTs (`INV-SCI-EXTERNAL-ORACLE-1(c)` abstention testing).
    #[inline]
    pub fn clear_taxonomy(&mut self) {
        self.data.taxonomy = None;
        self.superkingdom_rank_lut = OnceLock::new();
        self.superkingdom_bitmaps = OnceLock::new();
        self.superkingdom_cardinalities = OnceLock::new();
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

    /// Returns the relative byte span (`start..end`) of the compressed 128-sequence `page_arena`
    /// inside Section 4 (`MetadataArena`).
    #[inline]
    #[must_use]
    pub fn page_arena_relative_span(&self) -> Range<usize> {
        self.data.pages.arena_span.clone()
    }

    /// Returns the 5 compact directory spans inside Section 4 (`MetadataArena`) eligible for
    /// budget-bounded startup `MADV_WILLNEED` warming (`INV-MADVISE-2TIER-WHOLE-FILE-THP-1`,
    /// `INV-MADVISE-STARTUP-BUDGET-3`), excluding the large `seq_tax_u16`, `seq_tax_u32`,
    /// and `page_trigram_bloom` planar arrays.
    #[inline]
    #[must_use]
    pub fn willneed_dir_relative_spans(&self) -> [Range<usize>; 5] {
        let d = &self.data;
        [
            0..d.acc.bucket_arena_span.start,
            d.acc.seq_to_acc_slot.byte_range.end..d.tax.seq_tax_u16.byte_range.start,
            d.tax.seq_tax_u32.byte_range.end..d.family.bitmap_arena_span.start,
            d.family.bitmap_arena_span.end..d.gene.bitmap_arena_span.start,
            d.ec.bitmap_arena_span.end..d.pages.arena_span.start,
        ]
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

    /// Reconstructs the exact accession string for `seq_id` into caller-owned `out` (`out.clear()`
    /// first) in $O(1)$ time without allocating a fresh `String` per lookup (`INV-P2-PROSE-DESC`).
    #[inline]
    pub fn get_accession_into(&self, seq_id: SeqId, out: &mut String) -> bool {
        self.resolve_accession_into(seq_id, out)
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

    /// Appends unique external `.pvpack` `HeaderPage` [`ByteExtent`]s covering `seq_ids` into
    /// `out` (deduplicated by `page_idx = raw_id >> 7`). No-op for inline header arenas or empty
    /// `pages.dir` (`INV-HEADER-BATCH-DEFER-4`, `INV-COLD-DEMOTE-SCOPED-3`).
    pub fn collect_header_page_extents(&self, seq_ids: &[SeqId], out: &mut Vec<ByteExtent>) {
        if seq_ids.is_empty()
            || !self.data.pages.arena_span.is_empty()
            || self.data.pages.dir.is_empty()
        {
            return;
        }
        let num_seqs = self.data.header.num_seqs as usize;
        let mut page_indices: Vec<usize> = seq_ids
            .iter()
            .filter_map(|sid| {
                let idx = sid.get() as usize;
                (idx < num_seqs).then_some(idx / Self::SEQS_PER_HEADER_PAGE)
            })
            .collect();
        if page_indices.is_empty() {
            return;
        }
        page_indices.sort_unstable();
        page_indices.dedup();
        out.reserve(page_indices.len());
        for page_idx in page_indices {
            if let Some((pack_off, comp_len)) = self.page_external_pack_span(page_idx)
                && comp_len > 0
                && let Ok(len_u32) = u32::try_from(comp_len)
            {
                out.push(ByteExtent::new(
                    ShardId::MONOLITHIC,
                    pack_off as u64,
                    len_u32,
                ));
            }
        }
    }

    /// Deduplicates external `.pvpack` `HeaderPage`s for `seq_ids` and issues one coalesced
    /// batched `MADV_WILLNEED` burst (`INV-HEADER-BATCH-DEFER-4`).
    pub fn prefetch_header_pages(&self, seq_ids: &[SeqId]) {
        if seq_ids.is_empty()
            || !self.data.pages.arena_span.is_empty()
            || self.data.pages.dir.is_empty()
            || !self.data.cold_payload_source.has_mmap()
        {
            return;
        }
        let num_seqs = self.data.header.num_seqs as usize;
        let mut page_indices: Vec<usize> = seq_ids
            .iter()
            .filter_map(|sid| {
                let idx = sid.get() as usize;
                (idx < num_seqs).then_some(idx / Self::SEQS_PER_HEADER_PAGE)
            })
            .collect();
        if page_indices.is_empty() {
            return;
        }
        page_indices.sort_unstable();
        page_indices.dedup();
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(page_indices.len());
        for page_idx in page_indices {
            if let Some((pack_off, comp_len)) = self.page_external_pack_span(page_idx)
                && comp_len > 0
            {
                ranges.push((pack_off, comp_len));
            }
        }
        self.data
            .cold_payload_source
            .advise_willneed_ranges(&ranges, crate::os_io::CoalescePolicy::GapBridgeEbs256K);
    }

    /// Resolves `(accession, description)` for every `SeqId` in `seq_ids` while issuing a single
    /// deduplicated coalesced `MADV_WILLNEED` burst over external `.pvpack` `HeaderPage`s and
    /// decoding in ascending `(page_idx, seq_id)` order to maximize 1-slot
    /// `TLS_DECOMPRESSED_HEADER_PAGE` cursor reuse, returning results in exact caller order
    /// (`INV-HEADER-BATCH-DEFER-4`).
    #[must_use]
    pub fn get_headers_batch(&self, seq_ids: &[SeqId]) -> Vec<anyhow::Result<(String, String)>> {
        let n = seq_ids.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![self.get_header(seq_ids[0])];
        }
        if self.data.pages.dir.is_empty() {
            return seq_ids
                .iter()
                .map(|&sid| self.get_accession(sid).map(|acc| (acc, String::new())))
                .collect();
        }
        self.prefetch_header_pages(seq_ids);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by_key(|&i| seq_ids[i].get());
        let mut out: Vec<Option<anyhow::Result<(String, String)>>> = (0..n).map(|_| None).collect();
        for idx in order {
            out[idx] = Some(self.get_header(seq_ids[idx]));
        }
        out.into_iter()
            .map(|slot| slot.unwrap_or_else(|| Err(anyhow::anyhow!("Missing batch header slot"))))
            .collect()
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

    pub(super) fn find_tax_dir_entry(&self, tax_id: TaxId) -> Option<(BitmapIndexEntryV2, usize)> {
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

    /// Returns the canonical organism name at dictionary `rank_idx` in $O(1)$ zero-copy time
    /// directly from Section 4's `tax_organism_names` CSR dictionary (`INV-DSL-SPECIES-LINEAR-9`).
    #[inline]
    #[must_use]
    pub fn tax_organism_name_by_rank(&self, rank_idx: usize) -> Option<&str> {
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
}

#[cfg(test)]
mod tests;
