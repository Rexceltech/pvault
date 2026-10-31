//! Read-Only Section 4 `MetadataIndex` Query Engine (`pvault_storage::metadata::index`).

mod cursor;
mod scans;

pub use crate::metadata::accession::{
    DecodedAccessionStemEntry, SpeciesNamespacePresence, UniProtPipePrefixPresence,
    UniRef100PrefixPresence, extract_uniprot_protein_stem, parse_accession_residue_span,
};
pub use crate::metadata::csr::ZeroCopyStringTable;
pub use cursor::SortedStemJoinCursor;

use crate::metadata::csr::{cmp_ascii_case_insensitive, family_stem};
use crate::metadata::io::{read_pod_span, read_span, read_span_u64, read_u32};
use crate::metadata::page_builder::{
    REP_ID_EXACT_SENTINEL_BYTE, REP_ID_STRIPPED_SENTINEL_BYTE, TAX_N1_ORGANISM_SENTINEL_BYTE,
    TAX_ORGANISM_SENTINEL_BYTE, decode_page_slot_with, expand_normalized_description,
};
use crate::metadata::{
    AsciiFenceKey64, BitmapIndexEntryV2, FamilyMappingMode, HeaderPageCodec, LcpSkipLen,
    SuperblockIdx,
};
use bytes::Bytes;
use core::cell::RefCell;
use core::num::{NonZeroU32, NonZeroU64};
use core::ops::Range;
use pvault_core::types::{
    ByteExtent, FamilyId, GeneSymbol, LengthBucket, ProteinExistence, SeqId, ShardId, TaxId,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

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
    entries: [Option<(BitmapCacheKey, Arc<RoaringBitmap>)>; 4],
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
            if let Some((k, bm)) = slot
                && *k == key
            {
                return Some(Arc::clone(bm));
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, key: BitmapCacheKey, bm: Arc<RoaringBitmap>) {
        for slot in &mut self.entries {
            if let Some((k, existing)) = slot
                && *k == key
            {
                *existing = bm;
                return;
            }
        }
        for slot in &mut self.entries {
            if slot.is_none() {
                *slot = Some((key, bm));
                return;
            }
        }
        let idx = (self.hand & 3) as usize;
        self.entries[idx] = Some((key, bm));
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
    pub const MAX_CACHEABLE_SERIALIZED_BYTES: usize = 256 * 1024;
    pub const MAX_CACHEABLE_CLADE_SERIALIZED_BYTES: usize = 64 * 1024 * 1024;

    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sets: [const { Mutex::new(BitmapCacheSet::new()) }; 16],
        }
    }

    #[inline]
    pub fn get(&self, key: BitmapCacheKey) -> Option<Arc<RoaringBitmap>> {
        let guard = self.sets[key.shard_index()]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(key)
    }

    #[inline]
    pub fn insert(&self, key: BitmapCacheKey, bm: Arc<RoaringBitmap>) {
        let mut guard = self.sets[key.shard_index()]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key, bm);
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

#[inline]
#[must_use]
fn roaring_serialized_descriptive_header(bytes: &[u8]) -> Option<&[u8]> {
    const SERIAL_COOKIE_NO_RUNCONTAINER: u32 = 12346;
    const SERIAL_COOKIE: u32 = 12347;

    let cookie_bytes = bytes.get(0..4)?;
    let cookie = u32::from_le_bytes([
        cookie_bytes[0],
        cookie_bytes[1],
        cookie_bytes[2],
        cookie_bytes[3],
    ]);

    let (num_containers, desc_hdr_start) = if cookie == SERIAL_COOKIE_NO_RUNCONTAINER {
        let count_bytes = bytes.get(4..8)?;
        let count = usize::try_from(u32::from_le_bytes([
            count_bytes[0],
            count_bytes[1],
            count_bytes[2],
            count_bytes[3],
        ]))
        .ok()?;
        (count, 8usize)
    } else if (cookie & 0xFFFF) == SERIAL_COOKIE {
        let count = ((cookie >> 16) as usize).checked_add(1)?;
        let run_bitset_bytes = count.checked_add(7)? / 8;
        (count, 4usize.checked_add(run_bitset_bytes)?)
    } else {
        return None;
    };

    let desc_hdr_bytes = num_containers.checked_mul(4)?;
    let desc_hdr_end = desc_hdr_start.checked_add(desc_hdr_bytes)?;
    bytes.get(desc_hdr_start..desc_hdr_end)
}

/// Computes the exact cardinality (`u64`) of a standard serialized `RoaringBitmap` byte slice
/// in $O(\text{containers})$ time with **zero heap allocations** by summing the 16-bit container
/// descriptive header (`INV-ROARING-HEADER-CARDINALITY`).
#[inline]
#[must_use]
pub(in crate::metadata) fn roaring_serialized_cardinality_header_only(bytes: &[u8]) -> Option<u64> {
    let desc_hdr = roaring_serialized_descriptive_header(bytes)?;
    let mut total_card = 0u64;
    for chunk in desc_hdr.as_chunks::<4>().0 {
        let card_minus_1 = u16::from_le_bytes([chunk[2], chunk[3]]);
        total_card += u64::from(card_minus_1) + 1;
    }
    Some(total_card)
}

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
    /// 4 contiguous directory and planar spans (`MADV_HUGEPAGE` when `>= 2 MiB`).
    pub hugepage_spans: [Range<usize>; 4],
    /// 4 sparse random-access arenas (`MADV_RANDOM` on page-aligned interior).
    pub random_spans: [Range<usize>; 4],
    /// 5 compact directory spans eligible for startup `MADV_WILLNEED` prefetching
    /// (excludes `seq_tax_u16` and `seq_tax_u32` planar columns).
    pub willneed_dir_spans: [Range<usize>; 5],
}

static NEXT_METADATA_INDEX_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

const MAX_TLS_TAX_COUNTS_CAP: usize = 1_048_576;

struct TaxAccumScratch {
    counts: Vec<u32>,
    touched_ranks: Vec<u32>,
}

impl TaxAccumScratch {
    #[inline]
    const fn new() -> Self {
        Self {
            counts: Vec::new(),
            touched_ranks: Vec::new(),
        }
    }

    #[inline]
    fn reset_and_trim_high_water(&mut self) {
        for &rank_u32 in &self.touched_ranks {
            if let Some(slot) = self.counts.get_mut(rank_u32 as usize) {
                *slot = 0;
            }
        }
        self.touched_ranks.clear();
        if self.counts.capacity() > MAX_TLS_TAX_COUNTS_CAP {
            self.counts.clear();
            self.counts.shrink_to(65_536);
        }
        if self.touched_ranks.capacity() > MAX_TLS_TAX_COUNTS_CAP {
            self.touched_ranks.shrink_to(16_384);
        }
    }
}

thread_local! {
    static TLS_DECOMPRESSED_HEADER_PAGE: RefCell<(u64, u32, Vec<u8>)> = const { RefCell::new((0, u32::MAX, Vec::new())) };
    static TLS_TAX_ACCUM: std::cell::Cell<Option<TaxAccumScratch>> = const { std::cell::Cell::new(None) };
}

struct TlsTaxAccumGuard {
    scratch: Option<TaxAccumScratch>,
}

impl TlsTaxAccumGuard {
    #[inline]
    fn acquire(tax_dir_count: usize) -> Self {
        let mut scratch = TLS_TAX_ACCUM
            .with(std::cell::Cell::take)
            .unwrap_or_else(TaxAccumScratch::new);
        if scratch.counts.len() < tax_dir_count {
            scratch.counts.resize(tax_dir_count, 0);
        }
        scratch.touched_ranks.clear();
        Self {
            scratch: Some(scratch),
        }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut TaxAccumScratch {
        match self.scratch.as_mut() {
            Some(s) => s,
            None => unreachable!("TlsTaxAccumGuard always holds Some until Drop"),
        }
    }
}

impl Drop for TlsTaxAccumGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(mut scratch) = self.scratch.take() {
            scratch.reset_and_trim_high_water();
            TLS_TAX_ACCUM.with(|cell| cell.set(Some(scratch)));
        }
    }
}

#[inline]
pub(in crate::metadata) fn collect_sparse_tax_counts_with_tls<F>(
    tax_dir_count: usize,
    populate: F,
) -> Vec<(usize, u32)>
where
    F: FnOnce(&mut [u32], &mut Vec<u32>),
{
    let mut guard = TlsTaxAccumGuard::acquire(tax_dir_count);
    let scratch = guard.get_mut();
    populate(
        &mut scratch.counts[..tax_dir_count],
        &mut scratch.touched_ranks,
    );
    let mut pairs = Vec::with_capacity(scratch.touched_ranks.len());
    for rank_u32 in scratch.touched_ranks.drain(..) {
        let rank_idx = rank_u32 as usize;
        let cnt = scratch.counts[rank_idx];
        scratch.counts[rank_idx] = 0;
        if cnt > 0 {
            pairs.push((rank_idx, cnt));
        }
    }
    pairs
}

/// Closed domain sum type representing the backing source for external cold 128-sequence
/// compressed header pages in `Monolithic` mode.
#[derive(Clone, Default)]
pub enum ColdPayloadSource {
    #[default]
    None,
    /// Zero-copy `mmap`-backed `.pvpack` payload (`LocalMmapStorage`).
    MappedPvpack(Bytes),
    /// On-demand range fetcher backed by `ObjectStoreCachedStorage` (or any remote extent provider).
    RemoteExtentFetcher(Arc<dyn Fn(ByteExtent) -> anyhow::Result<Bytes> + Send + Sync>),
}

impl core::fmt::Debug for ColdPayloadSource {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::None => f.write_str("ColdPayloadSource::None"),
            Self::MappedPvpack(b) => f
                .debug_tuple("ColdPayloadSource::MappedPvpack")
                .field(&b.len())
                .finish(),
            Self::RemoteExtentFetcher(_) => {
                f.write_str("ColdPayloadSource::RemoteExtentFetcher(..)")
            }
        }
    }
}

/// Cohesive immutable deserialized layout for [`MetadataIndex`].
#[derive(Clone, Debug, Default)]
pub(super) struct MetadataIndexData {
    pub(super) instance_id: u64,
    pub(super) raw_bytes: Bytes,
    pub(super) num_seqs: u32,
    pub(super) page_codec: HeaderPageCodec,
    pub(super) family_mapping_mode: FamilyMappingMode,
    pub(super) acc_bucket_offsets_span: Range<usize>,
    pub(super) acc_bucket_offsets_count: usize,
    pub(super) sb_lcp_lens_span: Range<usize>,
    pub(super) sb_lcp_lens_count: usize,
    pub(super) sb_first_keys: ZeroCopyStringTable,
    pub(super) acc_bucket_fences_span: Range<usize>,
    pub(super) acc_bucket_fences_count: usize,
    pub(super) acc_bucket_arena_span: Range<usize>,
    pub(super) seq_to_acc_slot_span: Range<usize>,
    pub(super) seq_to_acc_slot_count: usize,
    pub(super) species_dict: ZeroCopyStringTable,
    pub(super) seq_tax_u16_span: Range<usize>,
    pub(super) seq_tax_u16_count: usize,
    pub(super) seq_tax_u32_span: Range<usize>,
    pub(super) seq_tax_u32_count: usize,
    pub(super) tax_dir_span: Range<usize>,
    pub(super) tax_dir_count: usize,
    pub(super) family_dir_span: Range<usize>,
    pub(super) family_dir_count: usize,
    pub(super) bitmap_arena_span: Range<usize>,
    pub(super) tax_organism_names: ZeroCopyStringTable,
    pub(super) length_bitmap_spans: [Range<usize>; LengthBucket::COUNT],
    pub(super) pe_bitmap_spans: [Range<usize>; ProteinExistence::COUNT],
    pub(super) reviewed_bitmap_span: Range<usize>,
    pub(super) gene_names: ZeroCopyStringTable,
    pub(super) gene_bitmap_offsets_span: Range<usize>,
    pub(super) gene_bitmap_offsets_count: usize,
    pub(super) gene_bitmap_arena_span: Range<usize>,
    pub(super) family_names: ZeroCopyStringTable,
    pub(super) family_name_order_span: Range<usize>,
    pub(super) family_name_order_count: usize,
    pub(super) page_dir_span: Range<usize>,
    pub(super) page_dir_count: usize,
    pub(super) page_arena_span: Range<usize>,
    pub(super) cold_payload_source: ColdPayloadSource,
    pub(super) taxonomy: Option<Arc<crate::taxonomy::TaxPvtaxView>>,
}

/// Zero-copy view over Section 4 (`Metadata & Bitmap Index Arena`) that opens in `< 5 µs`
/// without copying byte arenas, scanning UTF-8 strings, or allocating inverse permutation tables.
#[derive(Debug)]
pub struct MetadataIndex {
    pub(super) data: MetadataIndexData,
    length_bitmaps: [OnceLock<RoaringBitmap>; LengthBucket::COUNT],
    pe_bitmaps: [OnceLock<RoaringBitmap>; ProteinExistence::COUNT],
    reviewed_bitmap: OnceLock<RoaringBitmap>,
    tax_desc_cardinality_order: OnceLock<Arc<[(u32, u32)]>>,
    top_tax_bitmaps: OnceLock<Arc<[OnceLock<RoaringBitmap>]>>,
    hot_bitmaps: BoundedBitmapCache,
}

impl Default for MetadataIndex {
    fn default() -> Self {
        Self {
            data: MetadataIndexData::default(),
            length_bitmaps: core::array::from_fn(|_| OnceLock::new()),
            pe_bitmaps: core::array::from_fn(|_| OnceLock::new()),
            reviewed_bitmap: OnceLock::new(),
            tax_desc_cardinality_order: OnceLock::new(),
            top_tax_bitmaps: OnceLock::new(),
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
        let reviewed_bitmap = OnceLock::new();
        if let Some(bm) = self.reviewed_bitmap.get() {
            let _ = reviewed_bitmap.set(bm.clone());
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
            pe_bitmaps: core::array::from_fn(|i| {
                let lock = OnceLock::new();
                if let Some(bm) = self.pe_bitmaps[i].get() {
                    let _ = lock.set(bm.clone());
                }
                lock
            }),
            reviewed_bitmap,
            tax_desc_cardinality_order,
            top_tax_bitmaps,
            hot_bitmaps: BoundedBitmapCache::new(),
        }
    }
}

impl MetadataIndex {
    pub const SEQS_PER_HEADER_PAGE: usize = 128;
    pub(in crate::metadata) const CACHED_TOP_TAX_BITMAPS: usize = 256;

    /// Deserializes `MetadataIndex` from a Section 4 byte slice.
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
            pe_bitmaps: core::array::from_fn(|_| OnceLock::new()),
            reviewed_bitmap: OnceLock::new(),
            tax_desc_cardinality_order: OnceLock::new(),
            top_tax_bitmaps: OnceLock::new(),
            hot_bitmaps: BoundedBitmapCache::new(),
        })
    }

    fn parse_metadata_index_data(raw_bytes: Bytes) -> anyhow::Result<MetadataIndexData> {
        let bytes = &raw_bytes[..];
        let mut cursor = 0usize;

        let num_seqs = read_u32(bytes, &mut cursor)?;
        let &codec_byte = bytes
            .get(cursor)
            .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading HeaderPageCodec"))?;
        let &fam_mode_byte = bytes
            .get(cursor + 1)
            .ok_or_else(|| anyhow::anyhow!("Unexpected EOF reading FamilyMappingMode"))?;
        cursor += 2;
        let page_codec = HeaderPageCodec::decode_versioned_tag(codec_byte)
            .ok_or_else(|| anyhow::anyhow!("Unknown HeaderPageCodec {codec_byte}"))?;
        let family_mapping_mode = FamilyMappingMode::from_u8(fam_mode_byte)
            .ok_or_else(|| anyhow::anyhow!("Unknown FamilyMappingMode {fam_mode_byte}"))?;

        let (acc_bucket_offsets_span, acc_bucket_offsets_count) =
            read_pod_span::<u64>(bytes, &mut cursor)?;
        let (sb_lcp_lens_span, sb_lcp_lens_count) =
            read_pod_span::<LcpSkipLen>(bytes, &mut cursor)?;
        let sb_first_keys = ZeroCopyStringTable::from_v2_csr(bytes, &mut cursor)?;
        let (acc_bucket_fences_span, acc_bucket_fences_count) =
            read_pod_span::<AsciiFenceKey64>(bytes, &mut cursor)?;
        let acc_bucket_arena_span = read_span_u64(bytes, &mut cursor)?;
        let (seq_to_acc_slot_span, seq_to_acc_slot_count) =
            read_pod_span::<u32>(bytes, &mut cursor)?;
        let species_dict = ZeroCopyStringTable::from_v2_csr(bytes, &mut cursor)?;

        let (seq_tax_u16_span, seq_tax_u16_count) = read_pod_span::<u16>(bytes, &mut cursor)?;
        let (seq_tax_u32_span, seq_tax_u32_count) = read_pod_span::<u32>(bytes, &mut cursor)?;
        let (tax_dir_span, tax_dir_count) =
            read_pod_span::<BitmapIndexEntryV2>(bytes, &mut cursor)?;
        let (family_dir_span, family_dir_count) =
            read_pod_span::<BitmapIndexEntryV2>(bytes, &mut cursor)?;
        let bitmap_arena_span = read_span_u64(bytes, &mut cursor)?;
        let tax_organism_names = ZeroCopyStringTable::from_v2_csr(bytes, &mut cursor)?;

        let mut length_bitmap_spans: [Range<usize>; LengthBucket::COUNT] =
            core::array::from_fn(|_| 0..0);
        for slot in &mut length_bitmap_spans {
            *slot = read_span(bytes, &mut cursor)?;
        }

        let mut pe_bitmap_spans: [Range<usize>; ProteinExistence::COUNT] =
            core::array::from_fn(|_| 0..0);
        for slot in &mut pe_bitmap_spans {
            *slot = read_span(bytes, &mut cursor)?;
        }
        let reviewed_bitmap_span = read_span(bytes, &mut cursor)?;
        let gene_names = ZeroCopyStringTable::from_v2_csr(bytes, &mut cursor)?;
        let (gene_bitmap_offsets_span, gene_bitmap_offsets_count) =
            read_pod_span::<u64>(bytes, &mut cursor)?;
        let gene_bitmap_arena_span = read_span_u64(bytes, &mut cursor)?;

        let family_names = ZeroCopyStringTable::from_v2_csr(bytes, &mut cursor)?;
        let (family_name_order_span, family_name_order_count) =
            read_pod_span::<u32>(bytes, &mut cursor)?;

        let (page_dir_span, page_dir_count) = read_pod_span::<u64>(bytes, &mut cursor)?;
        let page_arena_span = read_span_u64(bytes, &mut cursor)?;

        Ok(MetadataIndexData {
            instance_id: NEXT_METADATA_INDEX_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            raw_bytes,
            num_seqs,
            page_codec,
            family_mapping_mode,
            acc_bucket_offsets_span,
            acc_bucket_offsets_count,
            sb_lcp_lens_span,
            sb_lcp_lens_count,
            sb_first_keys,
            acc_bucket_fences_span,
            acc_bucket_fences_count,
            acc_bucket_arena_span,
            seq_to_acc_slot_span,
            seq_to_acc_slot_count,
            species_dict,
            seq_tax_u16_span,
            seq_tax_u16_count,
            seq_tax_u32_span,
            seq_tax_u32_count,
            tax_dir_span,
            tax_dir_count,
            family_dir_span,
            family_dir_count,
            bitmap_arena_span,
            tax_organism_names,
            length_bitmap_spans,
            pe_bitmap_spans,
            reviewed_bitmap_span,
            gene_names,
            gene_bitmap_offsets_span,
            gene_bitmap_offsets_count,
            gene_bitmap_arena_span,
            family_names,
            family_name_order_span,
            family_name_order_count,
            page_dir_span,
            page_dir_count,
            page_arena_span,
            cold_payload_source: ColdPayloadSource::None,
            taxonomy: None,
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
    }

    /// Builder-style attachment for a companion [`crate::taxonomy::TaxPvtaxView`] side-table (`RM-89`).
    #[inline]
    #[must_use]
    pub fn with_taxonomy(mut self, pvtax: Arc<crate::taxonomy::TaxPvtaxView>) -> Self {
        self.data.taxonomy = Some(pvtax);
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
        self.data.num_seqs
    }

    #[inline]
    #[must_use]
    pub const fn page_codec(&self) -> HeaderPageCodec {
        self.data.page_codec
    }

    #[inline]
    #[must_use]
    pub const fn family_mapping_mode(&self) -> FamilyMappingMode {
        self.data.family_mapping_mode
    }

    /// Returns the relative byte span (`start..end`) of the front-coded `acc_bucket_arena`
    /// inside Section 4 (`MetadataArena`).
    #[inline]
    #[must_use]
    pub fn acc_bucket_arena_relative_span(&self) -> Range<usize> {
        self.data.acc_bucket_arena_span.clone()
    }

    /// Returns the relative byte span (`start..end`) of the compressed 128-sequence `page_arena`
    /// inside Section 4 (`MetadataArena`).
    #[inline]
    #[must_use]
    pub fn page_arena_relative_span(&self) -> Range<usize> {
        self.data.page_arena_span.clone()
    }

    /// Returns the Section 4 (`MetadataArena`) sub-span geometry partitioned by access pattern
    /// (`INV-MADVISE-SUBSPAN-LAYOUT-2`):
    /// - `hugepage_spans`: 4 contiguous directory and planar spans (`MADV_HUGEPAGE` if `>= 2 MiB`).
    /// - `random_spans`: 4 sparse random-access arenas (`MADV_RANDOM`, page-safe interior rounding).
    /// - `willneed_dir_spans`: 5 compact directory spans eligible for startup `MADV_WILLNEED`
    ///   (excluding the large `seq_tax_u16` and `seq_tax_u32` planar arrays).
    #[inline]
    #[must_use]
    pub fn madvise_relative_spans(&self) -> MetadataMadviseSpans {
        let d = &self.data;
        MetadataMadviseSpans {
            hugepage_spans: [
                0..d.acc_bucket_arena_span.start,
                d.seq_to_acc_slot_span.end..d.bitmap_arena_span.start,
                d.bitmap_arena_span.end..d.gene_bitmap_arena_span.start,
                d.gene_bitmap_arena_span.end..d.page_arena_span.start,
            ],
            random_spans: [
                d.acc_bucket_arena_span.start..d.seq_to_acc_slot_span.end,
                d.bitmap_arena_span.clone(),
                d.gene_bitmap_arena_span.clone(),
                d.page_arena_span.clone(),
            ],
            willneed_dir_spans: [
                0..d.acc_bucket_arena_span.start,
                d.seq_to_acc_slot_span.end..d.seq_tax_u16_span.start,
                d.seq_tax_u32_span.end..d.bitmap_arena_span.start,
                d.bitmap_arena_span.end..d.gene_bitmap_arena_span.start,
                d.gene_bitmap_arena_span.end..d.page_arena_span.start,
            ],
        }
    }

    /// Returns the number of entries in `page_offsets` (`0` when all prose descriptions are empty and `page_offsets` was elided).
    #[inline]
    #[must_use]
    pub const fn header_page_dir_count(&self) -> usize {
        self.data.page_dir_count
    }

    /// Returns the number of front-coded accession buckets in `acc_bucket_arena`.
    #[inline]
    #[must_use]
    pub const fn bucket_count(&self) -> usize {
        self.data.acc_bucket_offsets_count.saturating_sub(1)
    }

    /// Returns whether `species_dict` interns any `<STEM>_<SPECIES>` identifiers.
    #[inline]
    #[must_use]
    pub const fn species_namespace_presence(&self) -> SpeciesNamespacePresence {
        if self.data.species_dict.is_empty() {
            SpeciesNamespacePresence::Absent
        } else {
            SpeciesNamespacePresence::Present
        }
    }

    /// Returns the number of sorted entries in `family_name_order`.
    #[inline]
    #[must_use]
    pub const fn family_name_order_len(&self) -> usize {
        self.data.family_name_order_count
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
        if idx >= self.data.acc_bucket_offsets_count {
            return None;
        }
        let b = self
            .data
            .raw_bytes
            .get(self.data.acc_bucket_offsets_span.start + idx * 8..)?
            .get(..8)?;
        Some(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// Returns the number of 64-bucket superblocks in the Section 4 fence directory (`RM-65` Part 1).
    #[inline]
    #[must_use]
    pub const fn superblock_count(&self) -> usize {
        self.data.sb_lcp_lens_count
    }

    #[inline]
    #[must_use]
    pub(in crate::metadata) fn superblock_lcp_len(&self, sb: SuperblockIdx) -> LcpSkipLen {
        let idx = sb.as_usize();
        if idx >= self.data.sb_lcp_lens_count {
            return LcpSkipLen(0);
        }
        self.data
            .raw_bytes
            .get(self.data.sb_lcp_lens_span.start + idx)
            .copied()
            .map_or(LcpSkipLen(0), LcpSkipLen)
    }

    #[inline]
    #[must_use]
    pub(in crate::metadata) fn superblock_first_acc_bytes(
        &self,
        sb: SuperblockIdx,
    ) -> Option<&[u8]> {
        self.data
            .sb_first_keys
            .get_bytes(&self.data.raw_bytes, sb.as_usize())
    }

    #[inline]
    #[must_use]
    pub(in crate::metadata) fn bucket_fence(&self, bucket_idx: usize) -> AsciiFenceKey64 {
        if bucket_idx >= self.data.acc_bucket_fences_count {
            return AsciiFenceKey64::default();
        }
        let Some(b) = self
            .data
            .raw_bytes
            .get(self.data.acc_bucket_fences_span.start + bucket_idx * 8..)
            .and_then(|s| s.get(..8))
        else {
            return AsciiFenceKey64::default();
        };
        AsciiFenceKey64::from_raw(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// Returns the total number of distinct indexed `TaxId` entries in `tax_dir`.
    #[inline]
    #[must_use]
    pub const fn tax_count(&self) -> usize {
        self.data.tax_dir_count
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
        self.data.tax_dir_count
    }

    #[inline]
    pub(in crate::metadata) fn tax_dir_entry(&self, idx: usize) -> Option<BitmapIndexEntryV2> {
        if idx >= self.data.tax_dir_count {
            return None;
        }
        let b = self
            .data
            .raw_bytes
            .get(self.data.tax_dir_span.start + idx * 16..)?
            .get(..16)?;
        Some(BitmapIndexEntryV2 {
            offset: u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            key_id: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            byte_len: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
        })
    }

    #[inline]
    pub(super) fn page_offset_range(&self, idx: usize) -> Option<(u64, u64)> {
        if idx + 1 >= self.data.page_dir_count {
            return None;
        }
        let b = self
            .data
            .raw_bytes
            .get(self.data.page_dir_span.start + idx * 8..)?
            .get(..16)?;
        Some((
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
        ))
    }

    #[inline]
    pub(super) fn page_external_pack_span(&self, idx: usize) -> Option<(usize, usize)> {
        if idx >= self.data.page_dir_count {
            return None;
        }
        let b = self
            .data
            .raw_bytes
            .get(self.data.page_dir_span.start + idx * 8..)?
            .get(..8)?;
        let entry = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let pack_off = usize::try_from(entry & 0x0000_0FFF_FFFF_FFFF).ok()?;
        let comp_len = usize::try_from(entry >> 44).ok()?;
        Some((pack_off, comp_len))
    }

    #[inline]
    fn family_order_entry(&self, pos: usize) -> Option<u32> {
        if pos >= self.data.family_name_order_count {
            return None;
        }
        let b = self
            .data
            .raw_bytes
            .get(self.data.family_name_order_span.start + pos * 4..)?
            .get(..4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    pub(super) const fn use_u24_seq_id(&self) -> bool {
        self.data.num_seqs <= 0x00FF_FFFF
    }

    /// Decompresses the 128-sequence binary-encoded header page for `seq_id` and invokes `f(accession, raw_description)`
    /// in $O(1)$ time (`~2.4 µs`, `0 B` persistent RAM), with a 1-slot thread-local page cache for sequential cluster scans.
    fn with_seq_page_line<R, F>(&self, seq_id: SeqId, f: F) -> anyhow::Result<R>
    where
        F: FnOnce(&str, &str) -> R,
    {
        let idx = seq_id.get() as usize;
        if idx >= self.data.num_seqs as usize {
            anyhow::bail!("SeqId {} out of bounds", seq_id.get());
        }
        if self.data.page_dir_count == 0 {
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
            if inst_id != 0 && guard.0 == inst_id && guard.1 == page_idx_u32 {
                return decode_page_slot_with(
                    &guard.2,
                    line_idx,
                    |i| self.data.species_dict.get(raw_all, i),
                    f,
                );
            }

            let fetched_remote: Bytes;
            let page: &[u8] = if self.data.page_arena_span.is_empty() {
                let (pack_off, comp_len) = self
                    .page_external_pack_span(page_idx)
                    .ok_or_else(|| anyhow::anyhow!("Header page {page_idx} out of bounds"))?;
                if comp_len == 0 {
                    return Ok(f("", ""));
                }
                match &self.data.cold_payload_source {
                    ColdPayloadSource::MappedPvpack(pack) => {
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
                    return Ok(f("", ""));
                }
                let base = self.data.page_arena_span.start;
                let start = base
                    .checked_add(usize::try_from(start_u64)?)
                    .ok_or_else(|| anyhow::anyhow!("Header page start overflow"))?;
                let end = base
                    .checked_add(usize::try_from(end_u64)?)
                    .ok_or_else(|| anyhow::anyhow!("Header page end overflow"))?;
                if end > self.data.page_arena_span.end {
                    anyhow::bail!("Header page slice out of bounds");
                }
                self.data
                    .raw_bytes
                    .get(start..end)
                    .ok_or_else(|| anyhow::anyhow!("Header page slice out of bounds"))?
            };
            guard.0 = 0;
            self.data
                .page_codec
                .decompress_into(page, 64 * 1024, &mut guard.2)?;
            guard.0 = inst_id;
            guard.1 = page_idx_u32;
            decode_page_slot_with(
                &guard.2,
                line_idx,
                |i| self.data.species_dict.get(raw_all, i),
                f,
            )
        })
    }

    #[inline]
    pub(in crate::metadata) fn seq_to_acc_slot_entry(
        &self,
        seq_idx: usize,
    ) -> Option<(usize, usize)> {
        if seq_idx >= self.data.seq_to_acc_slot_count {
            return None;
        }
        let b = self
            .data
            .raw_bytes
            .get(self.data.seq_to_acc_slot_span.start + seq_idx * 4..)?
            .get(..4)?;
        let packed = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let bucket_idx = (packed >> 7) as usize;
        let slot_in_bucket = (packed & 0x7F) as usize;
        Some((bucket_idx, slot_in_bucket))
    }

    /// Reconstructs the exact accession string for `seq_id` in $O(1)$ time (`< 500 ns`) directly
    /// from `seq_to_acc_slot` and `acc_bucket_arena` without touching `HeaderPages` (`INV-P2-PROSE-DESC`).
    pub fn get_accession(&self, seq_id: SeqId) -> anyhow::Result<String> {
        let idx = seq_id.get() as usize;
        if idx >= self.data.num_seqs as usize {
            anyhow::bail!("SeqId {} out of bounds", seq_id.get());
        }
        let (bucket_idx, target_slot) = self
            .seq_to_acc_slot_entry(idx)
            .ok_or_else(|| anyhow::anyhow!("Missing seq_to_acc_slot for SeqId {}", seq_id.get()))?;
        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |i: usize| self.data.species_dict.get(raw_all, i);
        let mut resolved = None;
        self.scan_bucket_raw(bucket_idx, target_slot + 1, |slot, stem_bytes, raw_slot| {
            if slot == target_slot {
                let mut full_str = String::with_capacity(32);
                crate::metadata::accession::format_decoded_accession_slot(
                    stem_bytes,
                    raw_slot,
                    sp_lookup,
                    &mut full_str,
                );
                resolved = Some(full_str);
                false
            } else {
                true
            }
        });
        resolved.ok_or_else(|| {
            anyhow::anyhow!(
                "Failed to decode accession slot {target_slot} in bucket {bucket_idx} for SeqId {}",
                seq_id.get()
            )
        })
    }

    /// Decompresses the 128-sequence prose header page for `seq_id` and returns its description string
    /// (returning `Ok(String::new())` in $O(1)$ when `page_dir_count == 0`, `INV-P2-PROSE-DESC`).
    pub fn get_description(&self, seq_id: SeqId) -> anyhow::Result<String> {
        let idx = seq_id.get() as usize;
        if idx >= self.data.num_seqs as usize {
            anyhow::bail!("SeqId {} out of bounds", seq_id.get());
        }
        if self.data.page_dir_count == 0 {
            return Ok(String::new());
        }
        self.with_seq_page_line(seq_id, |_, raw_desc| {
            if raw_desc.is_empty() {
                return String::new();
            }
            let needs_acc = raw_desc
                .as_bytes()
                .iter()
                .any(|&b| b == REP_ID_EXACT_SENTINEL_BYTE || b == REP_ID_STRIPPED_SENTINEL_BYTE);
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
        if self.data.page_dir_count == 0 {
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
        let mut has_tax_sentinel = false;
        let mut has_rep_sentinel = false;
        for &b in raw_desc.as_bytes() {
            if b <= TAX_N1_ORGANISM_SENTINEL_BYTE {
                if b == TAX_ORGANISM_SENTINEL_BYTE || b == TAX_N1_ORGANISM_SENTINEL_BYTE {
                    has_tax_sentinel = true;
                } else if b == REP_ID_EXACT_SENTINEL_BYTE || b == REP_ID_STRIPPED_SENTINEL_BYTE {
                    has_rep_sentinel = true;
                }
                if has_tax_sentinel && has_rep_sentinel {
                    break;
                }
            }
        }
        if !has_tax_sentinel && !has_rep_sentinel {
            return raw_desc.to_string();
        }
        let tax_id_and_org = has_tax_sentinel
            .then(|| self.seq_tax_id_and_rank(seq_id))
            .flatten()
            .and_then(|(tid, maybe_rank)| {
                let org = match maybe_rank {
                    Some(rank_idx) => self
                        .data
                        .tax_organism_names
                        .get(&self.data.raw_bytes[..], rank_idx),
                    None => self.tax_organism_name(tid),
                }?;
                (!org.is_empty()).then_some((tid, org))
            });
        expand_normalized_description(acc, raw_desc, tax_id_and_org)
    }

    #[inline]
    pub(in crate::metadata) const fn has_seq_tax_sidecar(&self) -> bool {
        self.data.seq_tax_u16_count > 0 || self.data.seq_tax_u32_count > 0
    }

    pub(in crate::metadata) fn accumulate_seq_tax_counts(
        &self,
        members: &RoaringBitmap,
        counts: &mut [u32],
        touched_ranks: &mut Vec<u32>,
    ) {
        let tax_dir_count = counts.len();
        if self.data.seq_tax_u16_count > 0 {
            let Some(slice) = self.data.raw_bytes.get(self.data.seq_tax_u16_span.clone()) else {
                return;
            };
            let max_idx = self.data.seq_tax_u16_count;
            for seq_raw in members {
                let idx = seq_raw as usize;
                if idx < max_idx {
                    let pos = idx * 2;
                    let rank = u16::from_le_bytes([slice[pos], slice[pos + 1]]);
                    if rank > 0 {
                        let rank_idx = usize::from(rank - 1);
                        if rank_idx < tax_dir_count {
                            let prev = counts[rank_idx];
                            if prev == 0 {
                                touched_ranks.push(u32::from(rank - 1));
                            }
                            counts[rank_idx] = prev.saturating_add(1);
                        }
                    }
                }
            }
        } else if self.data.seq_tax_u32_count > 0 {
            let Some(slice) = self.data.raw_bytes.get(self.data.seq_tax_u32_span.clone()) else {
                return;
            };
            let max_idx = self.data.seq_tax_u32_count;
            for seq_raw in members {
                let idx = seq_raw as usize;
                if idx < max_idx {
                    let pos = idx * 4;
                    let rank = u32::from_le_bytes([
                        slice[pos],
                        slice[pos + 1],
                        slice[pos + 2],
                        slice[pos + 3],
                    ]);
                    if rank > 0 {
                        let rank_u32 = rank - 1;
                        let rank_idx = rank_u32 as usize;
                        if rank_idx < tax_dir_count {
                            let prev = counts[rank_idx];
                            if prev == 0 {
                                touched_ranks.push(rank_u32);
                            }
                            counts[rank_idx] = prev.saturating_add(1);
                        }
                    }
                }
            }
        }
    }

    pub(in crate::metadata) fn accumulate_seq_tax_counts_parallel(
        &self,
        members: &RoaringBitmap,
        tax_dir_count: usize,
    ) -> Vec<(usize, u32)> {
        let is_u16 = self.data.seq_tax_u16_count > 0;
        let max_idx = if is_u16 {
            self.data.seq_tax_u16_count
        } else {
            self.data.seq_tax_u32_count
        };
        if max_idx == 0 || tax_dir_count == 0 {
            return Vec::new();
        }
        let span = if is_u16 {
            self.data.seq_tax_u16_span.clone()
        } else {
            self.data.seq_tax_u32_span.clone()
        };
        let Some(slice) = self.data.raw_bytes.get(span) else {
            return Vec::new();
        };

        let target_chunks = rayon::current_num_threads().clamp(4, 16);
        let blocks_per_chunk = max_idx.div_ceil(65_536).div_ceil(target_chunks).max(1);
        let chunk_len = blocks_per_chunk * 65_536;
        let num_chunks = max_idx.div_ceil(chunk_len);

        let chunk_sparse: Vec<Vec<(usize, u32)>> = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let start_idx = chunk_idx * chunk_len;
                let end_idx = (start_idx + chunk_len).min(max_idx);
                let Ok(chunk_start_seq) = u32::try_from(start_idx) else {
                    return Vec::new();
                };
                let chunk_end_seq = end_idx as u64;
                collect_sparse_tax_counts_with_tls(tax_dir_count, |counts, touched_ranks| {
                    let mut iter = members.iter();
                    if chunk_start_seq > 0 {
                        iter.advance_to(chunk_start_seq);
                    }
                    if is_u16 {
                        for seq_raw in iter {
                            if u64::from(seq_raw) >= chunk_end_seq {
                                break;
                            }
                            let pos = (seq_raw as usize) * 2;
                            let rank = u16::from_le_bytes([slice[pos], slice[pos + 1]]);
                            if rank > 0 {
                                let rank_idx = usize::from(rank - 1);
                                if rank_idx < tax_dir_count {
                                    let prev = counts[rank_idx];
                                    if prev == 0 {
                                        touched_ranks.push(u32::from(rank - 1));
                                    }
                                    counts[rank_idx] = prev.saturating_add(1);
                                }
                            }
                        }
                    } else {
                        for seq_raw in iter {
                            if u64::from(seq_raw) >= chunk_end_seq {
                                break;
                            }
                            let pos = (seq_raw as usize) * 4;
                            let rank = u32::from_le_bytes([
                                slice[pos],
                                slice[pos + 1],
                                slice[pos + 2],
                                slice[pos + 3],
                            ]);
                            if rank > 0 {
                                let rank_u32 = rank - 1;
                                let rank_idx = rank_u32 as usize;
                                if rank_idx < tax_dir_count {
                                    let prev = counts[rank_idx];
                                    if prev == 0 {
                                        touched_ranks.push(rank_u32);
                                    }
                                    counts[rank_idx] = prev.saturating_add(1);
                                }
                            }
                        }
                    }
                })
            })
            .collect();

        collect_sparse_tax_counts_with_tls(tax_dir_count, |counts, touched_ranks| {
            for pairs in &chunk_sparse {
                for &(rank_idx, cnt) in pairs {
                    if rank_idx < tax_dir_count {
                        let prev = counts[rank_idx];
                        if prev == 0
                            && let Ok(rank_u32) = u32::try_from(rank_idx)
                        {
                            touched_ranks.push(rank_u32);
                        }
                        counts[rank_idx] = prev.saturating_add(cnt);
                    }
                }
            }
        })
    }

    #[inline]
    pub(in crate::metadata) fn seq_tax_rank_idx(&self, seq_raw: u32) -> Option<usize> {
        let idx = seq_raw as usize;
        if self.data.seq_tax_u16_count == 0 {
            if idx >= self.data.seq_tax_u32_count {
                return None;
            }
            let pos = self.data.seq_tax_u32_span.start + idx * 4;
            let b = self.data.raw_bytes.get(pos..pos + 4)?;
            let rank = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let rank_idx = usize::try_from(rank.checked_sub(1)?).ok()?;
            (rank_idx < self.data.tax_dir_count).then_some(rank_idx)
        } else {
            if idx >= self.data.seq_tax_u16_count {
                return None;
            }
            let pos = self.data.seq_tax_u16_span.start + idx * 2;
            let b = self.data.raw_bytes.get(pos..pos + 2)?;
            let rank = u16::from_le_bytes([b[0], b[1]]);
            let rank_idx = usize::from(rank.checked_sub(1)?);
            (rank_idx < self.data.tax_dir_count).then_some(rank_idx)
        }
    }

    #[inline]
    fn seq_tax_id_and_rank(&self, seq_id: SeqId) -> Option<(TaxId, Option<usize>)> {
        let rank_idx = self.seq_tax_rank_idx(seq_id.get())?;
        let raw = self.tax_dir_entry(rank_idx)?.key_id;
        Some((TaxId::new(raw)?, Some(rank_idx)))
    }

    /// Returns the `TaxId` for `seq_id` in $O(1)$ time (niche-optimized 4-byte `Option<TaxId>`).
    #[inline]
    #[must_use]
    pub fn seq_tax_id(&self, seq_id: SeqId) -> Option<TaxId> {
        self.seq_tax_id_and_rank(seq_id).map(|(tid, _)| tid)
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
            .tax_organism_names
            .get(&self.data.raw_bytes[..], rank_idx)?;
        (!org.is_empty()).then_some(org)
    }

    /// Returns the canonical organism name (e.g. `"Homo sapiens"`) for `tax_id` in $O(\log N_{\text{tax}})$
    /// zero-copy time directly from Section 4's `tax_organism_names` CSR dictionary.
    #[must_use]
    pub fn tax_organism_name(&self, tax_id: TaxId) -> Option<&str> {
        if self.data.tax_organism_names.is_empty()
            || tax_id.get() >= crate::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE
        {
            return None;
        }
        let (_, rank_idx) = self.binary_search_bitmap_dir_with_rank(
            &self.data.tax_dir_span,
            self.data.tax_dir_count,
            tax_id.get(),
        )?;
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
        let Some(pvtax) = self.data.taxonomy.as_ref() else {
            anyhow::bail!(
                "Cannot evaluate clade filter {selector:?}: no companion tax.pvtax taxonomy side-table is loaded for this vault. Run `pvault ingest-taxonomy` to build data/tax.pvtax."
            );
        };
        let Some((clade_tax_id, euler, _sci_name)) = pvtax.resolve_clade(selector) else {
            return Ok(Arc::new(RoaringBitmap::new()));
        };
        let cache_key = BitmapCacheKey::for_clade(clade_tax_id);
        if let Some(cached) = self.hot_bitmaps.get(cache_key) {
            return Ok(cached);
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
                break;
            }
            if let Some(tid) = TaxId::new(entry.key_id)
                && let Some(dfs) = pvtax.dfs_rank(tid)
                && euler.contains(dfs)
            {
                matching_ranks.push(rank_idx);
                total_bitmap_bytes = total_bitmap_bytes.saturating_add(u64::from(entry.byte_len));
            }
        }

        let planar_bytes = if self.data.seq_tax_u16_count > 0 {
            (self.data.seq_tax_u16_count as u64).saturating_mul(2)
        } else if self.data.seq_tax_u32_count > 0 {
            (self.data.seq_tax_u32_count as u64).saturating_mul(4)
        } else {
            0
        };
        let use_dense_scan = matching_ranks.len() > 512
            && planar_bytes > 0
            && total_bitmap_bytes.saturating_mul(8) >= planar_bytes;
        let rank_bitset = if use_dense_scan {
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

        let bm = self.execute_clade_eval_plan(plan, &rank_bitset);
        let arc = Arc::new(bm);
        if arc.serialized_size() <= BoundedBitmapCache::MAX_CACHEABLE_CLADE_SERIALIZED_BYTES {
            self.hot_bitmaps.insert(cache_key, Arc::clone(&arc));
        }
        Ok(arc)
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
            crate::taxonomy::CladeEvalPlan::DensePlanarScan(_interval) => {
                let mut run_bm = crate::metadata::builder::MonotonicRunBitmap::new();
                if self.data.seq_tax_u16_count > 0 {
                    if let Some(slice) = self.data.raw_bytes.get(self.data.seq_tax_u16_span.clone())
                    {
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
                    }
                } else if self.data.seq_tax_u32_count > 0
                    && let Some(slice) = self.data.raw_bytes.get(self.data.seq_tax_u32_span.clone())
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
                run_bm.flush_and_as_bitmap().clone()
            }
        }
    }

    /// Aggregates sequence counts by superkingdom/domain (`Bacteria`, `Eukaryota`, `Archaea`, `Viruses`)
    /// when a companion `tax.pvtax` side-table is attached (`RM-89`).
    #[must_use]
    pub fn top_superkingdoms_for_bitmap(
        &self,
        members: &RoaringBitmap,
        limit: usize,
    ) -> Vec<(TaxId, String, u64)> {
        let Some(pvtax) = self.data.taxonomy.as_ref() else {
            return Vec::new();
        };
        let n_tax = self.tax_dir_count();
        if n_tax == 0 || members.is_empty() {
            return Vec::new();
        }
        let mut sk_counts = std::collections::HashMap::<TaxId, u64>::new();
        let is_full_vault = members.len() == u64::from(self.data.num_seqs);
        if is_full_vault {
            for rank_idx in 0..n_tax {
                let Some(entry) = self.tax_dir_entry(rank_idx) else {
                    continue;
                };
                let Some(tid) = TaxId::new(entry.key_id) else {
                    continue;
                };
                let Some(sk_id) = pvtax.superkingdom_tax_id(tid) else {
                    continue;
                };
                let cnt = self.tax_bitmap_cardinality_by_rank(rank_idx).unwrap_or(0);
                if cnt > 0 {
                    *sk_counts.entry(sk_id).or_insert(0) += cnt;
                }
            }
        } else if self.has_seq_tax_sidecar() {
            let sparse = if members.len() >= 131_072 {
                self.accumulate_seq_tax_counts_parallel(members, n_tax)
            } else {
                collect_sparse_tax_counts_with_tls(n_tax, |counts, touched| {
                    self.accumulate_seq_tax_counts(members, counts, touched);
                })
            };
            for (rank_idx, cnt) in sparse {
                if let Some(entry) = self.tax_dir_entry(rank_idx)
                    && let Some(tid) = TaxId::new(entry.key_id)
                    && let Some(sk_id) = pvtax.superkingdom_tax_id(tid)
                {
                    *sk_counts.entry(sk_id).or_insert(0) += u64::from(cnt);
                }
            }
        }
        let mut out: Vec<(TaxId, String, u64)> = sk_counts
            .into_iter()
            .map(|(sk_id, cnt)| {
                let name = pvtax
                    .scientific_name(sk_id)
                    .map_or_else(|| format!("TaxId:{}", sk_id.get()), str::to_string);
                (sk_id, name, cnt)
            })
            .collect();
        out.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.get().cmp(&b.0.get())));
        out.truncate(limit);
        out
    }

    #[inline]
    fn bitmap_slice_for_entry(&self, entry: BitmapIndexEntryV2) -> Option<&[u8]> {
        let rel_offset = usize::try_from(entry.offset).ok()?;
        let start = self.data.bitmap_arena_span.start.checked_add(rel_offset)?;
        let end = start.checked_add(entry.byte_len as usize)?;
        if end > self.data.bitmap_arena_span.end {
            return None;
        }
        self.data.raw_bytes.get(start..end)
    }

    #[inline]
    fn deserialize_entry_bitmap(&self, entry: BitmapIndexEntryV2) -> Option<RoaringBitmap> {
        RoaringBitmap::deserialize_unchecked_from(self.bitmap_slice_for_entry(entry)?).ok()
    }

    fn deserialize_dir_bitmap_arc_cached(
        &self,
        cache_key: BitmapCacheKey,
        dir_span: &Range<usize>,
        dir_count: usize,
        key: u32,
    ) -> Option<Arc<RoaringBitmap>> {
        if let Some(cached) = self.hot_bitmaps.get(cache_key) {
            return Some(cached);
        }
        let (entry, _) = self.binary_search_bitmap_dir_with_rank(dir_span, dir_count, key)?;
        let raw_slice = self.bitmap_slice_for_entry(entry)?;
        let bm = Arc::new(RoaringBitmap::deserialize_unchecked_from(raw_slice).ok()?);
        if raw_slice.len() <= BoundedBitmapCache::MAX_CACHEABLE_SERIALIZED_BYTES {
            self.hot_bitmaps.insert(cache_key, Arc::clone(&bm));
        }
        Some(bm)
    }

    fn binary_search_bitmap_dir_with_rank(
        &self,
        dir_span: &Range<usize>,
        dir_count: usize,
        key: u32,
    ) -> Option<(BitmapIndexEntryV2, usize)> {
        let (mut left, mut right) = (0usize, dir_count);
        while left < right {
            let mid = left + (right - left) / 2;
            let pos = dir_span.start + mid * 16;
            let b = self.data.raw_bytes.get(pos..pos + 16)?;
            let entry_key = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
            match entry_key.cmp(&key) {
                std::cmp::Ordering::Less => left = mid + 1,
                std::cmp::Ordering::Greater => right = mid,
                std::cmp::Ordering::Equal => {
                    return Some((
                        BitmapIndexEntryV2 {
                            offset: u64::from_le_bytes([
                                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                            ]),
                            key_id: entry_key,
                            byte_len: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
                        },
                        mid,
                    ));
                }
            }
        }
        None
    }

    /// Returns a shared `Arc<RoaringBitmap>` of `SeqId`s belonging to `tax_id` in $O(1)$ time on cache
    /// hit or $O(\log K)$ on first access, caching bitmaps `<= 256 KiB` in [`BoundedBitmapCache`].
    #[must_use]
    pub fn bitmap_for_tax_arc(&self, tax_id: TaxId) -> Option<Arc<RoaringBitmap>> {
        self.deserialize_dir_bitmap_arc_cached(
            BitmapCacheKey::for_tax(tax_id),
            &self.data.tax_dir_span,
            self.data.tax_dir_count,
            tax_id.get(),
        )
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
    #[inline]
    pub(in crate::metadata) fn tax_desc_cardinality_order(&self) -> &[(u32, u32)] {
        self.tax_desc_cardinality_order.get_or_init(|| {
            let n = self.tax_dir_count();
            let mut pairs: Vec<(u32, u32)> = (0..n)
                .filter_map(|rank_idx| {
                    let card = u32::try_from(self.tax_bitmap_cardinality_by_rank(rank_idx)?)
                        .unwrap_or(u32::MAX);
                    let rank_u32 = u32::try_from(rank_idx).ok()?;
                    (card > 0).then_some((card, rank_u32))
                })
                .collect();
            pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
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
        self.data.family_dir_count
    }

    #[inline]
    pub(in crate::metadata) fn family_dir_entry(&self, idx: usize) -> Option<BitmapIndexEntryV2> {
        if idx >= self.data.family_dir_count {
            return None;
        }
        let b = self
            .data
            .raw_bytes
            .get(self.data.family_dir_span.start + idx * 16..)?
            .get(..16)?;
        Some(BitmapIndexEntryV2 {
            offset: u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            key_id: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            byte_len: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
        })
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
            &self.data.family_dir_span,
            self.data.family_dir_count,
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
        if self.data.family_name_order_count == 0 {
            return None;
        }
        let (query_stem, raw_all) = (family_stem(name), &self.data.raw_bytes[..]);
        let (mut left, mut right) = (0usize, self.data.family_name_order_count);
        while left < right {
            let mid = left + (right - left) / 2;
            let fam_idx = self.family_order_entry(mid)? as usize;
            let cand_name = self.data.family_names.get(raw_all, fam_idx)?;
            if cmp_ascii_case_insensitive(family_stem(cand_name), query_stem).is_lt() {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        let mut first_stem_match: Option<FamilyId> = None;
        for pos in left..self.data.family_name_order_count {
            let fam_idx = self.family_order_entry(pos)?;
            let cand_name = self.data.family_names.get(raw_all, fam_idx as usize)?;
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
        if self.data.family_name_order_count == 0 {
            return out;
        }
        let (query_stem, raw_all) = (family_stem(name), &self.data.raw_bytes[..]);
        let (mut left, mut right) = (0usize, self.data.family_name_order_count);
        while left < right {
            let mid = left + (right - left) / 2;
            let Some(fam_idx) = self.family_order_entry(mid) else {
                break;
            };
            let Some(cand_name) = self.data.family_names.get(raw_all, fam_idx as usize) else {
                break;
            };
            if cmp_ascii_case_insensitive(family_stem(cand_name), query_stem).is_lt() {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        for pos in left..self.data.family_name_order_count {
            let Some(fam_idx) = self.family_order_entry(pos) else {
                break;
            };
            let Some(cand_name) = self.data.family_names.get(raw_all, fam_idx as usize) else {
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
                .get(self.data.length_bitmap_spans[idx].clone())
                .filter(|s| !s.is_empty())
                .and_then(|s| RoaringBitmap::deserialize_unchecked_from(s).ok())
                .unwrap_or_default()
        })
    }

    /// Returns the `RoaringBitmap` for a [`ProteinExistence`] level (`0..=5`, lazily deserialized on first access).
    #[inline]
    #[must_use]
    pub fn bitmap_for_pe(&self, pe: ProteinExistence) -> &RoaringBitmap {
        let idx = pe.as_usize();
        self.pe_bitmaps[idx].get_or_init(|| {
            self.data
                .raw_bytes
                .get(self.data.pe_bitmap_spans[idx].clone())
                .filter(|s| !s.is_empty())
                .and_then(|s| RoaringBitmap::deserialize_unchecked_from(s).ok())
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
                .get(self.data.reviewed_bitmap_span.clone())
                .filter(|s| !s.is_empty())
                .and_then(|s| RoaringBitmap::deserialize_unchecked_from(s).ok())
                .unwrap_or_default()
        })
    }

    /// Returns the total number of distinct indexed gene symbols in `gene_names`.
    #[inline]
    #[must_use]
    pub const fn gene_count(&self) -> usize {
        self.data.gene_names.len()
    }

    /// Returns the sorted gene symbol at `idx` in $O(1)$ zero-copy time.
    #[inline]
    #[must_use]
    pub fn gene_name_at(&self, idx: usize) -> Option<&str> {
        self.data.gene_names.get(&self.data.raw_bytes[..], idx)
    }

    #[inline]
    fn gene_bitmap_slice_at(&self, idx: usize) -> Option<&[u8]> {
        if idx + 1 >= self.data.gene_bitmap_offsets_count {
            return None;
        }
        let pos = self.data.gene_bitmap_offsets_span.start + idx * 8;
        let b = self.data.raw_bytes.get(pos..pos + 16)?;
        let start_u64 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let end_u64 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
        if end_u64 <= start_u64 {
            return None;
        }
        let base = self.data.gene_bitmap_arena_span.start;
        let start = base.checked_add(usize::try_from(start_u64).ok()?)?;
        let end = base.checked_add(usize::try_from(end_u64).ok()?)?;
        if end > self.data.gene_bitmap_arena_span.end {
            return None;
        }
        self.data.raw_bytes.get(start..end)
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
        RoaringBitmap::deserialize_unchecked_from(slice).ok()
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
        let count = self.data.gene_names.len();
        let (mut left, mut right) = (0usize, count);
        while left < right {
            let mid = left + (right - left) / 2;
            let cand = self.data.gene_names.get(raw_all, mid)?;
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
        let count = self.data.gene_names.len();
        let (mut left, mut right) = (0usize, count);
        while left < right {
            let mid = left + (right - left) / 2;
            let Some(cand) = self.data.gene_names.get(raw_all, mid) else {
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
            let Some(cand) = self.data.gene_names.get(raw_all, idx) else {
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
            _ => bitmaps.symmetric_difference(),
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
        self.data.family_names.get(&self.data.raw_bytes[..], idx)
    }

    /// Returns the total number of indexed family names in `family_names` CSR.
    #[inline]
    #[must_use]
    pub const fn family_count(&self) -> usize {
        self.data.family_names.len()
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
}
