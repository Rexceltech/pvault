//! Read-Only Section 4 `MetadataIndex` Query Engine (`pvault_storage::metadata::index`).

pub use crate::metadata::accession::{
    DecodedAccessionStemEntry, SpeciesNamespacePresence, UniRef100PrefixPresence,
    extract_uniprot_protein_stem, parse_accession_residue_span,
};
use crate::metadata::accession::{
    RawAccessionSlotRef, cmp_stem_and_species_bytes, decode_accession_entry,
    decode_raw_accession_slot,
};
pub use crate::metadata::csr::ZeroCopyStringTable;
use crate::metadata::csr::{cmp_ascii_case_insensitive, family_stem};
use crate::metadata::io::{read_pod_span, read_span, read_span_u64, read_u32};
use crate::metadata::page_builder::{
    REP_ID_EXACT_SENTINEL_BYTE, REP_ID_STRIPPED_SENTINEL_BYTE, TAX_N1_ORGANISM_SENTINEL_BYTE,
    TAX_ORGANISM_SENTINEL_BYTE, decode_page_slot_with, decode_page_slots_accessions,
    expand_normalized_description,
};
use crate::metadata::{ACC_BUCKET_SIZE, BitmapIndexEntryV2, FamilyMappingMode, HeaderPageCodec};
use bytes::Bytes;
use core::cell::RefCell;
use core::ops::Range;
use pvault_core::types::{ByteExtent, FamilyId, LengthBucket, SeqId, ShardId, TaxId};
use roaring::RoaringBitmap;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

static NEXT_METADATA_INDEX_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static TLS_DECOMPRESSED_HEADER_PAGE: RefCell<(u64, u32, Vec<u8>)> = const { RefCell::new((0, u32::MAX, Vec::new())) };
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
struct MetadataIndexData {
    instance_id: u64,
    raw_bytes: Bytes,
    num_seqs: u32,
    page_codec: HeaderPageCodec,
    family_mapping_mode: FamilyMappingMode,
    acc_bucket_offsets_span: Range<usize>,
    acc_bucket_offsets_count: usize,
    acc_bucket_arena_span: Range<usize>,
    species_dict: ZeroCopyStringTable,
    seq_tax_u16_span: Range<usize>,
    seq_tax_u16_count: usize,
    seq_tax_u32_span: Range<usize>,
    seq_tax_u32_count: usize,
    tax_dir_span: Range<usize>,
    tax_dir_count: usize,
    family_dir_span: Range<usize>,
    family_dir_count: usize,
    bitmap_arena_span: Range<usize>,
    tax_organism_names: ZeroCopyStringTable,
    length_bitmap_spans: [Range<usize>; LengthBucket::COUNT],
    family_names: ZeroCopyStringTable,
    family_name_order_span: Range<usize>,
    family_name_order_count: usize,
    page_dir_span: Range<usize>,
    page_dir_count: usize,
    page_arena_span: Range<usize>,
    cold_payload_source: ColdPayloadSource,
}

/// Zero-copy view over Section 4 (`Metadata & Bitmap Index Arena`) that opens in `< 5 µs`
/// without copying byte arenas, scanning UTF-8 strings, or allocating inverse permutation tables.
#[derive(Debug, Default)]
pub struct MetadataIndex {
    data: MetadataIndexData,
    length_bitmaps: [OnceLock<RoaringBitmap>; LengthBucket::COUNT],
}

impl Clone for MetadataIndex {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            length_bitmaps: core::array::from_fn(|i| {
                let lock = OnceLock::new();
                if let Some(bm) = self.length_bitmaps[i].get() {
                    let _ = lock.set(bm.clone());
                }
                lock
            }),
        }
    }
}

impl MetadataIndex {
    pub const SEQS_PER_HEADER_PAGE: usize = 128;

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
        let acc_bucket_arena_span = read_span_u64(bytes, &mut cursor)?;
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

        let family_names = ZeroCopyStringTable::from_v2_csr(bytes, &mut cursor)?;
        let (family_name_order_span, family_name_order_count) =
            read_pod_span::<u32>(bytes, &mut cursor)?;

        let (page_dir_span, page_dir_count) = read_pod_span::<u64>(bytes, &mut cursor)?;
        let page_arena_span = read_span_u64(bytes, &mut cursor)?;

        Ok(Self {
            data: MetadataIndexData {
                instance_id: NEXT_METADATA_INDEX_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
                raw_bytes,
                num_seqs,
                page_codec,
                family_mapping_mode,
                acc_bucket_offsets_span,
                acc_bucket_offsets_count,
                acc_bucket_arena_span,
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
                family_names,
                family_name_order_span,
                family_name_order_count,
                page_dir_span,
                page_dir_count,
                page_arena_span,
                cold_payload_source: ColdPayloadSource::None,
            },
            length_bitmaps: core::array::from_fn(|_| OnceLock::new()),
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

    /// Returns the relative byte span (`start..end`) of the compressed 128-sequence `page_arena`
    /// inside Section 4 (`MetadataArena`).
    #[inline]
    #[must_use]
    pub fn page_arena_relative_span(&self) -> Range<usize> {
        self.data.page_arena_span.clone()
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
    pub(super) fn bucket_offset(&self, idx: usize) -> Option<u64> {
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
    pub(super) const fn tax_dir_count(&self) -> usize {
        self.data.tax_dir_count
    }

    #[inline]
    pub(super) fn tax_dir_entry(&self, idx: usize) -> Option<BitmapIndexEntryV2> {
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
    fn page_offset_range(&self, idx: usize) -> Option<(u64, u64)> {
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
    fn page_external_pack_span(&self, idx: usize) -> Option<(usize, usize)> {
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
    const fn use_u24_seq_id(&self) -> bool {
        self.data.num_seqs <= 0x00FF_FFFF
    }

    #[inline]
    fn raw_bucket_slice(&self, bucket_idx: usize) -> Option<&[u8]> {
        let (s_u64, e_u64) = (
            self.bucket_offset(bucket_idx)?,
            self.bucket_offset(bucket_idx + 1)?,
        );
        let (start_rel, end_rel) = (usize::try_from(s_u64).ok()?, usize::try_from(e_u64).ok()?);
        self.data.raw_bytes[self.data.acc_bucket_arena_span.clone()]
            .get(start_rel..end_rel)
            .filter(|b| !b.is_empty())
    }

    #[inline]
    fn bucket_first_acc_le(&self, bucket_idx: usize, target: &str) -> bool {
        let Some(raw_bucket) = self.raw_bucket_slice(bucket_idx) else {
            return false;
        };
        let Some(slot0) = RawAccessionSlotRef::decode_slot0(raw_bucket, self.use_u24_seq_id())
        else {
            return false;
        };
        let raw_all = &self.data.raw_bytes[..];
        slot0
            .cmp_full_accession(|idx| self.data.species_dict.get(raw_all, idx), target)
            .is_le()
    }

    #[inline]
    fn bucket_first_stem_cmp(
        &self,
        bucket_idx: usize,
        target_stem: &str,
    ) -> Option<(std::cmp::Ordering, bool)> {
        let raw_bucket = self.raw_bucket_slice(bucket_idx)?;
        let slot0 = RawAccessionSlotRef::decode_slot0(raw_bucket, self.use_u24_seq_id())?;
        let raw_all = &self.data.raw_bytes[..];
        Some(
            slot0
                .cmp_stem_with_species(|idx| self.data.species_dict.get(raw_all, idx), target_stem),
        )
    }

    /// Visits up to `max_entries` inside `bucket_idx`, calling `visitor(slot_idx, full_accession_str, seq_id_raw)`.
    pub(crate) fn scan_bucket<F>(&self, bucket_idx: usize, max_entries: usize, mut visitor: F)
    where
        F: FnMut(usize, &str, u32) -> bool,
    {
        let Some(raw_bucket) = self
            .raw_bucket_slice(bucket_idx)
            .filter(|_| max_entries > 0)
        else {
            return;
        };
        let use_u24 = self.use_u24_seq_id();
        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |idx: usize| self.data.species_dict.get(raw_all, idx);
        let (mut stem_buf, mut full_str, mut cur0) =
            (Vec::with_capacity(64), String::with_capacity(64), 0usize);
        let Some(seq0) = decode_accession_entry(
            raw_bucket,
            &mut cur0,
            sp_lookup,
            use_u24,
            &mut stem_buf,
            &mut full_str,
        ) else {
            return;
        };
        if !visitor(0, &full_str, seq0) || max_entries == 1 || cur0 >= raw_bucket.len() {
            return;
        }
        let Ok(tail_cow) = self
            .data
            .page_codec
            .decompress(&raw_bucket[cur0..], 16 * 1024)
        else {
            return;
        };
        let (mut cur_tail, mut slot) = (0usize, 1usize);
        while cur_tail < tail_cow.len() && slot < max_entries {
            let Some(seq_id_raw) = decode_accession_entry(
                &tail_cow,
                &mut cur_tail,
                sp_lookup,
                use_u24,
                &mut stem_buf,
                &mut full_str,
            ) else {
                break;
            };
            if !visitor(slot, &full_str, seq_id_raw) {
                break;
            }
            slot += 1;
        }
    }

    /// Decompresses front-coded accession bucket `bucket_idx` once and invokes `visitor(SeqId, full_accession)`
    /// for every entry in sorted lexicographical order.
    pub fn for_each_accession_in_bucket<F>(&self, bucket_idx: usize, mut visitor: F)
    where
        F: FnMut(SeqId, &str),
    {
        self.scan_bucket(bucket_idx, ACC_BUCKET_SIZE, |_, acc_str, seq_id_raw| {
            if let Some(seq_id) = SeqId::new(seq_id_raw) {
                visitor(seq_id, acc_str);
            }
            true
        });
    }

    /// Zero-allocation $O(\log B)$ binary search locating the candidate bucket for `target`.
    pub(crate) fn find_candidate_bucket(&self, target: &str) -> usize {
        let (mut left, mut right) = (0usize, self.bucket_count());
        while left < right {
            let mid = left + (right - left) / 2;
            if self.bucket_first_acc_le(mid, target) {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        left.saturating_sub(1)
    }

    /// Zero-allocation $O(\log B)$ strict lower-bound search locating the last bucket where
    /// `first_stem(b) < target_stem`.
    pub(crate) fn find_candidate_bucket_by_stem(&self, target_stem: &str) -> usize {
        let (mut left, mut right) = (0usize, self.bucket_count());
        while left < right {
            let mid = left + (right - left) / 2;
            let first_lt = self
                .bucket_first_stem_cmp(mid, target_stem)
                .is_some_and(|(ord, _)| ord.is_lt());
            if first_lt {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        left.saturating_sub(1)
    }

    /// Exact accession lookup in $O(\log(N/128))$ time via zero-heap-allocation front-coded bucket search.
    #[must_use]
    pub fn lookup_accession(&self, accession: &str) -> Option<SeqId> {
        if self.bucket_count() == 0 {
            return None;
        }
        let b_idx = self.find_candidate_bucket(accession);
        let mut found = None;
        self.scan_bucket(
            b_idx,
            ACC_BUCKET_SIZE,
            |_, acc_str, seq_id_raw| match acc_str.cmp(accession) {
                std::cmp::Ordering::Less => true,
                std::cmp::Ordering::Equal => {
                    found = SeqId::new(seq_id_raw);
                    false
                }
                std::cmp::Ordering::Greater => false,
            },
        );
        found
    }

    /// Prefix scan over sorted accessions returning a `RoaringBitmap` of matching `SeqId`s.
    #[must_use]
    pub fn lookup_accession_prefix(&self, prefix: &str) -> RoaringBitmap {
        let (mut bm, n_buckets) = (RoaringBitmap::new(), self.bucket_count());
        if n_buckets == 0 {
            return bm;
        }
        for b_idx in self.find_candidate_bucket(prefix)..n_buckets {
            let mut keep_going = true;
            self.scan_bucket(b_idx, ACC_BUCKET_SIZE, |_, acc_str, seq_id_raw| {
                if acc_str < prefix {
                    true
                } else if acc_str.starts_with(prefix) {
                    bm.insert(seq_id_raw);
                    true
                } else {
                    keep_going = false;
                    false
                }
            });
            if !keep_going {
                break;
            }
        }
        bm
    }

    /// Bounded prefix scan over sorted front-coded accession buckets.
    #[must_use]
    pub fn scan_accession_prefix(&self, prefix: &str, limit: NonZeroU32) -> Vec<(SeqId, String)> {
        let n_buckets = self.bucket_count();
        if n_buckets == 0 {
            return Vec::new();
        }
        let max_matches = limit.get() as usize;
        let mut matches = Vec::with_capacity(max_matches.min(4096));
        for b_idx in self.find_candidate_bucket(prefix)..n_buckets {
            let mut keep_going = true;
            self.scan_bucket(b_idx, ACC_BUCKET_SIZE, |_, acc_str, seq_id_raw| {
                if acc_str < prefix {
                    true
                } else if acc_str.starts_with(prefix) {
                    if let Some(seq_id) = SeqId::new(seq_id_raw) {
                        matches.push((seq_id, acc_str.to_string()));
                    }
                    keep_going = matches.len() < max_matches;
                    keep_going
                } else {
                    keep_going = false;
                    false
                }
            });
            if !keep_going {
                break;
            }
        }
        matches
    }

    /// Probes in $O(\log B)$ time whether any accession in this index begins with `"UniRef100_"`.
    #[must_use]
    pub fn uniref100_prefix_presence(&self) -> UniRef100PrefixPresence {
        if self
            .scan_accession_prefix("UniRef100_", NonZeroU32::MIN)
            .is_empty()
        {
            UniRef100PrefixPresence::Absent
        } else {
            UniRef100PrefixPresence::Present
        }
    }

    /// Probes in $O(1)$ time whether **every** accession in this sorted index begins with `"UniRef100_"`.
    ///
    /// By lexicographical monotonicity of `acc_bucket_arena` (`s_0 <= s_i <= s_{n-1}`), if the
    /// very first entry of bucket `0` and the very last entry of bucket `n_buckets - 1` both
    /// start with `"UniRef100_"`, then 100% of accessions in the vault carry the `"UniRef100_"`
    /// prefix and no non-`UniRef100_` bare stem or secondary entry name can match.
    #[must_use]
    pub fn is_exclusively_uniref100(&self) -> bool {
        let n = self.bucket_count();
        if n == 0 {
            return false;
        }
        if !self
            .bucket_first_stem_cmp(0, "UniRef100_")
            .is_some_and(|(_, starts)| starts)
        {
            return false;
        }
        let mut last_starts = false;
        self.scan_bucket(n - 1, ACC_BUCKET_SIZE, |_, acc_str, _| {
            last_starts = acc_str.starts_with("UniRef100_");
            true
        });
        last_starts
    }

    fn scan_single_bucket_stem_matches<F>(
        &self,
        b_idx: usize,
        stem: &str,
        state: &mut BucketStemScanState<'_>,
        visitor: &mut F,
    ) -> bool
    where
        F: FnMut(DecodedAccessionStemEntry<'_>),
    {
        if state.matched_count >= state.max_matches {
            return false;
        }
        let Some(raw_bucket) = self.raw_bucket_slice(b_idx) else {
            return false;
        };
        let use_u24 = self.use_u24_seq_id();
        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |idx: usize| self.data.species_dict.get(raw_all, idx);
        let stem_bytes = stem.as_bytes();

        let mut evaluate_raw_slot = |slot: crate::metadata::accession::RawDecodedSlot,
                                     stem_b: &[u8],
                                     sws_buf: &mut String,
                                     matched: &mut usize,
                                     max_m: usize|
         -> bool {
            let (ord, starts, sp_opt) =
                cmp_stem_and_species_bytes(stem_b, slot.sp_id, sp_lookup, stem_bytes);
            if ord.is_gt() && !starts {
                return false;
            }
            if starts && let Some(seq_id) = SeqId::new(slot.seq_id_raw) {
                sws_buf.clear();
                sws_buf.push_str(std::str::from_utf8(stem_b).unwrap_or(""));
                if let Some(sp) = sp_opt {
                    sws_buf.push('_');
                    sws_buf.push_str(sp);
                }
                visitor(DecodedAccessionStemEntry {
                    seq_id,
                    stem_with_species: sws_buf,
                    domain_range: slot.range,
                });
                *matched += 1;
                if *matched >= max_m {
                    return false;
                }
            }
            true
        };

        state.stem_buf.clear();
        let mut cur0 = 0usize;
        let Some(slot0) = decode_raw_accession_slot(raw_bucket, &mut cur0, use_u24, state.stem_buf)
        else {
            return false;
        };
        if !evaluate_raw_slot(
            slot0,
            state.stem_buf,
            state.stem_with_species_buf,
            &mut state.matched_count,
            state.max_matches,
        ) {
            return false;
        }
        if cur0 >= raw_bucket.len() {
            return true;
        }
        let Ok(tail_cow) = self
            .data
            .page_codec
            .decompress(&raw_bucket[cur0..], 16 * 1024)
        else {
            return true;
        };
        let (mut cur_tail, mut slot_idx) = (0usize, 1usize);
        while cur_tail < tail_cow.len() && slot_idx < ACC_BUCKET_SIZE {
            let Some(slot) =
                decode_raw_accession_slot(&tail_cow, &mut cur_tail, use_u24, state.stem_buf)
            else {
                break;
            };
            if !evaluate_raw_slot(
                slot,
                state.stem_buf,
                state.stem_with_species_buf,
                &mut state.matched_count,
                state.max_matches,
            ) {
                return false;
            }
            slot_idx += 1;
        }
        true
    }

    /// Bounded stem-prefix visitor over sorted front-coded accession buckets.
    ///
    /// - Reuses a single `stem_buf` and `stem_with_species_buf` across all buckets.
    /// - Lazily evaluates `species_dict` and UTF-8 string construction only when `stem_buf` matches
    ///   the prefix of `stem`.
    /// - Halts bucket scanning and skips LZ4 tail decompression on any bucket $b \ge 0$ as soon as
    ///   `stem_with_species > stem && !stem_with_species.starts_with(stem)`.
    pub fn scan_accession_stem_matches<F>(&self, stem: &str, limit: NonZeroU32, mut visitor: F)
    where
        F: FnMut(DecodedAccessionStemEntry<'_>),
    {
        let n_buckets = self.bucket_count();
        if n_buckets == 0 || stem.is_empty() {
            return;
        }
        let mut stem_buf = Vec::with_capacity(64);
        let mut stem_with_species_buf = String::with_capacity(64);
        let mut state = BucketStemScanState {
            stem_buf: &mut stem_buf,
            stem_with_species_buf: &mut stem_with_species_buf,
            matched_count: 0,
            max_matches: limit.get() as usize,
        };

        for b_idx in self.find_candidate_bucket_by_stem(stem)..n_buckets {
            if !self.scan_single_bucket_stem_matches(b_idx, stem, &mut state, &mut visitor) {
                break;
            }
        }
    }

    /// Decompresses the 128-sequence binary-encoded header page `page_idx` once and invokes
    /// `visitor(SeqId, accession)` for every valid sequence in that page.
    pub fn for_each_accession_in_header_page<F>(&self, page_idx: usize, mut visitor: F)
    where
        F: FnMut(SeqId, &str),
    {
        let start_seq = page_idx.saturating_mul(Self::SEQS_PER_HEADER_PAGE);
        let total_seqs = self.data.num_seqs as usize;
        if start_seq >= total_seqs {
            return;
        }
        let end_seq = (start_seq + Self::SEQS_PER_HEADER_PAGE).min(total_seqs);
        let slot_count = end_seq - start_seq;

        let fetched_remote: Bytes;
        let page: &[u8] = if self.data.page_arena_span.is_empty() {
            let Some((pack_off, comp_len)) = self.page_external_pack_span(page_idx) else {
                return;
            };
            if comp_len == 0 {
                return;
            }
            match &self.data.cold_payload_source {
                ColdPayloadSource::MappedPvpack(pack) => {
                    let Some(end) = pack_off.checked_add(comp_len) else {
                        return;
                    };
                    let Some(slice) = pack.get(pack_off..end) else {
                        return;
                    };
                    slice
                }
                ColdPayloadSource::RemoteExtentFetcher(fetcher) => {
                    let Ok(len_u32) = u32::try_from(comp_len) else {
                        return;
                    };
                    let extent = ByteExtent::new(ShardId::MONOLITHIC, pack_off as u64, len_u32);
                    let Ok(bytes) = fetcher(extent) else {
                        return;
                    };
                    fetched_remote = bytes;
                    &fetched_remote[..]
                }
                ColdPayloadSource::None => return,
            }
        } else {
            let Some((start_u64, end_u64)) = self.page_offset_range(page_idx) else {
                return;
            };
            if end_u64 <= start_u64 {
                return;
            }
            let base = self.data.page_arena_span.start;
            let (Ok(start_rel), Ok(end_rel)) =
                (usize::try_from(start_u64), usize::try_from(end_u64))
            else {
                return;
            };
            let (Some(start), Some(end)) = (base.checked_add(start_rel), base.checked_add(end_rel))
            else {
                return;
            };
            if end > self.data.page_arena_span.end {
                return;
            }
            let Some(slice) = self.data.raw_bytes.get(start..end) else {
                return;
            };
            slice
        };

        let Ok(raw_cow) = self.data.page_codec.decompress(page, 64 * 1024) else {
            return;
        };
        let raw_all = &self.data.raw_bytes[..];
        let _ = decode_page_slots_accessions(
            &raw_cow,
            slot_count,
            |i| self.data.species_dict.get(raw_all, i),
            |slot, acc_str| {
                if let Ok(seq_raw) = u32::try_from(start_seq + slot)
                    && let Some(seq_id) = SeqId::new(seq_raw)
                {
                    visitor(seq_id, acc_str);
                }
            },
        );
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
            let raw_cow = self.data.page_codec.decompress(page, 64 * 1024)?;
            guard.0 = inst_id;
            guard.1 = page_idx_u32;
            guard.2.clear();
            guard.2.extend_from_slice(&raw_cow);
            decode_page_slot_with(
                &guard.2,
                line_idx,
                |i| self.data.species_dict.get(raw_all, i),
                f,
            )
        })
    }

    /// Reconstructs the exact accession string for `seq_id` in $O(1)$ time directly from its
    /// co-located 128-sequence header page without any inverse permutation table.
    pub fn get_accession(&self, seq_id: SeqId) -> anyhow::Result<String> {
        self.with_seq_page_line(seq_id, |acc, _| acc.to_string())
    }

    /// Decompresses the 128-sequence header page for `seq_id` and returns its description string
    /// (expanding normalized `Tax=<Organism> TaxID=<id>` and `RepID=` sentinels when present).
    pub fn get_description(&self, seq_id: SeqId) -> anyhow::Result<String> {
        self.with_seq_page_line(seq_id, |acc, raw_desc| {
            self.expand_seq_description(seq_id, acc, raw_desc)
        })
    }

    /// Returns `(accession, description)` for `seq_id` with a single 128-sequence page decompression.
    pub fn get_header(&self, seq_id: SeqId) -> anyhow::Result<(String, String)> {
        self.with_seq_page_line(seq_id, |acc, raw_desc| {
            (
                acc.to_string(),
                self.expand_seq_description(seq_id, acc, raw_desc),
            )
        })
    }

    #[inline]
    fn expand_seq_description(&self, seq_id: SeqId, acc: &str, raw_desc: &str) -> String {
        let bytes = raw_desc.as_bytes();
        let has_tax_sentinel = bytes
            .iter()
            .any(|&b| b == TAX_ORGANISM_SENTINEL_BYTE || b == TAX_N1_ORGANISM_SENTINEL_BYTE);
        let has_rep_sentinel = bytes
            .iter()
            .any(|&b| b == REP_ID_EXACT_SENTINEL_BYTE || b == REP_ID_STRIPPED_SENTINEL_BYTE);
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
    pub(super) const fn has_seq_tax_sidecar(&self) -> bool {
        self.data.seq_tax_u16_count > 0 || self.data.seq_tax_u32_count > 0
    }

    pub(super) fn accumulate_seq_tax_counts(&self, members: &RoaringBitmap, counts: &mut [u32]) {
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
                            counts[rank_idx] = counts[rank_idx].saturating_add(1);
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
                        let rank_idx = (rank - 1) as usize;
                        if rank_idx < tax_dir_count {
                            counts[rank_idx] = counts[rank_idx].saturating_add(1);
                        }
                    }
                }
            }
        }
    }

    #[inline]
    pub(super) fn seq_tax_rank_idx(&self, seq_raw: u32) -> Option<usize> {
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

    #[inline]
    pub(super) fn tax_organism_name_by_rank(&self, rank_idx: usize) -> Option<&str> {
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
            .or_else(|| crate::metadata::canonical_organism_name_for_tax_id(tax_id))
        {
            return format!("{org_name} ({raw})");
        }
        if let Some(mnemonic) = crate::metadata::decode_synthetic_mnemonic_tax_id(tax_id) {
            return format!("UniProt:{mnemonic} ({raw})");
        }
        format!("TaxId:{raw}")
    }

    fn deserialize_dir_bitmap(
        &self,
        dir_span: &Range<usize>,
        dir_count: usize,
        key: u32,
    ) -> Option<RoaringBitmap> {
        let (entry, _) = self.binary_search_bitmap_dir_with_rank(dir_span, dir_count, key)?;
        let rel_offset = usize::try_from(entry.offset).ok()?;
        let start = self.data.bitmap_arena_span.start.checked_add(rel_offset)?;
        let end = start.checked_add(entry.byte_len as usize)?;
        if end > self.data.bitmap_arena_span.end {
            return None;
        }
        RoaringBitmap::deserialize_from(self.data.raw_bytes.get(start..end)?).ok()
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

    /// Decodes the `RoaringBitmap` of `SeqId`s belonging to `tax_id` on demand in $O(\log K)$ time.
    #[must_use]
    pub fn bitmap_for_tax(&self, tax_id: TaxId) -> Option<RoaringBitmap> {
        self.deserialize_dir_bitmap(
            &self.data.tax_dir_span,
            self.data.tax_dir_count,
            tax_id.get(),
        )
    }

    /// Decodes the `RoaringBitmap` of `SeqId`s belonging to `family_id` on demand in $O(\log F)$ time
    /// when `family_dir` is present (`GeneralDisjointBitmaps` mode).
    #[must_use]
    pub fn bitmap_for_family(&self, family_id: FamilyId) -> Option<RoaringBitmap> {
        self.deserialize_dir_bitmap(
            &self.data.family_dir_span,
            self.data.family_dir_count,
            family_id.get(),
        )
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
                .and_then(|s| RoaringBitmap::deserialize_from(s).ok())
                .unwrap_or_default()
        })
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

struct BucketStemScanState<'a> {
    stem_buf: &'a mut Vec<u8>,
    stem_with_species_buf: &'a mut String,
    matched_count: usize,
    max_matches: usize,
}

#[derive(Copy, Clone, Debug)]
struct CachedBucketSlot {
    seq_id: SeqId,
    stem_start: u16,
    stem_end: u16,
    sp_id: u16,
    domain_range: Option<crate::metadata::accession::AccessionRange>,
}

/// Stateful monotonic cursor over [`MetadataIndex`] for sorted cross-vault stem-prefix joins.
///
/// Exploits sorted probe order (`stem_0 <= stem_1 <= ...`) to:
/// - Cache the currently decoded `.pvault` bucket (`<= 128` entries) so consecutive probes landing in
///   the same bucket perform zero redundant LZ4 decompressions.
/// - Reject probes falling in the alphabetical gap `(cached_bucket.last_stem(), next_bucket.first_stem())`
///   in $O(1)$ using zero-allocation slot-0 inspection without decompressing `next_bucket`.
/// - Advance across buckets via exponential (galloping) search over uncompressed slot-0 headers (`first_stem < stem`).
/// - Park `slot_cursor` at the intra-bucket lower bound (`slot_stem >= stem`) so duplicate or
///   prefix-extending probes (`"P04637"` followed by `"P04637"` or `"P046370"`) remain 100% complete.
pub struct SortedStemJoinCursor<'a> {
    meta: &'a MetadataIndex,
    n_buckets: usize,
    cached_bucket_idx: Option<usize>,
    slot_cursor: usize,
    bucket_stem_arena: Vec<u8>,
    bucket_slots: Vec<CachedBucketSlot>,
    decode_stem_buf: Vec<u8>,
    tail_decompress_buf: Vec<u8>,
    match_sws_buf: String,
    prev_probe: String,
    exact_bucket_idx: Option<usize>,
    exact_tail_decompressed: bool,
    exact_raw_tail_offset: usize,
    exact_tail_cur: usize,
    exact_slot_idx: usize,
    exact_stem_buf: Vec<u8>,
    exact_tail_bytes: Vec<u8>,
    exact_prev_probe: String,
    exact_parked_slot: Option<crate::metadata::accession::RawDecodedSlot>,
}

impl<'a> SortedStemJoinCursor<'a> {
    /// Creates a new [`SortedStemJoinCursor`] bound to `meta` with pre-sized reusable scratch buffers.
    #[must_use]
    pub fn new(meta: &'a MetadataIndex) -> Self {
        Self {
            meta,
            n_buckets: meta.bucket_count(),
            cached_bucket_idx: None,
            slot_cursor: 0,
            bucket_stem_arena: Vec::with_capacity(ACC_BUCKET_SIZE * 16),
            bucket_slots: Vec::with_capacity(ACC_BUCKET_SIZE),
            decode_stem_buf: Vec::with_capacity(64),
            tail_decompress_buf: Vec::with_capacity(4096),
            match_sws_buf: String::with_capacity(64),
            prev_probe: String::with_capacity(64),
            exact_bucket_idx: None,
            exact_tail_decompressed: false,
            exact_raw_tail_offset: 0,
            exact_tail_cur: 0,
            exact_slot_idx: 0,
            exact_stem_buf: Vec::with_capacity(64),
            exact_tail_bytes: Vec::with_capacity(4096),
            exact_prev_probe: String::with_capacity(64),
            exact_parked_slot: None,
        }
    }

    #[inline]
    fn cmp_cached_slot(&self, slot_idx: usize, target_bytes: &[u8]) -> (std::cmp::Ordering, bool) {
        let slot = self.bucket_slots[slot_idx];
        let stem_b = &self.bucket_stem_arena[slot.stem_start as usize..slot.stem_end as usize];
        let raw_all = &self.meta.data.raw_bytes[..];
        let (ord, starts, _) = cmp_stem_and_species_bytes(
            stem_b,
            slot.sp_id,
            |i| self.meta.data.species_dict.get(raw_all, i),
            target_bytes,
        );
        (ord, starts)
    }

    #[inline]
    fn cmp_raw_slot_against_bare_target(
        &self,
        stem_bytes: &[u8],
        slot: crate::metadata::accession::RawDecodedSlot,
        target_bytes: &[u8],
    ) -> std::cmp::Ordering {
        let raw_all = &self.meta.data.raw_bytes[..];
        let (ord, _, _) = cmp_stem_and_species_bytes(
            stem_bytes,
            slot.sp_id,
            |i| self.meta.data.species_dict.get(raw_all, i),
            target_bytes,
        );
        match ord {
            std::cmp::Ordering::Equal if slot.range.is_some() => std::cmp::Ordering::Greater,
            other => other,
        }
    }

    fn load_bucket(&mut self, b_idx: usize) {
        self.bucket_stem_arena.clear();
        self.bucket_slots.clear();
        self.cached_bucket_idx = Some(b_idx);
        self.slot_cursor = 0;

        let Some(raw_bucket) = self.meta.raw_bucket_slice(b_idx) else {
            return;
        };
        let use_u24 = self.meta.use_u24_seq_id();
        self.decode_stem_buf.clear();
        let mut cur0 = 0usize;
        let Some(slot0) =
            decode_raw_accession_slot(raw_bucket, &mut cur0, use_u24, &mut self.decode_stem_buf)
        else {
            return;
        };
        Self::push_decoded_slot(
            &mut self.bucket_stem_arena,
            &mut self.bucket_slots,
            slot0,
            &self.decode_stem_buf,
        );
        if cur0 >= raw_bucket.len() {
            return;
        }
        if self
            .meta
            .data
            .page_codec
            .decompress_into(
                &raw_bucket[cur0..],
                16 * 1024,
                &mut self.tail_decompress_buf,
            )
            .is_err()
        {
            return;
        }
        let (mut cur_tail, mut slot_idx) = (0usize, 1usize);
        while cur_tail < self.tail_decompress_buf.len() && slot_idx < ACC_BUCKET_SIZE {
            let Some(slot) = decode_raw_accession_slot(
                &self.tail_decompress_buf,
                &mut cur_tail,
                use_u24,
                &mut self.decode_stem_buf,
            ) else {
                break;
            };
            Self::push_decoded_slot(
                &mut self.bucket_stem_arena,
                &mut self.bucket_slots,
                slot,
                &self.decode_stem_buf,
            );
            slot_idx += 1;
        }
    }

    #[inline]
    fn push_decoded_slot(
        arena: &mut Vec<u8>,
        slots: &mut Vec<CachedBucketSlot>,
        slot: crate::metadata::accession::RawDecodedSlot,
        stem_bytes: &[u8],
    ) {
        let Some(seq_id) = SeqId::new(slot.seq_id_raw) else {
            return;
        };
        let Ok(stem_start) = u16::try_from(arena.len()) else {
            return;
        };
        arena.extend_from_slice(stem_bytes);
        let Ok(stem_end) = u16::try_from(arena.len()) else {
            arena.truncate(stem_start as usize);
            return;
        };
        slots.push(CachedBucketSlot {
            seq_id,
            stem_start,
            stem_end,
            sp_id: slot.sp_id,
            domain_range: slot.range,
        });
    }

    #[inline]
    fn gallop_first_stem_lt(&self, start_b: usize, target_stem: &str) -> usize {
        let mut lo = start_b;
        let mut step = 1usize;
        while lo + step < self.n_buckets {
            let idx = lo + step;
            let is_lt = self
                .meta
                .bucket_first_stem_cmp(idx, target_stem)
                .is_some_and(|(ord, _)| ord.is_lt());
            if is_lt {
                lo = idx;
                step <<= 1;
            } else {
                break;
            }
        }
        let mut left = lo;
        let mut right = (lo + step).min(self.n_buckets);
        while left < right {
            let mid = left + (right - left) / 2;
            let first_lt = self
                .meta
                .bucket_first_stem_cmp(mid, target_stem)
                .is_some_and(|(ord, _)| ord.is_lt());
            if first_lt {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        left
    }

    #[inline]
    fn gallop_first_acc_le(&self, start_b: usize, target: &str) -> usize {
        let mut lo = start_b;
        let mut step = 1usize;
        while lo + step < self.n_buckets {
            let idx = lo + step;
            if self.meta.bucket_first_acc_le(idx, target) {
                lo = idx;
                step <<= 1;
            } else {
                break;
            }
        }
        let mut left = lo + 1;
        let mut right = (lo + step).min(self.n_buckets);
        while left < right {
            let mid = left + (right - left) / 2;
            if self.meta.bucket_first_acc_le(mid, target) {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        left.saturating_sub(1).max(start_b)
    }

    fn advance_to_candidate_bucket(&mut self, stem: &str, is_monotonic: bool) -> Option<usize> {
        let stem_bytes = stem.as_bytes();
        if is_monotonic && let Some(cur_b) = self.cached_bucket_idx {
            let stay_in_cur = !self.bucket_slots.is_empty()
                && self
                    .cmp_cached_slot(self.bucket_slots.len() - 1, stem_bytes)
                    .0
                    .is_ge();
            if !stay_in_cur {
                if cur_b + 1 >= self.n_buckets {
                    return None;
                }
                let (ord_next, starts_next) = self.meta.bucket_first_stem_cmp(cur_b + 1, stem)?;
                if ord_next.is_gt() && !starts_next {
                    // Inter-bucket gap miss: `last_stem(cur_b) < stem < first_stem(cur_b + 1)`
                    return None;
                }
                let pos = self.gallop_first_stem_lt(cur_b + 1, stem);
                let target_b = pos.saturating_sub(1).max(cur_b + 1);
                self.load_bucket(target_b);
            }
        } else {
            let (ord_first, starts_first) = self.meta.bucket_first_stem_cmp(0, stem)?;
            if ord_first.is_gt() && !starts_first {
                return None;
            }
            let cand_b = self.meta.find_candidate_bucket_by_stem(stem);
            let (ord0, starts0) = self.meta.bucket_first_stem_cmp(cand_b, stem)?;
            if ord0.is_gt() && !starts0 {
                return None;
            }
            if self.cached_bucket_idx == Some(cand_b) {
                self.slot_cursor = 0;
            } else {
                self.load_bucket(cand_b);
            }
        }

        let mut active_b = self.cached_bucket_idx?;
        let all_lt = self.bucket_slots.is_empty()
            || self
                .cmp_cached_slot(self.bucket_slots.len() - 1, stem_bytes)
                .0
                .is_lt();
        if all_lt {
            if active_b + 1 < self.n_buckets
                && self
                    .meta
                    .bucket_first_stem_cmp(active_b + 1, stem)
                    .is_some_and(|(ord, st)| ord.is_le() || st)
            {
                active_b += 1;
                self.load_bucket(active_b);
            } else {
                return None;
            }
        }
        Some(active_b)
    }

    /// Scans all entries matching `stem` (up to `limit`), reusing the cached `.pvault` bucket
    /// and advancing monotonically when `stem >= prev_probe`.
    pub fn scan_stem_matches<F>(&mut self, stem: &str, limit: NonZeroU32, mut visitor: F)
    where
        F: FnMut(DecodedAccessionStemEntry<'_>),
    {
        if self.n_buckets == 0 || stem.is_empty() {
            return;
        }
        let stem_bytes = stem.as_bytes();
        let is_monotonic = stem_bytes >= self.prev_probe.as_bytes();
        self.prev_probe.clear();
        self.prev_probe.push_str(stem);

        let Some(active_b) = self.advance_to_candidate_bucket(stem, is_monotonic) else {
            return;
        };

        while self.slot_cursor < self.bucket_slots.len()
            && self.cmp_cached_slot(self.slot_cursor, stem_bytes).0.is_lt()
        {
            self.slot_cursor += 1;
        }

        let max_matches = limit.get() as usize;
        let mut matched_count = 0usize;
        let raw_all = &self.meta.data.raw_bytes[..];

        for idx in self.slot_cursor..self.bucket_slots.len() {
            let slot = self.bucket_slots[idx];
            let stem_b = &self.bucket_stem_arena[slot.stem_start as usize..slot.stem_end as usize];
            let (ord, starts, sp_opt) = cmp_stem_and_species_bytes(
                stem_b,
                slot.sp_id,
                |i| self.meta.data.species_dict.get(raw_all, i),
                stem_bytes,
            );
            if ord.is_gt() && !starts {
                return;
            }
            if starts {
                self.match_sws_buf.clear();
                self.match_sws_buf
                    .push_str(std::str::from_utf8(stem_b).unwrap_or(""));
                if let Some(sp) = sp_opt {
                    self.match_sws_buf.push('_');
                    self.match_sws_buf.push_str(sp);
                }
                visitor(DecodedAccessionStemEntry {
                    seq_id: slot.seq_id,
                    stem_with_species: &self.match_sws_buf,
                    domain_range: slot.domain_range,
                });
                matched_count += 1;
                if matched_count >= max_matches {
                    return;
                }
            }
        }

        let mut scan_state = BucketStemScanState {
            stem_buf: &mut self.decode_stem_buf,
            stem_with_species_buf: &mut self.match_sws_buf,
            matched_count,
            max_matches,
        };
        for over_b in (active_b + 1)..self.n_buckets {
            let Some((ord0, starts0)) = self.meta.bucket_first_stem_cmp(over_b, stem) else {
                break;
            };
            if ord0.is_gt() && !starts0 {
                break;
            }
            if !self.meta.scan_single_bucket_stem_matches(
                over_b,
                stem,
                &mut scan_state,
                &mut visitor,
            ) {
                break;
            }
        }
    }

    /// Resolves an exact bare accession `target` (without `/start-end` domain range suffix) in
    /// amortized $O(1)$ / $O(\log(\Delta b))$ time when probes are supplied in ascending ASCII order.
    ///
    /// Guarantees bit-for-bit identical `Option<SeqId>` results to [`MetadataIndex::lookup_accession`]
    /// for bare accessions (including both species-interned `UniRef100_<ACC>` slots where `sp_id != 0`
    /// and overflow slots where `sp_id == 0`), while galloping across bucket headers from the
    /// previous bucket position and lazily decoding bucket slots only up to the target position
    /// with zero heap allocations.
    #[must_use]
    pub fn lookup_exact_monotonic(&mut self, target: &str) -> Option<SeqId> {
        if self.n_buckets == 0 || target.is_empty() {
            return None;
        }
        let target_bytes = target.as_bytes();
        let is_monotonic = target_bytes >= self.exact_prev_probe.as_bytes();
        self.exact_prev_probe.clear();
        self.exact_prev_probe.push_str(target);

        let b_idx = if is_monotonic && let Some(cur_b) = self.exact_bucket_idx {
            if cur_b + 1 >= self.n_buckets || !self.meta.bucket_first_acc_le(cur_b + 1, target) {
                cur_b
            } else {
                self.gallop_first_acc_le(cur_b + 1, target)
            }
        } else {
            if !self.meta.bucket_first_acc_le(0, target) {
                if !is_monotonic {
                    self.exact_bucket_idx = None;
                }
                return None;
            }
            self.meta.find_candidate_bucket(target)
        };

        let use_u24 = self.meta.use_u24_seq_id();
        if !is_monotonic || self.exact_bucket_idx != Some(b_idx) {
            let raw_bucket = self.meta.raw_bucket_slice(b_idx)?;
            self.exact_stem_buf.clear();
            let mut cur0 = 0usize;
            let slot0 = decode_raw_accession_slot(
                raw_bucket,
                &mut cur0,
                use_u24,
                &mut self.exact_stem_buf,
            )?;
            self.exact_bucket_idx = Some(b_idx);
            self.exact_tail_decompressed = false;
            self.exact_raw_tail_offset = cur0;
            self.exact_tail_cur = 0;
            self.exact_slot_idx = 1;
            self.exact_parked_slot = Some(slot0);
        }

        let parked = self.exact_parked_slot?;
        match self.cmp_raw_slot_against_bare_target(&self.exact_stem_buf, parked, target_bytes) {
            std::cmp::Ordering::Equal => return SeqId::new(parked.seq_id_raw),
            std::cmp::Ordering::Greater => return None,
            std::cmp::Ordering::Less => {}
        }

        if !self.exact_tail_decompressed {
            let raw_bucket = self.meta.raw_bucket_slice(b_idx)?;
            if self.exact_raw_tail_offset >= raw_bucket.len() {
                self.exact_parked_slot = None;
                return None;
            }
            if self
                .meta
                .data
                .page_codec
                .decompress_into(
                    &raw_bucket[self.exact_raw_tail_offset..],
                    16 * 1024,
                    &mut self.exact_tail_bytes,
                )
                .is_err()
            {
                self.exact_parked_slot = None;
                return None;
            }
            self.exact_tail_decompressed = true;
            self.exact_tail_cur = 0;
            self.exact_slot_idx = 1;
        }

        while self.exact_tail_cur < self.exact_tail_bytes.len()
            && self.exact_slot_idx < ACC_BUCKET_SIZE
        {
            let Some(slot) = decode_raw_accession_slot(
                &self.exact_tail_bytes,
                &mut self.exact_tail_cur,
                use_u24,
                &mut self.exact_stem_buf,
            ) else {
                self.exact_parked_slot = None;
                return None;
            };
            self.exact_slot_idx += 1;
            self.exact_parked_slot = Some(slot);
            match self.cmp_raw_slot_against_bare_target(&self.exact_stem_buf, slot, target_bytes) {
                std::cmp::Ordering::Less => {}
                std::cmp::Ordering::Equal => return SeqId::new(slot.seq_id_raw),
                std::cmp::Ordering::Greater => return None,
            }
        }

        self.exact_parked_slot = None;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::{CsrStringSpool, HeaderPageCodec, StreamingMetadataBuilder};

    #[test]
    fn test_lookup_exact_monotonic_equivalence_with_lookup_accession() -> anyhow::Result<()> {
        let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);

        // Build >3 buckets (>384 sequences) mixing UniRef100_* (interned sp_id != 0 and longer non-interned sp_id == 0),
        // bare accessions, and domain-range accessions (/1-50).
        let mut expected_queries = Vec::new();
        for i in 0..420u32 {
            let acc = match i % 5 {
                0 => format!("UniRef100_P{i:05}"),
                1 => format!("UniRef100_A0A{i:07}"), // >8 char suffix -> sp_id == 0 overflow path
                2 => format!("UniRef100_Q{i:05}/10-90"), // domain range only (should not match bare exact lookup)
                3 => {
                    // Both bare and domain-range entries share the same stem+species
                    format!("UniRef100_R{:05}", i / 2)
                }
                _ => format!("UniRef100_R{:05}/1-40", i / 2),
            };
            builder.push_sequence(
                &acc,
                "Rep",
                TaxId::new(9606),
                None,
                u16::try_from(40 + (i % 100)).unwrap(),
            )?;
            expected_queries.push(format!("UniRef100_P{i:05}"));
            expected_queries.push(format!("UniRef100_A0A{i:07}"));
            expected_queries.push(format!("UniRef100_Q{i:05}"));
            expected_queries.push(format!("UniRef100_R{:05}", i / 2));
            expected_queries.push(format!("UniRef100_GAP{i:05}"));
        }
        expected_queries.push("AAA_BEFORE_FIRST".to_owned());
        expected_queries.push("ZZZ_AFTER_LAST".to_owned());
        expected_queries.sort();
        expected_queries.dedup();

        let bytes = builder.finish(CsrStringSpool::new())?;
        let index = MetadataIndex::from_bytes(&bytes)?;
        assert!(index.bucket_count() >= 3);

        // 1. Monotonic ascending pass
        let mut cursor = SortedStemJoinCursor::new(&index);
        for q in &expected_queries {
            assert_eq!(
                cursor.lookup_exact_monotonic(q),
                index.lookup_accession(q),
                "Mismatch on monotonic probe {q}"
            );
        }

        // 2. Non-monotonic (reverse order) fallback safety
        for q in expected_queries.iter().rev() {
            assert_eq!(
                cursor.lookup_exact_monotonic(q),
                index.lookup_accession(q),
                "Mismatch on non-monotonic fallback probe {q}"
            );
        }

        Ok(())
    }
}
