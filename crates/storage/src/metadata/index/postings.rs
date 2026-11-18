//! Posting-List Bitmap Lookups, Family/EC/Gene Directories & Cardinality Estimators
//! (`pvault_storage::metadata::index::postings`).

use super::{
    BitmapCacheKey, BoundedBitmapCache, CardinalityEstimate, CsrBitmapArenaSpans, MetadataIndex,
    PodSectionSpan, RoaringKeyRange, estimate_roaring_cardinality_from_byte_len,
    roaring_serialized_cardinality, roaring_serialized_has_key_in_range,
};
use crate::metadata::BitmapIndexEntryV2;
use crate::metadata::csr::{cmp_ascii_case_insensitive, family_stem};
use core::ops::Range;
use pvault_core::types::{
    EcNumber, FamilyId, GeneSymbol, LengthBucket, ProteinExistence, SubcellularLocation, TaxId,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::sync::{Arc, OnceLock};

impl MetadataIndex {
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

    pub(super) fn binary_search_bitmap_dir_with_rank(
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
