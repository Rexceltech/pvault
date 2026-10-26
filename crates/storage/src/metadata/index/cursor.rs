//! Stateful Monotonic Stem-Prefix & Exact Accession Join Cursor (`pvault_storage::metadata::index::cursor`).

use super::scans::BucketStemScanState;
use super::{DecodedAccessionStemEntry, MetadataIndex};
use crate::metadata::ACC_BUCKET_SIZE;
use crate::metadata::accession::{cmp_stem_and_species_bytes, decode_raw_accession_slot};
use pvault_core::types::SeqId;
use std::num::NonZeroU32;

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
    use pvault_core::types::TaxId;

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
