//! Front-Coded Accession Bucket Binary Search, Prefix/Stem Scans & Page Visitors (`pvault_storage::metadata::index::scans`).

use super::{ColdPayloadSource, DecodedAccessionStemEntry, MetadataIndex, UniRef100PrefixPresence};
use crate::metadata::ACC_BUCKET_SIZE;
use crate::metadata::accession::{
    RawAccessionSlotRef, cmp_stem_and_species_bytes, decode_accession_entry,
    decode_raw_accession_slot,
};
use crate::metadata::page_builder::decode_page_slots_accessions;
use bytes::Bytes;
use pvault_core::types::{ByteExtent, SeqId, ShardId};
use roaring::RoaringBitmap;
use std::num::NonZeroU32;

pub(super) struct BucketStemScanState<'a> {
    pub(super) stem_buf: &'a mut Vec<u8>,
    pub(super) stem_with_species_buf: &'a mut String,
    pub(super) matched_count: usize,
    pub(super) max_matches: usize,
}

impl MetadataIndex {
    #[inline]
    pub(super) fn raw_bucket_slice(&self, bucket_idx: usize) -> Option<&[u8]> {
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
    pub(super) fn bucket_first_acc_le(&self, bucket_idx: usize, target: &str) -> bool {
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
    pub(super) fn bucket_first_stem_cmp(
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
    #[inline]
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
    #[inline]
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
    #[inline]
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
    #[inline]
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

    pub(super) fn scan_single_bucket_stem_matches<F>(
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
}
