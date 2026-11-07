//! Front-Coded Accession Bucket Binary Search, Prefix/Stem Scans & Page Visitors (`pvault_storage::metadata::index::scans`).

use super::{
    DecodedAccessionStemEntry, MetadataIndex, UniProtPipePrefixPresence, UniRef100PrefixPresence,
};
use crate::metadata::accession::{
    RawAccessionSlotRef, RawDecodedSlot, accession_stem_with_species_bytes, cmp_short_ascii_slices,
    cmp_stem_and_species_bytes, decode_raw_accession_slot, format_decoded_accession_slot,
};
use crate::metadata::page_slot_codec::{REP_ID_EXACT_SENTINEL_BYTE, REP_ID_STRIPPED_SENTINEL_BYTE};
use crate::metadata::{
    ACC_BUCKET_SIZE, HeaderPageTrigramBloom256, SuperblockIdx, SuperblockProbeOutcome,
    ascii_upper_trigram_mask_64, ascii_upper_trigram_mask_256, insert_range_non_run,
};
use pvault_core::types::SeqId;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::num::NonZeroU32;

#[inline]
fn contains_ascii_case_insensitive_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

#[inline]
fn starts_with_ascii_case_insensitive_bytes(haystack: &[u8], prefix: &[u8]) -> bool {
    haystack
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

#[inline]
fn ends_with_ascii_case_insensitive_bytes(haystack: &[u8], suffix: &[u8]) -> bool {
    haystack
        .len()
        .checked_sub(suffix.len())
        .and_then(|start| haystack.get(start..))
        .is_some_and(|tail| tail.eq_ignore_ascii_case(suffix))
}

#[inline]
fn contains_with_underscore_at(haystack: &[u8], needle: &[u8], underscore_pos: usize) -> bool {
    let Some(max_start) = haystack.len().checked_sub(needle.len()) else {
        return false;
    };
    let mut start = 0usize;
    while start <= max_start {
        if haystack[start + underscore_pos] == b'_'
            && haystack[start..start + needle.len()].eq_ignore_ascii_case(needle)
        {
            return true;
        }
        start += 1;
    }
    false
}

#[inline]
fn contains_ascii_case_insensitive(haystack: &str, needle: &str) -> bool {
    contains_ascii_case_insensitive_bytes(haystack.as_bytes(), needle.as_bytes())
}

enum AccessionContainsMatcher<'a> {
    NoUnderscore {
        needle_bytes: &'a [u8],
        sp_contains_needle: Vec<bool>,
    },
    SingleUnderscoreSplit {
        needle_bytes: &'a [u8],
        needle_stem_suffix: &'a [u8],
        underscore_pos: usize,
        sp_matches_rhs: Vec<bool>,
        sp_contains_needle: Vec<bool>,
    },
    FullFormatted {
        needle_bytes: &'a [u8],
        skip_range: bool,
    },
}

impl AccessionContainsMatcher<'_> {
    #[inline]
    fn matches_slot<'s>(
        &self,
        stem_bytes: &[u8],
        mut raw_slot: RawDecodedSlot,
        sp_lookup: impl Fn(usize) -> Option<&'s str>,
        full_str: &mut String,
    ) -> bool {
        match self {
            Self::NoUnderscore {
                needle_bytes,
                sp_contains_needle,
            } => {
                sp_contains_needle
                    .get(raw_slot.sp_id as usize)
                    .copied()
                    .unwrap_or(false)
                    || contains_ascii_case_insensitive_bytes(stem_bytes, needle_bytes)
            }
            Self::SingleUnderscoreSplit {
                needle_bytes,
                needle_stem_suffix,
                underscore_pos,
                sp_matches_rhs,
                sp_contains_needle,
            } => {
                let sp_idx = raw_slot.sp_id as usize;
                (sp_matches_rhs.get(sp_idx).copied().unwrap_or(false)
                    && ends_with_ascii_case_insensitive_bytes(stem_bytes, needle_stem_suffix))
                    || sp_contains_needle.get(sp_idx).copied().unwrap_or(false)
                    || contains_with_underscore_at(stem_bytes, needle_bytes, *underscore_pos)
            }
            Self::FullFormatted {
                needle_bytes,
                skip_range,
            } => {
                if *skip_range {
                    raw_slot.range = None;
                }
                if raw_slot.sp_id == 0 && raw_slot.range.is_none() {
                    contains_ascii_case_insensitive_bytes(stem_bytes, needle_bytes)
                } else {
                    format_decoded_accession_slot(stem_bytes, raw_slot, sp_lookup, full_str);
                    contains_ascii_case_insensitive_bytes(full_str.as_bytes(), needle_bytes)
                }
            }
        }
    }
}

struct TlsAccBucketScratch {
    inst_id: u64,
    bucket_idx: usize,
    decompressed: Vec<u8>,
    stem_buf: Vec<u8>,
}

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
    pub(super) fn bucket_first_acc_cmp(
        &self,
        bucket_idx: usize,
        target: &str,
    ) -> Option<std::cmp::Ordering> {
        let raw_bucket = self.raw_bucket_slice(bucket_idx)?;
        let slot0 = RawAccessionSlotRef::decode_slot0(raw_bucket, self.use_u24_seq_id())?;
        let raw_all = &self.data.raw_bytes[..];
        Some(slot0.cmp_full_accession(|idx| self.data.species_dict.get(raw_all, idx), target))
    }

    #[inline]
    pub(super) fn bucket_first_acc_le(&self, bucket_idx: usize, target: &str) -> bool {
        if bucket_idx >= self.bucket_count() {
            return false;
        }
        let target_bytes = target.as_bytes();
        let sb = SuperblockIdx::from_bucket_idx(bucket_idx);
        let Some(sb_acc) = self.superblock_first_acc_bytes(sb) else {
            return false;
        };
        if bucket_idx == sb.first_bucket_idx() {
            return cmp_short_ascii_slices(sb_acc, target_bytes).is_le();
        }
        let lcp_len = self.superblock_lcp_len(sb);
        let sb_stem = accession_stem_with_species_bytes(sb_acc);
        let sb_prefix = &sb_stem[..lcp_len.as_usize().min(sb_stem.len())];
        match SuperblockProbeOutcome::evaluate(sb_prefix, target_bytes, lcp_len) {
            SuperblockProbeOutcome::DivergedBeforeLcp { ordering, .. } => ordering.is_lt(),
            SuperblockProbeOutcome::Matched { target_fence, .. } => {
                let fence = self.bucket_fence(bucket_idx);
                if let Some((_, lhs_byte)) = fence.first_diff_byte_and_lhs(target_fence)
                    && lhs_byte != 0
                {
                    return fence < target_fence;
                }
                self.bucket_first_acc_cmp(bucket_idx, target)
                    .is_some_and(std::cmp::Ordering::is_le)
            }
        }
    }

    #[inline]
    pub(super) fn bucket_first_acc_lt(&self, bucket_idx: usize, target: &str) -> bool {
        if bucket_idx >= self.bucket_count() {
            return false;
        }
        let target_bytes = target.as_bytes();
        let sb = SuperblockIdx::from_bucket_idx(bucket_idx);
        let Some(sb_acc) = self.superblock_first_acc_bytes(sb) else {
            return false;
        };
        if bucket_idx == sb.first_bucket_idx() {
            return cmp_short_ascii_slices(sb_acc, target_bytes).is_lt();
        }
        let lcp_len = self.superblock_lcp_len(sb);
        let sb_stem = accession_stem_with_species_bytes(sb_acc);
        let sb_prefix = &sb_stem[..lcp_len.as_usize().min(sb_stem.len())];
        match SuperblockProbeOutcome::evaluate(sb_prefix, target_bytes, lcp_len) {
            SuperblockProbeOutcome::DivergedBeforeLcp { ordering, .. } => ordering.is_lt(),
            SuperblockProbeOutcome::Matched { target_fence, .. } => {
                let fence = self.bucket_fence(bucket_idx);
                if let Some((_, lhs_byte)) = fence.first_diff_byte_and_lhs(target_fence)
                    && lhs_byte != 0
                {
                    return fence < target_fence;
                }
                self.bucket_first_acc_cmp(bucket_idx, target)
                    .is_some_and(std::cmp::Ordering::is_lt)
            }
        }
    }

    /// Returns `true` iff `slot0_stem(bucket_idx) > target_stem && !slot0_stem(bucket_idx).starts_with(target_stem)`,
    /// evaluated in $O(1)$ via the Section 4 Superblock-LCP Fence Directory (`RM-65` Part 1).
    #[inline]
    pub(super) fn bucket_first_stem_gt_non_prefix(
        &self,
        bucket_idx: usize,
        target_stem: &str,
    ) -> bool {
        if bucket_idx >= self.bucket_count() {
            return true;
        }
        let target_bytes = target_stem.as_bytes();
        let sb = SuperblockIdx::from_bucket_idx(bucket_idx);
        let Some(sb_acc) = self.superblock_first_acc_bytes(sb) else {
            return true;
        };
        let sb_stem = accession_stem_with_species_bytes(sb_acc);
        if bucket_idx == sb.first_bucket_idx() {
            return cmp_short_ascii_slices(sb_stem, target_bytes).is_gt()
                && !sb_stem.starts_with(target_bytes);
        }
        let lcp_len = self.superblock_lcp_len(sb);
        let sb_prefix = &sb_stem[..lcp_len.as_usize().min(sb_stem.len())];
        match SuperblockProbeOutcome::evaluate(sb_prefix, target_bytes, lcp_len) {
            SuperblockProbeOutcome::DivergedBeforeLcp {
                ordering,
                sb_starts_with_target,
            } => ordering.is_gt() && !sb_starts_with_target,
            SuperblockProbeOutcome::Matched {
                target_fence,
                target_suffix_len,
                ..
            } => {
                let fence = self.bucket_fence(bucket_idx);
                if let Some((diff_idx, _)) = fence.first_diff_byte_and_lhs(target_fence) {
                    if diff_idx < target_suffix_len {
                        fence > target_fence
                    } else {
                        false
                    }
                } else if target_suffix_len <= 8 {
                    false
                } else {
                    self.bucket_first_stem_cmp(bucket_idx, target_stem)
                        .is_some_and(|(ord, st)| ord.is_gt() && !st)
                }
            }
        }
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

    /// Visits up to `max_entries` inside `bucket_idx`, calling `visitor(slot_idx, stem_bytes, raw_slot)`
    /// without formatting strings or looking up `species_dict` on skipped slots.
    #[inline]
    pub(crate) fn scan_bucket_raw<F>(&self, bucket_idx: usize, max_entries: usize, mut visitor: F)
    where
        F: FnMut(usize, &[u8], RawDecodedSlot) -> bool,
    {
        thread_local! {
            static TLS_DECOMPRESSED_ACC_BUCKET: std::cell::Cell<Option<TlsAccBucketScratch>> =
                const { std::cell::Cell::new(None) };
        }

        let Some(raw_bucket) = self
            .raw_bucket_slice(bucket_idx)
            .filter(|_| max_entries > 0)
        else {
            return;
        };
        let use_u24 = self.use_u24_seq_id();
        let mut scratch = TLS_DECOMPRESSED_ACC_BUCKET
            .with(std::cell::Cell::take)
            .unwrap_or_else(|| TlsAccBucketScratch {
                inst_id: 0,
                bucket_idx: usize::MAX,
                decompressed: Vec::with_capacity(4096),
                stem_buf: Vec::with_capacity(64),
            });
        let mut cur0 = 0usize;
        if let Some(slot0) =
            decode_raw_accession_slot(raw_bucket, &mut cur0, use_u24, &mut scratch.stem_buf)
            && visitor(0, &scratch.stem_buf, slot0)
            && max_entries > 1
            && cur0 < raw_bucket.len()
        {
            let inst_id = self.data.instance_id;
            let cache_ok =
                if inst_id == 0 || scratch.inst_id != inst_id || scratch.bucket_idx != bucket_idx {
                    scratch.inst_id = 0;
                    if self
                        .data
                        .page_codec
                        .decompress_into(&raw_bucket[cur0..], 16 * 1024, &mut scratch.decompressed)
                        .is_ok()
                    {
                        scratch.inst_id = inst_id;
                        scratch.bucket_idx = bucket_idx;
                        true
                    } else {
                        false
                    }
                } else {
                    true
                };
            if cache_ok {
                let (mut cur_tail, mut slot_idx) = (0usize, 1usize);
                while cur_tail < scratch.decompressed.len() && slot_idx < max_entries {
                    let Some(raw_slot) = decode_raw_accession_slot(
                        &scratch.decompressed,
                        &mut cur_tail,
                        use_u24,
                        &mut scratch.stem_buf,
                    ) else {
                        break;
                    };
                    if !visitor(slot_idx, &scratch.stem_buf, raw_slot) {
                        break;
                    }
                    slot_idx += 1;
                }
            }
        }
        TLS_DECOMPRESSED_ACC_BUCKET.with(|c| c.set(Some(scratch)));
    }

    /// Visits up to `max_entries` inside `bucket_idx`, calling `visitor(slot_idx, full_accession_str, seq_id_raw)`.
    #[inline]
    pub(crate) fn scan_bucket<F>(&self, bucket_idx: usize, max_entries: usize, mut visitor: F)
    where
        F: FnMut(usize, &str, u32) -> bool,
    {
        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |idx: usize| self.data.species_dict.get(raw_all, idx);
        let mut full_str = String::with_capacity(64);
        self.scan_bucket_raw(bucket_idx, max_entries, |slot_idx, stem_bytes, raw_slot| {
            format_decoded_accession_slot(stem_bytes, raw_slot, sp_lookup, &mut full_str);
            visitor(slot_idx, &full_str, raw_slot.seq_id_raw)
        });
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

    /// Zero-allocation 2-level Superblock-LCP Fence Directory search locating the candidate bucket
    /// for `target` in $O(\log S + \log 64)$ time inside L3 cache (`RM-65` Part 1).
    #[inline]
    #[must_use]
    pub fn find_candidate_bucket(&self, target: &str) -> usize {
        let total_buckets = self.bucket_count();
        let sb_count = self.superblock_count();
        if total_buckets == 0 || sb_count == 0 {
            return 0;
        }
        let target_bytes = target.as_bytes();
        let (mut sb_left, mut sb_right) = (0usize, sb_count);
        while sb_left < sb_right {
            let mid = sb_left + (sb_right - sb_left) / 2;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "mid < sb_count <= u32::MAX"
            )]
            let sb_acc = self
                .superblock_first_acc_bytes(SuperblockIdx(mid as u32))
                .unwrap_or(&[]);
            if cmp_short_ascii_slices(sb_acc, target_bytes).is_le() {
                sb_left = mid + 1;
            } else {
                sb_right = mid;
            }
        }
        if sb_left == 0 {
            return 0;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "sb_left - 1 < sb_count <= u32::MAX"
        )]
        let sb = SuperblockIdx((sb_left - 1) as u32);
        let range = sb.bucket_range(total_buckets);
        if range.len() <= 1 {
            return range.start;
        }
        let Some(sb_acc) = self.superblock_first_acc_bytes(sb) else {
            return range.start;
        };
        let lcp_len = self.superblock_lcp_len(sb);
        let sb_stem = accession_stem_with_species_bytes(sb_acc);
        let sb_prefix = &sb_stem[..lcp_len.as_usize().min(sb_stem.len())];
        match SuperblockProbeOutcome::evaluate(sb_prefix, target_bytes, lcp_len) {
            SuperblockProbeOutcome::DivergedBeforeLcp { ordering, .. } => {
                if ordering.is_lt() {
                    range.end - 1
                } else {
                    range.start
                }
            }
            SuperblockProbeOutcome::Matched { target_fence, .. } => {
                let (mut left, mut right) = (range.start + 1, range.end);
                while left < right {
                    let mid = left + (right - left) / 2;
                    let fence = self.bucket_fence(mid);
                    let is_le = if let Some((_, lhs_byte)) =
                        fence.first_diff_byte_and_lhs(target_fence)
                        && lhs_byte != 0
                    {
                        fence < target_fence
                    } else {
                        self.bucket_first_acc_cmp(mid, target)
                            .is_some_and(std::cmp::Ordering::is_le)
                    };
                    if is_le {
                        left = mid + 1;
                    } else {
                        right = mid;
                    }
                }
                left - 1
            }
        }
    }

    /// Zero-allocation 2-level Superblock-LCP Fence Directory strict lower-bound search locating
    /// the last bucket where `first_stem(b) < target_stem` (`RM-65` Part 1).
    #[inline]
    #[must_use]
    pub fn find_candidate_bucket_by_stem(&self, target_stem: &str) -> usize {
        let total_buckets = self.bucket_count();
        let sb_count = self.superblock_count();
        if total_buckets == 0 || sb_count == 0 {
            return 0;
        }
        let target_bytes = target_stem.as_bytes();
        let (mut sb_left, mut sb_right) = (0usize, sb_count);
        while sb_left < sb_right {
            let mid = sb_left + (sb_right - sb_left) / 2;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "mid < sb_count <= u32::MAX"
            )]
            let sb_acc = self
                .superblock_first_acc_bytes(SuperblockIdx(mid as u32))
                .unwrap_or(&[]);
            let sb_stem = accession_stem_with_species_bytes(sb_acc);
            if cmp_short_ascii_slices(sb_stem, target_bytes).is_lt() {
                sb_left = mid + 1;
            } else {
                sb_right = mid;
            }
        }
        if sb_left == 0 {
            return 0;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "sb_left - 1 < sb_count <= u32::MAX"
        )]
        let sb = SuperblockIdx((sb_left - 1) as u32);
        let range = sb.bucket_range(total_buckets);
        if range.len() <= 1 {
            return range.start;
        }
        let Some(sb_acc) = self.superblock_first_acc_bytes(sb) else {
            return range.start;
        };
        let lcp_len = self.superblock_lcp_len(sb);
        let sb_stem = accession_stem_with_species_bytes(sb_acc);
        let sb_prefix = &sb_stem[..lcp_len.as_usize().min(sb_stem.len())];
        match SuperblockProbeOutcome::evaluate(sb_prefix, target_bytes, lcp_len) {
            SuperblockProbeOutcome::DivergedBeforeLcp { ordering, .. } => {
                if ordering.is_lt() {
                    range.end - 1
                } else {
                    range.start
                }
            }
            SuperblockProbeOutcome::Matched {
                target_fence,
                target_suffix_len,
                ..
            } => {
                let (mut left, mut right) = (range.start + 1, range.end);
                while left < right {
                    let mid = left + (right - left) / 2;
                    let fence = self.bucket_fence(mid);
                    let is_lt = match fence.cmp(&target_fence) {
                        std::cmp::Ordering::Less => true,
                        std::cmp::Ordering::Greater => false,
                        std::cmp::Ordering::Equal => {
                            if target_suffix_len < 8 {
                                false
                            } else {
                                self.bucket_first_stem_cmp(mid, target_stem)
                                    .is_some_and(|(ord, _)| ord.is_lt())
                            }
                        }
                    };
                    if is_lt {
                        left = mid + 1;
                    } else {
                        right = mid;
                    }
                }
                left - 1
            }
        }
    }

    /// Exact accession lookup in $O(\log(N/128))$ time via zero-heap-allocation front-coded bucket search.
    #[inline]
    #[must_use]
    pub fn lookup_accession(&self, accession: &str) -> Option<SeqId> {
        if self.bucket_count() == 0 {
            return None;
        }
        let b_idx = self.find_candidate_bucket(accession);
        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |idx: usize| self.data.species_dict.get(raw_all, idx);
        let mut found = None;
        self.scan_bucket_raw(b_idx, ACC_BUCKET_SIZE, |_, stem_bytes, raw_slot| {
            let slot_ref = RawAccessionSlotRef {
                stem_bytes,
                sp_id: raw_slot.sp_id,
                range: raw_slot.range,
                seq_id_raw: raw_slot.seq_id_raw,
                next_cursor: 0,
            };
            match slot_ref.cmp_full_accession(sp_lookup, accession) {
                std::cmp::Ordering::Less => true,
                std::cmp::Ordering::Equal => {
                    found = SeqId::new(raw_slot.seq_id_raw);
                    false
                }
                std::cmp::Ordering::Greater => false,
            }
        });
        found
    }

    /// Zero-allocation $O(\log B)$ binary search locating the earliest bucket that can contain
    /// `target` even when duplicate accessions straddle 128-entry bucket boundaries.
    #[inline]
    pub(crate) fn find_first_candidate_bucket(&self, target: &str) -> usize {
        let mut b_idx = self.find_candidate_bucket(target);
        while b_idx > 0 && !self.bucket_first_acc_lt(b_idx, target) {
            b_idx -= 1;
        }
        b_idx
    }

    /// Multi-match exact accession lookup returning all `SeqId`s with exact `accession`
    /// across front-coded buckets (used by unified `.p3d` vaults where multiple datasets
    /// share the same primary accession).
    #[must_use]
    pub fn lookup_all_accessions(&self, accession: &str) -> Vec<SeqId> {
        let n_buckets = self.bucket_count();
        if n_buckets == 0 || accession.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for b_idx in self.find_first_candidate_bucket(accession)..n_buckets {
            let mut keep_going = true;
            self.scan_bucket(
                b_idx,
                ACC_BUCKET_SIZE,
                |_, acc_str, seq_id_raw| match acc_str.cmp(accession) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Equal => {
                        if let Some(sid) = SeqId::new(seq_id_raw)
                            && !out.contains(&sid)
                        {
                            out.push(sid);
                        }
                        true
                    }
                    std::cmp::Ordering::Greater => {
                        keep_going = false;
                        false
                    }
                },
            );
            if !keep_going {
                break;
            }
        }
        out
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
        for b_idx in self.find_first_candidate_bucket(prefix)..n_buckets {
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

    /// Unbounded prefix scan (`accession ^= prefix`) over sorted front-coded accession buckets,
    /// returning a `RoaringBitmap` of all matching `SeqId`s without row-count truncation.
    #[must_use]
    pub fn bitmap_for_accession_prefix(
        &self,
        prefix: &str,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        if candidates.is_some_and(RoaringBitmap::is_empty) {
            return RoaringBitmap::new();
        }
        let num_seqs = self.num_seqs();
        if num_seqs == 0 {
            return RoaringBitmap::new();
        }
        let trimmed = prefix.trim();
        if trimmed.is_empty() {
            if let Some(c) = candidates {
                return c.clone();
            }
            let mut all = RoaringBitmap::new();
            insert_range_non_run(&mut all, 0, num_seqs);
            return all;
        }
        let mut ids = Vec::new();
        let upper = trimmed.to_ascii_uppercase();
        if let Some(rest) = upper.strip_prefix("UNIREF100_") {
            self.collect_exact_accession_prefix_ids(
                &format!("UniRef100_{rest}"),
                candidates,
                &mut ids,
            );
        } else if let Some(rest) = upper.strip_prefix("UNIREF90_") {
            self.collect_exact_accession_prefix_ids(
                &format!("UniRef90_{rest}"),
                candidates,
                &mut ids,
            );
        } else if let Some(rest) = upper.strip_prefix("UNIREF50_") {
            self.collect_exact_accession_prefix_ids(
                &format!("UniRef50_{rest}"),
                candidates,
                &mut ids,
            );
        } else if let Some(rest) = upper.strip_prefix("SP|") {
            self.collect_exact_accession_prefix_ids(&format!("sp|{rest}"), candidates, &mut ids);
        } else if let Some(rest) = upper.strip_prefix("TR|") {
            self.collect_exact_accession_prefix_ids(&format!("tr|{rest}"), candidates, &mut ids);
        } else {
            self.collect_exact_accession_prefix_ids(&upper, candidates, &mut ids);
            if matches!(
                self.uniref100_prefix_presence(),
                UniRef100PrefixPresence::Present
            ) {
                self.collect_exact_accession_prefix_ids(
                    &format!("UniRef100_{upper}"),
                    candidates,
                    &mut ids,
                );
            }
            let pipe = self.uniprot_pipe_prefix_presence();
            if pipe.has_sp_pipe {
                self.collect_exact_accession_prefix_ids(
                    &format!("sp|{upper}"),
                    candidates,
                    &mut ids,
                );
            }
            if pipe.has_tr_pipe {
                self.collect_exact_accession_prefix_ids(
                    &format!("tr|{upper}"),
                    candidates,
                    &mut ids,
                );
            }
            if (pipe.has_sp_pipe || pipe.has_tr_pipe) && upper.len() >= 2 {
                let needle = format!("|{upper}");
                for raw_id in self.scan_accession_contains_with_candidates(&needle, candidates) {
                    ids.push(raw_id);
                }
            }
        }
        ids.sort_unstable();
        ids.dedup();
        RoaringBitmap::from_sorted_iter(ids).unwrap_or_default()
    }

    fn collect_exact_accession_prefix_ids(
        &self,
        exact_prefix: &str,
        candidates: Option<&RoaringBitmap>,
        out: &mut Vec<u32>,
    ) {
        let n_buckets = self.bucket_count();
        let num_seqs = self.num_seqs();
        if n_buckets == 0 || exact_prefix.is_empty() {
            return;
        }
        let prefix_bytes = exact_prefix.as_bytes();
        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |idx: usize| self.data.species_dict.get(raw_all, idx);
        let mut full_str = String::with_capacity(64);
        for b_idx in self.find_first_candidate_bucket(exact_prefix)..n_buckets {
            let mut keep_going = true;
            self.scan_bucket_raw(b_idx, ACC_BUCKET_SIZE, |_, stem_bytes, raw_slot| {
                if raw_slot.sp_id == 0 && raw_slot.range.is_none() {
                    if stem_bytes < prefix_bytes {
                        true
                    } else if stem_bytes.starts_with(prefix_bytes) {
                        if raw_slot.seq_id_raw < num_seqs
                            && candidates.is_none_or(|c| c.contains(raw_slot.seq_id_raw))
                        {
                            out.push(raw_slot.seq_id_raw);
                        }
                        true
                    } else {
                        keep_going = false;
                        false
                    }
                } else {
                    format_decoded_accession_slot(stem_bytes, raw_slot, sp_lookup, &mut full_str);
                    let acc_bytes = full_str.as_bytes();
                    if acc_bytes < prefix_bytes {
                        true
                    } else if acc_bytes.starts_with(prefix_bytes) {
                        if raw_slot.seq_id_raw < num_seqs
                            && candidates.is_none_or(|c| c.contains(raw_slot.seq_id_raw))
                        {
                            out.push(raw_slot.seq_id_raw);
                        }
                        true
                    } else {
                        keep_going = false;
                        false
                    }
                }
            });
            if !keep_going {
                break;
            }
        }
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

    /// Probes in $O(\log B)$ time whether any accession in this index begins with `"sp|"` or `"tr|"`.
    #[must_use]
    pub fn uniprot_pipe_prefix_presence(&self) -> UniProtPipePrefixPresence {
        let has_sp_pipe = !self
            .scan_accession_prefix("sp|", NonZeroU32::MIN)
            .is_empty();
        let has_tr_pipe = !self
            .scan_accession_prefix("tr|", NonZeroU32::MIN)
            .is_empty();
        UniProtPipePrefixPresence {
            has_sp_pipe,
            has_tr_pipe,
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

    /// Case-insensitive substring scan (`accession ~= needle`) over front-coded accession buckets,
    /// pruned by the per-bucket 64-bit ASCII trigram Bloom filter (`RM-99`, `INV-ACC-TRIGRAM-BLOOM`).
    #[must_use]
    pub fn scan_accession_contains(&self, needle: &str) -> RoaringBitmap {
        self.scan_accession_contains_with_candidates(needle, None)
    }

    /// Candidate-restricted case-insensitive substring scan (`accession ~= needle`) over front-coded
    /// accession buckets, pruned by the per-bucket 64-bit ASCII trigram Bloom filter (`RM-99`).
    #[must_use]
    pub fn scan_accession_contains_with_candidates(
        &self,
        needle: &str,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        if candidates.is_some_and(RoaringBitmap::is_empty) {
            return RoaringBitmap::new();
        }
        let num_seqs = self.num_seqs();
        if num_seqs == 0 {
            return RoaringBitmap::new();
        }
        if needle.is_empty() {
            if let Some(c) = candidates {
                return c.clone();
            }
            let mut all = RoaringBitmap::new();
            insert_range_non_run(&mut all, 0, num_seqs);
            return all;
        }
        let needle_bytes = needle.as_bytes();
        let needle_mask = ascii_upper_trigram_mask_64(needle_bytes);
        let skip_range = !needle_bytes.contains(&b'/')
            && needle_bytes
                .iter()
                .any(|&b| !b.is_ascii_digit() && b != b'-');
        let surviving_buckets: Vec<usize> = (0..self.bucket_count())
            .filter(|&b| (self.bucket_trigram_bloom(b) & needle_mask) == needle_mask)
            .collect();
        if surviving_buckets.is_empty() {
            return RoaringBitmap::new();
        }
        let matcher = self.build_accession_contains_matcher(needle_bytes, skip_range);
        if surviving_buckets.len() < 64 {
            return RoaringBitmap::from_iter(self.scan_accession_bucket_slice_contains(
                &surviving_buckets,
                &matcher,
                candidates,
            ));
        }
        let mut all_ids: Vec<u32> = surviving_buckets
            .par_chunks(128)
            .flat_map_iter(|chunk| {
                self.scan_accession_bucket_slice_contains(chunk, &matcher, candidates)
            })
            .collect();
        all_ids.sort_unstable();
        all_ids.dedup();
        RoaringBitmap::from_sorted_iter(all_ids).unwrap_or_default()
    }

    fn build_accession_contains_matcher<'a>(
        &self,
        needle_bytes: &'a [u8],
        skip_range: bool,
    ) -> AccessionContainsMatcher<'a> {
        if !skip_range {
            return AccessionContainsMatcher::FullFormatted {
                needle_bytes,
                skip_range: false,
            };
        }
        let sp_len = self.data.species_dict.len();
        let raw_all = &self.data.raw_bytes[..];
        if let Some(underscore_pos) = needle_bytes.iter().position(|&b| b == b'_') {
            let needle_stem_suffix = &needle_bytes[..underscore_pos];
            let needle_sp_part = &needle_bytes[underscore_pos + 1..];
            if needle_sp_part.contains(&b'_') {
                return AccessionContainsMatcher::FullFormatted {
                    needle_bytes,
                    skip_range: true,
                };
            }
            let mut sp_matches_rhs = Vec::with_capacity(sp_len + 1);
            let mut sp_contains_needle = Vec::with_capacity(sp_len + 1);
            sp_matches_rhs.push(false);
            sp_contains_needle.push(false);
            for idx in 0..sp_len {
                let sp_bytes = self
                    .data
                    .species_dict
                    .get_bytes(raw_all, idx)
                    .unwrap_or(&[]);
                let sp_has_full_needle =
                    contains_with_underscore_at(sp_bytes, needle_bytes, underscore_pos);
                let rhs_match = !sp_bytes.is_empty()
                    && (starts_with_ascii_case_insensitive_bytes(sp_bytes, needle_sp_part)
                        || (needle_stem_suffix.is_empty() && sp_has_full_needle));
                sp_matches_rhs.push(rhs_match);
                sp_contains_needle.push(sp_has_full_needle);
            }
            AccessionContainsMatcher::SingleUnderscoreSplit {
                needle_bytes,
                needle_stem_suffix,
                underscore_pos,
                sp_matches_rhs,
                sp_contains_needle,
            }
        } else {
            let mut sp_contains_needle = Vec::with_capacity(sp_len + 1);
            sp_contains_needle.push(false);
            for idx in 0..sp_len {
                let sp_bytes = self
                    .data
                    .species_dict
                    .get_bytes(raw_all, idx)
                    .unwrap_or(&[]);
                sp_contains_needle.push(contains_ascii_case_insensitive_bytes(
                    sp_bytes,
                    needle_bytes,
                ));
            }
            AccessionContainsMatcher::NoUnderscore {
                needle_bytes,
                sp_contains_needle,
            }
        }
    }

    fn scan_accession_bucket_slice_contains(
        &self,
        buckets: &[usize],
        matcher: &AccessionContainsMatcher<'_>,
        candidates: Option<&RoaringBitmap>,
    ) -> Vec<u32> {
        let num_seqs = self.num_seqs();
        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |idx: usize| self.data.species_dict.get(raw_all, idx);
        let mut full_str = String::with_capacity(64);
        let mut out = Vec::new();
        for &bucket_idx in buckets {
            self.scan_bucket_raw(bucket_idx, ACC_BUCKET_SIZE, |_, stem_bytes, raw_slot| {
                if raw_slot.seq_id_raw < num_seqs
                    && matcher.matches_slot(stem_bytes, raw_slot, sp_lookup, &mut full_str)
                    && candidates.is_none_or(|c| c.contains(raw_slot.seq_id_raw))
                {
                    out.push(raw_slot.seq_id_raw);
                }
                true
            });
        }
        out
    }

    /// Case-insensitive substring scan (`description ~= needle`) over 128-sequence `HeaderPage`s,
    /// pruned by the per-page 256-bit dual-hash ASCII trigram Bloom filter (`RM-100`, `INV-HEADER-PAGE-TRIGRAM-BLOOM`).
    pub fn scan_description_contains(&self, needle: &str) -> anyhow::Result<RoaringBitmap> {
        let required_bloom = ascii_upper_trigram_mask_256(needle.as_bytes());
        self.scan_description_with_candidates(required_bloom, None, |desc| {
            contains_ascii_case_insensitive(desc, needle)
        })
    }

    /// Two-stage candidate- and Bloom-pruned description scan over 128-sequence `HeaderPage`s (`RM-100`).
    pub fn scan_description_with_candidates<F>(
        &self,
        required_bloom: HeaderPageTrigramBloom256,
        base_candidates: Option<&RoaringBitmap>,
        match_desc: F,
    ) -> anyhow::Result<RoaringBitmap>
    where
        F: Fn(&str) -> bool + Sync,
    {
        if base_candidates.is_some_and(RoaringBitmap::is_empty) {
            return Ok(RoaringBitmap::new());
        }
        let num_seqs = self.num_seqs();
        if num_seqs == 0 {
            return Ok(RoaringBitmap::new());
        }
        let n_pages = self.header_page_count();
        if n_pages == 0 {
            if required_bloom.is_zero() && match_desc("") {
                if let Some(c) = base_candidates {
                    return Ok(c.clone());
                }
                let mut all = RoaringBitmap::new();
                insert_range_non_run(&mut all, 0, num_seqs);
                return Ok(all);
            }
            return Ok(RoaringBitmap::new());
        }
        let seqs_per_page_u32 = u32::try_from(Self::SEQS_PER_HEADER_PAGE)?;
        let mut surviving_pages = Vec::new();
        for page_idx in 0..n_pages {
            let Ok(page_start) = u32::try_from(page_idx * Self::SEQS_PER_HEADER_PAGE) else {
                break;
            };
            if page_start >= num_seqs {
                break;
            }
            let page_end = page_start.saturating_add(seqs_per_page_u32).min(num_seqs);
            if let Some(cands) = base_candidates
                && cands.range_cardinality(page_start..page_end) == 0
            {
                continue;
            }
            if !self
                .page_trigram_bloom(page_idx)
                .contains_mask(required_bloom)
            {
                continue;
            }
            surviving_pages.push(page_idx);
        }
        if surviving_pages.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        if surviving_pages.len() < 32 {
            let ids = self.scan_header_page_slice(
                &surviving_pages,
                required_bloom,
                base_candidates,
                &match_desc,
            )?;
            return Ok(RoaringBitmap::from_sorted_iter(ids).unwrap_or_default());
        }
        let chunk_vecs: Vec<Vec<u32>> = surviving_pages
            .par_chunks(64)
            .map(|chunk| {
                self.scan_header_page_slice(chunk, required_bloom, base_candidates, &match_desc)
            })
            .collect::<anyhow::Result<Vec<Vec<u32>>>>()?;
        Ok(RoaringBitmap::from_sorted_iter(chunk_vecs.into_iter().flatten()).unwrap_or_default())
    }

    fn scan_header_page_slice<F>(
        &self,
        pages: &[usize],
        required_bloom: HeaderPageTrigramBloom256,
        base_candidates: Option<&RoaringBitmap>,
        match_desc: &F,
    ) -> anyhow::Result<Vec<u32>>
    where
        F: Fn(&str) -> bool + Sync,
    {
        let num_seqs = self.num_seqs();
        let seqs_per_page_u32 = u32::try_from(Self::SEQS_PER_HEADER_PAGE)?;
        let mut matched = Vec::new();
        let mut page_buf = Vec::with_capacity(8192);
        let mut expanded_desc = String::with_capacity(256);
        for &page_idx in pages {
            let page_start = u32::try_from(page_idx * Self::SEQS_PER_HEADER_PAGE)?;
            if page_start >= num_seqs {
                break;
            }
            let page_end = page_start.saturating_add(seqs_per_page_u32).min(num_seqs);
            if !self.decompress_header_page_into(page_idx, &mut page_buf)? {
                if required_bloom.is_zero() && match_desc("") {
                    for raw_id in page_start..page_end {
                        if base_candidates.is_none_or(|c| c.contains(raw_id)) {
                            matched.push(raw_id);
                        }
                    }
                }
                continue;
            }
            self.scan_decompressed_header_page(
                &page_buf,
                page_start..page_end,
                base_candidates,
                &mut expanded_desc,
                match_desc,
                &mut matched,
            )?;
        }
        Ok(matched)
    }

    fn scan_decompressed_header_page<F>(
        &self,
        page_bytes: &[u8],
        page_range: core::ops::Range<u32>,
        base_candidates: Option<&RoaringBitmap>,
        expanded_desc: &mut String,
        match_desc: &F,
        matched: &mut Vec<u32>,
    ) -> anyhow::Result<()>
    where
        F: Fn(&str) -> bool,
    {
        let mut cur = 0usize;
        for (slot, raw_id) in page_range.enumerate() {
            let Some(&tag) = page_bytes.get(cur) else {
                anyhow::bail!("Truncated prose header page at slot {slot}");
            };
            cur += 1;
            let desc_len = if tag == 0 {
                0usize
            } else if tag == 0xFF {
                let lb = page_bytes
                    .get(cur..cur + 2)
                    .ok_or_else(|| anyhow::anyhow!("Truncated long_desc length at slot {slot}"))?;
                cur += 2;
                u16::from_le_bytes([lb[0], lb[1]]) as usize
            } else {
                tag as usize
            };
            let end = cur
                .checked_add(desc_len)
                .ok_or_else(|| anyhow::anyhow!("Prose description overflow at slot {slot}"))?;
            let desc_slice = page_bytes
                .get(cur..end)
                .ok_or_else(|| anyhow::anyhow!("Truncated prose description at slot {slot}"))?;
            cur = end;
            if base_candidates.is_some_and(|c| !c.contains(raw_id)) {
                continue;
            }
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            if desc_slice.is_empty() {
                if match_desc("") {
                    matched.push(raw_id);
                }
                continue;
            }
            let raw_desc_str = std::str::from_utf8(desc_slice)?;
            let needs_acc = desc_slice
                .iter()
                .any(|&b| b == REP_ID_EXACT_SENTINEL_BYTE || b == REP_ID_STRIPPED_SENTINEL_BYTE);
            let acc_cow = if needs_acc {
                self.get_accession(seq_id).unwrap_or_default()
            } else {
                String::new()
            };
            let expanded =
                self.expand_seq_description_into(seq_id, &acc_cow, raw_desc_str, expanded_desc);
            if match_desc(expanded) {
                matched.push(raw_id);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::{CsrStringSpool, HeaderPageCodec, StreamingMetadataBuilder};
    use bytes::Bytes;

    #[test]
    fn test_scan_accession_contains_species_split_and_candidates_equivalence() -> anyhow::Result<()>
    {
        let accessions = [
            "P53_HUMAN/1-393",
            "P04637_HUMAN/10-200",
            "P53_MOUSE/1-390",
            "Q9Y6K9_HUMAN",
            "UniRef100_P53_HUMAN/1-100",
            "sp|P04637|P53_HUMAN",
            "A0A001_ECOLI/5-80",
            "B2B002_YEAST/1-50",
            "RAWSTEMONLY",
            "STEM_WITH_UNDERSCORE",
        ];
        let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        for acc in accessions {
            builder.push_sequence(acc, "desc", None, None, 100)?;
        }
        let raw_bytes = Bytes::from(builder.finish(CsrStringSpool::new())?);
        let idx = MetadataIndex::from_owned_bytes(raw_bytes)?;

        let mut cand_subset = RoaringBitmap::new();
        for seq_id in [0u32, 2, 4, 5, 7, 9] {
            cand_subset.insert(seq_id);
        }

        let needles = [
            // Case A: needles without '_' (matching stem, matching species, or matching neither)
            "P53",
            "p53",
            "HUMAN",
            "human",
            "MOUSE",
            "ECOLI",
            "RAWSTEM",
            "NONEXISTENT",
            // Case B: needles with '_' (stem_species, leading '_', trailing '_', multi-underscore)
            "P53_HUMAN",
            "p53_human",
            "P53_MOUSE",
            "_HUMAN",
            "_human",
            "P53_",
            "p53_",
            "UniRef100_P53",
            "UniRef100_P53_HUMAN",
            "WITH_UNDERSCORE",
            "_UNDERSCORE",
            // Case C: needles with '/' or pure range digits/hyphens
            "HUMAN/1-",
            "human/1-",
            "/1-393",
            "10-200",
            "5-80",
        ];

        for needle in needles {
            let mut expected_all = RoaringBitmap::new();
            let needle_upper = needle.to_ascii_uppercase();
            for (raw_id, acc) in accessions.iter().enumerate() {
                if acc.to_ascii_uppercase().contains(&needle_upper) {
                    expected_all.insert(u32::try_from(raw_id)?);
                }
            }

            let actual_all = idx.scan_accession_contains(needle);
            assert_eq!(
                actual_all, expected_all,
                "scan_accession_contains mismatch for needle '{needle}'"
            );

            let actual_cand =
                idx.scan_accession_contains_with_candidates(needle, Some(&cand_subset));
            let expected_cand = &expected_all & &cand_subset;
            assert_eq!(
                actual_cand, expected_cand,
                "scan_accession_contains_with_candidates mismatch for needle '{needle}'"
            );
        }
        Ok(())
    }
}
