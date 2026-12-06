//! Front-Coded Accession Bucket Binary Search, Prefix/Stem Scans & Trigram-Bloom Substring Scans
//! (`pvault_storage::metadata::index::accession_scans`).

use super::scans::{
    contains_upper_needle, contains_with_underscore_at, ends_with_ascii_case_insensitive_bytes,
    full_mask_for_len, max_slot_in_mask, starts_with_ascii_case_insensitive_bytes,
};
use super::{
    DecodedAccessionStemEntry, MetadataIndex, UniProtPipePrefixPresence, UniRef100PrefixPresence,
};
use crate::metadata::accession::{
    RawAccessionSlotRef, RawDecodedSlot, accession_stem_with_species_bytes, cmp_short_ascii_slices,
    cmp_stem_and_species_bytes, decode_raw_accession_slot, format_decoded_accession_slot,
    skip_raw_accession_slot,
};
use crate::metadata::{
    ACC_BUCKET_SIZE, HeaderPageCodec, SuperblockIdx, SuperblockProbeOutcome,
    ascii_upper_trigram_mask_64, insert_range_non_run,
};
use pvault_core::types::SeqId;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::num::NonZeroU32;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct SurvivingAccBucket {
    bucket_idx: usize,
    slot_mask: [u64; 2],
}

/// Closed policy governing how `acc_bucket_arena` substring scans interact with `QueryBudgetScope`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AccessionScanBudgetPolicy {
    /// Accumulate surviving buckets into `QueryBudgetScope` and fail when exceeding `max_buckets`.
    Enforced(usize),
    /// Record surviving buckets into `QueryBudgetScope` for observability without aborting
    /// (used strictly by infallible compact/tiny-vault helpers after pre-scan vault-size gating).
    ObservedInfallible,
    /// Unbounded direct scan (preserves `scan_accession_contains*` semantics).
    Unbounded,
}

enum AccessionContainsMatcher<'a> {
    NoUnderscore {
        needle_upper: Vec<u8>,
        any_sp_matches: bool,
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
        needle_upper: Vec<u8>,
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
                needle_upper,
                any_sp_matches,
                sp_contains_needle,
            } => {
                (*any_sp_matches
                    && raw_slot.sp_id != 0
                    && sp_contains_needle
                        .get(raw_slot.sp_id as usize)
                        .copied()
                        .unwrap_or(false))
                    || contains_upper_needle(stem_bytes, needle_upper)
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
                needle_upper,
                skip_range,
            } => {
                if *skip_range {
                    raw_slot.range = None;
                }
                if raw_slot.sp_id == 0 && raw_slot.range.is_none() {
                    contains_upper_needle(stem_bytes, needle_upper)
                } else {
                    format_decoded_accession_slot(stem_bytes, raw_slot, sp_lookup, full_str);
                    contains_upper_needle(full_str.as_bytes(), needle_upper)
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

impl TlsAccBucketScratch {
    #[inline]
    fn new() -> Self {
        Self {
            inst_id: 0,
            bucket_idx: usize::MAX,
            decompressed: Vec::with_capacity(4096),
            stem_buf: Vec::with_capacity(64),
        }
    }

    #[inline]
    fn ensure_tail_decompressed(
        &mut self,
        inst_id: u64,
        bucket_idx: usize,
        codec: HeaderPageCodec,
        compressed_tail: &[u8],
    ) -> bool {
        if inst_id != 0 && self.inst_id == inst_id && self.bucket_idx == bucket_idx {
            return true;
        }
        self.inst_id = 0;
        if codec
            .decompress_into(compressed_tail, 16 * 1024, &mut self.decompressed)
            .is_ok()
        {
            self.inst_id = inst_id;
            self.bucket_idx = bucket_idx;
            true
        } else {
            false
        }
    }
}

thread_local! {
    static TLS_DECOMPRESSED_ACC_BUCKET: std::cell::Cell<Option<TlsAccBucketScratch>> =
        const { std::cell::Cell::new(None) };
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
        self.data.raw_bytes[self.data.acc.bucket_arena_span.clone()]
            .get(start_rel..end_rel)
            .filter(|b| !b.is_empty())
    }

    /// Streams every `(SeqId, accession)` stored in Section 4 (`MetadataArena`) in bucket order
    /// using reused scratch buffers with zero cold `.pvpack` I/O and zero per-sequence allocations.
    pub fn for_each_seq_accession<F>(&self, mut visit: F) -> anyhow::Result<()>
    where
        F: FnMut(SeqId, &str),
    {
        use crate::metadata::ACC_BUCKET_SIZE;
        use crate::metadata::accession::{
            decode_raw_accession_slot, format_decoded_accession_slot,
        };

        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |idx: usize| self.data.acc.species_dict.get(raw_all, idx);
        let use_u24 = self.use_u24_seq_id();
        let mut stem_buf = Vec::with_capacity(64);
        let mut tail_buf = Vec::with_capacity(4096);
        let mut acc_buf = String::with_capacity(64);

        for b_idx in 0..self.bucket_count() {
            let Some(raw_bucket) = self.raw_bucket_slice(b_idx) else {
                continue;
            };
            stem_buf.clear();
            let mut cur0 = 0usize;
            let Some(slot0) =
                decode_raw_accession_slot(raw_bucket, &mut cur0, use_u24, &mut stem_buf)
            else {
                anyhow::bail!("Corrupt front-coded accession slot 0 in bucket {b_idx}");
            };
            if let Some(sid) = SeqId::new(slot0.seq_id_raw) {
                format_decoded_accession_slot(&stem_buf, slot0, sp_lookup, &mut acc_buf);
                visit(sid, &acc_buf);
            }
            if cur0 >= raw_bucket.len() {
                continue;
            }
            self.data.header.page_codec.decompress_into(
                &raw_bucket[cur0..],
                16 * 1024,
                &mut tail_buf,
            )?;
            let (mut cur_tail, mut slot_idx) = (0usize, 1usize);
            while cur_tail < tail_buf.len() && slot_idx < ACC_BUCKET_SIZE {
                let Some(slot) =
                    decode_raw_accession_slot(&tail_buf, &mut cur_tail, use_u24, &mut stem_buf)
                else {
                    anyhow::bail!(
                        "Corrupt front-coded accession slot {slot_idx} in bucket {b_idx}"
                    );
                };
                if let Some(sid) = SeqId::new(slot.seq_id_raw) {
                    format_decoded_accession_slot(&stem_buf, slot, sp_lookup, &mut acc_buf);
                    visit(sid, &acc_buf);
                }
                slot_idx += 1;
            }
        }
        Ok(())
    }

    #[inline]
    fn bucket_slot0_acc_cmp(&self, bucket_idx: usize, needle: &[u8]) -> Option<std::cmp::Ordering> {
        let target = simdutf8::basic::from_utf8(needle).ok()?;
        let raw_bucket = self.raw_bucket_slice(bucket_idx)?;
        let slot0 = RawAccessionSlotRef::decode_slot0(raw_bucket, self.use_u24_seq_id())?;
        let raw_all = &self.data.raw_bytes[..];
        Some(slot0.cmp_full_accession(|idx| self.data.acc.species_dict.get(raw_all, idx), target))
    }

    /// Evaluates the lexicographical ordering of `slot0(bucket_idx)` against `needle` in $O(1)$
    /// via the Section 4 Superblock-LCP Fence Directory, falling back to uncompressed slot-0
    /// inspection only on 8-byte fence ties or null-padded prefixes.
    #[inline]
    pub(super) fn bucket_first_acc_cmp(
        &self,
        bucket_idx: usize,
        needle: &[u8],
    ) -> std::cmp::Ordering {
        if bucket_idx >= self.bucket_count() {
            return std::cmp::Ordering::Greater;
        }
        let sb = SuperblockIdx::from_bucket_idx(bucket_idx);
        let Some(sb_acc) = self.superblock_first_acc_bytes(sb) else {
            return std::cmp::Ordering::Greater;
        };
        if bucket_idx == sb.first_bucket_idx() {
            return cmp_short_ascii_slices(sb_acc, needle);
        }
        let lcp_len = self.superblock_lcp_len(sb);
        let sb_stem = accession_stem_with_species_bytes(sb_acc);
        let sb_prefix = &sb_stem[..lcp_len.as_usize().min(sb_stem.len())];
        match SuperblockProbeOutcome::evaluate(sb_prefix, needle, lcp_len) {
            SuperblockProbeOutcome::DivergedBeforeLcp { ordering, .. } => {
                if ordering.is_lt() {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Greater
                }
            }
            SuperblockProbeOutcome::Matched { target_fence, .. } => {
                let fence = self.bucket_fence(bucket_idx);
                if let Some((_, lhs_byte)) = fence.first_diff_byte_and_lhs(target_fence)
                    && lhs_byte != 0
                {
                    return if fence < target_fence {
                        std::cmp::Ordering::Less
                    } else {
                        std::cmp::Ordering::Greater
                    };
                }
                self.bucket_slot0_acc_cmp(bucket_idx, needle)
                    .unwrap_or(std::cmp::Ordering::Greater)
            }
        }
    }

    #[inline]
    pub(super) fn bucket_first_acc_le(&self, bucket_idx: usize, target: &str) -> bool {
        self.bucket_first_acc_cmp(bucket_idx, target.as_bytes())
            .is_le()
    }

    #[inline]
    pub(super) fn bucket_first_acc_lt(&self, bucket_idx: usize, target: &str) -> bool {
        self.bucket_first_acc_cmp(bucket_idx, target.as_bytes())
            .is_lt()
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
        Some(slot0.cmp_stem_with_species(
            |idx| self.data.acc.species_dict.get(raw_all, idx),
            target_stem,
        ))
    }

    /// Visits up to `max_entries` inside `bucket_idx`, calling `visitor(slot_idx, stem_bytes, raw_slot)`
    /// without formatting strings or looking up `species_dict` on skipped slots.
    #[inline]
    pub(crate) fn scan_bucket_raw<F>(&self, bucket_idx: usize, max_entries: usize, visitor: F)
    where
        F: FnMut(usize, &[u8], RawDecodedSlot) -> bool,
    {
        let mask = full_mask_for_len(max_entries.min(ACC_BUCKET_SIZE));
        self.scan_bucket_raw_masked(bucket_idx, mask, visitor);
    }

    /// Visits only the slots with bits set in `slot_mask` inside `bucket_idx`, maintaining
    /// front-coded `stem_buf` prefixes via [`skip_raw_accession_slot`] on unmasked slots
    /// without decoding `sp_id`, `range`, or `seq_id_raw`.
    #[inline]
    pub(crate) fn scan_bucket_raw_masked<F>(
        &self,
        bucket_idx: usize,
        slot_mask: [u64; 2],
        mut visitor: F,
    ) where
        F: FnMut(usize, &[u8], RawDecodedSlot) -> bool,
    {
        if slot_mask == [0, 0] {
            return;
        }
        let max_entries = (max_slot_in_mask(slot_mask) + 1).min(ACC_BUCKET_SIZE);
        let Some(raw_bucket) = self
            .raw_bucket_slice(bucket_idx)
            .filter(|_| max_entries > 0)
        else {
            return;
        };
        let use_u24 = self.use_u24_seq_id();
        let mut scratch = TLS_DECOMPRESSED_ACC_BUCKET
            .with(std::cell::Cell::take)
            .unwrap_or_else(TlsAccBucketScratch::new);
        let mut cur0 = 0usize;
        let cont0 = if (slot_mask[0] & 1) != 0 {
            decode_raw_accession_slot(raw_bucket, &mut cur0, use_u24, &mut scratch.stem_buf)
                .is_some_and(|slot0| visitor(0, &scratch.stem_buf, slot0))
        } else {
            skip_raw_accession_slot(raw_bucket, &mut cur0, use_u24, &mut scratch.stem_buf)
        };
        if cont0
            && max_entries > 1
            && cur0 < raw_bucket.len()
            && scratch.ensure_tail_decompressed(
                self.data.instance_id,
                bucket_idx,
                self.data.header.page_codec,
                &raw_bucket[cur0..],
            )
        {
            let (mut cur_tail, mut slot_idx) = (0usize, 1usize);
            while cur_tail < scratch.decompressed.len() && slot_idx < max_entries {
                let is_set = (slot_mask[slot_idx >> 6] & (1u64 << (slot_idx & 63))) != 0;
                if is_set {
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
                } else if !skip_raw_accession_slot(
                    &scratch.decompressed,
                    &mut cur_tail,
                    use_u24,
                    &mut scratch.stem_buf,
                ) {
                    break;
                }
                slot_idx += 1;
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
        let sp_lookup = |idx: usize| self.data.acc.species_dict.get(raw_all, idx);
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
                        self.bucket_slot0_acc_cmp(mid, target_bytes)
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
        let sp_lookup = |idx: usize| self.data.acc.species_dict.get(raw_all, idx);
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

    /// Visits every `SeqId` matching exact `accession` across front-coded buckets in $O(\log B)$
    /// time with zero heap allocation (`TLS_DECOMPRESSED_ACC_BUCKET` + `RawAccessionSlotRef`).
    pub fn for_each_exact_accession_seq_id<F>(&self, accession: &str, mut visitor: F)
    where
        F: FnMut(SeqId),
    {
        let n_buckets = self.bucket_count();
        if n_buckets == 0 || accession.is_empty() {
            return;
        }
        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |idx: usize| self.data.acc.species_dict.get(raw_all, idx);
        for b_idx in self.find_first_candidate_bucket(accession)..n_buckets {
            let mut keep_going = true;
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
                        if let Some(sid) = SeqId::new(raw_slot.seq_id_raw) {
                            visitor(sid);
                        }
                        true
                    }
                    std::cmp::Ordering::Greater => {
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

    /// Multi-match exact accession lookup returning all `SeqId`s with exact `accession`
    /// across front-coded buckets (used by unified `.p3d` vaults where multiple datasets
    /// share the same primary accession). Allocates `0 B` on misses.
    #[must_use]
    pub fn lookup_all_accessions(&self, accession: &str) -> Vec<SeqId> {
        let mut out = Vec::new();
        self.for_each_exact_accession_seq_id(accession, |sid| {
            if !out.contains(&sid) {
                out.push(sid);
            }
        });
        out
    }

    /// Visits up to `limit` `SeqId`s whose full accession begins with `prefix` in $O(\log B)$
    /// time with zero heap allocation (`TLS_DECOMPRESSED_ACC_BUCKET` + `RawAccessionSlotRef`).
    pub fn for_each_accession_prefix_seq_id<F>(
        &self,
        prefix: &str,
        limit: NonZeroU32,
        mut visitor: F,
    ) where
        F: FnMut(SeqId),
    {
        let n_buckets = self.bucket_count();
        if n_buckets == 0 {
            return;
        }
        let max_matches = limit.get() as usize;
        let mut count = 0usize;
        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |idx: usize| self.data.acc.species_dict.get(raw_all, idx);
        for b_idx in self.find_first_candidate_bucket(prefix)..n_buckets {
            let mut keep_going = true;
            self.scan_bucket_raw(b_idx, ACC_BUCKET_SIZE, |_, stem_bytes, raw_slot| {
                let slot_ref = RawAccessionSlotRef {
                    stem_bytes,
                    sp_id: raw_slot.sp_id,
                    range: raw_slot.range,
                    seq_id_raw: raw_slot.seq_id_raw,
                    next_cursor: 0,
                };
                match slot_ref.cmp_full_accession_prefix(sp_lookup, prefix) {
                    crate::metadata::accession::PrefixCompareOutcome::BeforePrefix => true,
                    crate::metadata::accession::PrefixCompareOutcome::ExactPrefix
                    | crate::metadata::accession::PrefixCompareOutcome::StartsWithPrefix => {
                        if let Some(seq_id) = SeqId::new(raw_slot.seq_id_raw) {
                            visitor(seq_id);
                            count += 1;
                        }
                        keep_going = count < max_matches;
                        keep_going
                    }
                    crate::metadata::accession::PrefixCompareOutcome::AfterPrefix => {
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

    /// Returns `true` in $O(\log B)$ time with zero heap allocation if at least one accession
    /// in this index begins with `prefix`.
    #[inline]
    #[must_use]
    pub fn has_accession_prefix(&self, prefix: &str) -> bool {
        let mut found = false;
        self.for_each_accession_prefix_seq_id(prefix, NonZeroU32::MIN, |_| {
            found = true;
        });
        found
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
        self.bitmap_for_accession_prefix_with_pipe_ceiling(
            prefix,
            candidates,
            crate::metadata::accession::COMPACT_PIPE_ENTRY_SCAN_MAX_BUCKETS,
        )
    }

    pub(crate) fn bitmap_for_accession_prefix_with_pipe_ceiling(
        &self,
        prefix: &str,
        candidates: Option<&RoaringBitmap>,
        pipe_scan_max_buckets: usize,
    ) -> RoaringBitmap {
        if candidates.is_some_and(RoaringBitmap::is_empty) {
            return RoaringBitmap::new();
        }
        let num_seqs = self.num_seqs();
        if num_seqs == 0 {
            return RoaringBitmap::new();
        }
        if prefix.is_empty() {
            return RoaringBitmap::new();
        }
        let mut bm = RoaringBitmap::new();
        let mut batch = Vec::new();
        let upper = prefix.to_ascii_uppercase();
        if let Some(rest) = upper.strip_prefix("UNIREF100_") {
            self.collect_exact_accession_prefix_ids(
                &format!("UniRef100_{rest}"),
                candidates,
                &mut batch,
                &mut bm,
            );
        } else if let Some(rest) = upper.strip_prefix("UNIREF90_") {
            self.collect_exact_accession_prefix_ids(
                &format!("UniRef90_{rest}"),
                candidates,
                &mut batch,
                &mut bm,
            );
        } else if let Some(rest) = upper.strip_prefix("UNIREF50_") {
            self.collect_exact_accession_prefix_ids(
                &format!("UniRef50_{rest}"),
                candidates,
                &mut batch,
                &mut bm,
            );
        } else if let Some(rest) = upper.strip_prefix("SP|") {
            self.collect_exact_accession_prefix_ids(
                &format!("sp|{rest}"),
                candidates,
                &mut batch,
                &mut bm,
            );
        } else if let Some(rest) = upper.strip_prefix("TR|") {
            self.collect_exact_accession_prefix_ids(
                &format!("tr|{rest}"),
                candidates,
                &mut batch,
                &mut bm,
            );
        } else {
            self.collect_exact_accession_prefix_ids(&upper, candidates, &mut batch, &mut bm);
            if matches!(
                self.uniref100_prefix_presence(),
                UniRef100PrefixPresence::Present
            ) {
                self.collect_exact_accession_prefix_ids(
                    &format!("UniRef100_{upper}"),
                    candidates,
                    &mut batch,
                    &mut bm,
                );
            }
            let pipe = self.uniprot_pipe_prefix_presence();
            if pipe.has_sp_pipe {
                self.collect_exact_accession_prefix_ids(
                    &format!("sp|{upper}"),
                    candidates,
                    &mut batch,
                    &mut bm,
                );
            }
            if pipe.has_tr_pipe {
                self.collect_exact_accession_prefix_ids(
                    &format!("tr|{upper}"),
                    candidates,
                    &mut batch,
                    &mut bm,
                );
            }
            if (pipe.has_sp_pipe || pipe.has_tr_pipe)
                && upper.len() >= 2
                && self.bucket_count() <= pipe_scan_max_buckets
            {
                let needle = format!("|{upper}");
                bm |= self.scan_accession_contains_observed(&needle, candidates);
            }
        }
        Self::flush_sorted_u32_batch(&mut batch, &mut bm);
        bm
    }

    #[inline]
    fn flush_sorted_u32_batch(batch: &mut Vec<u32>, bm: &mut RoaringBitmap) {
        if batch.is_empty() {
            return;
        }
        batch.sort_unstable();
        batch.dedup();
        if let Ok(chunk_bm) = RoaringBitmap::from_sorted_iter(batch.drain(..)) {
            *bm |= chunk_bm;
        }
    }

    fn collect_exact_accession_prefix_ids(
        &self,
        exact_prefix: &str,
        candidates: Option<&RoaringBitmap>,
        batch: &mut Vec<u32>,
        bm: &mut RoaringBitmap,
    ) {
        let n_buckets = self.bucket_count();
        let num_seqs = self.num_seqs();
        if n_buckets == 0 || exact_prefix.is_empty() {
            return;
        }
        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |idx: usize| self.data.acc.species_dict.get(raw_all, idx);
        for b_idx in self.find_first_candidate_bucket(exact_prefix)..n_buckets {
            let mut keep_going = true;
            self.scan_bucket_raw(b_idx, ACC_BUCKET_SIZE, |_, stem_bytes, raw_slot| {
                let slot_ref = RawAccessionSlotRef {
                    stem_bytes,
                    sp_id: raw_slot.sp_id,
                    range: raw_slot.range,
                    seq_id_raw: raw_slot.seq_id_raw,
                    next_cursor: 0,
                };
                match slot_ref.cmp_full_accession_prefix(sp_lookup, exact_prefix) {
                    crate::metadata::accession::PrefixCompareOutcome::BeforePrefix => true,
                    crate::metadata::accession::PrefixCompareOutcome::ExactPrefix
                    | crate::metadata::accession::PrefixCompareOutcome::StartsWithPrefix => {
                        if raw_slot.seq_id_raw < num_seqs
                            && candidates.is_none_or(|c| c.contains(raw_slot.seq_id_raw))
                        {
                            batch.push(raw_slot.seq_id_raw);
                        }
                        true
                    }
                    crate::metadata::accession::PrefixCompareOutcome::AfterPrefix => {
                        keep_going = false;
                        false
                    }
                }
            });
            if batch.len() >= 65_536 {
                Self::flush_sorted_u32_batch(batch, bm);
            }
            if !keep_going {
                break;
            }
        }
    }

    /// Probes in $O(\log B)$ time with zero heap allocation whether any accession in this index begins with `"UniRef100_"`.
    #[must_use]
    pub fn uniref100_prefix_presence(&self) -> UniRef100PrefixPresence {
        if self.has_accession_prefix("UniRef100_") {
            UniRef100PrefixPresence::Present
        } else {
            UniRef100PrefixPresence::Absent
        }
    }

    /// Probes in $O(\log B)$ time with zero heap allocation whether any accession in this index begins with `"sp|"` or `"tr|"`.
    #[must_use]
    pub fn uniprot_pipe_prefix_presence(&self) -> UniProtPipePrefixPresence {
        UniProtPipePrefixPresence {
            has_sp_pipe: self.has_accession_prefix("sp|"),
            has_tr_pipe: self.has_accession_prefix("tr|"),
        }
    }

    /// Probes in $O(1)$ time with zero heap allocations whether **every** accession in this
    /// sorted index begins with `"UniRef100_"`.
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
        if n > 1
            && !self
                .bucket_first_stem_cmp(n - 1, "UniRef100_")
                .is_some_and(|(_, starts)| starts)
        {
            return false;
        }
        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |idx: usize| self.data.acc.species_dict.get(raw_all, idx);
        let mut last_starts = false;
        self.scan_bucket_raw(n - 1, ACC_BUCKET_SIZE, |_, stem_bytes, raw_slot| {
            last_starts =
                cmp_stem_and_species_bytes(stem_bytes, raw_slot.sp_id, sp_lookup, b"UniRef100_").1;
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
        let sp_lookup = |idx: usize| self.data.acc.species_dict.get(raw_all, idx);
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
            .header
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
        self.try_scan_accession_contains_inner(
            needle,
            candidates,
            AccessionScanBudgetPolicy::Unbounded,
        )
        .unwrap_or_default()
    }

    /// Infallible compact/tiny-vault substring scan that records surviving buckets into
    /// `QueryBudgetScope` for observability without failing on cumulative query budgets
    /// (`INV-ACC-STEM-O-LOG-B-1`, `INV-ACC-PREFIX-BOUNDED-PIPE-3`). Callers MUST enforce
    /// a pre-scan vault-level `bucket_count() <= ceiling` gate before invoking this method.
    #[must_use]
    pub(in crate::metadata) fn scan_accession_contains_observed(
        &self,
        needle: &str,
        candidates: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        self.try_scan_accession_contains_inner(
            needle,
            candidates,
            AccessionScanBudgetPolicy::ObservedInfallible,
        )
        .unwrap_or_default()
    }

    /// Budget-checked candidate-restricted case-insensitive substring scan (`accession ~= needle`)
    /// enforcing `QueryResourceConfig::max_accession_scan_buckets` (`INV-ACC-SCAN-BUCKET-BUDGET`).
    pub fn try_scan_accession_contains_with_candidates(
        &self,
        needle: &str,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        let max_buckets = crate::config::PvaultResourceConfig::global()
            .query
            .max_accession_scan_buckets
            .get()
            .get();
        self.try_scan_accession_contains_with_candidates_and_max_buckets(
            needle,
            candidates,
            max_buckets,
        )
    }

    /// Budget-checked candidate-restricted case-insensitive substring scan (`accession ~= needle`)
    /// with an explicit `max_buckets` ceiling (`INV-ACC-SCAN-BUCKET-BUDGET`, `INV-ACC-CHUNKED-BITMAP-ACCUM`).
    pub fn try_scan_accession_contains_with_candidates_and_max_buckets(
        &self,
        needle: &str,
        candidates: Option<&RoaringBitmap>,
        max_buckets: usize,
    ) -> anyhow::Result<RoaringBitmap> {
        let policy = if max_buckets == usize::MAX {
            AccessionScanBudgetPolicy::Unbounded
        } else {
            AccessionScanBudgetPolicy::Enforced(max_buckets)
        };
        self.try_scan_accession_contains_inner(needle, candidates, policy)
    }

    fn try_scan_accession_contains_inner(
        &self,
        needle: &str,
        candidates: Option<&RoaringBitmap>,
        policy: AccessionScanBudgetPolicy,
    ) -> anyhow::Result<RoaringBitmap> {
        if candidates.is_some_and(RoaringBitmap::is_empty) {
            return Ok(RoaringBitmap::new());
        }
        let num_seqs = self.num_seqs();
        if num_seqs == 0 {
            return Ok(RoaringBitmap::new());
        }
        if needle.is_empty() {
            if let Some(c) = candidates {
                return Ok(c.clone());
            }
            let mut all = RoaringBitmap::new();
            insert_range_non_run(&mut all, 0, num_seqs);
            return Ok(all);
        }
        let needle_bytes = needle.as_bytes();
        let needle_mask = ascii_upper_trigram_mask_64(needle_bytes);
        let skip_range = !needle_bytes.contains(&b'/')
            && needle_bytes
                .iter()
                .any(|&b| !b.is_ascii_digit() && b != b'-');
        let n_buckets = self.bucket_count();
        let has_slot_map = self.data.acc.seq_to_acc_slot.len() >= num_seqs as usize
            && n_buckets <= (u32::MAX as usize >> 7);
        if let Some(cands) = candidates
            && cands.len() <= (n_buckets as u64) / 4
            && has_slot_map
        {
            let surviving =
                self.collect_sparse_surviving_acc_buckets(cands, n_buckets, num_seqs, needle_mask);
            Self::enforce_accession_scan_bucket_budget(surviving.len(), policy)?;
            if surviving.is_empty() {
                return Ok(RoaringBitmap::new());
            }
            let matcher = self.build_accession_contains_matcher(needle_bytes, skip_range);
            if surviving.len() < 64 {
                let ids = self.scan_sparse_accession_bucket_slice(&surviving, &matcher);
                return Ok(Self::sorted_u32_vec_to_bitmap(ids));
            }
            return Ok(surviving
                .par_chunks(128)
                .map(|chunk| {
                    let ids = self.scan_sparse_accession_bucket_slice(chunk, &matcher);
                    Self::sorted_u32_vec_to_bitmap(ids)
                })
                .reduce(RoaringBitmap::new, |mut a, b| {
                    a |= b;
                    a
                }));
        }
        let surviving_buckets = if let Some(cands) = candidates
            && has_slot_map
            && cands.len() <= (u64::from(num_seqs) / 8).max(1)
        {
            self.collect_medium_surviving_acc_bucket_indices(
                cands,
                n_buckets,
                num_seqs,
                needle_mask,
            )
        } else {
            (0..n_buckets)
                .filter(|&b| (self.bucket_trigram_bloom(b) & needle_mask) == needle_mask)
                .collect()
        };
        Self::enforce_accession_scan_bucket_budget(surviving_buckets.len(), policy)?;
        if surviving_buckets.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        let matcher = self.build_accession_contains_matcher(needle_bytes, skip_range);
        if surviving_buckets.len() < 64 {
            let ids =
                self.scan_accession_bucket_slice_contains(&surviving_buckets, &matcher, candidates);
            return Ok(Self::sorted_u32_vec_to_bitmap(ids));
        }
        Ok(surviving_buckets
            .par_chunks(128)
            .map(|chunk| {
                let ids = self.scan_accession_bucket_slice_contains(chunk, &matcher, candidates);
                Self::sorted_u32_vec_to_bitmap(ids)
            })
            .reduce(RoaringBitmap::new, |mut a, b| {
                a |= b;
                a
            }))
    }

    #[inline]
    fn sorted_u32_vec_to_bitmap(mut ids: Vec<u32>) -> RoaringBitmap {
        if ids.is_empty() {
            return RoaringBitmap::new();
        }
        ids.sort_unstable();
        ids.dedup();
        RoaringBitmap::from_sorted_iter(ids).unwrap_or_default()
    }

    fn collect_medium_surviving_acc_bucket_indices(
        &self,
        cands: &RoaringBitmap,
        n_buckets: usize,
        num_seqs: u32,
        needle_mask: u64,
    ) -> Vec<usize> {
        let mut bucket_bits = vec![0u64; n_buckets.div_ceil(64)];
        for raw_id in cands {
            if raw_id >= num_seqs {
                break;
            }
            if let Some((bucket_idx, _)) = self.seq_to_acc_slot_entry(raw_id as usize)
                && bucket_idx < n_buckets
            {
                bucket_bits[bucket_idx >> 6] |= 1u64 << (bucket_idx & 63);
            }
        }
        let mut surviving = Vec::new();
        for (word_idx, &word) in bucket_bits.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                w &= w - 1;
                let bucket_idx = (word_idx << 6) | bit;
                if bucket_idx < n_buckets
                    && (self.bucket_trigram_bloom(bucket_idx) & needle_mask) == needle_mask
                {
                    surviving.push(bucket_idx);
                }
            }
        }
        surviving
    }

    fn collect_sparse_surviving_acc_buckets(
        &self,
        cands: &RoaringBitmap,
        n_buckets: usize,
        num_seqs: u32,
        needle_mask: u64,
    ) -> Vec<SurvivingAccBucket> {
        let cap = usize::try_from(cands.len())
            .unwrap_or(0)
            .min(num_seqs as usize);
        let mut packed_slots: Vec<u32> = Vec::with_capacity(cap);
        for raw_id in cands {
            if raw_id >= num_seqs {
                break;
            }
            if let Some(packed) = self.raw_seq_to_acc_slot_u32(raw_id as usize) {
                packed_slots.push(packed);
            }
        }
        if packed_slots.is_empty() {
            return Vec::new();
        }
        packed_slots.sort_unstable();
        let mut merged: Vec<SurvivingAccBucket> = Vec::new();
        let mut idx = 0usize;
        while idx < packed_slots.len() {
            let first_packed = packed_slots[idx];
            let bucket_idx = (first_packed >> 7) as usize;
            if bucket_idx >= n_buckets {
                break;
            }
            let mut slot_mask = [0u64; 2];
            while idx < packed_slots.len() && ((packed_slots[idx] >> 7) as usize) == bucket_idx {
                let slot = (packed_slots[idx] & 0x7F) as usize;
                slot_mask[slot >> 6] |= 1u64 << (slot & 63);
                idx += 1;
            }
            if (self.bucket_trigram_bloom(bucket_idx) & needle_mask) == needle_mask {
                merged.push(SurvivingAccBucket {
                    bucket_idx,
                    slot_mask,
                });
            }
        }
        merged
    }

    fn scan_sparse_accession_bucket_slice(
        &self,
        buckets: &[SurvivingAccBucket],
        matcher: &AccessionContainsMatcher<'_>,
    ) -> Vec<u32> {
        let num_seqs = self.num_seqs();
        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |idx: usize| self.data.acc.species_dict.get(raw_all, idx);
        let mut full_str = String::with_capacity(64);
        let mut out = Vec::new();
        for &SurvivingAccBucket {
            bucket_idx,
            slot_mask,
        } in buckets
        {
            if slot_mask == [0, 0] {
                continue;
            }
            self.scan_bucket_raw_masked(bucket_idx, slot_mask, |_, stem_bytes, raw_slot| {
                if raw_slot.seq_id_raw < num_seqs
                    && matcher.matches_slot(stem_bytes, raw_slot, sp_lookup, &mut full_str)
                {
                    out.push(raw_slot.seq_id_raw);
                }
                true
            });
        }
        out
    }

    fn build_accession_contains_matcher<'a>(
        &self,
        needle_bytes: &'a [u8],
        skip_range: bool,
    ) -> AccessionContainsMatcher<'a> {
        let needle_upper: Vec<u8> = needle_bytes.iter().map(u8::to_ascii_uppercase).collect();
        if !skip_range {
            return AccessionContainsMatcher::FullFormatted {
                needle_upper,
                skip_range: false,
            };
        }
        let sp_len = self.data.acc.species_dict.len();
        let raw_all = &self.data.raw_bytes[..];
        if let Some(underscore_pos) = needle_bytes.iter().position(|&b| b == b'_') {
            let needle_stem_suffix = &needle_bytes[..underscore_pos];
            let needle_sp_part = &needle_bytes[underscore_pos + 1..];
            if needle_sp_part.contains(&b'_') {
                return AccessionContainsMatcher::FullFormatted {
                    needle_upper,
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
                    .acc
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
            let mut any_sp_matches = false;
            for idx in 0..sp_len {
                let sp_bytes = self
                    .data
                    .acc
                    .species_dict
                    .get_bytes(raw_all, idx)
                    .unwrap_or(&[]);
                let hit = contains_upper_needle(sp_bytes, &needle_upper);
                any_sp_matches |= hit;
                sp_contains_needle.push(hit);
            }
            AccessionContainsMatcher::NoUnderscore {
                needle_upper,
                any_sp_matches,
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
        let sp_lookup = |idx: usize| self.data.acc.species_dict.get(raw_all, idx);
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

    #[inline]
    fn enforce_accession_scan_bucket_budget(
        total_surviving_buckets: usize,
        policy: AccessionScanBudgetPolicy,
    ) -> anyhow::Result<()> {
        match policy {
            AccessionScanBudgetPolicy::Unbounded => Ok(()),
            AccessionScanBudgetPolicy::ObservedInfallible => {
                let _ = crate::config::QueryBudgetScope::accumulate_accession_buckets(
                    total_surviving_buckets,
                );
                Ok(())
            }
            AccessionScanBudgetPolicy::Enforced(max_buckets) => {
                let effective_buckets =
                    crate::config::QueryBudgetScope::accumulate_accession_buckets(
                        total_surviving_buckets,
                    );
                if effective_buckets <= max_buckets {
                    return Ok(());
                }
                let approx_seqs = effective_buckets.saturating_mul(ACC_BUCKET_SIZE);
                anyhow::bail!(
                    "Accession substring scan requires decompressing {effective_buckets} accession buckets (up to {approx_seqs} sequences), exceeding the interactive accession scan budget (max {max_buckets} buckets); use exact 'accession = ...' or prefix 'accession ^= ...', or narrow the query with selective indexed filters (tax_id, clade, family, gene, reviewed, has_3d, is_centroid, len, or 1D biophysics)"
                )
            }
        }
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
            "P53",
            "p53",
            "HUMAN",
            "human",
            "MOUSE",
            "ECOLI",
            "RAWSTEM",
            "NONEXISTENT",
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

    #[test]
    fn test_wave2_accession_bucket_budget_medium_bitset_and_cumulative_scope() -> anyhow::Result<()>
    {
        use crate::config::QueryBudgetScope;

        let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        for i in 0..1152u32 {
            let acc = format!("ACC_{i:04}_HUMAN");
            builder.push_sequence(&acc, "Common kinase description", None, None, 100)?;
        }
        let idx =
            MetadataIndex::from_owned_bytes(Bytes::from(builder.finish(CsrStringSpool::new())?))?;
        assert_eq!(idx.bucket_count(), 9);

        let mut medium_cands = RoaringBitmap::new();
        for id in (0..10u32).chain(512..517u32).chain(1024..1029u32) {
            medium_cands.insert(id);
        }
        assert_eq!(medium_cands.len(), 20);
        let hit_all = idx.try_scan_accession_contains_with_candidates_and_max_buckets(
            "HUMAN",
            Some(&medium_cands),
            3,
        )?;
        assert_eq!(hit_all, medium_cands);

        let acc_err = idx
            .try_scan_accession_contains_with_candidates_and_max_buckets(
                "HUMAN",
                Some(&medium_cands),
                2,
            )
            .expect_err("3 surviving accession buckets must exceed max_buckets = 2");
        assert!(
            acc_err
                .to_string()
                .contains("decompressing 3 accession buckets"),
            "unexpected error: {acc_err}"
        );

        {
            let _scope = QueryBudgetScope::enter();
            let first = idx.try_scan_accession_contains_with_candidates_and_max_buckets(
                "HUMAN",
                Some(&medium_cands),
                5,
            )?;
            assert_eq!(first.len(), 20);
            let second_err = idx
                .try_scan_accession_contains_with_candidates_and_max_buckets(
                    "ACC_",
                    Some(&medium_cands),
                    5,
                )
                .expect_err("cumulative 3 + 3 = 6 buckets must exceed max_buckets = 5");
            assert!(
                second_err
                    .to_string()
                    .contains("decompressing 6 accession buckets"),
                "unexpected cumulative error: {second_err}"
            );
        }
        let after_drop = idx.try_scan_accession_contains_with_candidates_and_max_buckets(
            "HUMAN",
            Some(&medium_cands),
            5,
        )?;
        assert_eq!(after_drop.len(), 20);
        Ok(())
    }

    #[test]
    fn test_bucket_first_acc_cmp_and_scan_bucket_raw_delegation() -> anyhow::Result<()> {
        let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        for i in 0..300u32 {
            let acc = format!("ACC_{i:04}_HUMAN");
            builder.push_sequence(&acc, "desc", None, None, 100)?;
        }
        let idx =
            MetadataIndex::from_owned_bytes(Bytes::from(builder.finish(CsrStringSpool::new())?))?;
        assert_eq!(idx.bucket_count(), 3);

        // Bucket 0 starts with "ACC_0000_HUMAN", Bucket 1 starts with "ACC_0128_HUMAN"
        assert_eq!(
            idx.bucket_first_acc_cmp(0, b"ACC_0000_HUMAN"),
            std::cmp::Ordering::Equal
        );
        assert!(idx.bucket_first_acc_le(0, "ACC_0000_HUMAN"));
        assert!(!idx.bucket_first_acc_lt(0, "ACC_0000_HUMAN"));

        assert_eq!(
            idx.bucket_first_acc_cmp(1, b"ACC_0128_HUMAN"),
            std::cmp::Ordering::Equal
        );
        assert_eq!(
            idx.bucket_first_acc_cmp(1, b"ACC_0200_HUMAN"),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            idx.bucket_first_acc_cmp(1, b"ACC_0050_HUMAN"),
            std::cmp::Ordering::Greater
        );
        assert!(idx.bucket_first_acc_le(1, "ACC_0128_HUMAN"));
        assert!(!idx.bucket_first_acc_lt(1, "ACC_0128_HUMAN"));
        assert!(idx.bucket_first_acc_lt(1, "ACC_0129_HUMAN"));

        // Out-of-bounds bucket index returns Ordering::Greater (`false` for both le and lt)
        assert_eq!(
            idx.bucket_first_acc_cmp(99, b"ZZZZ"),
            std::cmp::Ordering::Greater
        );
        assert!(!idx.bucket_first_acc_le(99, "ZZZZ"));
        assert!(!idx.bucket_first_acc_lt(99, "ZZZZ"));

        // Verify scan_bucket_raw with max_entries = 0, 1, and 5
        let mut visited_zero = 0usize;
        idx.scan_bucket_raw(0, 0, |_, _, _| {
            visited_zero += 1;
            true
        });
        assert_eq!(visited_zero, 0);

        let mut visited_one = Vec::new();
        idx.scan_bucket_raw(0, 1, |slot, _, raw_slot| {
            visited_one.push((slot, raw_slot.seq_id_raw));
            true
        });
        assert_eq!(visited_one, vec![(0, 0)]);

        let mut visited_five = Vec::new();
        idx.scan_bucket_raw(0, 5, |slot, _, raw_slot| {
            visited_five.push((slot, raw_slot.seq_id_raw));
            true
        });
        assert_eq!(visited_five.len(), 5);
        Ok(())
    }
}
