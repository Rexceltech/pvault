//! Front-Coded Accession Bucket Binary Search, Prefix/Stem Scans & Page Visitors (`pvault_storage::metadata::index::scans`).

use super::{
    DecodedAccessionStemEntry, MetadataIndex, UniProtPipePrefixPresence, UniRef100PrefixPresence,
};
use crate::metadata::accession::{
    RawAccessionSlotRef, RawDecodedSlot, accession_stem_with_species_bytes, cmp_short_ascii_slices,
    cmp_stem_and_species_bytes, decode_raw_accession_slot, format_decoded_accession_slot,
};
use crate::metadata::{ACC_BUCKET_SIZE, SuperblockIdx, SuperblockProbeOutcome};
use pvault_core::types::SeqId;
use roaring::RoaringBitmap;
use std::num::NonZeroU32;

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

    /// Prefix scan over sorted accessions returning a `RoaringBitmap` of matching `SeqId`s.
    #[must_use]
    pub fn lookup_accession_prefix(&self, prefix: &str) -> RoaringBitmap {
        let n_buckets = self.bucket_count();
        if n_buckets == 0 {
            return RoaringBitmap::new();
        }
        let mut ids = Vec::new();
        for b_idx in self.find_first_candidate_bucket(prefix)..n_buckets {
            let mut keep_going = true;
            self.scan_bucket(b_idx, ACC_BUCKET_SIZE, |_, acc_str, seq_id_raw| {
                if acc_str < prefix {
                    true
                } else if acc_str.starts_with(prefix) {
                    ids.push(seq_id_raw);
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
        ids.sort_unstable();
        ids.dedup();
        RoaringBitmap::from_sorted_iter(ids).unwrap_or_default()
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

    /// Visits every valid sequence in 128-sequence logical page `page_idx`, invoking
    /// `visitor(SeqId, accession)` using `seq_to_acc_slot` + `acc_bucket_arena` (`INV-P2-PROSE-DESC`).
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
        for seq_idx in start_seq..end_seq {
            if let Ok(seq_raw) = u32::try_from(seq_idx)
                && let Some(seq_id) = SeqId::new(seq_raw)
                && let Ok(acc) = self.get_accession(seq_id)
            {
                visitor(seq_id, &acc);
            }
        }
    }
}
