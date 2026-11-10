//! Front-Coded Accession Bucket Binary Search, Prefix/Stem Scans & Page Visitors (`pvault_storage::metadata::index::scans`).

use super::{
    DecodedAccessionStemEntry, MetadataIndex, UniProtPipePrefixPresence, UniRef100PrefixPresence,
};
use crate::metadata::accession::{
    RawAccessionSlotRef, RawDecodedSlot, accession_stem_with_species_bytes, cmp_short_ascii_slices,
    cmp_stem_and_species_bytes, decode_raw_accession_slot, format_decoded_accession_slot,
    skip_raw_accession_slot,
};
use crate::metadata::page_slot_codec::{
    REP_ID_EXACT_SENTINEL_BYTE, REP_ID_STRIPPED_SENTINEL_BYTE, TAX_N1_ORGANISM_SENTINEL_BYTE,
    TAX_ORGANISM_SENTINEL_BYTE,
};
use crate::metadata::{
    ACC_BUCKET_SIZE, HeaderPageTrigramBloom256, SuperblockIdx, SuperblockProbeOutcome,
    ascii_upper_trigram_mask_64, ascii_upper_trigram_mask_256, insert_range_non_run,
};
use pvault_core::types::SeqId;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::num::NonZeroU32;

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
    let Some(end_underscore) = max_start.checked_add(underscore_pos) else {
        return false;
    };
    let Some(search_slice) = haystack.get(underscore_pos..=end_underscore) else {
        return false;
    };
    for start in memchr::memchr_iter(b'_', search_slice) {
        if haystack[start..start + needle.len()].eq_ignore_ascii_case(needle) {
            return true;
        }
    }
    false
}

#[inline]
fn contains_upper_needle(haystack: &[u8], needle_upper: &[u8]) -> bool {
    let n = needle_upper.len();
    if n == 0 {
        return true;
    }
    let Some(max_start) = haystack.len().checked_sub(n) else {
        return false;
    };
    let first_u = needle_upper[0];
    let first_l = first_u.to_ascii_lowercase();
    if n == 1 {
        return memchr::memchr2(first_u, first_l, haystack).is_some();
    }
    let last_u = needle_upper[n - 1];
    let last_l = last_u.to_ascii_lowercase();
    let mid_needle = &needle_upper[1..n - 1];
    let search_head = &haystack[..=max_start];
    let mut i = 0usize;
    while let Some(rel) = memchr::memchr2(first_u, first_l, &search_head[i..]) {
        let pos = i + rel;
        let b_last = haystack[pos + n - 1];
        if (b_last == last_u || b_last == last_l)
            && haystack[pos + 1..pos + n - 1].eq_ignore_ascii_case(mid_needle)
        {
            return true;
        }
        i = pos + 1;
    }
    false
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ContainsIsolationMode {
    BoundarySpanning,
    IsolatedSingleToken,
    IsolatedMultiToken,
}

impl ContainsIsolationMode {
    #[inline]
    fn classify(needle_upper: &[u8]) -> Self {
        let (Some(&first), Some(&last)) = (needle_upper.first(), needle_upper.last()) else {
            return Self::BoundarySpanning;
        };
        if first.is_ascii_whitespace() || last.is_ascii_whitespace() || first.is_ascii_digit() {
            return Self::BoundarySpanning;
        }
        if needle_upper
            .iter()
            .any(|&b| b == b'=' || (1..=4).contains(&b))
        {
            return Self::BoundarySpanning;
        }
        let mut has_whitespace = false;
        for tok in needle_upper.split(u8::is_ascii_whitespace) {
            if tok.is_empty() {
                has_whitespace = true;
                continue;
            }
            if tok.len() < needle_upper.len() {
                has_whitespace = true;
            }
            if tok.iter().all(u8::is_ascii_digit)
                || tok == b"N"
                || (tok.len() <= b"TAXID".len() && b"TAXID".windows(tok.len()).any(|w| w == tok))
                || (tok.len() <= b"REPID".len() && b"REPID".windows(tok.len()).any(|w| w == tok))
            {
                return Self::BoundarySpanning;
            }
        }
        if has_whitespace {
            Self::IsolatedMultiToken
        } else {
            Self::IsolatedSingleToken
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum DescriptionScanKind {
    Contains {
        needle_upper: Vec<u8>,
        acc_bloom64: u64,
        mode: ContainsIsolationMode,
    },
    Prefix {
        prefix_upper: Vec<u8>,
    },
    Exact {
        pattern_upper: Vec<u8>,
    },
    InSet {
        values_upper: Vec<Vec<u8>>,
    },
}

/// Compiled single-term description predicate for zero-allocation `HeaderPage` scanning
/// (`INV-DESC-COMPONENT-ISOLATED-ZERO-COPY`, `INV-DESC-LAZY-REPID-NO-GATHER`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DescriptionScanTerm {
    kind: DescriptionScanKind,
    negated: bool,
}

impl DescriptionScanTerm {
    /// Constructs a case-insensitive substring (`description ~= needle` / `description !~= needle`) term.
    #[inline]
    #[must_use]
    pub fn contains(needle: &str, negated: bool) -> Self {
        let needle_upper: Vec<u8> = needle.bytes().map(|b| b.to_ascii_uppercase()).collect();
        let acc_bloom64 = ascii_upper_trigram_mask_64(&needle_upper);
        let mode = ContainsIsolationMode::classify(&needle_upper);
        Self {
            kind: DescriptionScanKind::Contains {
                needle_upper,
                acc_bloom64,
                mode,
            },
            negated,
        }
    }

    /// Constructs a case-insensitive prefix (`description ^= prefix` / `description !^= prefix`) term.
    #[inline]
    #[must_use]
    pub fn prefix(prefix: &str, negated: bool) -> Self {
        let prefix_upper = prefix.bytes().map(|b| b.to_ascii_uppercase()).collect();
        Self {
            kind: DescriptionScanKind::Prefix { prefix_upper },
            negated,
        }
    }

    /// Constructs a case-insensitive exact (`description = pattern` / `description != pattern`) term.
    #[inline]
    #[must_use]
    pub fn exact(pattern: &str, negated: bool) -> Self {
        let pattern_upper = pattern.bytes().map(|b| b.to_ascii_uppercase()).collect();
        Self {
            kind: DescriptionScanKind::Exact { pattern_upper },
            negated,
        }
    }

    /// Constructs a case-insensitive discrete set (`description IN (...)` / `description NOT IN (...)`) term.
    #[inline]
    #[must_use]
    pub fn in_set(values: &[String], negated: bool) -> Self {
        let values_upper = values
            .iter()
            .map(|v| v.bytes().map(|b| b.to_ascii_uppercase()).collect())
            .collect();
        Self {
            kind: DescriptionScanKind::InSet { values_upper },
            negated,
        }
    }

    #[inline]
    fn matches_empty(&self) -> bool {
        let raw = match &self.kind {
            DescriptionScanKind::Contains { needle_upper, .. } => needle_upper.is_empty(),
            DescriptionScanKind::Prefix { prefix_upper } => prefix_upper.is_empty(),
            DescriptionScanKind::Exact { pattern_upper } => pattern_upper.is_empty(),
            DescriptionScanKind::InSet { values_upper } => values_upper.iter().any(Vec::is_empty),
        };
        if self.negated { !raw } else { raw }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct SlotSentinels(u8);

impl SlotSentinels {
    const HAS_TAX: u8 = 1 << 0;
    const REP_EXACT: u8 = 1 << 1;
    const REP_STRIPPED: u8 = 1 << 2;
    const NON_TERMINAL_REP: u8 = 1 << 3;

    #[inline]
    fn scan(desc_slice: &[u8]) -> Self {
        if let [.., b_penult, b_last] = desc_slice
            && (*b_penult == TAX_N1_ORGANISM_SENTINEL_BYTE
                || *b_penult == TAX_ORGANISM_SENTINEL_BYTE)
            && (*b_last == REP_ID_EXACT_SENTINEL_BYTE || *b_last == REP_ID_STRIPPED_SENTINEL_BYTE)
        {
            let rep_bit = if *b_last == REP_ID_EXACT_SENTINEL_BYTE {
                Self::REP_EXACT
            } else {
                Self::REP_STRIPPED
            };
            return Self(Self::HAS_TAX | rep_bit);
        }
        let mut bits = 0u8;
        if memchr::memchr2(
            TAX_ORGANISM_SENTINEL_BYTE,
            TAX_N1_ORGANISM_SENTINEL_BYTE,
            desc_slice,
        )
        .is_some()
        {
            bits |= Self::HAS_TAX;
        }
        if let Some(rep_idx) = memchr::memchr2(
            REP_ID_EXACT_SENTINEL_BYTE,
            REP_ID_STRIPPED_SENTINEL_BYTE,
            desc_slice,
        ) {
            if desc_slice[rep_idx] == REP_ID_EXACT_SENTINEL_BYTE {
                bits |= Self::REP_EXACT;
            } else {
                bits |= Self::REP_STRIPPED;
            }
            if rep_idx + 1 < desc_slice.len() {
                bits |= Self::NON_TERMINAL_REP;
            }
        }
        Self(bits)
    }

    #[inline]
    const fn has_any(self) -> bool {
        self.0 != 0
    }

    #[inline]
    const fn has_tax(self) -> bool {
        (self.0 & Self::HAS_TAX) != 0
    }

    #[inline]
    const fn has_rep(self) -> bool {
        (self.0 & (Self::REP_EXACT | Self::REP_STRIPPED)) != 0
    }

    #[inline]
    const fn is_rep_stripped(self) -> bool {
        (self.0 & Self::REP_STRIPPED) != 0
    }

    #[inline]
    const fn has_non_terminal_rep(self) -> bool {
        (self.0 & Self::NON_TERMINAL_REP) != 0
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct SurvivingHeaderPage {
    page_idx: usize,
    slot_mask: [u64; 2],
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct SurvivingAccBucket {
    bucket_idx: usize,
    slot_mask: [u64; 2],
}

impl SurvivingHeaderPage {
    #[inline]
    const fn full_mask_for_len(slot_count: usize) -> [u64; 2] {
        if slot_count >= 128 {
            [u64::MAX, u64::MAX]
        } else if slot_count > 64 {
            [u64::MAX, (1u64 << (slot_count - 64)) - 1]
        } else if slot_count == 64 {
            [u64::MAX, 0]
        } else if slot_count > 0 {
            [(1u64 << slot_count) - 1, 0]
        } else {
            [0, 0]
        }
    }

    #[inline]
    fn resolved_slot_mask(
        self,
        page_range: core::ops::Range<u32>,
        base_candidates: Option<&RoaringBitmap>,
    ) -> [u64; 2] {
        if self.slot_mask != [0, 0] {
            return self.slot_mask;
        }
        let Some(cands) = base_candidates else {
            return Self::full_mask_for_len((page_range.end - page_range.start) as usize);
        };
        let mut mask = [0u64; 2];
        for (slot, raw_id) in page_range.enumerate() {
            if cands.contains(raw_id) {
                mask[slot >> 6] |= 1u64 << (slot & 63);
            }
        }
        mask
    }
}

#[inline]
const fn max_slot_in_mask(slot_mask: [u64; 2]) -> usize {
    if slot_mask[1] != 0 {
        127 - (slot_mask[1].leading_zeros() as usize)
    } else if slot_mask[0] != 0 {
        63 - (slot_mask[0].leading_zeros() as usize)
    } else {
        0
    }
}

struct PageScanScratch {
    acc_buf: String,
    expanded_desc: String,
}

impl PageScanScratch {
    #[inline]
    fn new() -> Self {
        Self {
            acc_buf: String::with_capacity(32),
            expanded_desc: String::with_capacity(256),
        }
    }
}

struct SlotEvalState<'a> {
    seq_id: SeqId,
    raw_desc: &'a str,
    sentinels: Option<SlotSentinels>,
    org_resolved: Option<&'a [u8]>,
    resolved_flags: u8,
}

impl<'a> SlotEvalState<'a> {
    const FLAG_ACC_RESOLVED: u8 = 1 << 0;
    const FLAG_EXPANDED_RESOLVED: u8 = 1 << 1;
    const FLAG_ORG_RESOLVED: u8 = 1 << 2;

    #[inline]
    const fn new(seq_id: SeqId, raw_desc: &'a str) -> Self {
        Self {
            seq_id,
            raw_desc,
            sentinels: None,
            org_resolved: None,
            resolved_flags: 0,
        }
    }

    #[inline]
    fn sentinels(&mut self) -> SlotSentinels {
        *self
            .sentinels
            .get_or_insert_with(|| SlotSentinels::scan(self.raw_desc.as_bytes()))
    }

    #[inline]
    fn organism_bytes(&mut self, index: &'a MetadataIndex) -> Option<&'a [u8]> {
        if (self.resolved_flags & Self::FLAG_ORG_RESOLVED) == 0 {
            self.org_resolved = index.seq_tax_organism_bytes(self.seq_id);
            self.resolved_flags |= Self::FLAG_ORG_RESOLVED;
        }
        self.org_resolved
    }

    #[inline]
    fn expanded_description<'b>(
        &mut self,
        index: &MetadataIndex,
        scratch: &'b mut PageScanScratch,
    ) -> &'b str
    where
        'a: 'b,
    {
        let sents = self.sentinels();
        if !sents.has_any() {
            return self.raw_desc;
        }
        if (self.resolved_flags & Self::FLAG_EXPANDED_RESOLVED) == 0 {
            if sents.has_rep() && (self.resolved_flags & Self::FLAG_ACC_RESOLVED) == 0 {
                let _ = index.resolve_accession_into(self.seq_id, &mut scratch.acc_buf);
                self.resolved_flags |= Self::FLAG_ACC_RESOLVED;
            }
            let acc_str = if sents.has_rep() {
                scratch.acc_buf.as_str()
            } else {
                ""
            };
            let _ = index.expand_seq_description_into(
                self.seq_id,
                acc_str,
                self.raw_desc,
                &mut scratch.expanded_desc,
            );
            self.resolved_flags |= Self::FLAG_EXPANDED_RESOLVED;
        }
        scratch.expanded_desc.as_str()
    }

    #[inline]
    fn rep_id_contains_needle(
        &mut self,
        index: &MetadataIndex,
        acc_bloom64: u64,
        needle_upper: &[u8],
        acc_buf: &mut String,
    ) -> bool {
        let sents = self.sentinels();
        if !sents.has_rep() {
            return false;
        }
        if (self.resolved_flags & Self::FLAG_ACC_RESOLVED) == 0 {
            let Some((bucket_idx, target_slot)) =
                index.seq_to_acc_slot_entry(self.seq_id.get() as usize)
            else {
                return false;
            };
            if (index.bucket_trigram_bloom(bucket_idx) & acc_bloom64) != acc_bloom64 {
                return false;
            }
            let _ = index.resolve_accession_slot_into(bucket_idx, target_slot, acc_buf);
            self.resolved_flags |= Self::FLAG_ACC_RESOLVED;
        }
        let acc_str = acc_buf.as_str();
        let rep_val = if sents.is_rep_stripped() {
            acc_str
                .strip_prefix("UniRef100_")
                .or_else(|| acc_str.strip_prefix("UniRef90_"))
                .or_else(|| acc_str.strip_prefix("UniRef50_"))
                .unwrap_or(acc_str)
        } else {
            acc_str
        };
        contains_upper_needle(rep_val.as_bytes(), needle_upper)
    }

    #[inline]
    fn eval_term(
        &mut self,
        index: &'a MetadataIndex,
        term: &DescriptionScanTerm,
        scratch: &mut PageScanScratch,
    ) -> bool {
        let desc_slice = self.raw_desc.as_bytes();
        let raw_hit = match &term.kind {
            DescriptionScanKind::Contains {
                needle_upper,
                acc_bloom64,
                mode,
            } => {
                if needle_upper.is_empty() {
                    true
                } else if *mode == ContainsIsolationMode::BoundarySpanning {
                    let exp = self.expanded_description(index, scratch);
                    contains_upper_needle(exp.as_bytes(), needle_upper)
                } else if contains_upper_needle(desc_slice, needle_upper) {
                    true
                } else {
                    let sents = self.sentinels();
                    if !sents.has_any() {
                        false
                    } else if *mode == ContainsIsolationMode::IsolatedMultiToken
                        && sents.has_non_terminal_rep()
                    {
                        let exp = self.expanded_description(index, scratch);
                        contains_upper_needle(exp.as_bytes(), needle_upper)
                    } else {
                        let tax_hit = sents.has_tax()
                            && self
                                .organism_bytes(index)
                                .is_some_and(|org| contains_upper_needle(org, needle_upper));
                        tax_hit
                            || (*mode == ContainsIsolationMode::IsolatedSingleToken
                                && sents.has_rep()
                                && self.rep_id_contains_needle(
                                    index,
                                    *acc_bloom64,
                                    needle_upper,
                                    &mut scratch.acc_buf,
                                ))
                    }
                }
            }
            DescriptionScanKind::Prefix { prefix_upper } => {
                if prefix_upper.is_empty() {
                    true
                } else if desc_slice.len() >= prefix_upper.len()
                    && !desc_slice[..prefix_upper.len()]
                        .iter()
                        .any(|&b| b.wrapping_sub(1) < 4)
                {
                    starts_with_ascii_case_insensitive_bytes(desc_slice, prefix_upper)
                } else if !self.sentinels().has_any() {
                    false
                } else {
                    let exp = self.expanded_description(index, scratch);
                    starts_with_ascii_case_insensitive_bytes(exp.as_bytes(), prefix_upper)
                }
            }
            DescriptionScanKind::Exact { pattern_upper } => {
                if self.sentinels().has_any() {
                    let exp = self.expanded_description(index, scratch);
                    exp.as_bytes().eq_ignore_ascii_case(pattern_upper)
                } else {
                    desc_slice.eq_ignore_ascii_case(pattern_upper)
                }
            }
            DescriptionScanKind::InSet { values_upper } => {
                if self.sentinels().has_any() {
                    let exp = self.expanded_description(index, scratch);
                    values_upper
                        .iter()
                        .any(|v| exp.as_bytes().eq_ignore_ascii_case(v))
                } else {
                    values_upper
                        .iter()
                        .any(|v| desc_slice.eq_ignore_ascii_case(v))
                }
            }
        };
        if term.negated { !raw_hit } else { raw_hit }
    }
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

    #[inline]
    pub(super) fn bucket_first_acc_cmp(
        &self,
        bucket_idx: usize,
        target: &str,
    ) -> Option<std::cmp::Ordering> {
        let raw_bucket = self.raw_bucket_slice(bucket_idx)?;
        let slot0 = RawAccessionSlotRef::decode_slot0(raw_bucket, self.use_u24_seq_id())?;
        let raw_all = &self.data.raw_bytes[..];
        Some(slot0.cmp_full_accession(|idx| self.data.acc.species_dict.get(raw_all, idx), target))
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
        Some(slot0.cmp_stem_with_species(
            |idx| self.data.acc.species_dict.get(raw_all, idx),
            target_stem,
        ))
    }

    /// Visits up to `max_entries` inside `bucket_idx`, calling `visitor(slot_idx, stem_bytes, raw_slot)`
    /// without formatting strings or looking up `species_dict` on skipped slots.
    #[inline]
    pub(crate) fn scan_bucket_raw<F>(&self, bucket_idx: usize, max_entries: usize, mut visitor: F)
    where
        F: FnMut(usize, &[u8], RawDecodedSlot) -> bool,
    {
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
                        .header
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
            .unwrap_or_else(|| TlsAccBucketScratch {
                inst_id: 0,
                bucket_idx: usize::MAX,
                decompressed: Vec::with_capacity(4096),
                stem_buf: Vec::with_capacity(64),
            });
        let mut cur0 = 0usize;
        let cont0 = if (slot_mask[0] & 1) != 0 {
            decode_raw_accession_slot(raw_bucket, &mut cur0, use_u24, &mut scratch.stem_buf)
                .is_some_and(|slot0| visitor(0, &scratch.stem_buf, slot0))
        } else {
            skip_raw_accession_slot(raw_bucket, &mut cur0, use_u24, &mut scratch.stem_buf)
        };
        if cont0 && max_entries > 1 && cur0 < raw_bucket.len() {
            let inst_id = self.data.instance_id;
            let cache_ok =
                if inst_id == 0 || scratch.inst_id != inst_id || scratch.bucket_idx != bucket_idx {
                    scratch.inst_id = 0;
                    if self
                        .data
                        .header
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
        let mut bm = RoaringBitmap::new();
        let mut batch = Vec::new();
        let upper = trimmed.to_ascii_uppercase();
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
            if (pipe.has_sp_pipe || pipe.has_tr_pipe) && upper.len() >= 2 {
                let needle = format!("|{upper}");
                bm |= self.scan_accession_contains_with_candidates(&needle, candidates);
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
        let prefix_bytes = exact_prefix.as_bytes();
        let raw_all = &self.data.raw_bytes[..];
        let sp_lookup = |idx: usize| self.data.acc.species_dict.get(raw_all, idx);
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
                            batch.push(raw_slot.seq_id_raw);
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
                            batch.push(raw_slot.seq_id_raw);
                        }
                        true
                    } else {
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
        self.try_scan_accession_contains_with_candidates_and_max_buckets(
            needle,
            candidates,
            usize::MAX,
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
            Self::enforce_accession_scan_bucket_budget(surviving.len(), max_buckets)?;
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
        Self::enforce_accession_scan_bucket_budget(surviving_buckets.len(), max_buckets)?;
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

    /// Case-insensitive substring scan (`description ~= needle`) over 128-sequence `HeaderPage`s,
    /// pruned by the per-page 256-bit dual-hash ASCII trigram Bloom filter (`RM-100`, `INV-HEADER-PAGE-TRIGRAM-BLOOM`).
    pub fn scan_description_contains(&self, needle: &str) -> anyhow::Result<RoaringBitmap> {
        let required_bloom = ascii_upper_trigram_mask_256(needle.as_bytes());
        self.scan_description_with_candidates(
            required_bloom,
            None,
            &[DescriptionScanTerm::contains(needle, false)],
        )
    }

    /// Two-stage candidate- and Bloom-pruned description scan over 128-sequence `HeaderPage`s (`RM-100`,
    /// `INV-DESC-PAGE-CAND-PRUNE`, `INV-DESC-SLOT-CAND-MASK`, `INV-DESC-COMPONENT-ISOLATED-ZERO-COPY`,
    /// `INV-DESC-LAZY-REPID-NO-GATHER`, `INV-DESC-SCAN-PAGE-BUDGET`).
    pub fn scan_description_with_candidates(
        &self,
        required_bloom: HeaderPageTrigramBloom256,
        base_candidates: Option<&RoaringBitmap>,
        terms: &[DescriptionScanTerm],
    ) -> anyhow::Result<RoaringBitmap> {
        let max_pages = crate::config::PvaultResourceConfig::global()
            .query
            .max_description_scan_pages
            .get()
            .get();
        self.scan_description_with_candidates_and_max_pages(
            required_bloom,
            base_candidates,
            terms,
            max_pages,
        )
    }

    /// Two-stage candidate- and Bloom-pruned description scan with an explicit `max_pages` decompression ceiling
    /// (`INV-DESC-SCAN-PAGE-BUDGET`).
    pub fn scan_description_with_candidates_and_max_pages(
        &self,
        required_bloom: HeaderPageTrigramBloom256,
        base_candidates: Option<&RoaringBitmap>,
        terms: &[DescriptionScanTerm],
        max_pages: usize,
    ) -> anyhow::Result<RoaringBitmap> {
        if base_candidates.is_some_and(RoaringBitmap::is_empty) {
            return Ok(RoaringBitmap::new());
        }
        let num_seqs = self.num_seqs();
        if num_seqs == 0 {
            return Ok(RoaringBitmap::new());
        }
        let n_pages = self.header_page_count();
        if n_pages == 0 {
            if required_bloom.is_zero() && terms.iter().all(DescriptionScanTerm::matches_empty) {
                if let Some(c) = base_candidates {
                    return Ok(c.clone());
                }
                let mut all = RoaringBitmap::new();
                insert_range_non_run(&mut all, 0, num_seqs);
                return Ok(all);
            }
            return Ok(RoaringBitmap::new());
        }
        let surviving_pages = self.collect_surviving_header_pages(
            n_pages,
            required_bloom,
            base_candidates,
            max_pages,
        )?;
        if surviving_pages.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        if surviving_pages.len() < 32 {
            let ids = self.scan_header_page_slice(
                &surviving_pages,
                required_bloom,
                base_candidates,
                terms,
            )?;
            return Ok(RoaringBitmap::from_sorted_iter(ids).unwrap_or_default());
        }
        let chunk_vecs: Vec<Vec<u32>> = surviving_pages
            .par_chunks(64)
            .map(|chunk| self.scan_header_page_slice(chunk, required_bloom, base_candidates, terms))
            .collect::<anyhow::Result<Vec<Vec<u32>>>>()?;
        Ok(RoaringBitmap::from_sorted_iter(chunk_vecs.into_iter().flatten()).unwrap_or_default())
    }

    fn collect_surviving_header_pages(
        &self,
        n_pages: usize,
        required_bloom: HeaderPageTrigramBloom256,
        base_candidates: Option<&RoaringBitmap>,
        max_pages: usize,
    ) -> anyhow::Result<Vec<SurvivingHeaderPage>> {
        if let Some(cands) = base_candidates {
            if cands.len() <= (n_pages as u64) / 4 {
                return self.collect_sparse_surviving_header_pages(
                    cands,
                    n_pages,
                    required_bloom,
                    max_pages,
                );
            }
            return self.collect_dense_surviving_header_pages(
                Some(cands),
                n_pages,
                required_bloom,
                max_pages,
            );
        }
        self.collect_dense_surviving_header_pages(None, n_pages, required_bloom, max_pages)
    }

    fn collect_sparse_surviving_header_pages(
        &self,
        cands: &RoaringBitmap,
        n_pages: usize,
        required_bloom: HeaderPageTrigramBloom256,
        max_pages: usize,
    ) -> anyhow::Result<Vec<SurvivingHeaderPage>> {
        let num_seqs = self.num_seqs();
        let mut surviving_pages = Vec::new();
        let mut total_surviving_pages = 0usize;
        let mut current_page_idx = usize::MAX;
        let mut current_passes_bloom = false;
        for raw_id in cands {
            if raw_id >= num_seqs {
                break;
            }
            let page_idx = (raw_id as usize) / Self::SEQS_PER_HEADER_PAGE;
            if page_idx >= n_pages {
                break;
            }
            let slot = (raw_id as usize) % Self::SEQS_PER_HEADER_PAGE;
            if page_idx != current_page_idx {
                current_page_idx = page_idx;
                current_passes_bloom = self
                    .page_trigram_bloom(page_idx)
                    .contains_mask(required_bloom);
                if current_passes_bloom {
                    total_surviving_pages += 1;
                    if surviving_pages.len() < max_pages {
                        let mut slot_mask = [0u64; 2];
                        slot_mask[slot >> 6] |= 1u64 << (slot & 63);
                        surviving_pages.push(SurvivingHeaderPage {
                            page_idx,
                            slot_mask,
                        });
                    }
                }
            } else if current_passes_bloom
                && total_surviving_pages <= max_pages
                && let Some(last) = surviving_pages.last_mut()
            {
                last.slot_mask[slot >> 6] |= 1u64 << (slot & 63);
            }
        }
        Self::enforce_description_scan_page_budget(total_surviving_pages, max_pages)?;
        Ok(surviving_pages)
    }

    fn collect_dense_surviving_header_pages(
        &self,
        cands_opt: Option<&RoaringBitmap>,
        n_pages: usize,
        required_bloom: HeaderPageTrigramBloom256,
        max_pages: usize,
    ) -> anyhow::Result<Vec<SurvivingHeaderPage>> {
        let num_seqs = self.num_seqs();
        let seqs_per_page_u32 = u32::try_from(Self::SEQS_PER_HEADER_PAGE)?;
        let (first_page, last_page) = if let Some(cands) = cands_opt {
            let (Some(min_id), Some(max_id)) = (cands.min(), cands.max()) else {
                return Ok(Vec::new());
            };
            if min_id >= num_seqs {
                return Ok(Vec::new());
            }
            let first = (min_id as usize) / Self::SEQS_PER_HEADER_PAGE;
            let last =
                ((max_id.min(num_seqs - 1) as usize) / Self::SEQS_PER_HEADER_PAGE).min(n_pages - 1);
            (first, last)
        } else {
            (0, n_pages.saturating_sub(1))
        };
        let mut surviving_pages = Vec::new();
        let mut total_surviving_pages = 0usize;
        for page_idx in first_page..=last_page {
            let Ok(page_start) = u32::try_from(page_idx * Self::SEQS_PER_HEADER_PAGE) else {
                break;
            };
            if page_start >= num_seqs {
                break;
            }
            if !self
                .page_trigram_bloom(page_idx)
                .contains_mask(required_bloom)
            {
                continue;
            }
            let page_end = page_start.saturating_add(seqs_per_page_u32).min(num_seqs);
            let page_len = (page_end - page_start) as usize;
            let slot_mask = if let Some(cands) = cands_opt {
                let card = cands.range_cardinality(page_start..page_end);
                if card == 0 {
                    continue;
                }
                if card == u64::from(page_end - page_start) {
                    SurvivingHeaderPage::full_mask_for_len(page_len)
                } else {
                    [0, 0]
                }
            } else {
                SurvivingHeaderPage::full_mask_for_len(page_len)
            };
            total_surviving_pages += 1;
            if surviving_pages.len() < max_pages {
                surviving_pages.push(SurvivingHeaderPage {
                    page_idx,
                    slot_mask,
                });
            }
        }
        Self::enforce_description_scan_page_budget(total_surviving_pages, max_pages)?;
        Ok(surviving_pages)
    }

    #[inline]
    fn enforce_description_scan_page_budget(
        total_surviving_pages: usize,
        max_pages: usize,
    ) -> anyhow::Result<()> {
        let effective_pages =
            crate::config::QueryBudgetScope::accumulate_description_pages(total_surviving_pages);
        if effective_pages <= max_pages {
            return Ok(());
        }
        let approx_seqs = effective_pages.saturating_mul(Self::SEQS_PER_HEADER_PAGE);
        anyhow::bail!(
            "Description scan requires decompressing {effective_pages} header pages (up to {approx_seqs} sequences), exceeding the interactive description scan budget (max {max_pages} header pages); narrow the query with selective indexed filters (tax_id, clade, family, gene, reviewed, has_3d, is_centroid, len, or 1D biophysics)"
        )
    }

    #[inline]
    fn enforce_accession_scan_bucket_budget(
        total_surviving_buckets: usize,
        max_buckets: usize,
    ) -> anyhow::Result<()> {
        if max_buckets == usize::MAX {
            return Ok(());
        }
        let effective_buckets =
            crate::config::QueryBudgetScope::accumulate_accession_buckets(total_surviving_buckets);
        if effective_buckets <= max_buckets {
            return Ok(());
        }
        let approx_seqs = effective_buckets.saturating_mul(ACC_BUCKET_SIZE);
        anyhow::bail!(
            "Accession substring scan requires decompressing {effective_buckets} accession buckets (up to {approx_seqs} sequences), exceeding the interactive accession scan budget (max {max_buckets} buckets); use exact 'accession = ...' or prefix 'accession ^= ...', or narrow the query with selective indexed filters (tax_id, clade, family, gene, reviewed, has_3d, is_centroid, len, or 1D biophysics)"
        )
    }

    /// Minimum number of strictly consecutive, byte-adjacent `HeaderPage`s required before issuing
    /// an asynchronous `MADV_WILLNEED` readahead syscall (`INV-DESC-CHUNK-PREFETCH-EXACT`).
    /// Prevents `mm->mmap_lock` contention across Rayon workers on sparse 1-page (`~1.8 KiB`) hits
    /// that fit inside a single 4 KiB OS page fault.
    const MIN_CONSECUTIVE_PREFETCH_PAGES: usize = 4;

    /// Iterates coalesced `.pvpack` byte spans `(start_offset, byte_len)` across `pages`, merging
    /// surviving pages into one `MADV_WILLNEED` span **if and only if** both:
    /// 1. `next.page_idx == prev.page_idx + 1` (strictly consecutive `HeaderPage` indices),
    /// 2. `next_pack_off == prev_pack_end` (strictly byte-adjacent in `.pvpack` with zero interleaved MSA delta bytes), and
    /// 3. the run contains at least `MIN_CONSECUTIVE_PREFETCH_PAGES` (`4`) consecutive pages
    ///    (`INV-DESC-CHUNK-PREFETCH-EXACT`).
    fn for_each_consecutive_pvpack_prefetch_span<F>(&self, pages: &[SurvivingHeaderPage], mut f: F)
    where
        F: FnMut(usize, usize),
    {
        let mut active_run: Option<(usize, usize, usize, usize)> = None;
        for &page in pages {
            let Some((pack_off, comp_len)) = self.page_external_pack_span(page.page_idx) else {
                continue;
            };
            if comp_len == 0 {
                continue;
            }
            let Some(pack_end) = pack_off.checked_add(comp_len) else {
                continue;
            };
            if let Some((last_page_idx, run_start, run_end, run_pages)) = active_run {
                if page.page_idx == last_page_idx + 1 && pack_off == run_end {
                    active_run = Some((page.page_idx, run_start, pack_end, run_pages + 1));
                } else {
                    if run_pages >= Self::MIN_CONSECUTIVE_PREFETCH_PAGES {
                        f(run_start, run_end - run_start);
                    }
                    active_run = Some((page.page_idx, pack_off, pack_end, 1));
                }
            } else {
                active_run = Some((page.page_idx, pack_off, pack_end, 1));
            }
        }
        if let Some((_, run_start, run_end, run_pages)) = active_run
            && run_pages >= Self::MIN_CONSECUTIVE_PREFETCH_PAGES
        {
            f(run_start, run_end - run_start);
        }
    }

    #[inline]
    fn prefetch_surviving_header_page_chunk(&self, pages: &[SurvivingHeaderPage]) {
        if pages.len() <= 1
            || !self.data.pages.arena_span.is_empty()
            || !self.data.cold_payload_source.has_mmap()
        {
            return;
        }
        self.for_each_consecutive_pvpack_prefetch_span(pages, |off, len| {
            self.data
                .cold_payload_source
                .advise_willneed_range(off, len);
        });
    }

    fn scan_header_page_slice(
        &self,
        pages: &[SurvivingHeaderPage],
        required_bloom: HeaderPageTrigramBloom256,
        base_candidates: Option<&RoaringBitmap>,
        terms: &[DescriptionScanTerm],
    ) -> anyhow::Result<Vec<u32>> {
        self.prefetch_surviving_header_page_chunk(pages);
        let num_seqs = self.num_seqs();
        let seqs_per_page_u32 = u32::try_from(Self::SEQS_PER_HEADER_PAGE)?;
        let mut matched = Vec::new();
        let mut page_buf = Vec::with_capacity(8192);
        let mut scratch = PageScanScratch::new();
        for &page in pages {
            let page_start = u32::try_from(page.page_idx * Self::SEQS_PER_HEADER_PAGE)?;
            if page_start >= num_seqs {
                break;
            }
            let page_end = page_start.saturating_add(seqs_per_page_u32).min(num_seqs);
            let slot_mask = page.resolved_slot_mask(page_start..page_end, base_candidates);
            if slot_mask == [0, 0] {
                continue;
            }
            if !self.decompress_header_page_into(page.page_idx, &mut page_buf)? {
                if required_bloom.is_zero() && terms.iter().all(DescriptionScanTerm::matches_empty)
                {
                    for (slot, raw_id) in (page_start..page_end).enumerate() {
                        if (slot_mask[slot >> 6] & (1u64 << (slot & 63))) != 0 {
                            matched.push(raw_id);
                        }
                    }
                }
                continue;
            }
            self.scan_decompressed_header_page(
                &page_buf,
                page_start..page_end,
                slot_mask,
                terms,
                &mut scratch,
                &mut matched,
            )?;
        }
        Ok(matched)
    }

    fn scan_decompressed_header_page(
        &self,
        page_bytes: &[u8],
        page_range: core::ops::Range<u32>,
        slot_mask: [u64; 2],
        terms: &[DescriptionScanTerm],
        scratch: &mut PageScanScratch,
        matched: &mut Vec<u32>,
    ) -> anyhow::Result<()> {
        let max_slot = max_slot_in_mask(slot_mask);
        let mut cur = 0usize;
        for (slot, raw_id) in page_range.enumerate() {
            if slot > max_slot {
                break;
            }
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
            if (slot_mask[slot >> 6] & (1u64 << (slot & 63))) == 0 {
                continue;
            }
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            if desc_slice.is_empty() {
                if terms.iter().all(DescriptionScanTerm::matches_empty) {
                    matched.push(raw_id);
                }
                continue;
            }
            let raw_desc_str = simdutf8::basic::from_utf8(desc_slice)?;
            let mut slot_state = SlotEvalState::new(seq_id, raw_desc_str);
            if terms
                .iter()
                .all(|term| slot_state.eval_term(self, term, scratch))
            {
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

    fn build_description_scan_test_fixture() -> anyhow::Result<(MetadataIndex, Vec<String>)> {
        use pvault_core::types::TaxId;

        let records = [
            (
                "UniRef100_P00533",
                "Epidermal growth factor receptor kinase n=1 Tax=Homo sapiens TaxID=9606 RepID=P00533",
                TaxId::new(9606),
            ),
            (
                "A0A012_ECOLI",
                "Serine/threonine-protein kinase transferase n=1 Tax=Escherichia coli TaxID=562 RepID=A0A012_ECOLI",
                TaxId::new(562),
            ),
            (
                "UniRef90_Q9Y6K9",
                "Chaperone protein DnaK Tax=Homo sapiens TaxID=9606 RepID=Q9Y6K9 fragment",
                TaxId::new(9606),
            ),
            (
                "B2B002_YEAST",
                "Hypothetical protein uncharacterized n=1 Tax=Saccharomyces cerevisiae TaxID=4932 RepID=B2B002_YEAST",
                TaxId::new(4932),
            ),
            (
                "RAW_NO_SENTINEL",
                "Plain description without taxonomy or repid tags",
                None,
            ),
            ("EMPTY_DESC_SEQ", "", TaxId::new(9606)),
        ];

        let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        let mut expected_descs = Vec::new();
        for round in 0..50u32 {
            for (acc, desc, tid) in &records {
                let unique_acc = if round == 0 {
                    (*acc).to_string()
                } else {
                    format!("{acc}_{round}")
                };
                let unique_desc = if round == 0 || desc.is_empty() {
                    (*desc).to_string()
                } else {
                    desc.replace(*acc, &unique_acc)
                };
                builder.push_sequence(&unique_acc, &unique_desc, *tid, None, 120)?;
                expected_descs.push(unique_desc);
            }
        }
        let raw_bytes = Bytes::from(builder.finish(CsrStringSpool::new())?);
        let idx = MetadataIndex::from_owned_bytes(raw_bytes)?;
        Ok((idx, expected_descs))
    }

    #[test]
    fn test_scan_description_component_isolated_and_boundary_equivalence() -> anyhow::Result<()> {
        let (idx, expected_descs) = build_description_scan_test_fixture()?;

        for (raw_id, exp_desc) in expected_descs.iter().enumerate() {
            let sid = SeqId::new(u32::try_from(raw_id)?).expect("valid SeqId");
            assert_eq!(idx.get_description(sid)?, *exp_desc);
        }

        let mut sparse_cands = RoaringBitmap::new();
        for id in [0u32, 1, 2, 3, 4, 5, 129, 130, 260] {
            sparse_cands.insert(id);
        }
        let mut dense_cands = RoaringBitmap::new();
        for id in 0..u32::try_from(expected_descs.len())? {
            if id % 2 == 0 {
                dense_cands.insert(id);
            }
        }

        let needles = [
            "kinase",
            "transferase",
            "hypothetical protein",
            "Homo sapiens",
            "Escherichia",
            "P00533",
            "Q9Y6K9",
            "A0A012_ECOLI",
            "Tax=Homo",
            "TaxID=9606",
            "9606",
            "RepID=P00533",
            "RepID=Q9Y6K9",
            "Q9Y6K9 fragment",
            "n=1",
            "n=1 Tax=Escherichia",
            "nonexistent_xyz",
        ];

        for needle in needles {
            let bloom = ascii_upper_trigram_mask_256(needle.as_bytes());
            let needle_upper = needle.to_ascii_uppercase();
            let mut expected_pos = RoaringBitmap::new();
            let mut expected_neg = RoaringBitmap::new();
            for (raw_id, d) in expected_descs.iter().enumerate() {
                let id_u32 = u32::try_from(raw_id)?;
                if d.to_ascii_uppercase().contains(&needle_upper) {
                    expected_pos.insert(id_u32);
                } else {
                    expected_neg.insert(id_u32);
                }
            }

            let pos_terms = [DescriptionScanTerm::contains(needle, false)];
            let neg_terms = [DescriptionScanTerm::contains(needle, true)];

            assert_eq!(
                idx.scan_description_with_candidates(bloom, None, &pos_terms)?,
                expected_pos,
                "pos mismatch for '{needle}'"
            );
            assert_eq!(
                idx.scan_description_with_candidates(bloom, Some(&sparse_cands), &pos_terms)?,
                &expected_pos & &sparse_cands,
                "sparse pos mismatch for '{needle}'"
            );
            assert_eq!(
                idx.scan_description_with_candidates(bloom, Some(&dense_cands), &pos_terms)?,
                &expected_pos & &dense_cands,
                "dense pos mismatch for '{needle}'"
            );
            assert_eq!(
                idx.scan_description_with_candidates(
                    HeaderPageTrigramBloom256::ZERO,
                    Some(&sparse_cands),
                    &neg_terms
                )?,
                &expected_neg & &sparse_cands,
                "sparse neg mismatch for '{needle}'"
            );
        }

        let fused_terms = [
            DescriptionScanTerm::contains("kinase", false),
            DescriptionScanTerm::contains("transferase", false),
        ];
        let mut fused_bloom = ascii_upper_trigram_mask_256(b"kinase");
        fused_bloom.union_with(ascii_upper_trigram_mask_256(b"transferase"));
        let fused_actual =
            idx.scan_description_with_candidates(fused_bloom, Some(&dense_cands), &fused_terms)?;
        let mut fused_expected = RoaringBitmap::new();
        for (raw_id, d) in expected_descs.iter().enumerate() {
            let id_u32 = u32::try_from(raw_id)?;
            let du = d.to_ascii_uppercase();
            if dense_cands.contains(id_u32) && du.contains("KINASE") && du.contains("TRANSFERASE") {
                fused_expected.insert(id_u32);
            }
        }
        assert_eq!(fused_actual, fused_expected);

        Ok(())
    }

    #[test]
    fn test_consecutive_pvpack_prefetch_spans_coalesce_adjacent_and_split_on_gaps()
    -> anyhow::Result<()> {
        use crate::spool::ColdPackSink;

        let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        let mut pack = ColdPackSink::new();
        for seq_idx in 0..(128 * 11) {
            let acc = format!("SEQ_{seq_idx:04}");
            let desc = format!("Protein description {seq_idx}");
            builder.push_sequence_with_pack(&acc, &desc, None, None, 100, Some(&pack))?;
        }
        let mut raw_meta = Vec::new();
        builder.write_into_with_pack(CsrStringSpool::new(), Some(&mut pack), &mut raw_meta)?;
        let idx = MetadataIndex::from_owned_bytes(Bytes::from(raw_meta))?;
        assert_eq!(idx.header_page_count(), 11);

        let full_mask = [u64::MAX; 2];
        // Pages [0, 1, 2, 3] form a 4-page consecutive run; page 4 is skipped; page 5 is an isolated
        // 1-page hit (skipped to avoid mmap_lock contention); page 6 is skipped; pages [7, 8, 9, 10] form a second 4-page run.
        let surviving = [0usize, 1, 2, 3, 5, 7, 8, 9, 10].map(|page_idx| SurvivingHeaderPage {
            page_idx,
            slot_mask: full_mask,
        });

        let mut spans = Vec::new();
        idx.for_each_consecutive_pvpack_prefetch_span(&surviving, |off, len| {
            spans.push((off, len));
        });

        let (off0, len0) = idx.page_external_pack_span(0).expect("page 0");
        let (_, len1) = idx.page_external_pack_span(1).expect("page 1");
        let (_, len2) = idx.page_external_pack_span(2).expect("page 2");
        let (_, len3) = idx.page_external_pack_span(3).expect("page 3");
        let (off7, len7) = idx.page_external_pack_span(7).expect("page 7");
        let (_, len8) = idx.page_external_pack_span(8).expect("page 8");
        let (_, len9) = idx.page_external_pack_span(9).expect("page 9");
        let (_, len10) = idx.page_external_pack_span(10).expect("page 10");

        // Must emit the two 4-page runs ([0..=3] and [7..=10]), omitting isolated singleton page 5
        // and never bridging across skipped pages 4 or 6!
        assert_eq!(
            spans,
            vec![
                (off0, len0 + len1 + len2 + len3),
                (off7, len7 + len8 + len9 + len10)
            ]
        );
        Ok(())
    }

    #[test]
    fn test_multi_bucket_accession_sparse_candidates_and_description_page_budget()
    -> anyhow::Result<()> {
        // 1. Build a 600-sequence metadata index spanning 5 128-slot accession buckets (`ACC_BUCKET_SIZE = 128`)
        //    and 5 128-sequence header pages, exercising both words (`0..63` and `64..127`) of `slot_mask: [u64; 2]`.
        let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        let mut all_accs = Vec::with_capacity(600);
        for i in 0..600u32 {
            let acc = if i % 3 == 0 {
                format!("UniRef100_P{i:05}_HUMAN")
            } else if i % 3 == 1 {
                format!("A0A{i:05}_ECOLI/1-120")
            } else {
                format!("Q9Y{i:05}_MOUSE")
            };
            let desc = format!("Kinase test protein {i}");
            builder.push_sequence(&acc, &desc, None, None, 120)?;
            all_accs.push(acc);
        }
        let raw_bytes = Bytes::from(builder.finish(CsrStringSpool::new())?);
        let idx = MetadataIndex::from_owned_bytes(raw_bytes)?;
        assert_eq!(idx.bucket_count(), 5);
        assert_eq!(idx.header_page_count(), 5);

        // Sparse candidate set (`len == 1` <= `5 / 4`, exercising `collect_sparse_surviving_acc_buckets`)
        // plus a 9-bucket index (`1152` sequences) where `len <= 2` triggers sparse candidate-to-bucket pruning
        // across slots in both `0..63` and `64..127`.
        let mut builder9 = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        let mut accs9 = Vec::with_capacity(1152);
        for i in 0..1152u32 {
            let acc = format!("ACC_{i:04}_HUMAN");
            builder9.push_sequence(&acc, "Common kinase description", None, None, 100)?;
            accs9.push(acc);
        }
        let idx9 =
            MetadataIndex::from_owned_bytes(Bytes::from(builder9.finish(CsrStringSpool::new())?))?;
        assert_eq!(idx9.bucket_count(), 9);
        for &(a, b) in &[(5u32, 95u32), (70, 210), (127, 255), (0, 1151)] {
            let mut sparse2 = RoaringBitmap::new();
            sparse2.insert(a);
            sparse2.insert(b);
            let actual = idx9.scan_accession_contains_with_candidates("HUMAN", Some(&sparse2));
            assert_eq!(actual, sparse2, "sparse pair ({a}, {b}) must match both");
            let single_needle = format!("_{b:04}_");
            let single_hit =
                idx9.scan_accession_contains_with_candidates(&single_needle, Some(&sparse2));
            let mut expected_single = RoaringBitmap::new();
            expected_single.insert(b);
            assert_eq!(single_hit, expected_single);
        }

        // 2. Verify `scan_description_with_candidates_and_max_pages` enforces `max_pages` ceiling (`INV-DESC-SCAN-PAGE-BUDGET`).
        let terms = [DescriptionScanTerm::contains("kinase", false)];
        let bloom = ascii_upper_trigram_mask_256(b"kinase");
        let ok_exact =
            idx.scan_description_with_candidates_and_max_pages(bloom, None, &terms, 5)?;
        assert_eq!(ok_exact.len(), 600);

        let err_budget = idx
            .scan_description_with_candidates_and_max_pages(bloom, None, &terms, 4)
            .expect_err("5 surviving pages must exceed max_pages = 4");
        let msg = err_budget.to_string();
        assert!(
            msg.contains("decompressing 5 header pages") && msg.contains("max 4 header pages"),
            "unexpected budget error: {msg}"
        );
        Ok(())
    }

    #[test]
    fn test_wave2_accession_bucket_budget_medium_bitset_and_cumulative_scope() -> anyhow::Result<()>
    {
        use crate::config::QueryBudgetScope;

        // 9 buckets (1152 sequences):
        // - sparse threshold: `cands.len() <= 9 / 4 == 2`
        // - medium bitset threshold: `2 < cands.len() <= 1152 / 8 == 144`
        let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        for i in 0..1152u32 {
            let acc = format!("ACC_{i:04}_HUMAN");
            builder.push_sequence(&acc, "Common kinase description", None, None, 100)?;
        }
        let idx =
            MetadataIndex::from_owned_bytes(Bytes::from(builder.finish(CsrStringSpool::new())?))?;
        assert_eq!(idx.bucket_count(), 9);

        // 1. Medium-cardinality candidate set (`len == 20`, spanning 3 distinct buckets: 0, 4, 8)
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

        // Surviving buckets == 3 > max_buckets == 2 must fail fast (`INV-ACC-SCAN-BUCKET-BUDGET`)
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

        // 2. Cumulative per-query budget scope (`INV-QUERY-BUDGET-ACCUMULATOR`):
        // Two scans that each touch 3 buckets must fail on the second scan when `max_buckets = 5`.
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
        // After `_scope` drops, a fresh 3-bucket scan under `max_buckets = 5` succeeds again.
        let after_drop = idx.try_scan_accession_contains_with_candidates_and_max_buckets(
            "HUMAN",
            Some(&medium_cands),
            5,
        )?;
        assert_eq!(after_drop.len(), 20);
        Ok(())
    }
}
