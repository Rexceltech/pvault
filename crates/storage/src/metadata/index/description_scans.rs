//! `HeaderPage` Trigram-Bloom Description Scans, Component-Isolated Sentinel Evaluation &
//! Consecutive `.pvpack` Prefetching (`pvault_storage::metadata::index::description_scans`).

use super::MetadataIndex;
use super::scans::{
    contains_upper_needle, full_mask_for_len, max_slot_in_mask,
    starts_with_ascii_case_insensitive_bytes,
};
use crate::metadata::page_slot_codec::{
    REP_ID_EXACT_SENTINEL_BYTE, REP_ID_STRIPPED_SENTINEL_BYTE, TAX_N1_ORGANISM_SENTINEL_BYTE,
    TAX_ORGANISM_SENTINEL_BYTE,
};
use crate::metadata::{
    HeaderPageTrigramBloom256, ascii_upper_trigram_mask_64, ascii_upper_trigram_mask_256,
    insert_range_non_run,
};
use pvault_core::types::SeqId;
use rayon::prelude::*;
use roaring::RoaringBitmap;

/// Evaluation polarity for a [`DescriptionScanTerm`] predicate (`Positive` vs. `Negated`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanTermPolarity {
    Positive,
    Negated,
}

impl ScanTermPolarity {
    #[inline]
    #[must_use]
    pub const fn from_negated(negated: bool) -> Self {
        if negated {
            Self::Negated
        } else {
            Self::Positive
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_negated(self) -> bool {
        matches!(self, Self::Negated)
    }

    #[inline]
    #[must_use]
    pub const fn apply(self, raw_hit: bool) -> bool {
        if self.is_negated() { !raw_hit } else { raw_hit }
    }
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
    polarity: ScanTermPolarity,
}

impl DescriptionScanTerm {
    /// Returns the evaluation polarity (`Positive` or `Negated`) of this scan term.
    #[inline]
    #[must_use]
    pub const fn polarity(&self) -> ScanTermPolarity {
        self.polarity
    }

    /// Returns a copy of this scan term with the specified [`ScanTermPolarity`].
    #[inline]
    #[must_use]
    pub const fn with_polarity(mut self, polarity: ScanTermPolarity) -> Self {
        self.polarity = polarity;
        self
    }

    /// Constructs a polarity-explicit case-insensitive substring (`description ~= needle` / `description !~= needle`) term.
    #[inline]
    #[must_use]
    pub fn contains_with_polarity(needle: &str, polarity: ScanTermPolarity) -> Self {
        let needle_upper: Vec<u8> = needle.bytes().map(|b| b.to_ascii_uppercase()).collect();
        let acc_bloom64 = ascii_upper_trigram_mask_64(&needle_upper);
        let mode = ContainsIsolationMode::classify(&needle_upper);
        Self {
            kind: DescriptionScanKind::Contains {
                needle_upper,
                acc_bloom64,
                mode,
            },
            polarity,
        }
    }

    /// Constructs a polarity-explicit case-insensitive prefix (`description ^= prefix` / `description !^= prefix`) term.
    #[inline]
    #[must_use]
    pub fn prefix_with_polarity(prefix: &str, polarity: ScanTermPolarity) -> Self {
        let prefix_upper = prefix.bytes().map(|b| b.to_ascii_uppercase()).collect();
        Self {
            kind: DescriptionScanKind::Prefix { prefix_upper },
            polarity,
        }
    }

    /// Constructs a polarity-explicit case-insensitive exact (`description = pattern` / `description != pattern`) term.
    #[inline]
    #[must_use]
    pub fn exact_with_polarity(pattern: &str, polarity: ScanTermPolarity) -> Self {
        let pattern_upper = pattern.bytes().map(|b| b.to_ascii_uppercase()).collect();
        Self {
            kind: DescriptionScanKind::Exact { pattern_upper },
            polarity,
        }
    }

    /// Constructs a polarity-explicit case-insensitive discrete set (`description IN (...)` / `description NOT IN (...)`) term.
    #[inline]
    #[must_use]
    pub fn in_set_with_polarity<S: AsRef<str>>(values: &[S], polarity: ScanTermPolarity) -> Self {
        let values_upper = values
            .iter()
            .map(|v| v.as_ref().bytes().map(|b| b.to_ascii_uppercase()).collect())
            .collect();
        Self {
            kind: DescriptionScanKind::InSet { values_upper },
            polarity,
        }
    }

    /// Constructs a case-insensitive substring (`description ~= needle` / `description !~= needle`) term.
    #[inline]
    #[must_use]
    pub fn contains(needle: &str, negated: bool) -> Self {
        Self::contains_with_polarity(needle, ScanTermPolarity::from_negated(negated))
    }

    /// Constructs a case-insensitive prefix (`description ^= prefix` / `description !^= prefix`) term.
    #[inline]
    #[must_use]
    pub fn prefix(prefix: &str, negated: bool) -> Self {
        Self::prefix_with_polarity(prefix, ScanTermPolarity::from_negated(negated))
    }

    /// Constructs a case-insensitive exact (`description = pattern` / `description != pattern`) term.
    #[inline]
    #[must_use]
    pub fn exact(pattern: &str, negated: bool) -> Self {
        Self::exact_with_polarity(pattern, ScanTermPolarity::from_negated(negated))
    }

    /// Constructs a case-insensitive discrete set (`description IN (...)` / `description NOT IN (...)`) term.
    #[inline]
    #[must_use]
    pub fn in_set<S: AsRef<str>>(values: &[S], negated: bool) -> Self {
        Self::in_set_with_polarity(values, ScanTermPolarity::from_negated(negated))
    }

    #[inline]
    fn matches_empty(&self) -> bool {
        let raw = match &self.kind {
            DescriptionScanKind::Contains { needle_upper, .. } => needle_upper.is_empty(),
            DescriptionScanKind::Prefix { prefix_upper } => prefix_upper.is_empty(),
            DescriptionScanKind::Exact { pattern_upper } => pattern_upper.is_empty(),
            DescriptionScanKind::InSet { values_upper } => values_upper.iter().any(Vec::is_empty),
        };
        self.polarity.apply(raw)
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

impl SurvivingHeaderPage {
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
            return full_mask_for_len((page_range.end - page_range.start) as usize);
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
            pvault_core::types::accession::strip_uniref_page_prefix_opt(acc_str).unwrap_or(acc_str)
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
        term.polarity.apply(raw_hit)
    }
}

impl MetadataIndex {
    /// Case-insensitive substring scan (`description ~= needle`) over 128-sequence `HeaderPage`s,
    /// pruned by the per-page 256-bit dual-hash ASCII trigram Bloom filter (`RM-100`, `INV-HEADER-PAGE-TRIGRAM-BLOOM`).
    pub fn scan_description_contains(&self, needle: &str) -> anyhow::Result<RoaringBitmap> {
        let required_bloom = ascii_upper_trigram_mask_256(needle.as_bytes());
        self.scan_description_with_candidates(
            required_bloom,
            None,
            &[DescriptionScanTerm::contains_with_polarity(
                needle,
                ScanTermPolarity::Positive,
            )],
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
        let flat_ids: Vec<u32> = surviving_pages
            .par_chunks(64)
            .map(|chunk| self.scan_header_page_slice(chunk, required_bloom, base_candidates, terms))
            .try_reduce(Vec::new, |mut acc, rhs| {
                acc.extend_from_slice(&rhs);
                Ok(acc)
            })?;
        Ok(RoaringBitmap::from_sorted_iter(flat_ids).unwrap_or_default())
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
                    full_mask_for_len(page_len)
                } else {
                    [0, 0]
                }
            } else {
                full_mask_for_len(page_len)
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
        let mut spans: Vec<(usize, usize)> = Vec::new();
        self.for_each_consecutive_pvpack_prefetch_span(pages, |off, len| {
            spans.push((off, len));
        });
        if !spans.is_empty() {
            self.data
                .cold_payload_source
                .advise_willneed_ranges(&spans, crate::os_io::CoalescePolicy::ExactContiguousOnly);
        }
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

            let pos_terms = [DescriptionScanTerm::contains_with_polarity(
                needle,
                ScanTermPolarity::Positive,
            )];
            let neg_terms = [DescriptionScanTerm::contains_with_polarity(
                needle,
                ScanTermPolarity::Negated,
            )];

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
            DescriptionScanTerm::contains_with_polarity("kinase", ScanTermPolarity::Positive),
            DescriptionScanTerm::contains_with_polarity("transferase", ScanTermPolarity::Positive),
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

        let terms = [DescriptionScanTerm::contains_with_polarity(
            "kinase",
            ScanTermPolarity::Positive,
        )];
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
    fn test_scan_term_polarity_constructors_and_methods() {
        assert!(!ScanTermPolarity::Positive.is_negated());
        assert!(ScanTermPolarity::Negated.is_negated());
        assert_eq!(
            ScanTermPolarity::from_negated(false),
            ScanTermPolarity::Positive
        );
        assert_eq!(
            ScanTermPolarity::from_negated(true),
            ScanTermPolarity::Negated
        );
        assert!(ScanTermPolarity::Positive.apply(true));
        assert!(!ScanTermPolarity::Positive.apply(false));
        assert!(!ScanTermPolarity::Negated.apply(true));
        assert!(ScanTermPolarity::Negated.apply(false));

        let c_pos = DescriptionScanTerm::contains("kinase", false);
        assert_eq!(
            c_pos,
            DescriptionScanTerm::contains_with_polarity("kinase", ScanTermPolarity::Positive)
        );
        assert_eq!(c_pos.polarity(), ScanTermPolarity::Positive);
        assert_eq!(
            c_pos.with_polarity(ScanTermPolarity::Negated),
            DescriptionScanTerm::contains("kinase", true)
        );

        let p_neg = DescriptionScanTerm::prefix("Epidermal", true);
        assert_eq!(
            p_neg,
            DescriptionScanTerm::prefix_with_polarity("Epidermal", ScanTermPolarity::Negated)
        );
        assert!(p_neg.polarity().is_negated());

        let e_pos = DescriptionScanTerm::exact("Plain", false);
        assert_eq!(
            e_pos,
            DescriptionScanTerm::exact_with_polarity("Plain", ScanTermPolarity::Positive)
        );

        let set_vals = vec!["alpha".to_string(), "beta".to_string()];
        let s_neg = DescriptionScanTerm::in_set(&set_vals, true);
        assert_eq!(
            s_neg,
            DescriptionScanTerm::in_set_with_polarity(&set_vals, ScanTermPolarity::Negated)
        );
    }
}
