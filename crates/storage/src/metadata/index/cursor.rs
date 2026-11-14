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
            |i| self.meta.data.acc.species_dict.get(raw_all, i),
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
            |i| self.meta.data.acc.species_dict.get(raw_all, i),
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
            .header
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
                if self.meta.bucket_first_stem_gt_non_prefix(cur_b + 1, stem) {
                    // Inter-bucket gap miss: `last_stem(cur_b) < stem < first_stem(cur_b + 1)`
                    return None;
                }
                let target_b = self.meta.find_candidate_bucket_by_stem(stem).max(cur_b + 1);
                self.load_bucket(target_b);
            }
        } else {
            self.slot_cursor = 0;
            if self.meta.bucket_first_stem_gt_non_prefix(0, stem) {
                self.cached_bucket_idx = None;
                return None;
            }
            let cand_b = self.meta.find_candidate_bucket_by_stem(stem);
            if self.meta.bucket_first_stem_gt_non_prefix(cand_b, stem) {
                self.cached_bucket_idx = None;
                return None;
            }
            if self.cached_bucket_idx != Some(cand_b) {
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
                && !self
                    .meta
                    .bucket_first_stem_gt_non_prefix(active_b + 1, stem)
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
                |i| self.meta.data.acc.species_dict.get(raw_all, i),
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
            if self.meta.bucket_first_stem_gt_non_prefix(over_b, stem) {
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
    /// amortized $O(1)$ / $O(\log S + \log 64)$ time when probes are supplied in ascending ASCII order.
    ///
    /// Guarantees bit-for-bit identical `Option<SeqId>` results to [`MetadataIndex::lookup_accession`]
    /// for bare accessions (including both species-interned `UniRef100_<ACC>` slots where `sp_id != 0`
    /// and overflow slots where `sp_id == 0`), using the Section 4 Superblock-LCP Fence Directory
    /// and lazily decoding bucket slots only up to the target position with zero heap allocations.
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
                self.meta.find_candidate_bucket(target).max(cur_b + 1)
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
                .header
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

#[cfg(test)]
mod proptest_stem_join {
    use super::*;
    use crate::metadata::{CsrStringSpool, HeaderPageCodec, StreamingMetadataBuilder};
    use proptest::prelude::*;
    use pvault_core::types::TaxId;
    use std::collections::HashMap;

    fn arb_accession_record() -> impl Strategy<Value = String> {
        let base_id = (0u16..80).prop_map(|n| format!("P{n:05}"));
        let isoform = prop_oneof![Just(String::new()), (1u8..=4).prop_map(|i| format!("-{i}")),];
        let species = prop_oneof![
            Just(String::new()),
            Just("_HUMAN".to_owned()),
            Just("_MOUSE".to_owned()),
            Just("_ECOLI".to_owned()),
            Just("_YEAST".to_owned()),
        ];
        let prefix = prop_oneof![Just(""), Just("sp|"), Just("tr|")];
        let range = prop_oneof![
            Just(String::new()),
            (1u16..=50, 10u16..=80).prop_map(|(s, span)| format!("/{s}-{}", s + span)),
        ];
        (prefix, base_id, isoform, species, range).prop_map(|(pfx, id, iso, sp, rng)| {
            if pfx.is_empty() {
                format!("{id}{iso}{sp}{rng}")
            } else {
                let gene = if sp.is_empty() { "PROT" } else { "GENE" };
                format!("{pfx}{id}{iso}|{gene}{sp}{rng}")
            }
        })
    }

    fn arb_probe() -> impl Strategy<Value = String> {
        prop_oneof![
            (0u16..90).prop_map(|n| format!("P{n:05}")),
            (0u16..80, 1u8..=4).prop_map(|(n, i)| format!("P{n:05}-{i}")),
            (0u16..80).prop_map(|n| format!("P{n:05}_HUMAN")),
            (0u16..80).prop_map(|n| format!("sp|P{n:05}|GENE_HUMAN")),
            (0u16..80).prop_map(|n| format!("P{n:04}")), // shorter prefix
            Just("AAA_BEFORE".to_owned()),
            Just("ZZZ_AFTER".to_owned()),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

        #[test]
        fn prop_sorted_stem_join_cursor_matches_stateless_and_exact_oracle(
            accs in proptest::collection::vec(arb_accession_record(), 1..=160),
            mut probes in proptest::collection::vec(arb_probe(), 1..=20),
            sort_probes in any::<bool>(),
            limit_val in prop_oneof![Just(1u32), Just(4u32), Just(16u32), Just(512u32)],
        ) {
            let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
            let mut first_sid_by_exact: HashMap<String, SeqId> = HashMap::new();
            for (idx, acc) in accs.iter().enumerate() {
                builder
                    .push_sequence(acc, "desc", TaxId::new(9606), None, 60)
                    .expect("push_sequence");
                let sid = SeqId::new(u32::try_from(idx).expect("idx fits u32")).expect("valid SeqId");
                first_sid_by_exact.entry(acc.clone()).or_insert(sid);
            }
            let bytes = builder.finish(CsrStringSpool::new()).expect("finish");
            let index = MetadataIndex::from_bytes(&bytes).expect("from_bytes");

            if sort_probes {
                probes.sort();
            }

            let limit = NonZeroU32::new(limit_val).expect("non-zero");
            let mut cursor = SortedStemJoinCursor::new(&index);

            for probe in &probes {
                // 1. Stateful scan_stem_matches vs fresh stateless scan_stem_matches
                let mut expected = Vec::new();
                SortedStemJoinCursor::new(&index).scan_stem_matches(probe, limit, |e| {
                    expected.push((
                        e.seq_id,
                        e.stem_with_species.to_owned(),
                        e.domain_range.map(|r| (r.start, r.span)),
                    ));
                });

                let mut actual = Vec::new();
                cursor.scan_stem_matches(probe, limit, |e| {
                    actual.push((
                        e.seq_id,
                        e.stem_with_species.to_owned(),
                        e.domain_range.map(|r| (r.start, r.span)),
                    ));
                });

                prop_assert_eq!(
                    actual.len().min(limit_val as usize),
                    actual.len(),
                    "scan_stem_matches exceeded limit"
                );
                prop_assert_eq!(
                    actual,
                    expected,
                    "SortedStemJoinCursor scan_stem_matches mismatch on probe '{}'",
                    probe
                );

                // 2. Stateful lookup_exact_monotonic vs index.lookup_accession
                prop_assert_eq!(
                    cursor.lookup_exact_monotonic(probe),
                    index.lookup_accession(probe),
                    "lookup_exact_monotonic mismatch on probe '{}'",
                    probe
                );
            }
        }
    }

    #[test]
    fn test_non_monotonic_early_none_resets_cursor_and_cached_bucket() {
        // Regression 1: non-monotonic early-None before bucket 0 must reset slot_cursor.
        let mut b1 = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        b1.push_sequence("P00074", "d", TaxId::new(9606), None, 60)
            .expect("push");
        b1.push_sequence("sp|P00000|PROT", "d", TaxId::new(9606), None, 60)
            .expect("push");
        let idx1 = MetadataIndex::from_bytes(&b1.finish(CsrStringSpool::new()).expect("finish"))
            .expect("from_bytes");
        let mut c1 = SortedStemJoinCursor::new(&idx1);
        let limit = NonZeroU32::new(1).expect("non-zero");
        for probe in ["ZZZ_AFTER", "P00000", "P00074"] {
            let mut got = Vec::new();
            c1.scan_stem_matches(probe, limit, |e| got.push(e.seq_id));
            let mut exp = Vec::new();
            SortedStemJoinCursor::new(&idx1)
                .scan_stem_matches(probe, limit, |e| exp.push(e.seq_id));
            assert_eq!(got, exp, "mismatch on probe {probe}");
        }

        // Regression 2: non-monotonic early-None from bucket 1 must invalidate cached_bucket_idx.
        let mut b2 = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        b2.push_sequence("P00001-2_YEAST", "d", TaxId::new(9606), None, 60)
            .expect("push");
        for i in 0..130u32 {
            b2.push_sequence(&format!("P{i:05}"), "d", TaxId::new(9606), None, 60)
                .expect("push");
        }
        b2.push_sequence("sp|P00047|GENE_HUMAN", "d", TaxId::new(9606), None, 60)
            .expect("push");
        let idx2 = MetadataIndex::from_bytes(&b2.finish(CsrStringSpool::new()).expect("finish"))
            .expect("from_bytes");
        let mut c2 = SortedStemJoinCursor::new(&idx2);
        let limit4 = NonZeroU32::new(4).expect("non-zero");
        for probe in ["sp|P00047|GENE_HUMAN", "AAA_BEFORE", "P00001-2"] {
            let mut got = Vec::new();
            c2.scan_stem_matches(probe, limit4, |e| got.push(e.seq_id));
            let mut exp = Vec::new();
            SortedStemJoinCursor::new(&idx2)
                .scan_stem_matches(probe, limit4, |e| exp.push(e.seq_id));
            assert_eq!(got, exp, "multi-bucket mismatch on probe {probe}");
        }
    }
}
