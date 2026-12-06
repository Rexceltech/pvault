//! Bounded-Memory Streaming Metadata Builder (`pvault_storage::metadata::builder`).

use crate::metadata::accession::{
    MAX_INTERNED_SPECIES, SpeciesMnemonic, accession_stem_with_species_bytes,
    encode_accession_entry_bytes,
};
pub use crate::metadata::csr::CsrStringSpool;
use crate::metadata::facet_builder::{FacetSpooler, SpillByteSink};
use crate::metadata::io::{
    write_bitmap_io, write_byte_slice_u64_io, write_pod_slice_io, write_u32_io, write_u64_io,
};
use crate::metadata::merge::{
    AccRunRecord, ExternalKWayMerger, acc_slice_at, compute_merge_run_buf_capacity,
    sort_accessions_radix_multikey,
};
use crate::metadata::page_builder::{
    HeaderPageSpooler, PreDecomposedHeaderInput, PreDecomposedMemberMeta, ResolvedPageSlotInput,
    resolve_tax_canonical_match,
};
use crate::metadata::{
    ACC_BUCKET_SIZE, AsciiFenceKey64, FamilyMappingMode, HeaderPageCodec, LcpSkipLen,
    META_FLAG_ACC_TRIGRAM_BLOOM, META_FLAG_PAGE_TRIGRAM_BLOOM, MetadataSectionOutput,
    SUPERBLOCK_BUCKETS, ascii_upper_trigram_mask_64,
};
use crate::spool::{BufTempFile, ColdPackSink, CrcSpool};
use pvault_core::types::{FamilyId, LengthBucket, ProteinExistence, SubcellularLocation, TaxId};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::num::{NonZeroU16, NonZeroU32};
use std::path::PathBuf;

const DEFAULT_ACC_RUN_CAP: u32 = 16_777_216;
const DEFAULT_TAX_RUN_CAP: u32 = 16_777_216;
const DEFAULT_MAX_OPEN_RUNS_PER_KIND: u16 = 128;
const MERGE_BATCH_SEQS: usize = ACC_BUCKET_SIZE * 1024; // 131,072 sequences (1,024 buckets) per Rayon batch
const ACC_RUN_WRITE_CHUNK: usize = 65_536;

/// Cohesive domain configuration for external sort run capacities and open file descriptor ceilings.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExternalRunBudget {
    /// Maximum sequences buffered per sorted accession run before spilling (`16,777,216` = `16M` default).
    pub acc_run_seqs: NonZeroU32,
    /// Maximum `(tax_id, seq_id)` or `FamilySeqInterval` entries per sorted run (`16,777,216` = `16M` default).
    pub tax_run_pairs: NonZeroU32,
    /// Hard ceiling on simultaneously open run file descriptors per run vector (`128` default).
    /// Reaching this limit triggers an eager intermediate $k$-way compaction pass (`compact_runs_in_place`).
    pub max_open_runs_per_kind: NonZeroU16,
}

impl ExternalRunBudget {
    pub const DEFAULT: Self = match (
        NonZeroU32::new(DEFAULT_ACC_RUN_CAP),
        NonZeroU32::new(DEFAULT_TAX_RUN_CAP),
        NonZeroU16::new(DEFAULT_MAX_OPEN_RUNS_PER_KIND),
    ) {
        (Some(acc_run_seqs), Some(tax_run_pairs), Some(max_open_runs_per_kind)) => Self {
            acc_run_seqs,
            tax_run_pairs,
            max_open_runs_per_kind,
        },
        _ => unreachable!(),
    };
}

impl Default for ExternalRunBudget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

const SHORT_RUN_PUSH_MAX_LEN: u32 = 32;

/// Inserts the half-open interval `[start, end)` into `bm` while strictly preserving
/// `Store::Array` ($\le 4,096$) and `Store::Bitmap` ($> 4,096$) container representations
/// (`INV-ROARING-INMEM-NONRUN-1`, `INV-MONOTONIC-RUN-NONRUN-2`, `INV-ROARING-RANGE-INSERT-4`).
///
/// - For short runs ($\text{end} - \text{start} \le 32$), appends each element via $O(1)$
///   `RoaringBitmap::try_push` (with `insert` fallback when non-monotonic), avoiding container
///   binary searches and `std::vec::Splice`.
/// - For longer runs, partitions `[start, end)` along 65,536-element container boundaries and
///   seeds `chunk_start` via `try_push`/`insert` so `Container::new_with_range` (which always
///   creates `Store::Run`) is never invoked. When monotonic and `chunk_end_u64` does not reach the
///   65,536 container boundary (`chunk_end_u64 & 0xFFFF != 0`), `bm.insert_range((chunk_start + 1)..=last)`
///   is invoked directly without a trailing `try_push(last)`. When reaching the 65,536 boundary or
///   inserting non-monotonically, `last` is held back during `insert_range((chunk_start + 1)..last)`
///   so container union cardinality stays $\le 65,535 < 65,536$.
#[inline]
pub fn insert_range_non_run(bm: &mut RoaringBitmap, start: u32, end: u32) {
    if start >= end {
        return;
    }
    let total_len = end - start;
    if total_len <= SHORT_RUN_PUSH_MAX_LEN {
        for seq_id in start..end {
            if bm.try_push(seq_id).is_err() {
                bm.insert(seq_id);
            }
        }
        return;
    }

    let mut cur = u64::from(start);
    let end_u64 = u64::from(end);
    while cur < end_u64 {
        let next_container_boundary = ((cur >> 16) + 1) << 16;
        let chunk_end_u64 = end_u64.min(next_container_boundary);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "cur < end_u64 <= u64::from(u32::MAX) fits in u32"
        )]
        let chunk_start = cur as u32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "chunk_end_u64 - 1 < end_u64 <= u64::from(u32::MAX) fits in u32"
        )]
        let last = (chunk_end_u64 - 1) as u32;
        let chunk_len = chunk_end_u64 - cur;
        if chunk_len <= u64::from(SHORT_RUN_PUSH_MAX_LEN) {
            for seq_id in chunk_start..=last {
                if bm.try_push(seq_id).is_err() {
                    bm.insert(seq_id);
                }
            }
        } else {
            let monotonic = bm.try_push(chunk_start).is_ok();
            if monotonic && (chunk_end_u64 & 0xFFFF != 0) {
                bm.insert_range((chunk_start + 1)..=last);
            } else {
                if !monotonic {
                    bm.insert(chunk_start);
                    bm.remove(last);
                }
                if chunk_start + 1 < last {
                    bm.insert_range((chunk_start + 1)..last);
                }
                bm.insert(last);
            }
        }
        cur = chunk_end_u64;
    }
}

const ROARING_ARRAY_LIMIT: u32 = 4_096;
const ROARING_CONTAINER_FULL: u32 = 65_536;

/// Coalesces monotonically increasing `SeqId` insertions into contiguous `[run_start, run_end)`
/// intervals before flushing into the underlying [`RoaringBitmap`].
///
/// Tracks the active 16-bit container key (`last_key`) and its cardinality (`last_key_card`)
/// so that once a container promotes from `Store::Array` ($\le 4,096$) to `Store::Bitmap` ($> 4,096$),
/// flushes use $O(1)$ `RoaringBitmap::insert` / `insert_range` instead of `RoaringBitmap::try_push`
/// (which in `roaring 0.12` invokes `BitmapStore::max()` and scans up to 1,024 words backwards on every push).
#[derive(Clone, Debug, Default)]
pub struct MonotonicRunBitmap {
    bm: RoaringBitmap,
    run_start: u32,
    run_end: u32,
    last_key: u16,
    last_key_card: u32,
}

impl MonotonicRunBitmap {
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            bm: RoaringBitmap::new(),
            run_start: 0,
            run_end: 0,
            last_key: 0,
            last_key_card: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn with_bitmap(mut bm: RoaringBitmap) -> Self {
        bm.remove_run_compression();
        let mut out = Self {
            bm,
            run_start: 0,
            run_end: 0,
            last_key: 0,
            last_key_card: 0,
        };
        out.sync_last_container_state();
        out
    }

    #[inline]
    fn sync_last_container_state(&mut self) {
        if let Some(max_val) = self.bm.max() {
            let key = (max_val >> 16) as u16;
            let key_base = u32::from(key) << 16;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "container cardinality is at most 65_536 which fits in u32"
            )]
            let card = self.bm.range_cardinality(key_base..=(key_base | 0xFFFF)) as u32;
            self.last_key = key;
            self.last_key_card = card;
        } else {
            self.last_key = 0;
            self.last_key_card = 0;
        }
    }

    #[inline]
    pub fn push_monotonic(&mut self, seq_id: u32) {
        if self.run_start == self.run_end {
            self.run_start = seq_id;
            self.run_end = seq_id.saturating_add(1);
        } else if seq_id == self.run_end {
            self.run_end = seq_id.saturating_add(1);
        } else if seq_id >= self.run_start && seq_id < self.run_end {
            // Consecutive duplicate ID within the active run; keep coalescing.
        } else {
            self.flush_run();
            self.run_start = seq_id;
            self.run_end = seq_id.saturating_add(1);
        }
    }

    #[inline]
    pub fn push_monotonic_range(&mut self, range: core::ops::Range<u32>) {
        if range.start >= range.end {
            return;
        }
        if self.run_start == self.run_end {
            self.run_start = range.start;
            self.run_end = range.end;
        } else if range.start >= self.run_start && range.start <= self.run_end {
            self.run_end = self.run_end.max(range.end);
        } else {
            self.flush_run();
            self.run_start = range.start;
            self.run_end = range.end;
        }
    }

    #[inline]
    fn flush_single(&mut self, seq_id: u32) {
        let key = (seq_id >> 16) as u16;
        if key == self.last_key && self.last_key_card > ROARING_ARRAY_LIMIT {
            if self.bm.insert(seq_id) {
                self.last_key_card += 1;
            }
            return;
        }
        if self.bm.try_push(seq_id).is_ok() {
            if key == self.last_key && self.last_key_card > 0 {
                self.last_key_card += 1;
            } else {
                self.last_key = key;
                self.last_key_card = 1;
            }
        } else if self.bm.insert(seq_id) {
            if key == self.last_key && self.last_key_card > 0 {
                self.last_key_card += 1;
            } else {
                self.sync_last_container_state();
            }
        }
    }

    #[inline]
    fn flush_existing_container_span(&mut self, rem_start: u32, last: u32) {
        let rem_len = last - rem_start + 1;
        if self.last_key_card <= ROARING_ARRAY_LIMIT
            && rem_len <= SHORT_RUN_PUSH_MAX_LEN
            && self.last_key_card + rem_len <= ROARING_ARRAY_LIMIT
        {
            for seq_id in rem_start..=last {
                if self.bm.try_push(seq_id).is_ok() || self.bm.insert(seq_id) {
                    self.last_key_card += 1;
                }
            }
        } else if self.last_key_card + rem_len < ROARING_CONTAINER_FULL {
            if rem_len == 1 {
                if self.bm.insert(rem_start) {
                    self.last_key_card += 1;
                }
            } else {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "inserted count within a 16-bit container is at most 65_536"
                )]
                let added = self.bm.insert_range(rem_start..=last) as u32;
                self.last_key_card += added;
            }
        } else {
            if rem_start < last {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "inserted count within a 16-bit container is at most 65_536"
                )]
                let added = self.bm.insert_range(rem_start..last) as u32;
                self.last_key_card += added;
            }
            if self.bm.insert(last) {
                self.last_key_card += 1;
            }
        }
    }

    #[inline]
    pub fn flush_run(&mut self) {
        let len = self.run_end - self.run_start;
        if len == 0 {
            return;
        }
        let start = self.run_start;
        let end = self.run_end;
        self.run_start = 0;
        self.run_end = 0;
        if len == 1 {
            self.flush_single(start);
            return;
        }
        let mut cur = u64::from(start);
        let end_u64 = u64::from(end);
        while cur < end_u64 {
            let next_container_boundary = ((cur >> 16) + 1) << 16;
            let chunk_end_u64 = end_u64.min(next_container_boundary);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "cur < end_u64 <= u64::from(u32::MAX) fits in u32"
            )]
            let chunk_start = cur as u32;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "chunk_end_u64 - 1 < end_u64 <= u64::from(u32::MAX) fits in u32"
            )]
            let last = (chunk_end_u64 - 1) as u32;
            let key = (chunk_start >> 16) as u16;
            if key == self.last_key && self.last_key_card > 0 {
                self.flush_existing_container_span(chunk_start, last);
            } else if self.bm.try_push(chunk_start).is_ok() {
                self.last_key = key;
                self.last_key_card = 1;
                if chunk_start < last {
                    self.flush_existing_container_span(chunk_start + 1, last);
                }
            } else {
                insert_range_non_run(&mut self.bm, chunk_start, last.saturating_add(1));
                self.sync_last_container_state();
            }
            cur = chunk_end_u64;
        }
    }

    #[inline]
    pub fn flush_and_as_bitmap(&mut self) -> &RoaringBitmap {
        self.flush_run();
        &self.bm
    }

    /// Consumes the builder, flushing any active trailing `[run_start, run_end)` run and returning
    /// the completed [`RoaringBitmap`].
    #[inline]
    #[must_use]
    pub fn into_bitmap(mut self) -> RoaringBitmap {
        self.flush_run();
        self.bm
    }
}

/// Bounded-memory ($O(1)$ sequence & cluster RAM when `spool_dir` is set), zero-per-sequence-allocation
/// builder for Section 4 (`MetadataIndex`).
pub struct StreamingMetadataBuilder {
    num_seqs: u32,
    page_codec: HeaderPageCodec,
    family_mapping_mode: FamilyMappingMode,
    spool_dir: Option<PathBuf>,
    run_budget: ExternalRunBudget,
    max_acc_run_bytes: u64,
    acc_run_base_seq_id: u32,
    accession_arena: String,
    accession_offsets: Vec<u32>,
    pub(crate) acc_runs: Vec<File>,
    species_vec: Vec<SpeciesMnemonic>,
    species_map:
        HashMap<SpeciesMnemonic, NonZeroU16, crate::metadata::accession::SpeciesBuildHasher>,
    last_species: Option<(SpeciesMnemonic, NonZeroU16)>,
    pub(crate) facets: FacetSpooler,
    length_bitmaps: [MonotonicRunBitmap; LengthBucket::COUNT],
    pe_bitmaps: [MonotonicRunBitmap; ProteinExistence::COUNT],
    known_pe_count: u64,
    reviewed_bitmap: MonotonicRunBitmap,
    location_bitmaps: [MonotonicRunBitmap; SubcellularLocation::COUNT],
    pages: HeaderPageSpooler,
}

impl StreamingMetadataBuilder {
    #[must_use]
    pub fn new(page_codec: HeaderPageCodec) -> Self {
        let ingest_cfg = &crate::config::PvaultResourceConfig::global().ingest;
        let configured_acc_cap = u32::try_from(ingest_cfg.accession_run_max_entries.get().get())
            .ok()
            .and_then(NonZeroU32::new)
            .unwrap_or(ExternalRunBudget::DEFAULT.acc_run_seqs);
        let run_budget = ExternalRunBudget {
            acc_run_seqs: configured_acc_cap,
            ..ExternalRunBudget::DEFAULT
        };
        Self {
            num_seqs: 0,
            page_codec,
            family_mapping_mode: FamilyMappingMode::GeneralDisjointBitmaps,
            spool_dir: None,
            run_budget,
            max_acc_run_bytes: ingest_cfg.accession_run_sort_bytes.get().as_u64(),
            acc_run_base_seq_id: 0,
            accession_arena: String::new(),
            accession_offsets: vec![0],
            acc_runs: Vec::new(),
            species_vec: Vec::new(),
            species_map: HashMap::default(),
            last_species: None,
            facets: FacetSpooler::new(),
            length_bitmaps: core::array::from_fn(|_| MonotonicRunBitmap::new()),
            pe_bitmaps: core::array::from_fn(|_| MonotonicRunBitmap::new()),
            known_pe_count: 0,
            reviewed_bitmap: MonotonicRunBitmap::new(),
            location_bitmaps: core::array::from_fn(|_| MonotonicRunBitmap::new()),
            pages: HeaderPageSpooler::new(page_codec),
        }
    }

    pub const fn set_page_codec(&mut self, codec: HeaderPageCodec) {
        self.page_codec = codec;
        self.pages.set_page_codec(codec);
    }

    pub const fn set_family_mapping_mode(&mut self, mode: FamilyMappingMode) {
        self.family_mapping_mode = mode;
    }

    pub fn set_spool_dir(&mut self, dir: impl Into<PathBuf>) {
        self.spool_dir = Some(dir.into());
    }

    #[must_use]
    pub fn with_run_budget(mut self, dir: impl Into<PathBuf>, budget: ExternalRunBudget) -> Self {
        self.spool_dir = Some(dir.into());
        self.run_budget = budget;
        self
    }

    #[must_use]
    pub fn with_spool_capacities(
        mut self,
        dir: impl Into<PathBuf>,
        acc_run_cap: usize,
        tax_run_cap: usize,
    ) -> Self {
        self.spool_dir = Some(dir.into());
        let acc_u32 = u32::try_from(acc_run_cap.max(1)).unwrap_or(u32::MAX);
        let tax_u32 = u32::try_from(tax_run_cap.max(1)).unwrap_or(u32::MAX);
        self.run_budget = ExternalRunBudget {
            acc_run_seqs: NonZeroU32::new(acc_u32)
                .unwrap_or(ExternalRunBudget::DEFAULT.acc_run_seqs),
            tax_run_pairs: NonZeroU32::new(tax_u32)
                .unwrap_or(ExternalRunBudget::DEFAULT.tax_run_pairs),
            max_open_runs_per_kind: ExternalRunBudget::DEFAULT.max_open_runs_per_kind,
        };
        self
    }

    #[inline]
    fn acc_run_len(&self) -> usize {
        self.accession_offsets.len().saturating_sub(1)
    }

    #[inline]
    fn should_flush_accession_run(&self) -> bool {
        if self.spool_dir.is_none() {
            return false;
        }
        let entries = self.acc_run_len();
        if entries >= self.run_budget.acc_run_seqs.get() as usize {
            return true;
        }
        // Each buffered accession consumes its string bytes + 4B offset + 4B sort index.
        let buffered_bytes = (self.accession_arena.len() as u64)
            .saturating_add((self.accession_offsets.len() as u64) * 8);
        entries > 0 && buffered_bytes >= self.max_acc_run_bytes
    }

    #[inline]
    fn intern_species(&mut self, mnemonic: SpeciesMnemonic) -> Option<NonZeroU16> {
        if let Some((last_m, last_id)) = self.last_species
            && last_m == mnemonic
        {
            return Some(last_id);
        }
        if let Some(&id) = self.species_map.get(&mnemonic) {
            self.last_species = Some((mnemonic, id));
            return Some(id);
        }
        if self.species_vec.len() >= MAX_INTERNED_SPECIES {
            return None;
        }
        self.species_vec.push(mnemonic);
        let id = u16::try_from(self.species_vec.len())
            .ok()
            .and_then(NonZeroU16::new)?;
        self.species_map.insert(mnemonic, id);
        self.last_species = Some((mnemonic, id));
        Some(id)
    }

    /// Attaches an optional companion [`crate::taxonomy::TaxPvtaxView`] side-table so `TaxId`s
    /// without inline `OS=` header strings still populate Section 4's `tax_organism_names` CSR dictionary (`RM-89`),
    /// and so `tax_dir` is ordered by `(dfs_rank(ncbi_tax_id), ncbi_tax_id)` (`RM-101`, `RM-103`).
    pub fn set_taxonomy_fallback(&mut self, pvtax: std::sync::Arc<crate::taxonomy::TaxPvtaxView>) {
        self.facets.taxonomy_fallback = Some(pvtax);
    }

    /// Returns whether a companion [`crate::taxonomy::TaxPvtaxView`] side-table is attached.
    #[inline]
    #[must_use]
    pub const fn has_taxonomy_fallback(&self) -> bool {
        self.facets.taxonomy_fallback.is_some()
    }

    /// Appends a single sequence's metadata with $O(1)$ bounded RAM when `spool_dir` is configured.
    pub fn push_sequence(
        &mut self,
        accession: &str,
        description: &str,
        tax_id: Option<TaxId>,
        family_id: Option<FamilyId>,
        seq_len: u16,
    ) -> anyhow::Result<()> {
        self.push_sequence_with_pack(accession, description, tax_id, family_id, seq_len, None)
    }

    /// Appends a single sequence's metadata with $O(1)$ bounded RAM, staging full header page batches
    /// for `cold_pack` when `Some`.
    pub fn push_sequence_with_pack(
        &mut self,
        accession: &str,
        description: &str,
        tax_id: Option<TaxId>,
        family_id: Option<FamilyId>,
        seq_len: u16,
        cold_pack: Option<&ColdPackSink>,
    ) -> anyhow::Result<()> {
        let meta = PreDecomposedMemberMeta::from_member(accession, description, tax_id);
        self.push_sequence_pre_decomposed_with_pack(
            PreDecomposedHeaderInput {
                accession,
                meta: &meta,
                description,
                tax_id,
            },
            family_id,
            seq_len,
            cold_pack,
        )
    }

    /// Appends a pre-decomposed sequence's metadata with $O(1)$ bounded RAM.
    pub fn push_sequence_pre_decomposed(
        &mut self,
        accession: &str,
        meta: &PreDecomposedMemberMeta,
        description: &str,
        tax_id: Option<TaxId>,
        family_id: Option<FamilyId>,
        seq_len: u16,
    ) -> anyhow::Result<()> {
        self.push_sequence_pre_decomposed_with_pack(
            PreDecomposedHeaderInput {
                accession,
                meta,
                description,
                tax_id,
            },
            family_id,
            seq_len,
            None,
        )
    }

    /// Appends a pre-decomposed sequence's metadata with $O(1)$ bounded RAM,
    /// staging full header page batches for `cold_pack` when `Some`.
    pub fn push_sequence_pre_decomposed_with_pack(
        &mut self,
        input: PreDecomposedHeaderInput<'_>,
        family_id: Option<FamilyId>,
        seq_len: u16,
        cold_pack: Option<&ColdPackSink>,
    ) -> anyhow::Result<()> {
        let PreDecomposedHeaderInput {
            accession,
            meta,
            tax_id,
            ..
        } = input;
        let seq_id_u32 = self.num_seqs;
        self.num_seqs = self
            .num_seqs
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("SeqId overflow in StreamingMetadataBuilder"))?;

        self.accession_arena.push_str(accession);
        self.accession_offsets
            .push(u32::try_from(self.accession_arena.len())?);

        if let Some(m) = meta.species_mnemonic {
            let _ = self.intern_species(m);
        }

        if self.should_flush_accession_run() {
            self.flush_accession_run()?;
        }

        let spool_dir = self.spool_dir.as_deref();
        self.facets.push_sequence_facets(
            seq_id_u32,
            tax_id,
            family_id,
            meta.gene_symbol,
            spool_dir,
            self.run_budget,
        )?;
        self.facets
            .push_sequence_ec_facet(seq_id_u32, meta.ec, spool_dir, self.run_budget)?;

        let len_bucket = LengthBucket::from_len(seq_len);
        self.length_bitmaps[len_bucket.as_usize()].push_monotonic(seq_id_u32);
        record_pe_bitmap(
            &mut self.pe_bitmaps,
            &mut self.known_pe_count,
            meta.pe,
            seq_id_u32,
        );
        if meta.reviewed {
            self.reviewed_bitmap.push_monotonic(seq_id_u32);
        }
        for loc in meta.locations.iter() {
            self.location_bitmaps[loc.as_usize()].push_monotonic(seq_id_u32);
        }

        self.pages.push_pre_decomposed_header_with_pack(
            input,
            &mut self.facets.tax_organisms,
            spool_dir,
            cold_pack,
        )?;
        Ok(())
    }

    /// Pre-reserves accession arena and offset vector capacity for an upcoming batch of
    /// `batch_seqs` sequences so `stage_sequence_for_page_batch` avoids repeated reallocations
    /// on the background commit thread.
    #[inline]
    pub fn reserve_for_page_batch(&mut self, batch_seqs: usize) {
        self.accession_offsets.reserve(batch_seqs);
        self.accession_arena.reserve(batch_seqs.saturating_mul(16));
    }

    /// Registers a multi-member cluster's contiguous `[first_seq_id, first_seq_id + member_count)`
    /// `FamilyId` interval once per cluster rather than once per member sequence.
    #[inline]
    pub fn record_cluster_family_interval(
        &mut self,
        family_id: Option<FamilyId>,
        first_seq_id: u32,
        member_count: u32,
    ) -> anyhow::Result<()> {
        let spool_dir = self.spool_dir.as_deref();
        self.facets.push_family_interval(
            family_id,
            first_seq_id,
            member_count,
            spool_dir,
            self.run_budget,
        )
    }

    /// Phase A of two-phase deterministic `HeaderPageSpooler` encoding for a cluster member whose
    /// `FamilyId` interval was already registered at the cluster level via [`Self::record_cluster_family_interval`].
    #[inline]
    pub fn stage_cluster_member_for_page_batch<'a>(
        &mut self,
        accession: &'a str,
        meta: &PreDecomposedMemberMeta,
        description: &'a str,
        tax_id: Option<TaxId>,
        seq_len: u16,
    ) -> anyhow::Result<ResolvedPageSlotInput<'a>> {
        let seq_id_u32 = self.num_seqs;
        self.num_seqs = self
            .num_seqs
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("SeqId overflow in StreamingMetadataBuilder"))?;

        self.accession_arena.push_str(accession);
        self.accession_offsets
            .push(u32::try_from(self.accession_arena.len())?);

        if let Some(m) = meta.species_mnemonic {
            let _ = self.intern_species(m);
        }

        if self.should_flush_accession_run() {
            self.flush_accession_run()?;
        }

        let spool_dir = self.spool_dir.as_deref();
        self.facets.push_sequence_tax_and_gene_facets(
            seq_id_u32,
            tax_id,
            meta.gene_symbol,
            spool_dir,
            self.run_budget,
        )?;
        self.facets
            .push_sequence_ec_facet(seq_id_u32, meta.ec, spool_dir, self.run_budget)?;

        let len_bucket = LengthBucket::from_len(seq_len);
        self.length_bitmaps[len_bucket.as_usize()].push_monotonic(seq_id_u32);
        record_pe_bitmap(
            &mut self.pe_bitmaps,
            &mut self.known_pe_count,
            meta.pe,
            seq_id_u32,
        );
        if meta.reviewed {
            self.reviewed_bitmap.push_monotonic(seq_id_u32);
        }
        for loc in meta.locations.iter() {
            self.location_bitmaps[loc.as_usize()].push_monotonic(seq_id_u32);
        }

        let tax_canonical_match = resolve_tax_canonical_match(
            description,
            tax_id,
            meta.desc,
            &mut self.facets.tax_organisms,
        );

        Ok(ResolvedPageSlotInput {
            accession,
            description,
            desc_meta: meta.desc,
            tax_canonical_match,
        })
    }

    /// Phase A of two-phase deterministic `HeaderPageSpooler` encoding:
    /// registers the sequence's accession, facets, length bucket, species ID, and canonical
    /// taxonomy organism match in strict `SeqId` order, returning a `ResolvedPageSlotInput`
    /// ready for Phase B parallel 128-sequence `PageSlot` formatting.
    pub fn stage_sequence_for_page_batch<'a>(
        &mut self,
        accession: &'a str,
        meta: &PreDecomposedMemberMeta,
        description: &'a str,
        tax_id: Option<TaxId>,
        family_id: Option<FamilyId>,
        seq_len: u16,
    ) -> anyhow::Result<ResolvedPageSlotInput<'a>> {
        let first_seq_id = self.num_seqs;
        let slot = self.stage_cluster_member_for_page_batch(
            accession,
            meta,
            description,
            tax_id,
            seq_len,
        )?;
        self.record_cluster_family_interval(family_id, first_seq_id, 1)?;
        Ok(slot)
    }

    /// Phase B of two-phase deterministic `HeaderPageSpooler` encoding:
    /// formats and compresses all complete 128-sequence pages in `inputs` in parallel across Rayon workers.
    pub fn flush_resolved_page_batch(
        &mut self,
        inputs: &[ResolvedPageSlotInput<'_>],
    ) -> anyhow::Result<()> {
        self.flush_resolved_page_batch_with_pack(inputs, None)
    }

    /// Phase B of two-phase deterministic `HeaderPageSpooler` encoding,
    /// staging compressed pages for `cold_pack` when `Some`.
    pub fn flush_resolved_page_batch_with_pack(
        &mut self,
        inputs: &[ResolvedPageSlotInput<'_>],
        cold_pack: Option<&ColdPackSink>,
    ) -> anyhow::Result<()> {
        let spool_dir = self.spool_dir.as_deref();
        self.pages
            .push_resolved_batch_with_pack(inputs, spool_dir, cold_pack)
    }

    fn flush_accession_run(&mut self) -> anyhow::Result<()> {
        flush_accession_run_parts(
            self.spool_dir.as_deref(),
            self.run_budget,
            self.num_seqs,
            &mut self.acc_run_base_seq_id,
            &mut self.accession_arena,
            &mut self.accession_offsets,
            &mut self.acc_runs,
        )
    }

    fn encode_bucket_batch(
        arena: &[u8],
        offsets: &[u32],
        sorted_indices: &[u32],
        seq_ids: Option<&[u32]>,
        species_map: &HashMap<
            SpeciesMnemonic,
            NonZeroU16,
            crate::metadata::accession::SpeciesBuildHasher,
        >,
        use_u24_seq_id: bool,
        page_codec: HeaderPageCodec,
    ) -> anyhow::Result<Vec<(Vec<u8>, u64)>> {
        let encode_one =
            |bucket_slots: &[u32], tail_buf: &mut Vec<u8>| -> anyhow::Result<(Vec<u8>, u64)> {
                let mut first_entry_buf = Vec::with_capacity(32);
                tail_buf.clear();
                let mut prev_stem: &[u8] = &[];
                let mut bucket_bloom = 0u64;

                for (slot_idx, &idx_u32) in bucket_slots.iter().enumerate() {
                    let buf = if slot_idx == 0 {
                        &mut first_entry_buf
                    } else {
                        &mut *tail_buf
                    };
                    let idx = idx_u32 as usize;
                    let acc = &arena[offsets[idx] as usize..offsets[idx + 1] as usize];
                    bucket_bloom |= ascii_upper_trigram_mask_64(acc);
                    let seq_id_u32 = seq_ids.map_or(idx_u32, |ids| ids[idx]);
                    prev_stem = encode_accession_entry_bytes(
                        acc,
                        seq_id_u32,
                        prev_stem,
                        species_map,
                        use_u24_seq_id,
                        buf,
                    );
                }

                if !tail_buf.is_empty() {
                    let comp = page_codec.compress(tail_buf)?;
                    first_entry_buf.extend_from_slice(&comp);
                }
                Ok((first_entry_buf, bucket_bloom))
            };

        if sorted_indices.len() <= ACC_BUCKET_SIZE {
            let mut tail_buf = Vec::with_capacity(ACC_BUCKET_SIZE * 14);
            sorted_indices
                .chunks(ACC_BUCKET_SIZE)
                .map(|bucket_slots| encode_one(bucket_slots, &mut tail_buf))
                .collect()
        } else {
            sorted_indices
                .par_chunks(ACC_BUCKET_SIZE)
                .map(|bucket_slots| {
                    let mut tail_buf = Vec::with_capacity(bucket_slots.len() * 14);
                    encode_one(bucket_slots, &mut tail_buf)
                })
                .collect()
        }
    }

    /// Streams the complete serialized Section 4 (`MetadataIndex` `V2Csr64`) binary representation directly into `out`.
    pub fn write_into<W: Write>(
        self,
        family_names: CsrStringSpool,
        out: &mut W,
    ) -> anyhow::Result<()> {
        self.write_into_with_pack(family_names, None, out)
    }

    /// Streams the complete serialized Section 4 (`MetadataIndex` `V2Csr64`) binary representation into `out`,
    /// directing any remaining header pages into `cold_pack` when `Some`.
    pub fn write_into_with_pack<W: Write>(
        mut self,
        family_names: CsrStringSpool,
        cold_pack: Option<&mut ColdPackSink>,
        out: &mut W,
    ) -> anyhow::Result<()> {
        if self.known_pe_count == 0 && self.num_seqs > 0 {
            self.pe_bitmaps[ProteinExistence::Unknown.as_usize()]
                .push_monotonic_range(0..self.num_seqs);
        }
        let spool_dir = self.spool_dir.as_deref();
        let (
            tax_keys,
            facet_meta_flags,
            mut seq_tax_part,
            mut tax_fam_part,
            mut gene_idx_part,
            mut ec_idx_part,
        ) = self.facets.split_for_parallel_finalize();
        write_v2_section_header(
            out,
            self.num_seqs,
            self.page_codec,
            self.family_mapping_mode,
            facet_meta_flags | META_FLAG_ACC_TRIGRAM_BLOOM | META_FLAG_PAGE_TRIGRAM_BLOOM,
        )?;
        let mut acc_part = AccessionSectionFinalizer {
            num_seqs: self.num_seqs,
            page_codec: self.page_codec,
            spool_dir,
            run_budget: self.run_budget,
            acc_run_base_seq_id: &mut self.acc_run_base_seq_id,
            accession_arena: &mut self.accession_arena,
            accession_offsets: &mut self.accession_offsets,
            acc_runs: &mut self.acc_runs,
            species_vec: &mut self.species_vec,
            species_map: &mut self.species_map,
        };
        let mut task_d = AttributeAndDictFinalizer {
            spool_dir,
            run_budget: self.run_budget,
            length_bitmaps: &mut self.length_bitmaps,
            pe_bitmaps: &mut self.pe_bitmaps,
            reviewed_bitmap: &mut self.reviewed_bitmap,
            location_bitmaps: &mut self.location_bitmaps,
            gene_idx: &mut gene_idx_part,
            ec_idx: &mut ec_idx_part,
        };
        if rayon::current_num_threads() <= 1 {
            acc_part.write_into(out)?;
            seq_tax_part.write_into(self.num_seqs, &tax_keys, out)?;
            tax_fam_part.write_into(
                &tax_keys,
                self.family_mapping_mode,
                spool_dir,
                self.run_budget,
                out,
            )?;
            task_d.write_into(out)?;
        } else {
            let (num_seqs, family_mapping_mode, run_budget) =
                (self.num_seqs, self.family_mapping_mode, self.run_budget);
            let ((res_acc, res_seq_tax), (res_tax_fam, res_gene)) = rayon::join(
                || {
                    rayon::join(
                        || -> anyhow::Result<SpillByteSink> {
                            let mut sink = SpillByteSink::new(spool_dir, (num_seqs as usize) * 8);
                            acc_part.write_into(&mut sink)?;
                            Ok(sink)
                        },
                        || -> anyhow::Result<SpillByteSink> {
                            let mut sink =
                                SpillByteSink::new(spool_dir, (num_seqs as usize) * 2 + 8);
                            seq_tax_part.write_into(num_seqs, &tax_keys, &mut sink)?;
                            Ok(sink)
                        },
                    )
                },
                || {
                    rayon::join(
                        || -> anyhow::Result<SpillByteSink> {
                            let mut sink = SpillByteSink::new(spool_dir, tax_keys.len() * 48 + 64);
                            tax_fam_part.write_into(
                                &tax_keys,
                                family_mapping_mode,
                                spool_dir,
                                run_budget,
                                &mut sink,
                            )?;
                            Ok(sink)
                        },
                        || -> anyhow::Result<SpillByteSink> {
                            let mut sink = SpillByteSink::new(spool_dir, 8192);
                            task_d.write_into(&mut sink)?;
                            Ok(sink)
                        },
                    )
                },
            );
            for sink in [res_acc?, res_seq_tax?, res_tax_fam?, res_gene?] {
                sink.copy_raw_into(out)?;
            }
        }
        write_family_names_section_into(self.family_mapping_mode, family_names, out)?;
        self.pages.finish_into_with_pack(spool_dir, cold_pack, out)
    }

    /// Seals and flushes any remaining partial or queued 128-sequence header pages into `cold_pack`
    /// so Section 4 finalization can run concurrently with Section 5 (`SyncmerIndex`) finalization.
    pub fn seal_and_flush_to_cold_pack(
        &mut self,
        cold_pack: &mut ColdPackSink,
    ) -> anyhow::Result<()> {
        let spool_dir = self.spool_dir.as_deref();
        self.pages.seal_and_flush_to_cold_pack(spool_dir, cold_pack)
    }

    /// Finalizes the metadata index into an in-memory `Vec<u8>`.
    pub fn finish(self, family_names: CsrStringSpool) -> anyhow::Result<Vec<u8>> {
        let mut out = Vec::new();
        self.write_into(family_names, &mut out)?;
        Ok(out)
    }

    /// Finalizes the metadata index with an optional external [`ColdPackSink`] for `page_arena`.
    pub fn finish_spooled_with_pack(
        self,
        family_names: CsrStringSpool,
        cold_pack: Option<&mut ColdPackSink>,
    ) -> anyhow::Result<MetadataSectionOutput> {
        if let Some(dir) = self.spool_dir.clone() {
            let mut spool = CrcSpool::create(&dir)?;
            self.write_into_with_pack(family_names, cold_pack, spool.writer_mut())?;
            let (file, byte_len, crc32c) = spool.into_rewound_file()?;
            Ok(MetadataSectionOutput::Spooled {
                file,
                byte_len,
                crc32c,
            })
        } else {
            let mut out = Vec::new();
            self.write_into_with_pack(family_names, cold_pack, &mut out)?;
            Ok(MetadataSectionOutput::Bytes(out))
        }
    }
}

fn write_v2_section_header<W: Write>(
    out: &mut W,
    num_seqs: u32,
    page_codec: HeaderPageCodec,
    family_mapping_mode: FamilyMappingMode,
    meta_flags: u16,
) -> anyhow::Result<()> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "(meta_flags >> 7) & 0x3C fits in bits 2..=5 of u8"
    )]
    let fam_mode_byte = family_mapping_mode.as_u8() | (((meta_flags >> 7) as u8) & 0x3C);
    write_u32_io(out, num_seqs)?;
    out.write_all(&[page_codec.as_v2_tag_u8(), fam_mode_byte])?;
    Ok(())
}

fn write_family_names_section_into<W: Write>(
    family_mapping_mode: FamilyMappingMode,
    family_names: CsrStringSpool,
    out: &mut W,
) -> anyhow::Result<()> {
    if family_mapping_mode == FamilyMappingMode::IdentityClusterCentroid {
        drop(family_names);
        CsrStringSpool::new().write_v2_csr_with_sorted_order_into(out)
    } else {
        family_names.write_v2_csr_with_sorted_order_into(out)
    }
}

struct AttributeAndDictFinalizer<'a, 'b> {
    spool_dir: Option<&'a std::path::Path>,
    run_budget: ExternalRunBudget,
    length_bitmaps: &'a mut [MonotonicRunBitmap; LengthBucket::COUNT],
    pe_bitmaps: &'a mut [MonotonicRunBitmap; ProteinExistence::COUNT],
    reviewed_bitmap: &'a mut MonotonicRunBitmap,
    location_bitmaps: &'a mut [MonotonicRunBitmap; SubcellularLocation::COUNT],
    gene_idx: &'a mut crate::metadata::facet_builder::GeneIndexFinalizer<'b>,
    ec_idx: &'a mut crate::metadata::facet_builder::GeneIndexFinalizer<'b>,
}

impl AttributeAndDictFinalizer<'_, '_> {
    fn write_into<W: Write>(&mut self, out: &mut W) -> anyhow::Result<()> {
        for bm in self.length_bitmaps.iter_mut() {
            write_bitmap_io(out, bm.flush_and_as_bitmap())?;
        }
        for bm in self.pe_bitmaps.iter_mut() {
            write_bitmap_io(out, bm.flush_and_as_bitmap())?;
        }
        write_bitmap_io(out, self.reviewed_bitmap.flush_and_as_bitmap())?;
        for bm in self.location_bitmaps.iter_mut() {
            write_bitmap_io(out, bm.flush_and_as_bitmap())?;
        }
        self.gene_idx
            .write_into(self.spool_dir, self.run_budget, out)?;
        self.ec_idx.write_into(self.spool_dir, self.run_budget, out)
    }
}

#[inline]
fn record_pe_bitmap(
    pe_bitmaps: &mut [MonotonicRunBitmap; ProteinExistence::COUNT],
    known_pe_count: &mut u64,
    pe: ProteinExistence,
    seq_id_u32: u32,
) {
    if *known_pe_count == 0 {
        if pe == ProteinExistence::Unknown {
            return;
        }
        if seq_id_u32 > 0 {
            pe_bitmaps[ProteinExistence::Unknown.as_usize()].push_monotonic_range(0..seq_id_u32);
        }
    }
    if pe != ProteinExistence::Unknown {
        *known_pe_count = known_pe_count.saturating_add(1);
    }
    pe_bitmaps[pe.as_usize()].push_monotonic(seq_id_u32);
}

fn flush_accession_run_parts(
    spool_dir: Option<&std::path::Path>,
    run_budget: ExternalRunBudget,
    num_seqs: u32,
    acc_run_base_seq_id: &mut u32,
    accession_arena: &mut String,
    accession_offsets: &mut Vec<u32>,
    acc_runs: &mut Vec<File>,
) -> anyhow::Result<()> {
    let run_len = accession_offsets.len().saturating_sub(1);
    if run_len == 0 {
        return Ok(());
    }
    let dir = spool_dir.ok_or_else(|| anyhow::anyhow!("Missing spool_dir for accession run"))?;
    let mut run_file = BufTempFile::create(dir)?;

    let arena = accession_arena.as_bytes();
    let offsets = &accession_offsets[..];
    let base_seq_id = *acc_run_base_seq_id;
    let run_len_u32 = u32::try_from(run_len)?;
    let order = sort_accessions_radix_multikey(arena, offsets, run_len_u32);

    if order.len() <= ACC_RUN_WRITE_CHUNK {
        for &local_idx in &order {
            let bytes = acc_slice_at(arena, offsets, local_idx);
            let len_u16 = u16::try_from(bytes.len())?;
            let seq_id = base_seq_id + local_idx;
            if bytes.len() <= 58 {
                let mut stack_buf = [0u8; 64];
                stack_buf[0..2].copy_from_slice(&len_u16.to_le_bytes());
                stack_buf[2..6].copy_from_slice(&seq_id.to_le_bytes());
                let total = 6 + bytes.len();
                stack_buf[6..total].copy_from_slice(bytes);
                run_file.writer.write_all(&stack_buf[..total])?;
            } else {
                run_file.writer.write_all(&len_u16.to_le_bytes())?;
                run_file.writer.write_all(&seq_id.to_le_bytes())?;
                run_file.writer.write_all(bytes)?;
            }
        }
    } else {
        let chunk_bufs: Vec<Vec<u8>> = order
            .par_chunks(ACC_RUN_WRITE_CHUNK)
            .map(|chunk| -> anyhow::Result<Vec<u8>> {
                let mut buf = Vec::with_capacity(chunk.len() * 24);
                for &local_idx in chunk {
                    let bytes = acc_slice_at(arena, offsets, local_idx);
                    let len_u16 = u16::try_from(bytes.len())?;
                    let seq_id = base_seq_id + local_idx;
                    buf.extend_from_slice(&len_u16.to_le_bytes());
                    buf.extend_from_slice(&seq_id.to_le_bytes());
                    buf.extend_from_slice(bytes);
                }
                Ok(buf)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        for chunk_buf in chunk_bufs {
            run_file.writer.write_all(&chunk_buf)?;
        }
    }
    acc_runs.push(run_file.into_file()?);

    accession_arena.clear();
    accession_offsets.clear();
    accession_offsets.push(0);
    *acc_run_base_seq_id = num_seqs;

    let cap = usize::from(run_budget.max_open_runs_per_kind.get()).max(2);
    if acc_runs.len() >= cap {
        ExternalKWayMerger::<AccRunRecord>::compact_runs_in_place(acc_runs, dir, |_, _| false)?;
    }
    Ok(())
}

struct AccessionSectionFinalizer<'a> {
    num_seqs: u32,
    page_codec: HeaderPageCodec,
    spool_dir: Option<&'a std::path::Path>,
    run_budget: ExternalRunBudget,
    acc_run_base_seq_id: &'a mut u32,
    accession_arena: &'a mut String,
    accession_offsets: &'a mut Vec<u32>,
    acc_runs: &'a mut Vec<File>,
    species_vec: &'a mut Vec<SpeciesMnemonic>,
    species_map: &'a mut HashMap<
        SpeciesMnemonic,
        NonZeroU16,
        crate::metadata::accession::SpeciesBuildHasher,
    >,
}

impl AccessionSectionFinalizer<'_> {
    fn write_into<W: Write>(&mut self, out: &mut W) -> anyhow::Result<()> {
        let species_dict = std::mem::take(self.species_vec);
        let species_map = std::mem::take(self.species_map);
        let use_u24_seq_id = (self.num_seqs as usize) <= 0x00FF_FFFF;

        if self.acc_runs.is_empty() {
            self.write_in_memory(&species_map, use_u24_seq_id, out)?;
        } else {
            self.write_external_merge(&species_map, use_u24_seq_id, out)?;
        }
        drop(species_map);

        let mut sp_offsets = Vec::with_capacity(species_dict.len() + 1);
        let mut sp_bytes = Vec::with_capacity(species_dict.len() * 6);
        sp_offsets.push(0u64);
        for sp in &species_dict {
            sp_bytes.extend_from_slice(sp.as_bytes());
            sp_offsets.push(sp_bytes.len() as u64);
        }
        write_pod_slice_io(out, &sp_offsets)?;
        write_byte_slice_u64_io(out, &sp_bytes)?;
        Ok(())
    }

    fn write_in_memory<W: Write>(
        &mut self,
        species_map: &HashMap<
            SpeciesMnemonic,
            NonZeroU16,
            crate::metadata::accession::SpeciesBuildHasher,
        >,
        use_u24_seq_id: bool,
        out: &mut W,
    ) -> anyhow::Result<()> {
        let arena = std::mem::take(self.accession_arena);
        let arena_bytes = arena.as_bytes();
        let offsets = std::mem::take(self.accession_offsets);
        let sorted_indices = sort_accessions_radix_multikey(arena_bytes, &offsets, self.num_seqs);

        let mut seq_to_acc_slot = vec![0u32; self.num_seqs as usize];
        for (sorted_rank, &seq_id) in sorted_indices.iter().enumerate() {
            let bucket_idx = sorted_rank / ACC_BUCKET_SIZE;
            let slot_in_bucket = sorted_rank % ACC_BUCKET_SIZE;
            if let Ok(b_u32) = u32::try_from(bucket_idx)
                && let Ok(s_u32) = u32::try_from(slot_in_bucket)
                && let Some(slot_ref) = seq_to_acc_slot.get_mut(seq_id as usize)
            {
                *slot_ref = (b_u32 << 7) | (s_u32 & 0x7F);
            }
        }

        let num_buckets = sorted_indices.len().div_ceil(ACC_BUCKET_SIZE);
        let mut fence_builder = SuperblockFenceBuilder::with_bucket_capacity(num_buckets);
        for bucket_slots in sorted_indices.chunks(ACC_BUCKET_SIZE) {
            let idx = bucket_slots[0] as usize;
            let acc = &arena_bytes[offsets[idx] as usize..offsets[idx + 1] as usize];
            fence_builder.push_bucket_slot0(acc);
        }

        let encoded_buckets = StreamingMetadataBuilder::encode_bucket_batch(
            arena_bytes,
            &offsets,
            &sorted_indices,
            None,
            species_map,
            use_u24_seq_id,
            self.page_codec,
        )?;
        drop(sorted_indices);
        drop(arena);
        drop(offsets);

        let total_bucket_bytes: u64 = encoded_buckets.iter().map(|(b, _)| b.len() as u64).sum();
        let mut acc_bucket_offsets = Vec::with_capacity(encoded_buckets.len() + 1);
        let mut acc_bucket_trigram_bloom = Vec::with_capacity(encoded_buckets.len());
        let mut cur_off = 0u64;
        for (b, bloom) in &encoded_buckets {
            acc_bucket_offsets.push(cur_off);
            acc_bucket_trigram_bloom.push(*bloom);
            cur_off = cur_off
                .checked_add(b.len() as u64)
                .ok_or_else(|| anyhow::anyhow!("acc_bucket_arena overflow"))?;
        }
        acc_bucket_offsets.push(cur_off);

        write_pod_slice_io(out, &acc_bucket_offsets)?;
        drop(acc_bucket_offsets);
        fence_builder.write_into(out)?;
        write_pod_slice_io(out, &acc_bucket_trigram_bloom)?;
        drop(acc_bucket_trigram_bloom);
        write_u64_io(out, total_bucket_bytes)?;
        for (b, _) in encoded_buckets {
            out.write_all(&b)?;
        }
        write_pod_slice_io(out, &seq_to_acc_slot)?;
        Ok(())
    }

    fn write_external_merge<W: Write>(
        &mut self,
        species_map: &HashMap<
            SpeciesMnemonic,
            NonZeroU16,
            crate::metadata::accession::SpeciesBuildHasher,
        >,
        use_u24_seq_id: bool,
        out: &mut W,
    ) -> anyhow::Result<()> {
        if self.accession_offsets.len() > 1 {
            flush_accession_run_parts(
                self.spool_dir,
                self.run_budget,
                self.num_seqs,
                self.acc_run_base_seq_id,
                self.accession_arena,
                self.accession_offsets,
                self.acc_runs,
            )?;
        }
        *self.accession_arena = String::new();
        *self.accession_offsets = Vec::new();

        let dir = self
            .spool_dir
            .ok_or_else(|| anyhow::anyhow!("Missing spool_dir during accession merge"))?;
        let mut state =
            ExternalAccMergeBatchState::new(dir, self.num_seqs as usize, self.page_codec);
        let run_files = std::mem::take(self.acc_runs);
        let buf_cap = compute_merge_run_buf_capacity(run_files.len());

        ExternalKWayMerger::<AccRunRecord>::merge_runs(run_files, buf_cap, |rec| {
            state.push_record(rec, species_map, use_u24_seq_id)
        })?;
        state.finish_into(species_map, use_u24_seq_id, out)
    }
}

struct SuperblockFenceBuilder {
    sb_lcp_lens: Vec<LcpSkipLen>,
    sb_first_offsets: Vec<u64>,
    sb_first_bytes: Vec<u8>,
    acc_bucket_fences: Vec<AsciiFenceKey64>,
    pending_slot0_bytes: Vec<u8>,
    pending_slot0_offsets: Vec<usize>,
}

impl SuperblockFenceBuilder {
    fn with_bucket_capacity(num_buckets: usize) -> Self {
        let num_sb = num_buckets.div_ceil(SUPERBLOCK_BUCKETS);
        let mut sb_first_offsets = Vec::with_capacity(num_sb + 1);
        sb_first_offsets.push(0u64);
        let mut pending_slot0_offsets = Vec::with_capacity(SUPERBLOCK_BUCKETS + 1);
        pending_slot0_offsets.push(0);
        Self {
            sb_lcp_lens: Vec::with_capacity(num_sb),
            sb_first_offsets,
            sb_first_bytes: Vec::with_capacity(num_sb * 20),
            acc_bucket_fences: Vec::with_capacity(num_buckets),
            pending_slot0_bytes: Vec::with_capacity(SUPERBLOCK_BUCKETS * 24),
            pending_slot0_offsets,
        }
    }

    #[inline]
    fn pending_count(&self) -> usize {
        self.pending_slot0_offsets.len().saturating_sub(1)
    }

    #[inline]
    fn pending_slice(&self, idx: usize) -> &[u8] {
        &self.pending_slot0_bytes
            [self.pending_slot0_offsets[idx]..self.pending_slot0_offsets[idx + 1]]
    }

    fn push_bucket_slot0(&mut self, acc: &[u8]) {
        self.pending_slot0_bytes.extend_from_slice(acc);
        self.pending_slot0_offsets
            .push(self.pending_slot0_bytes.len());
        if self.pending_count() == SUPERBLOCK_BUCKETS {
            self.flush_superblock();
        }
    }

    fn flush_superblock(&mut self) {
        let count = self.pending_count();
        if count == 0 {
            return;
        }
        let first_end = self.pending_slot0_offsets[1];
        self.sb_first_bytes
            .extend_from_slice(&self.pending_slot0_bytes[0..first_end]);
        self.sb_first_offsets.push(self.sb_first_bytes.len() as u64);

        let first_stem = accession_stem_with_species_bytes(self.pending_slice(0));
        let last_stem = accession_stem_with_species_bytes(self.pending_slice(count - 1));
        let mut lcp = first_stem
            .iter()
            .zip(last_stem.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(255);
        for i in 0..count {
            let st = accession_stem_with_species_bytes(self.pending_slice(i));
            lcp = lcp.min(
                first_stem[..lcp]
                    .iter()
                    .zip(st.iter())
                    .take_while(|(a, b)| a == b)
                    .count(),
            );
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "lcp is explicitly clamped to <= 255"
        )]
        self.sb_lcp_lens.push(LcpSkipLen(lcp as u8));
        for i in 0..count {
            let stem = accession_stem_with_species_bytes(self.pending_slice(i));
            let suffix = stem.get(lcp..).unwrap_or(&[]);
            self.acc_bucket_fences
                .push(AsciiFenceKey64::from_suffix(suffix));
        }
        self.pending_slot0_bytes.clear();
        self.pending_slot0_offsets.clear();
        self.pending_slot0_offsets.push(0);
    }

    fn write_into<W: Write>(mut self, out: &mut W) -> anyhow::Result<()> {
        self.flush_superblock();
        write_pod_slice_io(out, &self.sb_lcp_lens)?;
        write_pod_slice_io(out, &self.sb_first_offsets)?;
        write_byte_slice_u64_io(out, &self.sb_first_bytes)?;
        write_pod_slice_io(out, &self.acc_bucket_fences)?;
        Ok(())
    }
}

struct ExternalAccMergeBatchState {
    acc_arena_sink: SpillByteSink,
    acc_bucket_offsets: Vec<u64>,
    acc_bucket_trigram_bloom: Vec<u64>,
    fence_builder: SuperblockFenceBuilder,
    acc_arena_bytes: u64,
    page_codec: HeaderPageCodec,
    batch_arena: Vec<u8>,
    batch_offsets: Vec<u32>,
    batch_seq_ids: Vec<u32>,
    batch_indices: Vec<u32>,
    seq_to_acc_slot: Vec<u32>,
    sorted_rank: usize,
}

impl ExternalAccMergeBatchState {
    fn new(dir: &std::path::Path, num_seqs: usize, page_codec: HeaderPageCodec) -> Self {
        let acc_arena_sink = SpillByteSink::new(Some(dir), num_seqs * 8);
        let num_buckets = num_seqs.div_ceil(ACC_BUCKET_SIZE);
        let batch_cap = num_seqs.clamp(1, MERGE_BATCH_SEQS);
        let mut batch_offsets = Vec::with_capacity(batch_cap + 1);
        batch_offsets.push(0u32);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "batch_cap <= MERGE_BATCH_SEQS (131,072 < u32::MAX)"
        )]
        let batch_indices: Vec<u32> = (0..(batch_cap as u32)).collect();
        Self {
            acc_arena_sink,
            acc_bucket_offsets: Vec::with_capacity(num_buckets + 1),
            acc_bucket_trigram_bloom: Vec::with_capacity(num_buckets),
            fence_builder: SuperblockFenceBuilder::with_bucket_capacity(num_buckets),
            acc_arena_bytes: 0,
            page_codec,
            batch_arena: Vec::with_capacity(batch_cap * 20),
            batch_offsets,
            batch_seq_ids: Vec::with_capacity(batch_cap),
            batch_indices,
            seq_to_acc_slot: vec![0u32; num_seqs],
            sorted_rank: 0,
        }
    }

    fn flush_batch(
        &mut self,
        species_map: &HashMap<
            SpeciesMnemonic,
            NonZeroU16,
            crate::metadata::accession::SpeciesBuildHasher,
        >,
        use_u24_seq_id: bool,
    ) -> anyhow::Result<()> {
        let count = self.batch_seq_ids.len();
        if count == 0 {
            return Ok(());
        }
        for bucket_slots in self.batch_indices[..count].chunks(ACC_BUCKET_SIZE) {
            let idx = bucket_slots[0] as usize;
            let acc = &self.batch_arena
                [self.batch_offsets[idx] as usize..self.batch_offsets[idx + 1] as usize];
            self.fence_builder.push_bucket_slot0(acc);
        }
        let encoded = StreamingMetadataBuilder::encode_bucket_batch(
            &self.batch_arena,
            &self.batch_offsets,
            &self.batch_indices[..count],
            Some(&self.batch_seq_ids),
            species_map,
            use_u24_seq_id,
            self.page_codec,
        )?;
        for (b, bloom) in encoded {
            self.acc_bucket_offsets.push(self.acc_arena_bytes);
            self.acc_bucket_trigram_bloom.push(bloom);
            self.acc_arena_bytes = self
                .acc_arena_bytes
                .checked_add(b.len() as u64)
                .ok_or_else(|| anyhow::anyhow!("acc_bucket_arena overflow"))?;
            self.acc_arena_sink.write_all(&b)?;
        }
        self.batch_arena.clear();
        self.batch_offsets.clear();
        self.batch_offsets.push(0);
        self.batch_seq_ids.clear();
        Ok(())
    }

    fn push_record(
        &mut self,
        rec: &AccRunRecord,
        species_map: &HashMap<
            SpeciesMnemonic,
            NonZeroU16,
            crate::metadata::accession::SpeciesBuildHasher,
        >,
        use_u24_seq_id: bool,
    ) -> anyhow::Result<()> {
        let bucket_idx = self.sorted_rank / ACC_BUCKET_SIZE;
        let slot_in_bucket = self.sorted_rank % ACC_BUCKET_SIZE;
        if let Ok(b_u32) = u32::try_from(bucket_idx)
            && let Ok(s_u32) = u32::try_from(slot_in_bucket)
            && let Some(slot_ref) = self.seq_to_acc_slot.get_mut(rec.seq_id as usize)
        {
            *slot_ref = (b_u32 << 7) | (s_u32 & 0x7F);
        }
        self.sorted_rank += 1;

        self.batch_arena.extend_from_slice(&rec.acc);
        self.batch_offsets
            .push(u32::try_from(self.batch_arena.len())?);
        self.batch_seq_ids.push(rec.seq_id);
        if self.batch_seq_ids.len() == MERGE_BATCH_SEQS {
            self.flush_batch(species_map, use_u24_seq_id)?;
        }
        Ok(())
    }

    fn finish_into<W: Write>(
        mut self,
        species_map: &HashMap<
            SpeciesMnemonic,
            NonZeroU16,
            crate::metadata::accession::SpeciesBuildHasher,
        >,
        use_u24_seq_id: bool,
        out: &mut W,
    ) -> anyhow::Result<()> {
        if !self.batch_seq_ids.is_empty() {
            self.flush_batch(species_map, use_u24_seq_id)?;
        }
        self.acc_bucket_offsets.push(self.acc_arena_bytes);

        write_pod_slice_io(out, &self.acc_bucket_offsets)?;
        drop(self.acc_bucket_offsets);
        self.fence_builder.write_into(out)?;
        write_pod_slice_io(out, &self.acc_bucket_trigram_bloom)?;
        drop(self.acc_bucket_trigram_bloom);

        self.acc_arena_sink.write_u64_prefixed_into(out)?;
        write_pod_slice_io(out, &self.seq_to_acc_slot)?;
        Ok(())
    }
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Test harness synthetic sequence counts and lengths"
)]
mod tests {
    use super::*;
    use crate::metadata::MetadataIndex;
    use pvault_core::types::SeqId;

    #[test]
    fn test_radix_multikey_sort_matches_lexicographic_order() {
        let mut accessions = vec![
            "UniRef100_A0A009IHW8".to_string(),
            "UniRef100_A0A009IHW8".to_string(),
            "UniRef100_A0A009IHW7".to_string(),
            "UniRef100_P12345".to_string(),
            "UniRef100_Q9Y6K9/1-120".to_string(),
            "UniRef100_Q9Y6K9/1-99".to_string(),
            "A".to_string(),
            "AB".to_string(),
            "ABC".to_string(),
            String::new(),
            "Z".to_string(),
        ];
        for i in 0..12_000u32 {
            accessions.push(format!(
                "UniRef100_A0A{:07X}_ECOLI",
                (i.wrapping_mul(2_654_435_761)) & 0xFF_FFFF
            ));
        }
        for _ in 0..4_200u32 {
            accessions.push("UniRef100_A0A009IHW8".to_string());
        }

        let mut arena = Vec::new();
        let mut offsets = vec![0u32];
        for acc in &accessions {
            arena.extend_from_slice(acc.as_bytes());
            offsets.push(u32::try_from(arena.len()).expect("arena fits in u32"));
        }

        let actual = sort_accessions_radix_multikey(&arena, &offsets, accessions.len() as u32);
        let mut expected: Vec<u32> = (0..(accessions.len() as u32)).collect();
        expected.sort_by(|&a, &b| {
            accessions[a as usize]
                .as_bytes()
                .cmp(accessions[b as usize].as_bytes())
                .then_with(|| a.cmp(&b))
        });

        assert_eq!(actual, expected);
    }

    #[test]
    fn test_radix_multikey_homogeneous_prefix_lcp_and_monotonic_run_bitmap() {
        let mut homo_accessions = Vec::with_capacity(4_000);
        for i in 0..4_000u32 {
            homo_accessions.push(format!(
                "UniRef100_MGYP{:08X}_METAG",
                i.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
            ));
        }
        let mut arena = Vec::new();
        let mut offsets = vec![0u32];
        for acc in &homo_accessions {
            arena.extend_from_slice(acc.as_bytes());
            offsets.push(u32::try_from(arena.len()).expect("arena fits in u32"));
        }
        let actual = sort_accessions_radix_multikey(&arena, &offsets, homo_accessions.len() as u32);
        let mut expected: Vec<u32> = (0..(homo_accessions.len() as u32)).collect();
        expected.sort_by(|&a, &b| {
            homo_accessions[a as usize]
                .as_bytes()
                .cmp(homo_accessions[b as usize].as_bytes())
                .then_with(|| a.cmp(&b))
        });
        assert_eq!(actual, expected);

        let mut run_bm = MonotonicRunBitmap::new();
        let mut ref_bm = RoaringBitmap::new();
        for &id in &[0u32, 1, 2, 3, 7, 10, 11, 12, 100, 101] {
            run_bm.push_monotonic(id);
            ref_bm.insert(id);
        }
        assert_eq!(run_bm.flush_and_as_bitmap(), &ref_bm);
    }

    #[test]
    fn test_external_run_budget_compacts_runs_when_ceiling_reached() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let budget = ExternalRunBudget {
            acc_run_seqs: NonZeroU32::new(4).expect("non-zero"),
            tax_run_pairs: NonZeroU32::new(4).expect("non-zero"),
            max_open_runs_per_kind: NonZeroU16::new(2).expect("non-zero"),
        };
        let mut builder =
            StreamingMetadataBuilder::new(HeaderPageCodec::Lz4).with_run_budget(tmp.path(), budget);

        let mut fams = CsrStringSpool::new();
        let _ = fams.push("Fam0", Some(tmp.path()))?;
        let _ = fams.push("Fam1", Some(tmp.path()))?;
        let fam0 = FamilyId::new(0).expect("valid FamilyId");
        let fam1 = FamilyId::new(1).expect("valid FamilyId");

        for i in 0..25u32 {
            let acc = format!("UniRef100_P{:05}_HUMAN", 25 - i);
            let tid_val = 9606 + (i % 3);
            let desc = format!(
                "Protein description {i} n=1 Tax=Organism_{} TaxID={tid_val} RepID={acc}",
                i % 3
            );
            let tax = TaxId::new(tid_val);
            let fam = if i % 2 == 0 { fam0 } else { fam1 };
            builder.push_sequence(&acc, &desc, tax, Some(fam), 100 + (i as u16))?;
            assert!(
                builder.acc_runs.len() < 2,
                "acc_runs should compact at ceiling=2, got {}",
                builder.acc_runs.len()
            );
            assert!(
                builder.facets.tax_runs.len() < 2,
                "tax_runs should compact at ceiling=2, got {}",
                builder.facets.tax_runs.len()
            );
            assert!(
                builder.facets.family_runs.len() < 2,
                "family_runs should compact at ceiling=2, got {}",
                builder.facets.family_runs.len()
            );
        }

        let bytes = builder.finish(fams)?;
        let idx = MetadataIndex::from_bytes(&bytes)?;
        for i in 0..25u32 {
            let acc = format!("UniRef100_P{:05}_HUMAN", 25 - i);
            let tid_val = 9606 + (i % 3);
            let expected_desc = format!(
                "Protein description {i} n=1 Tax=Organism_{} TaxID={tid_val} RepID={acc}",
                i % 3
            );
            let seq_id = SeqId::new(i).expect("valid SeqId");
            assert_eq!(idx.lookup_accession(&acc), Some(seq_id));
            assert_eq!(idx.get_accession(seq_id)?.as_str(), acc);
            assert_eq!(idx.get_description(seq_id)?.as_str(), expected_desc);
            assert_eq!(
                idx.tax_organism_name(TaxId::new(tid_val).expect("valid TaxId")),
                Some(format!("Organism_{}", i % 3).as_str())
            );
        }
        assert_eq!(idx.bitmap_for_family(fam0).expect("fam0 bitmap").len(), 13);
        assert_eq!(idx.bitmap_for_family(fam1).expect("fam1 bitmap").len(), 12);
        Ok(())
    }

    #[test]
    fn test_species_interning_page_slots_and_pre_decomposed_equivalence() -> anyhow::Result<()> {
        let mut b1 = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        let mut b2 = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);

        // Generate > 200 distinct species mnemonics so we exercise both 1-byte (1..=127)
        // and 2-byte (128..=32,767) species_id varints in both PageSlot and accession_index!
        for i in 0..300u32 {
            let sp = format!("SP{i:03}");
            let acc = format!("UniRef100_A0A{i:04}_{sp}/1-150");
            let desc = match i % 4 {
                0 => format!(
                    "Member {i} n=1 Tax=Taxon_{i} TaxID={} RepID={acc}",
                    1000 + i
                ),
                1 => format!(
                    "Member {i} Tax=Taxon_{i} TaxID={} RepID=A0A{i:04}_{sp}/1-150",
                    1000 + i
                ),
                2 => format!("SwissProt {i} OS=Org_{i} OX={} GN=gene{i}", 1000 + i),
                _ => format!("Plain description {i}"),
            };
            let tax = TaxId::new(1000 + i);
            let pre = PreDecomposedMemberMeta::from_member(&acc, &desc, tax);
            b1.push_sequence(&acc, &desc, tax, None, 150)?;
            b2.push_sequence_pre_decomposed(&acc, &pre, &desc, tax, None, 150)?;
        }

        let bytes1 = b1.finish(CsrStringSpool::new())?;
        let bytes2 = b2.finish(CsrStringSpool::new())?;
        assert_eq!(
            bytes1, bytes2,
            "push_sequence_pre_decomposed must produce bit-identical Section 4 bytes to push_sequence"
        );

        let idx = MetadataIndex::from_bytes(&bytes1)?;
        for i in 0..300u32 {
            let sp = format!("SP{i:03}");
            let acc = format!("UniRef100_A0A{i:04}_{sp}/1-150");
            let expected_desc = match i % 4 {
                0 => format!(
                    "Member {i} n=1 Tax=Taxon_{i} TaxID={} RepID={acc}",
                    1000 + i
                ),
                1 => format!(
                    "Member {i} Tax=Taxon_{i} TaxID={} RepID=A0A{i:04}_{sp}/1-150",
                    1000 + i
                ),
                2 => format!("SwissProt {i} OS=Org_{i} OX={} GN=gene{i}", 1000 + i),
                _ => format!("Plain description {i}"),
            };
            let seq_id = SeqId::new(i).expect("valid SeqId");
            assert_eq!(idx.lookup_accession(&acc), Some(seq_id));
            assert_eq!(idx.get_accession(seq_id)?, acc);
            assert_eq!(idx.get_description(seq_id)?, expected_desc);
        }
        Ok(())
    }

    #[test]
    fn test_sorted_stem_join_cursor_boundary_and_gap_invariants() -> anyhow::Result<()> {
        use crate::metadata::{SortedStemJoinCursor, SpeciesNamespacePresence};

        // 1. Bare versioned accessions -> SpeciesNamespacePresence::Absent
        let mut bare_builder = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        bare_builder.push_sequence("A0A001.1/1-80", "desc", None, None, 80)?;
        bare_builder.push_sequence("P04637.1/95-288", "desc", None, None, 194)?;
        let bare_idx = MetadataIndex::from_bytes(&bare_builder.finish(CsrStringSpool::new())?)?;
        assert_eq!(
            bare_idx.species_namespace_presence(),
            SpeciesNamespacePresence::Absent
        );

        // 2. Multi-bucket index (> 400 sequences across > 3 buckets of 128) with:
        //    - Boundary-straddling stem ("P04637_HUMAN" with 160 domain slices spanning bucket b and b+1)
        //    - Prefix-overlapping stems ("P04637", "P046370_MOUSE", "P04637_HUMAN")
        //    - Inter-bucket gaps
        let mut b = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        let mut all_accs = Vec::new();
        for i in 0..90u32 {
            all_accs.push(format!("A{:05}_ECOLI/{}-{}", i * 2, 1, 50));
        }
        all_accs.push("P04637/1-393".to_string());
        for d in 0..160u32 {
            let start = 1 + d;
            let end = start + 40;
            all_accs.push(format!("P04637_HUMAN/{start}-{end}"));
        }
        all_accs.push("P046370_MOUSE/10-110".to_string());
        for i in 0..150u32 {
            all_accs.push(format!("Q{:05}_RAT/5-95", i * 3));
        }

        for acc in &all_accs {
            b.push_sequence(acc, "d", TaxId::new(9606), None, 50)?;
        }
        let idx = MetadataIndex::from_bytes(&b.finish(CsrStringSpool::new())?)?;
        assert_eq!(
            idx.species_namespace_presence(),
            SpeciesNamespacePresence::Present
        );
        assert!(idx.bucket_count() >= 3);

        for (seq_idx, acc) in all_accs.iter().enumerate() {
            let expected_sid = SeqId::new(seq_idx as u32).expect("valid SeqId");
            assert_eq!(idx.lookup_accession(acc), Some(expected_sid));
        }

        let probes = [
            "A00000_ECOLI",
            "A00001_MISSING", // intra-bucket miss
            "A00040_ECOLI",
            "A00178_ECOLI",
            "B99999_GAP",    // inter-bucket gap miss
            "M00000_GAP",    // consecutive gap miss in same gap
            "P04637", // prefix matching P04637, P046370_MOUSE, and 160x P04637_HUMAN across buckets
            "P04637", // duplicate probe (tests lower-bound slot_cursor retention)
            "P046370", // prefix-extension probe after P04637
            "P046370_MOUSE", // exact stem+species after prefix probe
            "P04637_HUMAN", // straddling stem across bucket boundary
            "P99999_GAP", // gap miss after multi-bucket overflow
            "Q00000_RAT",
            "Q00120_RAT",
            "Z99999_PAST_END", // past-end miss
            "A00002_ECOLI",    // non-monotonic reset fallback
            "P04637_HUMAN",    // re-query after non-monotonic reset
        ];

        let limit = NonZeroU32::new(512).expect("non-zero");
        let mut cursor = SortedStemJoinCursor::new(&idx);

        for probe in probes {
            let mut expected = Vec::new();
            SortedStemJoinCursor::new(&idx).scan_stem_matches(probe, limit, |e| {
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

            assert_eq!(
                actual, expected,
                "SortedStemJoinCursor mismatch on probe '{probe}'"
            );
        }
        Ok(())
    }

    #[test]
    fn test_lookup_accession_stem_uniref_prefix_symmetry() -> anyhow::Result<()> {
        let mut b = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        b.push_sequence(
            "P00533_HUMAN/712-979",
            "EGFR kinase",
            TaxId::new(9606),
            None,
            268,
        )?;
        b.push_sequence(
            "UniRef100_C5CXH0",
            "Uncharacterized",
            TaxId::new(562),
            None,
            435,
        )?;
        b.push_sequence("UniRef100_Q0CJC7", "PGMD", TaxId::new(9606), None, 255)?;
        let idx = MetadataIndex::from_bytes(&b.finish(CsrStringSpool::new())?)?;
        let lim = NonZeroU32::new(8).expect("non-zero");

        // Bare .p3d stem resolves UniRef100_ prefixed entry in .pvault
        let c5_hits = idx.lookup_accession_stem("C5CXH0", lim);
        assert_eq!(c5_hits.len(), 1);
        assert_eq!(c5_hits[0].1, "UniRef100_C5CXH0");

        let q0_hits = idx.lookup_accession_stem("Q0CJC7", lim);
        assert_eq!(q0_hits.len(), 1);
        assert_eq!(q0_hits[0].1, "UniRef100_Q0CJC7");

        // UniRef100_ prefixed query resolves bare Pfam stem
        let egfr_hits = idx.lookup_accession_stem("UniRef100_P00533", lim);
        assert_eq!(egfr_hits.len(), 1);
        assert_eq!(egfr_hits[0].1, "P00533_HUMAN/712-979");

        // Shorter non-delimited prefixes must NOT falsely match longer alphanumeric stems
        assert!(idx.lookup_accession_stem("C5CXH", lim).is_empty());
        assert!(idx.lookup_accession_stem("P0053", lim).is_empty());
        assert!(idx.lookup_accession_stem("UniRef100_C5CXH", lim).is_empty());
        Ok(())
    }

    #[test]
    fn test_lookup_all_accessions_straddling_bucket_boundary() -> anyhow::Result<()> {
        let mut b = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        // Push 126 unique accessions (slots 0..=125 of bucket 0)
        for i in 0..126_u32 {
            b.push_sequence(&format!("A{i:05}"), "desc", None, None, 100)?;
        }
        // Push 5 duplicate accessions for "P00533" straddling the 128-entry bucket boundary
        // (slots 126, 127 of bucket 0 and slots 0, 1, 2 of bucket 1)
        for _ in 0..5 {
            b.push_sequence("P00533", "EGFR", TaxId::new(9606), None, 300)?;
        }
        // Push 135 duplicate accessions for "P04637" spanning more than a full 128-entry bucket
        for _ in 0..135 {
            b.push_sequence("P04637", "TP53", TaxId::new(9606), None, 393)?;
        }
        for i in 0..20_u32 {
            b.push_sequence(&format!("Z{i:05}"), "tail", None, None, 100)?;
        }
        let idx = MetadataIndex::from_bytes(&b.finish(CsrStringSpool::new())?)?;

        let p00533_hits = idx.lookup_all_accessions("P00533");
        assert_eq!(p00533_hits.len(), 5);
        let expected_p00533: Vec<SeqId> = (126..131).filter_map(SeqId::new).collect();
        assert_eq!(p00533_hits, expected_p00533);

        let p04637_hits = idx.lookup_all_accessions("P04637");
        assert_eq!(p04637_hits.len(), 135);
        let expected_p04637: Vec<SeqId> = (131..266).filter_map(SeqId::new).collect();
        assert_eq!(p04637_hits, expected_p04637);
        Ok(())
    }

    #[test]
    fn test_zero_taxonomy_elision_empty_desc_and_lazy_pe_unknown() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;

        // 1. All-unannotated vault: 0 taxonomy keys, 0 descriptions, 100% ProteinExistence::Unknown
        let mut empty_b = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        empty_b.set_spool_dir(tmp.path());
        for i in 0..1_500u32 {
            empty_b.push_sequence(&format!("MGYP{i:08}"), "", None, None, 120)?;
        }
        let empty_bytes = empty_b.finish(CsrStringSpool::new())?;
        let empty_idx = MetadataIndex::from_bytes(&empty_bytes)?;
        assert!(!empty_idx.has_seq_tax_sidecar());
        assert_eq!(empty_idx.tax_dir_count(), 0);
        for i in [0u32, 1, 127, 128, 1_499] {
            let sid = SeqId::new(i).expect("valid SeqId");
            assert_eq!(empty_idx.seq_tax_rank_idx(i), None);
            assert_eq!(empty_idx.seq_tax_id(sid), None);
            assert_eq!(empty_idx.get_description(sid)?, "");
        }
        assert_eq!(
            empty_idx.bitmap_for_pe(ProteinExistence::Unknown).len(),
            1_500
        );

        // 2. Mid-stream transition from leading empty pages / leading zero TaxId / Unknown PE
        let mut mixed_b = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        mixed_b.set_spool_dir(tmp.path());
        for i in 0..300u32 {
            mixed_b.push_sequence(&format!("ENV{i:06}"), "", None, None, 100)?;
        }
        mixed_b.push_sequence(
            "sp|P04637|P53_HUMAN",
            "Cellular tumor antigen p53 OS=Homo sapiens OX=9606 GN=TP53 PE=1 SV=4",
            TaxId::new(9606),
            None,
            393,
        )?;
        for i in 301..450u32 {
            mixed_b.push_sequence(&format!("ENV{i:06}"), "", None, None, 100)?;
        }
        let mixed_bytes = mixed_b.finish(CsrStringSpool::new())?;
        let mixed_idx = MetadataIndex::from_bytes(&mixed_bytes)?;
        assert!(mixed_idx.has_seq_tax_sidecar());
        assert_eq!(mixed_idx.tax_dir_count(), 1);
        for i in 0..300u32 {
            let sid = SeqId::new(i).expect("valid SeqId");
            assert_eq!(mixed_idx.seq_tax_id(sid), None);
            assert_eq!(mixed_idx.get_description(sid)?, "");
        }
        let p53_sid = SeqId::new(300).expect("valid SeqId");
        assert_eq!(mixed_idx.seq_tax_id(p53_sid), TaxId::new(9606));
        assert_eq!(
            mixed_idx.get_description(p53_sid)?,
            "Cellular tumor antigen p53 OS=Homo sapiens OX=9606 GN=TP53 PE=1 SV=4"
        );
        assert!(
            mixed_idx
                .bitmap_for_pe(ProteinExistence::ProteinLevel)
                .contains(300)
        );
        let unknown_bm = mixed_idx.bitmap_for_pe(ProteinExistence::Unknown);
        assert_eq!(unknown_bm.len(), 449);
        assert!(unknown_bm.contains(0));
        assert!(unknown_bm.contains(299));
        assert!(!unknown_bm.contains(300));
        assert!(unknown_bm.contains(301));
        assert!(unknown_bm.contains(449));
        Ok(())
    }

    #[test]
    fn test_facet_spooler_leading_zero_tax_backfill_across_spool_threshold() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let mut large_b = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        large_b.set_spool_dir(tmp.path());
        let batch_accs: Vec<String> = (0..66_000u32).map(|i| format!("S{i:06}")).collect();
        let mut resolved_slots = Vec::with_capacity(batch_accs.len());
        let empty_meta = PreDecomposedMemberMeta::from_member("S000000", "", None);
        for acc in &batch_accs {
            resolved_slots.push(large_b.stage_sequence_for_page_batch(
                acc,
                &empty_meta,
                "",
                None,
                None,
                100,
            )?);
        }
        large_b.flush_resolved_page_batch(&resolved_slots)?;
        large_b.push_sequence(
            "sp|P00533|EGFR_HUMAN",
            "Epidermal growth factor receptor OS=Homo sapiens OX=9606 GN=EGFR PE=1 SV=2",
            TaxId::new(9606),
            None,
            1210,
        )?;
        let large_bytes = large_b.finish(CsrStringSpool::new())?;
        let large_idx = MetadataIndex::from_bytes(&large_bytes)?;
        assert!(large_idx.has_seq_tax_sidecar());
        assert_eq!(large_idx.seq_tax_id(SeqId::new(0).unwrap()), None);
        assert_eq!(large_idx.seq_tax_id(SeqId::new(65_999).unwrap()), None);
        assert_eq!(
            large_idx.seq_tax_id(SeqId::new(66_000).unwrap()),
            TaxId::new(9606)
        );
        assert_eq!(large_idx.get_description(SeqId::new(0).unwrap())?, "");
        assert_eq!(large_idx.get_description(SeqId::new(65_999).unwrap())?, "");
        assert_eq!(
            large_idx.get_description(SeqId::new(66_000).unwrap())?,
            "Epidermal growth factor receptor OS=Homo sapiens OX=9606 GN=EGFR PE=1 SV=2"
        );
        Ok(())
    }

    #[test]
    fn test_monotonic_run_bitmap_bitmap_store_promotion_and_non_run() {
        let mut mrb = MonotonicRunBitmap::new();
        // Insert 5,000 non-consecutive elements in container 0 to cross ROARING_ARRAY_LIMIT (4,096)
        for i in 0..5_000u32 {
            mrb.push_monotonic(i * 2);
        }
        // Also insert short and long ranges in container 0 and across into container 1
        mrb.push_monotonic_range(10_000..10_020);
        mrb.push_monotonic_range(11_000..12_000);
        mrb.push_monotonic_range(65_500..65_600);
        let mut bm = mrb.into_bitmap();
        assert_eq!(bm.len(), 5_000 + 20 + 1_000 + 100);
        // Must have zero Run containers (remove_run_compression returns false when none exist)
        assert!(!bm.remove_run_compression());

        // Full 65,536 container via push_monotonic_range must also remain non-Run
        let mut full_mrb = MonotonicRunBitmap::new();
        full_mrb.push_monotonic_range(0..65_536);
        let mut full_bm = full_mrb.into_bitmap();
        assert_eq!(full_bm.len(), 65_536);
        assert!(!full_bm.remove_run_compression());
    }

    static GLOBAL_UNIPROT_REF_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn test_lookup_accession_stem_symmetric_o_log_b_and_delimiter_guards() -> anyhow::Result<()> {
        use crate::config::QueryBudgetScope;

        let _ref_lock = GLOBAL_UNIPROT_REF_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut b = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        b.push_sequence("sp|P00533|EGFR_HUMAN", "EGFR", TaxId::new(9606), None, 1210)?;
        b.push_sequence(
            "tr|Q5YFH4|Q5YFH4_9VIRU/5-141",
            "Viral",
            TaxId::new(10239),
            None,
            137,
        )?;
        b.push_sequence("UniRef100_C5CXH0", "Unchar", TaxId::new(562), None, 435)?;
        b.push_sequence("P0053_HUMAN", "Decoy", TaxId::new(9606), None, 100)?;
        b.push_sequence(
            "sp|P99999|P0053_HUMAN",
            "PipeDecoy",
            TaxId::new(9606),
            None,
            100,
        )?;
        b.push_sequence("EGFR_MOUSE/10-50", "MouseDom", TaxId::new(10090), None, 41)?;
        let idx = MetadataIndex::from_bytes(&b.finish(CsrStringSpool::new())?)?;

        let _scope = QueryBudgetScope::enter();
        // Cross-format symmetric O(log B) resolution with NonZeroU32::MAX (must scan 0 buckets)
        for (probe, expected_acc) in [
            ("P00533", "sp|P00533|EGFR_HUMAN"),
            ("P00533.2/712-979", "sp|P00533|EGFR_HUMAN"),
            ("P00533_HUMAN", "sp|P00533|EGFR_HUMAN"),
            ("UniRef100_P00533", "sp|P00533|EGFR_HUMAN"),
            ("sp|P00533|EGFR_HUMAN", "sp|P00533|EGFR_HUMAN"),
            ("Q5YFH4", "tr|Q5YFH4|Q5YFH4_9VIRU/5-141"),
            ("UniRef100_Q5YFH4", "tr|Q5YFH4|Q5YFH4_9VIRU/5-141"),
            (
                "tr|Q5YFH4|Q5YFH4_9VIRU/5-141",
                "tr|Q5YFH4|Q5YFH4_9VIRU/5-141",
            ),
            ("C5CXH0", "UniRef100_C5CXH0"),
            ("sp|C5CXH0|C5CXH0_ECOLI", "UniRef100_C5CXH0"),
            ("sp|Q01279|EGFR_MOUSE", "EGFR_MOUSE/10-50"),
        ] {
            let hits = idx.lookup_accession_stem(probe, NonZeroU32::MAX);
            assert!(
                hits.iter().any(|(_, a)| a == expected_acc),
                "expected '{expected_acc}' for probe '{probe}', got {hits:?}"
            );
            let fast_hits = idx.lookup_accession_stem_fast(probe, NonZeroU32::MAX);
            assert!(
                fast_hits.iter().any(|(_, a)| a == expected_acc),
                "expected fast '{expected_acc}' for probe '{probe}', got {fast_hits:?}"
            );
        }

        // Missing canonical accession (even lowercase) must scan 0 buckets
        for missing in ["P80972", "p80972", "UniRef100_P80972"] {
            assert!(
                idx.lookup_accession_stem(missing, NonZeroU32::MAX)
                    .is_empty()
            );
        }

        // Namespace-prefix-only and trailing-delimiter queries must return empty with 0 buckets
        for bad in [
            "",
            "   ",
            "UniRef100_",
            "UniRef90_",
            "UniRef50_",
            "sp|",
            "tr|",
            "sp||",
            "P0053_",
            "P0053|",
        ] {
            assert!(
                idx.lookup_accession_stem(bad, NonZeroU32::MAX).is_empty(),
                "expected empty for degenerate/trailing-delimiter query '{bad}'"
            );
        }
        assert_eq!(
            QueryBudgetScope::accumulate_accession_buckets(0),
            0,
            "all O(log B) symmetric, missing canonical, and degenerate probes must scan 0 buckets"
        );
        Ok(())
    }

    #[test]
    fn test_lookup_accession_stem_10char_alphanumeric_collision_crowding() -> anyhow::Result<()> {
        use crate::config::QueryBudgetScope;

        let mut b = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        // 200 10-char entries sorting strictly before '|' (0x7C) and '_' (0x5F)
        for i in 0..200u32 {
            b.push_sequence(
                &format!("tr|A0A001{i:04}|DEC{i:04}_BACT/1-40"),
                "d",
                None,
                None,
                40,
            )?;
            b.push_sequence(&format!("A0A001{i:04}/1-40"), "d", None, None, 40)?;
        }
        b.push_sequence("tr|A0A001|A0A001_ECOLI/1-50", "target_pipe", None, None, 50)?;
        b.push_sequence("A0A001_ECOLI/1-50", "target_bare", None, None, 50)?;
        let idx = MetadataIndex::from_bytes(&b.finish(CsrStringSpool::new())?)?;

        let _scope = QueryBudgetScope::enter();
        let hits = idx.lookup_accession_stem_fast("A0A001", NonZeroU32::new(8).expect("nz"));
        let accs: Vec<&str> = hits.iter().map(|(_, a)| a.as_str()).collect();
        assert!(
            accs.contains(&"tr|A0A001|A0A001_ECOLI/1-50"),
            "got {accs:?}"
        );
        assert!(accs.contains(&"A0A001_ECOLI/1-50"), "got {accs:?}");
        assert_eq!(
            accs.len(),
            2,
            "must not match any 10-char collision decoy: {accs:?}"
        );
        assert_eq!(QueryBudgetScope::accumulate_accession_buckets(0), 0);
        Ok(())
    }

    fn build_66_bucket_mixed_pipe_test_index() -> anyhow::Result<MetadataIndex> {
        let mut b = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        for i in 0..8_440u32 {
            b.push_sequence(
                &format!("tr|Z9{i:04}|BG{i:04}_ECOLI/1-50"),
                "bg",
                None,
                None,
                50,
            )?;
        }
        b.push_sequence("sp|P00533|EGFR_HUMAN", "EGFR", TaxId::new(9606), None, 1210)?;
        b.push_sequence(
            "sp|P0C0S8|H2AC11_HUMAN",
            "H2AC11",
            TaxId::new(9606),
            None,
            130,
        )?;
        b.push_sequence("UniRef100_C5CXH0", "U100", TaxId::new(562), None, 435)?;
        let idx = MetadataIndex::from_bytes(&b.finish(CsrStringSpool::new())?)?;
        assert!(
            idx.bucket_count() > 64,
            "need > 64 buckets, got {}",
            idx.bucket_count()
        );
        assert!(!idx.is_exclusively_uniref100());
        Ok(idx)
    }

    #[test]
    fn test_multi_bucket_pipe_scan_guards_and_uniref100_fast_path() -> anyhow::Result<()> {
        use crate::config::QueryBudgetScope;
        use crate::metadata::{UniProtReferenceTable, set_global_uniprot_reference};

        struct ResetGlobalRef;
        impl Drop for ResetGlobalRef {
            fn drop(&mut self) {
                set_global_uniprot_reference(None);
            }
        }
        let _ref_lock = GLOBAL_UNIPROT_REF_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _reset = ResetGlobalRef;
        set_global_uniprot_reference(None);

        let idx = build_66_bucket_mixed_pipe_test_index()?;

        // 1. lookup_accession_stem_fast (> 64 buckets): resolves canonical sp|/UniRef in O(log B)
        //    with 0 scanned buckets, and skips pipe-entry scan for bare EGFR_HUMAN.
        {
            let _scope = QueryBudgetScope::enter();
            assert_eq!(
                idx.lookup_accession_stem_fast("P00533", NonZeroU32::MIN)[0].1,
                "sp|P00533|EGFR_HUMAN"
            );
            assert_eq!(
                idx.lookup_accession_stem_fast("C5CXH0", NonZeroU32::MIN)[0].1,
                "UniRef100_C5CXH0"
            );
            assert!(
                idx.lookup_accession_stem_fast("EGFR_HUMAN", NonZeroU32::MIN)
                    .is_empty()
            );
            assert_eq!(QueryBudgetScope::accumulate_accession_buckets(0), 0);
        }

        // 2. Vault exceeding pipe ceiling (simulated via ceiling=16 < 66 buckets):
        //    missing/non-UniProt IDs and bare entry names scan 0 buckets; canonical IDs resolve O(log B).
        {
            let _scope = QueryBudgetScope::enter();
            assert_eq!(
                idx.lookup_accession_stem_with_pipe_ceiling("P00533", NonZeroU32::MAX, 16)[0].1,
                "sp|P00533|EGFR_HUMAN"
            );
            for miss in [
                "UPI0000123456",
                "MGYP000123456",
                "BGC0001234",
                "UNKNOWN_ENTRY",
                "EGFR_HUMAN",
            ] {
                assert!(
                    idx.lookup_accession_stem_with_pipe_ceiling(miss, NonZeroU32::MAX, 16)
                        .is_empty()
                );
            }
            assert_eq!(QueryBudgetScope::accumulate_accession_buckets(0), 0);
        }

        // 3. global_uniprot_reference() translates EGFR_HUMAN -> P00533 in O(log B) with 0 scanned buckets
        //    even on vaults exceeding the pipe-scan ceiling.
        {
            let dat = concat!(
                "ID   EGFR_HUMAN              Reviewed;        1210 AA.\n",
                "AC   P00533;\n",
                "GN   Name=EGFR;\n",
                "OX   NCBI_TaxID=9606;\n",
                "PE   1: Evidence at protein level;\n",
                "//\n"
            );
            let mut ref_tbl = UniProtReferenceTable::new();
            ref_tbl.parse_sprot_dat_reader(dat.as_bytes())?;
            set_global_uniprot_reference(Some(std::sync::Arc::new(ref_tbl)));

            let _scope = QueryBudgetScope::enter();
            let hits =
                idx.lookup_accession_stem_with_pipe_ceiling("EGFR_HUMAN", NonZeroU32::MAX, 16);
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].1, "sp|P00533|EGFR_HUMAN");
            for bad_trailing in ["P00533_", "EGFR_HUMAN_", "UniRef100_P00533_"] {
                assert!(
                    idx.lookup_accession_stem_with_pipe_ceiling(bad_trailing, NonZeroU32::MAX, 16)
                        .is_empty(),
                    "trailing-delimiter query '{bad_trailing}' must not match via global_uniprot_reference"
                );
            }
            assert_eq!(QueryBudgetScope::accumulate_accession_buckets(0), 0);
        }

        // 4. Zero-alloc is_exclusively_uniref100() with species-decomposed UniRef100_HUMAN tail
        let mut u_only = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        for i in 0..200u32 {
            u_only.push_sequence(&format!("UniRef100_A0A{i:03}"), "u", None, None, 100)?;
        }
        u_only.push_sequence("UniRef100_HUMAN", "sp_tail", None, None, 100)?;
        let u_idx = MetadataIndex::from_bytes(&u_only.finish(CsrStringSpool::new())?)?;
        assert!(u_idx.is_exclusively_uniref100());
        let _scope = QueryBudgetScope::enter();
        assert_eq!(
            u_idx.lookup_accession_stem("sp|A0A005|TEST_HUMAN", NonZeroU32::MIN)[0].1,
            "UniRef100_A0A005"
        );
        assert_eq!(QueryBudgetScope::accumulate_accession_buckets(0), 0);
        Ok(())
    }

    #[test]
    fn test_prefix_monotonicity_subset_monotonicity_and_cumulative_budget_infallibility()
    -> anyhow::Result<()> {
        use crate::config::QueryBudgetScope;
        use crate::metadata::set_global_uniprot_reference;

        let _ref_lock = GLOBAL_UNIPROT_REF_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        set_global_uniprot_reference(None);
        let idx = build_66_bucket_mixed_pipe_test_index()?;

        // 1. Compact vault (66 <= 8,192): EGFR_HUMAN resolves even when cumulative QueryBudgetScope
        //    already exceeds 8,192 buckets (zero silent truncation / OR commutativity).
        {
            let _scope = QueryBudgetScope::enter();
            let _ = QueryBudgetScope::accumulate_accession_buckets(20_000);
            let hits = idx.lookup_accession_stem("EGFR_HUMAN", NonZeroU32::MAX);
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].1, "sp|P00533|EGFR_HUMAN");

            // bitmap_for_accession_prefix prefix monotonicity across 6-char HGNC H2AC11 boundary
            let bm5 = idx.bitmap_for_accession_prefix("H2AC1", None);
            let bm6 = idx.bitmap_for_accession_prefix("H2AC11", None);
            let bm7 = idx.bitmap_for_accession_prefix("H2AC11_", None);
            assert_eq!(
                bm6.len(),
                1,
                "6-char HGNC prefix H2AC11 must match sp|P0C0S8|H2AC11_HUMAN"
            );
            assert!(bm7.is_subset(&bm6) && bm6.is_subset(&bm5));
            assert_eq!(bm7, bm6);
        }

        // 2. Vault-constant subset monotonicity on large vaults (ceiling=16 < 66 buckets):
        //    candidates = Some(c) is ALWAYS strictly equal to (candidates = None) & c with 0 buckets scanned.
        {
            let _scope = QueryBudgetScope::enter();
            let all_unfiltered =
                idx.bitmap_for_accession_prefix_with_pipe_ceiling("EGFR", None, 16);
            let mut single_cand = RoaringBitmap::new();
            single_cand.insert(8_440);
            let filtered =
                idx.bitmap_for_accession_prefix_with_pipe_ceiling("EGFR", Some(&single_cand), 16);
            assert!(all_unfiltered.is_empty());
            assert_eq!(filtered, &all_unfiltered & &single_cand);
            assert_eq!(QueryBudgetScope::accumulate_accession_buckets(0), 0);
        }
        Ok(())
    }
}
