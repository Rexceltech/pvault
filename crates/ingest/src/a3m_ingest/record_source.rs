//! 3-Mode Quartet Corpus Sources & Zero-Copy Borrowed Record Resolution
//! (`pvault_ingest::a3m_ingest::record_source`).

use super::bucket_arena::BucketRecordArena;
use super::cigar_batch::CompactCigarRow;
use super::fasta_tsv::FlatHeaderSpan;
use super::orphan_headers::{
    HeaderStreamBatch, HeaderStreamCursor, OrphanHeaderStore, TaxMappingLookup,
    stream_headers_to_channel,
};
use super::quartet_types::{
    CompactIdIndex, CorpusSeqSpan, FfindexSpanDirectory, KeyedRecordStream, MAX_QUARTET_SEQ_LEN,
    MemberSeqId, PackedFfindexSpan, QuartetCorpusLimits, SpanSlot, SpoolPrecomputedBiophys,
    decode_unified_spool_record_full, decode_unified_spool_record_window, map_readonly_optional,
    trim_ffindex_record_bytes,
};
use super::{
    BorrowedHeaderView, has_ext_ci, parse_fasta_header_view,
    restore_special_residues_from_global_ref,
};
use core::num::NonZeroU16;
use pvault_core::biophysics::SeqBiophysOverflow;
use pvault_core::types::{RawSeqBiophys, Residue, SequenceTermini, TaxId, VaultEntityKind};
use pvault_storage::writer::{
    CuratedSignalPeptideMode, clamp_str_to_u16_char_boundary, resolve_member_sp_override,
};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) struct InMemoryQuartetCorpus {
    pub(crate) hdr_arena: String,
    pub(crate) hdr_spans: Vec<FlatHeaderSpan>,
    pub(crate) hdr_index: CompactIdIndex,
    pub(crate) seq_arena: Vec<Residue>,
    pub(crate) seq_spans: Vec<CorpusSeqSpan>,
    pub(crate) seq_index: CompactIdIndex,
    pub(crate) skipped_oversize: u64,
}

impl InMemoryQuartetCorpus {
    pub(crate) fn new_empty(seq_hint: usize, hdr_hint: usize, limits: QuartetCorpusLimits) -> Self {
        let init_seq_cap = seq_hint.min(limits.max_in_memory_arena_bytes / 2);
        let init_hdr_cap = hdr_hint.min(limits.max_in_memory_arena_bytes / 4);
        let init_spans_cap = (init_seq_cap / 96)
            .max(1024)
            .min(limits.max_dense_mem_id as usize)
            .min(limits.max_in_memory_arena_bytes / 64);
        Self {
            hdr_arena: String::with_capacity(init_hdr_cap),
            hdr_spans: Vec::with_capacity(init_spans_cap),
            hdr_index: CompactIdIndex::with_capacity(init_spans_cap),
            seq_arena: Vec::with_capacity(init_seq_cap),
            seq_spans: Vec::with_capacity(init_spans_cap),
            seq_index: CompactIdIndex::with_capacity(init_spans_cap),
            skipped_oversize: 0,
        }
    }

    #[inline]
    fn would_exceed(&self, mid: u32, extra_bytes: usize, limits: QuartetCorpusLimits) -> bool {
        let projected = self
            .hdr_arena
            .len()
            .saturating_add(self.seq_arena.len())
            .saturating_add(extra_bytes)
            .saturating_add((self.hdr_spans.len() + self.seq_spans.len() + 2).saturating_mul(16))
            .saturating_add(self.hdr_index.byte_footprint())
            .saturating_add(self.seq_index.byte_footprint());
        mid > limits.max_dense_mem_id || projected > limits.max_in_memory_arena_bytes
    }

    pub(crate) fn push_header(
        &mut self,
        mid: u32,
        accession: &str,
        description: &str,
        tax_id: Option<TaxId>,
    ) -> anyhow::Result<()> {
        let (acc_str, acc_len) = clamp_str_to_u16_char_boundary(accession);
        let (desc_str, desc_len) = clamp_str_to_u16_char_boundary(description);
        let acc_start = self.hdr_arena.len() as u64;
        self.hdr_arena.push_str(acc_str);
        self.hdr_arena.push_str(desc_str);
        let slot = SpanSlot::from_index(self.hdr_spans.len())?;
        self.hdr_spans.push(FlatHeaderSpan {
            acc_start,
            acc_len,
            desc_len,
            tax_id,
        });
        self.hdr_index.insert(MemberSeqId(mid), slot);
        Ok(())
    }

    pub(crate) fn try_load(
        header_path: &Path,
        seq_path: &Path,
        limits: QuartetCorpusLimits,
    ) -> anyhow::Result<Option<Self>> {
        let raw_seq_len = std::fs::metadata(seq_path)
            .ok()
            .and_then(|m| usize::try_from(m.len()).ok())
            .unwrap_or(0);
        if raw_seq_len > limits.max_in_memory_arena_bytes {
            return Ok(None);
        }
        let seq_hint = if has_ext_ci(seq_path, "gz") {
            raw_seq_len.saturating_mul(4)
        } else {
            raw_seq_len
        };
        let raw_hdr_len = std::fs::metadata(header_path)
            .ok()
            .and_then(|m| usize::try_from(m.len()).ok())
            .unwrap_or(raw_seq_len / 2);
        let hdr_hint = if has_ext_ci(header_path, "gz") {
            raw_hdr_len.saturating_mul(4)
        } else {
            raw_hdr_len
        };

        let mut corpus = Self::new_empty(seq_hint, hdr_hint, limits);
        let (tx, rx) = std::sync::mpsc::sync_channel::<anyhow::Result<HeaderStreamBatch>>(8);
        std::thread::scope(|s| -> anyhow::Result<Option<Self>> {
            s.spawn(move || {
                let tx_owned = tx;
                stream_headers_to_channel(header_path, &tx_owned);
            });

            let mut hdr_cursor = HeaderStreamCursor::new(rx);
            let mut seq_reader = KeyedRecordStream::open(seq_path)?;
            let mut exceeded_limits = false;

            while let Some((mid, seq_raw)) = seq_reader.next_record()? {
                let _ = hdr_cursor.match_or_stash_each(mid, |hdr_mid, view, is_equal| {
                    let extra = view.accession.len()
                        + view.description.len()
                        + if is_equal { seq_raw.len() } else { 0 };
                    if corpus.would_exceed(hdr_mid, extra, limits) {
                        exceeded_limits = true;
                        return Ok(());
                    }
                    corpus.push_header(hdr_mid, view.accession, view.description, view.tax_id)
                })?;

                if exceeded_limits || corpus.would_exceed(mid, seq_raw.len(), limits) {
                    return Ok(None);
                }

                let offset_usize = corpus.seq_arena.len();
                let offset = offset_usize as u64;
                corpus.seq_arena.reserve(seq_raw.len());
                corpus
                    .seq_arena
                    .extend(seq_raw.iter().filter_map(|&b| Residue::from_ascii(b)));
                let parsed_len = corpus.seq_arena.len().saturating_sub(offset_usize);
                if parsed_len == 0 {
                    corpus.seq_arena.truncate(offset_usize);
                } else if parsed_len > MAX_QUARTET_SEQ_LEN {
                    corpus.seq_arena.truncate(offset_usize);
                    corpus.skipped_oversize += 1;
                } else if let Ok(len_u16) = u16::try_from(parsed_len)
                    && let Some(nz_len) = NonZeroU16::new(len_u16)
                {
                    let slot = SpanSlot::from_index(corpus.seq_spans.len())?;
                    corpus.seq_spans.push(CorpusSeqSpan {
                        offset,
                        len: nz_len,
                    });
                    corpus.seq_index.insert(MemberSeqId(mid), slot);
                }
            }

            hdr_cursor.drain_remaining(|rem_mid, view| {
                if exceeded_limits {
                    return Ok(());
                }
                let extra = view.accession.len() + view.description.len();
                if corpus.would_exceed(rem_mid, extra, limits) {
                    exceeded_limits = true;
                    return Ok(());
                }
                corpus.push_header(rem_mid, view.accession, view.description, view.tax_id)
            })?;

            if exceeded_limits {
                return Ok(None);
            }
            corpus.restore_special_residues_from_global_ref();
            Ok(Some(corpus))
        })
    }

    /// Post-drain `U`/`O` restoration pass (`INV-UNIPROT-SEC-PYL-RESTORE-8`): runs strictly after
    /// `hdr_cursor.drain_remaining(...)` so out-of-order headers are never silently missed.
    /// Fast-path returns immediately in $O(1)$ when no `UniProtReferenceTable` with `U`/`O` sites is active.
    fn restore_special_residues_from_global_ref(&mut self) {
        let Some(ref_table) = pvault_storage::metadata::global_uniprot_reference() else {
            return;
        };
        if !ref_table.has_special_residues() {
            return;
        }
        let hdr_arena = &self.hdr_arena;
        let hdr_spans = &self.hdr_spans;
        let hdr_index = &self.hdr_index;
        let seq_spans = &self.seq_spans;
        let seq_arena = &mut self.seq_arena;
        self.seq_index.for_each_entry(|mid, seq_slot| {
            let Some(sp) = seq_spans.get(seq_slot) else {
                return;
            };
            let s = usize::try_from(sp.offset).unwrap_or(usize::MAX);
            let e = s.saturating_add(usize::from(sp.len.get()));
            let Some(slice) = seq_arena.get_mut(s..e) else {
                return;
            };
            if !slice.contains(&Residue::X) {
                return;
            }
            if let Some(hdr_slot) = hdr_index.get(mid)
                && let Some(h) = hdr_spans.get(hdr_slot)
                && h.acc_len > 0
            {
                let as_ = usize::try_from(h.acc_start).unwrap_or(0);
                let ae = as_ + usize::from(h.acc_len);
                let de = ae + usize::from(h.desc_len);
                let acc = hdr_arena.get(as_..ae).unwrap_or("");
                let desc = hdr_arena.get(ae..de).unwrap_or("");
                ref_table.restore_special_residues_in_place(acc, desc, slice);
            }
        });
    }
}

/// Zero-copy `mmap`-backed `MMseqs2` `exprofiledb` `ffindex` corpus (`RM-83`, `Plan §1.3`).
pub(crate) struct DirectFfindexCorpus {
    header_path: std::path::PathBuf,
    seq_path: std::path::PathBuf,
    hdr_mmap: Option<memmap2::Mmap>,
    hdr_dir: FfindexSpanDirectory,
    seq_mmap: Option<memmap2::Mmap>,
    seq_dir: FfindexSpanDirectory,
    tax_mapping: Option<TaxMappingLookup>,
    visited_words: Vec<AtomicU64>,
    oversize_words: Vec<AtomicU64>,
    skipped_oversize: AtomicU64,
}

impl DirectFfindexCorpus {
    pub(crate) fn try_open(
        header_data: &Path,
        header_index: &Path,
        seq_data: &Path,
        seq_index: &Path,
        limits: QuartetCorpusLimits,
    ) -> anyhow::Result<Option<Self>> {
        if limits.max_in_memory_arena_bytes == 0 || limits.max_dense_mem_id == 0 {
            return Ok(None);
        }
        let seq_len = std::fs::metadata(seq_data).map_or(0, |m| m.len());
        let hdr_len = std::fs::metadata(header_data).map_or(0, |m| m.len());
        let seq_idx_len = std::fs::metadata(seq_index).map_or(0, |m| m.len());
        let hdr_idx_len = std::fs::metadata(header_index).map_or(0, |m| m.len());
        let working_set_bytes = seq_len
            .saturating_add(hdr_len)
            .saturating_add(seq_idx_len)
            .saturating_add(hdr_idx_len);
        if working_set_bytes > limits.max_in_memory_arena_bytes as u64 {
            return Ok(None);
        }
        let seq_mmap = map_readonly_optional(seq_data)?;
        let hdr_mmap = map_readonly_optional(header_data)?;
        let (seq_res, hdr_res) = rayon::join(
            || FfindexSpanDirectory::parse_from_index(seq_index, seq_len, limits.max_dense_mem_id),
            || {
                FfindexSpanDirectory::parse_from_index(
                    header_index,
                    hdr_len,
                    limits.max_dense_mem_id,
                )
            },
        );
        let (seq_dir, skipped_oversize_spans) = seq_res?;
        let (hdr_dir, _) = hdr_res?;
        let tax_mapping = TaxMappingLookup::open_optional(header_data)?;
        let num_words = seq_dir.max_member_id_bound().div_ceil(64);
        let visited_words = (0..num_words).map(|_| AtomicU64::new(0)).collect();
        let oversize_words = (0..num_words).map(|_| AtomicU64::new(0)).collect();
        Ok(Some(Self {
            header_path: header_data.to_path_buf(),
            seq_path: seq_data.to_path_buf(),
            hdr_mmap,
            hdr_dir,
            seq_mmap,
            seq_dir,
            tax_mapping,
            visited_words,
            oversize_words,
            skipped_oversize: AtomicU64::new(skipped_oversize_spans),
        }))
    }

    pub(crate) fn record_inline_input_artifacts(&self) {
        rayon::join(
            || {
                if !pvault_storage::spool::has_recorded_input_artifact(&self.seq_path) {
                    let bytes = self.seq_mmap.as_deref().unwrap_or(&[]);
                    let _ = pvault_storage::spool::record_in_memory_input_artifact(
                        &self.seq_path,
                        bytes,
                    );
                }
            },
            || {
                if !pvault_storage::spool::has_recorded_input_artifact(&self.header_path) {
                    let bytes = self.hdr_mmap.as_deref().unwrap_or(&[]);
                    let _ = pvault_storage::spool::record_in_memory_input_artifact(
                        &self.header_path,
                        bytes,
                    );
                }
            },
        );
    }

    #[inline]
    pub(crate) fn mark_visited(&self, mid: MemberSeqId) {
        let word_idx = (mid.0 as usize) >> 6;
        let bit = 1u64 << (mid.0 & 63);
        if let Some(w) = self.visited_words.get(word_idx) {
            w.fetch_or(bit, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn is_visited(&self, mid: MemberSeqId) -> bool {
        let word_idx = (mid.0 as usize) >> 6;
        let bit = 1u64 << (mid.0 & 63);
        self.visited_words
            .get(word_idx)
            .is_some_and(|w| (w.load(Ordering::Relaxed) & bit) != 0)
    }

    #[inline]
    pub(crate) fn is_known_oversize(&self, mid: MemberSeqId) -> bool {
        let word_idx = (mid.0 as usize) >> 6;
        let bit = 1u64 << (mid.0 & 63);
        self.oversize_words
            .get(word_idx)
            .is_some_and(|w| (w.load(Ordering::Relaxed) & bit) != 0)
    }

    #[inline]
    pub(crate) fn record_oversize_once(&self, mid: MemberSeqId) {
        let word_idx = (mid.0 as usize) >> 6;
        let bit = 1u64 << (mid.0 & 63);
        if let Some(w) = self.oversize_words.get(word_idx) {
            let prev = w.fetch_or(bit, Ordering::Relaxed);
            if (prev & bit) == 0 {
                self.skipped_oversize.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            self.skipped_oversize.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn inspect_and_record_oversize(&self, mid: MemberSeqId) {
        if self.is_known_oversize(mid) {
            return;
        }
        let Some(span) = self.seq_dir.get(mid) else {
            return;
        };
        let Some(raw) = self.raw_seq_slice(span) else {
            return;
        };
        if raw.len() <= MAX_QUARTET_SEQ_LEN {
            return;
        }
        let canonical_len = raw
            .iter()
            .filter(|&&b| Residue::from_ascii(b).is_some())
            .count();
        if canonical_len > MAX_QUARTET_SEQ_LEN {
            self.record_oversize_once(mid);
        }
    }

    #[inline]
    pub(crate) fn skipped_oversize_count(&self) -> u64 {
        self.skipped_oversize.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn seq_dir(&self) -> &FfindexSpanDirectory {
        &self.seq_dir
    }

    #[inline]
    pub(crate) fn raw_seq_slice(&self, span: PackedFfindexSpan) -> Option<&[u8]> {
        let mmap = self.seq_mmap.as_ref()?;
        let start = span.offset();
        let end = start.checked_add(span.byte_len())?;
        let raw = mmap.get(start..end)?;
        Some(trim_ffindex_record_bytes(raw))
    }

    #[inline]
    fn raw_hdr_str(&self, span: PackedFfindexSpan) -> Option<&str> {
        let mmap = self.hdr_mmap.as_ref()?;
        let start = span.offset();
        let end = start.checked_add(span.byte_len())?;
        let raw = mmap.get(start..end)?;
        simdutf8::basic::from_utf8(trim_ffindex_record_bytes(raw)).ok()
    }
}

/// Reusable per-worker scratch buffers for header resolution.
#[derive(Default)]
pub(crate) struct HeaderResolveScratch {
    header_bytes: Vec<u8>,
    fallback_acc: String,
}

#[inline]
fn resolve_quartet_termini(accession: &str, description: &str) -> SequenceTermini {
    pvault_storage::metadata::resolve_sequence_termini(
        VaultEntityKind::FullLengthProtein,
        accession,
        description,
        pvault_storage::metadata::global_uniprot_reference().as_deref(),
    )
}

#[inline]
fn select_full_chain_biophys(
    full_seq: &[Residue],
    termini: SequenceTermini,
    curated_sp_mode: CuratedSignalPeptideMode,
    accession: &str,
    description: &str,
    spool_precomputed: Option<SpoolPrecomputedBiophys>,
) -> (RawSeqBiophys, Option<SeqBiophysOverflow>) {
    if !curated_sp_mode.is_curated()
        && let Some(pre) = spool_precomputed
        && pre.meta.is_overflow_clean()
        && pre.meta.termini() == termini
    {
        return (pre.biophys, None);
    }
    let sp_override = resolve_member_sp_override(curated_sp_mode, accession, description);
    RawSeqBiophys::from_polypeptide_with_sp_override_and_overflow(
        pvault_core::types::PolypeptideSlice::with_termini(full_seq, termini),
        sp_override,
    )
}

pub(crate) enum BatchRecordSource<'a> {
    InMemory {
        hdr_arena: &'a str,
        hdr_spans: &'a [FlatHeaderSpan],
        hdr_index: &'a CompactIdIndex,
        seq_arena: &'a [Residue],
        seq_spans: &'a [CorpusSeqSpan],
        seq_index: &'a CompactIdIndex,
        curated_sp_mode: CuratedSignalPeptideMode,
    },
    DirectFfindexMmap {
        corpus: &'a DirectFfindexCorpus,
        curated_sp_mode: CuratedSignalPeptideMode,
    },
    BucketArena {
        arena: &'a BucketRecordArena,
        orphan_headers: &'a OrphanHeaderStore,
        curated_sp_mode: CuratedSignalPeptideMode,
    },
}

pub(crate) struct ResolvedCentroidRecord<'s, 'hr> {
    pub(crate) seq: &'s [Residue],
    pub(crate) view: BorrowedHeaderView<'hr>,
    pub(crate) termini: SequenceTermini,
    pub(crate) biophys: RawSeqBiophys,
    pub(crate) biophys_overflow: Option<SeqBiophysOverflow>,
}

pub(crate) struct ResolvedMemberRecord<'s, 'hr, 'c> {
    pub(crate) full_seq: &'s [Residue],
    pub(crate) t_start: u16,
    pub(crate) t_end: u16,
    pub(crate) cigar_bytes: &'c [u8],
    pub(crate) view: BorrowedHeaderView<'hr>,
    pub(crate) termini: SequenceTermini,
    pub(crate) biophys: RawSeqBiophys,
    pub(crate) biophys_overflow: Option<SeqBiophysOverflow>,
}

impl BatchRecordSource<'_> {
    #[inline]
    const fn curated_sp_mode(&self) -> CuratedSignalPeptideMode {
        match *self {
            Self::InMemory {
                curated_sp_mode, ..
            }
            | Self::DirectFfindexMmap {
                curated_sp_mode, ..
            }
            | Self::BucketArena {
                curated_sp_mode, ..
            } => curated_sp_mode,
        }
    }

    #[inline]
    pub(crate) fn note_skipped_cluster_members(&self, rows: &[CompactCigarRow]) {
        if let Self::DirectFfindexMmap { corpus, .. } = self {
            for r in rows {
                corpus.mark_visited(r.mid);
                corpus.inspect_and_record_oversize(r.mid);
            }
        }
    }

    #[inline]
    pub(crate) fn peek_seq_len(&self, mid: MemberSeqId) -> Option<u16> {
        match self {
            Self::InMemory {
                seq_spans,
                seq_index,
                ..
            } => {
                let seq_slot = seq_index.get(mid)?;
                let sp = seq_spans.get(seq_slot)?;
                Some(sp.len.get())
            }
            Self::DirectFfindexMmap { corpus, .. } => {
                if corpus.is_known_oversize(mid) {
                    return None;
                }
                let span = corpus.seq_dir.get(mid)?;
                let slice = corpus.raw_seq_slice(span)?;
                u16::try_from(slice.len()).ok()
            }
            Self::BucketArena { arena, .. } => {
                let raw = arena.get_raw_record(mid)?;
                if raw.len() < 18 {
                    return None;
                }
                Some(u16::from_le_bytes([raw[16], raw[17]]))
            }
        }
    }

    #[inline]
    pub(crate) fn resolve_seq_borrowed<'src, 'seq>(
        &'src self,
        mid: MemberSeqId,
        seq_out: &'seq mut Vec<Residue>,
    ) -> anyhow::Result<Option<&'seq [Residue]>>
    where
        'src: 'seq,
    {
        match self {
            Self::InMemory {
                seq_arena,
                seq_spans,
                seq_index,
                ..
            } => {
                let Some(seq_slot) = seq_index.get(mid) else {
                    return Ok(None);
                };
                let Some(sp) = seq_spans.get(seq_slot) else {
                    return Ok(None);
                };
                let s = usize::try_from(sp.offset).unwrap_or(usize::MAX);
                let e = s.saturating_add(usize::from(sp.len.get()));
                Ok(seq_arena.get(s..e))
            }
            Self::DirectFfindexMmap { corpus, .. } => {
                corpus.mark_visited(mid);
                if corpus.is_known_oversize(mid) {
                    return Ok(None);
                }
                let Some(span) = corpus.seq_dir.get(mid) else {
                    return Ok(None);
                };
                let Some(raw) = corpus.raw_seq_slice(span) else {
                    return Ok(None);
                };
                seq_out.clear();
                seq_out.reserve(raw.len().min(MAX_QUARTET_SEQ_LEN + 1));
                seq_out.extend(raw.iter().filter_map(|&b| Residue::from_ascii(b)));
                if seq_out.is_empty() {
                    return Ok(None);
                }
                if seq_out.len() > MAX_QUARTET_SEQ_LEN {
                    seq_out.clear();
                    corpus.record_oversize_once(mid);
                    return Ok(None);
                }
                if seq_out.contains(&Residue::X)
                    && let Some(ref_table) = pvault_storage::metadata::global_uniprot_reference()
                    && ref_table.has_special_residues()
                    && let Some(hdr_span) = corpus.hdr_dir.get(mid)
                    && let Some(hdr_str) = corpus.raw_hdr_str(hdr_span)
                {
                    let view = parse_fasta_header_view(hdr_str);
                    if !view.accession.is_empty() {
                        ref_table.restore_special_residues_in_place(
                            view.accession,
                            view.description,
                            seq_out,
                        );
                    }
                }
                Ok(Some(seq_out.as_slice()))
            }
            Self::BucketArena {
                arena,
                orphan_headers,
                ..
            } => {
                let Some(raw) = arena.get_raw_record(mid) else {
                    return Ok(None);
                };
                let decoded = decode_unified_spool_record_full(raw, seq_out)?;
                if decoded.header.is_none()
                    && seq_out.contains(&Residue::X)
                    && pvault_storage::metadata::global_uniprot_reference()
                        .is_some_and(|rt| rt.has_special_residues())
                {
                    let mut hdr_scratch = Vec::new();
                    if let Some(orphan) =
                        orphan_headers.resolve_borrowed(decoded.orig_mid, &mut hdr_scratch)?
                    {
                        restore_special_residues_from_global_ref(
                            orphan.accession,
                            orphan.description,
                            seq_out,
                        );
                    }
                }
                Ok(Some(seq_out.as_slice()))
            }
        }
    }

    #[inline]
    fn resolve_seq_and_header_borrowed<'src, 'seq, 'hr>(
        &'src self,
        mid: MemberSeqId,
        seq_out: &'seq mut Vec<Residue>,
        hdr_scratch: &'hr mut Vec<u8>,
        fallback_acc: &'hr mut String,
    ) -> anyhow::Result<Option<(&'seq [Residue], BorrowedHeaderView<'hr>)>>
    where
        'src: 'seq + 'hr,
    {
        match self {
            Self::InMemory {
                hdr_arena,
                hdr_spans,
                hdr_index,
                seq_arena,
                seq_spans,
                seq_index,
                ..
            } => {
                let Some(seq_slot) = seq_index.get(mid) else {
                    return Ok(None);
                };
                let Some(sp) = seq_spans.get(seq_slot) else {
                    return Ok(None);
                };
                let s = usize::try_from(sp.offset).unwrap_or(usize::MAX);
                let e = s.saturating_add(usize::from(sp.len.get()));
                let Some(slice) = seq_arena.get(s..e) else {
                    return Ok(None);
                };

                if let Some(hdr_slot) = hdr_index.get(mid)
                    && let Some(h) = hdr_spans.get(hdr_slot)
                    && h.acc_len > 0
                {
                    let as_ = usize::try_from(h.acc_start).unwrap_or(0);
                    let ae = as_ + usize::from(h.acc_len);
                    let de = ae + usize::from(h.desc_len);
                    let acc = hdr_arena.get(as_..ae).unwrap_or("");
                    let desc = hdr_arena.get(ae..de).unwrap_or("");
                    Ok(Some((
                        slice,
                        BorrowedHeaderView {
                            accession: acc,
                            description: desc,
                            tax_id: h.tax_id,
                            pre_meta: None,
                        },
                    )))
                } else {
                    fallback_acc.clear();
                    let _ = write!(fallback_acc, "seq_{}", mid.0);
                    Ok(Some((
                        slice,
                        BorrowedHeaderView {
                            accession: fallback_acc.as_str(),
                            description: "",
                            tax_id: None,
                            pre_meta: None,
                        },
                    )))
                }
            }
            Self::DirectFfindexMmap { corpus, .. } => Ok(
                Self::resolve_direct_ffindex_seq_and_header(corpus, mid, seq_out, fallback_acc),
            ),
            Self::BucketArena {
                arena,
                orphan_headers,
                ..
            } => {
                let Some(raw) = arena.get_raw_record(mid) else {
                    return Ok(None);
                };
                let decoded = decode_unified_spool_record_full(raw, seq_out)?;
                let is_orphan = decoded.header.is_none();
                let view = Self::resolve_bucket_header_view(
                    decoded.orig_mid,
                    decoded.header,
                    orphan_headers,
                    hdr_scratch,
                    fallback_acc,
                )?;
                if is_orphan {
                    restore_special_residues_from_global_ref(
                        view.accession,
                        view.description,
                        seq_out,
                    );
                }
                Ok(Some((seq_out.as_slice(), view)))
            }
        }
    }

    #[inline]
    fn resolve_bucket_header_view<'hr>(
        orig_mid: MemberSeqId,
        inline_header: Option<BorrowedHeaderView<'hr>>,
        orphan_headers: &'hr OrphanHeaderStore,
        hdr_scratch: &'hr mut Vec<u8>,
        fallback_acc: &'hr mut String,
    ) -> anyhow::Result<BorrowedHeaderView<'hr>> {
        if let Some(inline_view) = inline_header {
            Ok(inline_view)
        } else if let Some(orphan) = orphan_headers.resolve_borrowed(orig_mid, hdr_scratch)? {
            Ok(orphan)
        } else {
            fallback_acc.clear();
            let _ = write!(fallback_acc, "seq_{}", orig_mid.0);
            Ok(BorrowedHeaderView {
                accession: fallback_acc.as_str(),
                description: "",
                tax_id: None,
                pre_meta: None,
            })
        }
    }

    #[inline]
    pub(crate) fn resolve_centroid_and_biophys_borrowed<'src, 'seq, 'hr>(
        &'src self,
        cid: MemberSeqId,
        seq_out: &'seq mut Vec<Residue>,
        hdr: &'hr mut HeaderResolveScratch,
    ) -> anyhow::Result<Option<ResolvedCentroidRecord<'seq, 'hr>>>
    where
        'src: 'seq + 'hr,
    {
        let curated_sp_mode = self.curated_sp_mode();
        if let Self::BucketArena {
            arena,
            orphan_headers,
            ..
        } = self
        {
            let Some(raw) = arena.get_raw_record(cid) else {
                return Ok(None);
            };
            let decoded = decode_unified_spool_record_full(raw, seq_out)?;
            let is_orphan = decoded.header.is_none();
            let view = Self::resolve_bucket_header_view(
                decoded.orig_mid,
                decoded.header,
                orphan_headers,
                &mut hdr.header_bytes,
                &mut hdr.fallback_acc,
            )?;
            let restored = if is_orphan {
                restore_special_residues_from_global_ref(view.accession, view.description, seq_out)
            } else {
                0
            };
            let seq = seq_out.as_slice();
            let termini = if decoded.biophys_meta.has_resolved_termini() {
                decoded.biophys_meta.termini()
            } else {
                resolve_quartet_termini(view.accession, view.description)
            };
            let precomputed = (restored == 0).then_some(SpoolPrecomputedBiophys {
                biophys: decoded.full_biophys,
                meta: decoded.biophys_meta,
            });
            let (biophys, biophys_overflow) = select_full_chain_biophys(
                seq,
                termini,
                curated_sp_mode,
                view.accession,
                view.description,
                precomputed,
            );
            return Ok(Some(ResolvedCentroidRecord {
                seq,
                view,
                termini,
                biophys,
                biophys_overflow,
            }));
        }
        Ok(self
            .resolve_seq_and_header_borrowed(
                cid,
                seq_out,
                &mut hdr.header_bytes,
                &mut hdr.fallback_acc,
            )?
            .map(|(seq, view)| {
                let termini = resolve_quartet_termini(view.accession, view.description);
                let (biophys, biophys_overflow) = select_full_chain_biophys(
                    seq,
                    termini,
                    curated_sp_mode,
                    view.accession,
                    view.description,
                    None,
                );
                ResolvedCentroidRecord {
                    seq,
                    view,
                    termini,
                    biophys,
                    biophys_overflow,
                }
            }))
    }

    #[inline]
    pub(crate) fn resolve_member_core_borrowed<'src, 'seq, 'c>(
        &'src self,
        cid: MemberSeqId,
        row: &CompactCigarRow,
        cigar_arena: &'c [u8],
        seq_out: &'seq mut Vec<Residue>,
    ) -> anyhow::Result<Option<(&'seq [Residue], &'c [u8])>>
    where
        'src: 'seq,
    {
        if row.mid == cid {
            return Ok(None);
        }
        let c_off = row.cigar_offset as usize;
        let c_end = c_off + usize::from(row.cigar_len.get());
        let cigar_bytes = &cigar_arena[c_off..c_end];
        let t_s = usize::from(row.t_start);
        let t_e = usize::from(row.t_end);
        if let Self::BucketArena {
            arena,
            orphan_headers,
            ..
        } = self
        {
            let Some(raw) = arena.get_raw_record(row.mid) else {
                return Ok(None);
            };
            let has_inline_acc = raw.len() >= 18 && u16::from_le_bytes([raw[12], raw[13]]) > 0;
            if !has_inline_acc
                && pvault_storage::metadata::global_uniprot_reference()
                    .is_some_and(|rt| rt.has_special_residues())
            {
                if t_s > t_e {
                    return Ok(None);
                }
                let decoded = decode_unified_spool_record_full(raw, seq_out)?;
                if t_e >= seq_out.len() {
                    return Ok(None);
                }
                if seq_out[t_s..=t_e].contains(&Residue::X) {
                    let mut hdr_scratch = Vec::new();
                    if let Some(orphan) =
                        orphan_headers.resolve_borrowed(decoded.orig_mid, &mut hdr_scratch)?
                    {
                        restore_special_residues_from_global_ref(
                            orphan.accession,
                            orphan.description,
                            seq_out,
                        );
                    }
                }
                return Ok(Some((&seq_out[t_s..=t_e], cigar_bytes)));
            }
            let Some((window_slice, _)) =
                decode_unified_spool_record_window(raw, t_s, t_e, seq_out)?
            else {
                return Ok(None);
            };
            return Ok(Some((window_slice, cigar_bytes)));
        }
        let Some(m_seq) = self.resolve_seq_borrowed(row.mid, seq_out)? else {
            return Ok(None);
        };
        if t_e >= m_seq.len() || t_s > t_e {
            return Ok(None);
        }
        Ok(Some((&m_seq[t_s..=t_e], cigar_bytes)))
    }

    #[inline]
    fn resolve_bucket_member_slice_and_biophys<'src, 'seq, 'hr, 'c>(
        arena: &'src BucketRecordArena,
        orphan_headers: &'src OrphanHeaderStore,
        curated_sp_mode: CuratedSignalPeptideMode,
        row: &CompactCigarRow,
        cigar_bytes: &'c [u8],
        seq_out: &'seq mut Vec<Residue>,
        hdr: &'hr mut HeaderResolveScratch,
    ) -> anyhow::Result<Option<ResolvedMemberRecord<'seq, 'hr, 'c>>>
    where
        'src: 'seq + 'hr,
    {
        let t_s = usize::from(row.t_start);
        let t_e = usize::from(row.t_end);
        let Some(raw) = arena.get_raw_record(row.mid) else {
            return Ok(None);
        };
        if raw.len() < 18 {
            return Ok(None);
        }
        let raw_seq_len = usize::from(u16::from_le_bytes([raw[16], raw[17]]));
        if t_e >= raw_seq_len || t_s > t_e {
            return Ok(None);
        }
        let decoded = decode_unified_spool_record_full(raw, seq_out)?;
        if t_e >= seq_out.len() {
            return Ok(None);
        }
        let is_orphan = decoded.header.is_none();
        let view = Self::resolve_bucket_header_view(
            decoded.orig_mid,
            decoded.header,
            orphan_headers,
            &mut hdr.header_bytes,
            &mut hdr.fallback_acc,
        )?;
        let restored = if is_orphan {
            restore_special_residues_from_global_ref(view.accession, view.description, seq_out)
        } else {
            0
        };
        let full_seq = seq_out.as_slice();
        let termini = if decoded.biophys_meta.has_resolved_termini() {
            decoded.biophys_meta.termini()
        } else {
            resolve_quartet_termini(view.accession, view.description)
        };
        let precomputed = (restored == 0).then_some(SpoolPrecomputedBiophys {
            biophys: decoded.full_biophys,
            meta: decoded.biophys_meta,
        });
        let (biophys, biophys_overflow) = select_full_chain_biophys(
            full_seq,
            termini,
            curated_sp_mode,
            view.accession,
            view.description,
            precomputed,
        );
        Ok(Some(ResolvedMemberRecord {
            full_seq,
            t_start: row.t_start,
            t_end: row.t_end,
            cigar_bytes,
            view,
            termini,
            biophys,
            biophys_overflow,
        }))
    }

    #[inline]
    pub(crate) fn resolve_member_slice_and_biophys_borrowed<'src, 'seq, 'hr, 'c>(
        &'src self,
        cid: MemberSeqId,
        row: &CompactCigarRow,
        cigar_arena: &'c [u8],
        seq_out: &'seq mut Vec<Residue>,
        hdr: &'hr mut HeaderResolveScratch,
    ) -> anyhow::Result<Option<ResolvedMemberRecord<'seq, 'hr, 'c>>>
    where
        'src: 'seq + 'hr,
    {
        if row.mid == cid {
            return Ok(None);
        }
        let curated_sp_mode = self.curated_sp_mode();
        let c_off = row.cigar_offset as usize;
        let c_end = c_off + usize::from(row.cigar_len.get());
        let cigar_bytes = &cigar_arena[c_off..c_end];
        if let Self::BucketArena {
            arena,
            orphan_headers,
            ..
        } = self
        {
            return Self::resolve_bucket_member_slice_and_biophys(
                arena,
                orphan_headers,
                curated_sp_mode,
                row,
                cigar_bytes,
                seq_out,
                hdr,
            );
        }
        let t_s = usize::from(row.t_start);
        let t_e = usize::from(row.t_end);
        let Some((m_seq, m_view)) = self.resolve_seq_and_header_borrowed(
            row.mid,
            seq_out,
            &mut hdr.header_bytes,
            &mut hdr.fallback_acc,
        )?
        else {
            return Ok(None);
        };
        if t_e >= m_seq.len() || t_s > t_e {
            return Ok(None);
        }
        let termini = resolve_quartet_termini(m_view.accession, m_view.description);
        let (biophys, biophys_overflow) = select_full_chain_biophys(
            m_seq,
            termini,
            curated_sp_mode,
            m_view.accession,
            m_view.description,
            None,
        );
        Ok(Some(ResolvedMemberRecord {
            full_seq: m_seq,
            t_start: row.t_start,
            t_end: row.t_end,
            cigar_bytes,
            view: m_view,
            termini,
            biophys,
            biophys_overflow,
        }))
    }

    #[inline]
    fn resolve_direct_ffindex_seq_and_header<'src, 'seq, 'hr>(
        corpus: &'src DirectFfindexCorpus,
        mid: MemberSeqId,
        seq_out: &'seq mut Vec<Residue>,
        fallback_acc: &'hr mut String,
    ) -> Option<(&'seq [Residue], BorrowedHeaderView<'hr>)>
    where
        'src: 'seq + 'hr,
    {
        corpus.mark_visited(mid);
        if corpus.is_known_oversize(mid) {
            return None;
        }
        let seq_span = corpus.seq_dir.get(mid)?;
        let raw_seq = corpus.raw_seq_slice(seq_span)?;
        seq_out.clear();
        seq_out.reserve(raw_seq.len().min(MAX_QUARTET_SEQ_LEN + 1));
        seq_out.extend(raw_seq.iter().filter_map(|&b| Residue::from_ascii(b)));
        if seq_out.is_empty() {
            return None;
        }
        if seq_out.len() > MAX_QUARTET_SEQ_LEN {
            seq_out.clear();
            corpus.record_oversize_once(mid);
            return None;
        }
        let mapped_tax = corpus
            .tax_mapping
            .as_ref()
            .and_then(|m| m.lookup_by_mid(mid.0));
        if let Some(hdr_span) = corpus.hdr_dir.get(mid)
            && let Some(hdr_str) = corpus.raw_hdr_str(hdr_span)
        {
            let view = parse_fasta_header_view(hdr_str);
            if !view.accession.is_empty() {
                restore_special_residues_from_global_ref(view.accession, view.description, seq_out);
                return Some((
                    seq_out.as_slice(),
                    BorrowedHeaderView {
                        accession: view.accession,
                        description: view.description,
                        tax_id: view.tax_id.or(mapped_tax),
                        pre_meta: None,
                    },
                ));
            }
        }
        fallback_acc.clear();
        let _ = write!(fallback_acc, "seq_{}", mid.0);
        Some((
            seq_out.as_slice(),
            BorrowedHeaderView {
                accession: fallback_acc.as_str(),
                description: "",
                tax_id: mapped_tax,
                pre_meta: None,
            },
        ))
    }
}
