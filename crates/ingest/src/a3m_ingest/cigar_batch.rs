//! CSR CIGAR Batching, In-Memory Quartet Corpus, and Parallel Delta Cluster Construction
//! (`pvault_ingest::a3m_ingest::cigar_batch`).

use super::fasta_tsv::FlatHeaderSpan;
use super::orphan_headers::{
    HeaderStreamBatch, HeaderStreamCursor, OrphanHeaderStore, TaxMappingLookup,
    stream_headers_to_channel,
};
use super::quartet_spool::BucketRecordArena;
use super::quartet_types::{
    CompactIdIndex, CorpusSeqSpan, FfindexRecordStream, FfindexSpanDirectory, KeyedRecordStream,
    MAX_QUARTET_SEQ_LEN, MemberSeqId, PackedFfindexSpan, QuartetCorpusLimits, SpanSlot,
    decode_unified_spool_record, decode_unified_spool_record_full,
    decode_unified_spool_record_window, ffindex_companion_path, map_readonly_optional,
    trim_ffindex_record_bytes,
};
use super::{
    BorrowedHeaderView, BufferedFileStream, PARALLEL_CIGAR_CLUSTER_BATCH, PARALLEL_CIGAR_ROW_BATCH,
    has_ext_ci, open_buffered_stream, parse_ascii_u16, parse_ascii_u32, parse_fasta_header_view,
    trim_ascii_slice,
};
use crate::stockholm::{IngestCluster, IngestMember};
use core::num::NonZeroU16;
use pvault_codec::delta_codec::{
    DeltaEncodeContext, DeltaEncodeScratch, PackedOverhangSlices,
    try_encode_packed_compact_member_frame_with_scratch,
};
use pvault_codec::tables::{CorpusTrainer, FrozenStaticCdfTables};
use pvault_core::delta::{DeltaOpArena, decode_cigar_to_compact_delta_into, decode_cigar_to_delta};
use pvault_core::packed::{
    compute_column_entropy_bins_into, compute_column_entropy_bins_u16_into, pack_entropy_2bit,
    pack_residues_5bit, pack_residues_5bit_into, packed_5bit_byte_len,
};
use pvault_core::search::extract_open_syncmers_residues;
use pvault_core::types::{
    BiologicalContentAccumulator, ClusterBiophysZone, ClusterDeltaOffset, EntropyBin,
    IndexedBioEntry, LARGE_MEMBER_DELTA_ESCAPE_SENTINEL, ProteinExistence, RawSeqBiophys,
    RawSeqEntry, Residue, SeqHash64, SequenceTermini, TaxId, VaultEntityKind,
};
use pvault_storage::metadata::PreDecomposedMemberMeta;
use pvault_storage::writer::{
    EncodedCluster, EncodedMemberMetaRecord, clamp_str_to_u16_char_boundary, hash_family_accession,
};
use rayon::prelude::*;
use std::fmt::Write as _;
use std::io::{BufRead, Read};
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
    fn new_empty(seq_hint: usize, hdr_hint: usize, limits: QuartetCorpusLimits) -> Self {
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

    fn push_header(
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
            Ok(Some(corpus))
        })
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

#[derive(Default)]
struct QuartetColumnCountScratch {
    u16_counts: Vec<[u16; Residue::COUNT]>,
    u32_counts: Vec<[u32; Residue::COUNT]>,
}

/// Reusable per-worker scratch buffers for header resolution.
#[derive(Default)]
struct HeaderResolveScratch {
    header_bytes: Vec<u8>,
    fallback_acc: String,
}

#[derive(Default)]
struct QuartetWorkerScratch {
    centroid_seq: Vec<Residue>,
    member_seq: Vec<Residue>,
    hdr: HeaderResolveScratch,
    col_counts: QuartetColumnCountScratch,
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
    spool_both_intact_biophys: Option<RawSeqBiophys>,
) -> RawSeqBiophys {
    match spool_both_intact_biophys {
        Some(pre) if termini == SequenceTermini::BOTH_INTACT => pre,
        _ => RawSeqBiophys::from_polypeptide(pvault_core::types::PolypeptideSlice::with_termini(
            full_seq, termini,
        )),
    }
}

pub(crate) enum BatchRecordSource<'a> {
    InMemory {
        hdr_arena: &'a str,
        hdr_spans: &'a [FlatHeaderSpan],
        hdr_index: &'a CompactIdIndex,
        seq_arena: &'a [Residue],
        seq_spans: &'a [CorpusSeqSpan],
        seq_index: &'a CompactIdIndex,
    },
    DirectFfindexMmap {
        corpus: &'a DirectFfindexCorpus,
    },
    BucketArena {
        arena: &'a BucketRecordArena,
        orphan_headers: &'a OrphanHeaderStore,
    },
}

struct ResolvedCentroidRecord<'s, 'hr> {
    seq: &'s [Residue],
    view: BorrowedHeaderView<'hr>,
    termini: SequenceTermini,
    biophys: RawSeqBiophys,
}

struct ResolvedMemberRecord<'s, 'hr, 'c> {
    full_seq: &'s [Residue],
    t_start: u16,
    t_end: u16,
    cigar_bytes: &'c [u8],
    view: BorrowedHeaderView<'hr>,
    termini: SequenceTermini,
    biophys: RawSeqBiophys,
}

impl BatchRecordSource<'_> {
    #[inline]
    fn note_skipped_cluster_members(&self, rows: &[CompactCigarRow]) {
        if let Self::DirectFfindexMmap { corpus } = self {
            for r in rows {
                corpus.mark_visited(r.mid);
                corpus.inspect_and_record_oversize(r.mid);
            }
        }
    }

    #[inline]
    fn peek_seq_len(&self, mid: MemberSeqId) -> Option<u16> {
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
            Self::DirectFfindexMmap { corpus } => {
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
    fn resolve_seq_borrowed<'src, 'seq>(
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
            Self::DirectFfindexMmap { corpus } => {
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
                Ok(Some(seq_out.as_slice()))
            }
            Self::BucketArena { arena, .. } => {
                let Some(raw) = arena.get_raw_record(mid) else {
                    return Ok(None);
                };
                let _ = decode_unified_spool_record(raw, seq_out)?;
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
            Self::DirectFfindexMmap { corpus } => Ok(Self::resolve_direct_ffindex_seq_and_header(
                corpus,
                mid,
                seq_out,
                fallback_acc,
            )),
            Self::BucketArena {
                arena,
                orphan_headers,
            } => {
                let Some(raw) = arena.get_raw_record(mid) else {
                    return Ok(None);
                };
                let decoded = decode_unified_spool_record_full(raw, seq_out)?;
                let view = Self::resolve_bucket_header_view(
                    decoded.orig_mid,
                    decoded.header,
                    orphan_headers,
                    hdr_scratch,
                    fallback_acc,
                )?;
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
    fn resolve_centroid_and_biophys_borrowed<'src, 'seq, 'hr>(
        &'src self,
        cid: MemberSeqId,
        seq_out: &'seq mut Vec<Residue>,
        hdr: &'hr mut HeaderResolveScratch,
    ) -> anyhow::Result<Option<ResolvedCentroidRecord<'seq, 'hr>>>
    where
        'src: 'seq + 'hr,
    {
        if let Self::BucketArena {
            arena,
            orphan_headers,
        } = self
        {
            let Some(raw) = arena.get_raw_record(cid) else {
                return Ok(None);
            };
            let decoded = decode_unified_spool_record_full(raw, seq_out)?;
            let view = Self::resolve_bucket_header_view(
                decoded.orig_mid,
                decoded.header,
                orphan_headers,
                &mut hdr.header_bytes,
                &mut hdr.fallback_acc,
            )?;
            let seq = seq_out.as_slice();
            let termini = resolve_quartet_termini(view.accession, view.description);
            let biophys = select_full_chain_biophys(seq, termini, Some(decoded.full_biophys));
            return Ok(Some(ResolvedCentroidRecord {
                seq,
                view,
                termini,
                biophys,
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
                let biophys = RawSeqBiophys::from_polypeptide(
                    pvault_core::types::PolypeptideSlice::with_termini(seq, termini),
                );
                ResolvedCentroidRecord {
                    seq,
                    view,
                    termini,
                    biophys,
                }
            }))
    }

    #[inline]
    fn resolve_member_core_borrowed<'src, 'seq, 'c>(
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
        if let Self::BucketArena { arena, .. } = self {
            let Some(raw) = arena.get_raw_record(row.mid) else {
                return Ok(None);
            };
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
    fn resolve_member_slice_and_biophys_borrowed<'src, 'seq, 'hr, 'c>(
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
        let c_off = row.cigar_offset as usize;
        let c_end = c_off + usize::from(row.cigar_len.get());
        let cigar_bytes = &cigar_arena[c_off..c_end];
        let t_s = usize::from(row.t_start);
        let t_e = usize::from(row.t_end);
        if let Self::BucketArena {
            arena,
            orphan_headers,
        } = self
        {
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
            let full_seq = seq_out.as_slice();
            if t_e >= full_seq.len() {
                return Ok(None);
            }
            let view = Self::resolve_bucket_header_view(
                decoded.orig_mid,
                decoded.header,
                orphan_headers,
                &mut hdr.header_bytes,
                &mut hdr.fallback_acc,
            )?;
            let termini = resolve_quartet_termini(view.accession, view.description);
            let biophys = select_full_chain_biophys(full_seq, termini, Some(decoded.full_biophys));
            return Ok(Some(ResolvedMemberRecord {
                full_seq,
                t_start: row.t_start,
                t_end: row.t_end,
                cigar_bytes,
                view,
                termini,
                biophys,
            }));
        }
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
        let biophys = RawSeqBiophys::from_polypeptide(
            pvault_core::types::PolypeptideSlice::with_termini(m_seq, termini),
        );
        Ok(Some(ResolvedMemberRecord {
            full_seq: m_seq,
            t_start: row.t_start,
            t_end: row.t_end,
            cigar_bytes,
            view: m_view,
            termini,
            biophys,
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

/// Compact 20-byte POD alignment edge referencing `CigarClusterBatch::cigar_arena`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub(crate) struct CompactCigarRow {
    pub(crate) mid: MemberSeqId,
    pub(crate) cigar_offset: u32,
    pub(crate) q_start: u16,
    pub(crate) t_start: u16,
    pub(crate) t_end: u16,
    pub(crate) cigar_len: NonZeroU16,
    pub(crate) _pad: u16,
}

const _: () = {
    assert!(core::mem::size_of::<CompactCigarRow>() == 20);
    assert!(core::mem::size_of::<Option<CompactCigarRow>>() == 20);
};

/// Flat 4-array Compressed Sparse Row (CSR) batch of CIGAR cluster alignments.
pub(crate) struct CigarClusterBatch {
    pub(crate) cluster_cids: Vec<MemberSeqId>,
    pub(crate) cluster_offsets: Vec<u32>,
    pub(crate) rows: Vec<CompactCigarRow>,
    pub(crate) cigar_arena: Vec<u8>,
    pub(crate) max_clusters: usize,
    max_rows: usize,
    max_bytes: usize,
}

impl CigarClusterBatch {
    pub(crate) fn new() -> Self {
        let ingest = &pvault_storage::config::PvaultResourceConfig::global().ingest;
        let max_clusters = ingest.writer_encode_batch_max_clusters.get().get();
        let max_rows = ingest.writer_encode_batch_max_seqs.get().get();
        let max_bytes = ingest.writer_encode_batch_bytes.get().as_usize();
        Self {
            cluster_cids: Vec::with_capacity(PARALLEL_CIGAR_CLUSTER_BATCH),
            cluster_offsets: {
                let mut v = Vec::with_capacity(PARALLEL_CIGAR_CLUSTER_BATCH + 1);
                v.push(0);
                v
            },
            rows: Vec::with_capacity(PARALLEL_CIGAR_ROW_BATCH),
            cigar_arena: Vec::with_capacity(256 * 1024),
            max_clusters,
            max_rows,
            max_bytes,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.cluster_cids.is_empty()
    }

    #[inline]
    pub(crate) fn should_flush(&self) -> bool {
        let total_bytes = self
            .cigar_arena
            .len()
            .saturating_add(self.rows.len().saturating_mul(20))
            .saturating_add(self.cluster_cids.len().saturating_mul(8));
        self.cluster_cids.len() >= self.max_clusters
            || self.rows.len() >= self.max_rows
            || total_bytes >= self.max_bytes
    }

    #[inline]
    pub(crate) fn finish_cluster(&mut self, cid: MemberSeqId) {
        let start = *self.cluster_offsets.last().unwrap_or(&0) as usize;
        let end = self.rows.len();
        let slice = &mut self.rows[start..end];
        if !slice.is_sorted_by_key(|r| r.mid) {
            slice.sort_unstable_by_key(|r| r.mid);
        }
        self.cluster_cids.push(cid);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "CigarClusterBatch rows are flushed at PARALLEL_ROW_BUDGET (131,072 << u32::MAX)"
        )]
        self.cluster_offsets.push(end as u32);
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.cluster_cids.clear();
        self.cluster_offsets.clear();
        self.cluster_offsets.push(0);
        self.rows.clear();
        self.cigar_arena.clear();
    }

    pub(crate) fn push_singleton_identity(&mut self, mid: MemberSeqId, seq_len: usize) {
        use std::io::Write as _;
        if seq_len == 0 {
            return;
        }
        let Ok(cigar_offset) = u32::try_from(self.cigar_arena.len()) else {
            return;
        };
        let _ = write!(&mut self.cigar_arena, "{seq_len}M");
        let cigar_bytes = self.cigar_arena.len().saturating_sub(cigar_offset as usize);
        let Some(cigar_len) = u16::try_from(cigar_bytes).ok().and_then(NonZeroU16::new) else {
            return;
        };
        let t_end = u16::try_from(seq_len.saturating_sub(1)).unwrap_or(u16::MAX);
        self.rows.push(CompactCigarRow {
            mid,
            cigar_offset,
            q_start: 0,
            t_start: 0,
            t_end,
            cigar_len,
            _pad: 0,
        });
        self.finish_cluster(mid);
    }
}

/// Threshold (`row_count * centroid_len >= 65,536`, equivalent to 256 members x 256 residues)
/// above which a cluster is scheduled as an isolated front-loaded LPT heavy singleton.
const HEAVY_CIGAR_CLUSTER_WEIGHT_THRESHOLD: u64 = 65_536;

fn map_cigar_batch_range_parallel<S, T, F>(
    source: &BatchRecordSource<'_>,
    batch: &CigarClusterBatch,
    start_cluster: usize,
    end_cluster: usize,
    map_cluster: F,
) -> anyhow::Result<Vec<Option<T>>>
where
    S: Default + Send,
    T: Send,
    F: Fn(&mut S, MemberSeqId, &[CompactCigarRow], &[u8]) -> anyhow::Result<Option<T>> + Sync,
{
    let end_cluster = end_cluster.min(batch.cluster_cids.len());
    if start_cluster >= end_cluster {
        return Ok(Vec::new());
    }
    let num_clusters = end_cluster - start_cluster;
    let max_threads = rayon::current_num_threads().max(1);
    if num_clusters == 1 || max_threads == 1 {
        let mut scratch = S::default();
        let mut slots = Vec::with_capacity(num_clusters);
        for rel_idx in 0..num_clusters {
            let c_idx = start_cluster + rel_idx;
            let cid = batch.cluster_cids[c_idx];
            let s = batch.cluster_offsets[c_idx] as usize;
            let e = batch.cluster_offsets[c_idx + 1] as usize;
            let res = map_cluster(&mut scratch, cid, &batch.rows[s..e], &batch.cigar_arena)?;
            slots.push(res);
        }
        return Ok(slots);
    }

    let order: Vec<(usize, u64)> = (0..num_clusters)
        .map(|rel_idx| {
            let c_idx = start_cluster + rel_idx;
            let row_count = batch.cluster_offsets[c_idx + 1] - batch.cluster_offsets[c_idx];
            let weight = if row_count == 0 {
                0
            } else {
                let centroid_len =
                    u64::from(source.peek_seq_len(batch.cluster_cids[c_idx]).unwrap_or(1)).max(1);
                u64::from(row_count).saturating_mul(centroid_len)
            };
            (rel_idx, weight)
        })
        .collect();
    let heavy_threshold = if num_clusters <= max_threads.saturating_mul(16) {
        0
    } else {
        HEAVY_CIGAR_CLUSTER_WEIGHT_THRESHOLD
    };
    let stripes = pvault_storage::writer::partition_work_balanced_stripes(order, heavy_threshold);

    let next_stripe = std::sync::atomic::AtomicUsize::new(0);
    let worker_count = max_threads.min(stripes.len());
    let stripe_res = (0..worker_count)
        .into_par_iter()
        .with_max_len(1)
        .map(|_| -> anyhow::Result<Vec<(usize, Option<T>)>> {
            let mut scratch = S::default();
            let mut out = Vec::new();
            loop {
                let s_idx = next_stripe.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(stripe) = stripes.stripe(s_idx) else {
                    break;
                };
                for &rel_idx_u32 in stripe {
                    let rel_idx = rel_idx_u32 as usize;
                    let c_idx = start_cluster + rel_idx;
                    let cid = batch.cluster_cids[c_idx];
                    let s = batch.cluster_offsets[c_idx] as usize;
                    let e = batch.cluster_offsets[c_idx + 1] as usize;
                    let res =
                        map_cluster(&mut scratch, cid, &batch.rows[s..e], &batch.cigar_arena)?;
                    out.push((rel_idx, res));
                }
            }
            Ok(out)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut slots: Vec<Option<T>> = std::iter::repeat_with(|| None).take(num_clusters).collect();
    for (rel_idx, item) in stripe_res.into_iter().flatten() {
        slots[rel_idx] = item;
    }
    Ok(slots)
}

impl QuartetColumnCountScratch {
    #[inline]
    fn reset(&mut self, centroid: &[Residue], width: ColumnCountWidth) {
        let centroid_len = centroid.len();
        match width {
            ColumnCountWidth::U16 => {
                self.u16_counts.clear();
                self.u16_counts.resize(centroid_len, [0u16; Residue::COUNT]);
                for (c_idx, &res) in centroid.iter().enumerate() {
                    self.u16_counts[c_idx][res.as_usize()] += 1;
                }
            }
            ColumnCountWidth::U32 => {
                self.u32_counts.clear();
                self.u32_counts.resize(centroid_len, [0u32; Residue::COUNT]);
                for (c_idx, &res) in centroid.iter().enumerate() {
                    self.u32_counts[c_idx][res.as_usize()] += 1;
                }
            }
        }
    }

    #[inline]
    fn decode_cigar_member(
        &mut self,
        centroid: &[Residue],
        mem_slice: &[Residue],
        q_start: u16,
        cigar_bytes: &[u8],
        width: ColumnCountWidth,
    ) -> anyhow::Result<pvault_core::delta::EncodedMemberDelta> {
        match width {
            ColumnCountWidth::U16 => decode_cigar_to_delta(
                centroid,
                mem_slice,
                q_start,
                cigar_bytes,
                self.u16_counts.as_mut_slice(),
            ),
            ColumnCountWidth::U32 => decode_cigar_to_delta(
                centroid,
                mem_slice,
                q_start,
                cigar_bytes,
                self.u32_counts.as_mut_slice(),
            ),
        }
    }

    #[inline]
    fn compute_entropy_bins(
        &self,
        centroid_len: usize,
        width: ColumnCountWidth,
    ) -> Vec<EntropyBin> {
        let mut col_entropy_bins = Vec::with_capacity(centroid_len);
        match width {
            ColumnCountWidth::U16 => compute_column_entropy_bins_u16_into(
                centroid_len,
                &self.u16_counts,
                &mut col_entropy_bins,
            ),
            ColumnCountWidth::U32 => compute_column_entropy_bins_into(
                centroid_len,
                &self.u32_counts,
                &mut col_entropy_bins,
            ),
        }
        col_entropy_bins
    }
}

fn build_cluster_from_cigar_slice(
    source: &BatchRecordSource<'_>,
    cid: MemberSeqId,
    rows: &[CompactCigarRow],
    cigar_arena: &[u8],
    scratch: &mut QuartetWorkerScratch,
) -> anyhow::Result<Option<IngestCluster>> {
    let Some(c_resolved) = source.resolve_centroid_and_biophys_borrowed(
        cid,
        &mut scratch.centroid_seq,
        &mut scratch.hdr,
    )?
    else {
        source.note_skipped_cluster_members(rows);
        return Ok(None);
    };
    let c_acc = c_resolved.view.accession.to_owned();
    let c_desc = c_resolved.view.description.to_owned();
    let c_tax = c_resolved.view.tax_id;
    let c_pre_meta = c_resolved.view.pre_meta;
    let c_termini = c_resolved.termini;
    let c_biophys = c_resolved.biophys;
    let centroid = c_resolved.seq.to_vec();
    let centroid_len = centroid.len();
    let centroid_len_u16 = u16::try_from(centroid_len)?;
    let fam_name = c_acc.clone();
    let has_non_centroid = rows.iter().any(|r| r.mid != cid);
    let width = ColumnCountWidth::from_row_count(rows.len());
    if has_non_centroid {
        scratch.col_counts.reset(&centroid, width);
    }
    let mut members = Vec::with_capacity(rows.len() + 1);
    let mut centroid_member =
        IngestMember::centroid(c_acc, c_desc, c_tax, centroid_len_u16).with_termini(c_termini);
    centroid_member.pre_meta = c_pre_meta;
    centroid_member.pre_biophys = Some(c_biophys);
    members.push(centroid_member);

    for row in rows {
        if row.mid == cid {
            continue;
        }
        let Some(resolved) = source.resolve_member_slice_and_biophys_borrowed(
            cid,
            row,
            cigar_arena,
            &mut scratch.member_seq,
            &mut scratch.hdr,
        )?
        else {
            continue;
        };
        let t_s = usize::from(resolved.t_start);
        let t_e = usize::from(resolved.t_end);
        let window_slice = &resolved.full_seq[t_s..=t_e];
        let encoded = scratch.col_counts.decode_cigar_member(
            &centroid,
            window_slice,
            row.q_start,
            resolved.cigar_bytes,
            width,
        )?;
        let full_seq_len = u16::try_from(resolved.full_seq.len())?;
        let core_end_excl = t_s + usize::from(encoded.seq_len);
        let n_prefix = resolved.full_seq[..t_s].to_vec();
        let c_suffix = resolved.full_seq[core_end_excl..].to_vec();
        let mut member = IngestMember::aligned_member(
            resolved.view.accession.to_owned(),
            resolved.view.description.to_owned(),
            resolved.view.tax_id,
            full_seq_len,
            encoded.pct_id,
            encoded.cov,
            encoded.delta,
        )
        .with_termini(resolved.termini)
        .with_overhangs(n_prefix, c_suffix);
        member.pre_meta = resolved.view.pre_meta;
        member.pre_biophys = Some(resolved.biophys);
        members.push(member);
    }

    let col_entropy_bins = if members.len() <= 1 {
        vec![EntropyBin::Conserved; centroid_len]
    } else {
        scratch.col_counts.compute_entropy_bins(centroid_len, width)
    };

    Ok(Some(IngestCluster {
        family_accession: fam_name.clone(),
        family_id_name: fam_name,
        centroid,
        col_entropy_bins,
        members,
    }))
}

pub(crate) fn build_cigar_batch_clusters_from_source(
    source: &BatchRecordSource<'_>,
    batch: &CigarClusterBatch,
) -> anyhow::Result<Vec<Option<IngestCluster>>> {
    build_cigar_batch_range_clusters_from_source(source, batch, 0, batch.cluster_cids.len())
}

pub(crate) fn build_cigar_batch_range_clusters_from_source(
    source: &BatchRecordSource<'_>,
    batch: &CigarClusterBatch,
    start_cluster: usize,
    end_cluster: usize,
) -> anyhow::Result<Vec<Option<IngestCluster>>> {
    map_cigar_batch_range_parallel(
        source,
        batch,
        start_cluster,
        end_cluster,
        |scratch, cid, rows, cigar_arena| {
            build_cluster_from_cigar_slice(source, cid, rows, cigar_arena, scratch)
        },
    )
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ColumnCountWidth {
    U16,
    U32,
}

impl ColumnCountWidth {
    #[inline]
    fn from_row_count(row_count: usize) -> Self {
        if row_count < usize::from(u16::MAX) {
            Self::U16
        } else {
            Self::U32
        }
    }
}

#[derive(Copy, Clone)]
struct StagedMemberDelta {
    ops_start: u32,
    ops_end: u32,
    start_pos: u16,
    full_seq_len: u16,
    n_prefix_len: u16,
    c_suffix_len: u16,
    n_packed_off: usize,
    c_packed_off: usize,
    pct_id: u8,
    cov: u8,
}

#[derive(Copy, Clone)]
struct MemberOverhangSlices<'a> {
    n_prefix: &'a [Residue],
    c_suffix: &'a [Residue],
    full_seq_len: u16,
}

#[derive(Copy, Clone)]
struct StagedPackedOverhangs {
    n_prefix_len: u16,
    n_packed_off: usize,
    c_suffix_len: u16,
    c_packed_off: usize,
}

#[derive(Default)]
struct ClusterDeltaAccumulator {
    col_counts_u16: Vec<[u16; Residue::COUNT]>,
    col_counts: Vec<[u32; Residue::COUNT]>,
    col_entropy_bins: Vec<EntropyBin>,
    delta_arena: DeltaOpArena,
    overhang_packed_arena: Vec<u8>,
    member_deltas: Vec<StagedMemberDelta>,
    rans_scratch: DeltaEncodeScratch,
}

struct EncodedDeltaStreams {
    cluster_delta_buf: Vec<u8>,
    seq_entries: Vec<RawSeqEntry>,
    member_exact_delta_lens: Vec<u32>,
    local_delta_offsets: Vec<ClusterDeltaOffset>,
}

#[inline]
fn append_packed_overhang(arena: &mut Vec<u8>, residues: &[Residue]) -> usize {
    let start = arena.len();
    let byte_len = packed_5bit_byte_len(residues.len());
    if byte_len > 0 {
        arena.resize(start + byte_len, 0u8);
        pack_residues_5bit_into(residues, &mut arena[start..start + byte_len]);
    }
    start
}

impl ClusterDeltaAccumulator {
    #[inline]
    fn reset_for_cluster(&mut self, c_seq: &[Residue], width: ColumnCountWidth) {
        let centroid_len = c_seq.len();
        match width {
            ColumnCountWidth::U16 => {
                self.col_counts_u16.clear();
                self.col_counts_u16
                    .resize(centroid_len, [0u16; Residue::COUNT]);
                for (col_idx, &res) in c_seq.iter().enumerate() {
                    self.col_counts_u16[col_idx][res.as_usize()] += 1;
                }
            }
            ColumnCountWidth::U32 => {
                self.col_counts.clear();
                self.col_counts.resize(centroid_len, [0u32; Residue::COUNT]);
                for (col_idx, &res) in c_seq.iter().enumerate() {
                    self.col_counts[col_idx][res.as_usize()] += 1;
                }
            }
        }
        self.delta_arena.clear();
        self.overhang_packed_arena.clear();
        self.member_deltas.clear();
    }

    #[inline]
    fn clear_deltas(&mut self) {
        self.delta_arena.clear();
        self.overhang_packed_arena.clear();
        self.member_deltas.clear();
    }

    #[inline]
    fn decode_cigar_stats(
        &mut self,
        c_seq: &[Residue],
        mem_slice: &[Residue],
        q_start: u16,
        cigar_bytes: &[u8],
        width: ColumnCountWidth,
    ) -> anyhow::Result<pvault_core::delta::DecodedCompactCigarStats> {
        match width {
            ColumnCountWidth::U16 => decode_cigar_to_compact_delta_into(
                c_seq,
                mem_slice,
                q_start,
                cigar_bytes,
                self.col_counts_u16.as_mut_slice(),
                &mut self.delta_arena,
            ),
            ColumnCountWidth::U32 => decode_cigar_to_compact_delta_into(
                c_seq,
                mem_slice,
                q_start,
                cigar_bytes,
                self.col_counts.as_mut_slice(),
                &mut self.delta_arena,
            ),
        }
    }

    #[inline]
    fn stage_member_with_overhangs(
        &mut self,
        stats: &pvault_core::delta::DecodedCompactCigarStats,
        overhangs: MemberOverhangSlices<'_>,
    ) -> anyhow::Result<StagedPackedOverhangs> {
        let n_prefix_len = u16::try_from(overhangs.n_prefix.len())?;
        let c_suffix_len = u16::try_from(overhangs.c_suffix.len())?;
        let n_packed_off =
            append_packed_overhang(&mut self.overhang_packed_arena, overhangs.n_prefix);
        let c_packed_off =
            append_packed_overhang(&mut self.overhang_packed_arena, overhangs.c_suffix);
        self.member_deltas.push(StagedMemberDelta {
            ops_start: stats.ops_start,
            ops_end: stats.ops_end,
            start_pos: stats.start_pos,
            full_seq_len: overhangs.full_seq_len,
            n_prefix_len,
            c_suffix_len,
            n_packed_off,
            c_packed_off,
            pct_id: stats.pct_id,
            cov: stats.cov,
        });
        Ok(StagedPackedOverhangs {
            n_prefix_len,
            n_packed_off,
            c_suffix_len,
            c_packed_off,
        })
    }

    #[inline]
    fn packed_overhang_slices(&self, staged: StagedPackedOverhangs) -> (&[u8], &[u8]) {
        let n_bytes = packed_5bit_byte_len(usize::from(staged.n_prefix_len));
        let c_bytes = packed_5bit_byte_len(usize::from(staged.c_suffix_len));
        (
            &self.overhang_packed_arena[staged.n_packed_off..staged.n_packed_off + n_bytes],
            &self.overhang_packed_arena[staged.c_packed_off..staged.c_packed_off + c_bytes],
        )
    }

    #[inline]
    fn compute_entropy_bins(&mut self, centroid_len: usize, width: ColumnCountWidth) {
        match width {
            ColumnCountWidth::U16 => compute_column_entropy_bins_u16_into(
                centroid_len,
                &self.col_counts_u16,
                &mut self.col_entropy_bins,
            ),
            ColumnCountWidth::U32 => compute_column_entropy_bins_into(
                centroid_len,
                &self.col_counts,
                &mut self.col_entropy_bins,
            ),
        }
    }

    fn encode_staged_deltas(
        &mut self,
        centroid_seq: &[Residue],
        centroid_len: u16,
        total_members: usize,
        tables: &FrozenStaticCdfTables,
    ) -> anyhow::Result<EncodedDeltaStreams> {
        let mut cluster_delta_buf = Vec::with_capacity(self.member_deltas.len() * 12);
        let mut seq_entries = Vec::with_capacity(total_members);
        let mut member_exact_delta_lens = Vec::with_capacity(total_members);
        let mut local_delta_offsets = Vec::with_capacity(total_members);

        seq_entries.push(RawSeqEntry {
            local_delta_len: 0,
            seq_len: centroid_len,
            pct_id_to_centroid: 100,
            cov_to_centroid: 100,
        });
        member_exact_delta_lens.push(0);
        local_delta_offsets.push(ClusterDeltaOffset::ZERO);

        for md in &self.member_deltas {
            let rec_start = cluster_delta_buf.len();
            let rec_start_u32 = u32::try_from(rec_start).map_err(|_| {
                anyhow::anyhow!("Cluster delta record start offset {rec_start} exceeds u32::MAX")
            })?;
            let n_bytes = packed_5bit_byte_len(usize::from(md.n_prefix_len));
            let c_bytes = packed_5bit_byte_len(usize::from(md.c_suffix_len));
            let overhangs = PackedOverhangSlices {
                n_prefix_len: md.n_prefix_len,
                n_prefix_5bit: &self.overhang_packed_arena
                    [md.n_packed_off..md.n_packed_off + n_bytes],
                c_suffix_len: md.c_suffix_len,
                c_suffix_5bit: &self.overhang_packed_arena
                    [md.c_packed_off..md.c_packed_off + c_bytes],
            };
            let ops_slice = &self.delta_arena.ops[md.ops_start as usize..md.ops_end as usize];
            try_encode_packed_compact_member_frame_with_scratch(
                &DeltaEncodeContext {
                    tables,
                    centroid: centroid_seq,
                    col_entropy_bins: &self.col_entropy_bins,
                    pct_id_to_centroid: md.pct_id,
                },
                overhangs,
                md.start_pos,
                ops_slice,
                &self.delta_arena,
                &mut self.rans_scratch,
                &mut cluster_delta_buf,
            )?;
            let _ = u32::try_from(cluster_delta_buf.len()).map_err(|_| {
                anyhow::anyhow!(
                    "Cluster delta_block_len ({} bytes) exceeds u32::MAX",
                    cluster_delta_buf.len()
                )
            })?;
            let exact_len = u32::try_from(cluster_delta_buf.len() - rec_start)?;
            let local_delta_len =
                u16::try_from(exact_len).unwrap_or(LARGE_MEMBER_DELTA_ESCAPE_SENTINEL);
            seq_entries.push(RawSeqEntry {
                local_delta_len,
                seq_len: md.full_seq_len,
                pct_id_to_centroid: md.pct_id,
                cov_to_centroid: md.cov,
            });
            member_exact_delta_lens.push(exact_len);
            local_delta_offsets.push(ClusterDeltaOffset(rec_start_u32));
        }

        Ok(EncodedDeltaStreams {
            cluster_delta_buf,
            seq_entries,
            member_exact_delta_lens,
            local_delta_offsets,
        })
    }
}

#[derive(Default)]
struct FusedCigarWorkerScratch {
    centroid_seq: Vec<Residue>,
    member_seq: Vec<Residue>,
    hdr: HeaderResolveScratch,
    acc: ClusterDeltaAccumulator,
}

pub(crate) fn calibrate_tables_from_cigar_batch_range(
    source: &BatchRecordSource<'_>,
    batch: &CigarClusterBatch,
    start_cluster: usize,
    end_cluster: usize,
) -> anyhow::Result<FrozenStaticCdfTables> {
    let mut trainer = CorpusTrainer::from_default_biological_priors(1);
    let end = end_cluster.min(batch.cluster_cids.len());
    if start_cluster >= end {
        return Ok(trainer.build());
    }
    let num_clusters = end - start_cluster;
    let step = (num_clusters / 2048).max(1);
    let mut scratch = FusedCigarWorkerScratch::default();

    for c_idx in (start_cluster..end).step_by(step) {
        calibrate_single_cigar_cluster(source, batch, c_idx, &mut scratch, &mut trainer)?;
    }

    Ok(trainer.build())
}

fn calibrate_single_cigar_cluster(
    source: &BatchRecordSource<'_>,
    batch: &CigarClusterBatch,
    c_idx: usize,
    scratch: &mut FusedCigarWorkerScratch,
    trainer: &mut CorpusTrainer,
) -> anyhow::Result<()> {
    let cid = batch.cluster_cids[c_idx];
    let s = batch.cluster_offsets[c_idx] as usize;
    let e = batch.cluster_offsets[c_idx + 1] as usize;
    let rows = &batch.rows[s..e];
    if !rows.iter().any(|r| r.mid != cid) {
        return Ok(());
    }
    let Some(c_seq) = source.resolve_seq_borrowed(cid, &mut scratch.centroid_seq)? else {
        source.note_skipped_cluster_members(rows);
        return Ok(());
    };
    let Some(centroid_len_u16) = u16::try_from(c_seq.len()).ok() else {
        return Ok(());
    };
    let centroid_len = usize::from(centroid_len_u16);
    let width = ColumnCountWidth::from_row_count(rows.len());
    scratch.acc.reset_for_cluster(c_seq, width);

    for row in rows {
        if row.mid == cid {
            continue;
        }
        let Some((core_slice, cigar_bytes)) = source.resolve_member_core_borrowed(
            cid,
            row,
            &batch.cigar_arena,
            &mut scratch.member_seq,
        )?
        else {
            continue;
        };
        let stats =
            scratch
                .acc
                .decode_cigar_stats(c_seq, core_slice, row.q_start, cigar_bytes, width)?;
        scratch.acc.stage_member_with_overhangs(
            &stats,
            MemberOverhangSlices {
                n_prefix: &[],
                c_suffix: &[],
                full_seq_len: stats.seq_len,
            },
        )?;
    }

    if scratch.acc.member_deltas.is_empty() {
        return Ok(());
    }
    scratch.acc.compute_entropy_bins(centroid_len, width);

    for md in &scratch.acc.member_deltas {
        let ops_slice = &scratch.acc.delta_arena.ops[md.ops_start as usize..md.ops_end as usize];
        trainer.observe_compact_delta_ops(
            c_seq,
            &scratch.acc.col_entropy_bins,
            md.pct_id,
            ops_slice,
            &scratch.acc.delta_arena,
        );
    }
    Ok(())
}

struct StagedClusterMetadata {
    family_acc_len: u16,
    family_hash: u64,
    centroid_hash: SeqHash64,
    centroid_pre: PreDecomposedMemberMeta,
    header_arena: String,
    member_meta: Vec<EncodedMemberMetaRecord>,
    member_biophys: Vec<RawSeqBiophys>,
    member_termini: Vec<SequenceTermini>,
    cluster_bio_digest: BiologicalContentAccumulator,
    cluster_residues: u64,
}

#[derive(Copy, Clone)]
struct MemberMetadataInput<'a> {
    view: &'a BorrowedHeaderView<'a>,
    termini: SequenceTermini,
    biophys: RawSeqBiophys,
    full_seq_len: u16,
    pct_id: u8,
    cov: u8,
    n_prefix_len: u16,
    n_prefix_5bit: &'a [u8],
    c_suffix_len: u16,
    c_suffix_5bit: &'a [u8],
}

impl StagedClusterMetadata {
    fn from_centroid(
        centroid_seq: &[Residue],
        centroid_len: u16,
        c_view: &BorrowedHeaderView<'_>,
        c_termini: SequenceTermini,
        c_biophys: RawSeqBiophys,
        cap_members: usize,
    ) -> Self {
        let mut c_tax = c_view.tax_id;
        let c_desc_ref = c_view.description;
        let (c_acc_cow, centroid_pre) = if let Some(pre) = c_view.pre_meta {
            (std::borrow::Cow::Borrowed(c_view.accession), pre)
        } else {
            let acc_cow = pvault_storage::metadata::enrich_borrowed_header(
                c_view.accession,
                c_desc_ref,
                &mut c_tax,
            );
            let (pre, resolved_tax) =
                PreDecomposedMemberMeta::from_member_with_resolved_tax(&acc_cow, c_desc_ref, c_tax);
            c_tax = resolved_tax;
            (acc_cow, pre)
        };
        let c_acc_ref = c_acc_cow.as_ref();

        let family_hash = if c_acc_ref.is_empty() {
            0
        } else {
            hash_family_accession(c_acc_ref)
        };
        let centroid_hash = SeqHash64::compute(centroid_seq);
        let mut cluster_bio_digest = BiologicalContentAccumulator::new();
        let mut header_arena = String::with_capacity(cap_members * 48);
        let mut member_meta = Vec::with_capacity(cap_members);
        let mut member_biophys = Vec::with_capacity(cap_members);
        let mut member_termini = Vec::with_capacity(cap_members);

        member_biophys.push(c_biophys);
        member_termini.push(c_termini);

        let (c_acc_str, family_acc_len) = clamp_str_to_u16_char_boundary(c_acc_ref);
        let (c_desc_str, c_desc_len) = clamp_str_to_u16_char_boundary(c_desc_ref);
        header_arena.push_str(c_acc_str);
        header_arena.push_str(c_desc_str);
        member_meta.push(EncodedMemberMetaRecord {
            acc_offset: 0,
            acc_len: family_acc_len,
            desc_len: c_desc_len,
            tax_id: c_tax,
            seq_len: centroid_len,
            pre: centroid_pre,
        });
        cluster_bio_digest.record_sequence_with_termini(
            centroid_hash,
            c_tax,
            c_acc_str,
            centroid_len,
            c_termini,
        );

        Self {
            family_acc_len,
            family_hash,
            centroid_hash,
            centroid_pre,
            header_arena,
            member_meta,
            member_biophys,
            member_termini,
            cluster_bio_digest,
            cluster_residues: u64::from(centroid_len),
        }
    }

    fn record_member(&mut self, input: MemberMetadataInput<'_>) -> anyhow::Result<()> {
        self.member_biophys.push(input.biophys);
        self.member_termini.push(input.termini);
        self.cluster_residues += u64::from(input.full_seq_len);

        let m_view = input.view;
        let mut m_tax = m_view.tax_id;
        let m_desc_ref = m_view.description;
        let (m_acc_cow, mut m_pre) = if let Some(pre) = m_view.pre_meta {
            (std::borrow::Cow::Borrowed(m_view.accession), pre)
        } else {
            let acc_cow = pvault_storage::metadata::enrich_borrowed_header(
                m_view.accession,
                m_desc_ref,
                &mut m_tax,
            );
            let (pre, resolved_tax) =
                PreDecomposedMemberMeta::from_member_with_resolved_tax(&acc_cow, m_desc_ref, m_tax);
            m_tax = resolved_tax;
            (acc_cow, pre)
        };
        let m_acc_ref = m_acc_cow.as_ref();
        if m_pre.gene_symbol.is_none() {
            m_pre.gene_symbol = self.centroid_pre.gene_symbol;
        }
        if m_pre.pe == ProteinExistence::Unknown {
            m_pre.pe = self.centroid_pre.pe;
        }
        if m_pre.ec.is_none() {
            m_pre.ec = self.centroid_pre.ec;
        }
        if m_pre.locations.is_empty() {
            m_pre.locations = self.centroid_pre.locations;
        }
        let (m_acc_str, m_acc_len) = clamp_str_to_u16_char_boundary(m_acc_ref);
        let (m_desc_str, m_desc_len) = clamp_str_to_u16_char_boundary(m_desc_ref);
        let acc_offset = u32::try_from(self.header_arena.len())?;
        self.header_arena.push_str(m_acc_str);
        self.header_arena.push_str(m_desc_str);
        self.member_meta.push(EncodedMemberMetaRecord {
            acc_offset,
            acc_len: m_acc_len,
            desc_len: m_desc_len,
            tax_id: m_tax,
            seq_len: input.full_seq_len,
            pre: m_pre,
        });
        let bio_entry = IndexedBioEntry::new(
            self.centroid_hash,
            m_tax,
            m_acc_str,
            input.full_seq_len,
            input.pct_id,
            input.cov,
            input.termini,
        )
        .with_packed_overhangs(
            input.n_prefix_5bit,
            input.n_prefix_len,
            input.c_suffix_5bit,
            input.c_suffix_len,
        );
        self.cluster_bio_digest.record_indexed_bio_entry(bio_entry);
        Ok(())
    }
}

fn finalize_encoded_cluster(
    centroid_seq: &[Residue],
    centroid_len: u16,
    width: ColumnCountWidth,
    tables: &FrozenStaticCdfTables,
    acc: &mut ClusterDeltaAccumulator,
    meta: StagedClusterMetadata,
) -> anyhow::Result<EncodedCluster> {
    let centroid_len_usize = usize::from(centroid_len);
    let packed_centroid_aa = pack_residues_5bit(centroid_seq);
    let packed_centroid_ent = if acc.member_deltas.is_empty() {
        Vec::new()
    } else {
        acc.compute_entropy_bins(centroid_len_usize, width);
        pack_entropy_2bit(&acc.col_entropy_bins)
    };

    let mut syncmer_buckets = Vec::with_capacity(centroid_len_usize / 2);
    extract_open_syncmers_residues(centroid_seq, &mut syncmer_buckets);

    let streams =
        acc.encode_staged_deltas(centroid_seq, centroid_len, meta.member_meta.len(), tables)?;
    let cluster_biophys_zone =
        ClusterBiophysZone::from_members(centroid_seq, &meta.member_biophys, &streams.seq_entries);

    Ok(EncodedCluster {
        centroid_len,
        family_acc_len: meta.family_acc_len,
        packed_centroid_aa,
        packed_centroid_ent,
        syncmer_buckets,
        cluster_delta_buf: streams.cluster_delta_buf,
        seq_entries: streams.seq_entries,
        member_exact_delta_lens: streams.member_exact_delta_lens,
        local_delta_offsets: streams.local_delta_offsets,
        member_biophys: meta.member_biophys,
        member_termini: meta.member_termini,
        cluster_biophys_zone,
        header_arena: meta.header_arena,
        member_meta: meta.member_meta,
        cluster_residues: meta.cluster_residues,
        family_hash: meta.family_hash,
        cluster_bio_digest: meta.cluster_bio_digest,
    })
}

fn encode_cluster_from_cigar_slice_directly(
    source: &BatchRecordSource<'_>,
    cid: MemberSeqId,
    rows: &[CompactCigarRow],
    cigar_arena: &[u8],
    tables: &FrozenStaticCdfTables,
    scratch: &mut FusedCigarWorkerScratch,
) -> anyhow::Result<Option<EncodedCluster>> {
    let Some(c_resolved) = source.resolve_centroid_and_biophys_borrowed(
        cid,
        &mut scratch.centroid_seq,
        &mut scratch.hdr,
    )?
    else {
        source.note_skipped_cluster_members(rows);
        return Ok(None);
    };
    let centroid_seq = c_resolved.seq;
    let centroid_len = u16::try_from(centroid_seq.len())?;
    let mut meta = StagedClusterMetadata::from_centroid(
        centroid_seq,
        centroid_len,
        &c_resolved.view,
        c_resolved.termini,
        c_resolved.biophys,
        rows.len() + 1,
    );

    let width = ColumnCountWidth::from_row_count(rows.len());
    if rows.iter().any(|r| r.mid != cid) {
        scratch.acc.reset_for_cluster(centroid_seq, width);
    } else {
        scratch.acc.clear_deltas();
    }

    for row in rows {
        if row.mid == cid {
            continue;
        }
        let Some(m_resolved) = source.resolve_member_slice_and_biophys_borrowed(
            cid,
            row,
            cigar_arena,
            &mut scratch.member_seq,
            &mut scratch.hdr,
        )?
        else {
            continue;
        };
        let t_s = usize::from(m_resolved.t_start);
        let t_e = usize::from(m_resolved.t_end);
        let window_slice = &m_resolved.full_seq[t_s..=t_e];
        let stats = scratch.acc.decode_cigar_stats(
            centroid_seq,
            window_slice,
            row.q_start,
            m_resolved.cigar_bytes,
            width,
        )?;
        let full_seq_len = u16::try_from(m_resolved.full_seq.len())?;
        let core_end_excl = t_s + usize::from(stats.seq_len);
        let staged_overhangs = scratch.acc.stage_member_with_overhangs(
            &stats,
            MemberOverhangSlices {
                n_prefix: &m_resolved.full_seq[..t_s],
                c_suffix: &m_resolved.full_seq[core_end_excl..],
                full_seq_len,
            },
        )?;
        let (n_prefix_5bit, c_suffix_5bit) = scratch.acc.packed_overhang_slices(staged_overhangs);
        meta.record_member(MemberMetadataInput {
            view: &m_resolved.view,
            termini: m_resolved.termini,
            biophys: m_resolved.biophys,
            full_seq_len,
            pct_id: stats.pct_id,
            cov: stats.cov,
            n_prefix_len: staged_overhangs.n_prefix_len,
            n_prefix_5bit,
            c_suffix_len: staged_overhangs.c_suffix_len,
            c_suffix_5bit,
        })?;
    }

    finalize_encoded_cluster(
        centroid_seq,
        centroid_len,
        width,
        tables,
        &mut scratch.acc,
        meta,
    )
    .map(Some)
}

/// Fused single-pass parallel quartet batch encoder:
/// decodes CIGAR alignments, computes column entropy, extracts syncmers, decomposes headers,
/// and rANS-encodes member deltas directly into `Vec<EncodedCluster>` in a single Rayon pass
/// with zero intermediate `IngestCluster`, `String`, or per-member `Vec<DeltaOp>` allocations.
pub(crate) fn encode_cigar_batch_directly_parallel(
    source: &BatchRecordSource<'_>,
    batch: &CigarClusterBatch,
    tables: &FrozenStaticCdfTables,
) -> anyhow::Result<Vec<EncodedCluster>> {
    encode_cigar_batch_range_directly_parallel(source, batch, 0, batch.cluster_cids.len(), tables)
}

pub(crate) fn encode_cigar_batch_range_directly_parallel(
    source: &BatchRecordSource<'_>,
    batch: &CigarClusterBatch,
    start_cluster: usize,
    end_cluster: usize,
    tables: &FrozenStaticCdfTables,
) -> anyhow::Result<Vec<EncodedCluster>> {
    let slots = map_cigar_batch_range_parallel(
        source,
        batch,
        start_cluster,
        end_cluster,
        |scratch, cid, rows, cigar_arena| {
            encode_cluster_from_cigar_slice_directly(
                source,
                cid,
                rows,
                cigar_arena,
                tables,
                scratch,
            )
        },
    )?;
    Ok(slots.into_iter().flatten().collect())
}

/// Unified streaming alignment batch reader supporting both legacy 12-column `_aln.tsv[.gz]`
/// and prebuilt 11-column `MMseqs2` `exprofiledb` `_aln` + `_aln.index` `ffindex` files.
pub(crate) enum AlnClusterStream {
    Tsv {
        reader: BufferedFileStream,
        raw_line: Vec<u8>,
        cur_cid: Option<MemberSeqId>,
        pending_first_row: Option<(MemberSeqId, CompactCigarRow, Vec<u8>)>,
    },
    Ffindex(FfindexRecordStream),
}

impl AlnClusterStream {
    pub(crate) fn open(aln_path: &Path) -> anyhow::Result<Self> {
        if let Some(index_path) = ffindex_companion_path(aln_path) {
            Ok(Self::Ffindex(FfindexRecordStream::open(
                aln_path,
                &index_path,
            )?))
        } else {
            Ok(Self::Tsv {
                reader: open_buffered_stream(aln_path)?,
                raw_line: Vec::with_capacity(512),
                cur_cid: None,
                pending_first_row: None,
            })
        }
    }

    pub(crate) fn read_next_batch(
        &mut self,
        batch: &mut CigarClusterBatch,
    ) -> anyhow::Result<bool> {
        self.read_next_batch_visiting(batch, None)
    }

    pub(crate) fn read_next_batch_visiting(
        &mut self,
        batch: &mut CigarClusterBatch,
        visited_corpus: Option<&DirectFfindexCorpus>,
    ) -> anyhow::Result<bool> {
        match self {
            Self::Tsv {
                reader,
                raw_line,
                cur_cid,
                pending_first_row,
            } => read_next_cigar_batch(reader, raw_line, cur_cid, pending_first_row, batch),
            Self::Ffindex(ff) => read_next_ffindex_cigar_batch(ff, batch, visited_corpus),
        }
    }
}

#[inline]
fn next_tab_field<'a>(rem: &mut &'a [u8]) -> Option<&'a [u8]> {
    if rem.is_empty() {
        return None;
    }
    if let Some(pos) = memchr::memchr(b'\t', rem) {
        let field = &(*rem)[..pos];
        *rem = &(*rem)[pos + 1..];
        Some(field)
    } else {
        let field = *rem;
        *rem = &[];
        Some(field)
    }
}

struct ParsedTabCigarRow<'a> {
    cid: MemberSeqId,
    mid: MemberSeqId,
    q_start: u16,
    t_start: u16,
    t_end: u16,
    cigar_raw: &'a [u8],
}

#[inline]
fn parse_tab_cigar_row(trimmed: &[u8]) -> Option<ParsedTabCigarRow<'_>> {
    let mut rem_cols = trimmed;
    let cid_s = next_tab_field(&mut rem_cols)?;
    let mid_s = next_tab_field(&mut rem_cols)?;
    if rem_cols.is_empty() {
        return None;
    }
    let cid = MemberSeqId(parse_ascii_u32(cid_s)?);
    let mid = MemberSeqId(parse_ascii_u32(mid_s)?);
    if cid == mid {
        return Some(ParsedTabCigarRow {
            cid,
            mid,
            q_start: 0,
            t_start: 0,
            t_end: 0,
            cigar_raw: b"",
        });
    }
    let _score = next_tab_field(&mut rem_cols);
    let _seq_id = next_tab_field(&mut rem_cols);
    let _eval = next_tab_field(&mut rem_cols);
    let qs_s = next_tab_field(&mut rem_cols)?;
    let _qe_s = next_tab_field(&mut rem_cols);
    let _ql_s = next_tab_field(&mut rem_cols);
    let ts_s = next_tab_field(&mut rem_cols)?;
    let te_s = next_tab_field(&mut rem_cols)?;
    let _tl_s = next_tab_field(&mut rem_cols);
    let cigar_raw = next_tab_field(&mut rem_cols)?;
    Some(ParsedTabCigarRow {
        cid,
        mid,
        q_start: parse_ascii_u16(qs_s)?,
        t_start: parse_ascii_u16(ts_s)?,
        t_end: parse_ascii_u16(te_s)?,
        cigar_raw,
    })
}

fn read_next_ffindex_cigar_batch(
    ff: &mut FfindexRecordStream,
    batch: &mut CigarClusterBatch,
    visited_corpus: Option<&DirectFfindexCorpus>,
) -> anyhow::Result<bool> {
    while let Some((_profile_id, payload)) = ff.next_record()? {
        let mut cluster_cid: Option<MemberSeqId> = None;
        let mut rem_payload = payload;
        while !rem_payload.is_empty() {
            let raw_line = if let Some(nl) = memchr::memchr(b'\n', rem_payload) {
                let line = &rem_payload[..nl];
                rem_payload = &rem_payload[nl + 1..];
                line
            } else {
                let line = rem_payload;
                rem_payload = &[];
                line
            };
            let trimmed = trim_ascii_slice(raw_line);
            if trimmed.is_empty() {
                continue;
            }
            let mut cols = trimmed
                .split(u8::is_ascii_whitespace)
                .filter(|s| !s.is_empty());
            let Some(mid_s) = cols.next() else { continue };
            let Some(mid_u32) = parse_ascii_u32(mid_s) else {
                if cluster_cid.is_none() {
                    break;
                }
                continue;
            };
            let mid = MemberSeqId(mid_u32);
            if let Some(corpus) = visited_corpus {
                corpus.mark_visited(mid);
            }
            let Some(cid) = cluster_cid else {
                cluster_cid = Some(mid);
                continue;
            };
            if mid == cid {
                continue;
            }
            let _score = cols.next();
            let _seq_id = cols.next();
            let _eval = cols.next();
            let Some(qs_s) = cols.next() else { continue };
            let _qe_s = cols.next();
            let _ql_s = cols.next();
            let Some(ts_s) = cols.next() else { continue };
            let Some(te_s) = cols.next() else { continue };
            let _tl_s = cols.next();
            let Some(cigar_raw) = cols.next() else {
                continue;
            };
            let (Some(q_start), Some(t_start), Some(t_end)) = (
                parse_ascii_u16(qs_s),
                parse_ascii_u16(ts_s),
                parse_ascii_u16(te_s),
            ) else {
                if let Some(corpus) = visited_corpus {
                    corpus.inspect_and_record_oversize(mid);
                }
                continue;
            };
            let cigar_bytes = trim_ascii_slice(cigar_raw);
            let Some(cigar_len) = u16::try_from(cigar_bytes.len())
                .ok()
                .and_then(NonZeroU16::new)
            else {
                continue;
            };
            let cigar_offset = u32::try_from(batch.cigar_arena.len())
                .map_err(|_| anyhow::anyhow!("CIGAR batch arena offset overflows u32"))?;
            batch.cigar_arena.extend_from_slice(cigar_bytes);
            batch.rows.push(CompactCigarRow {
                mid,
                cigar_offset,
                q_start,
                t_start,
                t_end,
                cigar_len,
                _pad: 0,
            });
        }
        if let Some(cid) = cluster_cid {
            batch.finish_cluster(cid);
            if batch.should_flush() {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

pub(crate) fn read_next_cigar_batch<R: BufRead + ?Sized>(
    aln_reader: &mut R,
    raw_line: &mut Vec<u8>,
    cur_cid: &mut Option<MemberSeqId>,
    pending_first_row: &mut Option<(MemberSeqId, CompactCigarRow, Vec<u8>)>,
    batch: &mut CigarClusterBatch,
) -> anyhow::Result<bool> {
    if let Some((cid, mut row, cigar_bytes)) = pending_first_row.take() {
        *cur_cid = Some(cid);
        let cigar_offset = u32::try_from(batch.cigar_arena.len())
            .map_err(|_| anyhow::anyhow!("CIGAR batch arena offset overflows u32"))?;
        row.cigar_offset = cigar_offset;
        batch.cigar_arena.extend_from_slice(&cigar_bytes);
        batch.rows.push(row);
    }

    loop {
        raw_line.clear();
        if aln_reader.read_until(b'\n', raw_line)? == 0 {
            if let Some(last_cid) = cur_cid.take() {
                batch.finish_cluster(last_cid);
            }
            return Ok(true);
        }
        let trimmed = trim_ascii_slice(raw_line);
        if trimmed.is_empty() {
            continue;
        }
        let Some(ParsedTabCigarRow {
            cid,
            mid,
            q_start,
            t_start,
            t_end,
            cigar_raw,
        }) = parse_tab_cigar_row(trimmed)
        else {
            continue;
        };

        if *cur_cid != Some(cid)
            && let Some(prev_cid) = cur_cid.replace(cid)
        {
            batch.finish_cluster(prev_cid);
            if batch.should_flush() {
                if mid != cid {
                    let cigar_bytes = trim_ascii_slice(cigar_raw);
                    if let Some(cigar_len) = u16::try_from(cigar_bytes.len())
                        .ok()
                        .and_then(NonZeroU16::new)
                    {
                        *pending_first_row = Some((
                            cid,
                            CompactCigarRow {
                                mid,
                                cigar_offset: 0,
                                q_start,
                                t_start,
                                t_end,
                                cigar_len,
                                _pad: 0,
                            },
                            cigar_bytes.to_vec(),
                        ));
                    }
                }
                return Ok(false);
            }
        }

        if mid != cid {
            let cigar_bytes = trim_ascii_slice(cigar_raw);
            let Some(cigar_len) = u16::try_from(cigar_bytes.len())
                .ok()
                .and_then(NonZeroU16::new)
            else {
                continue;
            };
            let cigar_offset = u32::try_from(batch.cigar_arena.len())
                .map_err(|_| anyhow::anyhow!("CIGAR batch arena offset overflows u32"))?;
            batch.cigar_arena.extend_from_slice(cigar_bytes);
            batch.rows.push(CompactCigarRow {
                mid,
                cigar_offset,
                q_start,
                t_start,
                t_end,
                cigar_len,
                _pad: 0,
            });
        }
    }
}

pub(crate) fn read_next_bucket_aln_batch_with_scratch<R: Read>(
    reader: &mut R,
    batch: &mut CigarClusterBatch,
    raw_rows_scratch: &mut Vec<u8>,
) -> anyhow::Result<bool> {
    let mut hdr = [0u8; 12];
    loop {
        match reader.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(true),
            Err(e) => return Err(e.into()),
        }
        let cid = MemberSeqId(u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]));
        let row_count = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let arena_len = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        let base_cigar_off = u32::try_from(batch.cigar_arena.len())
            .map_err(|_| anyhow::anyhow!("Bucket CIGAR batch arena offset overflows u32"))?;

        batch.rows.reserve(row_count);
        if row_count > 0 {
            let needed = row_count * 16;
            raw_rows_scratch.resize(needed, 0);
            reader.read_exact(&mut raw_rows_scratch[..needed])?;
            for rbuf in raw_rows_scratch[..needed].as_chunks::<16>().0 {
                let mid = MemberSeqId(u32::from_le_bytes([rbuf[0], rbuf[1], rbuf[2], rbuf[3]]));
                let rel_off = u32::from_le_bytes([rbuf[4], rbuf[5], rbuf[6], rbuf[7]]);
                let q_start = u16::from_le_bytes([rbuf[8], rbuf[9]]);
                let t_start = u16::from_le_bytes([rbuf[10], rbuf[11]]);
                let t_end = u16::from_le_bytes([rbuf[12], rbuf[13]]);
                let cigar_len_raw = u16::from_le_bytes([rbuf[14], rbuf[15]]);
                let cigar_len = NonZeroU16::new(cigar_len_raw)
                    .ok_or_else(|| anyhow::anyhow!("Zero cigar_len in BucketAlnSpool"))?;
                batch.rows.push(CompactCigarRow {
                    mid,
                    cigar_offset: base_cigar_off
                        .checked_add(rel_off)
                        .ok_or_else(|| anyhow::anyhow!("Bucket CIGAR offset overflow"))?,
                    q_start,
                    t_start,
                    t_end,
                    cigar_len,
                    _pad: 0,
                });
            }
        }
        let prev_arena_len = batch.cigar_arena.len();
        batch.cigar_arena.resize(prev_arena_len + arena_len, 0);
        reader.read_exact(&mut batch.cigar_arena[prev_arena_len..prev_arena_len + arena_len])?;
        batch.cluster_cids.push(cid);
        let rows_end = u32::try_from(batch.rows.len())
            .map_err(|_| anyhow::anyhow!("Bucket CIGAR batch row count overflows u32"))?;
        batch.cluster_offsets.push(rows_end);

        if batch.should_flush() {
            return Ok(false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_singleton_and_multimember_cigar_batch_entropy_and_lpt_equivalence() -> anyhow::Result<()>
    {
        let mut corpus =
            InMemoryQuartetCorpus::new_empty(1024, 512, QuartetCorpusLimits::default());
        let seq0_bytes = b"ACDEFGHIKLMNPQRSTVWY";
        let seq1_bytes = b"ACDEFGHIKLMNPQRSTVWF";
        let seq2_bytes = b"MNPQRSTVWYACDEFGHIKL";

        for (mid, (acc, seq_b)) in [
            (10u32, ("UniRef100_P00001_ECOLI", seq0_bytes.as_slice())),
            (11u32, ("UniRef100_P00002_ECOLI", seq1_bytes.as_slice())),
            (20u32, ("UniRef100_P00003_HUMAN", seq2_bytes.as_slice())),
        ] {
            corpus.push_header(mid, acc, "Rep", TaxId::new(562))?;
            let offset = corpus.seq_arena.len() as u64;
            corpus
                .seq_arena
                .extend(seq_b.iter().filter_map(|&b| Residue::from_ascii(b)));
            let len = NonZeroU16::new(u16::try_from(seq_b.len())?).unwrap();
            let slot = SpanSlot::from_index(corpus.seq_spans.len())?;
            corpus.seq_spans.push(CorpusSeqSpan { offset, len });
            corpus.seq_index.insert(MemberSeqId(mid), slot);
        }

        let source = BatchRecordSource::InMemory {
            hdr_arena: &corpus.hdr_arena,
            hdr_spans: &corpus.hdr_spans,
            hdr_index: &corpus.hdr_index,
            seq_arena: &corpus.seq_arena,
            seq_spans: &corpus.seq_spans,
            seq_index: &corpus.seq_index,
        };
        assert_eq!(source.peek_seq_len(MemberSeqId(10)), Some(20));
        assert_eq!(source.peek_seq_len(MemberSeqId(20)), Some(20));

        // Build batch with Cluster 0 = singleton (mid 20) and Cluster 1 = 2-member (mid 10 + mid 11)
        let mut batch = CigarClusterBatch::new();
        // Cluster 0: singleton cid=20 (0 non-centroid rows)
        batch.finish_cluster(MemberSeqId(20));
        // Cluster 1: cid=10 with member mid=11 ("20M")
        let cigar = b"20M";
        let cigar_off = u32::try_from(batch.cigar_arena.len())?;
        batch.cigar_arena.extend_from_slice(cigar);
        batch.rows.push(CompactCigarRow {
            mid: MemberSeqId(11),
            cigar_offset: cigar_off,
            q_start: 0,
            t_start: 0,
            t_end: 19,
            cigar_len: NonZeroU16::new(3).unwrap(),
            _pad: 0,
        });
        batch.finish_cluster(MemberSeqId(10));

        let tables = FrozenStaticCdfTables::default_biological();
        let encoded = encode_cigar_batch_directly_parallel(&source, &batch, &tables)?;
        let built = build_cigar_batch_clusters_from_source(&source, &batch)?;
        assert_eq!(encoded.len(), 2);
        assert_eq!(built.len(), 2);

        // Singleton cluster (index 0): packed_centroid_ent is elided (0 bytes) on disk
        let singleton_built = built[0].as_ref().unwrap();
        assert!(encoded[0].packed_centroid_ent.is_empty());
        assert!(
            singleton_built
                .col_entropy_bins
                .iter()
                .all(|&b| b == EntropyBin::Conserved)
        );

        // Multi-member cluster (index 1): 19 conserved columns + 1 substituted column
        let multi_built = built[1].as_ref().unwrap();
        assert_eq!(
            encoded[1].packed_centroid_ent,
            pack_entropy_2bit(&multi_built.col_entropy_bins)
        );
        let expected_delta_rec = pvault_codec::delta_codec::encode_member_frame(
            &tables,
            &multi_built.centroid,
            &multi_built.col_entropy_bins,
            multi_built.members[1].pct_id_to_centroid,
            &multi_built.members[1].n_prefix,
            &multi_built.members[1].c_suffix,
            multi_built.members[1].delta_from_centroid.as_ref().unwrap(),
        )
        .unwrap();
        assert_eq!(encoded[1].cluster_delta_buf, expected_delta_rec);

        // Verify direct calibration parity against CorpusTrainer::observe_delta
        let cal_direct = calibrate_tables_from_cigar_batch_range(&source, &batch, 0, 2)?;
        let mut ref_trainer = CorpusTrainer::from_default_biological_priors(1);
        for c in built.iter().flatten() {
            for m in c.members.iter().skip(1) {
                if let Some(d) = &m.delta_from_centroid {
                    ref_trainer.observe_delta(
                        &c.centroid,
                        &c.col_entropy_bins,
                        m.pct_id_to_centroid,
                        d,
                    );
                }
            }
        }
        let cal_ref = ref_trainer.build();
        assert_eq!(
            bytemuck::bytes_of(&cal_direct),
            bytemuck::bytes_of(&cal_ref)
        );
        Ok(())
    }

    fn write_test_ffindex(
        dir: &std::path::Path,
        name: &str,
        records: &[(u32, &[u8])],
    ) -> anyhow::Result<()> {
        use std::io::Write as _;
        let mut data_f = std::fs::File::create(dir.join(name))?;
        let mut idx_f = std::fs::File::create(dir.join(format!("{name}.index")))?;
        let mut offset = 0u64;
        for &(id, payload) in records {
            data_f.write_all(payload)?;
            data_f.write_all(b"\n\0")?;
            let len = (payload.len() + 2) as u64;
            writeln!(idx_f, "{id}\t{offset}\t{len}")?;
            offset += len;
        }
        Ok(())
    }

    #[test]
    fn test_exprofile_ffindex_quartet_in_memory_and_bucket_spool_bijection() -> anyhow::Result<()> {
        use crate::a3m_ingest::{
            ColabFoldQuartetLayout, IngestFormat, IngestSource,
            parse_colabfold_tsv_quartet_with_limits, quartet_types::resolve_colabfold_tsv_quartet,
        };

        let dir = tempfile::tempdir()?;
        write_test_ffindex(
            dir.path(),
            "testdb_seq_h",
            &[
                (
                    0,
                    b"sp|P83570|GWA_SEPOF Neuropeptide GWa OS=Sepia officinalis OX=6610 PE=1 SV=1",
                ),
                (
                    1,
                    b"sp|P0DPR3|TRDD1_HUMAN T cell receptor delta diversity 1 OS=Homo sapiens PE=1 SV=1",
                ),
                (2, b"SRR5579871_1772 Metagenomic contig protein"),
            ],
        )?;
        write_test_ffindex(
            dir.path(),
            "testdb_seq",
            &[
                (0, b"ACDEFGHIKLMNPQRSTVWY"),
                (1, b"ACDEFGHIKLMNPQRSTVWF"),
                (2, b"MNPQRSTVWYACDEFGHIKL"),
            ],
        )?;
        // Profile 0 has centroid mid=2 (singleton); Profile 1 has centroid mid=0 + member mid=1
        write_test_ffindex(
            dir.path(),
            "testdb_aln",
            &[
                (0, b"2 40 1.00 1.0E-10 0 19 20 0 19 20 20M"),
                (
                    1,
                    b"0 40 1.00 1.0E-10 0 19 20 0 19 20 20M\n1 38 0.95 2.0E-9 0 19 20 0 19 20 20M",
                ),
            ],
        )?;
        std::fs::write(
            dir.path().join("testdb_mapping"),
            b"0\t6610\n1\t9606\n2\t0\n",
        )?;

        let resolved_dir = IngestSource::resolve(dir.path(), IngestFormat::Auto, None, None)?;
        assert_eq!(
            resolved_dir,
            IngestSource::ColabFoldTsv { path: dir.path() }
        );

        let quartet = resolve_colabfold_tsv_quartet(dir.path()).unwrap();
        assert!(matches!(
            quartet.layout(),
            ColabFoldQuartetLayout::ExprofileFfindex {
                tax_mapping: Some(_),
                ..
            }
        ));

        let mut in_mem_clusters = Vec::new();
        parse_colabfold_tsv_quartet_with_limits(
            &quartet,
            dir.path(),
            QuartetCorpusLimits::default(),
            |c| {
                in_mem_clusters.push(c);
                Ok(())
            },
        )?;

        let mut spool_clusters = Vec::new();
        parse_colabfold_tsv_quartet_with_limits(
            &quartet,
            dir.path(),
            QuartetCorpusLimits {
                max_in_memory_arena_bytes: 0,
                max_dense_mem_id: 0,
            },
            |c| {
                spool_clusters.push(c);
                Ok(())
            },
        )?;

        assert_eq!(in_mem_clusters.len(), 2);
        assert_eq!(spool_clusters.len(), 2);
        assert_eq!(in_mem_clusters[0].family_accession, "SRR5579871_1772");
        assert_eq!(in_mem_clusters[0].members[0].tax_id, None);
        assert_eq!(in_mem_clusters[1].family_accession, "sp|P83570|GWA_SEPOF");
        assert_eq!(in_mem_clusters[1].members[0].tax_id, TaxId::new(6610));
        // Member 1 lacked OX= in header, so TaxId(9606) was supplied by testdb_mapping!
        assert_eq!(in_mem_clusters[1].members[1].tax_id, TaxId::new(9606));
        assert_eq!(spool_clusters[1].members[1].tax_id, TaxId::new(9606));

        verify_binary_taxm_quartet_bijection(dir.path(), &quartet)
    }

    fn verify_binary_taxm_quartet_bijection(
        dir: &std::path::Path,
        quartet: &crate::a3m_ingest::ColabFoldTsvQuartet,
    ) -> anyhow::Result<()> {
        use crate::a3m_ingest::parse_colabfold_tsv_quartet_with_limits;
        let mut bin_map = Vec::with_capacity(24);
        for (mid, tid) in [(0u32, 6610u32), (1u32, 9606u32), (2u32, 0u32)] {
            bin_map.extend_from_slice(&mid.to_le_bytes());
            bin_map.extend_from_slice(&tid.to_le_bytes());
        }
        std::fs::write(dir.join("testdb_mapping"), &bin_map)?;
        std::fs::write(
            dir.join("testdb_mapping.dbtype"),
            [0x13u8, 0x00, 0x17, 0x0c, 0x00],
        )?;

        let mut bin_direct = Vec::new();
        parse_colabfold_tsv_quartet_with_limits(
            quartet,
            dir,
            QuartetCorpusLimits::default(),
            |c| {
                bin_direct.push(c);
                Ok(())
            },
        )?;
        let mut bin_spool = Vec::new();
        parse_colabfold_tsv_quartet_with_limits(
            quartet,
            dir,
            QuartetCorpusLimits {
                max_in_memory_arena_bytes: 0,
                max_dense_mem_id: 0,
            },
            |c| {
                bin_spool.push(c);
                Ok(())
            },
        )?;
        assert_eq!(bin_direct[0].members[0].tax_id, None);
        assert_eq!(bin_direct[1].members[0].tax_id, TaxId::new(6610));
        assert_eq!(bin_direct[1].members[1].tax_id, TaxId::new(9606));
        assert_eq!(bin_spool[1].members[1].tax_id, TaxId::new(9606));

        // Also test inline 5-byte TAXM magic header (5 + 3*8 = 29 bytes, no .dbtype file)
        let _ = std::fs::remove_file(dir.join("testdb_mapping.dbtype"));
        let mut inline_map = vec![0x13u8, 0x00, 0x17, 0x0c, 0x00];
        inline_map.extend_from_slice(&bin_map);
        std::fs::write(dir.join("testdb_mapping"), &inline_map)?;

        let mut inline_direct = Vec::new();
        parse_colabfold_tsv_quartet_with_limits(
            quartet,
            dir,
            QuartetCorpusLimits::default(),
            |c| {
                inline_direct.push(c);
                Ok(())
            },
        )?;
        assert_eq!(inline_direct[1].members[1].tax_id, TaxId::new(9606));

        // Truncated inline TAXM file ((len - 5) % 8 != 0) must return an explicit Err
        inline_map.push(0xFF);
        std::fs::write(dir.join("testdb_mapping"), &inline_map)?;
        let trunc_res = parse_colabfold_tsv_quartet_with_limits(
            quartet,
            dir,
            QuartetCorpusLimits::default(),
            |_| Ok(()),
        );
        assert!(trunc_res.is_err());
        Ok(())
    }
}
