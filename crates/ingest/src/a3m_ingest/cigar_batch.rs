//! CSR CIGAR Batching, In-Memory Quartet Corpus, and Parallel Delta Cluster Construction
//! (`pvault_ingest::a3m_ingest::cigar_batch`).

use super::fasta_tsv::FlatHeaderSpan;
use super::orphan_headers::{
    HeaderStreamBatch, HeaderStreamCursor, OrphanHeaderStore, stream_headers_to_channel,
};
use super::quartet_spool::BucketRecordArena;
use super::quartet_types::{
    CompactIdIndex, CorpusSeqSpan, MemberSeqId, QuartetCorpusLimits, SpanSlot,
    decode_unified_spool_record,
};
use super::{
    BorrowedHeaderView, ClusterProfileAccumulator, PARALLEL_CIGAR_CLUSTER_BATCH,
    PARALLEL_CIGAR_ROW_BATCH, open_buffered_stream, parse_ascii_u16, parse_ascii_u32,
    trim_ascii_slice,
};
use core::num::NonZeroU16;
use pvault_codec::delta_codec::{
    DeltaEncodeContext, DeltaEncodeScratch, encode_delta_ops_with_scratch,
};
use pvault_codec::tables::FrozenStaticCdfTables;
use pvault_core::delta::{decode_cigar_to_delta, decode_cigar_to_delta_into};
use pvault_core::packed::{
    compute_column_entropy_bins_into, pack_entropy_2bit, pack_residues_5bit,
};
use pvault_core::search::extract_open_syncmers_residues;
use pvault_core::types::{
    BiologicalContentAccumulator, CentroidPos, ClusterDeltaOffset, DeltaOp, EditZoneMask,
    EntropyBin, ProteinExistence, RawClusterBiophysZone, RawSeqBiophys, RawSeqEntry, Residue,
    SeqHash64, TaxId, TerminalSignatureKey,
};
use pvault_storage::metadata::PreDecomposedMemberMeta;
use pvault_storage::stockholm::IngestCluster;
use pvault_storage::writer::{EncodedCluster, EncodedMemberMetaRecord, hash_family_accession};
use rayon::prelude::*;
use std::fmt::Write as _;
use std::io::{BufRead, Read};
use std::path::Path;

pub(crate) struct InMemoryQuartetCorpus {
    pub(crate) hdr_arena: Vec<u8>,
    pub(crate) hdr_spans: Vec<FlatHeaderSpan>,
    pub(crate) hdr_index: CompactIdIndex,
    pub(crate) seq_arena: Vec<Residue>,
    pub(crate) seq_spans: Vec<CorpusSeqSpan>,
    pub(crate) seq_index: CompactIdIndex,
}

impl InMemoryQuartetCorpus {
    fn new_empty(seq_hint: usize, limits: QuartetCorpusLimits) -> Self {
        let init_arena_cap = seq_hint.min(limits.max_in_memory_arena_bytes / 4);
        let init_spans_cap = (seq_hint / 128)
            .min(limits.max_dense_mem_id as usize)
            .min(limits.max_in_memory_arena_bytes / 64);
        Self {
            hdr_arena: Vec::with_capacity(init_arena_cap / 2),
            hdr_spans: Vec::with_capacity(init_spans_cap),
            hdr_index: CompactIdIndex::with_capacity(init_spans_cap),
            seq_arena: Vec::with_capacity(init_arena_cap),
            seq_spans: Vec::with_capacity(init_spans_cap),
            seq_index: CompactIdIndex::with_capacity(init_spans_cap),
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
        acc_bytes: &[u8],
        desc_bytes: &[u8],
        tax_id: Option<TaxId>,
    ) -> anyhow::Result<()> {
        let acc_len = u16::try_from(acc_bytes.len()).unwrap_or(u16::MAX);
        let desc_len = u16::try_from(desc_bytes.len()).unwrap_or(u16::MAX);
        let acc_start = self.hdr_arena.len() as u64;
        self.hdr_arena
            .extend_from_slice(&acc_bytes[..usize::from(acc_len)]);
        self.hdr_arena
            .extend_from_slice(&desc_bytes[..usize::from(desc_len)]);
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
        let seq_hint = std::fs::metadata(seq_path)
            .ok()
            .and_then(|m| usize::try_from(m.len()).ok())
            .unwrap_or(0);
        if seq_hint > limits.max_in_memory_arena_bytes {
            return Ok(None);
        }

        let mut corpus = Self::new_empty(seq_hint, limits);
        let (tx, rx) = std::sync::mpsc::sync_channel::<anyhow::Result<HeaderStreamBatch>>(8);
        std::thread::scope(|s| -> anyhow::Result<Option<Self>> {
            s.spawn(move || {
                let tx_owned = tx;
                stream_headers_to_channel(header_path, &tx_owned);
            });

            let mut hdr_cursor = HeaderStreamCursor::new(rx);
            let mut seq_reader = open_buffered_stream(seq_path)?;
            let mut raw_line = Vec::with_capacity(1024);
            let mut hdr_scratch = Vec::with_capacity(256);
            let mut exceeded_limits = false;

            loop {
                raw_line.clear();
                if seq_reader.read_until(b'\n', &mut raw_line)? == 0 {
                    break;
                }
                let trimmed = trim_ascii_slice(&raw_line);
                let Some(tab_pos) = trimmed.iter().position(|&b| b == b'\t') else {
                    continue;
                };
                let Some(mid) = parse_ascii_u32(&trimmed[..tab_pos]) else {
                    continue;
                };
                let seq_raw = trim_ascii_slice(&trimmed[tab_pos + 1..]);

                hdr_scratch.clear();
                let matched_hdr = hdr_cursor.append_matching_or_stash_into(
                    mid,
                    &mut hdr_scratch,
                    |stashed_mid, view| {
                        let acc_b = view.accession.as_bytes();
                        let desc_b = &view.description.as_bytes()
                            [..view.description.len().min(usize::from(u16::MAX))];
                        if corpus.would_exceed(stashed_mid, acc_b.len() + desc_b.len(), limits) {
                            exceeded_limits = true;
                            return Ok(());
                        }
                        corpus.push_header(stashed_mid, acc_b, desc_b, view.tax_id)
                    },
                )?;

                if exceeded_limits {
                    return Ok(None);
                }

                let hdr_extra = hdr_scratch.len();
                if corpus.would_exceed(mid, seq_raw.len() + hdr_extra, limits) {
                    return Ok(None);
                }

                if let Some((acc_len, desc_len, tax_id)) = matched_hdr {
                    let a_len = usize::from(acc_len);
                    let d_len = usize::from(desc_len);
                    corpus.push_header(
                        mid,
                        &hdr_scratch[..a_len],
                        &hdr_scratch[a_len..a_len + d_len],
                        tax_id,
                    )?;
                }
                let offset = corpus.seq_arena.len() as u64;
                corpus.seq_arena.reserve(seq_raw.len());
                corpus
                    .seq_arena
                    .extend(seq_raw.iter().filter_map(|&b| Residue::from_ascii(b)));
                let len_u64 = (corpus.seq_arena.len() as u64).saturating_sub(offset);
                if let Ok(len_u16) = u16::try_from(len_u64)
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
                let acc_b = view.accession.as_bytes();
                let desc_b = &view.description.as_bytes()
                    [..view.description.len().min(usize::from(u16::MAX))];
                if corpus.would_exceed(rem_mid, acc_b.len() + desc_b.len(), limits) {
                    exceeded_limits = true;
                    return Ok(());
                }
                corpus.push_header(rem_mid, acc_b, desc_b, view.tax_id)
            })?;

            if exceeded_limits {
                return Ok(None);
            }
            Ok(Some(corpus))
        })
    }
}

#[derive(Default)]
struct QuartetWorkerScratch {
    centroid_seq: Vec<Residue>,
    member_seq: Vec<Residue>,
    header_bytes: Vec<u8>,
    fallback_acc: String,
}

pub(crate) enum BatchRecordSource<'a> {
    InMemory {
        hdr_arena: &'a [u8],
        hdr_spans: &'a [FlatHeaderSpan],
        hdr_index: &'a CompactIdIndex,
        seq_arena: &'a [Residue],
        seq_spans: &'a [CorpusSeqSpan],
        seq_index: &'a CompactIdIndex,
    },
    BucketArena {
        arena: &'a BucketRecordArena,
        orphan_headers: &'a OrphanHeaderStore,
    },
}

impl BatchRecordSource<'_> {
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
            Self::BucketArena { arena, .. } => {
                let raw = arena.get_raw_record(mid)?;
                if raw.len() < 14 {
                    return None;
                }
                Some(u16::from_le_bytes([raw[12], raw[13]]))
            }
        }
    }

    #[inline]
    fn resolve_seq_and_header_borrowed<'b>(
        &'b self,
        mid: MemberSeqId,
        seq_out: &mut Vec<Residue>,
        hdr_scratch: &'b mut Vec<u8>,
        fallback_acc: &'b mut String,
    ) -> anyhow::Result<Option<BorrowedHeaderView<'b>>> {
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
                seq_out.clear();
                seq_out.extend_from_slice(slice);

                if let Some(hdr_slot) = hdr_index.get(mid)
                    && let Some(h) = hdr_spans.get(hdr_slot)
                    && h.acc_len > 0
                {
                    let as_ = usize::try_from(h.acc_start).unwrap_or(0);
                    let ae = as_ + usize::from(h.acc_len);
                    let de = ae + usize::from(h.desc_len);
                    let acc =
                        std::str::from_utf8(hdr_arena.get(as_..ae).unwrap_or(&[])).unwrap_or("");
                    let desc =
                        std::str::from_utf8(hdr_arena.get(ae..de).unwrap_or(&[])).unwrap_or("");
                    Ok(Some(BorrowedHeaderView {
                        accession: acc,
                        description: desc,
                        tax_id: h.tax_id,
                        pre_meta: None,
                    }))
                } else {
                    fallback_acc.clear();
                    let _ = write!(fallback_acc, "seq_{}", mid.0);
                    Ok(Some(BorrowedHeaderView {
                        accession: fallback_acc.as_str(),
                        description: "",
                        tax_id: None,
                        pre_meta: None,
                    }))
                }
            }
            Self::BucketArena {
                arena,
                orphan_headers,
            } => {
                let Some(raw) = arena.get_raw_record(mid) else {
                    return Ok(None);
                };
                if let Some(inline_view) = decode_unified_spool_record(raw, seq_out)? {
                    Ok(Some(inline_view))
                } else if let Some(orphan) = orphan_headers.resolve_borrowed(mid, hdr_scratch)? {
                    Ok(Some(orphan))
                } else {
                    fallback_acc.clear();
                    let _ = write!(fallback_acc, "seq_{}", mid.0);
                    Ok(Some(BorrowedHeaderView {
                        accession: fallback_acc.as_str(),
                        description: "",
                        tax_id: None,
                        pre_meta: None,
                    }))
                }
            }
        }
    }
}

/// Compact 20-byte POD alignment edge referencing `CigarClusterBatch::cigar_arena`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub(crate) struct CompactCigarRow {
    pub(crate) mid: MemberSeqId,
    pub(crate) cigar_offset: u32,
    pub(crate) q_start: CentroidPos,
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
    max_clusters: usize,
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
}

#[inline]
fn slice_cigar_member<'a>(
    cid: MemberSeqId,
    row: &CompactCigarRow,
    member_seq: &'a [Residue],
    cigar_arena: &'a [u8],
) -> Option<(&'a [Residue], &'a [u8])> {
    if row.mid == cid {
        return None;
    }
    let t_s = usize::from(row.t_start);
    let t_e = usize::from(row.t_end);
    if t_e >= member_seq.len() || t_s > t_e {
        return None;
    }
    let c_off = row.cigar_offset as usize;
    let c_end = c_off + usize::from(row.cigar_len.get());
    Some((&member_seq[t_s..=t_e], &cigar_arena[c_off..c_end]))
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
    let stripes = pvault_storage::writer::partition_work_balanced_stripes(
        order,
        HEAVY_CIGAR_CLUSTER_WEIGHT_THRESHOLD,
    );

    let next_stripe = std::sync::atomic::AtomicUsize::new(0);
    let worker_count = rayon::current_num_threads().max(1).min(stripes.len());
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

fn build_cluster_from_cigar_slice(
    source: &BatchRecordSource<'_>,
    cid: MemberSeqId,
    rows: &[CompactCigarRow],
    cigar_arena: &[u8],
    scratch: &mut QuartetWorkerScratch,
) -> anyhow::Result<Option<IngestCluster>> {
    let Some(c_view) = source.resolve_seq_and_header_borrowed(
        cid,
        &mut scratch.centroid_seq,
        &mut scratch.header_bytes,
        &mut scratch.fallback_acc,
    )?
    else {
        return Ok(None);
    };
    let c_acc = c_view.accession.to_owned();
    let c_desc = c_view.description.to_owned();
    let c_tax = c_view.tax_id;
    let centroid = scratch.centroid_seq.clone();
    let fam_name = c_acc.clone();
    let mut acc = ClusterProfileAccumulator::new(centroid, c_acc, c_desc, c_tax, rows.len() + 1)?;

    for row in rows {
        if row.mid == cid {
            continue;
        }
        let Some(m_view) = source.resolve_seq_and_header_borrowed(
            row.mid,
            &mut scratch.member_seq,
            &mut scratch.header_bytes,
            &mut scratch.fallback_acc,
        )?
        else {
            continue;
        };
        let Some((mem_slice, cigar_bytes)) =
            slice_cigar_member(cid, row, &scratch.member_seq, cigar_arena)
        else {
            continue;
        };
        let encoded = decode_cigar_to_delta(
            &acc.centroid,
            mem_slice,
            row.q_start,
            cigar_bytes,
            &mut acc.col_counts,
        )?;
        acc.push_encoded_member(
            m_view.accession.to_owned(),
            m_view.description.to_owned(),
            m_view.tax_id,
            encoded,
        );
    }

    Ok(Some(acc.into_cluster(fam_name.clone(), fam_name)))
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

#[derive(Copy, Clone)]
struct StagedMemberDelta {
    ops_start: u32,
    ops_end: u32,
    start_pos: CentroidPos,
    seq_len: u16,
    pct_id: u8,
    cov: u8,
}

#[derive(Default)]
struct FusedCigarWorkerScratch {
    centroid_seq: Vec<Residue>,
    member_seq: Vec<Residue>,
    header_bytes: Vec<u8>,
    fallback_acc: String,
    col_counts: Vec<[u32; Residue::COUNT]>,
    col_entropy_bins: Vec<EntropyBin>,
    member_ops: Vec<DeltaOp>,
    cluster_ops_arena: Vec<DeltaOp>,
    member_deltas: Vec<StagedMemberDelta>,
    rans_scratch: DeltaEncodeScratch,
}

#[expect(
    clippy::too_many_lines,
    reason = "Single-pass zero-IngestCluster CIGAR decode + column entropy + syncmer + rANS encode kernel"
)]
fn encode_cluster_from_cigar_slice_directly(
    source: &BatchRecordSource<'_>,
    cid: MemberSeqId,
    rows: &[CompactCigarRow],
    cigar_arena: &[u8],
    tables: &FrozenStaticCdfTables,
    scratch: &mut FusedCigarWorkerScratch,
) -> anyhow::Result<Option<EncodedCluster>> {
    let Some(c_view) = source.resolve_seq_and_header_borrowed(
        cid,
        &mut scratch.centroid_seq,
        &mut scratch.header_bytes,
        &mut scratch.fallback_acc,
    )?
    else {
        return Ok(None);
    };
    let centroid_len = u16::try_from(scratch.centroid_seq.len())?;

    let has_non_centroid = rows.iter().any(|r| r.mid != cid);
    if has_non_centroid {
        scratch.col_counts.clear();
        scratch
            .col_counts
            .resize(scratch.centroid_seq.len(), [0u32; Residue::COUNT]);
        for (c_idx, &res) in scratch.centroid_seq.iter().enumerate() {
            scratch.col_counts[c_idx][res.as_usize()] += 1;
        }
    }

    let family_hash = if c_view.accession.is_empty() {
        0
    } else {
        hash_family_accession(c_view.accession)
    };
    let centroid_hash = SeqHash64::compute(&scratch.centroid_seq);
    let mut cluster_bio_digest = BiologicalContentAccumulator::new();

    let cap_members = rows.len() + 1;
    let mut header_arena = Vec::with_capacity(cap_members * 48);
    let mut member_meta = Vec::with_capacity(cap_members);
    let mut member_biophys = Vec::with_capacity(cap_members);
    let mut terminal_keys = Vec::with_capacity(cap_members * 2);
    let mut cluster_residues = u64::from(centroid_len);

    if scratch.centroid_seq.len() >= 2 {
        let cs = &scratch.centroid_seq;
        if let Some(k) = TerminalSignatureKey::n_term(cs[0].as_u8(), cs[1].as_u8()) {
            terminal_keys.push(k);
        }
        let n = cs.len();
        if let Some(k) = TerminalSignatureKey::c_term(cs[n - 2].as_u8(), cs[n - 1].as_u8()) {
            terminal_keys.push(k);
        }
    }
    member_biophys.push(RawSeqBiophys::from_residues(&scratch.centroid_seq));

    let c_acc_bytes = c_view.accession.as_bytes();
    let c_desc_bytes = c_view.description.as_bytes();
    let family_acc_len = u16::try_from(c_acc_bytes.len()).unwrap_or(u16::MAX);
    let c_desc_len = u16::try_from(c_desc_bytes.len()).unwrap_or(u16::MAX);
    header_arena.extend_from_slice(&c_acc_bytes[..usize::from(family_acc_len)]);
    header_arena.extend_from_slice(&c_desc_bytes[..usize::from(c_desc_len)]);

    let c_pre = c_view.pre_meta.unwrap_or_else(|| {
        PreDecomposedMemberMeta::from_member(c_view.accession, c_view.description, c_view.tax_id)
    });
    member_meta.push(EncodedMemberMetaRecord {
        acc_offset: 0,
        acc_len: family_acc_len,
        desc_len: c_desc_len,
        tax_id: c_view.tax_id,
        seq_len: centroid_len,
        pre: c_pre,
    });
    cluster_bio_digest.record_sequence(
        centroid_hash,
        c_view.tax_id,
        c_view.accession,
        centroid_len,
    );

    scratch.cluster_ops_arena.clear();
    scratch.member_deltas.clear();

    for row in rows {
        if row.mid == cid {
            continue;
        }
        let Some(m_view) = source.resolve_seq_and_header_borrowed(
            row.mid,
            &mut scratch.member_seq,
            &mut scratch.header_bytes,
            &mut scratch.fallback_acc,
        )?
        else {
            continue;
        };
        let Some((mem_slice, cigar_bytes)) =
            slice_cigar_member(cid, row, &scratch.member_seq, cigar_arena)
        else {
            continue;
        };
        let stats = decode_cigar_to_delta_into(
            &scratch.centroid_seq,
            mem_slice,
            row.q_start,
            cigar_bytes,
            &mut scratch.col_counts,
            &mut scratch.member_ops,
        )?;
        if mem_slice.len() >= 2 {
            if let Some(k) =
                TerminalSignatureKey::n_term(mem_slice[0].as_u8(), mem_slice[1].as_u8())
            {
                terminal_keys.push(k);
            }
            let n = mem_slice.len();
            if let Some(k) =
                TerminalSignatureKey::c_term(mem_slice[n - 2].as_u8(), mem_slice[n - 1].as_u8())
            {
                terminal_keys.push(k);
            }
        }
        member_biophys.push(RawSeqBiophys::from_residues(mem_slice));
        let ops_start = u32::try_from(scratch.cluster_ops_arena.len())?;
        scratch.cluster_ops_arena.append(&mut scratch.member_ops);
        let ops_end = u32::try_from(scratch.cluster_ops_arena.len())?;
        scratch.member_deltas.push(StagedMemberDelta {
            ops_start,
            ops_end,
            start_pos: stats.start_pos,
            seq_len: stats.seq_len,
            pct_id: stats.pct_id,
            cov: stats.cov,
        });

        cluster_residues += u64::from(stats.seq_len);
        let mut m_pre = m_view.pre_meta.unwrap_or_else(|| {
            PreDecomposedMemberMeta::from_member(
                m_view.accession,
                m_view.description,
                m_view.tax_id,
            )
        });
        if m_pre.gene_symbol.is_none() {
            m_pre.gene_symbol = c_pre.gene_symbol;
        }
        if m_pre.pe == ProteinExistence::Unknown {
            m_pre.pe = c_pre.pe;
        }
        let m_acc_bytes = m_view.accession.as_bytes();
        let m_desc_bytes = m_view.description.as_bytes();
        let m_acc_len = u16::try_from(m_acc_bytes.len()).unwrap_or(u16::MAX);
        let m_desc_len = u16::try_from(m_desc_bytes.len()).unwrap_or(u16::MAX);
        let acc_offset = u32::try_from(header_arena.len())?;
        header_arena.extend_from_slice(&m_acc_bytes[..usize::from(m_acc_len)]);
        header_arena.extend_from_slice(&m_desc_bytes[..usize::from(m_desc_len)]);
        member_meta.push(EncodedMemberMetaRecord {
            acc_offset,
            acc_len: m_acc_len,
            desc_len: m_desc_len,
            tax_id: m_view.tax_id,
            seq_len: stats.seq_len,
            pre: m_pre,
        });
        cluster_bio_digest.record_indexed_entry(
            centroid_hash,
            m_view.tax_id,
            m_view.accession,
            stats.seq_len,
            stats.pct_id,
            stats.cov,
        );
    }

    let packed_centroid_aa = pack_residues_5bit(&scratch.centroid_seq);
    let packed_centroid_ent = if scratch.member_deltas.is_empty() {
        Vec::new()
    } else {
        compute_column_entropy_bins_into(
            scratch.centroid_seq.len(),
            &scratch.col_counts,
            &mut scratch.col_entropy_bins,
        );
        pack_entropy_2bit(&scratch.col_entropy_bins)
    };

    let mut syncmer_buckets = Vec::with_capacity(scratch.centroid_seq.len() / 2);
    extract_open_syncmers_residues(&scratch.centroid_seq, &mut syncmer_buckets);
    terminal_keys.sort_unstable();
    terminal_keys.dedup();

    let mut cluster_delta_buf = Vec::with_capacity(scratch.member_deltas.len() * 8);
    let mut seq_entries = Vec::with_capacity(member_meta.len());
    let mut local_delta_offsets = Vec::with_capacity(member_meta.len());
    let mut member_edit_zones = Vec::with_capacity(scratch.member_deltas.len());
    let mut cluster_edit_zone_union = EditZoneMask::UNMODIFIED;

    seq_entries.push(RawSeqEntry {
        local_delta_len: 0,
        seq_len: centroid_len,
        pct_id_to_centroid: 100,
        cov_to_centroid: 100,
    });
    local_delta_offsets.push(ClusterDeltaOffset::ZERO);

    let centroid_len_usize = usize::from(centroid_len);
    for md in &scratch.member_deltas {
        let rec_start = cluster_delta_buf.len();
        let ops_slice = &scratch.cluster_ops_arena[md.ops_start as usize..md.ops_end as usize];
        let zone_mask = EditZoneMask::from_delta_ops(md.start_pos, ops_slice, centroid_len_usize);
        member_edit_zones.push(zone_mask);
        cluster_edit_zone_union = cluster_edit_zone_union.union(zone_mask);
        encode_delta_ops_with_scratch(
            &DeltaEncodeContext {
                tables,
                centroid: &scratch.centroid_seq,
                col_entropy_bins: &scratch.col_entropy_bins,
                pct_id_to_centroid: md.pct_id,
            },
            md.start_pos,
            ops_slice,
            &mut scratch.rans_scratch,
            &mut cluster_delta_buf,
        );
        let rec_len = cluster_delta_buf.len() - rec_start;
        seq_entries.push(RawSeqEntry {
            local_delta_len: u16::try_from(rec_len)?,
            seq_len: md.seq_len,
            pct_id_to_centroid: md.pct_id,
            cov_to_centroid: md.cov,
        });
        local_delta_offsets.push(ClusterDeltaOffset(u32::try_from(rec_start)?));
    }

    let cluster_biophys_zone =
        RawClusterBiophysZone::from_members(&scratch.centroid_seq, &member_biophys, &seq_entries);

    Ok(Some(EncodedCluster {
        centroid_len,
        family_acc_len,
        packed_centroid_aa,
        packed_centroid_ent,
        syncmer_buckets,
        terminal_keys,
        cluster_delta_buf,
        seq_entries,
        local_delta_offsets,
        member_edit_zones,
        cluster_edit_zone_union,
        member_biophys,
        cluster_biophys_zone,
        header_arena,
        member_meta,
        cluster_residues,
        family_hash,
        cluster_bio_digest,
    }))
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
        let mut cols = trimmed.split(|&b| b == b'\t');
        let Some(cid_s) = cols.next() else { continue };
        let Some(mid_s) = cols.next() else { continue };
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

        let (Some(cid_u32), Some(mid_u32), Some(q_start), Some(t_start), Some(t_end)) = (
            parse_ascii_u32(cid_s),
            parse_ascii_u32(mid_s),
            parse_ascii_u16(qs_s),
            parse_ascii_u16(ts_s),
            parse_ascii_u16(te_s),
        ) else {
            continue;
        };

        let cid = MemberSeqId(cid_u32);
        let mid = MemberSeqId(mid_u32);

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
                                q_start: CentroidPos(q_start),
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
                q_start: CentroidPos(q_start),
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
                let q_start = CentroidPos(u16::from_le_bytes([rbuf[8], rbuf[9]]));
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
        let mut corpus = InMemoryQuartetCorpus::new_empty(1024, QuartetCorpusLimits::default());
        let seq0_bytes = b"ACDEFGHIKLMNPQRSTVWY";
        let seq1_bytes = b"ACDEFGHIKLMNPQRSTVWF";
        let seq2_bytes = b"MNPQRSTVWYACDEFGHIKL";

        for (mid, (acc, seq_b)) in [
            (
                10u32,
                (b"UniRef100_P00001_ECOLI".as_slice(), seq0_bytes.as_slice()),
            ),
            (
                11u32,
                (b"UniRef100_P00002_ECOLI".as_slice(), seq1_bytes.as_slice()),
            ),
            (
                20u32,
                (b"UniRef100_P00003_HUMAN".as_slice(), seq2_bytes.as_slice()),
            ),
        ] {
            corpus.push_header(mid, acc, b"Rep", TaxId::new(562))?;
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
            q_start: CentroidPos(0),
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
        Ok(())
    }
}
