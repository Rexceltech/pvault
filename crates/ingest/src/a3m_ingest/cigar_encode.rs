//! Parallel LPT CIGAR Batch Decoding, Table Calibration & Fused rANS Encoding
//! (`pvault_ingest::a3m_ingest::cigar_encode`).

use super::cigar_batch::{CigarClusterBatch, CompactCigarRow};
use super::quartet_types::MemberSeqId;
use super::record_source::{BatchRecordSource, HeaderResolveScratch};
use super::{BorrowedHeaderView, packed_5bit_byte_len};
use crate::stockholm::{IngestCluster, IngestMember};
use pvault_codec::delta_codec::{
    DeltaEncodeContext, DeltaEncodeScratch, PackedOverhangSlices,
    try_encode_packed_compact_member_frame_with_scratch,
};
use pvault_codec::tables::{CorpusTrainer, FrozenStaticCdfTables};
use pvault_core::delta::{DeltaOpArena, decode_cigar_to_compact_delta_into, decode_cigar_to_delta};
use pvault_core::packed::{
    compute_column_entropy_bins_into, compute_column_entropy_bins_u16_into, pack_entropy_2bit,
    pack_residues_5bit, pack_residues_5bit_into,
};
use pvault_core::search::extract_open_syncmers_residues;
use pvault_core::types::{
    BiologicalContentAccumulator, ClusterBiophysZone, ClusterDeltaOffset, EntropyBin,
    IndexedBioEntry, LARGE_MEMBER_DELTA_ESCAPE_SENTINEL, ProteinExistence, RawSeqBiophys,
    RawSeqEntry, Residue, SeqHash64, SequenceTermini,
};
use pvault_storage::metadata::PreDecomposedMemberMeta;
use pvault_storage::writer::{
    EncodedCluster, EncodedMemberMetaRecord, clamp_str_to_u16_char_boundary, hash_family_accession,
};
use rayon::prelude::*;

#[derive(Default)]
struct QuartetColumnCountScratch {
    u16_counts: Vec<[u16; Residue::COUNT]>,
    u32_counts: Vec<[u32; Residue::COUNT]>,
}

#[derive(Default)]
struct QuartetWorkerScratch {
    centroid_seq: Vec<Residue>,
    member_seq: Vec<Residue>,
    hdr: HeaderResolveScratch,
    col_counts: QuartetColumnCountScratch,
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
    let c_biophys_overflow = c_resolved.biophys_overflow;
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
    centroid_member.pre_biophys_overflow = c_biophys_overflow;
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
        member.pre_biophys_overflow = resolved.biophys_overflow;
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
    member_overflows: Vec<(u32, pvault_core::biophysics::SeqBiophysOverflow)>,
    member_termini: Vec<SequenceTermini>,
    cluster_bio_digest: BiologicalContentAccumulator,
    cluster_residues: u64,
}

#[derive(Copy, Clone)]
struct MemberMetadataInput<'a> {
    view: &'a BorrowedHeaderView<'a>,
    termini: SequenceTermini,
    biophys: RawSeqBiophys,
    biophys_overflow: Option<pvault_core::biophysics::SeqBiophysOverflow>,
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
        c_overflow: Option<pvault_core::biophysics::SeqBiophysOverflow>,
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
        let mut member_overflows = Vec::new();
        let mut member_termini = Vec::with_capacity(cap_members);

        member_biophys.push(c_biophys);
        if let Some(ovf) = c_overflow {
            member_overflows.push((0, ovf));
        }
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
            member_overflows,
            member_termini,
            cluster_bio_digest,
            cluster_residues: u64::from(centroid_len),
        }
    }

    fn record_member(&mut self, input: MemberMetadataInput<'_>) -> anyhow::Result<()> {
        let member_local_idx = u32::try_from(self.member_biophys.len())?;
        self.member_biophys.push(input.biophys);
        if let Some(ovf) = input.biophys_overflow {
            self.member_overflows.push((member_local_idx, ovf));
        }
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
        member_overflows: meta.member_overflows,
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
        c_resolved.biophys_overflow,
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
            biophys_overflow: m_resolved.biophys_overflow,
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
