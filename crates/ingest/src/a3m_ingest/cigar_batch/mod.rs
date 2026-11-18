//! Flat CSR CIGAR Cluster Batch Container (`pvault_ingest::a3m_ingest::cigar_batch`).

use super::quartet_types::MemberSeqId;
use super::{PARALLEL_CIGAR_CLUSTER_BATCH, PARALLEL_CIGAR_ROW_BATCH};
use core::num::NonZeroU16;

#[cfg(test)]
mod tests;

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
