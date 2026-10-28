//! Virtualized 2D MSA Viewport Tiles & Construct Pinning (`pvault_query::reader::viewport`).

use crate::backend::VaultStorage;
use crate::reader::conservation::MIN_VIOLATION_NON_GAP_COUNT;
use crate::reader::{CentroidProfile, CladeConservationProfile, VaultReader};
use core::num::NonZeroU16;
use pvault_codec::delta_codec::{DeltaDecodeContext, decode_record_to_a3m_sliced_with_lut_into};
use pvault_core::search::align_query_to_centroid;
use pvault_core::types::{
    CentroidPos, ClusterId, ClusterMemberRole, ColumnWindow, ConstructDefect, DeltaOp, MemberPos,
    Percentage, QueryPos, RawClusterMeta, Residue, RowWindow, SeqId, SequenceDelta, TaxId,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;

/// 1-based aligned query span and slice-offset telemetry for a pinned construct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedQuerySpanMeta {
    pub aligned_start_1based: NonZeroU16,
    pub aligned_end_1based: NonZeroU16,
    pub query_len: NonZeroU16,
    pub slice_query_offset: QueryPos,
}

struct ProjectedQueryColumns {
    a3m_slice: Vec<u8>,
    aligned_cols: Vec<u8>,
    span_meta: Option<PinnedQuerySpanMeta>,
    violations: Vec<ConstructViolation>,
}

/// Conserved-residue violation flagged when an engineered construct (`Q`) mutates or deletes a low-entropy column.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstructViolation {
    pub centroid_col: CentroidPos,
    pub conserved_residue: Residue,
    pub defect: ConstructDefect,
    pub shannon_entropy_bits: f32,
    pub clade_occupancy: f32,
}

/// Single decoded row inside a virtualized 2D MSA viewport.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewportMsaRow {
    pub seq_id: SeqId,
    pub accession: String,
    pub tax_id: Option<TaxId>,
    pub pct_id_to_centroid: Percentage,
    pub cov_to_centroid: Percentage,
    pub seq_len: MemberPos,
    pub a3m_slice: Vec<u8>,
}

/// Domain query specification for virtualized 2D MSA viewport decoding.
#[derive(Clone, Debug)]
pub struct ViewportQuery<'a> {
    pub cluster_id: ClusterId,
    pub filtered_seqs: Option<&'a RoaringBitmap>,
    pub rows: RowWindow,
    pub cols: Option<ColumnWindow>,
    pub pinned_query: Option<&'a [Residue]>,
    pub clade_profile: Option<&'a CladeConservationProfile>,
}

/// Virtualized 2D MSA viewport tile returned in `< 0.5 ms` via `RoaringBitmap::select`.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewportMsaTile {
    pub cluster_id: ClusterId,
    pub total_matched_seqs: u32,
    pub rows: RowWindow,
    pub cols: ColumnWindow,
    pub pinned_query_a3m: Option<Vec<u8>>,
    pub pinned_query_aligned_cols: Option<Vec<u8>>,
    pub pinned_query_pct_id: Option<Percentage>,
    pub pinned_query_cov: Option<Percentage>,
    pub pinned_query_span: Option<PinnedQuerySpanMeta>,
    pub construct_violations: Vec<ConstructViolation>,
    pub member_rows: Vec<ViewportMsaRow>,
}

pub trait VaultViewportExt<S: VaultStorage> {
    fn reconstruct_cluster_viewport(
        &self,
        query: &ViewportQuery<'_>,
    ) -> anyhow::Result<ViewportMsaTile>;

    fn reconstruct_cluster_viewport_ordered(
        &self,
        query: &ViewportQuery<'_>,
        ordered_seq_ids: Option<&[u32]>,
    ) -> anyhow::Result<ViewportMsaTile>;

    fn project_member_aligned_cols(
        &self,
        cluster_id: ClusterId,
        seq_id: SeqId,
    ) -> anyhow::Result<Vec<u8>>;
}

impl<S: VaultStorage> VaultViewportExt<S> for VaultReader<S> {
    /// Viewport-Virtualized MSA Tile + Transitive Construct Pinning (`< 0.5 ms`).
    fn reconstruct_cluster_viewport(
        &self,
        query: &ViewportQuery<'_>,
    ) -> anyhow::Result<ViewportMsaTile> {
        self.reconstruct_cluster_viewport_ordered(query, None)
    }

    /// Viewport-Virtualized MSA Tile with optional topological `ordered_seq_ids` slice.
    ///
    /// When `ordered_seq_ids` is `Some(seq_ids)`, `rows.offset..rows.end_offset()` is sliced directly
    /// from `seq_ids` in $O(1)$ time so the 2D MSA viewport renders rows in phylogenetic leaf order.
    fn reconstruct_cluster_viewport_ordered(
        &self,
        query: &ViewportQuery<'_>,
        ordered_seq_ids: Option<&[u32]>,
    ) -> anyhow::Result<ViewportMsaTile> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(query.cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", query.cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(query.cluster_id)?;
        let c_len = profile.residues.len();

        let cols = query
            .cols
            .or_else(|| {
                u16::try_from(c_len)
                    .ok()
                    .and_then(|n| ColumnWindow::from_raw(CentroidPos(0), n))
            })
            .ok_or_else(|| anyhow::anyhow!("Empty centroid or column window"))?;

        let (total_matched_seqs, visible_raw_ids) = if let Some(ordered) = ordered_seq_ids {
            let seq_range = meta.seq_id_range();
            let total = u32::try_from(ordered.len()).unwrap_or(u32::MAX);
            let start_rank = (query.rows.offset.min(total)) as usize;
            let end_rank = (query.rows.end_offset().min(total)) as usize;
            let ids: Vec<u32> = ordered[start_rank..end_rank]
                .iter()
                .copied()
                .filter(|id| seq_range.contains(id))
                .collect();
            (total, ids)
        } else {
            select_viewport_seq_ids(&meta, query.filtered_seqs, query.rows)
        };

        let (
            pinned_query_a3m,
            pinned_query_aligned_cols,
            pinned_query_pct_id,
            pinned_query_cov,
            pinned_query_span,
            construct_violations,
        ) = match query.pinned_query {
            Some(q_res) => {
                let aln = align_query_to_centroid(q_res, &profile.residues);
                let proj = project_query_onto_centroid_columns(
                    q_res,
                    &profile.residues,
                    &aln.query_to_centroid,
                    cols,
                    query.clade_profile,
                );
                let pct_id = Percentage::new(aln.pct_id).unwrap_or(Percentage::ZERO);
                let cov = Percentage::new(aln.cov_query).unwrap_or(Percentage::ZERO);
                (
                    Some(proj.a3m_slice),
                    Some(proj.aligned_cols),
                    Some(pct_id),
                    Some(cov),
                    proj.span_meta,
                    proj.violations,
                )
            }
            None => (None, None, None, None, None, Vec::new()),
        };

        if visible_raw_ids.is_empty() {
            return Ok(ViewportMsaTile {
                cluster_id: query.cluster_id,
                total_matched_seqs,
                rows: query.rows,
                cols,
                pinned_query_a3m,
                pinned_query_aligned_cols,
                pinned_query_pct_id,
                pinned_query_cov,
                pinned_query_span,
                construct_violations,
                member_rows: Vec::new(),
            });
        }

        let block_bytes = if visible_raw_ids.len() == 1 && visible_raw_ids[0] == meta.first_seq_id {
            bytes::Bytes::new()
        } else {
            let extent = meta
                .delta_extent()
                .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
            self.storage().fetch_extent(extent)?
        };
        let member_rows =
            decode_viewport_rows(self, &meta, &profile, &block_bytes, &visible_raw_ids, cols)?;

        Ok(ViewportMsaTile {
            cluster_id: query.cluster_id,
            total_matched_seqs,
            rows: query.rows,
            cols,
            pinned_query_a3m,
            pinned_query_aligned_cols,
            pinned_query_pct_id,
            pinned_query_cov,
            pinned_query_span,
            construct_violations,
            member_rows,
        })
    }

    /// Reconstructs a cluster member's 1-to-1 centroid-column alignment (`len == centroid_len`,
    /// where each byte is `'A'..'Z'` or `'-'`, stripping inline lowercase insertions).
    fn project_member_aligned_cols(
        &self,
        cluster_id: ClusterId,
        seq_id: SeqId,
    ) -> anyhow::Result<Vec<u8>> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;
        let c_len = profile.residues.len();
        let (entry, role) = view
            .resolve_cluster_member(&meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} not in cluster", seq_id.get()))?;

        match role {
            ClusterMemberRole::Centroid => Ok(profile
                .residues
                .iter()
                .map(|r| r.to_ascii_upper())
                .collect()),
            ClusterMemberRole::DeltaRecord { .. } => {
                let cols = u16::try_from(c_len)
                    .ok()
                    .and_then(|n| ColumnWindow::from_raw(CentroidPos(0), n))
                    .ok_or_else(|| anyhow::anyhow!("Empty centroid column window"))?;
                let extent = meta
                    .delta_extent()
                    .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
                let block_bytes = self.storage().fetch_extent(extent)?;
                let rec = role
                    .slice_from_block(&block_bytes)
                    .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
                let ctx = DeltaDecodeContext {
                    tables: &view.header().global_rans_cdfs,
                    luts: self.decode_luts(),
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                let mut raw_a3m = Vec::with_capacity(c_len + 16);
                decode_record_to_a3m_sliced_with_lut_into(&ctx, rec, cols, &mut raw_a3m)?;
                raw_a3m.retain(|b| !b.is_ascii_lowercase());
                if raw_a3m.len() < c_len {
                    raw_a3m.resize(c_len, b'-');
                } else if raw_a3m.len() > c_len {
                    raw_a3m.truncate(c_len);
                }
                Ok(raw_a3m)
            }
        }
    }
}

fn select_viewport_seq_ids(
    meta: &RawClusterMeta,
    filtered_seqs: Option<&RoaringBitmap>,
    rows: RowWindow,
) -> (u32, Vec<u32>) {
    if let Some(bm) = filtered_seqs {
        let seq_range = meta.seq_id_range();
        let already_scoped = bm.min().is_none_or(|lo| lo >= seq_range.start)
            && bm.max().is_none_or(|hi| hi < seq_range.end);
        if already_scoped {
            let total = u32::try_from(bm.len()).unwrap_or(u32::MAX);
            let start_rank = rows.offset.min(total);
            let end_rank = rows.end_offset().min(total);
            let ids: Vec<u32> = (start_rank..end_rank)
                .filter_map(|rank| bm.select(rank))
                .collect();
            (total, ids)
        } else {
            let mut cluster_bm = RoaringBitmap::new();
            cluster_bm.insert_range(seq_range);
            cluster_bm &= bm;
            let total = u32::try_from(cluster_bm.len()).unwrap_or(u32::MAX);
            let start_rank = rows.offset.min(total);
            let end_rank = rows.end_offset().min(total);
            let ids: Vec<u32> = (start_rank..end_rank)
                .filter_map(|rank| cluster_bm.select(rank))
                .collect();
            (total, ids)
        }
    } else {
        let total = meta.member_count;
        let start_rank = rows.offset.min(total);
        let end_rank = rows.end_offset().min(total);
        let ids: Vec<u32> =
            ((meta.first_seq_id + start_rank)..(meta.first_seq_id + end_rank)).collect();
        (total, ids)
    }
}

fn decode_viewport_rows<S: VaultStorage>(
    reader: &VaultReader<S>,
    meta: &RawClusterMeta,
    profile: &CentroidProfile,
    block_bytes: &[u8],
    visible_raw_ids: &[u32],
    cols: ColumnWindow,
) -> anyhow::Result<Vec<ViewportMsaRow>> {
    let view = reader.index_view();
    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();
    let meta_index = reader.metadata();
    let col_slice_range = cols.clamp_to_centroid(profile.residues.len());

    visible_raw_ids
        .par_iter()
        .map(|&raw_id| {
            let seq_id =
                SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
            let (entry, role) = view
                .resolve_cluster_member(meta, seq_id)
                .ok_or_else(|| anyhow::anyhow!("SeqId {raw_id} out of bounds"))?;

            let mut a3m_slice = Vec::with_capacity(col_slice_range.len() + 8);
            match role {
                ClusterMemberRole::Centroid => {
                    pvault_core::simd::extend_residues_ascii_upper(
                        &mut a3m_slice,
                        &profile.residues[col_slice_range.clone()],
                    );
                }
                ClusterMemberRole::DeltaRecord { .. } => {
                    let rec = role
                        .slice_from_block(block_bytes)
                        .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
                    let ctx = DeltaDecodeContext {
                        tables,
                        luts,
                        centroid: &profile.residues,
                        col_entropy_bins: &profile.entropy_bins,
                        pct_id_to_centroid: entry.pct_id_to_centroid,
                    };
                    decode_record_to_a3m_sliced_with_lut_into(&ctx, rec, cols, &mut a3m_slice)?;
                }
            }

            let accession = meta_index
                .get_accession(seq_id)
                .unwrap_or_else(|_| format!("seq_{raw_id}"));
            let tax_id = meta_index.seq_tax_id(seq_id);

            Ok(ViewportMsaRow {
                seq_id,
                accession,
                tax_id,
                pct_id_to_centroid: Percentage::new(entry.pct_id_to_centroid)
                    .unwrap_or(Percentage::FULL),
                cov_to_centroid: Percentage::new(entry.cov_to_centroid).unwrap_or(Percentage::FULL),
                seq_len: MemberPos(entry.seq_len),
                a3m_slice,
            })
        })
        .collect()
}

fn project_query_onto_centroid_columns(
    query: &[Residue],
    centroid: &[Residue],
    q_to_c: &SequenceDelta,
    cols: ColumnWindow,
    clade_profile: Option<&CladeConservationProfile>,
) -> ProjectedQueryColumns {
    let c_len = centroid.len();
    let col_slice_range = cols.clamp_to_centroid(c_len);
    let mut query_at_centroid_col: Vec<Option<(QueryPos, Residue)>> = vec![None; c_len];
    let mut a3m_slice = Vec::with_capacity(col_slice_range.len() + 8);
    let mut q_pos = (q_to_c.start_pos.0 as usize).min(query.len());
    let mut c_pos = 0usize;
    let mut slice_q_offset: Option<usize> = (col_slice_range.start == 0).then_some(0);

    if col_slice_range.start == 0 && q_pos > 0 {
        for &r in &query[0..q_pos] {
            a3m_slice.push(r.to_ascii_lower());
        }
    }

    for op in &q_to_c.ops {
        if let Some(steps) = match op {
            DeltaOp::Match { len } => Some(len.get() as usize),
            DeltaOp::Substitute { ranks } => Some(ranks.len()),
            DeltaOp::Insert { .. } | DeltaOp::Delete { .. } => None,
        } {
            for _ in 0..steps {
                if col_slice_range.contains(&c_pos) {
                    slice_q_offset.get_or_insert(q_pos);
                }
                if c_pos < c_len && q_pos < query.len() {
                    let q_aa = query[q_pos];
                    if let Ok(qp_u16) = u16::try_from(q_pos) {
                        query_at_centroid_col[c_pos] = Some((QueryPos(qp_u16), q_aa));
                    }
                    if col_slice_range.contains(&c_pos) {
                        a3m_slice.push(q_aa.to_ascii_upper());
                    }
                } else if col_slice_range.contains(&c_pos) {
                    a3m_slice.push(b'-');
                }
                q_pos += 1;
                c_pos += 1;
            }
        } else {
            match op {
                DeltaOp::Insert { residues } => {
                    for _ in 0..residues.len() {
                        if col_slice_range.contains(&c_pos) {
                            slice_q_offset.get_or_insert(q_pos);
                            a3m_slice.push(b'-');
                        }
                        c_pos += 1;
                    }
                }
                DeltaOp::Delete { len } => {
                    let emit_ins = c_pos > col_slice_range.start && c_pos <= col_slice_range.end;
                    for _ in 0..(len.get() as usize) {
                        if emit_ins && q_pos < query.len() {
                            a3m_slice.push(query[q_pos].to_ascii_lower());
                        }
                        q_pos += 1;
                    }
                }
                DeltaOp::Match { .. } | DeltaOp::Substitute { .. } => {}
            }
        }
    }

    while c_pos < col_slice_range.end {
        if c_pos >= col_slice_range.start {
            slice_q_offset.get_or_insert(q_pos);
            a3m_slice.push(b'-');
        }
        c_pos += 1;
    }

    let violations = collect_construct_violations(&query_at_centroid_col, clade_profile);
    let aligned_cols: Vec<u8> = query_at_centroid_col
        .iter()
        .map(|entry| entry.map_or(b'-', |(_, r)| r.to_ascii_upper()))
        .collect();
    let span_meta = compute_pinned_query_span_meta(
        &query_at_centroid_col,
        query.len(),
        slice_q_offset.unwrap_or(q_pos),
    );

    ProjectedQueryColumns {
        a3m_slice,
        aligned_cols,
        span_meta,
        violations,
    }
}

fn collect_construct_violations(
    query_at_centroid_col: &[Option<(QueryPos, Residue)>],
    clade_profile: Option<&CladeConservationProfile>,
) -> Vec<ConstructViolation> {
    let mut violations = Vec::new();
    if let Some(prof) = clade_profile {
        for col_stat in &prof.columns {
            let c = col_stat.col_idx.0 as usize;
            if col_stat.non_gap_count >= MIN_VIOLATION_NON_GAP_COUNT
                && col_stat.occupancy >= 0.50
                && col_stat.shannon_entropy_bits <= 0.25
            {
                let q_entry = query_at_centroid_col.get(c).copied().flatten();
                let defect = match q_entry {
                    Some((_, actual)) if actual == col_stat.dominant_residue => None,
                    Some((query_pos, actual)) => {
                        Some(ConstructDefect::Substituted { query_pos, actual })
                    }
                    None => Some(ConstructDefect::Deleted),
                };
                if let Some(defect) = defect {
                    violations.push(ConstructViolation {
                        centroid_col: col_stat.col_idx,
                        conserved_residue: col_stat.dominant_residue,
                        defect,
                        shannon_entropy_bits: col_stat.shannon_entropy_bits,
                        clade_occupancy: col_stat.occupancy,
                    });
                }
            }
        }
    }
    violations
}

fn compute_pinned_query_span_meta(
    query_at_centroid_col: &[Option<(QueryPos, Residue)>],
    query_len_raw: usize,
    raw_slice_offset: usize,
) -> Option<PinnedQuerySpanMeta> {
    let first_q = query_at_centroid_col
        .iter()
        .find_map(|entry| entry.map(|(qp, _)| qp.0))?;
    let last_q = query_at_centroid_col
        .iter()
        .rev()
        .find_map(|entry| entry.map(|(qp, _)| qp.0))?;
    let aligned_start_1based = NonZeroU16::new(first_q.saturating_add(1))?;
    let aligned_end_1based = NonZeroU16::new(last_q.saturating_add(1))?;
    let q_len_u16 = u16::try_from(query_len_raw).unwrap_or(u16::MAX);
    let query_len = NonZeroU16::new(q_len_u16.max(aligned_end_1based.get()))?;
    let clamped_offset = raw_slice_offset.min(query_len_raw);
    let slice_query_offset = QueryPos(u16::try_from(clamped_offset).unwrap_or(u16::MAX));
    Some(PinnedQuerySpanMeta {
        aligned_start_1based,
        aligned_end_1based,
        query_len,
        slice_query_offset,
    })
}
