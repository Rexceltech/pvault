//! Multi-Cluster Transitive Member Projection, Overhang Clipping & Diversity Stratification (`pvault_query::colabfold::projection`).

use super::{
    compute_stratified_cluster_quotas, select_coverage_aware_range_ids, select_strided_slice_ids,
};
#[cfg(test)]
use crate::reader::ExportedA3mRow;
use crate::reader::export::ExportedA3mSlab;
use crate::reader::search::{
    LocalSeedClusterMeta, PssmEnrichmentScope, PssmMemberEnrichConfig, SeedCentroidEntry,
    VaultSearchExt, build_member_enriched_query_pssm, select_strided_indices_pub,
    spans_1based_overlap,
};
use crate::reader::{
    ClusterFacetFilter, MsaHeaderFormat, TransitiveClusterHit, TransitiveQueryContext, VaultReader,
};
use bytes::Bytes;
use pvault_core::delta::transcode_to_a3m;
use pvault_core::packed::{packed_5bit_byte_len, unpack_residues_5bit_into};
use pvault_core::search::{
    CompositionBiasMode, PssmAlignmentOptions, PssmLocalCentroidSpec, PssmSeedCentroid,
    QueryPssmProfile, ScoringMode, SeqAlignmentOptions, SeqLocalCentroidSpec, TargetCompBiasMode,
    align_pssm_local_sw_scratch_target_centroid, align_query_local_sw_scratch_target,
    with_tls_aligner_scratch,
};
use pvault_core::types::{
    ClusterId, ConstructSpan1, EmittedRowSpan, RawClusterMeta, Residue, SeqId, SequenceDelta,
};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use roaring::RoaringBitmap;

#[derive(Copy, Clone)]
pub(super) struct ClusterDecodeContext<'a> {
    pub(super) q_res: &'a [Residue],
    pub(super) query_ascii: &'a [u8],
    pub(super) query_pssm: Option<&'a QueryPssmProfile>,
    pub(super) header_format: MsaHeaderFormat,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit centroid_data_offset maps into 64-bit slice"
)]
fn unpack_local_expansion_seeds<S: VaultStorage>(
    reader: &VaultReader<S>,
    matched_clusters: &[TransitiveClusterHit],
    max_seeds: usize,
) -> Vec<(SeedCentroidEntry, ClusterId)> {
    if matched_clusters.is_empty() || max_seeds == 0 {
        return Vec::new();
    }
    let view = reader.index_view();
    let arena = view.centroid_arena();
    let pool_len = matched_clusters.len().min(512);
    let seed_indices = select_strided_indices_pub(pool_len, max_seeds);
    let mut out = Vec::with_capacity(seed_indices.len());
    for idx in seed_indices {
        let hit = &matched_clusters[idx];
        let Some(meta) = view.cluster_meta(hit.cluster_id) else {
            continue;
        };
        let len = meta.centroid_len as usize;
        let off = meta.centroid_data_offset as usize;
        let aa_bytes = packed_5bit_byte_len(len);
        let Some(slice) = arena.get(off..off + aa_bytes) else {
            continue;
        };
        let mut centroid_aa = Vec::with_capacity(len);
        if !unpack_residues_5bit_into(slice, len, &mut centroid_aa) {
            continue;
        }
        out.push((
            SeedCentroidEntry {
                residues: centroid_aa,
                query_to_centroid: hit.query_to_centroid.clone(),
                pct_id_aligned: hit.pct_id_aligned,
                member_count: hit.member_count,
            },
            hit.cluster_id,
        ));
    }
    out
}

pub(crate) fn build_cluster_expansion_pssm<S: VaultStorage>(
    reader: &VaultReader<S>,
    q_res: &[Residue],
    matched_clusters: &[TransitiveClusterHit],
    external_seed_centroids: &[SeedCentroidEntry],
    filter: &ClusterFacetFilter<'_>,
) -> Option<QueryPssmProfile> {
    if q_res.len() < 5 {
        return None;
    }
    let local_seeds = unpack_local_expansion_seeds(reader, matched_clusters, 64);
    let ext_slice = &external_seed_centroids[..external_seed_centroids.len().min(64)];
    if local_seeds.is_empty() && ext_slice.is_empty() {
        return None;
    }
    let mut seed_refs: Vec<PssmSeedCentroid<'_>> =
        Vec::with_capacity(local_seeds.len() + ext_slice.len());
    let mut local_clusters: Vec<LocalSeedClusterMeta<'_>> = Vec::with_capacity(local_seeds.len());
    let mut local_iter = local_seeds.iter();
    let mut ext_iter = ext_slice.iter();
    loop {
        let mut progressed = false;
        if let Some((loc, cid)) = local_iter.next() {
            let seed_idx = seed_refs.len();
            seed_refs.push(PssmSeedCentroid {
                residues: loc.residues.as_slice(),
                query_to_centroid: &loc.query_to_centroid,
                pct_id_aligned: loc.pct_id_aligned,
                member_count: loc.member_count,
            });
            local_clusters.push(LocalSeedClusterMeta {
                seed_idx,
                cluster_id: *cid,
                member_count: loc.member_count,
                centroid_len: u16::try_from(loc.residues.len()).unwrap_or(u16::MAX),
                query_to_centroid: &loc.query_to_centroid,
            });
            progressed = true;
        }
        if let Some(ext) = ext_iter.next() {
            seed_refs.push(PssmSeedCentroid {
                residues: ext.residues.as_slice(),
                query_to_centroid: &ext.query_to_centroid,
                pct_id_aligned: ext.pct_id_aligned,
                member_count: ext.member_count,
            });
            progressed = true;
        }
        if !progressed {
            break;
        }
    }
    Some(build_member_enriched_query_pssm(
        reader,
        q_res,
        &seed_refs,
        &local_clusters,
        PssmEnrichmentScope::FacetFilter(filter),
        PssmMemberEnrichConfig::DEFAULT,
    ))
}

/// Half-open 0-based query domain span `[start..end)` (`Copy`, 4 B).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DomainSpan0 {
    pub start: u16,
    pub end: u16,
}

impl DomainSpan0 {
    #[inline]
    #[must_use]
    const fn as_1based_pair(self) -> (u16, u16) {
        let s1 = self.start.saturating_add(1);
        let e1 = if self.end > s1 { self.end } else { s1 };
        (s1, e1)
    }

    #[inline]
    #[must_use]
    const fn len(self) -> u16 {
        self.end.saturating_sub(self.start)
    }
}

struct PreparedClusterCandidate<'a> {
    cluster_id: ClusterId,
    meta: RawClusterMeta,
    hit_cov_query: u8,
    hit_pct_id: u8,
    hit_q_to_c: &'a SequenceDelta,
    domain_span_0based: Option<DomainSpan0>,
    domain_group: u16,
    filtered_bitmap: Option<RoaringBitmap>,
    capacity: usize,
}

struct PreparedClusterPlan<'a> {
    cluster_id: ClusterId,
    meta: RawClusterMeta,
    hit_pct_id: u8,
    hit_q_to_c: &'a SequenceDelta,
    domain_span_0based: Option<DomainSpan0>,
    domain_group: u16,
    selected_raw_ids: Vec<u32>,
}

#[derive(Copy, Clone, Debug)]
pub(super) struct ScoredProjectedRowSpan {
    pub(super) cluster_idx: u32,
    pub(super) span: crate::reader::ExportedA3mRowSpan,
    pub(super) qcov: u8,
    pub(super) qid: u8,
    pub(super) domain_cov: u8,
    pub(super) domain_group: Option<u16>,
    pub(super) non_gap_cols: u16,
    pub(super) first_q_col: u16,
    pub(super) last_q_col: u16,
}

impl ScoredProjectedRowSpan {
    #[inline]
    fn header<'a>(&self, bufs: &'a [Vec<u8>]) -> &'a str {
        let buf = &bufs[self.cluster_idx as usize];
        let start = self.span.header_start as usize;
        let end = start + usize::from(self.span.header_len);
        std::str::from_utf8(&buf[start..end]).unwrap_or("")
    }

    #[inline]
    pub(super) fn seq<'a>(&self, bufs: &'a [Vec<u8>]) -> &'a [u8] {
        let buf = &bufs[self.cluster_idx as usize];
        let start = self.span.seq_start as usize;
        let end = start + (self.span.seq_len as usize);
        &buf[start..end]
    }
}

#[derive(Default)]
struct ProjectedClusterSlab {
    rows: Vec<ScoredProjectedRowSpan>,
    buf: Vec<u8>,
}

#[derive(Copy, Clone, Debug)]
struct ProjectedRowMetrics {
    qcov: u8,
    qid: u8,
    domain_cov: u8,
    non_gap_cols: u16,
    first_q_col: u16,
    last_q_col: u16,
}

fn compute_projected_a3m_metrics(
    query_ascii: &[u8],
    a3m_ascii: &[u8],
    domain_span_0based: Option<DomainSpan0>,
) -> ProjectedRowMetrics {
    if query_ascii.is_empty() {
        return ProjectedRowMetrics {
            qcov: 0,
            qid: 0,
            domain_cov: 0,
            non_gap_cols: 0,
            first_q_col: 0,
            last_q_col: 0,
        };
    }
    let q_len = query_ascii.len();
    let dom_bounds =
        domain_span_0based.map(|sp| (usize::from(sp.start), usize::from(sp.end).min(q_len)));
    let mut ref_col = 0usize;
    let mut non_gap = 0usize;
    let mut matches = 0usize;
    let mut dom_non_gap = 0usize;
    let mut first_q: Option<usize> = None;
    let mut last_q = 0usize;

    for &b in a3m_ascii {
        if b.is_ascii_lowercase() {
            continue;
        }
        if ref_col >= q_len {
            break;
        }
        let up = b.to_ascii_uppercase();
        if up != b'-' && up != b'.' {
            non_gap += 1;
            if up == query_ascii[ref_col].to_ascii_uppercase() {
                matches += 1;
            }
            if first_q.is_none() {
                first_q = Some(ref_col);
            }
            last_q = ref_col;
            if let Some((ds0, de0)) = dom_bounds
                && ref_col >= ds0
                && ref_col < de0
            {
                dom_non_gap += 1;
            }
        }
        ref_col += 1;
    }

    let qcov = u8::try_from(((non_gap * 100) / q_len).min(100)).unwrap_or(100);
    let qid = (matches * 100)
        .checked_div(non_gap)
        .map_or(0, |pct| u8::try_from(pct.min(100)).unwrap_or(100));
    let domain_cov = if let Some((ds0, de0)) = dom_bounds
        && de0 > ds0
    {
        u8::try_from(((dom_non_gap * 100) / (de0 - ds0)).min(100)).unwrap_or(100)
    } else {
        0
    };
    ProjectedRowMetrics {
        qcov,
        qid,
        domain_cov,
        non_gap_cols: u16::try_from(non_gap).unwrap_or(u16::MAX),
        first_q_col: u16::try_from(first_q.unwrap_or(0)).unwrap_or(u16::MAX),
        last_q_col: u16::try_from(last_q).unwrap_or(u16::MAX),
    }
}

fn hit_domain_span_0based(hit: &TransitiveClusterHit, query_len: usize) -> Option<DomainSpan0> {
    if query_len == 0 {
        return None;
    }
    let s0 = usize::from(hit.query_span.start_1based() - 1).min(query_len);
    let e0 = usize::from(hit.query_span.end_1based()).min(query_len);
    (e0 > s0).then(|| DomainSpan0 {
        start: u16::try_from(s0).unwrap_or(0),
        end: u16::try_from(e0).unwrap_or(u16::MAX),
    })
}

fn assign_domain_group(
    group_spans: &mut Vec<DomainSpan0>,
    span_0based: Option<DomainSpan0>,
    query_len: usize,
) -> u16 {
    let span = span_0based.unwrap_or(DomainSpan0 {
        start: 0,
        end: u16::try_from(query_len).unwrap_or(u16::MAX),
    });
    let cand_1based = span.as_1based_pair();
    for (idx, existing) in group_spans.iter_mut().enumerate() {
        if spans_1based_overlap(cand_1based, existing.as_1based_pair(), 10) {
            existing.start = existing.start.min(span.start);
            existing.end = existing.end.max(span.end);
            return u16::try_from(idx).unwrap_or(0);
        }
    }
    let idx = group_spans.len();
    group_spans.push(span);
    u16::try_from(idx).unwrap_or(0)
}

fn prepare_cluster_candidates<'a, S: VaultStorage>(
    reader: &VaultReader<S>,
    query_len: usize,
    matched_clusters: &'a [TransitiveClusterHit],
    filter: &ClusterFacetFilter<'_>,
    max_per_cluster: usize,
) -> anyhow::Result<(Vec<PreparedClusterCandidate<'a>>, usize, u32)> {
    let view = reader.index_view();
    let is_unconstrained = filter.is_unconstrained();
    let mut prepared = Vec::with_capacity(matched_clusters.len());
    let mut unique_clusters = RoaringBitmap::new();
    let mut total_candidate_seqs = 0u32;
    let mut group_spans: Vec<DomainSpan0> = Vec::with_capacity(4);

    for hit in matched_clusters {
        let Some(meta) = view.cluster_meta(hit.cluster_id) else {
            continue;
        };
        if unique_clusters.insert(hit.cluster_id.get()) {
            total_candidate_seqs = total_candidate_seqs.saturating_add(meta.member_count);
        }
        let (avail, filtered_bitmap) = if is_unconstrained {
            (meta.member_count as usize, None)
        } else {
            let bm = reader.filter_cluster_members(hit.cluster_id, filter)?;
            let len = usize::try_from(bm.len()).unwrap_or(usize::MAX);
            (len, Some(bm))
        };
        let domain_span_0based = hit_domain_span_0based(hit, query_len);
        let domain_group = assign_domain_group(&mut group_spans, domain_span_0based, query_len);
        prepared.push(PreparedClusterCandidate {
            cluster_id: hit.cluster_id,
            meta,
            hit_cov_query: hit.cov_query,
            hit_pct_id: hit.pct_id_aligned,
            hit_q_to_c: &hit.query_to_centroid,
            domain_span_0based,
            domain_group,
            filtered_bitmap,
            capacity: avail.min(max_per_cluster),
        });
    }
    Ok((prepared, group_spans.len().max(1), total_candidate_seqs))
}

pub(super) fn select_and_decode_stratified_members<S: VaultStorage>(
    reader: &VaultReader<S>,
    dctx: &ClusterDecodeContext<'_>,
    matched_clusters: &[TransitiveClusterHit],
    filter: &ClusterFacetFilter<'_>,
    max_total: usize,
    max_per_cluster: usize,
) -> anyhow::Result<(Vec<ScoredProjectedRowSpan>, Vec<Vec<u8>>, u32)> {
    let (prepared, num_groups, total_candidate_seqs) = prepare_cluster_candidates(
        reader,
        dctx.q_res.len(),
        matched_clusters,
        filter,
        max_per_cluster,
    )?;
    let capacities: Vec<usize> = prepared.iter().map(|c| c.capacity).collect();
    let quotas = compute_stratified_cluster_quotas(&capacities, max_total);

    let mut emitted_by_group: Vec<RoaringBitmap> =
        (0..num_groups).map(|_| RoaringBitmap::new()).collect();
    let mut plans = Vec::with_capacity(prepared.len());
    let mut total_selected = 0usize;

    for (cand, quota) in prepared.into_iter().zip(quotas) {
        if quota == 0 || total_selected >= max_total {
            continue;
        }
        let effective_quota = quota.min(max_total.saturating_sub(total_selected));
        let g_idx = usize::from(cand.domain_group).min(emitted_by_group.len() - 1);
        let emitted_seq_ids = &mut emitted_by_group[g_idx];
        let selected_raw_ids = if let Some(ref bm) = cand.filtered_bitmap {
            let candidates: Vec<u32> = bm
                .iter()
                .filter(|&raw_id| !emitted_seq_ids.contains(raw_id))
                .collect();
            select_strided_slice_ids(&candidates, effective_quota)
        } else {
            select_coverage_aware_range_ids(
                reader,
                cand.cluster_id,
                &cand.meta,
                cand.hit_cov_query,
                effective_quota,
                emitted_seq_ids,
            )
        };
        if selected_raw_ids.is_empty() {
            continue;
        }
        for &raw_id in &selected_raw_ids {
            emitted_seq_ids.insert(raw_id);
        }
        total_selected += selected_raw_ids.len();
        plans.push(PreparedClusterPlan {
            cluster_id: cand.cluster_id,
            meta: cand.meta,
            hit_pct_id: cand.hit_pct_id,
            hit_q_to_c: cand.hit_q_to_c,
            domain_span_0based: cand.domain_span_0based,
            domain_group: cand.domain_group,
            selected_raw_ids,
        });
    }

    let decoded_per_cluster: Vec<Vec<ProjectedClusterSlab>> = plans
        .par_iter()
        .map(|plan| decode_projected_cluster_members(reader, dctx, plan))
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut bufs: Vec<Vec<u8>> = Vec::new();
    let mut cluster_iters: Vec<_> = decoded_per_cluster
        .into_iter()
        .map(|cluster_chunks| {
            let mut cluster_spans = Vec::new();
            for mut chunk in cluster_chunks {
                if chunk.rows.is_empty() {
                    continue;
                }
                let buf_idx = u32::try_from(bufs.len()).map_err(|_| {
                    anyhow::anyhow!("Projected cluster slab buffer count exceeds u32::MAX")
                })?;
                bufs.push(std::mem::take(&mut chunk.buf));
                for mut row in chunk.rows {
                    row.cluster_idx = buf_idx;
                    cluster_spans.push(row);
                }
            }
            Ok(cluster_spans.into_iter())
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut member_spans = Vec::with_capacity(total_selected);
    loop {
        let mut progressed = false;
        for iter in &mut cluster_iters {
            if let Some(row) = iter.next() {
                member_spans.push(row);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }

    if plans.len() > 1 {
        dedup_identical_seq_projections(&mut member_spans, &bufs);
    }

    Ok((member_spans, bufs, total_candidate_seqs))
}

pub(super) fn dedup_identical_seq_projections(
    rows: &mut Vec<ScoredProjectedRowSpan>,
    bufs: &[Vec<u8>],
) {
    let mut seen_once = RoaringBitmap::new();
    let mut multi_seq = RoaringBitmap::new();
    for r in rows.iter() {
        if let Some(sid) = r.span.seq_id
            && !seen_once.insert(sid.get())
        {
            multi_seq.insert(sid.get());
        }
    }
    if multi_seq.is_empty() {
        return;
    }

    let mut groups: std::collections::HashMap<u32, Vec<usize>> =
        std::collections::HashMap::with_capacity(
            usize::try_from(multi_seq.len()).unwrap_or(rows.len()),
        );
    for (idx, r) in rows.iter().enumerate() {
        if let Some(sid) = r.span.seq_id
            && multi_seq.contains(sid.get())
        {
            groups.entry(sid.get()).or_default().push(idx);
        }
    }

    let mut drop_mask = vec![false; rows.len()];
    for indices in groups.values() {
        for a in 0..indices.len() {
            let idx_a = indices[a];
            if drop_mask[idx_a] {
                continue;
            }
            for &idx_b in &indices[(a + 1)..] {
                if drop_mask[idx_b] {
                    continue;
                }
                if rows[idx_a].seq(bufs) == rows[idx_b].seq(bufs) {
                    let key_a = (rows[idx_a].domain_cov, rows[idx_a].qcov);
                    let key_b = (rows[idx_b].domain_cov, rows[idx_b].qcov);
                    if key_b > key_a {
                        rows.swap(idx_a, idx_b);
                    }
                    drop_mask[idx_b] = true;
                }
            }
        }
    }

    let mut pos = 0usize;
    rows.retain(|_| {
        let keep = !drop_mask[pos];
        pos += 1;
        keep
    });
}

/// Filters projected `.a3m` rows by member-level query coverage (`>= 50%` global or `>= 50%`
/// secondary-domain coverage on multi-domain queries, with graceful fallback on fragment-only
/// families) and stratifies them across the 10 sequence-identity buckets
/// (`[0.0-0.1] .. (0.9-1.0]`, `Mirdita et al. 2022` Methods §2.2.2) (`INV-CF-DIVERSITY-BUCKET-1`).
#[must_use]
#[cfg(test)]
pub(crate) fn filter_and_stratify_projected_rows(
    query_ascii: &[u8],
    rows: Vec<ExportedA3mRow>,
    max_total: usize,
) -> Vec<ExportedA3mRow> {
    if rows.is_empty() || max_total == 0 || query_ascii.is_empty() {
        return Vec::new();
    }
    let mut chunk = crate::reader::A3mChunkSlab {
        rows: Vec::with_capacity(rows.len()),
        buf: Vec::new(),
    };
    let mut scored_spans = Vec::with_capacity(rows.len());
    for row in &rows {
        let m = compute_projected_a3m_metrics(query_ascii, &row.a3m_ascii, None);
        if chunk
            .push_row_slices(row.seq_id, row.header.as_bytes(), &row.a3m_ascii)
            .is_err()
        {
            continue;
        }
        if let Some(&span) = chunk.rows.last() {
            scored_spans.push(ScoredProjectedRowSpan {
                cluster_idx: 0,
                span,
                qcov: m.qcov,
                qid: m.qid,
                domain_cov: 0,
                domain_group: None,
                non_gap_cols: m.non_gap_cols,
                first_q_col: m.first_q_col,
                last_q_col: m.last_q_col,
            });
        }
    }
    let bufs = [chunk.buf];
    let ordered_indices = select_stratified_and_front_loaded_indices(
        query_ascii.len(),
        &mut scored_spans,
        &bufs,
        max_total,
    );
    let mut opt_rows: Vec<Option<ExportedA3mRow>> = rows.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(ordered_indices.len());
    for idx in ordered_indices {
        if let Some(row) = opt_rows.get_mut(idx).and_then(Option::take) {
            out.push(row);
        }
    }
    out
}

fn infer_plan_free_secondary_domains(
    query_len: usize,
    scored_rows: &mut [ScoredProjectedRowSpan],
    bufs: &[Vec<u8>],
    min_cov_floor: u8,
) {
    let has_sub_domain_cand = scored_rows.iter().any(|r| {
        r.domain_group.is_none()
            && r.qcov < min_cov_floor
            && r.non_gap_cols >= 20
            && r.last_q_col >= r.first_q_col
    });
    if !has_sub_domain_cand {
        return;
    }
    let mut global_col_depth = vec![0u32; query_len];
    let mut count_global_pass = 0usize;
    for r in scored_rows.iter() {
        if r.qcov < min_cov_floor {
            continue;
        }
        count_global_pass += 1;
        let mut col = 0usize;
        for &b in r.seq(bufs) {
            if b.is_ascii_lowercase() {
                continue;
            }
            if col >= query_len {
                break;
            }
            if b != b'-' && b != b'.' {
                global_col_depth[col] = global_col_depth[col].saturating_add(1);
            }
            col += 1;
        }
    }
    if count_global_pass == 0 {
        return;
    }
    let low_depth_thresh = u32::try_from((count_global_pass / 4).clamp(1, 32)).unwrap_or(32);
    let mut group_spans: Vec<DomainSpan0> = vec![DomainSpan0 {
        start: 0,
        end: u16::try_from(query_len).unwrap_or(u16::MAX),
    }];
    for r in scored_rows.iter_mut() {
        if r.domain_group.is_some() {
            continue;
        }
        if r.qcov >= min_cov_floor {
            r.domain_group = Some(0);
            continue;
        }
        if r.non_gap_cols < 20 || r.last_q_col < r.first_q_col {
            continue;
        }
        let s0 = usize::from(r.first_q_col).min(query_len);
        let e0 = (usize::from(r.last_q_col) + 1).min(query_len);
        let span_len = e0.saturating_sub(s0);
        if span_len < 20 || usize::from(r.non_gap_cols) * 2 < span_len {
            continue;
        }
        let low_cov_cols = global_col_depth[s0..e0]
            .iter()
            .filter(|&&d| d < low_depth_thresh)
            .count();
        if low_cov_cols * 2 >= span_len {
            r.domain_cov = u8::try_from(((usize::from(r.non_gap_cols) * 100) / span_len).min(100))
                .unwrap_or(100);
            let span_u16 = DomainSpan0 {
                start: u16::try_from(s0).unwrap_or(0),
                end: u16::try_from(e0).unwrap_or(u16::MAX),
            };
            // Match against secondary groups [1..], creating a new secondary group if disjoint
            let cand_1based = span_u16.as_1based_pair();
            let mut matched_g: Option<u16> = None;
            for (g_idx, ex) in group_spans.iter_mut().enumerate().skip(1) {
                if spans_1based_overlap(cand_1based, ex.as_1based_pair(), 10) {
                    ex.start = ex.start.min(span_u16.start);
                    ex.end = ex.end.max(span_u16.end);
                    matched_g = u16::try_from(g_idx).ok();
                    break;
                }
            }
            let g = matched_g.unwrap_or_else(|| {
                let idx = group_spans.len();
                group_spans.push(span_u16);
                u16::try_from(idx).unwrap_or(1)
            });
            r.domain_group = Some(g);
        }
    }
}

fn select_stratified_with_domain_floors(
    scored_rows: &[ScoredProjectedRowSpan],
    buckets: &[Vec<usize>; 10],
    bucket_caps: &[usize; 10],
    max_total: usize,
) -> Vec<usize> {
    let max_group = scored_rows
        .iter()
        .filter_map(|r| r.domain_group)
        .max()
        .unwrap_or(0) as usize;
    let mut selected_indices: Vec<usize> = Vec::with_capacity(max_total);
    let mut is_selected = vec![false; scored_rows.len()];

    if max_group >= 1 {
        let num_groups = max_group + 1;
        let floor_per_group = (max_total / (num_groups * 2)).clamp(1, 16);
        let mut by_group: Vec<Vec<usize>> = vec![Vec::new(); num_groups];
        for &idx in buckets.iter().flatten() {
            if let Some(g) = scored_rows[idx].domain_group {
                by_group[usize::from(g).min(max_group)].push(idx);
            }
        }
        for group_rows in &by_group {
            if group_rows.is_empty() || selected_indices.len() >= max_total {
                continue;
            }
            let q = floor_per_group.min(max_total - selected_indices.len());
            for pos in crate::reader::search::select_strided_indices_pub(group_rows.len(), q) {
                let row_idx = group_rows[pos];
                if !is_selected[row_idx] {
                    is_selected[row_idx] = true;
                    selected_indices.push(row_idx);
                }
            }
        }
    }

    let rem_budget = max_total.saturating_sub(selected_indices.len());
    if rem_budget == 0 {
        return selected_indices;
    }
    if selected_indices.is_empty() {
        let bucket_quotas = compute_stratified_cluster_quotas(bucket_caps, rem_budget);
        for (bucket, quota) in buckets.iter().zip(bucket_quotas) {
            if quota == 0 {
                continue;
            }
            for pos in crate::reader::search::select_strided_indices_pub(bucket.len(), quota) {
                selected_indices.push(bucket[pos]);
            }
        }
        return selected_indices;
    }

    let rem_buckets: [Vec<usize>; 10] = core::array::from_fn(|b| {
        buckets[b]
            .iter()
            .copied()
            .filter(|&idx| !is_selected[idx])
            .collect()
    });
    let rem_caps: [usize; 10] = core::array::from_fn(|b| rem_buckets[b].len());
    let bucket_quotas = compute_stratified_cluster_quotas(&rem_caps, rem_budget);
    for (bucket, quota) in rem_buckets.iter().zip(bucket_quotas) {
        if quota == 0 {
            continue;
        }
        for pos in crate::reader::search::select_strided_indices_pub(bucket.len(), quota) {
            selected_indices.push(bucket[pos]);
        }
    }
    selected_indices
}

fn select_stratified_and_front_loaded_indices(
    query_len: usize,
    scored_rows: &mut [ScoredProjectedRowSpan],
    bufs: &[Vec<u8>],
    max_total: usize,
) -> Vec<usize> {
    if scored_rows.is_empty() || max_total == 0 || query_len == 0 {
        return Vec::new();
    }
    let n_rows = scored_rows.len();
    let count_ge_50 = scored_rows.iter().filter(|r| r.qcov >= 50).count();
    let count_ge_35 = scored_rows.iter().filter(|r| r.qcov >= 35).count();
    let min_cov_floor: u8 = if count_ge_50 >= 64 || count_ge_50 * 2 >= n_rows {
        50
    } else if count_ge_35 >= 32 || count_ge_35 * 2 >= n_rows {
        35
    } else {
        20
    };

    infer_plan_free_secondary_domains(query_len, scored_rows, bufs, min_cov_floor);

    let slab = NormalizedMatchSlab::from_rows(query_len, scored_rows, bufs);
    let mut passing_raw: Vec<usize> = Vec::with_capacity(n_rows);
    let mut fallback_raw: Vec<usize> = Vec::new();
    for (idx, item) in scored_rows.iter().enumerate() {
        let passes_domain = item.domain_cov >= 50 && item.non_gap_cols >= 20;
        if item.qcov >= min_cov_floor || passes_domain {
            passing_raw.push(idx);
        } else if item.qcov >= 20 {
            fallback_raw.push(idx);
        }
    }

    let ExactDedupPartition {
        winners: unique_passing,
        by_cols: seen_exact_hashes,
    } = dedup_exact_normalized_match_rows(scored_rows, &slab, &passing_raw);
    let mut buckets: [Vec<usize>; 10] = core::array::from_fn(|_| Vec::new());
    for &idx in &unique_passing {
        let b = (usize::from(scored_rows[idx].qid) / 10).min(9);
        buckets[b].push(idx);
    }
    let total_unique_passing = unique_passing.len();

    let mut selected_indices: Vec<usize> = Vec::with_capacity(max_total.min(n_rows));
    if total_unique_passing <= max_total {
        for bucket in &buckets {
            selected_indices.extend_from_slice(bucket);
        }
        // Only backfill lower-coverage fragments if total unique high-coverage rows are very sparse (< 64)
        if selected_indices.len() < 64 && !fallback_raw.is_empty() {
            let need = (64usize.min(max_total)).saturating_sub(selected_indices.len());
            let unique_fallback =
                dedup_fallback_against_seen(scored_rows, &slab, &fallback_raw, &seen_exact_hashes);
            selected_indices.extend(unique_fallback.into_iter().take(need));
        }
    } else {
        selected_indices =
            select_overcap_pruned_stratified_indices(scored_rows, &slab, &buckets, max_total);
    }

    selected_indices.sort_unstable();
    front_load_diverse_projected_indices_with_slab(&slab, selected_indices)
}

/// Maximum `< 90%`-pruning representatives tracked per sequence-identity bucket during over-cap
/// pre-capping redundancy reduction (`INV-CF-PRECAP-DEDUP-1`).
const MAX_BUCKET_PRUNE_REPS: usize = 256;

/// Flat contiguous normalized match-column slab (`n_rows * query_len` uppercase/gap bytes) built
/// once and shared across exact deduplication, over-cap pruning, and Tier-1 front-loading
/// (`INV-CF-PRECAP-DEDUP-1`).
struct NormalizedMatchSlab {
    query_len: usize,
    data: Vec<u8>,
    non_gap_counts: Vec<u16>,
}

impl NormalizedMatchSlab {
    fn from_rows(query_len: usize, rows: &[ScoredProjectedRowSpan], bufs: &[Vec<u8>]) -> Self {
        let n_rows = rows.len();
        let mut data = Vec::with_capacity(n_rows.saturating_mul(query_len));
        let mut non_gap_counts = Vec::with_capacity(n_rows);
        for row in rows {
            Self::push_normalized_seq(&mut data, &mut non_gap_counts, query_len, row.seq(bufs));
        }
        Self {
            query_len,
            data,
            non_gap_counts,
        }
    }

    fn from_indexed_seqs<'a, F>(query_len: usize, indices: &[usize], seq_at: F) -> Self
    where
        F: Fn(usize) -> &'a [u8],
    {
        let n_rows = indices.len();
        let mut data = Vec::with_capacity(n_rows.saturating_mul(query_len));
        let mut non_gap_counts = Vec::with_capacity(n_rows);
        for &row_idx in indices {
            Self::push_normalized_seq(&mut data, &mut non_gap_counts, query_len, seq_at(row_idx));
        }
        Self {
            query_len,
            data,
            non_gap_counts,
        }
    }

    fn push_normalized_seq(
        data: &mut Vec<u8>,
        non_gap_counts: &mut Vec<u16>,
        query_len: usize,
        seq: &[u8],
    ) {
        let mut written = 0usize;
        let mut non_gap = 0u16;
        for &b in seq {
            if !b.is_ascii_lowercase() {
                let up = b.to_ascii_uppercase();
                let norm = if up == b'.' { b'-' } else { up };
                if norm != b'-' {
                    non_gap = non_gap.saturating_add(1);
                }
                data.push(norm);
                written += 1;
                if written == query_len {
                    break;
                }
            }
        }
        while written < query_len {
            data.push(b'-');
            written += 1;
        }
        non_gap_counts.push(non_gap);
    }

    #[inline]
    fn row_cols(&self, slot: usize) -> &[u8] {
        let start = slot * self.query_len;
        &self.data[start..start + self.query_len]
    }

    #[inline]
    fn row_non_gap(&self, slot: usize) -> usize {
        usize::from(self.non_gap_counts[slot])
    }
}

#[derive(Copy, Clone, Default)]
struct Fnv1aBuildHasher;

impl core::hash::BuildHasher for Fnv1aBuildHasher {
    type Hasher = pvault_core::hash::Fnv1a64;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        pvault_core::hash::Fnv1a64::new()
    }
}

type MatchRowDedupMap<'a> = std::collections::HashMap<&'a [u8], usize, Fnv1aBuildHasher>;

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ExactDedupWinnerKey {
    domain_cov: u8,
    qcov: u8,
    qid: u8,
    rev_row_idx: core::cmp::Reverse<usize>,
}

#[inline]
fn exact_dedup_winner_key(
    scored_rows: &[ScoredProjectedRowSpan],
    idx: usize,
) -> ExactDedupWinnerKey {
    let r = scored_rows[idx];
    ExactDedupWinnerKey {
        domain_cov: r.domain_cov,
        qcov: r.qcov,
        qid: r.qid,
        rev_row_idx: core::cmp::Reverse(idx),
    }
}

struct ExactDedupPartition<'a> {
    winners: Vec<usize>,
    by_cols: MatchRowDedupMap<'a>,
}

fn dedup_exact_normalized_match_rows<'a>(
    scored_rows: &[ScoredProjectedRowSpan],
    slab: &'a NormalizedMatchSlab,
    candidate_indices: &[usize],
) -> ExactDedupPartition<'a> {
    let mut by_cols =
        MatchRowDedupMap::with_capacity_and_hasher(candidate_indices.len(), Fnv1aBuildHasher);
    for &idx in candidate_indices {
        let cols = slab.row_cols(idx);
        match by_cols.entry(cols) {
            std::collections::hash_map::Entry::Occupied(mut occ) => {
                if exact_dedup_winner_key(scored_rows, idx)
                    > exact_dedup_winner_key(scored_rows, *occ.get())
                {
                    occ.insert(idx);
                }
            }
            std::collections::hash_map::Entry::Vacant(vac) => {
                vac.insert(idx);
            }
        }
    }
    let mut winners: Vec<usize> = by_cols.values().copied().collect();
    winners.sort_unstable();
    ExactDedupPartition { winners, by_cols }
}

fn dedup_fallback_against_seen<'a>(
    scored_rows: &[ScoredProjectedRowSpan],
    slab: &'a NormalizedMatchSlab,
    fallback_indices: &[usize],
    seen_passing: &MatchRowDedupMap<'a>,
) -> Vec<usize> {
    let mut local_seen =
        MatchRowDedupMap::with_capacity_and_hasher(fallback_indices.len(), Fnv1aBuildHasher);
    for &idx in fallback_indices {
        let cols = slab.row_cols(idx);
        if seen_passing.contains_key(cols) {
            continue;
        }
        match local_seen.entry(cols) {
            std::collections::hash_map::Entry::Occupied(mut occ) => {
                if exact_dedup_winner_key(scored_rows, idx)
                    > exact_dedup_winner_key(scored_rows, *occ.get())
                {
                    occ.insert(idx);
                }
            }
            std::collections::hash_map::Entry::Vacant(vac) => {
                vac.insert(idx);
            }
        }
    }
    let mut out: Vec<usize> = local_seen.into_values().collect();
    out.sort_unstable();
    out
}

struct BucketPrunePartition {
    diverse: Vec<usize>,
    near_dup: Vec<usize>,
}

fn prune_bucket_near_duplicates(
    bucket: &[usize],
    slab: &NormalizedMatchSlab,
    min_shared_cols: usize,
) -> BucketPrunePartition {
    let mut reps: Vec<usize> = Vec::with_capacity(bucket.len().min(MAX_BUCKET_PRUNE_REPS));
    let mut diverse: Vec<usize> = Vec::with_capacity(bucket.len());
    let mut near_dup: Vec<usize> = Vec::new();
    for &row_idx in bucket {
        let cand_non_gap = slab.row_non_gap(row_idx);
        let cand_cols = slab.row_cols(row_idx);
        let mut is_near_dup = false;
        for &rep_idx in &reps {
            let denom = cand_non_gap.min(slab.row_non_gap(rep_idx));
            if denom < min_shared_cols {
                continue;
            }
            let (_, matches) = pvault_core::simd::count_shared_non_gap_and_matches(
                cand_cols,
                slab.row_cols(rep_idx),
            );
            if matches * 10 >= denom * 9 {
                is_near_dup = true;
                break;
            }
        }
        if is_near_dup {
            near_dup.push(row_idx);
        } else {
            diverse.push(row_idx);
            if reps.len() < MAX_BUCKET_PRUNE_REPS {
                reps.push(row_idx);
            }
        }
    }
    BucketPrunePartition { diverse, near_dup }
}

fn select_overcap_pruned_stratified_indices(
    scored_rows: &[ScoredProjectedRowSpan],
    slab: &NormalizedMatchSlab,
    buckets: &[Vec<usize>; 10],
    max_total: usize,
) -> Vec<usize> {
    let min_shared_cols = 16.min(slab.query_len).max(1);
    let pruned: Vec<BucketPrunePartition> = buckets
        .par_iter()
        .map(|bucket| prune_bucket_near_duplicates(bucket, slab, min_shared_cols))
        .collect();
    let mut pruned_iter = pruned.into_iter();
    let mut diverse_buckets: [Vec<usize>; 10] = core::array::from_fn(|_| Vec::new());
    let mut near_dup_buckets: [Vec<usize>; 10] = core::array::from_fn(|_| Vec::new());
    for b in 0..10 {
        if let Some(part) = pruned_iter.next() {
            diverse_buckets[b] = part.diverse;
            near_dup_buckets[b] = part.near_dup;
        }
    }
    let diverse_caps: [usize; 10] = core::array::from_fn(|b| diverse_buckets[b].len());
    let mut selected = select_stratified_with_domain_floors(
        scored_rows,
        &diverse_buckets,
        &diverse_caps,
        max_total,
    );
    let rem = max_total.saturating_sub(selected.len());
    if rem > 0 {
        let near_dup_caps: [usize; 10] = core::array::from_fn(|b| near_dup_buckets[b].len());
        let backfill_quotas = compute_stratified_cluster_quotas(&near_dup_caps, rem);
        for (bucket, quota) in near_dup_buckets.iter().zip(backfill_quotas) {
            if quota == 0 {
                continue;
            }
            for pos in crate::reader::search::select_strided_indices_pub(bucket.len(), quota) {
                selected.push(bucket[pos]);
            }
        }
    }
    selected
}

fn pack_scored_projected_indices_into_slab(
    scored_rows: &[ScoredProjectedRowSpan],
    bufs: &[Vec<u8>],
    ordered_indices: &[usize],
) -> ExportedA3mSlab {
    if ordered_indices.is_empty() {
        return ExportedA3mSlab::default();
    }
    let total_bytes: usize = ordered_indices
        .iter()
        .filter_map(|&idx| scored_rows.get(idx))
        .map(|r| usize::from(r.span.header_len) + (r.span.seq_len as usize))
        .sum();
    let mut chunks = Vec::new();
    let mut cur = crate::reader::A3mChunkSlab {
        rows: Vec::with_capacity(ordered_indices.len()),
        buf: Vec::with_capacity(total_bytes.min((u32::MAX as usize) / 2)),
    };
    let mut total_rows = 0usize;
    for &idx in ordered_indices {
        let Some(row) = scored_rows.get(idx) else {
            continue;
        };
        let hdr = row.header(bufs).as_bytes();
        let seq = row.seq(bufs);
        if !cur.rows.is_empty()
            && cur
                .buf
                .len()
                .saturating_add(hdr.len())
                .saturating_add(seq.len())
                > (u32::MAX as usize) / 2
        {
            chunks.push(std::mem::take(&mut cur));
        }
        if cur.push_row_slices(row.span.seq_id, hdr, seq).is_ok() {
            total_rows += 1;
        }
    }
    if !cur.rows.is_empty() {
        chunks.push(cur);
    }
    ExportedA3mSlab { chunks, total_rows }
}

#[must_use]
pub(super) fn filter_and_stratify_scored_projected_slab(
    query_len: usize,
    mut scored_rows: Vec<ScoredProjectedRowSpan>,
    bufs: &[Vec<u8>],
    max_total: usize,
) -> ExportedA3mSlab {
    let ordered_indices =
        select_stratified_and_front_loaded_indices(query_len, &mut scored_rows, bufs, max_total);
    pack_scored_projected_indices_into_slab(&scored_rows, bufs, &ordered_indices)
}

/// Materializes decoded projected rows directly in cluster-rank order up to `max_total` without
/// coverage/identity filtering, duplicate pruning, or diversity front-loading (`ColabFoldFilterMode::NoFilter`,
/// `INV-CF-NOFILTER-BOUNDED-7`).
#[must_use]
pub(super) fn materialize_unfiltered_scored_projected_slab(
    scored_rows: &[ScoredProjectedRowSpan],
    bufs: &[Vec<u8>],
    max_total: usize,
) -> ExportedA3mSlab {
    let count = scored_rows.len().min(max_total);
    if count == 0 {
        return ExportedA3mSlab::default();
    }
    let ordered_indices: Vec<usize> = (0..count).collect();
    pack_scored_projected_indices_into_slab(scored_rows, bufs, &ordered_indices)
}

/// Maximum number of `< 80%` mutually non-redundant Tier-1 lineages tracked during
/// `HHfilter`-style diversity front-loading (`INV-CF-HHFILTER-FRONTLOAD-2`).
const MAX_FRONT_LOADED_DIVERSE_REPS: usize = 1_024;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DiversityFrontLoadTier {
    Tier1Diverse,
    Tier2Moderate,
    Tier3Duplicate,
}

fn front_load_diverse_with_slot_fn(
    slab: &NormalizedMatchSlab,
    selected_indices: Vec<usize>,
    slot_of: impl Fn(usize, usize) -> usize,
) -> Vec<usize> {
    if selected_indices.len() <= 1 || slab.query_len == 0 {
        return selected_indices;
    }

    let n_sel = selected_indices.len();
    let min_shared_cols = 16.min(slab.query_len).max(1);
    let mut tier1_rep_slots: Vec<usize> =
        Vec::with_capacity(n_sel.min(MAX_FRONT_LOADED_DIVERSE_REPS));
    let mut tier1_indices: Vec<usize> =
        Vec::with_capacity(n_sel.min(MAX_FRONT_LOADED_DIVERSE_REPS));
    let mut tier2_indices: Vec<usize> = Vec::new();
    let mut tier3_indices: Vec<usize> = Vec::new();

    for (pos, &row_idx) in selected_indices.iter().enumerate() {
        if tier1_rep_slots.len() >= MAX_FRONT_LOADED_DIVERSE_REPS {
            tier2_indices.push(row_idx);
            continue;
        }
        let slot = slot_of(pos, row_idx);
        let cand_non_gap = slab.row_non_gap(slot);
        let cand_cols = slab.row_cols(slot);
        let mut tier = DiversityFrontLoadTier::Tier1Diverse;

        for &rep_slot in &tier1_rep_slots {
            let denom = cand_non_gap.min(slab.row_non_gap(rep_slot));
            if denom < min_shared_cols {
                continue;
            }
            let (_shared_non_gap, matches) = pvault_core::simd::count_shared_non_gap_and_matches(
                cand_cols,
                slab.row_cols(rep_slot),
            );
            if matches * 10 >= denom * 9 {
                tier = DiversityFrontLoadTier::Tier3Duplicate;
                break;
            } else if matches * 5 >= denom * 4 {
                tier = DiversityFrontLoadTier::Tier2Moderate;
            }
        }

        match tier {
            DiversityFrontLoadTier::Tier1Diverse => {
                tier1_rep_slots.push(slot);
                tier1_indices.push(row_idx);
            }
            DiversityFrontLoadTier::Tier2Moderate => {
                tier2_indices.push(row_idx);
            }
            DiversityFrontLoadTier::Tier3Duplicate => {
                tier3_indices.push(row_idx);
            }
        }
    }

    tier1_indices.extend(tier2_indices);
    tier1_indices.extend(tier3_indices);
    tier1_indices
}

fn front_load_diverse_projected_indices_with_slab(
    slab: &NormalizedMatchSlab,
    selected_indices: Vec<usize>,
) -> Vec<usize> {
    front_load_diverse_with_slot_fn(slab, selected_indices, |_pos, row_idx| row_idx)
}

/// Reorders `selected_indices` into 3 priority tiers without dropping any rows:
/// 1. **Tier 1 (`< 80%` shared-column identity to all prior Tier-1 reps, up to `1,024` reps)**:
///    Mutually non-redundant evolutionary lineages placed at the front of the `.a3m`
///    alignment (`Meff_80 @ 1,000` window).
/// 2. **Tier 2 (`80%..90%` shared-column identity to a prior Tier-1 rep, or remaining rows after cap)**:
///    Moderately diverse clade variants placed immediately after Tier 1.
/// 3. **Tier 3 (`>= 90%` shared-column identity to a prior Tier-1 rep)**:
///    Near-duplicate isolates moved to the tail of the `.a3m`.
pub(crate) fn front_load_diverse_projected_indices<'a, F>(
    query_len: usize,
    seq_at: F,
    selected_indices: Vec<usize>,
) -> Vec<usize>
where
    F: Fn(usize) -> &'a [u8],
{
    if selected_indices.len() <= 1 || query_len == 0 {
        return selected_indices;
    }
    let slab = NormalizedMatchSlab::from_indexed_seqs(query_len, &selected_indices, seq_at);
    front_load_diverse_with_slot_fn(&slab, selected_indices, |pos, _row_idx| pos)
}

pub(crate) fn align_centroid_for_projection_slices(
    q_res: &[Residue],
    query_pssm: Option<&QueryPssmProfile>,
    profile: &crate::reader::CentroidProfile,
) -> Option<SequenceDelta> {
    with_tls_aligner_scratch(|scratch| {
        scratch.target_aa.clear();
        scratch.target_aa.extend_from_slice(&profile.residues);
        if let Some(pssm) = query_pssm
            && let Some(aln) = align_pssm_local_sw_scratch_target_centroid(
                q_res,
                pssm,
                PssmLocalCentroidSpec {
                    opts: PssmAlignmentOptions {
                        min_pct_id: 0,
                        comp_bias: CompositionBiasMode::Disabled,
                        scoring_mode: ScoringMode::StandardBlosum62,
                        centroid_entropy_bins: Some(&profile.entropy_bins),
                    },
                    min_score: 1,
                    precomputed_comp_bias: None,
                    target_comp_bias: TargetCompBiasMode::Disabled,
                },
                scratch,
            )
        {
            return Some(aln.query_to_centroid);
        }
        align_query_local_sw_scratch_target(
            q_res,
            SeqLocalCentroidSpec {
                opts: SeqAlignmentOptions {
                    min_pct_id: 0,
                    min_score: 1,
                    comp_bias: CompositionBiasMode::Disabled,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: Some(&profile.entropy_bins),
                    precomputed_comp_bias: None,
                },
                pass1_profile: None,
                target_comp_bias: TargetCompBiasMode::Disabled,
            },
            scratch,
        )
        .map(|aln| aln.query_to_centroid)
    })
}

fn align_centroid_for_projection(
    dctx: &ClusterDecodeContext<'_>,
    profile: &crate::reader::CentroidProfile,
) -> Option<SequenceDelta> {
    align_centroid_for_projection_slices(dctx.q_res, dctx.query_pssm, profile)
}

fn delta_query_span_1based(delta: &SequenceDelta) -> Option<(u16, u16)> {
    use pvault_core::types::DeltaOp;
    let mut q_pos = usize::from(delta.start_pos);
    let mut first_q: Option<usize> = None;
    let mut last_q = 0usize;
    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                let n = usize::from(len.get());
                if first_q.is_none() {
                    first_q = Some(q_pos + 1);
                }
                q_pos += n;
                last_q = q_pos;
            }
            DeltaOp::Substitute { ranks } => {
                if first_q.is_none() {
                    first_q = Some(q_pos + 1);
                }
                q_pos += ranks.len();
                last_q = q_pos;
            }
            DeltaOp::Delete { len } => {
                q_pos += usize::from(len.get());
            }
            DeltaOp::Insert { .. } => {}
        }
    }
    first_q.map(|fq| {
        (
            u16::try_from(fq).unwrap_or(u16::MAX),
            u16::try_from(last_q.max(fq)).unwrap_or(u16::MAX),
        )
    })
}

/// Compact `12 B` summary of an overhang-clipped projected `.a3m` row (`INV-COLABFOLD-EXPANDALN-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProjectedIndelProfile {
    pub aligned_query_span: Option<ConstructSpan1>,
    pub non_gap_cols: u16,
    pub internal_del_runs: u16,
    pub internal_del_cols: u16,
    pub internal_ins_residues: u16,
}

const _: () = assert!(core::mem::size_of::<ProjectedIndelProfile>() == 12);

impl ProjectedIndelProfile {
    #[inline]
    #[must_use]
    pub(crate) const fn needs_direct_pssm_realignment(
        self,
        seq_len: u16,
        query_len: usize,
    ) -> bool {
        let seq_len_usize = seq_len as usize;
        let max_gapless = if seq_len_usize < query_len {
            seq_len_usize
        } else {
            query_len
        };
        self.internal_del_cols > 0
            || self.internal_ins_residues > 0
            || (self.non_gap_cols as usize) < max_gapless
    }

    #[inline]
    #[must_use]
    pub(crate) const fn total_internal_indels(self) -> u32 {
        (self.internal_del_cols as u32) + (self.internal_ins_residues as u32)
    }
}

/// Strips all lowercase target overhang insertions before `first_q_col` and after `last_q_col`
/// (including lowercase runs immediately preceding trailing `'-'` query gaps such as `"MMMmmm--"`)
/// in-place inside `buf[seq_start..]`, rebasing `span` identically (`INV-COLABFOLD-EXPANDALN-1`, `INV-A3M-SPAN-BIJECTION-1`).
pub(crate) fn clip_a3m_terminal_target_overhangs_in_place(
    buf: &mut Vec<u8>,
    seq_start: usize,
    query_len: usize,
    span: EmittedRowSpan,
) -> EmittedRowSpan {
    if query_len == 0 || seq_start >= buf.len() {
        return span;
    }
    let slice = &buf[seq_start..];
    let mut first_aligned_rel: Option<usize> = None;
    let mut last_aligned_rel = 0usize;
    let mut q_col = 0usize;
    for (rel, &b) in slice.iter().enumerate() {
        if b.is_ascii_lowercase() {
            continue;
        }
        if q_col < query_len && b != b'-' && b != b'.' {
            if first_aligned_rel.is_none() {
                first_aligned_rel = Some(rel);
            }
            last_aligned_rel = rel;
        }
        q_col += 1;
    }

    let Some(first_rel) = first_aligned_rel else {
        let mut leading_clipped = 0u16;
        let mut write = seq_start;
        for read in seq_start..buf.len() {
            let b = buf[read];
            if b.is_ascii_lowercase() {
                leading_clipped = leading_clipped.saturating_add(1);
            } else {
                buf[write] = b;
                write += 1;
            }
        }
        buf.truncate(write);
        return span.rebase_clipped(leading_clipped, 0);
    };

    let mut leading_clipped = 0u16;
    let mut trailing_clipped = 0u16;
    let end = buf.len();
    for (rel, &b) in buf[seq_start..end].iter().enumerate() {
        if b.is_ascii_lowercase() {
            if rel < first_rel {
                leading_clipped = leading_clipped.saturating_add(1);
            } else if rel > last_aligned_rel {
                trailing_clipped = trailing_clipped.saturating_add(1);
            }
        }
    }
    if leading_clipped == 0 && trailing_clipped == 0 {
        return span;
    }

    let first_abs = seq_start + first_rel;
    let last_abs = seq_start + last_aligned_rel;
    let mut write = seq_start;
    for read in seq_start..end {
        let b = buf[read];
        if b.is_ascii_lowercase() && (read < first_abs || read > last_abs) {
            continue;
        }
        buf[write] = b;
        write += 1;
    }
    buf.truncate(write);
    span.rebase_clipped(leading_clipped, trailing_clipped)
}

#[must_use]
pub(crate) fn compute_projected_indel_profile(
    query_len: usize,
    clipped_a3m: &[u8],
) -> ProjectedIndelProfile {
    if query_len == 0 || clipped_a3m.is_empty() {
        return ProjectedIndelProfile::default();
    }
    let mut first_q: Option<usize> = None;
    let mut last_q = 0usize;
    let mut non_gap = 0usize;
    let mut q_col = 0usize;
    for &b in clipped_a3m {
        if b.is_ascii_lowercase() {
            continue;
        }
        if q_col >= query_len {
            break;
        }
        if b != b'-' && b != b'.' {
            non_gap += 1;
            if first_q.is_none() {
                first_q = Some(q_col);
            }
            last_q = q_col;
        }
        q_col += 1;
    }
    let Some(fq) = first_q else {
        return ProjectedIndelProfile::default();
    };

    let mut internal_del_runs = 0u16;
    let mut internal_del_cols = 0u16;
    let mut internal_ins_residues = 0u16;
    let mut in_del = false;
    let mut cur_q = 0usize;
    for &b in clipped_a3m {
        if b.is_ascii_lowercase() {
            if cur_q > fq && cur_q <= last_q {
                internal_ins_residues = internal_ins_residues.saturating_add(1);
                in_del = false;
            }
            continue;
        }
        if cur_q >= query_len {
            break;
        }
        if cur_q > fq && cur_q < last_q && (b == b'-' || b == b'.') {
            internal_del_cols = internal_del_cols.saturating_add(1);
            if !in_del {
                internal_del_runs = internal_del_runs.saturating_add(1);
                in_del = true;
            }
        } else {
            in_del = false;
        }
        cur_q += 1;
    }

    let aligned_query_span = u16::try_from(fq + 1)
        .ok()
        .zip(u16::try_from(last_q + 1).ok())
        .and_then(|(s, e)| ConstructSpan1::from_raw_1based(s, e));
    ProjectedIndelProfile {
        aligned_query_span,
        non_gap_cols: u16::try_from(non_gap).unwrap_or(u16::MAX),
        internal_del_runs,
        internal_del_cols,
        internal_ins_residues,
    }
}

pub(crate) struct DirectPssmRealignSpec<'a, S: VaultStorage> {
    pub reader: &'a VaultReader<S>,
    pub tctx: &'a TransitiveQueryContext<'a>,
    pub pssm: &'a QueryPssmProfile,
    pub domain_span_0based: Option<DomainSpan0>,
    pub seq_id: SeqId,
    pub seq_len: u16,
}

/// Runs skip-guarded `MMseqs2 expandaln`-equivalent direct `QueryPssmProfile` DP realignment on a
/// non-centroid homolog, clipping terminal target overhangs and replacing `seq_buf[seq_start..]`
/// iff the `>= 50%` shorter-span overlap guard and pure local core-span Gotoh objective (`score_a3m_row_gotoh`)
/// improve over the transitive projection (`INV-COLABFOLD-EXPANDALN-1`).
pub(crate) fn realign_projected_member_if_beneficial<S: VaultStorage>(
    spec: &DirectPssmRealignSpec<'_, S>,
    trans_profile: ProjectedIndelProfile,
    seq_buf: &mut Vec<u8>,
    seq_start: usize,
    row_span: &mut EmittedRowSpan,
    direct_scratch: &mut Vec<u8>,
) -> bool {
    let query_len = spec.tctx.query.len();
    if query_len == 0 || !trans_profile.needs_direct_pssm_realignment(spec.seq_len, query_len) {
        return false;
    }
    with_tls_aligner_scratch(|scratch| {
        if spec
            .reader
            .decode_cluster_member_residues_into(spec.tctx, spec.seq_id, &mut scratch.target_aa)
            .is_err()
            || scratch.target_aa.is_empty()
        {
            return false;
        }
        let Some(aln) = align_pssm_local_sw_scratch_target_centroid(
            spec.tctx.query,
            spec.pssm,
            PssmLocalCentroidSpec {
                opts: PssmAlignmentOptions {
                    min_pct_id: 0,
                    comp_bias: CompositionBiasMode::Disabled,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: None,
                },
                min_score: 1,
                precomputed_comp_bias: None,
                target_comp_bias: TargetCompBiasMode::Disabled,
            },
            scratch,
        ) else {
            return false;
        };
        let Ok(raw_direct_a3m) = transcode_to_a3m(spec.tctx.query, &aln.query_to_centroid) else {
            return false;
        };
        direct_scratch.clear();
        direct_scratch.extend_from_slice(&raw_direct_a3m);
        let decoded_len = u16::try_from(scratch.target_aa.len()).unwrap_or(u16::MAX);
        let direct_span = clip_a3m_terminal_target_overhangs_in_place(
            direct_scratch,
            0,
            query_len,
            EmittedRowSpan::full_length(decoded_len),
        );
        let direct_profile = compute_projected_indel_profile(query_len, direct_scratch);
        let Some(direct_q_span) = direct_profile.aligned_query_span else {
            return false;
        };

        let trans_qcov = (usize::from(trans_profile.non_gap_cols) * 100) / query_len;
        if trans_qcov >= 30 {
            if let Some(trans_q_span) = trans_profile.aligned_query_span
                && !direct_q_span.overlaps_shorter_pct(trans_q_span, 50)
            {
                return false;
            }
        } else if let Some(dom) = spec.domain_span_0based
            && usize::from(dom.len()) * 2 <= query_len
            && let (s1, e1) = dom.as_1based_pair()
            && let Some(dom_span) = ConstructSpan1::from_raw_1based(s1, e1)
            && !direct_q_span.overlaps_shorter_pct(dom_span, 50)
        {
            return false;
        }

        let trans_score = spec
            .pssm
            .score_a3m_row_gotoh_unbiased(&seq_buf[seq_start..]);
        let direct_score = spec.pssm.score_a3m_row_gotoh_unbiased(direct_scratch);
        // Guard against local SW trimming weakly-conserved homologous terminal strands (e.g.
        // β1/β4 sheet edges or heterodimer interface helices) for marginal score gains, while
        // still accepting genuine non-homologous flanking-domain clipping (`>= 2` half-bits/col,
        // i.e. `>= 1.0 bit/col` gain per dropped query column).
        let dropped_cols = trans_profile
            .non_gap_cols
            .saturating_sub(direct_profile.non_gap_cols);
        let required_score = trans_score.saturating_add(i32::from(dropped_cols).saturating_mul(2));
        let improves = direct_score > required_score
            || (dropped_cols == 0
                && direct_score == trans_score
                && direct_profile.total_internal_indels() < trans_profile.total_internal_indels());
        if improves {
            seq_buf.truncate(seq_start);
            seq_buf.extend_from_slice(direct_scratch);
            *row_span = direct_span;
        }
        improves
    })
}

fn select_refined_centroid_alignment(
    dctx: &ClusterDecodeContext<'_>,
    plan: &PreparedClusterPlan<'_>,
    profile: &crate::reader::CentroidProfile,
) -> Option<SequenceDelta> {
    if plan.hit_pct_id >= 50 || plan.meta.member_count <= 1 || dctx.query_pssm.is_none() {
        return None;
    }
    let cand = align_centroid_for_projection(dctx, profile)?;
    let keep = if let Some(dom) = plan.domain_span_0based
        && usize::from(dom.len()) * 2 <= dctx.q_res.len()
    {
        delta_query_span_1based(&cand)
            .is_some_and(|ref_span| spans_1based_overlap(ref_span, dom.as_1based_pair(), 10))
    } else {
        true
    };
    keep.then_some(cand)
}

struct MemberSlabDecodeEnv<'a, S: VaultStorage> {
    reader: &'a VaultReader<S>,
    tctx: &'a TransitiveQueryContext<'a>,
    dctx: &'a ClusterDecodeContext<'a>,
    seq_dir: &'a pvault_storage::format::SeqDirView<'a>,
    first_seq_id: u32,
    domain_span: Option<DomainSpan0>,
    domain_group: Option<u16>,
}

fn decode_single_projected_member_into_slab<S: VaultStorage>(
    env: &MemberSlabDecodeEnv<'_, S>,
    raw_id: u32,
    slab: &mut ProjectedClusterSlab,
    direct_scratch: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let seq_id = SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
    let seq_len = env
        .seq_dir
        .seq_lens()
        .get(raw_id as usize)
        .copied()
        .unwrap_or(0);
    let query_len = env.dctx.query_ascii.len();
    let seq_start = slab.buf.len();
    let (_, raw_row_span) =
        env.reader
            .project_member_to_query_a3m_into(env.tctx, seq_id, None, &mut slab.buf)?;
    let mut row_span = clip_a3m_terminal_target_overhangs_in_place(
        &mut slab.buf,
        seq_start,
        query_len,
        raw_row_span,
    );

    if raw_id != env.first_seq_id
        && let Some(pssm) = env.dctx.query_pssm
    {
        let trans_profile = compute_projected_indel_profile(query_len, &slab.buf[seq_start..]);
        let _ = realign_projected_member_if_beneficial(
            &DirectPssmRealignSpec {
                reader: env.reader,
                tctx: env.tctx,
                pssm,
                domain_span_0based: env.domain_span,
                seq_id,
                seq_len,
            },
            trans_profile,
            &mut slab.buf,
            seq_start,
            &mut row_span,
            direct_scratch,
        );
    }

    let m = compute_projected_a3m_metrics(
        env.dctx.query_ascii,
        &slab.buf[seq_start..],
        env.domain_span,
    );
    let seq_len_written = slab.buf.len() - seq_start;
    let header_start = slab.buf.len();
    crate::reader::export::write_member_a3m_header_with_span_into(
        env.reader,
        seq_id,
        seq_len,
        row_span,
        env.dctx.header_format,
        &mut slab.buf,
    );
    let header_len = slab.buf.len() - header_start;
    let span = crate::reader::ExportedA3mRowSpan {
        seq_id: Some(seq_id),
        header_start: u32::try_from(header_start)
            .map_err(|_| anyhow::anyhow!("Projected cluster slab header_start exceeds u32::MAX"))?,
        header_len: u16::try_from(header_len).map_err(|_| {
            anyhow::anyhow!("Projected A3M header length {header_len} exceeds u16::MAX")
        })?,
        seq_start: u32::try_from(seq_start)
            .map_err(|_| anyhow::anyhow!("Projected cluster slab seq_start exceeds u32::MAX"))?,
        seq_len: u32::try_from(seq_len_written).map_err(|_| {
            anyhow::anyhow!("Projected A3M seq_len {seq_len_written} exceeds u32::MAX")
        })?,
    };
    slab.rows.push(ScoredProjectedRowSpan {
        cluster_idx: 0,
        span,
        qcov: m.qcov,
        qid: m.qid,
        domain_cov: m.domain_cov,
        domain_group: env.domain_group,
        non_gap_cols: m.non_gap_cols,
        first_q_col: m.first_q_col,
        last_q_col: m.last_q_col,
    });
    Ok(())
}

fn decode_projected_cluster_members<S: VaultStorage>(
    reader: &VaultReader<S>,
    dctx: &ClusterDecodeContext<'_>,
    plan: &PreparedClusterPlan<'_>,
) -> anyhow::Result<Vec<ProjectedClusterSlab>> {
    let cluster_id = plan.cluster_id;
    let meta = &plan.meta;
    let selected_raw_ids = plan.selected_raw_ids.as_slice();
    let profile = reader.unpack_centroid_profile(cluster_id)?;
    let refined_q_to_c = select_refined_centroid_alignment(dctx, plan, &profile);
    let q_to_c_ref = refined_q_to_c.as_ref().unwrap_or(plan.hit_q_to_c);

    let block_bytes = if selected_raw_ids.len() == 1 && selected_raw_ids[0] == meta.first_seq_id {
        Bytes::new()
    } else {
        let extent = meta
            .delta_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
        reader.storage().fetch_extent(extent)?
    };
    let tctx = TransitiveQueryContext {
        cluster_id,
        meta,
        profile: &profile,
        query: dctx.q_res,
        q_to_c: q_to_c_ref,
        block_bytes: &block_bytes,
    };

    let min_grain = pvault_storage::config::PvaultResourceConfig::global()
        .query
        .rayon_grain_for_centroid_len(profile.residues.len())
        .max(1);
    let seq_dir = reader.index_view().seq_dir();
    let env = MemberSlabDecodeEnv {
        reader,
        tctx: &tctx,
        dctx,
        seq_dir: &seq_dir,
        first_seq_id: meta.first_seq_id,
        domain_span: plan.domain_span_0based,
        domain_group: Some(plan.domain_group),
    };
    let cap_hint = dctx.q_res.len() + 32;

    selected_raw_ids
        .par_chunks(min_grain)
        .map(|chunk_ids| {
            let mut slab = ProjectedClusterSlab {
                rows: Vec::with_capacity(chunk_ids.len()),
                buf: Vec::with_capacity(chunk_ids.len() * cap_hint),
            };
            let mut direct_scratch = Vec::with_capacity(cap_hint);
            for &raw_id in chunk_ids {
                decode_single_projected_member_into_slab(
                    &env,
                    raw_id,
                    &mut slab,
                    &mut direct_scratch,
                )?;
            }
            Ok(slab)
        })
        .collect()
}
