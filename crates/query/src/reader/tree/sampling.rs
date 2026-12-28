//! Stratified Phylogenetic Leaf Sampling & Centroid-Column Matrix Projection (`pvault_query::reader::tree::sampling`).

use super::{CladeSamplingQuotas, TreeLeafMeta, TreeNode, TreeNodeId, TreeNodeKind};
use crate::reader::stratify::{
    StratifyCandidate, StratifyConfig, build_cluster_stratify_candidates,
    select_tax_stratified_indices,
};
use crate::reader::{CentroidProfile, VaultReader};
use pvault_codec::delta_codec::{
    CENTROID_GAP_BYTE, DeltaDecodeContext, decode_record_to_centroid_columns_with_lut_into,
};
use pvault_core::search::align_query_to_centroid;
use pvault_core::types::{
    CentroidCol0, ClusterId, ClusterMemberRole, DeltaOp, Percentage, RawClusterMeta, Residue,
    SeqId, SequenceDelta, TaxId,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::metadata::{MetadataIndex, SeqTaxRankCache};
use roaring::RoaringBitmap;

#[derive(Clone, Copy, Debug)]
pub(super) struct SampledBioRep {
    pub raw_seq_id: u32,
    pub tax_id_raw: u32,
    pub pct_id: u8,
}

pub(super) struct SamplingPartition {
    pub reps: Vec<SampledBioRep>,
    pub init_offsets: Vec<u32>,
    pub init_seq_ids: Vec<u32>,
}

pub(super) fn collect_active_cluster_seq_ids(
    meta: &RawClusterMeta,
    filtered_seqs: Option<&RoaringBitmap>,
    quotas: &CladeSamplingQuotas<'_>,
) -> Vec<u32> {
    let seq_range = meta.seq_id_range();
    match filtered_seqs {
        Some(bm) => {
            if quotas.is_empty() {
                return bm.range(seq_range).collect();
            }
            let mut combined = RoaringBitmap::new();
            for id in bm.range(seq_range.clone()) {
                combined.insert(id);
            }
            for extra in [quotas.outgroup, quotas.foreground, quotas.background]
                .into_iter()
                .flatten()
            {
                for id in extra.range(seq_range.clone()) {
                    combined.insert(id);
                }
            }
            combined.into_iter().collect()
        }
        None => seq_range.collect(),
    }
}

pub(super) fn stratify_and_partition_members<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    meta: &RawClusterMeta,
    active_ids: &[u32],
    max_bio_leaves: usize,
    quotas: &CladeSamplingQuotas<'_>,
) -> SamplingPartition {
    if active_ids.is_empty() {
        return SamplingPartition {
            reps: Vec::new(),
            init_offsets: vec![0],
            init_seq_ids: Vec::new(),
        };
    }

    let view = reader.index_view();
    let seq_dir = view.seq_dir();
    let meta_idx = reader.metadata();
    let mut tax_cache = SeqTaxRankCache::default();
    let resolve_pct_id = |raw_id: u32| -> u8 {
        if raw_id == meta.first_seq_id {
            100
        } else {
            SeqId::new(raw_id)
                .and_then(|sid| seq_dir.member_delta_attrs(sid, cluster_id, meta.first_seq_id))
                .map_or(100, |(_, pct_id, _)| pct_id)
        }
    };

    if active_ids.len() <= max_bio_leaves {
        let mut reps = Vec::with_capacity(active_ids.len());
        let mut init_offsets = Vec::with_capacity(active_ids.len() + 1);
        init_offsets.push(0);
        for (i, &raw_id) in active_ids.iter().enumerate() {
            let pct_id = resolve_pct_id(raw_id);
            let tax_id_raw = SeqId::new(raw_id)
                .and_then(|sid| meta_idx.seq_tax_id_cached(sid, &mut tax_cache))
                .map_or(0, TaxId::get);
            reps.push(SampledBioRep {
                raw_seq_id: raw_id,
                tax_id_raw,
                pct_id,
            });
            init_offsets.push(u32::try_from(i + 1).unwrap_or(u32::MAX));
        }
        return SamplingPartition {
            reps,
            init_offsets,
            init_seq_ids: active_ids.to_vec(),
        };
    }

    let candidates = build_cluster_stratify_candidates(reader, cluster_id, meta, active_ids, 0);
    let picked_indices = if quotas.is_empty() {
        select_tax_stratified_indices(
            &candidates,
            StratifyConfig::new(max_bio_leaves, Some(meta.first_seq_id)),
        )
    } else {
        select_quota_preserved_indices(&candidates, max_bio_leaves, meta.first_seq_id, quotas)
    };
    let reps: Vec<SampledBioRep> = picked_indices
        .into_iter()
        .map(|idx| {
            let c = &candidates[idx];
            SampledBioRep {
                raw_seq_id: c.raw_seq_id,
                tax_id_raw: c.tax_id_raw,
                pct_id: c.pct_id,
            }
        })
        .collect();
    let (init_offsets, init_seq_ids) = assign_candidates_to_representatives(&candidates, &reps);
    SamplingPartition {
        reps,
        init_offsets,
        init_seq_ids,
    }
}

/// Deterministic quota-preserving stratified leaf selection across `outgroup`, `foreground`,
/// `background`, and residual ingroup buckets so large clusters never starve explicit clades
/// (`INV-E63-OUTGROUP-FAIL-CLOSED-2`).
fn select_quota_preserved_indices(
    candidates: &[StratifyCandidate],
    max_bio_leaves: usize,
    centroid_seq_id: u32,
    quotas: &CladeSamplingQuotas<'_>,
) -> Vec<usize> {
    let mut og_idx = Vec::new();
    let mut fg_idx = Vec::new();
    let mut bg_idx = Vec::new();
    let mut rest_idx = Vec::new();

    for (i, cand) in candidates.iter().enumerate() {
        let sid = cand.raw_seq_id;
        if quotas.outgroup.is_some_and(|bm| bm.contains(sid)) {
            og_idx.push(i);
        } else if quotas.foreground.is_some_and(|bm| bm.contains(sid)) {
            fg_idx.push(i);
        } else if quotas.background.is_some_and(|bm| bm.contains(sid)) {
            bg_idx.push(i);
        } else {
            rest_idx.push(i);
        }
    }

    let og_quota = if og_idx.is_empty() {
        0
    } else {
        og_idx.len().min((max_bio_leaves / 4).max(1))
    };
    let remaining_after_og = max_bio_leaves.saturating_sub(og_quota);

    let (fg_quota, bg_quota, rest_quota) = allocate_ingroup_clade_quotas(
        fg_idx.len(),
        bg_idx.len(),
        rest_idx.len(),
        remaining_after_og,
    );

    let mut picked = Vec::with_capacity(max_bio_leaves);
    for (bucket, budget) in [
        (&og_idx, og_quota),
        (&fg_idx, fg_quota),
        (&bg_idx, bg_quota),
        (&rest_idx, rest_quota),
    ] {
        if budget == 0 || bucket.is_empty() {
            continue;
        }
        let sub_cands: Vec<StratifyCandidate> = bucket.iter().map(|&i| candidates[i]).collect();
        let pin = sub_cands
            .iter()
            .any(|c| c.raw_seq_id == centroid_seq_id)
            .then_some(centroid_seq_id);
        for local in select_tax_stratified_indices(&sub_cands, StratifyConfig::new(budget, pin)) {
            picked.push(bucket[local]);
        }
    }
    picked.sort_unstable();
    picked.dedup();
    picked
}

/// Allocates `budget` proportionally across `(fg, bg, rest)` with a minimum floor of `min(n, 3)`
/// for active `fg`/`bg` clades whenever `budget` permits.
pub(crate) fn allocate_ingroup_clade_quotas(
    fg_len: usize,
    bg_len: usize,
    rest_len: usize,
    budget: usize,
) -> (usize, usize, usize) {
    let total = fg_len + bg_len + rest_len;
    if total == 0 || budget == 0 {
        return (0, 0, 0);
    }
    if total <= budget {
        return (fg_len, bg_len, rest_len);
    }
    let mut fg_q = if fg_len > 0 {
        fg_len.min(3).min(budget)
    } else {
        0
    };
    let mut bg_q = if bg_len > 0 {
        bg_len.min(3).min(budget.saturating_sub(fg_q))
    } else {
        0
    };
    let mut rest_q = 0usize;
    let rem = budget.saturating_sub(fg_q + bg_q);
    if rem > 0 {
        let fg_rem = fg_len.saturating_sub(fg_q);
        let bg_rem = bg_len.saturating_sub(bg_q);
        let rem_pool = fg_rem + bg_rem + rest_len;
        if let Some(raw_add_fg) = (rem * fg_rem).checked_div(rem_pool) {
            let add_fg = raw_add_fg.min(fg_rem);
            let add_bg = (rem * bg_rem)
                .checked_div(rem_pool)
                .unwrap_or(0)
                .min(bg_rem);
            let mut left = rem.saturating_sub(add_fg + add_bg);
            let add_rest = left.min(rest_len);
            left = left.saturating_sub(add_rest);
            fg_q += add_fg;
            bg_q += add_bg;
            rest_q += add_rest;
            // Distribute rounding remainder cleanly
            let extra_fg = left.min(fg_len.saturating_sub(fg_q));
            fg_q += extra_fg;
            left -= extra_fg;
            let extra_bg = left.min(bg_len.saturating_sub(bg_q));
            bg_q += extra_bg;
            left -= extra_bg;
            rest_q += left.min(rest_len.saturating_sub(rest_q));
        }
    }
    (fg_q, bg_q, rest_q)
}

pub(super) fn decode_sampled_centroid_matrix<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    meta: &RawClusterMeta,
    profile: &CentroidProfile,
    reps: &[SampledBioRep],
    pinned_query: Option<&[Residue]>,
    total_leaves: usize,
) -> anyhow::Result<Vec<u8>> {
    let c_len = profile.residues.len();
    let mut aligned_matrix = vec![CENTROID_GAP_BYTE; total_leaves * c_len];
    let view = reader.index_view();

    let needs_delta_block = reps.iter().any(|r| r.raw_seq_id != meta.first_seq_id);
    let block_bytes = if needs_delta_block {
        let extent = meta
            .delta_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
        reader.storage().fetch_extent(extent)?
    } else {
        bytes::Bytes::new()
    };

    let tables = &view.header().global_rans_cdfs;
    let luts = reader.decode_luts();
    let centroid_u8 = pvault_core::simd::residue_slice_as_u8(&profile.residues);

    let mut seq_order: Vec<usize> = (0..reps.len()).collect();
    seq_order.sort_unstable_by_key(|&leaf_idx| reps[leaf_idx].raw_seq_id);

    for leaf_idx in seq_order {
        let rep = &reps[leaf_idx];
        let row_slice = &mut aligned_matrix[leaf_idx * c_len..(leaf_idx + 1) * c_len];
        let seq_id = SeqId::new(rep.raw_seq_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid SeqId {}", rep.raw_seq_id))?;
        let (entry, role) = view
            .resolve_cluster_member(cluster_id, meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} out of cluster bounds", rep.raw_seq_id))?;

        match role {
            ClusterMemberRole::Centroid => {
                row_slice.copy_from_slice(centroid_u8);
            }
            ClusterMemberRole::DeltaRecord { .. } => {
                let rec = role
                    .slice_from_block(&block_bytes)
                    .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
                let ctx = DeltaDecodeContext {
                    tables,
                    luts,
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                decode_record_to_centroid_columns_with_lut_into(&ctx, rec, row_slice)?;
            }
        }
    }

    if let Some(q_res) = pinned_query {
        let aln = align_query_to_centroid(q_res, &profile.residues);
        let pinned_row = &mut aligned_matrix[(total_leaves - 1) * c_len..total_leaves * c_len];
        project_query_delta_into_row(q_res, &aln.query_to_centroid, pinned_row);
    }

    Ok(aligned_matrix)
}

fn resolve_leaf_headers_and_taxa(
    meta_idx: &MetadataIndex,
    reps: &[SampledBioRep],
) -> (Vec<(String, Option<String>)>, Vec<String>) {
    let n_reps = reps.len();

    // Resolve headers via centralized page-deduplicated prefetch + ascending `page_idx` batch
    // decoding (`INV-HEADER-BATCH-DEFER-4`) so each 128-sequence header page decodes at most once.
    let valid_indices: Vec<(usize, SeqId)> = reps
        .iter()
        .enumerate()
        .filter_map(|(i, rep)| SeqId::new(rep.raw_seq_id).map(|sid| (i, sid)))
        .collect();
    let valid_sids: Vec<SeqId> = valid_indices.iter().map(|&(_, sid)| sid).collect();
    let batch_headers = meta_idx.get_headers_batch(&valid_sids);
    let mut resolved_headers: Vec<(String, Option<String>)> = reps
        .iter()
        .map(|rep| (format!("seq_{}", rep.raw_seq_id), None))
        .collect();
    for ((i, sid), header_res) in valid_indices.into_iter().zip(batch_headers) {
        resolved_headers[i] = header_res.map_or_else(
            |_| (format!("seq_{}", sid.get()), None),
            |(acc, desc)| (acc, (!desc.is_empty()).then_some(desc)),
        );
    }

    // Resolve taxonomy labels in `tax_id_raw`-sorted order so each distinct taxon among the leaves
    // queries `MetadataIndex` at most once regardless of round-robin pass interleaving.
    let mut tax_order: Vec<usize> = (0..n_reps).collect();
    tax_order.sort_unstable_by_key(|&i| reps[i].tax_id_raw);
    let mut resolved_taxa: Vec<String> = vec![String::new(); n_reps];
    let mut cached_tax: Option<(u32, String)> = None;
    for &i in &tax_order {
        let raw_tax = reps[i].tax_id_raw;
        let label = match &cached_tax {
            Some((prev_raw, prev_label)) if *prev_raw == raw_tax => prev_label.clone(),
            _ => {
                let tax_id = TaxId::new(raw_tax).filter(|t| t.get() > 0);
                let formatted = format_taxon_label(meta_idx, tax_id);
                cached_tax = Some((raw_tax, formatted.clone()));
                formatted
            }
        };
        resolved_taxa[i] = label;
    }

    (resolved_headers, resolved_taxa)
}

pub(super) struct LeafNodeBuildInput<'a> {
    pub(super) cluster_id: ClusterId,
    pub(super) meta: &'a RawClusterMeta,
    pub(super) centroid_residues: &'a [Residue],
    pub(super) partition: &'a SamplingPartition,
    pub(super) pinned_query: Option<&'a [Residue]>,
    pub(super) aligned_matrix: &'a [u8],
    pub(super) selected_col: Option<CentroidCol0>,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "total_leaves <= MaxTreeLeaves::MAX (512), pct_id/cov <= 100, and seq_len <= u16::MAX"
)]
pub(super) fn build_initial_leaf_nodes<S: VaultStorage>(
    reader: &VaultReader<S>,
    input: &LeafNodeBuildInput<'_>,
) -> Vec<TreeNode> {
    let LeafNodeBuildInput {
        cluster_id,
        meta,
        centroid_residues,
        partition,
        pinned_query,
        aligned_matrix,
        selected_col,
    } = *input;
    let c_len = centroid_residues.len();
    let total_leaves = partition.reps.len() + usize::from(pinned_query.is_some());
    let max_nodes = (2 * total_leaves).saturating_sub(1).max(1);
    let mut nodes = Vec::with_capacity(max_nodes);
    let view = reader.index_view();
    let meta_idx = reader.metadata();
    let (mut resolved_headers, mut resolved_taxa) =
        resolve_leaf_headers_and_taxa(meta_idx, &partition.reps);

    for (i, rep) in partition.reps.iter().enumerate() {
        let sid = SeqId::new(rep.raw_seq_id);
        let entry = sid.and_then(|s| view.seq_entry_in_cluster(cluster_id, meta.first_seq_id, s));
        let (accession, description) = core::mem::take(&mut resolved_headers[i]);
        let tax_id = TaxId::new(rep.tax_id_raw).filter(|t| t.get() > 0);
        let taxon_label = core::mem::take(&mut resolved_taxa[i]);
        let pct_id = entry.map_or(rep.pct_id, |e| e.pct_id_to_centroid);
        let cov = entry.map_or(100, |e| e.cov_to_centroid);
        let seq_len = entry.map_or(meta.centroid_len, |e| e.seq_len);
        let rep_count = partition.init_offsets[i + 1] - partition.init_offsets[i];
        let selected_col_residue =
            extract_selected_col_residue(aligned_matrix, i, c_len, selected_col);
        let node_id = TreeNodeId::new(i as u16).unwrap_or(TreeNodeId::ROOT_ZERO);

        nodes.push(TreeNode {
            node_id,
            parent: None,
            left_child: None,
            right_child: None,
            branch_length: 0.0,
            distance_from_root: 0.0,
            leaf_span_start: i as u16,
            leaf_span_len: 1,
            represented_seq_count: rep_count,
            kind: TreeNodeKind::Leaf(TreeLeafMeta {
                seq_id: sid,
                accession,
                description,
                tax_id,
                taxon_label,
                pct_id_to_centroid: Percentage::clamped(pct_id),
                cov_to_centroid: Percentage::clamped(cov),
                query_pct_id: None,
                seq_len,
                is_centroid: rep.raw_seq_id == meta.first_seq_id,
                is_pinned_construct: false,
                selected_col_residue,
            }),
        });
    }

    if let Some(q_res) = pinned_query {
        let idx = partition.reps.len();
        let row = &aligned_matrix[idx * c_len..(idx + 1) * c_len];
        let (matches, aligned) = count_row_matches_to_centroid(row, centroid_residues);
        let pct_id = (matches * 100)
            .checked_div(aligned)
            .map_or(0, |v| v.min(100) as u8);
        let cov = (aligned * 100)
            .checked_div(c_len)
            .map_or(100, |v| v.min(100) as u8);
        let selected_col_residue =
            extract_selected_col_residue(aligned_matrix, idx, c_len, selected_col);
        let node_id = TreeNodeId::new(idx as u16).unwrap_or(TreeNodeId::ROOT_ZERO);

        nodes.push(TreeNode {
            node_id,
            parent: None,
            left_child: None,
            right_child: None,
            branch_length: 0.0,
            distance_from_root: 0.0,
            leaf_span_start: idx as u16,
            leaf_span_len: 1,
            represented_seq_count: 0,
            kind: TreeNodeKind::Leaf(TreeLeafMeta {
                seq_id: None,
                accession: "Construct_Q".to_owned(),
                description: Some("Pinned user construct sequence".to_owned()),
                tax_id: None,
                taxon_label: "Engineered Construct".to_owned(),
                pct_id_to_centroid: Percentage::clamped(pct_id),
                cov_to_centroid: Percentage::clamped(cov),
                query_pct_id: Some(Percentage::FULL),
                seq_len: q_res.len().min(usize::from(u16::MAX)) as u16,
                is_centroid: false,
                is_pinned_construct: true,
                selected_col_residue,
            }),
        });
    }

    nodes
}

/// Precomputed representative lookup index for $O(1)$ percentage-identity & taxon slot assignment.
struct RepresentativeAssignmentIndex {
    /// For each `pct_id` in `0..=100`, stores the `r_idx` minimizing `rep.pct_id.abs_diff(pct_id)` (tie-broken by lowest `r_idx`).
    nearest_by_pct_id: [u16; 101],
    /// Sorted by `(tax_id_raw, r_idx)`: stores `(tax_id_raw, r_idx, pct_id, raw_seq_id)`.
    reps_by_tax: Vec<(u32, u16, u8, u32)>,
}

impl RepresentativeAssignmentIndex {
    fn build(reps: &[SampledBioRep]) -> Self {
        let mut nearest_by_pct_id = [0u16; 101];
        for (p, slot_out) in nearest_by_pct_id.iter_mut().enumerate() {
            let pct = u8::try_from(p).unwrap_or(100);
            let mut best_rep = 0u16;
            let mut best_diff = u8::MAX;
            for (r_idx, rep) in reps.iter().enumerate() {
                let diff = rep.pct_id.abs_diff(pct);
                if diff < best_diff {
                    best_diff = diff;
                    best_rep = u16::try_from(r_idx).unwrap_or(0);
                    if diff == 0 {
                        break;
                    }
                }
            }
            *slot_out = best_rep;
        }

        let mut reps_by_tax: Vec<(u32, u16, u8, u32)> = reps
            .iter()
            .enumerate()
            .map(|(r_idx, rep)| {
                (
                    rep.tax_id_raw,
                    u16::try_from(r_idx).unwrap_or(0),
                    rep.pct_id,
                    rep.raw_seq_id,
                )
            })
            .collect();
        reps_by_tax.sort_unstable_by_key(|&(tax, r_idx, _, _)| (tax, r_idx));

        Self {
            nearest_by_pct_id,
            reps_by_tax,
        }
    }

    #[inline]
    fn tax_slice(&self, tax_id_raw: u32) -> &[(u32, u16, u8, u32)] {
        let start = self
            .reps_by_tax
            .partition_point(|&(tax, _, _, _)| tax < tax_id_raw);
        let mut end = start;
        while end < self.reps_by_tax.len() && self.reps_by_tax[end].0 == tax_id_raw {
            end += 1;
        }
        &self.reps_by_tax[start..end]
    }
}

fn assign_candidates_to_representatives(
    slots: &[StratifyCandidate],
    reps: &[SampledBioRep],
) -> (Vec<u32>, Vec<u32>) {
    let k = reps.len();
    let mut assigned = vec![0u16; slots.len()];
    let mut counts = vec![0u32; k];

    if k > 0 {
        let index = RepresentativeAssignmentIndex::build(reps);
        let mut cached_tax_id = u32::MAX;
        let mut cached_slice: &[(u32, u16, u8, u32)] = &[];

        for (s_idx, slot) in slots.iter().enumerate() {
            if slot.tax_id_raw != cached_tax_id || s_idx == 0 {
                cached_tax_id = slot.tax_id_raw;
                cached_slice = index.tax_slice(cached_tax_id);
            }

            let best_rep = if cached_slice.is_empty() {
                index.nearest_by_pct_id[usize::from(slot.pct_id.min(100))]
            } else {
                let mut best_r = cached_slice[0].1;
                let mut best_diff = u8::MAX;
                for &(_, r_idx, rep_pct, rep_seq_id) in cached_slice {
                    if rep_seq_id == slot.raw_seq_id {
                        best_r = r_idx;
                        break;
                    }
                    let diff = rep_pct.abs_diff(slot.pct_id);
                    if diff < best_diff {
                        best_diff = diff;
                        best_r = r_idx;
                    }
                }
                best_r
            };

            assigned[s_idx] = best_rep;
            counts[usize::from(best_rep)] += 1;
        }
    }

    let mut offsets = Vec::with_capacity(k + 1);
    offsets.push(0);
    for &c in &counts {
        let next = offsets.last().copied().unwrap_or(0) + c;
        offsets.push(next);
    }

    let mut write_cursors = offsets[..k].to_vec();
    let mut seq_ids = vec![0u32; slots.len()];
    for (slot, &rep_idx) in slots.iter().zip(&assigned) {
        let pos = write_cursors[rep_idx as usize] as usize;
        seq_ids[pos] = slot.raw_seq_id;
        write_cursors[rep_idx as usize] += 1;
    }

    for r_idx in 0..k {
        let start = offsets[r_idx] as usize;
        let end = offsets[r_idx + 1] as usize;
        seq_ids[start..end].sort_unstable();
    }

    (offsets, seq_ids)
}

fn project_query_delta_into_row(query: &[Residue], q_to_c: &SequenceDelta, out_row: &mut [u8]) {
    out_row.fill(CENTROID_GAP_BYTE);
    let c_len = out_row.len();
    let mut q_pos = usize::from(q_to_c.start_pos).min(query.len());
    let mut c_pos = 0usize;

    for op in &q_to_c.ops {
        match op {
            DeltaOp::Match { len } => {
                for _ in 0..len.get() {
                    if c_pos < c_len && q_pos < query.len() {
                        out_row[c_pos] = query[q_pos].as_u8();
                    }
                    q_pos += 1;
                    c_pos += 1;
                }
            }
            DeltaOp::Substitute { ranks } => {
                for _ in 0..ranks.len() {
                    if c_pos < c_len && q_pos < query.len() {
                        out_row[c_pos] = query[q_pos].as_u8();
                    }
                    q_pos += 1;
                    c_pos += 1;
                }
            }
            DeltaOp::Insert { residues } => {
                c_pos += residues.len();
            }
            DeltaOp::Delete { len } => {
                q_pos += len.get() as usize;
            }
        }
    }
}

fn count_row_matches_to_centroid(row: &[u8], centroid: &[Residue]) -> (usize, usize) {
    let mut matches = 0usize;
    let mut aligned = 0usize;
    for (&b, &c_aa) in row.iter().zip(centroid) {
        if b != CENTROID_GAP_BYTE {
            aligned += 1;
            if b == c_aa.as_u8() {
                matches += 1;
            }
        }
    }
    (matches, aligned)
}

fn extract_selected_col_residue(
    aligned_matrix: &[u8],
    row_idx: usize,
    c_len: usize,
    selected_col: Option<CentroidCol0>,
) -> Option<Residue> {
    let col = selected_col?.as_usize();
    if col >= c_len {
        return None;
    }
    let byte = *aligned_matrix.get(row_idx * c_len + col)?;
    Residue::from_u8(byte)
}

fn format_taxon_label(meta_idx: &MetadataIndex, tax_id: Option<TaxId>) -> String {
    tax_id.map_or_else(
        || "Unclassified".to_owned(),
        |tid| meta_idx.taxon_display_label(tid),
    )
}
