//! Neighbor-Joining, UPGMA & Post-Order CSR Clade Partition Solvers (`pvault_query::reader::tree::nj_upgma`).

use super::sampling::SamplingPartition;
use super::{MAX_EVOLUTIONARY_DISTANCE, TreeNode, TreeNodeId, TreeNodeKind};
use pvault_core::types::{Percentage, SeqId, TaxId};

pub(super) fn assemble_two_leaf_tree(
    nodes: &mut Vec<TreeNode>,
    dist_slab: &[f32],
    max_nodes: usize,
) -> TreeNodeId {
    let d01 = sanitize_branch_len(dist_slab[1]);
    let half = (d01 * 0.5).clamp(0.0, MAX_EVOLUTIONARY_DISTANCE);
    let root_id = TreeNodeId::new(2).unwrap_or(TreeNodeId::ROOT_ZERO);
    let id0 = TreeNodeId::new(0).unwrap_or(TreeNodeId::ROOT_ZERO);
    let id1 = TreeNodeId::new(1).unwrap_or(TreeNodeId::ROOT_ZERO);
    let _ = max_nodes;

    nodes[0].parent = Some(root_id);
    nodes[0].branch_length = half;
    nodes[1].parent = Some(root_id);
    nodes[1].branch_length = half;

    nodes.push(TreeNode {
        node_id: root_id,
        parent: None,
        left_child: Some(id0),
        right_child: Some(id1),
        branch_length: 0.0,
        distance_from_root: 0.0,
        leaf_span_start: 0,
        leaf_span_len: 2,
        represented_seq_count: nodes[0].represented_seq_count + nodes[1].represented_seq_count,
        kind: TreeNodeKind::Internal {
            dominant_tax_id: None,
            dominant_taxon_label: String::new(),
            mean_pct_id: Percentage::FULL,
        },
    });

    root_id
}

fn find_best_nj_pair(
    active: &[usize],
    dist_slab: &[f32],
    row_sums: &[f32],
    max_nodes: usize,
) -> (usize, usize) {
    let n = active.len();
    let r_minus_2 = (n as f32) - 2.0;
    let mut best_pair = (0usize, 1usize);
    let mut best_q = f32::INFINITY;
    for a_idx in 0..n {
        let u = active[a_idx];
        let u_row = &dist_slab[u * max_nodes..];
        let r_u = row_sums[u];
        for (offset, &v) in active[a_idx + 1..].iter().enumerate() {
            let d_uv = u_row[v];
            let q = r_minus_2 * d_uv - r_u - row_sums[v];
            if q < best_q {
                best_q = q;
                best_pair = (a_idx, a_idx + 1 + offset);
            }
        }
    }
    best_pair
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "max_nodes <= 1023 (< TreeNodeId::MAX_NODES)"
)]
fn push_internal_merge_node(
    nodes: &mut Vec<TreeNode>,
    u: usize,
    v: usize,
    b_u: f32,
    b_v: f32,
) -> (usize, TreeNodeId) {
    let w = nodes.len();
    let w_id = TreeNodeId::new(w as u16).unwrap_or(TreeNodeId::ROOT_ZERO);
    let u_id = TreeNodeId::new(u as u16).unwrap_or(TreeNodeId::ROOT_ZERO);
    let v_id = TreeNodeId::new(v as u16).unwrap_or(TreeNodeId::ROOT_ZERO);

    nodes[u].parent = Some(w_id);
    nodes[u].branch_length = b_u;
    nodes[v].parent = Some(w_id);
    nodes[v].branch_length = b_v;

    nodes.push(TreeNode {
        node_id: w_id,
        parent: None,
        left_child: Some(u_id),
        right_child: Some(v_id),
        branch_length: 0.0,
        distance_from_root: 0.0,
        leaf_span_start: 0,
        leaf_span_len: 0,
        represented_seq_count: 0,
        kind: TreeNodeKind::Internal {
            dominant_tax_id: None,
            dominant_taxon_label: String::new(),
            mean_pct_id: Percentage::FULL,
        },
    });
    (w, w_id)
}

pub(super) fn assemble_neighbor_joining(
    nodes: &mut Vec<TreeNode>,
    dist_slab: &mut [f32],
    total_leaves: usize,
    max_nodes: usize,
) -> TreeNodeId {
    let mut active: Vec<usize> = (0..total_leaves).collect();
    let mut max_tip_depth = vec![0.0f32; max_nodes];
    let mut row_sums_f64 = vec![0.0f64; max_nodes];
    let mut row_sums = vec![0.0f32; max_nodes];

    for &u in &active {
        let mut sum = 0.0f64;
        for &v in &active {
            if u != v {
                sum += f64::from(dist_slab[u * max_nodes + v]);
            }
        }
        row_sums_f64[u] = sum;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "f64 accumulator narrowed to f32 row_sums for NJ Q-criterion"
        )]
        {
            row_sums[u] = sum as f32;
        }
    }

    while active.len() > 2 {
        let r = active.len() as f32;
        let best_pair = find_best_nj_pair(&active, dist_slab, &row_sums, max_nodes);
        let u = active[best_pair.0];
        let v = active[best_pair.1];
        let d_uv = sanitize_branch_len(dist_slab[u * max_nodes + v]);
        let delta = (row_sums[u] - row_sums[v]) / (2.0 * (r - 2.0));
        let mut b_u = 0.5 * d_uv + delta;
        let mut b_v = d_uv - b_u;
        if b_u < 0.0 {
            b_v = (b_v + b_u).max(0.0);
            b_u = 0.0;
        } else if b_v < 0.0 {
            b_u = (b_u + b_v).max(0.0);
            b_v = 0.0;
        }
        b_u = sanitize_branch_len(b_u);
        b_v = sanitize_branch_len(b_v);

        let (w, _) = push_internal_merge_node(nodes, u, v, b_u, b_v);
        max_tip_depth[w] = (max_tip_depth[u] + b_u).max(max_tip_depth[v] + b_v);

        active.remove(best_pair.1);
        active[best_pair.0] = w;

        let mut w_sum = 0.0f64;
        for &k in &active {
            if k == w {
                continue;
            }
            let d_uk = dist_slab[u * max_nodes + k];
            let d_vk = dist_slab[v * max_nodes + k];
            let d_wk = sanitize_branch_len(0.5 * (d_uk + d_vk - d_uv));
            dist_slab[w * max_nodes + k] = d_wk;
            dist_slab[k * max_nodes + w] = d_wk;
            row_sums_f64[k] += f64::from(d_wk) - f64::from(d_uk) - f64::from(d_vk);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "f64 accumulator narrowed to f32 row_sums for NJ Q-criterion"
            )]
            {
                row_sums[k] = row_sums_f64[k] as f32;
            }
            w_sum += f64::from(d_wk);
        }
        row_sums_f64[w] = w_sum;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "f64 accumulator narrowed to f32 row_sums for NJ Q-criterion"
        )]
        {
            row_sums[w] = w_sum as f32;
        }
    }

    let u = active[0];
    let v = active[1];
    let d_uv = sanitize_branch_len(dist_slab[u * max_nodes + v]);
    let total_span = max_tip_depth[u] + max_tip_depth[v] + d_uv;
    let half_span = total_span * 0.5;
    let b_u = sanitize_branch_len((half_span - max_tip_depth[u]).clamp(0.0, d_uv));
    let b_v = sanitize_branch_len((d_uv - b_u).max(0.0));

    push_internal_merge_node(nodes, u, v, b_u, b_v).1
}

pub(super) fn assemble_upgma(
    nodes: &mut Vec<TreeNode>,
    dist_slab: &mut [f32],
    total_leaves: usize,
    max_nodes: usize,
) -> TreeNodeId {
    let mut active: Vec<usize> = (0..total_leaves).collect();
    let mut cluster_weight = vec![1.0f32; max_nodes];
    let mut node_height = vec![0.0f32; max_nodes];

    while active.len() > 1 {
        let mut best_pair = (0usize, 1usize);
        let mut best_d = f32::INFINITY;
        for (a_idx, &u) in active.iter().enumerate() {
            for (b_idx, &v) in active.iter().enumerate().skip(a_idx + 1) {
                let d_uv = dist_slab[u * max_nodes + v];
                if d_uv < best_d {
                    best_d = d_uv;
                    best_pair = (a_idx, b_idx);
                }
            }
        }

        let u = active[best_pair.0];
        let v = active[best_pair.1];
        let d_uv = sanitize_branch_len(dist_slab[u * max_nodes + v]);
        let h_w = (d_uv * 0.5).max(node_height[u]).max(node_height[v]);
        let b_u = sanitize_branch_len(h_w - node_height[u]);
        let b_v = sanitize_branch_len(h_w - node_height[v]);

        let (w, _) = push_internal_merge_node(nodes, u, v, b_u, b_v);
        node_height[w] = h_w;
        cluster_weight[w] = cluster_weight[u] + cluster_weight[v];

        let w_u = cluster_weight[u];
        let w_v = cluster_weight[v];
        let w_sum = w_u + w_v;

        active.remove(best_pair.1);
        active[best_pair.0] = w;

        for &k in &active {
            if k == w {
                continue;
            }
            let d_uk = dist_slab[u * max_nodes + k];
            let d_vk = dist_slab[v * max_nodes + k];
            let d_wk = sanitize_branch_len((d_uk * w_u + d_vk * w_v) / w_sum);
            dist_slab[w * max_nodes + k] = d_wk;
            dist_slab[k * max_nodes + w] = d_wk;
        }
    }

    let root_idx = active[0];
    u16::try_from(root_idx)
        .ok()
        .and_then(TreeNodeId::new)
        .unwrap_or(TreeNodeId::ROOT_ZERO)
}

#[inline]
fn sanitize_branch_len(val: f32) -> f32 {
    if val.is_nan() || val <= 0.0 {
        0.0
    } else {
        val.min(MAX_EVOLUTIONARY_DISTANCE)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "postorder_leaves <= 512 and leaf_member_seq_ids <= cluster member_count (u32)"
)]
pub(super) fn finalize_tree_topology_and_csr(
    root: TreeNodeId,
    nodes: &mut [TreeNode],
    partition: &SamplingPartition,
) -> (Vec<TreeNodeId>, Vec<u32>, Vec<u32>) {
    let n_nodes = nodes.len();
    let mut subtree_leaves = vec![1u16; n_nodes];
    let mut min_seq_id = vec![u32::MAX; n_nodes];

    for (idx, node) in nodes.iter().enumerate() {
        if let TreeNodeKind::Leaf(ref meta) = node.kind {
            min_seq_id[idx] = meta.seq_id.map_or(u32::MAX - 1, SeqId::get);
        }
    }

    let postorder_nodes = collect_postorder_nodes(root, nodes);
    for &nid in &postorder_nodes {
        let u = nid.as_usize();
        if let (Some(l), Some(r)) = (nodes[u].left_child, nodes[u].right_child) {
            let lu = l.as_usize();
            let ru = r.as_usize();
            subtree_leaves[u] = subtree_leaves[lu].saturating_add(subtree_leaves[ru]);
            min_seq_id[u] = min_seq_id[lu].min(min_seq_id[ru]);
            if (subtree_leaves[lu], min_seq_id[lu]) > (subtree_leaves[ru], min_seq_id[ru]) {
                nodes[u].left_child = Some(r);
                nodes[u].right_child = Some(l);
            }
        }
    }

    let ordered_postorder = collect_postorder_nodes(root, nodes);
    let mut postorder_leaves = Vec::new();
    for &nid in &ordered_postorder {
        let u = nid.as_usize();
        if matches!(nodes[u].kind, TreeNodeKind::Leaf(_)) {
            let leaf_pos = postorder_leaves.len() as u16;
            nodes[u].leaf_span_start = leaf_pos;
            nodes[u].leaf_span_len = 1;
            postorder_leaves.push(nid);
        } else if let (Some(l), Some(r)) = (nodes[u].left_child, nodes[u].right_child) {
            let lu = l.as_usize();
            let ru = r.as_usize();
            nodes[u].leaf_span_start = nodes[lu].leaf_span_start;
            nodes[u].leaf_span_len = nodes[lu]
                .leaf_span_len
                .saturating_add(nodes[ru].leaf_span_len);
        }
    }

    let bio_rep_count = partition.reps.len();
    let mut leaf_member_offsets = Vec::with_capacity(postorder_leaves.len() + 1);
    let mut leaf_member_seq_ids = Vec::with_capacity(partition.init_seq_ids.len());
    leaf_member_offsets.push(0);

    for &leaf_nid in &postorder_leaves {
        let orig_idx = leaf_nid.as_usize();
        if orig_idx < bio_rep_count {
            let start = partition.init_offsets[orig_idx] as usize;
            let end = partition.init_offsets[orig_idx + 1] as usize;
            leaf_member_seq_ids.extend_from_slice(&partition.init_seq_ids[start..end]);
        }
        leaf_member_offsets.push(leaf_member_seq_ids.len() as u32);
    }

    populate_internal_node_summaries(
        &ordered_postorder,
        &postorder_leaves,
        nodes,
        &leaf_member_offsets,
    );
    populate_distances_from_root(root, nodes);

    (postorder_leaves, leaf_member_offsets, leaf_member_seq_ids)
}

fn collect_postorder_nodes(root: TreeNodeId, nodes: &[TreeNode]) -> Vec<TreeNodeId> {
    let mut stack = vec![(root, false)];
    let mut out = Vec::with_capacity(nodes.len());
    while let Some((nid, visited)) = stack.pop() {
        if visited {
            out.push(nid);
        } else {
            stack.push((nid, true));
            let node = &nodes[nid.as_usize()];
            if let Some(r) = node.right_child {
                stack.push((r, false));
            }
            if let Some(l) = node.left_child {
                stack.push((l, false));
            }
        }
    }
    out
}

/// Bottom-up post-order subtree weight accumulator.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct SubtreeWeightSummary {
    weighted_pct_sum: u64,
    total_weight: u64,
}

impl SubtreeWeightSummary {
    #[inline]
    const fn combine(self, other: Self) -> Self {
        Self {
            weighted_pct_sum: self.weighted_pct_sum + other.weighted_pct_sum,
            total_weight: self.total_weight + other.total_weight,
        }
    }
}

fn populate_internal_node_summaries(
    ordered_postorder: &[TreeNodeId],
    postorder_leaves: &[TreeNodeId],
    nodes: &mut [TreeNode],
    leaf_member_offsets: &[u32],
) {
    let mut summaries = vec![SubtreeWeightSummary::default(); nodes.len()];
    let mut tax_tally: Vec<(Option<TaxId>, usize, u32)> = Vec::new();

    for &nid in ordered_postorder {
        let u = nid.as_usize();
        let start_leaf = nodes[u].leaf_span_start as usize;
        let end_leaf = start_leaf + (nodes[u].leaf_span_len as usize);
        let rep_seq_count =
            leaf_member_offsets[end_leaf].saturating_sub(leaf_member_offsets[start_leaf]);
        nodes[u].represented_seq_count = rep_seq_count;

        match nodes[u].kind {
            TreeNodeKind::Leaf(ref lmeta) => {
                let w = u64::from(rep_seq_count.max(1));
                summaries[u] = SubtreeWeightSummary {
                    weighted_pct_sum: u64::from(lmeta.pct_id_to_centroid.get()) * w,
                    total_weight: w,
                };
            }
            TreeNodeKind::Internal { .. } => {
                let l_sum = nodes[u]
                    .left_child
                    .map_or_else(SubtreeWeightSummary::default, |l| summaries[l.as_usize()]);
                let r_sum = nodes[u]
                    .right_child
                    .map_or_else(SubtreeWeightSummary::default, |r| summaries[r.as_usize()]);
                let combined = l_sum.combine(r_sum);
                summaries[u] = combined;

                tax_tally.clear();
                for &leaf_nid in &postorder_leaves[start_leaf..end_leaf] {
                    let leaf_idx = leaf_nid.as_usize();
                    if let TreeNodeKind::Leaf(ref lmeta) = nodes[leaf_idx].kind {
                        let w = nodes[leaf_idx].represented_seq_count.max(1);
                        if let Some(entry) = tax_tally.iter_mut().find(|t| {
                            t.0 == lmeta.tax_id
                                && matches!(
                                    nodes[t.1].kind,
                                    TreeNodeKind::Leaf(ref prev) if prev.taxon_label == lmeta.taxon_label
                                )
                        }) {
                            entry.2 = entry.2.saturating_add(w);
                        } else {
                            tax_tally.push((lmeta.tax_id, leaf_idx, w));
                        }
                    }
                }

                let mut best_tax: Option<(TaxId, usize, u32)> = None;
                for &(tid_opt, leaf_idx, count) in &tax_tally {
                    if best_tax.as_ref().is_none_or(|b| count > b.2) {
                        if let Some(tid) = tid_opt {
                            best_tax = Some((tid, leaf_idx, count));
                        } else if best_tax.is_none() {
                            best_tax = TaxId::new(0).map(|z| (z, leaf_idx, count));
                        }
                    }
                }

                let mean_pct = (combined.weighted_pct_sum + combined.total_weight / 2)
                    .checked_div(combined.total_weight)
                    .map_or(100, |v| v.min(100) as u8);
                let (dominant_tax_id, dominant_taxon_label) = match best_tax {
                    Some((tid, leaf_idx, _)) => {
                        let lbl = match nodes[leaf_idx].kind {
                            TreeNodeKind::Leaf(ref lmeta) => lmeta.taxon_label.clone(),
                            TreeNodeKind::Internal { .. } => "Unclassified".to_owned(),
                        };
                        if tid.get() > 0 {
                            (Some(tid), lbl)
                        } else {
                            (None, lbl)
                        }
                    }
                    None => (None, "Unclassified".to_owned()),
                };

                nodes[u].kind = TreeNodeKind::Internal {
                    dominant_tax_id,
                    dominant_taxon_label,
                    mean_pct_id: Percentage::clamped(mean_pct),
                };
            }
        }
    }
}

fn populate_distances_from_root(root: TreeNodeId, nodes: &mut [TreeNode]) {
    nodes[root.as_usize()].branch_length = 0.0;
    nodes[root.as_usize()].distance_from_root = 0.0;
    let mut stack = vec![root];
    while let Some(nid) = stack.pop() {
        let base_dist = nodes[nid.as_usize()].distance_from_root;
        let left = nodes[nid.as_usize()].left_child;
        let right = nodes[nid.as_usize()].right_child;
        if let Some(l) = left {
            let lu = l.as_usize();
            nodes[lu].distance_from_root = base_dist + nodes[lu].branch_length;
            stack.push(l);
        }
        if let Some(r) = right {
            let ru = r.as_usize();
            nodes[ru].distance_from_root = base_dist + nodes[ru].branch_length;
            stack.push(r);
        }
    }
}
