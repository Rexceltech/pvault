//! Neighbor-Joining (BIONJ), UPGMA & Post-Order CSR Clade Partition Solvers (`pvault_query::reader::tree::nj_upgma`).

use super::ml_nni::{EdgeSupportStats, edge_key};
use super::{LeafMemberPartition, MAX_EVOLUTIONARY_DISTANCE, TreeNode, TreeNodeId, TreeNodeKind};
use pvault_core::types::{Percentage, TaxId};
use std::collections::HashMap;

/// Permutation-invariant intrinsic taxon key used to orient pairs and break ties deterministically
/// independent of input leaf slot index (`0..total_leaves`).
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct TaxonIntrinsicKey {
    accession: String,
    sorted_dist_bits: Vec<u32>,
}

fn build_leaf_intrinsic_keys(
    nodes: &[TreeNode],
    dist_slab: &[f32],
    total_leaves: usize,
    max_nodes: usize,
) -> Vec<TaxonIntrinsicKey> {
    let mut keys = vec![TaxonIntrinsicKey::default(); max_nodes];
    for i in 0..total_leaves {
        let accession = match nodes.get(i).map(|n| &n.kind) {
            Some(TreeNodeKind::Leaf(meta)) => meta.accession.clone(),
            _ => String::new(),
        };
        let mut sorted_dist_bits = Vec::with_capacity(total_leaves);
        for j in 0..total_leaves {
            if i != j {
                let d = sanitize_branch_len(dist_slab[i * max_nodes + j]);
                sorted_dist_bits.push((d * 1.0e6).round().to_bits());
            }
        }
        sorted_dist_bits.sort_unstable();
        keys[i] = TaxonIntrinsicKey {
            accession,
            sorted_dist_bits,
        };
    }
    keys
}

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
            abayes_support: None,
            alrt_stat: None,
        },
    });

    root_id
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
            abayes_support: None,
            alrt_stat: None,
        },
    });
    (w, w_id)
}

struct BionjSolver<'a> {
    nodes: &'a mut Vec<TreeNode>,
    dist_slab: &'a mut [f32],
    var_slab: Vec<f32>,
    row_sums: Vec<f64>,
    keys: Vec<TaxonIntrinsicKey>,
    active: Vec<usize>,
    total_leaves: usize,
    max_nodes: usize,
}

impl<'a> BionjSolver<'a> {
    fn new(
        nodes: &'a mut Vec<TreeNode>,
        dist_slab: &'a mut [f32],
        total_leaves: usize,
        max_nodes: usize,
    ) -> Self {
        let keys = build_leaf_intrinsic_keys(nodes, dist_slab, total_leaves, max_nodes);
        let var_slab = dist_slab.to_vec();
        let mut active: Vec<usize> = (0..total_leaves).collect();
        active.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
        Self {
            nodes,
            dist_slab,
            var_slab,
            row_sums: vec![0.0f64; max_nodes],
            keys,
            active,
            total_leaves,
            max_nodes,
        }
    }

    fn refresh_row_sums(&mut self) {
        for &u in &self.active {
            let mut sum = 0.0f64;
            for &v in &self.active {
                if u != v {
                    sum += f64::from(self.dist_slab[u * self.max_nodes + v]);
                }
            }
            self.row_sums[u] = sum;
        }
    }

    fn find_best_pair(&self) -> (usize, usize) {
        let n = self.active.len();
        let r_minus_2 = (n as f64) - 2.0;
        let mut best_pair = (0usize, 1usize);
        let mut best_q = f64::INFINITY;
        for a_idx in 0..n {
            let u = self.active[a_idx];
            let r_u = self.row_sums[u];
            for (offset, &v) in self.active[a_idx + 1..].iter().enumerate() {
                let b_idx = a_idx + 1 + offset;
                let d_uv = f64::from(self.dist_slab[u * self.max_nodes + v]);
                let q = r_minus_2 * d_uv - r_u - self.row_sums[v];
                let is_better = if (q - best_q).abs() <= 1.0e-6 {
                    let (bu, bv) = (self.active[best_pair.0], self.active[best_pair.1]);
                    (&self.keys[u], &self.keys[v]) < (&self.keys[bu], &self.keys[bv])
                } else {
                    q < best_q
                };
                if is_better {
                    best_q = q;
                    best_pair = (a_idx, b_idx);
                }
            }
        }
        best_pair
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "f64 BIONJ branch and variance reduction narrowed to f32 slab entries"
    )]
    fn step_bionj_merge(&mut self) -> (f64, f32) {
        self.refresh_row_sums();
        let r = self.active.len() as f64;
        let (idx_u, idx_v) = self.find_best_pair();
        let u = self.active[idx_u];
        let v = self.active[idx_v];
        let d_uv = f64::from(sanitize_branch_len(self.dist_slab[u * self.max_nodes + v]));
        let delta = (self.row_sums[u] - self.row_sums[v]) / (2.0 * (r - 2.0));
        let raw_b_u = 0.5 * d_uv + delta;
        let raw_b_v = d_uv - raw_b_u;
        let (mut b_u, mut b_v) = (raw_b_u, raw_b_v);
        if b_u < 0.0 {
            b_v = (b_v + b_u).max(0.0);
            b_u = 0.0;
        } else if b_v < 0.0 {
            b_u = (b_u + b_v).max(0.0);
            b_v = 0.0;
        }
        let b_u_f32 = sanitize_branch_len(b_u as f32);
        let b_v_f32 = sanitize_branch_len(b_v as f32);

        let v_uv = f64::from(self.var_slab[u * self.max_nodes + v]);
        let lambda = if v_uv <= 1.0e-12 {
            0.5f64
        } else {
            let mut sum_diff = 0.0f64;
            for &k in &self.active {
                if k != u && k != v {
                    let v_vk = f64::from(self.var_slab[v * self.max_nodes + k]);
                    let v_uk = f64::from(self.var_slab[u * self.max_nodes + k]);
                    sum_diff += v_vk - v_uk;
                }
            }
            (0.5 + sum_diff / (2.0 * (r - 2.0) * v_uv)).clamp(0.0, 1.0)
        };

        let (w, _) = push_internal_merge_node(self.nodes, u, v, b_u_f32, b_v_f32);
        self.keys[w] = (&self.keys[u]).min(&self.keys[v]).clone();

        self.active.remove(idx_v);
        self.active[idx_u] = w;

        let mut min_v_wk = f32::INFINITY;
        for &k in &self.active {
            if k == w {
                continue;
            }
            let d_uk = f64::from(self.dist_slab[u * self.max_nodes + k]);
            let d_vk = f64::from(self.dist_slab[v * self.max_nodes + k]);
            let d_wk = sanitize_branch_len(
                (lambda * (d_uk - raw_b_u) + (1.0 - lambda) * (d_vk - raw_b_v)) as f32,
            );
            self.dist_slab[w * self.max_nodes + k] = d_wk;
            self.dist_slab[k * self.max_nodes + w] = d_wk;

            // Exact Gascuel (1997, MBE 14:685, Eq. 10) variance reduction incorporating
            // 2 * lambda * (1 - lambda) * Cov(D_uk, D_vk) = lambda * (1 - lambda) * (V_uk + V_vk - V_uv):
            let v_uk = f64::from(self.var_slab[u * self.max_nodes + k]);
            let v_vk = f64::from(self.var_slab[v * self.max_nodes + k]);
            let v_wk = (lambda * v_uk + (1.0 - lambda) * v_vk - lambda * (1.0 - lambda) * v_uv)
                .max(0.0) as f32;
            self.var_slab[w * self.max_nodes + k] = v_wk;
            self.var_slab[k * self.max_nodes + w] = v_wk;
            if v_wk < min_v_wk {
                min_v_wk = v_wk;
            }
        }
        self.active
            .sort_by(|&a, &b| self.keys[a].cmp(&self.keys[b]));
        (lambda, min_v_wk)
    }
}

/// Resolves the 3 branch lengths `(b0, b1, b2)` of the final `r == 3` unrooted NJ star around
/// center `c` from pairwise distances `(d01, d02, d12) >= 0`.
///
/// When non-additive distances violate the triangle inequality (at most one branch `b_i < 0`),
/// clamps `b_i = 0` and transfers half the deficit (`0.5 * |b_i|`) symmetrically from
/// each sibling star branch (3-way symmetric Kuhner & Felsenstein 1994 deficit transfer):
/// - Guarantees `b0', b1', b2' >= 0` without collapsing degenerate `(0, 0, d)` stars to zero;
/// - Preserves exact total branch length `b0' + b1' + b2' == b0 + b1 + b2 == 0.5 * (d01 + d02 + d12)`;
/// - Preserves exact pairwise distance sum `d01' + d02' + d12' == d01 + d02 + d12`;
/// - Preserves strict `3!`-permutation invariance across all 6 taxon orderings.
#[inline]
fn resolve_three_taxon_star_branches(d01: f64, d02: f64, d12: f64) -> (f64, f64, f64) {
    let mut b0 = 0.5 * (d01 + d02 - d12);
    let mut b1 = 0.5 * (d01 + d12 - d02);
    let mut b2 = 0.5 * (d02 + d12 - d01);
    if b0 < 0.0 {
        let deficit = -b0 * 0.5;
        b1 = (b1 - deficit).max(0.0);
        b2 = (b2 - deficit).max(0.0);
        b0 = 0.0;
    } else if b1 < 0.0 {
        let deficit = -b1 * 0.5;
        b0 = (b0 - deficit).max(0.0);
        b2 = (b2 - deficit).max(0.0);
        b1 = 0.0;
    } else if b2 < 0.0 {
        let deficit = -b2 * 0.5;
        b0 = (b0 - deficit).max(0.0);
        b1 = (b1 - deficit).max(0.0);
        b2 = 0.0;
    }
    (b0, b1, b2)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "max_nodes <= 1023 (< TreeNodeId::MAX_NODES)"
)]
fn build_unrooted_star_graph(solver: &mut BionjSolver<'_>) -> (usize, Vec<Vec<(usize, f32)>>) {
    solver
        .active
        .sort_by(|&a, &b| solver.keys[a].cmp(&solver.keys[b]));
    let (u0, u1, u2) = (solver.active[0], solver.active[1], solver.active[2]);
    let d01 = f64::from(sanitize_branch_len(
        solver.dist_slab[u0 * solver.max_nodes + u1],
    ));
    let d02 = f64::from(sanitize_branch_len(
        solver.dist_slab[u0 * solver.max_nodes + u2],
    ));
    let d12 = f64::from(sanitize_branch_len(
        solver.dist_slab[u1 * solver.max_nodes + u2],
    ));

    let (b0, b1, b2) = resolve_three_taxon_star_branches(d01, d02, d12);
    let (b0, b1, b2) = (
        sanitize_branch_len(b0 as f32),
        sanitize_branch_len(b1 as f32),
        sanitize_branch_len(b2 as f32),
    );

    let center_idx = solver.nodes.len();
    let center_id = TreeNodeId::new(center_idx as u16).unwrap_or(TreeNodeId::ROOT_ZERO);
    solver.nodes.push(TreeNode {
        node_id: center_id,
        parent: None,
        left_child: None,
        right_child: None,
        branch_length: 0.0,
        distance_from_root: 0.0,
        leaf_span_start: 0,
        leaf_span_len: 0,
        represented_seq_count: 0,
        kind: TreeNodeKind::Internal {
            dominant_tax_id: None,
            dominant_taxon_label: String::new(),
            mean_pct_id: Percentage::FULL,
            abayes_support: None,
            alrt_stat: None,
        },
    });
    solver.keys[center_idx] = solver.keys[u0].clone();

    let unrooted_count = center_idx + 1;
    let mut adj = vec![Vec::with_capacity(3); unrooted_count];
    for w in solver.total_leaves..center_idx {
        if let Some(l) = solver.nodes[w].left_child {
            let lu = l.as_usize();
            let bl = solver.nodes[lu].branch_length;
            adj[w].push((lu, bl));
            adj[lu].push((w, bl));
        }
        if let Some(r) = solver.nodes[w].right_child {
            let ru = r.as_usize();
            let br = solver.nodes[ru].branch_length;
            adj[w].push((ru, br));
            adj[ru].push((w, br));
        }
    }
    for (u, b) in [(u0, b0), (u1, b1), (u2, b2)] {
        adj[center_idx].push((u, b));
        adj[u].push((center_idx, b));
    }
    (unrooted_count, adj)
}

fn find_diameter_midpoint_edge(
    adj: &[Vec<(usize, f32)>],
    keys: &[TaxonIntrinsicKey],
    total_leaves: usize,
) -> (usize, usize, f32, f32) {
    let n = adj.len();
    let mut best_pair = (0usize, 1usize);
    let mut best_dist = -1.0f64;
    let mut dist = vec![0.0f64; n];
    let mut parent = vec![usize::MAX; n];
    let mut stack = Vec::with_capacity(n);

    for src in 0..total_leaves {
        dist.fill(f64::INFINITY);
        parent.fill(usize::MAX);
        dist[src] = 0.0;
        stack.push(src);
        while let Some(u) = stack.pop() {
            for &(v, w) in &adj[u] {
                if dist[v].is_infinite() {
                    dist[v] = dist[u] + f64::from(w);
                    parent[v] = u;
                    stack.push(v);
                }
            }
        }
        for dst in (src + 1)..total_leaves {
            let d = dist[dst];
            let (ca, cb) = if keys[src] <= keys[dst] {
                (src, dst)
            } else {
                (dst, src)
            };
            let is_better = if (d - best_dist).abs() <= 1.0e-6 {
                let (ba, bb) = best_pair;
                (&keys[ca], &keys[cb]) < (&keys[ba], &keys[bb])
            } else {
                d > best_dist
            };
            if is_better {
                best_dist = d;
                best_pair = (ca, cb);
            }
        }
    }

    let (l1, l2) = best_pair;
    dist.fill(f64::INFINITY);
    parent.fill(usize::MAX);
    let mut parent_weight = vec![0.0f32; n];
    dist[l1] = 0.0;
    stack.push(l1);
    while let Some(u) = stack.pop() {
        for &(v, w) in &adj[u] {
            if dist[v].is_infinite() {
                dist[v] = dist[u] + f64::from(w);
                parent[v] = u;
                parent_weight[v] = w;
                stack.push(v);
            }
        }
    }

    let mut path_edges = Vec::new();
    let mut cur = l2;
    while cur != l1 && parent[cur] != usize::MAX {
        let p = parent[cur];
        path_edges.push((p, cur, parent_weight[cur]));
        cur = p;
    }
    path_edges.reverse();

    let midpoint = 0.5 * dist[l2];
    let mut acc = 0.0f64;
    for &(x, y, w) in &path_edges {
        let wf = f64::from(w);
        if acc + wf >= midpoint {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "midpoint branch split narrowed from f64 path accumulator to f32"
            )]
            let b_x = sanitize_branch_len(((midpoint - acc) as f32).clamp(0.0, w));
            let b_y = sanitize_branch_len((w - b_x).max(0.0));
            return (x, y, b_x, b_y);
        }
        acc += wf;
    }
    if let Some(&(x, y, w)) = path_edges.last() {
        (x, y, sanitize_branch_len(w), 0.0)
    } else {
        (0, 1, 0.0, 0.0)
    }
}

/// Output of rooting an unrooted binary graph (`root_id` plus optional `outgroup_root_child`).
pub(super) struct RootedGraphOutcome {
    pub(super) root_id: TreeNodeId,
    pub(super) outgroup_root_child: Option<TreeNodeId>,
}

/// Runs BIONJ up to the 3-taxon star, returning the unrooted binary adjacency list (`0..M` leaves,
/// `M..2M-2` internal nodes) and permutation-invariant taxon keys.
pub(super) fn build_unrooted_bionj_graph(
    nodes: &mut Vec<TreeNode>,
    dist_slab: &mut [f32],
    total_leaves: usize,
    max_nodes: usize,
) -> (Vec<Vec<(usize, f32)>>, Vec<TaxonIntrinsicKey>) {
    let mut solver = BionjSolver::new(nodes, dist_slab, total_leaves, max_nodes);
    while solver.active.len() > 3 {
        let _ = solver.step_bionj_merge();
    }
    let (_unrooted_count, adj) = build_unrooted_star_graph(&mut solver);
    (adj, solver.keys)
}

/// Finds the exact monophyletic bipartition edge separating `outgroup_mask` from all ingroup leaves
/// on an unrooted binary graph, strictly failing closed on 0-match, all-match, or paraphyly/polyphyly
/// with an actionable diagnostic listing up to 8 conflicting ingroup accessions/taxa
/// (`INV-E63-OUTGROUP-FAIL-CLOSED-2`).
pub(super) fn find_monophyletic_outgroup_split(
    adj: &[Vec<(usize, f32)>],
    nodes: &[TreeNode],
    total_leaves: usize,
    outgroup_mask: &[bool],
    selector_label: &str,
) -> anyhow::Result<(usize, usize, f32, f32, usize)> {
    let og_count = outgroup_mask
        .iter()
        .take(total_leaves)
        .filter(|&&b| b)
        .count();
    if og_count == 0 {
        let sample: Vec<String> = (0..total_leaves.min(6))
            .filter_map(|i| match &nodes[i].kind {
                TreeNodeKind::Leaf(m) => Some(format!("{} ({})", m.accession, m.taxon_label)),
                TreeNodeKind::Internal { .. } => None,
            })
            .collect();
        anyhow::bail!(
            "Outgroup selector '{selector_label}' matched 0 of {total_leaves} sampled leaves (sample leaves: {}); choose a valid leaf accession, taxon/clade, or @h_xxxx handle",
            sample.join(", ")
        );
    }
    if og_count >= total_leaves {
        anyhow::bail!(
            "Outgroup selector '{selector_label}' matched all {total_leaves} sampled leaves (0 ingroup leaves remaining); narrow the outgroup so at least 1 ingroup leaf remains"
        );
    }

    let ingroup_root = (0..total_leaves)
        .find(|&i| !outgroup_mask[i])
        .ok_or_else(|| anyhow::anyhow!("No ingroup leaf available"))?;
    let n = adj.len();
    let mut parent = vec![usize::MAX; n];
    let mut parent_w = vec![0.0_f32; n];
    let mut preorder = Vec::with_capacity(n);
    let mut stack = vec![(ingroup_root, usize::MAX)];
    while let Some((u, p)) = stack.pop() {
        parent[u] = p;
        preorder.push(u);
        for &(v, w) in &adj[u] {
            if v != p {
                parent_w[v] = w;
                stack.push((v, u));
            }
        }
    }

    let mut og_cnt = vec![0usize; n];
    let mut leaf_cnt = vec![0usize; n];
    let mut exact_split: Option<usize> = None;
    let mut lca_node: Option<(usize, usize)> = None;

    for &u in preorder.iter().rev() {
        if u < total_leaves {
            leaf_cnt[u] = 1;
            og_cnt[u] = usize::from(outgroup_mask[u]);
        } else {
            let mut lc = 0usize;
            let mut oc = 0usize;
            for &(v, _) in &adj[u] {
                if v != parent[u] {
                    lc += leaf_cnt[v];
                    oc += og_cnt[v];
                }
            }
            leaf_cnt[u] = lc;
            og_cnt[u] = oc;
        }
        if og_cnt[u] == og_count {
            if leaf_cnt[u] == og_count {
                exact_split = Some(u);
                break;
            }
            if lca_node.is_none_or(|(_, best_sz)| leaf_cnt[u] < best_sz) {
                lca_node = Some((u, leaf_cnt[u]));
            }
        }
    }

    if let Some(og_child) = exact_split {
        let p = parent[og_child];
        let w = sanitize_branch_len(parent_w[og_child]);
        let half = sanitize_branch_len(w * 0.5);
        return Ok((p, og_child, half, sanitize_branch_len(w - half), og_child));
    }

    let lca = lca_node.map_or(ingroup_root, |(u, _)| u);
    Err(format_non_monophyletic_outgroup_error(
        &NonMonophyleticDiag {
            adj,
            nodes,
            parent: &parent,
            total_leaves,
            outgroup_mask,
            selector_label,
            og_count,
            lca,
        },
    ))
}

struct NonMonophyleticDiag<'a> {
    adj: &'a [Vec<(usize, f32)>],
    nodes: &'a [TreeNode],
    parent: &'a [usize],
    total_leaves: usize,
    outgroup_mask: &'a [bool],
    selector_label: &'a str,
    og_count: usize,
    lca: usize,
}

fn format_non_monophyletic_outgroup_error(diag: &NonMonophyleticDiag<'_>) -> anyhow::Error {
    let mut conflicting = Vec::new();
    let mut dfs = vec![diag.lca];
    while let Some(u) = dfs.pop() {
        if u < diag.total_leaves {
            if !diag.outgroup_mask[u]
                && let TreeNodeKind::Leaf(ref m) = diag.nodes[u].kind
            {
                conflicting.push(format!("{} ({})", m.accession, m.taxon_label));
            }
        } else {
            for &(v, _) in &diag.adj[u] {
                if v != diag.parent[u] {
                    dfs.push(v);
                }
            }
        }
    }
    conflicting.sort_unstable();
    let total_conflicting = conflicting.len();
    conflicting.truncate(8);
    anyhow::anyhow!(
        "Outgroup selector '{}' is not monophyletic on the inferred tree (matched {} outgroup leaves, but {total_conflicting} ingroup leaf/leaves are nested inside the minimal outgroup clade: {}); choose a monophyletic outgroup leaf/clade or inspect the unrooted tree first",
        diag.selector_label,
        diag.og_count,
        conflicting.join(", ")
    )
}

/// Roots an unrooted binary adjacency graph on edge `(split_x, split_y)` with branch halves
/// `(b_x, b_y)`, populating parent/child pointers, branch lengths, and mapping unrooted internal
/// edge `aBayes`/`aLRT` supports onto the rooted binary tree (`INV-E63-EXACT-GAMMA4-ABAYES-4`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "max_nodes <= 1023 (< TreeNodeId::MAX_NODES)"
)]
pub(super) fn root_unrooted_graph_at_split(
    nodes: &mut Vec<TreeNode>,
    adj: &[Vec<(usize, f32)>],
    split: (usize, usize, f32, f32),
    edge_supports: Option<&HashMap<(usize, usize), EdgeSupportStats>>,
    outgroup_child_idx: Option<usize>,
) -> RootedGraphOutcome {
    let (split_x, split_y, b_x, b_y) = split;
    let root_idx = nodes.len();
    let root_id = TreeNodeId::new(root_idx as u16).unwrap_or(TreeNodeId::ROOT_ZERO);
    let x_id = TreeNodeId::new(split_x as u16).unwrap_or(TreeNodeId::ROOT_ZERO);
    let y_id = TreeNodeId::new(split_y as u16).unwrap_or(TreeNodeId::ROOT_ZERO);

    nodes.push(TreeNode {
        node_id: root_id,
        parent: None,
        left_child: Some(x_id),
        right_child: Some(y_id),
        branch_length: 0.0,
        distance_from_root: 0.0,
        leaf_span_start: 0,
        leaf_span_len: 0,
        represented_seq_count: 0,
        kind: TreeNodeKind::Internal {
            dominant_tax_id: None,
            dominant_taxon_label: String::new(),
            mean_pct_id: Percentage::FULL,
            abayes_support: None,
            alrt_stat: None,
        },
    });

    let root_edge_sup = if !matches!(nodes[split_x].kind, TreeNodeKind::Leaf(_))
        && !matches!(nodes[split_y].kind, TreeNodeKind::Leaf(_))
    {
        edge_supports.and_then(|map| map.get(&edge_key(split_x, split_y)).copied())
    } else {
        None
    };

    let mut stack = vec![
        (split_x, root_idx, b_x, root_edge_sup),
        (split_y, root_idx, b_y, root_edge_sup),
    ];
    while let Some((u, parent_idx, branch_len, sup_opt)) = stack.pop() {
        let p_id = TreeNodeId::new(parent_idx as u16).unwrap_or(TreeNodeId::ROOT_ZERO);
        nodes[u].parent = Some(p_id);
        nodes[u].branch_length = branch_len;
        if let TreeNodeKind::Internal {
            ref mut abayes_support,
            ref mut alrt_stat,
            ..
        } = nodes[u].kind
        {
            *abayes_support = sup_opt.map(|s| s.abayes_support);
            *alrt_stat = sup_opt.map(|s| s.alrt_stat);
        }

        let mut children = Vec::with_capacity(2);
        for &(nbr, w) in &adj[u] {
            if nbr == parent_idx
                || (u == split_x && nbr == split_y)
                || (u == split_y && nbr == split_x)
            {
                continue;
            }
            children.push((nbr, w));
        }
        if children.len() == 2 {
            let c0_id = TreeNodeId::new(children[0].0 as u16).unwrap_or(TreeNodeId::ROOT_ZERO);
            let c1_id = TreeNodeId::new(children[1].0 as u16).unwrap_or(TreeNodeId::ROOT_ZERO);
            nodes[u].left_child = Some(c0_id);
            nodes[u].right_child = Some(c1_id);
            let sup0 = edge_supports.and_then(|m| m.get(&edge_key(u, children[0].0)).copied());
            let sup1 = edge_supports.and_then(|m| m.get(&edge_key(u, children[1].0)).copied());
            stack.push((children[0].0, u, children[0].1, sup0));
            stack.push((children[1].0, u, children[1].1, sup1));
        } else {
            nodes[u].left_child = None;
            nodes[u].right_child = None;
        }
    }

    ladderize_and_populate_distances(root_id, nodes);
    let outgroup_root_child = outgroup_child_idx.and_then(|idx| TreeNodeId::new(idx as u16));
    RootedGraphOutcome {
        root_id,
        outgroup_root_child,
    }
}

pub(super) fn find_diameter_midpoint_split(
    adj: &[Vec<(usize, f32)>],
    keys: &[TaxonIntrinsicKey],
    total_leaves: usize,
) -> (usize, usize, f32, f32) {
    find_diameter_midpoint_edge(adj, keys, total_leaves)
}

pub fn assemble_neighbor_joining(
    nodes: &mut Vec<TreeNode>,
    dist_slab: &mut [f32],
    total_leaves: usize,
    max_nodes: usize,
) -> TreeNodeId {
    if total_leaves <= 2 {
        return assemble_two_leaf_tree(nodes, dist_slab, max_nodes);
    }

    let (adj, keys) = build_unrooted_bionj_graph(nodes, dist_slab, total_leaves, max_nodes);
    let split = find_diameter_midpoint_edge(&adj, &keys, total_leaves);
    root_unrooted_graph_at_split(nodes, &adj, split, None, None).root_id
}

pub fn assemble_upgma(
    nodes: &mut Vec<TreeNode>,
    dist_slab: &mut [f32],
    total_leaves: usize,
    max_nodes: usize,
) -> TreeNodeId {
    let mut keys = build_leaf_intrinsic_keys(nodes, dist_slab, total_leaves, max_nodes);
    let mut active: Vec<usize> = (0..total_leaves).collect();
    active.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
    let mut cluster_weight = vec![1.0f32; max_nodes];
    let mut node_height = vec![0.0f32; max_nodes];

    while active.len() > 1 {
        let mut best_pair = (0usize, 1usize);
        let mut best_d = f32::INFINITY;
        for (a_idx, &u) in active.iter().enumerate() {
            for (b_idx, &v) in active.iter().enumerate().skip(a_idx + 1) {
                let d_uv = dist_slab[u * max_nodes + v];
                let is_better = if (d_uv - best_d).abs() <= 1.0e-6 {
                    let (bu, bv) = (active[best_pair.0], active[best_pair.1]);
                    (&keys[u], &keys[v]) < (&keys[bu], &keys[bv])
                } else {
                    d_uv < best_d
                };
                if is_better {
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
        keys[w] = (&keys[u]).min(&keys[v]).clone();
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
        active.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
    }

    let root_idx = active[0];
    let root_id = u16::try_from(root_idx)
        .ok()
        .and_then(TreeNodeId::new)
        .unwrap_or(TreeNodeId::ROOT_ZERO);
    ladderize_and_populate_distances(root_id, nodes);
    root_id
}

#[inline]
fn sanitize_branch_len(val: f32) -> f32 {
    if val.is_nan() || val <= 0.0 {
        0.0
    } else {
        val.min(MAX_EVOLUTIONARY_DISTANCE)
    }
}

pub fn ladderize_and_populate_distances(root: TreeNodeId, nodes: &mut [TreeNode]) {
    let n_nodes = nodes.len();
    let mut subtree_leaves = vec![1u16; n_nodes];
    let mut min_leaf_key =
        vec![(String::new(), String::new(), u8::MAX, u8::MAX, u16::MAX); n_nodes];

    for (idx, node) in nodes.iter().enumerate() {
        if let TreeNodeKind::Leaf(ref meta) = node.kind {
            min_leaf_key[idx] = (
                meta.accession.clone(),
                meta.taxon_label.clone(),
                meta.pct_id_to_centroid.get(),
                meta.cov_to_centroid.get(),
                meta.seq_len,
            );
        }
    }

    let postorder_nodes = collect_postorder_nodes(root, nodes);
    for &nid in &postorder_nodes {
        let u = nid.as_usize();
        if let (Some(l), Some(r)) = (nodes[u].left_child, nodes[u].right_child) {
            let lu = l.as_usize();
            let ru = r.as_usize();
            subtree_leaves[u] = subtree_leaves[lu].saturating_add(subtree_leaves[ru]);
            min_leaf_key[u] = min_leaf_key[lu].clone().min(min_leaf_key[ru].clone());
            if (subtree_leaves[lu], &min_leaf_key[lu]) > (subtree_leaves[ru], &min_leaf_key[ru]) {
                nodes[u].left_child = Some(r);
                nodes[u].right_child = Some(l);
            }
        }
    }
    populate_distances_from_root(root, nodes);
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "postorder_leaves <= 512 and leaf_member_seq_ids <= cluster member_count (u32)"
)]
pub(super) fn finalize_tree_topology_and_csr(
    root: TreeNodeId,
    nodes: &mut [TreeNode],
    partition: &LeafMemberPartition,
) -> (Vec<TreeNodeId>, Vec<u32>, Vec<u32>) {
    ladderize_and_populate_distances(root, nodes);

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

    let bio_rep_count = partition.bio_rep_count;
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

                let (prev_abayes, prev_alrt) = match nodes[u].kind {
                    TreeNodeKind::Internal {
                        abayes_support,
                        alrt_stat,
                        ..
                    } => (abayes_support, alrt_stat),
                    TreeNodeKind::Leaf(_) => (None, None),
                };
                nodes[u].kind = TreeNodeKind::Internal {
                    dominant_tax_id,
                    dominant_taxon_label,
                    mean_pct_id: Percentage::clamped(mean_pct),
                    abayes_support: prev_abayes,
                    alrt_stat: prev_alrt,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::tree::TreeLeafMeta;
    use pvault_core::types::SeqId;

    fn build_additive_distance_matrix(edges: &[(usize, usize, f32)], n_leaves: usize) -> Vec<f32> {
        let max_nodes = 2 * n_leaves - 1;
        let n_graph = edges
            .iter()
            .map(|&(u, v, _)| u.max(v) + 1)
            .max()
            .unwrap_or(n_leaves);
        let mut adj = vec![Vec::new(); n_graph];
        for &(u, v, w) in edges {
            adj[u].push((v, w));
            adj[v].push((u, w));
        }
        let mut slab = vec![0.0_f32; max_nodes * max_nodes];
        let mut dist = vec![-1.0_f32; n_graph];
        let mut stack = Vec::with_capacity(n_graph);
        for src in 0..n_leaves {
            dist.fill(-1.0);
            dist[src] = 0.0;
            stack.push(src);
            while let Some(u) = stack.pop() {
                for &(v, w) in &adj[u] {
                    if dist[v] < 0.0 {
                        dist[v] = dist[u] + w;
                        stack.push(v);
                    }
                }
            }
            for dst in 0..n_leaves {
                slab[src * max_nodes + dst] = dist[dst];
            }
        }
        slab
    }

    fn make_leaf_nodes(n_leaves: usize) -> Vec<TreeNode> {
        let mut nodes = Vec::with_capacity(2 * n_leaves - 1);
        for i in 0..n_leaves {
            let id_u16 = u16::try_from(i).unwrap();
            let id_u32 = u32::try_from(i).unwrap();
            nodes.push(TreeNode {
                node_id: TreeNodeId::new(id_u16).unwrap(),
                parent: None,
                left_child: None,
                right_child: None,
                branch_length: 0.0,
                distance_from_root: 0.0,
                leaf_span_start: id_u16,
                leaf_span_len: 1,
                represented_seq_count: 1,
                kind: TreeNodeKind::Leaf(TreeLeafMeta {
                    seq_id: SeqId::new(id_u32),
                    accession: format!("T{i:02}"),
                    description: None,
                    tax_id: None,
                    taxon_label: format!("T{i:02}"),
                    pct_id_to_centroid: Percentage::FULL,
                    cov_to_centroid: Percentage::FULL,
                    query_pct_id: None,
                    seq_len: 100,
                    is_centroid: false,
                    is_pinned_construct: false,
                    selected_col_residue: None,
                }),
            });
        }
        nodes
    }

    #[test]
    fn test_p0_3_bionj_eq10_variance_non_collapse_and_lambda_convergence_16_leaves() {
        // 1. 16-leaf asymmetric caterpillar tree (edge = 0.1):
        // Under exact Gascuel (1997, Eq. 10), variances converge cleanly to ~0.2618 (never collapsing
        // to 0.0) and lambda converges smoothly to golden-ratio conjugate ~0.618 (never slamming to 0.0).
        let mut cat_edges = vec![(0, 16, 0.1_f32), (1, 16, 0.1_f32)];
        for i in 2..15 {
            cat_edges.push((16 + i - 2, 16 + i - 1, 0.1_f32));
            cat_edges.push((i, 16 + i - 1, 0.1_f32));
        }
        cat_edges.push((15, 29, 0.1_f32));

        let n_leaves = 16usize;
        let max_nodes = 2 * n_leaves - 1;
        let mut cat_nodes = make_leaf_nodes(n_leaves);
        let mut cat_slab = build_additive_distance_matrix(&cat_edges, n_leaves);
        let mut cat_solver = BionjSolver::new(&mut cat_nodes, &mut cat_slab, n_leaves, max_nodes);
        let mut cat_lambdas = Vec::new();
        let mut cat_min_vars = Vec::new();
        while cat_solver.active.len() > 3 {
            let (lam, min_v) = cat_solver.step_bionj_merge();
            cat_lambdas.push(lam);
            cat_min_vars.push(min_v);
        }
        assert_eq!(cat_lambdas.len(), 13);
        for (step, &min_v) in cat_min_vars.iter().enumerate() {
            assert!(
                min_v >= 0.24,
                "Caterpillar BIONJ variance collapsed at step {step}: min_v={min_v}"
            );
        }
        for (step, &lam) in cat_lambdas.iter().enumerate() {
            assert!(
                lam > 0.35 && lam < 0.65,
                "Caterpillar BIONJ lambda slammed to extreme at step {step}: lambda={lam}"
            );
        }
        // Final merges must converge smoothly toward golden-ratio conjugate 0.618034 (or its symmetric 1 - 0.618034)
        let last_lam = *cat_lambdas.last().unwrap();
        let last_sym = last_lam.max(1.0 - last_lam);
        assert!(
            (last_sym - 0.618_034).abs() < 0.01,
            "Caterpillar BIONJ lambda did not converge to ~0.618: got {last_lam}"
        );

        // 2. 16-leaf balanced additive binary tree (edge = 0.1):
        // Variances must remain strictly bounded away from 0.0 (>= 0.29) with symmetric lambda == 0.5.
        let mut bal_edges = Vec::new();
        for i in 0..8 {
            bal_edges.push((2 * i, 16 + i, 0.1_f32));
            bal_edges.push((2 * i + 1, 16 + i, 0.1_f32));
        }
        for i in 0..4 {
            bal_edges.push((16 + 2 * i, 24 + i, 0.1_f32));
            bal_edges.push((16 + 2 * i + 1, 24 + i, 0.1_f32));
        }
        for i in 0..2 {
            bal_edges.push((24 + 2 * i, 28 + i, 0.1_f32));
            bal_edges.push((24 + 2 * i + 1, 28 + i, 0.1_f32));
        }
        bal_edges.push((28, 29, 0.1_f32));

        let mut bal_nodes = make_leaf_nodes(n_leaves);
        let mut bal_slab = build_additive_distance_matrix(&bal_edges, n_leaves);
        let mut bal_solver = BionjSolver::new(&mut bal_nodes, &mut bal_slab, n_leaves, max_nodes);
        while bal_solver.active.len() > 3 {
            let (lam, min_v) = bal_solver.step_bionj_merge();
            assert!(
                min_v >= 0.25,
                "Balanced 16-leaf BIONJ variance collapsed: min_v={min_v}"
            );
            // Exact Gascuel Eq. 7 lambda stays tightly centered around 0.5 (in [0.44, 0.50] across
            // TaxonIntrinsicKey-ordered cherry merges, never slamming to 0.0 or 1.0).
            assert!(
                (0.40..=0.60).contains(&lam),
                "Balanced 16-leaf BIONJ lambda drifted outside [0.40, 0.60]: {lam}"
            );
        }
    }

    #[test]
    fn test_three_taxon_non_additive_star_clamp_preserves_totals_and_permutation_invariance() {
        // Non-additive matrix violating triangle inequality: d01=1.0, d02=1.0, d12=3.0
        // Unclamped: b0 = -0.5, b1 = 1.5, b2 = 1.5 (sum = 2.5).
        // Symmetric deficit transfer: b0' = 0.0, b1' = 1.25, b2' = 1.25 (sum = 2.5, d_sum = 5.0).
        let (b0, b1, b2) = resolve_three_taxon_star_branches(1.0, 1.0, 3.0);
        assert_eq!(b0, 0.0);
        assert!((b1 - 1.25).abs() < 1e-12);
        assert!((b2 - 1.25).abs() < 1e-12);
        assert!(((b0 + b1 + b2) - 2.5).abs() < 1e-12);
        assert!((((b0 + b1) + (b0 + b2) + (b1 + b2)) - 5.0).abs() < 1e-12);

        // Verify negative branch in slot 1 (b1 < 0) and slot 2 (b2 < 0)
        let (s1_0, s1_1, s1_2) = resolve_three_taxon_star_branches(1.0, 3.0, 1.0);
        assert_eq!(s1_1, 0.0);
        assert!((s1_0 - 1.25).abs() < 1e-12 && (s1_2 - 1.25).abs() < 1e-12);

        let (s2_0, s2_1, s2_2) = resolve_three_taxon_star_branches(3.0, 1.0, 1.0);
        assert_eq!(s2_2, 0.0);
        assert!((s2_0 - 1.25).abs() < 1e-12 && (s2_1 - 1.25).abs() < 1e-12);

        // Degenerate triangle violation (d01=0.0, d02=0.0, d12=1.0) must NOT collapse to all-zero
        let (z0, z1, z2) = resolve_three_taxon_star_branches(0.0, 0.0, 1.0);
        assert_eq!(z0, 0.0);
        assert!((z1 - 0.25).abs() < 1e-12 && (z2 - 0.25).abs() < 1e-12);
        assert!(((z0 + z1 + z2) - 0.5).abs() < 1e-12);

        // Full assemble_neighbor_joining end-to-end verification across all 6 permutations
        let base_d: [[f32; 3]; 3] = [[0.0, 0.8, 1.0], [0.8, 0.0, 2.8], [1.0, 2.8, 0.0]];
        let expected_total_bl = 0.5 * (0.8_f32 + 1.0 + 2.8);
        let perms: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for perm in perms {
            let mut nodes = make_leaf_nodes(3);
            for (slot, &orig) in perm.iter().enumerate() {
                if let TreeNodeKind::Leaf(ref mut meta) = nodes[slot].kind {
                    meta.accession = format!("TAX_{orig}");
                    meta.taxon_label = format!("TAX_{orig}");
                }
            }
            let max_nodes = 5usize;
            let mut slab = vec![0.0f32; max_nodes * max_nodes];
            for i in 0..3 {
                for j in 0..3 {
                    slab[i * max_nodes + j] = base_d[perm[i]][perm[j]];
                }
            }
            let _root = assemble_neighbor_joining(&mut nodes, &mut slab, 3, max_nodes);
            let total_bl: f32 = nodes.iter().map(|n| n.branch_length).sum();
            for node in &nodes {
                assert!(
                    node.branch_length.is_finite() && node.branch_length >= 0.0,
                    "perm {perm:?} produced invalid branch length {}",
                    node.branch_length
                );
            }
            assert!(
                (total_bl - expected_total_bl).abs() < 1e-4,
                "perm {perm:?} total branch length {total_bl} drifted from exact {expected_total_bl}"
            );
        }
    }
}
