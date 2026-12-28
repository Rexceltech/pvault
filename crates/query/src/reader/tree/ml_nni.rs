//! Pure-Rust `LG+Γ4+F` Maximum-Likelihood NNI Topology Refinement, Exact Yang (1994)
//! Discrete `Gamma_4(alpha)` MLE, and Anisimova et al. (2011) Local `aBayes`/`aLRT`
//! Branch Support (`pvault_query::reader::tree::ml_nni`).
//!
//! Enforces `INV-E63-MLNNI-BOUNDED-MEMORY-3` (`M <= 128`, `M * U <= 65_536`, flat 1D `f64` CLV
//! slabs, eigenbasis-projected `O(U * 4 * 20)` Newton–Raphson branch optimization) and
//! `INV-E63-EXACT-GAMMA4-ABAYES-4` (exact Yang 1994 `Gamma_4(alpha)` conditional means and
//! Anisimova et al. 2011 local 5-branch `aBayes`/`aLRT`).

use super::MlNniFallbackReason;
use super::asr::{
    ReversibleSpectralModel, asr_rate_matrix_and_stationary_probs, build_lg_empirical_plus_f_model,
};
use crate::math::{GAMMA4_ALPHA_MAX, GAMMA4_ALPHA_MIN, brent_maximize_1d, yang1994_gamma4_rates};
use pvault_codec::delta_codec::CENTROID_GAP_BYTE;
use pvault_core::types::Residue;
use std::collections::HashMap;

/// Hard maximum leaf count for pure-Rust `LG+Γ4+F` ML-NNI refinement (`INV-E63-MLNNI-BOUNDED-MEMORY-3`).
pub const ML_NNI_MAX_LEAVES: usize = 128;

/// Hard upper bound on `sampled_leaves * unique_site_patterns` (`65_536`, capping flat `f64`
/// upward CLV memory to `<= 42 MiB`).
pub const ML_NNI_MAX_LEAF_PATTERN_CELLS: usize = 65_536;

/// Lower bound on optimized ML branch length (substitutions per site).
pub const ML_BRANCH_MIN: f64 = 1e-6;

/// Upper bound on optimized ML branch length (substitutions per site).
pub const ML_BRANCH_MAX: f64 = 5.0;

const MAX_NNI_ROUNDS: usize = 8;
const NNI_DELTA_LL_EPS: f64 = 1e-3;
const EMPIRICAL_FREQ_FLOOR: f64 = 1e-4;
const LEAF_CODE_UNIFORM: u8 = 254;
const LEAF_CODE_GAP: u8 = 255;

/// Compressed unique alignment site patterns (`U <= ref_len`) for exact likelihood evaluation.
#[derive(Clone, Debug)]
pub(super) struct UniqueSitePatterns {
    pub(super) total_leaves: usize,
    pub(super) pattern_count: usize,
    /// Flat row-major `[u * total_leaves + leaf]` encoded as `0..20` canonical, `254` uniform, `255` gap.
    pub(super) states: Vec<u8>,
    /// Multiplicity weight of each unique pattern (`sum == active_cols`).
    pub(super) weights: Vec<f64>,
    /// Maps each original column `0..ref_len` to its compressed pattern index (`None` if all-gap).
    pub(super) col_to_pattern: Vec<Option<usize>>,
    /// Empirical `+F` amino acid frequencies in `Residue` alphabetical order (`0..20`).
    pub(super) empirical_aa_freqs: [f64; 20],
    /// Whether at least one canonical residue was observed in the alignment.
    pub(super) has_canonical_observations: bool,
}

impl UniqueSitePatterns {
    /// Compresses a flat `[leaf * ref_len + col]` residue matrix into unique site patterns and
    /// computes empirical `+F` stationary frequencies with positive floor `EMPIRICAL_FREQ_FLOOR`.
    pub(super) fn from_aligned_matrix(
        aligned_matrix: &[u8],
        total_leaves: usize,
        ref_len: usize,
    ) -> Self {
        let mut states = Vec::new();
        let mut weights = Vec::new();
        let mut col_to_pattern = vec![None; ref_len];
        let mut seen: HashMap<Vec<u8>, usize> = HashMap::new();
        let mut col_buf = vec![LEAF_CODE_GAP; total_leaves];
        let mut aa_counts = [0_u64; 20];
        let mut total_canon = 0_u64;

        for col in 0..ref_len {
            let mut any_non_gap = false;
            for (leaf, slot) in col_buf.iter_mut().enumerate() {
                let raw = aligned_matrix[leaf * ref_len + col];
                if raw == CENTROID_GAP_BYTE {
                    *slot = LEAF_CODE_GAP;
                } else if let Some(res) = Residue::from_u8(raw) {
                    let idx = res.as_u8();
                    if idx < 20 {
                        *slot = idx;
                        aa_counts[usize::from(idx)] += 1;
                        total_canon += 1;
                        any_non_gap = true;
                    } else {
                        *slot = LEAF_CODE_UNIFORM;
                        any_non_gap = true;
                    }
                } else {
                    *slot = LEAF_CODE_UNIFORM;
                    any_non_gap = true;
                }
            }
            if !any_non_gap {
                continue;
            }
            if let Some(&pat_idx) = seen.get(&col_buf) {
                weights[pat_idx] += 1.0;
                col_to_pattern[col] = Some(pat_idx);
            } else {
                let pat_idx = weights.len();
                states.extend_from_slice(&col_buf);
                weights.push(1.0);
                seen.insert(col_buf.clone(), pat_idx);
                col_to_pattern[col] = Some(pat_idx);
            }
        }

        let (empirical_aa_freqs, has_canonical_observations) = if total_canon > 0 {
            #[expect(
                clippy::cast_precision_loss,
                reason = "total_canon <= 256 * 65535 fits losslessly in f64"
            )]
            let inv_total = 1.0 / (total_canon as f64);
            let mut pi = [0.0_f64; 20];
            let mut sum = 0.0_f64;
            for (dst, &cnt) in pi.iter_mut().zip(&aa_counts) {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "cnt <= 256 * 65535 fits losslessly in f64"
                )]
                let p = ((cnt as f64) * inv_total).max(EMPIRICAL_FREQ_FLOOR);
                *dst = p;
                sum += p;
            }
            for slot in &mut pi {
                *slot /= sum;
            }
            (pi, true)
        } else {
            let (_, lg_pi) =
                asr_rate_matrix_and_stationary_probs(super::AsrSubstitutionModel::LgEmpirical);
            (lg_pi, false)
        };

        let pattern_count = weights.len();
        Self {
            total_leaves,
            pattern_count,
            states,
            weights,
            col_to_pattern,
            empirical_aa_freqs,
            has_canonical_observations,
        }
    }
}

/// Canonical unordered edge key `(min(u, v), max(u, v))` identifying an unrooted tree edge.
#[inline]
pub(super) const fn edge_key(u: usize, v: usize) -> (usize, usize) {
    if u <= v { (u, v) } else { (v, u) }
}

/// Local branch support `(abayes_support, alrt_stat)` computed on an unrooted internal edge.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct EdgeSupportStats {
    pub(super) abayes_support: f32,
    pub(super) alrt_stat: f32,
}

/// Converged output of pure-Rust `LG+Γ4+F` ML-NNI refinement over an unrooted binary tree.
#[derive(Clone, Debug)]
pub(super) struct MlNniOutcome {
    pub(super) log_likelihood: f64,
    pub(super) gamma_alpha: f32,
    pub(super) empirical_aa_freqs: [f64; 20],
    pub(super) edge_supports: HashMap<(usize, usize), EdgeSupportStats>,
}

/// Compact flat unrooted binary tree (`0..M` leaves of degree 1, `M..2M-2` internal nodes of degree 3).
struct UnrootedMlGraph {
    total_leaves: usize,
    node_count: usize,
    nbrs: Vec<[(usize, f64); 3]>,
    deg: Vec<u8>,
}

impl UnrootedMlGraph {
    fn from_adj(adj: &[Vec<(usize, f32)>], total_leaves: usize) -> anyhow::Result<Self> {
        let node_count = adj.len();
        anyhow::ensure!(
            total_leaves >= 4 && node_count == 2 * total_leaves - 2,
            "ML-NNI requires unrooted binary tree with M >= 4 leaves and 2M-2 nodes (got M={total_leaves}, N={node_count})"
        );
        let mut nbrs = vec![[(usize::MAX, 0.0); 3]; node_count];
        let mut deg = vec![0_u8; node_count];
        for (u, list) in adj.iter().enumerate() {
            let expected_deg = if u < total_leaves { 1 } else { 3 };
            anyhow::ensure!(
                list.len() == expected_deg,
                "Node {u} degree {} != expected {expected_deg}",
                list.len()
            );
            deg[u] = u8::try_from(expected_deg).unwrap_or(3);
            for (slot, &(v, w)) in list.iter().enumerate() {
                let len = if w.is_finite() {
                    f64::from(w).clamp(ML_BRANCH_MIN, ML_BRANCH_MAX)
                } else {
                    0.05
                };
                nbrs[u][slot] = (v, len);
            }
        }
        Ok(Self {
            total_leaves,
            node_count,
            nbrs,
            deg,
        })
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "ML branch lengths in [1e-6, 5.0] fit cleanly in f32"
    )]
    fn write_back_to_adj(&self, adj: &mut [Vec<(usize, f32)>]) {
        for (u, list) in adj.iter_mut().enumerate().take(self.node_count) {
            list.clear();
            let d = usize::from(self.deg[u]);
            for &(v, w) in &self.nbrs[u][..d] {
                list.push((v, w.clamp(0.0, ML_BRANCH_MAX) as f32));
            }
        }
    }

    #[inline]
    fn is_leaf(&self, u: usize) -> bool {
        u < self.total_leaves
    }

    #[inline]
    fn edge_len(&self, u: usize, v: usize) -> f64 {
        let d = usize::from(self.deg[u]);
        for &(nbr, w) in &self.nbrs[u][..d] {
            if nbr == v {
                return w;
            }
        }
        0.05
    }

    #[inline]
    fn set_edge_len(&mut self, u: usize, v: usize, len: f64) {
        let clamped = len.clamp(ML_BRANCH_MIN, ML_BRANCH_MAX);
        let du = usize::from(self.deg[u]);
        for entry in &mut self.nbrs[u][..du] {
            if entry.0 == v {
                entry.1 = clamped;
                break;
            }
        }
        let dv = usize::from(self.deg[v]);
        for entry in &mut self.nbrs[v][..dv] {
            if entry.0 == u {
                entry.1 = clamped;
                break;
            }
        }
    }

    /// Returns the 2 neighbors of internal node `u` other than `exclude`.
    #[inline]
    fn other_two_neighbors(&self, u: usize, exclude: usize) -> [(usize, f64); 2] {
        let mut out = [(usize::MAX, 0.0); 2];
        let mut idx = 0usize;
        for &(v, w) in &self.nbrs[u] {
            if v != exclude && idx < 2 {
                out[idx] = (v, w);
                idx += 1;
            }
        }
        out
    }

    /// Replaces neighbor `old_nbr` with `(new_nbr, len)` in `u`'s adjacency list.
    #[inline]
    fn replace_neighbor(&mut self, u: usize, old_nbr: usize, new_nbr: usize, len: f64) {
        let d = usize::from(self.deg[u]);
        for entry in &mut self.nbrs[u][..d] {
            if entry.0 == old_nbr {
                *entry = (new_nbr, len.clamp(ML_BRANCH_MIN, ML_BRANCH_MAX));
                return;
            }
        }
    }

    /// Performs an NNI swap around internal edge `(u, v)`: swaps `b` (currently attached to `u`)
    /// with `c` (currently attached to `v`), preserving their branch lengths.
    fn apply_nni_swap(&mut self, u: usize, v: usize, b: usize, c: usize, new_e_len: f64) {
        let len_b = self.edge_len(u, b);
        let len_c = self.edge_len(v, c);
        self.replace_neighbor(u, b, c, len_c);
        self.replace_neighbor(c, v, u, len_c);
        self.replace_neighbor(v, c, b, len_b);
        self.replace_neighbor(b, u, v, len_b);
        self.set_edge_len(u, v, new_e_len);
    }

    /// Builds a deterministic trifurcated rooted view anchored at internal node `anchor_root`
    /// (`total_leaves`), returning `(parent, postorder_nodes)`.
    fn build_rooted_order(&self, anchor_root: usize) -> (Vec<usize>, Vec<usize>) {
        let mut parent = vec![usize::MAX; self.node_count];
        let mut preorder = Vec::with_capacity(self.node_count);
        let mut stack = vec![(anchor_root, usize::MAX)];
        while let Some((u, p)) = stack.pop() {
            parent[u] = p;
            preorder.push(u);
            let d = usize::from(self.deg[u]);
            for &(v, _) in &self.nbrs[u][..d] {
                if v != p {
                    stack.push((v, u));
                }
            }
        }
        let mut postorder = preorder;
        postorder.reverse();
        (parent, postorder)
    }
}

/// Normalized 4-category per-pattern likelihood message (`4 * U * 20` values + `4 * U` log-scales).
struct PatternClvBlock {
    vals: Vec<f64>,
    scales: Vec<f64>,
}

impl PatternClvBlock {
    fn new(u_count: usize) -> Self {
        Self {
            vals: vec![0.0_f64; 4 * u_count * 20],
            scales: vec![0.0_f64; 4 * u_count],
        }
    }

    #[inline]
    fn slice_mut(&mut self, cat: usize, u_count: usize, pat: usize) -> &mut [f64] {
        let base = ((cat * u_count) + pat) * 20;
        &mut self.vals[base..base + 20]
    }

    #[inline]
    fn slice(&self, cat: usize, u_count: usize, pat: usize) -> &[f64] {
        let base = ((cat * u_count) + pat) * 20;
        &self.vals[base..base + 20]
    }
}

/// Reusable flat workspace for exact `f64` `LG+Γ4+F` Felsenstein pruning, eigenbasis edge
/// optimization, ML-NNI sweeps, and 5-branch `aBayes`/`aLRT` support.
///
/// Both upward and downward CLVs are stored as flat 1D internal-node-only `f64` slabs
/// (`(M - 2) * 4 * U * 20`, zero leaf slots, zero jagged `Vec<Vec<T>>`, zero per-pass heap churn).
struct MlNniWorkspace<'a> {
    patterns: &'a UniqueSitePatterns,
    spectral: &'a ReversibleSpectralModel,
    rates: [f64; 4],
    /// Flat upward CLV slab for internal nodes `total_leaves..node_count`:
    /// index `((node - total_leaves) * 4 + cat) * U + pat` * 20.
    up_vals: Vec<f64>,
    up_scales: Vec<f64>,
    /// Flat downward CLV slab for internal nodes `total_leaves..node_count` (same layout as `up_vals`),
    /// reused across all branch-optimization, ML-NNI, and `aBayes`/`aLRT` passes (0 B per-pass churn).
    down_vals: Vec<f64>,
    down_scales: Vec<f64>,
    /// Pre-projected eigenbasis products `c_{k,u,m}` for 1D edge optimization (`4 * U * 20`).
    edge_proj_c: Vec<f64>,
    /// Per-pattern category scale weights `w_{u,k} = exp(s_{u,k} - m_u)` (`U * 4`).
    edge_cat_weights: Vec<f64>,
    /// Per-pattern max log-scale `m_u` (`U`).
    edge_max_scales: Vec<f64>,
}

impl<'a> MlNniWorkspace<'a> {
    fn new(
        patterns: &'a UniqueSitePatterns,
        spectral: &'a ReversibleSpectralModel,
        rates: [f64; 4],
    ) -> Self {
        let u_count = patterns.pattern_count;
        let internal_count = patterns.total_leaves.saturating_sub(2);
        Self {
            patterns,
            spectral,
            rates,
            up_vals: vec![0.0_f64; internal_count * 4 * u_count * 20],
            up_scales: vec![0.0_f64; internal_count * 4 * u_count],
            down_vals: vec![0.0_f64; internal_count * 4 * u_count * 20],
            down_scales: vec![0.0_f64; internal_count * 4 * u_count],
            edge_proj_c: vec![0.0_f64; 4 * u_count * 20],
            edge_cat_weights: vec![0.0_f64; u_count * 4],
            edge_max_scales: vec![0.0_f64; u_count],
        }
    }

    #[inline]
    fn down_block_bounds(&self, internal_node: usize) -> (usize, usize, usize, usize) {
        let idx = internal_node - self.patterns.total_leaves;
        let block_scales = 4 * self.patterns.pattern_count;
        let block_vals = block_scales * 20;
        let v_start = idx * block_vals;
        let s_start = idx * block_scales;
        (
            v_start,
            v_start + block_vals,
            s_start,
            s_start + block_scales,
        )
    }

    #[inline]
    fn copy_down_internal(&self, internal_node: usize, dst: &mut PatternClvBlock) {
        let (vs, ve, ss, se) = self.down_block_bounds(internal_node);
        dst.vals.copy_from_slice(&self.down_vals[vs..ve]);
        dst.scales.copy_from_slice(&self.down_scales[ss..se]);
    }

    #[inline]
    fn store_down_internal(&mut self, internal_node: usize, src: &PatternClvBlock) {
        let (vs, ve, ss, se) = self.down_block_bounds(internal_node);
        self.down_vals[vs..ve].copy_from_slice(&src.vals);
        self.down_scales[ss..se].copy_from_slice(&src.scales);
    }

    /// Populates the reusable flat 1D internal-node downward CLV slab (`down_vals`/`down_scales`)
    /// in one preorder pass with zero heap allocations.
    fn compute_all_internal_down_clvs(
        &mut self,
        graph: &UnrootedMlGraph,
        anchor_root: usize,
        parent: &[usize],
        postorder: &[usize],
        scratch: &mut QuartetScratch,
    ) {
        let u_count = self.patterns.pattern_count;
        let pi = self.spectral.stationary_probs_f64;
        let r_nbrs = graph.nbrs[anchor_root];
        self.propagate_child_upward(r_nbrs[0].0, r_nbrs[0].1, &mut scratch.m_a);
        self.propagate_child_upward(r_nbrs[1].0, r_nbrs[1].1, &mut scratch.m_b);
        self.propagate_child_upward(r_nbrs[2].0, r_nbrs[2].1, &mut scratch.m_c);

        if !graph.is_leaf(r_nbrs[0].0) {
            multiply_clv_blocks_with_pi(
                &scratch.m_b,
                &scratch.m_c,
                &pi,
                u_count,
                &mut scratch.side_u,
            );
            self.propagate_block(&scratch.side_u, r_nbrs[0].1, true, &mut scratch.side_v);
            self.store_down_internal(r_nbrs[0].0, &scratch.side_v);
        }
        if !graph.is_leaf(r_nbrs[1].0) {
            multiply_clv_blocks_with_pi(
                &scratch.m_a,
                &scratch.m_c,
                &pi,
                u_count,
                &mut scratch.side_u,
            );
            self.propagate_block(&scratch.side_u, r_nbrs[1].1, true, &mut scratch.side_v);
            self.store_down_internal(r_nbrs[1].0, &scratch.side_v);
        }
        if !graph.is_leaf(r_nbrs[2].0) {
            multiply_clv_blocks_with_pi(
                &scratch.m_a,
                &scratch.m_b,
                &pi,
                u_count,
                &mut scratch.side_u,
            );
            self.propagate_block(&scratch.side_u, r_nbrs[2].1, true, &mut scratch.side_v);
            self.store_down_internal(r_nbrs[2].0, &scratch.side_v);
        }

        for &u in postorder.iter().rev() {
            if u == anchor_root || graph.is_leaf(u) {
                continue;
            }
            let ch = graph.other_two_neighbors(u, parent[u]);
            if graph.is_leaf(ch[0].0) && graph.is_leaf(ch[1].0) {
                continue;
            }
            self.copy_down_internal(u, &mut scratch.m_d);
            if !graph.is_leaf(ch[0].0) {
                self.propagate_child_upward(ch[1].0, ch[1].1, &mut scratch.m_b);
                multiply_clv_blocks(&scratch.m_d, &scratch.m_b, u_count, &mut scratch.side_u);
                self.propagate_block(&scratch.side_u, ch[0].1, true, &mut scratch.side_v);
                self.store_down_internal(ch[0].0, &scratch.side_v);
            }
            if !graph.is_leaf(ch[1].0) {
                self.propagate_child_upward(ch[0].0, ch[0].1, &mut scratch.m_a);
                multiply_clv_blocks(&scratch.m_d, &scratch.m_a, u_count, &mut scratch.side_u);
                self.propagate_block(&scratch.side_u, ch[1].1, true, &mut scratch.side_v);
                self.store_down_internal(ch[1].0, &scratch.side_v);
            }
        }
    }

    #[inline]
    fn up_offset(&self, internal_node: usize, cat: usize, pat: usize) -> usize {
        let idx = internal_node - self.patterns.total_leaves;
        ((idx * 4 + cat) * self.patterns.pattern_count + pat) * 20
    }

    #[inline]
    fn up_scale_offset(&self, internal_node: usize, cat: usize, pat: usize) -> usize {
        let idx = internal_node - self.patterns.total_leaves;
        (idx * 4 + cat) * self.patterns.pattern_count + pat
    }

    /// Computes `M_child = P(r_k * t) * L_child` (transposed matrix `P^T` for contiguous AXPY)
    /// for one child `child_node` across all 4 rate categories into `out`.
    fn propagate_child_upward(
        &self,
        child_node: usize,
        branch_len: f64,
        out: &mut PatternClvBlock,
    ) {
        let u_count = self.patterns.pattern_count;
        let m_leaves = self.patterns.total_leaves;
        let is_leaf = child_node < m_leaves;

        for (cat, &rate) in self.rates.iter().enumerate() {
            let p_mat = self.spectral.transition_matrix_f64(branch_len * rate);
            let mut p_t = [[0.0_f64; 20]; 20];
            for (r, row) in p_mat.iter().enumerate() {
                for (c, &val) in row.iter().enumerate() {
                    p_t[c][r] = val;
                }
            }
            for pat in 0..u_count {
                let dst = out.slice_mut(cat, u_count, pat);
                if is_leaf {
                    let code = self.patterns.states[pat * m_leaves + child_node];
                    match code {
                        LEAF_CODE_GAP => {
                            dst.fill(1.0);
                            out.scales[cat * u_count + pat] = 0.0;
                        }
                        LEAF_CODE_UNIFORM => {
                            dst.fill(0.05);
                            out.scales[cat * u_count + pat] = 0.0;
                        }
                        idx => {
                            dst.copy_from_slice(&p_t[usize::from(idx)]);
                            out.scales[cat * u_count + pat] = 0.0;
                        }
                    }
                } else {
                    let src_off = self.up_offset(child_node, cat, pat);
                    let src = &self.up_vals[src_off..src_off + 20];
                    dst.fill(0.0);
                    for (&sv, col_vec) in src.iter().zip(&p_t) {
                        for (slot, &pv) in dst.iter_mut().zip(col_vec) {
                            *slot += pv * sv;
                        }
                    }
                    out.scales[cat * u_count + pat] =
                        self.up_scales[self.up_scale_offset(child_node, cat, pat)];
                }
            }
        }
    }

    /// Recomputes `up_vals` and `up_scales` for one internal node `u` given its 2 children
    /// `(c0, t0)` and `(c1, t1)`.
    fn recompute_internal_up(
        &mut self,
        u: usize,
        c0: (usize, f64),
        c1: (usize, f64),
        m0: &mut PatternClvBlock,
        m1: &mut PatternClvBlock,
    ) {
        self.propagate_child_upward(c0.0, c0.1, m0);
        self.propagate_child_upward(c1.0, c1.1, m1);
        let u_count = self.patterns.pattern_count;
        for cat in 0..4 {
            for pat in 0..u_count {
                let s0 = m0.slice(cat, u_count, pat);
                let s1 = m1.slice(cat, u_count, pat);
                let dst_off = self.up_offset(u, cat, pat);
                let dst = &mut self.up_vals[dst_off..dst_off + 20];
                for ((slot, &a), &b) in dst.iter_mut().zip(s0).zip(s1) {
                    *slot = a * b;
                }
                let local_scale = normalize_f64_vec20(dst);
                let scale_off = self.up_scale_offset(u, cat, pat);
                self.up_scales[scale_off] =
                    m0.scales[cat * u_count + pat] + m1.scales[cat * u_count + pat] + local_scale;
            }
        }
    }

    /// Runs a full bottom-up postorder upward pass anchored at `anchor_root` and returns the
    /// exact `LG+Γ4+F` log-likelihood of the tree.
    fn full_upward_pass_and_ll(
        &mut self,
        graph: &UnrootedMlGraph,
        anchor_root: usize,
        parent: &[usize],
        postorder: &[usize],
        scratch: &mut QuartetScratch,
    ) -> f64 {
        for &u in postorder {
            if graph.is_leaf(u) || u == anchor_root {
                continue;
            }
            let children = graph.other_two_neighbors(u, parent[u]);
            self.recompute_internal_up(
                u,
                children[0],
                children[1],
                &mut scratch.m_a,
                &mut scratch.m_b,
            );
        }
        let r_nbrs = graph.nbrs[anchor_root];
        self.propagate_child_upward(r_nbrs[0].0, r_nbrs[0].1, &mut scratch.m_a);
        self.propagate_child_upward(r_nbrs[1].0, r_nbrs[1].1, &mut scratch.m_b);
        self.propagate_child_upward(r_nbrs[2].0, r_nbrs[2].1, &mut scratch.m_c);

        self.sum_root_trifurcation_ll(&scratch.m_a, &scratch.m_b, &scratch.m_c)
    }

    fn sum_root_trifurcation_ll(
        &self,
        sa_blk: &PatternClvBlock,
        sb_blk: &PatternClvBlock,
        sc_blk: &PatternClvBlock,
    ) -> f64 {
        let u_count = self.patterns.pattern_count;
        let pi = &self.spectral.stationary_probs_f64;
        let ln_4 = 4.0_f64.ln();
        let mut total_ll = 0.0_f64;

        for pat in 0..u_count {
            let mut cat_ll = [f64::NEG_INFINITY; 4];
            let mut max_ll = f64::NEG_INFINITY;
            for cat in 0..4 {
                let sa = sa_blk.slice(cat, u_count, pat);
                let sb = sb_blk.slice(cat, u_count, pat);
                let sc = sc_blk.slice(cat, u_count, pat);
                let mut sum = 0.0_f64;
                for a in 0..20 {
                    sum += pi[a] * sa[a] * sb[a] * sc[a];
                }
                if sum > 0.0 && sum.is_finite() {
                    let ll_k = sa_blk.scales[cat * u_count + pat]
                        + sb_blk.scales[cat * u_count + pat]
                        + sc_blk.scales[cat * u_count + pat]
                        + sum.ln();
                    cat_ll[cat] = ll_k;
                    if ll_k > max_ll {
                        max_ll = ll_k;
                    }
                }
            }
            if max_ll.is_finite() {
                let mix: f64 = cat_ll
                    .iter()
                    .map(|&ll_k| {
                        if ll_k.is_finite() {
                            (ll_k - max_ll).exp()
                        } else {
                            0.0
                        }
                    })
                    .sum();
                total_ll += self.patterns.weights[pat] * (max_ll - ln_4 + mix.ln());
            } else {
                total_ll -= self.patterns.weights[pat] * 700.0;
            }
        }
        total_ll
    }

    /// Pre-projects two edge endpoint blocks `(outside_with_pi, inside_clv)` into the 20-mode
    /// eigenbasis (`O(U * 4 * 20^2)` once per edge), enabling `O(U * 4 * 20)` branch evaluation.
    fn prepare_edge_eigen_projection(
        &mut self,
        outside: &PatternClvBlock,
        inside: &PatternClvBlock,
    ) {
        let u_count = self.patterns.pattern_count;
        let left_modes = &self.spectral.left_by_mode;
        let right_modes = &self.spectral.right_by_mode;

        for pat in 0..u_count {
            let mut max_s = f64::NEG_INFINITY;
            let mut cat_s = [0.0_f64; 4];
            for cat in 0..4 {
                let s = outside.scales[cat * u_count + pat] + inside.scales[cat * u_count + pat];
                cat_s[cat] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            self.edge_max_scales[pat] = max_s;
            for cat in 0..4 {
                self.edge_cat_weights[pat * 4 + cat] = (cat_s[cat] - max_s).exp();
            }
        }

        for cat in 0..4 {
            for pat in 0..u_count {
                let u_vec = outside.slice(cat, u_count, pat);
                let v_vec = inside.slice(cat, u_count, pat);
                let base = (cat * u_count + pat) * 20;
                let dst = &mut self.edge_proj_c[base..base + 20];
                for m in 0..20 {
                    let lm = &left_modes[m];
                    let rm = &right_modes[m];
                    let mut alpha = 0.0_f64;
                    let mut beta = 0.0_f64;
                    for a in 0..20 {
                        alpha += u_vec[a] * lm[a];
                        beta += v_vec[a] * rm[a];
                    }
                    dst[m] = alpha * beta;
                }
            }
        }
    }

    /// Evaluates exact `(log_likelihood, d1, d2)` at edge length `t` from the pre-projected
    /// eigenbasis coefficients in `O(U * 4 * 20)`.
    fn eval_projected_edge_ll_and_derivs(&self, t: f64) -> (f64, f64, f64) {
        let u_count = self.patterns.pattern_count;
        let eigs = &self.spectral.eigenvalues;
        let mut e0 = [[0.0_f64; 20]; 4];
        let mut e1 = [[0.0_f64; 20]; 4];
        let mut e2 = [[0.0_f64; 20]; 4];
        for (cat, &rate) in self.rates.iter().enumerate() {
            for m in 0..20 {
                let lr = eigs[m] * rate;
                let ex = (lr * t).exp();
                e0[cat][m] = ex;
                e1[cat][m] = lr * ex;
                e2[cat][m] = lr * lr * ex;
            }
        }

        let ln_4 = 4.0_f64.ln();
        let mut ll = 0.0_f64;
        let mut d1 = 0.0_f64;
        let mut d2 = 0.0_f64;

        for pat in 0..u_count {
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            for cat in 0..4 {
                let w_k = self.edge_cat_weights[pat * 4 + cat];
                let base = (cat * u_count + pat) * 20;
                let c_slice = &self.edge_proj_c[base..base + 20];
                let mut f0 = 0.0_f64;
                let mut f1 = 0.0_f64;
                let mut f2 = 0.0_f64;
                for m in 0..20 {
                    let cm = c_slice[m];
                    f0 += cm * e0[cat][m];
                    f1 += cm * e1[cat][m];
                    f2 += cm * e2[cat][m];
                }
                s0 += w_k * f0;
                s1 += w_k * f1;
                s2 += w_k * f2;
            }
            let w_pat = self.patterns.weights[pat];
            if s0 > 1e-300 && s0.is_finite() {
                ll += w_pat * (self.edge_max_scales[pat] - ln_4 + s0.ln());
                let ratio = s1 / s0;
                d1 += w_pat * ratio;
                d2 += w_pat * (s2 / s0 - ratio * ratio);
            } else {
                ll -= w_pat * 700.0;
            }
        }
        (ll, d1, d2)
    }

    /// Optimizes a single branch length on `[ML_BRANCH_MIN, ML_BRANCH_MAX]` using safeguarded
    /// Newton–Raphson with bisection fallback, returning `(t_opt, ll_opt)`.
    fn optimize_prepared_edge(&self, init_t: f64, max_steps: usize) -> (f64, f64) {
        let mut t = init_t.clamp(ML_BRANCH_MIN, ML_BRANCH_MAX);
        let (mut best_ll, mut d1, mut d2) = self.eval_projected_edge_ll_and_derivs(t);
        let mut best_t = t;

        // Check lower boundary if slope is already negative near init_t.
        let (ll_lo, d1_lo, _) = self.eval_projected_edge_ll_and_derivs(ML_BRANCH_MIN);
        if ll_lo > best_ll {
            best_ll = ll_lo;
            best_t = ML_BRANCH_MIN;
            if d1_lo <= 0.0 {
                return (ML_BRANCH_MIN, ll_lo);
            }
        }

        let mut lo = ML_BRANCH_MIN;
        let mut hi = ML_BRANCH_MAX;
        for _ in 0..max_steps {
            if d1.abs() <= 1e-7 || (hi - lo) <= 1e-5 * (1.0 + t) {
                break;
            }
            if d1 > 0.0 {
                lo = lo.max(t);
            } else {
                hi = hi.min(t);
            }
            let cand = if d2 < -1e-12 {
                let nr = t - d1 / d2;
                if nr > lo && nr < hi {
                    nr
                } else if d1 > 0.0 && hi >= ML_BRANCH_MAX * 0.99 {
                    (t * 2.5).max(0.02).min(f64::midpoint(t, hi))
                } else {
                    f64::midpoint(lo, hi)
                }
            } else if d1 > 0.0 {
                (t * 2.5).max(0.02).min(f64::midpoint(t, hi))
            } else {
                (t * 0.5).max(f64::midpoint(lo, t))
            };
            let next_t = cand.clamp(ML_BRANCH_MIN, ML_BRANCH_MAX);
            if (next_t - t).abs() <= 1e-7 * (1.0 + t) {
                break;
            }
            let (ll_n, d1_n, d2_n) = self.eval_projected_edge_ll_and_derivs(next_t);
            if ll_n > best_ll {
                best_ll = ll_n;
                best_t = next_t;
            }
            t = next_t;
            d1 = d1_n;
            d2 = d2_n;
        }
        (best_t, best_ll)
    }

    /// Populates `inside` with the unpropagated conditional likelihood at `node` (leaf observation
    /// vector for leaves, or copied `up_vals`/`up_scales` for internal nodes).
    fn fill_unpropagated_node_clv(&self, node: usize, out: &mut PatternClvBlock) {
        let u_count = self.patterns.pattern_count;
        let m_leaves = self.patterns.total_leaves;
        if node < m_leaves {
            for cat in 0..4 {
                for pat in 0..u_count {
                    let dst = out.slice_mut(cat, u_count, pat);
                    match self.patterns.states[pat * m_leaves + node] {
                        LEAF_CODE_GAP => dst.fill(1.0),
                        LEAF_CODE_UNIFORM => dst.fill(0.05),
                        idx => {
                            dst.fill(0.0);
                            dst[usize::from(idx)] = 1.0;
                        }
                    }
                    out.scales[cat * u_count + pat] = 0.0;
                }
            }
        } else {
            for cat in 0..4 {
                for pat in 0..u_count {
                    let src_off = self.up_offset(node, cat, pat);
                    let dst = out.slice_mut(cat, u_count, pat);
                    dst.copy_from_slice(&self.up_vals[src_off..src_off + 20]);
                    out.scales[cat * u_count + pat] =
                        self.up_scales[self.up_scale_offset(node, cat, pat)];
                }
            }
        }
    }

    /// Propagates `src` across a branch of length `branch_len` into `dst`:
    /// `dst[a] = sum_b P_{ab}(r_k t) src[b]` (for upward) or `dst[b] = sum_a src[a] P_{ab}(r_k t)`
    /// (for downward when `is_downward == true`).
    fn propagate_block(
        &self,
        src: &PatternClvBlock,
        branch_len: f64,
        is_downward: bool,
        dst: &mut PatternClvBlock,
    ) {
        let u_count = self.patterns.pattern_count;
        for (cat, &rate) in self.rates.iter().enumerate() {
            let p_mat = self.spectral.transition_matrix_f64(branch_len * rate);
            let mat = if is_downward {
                p_mat
            } else {
                let mut p_t = [[0.0_f64; 20]; 20];
                for (r, row) in p_mat.iter().enumerate() {
                    for (c, &val) in row.iter().enumerate() {
                        p_t[c][r] = val;
                    }
                }
                p_t
            };
            for pat in 0..u_count {
                let s_vec = src.slice(cat, u_count, pat);
                let d_vec = dst.slice_mut(cat, u_count, pat);
                d_vec.fill(0.0);
                for (&sv, row) in s_vec.iter().zip(&mat) {
                    for (slot, &pv) in d_vec.iter_mut().zip(row) {
                        *slot += sv * pv;
                    }
                }
                let local_s = normalize_f64_vec20(d_vec);
                dst.scales[cat * u_count + pat] = src.scales[cat * u_count + pat] + local_s;
            }
        }
    }
}

#[inline]
fn normalize_f64_vec20(vec20: &mut [f64]) -> f64 {
    let mut max_val = 0.0_f64;
    for v in vec20.iter_mut() {
        let c = if v.is_finite() && *v > 0.0 { *v } else { 0.0 };
        *v = c;
        if c > max_val {
            max_val = c;
        }
    }
    if !max_val.is_finite() || max_val <= 0.0 {
        vec20.fill(1.0);
        return -700.0;
    }
    let inv = 1.0 / max_val;
    for v in vec20.iter_mut() {
        *v *= inv;
    }
    max_val.ln()
}

/// Element-wise multiplies two normalized CLV blocks into `out` and renormalizes.
fn multiply_clv_blocks(
    a: &PatternClvBlock,
    b: &PatternClvBlock,
    u_count: usize,
    out: &mut PatternClvBlock,
) {
    for cat in 0..4 {
        for pat in 0..u_count {
            let sa = a.slice(cat, u_count, pat);
            let sb = b.slice(cat, u_count, pat);
            let dst = out.slice_mut(cat, u_count, pat);
            for ((slot, &va), &vb) in dst.iter_mut().zip(sa).zip(sb) {
                *slot = va * vb;
            }
            let ls = normalize_f64_vec20(dst);
            out.scales[cat * u_count + pat] =
                a.scales[cat * u_count + pat] + b.scales[cat * u_count + pat] + ls;
        }
    }
}

/// Multiplies `a`, `b`, and stationary `pi` into `out` and renormalizes (used at the trifurcated root).
fn multiply_clv_blocks_with_pi(
    a: &PatternClvBlock,
    b: &PatternClvBlock,
    pi: &[f64; 20],
    u_count: usize,
    out: &mut PatternClvBlock,
) {
    for cat in 0..4 {
        for pat in 0..u_count {
            let sa = a.slice(cat, u_count, pat);
            let sb = b.slice(cat, u_count, pat);
            let dst = out.slice_mut(cat, u_count, pat);
            for i in 0..20 {
                dst[i] = pi[i] * sa[i] * sb[i];
            }
            let ls = normalize_f64_vec20(dst);
            out.scales[cat * u_count + pat] =
                a.scales[cat * u_count + pat] + b.scales[cat * u_count + pat] + ls;
        }
    }
}

/// Reusable quartet scratch buffers for NNI sweeps, branch optimization, and 5-branch `aBayes`.
struct QuartetScratch {
    m_a: PatternClvBlock,
    m_b: PatternClvBlock,
    m_c: PatternClvBlock,
    m_d: PatternClvBlock,
    side_u: PatternClvBlock,
    side_v: PatternClvBlock,
    raw_a: PatternClvBlock,
    raw_b: PatternClvBlock,
    raw_c: PatternClvBlock,
    raw_d: PatternClvBlock,
}

impl QuartetScratch {
    fn new(u_count: usize) -> Self {
        Self {
            m_a: PatternClvBlock::new(u_count),
            m_b: PatternClvBlock::new(u_count),
            m_c: PatternClvBlock::new(u_count),
            m_d: PatternClvBlock::new(u_count),
            side_u: PatternClvBlock::new(u_count),
            side_v: PatternClvBlock::new(u_count),
            raw_a: PatternClvBlock::new(u_count),
            raw_b: PatternClvBlock::new(u_count),
            raw_c: PatternClvBlock::new(u_count),
            raw_d: PatternClvBlock::new(u_count),
        }
    }
}

/// Cohesive 5-branch local polish context for Anisimova et al. (2011) `aBayes` / `aLRT`.
struct FiveBranchPolishSpec<'a> {
    raw_x: &'a PatternClvBlock,
    raw_y: &'a PatternClvBlock,
    raw_z: &'a PatternClvBlock,
    raw_w: &'a PatternClvBlock,
    adj_t: [f64; 4],
    w_needs_pi_after_prop: bool,
}

/// Cohesive 4-arm mutable quartet workspace for `((X, Y), (Z, W))`.
struct QuartetArms<'a> {
    m_x: &'a mut PatternClvBlock,
    m_y: &'a mut PatternClvBlock,
    m_z: &'a mut PatternClvBlock,
    m_w_with_pi: &'a mut PatternClvBlock,
    side_u: &'a mut PatternClvBlock,
    side_v: &'a mut PatternClvBlock,
}

/// Evaluates an alternative quartet topology `((X, Y), (Z, W))` with optional local 5-branch
/// optimization (Anisimova et al. 2011 / `PhyML`) and returns `(best_ll, best_central_t)`.
fn evaluate_quartet_topology(
    ws: &mut MlNniWorkspace<'_>,
    arms: &mut QuartetArms<'_>,
    init_e: f64,
    polish: Option<(
        FiveBranchPolishSpec<'_>,
        &mut PatternClvBlock,
        &mut PatternClvBlock,
    )>,
) -> (f64, f64) {
    let u_count = ws.patterns.pattern_count;
    multiply_clv_blocks(arms.m_x, arms.m_y, u_count, arms.side_u);
    multiply_clv_blocks(arms.m_z, arms.m_w_with_pi, u_count, arms.side_v);
    ws.prepare_edge_eigen_projection(arms.side_v, arms.side_u);
    let (mut t_e, mut best_ll) = ws.optimize_prepared_edge(init_e, 10);

    if let Some((spec, msg_e, outside_arm)) = polish {
        polish_quartet_five_branches(ws, arms, &spec, msg_e, outside_arm, &mut t_e, &mut best_ll);
    }
    (best_ll, t_e)
}

fn polish_quartet_five_branches(
    ws: &mut MlNniWorkspace<'_>,
    arms: &mut QuartetArms<'_>,
    spec: &FiveBranchPolishSpec<'_>,
    msg_e: &mut PatternClvBlock,
    outside_arm: &mut PatternClvBlock,
    t_e: &mut f64,
    best_ll: &mut f64,
) {
    let u_count = ws.patterns.pattern_count;
    let mut t_arms = spec.adj_t;

    for _ in 0..12 {
        let prev_ll = *best_ll;

        // Optimize X & Y arms on the u-side of central edge
        ws.propagate_block(arms.side_v, *t_e, true, msg_e);
        multiply_clv_blocks(msg_e, arms.m_y, u_count, outside_arm);
        ws.prepare_edge_eigen_projection(outside_arm, spec.raw_x);
        let (tx, llx) = ws.optimize_prepared_edge(t_arms[0].max(1e-3), 8);
        if llx > *best_ll {
            *best_ll = llx;
            t_arms[0] = tx;
            ws.propagate_block(spec.raw_x, tx, false, arms.m_x);
        }

        multiply_clv_blocks(msg_e, arms.m_x, u_count, outside_arm);
        ws.prepare_edge_eigen_projection(outside_arm, spec.raw_y);
        let (ty, lly) = ws.optimize_prepared_edge(t_arms[1].max(1e-3), 8);
        if lly > *best_ll {
            *best_ll = lly;
            t_arms[1] = ty;
            ws.propagate_block(spec.raw_y, ty, false, arms.m_y);
        }

        // Propagate refreshed side_u across central edge to optimize Z & W arms
        multiply_clv_blocks(arms.m_x, arms.m_y, u_count, arms.side_u);
        ws.propagate_block(arms.side_u, *t_e, false, msg_e);

        multiply_clv_blocks(msg_e, arms.m_w_with_pi, u_count, outside_arm);
        ws.prepare_edge_eigen_projection(outside_arm, spec.raw_z);
        let (tz, llz) = ws.optimize_prepared_edge(t_arms[2].max(1e-3), 8);
        if llz > *best_ll {
            *best_ll = llz;
            t_arms[2] = tz;
            ws.propagate_block(spec.raw_z, tz, false, arms.m_z);
        }

        // Unconditionally optimize the 5th branch W on EVERY internal edge (`INV-E63-EXACT-GAMMA4-ABAYES-4`),
        // preserving exact unrooted Pulley/anchor invariance for aBayes & aLRT.
        if spec.w_needs_pi_after_prop {
            multiply_clv_blocks_with_pi(
                msg_e,
                arms.m_z,
                &ws.spectral.stationary_probs_f64,
                u_count,
                outside_arm,
            );
            ws.prepare_edge_eigen_projection(outside_arm, spec.raw_w);
            let (tw, llw) = ws.optimize_prepared_edge(t_arms[3].max(1e-3), 8);
            if llw > *best_ll {
                *best_ll = llw;
                t_arms[3] = tw;
                ws.propagate_block(spec.raw_w, tw, false, arms.m_w_with_pi);
                multiply_pi_in_place(arms.m_w_with_pi, &ws.spectral.stationary_probs_f64, u_count);
            }
        } else {
            // `spec.raw_w` already carries stationary `pi` at `gp = parent[p]`; `outside_arm = msg_e * m_z`
            // is the unpropagated inside CLV at `p` (without `pi`), matching `L_pi^T P(t_w) R`.
            multiply_clv_blocks(msg_e, arms.m_z, u_count, outside_arm);
            ws.prepare_edge_eigen_projection(spec.raw_w, outside_arm);
            let (tw, llw) = ws.optimize_prepared_edge(t_arms[3].max(1e-3), 8);
            if llw > *best_ll {
                *best_ll = llw;
                t_arms[3] = tw;
                ws.propagate_block(spec.raw_w, tw, true, arms.m_w_with_pi);
            }
        }

        // Refresh side_v and polish central edge
        multiply_clv_blocks(arms.m_x, arms.m_y, u_count, arms.side_u);
        multiply_clv_blocks(arms.m_z, arms.m_w_with_pi, u_count, arms.side_v);
        ws.prepare_edge_eigen_projection(arms.side_v, arms.side_u);
        let (te2, lle2) = ws.optimize_prepared_edge((*t_e).max(1e-3), 8);
        if lle2 > *best_ll {
            *t_e = te2;
            *best_ll = lle2;
        }
        if *best_ll - prev_ll < 1e-4 {
            break;
        }
    }
}

fn multiply_pi_in_place(blk: &mut PatternClvBlock, pi: &[f64; 20], u_count: usize) {
    for cat in 0..4 {
        for pat in 0..u_count {
            let s = blk.slice_mut(cat, u_count, pat);
            for (slot, &p) in s.iter_mut().zip(pi) {
                *slot *= p;
            }
            let ls = normalize_f64_vec20(s);
            blk.scales[cat * u_count + pat] += ls;
        }
    }
}

/// Optimizes all `2M - 3` branch lengths of `graph` in one top-down/bottom-up pass using the
/// reusable flat 1D internal-node downward CLV slab (zero per-pass heap allocations), returning
/// the updated exact tree log-likelihood.
fn optimize_all_branch_lengths_pass(
    ws: &mut MlNniWorkspace<'_>,
    graph: &mut UnrootedMlGraph,
    anchor_root: usize,
    scratch: &mut QuartetScratch,
) -> f64 {
    let (parent, postorder) = graph.build_rooted_order(anchor_root);
    let _ = ws.full_upward_pass_and_ll(graph, anchor_root, &parent, &postorder, scratch);
    ws.compute_all_internal_down_clvs(graph, anchor_root, &parent, &postorder, scratch);
    let u_count = ws.patterns.pattern_count;
    let pi = ws.spectral.stationary_probs_f64;

    for &u in postorder.iter().rev() {
        if u == anchor_root {
            continue;
        }
        let p = parent[u];
        let cur_len = graph.edge_len(p, u);
        if p == anchor_root {
            let others = graph.other_two_neighbors(anchor_root, u);
            ws.propagate_child_upward(others[0].0, others[0].1, &mut scratch.m_c);
            ws.propagate_child_upward(others[1].0, others[1].1, &mut scratch.m_d);
            multiply_clv_blocks_with_pi(
                &scratch.m_c,
                &scratch.m_d,
                &pi,
                u_count,
                &mut scratch.side_v,
            );
        } else {
            let sibs = graph.other_two_neighbors(p, parent[p]);
            let sib = if sibs[0].0 == u { sibs[1] } else { sibs[0] };
            ws.propagate_child_upward(sib.0, sib.1, &mut scratch.m_c);
            ws.copy_down_internal(p, &mut scratch.m_d);
            multiply_clv_blocks(&scratch.m_d, &scratch.m_c, u_count, &mut scratch.side_v);
        }
        ws.fill_unpropagated_node_clv(u, &mut scratch.side_u);
        ws.prepare_edge_eigen_projection(&scratch.side_v, &scratch.side_u);
        let (opt_t, _) = ws.optimize_prepared_edge(cur_len, 10);
        graph.set_edge_len(p, u, opt_t);

        if !graph.is_leaf(u) {
            ws.propagate_block(&scratch.side_v, opt_t, true, &mut scratch.m_a);
            ws.store_down_internal(u, &scratch.m_a);
        }
    }

    ws.full_upward_pass_and_ll(graph, anchor_root, &parent, &postorder, scratch)
}

#[derive(Copy, Clone)]
struct NniSwapProposal {
    delta_ll: f64,
    u: usize,
    p: usize,
    a_node: usize,
    b_node: usize,
    c_node: usize,
    swap_child: usize,
    new_e_len: f64,
}

fn collect_improving_nni_proposals(
    ws: &mut MlNniWorkspace<'_>,
    graph: &UnrootedMlGraph,
    anchor_root: usize,
    parent: &[usize],
    postorder: &[usize],
    scratch: &mut QuartetScratch,
) -> Vec<NniSwapProposal> {
    let u_count = ws.patterns.pattern_count;
    let pi = ws.spectral.stationary_probs_f64;
    let mut proposals = Vec::new();

    for &u in postorder.iter().rev() {
        if u == anchor_root || graph.is_leaf(u) {
            continue;
        }
        let p = parent[u];
        let u_ch = graph.other_two_neighbors(u, p);
        let (a_node, t_a) = u_ch[0];
        let (b_node, t_b) = u_ch[1];
        let t_e = graph.edge_len(p, u);

        ws.propagate_child_upward(a_node, t_a, &mut scratch.m_a);
        ws.propagate_child_upward(b_node, t_b, &mut scratch.m_b);

        let c_node = if p == anchor_root {
            let p_oth = graph.other_two_neighbors(anchor_root, u);
            ws.propagate_child_upward(p_oth[0].0, p_oth[0].1, &mut scratch.m_c);
            ws.propagate_child_upward(p_oth[1].0, p_oth[1].1, &mut scratch.m_d);
            multiply_pi_in_place(&mut scratch.m_d, &pi, u_count);
            p_oth[0].0
        } else {
            let p_ch = graph.other_two_neighbors(p, parent[p]);
            let sib = if p_ch[0].0 == u { p_ch[1] } else { p_ch[0] };
            ws.propagate_child_upward(sib.0, sib.1, &mut scratch.m_c);
            ws.copy_down_internal(p, &mut scratch.m_d);
            sib.0
        };

        let (ll_0, _) = evaluate_quartet_topology(
            ws,
            &mut QuartetArms {
                m_x: &mut scratch.m_a,
                m_y: &mut scratch.m_b,
                m_z: &mut scratch.m_c,
                m_w_with_pi: &mut scratch.m_d,
                side_u: &mut scratch.side_u,
                side_v: &mut scratch.side_v,
            },
            t_e,
            None,
        );
        let (ll_1, te_1) = evaluate_quartet_topology(
            ws,
            &mut QuartetArms {
                m_x: &mut scratch.m_a,
                m_y: &mut scratch.m_c,
                m_z: &mut scratch.m_b,
                m_w_with_pi: &mut scratch.m_d,
                side_u: &mut scratch.side_u,
                side_v: &mut scratch.side_v,
            },
            t_e,
            None,
        );
        let (ll_2, te_2) = evaluate_quartet_topology(
            ws,
            &mut QuartetArms {
                m_x: &mut scratch.m_b,
                m_y: &mut scratch.m_c,
                m_z: &mut scratch.m_a,
                m_w_with_pi: &mut scratch.m_d,
                side_u: &mut scratch.side_u,
                side_v: &mut scratch.side_v,
            },
            t_e,
            None,
        );

        if ll_1 >= ll_2 && ll_1 > ll_0 + NNI_DELTA_LL_EPS {
            proposals.push(NniSwapProposal {
                delta_ll: ll_1 - ll_0,
                u,
                p,
                a_node,
                b_node,
                c_node,
                swap_child: b_node,
                new_e_len: te_1,
            });
        } else if ll_2 > ll_0 + NNI_DELTA_LL_EPS {
            proposals.push(NniSwapProposal {
                delta_ll: ll_2 - ll_0,
                u,
                p,
                a_node,
                b_node,
                c_node,
                swap_child: a_node,
                new_e_len: te_2,
            });
        }
    }
    proposals
}

/// Runs one bounded ML-NNI sweep across all `M - 3` internal edges: evaluates all edges read-only
/// against the consistent `(up, down)` state, greedily applies strictly vertex-disjoint improving
/// swaps (`delta_ll > NNI_DELTA_LL_EPS`), and enforces strict global log-likelihood monotonicity
/// (falling back to the single best swap if multi-swap interaction does not improve global `ll`).
fn run_ml_nni_sweep(
    ws: &mut MlNniWorkspace<'_>,
    graph: &mut UnrootedMlGraph,
    anchor_root: usize,
    scratch: &mut QuartetScratch,
) -> (usize, f64) {
    let (parent, postorder) = graph.build_rooted_order(anchor_root);
    let ll_before = ws.full_upward_pass_and_ll(graph, anchor_root, &parent, &postorder, scratch);
    ws.compute_all_internal_down_clvs(graph, anchor_root, &parent, &postorder, scratch);

    let mut proposals =
        collect_improving_nni_proposals(ws, graph, anchor_root, &parent, &postorder, scratch);
    if proposals.is_empty() {
        return (0, ll_before);
    }
    proposals.sort_unstable_by(|a, b| {
        b.delta_ll
            .total_cmp(&a.delta_ll)
            .then_with(|| a.u.cmp(&b.u))
            .then_with(|| a.p.cmp(&b.p))
            .then_with(|| a.swap_child.cmp(&b.swap_child))
            .then_with(|| a.c_node.cmp(&b.c_node))
    });

    let saved_nbrs = graph.nbrs.clone();
    let mut touched = vec![false; graph.node_count];
    let mut swaps = 0usize;
    for prop in &proposals {
        let incident = [prop.u, prop.p, prop.a_node, prop.b_node, prop.c_node];
        if incident.iter().any(|&node| touched[node]) {
            continue;
        }
        graph.apply_nni_swap(prop.u, prop.p, prop.swap_child, prop.c_node, prop.new_e_len);
        for node in incident {
            touched[node] = true;
        }
        swaps += 1;
    }

    let (parent2, postorder2) = graph.build_rooted_order(anchor_root);
    let ll_after = ws.full_upward_pass_and_ll(graph, anchor_root, &parent2, &postorder2, scratch);
    if ll_after > ll_before + NNI_DELTA_LL_EPS * 0.5 {
        return (swaps, ll_after);
    }

    // Strict global monotonicity safeguard: if multi-swap interaction degraded likelihood, roll
    // back and apply only the single highest-gain swap (guaranteed exact improvement on `ll_before`).
    graph.nbrs = saved_nbrs;
    let best = proposals[0];
    graph.apply_nni_swap(best.u, best.p, best.swap_child, best.c_node, best.new_e_len);
    let (parent3, postorder3) = graph.build_rooted_order(anchor_root);
    let ll_best = ws.full_upward_pass_and_ll(graph, anchor_root, &parent3, &postorder3, scratch);
    if ll_best > ll_before {
        (1, ll_best)
    } else {
        graph.nbrs = {
            // Undo best swap cleanly (exact involution)
            graph.apply_nni_swap(best.u, best.p, best.c_node, best.swap_child, best.new_e_len);
            graph.nbrs.clone()
        };
        (0, ll_before)
    }
}

fn copy_clv_block(src: &PatternClvBlock, dst: &mut PatternClvBlock) {
    dst.vals.copy_from_slice(&src.vals);
    dst.scales.copy_from_slice(&src.scales);
}

struct AltQuartetScratch {
    x: PatternClvBlock,
    y: PatternClvBlock,
    z: PatternClvBlock,
    w: PatternClvBlock,
    msg_e: PatternClvBlock,
    outside_arm: PatternClvBlock,
}

impl AltQuartetScratch {
    fn new(u_count: usize) -> Self {
        Self {
            x: PatternClvBlock::new(u_count),
            y: PatternClvBlock::new(u_count),
            z: PatternClvBlock::new(u_count),
            w: PatternClvBlock::new(u_count),
            msg_e: PatternClvBlock::new(u_count),
            outside_arm: PatternClvBlock::new(u_count),
        }
    }
}

struct EdgeSupportContext<'a> {
    graph: &'a UnrootedMlGraph,
    anchor_root: usize,
    parent: &'a [usize],
    pi: [f64; 20],
}

fn eval_polished_alt_quartet(
    ws: &mut MlNniWorkspace<'_>,
    alt: &mut AltQuartetScratch,
    side_u: &mut PatternClvBlock,
    side_v: &mut PatternClvBlock,
    t_e: f64,
    polish: FiveBranchPolishSpec<'_>,
) -> f64 {
    let (ll, _) = evaluate_quartet_topology(
        ws,
        &mut QuartetArms {
            m_x: &mut alt.x,
            m_y: &mut alt.y,
            m_z: &mut alt.z,
            m_w_with_pi: &mut alt.w,
            side_u,
            side_v,
        },
        t_e,
        Some((polish, &mut alt.msg_e, &mut alt.outside_arm)),
    );
    ll
}

fn fill_outside_parent_arm_clv(
    ws: &MlNniWorkspace<'_>,
    ctx: &EdgeSupportContext<'_>,
    p: usize,
    u: usize,
    scratch: &mut QuartetScratch,
) -> (f64, f64, bool) {
    let u_count = ws.patterns.pattern_count;
    if p == ctx.anchor_root {
        let p_oth = ctx.graph.other_two_neighbors(ctx.anchor_root, u);
        ws.fill_unpropagated_node_clv(p_oth[0].0, &mut scratch.raw_c);
        ws.fill_unpropagated_node_clv(p_oth[1].0, &mut scratch.raw_d);
        ws.propagate_child_upward(p_oth[0].0, p_oth[0].1, &mut scratch.m_c);
        ws.propagate_child_upward(p_oth[1].0, p_oth[1].1, &mut scratch.m_d);
        multiply_pi_in_place(&mut scratch.m_d, &ctx.pi, u_count);
        return (p_oth[0].1, p_oth[1].1, true);
    }

    let gp = ctx.parent[p];
    let t_d = ctx.graph.edge_len(gp, p);
    let p_ch = ctx.graph.other_two_neighbors(p, gp);
    let sib = if p_ch[0].0 == u { p_ch[1] } else { p_ch[0] };
    ws.fill_unpropagated_node_clv(sib.0, &mut scratch.raw_c);
    ws.propagate_child_upward(sib.0, sib.1, &mut scratch.m_c);
    ws.copy_down_internal(p, &mut scratch.m_d);

    // Populate `scratch.raw_d` with the exact unpropagated outside CLV at `gp` looking toward `p`
    // (already carrying stationary `pi`) so 5-branch polish optimizes `t_d = len(gp, p)` exactly.
    if gp == ctx.anchor_root {
        let gp_oth = ctx.graph.other_two_neighbors(ctx.anchor_root, p);
        ws.propagate_child_upward(gp_oth[0].0, gp_oth[0].1, &mut scratch.side_u);
        ws.propagate_child_upward(gp_oth[1].0, gp_oth[1].1, &mut scratch.side_v);
        multiply_clv_blocks_with_pi(
            &scratch.side_u,
            &scratch.side_v,
            &ctx.pi,
            u_count,
            &mut scratch.raw_d,
        );
    } else {
        let gp_ch = ctx.graph.other_two_neighbors(gp, ctx.parent[gp]);
        let gp_sib = if gp_ch[0].0 == p { gp_ch[1] } else { gp_ch[0] };
        ws.propagate_child_upward(gp_sib.0, gp_sib.1, &mut scratch.side_u);
        ws.copy_down_internal(gp, &mut scratch.side_v);
        multiply_clv_blocks(
            &scratch.side_v,
            &scratch.side_u,
            u_count,
            &mut scratch.raw_d,
        );
    }
    (sib.1, t_d, false)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "aBayes in [0, 1] and non-negative aLRT stat fit cleanly in f32"
)]
fn compute_single_edge_abayes_alrt(
    ws: &mut MlNniWorkspace<'_>,
    ctx: &EdgeSupportContext<'_>,
    u: usize,
    scratch: &mut QuartetScratch,
    alt: &mut AltQuartetScratch,
) -> EdgeSupportStats {
    let p = ctx.parent[u];
    let u_ch = ctx.graph.other_two_neighbors(u, p);
    let (a_node, t_a) = u_ch[0];
    let (b_node, t_b) = u_ch[1];
    let t_e = ctx.graph.edge_len(p, u);

    ws.fill_unpropagated_node_clv(a_node, &mut scratch.raw_a);
    ws.fill_unpropagated_node_clv(b_node, &mut scratch.raw_b);
    ws.propagate_child_upward(a_node, t_a, &mut scratch.m_a);
    ws.propagate_child_upward(b_node, t_b, &mut scratch.m_b);

    let (t_c, t_d, d_is_root_child) = fill_outside_parent_arm_clv(ws, ctx, p, u, scratch);

    let (ll_0, _) = evaluate_quartet_topology(
        ws,
        &mut QuartetArms {
            m_x: &mut scratch.m_a,
            m_y: &mut scratch.m_b,
            m_z: &mut scratch.m_c,
            m_w_with_pi: &mut scratch.m_d,
            side_u: &mut scratch.side_u,
            side_v: &mut scratch.side_v,
        },
        t_e,
        None,
    );

    copy_clv_block(&scratch.m_a, &mut alt.x);
    copy_clv_block(&scratch.m_c, &mut alt.y);
    copy_clv_block(&scratch.m_b, &mut alt.z);
    copy_clv_block(&scratch.m_d, &mut alt.w);
    let ll_1 = eval_polished_alt_quartet(
        ws,
        alt,
        &mut scratch.side_u,
        &mut scratch.side_v,
        t_e,
        FiveBranchPolishSpec {
            raw_x: &scratch.raw_a,
            raw_y: &scratch.raw_c,
            raw_z: &scratch.raw_b,
            raw_w: &scratch.raw_d,
            adj_t: [t_a, t_c, t_b, t_d],
            w_needs_pi_after_prop: d_is_root_child,
        },
    );

    copy_clv_block(&scratch.m_b, &mut alt.x);
    copy_clv_block(&scratch.m_c, &mut alt.y);
    copy_clv_block(&scratch.m_a, &mut alt.z);
    copy_clv_block(&scratch.m_d, &mut alt.w);
    let ll_2 = eval_polished_alt_quartet(
        ws,
        alt,
        &mut scratch.side_u,
        &mut scratch.side_v,
        t_e,
        FiveBranchPolishSpec {
            raw_x: &scratch.raw_b,
            raw_y: &scratch.raw_c,
            raw_z: &scratch.raw_a,
            raw_w: &scratch.raw_d,
            adj_t: [t_b, t_c, t_a, t_d],
            w_needs_pi_after_prop: d_is_root_child,
        },
    );

    let ll_max = ll_0.max(ll_1).max(ll_2);
    let e0 = (ll_0 - ll_max).exp();
    let e1 = (ll_1 - ll_max).exp();
    let e2 = (ll_2 - ll_max).exp();
    let abayes = (e0 / (e0 + e1 + e2)).clamp(0.0, 1.0);
    let alrt = (2.0 * (ll_0 - ll_1.max(ll_2))).max(0.0);

    EdgeSupportStats {
        abayes_support: abayes as f32,
        alrt_stat: alrt as f32,
    }
}

/// Computes exact Anisimova et al. (2011) `aBayes` & `aLRT` support on every internal edge of the
/// converged unrooted ML tree using local 5-branch optimization on alternative NNI topologies.
fn compute_abayes_and_alrt_supports(
    ws: &mut MlNniWorkspace<'_>,
    graph: &UnrootedMlGraph,
    anchor_root: usize,
    scratch: &mut QuartetScratch,
) -> HashMap<(usize, usize), EdgeSupportStats> {
    let (parent, postorder) = graph.build_rooted_order(anchor_root);
    let _ = ws.full_upward_pass_and_ll(graph, anchor_root, &parent, &postorder, scratch);
    ws.compute_all_internal_down_clvs(graph, anchor_root, &parent, &postorder, scratch);
    let u_count = ws.patterns.pattern_count;
    let ctx = EdgeSupportContext {
        graph,
        anchor_root,
        parent: &parent,
        pi: ws.spectral.stationary_probs_f64,
    };

    let mut supports = HashMap::with_capacity(graph.total_leaves.saturating_sub(3));
    let mut alt = AltQuartetScratch::new(u_count);

    for &u in postorder.iter().rev() {
        if u == anchor_root || graph.is_leaf(u) {
            continue;
        }
        let stats = compute_single_edge_abayes_alrt(ws, &ctx, u, scratch, &mut alt);
        supports.insert(edge_key(parent[u], u), stats);
    }

    supports
}

/// Refines an unrooted binary `BioNJ` adjacency graph (`0..M` leaves, `M..2M-2` internal nodes)
/// using pure-Rust `LG+Γ4+F` ML-NNI, Yang (1994) discrete `Gamma_4(alpha)` 1D Brent MLE,
/// safeguarded Newton–Raphson branch optimization, and Anisimova et al. (2011) `aBayes`/`aLRT`.
///
/// Returns `Ok(Ok(outcome))` when ML-NNI ran, or `Ok(Err(fallback_reason))` when a bounded
/// guard (`M < 4`, `M > 128`, `M * U > 65_536`, or 0 informative columns) triggers clean `BioNJ`
/// fallback (`INV-E63-MLNNI-BOUNDED-MEMORY-3`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "Gamma_4 shape alpha in [0.05, 50.0] fits cleanly in f32"
)]
pub(super) fn refine_unrooted_tree_ml_nni(
    adj: &mut [Vec<(usize, f32)>],
    aligned_matrix: &[u8],
    total_leaves: usize,
    ref_len: usize,
) -> anyhow::Result<Result<MlNniOutcome, MlNniFallbackReason>> {
    if total_leaves < 4 {
        return Ok(Err(MlNniFallbackReason::InsufficientLeaves));
    }
    if total_leaves > ML_NNI_MAX_LEAVES {
        return Ok(Err(MlNniFallbackReason::ExceedsLeafCap));
    }
    let patterns = UniqueSitePatterns::from_aligned_matrix(aligned_matrix, total_leaves, ref_len);
    if patterns.pattern_count == 0 || !patterns.has_canonical_observations {
        return Ok(Err(MlNniFallbackReason::DegenerateAlignment));
    }
    if total_leaves.saturating_mul(patterns.pattern_count) > ML_NNI_MAX_LEAF_PATTERN_CELLS {
        return Ok(Err(MlNniFallbackReason::ExceedsPatternBudget));
    }

    let mut graph = UnrootedMlGraph::from_adj(adj, total_leaves)?;
    let spectral = build_lg_empirical_plus_f_model(&patterns.empirical_aa_freqs);
    let anchor_root = total_leaves;
    let mut alpha = 1.0_f64;
    let mut ws = MlNniWorkspace::new(&patterns, &spectral, yang1994_gamma4_rates(alpha));
    let mut scratch = QuartetScratch::new(patterns.pattern_count);

    // 1. Initial branch-length optimization on BioNJ topology under LG+Γ4(1.0)+F
    let _ = optimize_all_branch_lengths_pass(&mut ws, &mut graph, anchor_root, &mut scratch);

    // 2. Optimize Gamma_4 shape alpha in [0.05, 50.0] via 1D Brent MLE
    alpha = optimize_gamma4_alpha(&mut ws, &graph, anchor_root, &mut scratch);
    ws.rates = yang1994_gamma4_rates(alpha);

    // 3. Bounded-round ML-NNI topology refinement + branch polish
    let _ = optimize_all_branch_lengths_pass(&mut ws, &mut graph, anchor_root, &mut scratch);
    for round in 0..MAX_NNI_ROUNDS {
        let (swaps, _ll_after_nni) =
            run_ml_nni_sweep(&mut ws, &mut graph, anchor_root, &mut scratch);
        if swaps == 0 {
            break;
        }
        let _ = optimize_all_branch_lengths_pass(&mut ws, &mut graph, anchor_root, &mut scratch);
        if round == 0 || round == 2 {
            alpha = optimize_gamma4_alpha(&mut ws, &graph, anchor_root, &mut scratch);
            ws.rates = yang1994_gamma4_rates(alpha);
            let _ =
                optimize_all_branch_lengths_pass(&mut ws, &mut graph, anchor_root, &mut scratch);
        }
    }

    // 4. Final alpha + branch polish and exact Anisimova et al. (2011) aBayes / aLRT support
    alpha = optimize_gamma4_alpha(&mut ws, &graph, anchor_root, &mut scratch);
    ws.rates = yang1994_gamma4_rates(alpha);
    let cur_ll = optimize_all_branch_lengths_pass(&mut ws, &mut graph, anchor_root, &mut scratch);

    let edge_supports =
        compute_abayes_and_alrt_supports(&mut ws, &graph, anchor_root, &mut scratch);
    graph.write_back_to_adj(adj);

    Ok(Ok(MlNniOutcome {
        log_likelihood: cur_ll,
        gamma_alpha: alpha as f32,
        empirical_aa_freqs: patterns.empirical_aa_freqs,
        edge_supports,
    }))
}

/// Optimizes discrete `Gamma_4(alpha)` shape `alpha in [0.05, 50.0]` in log-space via 1D Brent
/// (`ln(alpha)` concentrates evaluations evenly across small and large shapes).
fn optimize_gamma4_alpha(
    ws: &mut MlNniWorkspace<'_>,
    graph: &UnrootedMlGraph,
    anchor_root: usize,
    scratch: &mut QuartetScratch,
) -> f64 {
    let (parent, postorder) = graph.build_rooted_order(anchor_root);
    let lo_ln = GAMMA4_ALPHA_MIN.ln();
    let hi_ln = GAMMA4_ALPHA_MAX.ln();
    let (best_ln, _) = brent_maximize_1d(lo_ln, hi_ln, 1e-2, 14, |ln_a| {
        let a = ln_a.exp().clamp(GAMMA4_ALPHA_MIN, GAMMA4_ALPHA_MAX);
        ws.rates = yang1994_gamma4_rates(a);
        ws.full_upward_pass_and_ll(graph, anchor_root, &parent, &postorder, scratch)
    });
    best_ln.exp().clamp(GAMMA4_ALPHA_MIN, GAMMA4_ALPHA_MAX)
}

/// Evaluates the exact `LG+Γ4+F` log-likelihood of an arbitrary unrooted adjacency graph at fixed
/// `empirical_aa_freqs` and `gamma_alpha` (exposed for brute-force & Pulley-invariance oracles).
#[cfg(test)]
pub(crate) fn evaluate_unrooted_graph_log_likelihood_at_anchor(
    adj: &[Vec<(usize, f32)>],
    aligned_matrix: &[u8],
    total_leaves: usize,
    ref_len: usize,
    emp_pi: &[f64; 20],
    gamma_alpha: f64,
    anchor_root: usize,
) -> anyhow::Result<f64> {
    let patterns = UniqueSitePatterns::from_aligned_matrix(aligned_matrix, total_leaves, ref_len);
    let graph = UnrootedMlGraph::from_adj(adj, total_leaves)?;
    let spectral = build_lg_empirical_plus_f_model(emp_pi);
    let mut ws = MlNniWorkspace::new(&patterns, &spectral, yang1994_gamma4_rates(gamma_alpha));
    let mut scratch = QuartetScratch::new(patterns.pattern_count);
    let (parent, postorder) = graph.build_rooted_order(anchor_root);
    Ok(ws.full_upward_pass_and_ll(&graph, anchor_root, &parent, &postorder, &mut scratch))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pulley_rerooting_invariance_and_brute_force_felsenstein_oracle() {
        // 4-taxon unrooted tree ((0, 1), (2, 3)) with internal nodes 4 and 5:
        // edges: (0,4)=0.12, (1,4)=0.25, (4,5)=0.18, (2,5)=0.31, (3,5)=0.09.
        let t0 = 0.12_f32;
        let t1 = 0.25_f32;
        let te = 0.18_f32;
        let t2 = 0.31_f32;
        let t3 = 0.09_f32;
        let adj = vec![
            vec![(4, t0)],
            vec![(4, t1)],
            vec![(5, t2)],
            vec![(5, t3)],
            vec![(0, t0), (1, t1), (5, te)],
            vec![(2, t2), (3, t3), (4, te)],
        ];
        // 3 site patterns across 4 leaves
        let cols: [[u8; 4]; 3] = [
            [
                Residue::A.as_u8(),
                Residue::A.as_u8(),
                Residue::L.as_u8(),
                Residue::L.as_u8(),
            ],
            [
                Residue::G.as_u8(),
                Residue::S.as_u8(),
                Residue::K.as_u8(),
                Residue::R.as_u8(),
            ],
            [
                Residue::D.as_u8(),
                Residue::E.as_u8(),
                Residue::D.as_u8(),
                Residue::D.as_u8(),
            ],
        ];
        let mut aligned = vec![0_u8; 4 * 3];
        for (c, col) in cols.iter().enumerate() {
            for (leaf, &res) in col.iter().enumerate() {
                aligned[leaf * 3 + c] = res;
            }
        }
        let mut emp_pi = [0.05_f64; 20];
        emp_pi[0] = 0.08;
        emp_pi[1] = 0.02;
        let alpha = 0.75_f64;

        let ll_anchor4 = evaluate_unrooted_graph_log_likelihood_at_anchor(
            &adj, &aligned, 4, 3, &emp_pi, alpha, 4,
        )
        .expect("anchor 4");
        let ll_anchor5 = evaluate_unrooted_graph_log_likelihood_at_anchor(
            &adj, &aligned, 4, 3, &emp_pi, alpha, 5,
        )
        .expect("anchor 5");
        assert!(
            (ll_anchor4 - ll_anchor5).abs() < 1e-10,
            "Pulley rerooting invariance violated: anchor4={ll_anchor4}, anchor5={ll_anchor5}"
        );

        // Independent exact f64 brute-force double sum over all 20 x 20 internal state pairs
        let spectral = build_lg_empirical_plus_f_model(&emp_pi);
        let rates = yang1994_gamma4_rates(alpha);
        let mut brute_ll = 0.0_f64;
        for col in &cols {
            let mut site_lik = 0.0_f64;
            for &r in &rates {
                let p0 = spectral.transition_matrix_f64(f64::from(t0) * r);
                let p1 = spectral.transition_matrix_f64(f64::from(t1) * r);
                let pe = spectral.transition_matrix_f64(f64::from(te) * r);
                let p2 = spectral.transition_matrix_f64(f64::from(t2) * r);
                let p3 = spectral.transition_matrix_f64(f64::from(t3) * r);
                let mut cat_lik = 0.0_f64;
                for x4 in 0..20 {
                    let left =
                        emp_pi[x4] * p0[x4][usize::from(col[0])] * p1[x4][usize::from(col[1])];
                    for x5 in 0..20 {
                        cat_lik += left
                            * pe[x4][x5]
                            * p2[x5][usize::from(col[2])]
                            * p3[x5][usize::from(col[3])];
                    }
                }
                site_lik += 0.25 * cat_lik;
            }
            brute_ll += site_lik.ln();
        }
        assert!(
            (ll_anchor4 - brute_ll).abs() < 1e-10,
            "Felsenstein log-likelihood diverged from brute-force f64 oracle: got={ll_anchor4}, brute={brute_ll}"
        );
    }

    #[test]
    fn abayes_and_alrt_are_anchor_root_invariant_on_five_taxon_tree() {
        // 5-taxon unrooted binary tree: ((0, 1) - 5 - 6(2) - 7 - (3, 4))
        // Internal edges: (5, 6) and (6, 7). Anchoring at 5 makes (6, 7) have p != anchor_root;
        // anchoring at 7 makes (5, 6) have p != anchor_root; anchoring at 6 makes both p == anchor_root.
        let adj = vec![
            vec![(5, 0.14_f32)],
            vec![(5, 0.19_f32)],
            vec![(6, 0.22_f32)],
            vec![(7, 0.16_f32)],
            vec![(7, 0.21_f32)],
            vec![(0, 0.14_f32), (1, 0.19_f32), (6, 0.11_f32)],
            vec![(5, 0.11_f32), (2, 0.22_f32), (7, 0.13_f32)],
            vec![(6, 0.13_f32), (3, 0.16_f32), (4, 0.21_f32)],
        ];
        let seqs: [&[u8]; 5] = [
            b"AAAAACDEFGHIKLMNPQRS",
            b"AAAATCDEFGHIKLMNPQRS",
            b"AAVVVCDEFGHIKLMNPQRT",
            b"GGVVVCDDFGHIKLMNPQRT",
            b"GGVVVCDEFGHIKLMNPQRW",
        ];
        let ref_len = seqs[0].len();
        let mut aligned = vec![0_u8; 5 * ref_len];
        for (leaf, seq) in seqs.iter().enumerate() {
            for (c, &ch) in seq.iter().enumerate() {
                aligned[leaf * ref_len + c] = Residue::from_ascii(ch).expect("aa").as_u8();
            }
        }
        let patterns = UniqueSitePatterns::from_aligned_matrix(&aligned, 5, ref_len);
        let mut graph = UnrootedMlGraph::from_adj(&adj, 5).expect("graph");
        let spectral = build_lg_empirical_plus_f_model(&patterns.empirical_aa_freqs);
        let rates = yang1994_gamma4_rates(0.8);

        let mut ws = MlNniWorkspace::new(&patterns, &spectral, rates);
        let mut scratch = QuartetScratch::new(patterns.pattern_count);
        let _ = optimize_all_branch_lengths_pass(&mut ws, &mut graph, 5, &mut scratch);
        let sup_a5 = compute_abayes_and_alrt_supports(&mut ws, &graph, 5, &mut scratch);
        let sup_a6 = compute_abayes_and_alrt_supports(&mut ws, &graph, 6, &mut scratch);
        let sup_a7 = compute_abayes_and_alrt_supports(&mut ws, &graph, 7, &mut scratch);

        for edge in [edge_key(5, 6), edge_key(6, 7)] {
            let s5 = sup_a5[&edge];
            let s6 = sup_a6[&edge];
            let s7 = sup_a7[&edge];
            assert!(
                (s5.abayes_support - s6.abayes_support).abs() < 3e-3
                    && (s5.abayes_support - s7.abayes_support).abs() < 3e-3,
                "aBayes support on edge {edge:?} must be anchor-root invariant: a5={s5:?}, a6={s6:?}, a7={s7:?}"
            );
            assert!(
                (s5.alrt_stat - s6.alrt_stat).abs() < 2e-2
                    && (s5.alrt_stat - s7.alrt_stat).abs() < 2e-2,
                "aLRT stat on edge {edge:?} must be anchor-root invariant: a5={s5:?}, a6={s6:?}, a7={s7:?}"
            );
        }
    }
}
