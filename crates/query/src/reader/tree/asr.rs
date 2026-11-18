//! 2-Pass Felsenstein Marginal Empirical Bayesian Ancestral Sequence Reconstruction (`ASR`)
//! and Fitch Indel Parsimony (`pvault_query::reader::tree::asr`).

use crate::reader::tree::{PhylogeneticTree, TreeNode, TreeNodeId, TreeNodeKind};
use pvault_codec::delta_codec::CENTROID_GAP_BYTE;
use pvault_core::blosum::{BLOSUM62_BG_PROBS, BLOSUM62_SCORES};
use pvault_core::types::{CentroidCol0, Residue};
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

/// Closed substitution rate model for Ancestral Sequence Reconstruction (`Option<AsrSubstitutionModel>` is 1 byte).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AsrSubstitutionModel {
    /// Empirical BLOSUM62 log-odds scaled transition probabilities along branch lengths.
    #[default]
    #[serde(
        rename = "blosum62",
        alias = "blosum62_empirical",
        alias = "blosum-62",
        alias = "blosum_62"
    )]
    Blosum62Empirical = 1,
    /// Uniform Jukes-Cantor 20-state transition model.
    #[serde(
        rename = "jukes_cantor",
        alias = "jukes-cantor",
        alias = "jc",
        alias = "uniform"
    )]
    UniformJukesCantor = 2,
    /// Le & Gascuel (2008) empirical maximum-likelihood amino acid replacement matrix (`LG`).
    #[serde(rename = "lg", alias = "lg08", alias = "lg_empirical")]
    LgEmpirical = 3,
    /// Whelan & Goldman (2001) empirical maximum-likelihood amino acid replacement matrix (`WAG`).
    #[serde(rename = "wag", alias = "wag01", alias = "wag_empirical")]
    WagEmpirical = 4,
}

impl AsrSubstitutionModel {
    #[inline]
    #[must_use]
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some(s)
                if s.eq_ignore_ascii_case("jukes-cantor")
                    || s.eq_ignore_ascii_case("jukes_cantor")
                    || s.eq_ignore_ascii_case("jc")
                    || s.eq_ignore_ascii_case("uniform") =>
            {
                Self::UniformJukesCantor
            }
            Some(s)
                if s.eq_ignore_ascii_case("lg")
                    || s.eq_ignore_ascii_case("lg08")
                    || s.eq_ignore_ascii_case("lg_empirical") =>
            {
                Self::LgEmpirical
            }
            Some(s)
                if s.eq_ignore_ascii_case("wag")
                    || s.eq_ignore_ascii_case("wag01")
                    || s.eq_ignore_ascii_case("wag_empirical") =>
            {
                Self::WagEmpirical
            }
            _ => Self::Blosum62Empirical,
        }
    }

    /// Fallibly parses a substitution model string, rejecting unknown models
    /// with an explicit error listing the supported models (`"blosum62"`, `"lg"`, `"wag"`, and `"jukes-cantor"`).
    pub fn try_parse(raw: &str) -> anyhow::Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("blosum62")
            || trimmed.eq_ignore_ascii_case("blosum-62")
            || trimmed.eq_ignore_ascii_case("blosum_62")
            || trimmed.eq_ignore_ascii_case("blosum62_empirical")
        {
            Ok(Self::Blosum62Empirical)
        } else if trimmed.eq_ignore_ascii_case("jukes-cantor")
            || trimmed.eq_ignore_ascii_case("jukes_cantor")
            || trimmed.eq_ignore_ascii_case("jc")
            || trimmed.eq_ignore_ascii_case("uniform")
        {
            Ok(Self::UniformJukesCantor)
        } else if trimmed.eq_ignore_ascii_case("lg")
            || trimmed.eq_ignore_ascii_case("lg08")
            || trimmed.eq_ignore_ascii_case("lg_empirical")
        {
            Ok(Self::LgEmpirical)
        } else if trimmed.eq_ignore_ascii_case("wag")
            || trimmed.eq_ignore_ascii_case("wag01")
            || trimmed.eq_ignore_ascii_case("wag_empirical")
        {
            Ok(Self::WagEmpirical)
        } else {
            anyhow::bail!(
                "Invalid ASR substitution model '{trimmed}': supported models are 'blosum62', 'lg', 'wag', and 'jukes-cantor'"
            )
        }
    }

    /// Fallibly parses an optional substitution model string, defaulting `None` or empty strings
    /// to [`Self::Blosum62Empirical`].
    pub fn try_parse_opt(raw: Option<&str>) -> anyhow::Result<Self> {
        match raw {
            Some(s) => Self::try_parse(s),
            None => Ok(Self::Blosum62Empirical),
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Blosum62Empirical => "blosum62",
            Self::UniformJukesCantor => "jukes_cantor",
            Self::LgEmpirical => "lg",
            Self::WagEmpirical => "wag",
        }
    }
}

impl core::str::FromStr for AsrSubstitutionModel {
    type Err = anyhow::Error;

    #[inline]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::try_parse(s)
    }
}

/// Closed posterior confidence classification for an ancestral column call (`Option<AncestralAmbiguity>` is 1 byte).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AncestralAmbiguity {
    /// Posterior probability $P \ge 0.80$.
    #[default]
    #[serde(rename = "confident")]
    Confident = 1,
    /// Posterior probability $P < 0.80$.
    #[serde(rename = "ambiguous")]
    Ambiguous = 2,
}

impl AncestralAmbiguity {
    #[inline]
    #[must_use]
    pub fn from_posterior(prob: f32) -> Self {
        if prob >= 0.80 {
            Self::Confident
        } else {
            Self::Ambiguous
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Confident => "confident",
            Self::Ambiguous => "ambiguous",
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<Option<AsrSubstitutionModel>>() == 1);
    assert!(core::mem::size_of::<Option<AncestralAmbiguity>>() == 1);
};

/// Marginal empirical Bayesian reconstruction at a single centroid column.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AncestralColumnCall {
    pub col: CentroidCol0,
    /// `None` when Fitch indel parsimony determines the ancestor is deleted at this centroid column.
    pub residue: Option<Residue>,
    pub posterior_prob: f32,
    pub alt_residue: Option<Residue>,
    pub alt_posterior_prob: f32,
    pub ambiguity: AncestralAmbiguity,
}

/// Complete Ancestral Sequence Reconstruction (`ASR`) at an internal or leaf `TreeNodeId`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AncestralNodeReconstruction {
    pub node_id: TreeNodeId,
    pub model: AsrSubstitutionModel,
    pub ancestral_fasta_sequence: String,
    pub mean_posterior_prob: f32,
    pub ambiguous_column_count: u16,
    pub columns: Vec<AncestralColumnCall>,
}

/// Closed leaf observation state at a single centroid column.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AsrLeafColumnState {
    /// Deleted/gap column (`0b01`): uniform likelihood `1.0` across all 20 states; row-stochastic sum is `1.0`.
    Gap,
    /// Observed residue (`0b10`): likelihood `1.0` at `idx20` and `1e-6` elsewhere; row-stochastic sum is `(1.0 - 1e-6) * P[a][idx20] + 1e-6`.
    Observed { idx20: u8 },
    /// Unrecognized non-gap byte (`0b10`): uniform likelihood `0.05` across all 20 states; row-stochastic sum is `0.05`.
    Uniform,
}

impl AsrLeafColumnState {
    #[inline]
    const fn indel_bits(self) -> u8 {
        match self {
            Self::Gap => 0b01,
            Self::Observed { .. } | Self::Uniform => 0b10,
        }
    }

    #[inline]
    fn leaf_likelihood(self, state_idx: usize) -> f32 {
        match self {
            Self::Gap => 1.0,
            Self::Observed { idx20 } => {
                if state_idx == usize::from(idx20) {
                    1.0
                } else {
                    1e-6
                }
            }
            Self::Uniform => 0.05,
        }
    }
}

#[inline]
fn transpose_20x20(m: &[[f32; 20]; 20]) -> [[f32; 20]; 20] {
    let mut t = [[0.0_f32; 20]; 20];
    for (r, row) in m.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            t[c][r] = val;
        }
    }
    t
}

/// Single directed parent-to-child step along the root-to-target ancestor chain.
struct AsrDownwardStep {
    child_idx: usize,
    sibling_idx: Option<usize>,
    trans_child: [[f32; 20]; 20],
    trans_sib_t: [[f32; 20]; 20],
}

/// Directed ancestor path from `root_id` to `target_idx` exploiting tree $d$-separation.
enum AsrAncestorPath {
    /// Target is the tree root itself; downward messages are identically `1.0` (`O(1)` resolution).
    RootTarget,
    /// Ordered top-down steps from `root_id` down to `target_idx`.
    DescendantPath(Vec<AsrDownwardStep>),
}

#[inline]
fn build_transposed_branch_matrix(
    model: AsrSubstitutionModel,
    branch_len: f32,
    is_leaf: bool,
) -> [[f32; 20]; 20] {
    let mut mat_t = transpose_20x20(&build_asr_gamma4_transition_matrix(model, branch_len));
    if is_leaf {
        for row in &mut mat_t {
            for p in row.iter_mut() {
                *p = *p + 1e-6 * (1.0 - *p);
            }
        }
    }
    mat_t
}

impl AsrAncestorPath {
    fn build(
        nodes: &[TreeNode],
        root_idx: usize,
        target_idx: usize,
        model: AsrSubstitutionModel,
    ) -> Self {
        if target_idx == root_idx {
            return Self::RootTarget;
        }
        let mut chain = Vec::new();
        let mut cur = target_idx;
        let mut guard = 0usize;
        while cur != root_idx && guard < nodes.len() {
            let Some(parent_id) = nodes.get(cur).and_then(|n| n.parent) else {
                break;
            };
            let parent_idx = parent_id.as_usize();
            let Some(parent_node) = nodes.get(parent_idx) else {
                break;
            };
            let lc = parent_node.left_child.map(TreeNodeId::as_usize);
            let rc = parent_node.right_child.map(TreeNodeId::as_usize);
            let sibling_idx = if lc == Some(cur) {
                rc
            } else if rc == Some(cur) {
                lc
            } else {
                None
            };
            let t_child = nodes
                .get(cur)
                .map_or(0.05, |n| n.branch_length.clamp(1e-4, 5.0));
            let (t_sib, sib_is_leaf) =
                sibling_idx
                    .and_then(|s| nodes.get(s))
                    .map_or((0.05, false), |n| {
                        (
                            n.branch_length.clamp(1e-4, 5.0),
                            matches!(n.kind, TreeNodeKind::Leaf(_)),
                        )
                    });
            chain.push(AsrDownwardStep {
                child_idx: cur,
                sibling_idx,
                trans_child: build_asr_gamma4_transition_matrix(model, t_child),
                trans_sib_t: build_transposed_branch_matrix(model, t_sib, sib_is_leaf),
            });
            cur = parent_idx;
            guard += 1;
        }
        chain.reverse();
        if chain.is_empty() {
            Self::RootTarget
        } else {
            Self::DescendantPath(chain)
        }
    }

    #[inline]
    fn resolve_column(
        &self,
        tree: &PhylogeneticTree,
        col: usize,
        root_idx: usize,
        model: AsrSubstitutionModel,
        up_slab: &[f32],
        indel_slab: &[u8],
    ) -> (bool, [f32; 20]) {
        let c_len = tree.centroid_len as usize;
        let root_bits = indel_slab[root_idx * c_len + col];
        let mut cur_indel = if root_bits == 0b11 {
            if tree.column_non_gap_occupancy(col) >= 0.50 {
                0b10
            } else {
                0b01
            }
        } else if (root_bits & 0b10) != 0 {
            0b10
        } else {
            0b01
        };
        let priors = model_stationary_probs(model);
        let mut cur_down = [0.0_f32; 20];
        for a in 0..20 {
            cur_down[a] = priors[a].max(1e-4);
        }

        if let Self::DescendantPath(steps) = self {
            for step in steps {
                let child_bits = indel_slab[step.child_idx * c_len + col];
                cur_indel = if (child_bits & cur_indel) != 0 {
                    cur_indel
                } else if (child_bits & 0b10) != 0 {
                    0b10
                } else {
                    0b01
                };

                // Stage 1: Factor sibling upward contribution + parent downward weight in O(20^2)
                let sib_contrib = match step.sibling_idx {
                    Some(sib) => tree.child_upward_vector(sib, col, &step.trans_sib_t, up_slab),
                    None => [1.0_f32; 20],
                };
                let mut parent_weight = [0.0_f32; 20];
                for p_state in 0..20 {
                    parent_weight[p_state] = cur_down[p_state] * sib_contrib[p_state];
                }

                // Stage 2: Contract parent_weight with trans_child in O(20^2) via contiguous row AXPY
                let mut next_down = [0.0_f32; 20];
                for (&pw, row) in parent_weight.iter().zip(&step.trans_child) {
                    for (slot, &t_val) in next_down.iter_mut().zip(row) {
                        *slot += pw * t_val;
                    }
                }
                let mut max_d = 0.0_f32;
                for slot in &mut next_down {
                    let val = slot.max(1e-30);
                    *slot = val;
                    if val > max_d {
                        max_d = val;
                    }
                }
                if max_d > 0.0 {
                    let inv_max_d = 1.0 / max_d;
                    for val in &mut next_down {
                        *val *= inv_max_d;
                    }
                }
                cur_down = next_down;
            }
        }

        ((cur_indel & 0b10) != 0, cur_down)
    }
}

impl PhylogeneticTree {
    #[inline]
    #[expect(
        clippy::cast_precision_loss,
        reason = "sampled_leaf_count <= 256 fits in f32 mantissa"
    )]
    fn column_non_gap_occupancy(&self, col: usize) -> f32 {
        let c_len = self.centroid_len as usize;
        let leaf_count = self.sampled_leaf_count as usize;
        if leaf_count == 0 || col >= c_len {
            return 0.0;
        }
        let mut non_gap = 0usize;
        for leaf_idx in 0..leaf_count {
            let byte = self
                .leaf_projection_slab
                .get(leaf_idx * c_len + col)
                .copied()
                .unwrap_or(CENTROID_GAP_BYTE);
            if byte != CENTROID_GAP_BYTE {
                non_gap += 1;
            }
        }
        (non_gap as f32) / (leaf_count as f32)
    }

    #[inline]
    fn leaf_column_state(&self, leaf_idx: usize, col: usize) -> AsrLeafColumnState {
        let c_len = self.centroid_len as usize;
        let leaf_count = self.sampled_leaf_count as usize;
        let byte = if leaf_idx < leaf_count {
            self.leaf_projection_slab
                .get(leaf_idx * c_len + col)
                .copied()
                .unwrap_or(CENTROID_GAP_BYTE)
        } else {
            CENTROID_GAP_BYTE
        };
        if byte == CENTROID_GAP_BYTE {
            AsrLeafColumnState::Gap
        } else if let Some(res) = Residue::from_u8(byte) {
            AsrLeafColumnState::Observed {
                idx20: res.as_u8().min(19),
            }
        } else {
            AsrLeafColumnState::Uniform
        }
    }
}

#[derive(Copy, Clone)]
struct TransposedMatrixCacheEntry {
    branch_bits: u32,
    is_leaf: bool,
    mat_t: [[f32; 20]; 20],
}

impl TransposedMatrixCacheEntry {
    const EMPTY: Self = Self {
        branch_bits: u32::MAX,
        is_leaf: false,
        mat_t: [[0.0_f32; 20]; 20],
    };
}

struct TransposedMatrixCache {
    entries: [TransposedMatrixCacheEntry; 8],
    len: usize,
    next_slot: usize,
}

impl TransposedMatrixCache {
    fn new() -> Self {
        Self {
            entries: [TransposedMatrixCacheEntry::EMPTY; 8],
            len: 0,
            next_slot: 0,
        }
    }

    #[inline]
    fn get_or_build(
        &mut self,
        model: AsrSubstitutionModel,
        branch_len: f32,
        is_leaf: bool,
    ) -> [[f32; 20]; 20] {
        let branch_bits = branch_len.to_bits();
        for entry in &self.entries[..self.len] {
            if entry.branch_bits == branch_bits && entry.is_leaf == is_leaf {
                return entry.mat_t;
            }
        }
        let slot = if self.len < 8 {
            let s = self.len;
            self.len += 1;
            s
        } else {
            let s = self.next_slot;
            self.next_slot = (self.next_slot + 1) & 7;
            s
        };
        let mat_t = build_transposed_branch_matrix(model, branch_len, is_leaf);
        self.entries[slot] = TransposedMatrixCacheEntry {
            branch_bits,
            is_leaf,
            mat_t,
        };
        mat_t
    }
}

impl PhylogeneticTree {
    #[inline]
    fn child_upward_vector(
        &self,
        child_idx: usize,
        col: usize,
        trans_child_t: &[[f32; 20]; 20],
        up_slab: &[f32],
    ) -> [f32; 20] {
        if matches!(self.nodes[child_idx].kind, TreeNodeKind::Leaf(_)) {
            match self.leaf_column_state(child_idx, col) {
                AsrLeafColumnState::Gap => [1.0_f32; 20],
                AsrLeafColumnState::Uniform => [0.05_f32; 20],
                AsrLeafColumnState::Observed { idx20 } => trans_child_t[usize::from(idx20)],
            }
        } else {
            let c_len = self.centroid_len as usize;
            let base_child = (child_idx * c_len + col) * 20;
            let child_up = &up_slab[base_child..base_child + 20];
            let mut out = [0.0_f32; 20];
            for (&cu, col_vec) in child_up.iter().zip(trans_child_t) {
                for (slot, &t_val) in out.iter_mut().zip(col_vec) {
                    *slot += t_val * cu;
                }
            }
            out
        }
    }

    fn compute_upward_felsenstein_slabs(
        &self,
        postorder: &[usize],
        target_idx: usize,
        model: AsrSubstitutionModel,
    ) -> (Vec<f32>, Vec<u8>) {
        let num_nodes = self.nodes.len();
        let c_len = self.centroid_len as usize;
        let mut up_slab = vec![0.0_f32; num_nodes * c_len * 20];
        let mut indel_slab = vec![0_u8; num_nodes * c_len];
        let mut mat_cache = TransposedMatrixCache::new();

        for &u in postorder {
            let node = &self.nodes[u];
            match node.kind {
                TreeNodeKind::Leaf(_) => {
                    for c in 0..c_len {
                        let state = self.leaf_column_state(u, c);
                        indel_slab[u * c_len + c] = state.indel_bits();
                        if u == target_idx {
                            let base = (u * c_len + c) * 20;
                            for a in 0..20 {
                                up_slab[base + a] = state.leaf_likelihood(a);
                            }
                        }
                    }
                }
                TreeNodeKind::Internal { .. } => {
                    let lc = node.left_child.map(TreeNodeId::as_usize);
                    let rc = node.right_child.map(TreeNodeId::as_usize);
                    let (t_l, is_leaf_l) =
                        lc.and_then(|i| self.nodes.get(i))
                            .map_or((0.05, false), |n| {
                                (
                                    n.branch_length.clamp(1e-4, 5.0),
                                    matches!(n.kind, TreeNodeKind::Leaf(_)),
                                )
                            });
                    let (t_r, is_leaf_r) =
                        rc.and_then(|i| self.nodes.get(i))
                            .map_or((0.05, false), |n| {
                                (
                                    n.branch_length.clamp(1e-4, 5.0),
                                    matches!(n.kind, TreeNodeKind::Leaf(_)),
                                )
                            });
                    let trans_l_t = mat_cache.get_or_build(model, t_l, is_leaf_l);
                    let trans_r_t = mat_cache.get_or_build(model, t_r, is_leaf_r);

                    for c in 0..c_len {
                        let s_l = lc.map_or(0b10, |l| indel_slab[l * c_len + c]);
                        let s_r = rc.map_or(0b10, |r| indel_slab[r * c_len + c]);
                        let inter = s_l & s_r;
                        indel_slab[u * c_len + c] = if inter != 0 { inter } else { s_l | s_r };

                        let l_vec = match lc {
                            Some(l) => self.child_upward_vector(l, c, &trans_l_t, &up_slab),
                            None => [1.0_f32; 20],
                        };
                        let r_vec = match rc {
                            Some(r) => self.child_upward_vector(r, c, &trans_r_t, &up_slab),
                            None => [1.0_f32; 20],
                        };

                        let base_u = (u * c_len + c) * 20;
                        let up_slice = &mut up_slab[base_u..base_u + 20];
                        let mut max_val = 0.0_f32;
                        for ((slot, &lv), &rv) in up_slice.iter_mut().zip(&l_vec).zip(&r_vec) {
                            let prod = (lv * rv).max(1e-30);
                            *slot = prod;
                            if prod > max_val {
                                max_val = prod;
                            }
                        }
                        if max_val > 0.0 {
                            let inv_max = 1.0 / max_val;
                            for slot in up_slice {
                                *slot *= inv_max;
                            }
                        }
                    }
                }
            }
        }

        (up_slab, indel_slab)
    }

    fn collect_postorder_indices(&self, root_idx: usize) -> Vec<usize> {
        let mut postorder = Vec::with_capacity(self.nodes.len());
        let mut stack = vec![(root_idx, false)];
        while let Some((u, visited)) = stack.pop() {
            let Some(node) = self.nodes.get(u) else {
                continue;
            };
            if visited {
                postorder.push(u);
            } else {
                stack.push((u, true));
                if let Some(rc) = node.right_child {
                    stack.push((rc.as_usize(), false));
                }
                if let Some(lc) = node.left_child {
                    stack.push((lc.as_usize(), false));
                }
            }
        }
        postorder
    }

    /// Reconstructs the ancestral sequence at `node_id` using 2-pass Felsenstein marginal empirical
    /// Bayesian pruning + Fitch indel state parsimony over `self.leaf_projection_slab`.
    pub fn reconstruct_ancestral_node(
        &self,
        node_id: TreeNodeId,
        model: AsrSubstitutionModel,
    ) -> anyhow::Result<AncestralNodeReconstruction> {
        let target_idx = node_id.as_usize();
        if target_idx >= self.nodes.len() {
            anyhow::bail!(
                "TreeNodeId {} out of bounds (tree has {} nodes)",
                node_id.get(),
                self.nodes.len()
            );
        }
        let c_len = self.centroid_len as usize;
        let leaf_count = self.sampled_leaf_count as usize;
        if c_len == 0 || leaf_count == 0 || self.nodes.is_empty() {
            return Ok(AncestralNodeReconstruction {
                node_id,
                model,
                ancestral_fasta_sequence: String::new(),
                mean_posterior_prob: 1.0,
                ambiguous_column_count: 0,
                columns: Vec::new(),
            });
        }

        let root_idx = self.root.unwrap_or(node_id).as_usize();
        let postorder = self.collect_postorder_indices(root_idx);
        let (up_slab, indel_slab) =
            self.compute_upward_felsenstein_slabs(&postorder, target_idx, model);
        let ancestor_path = AsrAncestorPath::build(&self.nodes, root_idx, target_idx, model);

        let mut columns = Vec::with_capacity(c_len);
        let mut fasta = String::with_capacity(c_len);
        let mut prob_sum = 0.0_f32;
        let mut active_cols = 0_u32;
        let mut ambiguous_count = 0_u16;

        for c in 0..c_len {
            let Some(col) = CentroidCol0::try_from_usize(c) else {
                continue;
            };
            let (is_present, target_down) =
                ancestor_path.resolve_column(self, c, root_idx, model, &up_slab, &indel_slab);
            if !is_present {
                columns.push(AncestralColumnCall {
                    col,
                    residue: None,
                    posterior_prob: 1.0,
                    alt_residue: None,
                    alt_posterior_prob: 0.0,
                    ambiguity: AncestralAmbiguity::Confident,
                });
                continue;
            }

            let base = (target_idx * c_len + c) * 20;
            let call = classify_posterior_column(col, &up_slab[base..base + 20], &target_down);
            if call.ambiguity == AncestralAmbiguity::Ambiguous {
                ambiguous_count = ambiguous_count.saturating_add(1);
            }
            if let Some(res) = call.residue {
                fasta.push(res.to_char());
            }
            prob_sum += call.posterior_prob;
            active_cols += 1;
            columns.push(call);
        }

        #[expect(
            clippy::cast_precision_loss,
            reason = "active_cols <= centroid_len <= 65535 fits exactly in f32 mantissa"
        )]
        let mean_posterior_prob = if active_cols > 0 {
            (prob_sum / (active_cols as f32)).clamp(0.0, 1.0)
        } else {
            1.0
        };

        Ok(AncestralNodeReconstruction {
            node_id,
            model,
            ancestral_fasta_sequence: fasta,
            mean_posterior_prob,
            ambiguous_column_count: ambiguous_count,
            columns,
        })
    }
}

#[inline]
fn classify_posterior_column(
    col: CentroidCol0,
    up_col: &[f32],
    down_col: &[f32; 20],
) -> AncestralColumnCall {
    let mut post = [0.0_f32; 20];
    let mut sum = 0.0_f32;
    for a in 0..20 {
        let p = up_col[a] * down_col[a];
        post[a] = p;
        sum += p;
    }
    if sum > 0.0 {
        for p in &mut post {
            *p /= sum;
        }
    } else {
        post.fill(0.05);
    }

    let mut best_a = 0_usize;
    let mut best_p = -1.0_f32;
    let mut second_a = 1_usize;
    let mut second_p = -1.0_f32;
    for (a, &p) in post.iter().enumerate() {
        if p > best_p {
            second_a = best_a;
            second_p = best_p;
            best_a = a;
            best_p = p;
        } else if p > second_p {
            second_a = a;
            second_p = p;
        }
    }

    let best_res = Residue::ALL[best_a];
    let alt_res = Residue::ALL[second_a];
    let best_prob = best_p.clamp(0.0, 1.0);
    let alt_prob = second_p.clamp(0.0, 1.0);
    AncestralColumnCall {
        col,
        residue: Some(best_res),
        posterior_prob: best_prob,
        alt_residue: Some(alt_res),
        alt_posterior_prob: alt_prob,
        ambiguity: AncestralAmbiguity::from_posterior(best_prob),
    }
}

/// Mapping from standard PAML amino acid order (`A R N D C Q E G H I L K M F P S T W Y V`)
/// to `Residue` alphabetical order (`A C D E F G H I K L M N P Q R S T V W Y`).
const PAML_TO_RESIDUE: [usize; 20] = [
    0, 14, 11, 2, 1, 13, 3, 5, 6, 7, 9, 8, 10, 4, 12, 15, 16, 18, 19, 17,
];

/// Le & Gascuel (2008) `LG` lower-triangular exchangeability matrix (190 entries in PAML order).
const LG_EXCHANGEABILITIES_PAML: [f64; 190] = [
    0.425_093, 0.276_818, 0.751_878, 0.395_144, 0.123_954, 5.076_149, 2.489_084, 0.534_551,
    0.528_768, 0.062_556, 0.969_894, 2.807_908, 1.695_752, 0.523_386, 0.084_808, 1.038_545,
    0.363_970, 0.541_712, 5.243_870, 0.003_499, 4.128_591, 0.573_302, 0.316_954, 1.437_645,
    0.844_926, 0.563_304, 0.267_959, 0.348_847, 0.108_882, 2.426_655, 4.268_426, 0.990_012,
    0.640_993, 1.298_663, 0.927_114, 3.908_722, 0.570_068, 0.479_636, 0.142_635, 0.126_901,
    0.072_854, 0.195_502, 0.064_139, 0.044_265, 0.010_690, 0.108_882, 0.395_337, 0.130_037,
    0.029_890, 0.594_007, 0.076_701, 0.266_639, 0.301_848, 0.068_427, 10.649_107, 0.535_797,
    6.326_067, 2.145_078, 0.282_959, 0.013_266, 3.234_294, 1.807_177, 0.296_636, 0.697_264,
    0.159_069, 0.137_500, 0.893_680, 1.105_251, 0.479_855, 0.890_192, 1.672_569, 0.858_151,
    0.113_633, 0.630_634, 4.257_466, 4.773_765, 0.332_783, 0.023_731, 0.024_592, 0.894_197,
    0.098_852, 0.071_774, 0.183_552, 0.089_525, 1.112_727, 0.682_139, 2.597_105, 2.020_366,
    0.024_268, 1.798_853, 0.695_128, 0.331_284, 0.161_787, 0.394_456, 0.075_382, 0.624_294,
    0.419_409, 0.196_645, 0.508_851, 0.078_281, 0.390_322, 0.094_464, 0.182_287, 0.296_501,
    0.346_317, 4.727_182, 0.857_928, 4.008_358, 2.139_501, 1.184_541, 2.550_201, 0.972_372,
    1.223_828, 0.084_235, 0.332_533, 1.018_879, 0.195_251, 0.099_921, 0.611_973, 0.049_906,
    2.188_158, 0.423_881, 0.114_153, 0.362_559, 0.584_262, 1.148_480, 0.758_478, 0.290_084,
    1.368_160, 1.915_368, 1.261_775, 0.539_543, 0.306_674, 1.272_717, 0.358_858, 1.816_831,
    6.472_279, 0.111_660, 0.248_838, 0.187_066, 0.023_918, 0.670_128, 0.236_199, 0.077_852,
    0.373_918, 0.597_054, 0.126_466, 0.619_632, 0.049_906, 0.427_036, 2.457_121, 0.095_131,
    0.248_771, 0.089_613, 0.195_081, 0.262_969, 0.314_440, 0.135_107, 0.566_559, 0.291_148,
    0.119_013, 0.083_688, 0.152_391, 5.306_834, 1.225_913, 0.400_547, 0.131_532, 0.196_979,
    0.249_060, 3.151_815, 2.541_793, 0.170_435, 0.091_329, 0.037_967, 1.959_291, 0.210_332,
    0.245_034, 0.076_220, 0.119_512, 10.641_783, 1.702_745, 0.185_202, 1.898_718, 0.654_683,
    0.296_501, 1.526_557, 0.219_061, 1.381_770, 0.189_510, 0.245_841,
];

/// Le & Gascuel (2008) `LG` stationary amino acid frequencies (PAML order).
const LG_FREQS_PAML: [f64; 20] = [
    0.079_066, 0.055_941, 0.041_977, 0.053_052, 0.012_937, 0.040_767, 0.071_586, 0.057_337,
    0.022_355, 0.062_157, 0.099_081, 0.064_600, 0.022_951, 0.042_302, 0.044_040, 0.061_197,
    0.053_287, 0.012_066, 0.034_155, 0.069_147,
];

/// Whelan & Goldman (2001) `WAG` lower-triangular exchangeability matrix (190 entries in PAML order).
const WAG_EXCHANGEABILITIES_PAML: [f64; 190] = [
    0.551_571, 0.509_848, 0.635_346, 0.738_998, 0.147_304, 5.429_420, 1.027_040, 0.528_191,
    0.264_250, 0.030_295, 0.927_568, 3.035_500, 1.543_640, 0.616_783, 0.098_818, 1.582_850,
    0.439_157, 0.947_198, 6.174_160, 0.011_665, 5.469_470, 1.416_720, 0.584_665, 1.458_100,
    0.865_584, 0.165_001, 0.305_674, 0.316_974, 0.890_432, 3.151_890, 0.933_372, 0.423_984,
    0.103_754, 1.529_850, 0.804_571, 4.294_110, 0.682_355, 0.727_642, 0.196_123, 0.171_329,
    0.039_437, 0.314_730, 0.243_570, 0.079_991, 0.130_450, 0.187_247, 0.384_287, 0.251_249,
    0.086_978, 0.302_936, 0.215_737, 0.497_709, 0.137_465, 0.499_462, 8.591_490, 0.906_265,
    2.584_430, 3.212_730, 0.857_928, 0.170_891, 3.899_900, 2.584_850, 0.371_005, 0.893_496,
    0.323_832, 0.257_555, 0.854_021, 0.930_676, 0.781_230, 1.190_630, 1.391_980, 0.679_371,
    0.294_959, 0.795_384, 4.854_020, 6.710_060, 0.211_484, 0.122_164, 0.192_100, 0.397_915,
    0.398_020, 0.154_263, 0.085_137, 0.056_728, 2.115_170, 1.163_920, 0.193_335, 3.974_230,
    0.934_276, 1.443_270, 0.679_489, 0.554_413, 0.415_849, 0.556_896, 0.232_939, 0.977_870,
    0.642_738, 0.515_706, 0.683_162, 0.174_100, 0.193_124, 0.049_865, 0.113_917, 0.141_222,
    0.499_295, 4.378_020, 1.438_550, 0.740_169, 3.805_550, 1.071_760, 1.953_290, 1.033_730,
    1.407_600, 0.185_862, 0.545_931, 1.143_400, 0.320_043, 0.190_599, 0.749_822, 0.131_606,
    2.000_010, 0.381_252, 0.160_136, 0.384_807, 0.525_758, 1.412_270, 0.885_319, 0.106_801,
    1.512_670, 1.473_420, 1.098_810, 0.188_221, 0.355_649, 2.121_110, 0.380_007, 1.386_970,
    6.454_280, 0.114_153, 0.512_984, 0.088_836, 0.065_493, 0.717_070, 0.214_935, 0.133_262,
    0.336_983, 0.249_410, 0.371_866, 0.710_068, 0.116_623, 0.795_122, 1.594_990, 0.139_405,
    0.523_742, 0.113_614, 0.243_570, 0.383_095, 0.543_833, 0.228_925, 0.240_955, 0.191_158,
    0.108_555, 0.219_433, 0.398_618, 3.916_950, 1.545_210, 0.428_437, 0.301_548, 0.312_984,
    0.249_410, 1.966_630, 2.008_840, 0.198_221, 0.291_148, 0.171_329, 1.959_290, 0.334_644,
    0.398_618, 0.138_198, 0.251_249, 7.821_300, 2.058_450, 0.301_548, 1.500_440, 0.782_814,
    0.584_262, 1.386_970, 0.314_440, 0.795_384, 0.365_369, 0.315_054,
];

/// Whelan & Goldman (2001) `WAG` stationary amino acid frequencies (PAML order).
const WAG_FREQS_PAML: [f64; 20] = [
    0.086_627_9,
    0.043_972_0,
    0.039_089_4,
    0.057_045_1,
    0.019_307_8,
    0.036_728_1,
    0.058_058_9,
    0.083_251_8,
    0.024_431_3,
    0.048_466_0,
    0.086_209_0,
    0.062_028_6,
    0.019_502_7,
    0.038_431_9,
    0.045_763_4,
    0.069_517_9,
    0.061_012_7,
    0.014_385_9,
    0.035_274_2,
    0.070_895_6,
];

/// Yang (1994) 4-category discrete Gamma (`Gamma_4`, shape `alpha = 1.0`) rate multipliers (mean `1.0`).
const GAMMA4_ALPHA1_RATES: [f32; 4] = [0.136_953_78, 0.476_751_86, 1.000_000_0, 2.386_294_4];

/// Precomputed spectral decomposition of a reversible $20 \times 20$ amino acid rate generator `Q`.
///
/// Symmetrizes `Q` via `A = Pi^{1/2} Q Pi^{-1/2} = U Lambda U^T`
/// and stores `L_{ak} = pi_a^{-1/2} U_{ak}` and `R_{kb} = U_{bk} pi_b^{1/2}` so that
/// `P(t) = exp(t Q) = L diag(exp(lambda_k t)) R`.
struct ReversibleSpectralModel {
    eigenvalues: [f32; 20],
    left_by_mode: [[f32; 20]; 20],
    right_by_mode: [[f32; 20]; 20],
    stationary_probs: [f32; 20],
    stationary_probs_f64: [f64; 20],
    rate_matrix_q: [[f64; 20]; 20],
}

/// Diagonalizes a $20 \times 20$ real symmetric matrix `sym_mat` in-place via cyclic Jacobi rotations,
/// returning `(eigenvalues, eigenvectors_columns)`.
fn jacobi_eigen_symmetric_20x20(mut sym_mat: [[f64; 20]; 20]) -> ([f64; 20], [[f64; 20]; 20]) {
    let mut eig_vecs = [[0.0_f64; 20]; 20];
    for (i, row) in eig_vecs.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for _sweep in 0..64 {
        let mut max_off = 0.0_f64;
        for (p, row) in sym_mat.iter().enumerate() {
            for &val in row.iter().skip(p + 1) {
                max_off = max_off.max(val.abs());
            }
        }
        if max_off < 1e-15 {
            break;
        }

        for p in 0..19 {
            for q in (p + 1)..20 {
                let apq = sym_mat[p][q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = sym_mat[p][p];
                let aqq = sym_mat[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let tan_rot = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let cos_rot = 1.0 / (1.0 + tan_rot * tan_rot).sqrt();
                let sin_rot = tan_rot * cos_rot;

                sym_mat[p][p] = app - tan_rot * apq;
                sym_mat[q][q] = aqq + tan_rot * apq;
                sym_mat[p][q] = 0.0;
                sym_mat[q][p] = 0.0;

                let mut updated_p = [0.0_f64; 20];
                let mut updated_q = [0.0_f64; 20];
                for (idx, (row, (up_p, up_q))) in sym_mat
                    .iter_mut()
                    .zip(updated_p.iter_mut().zip(updated_q.iter_mut()))
                    .enumerate()
                {
                    if idx != p && idx != q {
                        let arp = row[p];
                        let arq = row[q];
                        let new_rp = cos_rot * arp - sin_rot * arq;
                        let new_rq = sin_rot * arp + cos_rot * arq;
                        row[p] = new_rp;
                        row[q] = new_rq;
                        *up_p = new_rp;
                        *up_q = new_rq;
                    }
                }
                for (idx, (&up_p, &up_q)) in updated_p.iter().zip(updated_q.iter()).enumerate() {
                    if idx != p && idx != q {
                        sym_mat[p][idx] = up_p;
                        sym_mat[q][idx] = up_q;
                    }
                }

                for row in &mut eig_vecs {
                    let urp = row[p];
                    let urq = row[q];
                    row[p] = cos_rot * urp - sin_rot * urq;
                    row[q] = sin_rot * urp + cos_rot * urq;
                }
            }
        }
    }

    let mut eigenvalues = [0.0_f64; 20];
    for (i, slot) in eigenvalues.iter_mut().enumerate() {
        *slot = sym_mat[i][i].min(0.0);
    }
    (eigenvalues, eig_vecs)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Normalized stationary probabilities and spectral modes fit in f32"
)]
fn build_reversible_spectral_model(
    exchangeabilities: &[[f64; 20]; 20],
    raw_pi: &[f64; 20],
) -> ReversibleSpectralModel {
    let mut pi = [0.0_f64; 20];
    let mut pi_sum = 0.0_f64;
    for (a, slot) in pi.iter_mut().enumerate() {
        let p = raw_pi[a].max(1e-6);
        *slot = p;
        pi_sum += p;
    }
    for slot in &mut pi {
        *slot /= pi_sum;
    }

    let mut q = [[0.0_f64; 20]; 20];
    let mut mean_rate = 0.0_f64;
    for a in 0..20 {
        let mut row_sum = 0.0_f64;
        for b in 0..20 {
            if a != b {
                let s_ab = f64::midpoint(exchangeabilities[a][b], exchangeabilities[b][a]);
                let q_ab = s_ab * pi[b];
                q[a][b] = q_ab;
                row_sum += q_ab;
            }
        }
        q[a][a] = -row_sum;
        mean_rate += pi[a] * row_sum;
    }

    let inv_rate = if mean_rate > 0.0 {
        1.0 / mean_rate
    } else {
        1.0
    };
    for row in &mut q {
        for val in row.iter_mut() {
            *val *= inv_rate;
        }
    }

    let mut sqrt_pi = [0.0_f64; 20];
    let mut inv_sqrt_pi = [0.0_f64; 20];
    for a in 0..20 {
        let sp = pi[a].sqrt();
        sqrt_pi[a] = sp;
        inv_sqrt_pi[a] = 1.0 / sp;
    }

    let mut sym_a = [[0.0_f64; 20]; 20];
    for a in 0..20 {
        sym_a[a][a] = q[a][a];
        for b in (a + 1)..20 {
            let val = sqrt_pi[a] * q[a][b] * inv_sqrt_pi[b];
            sym_a[a][b] = val;
            sym_a[b][a] = val;
        }
    }

    let (eigenvalues_f64, u) = jacobi_eigen_symmetric_20x20(sym_a);
    let mut eigenvalues = [0.0_f32; 20];
    let mut left_by_mode = [[0.0_f32; 20]; 20];
    let mut right_by_mode = [[0.0_f32; 20]; 20];
    let mut stationary_probs = [0.0_f32; 20];
    for k in 0..20 {
        eigenvalues[k] = eigenvalues_f64[k] as f32;
    }
    for a in 0..20 {
        stationary_probs[a] = pi[a] as f32;
        for k in 0..20 {
            left_by_mode[k][a] = (inv_sqrt_pi[a] * u[a][k]) as f32;
            right_by_mode[k][a] = (u[a][k] * sqrt_pi[a]) as f32;
        }
    }

    ReversibleSpectralModel {
        eigenvalues,
        left_by_mode,
        right_by_mode,
        stationary_probs,
        stationary_probs_f64: pi,
        rate_matrix_q: q,
    }
}

fn unpack_paml_lower_triangle_model(
    lower_tri: &[f64; 190],
    freqs_paml: &[f64; 20],
) -> ReversibleSpectralModel {
    let mut exch = [[0.0_f64; 20]; 20];
    let mut pi = [0.0_f64; 20];
    for paml_i in 0..20 {
        let res_i = PAML_TO_RESIDUE[paml_i];
        pi[res_i] = freqs_paml[paml_i];
    }
    let mut idx = 0usize;
    for paml_r in 1..20 {
        let res_r = PAML_TO_RESIDUE[paml_r];
        for &res_c in &PAML_TO_RESIDUE[..paml_r] {
            let s = lower_tri[idx];
            exch[res_r][res_c] = s;
            exch[res_c][res_r] = s;
            idx += 1;
        }
    }
    build_reversible_spectral_model(&exch, &pi)
}

static BLOSUM62_SPECTRAL: LazyLock<ReversibleSpectralModel> = LazyLock::new(|| {
    let mut exch = [[0.0_f64; 20]; 20];
    let mut pi = [0.0_f64; 20];
    for a in 0..20 {
        pi[a] = f64::from(BLOSUM62_BG_PROBS[a].max(1e-4));
        for b in 0..20 {
            if a != b {
                exch[a][b] = (0.3176 * f64::from(BLOSUM62_SCORES[a][b])).exp();
            }
        }
    }
    build_reversible_spectral_model(&exch, &pi)
});

static LG_SPECTRAL: LazyLock<ReversibleSpectralModel> =
    LazyLock::new(|| unpack_paml_lower_triangle_model(&LG_EXCHANGEABILITIES_PAML, &LG_FREQS_PAML));

static WAG_SPECTRAL: LazyLock<ReversibleSpectralModel> = LazyLock::new(|| {
    unpack_paml_lower_triangle_model(&WAG_EXCHANGEABILITIES_PAML, &WAG_FREQS_PAML)
});

#[inline]
fn model_stationary_probs(model: AsrSubstitutionModel) -> [f32; 20] {
    match model {
        AsrSubstitutionModel::UniformJukesCantor => [0.05_f32; 20],
        AsrSubstitutionModel::Blosum62Empirical => BLOSUM62_SPECTRAL.stationary_probs,
        AsrSubstitutionModel::LgEmpirical => LG_SPECTRAL.stationary_probs,
        AsrSubstitutionModel::WagEmpirical => WAG_SPECTRAL.stationary_probs,
    }
}

/// Returns the normalized rate generator `Q` (`sum_b Q_{ab} = 0`, `-sum_a pi_a Q_{aa} = 1`)
/// and stationary distribution `pi` (`sum_a pi_a = 1`) in `Residue` alphabetical order (`0..20`).
#[must_use]
pub fn asr_rate_matrix_and_stationary_probs(
    model: AsrSubstitutionModel,
) -> ([[f64; 20]; 20], [f64; 20]) {
    match model {
        AsrSubstitutionModel::UniformJukesCantor => {
            let mut q = [[0.0_f64; 20]; 20];
            for (a, row) in q.iter_mut().enumerate() {
                for (b, slot) in row.iter_mut().enumerate() {
                    *slot = if a == b { -1.0 } else { 1.0 / 19.0 };
                }
            }
            (q, [0.05_f64; 20])
        }
        AsrSubstitutionModel::Blosum62Empirical => (
            BLOSUM62_SPECTRAL.rate_matrix_q,
            BLOSUM62_SPECTRAL.stationary_probs_f64,
        ),
        AsrSubstitutionModel::LgEmpirical => {
            (LG_SPECTRAL.rate_matrix_q, LG_SPECTRAL.stationary_probs_f64)
        }
        AsrSubstitutionModel::WagEmpirical => (
            WAG_SPECTRAL.rate_matrix_q,
            WAG_SPECTRAL.stationary_probs_f64,
        ),
    }
}

/// Computes the exact single-rate continuous-time Markov transition matrix `P(t) = exp(t Q)`.
#[must_use]
pub fn build_asr_transition_matrix(
    model: AsrSubstitutionModel,
    branch_len: f32,
) -> [[f32; 20]; 20] {
    let t = branch_len.max(0.0).clamp(1e-4, 10.0);
    let mut mat = [[0.0_f32; 20]; 20];
    match model {
        AsrSubstitutionModel::UniformJukesCantor => {
            let exp_term = (-20.0 * t / 19.0).exp();
            let stay_prob = (1.0 / 20.0) + (19.0 / 20.0) * exp_term;
            let off_prob = ((1.0 / 20.0) - (1.0 / 20.0) * exp_term).max(0.0);
            for (a, row) in mat.iter_mut().enumerate() {
                for (b, slot) in row.iter_mut().enumerate() {
                    *slot = if a == b { stay_prob } else { off_prob };
                }
            }
        }
        AsrSubstitutionModel::Blosum62Empirical
        | AsrSubstitutionModel::LgEmpirical
        | AsrSubstitutionModel::WagEmpirical => {
            let spec = match model {
                AsrSubstitutionModel::LgEmpirical => &*LG_SPECTRAL,
                AsrSubstitutionModel::WagEmpirical => &*WAG_SPECTRAL,
                _ => &*BLOSUM62_SPECTRAL,
            };
            for k in 0..20 {
                let exp_lk = (spec.eigenvalues[k] * t).exp();
                let left_k = &spec.left_by_mode[k];
                let right_k = &spec.right_by_mode[k];
                for (out_row, &l_ak) in mat.iter_mut().zip(left_k.iter()) {
                    let w = l_ak * exp_lk;
                    for (slot, &r_kb) in out_row.iter_mut().zip(right_k.iter()) {
                        *slot += w * r_kb;
                    }
                }
            }
            for out_row in &mut mat {
                let mut row_sum = 0.0_f32;
                for val in out_row.iter_mut() {
                    let clamped = val.max(0.0);
                    *val = clamped;
                    row_sum += clamped;
                }
                if row_sum > 0.0 {
                    let inv_sum = 1.0 / row_sum;
                    for val in out_row.iter_mut() {
                        *val *= inv_sum;
                    }
                } else {
                    *out_row = spec.stationary_probs;
                }
            }
        }
    }
    mat
}

/// Computes the 4-category discrete Gamma (`Gamma_4`, Yang 1994, `alpha = 1.0`) branch transition matrix
/// `P_bar(t) = (1/4) sum_{k=1}^4 exp(r_k t Q)`.
#[must_use]
pub fn build_asr_gamma4_transition_matrix(
    model: AsrSubstitutionModel,
    branch_len: f32,
) -> [[f32; 20]; 20] {
    let t = branch_len.max(0.0).clamp(1e-4, 10.0);
    let mut avg = [[0.0_f32; 20]; 20];
    for &rate in &GAMMA4_ALPHA1_RATES {
        let cat = build_asr_transition_matrix(model, t * rate);
        for (out_row, cat_row) in avg.iter_mut().zip(&cat) {
            for (slot, &val) in out_row.iter_mut().zip(cat_row) {
                *slot += 0.25 * val;
            }
        }
    }
    avg
}

#[cfg(test)]
mod tests {
    use super::{
        AsrSubstitutionModel, TransposedMatrixCache, asr_rate_matrix_and_stationary_probs,
        build_asr_transition_matrix, build_transposed_branch_matrix, model_stationary_probs,
    };

    #[test]
    fn test_asr_substitution_model_parse_and_try_parse_unification() {
        for valid_jc in [
            "jukes-cantor",
            "JUKES-CANTOR",
            "jukes_cantor",
            "jc",
            "uniform",
            " jukes-cantor ",
        ] {
            assert_eq!(
                AsrSubstitutionModel::parse(Some(valid_jc)),
                AsrSubstitutionModel::UniformJukesCantor
            );
            assert_eq!(
                AsrSubstitutionModel::try_parse(valid_jc).unwrap(),
                AsrSubstitutionModel::UniformJukesCantor
            );
        }

        for valid_b62 in [
            "",
            "blosum62",
            "BLOSUM62",
            "blosum-62",
            "blosum_62",
            "blosum62_empirical",
        ] {
            assert_eq!(
                AsrSubstitutionModel::parse(Some(valid_b62)),
                AsrSubstitutionModel::Blosum62Empirical
            );
            assert_eq!(
                AsrSubstitutionModel::try_parse(valid_b62).unwrap(),
                AsrSubstitutionModel::Blosum62Empirical
            );
        }

        for valid_lg in ["lg", "LG", "lg08", "lg_empirical"] {
            assert_eq!(
                AsrSubstitutionModel::parse(Some(valid_lg)),
                AsrSubstitutionModel::LgEmpirical
            );
            assert_eq!(
                AsrSubstitutionModel::try_parse(valid_lg).unwrap(),
                AsrSubstitutionModel::LgEmpirical
            );
        }

        for valid_wag in ["wag", "WAG", "wag01", "wag_empirical"] {
            assert_eq!(
                AsrSubstitutionModel::parse(Some(valid_wag)),
                AsrSubstitutionModel::WagEmpirical
            );
            assert_eq!(
                AsrSubstitutionModel::try_parse(valid_wag).unwrap(),
                AsrSubstitutionModel::WagEmpirical
            );
        }

        assert_eq!(
            AsrSubstitutionModel::try_parse_opt(None).unwrap(),
            AsrSubstitutionModel::Blosum62Empirical
        );

        for invalid in ["jtt", "JTT", "dayhoff", "pam250", "invalid_model"] {
            assert_ne!(
                AsrSubstitutionModel::parse(Some(invalid)),
                AsrSubstitutionModel::LgEmpirical
            );
            let err = AsrSubstitutionModel::try_parse(invalid)
                .unwrap_err()
                .to_string();
            assert!(err.contains("blosum62"), "unexpected error: {err}");
            assert!(err.contains("lg"), "unexpected error: {err}");
            assert!(err.contains("wag"), "unexpected error: {err}");
            assert!(err.contains("jukes-cantor"), "unexpected error: {err}");
        }
    }

    #[test]
    fn test_asr_transition_matrix_stochasticity_detailed_balance_and_semigroup() {
        for model in [
            AsrSubstitutionModel::Blosum62Empirical,
            AsrSubstitutionModel::LgEmpirical,
            AsrSubstitutionModel::WagEmpirical,
            AsrSubstitutionModel::UniformJukesCantor,
        ] {
            let (q, pi_f64) = asr_rate_matrix_and_stationary_probs(model);
            let pi_sum: f64 = pi_f64.iter().sum();
            assert!((pi_sum - 1.0).abs() < 1e-12);
            for a in 0..20 {
                let row_sum: f64 = q[a].iter().sum();
                assert!(
                    row_sum.abs() < 1e-12,
                    "model {model:?} Q row {a} sum {row_sum} != 0.0"
                );
                for b in 0..20 {
                    let lhs = pi_f64[a] * q[a][b];
                    let rhs = pi_f64[b] * q[b][a];
                    assert!(
                        (lhs - rhs).abs() < 1e-12,
                        "model {model:?} Q detailed balance ({a},{b}): {lhs} vs {rhs}"
                    );
                }
            }

            let p_04 = build_asr_transition_matrix(model, 0.4);
            let p_06 = build_asr_transition_matrix(model, 0.6);
            let p_10 = build_asr_transition_matrix(model, 1.0);
            let pi = model_stationary_probs(model);

            for mat in [&p_04, &p_06, &p_10] {
                for (a, row) in mat.iter().enumerate() {
                    let row_sum: f32 = row.iter().sum();
                    assert!(
                        (row_sum - 1.0).abs() < 1e-5,
                        "model {model:?} row {a} sum {row_sum} != 1.0"
                    );
                    for (b, &p_ab) in row.iter().enumerate() {
                        assert!(p_ab >= 0.0, "negative probability {p_ab}");
                        let lhs = pi[a] * p_ab;
                        let rhs = pi[b] * mat[b][a];
                        assert!(
                            (lhs - rhs).abs() < 1e-5,
                            "detailed balance violated for {model:?} ({a},{b}): {lhs} vs {rhs}"
                        );
                    }
                }
            }

            // Chapman-Kolmogorov semigroup identity: P(0.4) * P(0.6) == P(1.0)
            for a in 0..20 {
                for b in 0..20 {
                    let mut prod = 0.0_f32;
                    for k in 0..20 {
                        prod += p_04[a][k] * p_06[k][b];
                    }
                    let direct = p_10[a][b];
                    assert!(
                        (prod - direct).abs() < 1e-5,
                        "Chapman-Kolmogorov violated for {model:?} ({a},{b}): {prod} vs {direct}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_transposed_matrix_cache_no_xor_collision_across_1ulp_and_is_leaf() {
        let mut cache = TransposedMatrixCache::new();
        let len_a = 0.5_f32;
        let len_b = f32::from_bits(len_a.to_bits() ^ 1);
        assert_eq!(
            len_a.to_bits() ^ u32::from(false),
            len_b.to_bits() ^ u32::from(true)
        );

        let mat_a = cache.get_or_build(AsrSubstitutionModel::LgEmpirical, len_a, false);
        let mat_b = cache.get_or_build(AsrSubstitutionModel::LgEmpirical, len_b, true);
        let expected_b =
            build_transposed_branch_matrix(AsrSubstitutionModel::LgEmpirical, len_b, true);
        assert_ne!(
            mat_a[0][0].to_bits(),
            mat_b[0][0].to_bits(),
            "leaf regularization and 1-ULP branch difference must not collide in TransposedMatrixCache"
        );
        assert_eq!(mat_b, expected_b);
    }
}
