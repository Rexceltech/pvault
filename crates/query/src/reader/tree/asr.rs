//! 2-Pass Felsenstein Marginal Empirical Bayesian Ancestral Sequence Reconstruction (`ASR`)
//! with True Site-Level Yang (1994, 1995) Discrete `Gamma_4` Rate Integration
//! and Fitch Indel Parsimony (`pvault_query::reader::tree::asr`).

use crate::reader::tree::{PhylogeneticTree, TreeNode, TreeNodeId, TreeNodeKind};
use pvault_codec::delta_codec::CENTROID_GAP_BYTE;
use pvault_core::types::{CentroidCol0, Residue};
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

/// Closed substitution rate model for Ancestral Sequence Reconstruction (`Option<AsrSubstitutionModel>` is 1 byte).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum AsrSubstitutionModel {
    /// Le & Gascuel (2008) empirical maximum-likelihood amino acid replacement matrix (`LG`).
    #[default]
    #[serde(rename = "lg", alias = "lg08", alias = "lg_empirical")]
    LgEmpirical = 1,
    /// Whelan & Goldman (2001) empirical maximum-likelihood amino acid replacement matrix (`WAG`).
    #[serde(rename = "wag", alias = "wag01", alias = "wag_empirical")]
    WagEmpirical = 2,
    /// Uniform Jukes-Cantor 20-state transition model.
    #[serde(
        rename = "jukes_cantor",
        alias = "jukes-cantor",
        alias = "jc",
        alias = "uniform"
    )]
    UniformJukesCantor = 3,
}

impl AsrSubstitutionModel {
    /// Fallibly parses a substitution model string, rejecting unknown models
    /// with an explicit error listing the supported models (`"lg"`, `"wag"`, and `"jukes-cantor"`).
    pub fn try_parse(raw: &str) -> anyhow::Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("lg")
            || trimmed.eq_ignore_ascii_case("lg08")
            || trimmed.eq_ignore_ascii_case("lg_empirical")
        {
            Ok(Self::LgEmpirical)
        } else if trimmed.eq_ignore_ascii_case("wag")
            || trimmed.eq_ignore_ascii_case("wag01")
            || trimmed.eq_ignore_ascii_case("wag_empirical")
        {
            Ok(Self::WagEmpirical)
        } else if trimmed.eq_ignore_ascii_case("jukes-cantor")
            || trimmed.eq_ignore_ascii_case("jukes_cantor")
            || trimmed.eq_ignore_ascii_case("jc")
            || trimmed.eq_ignore_ascii_case("uniform")
        {
            Ok(Self::UniformJukesCantor)
        } else {
            anyhow::bail!(
                "Invalid ASR substitution model '{trimmed}': supported models are 'lg', 'wag', and 'jukes-cantor'"
            )
        }
    }

    /// Fallibly parses an optional substitution model string, defaulting `None` or empty strings
    /// to [`Self::LgEmpirical`].
    pub fn try_parse_opt(raw: Option<&str>) -> anyhow::Result<Self> {
        match raw {
            Some(s) => Self::try_parse(s),
            None => Ok(Self::LgEmpirical),
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LgEmpirical => "lg",
            Self::WagEmpirical => "wag",
            Self::UniformJukesCantor => "jukes_cantor",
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
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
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

/// Canonical Eick et al. (2017, *Mol. Biol. Evol.* 34(2):247–261) `AltAll` upper bound on the
/// top-1 posterior probability below which a site is eligible for alternative-state substitution.
pub const ALT_ALL_TOP1_MAX_POSTERIOR: f32 = 0.80;

/// Canonical Eick et al. (2017, *Mol. Biol. Evol.* 34(2):247–261) `AltAll` lower bound on the
/// second-most-probable (`alt_residue`) posterior probability required to substitute it into `AltAll`.
pub const ALT_ALL_ALT_MIN_POSTERIOR: f32 = 0.20;

/// Explicit human- and agent-readable criterion string for canonical Eick et al. (2017) `AltAll`.
pub const ALT_ALL_CRITERION: &str = "p_top1 < 0.80 && p_alt >= 0.20 (Eick et al. 2017)";

/// Marginal empirical Bayesian reconstruction at a single centroid column.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AncestralColumnCall {
    pub col: CentroidCol0,
    /// `None` when Fitch indel parsimony determines the ancestor is deleted at this centroid column.
    pub residue: Option<Residue>,
    pub posterior_prob: f32,
    pub alt_residue: Option<Residue>,
    pub alt_posterior_prob: f32,
    pub ambiguity: AncestralAmbiguity,
}

/// Compact record of an ambiguous present ancestral column (`posterior_prob < 0.80`) emitted in
/// spilled subclade bundles and CLI/SDK summaries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AmbiguousAncestralColumnDto {
    pub col: CentroidCol0,
    pub residue: Residue,
    pub posterior_prob: f32,
    pub alt_residue: Option<Residue>,
    pub alt_posterior_prob: f32,
}

/// Complete Ancestral Sequence Reconstruction (`ASR`) at an internal or leaf `TreeNodeId`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(
    feature = "schema",
    derive(schemars::JsonSchema),
    schemars(rename = "AncestorReconstructionDto")
)]
pub struct AncestralNodeReconstruction {
    pub node_id: TreeNodeId,
    pub model: AsrSubstitutionModel,
    pub ancestral_fasta_sequence: String,
    /// Eick et al. (2017) `AltAll` robustness-control sequence substituting `alt_residue`
    /// wherever `posterior_prob < 0.80 && alt_posterior_prob >= 0.20` (same length as
    /// `ancestral_fasta_sequence`).
    #[serde(default)]
    pub alt_all_fasta_sequence: String,
    /// Number of present columns substituted by `alt_residue` in `alt_all_fasta_sequence`.
    #[serde(default)]
    pub alt_all_substituted_count: u16,
    /// Explicit published threshold rule defining `alt_all_fasta_sequence`.
    #[serde(default)]
    pub alt_all_criterion: String,
    pub mean_posterior_prob: f32,
    pub ambiguous_column_count: u16,
    pub columns: Vec<AncestralColumnCall>,
}

/// Result of [`AncestralNodeReconstruction::compute_alt_all`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AltAllSequenceSummary {
    pub alt_all_fasta_sequence: String,
    pub alt_all_substituted_count: u16,
    pub alt_all_criterion: &'static str,
}

impl AncestralNodeReconstruction {
    /// Computes canonical Eick et al. (2017, *Mol. Biol. Evol.* 34(2):247–261) `AltAll` directly
    /// from `self.columns`: substitutes `alt_residue` wherever `posterior_prob < 0.80` and
    /// `alt_posterior_prob >= 0.20`, omitting Fitch-deleted columns identically to
    /// `ancestral_fasta_sequence`.
    #[must_use]
    pub fn compute_alt_all(&self) -> AltAllSequenceSummary {
        compute_alt_all_from_columns(&self.columns)
    }

    /// Returns every present ancestral column with `posterior_prob < 0.80` (`AncestralAmbiguity::Ambiguous`).
    #[must_use]
    pub fn ambiguous_columns(&self) -> Vec<AmbiguousAncestralColumnDto> {
        self.columns
            .iter()
            .filter_map(|c| {
                let residue = c.residue?;
                (c.posterior_prob < ALT_ALL_TOP1_MAX_POSTERIOR).then_some(
                    AmbiguousAncestralColumnDto {
                        col: c.col,
                        residue,
                        posterior_prob: c.posterior_prob,
                        alt_residue: c.alt_residue,
                        alt_posterior_prob: c.alt_posterior_prob,
                    },
                )
            })
            .collect()
    }
}

fn compute_alt_all_from_columns(columns: &[AncestralColumnCall]) -> AltAllSequenceSummary {
    let mut seq = String::with_capacity(columns.len());
    let mut substituted = 0u16;
    for col in columns {
        let Some(top1) = col.residue else {
            continue;
        };
        if col.posterior_prob < ALT_ALL_TOP1_MAX_POSTERIOR
            && col.alt_posterior_prob >= ALT_ALL_ALT_MIN_POSTERIOR
            && let Some(alt) = col.alt_residue
        {
            seq.push(alt.to_char());
            substituted = substituted.saturating_add(1);
        } else {
            seq.push(top1.to_char());
        }
    }
    AltAllSequenceSummary {
        alt_all_fasta_sequence: seq,
        alt_all_substituted_count: substituted,
        alt_all_criterion: ALT_ALL_CRITERION,
    }
}

/// Closed leaf observation state at a single centroid column.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AsrLeafColumnState {
    /// Deleted/gap column (`0b01`): uniform likelihood `1.0` across all 20 states; row-stochastic sum is `1.0`.
    Gap,
    /// Observed canonical residue (`0b10`, `idx20 < 20`): likelihood `1.0` at `idx20` and `1e-6` elsewhere;
    /// row-stochastic sum is `(1.0 - 1e-6) * P[a][idx20] + 1e-6`.
    Observed { idx20: u8 },
    /// Extended/ambiguous (`B, Z, J, U, O, X`) or unrecognized non-gap byte (`0b10`):
    /// uniform likelihood `0.05` across all 20 canonical states; row-stochastic sum is `0.05`.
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

/// Sanitizes a tree edge branch length entering ASR without distorting short branches (`t = 0.0` preserved).
#[inline]
fn sanitize_asr_branch_len(raw: f32) -> f32 {
    if raw.is_nan() {
        0.05
    } else {
        raw.clamp(0.0, 10.0)
    }
}

/// Rescales a 20-state likelihood vector so its maximum entry is `1.0`, returning `ln(max_val)`.
///
/// Uses direct division on subnormal positive `f32` values (`0.0 < max_val < f32::MIN_POSITIVE`)
/// so `1.0 / max_val` never overflows to `f32::INFINITY` and injects `0.0 * Inf = NaN`.
/// If `!max_val.is_finite() || max_val <= 0.0`, resets to uniform `1.0` with a `-700.0` log penalty.
#[inline]
fn normalize_likelihood_vec20(vec20: &mut [f32]) -> f64 {
    let mut max_val = 0.0_f32;
    for val in vec20.iter_mut() {
        let clamped = if val.is_finite() && *val > 0.0 {
            *val
        } else {
            0.0
        };
        *val = clamped;
        if clamped > max_val {
            max_val = clamped;
        }
    }
    if !max_val.is_finite() || max_val <= 0.0 {
        vec20.fill(1.0);
        return -700.0;
    }
    if max_val >= f32::MIN_POSITIVE {
        let inv_max = 1.0 / max_val;
        for val in vec20.iter_mut() {
            *val *= inv_max;
        }
    } else {
        for val in vec20.iter_mut() {
            *val /= max_val;
        }
    }
    f64::from(max_val).ln()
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

/// Builds a transposed single-rate branch transition matrix `P(effective_t)^T`, applying
/// symmetric `1e-6` leaf-observation smoothing when `is_leaf` is true.
#[inline]
fn build_transposed_branch_matrix_resolved(
    resolved: &ResolvedAsrRateModel,
    effective_branch_len: f32,
    is_leaf: bool,
) -> [[f32; 20]; 20] {
    let mut mat_t = transpose_20x20(&resolved.transition_matrix_f32(effective_branch_len));
    if is_leaf {
        for row in &mut mat_t {
            for p in row.iter_mut() {
                *p = *p + 1e-6 * (1.0 - *p);
            }
        }
    }
    mat_t
}

/// Builds a transposed single-rate branch transition matrix `P(effective_t)^T` for a static model.
#[inline]
#[cfg(test)]
fn build_transposed_branch_matrix(
    model: AsrSubstitutionModel,
    effective_branch_len: f32,
    is_leaf: bool,
) -> [[f32; 20]; 20] {
    build_transposed_branch_matrix_resolved(
        &ResolvedAsrRateModel::from_static(model),
        effective_branch_len,
        is_leaf,
    )
}

/// Topology-only directed edge along the root-to-target ancestor chain (rate-independent).
#[derive(Copy, Clone)]
struct AncestorEdge {
    child_idx: usize,
    sibling_idx: Option<usize>,
    child_branch_len: f32,
    sib_branch_len: f32,
    sib_is_leaf: bool,
}

fn collect_ancestor_edges(
    nodes: &[TreeNode],
    root_idx: usize,
    target_idx: usize,
) -> Vec<AncestorEdge> {
    if target_idx == root_idx {
        return Vec::new();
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
        let child_branch_len = nodes
            .get(cur)
            .map_or(0.05, |n| sanitize_asr_branch_len(n.branch_length));
        let (sib_branch_len, sib_is_leaf) =
            sibling_idx
                .and_then(|s| nodes.get(s))
                .map_or((0.05, false), |n| {
                    (
                        sanitize_asr_branch_len(n.branch_length),
                        matches!(n.kind, TreeNodeKind::Leaf(_)),
                    )
                });
        chain.push(AncestorEdge {
            child_idx: cur,
            sibling_idx,
            child_branch_len,
            sib_branch_len,
            sib_is_leaf,
        });
        cur = parent_idx;
        guard += 1;
    }
    chain.reverse();
    chain
}

/// Single directed parent-to-child step along the root-to-target ancestor chain for a fixed rate category.
struct AsrDownwardStep {
    sibling_idx: Option<usize>,
    trans_child: [[f32; 20]; 20],
    trans_sib_t: [[f32; 20]; 20],
}

/// Directed ancestor path from `root_id` to `target_idx` exploiting tree $d$-separation
/// for a single discrete `Gamma_4` rate category.
enum AsrAncestorPath {
    /// Target is the tree root itself; downward messages equal the stationary prior $\pi$ (`O(1)` resolution).
    RootTarget,
    /// Ordered top-down steps from `root_id` down to `target_idx`.
    DescendantPath(Vec<AsrDownwardStep>),
}

impl AsrAncestorPath {
    fn from_edges(edges: &[AncestorEdge], resolved: &ResolvedAsrRateModel, rate: f32) -> Self {
        if edges.is_empty() {
            return Self::RootTarget;
        }
        let steps = edges
            .iter()
            .map(|edge| AsrDownwardStep {
                sibling_idx: edge.sibling_idx,
                trans_child: resolved.transition_matrix_f32(edge.child_branch_len * rate),
                trans_sib_t: build_transposed_branch_matrix_resolved(
                    resolved,
                    edge.sib_branch_len * rate,
                    edge.sib_is_leaf,
                ),
            })
            .collect();
        Self::DescendantPath(steps)
    }

    /// Computes `(down_vec, down_log_scale)` for column `col` under the active rate category.
    ///
    /// Because `cur_down` is initialized at the root to stationary prior `pi[a]` and propagated
    /// forward through `P^(k)(t)`, it represents the joint outside message scaled by
    /// `exp(-down_log_scale)`.
    #[inline]
    fn resolve_column_downward(
        &self,
        tree: &PhylogeneticTree,
        col: usize,
        priors: &[f32; 20],
        ws: &AsrGammaWorkspace,
    ) -> ([f32; 20], f64) {
        let mut cur_down = *priors;
        let mut down_log_scale = 0.0_f64;

        if let Self::DescendantPath(steps) = self {
            let c_len = tree.centroid_len as usize;
            for step in steps {
                // Stage 1: Factor sibling upward contribution + parent downward weight in O(20^2)
                let sib_contrib = match step.sibling_idx {
                    Some(sib) => {
                        down_log_scale += ws.subtree_log_scale[sib * c_len + col];
                        tree.child_upward_vector(sib, col, &step.trans_sib_t, &ws.up_slab)
                    }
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
                down_log_scale += normalize_likelihood_vec20(&mut next_down);
                cur_down = next_down;
            }
        }

        (cur_down, down_log_scale)
    }
}

/// Per-column running log-sum-exp marginal posterior accumulator across the 4 discrete `Gamma_4` categories.
#[derive(Clone, Copy)]
struct ColumnGammaAccumulator {
    unnorm_post: [f64; 20],
    max_log_scale: f64,
}

impl ColumnGammaAccumulator {
    const EMPTY: Self = Self {
        unnorm_post: [0.0; 20],
        max_log_scale: f64::NEG_INFINITY,
    };

    #[inline]
    fn accumulate(&mut self, up_col: &[f32], down_col: &[f32; 20], log_scale: f64) {
        if !log_scale.is_finite() {
            return;
        }
        let mut joint = [0.0_f64; 20];
        for a in 0..20 {
            joint[a] = f64::from(up_col[a]) * f64::from(down_col[a]);
        }
        if !self.max_log_scale.is_finite() {
            self.unnorm_post = joint;
            self.max_log_scale = log_scale;
            return;
        }
        if log_scale > self.max_log_scale {
            let scale_prev = (self.max_log_scale - log_scale).exp();
            for (acc, &j) in self.unnorm_post.iter_mut().zip(&joint) {
                *acc = (*acc * scale_prev) + j;
            }
            self.max_log_scale = log_scale;
        } else {
            let scale_cur = (log_scale - self.max_log_scale).exp();
            for (acc, &j) in self.unnorm_post.iter_mut().zip(&joint) {
                *acc += j * scale_cur;
            }
        }
    }
}

/// Single-allocation flat reusable buffers shared across all 4 site-level `Gamma_4` rate passes.
struct AsrGammaWorkspace {
    up_slab: Vec<f32>,
    subtree_log_scale: Vec<f64>,
    accumulators: Vec<ColumnGammaAccumulator>,
}

impl AsrGammaWorkspace {
    fn new(num_nodes: usize, c_len: usize) -> Self {
        Self {
            up_slab: vec![0.0_f32; num_nodes * c_len * 20],
            subtree_log_scale: vec![0.0_f64; num_nodes * c_len],
            accumulators: vec![ColumnGammaAccumulator::EMPTY; c_len],
        }
    }
}

/// Cohesive pass specification for a single rate category upward Felsenstein sweep.
struct UpwardRatePassSpec<'a> {
    postorder: &'a [usize],
    target_idx: usize,
    resolved: &'a ResolvedAsrRateModel,
    rate: f32,
    active_cols: &'a [bool],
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
            if res.as_u8() < 20 {
                AsrLeafColumnState::Observed { idx20: res.as_u8() }
            } else {
                AsrLeafColumnState::Uniform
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
    fn clear(&mut self) {
        self.len = 0;
        self.next_slot = 0;
    }

    #[inline]
    fn get_or_build(
        &mut self,
        resolved: &ResolvedAsrRateModel,
        effective_branch_len: f32,
        is_leaf: bool,
    ) -> [[f32; 20]; 20] {
        let branch_bits = effective_branch_len.to_bits();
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
        let mat_t =
            build_transposed_branch_matrix_resolved(resolved, effective_branch_len, is_leaf);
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

    /// Runs Fitch (1971) binary presence/absence indel parsimony once across the tree and
    /// resolves which centroid columns are present at `target_idx`.
    fn compute_target_column_presence(
        &self,
        postorder: &[usize],
        root_idx: usize,
        ancestor_edges: &[AncestorEdge],
    ) -> Vec<bool> {
        let num_nodes = self.nodes.len();
        let c_len = self.centroid_len as usize;
        let mut indel_slab = vec![0_u8; num_nodes * c_len];

        for &u in postorder {
            let node = &self.nodes[u];
            match node.kind {
                TreeNodeKind::Leaf(_) => {
                    for c in 0..c_len {
                        indel_slab[u * c_len + c] = self.leaf_column_state(u, c).indel_bits();
                    }
                }
                TreeNodeKind::Internal { .. } => {
                    let lc = node.left_child.map(TreeNodeId::as_usize);
                    let rc = node.right_child.map(TreeNodeId::as_usize);
                    for c in 0..c_len {
                        let s_l = lc.map_or(0b10, |l| indel_slab[l * c_len + c]);
                        let s_r = rc.map_or(0b10, |r| indel_slab[r * c_len + c]);
                        let inter = s_l & s_r;
                        indel_slab[u * c_len + c] = if inter != 0 { inter } else { s_l | s_r };
                    }
                }
            }
        }

        let mut is_present = vec![false; c_len];
        for (c, present_slot) in is_present.iter_mut().enumerate() {
            let root_bits = indel_slab[root_idx * c_len + c];
            let mut cur_indel = if root_bits == 0b11 {
                if self.column_non_gap_occupancy(c) >= 0.50 {
                    0b10
                } else {
                    0b01
                }
            } else if (root_bits & 0b10) != 0 {
                0b10
            } else {
                0b01
            };
            for edge in ancestor_edges {
                let child_bits = indel_slab[edge.child_idx * c_len + c];
                cur_indel = if (child_bits & cur_indel) != 0 {
                    cur_indel
                } else if (child_bits & 0b10) != 0 {
                    0b10
                } else {
                    0b01
                };
            }
            *present_slot = (cur_indel & 0b10) != 0;
        }
        is_present
    }

    /// Runs a single Felsenstein upward pruning pass for one discrete `Gamma_4` rate category `spec.rate`,
    /// reusing `ws.up_slab` and `ws.subtree_log_scale` in place and skipping inactive columns.
    fn compute_upward_felsenstein_pass(
        &self,
        spec: &UpwardRatePassSpec<'_>,
        mat_cache: &mut TransposedMatrixCache,
        ws: &mut AsrGammaWorkspace,
    ) {
        let c_len = self.centroid_len as usize;
        mat_cache.clear();

        for &u in spec.postorder {
            let node = &self.nodes[u];
            match node.kind {
                TreeNodeKind::Leaf(_) => {
                    if u == spec.target_idx {
                        for (c, &is_active) in spec.active_cols.iter().enumerate() {
                            if !is_active {
                                continue;
                            }
                            let state = self.leaf_column_state(u, c);
                            let base = (u * c_len + c) * 20;
                            for a in 0..20 {
                                ws.up_slab[base + a] = state.leaf_likelihood(a);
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
                                    sanitize_asr_branch_len(n.branch_length),
                                    matches!(n.kind, TreeNodeKind::Leaf(_)),
                                )
                            });
                    let (t_r, is_leaf_r) =
                        rc.and_then(|i| self.nodes.get(i))
                            .map_or((0.05, false), |n| {
                                (
                                    sanitize_asr_branch_len(n.branch_length),
                                    matches!(n.kind, TreeNodeKind::Leaf(_)),
                                )
                            });
                    let trans_l_t =
                        mat_cache.get_or_build(spec.resolved, t_l * spec.rate, is_leaf_l);
                    let trans_r_t =
                        mat_cache.get_or_build(spec.resolved, t_r * spec.rate, is_leaf_r);

                    for (c, &is_active) in spec.active_cols.iter().enumerate() {
                        if !is_active {
                            continue;
                        }
                        let l_vec = match lc {
                            Some(l) => self.child_upward_vector(l, c, &trans_l_t, &ws.up_slab),
                            None => [1.0_f32; 20],
                        };
                        let r_vec = match rc {
                            Some(r) => self.child_upward_vector(r, c, &trans_r_t, &ws.up_slab),
                            None => [1.0_f32; 20],
                        };

                        let base_u = (u * c_len + c) * 20;
                        let up_slice = &mut ws.up_slab[base_u..base_u + 20];
                        for ((slot, &lv), &rv) in up_slice.iter_mut().zip(&l_vec).zip(&r_vec) {
                            *slot = lv * rv;
                        }
                        let local_log_scale = normalize_likelihood_vec20(up_slice);
                        let l_scale = lc.map_or(0.0, |l| ws.subtree_log_scale[l * c_len + c]);
                        let r_scale = rc.map_or(0.0, |r| ws.subtree_log_scale[r * c_len + c]);
                        ws.subtree_log_scale[u * c_len + c] = l_scale + r_scale + local_log_scale;
                    }
                }
            }
        }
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

    /// Computes the posterior probability distribution `P(r_k | D_c)` over the 4 Yang (1994)
    /// discrete `Gamma_4` (`alpha = 1.0`) rate categories at centroid column `col`.
    pub fn site_gamma4_category_posteriors(
        &self,
        col: CentroidCol0,
        model: AsrSubstitutionModel,
    ) -> anyhow::Result<[f32; 4]> {
        let c = col.as_usize();
        let c_len = self.centroid_len as usize;
        if c >= c_len || self.sampled_leaf_count == 0 || self.nodes.is_empty() {
            anyhow::bail!("Centroid column {c} out of bounds for tree (centroid_len={c_len})");
        }
        let root_idx = self.root.unwrap_or(TreeNodeId::ROOT_ZERO).as_usize();
        let postorder = self.collect_postorder_indices(root_idx);
        let mut active_cols = vec![false; c_len];
        active_cols[c] = true;
        let mut ws = AsrGammaWorkspace::new(self.nodes.len(), c_len);
        let mut mat_cache = TransposedMatrixCache::new();
        let resolved = ResolvedAsrRateModel::for_tree(self, model);
        let priors = resolved.stationary_probs_f32();
        let rates = resolved.gamma4_rates_f32();
        let mut log_liks = [f64::NEG_INFINITY; 4];

        for (k, &rate) in rates.iter().enumerate() {
            let spec = UpwardRatePassSpec {
                postorder: &postorder,
                target_idx: root_idx,
                resolved: &resolved,
                rate,
                active_cols: &active_cols,
            };
            self.compute_upward_felsenstein_pass(&spec, &mut mat_cache, &mut ws);
            let base = (root_idx * c_len + c) * 20;
            let site_sum: f64 = priors
                .iter()
                .zip(&ws.up_slab[base..base + 20])
                .map(|(&p, &u)| f64::from(p) * f64::from(u))
                .sum();
            if site_sum > 0.0 && site_sum.is_finite() {
                log_liks[k] = ws.subtree_log_scale[root_idx * c_len + c] + site_sum.ln();
            }
        }

        let max_ll = log_liks.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !max_ll.is_finite() {
            return Ok([0.25_f32; 4]);
        }
        let mut weights = [0.0_f64; 4];
        let mut total = 0.0_f64;
        for (slot, &ll) in weights.iter_mut().zip(&log_liks) {
            let w = (ll - max_ll).exp();
            *slot = w;
            total += w;
        }
        if total <= 0.0 || !total.is_finite() {
            return Ok([0.25_f32; 4]);
        }
        let mut out = [0.0_f32; 4];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Normalized Gamma_4 posterior weights in [0.0, 1.0] fit in f32"
        )]
        for (dst, &w) in out.iter_mut().zip(&weights) {
            *dst = (w / total) as f32;
        }
        Ok(out)
    }

    /// Reconstructs the ancestral sequence at `node_id` using 2-pass Felsenstein marginal empirical
    /// Bayesian pruning integrated at the site level over Yang (1994, 1995) discrete `Gamma_4`
    /// (`alpha = 1.0`) plus Fitch indel state parsimony over `self.leaf_projection_slab`.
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
                alt_all_fasta_sequence: String::new(),
                alt_all_substituted_count: 0,
                alt_all_criterion: ALT_ALL_CRITERION.to_owned(),
                mean_posterior_prob: 1.0,
                ambiguous_column_count: 0,
                columns: Vec::new(),
            });
        }

        let root_idx = self.root.unwrap_or(node_id).as_usize();
        let postorder = self.collect_postorder_indices(root_idx);
        let ancestor_edges = collect_ancestor_edges(&self.nodes, root_idx, target_idx);
        let is_present = self.compute_target_column_presence(&postorder, root_idx, &ancestor_edges);

        let mut ws = AsrGammaWorkspace::new(self.nodes.len(), c_len);
        let mut mat_cache = TransposedMatrixCache::new();
        let resolved = ResolvedAsrRateModel::for_tree(self, model);
        let priors = resolved.stationary_probs_f32();
        let rates = resolved.gamma4_rates_f32();

        for &rate in &rates {
            let spec = UpwardRatePassSpec {
                postorder: &postorder,
                target_idx,
                resolved: &resolved,
                rate,
                active_cols: &is_present,
            };
            self.compute_upward_felsenstein_pass(&spec, &mut mat_cache, &mut ws);
            let ancestor_path = AsrAncestorPath::from_edges(&ancestor_edges, &resolved, rate);

            for (c, &present) in is_present.iter().enumerate() {
                if !present {
                    continue;
                }
                let (target_down, down_log_scale) =
                    ancestor_path.resolve_column_downward(self, c, &priors, &ws);
                let total_log_scale = ws.subtree_log_scale[target_idx * c_len + c] + down_log_scale;
                let base = (target_idx * c_len + c) * 20;
                ws.accumulators[c].accumulate(
                    &ws.up_slab[base..base + 20],
                    &target_down,
                    total_log_scale,
                );
            }
        }

        Ok(finalize_ancestral_reconstruction(
            node_id,
            model,
            &is_present,
            &ws.accumulators,
        ))
    }
}

fn finalize_ancestral_reconstruction(
    node_id: TreeNodeId,
    model: AsrSubstitutionModel,
    is_present: &[bool],
    accumulators: &[ColumnGammaAccumulator],
) -> AncestralNodeReconstruction {
    let c_len = is_present.len();
    let mut columns = Vec::with_capacity(c_len);
    let mut fasta = String::with_capacity(c_len);
    let mut prob_sum = 0.0_f32;
    let mut active_cols = 0_u32;
    let mut ambiguous_count = 0_u16;

    for (c, (&present, acc)) in is_present.iter().zip(accumulators).enumerate() {
        let Some(col) = CentroidCol0::try_from_usize(c) else {
            continue;
        };
        if !present {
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

        let call = classify_posterior_column(col, &acc.unnorm_post);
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

    let alt_all = compute_alt_all_from_columns(&columns);
    AncestralNodeReconstruction {
        node_id,
        model,
        ancestral_fasta_sequence: fasta,
        alt_all_fasta_sequence: alt_all.alt_all_fasta_sequence,
        alt_all_substituted_count: alt_all.alt_all_substituted_count,
        alt_all_criterion: alt_all.alt_all_criterion.to_owned(),
        mean_posterior_prob,
        ambiguous_column_count: ambiguous_count,
        columns,
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Normalized posterior probabilities in [0.0, 1.0] fit in f32"
)]
fn classify_posterior_column(col: CentroidCol0, unnorm_post: &[f64; 20]) -> AncestralColumnCall {
    let mut post = [0.0_f32; 20];
    let sum: f64 = unnorm_post
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if sum > 0.0 && sum.is_finite() {
        let inv_sum = 1.0 / sum;
        for (dst, &p) in post.iter_mut().zip(unnorm_post) {
            let norm = if p.is_finite() && p > 0.0 {
                p * inv_sum
            } else {
                0.0
            };
            *dst = norm as f32;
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

/// Verbatim published Le & Gascuel (2008, *MBE* 25:1307-1320) PAML `lg.dat` lower-triangular
/// exchangeability matrix (190 entries in PAML order `A R N D C Q E G H I L K M F P S T W Y V`).
#[rustfmt::skip]
const LG_EXCHANGEABILITIES_PAML: [f64; 190] = [
    // Row 1 (R vs A)
    0.425_093,
    // Row 2 (N vs AR)
    0.276_818, 0.751_878,
    // Row 3 (D vs ARN)
    0.395_144, 0.123_954, 5.076_149,
    // Row 4 (C vs ARND)
    2.489_084, 0.534_551, 0.528_768, 0.062_556,
    // Row 5 (Q vs ARNDC)
    0.969_894, 2.807_908, 1.695_752, 0.523_386, 0.084_808,
    // Row 6 (E vs ARNDCQ)
    1.038_545, 0.363_970, 0.541_712, 5.243_870, 0.003_499, 4.128_591,
    // Row 7 (G vs ARNDCQE)
    2.066_040, 0.390_192, 1.437_645, 0.844_926, 0.569_265, 0.267_959, 0.348_847,
    // Row 8 (H vs ARNDCQEG)
    0.358_858, 2.426_601, 4.509_238, 0.927_114, 0.640_543, 4.813_505, 0.423_881, 0.311_484,
    // Row 9 (I vs ARNDCQEGH)
    0.149_830, 0.126_991, 0.191_503, 0.010_690, 0.320_627, 0.072_854, 0.044_265, 0.008_705, 0.108_882,
    // Row 10 (L vs ARNDCQEGHI)
    0.395_337, 0.301_848, 0.068_427, 0.015_076, 0.594_007, 0.582_457, 0.069_673, 0.044_261, 0.366_317, 4.145_067,
    // Row 11 (K vs ARNDCQEGHIL)
    0.536_518, 6.326_067, 2.145_078, 0.282_959, 0.013_266, 3.234_294, 1.807_177, 0.296_636, 0.697_264, 0.159_069, 0.137_500,
    // Row 12 (M vs ARNDCQEGHILK)
    1.124_035, 0.484_133, 0.371_004, 0.025_548, 0.893_680, 1.672_569, 0.173_735, 0.139_538, 0.442_472, 4.273_607, 6.312_358, 0.656_604,
    // Row 13 (F vs ARNDCQEGHILKM)
    0.253_701, 0.052_722, 0.089_525, 0.017_416, 1.105_251, 0.035_855, 0.018_811, 0.089_586, 0.682_139, 1.112_727, 2.592_692, 0.023_918, 1.798_853,
    // Row 14 (P vs ARNDCQEGHILKMF)
    1.177_651, 0.332_533, 0.161_787, 0.394_456, 0.075_382, 0.624_294, 0.419_409, 0.196_961, 0.508_851, 0.078_281, 0.249_060, 0.390_322, 0.099_849, 0.094_464,
    // Row 15 (S vs ARNDCQEGHILKMFP)
    4.727_182, 0.858_151, 4.008_358, 1.240_275, 2.784_478, 1.223_828, 0.611_973, 1.739_990, 0.990_012, 0.064_105, 0.182_287, 0.748_683, 0.346_960, 0.361_819, 1.338_132,
    // Row 16 (T vs ARNDCQEGHILKMFPS)
    2.139_501, 0.578_987, 2.000_679, 0.425_860, 1.143_480, 1.080_136, 0.604_545, 0.129_836, 0.584_262, 1.033_739, 0.302_936, 1.136_863, 2.020_366, 0.165_001, 0.571_468, 6.472_279,
    // Row 17 (W vs ARNDCQEGHILKMFPST)
    0.180_717, 0.593_607, 0.045_376, 0.029_890, 0.670_128, 0.236_199, 0.077_852, 0.268_491, 0.597_054, 0.111_660, 0.619_632, 0.049_906, 0.696_175, 2.457_121, 0.095_131, 0.248_862, 0.140_825,
    // Row 18 (Y vs ARNDCQEGHILKMFPSTW)
    0.218_959, 0.314_440, 0.612_025, 0.135_107, 1.165_532, 0.257_336, 0.120_037, 0.054_679, 5.306_834, 0.232_523, 0.299_648, 0.131_932, 0.481_306, 7.803_902, 0.089_613, 0.400_547, 0.245_841, 3.151_815,
    // Row 19 (V vs ARNDCQEGHILKMFPSTWY)
    2.547_870, 0.170_887, 0.083_688, 0.037_967, 1.959_291, 0.210_332, 0.245_034, 0.076_701, 0.119_013, 10.649_107, 1.702_745, 0.185_202, 1.898_718, 0.654_683, 0.296_501, 0.098_369, 2.188_158, 0.189_510, 0.249_313,
];

/// Verbatim published Le & Gascuel (2008) PAML `lg.dat` stationary amino acid frequencies (PAML order).
const LG_FREQS_PAML: [f64; 20] = [
    0.079_066, 0.055_941, 0.041_977, 0.053_052, 0.012_937, 0.040_767, 0.071_586, 0.057_337,
    0.022_355, 0.062_157, 0.099_081, 0.064_600, 0.022_951, 0.042_302, 0.044_040, 0.061_197,
    0.053_287, 0.012_066, 0.034_155, 0.069_147,
];

/// Verbatim published Whelan & Goldman (2001, *MBE* 18:691-699) PAML `wag.dat` lower-triangular
/// exchangeability matrix (190 entries in PAML order `A R N D C Q E G H I L K M F P S T W Y V`).
#[rustfmt::skip]
const WAG_EXCHANGEABILITIES_PAML: [f64; 190] = [
    // Row 1 (R vs A)
    0.551_571,
    // Row 2 (N vs AR)
    0.509_848, 0.635_346,
    // Row 3 (D vs ARN)
    0.738_998, 0.147_304, 5.429_420,
    // Row 4 (C vs ARND)
    1.027_040, 0.528_191, 0.265_256, 0.030_294_9,
    // Row 5 (Q vs ARNDC)
    0.908_598, 3.035_500, 1.543_640, 0.616_783, 0.098_817_9,
    // Row 6 (E vs ARNDCQ)
    1.582_850, 0.439_157, 0.947_198, 6.174_160, 0.021_352, 5.469_470,
    // Row 7 (G vs ARNDCQE)
    1.416_720, 0.584_665, 1.125_560, 0.865_584, 0.306_674, 0.330_052, 0.567_717,
    // Row 8 (H vs ARNDCQEG)
    0.316_954, 2.137_150, 3.956_290, 0.930_676, 0.248_972, 4.294_110, 0.570_025, 0.249_410,
    // Row 9 (I vs ARNDCQEGH)
    0.193_335, 0.186_979, 0.554_236, 0.039_437, 0.170_135, 0.113_917, 0.127_395, 0.030_450_1, 0.138_190,
    // Row 10 (L vs ARNDCQEGHI)
    0.397_915, 0.497_671, 0.131_528, 0.084_804_7, 0.384_287, 0.869_489, 0.154_263, 0.061_303_7, 0.499_462, 3.170_970,
    // Row 11 (K vs ARNDCQEGHIL)
    0.906_265, 5.351_420, 3.012_010, 0.479_855, 0.074_033_9, 3.894_900, 2.584_430, 0.373_558, 0.890_432, 0.323_832, 0.257_555,
    // Row 12 (M vs ARNDCQEGHILK)
    0.893_496, 0.683_162, 0.198_221, 0.103_754, 0.390_482, 1.545_260, 0.315_124, 0.174_100, 0.404_141, 4.257_460, 4.854_020, 0.934_276,
    // Row 13 (F vs ARNDCQEGHILKM)
    0.210_494, 0.102_711, 0.096_162_1, 0.046_730_4, 0.398_020, 0.099_920_8, 0.081_133_9, 0.049_931, 0.679_371, 1.059_470, 2.115_170, 0.088_836, 1.190_630,
    // Row 14 (P vs ARNDCQEGHILKMF)
    1.438_550, 0.679_489, 0.195_081, 0.423_984, 0.109_404, 0.933_372, 0.682_355, 0.243_570, 0.696_198, 0.099_928_8, 0.415_844, 0.556_896, 0.171_329, 0.161_444,
    // Row 15 (S vs ARNDCQEGHILKMFP)
    3.370_790, 1.224_190, 3.974_230, 1.071_760, 1.407_660, 1.028_870, 0.704_939, 1.341_820, 0.740_169, 0.319_440, 0.344_739, 0.967_130, 0.493_905, 0.545_931, 1.613_280,
    // Row 16 (T vs ARNDCQEGHILKMFPS)
    2.121_110, 0.554_413, 2.030_060, 0.374_866, 0.512_984, 0.857_928, 0.822_765, 0.225_833, 0.473_307, 1.458_160, 0.326_622, 1.386_980, 1.516_120, 0.171_903, 0.795_384, 4.378_020,
    // Row 17 (W vs ARNDCQEGHILKMFPST)
    0.113_133, 1.163_920, 0.071_916_7, 0.129_767, 0.717_070, 0.215_737, 0.156_557, 0.336_983, 0.262_569, 0.212_483, 0.665_309, 0.137_505, 0.515_706, 1.529_640, 0.139_405, 0.523_742, 0.110_864,
    // Row 18 (Y vs ARNDCQEGHILKMFPSTW)
    0.240_735, 0.381_533, 1.086_000, 0.325_711, 0.543_833, 0.227_710, 0.196_303, 0.103_604, 3.873_440, 0.420_170, 0.398_618, 0.133_264, 0.428_437, 6.454_280, 0.216_046, 0.786_993, 0.291_148, 2.485_390,
    // Row 19 (V vs ARNDCQEGHILKMFPSTWY)
    2.006_010, 0.251_849, 0.196_246, 0.152_335, 1.002_140, 0.301_281, 0.588_731, 0.187_247, 0.118_358, 7.821_300, 1.800_340, 0.305_434, 2.058_450, 0.649_892, 0.314_887, 0.232_739, 1.388_230, 0.365_369, 0.314_730,
];

/// Verbatim published Whelan & Goldman (2001) PAML `wag.dat` stationary amino acid frequencies (PAML order).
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
    0.045_763_1,
    0.069_517_9,
    0.061_012_7,
    0.014_385_9,
    0.035_274_2,
    0.070_895_6,
];

/// Yang (1994) 4-category discrete Gamma (`Gamma_4`, shape `alpha = 1.0`) equal-probability
/// conditional mean rate multipliers (analytic mean identically `1.0`).
pub const GAMMA4_ALPHA1_RATES: [f32; 4] = [0.136_953_78, 0.476_751_86, 1.000_000_0, 2.386_294_4];

/// Precomputed `f64` spectral decomposition of a reversible $20 \times 20$ amino acid rate generator `Q`.
///
/// Symmetrizes `Q` via `A = Pi^{1/2} Q Pi^{-1/2} = U Lambda U^T`
/// and stores `L_{ak} = pi_a^{-1/2} U_{ak}` and `R_{kb} = U_{bk} pi_b^{1/2}` so that
/// `P(t) = exp(t Q) = L diag(exp(lambda_k t)) R` without short-branch `f32` cancellation error.
pub(super) struct ReversibleSpectralModel {
    pub(super) eigenvalues: [f64; 20],
    pub(super) left_by_mode: [[f64; 20]; 20],
    pub(super) right_by_mode: [[f64; 20]; 20],
    pub(super) stationary_probs: [f32; 20],
    pub(super) stationary_probs_f64: [f64; 20],
    pub(super) rate_matrix_q: [[f64; 20]; 20],
}

impl ReversibleSpectralModel {
    /// Computes exact `f64` transition matrix `P(t) = exp(t Q)` (`t` clamped to `[0.0, 25.0]`).
    #[must_use]
    pub(super) fn transition_matrix_f64(&self, branch_len: f64) -> [[f64; 20]; 20] {
        let t = if branch_len.is_nan() || branch_len <= 0.0 {
            0.0_f64
        } else {
            branch_len.min(25.0)
        };
        let mut mat = [[0.0_f64; 20]; 20];
        if t == 0.0 {
            for (a, row) in mat.iter_mut().enumerate() {
                row[a] = 1.0;
            }
            return mat;
        }
        for k in 0..20 {
            let exp_lk = (self.eigenvalues[k] * t).exp();
            let left_k = &self.left_by_mode[k];
            let right_k = &self.right_by_mode[k];
            for (out_row, &l_ak) in mat.iter_mut().zip(left_k.iter()) {
                let w = l_ak * exp_lk;
                for (slot, &r_kb) in out_row.iter_mut().zip(right_k.iter()) {
                    *slot += w * r_kb;
                }
            }
        }
        for row in &mut mat {
            let mut row_sum = 0.0_f64;
            for val in row.iter_mut() {
                let clamped = val.max(0.0);
                *val = clamped;
                row_sum += clamped;
            }
            if row_sum > 0.0 {
                let inv_sum = 1.0 / row_sum;
                for val in row.iter_mut() {
                    *val *= inv_sum;
                }
            } else {
                *row = self.stationary_probs_f64;
            }
        }
        mat
    }

    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Normalized Markov transition probabilities in [0.0, 1.0] fit in f32"
    )]
    pub(super) fn transition_matrix_f32(&self, branch_len: f32) -> [[f32; 20]; 20] {
        let mat_f64 = self.transition_matrix_f64(if branch_len.is_nan() {
            0.0
        } else {
            f64::from(branch_len)
        });
        let mut out = [[0.0_f32; 20]; 20];
        for (dst_row, src_row) in out.iter_mut().zip(&mat_f64) {
            for (dst, &src) in dst_row.iter_mut().zip(src_row) {
                *dst = src as f32;
            }
        }
        out
    }
}

/// Unpacks the verbatim Le & Gascuel (2008) PAML exchangeability matrix into `Residue` alphabetical order (`0..20`).
pub(super) fn lg_exchangeability_matrix() -> [[f64; 20]; 20] {
    let mut exch = [[0.0_f64; 20]; 20];
    let mut idx = 0usize;
    for paml_r in 1..20 {
        let res_r = PAML_TO_RESIDUE[paml_r];
        for &res_c in &PAML_TO_RESIDUE[..paml_r] {
            let s = LG_EXCHANGEABILITIES_PAML[idx];
            exch[res_r][res_c] = s;
            exch[res_c][res_r] = s;
            idx += 1;
        }
    }
    exch
}

/// Builds a reversible `LG+F` spectral model using verbatim PAML `LG` exchangeabilities combined
/// with empirical stationary frequencies `emp_pi` (in `Residue` alphabetical order `0..20`),
/// normalized to `-sum(pi_a * Q_aa) = 1`.
pub(super) fn build_lg_empirical_plus_f_model(emp_pi: &[f64; 20]) -> ReversibleSpectralModel {
    let exch = lg_exchangeability_matrix();
    build_reversible_spectral_model(&exch, emp_pi)
}

/// Unified ASR / CTMC rate model backing static (`LG`, `WAG`, `JC`) and fitted `LG+Γ4+F` models.
pub(super) enum ResolvedAsrRateModel {
    Static {
        model: AsrSubstitutionModel,
        rates_f64: [f64; 4],
    },
    FittedLgPlusF {
        spectral: Box<ReversibleSpectralModel>,
        rates_f64: [f64; 4],
    },
}

impl ResolvedAsrRateModel {
    #[cfg(test)]
    #[must_use]
    pub(super) fn from_static(model: AsrSubstitutionModel) -> Self {
        Self::Static {
            model,
            rates_f64: GAMMA4_ALPHA1_RATES.map(f64::from),
        }
    }

    #[must_use]
    pub(super) fn for_tree(tree: &PhylogeneticTree, model: AsrSubstitutionModel) -> Self {
        let rates_f64 = match tree.gamma_alpha {
            Some(alpha) if alpha.is_finite() => {
                crate::math::yang1994_gamma4_rates(f64::from(alpha))
            }
            _ => GAMMA4_ALPHA1_RATES.map(f64::from),
        };
        if model == AsrSubstitutionModel::LgEmpirical
            && tree.empirical_freqs_used
            && let Some(ref emp_pi) = tree.empirical_aa_freqs
        {
            Self::FittedLgPlusF {
                spectral: Box::new(build_lg_empirical_plus_f_model(emp_pi)),
                rates_f64,
            }
        } else {
            Self::Static { model, rates_f64 }
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn gamma4_rates_f64(&self) -> [f64; 4] {
        match self {
            Self::Static { rates_f64, .. } | Self::FittedLgPlusF { rates_f64, .. } => *rates_f64,
        }
    }

    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Positive discrete Gamma_4 rates in [1e-6, 100.0] fit cleanly in f32"
    )]
    pub(super) fn gamma4_rates_f32(&self) -> [f32; 4] {
        self.gamma4_rates_f64().map(|r| r as f32)
    }

    #[inline]
    #[must_use]
    pub(super) fn stationary_probs_f32(&self) -> [f32; 20] {
        match self {
            Self::Static { model, .. } => model_stationary_probs(*model),
            Self::FittedLgPlusF { spectral, .. } => spectral.stationary_probs,
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn stationary_probs_f64(&self) -> [f64; 20] {
        match self {
            Self::Static {
                model: AsrSubstitutionModel::LgEmpirical,
                ..
            } => LG_SPECTRAL.stationary_probs_f64,
            Self::Static {
                model: AsrSubstitutionModel::WagEmpirical,
                ..
            } => WAG_SPECTRAL.stationary_probs_f64,
            Self::Static {
                model: AsrSubstitutionModel::UniformJukesCantor,
                ..
            } => [0.05_f64; 20],
            Self::FittedLgPlusF { spectral, .. } => spectral.stationary_probs_f64,
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn transition_matrix_f32(&self, branch_len: f32) -> [[f32; 20]; 20] {
        match self {
            Self::Static { model, .. } => build_asr_transition_matrix(*model, branch_len),
            Self::FittedLgPlusF { spectral, .. } => spectral.transition_matrix_f32(branch_len),
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn transition_matrix_f64(&self, branch_len: f64) -> [[f64; 20]; 20] {
        match self {
            Self::Static {
                model: AsrSubstitutionModel::LgEmpirical,
                ..
            } => LG_SPECTRAL.transition_matrix_f64(branch_len),
            Self::Static {
                model: AsrSubstitutionModel::WagEmpirical,
                ..
            } => WAG_SPECTRAL.transition_matrix_f64(branch_len),
            Self::Static {
                model: AsrSubstitutionModel::UniformJukesCantor,
                ..
            } => {
                let t = if branch_len.is_nan() || branch_len <= 0.0 {
                    0.0_f64
                } else {
                    branch_len.min(25.0)
                };
                let exp_term = (-20.0 * t / 19.0).exp();
                let stay = (1.0 / 20.0) + (19.0 / 20.0) * exp_term;
                let off = ((1.0 / 20.0) - (1.0 / 20.0) * exp_term).max(0.0);
                let mut mat = [[off; 20]; 20];
                for (a, row) in mat.iter_mut().enumerate() {
                    row[a] = stay;
                }
                mat
            }
            Self::FittedLgPlusF { spectral, .. } => spectral.transition_matrix_f64(branch_len),
        }
    }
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
    reason = "Normalized stationary probabilities in (0.0, 1.0) fit in f32"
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

    let (eigenvalues, u) = jacobi_eigen_symmetric_20x20(sym_a);
    let mut left_by_mode = [[0.0_f64; 20]; 20];
    let mut right_by_mode = [[0.0_f64; 20]; 20];
    let mut stationary_probs = [0.0_f32; 20];
    for a in 0..20 {
        stationary_probs[a] = pi[a] as f32;
        for k in 0..20 {
            left_by_mode[k][a] = inv_sqrt_pi[a] * u[a][k];
            right_by_mode[k][a] = u[a][k] * sqrt_pi[a];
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

static LG_SPECTRAL: LazyLock<ReversibleSpectralModel> =
    LazyLock::new(|| unpack_paml_lower_triangle_model(&LG_EXCHANGEABILITIES_PAML, &LG_FREQS_PAML));

/// Exposes the canonical Le & Gascuel (2008) reversible eigendecomposition
/// `(eigenvalues, left_by_mode, right_by_mode)` to [`super::distance`] so pairwise LG+Γ4 ML
/// distance shares a single source of truth with marginal ASR (`INV-E59-LGGAMMA4-ML-2`).
#[inline]
pub(super) fn lg_spectral_eigenvalues_and_modes() -> (
    &'static [f64; 20],
    &'static [[f64; 20]; 20],
    &'static [[f64; 20]; 20],
) {
    let spec = &*LG_SPECTRAL;
    (&spec.eigenvalues, &spec.left_by_mode, &spec.right_by_mode)
}

static WAG_SPECTRAL: LazyLock<ReversibleSpectralModel> = LazyLock::new(|| {
    unpack_paml_lower_triangle_model(&WAG_EXCHANGEABILITIES_PAML, &WAG_FREQS_PAML)
});

#[inline]
fn model_stationary_probs(model: AsrSubstitutionModel) -> [f32; 20] {
    match model {
        AsrSubstitutionModel::LgEmpirical => LG_SPECTRAL.stationary_probs,
        AsrSubstitutionModel::WagEmpirical => WAG_SPECTRAL.stationary_probs,
        AsrSubstitutionModel::UniformJukesCantor => [0.05_f32; 20],
    }
}

/// Returns the normalized rate generator `Q` (`sum_b Q_{ab} = 0`, `-sum_a pi_a Q_{aa} = 1`)
/// and stationary distribution `pi` (`sum_a pi_a = 1`) in `Residue` alphabetical order (`0..20`).
#[must_use]
pub fn asr_rate_matrix_and_stationary_probs(
    model: AsrSubstitutionModel,
) -> ([[f64; 20]; 20], [f64; 20]) {
    match model {
        AsrSubstitutionModel::LgEmpirical => {
            (LG_SPECTRAL.rate_matrix_q, LG_SPECTRAL.stationary_probs_f64)
        }
        AsrSubstitutionModel::WagEmpirical => (
            WAG_SPECTRAL.rate_matrix_q,
            WAG_SPECTRAL.stationary_probs_f64,
        ),
        AsrSubstitutionModel::UniformJukesCantor => {
            let mut q = [[0.0_f64; 20]; 20];
            for (a, row) in q.iter_mut().enumerate() {
                for (b, slot) in row.iter_mut().enumerate() {
                    *slot = if a == b { -1.0 } else { 1.0 / 19.0 };
                }
            }
            (q, [0.05_f64; 20])
        }
    }
}

/// Computes the exact single-rate continuous-time Markov transition matrix `P(t) = exp(t Q)`.
///
/// Effective branch length `branch_len` is clamped to `[0.0, 25.0]` (`NaN` / `<= 0.0` maps to
/// exact identity `I`), preserving short rate-scaled branches (`t * r_1`) without lower-floor
/// distortion and long rate-scaled branches (`t * r_4 <= 25.0`) without premature truncation.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Normalized Markov transition probabilities in [0.0, 1.0] fit in f32"
)]
pub fn build_asr_transition_matrix(
    model: AsrSubstitutionModel,
    branch_len: f32,
) -> [[f32; 20]; 20] {
    let t = if branch_len.is_nan() || branch_len <= 0.0 {
        0.0_f64
    } else {
        f64::from(branch_len.min(25.0))
    };
    let mut mat = [[0.0_f32; 20]; 20];
    if t == 0.0 {
        for (a, row) in mat.iter_mut().enumerate() {
            row[a] = 1.0;
        }
        return mat;
    }

    let spec = match model {
        AsrSubstitutionModel::UniformJukesCantor => {
            let exp_term = (-20.0 * t / 19.0).exp();
            let stay_prob = ((1.0 / 20.0) + (19.0 / 20.0) * exp_term) as f32;
            let off_prob = (((1.0 / 20.0) - (1.0 / 20.0) * exp_term).max(0.0)) as f32;
            for (a, row) in mat.iter_mut().enumerate() {
                for (b, slot) in row.iter_mut().enumerate() {
                    *slot = if a == b { stay_prob } else { off_prob };
                }
            }
            return mat;
        }
        AsrSubstitutionModel::LgEmpirical => &*LG_SPECTRAL,
        AsrSubstitutionModel::WagEmpirical => &*WAG_SPECTRAL,
    };

    let mut mat_f64 = [[0.0_f64; 20]; 20];
    for k in 0..20 {
        let exp_lk = (spec.eigenvalues[k] * t).exp();
        let left_k = &spec.left_by_mode[k];
        let right_k = &spec.right_by_mode[k];
        for (out_row, &l_ak) in mat_f64.iter_mut().zip(left_k.iter()) {
            let w = l_ak * exp_lk;
            for (slot, &r_kb) in out_row.iter_mut().zip(right_k.iter()) {
                *slot += w * r_kb;
            }
        }
    }
    for (out_row, f64_row) in mat.iter_mut().zip(&mut mat_f64) {
        let mut row_sum = 0.0_f64;
        for val in f64_row.iter_mut() {
            let clamped = val.max(0.0);
            *val = clamped;
            row_sum += clamped;
        }
        if row_sum > 0.0 {
            let inv_sum = 1.0 / row_sum;
            for (dst, &val) in out_row.iter_mut().zip(f64_row.iter()) {
                *dst = (val * inv_sum) as f32;
            }
        } else {
            *out_row = spec.stationary_probs;
        }
    }
    mat
}

#[cfg(test)]
mod tests {
    use super::{
        ALT_ALL_CRITERION, AncestralAmbiguity, AncestralColumnCall, AncestralNodeReconstruction,
        AsrSubstitutionModel, GAMMA4_ALPHA1_RATES, LG_EXCHANGEABILITIES_PAML, LG_FREQS_PAML,
        PAML_TO_RESIDUE, TransposedMatrixCache, WAG_EXCHANGEABILITIES_PAML, WAG_FREQS_PAML,
        asr_rate_matrix_and_stationary_probs, build_asr_transition_matrix,
        build_transposed_branch_matrix, compute_alt_all_from_columns, model_stationary_probs,
    };
    use crate::reader::tree::{
        EvolutionaryDistanceMetric, PhylogeneticTree, TreeAlgorithm, TreeAlignmentBasis,
        TreeLeafMeta, TreeNode, TreeNodeId, TreeNodeKind,
    };
    use pvault_core::blosum::BLOSUM62_SCORES;
    use pvault_core::types::{CentroidCol0, ClusterId, Percentage, Residue};

    fn unpack_paml_sym(tri: &[f64; 190]) -> [[f64; 20]; 20] {
        let mut mat = [[0.0_f64; 20]; 20];
        let mut idx = 0usize;
        for r in 1..20 {
            let (upper, lower) = mat.split_at_mut(r);
            for (c, upper_row) in upper.iter_mut().enumerate() {
                let s = tri[idx];
                lower[0][c] = s;
                upper_row[r] = s;
                idx += 1;
            }
        }
        mat
    }

    fn pearson_r(xs: &[f64], ys: &[f64]) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "sample size <= 190")]
        let n = xs.len() as f64;
        let mx = xs.iter().sum::<f64>() / n;
        let my = ys.iter().sum::<f64>() / n;
        let num: f64 = xs.iter().zip(ys).map(|(&x, &y)| (x - mx) * (y - my)).sum();
        let dx = xs.iter().map(|&x| (x - mx).powi(2)).sum::<f64>().sqrt();
        let dy = ys.iter().map(|&y| (y - my).powi(2)).sum::<f64>().sqrt();
        num / (dx * dy)
    }

    #[test]
    fn test_p0_1_canonical_lg_and_wag_exchangeabilities_blosum62_correlation_and_spot_checks() {
        let lg_f_sum: f64 = LG_FREQS_PAML.iter().sum();
        let wag_f_sum: f64 = WAG_FREQS_PAML.iter().sum();
        assert!(
            (lg_f_sum - 1.0).abs() < 1e-5,
            "LG_FREQS_PAML sum drifted: {lg_f_sum}"
        );
        assert!(
            (wag_f_sum - 1.0).abs() < 1e-5,
            "WAG_FREQS_PAML sum drifted: {wag_f_sum}"
        );

        // Zero unexpected verbatim duplicates across published LG and WAG tables
        let dup_count = LG_EXCHANGEABILITIES_PAML
            .iter()
            .zip(&WAG_EXCHANGEABILITIES_PAML)
            .filter(|&(&a, &b)| (a - b).abs() < 1e-9)
            .count();
        assert_eq!(
            dup_count, 0,
            "LG and WAG exchangeability tables must not share verbatim cross-contaminated entries"
        );

        let lg = unpack_paml_sym(&LG_EXCHANGEABILITIES_PAML);
        let wag = unpack_paml_sym(&WAG_EXCHANGEABILITIES_PAML);
        // PAML indices: A=0, R=1, N=2, D=3, C=4, Q=5, E=6, G=7, H=8, I=9, L=10, K=11, M=12, F=13, P=14, S=15, T=16, W=17, Y=18, V=19
        assert!((lg[18][13] - 7.803_902).abs() < 1e-6); // Y<->F
        assert!((lg[19][9] - 10.649_107).abs() < 1e-6); // V<->I
        assert!((lg[17][0] - 0.180_717).abs() < 1e-6); // W<->A
        assert!((lg[12][10] - 6.312_358).abs() < 1e-6); // M<->L
        assert!((lg[6][3] - 5.243_870).abs() < 1e-6); // E<->D
        assert!((lg[11][1] - 6.326_067).abs() < 1e-6); // K<->R
        assert!((lg[16][15] - 6.472_279).abs() < 1e-6); // T<->S
        assert!((lg[19][8] - 0.119_013).abs() < 1e-6); // V<->H

        assert!((wag[18][13] - 6.454_280).abs() < 1e-6); // Y<->F
        assert!((wag[19][9] - 7.821_300).abs() < 1e-6); // V<->I
        assert!((wag[17][0] - 0.113_133).abs() < 1e-6); // W<->A
        assert!((wag[12][10] - 4.854_020).abs() < 1e-6); // M<->L
        assert!((wag[6][3] - 6.174_160).abs() < 1e-6); // E<->D
        assert!((wag[11][1] - 5.351_420).abs() < 1e-6); // K<->R
        assert!((wag[16][15] - 4.378_020).abs() < 1e-6); // T<->S
        assert!((wag[19][8] - 0.118_358).abs() < 1e-6); // V<->H

        for (label, mat) in [("LG", &lg), ("WAG", &wag)] {
            let mut all_ln_s = Vec::with_capacity(190);
            let mut all_b62 = Vec::with_capacity(190);
            for r in 1..20 {
                let res_r = PAML_TO_RESIDUE[r];
                for c in 0..r {
                    let res_c = PAML_TO_RESIDUE[c];
                    all_ln_s.push(mat[r][c].ln());
                    all_b62.push(f64::from(BLOSUM62_SCORES[res_r][res_c]));
                }
            }
            let r_global = pearson_r(&all_ln_s, &all_b62);
            assert!(
                r_global > 0.85,
                "{label} global Pearson r(ln S, BLOSUM62) = {r_global:.4} must exceed 0.85"
            );

            // Every full row (A..V) must correlate positively (> 0.65) with BLOSUM62
            for r in 0..20 {
                let res_r = PAML_TO_RESIDUE[r];
                let mut row_ln_s = Vec::with_capacity(19);
                let mut row_b62 = Vec::with_capacity(19);
                for c in 0..20 {
                    if c == r {
                        continue;
                    }
                    let res_c = PAML_TO_RESIDUE[c];
                    row_ln_s.push(mat[r][c].ln());
                    row_b62.push(f64::from(BLOSUM62_SCORES[res_r][res_c]));
                }
                let r_row = pearson_r(&row_ln_s, &row_b62);
                assert!(
                    r_row > 0.65,
                    "{label} PAML row {r} Pearson r(ln S, BLOSUM62) = {r_row:.4} must be strongly positive"
                );
            }
        }
    }

    #[test]
    fn test_asr_substitution_model_try_parse_default_lg_and_blosum62_retirement() {
        assert_eq!(
            AsrSubstitutionModel::default(),
            AsrSubstitutionModel::LgEmpirical
        );
        assert_eq!(
            AsrSubstitutionModel::try_parse_opt(None).unwrap(),
            AsrSubstitutionModel::LgEmpirical
        );

        for valid_lg in ["", "lg", "LG", "lg08", "lg_empirical", " lg "] {
            assert_eq!(
                AsrSubstitutionModel::try_parse(valid_lg).unwrap(),
                AsrSubstitutionModel::LgEmpirical
            );
        }

        for valid_wag in ["wag", "WAG", "wag01", "wag_empirical"] {
            assert_eq!(
                AsrSubstitutionModel::try_parse(valid_wag).unwrap(),
                AsrSubstitutionModel::WagEmpirical
            );
        }

        for valid_jc in [
            "jukes-cantor",
            "JUKES-CANTOR",
            "jukes_cantor",
            "jc",
            "uniform",
            " jukes-cantor ",
        ] {
            assert_eq!(
                AsrSubstitutionModel::try_parse(valid_jc).unwrap(),
                AsrSubstitutionModel::UniformJukesCantor
            );
        }

        for invalid in [
            "blosum62",
            "BLOSUM62",
            "blosum-62",
            "blosum_62",
            "jtt",
            "dayhoff",
            "pam250",
            "invalid_model",
        ] {
            let err = AsrSubstitutionModel::try_parse(invalid)
                .unwrap_err()
                .to_string();
            assert!(!err.contains("blosum62") || err.contains(&format!("'{invalid}'")));
            assert!(err.contains("'lg'"), "unexpected error: {err}");
            assert!(err.contains("'wag'"), "unexpected error: {err}");
            assert!(err.contains("'jukes-cantor'"), "unexpected error: {err}");
        }
    }

    #[test]
    fn test_asr_transition_matrix_stochasticity_detailed_balance_semigroup_and_clamping() {
        for model in [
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

            // Exact identity at t = 0.0
            let p_zero = build_asr_transition_matrix(model, 0.0);
            for (a, row) in p_zero.iter().enumerate() {
                for (b, &val) in row.iter().enumerate() {
                    let expected = if a == b { 1.0 } else { 0.0 };
                    assert!((val - expected).abs() < 1e-7);
                }
            }

            // Short rate-scaled branch (t_base = 1e-4, t * r_1 = 1.3695e-5) must NOT clamp up to 1e-4
            let t_tiny = 1e-4_f32 * GAMMA4_ALPHA1_RATES[0];
            let p_tiny = build_asr_transition_matrix(model, t_tiny);
            let p_1e4 = build_asr_transition_matrix(model, 1e-4);
            let diag_diff_tiny: f32 = (0..20).map(|a| 1.0 - p_tiny[a][a]).sum();
            let diag_diff_1e4: f32 = (0..20).map(|a| 1.0 - p_1e4[a][a]).sum();
            let ratio = diag_diff_tiny / diag_diff_1e4;
            assert!(
                (ratio - GAMMA4_ALPHA1_RATES[0]).abs() < 0.01,
                "{model:?} tiny branch scaling distorted: ratio={ratio} vs expected {}",
                GAMMA4_ALPHA1_RATES[0]
            );

            // Long rate-scaled branch (t = 10.0 * r_4 = 23.86 < 25.0) must NOT truncate at 10.0
            let p_10 = build_asr_transition_matrix(model, 10.0);
            let p_20 = build_asr_transition_matrix(model, 20.0);
            let pi = model_stationary_probs(model);
            let l1_10: f32 = (0..20).map(|b| (p_10[0][b] - pi[b]).abs()).sum();
            let l1_20: f32 = (0..20).map(|b| (p_20[0][b] - pi[b]).abs()).sum();
            assert!(
                l1_20 < l1_10,
                "{model:?} t=20.0 must be strictly closer to stationary pi than t=10.0 ({l1_20} vs {l1_10})"
            );

            // Chapman-Kolmogorov semigroup identity for EVERY Gamma_4 rate category
            for &rate in &GAMMA4_ALPHA1_RATES {
                let p_a = build_asr_transition_matrix(model, 0.4 * rate);
                let p_b = build_asr_transition_matrix(model, 0.6 * rate);
                let p_ab = build_asr_transition_matrix(model, 1.0 * rate);
                for mat in [&p_a, &p_b, &p_ab] {
                    for (a, row) in mat.iter().enumerate() {
                        let row_sum: f32 = row.iter().sum();
                        assert!((row_sum - 1.0).abs() < 1e-5);
                        for (b, &p_val) in row.iter().enumerate() {
                            assert!(p_val >= 0.0);
                            let lhs = pi[a] * p_val;
                            let rhs = pi[b] * mat[b][a];
                            assert!((lhs - rhs).abs() < 1e-5);
                        }
                    }
                }
                for a in 0..20 {
                    for b in 0..20 {
                        let mut prod = 0.0_f32;
                        for k in 0..20 {
                            prod += p_a[a][k] * p_b[k][b];
                        }
                        assert!(
                            (prod - p_ab[a][b]).abs() < 1e-5,
                            "Chapman-Kolmogorov violated for {model:?} rate={rate} ({a},{b}): {prod} vs {}",
                            p_ab[a][b]
                        );
                    }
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

        let resolved_lg =
            super::ResolvedAsrRateModel::from_static(AsrSubstitutionModel::LgEmpirical);
        let mat_a = cache.get_or_build(&resolved_lg, len_a, false);
        let mat_b = cache.get_or_build(&resolved_lg, len_b, true);
        let expected_b =
            build_transposed_branch_matrix(AsrSubstitutionModel::LgEmpirical, len_b, true);
        assert_ne!(
            mat_a[0][0].to_bits(),
            mat_b[0][0].to_bits(),
            "leaf regularization and 1-ULP branch difference must not collide in TransposedMatrixCache"
        );
        assert_eq!(mat_b, expected_b);
    }

    fn build_zero_branch_clade_chain(
        nodes: &mut Vec<TreeNode>,
        leaf_start: u16,
        count: u16,
    ) -> u16 {
        let mut cur = leaf_start;
        for step in 1..count {
            let next_leaf = leaf_start + step;
            let parent_idx = u16::try_from(nodes.len()).unwrap();
            let p_id = TreeNodeId::new(parent_idx).unwrap();
            nodes[usize::from(cur)].parent = Some(p_id);
            nodes[usize::from(next_leaf)].parent = Some(p_id);
            nodes.push(TreeNode {
                node_id: p_id,
                parent: None,
                left_child: TreeNodeId::new(cur),
                right_child: TreeNodeId::new(next_leaf),
                branch_length: 0.0,
                distance_from_root: 0.0,
                leaf_span_start: leaf_start,
                leaf_span_len: step + 1,
                represented_seq_count: u32::from(step + 1),
                kind: TreeNodeKind::Internal {
                    dominant_tax_id: None,
                    dominant_taxon_label: String::new(),
                    mean_pct_id: Percentage::FULL,
                    abayes_support: None,
                    alrt_stat: None,
                },
            });
            cur = parent_idx;
        }
        cur
    }

    fn build_conflicting_zero_branch_clades_tree() -> (PhylogeneticTree, TreeNodeId, TreeNodeId) {
        let mut nodes = Vec::with_capacity(27);
        for i in 0..14_u16 {
            nodes.push(TreeNode {
                node_id: TreeNodeId::new(i).unwrap(),
                parent: None,
                left_child: None,
                right_child: None,
                branch_length: 0.0,
                distance_from_root: 0.0,
                leaf_span_start: i,
                leaf_span_len: 1,
                represented_seq_count: 1,
                kind: TreeNodeKind::Leaf(TreeLeafMeta {
                    seq_id: None,
                    accession: format!("L{i}"),
                    description: None,
                    tax_id: None,
                    taxon_label: format!("L{i}"),
                    pct_id_to_centroid: Percentage::FULL,
                    cov_to_centroid: Percentage::FULL,
                    seq_len: 1,
                    is_centroid: false,
                    is_pinned_construct: false,
                    selected_col_residue: None,
                    query_pct_id: None,
                }),
            });
        }
        let clade_a = build_zero_branch_clade_chain(&mut nodes, 0, 7);
        let clade_c = build_zero_branch_clade_chain(&mut nodes, 7, 7);
        let root_idx = u16::try_from(nodes.len()).unwrap();
        let root_id = TreeNodeId::new(root_idx).unwrap();
        nodes[usize::from(clade_a)].parent = Some(root_id);
        nodes[usize::from(clade_c)].parent = Some(root_id);
        nodes.push(TreeNode {
            node_id: root_id,
            parent: None,
            left_child: TreeNodeId::new(clade_a),
            right_child: TreeNodeId::new(clade_c),
            branch_length: 0.0,
            distance_from_root: 0.0,
            leaf_span_start: 0,
            leaf_span_len: 14,
            represented_seq_count: 14,
            kind: TreeNodeKind::Internal {
                dominant_tax_id: None,
                dominant_taxon_label: String::new(),
                mean_pct_id: Percentage::FULL,
                abayes_support: None,
                alrt_stat: None,
            },
        });
        let mut slab = vec![Residue::A.as_u8(); 7];
        slab.extend(std::iter::repeat_n(Residue::C.as_u8(), 7));
        let tree = PhylogeneticTree {
            cluster_id: ClusterId::new(0).unwrap(),
            algorithm: TreeAlgorithm::NeighborJoining,
            metric: EvolutionaryDistanceMetric::KimuraProtein,
            alignment_basis: TreeAlignmentBasis::SingleClusterMsa,
            saturated_pair_fraction: Some(0.0),
            log_likelihood: None,
            gamma_alpha: None,
            empirical_freqs_used: false,
            empirical_aa_freqs: None,
            ml_nni_fallback_reason: None,
            outgroup_rooted: false,
            outgroup_leaf_count: 0,
            outgroup_root_child: None,
            newick_label_mode: crate::reader::tree::NewickInternalLabelMode::NodeId,
            total_active_seqs: 14,
            sampled_leaf_count: 14,
            centroid_len: 1,
            root: Some(root_id),
            nodes,
            postorder_leaves: (0..14).map(|i| TreeNodeId::new(i).unwrap()).collect(),
            leaf_member_offsets: (0..=14).collect(),
            leaf_member_seq_ids: (0..14).collect(),
            newick: String::new(),
            leaf_projection_slab: slab,
            centroid_residues: vec![Residue::A],
        };
        (tree, root_id, TreeNodeId::new(clade_a).unwrap())
    }

    #[test]
    fn test_subnormal_zero_branch_conflicting_clades_no_nan_or_uniform_collapse() {
        // 7 'A' leaves vs 7 'C' leaves across zero-length internal branches induce
        // max_val = (1e-6)^7 = 1e-42_f32 (< f32::MIN_POSITIVE, subnormal f32).
        // Rescaling must use direct division (never 1.0 / subnormal = Inf -> 0 * Inf = NaN)
        // so A/C dominate cleanly rather than collapsing to uniform 0.05.
        let (tree, root_id, clade_a) = build_conflicting_zero_branch_clades_tree();
        for target in [root_id, clade_a] {
            let asr = tree
                .reconstruct_ancestral_node(target, AsrSubstitutionModel::LgEmpirical)
                .unwrap();
            let col0 = &asr.columns[0];
            assert!(col0.posterior_prob.is_finite());
            assert!(
                matches!(col0.residue, Some(Residue::A | Residue::C)),
                "expected A or C to dominate subnormal zero-branch split, got {:?}",
                col0.residue
            );
            assert!(
                col0.posterior_prob > 0.40,
                "subnormal zero-branch split must not collapse to uniform 0.05 (got {})",
                col0.posterior_prob
            );
            assert!(
                col0.posterior_prob + col0.alt_posterior_prob > 0.99,
                "A and C must hold >99% combined posterior mass (got {} + {})",
                col0.posterior_prob,
                col0.alt_posterior_prob
            );
        }
    }

    #[test]
    fn eick_2017_alt_all_and_ambiguous_columns_boundary_oracle() {
        let mk_col = |c: u16, res: Option<Residue>, p: f32, alt: Option<Residue>, ap: f32| {
            AncestralColumnCall {
                col: CentroidCol0::new(c).expect("col"),
                residue: res,
                posterior_prob: p,
                alt_residue: alt,
                alt_posterior_prob: ap,
                ambiguity: if res.is_some() {
                    AncestralAmbiguity::from_posterior(p)
                } else {
                    AncestralAmbiguity::Confident
                },
            }
        };
        let columns = vec![
            // Boundary p_top1 == 0.80 -> confident, NOT substituted even if p_alt == 0.20
            mk_col(0, Some(Residue::M), 0.80, Some(Residue::L), 0.20),
            // p_top1 < 0.80 && p_alt >= 0.20 -> substituted in AltAll + reported in ambiguous_columns
            mk_col(1, Some(Residue::A), 0.799, Some(Residue::S), 0.20),
            // p_top1 < 0.80 && p_alt < 0.20 -> NOT substituted in AltAll, STILL in ambiguous_columns
            mk_col(2, Some(Residue::D), 0.65, Some(Residue::E), 0.199),
            // Fitch-deleted gap column -> omitted from BOTH ancestral and AltAll sequences
            mk_col(3, None, 1.0, None, 0.0),
            // Strong ambiguity -> substituted
            mk_col(4, Some(Residue::K), 0.52, Some(Residue::R), 0.44),
        ];
        let alt_all = compute_alt_all_from_columns(&columns);
        let rec = AncestralNodeReconstruction {
            node_id: TreeNodeId::ROOT_ZERO,
            model: AsrSubstitutionModel::LgEmpirical,
            ancestral_fasta_sequence: "MADK".to_owned(),
            alt_all_fasta_sequence: alt_all.alt_all_fasta_sequence.clone(),
            alt_all_substituted_count: alt_all.alt_all_substituted_count,
            alt_all_criterion: alt_all.alt_all_criterion.to_owned(),
            mean_posterior_prob: 0.69225,
            ambiguous_column_count: 3,
            columns,
        };
        assert_eq!(rec.alt_all_fasta_sequence, "MSDR");
        assert_eq!(
            rec.alt_all_fasta_sequence.len(),
            rec.ancestral_fasta_sequence.len()
        );
        assert_eq!(rec.alt_all_substituted_count, 2);
        assert_eq!(rec.alt_all_criterion, ALT_ALL_CRITERION);
        assert_eq!(rec.compute_alt_all(), alt_all);

        let amb = rec.ambiguous_columns();
        assert_eq!(amb.len(), usize::from(rec.ambiguous_column_count));
        assert_eq!(
            amb.iter().map(|c| c.col.get()).collect::<Vec<_>>(),
            vec![1, 2, 4]
        );
    }
}
