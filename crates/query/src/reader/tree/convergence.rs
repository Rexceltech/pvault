//! Streaming All-Node ASR, Analytical CTMC Null-Corrected Convergence (`CSUBST`,
//! Fukushima & Pollock 2023; Rey et al. 2019), and `DIVERGE v4` Site Rate-Shift Scanner
//! (Gu 2001, 2006, 2025) (`pvault_query::reader::tree::convergence`).
//!
//! Enforces:
//! - `INV-E63-CTMC-CONVERGENCE-CALIBRATED-5`: single-pattern streaming L2 scratch (`<= 164 KiB`
//!   at `M = 128`, zero `B * L * 400` allocation), linear `O(U * B * 20)` tree-pass site
//!   `O_C / E_C / V_C`, Satterthwaite variance-matched site `p_value`, exact Poisson pair
//!   `p_value`, and conservative full-`|I|` BH-FDR.
//! - `INV-E63-DIVERGE-RATESHIFT-6`: outgroup-aware ingroup-root splitting, mandatory per-clade
//!   occupancy/leaf Type I gate, Self & Liang (1987) 50:50 boundary-mixture LRT, Gu (2006)
//!   4-group Type II radical shift posterior, and explicit `RateShiftStatus` abstention ADTs.

use super::asr::{AsrSubstitutionModel, ResolvedAsrRateModel};
use super::ml_nni::UniqueSitePatterns;
use super::{
    MlNniFallbackReason, NewickInternalLabelMode, PhylogeneticTree, TreeAlgorithm,
    TreeAlignmentBasis, TreeNodeId, TreeNodeKind,
};
use crate::math::{
    apply_bh_fdr_with_total, brent_maximize_1d, poisson_upper_tail_p, regularized_gamma_q,
    satterthwaite_scaled_poisson_p,
};
use pvault_codec::delta_codec::CENTROID_GAP_BYTE;
use pvault_core::types::Residue;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Hard maximum leaf count for streaming all-node convergence scanning (`INV-E63-CTMC-CONVERGENCE-CALIBRATED-5`).
pub const CONVERGENCE_MAX_LEAVES: u16 = 128;

/// Default top-$K$ convergent sites, branch pairs, and rate-shift sites returned inline.
pub const DEFAULT_CONVERGENCE_TOP_K: usize = 20;

/// Hard upper bound on `top_k` returned in a single convergence report.
pub const MAX_CONVERGENCE_TOP_K: usize = 256;

/// Maximum number of highest-`O_C` candidate pairs receiving exact per-pair `E_C` scoring
/// (exhaustive for all trees with `M <= 48`, bounded `< 20 ms` at `M = 128` while preserving
/// exact full-`|I|` BH-FDR denominator and exact linear-time global `E_C`).
const MAX_PAIR_EXACT_EC: usize = 4_096;

/// Finite ceiling on `omega_c_aa` / `global_omega_c_aa` preventing JSON `Inf`/`NaN` serialization.
const MAX_OMEGA_C_AA: f64 = 1.0e6;

const LEAF_CODE_UNIFORM: u8 = 254;
const LEAF_CODE_GAP: u8 = 255;

/// Closed 1-byte abstention/status discriminator for `DIVERGE v4` site-specific rate shifts
/// (`INV-SCI-EXTERNAL-ORACLE-1`, `INV-E63-DIVERGE-RATESHIFT-6`, `Option<RateShiftStatus>` is 1 B).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum RateShiftStatus {
    Computed = 1,
    #[default]
    SkippedNoCladePartition = 2,
    SkippedInsufficientCladeSize = 3,
    SkippedDegenerateBranchLengths = 4,
    SkippedInsufficientInformativeSites = 5,
}

impl RateShiftStatus {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Computed => "computed",
            Self::SkippedNoCladePartition => "skipped_no_clade_partition",
            Self::SkippedInsufficientCladeSize => "skipped_insufficient_clade_size",
            Self::SkippedDegenerateBranchLengths => "skipped_degenerate_branch_lengths",
            Self::SkippedInsufficientInformativeSites => "skipped_insufficient_informative_sites",
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<RateShiftStatus>() == 1);
    assert!(core::mem::size_of::<Option<RateShiftStatus>>() == 1);
};

/// Finite JSON-safe ratio `O_C / E_C`, returning `0.0` whenever `O_C <= 0` or `E_C <= 0` and
/// capping at `MAX_OMEGA_C_AA = 1e6` (`INV-E63-CTMC-CONVERGENCE-CALIBRATED-5`).
#[inline]
#[must_use]
pub fn safe_omega_c_aa(o_c: f64, e_c: f64) -> f64 {
    if !o_c.is_finite() || !e_c.is_finite() || o_c <= 0.0 || e_c <= 0.0 {
        0.0
    } else {
        (o_c / e_c).min(MAX_OMEGA_C_AA)
    }
}

/// Top convergent ancestral-to-derived amino acid transition summary at a site.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConvergentTransitionSummaryDto {
    pub anc_aa: char,
    pub der_aa: char,
    pub posterior_weight: f32,
    pub branch_pair_count: u32,
}

/// Per-site analytical CTMC null-corrected convergent evolution summary (`CSUBST`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConvergentSiteDto {
    pub col_1based: u16,
    pub observed_convergence: f64,
    pub expected_convergence: f64,
    pub null_variance: f64,
    pub omega_c_aa: f64,
    pub p_value: f64,
    pub q_value: f64,
    pub concordant_o_c: f64,
    pub discordant_o_c: f64,
    #[serde(default)]
    pub top_transitions: Vec<ConvergentTransitionSummaryDto>,
}

/// Per-branch-pair analytical CTMC null-corrected convergent evolution summary (`CSUBST`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConvergentBranchPairDto {
    pub branch_a_node_id: u16,
    pub branch_b_node_id: u16,
    pub branch_a_label: String,
    pub branch_b_label: String,
    pub branch_a_length: f32,
    pub branch_b_length: f32,
    pub observed_convergence: f64,
    pub expected_convergence: f64,
    pub omega_c_aa: f64,
    pub p_value: f64,
    pub q_value: f64,
    #[serde(default)]
    pub top_site_cols_1based: Vec<u16>,
}

/// Per-site `DIVERGE v4` (Gu 2001/2006) Type I rate-shift & Type II radical-shift summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RateShiftSiteDto {
    pub col_1based: u16,
    pub type1_posterior_q: f32,
    pub clade_a_rate: f32,
    pub clade_b_rate: f32,
    pub log2_rate_ratio: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clade_a_modal_aa: Option<char>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clade_b_modal_aa: Option<char>,
    pub is_type2_radical_shift: bool,
    pub type2_posterior: f32,
}

/// Two-clade `DIVERGE v4` Type I / Type II functional divergence report (`INV-E63-DIVERGE-RATESHIFT-6`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RateShiftReportDto {
    pub status: RateShiftStatus,
    pub clade_a_label: String,
    pub clade_b_label: String,
    pub clade_a_leaf_count: u16,
    pub clade_b_leaf_count: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theta_i_mle: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theta_i_lrt_stat: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theta_i_p_value: Option<f64>,
    pub tested_site_count: u16,
    pub significant_site_count: u16,
    #[serde(default)]
    pub top_rate_shift_sites: Vec<RateShiftSiteDto>,
}

impl RateShiftReportDto {
    #[must_use]
    fn skipped(
        status: RateShiftStatus,
        clade_a_label: String,
        clade_b_label: String,
        clade_a_leaf_count: u16,
        clade_b_leaf_count: u16,
    ) -> Self {
        Self {
            status,
            clade_a_label,
            clade_b_label,
            clade_a_leaf_count,
            clade_b_leaf_count,
            theta_i_mle: None,
            theta_i_lrt_stat: None,
            theta_i_p_value: None,
            tested_site_count: 0,
            significant_site_count: 0,
            top_rate_shift_sites: Vec::new(),
        }
    }
}

/// Complete phylogenetic convergence & site rate-shift report (`E63`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConvergenceReportDto {
    pub cluster_id: u32,
    pub alignment_basis: TreeAlignmentBasis,
    pub algorithm: TreeAlgorithm,
    pub outgroup_rooted: bool,
    pub newick_label_mode: NewickInternalLabelMode,
    pub newick: String,
    pub gamma_alpha: f32,
    pub empirical_freqs_used: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_likelihood: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ml_nni_fallback_reason: Option<MlNniFallbackReason>,
    pub sampled_leaf_count: u16,
    pub tested_site_count: u16,
    pub eligible_branch_pair_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foreground_branch_count: Option<u16>,
    pub total_observed_convergence: f64,
    pub total_expected_convergence: f64,
    pub global_omega_c_aa: f64,
    #[serde(default)]
    pub top_convergent_sites: Vec<ConvergentSiteDto>,
    #[serde(default)]
    pub top_convergent_branch_pairs: Vec<ConvergentBranchPairDto>,
    pub rate_shift: RateShiftReportDto,
}

/// Cohesive configuration for [`scan_tree_convergence_and_rate_shifts`].
#[derive(Clone, Debug, Default)]
pub struct ConvergenceScanConfig<'a> {
    /// Optional mask over `0..tree.sampled_leaf_count` marking foreground leaves.
    pub foreground_leaves: Option<&'a [bool]>,
    /// Optional mask over `0..tree.sampled_leaf_count` marking background leaves.
    pub background_leaves: Option<&'a [bool]>,
    pub foreground_label: Option<&'a str>,
    pub background_label: Option<&'a str>,
    pub top_k: usize,
}

/// Reusable single-pattern L2-resident all-node upward+downward ASR scratch (`<= 164 KiB` at `M=128`).
struct StreamingPatternScratch {
    num_nodes: usize,
    /// `up[(node * 4 + cat) * 20 .. +20]`
    up: Vec<f64>,
    up_scale: Vec<f64>,
    /// `down[(node * 4 + cat) * 20 .. +20]`
    down: Vec<f64>,
    down_scale: Vec<f64>,
    /// Precomputed `P^{(k)}(t_e)` for each node `e` (`node * 4 + cat`), plus transposed copy.
    trans_p: Vec<[[f64; 20]; 20]>,
    trans_pt: Vec<[[f64; 20]; 20]>,
    /// Pre-allocated per-node per-branch buffers reused across patterns.
    indel_bits: Vec<u8>,
    present_node: Vec<bool>,
    s_arrival: Vec<[f64; 20]>,
    mu_arrival: Vec<[[f64; 20]; 4]>,
    /// Reusable `O(N * 20)` tree-pass buffers for exact linear `Excl(e)` subtraction.
    sub_sum: Vec<[f64; 20]>,
    anc_sum: Vec<[f64; 20]>,
    sub_sq_sum: Vec<[f64; 20]>,
    anc_sq_sum: Vec<[f64; 20]>,
}

impl StreamingPatternScratch {
    fn new(tree: &PhylogeneticTree, resolved: &ResolvedAsrRateModel) -> Self {
        let n = tree.nodes.len();
        let rates = resolved.gamma4_rates_f64();
        let mut trans_p = vec![[[0.0_f64; 20]; 20]; n * 4];
        let mut trans_pt = vec![[[0.0_f64; 20]; 20]; n * 4];
        for (u, node) in tree.nodes.iter().enumerate() {
            let bl = if node.branch_length.is_finite() {
                f64::from(node.branch_length).clamp(0.0, 10.0)
            } else {
                0.05
            };
            for (k, &rate) in rates.iter().enumerate() {
                let p = resolved.transition_matrix_f64(bl * rate);
                let mut pt = [[0.0_f64; 20]; 20];
                for (r, row) in p.iter().enumerate() {
                    for (c, &val) in row.iter().enumerate() {
                        pt[c][r] = val;
                    }
                }
                trans_p[u * 4 + k] = p;
                trans_pt[u * 4 + k] = pt;
            }
        }
        Self {
            num_nodes: n,
            up: vec![0.0_f64; n * 4 * 20],
            up_scale: vec![0.0_f64; n * 4],
            down: vec![0.0_f64; n * 4 * 20],
            down_scale: vec![0.0_f64; n * 4],
            trans_p,
            trans_pt,
            indel_bits: vec![0_u8; n],
            present_node: vec![false; n],
            s_arrival: vec![[0.0_f64; 20]; n],
            mu_arrival: vec![[[0.0_f64; 20]; 4]; n],
            sub_sum: vec![[0.0_f64; 20]; n],
            anc_sum: vec![[0.0_f64; 20]; n],
            sub_sq_sum: vec![[0.0_f64; 20]; n],
            anc_sq_sum: vec![[0.0_f64; 20]; n],
        }
    }

    #[inline]
    fn up_slice(&self, node: usize, cat: usize) -> &[f64] {
        let base = (node * 4 + cat) * 20;
        &self.up[base..base + 20]
    }

    #[inline]
    fn up_slice_mut(&mut self, node: usize, cat: usize) -> &mut [f64] {
        let base = (node * 4 + cat) * 20;
        &mut self.up[base..base + 20]
    }

    #[inline]
    fn down_slice(&self, node: usize, cat: usize) -> &[f64] {
        let base = (node * 4 + cat) * 20;
        &self.down[base..base + 20]
    }

    #[inline]
    fn down_slice_mut(&mut self, node: usize, cat: usize) -> &mut [f64] {
        let base = (node * 4 + cat) * 20;
        &mut self.down[base..base + 20]
    }

    /// Runs single-pattern Fitch presence, upward Felsenstein pass, and downward Felsenstein pass
    /// across all nodes and all 4 rate categories, returning exact site rate posteriors `w_k`.
    fn evaluate_pattern_all_nodes(
        &mut self,
        tree: &PhylogeneticTree,
        root_idx: usize,
        postorder: &[usize],
        pat_states: &[u8],
        pi: &[f64; 20],
    ) -> [f64; 4] {
        self.compute_fitch_presence(tree, root_idx, postorder, pat_states);
        self.run_upward_felsenstein(tree, postorder, pat_states);
        self.run_downward_felsenstein(tree, root_idx, postorder, pi);
        self.compute_site_rate_posteriors(root_idx, pi)
    }

    fn compute_fitch_presence(
        &mut self,
        tree: &PhylogeneticTree,
        root_idx: usize,
        postorder: &[usize],
        pat_states: &[u8],
    ) {
        let leaf_count = tree.sampled_leaf_count as usize;
        let mut non_gap_leaves = 0usize;
        for &u in postorder {
            if u < leaf_count {
                let is_gap = pat_states[u] == LEAF_CODE_GAP;
                self.indel_bits[u] = if is_gap { 0b01 } else { 0b10 };
                if !is_gap {
                    non_gap_leaves += 1;
                }
            } else {
                let lc = tree.nodes[u].left_child.map(TreeNodeId::as_usize);
                let rc = tree.nodes[u].right_child.map(TreeNodeId::as_usize);
                let sl = lc.map_or(0b10, |l| self.indel_bits[l]);
                let sr = rc.map_or(0b10, |r| self.indel_bits[r]);
                let inter = sl & sr;
                self.indel_bits[u] = if inter != 0 { inter } else { sl | sr };
            }
        }
        let root_bits = self.indel_bits[root_idx];
        self.present_node[root_idx] = if root_bits == 0b11 {
            non_gap_leaves * 2 >= leaf_count
        } else {
            (root_bits & 0b10) != 0
        };
        for &u in postorder.iter().rev() {
            if u == root_idx {
                continue;
            }
            let p = tree.nodes[u].parent.map_or(root_idx, TreeNodeId::as_usize);
            let p_bit = if self.present_node[p] { 0b10 } else { 0b01 };
            let cur_bits = self.indel_bits[u];
            let chosen = if (cur_bits & p_bit) != 0 {
                p_bit
            } else if (cur_bits & 0b10) != 0 {
                0b10
            } else {
                0b01
            };
            self.present_node[u] = (chosen & 0b10) != 0;
        }
    }

    fn run_upward_felsenstein(
        &mut self,
        tree: &PhylogeneticTree,
        postorder: &[usize],
        pat_states: &[u8],
    ) {
        let leaf_count = tree.sampled_leaf_count as usize;
        for &u in postorder {
            if u < leaf_count {
                let code = pat_states[u];
                for cat in 0..4 {
                    let dst = self.up_slice_mut(u, cat);
                    match code {
                        LEAF_CODE_GAP => dst.fill(1.0),
                        LEAF_CODE_UNIFORM => dst.fill(0.05),
                        idx => {
                            dst.fill(0.0);
                            dst[usize::from(idx)] = 1.0;
                        }
                    }
                    self.up_scale[u * 4 + cat] = 0.0;
                }
            } else {
                let lc = tree.nodes[u].left_child.map(TreeNodeId::as_usize);
                let rc = tree.nodes[u].right_child.map(TreeNodeId::as_usize);
                for cat in 0..4 {
                    let l_msg = lc.map_or([1.0_f64; 20], |l| self.child_up_msg(l, cat));
                    let r_msg = rc.map_or([1.0_f64; 20], |r| self.child_up_msg(r, cat));
                    let dst = self.up_slice_mut(u, cat);
                    for i in 0..20 {
                        dst[i] = l_msg[i] * r_msg[i];
                    }
                    let ls = normalize_vec20(dst);
                    let sl = lc.map_or(0.0, |l| self.up_scale[l * 4 + cat]);
                    let sr = rc.map_or(0.0, |r| self.up_scale[r * 4 + cat]);
                    self.up_scale[u * 4 + cat] = sl + sr + ls;
                }
            }
        }
    }

    fn run_downward_felsenstein(
        &mut self,
        tree: &PhylogeneticTree,
        root_idx: usize,
        postorder: &[usize],
        pi: &[f64; 20],
    ) {
        for cat in 0..4 {
            self.down_slice_mut(root_idx, cat).copy_from_slice(pi);
            self.down_scale[root_idx * 4 + cat] = 0.0;
        }
        for &u in postorder.iter().rev() {
            let Some(l_id) = tree.nodes[u].left_child else {
                continue;
            };
            let Some(r_id) = tree.nodes[u].right_child else {
                continue;
            };
            let l = l_id.as_usize();
            let r = r_id.as_usize();
            for cat in 0..4 {
                let r_msg = self.child_up_msg(r, cat);
                let l_msg = self.child_up_msg(l, cat);
                let mut parent_for_l = [0.0_f64; 20];
                let mut parent_for_r = [0.0_f64; 20];
                let d_u = self.down_slice(u, cat);
                for a in 0..20 {
                    parent_for_l[a] = d_u[a] * r_msg[a];
                    parent_for_r[a] = d_u[a] * l_msg[a];
                }
                let pl_mat = self.trans_p[l * 4 + cat];
                let pr_mat = self.trans_p[r * 4 + cat];
                let mut dl = [0.0_f64; 20];
                let mut dr = [0.0_f64; 20];
                for a in 0..20 {
                    let wl = parent_for_l[a];
                    let wr = parent_for_r[a];
                    for b in 0..20 {
                        dl[b] += wl * pl_mat[a][b];
                        dr[b] += wr * pr_mat[a][b];
                    }
                }
                let lsl = normalize_vec20(&mut dl);
                let lsr = normalize_vec20(&mut dr);
                self.down_slice_mut(l, cat).copy_from_slice(&dl);
                self.down_scale[l * 4 + cat] =
                    self.down_scale[u * 4 + cat] + self.up_scale[r * 4 + cat] + lsl;
                self.down_slice_mut(r, cat).copy_from_slice(&dr);
                self.down_scale[r * 4 + cat] =
                    self.down_scale[u * 4 + cat] + self.up_scale[l * 4 + cat] + lsr;
            }
        }
    }

    fn compute_site_rate_posteriors(&self, root_idx: usize, pi: &[f64; 20]) -> [f64; 4] {
        let mut log_liks = [f64::NEG_INFINITY; 4];
        let mut max_ll = f64::NEG_INFINITY;
        for (cat, slot) in log_liks.iter_mut().enumerate() {
            let u_root = self.up_slice(root_idx, cat);
            let sum: f64 = pi.iter().zip(u_root).map(|(&p, &u)| p * u).sum();
            if sum > 0.0 && sum.is_finite() {
                let ll = self.up_scale[root_idx * 4 + cat] + sum.ln();
                *slot = ll;
                if ll > max_ll {
                    max_ll = ll;
                }
            }
        }
        if !max_ll.is_finite() {
            return [0.25; 4];
        }
        let mut w = [0.0_f64; 4];
        let mut sum_w = 0.0_f64;
        for (dst, &ll) in w.iter_mut().zip(&log_liks) {
            let v = if ll.is_finite() {
                (ll - max_ll).exp()
            } else {
                0.0
            };
            *dst = v;
            sum_w += v;
        }
        if sum_w > 0.0 {
            for slot in &mut w {
                *slot /= sum_w;
            }
            w
        } else {
            [0.25; 4]
        }
    }

    #[inline]
    fn child_up_msg(&self, child: usize, cat: usize) -> [f64; 20] {
        let pt = &self.trans_pt[child * 4 + cat];
        let src = self.up_slice(child, cat);
        let mut out = [0.0_f64; 20];
        for (&sv, col) in src.iter().zip(pt) {
            for (slot, &pv) in out.iter_mut().zip(col) {
                *slot += pv * sv;
            }
        }
        out
    }

    /// Computes exact joint parent-child branch posterior `P_e(a -> b | D_pat)` integrated across
    /// all 4 discrete Gamma categories via log-sum-exp, returning `[[f64; 20]; 20]` normalized to sum `1.0`.
    fn exact_branch_joint_posterior(
        &self,
        tree: &PhylogeneticTree,
        branch_child: usize,
    ) -> [[f64; 20]; 20] {
        let Some(p_id) = tree.nodes[branch_child].parent else {
            return [[0.0; 20]; 20];
        };
        let p = p_id.as_usize();
        let sib = sibling_of(tree, p, branch_child);
        let mut cat_joints = [[[0.0_f64; 20]; 20]; 4];
        let mut cat_scales = [f64::NEG_INFINITY; 4];
        let mut max_scale = f64::NEG_INFINITY;

        for cat in 0..4 {
            let sib_msg = sib.map_or([1.0_f64; 20], |s| self.child_up_msg(s, cat));
            let d_p = self.down_slice(p, cat);
            let u_c = self.up_slice(branch_child, cat);
            let p_mat = &self.trans_p[branch_child * 4 + cat];
            let mut u_away = [0.0_f64; 20];
            for a in 0..20 {
                u_away[a] = d_p[a] * sib_msg[a];
            }
            let scale = self.down_scale[p * 4 + cat]
                + sib.map_or(0.0, |s| self.up_scale[s * 4 + cat])
                + self.up_scale[branch_child * 4 + cat];
            cat_scales[cat] = scale;
            if scale > max_scale {
                max_scale = scale;
            }
            for a in 0..20 {
                let ua = u_away[a];
                for b in 0..20 {
                    cat_joints[cat][a][b] = ua * p_mat[a][b] * u_c[b];
                }
            }
        }

        let mut joint = [[0.0_f64; 20]; 20];
        let mut total = 0.0_f64;
        if max_scale.is_finite() {
            for (cat, &sc) in cat_scales.iter().enumerate() {
                if !sc.is_finite() {
                    continue;
                }
                let wt = (sc - max_scale).exp();
                for a in 0..20 {
                    for b in 0..20 {
                        let v = wt * cat_joints[cat][a][b];
                        joint[a][b] += v;
                        total += v;
                    }
                }
            }
        }
        if total > 0.0 && total.is_finite() {
            let inv = 1.0 / total;
            for row in &mut joint {
                for slot in row.iter_mut() {
                    *slot *= inv;
                }
            }
        }
        joint
    }

    /// Computes exact marginal node posterior `P(X_u = a | D_pat)` integrated across all 4 rate
    /// categories (exposed for marginal-consistency oracle verification).
    #[cfg(test)]
    fn exact_node_marginal_posterior(&self, node: usize) -> [f64; 20] {
        let mut scales = [f64::NEG_INFINITY; 4];
        let mut max_s = f64::NEG_INFINITY;
        for (cat, slot) in scales.iter_mut().enumerate() {
            let s = self.up_scale[node * 4 + cat] + self.down_scale[node * 4 + cat];
            *slot = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut out = [0.0_f64; 20];
        let mut total = 0.0_f64;
        if max_s.is_finite() {
            for (cat, &sc) in scales.iter().enumerate() {
                let wt = (sc - max_s).exp();
                let u = self.up_slice(node, cat);
                let d = self.down_slice(node, cat);
                for a in 0..20 {
                    let v = wt * u[a] * d[a];
                    out[a] += v;
                    total += v;
                }
            }
        }
        if total > 0.0 {
            for slot in &mut out {
                *slot /= total;
            }
        }
        out
    }

    /// Computes `mu_e^{(k)}(b) = sum_{a != b} P(X_p = a | D_pat, k) * P_{ab}^{(k)}(t_e)`.
    fn compute_parent_conditioned_mu(
        &self,
        parent_node: usize,
        branch_child: usize,
        cat: usize,
    ) -> [f64; 20] {
        let u_p = self.up_slice(parent_node, cat);
        let d_p = self.down_slice(parent_node, cat);
        let mut post_p = [0.0_f64; 20];
        let mut sum_p = 0.0_f64;
        for a in 0..20 {
            let v = u_p[a] * d_p[a];
            post_p[a] = v;
            sum_p += v;
        }
        if sum_p > 0.0 && sum_p.is_finite() {
            let inv = 1.0 / sum_p;
            for slot in &mut post_p {
                *slot *= inv;
            }
        } else {
            return [0.0; 20];
        }
        let p_mat = &self.trans_p[branch_child * 4 + cat];
        let mut mu = [0.0_f64; 20];
        for a in 0..20 {
            let pa = post_p[a];
            for b in 0..20 {
                if a != b {
                    mu[b] += pa * p_mat[a][b];
                }
            }
        }
        mu
    }

    fn populate_subtree_and_ancestor_sums<F>(
        &mut self,
        tree: &PhylogeneticTree,
        root_idx: usize,
        postorder: &[usize],
        active_branch: &[bool],
        compute_variance: bool,
        get_vec: &F,
    ) -> ([f64; 20], [f64; 20])
    where
        F: Fn(&Self, usize) -> [f64; 20],
    {
        let mut total = [0.0_f64; 20];
        let mut total_sq = [0.0_f64; 20];
        for &u in postorder {
            let val = if active_branch[u] {
                get_vec(self, u)
            } else {
                [0.0; 20]
            };
            let lc = tree.nodes[u].left_child.map(TreeNodeId::as_usize);
            let rc = tree.nodes[u].right_child.map(TreeNodeId::as_usize);
            let mut s = val;
            if let Some(l) = lc {
                for b in 0..20 {
                    s[b] += self.sub_sum[l][b];
                }
            }
            if let Some(r) = rc {
                for b in 0..20 {
                    s[b] += self.sub_sum[r][b];
                }
            }
            self.sub_sum[u] = s;
            if active_branch[u] {
                for b in 0..20 {
                    total[b] += val[b];
                }
            }
            if compute_variance {
                let mut sq = [0.0_f64; 20];
                for b in 0..20 {
                    sq[b] = val[b] * val[b];
                }
                let mut s_sq = sq;
                if let Some(l) = lc {
                    for b in 0..20 {
                        s_sq[b] += self.sub_sq_sum[l][b];
                    }
                }
                if let Some(r) = rc {
                    for b in 0..20 {
                        s_sq[b] += self.sub_sq_sum[r][b];
                    }
                }
                self.sub_sq_sum[u] = s_sq;
                if active_branch[u] {
                    for b in 0..20 {
                        total_sq[b] += sq[b];
                    }
                }
            }
        }
        self.anc_sum[root_idx] = [0.0; 20];
        if compute_variance {
            self.anc_sq_sum[root_idx] = [0.0; 20];
        }
        for &u in postorder.iter().rev() {
            if u == root_idx {
                continue;
            }
            let p = tree.nodes[u].parent.map_or(root_idx, TreeNodeId::as_usize);
            let p_val = if active_branch[p] {
                get_vec(self, p)
            } else {
                [0.0; 20]
            };
            for b in 0..20 {
                self.anc_sum[u][b] = self.anc_sum[p][b] + p_val[b];
            }
            if compute_variance {
                for b in 0..20 {
                    self.anc_sq_sum[u][b] = self.anc_sq_sum[p][b] + p_val[b] * p_val[b];
                }
            }
        }
        (total, total_sq)
    }

    /// Linear `O(N * 20)` tree-pass exact inclusion-exclusion over the non-sister,
    /// non-ancestor-descendant pair graph `I`, computing `(sum_pairs, shared_edge_variance_extra)`
    /// for a vector field `get_vec(node)` (zero `O(B^2)` loops!).
    fn linear_tree_pair_sum_and_var<F>(
        &mut self,
        tree: &PhylogeneticTree,
        root_idx: usize,
        postorder: &[usize],
        active_branch: &[bool],
        compute_variance: bool,
        get_vec: F,
    ) -> (f64, f64)
    where
        F: Fn(&Self, usize) -> [f64; 20],
    {
        let (total, total_sq) = self.populate_subtree_and_ancestor_sums(
            tree,
            root_idx,
            postorder,
            active_branch,
            compute_variance,
            &get_vec,
        );

        let mut pair_sum_double = 0.0_f64;
        let mut shared_var_extra = 0.0_f64;
        for u in 0..self.num_nodes {
            if !active_branch[u] {
                continue;
            }
            let val = get_vec(self, u);
            let sib_val = tree.nodes[u]
                .parent
                .and_then(|p| sibling_of(tree, p.as_usize(), u))
                .filter(|&s| active_branch[s])
                .map_or([0.0; 20], |s| get_vec(self, s));
            for b in 0..20 {
                let m_u =
                    (total[b] - self.sub_sum[u][b] - sib_val[b] - self.anc_sum[u][b]).max(0.0);
                pair_sum_double += val[b] * m_u;
                if compute_variance {
                    let q_u = (total_sq[b]
                        - self.sub_sq_sum[u][b]
                        - sib_val[b] * sib_val[b]
                        - self.anc_sq_sum[u][b])
                        .max(0.0);
                    let cov_extra = (m_u * m_u - q_u).max(0.0);
                    shared_var_extra += val[b] * (1.0 - val[b]).max(0.0) * cov_extra;
                }
            }
        }
        (0.5 * pair_sum_double, shared_var_extra)
    }
}

#[inline]
fn normalize_vec20(vec20: &mut [f64]) -> f64 {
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

#[inline]
fn sibling_of(tree: &PhylogeneticTree, parent_idx: usize, child_idx: usize) -> Option<usize> {
    let p = tree.nodes.get(parent_idx)?;
    let lc = p.left_child.map(TreeNodeId::as_usize);
    let rc = p.right_child.map(TreeNodeId::as_usize);
    if lc == Some(child_idx) {
        rc
    } else if rc == Some(child_idx) {
        lc
    } else {
        None
    }
}

fn collect_postorder(tree: &PhylogeneticTree, root_idx: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(tree.nodes.len());
    let mut stack = vec![(root_idx, false)];
    while let Some((u, visited)) = stack.pop() {
        if visited {
            out.push(u);
        } else {
            stack.push((u, true));
            if let Some(rc) = tree.nodes[u].right_child {
                stack.push((rc.as_usize(), false));
            }
            if let Some(lc) = tree.nodes[u].left_child {
                stack.push((lc.as_usize(), false));
            }
        }
    }
    out
}

/// Identifies eligible branches `E` and independent branch pairs `I` (excluding reversible
/// root-split edges, outgroup subtree + root-adjacent ingroup stem when `outgroup_rooted`,
/// sister pairs, and ancestor-descendant pairs; and restricting to strict foreground subtrees
/// when `foreground_leaves` is supplied).
struct EligibleBranchGraph {
    eligible_nodes: Vec<usize>,
    independent_pair_list: Vec<(usize, usize)>,
    pair_index_lookup: HashMap<(usize, usize), usize>,
}

impl EligibleBranchGraph {
    fn build(
        tree: &PhylogeneticTree,
        root_idx: usize,
        postorder: &[usize],
        foreground_leaves: Option<&[bool]>,
    ) -> Self {
        let n = tree.nodes.len();
        let leaf_count = tree.sampled_leaf_count as usize;
        let mut in_outgroup = vec![false; n];
        if tree.outgroup_rooted
            && let Some(og_child) = tree.outgroup_root_child
        {
            let mut stack = vec![og_child.as_usize()];
            while let Some(u) = stack.pop() {
                in_outgroup[u] = true;
                if let Some(l) = tree.nodes[u].left_child {
                    stack.push(l.as_usize());
                }
                if let Some(r) = tree.nodes[u].right_child {
                    stack.push(r.as_usize());
                }
            }
        }

        // Compute foreground subtree purity: every descendant leaf in `F` (`fg_cnt == tot_cnt > 0`).
        let mut fg_pure = vec![true; n];
        if let Some(fg) = foreground_leaves {
            let mut fg_cnt = vec![0_u32; n];
            let mut tot_cnt = vec![0_u32; n];
            for &u in postorder {
                if u < leaf_count {
                    tot_cnt[u] = 1;
                    fg_cnt[u] = u32::from(fg.get(u).copied().unwrap_or(false));
                } else {
                    let lc = tree.nodes[u].left_child.map(TreeNodeId::as_usize);
                    let rc = tree.nodes[u].right_child.map(TreeNodeId::as_usize);
                    tot_cnt[u] = lc.map_or(0, |l| tot_cnt[l]) + rc.map_or(0, |r| tot_cnt[r]);
                    fg_cnt[u] = lc.map_or(0, |l| fg_cnt[l]) + rc.map_or(0, |r| fg_cnt[r]);
                }
                fg_pure[u] = tot_cnt[u] > 0 && fg_cnt[u] == tot_cnt[u];
            }
        }

        let root_lc = tree.nodes[root_idx].left_child.map(TreeNodeId::as_usize);
        let root_rc = tree.nodes[root_idx].right_child.map(TreeNodeId::as_usize);

        let mut eligible_nodes = Vec::new();
        for u in 0..n {
            if u == root_idx {
                continue;
            }
            // Exclude reversible root-split edges (both root children on midpoint-rooted AND
            // outgroup/ingroup root-split edges on outgroup-rooted trees).
            if Some(u) == root_lc || Some(u) == root_rc {
                continue;
            }
            if in_outgroup[u] {
                continue;
            }
            if !fg_pure[u] {
                continue;
            }
            eligible_nodes.push(u);
        }

        // Precompute DFS entry/exit times for O(1) ancestor-descendant test.
        let mut tin = vec![0_u32; n];
        let mut tout = vec![0_u32; n];
        let mut timer = 0_u32;
        let mut stack = vec![(root_idx, false)];
        while let Some((u, exit)) = stack.pop() {
            if exit {
                tout[u] = timer;
            } else {
                timer += 1;
                tin[u] = timer;
                stack.push((u, true));
                if let Some(rc) = tree.nodes[u].right_child {
                    stack.push((rc.as_usize(), false));
                }
                if let Some(lc) = tree.nodes[u].left_child {
                    stack.push((lc.as_usize(), false));
                }
            }
        }

        let mut independent_pair_list = Vec::new();
        let mut pair_index_lookup = HashMap::new();
        for (i, &a) in eligible_nodes.iter().enumerate() {
            let pa = tree.nodes[a].parent;
            for &b in &eligible_nodes[i + 1..] {
                if pa == tree.nodes[b].parent {
                    continue; // exclude sister pairs
                }
                let a_anc_b = tin[a] <= tin[b] && tout[b] <= tout[a];
                let b_anc_a = tin[b] <= tin[a] && tout[a] <= tout[b];
                if a_anc_b || b_anc_a {
                    continue; // exclude ancestor-descendant pairs
                }
                let idx = independent_pair_list.len();
                let key = if a <= b { (a, b) } else { (b, a) };
                independent_pair_list.push(key);
                pair_index_lookup.insert(key, idx);
            }
        }

        Self {
            eligible_nodes,
            independent_pair_list,
            pair_index_lookup,
        }
    }
}

/// Pattern-level convergence statistics computed once per unique site pattern `u`.
struct PatternConvergenceStats {
    o_c: f64,
    e_c: f64,
    null_variance: f64,
    concordant_o_c: f64,
    discordant_o_c: f64,
    top_transitions: Vec<ConvergentTransitionSummaryDto>,
}

/// Formats a compact human-readable branch label (`accession` for leaves, `N<id> (<taxon>)` for internal).
fn format_branch_label(tree: &PhylogeneticTree, node_idx: usize) -> String {
    match &tree.nodes[node_idx].kind {
        TreeNodeKind::Leaf(m) => m.accession.clone(),
        TreeNodeKind::Internal {
            dominant_taxon_label,
            ..
        } => {
            if dominant_taxon_label.is_empty() {
                format!("N{node_idx}")
            } else {
                format!("N{node_idx} ({dominant_taxon_label})")
            }
        }
    }
}

fn ensure_disjoint_clades(
    tree: &PhylogeneticTree,
    leaf_count: usize,
    foreground: Option<&[bool]>,
    background: Option<&[bool]>,
) -> anyhow::Result<()> {
    if let (Some(fg), Some(bg)) = (foreground, background) {
        let mut overlap = Vec::new();
        for leaf in 0..leaf_count {
            if fg.get(leaf).copied().unwrap_or(false) && bg.get(leaf).copied().unwrap_or(false) {
                overlap.push(format_branch_label(tree, leaf));
            }
        }
        if !overlap.is_empty() {
            overlap.sort_unstable();
            overlap.truncate(8);
            anyhow::bail!(
                "foreground and background clades overlap on {} leaf/leaves ({}); clades must be disjoint",
                overlap.len(),
                overlap.join(", ")
            );
        }
    }
    Ok(())
}

/// Scans a rooted [`PhylogeneticTree`] for analytical CTMC null-corrected convergent substitutions
/// (`CSUBST`, Fukushima & Pollock 2023) and two-clade `DIVERGE v4` Type I / Type II site rate
/// shifts (Gu 2001/2006) using single-pattern streaming L2-resident all-node ASR.
pub fn scan_tree_convergence_and_rate_shifts(
    tree: &PhylogeneticTree,
    config: &ConvergenceScanConfig<'_>,
) -> anyhow::Result<ConvergenceReportDto> {
    let top_k = if config.top_k == 0 {
        DEFAULT_CONVERGENCE_TOP_K
    } else {
        config.top_k.min(MAX_CONVERGENCE_TOP_K)
    };
    let leaf_count = tree.sampled_leaf_count as usize;
    let ref_len = tree.centroid_len as usize;
    anyhow::ensure!(
        leaf_count <= usize::from(CONVERGENCE_MAX_LEAVES),
        "Convergence scan requires <= {CONVERGENCE_MAX_LEAVES} leaves (got {leaf_count}); pass max_leaves <= {CONVERGENCE_MAX_LEAVES}"
    );
    ensure_disjoint_clades(
        tree,
        leaf_count,
        config.foreground_leaves,
        config.background_leaves,
    )?;

    let gamma_alpha = tree.gamma_alpha.unwrap_or(1.0);
    let Some(root_id) = tree.root else {
        return Ok(empty_convergence_report(tree, gamma_alpha));
    };
    if leaf_count == 0 || ref_len == 0 || tree.nodes.is_empty() {
        return Ok(empty_convergence_report(tree, gamma_alpha));
    }

    let resolved = ResolvedAsrRateModel::for_tree(tree, AsrSubstitutionModel::LgEmpirical);
    let patterns =
        UniqueSitePatterns::from_aligned_matrix(&tree.leaf_projection_slab, leaf_count, ref_len);
    let root_idx = root_id.as_usize();
    let postorder = collect_postorder(tree, root_idx);

    let rate_shift = compute_diverge_v4_rate_shifts(tree, &resolved, root_idx, config, top_k);

    if patterns.pattern_count == 0 || leaf_count < 4 {
        let mut rep = empty_convergence_report(tree, gamma_alpha);
        rep.rate_shift = rate_shift;
        return Ok(rep);
    }

    let eligible = EligibleBranchGraph::build(tree, root_idx, &postorder, config.foreground_leaves);
    let total_pairs = eligible.independent_pair_list.len();
    let foreground_branch_count = config
        .foreground_leaves
        .map(|_| u16::try_from(eligible.eligible_nodes.len()).unwrap_or(u16::MAX));

    if total_pairs == 0 {
        let mut rep = empty_convergence_report(tree, gamma_alpha);
        rep.foreground_branch_count = foreground_branch_count;
        rep.rate_shift = rate_shift;
        return Ok(rep);
    }

    let pass_out =
        run_streaming_convergence_pass(tree, &resolved, &patterns, root_idx, &postorder, &eligible);

    // Assemble per-site DTOs + exact Satterthwaite p-values & BH-FDR
    let mut site_dtos = build_site_convergence_dtos(&patterns, &pass_out.pat_stats);
    let total_o_c: f64 = site_dtos.iter().map(|s| s.observed_convergence).sum();
    let total_e_c: f64 = site_dtos.iter().map(|s| s.expected_convergence).sum();
    let tested_site_count = u16::try_from(site_dtos.len()).unwrap_or(u16::MAX);

    site_dtos.sort_unstable_by(|a, b| {
        a.p_value
            .total_cmp(&b.p_value)
            .then_with(|| b.omega_c_aa.total_cmp(&a.omega_c_aa))
            .then_with(|| b.observed_convergence.total_cmp(&a.observed_convergence))
            .then_with(|| a.col_1based.cmp(&b.col_1based))
    });
    site_dtos.truncate(top_k);

    // Assemble per-branch-pair DTOs + exact Poisson p-values & full-|I| BH-FDR
    let pair_dtos = build_branch_pair_convergence_dtos(
        &BranchPairBuildCtx {
            tree,
            resolved: &resolved,
            patterns: &patterns,
            root_idx,
            postorder: &postorder,
            eligible: &eligible,
        },
        &pass_out.pair_o_c,
        pass_out.pair_e_c_direct,
        &pass_out.pair_top_pat,
        top_k,
    );

    Ok(ConvergenceReportDto {
        cluster_id: tree.cluster_id.get(),
        alignment_basis: tree.alignment_basis,
        algorithm: tree.algorithm,
        outgroup_rooted: tree.outgroup_rooted,
        newick_label_mode: tree.newick_label_mode,
        newick: tree.newick.clone(),
        gamma_alpha,
        empirical_freqs_used: tree.empirical_freqs_used,
        log_likelihood: tree.log_likelihood,
        ml_nni_fallback_reason: tree.ml_nni_fallback_reason,
        sampled_leaf_count: tree.sampled_leaf_count,
        tested_site_count,
        eligible_branch_pair_count: u32::try_from(total_pairs).unwrap_or(u32::MAX),
        foreground_branch_count,
        total_observed_convergence: total_o_c,
        total_expected_convergence: total_e_c,
        global_omega_c_aa: safe_omega_c_aa(total_o_c, total_e_c),
        top_convergent_sites: site_dtos,
        top_convergent_branch_pairs: pair_dtos,
        rate_shift,
    })
}

fn empty_convergence_report(tree: &PhylogeneticTree, gamma_alpha: f32) -> ConvergenceReportDto {
    ConvergenceReportDto {
        cluster_id: tree.cluster_id.get(),
        alignment_basis: tree.alignment_basis,
        algorithm: tree.algorithm,
        outgroup_rooted: tree.outgroup_rooted,
        newick_label_mode: tree.newick_label_mode,
        newick: tree.newick.clone(),
        gamma_alpha,
        empirical_freqs_used: tree.empirical_freqs_used,
        log_likelihood: tree.log_likelihood,
        ml_nni_fallback_reason: tree.ml_nni_fallback_reason,
        sampled_leaf_count: tree.sampled_leaf_count,
        tested_site_count: 0,
        eligible_branch_pair_count: 0,
        foreground_branch_count: None,
        total_observed_convergence: 0.0,
        total_expected_convergence: 0.0,
        global_omega_c_aa: 0.0,
        top_convergent_sites: Vec::new(),
        top_convergent_branch_pairs: Vec::new(),
        rate_shift: RateShiftReportDto::skipped(
            RateShiftStatus::SkippedInsufficientCladeSize,
            String::new(),
            String::new(),
            0,
            0,
        ),
    }
}

struct StreamingPassOutput {
    pat_stats: Vec<PatternConvergenceStats>,
    pair_o_c: Vec<f64>,
    pair_e_c_direct: Option<Vec<f64>>,
    pair_top_pat: Vec<Vec<(usize, f64)>>,
}

struct BranchPairBuildCtx<'a> {
    tree: &'a PhylogeneticTree,
    resolved: &'a ResolvedAsrRateModel,
    patterns: &'a UniqueSitePatterns,
    root_idx: usize,
    postorder: &'a [usize],
    eligible: &'a EligibleBranchGraph,
}

fn compute_pattern_site_moments(
    scratch: &mut StreamingPatternScratch,
    tree: &PhylogeneticTree,
    root_idx: usize,
    postorder: &[usize],
    active_branch: &[bool],
    w_k: &[f64; 4],
) -> (f64, f64, f64) {
    let (site_o_c, _) = scratch.linear_tree_pair_sum_and_var(
        tree,
        root_idx,
        postorder,
        active_branch,
        false,
        |s, u| s.s_arrival[u],
    );
    let mut e_c_by_k = [0.0_f64; 4];
    let mut v_within_by_k = [0.0_f64; 4];
    for cat in 0..4 {
        let (ek, var_extra) = scratch.linear_tree_pair_sum_and_var(
            tree,
            root_idx,
            postorder,
            active_branch,
            true,
            |s, u| s.mu_arrival[u][cat],
        );
        e_c_by_k[cat] = ek;
        v_within_by_k[cat] = ek + var_extra;
    }
    let site_e_c: f64 = w_k.iter().zip(&e_c_by_k).map(|(&w, &e)| w * e).sum();
    let mean_v_within: f64 = w_k.iter().zip(&v_within_by_k).map(|(&w, &v)| w * v).sum();
    let between_k_var: f64 = w_k
        .iter()
        .zip(&e_c_by_k)
        .map(|(&w, &e)| w * (e - site_e_c) * (e - site_e_c))
        .sum();
    let site_v_c = (mean_v_within + between_k_var).max(site_e_c);
    (site_o_c, site_e_c, site_v_c)
}

fn accumulate_inline_pair_ec(
    scratch: &StreamingPatternScratch,
    eligible: &EligibleBranchGraph,
    active_branch: &[bool],
    w_k: &[f64; 4],
    pat_weight: f64,
    ec_vec: &mut [f64],
) {
    for (pair_idx, &(a, b)) in eligible.independent_pair_list.iter().enumerate() {
        if !(active_branch[a] && active_branch[b]) {
            continue;
        }
        let mut ec_pat = 0.0_f64;
        for (cat, &wk) in w_k.iter().enumerate() {
            let ma = &scratch.mu_arrival[a][cat];
            let mb = &scratch.mu_arrival[b][cat];
            let mut dot = 0.0_f64;
            for s in 0..20 {
                dot += ma[s] * mb[s];
            }
            ec_pat += wk * dot;
        }
        ec_vec[pair_idx] += pat_weight * ec_pat;
    }
}

/// First streaming pass over all `U` unique site patterns (`<= 164 KiB` scratch):
/// computes exact linear-time site `(O_C, E_C, V_C)`, sparse pair `O_C`, and (when `|I| <= 4,096`)
/// exact pair `E_C` in the same pass.
fn run_streaming_convergence_pass(
    tree: &PhylogeneticTree,
    resolved: &ResolvedAsrRateModel,
    patterns: &UniqueSitePatterns,
    root_idx: usize,
    postorder: &[usize],
    eligible: &EligibleBranchGraph,
) -> StreamingPassOutput {
    let pi = resolved.stationary_probs_f64();
    let n = tree.nodes.len();
    let leaf_count = tree.sampled_leaf_count as usize;
    let total_pairs = eligible.independent_pair_list.len();
    let inline_pair_ec = total_pairs <= MAX_PAIR_EXACT_EC;

    let mut scratch = StreamingPatternScratch::new(tree, resolved);
    let mut active_branch = vec![false; n];
    let mut pat_stats = Vec::with_capacity(patterns.pattern_count);
    let mut pair_o_c = vec![0.0_f64; total_pairs];
    let mut pair_e_c = inline_pair_ec.then(|| vec![0.0_f64; total_pairs]);
    let mut pair_top_pat: Vec<Vec<(usize, f64)>> = vec![Vec::new(); total_pairs];
    let mut active_joints: Vec<(usize, [[f64; 20]; 20])> = Vec::new();

    for pat in 0..patterns.pattern_count {
        let pat_states = &patterns.states[pat * leaf_count..(pat + 1) * leaf_count];
        let pat_weight = patterns.weights[pat];
        let w_k = scratch.evaluate_pattern_all_nodes(tree, root_idx, postorder, pat_states, &pi);

        active_branch.fill(false);
        active_joints.clear();

        for &u in &eligible.eligible_nodes {
            let Some(p_id) = tree.nodes[u].parent else {
                continue;
            };
            let p = p_id.as_usize();
            if !(scratch.present_node[p] && scratch.present_node[u]) {
                continue;
            }
            active_branch[u] = true;
            for cat in 0..4 {
                scratch.mu_arrival[u][cat] = scratch.compute_parent_conditioned_mu(p, u, cat);
            }
            let joint = scratch.exact_branch_joint_posterior(tree, u);
            let mut s_vec = [0.0_f64; 20];
            let mut s_sum = 0.0_f64;
            for (a, row) in joint.iter().enumerate() {
                for (b, &p_ab) in row.iter().enumerate() {
                    if a != b {
                        s_vec[b] += p_ab;
                        s_sum += p_ab;
                    }
                }
            }
            scratch.s_arrival[u] = s_vec;
            if s_sum > 1e-4 {
                active_joints.push((u, joint));
            }
        }

        let (site_o_c, site_e_c, site_v_c) = compute_pattern_site_moments(
            &mut scratch,
            tree,
            root_idx,
            postorder,
            &active_branch,
            &w_k,
        );
        let (concordant_o_c, top_transitions) = accumulate_sparse_pair_convergence(
            pat,
            pat_weight,
            &active_joints,
            &scratch.s_arrival,
            eligible,
            &mut pair_o_c,
            &mut pair_top_pat,
        );

        if let Some(ref mut ec_vec) = pair_e_c {
            accumulate_inline_pair_ec(&scratch, eligible, &active_branch, &w_k, pat_weight, ec_vec);
        }

        pat_stats.push(PatternConvergenceStats {
            o_c: site_o_c,
            e_c: site_e_c,
            null_variance: site_v_c,
            concordant_o_c,
            discordant_o_c: (site_o_c - concordant_o_c).max(0.0),
            top_transitions,
        });
    }

    StreamingPassOutput {
        pat_stats,
        pair_o_c,
        pair_e_c_direct: pair_e_c,
        pair_top_pat,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Posterior convergence weights fit cleanly in f32"
)]
fn accumulate_sparse_pair_convergence(
    pat: usize,
    pat_weight: f64,
    active_joints: &[(usize, [[f64; 20]; 20])],
    s_arrival: &[[f64; 20]],
    eligible: &EligibleBranchGraph,
    pair_o_c: &mut [f64],
    pair_top_pat: &mut [Vec<(usize, f64)>],
) -> (f64, Vec<ConvergentTransitionSummaryDto>) {
    let mut concordant_o_c = 0.0_f64;
    let mut trans_weights = [[0.0_f64; 20]; 20];
    let mut trans_counts = [[0_u32; 20]; 20];

    for i in 0..active_joints.len() {
        let (u, ref ju) = active_joints[i];
        let su = &s_arrival[u];
        for (v, jv) in active_joints.iter().skip(i + 1) {
            let key = if u <= *v { (u, *v) } else { (*v, u) };
            let Some(&pair_idx) = eligible.pair_index_lookup.get(&key) else {
                continue;
            };
            let sv = &s_arrival[*v];
            let mut oc_uv = 0.0_f64;
            for b in 0..20 {
                oc_uv += su[b] * sv[b];
            }
            if oc_uv > 1e-9 {
                pair_o_c[pair_idx] += pat_weight * oc_uv;
                record_pair_top_pattern(&mut pair_top_pat[pair_idx], pat, oc_uv);
            }
            for a in 0..20 {
                for b in 0..20 {
                    if a != b {
                        let w = ju[a][b] * jv[a][b];
                        if w > 1e-6 {
                            concordant_o_c += w;
                            trans_weights[a][b] += w;
                            trans_counts[a][b] = trans_counts[a][b].saturating_add(1);
                        }
                    }
                }
            }
        }
    }

    let mut ranked: Vec<(usize, usize, f64, u32)> = Vec::new();
    for a in 0..20 {
        for b in 0..20 {
            if a != b && trans_weights[a][b] > 1e-3 {
                ranked.push((a, b, trans_weights[a][b], trans_counts[a][b]));
            }
        }
    }
    ranked.sort_unstable_by(|x, y| {
        y.2.total_cmp(&x.2)
            .then_with(|| x.0.cmp(&y.0))
            .then_with(|| x.1.cmp(&y.1))
    });
    ranked.truncate(3);
    let top_transitions = ranked
        .into_iter()
        .map(|(a, b, w, cnt)| ConvergentTransitionSummaryDto {
            anc_aa: Residue::ALL[a].to_char(),
            der_aa: Residue::ALL[b].to_char(),
            posterior_weight: w as f32,
            branch_pair_count: cnt,
        })
        .collect();
    (concordant_o_c, top_transitions)
}

fn record_pair_top_pattern(slot: &mut Vec<(usize, f64)>, pat: usize, oc: f64) {
    if slot.len() < 5 {
        slot.push((pat, oc));
        slot.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    } else if let Some(last) = slot.last_mut()
        && oc > last.1
    {
        *last = (pat, oc);
        slot.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }
}

fn build_site_convergence_dtos(
    patterns: &UniqueSitePatterns,
    pat_stats: &[PatternConvergenceStats],
) -> Vec<ConvergentSiteDto> {
    let mut sites = Vec::new();
    let mut p_vals = Vec::new();
    let mut tie_keys = Vec::new();

    for (col0, pat_opt) in patterns.col_to_pattern.iter().enumerate() {
        let Some(pat_idx) = *pat_opt else {
            continue;
        };
        let st = &pat_stats[pat_idx];
        let col_1based = u16::try_from(col0 + 1).unwrap_or(u16::MAX);
        let p_value = satterthwaite_scaled_poisson_p(st.o_c, st.e_c, st.null_variance);
        p_vals.push(p_value);
        tie_keys.push(u64::from(col_1based));
        sites.push(ConvergentSiteDto {
            col_1based,
            observed_convergence: st.o_c,
            expected_convergence: st.e_c,
            null_variance: st.null_variance,
            omega_c_aa: safe_omega_c_aa(st.o_c, st.e_c),
            p_value,
            q_value: 1.0,
            concordant_o_c: st.concordant_o_c,
            discordant_o_c: st.discordant_o_c,
            top_transitions: st.top_transitions.clone(),
        });
    }

    let q_vals = apply_bh_fdr_with_total(&p_vals, &tie_keys, sites.len());
    for (site, q) in sites.iter_mut().zip(q_vals) {
        site.q_value = q;
    }
    sites
}

fn build_branch_pair_convergence_dtos(
    ctx: &BranchPairBuildCtx<'_>,
    pair_o_c: &[f64],
    pair_e_c_direct: Option<Vec<f64>>,
    pair_top_pat: &[Vec<(usize, f64)>],
    top_k: usize,
) -> Vec<ConvergentBranchPairDto> {
    let total_pairs = ctx.eligible.independent_pair_list.len();
    let mut candidate_indices: Vec<usize> =
        (0..total_pairs).filter(|&i| pair_o_c[i] > 1e-6).collect();
    if candidate_indices.is_empty() {
        return Vec::new();
    }
    candidate_indices.sort_unstable_by(|&a, &b| {
        pair_o_c[b].total_cmp(&pair_o_c[a]).then_with(|| {
            ctx.eligible.independent_pair_list[a].cmp(&ctx.eligible.independent_pair_list[b])
        })
    });
    candidate_indices.truncate(MAX_PAIR_EXACT_EC);

    let cand_e_c: Vec<f64> = match pair_e_c_direct {
        Some(ec_all) => candidate_indices.iter().map(|&idx| ec_all[idx]).collect(),
        None => compute_candidate_pairs_exact_ec(ctx, &candidate_indices),
    };

    // Map each pattern to its first 1-based column for compact top-site reporting.
    let mut pat_first_col = vec![0_u16; ctx.patterns.pattern_count];
    for (col0, pat_opt) in ctx.patterns.col_to_pattern.iter().enumerate() {
        if let Some(p) = *pat_opt
            && pat_first_col[p] == 0
        {
            pat_first_col[p] = u16::try_from(col0 + 1).unwrap_or(u16::MAX);
        }
    }

    let mut p_vals = Vec::with_capacity(candidate_indices.len());
    let mut tie_keys = Vec::with_capacity(candidate_indices.len());
    for (&pair_idx, &ec) in candidate_indices.iter().zip(&cand_e_c) {
        let (a, b) = ctx.eligible.independent_pair_list[pair_idx];
        p_vals.push(poisson_upper_tail_p(pair_o_c[pair_idx], ec));
        tie_keys.push(((a as u64) << 16) | (b as u64));
    }
    let q_vals = apply_bh_fdr_with_total(&p_vals, &tie_keys, total_pairs);

    let mut dtos: Vec<ConvergentBranchPairDto> = candidate_indices
        .iter()
        .enumerate()
        .map(|(rank, &pair_idx)| {
            let (a, b) = ctx.eligible.independent_pair_list[pair_idx];
            let oc = pair_o_c[pair_idx];
            let ec = cand_e_c[rank];
            let top_cols = pair_top_pat[pair_idx]
                .iter()
                .filter_map(|&(pat, _)| {
                    let c = pat_first_col[pat];
                    (c > 0).then_some(c)
                })
                .collect();
            ConvergentBranchPairDto {
                branch_a_node_id: u16::try_from(a).unwrap_or(u16::MAX),
                branch_b_node_id: u16::try_from(b).unwrap_or(u16::MAX),
                branch_a_label: format_branch_label(ctx.tree, a),
                branch_b_label: format_branch_label(ctx.tree, b),
                branch_a_length: ctx.tree.nodes[a].branch_length,
                branch_b_length: ctx.tree.nodes[b].branch_length,
                observed_convergence: oc,
                expected_convergence: ec,
                omega_c_aa: safe_omega_c_aa(oc, ec),
                p_value: p_vals[rank],
                q_value: q_vals[rank],
                top_site_cols_1based: top_cols,
            }
        })
        .collect();

    dtos.sort_unstable_by(|x, y| {
        x.p_value
            .total_cmp(&y.p_value)
            .then_with(|| y.observed_convergence.total_cmp(&x.observed_convergence))
            .then_with(|| x.branch_a_node_id.cmp(&y.branch_a_node_id))
            .then_with(|| x.branch_b_node_id.cmp(&y.branch_b_node_id))
    });
    dtos.truncate(top_k);
    dtos
}

fn compute_candidate_pairs_exact_ec(
    ctx: &BranchPairBuildCtx<'_>,
    candidate_indices: &[usize],
) -> Vec<f64> {
    let pi = ctx.resolved.stationary_probs_f64();
    let leaf_count = ctx.tree.sampled_leaf_count as usize;
    let n = ctx.tree.nodes.len();
    let mut scratch = StreamingPatternScratch::new(ctx.tree, ctx.resolved);
    let mut active_branch = vec![false; n];
    let mut out = vec![0.0_f64; candidate_indices.len()];

    let mut needed_branches = vec![false; n];
    for &pidx in candidate_indices {
        let (a, b) = ctx.eligible.independent_pair_list[pidx];
        needed_branches[a] = true;
        needed_branches[b] = true;
    }

    for pat in 0..ctx.patterns.pattern_count {
        let pat_states = &ctx.patterns.states[pat * leaf_count..(pat + 1) * leaf_count];
        let pat_weight = ctx.patterns.weights[pat];
        let w_k = scratch.evaluate_pattern_all_nodes(
            ctx.tree,
            ctx.root_idx,
            ctx.postorder,
            pat_states,
            &pi,
        );
        active_branch.fill(false);

        for u in 0..n {
            if !needed_branches[u] {
                continue;
            }
            let Some(p_id) = ctx.tree.nodes[u].parent else {
                continue;
            };
            let p = p_id.as_usize();
            if !(scratch.present_node[p] && scratch.present_node[u]) {
                continue;
            }
            active_branch[u] = true;
            for cat in 0..4 {
                scratch.mu_arrival[u][cat] = scratch.compute_parent_conditioned_mu(p, u, cat);
            }
        }

        for (slot, &pidx) in out.iter_mut().zip(candidate_indices) {
            let (a, b) = ctx.eligible.independent_pair_list[pidx];
            if !(active_branch[a] && active_branch[b]) {
                continue;
            }
            let mut ec_pat = 0.0_f64;
            for (cat, &wk) in w_k.iter().enumerate() {
                let ma = &scratch.mu_arrival[a][cat];
                let mb = &scratch.mu_arrival[b][cat];
                let mut dot = 0.0_f64;
                for s in 0..20 {
                    dot += ma[s] * mb[s];
                }
                ec_pat += wk * dot;
            }
            *slot += pat_weight * ec_pat;
        }
    }
    out
}

// =================================================================================================
// DIVERGE v4 (Gu 2001, 2006, 2025) Site-Specific Type I & Type II Rate-Shift Scanner
// =================================================================================================

/// Gu (2006) canonical 4-group amino acid physicochemical partition in `Residue` alphabetical order
/// (`A C D E F G H I K L M N P Q R S T V W Y`):
/// - `0`: Charge+ (`H, K, R`)
/// - `1`: Charge- (`D, E`)
/// - `2`: Hydrophilic (`C, G, N, P, Q, S, T`)
/// - `3`: Hydrophobic (`A, F, I, L, M, V, W, Y`)
const GU2006_PHYSICOCHEMICAL_GROUP: [u8; 20] = [
    3, // A: Hydrophobic
    2, // C: Hydrophilic
    1, // D: Charge-
    1, // E: Charge-
    3, // F: Hydrophobic
    2, // G: Hydrophilic
    0, // H: Charge+
    3, // I: Hydrophobic
    0, // K: Charge+
    3, // L: Hydrophobic
    3, // M: Hydrophobic
    2, // N: Hydrophilic
    2, // P: Hydrophilic
    2, // Q: Hydrophilic
    0, // R: Charge+
    2, // S: Hydrophilic
    2, // T: Hydrophilic
    3, // V: Hydrophobic
    3, // W: Hydrophobic
    3, // Y: Hydrophobic
];

struct CladeSubtreeInfo {
    root_idx: usize,
    label: String,
    leaves: Vec<usize>,
    postorder: Vec<usize>,
    total_branch_len: f64,
}

fn collect_clade_subtree_info(
    tree: &PhylogeneticTree,
    sub_root: usize,
    custom_label: Option<&str>,
) -> CladeSubtreeInfo {
    let postorder = collect_postorder(tree, sub_root);
    let leaf_count = tree.sampled_leaf_count as usize;
    let mut leaves = Vec::new();
    let mut total_bl = 0.0_f64;
    for &u in &postorder {
        if u < leaf_count {
            leaves.push(u);
        }
        if u != sub_root && tree.nodes[u].branch_length.is_finite() {
            total_bl += f64::from(tree.nodes[u].branch_length.max(0.0));
        }
    }
    let label = custom_label
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| format_branch_label(tree, sub_root), str::to_owned);
    CladeSubtreeInfo {
        root_idx: sub_root,
        label,
        leaves,
        postorder,
        total_branch_len: total_bl,
    }
}

/// Finds the unique subtree root whose descendant leaf set equals `target_mask` (`None` if non-monophyletic).
fn find_monophyletic_subtree_root(
    tree: &PhylogeneticTree,
    root_idx: usize,
    target_mask: &[bool],
) -> Option<usize> {
    let leaf_count = tree.sampled_leaf_count as usize;
    let target_total: usize = (0..leaf_count)
        .filter(|&i| target_mask.get(i).copied().unwrap_or(false))
        .count();
    if target_total == 0 {
        return None;
    }
    let postorder = collect_postorder(tree, root_idx);
    let mut match_cnt = vec![0usize; tree.nodes.len()];
    let mut total_cnt = vec![0usize; tree.nodes.len()];
    for &u in &postorder {
        if u < leaf_count {
            total_cnt[u] = 1;
            match_cnt[u] = usize::from(target_mask.get(u).copied().unwrap_or(false));
        } else {
            let lc = tree.nodes[u].left_child.map(TreeNodeId::as_usize);
            let rc = tree.nodes[u].right_child.map(TreeNodeId::as_usize);
            total_cnt[u] = lc.map_or(0, |l| total_cnt[l]) + rc.map_or(0, |r| total_cnt[r]);
            match_cnt[u] = lc.map_or(0, |l| match_cnt[l]) + rc.map_or(0, |r| match_cnt[r]);
        }
        if match_cnt[u] == target_total && total_cnt[u] == target_total {
            return Some(u);
        }
    }
    None
}

fn resolve_diverge_clade_pair(
    tree: &PhylogeneticTree,
    root_idx: usize,
    config: &ConvergenceScanConfig<'_>,
) -> Result<(CladeSubtreeInfo, CladeSubtreeInfo), Box<RateShiftReportDto>> {
    if let (Some(fg), Some(bg)) = (config.foreground_leaves, config.background_leaves) {
        let fg_root = find_monophyletic_subtree_root(tree, root_idx, fg);
        let bg_root = find_monophyletic_subtree_root(tree, root_idx, bg);
        let (Some(ra), Some(rb)) = (fg_root, bg_root) else {
            let fg_n = u16::try_from(fg.iter().filter(|&&b| b).count()).unwrap_or(u16::MAX);
            let bg_n = u16::try_from(bg.iter().filter(|&&b| b).count()).unwrap_or(u16::MAX);
            return Err(Box::new(RateShiftReportDto::skipped(
                RateShiftStatus::SkippedNoCladePartition,
                config.foreground_label.unwrap_or("foreground").to_owned(),
                config.background_label.unwrap_or("background").to_owned(),
                fg_n,
                bg_n,
            )));
        };
        let ca = collect_clade_subtree_info(tree, ra, config.foreground_label);
        let cb = collect_clade_subtree_info(tree, rb, config.background_label);
        return Ok((ca, cb));
    }

    // Default bipartition: descend past the outgroup root split to the ingroup root when outgroup-rooted!
    let split_root = if tree.outgroup_rooted
        && let Some(og_child) = tree.outgroup_root_child
    {
        let og_idx = og_child.as_usize();
        match (
            tree.nodes[root_idx].left_child,
            tree.nodes[root_idx].right_child,
        ) {
            (Some(l), Some(r)) if l.as_usize() == og_idx => r.as_usize(),
            (Some(l), Some(r)) if r.as_usize() == og_idx => l.as_usize(),
            _ => root_idx,
        }
    } else {
        root_idx
    };

    let (Some(lc), Some(rc)) = (
        tree.nodes[split_root].left_child,
        tree.nodes[split_root].right_child,
    ) else {
        return Err(Box::new(RateShiftReportDto::skipped(
            RateShiftStatus::SkippedInsufficientCladeSize,
            String::new(),
            String::new(),
            0,
            0,
        )));
    };
    let ca = collect_clade_subtree_info(tree, lc.as_usize(), None);
    let cb = collect_clade_subtree_info(tree, rc.as_usize(), None);
    Ok((ca, cb))
}

/// Per-site clade Felsenstein summary needed for Gu (2001) Type I and Gu (2006) Type II.
struct CladeSiteEval {
    log_liks: [f64; 4],
    cat_post: [f64; 4],
    mean_rate: f64,
    root_aa_post: [f64; 20],
    non_gap_frac: f64,
    non_gap_count: usize,
}

/// Shared read-only context for per-clade Felsenstein site likelihood evaluations.
struct CladeSiteEvalCtx<'a> {
    tree: &'a PhylogeneticTree,
    trans_pt: &'a [[[f64; 20]; 20]],
    pi: [f64; 20],
    rates: [f64; 4],
}

/// Reusable scratch buffers for per-clade upward Felsenstein pruning.
struct CladeSiteScratch {
    up_buf: Vec<[f64; 20]>,
    scale_buf: Vec<f64>,
}

/// Site-level clade likelihood record retained for Gu (2001) Type I MLE & Type II scoring.
struct SiteLikRecord {
    col_1based: u16,
    log_p0: f64,
    log_p1: f64,
    eval_a: CladeSiteEval,
    eval_b: CladeSiteEval,
}

fn run_clade_upward_for_site(
    ctx: &CladeSiteEvalCtx<'_>,
    clade: &CladeSubtreeInfo,
    col: usize,
    scratch: &mut CladeSiteScratch,
) -> ([f64; 4], [[f64; 20]; 4]) {
    let ref_len = ctx.tree.centroid_len as usize;
    let leaf_count = ctx.tree.sampled_leaf_count as usize;
    let mut log_liks = [f64::NEG_INFINITY; 4];
    let mut root_vecs = [[0.0_f64; 20]; 4];

    for cat in 0..4 {
        for &u in &clade.postorder {
            if u < leaf_count {
                let byte = ctx.tree.leaf_projection_slab[u * ref_len + col];
                if byte == CENTROID_GAP_BYTE {
                    scratch.up_buf[u].fill(1.0);
                } else if let Some(res) = Residue::from_u8(byte)
                    && res.as_u8() < 20
                {
                    scratch.up_buf[u].fill(0.0);
                    scratch.up_buf[u][usize::from(res.as_u8())] = 1.0;
                } else {
                    scratch.up_buf[u].fill(0.05);
                }
                scratch.scale_buf[u] = 0.0;
            } else {
                let lc = ctx.tree.nodes[u].left_child.map(TreeNodeId::as_usize);
                let rc = ctx.tree.nodes[u].right_child.map(TreeNodeId::as_usize);
                let l_msg = lc.map_or([1.0_f64; 20], |l| {
                    mat_t_vec(&ctx.trans_pt[l * 4 + cat], &scratch.up_buf[l])
                });
                let r_msg = rc.map_or([1.0_f64; 20], |r| {
                    mat_t_vec(&ctx.trans_pt[r * 4 + cat], &scratch.up_buf[r])
                });
                for i in 0..20 {
                    scratch.up_buf[u][i] = l_msg[i] * r_msg[i];
                }
                let ls = normalize_vec20(&mut scratch.up_buf[u]);
                scratch.scale_buf[u] = lc.map_or(0.0, |l| scratch.scale_buf[l])
                    + rc.map_or(0.0, |r| scratch.scale_buf[r])
                    + ls;
            }
        }
        let r_u = scratch.up_buf[clade.root_idx];
        root_vecs[cat] = r_u;
        let sum: f64 = ctx.pi.iter().zip(&r_u).map(|(&p, &v)| p * v).sum();
        if sum > 0.0 && sum.is_finite() {
            log_liks[cat] = scratch.scale_buf[clade.root_idx] + sum.ln();
        }
    }
    (log_liks, root_vecs)
}

fn evaluate_clade_site_likelihoods(
    ctx: &CladeSiteEvalCtx<'_>,
    clade: &CladeSubtreeInfo,
    col: usize,
    scratch: &mut CladeSiteScratch,
) -> CladeSiteEval {
    let ref_len = ctx.tree.centroid_len as usize;
    let mut non_gap_count = 0usize;
    for &leaf in &clade.leaves {
        let byte = ctx.tree.leaf_projection_slab[leaf * ref_len + col];
        if byte != CENTROID_GAP_BYTE && Residue::from_u8(byte).is_some_and(|r| r.as_u8() < 20) {
            non_gap_count += 1;
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "clade leaf counts <= 128 fit exactly in f64"
    )]
    let non_gap_frac = (non_gap_count as f64) / (clade.leaves.len().max(1) as f64);

    let (log_liks, root_vecs) = run_clade_upward_for_site(ctx, clade, col, scratch);
    let max_ll = log_liks.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut cat_post = [0.25_f64; 4];
    let mut root_aa_post = ctx.pi;
    if max_ll.is_finite() {
        let mut w_sum = 0.0_f64;
        for (dst, &ll) in cat_post.iter_mut().zip(&log_liks) {
            let v = if ll.is_finite() {
                (ll - max_ll).exp()
            } else {
                0.0
            };
            *dst = v;
            w_sum += v;
        }
        if w_sum > 0.0 {
            for slot in &mut cat_post {
                *slot /= w_sum;
            }
        }
        let mut aa_acc = [0.0_f64; 20];
        let mut aa_sum = 0.0_f64;
        for (cat, &ll) in log_liks.iter().enumerate() {
            if !ll.is_finite() {
                continue;
            }
            let mut cat_aa = [0.0_f64; 20];
            let mut cs = 0.0_f64;
            for a in 0..20 {
                let v = ctx.pi[a] * root_vecs[cat][a];
                cat_aa[a] = v;
                cs += v;
            }
            if cs > 0.0 {
                let scale = cat_post[cat] / cs;
                for a in 0..20 {
                    let contrib = cat_aa[a] * scale;
                    aa_acc[a] += contrib;
                    aa_sum += contrib;
                }
            }
        }
        if aa_sum > 0.0 {
            for a in 0..20 {
                root_aa_post[a] = aa_acc[a] / aa_sum;
            }
        }
    }
    let mean_rate: f64 = cat_post.iter().zip(&ctx.rates).map(|(&w, &r)| w * r).sum();
    CladeSiteEval {
        log_liks,
        cat_post,
        mean_rate,
        root_aa_post,
        non_gap_frac,
        non_gap_count,
    }
}

#[inline]
fn mat_t_vec(pt: &[[f64; 20]; 20], vec: &[f64; 20]) -> [f64; 20] {
    let mut out = [0.0_f64; 20];
    for (&v, col) in vec.iter().zip(pt) {
        for (slot, &pv) in out.iter_mut().zip(col) {
            *slot += pv * v;
        }
    }
    out
}

fn build_clade_trans_matrices(
    tree: &PhylogeneticTree,
    resolved: &ResolvedAsrRateModel,
    rates: &[f64; 4],
) -> Vec<[[f64; 20]; 20]> {
    let n = tree.nodes.len();
    let mut trans_pt = vec![[[0.0_f64; 20]; 20]; n * 4];
    for (u, node) in tree.nodes.iter().enumerate() {
        let bl = if node.branch_length.is_finite() {
            f64::from(node.branch_length).clamp(0.0, 10.0)
        } else {
            0.05
        };
        for (cat, &rate) in rates.iter().enumerate() {
            let p = resolved.transition_matrix_f64(bl * rate);
            for (r, row) in p.iter().enumerate() {
                for (c, &val) in row.iter().enumerate() {
                    trans_pt[u * 4 + cat][c][r] = val;
                }
            }
        }
    }
    trans_pt
}

fn collect_diverge_eligible_sites(
    ctx: &CladeSiteEvalCtx<'_>,
    clade_a: &CladeSubtreeInfo,
    clade_b: &CladeSubtreeInfo,
) -> Vec<SiteLikRecord> {
    let n = ctx.tree.nodes.len();
    let ref_len = ctx.tree.centroid_len as usize;
    let mut scratch = CladeSiteScratch {
        up_buf: vec![[0.0_f64; 20]; n],
        scale_buf: vec![0.0_f64; n],
    };
    // Mandatory Type I site-eligibility gate: BOTH clades must have >= 2 non-gap canonical leaves
    // AND >= 0.50 canonical occupancy (`INV-E63-DIVERGE-RATESHIFT-6`).
    let mut eligible_sites = Vec::with_capacity(ref_len);
    for col in 0..ref_len {
        let eval_a = evaluate_clade_site_likelihoods(ctx, clade_a, col, &mut scratch);
        if eval_a.non_gap_count < 2 || eval_a.non_gap_frac < 0.50 {
            continue;
        }
        let eval_b = evaluate_clade_site_likelihoods(ctx, clade_b, col, &mut scratch);
        if eval_b.non_gap_count < 2 || eval_b.non_gap_frac < 0.50 {
            continue;
        }
        let log_p0 = log_mean_diag_product(&eval_a.log_liks, &eval_b.log_liks);
        let log_p1 = log_mean_4(&eval_a.log_liks) + log_mean_4(&eval_b.log_liks);
        if !(log_p0.is_finite() && log_p1.is_finite()) {
            continue;
        }
        eligible_sites.push(SiteLikRecord {
            col_1based: u16::try_from(col + 1).unwrap_or(u16::MAX),
            log_p0,
            log_p1,
            eval_a,
            eval_b,
        });
    }
    eligible_sites
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Posteriors and relative rates fit cleanly in f32"
)]
fn build_diverge_site_dtos(
    eligible_sites: &[SiteLikRecord],
    rates: &[f64; 4],
    best_theta: f64,
    top_k: usize,
) -> (Vec<RateShiftSiteDto>, u16) {
    let mut significant_count = 0_u16;
    let mut site_dtos = Vec::with_capacity(eligible_sites.len());
    for rec in eligible_sites {
        let m = rec.log_p0.max(rec.log_p1);
        let num = best_theta * (rec.log_p1 - m).exp();
        let den = (1.0 - best_theta) * (rec.log_p0 - m).exp() + num;
        let q_type1 = if den > 0.0 {
            (num / den).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if q_type1 >= 0.80 {
            significant_count = significant_count.saturating_add(1);
        }
        let (modal_a_idx, modal_a_p) = argmax_aa(&rec.eval_a.root_aa_post);
        let (modal_b_idx, modal_b_p) = argmax_aa(&rec.eval_b.root_aa_post);
        let slow_a: f64 = rec
            .eval_a
            .cat_post
            .iter()
            .zip(rates)
            .filter(|(_, r)| **r <= 1.0)
            .map(|(&w, _)| w)
            .sum();
        let slow_b: f64 = rec
            .eval_b
            .cat_post
            .iter()
            .zip(rates)
            .filter(|(_, r)| **r <= 1.0)
            .map(|(&w, _)| w)
            .sum();
        let mut radical_prob = 0.0_f64;
        for a1 in 0..20 {
            let p1 = rec.eval_a.root_aa_post[a1];
            let g1 = GU2006_PHYSICOCHEMICAL_GROUP[a1];
            for a2 in 0..20 {
                if g1 != GU2006_PHYSICOCHEMICAL_GROUP[a2] {
                    radical_prob += p1 * rec.eval_b.root_aa_post[a2];
                }
            }
        }
        let type2_posterior = (slow_a * slow_b * radical_prob).clamp(0.0, 1.0);
        let is_type2_radical_shift = modal_a_p >= 0.80
            && modal_b_p >= 0.80
            && rec.eval_a.non_gap_frac >= 0.70
            && rec.eval_b.non_gap_frac >= 0.70
            && rec.eval_a.mean_rate <= 1.0
            && rec.eval_b.mean_rate <= 1.0
            && GU2006_PHYSICOCHEMICAL_GROUP[modal_a_idx]
                != GU2006_PHYSICOCHEMICAL_GROUP[modal_b_idx]
            && type2_posterior >= 0.50;

        let ratio = (rec.eval_a.mean_rate.max(1e-6) / rec.eval_b.mean_rate.max(1e-6)).log2();
        site_dtos.push(RateShiftSiteDto {
            col_1based: rec.col_1based,
            type1_posterior_q: q_type1 as f32,
            clade_a_rate: rec.eval_a.mean_rate as f32,
            clade_b_rate: rec.eval_b.mean_rate as f32,
            log2_rate_ratio: ratio as f32,
            clade_a_modal_aa: Some(Residue::ALL[modal_a_idx].to_char()),
            clade_b_modal_aa: Some(Residue::ALL[modal_b_idx].to_char()),
            is_type2_radical_shift,
            type2_posterior: type2_posterior as f32,
        });
    }

    site_dtos.sort_unstable_by(|a, b| {
        b.type1_posterior_q
            .total_cmp(&a.type1_posterior_q)
            .then_with(|| b.type2_posterior.total_cmp(&a.type2_posterior))
            .then_with(|| a.col_1based.cmp(&b.col_1based))
    });
    site_dtos.truncate(top_k);
    (site_dtos, significant_count)
}

/// Evaluates Gu (2001, 2006) / `DIVERGE v4` Type I & Type II functional divergence over two clades.
#[expect(
    clippy::cast_possible_truncation,
    reason = "theta_I in [0, 1) fits cleanly in f32"
)]
fn compute_diverge_v4_rate_shifts(
    tree: &PhylogeneticTree,
    resolved: &ResolvedAsrRateModel,
    root_idx: usize,
    config: &ConvergenceScanConfig<'_>,
    top_k: usize,
) -> RateShiftReportDto {
    let (clade_a, clade_b) = match resolve_diverge_clade_pair(tree, root_idx, config) {
        Ok(pair) => pair,
        Err(skipped) => return *skipped,
    };
    let n_a = u16::try_from(clade_a.leaves.len()).unwrap_or(u16::MAX);
    let n_b = u16::try_from(clade_b.leaves.len()).unwrap_or(u16::MAX);
    if clade_a.leaves.len() < 3 || clade_b.leaves.len() < 3 {
        return RateShiftReportDto::skipped(
            RateShiftStatus::SkippedInsufficientCladeSize,
            clade_a.label,
            clade_b.label,
            n_a,
            n_b,
        );
    }
    if clade_a.total_branch_len < 0.01 || clade_b.total_branch_len < 0.01 {
        return RateShiftReportDto::skipped(
            RateShiftStatus::SkippedDegenerateBranchLengths,
            clade_a.label,
            clade_b.label,
            n_a,
            n_b,
        );
    }

    let rates = resolved.gamma4_rates_f64();
    let trans_pt = build_clade_trans_matrices(tree, resolved, &rates);
    let ctx = CladeSiteEvalCtx {
        tree,
        trans_pt: &trans_pt,
        pi: resolved.stationary_probs_f64(),
        rates,
    };
    let eligible_sites = collect_diverge_eligible_sites(&ctx, &clade_a, &clade_b);
    if eligible_sites.is_empty() {
        return RateShiftReportDto::skipped(
            RateShiftStatus::SkippedInsufficientInformativeSites,
            clade_a.label,
            clade_b.label,
            n_a,
            n_b,
        );
    }

    let eval_ll = |theta: f64| -> f64 {
        let t = theta.clamp(0.0, 0.999);
        let one_minus_t = 1.0 - t;
        let mut total = 0.0_f64;
        for rec in &eligible_sites {
            let m = rec.log_p0.max(rec.log_p1);
            let mix = one_minus_t * (rec.log_p0 - m).exp() + t * (rec.log_p1 - m).exp();
            total += m + mix.max(1e-300).ln();
        }
        total
    };

    let ll_0 = eval_ll(0.0);
    let (mut best_theta, mut best_ll) = brent_maximize_1d(0.0, 0.999, 1e-4, 32, eval_ll);
    if ll_0 >= best_ll {
        best_theta = 0.0;
        best_ll = ll_0;
    }
    let lrt_stat = (2.0 * (best_ll - ll_0)).max(0.0);
    // Self & Liang (1987) 50:50 boundary-mixture p-value for H0: theta_I = 0 on boundary of [0, 1).
    let lrt_p_value = if lrt_stat > 1e-12 {
        (0.5 * regularized_gamma_q(0.5, 0.5 * lrt_stat)).clamp(0.0, 1.0)
    } else {
        1.0
    };

    let (site_dtos, significant_count) =
        build_diverge_site_dtos(&eligible_sites, &rates, best_theta, top_k);

    RateShiftReportDto {
        status: RateShiftStatus::Computed,
        clade_a_label: clade_a.label,
        clade_b_label: clade_b.label,
        clade_a_leaf_count: n_a,
        clade_b_leaf_count: n_b,
        theta_i_mle: Some(best_theta as f32),
        theta_i_lrt_stat: Some(lrt_stat),
        theta_i_p_value: Some(lrt_p_value),
        tested_site_count: u16::try_from(eligible_sites.len()).unwrap_or(u16::MAX),
        significant_site_count: significant_count,
        top_rate_shift_sites: site_dtos,
    }
}

#[inline]
fn log_mean_4(vals: &[f64; 4]) -> f64 {
    let m = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return f64::NEG_INFINITY;
    }
    let sum: f64 = vals
        .iter()
        .map(|&v| if v.is_finite() { (v - m).exp() } else { 0.0 })
        .sum();
    m - 4.0_f64.ln() + sum.max(1e-300).ln()
}

#[inline]
fn log_mean_diag_product(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let sums = [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    log_mean_4(&sums)
}

#[inline]
fn argmax_aa(probs: &[f64; 20]) -> (usize, f64) {
    let mut best_i = 0usize;
    let mut best_p = -1.0_f64;
    for (i, &p) in probs.iter().enumerate() {
        if p > best_p {
            best_p = p;
            best_i = i;
        }
    }
    (best_i, best_p.clamp(0.0, 1.0))
}

/// Test-only helper verifying exact branch-joint marginal consistency against node marginals.
#[cfg(test)]
pub(crate) fn verify_branch_joint_marginal_consistency_for_test(
    tree: &PhylogeneticTree,
    col: usize,
) -> anyhow::Result<(f64, f64)> {
    let root_idx = tree
        .root
        .ok_or_else(|| anyhow::anyhow!("missing root"))?
        .as_usize();
    let resolved = ResolvedAsrRateModel::for_tree(tree, AsrSubstitutionModel::LgEmpirical);
    let pi = resolved.stationary_probs_f64();
    let postorder = collect_postorder(tree, root_idx);
    let leaf_count = tree.sampled_leaf_count as usize;
    let ref_len = tree.centroid_len as usize;
    let mut pat_states = vec![LEAF_CODE_GAP; leaf_count];
    for leaf in 0..leaf_count {
        let byte = tree.leaf_projection_slab[leaf * ref_len + col];
        pat_states[leaf] = if byte == CENTROID_GAP_BYTE {
            LEAF_CODE_GAP
        } else if let Some(r) = Residue::from_u8(byte) {
            if r.as_u8() < 20 {
                r.as_u8()
            } else {
                LEAF_CODE_UNIFORM
            }
        } else {
            LEAF_CODE_UNIFORM
        };
    }
    let mut scratch = StreamingPatternScratch::new(tree, &resolved);
    let _ = scratch.evaluate_pattern_all_nodes(tree, root_idx, &postorder, &pat_states, &pi);

    let mut max_parent_err = 0.0_f64;
    let mut max_child_err = 0.0_f64;
    for u in 0..tree.nodes.len() {
        let Some(p_id) = tree.nodes[u].parent else {
            continue;
        };
        let p = p_id.as_usize();
        let joint = scratch.exact_branch_joint_posterior(tree, u);
        let marg_p = scratch.exact_node_marginal_posterior(p);
        let marg_c = scratch.exact_node_marginal_posterior(u);
        for a in 0..20 {
            let row_sum: f64 = joint[a].iter().sum();
            max_parent_err = max_parent_err.max((row_sum - marg_p[a]).abs());
        }
        for b in 0..20 {
            let col_sum: f64 = (0..20).map(|a| joint[a][b]).sum();
            max_child_err = max_child_err.max((col_sum - marg_c[b]).abs());
        }
    }
    Ok((max_parent_err, max_child_err))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::tree::{
        AlignedMatrixTreeInput, ColumnOccupancyThreshold, EvolutionaryDistanceMetric,
        LeafMemberPartition, NewickInternalLabelMode, TreeAlignmentBasis, TreeLeafMeta, TreeNode,
        build_phylogeny_from_aligned_matrix,
    };
    use pvault_core::types::{ClusterId, Percentage};

    #[test]
    fn branch_joint_posterior_marginals_match_node_marginals_exactly() {
        let seqs: [&[u8]; 6] = [
            b"AAAAAL", b"AAAASL", b"AAKTTL", b"AAKTTL", b"DDDEEL", b"DDDEEL",
        ];
        let total_leaves = seqs.len();
        let ref_len = seqs[0].len();
        let mut aligned = vec![0_u8; total_leaves * ref_len];
        let mut leaf_nodes = Vec::with_capacity(total_leaves);
        for (i, seq) in seqs.iter().enumerate() {
            for (c, &ch) in seq.iter().enumerate() {
                aligned[i * ref_len + c] = Residue::from_ascii(ch).expect("aa").as_u8();
            }
            leaf_nodes.push(TreeNode {
                node_id: TreeNodeId::new(u16::try_from(i).expect("leaf")).expect("id"),
                parent: None,
                left_child: None,
                right_child: None,
                branch_length: 0.0,
                distance_from_root: 0.0,
                leaf_span_start: 0,
                leaf_span_len: 1,
                represented_seq_count: 1,
                kind: TreeNodeKind::Leaf(TreeLeafMeta {
                    seq_id: None,
                    accession: format!("L{i}"),
                    description: None,
                    tax_id: None,
                    taxon_label: format!("T{i}"),
                    pct_id_to_centroid: Percentage::FULL,
                    cov_to_centroid: Percentage::FULL,
                    seq_len: u16::try_from(ref_len).expect("len"),
                    is_centroid: i == 0,
                    is_pinned_construct: false,
                    selected_col_residue: None,
                    query_pct_id: None,
                }),
            });
        }
        let tree = build_phylogeny_from_aligned_matrix(AlignedMatrixTreeInput {
            cluster_id: ClusterId::new(0).expect("cid"),
            alignment_basis: TreeAlignmentBasis::SingleClusterMsa,
            algorithm: TreeAlgorithm::MlNni,
            metric: EvolutionaryDistanceMetric::LgGamma4Ml,
            min_col_occupancy: ColumnOccupancyThreshold(0.0),
            total_active_seqs: u32::try_from(total_leaves).expect("n"),
            reference_residues: seqs[0]
                .iter()
                .map(|&ch| Residue::from_ascii(ch).expect("aa"))
                .collect(),
            aligned_matrix: aligned,
            leaf_nodes,
            partition: LeafMemberPartition {
                bio_rep_count: total_leaves,
                init_offsets: (0..=u32::try_from(total_leaves).expect("n")).collect(),
                init_seq_ids: (0..u32::try_from(total_leaves).expect("n")).collect(),
            },
            outgroup: None,
            newick_label_mode: NewickInternalLabelMode::NodeId,
        })
        .expect("build ml_nni tree");

        for col in 0..ref_len {
            let (err_p, err_c) =
                verify_branch_joint_marginal_consistency_for_test(&tree, col).expect("verify");
            assert!(
                err_p < 1e-11 && err_c < 1e-11,
                "col {col}: parent_err={err_p}, child_err={err_c}"
            );
        }
    }
}
