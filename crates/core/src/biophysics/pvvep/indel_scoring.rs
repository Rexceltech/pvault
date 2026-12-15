//! Typed Affine Indel & `UnifiedMdi` 3-Way Simplex Scorer (`pvault_core::biophysics::pvvep::indel_scoring`,
//! `INV-V70-SIMPLEX-MDI-1`, `INV-V70-UNIT-HOMOGENEITY-1`, `INV-V70-INDEL-SSOT-1`,
//! `INV-W25-INS-EMIT-BOUND-1`, `INV-W25-UMDI-NAT-HOMOGENEITY-2`, `INV-W25-UMDI-BOLTZMANN-BETA1-3`).
//!
//! Replaces raw span/window tuples and magic channel indexing with closed domain types
//! ([`IndelSpan`], [`RegisterShiftWindow`], [`IndelTransitionSimplex`]). Under `UnifiedMdi`:
//! - Outgoing Match-state transitions form an exact 3-way softmax simplex
//!   `(p_MM, p_MD, p_MI)` with reference logit `z_MM = 0` (`p_MM + p_MD + p_MI == 1.0`).
//! - Insertion AA emission log-odds use the exact bounded uniform 20-AA reference
//!   `log_probs[a] + ln(20)` (`<= +ln(20) ~= +2.996 nats`).
//! - All candidate free-energy terms—HMM transitions, Potts WT margins and internal `J_ij` /
//!   Hopfield corrections (`/ T_t`), pure-3D structural prior (`* fusion_indel_phys3d_alpha`), and
//!   compensating register-shift substitutions (`w_i * (cond_t[i][alt] - cond_t[i][wt]) / T_t`)—
//!   are evaluated in homogeneous calibrated physical `T = 1.0` nats, marginalized via Boltzmann
//!   log-mean-exp at exact thermodynamic inverse temperature `beta = 1.0 nat^-1`, and divided once
//!   by `sigma_cal_ref_nats()` after marginalization to emit cross-gene unit-RMS z-units.
//! - Terminal insertions (`span.start() == 0 || span.end() >= seq_len`) abstain (`0.0`) symmetrically
//!   across pure insertions and mixed `delins`, matching `indel_hmm.rs` and `indel_3d.rs`.
//! - Insertions omit `- c_junc` (flanking WT residues are not deleted during an insertion).
//! - Legacy `S2` (`HybridS2` / `PurePotts`) scoring remains intact until Wave 3 `RM-185`.

use super::fusion::{Pvvep07FusedOutput, sanitize_potts_temp, score_pvvep07_multi_mutant};
use super::kernel::log_sigmoid_f64;
use super::kernel_v2::{HopfieldGlobalMode, Pvvep07TowerOutput, compute_pvvep07_tower_cond_logits};
use super::types::{
    IndelRegisterPolicy, NUM_AA_CHANNELS, PVVEP07_MAX_INDEL_REG_HALF_WIN,
    PVVEP07_NUM_INDEL_HMM_CHANNELS, PVVEP07_UNIFIED_MDI_PHYSICAL_BETA_NATS,
    Pvvep07DefaultIndelMode,
};
use crate::epistasis::{Indel3dBundle, score_pure_3d_indel_phys_nats};
use crate::types::Residue;
use std::borrow::Cow;

/// Symmetric logit clamp preserving exact `f64` simplex conservation (`p_MM + p_MD + p_MI == 1.0`)
/// while eliminating `NaN` / `±Inf` underflow on extreme raw logits.
const INDEL_LOGIT_CLAMP_ABS: f64 = 20.0;

/// Validated 0-based half-open WT deletion span `[start..end)` bounded within `[0..=seq_len]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct IndelSpan {
    start: usize,
    end: usize,
}

impl IndelSpan {
    /// Constructs a clamped `[start..end)` span guaranteed to satisfy `start <= end <= seq_len`.
    #[inline]
    #[must_use]
    pub fn new_clamped(start: usize, end: usize, seq_len: usize) -> Self {
        let s = start.min(seq_len);
        let e = end.max(s).min(seq_len);
        Self { start: s, end: e }
    }

    /// Extracts the minimal differing `(IndelSpan, ins_ascii)` between equal-frame WT and mutant
    /// ASCII sequences by trimming maximal case-insensitive shared prefix and suffix.
    #[must_use]
    pub fn from_ascii_diff<'a>(wt_ascii: &[u8], mut_ascii: &'a [u8]) -> (Self, &'a [u8]) {
        let l = wt_ascii.len();
        let min_len = l.min(mut_ascii.len());
        let mut prefix = 0usize;
        while prefix < min_len && wt_ascii[prefix].eq_ignore_ascii_case(&mut_ascii[prefix]) {
            prefix += 1;
        }
        let max_suffix = (l - prefix).min(mut_ascii.len() - prefix);
        let mut suffix = 0usize;
        while suffix < max_suffix
            && wt_ascii[l - 1 - suffix]
                .eq_ignore_ascii_case(&mut_ascii[mut_ascii.len() - 1 - suffix])
        {
            suffix += 1;
        }
        let ds0 = prefix.min(l);
        let de0 = l.saturating_sub(suffix).max(ds0).min(l);
        let ins_end = mut_ascii.len().saturating_sub(suffix).max(prefix);
        (
            Self {
                start: ds0,
                end: de0,
            },
            &mut_ascii[prefix..ins_end],
        )
    }

    #[inline]
    #[must_use]
    pub const fn start(self) -> usize {
        self.start
    }

    #[inline]
    #[must_use]
    pub const fn end(self) -> usize {
        self.end
    }

    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        self.end - self.start
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start == self.end
    }

    /// Returns `true` iff this span and an insertion of length `ins_len` form a non-empty
    /// equal-length substitution block (`del_len == ins_len > 0`).
    #[inline]
    #[must_use]
    pub const fn is_equal_length_replacement(self, ins_len: usize) -> bool {
        self.len() == ins_len && ins_len > 0
    }

    /// Translates `[start..end)` by signed shift `delta` if the shifted span stays within `0..=seq_len`.
    #[inline]
    #[must_use]
    pub fn shifted(self, delta: isize, seq_len: usize) -> Option<Self> {
        let ds = self.start.checked_add_signed(delta)?;
        let de = self.end.checked_add_signed(delta)?;
        (de <= seq_len).then_some(Self { start: ds, end: de })
    }
}

/// Validated Boltzmann register-shift marginalization window for indel frame ambiguity.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RegisterShiftWindow {
    half_window: u8,
    beta: f64,
}

impl RegisterShiftWindow {
    /// Builds a bounded register-shift window from [`IndelRegisterPolicy`] using the header's
    /// inverse temperature `beta` (used by legacy `S2` `HybridS2` / `PurePotts` scoring).
    #[inline]
    #[must_use]
    pub fn from_policy(policy: IndelRegisterPolicy) -> Self {
        let IndelRegisterPolicy::BoltzmannMarginalized { half_window, beta } = policy;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "PVVEP07_MAX_INDEL_REG_HALF_WIN (16) fits losslessly in u8"
        )]
        let hw = usize::from(half_window).min(PVVEP07_MAX_INDEL_REG_HALF_WIN) as u8;
        let clean_beta = if beta.is_finite() && beta > 0.0 {
            beta
        } else {
            1.0
        };
        Self {
            half_window: hw,
            beta: clean_beta,
        }
    }

    /// Builds a bounded register-shift window for `UnifiedMdi` in calibrated physical `T = 1.0`
    /// nats (`INV-W25-UMDI-BOLTZMANN-BETA1-3`).
    ///
    /// Preserves `half_window` from [`IndelRegisterPolicy`] while enforcing exact thermodynamic
    /// inverse temperature `beta = 1.0 nat^-1` (`PVVEP07_UNIFIED_MDI_PHYSICAL_BETA_NATS`), so
    /// legacy `.pvvep` headers storing `indel_reg_beta = 0.5` remain cleanly loadable without
    /// introducing a non-physical `beta_eff = 0.5 / sigma_cal_ref` into `UnifiedMdi`.
    #[inline]
    #[must_use]
    pub fn from_policy_physical_nats(policy: IndelRegisterPolicy) -> Self {
        let IndelRegisterPolicy::BoltzmannMarginalized { half_window, .. } = policy;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "PVVEP07_MAX_INDEL_REG_HALF_WIN (16) fits losslessly in u8"
        )]
        let hw = usize::from(half_window).min(PVVEP07_MAX_INDEL_REG_HALF_WIN) as u8;
        Self {
            half_window: hw,
            beta: PVVEP07_UNIFIED_MDI_PHYSICAL_BETA_NATS,
        }
    }

    #[inline]
    #[must_use]
    pub const fn half_window(self) -> u8 {
        self.half_window
    }

    #[inline]
    #[must_use]
    pub const fn beta(self) -> f64 {
        self.beta
    }

    #[inline]
    #[must_use]
    pub const fn is_disabled(self) -> bool {
        self.half_window == 0
    }

    #[inline]
    #[must_use]
    pub const fn radius_isize(self) -> isize {
        self.half_window as isize
    }

    /// Computes stabilized Boltzmann log-mean-exp `(1 / beta) * log(mean_k exp(beta * s_k))`.
    #[must_use]
    pub fn marginalize_f64(self, cand_scores: &[f64]) -> f64 {
        if cand_scores.is_empty() {
            return 0.0;
        }
        let mut m_max = f64::NEG_INFINITY;
        for &s in cand_scores {
            let scaled = self.beta * s;
            if scaled > m_max {
                m_max = scaled;
            }
        }
        let sum_exp: f64 = cand_scores
            .iter()
            .map(|&s| (self.beta * s - m_max).exp())
            .sum();
        let mean_exp = sum_exp / (cand_scores.len() as f64);
        (m_max + mean_exp.ln()) / self.beta
    }
}

/// Exact affine Durbin HMM transition log-probabilities at a single residue site
/// (`INV-V70-SIMPLEX-MDI-1`).
///
/// Outgoing transitions from Match state `M_i` form a 3-way softmax simplex with fixed
/// reference logit `z_MM = 0`:
/// - `log_z_m = log(1 + exp(z_MD) + exp(z_MI))`
/// - `log_p_mm = -log_z_m`, `log_p_md = z_MD - log_z_m`, `log_p_mi = z_MI - log_z_m`
/// - `p_MM + p_MD + p_MI == 1.0` identically.
///
/// Outgoing transitions from Delete (`D_i`) and Insert (`I_i`) states form exact 2-way Bernoulli
/// distributions (`p_DD + p_DM == 1.0`, `p_II + p_IM == 1.0`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct IndelTransitionSimplex {
    pub log_p_mm: f64,
    pub log_p_md: f64,
    pub log_p_mi: f64,
    pub log_p_dd: f64,
    pub log_p_dm: f64,
    pub log_p_ii: f64,
    pub log_p_im: f64,
}

#[inline]
fn sanitize_logit_f64(raw: f32) -> f64 {
    let x = f64::from(raw);
    if x.is_finite() {
        x.clamp(-INDEL_LOGIT_CLAMP_ABS, INDEL_LOGIT_CLAMP_ABS)
    } else {
        0.0
    }
}

impl IndelTransitionSimplex {
    /// Builds an exact 3-way Match simplex + affine Delete/Insert log-probabilities from the
    /// 4 wire HMM channels `[z_MD, z_DD, z_MI, z_II]`.
    #[inline]
    #[must_use]
    pub fn from_raw_logits(raw: [f32; PVVEP07_NUM_INDEL_HMM_CHANNELS]) -> Self {
        let z_md = sanitize_logit_f64(raw[0]);
        let z_dd = sanitize_logit_f64(raw[1]);
        let z_mi = sanitize_logit_f64(raw[2]);
        let z_ii = sanitize_logit_f64(raw[3]);

        // Stabilized logsumexp(0.0, z_md, z_mi)
        let m_max = 0.0_f64.max(z_md).max(z_mi);
        let log_z_m = m_max + ((-m_max).exp() + (z_md - m_max).exp() + (z_mi - m_max).exp()).ln();

        Self {
            log_p_mm: -log_z_m,
            log_p_md: z_md - log_z_m,
            log_p_mi: z_mi - log_z_m,
            log_p_dd: log_sigmoid_f64(z_dd),
            log_p_dm: log_sigmoid_f64(-z_dd),
            log_p_ii: log_sigmoid_f64(z_ii),
            log_p_im: log_sigmoid_f64(-z_ii),
        }
    }

    /// Deletion open transition log-odds `log(p_MD / p_MM) = z_MD` (nats).
    #[inline]
    #[must_use]
    pub fn del_open_log_odds(self) -> f64 {
        self.log_p_md - self.log_p_mm
    }

    /// Deletion extend transition log-odds `log(p_DD / p_MM)` (nats).
    #[inline]
    #[must_use]
    pub fn del_extend_log_odds(self) -> f64 {
        self.log_p_dd - self.log_p_mm
    }

    /// Deletion close transition log-odds `log(p_DM / p_MM)` (nats).
    #[inline]
    #[must_use]
    pub fn del_close_log_odds(self) -> f64 {
        self.log_p_dm - self.log_p_mm
    }

    /// Insertion span transition log-odds for length `ins_len >= 1`:
    /// `log(p_MI) + (ins_len - 1) * log(p_II) + log(p_IM) - log(p_MM)` (nats).
    /// Strictly negative whenever `p_MI < p_MM`.
    #[inline]
    #[must_use]
    pub fn ins_span_log_odds(self, ins_len: usize) -> f64 {
        if ins_len == 0 {
            return 0.0;
        }
        (self.log_p_mi - self.log_p_mm) + ((ins_len - 1) as f64) * self.log_p_ii + self.log_p_im
    }
}

#[inline]
fn log_softmax_20_f64(logits: &[f32; NUM_AA_CHANNELS]) -> [f64; NUM_AA_CHANNELS] {
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        let xf = f64::from(x);
        if xf > max_v {
            max_v = xf;
        }
    }
    if !max_v.is_finite() {
        return [-(NUM_AA_CHANNELS as f64).ln(); NUM_AA_CHANNELS];
    }
    let mut sum_exp = 0.0_f64;
    for &x in logits {
        sum_exp += (f64::from(x) - max_v).exp();
    }
    let lse = max_v + sum_exp.ln();
    let mut out = [0.0_f64; NUM_AA_CHANNELS];
    for a in 0..NUM_AA_CHANNELS {
        out[a] = f64::from(logits[a]) - lse;
    }
    out
}

#[inline]
fn zero_sum_wt_margin_nats_f64(logits: &[f32; NUM_AA_CHANNELS], aa: usize) -> f64 {
    let mut sum = 0.0_f64;
    for &x in logits {
        sum += f64::from(x);
    }
    let mean = sum * (1.0_f64 / (NUM_AA_CHANNELS as f64));
    f64::from(logits[aa]) - mean
}

#[inline]
fn ascii_to_aa_u8(ch: u8) -> u8 {
    Residue::from_ascii(ch.to_ascii_uppercase()).map_or(20u8, Residue::as_u8)
}

#[inline]
fn aa_u8_to_residue(aa: u8) -> Residue {
    if usize::from(aa) < NUM_AA_CHANNELS {
        Residue::from_u8(aa).unwrap_or(Residue::X)
    } else {
        Residue::X
    }
}

/// Calibrated single-tower context for `UnifiedMdi` physical-nat scoring (omits both raw `sigma`
/// and `sigma_cal_ref` structurally so all per-tower emissions, transitions, and compensating
/// register-shift substitutions are strictly in calibrated `T = 1.0` physical nats prior to
/// Boltzmann marginalization; `INV-V72-TEMP-CALIB-1`, `INV-W25-UMDI-NAT-HOMOGENEITY-2`).
#[derive(Copy, Clone)]
struct UnifiedMdiTowerCtx<'a> {
    tower: &'a Pvvep07TowerOutput,
    potts_temp: f64,
    site_weights: &'a [f32],
    wt_aa_u8: &'a [u8],
}

impl UnifiedMdiTowerCtx<'_> {
    #[inline]
    fn inv_potts_temp_f64(self) -> f64 {
        1.0_f64 / self.potts_temp
    }
}

/// Legacy single-tower context for `S2` (`HybridS2` / `PurePotts`) indel scoring.
#[derive(Copy, Clone)]
struct S2TowerSpanCtx<'a> {
    tower: &'a Pvvep07TowerOutput,
    sigma: f32,
    rms_min_scale: f32,
    site_weights: &'a [f32],
    wt_aa_u8: &'a [u8],
}

impl S2TowerSpanCtx<'_> {
    #[inline]
    fn inv_sigma_f64(self) -> f64 {
        1.0_f64 / f64::from(self.sigma.max(self.rms_min_scale))
    }
}

/// Evaluates equal-length replacement (`del_len == ins_len > 0`) via [`score_pvvep07_multi_mutant`].
fn score_equal_length_replacement(
    fused: &Pvvep07FusedOutput,
    wt_aa_u8: &[u8],
    span: IndelSpan,
    ins_ascii: &[u8],
) -> f64 {
    let del_len = span.len();
    let mut muts: Vec<(usize, u8)> = Vec::with_capacity(del_len);
    for (offset, &ch) in ins_ascii.iter().enumerate().take(del_len) {
        let pos = span.start() + offset;
        let aa = ascii_to_aa_u8(ch);
        if usize::from(aa) < NUM_AA_CHANNELS && wt_aa_u8[pos] != aa {
            muts.push((pos, aa));
        }
    }
    score_pvvep07_multi_mutant(fused, wt_aa_u8, &muts)
}

/// Computes substitution cost for a signed deletion register shift `delta` around `span0` using
/// caller-supplied per-site substitution evaluator `sub_cost_fn(pos, alt_aa)`.
fn deletion_register_shift_sub_cost_with(
    wt_aa_u8: &[u8],
    span0: IndelSpan,
    delta: isize,
    sub_cost_fn: impl Fn(usize, usize) -> f64,
) -> f64 {
    let mut sub_cost = 0.0_f64;
    if delta > 0 {
        #[expect(clippy::cast_sign_loss, reason = "delta > 0 checked immediately above")]
        let shift = delta as usize;
        for t in 0..shift {
            let pos = span0.start() + t;
            let alt_aa = usize::from(wt_aa_u8[span0.end() + t]);
            if alt_aa < NUM_AA_CHANNELS && usize::from(wt_aa_u8[pos]) != alt_aa {
                sub_cost += sub_cost_fn(pos, alt_aa);
            }
        }
    } else if delta < 0 {
        #[expect(
            clippy::cast_sign_loss,
            reason = "-delta > 0 checked immediately above"
        )]
        let k_sh = (-delta) as usize;
        for t in 0..k_sh {
            let pos = span0.end() - k_sh + t;
            let alt_aa = usize::from(wt_aa_u8[span0.start() - k_sh + t]);
            if alt_aa < NUM_AA_CHANNELS && usize::from(wt_aa_u8[pos]) != alt_aa {
                sub_cost += sub_cost_fn(pos, alt_aa);
            }
        }
    }
    sub_cost
}

/// Computes substitution cost for a signed insertion register shift `delta` around `ds0` using
/// caller-supplied per-site substitution evaluator `sub_cost_fn(pos, alt_aa)`.
fn insertion_register_shift_sub_cost_with(
    wt_aa_u8: &[u8],
    ds0: usize,
    ins_len: usize,
    delta: isize,
    mut_aa_at: impl Fn(usize) -> u8,
    sub_cost_fn: impl Fn(usize, usize) -> f64,
) -> f64 {
    let mut sub_cost = 0.0_f64;
    if delta > 0 {
        #[expect(clippy::cast_sign_loss, reason = "delta > 0 checked immediately above")]
        let shift = delta as usize;
        for t in 0..shift {
            let pos = ds0 + t;
            let alt_aa = usize::from(mut_aa_at(ds0 + t));
            if alt_aa < NUM_AA_CHANNELS && usize::from(wt_aa_u8[pos]) != alt_aa {
                sub_cost += sub_cost_fn(pos, alt_aa);
            }
        }
    } else if delta < 0 {
        #[expect(
            clippy::cast_sign_loss,
            reason = "-delta > 0 checked immediately above"
        )]
        let k_sh = (-delta) as usize;
        for t in 0..k_sh {
            let pos = ds0 - k_sh + t;
            let alt_aa = usize::from(mut_aa_at(ds0 - k_sh + ins_len + t));
            if alt_aa < NUM_AA_CHANNELS && usize::from(wt_aa_u8[pos]) != alt_aa {
                sub_cost += sub_cost_fn(pos, alt_aa);
            }
        }
    }
    sub_cost
}

// ============================================================================
// UnifiedMdi 3-Way Simplex Unit-Aligned Indel Scorer (`PVVEP07`)
// ============================================================================

/// Exact single-tower `UnifiedMdi` deletion span score in calibrated physical `T = 1.0` nats
/// (`INV-V70-SIMPLEX-MDI-1`, `INV-W25-UMDI-NAT-HOMOGENEITY-2`).
fn score_tower_deletion_span_unified_mdi_nats_f64(
    ctx: UnifiedMdiTowerCtx<'_>,
    cond_logits: &[[f32; NUM_AA_CHANNELS]],
    span: IndelSpan,
) -> f64 {
    let tower = ctx.tower;
    let seq_len = tower.seq_len;
    if seq_len == 0 || span.is_empty() || span.start() >= seq_len {
        return 0.0;
    }
    let ds = span.start();
    let de = span.end().min(seq_len);
    let k = tower.k_neighbors;

    // 1. Site-weighted 3-way simplex HMM transition log-odds vs WT Match path (calibrated nats)
    let mut delta_trans_nats = 0.0_f64;
    for i in ds..de {
        let w_i = f64::from(ctx.site_weights[i]);
        if w_i == 0.0_f64 {
            continue;
        }
        let simplex = IndelTransitionSimplex::from_raw_logits(tower.indel_hmm_logits[i]);
        let term = if i == ds {
            simplex.del_open_log_odds()
        } else {
            simplex.del_extend_log_odds()
        };
        delta_trans_nats += w_i * term;
    }
    if de < seq_len {
        let w_e = f64::from(ctx.site_weights[de]);
        if w_e != 0.0_f64 {
            let simplex = IndelTransitionSimplex::from_raw_logits(tower.indel_hmm_logits[de]);
            delta_trans_nats += w_e * simplex.del_close_log_odds();
        }
    }

    // 2. Unsaturated zero-sum Potts WT-margin removal + internal-pair double-counting correction (raw Potts nats)
    let mut emit_wt_sum_nats = 0.0_f64;
    let mut internal_j_sum_nats = 0.0_f64;
    for i in ds..de {
        let wt_i = ctx.wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let wi = usize::from(wt_i);
        let w_i = f64::from(ctx.site_weights[i]);
        if w_i != 0.0_f64 {
            emit_wt_sum_nats += w_i * zero_sum_wt_margin_nats_f64(&cond_logits[i], wi);
        }
        let row_e = i * k;
        for s in 0..k {
            if !tower.graph.edge_mask[row_e + s] {
                continue;
            }
            let j = tower.graph.nbr_idx[row_e + s] as usize;
            if j < ds || j >= de || j >= seq_len || j == i {
                continue;
            }
            let wt_j = ctx.wt_aa_u8.get(j).copied().unwrap_or(20);
            if usize::from(wt_j) >= NUM_AA_CHANNELS {
                continue;
            }
            let w_ij = f64::midpoint(w_i, f64::from(ctx.site_weights[j]));
            if w_ij == 0.0_f64 {
                continue;
            }
            let j_val = f64::from(tower.j_ij[(row_e + s) * 400 + wi * 20 + usize::from(wt_j)]);
            internal_j_sum_nats += w_ij * j_val;
        }
    }

    // Exact internal-span Hopfield double-counting correction in raw Potts nats (vanishes on 1-site deletions)
    let mut hop_internal_nats = 0.0_f64;
    if let Some(hop) = &tower.hopfield
        && (de - ds) >= 2
    {
        let r = hop.rank;
        for m in 0..r {
            let mut d_m = 0.0_f64;
            let mut wd_m = 0.0_f64;
            let mut qw_m = 0.0_f64;
            for i in ds..de {
                let wt_i = ctx.wt_aa_u8.get(i).copied().unwrap_or(20);
                if usize::from(wt_i) >= NUM_AA_CHANNELS {
                    continue;
                }
                let wi = f64::from(hop.w[(i * NUM_AA_CHANNELS + usize::from(wt_i)) * r + m]);
                let sw = f64::from(ctx.site_weights[i]);
                d_m += wi;
                wd_m += sw * wi;
                qw_m += sw * wi * wi;
            }
            hop_internal_nats += -0.5_f64 * f64::from(hop.gamma_eff[m]) * (wd_m * d_m - qw_m);
        }
    }

    // Exact calibrated `T = 1.0` physical nats (`INV-V72-TEMP-CALIB-1`, `INV-W25-UMDI-NAT-HOMOGENEITY-2`):
    // HMM transitions are already calibrated nats; tower Potts emissions divide by `T_t`.
    let delta_emit_raw = -emit_wt_sum_nats + 0.5_f64 * internal_j_sum_nats - hop_internal_nats;
    delta_trans_nats + delta_emit_raw * ctx.inv_potts_temp_f64()
}

/// Exact single-tower `UnifiedMdi` insertion span score in calibrated physical `T = 1.0` nats
/// (`INV-V70-SIMPLEX-MDI-1`, `INV-W25-INS-EMIT-BOUND-1`, `INV-W25-UMDI-NAT-HOMOGENEITY-2`).
///
/// Abstains (`0.0`) symmetrically on N-terminal (`span.start() == 0`) and C-terminal
/// (`span.end() >= seq_len`) pure insertions and mixed `delins` for 3-way parity with
/// `indel_hmm.rs` and `indel_3d.rs`. On internal spans (`0 < span.start() <= span.end() < l`),
/// weights the junction by surviving flanks `(span.start() - 1, span.end())`, omits `- c_junc`,
/// and evaluates exact bounded uniform 20-AA emission log-odds `log_probs[a] + ln(20)` (`<= +ln 20`).
fn score_tower_insertion_span_unified_mdi_nats_f64(
    ctx: UnifiedMdiTowerCtx<'_>,
    span: IndelSpan,
    ins_len: usize,
    ins_aa_iter: impl Iterator<Item = u8>,
) -> f64 {
    let tower = ctx.tower;
    let l = tower.seq_len;
    if l == 0 || ins_len == 0 || span.start() == 0 || span.end() >= l {
        return 0.0;
    }
    let left = span.start() - 1;
    let right = span.end();
    let w_junc = f64::midpoint(
        f64::from(ctx.site_weights[left]),
        f64::from(ctx.site_weights[right]),
    );
    if w_junc == 0.0_f64 {
        return 0.0;
    }

    let simplex = IndelTransitionSimplex::from_raw_logits(tower.indel_hmm_logits[left]);
    let trans_ll_nats = simplex.ins_span_log_odds(ins_len);

    let log_probs = log_softmax_20_f64(&tower.ins_aa_logits[left]);
    let log_num_aa = (NUM_AA_CHANNELS as f64).ln();
    let mut emit_ll_nats = 0.0_f64;
    for a_u8 in ins_aa_iter {
        let a = usize::from(a_u8);
        if a < NUM_AA_CHANNELS {
            emit_ll_nats += log_probs[a] + log_num_aa;
        }
    }

    w_junc * (trans_ll_nats + emit_ll_nats)
}

#[inline]
fn borrow_or_compute_tower_cond_logits<'a>(
    cached_wt_aa: &[u8],
    cached_cond: Option<&'a [[f32; NUM_AA_CHANNELS]]>,
    tower: &Pvvep07TowerOutput,
    wt_aa_u8: &[u8],
) -> Cow<'a, [[f32; NUM_AA_CHANNELS]]> {
    if cached_wt_aa == wt_aa_u8
        && let Some(cond) = cached_cond
        && cond.len() == tower.seq_len
    {
        return Cow::Borrowed(cond);
    }
    Cow::Owned(compute_pvvep07_tower_cond_logits(tower, wt_aa_u8))
}

struct UnifiedMdiTowerSlot<'a> {
    ctx: UnifiedMdiTowerCtx<'a>,
    cond: Option<Cow<'a, [[f32; NUM_AA_CHANNELS]]>>,
}

impl UnifiedMdiTowerSlot<'_> {
    #[inline]
    fn eval_sub_nats(&self, pos: usize, alt_aa: usize) -> f64 {
        let Some(cond) = self.cond.as_deref() else {
            return 0.0;
        };
        let wt_aa = usize::from(self.ctx.wt_aa_u8.get(pos).copied().unwrap_or(20));
        if pos >= cond.len()
            || alt_aa >= NUM_AA_CHANNELS
            || wt_aa >= NUM_AA_CHANNELS
            || wt_aa == alt_aa
        {
            return 0.0;
        }
        let w = f64::from(self.ctx.site_weights[pos]);
        if w == 0.0_f64 {
            return 0.0;
        }
        let diff = f64::from(cond[pos][alt_aa]) - f64::from(cond[pos][wt_aa]);
        if diff.is_finite() {
            w * diff * self.ctx.inv_potts_temp_f64()
        } else {
            0.0
        }
    }
}

#[derive(Copy, Clone)]
struct UnifiedMdiPhys3dCtx<'a> {
    wt_residues: &'a [Residue],
    bundle: &'a Indel3dBundle<'a>,
    alpha_3d: &'a [f32],
    alpha_phys3d: f64,
}

impl UnifiedMdiPhys3dCtx<'_> {
    fn eval_span_nats(
        self,
        span: IndelSpan,
        ins_len: usize,
        ins_aa_at: impl Fn(usize) -> u8,
    ) -> f64 {
        const STACK_CAP: usize = 32;
        let phys3d_nats = if ins_len == 0 {
            score_pure_3d_indel_phys_nats(
                self.wt_residues,
                (span.start(), span.end()),
                &[],
                self.bundle,
                self.alpha_3d,
            )
        } else if ins_len <= STACK_CAP {
            let mut buf = [Residue::X; STACK_CAP];
            for (idx, slot) in buf.iter_mut().take(ins_len).enumerate() {
                *slot = aa_u8_to_residue(ins_aa_at(idx));
            }
            score_pure_3d_indel_phys_nats(
                self.wt_residues,
                (span.start(), span.end()),
                &buf[..ins_len],
                self.bundle,
                self.alpha_3d,
            )
        } else {
            let buf: Vec<Residue> = (0..ins_len)
                .map(|idx| aa_u8_to_residue(ins_aa_at(idx)))
                .collect();
            score_pure_3d_indel_phys_nats(
                self.wt_residues,
                (span.start(), span.end()),
                &buf,
                self.bundle,
                self.alpha_3d,
            )
        };
        self.alpha_phys3d * phys3d_nats
    }
}

struct UnifiedMdiTowerViews<'a> {
    s3d: Option<UnifiedMdiTowerSlot<'a>>,
    evo: Option<UnifiedMdiTowerSlot<'a>>,
    phys3d: Option<UnifiedMdiPhys3dCtx<'a>>,
    sigma_cal_ref_eff: f64,
}

impl<'a> UnifiedMdiTowerViews<'a> {
    fn build(
        fused: &'a Pvvep07FusedOutput,
        wt_aa_u8: &'a [u8],
        need_cond: bool,
        phys3d_input: Option<(&'a [Residue], &'a Indel3dBundle<'a>)>,
    ) -> Self {
        let sigma_cal_ref_eff = fused
            .sigma_cal_ref_nats()
            .max(f64::from(fused.rms_min_scale));
        let s3d = match (&fused.struct3d, fused.sigma_3d) {
            (Some(tower), Some(_)) => {
                let cond = need_cond.then(|| {
                    borrow_or_compute_tower_cond_logits(
                        &fused.cached_wt_aa,
                        fused.struct3d_cond_logits.as_deref(),
                        tower,
                        wt_aa_u8,
                    )
                });
                let ctx = UnifiedMdiTowerCtx {
                    tower,
                    potts_temp: sanitize_potts_temp(fused.s3d_potts_temp),
                    site_weights: &fused.alpha_3d,
                    wt_aa_u8,
                };
                Some(UnifiedMdiTowerSlot { ctx, cond })
            }
            _ => None,
        };
        let evo = match (&fused.evo, fused.sigma_evo) {
            (Some(tower), Some(_)) => {
                let cond = need_cond.then(|| {
                    borrow_or_compute_tower_cond_logits(
                        &fused.cached_wt_aa,
                        fused.evo_cond_logits.as_deref(),
                        tower,
                        wt_aa_u8,
                    )
                });
                let ctx = UnifiedMdiTowerCtx {
                    tower,
                    potts_temp: sanitize_potts_temp(fused.evo_potts_temp),
                    site_weights: &fused.beta_evo,
                    wt_aa_u8,
                };
                Some(UnifiedMdiTowerSlot { ctx, cond })
            }
            _ => None,
        };
        let phys3d = phys3d_input.and_then(|(wt_residues, bundle)| {
            let alpha = f64::from(fused.fusion_indel_phys3d_alpha);
            (alpha > 0.0 && alpha.is_finite() && wt_residues.len() == fused.seq_len).then_some(
                UnifiedMdiPhys3dCtx {
                    wt_residues,
                    bundle,
                    alpha_3d: &fused.alpha_3d,
                    alpha_phys3d: alpha,
                },
            )
        });
        Self {
            s3d,
            evo,
            phys3d,
            sigma_cal_ref_eff,
        }
    }

    #[inline]
    fn eval_sub_nats(&self, pos: usize, alt_aa: usize) -> f64 {
        let mut sc = 0.0_f64;
        if let Some(slot) = &self.s3d {
            sc += slot.eval_sub_nats(pos, alt_aa);
        }
        if let Some(slot) = &self.evo {
            sc += slot.eval_sub_nats(pos, alt_aa);
        }
        sc
    }

    fn eval_del_neural_nats(&self, span: IndelSpan) -> f64 {
        let mut sc = 0.0_f64;
        if let Some(slot) = &self.s3d
            && let Some(cond) = slot.cond.as_deref()
        {
            sc += score_tower_deletion_span_unified_mdi_nats_f64(slot.ctx, cond, span);
        }
        if let Some(slot) = &self.evo
            && let Some(cond) = slot.cond.as_deref()
        {
            sc += score_tower_deletion_span_unified_mdi_nats_f64(slot.ctx, cond, span);
        }
        sc
    }

    fn eval_del_nats(&self, span: IndelSpan) -> f64 {
        let mut sc = self.eval_del_neural_nats(span);
        if let Some(p3d) = self.phys3d {
            sc += p3d.eval_span_nats(span, 0, |_| 20);
        }
        sc
    }

    fn eval_ins_neural_nats<F>(&self, span: IndelSpan, ins_len: usize, ins_aa_at: &F) -> f64
    where
        F: Fn(usize) -> u8,
    {
        let mut sc = 0.0_f64;
        if let Some(slot) = &self.s3d {
            sc += score_tower_insertion_span_unified_mdi_nats_f64(
                slot.ctx,
                span,
                ins_len,
                (0..ins_len).map(ins_aa_at),
            );
        }
        if let Some(slot) = &self.evo {
            sc += score_tower_insertion_span_unified_mdi_nats_f64(
                slot.ctx,
                span,
                ins_len,
                (0..ins_len).map(ins_aa_at),
            );
        }
        sc
    }

    fn eval_ins_nats<F>(&self, prefix: usize, ins_len: usize, ins_aa_at: F) -> f64
    where
        F: Fn(usize) -> u8,
    {
        let ins_span = IndelSpan {
            start: prefix,
            end: prefix,
        };
        let mut sc = self.eval_ins_neural_nats(ins_span, ins_len, &ins_aa_at);
        if let Some(p3d) = self.phys3d {
            sc += p3d.eval_span_nats(ins_span, ins_len, ins_aa_at);
        }
        sc
    }
}

fn score_unified_mdi_deletion_marginalized_nats(
    views: &UnifiedMdiTowerViews<'_>,
    wt_aa_u8: &[u8],
    span0: IndelSpan,
    window: RegisterShiftWindow,
) -> f64 {
    let l = wt_aa_u8.len();
    let radius = window.radius_isize();
    let mut cand_nats = [0.0_f64; PVVEP07_MAX_INDEL_REG_HALF_WIN * 2 + 1];
    let mut n_cands = 0usize;
    for delta in -radius..=radius {
        let Some(shifted) = span0.shifted(delta, l) else {
            continue;
        };
        let sub_cost_nats =
            deletion_register_shift_sub_cost_with(wt_aa_u8, span0, delta, |pos, alt| {
                views.eval_sub_nats(pos, alt)
            });
        cand_nats[n_cands] = views.eval_del_nats(shifted) + sub_cost_nats;
        n_cands += 1;
    }
    window.marginalize_f64(&cand_nats[..n_cands])
}

fn score_unified_mdi_insertion_marginalized_nats(
    views: &UnifiedMdiTowerViews<'_>,
    wt_aa_u8: &[u8],
    ds0: usize,
    ins_ascii: &[u8],
    window: RegisterShiftWindow,
) -> f64 {
    let l = wt_aa_u8.len();
    let ins_len = ins_ascii.len();
    let radius = window.radius_isize();
    let mut_aa_at = |idx: usize| -> u8 {
        if idx < ds0 {
            wt_aa_u8[idx]
        } else if idx < ds0 + ins_len {
            ascii_to_aa_u8(ins_ascii[idx - ds0])
        } else {
            wt_aa_u8[idx - ins_len]
        }
    };
    let mut cand_nats = [0.0_f64; PVVEP07_MAX_INDEL_REG_HALF_WIN * 2 + 1];
    let mut n_cands = 0usize;
    for delta in -radius..=radius {
        let Some(p) = ds0.checked_add_signed(delta) else {
            continue;
        };
        if p > l {
            continue;
        }
        let sub_cost_nats = insertion_register_shift_sub_cost_with(
            wt_aa_u8,
            ds0,
            ins_len,
            delta,
            mut_aa_at,
            |pos, alt| views.eval_sub_nats(pos, alt),
        );
        cand_nats[n_cands] =
            views.eval_ins_nats(p, ins_len, |offset| mut_aa_at(p + offset)) + sub_cost_nats;
        n_cands += 1;
    }
    window.marginalize_f64(&cand_nats[..n_cands])
}

/// Evaluates a fused `UnifiedMdi` indel edit at an explicit 0-based `[ds0..de0)` WT deletion span
/// with replacement ASCII residues `ins_ascii` in unit-RMS z-units (`INV-V70-SIMPLEX-MDI-1`,
/// `INV-W25-UMDI-NAT-HOMOGENEITY-2`, `INV-W25-UMDI-BOLTZMANN-BETA1-3`).
///
/// - Exact `0.0` on WT identity (`del_len == 0 && ins_len == 0`) and on pure terminal insertions
///   (`del_len == 0 && (ds0 == 0 || ds0 >= seq_len)`).
/// - Equal-length replacements (`del_len == ins_len > 0`) dispatch directly to
///   [`score_pvvep07_multi_mutant`].
/// - Pure deletions and internal pure insertions marginalize over `(2*R + 1)`-point Boltzmann
///   register shifts (`fused.indel_reg_policy` `half_window`, enforced physical `beta = 1.0 nat^-1`)
///   in homogeneous calibrated physical `T = 1.0` nats (3-way simplex HMM transitions, temperature-
///   calibrated Potts emissions `/ T_t`, bounded uniform 20-AA insertion log-odds `<= +ln 20`, and
///   matching calibrated tower shift substitution costs) before dividing once by `sigma_cal_ref_nats`,
///   with zero per-variant heap allocations.
/// - Mixed `delins` (`del_len != ins_len`, both `> 0`) sums unshifted deletion + internal
///   insertion weighted by surviving flanks `(ds0 - 1, de0)` in calibrated physical nats and
///   divides once by `sigma_cal_ref_nats` (abstaining on terminal insertions when `ds0 == 0 || de0 >= seq_len`).
#[must_use]
pub fn score_pvvep07_indel_edit_span_unified_mdi(
    fused: &Pvvep07FusedOutput,
    wt_aa_u8: &[u8],
    del_span: (usize, usize),
    ins_ascii: &[u8],
) -> f64 {
    score_pvvep07_indel_edit_span_unified_mdi_with_3d(fused, wt_aa_u8, del_span, ins_ascii, None)
}

/// Evaluates a fused `UnifiedMdi` indel edit at `[ds0..de0)` with optional parameterized pure-3D
/// structural indel prior (`score_pure_3d_indel_phys_nats`) marginalized **inside** the physical-nat
/// Boltzmann register-shift loop at `beta = 1.0 nat^-1` (`INV-V72-PHYS3D-BOLTZMANN-1`,
/// `INV-W25-UMDI-BOLTZMANN-BETA1-3`).
///
/// Evaluating `phys3d` inside the physical-nat Boltzmann sum guarantees that repeats and
/// helix/sheet-edge indels explore the complete free energy (`HMM + Potts/T_t + Phys3D + SubCost/T_t`)
/// at every register before cross-gene unit-RMS normalization by `sigma_cal_ref_nats`.
#[must_use]
pub fn score_pvvep07_indel_edit_span_unified_mdi_with_3d<'a>(
    fused: &Pvvep07FusedOutput,
    wt_aa_u8: &[u8],
    del_span: (usize, usize),
    ins_ascii: &[u8],
    phys3d: Option<(&'a [Residue], &'a Indel3dBundle<'a>)>,
) -> f64 {
    let l = fused.seq_len;
    if l == 0 || wt_aa_u8.len() != l {
        return 0.0;
    }
    let span = IndelSpan::new_clamped(del_span.0, del_span.1, l);
    let ins_len = ins_ascii.len();
    if span.is_empty() && (ins_len == 0 || span.start() == 0 || span.start() >= l) {
        return 0.0;
    }
    if span.is_equal_length_replacement(ins_len) {
        return score_equal_length_replacement(fused, wt_aa_u8, span, ins_ascii);
    }

    let window = RegisterShiftWindow::from_policy_physical_nats(fused.indel_reg_policy);
    let need_cond = !span.is_empty() || (!window.is_disabled() && ins_len > 0);
    let views = UnifiedMdiTowerViews::build(fused, wt_aa_u8, need_cond, phys3d);

    let free_energy_nats = if window.is_disabled() || (!span.is_empty() && ins_len > 0) {
        let mut total_nats = 0.0_f64;
        if !span.is_empty() {
            total_nats += views.eval_del_neural_nats(span);
        }
        if ins_len > 0 {
            total_nats += views
                .eval_ins_neural_nats(span, ins_len, &|offset| ascii_to_aa_u8(ins_ascii[offset]));
        }
        if let Some(p3d) = views.phys3d {
            total_nats +=
                p3d.eval_span_nats(span, ins_len, |offset| ascii_to_aa_u8(ins_ascii[offset]));
        }
        total_nats
    } else if span.is_empty() {
        score_unified_mdi_insertion_marginalized_nats(
            &views,
            wt_aa_u8,
            span.start(),
            ins_ascii,
            window,
        )
    } else {
        score_unified_mdi_deletion_marginalized_nats(&views, wt_aa_u8, span, window)
    };

    free_energy_nats / views.sigma_cal_ref_eff
}

// ============================================================================
// Legacy S2 Indel Scorer (Retained Until Wave 3 `RM-185` Gate)
// ============================================================================

fn compute_hopfield_s_tot_f64(hop: &HopfieldGlobalMode, wt_aa_u8: &[u8]) -> Vec<f64> {
    let r = hop.rank;
    let mut s_tot = vec![0.0_f64; r];
    for i in 0..hop.seq_len {
        let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let base = (i * NUM_AA_CHANNELS + usize::from(wt_i)) * r;
        for m in 0..r {
            s_tot[m] += f64::from(hop.w[base + m]);
        }
    }
    s_tot
}

fn score_tower_deletion_span_s2_f64(
    ctx: S2TowerSpanCtx<'_>,
    hop_s_tot: Option<&[f64]>,
    span: IndelSpan,
) -> f64 {
    let tower = ctx.tower;
    let seq_len = tower.seq_len;
    let k = tower.k_neighbors;
    let inv_sigma = ctx.inv_sigma_f64();
    let ds = span.start();
    let de = span.end().min(seq_len);
    let mut del_hmm_ll = 0.0_f64;
    let mut potts_e_sum = 0.0_f64;
    let mut internal_j_sum = 0.0_f64;

    for i in ds..de {
        let w_i = f64::from(ctx.site_weights[i]);
        if w_i != 0.0_f64 {
            let hmm_logit = if i == ds {
                f64::from(tower.indel_hmm_logits[i][0])
            } else {
                f64::from(tower.indel_hmm_logits[i][1])
            };
            del_hmm_ll += w_i * log_sigmoid_f64(hmm_logit);
        }

        let wt_i = ctx.wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let wi = usize::from(wt_i);
        potts_e_sum += w_i * f64::from(tower.h_i[i][wi]);
        let row_e = i * k;
        for s in 0..k {
            if !tower.graph.edge_mask[row_e + s] {
                continue;
            }
            let j = tower.graph.nbr_idx[row_e + s] as usize;
            if j >= seq_len {
                continue;
            }
            let wt_j = ctx.wt_aa_u8.get(j).copied().unwrap_or(20);
            if usize::from(wt_j) >= NUM_AA_CHANNELS {
                continue;
            }
            let j_val = f64::from(tower.j_ij[(row_e + s) * 400 + wi * 20 + usize::from(wt_j)]);
            if j >= ds && j < de {
                let w_ij = f64::midpoint(w_i, f64::from(ctx.site_weights[j]));
                potts_e_sum += w_ij * j_val;
                internal_j_sum += w_ij * j_val;
            } else {
                potts_e_sum += w_i * j_val;
            }
        }
    }

    if de < seq_len {
        let w_e = f64::from(ctx.site_weights[de]);
        if w_e != 0.0_f64 {
            del_hmm_ll += w_e * log_sigmoid_f64(-f64::from(tower.indel_hmm_logits[de][1]));
        }
    }

    let mut hop_rem = 0.0_f64;
    if let (Some(hop), Some(s_tot)) = (&tower.hopfield, hop_s_tot) {
        let r = hop.rank;
        for (m, &s_m) in s_tot.iter().enumerate().take(r) {
            let mut d_m = 0.0_f64;
            let mut wd_m = 0.0_f64;
            let mut qw_m = 0.0_f64;
            for i in ds..de {
                let wt_i = ctx.wt_aa_u8.get(i).copied().unwrap_or(20);
                if usize::from(wt_i) >= NUM_AA_CHANNELS {
                    continue;
                }
                let wi = f64::from(hop.w[(i * NUM_AA_CHANNELS + usize::from(wt_i)) * r + m]);
                let sw = f64::from(ctx.site_weights[i]);
                d_m += wi;
                wd_m += sw * wi;
                qw_m += sw * wi * wi;
            }
            hop_rem +=
                f64::from(hop.gamma_eff[m]) * (wd_m * s_m - 0.5_f64 * wd_m * d_m - 0.5_f64 * qw_m);
        }
    }

    del_hmm_ll - (potts_e_sum - 0.5_f64 * internal_j_sum + hop_rem) * inv_sigma
}

fn score_tower_insertion_span_s2_f64(
    ctx: S2TowerSpanCtx<'_>,
    cond_logits: &[[f32; NUM_AA_CHANNELS]],
    prefix: usize,
    ins_aa: &[u8],
) -> f64 {
    let tower = ctx.tower;
    let l = tower.seq_len;
    let ins_len = ins_aa.len();
    if l == 0 || ins_len == 0 {
        return 0.0;
    }
    let left = prefix.saturating_sub(1).min(l - 1);
    let right = prefix.min(l - 1);
    let w_junc = f64::midpoint(
        f64::from(ctx.site_weights[left]),
        f64::from(ctx.site_weights[right]),
    );
    if w_junc == 0.0_f64 {
        return 0.0;
    }

    let logit_mi = f64::from(tower.indel_hmm_logits[left][2]);
    let logit_ii = f64::from(tower.indel_hmm_logits[left][3]);
    let trans_ll = log_sigmoid_f64(logit_mi)
        + ((ins_len - 1) as f64) * log_sigmoid_f64(logit_ii)
        + log_sigmoid_f64(-logit_ii);

    let log_probs = log_softmax_20_f64(&tower.ins_aa_logits[left]);
    let log_num_aa = (NUM_AA_CHANNELS as f64).ln();
    let mut emit_ll = 0.0_f64;
    for &a_u8 in ins_aa {
        let a = usize::from(a_u8);
        if a < NUM_AA_CHANNELS {
            emit_ll += log_probs[a] + log_num_aa;
        }
    }

    let wt_left = usize::from(ctx.wt_aa_u8.get(left).copied().unwrap_or(20));
    let e_left = if wt_left < NUM_AA_CHANNELS {
        f64::from(cond_logits[left][wt_left])
    } else {
        0.0_f64
    };
    let e_right = if right == left {
        e_left
    } else {
        let wt_right = usize::from(ctx.wt_aa_u8.get(right).copied().unwrap_or(20));
        if wt_right < NUM_AA_CHANNELS {
            f64::from(cond_logits[right][wt_right])
        } else {
            0.0_f64
        }
    };
    let e_junc_norm = f64::midpoint(e_left, e_right) * ctx.inv_sigma_f64();
    w_junc * (trans_ll + emit_ll - e_junc_norm)
}

struct S2FusedIndelCaches {
    s3d_hop_s: Option<Vec<f64>>,
    evo_hop_s: Option<Vec<f64>>,
    s3d_cond: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
    evo_cond: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
}

impl S2FusedIndelCaches {
    fn build(fused: &Pvvep07FusedOutput, wt_aa_u8: &[u8], need_ins: bool) -> Self {
        Self {
            s3d_hop_s: fused
                .struct3d
                .as_ref()
                .and_then(|t| t.hopfield.as_ref())
                .map(|h| compute_hopfield_s_tot_f64(h, wt_aa_u8)),
            evo_hop_s: fused
                .evo
                .as_ref()
                .and_then(|t| t.hopfield.as_ref())
                .map(|h| compute_hopfield_s_tot_f64(h, wt_aa_u8)),
            s3d_cond: need_ins
                .then(|| {
                    fused
                        .struct3d
                        .as_ref()
                        .map(|t| compute_pvvep07_tower_cond_logits(t, wt_aa_u8))
                })
                .flatten(),
            evo_cond: need_ins
                .then(|| {
                    fused
                        .evo
                        .as_ref()
                        .map(|t| compute_pvvep07_tower_cond_logits(t, wt_aa_u8))
                })
                .flatten(),
        }
    }

    fn eval_del(&self, fused: &Pvvep07FusedOutput, wt_aa_u8: &[u8], span: IndelSpan) -> f64 {
        let mut sc = 0.0_f64;
        if let (Some(tower), Some(sigma)) = (&fused.struct3d, fused.sigma_3d) {
            let ctx = S2TowerSpanCtx {
                tower,
                sigma,
                rms_min_scale: fused.rms_min_scale,
                site_weights: &fused.alpha_3d,
                wt_aa_u8,
            };
            sc += score_tower_deletion_span_s2_f64(ctx, self.s3d_hop_s.as_deref(), span);
        }
        if let (Some(tower), Some(sigma)) = (&fused.evo, fused.sigma_evo) {
            let ctx = S2TowerSpanCtx {
                tower,
                sigma,
                rms_min_scale: fused.rms_min_scale,
                site_weights: &fused.beta_evo,
                wt_aa_u8,
            };
            sc += score_tower_deletion_span_s2_f64(ctx, self.evo_hop_s.as_deref(), span);
        }
        sc
    }

    fn eval_ins(
        &self,
        fused: &Pvvep07FusedOutput,
        wt_aa_u8: &[u8],
        pref: usize,
        ins_slice: &[u8],
    ) -> f64 {
        let mut sc = 0.0_f64;
        if let (Some(tower), Some(cond), Some(sigma)) =
            (&fused.struct3d, self.s3d_cond.as_deref(), fused.sigma_3d)
        {
            let ctx = S2TowerSpanCtx {
                tower,
                sigma,
                rms_min_scale: fused.rms_min_scale,
                site_weights: &fused.alpha_3d,
                wt_aa_u8,
            };
            sc += score_tower_insertion_span_s2_f64(ctx, cond, pref, ins_slice);
        }
        if let (Some(tower), Some(cond), Some(sigma)) =
            (&fused.evo, self.evo_cond.as_deref(), fused.sigma_evo)
        {
            let ctx = S2TowerSpanCtx {
                tower,
                sigma,
                rms_min_scale: fused.rms_min_scale,
                site_weights: &fused.beta_evo,
                wt_aa_u8,
            };
            sc += score_tower_insertion_span_s2_f64(ctx, cond, pref, ins_slice);
        }
        sc
    }
}

fn score_s2_deletion_marginalized(
    fused: &Pvvep07FusedOutput,
    caches: &S2FusedIndelCaches,
    wt_aa_u8: &[u8],
    single_delta_e: &[[f32; NUM_AA_CHANNELS]],
    span0: IndelSpan,
    window: RegisterShiftWindow,
) -> f64 {
    let l = fused.seq_len;
    let radius = window.radius_isize();
    let mut cand_scores = [0.0_f64; PVVEP07_MAX_INDEL_REG_HALF_WIN * 2 + 1];
    let mut n_cands = 0usize;
    for delta in -radius..=radius {
        let Some(shifted) = span0.shifted(delta, l) else {
            continue;
        };
        let sub_cost = deletion_register_shift_sub_cost_with(wt_aa_u8, span0, delta, |pos, alt| {
            f64::from(single_delta_e[pos][alt])
        });
        cand_scores[n_cands] = caches.eval_del(fused, wt_aa_u8, shifted) + sub_cost;
        n_cands += 1;
    }
    window.marginalize_f64(&cand_scores[..n_cands])
}

fn score_s2_insertion_marginalized(
    fused: &Pvvep07FusedOutput,
    caches: &S2FusedIndelCaches,
    wt_aa_u8: &[u8],
    single_delta_e: &[[f32; NUM_AA_CHANNELS]],
    ds0: usize,
    ins_aa: &[u8],
    window: RegisterShiftWindow,
) -> f64 {
    let l = fused.seq_len;
    let ins_len = ins_aa.len();
    let radius = window.radius_isize();
    let mut mut_aa = Vec::with_capacity(l + ins_len);
    mut_aa.extend_from_slice(&wt_aa_u8[..ds0]);
    mut_aa.extend_from_slice(ins_aa);
    mut_aa.extend_from_slice(&wt_aa_u8[ds0..l]);

    let mut cand_scores = [0.0_f64; PVVEP07_MAX_INDEL_REG_HALF_WIN * 2 + 1];
    let mut n_cands = 0usize;
    for delta in -radius..=radius {
        let Some(p) = ds0.checked_add_signed(delta) else {
            continue;
        };
        if p > l {
            continue;
        }
        let sub_cost = insertion_register_shift_sub_cost_with(
            wt_aa_u8,
            ds0,
            ins_len,
            delta,
            |idx| mut_aa[idx],
            |pos, alt| f64::from(single_delta_e[pos][alt]),
        );
        cand_scores[n_cands] =
            caches.eval_ins(fused, wt_aa_u8, p, &mut_aa[p..p + ins_len]) + sub_cost;
        n_cands += 1;
    }
    window.marginalize_f64(&cand_scores[..n_cands])
}

/// Full `S2` / `UnifiedMdi` thermodynamic indel scorer dispatching on `fused.default_indel_mode`.
#[must_use]
pub fn score_pvvep07_indel_edit(
    fused: &Pvvep07FusedOutput,
    wt_aa_u8: &[u8],
    wt_ascii: &[u8],
    mut_ascii: &[u8],
) -> f64 {
    score_pvvep07_indel_edit_with_mode(
        fused,
        wt_aa_u8,
        wt_ascii,
        mut_ascii,
        fused.default_indel_mode,
    )
}

/// Explicit-mode variant of [`score_pvvep07_indel_edit`] allowing callers (such as `score-dms
/// --vep-indel-mode`) to override the header's `default_indel_mode` cleanly.
#[must_use]
pub fn score_pvvep07_indel_edit_with_mode(
    fused: &Pvvep07FusedOutput,
    wt_aa_u8: &[u8],
    wt_ascii: &[u8],
    mut_ascii: &[u8],
    mode: Pvvep07DefaultIndelMode,
) -> f64 {
    let l = fused.seq_len;
    if l == 0 || wt_ascii.len() != l {
        return 0.0;
    }
    let (span, ins_slice) = IndelSpan::from_ascii_diff(wt_ascii, mut_ascii);
    score_pvvep07_indel_edit_span_with_mode(
        fused,
        wt_aa_u8,
        (span.start(), span.end()),
        ins_slice,
        mode,
    )
}

/// Evaluates an indel edit at an explicit 0-based `[ds0..de0)` WT deletion span with replacement
/// ASCII residues `ins_ascii`, dispatching on `fused.default_indel_mode`.
#[must_use]
pub fn score_pvvep07_indel_edit_span(
    fused: &Pvvep07FusedOutput,
    wt_aa_u8: &[u8],
    del_span: (usize, usize),
    ins_ascii: &[u8],
) -> f64 {
    score_pvvep07_indel_edit_span_with_mode(
        fused,
        wt_aa_u8,
        del_span,
        ins_ascii,
        fused.default_indel_mode,
    )
}

/// Explicit-mode variant of [`score_pvvep07_indel_edit_span`].
#[must_use]
pub fn score_pvvep07_indel_edit_span_with_mode(
    fused: &Pvvep07FusedOutput,
    wt_aa_u8: &[u8],
    del_span: (usize, usize),
    ins_ascii: &[u8],
    mode: Pvvep07DefaultIndelMode,
) -> f64 {
    if mode == Pvvep07DefaultIndelMode::UnifiedMdi {
        return score_pvvep07_indel_edit_span_unified_mdi(fused, wt_aa_u8, del_span, ins_ascii);
    }
    let l = fused.seq_len;
    if l == 0 || wt_aa_u8.len() != l {
        return 0.0;
    }
    let span = IndelSpan::new_clamped(del_span.0, del_span.1, l);
    let ins_len = ins_ascii.len();
    if span.is_empty() && ins_len == 0 {
        return 0.0;
    }
    if span.is_equal_length_replacement(ins_len) {
        return score_equal_length_replacement(fused, wt_aa_u8, span, ins_ascii);
    }

    let single_delta_e = &fused.fused_single_de;
    let ins_aa: Vec<u8> = ins_ascii.iter().map(|&ch| ascii_to_aa_u8(ch)).collect();
    let caches = S2FusedIndelCaches::build(fused, wt_aa_u8, ins_len > 0);
    let window = RegisterShiftWindow::from_policy(fused.indel_reg_policy);

    if window.is_disabled() || (!span.is_empty() && ins_len > 0) {
        let mut sc = 0.0_f64;
        if !span.is_empty() {
            sc += caches.eval_del(fused, wt_aa_u8, span);
        }
        if ins_len > 0 {
            sc += caches.eval_ins(fused, wt_aa_u8, span.start(), &ins_aa);
        }
        return sc;
    }

    if span.is_empty() {
        score_s2_insertion_marginalized(
            fused,
            &caches,
            wt_aa_u8,
            single_delta_e,
            span.start(),
            &ins_aa,
            window,
        )
    } else {
        score_s2_deletion_marginalized(fused, &caches, wt_aa_u8, single_delta_e, span, window)
    }
}
