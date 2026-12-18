//! Typed Affine Indel & `UnifiedMdi` 3-Way Simplex Scorer (`pvault_core::biophysics::pvvep::indel_scoring`,
//! `INV-V70-SIMPLEX-MDI-1`, `INV-V70-UNIT-HOMOGENEITY-1`, `INV-V70-INDEL-SSOT-1`,
//! `INV-W25-INS-EMIT-BOUND-1`, `INV-W25-UMDI-NAT-HOMOGENEITY-2`, `INV-W25-UMDI-BOLTZMANN-BETA1-3`,
//! `INV-W26-DURBIN-FORWARD-LSE-1`, `INV-W26-SINGLE-PVVEP07-INDEL-ENGINE-2`,
//! `INV-W27-SEMI-GLOBAL-TERMINAL-INS-1`, `INV-W27-UNIFIED-DELINS-FORWARD-2`,
//! `INV-W27-EXACT-POTTS-SHIFT-HAMILTONIAN-3`).
//!
//! Replaces raw span/window tuples and magic channel indexing with closed domain types
//! ([`IndelSpan`], [`RegisterShiftWindow`], [`IndelTransitionSimplex`]). `UnifiedMdi` is the sole
//! `PVVEP07` indel scoring engine:
//! - Outgoing Match-state transitions form an exact 3-way softmax simplex
//!   `(p_MM, p_MD, p_MI)` with reference logit `z_MM = 0` (`p_MM + p_MD + p_MI == 1.0`).
//! - Insertion AA emission log-odds use the exact bounded uniform 20-AA reference
//!   `log_probs[a] + ln(20)` (`<= +ln(20) ~= +2.996 nats`).
//! - All candidate free-energy terms—HMM transitions, Potts WT margins and internal `J_ij` /
//!   Hopfield corrections (`/ T_t`), pure-3D structural prior (`* fusion_indel_phys3d_alpha`), and
//!   exact compensating substitution Hamiltonians (`single-site + M x M epistasis - M x D coupling
//!   removal`, divided by `T_t`)—are evaluated in homogeneous calibrated physical `T = 1.0` nats,
//!   marginalized via exact Durbin (1998) Profile-HMM Forward `log_sum_exp` (`ln sum_k exp(E_k)`)
//!   at exact thermodynamic inverse temperature `beta = 1.0 nat^-1` (zero `/ K` division), and
//!   divided once by `sigma_cal_ref_nats()` after marginalization to emit cross-gene unit-RMS z-units.
//! - Pure terminal insertions (`del_len == 0 && (ds0 == 0 || ds0 >= seq_len)`) abstain (`0.0`),
//!   while near-terminal insertion marginalization admits semi-global Durbin N/C overhang states
//!   (`p == 0` iff `has_span_evidence(0, ds0)`, `p == seq_len` iff `has_span_evidence(ds0, seq_len)`),
//!   preserving sequence-identity invariance on terminal repeats and physical tail extrusion while
//!   blocking escape into unmodeled N/C IDR gaps.
//! - Mixed `delins` (`del_len != ins_len`, both `> 0`) marginalizes single-gap net deletions or
//!   internal net insertions via Durbin Forward `log_sum_exp` with exact `O(del_len)` / `O(1)`-space
//!   prefix-suffix minimum-mismatch placement anchored on modeled gap evidence.
//! - Insertions omit `- c_junc` (flanking WT residues are not deleted during an insertion).

use super::fusion::{Pvvep07FusedOutput, sanitize_potts_temp, score_pvvep07_multi_mutant};
use super::kernel::log_sigmoid_f64;
use super::kernel_v2::{Pvvep07TowerOutput, compute_pvvep07_tower_cond_logits};
use super::pvvep08_fusion::{
    Pvvep08FusedOutput, compute_pvvep08_tower_cond_w_f64, eval_sqrtw_mm_epistasis_raw_nats_f64,
};
use super::types::{
    IndelRegisterPolicy, NUM_AA_CHANNELS, PVVEP07_MAX_INDEL_REG_HALF_WIN,
    PVVEP07_NUM_INDEL_HMM_CHANNELS, PVVEP07_UNIFIED_MDI_PHYSICAL_BETA_NATS,
};
use crate::epistasis::{
    Indel3dBundle, Pvvep08IndelPhysMode, score_pure_3d_indel_phys_nats_with_mode,
};
use crate::types::Residue;
use std::borrow::Cow;

/// Symmetric logit clamp preserving exact `f64` simplex conservation (`p_MM + p_MD + p_MI == 1.0`)
/// while eliminating `NaN` / `±Inf` underflow on extreme raw logits.
const INDEL_LOGIT_CLAMP_ABS: f64 = 20.0;

/// Maximum `min(del_len, ins_len)` threshold for exhaustive local `delins` placement sweeps
/// (`INV-W27-UNIFIED-DELINS-FORWARD-2`). Above this threshold, edits represent distant compound
/// `sub + indel` pairs and sweep `[p_ev - R ..= p_ev + R]` around the `O(del_len)` min-mismatch anchor.
const LOCAL_DELINS_MAX_MIN_LEN: usize = 32;

/// Maximum stack-allocated candidate count across all pure indel and local `delins` sweeps
/// (`32 + 2 * 16 + 1 = 65` entries = `520 B` on stack, zero heap allocation).
const MAX_DELINS_CANDS: usize = LOCAL_DELINS_MAX_MIN_LEN + 2 * PVVEP07_MAX_INDEL_REG_HALF_WIN + 1;

/// Inline stack capacity for surviving compensating substitutions `M_p` before spilling to `Vec`.
const SUB_STACK_CAP: usize = 64;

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

/// Validated Durbin (1998) Profile-HMM Forward register-shift marginalization window for
/// `UnifiedMdi` indel frame ambiguity (`INV-W25-UMDI-BOLTZMANN-BETA1-3`,
/// `INV-W26-DURBIN-FORWARD-LSE-1`).
///
/// Structurally omits any mutable `beta` field so non-physical inverse temperatures (`beta != 1.0`)
/// are unrepresentable at compile time.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct RegisterShiftWindow {
    half_window: u8,
}

impl RegisterShiftWindow {
    /// Builds a bounded register-shift window for `UnifiedMdi` in calibrated physical `T = 1.0`
    /// nats (`INV-W25-UMDI-BOLTZMANN-BETA1-3`, `INV-W26-DURBIN-FORWARD-LSE-1`).
    ///
    /// Preserves `half_window` from [`IndelRegisterPolicy`] while enforcing exact thermodynamic
    /// inverse temperature `beta = 1.0 nat^-1` (`PVVEP07_UNIFIED_MDI_PHYSICAL_BETA_NATS`), so
    /// legacy `.pvvep` headers storing `indel_reg_beta = 0.5` remain cleanly loadable without
    /// introducing a non-physical `beta_eff != 1.0` into `UnifiedMdi`.
    #[inline]
    #[must_use]
    pub fn from_policy_physical_nats(policy: IndelRegisterPolicy) -> Self {
        let IndelRegisterPolicy::BoltzmannMarginalized { half_window, .. } = policy;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "PVVEP07_MAX_INDEL_REG_HALF_WIN (16) fits losslessly in u8"
        )]
        let hw = usize::from(half_window).min(PVVEP07_MAX_INDEL_REG_HALF_WIN) as u8;
        Self { half_window: hw }
    }

    #[inline]
    #[must_use]
    pub const fn half_window(self) -> u8 {
        self.half_window
    }

    /// Exact physical inverse temperature (`1.0 nat^-1`).
    #[inline]
    #[must_use]
    pub const fn beta(self) -> f64 {
        PVVEP07_UNIFIED_MDI_PHYSICAL_BETA_NATS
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

    /// Computes exact stabilized Durbin (1998) Profile-HMM Forward `log_sum_exp`:
    /// `ln(sum_{k=1..K} exp(s_k)) = m_max + ln(sum_{k=1..K} exp(s_k - m_max))`
    /// at exact physical inverse temperature `beta = 1.0 nat^-1` (zero `/ K` division).
    ///
    /// Edge-case guarantees:
    /// - Empty slice returns `0.0`.
    /// - Singleton slice returns `cand_scores[0]` with exact `0 ULP` identity.
    /// - Any `NaN` propagates `NaN`; all `-Inf` returns `-Inf`; any `+Inf` (no `NaN`) returns `+Inf`.
    #[must_use]
    pub fn marginalize_f64(self, cand_scores: &[f64]) -> f64 {
        let _ = self;
        match cand_scores {
            [] => 0.0,
            [only] => *only,
            _ => {
                let mut m_max = f64::NEG_INFINITY;
                for &s in cand_scores {
                    if s.is_nan() {
                        return f64::NAN;
                    }
                    if s > m_max {
                        m_max = s;
                    }
                }
                if !m_max.is_finite() {
                    return m_max;
                }
                let sum_exp: f64 = cand_scores.iter().map(|&s| (s - m_max).exp()).sum();
                m_max + sum_exp.ln()
            }
        }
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
fn zero_sum_wt_margin_nats_from_f64(logits: &[f64; NUM_AA_CHANNELS], aa: usize) -> f64 {
    if !logits.iter().all(|v| v.is_finite()) {
        return 0.0;
    }
    let sum: f64 = logits.iter().sum();
    let mean = sum * (1.0_f64 / (NUM_AA_CHANNELS as f64));
    logits[aa] - mean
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

/// Zero-allocation virtual view over the conceptual mutant sequence of length
/// `L - span.len() + ins_ascii.len()` (`INV-W27-HARDWARE-RESOURCE-4`).
#[derive(Copy, Clone)]
struct MutSeqView<'a> {
    wt_aa_u8: &'a [u8],
    span: IndelSpan,
    ins_ascii: &'a [u8],
}

impl MutSeqView<'_> {
    #[inline]
    fn aa_at(self, idx: usize) -> u8 {
        let ds0 = self.span.start();
        let ins_len = self.ins_ascii.len();
        if idx < ds0 {
            self.wt_aa_u8[idx]
        } else if idx < ds0 + ins_len {
            ascii_to_aa_u8(self.ins_ascii[idx - ds0])
        } else {
            self.wt_aa_u8[self.span.end() + (idx - ds0 - ins_len)]
        }
    }
}

/// Stack-first arena storing strictly ascending, disjoint surviving canonical substitutions
/// `M_p = [(pos, alt_aa)]` (`INV-W27-HARDWARE-RESOURCE-4`). Keeps `heap` empty (`0 B` allocated)
/// for all standard indels and local `delins` (`|M_p| <= 64`) and spills transparently when `> 64`.
struct SmallSubList {
    inline: [(usize, u8); SUB_STACK_CAP],
    inline_len: usize,
    heap: Vec<(usize, u8)>,
}

impl SmallSubList {
    #[inline]
    const fn new() -> Self {
        Self {
            inline: [(0, 0); SUB_STACK_CAP],
            inline_len: 0,
            heap: Vec::new(),
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.inline_len = 0;
        self.heap.clear();
    }

    #[inline]
    fn push(&mut self, item: (usize, u8)) {
        if !self.heap.is_empty() {
            self.heap.push(item);
        } else if self.inline_len < SUB_STACK_CAP {
            self.inline[self.inline_len] = item;
            self.inline_len += 1;
        } else {
            self.heap.reserve(SUB_STACK_CAP * 2);
            self.heap.extend_from_slice(&self.inline);
            self.heap.push(item);
        }
    }

    #[inline]
    fn push_if_canonical_diff(&mut self, wt_aa_u8: &[u8], pos: usize, alt_aa: u8) {
        let wt = wt_aa_u8[pos];
        if usize::from(alt_aa) < NUM_AA_CHANNELS
            && usize::from(wt) < NUM_AA_CHANNELS
            && wt != alt_aa
        {
            self.push((pos, alt_aa));
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(usize, u8)] {
        if self.heap.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            self.heap.as_slice()
        }
    }
}

/// Closed 2-variant placement plan for mixed `delins` (`INV-W27-UNIFIED-DELINS-FORWARD-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DelinsPlacementPlan {
    /// At least one minimum-mismatch placement sits in a modeled region; marginalize strictly
    /// over gap-evidenced placements in `p_lo..=p_hi`.
    ModeledSweep { p_lo: usize, p_hi: usize },
    /// No minimum-mismatch placement has gap evidence (gap sits in an unmodeled IDR); evaluate
    /// strictly the single `p_best` alignment iff `M_{p_best}` carries modeled substitution evidence.
    UnmodeledGapFallback { p_best: usize },
}

/// Populates `out` with surviving canonical substitutions `M_p` induced by a signed pure-deletion
/// register shift `delta` around `span0`, in strictly ascending `pos` order.
fn fill_pure_del_shift_subs(
    wt_aa_u8: &[u8],
    span0: IndelSpan,
    delta: isize,
    out: &mut SmallSubList,
) {
    out.clear();
    if delta > 0 {
        #[expect(clippy::cast_sign_loss, reason = "delta > 0 checked immediately above")]
        let shift = delta as usize;
        for t in 0..shift {
            out.push_if_canonical_diff(wt_aa_u8, span0.start() + t, wt_aa_u8[span0.end() + t]);
        }
    } else if delta < 0 {
        #[expect(
            clippy::cast_sign_loss,
            reason = "-delta > 0 checked immediately above"
        )]
        let k_sh = (-delta) as usize;
        for t in 0..k_sh {
            out.push_if_canonical_diff(
                wt_aa_u8,
                span0.end() - k_sh + t,
                wt_aa_u8[span0.start() - k_sh + t],
            );
        }
    }
}

/// Populates `out` with surviving canonical substitutions `M_p` induced by a signed pure-insertion
/// register shift `delta` around `ds0`, in strictly ascending `pos` order.
fn fill_pure_ins_shift_subs(mut_view: MutSeqView<'_>, delta: isize, out: &mut SmallSubList) {
    out.clear();
    let ds0 = mut_view.span.start();
    let ins_len = mut_view.ins_ascii.len();
    if delta > 0 {
        #[expect(clippy::cast_sign_loss, reason = "delta > 0 checked immediately above")]
        let shift = delta as usize;
        for t in 0..shift {
            let pos = ds0 + t;
            out.push_if_canonical_diff(mut_view.wt_aa_u8, pos, mut_view.aa_at(ds0 + t));
        }
    } else if delta < 0 {
        #[expect(
            clippy::cast_sign_loss,
            reason = "-delta > 0 checked immediately above"
        )]
        let k_sh = (-delta) as usize;
        for t in 0..k_sh {
            let pos = ds0 - k_sh + t;
            out.push_if_canonical_diff(
                mut_view.wt_aa_u8,
                pos,
                mut_view.aa_at(ds0 - k_sh + ins_len + t),
            );
        }
    }
}

/// Populates `out` with surviving canonical substitutions `M_p` for a net-deletion `delins`
/// candidate placing pure deletion `D_p = [p .. p + net_del)`, in strictly ascending `pos` order.
fn fill_net_del_subs(mut_view: MutSeqView<'_>, p: usize, net_del: usize, out: &mut SmallSubList) {
    out.clear();
    let lo = p.min(mut_view.span.start());
    for pos in lo..p {
        out.push_if_canonical_diff(mut_view.wt_aa_u8, pos, mut_view.aa_at(pos));
    }
    let del_end = p + net_del;
    let hi = del_end.max(mut_view.span.end());
    for pos in del_end..hi {
        out.push_if_canonical_diff(mut_view.wt_aa_u8, pos, mut_view.aa_at(pos - net_del));
    }
}

/// Populates `out` with surviving canonical substitutions `M_p` for a net-insertion `delins`
/// candidate placing internal pure insertion at `p in 1..L`, in strictly ascending `pos` order.
fn fill_net_ins_subs(mut_view: MutSeqView<'_>, p: usize, net_ins: usize, out: &mut SmallSubList) {
    out.clear();
    let lo = p.min(mut_view.span.start());
    for pos in lo..p {
        out.push_if_canonical_diff(mut_view.wt_aa_u8, pos, mut_view.aa_at(pos));
    }
    let hi = p.max(mut_view.span.end());
    for pos in p..hi {
        out.push_if_canonical_diff(mut_view.wt_aa_u8, pos, mut_view.aa_at(pos + net_ins));
    }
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

/// Exact Site 3 `PVVEP08` `sqrt(w_i w_j)` deletion span score in calibrated `T = 1.0` physical nats:
/// - Keeps `w_i *` on 1-body `indel_hmm` transitions.
/// - Omits outer `w_i *` on `cond_w[i]` (already weighted in Pass 2).
/// - Uses `sqrt(w_i w_j)` on `internal_j`.
/// - Adds net `+0.5 * sum_m gamma_m * (sw_d_m^2 - w_sq_m)` directly to `delta_emit_raw`.
fn score_tower_deletion_span_v8_sqrtw_nats_f64(
    ctx: UnifiedMdiTowerCtx<'_>,
    cond_w: &[[f64; NUM_AA_CHANNELS]],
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

    let mut delta_trans_nats = 0.0_f64;
    for i in ds..de {
        let w_i = f64::from(ctx.site_weights[i]);
        if !w_i.is_finite() || w_i <= 0.0_f64 {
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
        if w_e.is_finite() && w_e > 0.0_f64 {
            let simplex = IndelTransitionSimplex::from_raw_logits(tower.indel_hmm_logits[de]);
            delta_trans_nats += w_e * simplex.del_close_log_odds();
        }
    }

    let mut emit_wt_sum_nats = 0.0_f64;
    let mut internal_j_sum_nats = 0.0_f64;
    for i in ds..de {
        let wt_i = ctx.wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let wi = usize::from(wt_i);
        let w_i = f64::from(ctx.site_weights[i]);
        if !w_i.is_finite() || w_i <= 0.0_f64 {
            continue;
        }
        emit_wt_sum_nats += zero_sum_wt_margin_nats_from_f64(&cond_w[i], wi);
        let sw_i = w_i.sqrt();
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
            let w_j = f64::from(ctx.site_weights[j]);
            if !w_j.is_finite() || w_j <= 0.0_f64 {
                continue;
            }
            let w_ij = sw_i * w_j.sqrt();
            let j_val = f64::from(tower.j_ij[(row_e + s) * 400 + wi * 20 + usize::from(wt_j)]);
            internal_j_sum_nats += w_ij * j_val;
        }
    }

    let mut hop_internal_nats = 0.0_f64;
    if let Some(hop) = &tower.hopfield
        && (de - ds) >= 2
    {
        let r = hop.rank;
        for m in 0..r {
            let mut sw_d_m = 0.0_f64;
            let mut w_sq_m = 0.0_f64;
            for i in ds..de {
                let wt_i = ctx.wt_aa_u8.get(i).copied().unwrap_or(20);
                if usize::from(wt_i) >= NUM_AA_CHANNELS {
                    continue;
                }
                let w_i = f64::from(ctx.site_weights[i]);
                if !w_i.is_finite() || w_i <= 0.0_f64 {
                    continue;
                }
                let val = f64::from(hop.w[(i * NUM_AA_CHANNELS + usize::from(wt_i)) * r + m]);
                sw_d_m = w_i.sqrt().mul_add(val, sw_d_m);
                w_sq_m = (w_i * val).mul_add(val, w_sq_m);
            }
            hop_internal_nats += 0.5_f64 * f64::from(hop.gamma_eff[m]) * (sw_d_m * sw_d_m - w_sq_m);
        }
    }

    let delta_emit_raw = -emit_wt_sum_nats + 0.5_f64 * internal_j_sum_nats + hop_internal_nats;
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

#[inline]
fn borrow_or_compute_v8_tower_cond_w<'a>(
    cached_wt_aa: &[u8],
    cached_cond_w: Option<&'a [[f64; NUM_AA_CHANNELS]]>,
    tower: &Pvvep07TowerOutput,
    wt_aa_u8: &[u8],
    site_weights: &[f32],
) -> Cow<'a, [[f64; NUM_AA_CHANNELS]]> {
    if cached_wt_aa == wt_aa_u8
        && let Some(cond_w) = cached_cond_w
        && cond_w.len() == tower.seq_len
    {
        return Cow::Borrowed(cond_w);
    }
    Cow::Owned(compute_pvvep08_tower_cond_w_f64(
        tower,
        wt_aa_u8,
        site_weights,
    ))
}

enum UnifiedMdiCondView<'a> {
    V7Midpoint(Option<Cow<'a, [[f32; NUM_AA_CHANNELS]]>>),
    V8SqrtW(Option<Cow<'a, [[f64; NUM_AA_CHANNELS]]>>),
}

struct UnifiedMdiTowerSlot<'a> {
    ctx: UnifiedMdiTowerCtx<'a>,
    cond: UnifiedMdiCondView<'a>,
}

impl UnifiedMdiTowerSlot<'_> {
    /// Exact single-site conditional sum + `M x M` pairwise `J_ij` & low-rank Hopfield epistasis
    /// in raw (pre-`/ T_t`) Potts nats (`INV-W27-EXACT-POTTS-SHIFT-HAMILTONIAN-3`,
    /// `INV-V80-CONVEX-LOP-SQRTW-HAMILTONIAN-5` Sites 4 & 5).
    fn eval_subs_and_mm_raw_nats(&self, subs: &[(usize, u8)]) -> f64 {
        if subs.is_empty() {
            return 0.0;
        }
        match &self.cond {
            UnifiedMdiCondView::V7Midpoint(cond_opt) => {
                let Some(cond) = cond_opt.as_deref() else {
                    return 0.0;
                };
                let mut total = 0.0_f64;
                let mut n_active = 0usize;
                for &(pos, alt_u8) in subs {
                    let wt_u8 = self.ctx.wt_aa_u8.get(pos).copied().unwrap_or(20);
                    let alt_aa = usize::from(alt_u8);
                    let wt_aa = usize::from(wt_u8);
                    if pos >= cond.len()
                        || alt_aa >= NUM_AA_CHANNELS
                        || wt_aa >= NUM_AA_CHANNELS
                        || wt_aa == alt_aa
                    {
                        continue;
                    }
                    let w_p = f64::from(self.ctx.site_weights[pos]);
                    if w_p == 0.0_f64 {
                        continue;
                    }
                    n_active += 1;
                    let diff = f64::from(cond[pos][alt_aa]) - f64::from(cond[pos][wt_aa]);
                    if diff.is_finite() {
                        total += w_p * diff;
                    }
                }
                if n_active >= 2 {
                    total += self.eval_mm_epistasis_raw_nats(subs);
                }
                total
            }
            UnifiedMdiCondView::V8SqrtW(cond_opt) => {
                let Some(cond_w) = cond_opt.as_deref() else {
                    return 0.0;
                };
                let mut total = 0.0_f64;
                let mut n_active = 0usize;
                for &(pos, alt_u8) in subs {
                    let wt_u8 = self.ctx.wt_aa_u8.get(pos).copied().unwrap_or(20);
                    let alt_aa = usize::from(alt_u8);
                    let wt_aa = usize::from(wt_u8);
                    if pos >= cond_w.len()
                        || alt_aa >= NUM_AA_CHANNELS
                        || wt_aa >= NUM_AA_CHANNELS
                        || wt_aa == alt_aa
                    {
                        continue;
                    }
                    let w_p = f64::from(self.ctx.site_weights[pos]);
                    if !w_p.is_finite() || w_p <= 0.0_f64 {
                        continue;
                    }
                    n_active += 1;
                    let diff = cond_w[pos][alt_aa] - cond_w[pos][wt_aa];
                    if diff.is_finite() {
                        total += diff;
                    }
                }
                if n_active >= 2 {
                    total += eval_sqrtw_mm_epistasis_raw_nats_f64(
                        self.ctx.tower,
                        self.ctx.site_weights,
                        self.ctx.wt_aa_u8,
                        subs,
                    );
                }
                total
            }
        }
    }

    /// Exact `M x M` pairwise `J_ij` + `O(|M_act| * R)` Hopfield epistasis in raw Potts nats.
    fn eval_mm_epistasis_raw_nats(&self, subs: &[(usize, u8)]) -> f64 {
        let tower = self.ctx.tower;
        let k = tower.k_neighbors;
        let mut j_epi = 0.0_f64;
        for &(pos_i, m_i_u8) in subs {
            let w_i = f64::from(self.ctx.site_weights[pos_i]);
            if w_i == 0.0_f64 {
                continue;
            }
            let wt_i = usize::from(self.ctx.wt_aa_u8[pos_i]);
            let m_i = usize::from(m_i_u8);
            let row_e = pos_i * k;
            for s in 0..k {
                if !tower.graph.edge_mask[row_e + s] {
                    continue;
                }
                let pos_j = tower.graph.nbr_idx[row_e + s] as usize;
                if pos_j == pos_i {
                    continue;
                }
                let Ok(idx_j) = subs.binary_search_by_key(&pos_j, |&(p, _)| p) else {
                    continue;
                };
                let w_j = f64::from(self.ctx.site_weights[pos_j]);
                if w_j == 0.0_f64 {
                    continue;
                }
                let wt_j = usize::from(self.ctx.wt_aa_u8[pos_j]);
                let m_j = usize::from(subs[idx_j].1);
                let w_ij = f64::midpoint(w_i, w_j);
                let j_base = (row_e + s) * 400;
                let d_ep = f64::from(tower.j_ij[j_base + m_i * 20 + m_j])
                    - f64::from(tower.j_ij[j_base + m_i * 20 + wt_j])
                    - f64::from(tower.j_ij[j_base + wt_i * 20 + m_j])
                    + f64::from(tower.j_ij[j_base + wt_i * 20 + wt_j]);
                j_epi += w_ij * d_ep;
            }
        }
        let mut total = 0.5_f64 * j_epi;

        if let Some(hop) = &tower.hopfield {
            let r = hop.rank;
            let mut hop_epi = 0.0_f64;
            for m in 0..r {
                let mut dw_sum = 0.0_f64;
                let mut w_dw_sum = 0.0_f64;
                let mut w_dw_sq_sum = 0.0_f64;
                for &(pos, alt_u8) in subs {
                    let w_p = f64::from(self.ctx.site_weights[pos]);
                    if w_p == 0.0_f64 {
                        continue;
                    }
                    let wt = usize::from(self.ctx.wt_aa_u8[pos]);
                    let alt = usize::from(alt_u8);
                    let dw = f64::from(hop.w[(pos * NUM_AA_CHANNELS + alt) * r + m])
                        - f64::from(hop.w[(pos * NUM_AA_CHANNELS + wt) * r + m]);
                    dw_sum += dw;
                    w_dw_sum += w_p * dw;
                    w_dw_sq_sum += w_p * dw * dw;
                }
                hop_epi += f64::from(hop.gamma_eff[m]) * (w_dw_sum * dw_sum - w_dw_sq_sum);
            }
            total += 0.5_f64 * hop_epi;
        }
        total
    }

    /// Exact `M x D` deletion-vs-substitution coupling delta in raw Potts nats to be subtracted
    /// from `M`'s WT-conditional logits so deleted sites `j in D` no longer couple to `q in M`
    /// (`INV-W27-EXACT-POTTS-SHIFT-HAMILTONIAN-3`).
    fn eval_md_coupling_raw_nats(&self, span: IndelSpan, subs: &[(usize, u8)]) -> f64 {
        let tower = self.ctx.tower;
        let ds = span.start();
        let de = span.end().min(tower.seq_len);
        let del_len = de.saturating_sub(ds);
        if del_len == 0 || subs.is_empty() {
            return 0.0;
        }
        let k = tower.k_neighbors;
        let mut md_j_sum = 0.0_f64;
        let mut has_active_sub = false;
        for &(pos_q, alt_q_u8) in subs {
            let w_q = f64::from(self.ctx.site_weights[pos_q]);
            if w_q == 0.0_f64 {
                continue;
            }
            has_active_sub = true;
            let wt_q = usize::from(self.ctx.wt_aa_u8[pos_q]);
            let alt_q = usize::from(alt_q_u8);
            let row_e = pos_q * k;
            for s in 0..k {
                if !tower.graph.edge_mask[row_e + s] {
                    continue;
                }
                let j = tower.graph.nbr_idx[row_e + s] as usize;
                if j.wrapping_sub(ds) >= del_len {
                    continue;
                }
                let wt_j = usize::from(self.ctx.wt_aa_u8.get(j).copied().unwrap_or(20));
                if wt_j >= NUM_AA_CHANNELS {
                    continue;
                }
                let j_base = (row_e + s) * 400;
                let dj = f64::from(tower.j_ij[j_base + alt_q * 20 + wt_j])
                    - f64::from(tower.j_ij[j_base + wt_q * 20 + wt_j]);
                md_j_sum += w_q * dj;
            }
        }
        if !has_active_sub {
            return 0.0;
        }
        let mut md_hop_sum = 0.0_f64;
        if let Some(hop) = &tower.hopfield {
            let r = hop.rank;
            for m in 0..r {
                let mut w_dm_sum = 0.0_f64;
                for &(pos_q, alt_q_u8) in subs {
                    let w_q = f64::from(self.ctx.site_weights[pos_q]);
                    if w_q == 0.0_f64 {
                        continue;
                    }
                    let wt_q = usize::from(self.ctx.wt_aa_u8[pos_q]);
                    let alt_q = usize::from(alt_q_u8);
                    let dw = f64::from(hop.w[(pos_q * NUM_AA_CHANNELS + alt_q) * r + m])
                        - f64::from(hop.w[(pos_q * NUM_AA_CHANNELS + wt_q) * r + m]);
                    w_dm_sum += w_q * dw;
                }
                if w_dm_sum == 0.0_f64 {
                    continue;
                }
                let mut d_sum = 0.0_f64;
                for j in ds..de {
                    let wt_j = usize::from(self.ctx.wt_aa_u8.get(j).copied().unwrap_or(20));
                    if wt_j < NUM_AA_CHANNELS {
                        d_sum += f64::from(hop.w[(j * NUM_AA_CHANNELS + wt_j) * r + m]);
                    }
                }
                md_hop_sum += f64::from(hop.gamma_eff[m]) * w_dm_sum * d_sum;
            }
        }
        md_j_sum + md_hop_sum
    }

    /// Site 6 of exact `PVVEP08` `sqrt(w_i w_j)` Hamiltonian: `M x D` coupling delta (`sqrt(w_q w_j)`).
    fn eval_md_coupling_v8_sqrtw_raw_nats(&self, span: IndelSpan, subs: &[(usize, u8)]) -> f64 {
        let tower = self.ctx.tower;
        let ds = span.start();
        let de = span.end().min(tower.seq_len);
        let del_len = de.saturating_sub(ds);
        if del_len == 0 || subs.is_empty() {
            return 0.0;
        }
        let k = tower.k_neighbors;
        let mut md_j_sum = 0.0_f64;
        let mut has_active_sub = false;
        for &(pos_q, alt_q_u8) in subs {
            let w_q = f64::from(self.ctx.site_weights[pos_q]);
            if !w_q.is_finite() || w_q <= 0.0_f64 {
                continue;
            }
            has_active_sub = true;
            let sw_q = w_q.sqrt();
            let wt_q = usize::from(self.ctx.wt_aa_u8[pos_q]);
            let alt_q = usize::from(alt_q_u8);
            let row_e = pos_q * k;
            for s in 0..k {
                if !tower.graph.edge_mask[row_e + s] {
                    continue;
                }
                let j = tower.graph.nbr_idx[row_e + s] as usize;
                if j.wrapping_sub(ds) >= del_len {
                    continue;
                }
                let w_j = f64::from(self.ctx.site_weights[j]);
                if !w_j.is_finite() || w_j <= 0.0_f64 {
                    continue;
                }
                let wt_j = usize::from(self.ctx.wt_aa_u8.get(j).copied().unwrap_or(20));
                if wt_j >= NUM_AA_CHANNELS {
                    continue;
                }
                let j_base = (row_e + s) * 400;
                let dj = f64::from(tower.j_ij[j_base + alt_q * 20 + wt_j])
                    - f64::from(tower.j_ij[j_base + wt_q * 20 + wt_j]);
                md_j_sum += (sw_q * w_j.sqrt()) * dj;
            }
        }
        if !has_active_sub {
            return 0.0;
        }
        let mut md_hop_sum = 0.0_f64;
        if let Some(hop) = &tower.hopfield {
            let r = hop.rank;
            for m in 0..r {
                let mut sw_dm_sum = 0.0_f64;
                for &(pos_q, alt_q_u8) in subs {
                    let w_q = f64::from(self.ctx.site_weights[pos_q]);
                    if !w_q.is_finite() || w_q <= 0.0_f64 {
                        continue;
                    }
                    let wt_q = usize::from(self.ctx.wt_aa_u8[pos_q]);
                    let alt_q = usize::from(alt_q_u8);
                    let dw = f64::from(hop.w[(pos_q * NUM_AA_CHANNELS + alt_q) * r + m])
                        - f64::from(hop.w[(pos_q * NUM_AA_CHANNELS + wt_q) * r + m]);
                    sw_dm_sum = w_q.sqrt().mul_add(dw, sw_dm_sum);
                }
                if sw_dm_sum == 0.0_f64 {
                    continue;
                }
                let mut sw_d_sum = 0.0_f64;
                for j in ds..de {
                    let w_j = f64::from(self.ctx.site_weights[j]);
                    if !w_j.is_finite() || w_j <= 0.0_f64 {
                        continue;
                    }
                    let wt_j = usize::from(self.ctx.wt_aa_u8.get(j).copied().unwrap_or(20));
                    if wt_j < NUM_AA_CHANNELS {
                        sw_d_sum = w_j.sqrt().mul_add(
                            f64::from(hop.w[(j * NUM_AA_CHANNELS + wt_j) * r + m]),
                            sw_d_sum,
                        );
                    }
                }
                md_hop_sum += f64::from(hop.gamma_eff[m]) * sw_dm_sum * sw_d_sum;
            }
        }
        md_j_sum + md_hop_sum
    }

    fn eval_subs_nats(&self, subs: &[(usize, u8)]) -> f64 {
        if subs.is_empty() {
            return 0.0;
        }
        self.eval_subs_and_mm_raw_nats(subs) * self.ctx.inv_potts_temp_f64()
    }

    fn eval_del_and_subs_nats(&self, span: IndelSpan, subs: &[(usize, u8)]) -> f64 {
        let (del_nats, md_raw) = match &self.cond {
            UnifiedMdiCondView::V7Midpoint(cond_opt) => {
                let Some(cond) = cond_opt.as_deref() else {
                    return 0.0;
                };
                let d = score_tower_deletion_span_unified_mdi_nats_f64(self.ctx, cond, span);
                let md = if subs.is_empty() {
                    0.0
                } else {
                    self.eval_md_coupling_raw_nats(span, subs)
                };
                (d, md)
            }
            UnifiedMdiCondView::V8SqrtW(cond_opt) => {
                let Some(cond_w) = cond_opt.as_deref() else {
                    return 0.0;
                };
                let d = score_tower_deletion_span_v8_sqrtw_nats_f64(self.ctx, cond_w, span);
                let md = if subs.is_empty() {
                    0.0
                } else {
                    self.eval_md_coupling_v8_sqrtw_raw_nats(span, subs)
                };
                (d, md)
            }
        };
        if subs.is_empty() {
            return del_nats;
        }
        let subs_raw = self.eval_subs_and_mm_raw_nats(subs);
        del_nats + (subs_raw - md_raw) * self.ctx.inv_potts_temp_f64()
    }
}

#[derive(Copy, Clone)]
struct UnifiedMdiPhys3dCtx<'a> {
    wt_residues: &'a [Residue],
    bundle: &'a Indel3dBundle<'a>,
    alpha_3d: &'a [f32],
    alpha_phys3d: f64,
    mode: Pvvep08IndelPhysMode,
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
            score_pure_3d_indel_phys_nats_with_mode(
                self.wt_residues,
                (span.start(), span.end()),
                &[],
                self.bundle,
                self.alpha_3d,
                self.mode,
            )
        } else if ins_len <= STACK_CAP {
            let mut buf = [Residue::X; STACK_CAP];
            for (idx, slot) in buf.iter_mut().take(ins_len).enumerate() {
                *slot = aa_u8_to_residue(ins_aa_at(idx));
            }
            score_pure_3d_indel_phys_nats_with_mode(
                self.wt_residues,
                (span.start(), span.end()),
                &buf[..ins_len],
                self.bundle,
                self.alpha_3d,
                self.mode,
            )
        } else {
            let buf: Vec<Residue> = (0..ins_len)
                .map(|idx| aa_u8_to_residue(ins_aa_at(idx)))
                .collect();
            score_pure_3d_indel_phys_nats_with_mode(
                self.wt_residues,
                (span.start(), span.end()),
                &buf,
                self.bundle,
                self.alpha_3d,
                self.mode,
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
                Some(UnifiedMdiTowerSlot {
                    ctx,
                    cond: UnifiedMdiCondView::V7Midpoint(cond),
                })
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
                Some(UnifiedMdiTowerSlot {
                    ctx,
                    cond: UnifiedMdiCondView::V7Midpoint(cond),
                })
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
                    mode: Pvvep08IndelPhysMode::C1V721,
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

    /// Builds `PVVEP08` `UnifiedMdi` views gating directly on tower presence (no `Option<sigma_t>`
    /// tuple gate), propagating `site_weights` into the `cond_w` fallback, and gating `indel_3d`
    /// strictly on physical 3D coverage `&fused.c_3d` (`INV-V72-PHYS3D-CONF-1`,
    /// `INV-V80-CONVEX-LOP-SQRTW-HAMILTONIAN-5`).
    fn build_v8(
        fused: &'a Pvvep08FusedOutput,
        wt_aa_u8: &'a [u8],
        need_cond: bool,
        phys3d_input: Option<(&'a [Residue], &'a Indel3dBundle<'a>)>,
    ) -> Self {
        let s3d = fused.struct3d.as_ref().map(|tower| {
            let cond = need_cond.then(|| {
                borrow_or_compute_v8_tower_cond_w(
                    &fused.cached_wt_aa,
                    fused.struct3d_cond_w.as_deref(),
                    tower,
                    wt_aa_u8,
                    &fused.alpha_3d,
                )
            });
            UnifiedMdiTowerSlot {
                ctx: UnifiedMdiTowerCtx {
                    tower,
                    potts_temp: sanitize_potts_temp(fused.s3d_potts_temp),
                    site_weights: &fused.alpha_3d,
                    wt_aa_u8,
                },
                cond: UnifiedMdiCondView::V8SqrtW(cond),
            }
        });
        let evo = fused.evo.as_ref().map(|tower| {
            let cond = need_cond.then(|| {
                borrow_or_compute_v8_tower_cond_w(
                    &fused.cached_wt_aa,
                    fused.evo_cond_w.as_deref(),
                    tower,
                    wt_aa_u8,
                    &fused.beta_evo,
                )
            });
            UnifiedMdiTowerSlot {
                ctx: UnifiedMdiTowerCtx {
                    tower,
                    potts_temp: sanitize_potts_temp(fused.evo_potts_temp),
                    site_weights: &fused.beta_evo,
                    wt_aa_u8,
                },
                cond: UnifiedMdiCondView::V8SqrtW(cond),
            }
        });
        let phys3d = phys3d_input.and_then(|(wt_residues, bundle)| {
            let alpha = f64::from(fused.fusion_indel_phys3d_alpha);
            (alpha > 0.0 && alpha.is_finite() && wt_residues.len() == fused.seq_len).then_some(
                UnifiedMdiPhys3dCtx {
                    wt_residues,
                    bundle,
                    alpha_3d: &fused.c_3d,
                    alpha_phys3d: alpha,
                    mode: fused.indel_phys_mode,
                },
            )
        });
        Self {
            s3d,
            evo,
            phys3d,
            sigma_cal_ref_eff: 1.0_f64,
        }
    }

    #[inline]
    fn has_neural_evidence(&self, lo: usize, hi: usize) -> bool {
        if lo >= hi {
            return false;
        }
        if let Some(slot) = &self.s3d
            && slot.ctx.site_weights[lo..hi].iter().any(|&w| w != 0.0)
        {
            return true;
        }
        if let Some(slot) = &self.evo
            && slot.ctx.site_weights[lo..hi].iter().any(|&w| w != 0.0)
        {
            return true;
        }
        false
    }

    #[inline]
    fn has_phys3d_evidence(&self, lo: usize, hi: usize) -> bool {
        if lo >= hi {
            return false;
        }
        self.phys3d
            .is_some_and(|p3d| p3d.alpha_3d[lo..hi].iter().any(|&w| w != 0.0))
    }

    #[inline]
    fn has_span_evidence(&self, lo: usize, hi: usize) -> bool {
        self.has_neural_evidence(lo, hi) || self.has_phys3d_evidence(lo, hi)
    }

    #[inline]
    fn has_any_sub_neural_evidence(&self, subs: &[(usize, u8)]) -> bool {
        subs.iter()
            .any(|&(pos, _)| self.has_neural_evidence(pos, pos + 1))
    }

    fn eval_subs_nats(&self, subs: &[(usize, u8)]) -> f64 {
        if subs.is_empty() {
            return 0.0;
        }
        let mut sc = 0.0_f64;
        if let Some(slot) = &self.s3d {
            sc += slot.eval_subs_nats(subs);
        }
        if let Some(slot) = &self.evo {
            sc += slot.eval_subs_nats(subs);
        }
        sc
    }

    fn eval_del_and_subs_nats(&self, span: IndelSpan, subs: &[(usize, u8)]) -> f64 {
        let mut sc = 0.0_f64;
        if let Some(slot) = &self.s3d {
            sc += slot.eval_del_and_subs_nats(span, subs);
        }
        if let Some(slot) = &self.evo {
            sc += slot.eval_del_and_subs_nats(span, subs);
        }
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

    fn eval_ins_and_subs_nats<F>(
        &self,
        prefix: usize,
        ins_len: usize,
        ins_aa_at: F,
        subs: &[(usize, u8)],
    ) -> f64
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
        sc + self.eval_subs_nats(subs)
    }
}

fn score_unified_mdi_deletion_marginalized_nats(
    views: &UnifiedMdiTowerViews<'_>,
    wt_aa_u8: &[u8],
    span0: IndelSpan,
    window: RegisterShiftWindow,
) -> f64 {
    let l = wt_aa_u8.len();
    if !views.has_span_evidence(span0.start(), (span0.end() + 1).min(l)) {
        return 0.0;
    }
    if window.is_disabled() {
        return views.eval_del_and_subs_nats(span0, &[]);
    }
    let radius = window.radius_isize();
    let mut cand_nats = [0.0_f64; PVVEP07_MAX_INDEL_REG_HALF_WIN * 2 + 1];
    let mut n_cands = 0usize;
    let mut subs = SmallSubList::new();
    for delta in -radius..=radius {
        let Some(shifted) = span0.shifted(delta, l) else {
            continue;
        };
        if !views.has_span_evidence(shifted.start(), (shifted.end() + 1).min(l)) {
            continue;
        }
        fill_pure_del_shift_subs(wt_aa_u8, span0, delta, &mut subs);
        cand_nats[n_cands] = views.eval_del_and_subs_nats(shifted, subs.as_slice());
        n_cands += 1;
    }
    window.marginalize_f64(&cand_nats[..n_cands])
}

fn score_unified_mdi_insertion_marginalized_nats(
    views: &UnifiedMdiTowerViews<'_>,
    mut_view: MutSeqView<'_>,
    window: RegisterShiftWindow,
) -> f64 {
    let l = mut_view.wt_aa_u8.len();
    let ds0 = mut_view.span.start();
    let ins_len = mut_view.ins_ascii.len();
    if !views.has_span_evidence(ds0 - 1, ds0 + 1) {
        return 0.0;
    }
    if window.is_disabled() {
        return views.eval_ins_and_subs_nats(ds0, ins_len, |o| mut_view.aa_at(ds0 + o), &[]);
    }
    let radius = window.radius_isize();
    let mut cand_nats = [0.0_f64; PVVEP07_MAX_INDEL_REG_HALF_WIN * 2 + 1];
    let mut n_cands = 0usize;
    let mut subs = SmallSubList::new();
    for delta in -radius..=radius {
        let Some(p) = ds0.checked_add_signed(delta) else {
            continue;
        };
        if p > l {
            continue;
        }
        // Semi-global Durbin (1998) N/C overhang states (`INV-W27-SEMI-GLOBAL-TERMINAL-INS-1`):
        // shifting onto `p == 0` or `p == l` extrudes `0..ds0` / `ds0..l` off a modeled free
        // terminus (`0.0` gap-open + exact modeled Potts substitution costs), preserving sequence-
        // identity invariance on terminal repeats while blocking escape into unmodeled N/C gaps.
        let has_ev = if p == 0 {
            views.has_span_evidence(0, ds0)
        } else if p == l {
            views.has_span_evidence(ds0, l)
        } else {
            views.has_span_evidence(p - 1, p + 1)
        };
        if !has_ev {
            continue;
        }
        fill_pure_ins_shift_subs(mut_view, delta, &mut subs);
        cand_nats[n_cands] = views.eval_ins_and_subs_nats(
            p,
            ins_len,
            |offset| mut_view.aa_at(p + offset),
            subs.as_slice(),
        );
        n_cands += 1;
    }
    window.marginalize_f64(&cand_nats[..n_cands])
}

/// Computes the exact `O(del_len)` / `O(1)`-space prefix-suffix minimum-mismatch placement plan
/// for net-deletion `delins` (`del_len > ins_len > 0`, `INV-W27-UNIFIED-DELINS-FORWARD-2`).
fn plan_net_del_delins(
    views: &UnifiedMdiTowerViews<'_>,
    mut_view: MutSeqView<'_>,
    net_del: usize,
    window: RegisterShiftWindow,
) -> DelinsPlacementPlan {
    let wt = mut_view.wt_aa_u8;
    let l = wt.len();
    let ds0 = mut_view.span.start();
    let de0 = mut_view.span.end();
    let ins_len = mut_view.ins_ascii.len();
    let p_min_lo = ds0;
    let p_min_hi = de0 - net_del;

    let mut cur_pref = 0usize;
    let mut cur_suff = (p_min_lo + net_del..de0)
        .filter(|&i| mut_view.aa_at(i - net_del) != wt[i])
        .count();
    let mut gap_ev_count = (p_min_lo..(p_min_lo + net_del + 1).min(l))
        .filter(|&i| views.has_span_evidence(i, i + 1))
        .count();

    let mut best_cost = usize::MAX;
    let mut p_best = p_min_lo;
    let mut p_best_ev: Option<usize> = None;

    for p in p_min_lo..=p_min_hi {
        let cost = cur_pref + cur_suff;
        let has_ev = gap_ev_count > 0;
        if cost < best_cost {
            best_cost = cost;
            p_best = p;
            p_best_ev = has_ev.then_some(p);
        } else if cost == best_cost && p_best_ev.is_none() && has_ev {
            p_best_ev = Some(p);
        }
        if p < p_min_hi {
            if mut_view.aa_at(p) != wt[p] {
                cur_pref += 1;
            }
            if mut_view.aa_at(p) != wt[p + net_del] {
                cur_suff -= 1;
            }
            if views.has_span_evidence(p, p + 1) {
                gap_ev_count -= 1;
            }
            let enter = p + net_del + 1;
            if enter < l && views.has_span_evidence(enter, enter + 1) {
                gap_ev_count += 1;
            }
        }
    }

    let Some(p_ev) = p_best_ev else {
        return DelinsPlacementPlan::UnmodeledGapFallback { p_best };
    };
    let r = usize::from(window.half_window());
    let (p_lo, p_hi) = if r == 0 {
        (p_ev, p_ev)
    } else if ins_len <= LOCAL_DELINS_MAX_MIN_LEN {
        (ds0.saturating_sub(r), (p_min_hi + r).min(l - net_del))
    } else {
        (p_ev.saturating_sub(r), (p_ev + r).min(l - net_del))
    };
    DelinsPlacementPlan::ModeledSweep { p_lo, p_hi }
}

/// Evaluates mixed `delins` with net deletion (`del_len > ins_len > 0`) via exact single-gap
/// Durbin Forward `log_sum_exp` (`INV-W27-UNIFIED-DELINS-FORWARD-2`).
fn score_unified_mdi_net_del_delins_nats(
    views: &UnifiedMdiTowerViews<'_>,
    mut_view: MutSeqView<'_>,
    window: RegisterShiftWindow,
) -> f64 {
    let l = mut_view.wt_aa_u8.len();
    let ds0 = mut_view.span.start();
    let de0 = mut_view.span.end();
    if !views.has_span_evidence(ds0, (de0 + 1).min(l)) {
        return 0.0;
    }
    let net_del = mut_view.span.len() - mut_view.ins_ascii.len();
    let mut subs = SmallSubList::new();
    match plan_net_del_delins(views, mut_view, net_del, window) {
        DelinsPlacementPlan::UnmodeledGapFallback { p_best } => {
            fill_net_del_subs(mut_view, p_best, net_del, &mut subs);
            if !views.has_any_sub_neural_evidence(subs.as_slice()) {
                return 0.0;
            }
            let span = IndelSpan {
                start: p_best,
                end: p_best + net_del,
            };
            views.eval_del_and_subs_nats(span, subs.as_slice())
        }
        DelinsPlacementPlan::ModeledSweep { p_lo, p_hi } => {
            let mut cand_nats = [0.0_f64; MAX_DELINS_CANDS];
            let mut n_cands = 0usize;
            for p in p_lo..=p_hi {
                let del_end = p + net_del;
                if !views.has_span_evidence(p, (del_end + 1).min(l)) {
                    continue;
                }
                fill_net_del_subs(mut_view, p, net_del, &mut subs);
                let span = IndelSpan {
                    start: p,
                    end: del_end,
                };
                cand_nats[n_cands] = views.eval_del_and_subs_nats(span, subs.as_slice());
                n_cands += 1;
            }
            window.marginalize_f64(&cand_nats[..n_cands])
        }
    }
}

/// Computes the exact `O(del_len)` / `O(1)`-space prefix-suffix minimum-mismatch placement plan
/// for net-insertion `delins` (`ins_len > del_len > 0`, `l >= 2`,
/// `INV-W27-SEMI-GLOBAL-TERMINAL-INS-1`, `INV-W27-UNIFIED-DELINS-FORWARD-2`).
fn plan_net_ins_delins(
    views: &UnifiedMdiTowerViews<'_>,
    mut_view: MutSeqView<'_>,
    net_ins: usize,
    window: RegisterShiftWindow,
) -> DelinsPlacementPlan {
    let wt = mut_view.wt_aa_u8;
    let l = wt.len();
    let ds0 = mut_view.span.start();
    let de0 = mut_view.span.end();
    let del_len = mut_view.span.len();
    let p_min_lo = ds0.max(1);
    let p_min_hi = de0.min(l - 1);

    let mut cur_pref = (ds0..p_min_lo)
        .filter(|&i| mut_view.aa_at(i) != wt[i])
        .count();
    let mut cur_suff = (p_min_lo..de0)
        .filter(|&i| mut_view.aa_at(i + net_ins) != wt[i])
        .count();

    let mut best_cost = usize::MAX;
    let mut p_best = p_min_lo;
    let mut p_best_ev: Option<usize> = None;

    for (p, &wt_p) in wt.iter().enumerate().take(p_min_hi + 1).skip(p_min_lo) {
        let cost = cur_pref + cur_suff;
        let has_ev = views.has_span_evidence(p - 1, p + 1);
        if cost < best_cost {
            best_cost = cost;
            p_best = p;
            p_best_ev = has_ev.then_some(p);
        } else if cost == best_cost && p_best_ev.is_none() && has_ev {
            p_best_ev = Some(p);
        }
        if p < p_min_hi {
            if mut_view.aa_at(p) != wt_p {
                cur_pref += 1;
            }
            if mut_view.aa_at(p + net_ins) != wt_p {
                cur_suff -= 1;
            }
        }
    }

    let Some(p_ev) = p_best_ev else {
        return DelinsPlacementPlan::UnmodeledGapFallback { p_best };
    };
    let r = usize::from(window.half_window());
    let (p_lo, p_hi) = if r == 0 {
        (p_ev, p_ev)
    } else if del_len <= LOCAL_DELINS_MAX_MIN_LEN {
        (ds0.saturating_sub(r).max(1), (de0 + r).min(l - 1))
    } else {
        (p_ev.saturating_sub(r).max(1), (p_ev + r).min(l - 1))
    };
    DelinsPlacementPlan::ModeledSweep { p_lo, p_hi }
}

/// Evaluates mixed `delins` with net insertion (`ins_len > del_len > 0`) via exact single-gap
/// internal Durbin Forward `log_sum_exp` (`INV-W27-SEMI-GLOBAL-TERMINAL-INS-1`,
/// `INV-W27-UNIFIED-DELINS-FORWARD-2`).
fn score_unified_mdi_net_ins_delins_nats(
    views: &UnifiedMdiTowerViews<'_>,
    mut_view: MutSeqView<'_>,
    window: RegisterShiftWindow,
) -> f64 {
    let l = mut_view.wt_aa_u8.len();
    if l < 2 {
        return 0.0;
    }
    let ds0 = mut_view.span.start();
    let de0 = mut_view.span.end();
    if !views.has_span_evidence(ds0.saturating_sub(1), (de0 + 1).min(l)) {
        return 0.0;
    }
    let net_ins = mut_view.ins_ascii.len() - mut_view.span.len();
    let mut subs = SmallSubList::new();
    match plan_net_ins_delins(views, mut_view, net_ins, window) {
        DelinsPlacementPlan::UnmodeledGapFallback { p_best } => {
            fill_net_ins_subs(mut_view, p_best, net_ins, &mut subs);
            if !views.has_any_sub_neural_evidence(subs.as_slice()) {
                return 0.0;
            }
            views.eval_ins_and_subs_nats(
                p_best,
                net_ins,
                |offset| mut_view.aa_at(p_best + offset),
                subs.as_slice(),
            )
        }
        DelinsPlacementPlan::ModeledSweep { p_lo, p_hi } => {
            let mut cand_nats = [0.0_f64; MAX_DELINS_CANDS];
            let mut n_cands = 0usize;
            for p in p_lo..=p_hi {
                if !views.has_span_evidence(p - 1, p + 1) {
                    continue;
                }
                fill_net_ins_subs(mut_view, p, net_ins, &mut subs);
                cand_nats[n_cands] = views.eval_ins_and_subs_nats(
                    p,
                    net_ins,
                    |offset| mut_view.aa_at(p + offset),
                    subs.as_slice(),
                );
                n_cands += 1;
            }
            window.marginalize_f64(&cand_nats[..n_cands])
        }
    }
}

/// Evaluates a fused `UnifiedMdi` indel edit at an explicit 0-based `[ds0..de0)` WT deletion span
/// with replacement ASCII residues `ins_ascii` in unit-RMS z-units (`INV-V70-SIMPLEX-MDI-1`,
/// `INV-W25-UMDI-NAT-HOMOGENEITY-2`, `INV-W25-UMDI-BOLTZMANN-BETA1-3`).
///
/// - Exact `0.0` on WT identity (`del_len == 0 && ins_len == 0`) and on pure terminal insertions
///   (`del_len == 0 && (ds0 == 0 || ds0 >= seq_len)`).
/// - Equal-length replacements (`del_len == ins_len > 0`) dispatch directly to
///   [`score_pvvep07_multi_mutant`].
/// - Pure deletions and internal pure insertions marginalize over `(2*R + 1)`-point Durbin (1998)
///   Forward register shifts (`fused.indel_reg_policy` `half_window`, enforced physical
///   `beta = 1.0 nat^-1`) in homogeneous calibrated physical `T = 1.0` nats (3-way simplex HMM
///   transitions, temperature-calibrated Potts emissions `/ T_t`, bounded uniform 20-AA insertion
///   log-odds `<= +ln 20`, and exact Potts `J_ij` / Hopfield shift substitution Hamiltonians)
///   before dividing once by `sigma_cal_ref_nats`, with zero per-variant heap allocations on
///   standard indels. Near-terminal insertions admit modeled semi-global N/C overhangs
///   (`p == 0` iff `0..ds0` is modeled; `p == seq_len` iff `ds0..seq_len` is modeled).
/// - Mixed `delins` (`del_len != ins_len`, both `> 0`) marginalizes single-gap net deletions or
///   internal net insertions via Durbin Forward `log_sum_exp` with exact `O(del_len)` / `O(1)`-space
///   prefix-suffix minimum-mismatch placement anchored on modeled gap evidence (never falling back
///   to double gap-open `del + ins`, even when `half_window == 0`).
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
    let mut_view = MutSeqView {
        wt_aa_u8,
        span,
        ins_ascii,
    };

    let free_energy_nats = if span.is_empty() {
        score_unified_mdi_insertion_marginalized_nats(&views, mut_view, window)
    } else if ins_len == 0 {
        score_unified_mdi_deletion_marginalized_nats(&views, wt_aa_u8, span, window)
    } else if span.len() > ins_len {
        score_unified_mdi_net_del_delins_nats(&views, mut_view, window)
    } else {
        score_unified_mdi_net_ins_delins_nats(&views, mut_view, window)
    };

    free_energy_nats / views.sigma_cal_ref_eff
}

/// Evaluates a `PVVEP08` `UnifiedMdi` edit at `[ds0..de0)` in homogeneous calibrated `T = 1.0`
/// physical nats across ALL edit classes (pure deletion, pure insertion, mixed `delins`, AND
/// equal-length replacement `del_len == ins_len > 0`), with cross-gene `÷ sigma_fused_nats()`
/// strictly outside this function (`INV-V80-CONVEX-LOP-SQRTW-HAMILTONIAN-5`).
#[must_use]
pub fn score_pvvep08_indel_edit_span_unified_mdi_nats(
    fused: &Pvvep08FusedOutput,
    wt_aa_u8: &[u8],
    del_span: (usize, usize),
    ins_ascii: &[u8],
) -> f64 {
    score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
        fused, wt_aa_u8, del_span, ins_ascii, None,
    )
}

/// Evaluates a `PVVEP08` `UnifiedMdi` edit in homogeneous calibrated `T = 1.0` physical nats with
/// optional pure-3D structural indel physics gated strictly on `&fused.c_3d` inside the Boltzmann
/// register-shift loop (`INV-V72-PHYS3D-CONF-1`, `INV-V80-CONVEX-LOP-SQRTW-HAMILTONIAN-5`).
#[must_use]
pub fn score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d<'a>(
    fused: &Pvvep08FusedOutput,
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
        let mut subs = Vec::with_capacity(ins_len);
        for (offset, &ch) in ins_ascii.iter().enumerate() {
            let pos = span.start() + offset;
            let alt = ascii_to_aa_u8(ch);
            if pos < l && usize::from(alt) < NUM_AA_CHANNELS && wt_aa_u8[pos] != alt {
                subs.push((pos, alt));
            }
        }
        return fused.score_multi_mutant_nats(wt_aa_u8, &subs);
    }

    let window = RegisterShiftWindow::from_policy_physical_nats(fused.indel_reg_policy);
    let need_cond = !span.is_empty() || (!window.is_disabled() && ins_len > 0);
    let views = UnifiedMdiTowerViews::build_v8(fused, wt_aa_u8, need_cond, phys3d);
    let mut_view = MutSeqView {
        wt_aa_u8,
        span,
        ins_ascii,
    };

    if span.is_empty() {
        score_unified_mdi_insertion_marginalized_nats(&views, mut_view, window)
    } else if ins_len == 0 {
        score_unified_mdi_deletion_marginalized_nats(&views, wt_aa_u8, span, window)
    } else if span.len() > ins_len {
        score_unified_mdi_net_del_delins_nats(&views, mut_view, window)
    } else {
        score_unified_mdi_net_ins_delins_nats(&views, mut_view, window)
    }
}

/// Evaluates a `PVVEP08` indel edit directly from WT and mutant ASCII sequences in calibrated
/// `T = 1.0` physical nats (`INV-V80-CONVEX-LOP-SQRTW-HAMILTONIAN-5`).
#[must_use]
pub fn score_pvvep08_indel_edit_nats(
    fused: &Pvvep08FusedOutput,
    wt_aa_u8: &[u8],
    wt_ascii: &[u8],
    mut_ascii: &[u8],
) -> f64 {
    let l = fused.seq_len;
    if l == 0 || wt_aa_u8.len() != l || wt_ascii.len() != l {
        return 0.0;
    }
    let (span, ins_slice) = IndelSpan::from_ascii_diff(wt_ascii, mut_ascii);
    score_pvvep08_indel_edit_span_unified_mdi_nats(
        fused,
        wt_aa_u8,
        (span.start, span.end),
        ins_slice,
    )
}

/// Evaluates a `PVVEP07` indel edit directly from WT and mutant ASCII sequences using the sole
/// `UnifiedMdi` scoring engine (`INV-W26-SINGLE-PVVEP07-INDEL-ENGINE-2`,
/// `INV-W26-DURBIN-FORWARD-LSE-1`).
#[must_use]
pub fn score_pvvep07_indel_edit(
    fused: &Pvvep07FusedOutput,
    wt_aa_u8: &[u8],
    wt_ascii: &[u8],
    mut_ascii: &[u8],
) -> f64 {
    let l = fused.seq_len;
    if l == 0 || wt_ascii.len() != l {
        return 0.0;
    }
    let (span, ins_slice) = IndelSpan::from_ascii_diff(wt_ascii, mut_ascii);
    score_pvvep07_indel_edit_span_unified_mdi(
        fused,
        wt_aa_u8,
        (span.start(), span.end()),
        ins_slice,
    )
}

/// Evaluates a `PVVEP07` indel edit at an explicit 0-based `[ds0..de0)` WT deletion span with
/// replacement ASCII residues `ins_ascii` using the sole `UnifiedMdi` scoring engine.
#[must_use]
pub fn score_pvvep07_indel_edit_span(
    fused: &Pvvep07FusedOutput,
    wt_aa_u8: &[u8],
    del_span: (usize, usize),
    ins_ascii: &[u8],
) -> f64 {
    score_pvvep07_indel_edit_span_unified_mdi(fused, wt_aa_u8, del_span, ins_ascii)
}
