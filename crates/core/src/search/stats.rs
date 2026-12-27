//! Karlin-Altschul Statistical Significance & Compositional Bias (`pvault_core::search::stats`).

use crate::blosum::{
    BLOSUM62_BG_PER_100K, BLOSUM62_BG_PROBS, BLOSUM62_GAPPED_LAMBDA_11_1, BLOSUM62_SCORES,
    BLOSUM62_UNGAPPED_H, BLOSUM62_UNGAPPED_LAMBDA, FOLDSEEK_3DI_SCORES,
};
use crate::types::{Residue, State3Di};

const BLOSUM62_HIST_MIN_SCORE: i32 = -4;
const BLOSUM62_HIST_LEN: usize = 16; // scores in [-4, +11]
const STATE3DI_HIST_MIN_SCORE: i32 = -14;
const STATE3DI_HIST_LEN: usize = 25; // scores in [-14, +10]

const fn compute_blosum62_score_weight_hist() -> [f64; BLOSUM62_HIST_LEN] {
    let mut hist = [0.0f64; BLOSUM62_HIST_LEN];
    let mut a = 0usize;
    while a < 20 {
        let pa = BLOSUM62_BG_PROBS[a] as f64;
        let mut b = 0usize;
        while b < 20 {
            let pb = BLOSUM62_BG_PROBS[b] as f64;
            let idx = BLOSUM62_SCORES[a][b].wrapping_sub(-4).cast_unsigned() as usize;
            hist[idx] += pa * pb;
            b += 1;
        }
        a += 1;
    }
    hist
}

/// Empirical `State3Di-v2` background marginal frequencies over `State3Di::S0..=State3Di::S19`,
/// computed exclusively from the disjoint CATH v4.3.0 S40 `CalibrationFit` split (`bucket < 50`,
/// `6,592` domains, `1,104,563` canonical residues; `INV-EVAL-CALIB-SPLIT-1`, `INV-3DI-EMPIRICAL-BG-1`).
pub const STATE3DI_BG_PROBS: [f64; 20] = [
    12_671.0 / 1_104_563.0,  // S00: 0.0114715050
    58_681.0 / 1_104_563.0,  // S01: 0.0531259874
    95_608.0 / 1_104_563.0,  // S02: 0.0865573082
    26_858.0 / 1_104_563.0,  // S03: 0.0243154985
    27_938.0 / 1_104_563.0,  // S04: 0.0252932608
    54_295.0 / 1_104_563.0,  // S05: 0.0491551863
    62_183.0 / 1_104_563.0,  // S06: 0.0562964720
    42_009.0 / 1_104_563.0,  // S07: 0.0380322354
    97_786.0 / 1_104_563.0,  // S08: 0.0885291287
    101_913.0 / 1_104_563.0, // S09: 0.0922654480
    25_550.0 / 1_104_563.0,  // S10: 0.0231313198
    52_696.0 / 1_104_563.0,  // S11: 0.0477075549
    61_477.0 / 1_104_563.0,  // S12: 0.0556573052
    107_980.0 / 1_104_563.0, // S13: 0.0977581179
    29_650.0 / 1_104_563.0,  // S14: 0.0268431950
    38_405.0 / 1_104_563.0,  // S15: 0.0347694065
    60_908.0 / 1_104_563.0,  // S16: 0.0551421693
    59_551.0 / 1_104_563.0,  // S17: 0.0539136292
    56_058.0 / 1_104_563.0,  // S18: 0.0507512926
    32_346.0 / 1_104_563.0,  // S19: 0.0292839793
];

const fn compute_state3di_score_weight_hist() -> [f64; STATE3DI_HIST_LEN] {
    let mut hist = [0.0f64; STATE3DI_HIST_LEN];
    let mut a = 0usize;
    while a < 20 {
        let pa = STATE3DI_BG_PROBS[a];
        let mut b = 0usize;
        while b < 20 {
            let pb = STATE3DI_BG_PROBS[b];
            let idx = FOLDSEEK_3DI_SCORES[a][b].wrapping_sub(-14).cast_unsigned() as usize;
            hist[idx] += pa * pb;
            b += 1;
        }
        a += 1;
    }
    hist
}

const fn compute_state3di_bg_expected_scores() -> [f32; 20] {
    let mut out = [0.0f32; 20];
    let mut q = 0usize;
    while q < 20 {
        let mut sum = 0.0f64;
        let mut a = 0usize;
        while a < 20 {
            sum += STATE3DI_BG_PROBS[a] * (FOLDSEEK_3DI_SCORES[q][a] as f64);
            a += 1;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "expected 3Di background score is in [-14.0, +10.0], well within f32 range"
        )]
        let exact = sum as f32;
        out[q] = exact;
        q += 1;
    }
    out
}

/// Precomputed Robinson & Robinson (1991) pair-weight histogram over `BLOSUM62_SCORES[0..20][0..20]`
/// (`128 B` in `.rodata`) for exact zero-allocation factorized 400×400 Karlin-Altschul MGF solves.
const BLOSUM62_SCORE_WEIGHT_HIST: [f64; BLOSUM62_HIST_LEN] = compute_blosum62_score_weight_hist();

/// Precomputed empirical `CalibrationFit` pair-weight histogram over `FOLDSEEK_3DI_SCORES[0..20][0..20]`
/// (`200 B` in `.rodata`, `INV-3DI-EMPIRICAL-BG-1`) for exact zero-allocation factorized 400×400 MGF solves.
const STATE3DI_SCORE_WEIGHT_HIST: [f64; STATE3DI_HIST_LEN] = compute_state3di_score_weight_hist();

/// Precomputed empirical `State3Di-v2` background expected score
/// `mu_bg_3di(q) = sum_{s=0..20} p_s * S_3Di(q, s)` for each canonical state `q in 0..20`
/// (`INV-3DI-EMPIRICAL-BG-1`).
pub const STATE3DI_BG_EXPECTED_SCORE: [f32; 20] = compute_state3di_bg_expected_scores();

#[inline]
fn score_hist_mean_and_max(hist: &[f64], min_score: i32) -> (f64, f64) {
    let mut mean = 0.0f64;
    let mut max_s = f64::NEG_INFINITY;
    for (idx, &w) in hist.iter().enumerate() {
        if w > 0.0 {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                reason = "Score histogram length is <= 256, exact in i32"
            )]
            let s = f64::from(min_score + (idx as i32));
            mean += w * s;
            if s > max_s {
                max_s = s;
            }
        }
    }
    (mean, max_s)
}

#[inline]
fn eval_score_hist_mgf(hist: &[f64], min_score: i32, t: f64) -> (f64, f64) {
    if t == 0.0 {
        let mut m0 = 0.0f64;
        let mut m1 = 0.0f64;
        for (idx, &w) in hist.iter().enumerate() {
            if w > 0.0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_possible_wrap,
                    reason = "Score histogram length is <= 256, exact in i32"
                )]
                let s = f64::from(min_score + (idx as i32));
                m0 += w;
                m1 += w * s;
            }
        }
        return (m0, m1);
    }
    let mut m0 = 0.0f64;
    let mut m1 = 0.0f64;
    for (idx, &w) in hist.iter().enumerate() {
        if w > 0.0 {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                reason = "Score histogram length is <= 256, exact in i32"
            )]
            let s = f64::from(min_score + (idx as i32));
            let e = (t * s).exp();
            m0 += w * e;
            m1 += w * s * e;
        }
    }
    (m0, m1)
}

/// Solves exact ungapped Karlin-Altschul `(lambda_u_norm, H_u)` on the factorized 400x400
/// log-MGF `ln M_1d(lambda * w_1d_norm) + ln M_3di(lambda * w_3di_norm) = 0`
/// using safeguarded Newton-Raphson with zero heap allocation.
///
/// Returns `None` if the Karlin-Altschul preconditions (`E[S] < 0` and `max S > 0`) fail or
/// no finite positive root exists.
fn solve_factorized_log_mgf_norm(
    w_1d_norm: f64,
    w_3di_norm: f64,
    hist_3di: &[f64],
    min_score_3di: i32,
) -> Option<(f64, f64)> {
    let (mean_1d, max_1d) = if w_1d_norm > 0.0 {
        score_hist_mean_and_max(&BLOSUM62_SCORE_WEIGHT_HIST, BLOSUM62_HIST_MIN_SCORE)
    } else {
        (0.0, 0.0)
    };
    let (mean_3di, max_3di) = if w_3di_norm > 0.0 {
        score_hist_mean_and_max(hist_3di, min_score_3di)
    } else {
        (0.0, 0.0)
    };
    let mean_joint = w_1d_norm * mean_1d + w_3di_norm * mean_3di;
    let max_joint = w_1d_norm * max_1d + w_3di_norm * max_3di;
    if !mean_joint.is_finite() || !max_joint.is_finite() || mean_joint >= -1e-9 || max_joint <= 0.0
    {
        return None;
    }

    let mut lo = 1e-9f64;
    let mut hi = (2.0 / max_joint).clamp(1e-4, 2.0);
    let mut bracketed = false;
    for _ in 0..64 {
        let (a0, _) = eval_score_hist_mgf(
            &BLOSUM62_SCORE_WEIGHT_HIST,
            BLOSUM62_HIST_MIN_SCORE,
            hi * w_1d_norm,
        );
        let (b0, _) = eval_score_hist_mgf(hist_3di, min_score_3di, hi * w_3di_norm);
        if !a0.is_finite() || !b0.is_finite() {
            return None;
        }
        if a0 * b0 > 1.0 {
            bracketed = true;
            break;
        }
        hi *= 2.0;
        if !hi.is_finite() {
            return None;
        }
    }
    if !bracketed {
        return None;
    }

    let mut lam = f64::midpoint(lo, hi);
    for _ in 0..32 {
        let (a0, a1) = eval_score_hist_mgf(
            &BLOSUM62_SCORE_WEIGHT_HIST,
            BLOSUM62_HIST_MIN_SCORE,
            lam * w_1d_norm,
        );
        let (b0, b1) = eval_score_hist_mgf(hist_3di, min_score_3di, lam * w_3di_norm);
        if !(a0 > 0.0 && b0 > 0.0 && a0.is_finite() && b0.is_finite()) {
            lam = f64::midpoint(lo, hi);
            continue;
        }
        let f_val = a0.ln() + b0.ln();
        if f_val > 0.0 {
            hi = lam;
        } else {
            lo = lam;
        }
        if f_val.abs() < 1e-13 {
            break;
        }
        let df = w_1d_norm * (a1 / a0) + w_3di_norm * (b1 / b0);
        let next = if df.is_finite() && df > 1e-15 {
            lam - f_val / df
        } else {
            f64::midpoint(lo, hi)
        };
        lam = if next > lo && next < hi {
            next
        } else {
            f64::midpoint(lo, hi)
        };
    }

    let (a0, a1) = eval_score_hist_mgf(
        &BLOSUM62_SCORE_WEIGHT_HIST,
        BLOSUM62_HIST_MIN_SCORE,
        lam * w_1d_norm,
    );
    let (b0, b1) = eval_score_hist_mgf(hist_3di, min_score_3di, lam * w_3di_norm);
    if !(a0 > 0.0 && b0 > 0.0 && a0.is_finite() && b0.is_finite()) {
        return None;
    }
    let h_u = lam * (w_1d_norm * (a1 / a0) + w_3di_norm * (b1 / b0));
    if lam.is_finite() && lam > 0.0 && h_u.is_finite() && h_u > 0.0 {
        Some((lam, h_u))
    } else {
        None
    }
}

/// Computes exact ungapped Karlin-Altschul `(lambda_u, H_u)` for any joint `w_1d * BLOSUM62 + w_3di * scores_3di`
/// scoring system and candidate 3Di marginal probability distribution (`marginal_3di_probs`) using
/// the factorized 400x400 MGF with zero heap allocation (`< 1 us`).
///
/// Returns `None` if `(w_1d, w_3di)` has no positive weight, `marginal_3di_probs` is degenerate,
/// or the Karlin-Altschul preconditions (`E[S] < 0` and `max S > 0`) are violated.
#[must_use]
pub fn solve_joint_1d_3di_ungapped_karlin_params(
    w_1d: i32,
    w_3di: i32,
    scores_3di: &[[i8; 21]; 21],
    marginal_3di_probs: &[f64; 20],
) -> Option<(f64, f64)> {
    if w_1d < 0 || w_3di < 0 || (w_1d == 0 && w_3di == 0) {
        return None;
    }
    let w_1d_f = f64::from(w_1d);
    let w_3di_f = f64::from(w_3di);
    let w_sum = w_1d_f + w_3di_f;
    let w_1d_norm = w_1d_f / w_sum;
    let w_3di_norm = w_3di_f / w_sum;

    let mut hist_3di = [0.0f64; 256];
    let mut min_bucket = 255usize;
    let mut max_bucket = 0usize;
    if w_3di > 0 {
        let mut p_sum = 0.0f64;
        for &p in marginal_3di_probs {
            if !p.is_finite() || p < 0.0 {
                return None;
            }
            p_sum += p;
        }
        if p_sum <= 0.0 || !p_sum.is_finite() {
            return None;
        }
        let inv_sum_sq = 1.0 / (p_sum * p_sum);
        for (a, &pa) in marginal_3di_probs.iter().enumerate() {
            if pa == 0.0 {
                continue;
            }
            let row = &scores_3di[a];
            for (b, &pb) in marginal_3di_probs.iter().enumerate() {
                if pb == 0.0 {
                    continue;
                }
                let bucket = usize::from(row[b].wrapping_sub(i8::MIN).cast_unsigned());
                hist_3di[bucket] += pa * pb * inv_sum_sq;
                min_bucket = min_bucket.min(bucket);
                max_bucket = max_bucket.max(bucket);
            }
        }
        if min_bucket > max_bucket {
            return None;
        }
    } else {
        min_bucket = 128;
        max_bucket = 128;
        hist_3di[128] = 1.0;
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "min_bucket is in 0..=255, exact in i32"
    )]
    let min_score_3di = (min_bucket as i32) - 128;
    let (lam_norm, h_u) = solve_factorized_log_mgf_norm(
        w_1d_norm,
        w_3di_norm,
        &hist_3di[min_bucket..=max_bucket],
        min_score_3di,
    )?;
    Some((lam_norm / w_sum, h_u))
}

const fn compute_blosum62_bg_expected_scores() -> [f32; 20] {
    let mut out = [0.0f32; 20];
    let mut q = 0;
    while q < 20 {
        let mut sum_100k = 0i32;
        let mut a = 0;
        while a < 20 {
            sum_100k += BLOSUM62_BG_PER_100K[a] * (BLOSUM62_SCORES[q][a] as i32);
            a += 1;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "|sum_100k| <= 11 * 100_000 = 1_100_000 < 2^24 fits losslessly in f32 mantissa"
        )]
        let exact = (sum_100k as f32) * 1.0e-5_f32;
        out[q] = exact;
        q += 1;
    }
    out
}

/// Precomputed Robinson & Robinson (1991) background expected score
/// `mu_bg(q) = sum_{a=0..20} p_a * S_BLOSUM62(q, a)` for each canonical amino acid `q in 0..20`.
const BLOSUM62_BG_EXPECTED_SCORE: [f32; 20] = compute_blosum62_bg_expected_scores();

/// Compositional bias correction mode (`1 byte`, non-zero niche: `size_of::<Option<CompositionBiasMode>>() == 1`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CompositionBiasMode {
    /// Raw BLOSUM62 substitution scores with zero positional adjustment.
    Disabled = 1,
    /// MMseqs2-style local sliding-window (`W = 20`) log-odds background correction.
    #[default]
    LocalSlidingWindow20 = 2,
}

const _: () = assert!(core::mem::size_of::<Option<CompositionBiasMode>>() == 1);

/// Target-side low-complexity masking and local composition-bias policy for Local Smith–Waterman
/// homology alignment (`1 byte`, non-zero niche: `size_of::<Option<TargetCompBiasMode>>() == 1`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum TargetCompBiasMode {
    /// Zero target-side `SEG-20` masking or target-side composition-bias correction.
    #[default]
    Disabled = 1,
    /// Wootton & Federhen (1993) `SEG-20` target low-complexity masking (`H_20 <= 2.20 bits`)
    /// paired with Hauser et al. (2016) local sliding-window (`radius = 10`, 1-half-bit deadzone)
    /// target composition-bias correction under the symmetric non-double-counting envelope
    /// `min(q_bias[i], target_bias[j])`.
    Seg20AndLocalSlidingWindow20 = 2,
}

const _: () = assert!(core::mem::size_of::<Option<TargetCompBiasMode>>() == 1);

impl TargetCompBiasMode {
    /// Derives the target-side policy corresponding to a query [`CompositionBiasMode`].
    #[inline]
    #[must_use]
    pub const fn from_query_comp_bias(mode: CompositionBiasMode) -> Self {
        match mode {
            CompositionBiasMode::Disabled => Self::Disabled,
            CompositionBiasMode::LocalSlidingWindow20 => Self::Seg20AndLocalSlidingWindow20,
        }
    }
}

/// Closed 4-state classification emitted by [`prepare_target_seg20_and_comp_bias`] for zero-overhead
/// SIMD vs. scalar target-biased DP dispatch (`1 byte`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TargetMaskAndBiasState {
    /// Normal globular target: zero `SEG-20` masked columns and zero non-zero target bias.
    Clean = 0,
    /// At least one `SEG-20` masked column in `out_masked`; zero residual non-zero bias on unmasked positions.
    MaskedOnly = 1,
    /// Zero `SEG-20` masked columns; at least one negative entry in `out_target_bias`.
    BiasOnly = 2,
    /// Both `SEG-20` masked columns (`out_masked`) and negative unmasked entries (`out_target_bias`).
    MaskedAndBiased = 3,
}

/// Alignment substitution & gap weighting mode (`1 byte`, non-zero niche: `size_of::<Option<ScoringMode>>() == 1`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ScoringMode {
    /// Uniform position-independent BLOSUM62 (`-11/-1` affine gaps) or calibrated PSI-BLAST PSSM.
    #[default]
    StandardBlosum62 = 1,
}

const _: () = assert!(core::mem::size_of::<Option<ScoringMode>>() == 1);

/// Homology search pass strategy (`1 byte`, non-zero niche: `size_of::<Option<HomologSearchPassMode>>() == 1`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum HomologSearchPassMode {
    /// Single-pass syncmer shortlist + BLOSUM62 affine-gap DP (interactive default).
    #[default]
    SinglePassFast = 1,
    /// Two-pass profile-guided (PSSM) expansion triggered adaptively when Pass 1 yields sparse hits.
    TwoPassAdaptive = 2,
    /// Unconditional two-pass profile-guided (PSSM) expansion using Pass-1 aligned centroids.
    TwoPassForced = 3,
    /// Three-pass iterative profile-guided (PSSM) refinement (`Query -> Profile 1 -> Profile 2 -> Target`, `Mirdita et al. 2022`).
    ThreePassIterative = 4,
}

const _: () = assert!(core::mem::size_of::<Option<HomologSearchPassMode>>() == 1);

impl HomologSearchPassMode {
    /// Resolves a pass mode from optional wire parameters (`two_pass: Option<bool>`, `passes: Option<&str>`),
    /// falling back to `default_mode` when neither is specified.
    #[must_use]
    pub fn from_wire_param(
        two_pass: Option<bool>,
        passes: Option<&str>,
        default_mode: Self,
    ) -> Self {
        if let Some(flag) = two_pass {
            return if flag {
                Self::TwoPassForced
            } else {
                Self::SinglePassFast
            };
        }
        if let Some(raw) = passes {
            match raw.trim().to_ascii_lowercase().as_str() {
                "0" | "1" | "false" | "single" | "single_pass" | "single_pass_fast" | "fast" => {
                    return Self::SinglePassFast;
                }
                "2" | "true" | "two" | "two_pass" | "two_pass_forced" | "forced" | "pssm" => {
                    return Self::TwoPassForced;
                }
                "3" | "three" | "three_pass" | "three_pass_iterative" | "iterative" => {
                    return Self::ThreePassIterative;
                }
                "auto" | "adaptive" | "two_pass_adaptive" => {
                    return Self::TwoPassAdaptive;
                }
                _ => {}
            }
        }
        default_mode
    }
}

/// Validated finite non-negative E-value cutoff (`8 bytes`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EValueThreshold(f64);

impl Default for EValueThreshold {
    #[inline]
    fn default() -> Self {
        Self(10.0)
    }
}

impl EValueThreshold {
    /// Constructs a validated `EValueThreshold` if `val.is_finite() && val >= 0.0`.
    #[inline]
    #[must_use]
    pub fn new(val: f64) -> Option<Self> {
        (val.is_finite() && val >= 0.0).then_some(Self(val))
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Cohesive Karlin-Altschul statistical summary (`16 bytes`) for an alignment.
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct KarlinAltschulStats {
    pub raw_score: i32,
    pub bit_score: f32,
    pub e_value: f64,
}

/// Finite-size edge-length adjustment parameters $(\alpha / \lambda, \beta)$ for the
/// Altschul et al. (2001) / NCBI BLAST length-adjustment equation
/// $\ell = (\alpha / \lambda) \ln(K m' n') + \beta$ (*NAR* 29:351-361, Table 4).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AltschulEdgeCorrection {
    /// Slope $\alpha / \lambda$ (`residues / nat`, strictly `> 0`; asymptotically $1 / H$).
    pub alpha_over_lambda: f64,
    /// Finite-size intercept $\beta$ (`residues`, e.g., `-30.0` for gapped BLOSUM62 `11/1`).
    pub beta: f64,
}

impl AltschulEdgeCorrection {
    /// Canonical Altschul et al. (2001) / NCBI `blast_stat.c` finite-size parameters for
    /// gapped BLOSUM62 (`-11/-1`): $\alpha = 1.9$, $\lambda = 0.267$, $\beta = -30.0$.
    pub const BLOSUM62_GAPPED: Self = Self {
        alpha_over_lambda: 1.9 / BLOSUM62_GAPPED_LAMBDA_11_1,
        beta: -30.0,
    };

    /// Canonical Altschul et al. (2001) / NCBI `blast_stat.c` (`blosum62_values`, `10/1`):
    /// $\alpha = 2.5$, $\lambda = 0.243$, $\beta = -44.0$.
    pub const BLOSUM62_GAPPED_10_1: Self = Self {
        alpha_over_lambda: 2.5 / 0.243,
        beta: -44.0,
    };

    /// Canonical Altschul et al. (2001) / NCBI `blast_stat.c` (`blosum62_values`, `9/1`):
    /// $\alpha = 4.0$, $\lambda = 0.206$, $\beta = -87.0$.
    pub const BLOSUM62_GAPPED_9_1: Self = Self {
        alpha_over_lambda: 4.0 / 0.206,
        beta: -87.0,
    };

    /// Asymptotic ungapped/zero-intercept edge correction ($\alpha / \lambda = 1 / H$, $\beta = 0.0$).
    #[inline]
    #[must_use]
    pub const fn asymptotic(h: f64) -> Self {
        Self {
            alpha_over_lambda: 1.0 / h,
            beta: 0.0,
        }
    }

    #[inline]
    #[must_use]
    const fn is_valid(self) -> bool {
        self.alpha_over_lambda.is_finite() && self.alpha_over_lambda > 0.0 && self.beta.is_finite()
    }
}

/// Karlin-Altschul extreme-value distribution parameters `(\lambda, K, H)` coupled to a specific
/// substitution matrix and affine gap penalty regime (`Altschul et al., 1997`; `Altschul & Gish, 1996`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct KarlinAltschulParams {
    /// Scale parameter $\lambda$ (`nats / raw_score_unit`, strictly `> 0`).
    pub lambda: f64,
    /// Search-space proportionality constant $K$ (dimensionless, strictly `> 0`).
    pub k: f64,
    /// Relative entropy per aligned residue pair $H$ (`nats / residue`, strictly `> 0`).
    pub h: f64,
}

impl KarlinAltschulParams {
    /// Standard NCBI BLAST gapped BLOSUM62 (`-11/-1`, first-gap `-12`) parameters (`Altschul et al., 1997, 2001`).
    pub const BLOSUM62_GAPPED: Self = Self {
        lambda: BLOSUM62_GAPPED_LAMBDA_11_1,
        k: 0.041,
        h: 0.140,
    };

    /// Published NCBI `blast_stat.c` (`blosum62_values`, Altschul et al. 2001 Table 4) gapped BLOSUM62 (`-10/-1`) parameters.
    pub const BLOSUM62_GAPPED_10_1: Self = Self {
        lambda: 0.243,
        k: 0.024,
        h: 0.100,
    };

    /// Published NCBI `blast_stat.c` (`blosum62_values`, Altschul et al. 2001 Table 4) gapped BLOSUM62 (`-9/-1`) parameters.
    pub const BLOSUM62_GAPPED_9_1: Self = Self {
        lambda: 0.206,
        k: 0.010,
        h: 0.052,
    };

    /// Real-decoy empirically calibrated gapped local SW parameters for joint `1 * BLOSUM62 + 2 * FOLDSEEK_3DI_SCORES`
    /// with Foldseek-equivalent affine gaps (`gap_first = -20, gap_extend = -2`) and query-side
    /// local compositional bias (`compute_local_composition_bias` + `compute_3di_local_composition_bias`).
    ///
    /// Fitted strictly on the disjoint CATH v4.3.0 S40 `CalibrationFit` split (`bucket < 50`,
    /// `6,592` domains, `570` class-stratified queries, excluding cross-fold β-propeller homologs
    /// `2.110..=2.140` per `van Kempen et al., 2024`, Methods Par27 & Söding & Lupas 2003) under
    /// Foldseek-style pairwise search space `m_eff * n_eff * N_seqs` (`van Kempen et al., 2024`,
    /// Methods Par24). Strictly satisfies the thermodynamic Karlin–Altschul / Gibbs bound
    /// `0 < H_g <= lambda_g * S_max` (`H_g / lambda_g = 5.0 << S_max = 31.0`) and maintains active
    /// Altschul (2001) finite-size edge correction (`K * m * n = 100 >> 1` at `100 x 100` aa;
    /// `INV-3DI-EVD-REAL-DECOY-CALIB-3`).
    pub const JOINT_3DI_1D_GAPPED: Self = Self {
        lambda: 0.037_000,
        k: 0.010_000,
        h: 0.185_000,
    };

    /// Real-decoy empirically calibrated gapped local SW parameters for pure `2 * FOLDSEEK_3DI_SCORES`
    /// (`w_1d = 0, w_3di = 2`) with Foldseek-equivalent affine gaps (`gap_first = -20, gap_extend = -2`)
    /// and query-side 3Di local compositional bias (`compute_3di_local_composition_bias`).
    ///
    /// Fitted strictly on the disjoint CATH v4.3.0 S40 `CalibrationFit` split (`bucket < 50`,
    /// `570` class-stratified queries, excluding cross-fold β-propeller homologs per
    /// `van Kempen et al., 2024`, Methods Par27) under Foldseek-style pairwise search space
    /// `m_eff * n_eff * N_seqs`. Strictly satisfies `0 < H_g <= lambda_g * S_max`
    /// (`H_g / lambda_g = 4.2 << S_max = 20.0`) and active Altschul (2001) finite-size edge
    /// correction (`K * m * n = 100 >> 1` at `100 x 100` aa; `INV-3DI-EVD-REAL-DECOY-CALIB-3`).
    pub const PURE_3DI_GAPPED: Self = Self {
        lambda: 0.039_000,
        k: 0.010_000,
        h: 0.163_800,
    };

    /// Selects the Karlin-Altschul parameter set coupled to `(w_1d, w_3di)` and the continuous
    /// piecewise-linear [`JointGapPenalties::for_weights`] schedule (`D3-H1`).
    ///
    /// - Exact `O(1)` fast paths preserve calibrated anchors at `(w_1d, 0)` (`-12/-1` per `w_1d`),
    ///   `(c, 2c)` (`-20/-2` per `c`), and `(0, w_3di)` (`-10/-1` per `w_3di`).
    /// - General positive weight ratios solve the exact factorized 400x400 ungapped MGF
    ///   `(lambda_u(w_1d, w_3di), H_u(w_1d, w_3di))` in `< 500 ns` with zero heap allocation
    ///   and apply continuous piecewise-linear gapped-to-ungapped ratios `(r_lambda(theta),
    ///   r_H(theta), ln K(theta))` anchored at the identical simplex knots `theta in {0, 2/3, 1}`,
    ///   guaranteeing boundary continuity at `(10,0)->(10,1)` and `(0,10)->(1,10)`, ratio
    ///   awareness (`(2, 1) != (1, 2)`), Gibbs inequality `0 < H_g <= lambda_g * S_max`, and exact
    ///   `1/c` scale invariance.
    #[inline]
    #[must_use]
    pub fn for_joint_weights(w_1d: i32, w_3di: i32) -> Self {
        // Exact ungapped MGF values at anchors (1,0), (1,2), and (0,2) on Robinson & Robinson (1991)
        // BLOSUM62 + empirical CalibrationFit `STATE3DI_BG_PROBS` (`INV-3DI-EMPIRICAL-BG-1`):
        const LAM_U_10: f64 = BLOSUM62_UNGAPPED_LAMBDA;
        const H_U_10: f64 = BLOSUM62_UNGAPPED_H;
        const LAM_U_12: f64 = 0.186_564_558_394_388_4;
        const H_U_12: f64 = 1.128_641_893_143_102_4;
        const LAM_U_02: f64 = 0.170_930_869_906_878_8;
        const H_U_02: f64 = 0.882_665_775_070_962_9;

        const R_LAM_0: f64 = KarlinAltschulParams::BLOSUM62_GAPPED.lambda / LAM_U_10;
        const R_H_0: f64 = KarlinAltschulParams::BLOSUM62_GAPPED.h / H_U_10;
        const R_LAM_23: f64 = KarlinAltschulParams::JOINT_3DI_1D_GAPPED.lambda / LAM_U_12;
        const R_H_23: f64 = KarlinAltschulParams::JOINT_3DI_1D_GAPPED.h / H_U_12;
        const R_LAM_1: f64 = KarlinAltschulParams::PURE_3DI_GAPPED.lambda / LAM_U_02;
        const R_H_1: f64 = KarlinAltschulParams::PURE_3DI_GAPPED.h / H_U_02;

        if w_1d > 0 && w_3di > 0 {
            if w_1d.checked_mul(2) == Some(w_3di) {
                let scale = f64::from(w_1d);
                return Self {
                    lambda: Self::JOINT_3DI_1D_GAPPED.lambda / scale,
                    k: Self::JOINT_3DI_1D_GAPPED.k,
                    h: Self::JOINT_3DI_1D_GAPPED.h,
                };
            }
            let w1_f = f64::from(w_1d);
            let w3_f = f64::from(w_3di);
            let w_sum = w1_f + w3_f;
            let theta = w3_f / w_sum;
            let (r_lam, r_h, k) = if theta <= (2.0 / 3.0) {
                let t = theta * 1.5;
                let ln_k0 = Self::BLOSUM62_GAPPED.k.ln();
                let ln_k23 = Self::JOINT_3DI_1D_GAPPED.k.ln();
                (
                    R_LAM_0 + t * (R_LAM_23 - R_LAM_0),
                    R_H_0 + t * (R_H_23 - R_H_0),
                    (ln_k0 + t * (ln_k23 - ln_k0)).exp(),
                )
            } else {
                let t = (theta - (2.0 / 3.0)) * 3.0;
                let ln_k23 = Self::JOINT_3DI_1D_GAPPED.k.ln();
                let ln_k1 = Self::PURE_3DI_GAPPED.k.ln();
                (
                    R_LAM_23 + t * (R_LAM_1 - R_LAM_23),
                    R_H_23 + t * (R_H_1 - R_H_23),
                    (ln_k23 + t * (ln_k1 - ln_k23)).exp(),
                )
            };
            if let Some((lam_u_norm, h_u)) = solve_factorized_log_mgf_norm(
                1.0 - theta,
                theta,
                &STATE3DI_SCORE_WEIGHT_HIST,
                STATE3DI_HIST_MIN_SCORE,
            ) {
                return Self {
                    lambda: r_lam * (lam_u_norm / w_sum),
                    k,
                    h: (r_h * h_u).min(h_u),
                };
            }
            let scale = w_sum / 3.0;
            Self {
                lambda: Self::JOINT_3DI_1D_GAPPED.lambda / scale,
                k: Self::JOINT_3DI_1D_GAPPED.k,
                h: Self::JOINT_3DI_1D_GAPPED.h,
            }
        } else if w_3di > 0 {
            let scale = f64::from(w_3di) / 2.0;
            Self {
                lambda: Self::PURE_3DI_GAPPED.lambda / scale,
                k: Self::PURE_3DI_GAPPED.k,
                h: Self::PURE_3DI_GAPPED.h,
            }
        } else if w_1d > 0 {
            let scale = f64::from(w_1d);
            Self {
                lambda: Self::BLOSUM62_GAPPED.lambda / scale,
                k: Self::BLOSUM62_GAPPED.k,
                h: Self::BLOSUM62_GAPPED.h,
            }
        } else {
            Self::BLOSUM62_GAPPED
        }
    }

    /// Returns the Altschul et al. (2001) finite-size edge correction coupled to this parameter set:
    /// exact NCBI BLAST `BLOSUM62_GAPPED` (`alpha = 1.9, lambda = 0.267, beta = -30.0`, invariant
    /// under uniform positive score scaling `for_joint_weights(w_1d, 0)`) for gapped BLOSUM62 `11/1`,
    /// or asymptotic `(1 / H, 0.0)` for 3Di and custom EVD parameter sets.
    #[inline]
    #[must_use]
    pub const fn edge_correction(self) -> AltschulEdgeCorrection {
        if self.k.to_bits() == Self::BLOSUM62_GAPPED.k.to_bits()
            && self.h.to_bits() == Self::BLOSUM62_GAPPED.h.to_bits()
        {
            AltschulEdgeCorrection::BLOSUM62_GAPPED
        } else if self.k.to_bits() == Self::BLOSUM62_GAPPED_10_1.k.to_bits()
            && self.h.to_bits() == Self::BLOSUM62_GAPPED_10_1.h.to_bits()
        {
            AltschulEdgeCorrection::BLOSUM62_GAPPED_10_1
        } else if self.k.to_bits() == Self::BLOSUM62_GAPPED_9_1.k.to_bits()
            && self.h.to_bits() == Self::BLOSUM62_GAPPED_9_1.h.to_bits()
        {
            AltschulEdgeCorrection::BLOSUM62_GAPPED_9_1
        } else {
            AltschulEdgeCorrection::asymptotic(self.h)
        }
    }
}

/// Complete calibrated Karlin–Altschul 5-parameter EVD + finite-size edge-correction model
/// $(\lambda, K, H, \alpha/\lambda, \beta)$ (`Altschul et al., 2001`, Table 4; NCBI `blast_stat.c`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CalibratedKaModel {
    pub params: KarlinAltschulParams,
    pub edge: AltschulEdgeCorrection,
}

impl CalibratedKaModel {
    /// Canonical NCBI `blast_stat.c` BLOSUM62 `(-11, -1)` model (`λ=0.267, K=0.041, H=0.140, α=1.9, β=-30.0`).
    pub const BLOSUM62_GAPPED_11_1: Self = Self {
        params: KarlinAltschulParams::BLOSUM62_GAPPED,
        edge: AltschulEdgeCorrection::BLOSUM62_GAPPED,
    };

    /// Canonical NCBI `blast_stat.c` BLOSUM62 `(-10, -1)` model (`λ=0.243, K=0.024, H=0.100, α=2.5, β=-44.0`).
    pub const BLOSUM62_GAPPED_10_1: Self = Self {
        params: KarlinAltschulParams::BLOSUM62_GAPPED_10_1,
        edge: AltschulEdgeCorrection::BLOSUM62_GAPPED_10_1,
    };

    /// Canonical NCBI `blast_stat.c` BLOSUM62 `(-9, -1)` model (`λ=0.206, K=0.010, H=0.052, α=4.0, β=-87.0`).
    pub const BLOSUM62_GAPPED_9_1: Self = Self {
        params: KarlinAltschulParams::BLOSUM62_GAPPED_9_1,
        edge: AltschulEdgeCorrection::BLOSUM62_GAPPED_9_1,
    };

    /// Wraps [`KarlinAltschulParams`] with its canonical coupled [`AltschulEdgeCorrection`].
    #[inline]
    #[must_use]
    pub const fn from_params(params: KarlinAltschulParams) -> Self {
        Self {
            params,
            edge: params.edge_correction(),
        }
    }

    /// Returns a copy with `params.lambda` scaled by `lambda_scale` while holding `K`, `H`, and
    /// the dimensionless finite-size edge correction `(\alpha/\lambda, \beta)` fixed.
    #[inline]
    #[must_use]
    pub fn with_lambda_scale(self, lambda_scale: f64) -> Self {
        Self {
            params: KarlinAltschulParams {
                lambda: self.params.lambda * lambda_scale,
                ..self.params
            },
            edge: self.edge,
        }
    }
}

/// Computes the canonical Foldseek structural bit score (`van Kempen et al., 2024`, *Nat. Biotechnol.* 42:243-246):
/// $B_{\text{struct}} = B_{\text{SW}} \cdot \sqrt{\text{TM}_t \cdot \text{lDDT}_q}$ when 3D superposition
/// (`lddt = Some(l)`) is available, or `bit_score.max(0.0)` when `lddt` is `None`.
///
/// Non-finite or non-positive inputs clamp cleanly to `0.0` so sort keys never propagate `NaN`.
#[inline]
#[must_use]
pub fn compute_foldseek_structural_bit_score(
    bit_score: f32,
    tm_score: f32,
    lddt: Option<f32>,
) -> f32 {
    let b = if bit_score.is_finite() && bit_score > 0.0 {
        bit_score
    } else {
        0.0
    };
    let Some(raw_lddt) = lddt else {
        return b;
    };
    let tm = if tm_score.is_finite() && tm_score > 0.0 {
        tm_score
    } else {
        0.0
    };
    let l = if raw_lddt.is_finite() && raw_lddt > 0.0 {
        raw_lddt
    } else {
        0.0
    };
    b * (tm * l).sqrt()
}

/// Closed two-stratum total-order ranking key for 3Di structural homology hits
/// (`INV-3DI-STAGE3-COMPOSITE-RERANK-1`).
///
/// - [`Self::Verified3D`] (`lddt.is_some()`) strictly outranks [`Self::UnverifiedFallback`]
///   (`lddt.is_none()`), ensuring a corrupt/missing-frame or `< 3`-pair fallback candidate can
///   never displace a verified 3D superposition.
/// - Within `Verified3D`, hits rank by Foldseek structural bit score descending
///   (`compute_foldseek_structural_bit_score`), then `e_value` ascending, `tm_score` descending,
///   `alignment_score` descending, and `chain_id` ascending.
/// - Within `UnverifiedFallback` (e.g., `query_frame = None` sequence-only queries), hits rank
///   strictly by Stage-2 target-length-normalized `e_value` ascending (`INV-3DI-KA-PAIRWISE-LEN-NORM-1`),
///   then `bit_score` descending, `tm_score` descending, `alignment_score` descending, and `chain_id` ascending.
#[derive(Copy, Clone, Debug)]
pub enum Structural3DiRankKey {
    Verified3D {
        structural_bit_score: f32,
        e_value: f64,
        tm_score: f32,
        alignment_score: i32,
        chain_id: u32,
    },
    UnverifiedFallback {
        e_value: f64,
        bit_score: f32,
        tm_score: f32,
        alignment_score: i32,
        chain_id: u32,
    },
}

impl Structural3DiRankKey {
    /// Builds a [`Structural3DiRankKey`] from scalar hit metrics.
    #[inline]
    #[must_use]
    pub fn from_metrics(
        bit_score: f32,
        e_value: f64,
        tm_score: f32,
        lddt: Option<f32>,
        alignment_score: i32,
        chain_id: u32,
    ) -> Self {
        let safe_eval = if e_value.is_finite() && e_value >= 0.0 {
            e_value
        } else {
            f64::MAX
        };
        let safe_tm = if tm_score.is_finite() { tm_score } else { 0.0 };
        let safe_bit = if bit_score.is_finite() {
            bit_score
        } else {
            0.0
        };
        if lddt.is_some() {
            Self::Verified3D {
                structural_bit_score: compute_foldseek_structural_bit_score(
                    safe_bit, safe_tm, lddt,
                ),
                e_value: safe_eval,
                tm_score: safe_tm,
                alignment_score,
                chain_id,
            }
        } else {
            Self::UnverifiedFallback {
                e_value: safe_eval,
                bit_score: safe_bit,
                tm_score: safe_tm,
                alignment_score,
                chain_id,
            }
        }
    }

    /// Builds a [`Structural3DiRankKey`] from optional 3D superposition metrics (`tm_score`, `lddt`).
    ///
    /// Enters [`Self::Verified3D`] strictly when both `tm_score` and `lddt` are finite `Some`
    /// values, and routes unsuperposed (`None`) or non-finite (`NaN`/`Inf`) hits fail-closed to
    /// [`Self::UnverifiedFallback`] with `tm_score = 0.0`.
    #[inline]
    #[must_use]
    pub fn from_optional_metrics(
        bit_score: f32,
        e_value: f64,
        tm_score: Option<f32>,
        lddt: Option<f32>,
        alignment_score: i32,
        chain_id: u32,
    ) -> Self {
        match (tm_score, lddt) {
            (Some(tm), Some(l)) if tm.is_finite() && l.is_finite() => {
                Self::from_metrics(bit_score, e_value, tm, Some(l), alignment_score, chain_id)
            }
            _ => Self::from_metrics(bit_score, e_value, 0.0, None, alignment_score, chain_id),
        }
    }

    /// Compares `self` vs. `other` in best-first rank order (`Ordering::Less` means `self` ranks ahead of `other`).
    #[inline]
    #[must_use]
    pub fn cmp_best_first(self, other: Self) -> core::cmp::Ordering {
        use core::cmp::Ordering;
        match (self, other) {
            (Self::Verified3D { .. }, Self::UnverifiedFallback { .. }) => Ordering::Less,
            (Self::UnverifiedFallback { .. }, Self::Verified3D { .. }) => Ordering::Greater,
            (
                Self::Verified3D {
                    structural_bit_score: a_s,
                    e_value: a_e,
                    tm_score: a_tm,
                    alignment_score: a_aln,
                    chain_id: a_id,
                },
                Self::Verified3D {
                    structural_bit_score: b_s,
                    e_value: b_e,
                    tm_score: b_tm,
                    alignment_score: b_aln,
                    chain_id: b_id,
                },
            ) => b_s
                .total_cmp(&a_s)
                .then_with(|| a_e.total_cmp(&b_e))
                .then_with(|| b_tm.total_cmp(&a_tm))
                .then_with(|| b_aln.cmp(&a_aln))
                .then_with(|| a_id.cmp(&b_id)),
            (
                Self::UnverifiedFallback {
                    e_value: a_e,
                    bit_score: a_b,
                    tm_score: a_tm,
                    alignment_score: a_aln,
                    chain_id: a_id,
                },
                Self::UnverifiedFallback {
                    e_value: b_e,
                    bit_score: b_b,
                    tm_score: b_tm,
                    alignment_score: b_aln,
                    chain_id: b_id,
                },
            ) => a_e
                .total_cmp(&b_e)
                .then_with(|| b_b.total_cmp(&a_b))
                .then_with(|| b_tm.total_cmp(&a_tm))
                .then_with(|| b_aln.cmp(&a_aln))
                .then_with(|| a_id.cmp(&b_id)),
        }
    }
}

/// Solves Altschul et al. (2001) self-consistent fixed-point edge adjustment
/// $\ell^* = (\alpha / \lambda) \ln(K (m - \ell^*)(n - \ell^*)) + \beta$ with the exact
/// Citardauq $L_{\max}$ floor enforcing $S_{\text{eff}} = (m - \ell^*)(n - \ell^*) \ge \max(m, n, 1.0)$
/// (`m_eff >= 1.0`, `n_eff >= 1.0`, `INV-3DI-KA-PAIRWISE-LEN-NORM-1`).
///
/// Delegates directly to [`altschul_2001_effective_db_search_space`] with `n_seqs = 1.0` so
/// pairwise and database-wide edge adjustments share a single cancellation-free solver.
#[inline]
#[must_use]
fn altschul_2001_effective_pairwise_area(
    q_len: f64,
    t_len: f64,
    k_param: f64,
    edge: AltschulEdgeCorrection,
) -> f64 {
    altschul_2001_effective_db_search_space(q_len, t_len, 1.0, k_param, edge)
}

/// Computes target-length-normalized pairwise Karlin-Altschul `bit_score` and `e_value`
/// using an explicit 5-parameter [`CalibratedKaModel`] (`INV-3DI-KA-PAIRWISE-LEN-NORM-1`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "bit_score fits in f32 finite range and db_num_seqs is a continuous statistical search space multiplier"
)]
pub fn compute_local_pairwise_karlin_altschul_stats_with_model(
    raw_score: i32,
    query_len: u16,
    target_len: u16,
    db_num_seqs: u64,
    model: CalibratedKaModel,
) -> KarlinAltschulStats {
    let m = f64::from(query_len.max(1));
    let n = f64::from(target_len.max(1));
    let n_seqs = (db_num_seqs.max(1)) as f64;
    let eff_area = altschul_2001_effective_pairwise_area(m, n, model.params.k, model.edge);
    let clamped_raw = f64::from(raw_score.max(0));
    let bit_score_f64 = ((model.params.lambda * clamped_raw - model.params.k.ln())
        / core::f64::consts::LN_2)
        .max(0.0);
    let bit_score = bit_score_f64 as f32;
    let e_value = (n_seqs * eff_area * (-bit_score_f64).exp2()).clamp(0.0, 1.0e300);
    KarlinAltschulStats {
        raw_score,
        bit_score,
        e_value,
    }
}

/// Computes target-length-normalized pairwise Karlin-Altschul `bit_score` and `e_value`
/// $E_{\text{pair}} = N_{\text{seqs}} \cdot m_{\text{eff}} \cdot n_{\text{eff}} \cdot 2^{-B_{\text{SW}}}$
/// using explicit [`KarlinAltschulParams`] and Altschul et al. (2001) self-consistent edge adjustment
/// (`INV-3DI-KA-PAIRWISE-LEN-NORM-1`).
///
/// Provably strictly monotonic across all `(query_len >= 1, target_len >= 1)`:
/// decreasing in `raw_score`, strictly increasing in `query_len` and `target_len`, and linear in `db_num_seqs`.
#[inline]
#[must_use]
pub fn compute_local_pairwise_karlin_altschul_stats(
    raw_score: i32,
    query_len: u16,
    target_len: u16,
    db_num_seqs: u64,
    params: KarlinAltschulParams,
) -> KarlinAltschulStats {
    compute_local_pairwise_karlin_altschul_stats_with_model(
        raw_score,
        query_len,
        target_len,
        db_num_seqs,
        CalibratedKaModel::from_params(params),
    )
}

/// Computes a provably lossless lower bound on the integer raw score required for
/// [`compute_local_pairwise_karlin_altschul_stats_with_model`] to satisfy **both**
/// `e_value <= max_e_value` and `bit_score >= min_bit_score_floor` (`INV-DP-SCORE-GATE-1`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "db_num_seqs is a continuous search space multiplier and clamped raw score fits in i32"
)]
pub fn min_local_pairwise_raw_score_for_e_value_with_model(
    query_len: u16,
    target_len: u16,
    db_num_seqs: u64,
    max_e_value: f64,
    min_bit_score_floor: f64,
    model: CalibratedKaModel,
) -> i32 {
    let params = model.params;
    if !(params.lambda.is_finite() && params.lambda > 0.0 && params.k.is_finite() && params.k > 0.0)
    {
        return 1;
    }
    let min_bits_from_ev = if max_e_value.is_finite() && max_e_value > 0.0 {
        let m = f64::from(query_len.max(1));
        let n = f64::from(target_len.max(1));
        let n_seqs = (db_num_seqs.max(1)) as f64;
        let eff_area = altschul_2001_effective_pairwise_area(m, n, params.k, model.edge);
        let ratio = (n_seqs * eff_area) / max_e_value;
        if ratio.is_finite() && ratio > 1.0 {
            ratio.log2()
        } else {
            0.0
        }
    } else {
        0.0
    };
    let floor_bits = if min_bit_score_floor.is_finite() && min_bit_score_floor > 0.0 {
        min_bit_score_floor
    } else {
        0.0
    };
    let required_bits = min_bits_from_ev.max(floor_bits);
    let raw_f64 = (required_bits * core::f64::consts::LN_2 + params.k.ln()) / params.lambda;
    if !raw_f64.is_finite() || raw_f64 <= 1.0 {
        1
    } else if raw_f64 >= f64::from(i32::MAX) {
        i32::MAX
    } else {
        (raw_f64.floor() as i32).max(1)
    }
}

/// Computes a provably lossless lower bound on the integer raw score required for
/// [`compute_local_pairwise_karlin_altschul_stats`] to satisfy **both** `e_value <= max_e_value`
/// and `bit_score >= min_bit_score_floor` (`INV-DP-SCORE-GATE-1`).
///
/// Uses conservative floor rounding on `raw_score` so floating-point precision boundaries never
/// reject a borderline passing alignment.
#[inline]
#[must_use]
pub fn min_local_pairwise_raw_score_for_e_value(
    query_len: u16,
    target_len: u16,
    db_num_seqs: u64,
    max_e_value: f64,
    min_bit_score_floor: f64,
    params: KarlinAltschulParams,
) -> i32 {
    min_local_pairwise_raw_score_for_e_value_with_model(
        query_len,
        target_len,
        db_num_seqs,
        max_e_value,
        min_bit_score_floor,
        CalibratedKaModel::from_params(params),
    )
}

/// Solves the Altschul et al. (2001) / NCBI `blast_stat.c` database-wide self-consistent
/// finite-size edge-effect equation
/// $\ell = (\alpha / \lambda) \ln\!\big(K (m - \ell)(N_{\text{db}} - N_{\text{seqs}} \ell)\big) + \beta$
/// on $\ell \in [0, L_{\max}]$, where $L_{\max}$ is the smaller root of
/// $(m - \ell)(N_{\text{db}} - N_{\text{seqs}} \ell) = \max(m, N_{\text{db}}, 1)$, returning the
/// effective database search space $S_{\text{eff}} = (m - \ell)(N_{\text{db}} - N_{\text{seqs}} \ell)
/// \ge \max(m, N_{\text{db}}, 1.0)$ with $m_{\text{eff}} \ge 1.0$ and $N_{\text{db,eff}} \ge 1.0$
/// (`INV-KA-DB-TARGET-INVARIANCE-1`).
#[inline]
#[must_use]
fn altschul_2001_effective_db_search_space(
    m: f64,
    n_db: f64,
    n_seqs: f64,
    k_param: f64,
    edge: AltschulEdgeCorrection,
) -> f64 {
    let raw_space = (m * n_db).max(1.0);
    if !(k_param.is_finite() && k_param > 0.0 && edge.is_valid()) {
        return raw_space;
    }
    let kmndb = k_param * m * n_db;
    if !(kmndb.is_finite() && kmndb > 0.0) {
        return raw_space;
    }
    let init = edge.alpha_over_lambda * kmndb.ln() + edge.beta;
    if !(init.is_finite() && init > 0.0) {
        return raw_space;
    }
    let s_min = m.max(n_db).max(1.0);
    let c = (m * n_db - s_min).max(0.0);
    if c <= 0.0 {
        return s_min;
    }
    let b = m * n_seqs + n_db;
    let diff = m * n_seqs - n_db;
    let disc = diff * diff + 4.0 * n_seqs * s_min;
    // Citardauq formula avoids catastrophic cancellation in (b - sqrt(disc)) / (2 * n_seqs).
    let l_max = (2.0 * c) / (b + disc.sqrt());
    if !(l_max.is_finite() && l_max > 0.0) {
        return s_min;
    }
    let k_smin = k_param * s_min;
    if k_smin > 0.0 && l_max <= edge.alpha_over_lambda * k_smin.ln() + edge.beta {
        return s_min;
    }

    let mut lo = 0.0f64;
    let mut hi = l_max;
    let mut edge_l = if init < l_max { init } else { 0.5 * l_max };
    for _ in 0..24 {
        let eff_m = m - edge_l;
        let eff_ndb = n_db - n_seqs * edge_l;
        let prod = k_param * eff_m * eff_ndb;
        if !(prod.is_finite() && prod > 0.0) {
            hi = edge_l;
            edge_l = f64::midpoint(lo, hi);
            continue;
        }
        let residual = edge_l - (edge.alpha_over_lambda * prod.ln() + edge.beta);
        if residual < 0.0 {
            lo = edge_l;
        } else {
            hi = edge_l;
        }
        let deriv = 1.0 + edge.alpha_over_lambda * (1.0 / eff_m + n_seqs / eff_ndb);
        let newton = edge_l - residual / deriv;
        let next = if newton > lo && newton < hi {
            newton
        } else {
            f64::midpoint(lo, hi)
        };
        if (next - edge_l).abs() <= 1e-12 * l_max.max(1.0) {
            edge_l = next;
            break;
        }
        edge_l = next;
    }
    ((m - edge_l) * (n_db - n_seqs * edge_l)).max(s_min)
}

#[inline]
#[must_use]
fn resolve_db_effective_search_space_with_model(
    query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
    model: CalibratedKaModel,
) -> f64 {
    let m = f64::from(query_len.max(1));
    let (n_db, n_seqs) = if db_total_residues == 0 {
        (f64::from(target_len.max(1)), (db_num_seqs.max(1)) as f64)
    } else if db_num_seqs > 0 {
        (db_total_residues as f64, db_num_seqs as f64)
    } else {
        let n = f64::from(target_len.max(1));
        let n_db = (db_total_residues as f64).max(n);
        (n_db, (n_db / n).max(1.0))
    };
    altschul_2001_effective_db_search_space(m, n_db, n_seqs, model.params.k, model.edge)
}

/// Evaluates database-wide length-corrected Karlin-Altschul $E$-value directly from an
/// already-calibrated `bit_score` $S'$ using an explicit 5-parameter [`CalibratedKaModel`]
/// (`INV-KA-DB-TARGET-INVARIANCE-1`).
#[inline]
#[must_use]
pub fn compute_e_value_from_bit_score_with_model(
    bit_score: f64,
    query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
    model: CalibratedKaModel,
) -> f64 {
    if !bit_score.is_finite() {
        return f64::INFINITY;
    }
    let eff_space = resolve_db_effective_search_space_with_model(
        query_len,
        target_len,
        db_total_residues,
        db_num_seqs,
        model,
    );
    (eff_space * (-bit_score).exp2()).clamp(0.0, 1.0e300)
}

/// Evaluates database-wide length-corrected Karlin-Altschul $E$-value directly from an
/// already-calibrated `bit_score` $S'$ using Altschul (2001) Newton–Raphson effective search space
/// (`INV-KA-DB-TARGET-INVARIANCE-1`).
///
/// Fails closed to [`f64::INFINITY`] when `bit_score` is non-finite (`NaN` or `±Inf`). Whenever
/// `db_total_residues > 0 && db_num_seqs > 0`, the returned $E$-value is strictly invariant to
/// single-target length `target_len`.
#[inline]
#[must_use]
pub fn compute_e_value_from_bit_score(
    bit_score: f64,
    query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
    params: KarlinAltschulParams,
) -> f64 {
    compute_e_value_from_bit_score_with_model(
        bit_score,
        query_len,
        target_len,
        db_total_residues,
        db_num_seqs,
        CalibratedKaModel::from_params(params),
    )
}

/// Computes Karlin-Altschul `bit_score` and database-wide length-corrected `e_value` using an
/// explicit 5-parameter [`CalibratedKaModel`] (`INV-KA-DB-TARGET-INVARIANCE-1`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "bit_score is a non-negative log2 score bounded well within f32 finite range"
)]
pub fn compute_karlin_altschul_stats_with_model(
    raw_score: i32,
    query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
    model: CalibratedKaModel,
) -> KarlinAltschulStats {
    let clamped_raw = f64::from(raw_score.max(0));
    let bit_score_f64 = ((model.params.lambda * clamped_raw - model.params.k.ln())
        / core::f64::consts::LN_2)
        .max(0.0);
    let bit_score = bit_score_f64 as f32;
    let e_value = compute_e_value_from_bit_score_with_model(
        bit_score_f64,
        query_len,
        target_len,
        db_total_residues,
        db_num_seqs,
        model,
    );

    KarlinAltschulStats {
        raw_score,
        bit_score,
        e_value,
    }
}

/// Computes Karlin-Altschul `bit_score` and database-wide length-corrected `e_value` using explicit
/// [`KarlinAltschulParams`] and database residue / sequence counts (`INV-KA-DB-TARGET-INVARIANCE-1`).
///
/// Whenever `db_total_residues > 0 && db_num_seqs > 0`, the returned `e_value` is strictly invariant
/// to single-target length `target_len`.
#[inline]
#[must_use]
pub fn compute_karlin_altschul_stats_with_params(
    raw_score: i32,
    query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
    params: KarlinAltschulParams,
) -> KarlinAltschulStats {
    compute_karlin_altschul_stats_with_model(
        raw_score,
        query_len,
        target_len,
        db_total_residues,
        db_num_seqs,
        CalibratedKaModel::from_params(params),
    )
}

/// Computes Karlin-Altschul `bit_score` and length-corrected `e_value` using gapped BLOSUM62 (`-11/-1`)
/// parameters ($\lambda = 0.267, K = 0.041, H = 0.140$) and explicit database sequence count $N_{\text{seqs}}$
/// (`1D-13`, `INV-KA-DB-TARGET-INVARIANCE-1`).
#[inline]
#[must_use]
pub fn compute_karlin_altschul_stats_with_num_seqs(
    raw_score: i32,
    query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
) -> KarlinAltschulStats {
    compute_karlin_altschul_stats_with_params(
        raw_score,
        query_len,
        target_len,
        db_total_residues,
        db_num_seqs,
        KarlinAltschulParams::BLOSUM62_GAPPED,
    )
}

/// Computes Karlin-Altschul `bit_score` and length-corrected `e_value` using gapped BLOSUM62 (`-11/-1`)
/// parameters ($\lambda = 0.267, K = 0.041, H = 0.140$).
#[inline]
#[must_use]
pub fn compute_karlin_altschul_stats(
    raw_score: i32,
    query_len: u16,
    target_len: u16,
    db_total_residues: u64,
) -> KarlinAltschulStats {
    compute_karlin_altschul_stats_with_num_seqs(
        raw_score,
        query_len,
        target_len,
        db_total_residues,
        0,
    )
}

/// Computes the smallest integer alignment score `raw_score >= 1` whose Karlin-Altschul
/// E-value under `model` (`compute_karlin_altschul_stats_with_model`) is `<= max_e_value`
/// (`INV-DP-SCORE-GATE-1`, `INV-EVALUE-POLICY-DOMINANCE-1`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Analytic Karlin-Altschul inverse is clamped to [1, 100_000] and verified directly against compute_karlin_altschul_stats_with_model"
)]
pub fn min_raw_score_for_e_value_with_model(
    query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
    max_e_value: f64,
    model: CalibratedKaModel,
) -> i32 {
    let params = model.params;
    if max_e_value <= 0.0
        || max_e_value.is_nan()
        || !(params.lambda.is_finite()
            && params.lambda > 0.0
            && params.k.is_finite()
            && params.k > 0.0)
    {
        return i32::MAX;
    }
    if compute_karlin_altschul_stats_with_model(
        1,
        query_len,
        target_len,
        db_total_residues,
        db_num_seqs,
        model,
    )
    .e_value
        <= max_e_value
    {
        return 1;
    }

    let eff_space = resolve_db_effective_search_space_with_model(
        query_len,
        target_len,
        db_total_residues,
        db_num_seqs,
        model,
    );

    let ratio = eff_space / max_e_value;
    if ratio <= 1.0 {
        return 1;
    }
    let req_bits = ratio.log2();
    let approx = ((req_bits * core::f64::consts::LN_2 + params.k.ln()) / params.lambda).floor();
    let mut score = approx.clamp(1.0, 100_000.0) as i32;

    while score > 1
        && compute_karlin_altschul_stats_with_model(
            score - 1,
            query_len,
            target_len,
            db_total_residues,
            db_num_seqs,
            model,
        )
        .e_value
            <= max_e_value
    {
        score -= 1;
    }
    while score < 100_000
        && compute_karlin_altschul_stats_with_model(
            score,
            query_len,
            target_len,
            db_total_residues,
            db_num_seqs,
            model,
        )
        .e_value
            > max_e_value
    {
        score += 1;
    }
    score
}

/// Computes the smallest integer alignment score `raw_score >= 1` whose Karlin-Altschul
/// E-value (`compute_karlin_altschul_stats_with_num_seqs(raw_score, query_len, target_len, db_total_residues, db_num_seqs).e_value`)
/// is `<= max_e_value` (`INV-DP-SCORE-GATE-1`, `INV-KA-DB-TARGET-INVARIANCE-1`, `1D-13`).
#[inline]
#[must_use]
pub fn min_raw_score_for_e_value_with_num_seqs(
    query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
    max_e_value: f64,
) -> i32 {
    min_raw_score_for_e_value_with_model(
        query_len,
        target_len,
        db_total_residues,
        db_num_seqs,
        max_e_value,
        CalibratedKaModel::BLOSUM62_GAPPED_11_1,
    )
}

/// Computes the smallest integer alignment score `raw_score >= 1` whose Karlin-Altschul
/// E-value (`compute_karlin_altschul_stats(raw_score, query_len, target_len, db_total_residues).e_value`)
/// is `<= max_e_value` (`INV-DP-SCORE-GATE-1`).
///
/// Guaranteed to agree bit-for-bit with [`compute_karlin_altschul_stats`]: any `score < result`
/// either is `< 1` or produces `e_value > max_e_value`.
#[inline]
#[must_use]
pub fn min_raw_score_for_e_value(
    query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    max_e_value: f64,
) -> i32 {
    min_raw_score_for_e_value_with_num_seqs(
        query_len,
        target_len,
        db_total_residues,
        0,
        max_e_value,
    )
}

/// Unified 1-half-bit deadzone applied to single-sequence Hauser et al. (2016) local sliding-window
/// (`radius = 10`) composition bias penalties across Pass-1 query/target bias, `seq_dp`,
/// `hhsearch_db`, and audit CBS accounting (`[-6, 0] -> [-5, 0]`).
///
/// Under 21-aa single-sequence BLOSUM62 windows (where every column is a sharp delta function),
/// unbiased globular secondary structures produce $\mathbb{E}[\max(\bar{s}_{\text{win}} - \mu_{\text{bg}}, 0)] \approx 0.5$
/// half-bits (rounding to `-1`), which under Local SW (`max(..., 0)`) prematurely truncates ~25–35%
/// identity helices. Profile-derived `compute_profile_local_composition_bias` already attenuates
/// variable columns via `VARIABLE_BG_PROFILE_AA` and therefore retains full `[-6, 0]` Hauser precision.
pub const LOCAL_COMP_BIAS_DEADZONE: i8 = 1;

/// Applies the canonical [`LOCAL_COMP_BIAS_DEADZONE`] (`+1`, clamped to `<= 0`) to a raw
/// Hauser et al. (2016) local composition-bias penalty in `[-6, 0]`, returning `[-5, 0]`.
#[inline]
#[must_use]
pub const fn apply_local_comp_bias_deadzone(raw_bias: i8) -> i8 {
    let shifted = raw_bias.saturating_add(LOCAL_COMP_BIAS_DEADZONE);
    if shifted > 0 { 0 } else { shifted }
}

/// Computes MMseqs2-style (Hauser et al. 2016) local sliding-window (`radius = 10`, `|W(i)| <= 21`,
/// excluding center self-match $j = i$) positional log-odds bias corrections in `[-5, 0]` (with
/// unified [`LOCAL_COMP_BIAS_DEADZONE`]) into `out_delta` using an $O(1)$ incremental 20-AA window
/// histogram against Robinson & Robinson (1991) background expected scores (`0` heap allocations
/// when capacity suffices).
pub fn compute_local_composition_bias(seq: &[Residue], out_delta: &mut Vec<i8>) {
    const RADIUS: usize = 10;
    out_delta.clear();
    out_delta.resize(seq.len(), 0i8);
    if seq.is_empty() {
        return;
    }

    let mut counts = [0u16; 20];
    let mut canon_in_win = 0u16;
    let mut win_start = 0usize;
    let mut win_end = 0usize; // exclusive

    for (i, slot) in out_delta.iter_mut().enumerate() {
        let target_start = i.saturating_sub(RADIUS);
        let target_end = (i + RADIUS + 1).min(seq.len());
        while win_end < target_end {
            let r_idx = seq[win_end].as_usize();
            if r_idx < 20 {
                counts[r_idx] += 1;
                canon_in_win += 1;
            }
            win_end += 1;
        }
        while win_start < target_start {
            let r_idx = seq[win_start].as_usize();
            if r_idx < 20 {
                counts[r_idx] -= 1;
                canon_in_win -= 1;
            }
            win_start += 1;
        }

        let q_idx = seq[i].as_usize();
        if q_idx < 20 && canon_in_win > 1 {
            let row = &BLOSUM62_SCORES[q_idx];
            let mut win_score_sum = -i32::from(row[q_idx]);
            for (&cnt, &score) in counts.iter().zip(row.iter()) {
                win_score_sum += i32::from(cnt) * i32::from(score);
            }
            let local_mean = (win_score_sum as f32) / f32::from(canon_in_win - 1);
            let delta_s = (local_mean - BLOSUM62_BG_EXPECTED_SCORE[q_idx]).max(0.0);
            let max_drop = f32::from((row[q_idx] - 1).clamp(0, 6));
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Clamped to [0.0, max_drop] (<= 6.0) before negating and casting to i8"
            )]
            let raw_delta = -(delta_s.round().clamp(0.0, max_drop) as i8);
            *slot = apply_local_comp_bias_deadzone(raw_delta);
        }
    }
}

/// Computes Foldseek/Hauser-style (Hauser et al. 2016; van Kempen et al. 2024) query-side
/// `State3Di-v2` local sliding-window (`radius = 20`, `|W(i)| <= 41`, excluding center self-match
/// $j = i$, `0.45` damping scale) positional bias corrections in `[-6, 0]` into `out_delta` using
/// an $O(1)$-update 20-state stack histogram against empirical [`STATE3DI_BG_EXPECTED_SCORE`]
/// (`0` heap allocations when capacity suffices; `INV-3DI-LOCAL-COMP-BIAS-SIMD-2`).
///
/// The `radius = 20` (`W = 41`) window spans multiple globular secondary-structure elements while
/// the `0.45` damping factor (Pareto-optimal on `CalibrationFit`: `0.000` ROC1 loss on Joint,
/// `+0.007` ROC1 gain on Pure, while maintaining active `K = 0.005` edge correction) and
/// `(S_3Di(q, q) - 1).clamp(0, 6)` cap ensure identical structural matches retain strictly positive
/// self-score (`>= +1`) while strongly attenuating repetitive all-$\alpha$ helical bundles, coiled
/// coils, and $\beta$-solenoid false-positive tails.
pub fn compute_3di_local_composition_bias(seq_3di: &[State3Di], out_delta: &mut Vec<i8>) {
    const RADIUS: usize = 20;
    const DAMPING_SCALE: f32 = 0.45;
    const MAX_DROP_CAP: i8 = 6;

    out_delta.clear();
    out_delta.resize(seq_3di.len(), 0i8);
    if seq_3di.is_empty() {
        return;
    }

    let mut counts = [0u16; 20];
    let mut canon_in_win = 0u16;
    let mut win_start = 0usize;
    let mut win_end = 0usize; // exclusive

    for (i, slot) in out_delta.iter_mut().enumerate() {
        let target_start = i.saturating_sub(RADIUS);
        let target_end = (i + RADIUS + 1).min(seq_3di.len());
        while win_end < target_end {
            let s_idx = seq_3di[win_end].as_usize();
            if s_idx < 20 {
                counts[s_idx] += 1;
                canon_in_win += 1;
            }
            win_end += 1;
        }
        while win_start < target_start {
            let s_idx = seq_3di[win_start].as_usize();
            if s_idx < 20 {
                counts[s_idx] -= 1;
                canon_in_win -= 1;
            }
            win_start += 1;
        }

        let q_idx = seq_3di[i].as_usize();
        if q_idx < 20 && canon_in_win > 1 {
            let row = &FOLDSEEK_3DI_SCORES[q_idx];
            let mut win_score_sum = -i32::from(row[q_idx]);
            for (&cnt, &score) in counts.iter().zip(row.iter()) {
                win_score_sum += i32::from(cnt) * i32::from(score);
            }
            #[expect(
                clippy::cast_precision_loss,
                reason = "|win_score_sum| <= 40 * 14 = 560 fits losslessly in f32 mantissa"
            )]
            let local_mean = (win_score_sum as f32) / f32::from(canon_in_win - 1);
            let damped_delta =
                ((local_mean - STATE3DI_BG_EXPECTED_SCORE[q_idx]) * DAMPING_SCALE).max(0.0);
            let max_drop = f32::from((row[q_idx] - 1).clamp(0, MAX_DROP_CAP));
            #[expect(
                clippy::cast_possible_truncation,
                reason = "clamped to [0.0, max_drop] (<= 6.0) before negating and casting to i8"
            )]
            {
                *slot = -(damped_delta.round().clamp(0.0, max_drop) as i8);
            }
        }
    }
}

/// Sentinel stored in target composition-bias slices for columns masked by Wootton & Federhen
/// (1993) `SEG-20` ($H_{20} \le 2.20\text{ bits}$). DP cells at a masked column evaluate
/// `min(scores_q[t_j], scores_q[Residue::X]) + q_bias <= 0`, crushing spurious positive matches
/// without ever inflating negative mismatch penalties (`-12..-2`) up to `scores_q[X]` (`-1..0`).
pub const TARGET_BIAS_SEG20_MASKED: i8 = i8::MIN;

/// Fixed local sliding-window width (`residues`, matching `SEG-20` and `2 * RADIUS`) used by
/// [`prepare_target_seg20_and_comp_bias`] to detect localized compositionally biased domains
/// strictly independently of global target length.
pub const TARGET_BIAS_LOCAL_WINDOW: usize = 20;

/// Minimum contiguous local-window (`TARGET_BIAS_LOCAL_WINDOW = 20` residues, i.e., `>= 0.5`
/// deadzoned half-bits/residue) unmasked composition-bias penalty required to dispatch an unmasked
/// target to [`TargetMaskAndBiasState::BiasOnly`].
///
/// Strictly invariant to appending unrelated globular domains of arbitrary length while keeping
/// unbiased globular proteins on the fast `Clean` SIMD path.
pub const TARGET_BIAS_MIN_LOCAL_WINDOW_PENALTY: i32 = 10;

/// Evaluates canonical Wootton & Federhen (1993) `SEG-20` target low-complexity masking
/// ($H_{20} \le 2.20\text{ bits}$, `n_canon >= 10`, pure Shannon entropy without IDR hydrophobicity
/// exemption) and Hauser et al. (2016) local sliding-window (`radius = 10`, 1-half-bit deadzone,
/// range `[-5, 0]`) target composition bias in a single zero-allocation pass reusing
/// `out_target_bias`.
///
/// - Every `SEG-20`-masked position is encoded as [`TARGET_BIAS_SEG20_MASKED`] (`i8::MIN`).
/// - Every unmasked position holds its deadzoned Hauser (2016) bias in `[-5, 0]`.
/// - Triggering on unmasked targets is strictly local (maximum contiguous 20-residue window
///   penalty `>= TARGET_BIAS_MIN_LOCAL_WINDOW_PENALTY`), never gated by global target length.
#[must_use]
pub fn prepare_target_seg20_and_comp_bias(
    target: &[Residue],
    out_target_bias: &mut Vec<i8>,
) -> TargetMaskAndBiasState {
    use crate::biophysics::composition::{
        SEG20_LOW_COMPLEXITY_THRESHOLD_Q10, for_each_seg20_window,
    };

    if target.is_empty() {
        out_target_bias.clear();
        return TargetMaskAndBiasState::Clean;
    }

    compute_local_composition_bias(target, out_target_bias);

    let mut any_masked = false;
    let mut masked_until = 0usize;
    for_each_seg20_window::<false, _>(target, 0, |win| {
        if win.sum_q10 >= SEG20_LOW_COMPLEXITY_THRESHOLD_Q10[usize::from(win.n_canon)] {
            any_masked = true;
            let fill_start = win.win_start.max(masked_until);
            if fill_start < win.win_end {
                out_target_bias[fill_start..win.win_end].fill(TARGET_BIAS_SEG20_MASKED);
                masked_until = win.win_end;
            }
        }
    });

    let unmasked_pen = |b: i8| -> i32 {
        if b < 0 && b != TARGET_BIAS_SEG20_MASKED {
            -i32::from(b)
        } else {
            0
        }
    };

    let mut total_unmasked_penalty = 0i32;
    let mut win_penalty = 0i32;
    let mut max_local_window_penalty = 0i32;
    for (idx, &b) in out_target_bias.iter().enumerate() {
        let p = unmasked_pen(b);
        total_unmasked_penalty = total_unmasked_penalty.saturating_add(p);
        win_penalty = win_penalty.saturating_add(p);
        if idx >= TARGET_BIAS_LOCAL_WINDOW {
            win_penalty -= unmasked_pen(out_target_bias[idx - TARGET_BIAS_LOCAL_WINDOW]);
        }
        if win_penalty > max_local_window_penalty {
            max_local_window_penalty = win_penalty;
        }
    }

    let any_bias = if any_masked {
        total_unmasked_penalty > 0
    } else {
        max_local_window_penalty >= TARGET_BIAS_MIN_LOCAL_WINDOW_PENALTY
    };

    match (any_masked, any_bias) {
        (false, false) => TargetMaskAndBiasState::Clean,
        (true, false) => TargetMaskAndBiasState::MaskedOnly,
        (false, true) => TargetMaskAndBiasState::BiasOnly,
        (true, true) => TargetMaskAndBiasState::MaskedAndBiased,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        compute_karlin_altschul_stats, compute_local_composition_bias, min_raw_score_for_e_value,
    };
    use crate::types::Residue;

    #[test]
    fn min_raw_score_for_e_value_exact_boundary_and_monotonicity() {
        for &q_len in &[15u16, 60, 180, 420] {
            for &t_len in &[20u16, 90, 210, 800] {
                for &db_res in &[10_000u64, 5_000_000, 250_000_000] {
                    let mut prev_floor = 1i32;
                    for &max_ev in &[1.0e5f64, 50.0, 1.0, 1.0e-3, 1.0e-10, 1.0e-30] {
                        let floor = min_raw_score_for_e_value(q_len, t_len, db_res, max_ev);
                        assert!(
                            floor >= prev_floor,
                            "Floor must increase as max_ev tightens"
                        );
                        prev_floor = floor;
                        let at_floor =
                            compute_karlin_altschul_stats(floor, q_len, t_len, db_res).e_value;
                        assert!(
                            at_floor <= max_ev,
                            "score={floor} must satisfy e_value ({at_floor}) <= {max_ev}"
                        );
                        if floor > 1 {
                            let below =
                                compute_karlin_altschul_stats(floor - 1, q_len, t_len, db_res)
                                    .e_value;
                            assert!(
                                below > max_ev,
                                "score={} must have e_value ({below}) > {max_ev}",
                                floor - 1
                            );
                        }
                    }
                }
            }
        }
        assert_eq!(
            min_raw_score_for_e_value(100, 100, 1_000_000, 0.0),
            i32::MAX
        );
        assert_eq!(
            min_raw_score_for_e_value(100, 100, 1_000_000, f64::NAN),
            i32::MAX
        );
    }

    #[test]
    fn db_edge_correction_ncbi_blast_parity_target_invariance_and_exact_inverse() {
        use super::{
            compute_karlin_altschul_stats_with_num_seqs, min_raw_score_for_e_value_with_num_seqs,
        };

        // 1. Strict invariance to single-target length n when db_total_residues > 0 && db_num_seqs > 0
        //    (eliminating the legacy ~3.9x target-length error and non-monotone inversion).
        let n_db = 200_000_000u64;
        let n_seqs = 570_000u64; // Swiss-Prot scale (~351 aa mean length)
        let ref_stats = compute_karlin_altschul_stats_with_num_seqs(120, 300, 300, n_db, n_seqs);
        for &t_len in &[25u16, 50, 100, 300, 1000, 5000] {
            let st = compute_karlin_altschul_stats_with_num_seqs(120, 300, t_len, n_db, n_seqs);
            assert_eq!(
                st.e_value.to_bits(),
                ref_stats.e_value.to_bits(),
                "DB E-value must be strictly invariant to target_len={t_len}"
            );
            assert_eq!(st.bit_score.to_bits(), ref_stats.bit_score.to_bits());
        }

        // 2. Quantitative Altschul et al. (2001) / NCBI `blast_stat.c` fixed-point parity:
        //    m = 300, N_db = 1e8, N_seqs = 300_000, BLOSUM62 gapped 11/1
        //    (lambda = 0.267, K = 0.041, H = 0.140, alpha = 1.9, beta = -30.0).
        //    Exact fixed point l* = (1.9 / 0.267) * ln(0.041 * (300 - l*) * (1e8 - 300_000 * l*)) - 30.0
        //    solves to l* ≈ 112.66, S_eff = (300 - l*)(1e8 - 300_000 * l*) ≈ 1.2403e10.
        let blast_ref =
            compute_karlin_altschul_stats_with_num_seqs(120, 300, 50, 100_000_000, 300_000);
        let expected_bits = (0.267_f64 * 120.0 - 0.041_f64.ln()) / core::f64::consts::LN_2;
        assert!((f64::from(blast_ref.bit_score) - expected_bits).abs() < 1e-4);
        let eff_space = blast_ref.e_value * expected_bits.exp2();
        assert!(
            (eff_space - 1.2403e10).abs() / 1.2403e10 < 1e-3,
            "Expected Altschul (2001) beta=-30 effective DB search space ~1.2403e10, got {eff_space:.4e}"
        );

        // 3. Monotonicity across short-query floor (m <= 84 -> S_eff = N_db), short-query escape
        //    regime (m = 85, 90, 100 escaping the floor thanks to beta = -30), and interior root:
        let mut prev_e = 0.0f64;
        for q_len in [
            1u16, 10, 20, 50, 70, 80, 85, 90, 100, 120, 150, 250, 500, 1000,
        ] {
            let st = compute_karlin_altschul_stats_with_num_seqs(120, q_len, 200, n_db, n_seqs);
            assert!(
                st.e_value >= prev_e,
                "DB E-value must be monotonically non-decreasing in query_len={q_len}: {} < {prev_e}",
                st.e_value
            );
            prev_e = st.e_value;
        }

        // 4. Exact integer inverse verification for min_raw_score_for_e_value_with_num_seqs across regimes
        //    including pathological db_num_seqs > db_total_residues.
        for &(q_len, t_len, db_res, db_seqs) in &[
            (20u16, 50u16, 200_000_000u64, 570_000u64),
            (300, 50, 100_000_000, 300_000),
            (300, 4000, 100_000_000, 300_000),
            (50, 50, 100, 200), // pathological db_num_seqs > db_total_residues
        ] {
            for &max_ev in &[10.0f64, 1e-2, 1e-6, 1e-20] {
                let floor =
                    min_raw_score_for_e_value_with_num_seqs(q_len, t_len, db_res, db_seqs, max_ev);
                let at_floor = compute_karlin_altschul_stats_with_num_seqs(
                    floor, q_len, t_len, db_res, db_seqs,
                )
                .e_value;
                assert!(at_floor <= max_ev, "at_floor={at_floor} > {max_ev}");
                if floor > 1 {
                    let below = compute_karlin_altschul_stats_with_num_seqs(
                        floor - 1,
                        q_len,
                        t_len,
                        db_res,
                        db_seqs,
                    )
                    .e_value;
                    assert!(below > max_ev, "below={below} <= {max_ev}");
                }
            }
        }
    }

    #[test]
    fn db_edge_correction_altschul_2001_beta_minus_30_short_query_and_scale_invariance() {
        use super::{
            AltschulEdgeCorrection, KarlinAltschulParams,
            compute_karlin_altschul_stats_with_num_seqs,
        };

        let n_db = 200_000_000u64;
        let n_seqs = 570_000u64; // Swiss-Prot scale (~351 aa mean length)
        let expected_bits = (0.267_f64 * 120.0 - 0.041_f64.ln()) / core::f64::consts::LN_2;

        // Queries m = 20, 70, 80 (< m_crit ≈ 84.6 against Swiss-Prot N_db=2e8) floor safely at S_eff == N_db
        for &floor_m in &[20u16, 70, 80] {
            let sq = compute_karlin_altschul_stats_with_num_seqs(120, floor_m, 200, n_db, n_seqs);
            let s_eff = sq.e_value * expected_bits.exp2();
            assert!(
                (s_eff - (n_db as f64)).abs() / (n_db as f64) < 1e-9,
                "Short query m={floor_m} must floor at S_eff == N_db ({n_db}), got {s_eff:.4e}"
            );
        }

        // Short queries m = 85, 90, 100 escape the floor cleanly under beta = -30 (m=100 -> ~8.91e8)
        for &esc_m in &[85u16, 90, 100] {
            let sq = compute_karlin_altschul_stats_with_num_seqs(120, esc_m, 200, n_db, n_seqs);
            let s_eff = sq.e_value * expected_bits.exp2();
            assert!(
                s_eff > (n_db as f64),
                "Short query m={esc_m} must escape N_db floor under beta=-30, got {s_eff:.4e}"
            );
        }
        let q100 = compute_karlin_altschul_stats_with_num_seqs(120, 100, 200, n_db, n_seqs);
        let eff_100 = q100.e_value * expected_bits.exp2();
        assert!(
            (eff_100 - 8.9095e8).abs() / 8.9095e8 < 1e-3,
            "Expected m=100 Swiss-Prot effective search space ~8.91e8, got {eff_100:.4e}"
        );

        // Small-search-space regime where (alpha/lambda)*ln(K*m*N_db) + beta <= 0 -> l* = 0, S_eff = m*N_db
        let small_st = compute_karlin_altschul_stats_with_num_seqs(40, 20, 50, 50, 1);
        let small_bits = (0.267_f64 * 40.0 - 0.041_f64.ln()) / core::f64::consts::LN_2;
        let small_eff = small_st.e_value * small_bits.exp2();
        assert!(
            (small_eff - 1000.0).abs() < 1e-6,
            "Tiny DB with (alpha/lambda)*ln(K*m*N_db)+beta <= 0 must yield l*=0 (S_eff=1000), got {small_eff}"
        );

        // Scale invariance: for_joint_weights(2, 0) retains identical BLOSUM62_GAPPED edge correction
        let scaled_params = KarlinAltschulParams::for_joint_weights(2, 0);
        assert_eq!(
            scaled_params.edge_correction(),
            AltschulEdgeCorrection::BLOSUM62_GAPPED
        );
        assert_eq!(
            KarlinAltschulParams::JOINT_3DI_1D_GAPPED
                .edge_correction()
                .beta,
            0.0
        );
    }

    #[test]
    fn mmseqs2_local_composition_bias_suppresses_mixed_basic_and_acidic_tracts() {
        // Alternating K/R basic tract where neither K (5) nor R (5) reaches >= 6 counts in the window,
        // flanked by neutral A/G/S/T context.
        let seq: Vec<Residue> = "AGSTAGSTAGSTAGSTAGSTKRKRKRKRKRAGSTAGSTAGSTAGSTAGST"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let mut bias = Vec::new();
        compute_local_composition_bias(&seq, &mut bias);
        assert_eq!(bias.len(), seq.len());
        for &pos in &[20usize, 21, 22, 23, 24, 25, 26, 27, 28, 29] {
            assert!(
                bias[pos] < 0 && bias[pos] >= -6,
                "Expected negative MMseqs2 composition bias on alternating K/R tract at pos {pos}, got {}",
                bias[pos]
            );
        }

        // Alternating D/E acidic tract (5 D + 5 E)
        let acidic_seq: Vec<Residue> = "AGSTAGSTAGSTAGSTAGSTDEDEDEDEDEAGSTAGSTAGSTAGSTAGST"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        compute_local_composition_bias(&acidic_seq, &mut bias);
        for &pos in &[20usize, 21, 22, 23, 24, 25, 26, 27, 28, 29] {
            assert!(
                bias[pos] < 0 && bias[pos] >= -6,
                "Expected negative MMseqs2 composition bias on alternating D/E tract at pos {pos}, got {}",
                bias[pos]
            );
        }
    }

    #[test]
    fn local_pairwise_karlin_altschul_strictly_monotonic_in_short_and_long_target_regimes() {
        let params = super::KarlinAltschulParams::JOINT_3DI_1D_GAPPED;
        // Short-target regime (n < m): m = 300, n in 10..=60
        let mut prev_e = 0.0f64;
        for n in 10u16..=60 {
            let st =
                super::compute_local_pairwise_karlin_altschul_stats(140, 300, n, 15_000, params);
            assert!(
                st.e_value > prev_e,
                "Expected strict increase in E_pair as target_len grows (n={n}): {} <= {prev_e}",
                st.e_value
            );
            prev_e = st.e_value;
        }

        // Long-target regime (n > m): m = 50, n in 200..=1000
        let mut prev_e_long = 0.0f64;
        for n in (200u16..=1000).step_by(25) {
            let st =
                super::compute_local_pairwise_karlin_altschul_stats(120, 50, n, 15_000, params);
            assert!(
                st.e_value > prev_e_long,
                "Expected strict increase in E_pair in long-target regime (n={n}): {} <= {prev_e_long}",
                st.e_value
            );
            prev_e_long = st.e_value;
        }

        // Score monotonicity & linear db_num_seqs scaling
        let s_low =
            super::compute_local_pairwise_karlin_altschul_stats(100, 150, 150, 1_000, params);
        let s_high =
            super::compute_local_pairwise_karlin_altschul_stats(200, 150, 150, 1_000, params);
        assert!(s_high.bit_score > s_low.bit_score && s_high.e_value < s_low.e_value);
        let s_1000x =
            super::compute_local_pairwise_karlin_altschul_stats(150, 150, 150, 1_000_000, params);
        let s_1x =
            super::compute_local_pairwise_karlin_altschul_stats(150, 150, 150, 1_000, params);
        assert!(((s_1000x.e_value / s_1x.e_value) - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn foldseek_structural_bit_score_and_two_stratum_rank_key_order_correctly() {
        use super::{Structural3DiRankKey, compute_foldseek_structural_bit_score};
        use core::cmp::Ordering;

        let s_good = compute_foldseek_structural_bit_score(50.0, 0.65, Some(0.60));
        let s_fp = compute_foldseek_structural_bit_score(50.0, 0.17, Some(0.15));
        assert!(s_good > s_fp * 3.0);
        assert_eq!(
            compute_foldseek_structural_bit_score(f32::NAN, 0.5, Some(0.5)),
            0.0
        );
        assert_eq!(
            compute_foldseek_structural_bit_score(50.0, f32::NAN, Some(0.5)),
            0.0
        );
        assert_eq!(
            compute_foldseek_structural_bit_score(50.0, 0.5, Some(f32::NAN)),
            0.0
        );

        // Verified 3D fold ALWAYS outranks unsuperposed fallback even if fallback has higher bit_score
        let verified = Structural3DiRankKey::from_metrics(40.0, 1e-4, 0.65, Some(0.60), 120, 1);
        let failed_frame = Structural3DiRankKey::from_metrics(80.0, 1e-10, 0.80, None, 240, 2);
        assert_eq!(verified.cmp_best_first(failed_frame), Ordering::Less);

        // Within UnverifiedFallback (query_frame = None), lower e_value ALWAYS outranks higher raw bit_score
        let compact_better_eval =
            Structural3DiRankKey::from_metrics(42.0, 1e-5, 0.50, None, 130, 10);
        let long_worse_eval = Structural3DiRankKey::from_metrics(45.0, 1e-3, 0.55, None, 140, 11);
        assert_eq!(
            compact_better_eval.cmp_best_first(long_worse_eval),
            Ordering::Less
        );
    }

    #[test]
    fn min_local_pairwise_raw_score_for_e_value_is_provably_lossless() {
        let params = super::KarlinAltschulParams::BLOSUM62_GAPPED;
        for &q_len in &[16u16, 60, 150, 500, 2000] {
            for &t_len in &[16u16, 80, 200, 800] {
                for &db_num_seqs in &[1u64, 1_000, 1_305_729] {
                    for &(max_ev, min_bits) in &[(1e-3, 25.0), (1e-4, 35.0), (1e-6, 25.0)] {
                        let floor = super::min_local_pairwise_raw_score_for_e_value(
                            q_len,
                            t_len,
                            db_num_seqs,
                            max_ev,
                            min_bits,
                            params,
                        );
                        assert!(floor >= 1);
                        if floor > 1 {
                            let below = super::compute_local_pairwise_karlin_altschul_stats(
                                floor - 1,
                                q_len,
                                t_len,
                                db_num_seqs,
                                params,
                            );
                            assert!(
                                below.e_value > max_ev || f64::from(below.bit_score) < min_bits,
                                "floor-1={} must fail gate for q={q_len} t={t_len} db={db_num_seqs} max_ev={max_ev} min_bits={min_bits}: got ev={} bits={}",
                                floor - 1,
                                below.e_value,
                                below.bit_score
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn compute_e_value_from_bit_score_target_invariance_and_parity() {
        let params = super::KarlinAltschulParams::BLOSUM62_GAPPED;
        // Exact parity with compute_karlin_altschul_stats_with_params for integer raw scores
        for raw_score in [0i32, 30, 80, 200] {
            let stats = super::compute_karlin_altschul_stats_with_params(
                raw_score, 150, 240, 50_000_000, 150_000, params,
            );
            let exact_bits = ((params.lambda * f64::from(raw_score.max(0)) - params.k.ln())
                / core::f64::consts::LN_2)
                .max(0.0);
            let ev = super::compute_e_value_from_bit_score(
                exact_bits, 150, 240, 50_000_000, 150_000, params,
            );
            assert_eq!(ev.to_bits(), stats.e_value.to_bits());
        }

        // INV-KA-DB-TARGET-INVARIANCE-1: strictly invariant to target_len when db counts are set
        let e_short =
            super::compute_e_value_from_bit_score(42.5, 180, 40, 50_000_000, 150_000, params);
        let e_long =
            super::compute_e_value_from_bit_score(42.5, 180, 2_500, 50_000_000, 150_000, params);
        assert_eq!(e_short.to_bits(), e_long.to_bits());

        // Monotonicity across negative/positive bit scores & fail-closed non-finite handling
        let e_neg =
            super::compute_e_value_from_bit_score(-5.0, 180, 200, 50_000_000, 150_000, params);
        let e_zero =
            super::compute_e_value_from_bit_score(0.0, 180, 200, 50_000_000, 150_000, params);
        assert!(e_neg > e_zero && e_neg <= 1.0e300);
        for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                super::compute_e_value_from_bit_score(
                    non_finite, 180, 200, 50_000_000, 150_000, params
                ),
                f64::INFINITY
            );
        }
    }

    #[test]
    fn prepare_target_seg20_and_comp_bias_is_strictly_local_and_length_invariant() {
        // 1. Long diverse globular protein with tiny localized bump (< TARGET_BIAS_MIN_LOCAL_WINDOW_PENALTY = 10) stays Clean
        let globular_block = b"ACDEFGHIKLMNPQRSTVWYMKVTGWDLCHNPQRSYFEIAVLKRTDGHWPCNYFMQISAE";
        let mut long_globular: Vec<Residue> = globular_block
            .iter()
            .cycle()
            .take(600)
            .map(|&b| Residue::from_ascii(b).expect("valid amino acid"))
            .collect();
        for slot in &mut long_globular[250..258] {
            *slot = Residue::E;
        }
        let mut bias = Vec::new();
        let state = super::prepare_target_seg20_and_comp_bias(&long_globular, &mut bias);
        assert_eq!(
            state,
            super::TargetMaskAndBiasState::Clean,
            "long diverse globular protein with tiny localized noise must stay Clean"
        );

        // 2. Short 18-aa poly-E peptide (< 20 aa so SEG-20 does not fire) triggers BiasOnly
        let short_polye = vec![Residue::E; 18];
        let short_state = super::prepare_target_seg20_and_comp_bias(&short_polye, &mut bias);
        assert_eq!(
            short_state,
            super::TargetMaskAndBiasState::BiasOnly,
            "short <20 aa poly-E peptide must trigger BiasOnly"
        );

        // 3. Strict locality invariance: embedding a localized TM domain or alternating K/R domain
        //    inside arbitrarily long globular hosts (500..4000 aa) must ALWAYS preserve BiasOnly.
        let tm_domain: Vec<Residue> =
            b"LLIAVFLVIALVGLLIAVFMLLIAVFLVIALVGLLIAVFMLLIAVFLVIALVGLLIAVFM"
                .iter()
                .map(|&b| Residue::from_ascii(b).expect("valid aa"))
                .collect();
        assert_eq!(
            super::prepare_target_seg20_and_comp_bias(&tm_domain, &mut bias),
            super::TargetMaskAndBiasState::BiasOnly
        );
        for flank_len in [250usize, 1_000, 2_000] {
            let mut host: Vec<Residue> = globular_block
                .iter()
                .cycle()
                .take(flank_len)
                .map(|&b| Residue::from_ascii(b).expect("valid aa"))
                .collect();
            host.extend_from_slice(&tm_domain);
            host.extend(
                globular_block
                    .iter()
                    .cycle()
                    .take(flank_len)
                    .map(|&b| Residue::from_ascii(b).expect("valid aa")),
            );
            let host_state = super::prepare_target_seg20_and_comp_bias(&host, &mut bias);
            assert_eq!(
                host_state,
                super::TargetMaskAndBiasState::BiasOnly,
                "embedded TM domain must stay BiasOnly regardless of globular host flank_len={flank_len}"
            );
        }

        // 4. Long 600-aa globular protein with a 24-aa poly-E tract still fires SEG-20 masking
        for slot in &mut long_globular[250..274] {
            *slot = Residue::E;
        }
        let masked_state = super::prepare_target_seg20_and_comp_bias(&long_globular, &mut bias);
        assert!(
            matches!(
                masked_state,
                super::TargetMaskAndBiasState::MaskedOnly
                    | super::TargetMaskAndBiasState::MaskedAndBiased
            ),
            "long globular protein with 24-aa poly-E tract must still fire SEG-20 masking, got {masked_state:?}"
        );
    }

    #[test]
    fn joint_karlin_altschul_mgf_is_ratio_aware_scale_invariant_and_has_calibrated_h() {
        use super::{KarlinAltschulParams, solve_joint_1d_3di_ungapped_karlin_params};
        use crate::blosum::{BLOSUM62_BG_PROBS, BLOSUM62_SCORES, FOLDSEEK_3DI_SCORES};

        // 1. Calibrated gapped H must reflect true 3Di/joint entropy (above BLOSUM62 0.140)
        //    while strictly obeying the thermodynamic Gibbs bound H_g <= lambda_g * S_max.
        const {
            assert!(
                KarlinAltschulParams::PURE_3DI_GAPPED.h > KarlinAltschulParams::BLOSUM62_GAPPED.h
            );
            assert!(
                KarlinAltschulParams::JOINT_3DI_1D_GAPPED.h
                    > KarlinAltschulParams::PURE_3DI_GAPPED.h
            );
            assert!(
                KarlinAltschulParams::JOINT_3DI_1D_GAPPED.h
                    <= KarlinAltschulParams::JOINT_3DI_1D_GAPPED.lambda * 31.0
            );
            assert!(
                KarlinAltschulParams::PURE_3DI_GAPPED.h
                    <= KarlinAltschulParams::PURE_3DI_GAPPED.lambda * 20.0
            );
        }

        // 2. Factorized MGF solver matches brute-force 400x400 double-loop MGF to < 1e-10
        let uniform_3di = [0.05f64; 20];
        for &(w1, w3) in &[(1, 0), (0, 2), (1, 2), (2, 1), (1, 4), (3, 1)] {
            let (lam_u, h_u) = solve_joint_1d_3di_ungapped_karlin_params(
                w1,
                w3,
                &FOLDSEEK_3DI_SCORES,
                &uniform_3di,
            )
            .expect("valid ungapped KA root");
            let mut mgf = 0.0f64;
            let mut mean_q = 0.0f64;
            for (a, &pa_f32) in BLOSUM62_BG_PROBS.iter().take(20).enumerate() {
                let pa = f64::from(pa_f32);
                for (b, &pb_f32) in BLOSUM62_BG_PROBS.iter().take(20).enumerate() {
                    let pab = pa * f64::from(pb_f32);
                    let s1 = f64::from(w1) * f64::from(BLOSUM62_SCORES[a][b]);
                    for row3 in FOLDSEEK_3DI_SCORES.iter().take(20) {
                        for &s3_i8 in row3.iter().take(20) {
                            let s = s1 + f64::from(w3) * f64::from(s3_i8);
                            let term = pab * (1.0 / 400.0) * (lam_u * s).exp();
                            mgf += term;
                            mean_q += term * s;
                        }
                    }
                }
            }
            assert!(
                (mgf - 1.0).abs() < 1e-10,
                "400x400 MGF parity drift at ({w1},{w3}): mgf={mgf}"
            );
            assert!(
                (lam_u * mean_q - h_u).abs() < 1e-10,
                "400x400 H_u parity drift at ({w1},{w3}): {} vs {h_u}",
                lam_u * mean_q
            );

            // Gapped H must satisfy Gibbs inequality 0 < H_g <= H_u
            let ka = KarlinAltschulParams::for_joint_weights(w1, w3);
            assert!(ka.h > 0.0 && ka.h <= h_u + 1e-9);
        }

        // 3. Ratio awareness: (2, 1) and (1, 2) must yield distinct lambda & H
        let p_1_2 = KarlinAltschulParams::for_joint_weights(1, 2);
        let p_2_1 = KarlinAltschulParams::for_joint_weights(2, 1);
        assert!(
            (p_2_1.lambda - p_1_2.lambda).abs() > 0.02,
            "(2,1) lambda ({}) must differ significantly from (1,2) lambda ({})",
            p_2_1.lambda,
            p_1_2.lambda
        );
        let p_1_4 = KarlinAltschulParams::for_joint_weights(1, 4);
        assert!(
            p_1_4.lambda < 0.085,
            "(1,4) lambda must stay conservative (< 0.085), got {}",
            p_1_4.lambda
        );

        // 4. Exact 1/c scale invariance across anchors and arbitrary ratios
        for &(w1, w3) in &[(1, 0), (0, 1), (1, 2), (2, 1), (1, 4), (3, 5)] {
            let base = KarlinAltschulParams::for_joint_weights(w1, w3);
            for c in 2..=5 {
                let scaled = KarlinAltschulParams::for_joint_weights(w1 * c, w3 * c);
                assert!(
                    (scaled.lambda * f64::from(c) - base.lambda).abs() < 1e-11,
                    "lambda scale invariance broken for ({w1},{w3})*c={c}"
                );
                assert!((scaled.k - base.k).abs() < 1e-12);
                assert!((scaled.h - base.h).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_structural_3di_rank_key_routes_non_finite_metrics_fail_closed() {
        use super::Structural3DiRankKey;

        let verified = Structural3DiRankKey::from_optional_metrics(
            120.0,
            1e-10,
            Some(0.65),
            Some(0.70),
            200,
            1,
        );
        let none_key =
            Structural3DiRankKey::from_optional_metrics(120.0, 1e-10, None, Some(0.90), 200, 1);
        let nan_tm = Structural3DiRankKey::from_optional_metrics(
            120.0,
            1e-10,
            Some(f32::NAN),
            Some(0.90),
            200,
            1,
        );
        let inf_tm = Structural3DiRankKey::from_optional_metrics(
            120.0,
            1e-10,
            Some(f32::INFINITY),
            Some(0.90),
            200,
            1,
        );
        let nan_lddt = Structural3DiRankKey::from_optional_metrics(
            120.0,
            1e-10,
            Some(0.95),
            Some(f32::NAN),
            200,
            1,
        );
        let inf_lddt = Structural3DiRankKey::from_optional_metrics(
            120.0,
            1e-10,
            Some(0.95),
            Some(f32::INFINITY),
            200,
            1,
        );

        assert!(matches!(verified, Structural3DiRankKey::Verified3D { .. }));
        for corrupt in [nan_tm, inf_tm, nan_lddt, inf_lddt] {
            assert!(
                matches!(corrupt, Structural3DiRankKey::UnverifiedFallback { .. }),
                "non-finite 3D metric must route fail-closed to UnverifiedFallback"
            );
            assert_eq!(
                corrupt.cmp_best_first(none_key),
                core::cmp::Ordering::Equal,
                "non-finite 3D metric must tie identically with None fallback"
            );
            assert_eq!(
                verified.cmp_best_first(corrupt),
                core::cmp::Ordering::Less,
                "finite Verified3D hit must strictly outrank non-finite fallback"
            );
        }
    }

    #[test]
    fn calibrated_ka_model_ncbi_10_1_and_9_1_exact_inverse_and_deadzone() {
        use super::{
            CalibratedKaModel, apply_local_comp_bias_deadzone,
            compute_karlin_altschul_stats_with_model,
            compute_local_pairwise_karlin_altschul_stats_with_model,
            min_local_pairwise_raw_score_for_e_value_with_model,
            min_raw_score_for_e_value_with_model,
        };

        // 1. Unified deadzone maps [-6, 0] -> [-5, 0] and zeroes -1
        assert_eq!(apply_local_comp_bias_deadzone(-6), -5);
        assert_eq!(apply_local_comp_bias_deadzone(-1), 0);
        assert_eq!(apply_local_comp_bias_deadzone(0), 0);

        // 2. NCBI (11,1), (10,1), (9,1) models satisfy exact inverse guarantees for both DB & pairwise KA
        for model in [
            CalibratedKaModel::BLOSUM62_GAPPED_11_1,
            CalibratedKaModel::BLOSUM62_GAPPED_10_1,
            CalibratedKaModel::BLOSUM62_GAPPED_9_1,
        ] {
            for &max_ev in &[10.0f64, 1e-2, 1e-6] {
                let db_floor = min_raw_score_for_e_value_with_model(
                    200,
                    200,
                    100_000_000,
                    300_000,
                    max_ev,
                    model,
                );
                let at_db = compute_karlin_altschul_stats_with_model(
                    db_floor,
                    200,
                    200,
                    100_000_000,
                    300_000,
                    model,
                );
                assert!(at_db.e_value <= max_ev);
                if db_floor > 1 {
                    let below_db = compute_karlin_altschul_stats_with_model(
                        db_floor - 1,
                        200,
                        200,
                        100_000_000,
                        300_000,
                        model,
                    );
                    assert!(below_db.e_value > max_ev);
                }

                let pw_floor = min_local_pairwise_raw_score_for_e_value_with_model(
                    200, 200, 100_000, max_ev, 25.0, model,
                );
                if pw_floor > 1 {
                    let below_pw = compute_local_pairwise_karlin_altschul_stats_with_model(
                        pw_floor - 1,
                        200,
                        200,
                        100_000,
                        model,
                    );
                    assert!(below_pw.e_value > max_ev || f64::from(below_pw.bit_score) < 25.0);
                }
            }
        }
    }

    #[test]
    fn empirical_state3di_bg_probs_and_mgf_anchors_are_consistent() {
        let prob_sum: f64 = super::STATE3DI_BG_PROBS.iter().sum();
        assert!((prob_sum - 1.0).abs() < 1e-12, "sum={prob_sum}");
        assert!(
            super::STATE3DI_BG_PROBS
                .iter()
                .all(|&p| p.is_finite() && p > 0.0 && p < 0.25)
        );
        // Verify empirical ungapped MGF anchors match solve_joint_1d_3di_ungapped_karlin_params
        let (lam_12, h_12) = super::solve_joint_1d_3di_ungapped_karlin_params(
            1,
            2,
            &crate::blosum::FOLDSEEK_3DI_SCORES,
            &super::STATE3DI_BG_PROBS,
        )
        .expect("empirical (1,2) MGF");
        let (lam_02, h_02) = super::solve_joint_1d_3di_ungapped_karlin_params(
            0,
            2,
            &crate::blosum::FOLDSEEK_3DI_SCORES,
            &super::STATE3DI_BG_PROBS,
        )
        .expect("empirical (0,2) MGF");
        assert!((lam_12 - 0.186_564_558_394_388_4).abs() < 1e-12);
        assert!((h_12 - 1.128_641_893_143_102_4).abs() < 1e-12);
        assert!((lam_02 - 0.170_930_869_906_878_8).abs() < 1e-12);
        assert!((h_02 - 0.882_665_775_070_962_9).abs() < 1e-12);

        // Verify scale invariance, thermodynamic Gibbs bound H_g <= lambda_g * S_max,
        // active Altschul (2001) edge correction (K * m * n > 1 -> S_eff < m * n), and
        // smooth log-linear K interpolation across weight ratios.
        let p12 = super::KarlinAltschulParams::for_joint_weights(1, 2);
        let p24 = super::KarlinAltschulParams::for_joint_weights(2, 4);
        assert!((p12.lambda - 2.0 * p24.lambda).abs() < 1e-12);
        assert!((p12.k - p24.k).abs() < 1e-12);

        for &(w1, w3, s_max) in &[
            (1i32, 0i32, 11.0f64),
            (10, 0, 110.0),
            (10, 1, 120.0),
            (0, 2, 20.0),
            (0, 10, 100.0),
            (1, 10, 111.0),
            (1, 2, 31.0),
            (2, 1, 32.0),
            (1, 1, 21.0),
            (1, 4, 51.0),
        ] {
            let p = super::KarlinAltschulParams::for_joint_weights(w1, w3);
            assert!(
                p.h > 0.0 && p.h <= p.lambda * s_max,
                "Gibbs bound violated for ({w1},{w3}): H={} > lambda*S_max={}",
                p.h,
                p.lambda * s_max
            );
            // Active Altschul (2001) finite-size edge correction on 100x100 domain pair:
            assert!(p.k * 10_000.0 > 1.0, "K*m*n <= 1 disables edge correction");
            let eff_area = super::altschul_2001_effective_pairwise_area(
                100.0,
                100.0,
                p.k,
                p.edge_correction(),
            );
            assert!(
                eff_area > 0.0 && eff_area < 10_000.0,
                "edge correction must strictly reduce 100x100 pairwise area for ({w1},{w3}), got {eff_area}"
            );
        }

        // Log-linear K interpolation: at theta=1/3 (w1=2, w3=1 -> t=0.5), K is the exact geometric mean.
        let p21 = super::KarlinAltschulParams::for_joint_weights(2, 1);
        let geom_mid = (super::KarlinAltschulParams::BLOSUM62_GAPPED.k
            * super::KarlinAltschulParams::JOINT_3DI_1D_GAPPED.k)
            .sqrt();
        assert!(
            (p21.k - geom_mid).abs() < 1e-12,
            "expected log-linear K geometric midpoint {geom_mid}, got {}",
            p21.k
        );
    }

    #[test]
    fn for_joint_weights_continuous_across_all_simplex_boundaries() {
        // Continuity across pure-1D (10,0)->(10,1) and pure-3Di (0,10)->(1,10) boundaries
        let p_10_0 = super::KarlinAltschulParams::for_joint_weights(10, 0);
        let p_10_1 = super::KarlinAltschulParams::for_joint_weights(10, 1);
        let p_100_1 = super::KarlinAltschulParams::for_joint_weights(100, 1);
        let p_100_0 = super::KarlinAltschulParams::for_joint_weights(100, 0);
        assert!(
            ((p_100_1.lambda - p_100_0.lambda) / p_100_0.lambda).abs() < 0.05,
            "KA lambda must be continuous as w_3di -> 0+: (100,0)={} vs (100,1)={}",
            p_100_0.lambda,
            p_100_1.lambda
        );
        assert!(
            ((p_10_1.lambda - p_10_0.lambda) / p_10_0.lambda).abs() < 0.15 && p_10_1.lambda > 0.015,
            "(10,1) lambda must transition smoothly near (10,0): (10,0)={}, (10,1)={}",
            p_10_0.lambda,
            p_10_1.lambda
        );
        let p_0_100 = super::KarlinAltschulParams::for_joint_weights(0, 100);
        let p_1_100 = super::KarlinAltschulParams::for_joint_weights(1, 100);
        assert!(
            ((p_1_100.lambda - p_0_100.lambda) / p_0_100.lambda).abs() < 0.05,
            "KA lambda must be continuous as w_1d -> 0+: (0,100)={} vs (1,100)={}",
            p_0_100.lambda,
            p_1_100.lambda
        );
        // Continuity at the (1,2) knot: (100, 199) and (100, 201) converge to (100, 200)
        let p_knot = super::KarlinAltschulParams::for_joint_weights(100, 200);
        let p_knot_lo = super::KarlinAltschulParams::for_joint_weights(100, 199);
        let p_knot_hi = super::KarlinAltschulParams::for_joint_weights(100, 201);
        assert!(
            ((p_knot_lo.lambda - p_knot.lambda) / p_knot.lambda).abs() < 0.02
                && ((p_knot_hi.lambda - p_knot.lambda) / p_knot.lambda).abs() < 0.02,
            "KA lambda must be continuous across the (1,2) knot: lo={}, mid={}, hi={}",
            p_knot_lo.lambda,
            p_knot.lambda,
            p_knot_hi.lambda
        );
    }

    #[test]
    fn compute_3di_local_comp_bias_handles_edges_and_suppresses_helical_runs() {
        let mut bias = Vec::new();
        super::compute_3di_local_composition_bias(&[], &mut bias);
        assert!(bias.is_empty());

        super::compute_3di_local_composition_bias(&[crate::types::State3Di::S18], &mut bias);
        assert_eq!(bias, vec![0]);

        let all_unk = vec![crate::types::State3Di::Unknown; 50];
        super::compute_3di_local_composition_bias(&all_unk, &mut bias);
        assert!(bias.iter().all(|&b| b == 0));

        // Repetitive homopolymer helical run receives strong negative penalty in [-5, -3]
        // while keeping self-match strictly positive (S_3Di(S18, S18) = 6 -> 6 + b >= 1).
        let helical = vec![crate::types::State3Di::S18; 60];
        super::compute_3di_local_composition_bias(&helical, &mut bias);
        assert_eq!(bias.len(), 60);
        for &b in &bias {
            assert!(
                (-5..=-3).contains(&b),
                "expected negative bias in [-5, -3] on homopolymer S18 run, got {b}"
            );
            assert!(
                i32::from(crate::blosum::FOLDSEEK_3DI_SCORES[18][18]) + i32::from(b) >= 1,
                "diagonal self-match must stay >= +1"
            );
        }

        // Diverse cyclic 20-state sequence receives near-zero bias (<= 1 magnitude)
        let diverse: Vec<crate::types::State3Di> = (0..60)
            .map(|i| crate::types::State3Di::ALL[i % 20])
            .collect();
        super::compute_3di_local_composition_bias(&diverse, &mut bias);
        let mean_abs: f64 =
            bias.iter().map(|&b| f64::from(b.abs())).sum::<f64>() / (bias.len() as f64);
        assert!(
            mean_abs <= 1.0,
            "diverse 20-state sequence should receive near-zero 3Di bias, got mean_abs={mean_abs}"
        );
    }

    #[test]
    fn d3_h2_pairwise_altschul_2001_citardauq_lmax_floor_and_monotonicity() {
        let models = [
            (
                "BLOSUM62_GAPPED",
                super::KarlinAltschulParams::BLOSUM62_GAPPED,
            ),
            (
                "JOINT_3DI_1D_GAPPED",
                super::KarlinAltschulParams::JOINT_3DI_1D_GAPPED,
            ),
            (
                "PURE_3DI_GAPPED",
                super::KarlinAltschulParams::PURE_3DI_GAPPED,
            ),
        ];

        for (label, params) in models {
            let edge = params.edge_correction();
            // Short query against huge target (m = 15, n = 65_535): must never collapse below max(m, n)!
            let area_short =
                super::altschul_2001_effective_pairwise_area(15.0, 65_535.0, params.k, edge);
            let db1_short =
                super::altschul_2001_effective_db_search_space(15.0, 65_535.0, 1.0, params.k, edge);
            assert!(
                (65_535.0..=15.0 * 65_535.0).contains(&area_short),
                "{label}: short query area {area_short} collapsed below max(m, n) = 65535"
            );
            assert_eq!(
                area_short.to_bits(),
                db1_short.to_bits(),
                "{label}: pairwise area must match db_search_space(n_seqs=1) bit-for-bit"
            );

            // Monotonicity across target length n for short query m = 15 (and exact max(m, n) floor):
            let mut prev = 0.0f64;
            for n in [1.0f64, 5.0, 15.0, 30.0, 100.0, 500.0, 5_000.0, 65_535.0] {
                let area = super::altschul_2001_effective_pairwise_area(15.0, n, params.k, edge);
                let floor = 15.0f64.max(n);
                assert!(
                    area >= floor - 1e-9 && area <= (15.0 * n).max(1.0) + 1e-9,
                    "{label}: m=15, n={n}: area={area} out of [{floor}, {}]",
                    15.0 * n
                );
                assert!(
                    area >= prev - 1e-12,
                    "{label}: non-monotone in n at n={n}: {area} < {prev}"
                );
                if n > 15.0 {
                    assert!(
                        area > prev,
                        "{label}: must be strictly increasing for n > m at n={n}: {area} <= {prev}"
                    );
                }
                prev = area;
            }
        }
    }
}
