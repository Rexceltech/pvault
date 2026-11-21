//! Karlin-Altschul Statistical Significance & Compositional Bias (`pvault_core::search::stats`).

use crate::blosum::{BLOSUM62_BG_PROBS, BLOSUM62_SCORES};
use crate::types::{EntropyBin, Residue};

const fn compute_blosum62_bg_expected_scores() -> [f32; 20] {
    let mut out = [0.0f32; 20];
    let mut q = 0;
    while q < 20 {
        let mut sum = 0.0f32;
        let mut a = 0;
        while a < 20 {
            sum += BLOSUM62_BG_PROBS[a] * (BLOSUM62_SCORES[q][a] as f32);
            a += 1;
        }
        out[q] = sum;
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

/// Alignment substitution & gap weighting mode (`1 byte`, non-zero niche: `size_of::<Option<ScoringMode>>() == 1`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ScoringMode {
    /// Uniform position-independent BLOSUM62 (`-11/-1` affine gaps).
    #[default]
    StandardBlosum62 = 1,
    /// Entropy-weighted structural core alignment using 2-bit packed `EntropyBin` profiles.
    EntropyWeightedCore = 2,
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
    /// Standard NCBI BLAST gapped BLOSUM62 (`-11/-1`, first-gap `-12`) parameters (`Altschul et al., 1997`).
    pub const BLOSUM62_GAPPED: Self = Self {
        lambda: 0.267,
        k: 0.041,
        h: 0.140,
    };

    /// Altschul-Gish EVD-calibrated gapped local SW parameters for joint `1 * BLOSUM62 + 2 * FOLDSEEK_3DI_SCORES`
    /// with uncoupled Foldseek-equivalent affine gaps (`gap_first = -20, gap_extend = -2`),
    /// calibrated via Newton-Raphson Gumbel MLE over random non-homologous alignments of the
    /// `State3Di-v2` (`18->64->64->4->20`) substitution matrix (`E[S] = -3.3547`).
    pub const JOINT_3DI_1D_GAPPED: Self = Self {
        lambda: 0.1656,
        k: 0.0901,
        h: 0.140,
    };

    /// Altschul-Gish EVD-calibrated gapped local SW parameters for pure `2 * FOLDSEEK_3DI_SCORES`
    /// (`w_1d = 0, w_3di = 2`) with Foldseek-equivalent affine gaps (`gap_first = -20, gap_extend = -2`),
    /// calibrated via Newton-Raphson Gumbel MLE over random non-homologous alignments.
    pub const PURE_3DI_GAPPED: Self = Self {
        lambda: 0.1418,
        k: 0.0621,
        h: 0.140,
    };

    /// Selects the Karlin-Altschul parameter set coupled to `(w_1d, w_3di)` and
    /// `JointGapPenalties::for_weights(w_1d, w_3di)`, preserving exact $\lambda \propto 1/c$
    /// scale invariance under uniform positive weight scaling `(c * w_1d, c * w_3di)`.
    #[inline]
    #[must_use]
    pub fn for_joint_weights(w_1d: i32, w_3di: i32) -> Self {
        if w_1d > 0 && w_3di > 0 {
            let scale = f64::from(w_1d.saturating_add(w_3di)) / 3.0;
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
/// $H \ell^* = \ln(K (m - \ell^*)(n - \ell^*))$ for $K m n > 1$ (returning $\ell^* = 0$ when
/// $K m n \le 1$) and returns the provably strictly monotone effective pairwise search area
/// $m_{\text{eff}} \cdot n_{\text{eff}} = (m - \ell^*)(n - \ell^*)$ (`INV-3DI-KA-PAIRWISE-LEN-NORM-1`).
#[inline]
#[must_use]
fn altschul_2001_effective_pairwise_area(
    q_len: f64,
    t_len: f64,
    k_param: f64,
    h_param: f64,
) -> f64 {
    let kmn = k_param * q_len * t_len;
    if !(kmn.is_finite() && kmn > 1.0 && h_param.is_finite() && h_param > 0.0) {
        return (q_len * t_len).max(1.0);
    }
    let l_min = q_len.min(t_len);
    let mut lo = 0.0f64;
    let mut hi = l_min;
    let init = kmn.ln() / h_param;
    let mut edge_len = if init > 0.0 && init < l_min {
        init
    } else {
        0.5 * l_min
    };
    for _ in 0..24 {
        let eff_q = q_len - edge_len;
        let eff_t = t_len - edge_len;
        let prod = k_param * eff_q * eff_t;
        if prod <= 0.0 {
            hi = edge_len;
            edge_len = f64::midpoint(lo, hi);
            continue;
        }
        let residual = h_param * edge_len - prod.ln();
        if residual < 0.0 {
            lo = edge_len;
        } else {
            hi = edge_len;
        }
        let deriv = h_param + 1.0 / eff_q + 1.0 / eff_t;
        let newton = edge_len - residual / deriv;
        let next = if newton > lo && newton < hi {
            newton
        } else {
            f64::midpoint(lo, hi)
        };
        if (next - edge_len).abs() <= 1e-12 * l_min.max(1.0) {
            edge_len = next;
            break;
        }
        edge_len = next;
    }
    ((q_len - edge_len) * (t_len - edge_len)).max(1.0e-12)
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
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "bit_score fits in f32 finite range and db_num_seqs is a continuous statistical search space multiplier"
)]
pub fn compute_local_pairwise_karlin_altschul_stats(
    raw_score: i32,
    query_len: u16,
    target_len: u16,
    db_num_seqs: u64,
    params: KarlinAltschulParams,
) -> KarlinAltschulStats {
    let m = f64::from(query_len.max(1));
    let n = f64::from(target_len.max(1));
    let n_seqs = (db_num_seqs.max(1)) as f64;
    let eff_area = altschul_2001_effective_pairwise_area(m, n, params.k, params.h);
    let clamped_raw = f64::from(raw_score.max(0));
    let bit_score_f64 =
        ((params.lambda * clamped_raw - params.k.ln()) / core::f64::consts::LN_2).max(0.0);
    let bit_score = bit_score_f64 as f32;
    let e_value = (n_seqs * eff_area * (-bit_score_f64).exp2()).clamp(0.0, 1.0e300);
    KarlinAltschulStats {
        raw_score,
        bit_score,
        e_value,
    }
}

/// Computes Karlin-Altschul `bit_score` and database-wide length-corrected `e_value` using explicit
/// [`KarlinAltschulParams`] and database residue / sequence counts.
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "bit_score is a non-negative log2 score bounded well within f32 finite range"
)]
pub fn compute_karlin_altschul_stats_with_params(
    raw_score: i32,
    query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
    params: KarlinAltschulParams,
) -> KarlinAltschulStats {
    let m = f64::from(query_len.max(1));
    let n = f64::from(target_len.max(1));
    #[expect(
        clippy::cast_precision_loss,
        reason = "db_total_residues and db_num_seqs are continuous statistical search space sizes in Karlin-Altschul E-value calculation"
    )]
    let (n_db, n_seqs_raw) = (
        (db_total_residues as f64).max(n),
        if db_num_seqs == 0 {
            (db_total_residues as f64).max(n) / n.max(1.0)
        } else {
            db_num_seqs as f64
        },
    );

    let max_edge = (m - 1.0).min(n - 1.0).max(0.0);
    let edge_l = ((params.k * m * n).ln() / params.h).clamp(0.0, max_edge);
    let m_eff = (m - edge_l).max(1.0);
    let n_seqs = n_seqs_raw.min(n_db / n.max(1.0)).max(1.0);
    let n_db_eff = (n_db - n_seqs * edge_l).max(1.0);

    let clamped_raw = f64::from(raw_score.max(0));
    let bit_score_f64 =
        ((params.lambda * clamped_raw - params.k.ln()) / core::f64::consts::LN_2).max(0.0);
    let bit_score = bit_score_f64 as f32;
    let e_value = (m_eff * n_db_eff * (-bit_score_f64).exp2()).clamp(0.0, 1.0e300);

    KarlinAltschulStats {
        raw_score,
        bit_score,
        e_value,
    }
}

/// Rescales an alignment score back to standard BLOSUM62 half-bit scale when
/// [`ScoringMode::EntropyWeightedCore`] is active so Karlin-Altschul $E$-values and bit-scores
/// are not artificially inflated by $1.5\times\text{–}2.0\times$ column multipliers (`1D-12`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Alignment scores and centroid column lengths are bounded well within f64/i32 precision"
)]
pub fn rescale_score_to_blosum62_half_bits(
    raw_score: i32,
    scoring_mode: ScoringMode,
    centroid_entropy_bins: Option<&[EntropyBin]>,
) -> i32 {
    if raw_score <= 0 || scoring_mode != ScoringMode::EntropyWeightedCore {
        return raw_score.max(0);
    }
    let Some(bins) = centroid_entropy_bins else {
        return raw_score;
    };
    if bins.is_empty() {
        return raw_score;
    }
    let mut half_unit_sum = 0u64;
    for &b in bins {
        half_unit_sum += match b {
            EntropyBin::Conserved => 4,
            EntropyBin::Low => 3,
            EntropyBin::Medium | EntropyBin::High => 2,
        };
    }
    let base_sum = (bins.len() as u64) * 2;
    if half_unit_sum <= base_sum {
        return raw_score;
    }
    (((f64::from(raw_score) * (base_sum as f64)) / (half_unit_sum as f64)).round() as i32).max(1)
}

/// Computes Karlin-Altschul `bit_score` and length-corrected `e_value` using gapped BLOSUM62 (`-11/-1`)
/// parameters ($\lambda = 0.267, K = 0.041, H = 0.140$) and explicit database sequence count $N_{\text{seqs}}$
/// so $N_{\text{db}}' = \max(1.0, N_{\text{db}} - N_{\text{seqs}} \cdot \ell)$ (`1D-13`).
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
/// E-value (`compute_karlin_altschul_stats_with_num_seqs(raw_score, query_len, target_len, db_total_residues, db_num_seqs).e_value`)
/// is `<= max_e_value` (`INV-DP-SCORE-GATE-1`, `1D-13`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Analytic Karlin-Altschul inverse is clamped to [1, 100_000] and verified directly against compute_karlin_altschul_stats_with_num_seqs"
)]
pub fn min_raw_score_for_e_value_with_num_seqs(
    query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
    max_e_value: f64,
) -> i32 {
    const LAMBDA: f64 = 0.267;
    const K: f64 = 0.041;
    const H: f64 = 0.140;

    if max_e_value <= 0.0 || max_e_value.is_nan() {
        return i32::MAX;
    }
    if compute_karlin_altschul_stats_with_num_seqs(
        1,
        query_len,
        target_len,
        db_total_residues,
        db_num_seqs,
    )
    .e_value
        <= max_e_value
    {
        return 1;
    }

    let m = f64::from(query_len.max(1));
    let n = f64::from(target_len.max(1));
    let n_db = (db_total_residues as f64).max(n);
    let max_edge = (m - 1.0).min(n - 1.0).max(0.0);
    let edge_l = ((K * m * n).ln() / H).clamp(0.0, max_edge);
    let m_eff = (m - edge_l).max(1.0);
    let n_seqs_raw = if db_num_seqs == 0 {
        n_db / n.max(1.0)
    } else {
        db_num_seqs as f64
    };
    let n_seqs = n_seqs_raw.min(n_db / n.max(1.0)).max(1.0);
    let n_db_eff = (n_db - n_seqs * edge_l).max(1.0);

    let ratio = (m_eff * n_db_eff) / max_e_value;
    if ratio <= 1.0 {
        return 1;
    }
    let req_bits = ratio.log2();
    let approx = ((req_bits * core::f64::consts::LN_2 + K.ln()) / LAMBDA).floor();
    let mut score = approx.clamp(1.0, 100_000.0) as i32;

    while score > 1
        && compute_karlin_altschul_stats_with_num_seqs(
            score - 1,
            query_len,
            target_len,
            db_total_residues,
            db_num_seqs,
        )
        .e_value
            <= max_e_value
    {
        score -= 1;
    }
    while score < 100_000
        && compute_karlin_altschul_stats_with_num_seqs(
            score,
            query_len,
            target_len,
            db_total_residues,
            db_num_seqs,
        )
        .e_value
            > max_e_value
    {
        score += 1;
    }
    score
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

/// Computes MMseqs2-style (Hauser et al. 2016) local sliding-window (`radius = 10`, `|W(i)| <= 21`,
/// excluding center self-match $j = i$) positional log-odds bias corrections `[-6, 0]` into `out_delta`
/// using an $O(1)$ incremental 20-AA window histogram against Robinson & Robinson (1991) background
/// expected scores (`0` heap allocations when capacity suffices).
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
            #[expect(
                clippy::cast_precision_loss,
                reason = "win_score_sum is bounded by 20 * 11 = 220, exact in f32"
            )]
            let local_mean = (win_score_sum as f32) / f32::from(canon_in_win - 1);
            let delta_s = (local_mean - BLOSUM62_BG_EXPECTED_SCORE[q_idx]).max(0.0);
            let max_drop = f32::from((row[q_idx] - 1).clamp(0, 6));
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Clamped to [0.0, max_drop] (<= 6.0) before negating and casting to i8"
            )]
            let delta = -(delta_s.round().clamp(0.0, max_drop) as i8);
            *slot = delta;
        }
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
    fn pairwise_edge_correction_is_independent_of_db_total_residues() {
        // When n_db scales by 1000x for fixed (query_len, target_len), pairwise edge_l = ln(K * m * n) / H
        // depends only on m and n, so e_value must scale linearly by exactly 1000x.
        let s1 = compute_karlin_altschul_stats(80, 120, 150, 100_000);
        let s2 = compute_karlin_altschul_stats(80, 120, 150, 100_000_000);
        let ratio = s2.e_value / s1.e_value;
        assert!(
            (ratio - 1000.0).abs() < 1e-9,
            "Expected exact 1000x E-value scaling when n_db increases 1000x with fixed pairwise (m, n), got ratio={ratio}"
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
}
