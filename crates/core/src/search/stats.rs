//! Karlin-Altschul Statistical Significance & Compositional Bias (`pvault_core::search::stats`).

use crate::blosum::BLOSUM62_BG_PROBS;
use crate::types::Residue;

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

/// Computes Karlin-Altschul `bit_score` and length-corrected `e_value` using gapped BLOSUM62 (`-11/-1`)
/// parameters ($\lambda = 0.267, K = 0.041, H = 0.140$).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "bit_score is a non-negative log2 score bounded well within f32 finite range"
)]
pub fn compute_karlin_altschul_stats(
    raw_score: i32,
    query_len: u16,
    target_len: u16,
    db_total_residues: u64,
) -> KarlinAltschulStats {
    const LAMBDA: f64 = 0.267;
    const K: f64 = 0.041;
    const H: f64 = 0.140;

    let m = f64::from(query_len.max(1));
    let n = f64::from(target_len.max(1));
    #[expect(
        clippy::cast_precision_loss,
        reason = "db_total_residues is used as a continuous statistical search space size in Karlin-Altschul E-value calculation"
    )]
    let n_db = (db_total_residues as f64).max(n);

    let max_edge = (m - 1.0).min(n - 1.0).max(0.0);
    let edge_l = ((K * m * n_db).max(1.0).ln() / H).clamp(0.0, max_edge);
    let m_eff = (m - edge_l).max(1.0);
    let n_db_eff = (n_db - edge_l * (n_db / n)).max(1.0);

    let clamped_raw = f64::from(raw_score.max(0));
    let bit_score_f64 = ((LAMBDA * clamped_raw - K.ln()) / core::f64::consts::LN_2).max(0.0);
    let bit_score = bit_score_f64 as f32;
    let e_value = (m_eff * n_db_eff * (-bit_score_f64).exp2()).clamp(0.0, 1.0e300);

    KarlinAltschulStats {
        raw_score,
        bit_score,
        e_value,
    }
}

/// Computes the smallest integer alignment score `raw_score >= 1` whose Karlin-Altschul
/// E-value (`compute_karlin_altschul_stats(raw_score, query_len, target_len, db_total_residues).e_value`)
/// is `<= max_e_value` (`INV-DP-SCORE-GATE-1`).
///
/// Guaranteed to agree bit-for-bit with [`compute_karlin_altschul_stats`]: any `score < result`
/// either is `< 1` or produces `e_value > max_e_value`.
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Analytic Karlin-Altschul inverse is clamped to [1, 100_000] and verified directly against compute_karlin_altschul_stats"
)]
pub fn min_raw_score_for_e_value(
    query_len: u16,
    target_len: u16,
    db_total_residues: u64,
    max_e_value: f64,
) -> i32 {
    const LAMBDA: f64 = 0.267;
    const K: f64 = 0.041;
    const H: f64 = 0.140;

    if max_e_value <= 0.0 || max_e_value.is_nan() {
        return i32::MAX;
    }
    if compute_karlin_altschul_stats(1, query_len, target_len, db_total_residues).e_value
        <= max_e_value
    {
        return 1;
    }

    let m = f64::from(query_len.max(1));
    let n = f64::from(target_len.max(1));
    let n_db = (db_total_residues as f64).max(n);
    let max_edge = (m - 1.0).min(n - 1.0).max(0.0);
    let edge_l = ((K * m * n_db).max(1.0).ln() / H).clamp(0.0, max_edge);
    let m_eff = (m - edge_l).max(1.0);
    let n_db_eff = (n_db - edge_l * (n_db / n)).max(1.0);

    let ratio = (m_eff * n_db_eff) / max_e_value;
    if ratio <= 1.0 {
        return 1;
    }
    let req_bits = ratio.log2();
    let approx = ((req_bits * core::f64::consts::LN_2 + K.ln()) / LAMBDA).floor();
    let mut score = approx.clamp(1.0, 100_000.0) as i32;

    while score > 1
        && compute_karlin_altschul_stats(score - 1, query_len, target_len, db_total_residues)
            .e_value
            <= max_e_value
    {
        score -= 1;
    }
    while score < 100_000
        && compute_karlin_altschul_stats(score, query_len, target_len, db_total_residues).e_value
            > max_e_value
    {
        score += 1;
    }
    score
}

/// Computes MMseqs2-style local sliding-window (`W = 20`) positional log-odds bias corrections
/// `[-4, 0]` into `out_delta` with zero heap allocations when capacity suffices.
pub fn compute_local_composition_bias(seq: &[Residue], out_delta: &mut Vec<i8>) {
    const RADIUS: usize = 20;
    out_delta.clear();
    out_delta.resize(seq.len(), 0i8);
    if seq.is_empty() {
        return;
    }

    let mut counts = [0u16; Residue::COUNT];
    let mut win_start = 0usize;
    let mut win_end = 0usize; // exclusive

    for (i, slot) in out_delta.iter_mut().enumerate() {
        let target_start = i.saturating_sub(RADIUS);
        let target_end = (i + RADIUS + 1).min(seq.len());
        while win_end < target_end {
            counts[seq[win_end].as_usize()] += 1;
            win_end += 1;
        }
        while win_start < target_start {
            counts[seq[win_start].as_usize()] -= 1;
            win_start += 1;
        }

        let aa = seq[i].as_usize();
        let local_count = counts[aa];
        // Only suppress locally enriched low-complexity / homopolymer tracts (at least 6 occurrences in the <=41-aa window)
        if local_count >= 6 {
            let win_len = f32::from(u16::try_from(win_end - win_start).unwrap_or(1));
            let f_local = (f32::from(local_count) + 1.0) / (win_len + 20.0);
            let p_bg = BLOSUM62_BG_PROBS[aa].max(0.005);
            if f_local > p_bg * 2.2 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "Clamped to [-4.0, 0.0] before casting to i8"
                )]
                let delta = (-2.0 * (f_local / p_bg).log2()).round().clamp(-4.0, 0.0) as i8;
                *slot = delta;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{compute_karlin_altschul_stats, min_raw_score_for_e_value};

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
}
