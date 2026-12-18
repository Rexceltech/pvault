//! Generated static `.rodata` physical constants, Chow (1970) decision cutoffs, and
//! explicitly labeled uncalibrated engineering heuristic LLRs for closed-form evidence
//! fusion (`pvault_core::biophysics::bayesian`, `INV-S1A-BAYES-ADDITIVITY-MONOTONICITY-3`,
//! `INV-W1-BAYES-CALIB-SCOPE-4`).
//!
//! ## Provenance & Calibration Boundary
//! * **Published physical / decision-theoretic constants**:
//!   - Chow (1970) *IEEE Trans. Inf. Theory* 16(1):41-46 & Berger (1985): optimal
//!     reject-option decision boundaries (`0.20` / `0.80` for high-FP-cost warnings/crops;
//!     `0.20` / `0.50` for low-cost informational hints).
//!   - Hessa et al. (2007) *Nature* 450:1026-1030: physiological $RT = 0.616$ kcal/mol
//!     at $T = 310$ K.
//!   - von Heijne (1986, 1992) *J. Mol. Biol.* 225:487-494: positive-inside rule
//!     generative Binomial basic-residue frequencies ($p_{\text{in}} = 0.165$,
//!     $p_{\text{out}} = 0.085$).
//! * **Uncalibrated engineering heuristic LLRs**: The 7 domain/3D-slab/cooperative/tail-anchor
//!   LLRs below are hand-tuned engineering heuristics (not empirically fitted probabilities and
//!   not derived numerically from Kutay 1993 or Hessa 2007). Whenever any of these terms is
//!   active, `bayesian.rs` strictly abstains calibration (`CalibratedPosterior::Abstained`,
//!   `BayesianDecisionTier::AmbiguousAbstain`, wire `posterior_probability: None`).
//! * Reproducible generator: `scripts/generate-signalp-hmm-and-bayesian-luts.py`.

/// Chow (1970) confident-negative posterior ceiling (`p <= 0.20`).
pub const CHOW_CONFIDENT_NEGATIVE_MAX: f32 = 0.20;
/// Chow (1970) high-FP-cost warning/crop confident-positive floor (`p >= 0.80`, `c_err / c_R = 5`).
pub const CHOW_HIGH_FP_POSITIVE_MIN: f32 = 0.80;
/// Chow (1970) low-cost informational hint positive floor (`p >= 0.50`, `c_FN : c_FP : c_R = 5 : 2 : 1`).
pub const CHOW_LOW_COST_INFO_POSITIVE_MIN: f32 = 0.50;

/// Exact `f64` Chow (1970) decision-tier cutoffs avoiding `f32 -> f64` widening drift
/// (`f64::from(0.80_f32) == 0.800000011920929 > 0.80_f64`).
pub(super) const CHOW_CONFIDENT_NEGATIVE_MAX_F64: f64 = 0.20;
pub(super) const CHOW_HIGH_FP_POSITIVE_MIN_F64: f64 = 0.80;
pub(super) const CHOW_LOW_COST_INFO_POSITIVE_MIN_F64: f64 = 0.50;

/// Input Bernoulli probability clamping epsilon (`[1e-6, 1 - 1e-6]`) prior to `logit`.
pub(super) const BAYES_BERNOULLI_PROB_EPS: f64 = 1.0e-6;

/// Physiological Boltzmann thermal energy $RT$ in kcal/mol at $T = 310$ K (Hessa et al. 2007).
pub const HESSA_RT_KCAL_PER_MOL: f64 = 0.616;
/// Calibrated 3-class uniform simplex reliability floor $\epsilon_{\text{hmm}}$ bounding raw
/// 1D SignalP-HMM log-odds to $|\eta^{(0)}| \le \ln(0.998 / 0.001) \approx 6.906$ nats.
pub const HMM_SIMPLEX_RELIABILITY_FLOOR: f64 = 0.003;

/// Maximum magnitude (`±12.0` nats) of per-helix Hessa $\Delta G_{\text{app}}$ LLR.
pub(super) const TM_HESSA_LLR_CLAMP: f64 = 12.0;
/// Uncalibrated engineering heuristic penalty for candidate helices inside a globular Pfam domain
/// (triggers `CalibratedPosterior::Abstained`; `INV-W1-BAYES-CALIB-SCOPE-4`).
pub(super) const TM_DOMAIN_GLOBULAR_PFAM_LLR: f64 = -2.60;
/// Uncalibrated engineering heuristic penalty for candidate helices buried in a 3D globular fold
/// (triggers `CalibratedPosterior::Abstained`; `INV-W1-BAYES-CALIB-SCOPE-4`).
pub(super) const TM_DOMAIN_GLOBULAR_3D_LLR: f64 = -3.20;
/// Uncalibrated engineering heuristic ceiling for combined Pfam + 3D globular-fold disproof
/// (sub-additive cap preventing correlated 3D double-counting; `INV-W1-BAYES-CALIB-SCOPE-4`).
pub(super) const TM_DOMAIN_GLOBULAR_BOTH_LLR: f64 = -4.00;
/// Uncalibrated engineering heuristic bonus for 3D membrane-bundle slab corroboration
/// (triggers `CalibratedPosterior::Abstained`; `INV-W1-BAYES-CALIB-SCOPE-4`).
pub(super) const TM_3D_SLAB_CORROBORATED_LLR: f64 = 2.80;
/// Uncalibrated engineering heuristic penalty for 3D soluble non-slab disproof
/// (sub-additively capped against 3D globular-fold context; `INV-W1-BAYES-CALIB-SCOPE-4`).
pub(super) const TM_3D_SLAB_DISPROVED_LLR: f64 = -2.20;
/// Uncalibrated engineering heuristic bonus for multi-pass cooperative TM insertion context
/// (qualitatively motivated by Hessa et al. 2007, not fitted; triggers `CalibratedPosterior::Abstained`).
pub(super) const TM_MULTIPASS_COOP_LLR: f64 = 1.60;

/// von Heijne (1992) positive-inside Binomial log-ratio per `K+R` residue (`ln(0.085 / 0.165)`).
pub(super) const VON_HEIJNE_KR_LN_POS: f64 = -0.663_294_22;
/// von Heijne (1992) positive-inside Binomial log-ratio per non-`K/R` residue (`ln(0.915 / 0.835)`).
pub(super) const VON_HEIJNE_KR_LN_NON: f64 = 0.091_492_34;
/// Per-loop positive-inside rule LLR magnitude clamp (`±8.0` nats).
pub(super) const VON_HEIJNE_KR_LOOP_LLR_CLAMP: f64 = 8.0;
/// Small translocation-escape tolerance $\epsilon_{\text{sp}}$ for SP-bearing membrane proteins.
pub(super) const LOOP0_SP_ESCAPE_EPS: f64 = 0.01;
/// Uncalibrated engineering heuristic orientation prior (`±2.50` nats at $M = 1$) for single-pass
/// C-terminal tail-anchored helices (qualitatively motivated by Type-IV tail-anchor topology,
/// not numerically derived from Kutay 1993; triggers `CalibratedPosterior::Abstained`).
pub(super) const TYPE_IV_TAIL_ANCHOR_LLR: f64 = 2.50;

/// Strict Option 1 held-out 10-bin ECE exposure ceiling (`INV-AUDIT-BAYESIAN-CALIBRATION-1`).
pub const CALIBRATION_ECE_EXPOSURE_CEILING: f64 = 0.08;

/// Uncalibrated (`T = 1.0`, zero oracle-fitted temperature parameters, `HA-12`) held-out raw
/// 1D calibration metrics verified below `CALIBRATION_ECE_EXPOSURE_CEILING` (`0.08`) in
/// `2026-11-27-wave3-pr9-rm128-calibration.{json,md}` (strictly scoped to pure 1D regimes
/// with zero uncalibrated heuristic terms).
pub(super) const CALIB_SP_VS_TM1_TEMP: f64 = 1.0;
pub(super) const CALIB_SP_VS_TM1_OOF_ECE: f64 = 0.010_389;
pub(super) const CALIB_SP_VS_TM1_OOF_BRIER: f64 = 0.027_746;

pub(super) const CALIB_TM_HELIX_1D_TEMP: f64 = 1.0;
pub(super) const CALIB_TM_HELIX_1D_OOF_ECE: f64 = 0.059_407;
pub(super) const CALIB_TM_HELIX_1D_OOF_BRIER: f64 = 0.104_484;

pub(super) const CALIB_SP_CYS_TEMP: f64 = 1.0;
pub(super) const CALIB_SP_CYS_OOF_ECE: f64 = 0.007_010;
pub(super) const CALIB_SP_CYS_OOF_BRIER: f64 = 0.016_937;
