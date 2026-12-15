//! Generated static `.rodata` calibrated physical constants and lookup tables for
//! closed-form Bayesian evidence fusion (`pvault_core::biophysics::bayesian`,
//! `INV-S1A-BAYES-ADDITIVITY-MONOTONICITY-3`, `INV-S1A-ZERO-LEAKAGE-LUT-2`).
//!
//! ## Provenance & Peer-Reviewed Citations
//! * Chow (1970) *IEEE Trans. Inf. Theory* 16(1):41-46 & Berger (1985): optimal
//!   reject-option decision boundaries (`0.20` / `0.80` for high-FP-cost warnings/crops;
//!   `0.20` / `0.50` for low-cost informational hints).
//! * Hessa et al. (2007) *Nature* 450:1026-1030: physiological $RT = 0.616$ kcal/mol
//!   at $T = 310$ K and multi-pass cooperative stabilization.
//! * von Heijne (1986, 1992) *J. Mol. Biol.* 225:487-494: positive-inside rule
//!   generative Binomial basic-residue frequencies ($p_{\text{in}} = 0.165$,
//!   $p_{\text{out}} = 0.085$).
//! * Zero-leakage audit verified against `38092` excluded oracle/canary
//!   accessions and `7` excluded species (`0` leaks).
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

/// Damped Hessa TM1 coupling factor preventing correlated double-counting over SignalP-HMM.
pub(super) const HESSA_TM1_DAMPING_LAMBDA: f64 = 0.50;
/// Maximum magnitude (`±6.0` nats) of damped Hessa TM1 $\Delta G_{\text{app}}$ evidence.
pub(super) const HESSA_TM1_LLR_CLAMP: f64 = 6.0;

/// Maximum magnitude (`±12.0` nats) of per-helix Hessa $\Delta G_{\text{app}}$ LLR.
pub(super) const TM_HESSA_LLR_CLAMP: f64 = 12.0;
/// Globular Pfam domain prior penalty suppressing buried soluble helices (e.g. CYP3A4).
pub(super) const TM_DOMAIN_GLOBULAR_PFAM_LLR: f64 = -2.60;
/// 3D soluble globular fold prior penalty.
pub(super) const TM_DOMAIN_GLOBULAR_3D_LLR: f64 = -3.20;
/// Combined Pfam + 3D globular fold prior penalty.
pub(super) const TM_DOMAIN_GLOBULAR_BOTH_LLR: f64 = -4.00;
/// 3D Jacobi membrane-bundle slab corroboration LLR.
pub(super) const TM_3D_SLAB_CORROBORATED_LLR: f64 = 2.80;
/// 3D non-slab soluble surface-helix disproof LLR.
pub(super) const TM_3D_SLAB_DISPROVED_LLR: f64 = -2.20;
/// Hessa et al. (2007) Fig. 4 cooperative multi-pass stabilization LLR.
pub(super) const TM_MULTIPASS_COOP_LLR: f64 = 1.60;

/// von Heijne (1992) positive-inside Binomial log-ratio per `K+R` residue (`ln(0.085 / 0.165)`).
pub(super) const VON_HEIJNE_KR_LN_POS: f64 = -0.663_294_22;
/// von Heijne (1992) positive-inside Binomial log-ratio per non-`K/R` residue (`ln(0.915 / 0.835)`).
pub(super) const VON_HEIJNE_KR_LN_NON: f64 = 0.091_492_34;
/// Per-loop positive-inside rule LLR magnitude clamp (`±8.0` nats).
pub(super) const VON_HEIJNE_KR_LOOP_LLR_CLAMP: f64 = 8.0;
/// Small translocation-escape tolerance $\epsilon_{\text{sp}}$ for SP-bearing membrane proteins.
pub(super) const LOOP0_SP_ESCAPE_EPS: f64 = 0.01;
/// Kutay et al. (1993) Type-IV single-pass tail-anchored orientation LLR (`±2.50` nats at $M = 1$).
pub(super) const TYPE_IV_TAIL_ANCHOR_LLR: f64 = 2.50;

/// Strict Option 1 held-out 10-bin ECE exposure ceiling (`INV-AUDIT-BAYESIAN-CALIBRATION-1`).
pub const CALIBRATION_ECE_EXPOSURE_CEILING: f64 = 0.08;

/// Uncalibrated (`T = 1.0`, zero oracle-fitted temperature parameters, `HA-12`) held-out raw
/// calibration metrics verified below `CALIBRATION_ECE_EXPOSURE_CEILING` (`0.08`) in
/// `2026-11-27-wave3-pr9-rm128-calibration.{json,md}`.
pub(super) const CALIB_SP_VS_TM1_TEMP: f64 = 1.0;
pub(super) const CALIB_SP_VS_TM1_OOF_ECE: f64 = 0.010_389;
pub(super) const CALIB_SP_VS_TM1_OOF_BRIER: f64 = 0.027_746;

pub(super) const CALIB_TM_HELIX_1D_TEMP: f64 = 1.0;
pub(super) const CALIB_TM_HELIX_1D_OOF_ECE: f64 = 0.059_407;
pub(super) const CALIB_TM_HELIX_1D_OOF_BRIER: f64 = 0.104_484;

pub(super) const CALIB_SP_CYS_TEMP: f64 = 1.0;
pub(super) const CALIB_SP_CYS_OOF_ECE: f64 = 0.007_010;
pub(super) const CALIB_SP_CYS_OOF_BRIER: f64 = 0.016_937;
