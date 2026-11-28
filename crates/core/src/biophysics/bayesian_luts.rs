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
//! * Gavel & von Heijne (1990), Shakin-Eshleman et al. (1996), Petrescu et al. (2004),
//!   Allen et al. (1995), & Shrimal et al. (2013): ER OST N-glycosylation priors & 3D
//!   steric burial `HSE-up` log-likelihood ratios.
//! * Zero-leakage audit verified against `37852` excluded oracle/canary
//!   accessions and `7` excluded species (`0` leaks).
//! * Reproducible generator: `scripts/generate-signalp-hmm-and-bayesian-luts.py`.

/// Chow (1970) confident-negative posterior ceiling (`p <= 0.20`).
pub const CHOW_CONFIDENT_NEGATIVE_MAX: f32 = 0.20;
/// Chow (1970) high-FP-cost warning/crop confident-positive floor (`p >= 0.80`, `c_err / c_R = 5`).
pub const CHOW_HIGH_FP_POSITIVE_MIN: f32 = 0.80;
/// Chow (1970) low-cost informational hint positive floor (`p >= 0.50`, `c_FN : c_FP : c_R = 5 : 2 : 1`).
pub const CHOW_LOW_COST_INFO_POSITIVE_MIN: f32 = 0.50;

/// Input Bernoulli probability clamping epsilon (`[1e-6, 1 - 1e-6]`) prior to `logit`.
pub(super) const BAYES_BERNOULLI_PROB_EPS: f64 = 1.0e-6;
/// Extreme scalar log-odds magnitude clamp (`±40.0` nats).
pub(super) const BAYES_LOG_ODDS_CLAMP: f64 = 40.0;

/// Physiological Boltzmann thermal energy $RT$ in kcal/mol at $T = 310$ K (Hessa et al. 2007).
pub const HESSA_RT_KCAL_PER_MOL: f64 = 0.616;
/// Calibrated 3-class uniform simplex reliability floor $\epsilon_{\text{hmm}}$ bounding raw
/// 1D SignalP-HMM log-odds to $|\eta^{(0)}| \le \ln(0.998 / 0.001) \approx 6.906$ nats.
pub const HMM_SIMPLEX_RELIABILITY_FLOOR: f64 = 0.003;

/// Curated Swiss-Prot `FT SIGNAL` positive log-odds boost (`+9.0` nats > `6.906 + 1.386`).
pub(super) const CURATED_SP_POS_LLR: f64 = 9.0;
/// Curated Swiss-Prot `FT SIGNAL` positive TM1-anchor exclusion penalty (`-9.0` nats).
pub(super) const CURATED_SP_POS_TM1_PENALTY_LLR: f64 = -9.0;
/// Curated Swiss-Prot negative SP log-odds penalty (`-9.0` nats).
pub(super) const CURATED_SP_NEG_LLR: f64 = -9.0;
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

/// Gavel & von Heijne (1990) baseline ER OST log-odds for `N-X-T` (`p ≈ 0.85`).
pub(super) const NGLYC_NXT_PRIOR_LLR: f64 = 1.734_601_06;
/// Gavel & von Heijne (1990) baseline ER OST log-odds for `N-X-S` (`p ≈ 0.58`).
pub(super) const NGLYC_NXS_PRIOR_LLR: f64 = 0.322_773_39;
/// Shakin-Eshleman et al. (1996) inhibitory `X in {W, D, E, L}` LLR on `N-X-S`.
pub(super) const NGLYC_SHAKIN_ESHLEMAN_X_LLR: f64 = -1.10;
/// Shrimal et al. (2013) extreme C-terminal (`<= 60 aa`) STT3A-escape LLR on `N-X-S`.
pub(super) const NGLYC_SHRIMAL_CTERM_NXS_LLR: f64 = -0.95;
/// Petrescu et al. (2004) 3D coil/turn local fold LLR.
pub(super) const NGLYC_3D_COIL_LLR: f64 = 0.25;
/// Petrescu et al. (2004) 3D rigid secondary-structure core LLR.
pub(super) const NGLYC_3D_CORE_LLR: f64 = -0.65;
/// Allen et al. (1995) flanking covalent 3D disulfide steric competition LLR.
pub(super) const NGLYC_3D_SS_FLANK_LLR: f64 = -0.65;
/// Allen et al. (1995) intra-sequon `N-C-[ST]` covalent 3D disulfide steric block LLR.
pub(super) const NGLYC_3D_SS_WITHIN_LLR: f64 = -1.50;

/// Petrescu et al. (2004) & Hamelryck (2005) 3D `HSE-up` steric burial LLR table (`128 B`
/// `.rodata`, indexed by `hse_up.min(31)`, strictly monotonically non-increasing).
pub(super) const NGLYC_HSE_UP_LLR_32: [f32; 32] = [
    0.8008, 0.7161, 0.6042, 0.4581, 0.2708, 0.0363, -0.2491, -0.5845, -0.963, -1.3708, -1.7892,
    -2.197, -2.5755, -2.9109, -3.1963, -3.4308, -3.6181, -3.7642, -3.8761, -3.9608, -4.0241,
    -4.0711, -4.1058, -4.1312, -4.1499, -4.1635, -4.1735, -4.1807, -4.186, -4.1898, -4.1926,
    -4.1946,
];

/// Baseline proteome obligate enzymatic cofactor prior when no Pfam EB match exists.
pub(super) const COFACTOR_BASE_PRIOR_PROB: f64 = 0.08;
/// Apo donor-shell 3D coordination geometry rejected steric/artifact LLR.
pub(super) const COFACTOR_DONOR_SHELL_REJECTED_LLR: f64 = -2.50;
/// Apo donor-shell 3D coordination geometry partial conserved shell LLR.
pub(super) const COFACTOR_DONOR_SHELL_PARTIAL_LLR: f64 = 1.50;
/// Apo donor-shell 3D coordination geometry canonical vetted shell LLR.
pub(super) const COFACTOR_DONOR_SHELL_CANONICAL_LLR: f64 = 3.50;
/// Sublinear `pdb_holo` homolog evidence log-odds scale factor.
pub(super) const COFACTOR_HOLO_SCALE: f64 = 2.60;
/// Upper cap (`+5.0` nats) on `pdb_holo` homolog log-odds evidence.
pub(super) const COFACTOR_HOLO_MAX_LLR: f64 = 5.0;
/// Sublinear experimental-apo negative evidence log-odds scale factor.
pub(super) const COFACTOR_APO_SCALE: f64 = -1.80;
/// Lower cap (`-3.5` nats) on experimental-apo negative log-odds evidence.
pub(super) const COFACTOR_APO_MIN_LLR: f64 = -3.5;

/// Strict Option 1 held-out 10-bin ECE exposure ceiling (`INV-AUDIT-BAYESIAN-CALIBRATION-1`).
pub const CALIBRATION_ECE_EXPOSURE_CEILING: f64 = 0.08;

/// Empirical zero-leakage 5-fold cross-validated scalar temperature $T$ (`Guo et al., 2017`) and
/// held-out calibration metrics (`2026-11-27-wave3-pr9-rm128-calibration.{json,md}`).
pub(super) const CALIB_SP_VS_TM1_TEMP: f64 = 1.098_213;
pub(super) const CALIB_SP_VS_TM1_OOF_ECE: f64 = 0.008_817;
pub(super) const CALIB_SP_VS_TM1_OOF_BRIER: f64 = 0.027_727;

pub(super) const CALIB_TM_HELIX_1D_TEMP: f64 = 1.566_174;
pub(super) const CALIB_TM_HELIX_1D_OOF_ECE: f64 = 0.034_807;
pub(super) const CALIB_TM_HELIX_1D_OOF_BRIER: f64 = 0.100_672;

pub(super) const CALIB_SECRETED_NGLYC_TEMP: f64 = 4.008_563;
pub(super) const CALIB_SECRETED_NGLYC_OOF_ECE: f64 = 0.088_271;
pub(super) const CALIB_SECRETED_NGLYC_OOF_BRIER: f64 = 0.240_136;

pub(super) const CALIB_COFACTOR_TEMP: f64 = 1.0;
pub(super) const CALIB_COFACTOR_OOF_ECE: f64 = 1.0;
pub(super) const CALIB_COFACTOR_OOF_BRIER: f64 = 1.0;

pub(super) const CALIB_SP_CYS_TEMP: f64 = 1.0;
pub(super) const CALIB_SP_CYS_OOF_ECE: f64 = 0.007_010;
pub(super) const CALIB_SP_CYS_OOF_BRIER: f64 = 0.016_937;
