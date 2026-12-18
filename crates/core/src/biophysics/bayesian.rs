//! Closed-Form Calibrated Bayesian Evidence Fusion (`pvault_core::biophysics::bayesian`).
//!
//! Replaces ad-hoc rule cascades with exact, zero-I/O, `wasm32`-clean log-odds Bayesian fusion
//! and Chow (1970) / Berger (1985) cost-ratio decision tiers (`ConfidentNegative`,
//! `AmbiguousAbstain`, `ConfidentPositive`):
//! 1. [`fuse_n_term_sp_vs_tm1`]: 3-class softmax evaluation of [`SignalPeptideHmmPosterior`]
//!    (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`, `INV-WD-BAYES-4`).
//! 2. [`fuse_single_tm_helix_posterior`], [`fuse_tm_helix_and_loop_sidedness`], and
//!    [`fuse_tm_helix_and_loop_sidedness_into`]: per-helix Hessa $\Delta G_{\text{app}}$ +
//!    globular Pfam/3D domain prior + 3D membrane-slab corroboration + exact `f64` log-domain
//!    2-state Belief Propagation with generative Binomial von Heijne (1992) positive-inside rule
//!    and $C^\infty$-continuous loop-0 SP anchoring across arbitrary helix counts $M \ge 0$.

use super::bayesian_luts::{
    BAYES_BERNOULLI_PROB_EPS, CALIB_SP_CYS_OOF_BRIER, CALIB_SP_CYS_OOF_ECE, CALIB_SP_CYS_TEMP,
    CALIB_SP_VS_TM1_OOF_BRIER, CALIB_SP_VS_TM1_OOF_ECE, CALIB_SP_VS_TM1_TEMP,
    CALIB_TM_HELIX_1D_OOF_BRIER, CALIB_TM_HELIX_1D_OOF_ECE, CALIB_TM_HELIX_1D_TEMP,
    CHOW_CONFIDENT_NEGATIVE_MAX_F64, CHOW_HIGH_FP_POSITIVE_MIN_F64,
    CHOW_LOW_COST_INFO_POSITIVE_MIN_F64, LOOP0_SP_ESCAPE_EPS, TM_3D_SLAB_CORROBORATED_LLR,
    TM_3D_SLAB_DISPROVED_LLR, TM_DOMAIN_GLOBULAR_3D_LLR, TM_DOMAIN_GLOBULAR_BOTH_LLR,
    TM_DOMAIN_GLOBULAR_PFAM_LLR, TM_HESSA_LLR_CLAMP, TM_MULTIPASS_COOP_LLR,
    TYPE_IV_TAIL_ANCHOR_LLR, VON_HEIJNE_KR_LN_NON, VON_HEIJNE_KR_LN_POS,
    VON_HEIJNE_KR_LOOP_LLR_CLAMP,
};
pub use super::bayesian_luts::{
    CALIBRATION_ECE_EXPOSURE_CEILING, CHOW_CONFIDENT_NEGATIVE_MAX, CHOW_HIGH_FP_POSITIVE_MIN,
    CHOW_LOW_COST_INFO_POSITIVE_MIN, HESSA_RT_KCAL_PER_MOL, HMM_SIMPLEX_RELIABILITY_FLOOR,
};
use super::signalp_hmm::SignalPeptideHmmPosterior;
use serde::{Deserialize, Serialize};

/// Maximum stack capacity for [`EvidenceTrail`] (at most 6 active terms across all 4 fusions).
pub const MAX_EVIDENCE_TERMS: usize = 8;

/// Maximum TM helix count using stack-only `[f64; 65]` log-domain message propagation before
/// seamlessly falling back to `Vec<f64>` with zero silent truncation (`INV-S1A-ZERO-TRUNCATION-4`).
const TM_STACK_MAX_HELICES: usize = 64;

/// Closed 1-byte Chow (1970) / Berger (1985) Bayes-risk decision tier (`Option<Self>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BayesianDecisionTier {
    /// Posterior `<= 0.20` (confident negative; suppress warning/crop).
    ConfidentNegative = 1,
    /// Posterior inside the Chow (1970) reject/abstain band (or corrupted non-finite primary
    /// input): abstain rather than emitting an overconfident binary flip.
    AmbiguousAbstain = 2,
    /// Posterior at or above the cost-profile positive threshold (`>= 0.80` for high-FP-cost
    /// warnings/crops; `>= 0.50` for low-cost informational hints).
    ConfidentPositive = 3,
}

const _: () = assert!(core::mem::size_of::<BayesianDecisionTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BayesianDecisionTier>>() == 1);

/// Closed 1-byte Chow (1970) cost-ratio profile (`Option<Self>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DecisionCostProfile {
    /// Symmetric Chow (1970) reject band `(0.20, 0.80)` (`c_err / c_R = 5`, `4:1` odds)
    /// for high-FP-cost construct warnings and sequence crops.
    #[default]
    HighFpCostWarningOrCrop = 1,
    /// Asymmetric Chow (1970) low-FP-cost profile (`<= 0.20` negative, `(0.20, 0.50)` abstain,
    /// `>= 0.50` positive; `c_FN : c_FP : c_R = 5 : 2 : 1`) for low-cost `Info` hints.
    LowCostInfoHint = 2,
}

const _: () = assert!(core::mem::size_of::<DecisionCostProfile>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DecisionCostProfile>>() == 1);

/// Canonical wire `evidence_terms[].source` identifier for `PVTOPO01 v3` neural CRF posteriors
/// (`INV-W14A-SAPI-PVTOPO3-2`, `INV-PVTOPO-NTERM-SSOT`).
pub const PVTOPO01_EVIDENCE_SOURCE: &str = "pvtopo01_v3";

/// Canonical human-readable provenance label for `PVTOPO01 v3` neural topology diagnostics
/// (`INV-W14A-SAPI-PVTOPO3-2`).
pub const PVTOPO01_DISPLAY_LABEL: &str = "PVTOPO01 v3";

/// Closed 1-byte evidence channel tag for [`EvidenceTerm`] (`Option<Self>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum EvidenceTermKind {
    Prior = 1,
    SignalPHmm = 2,
    HessaHelixDeltaG = 4,
    GlobularDomainPrior = 5,
    Membrane3dSlab = 6,
    MultiPassCooperative = 7,
    PositiveInsideRule = 8,
    SignalPeptideAnchor = 9,
    TailAnchoredPrior = 10,
    ForwardTopologyMessage = 11,
    BackwardTopologyMessage = 12,
    /// Auxiliary AFDB 3D membrane-bundle slab / lipid-belt corroboration outside the primary
    /// experimental template (`A9 #1`, e.g., `CYP3A4 P08684` `1TQN_A` unmodeled `1..27`).
    AfdbMembrane3dSlab = 24,
    /// Pre-calibrated `PVTOPO01 v3` neural CRF N-terminal marginal log-odds (`INV-PVTOPO-NTERM-SSOT`).
    Pvtopo01V3Crf = 25,
    /// Pre-calibrated `PVTOPO01 v3` neural CRF α-TM marginal log-odds (`INV-W1-PVTOPO-TM-AUTHORITY-3`).
    Pvtopo01V3TmHelix = 26,
}

impl EvidenceTermKind {
    /// Returns `true` iff this term is an uncalibrated engineering heuristic LLR not covered by
    /// the pure-1D `TmHelix` (`OOF_ECE = 0.059407`) or `PVTOPO01 v3` CRF calibration envelopes
    /// (`INV-W1-BAYES-CALIB-SCOPE-4`).
    #[inline]
    #[must_use]
    pub const fn is_uncalibrated_heuristic(self) -> bool {
        matches!(
            self,
            Self::GlobularDomainPrior
                | Self::Membrane3dSlab
                | Self::AfdbMembrane3dSlab
                | Self::MultiPassCooperative
                | Self::TailAnchoredPrior
        )
    }
}

const _: () = assert!(core::mem::size_of::<EvidenceTermKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<EvidenceTermKind>>() == 1);

/// Single additive log-odds evidence contribution in natural log units (nats).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct EvidenceTerm {
    pub kind: EvidenceTermKind,
    pub log_odds_delta: f32,
}

#[derive(Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
struct EvidenceTrailWire {
    terms: [EvidenceTerm; MAX_EVIDENCE_TERMS],
    len: u8,
}

/// Zero-heap-allocation fixed-capacity log-odds evidence trail (`<= 8` terms).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(try_from = "EvidenceTrailWire")]
pub struct EvidenceTrail {
    terms: [EvidenceTerm; MAX_EVIDENCE_TERMS],
    len: u8,
}

impl TryFrom<EvidenceTrailWire> for EvidenceTrail {
    type Error = &'static str;

    fn try_from(wire: EvidenceTrailWire) -> Result<Self, Self::Error> {
        if usize::from(wire.len) > MAX_EVIDENCE_TERMS {
            return Err("EvidenceTrail len exceeds MAX_EVIDENCE_TERMS (8)");
        }
        Ok(Self {
            terms: wire.terms,
            len: wire.len,
        })
    }
}

impl Default for EvidenceTrail {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl EvidenceTrail {
    /// Creates an empty evidence trail.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            terms: [EvidenceTerm {
                kind: EvidenceTermKind::Prior,
                log_odds_delta: 0.0,
            }; MAX_EVIDENCE_TERMS],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, kind: EvidenceTermKind, log_odds_delta: f64) {
        let idx = usize::from(self.len);
        if idx < MAX_EVIDENCE_TERMS {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "log_odds_delta is bounded finite f64 within [-40, +40], exact in f32 within 0.5 ULP"
            )]
            let delta_f32 = log_odds_delta as f32;
            self.terms[idx] = EvidenceTerm {
                kind,
                log_odds_delta: delta_f32,
            };
            self.len += 1;
        }
    }

    /// Borrowed slice of recorded evidence terms (bounded by [`MAX_EVIDENCE_TERMS`]).
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[EvidenceTerm] {
        &self.terms[..self.len()]
    }

    /// Exact number of recorded evidence terms (bounded by [`MAX_EVIDENCE_TERMS`]).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        let n = self.len as usize;
        if n > MAX_EVIDENCE_TERMS {
            MAX_EVIDENCE_TERMS
        } else {
            n
        }
    }

    /// Returns `true` iff no evidence terms were recorded.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Exact sum of all recorded `log_odds_delta` values (computed in `f64` for stability).
    #[inline]
    #[must_use]
    pub fn sum_log_odds(&self) -> f32 {
        let sum: f64 = self
            .as_slice()
            .iter()
            .map(|t| f64::from(t.log_odds_delta))
            .sum();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Sum of <= 8 bounded finite log-odds terms fits in normal f32"
        )]
        {
            sum as f32
        }
    }
}

/// Uncalibrated additive log-odds in natural log units (nats), eliminating raw-`f64` probability
/// primitive obsession across Bayesian fusion and calibration entry points
/// (`INV-BAYES-CALIB-SSOT-FAILCLOSED`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct RawLogOdds(f64);

impl RawLogOdds {
    /// Wraps a raw log-odds value in natural log units (nats).
    #[inline]
    #[must_use]
    pub const fn new(nats: f64) -> Self {
        Self(nats)
    }

    /// Underlying raw log-odds in nats.
    #[inline]
    #[must_use]
    pub const fn nats(self) -> f64 {
        self.0
    }

    /// Returns `true` iff the underlying log-odds is finite (`!NaN && !Inf`).
    #[inline]
    #[must_use]
    pub const fn is_finite(self) -> bool {
        self.0.is_finite()
    }

    /// Uncalibrated logistic transform $\sigma(\ell)$ (for raw telemetry/display only; NEVER feed
    /// directly into Chow decision tiers).
    #[inline]
    #[must_use]
    pub fn uncalibrated_probability(self) -> f64 {
        sigma_f64(self.0)
    }

    /// Temperature-scaled log-odds $\ell / T$.
    #[inline]
    #[must_use]
    pub const fn scale_by_temperature(self, temperature: f64) -> f64 {
        self.0 / temperature
    }
}

/// Closed stack-`Copy` calibrated posterior probability ADT making it structurally unrepresentable
/// to pass an uncalibrated (`OOF_ECE > 0.08` or `CalibrationExposure::Abstained`), non-finite, or
/// force-abstained probability into Chow (1970) decision-tier classification
/// (`INV-BAYES-CALIB-SSOT-FAILCLOSED`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CalibratedPosterior {
    /// Empirically calibrated probability in `[0.0, 1.0]` with its governing temperature `T > 0`.
    Calibrated { prob: f64, temperature: f64 },
    /// Fail-closed abstention (uncalibrated family with `OOF_ECE > 0.08`, non-finite input, or
    /// explicit `force_abstain`).
    Abstained,
}

impl CalibratedPosterior {
    /// Constructs a calibrated posterior from a pre-calibrated (`T = 1.0`) log-odds value outside
    /// the 5-family LUT table (specifically 2-state tree-BP loop sidedness fed by calibrated helix
    /// flip probabilities), failing closed on non-finite input or `force_abstain`.
    #[inline]
    #[must_use]
    pub fn from_precalibrated_log_odds(raw: RawLogOdds, force_abstain: bool) -> Self {
        if force_abstain || !raw.is_finite() {
            Self::Abstained
        } else {
            Self::Calibrated {
                prob: sigma_f64(raw.nats()).clamp(0.0, 1.0),
                temperature: 1.0,
            }
        }
    }

    /// Constructs a calibrated posterior from a pre-calibrated (`T = 1.0`) probability outside the
    /// 5-family LUT table (specifically temperature-calibrated `PVTOPO01 v2` CRF marginals),
    /// failing closed on non-finite input or `force_abstain`.
    #[inline]
    #[must_use]
    pub fn from_precalibrated_prob(prob: f64, force_abstain: bool) -> Self {
        if force_abstain || !prob.is_finite() {
            Self::Abstained
        } else {
            Self::Calibrated {
                prob: prob.clamp(0.0, 1.0),
                temperature: 1.0,
            }
        }
    }

    /// Returns `Some(prob)` in `[0.0, 1.0]` when calibrated, or `None` when abstained.
    #[inline]
    #[must_use]
    pub const fn probability(self) -> Option<f64> {
        match self {
            Self::Calibrated { prob, .. } => Some(prob),
            Self::Abstained => None,
        }
    }

    /// Returns the governing temperature `T > 0` when calibrated, or `None` when abstained.
    #[inline]
    #[must_use]
    pub const fn temperature(self) -> Option<f64> {
        match self {
            Self::Calibrated { temperature, .. } => Some(temperature),
            Self::Abstained => None,
        }
    }

    /// Classifies this calibrated posterior into a Chow (1970) [`BayesianDecisionTier`],
    /// unconditionally returning [`BayesianDecisionTier::AmbiguousAbstain`] for [`Self::Abstained`].
    #[inline]
    #[must_use]
    pub fn classify_tier(self, profile: DecisionCostProfile) -> BayesianDecisionTier {
        let Self::Calibrated { prob, .. } = self else {
            return BayesianDecisionTier::AmbiguousAbstain;
        };
        if !prob.is_finite() {
            return BayesianDecisionTier::AmbiguousAbstain;
        }
        let pos_min = match profile {
            DecisionCostProfile::HighFpCostWarningOrCrop => CHOW_HIGH_FP_POSITIVE_MIN_F64,
            DecisionCostProfile::LowCostInfoHint => CHOW_LOW_COST_INFO_POSITIVE_MIN_F64,
        };
        if prob >= pos_min {
            BayesianDecisionTier::ConfidentPositive
        } else if prob <= CHOW_CONFIDENT_NEGATIVE_MAX_F64 {
            BayesianDecisionTier::ConfidentNegative
        } else {
            BayesianDecisionTier::AmbiguousAbstain
        }
    }
}

/// Closed 1-byte uncalibrated operational heuristic classification strictly decoupled from
/// empirically calibrated Chow (1970) [`BayesianDecisionTier`] (`size_of == 1`,
/// `size_of::<Option<Self>>() == 1`, `INV-BAYES-CALIB-SSOT-FAILCLOSED`, `INV-W1-BAYES-CALIB-SCOPE-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum HeuristicDecisionVerdict {
    /// Heuristic score `sigma(log_odds) <= 0.20` (operational suppression / negative signal).
    Unlikely = 1,
    /// Heuristic score in `(0.20, pos_min)` or non-finite input (operational abstention).
    #[default]
    Indeterminate = 2,
    /// Heuristic score `sigma(log_odds) >= pos_min` (operational support / positive signal).
    Likely = 3,
}

const _: () = assert!(core::mem::size_of::<HeuristicDecisionVerdict>() == 1);
const _: () = assert!(core::mem::size_of::<Option<HeuristicDecisionVerdict>>() == 1);

/// Classifies a finite operational log-odds value into [`HeuristicDecisionVerdict`] using the
/// operational cutoffs for `profile`, failing closed to [`HeuristicDecisionVerdict::Indeterminate`]
/// when `force_indeterminate` is `true` or `raw` is non-finite.
#[inline]
#[must_use]
pub fn classify_heuristic_decision_verdict(
    raw: RawLogOdds,
    profile: DecisionCostProfile,
    force_indeterminate: bool,
) -> HeuristicDecisionVerdict {
    if force_indeterminate || !raw.is_finite() {
        return HeuristicDecisionVerdict::Indeterminate;
    }
    let prob = raw.uncalibrated_probability();
    if !prob.is_finite() {
        return HeuristicDecisionVerdict::Indeterminate;
    }
    let pos_min = match profile {
        DecisionCostProfile::HighFpCostWarningOrCrop => CHOW_HIGH_FP_POSITIVE_MIN_F64,
        DecisionCostProfile::LowCostInfoHint => CHOW_LOW_COST_INFO_POSITIVE_MIN_F64,
    };
    if prob >= pos_min {
        HeuristicDecisionVerdict::Likely
    } else if prob <= CHOW_CONFIDENT_NEGATIVE_MAX_F64 {
        HeuristicDecisionVerdict::Unlikely
    } else {
        HeuristicDecisionVerdict::Indeterminate
    }
}

/// Closed 1-byte N-terminal topology & signal-peptide predictor provenance (`size_of == 1`,
/// `Option<Self> == 1`, `INV-PVTOPO-NTERM-SSOT`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum NtermEvidenceSource {
    /// Classical 1D `SignalP-HMM` 3-class softmax model (`T = 1.0`, `OOF_ECE = 0.010389`).
    #[default]
    SignalpHmm = 1,
    /// Temperature-calibrated `PVTOPO01 v3` neural CRF (`T = 1.0`, independent marginals).
    Pvtopo01V3 = 2,
}

const _: () = assert!(core::mem::size_of::<NtermEvidenceSource>() == 1);
const _: () = assert!(core::mem::size_of::<Option<NtermEvidenceSource>>() == 1);

/// Cohesive stack-`Copy` N-terminal SP & TM1 topology evidence carrier preserving explicit
/// predictor provenance and independent non-disjoint `(p_sp, p_tm1)` marginals
/// (`INV-PVTOPO-NTERM-SSOT`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NtermTopologyEvidence {
    pub source: NtermEvidenceSource,
    /// Calibrated marginal posterior for Sec/SPI (`Abstained` on non-finite input).
    pub sp_posterior: CalibratedPosterior,
    /// Calibrated marginal posterior for TM1 (`Abstained` on non-finite input).
    pub tm1_posterior: CalibratedPosterior,
    /// Independent calibrated marginal probability $P(\text{Sec/SPI}) \in [0, 1]$.
    pub p_sp: f32,
    /// Independent calibrated marginal probability $P(\text{TM1}) \in [0, 1]$ (never clamped by
    /// `1.0 - p_sp` for `PVTOPO01 v3`).
    pub p_tm1: f32,
    pub sp_tier: BayesianDecisionTier,
    pub tm1_tier: BayesianDecisionTier,
    pub map_cleavage_pos: Option<u16>,
    /// Underlying 3-class `SignalP-HMM` posterior (populated strictly for [`NtermEvidenceSource::SignalpHmm`]).
    pub signalp_posterior: Option<NTermSpVsTm1Posterior>,
}

impl NtermTopologyEvidence {
    /// Wraps a calibrated 3-class `SignalP-HMM` [`NTermSpVsTm1Posterior`].
    #[inline]
    #[must_use]
    pub fn from_signalp_hmm(post: NTermSpVsTm1Posterior) -> Self {
        let sp_posterior = if post.sp_bg_log_odds.is_finite() && post.p_sp.is_finite() {
            CalibratedPosterior::Calibrated {
                prob: f64::from(post.p_sp).clamp(0.0, 1.0),
                temperature: CALIB_SP_VS_TM1_TEMP,
            }
        } else {
            CalibratedPosterior::Abstained
        };
        let tm1_posterior = if post.tm1_bg_log_odds.is_finite() && post.p_tm1_anchor.is_finite() {
            CalibratedPosterior::Calibrated {
                prob: f64::from(post.p_tm1_anchor).clamp(0.0, 1.0),
                temperature: CALIB_SP_VS_TM1_TEMP,
            }
        } else {
            CalibratedPosterior::Abstained
        };
        Self {
            source: NtermEvidenceSource::SignalpHmm,
            sp_posterior,
            tm1_posterior,
            p_sp: post.p_sp,
            p_tm1: post.p_tm1_anchor,
            sp_tier: post.sp_tier,
            tm1_tier: post.tm1_tier,
            map_cleavage_pos: post.map_cleavage_pos,
            signalp_posterior: Some(post),
        }
    }

    /// Constructs independent, already temperature-calibrated (`T = 1.0`) `PVTOPO01 v3` CRF
    /// N-terminal evidence without collapsing `(p_sp, p_tm1)` into a 3-class simplex.
    #[must_use]
    pub fn from_pvtopo01_v3(
        p_sp_raw: f32,
        p_tm1_raw: f32,
        map_cleavage_pos: Option<u16>,
        cost_profile: DecisionCostProfile,
    ) -> Self {
        let cal_sp = CalibratedPosterior::from_precalibrated_prob(f64::from(p_sp_raw), false);
        let cal_tm1 = CalibratedPosterior::from_precalibrated_prob(f64::from(p_tm1_raw), false);
        Self {
            source: NtermEvidenceSource::Pvtopo01V3,
            sp_posterior: cal_sp,
            tm1_posterior: cal_tm1,
            p_sp: cal_sp.probability().map_or(0.0, cast_f64_to_f32_prob),
            p_tm1: cal_tm1.probability().map_or(0.0, cast_f64_to_f32_prob),
            sp_tier: classify_decision_tier(cal_sp, cost_profile),
            tm1_tier: classify_decision_tier(cal_tm1, cost_profile),
            map_cleavage_pos,
            signalp_posterior: None,
        }
    }
}

/// Cohesive input struct for [`fuse_n_term_sp_vs_tm1`] (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`,
/// `INV-WD-BAYES-4`: pure SignalP-HMM simplex without double-counted Hessa TM1 LLR).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NTermSpVsTm1Input {
    pub hmm: SignalPeptideHmmPosterior,
    pub cost_profile: DecisionCostProfile,
}

/// Structured 3-class (`SP` / `TM1` / `BG`) Bayesian posterior emitted by [`fuse_n_term_sp_vs_tm1`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NTermSpVsTm1Posterior {
    pub p_sp: f32,
    pub p_tm1_anchor: f32,
    pub p_cytosolic: f32,
    /// BG-referenced log-odds $\eta_{\text{sp}} = \ln(P(\text{SP}) / P(\text{BG}))$.
    pub sp_bg_log_odds: f32,
    /// BG-referenced log-odds $\eta_{\text{tm1}} = \ln(P(\text{TM1}) / P(\text{BG}))$.
    pub tm1_bg_log_odds: f32,
    pub sp_tier: BayesianDecisionTier,
    pub tm1_tier: BayesianDecisionTier,
    pub map_cleavage_pos: Option<u16>,
    /// Additive log-odds trail summing verbatim to `sp_bg_log_odds`.
    pub sp_evidence_terms: EvidenceTrail,
    /// Additive log-odds trail summing verbatim to `tm1_bg_log_odds`.
    pub tm1_evidence_terms: EvidenceTrail,
}

impl NTermSpVsTm1Posterior {
    /// Returns `true` iff this posterior carries pre-calibrated `PVTOPO01 v3` CRF independent
    /// Bernoulli marginals rather than 3-class `SignalP-HMM` BG-referenced log-odds
    /// (`INV-PVTOPO-NTERM-SSOT`).
    #[inline]
    #[must_use]
    pub fn is_pvtopo01_v3(&self) -> bool {
        self.sp_evidence_terms
            .as_slice()
            .iter()
            .any(|t| t.kind == EvidenceTermKind::Pvtopo01V3Crf)
    }

    /// Constructs a `PVTOPO01 v3`-tagged [`NTermSpVsTm1Posterior`] storing independent Bernoulli
    /// marginal logits (`logit(p_sp)` and `logit(p_tm1)`) without `1.0 - p_sp` simplex collapse
    /// (`INV-PVTOPO-NTERM-SSOT`).
    #[must_use]
    pub fn from_pvtopo01_v3(
        p_sp_raw: f32,
        p_tm1_raw: f32,
        map_cleavage_pos: Option<u16>,
        cost_profile: DecisionCostProfile,
    ) -> Self {
        let cal_sp = CalibratedPosterior::from_precalibrated_prob(f64::from(p_sp_raw), false);
        let cal_tm1 = CalibratedPosterior::from_precalibrated_prob(f64::from(p_tm1_raw), false);
        let p_sp_f64 = cal_sp.probability();
        let p_tm1_f64 = cal_tm1.probability();
        let p_sp = p_sp_f64.map_or(0.0, cast_f64_to_f32_prob);
        let p_tm1 = p_tm1_f64.map_or(0.0, cast_f64_to_f32_prob);
        let p_cyto = cast_f64_to_f32_prob((1.0 - f64::from(p_sp)) * (1.0 - f64::from(p_tm1)));
        let mut sp_trail = EvidenceTrail::new();
        let mut tm1_trail = EvidenceTrail::new();
        let sp_bg_log_odds = if let Some(ps) = p_sp_f64 {
            let l = logit_bernoulli_f64(ps);
            sp_trail.push(EvidenceTermKind::Pvtopo01V3Crf, l);
            cast_f64_to_f32_llr(l)
        } else {
            sp_trail.push(EvidenceTermKind::Pvtopo01V3Crf, 0.0);
            f32::NAN
        };
        let tm1_bg_log_odds = if let Some(pt) = p_tm1_f64 {
            let l = logit_bernoulli_f64(pt);
            tm1_trail.push(EvidenceTermKind::Pvtopo01V3Crf, l);
            cast_f64_to_f32_llr(l)
        } else {
            tm1_trail.push(EvidenceTermKind::Pvtopo01V3Crf, 0.0);
            f32::NAN
        };
        Self {
            p_sp,
            p_tm1_anchor: p_tm1,
            p_cytosolic: p_cyto,
            sp_bg_log_odds,
            tm1_bg_log_odds,
            sp_tier: classify_decision_tier(cal_sp, cost_profile),
            tm1_tier: classify_decision_tier(cal_tm1, cost_profile),
            map_cleavage_pos,
            sp_evidence_terms: sp_trail,
            tm1_evidence_terms: tm1_trail,
        }
    }
}

/// Closed 1-byte globular-domain context for a candidate TM helix (`Option<Self>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TmHelixDomainContext {
    #[default]
    None = 1,
    InsideGlobularPfam = 2,
    Inside3dGlobularFold = 3,
    InsidePfamAnd3dGlobular = 4,
}

const _: () = assert!(core::mem::size_of::<TmHelixDomainContext>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TmHelixDomainContext>>() == 1);

/// Closed 1-byte 3D membrane-bundle slab corroboration status (`Option<Self>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Tm3dSlabEvidence {
    #[default]
    Unmodeled = 1,
    CorroboratedByBundleSlab = 2,
    DisprovedSolubleNonSlab = 3,
    /// Corroborated exclusively by an auxiliary AFDB 3D membrane-bundle slab outside the primary
    /// experimental template (`A9 #1`, emits `"afdb_3d_lipid_belt"` with identical `+2.80` LLR).
    CorroboratedByAfdbBundleSlab = 4,
}

impl Tm3dSlabEvidence {
    /// Returns `true` iff this helix is corroborated by either a primary or auxiliary AFDB 3D
    /// membrane-bundle slab.
    #[inline]
    #[must_use]
    pub const fn is_corroborated(self) -> bool {
        matches!(
            self,
            Self::CorroboratedByBundleSlab | Self::CorroboratedByAfdbBundleSlab
        )
    }
}

const _: () = assert!(core::mem::size_of::<Tm3dSlabEvidence>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Tm3dSlabEvidence>>() == 1);

/// Closed 1-byte multi-pass cooperative insertion context (`Option<Self>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TmInsertionContext {
    #[default]
    Standalone = 1,
    MultiPassCooperative = 2,
}

const _: () = assert!(core::mem::size_of::<TmInsertionContext>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TmInsertionContext>>() == 1);

/// Closed 1-byte Kutay et al. (1993) Type-IV tail-anchored orientation prior (`Option<Self>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TailAnchoredPrior {
    #[default]
    None = 1,
    TypeIvTailAnchor = 2,
}

const _: () = assert!(core::mem::size_of::<TailAnchoredPrior>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TailAnchoredPrior>>() == 1);

/// Cohesive per-helix evidence descriptor for [`fuse_single_tm_helix_posterior`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TmHelixEvidenceInput {
    pub hessa_dg_kcal: f32,
    pub domain_context: TmHelixDomainContext,
    pub slab_3d: Tm3dSlabEvidence,
    pub insertion_context: TmInsertionContext,
}

/// Dimensionally homogeneous flanking basic-residue evidence for a loop between TM helices.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct LoopEvidenceInput {
    /// Count of `K + R` residues inside the loop's flanking TM window (`<= flanking_window_len`).
    pub flanking_kr_count: u16,
    /// Total residue length of the loop's flanking TM window (`0` contributes exact neutral `0.0`).
    pub flanking_window_len: u16,
}

/// Cohesive input descriptor for [`fuse_tm_helix_and_loop_sidedness`] and
/// [`fuse_tm_helix_and_loop_sidedness_into`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TmTopologyFusionInput<'a> {
    pub helices: &'a [TmHelixEvidenceInput],
    pub loops: &'a [LoopEvidenceInput],
    pub sp_posterior: f32,
    pub tail_anchored_prior: TailAnchoredPrior,
    pub cost_profile: DecisionCostProfile,
}

/// Per-helix posterior emitted by [`fuse_single_tm_helix_posterior`],
/// [`TmHelixPosterior::from_pvtopo01_v3`], or [`TmHelixPosterior::from_3d_slab_only`].
///
/// Strictly enforces `INV-W1-BAYES-CALIB-SCOPE-4`: whenever any uncalibrated heuristic term
/// (`GlobularDomainPrior`, `Membrane3dSlab`, `AfdbMembrane3dSlab`, `MultiPassCooperative`,
/// `TailAnchoredPrior`) is active or inputs are non-finite, `calibrated` is
/// [`CalibratedPosterior::Abstained`] and `tier` is [`BayesianDecisionTier::AmbiguousAbstain`],
/// while operational heuristic decisions are carried explicitly in `heuristic_verdict`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TmHelixPosterior {
    pub p_tm: f32,
    pub log_odds: f32,
    pub calibrated: CalibratedPosterior,
    pub tier: BayesianDecisionTier,
    pub heuristic_verdict: HeuristicDecisionVerdict,
    pub evidence_terms: EvidenceTrail,
}

impl TmHelixPosterior {
    /// Returns `true` iff this posterior carries `PVTOPO01 v3` CRF α-TM evidence.
    #[inline]
    #[must_use]
    pub fn is_pvtopo01_v3(&self) -> bool {
        self.evidence_terms
            .as_slice()
            .iter()
            .any(|t| t.kind == EvidenceTermKind::Pvtopo01V3TmHelix)
    }

    /// Fail-closed abstained sentinel for corrupted / non-finite / uncorroborated inputs.
    #[inline]
    #[must_use]
    pub const fn fail_closed_abstained(evidence_terms: EvidenceTrail) -> Self {
        Self {
            p_tm: f32::NAN,
            log_odds: f32::NAN,
            calibrated: CalibratedPosterior::Abstained,
            tier: BayesianDecisionTier::AmbiguousAbstain,
            heuristic_verdict: HeuristicDecisionVerdict::Indeterminate,
            evidence_terms,
        }
    }

    /// Constructs a TM-helix posterior directly from a temperature-calibrated (`T = 1.0`)
    /// `PVTOPO01 v3` CRF α-TM marginal probability `p_crf` in `[0.0, 1.0]`, optionally combined
    /// with 3D membrane-bundle slab corroboration (`INV-W1-PVTOPO-TM-AUTHORITY-3`,
    /// `INV-W1-BAYES-CALIB-SCOPE-4`).
    #[must_use]
    pub fn from_pvtopo01_v3(
        p_crf: f32,
        slab_3d: Tm3dSlabEvidence,
        cost_profile: DecisionCostProfile,
    ) -> Self {
        if !p_crf.is_finite() || !(0.0..=1.0).contains(&p_crf) {
            return Self::fail_closed_abstained(EvidenceTrail::new());
        }
        let p_f64 = f64::from(p_crf);
        let l_crf = logit_bernoulli_f64(p_f64);
        let mut trail = EvidenceTrail::new();
        trail.push(EvidenceTermKind::Pvtopo01V3TmHelix, l_crf);
        let mut log_odds = l_crf;

        let slab_corroborated = match slab_3d {
            Tm3dSlabEvidence::CorroboratedByBundleSlab => {
                trail.push(
                    EvidenceTermKind::Membrane3dSlab,
                    TM_3D_SLAB_CORROBORATED_LLR,
                );
                log_odds += TM_3D_SLAB_CORROBORATED_LLR;
                true
            }
            Tm3dSlabEvidence::CorroboratedByAfdbBundleSlab => {
                trail.push(
                    EvidenceTermKind::AfdbMembrane3dSlab,
                    TM_3D_SLAB_CORROBORATED_LLR,
                );
                log_odds += TM_3D_SLAB_CORROBORATED_LLR;
                true
            }
            Tm3dSlabEvidence::Unmodeled | Tm3dSlabEvidence::DisprovedSolubleNonSlab => false,
        };

        let raw_llr = RawLogOdds::new(log_odds);
        if slab_corroborated {
            Self {
                p_tm: cast_f64_to_f32_prob(raw_llr.uncalibrated_probability()),
                log_odds: cast_f64_to_f32_llr(log_odds),
                calibrated: CalibratedPosterior::Abstained,
                tier: BayesianDecisionTier::AmbiguousAbstain,
                heuristic_verdict: classify_heuristic_decision_verdict(
                    raw_llr,
                    cost_profile,
                    false,
                ),
                evidence_terms: trail,
            }
        } else {
            let calibrated = CalibratedPosterior::from_precalibrated_prob(p_f64, false);
            let tier = classify_decision_tier(calibrated, cost_profile);
            let heuristic_verdict =
                classify_heuristic_decision_verdict(raw_llr, cost_profile, false);
            Self {
                p_tm: calibrated
                    .probability()
                    .map_or(f32::NAN, cast_f64_to_f32_prob),
                log_odds: cast_f64_to_f32_llr(log_odds),
                calibrated,
                tier,
                heuristic_verdict,
                evidence_terms: trail,
            }
        }
    }

    /// Constructs a heuristic-only TM-helix posterior for an `RM-177` 3D membrane-bundle slab
    /// span with zero overlapping `PVTOPO01 v3` α-TM prediction (`INV-W1-PVTOPO-TM-AUTHORITY-3`).
    /// Fails closed (`NaN` / `Abstained` / `Indeterminate`) whenever `!slab_3d.is_corroborated()`.
    #[must_use]
    pub fn from_3d_slab_only(slab_3d: Tm3dSlabEvidence, cost_profile: DecisionCostProfile) -> Self {
        let kind = match slab_3d {
            Tm3dSlabEvidence::CorroboratedByBundleSlab => EvidenceTermKind::Membrane3dSlab,
            Tm3dSlabEvidence::CorroboratedByAfdbBundleSlab => EvidenceTermKind::AfdbMembrane3dSlab,
            Tm3dSlabEvidence::Unmodeled | Tm3dSlabEvidence::DisprovedSolubleNonSlab => {
                return Self::fail_closed_abstained(EvidenceTrail::new());
            }
        };
        let mut trail = EvidenceTrail::new();
        trail.push(kind, TM_3D_SLAB_CORROBORATED_LLR);
        let raw_llr = RawLogOdds::new(TM_3D_SLAB_CORROBORATED_LLR);
        Self {
            p_tm: cast_f64_to_f32_prob(raw_llr.uncalibrated_probability()),
            log_odds: cast_f64_to_f32_llr(TM_3D_SLAB_CORROBORATED_LLR),
            calibrated: CalibratedPosterior::Abstained,
            tier: BayesianDecisionTier::AmbiguousAbstain,
            heuristic_verdict: classify_heuristic_decision_verdict(raw_llr, cost_profile, false),
            evidence_terms: trail,
        }
    }
}

/// Per-loop lumenal/extracellular sidedness posterior emitted by
/// [`fuse_tm_helix_and_loop_sidedness`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoopSidednessPosterior {
    pub p_lumenal: f32,
    pub log_odds: f32,
    pub calibrated: CalibratedPosterior,
    pub tier: BayesianDecisionTier,
    pub heuristic_verdict: HeuristicDecisionVerdict,
    pub evidence_terms: EvidenceTrail,
}

/// Fail-closed buffer capacity error returned by [`fuse_tm_helix_and_loop_sidedness_into`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TmFusionBufferError {
    HelicesSliceTooSmall { needed: usize, provided: usize },
    LoopsSliceTooSmall { needed: usize, provided: usize },
}

/// Owned convenience result returned by [`fuse_tm_helix_and_loop_sidedness`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TmTopologyFusionResult {
    pub helices: Vec<TmHelixPosterior>,
    pub loops: Vec<LoopSidednessPosterior>,
}

// ---------------------------------------------------------------------------
// Exact f64 Log-Odds & Chow (1970) Decision Helpers
// ---------------------------------------------------------------------------

/// Classifies a [`CalibratedPosterior`] into a Chow (1970) [`BayesianDecisionTier`].
///
/// Uncalibrated (`held_out_ece > 0.08` or `CalibrationExposure::Abstained`), non-finite, or
/// force-abstained posteriors (`CalibratedPosterior::Abstained`) unconditionally return
/// [`BayesianDecisionTier::AmbiguousAbstain`] under both cost profiles
/// (`INV-BAYES-CALIB-SSOT-FAILCLOSED`).
#[inline]
#[must_use]
pub fn classify_decision_tier(
    calibrated: CalibratedPosterior,
    profile: DecisionCostProfile,
) -> BayesianDecisionTier {
    calibrated.classify_tier(profile)
}

#[inline]
fn sigma_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn logit_bernoulli_f64(p: f64) -> f64 {
    let clamped = p.clamp(BAYES_BERNOULLI_PROB_EPS, 1.0 - BAYES_BERNOULLI_PROB_EPS);
    (clamped / (1.0 - clamped)).ln()
}

#[inline]
fn logaddexp_f64(a: f64, b: f64) -> f64 {
    let hi = a.max(b);
    let lo = a.min(b);
    if hi.is_finite() {
        hi + (lo - hi).exp().ln_1p()
    } else {
        hi
    }
}

/// Exact `f64` log-domain 2-state belief propagation across a candidate TM helix with flip
/// log-odds `l_tm` (`q = sigma(l_tm)`, `1 - q = sigma(-l_tm)`):
/// `m_next = logaddexp(x, l_tm) - logaddexp(x + l_tm, 0.0)`.
#[inline]
fn propagate_flip_log_odds(x: f64, l_tm: f64) -> f64 {
    logaddexp_f64(x, l_tm) - logaddexp_f64(x + l_tm, 0.0)
}

#[inline]
fn cast_f64_to_f32_prob(p: f64) -> f32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Probability p is clamped to [0.0, 1.0] before narrowing to f32"
    )]
    {
        p.clamp(0.0, 1.0) as f32
    }
}

#[inline]
fn cast_f64_to_f32_llr(x: f64) -> f32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Finite bounded log-odds fits in normal f32 within 0.5 ULP"
    )]
    {
        x as f32
    }
}

// ---------------------------------------------------------------------------
// Fusion 1: N-Terminal SP vs. TM1 Anchor vs. Cytosolic Background
// ---------------------------------------------------------------------------

/// Normalizes and reliability-smooths the 3-class HMM simplex `(p_sp, p_tm1, p_bg)` into
/// BG-referenced base log-odds `(eta_sp_0, eta_tm1_0, had_non_finite)`.
fn sanitize_hmm_simplex_to_log_odds(hmm: &SignalPeptideHmmPosterior) -> (f64, f64, bool) {
    if !hmm.p_sp.is_finite() || !hmm.p_tm1_anchor.is_finite() {
        return (0.0, 0.0, true);
    }
    let mut sp = f64::from(hmm.p_sp).max(0.0);
    let mut tm1 = f64::from(hmm.p_tm1_anchor).max(0.0);
    let sum = sp + tm1;
    let bg = if sum > 1.0 {
        sp /= sum;
        tm1 /= sum;
        0.0
    } else {
        (1.0 - sum).max(0.0)
    };
    let eps = HMM_SIMPLEX_RELIABILITY_FLOOR;
    let u = eps / 3.0;
    let keep = 1.0 - eps;
    let sp_s = keep * sp + u;
    let tm1_s = keep * tm1 + u;
    let bg_s = keep * bg + u;
    ((sp_s / bg_s).ln(), (tm1_s / bg_s).ln(), false)
}

/// Evaluates 3-state SignalP-HMM posteriors via exact 3-class softmax over BG-referenced
/// log-odds (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`, `INV-WD-BAYES-4`).
#[must_use]
pub fn fuse_n_term_sp_vs_tm1(input: NTermSpVsTm1Input) -> NTermSpVsTm1Posterior {
    let (eta_sp_0, eta_tm1_0, hmm_non_finite) = sanitize_hmm_simplex_to_log_odds(&input.hmm);
    let mut sp_trail = EvidenceTrail::new();
    let mut tm1_trail = EvidenceTrail::new();

    sp_trail.push(EvidenceTermKind::SignalPHmm, eta_sp_0);
    tm1_trail.push(EvidenceTermKind::SignalPHmm, eta_tm1_0);

    let eta_sp = eta_sp_0;
    let eta_tm1 = eta_tm1_0;

    let map_cleavage_pos = input.hmm.map_cleavage_pos;

    // Overflow-proof Guo et al. (2017) 3-class multiclass temperature-scaled softmax over
    // (eta_sp / T, eta_tm1 / T, 0.0) using the single MODEL_CALIBRATION_POLICIES[SpVsTm1] SSOT
    // (`INV-BAYES-CALIB-SSOT-FAILCLOSED`).
    let policy = model_calibration_policy(BayesianModelFamily::SpVsTm1);
    let inv_t = if policy.is_calibratable() {
        1.0 / policy.temperature
    } else {
        1.0
    };
    let eta_sp_scaled = eta_sp * inv_t;
    let eta_tm1_scaled = eta_tm1 * inv_t;
    let log_z = logaddexp_f64(0.0, logaddexp_f64(eta_sp_scaled, eta_tm1_scaled));
    let p_sp = cast_f64_to_f32_prob((eta_sp_scaled - log_z).exp());
    let p_tm1 = cast_f64_to_f32_prob((eta_tm1_scaled - log_z).exp());
    let p_bg = cast_f64_to_f32_prob((-log_z).exp());

    let cal_sp = policy.calibrate_multiclass_binary_margin(
        RawLogOdds::new(eta_sp),
        RawLogOdds::new(eta_tm1),
        hmm_non_finite,
    );
    let cal_tm1 = policy.calibrate_multiclass_binary_margin(
        RawLogOdds::new(eta_tm1),
        RawLogOdds::new(eta_sp),
        hmm_non_finite,
    );
    let sp_tier = classify_decision_tier(cal_sp, input.cost_profile);
    let tm1_tier = classify_decision_tier(cal_tm1, input.cost_profile);

    NTermSpVsTm1Posterior {
        p_sp,
        p_tm1_anchor: p_tm1,
        p_cytosolic: p_bg,
        sp_bg_log_odds: cast_f64_to_f32_llr(eta_sp),
        tm1_bg_log_odds: cast_f64_to_f32_llr(eta_tm1),
        sp_tier,
        tm1_tier,
        map_cleavage_pos,
        sp_evidence_terms: sp_trail,
        tm1_evidence_terms: tm1_trail,
    }
}

// ---------------------------------------------------------------------------
// Fusion 2: Per-Helix P(TM) & Exact Log-Domain Per-Loop P(lumenal)
// ---------------------------------------------------------------------------

fn eval_single_tm_helix_f64(
    helix: TmHelixEvidenceInput,
    cost_profile: DecisionCostProfile,
) -> (TmHelixPosterior, f64, bool, bool) {
    let mut trail = EvidenceTrail::new();
    let hessa_non_finite = !helix.hessa_dg_kcal.is_finite();
    if hessa_non_finite {
        trail.push(EvidenceTermKind::HessaHelixDeltaG, 0.0);
        return (
            TmHelixPosterior::fail_closed_abstained(trail),
            0.0,
            true,
            true,
        );
    }
    let llr_hessa = (-f64::from(helix.hessa_dg_kcal) / HESSA_RT_KCAL_PER_MOL)
        .clamp(-TM_HESSA_LLR_CLAMP, TM_HESSA_LLR_CLAMP);
    trail.push(EvidenceTermKind::HessaHelixDeltaG, llr_hessa);
    let mut log_odds = llr_hessa;

    let llr_domain = match helix.domain_context {
        TmHelixDomainContext::None => 0.0,
        TmHelixDomainContext::InsideGlobularPfam => TM_DOMAIN_GLOBULAR_PFAM_LLR,
        TmHelixDomainContext::Inside3dGlobularFold => TM_DOMAIN_GLOBULAR_3D_LLR,
        TmHelixDomainContext::InsidePfamAnd3dGlobular => TM_DOMAIN_GLOBULAR_BOTH_LLR,
    };
    if llr_domain != 0.0 {
        trail.push(EvidenceTermKind::GlobularDomainPrior, llr_domain);
        log_odds += llr_domain;
    }

    // INV-W1-BAYES-CALIB-SCOPE-4 & INV-S1A-BAYES-ADDITIVITY-MONOTONICITY-3:
    // Enforce sub-additive partial-order monotonicity with zero 3D globular double-counting
    // across `(TmHelixDomainContext, Tm3dSlabEvidence)` while preserving
    // `evidence_terms.sum_log_odds() == log_odds`.
    let (slab_kind, llr_slab) = match helix.slab_3d {
        Tm3dSlabEvidence::Unmodeled => (EvidenceTermKind::Membrane3dSlab, 0.0),
        Tm3dSlabEvidence::CorroboratedByBundleSlab => (
            EvidenceTermKind::Membrane3dSlab,
            TM_3D_SLAB_CORROBORATED_LLR,
        ),
        Tm3dSlabEvidence::CorroboratedByAfdbBundleSlab => (
            EvidenceTermKind::AfdbMembrane3dSlab,
            TM_3D_SLAB_CORROBORATED_LLR,
        ),
        Tm3dSlabEvidence::DisprovedSolubleNonSlab => {
            let disproof = match helix.domain_context {
                TmHelixDomainContext::None => TM_3D_SLAB_DISPROVED_LLR,
                TmHelixDomainContext::InsideGlobularPfam => {
                    TM_DOMAIN_GLOBULAR_BOTH_LLR - TM_DOMAIN_GLOBULAR_PFAM_LLR
                }
                TmHelixDomainContext::Inside3dGlobularFold
                | TmHelixDomainContext::InsidePfamAnd3dGlobular => 0.0,
            };
            (EvidenceTermKind::Membrane3dSlab, disproof)
        }
    };
    if llr_slab != 0.0 {
        trail.push(slab_kind, llr_slab);
        log_odds += llr_slab;
    }

    if helix.insertion_context == TmInsertionContext::MultiPassCooperative {
        trail.push(
            EvidenceTermKind::MultiPassCooperative,
            TM_MULTIPASS_COOP_LLR,
        );
        log_odds += TM_MULTIPASS_COOP_LLR;
    }

    let has_uncalibrated_heuristic = trail
        .as_slice()
        .iter()
        .any(|t| t.kind.is_uncalibrated_heuristic());
    let raw_llr = RawLogOdds::new(log_odds);
    let calibrated = calibrate_log_odds(
        BayesianModelFamily::TmHelix,
        raw_llr,
        has_uncalibrated_heuristic,
    );
    let (p_tm, bp_helix_llr) = match calibrated {
        CalibratedPosterior::Calibrated { prob, temperature } => (
            cast_f64_to_f32_prob(prob),
            raw_llr.scale_by_temperature(temperature),
        ),
        CalibratedPosterior::Abstained => (
            cast_f64_to_f32_prob(raw_llr.uncalibrated_probability()),
            log_odds,
        ),
    };
    let tier = classify_decision_tier(calibrated, cost_profile);
    let heuristic_verdict = classify_heuristic_decision_verdict(raw_llr, cost_profile, false);
    (
        TmHelixPosterior {
            p_tm,
            log_odds: cast_f64_to_f32_llr(log_odds),
            calibrated,
            tier,
            heuristic_verdict,
            evidence_terms: trail,
        },
        bp_helix_llr,
        false,
        has_uncalibrated_heuristic,
    )
}

/// Evaluates the closed-form Bayesian posterior $P(\text{TM})$ of a single candidate transmembrane
/// helix from Hessa $\Delta G_{\text{app}}$, globular Pfam/3D domain context, 3D membrane-slab
/// corroboration, and multi-pass cooperative context.
#[must_use]
pub fn fuse_single_tm_helix_posterior(
    helix: TmHelixEvidenceInput,
    cost_profile: DecisionCostProfile,
) -> TmHelixPosterior {
    eval_single_tm_helix_f64(helix, cost_profile).0
}

#[inline]
fn eval_positive_inside_binomial_llr(loop_ev: LoopEvidenceInput) -> f64 {
    if loop_ev.flanking_window_len == 0 {
        return 0.0;
    }
    let win_len = loop_ev.flanking_window_len;
    let k = loop_ev.flanking_kr_count.min(win_len);
    let non_k = win_len - k;
    let raw = f64::from(k) * VON_HEIJNE_KR_LN_POS + f64::from(non_k) * VON_HEIJNE_KR_LN_NON;
    raw.clamp(-VON_HEIJNE_KR_LOOP_LLR_CLAMP, VON_HEIJNE_KR_LOOP_LLR_CLAMP)
}

/// Computes the $C^\infty$-continuous loop-0 SP anchor log-odds across arbitrary $M \ge 0$
/// candidate helices from exact `f64` helix log-odds (`1 - q_i = sigma(-l_tm_i)`).
fn compute_loop0_sp_anchor_llr(sp_prob_clean: f64, helix_log_odds: &[f64]) -> f64 {
    let mut prod_no_tm = 1.0_f64;
    for &l_tm in helix_log_odds {
        prod_no_tm *= sigma_f64(-l_tm);
    }
    let p_mem = (1.0 - prod_no_tm).clamp(0.0, 1.0);
    let p_out_if_mem = sp_prob_clean * (1.0 - LOOP0_SP_ESCAPE_EPS) + (1.0 - sp_prob_clean) * 0.5;
    let p0_prior = (1.0 - p_mem) * sp_prob_clean + p_mem * p_out_if_mem;
    logit_bernoulli_f64(p0_prior)
}

fn run_loop_belief_propagation(
    helix_llrs: &[f64],
    local_llrs: &[f64],
    msg_fwd: &mut [f64],
    msg_bwd: &mut [f64],
) {
    let m = helix_llrs.len();
    msg_fwd[0] = 0.0;
    for k in 0..m {
        msg_fwd[k + 1] = propagate_flip_log_odds(msg_fwd[k] + local_llrs[k], helix_llrs[k]);
    }
    msg_bwd[m] = 0.0;
    for k in (0..m).rev() {
        msg_bwd[k] = propagate_flip_log_odds(msg_bwd[k + 1] + local_llrs[k + 1], helix_llrs[k]);
    }
}

#[derive(Copy, Clone)]
struct LoopBpCalibrationFlags {
    any_corrupted: bool,
    any_uncalibrated: bool,
}

fn write_loop_posteriors(
    input: &TmTopologyFusionInput<'_>,
    helix_llrs: &[f64],
    local_llrs: &mut [f64],
    msg_fwd: &mut [f64],
    msg_bwd: &mut [f64],
    flags: LoopBpCalibrationFlags,
    out_loops: &mut [LoopSidednessPosterior],
) {
    let m = helix_llrs.len();
    let num_loops = m + 1;
    let sp_clean = if input.sp_posterior.is_finite() {
        f64::from(input.sp_posterior).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let loop0_sp_llr = compute_loop0_sp_anchor_llr(sp_clean, helix_llrs);
    let is_type4 = m == 1 && input.tail_anchored_prior == TailAnchoredPrior::TypeIvTailAnchor;
    let force_abstain_calibrated = flags.any_corrupted || flags.any_uncalibrated || is_type4;
    // INV-BAYES-TYPE4-SINGLE-PRIOR: split the single heuristic Type-IV orientation prior
    // symmetrically across the two ends (±0.5 * TYPE_IV_TAIL_ANCHOR_LLR) so tree BP yields exact
    // single-counted orientation log-odds (2.50 nats as q -> 1) and exact 0.0 same-side bias as q -> 0.
    let half_type4_llr = 0.5 * TYPE_IV_TAIL_ANCHOR_LLR;

    for (k, slot) in local_llrs[..num_loops].iter_mut().enumerate() {
        let mut loc = 0.0_f64;
        if k == 0 {
            loc += loop0_sp_llr;
        }
        if is_type4 {
            loc += if k == 0 {
                -half_type4_llr
            } else {
                half_type4_llr
            };
        }
        if m >= 1 {
            let loop_ev = input.loops.get(k).copied().unwrap_or_default();
            loc += eval_positive_inside_binomial_llr(loop_ev);
        }
        *slot = loc;
    }

    run_loop_belief_propagation(helix_llrs, &local_llrs[..num_loops], msg_fwd, msg_bwd);

    for k in 0..num_loops {
        let mut trail = EvidenceTrail::new();
        if m >= 1 && k > 0 {
            trail.push(EvidenceTermKind::ForwardTopologyMessage, msg_fwd[k]);
        }
        if k == 0 {
            trail.push(EvidenceTermKind::SignalPeptideAnchor, loop0_sp_llr);
        }
        if is_type4 {
            let ta_llr = if k == 0 {
                -half_type4_llr
            } else {
                half_type4_llr
            };
            trail.push(EvidenceTermKind::TailAnchoredPrior, ta_llr);
        }
        if m >= 1 {
            let loop_ev = input.loops.get(k).copied().unwrap_or_default();
            let kr_llr = eval_positive_inside_binomial_llr(loop_ev);
            if kr_llr != 0.0 {
                trail.push(EvidenceTermKind::PositiveInsideRule, kr_llr);
            }
        }
        if m >= 1 && k < m {
            trail.push(EvidenceTermKind::BackwardTopologyMessage, msg_bwd[k]);
        }

        let total_llr = msg_fwd[k] + local_llrs[k] + msg_bwd[k];
        let raw_loop = RawLogOdds::new(total_llr);
        let p_lum = cast_f64_to_f32_prob(sigma_f64(total_llr));
        let calibrated =
            CalibratedPosterior::from_precalibrated_log_odds(raw_loop, force_abstain_calibrated);
        let tier = classify_decision_tier(calibrated, input.cost_profile);
        let heuristic_verdict =
            classify_heuristic_decision_verdict(raw_loop, input.cost_profile, flags.any_corrupted);
        out_loops[k] = LoopSidednessPosterior {
            p_lumenal: p_lum,
            log_odds: cast_f64_to_f32_llr(total_llr),
            calibrated,
            tier,
            heuristic_verdict,
            evidence_terms: trail,
        };
    }
}

/// Zero-heap-allocation (for `M <= 64` helices, seamless `Vec` fallback for `M > 64`) closed-form
/// TM helix and loop sidedness Bayesian fusion (`INV-S1A-ZERO-TRUNCATION-4`).
///
/// # Errors
/// Returns [`TmFusionBufferError`] without panicking or truncating if `out_helices.len() < helices.len()`
/// or `out_loops.len() < helices.len() + 1`.
pub fn fuse_tm_helix_and_loop_sidedness_into(
    input: &TmTopologyFusionInput<'_>,
    out_helices: &mut [TmHelixPosterior],
    out_loops: &mut [LoopSidednessPosterior],
) -> Result<(), TmFusionBufferError> {
    let m = input.helices.len();
    let num_loops = m + 1;
    if out_helices.len() < m {
        return Err(TmFusionBufferError::HelicesSliceTooSmall {
            needed: m,
            provided: out_helices.len(),
        });
    }
    if out_loops.len() < num_loops {
        return Err(TmFusionBufferError::LoopsSliceTooSmall {
            needed: num_loops,
            provided: out_loops.len(),
        });
    }

    let mut any_corrupted = !input.sp_posterior.is_finite();
    let mut any_uncalibrated = false;
    if m <= TM_STACK_MAX_HELICES {
        let mut helix_llrs = [0.0_f64; TM_STACK_MAX_HELICES];
        let mut local_llrs = [0.0_f64; TM_STACK_MAX_HELICES + 1];
        let mut msg_fwd = [0.0_f64; TM_STACK_MAX_HELICES + 1];
        let mut msg_bwd = [0.0_f64; TM_STACK_MAX_HELICES + 1];

        for (i, &h) in input.helices.iter().enumerate() {
            let (post, llr, non_fin, uncal) = eval_single_tm_helix_f64(h, input.cost_profile);
            out_helices[i] = post;
            helix_llrs[i] = llr;
            any_corrupted |= non_fin;
            any_uncalibrated |= uncal;
        }
        write_loop_posteriors(
            input,
            &helix_llrs[..m],
            &mut local_llrs[..num_loops],
            &mut msg_fwd[..num_loops],
            &mut msg_bwd[..num_loops],
            LoopBpCalibrationFlags {
                any_corrupted,
                any_uncalibrated,
            },
            &mut out_loops[..num_loops],
        );
    } else {
        let mut helix_llrs = vec![0.0_f64; m];
        let mut local_llrs = vec![0.0_f64; num_loops];
        let mut msg_fwd = vec![0.0_f64; num_loops];
        let mut msg_bwd = vec![0.0_f64; num_loops];

        for (i, &h) in input.helices.iter().enumerate() {
            let (post, llr, non_fin, uncal) = eval_single_tm_helix_f64(h, input.cost_profile);
            out_helices[i] = post;
            helix_llrs[i] = llr;
            any_corrupted |= non_fin;
            any_uncalibrated |= uncal;
        }
        write_loop_posteriors(
            input,
            &helix_llrs,
            &mut local_llrs,
            &mut msg_fwd,
            &mut msg_bwd,
            LoopBpCalibrationFlags {
                any_corrupted,
                any_uncalibrated,
            },
            &mut out_loops[..num_loops],
        );
    }
    Ok(())
}

/// Convenience allocating wrapper around [`fuse_tm_helix_and_loop_sidedness_into`].
#[must_use]
pub fn fuse_tm_helix_and_loop_sidedness(
    input: &TmTopologyFusionInput<'_>,
) -> TmTopologyFusionResult {
    let m = input.helices.len();
    let placeholder_helix = TmHelixPosterior {
        p_tm: 0.0,
        log_odds: 0.0,
        calibrated: CalibratedPosterior::Abstained,
        tier: BayesianDecisionTier::AmbiguousAbstain,
        heuristic_verdict: HeuristicDecisionVerdict::Indeterminate,
        evidence_terms: EvidenceTrail::new(),
    };
    let placeholder_loop = LoopSidednessPosterior {
        p_lumenal: 0.0,
        log_odds: 0.0,
        calibrated: CalibratedPosterior::Abstained,
        tier: BayesianDecisionTier::AmbiguousAbstain,
        heuristic_verdict: HeuristicDecisionVerdict::Indeterminate,
        evidence_terms: EvidenceTrail::new(),
    };
    let mut helices = vec![placeholder_helix; m];
    let mut loops = vec![placeholder_loop; m + 1];
    let _ = fuse_tm_helix_and_loop_sidedness_into(input, &mut helices, &mut loops);
    TmTopologyFusionResult { helices, loops }
}

/// Maximum number of glass-box additive evidence terms serialized per actionable diagnostic
/// (`RM-128` Phase 2B).
pub const MAX_DIAGNOSTIC_EVIDENCE_TERMS: usize = 4;

/// Maximum UTF-8 character budget for [`DiagnosticEvidenceTermDto::detail`].
const MAX_EVIDENCE_DETAIL_CHARS: usize = 96;

/// Closed 1-byte identifier of the 3 active calibrated Bayesian construct-audit model families
/// subject to `INV-AUDIT-BAYESIAN-CALIBRATION-1` (`size_of::<Option<Self>>() == 1`; `HA-12`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BayesianModelFamily {
    SpVsTm1 = 1,
    TmHelix = 2,
    PosteriorGatedSpCys = 3,
}

const _: () = assert!(core::mem::size_of::<BayesianModelFamily>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BayesianModelFamily>>() == 1);

/// Closed 1-byte Option 1 Strict Calibration Honesty Gate verdict (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum CalibrationExposure {
    /// Held-out `ECE_10bin <= 0.08` empirically verified on the exact production predictor;
    /// exposes `posterior_probability: Some(p)`.
    Exposed = 1,
    /// Held-out `ECE_10bin > 0.08`, incomplete/censored ground truth, or non-reproducible composite
    /// regime: strictly emits `posterior_probability: None` while keeping transparent `evidence_terms`.
    Abstained = 2,
}

const _: () = assert!(core::mem::size_of::<CalibrationExposure>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CalibrationExposure>>() == 1);

/// Empirically verified `.rodata` calibration policy for one [`BayesianModelFamily`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ModelCalibrationPolicy {
    pub family: BayesianModelFamily,
    pub temperature: f64,
    pub held_out_ece: f64,
    pub held_out_brier: f64,
    pub exposure: CalibrationExposure,
}

/// Frozen `.rodata` uncalibrated (`T = 1.0`, zero oracle-fitted temperature) calibration policies
/// backed by `2026-11-27-wave3-pr9-rm128-calibration.{json,md}` (`HA-12`).
pub const MODEL_CALIBRATION_POLICIES: [ModelCalibrationPolicy; 3] = [
    ModelCalibrationPolicy {
        family: BayesianModelFamily::SpVsTm1,
        temperature: CALIB_SP_VS_TM1_TEMP,
        held_out_ece: CALIB_SP_VS_TM1_OOF_ECE,
        held_out_brier: CALIB_SP_VS_TM1_OOF_BRIER,
        exposure: CalibrationExposure::Exposed,
    },
    ModelCalibrationPolicy {
        family: BayesianModelFamily::TmHelix,
        temperature: CALIB_TM_HELIX_1D_TEMP,
        held_out_ece: CALIB_TM_HELIX_1D_OOF_ECE,
        held_out_brier: CALIB_TM_HELIX_1D_OOF_BRIER,
        exposure: CalibrationExposure::Exposed,
    },
    ModelCalibrationPolicy {
        family: BayesianModelFamily::PosteriorGatedSpCys,
        temperature: CALIB_SP_CYS_TEMP,
        held_out_ece: CALIB_SP_CYS_OOF_ECE,
        held_out_brier: CALIB_SP_CYS_OOF_BRIER,
        exposure: CalibrationExposure::Exposed,
    },
];

// Compile-time Option 1 Strict Calibration Honesty Gate enforcement (`INV-AUDIT-BAYESIAN-CALIBRATION-1`).
const _: () = {
    let mut i = 0usize;
    while i < MODEL_CALIBRATION_POLICIES.len() {
        let p = MODEL_CALIBRATION_POLICIES[i];
        assert!(p.temperature.is_finite() && p.temperature > 0.0);
        assert!(p.held_out_ece.is_finite() && p.held_out_ece >= 0.0);
        assert!(p.held_out_brier.is_finite() && p.held_out_brier >= 0.0);
        if matches!(p.exposure, CalibrationExposure::Exposed) {
            assert!(p.held_out_ece <= CALIBRATION_ECE_EXPOSURE_CEILING);
        }
        i += 1;
    }
};

impl ModelCalibrationPolicy {
    /// Returns `true` iff this policy satisfies the strict Option 1 calibration gate
    /// (`CalibrationExposure::Exposed`, `held_out_ece <= CALIBRATION_ECE_EXPOSURE_CEILING`,
    /// and finite `temperature > 0.0`; `INV-BAYES-CALIB-SSOT-FAILCLOSED`).
    #[inline]
    #[must_use]
    pub const fn is_calibratable(self) -> bool {
        matches!(self.exposure, CalibrationExposure::Exposed)
            && self.held_out_ece.is_finite()
            && self.held_out_ece <= CALIBRATION_ECE_EXPOSURE_CEILING
            && self.temperature.is_finite()
            && self.temperature > 0.0
    }

    /// Calibrates a binary [`RawLogOdds`] via scalar temperature scaling (`Guo et al., 2017`),
    /// failing closed to [`CalibratedPosterior::Abstained`] when `!self.is_calibratable()`,
    /// `force_abstain == true`, or `!raw.is_finite()`.
    #[inline]
    #[must_use]
    pub fn calibrate(self, raw: RawLogOdds, force_abstain: bool) -> CalibratedPosterior {
        if force_abstain || !raw.is_finite() || !self.is_calibratable() {
            return CalibratedPosterior::Abstained;
        }
        let prob = sigma_f64(raw.scale_by_temperature(self.temperature)).clamp(0.0, 1.0);
        CalibratedPosterior::Calibrated {
            prob,
            temperature: self.temperature,
        }
    }

    /// Calibrates one non-background class margin of a 3-class BG-referenced softmax model
    /// (`SpVsTm1`, `Guo et al., 2017`) at `self.temperature`:
    /// $\tilde{\eta} = \frac{\eta_{\text{target}}}{T} - \operatorname{logaddexp}\!\left(\frac{\eta_{\text{competitor}}}{T}, 0\right)$,
    /// failing closed to [`CalibratedPosterior::Abstained`] when `!self.is_calibratable()`,
    /// `force_abstain == true`, or either logit is non-finite.
    #[inline]
    #[must_use]
    pub fn calibrate_multiclass_binary_margin(
        self,
        target_bg: RawLogOdds,
        competitor_bg: RawLogOdds,
        force_abstain: bool,
    ) -> CalibratedPosterior {
        if force_abstain
            || !target_bg.is_finite()
            || !competitor_bg.is_finite()
            || !self.is_calibratable()
        {
            return CalibratedPosterior::Abstained;
        }
        let inv_t = 1.0 / self.temperature;
        let margin = target_bg.nats() * inv_t - logaddexp_f64(competitor_bg.nats() * inv_t, 0.0);
        CalibratedPosterior::Calibrated {
            prob: sigma_f64(margin).clamp(0.0, 1.0),
            temperature: self.temperature,
        }
    }
}

/// Returns the frozen [`ModelCalibrationPolicy`] for `family`.
#[inline]
#[must_use]
pub const fn model_calibration_policy(family: BayesianModelFamily) -> ModelCalibrationPolicy {
    match family {
        BayesianModelFamily::SpVsTm1 => MODEL_CALIBRATION_POLICIES[0],
        BayesianModelFamily::TmHelix => MODEL_CALIBRATION_POLICIES[1],
        BayesianModelFamily::PosteriorGatedSpCys => MODEL_CALIBRATION_POLICIES[2],
    }
}

/// Calibrates `raw` log-odds through the single frozen [`MODEL_CALIBRATION_POLICIES`] SSOT for
/// `family`, failing closed to [`CalibratedPosterior::Abstained`] on uncalibrated families
/// (`held_out_ece > 0.08` or `CalibrationExposure::Abstained`), non-finite inputs, or
/// `force_abstain` (`INV-BAYES-CALIB-SSOT-FAILCLOSED`).
#[inline]
#[must_use]
pub fn calibrate_log_odds(
    family: BayesianModelFamily,
    raw: RawLogOdds,
    force_abstain: bool,
) -> CalibratedPosterior {
    model_calibration_policy(family).calibrate(raw, force_abstain)
}

/// Compact wire-serialized additive log-odds evidence term explaining a probabilistic diagnostic
/// (`RM-128` Phase 2B; capped at `<= 4` terms per issue across CLI, MCP, Python SDK, and Web UI).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DiagnosticEvidenceTermDto {
    /// Short canonical `snake_case` channel key (e.g. `"signalp_hmm"`, `"hessa_dg_app"`, `"3d_lipid_belt"`).
    pub source: String,
    /// Additive log-odds contribution in nats (temperature-scaled by `1 / T` when `posterior_probability`
    /// is exposed so `sigmoid(sum(delta_log_odds)) == posterior_probability`; raw nats when abstained).
    pub delta_log_odds: f32,
    /// Concise human-readable biophysical rationale (`<= 96` characters).
    pub detail: String,
}

/// Output of temperature-calibrated glass-box evidence projection for an actionable diagnostic.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CalibratedDiagnosticEvidence {
    pub posterior_probability: Option<f32>,
    pub evidence_terms: Vec<DiagnosticEvidenceTermDto>,
}

#[inline]
fn canonical_round_f32(val: f64, scale: f64) -> f32 {
    let rounded = (val * scale).round() / scale;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Bounded calibrated probabilities [0, 1] and log-odds [-40, 40] fit cleanly in f32"
    )]
    let out = rounded as f32;
    if out == 0.0 { 0.0_f32 } else { out }
}

fn truncate_detail_chars(raw: &str) -> String {
    if raw.chars().count() <= MAX_EVIDENCE_DETAIL_CHARS {
        raw.to_owned()
    } else {
        let mut s: String = raw.chars().take(MAX_EVIDENCE_DETAIL_CHARS - 1).collect();
        s.push('…');
        s
    }
}

fn fold_scaled_diagnostic_terms(
    raw_terms: &[(&'static str, f64, String)],
    scale: f64,
    posterior_probability: Option<f32>,
) -> CalibratedDiagnosticEvidence {
    let mut scaled: Vec<(&'static str, f64, &str)> = raw_terms
        .iter()
        .map(|(src, d, det)| (*src, *d * scale, det.as_str()))
        .filter(|(_, d, _)| d.abs() > 1e-6)
        .collect();
    if scaled.is_empty() {
        let (src, d, det) = &raw_terms[0];
        scaled.push((*src, *d * scale, det.as_str()));
    }

    let mut wire_terms: Vec<DiagnosticEvidenceTermDto> =
        Vec::with_capacity(scaled.len().min(MAX_DIAGNOSTIC_EVIDENCE_TERMS));
    if scaled.len() <= MAX_DIAGNOSTIC_EVIDENCE_TERMS {
        for (src, d, det) in scaled {
            wire_terms.push(DiagnosticEvidenceTermDto {
                source: src.to_owned(),
                delta_log_odds: canonical_round_f32(d, 1_000.0),
                detail: truncate_detail_chars(det),
            });
        }
    } else {
        scaled.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(b.0)));
        for &(src, d, det) in scaled.iter().take(MAX_DIAGNOSTIC_EVIDENCE_TERMS - 1) {
            wire_terms.push(DiagnosticEvidenceTermDto {
                source: src.to_owned(),
                delta_log_odds: canonical_round_f32(d, 1_000.0),
                detail: truncate_detail_chars(det),
            });
        }
        let remainder = &scaled[(MAX_DIAGNOSTIC_EVIDENCE_TERMS - 1)..];
        let rem_sum: f64 = remainder.iter().map(|(_, d, _)| *d).sum();
        wire_terms.push(DiagnosticEvidenceTermDto {
            source: "other_evidence".to_owned(),
            delta_log_odds: canonical_round_f32(rem_sum, 1_000.0),
            detail: format!("{} minor terms combined", remainder.len()),
        });
    }

    CalibratedDiagnosticEvidence {
        posterior_probability,
        evidence_terms: wire_terms,
    }
}

fn build_precalibrated_diagnostic_evidence(
    terms: &[(&'static str, f64, String)],
) -> CalibratedDiagnosticEvidence {
    if terms.is_empty() || terms.iter().any(|(_, d, _)| !d.is_finite()) {
        return CalibratedDiagnosticEvidence::default();
    }
    let total_logit: f64 = terms.iter().map(|(_, d, _)| *d).sum();
    let calibrated =
        CalibratedPosterior::from_precalibrated_log_odds(RawLogOdds::new(total_logit), false);
    let Some(p_cal) = calibrated.probability() else {
        return CalibratedDiagnosticEvidence::default();
    };
    fold_scaled_diagnostic_terms(terms, 1.0, Some(canonical_round_f32(p_cal, 10_000.0)))
}

/// Applies the exact 4-step `f64` temperature-calibration and `1..=4` sum-preserving folding
/// pipeline (`INV-AUDIT-BAYESIAN-CALIBRATION-1`, `INV-BAYES-CALIB-SSOT-FAILCLOSED`,
/// `Guo et al., 2017`):
/// 1. Validates finite raw `f64` log-odds contributions summing to `raw_logit`.
/// 2. Routes `RawLogOdds` through [`calibrate_log_odds`] against [`MODEL_CALIBRATION_POLICIES`],
///    dividing every term by `T` iff calibrated (else raw nats & `None`).
/// 3. Folds `> 4` non-zero terms in `f64` (retaining top-3 by `|delta|` + exact `f64` remainder in
///    `"other_evidence"`).
/// 4. Rounds retained `1..=4` terms to 3dp and calibrated probability to 4dp (canonicalizing `-0.0`).
#[must_use]
pub fn build_calibrated_diagnostic_evidence(
    family: BayesianModelFamily,
    raw_terms: &[(&'static str, f64, String)],
    force_abstain: bool,
) -> CalibratedDiagnosticEvidence {
    if raw_terms.is_empty() || raw_terms.iter().any(|(_, d, _)| !d.is_finite()) {
        return CalibratedDiagnosticEvidence::default();
    }
    let raw_logit = RawLogOdds::new(raw_terms.iter().map(|(_, d, _)| *d).sum());
    if !raw_logit.is_finite() {
        return CalibratedDiagnosticEvidence::default();
    }

    let (scale, posterior_probability) = match calibrate_log_odds(family, raw_logit, force_abstain)
    {
        CalibratedPosterior::Calibrated { prob, temperature } => {
            (1.0 / temperature, Some(canonical_round_f32(prob, 10_000.0)))
        }
        CalibratedPosterior::Abstained => (1.0, None),
    };

    fold_scaled_diagnostic_terms(raw_terms, scale, posterior_probability)
}

#[inline]
const fn evidence_kind_wire_source_and_detail(
    kind: EvidenceTermKind,
) -> (&'static str, &'static str) {
    match kind {
        EvidenceTermKind::Prior => ("prior", "Proteome baseline prior"),
        EvidenceTermKind::SignalPHmm => ("signalp_hmm", "SignalP-HMM N-terminal leader log-odds"),
        EvidenceTermKind::HessaHelixDeltaG => ("hessa_dg_app", "Hessa Sec61 insertion ΔG_app"),
        EvidenceTermKind::GlobularDomainPrior => {
            ("globular_domain", "Globular Pfam/3D fold disproof")
        }
        EvidenceTermKind::Membrane3dSlab => {
            ("3d_lipid_belt", "3D membrane-bundle slab / lipid-belt")
        }
        EvidenceTermKind::AfdbMembrane3dSlab => (
            "afdb_3d_lipid_belt",
            "Auxiliary AFDB 3D membrane-bundle slab / lipid-belt",
        ),
        EvidenceTermKind::MultiPassCooperative => (
            "multipass_coop",
            "Multi-pass cooperative insertion stabilization",
        ),
        EvidenceTermKind::PositiveInsideRule => {
            ("positive_inside", "von Heijne K+R positive-inside rule")
        }
        EvidenceTermKind::SignalPeptideAnchor => {
            ("sp_anchor", "N-terminal signal peptide lumenal anchor")
        }
        EvidenceTermKind::TailAnchoredPrior => {
            ("tail_anchor_prior", "Type-IV C-terminal tail-anchor prior")
        }
        EvidenceTermKind::ForwardTopologyMessage => {
            ("bp_forward", "Forward loop-sidedness BP message")
        }
        EvidenceTermKind::BackwardTopologyMessage => {
            ("bp_backward", "Backward loop-sidedness BP message")
        }
        EvidenceTermKind::Pvtopo01V3Crf => (
            PVTOPO01_EVIDENCE_SOURCE,
            "PVTOPO01 v3 calibrated CRF N-terminal marginal",
        ),
        EvidenceTermKind::Pvtopo01V3TmHelix => (
            PVTOPO01_EVIDENCE_SOURCE,
            "PVTOPO01 v3 calibrated CRF α-TM marginal",
        ),
    }
}

#[inline]
fn log_sum_exp2_f64(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    if !m.is_finite() {
        return m;
    }
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Projects a probabilistic [`NTermSpVsTm1Posterior`] (`Predicted` SP only; callers MUST omit for
/// `Curated` or deterministically retracted SPs) into calibrated glass-box evidence.
///
/// * For `PVTOPO01 v3` CRF posteriors (`post.is_pvtopo01_v3()`): treats `sp_bg_log_odds` directly
///   as the already-calibrated (`T = 1.0`) marginal logit without subtracting
///   `logaddexp(tm1_bg_log_odds, 0)`, and emits [`PVTOPO01_EVIDENCE_SOURCE`] (`"pvtopo01_v3"`)
///   provenance (`INV-PVTOPO-NTERM-SSOT`).
/// * For 3-class `SignalP-HMM` posteriors: applies exact Guo et al. (2017) 3-class multiclass
///   temperature scaling (`T = 1.0`, `OOF_ECE = 0.010389`) matching `fuse_n_term_sp_vs_tm1`
///   bit-for-bit (`INV-BAYES-CALIB-SSOT-FAILCLOSED`), negated when `flag_sp_absent == true`.
#[must_use]
pub fn project_sp_vs_tm1_diagnostic_evidence(
    post: &NTermSpVsTm1Posterior,
    flag_sp_absent: bool,
) -> CalibratedDiagnosticEvidence {
    let sign = if flag_sp_absent { -1.0 } else { 1.0 };
    if post.is_pvtopo01_v3() {
        if !post.sp_bg_log_odds.is_finite() {
            return CalibratedDiagnosticEvidence::default();
        }
        let detail = if flag_sp_absent {
            format!("{PVTOPO01_DISPLAY_LABEL} calibrated CRF absence of Sec/SPI leader")
        } else {
            format!("{PVTOPO01_DISPLAY_LABEL} calibrated CRF Sec/SPI marginal")
        };
        let terms = [(
            PVTOPO01_EVIDENCE_SOURCE,
            sign * f64::from(post.sp_bg_log_odds),
            detail,
        )];
        return build_precalibrated_diagnostic_evidence(&terms);
    }
    if !post.sp_bg_log_odds.is_finite() || !post.tm1_bg_log_odds.is_finite() {
        return CalibratedDiagnosticEvidence::default();
    }
    let policy = model_calibration_policy(BayesianModelFamily::SpVsTm1);
    let t = if policy.is_calibratable() {
        policy.temperature
    } else {
        1.0
    };
    let sp_term = sign * f64::from(post.sp_bg_log_odds);
    let tm1_comp_term = sign * (-t * log_sum_exp2_f64(f64::from(post.tm1_bg_log_odds) / t, 0.0));
    let sp_detail = if flag_sp_absent {
        "SignalP-HMM absence of N-terminal leader"
    } else {
        "SignalP-HMM N-terminal leader + cleavage score"
    };
    let tm1_detail = if flag_sp_absent {
        "Competing N-terminal TM1 / cytosolic background odds"
    } else {
        "Competition vs. N-terminal TM1 anchor / cytosolic background"
    };
    let raw_terms = [
        ("signalp_hmm", sp_term, sp_detail.to_owned()),
        ("tm1_competition", tm1_comp_term, tm1_detail.to_owned()),
    ];
    build_calibrated_diagnostic_evidence(BayesianModelFamily::SpVsTm1, &raw_terms, false)
}

/// Projects an [`NtermTopologyEvidence`] carrier into calibrated wire evidence without
/// double-tempering `PVTOPO01 v3` or mislabeling its provenance (`INV-PVTOPO-NTERM-SSOT`).
#[must_use]
pub fn project_nterm_topology_diagnostic_evidence(
    ev: &NtermTopologyEvidence,
    flag_sp_absent: bool,
) -> CalibratedDiagnosticEvidence {
    match ev.source {
        NtermEvidenceSource::SignalpHmm => ev
            .signalp_posterior
            .as_ref()
            .map_or_else(CalibratedDiagnosticEvidence::default, |post| {
                project_sp_vs_tm1_diagnostic_evidence(post, flag_sp_absent)
            }),
        NtermEvidenceSource::Pvtopo01V3 => {
            let Some(p_sp) = ev.sp_posterior.probability() else {
                return CalibratedDiagnosticEvidence::default();
            };
            let sign = if flag_sp_absent { -1.0 } else { 1.0 };
            let detail = if flag_sp_absent {
                format!("{PVTOPO01_DISPLAY_LABEL} calibrated CRF absence of Sec/SPI leader")
            } else {
                format!("{PVTOPO01_DISPLAY_LABEL} calibrated CRF Sec/SPI marginal")
            };
            let terms = [(
                PVTOPO01_EVIDENCE_SOURCE,
                sign * logit_bernoulli_f64(p_sp),
                detail,
            )];
            build_precalibrated_diagnostic_evidence(&terms)
        }
    }
}

/// Projects a retained [`TmHelixPosterior`] into glass-box diagnostic evidence
/// (`INV-W1-BAYES-CALIB-SCOPE-4`, `INV-W1-PVTOPO-TM-AUTHORITY-3`).
///
/// * Pure `PVTOPO01 v3` CRF α-TM posteriors (`Pvtopo01V3TmHelix` with zero uncalibrated heuristic
///   terms and `CalibratedPosterior::Calibrated`) emit `posterior_probability: Some(p_crf)` under
///   source `"pvtopo01_v3"`.
/// * Pure 1D Hessa `TmHelix` posteriors (`T = 1.0`, `OOF_ECE = 0.059407`) emit
///   `posterior_probability: Some(p)` strictly when zero uncalibrated heuristic terms are active.
/// * Any helix incorporating an uncalibrated heuristic term (`Membrane3dSlab`, `AfdbMembrane3dSlab`,
///   `GlobularDomainPrior`, `MultiPassCooperative`, `TailAnchoredPrior`), non-finite `p_tm`/`log_odds`,
///   or `CalibratedPosterior::Abstained` strictly emits `posterior_probability: None` while surfacing
///   all `1..=4` transparent `evidence_terms`.
#[must_use]
pub fn project_tm_helix_diagnostic_evidence(
    post: &TmHelixPosterior,
) -> CalibratedDiagnosticEvidence {
    let slice = post.evidence_terms.as_slice();
    if slice.is_empty() || !post.p_tm.is_finite() || !post.log_odds.is_finite() {
        return CalibratedDiagnosticEvidence::default();
    }
    let has_uncalibrated_heuristic = slice.iter().any(|t| t.kind.is_uncalibrated_heuristic());
    let force_abstain = has_uncalibrated_heuristic
        || !matches!(post.calibrated, CalibratedPosterior::Calibrated { .. });
    let raw_terms: Vec<(&'static str, f64, String)> = slice
        .iter()
        .map(|t| {
            let (src, det) = evidence_kind_wire_source_and_detail(t.kind);
            (src, f64::from(t.log_odds_delta), det.to_owned())
        })
        .collect();
    if post.is_pvtopo01_v3() {
        if force_abstain {
            if raw_terms.iter().any(|(_, d, _)| !d.is_finite()) {
                return CalibratedDiagnosticEvidence::default();
            }
            fold_scaled_diagnostic_terms(&raw_terms, 1.0, None)
        } else {
            build_precalibrated_diagnostic_evidence(&raw_terms)
        }
    } else {
        build_calibrated_diagnostic_evidence(
            BayesianModelFamily::TmHelix,
            &raw_terms,
            force_abstain,
        )
    }
}

/// Projects an active-band N-terminal SP-Cys cleavage probability (`0.0 < p_cleaved < 0.50`) onto
/// the flagged `ODD_CYSTEINE_COUNT_SECRETED` event (`P(retained) = 1 - p_cleaved > 0.50`).
#[must_use]
pub fn project_sp_cys_retained_diagnostic_evidence(
    sp_post: &NTermSpVsTm1Posterior,
    p_cleaved: f32,
    cys_pos1: u16,
) -> CalibratedDiagnosticEvidence {
    let is_pvtopo = sp_post.is_pvtopo01_v3();
    if !p_cleaved.is_finite()
        || p_cleaved <= 0.0
        || p_cleaved >= CHOW_LOW_COST_INFO_POSITIVE_MIN
        || !sp_post.sp_bg_log_odds.is_finite()
        || (!is_pvtopo && !sp_post.tm1_bg_log_odds.is_finite())
    {
        return CalibratedDiagnosticEvidence::default();
    }
    let total_retained_logit = -logit_bernoulli_f64(f64::from(p_cleaved));
    let (leader_source, leader_detail, sp_vs_non_sp) = if is_pvtopo {
        (
            PVTOPO01_EVIDENCE_SOURCE,
            "Leader non-cleavage odds vs. PVTOPO01 v3 CRF",
            f64::from(sp_post.sp_bg_log_odds),
        )
    } else {
        let policy = model_calibration_policy(BayesianModelFamily::SpVsTm1);
        let inv_t = if policy.is_calibratable() {
            1.0 / policy.temperature
        } else {
            1.0
        };
        let sp_cal_margin = f64::from(sp_post.sp_bg_log_odds) * inv_t
            - log_sum_exp2_f64(f64::from(sp_post.tm1_bg_log_odds) * inv_t, 0.0);
        (
            "sp_vs_tm1_leader",
            "Leader non-cleavage odds vs. SignalP-HMM/TM1",
            sp_cal_margin,
        )
    };
    let leader_term = -sp_vs_non_sp;
    let cdf_term = total_retained_logit - leader_term;
    let raw_terms = [
        (leader_source, leader_term, leader_detail.to_owned()),
        (
            "sp_cleavage_cdf",
            cdf_term,
            format!("Cys{cys_pos1} retention odds relative to SPase-I cleavage CDF"),
        ),
    ];
    build_calibrated_diagnostic_evidence(
        BayesianModelFamily::PosteriorGatedSpCys,
        &raw_terms,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hmm_with(p_sp: f32, p_tm1: f32, map_c: Option<u16>) -> SignalPeptideHmmPosterior {
        SignalPeptideHmmPosterior {
            p_sp,
            p_tm1_anchor: p_tm1,
            map_cleavage_pos: map_c,
            cleavage_cdf_prefix: [0.0; 65],
        }
    }

    #[test]
    fn chow_decision_tiers_respect_both_cost_profiles_and_fail_safe_non_finite() {
        let cal = |p: f64, force_abstain: bool| {
            CalibratedPosterior::from_precalibrated_prob(p, force_abstain)
        };
        for profile in [
            DecisionCostProfile::HighFpCostWarningOrCrop,
            DecisionCostProfile::LowCostInfoHint,
        ] {
            assert_eq!(
                classify_decision_tier(cal(0.20, false), profile),
                BayesianDecisionTier::ConfidentNegative
            );
            assert_eq!(
                classify_decision_tier(cal(0.21, false), profile),
                BayesianDecisionTier::AmbiguousAbstain
            );
            assert_eq!(
                classify_decision_tier(cal(f64::NAN, false), profile),
                BayesianDecisionTier::AmbiguousAbstain
            );
            assert_eq!(
                classify_decision_tier(cal(f64::INFINITY, false), profile),
                BayesianDecisionTier::AmbiguousAbstain
            );
            assert_eq!(
                classify_decision_tier(cal(0.99, true), profile),
                BayesianDecisionTier::AmbiguousAbstain
            );
            assert_eq!(
                classify_decision_tier(CalibratedPosterior::Abstained, profile),
                BayesianDecisionTier::AmbiguousAbstain
            );
        }
        assert_eq!(
            classify_decision_tier(
                cal(0.50, false),
                DecisionCostProfile::HighFpCostWarningOrCrop
            ),
            BayesianDecisionTier::AmbiguousAbstain
        );
        assert_eq!(
            classify_decision_tier(
                cal(0.80, false),
                DecisionCostProfile::HighFpCostWarningOrCrop
            ),
            BayesianDecisionTier::ConfidentPositive
        );
        assert_eq!(
            classify_decision_tier(cal(0.50, false), DecisionCostProfile::LowCostInfoHint),
            BayesianDecisionTier::ConfidentPositive
        );
    }

    #[test]
    fn fuse_n_term_sp_vs_tm1_additivity_monotonicity_and_nan_safety() {
        // 1. Exact log-odds additivity & simplex sum == 1.0 (pure SignalP-HMM simplex; INV-WD-BAYES-4)
        let post = fuse_n_term_sp_vs_tm1(NTermSpVsTm1Input {
            hmm: hmm_with(0.75, 0.15, Some(22)),
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert!((post.sp_evidence_terms.sum_log_odds() - post.sp_bg_log_odds).abs() <= 1e-5);
        assert!((post.tm1_evidence_terms.sum_log_odds() - post.tm1_bg_log_odds).abs() <= 1e-5);
        assert!((post.p_sp + post.p_tm1_anchor + post.p_cytosolic - 1.0).abs() <= 1e-5);
        assert_eq!(post.sp_evidence_terms.len(), 1);
        assert_eq!(post.tm1_evidence_terms.len(), 1);
        assert_eq!(post.map_cleavage_pos, Some(22));

        // 2. Monotonicity in SignalP-HMM p_tm1_anchor (higher p_tm1 => higher fused p_tm1_anchor)
        let mut prev_tm1 = 0.0_f32;
        for p_tm1 in [0.02_f32, 0.10, 0.25, 0.50, 0.75, 0.90] {
            let r = fuse_n_term_sp_vs_tm1(NTermSpVsTm1Input {
                hmm: hmm_with(0.05, p_tm1, Some(20)),
                cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
            });
            assert!(r.p_tm1_anchor >= prev_tm1 - 1e-6);
            prev_tm1 = r.p_tm1_anchor;
        }

        // 3. Non-finite HMM simplex & out-of-simplex fail-safe under BOTH cost profiles
        for profile in [
            DecisionCostProfile::HighFpCostWarningOrCrop,
            DecisionCostProfile::LowCostInfoHint,
        ] {
            let nan_res = fuse_n_term_sp_vs_tm1(NTermSpVsTm1Input {
                hmm: hmm_with(f32::NAN, f32::INFINITY, None),
                cost_profile: profile,
            });
            assert_eq!(nan_res.sp_tier, BayesianDecisionTier::AmbiguousAbstain);
            assert_eq!(nan_res.tm1_tier, BayesianDecisionTier::AmbiguousAbstain);
            assert!((nan_res.p_sp - 1.0 / 3.0).abs() <= 1e-5);
            assert!((nan_res.p_tm1_anchor - 1.0 / 3.0).abs() <= 1e-5);
            assert!((nan_res.p_cytosolic - 1.0 / 3.0).abs() <= 1e-5);
        }

        let oos = fuse_n_term_sp_vs_tm1(NTermSpVsTm1Input {
            hmm: hmm_with(0.8, 0.8, None),
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert!((oos.p_sp + oos.p_tm1_anchor + oos.p_cytosolic - 1.0).abs() <= 1e-5);
        assert!((oos.p_sp - oos.p_tm1_anchor).abs() <= 1e-5);
    }

    #[test]
    fn tm_helix_suppresses_buried_globular_helix_with_honest_calibration_abstention() {
        // Under uncalibrated T = 1.0 (`INV-W1-BAYES-CALIB-SCOPE-4`):
        // Heuristic domain/3D terms strictly abstain calibration (`calibrated == Abstained`,
        // `tier == AmbiguousAbstain`, wire `posterior_probability: None`) while driving
        // operational suppression cleanly via `heuristic_verdict`.
        let buried_fg_internal = fuse_single_tm_helix_posterior(
            TmHelixEvidenceInput {
                hessa_dg_kcal: 0.48,
                domain_context: TmHelixDomainContext::InsideGlobularPfam,
                slab_3d: Tm3dSlabEvidence::Unmodeled,
                insertion_context: TmInsertionContext::Standalone,
            },
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        assert!(
            buried_fg_internal.p_tm <= 0.20,
            "Marginal +0.48 kcal/mol helix inside globular Pfam must be suppressed: p_tm={}",
            buried_fg_internal.p_tm
        );
        assert_eq!(
            buried_fg_internal.calibrated,
            CalibratedPosterior::Abstained
        );
        assert_eq!(
            buried_fg_internal.tier,
            BayesianDecisionTier::AmbiguousAbstain
        );
        assert_eq!(
            buried_fg_internal.heuristic_verdict,
            HeuristicDecisionVerdict::Unlikely
        );
        assert!(
            (buried_fg_internal.evidence_terms.sum_log_odds() - buried_fg_internal.log_odds).abs()
                <= 1e-5
        );

        let weak_pfam_only = fuse_single_tm_helix_posterior(
            TmHelixEvidenceInput {
                hessa_dg_kcal: -1.0,
                domain_context: TmHelixDomainContext::InsideGlobularPfam,
                slab_3d: Tm3dSlabEvidence::Unmodeled,
                insertion_context: TmInsertionContext::Standalone,
            },
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        assert_eq!(weak_pfam_only.calibrated, CalibratedPosterior::Abstained);
        assert_eq!(weak_pfam_only.tier, BayesianDecisionTier::AmbiguousAbstain);
        assert_eq!(
            weak_pfam_only.heuristic_verdict,
            HeuristicDecisionVerdict::Indeterminate
        );
        let weak_3d_buried = fuse_single_tm_helix_posterior(
            TmHelixEvidenceInput {
                hessa_dg_kcal: -1.0,
                domain_context: TmHelixDomainContext::InsidePfamAnd3dGlobular,
                slab_3d: Tm3dSlabEvidence::Unmodeled,
                insertion_context: TmInsertionContext::Standalone,
            },
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        assert!(weak_3d_buried.p_tm <= 0.20);
        assert_eq!(weak_3d_buried.calibrated, CalibratedPosterior::Abstained);
        assert_eq!(weak_3d_buried.tier, BayesianDecisionTier::AmbiguousAbstain);
        assert_eq!(
            weak_3d_buried.heuristic_verdict,
            HeuristicDecisionVerdict::Unlikely
        );

        let refuted_topo = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
            helices: &[TmHelixEvidenceInput {
                hessa_dg_kcal: 2.0,
                domain_context: TmHelixDomainContext::InsidePfamAnd3dGlobular,
                slab_3d: Tm3dSlabEvidence::DisprovedSolubleNonSlab,
                insertion_context: TmInsertionContext::Standalone,
            }],
            loops: &[
                LoopEvidenceInput {
                    flanking_kr_count: 0,
                    flanking_window_len: 0,
                },
                LoopEvidenceInput {
                    flanking_kr_count: 0,
                    flanking_window_len: 0,
                },
            ],
            sp_posterior: 0.01,
            tail_anchored_prior: TailAnchoredPrior::None,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert_eq!(
            refuted_topo.loops[0].calibrated,
            CalibratedPosterior::Abstained
        );
        assert_eq!(
            refuted_topo.loops[0].tier,
            BayesianDecisionTier::AmbiguousAbstain
        );
        assert_eq!(
            refuted_topo.loops[0].heuristic_verdict,
            HeuristicDecisionVerdict::Unlikely
        );
    }

    fn sample_gpcr_loops() -> [LoopEvidenceInput; 8] {
        [
            LoopEvidenceInput {
                flanking_kr_count: 1,
                flanking_window_len: 20,
            },
            LoopEvidenceInput {
                flanking_kr_count: 5,
                flanking_window_len: 15,
            },
            LoopEvidenceInput {
                flanking_kr_count: 0,
                flanking_window_len: 15,
            },
            LoopEvidenceInput {
                flanking_kr_count: 6,
                flanking_window_len: 18,
            },
            LoopEvidenceInput {
                flanking_kr_count: 1,
                flanking_window_len: 20,
            },
            LoopEvidenceInput {
                flanking_kr_count: 7,
                flanking_window_len: 20,
            },
            LoopEvidenceInput {
                flanking_kr_count: 1,
                flanking_window_len: 15,
            },
            LoopEvidenceInput {
                flanking_kr_count: 0,
                flanking_window_len: 0,
            },
        ]
    }

    #[test]
    fn tm_topology_propagates_borderline_gpcr_tm7_abstention_vs_confident_ctail() {
        let strong_tm = TmHelixEvidenceInput {
            hessa_dg_kcal: -2.5,
            domain_context: TmHelixDomainContext::None,
            slab_3d: Tm3dSlabEvidence::Unmodeled,
            insertion_context: TmInsertionContext::MultiPassCooperative,
        };
        let borderline_tm7 = TmHelixEvidenceInput {
            hessa_dg_kcal: 0.0,
            domain_context: TmHelixDomainContext::None,
            slab_3d: Tm3dSlabEvidence::Unmodeled,
            insertion_context: TmInsertionContext::Standalone,
        };
        let gpcr_loops = sample_gpcr_loops();

        let gpcr_borderline = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
            helices: &[
                strong_tm,
                strong_tm,
                strong_tm,
                strong_tm,
                strong_tm,
                strong_tm,
                borderline_tm7,
            ],
            loops: &gpcr_loops,
            sp_posterior: 0.0,
            tail_anchored_prior: TailAnchoredPrior::None,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert_eq!(
            gpcr_borderline.loops[0].calibrated,
            CalibratedPosterior::Abstained
        );
        assert_eq!(
            gpcr_borderline.loops[0].tier,
            BayesianDecisionTier::AmbiguousAbstain
        );
        assert_eq!(
            gpcr_borderline.loops[0].heuristic_verdict,
            HeuristicDecisionVerdict::Likely
        );
        assert_eq!(
            gpcr_borderline.loops[6].heuristic_verdict,
            HeuristicDecisionVerdict::Likely
        );
        assert_eq!(
            gpcr_borderline.loops[7].heuristic_verdict,
            HeuristicDecisionVerdict::Indeterminate
        );
        assert!(
            gpcr_borderline.loops[7].p_lumenal > 0.20 && gpcr_borderline.loops[7].p_lumenal < 0.80
        );
        for (k, lp) in gpcr_borderline.loops.iter().enumerate() {
            assert!(
                (lp.evidence_terms.sum_log_odds() - lp.log_odds).abs() <= 1e-4,
                "Loop {k} additivity mismatch"
            );
        }

        let gpcr_confident = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
            helices: &[strong_tm; 7],
            loops: &gpcr_loops,
            sp_posterior: 0.0,
            tail_anchored_prior: TailAnchoredPrior::None,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert_eq!(
            gpcr_confident.loops[7].calibrated,
            CalibratedPosterior::Abstained
        );
        assert_eq!(
            gpcr_confident.loops[7].tier,
            BayesianDecisionTier::AmbiguousAbstain
        );
        assert_eq!(
            gpcr_confident.loops[7].heuristic_verdict,
            HeuristicDecisionVerdict::Unlikely
        );
    }

    #[test]
    fn tm_topology_handles_zero_helices_type4_and_large_m_without_truncation() {
        let m0 = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
            helices: &[],
            loops: &[],
            sp_posterior: 0.94,
            tail_anchored_prior: TailAnchoredPrior::TypeIvTailAnchor,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert_eq!(m0.loops.len(), 1);
        assert!((m0.loops[0].p_lumenal - 0.94).abs() <= 1e-4);
        assert_eq!(m0.loops[0].tier, BayesianDecisionTier::ConfidentPositive);
        assert_eq!(
            m0.loops[0].heuristic_verdict,
            HeuristicDecisionVerdict::Likely
        );

        let tm1 = TmHelixEvidenceInput {
            hessa_dg_kcal: -3.0,
            domain_context: TmHelixDomainContext::None,
            slab_3d: Tm3dSlabEvidence::Unmodeled,
            insertion_context: TmInsertionContext::Standalone,
        };
        let t4 = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
            helices: &[tm1],
            loops: &[],
            sp_posterior: 0.0,
            tail_anchored_prior: TailAnchoredPrior::TypeIvTailAnchor,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert_eq!(t4.loops[0].calibrated, CalibratedPosterior::Abstained);
        assert_eq!(t4.loops[0].tier, BayesianDecisionTier::AmbiguousAbstain);
        assert_eq!(
            t4.loops[0].heuristic_verdict,
            HeuristicDecisionVerdict::Unlikely
        );
        assert_eq!(
            t4.loops[1].heuristic_verdict,
            HeuristicDecisionVerdict::Likely
        );

        let ultra_tm = TmHelixEvidenceInput {
            hessa_dg_kcal: -10.0,
            domain_context: TmHelixDomainContext::None,
            slab_3d: Tm3dSlabEvidence::CorroboratedByBundleSlab,
            insertion_context: TmInsertionContext::MultiPassCooperative,
        };
        let helices70 = vec![ultra_tm; 70];
        let loops71 = vec![LoopEvidenceInput::default(); 71];
        let res70 = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
            helices: &helices70,
            loops: &loops71,
            sp_posterior: 0.99,
            tail_anchored_prior: TailAnchoredPrior::None,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert_eq!(res70.helices.len(), 70);
        assert_eq!(res70.loops.len(), 71);
        for (k, lp) in res70.loops.iter().enumerate() {
            assert!(lp.p_lumenal.is_finite() && lp.log_odds.is_finite());
            assert!((lp.evidence_terms.sum_log_odds() - lp.log_odds).abs() <= 1e-4);
            assert_eq!(lp.calibrated, CalibratedPosterior::Abstained);
            assert_eq!(lp.tier, BayesianDecisionTier::AmbiguousAbstain);
            let expected = if k % 2 == 0 {
                HeuristicDecisionVerdict::Likely
            } else {
                HeuristicDecisionVerdict::Unlikely
            };
            assert_eq!(lp.heuristic_verdict, expected);
        }
    }

    #[test]
    fn tm_topology_fails_closed_on_undersized_buffers_and_non_finite_inputs() {
        let tm1 = TmHelixEvidenceInput {
            hessa_dg_kcal: -3.0,
            domain_context: TmHelixDomainContext::None,
            slab_3d: Tm3dSlabEvidence::Unmodeled,
            insertion_context: TmInsertionContext::Standalone,
        };
        let ph_h =
            fuse_single_tm_helix_posterior(tm1, DecisionCostProfile::HighFpCostWarningOrCrop);
        let ph_l = LoopSidednessPosterior {
            p_lumenal: 0.5,
            log_odds: 0.0,
            calibrated: CalibratedPosterior::Abstained,
            tier: BayesianDecisionTier::AmbiguousAbstain,
            heuristic_verdict: HeuristicDecisionVerdict::Indeterminate,
            evidence_terms: EvidenceTrail::new(),
        };
        let inp1 = TmTopologyFusionInput {
            helices: &[tm1],
            loops: &[],
            sp_posterior: 0.5,
            tail_anchored_prior: TailAnchoredPrior::None,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        };
        let mut small_h = [];
        let mut small_l = [ph_l; 1];
        assert_eq!(
            fuse_tm_helix_and_loop_sidedness_into(&inp1, &mut small_h, &mut small_l),
            Err(TmFusionBufferError::HelicesSliceTooSmall {
                needed: 1,
                provided: 0
            })
        );
        let mut ok_h = [ph_h; 1];
        assert_eq!(
            fuse_tm_helix_and_loop_sidedness_into(&inp1, &mut ok_h, &mut small_l),
            Err(TmFusionBufferError::LoopsSliceTooSmall {
                needed: 2,
                provided: 1
            })
        );

        for profile in [
            DecisionCostProfile::HighFpCostWarningOrCrop,
            DecisionCostProfile::LowCostInfoHint,
        ] {
            let nan_h = TmHelixEvidenceInput {
                hessa_dg_kcal: f32::NAN,
                domain_context: TmHelixDomainContext::None,
                slab_3d: Tm3dSlabEvidence::Unmodeled,
                insertion_context: TmInsertionContext::MultiPassCooperative,
            };
            assert_eq!(
                fuse_single_tm_helix_posterior(nan_h, profile).tier,
                BayesianDecisionTier::AmbiguousAbstain
            );
            let topo_nan_h = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
                helices: &[nan_h],
                loops: &[],
                sp_posterior: 0.99,
                tail_anchored_prior: TailAnchoredPrior::None,
                cost_profile: profile,
            });
            assert!(
                topo_nan_h
                    .loops
                    .iter()
                    .all(|l| l.tier == BayesianDecisionTier::AmbiguousAbstain)
            );
            let topo_nan_sp = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
                helices: &[tm1],
                loops: &[],
                sp_posterior: f32::NAN,
                tail_anchored_prior: TailAnchoredPrior::None,
                cost_profile: profile,
            });
            assert!(
                topo_nan_sp
                    .loops
                    .iter()
                    .all(|l| l.tier == BayesianDecisionTier::AmbiguousAbstain)
            );
        }
    }

    #[test]
    fn evidence_trail_rejects_oversized_wire_len_and_bounds_slice_access() {
        let mut trail = EvidenceTrail::new();
        trail.push(EvidenceTermKind::Prior, -2.0);
        let json = serde_json::to_string(&trail).expect("serialize EvidenceTrail");
        let rt: EvidenceTrail = serde_json::from_str(&json).expect("deserialize valid trail");
        assert_eq!(rt, trail);

        let bad_json = json.replace("\"len\":1", "\"len\":255");
        assert!(
            serde_json::from_str::<EvidenceTrail>(&bad_json).is_err(),
            "deserializing len > MAX_EVIDENCE_TERMS must fail cleanly"
        );

        // Defense-in-depth: even if mutated in-crate past capacity, len()/as_slice()/sum_log_odds() never panic
        let corrupt = EvidenceTrail {
            terms: trail.terms,
            len: 255,
        };
        assert_eq!(corrupt.len(), MAX_EVIDENCE_TERMS);
        assert_eq!(corrupt.as_slice().len(), MAX_EVIDENCE_TERMS);
        assert!((corrupt.sum_log_odds() - (-2.0)).abs() <= 1e-6);
    }

    #[test]
    fn calibration_policies_enforce_option1_ece_gate_and_temperature_rank_invariance() {
        for policy in MODEL_CALIBRATION_POLICIES {
            assert!((policy.temperature - 1.0).abs() <= 1e-12);
            assert_eq!(policy.exposure, CalibrationExposure::Exposed);
            assert!(policy.held_out_ece <= CALIBRATION_ECE_EXPOSURE_CEILING);
        }
        assert_eq!(
            model_calibration_policy(BayesianModelFamily::SpVsTm1).exposure,
            CalibrationExposure::Exposed
        );
        assert_eq!(
            model_calibration_policy(BayesianModelFamily::TmHelix).exposure,
            CalibrationExposure::Exposed
        );
        assert_eq!(
            model_calibration_policy(BayesianModelFamily::PosteriorGatedSpCys).exposure,
            CalibrationExposure::Exposed
        );

        let mut prev_p = 0.0_f32;
        for raw_logit in [-6.0_f64, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0] {
            let ev = build_calibrated_diagnostic_evidence(
                BayesianModelFamily::TmHelix,
                &[("hessa_dg_app", raw_logit, "Hessa dG".to_owned())],
                false,
            );
            let p = ev.posterior_probability.expect("1D TmHelix exposed");
            assert!(p.is_finite() && (0.0..=1.0).contains(&p));
            assert!(p >= prev_p);
            prev_p = p;
        }
    }

    #[test]
    fn calibrated_evidence_folds_over_four_terms_conserving_sum_and_fails_closed_on_nan() {
        let raw_terms = [
            ("t1", 3.0_f64, "Primary term".to_owned()),
            ("t2", -1.5_f64, "Secondary term".to_owned()),
            ("t3", 0.8_f64, "Tertiary term".to_owned()),
            ("t4", 0.25_f64, "Fourth term".to_owned()),
            ("t5", -0.10_f64, "Fifth term".to_owned()),
            ("t6", 0.05_f64, "Sixth term".to_owned()),
        ];
        let raw_sum: f64 = raw_terms.iter().map(|(_, d, _)| *d).sum();
        let ev =
            build_calibrated_diagnostic_evidence(BayesianModelFamily::SpVsTm1, &raw_terms, false);
        assert_eq!(ev.evidence_terms.len(), MAX_DIAGNOSTIC_EVIDENCE_TERMS);
        assert_eq!(ev.evidence_terms[3].source, "other_evidence");
        assert!(ev.evidence_terms[3].detail.contains("3 minor terms"));

        let t = model_calibration_policy(BayesianModelFamily::SpVsTm1).temperature;
        let scaled_sum: f64 = ev
            .evidence_terms
            .iter()
            .map(|x| f64::from(x.delta_log_odds))
            .sum();
        assert!(
            (scaled_sum - (raw_sum / t)).abs() <= 1e-3,
            "Scaled term sum {scaled_sum} drifted from raw_sum/T {}",
            raw_sum / t
        );

        let p = ev.posterior_probability.expect("SpVsTm1 exposed");
        let p_expected = 1.0 / (1.0 + (-(raw_sum / t)).exp());
        assert!((f64::from(p) - p_expected).abs() <= 1e-3);

        let bad = build_calibrated_diagnostic_evidence(
            BayesianModelFamily::SpVsTm1,
            &[("t1", f64::NAN, "bad".to_owned())],
            false,
        );
        assert!(bad.posterior_probability.is_none());
        assert!(bad.evidence_terms.is_empty());
    }

    #[test]
    fn five_family_projection_helpers_enforce_exposure_abstention_and_sign_orientation() {
        let sp_post = fuse_n_term_sp_vs_tm1(NTermSpVsTm1Input {
            hmm: hmm_with(0.92, 0.03, Some(22)),
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        let sp_present = project_sp_vs_tm1_diagnostic_evidence(&sp_post, false);
        assert!(sp_present.posterior_probability.is_some_and(|p| p > 0.80));
        assert_eq!(sp_present.evidence_terms.len(), 2);

        let no_sp_post = fuse_n_term_sp_vs_tm1(NTermSpVsTm1Input {
            hmm: hmm_with(0.02, 0.05, None),
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        let sp_absent = project_sp_vs_tm1_diagnostic_evidence(&no_sp_post, true);
        assert!(sp_absent.posterior_probability.is_some_and(|p| p > 0.80));
        assert_eq!(sp_absent.evidence_terms.len(), 2);

        let tm_1d = fuse_single_tm_helix_posterior(
            TmHelixEvidenceInput {
                hessa_dg_kcal: -3.0,
                domain_context: TmHelixDomainContext::None,
                slab_3d: Tm3dSlabEvidence::Unmodeled,
                insertion_context: TmInsertionContext::Standalone,
            },
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        let tm_1d_ev = project_tm_helix_diagnostic_evidence(&tm_1d);
        assert!(tm_1d_ev.posterior_probability.is_some_and(|p| p > 0.70));
        assert!(!tm_1d_ev.evidence_terms.is_empty());

        let tm_3d = fuse_single_tm_helix_posterior(
            TmHelixEvidenceInput {
                hessa_dg_kcal: -3.0,
                domain_context: TmHelixDomainContext::None,
                slab_3d: Tm3dSlabEvidence::CorroboratedByBundleSlab,
                insertion_context: TmInsertionContext::MultiPassCooperative,
            },
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        let tm_3d_ev = project_tm_helix_diagnostic_evidence(&tm_3d);
        assert!(tm_3d_ev.posterior_probability.is_none());
        assert!((1..=MAX_DIAGNOSTIC_EVIDENCE_TERMS).contains(&tm_3d_ev.evidence_terms.len()));

        let sp_cys = project_sp_cys_retained_diagnostic_evidence(&sp_post, 0.25, 19);
        let p_ret = sp_cys.posterior_probability.expect("SP-Cys exposed");
        assert!(
            (p_ret - 0.75).abs() <= 1e-3,
            "Expected P(retained)=0.75, got {p_ret}"
        );
        assert_eq!(sp_cys.evidence_terms.len(), 2);

        assert!(
            project_sp_cys_retained_diagnostic_evidence(&sp_post, 0.0, 19)
                .posterior_probability
                .is_none()
        );
        assert!(
            project_sp_cys_retained_diagnostic_evidence(&sp_post, 0.55, 19)
                .posterior_probability
                .is_none()
        );
    }

    #[test]
    fn type4_tail_anchor_prior_is_single_counted_symmetric_and_cancels_when_q_zero() {
        // 1. Strong TM helix (q -> 1) with neutral flanks: P(N_lum) ≈ sigma(-2.50) = 0.0759,
        //    NOT sigma(-5.00) = 0.0067 (double-counted bug).
        let strong_tm = TmHelixEvidenceInput {
            hessa_dg_kcal: -8.0,
            domain_context: TmHelixDomainContext::None,
            slab_3d: Tm3dSlabEvidence::Unmodeled,
            insertion_context: TmInsertionContext::Standalone,
        };
        let neutral = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
            helices: &[strong_tm],
            loops: &[LoopEvidenceInput::default(), LoopEvidenceInput::default()],
            sp_posterior: 0.0,
            tail_anchored_prior: TailAnchoredPrior::TypeIvTailAnchor,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        let expected_p0 = sigma_f64(-TYPE_IV_TAIL_ANCHOR_LLR);
        assert!(
            (f64::from(neutral.loops[0].p_lumenal) - expected_p0).abs() <= 0.002,
            "Expected single-counted P(N_lum) ≈ {expected_p0:.4}, got {}",
            neutral.loops[0].p_lumenal
        );
        assert!(
            (f64::from(neutral.loops[1].p_lumenal) - (1.0 - expected_p0)).abs() <= 0.002,
            "Expected symmetric P(C_lum) ≈ {:.4}, got {}",
            1.0 - expected_p0,
            neutral.loops[1].p_lumenal
        );
        for lp in &neutral.loops {
            assert!((lp.evidence_terms.sum_log_odds() - lp.log_odds).abs() <= 1e-4);
        }

        // 2. Conflicting strong von Heijne K+R flanks (N=0/15, C=5/15) must overcome the single
        //    -2.50 nat Type-IV prior to yield P(N_lum) > 0.70 (previously flipped to 0.2245!).
        let tm3 = TmHelixEvidenceInput {
            hessa_dg_kcal: -3.0,
            domain_context: TmHelixDomainContext::None,
            slab_3d: Tm3dSlabEvidence::Unmodeled,
            insertion_context: TmInsertionContext::Standalone,
        };
        let conflicting = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
            helices: &[tm3],
            loops: &[
                LoopEvidenceInput {
                    flanking_kr_count: 0,
                    flanking_window_len: 15,
                },
                LoopEvidenceInput {
                    flanking_kr_count: 5,
                    flanking_window_len: 15,
                },
            ],
            sp_posterior: 0.0,
            tail_anchored_prior: TailAnchoredPrior::TypeIvTailAnchor,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert!(
            conflicting.loops[0].p_lumenal > 0.70,
            "Conflicting N=0/15, C=5/15 K+R must overcome single Type-IV prior: got P(N_lum)={}",
            conflicting.loops[0].p_lumenal
        );

        // 3. Non-TM limit (q -> 0): symmetric +-0.5*TYPE_IV_TAIL_ANCHOR_LLR cancels to exact 0.0
        //    orientation bias between the two sides when sp_posterior = 0.5 (neutral).
        let non_tm = TmHelixEvidenceInput {
            hessa_dg_kcal: 10.0,
            domain_context: TmHelixDomainContext::InsidePfamAnd3dGlobular,
            slab_3d: Tm3dSlabEvidence::DisprovedSolubleNonSlab,
            insertion_context: TmInsertionContext::Standalone,
        };
        let same_side = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
            helices: &[non_tm],
            loops: &[LoopEvidenceInput::default(), LoopEvidenceInput::default()],
            sp_posterior: 0.5,
            tail_anchored_prior: TailAnchoredPrior::TypeIvTailAnchor,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert!(
            same_side.loops[0].log_odds.abs() <= 1e-3 && same_side.loops[1].log_odds.abs() <= 1e-3,
            "Type-IV orientation prior must cancel when q -> 0, got {:?}",
            (same_side.loops[0].log_odds, same_side.loops[1].log_odds)
        );
    }

    #[test]
    fn calibrated_decision_tiers_agree_bit_for_bit_with_wire_and_fail_closed_on_high_ece() {
        // 1. TmHelix (uncalibrated T = 1.0, HA-12): ΔG = ±0.6 kcal/mol is AmbiguousAbstain
        //    (0.7259 / 0.2741), matching project_tm_helix_diagnostic_evidence verbatim.
        for dg in [-0.6_f32, 0.6_f32] {
            let post = fuse_single_tm_helix_posterior(
                TmHelixEvidenceInput {
                    hessa_dg_kcal: dg,
                    domain_context: TmHelixDomainContext::None,
                    slab_3d: Tm3dSlabEvidence::Unmodeled,
                    insertion_context: TmInsertionContext::Standalone,
                },
                DecisionCostProfile::HighFpCostWarningOrCrop,
            );
            assert_eq!(post.tier, BayesianDecisionTier::AmbiguousAbstain);
            let wire = project_tm_helix_diagnostic_evidence(&post);
            let p_wire = wire.posterior_probability.expect("1D TmHelix exposed");
            assert!(
                (post.p_tm - p_wire).abs() <= 1e-3,
                "Internal p_tm={} vs wire p={p_wire} diverged at dg={dg}",
                post.p_tm
            );
        }

        // 2. SpVsTm1 3-class multiclass softmax (`T = 1.0`, `OOF_ECE = 0.010389`) matches wire
        //    project_sp_vs_tm1_diagnostic_evidence bit-for-bit across Chow boundaries.
        let borderline = fuse_n_term_sp_vs_tm1(NTermSpVsTm1Input {
            hmm: hmm_with(0.50, 0.24, Some(22)),
            cost_profile: DecisionCostProfile::LowCostInfoHint,
        });
        let wire_sp = project_sp_vs_tm1_diagnostic_evidence(&borderline, false);
        let p_wire = wire_sp.posterior_probability.expect("SpVsTm1 exposed");
        assert!(
            (borderline.p_sp - p_wire).abs() <= 1e-3,
            "SpVsTm1 internal p_sp={} vs wire p={p_wire} diverged",
            borderline.p_sp
        );
        let expected_tier = if p_wire >= CHOW_LOW_COST_INFO_POSITIVE_MIN {
            BayesianDecisionTier::ConfidentPositive
        } else if p_wire <= CHOW_CONFIDENT_NEGATIVE_MAX {
            BayesianDecisionTier::ConfidentNegative
        } else {
            BayesianDecisionTier::AmbiguousAbstain
        };
        assert_eq!(borderline.sp_tier, expected_tier);

        // 3. Force-abstained or non-finite inputs fail closed to AmbiguousAbstain.
        for family in [
            BayesianModelFamily::SpVsTm1,
            BayesianModelFamily::TmHelix,
            BayesianModelFamily::PosteriorGatedSpCys,
        ] {
            let cal = calibrate_log_odds(family, RawLogOdds::new(8.0), true);
            assert_eq!(cal, CalibratedPosterior::Abstained);
            assert_eq!(
                classify_decision_tier(cal, DecisionCostProfile::LowCostInfoHint),
                BayesianDecisionTier::AmbiguousAbstain
            );
        }
    }

    #[test]
    fn pvtopo01_v3_nterm_evidence_preserves_type1_marginals_and_bypasses_signalp_temperature() {
        // 1. Type-I SP + TM1 (p_sp = 0.95, p_tm1 = 0.95): zero 1.0 - p_sp simplex crushing!
        let ev = NtermTopologyEvidence::from_pvtopo01_v3(
            0.95,
            0.95,
            Some(22),
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        assert_eq!(ev.source, NtermEvidenceSource::Pvtopo01V3);
        assert!((ev.p_sp - 0.95).abs() <= 1e-6);
        assert!((ev.p_tm1 - 0.95).abs() <= 1e-6);
        assert_eq!(ev.sp_tier, BayesianDecisionTier::ConfidentPositive);
        assert_eq!(ev.tm1_tier, BayesianDecisionTier::ConfidentPositive);

        // 2. Pre-calibrated PVTOPO01 v3 (`T = 1.0`): p_sp = 0.80 stays 0.80 and emits PVTOPO01_EVIDENCE_SOURCE.
        let ev80 = NtermTopologyEvidence::from_pvtopo01_v3(
            0.80,
            0.05,
            Some(20),
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        let wire80 = project_nterm_topology_diagnostic_evidence(&ev80, false);
        let p_wire = wire80.posterior_probability.expect("PVTOPO01 v3 exposed");
        assert!(
            (p_wire - 0.80).abs() <= 1e-3,
            "PVTOPO01 v3 must preserve pre-calibrated probability 0.80: got {p_wire}"
        );
        assert_eq!(wire80.evidence_terms.len(), 1);
        assert_eq!(wire80.evidence_terms[0].source, PVTOPO01_EVIDENCE_SOURCE);
        assert_eq!(wire80.evidence_terms[0].source, "pvtopo01_v3");
        assert!(
            wire80.evidence_terms[0]
                .detail
                .contains(PVTOPO01_DISPLAY_LABEL)
        );

        // 3. Pvtopo01V3Crf-tagged NTermSpVsTm1Posterior preserves exact +2.9444 nats on Type-I
        //    (0.95, 0.95) across both project_sp_vs_tm1 and project_sp_cys_retained (no 13.76-13.76=0 collapse!).
        let pv_post = NTermSpVsTm1Posterior::from_pvtopo01_v3(
            0.95,
            0.95,
            Some(22),
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        assert!(pv_post.is_pvtopo01_v3());
        assert!((pv_post.p_sp - 0.95).abs() <= 1e-6);
        assert!((pv_post.p_tm1_anchor - 0.95).abs() <= 1e-6);
        let wire_pv = project_sp_vs_tm1_diagnostic_evidence(&pv_post, false);
        assert!((wire_pv.posterior_probability.expect("pv") - 0.95).abs() <= 1e-3);
        assert_eq!(wire_pv.evidence_terms[0].source, PVTOPO01_EVIDENCE_SOURCE);
        assert!(
            wire_pv.evidence_terms[0]
                .detail
                .contains(PVTOPO01_DISPLAY_LABEL)
        );

        let sp_cys_pv = project_sp_cys_retained_diagnostic_evidence(&pv_post, 0.25, 19);
        assert_eq!(sp_cys_pv.evidence_terms[0].source, PVTOPO01_EVIDENCE_SOURCE);
        assert!(
            sp_cys_pv.evidence_terms[0]
                .detail
                .contains(PVTOPO01_DISPLAY_LABEL)
        );
        let expected_leader = -logit_bernoulli_f64(0.95);
        assert!(
            (f64::from(sp_cys_pv.evidence_terms[0].delta_log_odds) - expected_leader).abs() <= 1e-2,
            "Expected leader_term ≈ {expected_leader:.3}, got {}",
            sp_cys_pv.evidence_terms[0].delta_log_odds
        );

        // 4. NaN fail-closed
        let nan_ev = NtermTopologyEvidence::from_pvtopo01_v3(
            f32::NAN,
            0.50,
            None,
            DecisionCostProfile::LowCostInfoHint,
        );
        assert_eq!(nan_ev.sp_tier, BayesianDecisionTier::AmbiguousAbstain);
        let nan_wire = project_nterm_topology_diagnostic_evidence(&nan_ev, false);
        assert!(nan_wire.posterior_probability.is_none() && nan_wire.evidence_terms.is_empty());
    }
}
