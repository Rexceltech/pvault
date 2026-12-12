//! Closed-Form Calibrated Bayesian Evidence Fusion (`pvault_core::biophysics::bayesian`).
//!
//! Replaces ad-hoc rule cascades with exact, zero-I/O, `wasm32`-clean log-odds Bayesian fusion
//! and Chow (1970) / Berger (1985) cost-ratio decision tiers (`ConfidentNegative`,
//! `AmbiguousAbstain`, `ConfidentPositive`):
//! 1. [`fuse_n_term_sp_vs_tm1`]: 3-class softmax fusion of [`SignalPeptideHmmPosterior`] +
//!    damped Hessa TM1 $\Delta G_{\text{app}}$ (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`).
//! 2. [`fuse_single_tm_helix_posterior`], [`fuse_tm_helix_and_loop_sidedness`], and
//!    [`fuse_tm_helix_and_loop_sidedness_into`]: per-helix Hessa $\Delta G_{\text{app}}$ +
//!    globular Pfam/3D domain prior + 3D membrane-slab corroboration + exact `f64` log-domain
//!    2-state Belief Propagation with generative Binomial von Heijne (1992) positive-inside rule
//!    and $C^\infty$-continuous loop-0 SP anchoring across arbitrary helix counts $M \ge 0$.
//! 3. [`fuse_nglyc_site_occupancy`]: Gavel & von Heijne (1990) `N-X-T`/`N-X-S` prior +
//!    Shakin-Eshleman (1996) / Shrimal (2013) kinetics + Petrescu (2004) 3D `HSE-up` burial LLR +
//!    exact product law against upstream $P(\text{lumenal})$.
//! 4. [`fuse_cofactor_posterior`]: Empirical Bayes `UniProtKB×Pfam` prior + apo donor-shell 3D
//!    coordination geometry + `pdb_holo` homolog consensus + experimental-apo negative evidence.

use super::bayesian_luts::{
    BAYES_BERNOULLI_PROB_EPS, BAYES_LOG_ODDS_CLAMP, CALIB_COFACTOR_OOF_BRIER,
    CALIB_COFACTOR_OOF_ECE, CALIB_COFACTOR_TEMP, CALIB_SECRETED_NGLYC_OOF_BRIER,
    CALIB_SECRETED_NGLYC_OOF_ECE, CALIB_SECRETED_NGLYC_TEMP, CALIB_SP_CYS_OOF_BRIER,
    CALIB_SP_CYS_OOF_ECE, CALIB_SP_CYS_TEMP, CALIB_SP_VS_TM1_OOF_BRIER, CALIB_SP_VS_TM1_OOF_ECE,
    CALIB_SP_VS_TM1_TEMP, CALIB_TM_HELIX_1D_OOF_BRIER, CALIB_TM_HELIX_1D_OOF_ECE,
    CALIB_TM_HELIX_1D_TEMP, CHOW_CONFIDENT_NEGATIVE_MAX_F64, CHOW_HIGH_FP_POSITIVE_MIN_F64,
    CHOW_LOW_COST_INFO_POSITIVE_MIN_F64, COFACTOR_APO_MIN_LLR, COFACTOR_APO_SCALE,
    COFACTOR_BASE_PRIOR_PROB, COFACTOR_DONOR_SHELL_CANONICAL_LLR, COFACTOR_DONOR_SHELL_PARTIAL_LLR,
    COFACTOR_DONOR_SHELL_REJECTED_LLR, COFACTOR_HOLO_MAX_LLR, COFACTOR_HOLO_SCALE,
    HESSA_TM1_DAMPING_LAMBDA, HESSA_TM1_LLR_CLAMP, LOOP0_SP_ESCAPE_EPS, NGLYC_3D_COIL_LLR,
    NGLYC_3D_CORE_LLR, NGLYC_3D_SS_FLANK_LLR, NGLYC_3D_SS_WITHIN_LLR, NGLYC_HSE_UP_LLR_32,
    NGLYC_NXS_PRIOR_LLR, NGLYC_NXT_PRIOR_LLR, NGLYC_SHAKIN_ESHLEMAN_X_LLR,
    NGLYC_SHRIMAL_CTERM_NXS_LLR, TM_3D_SLAB_CORROBORATED_LLR, TM_3D_SLAB_DISPROVED_LLR,
    TM_DOMAIN_GLOBULAR_3D_LLR, TM_DOMAIN_GLOBULAR_BOTH_LLR, TM_DOMAIN_GLOBULAR_PFAM_LLR,
    TM_HESSA_LLR_CLAMP, TM_MULTIPASS_COOP_LLR, TYPE_IV_TAIL_ANCHOR_LLR, VON_HEIJNE_KR_LN_NON,
    VON_HEIJNE_KR_LN_POS, VON_HEIJNE_KR_LOOP_LLR_CLAMP,
};
pub use super::bayesian_luts::{
    CALIBRATION_ECE_EXPOSURE_CEILING, CHOW_CONFIDENT_NEGATIVE_MAX, CHOW_HIGH_FP_POSITIVE_MIN,
    CHOW_LOW_COST_INFO_POSITIVE_MIN, HESSA_RT_KCAL_PER_MOL, HMM_SIMPLEX_RELIABILITY_FLOOR,
};
use super::developability::{
    NGLYC_CTERM_STT3A_CUTOFF_AA, Nglyc3dDisulfideProximity, Nglyc3dLocalFold,
    Nglyc3dStericEvidence, is_shakin_eshleman_inhibitory_x,
};
use super::signalp_hmm::SignalPeptideHmmPosterior;
use crate::types::Residue;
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

/// Closed 1-byte evidence channel tag for [`EvidenceTerm`] (`Option<Self>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum EvidenceTermKind {
    Prior = 1,
    SignalPHmm = 2,
    HessaTm1DeltaG = 3,
    HessaHelixDeltaG = 4,
    GlobularDomainPrior = 5,
    Membrane3dSlab = 6,
    MultiPassCooperative = 7,
    PositiveInsideRule = 8,
    SignalPeptideAnchor = 9,
    TailAnchoredPrior = 10,
    ForwardTopologyMessage = 11,
    BackwardTopologyMessage = 12,
    NglycSequonPrior = 13,
    NglycInhibitoryX = 14,
    NglycCtermStt3aEscape = 15,
    Nglyc3dHseUpBurial = 16,
    Nglyc3dLocalFold = 17,
    Nglyc3dDisulfideProximity = 18,
    InvalidSequonMotif = 19,
    PfamEmpiricalBayesPrior = 20,
    ApoDonorShell3dGeometry = 21,
    PdbHoloHomologEvidence = 22,
    ExperimentalApoNegativeEvidence = 23,
    /// Auxiliary AFDB 3D membrane-bundle slab / lipid-belt corroboration outside the primary
    /// experimental template (`A9 #1`, e.g., `CYP3A4 P08684` `1TQN_A` unmodeled `1..27`).
    AfdbMembrane3dSlab = 24,
    /// Pre-calibrated `PVTOPO01 v2` neural CRF marginal log-odds (`INV-PVTOPO-NTERM-SSOT`).
    Pvtopo01V2Crf = 25,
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

/// Closed 1-byte N-terminal topology & signal-peptide predictor provenance (`size_of == 1`,
/// `Option<Self> == 1`, `INV-PVTOPO-NTERM-SSOT`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum NtermEvidenceSource {
    /// Classical 1D `SignalP-HMM` + damped Hessa `TM1` 3-class softmax model (`T = 1.098213`).
    #[default]
    SignalpHmm = 1,
    /// Temperature-calibrated `PVTOPO01 v2` neural CRF (`T = 1.0`, independent marginals).
    Pvtopo01V2 = 2,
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
    /// `1.0 - p_sp` for `PVTOPO01 v2`).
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

    /// Constructs independent, already temperature-calibrated (`T = 1.0`) `PVTOPO01 v2` CRF
    /// N-terminal evidence without collapsing `(p_sp, p_tm1)` into a 3-class simplex.
    #[must_use]
    pub fn from_pvtopo01_v2(
        p_sp_raw: f32,
        p_tm1_raw: f32,
        map_cleavage_pos: Option<u16>,
        cost_profile: DecisionCostProfile,
    ) -> Self {
        let cal_sp = CalibratedPosterior::from_precalibrated_prob(f64::from(p_sp_raw), false);
        let cal_tm1 = CalibratedPosterior::from_precalibrated_prob(f64::from(p_tm1_raw), false);
        Self {
            source: NtermEvidenceSource::Pvtopo01V2,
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

/// Cohesive input struct for [`fuse_n_term_sp_vs_tm1`] (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NTermSpVsTm1Input {
    pub hmm: SignalPeptideHmmPosterior,
    pub hessa_tm1_dg_kcal: Option<f32>,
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
    /// Returns `true` iff this posterior carries pre-calibrated `PVTOPO01 v2` CRF independent
    /// Bernoulli marginals rather than 3-class `SignalP-HMM` BG-referenced log-odds
    /// (`INV-PVTOPO-NTERM-SSOT`).
    #[inline]
    #[must_use]
    pub fn is_pvtopo01_v2(&self) -> bool {
        self.sp_evidence_terms
            .as_slice()
            .iter()
            .any(|t| t.kind == EvidenceTermKind::Pvtopo01V2Crf)
    }

    /// Constructs a `PVTOPO01 v2`-tagged [`NTermSpVsTm1Posterior`] storing independent Bernoulli
    /// marginal logits (`logit(p_sp)` and `logit(p_tm1)`) without `1.0 - p_sp` simplex collapse
    /// (`INV-PVTOPO-NTERM-SSOT`).
    #[must_use]
    pub fn from_pvtopo01_v2(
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
            sp_trail.push(EvidenceTermKind::Pvtopo01V2Crf, l);
            cast_f64_to_f32_llr(l)
        } else {
            sp_trail.push(EvidenceTermKind::Pvtopo01V2Crf, 0.0);
            f32::NAN
        };
        let tm1_bg_log_odds = if let Some(pt) = p_tm1_f64 {
            let l = logit_bernoulli_f64(pt);
            tm1_trail.push(EvidenceTermKind::Pvtopo01V2Crf, l);
            cast_f64_to_f32_llr(l)
        } else {
            tm1_trail.push(EvidenceTermKind::Pvtopo01V2Crf, 0.0);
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

/// Per-helix Bayesian posterior emitted by [`fuse_single_tm_helix_posterior`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TmHelixPosterior {
    pub p_tm: f32,
    pub log_odds: f32,
    pub tier: BayesianDecisionTier,
    pub evidence_terms: EvidenceTrail,
}

/// Per-loop lumenal/extracellular sidedness posterior emitted by
/// [`fuse_tm_helix_and_loop_sidedness`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoopSidednessPosterior {
    pub p_lumenal: f32,
    pub log_odds: f32,
    pub tier: BayesianDecisionTier,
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

/// Cohesive input struct for [`fuse_nglyc_site_occupancy`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NglycBayesianInput {
    pub x_res: Residue,
    pub st_res: Residue,
    pub c_term_dist_aa: u16,
    pub steric_3d: Nglyc3dStericEvidence,
    pub p_lumenal: f32,
    pub cost_profile: DecisionCostProfile,
}

/// Structured N-glycosylation posterior emitted by [`fuse_nglyc_site_occupancy`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NglycBayesianPosterior {
    /// Exact joint probability $P(\text{glycosylated}) = P(\text{OST} \mid \text{lumenal}) \cdot P(\text{lumenal})$.
    pub p_glycosylated: f32,
    /// Conditional ER OST transfer probability $P(\text{OST} \mid \text{lumenal}) = \sigma(\text{ost\_log\_odds})$.
    pub p_ost_given_lumenal: f32,
    /// Sanitized upstream lumenal compartment probability in `[0.0, 1.0]`.
    pub p_lumenal: f32,
    /// Exact additive conditional OST log-odds summing verbatim from `ost_evidence_terms`.
    pub ost_log_odds: f32,
    pub tier: BayesianDecisionTier,
    pub ost_evidence_terms: EvidenceTrail,
}

/// Closed 1-byte apo donor-shell 3D metal coordination geometry grade (Harding 2004;
/// Andreini et al. 2008; `.p3d` backbone+sidechain compactness and burial without `HETATM` metal
/// coordinates; `Option<Self>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ApoDonorShellGeometryGrade {
    #[default]
    Unavailable = 1,
    RejectedStericOrArtifact = 2,
    PartialCoordination = 3,
    CanonicalVetted = 4,
}

const _: () = assert!(core::mem::size_of::<ApoDonorShellGeometryGrade>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ApoDonorShellGeometryGrade>>() == 1);

/// Experimentally resolved holo-PDB homolog evidence for [`fuse_cofactor_posterior`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PdbHoloHomologEvidence {
    pub holo_hit_count: u16,
    pub max_seq_identity_pct: f32,
}

/// Experimentally resolved apo-PDB negative evidence for [`fuse_cofactor_posterior`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ExperimentalApoEvidence {
    pub apo_hit_count: u16,
    pub max_seq_identity_pct: f32,
}

/// Cohesive input struct for [`fuse_cofactor_posterior`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CofactorBayesianInput {
    pub pfam_eb_prior: Option<f32>,
    pub donor_shell_geometry: ApoDonorShellGeometryGrade,
    pub pdb_holo: PdbHoloHomologEvidence,
    pub experimental_apo: ExperimentalApoEvidence,
    pub cost_profile: DecisionCostProfile,
}

/// Structured cofactor Bayesian posterior emitted by [`fuse_cofactor_posterior`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CofactorBayesianPosterior {
    pub p_cofactor: f32,
    pub log_odds: f32,
    pub tier: BayesianDecisionTier,
    pub evidence_terms: EvidenceTrail,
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

/// Fuses 3-state SignalP-HMM posteriors + damped Hessa TM1 $\Delta G_{\text{app}}$ via exact
/// 3-class softmax over BG-referenced log-odds (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`).
#[must_use]
pub fn fuse_n_term_sp_vs_tm1(input: NTermSpVsTm1Input) -> NTermSpVsTm1Posterior {
    let (eta_sp_0, eta_tm1_0, hmm_non_finite) = sanitize_hmm_simplex_to_log_odds(&input.hmm);
    let mut sp_trail = EvidenceTrail::new();
    let mut tm1_trail = EvidenceTrail::new();

    sp_trail.push(EvidenceTermKind::SignalPHmm, eta_sp_0);
    tm1_trail.push(EvidenceTermKind::SignalPHmm, eta_tm1_0);

    let eta_sp = eta_sp_0;
    let mut eta_tm1 = eta_tm1_0;

    let map_cleavage_pos = input.hmm.map_cleavage_pos;

    if let Some(dg_f32) = input.hessa_tm1_dg_kcal
        && dg_f32.is_finite()
    {
        let llr_tm1 = (-HESSA_TM1_DAMPING_LAMBDA * f64::from(dg_f32) / HESSA_RT_KCAL_PER_MOL)
            .clamp(-HESSA_TM1_LLR_CLAMP, HESSA_TM1_LLR_CLAMP);
        tm1_trail.push(EvidenceTermKind::HessaTm1DeltaG, llr_tm1);
        eta_tm1 += llr_tm1;
    }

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
) -> (TmHelixPosterior, f64, bool) {
    let mut trail = EvidenceTrail::new();
    let hessa_non_finite = !helix.hessa_dg_kcal.is_finite();
    let llr_hessa = if hessa_non_finite {
        0.0
    } else {
        (-f64::from(helix.hessa_dg_kcal) / HESSA_RT_KCAL_PER_MOL)
            .clamp(-TM_HESSA_LLR_CLAMP, TM_HESSA_LLR_CLAMP)
    };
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
            (EvidenceTermKind::Membrane3dSlab, TM_3D_SLAB_DISPROVED_LLR)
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

    let raw_llr = RawLogOdds::new(log_odds);
    let calibrated = calibrate_log_odds(BayesianModelFamily::TmHelix, raw_llr, hessa_non_finite);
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
    (
        TmHelixPosterior {
            p_tm,
            log_odds: cast_f64_to_f32_llr(log_odds),
            tier,
            evidence_terms: trail,
        },
        bp_helix_llr,
        hessa_non_finite,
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

fn write_loop_posteriors(
    input: &TmTopologyFusionInput<'_>,
    helix_llrs: &[f64],
    local_llrs: &mut [f64],
    msg_fwd: &mut [f64],
    msg_bwd: &mut [f64],
    force_abstain_all_loops: bool,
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
    // INV-BAYES-TYPE4-SINGLE-PRIOR: split the single Kutay (1993) Type-IV orientation prior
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
        let p_lum = cast_f64_to_f32_prob(sigma_f64(total_llr));
        let calibrated = CalibratedPosterior::from_precalibrated_log_odds(
            RawLogOdds::new(total_llr),
            force_abstain_all_loops,
        );
        let tier = classify_decision_tier(calibrated, input.cost_profile);
        out_loops[k] = LoopSidednessPosterior {
            p_lumenal: p_lum,
            log_odds: cast_f64_to_f32_llr(total_llr),
            tier,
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
    if m <= TM_STACK_MAX_HELICES {
        let mut helix_llrs = [0.0_f64; TM_STACK_MAX_HELICES];
        let mut local_llrs = [0.0_f64; TM_STACK_MAX_HELICES + 1];
        let mut msg_fwd = [0.0_f64; TM_STACK_MAX_HELICES + 1];
        let mut msg_bwd = [0.0_f64; TM_STACK_MAX_HELICES + 1];

        for (i, &h) in input.helices.iter().enumerate() {
            let (post, llr, non_fin) = eval_single_tm_helix_f64(h, input.cost_profile);
            out_helices[i] = post;
            helix_llrs[i] = llr;
            any_corrupted |= non_fin;
        }
        write_loop_posteriors(
            input,
            &helix_llrs[..m],
            &mut local_llrs[..num_loops],
            &mut msg_fwd[..num_loops],
            &mut msg_bwd[..num_loops],
            any_corrupted,
            &mut out_loops[..num_loops],
        );
    } else {
        let mut helix_llrs = vec![0.0_f64; m];
        let mut local_llrs = vec![0.0_f64; num_loops];
        let mut msg_fwd = vec![0.0_f64; num_loops];
        let mut msg_bwd = vec![0.0_f64; num_loops];

        for (i, &h) in input.helices.iter().enumerate() {
            let (post, llr, non_fin) = eval_single_tm_helix_f64(h, input.cost_profile);
            out_helices[i] = post;
            helix_llrs[i] = llr;
            any_corrupted |= non_fin;
        }
        write_loop_posteriors(
            input,
            &helix_llrs,
            &mut local_llrs,
            &mut msg_fwd,
            &mut msg_bwd,
            any_corrupted,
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
        tier: BayesianDecisionTier::AmbiguousAbstain,
        evidence_terms: EvidenceTrail::new(),
    };
    let placeholder_loop = LoopSidednessPosterior {
        p_lumenal: 0.0,
        log_odds: 0.0,
        tier: BayesianDecisionTier::AmbiguousAbstain,
        evidence_terms: EvidenceTrail::new(),
    };
    let mut helices = vec![placeholder_helix; m];
    let mut loops = vec![placeholder_loop; m + 1];
    let _ = fuse_tm_helix_and_loop_sidedness_into(input, &mut helices, &mut loops);
    TmTopologyFusionResult { helices, loops }
}

// ---------------------------------------------------------------------------
// Fusion 3: ER OST N-Glycosylation Site Occupancy
// ---------------------------------------------------------------------------

/// Fuses Gavel & von Heijne (1990) `N-X-T`/`N-X-S` sequon prior, Shakin-Eshleman (1996) /
/// Shrimal (2013) kinetic modifiers, Petrescu (2004) / Allen (1995) 3D steric burial & disulfide
/// LLRs, and exact product-law upstream $P(\text{lumenal})$.
#[must_use]
pub fn fuse_nglyc_site_occupancy(input: NglycBayesianInput) -> NglycBayesianPosterior {
    let lum_non_finite = !input.p_lumenal.is_finite();
    let p_lum_f64 = if lum_non_finite {
        0.5
    } else {
        f64::from(input.p_lumenal).clamp(0.0, 1.0)
    };
    let p_lumenal = cast_f64_to_f32_prob(p_lum_f64);

    if input.x_res == Residue::P || !matches!(input.st_res, Residue::S | Residue::T) {
        let mut trail = EvidenceTrail::new();
        trail.push(EvidenceTermKind::InvalidSequonMotif, -BAYES_LOG_ODDS_CLAMP);
        return NglycBayesianPosterior {
            p_glycosylated: 0.0,
            p_ost_given_lumenal: 0.0,
            p_lumenal,
            ost_log_odds: cast_f64_to_f32_llr(-BAYES_LOG_ODDS_CLAMP),
            tier: BayesianDecisionTier::ConfidentNegative,
            ost_evidence_terms: trail,
        };
    }

    let mut trail = EvidenceTrail::new();
    let is_nxs = input.st_res == Residue::S;
    let prior_llr = if is_nxs {
        NGLYC_NXS_PRIOR_LLR
    } else {
        NGLYC_NXT_PRIOR_LLR
    };
    trail.push(EvidenceTermKind::NglycSequonPrior, prior_llr);
    let mut ost_llr = prior_llr;

    if is_nxs && is_shakin_eshleman_inhibitory_x(input.x_res) {
        trail.push(
            EvidenceTermKind::NglycInhibitoryX,
            NGLYC_SHAKIN_ESHLEMAN_X_LLR,
        );
        ost_llr += NGLYC_SHAKIN_ESHLEMAN_X_LLR;
    }
    if is_nxs && input.c_term_dist_aa <= NGLYC_CTERM_STT3A_CUTOFF_AA {
        trail.push(
            EvidenceTermKind::NglycCtermStt3aEscape,
            NGLYC_SHRIMAL_CTERM_NXS_LLR,
        );
        ost_llr += NGLYC_SHRIMAL_CTERM_NXS_LLR;
    }

    if let Nglyc3dStericEvidence::Modeled3d {
        hse_up,
        local_fold,
        disulfide_proximity,
    } = input.steric_3d
    {
        let hse_llr = f64::from(NGLYC_HSE_UP_LLR_32[usize::from(hse_up.min(31))]);
        trail.push(EvidenceTermKind::Nglyc3dHseUpBurial, hse_llr);
        ost_llr += hse_llr;

        let fold_llr = match local_fold {
            Nglyc3dLocalFold::CoilOrTurn => NGLYC_3D_COIL_LLR,
            Nglyc3dLocalFold::SecondaryStructureCore => NGLYC_3D_CORE_LLR,
        };
        trail.push(EvidenceTermKind::Nglyc3dLocalFold, fold_llr);
        ost_llr += fold_llr;

        let ss_llr = match disulfide_proximity {
            Nglyc3dDisulfideProximity::None => 0.0,
            Nglyc3dDisulfideProximity::AdjacentFlank => NGLYC_3D_SS_FLANK_LLR,
            Nglyc3dDisulfideProximity::WithinSequonTripeptide => NGLYC_3D_SS_WITHIN_LLR,
        };
        if ss_llr != 0.0 {
            trail.push(EvidenceTermKind::Nglyc3dDisulfideProximity, ss_llr);
            ost_llr += ss_llr;
        }
    }

    let p_ost_f64 = sigma_f64(ost_llr);
    let p_glyc_f64 = p_ost_f64 * p_lum_f64;
    let p_glycosylated = cast_f64_to_f32_prob(p_glyc_f64);
    let calibrated = calibrate_log_odds(
        BayesianModelFamily::SecretedNglyc,
        RawLogOdds::new(logit_bernoulli_f64(p_glyc_f64)),
        lum_non_finite,
    );
    let tier = classify_decision_tier(calibrated, input.cost_profile);

    NglycBayesianPosterior {
        p_glycosylated,
        p_ost_given_lumenal: cast_f64_to_f32_prob(p_ost_f64),
        p_lumenal,
        ost_log_odds: cast_f64_to_f32_llr(ost_llr),
        tier,
        ost_evidence_terms: trail,
    }
}

// ---------------------------------------------------------------------------
// Fusion 4: Obligate Cofactor Posterior
// ---------------------------------------------------------------------------

#[inline]
fn identity_confidence_weight(max_seq_identity_pct: f32) -> f64 {
    if !max_seq_identity_pct.is_finite() {
        return 0.0;
    }
    let frac = (f64::from(max_seq_identity_pct) / 100.0).clamp(0.0, 1.0);
    frac * frac
}

/// Fuses Empirical Bayes `UniProtKB×Pfam` prior, apo donor-shell 3D coordination geometry,
/// experimentally resolved `pdb_holo` homolog evidence, and negative experimental-apo evidence.
#[must_use]
pub fn fuse_cofactor_posterior(input: CofactorBayesianInput) -> CofactorBayesianPosterior {
    let mut trail = EvidenceTrail::new();

    let (prior_kind, prior_llr) = match input.pfam_eb_prior {
        Some(p) if p.is_finite() => (
            EvidenceTermKind::PfamEmpiricalBayesPrior,
            logit_bernoulli_f64(f64::from(p).clamp(0.0, 1.0)),
        ),
        _ => (
            EvidenceTermKind::Prior,
            logit_bernoulli_f64(COFACTOR_BASE_PRIOR_PROB),
        ),
    };
    trail.push(prior_kind, prior_llr);
    let mut log_odds = prior_llr;

    let donor_shell_llr = match input.donor_shell_geometry {
        ApoDonorShellGeometryGrade::Unavailable => 0.0,
        ApoDonorShellGeometryGrade::RejectedStericOrArtifact => COFACTOR_DONOR_SHELL_REJECTED_LLR,
        ApoDonorShellGeometryGrade::PartialCoordination => COFACTOR_DONOR_SHELL_PARTIAL_LLR,
        ApoDonorShellGeometryGrade::CanonicalVetted => COFACTOR_DONOR_SHELL_CANONICAL_LLR,
    };
    if donor_shell_llr != 0.0 {
        trail.push(EvidenceTermKind::ApoDonorShell3dGeometry, donor_shell_llr);
        log_odds += donor_shell_llr;
    }

    if input.pdb_holo.holo_hit_count > 0 {
        let w = identity_confidence_weight(input.pdb_holo.max_seq_identity_pct);
        let holo_llr = (COFACTOR_HOLO_SCALE * f64::from(input.pdb_holo.holo_hit_count).ln_1p() * w)
            .clamp(0.0, COFACTOR_HOLO_MAX_LLR);
        if holo_llr > 0.0 {
            trail.push(EvidenceTermKind::PdbHoloHomologEvidence, holo_llr);
            log_odds += holo_llr;
        }
    }

    if input.experimental_apo.apo_hit_count > 0 {
        let w = identity_confidence_weight(input.experimental_apo.max_seq_identity_pct);
        let apo_llr =
            (COFACTOR_APO_SCALE * f64::from(input.experimental_apo.apo_hit_count).ln_1p() * w)
                .clamp(COFACTOR_APO_MIN_LLR, 0.0);
        if apo_llr < 0.0 {
            trail.push(EvidenceTermKind::ExperimentalApoNegativeEvidence, apo_llr);
            log_odds += apo_llr;
        }
    }

    let raw_llr = RawLogOdds::new(log_odds);
    let p_cofactor = cast_f64_to_f32_prob(raw_llr.uncalibrated_probability());
    let calibrated = calibrate_log_odds(BayesianModelFamily::CofactorFusion, raw_llr, false);
    let tier = classify_decision_tier(calibrated, input.cost_profile);

    CofactorBayesianPosterior {
        p_cofactor,
        log_odds: cast_f64_to_f32_llr(log_odds),
        tier,
        evidence_terms: trail,
    }
}

/// Maximum number of glass-box additive evidence terms serialized per actionable diagnostic
/// (`RM-128` Phase 2B).
pub const MAX_DIAGNOSTIC_EVIDENCE_TERMS: usize = 4;

/// Maximum UTF-8 character budget for [`DiagnosticEvidenceTermDto::detail`].
const MAX_EVIDENCE_DETAIL_CHARS: usize = 96;

/// Closed 1-byte identifier of the 5 Bayesian construct-audit model families subject to
/// `INV-AUDIT-BAYESIAN-CALIBRATION-1` (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BayesianModelFamily {
    SpVsTm1 = 1,
    TmHelix = 2,
    SecretedNglyc = 3,
    CofactorFusion = 4,
    PosteriorGatedSpCys = 5,
}

const _: () = assert!(core::mem::size_of::<BayesianModelFamily>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BayesianModelFamily>>() == 1);

/// Closed 1-byte Option 1 Strict Calibration Honesty Gate verdict (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum CalibrationExposure {
    /// Held-out group-stratified 5-fold CV `ECE_10bin <= 0.08` empirically verified on the exact
    /// production predictor; exposes temperature-scaled `posterior_probability: Some(p)`.
    Exposed = 1,
    /// Held-out `ECE_10bin > 0.08`, incomplete/censored ground truth, or non-reproducible composite
    /// regime: strictly emits `posterior_probability: None` while keeping transparent `evidence_terms`.
    Abstained = 2,
}

const _: () = assert!(core::mem::size_of::<CalibrationExposure>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CalibrationExposure>>() == 1);

/// Empirically verified `.rodata` temperature-scaling policy for one [`BayesianModelFamily`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ModelCalibrationPolicy {
    pub family: BayesianModelFamily,
    pub temperature: f64,
    pub held_out_ece: f64,
    pub held_out_brier: f64,
    pub exposure: CalibrationExposure,
}

/// Frozen `.rodata` calibration policies backed by `2026-11-27-wave3-pr9-rm128-calibration.{json,md}`.
pub const MODEL_CALIBRATION_POLICIES: [ModelCalibrationPolicy; 5] = [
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
        family: BayesianModelFamily::SecretedNglyc,
        temperature: CALIB_SECRETED_NGLYC_TEMP,
        held_out_ece: CALIB_SECRETED_NGLYC_OOF_ECE,
        held_out_brier: CALIB_SECRETED_NGLYC_OOF_BRIER,
        exposure: CalibrationExposure::Abstained,
    },
    ModelCalibrationPolicy {
        family: BayesianModelFamily::CofactorFusion,
        temperature: CALIB_COFACTOR_TEMP,
        held_out_ece: CALIB_COFACTOR_OOF_ECE,
        held_out_brier: CALIB_COFACTOR_OOF_BRIER,
        exposure: CalibrationExposure::Abstained,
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
        BayesianModelFamily::SecretedNglyc => MODEL_CALIBRATION_POLICIES[2],
        BayesianModelFamily::CofactorFusion => MODEL_CALIBRATION_POLICIES[3],
        BayesianModelFamily::PosteriorGatedSpCys => MODEL_CALIBRATION_POLICIES[4],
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
        EvidenceTermKind::HessaTm1DeltaG => ("hessa_tm1_dg", "Hessa TM1 N-terminal anchor ΔG_app"),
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
        EvidenceTermKind::NglycSequonPrior => {
            ("nglyc_sequon_prior", "Gavel-von Heijne N-X-T/S OST prior")
        }
        EvidenceTermKind::NglycInhibitoryX => {
            ("nglyc_inhibitory_x", "Shakin-Eshleman inhibitory X residue")
        }
        EvidenceTermKind::NglycCtermStt3aEscape => {
            ("nglyc_cterm_stt3a", "Shrimal C-terminal STT3A skip window")
        }
        EvidenceTermKind::Nglyc3dHseUpBurial => {
            ("nglyc_3d_burial", "Petrescu 3D HSE-up steric exposure")
        }
        EvidenceTermKind::Nglyc3dLocalFold => {
            ("nglyc_3d_fold", "3D coil/turn vs. rigid SS-core fold")
        }
        EvidenceTermKind::Nglyc3dDisulfideProximity => (
            "nglyc_3d_disulfide",
            "Covalent 3D disulfide steric competition",
        ),
        EvidenceTermKind::InvalidSequonMotif => ("invalid_sequon", "Non-canonical sequon motif"),
        EvidenceTermKind::PfamEmpiricalBayesPrior => {
            ("pfam_eb_prior", "Empirical Bayes Pfam cofactor prior")
        }
        EvidenceTermKind::ApoDonorShell3dGeometry => (
            "apo_donor_shell_3d_geometry",
            "Apo donor-shell 3D coordination geometry",
        ),
        EvidenceTermKind::PdbHoloHomologEvidence => {
            ("pdb_holo", "3D experimental holo-PDB homolog evidence")
        }
        EvidenceTermKind::ExperimentalApoNegativeEvidence => (
            "exp_apo_negative",
            "Full-coverage experimental apo-PDB negative evidence",
        ),
        EvidenceTermKind::Pvtopo01V2Crf => (
            "pvtopo01_v2",
            "PVTOPO01 v2 calibrated CRF N-terminal marginal",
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
/// * For `PVTOPO01 v2` CRF posteriors (`post.is_pvtopo01_v2()`): bypasses `SignalP-HMM`'s
///   `T = 1.098213` scaling, treats `sp_bg_log_odds` directly as the already-calibrated (`T = 1.0`)
///   marginal logit without subtracting `logaddexp(tm1_bg_log_odds, 0)`, and emits `"pvtopo01_v2"`
///   provenance (`INV-PVTOPO-NTERM-SSOT`).
/// * For 3-class `SignalP-HMM` posteriors: applies exact Guo et al. (2017) 3-class multiclass
///   temperature scaling $\tilde{\eta}_{\text{sp|non-sp}}(T) = \eta_{\text{sp}} / T -
///   \operatorname{logaddexp}(\eta_{\text{tm1}} / T, 0)$ matching `fuse_n_term_sp_vs_tm1`
///   bit-for-bit (`INV-BAYES-CALIB-SSOT-FAILCLOSED`), negated when `flag_sp_absent == true`.
#[must_use]
pub fn project_sp_vs_tm1_diagnostic_evidence(
    post: &NTermSpVsTm1Posterior,
    flag_sp_absent: bool,
) -> CalibratedDiagnosticEvidence {
    let sign = if flag_sp_absent { -1.0 } else { 1.0 };
    if post.is_pvtopo01_v2() {
        if !post.sp_bg_log_odds.is_finite() {
            return CalibratedDiagnosticEvidence::default();
        }
        let detail = if flag_sp_absent {
            "PVTOPO01 v2 calibrated CRF absence of Sec/SPI leader"
        } else {
            "PVTOPO01 v2 calibrated CRF Sec/SPI marginal"
        };
        let terms = [(
            "pvtopo01_v2",
            sign * f64::from(post.sp_bg_log_odds),
            detail.to_owned(),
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
/// double-tempering `PVTOPO01 v2` or mislabeling its provenance (`INV-PVTOPO-NTERM-SSOT`).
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
        NtermEvidenceSource::Pvtopo01V2 => {
            let Some(p_sp) = ev.sp_posterior.probability() else {
                return CalibratedDiagnosticEvidence::default();
            };
            let sign = if flag_sp_absent { -1.0 } else { 1.0 };
            let detail = if flag_sp_absent {
                "PVTOPO01 v2 calibrated CRF absence of Sec/SPI leader"
            } else {
                "PVTOPO01 v2 calibrated CRF Sec/SPI marginal"
            };
            let terms = [(
                "pvtopo01_v2",
                sign * logit_bernoulli_f64(p_sp),
                detail.to_owned(),
            )];
            build_precalibrated_diagnostic_evidence(&terms)
        }
    }
}

/// Projects a retained [`TmHelixPosterior`] into glass-box diagnostic evidence.
///
/// Exposes temperature-calibrated `posterior_probability` (`T = 1.5662`, OOF `ECE = 0.0348`)
/// strictly for the empirically calibrated 1D regime (`Membrane3dSlab` & `GlobularDomainPrior`
/// absent); helices incorporating private 3D lipid-belt/globular-shell terms abstain
/// `posterior_probability: None` while surfacing all `1..=4` transparent `evidence_terms`.
#[must_use]
pub fn project_tm_helix_diagnostic_evidence(
    post: &TmHelixPosterior,
) -> CalibratedDiagnosticEvidence {
    let slice = post.evidence_terms.as_slice();
    if slice.is_empty() {
        return CalibratedDiagnosticEvidence::default();
    }
    let has_uncalibrated_3d_or_domain = slice.iter().any(|t| {
        matches!(
            t.kind,
            EvidenceTermKind::Membrane3dSlab
                | EvidenceTermKind::AfdbMembrane3dSlab
                | EvidenceTermKind::GlobularDomainPrior
        )
    });
    let raw_terms: Vec<(&'static str, f64, String)> = slice
        .iter()
        .map(|t| {
            let (src, det) = evidence_kind_wire_source_and_detail(t.kind);
            (src, f64::from(t.log_odds_delta), det.to_owned())
        })
        .collect();
    build_calibrated_diagnostic_evidence(
        BayesianModelFamily::TmHelix,
        &raw_terms,
        has_uncalibrated_3d_or_domain,
    )
}

/// Projects a [`NglycBayesianPosterior`] into glass-box evidence (`CalibrationExposure::Abstained`
/// under Option 1: `posterior_probability: None`, `1..=4` transparent `evidence_terms`).
#[must_use]
pub fn project_nglyc_diagnostic_evidence(
    post: &NglycBayesianPosterior,
) -> CalibratedDiagnosticEvidence {
    let slice = post.ost_evidence_terms.as_slice();
    if slice.is_empty() || !post.p_ost_given_lumenal.is_finite() || !post.p_lumenal.is_finite() {
        return CalibratedDiagnosticEvidence::default();
    }
    let mut raw_terms: Vec<(&'static str, f64, String)> = slice
        .iter()
        .map(|t| {
            let (src, det) = evidence_kind_wire_source_and_detail(t.kind);
            (src, f64::from(t.log_odds_delta), det.to_owned())
        })
        .collect();
    let p_lum = f64::from(post.p_lumenal).clamp(0.0, 1.0);
    if p_lum < 1.0 - 1e-6 {
        let p_ost = f64::from(post.p_ost_given_lumenal).clamp(0.0, 1.0);
        let p_joint = (p_lum * p_ost).clamp(0.0, 1.0);
        let delta_lum = logit_bernoulli_f64(p_joint) - logit_bernoulli_f64(p_ost);
        raw_terms.push((
            "lumenal_topology",
            delta_lum,
            format!("BP lumenal loop-sidedness P={p_lum:.2}"),
        ));
    }
    build_calibrated_diagnostic_evidence(BayesianModelFamily::SecretedNglyc, &raw_terms, false)
}

/// Projects a [`CofactorBayesianPosterior`] into glass-box evidence (`CalibrationExposure::Abstained`
/// under Option 1 zero-shadow-divergence: `posterior_probability: None`, `1..=4` transparent terms).
#[must_use]
pub fn project_cofactor_diagnostic_evidence(
    post: &CofactorBayesianPosterior,
) -> CalibratedDiagnosticEvidence {
    let slice = post.evidence_terms.as_slice();
    if slice.is_empty() {
        return CalibratedDiagnosticEvidence::default();
    }
    let raw_terms: Vec<(&'static str, f64, String)> = slice
        .iter()
        .map(|t| {
            let (src, det) = evidence_kind_wire_source_and_detail(t.kind);
            (src, f64::from(t.log_odds_delta), det.to_owned())
        })
        .collect();
    build_calibrated_diagnostic_evidence(BayesianModelFamily::CofactorFusion, &raw_terms, false)
}

/// Projects an active-band N-terminal SP-Cys cleavage probability (`0.0 < p_cleaved < 0.50`) onto
/// the flagged `ODD_CYSTEINE_COUNT_SECRETED` event (`P(retained) = 1 - p_cleaved > 0.50`).
#[must_use]
pub fn project_sp_cys_retained_diagnostic_evidence(
    sp_post: &NTermSpVsTm1Posterior,
    p_cleaved: f32,
    cys_pos1: u16,
) -> CalibratedDiagnosticEvidence {
    let is_pvtopo = sp_post.is_pvtopo01_v2();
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
            "pvtopo01_v2",
            "Leader non-cleavage odds vs. PVTOPO01 v2 CRF",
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
        // 1. Exact log-odds additivity & simplex sum == 1.0 (pure 1D physical evidence only)
        let post = fuse_n_term_sp_vs_tm1(NTermSpVsTm1Input {
            hmm: hmm_with(0.75, 0.15, Some(22)),
            hessa_tm1_dg_kcal: Some(-1.8),
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert!((post.sp_evidence_terms.sum_log_odds() - post.sp_bg_log_odds).abs() <= 1e-5);
        assert!((post.tm1_evidence_terms.sum_log_odds() - post.tm1_bg_log_odds).abs() <= 1e-5);
        assert!((post.p_sp + post.p_tm1_anchor + post.p_cytosolic - 1.0).abs() <= 1e-5);
        assert_eq!(post.sp_evidence_terms.len(), 1);
        assert_eq!(post.map_cleavage_pos, Some(22));

        // 2. Monotonicity in hessa_tm1_dg_kcal (more negative => higher p_tm1_anchor)
        let mut prev_tm1 = 0.0_f32;
        for dg in [4.0_f32, 2.0, 0.0, -1.5, -3.0, -5.0] {
            let r = fuse_n_term_sp_vs_tm1(NTermSpVsTm1Input {
                hmm: hmm_with(0.30, 0.30, Some(20)),
                hessa_tm1_dg_kcal: Some(dg),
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
                hessa_tm1_dg_kcal: Some(f32::NAN),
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
            hessa_tm1_dg_kcal: None,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert!((oos.p_sp + oos.p_tm1_anchor + oos.p_cytosolic - 1.0).abs() <= 1e-5);
        assert!((oos.p_sp - oos.p_tm1_anchor).abs() <= 1e-5);
    }

    #[test]
    fn tm_helix_suppresses_cyp3a4_internal_helix_and_preserves_q_to_zero_continuity() {
        // Under calibrated T = 1.566174:
        // - Marginal +0.48 kcal/mol CYP3A4 F-G helix inside globular Pfam (raw -3.379 nats,
        //   cal -2.158 -> p_tm = 0.104 <= 0.20) is ConfidentNegative.
        // - Weak -0.48 kcal/mol helix with 1D Pfam only (raw -1.821 nats, cal -1.163 -> p_tm = 0.238)
        //   honestly abstains without 3D burial, while with 3D burial (InsidePfamAnd3dGlobular,
        //   raw -3.221 nats, cal -2.057 -> p_tm = 0.113) is ConfidentNegative.
        let cyp_fg_internal = fuse_single_tm_helix_posterior(
            TmHelixEvidenceInput {
                hessa_dg_kcal: 0.48,
                domain_context: TmHelixDomainContext::InsideGlobularPfam,
                slab_3d: Tm3dSlabEvidence::Unmodeled,
                insertion_context: TmInsertionContext::Standalone,
            },
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        assert!(
            cyp_fg_internal.p_tm <= 0.20,
            "Marginal +0.48 kcal/mol helix inside globular Pfam must be suppressed: p_tm={}",
            cyp_fg_internal.p_tm
        );
        assert_eq!(
            cyp_fg_internal.tier,
            BayesianDecisionTier::ConfidentNegative
        );
        assert!(
            (cyp_fg_internal.evidence_terms.sum_log_odds() - cyp_fg_internal.log_odds).abs()
                <= 1e-5
        );

        let cyp_weak_pfam_only = fuse_single_tm_helix_posterior(
            TmHelixEvidenceInput {
                hessa_dg_kcal: -0.48,
                domain_context: TmHelixDomainContext::InsideGlobularPfam,
                slab_3d: Tm3dSlabEvidence::Unmodeled,
                insertion_context: TmInsertionContext::Standalone,
            },
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        assert_eq!(
            cyp_weak_pfam_only.tier,
            BayesianDecisionTier::AmbiguousAbstain
        );
        let cyp_weak_3d_buried = fuse_single_tm_helix_posterior(
            TmHelixEvidenceInput {
                hessa_dg_kcal: -0.48,
                domain_context: TmHelixDomainContext::InsidePfamAnd3dGlobular,
                slab_3d: Tm3dSlabEvidence::Unmodeled,
                insertion_context: TmInsertionContext::Standalone,
            },
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        assert!(cyp_weak_3d_buried.p_tm <= 0.20);
        assert_eq!(
            cyp_weak_3d_buried.tier,
            BayesianDecisionTier::ConfidentNegative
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
            refuted_topo.loops[0].tier,
            BayesianDecisionTier::ConfidentNegative
        );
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
        let gpcr_loops = [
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
        ];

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
            gpcr_borderline.loops[0].tier,
            BayesianDecisionTier::ConfidentPositive
        );
        assert_eq!(
            gpcr_borderline.loops[6].tier,
            BayesianDecisionTier::ConfidentPositive
        );
        assert_eq!(
            gpcr_borderline.loops[7].tier,
            BayesianDecisionTier::AmbiguousAbstain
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
            gpcr_confident.loops[7].tier,
            BayesianDecisionTier::ConfidentNegative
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
        assert_eq!(t4.loops[0].tier, BayesianDecisionTier::ConfidentNegative);
        assert_eq!(t4.loops[1].tier, BayesianDecisionTier::ConfidentPositive);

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
            let expected = if k % 2 == 0 {
                BayesianDecisionTier::ConfidentPositive
            } else {
                BayesianDecisionTier::ConfidentNegative
            };
            assert_eq!(lp.tier, expected);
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
            tier: BayesianDecisionTier::AmbiguousAbstain,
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
    fn fuse_nglyc_additivity_and_monotonicity_across_hse_and_sequon() {
        let exposed_nxt = fuse_nglyc_site_occupancy(NglycBayesianInput {
            x_res: Residue::A,
            st_res: Residue::T,
            c_term_dist_aa: 150,
            steric_3d: Nglyc3dStericEvidence::Modeled3d {
                hse_up: 2,
                local_fold: Nglyc3dLocalFold::CoilOrTurn,
                disulfide_proximity: Nglyc3dDisulfideProximity::None,
            },
            p_lumenal: 0.98,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        // INV-BAYES-CALIB-SSOT-FAILCLOSED: SecretedNglyc has OOF_ECE = 0.0883 > 0.08
        // (CalibrationExposure::Abstained), so Chow tiers MUST fail closed to AmbiguousAbstain
        // while preserving raw probability monotonicity and additivity.
        assert_eq!(exposed_nxt.tier, BayesianDecisionTier::AmbiguousAbstain);
        assert!(exposed_nxt.p_glycosylated > 0.80);
        assert!(
            (exposed_nxt.ost_evidence_terms.sum_log_odds() - exposed_nxt.ost_log_odds).abs()
                <= 1e-5
        );
        assert!(
            (exposed_nxt.p_glycosylated - exposed_nxt.p_ost_given_lumenal * exposed_nxt.p_lumenal)
                .abs()
                <= 1e-5
        );

        let buried_nxs = fuse_nglyc_site_occupancy(NglycBayesianInput {
            x_res: Residue::A,
            st_res: Residue::S,
            c_term_dist_aa: 150,
            steric_3d: Nglyc3dStericEvidence::Modeled3d {
                hse_up: 14,
                local_fold: Nglyc3dLocalFold::SecondaryStructureCore,
                disulfide_proximity: Nglyc3dDisulfideProximity::None,
            },
            p_lumenal: 0.98,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert_eq!(buried_nxs.tier, BayesianDecisionTier::AmbiguousAbstain);
        assert!(buried_nxs.p_glycosylated < 0.20);

        let mut prev_p = 1.0_f32;
        for hse in 0u8..=31 {
            let mk = |st_res| {
                fuse_nglyc_site_occupancy(NglycBayesianInput {
                    x_res: Residue::A,
                    st_res,
                    c_term_dist_aa: 120,
                    steric_3d: Nglyc3dStericEvidence::Modeled3d {
                        hse_up: hse,
                        local_fold: Nglyc3dLocalFold::CoilOrTurn,
                        disulfide_proximity: Nglyc3dDisulfideProximity::None,
                    },
                    p_lumenal: 0.95,
                    cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
                })
            };
            let cur_t = mk(Residue::T);
            let cur_s = mk(Residue::S);
            assert!(cur_t.p_glycosylated <= prev_p + 1e-6);
            assert!(cur_t.p_glycosylated >= cur_s.p_glycosylated);
            prev_p = cur_t.p_glycosylated;
        }
    }

    #[test]
    fn fuse_nglyc_abstains_on_borderline_lumenal_and_sanitizes_invalid_or_nan_inputs() {
        let abst = fuse_nglyc_site_occupancy(NglycBayesianInput {
            x_res: Residue::A,
            st_res: Residue::T,
            c_term_dist_aa: 150,
            steric_3d: Nglyc3dStericEvidence::Unmodeled1d,
            p_lumenal: 0.50,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert_eq!(abst.tier, BayesianDecisionTier::AmbiguousAbstain);

        let inv = fuse_nglyc_site_occupancy(NglycBayesianInput {
            x_res: Residue::P,
            st_res: Residue::T,
            c_term_dist_aa: 100,
            steric_3d: Nglyc3dStericEvidence::Unmodeled1d,
            p_lumenal: f32::NAN,
            cost_profile: DecisionCostProfile::LowCostInfoHint,
        });
        assert_eq!(inv.p_glycosylated, 0.0);
        assert_eq!(inv.p_ost_given_lumenal, 0.0);
        assert!(inv.p_lumenal.is_finite());
        assert_eq!(inv.tier, BayesianDecisionTier::ConfidentNegative);

        for profile in [
            DecisionCostProfile::HighFpCostWarningOrCrop,
            DecisionCostProfile::LowCostInfoHint,
        ] {
            let nan_lum = fuse_nglyc_site_occupancy(NglycBayesianInput {
                x_res: Residue::A,
                st_res: Residue::T,
                c_term_dist_aa: 150,
                steric_3d: Nglyc3dStericEvidence::Unmodeled1d,
                p_lumenal: f32::NAN,
                cost_profile: profile,
            });
            assert!(nan_lum.p_lumenal.is_finite() && nan_lum.p_glycosylated.is_finite());
            assert_eq!(nan_lum.tier, BayesianDecisionTier::AmbiguousAbstain);
        }
    }

    #[test]
    fn fuse_cofactor_additivity_monotonicity_apo_suppression_and_nan_fallback() {
        // 1. CofactorFusion has OOF_ECE = 1.0 > 0.08 (CalibrationExposure::Abstained), so
        //    classify_decision_tier MUST fail closed to AmbiguousAbstain while raw p_cofactor
        //    preserves exact log-odds additivity and monotonicity.
        let holo = fuse_cofactor_posterior(CofactorBayesianInput {
            pfam_eb_prior: Some(0.92),
            donor_shell_geometry: ApoDonorShellGeometryGrade::CanonicalVetted,
            pdb_holo: PdbHoloHomologEvidence {
                holo_hit_count: 3,
                max_seq_identity_pct: 95.0,
            },
            experimental_apo: ExperimentalApoEvidence::default(),
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert_eq!(holo.tier, BayesianDecisionTier::AmbiguousAbstain);
        assert!(holo.p_cofactor > 0.90);
        assert!((holo.evidence_terms.sum_log_odds() - holo.log_odds).abs() <= 1e-5);

        // 2. Monotonicity: increasing apo_hit_count decreases p_cofactor; increasing holo increases it
        let apo0 = fuse_cofactor_posterior(CofactorBayesianInput {
            pfam_eb_prior: Some(0.80),
            donor_shell_geometry: ApoDonorShellGeometryGrade::Unavailable,
            pdb_holo: PdbHoloHomologEvidence::default(),
            experimental_apo: ExperimentalApoEvidence {
                apo_hit_count: 0,
                max_seq_identity_pct: 98.0,
            },
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        let apo5 = fuse_cofactor_posterior(CofactorBayesianInput {
            pfam_eb_prior: Some(0.80),
            donor_shell_geometry: ApoDonorShellGeometryGrade::Unavailable,
            pdb_holo: PdbHoloHomologEvidence::default(),
            experimental_apo: ExperimentalApoEvidence {
                apo_hit_count: 5,
                max_seq_identity_pct: 98.0,
            },
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        assert!(apo5.p_cofactor < apo0.p_cofactor);
        assert!(apo5.p_cofactor <= 0.20);
        assert_eq!(apo5.tier, BayesianDecisionTier::AmbiguousAbstain);

        // 3. pfam_eb_prior = Some(NaN) falls back identically to None (proteome base 0.08, NEVER 0.50!)
        for profile in [
            DecisionCostProfile::HighFpCostWarningOrCrop,
            DecisionCostProfile::LowCostInfoHint,
        ] {
            let base = fuse_cofactor_posterior(CofactorBayesianInput {
                pfam_eb_prior: None,
                donor_shell_geometry: ApoDonorShellGeometryGrade::Unavailable,
                pdb_holo: PdbHoloHomologEvidence {
                    holo_hit_count: 2,
                    max_seq_identity_pct: f32::NAN,
                },
                experimental_apo: ExperimentalApoEvidence {
                    apo_hit_count: 2,
                    max_seq_identity_pct: f32::INFINITY,
                },
                cost_profile: profile,
            });
            let nan_prior = fuse_cofactor_posterior(CofactorBayesianInput {
                pfam_eb_prior: Some(f32::NAN),
                donor_shell_geometry: ApoDonorShellGeometryGrade::Unavailable,
                pdb_holo: PdbHoloHomologEvidence {
                    holo_hit_count: 2,
                    max_seq_identity_pct: f32::NAN,
                },
                experimental_apo: ExperimentalApoEvidence {
                    apo_hit_count: 2,
                    max_seq_identity_pct: f32::INFINITY,
                },
                cost_profile: profile,
            });
            assert_eq!(base, nan_prior);
            assert_eq!(nan_prior.tier, BayesianDecisionTier::AmbiguousAbstain);
            assert!(nan_prior.p_cofactor <= 0.10);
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
            assert!(policy.temperature > 0.0 && policy.temperature.is_finite());
            match policy.exposure {
                CalibrationExposure::Exposed => {
                    assert!(policy.held_out_ece <= CALIBRATION_ECE_EXPOSURE_CEILING);
                }
                CalibrationExposure::Abstained => {}
            }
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
            model_calibration_policy(BayesianModelFamily::SecretedNglyc).exposure,
            CalibrationExposure::Abstained
        );
        assert_eq!(
            model_calibration_policy(BayesianModelFamily::CofactorFusion).exposure,
            CalibrationExposure::Abstained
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
            hessa_tm1_dg_kcal: None,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        let sp_present = project_sp_vs_tm1_diagnostic_evidence(&sp_post, false);
        assert!(sp_present.posterior_probability.is_some_and(|p| p > 0.80));
        assert_eq!(sp_present.evidence_terms.len(), 2);

        let no_sp_post = fuse_n_term_sp_vs_tm1(NTermSpVsTm1Input {
            hmm: hmm_with(0.02, 0.05, None),
            hessa_tm1_dg_kcal: None,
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

        let nglyc = fuse_nglyc_site_occupancy(NglycBayesianInput {
            x_res: Residue::A,
            st_res: Residue::T,
            c_term_dist_aa: 120,
            steric_3d: Nglyc3dStericEvidence::Modeled3d {
                hse_up: 3,
                local_fold: Nglyc3dLocalFold::CoilOrTurn,
                disulfide_proximity: Nglyc3dDisulfideProximity::None,
            },
            p_lumenal: 0.90,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        let nglyc_ev = project_nglyc_diagnostic_evidence(&nglyc);
        assert!(nglyc_ev.posterior_probability.is_none());
        assert!((1..=MAX_DIAGNOSTIC_EVIDENCE_TERMS).contains(&nglyc_ev.evidence_terms.len()));

        let cof = fuse_cofactor_posterior(CofactorBayesianInput {
            pfam_eb_prior: Some(0.90),
            donor_shell_geometry: ApoDonorShellGeometryGrade::CanonicalVetted,
            pdb_holo: PdbHoloHomologEvidence {
                holo_hit_count: 3,
                max_seq_identity_pct: 92.0,
            },
            experimental_apo: ExperimentalApoEvidence::default(),
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        });
        let cof_ev = project_cofactor_diagnostic_evidence(&cof);
        assert!(cof_ev.posterior_probability.is_none());
        assert!((1..=MAX_DIAGNOSTIC_EVIDENCE_TERMS).contains(&cof_ev.evidence_terms.len()));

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
        // 1. TmHelix (T = 1.566174): ΔG = ±1.0 kcal/mol is AmbiguousAbstain (0.7382 / 0.2618),
        //    matching project_tm_helix_diagnostic_evidence verbatim.
        for dg in [-1.0_f32, 1.0_f32] {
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

        // 2. SpVsTm1 3-class multiclass temperature scaling (T = 1.098213) matches wire
        //    project_sp_vs_tm1_diagnostic_evidence bit-for-bit across Chow boundaries.
        let borderline = fuse_n_term_sp_vs_tm1(NTermSpVsTm1Input {
            hmm: hmm_with(0.50, 0.24, Some(22)),
            hessa_tm1_dg_kcal: None,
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

        // 3. Uncalibrated models (OOF_ECE > 0.08) fail closed to AmbiguousAbstain.
        for family in [
            BayesianModelFamily::SecretedNglyc,
            BayesianModelFamily::CofactorFusion,
        ] {
            let cal = calibrate_log_odds(family, RawLogOdds::new(8.0), false);
            assert_eq!(cal, CalibratedPosterior::Abstained);
            assert_eq!(
                classify_decision_tier(cal, DecisionCostProfile::LowCostInfoHint),
                BayesianDecisionTier::AmbiguousAbstain
            );
        }
    }

    #[test]
    fn pvtopo01_v2_nterm_evidence_preserves_type1_marginals_and_bypasses_signalp_temperature() {
        // 1. Type-I SP + TM1 (p_sp = 0.95, p_tm1 = 0.95): zero 1.0 - p_sp simplex crushing!
        let ev = NtermTopologyEvidence::from_pvtopo01_v2(
            0.95,
            0.95,
            Some(22),
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        assert_eq!(ev.source, NtermEvidenceSource::Pvtopo01V2);
        assert!((ev.p_sp - 0.95).abs() <= 1e-6);
        assert!((ev.p_tm1 - 0.95).abs() <= 1e-6);
        assert_eq!(ev.sp_tier, BayesianDecisionTier::ConfidentPositive);
        assert_eq!(ev.tm1_tier, BayesianDecisionTier::ConfidentPositive);

        // 2. Bypass SignalP-HMM T = 1.098213: p_sp = 0.80 stays 0.80 (NOT 0.7794!) and emits "pvtopo01_v2".
        let ev80 = NtermTopologyEvidence::from_pvtopo01_v2(
            0.80,
            0.05,
            Some(20),
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        let wire80 = project_nterm_topology_diagnostic_evidence(&ev80, false);
        let p_wire = wire80.posterior_probability.expect("PVTOPO01 v2 exposed");
        assert!(
            (p_wire - 0.80).abs() <= 1e-3,
            "PVTOPO01 v2 must not be double-tempered by SignalP-HMM T=1.0982: got {p_wire}"
        );
        assert_eq!(wire80.evidence_terms.len(), 1);
        assert_eq!(wire80.evidence_terms[0].source, "pvtopo01_v2");

        // 3. Pvtopo01V2Crf-tagged NTermSpVsTm1Posterior preserves exact +2.9444 nats on Type-I
        //    (0.95, 0.95) across both project_sp_vs_tm1 and project_sp_cys_retained (no 13.76-13.76=0 collapse!).
        let pv_post = NTermSpVsTm1Posterior::from_pvtopo01_v2(
            0.95,
            0.95,
            Some(22),
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        assert!(pv_post.is_pvtopo01_v2());
        assert!((pv_post.p_sp - 0.95).abs() <= 1e-6);
        assert!((pv_post.p_tm1_anchor - 0.95).abs() <= 1e-6);
        let wire_pv = project_sp_vs_tm1_diagnostic_evidence(&pv_post, false);
        assert!((wire_pv.posterior_probability.expect("pv") - 0.95).abs() <= 1e-3);
        assert_eq!(wire_pv.evidence_terms[0].source, "pvtopo01_v2");

        let sp_cys_pv = project_sp_cys_retained_diagnostic_evidence(&pv_post, 0.25, 19);
        assert_eq!(sp_cys_pv.evidence_terms[0].source, "pvtopo01_v2");
        let expected_leader = -logit_bernoulli_f64(0.95);
        assert!(
            (f64::from(sp_cys_pv.evidence_terms[0].delta_log_odds) - expected_leader).abs() <= 1e-2,
            "Expected leader_term ≈ {expected_leader:.3}, got {}",
            sp_cys_pv.evidence_terms[0].delta_log_odds
        );

        // 4. NaN fail-closed
        let nan_ev = NtermTopologyEvidence::from_pvtopo01_v2(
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
