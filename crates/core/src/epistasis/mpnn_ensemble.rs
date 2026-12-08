//! Canonical Scale-Equalized `MSA + ProteinMPNN` 3D Fitness Ensembling & Orphan `Mpnn3dOnly`
//! Scoring Single Source of Truth (`pvault_core::epistasis::mpnn_ensemble`,
//! `INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
//!
//! Shared identically between `pvault-audit` (construct fitness, batch construct leaderboard, and
//! windowed in-silico DMS) and external `ProteinGym` DMS evaluators to eliminate formula
//! drift across evaluation surfaces.

use super::batch_eval::{
    BatchSiteAnnotation, ParentAnchoredAxisScores, ScoredBatchEntrySpec, SiteTrackFrameSpan,
    UnscoredBatchEntrySpec, clean_zero_f32, compute_delta_mass_da_from_mono_with_redox,
    detect_batch_multi_mutant_mode, fallback_unscored_batch_status, median_f32_slice,
    monoisotopic_mass_da_for_residues, resolve_batch_site_annotation, scored_batch_rank_entry,
    sort_and_rank_batch_entries, subtract_finite_mpnn_nats, unscored_batch_rank_entry,
    validate_batch_construct_seqs,
};
use super::dms_scan::{
    effective_dms_top_k, finalize_dms_redox_cys_note, sort_truncate_and_rank_dms_singles,
    validate_dms_window_span,
};
use super::evaluator::{HoistedClusterEpistasisTable, HoistedWtEpistasisContext};
use super::indel_3d::{
    Indel3dAtomSite, Mpnn3dDeletionRequest, score_mpnn_3d_deletion_run, score_mpnn_3d_insertion_run,
};
use super::mutation_spec::ExplicitParentEditAlignment;
use super::parsers::{
    DisulfideBreakSite, PrimaryEditCandidate, PrimaryEditIndelKind, PrimaryEditSubStyle,
    PrimaryEditTracker, parse_labeled_construct_sequence_tolerant,
};
use super::site_context::{
    BatchEvalResult, BatchLeaderboardMeta, BatchOutlierKind, BatchVariantStatus,
    ConstructMutationEvent, PerResidue3dSiteTrack, Site1dFlags, event_hits_site_flag_with_offset,
    site_track_offset0_aligned,
};
use super::types::DisulfideRedoxState;
use super::types::{
    BatchRankingMode, ConstructBatchRankEntry, ConstructFitnessSummary, DmsSingleMutantEntry,
    DmsWindowTarget, EffectClassStructuralGuards, MutationalEffectClass,
    MutationalEffectClassInput, WindowedDmsReport, compute_pairwise_indel_consistent_identity,
    span0_from_inclusive,
};
use super::{
    EpistaticFitnessModel, FitnessSource, MIN_BATCH_PARENT_IDENTITY_PCT, canonical_aa_index,
};
use crate::biophysics::{
    TopologySpanKind, compute_soluble_core_crop_with_anchors, count_tm_helices_19,
};
use crate::types::{
    Construct, ConstructPos1, ConstructSpan1, FrameProjection, PolypeptideSlice, Residue, Span0,
    decode_predicted_plddt_q,
};

/// Minimum number of shared finite non-WT `(position, alt_aa)` positive-confidence pairs required
/// to estimate reliable scale-equalizing standard deviations (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`,
/// `INV-DMS-ADAPTIVE-MSA-MPNN-1`).
pub const MIN_MPNN_ENSEMBLE_SHARED_PAIRS: usize = 20;

/// Minimum summed structural confidence weight (`2.0`) required alongside
/// [`MIN_MPNN_ENSEMBLE_SHARED_PAIRS`] before calibrating $\alpha = \sigma_{\text{MSA}} / \sigma_{\text{MPNN}}$.
pub const MIN_MPNN_ENSEMBLE_WEIGHT_SUM: f64 = 2.0;

/// Minimum empirical standard deviation floor (`1e-6`) guarding against degenerate constant-landscape
/// division by zero when computing $\alpha = \sigma_{\text{MSA}} / \sigma_{\text{MPNN}}$.
pub const MIN_MPNN_ENSEMBLE_STD: f64 = 1e-6;

/// Closed 3-state outcome of evaluating a parent-relative `ProteinMPNN` substitution delta
/// (`row[alt_idx] - row[ref_idx]`, `INV-EPISTASIS-MPNN-REL-DDG-SSOT-4`).
///
/// Explicitly separates non-canonical residues (`U`/`O`/`B`/`Z`/`J`/`X`, which MUST abstain without
/// panicking or poisoning) from non-finite tensor corruption (`NaN`/`±Inf`, which MUST poison
/// fail-closed MPNN accumulators).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum MpnnRelativeDdg {
    Finite(f32),
    NonCanonicalResidue,
    NonFiniteTensor,
}

impl MpnnRelativeDdg {
    #[inline]
    #[must_use]
    pub(crate) const fn into_finite(self) -> Option<f32> {
        match self {
            Self::Finite(v) => Some(v),
            Self::NonCanonicalResidue | Self::NonFiniteTensor => None,
        }
    }
}

/// Evaluates the parent-relative `ProteinMPNN` `ddG` (`row[alt_idx] - row[ref_idx]`) for
/// `(ref_aa, alt_aa)` via the single-source-of-truth tri-state contract
/// (`INV-EPISTASIS-MPNN-REL-DDG-SSOT-4`).
#[inline]
#[must_use]
pub(crate) fn mpnn_relative_ddg(
    row: &[f32; 20],
    ref_aa: Residue,
    alt_aa: Residue,
) -> MpnnRelativeDdg {
    let (Some(ref_idx), Some(alt_idx)) = (canonical_aa_index(ref_aa), canonical_aa_index(alt_aa))
    else {
        return MpnnRelativeDdg::NonCanonicalResidue;
    };
    let ref_v = row[ref_idx];
    let alt_v = row[alt_idx];
    if !ref_v.is_finite() || !alt_v.is_finite() {
        return MpnnRelativeDdg::NonFiniteTensor;
    }
    let delta = alt_v - ref_v;
    if delta.is_finite() {
        MpnnRelativeDdg::Finite(delta)
    } else {
        MpnnRelativeDdg::NonFiniteTensor
    }
}

/// Hoisted per-column reference baseline lookup for 20-AA inner DMS loops
/// (`INV-EPISTASIS-MPNN-REL-DDG-SSOT-4`).
#[inline]
#[must_use]
pub(crate) fn mpnn_row_ref_baseline(row: &[f32; 20], ref_aa: Residue) -> MpnnRelativeDdg {
    let Some(ref_idx) = canonical_aa_index(ref_aa) else {
        return MpnnRelativeDdg::NonCanonicalResidue;
    };
    let ref_v = row[ref_idx];
    if ref_v.is_finite() {
        MpnnRelativeDdg::Finite(ref_v)
    } else {
        MpnnRelativeDdg::NonFiniteTensor
    }
}

/// Computes `row[alt_idx] - ref_ddg` given a pre-validated finite `ref_ddg` from
/// [`mpnn_row_ref_baseline`].
#[inline]
#[must_use]
pub(crate) fn mpnn_relative_ddg_from_baseline(
    row: &[f32; 20],
    ref_ddg: f32,
    alt_idx: usize,
) -> MpnnRelativeDdg {
    if !ref_ddg.is_finite() {
        return MpnnRelativeDdg::NonFiniteTensor;
    }
    let Some(&alt_v) = row.get(alt_idx) else {
        return MpnnRelativeDdg::NonCanonicalResidue;
    };
    if !alt_v.is_finite() {
        return MpnnRelativeDdg::NonFiniteTensor;
    }
    let delta = alt_v - ref_ddg;
    if delta.is_finite() {
        MpnnRelativeDdg::Finite(delta)
    } else {
        MpnnRelativeDdg::NonFiniteTensor
    }
}

/// Minimum fraction (`50%`) of MSA-aligned reference positions mapped onto the 3D template required
/// before activating [`FitnessSource::MsaPlusMpnn3d`].
pub const MIN_MPNN_3D_COVERAGE_FRAC: f32 = 0.50;

/// Canonical Hopf et al. (2017) evolutionary saturation scale (`N_0 = 64.0`, matching
/// [`super::MIN_EPISTASIS_PAIRWISE_NEFF`]) governing smooth Michaelis-Menten MSA depth saturation
/// $f_{\text{depth}}(N_{\text{eff}})$.
pub const ADAPTIVE_FUSION_NEFF_HALF_SAT: f32 = super::MIN_EPISTASIS_PAIRWISE_NEFF;

/// Rost (1999) twilight-zone sequence-identity midpoint (`u_0 = 0.25`) governing the normalized
/// Hill-4 twilight-zone attenuation factor `g_Rost(u)` inside [`MsaFusionContext::reliability`]
/// (`INV-MSA-POOL-QUALITY-1`).
pub const ADAPTIVE_FUSION_ROST_TWILIGHT_ID: f32 = 0.25;

/// `AlphaFold2` globular fold confidence midpoint (`pLDDT = 70.0`, Jumper et al. 2021).
const ADAPTIVE_FUSION_PLDDT_MIDPOINT: f64 = 70.0;

/// Smooth logistic temperature (`10.0` pLDDT units) across the `AlphaFold2` `[50, 90]` transition band.
const ADAPTIVE_FUSION_PLDDT_TEMP: f64 = 10.0;

/// Structural confidence factor for hyper-mobile crystallographic loops (`Carugo & Argos 1997`:
/// `z > 3.5 && B >= 80.0 Å²`).
const ADAPTIVE_FUSION_EXP_MOBILE_CONF: f32 = 0.25;

/// Minimum contiguous Kabsch–Sander DSSP coil run length (`> 5 aa`, `ESCOTT`, Tekpinar et al. 2024)
/// above which single-chain `ProteinMPNN` is smoothly down-weighted strictly on experimental PDB /
/// NMR templates lacking `pLDDT` (`INV-3D-ESCOTT-PATCH-CV-1`).
pub const ADAPTIVE_FUSION_LONG_COIL_MIN_LEN: u8 = 5;

/// Smooth exponential relaxation length (`5.0 aa`) controlling how rapidly experimental long-coil
/// structural confidence decays from `1.0` at `L = 5` toward [`ADAPTIVE_FUSION_EXP_MOBILE_CONF`].
const ADAPTIVE_FUSION_LONG_COIL_DECAY_LEN: f64 = 5.0;

/// Poisson hemisphere ray-occlusion decay scale (`6.0` upper-hemisphere $C_\alpha$ neighbors,
/// matching Hamelryck 2005 empirical $10\text{ \AA}$ `HSE-up` to $1 - \text{RSA}$ calibration)
/// mapping `HSE-up` onto the smooth 3D burial fraction $\beta(h) = 1 - \exp(-h / 6.0) \in [0, 1)$.
const ADAPTIVE_FUSION_HSE_DECAY: f32 = 6.0;

/// Exposed-surface floor (`0.10`) of the normalized 3D burial prior $b_{\text{burial}}(h)$.
const ADAPTIVE_FUSION_BURIAL_MIN: f32 = 0.10;

/// Deep hydrophobic-core ceiling (`1.00`) of the normalized 3D burial prior $b_{\text{burial}}(h)$.
const ADAPTIVE_FUSION_BURIAL_MAX: f32 = 1.00;

/// `RSALOR` (Tsishyn et al. 2025) solvent-accessibility attenuation strength ($\theta = 0.75$)
/// modulating non-conserved exposed MSA log-odds by
/// $\rho_{\text{RSALOR}}(h, C) = 1 - \theta \cdot \exp(-h / 6.0) \cdot (1 - r_{\text{MSA}} C^2) \in [0.25, 1.00]$.
const RSALOR_RSA_ATTENUATION: f32 = 0.75;

/// Lipid-bilayer mismatch attenuation (`0.55`) applied to single-chain aqueous `ProteinMPNN` inside
/// Hessa et al. (2007) detected transmembrane $\alpha$-helices (`INV-DMS-ADAPTIVE-MSA-MPNN-1`).
const ADAPTIVE_FUSION_TM_ATTENUATION: f32 = 0.55;

/// Maximum isolated-monomer partner-omission floor (`0.35`) for single-chain `ProteinMPNN` at
/// verified `PV3DASM2` Biological Assembly 1 inter-chain oligomeric interfaces (`<= 8.0 Å` $C_\alpha$/$C_\beta$
/// partner contact; `INV-MPNN-SITE-GATE-MULTINOISE-1`).
///
/// Applied smoothly in proportion to exposed monomer surface fraction $(1 - \beta_{\text{eff}})$
/// and MSA reliability $r_{\text{MSA}}$ via
/// $m_{\text{iface}} = 1 - (1 - 0.35) \cdot r_{\text{MSA}} \cdot (1 - \beta_{\text{eff}}) \in [0.35, 1.0]$,
/// preserving buried hydrophobic monomer cores ($\beta_{\text{eff}} \to 1$) and shallow/orphan
/// folding stability ($r_{\text{MSA}} \to 0$) while strongly attenuating exposed missing-partner
/// surface bias whenever deep evolutionary conservation resolves the oligomeric interface.
pub const ADAPTIVE_FUSION_OLIGOMER_INTERFACE_ATTENUATION: f32 = 0.35;

/// Sublinear coalescent-branch scale (`1.0`) mapping `sqrt(sampled_rows)` of
/// `INV-GEMME-VIRAL-ACTIVATION-10` GEMME-active conserved/viral clades onto effective fusion depth
/// $N_{\text{fusion}} = \max(\text{clean\_neff},\; c_{\text{viral}} \cdot \sqrt{\text{sampled\_rows}})$
/// (`<= 32.0` at `sampled_rows = 1024`; `INV-MPNN-SITE-GATE-MULTINOISE-1`), rescuing collapsed viral
/// clades (`eff_neff = 1..3`) while leaving medium/deep MSAs (`eff_neff >= 32`) `0.0 ULP` unchanged.
pub const ADAPTIVE_FUSION_VIRAL_CLADE_SQRT_SCALE: f32 = 1.0;

/// Strictly monotonic structural gap-open penalty (bits) for orphan `Mpnn3dOnly` indels.
pub const MPNN_3D_GAP_OPEN_BITS: f32 = -1.0;

/// Structural gap-extension penalty (bits/residue) for coil/exposed deletions and internal insertions
/// in orphan `Mpnn3dOnly` scoring.
pub const MPNN_3D_COIL_EXTEND_BITS: f32 = -0.5;

/// Structural gap-extension penalty (bits/residue) for buried DSSP-core (`HSE-up > 12`, Helix/Sheet)
/// deletions in orphan `Mpnn3dOnly` scoring.
pub const MPNN_3D_CORE_DEL_EXTEND_BITS: f32 = -2.0;

/// Single-site buried-core structural collapse threshold (`<= -3.5` bits $\approx -2.43$ nats,
/// $\ge 11.3\times$ structural probability drop) permitting unanchored `Mpnn3dOnly` escalation on
/// `90%..100%`-ID `.p3d` matches (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
pub const MPNN_3D_UNANCHORED_CORE_SITE_BITS: f32 = -3.5;

/// Minimum aligned identity (`50%`) and coverage (`50%`) required in orphan `Mpnn3dOnly` batch
/// ranking before classifying a candidate as an unaligned outlier.
const MPNN_3D_BATCH_MIN_ID_AND_COV_PCT: f32 = 50.0;

/// Compact 1-byte optional unit-interval scalar (`[0.0, 1.0]` quantized linearly across `0..=254`,
/// sentinel `255` = `NONE`, `INV-3D-ESCOTT-PATCH-CV-1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct OptionalUnitQ8(u8);

const _: () = assert!(core::mem::size_of::<OptionalUnitQ8>() == 1);

impl Default for OptionalUnitQ8 {
    #[inline]
    fn default() -> Self {
        Self::NONE
    }
}

impl OptionalUnitQ8 {
    /// Absent / unannotated sentinel (`255`), preserving exact `RM-153` fallback semantics.
    pub const NONE: Self = Self(u8::MAX);

    /// Quantizes a finite scalar in `[0.0, 1.0]` to `0..=254` (`0 -> 0.0`, `254 -> 1.0`),
    /// failing closed to [`Self::NONE`] on non-finite (`NaN`/`±Inf`) inputs.
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Clamped value in [0.0, 1.0] * 254.0 rounds strictly into 0..=254 < u8::MAX"
    )]
    pub fn from_unit_f32(val: f32) -> Self {
        if !val.is_finite() {
            return Self::NONE;
        }
        Self((val.clamp(0.0, 1.0) * 254.0).round() as u8)
    }

    /// Decodes the stored unit-interval scalar, returning `None` when [`Self::NONE`].
    #[inline]
    #[must_use]
    pub fn get(self) -> Option<f32> {
        (self.0 < u8::MAX).then(|| f32::from(self.0) / 254.0)
    }

    /// Returns `true` when a quantized value is present (`!= 255`).
    #[inline]
    #[must_use]
    pub const fn is_some(self) -> bool {
        self.0 < u8::MAX
    }

    /// Returns `true` when unannotated (`== 255`).
    #[inline]
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == u8::MAX
    }
}

/// Closed 4-variant per-residue 3D coordinate reliability ADT (`2 B`,
/// `INV-DMS-ADAPTIVE-MSA-MPNN-1`, `INV-3D-ESCOTT-PATCH-CV-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SiteStructuralConfidence {
    /// Predicted structure (`AlphaFold2` / `ESMFold`) raw `pLDDT` byte (`0..=100` valid; `> 100`
    /// sentinel decodes via [`decode_predicted_plddt_q`] to fail-closed `c_3D = 0.0`).
    PredictedPlddt(u8),
    /// Well-ordered experimental crystal, cryo-EM, or unannotated NMR coordinate frame (`c_3D = 1.0`).
    ExperimentalOrdered,
    /// Hyper-mobile crystallographic loop (`Carugo & Argos 1997`: `z > 3.5 && B >= 80.0 Å²`, `c_3D = 0.25`).
    ExperimentalMobile,
    /// Contiguous `> 5 aa` Kabsch–Sander DSSP coil (`Loop | Turn`) segment strictly on an
    /// experimental PDB / NMR template lacking `pLDDT` (`ESCOTT`, Tekpinar et al. 2024;
    /// `INV-3D-ESCOTT-PATCH-CV-1`), storing saturated contiguous coil run length (`u8`).
    ExperimentalLongCoil(u8),
}

const _: () = assert!(core::mem::size_of::<SiteStructuralConfidence>() == 2);

impl SiteStructuralConfidence {
    /// Evaluates the smooth, strictly monotonic structural confidence factor $c_{\text{3D}} \in [0, 1]$
    /// (`Jumper et al. 2021`; `Carugo & Argos 1997`; `Tekpinar et al. 2024`).
    ///
    /// Decodes [`Self::PredictedPlddt`] strictly via [`decode_predicted_plddt_q`] so any raw byte
    /// `> 100` (including `UNANNOTATED_PLDDT_SENTINEL = 255`) deterministically returns `0.0`.
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Normalized logistic and exponential decay ratios lie strictly in [0.0, 1.0] and fit exactly in f32"
    )]
    pub fn confidence_factor(self) -> f32 {
        match self {
            Self::ExperimentalOrdered => 1.0,
            Self::ExperimentalMobile => ADAPTIVE_FUSION_EXP_MOBILE_CONF,
            Self::ExperimentalLongCoil(run_len) => {
                if run_len <= ADAPTIVE_FUSION_LONG_COIL_MIN_LEN {
                    return 1.0;
                }
                let excess = f64::from(run_len - ADAPTIVE_FUSION_LONG_COIL_MIN_LEN);
                let c_min = f64::from(ADAPTIVE_FUSION_EXP_MOBILE_CONF);
                let c =
                    c_min + (1.0 - c_min) * (-excess / ADAPTIVE_FUSION_LONG_COIL_DECAY_LEN).exp();
                (c as f32).clamp(ADAPTIVE_FUSION_EXP_MOBILE_CONF, 1.0)
            }
            Self::PredictedPlddt(raw_q) => {
                let Some(p_u8) = decode_predicted_plddt_q(raw_q) else {
                    return 0.0;
                };
                if p_u8 == 0 {
                    return 0.0;
                }
                if p_u8 == 100 {
                    return 1.0;
                }
                let sig = |x: f64| {
                    1.0 / (1.0
                        + (-(x - ADAPTIVE_FUSION_PLDDT_MIDPOINT) / ADAPTIVE_FUSION_PLDDT_TEMP)
                            .exp())
                };
                let s0 = sig(0.0);
                let s100 = sig(100.0);
                let norm = (sig(f64::from(p_u8)) - s0) / (s100 - s0);
                (norm as f32).clamp(0.0, 1.0)
            }
        }
    }
}

/// Closed 2-variant indicator of whether 3D inverse-folding scores on a chain came from aqueous
/// `ProteinMPNN` (requiring the legacy `0.55×` lipid-mismatch attenuation on TM helices) or from
/// transmembrane-conditioned `MembraneMPNN` (`1.0×` native lipid-bilayer prior; `INV-MPNN-MEMBRANE-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MpnnMembranePriorMode {
    /// Aqueous `ProteinMPNN` (`v_48_020` / `v_48_002`) fallback: retains `0.55×` TM attenuation.
    #[default]
    AqueousFallback = 0,
    /// Transmembrane-conditioned `MembraneMPNN` (`per_residue_label_membrane_mpnn`): removes
    /// legacy `0.55×` aqueous-mismatch penalty on TM helices (`m_tm = 1.0`).
    MembraneConditioned = 1,
}

const _: () = assert!(core::mem::size_of::<MpnnMembranePriorMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MpnnMembranePriorMode>>() == 1);

/// Closed 2-variant indicator of whether 3D inverse-folding scores on a chain were conditioned on
/// isolated single-chain monomer coordinates or true multi-chain `PV3DASM2` Biological Assembly 1
/// partner backbones (`INV-MPNN-MULTICHAIN-ASM-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MpnnComplexConditioningMode {
    /// Isolated single-chain (monomeric) MPNN fallback: retains `RM-162`'s Bayesian `m_iface`
    /// attenuation at verified `PV3DASM2` oligomeric interfaces.
    #[default]
    MonomericFallback = 0,
    /// Multi-chain `PV3DASM2` Biological Assembly 1 partner-conditioned MPNN (`<= 15.0 Å` $C_\alpha$
    /// partner backbones physically present in the encoder/decoder): lifts the isolated-monomer
    /// partner-omission penalty (`m_iface = 1.0`).
    BioAssemblyComplex = 1,
}

const _: () = assert!(core::mem::size_of::<MpnnComplexConditioningMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MpnnComplexConditioningMode>>() == 1);

/// Cohesive 2-byte inverse-folding conditioning provenance carried from MPNN inference into
/// [`SiteFusionReliability`] (`INV-MPNN-MEMBRANE-1`, `INV-MPNN-MULTICHAIN-ASM-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MpnnConditioningProvenance {
    pub membrane_prior: MpnnMembranePriorMode,
    pub complex_conditioning: MpnnComplexConditioningMode,
}

const _: () = assert!(core::mem::size_of::<MpnnConditioningProvenance>() == 2);

impl MpnnConditioningProvenance {
    /// Default isolated aqueous monomeric provenance (`AqueousFallback` + `MonomericFallback`).
    pub const MONOMERIC_AQUEOUS: Self = Self {
        membrane_prior: MpnnMembranePriorMode::AqueousFallback,
        complex_conditioning: MpnnComplexConditioningMode::MonomericFallback,
    };

    /// Constructs provenance explicitly from both closed conditioning modes.
    #[inline]
    #[must_use]
    pub const fn new(
        membrane_prior: MpnnMembranePriorMode,
        complex_conditioning: MpnnComplexConditioningMode,
    ) -> Self {
        Self {
            membrane_prior,
            complex_conditioning,
        }
    }
}

/// Complete commutative 16-state `2 × 2 × 2 × 2` Boolean lattice over per-residue transmembrane
/// helix, `PV3DASM2` Biological Assembly 1 oligomeric interface, [`MpnnMembranePriorMode`], and
/// [`MpnnComplexConditioningMode`] context (`1 B`, `size_of::<Option<Self>>() == 1`,
/// `INV-MPNN-SITE-GATE-MULTINOISE-1`, `INV-MPNN-MEMBRANE-1`, `INV-MPNN-MULTICHAIN-ASM-1`).
///
/// Bit layout (always non-zero via sentinel bit `0x80` for `Option` niche optimization):
/// - `0x80`: non-zero sentinel bit (always set)
/// - `0x01`: transmembrane $\alpha$-helix (`Hessa et al. 2007`)
/// - `0x02`: `PV3DASM2` Biological Assembly 1 oligomeric interface (`<= 8.0 Å` $C_\alpha$/$C_\beta$)
/// - `0x04`: `MpnnMembranePriorMode::MembraneConditioned`
/// - `0x08`: `MpnnComplexConditioningMode::BioAssemblyComplex`
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SiteMembraneContext(core::num::NonZeroU8);

const _: () = assert!(core::mem::size_of::<SiteMembraneContext>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SiteMembraneContext>>() == 1);

impl Default for SiteMembraneContext {
    #[inline]
    fn default() -> Self {
        Self::SOLUBLE
    }
}

impl SiteMembraneContext {
    const SENTINEL_BIT: u8 = 0x80;
    const TM_BIT: u8 = 0x01;
    const OLIGOMER_IFACE_BIT: u8 = 0x02;
    const MEMBRANE_MPNN_BIT: u8 = 0x04;
    const COMPLEX_COND_BIT: u8 = 0x08;

    #[inline]
    const fn from_bits_unchecked_nonzero(bits: u8) -> Self {
        match core::num::NonZeroU8::new(bits | Self::SENTINEL_BIT) {
            Some(nz) => Self(nz),
            None => unreachable!(),
        }
    }

    /// Aqueous globular/soluble residue under monomeric aqueous fallback.
    pub const SOLUBLE: Self = Self::from_bits_unchecked_nonzero(0);

    /// Transmembrane $\alpha$-helix residue (non-interface) under monomeric aqueous fallback.
    pub const TRANSMEMBRANE_HELIX: Self = Self::from_bits_unchecked_nonzero(Self::TM_BIT);

    /// Soluble residue at a verified `PV3DASM2` Biological Assembly 1 oligomeric interface
    /// under monomeric aqueous fallback.
    pub const SOLUBLE_OLIGOMER_INTERFACE: Self =
        Self::from_bits_unchecked_nonzero(Self::OLIGOMER_IFACE_BIT);

    /// Transmembrane $\alpha$-helix residue at a verified `PV3DASM2` Biological Assembly 1
    /// oligomeric interface under monomeric aqueous fallback.
    pub const TRANSMEMBRANE_OLIGOMER_INTERFACE: Self =
        Self::from_bits_unchecked_nonzero(Self::TM_BIT | Self::OLIGOMER_IFACE_BIT);

    /// Constructs a [`SiteMembraneContext`] directly from its 4 orthogonal lattice dimensions.
    #[inline]
    #[must_use]
    pub const fn from_parts(
        is_tm: bool,
        is_oligomer_iface: bool,
        provenance: MpnnConditioningProvenance,
    ) -> Self {
        let mut bits = Self::SENTINEL_BIT;
        if is_tm {
            bits |= Self::TM_BIT;
        }
        if is_oligomer_iface {
            bits |= Self::OLIGOMER_IFACE_BIT;
        }
        if matches!(
            provenance.membrane_prior,
            MpnnMembranePriorMode::MembraneConditioned
        ) {
            bits |= Self::MEMBRANE_MPNN_BIT;
        }
        if matches!(
            provenance.complex_conditioning,
            MpnnComplexConditioningMode::BioAssemblyComplex
        ) {
            bits |= Self::COMPLEX_COND_BIT;
        }
        Self::from_bits_unchecked_nonzero(bits)
    }

    /// Returns `true` iff this residue lies inside a detected transmembrane $\alpha$-helix.
    #[inline]
    #[must_use]
    pub const fn is_transmembrane(self) -> bool {
        (self.0.get() & Self::TM_BIT) != 0
    }

    /// Returns `true` iff this residue sits at a verified `PV3DASM2` Biological Assembly 1 oligomeric interface.
    #[inline]
    #[must_use]
    pub const fn is_oligomer_interface(self) -> bool {
        (self.0.get() & Self::OLIGOMER_IFACE_BIT) != 0
    }

    /// Returns the inverse-folding membrane prior provenance for this site.
    #[inline]
    #[must_use]
    pub const fn prior_mode(self) -> MpnnMembranePriorMode {
        if (self.0.get() & Self::MEMBRANE_MPNN_BIT) != 0 {
            MpnnMembranePriorMode::MembraneConditioned
        } else {
            MpnnMembranePriorMode::AqueousFallback
        }
    }

    /// Returns the inverse-folding multi-chain complex conditioning provenance for this site.
    #[inline]
    #[must_use]
    pub const fn complex_conditioning(self) -> MpnnComplexConditioningMode {
        if (self.0.get() & Self::COMPLEX_COND_BIT) != 0 {
            MpnnComplexConditioningMode::BioAssemblyComplex
        } else {
            MpnnComplexConditioningMode::MonomericFallback
        }
    }

    /// Returns both inverse-folding conditioning modes as a cohesive [`MpnnConditioningProvenance`].
    #[inline]
    #[must_use]
    pub const fn provenance(self) -> MpnnConditioningProvenance {
        MpnnConditioningProvenance {
            membrane_prior: self.prior_mode(),
            complex_conditioning: self.complex_conditioning(),
        }
    }

    /// Single source of truth for the transmembrane MPNN attenuation multiplier
    /// (`INV-MPNN-MEMBRANE-1`): returns `aqueous_attenuation` (`0.55`) iff the residue lies in a
    /// TM helix scored under [`MpnnMembranePriorMode::AqueousFallback`], and `1.0` otherwise.
    #[inline]
    #[must_use]
    pub const fn tm_mpnn_attenuation_factor(self, aqueous_attenuation: f32) -> f32 {
        if self.is_transmembrane()
            && matches!(self.prior_mode(), MpnnMembranePriorMode::AqueousFallback)
        {
            aqueous_attenuation
        } else {
            1.0
        }
    }

    /// Idempotent lattice join upgrading `self` with transmembrane $\alpha$-helix provenance
    /// without clobbering any orthogonal bits.
    #[inline]
    #[must_use]
    pub const fn with_transmembrane(self) -> Self {
        Self::from_bits_unchecked_nonzero(self.0.get() | Self::TM_BIT)
    }

    /// Idempotent lattice join upgrading `self` with `PV3DASM2` Biological Assembly 1 oligomeric
    /// interface provenance without clobbering any orthogonal bits.
    #[inline]
    #[must_use]
    pub const fn with_oligomer_interface(self) -> Self {
        Self::from_bits_unchecked_nonzero(self.0.get() | Self::OLIGOMER_IFACE_BIT)
    }

    /// Idempotent lattice join upgrading `self` to [`MpnnMembranePriorMode::MembraneConditioned`]
    /// without clobbering any orthogonal bits (`INV-MPNN-MEMBRANE-1`).
    #[inline]
    #[must_use]
    pub const fn with_membrane_mpnn_prior(self) -> Self {
        Self::from_bits_unchecked_nonzero(self.0.get() | Self::MEMBRANE_MPNN_BIT)
    }

    /// Idempotent lattice join upgrading `self` to [`MpnnComplexConditioningMode::BioAssemblyComplex`]
    /// without clobbering any orthogonal bits (`INV-MPNN-MULTICHAIN-ASM-1`).
    #[inline]
    #[must_use]
    pub const fn with_complex_conditioning(self) -> Self {
        Self::from_bits_unchecked_nonzero(self.0.get() | Self::COMPLEX_COND_BIT)
    }

    /// Idempotent lattice join applying both dimensions of `provenance` without clobbering
    /// transmembrane or oligomeric-interface bits.
    #[inline]
    #[must_use]
    pub const fn with_provenance(self, provenance: MpnnConditioningProvenance) -> Self {
        let mut bits = self.0.get();
        if matches!(
            provenance.membrane_prior,
            MpnnMembranePriorMode::MembraneConditioned
        ) {
            bits |= Self::MEMBRANE_MPNN_BIT;
        }
        if matches!(
            provenance.complex_conditioning,
            MpnnComplexConditioningMode::BioAssemblyComplex
        ) {
            bits |= Self::COMPLEX_COND_BIT;
        }
        Self::from_bits_unchecked_nonzero(bits)
    }
}

/// Compact per-atom 3D structural reliability descriptor (`6 B`, aligned 1:1 with `mpnn_ddg_nats`,
/// `INV-DMS-ADAPTIVE-MSA-MPNN-1`, `INV-3D-ESCOTT-PATCH-CV-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SiteFusionReliability {
    /// Outward upper-hemisphere $10.0\text{ \AA}$ $C_\alpha$ neighbor count (`HSE-up`, Hamelryck 2005).
    pub hse_up: u8,
    /// Per-residue 3D coordinate confidence provenance.
    pub confidence: SiteStructuralConfidence,
    /// Per-residue lipid-bilayer context.
    pub membrane: SiteMembraneContext,
    /// Optional $12.0\text{ \AA}$ $C_\alpha$ Circular Variance (`CV_i` in `[0, 1]`, `Mezei 2003`;
    /// `JET2`, Laine & Carbone 2015; `ESCOTT`, Tekpinar et al. 2024).
    pub circular_variance: OptionalUnitQ8,
    /// Optional $8.0\text{ \AA}$ surface-only 3D conserved patch score (`PC_i` in `[0, 1]`,
    /// `JET2`, Laine & Carbone 2015; `ESCOTT`, Tekpinar et al. 2024).
    pub patch_conservation: OptionalUnitQ8,
}

const _: () = assert!(core::mem::size_of::<SiteFusionReliability>() == 6);

impl SiteFusionReliability {
    /// Neutral mid-burial, ordered, soluble fallback used when per-site 3D metadata is omitted (`None`).
    pub const NEUTRAL: Self = Self {
        hse_up: 12,
        confidence: SiteStructuralConfidence::ExperimentalOrdered,
        membrane: SiteMembraneContext::SOLUBLE,
        circular_variance: OptionalUnitQ8::NONE,
        patch_conservation: OptionalUnitQ8::NONE,
    };

    /// Maximally solvent-exposed, zero-3D-confidence descriptor representing an unmodeled
    /// intrinsically disordered residue (missing coordinates in a partial 3D crystal/cryo-EM
    /// template inside an active `MsaPlusMpnn3d` model; `INV-KI08-IDR-FUSION-SCALE-1`).
    ///
    /// Physically identical to the continuous `pLDDT -> 0+, HSE-up -> 0` boundary of an `AlphaFold2`
    /// disordered tail: `burial_fraction() == 0.0`, `c_3d == 0.0`, `w_mpnn == 0.0`,
    /// `epi_fold_confidence() == 0.0`, and `rsalor_msa_scale(msa, C) == 0.25 + 0.75 * r_MSA * C^2`.
    pub const UNMODELED_DISORDERED: Self = Self {
        hse_up: 0,
        confidence: SiteStructuralConfidence::PredictedPlddt(0),
        membrane: SiteMembraneContext::SOLUBLE,
        circular_variance: OptionalUnitQ8::NONE,
        patch_conservation: OptionalUnitQ8::NONE,
    };

    /// Evaluates the continuous 3D fold-confidence factor in `[0.0, 1.0]` governing long-range
    /// epistatic coupling weight (`INV-KI08-IDR-FUSION-SCALE-1`, Jumper et al. 2021, Piovesan et al.
    /// 2022):
    /// - `1.0` on all experimental structures (`ExperimentalOrdered`, `ExperimentalMobile`,
    ///   `ExperimentalLongCoil`) and unannotated predicted sentinels (`raw_q > 100`, fail-closed).
    /// - `self.confidence.confidence_factor()` in `[0.0, 1.0]` on valid `PredictedPlddt(0..=100)`,
    ///   smoothly driving disordered low-`pLDDT` ribbons toward `0.0` at `pLDDT -> 0+` in exact
    ///   $C^0$ continuity with [`Self::UNMODELED_DISORDERED`].
    #[inline]
    #[must_use]
    pub fn epi_fold_confidence(self) -> f32 {
        match self.confidence {
            SiteStructuralConfidence::PredictedPlddt(raw_q) => {
                if decode_predicted_plddt_q(raw_q).is_none() {
                    1.0
                } else {
                    self.confidence.confidence_factor()
                }
            }
            SiteStructuralConfidence::ExperimentalOrdered
            | SiteStructuralConfidence::ExperimentalMobile
            | SiteStructuralConfidence::ExperimentalLongCoil(_) => 1.0,
        }
    }

    /// Evaluates the continuous 3D burial fraction `beta_eff(h_i, CV_i)` in `[0, 1]`,
    /// modulating Hamelryck (2005) directional `HSE-up` burial `beta_HSE(h) = 1 - exp(-h / 6.0)`
    /// by Mezei (2003) / `ESCOTT` `12.0 Å` isotropic Circular Variance (`CV_i`):
    /// `beta_eff = beta_HSE(h) * (0.65 + 0.35 * CV_i)`.
    ///
    /// Multiplicative modulation prevents 1D backbone symmetry cancellation (`CV_i -> 1` on
    /// exposed extended tails or isolated straight helices where `HSE-up ~ 0`) from fabricating
    /// core burial, while cleanly separating convex exposed protrusions (`CV_i ~ 0.3`) from deep
    /// concave catalytic clefts (`CV_i ~ 0.85`) and buried hydrophobic cores (falling back
    /// bit-identically to `beta_HSE(h)` when `circular_variance == NONE`).
    #[inline]
    #[must_use]
    pub fn burial_fraction(self) -> f32 {
        let h = f32::from(self.hse_up);
        let beta_hse = (1.0 - (-h / ADAPTIVE_FUSION_HSE_DECAY).exp()).clamp(0.0, 1.0);
        match self.circular_variance.get() {
            Some(cv) => (beta_hse * (0.65 + 0.35 * cv)).clamp(0.0, 1.0),
            None => beta_hse,
        }
    }

    /// Evaluates depth-weighted effective site conservation
    /// `C_eff(i, c) = r_MSA * max(C(c), PC_i)^2` in `[0, 1]`,
    /// preserving single-column catalytic conservation without dilution while protecting rim
    /// residues inside spatially conserved `8.0 Å` 3D surface patches (`INV-3D-ESCOTT-PATCH-CV-1`).
    #[inline]
    #[must_use]
    fn effective_conservation_with_patch(
        self,
        msa: MsaFusionContext,
        col_conservation: f32,
    ) -> f32 {
        let c_col = if col_conservation.is_finite() && col_conservation > 0.0 {
            col_conservation.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let c_site = match self.patch_conservation.get() {
            Some(pc) => c_col.max(pc),
            None => c_col,
        };
        if c_site <= 0.0 {
            return 0.0;
        }
        (msa.reliability() * (c_site * c_site)).clamp(0.0, 1.0)
    }

    /// Returns `true` iff this residue sits at a verified `PV3DASM2` Biological Assembly 1 oligomeric interface.
    #[inline]
    #[must_use]
    pub const fn is_oligomer_interface(self) -> bool {
        self.membrane.is_oligomer_interface()
    }

    /// Returns a copy of `self` upgraded with `PV3DASM2` Biological Assembly 1 oligomeric interface provenance.
    #[inline]
    #[must_use]
    pub const fn with_oligomer_interface(mut self) -> Self {
        self.membrane = self.membrane.with_oligomer_interface();
        self
    }

    /// Returns a copy of `self` upgraded to [`MpnnMembranePriorMode::MembraneConditioned`].
    #[inline]
    #[must_use]
    pub const fn with_membrane_mpnn_prior(mut self) -> Self {
        self.membrane = self.membrane.with_membrane_mpnn_prior();
        self
    }

    /// Returns a copy of `self` upgraded to [`MpnnComplexConditioningMode::BioAssemblyComplex`].
    #[inline]
    #[must_use]
    pub const fn with_complex_conditioning(mut self) -> Self {
        self.membrane = self.membrane.with_complex_conditioning();
        self
    }

    /// Returns a copy of `self` upgraded with both dimensions of `provenance`.
    #[inline]
    #[must_use]
    pub const fn with_provenance(mut self, provenance: MpnnConditioningProvenance) -> Self {
        self.membrane = self.membrane.with_provenance(provenance);
        self
    }

    /// Evaluates the `RSALOR` (Tsishyn et al. 2025) + `ESCOTT` (Tekpinar et al. 2024)
    /// conservation-protected solvent-accessibility amplitude factor
    /// $\rho_{\text{RSALOR}} = 1 - \theta \cdot (1 - \beta_{\text{eff}}) \cdot (1 - C_{\text{eff}}) \in [1 - \theta, 1.0]$.
    ///
    /// Fails closed to `1.0` when `confidence` is an unannotated predicted sentinel (`raw_q > 100`).
    /// When the residue sits at a verified `PV3DASM2` Biological Assembly 1 oligomeric interface
    /// (`self.is_oligomer_interface()`), boosts conservation protection smoothly via
    /// $C_{\text{eff}}^{\text{iface}} = \sqrt{C_{\text{eff}}}$ (`INV-MPNN-SITE-GATE-MULTINOISE-1`),
    /// preventing `0.75×` exposed-surface MSA attenuation on conserved biological interfaces while
    /// keeping unconserved variable interface/capsid contacts ($C_{\text{eff}} = 0$) unamplified.
    /// Exposed variable surfaces ($C_{\text{eff}} \to 0$) receive full `RSALOR` noise attenuation,
    /// while exposed evolutionarily conserved catalytic sites and 3D functional surface patches
    /// ($C_{\text{eff}} \to 1$) retain full evolutionary constraint signal
    /// (`INV-DMS-ADAPTIVE-MSA-MPNN-1`, `INV-3D-ESCOTT-PATCH-CV-1`).
    #[inline]
    #[must_use]
    pub fn rsalor_msa_scale(self, msa: MsaFusionContext, col_conservation: f32) -> f32 {
        if let SiteStructuralConfidence::PredictedPlddt(raw_q) = self.confidence
            && decode_predicted_plddt_q(raw_q).is_none()
        {
            return 1.0;
        }
        let c_eff_raw = self.effective_conservation_with_patch(msa, col_conservation);
        let c_eff = if self.is_oligomer_interface() {
            c_eff_raw.sqrt()
        } else {
            c_eff_raw
        };
        // On predicted structures (valid pLDDT 0..=100), weight burial by 3D fold confidence
        // (`Jumper et al. 2021`; `Piovesan et al. 2022`; `INV-KI08-IDR-FUSION-SCALE-1`) so
        // low-pLDDT disordered spaghetti cannot fabricate hydrophobic core burial while preserving
        // exact 0.0 ULP identity on experimental structures and exact C^0 continuity at pLDDT -> 0+.
        let beta_rsalor = self.burial_fraction() * self.epi_fold_confidence();
        let psi_var = (1.0 - beta_rsalor) * (1.0 - c_eff);
        (1.0 - RSALOR_RSA_ATTENUATION * psi_var).clamp(0.0, 1.0)
    }

    /// Evaluates the unit-normalized quadratic 3D burial prior $b_{\text{burial}} \in [0.10, 1.00]$
    /// (`RSALOR`, Tsishyn et al. 2025; `ESCOTT`, Tekpinar et al. 2024; Hamelryck 2005).
    #[inline]
    #[must_use]
    pub fn burial_prior(self) -> f32 {
        let beta = self.burial_fraction();
        ADAPTIVE_FUSION_BURIAL_MIN
            + (ADAPTIVE_FUSION_BURIAL_MAX - ADAPTIVE_FUSION_BURIAL_MIN) * (beta * beta)
    }

    /// Evaluates the combined per-site 3D structural reliability $r_{\text{3D}}(i) \ge 0.0$ with
    /// zero column-conservation override (`col_conservation = 0.0`).
    #[inline]
    #[must_use]
    pub fn structural_reliability(self) -> f32 {
        self.structural_reliability_with_conservation(MsaFusionContext::ZERO, 0.0)
    }

    /// Evaluates the smooth Bayesian isolated-monomer partner-omission attenuation factor
    /// $m_{\text{iface}}(i, r_{\text{MSA}}) \in [0.35, 1.0]$ (`INV-MPNN-SITE-GATE-MULTINOISE-1`,
    /// `INV-MPNN-MULTICHAIN-ASM-1`), returning `1.0` for:
    /// - monomers / non-interface sites,
    /// - multi-chain `PV3DASM2` Biological Assembly 1 partner-conditioned MPNN
    ///   ([`MpnnComplexConditioningMode::BioAssemblyComplex`], where partner backbones physically
    ///   conditioned the encoder/decoder),
    /// - buried hydrophobic monomer cores ($\beta_{\text{eff}} \to 1$), and
    /// - absent/orphan MSAs ($r_{\text{MSA}} \to 0$).
    #[inline]
    #[must_use]
    pub fn oligomer_interface_mpnn_scale(self, msa: MsaFusionContext) -> f32 {
        if !self.membrane.is_oligomer_interface()
            || self.membrane.complex_conditioning()
                == MpnnComplexConditioningMode::BioAssemblyComplex
        {
            return 1.0;
        }
        let beta = self.burial_fraction();
        let r_msa = msa.reliability();
        1.0 - (1.0 - ADAPTIVE_FUSION_OLIGOMER_INTERFACE_ATTENUATION) * r_msa * (1.0 - beta)
    }

    /// Evaluates the combined per-site 3D structural reliability $r_{\text{3D}}(i, C) \ge 0.0$
    /// under the exact 3-state physical partition of unity
    /// $\beta_{\text{eff}} + \psi_{\text{func}} + \psi_{\text{var}} = 1$, smoothly attenuating
    /// single-chain aqueous `ProteinMPNN` on exposed conserved functional hotspots & 3D surface
    /// patches ($\psi_{\text{func}} = (1 - \beta_{\text{eff}}) \cdot C_{\text{eff}}$,
    /// `ESCOTT` Tekpinar et al. 2024), transmembrane $\alpha$-helices (`0.55×`), and exposed
    /// verified `PV3DASM2` Biological Assembly 1 oligomeric interfaces
    /// (`oligomer_interface_mpnn_scale`, `INV-MPNN-SITE-GATE-MULTINOISE-1`).
    #[inline]
    #[must_use]
    pub fn structural_reliability_with_conservation(
        self,
        msa: MsaFusionContext,
        col_conservation: f32,
    ) -> f32 {
        let c_3d = self.confidence.confidence_factor();
        if c_3d <= 0.0 {
            return 0.0;
        }
        let beta = self.burial_fraction();
        let c_eff = self.effective_conservation_with_patch(msa, col_conservation);
        let psi_func = (1.0 - beta) * c_eff;
        let m_tm = self
            .membrane
            .tm_mpnn_attenuation_factor(ADAPTIVE_FUSION_TM_ATTENUATION);
        let m_iface = self.oligomer_interface_mpnn_scale(msa);
        c_3d * self.burial_prior() * (1.0 - psi_func) * m_tm * m_iface
    }
}

/// Chain-level MSA evolutionary reliability context (`8 B`, `INV-DMS-ADAPTIVE-MSA-MPNN-1`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MsaFusionContext {
    /// Sanitized non-negative finite effective MSA depth ($N_{\text{eff}} \ge 0.0$).
    pub eff_neff: f32,
    /// Reference-to-centroid aligned sequence identity fraction $u \in [0.0, 1.0]$.
    pub wt_id_frac: f32,
}

impl MsaFusionContext {
    /// Absent-MSA boundary context (`eff_neff = 0.0`, `wt_id_frac = 0.0`, $r_{\text{MSA}} = 0.0$).
    pub const ZERO: Self = Self {
        eff_neff: 0.0,
        wt_id_frac: 0.0,
    };

    /// Constructs a sanitized [`Self`], clamping negative/non-finite inputs cleanly to `0.0`.
    #[inline]
    #[must_use]
    pub const fn new_sanitized(eff_neff: f32, wt_id_frac: f32) -> Self {
        let neff = if eff_neff.is_finite() && eff_neff > 0.0 {
            eff_neff
        } else {
            0.0
        };
        let id = if wt_id_frac.is_finite() && wt_id_frac > 0.0 {
            if wt_id_frac > 1.0 { 1.0 } else { wt_id_frac }
        } else {
            0.0
        };
        Self {
            eff_neff: neff,
            wt_id_frac: id,
        }
    }

    /// Constructs [`Self`] from a [`HoistedClusterEpistasisTable`], accounting for
    /// `INV-GEMME-VIRAL-ACTIVATION-10` rescued conserved/viral clades where Ekeberg-80%
    /// `effective_neff` collapses despite deep GEMME-active homolog support (`sampled_rows`),
    /// while preserving `0.0 ULP` parity on `IndependentDirichlet` and deep diverse MSAs
    /// (`INV-MPNN-SITE-GATE-MULTINOISE-1`).
    #[inline]
    #[must_use]
    pub fn from_table(table: &HoistedClusterEpistasisTable, wt_id_frac: f32) -> Self {
        let clean_neff = if table.effective_neff.is_finite() && table.effective_neff > 0.0 {
            table.effective_neff
        } else {
            0.0
        };
        let fusion_neff = match table.fitness_model() {
            EpistaticFitnessModel::IndependentDirichlet => clean_neff,
            EpistaticFitnessModel::GemmeTraceAndMinDist => {
                let clade_support =
                    ADAPTIVE_FUSION_VIRAL_CLADE_SQRT_SCALE * f32::from(table.sampled_rows).sqrt();
                clean_neff.max(clade_support)
            }
        };
        Self::new_sanitized(fusion_neff, wt_id_frac)
    }

    /// Evaluates the smooth MSA evolutionary precision $r_{\text{MSA}} \in [0.0, 1.0]$
    /// (`Hopf et al. 2017`; `Notin et al. 2023`; `Rost 1999`, `INV-MSA-POOL-QUALITY-1`):
    /// $$r_{\text{MSA}} = \frac{N_{\text{eff}}}{N_{\text{eff}} + 64.0} \cdot u^2 \cdot \frac{u^4}{u^4 + 0.25^4}(1 + 0.25^4)$$
    #[inline]
    #[must_use]
    pub fn reliability(self) -> f32 {
        let clean = Self::new_sanitized(self.eff_neff, self.wt_id_frac);
        if clean.eff_neff <= 0.0 || clean.wt_id_frac <= 0.0 {
            return 0.0;
        }
        let f_depth = clean.eff_neff / (clean.eff_neff + ADAPTIVE_FUSION_NEFF_HALF_SAT);
        let u2 = clean.wt_id_frac * clean.wt_id_frac;
        let u4 = u2 * u2;
        let u0_2 = ADAPTIVE_FUSION_ROST_TWILIGHT_ID * ADAPTIVE_FUSION_ROST_TWILIGHT_ID;
        let u0_4 = u0_2 * u0_2;
        let g_rost = (u4 / (u4 + u0_4)) * (1.0 + u0_4);
        let f_id = (u2 * g_rost).clamp(0.0, 1.0);
        (f_depth * f_id).clamp(0.0, 1.0)
    }
}

/// Canonical Single Source of Truth computing the Bayesian precision-weighted per-site `ProteinMPNN`
/// fusion weight $w_{\text{MPNN}}(i) \in [0.0, 1.0]$ at `col_conservation = 0.0`
/// (`INV-DMS-ADAPTIVE-MSA-MPNN-1`).
///
/// Fails closed to `0.0` whenever `r_MSA + r_3D <= 0.0` or non-finite (never trusting `pLDDT == 0`
/// or unannotated predicted sentinel coordinates).
#[inline]
#[must_use]
pub fn adaptive_mpnn_weight(msa: MsaFusionContext, site: SiteFusionReliability) -> f32 {
    adaptive_mpnn_weight_with_conservation(msa, site, 0.0)
}

/// Conservation-aware Bayesian precision-weighted per-site `ProteinMPNN` fusion weight
/// $w_{\text{MPNN}}(i, C) \in [0.0, 1.0]$ (`INV-DMS-ADAPTIVE-MSA-MPNN-1`).
#[inline]
#[must_use]
pub fn adaptive_mpnn_weight_with_conservation(
    msa: MsaFusionContext,
    site: SiteFusionReliability,
    col_conservation: f32,
) -> f32 {
    let r_msa = msa.reliability();
    let r_3d = site.structural_reliability_with_conservation(msa, col_conservation);
    let denom = r_msa + r_3d;
    if !denom.is_finite() || denom <= 0.0 {
        return 0.0;
    }
    (r_3d / denom).clamp(0.0, 1.0)
}

/// Builds a `0-based` per-residue boolean transmembrane $\alpha$-helix mask (`len == residues.len()`)
/// using a zero-allocation `count_tm_helices_19` fast path so soluble globular proteins incur ~1 µs
/// overhead and zero heap allocations (`INV-DMS-ADAPTIVE-MSA-MPNN-1`).
#[must_use]
pub fn build_tm_helix_mask(residues: &[Residue]) -> Option<Vec<bool>> {
    if residues.is_empty() {
        return None;
    }
    let slice = PolypeptideSlice::full_length(residues);
    if count_tm_helices_19(slice) == 0 {
        return None;
    }
    let crop = compute_soluble_core_crop_with_anchors(slice, &[]);
    let mut mask = vec![false; residues.len()];
    let mut any_tm = false;
    for ts in &crop.topology_spans {
        if ts.kind != TopologySpanKind::TransmembraneHelix {
            continue;
        }
        let s0 = usize::from(ts.span.start_1based().saturating_sub(1)).min(residues.len());
        let e0 = usize::from(ts.span.end_1based()).min(residues.len());
        if e0 > s0 {
            mask[s0..e0].fill(true);
            any_tm = true;
        }
    }
    any_tm.then_some(mask)
}

/// Projects a sequence-frame boolean mask (`ref_mask`, `len == ref_to_atom.len()`) onto model-atom
/// indices (`len == n_atoms`), returning `None` when `ref_mask` is absent.
#[must_use]
pub fn project_seq_mask_to_atoms(
    ref_mask: Option<&[bool]>,
    ref_to_atom: &[Option<usize>],
    n_atoms: usize,
) -> Option<Vec<bool>> {
    let src = ref_mask?;
    if n_atoms == 0 {
        return None;
    }
    let mut out = vec![false; n_atoms];
    let mut any_set = false;
    for (r_idx, &is_set) in src.iter().enumerate() {
        if is_set
            && let Some(atom_idx) = ref_to_atom.get(r_idx).copied().flatten()
            && atom_idx < n_atoms
        {
            out[atom_idx] = true;
            any_set = true;
        }
    }
    any_set.then_some(out)
}

/// Projects occupancy-gated per-column evolutionary conservation
/// ([`HoistedClusterEpistasisTable::column_patch_conservation`]) onto model-atom indices
/// (`len == n_atoms`), initializing unmapped or low-occupancy atoms to `f32::NAN` so they are
/// excluded identically from $8.0\text{ \AA}$ `PC_i` surface patch smoothing across production
/// audit and external oracles (`INV-3D-ESCOTT-PATCH-CV-1`).
#[must_use]
pub fn project_table_patch_conservation_to_atoms(
    table: &HoistedClusterEpistasisTable,
    ref_to_col: &[Option<usize>],
    ref_to_atom: &[Option<usize>],
    n_atoms: usize,
) -> Option<Vec<f32>> {
    if n_atoms == 0 {
        return None;
    }
    let len = ref_to_col.len().min(ref_to_atom.len());
    let mut out = vec![f32::NAN; n_atoms];
    let mut any_set = false;
    for r_idx in 0..len {
        if let (Some(col_idx), Some(atom_idx)) = (ref_to_col[r_idx], ref_to_atom[r_idx])
            && atom_idx < n_atoms
            && let Some(cons) = table.column_patch_conservation(col_idx)
        {
            out[atom_idx] = cons;
            any_set = true;
        }
    }
    any_set.then_some(out)
}

/// Converts a Dutton et al. (2024) `ProteinMPNN` natural-log odds value (nats) to base-2 bits.
#[inline]
#[must_use]
pub fn mpnn_nats_to_bits(ddg_nats: f32) -> f32 {
    ddg_nats / core::f32::consts::LN_2
}

/// Cohesive borrowed inputs for [`MpnnEnsembleScale::compute_from_input`]
/// (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`, `INV-DMS-ADAPTIVE-MSA-MPNN-1`).
#[derive(Copy, Clone, Debug)]
pub struct MpnnScaleInput<'a> {
    pub table: &'a HoistedClusterEpistasisTable,
    pub ref_residues: &'a [Residue],
    pub ref_to_col: &'a [Option<usize>],
    pub ref_to_mpnn_atom: &'a [Option<usize>],
    pub mpnn_ddg_nats: &'a [[f32; 20]],
    pub atom_reliability: Option<&'a [SiteFusionReliability]>,
}

/// Cohesive borrowed inputs for [`MpnnEnsembleScale::combine_wt_delta_mutations`]
/// (`INV-DMS-ADAPTIVE-MSA-MPNN-1`).
#[derive(Copy, Clone, Debug)]
pub struct WtDeltaMpnnInput<'a> {
    pub table: &'a HoistedClusterEpistasisTable,
    pub wt_ctx: &'a HoistedWtEpistasisContext,
    pub wt_residues: &'a [Residue],
    pub ref_to_mpnn_atom: &'a [Option<usize>],
    pub mpnn_ddg_nats: &'a [[f32; 20]],
    pub atom_reliability: Option<&'a [SiteFusionReliability]>,
}

/// Single-pass West (1979) weighted Welford variance accumulator over positive-weight `(msa, mpnn)` pairs.
#[derive(Default)]
struct WeightedWelfordPair {
    count: usize,
    sum_w: f64,
    mean_msa: f64,
    m2_msa: f64,
    mean_mpnn: f64,
    m2_mpnn: f64,
}

impl WeightedWelfordPair {
    #[inline]
    fn push(&mut self, msa_val: f64, mpnn_val: f64, w: f64) {
        if !w.is_finite() || w <= 0.0 || !msa_val.is_finite() || !mpnn_val.is_finite() {
            return;
        }
        self.count += 1;
        let next_w = self.sum_w + w;
        let ratio = w / next_w;

        let d_msa = msa_val - self.mean_msa;
        self.mean_msa += ratio * d_msa;
        self.m2_msa += w * d_msa * (msa_val - self.mean_msa);

        let d_mpnn = mpnn_val - self.mean_mpnn;
        self.mean_mpnn += ratio * d_mpnn;
        self.m2_mpnn += w * d_mpnn * (mpnn_val - self.mean_mpnn);

        self.sum_w = next_w;
    }

    #[inline]
    fn std_pair(&self) -> Option<(f64, f64)> {
        if self.count < MIN_MPNN_ENSEMBLE_SHARED_PAIRS
            || !self.sum_w.is_finite()
            || self.sum_w < MIN_MPNN_ENSEMBLE_WEIGHT_SUM
        {
            return None;
        }
        let inv_w = 1.0 / self.sum_w;
        let sigma_msa = (self.m2_msa * inv_w).sqrt();
        let sigma_mpnn = (self.m2_mpnn * inv_w).sqrt();
        if !sigma_msa.is_finite()
            || !sigma_mpnn.is_finite()
            || sigma_msa < MIN_MPNN_ENSEMBLE_STD
            || sigma_mpnn < MIN_MPNN_ENSEMBLE_STD
        {
            return None;
        }
        Some((sigma_msa, sigma_mpnn))
    }
}

/// Shared pairwise coupling residual adjustment (`INV-DMS-ADAPTIVE-MSA-MPNN-1`) used identically
/// by `apply_msa_plus_mpnn_to_construct_fitness` and `HoistedClusterEpistasisTable::adjust_batch_scores_with_mpnn`.
#[inline]
#[must_use]
pub(super) fn compute_pairwise_residual_adjust(
    pairwise_residual: f32,
    total_sub_sites: usize,
    mapped_sub_sites: usize,
    sum_mapped_w: f32,
) -> f32 {
    if total_sub_sites < 2 || mapped_sub_sites < 2 || !pairwise_residual.is_finite() {
        return 0.0;
    }
    let mapped_pair_frac = ((mapped_sub_sites * (mapped_sub_sites - 1)) as f32)
        / ((total_sub_sites * (total_sub_sites - 1)) as f32);
    let mean_mapped_w = (sum_mapped_w / (mapped_sub_sites as f32)).clamp(0.0, 1.0);
    -mean_mapped_w * mapped_pair_frac * pairwise_residual
}

/// Closed 1-byte compartment disulfide redox regime (`size_of == 1`, `Option == 1`, `INV-T1-8`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CompartmentRedoxRegime {
    /// Reducing cytosolic / intracellular environment; unpaired `-> Cys` substitutions do not carry
    /// an oxidizing disulfide-scrambling warning.
    #[default]
    ReducingCytosol = 1,
    /// Oxidizing secretory / periplasmic or verified 3D disulfide-bonded fold; introducing a new
    /// unpaired `Cys` (`wt_aa != C && mut_aa == C`) sets `redox_cys_warning = true` on DMS entries
    /// without altering raw biophysical scores.
    OxidizingDisulfide = 2,
}

const _: () = assert!(core::mem::size_of::<CompartmentRedoxRegime>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CompartmentRedoxRegime>>() == 1);

impl CompartmentRedoxRegime {
    #[inline]
    #[must_use]
    pub const fn flags_unpaired_cys(self, wt_aa: Residue, mut_aa: Residue) -> bool {
        matches!(self, Self::OxidizingDisulfide)
            && !matches!(wt_aa, Residue::C)
            && matches!(mut_aa, Residue::C)
    }
}

/// Cohesive borrowed site-safety context threaded across `audit -> epistasis` (`INV-T1-8`):
/// - `cofactor_blind_mpnn_atom_mask`: `true` on every verified 3D metal-coordinating residue or
///   verified 3D disulfide-bridged cysteine atom, activating the globally $C^0$-continuous,
///   monotonically non-decreasing cofactor-blind apo-`ProteinMPNN` veto (`msa_eff = 1.0`,
///   clash-only `ddg.min(0.0)`).
/// - `redox_regime`: flags unpaired `-> Cys` substitutions under oxidizing/disulfide folds in DMS.
#[derive(Copy, Clone, Debug, Default)]
pub struct EpistasisSiteSafetyContext<'a> {
    pub cofactor_blind_mpnn_atom_mask: Option<&'a [bool]>,
    /// Per-atom mask (`0..ddg_log_odds.len()`) marking modeled template atoms whose native crystal
    /// residue differs from the wild-type parent residue (`template_aa != wt_parent_aa`). Marked
    /// atoms abstain cleanly from `ProteinMPNN` scoring while preserving unattenuated MSA scoring.
    pub template_mismatch_mpnn_atom_mask: Option<&'a [bool]>,
    pub redox_regime: CompartmentRedoxRegime,
}

impl EpistasisSiteSafetyContext<'_> {
    #[inline]
    #[must_use]
    pub fn is_cofactor_blind_atom(self, atom_idx: usize) -> bool {
        self.cofactor_blind_mpnn_atom_mask
            .and_then(|mask| mask.get(atom_idx).copied())
            .unwrap_or(false)
    }

    #[inline]
    #[must_use]
    pub fn is_template_mismatched_atom(self, atom_idx: usize) -> bool {
        self.template_mismatch_mpnn_atom_mask
            .and_then(|mask| mask.get(atom_idx).copied())
            .unwrap_or(false)
    }
}

/// Canonical advisory prose emitted on `WindowedDmsReport::oxidizing_redox_cys_note` when at least
/// one reported DMS single or double mutant introduces an unpaired `Cys` under
/// [`CompartmentRedoxRegime::OxidizingDisulfide`].
pub const OXIDIZING_DMS_REDOX_CYS_NOTE: &str = "One or more top-ranked DMS substitutions introduce an unpaired Cysteine (-> Cys) in an oxidizing/disulfide-bonded compartment (`redox_cys_warning = true`), risking non-native disulfide scrambling and aggregation; raw physics scores are preserved unpenalized.";

/// Stack-`Copy` per-column baseline coefficients hoisted once per cluster column (`24 B`,
/// `INV-DMS-ADAPTIVE-MSA-MPNN-1`, `INV-A3-ASYMMETRIC-STABILITY-FUNCTION-1`, `INV-T1-8`,
/// `INV-KI08-IDR-FUSION-SCALE-1`).
///
/// Captures the symmetric `RSALOR + ESCOTT` fusion weights (`msa_eff`, `w_mpnn`), `RSALOR`
/// solvent-accessibility retention (`rsalor_rho`), depth-weighted effective site conservation
/// (`c_eff`), 3D fold-confidence epistasis gate (`epi_fold_conf`), and optional cofactor-blind
/// apo-MPNN veto flag so batch and windowed DMS loops evaluate `A3` asymmetric positive-`ddg`
/// fusion with zero per-variant `exp()` or `burial_fraction()` recomputation.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SiteFusionBaseline {
    pub msa_eff: f32,
    pub w_mpnn: f32,
    pub rsalor_rho: f32,
    pub c_eff: f32,
    /// Continuous 3D fold-confidence epistasis gate in `[0.0, 1.0]` (`1.0` on experimental
    /// structures, unannotated sentinels, and `cofactor_blind_veto`; `c_3D(pLDDT)` on valid
    /// `PredictedPlddt`; `0.0` on unmodeled IDRs; `INV-KI08-IDR-FUSION-SCALE-1`).
    pub epi_fold_conf: f32,
    pub cofactor_blind_veto: bool,
}

const _: () = assert!(core::mem::size_of::<SiteFusionBaseline>() == 24);

impl SiteFusionBaseline {
    /// Returns the baseline effective epistatic MSA scale `msa_eff * epi_fold_conf`
    /// (`INV-KI08-IDR-FUSION-SCALE-1`).
    #[inline]
    #[must_use]
    pub fn msa_eff_epi(self) -> f32 {
        self.msa_eff * self.epi_fold_conf
    }
}

/// Stack-`Copy` per-substitution `A3` asymmetric stability–function fusion terms (`20 B`,
/// `INV-A3-ASYMMETRIC-STABILITY-FUNCTION-1`; Shoichet et al. 1995; Tokuriki & Tawfik 2009).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AsymmetricFusionTerms {
    pub msa_eff_indep: f32,
    pub msa_eff_epi: f32,
    pub msa_eff_rebal: f32,
    pub w_eff: f32,
    pub ddg_eff: f32,
}

const _: () = assert!(core::mem::size_of::<AsymmetricFusionTerms>() == 20);

/// Minimum empirical `sigma_mpnn` scale floor (`1e-3` nats) for `A3` Boltzmann folding-plateau
/// saturation `ddg_eff = s * ddg / (s + ddg)` (`INV-A3-ASYMMETRIC-STABILITY-FUNCTION-1`).
const A3_SIGMA_MPNN_MIN_NATS: f32 = 1e-3;

/// Upper finite clamp (`1e6` nats) on `sigma_mpnn` ensuring `s + ddg` never overflows to `Inf`
/// for finite `ddg` values.
const A3_SIGMA_MPNN_MAX_NATS: f32 = 1e6;

/// Confidence-weighted Notin et al. (2023) scale-equalizing ratio $\alpha = \sigma_{\text{MSA}} / \sigma_{\text{MPNN}}$
/// paired with chain-level [`MsaFusionContext`] and table-level GEMME epistatic blend weight
/// `gemme_w_epi` (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`, `INV-DMS-ADAPTIVE-MSA-MPNN-1`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MpnnEnsembleScale {
    pub sigma_msa: f64,
    pub sigma_mpnn: f64,
    pub alpha: f32,
    pub shared_pairs: usize,
    pub mapped_positions: usize,
    pub total_aligned_positions: usize,
    pub msa_context: MsaFusionContext,
    /// Table-level GEMME epistatic blend weight $w_{\text{epi}} \in [0.0, 0.50]$ (`0.0` under
    /// `IndependentDirichlet`), used to unconfound independent+MPNN epistasis ablations by
    /// rescaling the independent MSA term by $1 / (1 - w_{\text{epi}})$.
    pub gemme_w_epi: f32,
}

/// Cohesive stack-`Copy` single-pass output of [`MpnnEnsembleScale::combine_wt_delta_mutations_with_ablation`]
/// (`20 B`), preserving additive `total == indep_part + epi_part` alongside the unconfounded
/// independent+MPNN ablation score `indep_ablated` (renormalized by $1 / (1 - w_{\text{epi}})$).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WtDeltaMpnnAblationScores {
    pub total: f32,
    pub indep_ablated: f32,
    pub indep_part: f32,
    pub epi_part: f32,
    pub raw_mpnn_nats: f32,
}

const _: () = assert!(core::mem::size_of::<WtDeltaMpnnAblationScores>() == 20);

/// Recovers the exact table-level GEMME epistatic blend weight $w_{\text{epi}} \in [0.0, 0.50]$
/// from a [`HoistedClusterEpistasisTable`] using exact signed quantile-matching sum conservation
/// ($\sum \Delta E_{\text{epi}} / (\sum \Delta E_{\text{indep}} + \sum \Delta E_{\text{epi}})$
/// when both sums share non-zero sign, falling back to $\sum |\Delta E_{\text{epi}}| /
/// (\sum |\Delta E_{\text{indep}}| + \sum |\Delta E_{\text{epi}}|)$ when signed sums cancel near zero).
///
/// Returns `0.0` when `dms_delta_e_epistatic` is absent (`IndependentDirichlet`) or all-zero.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Normalized probability ratio in [0.0, 0.50] fits cleanly in IEEE-754 f32"
)]
pub fn estimate_table_gemme_w_epi(table: &HoistedClusterEpistasisTable) -> f32 {
    if table.dms_delta_e_epistatic().is_empty() {
        return 0.0;
    }
    let mut sum_indep = 0.0_f64;
    let mut sum_epi = 0.0_f64;
    let mut abs_indep = 0.0_f64;
    let mut abs_epi = 0.0_f64;
    for (col_idx, &centroid_aa) in table.centroid_residues.iter().enumerate() {
        if canonical_aa_index(centroid_aa).is_none() {
            continue;
        }
        for &aa in &Residue::ALL[..20] {
            if aa == centroid_aa {
                continue;
            }
            let (indep, epi) = table.raw_site_delta_e_parts(col_idx, aa);
            if indep.is_finite() && epi.is_finite() {
                let i64 = f64::from(indep);
                let e64 = f64::from(epi);
                sum_indep += i64;
                sum_epi += e64;
                abs_indep += i64.abs();
                abs_epi += e64.abs();
            }
        }
    }
    if abs_epi <= 1e-12 {
        return 0.0;
    }
    let signed_denom = sum_indep + sum_epi;
    let ratio = if sum_indep * sum_epi > 0.0 && signed_denom.abs() > 1e-6 * (abs_indep + abs_epi) {
        sum_epi / signed_denom
    } else {
        let abs_denom = abs_indep + abs_epi;
        if !abs_denom.is_finite() || abs_denom <= 1e-12 {
            return 0.0;
        }
        abs_epi / abs_denom
    };
    if !ratio.is_finite() {
        return 0.0;
    }
    (ratio as f32).clamp(0.0, 0.50)
}

impl MpnnEnsembleScale {
    #[inline]
    fn accumulate_welford_position(
        inp: &MpnnScaleInput<'_>,
        msa_context: MsaFusionContext,
        col_idx: usize,
        atom_idx: usize,
        ref_aa: Residue,
        welford: &mut WeightedWelfordPair,
    ) {
        let Some(mpnn_row) = inp.mpnn_ddg_nats.get(atom_idx) else {
            return;
        };
        let site_opt = inp.atom_reliability.and_then(|rel| rel.get(atom_idx));
        let q_r = site_opt.map_or(1.0_f64, |s| f64::from(s.confidence.confidence_factor()));
        if !q_r.is_finite() || q_r <= 0.0 {
            return;
        }
        let col_cons = inp.table.column_conservation(col_idx);
        let rsalor_r = site_opt.map_or(1.0_f64, |s| {
            f64::from(s.rsalor_msa_scale(msa_context, col_cons))
        });
        let epi_conf_r = site_opt.map_or(1.0_f64, |s| f64::from(s.epi_fold_confidence()));
        let Some(wt_idx) = canonical_aa_index(ref_aa) else {
            return;
        };
        let (wt_msa_indep, wt_msa_epi) = inp.table.site_delta_e_parts(col_idx, ref_aa);
        if !wt_msa_indep.is_finite() || !wt_msa_epi.is_finite() {
            return;
        }
        let Some(ref_mpnn_ddg) = mpnn_row_ref_baseline(mpnn_row, ref_aa).into_finite() else {
            return;
        };
        for (alt_idx, &alt_aa) in Residue::ALL[..20].iter().enumerate() {
            if alt_idx == wt_idx {
                continue;
            }
            let (alt_msa_indep, alt_msa_epi) = inp.table.site_delta_e_parts(col_idx, alt_aa);
            if !alt_msa_indep.is_finite() || !alt_msa_epi.is_finite() {
                continue;
            }
            let Some(rel_mpnn) =
                mpnn_relative_ddg_from_baseline(mpnn_row, ref_mpnn_ddg, alt_idx).into_finite()
            else {
                continue;
            };
            let eff_msa_delta = f64::from(alt_msa_indep - wt_msa_indep)
                + epi_conf_r * f64::from(alt_msa_epi - wt_msa_epi);
            welford.push(rsalor_r * eff_msa_delta, f64::from(rel_mpnn), q_r);
        }
    }

    /// Computes the confidence-weighted scale ratio $\alpha = \sigma_{\text{MSA}} / \sigma_{\text{MPNN}}$
    /// and chain-level [`MsaFusionContext`] over all shared positive-confidence non-WT `(position, alt_aa)`
    /// pairs mapped to both the MSA table and the `ProteinMPNN` single-mutant `ddg_log_odds` tensor.
    ///
    /// Returns `None` (cleanly falling back to [`FitnessSource::MsaOnly`]) whenever 3D coverage is
    /// `< 50%`, fewer than `20` positive-weight finite pairs overlap, `sum_w < 2.0`, or either
    /// standard deviation is `< 1e-6`.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Position counts <= 16384 are exact in f32/f64 and positive ratio alpha fits cleanly in f32"
    )]
    pub fn compute_from_input(inp: &MpnnScaleInput<'_>) -> Option<Self> {
        let len = inp
            .ref_residues
            .len()
            .min(inp.ref_to_col.len())
            .min(inp.ref_to_mpnn_atom.len());
        if len == 0 || inp.table.dms_delta_e.is_empty() || inp.mpnn_ddg_nats.is_empty() {
            return None;
        }

        let mut total_aligned_positions = 0usize;
        let mut identical_aligned_positions = 0usize;
        for r in 0..len {
            let Some(col_idx) = inp.ref_to_col[r] else {
                continue;
            };
            if col_idx >= inp.table.dms_delta_e.len() {
                continue;
            }
            total_aligned_positions += 1;
            if inp.table.centroid_residues.get(col_idx) == Some(&inp.ref_residues[r]) {
                identical_aligned_positions += 1;
            }
        }
        if total_aligned_positions == 0 {
            return None;
        }
        let wt_id_frac = (identical_aligned_positions as f32) / (total_aligned_positions as f32);
        let msa_context = MsaFusionContext::from_table(inp.table, wt_id_frac);

        let mut mapped_positions = 0usize;
        let mut welford = WeightedWelfordPair::default();

        for r in 0..len {
            let Some(col_idx) = inp.ref_to_col[r] else {
                continue;
            };
            if col_idx >= inp.table.dms_delta_e.len() {
                continue;
            }
            let Some(atom_idx) = inp.ref_to_mpnn_atom[r] else {
                continue;
            };
            if atom_idx >= inp.mpnn_ddg_nats.len() {
                continue;
            }
            mapped_positions += 1;
            Self::accumulate_welford_position(
                inp,
                msa_context,
                col_idx,
                atom_idx,
                inp.ref_residues[r],
                &mut welford,
            );
        }

        if (mapped_positions as f32) / (total_aligned_positions as f32) < MIN_MPNN_3D_COVERAGE_FRAC
        {
            return None;
        }
        let (sigma_msa, sigma_mpnn) = welford.std_pair()?;
        let alpha = (sigma_msa / sigma_mpnn) as f32;
        if !alpha.is_finite() || alpha <= 0.0 {
            return None;
        }
        Some(Self {
            sigma_msa,
            sigma_mpnn,
            alpha,
            shared_pairs: welford.count,
            mapped_positions,
            total_aligned_positions,
            msa_context,
            gemme_w_epi: estimate_table_gemme_w_epi(inp.table),
        })
    }

    /// Returns a copy of `self` with an explicit [`MsaFusionContext`] override.
    #[inline]
    #[must_use]
    pub const fn with_msa_context(mut self, ctx: MsaFusionContext) -> Self {
        self.msa_context = MsaFusionContext::new_sanitized(ctx.eff_neff, ctx.wt_id_frac);
        self
    }

    /// Returns a copy of `self` with an explicit sanitized `gemme_w_epi` in `[0.0, 0.50]`.
    #[inline]
    #[must_use]
    pub const fn with_gemme_w_epi(mut self, w_epi: f32) -> Self {
        self.gemme_w_epi = if w_epi.is_finite() && w_epi > 0.0 {
            if w_epi > 0.50 { 0.50 } else { w_epi }
        } else {
            0.0
        };
        self
    }

    /// Returns the renormalization multiplier $1 / (1 - w_{\text{epi}})$ (guarded for
    /// $w_{\text{epi}} < 1.0$) restoring the pure independent MSA scale when ablating epistasis.
    #[inline]
    #[must_use]
    pub fn indep_ablation_renorm_factor(self) -> f32 {
        if self.gemme_w_epi.is_finite()
            && self.gemme_w_epi > 0.0
            && (1.0 - self.gemme_w_epi) >= 1e-6
        {
            1.0 / (1.0 - self.gemme_w_epi)
        } else {
            1.0
        }
    }

    /// Evaluates the per-site adaptive `ProteinMPNN` weight $w_{\text{MPNN}}(i) \in [0.0, 1.0]$
    /// for `site` at zero conservation (defaulting to [`SiteFusionReliability::NEUTRAL`] when `None`).
    #[inline]
    #[must_use]
    pub fn site_mpnn_weight(self, site: Option<SiteFusionReliability>) -> f32 {
        adaptive_mpnn_weight(
            self.msa_context,
            site.unwrap_or(SiteFusionReliability::NEUTRAL),
        )
    }

    /// Evaluates the per-column [`SiteFusionBaseline`] (`msa_eff`, `w_mpnn`, `rsalor_rho`, `c_eff`)
    /// once per alignment column (`INV-DMS-ADAPTIVE-MSA-MPNN-1`,
    /// `INV-A3-ASYMMETRIC-STABILITY-FUNCTION-1`).
    #[inline]
    #[must_use]
    pub fn site_fusion_baseline(
        self,
        site: Option<SiteFusionReliability>,
        col_conservation: f32,
    ) -> SiteFusionBaseline {
        self.site_fusion_baseline_with_safety(site, col_conservation, false)
    }

    /// Evaluates [`SiteFusionBaseline`] for an unmodeled intrinsically disordered column inside
    /// an active `MsaPlusMpnn3d` model (`atom_idx == None` / `mpnn_ddg_nats == None`,
    /// `INV-KI08-IDR-FUSION-SCALE-1`).
    ///
    /// Delegates directly to [`SiteFusionReliability::UNMODELED_DISORDERED`], yielding
    /// `w_mpnn == 0.0`, `rsalor_rho == 0.25 + 0.75 * r_MSA * C(c)^2`, `msa_eff == rsalor_rho`,
    /// and `epi_fold_conf == 0.0` in exact $C^0$ continuity with the `pLDDT -> 0+, HSE-up -> 0`
    /// boundary of `AlphaFold2` structures.
    #[inline]
    #[must_use]
    pub fn unmodeled_site_fusion_baseline(self, col_conservation: f32) -> SiteFusionBaseline {
        self.site_fusion_baseline(
            Some(SiteFusionReliability::UNMODELED_DISORDERED),
            col_conservation,
        )
    }

    /// Evaluates [`SiteFusionBaseline`] with explicit cofactor-blind apo-MPNN veto gating
    /// (`INV-T1-8`): when `cofactor_blind_veto == true` (verified 3D metal-coordinating or
    /// disulfide-bridged site), pins `msa_eff = 1.0`, `rsalor_rho = 1.0`, and `epi_fold_conf = 1.0`
    /// unconditionally across all `ddg` so evolutionary conservation is never diluted while
    /// steric-clash-only MPNN damping (`ddg <= 0.0`) remains globally $C^0$-continuous and
    /// monotonically non-decreasing at `ddg = 0`.
    #[inline]
    #[must_use]
    pub fn site_fusion_baseline_with_safety(
        self,
        site: Option<SiteFusionReliability>,
        col_conservation: f32,
        cofactor_blind_veto: bool,
    ) -> SiteFusionBaseline {
        let mut base = if let Some(s) = site {
            let w_mpnn =
                adaptive_mpnn_weight_with_conservation(self.msa_context, s, col_conservation);
            let rsalor_rho = s.rsalor_msa_scale(self.msa_context, col_conservation);
            let c_eff = s.effective_conservation_with_patch(self.msa_context, col_conservation);
            let epi_fold_conf = s.epi_fold_confidence();
            SiteFusionBaseline {
                msa_eff: (1.0 - w_mpnn) * rsalor_rho,
                w_mpnn,
                rsalor_rho,
                c_eff,
                epi_fold_conf,
                cofactor_blind_veto: false,
            }
        } else {
            let w_mpnn = adaptive_mpnn_weight(self.msa_context, SiteFusionReliability::NEUTRAL);
            let c_eff = SiteFusionReliability::NEUTRAL
                .effective_conservation_with_patch(self.msa_context, col_conservation);
            SiteFusionBaseline {
                msa_eff: 1.0 - w_mpnn,
                w_mpnn,
                rsalor_rho: 1.0,
                c_eff,
                epi_fold_conf: 1.0,
                cofactor_blind_veto: false,
            }
        };
        if cofactor_blind_veto {
            base.msa_eff = 1.0;
            base.rsalor_rho = 1.0;
            base.epi_fold_conf = 1.0;
            base.cofactor_blind_veto = true;
        }
        base
    }

    /// Evaluates the effective `(msa_eff, w_mpnn)` fusion coefficients for `site` and normalized
    /// column Shannon conservation `col_conservation` (`RSALOR` Tsishyn et al. 2025 + `ESCOTT`
    /// Tekpinar et al. 2024 + Bayesian precision weighting, `INV-DMS-ADAPTIVE-MSA-MPNN-1`):
    /// - `w_mpnn = adaptive_mpnn_weight_with_conservation(self.msa_context, site.unwrap_or(NEUTRAL), col_conservation)`
    /// - `msa_eff = (1.0 - w_mpnn) * site.map_or(1.0, |s| s.rsalor_msa_scale(self.msa_context, col_conservation))`
    #[inline]
    #[must_use]
    pub fn site_fusion_coeffs(
        self,
        site: Option<SiteFusionReliability>,
        col_conservation: f32,
    ) -> (f32, f32) {
        let base = self.site_fusion_baseline(site, col_conservation);
        (base.msa_eff, base.w_mpnn)
    }

    /// Evaluates the canonical `A3` Boltzmann folding-plateau + $C^0$ conservation-rebalanced
    /// fusion terms from a pre-hoisted [`SiteFusionBaseline`] (`INV-A3-ASYMMETRIC-STABILITY-FUNCTION-1`;
    /// Shoichet et al. 1995 *PNAS*; Tokuriki & Tawfik 2009 *Nature*):
    /// - `ddg <= 0.0` (or non-finite): returns `(base.msa_eff, base.msa_eff, base.msa_eff, base.w_mpnn, ddg)`
    ///   bit-identically untouched (full AND-gate structural collapse detection).
    /// - `ddg > 0.0` (apo-fold stabilizing): applies Boltzmann plateau saturation
    ///   `sat = ddg / (s + ddg)`, `ddg_eff = s * sat`, conservation conflict damping
    ///   `gamma = clamp(c_eff * sat, 0, 1)`, `w_eff = w_mpnn * (1 - gamma)`, and component-wise
    ///   sign-gated rebalancing `m_rebal = (1 - w_eff) * rsalor_rho` strictly on negative
    ///   evolutionary terms (`msa_indep < 0.0`, `msa_epi < 0.0`), preserving global $C^0$
    ///   continuity at `ddg = 0`, `msa_indep = 0`, and `msa_epi = 0`.
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Empirical sigma_mpnn is bounded to finite [1e-3, 1e6] nats and fits cleanly in IEEE-754 f32"
    )]
    pub fn asymmetric_terms_from_baseline(
        self,
        base: SiteFusionBaseline,
        msa_indep: f32,
        msa_epi: f32,
        ddg: f32,
    ) -> AsymmetricFusionTerms {
        if base.cofactor_blind_veto {
            if !ddg.is_finite() || ddg <= 0.0 {
                return AsymmetricFusionTerms {
                    msa_eff_indep: 1.0,
                    msa_eff_epi: 1.0,
                    msa_eff_rebal: 1.0,
                    w_eff: base.w_mpnn,
                    ddg_eff: ddg,
                };
            }
            return AsymmetricFusionTerms {
                msa_eff_indep: 1.0,
                msa_eff_epi: 1.0,
                msa_eff_rebal: 1.0,
                w_eff: 0.0,
                ddg_eff: 0.0,
            };
        }
        if !ddg.is_finite() || ddg <= 0.0 {
            return AsymmetricFusionTerms {
                msa_eff_indep: base.msa_eff,
                msa_eff_epi: base.msa_eff_epi(),
                msa_eff_rebal: base.msa_eff,
                w_eff: base.w_mpnn,
                ddg_eff: ddg,
            };
        }
        let s = if self.sigma_mpnn.is_finite() {
            (self.sigma_mpnn as f32).clamp(A3_SIGMA_MPNN_MIN_NATS, A3_SIGMA_MPNN_MAX_NATS)
        } else {
            1.0
        };
        let sat = ddg / (s + ddg);
        let ddg_eff = s * sat;
        let gamma = (base.c_eff * sat).clamp(0.0, 1.0);
        let w_eff = base.w_mpnn * (1.0 - gamma);
        let msa_eff_rebal = (1.0 - w_eff) * base.rsalor_rho;
        let msa_eff_indep = if msa_indep < 0.0 {
            msa_eff_rebal
        } else {
            base.msa_eff
        };
        let msa_eff_epi = if msa_epi < 0.0 {
            msa_eff_rebal * base.epi_fold_conf
        } else {
            base.msa_eff_epi()
        };
        AsymmetricFusionTerms {
            msa_eff_indep,
            msa_eff_epi,
            msa_eff_rebal,
            w_eff,
            ddg_eff,
        }
    }

    /// Canonical SSOT helper returning `(msa_eff, w_eff, ddg_eff)` for a single substitution's
    /// independent evolutionary score `msa_indep` and apo-backbone `ProteinMPNN` `ddg`
    /// (`INV-A3-ASYMMETRIC-STABILITY-FUNCTION-1`).
    #[inline]
    #[must_use]
    pub fn asymmetric_site_fusion_terms(
        self,
        site: Option<SiteFusionReliability>,
        col_conservation: f32,
        msa_indep: f32,
        ddg: f32,
    ) -> (f32, f32, f32) {
        let base = self.site_fusion_baseline(site, col_conservation);
        let terms = self.asymmetric_terms_from_baseline(base, msa_indep, 0.0, ddg);
        (terms.msa_eff_indep, terms.w_eff, terms.ddg_eff)
    }

    /// Combines a single substitution's `(msa_indep, msa_epi)` with optional finite `mpnn_ddg_nats`,
    /// per-site [`SiteFusionReliability`], and normalized column conservation `col_conservation`
    /// (`INV-DMS-ADAPTIVE-MSA-MPNN-1`, `INV-A3-ASYMMETRIC-STABILITY-FUNCTION-1`,
    /// `INV-KI08-IDR-FUSION-SCALE-1`).
    ///
    /// - Mapped finite 3D (`Some(ddg)` finite):
    ///   `(msa_eff_indep * msa_indep + w_eff * alpha * ddg_eff, msa_eff_epi * msa_epi)`.
    /// - Unmodeled IDR inside active `MsaPlusMpnn3d` (`None`):
    ///   routes through [`Self::unmodeled_site_fusion_baseline`] so unmodeled IDR sites sit on the
    ///   exact $C^0$-continuous exposed-surface `RSALOR` scale (`0.25 + 0.75 * r_MSA * C^2`) with
    ///   `epi_fold_conf == 0.0`.
    /// - Non-finite corrupted 3D tensor (`Some(ddg)` non-finite): fails closed to `(msa_indep, msa_epi)`.
    #[inline]
    #[must_use]
    pub fn combine_single_site(
        self,
        msa_indep: f32,
        msa_epi: f32,
        mpnn_ddg_nats: Option<f32>,
        site: Option<SiteFusionReliability>,
        col_conservation: f32,
    ) -> (f32, f32) {
        match mpnn_ddg_nats {
            Some(ddg) if ddg.is_finite() => {
                let base = self.site_fusion_baseline(site, col_conservation);
                let terms = self.asymmetric_terms_from_baseline(base, msa_indep, msa_epi, ddg);
                (
                    terms.msa_eff_indep * msa_indep + terms.w_eff * (self.alpha * terms.ddg_eff),
                    terms.msa_eff_epi * msa_epi,
                )
            }
            None => {
                let base = self.unmodeled_site_fusion_baseline(col_conservation);
                (base.msa_eff * msa_indep, base.msa_eff_epi() * msa_epi)
            }
            Some(_) => (msa_indep, msa_epi),
        }
    }

    /// Canonical SSOT 3D-only overhang site scorer shared across `combine_wt_delta_mutations_with_ablation`,
    /// `apply_msa_plus_mpnn_to_construct_fitness`, batch ranking, and windowed DMS
    /// (`INV-AUDIT-STAGE-SSOT-3`).
    ///
    /// Returns `Some(w_0 * alpha * ddg_nats)` when `ddg_nats` is finite and `w_0 > 0.0`
    /// (`adaptive_mpnn_weight(MsaFusionContext::ZERO, site)` fails closed to `0.0` on `pLDDT == 0`
    /// or sentinel atoms, returning `None` so unreliable overhang sites route to `unscored_positions`).
    #[inline]
    #[must_use]
    pub fn combine_3d_only_overhang_site(
        self,
        ddg_nats: f32,
        site: Option<SiteFusionReliability>,
    ) -> Option<f32> {
        self.combine_3d_only_overhang_site_with_safety(ddg_nats, site, false)
    }

    /// Canonical SSOT 3D-only overhang site scorer with explicit cofactor-blind apo-MPNN positive-
    /// credit clamp (`ddg_nats.min(0.0)` when `cofactor_blind_veto == true`, `INV-T1-8`).
    #[inline]
    #[must_use]
    pub fn combine_3d_only_overhang_site_with_safety(
        self,
        ddg_nats: f32,
        site: Option<SiteFusionReliability>,
        cofactor_blind_veto: bool,
    ) -> Option<f32> {
        if !ddg_nats.is_finite() {
            return None;
        }
        let w = adaptive_mpnn_weight(
            MsaFusionContext::ZERO,
            site.unwrap_or(SiteFusionReliability::NEUTRAL),
        );
        if !w.is_finite() || w <= 0.0 {
            return None;
        }
        let eff_ddg = if cofactor_blind_veto {
            ddg_nats.min(0.0)
        } else {
            ddg_nats
        };
        let contrib = w * self.alpha * eff_ddg;
        contrib.is_finite().then_some(contrib)
    }

    /// Evaluates the unconfounded independent+MPNN ablation score at a single substitution site,
    /// rescaling `msa_indep` by $1 / (1 - w_{\text{epi}})$ before fusing with `ProteinMPNN` so
    /// total non-epistatic weights sum to `1.0` and the MSA:MPNN weight ratio matches the full
    /// model (`CRIT-06`).
    #[inline]
    #[must_use]
    pub fn combine_single_site_indep_ablation(
        self,
        msa_indep: f32,
        mpnn_ddg_nats: Option<f32>,
        site: Option<SiteFusionReliability>,
        col_conservation: f32,
    ) -> f32 {
        let msa_indep_full = msa_indep * self.indep_ablation_renorm_factor();
        match mpnn_ddg_nats {
            Some(ddg) if ddg.is_finite() => {
                let base = self.site_fusion_baseline(site, col_conservation);
                let terms = self.asymmetric_terms_from_baseline(base, msa_indep_full, 0.0, ddg);
                terms.msa_eff_indep * msa_indep_full + terms.w_eff * (self.alpha * terms.ddg_eff)
            }
            None => {
                self.unmodeled_site_fusion_baseline(col_conservation)
                    .msa_eff
                    * msa_indep_full
            }
            Some(_) => msa_indep_full,
        }
    }

    /// Canonical SSOT multi-mutation WT-delta combiner returning both the full additive ensemble
    /// (`total == indep_part + epi_part`) and the unconfounded independent+MPNN ablation score
    /// (`indep_ablated`, with `msa_indep` renormalized by $1 / (1 - w_{\text{epi}})$) in a single
    /// pass (`INV-DMS-ADAPTIVE-MSA-MPNN-1`).
    #[must_use]
    pub fn combine_wt_delta_mutations_with_ablation(
        self,
        inp: &WtDeltaMpnnInput<'_>,
        muts: &[(usize, Residue)],
    ) -> WtDeltaMpnnAblationScores {
        let mut dedup: Vec<(usize, Residue, Residue)> = Vec::with_capacity(muts.len());
        for &(pos0, alt_aa) in muts {
            let Some(&wt_aa) = inp.wt_residues.get(pos0) else {
                continue;
            };
            if let Some(existing) = dedup.iter_mut().find(|(p, _, _)| *p == pos0) {
                existing.2 = alt_aa;
            } else {
                dedup.push((pos0, wt_aa, alt_aa));
            }
        }
        dedup.retain(|&(_, wt_aa, alt_aa)| wt_aa != alt_aa);
        if dedup.is_empty() {
            return WtDeltaMpnnAblationScores {
                total: 0.0,
                indep_ablated: 0.0,
                indep_part: 0.0,
                epi_part: 0.0,
                raw_mpnn_nats: 0.0,
            };
        }

        let mut total_indep = 0.0_f32;
        let mut total_epi = 0.0_f32;
        let mut total_indep_ablated = 0.0_f32;
        let mut raw_mpnn_nats = 0.0_f32;
        for &(pos0, wt_aa, alt_aa) in &dedup {
            let col_opt = inp.wt_ctx.construct_pos_to_col(pos0);
            let (msa_indep, msa_epi) = if let Some(col_idx) = col_opt {
                let (mi, me) = inp.table.site_delta_e_parts(col_idx, alt_aa);
                let (wi, we) = inp.table.site_delta_e_parts(col_idx, wt_aa);
                (mi - wi, me - we)
            } else {
                (0.0, 0.0)
            };
            let atom_opt = inp.ref_to_mpnn_atom.get(pos0).copied().flatten();
            let mpnn_ddg = match atom_opt.and_then(|atom_idx| inp.mpnn_ddg_nats.get(atom_idx)) {
                Some(row) => match mpnn_relative_ddg(row, wt_aa, alt_aa) {
                    MpnnRelativeDdg::Finite(d) => Some(d),
                    MpnnRelativeDdg::NonFiniteTensor | MpnnRelativeDdg::NonCanonicalResidue => {
                        Some(f32::NAN)
                    }
                },
                None => None,
            };
            let site_rel = atom_opt.and_then(|atom_idx| {
                inp.atom_reliability
                    .and_then(|rel| rel.get(atom_idx).copied())
            });
            if let Some(ddg) = mpnn_ddg
                && ddg.is_finite()
            {
                raw_mpnn_nats += ddg;
            }
            if let Some(col_idx) = col_opt {
                let col_cons = inp.table.column_conservation(col_idx);
                let (ci, ce) =
                    self.combine_single_site(msa_indep, msa_epi, mpnn_ddg, site_rel, col_cons);
                total_indep += ci;
                total_epi += ce;
                total_indep_ablated += self
                    .combine_single_site_indep_ablation(msa_indep, mpnn_ddg, site_rel, col_cons);
            } else if let Some(ddg) = mpnn_ddg
                && ddg.is_finite()
                && let Some(contrib) = self.combine_3d_only_overhang_site(ddg, site_rel)
            {
                total_indep += contrib;
                total_indep_ablated += contrib;
            }
        }
        WtDeltaMpnnAblationScores {
            total: total_indep + total_epi,
            indep_ablated: total_indep_ablated,
            indep_part: total_indep,
            epi_part: total_epi,
            raw_mpnn_nats,
        }
    }

    /// Canonical SSOT multi-mutation WT-delta combiner shared across `proteingym` and
    /// `clinvar_clinical` (`INV-DMS-ADAPTIVE-MSA-MPNN-1`).
    ///
    /// Combines MSA independent and epistatic site deltas with `ProteinMPNN` `ddg_log_odds` at all
    /// mapped 3D positions using [`Self::site_mpnn_weight`], while scaling unmapped MSA columns
    /// (`col_idx == None`) through `adaptive_mpnn_weight(MsaFusionContext::ZERO, site)` so folded
    /// atoms receive `1.0 × alpha × ddg` and `pLDDT == 0` / sentinel atoms fail closed to `0.0`.
    #[must_use]
    pub fn combine_wt_delta_mutations(
        self,
        inp: &WtDeltaMpnnInput<'_>,
        muts: &[(usize, Residue)],
    ) -> (f32, f32, f32) {
        let s = self.combine_wt_delta_mutations_with_ablation(inp, muts);
        (s.indep_part, s.epi_part, s.raw_mpnn_nats)
    }
}

/// Optional borrowed `ProteinMPNN` 3D context attached to [`super::types::BatchEvalOptions`]
/// so [`HoistedClusterEpistasisTable::evaluate_construct_batch_with_options`] applies exact
/// adaptive `MsaPlusMpnn3d` scoring BEFORE `DivergentOrtholog` batch-median centering
/// (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`, `INV-DMS-ADAPTIVE-MSA-MPNN-1`).
#[derive(Copy, Clone, Debug)]
pub struct BatchMpnnContext<'a> {
    pub scale: MpnnEnsembleScale,
    /// Mapping from `0..centroid_len` centroid column -> `Option<atom_idx0>` in `ddg_log_odds`.
    pub col_to_mpnn_atom: &'a [Option<usize>],
    /// Optional mapping from `0..parent_len` construct residue -> `Option<atom_idx0>` in
    /// `ddg_log_odds` for construct-frame 3D-only overhang scoring (`INV-AUDIT-STAGE-SSOT-3`).
    pub ref_to_mpnn_atom: Option<&'a [Option<usize>]>,
    /// Dutton (2024) single-mutant `tied_ddg` tensor `[L_atoms][20]` in nats conditioned on `Q_overlaid`.
    pub ddg_log_odds: &'a [[f32; 20]],
    /// Optional per-atom structural reliability track (`len == ddg_log_odds.len()`).
    pub atom_reliability: Option<&'a [SiteFusionReliability]>,
    /// Optional provenance label for `BatchLeaderboardMeta::mpnn_model`.
    pub model_label: Option<&'a str>,
    /// Site safety context (verified 3D metal/disulfide apo-MPNN veto mask, template-mismatch
    /// abstention mask, and compartment redox regime).
    pub site_safety: EpistasisSiteSafetyContext<'a>,
}

impl BatchMpnnContext<'_> {
    #[inline]
    #[must_use]
    pub fn is_template_mismatched_atom(self, atom_idx: usize) -> bool {
        self.site_safety.is_template_mismatched_atom(atom_idx)
    }
}

/// Cohesive borrowed inputs for [`apply_msa_plus_mpnn_to_construct_fitness`]
/// (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`, `INV-DMS-ADAPTIVE-MSA-MPNN-1`, `INV-T1-8`).
#[derive(Copy, Clone, Debug)]
pub struct MsaMpnnConstructInput<'a> {
    pub table: &'a HoistedClusterEpistasisTable,
    pub scale: MpnnEnsembleScale,
    pub msa_summary: &'a ConstructFitnessSummary,
    pub query_residues: &'a [Residue],
    pub ref_residues: &'a [Residue],
    pub ref_to_col: &'a [Option<usize>],
    pub ref_to_mpnn_atom: &'a [Option<usize>],
    pub mpnn_ddg_nats: &'a [[f32; 20]],
    pub atom_reliability: Option<&'a [SiteFusionReliability]>,
    pub site_safety: EpistasisSiteSafetyContext<'a>,
}

#[derive(Default)]
struct MsaMpnnSiteAccum {
    indep_adjust: f32,
    epi_site_adjust: f32,
    sum_all_site_epi: f32,
    total_sub_sites: usize,
    mapped_sub_sites: usize,
    abstained_template_mismatch_sites: usize,
    sum_mapped_w_base: f32,
    sum_mapped_w_rebal: f32,
    raw_mpnn_nats: f32,
    scored_overhang_pos1: Vec<u16>,
}

impl MsaMpnnSiteAccum {
    fn accumulate_site(
        &mut self,
        inp: &MsaMpnnConstructInput<'_>,
        r_idx: usize,
        q_pos0: crate::types::ConstructPos0,
        ref_aa: Residue,
        q_aa: Residue,
    ) {
        let (Some(_), Some(_)) = (canonical_aa_index(ref_aa), canonical_aa_index(q_aa)) else {
            return;
        };
        let col_opt = inp
            .ref_to_col
            .get(r_idx)
            .copied()
            .flatten()
            .filter(|&c| c < inp.table.dms_delta_e.len());
        let Some(col_idx) = col_opt else {
            if let Some(atom_idx) = inp.ref_to_mpnn_atom.get(r_idx).copied().flatten() {
                if inp.site_safety.is_template_mismatched_atom(atom_idx) {
                    self.abstained_template_mismatch_sites += 1;
                    return;
                }
                if let Some(row) = inp.mpnn_ddg_nats.get(atom_idx)
                    && let Some(ddg) = mpnn_relative_ddg(row, ref_aa, q_aa).into_finite()
                {
                    let site_rel = inp
                        .atom_reliability
                        .and_then(|rel| rel.get(atom_idx).copied());
                    let cofactor_blind = inp.site_safety.is_cofactor_blind_atom(atom_idx);
                    if let Some(contrib) = inp.scale.combine_3d_only_overhang_site_with_safety(
                        ddg,
                        site_rel,
                        cofactor_blind,
                    ) {
                        self.indep_adjust += contrib;
                        self.raw_mpnn_nats += ddg;
                        if let Ok(pos1) = u16::try_from(q_pos0.as_usize().saturating_add(1)) {
                            self.scored_overhang_pos1.push(pos1);
                        }
                    }
                }
            }
            return;
        };
        let (mi, me) = inp.table.site_delta_e_parts(col_idx, q_aa);
        let (ri, re) = inp.table.site_delta_e_parts(col_idx, ref_aa);
        let site_indep = mi - ri;
        let site_epi = me - re;
        self.sum_all_site_epi += site_epi;
        self.total_sub_sites += 1;

        let col_cons = inp.table.column_conservation(col_idx);
        if let Some(atom_idx) = inp.ref_to_mpnn_atom.get(r_idx).copied().flatten()
            && inp.site_safety.is_template_mismatched_atom(atom_idx)
        {
            self.abstained_template_mismatch_sites += 1;
        } else if let Some(atom_idx) = inp.ref_to_mpnn_atom.get(r_idx).copied().flatten()
            && let Some(row) = inp.mpnn_ddg_nats.get(atom_idx)
        {
            if let MpnnRelativeDdg::Finite(ddg) = mpnn_relative_ddg(row, ref_aa, q_aa) {
                let site_rel = inp
                    .atom_reliability
                    .and_then(|rel| rel.get(atom_idx).copied());
                let cofactor_blind = inp.site_safety.is_cofactor_blind_atom(atom_idx);
                let base =
                    inp.scale
                        .site_fusion_baseline_with_safety(site_rel, col_cons, cofactor_blind);
                let terms = inp
                    .scale
                    .asymmetric_terms_from_baseline(base, site_indep, site_epi, ddg);
                self.mapped_sub_sites += 1;
                self.sum_mapped_w_base += 1.0 - base.msa_eff;
                self.sum_mapped_w_rebal += 1.0 - terms.msa_eff_rebal;
                self.raw_mpnn_nats += ddg;
                self.indep_adjust += (terms.msa_eff_indep - 1.0) * site_indep
                    + terms.w_eff * (inp.scale.alpha * terms.ddg_eff);
                self.epi_site_adjust += (terms.msa_eff_epi - 1.0) * site_epi;
            }
        } else {
            // Genuinely unmodeled IDR column inside active MsaPlusMpnn3d (`INV-KI08-IDR-FUSION-SCALE-1`).
            let base = inp.scale.unmodeled_site_fusion_baseline(col_cons);
            self.indep_adjust += (base.msa_eff - 1.0) * site_indep;
            self.epi_site_adjust += (base.msa_eff_epi() - 1.0) * site_epi;
        }
    }
}

/// Applies physics- and reliability-aware adaptive `MsaPlusMpnn3d` ensembling to an already-computed
/// MSA [`ConstructFitnessSummary`] for `query_residues` relative to `ref_residues` (`P`), preserving
/// 100% Durbin HMM indel penalties (`1.0 × ΔE_indel`), exact `delta_e_total == delta_e_indep +
/// delta_e_epistatic`, and exact WT zero-point (`INV-DMS-ADAPTIVE-MSA-MPNN-1`).
#[must_use]
pub fn apply_msa_plus_mpnn_to_construct_fitness(
    inp: &MsaMpnnConstructInput<'_>,
) -> ConstructFitnessSummary {
    let msa_summary = inp.msa_summary;
    let query_residues = inp.query_residues;
    let ref_residues = inp.ref_residues;
    let mut out = msa_summary.clone();
    out.fitness_source = Some(FitnessSource::MsaPlusMpnn3d);
    if query_residues == ref_residues {
        out.mpnn_3d_delta_e = Some(0.0);
        return out;
    }

    let proj = FrameProjection::<Construct, Construct>::build(query_residues, ref_residues);
    let mut acc = MsaMpnnSiteAccum::default();
    for (r_idx, &ref_aa) in ref_residues.iter().enumerate() {
        let Some(q_pos0) = proj.project_back_raw_0based(r_idx) else {
            continue;
        };
        let Some(&q_aa) = query_residues.get(q_pos0.as_usize()) else {
            continue;
        };
        if q_aa != ref_aa {
            acc.accumulate_site(inp, r_idx, q_pos0, ref_aa, q_aa);
        }
    }
    if !acc.scored_overhang_pos1.is_empty() {
        out.mutated_positions = out
            .mutated_positions
            .max(u16::try_from(acc.scored_overhang_pos1.len()).unwrap_or(u16::MAX));
        if !out.unscored_out_of_domain_positions.is_empty() {
            out.unscored_out_of_domain_positions
                .retain(|p| !acc.scored_overhang_pos1.contains(&p.get()));
        }
        if acc.total_sub_sites == 0
            && msa_summary.delta_e_indep == 0.0
            && msa_summary.delta_e_epistatic == 0.0
        {
            out.fitness_source = Some(FitnessSource::Mpnn3dOnly);
        }
    }

    let pairwise_residual = msa_summary.delta_e_epistatic - acc.sum_all_site_epi;
    let sum_mapped_w = if pairwise_residual < 0.0 {
        acc.sum_mapped_w_rebal
    } else {
        acc.sum_mapped_w_base
    };
    let pairwise_adjust = compute_pairwise_residual_adjust(
        pairwise_residual,
        acc.total_sub_sites,
        acc.mapped_sub_sites,
        sum_mapped_w,
    );

    out.delta_e_indep = msa_summary.delta_e_indep + acc.indep_adjust;
    out.delta_e_epistatic = msa_summary.delta_e_epistatic + acc.epi_site_adjust + pairwise_adjust;
    out.delta_e_total = out.delta_e_indep + out.delta_e_epistatic;
    let all_muts_template_abstained = acc.abstained_template_mismatch_sites > 0
        && acc.mapped_sub_sites == 0
        && acc.scored_overhang_pos1.is_empty();
    out.mpnn_3d_delta_e = (!all_muts_template_abstained).then_some(acc.raw_mpnn_nats);
    if out.effect_class.is_some() {
        let fitness_source = out.fitness_source.unwrap_or(FitnessSource::MsaPlusMpnn3d);
        let msa_total_delta_e = (fitness_source != FitnessSource::Mpnn3dOnly)
            .then_some(msa_summary.delta_e_indep + msa_summary.delta_e_epistatic);
        out.effect_class = Some(MutationalEffectClass::classify(
            MutationalEffectClassInput {
                composite_score: out.delta_e_total,
                msa_total_delta_e,
                mpnn_3d_delta_e: out.mpnn_3d_delta_e,
                fitness_source,
                guards: EffectClassStructuralGuards::EMPTY,
            },
        ));
    }
    out
}

/// Output of [`evaluate_mpnn_3d_only_construct`], carrying the bit-calibrated construct summary
/// plus structural coverage and buried-core sabotage telemetry for unanchored escalation gating.
#[derive(Clone, Debug)]
pub struct Mpnn3dSingleConstructResult {
    pub summary: ConstructFitnessSummary,
    pub aligned_positions: u16,
    pub template_coverage_frac: f32,
    pub worst_buried_core_site_bits: Option<f32>,
}

/// Cohesive optional 3D context for orphan `Mpnn3dOnly` single-construct and batch scoring
/// (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`, `INV-INDEL-3D-PHYSICS-1`).
#[derive(Copy, Clone, Debug, Default)]
pub struct Mpnn3dOnlyOptions<'a> {
    pub buried_core_atom_mask: Option<&'a [bool]>,
    pub parent_folded_core_span: Option<Span0<Construct>>,
    pub indel_3d_sites: Option<&'a [Indel3dAtomSite]>,
    pub atom_reliability: Option<&'a [SiteFusionReliability]>,
    pub site_track: Option<&'a PerResidue3dSiteTrack>,
    /// Optional expressed parent sequence for `RM-136` `delta_mass_da` when `ref_residues` is
    /// a cleaved cargo or truncated 3D template.
    pub expressed_parent_residues: Option<&'a [Residue]>,
    pub model_label: Option<&'a str>,
    pub invalid_entry_indices: &'a [usize],
    pub site_safety: EpistasisSiteSafetyContext<'a>,
    /// Optional explicit parent-edit alignments (`Bug 1.6`, `INV-1`), 1:1 indexed with
    /// `construct_seqs`, bypassing Gotoh DP re-alignment when lengths match the expressed parent.
    pub explicit_edits: Option<&'a [ExplicitParentEditAlignment]>,
    /// Parent intra-chain disulfide redox state governing `+k * H2` mass restoration (`INV-W8-3`).
    pub disulfide_redox: DisulfideRedoxState,
}

/// Evaluates `query_residues` directly against `ref_residues` using pure Dutton (2024)
/// `ProteinMPNN` 3D log-odds calibrated to bits (`ddg_nats / LN_2`) plus strictly monotonic
/// structural indel penalties (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
#[must_use]
pub fn evaluate_mpnn_3d_only_construct(
    query_residues: &[Residue],
    ref_residues: &[Residue],
    ref_to_mpnn_atom: &[Option<usize>],
    mpnn_ddg_nats: &[[f32; 20]],
    buried_core_atom_mask: Option<&[bool]>,
    reference_accession: Option<String>,
) -> Mpnn3dSingleConstructResult {
    evaluate_mpnn_3d_only_construct_with_options(
        query_residues,
        ref_residues,
        ref_to_mpnn_atom,
        mpnn_ddg_nats,
        Mpnn3dOnlyOptions {
            buried_core_atom_mask,
            ..Mpnn3dOnlyOptions::default()
        },
        reference_accession,
    )
}

fn wt_mpnn_3d_single_result(
    reference_accession: Option<String>,
    reference_pct_id: f32,
    aligned_positions: u16,
    template_coverage_frac: f32,
) -> Mpnn3dSingleConstructResult {
    Mpnn3dSingleConstructResult {
        summary: ConstructFitnessSummary {
            mutated_positions: 0,
            delta_e_indep: 0.0,
            delta_e_epistatic: 0.0,
            delta_e_total: 0.0,
            effect_class: Some(MutationalEffectClass::NearlyNeutral),
            reference_accession,
            reference_pct_id,
            mpnn_3d_delta_e: Some(0.0),
            fitness_source: Some(FitnessSource::Mpnn3dOnly),
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
        },
        aligned_positions,
        template_coverage_frac,
        worst_buried_core_site_bits: None,
    }
}

/// Evaluates `query_residues` directly against `ref_residues` in orphan `Mpnn3dOnly` mode with
/// optional physics-grounded 3D indel scoring ([`Mpnn3dOnlyOptions`], `INV-INDEL-3D-PHYSICS-1`).
#[must_use]
pub fn evaluate_mpnn_3d_only_construct_with_options(
    query_residues: &[Residue],
    ref_residues: &[Residue],
    ref_to_mpnn_atom: &[Option<usize>],
    mpnn_ddg_nats: &[[f32; 20]],
    opts: Mpnn3dOnlyOptions<'_>,
    reference_accession: Option<String>,
) -> Mpnn3dSingleConstructResult {
    if query_residues.is_empty() || ref_residues.is_empty() || mpnn_ddg_nats.is_empty() {
        return Mpnn3dSingleConstructResult {
            summary: ConstructFitnessSummary::default(),
            aligned_positions: 0,
            template_coverage_frac: 0.0,
            worst_buried_core_site_bits: None,
        };
    }

    let pair_id = compute_pairwise_indel_consistent_identity(query_residues, ref_residues);
    let reference_pct_id = pair_id.pct_id_rounded_1dp();
    let template_coverage_frac =
        f32::from(pair_id.aligned_positions) / (query_residues.len() as f32);

    if query_residues == ref_residues
        || (pair_id.total_mutated_positions == 0
            && usize::from(pair_id.aligned_positions) == ref_residues.len())
    {
        return wt_mpnn_3d_single_result(
            reference_accession,
            reference_pct_id,
            pair_id.aligned_positions,
            template_coverage_frac,
        );
    }

    let proj = FrameProjection::<Construct, Construct>::build(query_residues, ref_residues);
    let scored = score_aligned_candidate_mpnn_3d_only(
        query_residues,
        ref_residues,
        CandToRefAlignment::Projected(&proj),
        Mpnn3dScoringContext {
            ref_to_mpnn_atom,
            modeled_r_bounds: modeled_envelope_bounds(ref_to_mpnn_atom),
            mpnn_ddg_nats,
            buried_core_atom_mask: opts.buried_core_atom_mask,
            indel_3d_sites: opts.indel_3d_sites,
            atom_reliability: opts.atom_reliability,
            site_safety: opts.site_safety,
            exempt_initiator_met: false,
            parent_folded_core_span: opts.parent_folded_core_span,
            pos_offset0: 0,
            disulfide_track: opts.site_track.and_then(|t| {
                site_track_offset0_aligned(t, ref_residues.len(), 0, ref_residues.len())
                    .map(|off| (t, off))
            }),
        },
    );
    let delta_e_indep = mpnn_nats_to_bits(scored.scored_mpnn_nats) + scored.indel_bits;
    let delta_e_total = delta_e_indep;
    let site_annotation = resolve_batch_site_annotation(
        opts.site_track,
        &scored.events,
        pair_id.total_mutated_positions,
        SiteTrackFrameSpan {
            raw_parent_len: ref_residues.len(),
            cargo_offset0: 0,
            cargo_len: ref_residues.len(),
        },
    );
    let mut guards = site_annotation.guards;
    if !scored.unmodeled_3d_sites.is_empty() {
        guards = guards.with_unmodeled_3d_gap();
    }
    let has_scored_3d = pair_id.total_mutated_positions == 0 || scored.scored_sites > 0;
    let mpnn_3d_delta_e =
        (has_scored_3d && scored.mpnn_nats_finite && scored.raw_mpnn_nats.is_finite())
            .then_some(scored.raw_mpnn_nats);
    Mpnn3dSingleConstructResult {
        summary: ConstructFitnessSummary {
            mutated_positions: pair_id.total_mutated_positions,
            delta_e_indep,
            delta_e_epistatic: 0.0,
            delta_e_total,
            effect_class: (has_scored_3d && pair_id.alignment_denominator() > 0).then(|| {
                MutationalEffectClass::classify(MutationalEffectClassInput {
                    composite_score: delta_e_total,
                    msa_total_delta_e: None,
                    mpnn_3d_delta_e,
                    fitness_source: FitnessSource::Mpnn3dOnly,
                    guards,
                })
            }),
            reference_accession,
            reference_pct_id,
            mpnn_3d_delta_e,
            fitness_source: Some(FitnessSource::Mpnn3dOnly),
            fitness_scope: None,
            unscored_out_of_domain_positions: scored.unscored_positions,
        },
        aligned_positions: pair_id.aligned_positions,
        template_coverage_frac,
        worst_buried_core_site_bits: scored.worst_buried_core_site_bits,
    }
}

#[inline]
fn modeled_envelope_bounds(ref_to_mpnn_atom: &[Option<usize>]) -> Option<Span0<Construct>> {
    ref_to_mpnn_atom
        .iter()
        .position(Option::is_some)
        .zip(ref_to_mpnn_atom.iter().rposition(Option::is_some))
        .and_then(|(lo, hi)| span0_from_inclusive(lo, hi))
}

#[derive(Copy, Clone)]
struct Mpnn3dScoringContext<'a> {
    ref_to_mpnn_atom: &'a [Option<usize>],
    /// Half-open `[first_modeled_r, last_modeled_r + 1)` 0-based parent index envelope with 3D atom
    /// coverage; internal insertions outside this span abstain as `UnscoredOutsideCoverage`.
    modeled_r_bounds: Option<Span0<Construct>>,
    mpnn_ddg_nats: &'a [[f32; 20]],
    buried_core_atom_mask: Option<&'a [bool]>,
    indel_3d_sites: Option<&'a [Indel3dAtomSite]>,
    atom_reliability: Option<&'a [SiteFusionReliability]>,
    site_safety: EpistasisSiteSafetyContext<'a>,
    exempt_initiator_met: bool,
    parent_folded_core_span: Option<Span0<Construct>>,
    /// 0-based N-terminal offset of `ref_residues` inside the expressed parent construct
    /// (`0` when unstripped; `> 0` when scoring stripped cargo relative to a tagged expressed
    /// parent so all emitted 1-based positions, `events`, and `primary_edit` live natively in
    /// the expressed parent frame, `INV-AUDIT-ADT-TRUST-5`).
    pos_offset0: usize,
    disulfide_track: Option<(&'a PerResidue3dSiteTrack, usize)>,
}

impl Mpnn3dScoringContext<'_> {
    #[inline]
    fn junction_in_modeled_envelope(self, prev_r: usize, r_idx: usize) -> bool {
        self.modeled_r_bounds
            .is_some_and(|span| prev_r >= span.start_usize() && r_idx < span.end_usize())
    }

    #[inline]
    fn event_breaks_disulfide(self, ev: ConstructMutationEvent) -> bool {
        self.disulfide_track.is_some_and(|(track, off)| {
            event_hits_site_flag_with_offset(track, ev, off, Site1dFlags::DISULFIDE)
        })
    }
}

struct Mpnn3dCandidateScore {
    raw_mpnn_nats: f32,
    scored_mpnn_nats: f32,
    mpnn_nats_finite: bool,
    indel_bits: f32,
    scored_sites: u16,
    scored_edit_count: u16,
    mutated_sites: u16,
    unscored_positions: Vec<ConstructPos1>,
    unmodeled_3d_sites: Vec<ConstructPos1>,
    has_template_mismatch_abstained: bool,
    events: Vec<ConstructMutationEvent>,
    worst_buried_core_site_bits: Option<f32>,
    primary_edit: Option<PrimaryEditCandidate>,
    disulfide_break_site: Option<DisulfideBreakSite>,
}

/// Named readout for [`score_mpnn_deletion_run_detailed`] (`Copy`, stack-only).
#[derive(Copy, Clone, Debug)]
struct MpnnDeletionRunDetail {
    penalty_bits: f32,
    core_deleted: usize,
    kind: Option<PrimaryEditIndelKind>,
}

/// Named readout for [`partition_mpnn_cand_cargo`].
struct PartitionedMpnnCandCargo<'a> {
    cargo: &'a [Residue],
    stripped_n: bool,
    cassette_diff: super::batch_frame::CassetteDiffSummary,
}

/// Named readout for indel gap scoring helpers returning both penalty bits and scored edit count.
#[derive(Copy, Clone, Debug, Default)]
struct MpnnIndelGapOutcome {
    penalty_bits: f32,
    scored_edits: u16,
}

fn mpnn_deletion_indel_kind(s1: u16, e1: u16, is_core: bool) -> Option<PrimaryEditIndelKind> {
    let span = crate::types::ConstructSpan1::from_raw_1based(s1.max(1), e1.max(s1.max(1)))?;
    Some(if is_core {
        PrimaryEditIndelKind::MpnnCoreDel { span }
    } else {
        PrimaryEditIndelKind::Del { span }
    })
}

fn score_one_terminal_mpnn_truncation(
    start_r: usize,
    end_r_exclusive: usize,
    is_n_term: bool,
    env_bounds: Span0<Construct>,
    ref_residues: &[Residue],
    ctx: Mpnn3dScoringContext<'_>,
    indel_tracker: &mut PrimaryEditTracker,
) -> MpnnIndelGapOutcome {
    let (adj_pen, kind_opt) = if let Some(sites) = ctx.indel_3d_sites {
        let res = score_mpnn_3d_deletion_run(&Mpnn3dDeletionRequest {
            ref_residues,
            ref_to_atom: ctx.ref_to_mpnn_atom,
            sites,
            buried_core_atom_mask: ctx.buried_core_atom_mask,
            start_r,
            end_r_exclusive,
            env_bounds,
            parent_folded_core_span: ctx.parent_folded_core_span,
        });
        let s1 = u16::try_from(ctx.pos_offset0 + start_r + 1).unwrap_or(u16::MAX);
        let e1 = u16::try_from(ctx.pos_offset0 + end_r_exclusive).unwrap_or(u16::MAX);
        (
            res.penalty_bits,
            mpnn_deletion_indel_kind(s1, e1, res.core_deleted > 0),
        )
    } else {
        let detail = score_mpnn_deletion_run_detailed(
            start_r,
            end_r_exclusive,
            ctx.pos_offset0,
            ctx.ref_to_mpnn_atom,
            ctx.buried_core_atom_mask,
        );
        let outside_core = ctx.parent_folded_core_span.is_some_and(|core| {
            if is_n_term {
                end_r_exclusive <= core.start_usize()
            } else {
                start_r >= core.end_usize()
            }
        });
        let adj = if detail.core_deleted == 0 && outside_core {
            super::attenuate_terminal_idr_deletion(detail.penalty_bits)
        } else {
            detail.penalty_bits
        };
        (adj, detail.kind)
    };
    let scored_edits = if adj_pen < 0.0 {
        if let Some(kind) = kind_opt {
            indel_tracker.observe(PrimaryEditCandidate::Indel {
                kind,
                score_bits: adj_pen,
            });
        }
        1
    } else {
        0
    };
    MpnnIndelGapOutcome {
        penalty_bits: adj_pen,
        scored_edits,
    }
}

fn score_terminal_mpnn_truncations(
    first_r: Option<usize>,
    last_r: Option<usize>,
    ref_residues: &[Residue],
    ctx: Mpnn3dScoringContext<'_>,
    indel_tracker: &mut PrimaryEditTracker,
) -> MpnnIndelGapOutcome {
    let ref_len = ref_residues.len();
    let (Some(f_r), Some(l_r)) = (first_r, last_r) else {
        return MpnnIndelGapOutcome::default();
    };
    let Some(env_bounds) = span0_from_inclusive(0, ref_len.saturating_sub(1)) else {
        return MpnnIndelGapOutcome::default();
    };
    let mut pen = 0.0_f32;
    let mut scored_edits = 0u16;
    if f_r > 0 && !(ctx.exempt_initiator_met && f_r == 1) {
        let n_out = score_one_terminal_mpnn_truncation(
            0,
            f_r,
            true,
            env_bounds,
            ref_residues,
            ctx,
            indel_tracker,
        );
        pen += n_out.penalty_bits;
        scored_edits = scored_edits.saturating_add(n_out.scored_edits);
    }
    if l_r + 1 < ref_len {
        let c_out = score_one_terminal_mpnn_truncation(
            l_r + 1,
            ref_len,
            false,
            env_bounds,
            ref_residues,
            ctx,
            indel_tracker,
        );
        pen += c_out.penalty_bits;
        scored_edits = scored_edits.saturating_add(c_out.scored_edits);
    }
    MpnnIndelGapOutcome {
        penalty_bits: pen,
        scored_edits,
    }
}

fn score_mpnn_internal_gap(
    prev: (usize, usize),
    curr: (usize, usize),
    cand_residues: &[Residue],
    ref_residues: &[Residue],
    ctx: Mpnn3dScoringContext<'_>,
    indel_tracker: &mut PrimaryEditTracker,
) -> MpnnIndelGapOutcome {
    let (prev_q, prev_r) = prev;
    let (q_idx, r_idx) = curr;
    let mut pen_total = 0.0_f32;
    let mut scored_edits = 0u16;
    if r_idx > prev_r + 1 {
        let (del_pen, kind_opt) = if let Some(sites) = ctx.indel_3d_sites
            && let Some(env_bounds) = span0_from_inclusive(0, ref_residues.len().saturating_sub(1))
        {
            let res = score_mpnn_3d_deletion_run(&Mpnn3dDeletionRequest {
                ref_residues,
                ref_to_atom: ctx.ref_to_mpnn_atom,
                sites,
                buried_core_atom_mask: ctx.buried_core_atom_mask,
                start_r: prev_r + 1,
                end_r_exclusive: r_idx,
                env_bounds,
                parent_folded_core_span: ctx.parent_folded_core_span,
            });
            let s1 = u16::try_from(ctx.pos_offset0 + prev_r + 2).unwrap_or(u16::MAX);
            let e1 = u16::try_from(ctx.pos_offset0 + r_idx).unwrap_or(u16::MAX);
            (
                res.penalty_bits,
                mpnn_deletion_indel_kind(s1, e1, res.core_deleted > 0),
            )
        } else {
            let detail = score_mpnn_deletion_run_detailed(
                prev_r + 1,
                r_idx,
                ctx.pos_offset0,
                ctx.ref_to_mpnn_atom,
                ctx.buried_core_atom_mask,
            );
            (detail.penalty_bits, detail.kind)
        };
        pen_total += del_pen;
        if del_pen < 0.0 {
            scored_edits = scored_edits.saturating_add(1);
            if let Some(kind) = kind_opt {
                indel_tracker.observe(PrimaryEditCandidate::Indel {
                    kind,
                    score_bits: del_pen,
                });
            }
        }
    }
    if q_idx > prev_q + 1 && ctx.junction_in_modeled_envelope(prev_r, r_idx) {
        let ins_len = q_idx - (prev_q + 1);
        let pen = if let Some(sites) = ctx.indel_3d_sites {
            score_mpnn_3d_insertion_run(
                prev_r,
                r_idx,
                &cand_residues[prev_q + 1..q_idx],
                ctx.ref_to_mpnn_atom,
                sites,
            )
        } else {
            MPNN_3D_GAP_OPEN_BITS + MPNN_3D_COIL_EXTEND_BITS * (ins_len as f32)
        };
        pen_total += pen;
        scored_edits = scored_edits.saturating_add(1);
        let after_raw = u16::try_from(ctx.pos_offset0 + prev_r + 1)
            .unwrap_or(u16::MAX)
            .max(1);
        let ins_len_u16 = u16::try_from(ins_len).unwrap_or(u16::MAX);
        if let (Some(after), Some(len)) = (
            ConstructPos1::new(after_raw),
            core::num::NonZeroU16::new(ins_len_u16),
        ) {
            indel_tracker.observe(PrimaryEditCandidate::Indel {
                kind: PrimaryEditIndelKind::Ins {
                    after,
                    inserted_len: len,
                },
                score_bits: pen,
            });
        }
    }
    MpnnIndelGapOutcome {
        penalty_bits: pen_total,
        scored_edits,
    }
}

#[derive(Default)]
struct Mpnn3dSubAccum {
    raw_mpnn_nats: f32,
    scored_mpnn_nats: f32,
    mpnn_nats_finite: bool,
    worst_buried_core_site_bits: Option<f32>,
    sub_tracker: PrimaryEditTracker,
    disulfide_break_site: Option<DisulfideBreakSite>,
    mutated_sites: u16,
    scored_sites: u16,
    scored_edit_count: u16,
    unscored_positions: Vec<ConstructPos1>,
    unmodeled_3d_sites: Vec<ConstructPos1>,
    has_template_mismatch_abstained: bool,
    events: Vec<ConstructMutationEvent>,
}

impl Mpnn3dSubAccum {
    fn new() -> Self {
        Self {
            mpnn_nats_finite: true,
            ..Self::default()
        }
    }

    fn record_sub(
        &mut self,
        r_idx: usize,
        ref_aa: Residue,
        q_aa: Residue,
        ctx: Mpnn3dScoringContext<'_>,
    ) {
        self.mutated_sites = self.mutated_sites.saturating_add(1);
        let disp_pos1 = ctx.pos_offset0.saturating_add(r_idx).saturating_add(1);
        let pos1_opt = u16::try_from(disp_pos1).ok().and_then(ConstructPos1::new);
        let disp_pos = pos1_opt.or_else(|| ConstructPos1::new(u16::MAX));
        if let Some(pos1) = pos1_opt {
            let ev = ConstructMutationEvent::Sub { pos1 };
            self.events.push(ev);
            if self.disulfide_break_site.is_none() && ctx.event_breaks_disulfide(ev) {
                self.disulfide_break_site = Some(DisulfideBreakSite::Sub {
                    ref_aa,
                    pos: pos1,
                    cand_aa: q_aa,
                });
            }
        }
        let mut site_scored = false;
        let mapped_atom = ctx
            .ref_to_mpnn_atom
            .get(r_idx)
            .copied()
            .flatten()
            .filter(|&atom_idx| atom_idx < ctx.mpnn_ddg_nats.len());
        if mapped_atom.is_none()
            && let Some(pos1) = pos1_opt
        {
            self.unmodeled_3d_sites.push(pos1);
        }
        if let Some(atom_idx) = mapped_atom
            && ctx.site_safety.is_template_mismatched_atom(atom_idx)
        {
            self.has_template_mismatch_abstained = true;
        } else if let Some(atom_idx) = mapped_atom
            && let Some(row) = ctx.mpnn_ddg_nats.get(atom_idx)
        {
            match mpnn_relative_ddg(row, ref_aa, q_aa) {
                MpnnRelativeDdg::NonCanonicalResidue => {}
                MpnnRelativeDdg::NonFiniteTensor => {
                    self.mpnn_nats_finite = false;
                }
                MpnnRelativeDdg::Finite(ddg) => {
                    let site_rel = ctx
                        .atom_reliability
                        .and_then(|rel| rel.get(atom_idx).copied())
                        .unwrap_or(SiteFusionReliability::NEUTRAL);
                    let w0 = adaptive_mpnn_weight(MsaFusionContext::ZERO, site_rel);
                    if w0 > 0.0 {
                        site_scored = true;
                        self.scored_sites = self.scored_sites.saturating_add(1);
                        self.scored_edit_count = self.scored_edit_count.saturating_add(1);
                        self.raw_mpnn_nats += ddg;
                        let eff_ddg = if ctx.site_safety.is_cofactor_blind_atom(atom_idx) {
                            ddg.min(0.0)
                        } else {
                            ddg
                        };
                        self.scored_mpnn_nats += eff_ddg;
                        let bits = mpnn_nats_to_bits(eff_ddg);
                        if ctx
                            .buried_core_atom_mask
                            .and_then(|m| m.get(atom_idx).copied())
                            .unwrap_or(false)
                        {
                            self.worst_buried_core_site_bits = Some(
                                self.worst_buried_core_site_bits
                                    .map_or(bits, |cur: f32| cur.min(bits)),
                            );
                        }
                        if let Some(pos) = disp_pos {
                            self.sub_tracker
                                .observe(PrimaryEditCandidate::Substitution {
                                    ref_aa,
                                    pos,
                                    cand_aa: q_aa,
                                    score_bits: bits,
                                    display_score: ddg,
                                    style: PrimaryEditSubStyle::MpnnOnlyNats,
                                });
                        }
                    }
                }
            }
        }
        if !site_scored && let Some(pos1) = pos1_opt {
            self.unscored_positions.push(pos1);
        }
    }

    fn record_del_range(&mut self, start_r: usize, end_r: usize, ctx: Mpnn3dScoringContext<'_>) {
        if end_r <= start_r {
            return;
        }
        let pos_offset0 = ctx.pos_offset0;
        let ref_to_mpnn_atom = ctx.ref_to_mpnn_atom;
        let del_len = u16::try_from(end_r - start_r).unwrap_or(u16::MAX);
        self.mutated_sites = self.mutated_sites.saturating_add(del_len);
        if let (Ok(s1), Ok(e1)) = (
            u16::try_from(pos_offset0.saturating_add(start_r).saturating_add(1)),
            u16::try_from(pos_offset0.saturating_add(end_r)),
        ) {
            let ev = ConstructMutationEvent::DelSpan {
                start1: s1,
                end1: e1,
            };
            self.events.push(ev);
            if self.disulfide_break_site.is_none()
                && ctx.event_breaks_disulfide(ev)
                && let Some(span) =
                    crate::types::ConstructSpan1::from_raw_1based(s1.max(1), e1.max(s1.max(1)))
            {
                self.disulfide_break_site = Some(DisulfideBreakSite::DelSpan { span });
            }
        }
        for r in start_r..end_r {
            if ref_to_mpnn_atom.get(r).copied().flatten().is_none()
                && let Some(pos1) = u16::try_from(pos_offset0.saturating_add(r).saturating_add(1))
                    .ok()
                    .and_then(ConstructPos1::new)
            {
                self.unmodeled_3d_sites.push(pos1);
            }
        }
        let any_modeled =
            (start_r..end_r).any(|r| ref_to_mpnn_atom.get(r).copied().flatten().is_some());
        if any_modeled {
            self.scored_sites = self.scored_sites.saturating_add(del_len);
        } else {
            for r in start_r..end_r {
                if let Some(pos1) = u16::try_from(pos_offset0.saturating_add(r).saturating_add(1))
                    .ok()
                    .and_then(ConstructPos1::new)
                {
                    self.unscored_positions.push(pos1);
                }
            }
        }
    }

    fn record_gap_events(
        &mut self,
        prev: (usize, usize),
        curr: (usize, usize),
        ctx: Mpnn3dScoringContext<'_>,
    ) {
        let (prev_q, prev_r) = prev;
        let (q_idx, r_idx) = curr;
        if r_idx > prev_r + 1 {
            self.record_del_range(prev_r + 1, r_idx, ctx);
        }
        if q_idx > prev_q + 1 {
            let ins_len = u16::try_from(q_idx - (prev_q + 1)).unwrap_or(u16::MAX);
            self.mutated_sites = self.mutated_sites.saturating_add(ins_len);
            let anchor1 =
                u16::try_from(ctx.pos_offset0.saturating_add(prev_r).saturating_add(1)).ok();
            if let Some(a1) = anchor1 {
                self.events.push(ConstructMutationEvent::InsJunction {
                    after_pos1: a1,
                    inserted_len: ins_len,
                });
            }
            if ctx.junction_in_modeled_envelope(prev_r, r_idx) {
                self.scored_sites = self.scored_sites.saturating_add(ins_len);
            } else if let Some(pos1) = anchor1.and_then(|a1| ConstructPos1::new(a1.max(1))) {
                self.unscored_positions.push(pos1);
            }
        }
    }

    fn record_terminal_del_events(
        &mut self,
        first_r: Option<usize>,
        last_r: Option<usize>,
        ref_len: usize,
        ctx: Mpnn3dScoringContext<'_>,
    ) {
        if let Some(f_r) = first_r
            && f_r > 0
            && !(ctx.exempt_initiator_met && f_r == 1)
        {
            self.record_del_range(0, f_r, ctx);
        }
        if let Some(l_r) = last_r
            && l_r + 1 < ref_len
        {
            self.record_del_range(l_r + 1, ref_len, ctx);
        }
    }

    fn record_terminal_ins_events(
        &mut self,
        first_q: Option<usize>,
        last_q: Option<usize>,
        cand_len: usize,
        ref_len: usize,
        pos_offset0: usize,
    ) {
        if let Some(f_q) = first_q
            && f_q > 0
        {
            let ins_len = u16::try_from(f_q).unwrap_or(u16::MAX);
            let after_pos1 = u16::try_from(pos_offset0).unwrap_or(u16::MAX);
            self.mutated_sites = self.mutated_sites.saturating_add(ins_len);
            self.events.push(ConstructMutationEvent::InsJunction {
                after_pos1,
                inserted_len: ins_len,
            });
            if let Some(pos1) = ConstructPos1::new(after_pos1.max(1)) {
                self.unscored_positions.push(pos1);
            }
        }
        if let Some(l_q) = last_q
            && l_q + 1 < cand_len
        {
            let ins_len = u16::try_from(cand_len - (l_q + 1)).unwrap_or(u16::MAX);
            let after_pos1 = u16::try_from(pos_offset0.saturating_add(ref_len)).unwrap_or(u16::MAX);
            self.mutated_sites = self.mutated_sites.saturating_add(ins_len);
            self.events.push(ConstructMutationEvent::InsJunction {
                after_pos1,
                inserted_len: ins_len,
            });
            if let Some(pos1) = ConstructPos1::new(after_pos1.max(1)) {
                self.unscored_positions.push(pos1);
            }
        }
    }
}

/// Closed alignment input for [`score_aligned_candidate_mpnn_3d_only`] (`INV-1`, `Bug 1.6`):
/// either a Gotoh/fast-path [`FrameProjection`] or validated explicit `(cand_idx, ref_idx)` pairs.
#[derive(Copy, Clone)]
enum CandToRefAlignment<'a> {
    Projected(&'a FrameProjection<Construct, Construct>),
    ExplicitPairs(&'a [(u16, u16)]),
}

fn score_aligned_candidate_mpnn_3d_only(
    cand_residues: &[Residue],
    ref_residues: &[Residue],
    alignment: CandToRefAlignment<'_>,
    ctx: Mpnn3dScoringContext<'_>,
) -> Mpnn3dCandidateScore {
    let mut indel_bits = 0.0_f32;
    let mut indel_scored_edits = 0u16;
    let mut indel_tracker = PrimaryEditTracker::default();
    let (mut prev, mut first_r, mut last_r) = (None, None, None);
    let (mut first_q, mut last_q) = (None, None);
    let mut acc = Mpnn3dSubAccum::new();

    let mut visit_pair = |q_idx: usize, r_idx: usize| {
        let (Some(&q_aa), Some(&ref_aa)) = (cand_residues.get(q_idx), ref_residues.get(r_idx))
        else {
            return;
        };
        first_r.get_or_insert(r_idx);
        last_r = Some(r_idx);
        first_q.get_or_insert(q_idx);
        last_q = Some(q_idx);

        if let Some(prev_pair) = prev {
            acc.record_gap_events(prev_pair, (q_idx, r_idx), ctx);
            let gap = score_mpnn_internal_gap(
                prev_pair,
                (q_idx, r_idx),
                cand_residues,
                ref_residues,
                ctx,
                &mut indel_tracker,
            );
            indel_bits += gap.penalty_bits;
            indel_scored_edits = indel_scored_edits.saturating_add(gap.scored_edits);
        }
        prev = Some((q_idx, r_idx));

        if q_aa != ref_aa {
            acc.record_sub(r_idx, ref_aa, q_aa, ctx);
        }
    };

    match alignment {
        CandToRefAlignment::Projected(proj) => {
            for r_idx in 0..ref_residues.len() {
                if let Some(q_pos0) = proj.project_back_raw_0based(r_idx) {
                    visit_pair(q_pos0.as_usize(), r_idx);
                }
            }
        }
        CandToRefAlignment::ExplicitPairs(pairs) => {
            for &(q_u16, r_u16) in pairs {
                visit_pair(usize::from(q_u16), usize::from(r_u16));
            }
        }
    }

    acc.record_terminal_del_events(first_r, last_r, ref_residues.len(), ctx);
    acc.record_terminal_ins_events(
        first_q,
        last_q,
        cand_residues.len(),
        ref_residues.len(),
        ctx.pos_offset0,
    );
    let term =
        score_terminal_mpnn_truncations(first_r, last_r, ref_residues, ctx, &mut indel_tracker);
    indel_bits += term.penalty_bits;
    indel_scored_edits = indel_scored_edits.saturating_add(term.scored_edits);

    acc.unscored_positions.sort_unstable();
    acc.unscored_positions.dedup();
    acc.unmodeled_3d_sites.sort_unstable();
    acc.unmodeled_3d_sites.dedup();
    indel_tracker.merge(acc.sub_tracker);
    let primary_edit = (acc.mutated_sites > 0)
        .then(|| indel_tracker.resolve())
        .flatten();

    Mpnn3dCandidateScore {
        raw_mpnn_nats: acc.raw_mpnn_nats,
        scored_mpnn_nats: acc.scored_mpnn_nats,
        mpnn_nats_finite: acc.mpnn_nats_finite,
        indel_bits,
        scored_sites: acc.scored_sites,
        scored_edit_count: acc.scored_edit_count.saturating_add(indel_scored_edits),
        mutated_sites: acc.mutated_sites,
        unscored_positions: acc.unscored_positions,
        unmodeled_3d_sites: acc.unmodeled_3d_sites,
        has_template_mismatch_abstained: acc.has_template_mismatch_abstained,
        events: acc.events,
        worst_buried_core_site_bits: acc.worst_buried_core_site_bits,
        primary_edit,
        disulfide_break_site: acc.disulfide_break_site,
    }
}

fn score_mpnn_deletion_run_detailed(
    start_r: usize,
    end_r: usize,
    pos_offset0: usize,
    ref_to_mpnn_atom: &[Option<usize>],
    buried_core_atom_mask: Option<&[bool]>,
) -> MpnnDeletionRunDetail {
    let mut modeled_deleted = 0usize;
    let mut core_deleted = 0usize;
    for r in start_r..end_r {
        if let Some(atom_idx) = ref_to_mpnn_atom.get(r).copied().flatten() {
            modeled_deleted += 1;
            if buried_core_atom_mask
                .and_then(|m| m.get(atom_idx).copied())
                .unwrap_or(false)
            {
                core_deleted += 1;
            }
        }
    }
    let s1 = u16::try_from(pos_offset0 + start_r + 1).unwrap_or(u16::MAX);
    let e1 = u16::try_from(pos_offset0 + end_r).unwrap_or(u16::MAX);
    if modeled_deleted == 0 {
        return MpnnDeletionRunDetail {
            penalty_bits: 0.0,
            core_deleted: 0,
            kind: mpnn_deletion_indel_kind(s1, e1, false),
        };
    }
    let coil_deleted = modeled_deleted - core_deleted;
    let pen = MPNN_3D_GAP_OPEN_BITS
        + MPNN_3D_CORE_DEL_EXTEND_BITS * (core_deleted as f32)
        + MPNN_3D_COIL_EXTEND_BITS * (coil_deleted as f32);
    MpnnDeletionRunDetail {
        penalty_bits: pen,
        core_deleted,
        kind: mpnn_deletion_indel_kind(s1, e1, core_deleted > 0),
    }
}

/// Evaluates `1..=128` batch candidate constructs under orphan `Mpnn3dOnly` scoring
/// (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`), enforcing `< 50%` identity/coverage outlier tagging,
/// strictly monotonic structural indel penalties, and automatic `ParentAnchored` vs.
/// `DivergentOrtholog` batch-median centering.
struct RawMpnnBatchCand {
    construct_idx: u16,
    construct_label: String,
    status: BatchVariantStatus,
    mutated_sites: u16,
    scored_edit_count: u16,
    raw_bits: Option<f32>,
    raw_mpnn_nats: Option<f32>,
    raw_mono_da: Option<f64>,
    pct_id_to_ref: f32,
    unscored_positions: Vec<ConstructPos1>,
    unmodeled_3d_sites: Vec<ConstructPos1>,
    has_template_mismatch_abstained: bool,
    events: Vec<ConstructMutationEvent>,
    primary_edit: Option<PrimaryEditCandidate>,
    disulfide_break_site: Option<DisulfideBreakSite>,
}

fn mpnn_outlier_cand(
    construct_idx: u16,
    construct_label: String,
    kind: BatchOutlierKind,
    mutated_sites: u16,
    pct_id_to_ref: f32,
) -> RawMpnnBatchCand {
    RawMpnnBatchCand {
        construct_idx,
        construct_label,
        status: BatchVariantStatus::Outlier(kind),
        mutated_sites,
        scored_edit_count: 0,
        raw_bits: None,
        raw_mpnn_nats: None,
        raw_mono_da: None,
        pct_id_to_ref,
        unscored_positions: Vec::new(),
        unmodeled_3d_sites: Vec::new(),
        has_template_mismatch_abstained: false,
        events: Vec::new(),
        primary_edit: None,
        disulfide_break_site: None,
    }
}

#[derive(Copy, Clone)]
struct MpnnBatchParentFrame<'a> {
    cargo_ref: &'a [Residue],
    cargo_ref_to_atom: &'a [Option<usize>],
    cargo_folded_core_span: Option<Span0<Construct>>,
    cassette_spec: Option<super::batch_frame::ParentCassetteSpec<'a>>,
    cargo_pos_offset0: usize,
}

fn resolve_mpnn_batch_parent_frame<'a>(
    ref_residues: &'a [Residue],
    ref_to_mpnn_atom: &'a [Option<usize>],
    opts: Mpnn3dOnlyOptions<'a>,
) -> MpnnBatchParentFrame<'a> {
    if let Some(exp) = opts.expressed_parent_residues
        && exp.len() > ref_residues.len()
        && let Some(offset0) = exp
            .windows(ref_residues.len())
            .position(|w| w == ref_residues)
    {
        return MpnnBatchParentFrame {
            cargo_ref: ref_residues,
            cargo_ref_to_atom: ref_to_mpnn_atom,
            cargo_folded_core_span: opts.parent_folded_core_span,
            cassette_spec: Some(super::batch_frame::ParentCassetteSpec {
                raw: exp,
                cargo: ref_residues,
                cargo_offset0: offset0,
                stripped_n: offset0 > 0,
                stripped_c: offset0 + ref_residues.len() < exp.len(),
            }),
            cargo_pos_offset0: offset0,
        };
    }

    let p_strip =
        super::strip_non_homologous_terminal_cassette_detailed(ref_residues, ref_residues);
    let p_end = p_strip.offset0.saturating_add(p_strip.slice.len());
    if (p_strip.stripped_n_cassette || p_strip.stripped_c_cassette)
        && let Some(cargo_ref_to_atom) = ref_to_mpnn_atom.get(p_strip.offset0..p_end)
    {
        let cargo_folded_core_span = opts.parent_folded_core_span.and_then(|span| {
            let s = span.start_usize();
            let e = span.end_usize().checked_sub(1)?;
            let ns = s.saturating_sub(p_strip.offset0);
            let ne = e.checked_sub(p_strip.offset0)?;
            let max_idx = p_strip.slice.len().checked_sub(1)?;
            let ne = ne.min(max_idx);
            span0_from_inclusive(ns, ne)
        });
        return MpnnBatchParentFrame {
            cargo_ref: p_strip.slice,
            cargo_ref_to_atom,
            cargo_folded_core_span,
            cassette_spec: Some(super::batch_frame::ParentCassetteSpec {
                raw: ref_residues,
                cargo: p_strip.slice,
                cargo_offset0: p_strip.offset0,
                stripped_n: p_strip.stripped_n_cassette,
                stripped_c: p_strip.stripped_c_cassette,
            }),
            cargo_pos_offset0: p_strip.offset0,
        };
    }

    MpnnBatchParentFrame {
        cargo_ref: ref_residues,
        cargo_ref_to_atom: ref_to_mpnn_atom,
        cargo_folded_core_span: opts.parent_folded_core_span,
        cassette_spec: None,
        cargo_pos_offset0: 0,
    }
}

fn merge_mpnn_cassette_diff(
    scored: &mut Mpnn3dCandidateScore,
    cassette_diff: super::batch_frame::CassetteDiffSummary,
) {
    if !cassette_diff.unscored_positions.is_empty() {
        scored
            .unscored_positions
            .extend(cassette_diff.unscored_positions);
        scored.unscored_positions.sort_unstable();
        scored.unscored_positions.dedup();
    }
    if !cassette_diff.events.is_empty() {
        scored.events.extend(cassette_diff.events);
    }
}

fn partition_mpnn_cand_cargo<'a>(
    raw_residues: &'a [Residue],
    parent_frame: MpnnBatchParentFrame<'_>,
) -> PartitionedMpnnCandCargo<'a> {
    let stripped = super::strip_non_homologous_terminal_cassette_detailed(
        raw_residues,
        parent_frame.cargo_ref,
    );
    if let Some(parent_spec) = parent_frame.cassette_spec {
        let p = super::batch_frame::partition_cand_relative_to_parent_cassettes(
            raw_residues,
            stripped.slice,
            stripped.offset0,
            stripped.stripped_n_cassette,
            stripped.stripped_c_cassette,
            parent_spec,
        );
        PartitionedMpnnCandCargo {
            cargo: p.cargo,
            stripped_n: p.stripped_n,
            cassette_diff: p.cassette_diff,
        }
    } else {
        PartitionedMpnnCandCargo {
            cargo: stripped.slice,
            stripped_n: stripped.stripped_n_cassette,
            cassette_diff: super::batch_frame::CassetteDiffSummary::default(),
        }
    }
}

fn build_raw_mpnn_scored_cand(
    construct_idx: u16,
    construct_label: String,
    mutated_sites: u16,
    raw_mono_da: Option<f64>,
    pct_id_to_ref: f32,
    scored: Mpnn3dCandidateScore,
) -> RawMpnnBatchCand {
    let raw_bits = mpnn_nats_to_bits(scored.scored_mpnn_nats) + scored.indel_bits;
    if (mutated_sites > 0 && scored.scored_sites == 0) || !raw_bits.is_finite() {
        let status = fallback_unscored_batch_status(&scored.unscored_positions);
        return RawMpnnBatchCand {
            construct_idx,
            construct_label,
            status,
            mutated_sites,
            scored_edit_count: 0,
            raw_bits: None,
            raw_mpnn_nats: None,
            raw_mono_da,
            pct_id_to_ref,
            unscored_positions: scored.unscored_positions,
            unmodeled_3d_sites: scored.unmodeled_3d_sites,
            has_template_mismatch_abstained: scored.has_template_mismatch_abstained,
            events: scored.events,
            primary_edit: None,
            disulfide_break_site: None,
        };
    }
    let raw_mpnn_nats = (scored.mpnn_nats_finite
        && scored.raw_mpnn_nats.is_finite()
        && (mutated_sites == 0 || scored.scored_sites > 0))
        .then_some(scored.raw_mpnn_nats);
    RawMpnnBatchCand {
        construct_idx,
        construct_label,
        status: BatchVariantStatus::Scored,
        mutated_sites,
        scored_edit_count: scored.scored_edit_count,
        raw_bits: Some(raw_bits),
        raw_mpnn_nats,
        raw_mono_da,
        pct_id_to_ref,
        unscored_positions: scored.unscored_positions,
        unmodeled_3d_sites: scored.unmodeled_3d_sites,
        has_template_mismatch_abstained: scored.has_template_mismatch_abstained,
        events: scored.events,
        primary_edit: scored.primary_edit,
        disulfide_break_site: scored.disulfide_break_site,
    }
}

fn push_explicit_cassette_del(
    p_start: usize,
    p_end: usize,
    out: &mut super::batch_frame::CassetteDiffSummary,
) {
    if p_end <= p_start {
        return;
    }
    let len = u16::try_from(p_end - p_start).unwrap_or(u16::MAX);
    out.mutated_sites = out.mutated_sites.saturating_add(len);
    if let (Ok(s1), Ok(e1)) = (u16::try_from(p_start + 1), u16::try_from(p_end)) {
        out.events.push(ConstructMutationEvent::DelSpan {
            start1: s1,
            end1: e1,
        });
    }
    for p in p_start..p_end {
        if let Some(pos1) = u16::try_from(p + 1).ok().and_then(ConstructPos1::new) {
            out.unscored_positions.push(pos1);
        }
    }
}

fn push_explicit_cassette_ins(
    after_pos1: usize,
    ins_len: usize,
    out: &mut super::batch_frame::CassetteDiffSummary,
) {
    if ins_len == 0 {
        return;
    }
    let len = u16::try_from(ins_len).unwrap_or(u16::MAX);
    let a1 = u16::try_from(after_pos1).unwrap_or(u16::MAX);
    out.mutated_sites = out.mutated_sites.saturating_add(len);
    out.events.push(ConstructMutationEvent::InsJunction {
        after_pos1: a1,
        inserted_len: len,
    });
    if let Some(pos1) = ConstructPos1::new(a1.max(1)) {
        out.unscored_positions.push(pos1);
    }
}

fn extract_explicit_cassette_region(
    cand_raw: &[Residue],
    parent_raw: &[Residue],
    pairs: &[(u16, u16)],
    p_range: core::ops::Range<usize>,
    q_range: core::ops::Range<usize>,
    out: &mut super::batch_frame::CassetteDiffSummary,
) {
    if p_range.is_empty() && q_range.is_empty() {
        return;
    }
    let mut prev_p = p_range.start;
    let mut prev_q = q_range.start;
    for &(q_u16, p_u16) in pairs {
        let p = usize::from(p_u16);
        if p < p_range.start {
            continue;
        }
        if p >= p_range.end {
            break;
        }
        let q = usize::from(q_u16);
        if p > prev_p {
            push_explicit_cassette_del(prev_p, p, out);
        }
        if q > prev_q {
            push_explicit_cassette_ins(prev_p, q - prev_q, out);
        }
        if cand_raw.get(q) != parent_raw.get(p) {
            out.mutated_sites = out.mutated_sites.saturating_add(1);
            if let Some(pos1) = u16::try_from(p + 1).ok().and_then(ConstructPos1::new) {
                out.events.push(ConstructMutationEvent::Sub { pos1 });
                out.unscored_positions.push(pos1);
            }
        }
        prev_p = p + 1;
        prev_q = q + 1;
    }
    if prev_p < p_range.end {
        push_explicit_cassette_del(prev_p, p_range.end, out);
    }
    if prev_q < q_range.end {
        push_explicit_cassette_ins(p_range.end, q_range.end - prev_q, out);
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Batch size <= 128 fits in u16 and alignment counts <= 16384 fit cleanly in f32"
)]
fn score_explicit_mpnn_batch_entry(
    idx: usize,
    label: String,
    raw_residues: &[Residue],
    raw_mono_da: Option<f64>,
    parent_frame: MpnnBatchParentFrame<'_>,
    base_ctx: Mpnn3dScoringContext<'_>,
    edit_align: &ExplicitParentEditAlignment,
) -> RawMpnnBatchCand {
    let ref_residues = parent_frame.cargo_ref;
    let mut cargo_pairs = Vec::with_capacity(ref_residues.len());
    let win_start0 = parent_frame.cargo_pos_offset0;
    let win_end0 = win_start0.saturating_add(ref_residues.len());
    let Some(rebased) = edit_align.rebase_for_parent_window(win_start0..win_end0, &mut cargo_pairs)
    else {
        let mut_est = u16::try_from(ref_residues.len()).unwrap_or(u16::MAX);
        return mpnn_outlier_cand(
            idx as u16,
            label,
            BatchOutlierKind::UnalignedOutlier,
            mut_est,
            0.0,
        );
    };
    let cand_cargo = raw_residues
        .get(rebased.cand_start0..rebased.cand_end0)
        .unwrap_or(&[]);
    let aligned_positions = cargo_pairs.len();
    let exact_matches = cargo_pairs
        .iter()
        .filter(|&&(q, r)| cand_cargo.get(usize::from(q)) == ref_residues.get(usize::from(r)))
        .count();
    let max_len = ref_residues.len().max(cand_cargo.len());
    let pct_id = if aligned_positions == 0 {
        0.0
    } else {
        (exact_matches as f32) * 100.0 / (aligned_positions as f32)
    };
    let cov_pct = if max_len == 0 {
        0.0
    } else {
        (aligned_positions as f32) * 100.0 / (max_len as f32)
    };
    if pct_id < MPNN_3D_BATCH_MIN_ID_AND_COV_PCT || cov_pct < MPNN_3D_BATCH_MIN_ID_AND_COV_PCT {
        let mut_est = u16::try_from(max_len.saturating_sub(exact_matches)).unwrap_or(u16::MAX);
        return mpnn_outlier_cand(
            idx as u16,
            label,
            BatchOutlierKind::UnalignedOutlier,
            mut_est,
            pct_id,
        );
    }

    let mut cassette_diff = super::batch_frame::CassetteDiffSummary::default();
    if let Some(spec) = parent_frame.cassette_spec {
        let cargo_end = parent_frame
            .cargo_pos_offset0
            .saturating_add(ref_residues.len());
        extract_explicit_cassette_region(
            raw_residues,
            spec.raw,
            &edit_align.cand_to_parent_pairs,
            0..parent_frame.cargo_pos_offset0,
            0..rebased.cand_start0,
            &mut cassette_diff,
        );
        extract_explicit_cassette_region(
            raw_residues,
            spec.raw,
            &edit_align.cand_to_parent_pairs,
            cargo_end..spec.raw.len(),
            rebased.cand_end0..raw_residues.len(),
            &mut cassette_diff,
        );
    } else {
        if rebased.cand_start0 > 0 {
            push_explicit_cassette_ins(0, rebased.cand_start0, &mut cassette_diff);
        }
        if rebased.cand_end0 < raw_residues.len() {
            push_explicit_cassette_ins(
                ref_residues.len(),
                raw_residues.len() - rebased.cand_end0,
                &mut cassette_diff,
            );
        }
    }
    let entry_ctx = Mpnn3dScoringContext {
        exempt_initiator_met: false,
        ..base_ctx
    };
    let mut scored = score_aligned_candidate_mpnn_3d_only(
        cand_cargo,
        ref_residues,
        CandToRefAlignment::ExplicitPairs(&cargo_pairs),
        entry_ctx,
    );
    let mutated_sites = scored
        .mutated_sites
        .saturating_add(cassette_diff.mutated_sites);
    merge_mpnn_cassette_diff(&mut scored, cassette_diff);
    build_raw_mpnn_scored_cand(
        idx as u16,
        label,
        mutated_sites,
        raw_mono_da,
        pct_id,
        scored,
    )
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Batch size <= 128 fits in u16 and alignment counts <= 16384 fit cleanly in f32"
)]
fn score_single_mpnn_batch_entry(
    idx: usize,
    raw_entry: &str,
    parent_frame: MpnnBatchParentFrame<'_>,
    base_ctx: Mpnn3dScoringContext<'_>,
    invalid_entry_indices: &[usize],
    explicit_edit: Option<&ExplicitParentEditAlignment>,
) -> anyhow::Result<RawMpnnBatchCand> {
    let ref_residues = parent_frame.cargo_ref;
    let (label, raw_residues) = parse_labeled_construct_sequence_tolerant(raw_entry, idx)?;
    if invalid_entry_indices.binary_search(&idx).is_ok() {
        return Ok(mpnn_outlier_cand(
            idx as u16,
            label,
            BatchOutlierKind::InvalidSequenceInput,
            0,
            0.0,
        ));
    }
    if raw_residues.is_empty() {
        return Ok(mpnn_outlier_cand(
            idx as u16,
            label,
            BatchOutlierKind::EmptySequence,
            0,
            0.0,
        ));
    }
    if crate::biophysics::evaluate_nucleotide_like_sequence(&raw_residues).is_some() {
        return Ok(mpnn_outlier_cand(
            idx as u16,
            label,
            BatchOutlierKind::NucleotideLike,
            0,
            0.0,
        ));
    }
    let raw_mono_da = monoisotopic_mass_da_for_residues(&raw_residues);
    let parent_expressed_len = parent_frame
        .cassette_spec
        .map_or(ref_residues.len(), |s| s.raw.len());
    if let Some(edit_align) =
        explicit_edit.filter(|e| e.matches_lengths(parent_expressed_len, raw_residues.len()))
    {
        return Ok(score_explicit_mpnn_batch_entry(
            idx,
            label,
            &raw_residues,
            raw_mono_da,
            parent_frame,
            base_ctx,
            edit_align,
        ));
    }
    let partitioned = partition_mpnn_cand_cargo(&raw_residues, parent_frame);
    let residues = partitioned.cargo;
    let eff_stripped_n = partitioned.stripped_n;
    let cassette_diff = partitioned.cassette_diff;
    let pair_id = compute_pairwise_indel_consistent_identity(residues, ref_residues);
    let pct_id = pair_id.pct_id();
    let cov_pct = f32::from(pair_id.aligned_positions) * 100.0
        / (ref_residues.len() as f32).max(residues.len() as f32);
    if pct_id < MPNN_3D_BATCH_MIN_ID_AND_COV_PCT || cov_pct < MPNN_3D_BATCH_MIN_ID_AND_COV_PCT {
        return Ok(mpnn_outlier_cand(
            idx as u16,
            label,
            BatchOutlierKind::UnalignedOutlier,
            pair_id.total_mutated_positions,
            pct_id,
        ));
    }
    let proj = FrameProjection::<Construct, Construct>::build(residues, ref_residues);
    let entry_ctx = Mpnn3dScoringContext {
        exempt_initiator_met: eff_stripped_n
            && ref_residues.first() == Some(&Residue::M)
            && (residues.first() != Some(&Residue::M) || ref_residues.get(1) == Some(&Residue::M)),
        ..base_ctx
    };
    let mut scored = score_aligned_candidate_mpnn_3d_only(
        residues,
        ref_residues,
        CandToRefAlignment::Projected(&proj),
        entry_ctx,
    );
    let mutated_sites = scored
        .mutated_sites
        .max(pair_id.total_mutated_positions)
        .saturating_add(cassette_diff.mutated_sites);
    merge_mpnn_cassette_diff(&mut scored, cassette_diff);
    Ok(build_raw_mpnn_scored_cand(
        idx as u16,
        label,
        mutated_sites,
        raw_mono_da,
        pct_id,
        scored,
    ))
}

pub fn evaluate_mpnn_3d_only_batch(
    ref_residues: &[Residue],
    ref_to_mpnn_atom: &[Option<usize>],
    mpnn_ddg_nats: &[[f32; 20]],
    buried_core_atom_mask: Option<&[bool]>,
    construct_seqs: &[String],
) -> anyhow::Result<BatchEvalResult> {
    evaluate_mpnn_3d_only_batch_with_options(
        ref_residues,
        ref_to_mpnn_atom,
        mpnn_ddg_nats,
        buried_core_atom_mask,
        construct_seqs,
        None,
    )
}

#[derive(Copy, Clone, Debug)]
struct MpnnBatchAnchor {
    ranking_mode: BatchRankingMode,
    bits_anchor: f32,
    mpnn_nats_anchor: Option<f32>,
}

fn resolve_mpnn_batch_mode_and_anchor(raw_cands: &[RawMpnnBatchCand]) -> MpnnBatchAnchor {
    let aligned_scores: Vec<f32> = raw_cands
        .iter()
        .filter(|c| c.status == BatchVariantStatus::Scored)
        .filter_map(|c| c.raw_bits)
        .collect();
    let all_parent_anchored = raw_cands
        .iter()
        .filter(|c| !c.status.is_outlier())
        .all(|c| c.pct_id_to_ref >= MIN_BATCH_PARENT_IDENTITY_PCT);
    let ranking_mode = if !aligned_scores.is_empty() && all_parent_anchored {
        BatchRankingMode::ParentAnchored
    } else {
        BatchRankingMode::DivergentOrtholog
    };
    if ranking_mode == BatchRankingMode::DivergentOrtholog && !aligned_scores.is_empty() {
        let bits_anchor = median_f32_slice(aligned_scores).unwrap_or(0.0);
        let aligned_nats: Option<Vec<f32>> = raw_cands
            .iter()
            .filter(|c| c.status == BatchVariantStatus::Scored)
            .map(|c| c.raw_mpnn_nats.filter(|v| v.is_finite()))
            .collect();
        let mpnn_nats_anchor = aligned_nats.and_then(median_f32_slice);
        MpnnBatchAnchor {
            ranking_mode,
            bits_anchor,
            mpnn_nats_anchor,
        }
    } else {
        MpnnBatchAnchor {
            ranking_mode,
            bits_anchor: 0.0,
            mpnn_nats_anchor: Some(0.0),
        }
    }
}

/// Evaluates `1..=128` batch candidate constructs under orphan `Mpnn3dOnly` scoring with optional
/// half-open `0-based` `parent_folded_core_span` for terminal IDR deletion attenuation (`RW-3`).
pub fn evaluate_mpnn_3d_only_batch_with_options(
    ref_residues: &[Residue],
    ref_to_mpnn_atom: &[Option<usize>],
    mpnn_ddg_nats: &[[f32; 20]],
    buried_core_atom_mask: Option<&[bool]>,
    construct_seqs: &[String],
    parent_folded_core_span: Option<Span0<Construct>>,
) -> anyhow::Result<BatchEvalResult> {
    evaluate_mpnn_3d_only_batch_with_3d_options(
        ref_residues,
        ref_to_mpnn_atom,
        mpnn_ddg_nats,
        construct_seqs,
        Mpnn3dOnlyOptions {
            buried_core_atom_mask,
            parent_folded_core_span,
            ..Mpnn3dOnlyOptions::default()
        },
    )
}

fn resolve_mpnn_batch_delta_mass_and_sites(
    c: &RawMpnnBatchCand,
    is_parent_anchored: bool,
    status: BatchVariantStatus,
    parent_frame: MpnnBatchParentFrame<'_>,
    site_track: Option<&PerResidue3dSiteTrack>,
    expressed_parent_mono_da: Option<f64>,
    disulfide_redox: DisulfideRedoxState,
) -> (Option<f64>, BatchSiteAnnotation) {
    if !is_parent_anchored || status.is_outlier() {
        return (None, BatchSiteAnnotation::default());
    }
    let raw_parent_len = parent_frame
        .cassette_spec
        .map_or(parent_frame.cargo_ref.len(), |s| s.raw.len());
    let site_span = SiteTrackFrameSpan {
        raw_parent_len,
        cargo_offset0: parent_frame.cargo_pos_offset0,
        cargo_len: parent_frame.cargo_ref.len(),
    };
    let broken_intrachain_ss = if disulfide_redox.is_oxidized() && c.mutated_sites > 0 {
        site_track.map_or(0, |t| {
            super::site_context::count_distinct_broken_intrachain_disulfides_aligned(
                t,
                &c.events,
                site_span.raw_parent_len,
                site_span.cargo_offset0,
                site_span.cargo_len,
            )
        })
    } else {
        0
    };
    let delta_mass_da = compute_delta_mass_da_from_mono_with_redox(
        c.raw_mono_da,
        expressed_parent_mono_da,
        broken_intrachain_ss,
        disulfide_redox,
    );
    let site_annotation =
        resolve_batch_site_annotation(site_track, &c.events, c.mutated_sites, site_span);
    (delta_mass_da, site_annotation)
}

/// Evaluates `1..=128` batch candidate constructs under orphan `Mpnn3dOnly` scoring with optional
/// physics-grounded 3D indel scoring ([`Mpnn3dOnlyOptions`], `INV-INDEL-3D-PHYSICS-1`).
fn finalize_mpnn_batch_entry(
    c: RawMpnnBatchCand,
    anchor: MpnnBatchAnchor,
    parent_frame: MpnnBatchParentFrame<'_>,
    site_track: Option<&PerResidue3dSiteTrack>,
    expressed_parent_mono_da: Option<f64>,
    disulfide_redox: DisulfideRedoxState,
) -> ConstructBatchRankEntry {
    let is_parent_anchored = anchor.ranking_mode == BatchRankingMode::ParentAnchored;
    let composite_score = (c.status == BatchVariantStatus::Scored)
        .then_some(c.raw_bits)
        .flatten()
        .and_then(|raw| {
            let s = raw - anchor.bits_anchor;
            s.is_finite().then(|| clean_zero_f32(s))
        });
    let status = if c.status == BatchVariantStatus::Scored && composite_score.is_none() {
        fallback_unscored_batch_status(&c.unscored_positions)
    } else {
        c.status
    };
    let (delta_mass_da, site_annotation) = resolve_mpnn_batch_delta_mass_and_sites(
        &c,
        is_parent_anchored,
        status,
        parent_frame,
        site_track,
        expressed_parent_mono_da,
        disulfide_redox,
    );
    if status != BatchVariantStatus::Scored {
        return unscored_batch_rank_entry(UnscoredBatchEntrySpec {
            construct_idx: c.construct_idx,
            construct_label: c.construct_label,
            status,
            mutated_sites: c.mutated_sites,
            ultraconserved_violations: 0,
            unscored_positions: c.unscored_positions,
            delta_mass_da,
            unmodeled_3d_sites: c.unmodeled_3d_sites,
            has_template_mismatch_abstained: c.has_template_mismatch_abstained,
            site_annotation,
        });
    }
    let mpnn_3d_delta_e = subtract_finite_mpnn_nats(c.raw_mpnn_nats, anchor.mpnn_nats_anchor);
    let mut guards = site_annotation.guards;
    if !c.unmodeled_3d_sites.is_empty() {
        guards = guards.with_unmodeled_3d_gap();
    }
    let effect_class = is_parent_anchored
        .then(|| {
            composite_score.map(|score| {
                MutationalEffectClass::classify(MutationalEffectClassInput {
                    composite_score: score,
                    msa_total_delta_e: None,
                    mpnn_3d_delta_e,
                    fitness_source: FitnessSource::Mpnn3dOnly,
                    guards,
                })
            })
        })
        .flatten();
    scored_batch_rank_entry(ScoredBatchEntrySpec {
        construct_idx: c.construct_idx,
        construct_label: c.construct_label,
        ranking_mode: anchor.ranking_mode,
        mutated_sites: c.mutated_sites,
        scored_edit_count: c.scored_edit_count,
        scores: ParentAnchoredAxisScores {
            msa_delta_e: None,
            delta_e_epistatic: None,
            mpnn_3d_delta_e,
            composite_score,
        },
        ultraconserved_violations: 0,
        effect_class,
        unscored_positions: c.unscored_positions,
        primary_edit: c.primary_edit,
        disulfide_break_site: c.disulfide_break_site,
        site_annotation,
        delta_mass_da,
        unmodeled_3d_sites: c.unmodeled_3d_sites,
        has_template_mismatch_abstained: c.has_template_mismatch_abstained,
    })
}

pub fn evaluate_mpnn_3d_only_batch_with_3d_options(
    ref_residues: &[Residue],
    ref_to_mpnn_atom: &[Option<usize>],
    mpnn_ddg_nats: &[[f32; 20]],
    construct_seqs: &[String],
    opts: Mpnn3dOnlyOptions<'_>,
) -> anyhow::Result<BatchEvalResult> {
    validate_batch_construct_seqs(construct_seqs)?;
    if ref_residues.is_empty() || mpnn_ddg_nats.is_empty() {
        anyhow::bail!(
            "3D template residues and MPNN log-odds are required for orphan batch ranking"
        );
    }

    let aligned_explicit_edits = opts
        .explicit_edits
        .filter(|edits| edits.len() == construct_seqs.len());
    let parent_frame = resolve_mpnn_batch_parent_frame(ref_residues, ref_to_mpnn_atom, opts);
    let raw_parent_len = parent_frame
        .cassette_spec
        .map_or(parent_frame.cargo_ref.len(), |s| s.raw.len());
    let disulfide_track = opts.site_track.and_then(|t| {
        site_track_offset0_aligned(
            t,
            raw_parent_len,
            parent_frame.cargo_pos_offset0,
            parent_frame.cargo_ref.len(),
        )
        .map(|off| (t, off))
    });
    let base_ctx = Mpnn3dScoringContext {
        ref_to_mpnn_atom: parent_frame.cargo_ref_to_atom,
        modeled_r_bounds: modeled_envelope_bounds(parent_frame.cargo_ref_to_atom),
        mpnn_ddg_nats,
        buried_core_atom_mask: opts.buried_core_atom_mask,
        indel_3d_sites: opts.indel_3d_sites,
        atom_reliability: opts.atom_reliability,
        site_safety: opts.site_safety,
        exempt_initiator_met: false,
        parent_folded_core_span: parent_frame.cargo_folded_core_span,
        pos_offset0: parent_frame.cargo_pos_offset0,
        disulfide_track,
    };
    let mut raw_cands = Vec::with_capacity(construct_seqs.len());
    for (idx, raw_entry) in construct_seqs.iter().enumerate() {
        raw_cands.push(score_single_mpnn_batch_entry(
            idx,
            raw_entry,
            parent_frame,
            base_ctx,
            opts.invalid_entry_indices,
            aligned_explicit_edits.and_then(|edits| edits.get(idx)),
        )?);
    }

    let anchor = resolve_mpnn_batch_mode_and_anchor(&raw_cands);
    let expressed_parent_mono_da = (anchor.ranking_mode == BatchRankingMode::ParentAnchored)
        .then(|| {
            monoisotopic_mass_da_for_residues(
                opts.expressed_parent_residues.unwrap_or(ref_residues),
            )
        })
        .flatten();
    let mut entries: Vec<ConstructBatchRankEntry> = raw_cands
        .into_iter()
        .map(|c| {
            finalize_mpnn_batch_entry(
                c,
                anchor,
                parent_frame,
                opts.site_track,
                expressed_parent_mono_da,
                opts.disulfide_redox,
            )
        })
        .collect();

    sort_and_rank_batch_entries(&mut entries);
    Ok(BatchEvalResult {
        meta: BatchLeaderboardMeta {
            ranking_mode: anchor.ranking_mode,
            fitness_source: FitnessSource::Mpnn3dOnly,
            neff: None,
            mpnn_model: opts.model_label.map(str::to_owned),
            multi_mutant_mode: detect_batch_multi_mutant_mode(&entries, false),
        },
        entries,
    })
}

/// Evaluates an orphan / shallow-MSA windowed in-silico DMS scan (`W <= 64`) directly from
/// Dutton (2024) `ProteinMPNN` 3D single-mutant log-odds (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`),
/// emitting `centroid_col: None`, `centroid_span: None`, `locked_columns_hex: None`, and
/// `fitness_source: Some(FitnessSource::Mpnn3dOnly)`.
pub fn scan_windowed_dms_mpnn_3d_only(
    base_residues: &[Residue],
    base_to_mpnn_atom: &[Option<usize>],
    mpnn_ddg_nats: &[[f32; 20]],
    span_start_1idx: u16,
    span_end_1idx: u16,
    top_k: usize,
) -> anyhow::Result<WindowedDmsReport> {
    scan_windowed_dms_mpnn_3d_only_with_extra_locks(
        base_residues,
        base_to_mpnn_atom,
        mpnn_ddg_nats,
        span_start_1idx,
        span_end_1idx,
        top_k,
        None,
    )
}

/// Evaluates an orphan / shallow-MSA windowed in-silico DMS scan (`W <= 64`) directly from
/// Dutton (2024) `ProteinMPNN` 3D single-mutant log-odds while honoring optional verified 3D
/// cofactor/pocket column locks (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`, `INV-DMS-COFACTOR-LOCK-1`).
pub fn scan_windowed_dms_mpnn_3d_only_with_extra_locks(
    base_residues: &[Residue],
    base_to_mpnn_atom: &[Option<usize>],
    mpnn_ddg_nats: &[[f32; 20]],
    span_start_1idx: u16,
    span_end_1idx: u16,
    top_k: usize,
    extra_locked_construct_mask: Option<&[bool]>,
) -> anyhow::Result<WindowedDmsReport> {
    scan_windowed_dms_mpnn_3d_only_with_safety(
        base_residues,
        base_to_mpnn_atom,
        mpnn_ddg_nats,
        (span_start_1idx, span_end_1idx, top_k),
        extra_locked_construct_mask,
        EpistasisSiteSafetyContext::default(),
    )
}

fn push_mpnn_3d_only_dms_site_singles(
    pos1: ConstructPos1,
    ref_aa: Residue,
    row: &[f32; 20],
    cofactor_blind: bool,
    redox_regime: CompartmentRedoxRegime,
    singles: &mut Vec<DmsSingleMutantEntry>,
) {
    let Some(ref_ddg) = mpnn_row_ref_baseline(row, ref_aa).into_finite() else {
        return;
    };
    let ref_char = ref_aa.to_char();
    let pos1_raw = pos1.get();
    for &cand_aa in &Residue::ALL[..20] {
        if cand_aa == ref_aa {
            continue;
        }
        let Some(ddg) =
            mpnn_relative_ddg_from_baseline(row, ref_ddg, cand_aa.as_usize()).into_finite()
        else {
            continue;
        };
        let eff_ddg = if cofactor_blind { ddg.min(0.0) } else { ddg };
        let mut_char = cand_aa.to_char();
        singles.push(DmsSingleMutantEntry {
            rank: 0,
            centroid_col: None,
            construct_pos: Some(pos1),
            wt_aa: ref_char,
            mut_aa: mut_char,
            mutation_code: format!("{ref_char}{pos1_raw}{mut_char}"),
            composite_score: mpnn_nats_to_bits(eff_ddg),
            msa_delta_e: None,
            delta_e_epistatic: None,
            mpnn_3d_delta_e: Some(ddg),
            ultraconserved: false,
            redox_cys_warning: redox_regime.flags_unpaired_cys(ref_aa, cand_aa),
        });
    }
}

/// Evaluates an orphan / shallow-MSA windowed in-silico DMS scan (`W <= 64`) with explicit
/// [`EpistasisSiteSafetyContext`] (cofactor-blind metal/disulfide positive-credit clamp +
/// oxidizing `-> Cys` flagging, `INV-T1-8`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "Window columns <= 64 and evaluated singles <= 1216 fit in u16/u32"
)]
pub fn scan_windowed_dms_mpnn_3d_only_with_safety(
    base_residues: &[Residue],
    base_to_mpnn_atom: &[Option<usize>],
    mpnn_ddg_nats: &[[f32; 20]],
    (span_start_1idx, span_end_1idx, top_k): (u16, u16, usize),
    extra_locked_construct_mask: Option<&[bool]>,
    site_safety: EpistasisSiteSafetyContext<'_>,
) -> anyhow::Result<WindowedDmsReport> {
    if base_residues.is_empty() {
        anyhow::bail!("Construct sequence is empty");
    }
    let validated = validate_dms_window_span(
        base_residues.len(),
        span_start_1idx,
        span_end_1idx,
        "construct",
    )?;
    let span = ConstructSpan1::from_raw_1based(validated.start_1idx, validated.end_1idx)
        .ok_or_else(|| anyhow::anyhow!("Invalid construct scan_mutagenesis_span"))?;
    let effective_k = effective_dms_top_k(top_k);

    let mut singles = Vec::with_capacity(usize::from(validated.width) * 19);
    let mut modeled_cols = 0u16;
    let mut locked_positions: Vec<u16> = Vec::new();
    let mut unaligned_positions: Vec<u16> = Vec::new();
    for pos1_raw in span_start_1idx..=span_end_1idx {
        let Some(pos1) = ConstructPos1::new(pos1_raw) else {
            continue;
        };
        let pos0 = pos1.to_0based().as_usize();
        let Some(&ref_aa) = base_residues.get(pos0) else {
            unaligned_positions.push(pos1_raw);
            continue;
        };
        if canonical_aa_index(ref_aa).is_none() {
            unaligned_positions.push(pos1_raw);
            continue;
        }
        let Some(atom_idx) = base_to_mpnn_atom.get(pos0).copied().flatten() else {
            unaligned_positions.push(pos1_raw);
            continue;
        };
        if site_safety.is_template_mismatched_atom(atom_idx) {
            unaligned_positions.push(pos1_raw);
            continue;
        }
        let Some(row) = mpnn_ddg_nats.get(atom_idx) else {
            unaligned_positions.push(pos1_raw);
            continue;
        };
        modeled_cols = modeled_cols.saturating_add(1);
        let locked = extra_locked_construct_mask
            .and_then(|m| m.get(pos0).copied())
            .unwrap_or(false);
        if locked {
            locked_positions.push(pos1_raw);
            continue;
        }
        let cofactor_blind = site_safety.is_cofactor_blind_atom(atom_idx);
        push_mpnn_3d_only_dms_site_singles(
            pos1,
            ref_aa,
            row,
            cofactor_blind,
            site_safety.redox_regime,
            &mut singles,
        );
    }

    let evaluated_single_mutants = singles.len() as u32;
    sort_truncate_and_rank_dms_singles(&mut singles, effective_k);

    let oxidizing_redox_cys_note = finalize_dms_redox_cys_note(site_safety.redox_regime, &singles);
    let locked_count = locked_positions.len() as u16;
    Ok(WindowedDmsReport {
        target: DmsWindowTarget::Construct { span },
        centroid_span: None,
        window_cols: modeled_cols,
        evaluated_single_mutants,
        mutable_columns_count: modeled_cols.saturating_sub(locked_count),
        locked_columns_count: locked_count,
        locked_positions,
        unaligned_positions,
        top_single_mutants: singles,
        fitness_source: Some(FitnessSource::Mpnn3dOnly),
        oxidizing_redox_cys_note,
    })
}

#[cfg(test)]
mod rm162_tests {
    use super::*;
    use crate::epistasis::indel_3d::{
        DeletionScoreRequest, Indel3dAtomSite, Indel3dContext, IndelSsClass,
        score_deletion_run_boltzmann_with_3d,
    };
    use crate::epistasis::indel_hmm::ColumnIndelProfile;
    use crate::epistasis::types::{ApcMiInitMode, BatchDeletionPolicy, HoistedEpistasisBuildInput};
    use crate::epistasis::{ColumnEpistasisReport, EpistasisCoordinateFrame};
    use crate::types::ClusterId;

    fn dummy_table_with_model(
        effective_neff: f32,
        sampled_rows: u16,
        fitness_model: EpistaticFitnessModel,
    ) -> HoistedClusterEpistasisTable {
        let centroid = vec![Residue::A; 4];
        let mut table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
            centroid_residues: centroid.clone(),
            sampled_rows,
            effective_neff: effective_neff.max(0.0),
            col_residue_masks: Vec::new(),
            dms_delta_e: vec![[0.0; 20]; 4],
            ultraconserved_flags: vec![false; 4],
            dominant_residues: centroid,
            epistasis_report: ColumnEpistasisReport {
                cluster_id: ClusterId::new(1).expect("cluster id"),
                evaluated_seqs: u32::from(sampled_rows),
                active_columns: 4,
                coordinate_frame: EpistasisCoordinateFrame::Centroid,
                top_couplings: Vec::new(),
            },
            apc_init: ApcMiInitMode::ComputeIfDeep,
        });
        table.effective_neff = effective_neff;
        table.sampled_rows = sampled_rows;
        table.fitness_model = fitness_model;
        table
    }

    #[test]
    fn site_membrane_context_lattice_join_and_oligomer_fusion_math() {
        assert_eq!(core::mem::size_of::<SiteMembraneContext>(), 1);
        assert_eq!(core::mem::size_of::<Option<SiteMembraneContext>>(), 1);
        assert_eq!(core::mem::size_of::<SiteFusionReliability>(), 6);

        assert_eq!(
            SiteMembraneContext::SOLUBLE
                .with_oligomer_interface()
                .with_transmembrane(),
            SiteMembraneContext::TRANSMEMBRANE_OLIGOMER_INTERFACE
        );
        assert_eq!(
            SiteMembraneContext::SOLUBLE
                .with_transmembrane()
                .with_oligomer_interface(),
            SiteMembraneContext::TRANSMEMBRANE_OLIGOMER_INTERFACE
        );
        assert!(SiteMembraneContext::TRANSMEMBRANE_OLIGOMER_INTERFACE.is_transmembrane());
        assert!(SiteMembraneContext::TRANSMEMBRANE_OLIGOMER_INTERFACE.is_oligomer_interface());
        assert!(!SiteMembraneContext::SOLUBLE_OLIGOMER_INTERFACE.is_transmembrane());
        assert!(SiteMembraneContext::SOLUBLE_OLIGOMER_INTERFACE.is_oligomer_interface());

        let msa = MsaFusionContext::new_sanitized(400.0, 1.0);
        let exposed_mono = SiteFusionReliability {
            hse_up: 3,
            confidence: SiteStructuralConfidence::ExperimentalOrdered,
            membrane: SiteMembraneContext::SOLUBLE,
            circular_variance: OptionalUnitQ8::from_unit_f32(0.4),
            patch_conservation: OptionalUnitQ8::NONE,
        };
        let exposed_olig = exposed_mono.with_oligomer_interface();

        // On unconserved contacts (C_eff == 0), RSALOR stays identical (zero noise amplification);
        // on conserved oligomeric interfaces (C_eff > 0), sqrt(C_eff) smoothly lifts MSA attenuation.
        assert_eq!(
            exposed_olig.rsalor_msa_scale(msa, 0.0).to_bits(),
            exposed_mono.rsalor_msa_scale(msa, 0.0).to_bits()
        );
        let rsalor_mono_cons = exposed_mono.rsalor_msa_scale(msa, 0.5);
        let rsalor_olig_cons = exposed_olig.rsalor_msa_scale(msa, 0.5);
        assert!(
            rsalor_olig_cons > rsalor_mono_cons && rsalor_olig_cons <= 1.0,
            "conserved oligomer interface must lift RSALOR MSA scale: olig={rsalor_olig_cons}, mono={rsalor_mono_cons}"
        );

        // Single-chain MPNN structural reliability is smoothly attenuated by Bayesian exposed*r_msa m_iface.
        let r_mono = exposed_mono.structural_reliability_with_conservation(msa, 0.2);
        let r_olig = exposed_olig.structural_reliability_with_conservation(msa, 0.2);
        let expected_m_iface = exposed_olig.oligomer_interface_mpnn_scale(msa);
        assert!(
            expected_m_iface > ADAPTIVE_FUSION_OLIGOMER_INTERFACE_ATTENUATION
                && expected_m_iface < 1.0
        );
        assert!((r_olig - r_mono * expected_m_iface).abs() < 1e-6);

        // Buried monomer core near an oligomer interface retains almost full MPNN stability (beta -> 1).
        let buried_olig = SiteFusionReliability {
            hse_up: 18,
            circular_variance: OptionalUnitQ8::from_unit_f32(0.95),
            ..exposed_olig
        };
        assert!(
            buried_olig.oligomer_interface_mpnn_scale(msa) > expected_m_iface
                && buried_olig.oligomer_interface_mpnn_scale(msa) > 0.90
        );

        // TM + oligomer interface applies both attenuations multiplicatively (0.55 * m_iface > 0).
        let tm_olig = SiteFusionReliability {
            membrane: SiteMembraneContext::TRANSMEMBRANE_OLIGOMER_INTERFACE,
            ..exposed_mono
        };
        let r_tm_olig = tm_olig.structural_reliability_with_conservation(msa, 0.2);
        assert!(
            (r_tm_olig - r_mono * ADAPTIVE_FUSION_TM_ATTENUATION * expected_m_iface).abs() < 1e-6
        );
        assert!(r_tm_olig > 0.0);

        // Zero-MSA orphan smoothly retains m_iface == 1.0 and w_mpnn == 1.0.
        assert_eq!(
            exposed_olig
                .oligomer_interface_mpnn_scale(MsaFusionContext::ZERO)
                .to_bits(),
            1.0_f32.to_bits()
        );
        assert_eq!(
            adaptive_mpnn_weight(MsaFusionContext::ZERO, exposed_olig).to_bits(),
            1.0_f32.to_bits()
        );
        assert_eq!(
            adaptive_mpnn_weight(MsaFusionContext::ZERO, tm_olig).to_bits(),
            1.0_f32.to_bits()
        );

        // Unannotated/zero pLDDT still fails closed to r_3D == 0.0 even on oligomer interfaces.
        let zero_plddt_olig = SiteFusionReliability {
            confidence: SiteStructuralConfidence::PredictedPlddt(0),
            ..exposed_olig
        };
        assert_eq!(
            zero_plddt_olig.structural_reliability_with_conservation(msa, 0.0),
            0.0
        );
    }

    #[test]
    fn indel_3d_applies_oligomer_interface_mpnn_attenuation() {
        let profiles = vec![
            ColumnIndelProfile {
                match_occupancy: 0.95,
                del_open_bits: -2.0,
                del_extend_bits: -0.5,
                del_close_bits: 0.0,
                match_info_bits: 2.0,
                ins_open_bits: -2.0,
                ins_extend_bits: -0.5,
                ins_close_bits: 0.0,
                junction_co_occ: 0.95,
            };
            4
        ];
        let make_sites = |membrane: SiteMembraneContext| -> Vec<Indel3dAtomSite> {
            (0..4)
                .map(|i| Indel3dAtomSite {
                    ca_xyz: [i as f32 * 3.8, 0.0, 0.0],
                    chain_seg_id: 0,
                    ss_class: IndelSsClass::HelixInterior,
                    reliability: SiteFusionReliability {
                        hse_up: 4,
                        confidence: SiteStructuralConfidence::ExperimentalOrdered,
                        membrane,
                        circular_variance: OptionalUnitQ8::NONE,
                        patch_conservation: OptionalUnitQ8::NONE,
                    },
                    mpnn_info_unit: OptionalUnitQ8::from_unit_f32(0.9),
                })
                .collect()
        };
        let col_to_atom: Vec<Option<usize>> = (0..4).map(Some).collect();
        let ref_res = [Residue::L; 4];
        let construct_at_col = [Some(Residue::L), None, Some(Residue::L), Some(Residue::L)];
        let sites_mono = make_sites(SiteMembraneContext::SOLUBLE);
        let sites_olig = make_sites(SiteMembraneContext::SOLUBLE_OLIGOMER_INTERFACE);
        let ctx_mono = Indel3dContext {
            sites: &sites_mono,
            col_to_atom: &col_to_atom,
            msa_context: MsaFusionContext::new_sanitized(200.0, 1.0),
        };
        let ctx_olig = Indel3dContext {
            sites: &sites_olig,
            col_to_atom: &col_to_atom,
            msa_context: MsaFusionContext::new_sanitized(200.0, 1.0),
        };
        let s_mono = score_deletion_run_boltzmann_with_3d(&DeletionScoreRequest {
            profiles: &profiles,
            centroid_residues: &ref_res,
            parent_at_col: None,
            construct_at_col: &construct_at_col,
            insertions: &[],
            run_start: 1,
            run_end: 1,
            scored_start: 1,
            scored_end: 1,
            env_bounds: span0_from_inclusive(0, 3).expect("span"),
            active_self_glocal: false,
            policy: BatchDeletionPolicy::default(),
            indel_3d: Some(ctx_mono),
        });
        let s_olig = score_deletion_run_boltzmann_with_3d(&DeletionScoreRequest {
            profiles: &profiles,
            centroid_residues: &ref_res,
            parent_at_col: None,
            construct_at_col: &construct_at_col,
            insertions: &[],
            run_start: 1,
            run_end: 1,
            scored_start: 1,
            scored_end: 1,
            env_bounds: span0_from_inclusive(0, 3).expect("span"),
            active_self_glocal: false,
            policy: BatchDeletionPolicy::default(),
            indel_3d: Some(ctx_olig),
        });
        // Attenuated monomeric MPNN term produces strictly less harsh isolated-monomer penalty.
        assert!(s_olig > s_mono && s_olig < 0.0);
    }

    #[test]
    fn msa_fusion_context_from_table_viral_rescue_and_parity() {
        // 1. IndependentDirichlet preserves 0.0 ULP parity.
        let t_indep =
            dummy_table_with_model(2.0, 1024, EpistaticFitnessModel::IndependentDirichlet);
        let ctx_indep = MsaFusionContext::from_table(&t_indep, 1.0);
        assert_eq!(ctx_indep.eff_neff.to_bits(), 2.0_f32.to_bits());

        // 2. Deep diverse GEMME MSA where eff_neff >= sqrt(sampled_rows) stays 0.0 ULP unchanged.
        let t_gfp = dummy_table_with_model(30.9, 185, EpistaticFitnessModel::GemmeTraceAndMinDist);
        assert_eq!(
            MsaFusionContext::from_table(&t_gfp, 1.0).eff_neff.to_bits(),
            30.9_f32.to_bits()
        );
        let t_deep =
            dummy_table_with_model(380.0, 1024, EpistaticFitnessModel::GemmeTraceAndMinDist);
        assert_eq!(
            MsaFusionContext::from_table(&t_deep, 1.0)
                .eff_neff
                .to_bits(),
            380.0_f32.to_bits()
        );

        // 3. Viral/ultra-conserved GEMME clade (eff_neff=1.5, sampled_rows=1024) rescues to sqrt(1024)=32.0.
        let t_viral =
            dummy_table_with_model(1.5, 1024, EpistaticFitnessModel::GemmeTraceAndMinDist);
        let ctx_viral = MsaFusionContext::from_table(&t_viral, 1.0);
        assert!((ctx_viral.eff_neff - 32.0).abs() < 1e-6);
        assert!(ctx_viral.reliability() > 0.33);

        // 4. Strict monotonicity in both effective_neff and sampled_rows.
        let mut prev_r = -1.0_f32;
        for rows in [16u16, 64, 256, 512, 1024] {
            let t = dummy_table_with_model(1.0, rows, EpistaticFitnessModel::GemmeTraceAndMinDist);
            let r = MsaFusionContext::from_table(&t, 1.0).reliability();
            assert!(
                r >= prev_r,
                "non-monotonic in sampled_rows={rows}: {r} < {prev_r}"
            );
            prev_r = r;
        }

        // 5. Pre-max sanitization: +Inf / NaN / negative effective_neff never breaks monotonicity.
        for bad_neff in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -5.0] {
            let t_gemme =
                dummy_table_with_model(bad_neff, 256, EpistaticFitnessModel::GemmeTraceAndMinDist);
            let ctx = MsaFusionContext::from_table(&t_gemme, 1.0);
            assert!((ctx.eff_neff - 16.0).abs() < 1e-6);
            assert!(ctx.reliability().is_finite() && ctx.reliability() >= 0.20);

            let t_indep =
                dummy_table_with_model(bad_neff, 256, EpistaticFitnessModel::IndependentDirichlet);
            assert_eq!(MsaFusionContext::from_table(&t_indep, 1.0).eff_neff, 0.0);
        }
    }

    #[test]
    fn site_membrane_context_16state_lattice_commutativity_and_provenance() {
        assert_eq!(core::mem::size_of::<MpnnMembranePriorMode>(), 1);
        assert_eq!(core::mem::size_of::<Option<MpnnMembranePriorMode>>(), 1);
        assert_eq!(core::mem::size_of::<MpnnComplexConditioningMode>(), 1);
        assert_eq!(
            core::mem::size_of::<Option<MpnnComplexConditioningMode>>(),
            1
        );
        assert_eq!(core::mem::size_of::<MpnnConditioningProvenance>(), 2);
        assert_eq!(core::mem::size_of::<SiteMembraneContext>(), 1);
        assert_eq!(core::mem::size_of::<Option<SiteMembraneContext>>(), 1);
        assert_eq!(core::mem::size_of::<SiteFusionReliability>(), 6);

        let mut all = Vec::with_capacity(16);
        for &is_tm in &[false, true] {
            for &is_iface in &[false, true] {
                for &mem_prior in &[
                    MpnnMembranePriorMode::AqueousFallback,
                    MpnnMembranePriorMode::MembraneConditioned,
                ] {
                    for &complex_cond in &[
                        MpnnComplexConditioningMode::MonomericFallback,
                        MpnnComplexConditioningMode::BioAssemblyComplex,
                    ] {
                        all.push(SiteMembraneContext::from_parts(
                            is_tm,
                            is_iface,
                            MpnnConditioningProvenance::new(mem_prior, complex_cond),
                        ));
                    }
                }
            }
        }
        assert_eq!(all.len(), 16);
        // All 16 lattice states are pairwise distinct.
        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert_ne!(all[i], all[j]);
            }
        }

        // Exhaustive 16-state round-trip, idempotence, and 6-pair commutativity proof.
        for &s in &all {
            assert_eq!(
                SiteMembraneContext::from_parts(
                    s.is_transmembrane(),
                    s.is_oligomer_interface(),
                    s.provenance(),
                ),
                s
            );
            assert_eq!(
                s.with_transmembrane().with_transmembrane(),
                s.with_transmembrane()
            );
            assert_eq!(
                s.with_oligomer_interface().with_oligomer_interface(),
                s.with_oligomer_interface()
            );
            assert_eq!(
                s.with_membrane_mpnn_prior().with_membrane_mpnn_prior(),
                s.with_membrane_mpnn_prior()
            );
            assert_eq!(
                s.with_complex_conditioning().with_complex_conditioning(),
                s.with_complex_conditioning()
            );
            // All 6 pairwise commutations across every state.
            assert_eq!(
                s.with_transmembrane().with_oligomer_interface(),
                s.with_oligomer_interface().with_transmembrane()
            );
            assert_eq!(
                s.with_transmembrane().with_membrane_mpnn_prior(),
                s.with_membrane_mpnn_prior().with_transmembrane()
            );
            assert_eq!(
                s.with_transmembrane().with_complex_conditioning(),
                s.with_complex_conditioning().with_transmembrane()
            );
            assert_eq!(
                s.with_oligomer_interface().with_membrane_mpnn_prior(),
                s.with_membrane_mpnn_prior().with_oligomer_interface()
            );
            assert_eq!(
                s.with_oligomer_interface().with_complex_conditioning(),
                s.with_complex_conditioning().with_oligomer_interface()
            );
            assert_eq!(
                s.with_membrane_mpnn_prior().with_complex_conditioning(),
                s.with_complex_conditioning().with_membrane_mpnn_prior()
            );
            // Expected TM attenuation factor: 0.55 iff TM && AqueousFallback, else 1.0.
            let expected_m_tm = if s.is_transmembrane()
                && s.prior_mode() == MpnnMembranePriorMode::AqueousFallback
            {
                ADAPTIVE_FUSION_TM_ATTENUATION
            } else {
                1.0
            };
            assert_eq!(
                s.tm_mpnn_attenuation_factor(ADAPTIVE_FUSION_TM_ATTENUATION)
                    .to_bits(),
                expected_m_tm.to_bits()
            );
        }
    }

    #[test]
    fn site_membrane_context_membrane_and_complex_attenuation_removal() {
        let msa = MsaFusionContext::new_sanitized(400.0, 1.0);
        let base = SiteFusionReliability {
            hse_up: 6,
            confidence: SiteStructuralConfidence::ExperimentalOrdered,
            membrane: SiteMembraneContext::SOLUBLE,
            circular_variance: OptionalUnitQ8::from_unit_f32(0.5),
            patch_conservation: OptionalUnitQ8::NONE,
        };
        let r_sol = base.structural_reliability_with_conservation(msa, 0.2);
        let tm_aq = SiteFusionReliability {
            membrane: SiteMembraneContext::TRANSMEMBRANE_HELIX,
            ..base
        };
        let tm_mem = tm_aq.with_membrane_mpnn_prior();
        assert!(tm_mem.membrane.is_transmembrane());
        assert_eq!(
            tm_mem.membrane.prior_mode(),
            MpnnMembranePriorMode::MembraneConditioned
        );
        assert!(
            (tm_aq.structural_reliability_with_conservation(msa, 0.2)
                - r_sol * ADAPTIVE_FUSION_TM_ATTENUATION)
                .abs()
                < 1e-6
        );
        assert_eq!(
            tm_mem
                .structural_reliability_with_conservation(msa, 0.2)
                .to_bits(),
            r_sol.to_bits()
        );

        let tm_olig_mem_mono = tm_mem.with_oligomer_interface();
        assert_eq!(
            tm_olig_mem_mono.membrane.complex_conditioning(),
            MpnnComplexConditioningMode::MonomericFallback
        );
        let expected_m_iface = tm_olig_mem_mono.oligomer_interface_mpnn_scale(msa);
        assert!(expected_m_iface < 1.0);
        assert!(
            (tm_olig_mem_mono.structural_reliability_with_conservation(msa, 0.2)
                - r_sol * expected_m_iface)
                .abs()
                < 1e-6
        );

        // Upgrading to BioAssemblyComplex lifts m_iface -> 1.0 while preserving RSALOR interface
        // conservation protection (sqrt(C_eff)) bit-identically.
        let tm_olig_mem_complex = tm_olig_mem_mono.with_complex_conditioning();
        assert_eq!(
            tm_olig_mem_complex
                .oligomer_interface_mpnn_scale(msa)
                .to_bits(),
            1.0_f32.to_bits()
        );
        assert_eq!(
            tm_olig_mem_complex
                .structural_reliability_with_conservation(msa, 0.2)
                .to_bits(),
            r_sol.to_bits()
        );
        assert_eq!(
            tm_olig_mem_complex.rsalor_msa_scale(msa, 0.5).to_bits(),
            tm_olig_mem_mono.rsalor_msa_scale(msa, 0.5).to_bits()
        );
        assert!(tm_olig_mem_complex.rsalor_msa_scale(msa, 0.5) > base.rsalor_msa_scale(msa, 0.5));
    }
}
