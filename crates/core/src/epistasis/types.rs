//! Public Epistasis DTOs, Coordinate Frames, and Scoring Policy Types (`pvault_core::epistasis::types`).

use super::FitnessSource;
use super::contacts_csr::HoistedColumn3dContacts;
use super::indel_3d::Indel3dContext;
use super::indel_hmm::{ColumnIndelProfile, construct_pos1_from_offset, score_deletion_run};
use super::msa_mi::SampledRowBitmask;
use super::mutation_spec::ExplicitParentEditAlignment;
use super::site_context::{
    BatchLeaderboardMeta, BatchStruct3dStatus, BatchVariantStatus, PerResidue3dSiteTrack,
};
use super::site_reliability::CompartmentRedoxRegime;
use crate::types::{
    CentroidCol, CentroidCol0, CentroidCol1, CentroidColSpan1, ClusterId, Construct, ConstructPos1,
    ConstructSpan1, FrameProjection, Residue, Span0,
};
use serde::{Deserialize, Serialize};

/// Minimum aligned match-column count (`>= 50 aa`) required before Durbin et al. (1998) Ch. 5
/// glocal entry/exit (`B -> M_i`, `M_j -> E`) zero-penalty overhang transitions activate
/// (`INV-D2-GLOCAL-HMM-AND-CORE-DEL-7`). Short `< 50 aa` fragments remain strictly global so
/// truncation decoys cannot evade affine deletion penalties.
pub const GLOCAL_MIN_DOMAIN_LEN: u16 = 50;

/// Profile-HMM alignment frame mode for terminal overhang scoring (`INV-D2-GLOCAL-HMM-AND-CORE-DEL-7`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignmentFrameMode {
    /// Full end-to-end global scoring: all unaligned centroid columns pay Durbin affine deletion
    /// log-odds (used by standalone chunk-invariant `evaluate_construct_batch`).
    #[default]
    Global = 1,
    /// Durbin et al. (1998) Ch. 5 glocal entry/exit transitions: external terminal overhangs
    /// strictly outside the aligned domain envelope `[first..=last]` pay `0` penalty when
    /// `aligned_positions >= GLOCAL_MIN_DOMAIN_LEN` (`50 aa`), while internal deletions strictly
    /// inside `(first..last)` pay full Durbin affine deletion log-odds.
    GlocalDomainOverhang = 2,
}

const _: () = assert!(core::mem::size_of::<Option<AlignmentFrameMode>>() == 1);

/// Internal deletion-scoring envelope applied by `accumulate_deletion_runs`.
#[derive(Copy, Clone, Debug)]
pub(super) enum DeletionFrameScope {
    /// Charge full Durbin affine deletion log-odds on every unaligned centroid column.
    Global,
    /// Zero terminal deletion runs strictly outside the construct's own `[first..=last]` aligned
    /// span when `aligned_positions >= GLOCAL_MIN_DOMAIN_LEN`.
    SelfGlocal,
    /// Zero terminal deletion runs strictly outside a fixed reference envelope `(ref_first, ref_last)`
    /// (for audit-driven batch ranking against a known primary construct).
    FixedReferenceEnvelope(usize, usize),
}

/// 1-byte structural guard bitflags informing [`MutationalEffectClass::classify`] without boolean
/// blindness (`INV-TRUST-DISULFIDE-LOCK-1`, `Gap 2.2`, `INV-SCI-EXTERNAL-ORACLE-1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct EffectClassStructuralGuards(u8);

const _: () = assert!(core::mem::size_of::<EffectClassStructuralGuards>() == 1);

impl EffectClassStructuralGuards {
    pub const EMPTY: Self = Self(0);
    /// Variant mutates away or deletes a verified 3D intramolecular disulfide cysteine.
    pub const DISULFIDE_BREAK: Self = Self(1 << 0);
    /// Variant hits a verified 3D metal-coordinating residue.
    pub const METAL_LIGAND: Self = Self(1 << 1);
    /// Variant hits a detected covalent PTM / chromophore 3D backbone gap (e.g., GFP `[STG]YG`).
    pub const COVALENT_PTM_GAP: Self = Self(1 << 2);
    /// Active 3D scoring encountered a general unmodeled 3D backbone gap on a mutated site.
    pub const UNMODELED_3D_GAP: Self = Self(1 << 3);
    /// Variant hits a catalytic / active-site residue (`Site1dFlags::ACTIVE_SITE`,
    /// `INV-W11-DISCORDANT-3D-STABILIZING-8`), protecting catalytic stability-function knockouts
    /// from downgrading out of `EvolutionarilyIntolerant` into `DiscordantMsa3d`.
    pub const ACTIVE_SITE: Self = Self(1 << 4);

    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    #[must_use]
    pub const fn with(self, bit: Self, enabled: bool) -> Self {
        if enabled { self.union(bit) } else { self }
    }

    #[inline]
    #[must_use]
    pub const fn with_disulfide_break(self) -> Self {
        self.union(Self::DISULFIDE_BREAK)
    }

    #[inline]
    #[must_use]
    pub const fn with_metal_ligand(self) -> Self {
        self.union(Self::METAL_LIGAND)
    }

    #[inline]
    #[must_use]
    pub const fn with_covalent_ptm_gap(self) -> Self {
        self.union(Self::COVALENT_PTM_GAP)
    }

    #[inline]
    #[must_use]
    pub const fn with_unmodeled_3d_gap(self) -> Self {
        self.union(Self::UNMODELED_3D_GAP)
    }

    #[inline]
    #[must_use]
    pub const fn without_unmodeled_3d_gap(self) -> Self {
        Self(self.0 & !Self::UNMODELED_3D_GAP.0)
    }

    #[inline]
    #[must_use]
    pub const fn with_active_site(self) -> Self {
        self.union(Self::ACTIVE_SITE)
    }

    #[inline]
    #[must_use]
    pub const fn breaks_3d_disulfide(self) -> bool {
        self.contains(Self::DISULFIDE_BREAK)
    }

    #[inline]
    #[must_use]
    pub const fn hits_metal_ligand(self) -> bool {
        self.contains(Self::METAL_LIGAND)
    }

    #[inline]
    #[must_use]
    pub const fn hits_covalent_ptm_gap(self) -> bool {
        self.contains(Self::COVALENT_PTM_GAP)
    }

    #[inline]
    #[must_use]
    pub const fn has_unmodeled_3d_gap(self) -> bool {
        self.contains(Self::UNMODELED_3D_GAP)
    }

    #[inline]
    #[must_use]
    pub const fn hits_active_site(self) -> bool {
        self.contains(Self::ACTIVE_SITE)
    }
}

/// Cohesive zero-bool input bundle for single-source-of-truth [`MutationalEffectClass::classify`]
/// across batch, single-construct, and multi-domain evaluation (`INV-SCI-EXTERNAL-ORACLE-1`).
#[derive(Copy, Clone, Debug)]
pub struct MutationalEffectClassInput {
    /// Authoritative composite $\Delta E$ in bits (`composite_score` / `delta_e_total`).
    pub composite_score: f32,
    /// Pure unblended evolutionary MSA $\Delta E$ in calibrated nats (`evo_delta_e`),
    /// `None` under `Pvvep3dOnly` or when no MSA-covered sites mutated.
    pub msa_total_delta_e: Option<f32>,
    /// Unattenuated 3D structural pillar $\Delta E$ in calibrated nats (`ln`, `None` when 3D did not score).
    pub struct3d_delta_e: Option<f32>,
    /// Active scoring modality provenance (`PvvepEvoOnly` | `Pvvep3dOnly` | `PvvepDual3dEvo` | `AnalyticalMsaFallback`).
    pub fitness_source: FitnessSource,
    /// Hard structural locks and 3D gap coverage flags.
    pub guards: EffectClassStructuralGuards,
}

/// Closed 10-state zero-shot mutational effect classification (`1 byte`, non-zero niche,
/// `AUDIT-KI-14`, `Gap 2.2`, `INV-SCI-EXTERNAL-ORACLE-1`, `INV-W11B-ACTIVE-SITE-CLASS-2`,
/// `INV-VEP-UNITS-HOMOGENEITY-6`).
///
/// Ordered from most severe to most favorable (`Destabilizing3d < ActiveSiteDisruption <
/// EvolutionarilyIntolerant < MsaDisfavoredUnmodeled3d < CovalentPtmGap < DiscordantMsa3d <
/// Unmodeled3d < NearlyNeutral < MsaFavoredUnmodeled3d < FavoredConsensus3d`) so `.min()`
/// preserves the worst deleterious/caution classification.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MutationalEffectClass {
    /// Confirmed 3D thermodynamic fold destabilization (non-discordant
    /// `struct3d_delta_e < DELETERIOUS_STRUCT3D_NATS`, pure `Pvvep3dOnly`
    /// $\Delta E < -\ln 2$, or verified 3D disulfide disruption).
    #[serde(rename = "destabilizing_3d")]
    Destabilizing3d = 1,
    /// $\Delta E < -\ln 2$ (`-0.6931` nats) directly disrupting a verified catalytic active-site
    /// residue or direct 3D metal-coordinating ligand (excluding structural disulfides, which
    /// remain `Destabilizing3d`; `INV-W11B-ACTIVE-SITE-CLASS-2`).
    #[serde(rename = "active_site_disruption")]
    ActiveSiteDisruption = 2,
    /// $\Delta E < -\ln 2$ (`-0.6931` nats) driven by evolutionary conservation / MSA constraint
    /// without confirmed 3D fold unfolding (`PvvepEvoOnly`, `AnalyticalMsaFallback`, or modeled
    /// `struct3d_delta_e >= -1.0` nats, e.g., DNA-contact or non-catalytic conserved functional
    /// surfaces).
    EvolutionarilyIntolerant = 3,
    /// $\Delta E < -\ln 2$ (`-0.6931` nats) in an unmodeled 3D backbone gap / IDR
    /// (`struct3d_delta_e == None` under active 3D scoring, without a hard disulfide or
    /// metal-ligand lock): reflects cross-species MSA conservation only (3D structure and human
    /// population allele frequency / clinical pathogenicity are not evaluated).
    #[serde(rename = "msa_disfavored_unmodeled_3d")]
    MsaDisfavoredUnmodeled3d = 4,
    /// Mutation disrupts a covalent post-translational modification / chromophore cyclization triad
    /// (e.g., GFP-family `PF01353` `[STG]YG` triad cyclized into `CRO`) without confirmed 3D
    /// unfolding at a modeled co-mutated site.
    CovalentPtmGap = 5,
    /// Evolutionary MSA and 3D structure scoring disagree sharply in direction:
    /// either MSA is neutral/stabilizing (`>= -0.5 * LN_2` nats) while fixed-backbone 3D imposes a
    /// bounded steric clash (`< -1.0` nat, `composite_score >= -2.0 * LN_2` nats), or MSA is
    /// strongly intolerant (`< -LN_2` nats) while ligand-blind apo 3D is favorable (`> +0.5` nats
    /// pulling `composite_score >= -LN_2`, or `>= +1.0` nat strong 3D stabilization) without a hard
    /// disulfide/metal structural lock.
    #[serde(rename = "discordant_msa_3d")]
    DiscordantMsa3d = 6,
    /// Active 3D scoring encountered an unmodeled 3D backbone gap on a mutated site while MSA
    /// alone did not establish evolutionary intolerance or pure-MSA positive consensus
    /// (`-LN_2 <= composite_score <= +0.50` nats, or mixed modeled/unmodeled multi-mutant).
    #[serde(rename = "unmodeled_3d")]
    Unmodeled3d = 7,
    /// $-\ln 2 \le \Delta E \le +0.50$ nats (or single-tower positive under dual-tower scoring
    /// without directional agreement): tolerated / nearly neutral polymorphism.
    NearlyNeutral = 8,
    /// $\Delta E > +0.50$ nats in an unmodeled 3D backbone gap / IDR or MSA-only regime
    /// (`finite_3d.is_none()`): favored by cross-species MSA consensus only without modeled 3D
    /// structural corroboration (symmetric to [`Self::MsaDisfavoredUnmodeled3d`]).
    #[serde(rename = "msa_favored_unmodeled_3d")]
    MsaFavoredUnmodeled3d = 9,
    /// $\Delta E > +0.50$ nats ($\ge 1.65\times$ likelihood ratio) with modeled 3D support and
    /// dual-tower directional agreement (`evo_delta_e > 0.0 && struct3d_delta_e > 0.0` under
    /// `PvvepDual3dEvo`): favored toward clade consensus with 3D structural corroboration.
    #[serde(rename = "favored_consensus_3d")]
    FavoredConsensus3d = 10,
}

const _: () = assert!(core::mem::size_of::<MutationalEffectClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MutationalEffectClass>>() == 1);

impl MutationalEffectClass {
    /// Canonical deleterious composite / evolutionary cutoff in calibrated physical nats
    /// (`-ln(2) ≈ -0.6931472` nats = exact parity with the prior `-1.0` bit deleterious cutoff).
    pub const DELETERIOUS_COMPOSITE_NATS: f32 = -core::f32::consts::LN_2;
    /// Minimum positive composite $\Delta E$ (`+0.50` nats $\approx +0.7213$ bits, likelihood ratio
    /// $e^{0.50} \ge 1.6487\times$) required to promote a variant to [`Self::FavoredConsensus3d`]
    /// (with modeled 3D corroboration and dual-tower agreement) or [`Self::MsaFavoredUnmodeled3d`]
    /// (on unmodeled/MSA-only sites).
    pub const FAVORED_CONSENSUS_MIN_NATS: f32 = 0.50;
    /// Minimum evolutionary MSA $\Delta E$ (`-0.5 * LN_2 ≈ -0.3466` nats, exact parity with
    /// `-0.5` bits) for rigid-backbone steric-clash discordance (`Direction A`).
    pub const DISCORDANT_DIR_A_MIN_MSA_NATS: f32 = -0.5 * core::f32::consts::LN_2;
    /// Catastrophic composite severity floor (`-2.0 * LN_2 ≈ -1.3863` nats, exact parity with
    /// `-2.0` bits) below which `struct3d < DELETERIOUS_STRUCT3D_NATS` transitions monotonically
    /// from `DiscordantMsa3d` into `Destabilizing3d`.
    pub const DISCORDANT_DIR_A_MIN_COMPOSITE_NATS: f32 = -2.0 * core::f32::consts::LN_2;
    /// Calibrated 3D structural destabilization threshold (`-1.0` nat, exact native
    /// `Struct3dTowerV4` calibration unit matching prior `-LOG2_E` bits with zero oracle drift).
    pub const DELETERIOUS_STRUCT3D_NATS: f32 = -1.0;
    /// Minimum favorable apo-3D $\Delta E$ (`+0.5` nats) for Direction-B discordance when
    /// `composite_score >= DELETERIOUS_COMPOSITE_NATS` (`msa_total < -LN_2` offset by favorable
    /// 3D without locks).
    pub const DISCORDANT_DIR_B_MIN_STRUCT3D_NATS: f32 = 0.5;
    /// Strong stabilizing 3D $\Delta E$ (`+1.0` nat) for Direction-B discordance even when
    /// `composite_score < DELETERIOUS_COMPOSITE_NATS` (e.g., non-catalytic stabilizing suppressor
    /// `p53 N239Y`: `struct3d_delta_e ≈ +1.33` nats, `evo_delta_e ≈ -7.48` nats,
    /// `INV-W11-DISCORDANT-3D-STABILIZING-8`).
    pub const DISCORDANT_DIR_B_STRONG_STRUCT3D_NATS: f32 = 1.0;

    /// Classifies a deleterious variant as [`Self::Destabilizing3d`] when 3D scoring confirms
    /// thermodynamic fold destabilization (finite `struct3d_delta_e < DELETERIOUS_STRUCT3D_NATS`
    /// or pure `Pvvep3dOnly`), otherwise [`Self::EvolutionarilyIntolerant`]
    /// (`INV-KI14-4STATE-EFFECT-CLASS-2`).
    #[inline]
    #[must_use]
    pub fn deleterious_for_struct3d(struct3d_delta_e: Option<f32>, is_3d_only: bool) -> Self {
        if is_3d_only
            || struct3d_delta_e
                .is_some_and(|m| m.is_finite() && m < Self::DELETERIOUS_STRUCT3D_NATS)
        {
            Self::Destabilizing3d
        } else {
            Self::EvolutionarilyIntolerant
        }
    }

    /// Canonical single-source-of-truth 10-state classifier in calibrated physical **nats**
    /// incorporating catalytic/metal active-site disruption, dual-modality discordance, covalent
    /// PTM gaps, unmodeled 3D gap precedence, dual-tower directional agreement, and hard
    /// disulfide/metal structural locks (`Gap 2.2`, `INV-SCI-EXTERNAL-ORACLE-1`,
    /// `INV-VEP-UNITS-HOMOGENEITY-6`, `INV-W11B-ACTIVE-SITE-CLASS-2`).
    #[inline]
    #[must_use]
    pub fn classify(inp: MutationalEffectClassInput) -> Self {
        if inp.guards.breaks_3d_disulfide() {
            return Self::Destabilizing3d;
        }
        if !inp.composite_score.is_finite() {
            return Self::NearlyNeutral;
        }
        if inp.composite_score < Self::DELETERIOUS_COMPOSITE_NATS
            && (inp.guards.hits_active_site() || inp.guards.hits_metal_ligand())
        {
            return Self::ActiveSiteDisruption;
        }
        let finite_3d = inp.struct3d_delta_e.filter(|m| m.is_finite());
        let finite_msa = inp.msa_total_delta_e.filter(|m| m.is_finite());
        let is_dual = inp.fitness_source == FitnessSource::PvvepDual3dEvo;

        let direction_a_discordant = is_dual
            && finite_msa.is_some_and(|m| m >= Self::DISCORDANT_DIR_A_MIN_MSA_NATS)
            && finite_3d.is_some_and(|d| d < Self::DELETERIOUS_STRUCT3D_NATS)
            && inp.composite_score >= Self::DISCORDANT_DIR_A_MIN_COMPOSITE_NATS;

        if finite_3d.is_some_and(|d| d < Self::DELETERIOUS_STRUCT3D_NATS) && !direction_a_discordant
        {
            return Self::Destabilizing3d;
        }
        if inp.guards.hits_covalent_ptm_gap() {
            return Self::CovalentPtmGap;
        }
        if direction_a_discordant {
            return Self::DiscordantMsa3d;
        }
        if is_dual
            && let (Some(msa_total), Some(s3d)) = (finite_msa, finite_3d)
            && msa_total < Self::DELETERIOUS_COMPOSITE_NATS
        {
            if inp.guards.hits_metal_ligand() || inp.guards.hits_active_site() {
                return Self::EvolutionarilyIntolerant;
            }
            let discordant_dir_b = (inp.composite_score >= Self::DELETERIOUS_COMPOSITE_NATS
                && s3d > Self::DISCORDANT_DIR_B_MIN_STRUCT3D_NATS)
                || s3d >= Self::DISCORDANT_DIR_B_STRONG_STRUCT3D_NATS;
            if discordant_dir_b {
                return Self::DiscordantMsa3d;
            }
        }
        if inp.composite_score < Self::DELETERIOUS_COMPOSITE_NATS {
            if inp.fitness_source == FitnessSource::Pvvep3dOnly {
                return Self::Destabilizing3d;
            }
            if inp.guards.has_unmodeled_3d_gap()
                && !inp.guards.hits_metal_ligand()
                && !inp.guards.hits_active_site()
                && finite_3d.is_none()
            {
                return Self::MsaDisfavoredUnmodeled3d;
            }
            return Self::EvolutionarilyIntolerant;
        }
        // Step 10: Unmodeled 3D gap precedence strictly BEFORE positive consensus promotion so
        // unmodeled IDR sites never receive `favored_consensus_3d` with zero 3D support.
        if inp.guards.has_unmodeled_3d_gap() {
            if inp.composite_score > Self::FAVORED_CONSENSUS_MIN_NATS
                && finite_3d.is_none()
                && finite_msa.is_none_or(|m| m > 0.0)
            {
                return Self::MsaFavoredUnmodeled3d;
            }
            return Self::Unmodeled3d;
        }
        // Step 11: Positive consensus promotion with strict dual-tower directional agreement and
        // modeled 3D requirement for `FavoredConsensus3d`.
        if inp.composite_score > Self::FAVORED_CONSENSUS_MIN_NATS {
            return match inp.fitness_source {
                FitnessSource::PvvepDual3dEvo => match (finite_msa, finite_3d) {
                    (Some(m), Some(d)) if m > 0.0 && d > 0.0 => Self::FavoredConsensus3d,
                    _ => Self::NearlyNeutral,
                },
                FitnessSource::Pvvep3dOnly => {
                    if finite_3d.is_none_or(|d| d > 0.0) {
                        Self::FavoredConsensus3d
                    } else {
                        Self::NearlyNeutral
                    }
                }
                FitnessSource::PvvepEvoOnly | FitnessSource::AnalyticalMsaFallback => {
                    if finite_msa.is_none_or(|m| m > 0.0) {
                        Self::MsaFavoredUnmodeled3d
                    } else {
                        Self::NearlyNeutral
                    }
                }
            };
        }
        Self::NearlyNeutral
    }

    /// Single-modality convenience delegator over [`Self::classify`] for `PvvepEvoOnly` /
    /// `Pvvep3dOnly` / `AnalyticalMsaFallback` callers without dual-modality discordance context.
    #[inline]
    #[must_use]
    pub fn from_delta_e_and_struct3d(
        delta_e: f32,
        struct3d_delta_e: Option<f32>,
        is_3d_only: bool,
    ) -> Self {
        let fitness_source = if is_3d_only {
            FitnessSource::Pvvep3dOnly
        } else if struct3d_delta_e.is_some() {
            FitnessSource::PvvepDual3dEvo
        } else {
            FitnessSource::PvvepEvoOnly
        };
        Self::classify(MutationalEffectClassInput {
            composite_score: delta_e,
            msa_total_delta_e: None,
            struct3d_delta_e,
            fitness_source,
            guards: EffectClassStructuralGuards::EMPTY,
        })
    }

    /// Applies the 3D disulfide-break structural safety guardrail: any scored variant that
    /// disrupts an intramolecular 3D disulfide bond is classified as [`Self::Destabilizing3d`].
    #[inline]
    #[must_use]
    pub const fn with_3d_disulfide_break(self, breaks_3d_disulfide: bool) -> Self {
        if breaks_3d_disulfide {
            Self::Destabilizing3d
        } else {
            self
        }
    }

    /// Returns `true` iff this class is confirmed deleterious (`Destabilizing3d`,
    /// `ActiveSiteDisruption`, or `EvolutionarilyIntolerant`). Epistemic caution classes
    /// (`MsaDisfavoredUnmodeled3d`, `CovalentPtmGap`, `DiscordantMsa3d`, `Unmodeled3d`) return
    /// `false`.
    #[inline]
    #[must_use]
    pub const fn is_deleterious(self) -> bool {
        matches!(
            self,
            Self::Destabilizing3d | Self::ActiveSiteDisruption | Self::EvolutionarilyIntolerant
        )
    }

    /// Returns the canonical lowercase `snake_case` wire string.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Destabilizing3d => "destabilizing_3d",
            Self::ActiveSiteDisruption => "active_site_disruption",
            Self::EvolutionarilyIntolerant => "evolutionarily_intolerant",
            Self::MsaDisfavoredUnmodeled3d => "msa_disfavored_unmodeled_3d",
            Self::CovalentPtmGap => "covalent_ptm_gap",
            Self::DiscordantMsa3d => "discordant_msa_3d",
            Self::Unmodeled3d => "unmodeled_3d",
            Self::NearlyNeutral => "nearly_neutral",
            Self::MsaFavoredUnmodeled3d => "msa_favored_unmodeled_3d",
            Self::FavoredConsensus3d => "favored_consensus_3d",
        }
    }
}

/// Closed 4-surface coverage scope ADT governing whether a [`ConstructFitnessSummary`] scores
/// the whole mature cargo (`>= 75.0%` aligned) or a validated globular domain span
/// (`INV-PR4-FITNESS-SCOPE-1`, `RW-12`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FitnessScope {
    /// Aligned mature-cargo coverage is `>= 75.0%` (`MIN_PARENT_FITNESS_COVERAGE_PCT`).
    WholeCargo,
    /// Aligned mature-cargo coverage is `< 75.0%` (e.g., IDR-flanked or variable-loop protein)
    /// while meeting the `>= GLOCAL_MIN_DOMAIN_LEN` (`50 aa`) glocal-regime, zero-unaudited-chimera,
    /// and `>= 90.0%` parent-identity domain-scoped gates.
    DomainScoped {
        /// 1-based inclusive expressed-frame envelope of scored mature residues (`⊆ mature_span`).
        scored_span: ConstructSpan1,
        /// Percentage of mature cargo aligned inside `scored_span` (`(0.0, 100.0]`, 1 decimal place).
        cargo_coverage_pct: f32,
    },
}

/// Cohesive zero-shot epistatic construct fitness summary with explicit parent-reference provenance (`INV-AUDIT-CLADE-VS-PARENT-FITNESS-1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(
    feature = "schema",
    derive(schemars::JsonSchema),
    schemars(rename = "ConstructFitnessDto")
)]
pub struct ConstructFitnessSummary {
    pub mutated_positions: u16,
    pub delta_e_indep: f32,
    pub delta_e_epistatic: f32,
    /// 3D-contact-local `Struct3dTowerV4` pairwise epistatic contribution in calibrated bits (`None` for `< 2` mutations or non-`PVVEP08`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_e_epi_struct3d: Option<f32>,
    /// Global Hopfield + sequence-graph `EvoTowerV6` epistatic contribution in calibrated bits (`None` for `< 2` mutations or non-`PVVEP08`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_e_epi_evo: Option<f32>,
    pub delta_e_total: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect_class: Option<MutationalEffectClass>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_accession: Option<String>,
    #[serde(default)]
    pub reference_pct_id: f32,
    /// Unattenuated 3D structural pillar total $\Delta E$ in calibrated bits (`log2`); `None` when 3D scoring did not run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub struct3d_delta_e: Option<f32>,
    /// Unattenuated evolutionary pillar total $\Delta E$ in calibrated bits (`log2`); `None` when Evo/MSA did not score or under `Pvvep3dOnly`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evo_delta_e: Option<f32>,
    /// Scoring modality provenance (`pvvep_evo_only` | `pvvep_3d_only` | `pvvep_dual_3d_evo` | `analytical_msa_fallback`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitness_source: Option<FitnessSource>,
    /// Coverage scope provenance (`whole_cargo` vs. `domain_scoped`, `INV-PR4-FITNESS-SCOPE-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitness_scope: Option<FitnessScope>,
    /// Sorted, deduplicated 1-based expressed-frame positions where the query differs from the
    /// matched reference parent strictly outside `FitnessScope::DomainScoped.scored_span`
    /// (`<= 32` entries; always empty and omitted for `WholeCargo`, `INV-PR4-FITNESS-SCOPE-1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unscored_out_of_domain_positions: Vec<ConstructPos1>,
}

impl Default for ConstructFitnessSummary {
    fn default() -> Self {
        Self {
            mutated_positions: 0,
            delta_e_indep: 0.0,
            delta_e_epistatic: 0.0,
            delta_e_epi_struct3d: None,
            delta_e_epi_evo: None,
            delta_e_total: 0.0,
            effect_class: None,
            reference_accession: None,
            reference_pct_id: 0.0,
            struct3d_delta_e: None,
            evo_delta_e: None,
            fitness_source: None,
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
        }
    }
}

/// Two-mode batch construct ranking regime (`INV-W3A-3`, `1 byte`, non-zero niche).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BatchRankingMode {
    /// Mode 1: Anchored relative to a clade-valid parent (`ContextualParent`,
    /// `ForcedVariantParent`, or aligned `construct_seqs[0]`) with `effect_class: Some(...)`
    /// emitted on every aligned candidate.
    #[default]
    ParentAnchored = 1,
    /// Mode 2: Centered relative to the aligned batch median with `effect_class: None`
    /// so divergent natural orthologs are never mislabeled `"destabilizing"`.
    DivergentOrtholog = 2,
}

const _: () = assert!(core::mem::size_of::<BatchRankingMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BatchRankingMode>>() == 1);

impl BatchRankingMode {
    /// Returns the canonical lowercase `snake_case` wire string for this ranking mode.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ParentAnchored => "parent_anchored",
            Self::DivergentOrtholog => "divergent_ortholog",
        }
    }
}

/// Parent anchor resolution policy for [`HoistedClusterEpistasisTable::evaluate_construct_batch_with_options`]
/// (`INV-W3A-3`).
#[derive(Copy, Clone, Debug, Default)]
pub enum BatchParentPolicy<'a> {
    /// Infer Mode 1 (`ParentAnchored` to `construct_seqs[0]`) when `construct_seqs[0]` is aligned
    /// and all aligned candidates share `>= 90.0%` pairwise identity with it; else Mode 2.
    #[default]
    Auto,
    /// Contextual primary construct (e.g., `audit_construct` / `evaluate_suite`): enters Mode 1
    /// anchored to this parent iff the parent passes clade validity (`>= 15%` centroid identity)
    /// AND every aligned batch candidate shares `>= 90.0%` pairwise identity with it; otherwise
    /// falls back cleanly to Mode 2 (`DivergentOrtholog`, `effect_class: None`) or `Auto` if the
    /// parent itself is unaligned.
    ContextualParent(&'a [Residue]),
    /// Explicit variant-panel parent (e.g., chunked `ProteinGym` indel benchmarks): requires the
    /// parent to pass clade validity and anchors all aligned candidates to that parent in Mode 1
    /// regardless of deletion size, preserving cross-chunk score invariance.
    ForcedVariantParent(&'a [Residue]),
}

/// Empirical structural disulfide folding penalty in calibrated physical nats (Pace et al. 1988;
/// Betz 1993: globular intramolecular disulfide ablation destabilizes folding by ~2.5-5.0 kcal/mol;
/// `-2.5 / RT ≈ -4.22` nats at `298.15 K`, scaled linearly from `-6.0` bits by `LN_2 ≈ -4.1589` nats).
pub const DISULFIDE_BREAK_PENALTY_NATS: f32 = -6.0 * core::f32::consts::LN_2;

/// Strict upper ceiling on `composite_score` (calibrated nats) whenever a variant breaks a verified
/// 3D intramolecular disulfide bond, ensuring strict destabilization well below the `-ln(2)`
/// deleterious threshold even under strong clade-reversion MSA bias (`-2.5 * LN_2 ≈ -1.7329` nats).
pub const DISULFIDE_BREAK_MAX_COMPOSITE_NATS: f32 = -2.5 * core::f32::consts::LN_2;

/// Folds the literature-grounded Pace et al. (1988) / Betz (1993) intramolecular 3D disulfide
/// breakage penalty directly into `composite_score` (in calibrated physical nats):
/// `min(raw_composite + DISULFIDE_BREAK_PENALTY_NATS, DISULFIDE_BREAK_MAX_COMPOSITE_NATS)`.
#[inline]
#[must_use]
pub fn apply_3d_disulfide_break_penalty(raw_composite: f32) -> f32 {
    if !raw_composite.is_finite() {
        return DISULFIDE_BREAK_MAX_COMPOSITE_NATS;
    }
    (raw_composite + DISULFIDE_BREAK_PENALTY_NATS).min(DISULFIDE_BREAK_MAX_COMPOSITE_NATS)
}

/// Converts a `0-based` inclusive `[lo..=hi]` interval into a half-open [`Span0`] (`[lo..hi + 1)`),
/// returning `None` when `lo > hi` or coordinates exceed `u16::MAX`.
#[inline]
#[must_use]
pub fn span0_from_inclusive<S>(lo: usize, hi: usize) -> Option<Span0<S>> {
    if lo > hi {
        return None;
    }
    let end_exclusive = hi.checked_add(1)?;
    Span0::from_half_open_usize(lo, end_exclusive)
}

/// Policy controlling Durbin et al. (1998) deletion run scoring in batch construct ranking
/// (`RW-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BatchDeletionPolicy {
    /// Optional parent folded-core centroid column interval (`0-based` half-open `[start..end)`).
    /// Terminal deletion runs strictly outside this interval are attenuated via
    /// [`attenuate_terminal_idr_deletion`]; internal deletions and core-overlapping terminal
    /// deletions pay 100% unattenuated Durbin HMM log-odds penalty.
    pub parent_folded_core_cols: Option<Span0<CentroidCol>>,
}

/// Scored Durbin deletion run penalty paired with whether terminal-IDR attenuation applied.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct DeletionRunScore {
    pub penalty_bits: f32,
    pub terminal_attenuated: bool,
}

/// Result of peeling non-homologous synthetic terminal tags/protease cassettes from a construct.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TerminalCassetteStripResult<'a> {
    pub slice: &'a [Residue],
    pub offset0: usize,
    pub stripped_n_cassette: bool,
    pub stripped_c_cassette: bool,
}

/// Smooth, strictly monotonic rational attenuation for terminal deletions strictly outside the
/// parent's folded core (`RW-3`):
///
/// $$f(p) = \frac{0.10 \cdot p}{1 + \frac{0.10 \cdot |p|}{0.45}} \in (-0.45, 0.0]$$
///
/// Guarantees $f(0) = 0$, $f'(0) = 0.10$, strict monotonicity for all $p < 0$, and keeps both
/// single-terminus (`> -0.45`) and simultaneous N+C (`> -0.90`) terminal IDR crops strictly
/// inside [`MutationalEffectClass::NearlyNeutral`] ($\Delta E \ge -1.0$).
#[inline]
#[must_use]
pub fn attenuate_terminal_idr_deletion(raw_penalty: f32) -> f32 {
    const SMALL_SIGNAL_SLOPE: f32 = 0.10;
    const ASYMPTOTE_ABS: f32 = 0.45;
    if !raw_penalty.is_finite() || raw_penalty >= 0.0 {
        return 0.0;
    }
    let scaled = SMALL_SIGNAL_SLOPE * raw_penalty;
    scaled / (1.0 + scaled.abs() / ASYMPTOTE_ABS)
}

/// Canonical single source of truth for scoring a deletion run `[scored_start..=scored_end]`
/// within half-open `env_bounds` under `policy` (`RW-3`), returning both the penalty and whether
/// terminal-IDR attenuation applied.
#[must_use]
pub fn score_batch_deletion_run_with_policy_detail(
    profiles: &[ColumnIndelProfile],
    scored_start: usize,
    scored_end: usize,
    env_bounds: Span0<CentroidCol>,
    policy: BatchDeletionPolicy,
) -> DeletionRunScore {
    let raw = score_deletion_run(profiles, scored_start, scored_end);
    let Some(core) = policy.parent_folded_core_cols else {
        return DeletionRunScore {
            penalty_bits: raw,
            terminal_attenuated: false,
        };
    };
    let env_lo = env_bounds.start_usize();
    let env_hi = env_bounds.end_usize().saturating_sub(1);
    let core_lo = core.start_usize();
    let core_hi = core.end_usize().saturating_sub(1);
    let is_outside_n = scored_start == env_lo && scored_end < core_lo;
    let is_outside_c = scored_end == env_hi && scored_start > core_hi;
    if is_outside_n || is_outside_c {
        DeletionRunScore {
            penalty_bits: attenuate_terminal_idr_deletion(raw),
            terminal_attenuated: true,
        }
    } else {
        DeletionRunScore {
            penalty_bits: raw,
            terminal_attenuated: false,
        }
    }
}

/// Canonical single source of truth for scoring a deletion run `[scored_start..=scored_end]`
/// within half-open `env_bounds` under `policy` (`RW-3`).
#[must_use]
pub fn score_batch_deletion_run_with_policy(
    profiles: &[ColumnIndelProfile],
    scored_start: usize,
    scored_end: usize,
    env_bounds: Span0<CentroidCol>,
    policy: BatchDeletionPolicy,
) -> f32 {
    score_batch_deletion_run_with_policy_detail(
        profiles,
        scored_start,
        scored_end,
        env_bounds,
        policy,
    )
    .penalty_bits
}

/// Closed 1-byte policy controlling whether `batch_leaderboard` evaluates Potts pairwise
/// double-mutant cycle couplings $J_{ij}(a, b)$ on multi-mutant variants (`Gap 2.1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BatchPairwiseEpistasisMode {
    /// Additive per-site batch scoring (`BatchMultiMutantMode::AdditiveSingleSite`).
    #[default]
    Disabled = 0,
    /// Evaluate `PottsDirectCouplingModel::shrunk_multi_mutant_delta_j_bits` on `ParentAnchored`
    /// multi-mutants (`>= 2` anchor-relative canonical substitutions) whenever the table carries
    /// a solved Potts model (`effective_neff >= 64.0`).
    PottsPairwise = 1,
}

const _: () = assert!(core::mem::size_of::<BatchPairwiseEpistasisMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BatchPairwiseEpistasisMode>>() == 1);

/// Closed 1-byte parent disulfide redox state for monoisotopic `batch_leaderboard.delta_mass_da`
/// (`INV-W8-3`): breaking `k` distinct oxidized intra-chain 3D disulfide bonds restores `+k * H2`
/// (`+k * DISULFIDE_BOND_H2_MONO_DA`) relative to the oxidized parent mass.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DisulfideRedoxState {
    /// Reducing compartment (e.g., `Cytosolic`) or zero active oxidized intra-chain disulfides.
    #[default]
    Reduced = 0,
    /// Oxidizing compartment (e.g., `Secreted`, `Membrane`) where native intra-chain 3D disulfides
    /// are oxidized (`-2 H` per bond in the parent).
    Oxidized = 1,
}

const _: () = assert!(core::mem::size_of::<DisulfideRedoxState>() == 1);

impl DisulfideRedoxState {
    #[inline]
    #[must_use]
    pub const fn from_oxidizing(oxidizing: bool) -> Self {
        if oxidizing {
            Self::Oxidized
        } else {
            Self::Reduced
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_oxidized(self) -> bool {
        matches!(self, Self::Oxidized)
    }
}

/// Cohesive domain options for [`HoistedClusterEpistasisTable::evaluate_construct_batch_with_options`]
/// (`INV-W3A-3`, `INV-INDEL-3D-PHYSICS-1`, `RW-3`, `RM-171`, `Bug 1.6`, `Gap 2.1`, `INV-W8-3`).
#[derive(Copy, Clone, Debug, Default)]
pub struct BatchEvalOptions<'a> {
    pub parent_policy: BatchParentPolicy<'a>,
    pub reference_envelope: Option<Span0<CentroidCol>>,
    pub indel_3d_context: Option<Indel3dContext<'a>>,
    pub parent_folded_core_cols: Option<Span0<CentroidCol>>,
    pub site_track: Option<&'a PerResidue3dSiteTrack>,
    /// Optional expressed parent sequence used for `RM-136` `delta_mass_da` and expressed-frame
    /// `ExplicitParentEditAlignment` rebasing when `parent_policy` carries a cleaved cargo.
    pub expressed_parent_residues: Option<&'a [Residue]>,
    pub invalid_entry_indices: &'a [usize],
    /// Pairwise Potts multi-mutant coupling policy (`Gap 2.1`).
    pub pairwise_epistasis: BatchPairwiseEpistasisMode,
    /// Optional 1:1 structured explicit edit alignments materialized from `mutations` shorthand,
    /// bypassing Gotoh DP re-alignment (`Bug 1.6`).
    pub explicit_edits: Option<&'a [ExplicitParentEditAlignment]>,
    /// Parent intra-chain disulfide redox state governing `+k * H2` mass restoration (`INV-W8-3`).
    pub disulfide_redox: DisulfideRedoxState,
}

use crate::wire::serde_skip::is_false;

/// Ranked candidate construct entry in a hoisted batch leaderboard (`RM-43`, `INV-W3A-3`, `RM-171`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructBatchRankEntry {
    /// Monotonic 1-based rank (`Some(1..=K)`) strictly for `BatchVariantStatus::Scored` entries;
    /// `None` (omitted on wire) for `UnscoredOutsideCoverage` and `Outlier` entries
    /// (`INV-W5B-RANK-SCORED-ONLY-4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank: Option<u32>,
    pub construct_idx: u16,
    pub construct_label: String,
    pub status: BatchVariantStatus,
    pub mutated_sites: u16,
    /// Authoritative scalar score used for ranking and `effect_class` (`None` iff `status != Scored`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composite_score: Option<f32>,
    /// Unattenuated evolutionary pillar total $\Delta E$ in calibrated bits (`log2`, `None` under `Pvvep3dOnly`, non-`Scored`, or `M > 0 && S_MSA == ∅`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evo_delta_e: Option<f32>,
    /// Epistatic $\Delta E$ in bits (`+` = beneficial, `-` = deleterious):
    /// pairwise `J_ij` + Hopfield cross-terms under `PVVEP08`, or analytical GEMME/Potts terms
    /// under `AnalyticalMsaFallback` (`None` when non-`Scored` or unmapped).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_e_epistatic: Option<f32>,
    /// 3D-contact-local `Struct3dTowerV4` pairwise epistatic contribution in calibrated bits (`None` for `< 2` substitutions or non-`PVVEP08`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_e_epi_struct3d: Option<f32>,
    /// Global Hopfield + sequence-graph `EvoTowerV6` epistatic contribution in calibrated bits (`None` for `< 2` substitutions or non-`PVVEP08`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_e_epi_evo: Option<f32>,
    /// Unattenuated 3D structural pillar total $\Delta E$ in calibrated bits (`log2`, `None` under `PvvepEvoOnly`/`AnalyticalMsaFallback`, non-`Scored`, non-finite, or unmodeled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub struct3d_delta_e: Option<f32>,
    pub ultraconserved_violations: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect_class: Option<MutationalEffectClass>,
    /// Mutated `1-based` construct positions covered by neither MSA nor reliable 3D (`omitted` when empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unscored_positions: Vec<ConstructPos1>,
    /// Construct-frame primary driving edit: worst deleterious edit (`score_bits < 0.0` or
    /// `SS-break`), or strongest positive edit when all scored edits are non-negative (`None` for
    /// WT, `Outlier`, or `UnscoredOutsideCoverage`; `INV-W4C-PRIMARY-EDIT-4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_edit: Option<String>,
    /// Bounded `RM-171` 3D/1D site context (`<= 4` sites; strictly `None` on Mode 2, WT, or non-`Scored`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub site: Option<String>,
    /// Exact `f64` neutral monoisotopic mass shift (`cand - expressed_parent`) in Daltons (`RM-136`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_mass_da: Option<f64>,
    /// Non-scoring structural safety flag: `true` iff this `ParentAnchored` variant mutates away
    /// or deletes at least one verified 3D disulfide-bonded cysteine (`INV-TRUST-DISULFIDE-LOCK-1`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub breaks_3d_disulfide: bool,
    /// Non-scoring 3D coverage flag when active 3D scoring encountered an unmodeled backbone gap
    /// (e.g., `HETATM` chromophore or missing loop) on any mutated site (`INV-TRUST-BATCH-UNMODELED-3D-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub struct3d_status: Option<BatchStruct3dStatus>,
    /// Sorted `1-based` construct positions of mutated sites lacking a modeled 3D atom when
    /// 3D scoring is active (`omitted` when empty, `INV-TRUST-BATCH-UNMODELED-3D-1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unmodeled_3d_sites: Vec<ConstructPos1>,
}

/// Coordinate frame of a [`WindowedDmsReport`] (`INV-DMS-FRAME-PARITY-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DmsCoordinateFrame {
    /// Construct-native `1-based` coordinates (`1..=L_construct`, emitted when `base_residues` is supplied).
    Construct = 1,
    /// Cluster centroid `1-based` match-column coordinates (`1..=M`, emitted when cluster-only).
    #[default]
    Centroid = 2,
}

const _: () = assert!(core::mem::size_of::<Option<DmsCoordinateFrame>>() == 1);

impl DmsCoordinateFrame {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Construct => "construct",
            Self::Centroid => "centroid",
        }
    }
}

/// Requested coordinate frame and closed `1-based` target interval of a [`WindowedDmsReport`] (`INV-DMS-FRAME-PARITY-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "coordinate_frame", rename_all = "snake_case")]
pub enum DmsWindowTarget {
    /// Construct-native `1-based` coordinates (`1..=L_construct`, emitted when `base_residues` is supplied).
    Construct { span: ConstructSpan1 },
    /// Cluster centroid `1-based` match-column coordinates (`1..=M`, emitted when cluster-only).
    Centroid { span: CentroidColSpan1 },
}

impl DmsWindowTarget {
    #[inline]
    #[must_use]
    pub const fn coordinate_frame(self) -> DmsCoordinateFrame {
        match self {
            Self::Construct { .. } => DmsCoordinateFrame::Construct,
            Self::Centroid { .. } => DmsCoordinateFrame::Centroid,
        }
    }

    #[inline]
    #[must_use]
    pub const fn start_1based(self) -> u16 {
        match self {
            Self::Construct { span } => span.start_1based(),
            Self::Centroid { span } => span.start_1based(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn end_1based(self) -> u16 {
        match self {
            Self::Construct { span } => span.end_1based(),
            Self::Centroid { span } => span.end_1based(),
        }
    }
}

/// Ranked single-point substitution entry in a windowed in-silico DMS scan (`RM-43`, `INV-DMS-FRAME-PARITY-1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DmsSingleMutantEntry {
    pub rank: u16,
    /// `1-based` cluster centroid column (`1..=M`); `None` in orphan `Pvvep3dOnly` or 3D-only overhang sites.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub centroid_col: Option<CentroidCol1>,
    /// `1-based` construct residue position (`1..=L_construct`), `Some` iff `coordinate_frame == Construct`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub construct_pos: Option<ConstructPos1>,
    pub wt_aa: char,
    pub mut_aa: char,
    pub mutation_code: String,
    pub composite_score: f32,
    /// Unattenuated evolutionary pillar total $\Delta E$ in calibrated bits (`log2`, `None` on 3D-only overhangs and `Pvvep3dOnly`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evo_delta_e: Option<f32>,
    /// Pure unblended epistatic MSA $\Delta E$ in bits (`None` on 3D-only overhangs and `Pvvep3dOnly`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_e_epistatic: Option<f32>,
    /// Unattenuated 3D structural pillar total $\Delta E$ in calibrated bits (`log2`) when 3D is active and modeled at this site.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub struct3d_delta_e: Option<f32>,
    pub ultraconserved: bool,
    /// `true` iff this substitution introduces an unpaired `Cys` (`wt_aa != 'C' && mut_aa == 'C'`)
    /// inside an oxidizing / disulfide-bonded compartment (`INV-T1-8`).
    #[serde(default, skip_serializing_if = "core::ops::Not::not")]
    pub redox_cys_warning: bool,
}

/// Compact per-site deleterious/intolerant summary emitted inline on [`WindowedDmsReport`]
/// (`INV-W2B-DMS-SINGLEPASS-6`), surfacing the most mutationally intolerant sites (`mean_delta_e < 0`)
/// alongside stabilizing `top_single_mutants` in a single call.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DmsDeleteriousSiteSummary {
    /// 1-based construct residue coordinate (`Some` in `Construct` frame).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub construct_pos: Option<ConstructPos1>,
    /// 1-based cluster centroid column (`Some` when aligned to centroid).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub centroid_col: Option<CentroidCol1>,
    pub wt_aa: char,
    /// Mean finite `composite_score` across evaluated substitutions at this site (`< 0.0`).
    pub mean_delta_e: f32,
    /// Most deleterious substitution at this site (e.g., `"G12P"`).
    pub worst_mutation: String,
    /// Minimum finite `composite_score` at this site.
    pub worst_delta_e: f32,
    /// Number of evaluated substitutions at this site with `composite_score < 0.0`.
    pub deleterious_count: u8,
    /// Total evaluated finite substitutions at this site (`1..=19`).
    pub evaluated_count: u8,
}

/// Windowed in-silico saturation mutagenesis report (`RM-43`, `INV-DMS-FRAME-PARITY-1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct WindowedDmsReport {
    #[serde(flatten)]
    pub target: DmsWindowTarget,
    /// Aligned `1-based` centroid column span `[min_col, max_col]` evaluated (`None` iff `window_cols == 0`,
    /// e.g. when 100% of a construct window falls inside an unaligned terminal tag).
    #[serde(default)]
    pub centroid_span: Option<CentroidColSpan1>,
    /// Exact count of evaluated aligned columns (`<= 64`, `mutable_columns_count + locked_columns_count == window_cols`).
    pub window_cols: u16,
    pub evaluated_single_mutants: u32,
    /// Exact count of evaluated single mutants with stabilizing `composite_score > 0.0` before
    /// per-site (`<= 3`) and `top_k` inline truncation (`INV-W13-DMS-FULL-DRILLDOWN-8`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beneficial_single_count: Option<u32>,
    /// Per-site diversity cap (`MAX_DMS_SINGLES_PER_SITE = 3`) applied to inline
    /// `top_single_mutants` while preserving original pre-cap `1..=N` global ranks
    /// (`INV-W1-DMS-GLOBAL-RANK-4`, `INV-W2-DMS-CAP-META-5`).
    pub max_entries_per_site: u8,
    /// Concise rank-gap note emitted strictly when `max_entries_per_site` capping skips a
    /// higher-ranked substitution at an already-saturated site, producing non-contiguous `rank`
    /// numbers in `top_single_mutants`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_note: Option<String>,
    pub mutable_columns_count: u16,
    pub locked_columns_count: u16,
    /// Sorted ascending `1-based` locked positions in `coordinate_frame` (`locked_positions.len() == locked_columns_count`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub locked_positions: Vec<u16>,
    /// Sorted ascending `1-based` requested positions covered by neither MSA nor reliable 3D (`window_cols + unaligned_positions.len() == span.len()`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unaligned_positions: Vec<u16>,
    /// Stabilizing single-point substitutions (`composite_score > 0.0`, capped at `<= 3` per site,
    /// sorted descending by `composite_score`; empty when no substitution in the window is stabilizing).
    pub top_single_mutants: Vec<DmsSingleMutantEntry>,
    /// Compact preview (`<= 8`) of the most mutationally intolerant sites (`mean_delta_e < 0.0`)
    /// in the scanned window, sorted ascending by `mean_delta_e` (`INV-W2B-DMS-SINGLEPASS-6`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub most_deleterious_sites: Vec<DmsDeleteriousSiteSummary>,
    /// Full evaluated finite single-mutant spectrum (including neutral & deleterious `<= 0.0`
    /// mutations, sorted descending by `composite_score`, `len == evaluated_single_mutants <= 1,280`)
    /// retained in-memory for lossless `pvault://audit/{handle}/dms` MCP drill-down without bloating
    /// inline JSON or `OpenAPI` schemas (`INV-W13-DMS-FULL-DRILLDOWN-8`, `INV-5.1`).
    #[serde(skip)]
    #[cfg_attr(feature = "schema", schemars(skip))]
    pub all_single_mutants: Vec<DmsSingleMutantEntry>,
    /// Scoring modality provenance (`pvvep_evo_only` | `pvvep_3d_only` | `pvvep_dual_3d_evo` | `analytical_msa_fallback`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitness_source: Option<FitnessSource>,
    /// Physical unit of `composite_score` (`"calibrated_nats"`, base-$e$ log-odds, unified with
    /// `vep_landscape`, `score-variants`, and `optimize_construct`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_unit: Option<String>,
    /// Concise redox advisory emitted strictly when at least one reported DMS single mutant
    /// carries `redox_cys_warning == true` under an oxidizing/disulfide compartment (`INV-T1-8`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oxidizing_redox_cys_note: Option<String>,
}

impl WindowedDmsReport {
    #[inline]
    #[must_use]
    pub const fn coordinate_frame(&self) -> DmsCoordinateFrame {
        self.target.coordinate_frame()
    }
}

/// Frame-tagged residue coordinate carried in [`ColumnEpistasisCoupling`] (`2 bytes`,
/// `#[serde(transparent)]`).
///
/// Interpreted strictly according to [`ColumnEpistasisReport::coordinate_frame`]:
/// - [`EpistasisCoordinateFrame::Centroid`]: `0-based` cluster centroid column (`CentroidCol0`, `0..M`).
/// - [`EpistasisCoordinateFrame::Construct`]: `1-based` construct residue position (`ConstructPos1`, `1..=L`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EpistasisColIndex(u16);

const _: () = assert!(core::mem::size_of::<EpistasisColIndex>() == 2);

impl EpistasisColIndex {
    /// Wraps a `0-based` cluster centroid column (`CentroidCol0`) for `Centroid`-frame reports.
    #[inline]
    #[must_use]
    pub const fn from_centroid_col0(col: CentroidCol0) -> Self {
        Self(col.get())
    }

    /// Wraps a `1-based` construct residue position (`ConstructPos1`) for `Construct`-frame reports.
    #[inline]
    #[must_use]
    pub const fn from_construct_pos1(pos: ConstructPos1) -> Self {
        Self(pos.get())
    }

    /// Raw underlying `u16` coordinate integer (0-based in `Centroid` frame, 1-based in `Construct` frame).
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u16 {
        self.0
    }

    /// Raw coordinate as `usize`.
    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    /// Returns `Some(CentroidCol0)` strictly when `frame == EpistasisCoordinateFrame::Centroid`.
    #[inline]
    #[must_use]
    pub const fn as_centroid_col0(self, frame: EpistasisCoordinateFrame) -> Option<CentroidCol0> {
        match frame {
            EpistasisCoordinateFrame::Centroid => CentroidCol0::new(self.0),
            EpistasisCoordinateFrame::Construct => None,
        }
    }

    /// Returns `Some(ConstructPos1)` strictly when `frame == EpistasisCoordinateFrame::Construct`.
    #[inline]
    #[must_use]
    pub const fn as_construct_pos1(self, frame: EpistasisCoordinateFrame) -> Option<ConstructPos1> {
        match frame {
            EpistasisCoordinateFrame::Construct => ConstructPos1::new(self.0),
            EpistasisCoordinateFrame::Centroid => None,
        }
    }
}

/// Single APC-corrected mutual information co-evolutionary coupling pair `(col_i, col_j)`.
///
/// Coordinates are interpreted according to [`ColumnEpistasisReport::coordinate_frame`]:
/// `0-based` [`CentroidCol0`] in `Centroid` frame, or `1-based` [`ConstructPos1`] in `Construct` frame.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(
    feature = "schema",
    derive(schemars::JsonSchema),
    schemars(rename = "EpistasisCouplingDto")
)]
pub struct ColumnEpistasisCoupling {
    /// Coordinate `i` (`0-based` centroid column in `Centroid` frame, `1-based` construct residue in `Construct` frame).
    pub col_i: EpistasisColIndex,
    /// Coordinate `j` (`0-based` centroid column in `Centroid` frame, `1-based` construct residue in `Construct` frame).
    pub col_j: EpistasisColIndex,
    pub raw_mi_bits: f32,
    pub mi_apc_bits: f32,
    /// APC-corrected Potts coupling Frobenius norm (`Some` when direct Potts ranking is active).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub potts_frob_apc: Option<f32>,
    pub distance_angstroms: Option<f32>,
}

impl ColumnEpistasisCoupling {
    /// Explicit `1-based` coordinate `i` (`col_i + 1` in `Centroid` frame; `col_i` in `Construct` frame).
    #[inline]
    #[must_use]
    pub const fn pos_i_1based(self, frame: EpistasisCoordinateFrame) -> Option<u16> {
        match frame {
            EpistasisCoordinateFrame::Centroid => match self.col_i.as_centroid_col0(frame) {
                Some(c) => Some(c.to_1based().get()),
                None => None,
            },
            EpistasisCoordinateFrame::Construct => match self.col_i.as_construct_pos1(frame) {
                Some(p) => Some(p.get()),
                None => None,
            },
        }
    }

    /// Explicit `1-based` coordinate `j` (`col_j + 1` in `Centroid` frame; `col_j` in `Construct` frame).
    #[inline]
    #[must_use]
    pub const fn pos_j_1based(self, frame: EpistasisCoordinateFrame) -> Option<u16> {
        match frame {
            EpistasisCoordinateFrame::Centroid => match self.col_j.as_centroid_col0(frame) {
                Some(c) => Some(c.to_1based().get()),
                None => None,
            },
            EpistasisCoordinateFrame::Construct => match self.col_j.as_construct_pos1(frame) {
                Some(p) => Some(p.get()),
                None => None,
            },
        }
    }
}

/// Coordinate frame for residue column indices carried in [`ColumnEpistasisReport::top_couplings`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum EpistasisCoordinateFrame {
    /// `0-based` cluster centroid column coordinates (`CentroidCol0`, `0..M`).
    #[default]
    Centroid = 0,
    /// `1-based` query construct residue coordinates (`ConstructPos1`, `1..=L_construct`).
    Construct = 1,
}

const _: () = assert!(core::mem::size_of::<EpistasisCoordinateFrame>() == 1);
const _: () = assert!(core::mem::size_of::<Option<EpistasisCoordinateFrame>>() == 1);

/// Co-evolutionary epistasis report ($MI_{ij}^{\text{APC}}$) for a cluster or clade.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(
    feature = "schema",
    derive(schemars::JsonSchema),
    schemars(rename = "EpistasisReportDto")
)]
pub struct ColumnEpistasisReport {
    pub cluster_id: ClusterId,
    pub evaluated_seqs: u32,
    pub active_columns: u16,
    #[serde(default)]
    pub coordinate_frame: EpistasisCoordinateFrame,
    pub top_couplings: Vec<ColumnEpistasisCoupling>,
}

impl ColumnEpistasisReport {
    /// Projects `Centroid`-frame `top_couplings` onto `1-based` construct residue coordinates
    /// (`1..=L_construct`) using `aligned_query_cols` (`query_idx -> Option<CentroidCol0>`) and
    /// `expressed_offset0` (`0` for non-fusion chains; cargo start offset for bifurcated fusions).
    ///
    /// Drops any coupling pair where either centroid column is unmapped in the construct,
    /// canonicalizes `col_i < col_j`, and sets `coordinate_frame = EpistasisCoordinateFrame::Construct`
    /// (`INV-W4A-8`).
    #[must_use]
    pub fn project_to_construct_1based(
        &self,
        centroid_len: usize,
        aligned_query_cols: &[Option<CentroidCol0>],
        expressed_offset0: usize,
    ) -> Self {
        let mut projected = self.clone();
        if projected.coordinate_frame != EpistasisCoordinateFrame::Centroid {
            return projected;
        }
        projected.coordinate_frame = EpistasisCoordinateFrame::Construct;
        if projected.top_couplings.is_empty() || centroid_len == 0 || aligned_query_cols.is_empty()
        {
            projected.top_couplings.clear();
            return projected;
        }
        let mut col_to_pos1: Vec<Option<ConstructPos1>> = vec![None; centroid_len];
        for (q_idx, &opt_col) in aligned_query_cols.iter().enumerate() {
            if let Some(col) = opt_col
                && let Some(slot) = col_to_pos1.get_mut(col.as_usize())
                && slot.is_none()
            {
                *slot = construct_pos1_from_offset(expressed_offset0, q_idx);
            }
        }
        let mut mapped: Vec<ColumnEpistasisCoupling> =
            Vec::with_capacity(projected.top_couplings.len());
        for c in &projected.top_couplings {
            let Some(ci) = c.col_i.as_centroid_col0(EpistasisCoordinateFrame::Centroid) else {
                continue;
            };
            let Some(cj) = c.col_j.as_centroid_col0(EpistasisCoordinateFrame::Centroid) else {
                continue;
            };
            let Some(pi) = col_to_pos1.get(ci.as_usize()).copied().flatten() else {
                continue;
            };
            let Some(pj) = col_to_pos1.get(cj.as_usize()).copied().flatten() else {
                continue;
            };
            if pi == pj {
                continue;
            }
            let (lo, hi) = if pi < pj { (pi, pj) } else { (pj, pi) };
            mapped.push(ColumnEpistasisCoupling {
                col_i: EpistasisColIndex::from_construct_pos1(lo),
                col_j: EpistasisColIndex::from_construct_pos1(hi),
                raw_mi_bits: c.raw_mi_bits,
                mi_apc_bits: c.mi_apc_bits,
                potts_frob_apc: c.potts_frob_apc,
                distance_angstroms: c.distance_angstroms,
            });
        }
        projected.top_couplings = mapped;
        projected
    }

    /// Shifts `Construct`-frame `1-based` coupling coordinates forward by `offset0` (e.g., cargo-to-expressed
    /// N-terminal fusion rebasing), dropping any pair that would exceed `u16::MAX` (`INV-W4A-8`).
    pub fn shift_construct_positions(&mut self, offset0: usize) {
        if self.coordinate_frame != EpistasisCoordinateFrame::Construct || offset0 == 0 {
            return;
        }
        self.top_couplings.retain_mut(|c| {
            let Some(pi) = c
                .col_i
                .as_construct_pos1(EpistasisCoordinateFrame::Construct)
            else {
                return false;
            };
            let Some(pj) = c
                .col_j
                .as_construct_pos1(EpistasisCoordinateFrame::Construct)
            else {
                return false;
            };
            let Some(new_i) = usize::from(pi.get())
                .checked_add(offset0)
                .and_then(ConstructPos1::try_from_usize)
            else {
                return false;
            };
            let Some(new_j) = usize::from(pj.get())
                .checked_add(offset0)
                .and_then(ConstructPos1::try_from_usize)
            else {
                return false;
            };
            c.col_i = EpistasisColIndex::from_construct_pos1(new_i);
            c.col_j = EpistasisColIndex::from_construct_pos1(new_j);
            true
        });
    }
}

/// Unified request parameters for evaluating a single construct, a batch of candidate
/// constructs, and/or a windowed in-silico DMS scan against a [`HoistedClusterEpistasisTable`].
#[derive(Clone, Debug, Default)]
pub struct HoistedConstructSuiteRequest<'a> {
    pub base_residues: Option<&'a [Residue]>,
    pub include_single_fitness: bool,
    pub batch_construct_seqs: Option<&'a [String]>,
    pub dms_span: Option<crate::types::ConstructSpan1>,
    pub dms_top_k: usize,
}

/// Cohesive evaluation report produced by [`HoistedClusterEpistasisTable::evaluate_suite`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HoistedConstructSuiteReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub construct_fitness: Option<ConstructFitnessSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_evaluated_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_leaderboard_meta: Option<BatchLeaderboardMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_leaderboard: Option<Vec<ConstructBatchRankEntry>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dms_window: Option<WindowedDmsReport>,
}

impl HoistedConstructSuiteReport {
    /// Truncates `batch_leaderboard` (preserving `batch_evaluated_count`) and
    /// `dms_window` mutant lists to satisfy inline response byte budgets (`INV-5.1`).
    pub fn truncate_inline(&mut self, max_leaderboard: usize, max_dms_entries: usize) {
        if let Some(ref mut lb) = self.batch_leaderboard {
            lb.truncate(max_leaderboard);
        }
        if let Some(ref mut dms) = self.dms_window {
            dms.top_single_mutants.truncate(max_dms_entries);
        }
    }
}

/// Initialization policy governing whether Dunn et al. (2008) APC background marginals and
/// coupled-pair CSR are computed eagerly during table construction or deferred until 3D contact
/// gating resolves (`INV-PERF-APC-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ApcMiInitMode {
    /// Compute APC background immediately iff `effective_neff >= MIN_EPISTASIS_PAIRWISE_NEFF`.
    /// Default for standalone `VaultReader` and public `build_pooled_epistasis_table` callers.
    #[default]
    ComputeIfDeep,
    /// Defer APC MI computation until 3D contact gating completes (`VaultService` orchestration),
    /// then materialize strictly if `gating_mode == ApcBackgroundCorrected && effective_neff >= 64.0`.
    DeferUntilGatingResolved,
}

/// Encapsulated APC background MI marginals and coupled-pair CSR (`INV-PERF-APC-1`).
///
/// Canonical bijection invariant:
/// - `Contact3dGated` or `effective_neff < MIN_EPISTASIS_PAIRWISE_NEFF` (`64.0`) => `Uncomputed`.
/// - Finalized `ApcBackgroundCorrected` with `effective_neff >= 64.0` => `Computed`.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ApcBackgroundState {
    #[default]
    Uncomputed,
    Computed {
        col_apc_marginal: Vec<f32>,
        mean_apc_mi: f32,
        apc_coupled_pairs: Option<HoistedColumn3dContacts>,
    },
}

/// Cohesive domain input bundle for constructing a [`HoistedClusterEpistasisTable`].
#[derive(Clone, Debug)]
pub struct HoistedEpistasisBuildInput {
    pub centroid_residues: Vec<Residue>,
    pub sampled_rows: u16,
    pub effective_neff: f32,
    pub col_residue_masks: Vec<[SampledRowBitmask; 21]>,
    pub dms_delta_e: Vec<[f32; 20]>,
    pub ultraconserved_flags: Vec<bool>,
    pub dominant_residues: Vec<Residue>,
    pub epistasis_report: ColumnEpistasisReport,
    pub apc_init: ApcMiInitMode,
}

/// Exact indel-consistent pairwise sequence identity & mutation counts (`INV-W4A-1`).
///
/// Upholds the exact algebraic conservation law:
/// `exact_matches + total_mutated_positions == alignment_denominator`, where
/// `alignment_denominator == aligned_positions + internal_indel_positions`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PairwiseIndelIdentity {
    pub exact_matches: u16,
    pub aligned_positions: u16,
    pub internal_indel_positions: u16,
    pub total_mutated_positions: u16,
}

impl PairwiseIndelIdentity {
    /// Indel-consistent alignment denominator (`aligned_positions + internal_indel_positions`).
    #[inline]
    #[must_use]
    pub const fn alignment_denominator(self) -> u16 {
        self.aligned_positions
            .saturating_add(self.internal_indel_positions)
    }

    /// Indel-consistent pairwise identity percentage rounded to 1 decimal place (`0.0..=100.0`).
    #[inline]
    #[must_use]
    pub fn pct_id_rounded_1dp(self) -> f32 {
        let denom = self.alignment_denominator();
        if denom == 0 {
            0.0
        } else {
            ((f32::from(self.exact_matches) * 100.0 / f32::from(denom)) * 10.0).round() / 10.0
        }
    }

    /// Unrounded indel-consistent pairwise identity percentage (`0.0..=100.0`).
    #[inline]
    #[must_use]
    pub fn pct_id(self) -> f32 {
        let denom = self.alignment_denominator();
        if denom == 0 {
            0.0
        } else {
            f32::from(self.exact_matches) * 100.0 / f32::from(denom)
        }
    }
}

/// Computes exact indel-consistent glocal pairwise identity and mutation counts between `query`
/// and `reference` via [`FrameProjection`], counting only internal deletions/insertions strictly
/// between the first and last aligned columns (`INV-W4A-1`).
#[must_use]
pub fn compute_pairwise_indel_consistent_identity(
    query: &[Residue],
    reference: &[Residue],
) -> PairwiseIndelIdentity {
    if query.is_empty() || reference.is_empty() {
        return PairwiseIndelIdentity::default();
    }
    let proj = FrameProjection::<Construct, Construct>::build(query, reference);
    if proj.is_exact_sequence_identity() {
        let n = u16::try_from(query.len()).unwrap_or(u16::MAX);
        return PairwiseIndelIdentity {
            exact_matches: n,
            aligned_positions: n,
            internal_indel_positions: 0,
            total_mutated_positions: 0,
        };
    }
    if proj.is_one_to_one() {
        let n = query.len().min(reference.len());
        let mut exact = 0u16;
        for (&a, &b) in query.iter().zip(reference.iter()).take(n) {
            if a == b {
                exact = exact.saturating_add(1);
            }
        }
        let aligned = u16::try_from(n).unwrap_or(u16::MAX);
        return PairwiseIndelIdentity {
            exact_matches: exact,
            aligned_positions: aligned,
            internal_indel_positions: 0,
            total_mutated_positions: aligned.saturating_sub(exact),
        };
    }
    let mut exact = 0u16;
    let mut aligned = 0u16;
    let mut internal_indels = 0u16;
    let mut prev: Option<(usize, usize)> = None;
    for (r_idx, &ref_aa) in reference.iter().enumerate() {
        let Some(q_pos) = proj.project_back_raw_0based(r_idx) else {
            continue;
        };
        let q_idx = q_pos.as_usize();
        let Some(&q_aa) = query.get(q_idx) else {
            continue;
        };
        aligned = aligned.saturating_add(1);
        if q_aa == ref_aa {
            exact = exact.saturating_add(1);
        }
        if let Some((prev_q, prev_r)) = prev {
            let del_gap = r_idx.saturating_sub(prev_r + 1);
            let ins_gap = q_idx.saturating_sub(prev_q + 1);
            internal_indels = internal_indels
                .saturating_add(u16::try_from(del_gap).unwrap_or(u16::MAX))
                .saturating_add(u16::try_from(ins_gap).unwrap_or(u16::MAX));
        }
        prev = Some((q_idx, r_idx));
    }
    let subs = aligned.saturating_sub(exact);
    PairwiseIndelIdentity {
        exact_matches: exact,
        aligned_positions: aligned,
        internal_indel_positions: internal_indels,
        total_mutated_positions: subs.saturating_add(internal_indels),
    }
}

/// Cohesive optional inputs for [`HoistedClusterEpistasisTable::scan_windowed_dms_with_safety`]
/// (`INV-DMS-COFACTOR-LOCK-1`, `INV-T1-8`).
#[derive(Copy, Clone, Debug, Default)]
pub struct WindowedDmsScanOptions<'a> {
    pub extra_locked_construct_mask: Option<&'a [bool]>,
    pub redox_regime: CompartmentRedoxRegime,
}

/// WT-relative independent and epistatic fitness delta returned by
/// [`HoistedWtEpistasisContext::evaluate_wt_delta_construct_mutations`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct WtDeltaFitness {
    /// $\Delta E_{\text{indep}}(\text{variant}) - \Delta E_{\text{indep}}(\text{WT})$.
    pub delta_e_indep: f32,
    /// $\Delta E_{\text{epistatic}}(\text{variant}) - \Delta E_{\text{epistatic}}(\text{WT})$.
    pub delta_e_epistatic: f32,
    /// $\Delta E_{\text{total}}(\text{variant}) - \Delta E_{\text{total}}(\text{WT})$.
    pub delta_e_total: f32,
    /// Number of requested construct substitutions that mapped onto a centroid column.
    pub mapped_mutations: u16,
}
