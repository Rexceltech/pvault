//! `RM-171` Unified Batch Status, 3-Axis Metadata, and Bounded Per-Residue 3D Site Context
//! (`INV-BATCH-3AXIS-SITE-CTX-1`, `INV-AUDIT-STAGE-SSOT-3`).

use super::FitnessSource;
use super::evaluator::BatchRankingMode;
use crate::types::{ConstructPos1, Residue};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt::Write as _;

/// Maximum number of distinct mutated sites expanded inside a single `RM-171` `site` string
/// before truncating with `;+<rem>` (`INV-AUDIT-STAGE-SSOT-3`).
pub const MAX_SITE_CTX_SITES: usize = 4;

/// Closed 4-variant outlier taxonomy shared across analytical MSA and `PVVEP07` batch evaluators
/// (`1 byte`, non-zero niche).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BatchOutlierKind {
    /// Sequence failed minimum clade homology / alignment coverage thresholds.
    UnalignedOutlier = 1,
    /// Sequence looks like untranslated coding DNA/RNA rather than protein amino acids.
    NucleotideLike = 2,
    /// Candidate entry contained 0 amino-acid residues.
    EmptySequence = 3,
    /// Candidate entry contained invalid non-sequence text (e.g., JSON, URL, digits, garbage).
    InvalidSequenceInput = 4,
}

const _: () = assert!(core::mem::size_of::<BatchOutlierKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BatchOutlierKind>>() == 1);

impl BatchOutlierKind {
    /// Canonical lowercase `snake_case` wire token.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnalignedOutlier => "unaligned_outlier",
            Self::NucleotideLike => "nucleotide_like",
            Self::EmptySequence => "empty_sequence",
            Self::InvalidSequenceInput => "invalid_sequence_input",
        }
    }

    /// Returns `true` iff this outlier carries no valid amino-acid alignment (`NucleotideLike`,
    /// `EmptySequence`, or `InvalidSequenceInput`).
    #[inline]
    #[must_use]
    pub const fn is_degenerate_zero_score(self) -> bool {
        matches!(
            self,
            Self::NucleotideLike | Self::EmptySequence | Self::InvalidSequenceInput
        )
    }
}

/// Closed status partition for every row in a batch leaderboard (`1 byte` via `BatchOutlierKind`
/// niche; `INV-AUDIT-STAGE-SSOT-3`).
///
/// Serializes as a flat lowercase `snake_case` string (`"scored"`, `"unscored_outside_coverage"`,
/// `"unaligned_outlier"`, `"nucleotide_like"`, `"empty_sequence"`, `"invalid_sequence_input"`)
/// for minimal wire footprint and flat OpenAPI/TypeScript/Python enum unions.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BatchVariantStatus {
    /// Variant has at least one scored position (or is WT `M == 0`); `composite_score` is `Some`.
    #[default]
    Scored,
    /// Variant is homologous to the parent (`M > 0`), but every mutated position lies outside both
    /// MSA alignment coverage and reliable 3D coverage (`|U| == M`); `composite_score` is `None`.
    UnscoredOutsideCoverage,
    /// Variant failed sequence/homology validation; `composite_score` is `None`.
    Outlier(BatchOutlierKind),
}

const _: () = assert!(core::mem::size_of::<BatchVariantStatus>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BatchVariantStatus>>() == 1);

impl BatchVariantStatus {
    /// Canonical flat lowercase `snake_case` wire string.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scored => "scored",
            Self::UnscoredOutsideCoverage => "unscored_outside_coverage",
            Self::Outlier(kind) => kind.as_str(),
        }
    }

    /// Parses a flat wire token into [`BatchVariantStatus`].
    #[inline]
    #[must_use]
    pub fn from_str_token(s: &str) -> Option<Self> {
        match s {
            "scored" => Some(Self::Scored),
            "unscored_outside_coverage" => Some(Self::UnscoredOutsideCoverage),
            "unaligned_outlier" => Some(Self::Outlier(BatchOutlierKind::UnalignedOutlier)),
            "nucleotide_like" => Some(Self::Outlier(BatchOutlierKind::NucleotideLike)),
            "empty_sequence" => Some(Self::Outlier(BatchOutlierKind::EmptySequence)),
            "invalid_sequence_input" => Some(Self::Outlier(BatchOutlierKind::InvalidSequenceInput)),
            _ => None,
        }
    }

    /// Returns `true` iff `self == Self::Scored` (used for `skip_serializing_if` on compact MCP rows).
    #[inline]
    #[must_use]
    pub const fn is_scored(&self) -> bool {
        matches!(self, Self::Scored)
    }

    /// Returns `true` iff `self` is any [`Self::Outlier`] variant.
    #[inline]
    #[must_use]
    pub const fn is_outlier(self) -> bool {
        matches!(self, Self::Outlier(_))
    }

    /// Returns the inner [`BatchOutlierKind`] when `self` is [`Self::Outlier`].
    #[inline]
    #[must_use]
    pub const fn outlier_kind(self) -> Option<BatchOutlierKind> {
        match self {
            Self::Outlier(kind) => Some(kind),
            Self::Scored | Self::UnscoredOutsideCoverage => None,
        }
    }

    /// Strict leaderboard partition tier (`0` = `Scored`, `1` = `UnscoredOutsideCoverage`,
    /// `2..=5` = `Outlier` sub-tiers).
    #[inline]
    #[must_use]
    pub const fn sort_rank(self) -> u8 {
        match self {
            Self::Scored => 0,
            Self::UnscoredOutsideCoverage => 1,
            Self::Outlier(BatchOutlierKind::UnalignedOutlier) => 2,
            Self::Outlier(BatchOutlierKind::NucleotideLike) => 3,
            Self::Outlier(BatchOutlierKind::EmptySequence) => 4,
            Self::Outlier(BatchOutlierKind::InvalidSequenceInput) => 5,
        }
    }
}

impl Serialize for BatchVariantStatus {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for BatchVariantStatus {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::from_str_token(&s).ok_or_else(|| {
            serde::de::Error::unknown_variant(
                &s,
                &[
                    "scored",
                    "unscored_outside_coverage",
                    "unaligned_outlier",
                    "nucleotide_like",
                    "empty_sequence",
                    "invalid_sequence_input",
                ],
            )
        })
    }
}

#[cfg(feature = "schema")]
impl schemars::JsonSchema for BatchVariantStatus {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("BatchVariantStatus")
    }

    fn json_schema(_generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "type": "string",
            "enum": [
                "scored",
                "unscored_outside_coverage",
                "unaligned_outlier",
                "nucleotide_like",
                "empty_sequence",
                "invalid_sequence_input"
            ]
        })
    }
}

/// Multi-mutant epistatic interaction regime active across a batch leaderboard
/// (`INV-TRUST-BATCH-MULTIMUT-1`, `1 byte`, non-zero niche).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BatchMultiMutantMode {
    /// Multi-mutant rows sum per-site single-mutant contributions (including single-site GEMME
    /// global epistasis) without cross-site pairwise coupling $J_{ij}(a, b)$.
    AdditiveSingleSite = 1,
    /// Cross-site pairwise epistatic coupling $J_{ij}(a, b)$ contributed to at least one scored
    /// multi-mutant row in this leaderboard.
    PairwiseCoupled = 2,
}

const _: () = assert!(core::mem::size_of::<BatchMultiMutantMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BatchMultiMutantMode>>() == 1);

impl BatchMultiMutantMode {
    /// Canonical lowercase `snake_case` wire token.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AdditiveSingleSite => "additive_single_site",
            Self::PairwiseCoupled => "pairwise_coupled",
        }
    }
}

/// 3D `Struct3dTowerV3` backbone coverage status on an individual batch leaderboard entry
/// (`INV-TRUST-BATCH-UNMODELED-3D-1`, `Gap 2.2`, `1 byte`, non-zero niche).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BatchStruct3dStatus {
    /// At least one mutated site lies on a general unmodeled 3D backbone gap (e.g., missing
    /// crystal loop or unmodeled terminal tail), so 3D scoring abstained at the positions
    /// listed in `unmodeled_3d_sites`.
    UnmodeledBackboneGap = 1,
    /// At least one mutated site hits a covalent post-translational modification / chromophore
    /// backbone gap (e.g., GFP-family `[STG]YG` triad cyclized into `HETATM CRO`), where canonical-
    /// residue 3D scoring cannot model covalent chemistry.
    CovalentPtmGap = 2,
    /// At least one mutated site maps onto a modeled 3D template atom whose native crystal/PDB
    /// residue differs from the wild-type parent residue (`template_aa != wt_parent_aa`, e.g.,
    /// engineered `4KAG_A` `F64L` or `2KQP_A` `H34D/P52K/K53P`), so 3D scoring abstained cleanly
    /// at that site while keeping evolutionary MSA scoring intact.
    TemplateMismatchAbstained = 3,
    /// At least one mutated site lies outside the primary 3D scoring template (e.g., `TP53` DBD
    /// `5MCT_A`) but is modeled in a secondary projected 3D domain (e.g., tetramerization helix
    /// `1C26_A` for `L344R` / `R337S`); MSA scoring governs without mislabeling the modeled domain
    /// as an unmodeled backbone gap (`INV-W13-OUTSIDE-PRIMARY-3D-5`).
    #[serde(rename = "outside_primary_3d_domain")]
    OutsidePrimary3dDomain = 4,
}

const _: () = assert!(core::mem::size_of::<BatchStruct3dStatus>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BatchStruct3dStatus>>() == 1);

impl BatchStruct3dStatus {
    /// Canonical lowercase `snake_case` wire token.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnmodeledBackboneGap => "unmodeled_backbone_gap",
            Self::CovalentPtmGap => "covalent_ptm_gap",
            Self::TemplateMismatchAbstained => "template_mismatch_abstained",
            Self::OutsidePrimary3dDomain => "outside_primary_3d_domain",
        }
    }
}

/// Canonical calibrated physical-nat (`calibrated_nats`, base-$e$ log-odds) classification cutoffs
/// hoisted once onto [`BatchLeaderboardMeta`] from [`MutationalEffectClass`] SSOT constants
/// (`INV-VEP-THRESHOLDS-SSOT-1`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ScoreThresholdsNatsDto {
    /// Composite / evolutionary deleteriousness threshold (`-ln(2) ≈ -0.6931` nats).
    pub deleterious_composite_nats: f32,
    /// Calibrated 3D structural destabilization threshold (`-1.0` nat).
    pub destabilizing_3d_nats: f32,
    /// Positive consensus promotion threshold (`+0.50` nats).
    pub favored_consensus_nats: f32,
}

impl ScoreThresholdsNatsDto {
    /// Canonical SSOT thresholds derived directly from [`MutationalEffectClass`] constants.
    #[inline]
    #[must_use]
    pub const fn canonical() -> Self {
        Self {
            deleterious_composite_nats: super::MutationalEffectClass::DELETERIOUS_COMPOSITE_NATS,
            destabilizing_3d_nats: super::MutationalEffectClass::DELETERIOUS_STRUCT3D_NATS,
            favored_consensus_nats: super::MutationalEffectClass::FAVORED_CONSENSUS_MIN_NATS,
        }
    }
}

/// Hoisted per-batch provenance header emitted once per leaderboard (`RM-171`, `INV-BATCH-3AXIS-SITE-CTX-1`),
/// eliminating repeated per-row `ranking_mode` and `fitness_source` boilerplate across all 4 surfaces.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct BatchLeaderboardMeta {
    pub ranking_mode: BatchRankingMode,
    pub fitness_source: FitnessSource,
    /// Live VEP MSA effective depth ($N_{\text{eff}}$) backing MSA scoring (`None` under
    /// `Pvvep3dOnly`), explicitly distinct from single-cluster `chains[].cluster_neff`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_neff: Option<f32>,
    /// Active VEP neural model identifier when `PVVEP08` is active (e.g. `"pvvep08_v82_poe_c2_fold1"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vep_model: Option<String>,
    /// Multi-mutant coupling regime (`"additive_single_site"` vs `"pairwise_coupled"`); emitted
    /// when at least one `Scored` leaderboard entry has `mutated_sites >= 2`
    /// (`INV-TRUST-BATCH-MULTIMUT-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_mutant_mode: Option<BatchMultiMutantMode>,
    /// Compact hoisted epistemic scope note emitted when at least one row is
    /// `msa_disfavored_unmodeled_3d`, `msa_favored_unmodeled_3d`, `unmodeled_3d`, or scored in an
    /// MSA-only regime.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epistemic_note: Option<String>,
    /// Physical unit of `composite_score`, `evo_delta_e`, `struct3d_delta_e`, and epistatic terms
    /// (`"calibrated_nats"`, base-$e$ log-odds, unified with `vep_landscape` / `optimize_construct`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_unit: Option<String>,
    /// Canonical calibrated-nat classification thresholds (`INV-VEP-THRESHOLDS-SSOT-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_thresholds_nats: Option<ScoreThresholdsNatsDto>,
    /// Compact 1-line legend defining tokens used inside `batch_leaderboard[].site` when at least
    /// one row carries a non-empty `site` annotation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub site_legend: Option<String>,
}

impl BatchLeaderboardMeta {
    /// Canonical score unit emitted across all construct-audit batch leaderboards, DMS windows,
    /// `vep_landscape`, `score-variants`, and `optimize_construct` (`"calibrated_nats"`, base-$e$
    /// calibrated physical log-odds, `INV-VEP-UNITS-HOMOGENEITY-6`).
    pub const SCORE_UNIT_CALIBRATED_NATS: &'static str = "calibrated_nats";

    /// Canonical compact 1-line legend explaining `batch_leaderboard[].site` tokens.
    pub const SITE_LEGEND: &'static str = "surf/bnd/core=HSE-up(<=5/6-12/>12);H/E/C=DSSP;cof:/lig:=bound ligand;metal/active_site/ss/ptm:chromophore/TM/SP/idr=flags;iface:<partner>@<d>A=contact";

    /// Canonical compact epistemic caveat hoisted onto [`BatchLeaderboardMeta::epistemic_note`]
    /// whenever a batch contains unmodeled-3D/IDR or MSA-only rows (`INV-W10-1`).
    pub const EPISTEMIC_NOTE_UNMODELED_OR_MSA_ONLY: &'static str = "Unmodeled/IDR and MSA-only scores reflect cross-species MSA conservation only (3D structure and human population allele frequency / clinical pathogenicity are not evaluated); destabilizing_3d reflects 3D structural environment disruption (fold stability or surface packing/solvation).";

    /// Builds `site_legend` iff at least one leaderboard entry carries a non-empty `site` tag.
    #[must_use]
    pub fn build_site_legend(
        entries: &[super::evaluator::ConstructBatchRankEntry],
    ) -> Option<String> {
        entries
            .iter()
            .any(|e| e.site.as_deref().is_some_and(|s| !s.is_empty()))
            .then(|| Self::SITE_LEGEND.to_owned())
    }

    /// Builds `epistemic_note` iff `fitness_source` is MSA-only (`PvvepEvoOnly` /
    /// `AnalyticalMsaFallback`) or any leaderboard entry carries `MsaDisfavoredUnmodeled3d` /
    /// `MsaFavoredUnmodeled3d` / `Unmodeled3d`.
    #[must_use]
    pub fn build_epistemic_note(
        fitness_source: FitnessSource,
        entries: &[super::evaluator::ConstructBatchRankEntry],
    ) -> Option<String> {
        let is_msa_only = matches!(
            fitness_source,
            FitnessSource::PvvepEvoOnly | FitnessSource::AnalyticalMsaFallback
        );
        let has_unmodeled_row = entries.iter().any(|e| {
            matches!(
                e.effect_class,
                Some(
                    super::types::MutationalEffectClass::MsaDisfavoredUnmodeled3d
                        | super::types::MutationalEffectClass::MsaFavoredUnmodeled3d
                        | super::types::MutationalEffectClass::Unmodeled3d
                )
            )
        });
        (is_msa_only || has_unmodeled_row)
            .then(|| Self::EPISTEMIC_NOTE_UNMODELED_OR_MSA_ONLY.to_owned())
    }
}

/// Combined batch leaderboard output pairing hoisted [`BatchLeaderboardMeta`] with ranked entries.
#[derive(Clone, Debug, PartialEq)]
pub struct BatchEvalResult {
    pub meta: BatchLeaderboardMeta,
    pub entries: Vec<super::evaluator::ConstructBatchRankEntry>,
}

/// Hamelryck (2005) `HSE-up` residue burial class for `RM-171` site context (`1 byte`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResidueBurialClass {
    /// Exposed surface residue (`HSE-up < 6`).
    Surface = 1,
    /// Boundary / semi-buried residue (`6 <= HSE-up <= 12`).
    Boundary = 2,
    /// Buried hydrophobic core residue (`HSE-up > 12`).
    Core = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ResidueBurialClass>>() == 1);

impl ResidueBurialClass {
    /// Maximum upper-half-sphere exposure neighbor count (`HSE-up <= 5`) for fully exposed
    /// `Surface` residues (`INV-W7-9`).
    pub const SURFACE_MAX_HSE_UP: u8 = 5;
    /// Maximum upper-half-sphere exposure neighbor count (`HSE-up <= 12`) for `Boundary`
    /// (partially exposed) residues; residues with `HSE-up > 12` classify as `Core` (`INV-W7-9`).
    pub const BOUNDARY_MAX_HSE_UP: u8 = 12;

    /// Classifies a Hamelryck (2005) upper-half-sphere exposure neighbor count (`HSE-up`).
    #[inline]
    #[must_use]
    pub const fn from_hse_up(hse_up: u16) -> Self {
        if hse_up > Self::BOUNDARY_MAX_HSE_UP as u16 {
            Self::Core
        } else if hse_up > Self::SURFACE_MAX_HSE_UP as u16 {
            Self::Boundary
        } else {
            Self::Surface
        }
    }

    /// Compact wire token (`"core"` | `"bnd"` | `"surf"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Boundary => "bnd",
            Self::Surface => "surf",
        }
    }
}

/// Kabsch-Sander 3-state secondary structure class for `RM-171` site context (`1 byte`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ResidueDsspClass {
    Helix = 1,
    Strand = 2,
    Coil = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ResidueDsspClass>>() == 1);

impl ResidueDsspClass {
    /// Converts a canonical [`crate::types::SecondaryStructure`] state into [`ResidueDsspClass`].
    #[inline]
    #[must_use]
    pub const fn from_secondary_structure(ss: crate::types::SecondaryStructure) -> Self {
        match ss {
            crate::types::SecondaryStructure::Helix => Self::Helix,
            crate::types::SecondaryStructure::Sheet => Self::Strand,
            crate::types::SecondaryStructure::Loop | crate::types::SecondaryStructure::Turn => {
                Self::Coil
            }
        }
    }

    /// Compact 1-letter wire token (`"H"` | `"E"` | `"C"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Helix => "H",
            Self::Strand => "E",
            Self::Coil => "C",
        }
    }
}

/// Stack-allocated `<= 8`-byte ASCII tag for CCD cofactor IDs (`"ZN"`, `"HEM"`, `"NAD"`) and
/// oligomer partner chain labels (`"B"`, `"C2"`, `"sym"`, `"sym1"`). Zero heap allocations.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SmallAsciiTag {
    bytes: [u8; 8],
    len: u8,
}

impl SmallAsciiTag {
    /// Builds a [`SmallAsciiTag`] from up to 8 visible ASCII bytes (truncated safely if longer).
    #[must_use]
    pub fn from_ascii_str(s: &str) -> Option<Self> {
        let mut bytes = [0u8; 8];
        let mut len = 0usize;
        for b in s.bytes() {
            if b.is_ascii_graphic() && b != b',' && b != b';' && b != b':' && b != b'@' {
                if len < bytes.len() {
                    bytes[len] = b;
                    len += 1;
                } else {
                    break;
                }
            }
        }
        if len == 0 {
            return None;
        }
        #[expect(clippy::cast_possible_truncation, reason = "len <= 8 fits in u8")]
        Some(Self {
            bytes,
            len: len as u8,
        })
    }

    /// Returns the stored ASCII slice.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        let n = usize::from(self.len).min(self.bytes.len());
        std::str::from_utf8(&self.bytes[..n]).unwrap_or("")
    }
}

/// 1-byte bitflags capturing structural/1D site flags for `RM-171` compact context.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Site1dFlags(u8);

impl Site1dFlags {
    pub const EMPTY: Self = Self(0);
    pub const DISULFIDE: Self = Self(1 << 0);
    pub const TM: Self = Self(1 << 1);
    pub const SP: Self = Self(1 << 2);
    pub const IDR: Self = Self(1 << 3);
    pub const METAL_LIGAND: Self = Self(1 << 4);
    pub const COVALENT_PTM_CHROMOPHORE: Self = Self(1 << 5);
    /// Residue lies inside a matched PROSITE catalytic / active-site motif (`INV-W7-9`).
    pub const ACTIVE_SITE: Self = Self(1 << 6);

    #[inline]
    pub fn set(&mut self, bit: Self) {
        self.0 |= bit.0;
    }

    #[inline]
    pub fn clear(&mut self, bit: Self) {
        self.0 &= !bit.0;
    }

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
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Closed 1-byte wire prefix differentiating biological prosthetic cofactors (`"cof:"`, e.g.,
/// `cof:ZN`, `cof:HEM`, `cof:FAD`) from small-molecule pharmacological ligands or inhibitors
/// (`"lig:"`, e.g., `lig:B22`) in `RM-171` per-residue site context (`P2-8`, `INV-W6-ADT-NICHE-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SiteLigandPrefix {
    /// Prosthetic metal, redox cofactor, or folding-essential biological ligand (`"cof:"`).
    #[default]
    Cofactor = 1,
    /// Small-molecule pharmacological ligand, substrate analog, or inhibitor (`"lig:"`).
    SmallMoleculeLigand = 2,
}

const _: () = {
    assert!(core::mem::size_of::<SiteLigandPrefix>() == 1);
    assert!(core::mem::size_of::<Option<SiteLigandPrefix>>() == 1);
};

impl SiteLigandPrefix {
    /// Canonical compact wire prefix (`"cof:"` or `"lig:"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cofactor => "cof:",
            Self::SmallMoleculeLigand => "lig:",
        }
    }

    /// Maps an optional [`crate::types::CofactorClass`] onto its canonical [`SiteLigandPrefix`].
    #[inline]
    #[must_use]
    pub const fn from_cofactor_class(class: Option<crate::types::CofactorClass>) -> Self {
        match class {
            Some(crate::types::CofactorClass::SmallMoleculeLigandOrInhibitor) => {
                Self::SmallMoleculeLigand
            }
            _ => Self::Cofactor,
        }
    }
}

/// Compact per-residue 3D/1D site annotation entry (`Copy`, zero heap allocations) stored flat in
/// [`PerResidue3dSiteTrack`] (`INV-AUDIT-STAGE-SSOT-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Residue3dSiteEntry {
    /// Hamelryck `HSE-up` burial class (`None` when residue has no 3D coordinates).
    pub burial: Option<ResidueBurialClass>,
    /// Kabsch-Sander 3-state secondary structure (`None` when residue has no 3D coordinates).
    pub dssp: Option<ResidueDsspClass>,
    /// Winning vetted `PV3DCOF2` (`<= 4.5 Å` heavy-atom) cofactor or small-molecule ligand CCD code.
    pub cofactor_ccd: Option<SmallAsciiTag>,
    /// Wire prefix (`"cof:"` vs `"lig:"`) classifying `cofactor_ccd` (`P2-8`).
    pub cofactor_prefix: SiteLigandPrefix,
    /// Winning `PV3DASM2` / multimer ASU (`min(d_Ca, d_Cb) <= 8.0 Å`) partner chain label.
    pub interface_partner: Option<SmallAsciiTag>,
    /// True per-residue minimum backbone distance $\min(d_{C_\alpha}, d_{C_\beta})$ in tenths of Å
    /// (valid when `interface_partner.is_some()`).
    pub interface_dist_tenths: u16,
    /// Conditional site flags (`ss`, `TM`, `SP`, `idr`).
    pub flags: Site1dFlags,
    /// Verified intra-chain 3D disulfide partner position (`1..=track.len()` in this track's own
    /// coordinate frame; `None` for non-disulfide residues, inter-chain disulfide cysteines, and
    /// cross-boundary partners cleared by [`PerResidue3dSiteTrack::slice_range`]; `INV-W8-3`).
    pub disulfide_partner_pos1: Option<ConstructPos1>,
}

impl Residue3dSiteEntry {
    /// Clears the 1D sequence-heuristic `IDR` flag when resolved, ordered 3D coordinates prove
    /// the residue occupies a structured globular fold (`INV-3D-IDR-AUTHORITY`).
    #[inline]
    pub fn clear_1d_idr_for_ordered_3d(&mut self) {
        self.flags.clear(Site1dFlags::IDR);
    }

    /// Returns `true` iff this residue carries modeled 3D coordinates (HSE burial or DSSP
    /// secondary structure) from any admitted primary or secondary projected 3D domain
    /// (`INV-W13-OUTSIDE-PRIMARY-3D-5`).
    #[inline]
    #[must_use]
    pub const fn has_modeled_3d_structure(&self) -> bool {
        self.burial.is_some() || self.dssp.is_some()
    }

    /// Updates the winning interface contact using deterministic tie-breaking:
    /// `(min_backbone_dist_tenths asc, partner_ascii asc)`.
    #[inline]
    pub fn update_interface_contact(&mut self, partner: SmallAsciiTag, dist_tenths: u16) {
        let replace = match self.interface_partner {
            None => true,
            Some(cur) => {
                (dist_tenths, partner.as_str()) < (self.interface_dist_tenths, cur.as_str())
            }
        };
        if replace {
            self.interface_partner = Some(partner);
            self.interface_dist_tenths = dist_tenths;
        }
    }

    /// Appends this residue's non-empty comma-separated context tokens into `out`.
    /// Returns `true` if at least one token was written.
    pub fn write_tokens(&self, out: &mut String) -> bool {
        let start_len = out.len();
        let push_sep = |buf: &mut String| {
            if buf.len() > start_len {
                buf.push(',');
            }
        };
        if let Some(burial) = self.burial {
            push_sep(out);
            out.push_str(burial.as_str());
        }
        if let Some(dssp) = self.dssp {
            push_sep(out);
            out.push_str(dssp.as_str());
        }
        if let Some(ccd) = self.cofactor_ccd {
            push_sep(out);
            out.push_str(self.cofactor_prefix.as_str());
            out.push_str(ccd.as_str());
        }
        if let Some(partner) = self.interface_partner {
            push_sep(out);
            let whole = self.interface_dist_tenths / 10;
            let frac = self.interface_dist_tenths % 10;
            let _ = write!(out, "iface:{}@{whole}.{frac}A", partner.as_str());
        }
        if self.flags.contains(Site1dFlags::DISULFIDE) {
            push_sep(out);
            out.push_str("ss");
        }
        if self.flags.contains(Site1dFlags::METAL_LIGAND) {
            push_sep(out);
            out.push_str("metal");
        }
        if self.flags.contains(Site1dFlags::ACTIVE_SITE) {
            push_sep(out);
            out.push_str("active_site");
        }
        if self.flags.contains(Site1dFlags::COVALENT_PTM_CHROMOPHORE) {
            push_sep(out);
            out.push_str("ptm:chromophore");
        }
        if self.flags.contains(Site1dFlags::TM) {
            push_sep(out);
            out.push_str("TM");
        }
        if self.flags.contains(Site1dFlags::SP) {
            push_sep(out);
            out.push_str("SP");
        }
        if self.flags.contains(Site1dFlags::IDR) {
            push_sep(out);
            out.push_str("idr");
        }
        out.len() > start_len
    }
}

/// Flat 1D per-residue 3D/1D site track (`len == parent_residues.len()`) constructed once in
/// Stage 3 from HSE/DSSP/`PV3DCOF2`/`PV3DASM2`/disulfide/Stage-1 topology arrays and passed
/// read-only into Stage 2 batch ranking (`INV-AUDIT-STAGE-SSOT-3`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PerResidue3dSiteTrack {
    pub entries: Vec<Residue3dSiteEntry>,
}

impl PerResidue3dSiteTrack {
    #[inline]
    #[must_use]
    pub fn empty(len: usize) -> Self {
        Self {
            entries: vec![Residue3dSiteEntry::default(); len],
        }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn get_1based(&self, pos1: ConstructPos1) -> Option<&Residue3dSiteEntry> {
        self.entries.get(pos1.to_0based().as_usize())
    }

    /// Returns `true` iff 0-based `pos0` carries modeled 3D backbone coordinates in any admitted
    /// primary or secondary projected 3D domain (`INV-W13-OUTSIDE-PRIMARY-3D-5`).
    #[inline]
    #[must_use]
    pub fn has_modeled_3d_at_0based(&self, pos0: usize) -> bool {
        self.entries
            .get(pos0)
            .is_some_and(Residue3dSiteEntry::has_modeled_3d_structure)
    }

    /// Slices this track to `[start0..end0]` (clamped to `self.entries.len()`), rebasing every
    /// retained intra-chain `disulfide_partner_pos1` by `-start0` and clearing cross-boundary
    /// partners falling outside `start0..end0` to `None` (`INV-W8-3`).
    #[must_use]
    pub fn slice_range(&self, start0: usize, end0: usize) -> Self {
        let len = self.entries.len();
        let s0 = start0.min(len);
        let e0 = end0.min(len).max(s0);
        let mut entries = self.entries[s0..e0].to_vec();
        for entry in &mut entries {
            if let Some(partner1) = entry.disulfide_partner_pos1 {
                let p0 = partner1.to_0based().as_usize();
                entry.disulfide_partner_pos1 = (p0 >= s0 && p0 < e0)
                    .then(|| p0 - s0 + 1)
                    .and_then(ConstructPos1::try_from_usize);
            }
        }
        Self { entries }
    }

    /// Summarizes a multi-residue deletion span `[start1..=end1]` into one representative
    /// [`Residue3dSiteEntry`] keeping the highest burial (`Core > Boundary > Surface`), dominant
    /// secondary structure at the deepest buried site, closest interface contact, highest-priority
    /// cofactor contact, and union of site flags.
    #[must_use]
    pub fn summarize_span(&self, start1: u16, end1: u16) -> Option<Residue3dSiteEntry> {
        let s0 = usize::from(start1.saturating_sub(1));
        let e0 = usize::from(end1).min(self.entries.len());
        if s0 >= e0 {
            return None;
        }
        let mut agg = Residue3dSiteEntry::default();
        for entry in &self.entries[s0..e0] {
            if entry.burial > agg.burial {
                agg.burial = entry.burial;
                if entry.dssp.is_some() {
                    agg.dssp = entry.dssp;
                }
            } else if agg.dssp.is_none() && entry.dssp.is_some() {
                agg.dssp = entry.dssp;
            }
            if agg.cofactor_ccd.is_none() && entry.cofactor_ccd.is_some() {
                agg.cofactor_ccd = entry.cofactor_ccd;
                agg.cofactor_prefix = entry.cofactor_prefix;
            }
            if let Some(partner) = entry.interface_partner {
                let replace = match agg.interface_partner {
                    None => true,
                    Some(cur) => {
                        (entry.interface_dist_tenths, partner.as_str())
                            < (agg.interface_dist_tenths, cur.as_str())
                    }
                };
                if replace {
                    agg.interface_partner = Some(partner);
                    agg.interface_dist_tenths = entry.interface_dist_tenths;
                }
            }
            agg.flags = agg.flags.union(entry.flags);
        }
        Some(agg)
    }
}

/// Construct-frame mutation event extracted by pairwise parent-vs-candidate projection for
/// bounded `RM-171` `site` context synthesis.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ConstructMutationEvent {
    Sub { pos1: ConstructPos1 },
    DelSpan { start1: u16, end1: u16 },
    InsJunction { after_pos1: u16, inserted_len: u16 },
}

impl ConstructMutationEvent {
    #[inline]
    #[must_use]
    pub const fn sort_key(self) -> (u16, u8) {
        match self {
            Self::Sub { pos1 } => (pos1.get(), 0),
            Self::DelSpan { start1, .. } => (start1, 1),
            Self::InsJunction { after_pos1, .. } => (after_pos1, 2),
        }
    }
}

/// Formats bounded `RM-171` `site: Option<String>` from construct-frame mutation events and a
/// Hard serialized UTF-8 byte ceiling on `ConstructBatchRankEntry::site` (`INV-AUDIT-STAGE-SSOT-3`
/// & `INV-BATCH-3AXIS-SITE-CTX-1`).
pub const MAX_SITE_CTX_BYTES: usize = 128;

fn decimal_digits(mut n: usize) -> usize {
    let mut digits = 1usize;
    while n >= 10 {
        n /= 10;
        digits += 1;
    }
    digits
}

fn format_single_event_chunk(
    ev: ConstructMutationEvent,
    single_sub: bool,
    token_buf: &str,
) -> String {
    if single_sub {
        return token_buf.to_owned();
    }
    let mut chunk = String::with_capacity(token_buf.len() + 16);
    match ev {
        ConstructMutationEvent::Sub { pos1 } => {
            let _ = write!(chunk, "{}:{token_buf}", pos1.get());
        }
        ConstructMutationEvent::DelSpan { start1, end1 } => {
            if start1 == end1 {
                let _ = write!(chunk, "del{start1}:{token_buf}");
            } else {
                let _ = write!(chunk, "del{start1}-{end1}:{token_buf}");
            }
        }
        ConstructMutationEvent::InsJunction {
            after_pos1,
            inserted_len,
        } => {
            let _ = write!(chunk, "ins{after_pos1}+{inserted_len}:{token_buf}");
        }
    }
    chunk
}

/// Formats a compact, strictly `<= MAX_SITE_CTX_BYTES` (`128 B`) per-variant 3D site tag string
/// from a resident [`PerResidue3dSiteTrack`] (`INV-AUDIT-STAGE-SSOT-3`):
/// - Returns `None` when `events.is_empty()` or when zero events have any 3D/1D annotation.
/// - Expands at most [`MAX_SITE_CTX_SITES`] (`4`) ascending events (`;`-separated) while strictly
///   enforcing `out.len() <= MAX_SITE_CTX_BYTES` (`128 B`), reserving exact byte budget for any
///   trailing `;+<rem>` overflow suffix.
/// - Single substitution omits redundant position prefix (`"core,E,cof:ZN"`); multi-site or indel
///   events include concise prefixes (`"94:core,E,cof:ZN;119:surf,C"`, `"del50-89:core,E"`,
///   `"ins50+3:surf,C"`).
#[must_use]
pub fn format_bounded_site_context(
    track: &PerResidue3dSiteTrack,
    events: &[ConstructMutationEvent],
) -> Option<String> {
    format_bounded_site_context_with_offset(track, events, 0)
}

/// Resolves the 0-based coordinate offset between expressed-parent `1-based` mutation events and
/// `track`, failing closed (`None`) on any frame length mismatch (`INV-AUDIT-ADT-TRUST-5`).
#[inline]
#[must_use]
pub fn site_track_offset0_aligned(
    track: &PerResidue3dSiteTrack,
    parent_raw_len: usize,
    cargo_offset0: usize,
    cargo_len: usize,
) -> Option<usize> {
    if track.entries.len() == parent_raw_len {
        Some(0)
    } else if cargo_offset0 > 0 && track.entries.len() == cargo_len {
        Some(cargo_offset0)
    } else {
        None
    }
}

/// Frame-checked wrapper over [`format_bounded_site_context`] (`INV-BATCH-3AXIS-SITE-CTX-1`,
/// `INV-AUDIT-ADT-TRUST-5`) preventing cross-frame indexing when `events` are in expressed-parent
/// coordinates (`1..=parent_raw_len`) while `track` is either expressed-length (`parent_raw_len`)
/// or cargo-length (`cargo_len` at `cargo_offset0`). Fails closed (`None`) on any other mismatch.
#[must_use]
pub(super) fn format_bounded_site_context_aligned(
    track: &PerResidue3dSiteTrack,
    events: &[ConstructMutationEvent],
    parent_raw_len: usize,
    cargo_offset0: usize,
    cargo_len: usize,
) -> Option<String> {
    let offset0 = site_track_offset0_aligned(track, parent_raw_len, cargo_offset0, cargo_len)?;
    format_bounded_site_context_with_offset(track, events, offset0)
}

/// Returns `true` iff any event in `events` touches a site carrying `flag` in `track`.
/// Interior insertions (`after_pos1 >= 1`) propagate `ACTIVE_SITE` and `METAL_LIGAND` from their
/// immediately flanking residues `{after_pos1, after_pos1 + 1}`, while `DISULFIDE` remains strictly
/// `Sub | DelSpan`. Fails closed (`false`) on any frame length mismatch.
#[must_use]
pub(super) fn events_hit_site_flag_aligned(
    track: &PerResidue3dSiteTrack,
    events: &[ConstructMutationEvent],
    parent_raw_len: usize,
    cargo_offset0: usize,
    cargo_len: usize,
    flag: Site1dFlags,
) -> bool {
    let Some(offset0) = site_track_offset0_aligned(track, parent_raw_len, cargo_offset0, cargo_len)
    else {
        return false;
    };
    events
        .iter()
        .any(|&ev| event_hits_site_flag_with_offset(track, ev, offset0, flag))
}

/// Returns `true` iff `ev` touches a site carrying `flag` in `track` at pre-validated `offset0`.
#[inline]
#[must_use]
pub(super) fn event_hits_site_flag_with_offset(
    track: &PerResidue3dSiteTrack,
    ev: ConstructMutationEvent,
    offset0: usize,
    flag: Site1dFlags,
) -> bool {
    match ev {
        ConstructMutationEvent::Sub { .. } | ConstructMutationEvent::DelSpan { .. } => {
            lookup_event_site_entry(track, ev, offset0)
                .is_some_and(|entry| entry.flags.contains(flag))
        }
        ConstructMutationEvent::InsJunction { after_pos1, .. } => {
            if after_pos1 == 0
                || !matches!(flag, Site1dFlags::ACTIVE_SITE | Site1dFlags::METAL_LIGAND)
            {
                return false;
            }
            let Ok(off) = u16::try_from(offset0) else {
                return false;
            };
            let left_hit = after_pos1
                .checked_sub(off)
                .and_then(ConstructPos1::new)
                .and_then(|p| track.get_1based(p))
                .is_some_and(|entry| entry.flags.contains(flag));
            let right_hit = after_pos1
                .checked_add(1)
                .and_then(|p| p.checked_sub(off))
                .and_then(ConstructPos1::new)
                .and_then(|p| track.get_1based(p))
                .is_some_and(|entry| entry.flags.contains(flag));
            left_hit || right_hit
        }
    }
}

/// Counts the exact number of distinct **intra-chain** 3D disulfide bonds broken by `events`
/// (scanning every residue in both `Sub` and `DelSpan`, deduplicating canonical unordered bond
/// pairs `(min(t_pos1, partner), max(t_pos1, partner))` in `track`'s coordinate frame;
/// `INV-W8-3`). Inter-chain disulfide cysteines and cross-boundary sliced cysteines carry
/// `disulfide_partner_pos1 == None` and contribute `0`.
#[must_use]
pub fn count_distinct_broken_intrachain_disulfides_aligned(
    track: &PerResidue3dSiteTrack,
    events: &[ConstructMutationEvent],
    parent_raw_len: usize,
    cargo_offset0: usize,
    cargo_len: usize,
) -> u16 {
    let Some(offset0) = site_track_offset0_aligned(track, parent_raw_len, cargo_offset0, cargo_len)
    else {
        return 0;
    };
    let Ok(off) = u16::try_from(offset0) else {
        return 0;
    };
    let mut broken_bonds: Vec<(u16, u16)> = Vec::new();
    let mut record_pos = |pos1: u16| {
        let Some(local1) = pos1.checked_sub(off).and_then(ConstructPos1::new) else {
            return;
        };
        if let Some(entry) = track.get_1based(local1)
            && let Some(partner1) = entry.disulfide_partner_pos1
        {
            let a = local1.get();
            let b = partner1.get();
            broken_bonds.push((a.min(b), a.max(b)));
        }
    };
    for &ev in events {
        match ev {
            ConstructMutationEvent::Sub { pos1 } => record_pos(pos1.get()),
            ConstructMutationEvent::DelSpan { start1, end1 } => {
                for p in start1..=end1 {
                    record_pos(p);
                }
            }
            ConstructMutationEvent::InsJunction { .. } => {}
        }
    }
    broken_bonds.sort_unstable();
    broken_bonds.dedup();
    u16::try_from(broken_bonds.len()).unwrap_or(u16::MAX)
}

/// Canonical GFP-family (`PF01353`) chromophore cyclization triad predicate (`[STG]YG`,
/// Tsien 1998 *Annu. Rev. Biochem.* 67:509–544; `INV-W11B-GFP-TRIAD-GUARD-4`).
///
/// Substitutions within the cyclizing consensus (e.g., `S65T` `SYG -> TYG` in eGFP, `S65G`
/// `SYG -> GYG`) preserve chromophore cyclization, whereas mutations breaking `[STG]YG`
/// (e.g., `Y66A`, `G67A`, `S65A`, `S65P`) disrupt p-HBI chromophore maturation.
#[inline]
#[must_use]
pub const fn is_gfp_chromophore_triplet(r0: Residue, r1: Residue, r2: Residue) -> bool {
    matches!(r0, Residue::S | Residue::T | Residue::G)
        && matches!(r1, Residue::Y)
        && matches!(r2, Residue::G)
}

/// Frame-explicit evaluation mode for `Site1dFlags::COVALENT_PTM_CHROMOPHORE` triad preservation
/// vs. disruption (`INV-W11B-GFP-TRIAD-GUARD-4`).
///
/// Eliminates coordinate-frame split-brain between batch (`site_track` in parent frame) and
/// single-construct `parent + sequence` (`site_track` in expressed construct frame) callers.
#[derive(Copy, Clone, Debug)]
pub enum ChromophoreTriadCheckMode<'a> {
    /// Legacy flag-only check (used only when residue sequences are unavailable in isolated tests).
    FlagOnly,
    /// Batch parent-frame mode (`site_track` and `events` are in parent/reference coordinates):
    /// reconstructs post-substitution triplets by applying `cargo_subs` (`(cargo_pos0, alt_aa_u8)`)
    /// onto `parent_cargo_residues` at `cargo_offset0`, immune to upstream indels (`del5:S65T`).
    BatchParentTrack {
        parent_cargo_residues: &'a [Residue],
        cargo_offset0: usize,
        cargo_subs: &'a [(usize, u8)],
    },
    /// Single-construct expressed-frame mode (`site_track` and `events` are in expressed construct
    /// coordinates): reads the final construct triplet directly from `expressed_residues[t0..=t0+2]`.
    ExpressedConstructTrack { expressed_residues: &'a [Residue] },
}

/// Returns `true` iff `ev` touches or disrupts a flagged `COVALENT_PTM_CHROMOPHORE` 3-residue
/// triad `[t0, t0+1, t0+2]` (in `track` 0-based coordinates) under `mode`.
///
/// - Overlapping `DelSpan` (`start1..=end1` overlapping `t0+1..=t0+3`) always disrupts the triad.
/// - Strictly internal `InsJunction` (`after_pos1 == t0+1 || after_pos1 == t0+2`) always disrupts
///   the triad, whereas flanking insertions immediately before `t0+1` or after `t0+3` do NOT.
/// - Substitutions hitting `t0+1..=t0+3` disrupt the triad strictly when the resulting triplet
///   fails [`is_gfp_chromophore_triplet`].
#[must_use]
fn triad_is_disrupted_by_events(
    t0: usize,
    events: &[ConstructMutationEvent],
    off: usize,
    mode: ChromophoreTriadCheckMode<'_>,
) -> bool {
    let Ok(triad_s1) = u16::try_from(t0.saturating_add(1)) else {
        return false;
    };
    let Some(triad_e1) = triad_s1.checked_add(2) else {
        return false;
    };
    let Ok(off_u16) = u16::try_from(off) else {
        return false;
    };
    let mut sub_hits_triad = false;
    for &ev in events {
        match ev {
            ConstructMutationEvent::Sub { pos1 } => {
                if let Some(local1) = pos1.get().checked_sub(off_u16)
                    && local1 >= triad_s1
                    && local1 <= triad_e1
                {
                    sub_hits_triad = true;
                }
            }
            ConstructMutationEvent::DelSpan { start1, end1 } => {
                let s_loc = start1.saturating_sub(off_u16);
                let e_loc = end1.saturating_sub(off_u16);
                if end1 >= off_u16.saturating_add(triad_s1)
                    && s_loc <= triad_e1
                    && e_loc >= triad_s1
                {
                    return true;
                }
            }
            ConstructMutationEvent::InsJunction { after_pos1, .. } => {
                if let Some(local_after) = after_pos1.checked_sub(off_u16)
                    && (local_after == triad_s1 || local_after == triad_s1.saturating_add(1))
                {
                    return true;
                }
            }
        }
    }
    if !sub_hits_triad {
        return false;
    }
    match mode {
        ChromophoreTriadCheckMode::FlagOnly => true,
        ChromophoreTriadCheckMode::ExpressedConstructTrack { expressed_residues } => {
            if t0.saturating_add(2) >= expressed_residues.len() {
                return true;
            }
            !is_gfp_chromophore_triplet(
                expressed_residues[t0],
                expressed_residues[t0 + 1],
                expressed_residues[t0 + 2],
            )
        }
        ChromophoreTriadCheckMode::BatchParentTrack {
            parent_cargo_residues,
            cargo_offset0,
            cargo_subs,
        } => {
            // Convert track-frame 0-based `t0` into parent-cargo 0-based coordinate:
            // track coordinate `t0` corresponds to expressed coordinate `t0 + off`, so cargo
            // coordinate is `(t0 + off) - cargo_offset0`.
            let expr0 = t0.saturating_add(off);
            let Some(c0) = expr0.checked_sub(cargo_offset0) else {
                return true;
            };
            if c0.saturating_add(2) >= parent_cargo_residues.len() {
                return true;
            }
            let mut triplet = [
                parent_cargo_residues[c0],
                parent_cargo_residues[c0 + 1],
                parent_cargo_residues[c0 + 2],
            ];
            for &(sub_c0, alt_u8) in cargo_subs {
                if sub_c0 >= c0
                    && sub_c0 <= c0 + 2
                    && let Some(alt_res) = Residue::from_u8(alt_u8)
                {
                    triplet[sub_c0 - c0] = alt_res;
                }
            }
            !is_gfp_chromophore_triplet(triplet[0], triplet[1], triplet[2])
        }
    }
}

/// Calls `f(t0)` for every maximal contiguous 3-residue `COVALENT_PTM_CHROMOPHORE` run
/// `[t0, t0+1, t0+2]` in `track`.
fn for_each_chromophore_triad(track: &PerResidue3dSiteTrack, mut f: impl FnMut(usize)) {
    let entries = &track.entries;
    let mut i = 0usize;
    while i < entries.len() {
        if !entries[i]
            .flags
            .contains(Site1dFlags::COVALENT_PTM_CHROMOPHORE)
        {
            i += 1;
            continue;
        }
        let start = i;
        while i < entries.len()
            && entries[i]
                .flags
                .contains(Site1dFlags::COVALENT_PTM_CHROMOPHORE)
        {
            i += 1;
        }
        if i - start == 3 {
            f(start);
        }
    }
}

/// Returns `true` iff `ev` lies strictly inside `[t0..=t0+2]` (1-based `t0+1..=t0+3`) of a
/// disrupted chromophore triad.
#[inline]
fn event_inside_triad(ev: ConstructMutationEvent, off: usize, t0: usize) -> bool {
    let Ok(triad_s1) = u16::try_from(t0.saturating_add(1)) else {
        return false;
    };
    let Some(triad_e1) = triad_s1.checked_add(2) else {
        return false;
    };
    let Ok(off_u16) = u16::try_from(off) else {
        return false;
    };
    match ev {
        ConstructMutationEvent::Sub { pos1 } => pos1
            .get()
            .checked_sub(off_u16)
            .is_some_and(|loc| loc >= triad_s1 && loc <= triad_e1),
        ConstructMutationEvent::DelSpan { start1, end1 } => {
            start1
                .checked_sub(off_u16)
                .is_some_and(|s| s >= triad_s1 && s <= triad_e1)
                && end1
                    .checked_sub(off_u16)
                    .is_some_and(|e| e >= triad_s1 && e <= triad_e1)
        }
        ConstructMutationEvent::InsJunction { after_pos1, .. } => after_pos1
            .checked_sub(off_u16)
            .is_some_and(|a| a == triad_s1 || a == triad_s1.saturating_add(1)),
    }
}

impl PerResidue3dSiteTrack {
    /// Evaluates structural effect-class guards (`DISULFIDE`, `METAL_LIGAND`,
    /// `COVALENT_PTM_CHROMOPHORE`, `ACTIVE_SITE`) for `events` strictly in the coordinate frame of
    /// `self`, applying biochemical `[STG]YG` chromophore triad preservation vs. disruption under
    /// `triad_mode` (`A6`, `INV-W11B-GFP-TRIAD-GUARD-4`). Fails closed (`EMPTY`) on frame mismatch.
    #[must_use]
    pub fn extract_structural_guards_for_events_with_mode(
        &self,
        events: &[ConstructMutationEvent],
        raw_len: usize,
        cargo_offset0: usize,
        cargo_len: usize,
        triad_mode: ChromophoreTriadCheckMode<'_>,
    ) -> super::types::EffectClassStructuralGuards {
        let mut guards = super::types::EffectClassStructuralGuards::EMPTY;
        if events.is_empty() || self.entries.is_empty() {
            return guards;
        }
        let Some(off) = site_track_offset0_aligned(self, raw_len, cargo_offset0, cargo_len) else {
            return guards;
        };
        if events
            .iter()
            .any(|&ev| event_hits_site_flag_with_offset(self, ev, off, Site1dFlags::DISULFIDE))
        {
            guards = guards.with_disulfide_break();
        }
        if events
            .iter()
            .any(|&ev| event_hits_site_flag_with_offset(self, ev, off, Site1dFlags::METAL_LIGAND))
        {
            guards = guards.with_metal_ligand();
        }
        let mut chromophore_disrupted = false;
        match triad_mode {
            ChromophoreTriadCheckMode::FlagOnly => {
                chromophore_disrupted = events.iter().any(|&ev| {
                    event_hits_site_flag_with_offset(
                        self,
                        ev,
                        off,
                        Site1dFlags::COVALENT_PTM_CHROMOPHORE,
                    )
                });
            }
            ChromophoreTriadCheckMode::BatchParentTrack { .. }
            | ChromophoreTriadCheckMode::ExpressedConstructTrack { .. } => {
                for_each_chromophore_triad(self, |t0| {
                    if !chromophore_disrupted
                        && triad_is_disrupted_by_events(t0, events, off, triad_mode)
                    {
                        chromophore_disrupted = true;
                    }
                });
            }
        }
        if chromophore_disrupted {
            guards = guards.with_covalent_ptm_gap();
        }
        if events
            .iter()
            .any(|&ev| event_hits_site_flag_with_offset(self, ev, off, Site1dFlags::ACTIVE_SITE))
        {
            guards = guards.with_active_site();
        }
        guards
    }

    /// Evaluates structural effect-class guards (`DISULFIDE`, `METAL_LIGAND`,
    /// `COVALENT_PTM_CHROMOPHORE`, `ACTIVE_SITE`) for `events` using flag-only chromophore mode.
    #[must_use]
    pub fn extract_structural_guards_for_events(
        &self,
        events: &[ConstructMutationEvent],
        raw_len: usize,
        cargo_offset0: usize,
        cargo_len: usize,
    ) -> super::types::EffectClassStructuralGuards {
        self.extract_structural_guards_for_events_with_mode(
            events,
            raw_len,
            cargo_offset0,
            cargo_len,
            ChromophoreTriadCheckMode::FlagOnly,
        )
    }

    /// Returns `true` iff `events` is non-empty AND **every** event lies strictly inside a
    /// disrupted `COVALENT_PTM_CHROMOPHORE` triad under `triad_mode` (`INV-W11B-GFP-TRIAD-GUARD-4`).
    #[must_use]
    pub fn all_events_hit_disrupted_chromophore_triad_aligned(
        &self,
        events: &[ConstructMutationEvent],
        raw_len: usize,
        cargo_offset0: usize,
        cargo_len: usize,
        triad_mode: ChromophoreTriadCheckMode<'_>,
    ) -> bool {
        if events.is_empty() || self.entries.is_empty() {
            return false;
        }
        let Some(off) = site_track_offset0_aligned(self, raw_len, cargo_offset0, cargo_len) else {
            return false;
        };
        let mut disrupted_triads: Vec<usize> = Vec::new();
        for_each_chromophore_triad(self, |t0| {
            if triad_is_disrupted_by_events(t0, events, off, triad_mode) {
                disrupted_triads.push(t0);
            }
        });
        if disrupted_triads.is_empty() {
            return false;
        }
        events.iter().all(|&ev| {
            disrupted_triads
                .iter()
                .any(|&t0| event_inside_triad(ev, off, t0))
        })
    }

    /// Returns `true` iff `events` is non-empty AND **every** event hits `flag` in `self`'s
    /// coordinate frame (`A6`, used to clear unmodeled `struct3d_delta_e` strictly when every
    /// aligned-core mutated site resides inside a covalent PTM chromophore backbone gap).
    #[must_use]
    pub fn all_events_hit_site_flag_aligned(
        &self,
        events: &[ConstructMutationEvent],
        raw_len: usize,
        cargo_offset0: usize,
        cargo_len: usize,
        flag: Site1dFlags,
    ) -> bool {
        if events.is_empty() || self.entries.is_empty() {
            return false;
        }
        let Some(off) = site_track_offset0_aligned(self, raw_len, cargo_offset0, cargo_len) else {
            return false;
        };
        events
            .iter()
            .all(|&ev| event_hits_site_flag_with_offset(self, ev, off, flag))
    }
}

/// Returns `true` iff any substitution or deletion in `events` mutates away or deletes a verified
/// 3D disulfide-bonded cysteine (`Site1dFlags::DISULFIDE`) in `track`
/// (`INV-TRUST-DISULFIDE-LOCK-1`). Insertions adjacent to a disulfide cysteine do not break it.
/// Fails closed (`false`) on any frame length mismatch.
#[must_use]
pub(super) fn events_break_3d_disulfide_aligned(
    track: &PerResidue3dSiteTrack,
    events: &[ConstructMutationEvent],
    parent_raw_len: usize,
    cargo_offset0: usize,
    cargo_len: usize,
) -> bool {
    events_hit_site_flag_aligned(
        track,
        events,
        parent_raw_len,
        cargo_offset0,
        cargo_len,
        Site1dFlags::DISULFIDE,
    )
}

fn lookup_event_site_entry(
    track: &PerResidue3dSiteTrack,
    ev: ConstructMutationEvent,
    track_pos_offset0: usize,
) -> Option<Residue3dSiteEntry> {
    let off = u16::try_from(track_pos_offset0).ok()?;
    match ev {
        ConstructMutationEvent::Sub { pos1 } => {
            let shifted = pos1.get().checked_sub(off).and_then(ConstructPos1::new)?;
            track.get_1based(shifted).copied()
        }
        ConstructMutationEvent::DelSpan { start1, end1 } => {
            if off == 0 {
                track.summarize_span(start1, end1)
            } else {
                let s = start1.max(off.saturating_add(1));
                if end1 < s {
                    return None;
                }
                track.summarize_span(s - off, end1 - off)
            }
        }
        ConstructMutationEvent::InsJunction { after_pos1, .. } => {
            if off == 0 {
                let anchor = after_pos1.max(1);
                ConstructPos1::new(anchor).and_then(|p| track.get_1based(p).copied())
            } else {
                let shifted = after_pos1.checked_sub(off).and_then(ConstructPos1::new)?;
                track.get_1based(shifted).copied()
            }
        }
    }
}

fn format_bounded_site_context_with_offset(
    track: &PerResidue3dSiteTrack,
    events: &[ConstructMutationEvent],
    track_pos_offset0: usize,
) -> Option<String> {
    if events.is_empty() || track.entries.is_empty() {
        return None;
    }
    let mut ordered = events.to_vec();
    ordered.sort_by_key(|e| e.sort_key());

    let single_sub = ordered.len() == 1 && matches!(ordered[0], ConstructMutationEvent::Sub { .. });
    let mut candidate_chunks: Vec<String> = Vec::with_capacity(MAX_SITE_CTX_SITES);
    let mut total_annotated = 0usize;
    let mut token_buf = String::new();

    for &ev in &ordered {
        token_buf.clear();
        let Some(entry) = lookup_event_site_entry(track, ev, track_pos_offset0) else {
            continue;
        };
        if !entry.write_tokens(&mut token_buf) {
            continue;
        }
        total_annotated += 1;
        if candidate_chunks.len() < MAX_SITE_CTX_SITES {
            candidate_chunks.push(format_single_event_chunk(ev, single_sub, &token_buf));
        }
    }

    if total_annotated == 0 {
        return None;
    }

    let mut out = String::with_capacity(MAX_SITE_CTX_BYTES);
    let mut emitted = 0usize;
    for (idx, chunk) in candidate_chunks.iter().enumerate() {
        let rem_after = total_annotated - (idx + 1);
        let suffix_len = if rem_after > 0 {
            2 + decimal_digits(rem_after)
        } else {
            0
        };
        let sep_len = usize::from(emitted > 0);
        if out.len() + sep_len + chunk.len() + suffix_len <= MAX_SITE_CTX_BYTES {
            if emitted > 0 {
                out.push(';');
            }
            out.push_str(chunk);
            emitted += 1;
        } else if emitted == 0 {
            // Single extreme chunk exceeds budget: truncate cleanly at an ASCII/UTF-8 boundary
            // while preserving room for any `;+<rem>` suffix.
            let max_first = MAX_SITE_CTX_BYTES.saturating_sub(suffix_len);
            let mut end = max_first.min(chunk.len());
            while end > 0 && !chunk.is_char_boundary(end) {
                end -= 1;
            }
            out.push_str(&chunk[..end]);
            emitted = 1;
            break;
        } else {
            break;
        }
    }

    if total_annotated > emitted {
        let _ = write!(out, ";+{}", total_annotated - emitted);
    }
    debug_assert!(out.len() <= MAX_SITE_CTX_BYTES);
    Some(out)
}
