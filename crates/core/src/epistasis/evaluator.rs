//! Hoisted Cluster Epistasis Evaluation, Construct Batch Ranking, and Windowed In-Silico DMS.

use super::batch_frame::{
    CandFrameSlices, ParentConstructFrame, analyze_parent_anchored_construct_diff,
};
use super::contacts_csr::{EpistasisGatingMode, HoistedColumn3dContacts};
use super::gemme::{
    GemmeDistanceScope, GemmeEpistasisResult, compute_gemme_epistasis_from_bitmasks,
    compute_gemme_epistasis_from_flat_msa_with_scope,
};
use super::indel_3d::{
    DeletionScoreRequest, Indel3dContext, InsertionScoreRequest,
    score_deletion_run_boltzmann_with_3d, score_insertion_run_boltzmann_with_3d,
};
use super::indel_hmm::{
    ColumnIndelProfile, ColumnInsertionCounts, IndelDefectKind, IndelRunSpan, ProjectedIndelDefect,
    construct_pos1_from_offset, extract_projected_columns_and_insertions,
    fill_projected_columns_and_insertions_from_pairs, hoist_column_indel_profiles,
    normalize_column_insertion_counts, score_deletion_run,
};
use super::mpnn_ensemble::{
    BatchMpnnContext, CompartmentRedoxRegime, MpnnRelativeDdg, MsaFusionContext,
    OXIDIZING_DMS_REDOX_CYS_NOTE, SiteFusionBaseline, SiteFusionReliability, adaptive_mpnn_weight,
    mpnn_relative_ddg, mpnn_relative_ddg_from_baseline, mpnn_row_ref_baseline,
};
use super::msa_mi::{
    SampledRowBitmask, column_pair_damped_mi_bits_prehoisted,
    compute_apc_marginals_and_weighted_coupled_pairs_from_bitmasks,
    compute_damped_mi_matrix_from_bitmasks, pairwise_epistatic_log2_bits,
};
use super::parsers::{format_top_defect, parse_labeled_construct_sequence_tolerant_into};
use super::potts::{
    MAX_POTTS_ACTIVE_COLS, PottsColumnScope, PottsDirectCouplingModel, PottsDirectCouplingPair,
    PottsSolveOutcome, PottsSolverBackend, PottsSolverConfig, PottsSolverRegime,
    solve_potts_from_bitmasks, solve_potts_from_flat_msa,
};
use super::site_context::{
    BatchEvalResult, BatchLeaderboardMeta, BatchMpnn3dStatus, BatchMultiMutantMode,
    BatchOutlierKind, BatchVariantStatus, PerResidue3dSiteTrack, events_break_3d_disulfide_aligned,
    format_bounded_site_context_aligned,
};
use super::{
    DEFAULT_DMS_TOP_K, EPISTASIS_MARGINAL_SUPPORT_KAPPA, EPISTASIS_PMI_CONTINUITY_TAU,
    EpistaticFitnessModel, FitnessSource, MAX_CONSTRUCT_BATCH_SIZE, MAX_CONSTRUCT_MUTATED_SITES,
    MAX_DMS_WINDOW_COLS, MAX_EPISTASIS_SAMPLED_ROWS, MIN_BATCH_CLADE_HOMOLOGY_PCT,
    MIN_BATCH_PARENT_CLADE_BRIDGE_PCT, MIN_BATCH_PARENT_IDENTITY_PCT, MIN_EPISTASIS_PAIRWISE_NEFF,
    NON_GAP_BITMASK_SLOT, canonical_aa_index,
};
use crate::search::align_dp::{
    AlignerScratch, ParentGotohCheckpointCache, align_query_to_centroid_pairs_into,
};
use crate::types::{
    CentroidCol, CentroidCol0, CentroidCol1, CentroidColSpan1, ClusterId, Construct, ConstructPos1,
    ConstructSpan1, FrameProjection, PreGotohProjectionKind, Residue,
    classify_pre_gotoh_projection,
};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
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
enum DeletionFrameScope {
    /// Charge full Durbin affine deletion log-odds on every unaligned centroid column.
    Global,
    /// Zero terminal deletion runs strictly outside the construct's own `[first..=last]` aligned
    /// span when `aligned_positions >= GLOCAL_MIN_DOMAIN_LEN`.
    SelfGlocal,
    /// Zero terminal deletion runs strictly outside a fixed reference envelope `(ref_first, ref_last)`
    /// (for audit-driven batch ranking against a known primary construct).
    FixedReferenceEnvelope(usize, usize),
}

/// Closed 4-state zero-shot mutational effect classification (`1 byte`, non-zero niche,
/// `AUDIT-KI-14`, `INV-KI14-4STATE-EFFECT-CLASS-2`).
///
/// Ordered from most severe to most favorable (`Destabilizing3d < EvolutionarilyIntolerant <
/// NearlyNeutral < Beneficial`) so `.min()` preserves the worst deleterious classification.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MutationalEffectClass {
    /// $\Delta E < -1.0$ AND 3D `ProteinMPNN` confirms thermodynamic fold destabilization
    /// (`mpnn_3d_delta_e < -1.0`, or pure `Mpnn3dOnly` mode with $\Delta E < -1.0$).
    #[serde(rename = "destabilizing_3d")]
    Destabilizing3d = 1,
    /// $\Delta E < -1.0$ driven by evolutionary conservation / MSA constraint without confirmed 3D
    /// fold unfolding (`MsaOnly`, or `mpnn_3d_delta_e >= -1.0` / `None`, e.g., catalytic/DNA-contact
    /// residues, gain-of-function mutants, or unmodeled IDR sites).
    EvolutionarilyIntolerant = 2,
    /// $-1.0 \le \Delta E \le +0.5$: tolerated / nearly neutral polymorphism.
    NearlyNeutral = 3,
    /// $\Delta E > +0.5$: reversion toward clade consensus / predicted beneficial.
    Beneficial = 4,
}

const _: () = assert!(core::mem::size_of::<MutationalEffectClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MutationalEffectClass>>() == 1);

impl MutationalEffectClass {
    /// Classifies a deleterious variant as [`Self::Destabilizing3d`] when 3D `ProteinMPNN`
    /// confirms thermodynamic fold destabilization (`mpnn_3d_delta_e < -1.0` or pure `Mpnn3dOnly`),
    /// otherwise [`Self::EvolutionarilyIntolerant`] (`INV-KI14-4STATE-EFFECT-CLASS-2`).
    #[inline]
    #[must_use]
    pub fn deleterious_for_mpnn(mpnn_3d_delta_e: Option<f32>, is_mpnn_3d_only: bool) -> Self {
        if is_mpnn_3d_only || mpnn_3d_delta_e.is_some_and(|m| m < -1.0) {
            Self::Destabilizing3d
        } else {
            Self::EvolutionarilyIntolerant
        }
    }

    /// Classifies `delta_e` into the 4-state taxonomy using 3D `ProteinMPNN` confirmation context
    /// (`INV-KI14-4STATE-EFFECT-CLASS-2`). Non-finite `delta_e` fails closed to [`Self::NearlyNeutral`];
    /// non-finite `mpnn_3d_delta_e` fails closed to [`Self::EvolutionarilyIntolerant`].
    #[inline]
    #[must_use]
    pub fn from_delta_e_and_mpnn(
        delta_e: f32,
        mpnn_3d_delta_e: Option<f32>,
        is_mpnn_3d_only: bool,
    ) -> Self {
        if delta_e < -1.0 {
            Self::deleterious_for_mpnn(mpnn_3d_delta_e, is_mpnn_3d_only)
        } else if delta_e > 0.5 {
            Self::Beneficial
        } else {
            Self::NearlyNeutral
        }
    }

    /// Returns `true` iff this class is deleterious (`Destabilizing3d` or `EvolutionarilyIntolerant`).
    #[inline]
    #[must_use]
    pub const fn is_deleterious(self) -> bool {
        matches!(self, Self::Destabilizing3d | Self::EvolutionarilyIntolerant)
    }

    /// Returns the canonical lowercase `snake_case` wire string.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Destabilizing3d => "destabilizing_3d",
            Self::EvolutionarilyIntolerant => "evolutionarily_intolerant",
            Self::NearlyNeutral => "nearly_neutral",
            Self::Beneficial => "beneficial",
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
    pub delta_e_total: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect_class: Option<MutationalEffectClass>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_accession: Option<String>,
    #[serde(default)]
    pub reference_pct_id: f32,
    /// Raw additive Dutton (2024) `ProteinMPNN` 3D single-mutant log-odds in nats; `None` when MPNN did not run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mpnn_3d_delta_e: Option<f32>,
    /// Scoring modality provenance (`msa_only` | `mpnn_3d_only` | `msa_plus_mpnn_3d`).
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
            delta_e_total: 0.0,
            effect_class: None,
            reference_accession: None,
            reference_pct_id: 0.0,
            mpnn_3d_delta_e: None,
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

/// Policy controlling Durbin et al. (1998) deletion run scoring in batch construct ranking
/// (`RW-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BatchDeletionPolicy {
    /// Optional parent folded-core centroid column interval `(core_first_col, core_last_col)`
    /// (`0-based` inclusive). Terminal deletion runs strictly outside this interval are attenuated
    /// via [`attenuate_terminal_idr_deletion`]; internal deletions and core-overlapping terminal
    /// deletions pay 100% unattenuated Durbin HMM log-odds penalty.
    pub parent_folded_core_cols: Option<(usize, usize)>,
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
/// within `env_bounds = (env_lo, env_hi)` under `policy` (`RW-3`).
#[must_use]
pub fn score_batch_deletion_run_with_policy(
    profiles: &[ColumnIndelProfile],
    scored_start: usize,
    scored_end: usize,
    env_bounds: (usize, usize),
    policy: BatchDeletionPolicy,
) -> f32 {
    let raw = score_deletion_run(profiles, scored_start, scored_end);
    let Some((core_lo, core_hi)) = policy.parent_folded_core_cols else {
        return raw;
    };
    let (env_lo, env_hi) = env_bounds;
    let is_outside_n = scored_start == env_lo && scored_end < core_lo;
    let is_outside_c = scored_end == env_hi && scored_start > core_hi;
    if is_outside_n || is_outside_c {
        attenuate_terminal_idr_deletion(raw)
    } else {
        raw
    }
}

/// Cohesive domain options for [`HoistedClusterEpistasisTable::evaluate_construct_batch_with_options`]
/// (`INV-W3A-3`, `INV-MPNN-WAVE2-ENSEMBLE-MATH-4`, `INV-INDEL-3D-PHYSICS-1`, `RW-3`, `RM-171`).
#[derive(Copy, Clone, Debug, Default)]
pub struct BatchEvalOptions<'a> {
    pub parent_policy: BatchParentPolicy<'a>,
    pub reference_envelope: Option<(usize, usize)>,
    pub mpnn_context: Option<BatchMpnnContext<'a>>,
    pub indel_3d_context: Option<Indel3dContext<'a>>,
    pub parent_folded_core_cols: Option<(usize, usize)>,
    pub site_track: Option<&'a PerResidue3dSiteTrack>,
    /// Optional expressed parent sequence used strictly for `RM-136` `delta_mass_da` when the
    /// scoring parent in `parent_policy` is a cleaved cargo or cropped core.
    pub expressed_parent_residues: Option<&'a [Residue]>,
    pub invalid_entry_indices: &'a [usize],
}

use crate::wire::serde_skip::is_false;

/// Ranked candidate construct entry in a hoisted batch leaderboard (`RM-43`, `INV-W3A-3`, `RM-171`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructBatchRankEntry {
    pub rank: u16,
    pub construct_idx: u16,
    pub construct_label: String,
    pub status: BatchVariantStatus,
    pub mutated_sites: u16,
    /// Authoritative scalar score used for ranking and `effect_class` (`None` iff `status != Scored`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composite_score: Option<f32>,
    /// Pure unblended independent MSA $\Delta E$ in bits (`None` under `Mpnn3dOnly`, non-`Scored`, or `M > 0 && S_MSA == ∅`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_delta_e: Option<f32>,
    /// Pure unblended additive sum of per-site GEMME global-epistasis $\Delta E$ terms in bits
    /// (does NOT include cross-site pairwise `A:B` coupling $J_{ij}$ when
    /// `batch_leaderboard_meta.multi_mutant_mode == "additive_single_site"`; `None` under
    /// `Mpnn3dOnly`, non-`Scored`, or `M > 0 && S_MSA == ∅`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epistatic_penalty: Option<f32>,
    /// Pure unblended additive Dutton (2024) `ProteinMPNN` 3D $\Delta\Delta G$ in nats (`None` under `MsaOnly`, non-`Scored`, non-finite MPNN, or `M > 0 && S_3D == ∅`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mpnn_3d_delta_e: Option<f32>,
    pub ultraconserved_violations: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect_class: Option<MutationalEffectClass>,
    /// Mutated `1-based` construct positions covered by neither MSA nor reliable 3D (`omitted` when empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unscored_positions: Vec<ConstructPos1>,
    /// Construct-frame worst single-site or indel defect (`None` for `Outlier` / `UnscoredOutsideCoverage`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_defect: Option<String>,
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
    /// Non-scoring 3D `ProteinMPNN` coverage flag when active 3D scoring encountered an unmodeled
    /// backbone gap (e.g., `HETATM` chromophore or missing loop) on any mutated site
    /// (`INV-TRUST-BATCH-UNMODELED-3D-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mpnn_3d_status: Option<BatchMpnn3dStatus>,
    /// Sorted `1-based` construct positions of mutated sites lacking a modeled 3D atom when
    /// `ProteinMPNN` 3D scoring is active (`omitted` when empty, `INV-TRUST-BATCH-UNMODELED-3D-1`).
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
    /// `1-based` cluster centroid column (`1..=M`); `None` in orphan `Mpnn3dOnly` or 3D-only overhang sites.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub centroid_col: Option<CentroidCol1>,
    /// `1-based` construct residue position (`1..=L_construct`), `Some` iff `coordinate_frame == Construct`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub construct_pos: Option<ConstructPos1>,
    pub wt_aa: char,
    pub mut_aa: char,
    pub mutation_code: String,
    pub composite_score: f32,
    /// Pure unblended independent MSA $\Delta E$ in bits (`None` on 3D-only overhangs and `Mpnn3dOnly`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_delta_e: Option<f32>,
    /// Pure unblended epistatic MSA $\Delta E$ in bits (`None` on 3D-only overhangs and `Mpnn3dOnly`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epistatic_penalty: Option<f32>,
    /// Pure unblended raw `ProteinMPNN` $\Delta\Delta G$ in nats when 3D is active and modeled at this site.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mpnn_3d_delta_e: Option<f32>,
    pub ultraconserved: bool,
    /// `true` iff this substitution introduces an unpaired `Cys` (`wt_aa != 'C' && mut_aa == 'C'`)
    /// inside an oxidizing / disulfide-bonded compartment (`INV-T1-8`).
    #[serde(default, skip_serializing_if = "core::ops::Not::not")]
    pub redox_cys_warning: bool,
}

/// Ranked epistatically coupled double-mutant entry in a windowed in-silico DMS scan (`RM-43`, `INV-DMS-FRAME-PARITY-1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DmsDoubleMutantEntry {
    pub rank: u16,
    /// `1-based` cluster centroid column `i` (`1..=M`).
    pub centroid_col_i: CentroidCol1,
    /// `1-based` construct position `i` (`1..=L_construct`), `Some` iff `coordinate_frame == Construct`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub construct_pos_i: Option<ConstructPos1>,
    pub wt_i: char,
    pub mut_i: char,
    /// `1-based` cluster centroid column `j` (`1..=M`).
    pub centroid_col_j: CentroidCol1,
    /// `1-based` construct position `j` (`1..=L_construct`), `Some` iff `coordinate_frame == Construct`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub construct_pos_j: Option<ConstructPos1>,
    pub wt_j: char,
    pub mut_j: char,
    pub mutation_code: String,
    pub composite_score: f32,
    pub delta_log_odds: f32,
    pub epistatic_synergy: f32,
    pub mutual_info_apc_bits: f32,
    /// `true` iff either mutation introduces an unpaired `Cys` inside an oxidizing / disulfide-
    /// bonded compartment (`INV-T1-8`).
    #[serde(default, skip_serializing_if = "core::ops::Not::not")]
    pub redox_cys_warning: bool,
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
    pub evaluated_double_mutants: u32,
    pub mutable_columns_count: u16,
    pub locked_columns_count: u16,
    /// Sorted ascending `1-based` locked positions in `coordinate_frame` (`locked_positions.len() == locked_columns_count`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub locked_positions: Vec<u16>,
    /// Sorted ascending `1-based` requested positions covered by neither MSA nor reliable 3D (`window_cols + unaligned_positions.len() == span.len()`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unaligned_positions: Vec<u16>,
    pub top_single_mutants: Vec<DmsSingleMutantEntry>,
    pub top_double_mutants: Vec<DmsDoubleMutantEntry>,
    /// Scoring modality provenance (`msa_only` | `mpnn_3d_only` | `msa_plus_mpnn_3d`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitness_source: Option<FitnessSource>,
    /// Concise redox advisory emitted strictly when at least one reported DMS single or double
    /// mutant carries `redox_cys_warning == true` under an oxidizing/disulfide compartment (`INV-T1-8`).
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
            dms.top_double_mutants.truncate(max_dms_entries);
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

/// Read-only in-memory memoization of per-edge `mi_apc_bits` aligned 1:1 with
/// `apc_coupled_pairs.neighbors`. Excluded from semantic `PartialEq` so `.pvep` v2
/// wire round-trips (`None`) compare equal to freshly hoisted tables (`Some(...)`).
#[derive(Clone, Debug, Default)]
pub(super) struct ApcEdgeMiCache(pub(super) Option<Vec<f32>>);

impl PartialEq for ApcEdgeMiCache {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Boxed deferred wire state for lazy browser/WASM Potts reconstruction (`INV-POTTS-MFDCA-6`).
#[derive(Debug)]
pub(super) struct DeferredPottsWireState {
    pub(super) regime: PottsSolverRegime,
    pub(super) active_cols: Vec<u16>,
    pub(super) pseudocount_lambda: f32,
    pub(super) resolved: std::sync::OnceLock<PottsSolveOutcome>,
}

/// Encapsulated Potts direct-coupling state on [`HoistedClusterEpistasisTable`].
///
/// Enforces zero synchronous browser WASM decode stall (`DeferredFromWire`) while upholding
/// `potts_model().is_some() <=> potts_regime().is_solved()` unconditionally (`INV-POTTS-MFDCA-1..6`).
#[derive(Debug)]
pub(super) enum PottsTableState {
    Abstained(PottsSolverRegime),
    Solved(Box<PottsDirectCouplingModel>),
    DeferredFromWire(Box<DeferredPottsWireState>),
}

impl Default for PottsTableState {
    #[inline]
    fn default() -> Self {
        Self::Abstained(PottsSolverRegime::AbstainedLowNeff)
    }
}

impl Clone for PottsTableState {
    fn clone(&self) -> Self {
        match self {
            Self::Abstained(r) => Self::Abstained(*r),
            Self::Solved(m) => Self::Solved(m.clone()),
            Self::DeferredFromWire(deferred) => {
                if let Some(outcome) = deferred.resolved.get() {
                    match &outcome.model {
                        Some(m) => Self::Solved(Box::new(m.clone())),
                        None => Self::Abstained(outcome.regime),
                    }
                } else {
                    Self::DeferredFromWire(Box::new(DeferredPottsWireState {
                        regime: deferred.regime,
                        active_cols: deferred.active_cols.clone(),
                        pseudocount_lambda: deferred.pseudocount_lambda,
                        resolved: std::sync::OnceLock::new(),
                    }))
                }
            }
        }
    }
}

/// Cache-resident hoisted cluster epistasis and conservation lookup table
/// (`INV-HOIST-TABLE-CACHE-1` / `INV-EPISTASIS-1024-CONTACT-APC-1`).
///
/// Pre-transposes up to `1,024` sampled MSA rows into a flat `L × 21` array of [`SampledRowBitmask`]
/// (`2,688 B` per column = `806.4 KiB` for `L = 300`, fitting inside L2 cache) alongside the
/// per-column Dirichlet log-odds profile (`dms_delta_e`), `RM-19` ultraconserved column flags,
/// optional 3D $C_\alpha - C_\alpha \le 12.0\text{ \AA}$ contact CSR, encapsulated APC background
/// state, and optional Potts direct-coupling model (`INV-POTTS-MFDCA-1..6`).
#[derive(Clone, Debug)]
pub struct HoistedClusterEpistasisTable {
    pub cluster_id: ClusterId,
    pub centroid_residues: Vec<Residue>,
    pub sampled_rows: u16,
    /// Effective MSA depth ($M_{\text{eff}}$ / cluster `neff`) gating pairwise couplings
    /// (`effective_neff >= MIN_EPISTASIS_PAIRWISE_NEFF` = `64.0`, Hopf et al. 2017).
    pub effective_neff: f32,
    pub(super) col_residue_masks: Vec<[SampledRowBitmask; 21]>,
    /// Empirical per-column MSA internal insertion counts (`Vec::new()` when all zero, `INV-S3A-3`).
    pub(super) col_ins_counts: Vec<ColumnInsertionCounts>,
    pub(super) col_indel_profile: Vec<ColumnIndelProfile>,
    /// Encapsulated mutational fitness model provenance (`INV-DOMAIN-ADT-NICHE-0`).
    pub(super) fitness_model: EpistaticFitnessModel,
    /// Per-column total mutational effect $\Delta E_{\text{total}}(i, a) = \Delta E_{\text{indep}} + \Delta E_{\text{epi}}$.
    pub dms_delta_e: Vec<[f32; 20]>,
    /// Per-column global epistatic mutational effect $\Delta E_{\text{epi}}(i, a)$ (`Vec::new()` under `IndependentDirichlet`).
    pub(super) dms_delta_e_epistatic: Vec<[f32; 20]>,
    /// Transient per-column `GEMME` / `JET` evolutionary trace conservation $T_{\text{JET}}(c) \in [0, 1]$
    /// (`Vec::new()` when GEMME did not run or when deserialized from `.pvep`; `0 B` on-disk change,
    /// `INV-3D-ESCOTT-PATCH-CV-1`).
    pub(super) col_t_jet: Vec<f32>,
    pub ultraconserved_flags: Vec<bool>,
    pub dominant_residues: Vec<Residue>,
    pub epistasis_report: ColumnEpistasisReport,
    pub gating_mode: EpistasisGatingMode,
    pub contacts_3d: Option<HoistedColumn3dContacts>,
    /// Derived in-memory cache (`0 B` wire impact, `INV-KI08-CONTACT3D-IDR-GATE-2`): `true` iff
    /// `gating_mode == Contact3dGated`, `centroid_residues.len() > 0`, and at least `50%` of
    /// centroid columns participate in verified 3D contacts (`contacting_cols * 2 >= c_len`).
    /// Synchronized in `with_contacts_3d`, `decode_wire_bytes`, `clear_apc_background`, and
    /// `ensure_apc_background_computed`.
    pub(super) contact_3d_majority_covered: bool,
    /// Encapsulated Dunn et al. (2008) APC background marginals and coupled-pair CSR (`INV-PERF-APC-1`).
    pub(super) apc_background: ApcBackgroundState,
    /// Hoisted per-edge `mi_apc_bits` aligned 1:1 with `apc_coupled_pairs.neighbors` for $O(1)$
    /// exact descending Phase 2 window-pair ranking (`None` when uncomputed or loaded from `.pvep`).
    pub(super) apc_coupled_mi_bits: ApcEdgeMiCache,
    /// Encapsulated clean-room Potts direct-coupling solver state (`INV-POTTS-MFDCA-1..6`).
    pub(super) potts_state: PottsTableState,
}

impl PartialEq for HoistedClusterEpistasisTable {
    fn eq(&self, other: &Self) -> bool {
        let base_eq = self.cluster_id == other.cluster_id
            && self.centroid_residues == other.centroid_residues
            && self.sampled_rows == other.sampled_rows
            && self.effective_neff == other.effective_neff
            && self.col_residue_masks == other.col_residue_masks
            && self.col_ins_counts == other.col_ins_counts
            && self.col_indel_profile == other.col_indel_profile
            && self.fitness_model == other.fitness_model
            && self.dms_delta_e == other.dms_delta_e
            && self.dms_delta_e_epistatic == other.dms_delta_e_epistatic
            && self.ultraconserved_flags == other.ultraconserved_flags
            && self.dominant_residues == other.dominant_residues
            && self.epistasis_report == other.epistasis_report
            && self.gating_mode == other.gating_mode
            && self.contacts_3d == other.contacts_3d
            && self.contact_3d_majority_covered == other.contact_3d_majority_covered
            && self.apc_background == other.apc_background
            && self.apc_coupled_mi_bits == other.apc_coupled_mi_bits;
        if !base_eq {
            return false;
        }
        match (&self.potts_state, &other.potts_state) {
            (PottsTableState::Abstained(a), PottsTableState::Abstained(b)) => a == b,
            (PottsTableState::Solved(a), PottsTableState::Solved(b)) => a == b,
            _ => {
                self.potts_regime() == other.potts_regime()
                    && self.potts_model() == other.potts_model()
            }
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub(super) struct ProjectedMutatedSite {
    pub(super) col_idx: usize,
    pub(super) construct_pos: Option<ConstructPos1>,
    pub(super) wt_aa: Residue,
    pub(super) mut_aa: Residue,
    pub(super) indep_delta_e: f32,
}

impl ProjectedMutatedSite {
    #[inline]
    #[must_use]
    pub(super) fn display_pos_1based(self) -> usize {
        self.construct_pos
            .map_or(self.col_idx + 1, |p| usize::from(p.get()))
    }
}

#[derive(Clone, Debug)]
pub(super) struct MutatedSitesScan {
    pub(super) sites: Vec<ProjectedMutatedSite>,
    pub(super) total_mutated_positions: u16,
    pub(super) internal_indel_positions: u16,
    pub(super) aligned_positions: u16,
    pub(super) exact_matches: u16,
    pub(super) delta_e_indep: f32,
    pub(super) delta_e_epistatic: f32,
    pub(super) ultraconserved_violations: u16,
    pub(super) worst_single: Option<ProjectedMutatedSite>,
    pub(super) worst_indel: Option<ProjectedIndelDefect>,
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

impl MutatedSitesScan {
    #[inline]
    #[must_use]
    fn alignment_denominator(&self) -> u16 {
        self.aligned_positions
            .saturating_add(self.internal_indel_positions)
    }

    #[inline]
    #[must_use]
    fn aligned_pct_id(&self) -> f32 {
        let denom = self.alignment_denominator();
        if denom == 0 {
            0.0
        } else {
            f32::from(self.exact_matches) * 100.0 / f32::from(denom)
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct PairwiseCycleStats {
    c_min: u32,
    c_mut_ab: u32,
    pmi_mut: f32,
    pmi_wt: f32,
    pmi_cross_ab: f32,
    pmi_cross_ba: f32,
    mode_gate: f32,
}

#[derive(Copy, Clone)]
struct DmsMpnnColumn<'a> {
    scale: super::MpnnEnsembleScale,
    row: &'a [f32; 20],
    baseline: SiteFusionBaseline,
}

/// Closed 3-variant per-column DMS fusion mode (`INV-KI08-5WAY-SSOT-PARITY-3`), cleanly separating
/// pure 1D `MsaOnly` from genuinely unmodeled IDR columns inside an active `MsaPlusMpnn3d` model.
#[derive(Copy, Clone)]
enum DmsSiteFusion<'a> {
    MsaOnly,
    Mapped3d(DmsMpnnColumn<'a>),
    UnmodeledIdrIn3d(SiteFusionBaseline),
}

impl DmsSiteFusion<'_> {
    #[inline]
    fn msa_eff_epi(self) -> f32 {
        match self {
            Self::MsaOnly => 1.0,
            Self::Mapped3d(col) => col.baseline.msa_eff_epi(),
            Self::UnmodeledIdrIn3d(base) => base.msa_eff_epi(),
        }
    }
}

#[derive(Copy, Clone)]
struct BatchMpnnAdjustInput<'a> {
    at_col: &'a [Option<Residue>],
    parent_at_col: Option<&'a [Option<Residue>]>,
    raw_indep: f32,
    raw_epistatic: f32,
    mpnn: BatchMpnnContext<'a>,
    hoisted_coeffs: Option<&'a [SiteFusionBaseline]>,
}

/// Closed 1-byte classifier recording whether every parent-relative column difference of a batch
/// candidate lies strictly on zero-epistasis-gated (`msa_eff_epi == 0.0`) substitution sites
/// (`INV-BATCH-DISPLAY-COHERENCE-1`), eliminating `f32` `2^-16` cancellation artifacts when
/// subtracting large parent-vs-centroid epistatic totals (`cand.effective_msa_epi - anc_epi`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) enum BatchParentEpiGating {
    #[default]
    ActiveOrUnanchored = 0,
    AllParentDiffsZeroGated = 1,
}

#[derive(Copy, Clone, Debug)]
struct BatchMpnnAdjustOutcome {
    adj_indep: f32,
    adj_epi: f32,
    effective_msa_epi: f32,
    parent_epi_gating: BatchParentEpiGating,
    mpnn_raw_nats: f32,
}

#[derive(Default)]
struct BatchMpnnAdjustAccum {
    indep_adjust: f32,
    epi_site_adjust: f32,
    sum_all_site_epi: f32,
    zero_gated_site_epi: f32,
    mpnn_raw_nats: f32,
    mpnn_poisoned: bool,
    parent_diff_has_active_epi: bool,
    total_sub_sites: usize,
    mapped_sub_sites: usize,
    active_epi_sub_sites: usize,
    sum_mapped_w_base: f32,
    sum_mapped_w_rebal: f32,
}

impl BatchMpnnAdjustAccum {
    #[inline]
    fn record_active_epi(&mut self, is_canonical_sub: bool, parent_differs: bool) {
        if is_canonical_sub {
            self.active_epi_sub_sites += 1;
        }
        if parent_differs {
            self.parent_diff_has_active_epi = true;
        }
    }

    fn finalize(
        self,
        raw_indep: f32,
        raw_epistatic: f32,
        has_parent_at_col: bool,
    ) -> BatchMpnnAdjustOutcome {
        let pairwise_residual = raw_epistatic - self.sum_all_site_epi;
        let sum_mapped_w = if pairwise_residual < 0.0 {
            self.sum_mapped_w_rebal
        } else {
            self.sum_mapped_w_base
        };
        let pairwise_adjust = super::mpnn_ensemble::compute_pairwise_residual_adjust(
            pairwise_residual,
            self.total_sub_sites,
            self.mapped_sub_sites,
            sum_mapped_w,
        );
        let effective_msa_epi = if self.active_epi_sub_sites == 0 {
            0.0
        } else {
            raw_epistatic - self.zero_gated_site_epi
        };
        let parent_epi_gating = if has_parent_at_col && !self.parent_diff_has_active_epi {
            BatchParentEpiGating::AllParentDiffsZeroGated
        } else {
            BatchParentEpiGating::ActiveOrUnanchored
        };
        BatchMpnnAdjustOutcome {
            adj_indep: raw_indep + self.indep_adjust,
            adj_epi: raw_epistatic + self.epi_site_adjust + pairwise_adjust,
            effective_msa_epi,
            parent_epi_gating,
            mpnn_raw_nats: if self.mpnn_poisoned {
                f32::NAN
            } else {
                self.mpnn_raw_nats
            },
        }
    }
}

struct CoupledPairSweepB<'a> {
    ref_b_idx: usize,
    masks_b: &'a [SampledRowBitmask; 21],
    c_mut_b_arr: &'a [u32; 20],
    pmi_cross_ba_arr: &'a [f32; 20],
    pmi_wt: f32,
    mode_gate: f32,
    synergy_scale: f32,
    base_indep_b: f32,
    base_epi_b: f32,
    fusion_b: DmsSiteFusion<'a>,
    n_ij: u32,
    redox_regime: CompartmentRedoxRegime,
}

#[derive(Copy, Clone, Debug)]
struct DmsCoupledPairSpec {
    col_a: usize,
    col_b: usize,
    col_a_1idx: CentroidCol1,
    col_b_1idx: CentroidCol1,
    pos_a_construct: Option<ConstructPos1>,
    pos_b_construct: Option<ConstructPos1>,
    ref_a: Residue,
    ref_b: Residue,
    mi_apc_bits: f32,
}

struct EvaluatedBatchParent {
    at_col: Vec<Option<Residue>>,
    pure_msa_indep: f32,
    effective_msa_epi: f32,
    fused_total: f32,
    mpnn_raw_nats: Option<f32>,
}

/// Closed 1-byte policy controlling homology floors for parent-mediated batch projection
/// (`INV-3`: identical identity and coverage floors across both the `O(L)` zero-DP fast-path
/// and the general indel-safe `cand <-> parent` path).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ParentMediatedProjectionMode {
    /// Used by `ForcedVariantParent` and `ParentAnchored` top-defect re-anchoring (`>= 75%`
    /// aligned-pair identity to parent, permitting large engineered truncations/indels).
    StrictParentAnchored = 1,
    /// Used by `ContextualParent` and `Auto` (`>= 90%` aligned-pair identity to parent,
    /// cleanly falling back to direct centroid alignment for divergent natural orthologs).
    ContextualOrAuto = 2,
}

const _: () = assert!(core::mem::size_of::<ParentMediatedProjectionMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ParentMediatedProjectionMode>>() == 1);

impl ParentMediatedProjectionMode {
    #[inline]
    #[must_use]
    pub const fn min_pair_id_pct(self) -> f32 {
        match self {
            Self::StrictParentAnchored => 75.0,
            Self::ContextualOrAuto => MIN_BATCH_PARENT_IDENTITY_PCT,
        }
    }
}

/// Fixed parent-to-centroid column map hoisted once per batch evaluator so `ParentAnchored`
/// candidates project strictly through the parent's alignment frame instead of independently
/// re-aligning to a diverged cluster centroid (`INV-3`).
#[derive(Clone, Debug)]
pub struct ParentCentroidProjection {
    parent_slice: Vec<Residue>,
    parent_pairs: Vec<(u16, u16)>,
    parent_to_col: Vec<Option<u16>>,
    is_one_to_one_to_centroid: bool,
}

impl ParentCentroidProjection {
    /// Builds a [`Self`] from already-computed monotonic `(p_idx, c_idx)` pairs for `parent_slice`.
    #[must_use]
    pub fn from_pairs(
        parent_slice: &[Residue],
        c_len: usize,
        pairs: &[(u16, u16)],
    ) -> Option<Self> {
        if parent_slice.is_empty() || c_len == 0 || pairs.is_empty() {
            return None;
        }
        let mut parent_to_col = vec![None; parent_slice.len()];
        let mut parent_pairs = Vec::with_capacity(pairs.len());
        let mut one_to_one = parent_slice.len() == c_len && pairs.len() == c_len;
        for (idx, &(p_u16, c_u16)) in pairs.iter().enumerate() {
            let p_idx = usize::from(p_u16);
            let c_idx = usize::from(c_u16);
            if p_idx < parent_slice.len() && c_idx < c_len {
                parent_to_col[p_idx] = Some(c_u16);
                parent_pairs.push((p_u16, c_u16));
                if one_to_one && (p_idx != idx || c_idx != idx) {
                    one_to_one = false;
                }
            } else {
                one_to_one = false;
            }
        }
        if parent_pairs.is_empty() {
            return None;
        }
        Some(Self {
            parent_slice: parent_slice.to_vec(),
            parent_pairs,
            parent_to_col,
            is_one_to_one_to_centroid: one_to_one,
        })
    }

    /// Builds a [`Self`] from `pairs` when non-empty, or a `1:1` prefix mapping when `pairs` is
    /// empty (matching the `ExactIdentity`/`UngappedSubstitutions` fast-path of `scan_construct_mutations_into_scratch`).
    #[must_use]
    pub fn from_pairs_or_one_to_one(
        parent_slice: &[Residue],
        c_len: usize,
        pairs: &[(u16, u16)],
    ) -> Option<Self> {
        if pairs.is_empty() {
            let n = parent_slice.len().min(c_len);
            let one_to_one: Vec<(u16, u16)> = (0..n)
                .filter_map(|i| u16::try_from(i).ok().map(|v| (v, v)))
                .collect();
            Self::from_pairs(parent_slice, c_len, &one_to_one)
        } else {
            Self::from_pairs(parent_slice, c_len, pairs)
        }
    }

    /// Builds a [`Self`] directly by aligning cassette-stripped `parent_slice` onto `centroid`.
    #[must_use]
    pub fn build(parent_slice: &[Residue], centroid: &[Residue]) -> Option<Self> {
        let c_len = centroid.len();
        if parent_slice.is_empty() || c_len == 0 {
            return None;
        }
        let mut pairs = Vec::with_capacity(parent_slice.len().min(c_len));
        match classify_pre_gotoh_projection(parent_slice, centroid) {
            Some(
                PreGotohProjectionKind::ExactIdentity
                | PreGotohProjectionKind::UngappedSubstitutions,
            ) => {
                let n = parent_slice.len().min(c_len);
                for idx in 0..n {
                    if let Ok(i_u16) = u16::try_from(idx) {
                        pairs.push((i_u16, i_u16));
                    }
                }
            }
            Some(PreGotohProjectionKind::UniqueSubstring {
                src_start,
                dst_start,
                len,
            }) => {
                for off in 0..len {
                    if let (Ok(p_u16), Ok(c_u16)) = (
                        u16::try_from(src_start + off),
                        u16::try_from(dst_start + off),
                    ) {
                        pairs.push((p_u16, c_u16));
                    }
                }
            }
            None => {
                let mut aligner = AlignerScratch::new();
                align_query_to_centroid_pairs_into(
                    parent_slice,
                    centroid,
                    None,
                    &mut aligner,
                    &mut pairs,
                );
            }
        }
        Self::from_pairs(parent_slice, c_len, &pairs)
    }

    /// Returns the forward-order monotonic `(p_idx, c_idx)` aligned pairs for the parent.
    #[inline]
    #[must_use]
    pub fn parent_pairs(&self) -> &[(u16, u16)] {
        &self.parent_pairs
    }

    /// Returns the cassette-stripped parent residue slice backing this projection.
    #[inline]
    #[must_use]
    pub fn parent_slice(&self) -> &[Residue] {
        &self.parent_slice
    }
}

/// Cohesive parameters for [`project_candidate_via_parent_to_centroid_pairs_into`].
#[derive(Copy, Clone)]
pub struct ParentMediatedProjectionRequest<'a> {
    pub cand_slice: &'a [Residue],
    pub parent: &'a ParentCentroidProjection,
    pub mode: ParentMediatedProjectionMode,
    pub min_aligned_cols: u16,
}

/// Outcome of [`project_candidate_via_parent_to_centroid_pairs_into`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ParentMediatedProjectionOutcome {
    /// Candidate failed homology or coverage floors; caller should fall back to direct
    /// `cand <-> centroid` alignment.
    FallbackToDirectCentroid = 0,
    /// Candidate projected cleanly onto `parent_to_col` via Path 1 (`O(L)` zero-DP fast-path)
    /// and the parent itself maps 1:1 onto the centroid (`cand_idx == col_idx`).
    ProjectedOneToOneToCentroid = 1,
    /// Candidate projected cleanly onto `parent_to_col` into `out_pairs` (Path 1 or Path 2).
    ProjectedIntoPairs = 2,
}

fn try_project_via_parent_fast_path(
    req: ParentMediatedProjectionRequest<'_>,
    out_pairs: &mut Vec<(u16, u16)>,
) -> Option<ParentMediatedProjectionOutcome> {
    let cand_slice = req.cand_slice;
    let parent_slice = &req.parent.parent_slice;
    if cand_slice.len() != parent_slice.len() {
        return None;
    }
    let min_cols = usize::from(req.min_aligned_cols);
    let min_id_pct = req.mode.min_pair_id_pct();
    let exact = match classify_pre_gotoh_projection(cand_slice, parent_slice) {
        Some(PreGotohProjectionKind::ExactIdentity) => cand_slice.len(),
        Some(PreGotohProjectionKind::UngappedSubstitutions) => cand_slice
            .iter()
            .zip(parent_slice.iter())
            .filter(|&(a, b)| a == b)
            .count(),
        Some(PreGotohProjectionKind::UniqueSubstring { .. }) | None => return None,
    };
    if pct_id_from_counts(exact, cand_slice.len()) < min_id_pct
        || req.parent.parent_pairs.len() < min_cols
    {
        return Some(ParentMediatedProjectionOutcome::FallbackToDirectCentroid);
    }
    if req.parent.is_one_to_one_to_centroid {
        return Some(ParentMediatedProjectionOutcome::ProjectedOneToOneToCentroid);
    }
    out_pairs.clear();
    out_pairs.extend_from_slice(&req.parent.parent_pairs);
    Some(ParentMediatedProjectionOutcome::ProjectedIntoPairs)
}

fn compose_cand_parent_pairs_onto_centroid(
    parent_to_col: &[Option<u16>],
    cand_parent_pairs: &[(u16, u16)],
    mapped_to_centroid: usize,
    out_pairs: &mut Vec<(u16, u16)>,
) -> ParentMediatedProjectionOutcome {
    out_pairs.clear();
    out_pairs.reserve(mapped_to_centroid);
    let mut prev_mapped: Option<(u16, u16, u16)> = None;
    for &(q_u16, p_u16) in cand_parent_pairs {
        let Some(c_u16) = parent_to_col.get(usize::from(p_u16)).copied().flatten() else {
            continue;
        };
        if let Some((prev_q, prev_p, prev_c)) = prev_mapped
            && p_u16 == prev_p.saturating_add(1)
            && c_u16 > prev_c.saturating_add(1)
        {
            let gap_q = q_u16.saturating_sub(prev_q.saturating_add(1));
            let gap_c = c_u16.saturating_sub(prev_c.saturating_add(1));
            if gap_q > 0 && gap_q == gap_c {
                for off in 1..=gap_q {
                    out_pairs.push((prev_q.saturating_add(off), prev_c.saturating_add(off)));
                }
            }
        }
        out_pairs.push((q_u16, c_u16));
        prev_mapped = Some((q_u16, p_u16, c_u16));
    }
    if out_pairs.is_empty() {
        ParentMediatedProjectionOutcome::FallbackToDirectCentroid
    } else {
        ParentMediatedProjectionOutcome::ProjectedIntoPairs
    }
}

/// Projects `req.cand_slice` onto the cluster centroid strictly through `req.parent`'s fixed
/// `parent -> centroid` map using the dual-path kernel (`INV-3`):
/// 1. `O(L)` zero-DP fast-path for BLOSUM62-certified `ExactIdentity` / `UngappedSubstitutions`
///    satisfying `mode.min_pair_id_pct()` and `min_aligned_cols`.
/// 2. General indel-safe path aligning `cand_slice <-> parent_slice` directly and composing
///    `(q, p) -> (q, parent_to_col[p])` (with exact-length restoration filling) under the exact
///    same identity and coverage floors.
pub fn project_candidate_via_parent_to_centroid_pairs_into(
    req: ParentMediatedProjectionRequest<'_>,
    aligner: &mut AlignerScratch,
    cand_parent_pairs_buf: &mut Vec<(u16, u16)>,
    out_pairs: &mut Vec<(u16, u16)>,
) -> ParentMediatedProjectionOutcome {
    let cand_slice = req.cand_slice;
    let parent_slice = &req.parent.parent_slice;
    if cand_slice.is_empty() || parent_slice.is_empty() {
        return ParentMediatedProjectionOutcome::FallbackToDirectCentroid;
    }
    // Path 1: O(L) zero-DP fast-path with uniform identity & coverage floors.
    if let Some(outcome) = try_project_via_parent_fast_path(req, out_pairs) {
        return outcome;
    }

    // Path 2: General indel-safe direct `cand <-> parent` alignment composed onto `parent_to_col`.
    align_query_to_centroid_pairs_into(
        cand_slice,
        parent_slice,
        None,
        aligner,
        cand_parent_pairs_buf,
    );
    if cand_parent_pairs_buf.is_empty() {
        return ParentMediatedProjectionOutcome::FallbackToDirectCentroid;
    }
    let mut exact_matches = 0usize;
    let mut mapped_to_centroid = 0usize;
    for &(q_u16, p_u16) in cand_parent_pairs_buf.iter() {
        let q_idx = usize::from(q_u16);
        let p_idx = usize::from(p_u16);
        if cand_slice
            .get(q_idx)
            .zip(parent_slice.get(p_idx))
            .is_some_and(|(a, b)| a == b)
        {
            exact_matches += 1;
        }
        if req
            .parent
            .parent_to_col
            .get(p_idx)
            .copied()
            .flatten()
            .is_some()
        {
            mapped_to_centroid += 1;
        }
    }
    if pct_id_from_counts(exact_matches, cand_parent_pairs_buf.len()) < req.mode.min_pair_id_pct()
        || mapped_to_centroid < usize::from(req.min_aligned_cols)
    {
        return ParentMediatedProjectionOutcome::FallbackToDirectCentroid;
    }
    compose_cand_parent_pairs_onto_centroid(
        &req.parent.parent_to_col,
        cand_parent_pairs_buf,
        mapped_to_centroid,
        out_pairs,
    )
}

/// Minimum batch size before fanning out across native Rayon workers (`INV-BATCH-EVAL-FASTPATH-3`).
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_BATCH_THRESHOLD: usize = 16;

/// Reusable per-worker workspace eliminating per-variant Gotoh DP and projection heap churn
/// during high-throughput batch evaluation (`INV-BATCH-EVAL-FASTPATH-2`).
#[derive(Clone, Debug, Default)]
pub struct BatchEvalScratch {
    aligner: AlignerScratch,
    residues_buf: Vec<Residue>,
    pairs_buf: Vec<(u16, u16)>,
    cand_parent_pairs_buf: Vec<(u16, u16)>,
    at_col_buf: Vec<Option<Residue>>,
    pos_at_col_buf: Vec<Option<ConstructPos1>>,
    insertions_buf: Vec<IndelRunSpan>,
}

impl BatchEvalScratch {
    /// Creates an empty reusable batch evaluation workspace.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            aligner: AlignerScratch::new(),
            residues_buf: Vec::new(),
            pairs_buf: Vec::new(),
            cand_parent_pairs_buf: Vec::new(),
            at_col_buf: Vec::new(),
            pos_at_col_buf: Vec::new(),
            insertions_buf: Vec::new(),
        }
    }
}

/// Immutable, `Send + Sync` hoisted batch construct evaluator prepared once for a fixed
/// [`HoistedClusterEpistasisTable`] + [`BatchEvalOptions`] (`INV-BATCH-EVAL-FASTPATH-1..3`).
///
/// Amortizes parent cassette stripping, parent alignment/scoring, MPNN column fusion coefficients,
/// and bounded (`<= 8.5 MiB`) [`ParentGotohCheckpointCache`] construction across all candidates
/// and streaming chunks while guaranteeing bit-identical scores to full-length Gotoh DP.
pub struct PreparedBatchEvaluator<'a> {
    table: &'a HoistedClusterEpistasisTable,
    effective_policy: BatchParentPolicy<'a>,
    scope: DeletionFrameScope,
    deletion_policy: BatchDeletionPolicy,
    min_aligned_cols: u16,
    validated_parent: Option<EvaluatedBatchParent>,
    parent_projection: Option<ParentCentroidProjection>,
    parent_raw_residues: Option<&'a [Residue]>,
    parent_stripped: Option<TerminalCassetteStripResult<'a>>,
    parent_gotoh_cache: Option<ParentGotohCheckpointCache>,
    mpnn_context: Option<BatchMpnnContext<'a>>,
    indel_3d_context: Option<Indel3dContext<'a>>,
    hoisted_mpnn_coeffs: Option<Vec<SiteFusionBaseline>>,
    site_track: Option<&'a PerResidue3dSiteTrack>,
    expressed_parent_residues: Option<&'a [Residue]>,
    invalid_entry_indices: &'a [usize],
    initiator_col: usize,
    ref_initiator_aa: Option<Residue>,
}

impl PreparedBatchEvaluator<'_> {
    /// Returns `true` iff a clade-valid [`BatchParentPolicy::ForcedVariantParent`] anchor is active
    /// (i.e. did not downgrade to [`BatchParentPolicy::Auto`]).
    #[inline]
    #[must_use]
    pub fn is_forced_parent_active(&self) -> bool {
        matches!(
            self.effective_policy,
            BatchParentPolicy::ForcedVariantParent(_)
        ) && self.validated_parent.is_some()
    }

    #[inline]
    fn projection_mode(&self) -> ParentMediatedProjectionMode {
        match self.effective_policy {
            BatchParentPolicy::ForcedVariantParent(_) => {
                ParentMediatedProjectionMode::StrictParentAnchored
            }
            BatchParentPolicy::ContextualParent(_) | BatchParentPolicy::Auto => {
                ParentMediatedProjectionMode::ContextualOrAuto
            }
        }
    }

    #[inline]
    fn candidate_eval_ctx<'b>(
        &'b self,
        batch_parent_cache: Option<&'b ParentGotohCheckpointCache>,
        auto_parent_projection: Option<&'b ParentCentroidProjection>,
    ) -> BatchCandidateEvalCtx<'b> {
        BatchCandidateEvalCtx {
            scope: self.scope,
            deletion_policy: self.deletion_policy,
            min_aligned_cols: self.min_aligned_cols,
            validated_parent: self.validated_parent.as_ref(),
            parent_projection: self.parent_projection.as_ref().or(auto_parent_projection),
            projection_mode: self.projection_mode(),
            parent_raw_residues: self.parent_raw_residues,
            parent_stripped: self.parent_stripped,
            parent_gotoh_cache: self.parent_gotoh_cache.as_ref().or(batch_parent_cache),
            mpnn_context: self.mpnn_context,
            indel_3d_context: self.indel_3d_context,
            hoisted_mpnn_coeffs: self.hoisted_mpnn_coeffs.as_deref(),
            invalid_entry_indices: self.invalid_entry_indices,
            initiator_col: self.initiator_col,
            ref_initiator_aa: self.ref_initiator_aa,
        }
    }

    /// Evaluates a bounded batch (`1..=MAX_CONSTRUCT_BATCH_SIZE`) with deterministic leaderboard
    /// ordering, bit-identical to [`HoistedClusterEpistasisTable::evaluate_construct_batch_with_options`].
    pub fn evaluate_batch(&self, construct_seqs: &[String]) -> anyhow::Result<BatchEvalResult> {
        validate_batch_construct_seqs(construct_seqs)?;

        let auto_parent_projection =
            if self.parent_projection.is_none() && construct_seqs.len() >= 2 {
                self.table
                    .resolve_auto_batch_parent_projection(construct_seqs, self.min_aligned_cols)
            } else {
                None
            };

        let auto_parent_cache = if self.parent_gotoh_cache.is_none() && construct_seqs.len() >= 8 {
            auto_parent_projection.as_ref().and_then(|proj| {
                ParentGotohCheckpointCache::build(
                    proj.parent_slice(),
                    &self.table.centroid_residues,
                )
            })
        } else {
            None
        };

        let batch_ctx =
            self.candidate_eval_ctx(auto_parent_cache.as_ref(), auto_parent_projection.as_ref());
        let raw_candidates = self.evaluate_raw_candidates(construct_seqs, &batch_ctx)?;

        let parent_ref = self.validated_parent.as_ref();
        let ResolvedBatchAnchor {
            ranking_mode,
            anchor,
            auto_anchor_cand_idx,
        } = resolve_batch_mode_and_anchor(&raw_candidates, self.effective_policy, parent_ref);
        let batch_fitness_source = if self.mpnn_context.is_some() {
            FitnessSource::MsaPlusMpnn3d
        } else {
            FitnessSource::MsaOnly
        };

        let auto_anchor_raw_owned = (ranking_mode == BatchRankingMode::ParentAnchored
            && self.parent_raw_residues.is_none())
        .then(|| {
            auto_anchor_cand_idx
                .and_then(|i| raw_candidates.get(i))
                .map(|c| c.raw_residues.clone())
        })
        .flatten();
        let parent_frame = self.build_parent_construct_frame(
            ranking_mode,
            auto_anchor_raw_owned.as_deref(),
            auto_parent_projection.as_ref(),
        );
        let (rank_mpnn_context, rank_site_track) =
            self.resolve_rank_mpnn_and_site_track(auto_anchor_raw_owned.is_some());
        let expressed_parent_mono_da =
            self.resolve_expressed_parent_mono_da(ranking_mode, auto_anchor_raw_owned.as_deref());
        let mut entries = build_ranked_batch_entries(
            self.table,
            raw_candidates,
            BatchRankBuildCtx {
                ranking_mode,
                anchor,
                auto_anchor_cand_idx,
                parent_frame: parent_frame.as_ref(),
                mpnn_context: rank_mpnn_context,
                site_track: rank_site_track,
                expressed_parent_mono_da,
            },
        );
        sort_and_rank_batch_entries(&mut entries);
        let multi_mutant_mode = detect_batch_multi_mutant_mode(&entries);
        Ok(BatchEvalResult {
            meta: self.build_batch_leaderboard_meta(
                ranking_mode,
                batch_fitness_source,
                multi_mutant_mode,
            ),
            entries,
        })
    }

    fn resolve_rank_mpnn_and_site_track(
        &self,
        auto_built_from_first: bool,
    ) -> (Option<BatchMpnnContext<'_>>, Option<&PerResidue3dSiteTrack>) {
        // When `parent_frame` was auto-built from `construct_seqs[0]` (`parent_raw_residues` was
        // absent), `ref_to_mpnn_atom` and `site_track` were built against a different reference
        // frame (centroid or rejected contextual parent), so drop them to prevent cross-frame
        // indexing on overhang sites.
        if auto_built_from_first {
            (
                self.mpnn_context.map(|mut m| {
                    m.ref_to_mpnn_atom = None;
                    m
                }),
                None,
            )
        } else {
            (self.mpnn_context, self.site_track)
        }
    }

    fn resolve_expressed_parent_mono_da(
        &self,
        ranking_mode: BatchRankingMode,
        auto_anchor_raw: Option<&[Residue]>,
    ) -> Option<f64> {
        if ranking_mode != BatchRankingMode::ParentAnchored {
            return None;
        }
        let parent_slice = auto_anchor_raw
            .or(self.expressed_parent_residues)
            .or(self.parent_raw_residues)?;
        monoisotopic_mass_da_for_residues(parent_slice)
    }

    fn build_batch_leaderboard_meta(
        &self,
        ranking_mode: BatchRankingMode,
        fitness_source: FitnessSource,
        multi_mutant_mode: Option<BatchMultiMutantMode>,
    ) -> BatchLeaderboardMeta {
        BatchLeaderboardMeta {
            ranking_mode,
            fitness_source,
            neff: self
                .table
                .effective_neff
                .is_finite()
                .then_some(self.table.effective_neff),
            mpnn_model: self
                .mpnn_context
                .and_then(|m| m.model_label)
                .map(str::to_owned),
            multi_mutant_mode,
        }
    }

    fn build_parent_construct_frame<'b>(
        &'b self,
        ranking_mode: BatchRankingMode,
        auto_anchor_raw: Option<&'b [Residue]>,
        auto_parent_projection: Option<&ParentCentroidProjection>,
    ) -> Option<ParentConstructFrame<'b>> {
        if ranking_mode != BatchRankingMode::ParentAnchored {
            return None;
        }
        let c_len = self.table.centroid_residues.len();
        if let (Some(p_raw), Some(p_strip), Some(p_proj)) = (
            self.parent_raw_residues,
            self.parent_stripped,
            self.parent_projection.as_ref(),
        ) {
            if !p_strip.stripped_n_cassette
                && !p_strip.stripped_c_cassette
                && let Some(exp) = self.expressed_parent_residues
                && exp.len() > p_raw.len()
                && let Some(exp_offset0) = exp.windows(p_raw.len()).position(|w| w == p_raw)
            {
                return Some(
                    ParentConstructFrame::from_pairs(
                        exp,
                        p_strip.slice,
                        exp_offset0.saturating_add(p_strip.offset0),
                        exp_offset0 > 0,
                        exp_offset0.saturating_add(p_raw.len()) < exp.len(),
                        p_proj.parent_pairs(),
                        c_len,
                    )
                    .with_parent_raw_offset0(exp_offset0),
                );
            }
            return Some(ParentConstructFrame::from_pairs(
                p_raw,
                p_strip.slice,
                p_strip.offset0,
                p_strip.stripped_n_cassette,
                p_strip.stripped_c_cassette,
                p_proj.parent_pairs(),
                c_len,
            ));
        }
        let p_raw = auto_anchor_raw?;
        if p_raw.is_empty() {
            return None;
        }
        let p_strip =
            strip_non_homologous_terminal_cassette_detailed(p_raw, &self.table.centroid_residues);
        let owned_proj;
        let pairs = if let Some(proj) = auto_parent_projection
            && proj.parent_slice() == p_strip.slice
        {
            proj.parent_pairs()
        } else {
            owned_proj =
                ParentCentroidProjection::build(p_strip.slice, &self.table.centroid_residues)?;
            owned_proj.parent_pairs()
        };
        Some(ParentConstructFrame::from_pairs(
            p_raw,
            p_strip.slice,
            p_strip.offset0,
            p_strip.stripped_n_cassette,
            p_strip.stripped_c_cassette,
            pairs,
            c_len,
        ))
    }

    /// Streams an arbitrary-length slice of candidate sequences under an active clade-valid
    /// [`BatchParentPolicy::ForcedVariantParent`] anchor, appending `f64::from(composite_score)` in
    /// exact input index order into `out_scores` with zero per-variant `at_col`/`top_defect` retention.
    ///
    /// Fails closed with `Err` if [`Self::is_forced_parent_active`] is `false`.
    pub fn evaluate_forced_parent_scores_into(
        &self,
        seqs: &[String],
        out_scores: &mut Vec<f64>,
    ) -> anyhow::Result<()> {
        if !self.is_forced_parent_active() {
            anyhow::bail!(
                "evaluate_forced_parent_scores_into requires an active clade-valid ForcedVariantParent anchor"
            );
        }
        let Some(parent) = self.validated_parent.as_ref() else {
            anyhow::bail!("Missing validated parent for ForcedVariantParent batch scoring");
        };
        if seqs.is_empty() {
            return Ok(());
        }
        let anchor = BatchScoreAnchor {
            pure_msa_indep: parent.pure_msa_indep,
            effective_msa_epi: parent.effective_msa_epi,
            fused_total: parent.fused_total,
            mpnn_raw_nats: parent.mpnn_raw_nats,
        };
        let ctx = self.candidate_eval_ctx(None, None);

        #[cfg(not(target_arch = "wasm32"))]
        let chunk_scores: Vec<f64> = if seqs.len() >= PARALLEL_BATCH_THRESHOLD {
            seqs.par_iter()
                .enumerate()
                .map_init(BatchEvalScratch::new, |scratch, (idx, raw_entry)| {
                    self.score_single_forced_parent_entry(idx, raw_entry, &ctx, anchor, scratch)
                })
                .collect::<anyhow::Result<Vec<f64>>>()?
        } else {
            let mut scratch = BatchEvalScratch::new();
            let mut scores = Vec::with_capacity(seqs.len());
            for (idx, raw_entry) in seqs.iter().enumerate() {
                scores.push(self.score_single_forced_parent_entry(
                    idx,
                    raw_entry,
                    &ctx,
                    anchor,
                    &mut scratch,
                )?);
            }
            scores
        };

        #[cfg(target_arch = "wasm32")]
        let chunk_scores: Vec<f64> = {
            let mut scratch = BatchEvalScratch::new();
            let mut scores = Vec::with_capacity(seqs.len());
            for (idx, raw_entry) in seqs.iter().enumerate() {
                scores.push(self.score_single_forced_parent_entry(
                    idx,
                    raw_entry,
                    &ctx,
                    anchor,
                    &mut scratch,
                )?);
            }
            scores
        };

        out_scores.extend_from_slice(&chunk_scores);
        Ok(())
    }

    fn score_single_forced_parent_entry(
        &self,
        idx: usize,
        raw_entry: &str,
        ctx: &BatchCandidateEvalCtx<'_>,
        anchor: BatchScoreAnchor,
        scratch: &mut BatchEvalScratch,
    ) -> anyhow::Result<f64> {
        let _ = parse_labeled_construct_sequence_tolerant_into(
            raw_entry,
            idx,
            &mut scratch.residues_buf,
        )?;
        let residues = core::mem::take(&mut scratch.residues_buf);
        let outcome = self
            .table
            .evaluate_batch_candidate_core(idx, &residues, ctx, scratch);
        scratch.residues_buf = residues;
        let score = match outcome.outlier_kind {
            Some(kind) if kind.is_degenerate_zero_score() => 0.0,
            Some(_) => {
                let pos_anchor = if anchor.fused_total > 0.0 {
                    anchor.fused_total
                } else {
                    0.0
                };
                outcome.fused_total - pos_anchor
            }
            None => outcome.fused_total - anchor.fused_total,
        };
        Ok(f64::from(score))
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Batch size <= MAX_CONSTRUCT_BATCH_SIZE (128) fits in u16"
    )]
    fn evaluate_raw_candidates(
        &self,
        construct_seqs: &[String],
        batch_ctx: &BatchCandidateEvalCtx<'_>,
    ) -> anyhow::Result<Vec<EvaluatedBatchCandidate>> {
        #[cfg(not(target_arch = "wasm32"))]
        if construct_seqs.len() >= PARALLEL_BATCH_THRESHOLD {
            return construct_seqs
                .par_iter()
                .enumerate()
                .map_init(BatchEvalScratch::new, |scratch, (idx, raw_entry)| {
                    let label = parse_labeled_construct_sequence_tolerant_into(
                        raw_entry,
                        idx,
                        &mut scratch.residues_buf,
                    )?;
                    let residues = core::mem::take(&mut scratch.residues_buf);
                    let cand = self.table.evaluate_batch_candidate_with_scratch(
                        idx as u16, label, &residues, batch_ctx, scratch,
                    );
                    scratch.residues_buf = residues;
                    Ok(cand)
                })
                .collect();
        }

        let mut scratch = BatchEvalScratch::new();
        let mut raw_candidates = Vec::with_capacity(construct_seqs.len());
        for (idx, raw_entry) in construct_seqs.iter().enumerate() {
            let label = parse_labeled_construct_sequence_tolerant_into(
                raw_entry,
                idx,
                &mut scratch.residues_buf,
            )?;
            let residues = core::mem::take(&mut scratch.residues_buf);
            raw_candidates.push(self.table.evaluate_batch_candidate_with_scratch(
                idx as u16,
                label,
                &residues,
                batch_ctx,
                &mut scratch,
            ));
            scratch.residues_buf = residues;
        }
        Ok(raw_candidates)
    }
}

/// Cohesive resolved parent state returned by [`HoistedClusterEpistasisTable::resolve_batch_parent_and_envelope`].
struct ResolvedBatchParent<'a> {
    validated_parent: Option<EvaluatedBatchParent>,
    parent_projection: Option<ParentCentroidProjection>,
    parent_raw_residues: Option<&'a [Residue]>,
    parent_stripped: Option<TerminalCassetteStripResult<'a>>,
    effective_policy: BatchParentPolicy<'a>,
    effective_env: Option<(usize, usize)>,
}

/// Cohesive mutation-scan parameters for [`HoistedClusterEpistasisTable::scan_construct_mutations_into_scratch`].
#[derive(Copy, Clone)]
struct ScratchMutationScanParams<'a> {
    scope: DeletionFrameScope,
    construct_offset_0based: usize,
    deletion_policy: BatchDeletionPolicy,
    initiator_norm: InitiatorMetNormalization,
    parent_cache: Option<&'a ParentGotohCheckpointCache>,
    parent_projection: Option<&'a ParentCentroidProjection>,
    projection_mode: ParentMediatedProjectionMode,
    min_aligned_cols: u16,
    parent_at_col: Option<&'a [Option<Residue>]>,
    indel_3d_context: Option<Indel3dContext<'a>>,
    use_self_as_parent_ref: bool,
}

/// Cohesive indel-scoring context threading construct residues, parent reference residues,
/// scope/policy, and optional 3D structural physics into deletion and insertion accumulators.
#[derive(Copy, Clone)]
struct IndelScanContext<'a> {
    construct_residues: &'a [Residue],
    parent_at_col: Option<&'a [Option<Residue>]>,
    scope: DeletionFrameScope,
    deletion_policy: BatchDeletionPolicy,
    indel_3d: Option<Indel3dContext<'a>>,
}

/// Minimal per-candidate scalar evaluation outcome shared by `evaluate_batch` and
/// `evaluate_forced_parent_scores_into` (`INV-BATCH-EVAL-FASTPATH-2`).
struct CandidateCoreOutcome {
    mutated_sites: u16,
    pure_msa_indep: f32,
    effective_msa_epi: f32,
    parent_epi_gating: BatchParentEpiGating,
    fused_total: f32,
    mpnn_raw_nats: Option<f32>,
    ultraconserved_violations: u16,
    outlier_kind: Option<BatchOutlierKind>,
    stripped_n_cassette: bool,
    stripped_c_cassette: bool,
    scan_indel_penalty: Option<f32>,
    top_defect: Option<String>,
}

#[derive(Copy, Clone)]
struct BatchCandidateEvalCtx<'a> {
    scope: DeletionFrameScope,
    deletion_policy: BatchDeletionPolicy,
    min_aligned_cols: u16,
    validated_parent: Option<&'a EvaluatedBatchParent>,
    parent_projection: Option<&'a ParentCentroidProjection>,
    projection_mode: ParentMediatedProjectionMode,
    parent_raw_residues: Option<&'a [Residue]>,
    parent_stripped: Option<TerminalCassetteStripResult<'a>>,
    parent_gotoh_cache: Option<&'a ParentGotohCheckpointCache>,
    mpnn_context: Option<BatchMpnnContext<'a>>,
    indel_3d_context: Option<Indel3dContext<'a>>,
    hoisted_mpnn_coeffs: Option<&'a [SiteFusionBaseline]>,
    invalid_entry_indices: &'a [usize],
    initiator_col: usize,
    ref_initiator_aa: Option<Residue>,
}

#[derive(Copy, Clone, Default)]
struct InitiatorMetNormalization {
    enabled: bool,
    initiator_col: usize,
    ref_initiator_aa: Option<Residue>,
}

struct EvaluatedBatchCandidate {
    construct_idx: u16,
    construct_label: String,
    at_col: Vec<Option<Residue>>,
    raw_residues: Vec<Residue>,
    stripped_offset0: usize,
    stripped_len: usize,
    stripped_n_cassette: bool,
    stripped_c_cassette: bool,
    mutated_sites: u16,
    pure_msa_indep: f32,
    effective_msa_epi: f32,
    parent_epi_gating: BatchParentEpiGating,
    fused_total: f32,
    mpnn_raw_nats: Option<f32>,
    ultraconserved_violations: u16,
    outlier_kind: Option<BatchOutlierKind>,
    scan_indel_penalty: Option<f32>,
    top_defect: Option<String>,
}

#[derive(Copy, Clone, Debug)]
struct DmsWindowTargetSite {
    pub(super) col_idx: Option<usize>,
    col_1based: Option<CentroidCol1>,
    construct_pos: Option<ConstructPos1>,
    mpnn_atom_override: Option<usize>,
    ref_aa: Residue,
}

#[derive(Clone, Debug)]
struct PreparedDmsWindowContext {
    target: DmsWindowTarget,
    centroid_span: Option<CentroidColSpan1>,
    targets: Vec<DmsWindowTargetSite>,
    unaligned_positions: Vec<u16>,
    base_at_col: Vec<Option<Residue>>,
    col_to_construct_pos1: Vec<Option<ConstructPos1>>,
}

#[derive(Copy, Clone)]
struct PottsFrobPair {
    u: usize,
    v: usize,
    frob_raw: f32,
    frob_apc: f32,
}

fn collect_existing_coupling_distances(
    couplings: &[ColumnEpistasisCoupling],
) -> Vec<(u16, u16, f32)> {
    couplings
        .iter()
        .filter_map(|c| {
            let d = c.distance_angstroms?;
            let ci = c.col_i.raw();
            let cj = c.col_j.raw();
            Some(if ci <= cj { (ci, cj, d) } else { (cj, ci, d) })
        })
        .collect()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Potts active column count K <= 256 fits losslessly in f64 and finite MI bits fit in f32"
)]
fn build_potts_ranked_couplings(
    active_cols: &[usize],
    ranked_frob: &[PottsFrobPair],
    mi_matrix: &[f64],
    existing_dists: &[(u16, u16, f32)],
    effective_cap: usize,
) -> Vec<ColumnEpistasisCoupling> {
    let k = active_cols.len();
    let mut mean_col = vec![0.0f64; k];
    let mut total_mi = 0.0f64;
    let denom_col = (k - 1) as f64;
    for (a, mc) in mean_col.iter_mut().enumerate().take(k) {
        let sum_a: f64 = (0..k)
            .filter(|&b| b != a)
            .map(|b| mi_matrix[a * k + b])
            .sum();
        *mc = sum_a / denom_col;
        total_mi += sum_a;
    }
    let mean_all = total_mi / ((k * (k - 1)) as f64);

    let mut scored: Vec<(f32, f32, ColumnEpistasisCoupling)> =
        Vec::with_capacity(ranked_frob.len());
    for &pair in ranked_frob {
        let (Some(ci0), Some(cj0)) = (
            CentroidCol0::try_from_usize(active_cols[pair.u]),
            CentroidCol0::try_from_usize(active_cols[pair.v]),
        ) else {
            continue;
        };
        let raw_mi = mi_matrix[pair.u * k + pair.v].max(0.0);
        let apc = if mean_all > 1e-12 {
            (mean_col[pair.u] * mean_col[pair.v]) / mean_all
        } else {
            0.0
        };
        let raw_mi_bits = raw_mi as f32;
        let mi_apc_bits = (raw_mi - apc).max(0.0) as f32;
        if raw_mi_bits < 1e-4 && mi_apc_bits == 0.0 {
            continue;
        }
        let (lo, hi) = if ci0.get() <= cj0.get() {
            (ci0.get(), cj0.get())
        } else {
            (cj0.get(), ci0.get())
        };
        let distance_angstroms = existing_dists
            .iter()
            .find(|&&(a, b, _)| a == lo && b == hi)
            .map(|&(_, _, d)| d);
        let potts_frob_apc = pair.frob_apc.is_finite().then_some(pair.frob_apc);
        scored.push((
            pair.frob_apc,
            pair.frob_raw,
            ColumnEpistasisCoupling {
                col_i: EpistasisColIndex::from_centroid_col0(ci0),
                col_j: EpistasisColIndex::from_centroid_col0(cj0),
                raw_mi_bits,
                mi_apc_bits,
                potts_frob_apc,
                distance_angstroms,
            },
        ));
    }
    scored.sort_unstable_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| b.2.mi_apc_bits.total_cmp(&a.2.mi_apc_bits))
            .then_with(|| a.2.col_i.cmp(&b.2.col_i))
            .then_with(|| a.2.col_j.cmp(&b.2.col_j))
    });
    scored.truncate(effective_cap);
    scored.into_iter().map(|(_, _, c)| c).collect()
}

#[inline]
const fn sanitize_effective_neff(raw: f32) -> f32 {
    if raw.is_finite() && raw >= 0.0 {
        raw
    } else {
        0.0
    }
}

impl HoistedClusterEpistasisTable {
    /// Constructs a new [`HoistedClusterEpistasisTable`] from a cohesive [`HoistedEpistasisBuildInput`],
    /// computing `col_indel_profile` in a single pass and honoring `input.apc_init` (`INV-PERF-APC-1`).
    #[must_use]
    pub fn from_input(input: HoistedEpistasisBuildInput) -> Self {
        let cluster_id = input.epistasis_report.cluster_id;
        let effective_neff = sanitize_effective_neff(input.effective_neff);
        let col_ins_counts = Vec::new();
        let col_indel_profile = hoist_column_indel_profiles(
            &input.centroid_residues,
            &input.col_residue_masks,
            &col_ins_counts,
            input.sampled_rows,
            effective_neff,
        );
        let (apc_background, apc_coupled_mi_bits) = match input.apc_init {
            ApcMiInitMode::ComputeIfDeep if effective_neff >= MIN_EPISTASIS_PAIRWISE_NEFF => {
                let apc = compute_apc_marginals_and_weighted_coupled_pairs_from_bitmasks(
                    &input.col_residue_masks,
                );
                (
                    ApcBackgroundState::Computed {
                        col_apc_marginal: apc.col_apc_marginal,
                        mean_apc_mi: apc.mean_apc_mi,
                        apc_coupled_pairs: apc.apc_coupled_pairs,
                    },
                    ApcEdgeMiCache(apc.apc_coupled_mi_bits),
                )
            }
            ApcMiInitMode::ComputeIfDeep | ApcMiInitMode::DeferUntilGatingResolved => {
                (ApcBackgroundState::Uncomputed, ApcEdgeMiCache(None))
            }
        };
        Self {
            cluster_id,
            centroid_residues: input.centroid_residues,
            sampled_rows: input.sampled_rows,
            effective_neff,
            col_residue_masks: input.col_residue_masks,
            col_ins_counts,
            col_indel_profile,
            fitness_model: EpistaticFitnessModel::IndependentDirichlet,
            dms_delta_e: input.dms_delta_e,
            dms_delta_e_epistatic: Vec::new(),
            col_t_jet: Vec::new(),
            ultraconserved_flags: input.ultraconserved_flags,
            dominant_residues: input.dominant_residues,
            epistasis_report: input.epistasis_report,
            gating_mode: EpistasisGatingMode::ApcBackgroundCorrected,
            contacts_3d: None,
            contact_3d_majority_covered: false,
            apc_background,
            apc_coupled_mi_bits,
            potts_state: PottsTableState::Abstained(PottsSolverRegime::AbstainedLowNeff),
        }
    }

    /// Returns the encapsulated mutational fitness model provenance (`INV-DOMAIN-ADT-NICHE-0`).
    #[inline]
    #[must_use]
    pub const fn fitness_model(&self) -> EpistaticFitnessModel {
        self.fitness_model
    }

    /// Returns the encapsulated Potts direct-coupling solver regime (`1 byte`, niche-optimized).
    #[inline]
    #[must_use]
    pub fn potts_regime(&self) -> PottsSolverRegime {
        match &self.potts_state {
            PottsTableState::Abstained(r) => *r,
            PottsTableState::Solved(m) => m.regime(),
            PottsTableState::DeferredFromWire(deferred) => deferred
                .resolved
                .get()
                .map_or(deferred.regime, |o| o.regime),
        }
    }

    /// Returns the solved zero-sum-gauge [`PottsDirectCouplingModel`], lazily reconstructing from
    /// active-column bitmasks on first access when decoded via `PVEP` v6 (`DeferredFromWire`).
    #[must_use]
    pub fn potts_model(&self) -> Option<&PottsDirectCouplingModel> {
        match &self.potts_state {
            PottsTableState::Abstained(_) => None,
            PottsTableState::Solved(m) => Some(m),
            PottsTableState::DeferredFromWire(deferred) => {
                let outcome = deferred.resolved.get_or_init(|| {
                    let backend = match deferred.regime {
                        PottsSolverRegime::PrimalCholesky => {
                            PottsSolverBackend::ForcePrimalCholesky
                        }
                        PottsSolverRegime::DualWoodbury => PottsSolverBackend::ForceDualWoodbury,
                        PottsSolverRegime::AbstainedLowNeff
                        | PottsSolverRegime::AbstainedTooManyActiveCols
                        | PottsSolverRegime::AbstainedSingular => {
                            return PottsSolveOutcome::abstained(deferred.regime);
                        }
                    };
                    solve_potts_from_bitmasks(
                        &self.col_residue_masks,
                        usize::from(self.sampled_rows),
                        self.effective_neff,
                        Some(&deferred.active_cols),
                        PottsSolverConfig {
                            pseudocount_lambda: deferred.pseudocount_lambda,
                            max_active_cols: deferred.active_cols.len().min(MAX_POTTS_ACTIVE_COLS),
                            backend,
                            column_scope: PottsColumnScope::FullOccupancyFiltered,
                        },
                    )
                });
                outcome.model.as_ref()
            }
        }
    }

    /// Inspects Potts wire metadata for `PVEP` v5 encoding without triggering lazy reconstruction.
    #[inline]
    pub(super) fn potts_wire_metadata(&self) -> Option<(PottsSolverRegime, &[u16], f32)> {
        match &self.potts_state {
            PottsTableState::Abstained(_) => None,
            PottsTableState::Solved(m) => {
                Some((m.regime(), m.active_cols(), m.pseudocount_lambda()))
            }
            PottsTableState::DeferredFromWire(deferred) => {
                if let Some(outcome) = deferred.resolved.get() {
                    outcome
                        .model
                        .as_ref()
                        .map(|m| (m.regime(), m.active_cols(), m.pseudocount_lambda()))
                } else {
                    deferred.regime.is_solved().then_some((
                        deferred.regime,
                        deferred.active_cols.as_slice(),
                        deferred.pseudocount_lambda,
                    ))
                }
            }
        }
    }

    /// Returns the top APC-corrected Frobenius-norm direct-coupling pairs `(col_i, col_j)`
    /// satisfying `|col_j - col_i| >= min_seq_sep` when Potts solved cleanly (`Vec::new()` otherwise).
    #[must_use]
    pub fn top_potts_direct_couplings(
        &self,
        min_seq_sep: usize,
        top_k: usize,
    ) -> Vec<PottsDirectCouplingPair> {
        self.potts_model()
            .map_or_else(Vec::new, |m| m.top_direct_couplings(min_seq_sep, top_k))
    }

    /// Fits a clean-room CPU Potts (`mfDCA` / `GaussDCA`) direct-coupling model from a flat
    /// `n_rows × L` MSA matrix aligned with `self.sampled_rows` (`INV-POTTS-MFDCA-1..6`),
    /// upgrading `epistasis_report.top_couplings` direct-contact ranking when solved.
    #[must_use]
    pub fn with_potts_from_flat_msa(
        mut self,
        flat_msa: &[u8],
        n_rows: usize,
        top_k_budget: usize,
        cfg: PottsSolverConfig,
    ) -> Self {
        if n_rows != usize::from(self.sampled_rows) || n_rows > MAX_EPISTASIS_SAMPLED_ROWS {
            self.potts_state = PottsTableState::Abstained(PottsSolverRegime::AbstainedLowNeff);
            return self;
        }
        let outcome = solve_potts_from_flat_msa(
            flat_msa,
            n_rows,
            self.centroid_residues.len(),
            self.effective_neff,
            cfg,
        );
        self.apply_potts_solve_outcome(outcome, top_k_budget);
        self
    }

    /// Fits a clean-room CPU Potts (`mfDCA` / `GaussDCA`) direct-coupling model directly from
    /// hoisted `col_residue_masks` (`<= 64 KiB` active-column unpack, `INV-POTTS-MFDCA-1..6`),
    /// upgrading `epistasis_report.top_couplings` direct-contact ranking when solved.
    #[must_use]
    pub fn with_potts_from_bitmasks(mut self, top_k_budget: usize, cfg: PottsSolverConfig) -> Self {
        let outcome = solve_potts_from_bitmasks(
            &self.col_residue_masks,
            usize::from(self.sampled_rows),
            self.effective_neff,
            None,
            cfg,
        );
        self.apply_potts_solve_outcome(outcome, top_k_budget);
        self
    }

    fn apply_potts_solve_outcome(&mut self, outcome: PottsSolveOutcome, top_k_budget: usize) {
        match outcome.model {
            Some(model) => {
                self.potts_state = PottsTableState::Solved(Box::new(model));
                self.upgrade_epistasis_report_with_potts(top_k_budget);
            }
            None => {
                self.potts_state = PottsTableState::Abstained(outcome.regime);
            }
        }
    }

    /// Upgrades `self.epistasis_report.top_couplings` (in `Centroid` frame) to rank active pairs
    /// strictly by descending Potts $F_{ij}^{\text{APC}}$ while computing exact `raw_mi_bits` and
    /// `mi_apc_bits` over the $K \le 256$ Potts active columns directly from `col_residue_masks`
    /// (independent of `ApcBackgroundState`, preserving existing `distance_angstroms` metadata).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Potts active column count K <= 256 fits cleanly in u16"
    )]
    pub fn upgrade_epistasis_report_with_potts(&mut self, top_k_budget: usize) {
        if self.epistasis_report.coordinate_frame != EpistasisCoordinateFrame::Centroid {
            return;
        }
        let Some((active_cols, ranked_frob)) = self.extract_positive_potts_frob_pairs() else {
            return;
        };
        let k = active_cols.len();
        if k < 2 || ranked_frob.is_empty() {
            return;
        }
        let mi_matrix =
            compute_damped_mi_matrix_from_bitmasks(&self.col_residue_masks, &active_cols);
        let existing_dists =
            collect_existing_coupling_distances(&self.epistasis_report.top_couplings);
        let effective_cap = if top_k_budget > 0 {
            top_k_budget
        } else {
            self.epistasis_report.top_couplings.len().max(16)
        };
        self.epistasis_report.top_couplings = build_potts_ranked_couplings(
            &active_cols,
            &ranked_frob,
            &mi_matrix,
            &existing_dists,
            effective_cap,
        );
        self.epistasis_report.active_columns = k as u16;
    }

    fn extract_positive_potts_frob_pairs(&self) -> Option<(Vec<usize>, Vec<PottsFrobPair>)> {
        let model = self.potts_model()?;
        let cols: Vec<usize> = model
            .active_cols()
            .iter()
            .map(|&c| usize::from(c))
            .collect();
        let k = cols.len();
        let mut pairs = Vec::with_capacity((k * k.saturating_sub(1)) / 2);
        for u in 0..k {
            for v in (u + 1)..k {
                if let (Some(fr), Some(fa)) = (
                    model.frob_raw_for_pair(cols[u], cols[v]),
                    model.frob_apc_for_pair(cols[u], cols[v]),
                ) && fa.is_finite()
                    && fa > 0.0
                {
                    pairs.push(PottsFrobPair {
                        u,
                        v,
                        frob_raw: fr,
                        frob_apc: fa,
                    });
                }
            }
        }
        Some((cols, pairs))
    }

    /// Returns the per-column global epistatic mutational effect slice (`&[]` under `IndependentDirichlet`).
    #[inline]
    #[must_use]
    pub fn dms_delta_e_epistatic(&self) -> &[[f32; 20]] {
        &self.dms_delta_e_epistatic
    }

    /// Atomically attaches a precomputed [`GemmeEpistasisResult`] (e.g., from bounded `20,000`-row
    /// [`super::gemme::GemmeStreamingStats`]), upgrading this table to
    /// [`EpistaticFitnessModel::GemmeTraceAndMinDist`] when column shapes match.
    #[must_use]
    pub fn with_gemme_result(mut self, gemme: GemmeEpistasisResult) -> Self {
        let c_len = self.centroid_residues.len();
        if c_len >= 2
            && gemme.t_jet.len() == c_len
            && gemme.dms_delta_e_combined.len() == c_len
            && gemme.dms_delta_e_epistatic.len() == c_len
        {
            self.fitness_model = EpistaticFitnessModel::GemmeTraceAndMinDist;
            self.dms_delta_e = gemme.dms_delta_e_combined;
            self.dms_delta_e_epistatic = gemme.dms_delta_e_epistatic;
            self.col_t_jet = gemme.t_jet;
        }
        self
    }

    /// Atomically upgrades this table to [`EpistaticFitnessModel::GemmeTraceAndMinDist`] using
    /// a row-major `n_rows × L` flat MSA under [`GemmeDistanceScope::AlignedDomainColumns`]
    /// when `INV-GEMME-VIRAL-ACTIVATION-10` preconditions hold; otherwise preserves
    /// [`EpistaticFitnessModel::IndependentDirichlet`] unchanged.
    #[must_use]
    pub fn with_gemme_from_flat_msa(self, flat_msa: &[u8], n_rows: usize) -> Self {
        self.with_gemme_from_flat_msa_with_scope(
            flat_msa,
            n_rows,
            GemmeDistanceScope::AlignedDomainColumns,
        )
    }

    /// Atomically upgrades this table to [`EpistaticFitnessModel::GemmeTraceAndMinDist`] using
    /// a row-major `n_rows × L` flat MSA with an explicit [`GemmeDistanceScope`].
    #[must_use]
    pub fn with_gemme_from_flat_msa_with_scope(
        self,
        flat_msa: &[u8],
        n_rows: usize,
        distance_scope: GemmeDistanceScope,
    ) -> Self {
        if let Some(gemme) = compute_gemme_epistasis_from_flat_msa_with_scope(
            &self.centroid_residues,
            flat_msa,
            n_rows,
            self.effective_neff,
            distance_scope,
        ) {
            self.with_gemme_result(gemme)
        } else {
            self
        }
    }

    /// Atomically upgrades this table to [`EpistaticFitnessModel::GemmeTraceAndMinDist`] by
    /// unpacking its hoisted `col_residue_masks` when `INV-GEMME-VIRAL-ACTIVATION-10` holds.
    #[must_use]
    pub fn with_gemme_from_bitmasks(self) -> Self {
        if let Some(gemme) = compute_gemme_epistasis_from_bitmasks(
            &self.centroid_residues,
            &self.col_residue_masks,
            usize::from(self.sampled_rows),
            self.effective_neff,
        ) {
            self.with_gemme_result(gemme)
        } else {
            self
        }
    }

    /// Returns the hoisted `GEMME` / `JET` evolutionary trace conservation $T_{\text{JET}}(c) \in [0, 1]$
    /// for `col_idx` when GEMME ran on this table (`None` otherwise or on non-finite entries).
    #[inline]
    #[must_use]
    pub fn column_t_jet(&self, col_idx: usize) -> Option<f32> {
        self.col_t_jet
            .get(col_idx)
            .copied()
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, 1.0))
    }

    /// Uniform occupancy-gated per-column conservation in `[0.0, 1.0]` for $8.0\text{ \AA}$ 3D
    /// conserved surface patch clustering (`PC_i`, `INV-3D-ESCOTT-PATCH-CV-1`).
    ///
    /// Enforces the mandatory outer eligibility gate (`sampled_rows >= 5`, canonical non-gap
    /// observations `>= 5`, and exact integer occupancy `canonical_obs * 2 >= sampled_rows`, i.e.,
    /// `>= 50%`) **before** selecting `T_JET` (when GEMME ran) vs. normalized Shannon
    /// [`Self::column_conservation`], returning `None` on sparse/gapped loops so they are excluded
    /// as `f32::NAN` rather than injecting un-damped `T_JET` or zero-diluting adjacent patches.
    #[must_use]
    pub fn column_patch_conservation(&self, col_idx: usize) -> Option<f32> {
        const MIN_PATCH_CANONICAL_OBS: u32 = 5;
        let sampled = u32::from(self.sampled_rows);
        if sampled < MIN_PATCH_CANONICAL_OBS {
            return None;
        }
        let masks = self.col_residue_masks.get(col_idx)?;
        let mut canonical_obs = 0u32;
        for mask in &masks[..20] {
            canonical_obs = canonical_obs.saturating_add(mask.popcnt());
        }
        if canonical_obs < MIN_PATCH_CANONICAL_OBS || canonical_obs.saturating_mul(2) < sampled {
            return None;
        }
        Some(
            self.column_t_jet(col_idx)
                .unwrap_or_else(|| self.column_conservation(col_idx)),
        )
    }

    /// Normalized Shannon evolutionary conservation `C(c) = 1 - H(c) / log2(20)` in `[0.0, 1.0]`
    /// computed directly from hoisted `col_residue_masks` (`Shannon 1948`; `ESCOTT`, Tekpinar et al.
    /// 2024; `HotspotQuadrant` parity, `INV-DMS-ADAPTIVE-MSA-MPNN-1`).
    ///
    /// Fails closed to `0.0` when fewer than `5` canonical amino-acid observations exist in `col_idx`.
    #[must_use]
    pub fn column_conservation(&self, col_idx: usize) -> f32 {
        const MIN_CANONICAL_OBS: u32 = 5;
        let Some(masks) = self.col_residue_masks.get(col_idx) else {
            return 0.0;
        };
        let mut counts = [0u32; 20];
        let mut total = 0u32;
        for (slot, mask) in counts.iter_mut().zip(masks[..20].iter()) {
            let c = mask.popcnt();
            *slot = c;
            total = total.saturating_add(c);
        }
        if total < MIN_CANONICAL_OBS {
            return 0.0;
        }
        let inv_n = 1.0_f32 / (total as f32);
        let mut entropy_bits = 0.0_f32;
        for &c in &counts {
            if c > 0 {
                let p = (c as f32) * inv_n;
                entropy_bits -= p * p.log2();
            }
        }
        (1.0 - entropy_bits / crate::blosum::LOG2_20_BITS).clamp(0.0, 1.0)
    }

    /// Recomputes the derived `contact_3d_majority_covered` cache in $O(L)$
    /// (`INV-KI08-CONTACT3D-IDR-GATE-2`). Called across `with_contacts_3d`, `decode_wire_bytes`,
    /// `clear_apc_background`, and `ensure_apc_background_computed` so direct `gating_mode` /
    /// `contacts_3d` mutations stay 100% synchronized without modifying `pvault-query`.
    #[inline]
    pub(super) fn refresh_contact_3d_majority_covered(&mut self) {
        let c_len = self.centroid_residues.len();
        self.contact_3d_majority_covered = self.gating_mode == EpistasisGatingMode::Contact3dGated
            && c_len > 0
            && self
                .contacts_3d
                .as_ref()
                .is_some_and(|csr| csr.count_contacting_cols(c_len).saturating_mul(2) >= c_len);
    }

    /// Returns `true` iff `col_idx` is an unmodeled zero-contact column whose long-range global
    /// epistatic penalty is gated to `0.0` under majority-covered [`EpistasisGatingMode::Contact3dGated`]
    /// (`INV-KI08-CONTACT3D-IDR-GATE-2`).
    #[inline]
    #[must_use]
    pub fn is_col_epistasis_contact3d_gated_out(&self, col_idx: usize) -> bool {
        self.gating_mode == EpistasisGatingMode::Contact3dGated
            && self.contact_3d_majority_covered
            && !self
                .contacts_3d
                .as_ref()
                .is_some_and(|csr| csr.has_contacts(col_idx))
    }

    /// Returns pure ungated `(raw_indep, raw_epi)` for substituting `centroid_residues[col_idx] -> aa`
    /// satisfying `raw_indep + raw_epi == dms_delta_e[col_idx][idx]` unconditionally
    /// (`INV-KI08-CONTACT3D-IDR-GATE-2`, used by coverage-invariant `estimate_table_gemme_w_epi`).
    #[inline]
    #[must_use]
    pub(super) fn raw_site_delta_e_parts(&self, col_idx: usize, aa: Residue) -> (f32, f32) {
        let Some(&centroid_aa) = self.centroid_residues.get(col_idx) else {
            return (0.0, 0.0);
        };
        if aa == centroid_aa {
            return (0.0, 0.0);
        }
        let Some(idx) = canonical_aa_index(aa) else {
            return (0.0, 0.0);
        };
        let total = self.dms_delta_e.get(col_idx).map_or(0.0, |row| row[idx]);
        let epi = self
            .dms_delta_e_epistatic
            .get(col_idx)
            .map_or(0.0, |row| row[idx]);
        (total - epi, epi)
    }

    /// Returns contact-gated `(site_indep, site_epi)` for substituting `centroid_residues[col_idx] -> aa`
    /// in $O(1)$ (`(0.0, 0.0)` on WT/non-canonical; `site_epi == 0.0` on unmodeled zero-contact
    /// columns under majority-covered `Contact3dGated`, `INV-KI08-CONTACT3D-IDR-GATE-2`).
    #[inline]
    #[must_use]
    pub(super) fn site_delta_e_parts(&self, col_idx: usize, aa: Residue) -> (f32, f32) {
        let (indep, raw_epi) = self.raw_site_delta_e_parts(col_idx, aa);
        let epi = if self.is_col_epistasis_contact3d_gated_out(col_idx) {
            0.0
        } else {
            raw_epi
        };
        (indep, epi)
    }

    /// Returns the encapsulated [`ApcBackgroundState`].
    #[inline]
    #[must_use]
    pub const fn apc_background(&self) -> &ApcBackgroundState {
        &self.apc_background
    }

    /// Returns the positive-`MI_APC` coupled-pair CSR when APC background is materialized.
    #[inline]
    #[must_use]
    pub const fn apc_coupled_pairs(&self) -> Option<&HoistedColumn3dContacts> {
        match &self.apc_background {
            ApcBackgroundState::Computed {
                apc_coupled_pairs, ..
            } => apc_coupled_pairs.as_ref(),
            ApcBackgroundState::Uncomputed => None,
        }
    }

    /// Returns per-column APC marginal MI values (`&[]` when [`ApcBackgroundState::Uncomputed`]).
    #[inline]
    #[must_use]
    pub fn col_apc_marginal(&self) -> &[f32] {
        match &self.apc_background {
            ApcBackgroundState::Computed {
                col_apc_marginal, ..
            } => col_apc_marginal.as_slice(),
            ApcBackgroundState::Uncomputed => &[],
        }
    }

    /// Returns mean APC mutual information (`0.0` when [`ApcBackgroundState::Uncomputed`]).
    #[inline]
    #[must_use]
    pub const fn mean_apc_mi(&self) -> f32 {
        match &self.apc_background {
            ApcBackgroundState::Computed { mean_apc_mi, .. } => *mean_apc_mi,
            ApcBackgroundState::Uncomputed => 0.0,
        }
    }

    /// Clears encapsulated APC background state to [`ApcBackgroundState::Uncomputed`] and
    /// synchronizes `contact_3d_majority_covered` (`INV-KI08-CONTACT3D-IDR-GATE-2`).
    #[inline]
    pub fn clear_apc_background(&mut self) {
        self.apc_background = ApcBackgroundState::Uncomputed;
        self.apc_coupled_mi_bits = ApcEdgeMiCache(None);
        self.refresh_contact_3d_majority_covered();
    }

    /// Enforces the canonical [`ApcBackgroundState`] bijection (`INV-PERF-APC-1`) and
    /// synchronizes `contact_3d_majority_covered` (`INV-KI08-CONTACT3D-IDR-GATE-2`):
    /// - Clears APC state to `Uncomputed` if `Contact3dGated` or `effective_neff < 64.0`.
    /// - Materializes APC marginals and coupled-pair CSR iff `ApcBackgroundCorrected` and
    ///   `effective_neff >= 64.0` and currently `Uncomputed`.
    pub fn ensure_apc_background_computed(&mut self) {
        self.refresh_contact_3d_majority_covered();
        if self.gating_mode == EpistasisGatingMode::Contact3dGated
            || self.effective_neff < MIN_EPISTASIS_PAIRWISE_NEFF
        {
            self.apc_background = ApcBackgroundState::Uncomputed;
            self.apc_coupled_mi_bits = ApcEdgeMiCache(None);
            return;
        }
        if matches!(self.apc_background, ApcBackgroundState::Uncomputed) {
            let apc = compute_apc_marginals_and_weighted_coupled_pairs_from_bitmasks(
                &self.col_residue_masks,
            );
            self.apc_background = ApcBackgroundState::Computed {
                col_apc_marginal: apc.col_apc_marginal,
                mean_apc_mi: apc.mean_apc_mi,
                apc_coupled_pairs: apc.apc_coupled_pairs,
            };
            self.apc_coupled_mi_bits = ApcEdgeMiCache(apc.apc_coupled_mi_bits);
        }
    }

    /// Sets the effective MSA depth (`effective_neff`, clamped to `>= 0.0` when finite, else `0.0`),
    /// recomputing `col_indel_profile` (`INV-EPISTASIS-HMM-INDEL-1`, `INV-S3A-3`) using retained
    /// empirical `col_ins_counts`, enforcing the bidirectional [`ApcBackgroundState`] bijection
    /// (`INV-PERF-APC-1`), and downgrading any Potts state cleanly when `effective_neff < 64.0`.
    #[must_use]
    pub fn with_effective_neff(mut self, effective_neff: f32) -> Self {
        self.effective_neff = sanitize_effective_neff(effective_neff);
        if self.effective_neff < MIN_EPISTASIS_PAIRWISE_NEFF {
            self.potts_state = PottsTableState::Abstained(PottsSolverRegime::AbstainedLowNeff);
        } else {
            match &mut self.potts_state {
                PottsTableState::Solved(model) => {
                    model.set_coupling_shrinkage(self.effective_neff);
                }
                PottsTableState::DeferredFromWire(deferred) => {
                    deferred.resolved = std::sync::OnceLock::new();
                }
                PottsTableState::Abstained(_) => {}
            }
        }
        self.col_indel_profile = hoist_column_indel_profiles(
            &self.centroid_residues,
            &self.col_residue_masks,
            &self.col_ins_counts,
            self.sampled_rows,
            self.effective_neff,
        );
        self.ensure_apc_background_computed();
        self
    }

    /// Attaches empirical per-column MSA internal insertion counts (`INV-S3A-3`), normalizing
    /// counts against `sampled_rows` and recomputing `col_indel_profile` in `O(L)`.
    #[must_use]
    pub fn with_column_insertion_counts(
        mut self,
        col_ins_counts: Vec<ColumnInsertionCounts>,
    ) -> Self {
        self.col_ins_counts = normalize_column_insertion_counts(
            col_ins_counts,
            self.centroid_residues.len(),
            self.sampled_rows,
        );
        self.col_indel_profile = hoist_column_indel_profiles(
            &self.centroid_residues,
            &self.col_residue_masks,
            &self.col_ins_counts,
            self.sampled_rows,
            self.effective_neff,
        );
        self
    }

    /// Returns the empirical per-column MSA internal insertion counts (`&[]` when all zero).
    #[inline]
    #[must_use]
    pub fn column_insertion_counts(&self) -> &[ColumnInsertionCounts] {
        &self.col_ins_counts
    }

    /// Returns the per-column Durbin et al. (1998) profile-HMM occupancy, transition, and
    /// relative-entropy lookup table (`INV-EPISTASIS-HMM-INDEL-1`).
    #[inline]
    #[must_use]
    pub fn column_indel_profiles(&self) -> &[ColumnIndelProfile] {
        &self.col_indel_profile
    }

    /// Attaches an optional 3D $C_\alpha - C_\alpha \le 12.0\text{ \AA}$ contact CSR, enforcing
    /// the bidirectional [`ApcBackgroundState`] bijection (`INV-PERF-APC-1`):
    /// - Non-empty 3D contacts upgrade `gating_mode` to `Contact3dGated` and clear APC state.
    /// - `None` or an empty contact CSR sets `ApcBackgroundCorrected` and immediately materializes
    ///   APC state when `effective_neff >= 64.0`.
    #[must_use]
    pub fn with_contacts_3d(mut self, contacts_3d: Option<HoistedColumn3dContacts>) -> Self {
        let has_3d = contacts_3d
            .as_ref()
            .is_some_and(|c| !c.neighbors.is_empty());
        self.gating_mode = if has_3d {
            EpistasisGatingMode::Contact3dGated
        } else {
            EpistasisGatingMode::ApcBackgroundCorrected
        };
        self.contacts_3d = contacts_3d;
        self.ensure_apc_background_computed();
        self
    }

    /// Returns a slice over the internal `L × 21` [`SampledRowBitmask`] table.
    #[inline]
    #[must_use]
    pub fn column_residue_masks(&self) -> &[[SampledRowBitmask; 21]] {
        &self.col_residue_masks
    }

    /// Returns the `SampledRowBitmask` at `(col_idx, slot)` (`0..20` canonical amino acids, `20` = non-gap mask).
    #[inline]
    #[must_use]
    pub fn column_bitmask(&self, col_idx: usize, slot: usize) -> SampledRowBitmask {
        self.col_residue_masks
            .get(col_idx)
            .and_then(|arr| arr.get(slot))
            .copied()
            .unwrap_or_default()
    }

    /// Total byte footprint of the hoisted `L × 21` bitmask table (`2,688 B` per column).
    #[inline]
    #[must_use]
    pub const fn bitmask_table_bytes(&self) -> usize {
        self.col_residue_masks.len() * core::mem::size_of::<[SampledRowBitmask; 21]>()
    }

    /// Returns `true` if `col_a` and `col_b` are spatially coupled under [`EpistasisGatingMode::Contact3dGated`]
    /// or positively APC-coupled (`mi_apc_bits >= 0.05`, `|i - j| >= 3`) under
    /// [`EpistasisGatingMode::ApcBackgroundCorrected`].
    #[inline]
    #[must_use]
    pub fn are_columns_coupled_3d(&self, col_a: usize, col_b: usize) -> bool {
        if col_a == col_b {
            return false;
        }
        match self.gating_mode {
            EpistasisGatingMode::Contact3dGated => self
                .contacts_3d
                .as_ref()
                .is_some_and(|csr| csr.are_contacting(col_a, col_b)),
            EpistasisGatingMode::ApcBackgroundCorrected => self
                .apc_coupled_pairs()
                .is_some_and(|csr| csr.are_contacting(col_a, col_b)),
        }
    }

    /// Projects `construct_residues` onto `self.centroid_residues` via certified [`FrameProjection`]
    /// (`O(L)` direct copy on `ExactIdentity` / `UngappedSubstitutions`, Gotoh / unique-substring alignment otherwise).
    #[must_use]
    pub fn project_construct_to_centroid(
        &self,
        construct_residues: &[Residue],
    ) -> Vec<Option<Residue>> {
        let c_len = self.centroid_residues.len();
        let mut construct_at_col: Vec<Option<Residue>> = vec![None; c_len];
        if c_len == 0 || construct_residues.is_empty() {
            return construct_at_col;
        }
        let proj = FrameProjection::<Construct, CentroidCol>::build(
            construct_residues,
            &self.centroid_residues,
        );
        if proj.is_one_to_one() {
            for (c, &r) in construct_residues.iter().enumerate().take(c_len) {
                construct_at_col[c] = Some(r);
            }
        } else {
            for (c_idx, slot) in construct_at_col.iter_mut().enumerate() {
                *slot = proj
                    .project_back_raw_0based(c_idx)
                    .and_then(|c_pos| construct_residues.get(c_pos.as_usize()).copied());
            }
        }
        construct_at_col
    }

    /// Evaluates a single candidate construct against the hoisted table with zero `.pvpack` I/O
    /// under [`AlignmentFrameMode::Global`].
    #[must_use]
    pub fn evaluate_construct_residues(
        &self,
        construct_residues: &[Residue],
    ) -> ConstructFitnessSummary {
        self.evaluate_construct_residues_with_mode(construct_residues, AlignmentFrameMode::Global)
    }

    /// Evaluates a single candidate construct under Durbin et al. (1998) Ch. 5 glocal entry/exit
    /// transitions ([`AlignmentFrameMode::GlocalDomainOverhang`], `INV-D2-GLOCAL-HMM-AND-CORE-DEL-7`):
    /// when `aligned_positions >= GLOCAL_MIN_DOMAIN_LEN` (`50 aa`), external terminal overhangs
    /// strictly outside `[first_aligned_col..=last_aligned_col]` (e.g., an Fc domain on full-length
    /// `IgG1` when auditing a `Fab VH` construct) incur zero terminal-gap penalty, while internal
    /// deletions strictly inside `(first_aligned_col..last_aligned_col)` pay full Durbin affine
    /// deletion log-odds.
    #[must_use]
    pub fn evaluate_construct_residues_glocal(
        &self,
        construct_residues: &[Residue],
    ) -> ConstructFitnessSummary {
        self.evaluate_construct_residues_with_mode(
            construct_residues,
            AlignmentFrameMode::GlocalDomainOverhang,
        )
    }

    /// Evaluates a single candidate construct against the hoisted table under an explicit
    /// [`AlignmentFrameMode`].
    #[must_use]
    pub fn evaluate_construct_residues_with_mode(
        &self,
        construct_residues: &[Residue],
        mode: AlignmentFrameMode,
    ) -> ConstructFitnessSummary {
        self.evaluate_construct_residues_with_mode_and_3d(construct_residues, mode, None)
    }

    /// Evaluates a single candidate construct against the hoisted table under an explicit
    /// [`AlignmentFrameMode`] and optional 3D structural indel context (`INV-INDEL-3D-PHYSICS-1`).
    #[must_use]
    pub fn evaluate_construct_residues_with_mode_and_3d(
        &self,
        construct_residues: &[Residue],
        mode: AlignmentFrameMode,
        indel_3d: Option<Indel3dContext<'_>>,
    ) -> ConstructFitnessSummary {
        let c_len = self.centroid_residues.len();
        if c_len == 0 || construct_residues.is_empty() || self.dms_delta_e.len() != c_len {
            return ConstructFitnessSummary::default();
        }
        let scope = match mode {
            AlignmentFrameMode::Global => DeletionFrameScope::Global,
            AlignmentFrameMode::GlocalDomainOverhang => DeletionFrameScope::SelfGlocal,
        };
        let scan =
            self.scan_construct_mutations_with_3d(construct_residues, scope, 0, None, indel_3d);
        Self::finalize_construct_fitness_summary(&scan)
    }

    /// Computes the aligned centroid column envelope `(first_col, last_col)` of `construct_residues`
    /// when at least [`GLOCAL_MIN_DOMAIN_LEN`] (`50`) positions align AND aligned identity to the
    /// centroid meets [`MIN_BATCH_PARENT_CLADE_BRIDGE_PCT`] (`15.0%`), suitable as a chunk-invariant
    /// `reference_envelope` for [`Self::evaluate_construct_batch_with_options`] (`INV-W3A-3`).
    #[must_use]
    pub fn aligned_centroid_envelope(
        &self,
        construct_residues: &[Residue],
    ) -> Option<(usize, usize)> {
        let c_len = self.centroid_residues.len();
        if c_len == 0 || construct_residues.is_empty() {
            return None;
        }
        let (stripped, _) =
            strip_non_homologous_terminal_cassette(construct_residues, &self.centroid_residues);
        let proj =
            FrameProjection::<Construct, CentroidCol>::build(stripped, &self.centroid_residues);
        if proj.is_one_to_one() {
            let n = stripped.len().min(c_len);
            if n < usize::from(GLOCAL_MIN_DOMAIN_LEN) {
                return None;
            }
            let exact = stripped
                .iter()
                .zip(self.centroid_residues.iter())
                .take(n)
                .filter(|&(a, b)| a == b)
                .count();
            return (pct_id_from_counts(exact, n) >= MIN_BATCH_PARENT_CLADE_BRIDGE_PCT)
                .then_some((0, n - 1));
        }
        let mut first: Option<usize> = None;
        let mut last: Option<usize> = None;
        let mut aligned = 0usize;
        let mut exact = 0usize;
        for (c_idx, &c_res) in self.centroid_residues.iter().enumerate().take(c_len) {
            if let Some(q_pos) = proj.project_back_raw_0based(c_idx)
                && let Some(&q_aa) = stripped.get(q_pos.as_usize())
            {
                aligned += 1;
                if q_aa == c_res {
                    exact += 1;
                }
                first.get_or_insert(c_idx);
                last = Some(c_idx);
            }
        }
        if aligned >= usize::from(GLOCAL_MIN_DOMAIN_LEN)
            && pct_id_from_counts(exact, aligned) >= MIN_BATCH_PARENT_CLADE_BRIDGE_PCT
        {
            first.zip(last)
        } else {
            None
        }
    }

    /// Evaluates a construct already projected onto centroid columns (`construct_at_col.len() == centroid_len`)
    /// using the exact same mutation-scanning and pairwise-epistasis kernel as [`Self::evaluate_construct_residues`]
    /// without repeating `FrameProjection` alignment.
    #[must_use]
    pub fn evaluate_preprojected_construct(
        &self,
        construct_at_col: &[Option<Residue>],
    ) -> ConstructFitnessSummary {
        self.evaluate_preprojected_construct_with_insertions(construct_at_col, &[])
    }

    fn evaluate_preprojected_construct_with_insertions(
        &self,
        construct_at_col: &[Option<Residue>],
        insertions: &[IndelRunSpan],
    ) -> ConstructFitnessSummary {
        let c_len = self.centroid_residues.len();
        if c_len == 0 || construct_at_col.len() != c_len || self.dms_delta_e.len() != c_len {
            return ConstructFitnessSummary::default();
        }
        let scan = self.collect_mutated_sites_with_insertions(construct_at_col, insertions);
        Self::finalize_construct_fitness_summary(&scan)
    }

    /// Evaluates `construct_residues` anchored relative to a high-identity cluster member
    /// `parent_residues` using the additive Potts/EVmutation state function
    /// $\Delta E(\sigma_{\text{mut}} \mid \sigma_{\text{parent}}) = E(\sigma_{\text{mut}}) - E(\sigma_{\text{parent}})$
    /// (`Hopf et al. 2017`; `INV-W4A-1`, `INV-W4A-3`), with zero MSA re-hoisting.
    #[must_use]
    pub fn evaluate_construct_relative_to_parent_glocal(
        &self,
        construct_residues: &[Residue],
        parent_residues: &[Residue],
    ) -> ConstructFitnessSummary {
        self.evaluate_construct_relative_to_parent_glocal_with_3d(
            construct_residues,
            parent_residues,
            None,
        )
    }

    /// Evaluates `construct_residues` anchored relative to `parent_residues` with optional
    /// 3D-aware indel physics and Boltzmann register marginalization (`INV-INDEL-3D-PHYSICS-1`).
    #[must_use]
    pub fn evaluate_construct_relative_to_parent_glocal_with_3d(
        &self,
        construct_residues: &[Residue],
        parent_residues: &[Residue],
        indel_3d: Option<Indel3dContext<'_>>,
    ) -> ConstructFitnessSummary {
        let c_len = self.centroid_residues.len();
        if c_len == 0
            || construct_residues.is_empty()
            || parent_residues.is_empty()
            || self.dms_delta_e.len() != c_len
        {
            return ConstructFitnessSummary::default();
        }
        if construct_residues == parent_residues {
            return ConstructFitnessSummary {
                mutated_positions: 0,
                delta_e_indep: 0.0,
                delta_e_epistatic: 0.0,
                delta_e_total: 0.0,
                effect_class: Some(MutationalEffectClass::NearlyNeutral),
                reference_accession: None,
                reference_pct_id: 100.0,
                mpnn_3d_delta_e: None,
                fitness_source: Some(FitnessSource::MsaOnly),
                fitness_scope: None,
                unscored_out_of_domain_positions: Vec::new(),
            };
        }
        let pair_id =
            compute_pairwise_indel_consistent_identity(construct_residues, parent_residues);
        if pair_id.alignment_denominator() == 0 {
            return ConstructFitnessSummary::default();
        }
        let reference_pct_id = pair_id.pct_id_rounded_1dp();
        let min_len = construct_residues.len().min(parent_residues.len());
        if pair_id.total_mutated_positions == 0 && usize::from(pair_id.aligned_positions) == min_len
        {
            return ConstructFitnessSummary {
                mutated_positions: 0,
                delta_e_indep: 0.0,
                delta_e_epistatic: 0.0,
                delta_e_total: 0.0,
                effect_class: Some(MutationalEffectClass::NearlyNeutral),
                reference_accession: None,
                reference_pct_id,
                mpnn_3d_delta_e: None,
                fitness_source: Some(FitnessSource::MsaOnly),
                fitness_scope: None,
                unscored_out_of_domain_positions: Vec::new(),
            };
        }
        let parent_proj = FrameProjection::<Construct, CentroidCol>::build(
            parent_residues,
            &self.centroid_residues,
        );
        let parent_projected =
            extract_projected_columns_and_insertions(&parent_proj, parent_residues, c_len, 0);
        let parent_at_col = parent_projected.residues_at_col.as_slice();
        let parent_scan = self.collect_mutated_sites_with_context(
            parent_at_col,
            Some(&parent_projected.construct_pos_at_col),
            &parent_projected.insertions,
            IndelScanContext {
                construct_residues: parent_residues,
                parent_at_col: Some(parent_at_col),
                scope: DeletionFrameScope::SelfGlocal,
                deletion_policy: BatchDeletionPolicy::default(),
                indel_3d,
            },
        );
        let mut_scan = self.scan_construct_mutations_with_3d(
            construct_residues,
            DeletionFrameScope::SelfGlocal,
            0,
            Some(parent_at_col),
            indel_3d,
        );
        let delta_e_indep = mut_scan.delta_e_indep - parent_scan.delta_e_indep;
        let delta_e_epistatic = mut_scan.delta_e_epistatic - parent_scan.delta_e_epistatic;
        let delta_e_total = delta_e_indep + delta_e_epistatic;
        ConstructFitnessSummary {
            mutated_positions: pair_id.total_mutated_positions,
            delta_e_indep,
            delta_e_epistatic,
            delta_e_total,
            effect_class: (pair_id.alignment_denominator() > 0)
                .then(|| MutationalEffectClass::from_delta_e_and_mpnn(delta_e_total, None, false)),
            reference_accession: None,
            reference_pct_id,
            mpnn_3d_delta_e: None,
            fitness_source: Some(FitnessSource::MsaOnly),
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
        }
    }

    fn finalize_construct_fitness_summary(scan: &MutatedSitesScan) -> ConstructFitnessSummary {
        let alignment_denom = scan.alignment_denominator();
        let reference_pct_id = if alignment_denom == 0 {
            0.0
        } else {
            ((f32::from(scan.exact_matches) * 100.0 / f32::from(alignment_denom)) * 10.0).round()
                / 10.0
        };
        if scan.total_mutated_positions == 0
            && scan.delta_e_indep == 0.0
            && scan.delta_e_epistatic == 0.0
        {
            return ConstructFitnessSummary {
                effect_class: (scan.aligned_positions > 0)
                    .then_some(MutationalEffectClass::NearlyNeutral),
                reference_pct_id,
                fitness_source: (scan.aligned_positions > 0).then_some(FitnessSource::MsaOnly),
                ..ConstructFitnessSummary::default()
            };
        }
        let delta_e_total = scan.delta_e_indep + scan.delta_e_epistatic;
        ConstructFitnessSummary {
            mutated_positions: scan.total_mutated_positions,
            delta_e_indep: scan.delta_e_indep,
            delta_e_epistatic: scan.delta_e_epistatic,
            delta_e_total,
            effect_class: Some(MutationalEffectClass::from_delta_e_and_mpnn(
                delta_e_total,
                None,
                false,
            )),
            reference_accession: None,
            reference_pct_id,
            mpnn_3d_delta_e: None,
            fitness_source: Some(FitnessSource::MsaOnly),
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
        }
    }

    /// Hoists a wild-type construct's `FrameProjection` once so thousands of DMS single/multi-mutant
    /// variants can be scored relative to WT in $O(d)$ (`O(1)` for single mutants) with exact
    /// algebraic equivalence to `evaluate_construct_residues(variant) - evaluate_construct_residues(wt)`.
    #[must_use]
    pub fn prepare_wt_epistasis_context(
        &self,
        wt_residues: &[Residue],
    ) -> HoistedWtEpistasisContext {
        let c_len = self.centroid_residues.len();
        let wt_len = wt_residues.len();
        if c_len == 0 || wt_len == 0 || self.dms_delta_e.len() != c_len {
            return HoistedWtEpistasisContext::empty(wt_len, c_len);
        }
        let proj =
            FrameProjection::<Construct, CentroidCol>::build(wt_residues, &self.centroid_residues);
        let mut wt_at_col = vec![None; c_len];
        let mut construct_to_col = vec![None; wt_len];
        let mut wt_insertions = Vec::new();
        if proj.is_one_to_one() {
            let n = wt_len.min(c_len);
            for (idx, &res) in wt_residues.iter().enumerate().take(n) {
                wt_at_col[idx] = Some(res);
                construct_to_col[idx] = Some(idx);
            }
        } else {
            let projected = extract_projected_columns_and_insertions(&proj, wt_residues, c_len, 0);
            wt_at_col = projected.residues_at_col;
            wt_insertions = projected.insertions;
            for c_idx in 0..c_len {
                if let Some(q_pos) = proj.project_back_raw_0based(c_idx)
                    && let Some(m) = construct_to_col.get_mut(q_pos.as_usize())
                {
                    *m = Some(c_idx);
                }
            }
        }
        let wt_scan = self.collect_mutated_sites_with_insertions(&wt_at_col, &wt_insertions);
        let wt_summary = Self::finalize_construct_fitness_summary(&wt_scan);
        HoistedWtEpistasisContext {
            wt_at_col,
            construct_to_col,
            wt_summary,
        }
    }

    /// Returns the hoisted global epistatic mutational effect at `(col_idx, cand_aa)`
    /// (`0.0` under `IndependentDirichlet` or WT/non-canonical identity; GEMME $\Delta E_{\text{epi}}$
    /// under `GemmeTraceAndMinDist`).
    #[must_use]
    pub fn evaluate_single_mutation_epistasis(
        &self,
        _construct_residues: &[Residue],
        col_idx: usize,
        cand_aa: Residue,
    ) -> f32 {
        self.site_delta_e_parts(col_idx, cand_aa).1
    }

    /// Returns per-column signed net GEMME acceptability deltas for construct-level mutation
    /// gating (`[0.0; 20]` per column under `IndependentDirichlet`; signed canonical Eq. 8
    /// combined GEMME `dms_delta_e`, rebased per aligned column to `construct_residues`, under
    /// `GemmeTraceAndMinDist`).
    ///
    /// Rebasing the signed combined GEMME landscape (`0.40 * T_JET * PE_Ind + 0.60 * T_JET * PE_Epi`)
    /// preserves positive/neutral acceptability (`>= -0.25`) on close-homolog consensus reversions
    /// while vetoing (`< -0.25`) frequent mutations observed only in epistatically incompatible
    /// distant clades, without mutating raw non-positive `dms_delta_e_epistatic()` or `PVEP` v5.
    #[must_use]
    pub fn evaluate_all_column_epistasis_for_construct(
        &self,
        construct_residues: &[Residue],
    ) -> Vec<[f32; 20]> {
        let c_len = self.centroid_residues.len();
        if self.fitness_model != EpistaticFitnessModel::GemmeTraceAndMinDist
            || self.dms_delta_e.len() != c_len
        {
            return vec![[0.0f32; 20]; c_len];
        }
        let mut out = self.dms_delta_e.clone();
        if self.gating_mode == EpistasisGatingMode::Contact3dGated
            && self.contact_3d_majority_covered
            && self.dms_delta_e_epistatic.len() == c_len
        {
            for (c_col, row) in out.iter_mut().enumerate() {
                if self.is_col_epistasis_contact3d_gated_out(c_col) {
                    let epi_row = &self.dms_delta_e_epistatic[c_col];
                    for (slot, &epi_v) in row.iter_mut().zip(epi_row.iter()) {
                        if slot.is_finite() && epi_v.is_finite() {
                            *slot -= epi_v;
                        }
                    }
                }
            }
        }
        if construct_residues.is_empty() || construct_residues == self.centroid_residues.as_slice()
        {
            return out;
        }
        let proj = FrameProjection::<Construct, CentroidCol>::build(
            construct_residues,
            &self.centroid_residues,
        );
        for (c_col, row) in out.iter_mut().enumerate() {
            let Some(q_pos) = proj.project_back_raw_0based(c_col) else {
                continue;
            };
            let Some(wt_idx) = construct_residues
                .get(q_pos.as_usize())
                .copied()
                .and_then(canonical_aa_index)
            else {
                continue;
            };
            let wt_val = row[wt_idx];
            if !wt_val.is_finite() || wt_val == 0.0 {
                continue;
            }
            for slot in row.iter_mut() {
                if slot.is_finite() {
                    *slot -= wt_val;
                }
            }
            row[wt_idx] = 0.0;
        }
        out
    }

    /// Scores a batch of `1..=128` candidate construct sequences against the hoisted table in a single pass
    /// under [`BatchParentPolicy::Auto`] and returns a deterministic leaderboard sorted with aligned
    /// candidates first (descending `composite_score`) and unaligned outliers strictly last (`INV-W3A-3`).
    pub fn evaluate_construct_batch(
        &self,
        construct_seqs: &[String],
    ) -> anyhow::Result<BatchEvalResult> {
        self.evaluate_construct_batch_with_options(construct_seqs, BatchEvalOptions::default())
    }

    /// Scores a batch of `1..=128` candidate construct sequences against the hoisted table using an
    /// optional fixed primary-construct `reference_envelope = Some((first_col, last_col))`
    /// (`INV-D2-GLOCAL-HMM-AND-CORE-DEL-7`, `INV-W3A-3`).
    pub fn evaluate_construct_batch_with_reference_envelope(
        &self,
        construct_seqs: &[String],
        reference_envelope: Option<(usize, usize)>,
    ) -> anyhow::Result<BatchEvalResult> {
        self.evaluate_construct_batch_with_options(
            construct_seqs,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::Auto,
                reference_envelope,
                ..BatchEvalOptions::default()
            },
        )
    }

    /// Prepares a reusable, `Send + Sync` [`PreparedBatchEvaluator`] hoisting parent alignment,
    /// MPNN fusion coefficients, and bounded (`<= 8.5 MiB`) [`ParentGotohCheckpointCache`]
    /// checkpoints once across all candidates or streaming chunks (`INV-BATCH-EVAL-FASTPATH-1..3`).
    #[must_use]
    pub fn prepare_batch_evaluator<'a>(
        &'a self,
        opts: BatchEvalOptions<'a>,
    ) -> PreparedBatchEvaluator<'a> {
        let c_len = self.centroid_residues.len();
        let min_aligned_cols_global = min_batch_aligned_cols(c_len);
        let hoisted_mpnn_coeffs = opts
            .mpnn_context
            .map(|mpnn| self.hoist_batch_mpnn_col_coeffs(mpnn));
        let ResolvedBatchParent {
            validated_parent,
            parent_projection,
            parent_raw_residues,
            parent_stripped,
            effective_policy,
            effective_env,
        } = self.resolve_batch_parent_and_envelope(
            &opts,
            min_aligned_cols_global,
            hoisted_mpnn_coeffs.as_deref(),
        );

        let (scope, ref_span_len) = match effective_env {
            Some((first, last))
                if last >= first && last - first + 1 >= usize::from(GLOCAL_MIN_DOMAIN_LEN) =>
            {
                (
                    DeletionFrameScope::FixedReferenceEnvelope(first, last),
                    last - first + 1,
                )
            }
            _ => (DeletionFrameScope::Global, c_len),
        };
        let min_aligned_cols = min_batch_aligned_cols(ref_span_len);
        let deletion_policy = BatchDeletionPolicy {
            parent_folded_core_cols: opts.parent_folded_core_cols,
        };
        let initiator_col = validated_parent
            .as_ref()
            .and_then(|parent| parent.at_col.iter().position(Option::is_some))
            .unwrap_or(0);
        let ref_initiator_aa = match validated_parent.as_ref() {
            Some(parent) => parent.at_col.get(initiator_col).copied().flatten(),
            None => self.centroid_residues.get(initiator_col).copied(),
        };
        let parent_gotoh_cache = parent_stripped
            .and_then(|ps| ParentGotohCheckpointCache::build(ps.slice, &self.centroid_residues));

        PreparedBatchEvaluator {
            table: self,
            effective_policy,
            scope,
            deletion_policy,
            min_aligned_cols,
            validated_parent,
            parent_projection,
            parent_raw_residues,
            parent_stripped,
            parent_gotoh_cache,
            mpnn_context: opts.mpnn_context,
            indel_3d_context: opts.indel_3d_context,
            hoisted_mpnn_coeffs,
            site_track: opts.site_track,
            expressed_parent_residues: opts.expressed_parent_residues,
            invalid_entry_indices: opts.invalid_entry_indices,
            initiator_col,
            ref_initiator_aa,
        }
    }

    /// Canonical two-mode batch construct ranking kernel (`INV-W3A-2`, `INV-W3A-3`, `RM-171`).
    pub fn evaluate_construct_batch_with_options(
        &self,
        construct_seqs: &[String],
        opts: BatchEvalOptions<'_>,
    ) -> anyhow::Result<BatchEvalResult> {
        self.prepare_batch_evaluator(opts)
            .evaluate_batch(construct_seqs)
    }

    fn hoist_batch_mpnn_col_coeffs(&self, mpnn: BatchMpnnContext<'_>) -> Vec<SiteFusionBaseline> {
        let len = self.centroid_residues.len();
        let mut out = Vec::with_capacity(len);
        for col_idx in 0..len {
            let col_cons = self.column_conservation(col_idx);
            let baseline = match mpnn
                .col_to_mpnn_atom
                .get(col_idx)
                .copied()
                .flatten()
                .filter(|&atom_idx| atom_idx < mpnn.ddg_log_odds.len())
            {
                Some(atom_idx) => {
                    let site_rel = mpnn
                        .atom_reliability
                        .and_then(|rel| rel.get(atom_idx).copied());
                    let cofactor_blind = mpnn.site_safety.is_cofactor_blind_atom(atom_idx);
                    mpnn.scale
                        .site_fusion_baseline_with_safety(site_rel, col_cons, cofactor_blind)
                }
                None => mpnn.scale.unmodeled_site_fusion_baseline(col_cons),
            };
            out.push(baseline);
        }
        out
    }

    /// Selects the canonical `BatchParentPolicy::Auto` anchor matching
    /// `resolve_batch_mode_and_anchor` (first non-`EmptySequence` entry iff non-`NucleotideLike`
    /// and clade-valid against the centroid), returning its raw residues and hoisted
    /// [`ParentCentroidProjection`] (`INV-3`).
    #[must_use]
    pub fn resolve_auto_batch_parent_with_raw(
        &self,
        construct_seqs: &[String],
        min_aligned_cols: u16,
    ) -> Option<(Vec<Residue>, ParentCentroidProjection)> {
        let c_len = self.centroid_residues.len();
        if c_len == 0 {
            return None;
        }
        let mut res = Vec::new();
        for (idx, raw_entry) in construct_seqs.iter().enumerate() {
            if parse_labeled_construct_sequence_tolerant_into(raw_entry, idx, &mut res).is_err() {
                continue;
            }
            if res.is_empty() {
                continue;
            }
            if crate::biophysics::evaluate_nucleotide_like_sequence(&res).is_some() {
                return None;
            }
            let stripped =
                strip_non_homologous_terminal_cassette_detailed(&res, &self.centroid_residues);
            let proj = ParentCentroidProjection::build(stripped.slice, &self.centroid_residues)?;
            let aligned_cols = proj.parent_pairs().len();
            if aligned_cols < usize::from(min_aligned_cols) {
                return None;
            }
            let exact = proj
                .parent_pairs()
                .iter()
                .filter(|&&(p, c)| {
                    stripped
                        .slice
                        .get(usize::from(p))
                        .zip(self.centroid_residues.get(usize::from(c)))
                        .is_some_and(|(a, b)| a == b)
                })
                .count();
            if pct_id_from_counts(exact, aligned_cols) < MIN_BATCH_CLADE_HOMOLOGY_PCT {
                return None;
            }
            return Some((res, proj));
        }
        None
    }

    fn resolve_auto_batch_parent_projection(
        &self,
        construct_seqs: &[String],
        min_aligned_cols: u16,
    ) -> Option<ParentCentroidProjection> {
        self.resolve_auto_batch_parent_with_raw(construct_seqs, min_aligned_cols)
            .map(|(_, proj)| proj)
    }

    fn resolve_batch_parent_and_envelope<'a>(
        &self,
        opts: &BatchEvalOptions<'a>,
        min_aligned_cols_global: u16,
        hoisted_mpnn_coeffs: Option<&[SiteFusionBaseline]>,
    ) -> ResolvedBatchParent<'a> {
        let parent_residues = match opts.parent_policy {
            BatchParentPolicy::Auto => {
                return ResolvedBatchParent {
                    validated_parent: None,
                    parent_projection: None,
                    parent_raw_residues: None,
                    parent_stripped: None,
                    effective_policy: BatchParentPolicy::Auto,
                    effective_env: opts.reference_envelope,
                };
            }
            BatchParentPolicy::ContextualParent(r) | BatchParentPolicy::ForcedVariantParent(r) => r,
        };
        let preliminary_scope = match opts.reference_envelope {
            Some((first, last))
                if last >= first && last - first + 1 >= usize::from(GLOCAL_MIN_DOMAIN_LEN) =>
            {
                DeletionFrameScope::FixedReferenceEnvelope(first, last)
            }
            _ => DeletionFrameScope::Global,
        };
        let stripped = strip_non_homologous_terminal_cassette_detailed(
            parent_residues,
            &self.centroid_residues,
        );
        let deletion_policy = BatchDeletionPolicy {
            parent_folded_core_cols: opts.parent_folded_core_cols,
        };
        let initiator_norm = InitiatorMetNormalization {
            enabled: stripped.stripped_n_cassette,
            initiator_col: 0,
            ref_initiator_aa: self.centroid_residues.first().copied(),
        };
        let mut scratch = BatchEvalScratch::new();
        let scan = self.scan_construct_mutations_into_scratch(
            stripped.slice,
            ScratchMutationScanParams {
                scope: preliminary_scope,
                construct_offset_0based: stripped.offset0,
                deletion_policy,
                initiator_norm,
                parent_cache: None,
                parent_projection: None,
                projection_mode: ParentMediatedProjectionMode::ContextualOrAuto,
                min_aligned_cols: min_aligned_cols_global,
                parent_at_col: None,
                indel_3d_context: opts.indel_3d_context,
                use_self_as_parent_ref: true,
            },
            &mut scratch,
        );
        let at_col = scratch.at_col_buf;
        let is_clade_valid = scan.aligned_positions >= min_aligned_cols_global
            && scan.aligned_pct_id() >= MIN_BATCH_PARENT_CLADE_BRIDGE_PCT;
        if !is_clade_valid {
            // Clade-invalid explicit parent: reject anchor, discard any derived envelope so
            // truncation decoys cannot evade Global Durbin deletion penalties, and fall back to Auto.
            return ResolvedBatchParent {
                validated_parent: None,
                parent_projection: None,
                parent_raw_residues: None,
                parent_stripped: None,
                effective_policy: BatchParentPolicy::Auto,
                effective_env: None,
            };
        }
        let parent_projection = ParentCentroidProjection::from_pairs_or_one_to_one(
            stripped.slice,
            self.centroid_residues.len(),
            &scratch.pairs_buf,
        );
        let totals = self.evaluate_batch_mpnn_or_msa_totals(
            &at_col,
            Some(&at_col),
            scan.delta_e_indep,
            scan.delta_e_epistatic,
            opts.mpnn_context,
            hoisted_mpnn_coeffs,
        );
        ResolvedBatchParent {
            validated_parent: Some(EvaluatedBatchParent {
                at_col,
                pure_msa_indep: scan.delta_e_indep,
                effective_msa_epi: totals.effective_msa_epi,
                fused_total: totals.fused_total,
                mpnn_raw_nats: totals.mpnn_raw_nats,
            }),
            parent_projection,
            parent_raw_residues: Some(parent_residues),
            parent_stripped: Some(stripped),
            effective_policy: opts.parent_policy,
            effective_env: opts.reference_envelope,
        }
    }

    fn evaluate_batch_mpnn_or_msa_totals(
        &self,
        at_col: &[Option<Residue>],
        parent_at_col: Option<&[Option<Residue>]>,
        raw_indep: f32,
        raw_epistatic: f32,
        mpnn_context: Option<BatchMpnnContext<'_>>,
        hoisted_coeffs: Option<&[SiteFusionBaseline]>,
    ) -> BatchMpnnOrMsaTotals {
        match mpnn_context {
            Some(mpnn) => {
                let adj = self.adjust_batch_scores_with_mpnn_hoisted(BatchMpnnAdjustInput {
                    at_col,
                    parent_at_col,
                    raw_indep,
                    raw_epistatic,
                    mpnn,
                    hoisted_coeffs,
                });
                BatchMpnnOrMsaTotals {
                    fused_total: adj.adj_indep + adj.adj_epi,
                    effective_msa_epi: adj.effective_msa_epi,
                    parent_epi_gating: adj.parent_epi_gating,
                    mpnn_raw_nats: adj.mpnn_raw_nats.is_finite().then_some(adj.mpnn_raw_nats),
                }
            }
            None => BatchMpnnOrMsaTotals {
                fused_total: raw_indep + raw_epistatic,
                effective_msa_epi: raw_epistatic,
                parent_epi_gating: BatchParentEpiGating::ActiveOrUnanchored,
                mpnn_raw_nats: None,
            },
        }
    }

    #[cfg(test)]
    pub(super) fn adjust_batch_scores_with_mpnn(
        &self,
        at_col: &[Option<Residue>],
        raw_indep: f32,
        raw_epistatic: f32,
        mpnn: BatchMpnnContext<'_>,
    ) -> (f32, f32, f32) {
        let out = self.adjust_batch_scores_with_mpnn_hoisted(BatchMpnnAdjustInput {
            at_col,
            parent_at_col: None,
            raw_indep,
            raw_epistatic,
            mpnn,
            hoisted_coeffs: None,
        });
        (out.adj_indep, out.adj_epi, out.mpnn_raw_nats)
    }

    /// Evaluates the fused single-site contribution to `composite_score` for an MSA-covered
    /// substitution (`INV-BATCH-DISPLAY-COHERENCE-1`), matching `combine_single_site`,
    /// `adjust_batch_scores_with_mpnn_hoisted`, and `scan_windowed_dms_with_options` bit-for-bit.
    ///
    /// Returns `(site_delta_e, has_finite_3d_site)`.
    pub(super) fn fused_single_site_delta_e_for_defect(
        &self,
        col_idx: usize,
        ref_aa: Residue,
        cand_aa: Residue,
        mpnn_context: Option<BatchMpnnContext<'_>>,
    ) -> (f32, bool) {
        let (ci, ce) = self.site_delta_e_parts(col_idx, cand_aa);
        let (pi, pe) = self.site_delta_e_parts(col_idx, ref_aa);
        let rel_indep = ci - pi;
        let rel_epi = ce - pe;
        let Some(mpnn) = mpnn_context else {
            return (rel_indep + rel_epi, false);
        };
        match self.resolve_dms_site_fusion(Some(mpnn), col_idx) {
            DmsSiteFusion::MsaOnly => (rel_indep + rel_epi, false),
            DmsSiteFusion::UnmodeledIdrIn3d(base) => (
                base.msa_eff * rel_indep + base.msa_eff_epi() * rel_epi,
                false,
            ),
            DmsSiteFusion::Mapped3d(col) => {
                match mpnn_relative_ddg(col.row, ref_aa, cand_aa).into_finite() {
                    Some(ddg) => {
                        let terms = col.scale.asymmetric_terms_from_baseline(
                            col.baseline,
                            rel_indep,
                            rel_epi,
                            ddg,
                        );
                        let fused = (terms.msa_eff_indep * rel_indep
                            + terms.w_eff * (col.scale.alpha * terms.ddg_eff))
                            + terms.msa_eff_epi * rel_epi;
                        (fused, true)
                    }
                    None => (rel_indep + rel_epi, false),
                }
            }
        }
    }

    #[inline]
    fn resolve_batch_site_fusion_baseline(
        &self,
        inp: &BatchMpnnAdjustInput<'_>,
        col_idx: usize,
        atom_idx: usize,
    ) -> SiteFusionBaseline {
        if let Some(b) = inp
            .hoisted_coeffs
            .and_then(|slice| slice.get(col_idx).copied())
        {
            return b;
        }
        let site_rel = inp
            .mpnn
            .atom_reliability
            .and_then(|rel| rel.get(atom_idx).copied());
        let col_cons = self.column_conservation(col_idx);
        let cofactor_blind = inp.mpnn.site_safety.is_cofactor_blind_atom(atom_idx);
        inp.mpnn
            .scale
            .site_fusion_baseline_with_safety(site_rel, col_cons, cofactor_blind)
    }

    #[inline]
    fn resolve_batch_unmodeled_baseline(
        &self,
        inp: &BatchMpnnAdjustInput<'_>,
        col_idx: usize,
    ) -> SiteFusionBaseline {
        if let Some(b) = inp
            .hoisted_coeffs
            .and_then(|slice| slice.get(col_idx).copied())
        {
            return b;
        }
        inp.mpnn
            .scale
            .unmodeled_site_fusion_baseline(self.column_conservation(col_idx))
    }

    fn adjust_batch_scores_with_mpnn_hoisted(
        &self,
        inp: BatchMpnnAdjustInput<'_>,
    ) -> BatchMpnnAdjustOutcome {
        let len = self.centroid_residues.len().min(inp.at_col.len());
        let mut acc = BatchMpnnAdjustAccum::default();
        for (col_idx, &opt_aa) in inp.at_col.iter().enumerate().take(len) {
            let Some(cand_aa) = opt_aa else {
                if inp
                    .parent_at_col
                    .and_then(|p| p.get(col_idx).copied())
                    .flatten()
                    .is_some()
                {
                    acc.parent_diff_has_active_epi = true;
                }
                continue;
            };
            self.accumulate_batch_mpnn_column(&inp, col_idx, cand_aa, &mut acc);
        }
        acc.finalize(
            inp.raw_indep,
            inp.raw_epistatic,
            inp.parent_at_col.is_some(),
        )
    }

    fn accumulate_batch_mpnn_column(
        &self,
        inp: &BatchMpnnAdjustInput<'_>,
        col_idx: usize,
        cand_aa: Residue,
        acc: &mut BatchMpnnAdjustAccum,
    ) {
        let cent_aa = self.centroid_residues[col_idx];
        let parent_opt = inp
            .parent_at_col
            .and_then(|p| p.get(col_idx).copied())
            .flatten();
        if inp.parent_at_col.is_some() && parent_opt.is_none() {
            acc.parent_diff_has_active_epi = true;
        }
        let ref_aa = parent_opt.unwrap_or(cent_aa);
        let (ci, ce) = self.site_delta_e_parts(col_idx, cand_aa);
        let (ri, re) = self.site_delta_e_parts(col_idx, cent_aa);
        let (pi, pe) = if ref_aa == cent_aa {
            (ri, re)
        } else {
            self.site_delta_e_parts(col_idx, ref_aa)
        };
        let (base_indep, base_epi) = (pi - ri, pe - re);
        let (rel_indep, rel_epi) = (ci - pi, ce - pe);
        acc.sum_all_site_epi += ce - re;

        let is_canonical_sub = cand_aa != cent_aa && canonical_aa_index(cand_aa).is_some();
        let is_ref_sub = cand_aa != ref_aa && canonical_aa_index(cand_aa).is_some();
        let parent_differs = parent_opt.is_some_and(|p_aa| cand_aa != p_aa);
        if is_canonical_sub {
            acc.total_sub_sites += 1;
        }
        if let Some(atom_idx) = inp.mpnn.col_to_mpnn_atom.get(col_idx).copied().flatten()
            && let Some(row) = inp.mpnn.ddg_log_odds.get(atom_idx)
        {
            let ddg = match mpnn_relative_ddg(row, ref_aa, cand_aa) {
                MpnnRelativeDdg::NonCanonicalResidue => {
                    if parent_differs {
                        acc.parent_diff_has_active_epi = true;
                    }
                    return;
                }
                MpnnRelativeDdg::NonFiniteTensor => {
                    acc.mpnn_poisoned = true;
                    if parent_differs {
                        acc.parent_diff_has_active_epi = true;
                    }
                    return;
                }
                MpnnRelativeDdg::Finite(d) => d,
            };
            if !is_canonical_sub && !is_ref_sub && ddg == 0.0 {
                return;
            }
            let base = self.resolve_batch_site_fusion_baseline(inp, col_idx, atom_idx);
            let terms = inp
                .mpnn
                .scale
                .asymmetric_terms_from_baseline(base, rel_indep, rel_epi, ddg);
            if is_canonical_sub {
                acc.mapped_sub_sites += 1;
                acc.sum_mapped_w_base += 1.0 - base.msa_eff;
                acc.sum_mapped_w_rebal += 1.0 - terms.msa_eff_rebal;
            }
            acc.mpnn_raw_nats += ddg;
            acc.indep_adjust += (base.msa_eff - 1.0) * base_indep
                + (terms.msa_eff_indep - 1.0) * rel_indep
                + terms.w_eff * (inp.mpnn.scale.alpha * terms.ddg_eff);
            acc.epi_site_adjust +=
                (base.msa_eff_epi() - 1.0) * base_epi + (terms.msa_eff_epi - 1.0) * rel_epi;
            if base.msa_eff_epi() == 0.0 {
                acc.zero_gated_site_epi += base_epi;
            }
            if terms.msa_eff_epi == 0.0 {
                acc.zero_gated_site_epi += rel_epi;
            } else {
                acc.record_active_epi(is_canonical_sub, parent_differs);
            }
        } else if is_canonical_sub || is_ref_sub {
            // Genuinely unmodeled IDR column inside active MsaPlusMpnn3d
            // (`INV-KI08-IDR-FUSION-SCALE-1`, `INV-KI08-5WAY-SSOT-PARITY-3`,
            // `INV-BATCH-DISPLAY-COHERENCE-1`).
            let base = self.resolve_batch_unmodeled_baseline(inp, col_idx);
            acc.indep_adjust += (base.msa_eff - 1.0) * (base_indep + rel_indep);
            acc.epi_site_adjust += (base.msa_eff_epi() - 1.0) * (base_epi + rel_epi);
            if base.msa_eff_epi() == 0.0 {
                acc.zero_gated_site_epi += base_epi + rel_epi;
            } else {
                acc.record_active_epi(is_canonical_sub, parent_differs);
            }
        } else if parent_differs {
            acc.parent_diff_has_active_epi = true;
        }
    }

    fn outlier_core_outcome(
        kind: BatchOutlierKind,
        scratch: &mut BatchEvalScratch,
    ) -> CandidateCoreOutcome {
        scratch.at_col_buf.clear();
        CandidateCoreOutcome {
            mutated_sites: 0,
            pure_msa_indep: 0.0,
            effective_msa_epi: 0.0,
            parent_epi_gating: BatchParentEpiGating::ActiveOrUnanchored,
            fused_total: 0.0,
            mpnn_raw_nats: None,
            ultraconserved_violations: 0,
            outlier_kind: Some(kind),
            stripped_n_cassette: false,
            stripped_c_cassette: false,
            scan_indel_penalty: None,
            top_defect: None,
        }
    }

    fn evaluate_batch_candidate_core(
        &self,
        entry_idx: usize,
        residues: &[Residue],
        ctx: &BatchCandidateEvalCtx<'_>,
        scratch: &mut BatchEvalScratch,
    ) -> CandidateCoreOutcome {
        if ctx.invalid_entry_indices.binary_search(&entry_idx).is_ok() {
            return Self::outlier_core_outcome(BatchOutlierKind::InvalidSequenceInput, scratch);
        }
        if residues.is_empty() {
            return Self::outlier_core_outcome(BatchOutlierKind::EmptySequence, scratch);
        }
        if crate::biophysics::evaluate_nucleotide_like_sequence(residues).is_some() {
            return Self::outlier_core_outcome(BatchOutlierKind::NucleotideLike, scratch);
        }
        let stripped = match (ctx.parent_raw_residues, ctx.parent_stripped) {
            (Some(p_raw), Some(p_strip)) if residues == p_raw => p_strip,
            _ => strip_non_homologous_terminal_cassette_detailed(residues, &self.centroid_residues),
        };
        let initiator_norm = InitiatorMetNormalization {
            enabled: stripped.stripped_n_cassette,
            initiator_col: ctx.initiator_col,
            ref_initiator_aa: ctx.ref_initiator_aa,
        };
        let scan = self.scan_construct_mutations_into_scratch(
            stripped.slice,
            ScratchMutationScanParams {
                scope: ctx.scope,
                construct_offset_0based: stripped.offset0,
                deletion_policy: ctx.deletion_policy,
                initiator_norm,
                parent_cache: ctx.parent_gotoh_cache,
                parent_projection: ctx.parent_projection,
                projection_mode: ctx.projection_mode,
                min_aligned_cols: ctx.min_aligned_cols,
                parent_at_col: ctx.validated_parent.map(|p| p.at_col.as_slice()),
                indel_3d_context: ctx.indel_3d_context,
                use_self_as_parent_ref: false,
            },
            scratch,
        );
        let clade_pct_id = scan.aligned_pct_id();
        let parent_pct_id = ctx.validated_parent.map(|parent| {
            aligned_column_pairwise_identity_pct(&scratch.at_col_buf, &parent.at_col)
        });
        let is_unaligned_outlier = scan.aligned_positions < ctx.min_aligned_cols
            || (clade_pct_id < MIN_BATCH_CLADE_HOMOLOGY_PCT
                && parent_pct_id.is_none_or(|p| p < MIN_BATCH_CLADE_HOMOLOGY_PCT));
        let outlier_kind = is_unaligned_outlier.then_some(BatchOutlierKind::UnalignedOutlier);
        let top_defect = (!is_unaligned_outlier)
            .then(|| format_top_defect(&scan.sites, scan.worst_single, scan.worst_indel));
        let totals = if is_unaligned_outlier {
            BatchMpnnOrMsaTotals {
                fused_total: scan.delta_e_indep + scan.delta_e_epistatic,
                effective_msa_epi: scan.delta_e_epistatic,
                parent_epi_gating: BatchParentEpiGating::ActiveOrUnanchored,
                mpnn_raw_nats: None,
            }
        } else {
            self.evaluate_batch_mpnn_or_msa_totals(
                &scratch.at_col_buf,
                ctx.validated_parent.map(|p| p.at_col.as_slice()),
                scan.delta_e_indep,
                scan.delta_e_epistatic,
                ctx.mpnn_context,
                ctx.hoisted_mpnn_coeffs,
            )
        };
        CandidateCoreOutcome {
            mutated_sites: scan.total_mutated_positions,
            pure_msa_indep: scan.delta_e_indep,
            effective_msa_epi: totals.effective_msa_epi,
            parent_epi_gating: totals.parent_epi_gating,
            fused_total: totals.fused_total,
            mpnn_raw_nats: totals.mpnn_raw_nats,
            ultraconserved_violations: scan.ultraconserved_violations,
            outlier_kind,
            stripped_n_cassette: stripped.stripped_n_cassette,
            stripped_c_cassette: stripped.stripped_c_cassette,
            scan_indel_penalty: scan.worst_indel.map(|w| w.penalty_bits),
            top_defect,
        }
    }

    fn evaluate_batch_candidate_with_scratch(
        &self,
        construct_idx: u16,
        construct_label: String,
        residues: &[Residue],
        ctx: &BatchCandidateEvalCtx<'_>,
        scratch: &mut BatchEvalScratch,
    ) -> EvaluatedBatchCandidate {
        let core =
            self.evaluate_batch_candidate_core(usize::from(construct_idx), residues, ctx, scratch);
        let (at_col, raw_residues, stripped_offset0, stripped_len) = match core.outlier_kind {
            Some(kind) if kind.is_degenerate_zero_score() => (Vec::new(), Vec::new(), 0, 0),
            Some(_) => (scratch.at_col_buf.clone(), Vec::new(), 0, 0),
            None => {
                let stripped = match (ctx.parent_raw_residues, ctx.parent_stripped) {
                    (Some(p_raw), Some(p_strip)) if residues == p_raw => p_strip,
                    _ => strip_non_homologous_terminal_cassette_detailed(
                        residues,
                        &self.centroid_residues,
                    ),
                };
                (
                    scratch.at_col_buf.clone(),
                    residues.to_vec(),
                    stripped.offset0,
                    stripped.slice.len(),
                )
            }
        };
        EvaluatedBatchCandidate {
            construct_idx,
            construct_label,
            at_col,
            raw_residues,
            stripped_offset0,
            stripped_len,
            stripped_n_cassette: core.stripped_n_cassette,
            stripped_c_cassette: core.stripped_c_cassette,
            mutated_sites: core.mutated_sites,
            pure_msa_indep: core.pure_msa_indep,
            effective_msa_epi: core.effective_msa_epi,
            parent_epi_gating: core.parent_epi_gating,
            fused_total: core.fused_total,
            mpnn_raw_nats: core.mpnn_raw_nats,
            ultraconserved_violations: core.ultraconserved_violations,
            outlier_kind: core.outlier_kind,
            scan_indel_penalty: core.scan_indel_penalty,
            top_defect: core.top_defect,
        }
    }

    /// Performs a windowed in-silico saturation mutagenesis (DMS) scan across `1-based` inclusive
    /// coordinates `[span_start_1idx, span_end_1idx]` ($W \le 64$, `INV-DMS-FRAME-PARITY-1`):
    /// - **`Construct` frame** (when `base_residues` is non-empty): validates `1..=L_construct`,
    ///   projects through [`FrameProjection<Construct, CentroidCol>`], skips unaligned tag overhangs,
    ///   never invents wild-type residues on cropped columns, and indexes `locked_columns_hex` by
    ///   `construct_pos_1based - span_start_1based`.
    /// - **`Centroid` frame** (when `base_residues` is `None` or empty): validates `1..=M` on the
    ///   cluster centroid and indexes `locked_columns_hex` by `col - col_start`.
    pub fn scan_windowed_dms(
        &self,
        base_residues: Option<&[Residue]>,
        span_start_1idx: u16,
        span_end_1idx: u16,
        top_k: usize,
    ) -> anyhow::Result<WindowedDmsReport> {
        self.scan_windowed_dms_with_options(
            base_residues,
            span_start_1idx,
            span_end_1idx,
            top_k,
            None,
            None,
        )
    }

    /// Performs a windowed in-silico saturation mutagenesis (DMS) scan with optional scale-equalized
    /// `ProteinMPNN` 3D ensembling (`INV-DMS-FRAME-PARITY-1`, `INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
    pub fn scan_windowed_dms_with_mpnn(
        &self,
        base_residues: Option<&[Residue]>,
        span_start_1idx: u16,
        span_end_1idx: u16,
        top_k: usize,
        mpnn_context: Option<BatchMpnnContext<'_>>,
    ) -> anyhow::Result<WindowedDmsReport> {
        self.scan_windowed_dms_with_options(
            base_residues,
            span_start_1idx,
            span_end_1idx,
            top_k,
            None,
            mpnn_context,
        )
    }

    /// Performs a windowed in-silico DMS scan identical to [`Self::scan_windowed_dms`], OR-ing
    /// an optional construct-frame boolean lock mask (`extra_locked_construct_mask`, aligned 1:1
    /// with `base_residues`, e.g., verified 3D cofactor-coordinating / catalytic pocket positions)
    /// into both `locked_columns_hex`/`locked_columns_count` and `DmsSingleMutantEntry.ultraconserved`
    /// with zero table cloning or extra DP passes (`INV-DMS-COFACTOR-LOCK-1`).
    pub fn scan_windowed_dms_with_extra_locks(
        &self,
        base_residues: Option<&[Residue]>,
        span_start_1idx: u16,
        span_end_1idx: u16,
        top_k: usize,
        extra_locked_construct_mask: Option<&[bool]>,
    ) -> anyhow::Result<WindowedDmsReport> {
        self.scan_windowed_dms_with_options(
            base_residues,
            span_start_1idx,
            span_end_1idx,
            top_k,
            extra_locked_construct_mask,
            None,
        )
    }
}

/// Cohesive optional inputs for [`HoistedClusterEpistasisTable::scan_windowed_dms_with_safety`]
/// (`INV-DMS-COFACTOR-LOCK-1`, `INV-T1-8`).
#[derive(Copy, Clone, Debug, Default)]
pub struct WindowedDmsScanOptions<'a> {
    pub extra_locked_construct_mask: Option<&'a [bool]>,
    pub mpnn_context: Option<BatchMpnnContext<'a>>,
    pub redox_regime: CompartmentRedoxRegime,
}

impl HoistedClusterEpistasisTable {
    /// Performs a windowed in-silico DMS scan combining optional construct-frame cofactor/pocket
    /// locks (`INV-DMS-COFACTOR-LOCK-1`) and optional scale-equalized `ProteinMPNN` 3D ensembling
    /// (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`, `INV-AUDIT-STAGE-SSOT-5`).
    pub fn scan_windowed_dms_with_options(
        &self,
        base_residues: Option<&[Residue]>,
        span_start_1idx: u16,
        span_end_1idx: u16,
        top_k: usize,
        extra_locked_construct_mask: Option<&[bool]>,
        mpnn_context: Option<BatchMpnnContext<'_>>,
    ) -> anyhow::Result<WindowedDmsReport> {
        let redox_regime = mpnn_context.map_or(CompartmentRedoxRegime::ReducingCytosol, |m| {
            m.site_safety.redox_regime
        });
        self.scan_windowed_dms_with_safety(
            base_residues,
            span_start_1idx,
            span_end_1idx,
            top_k,
            WindowedDmsScanOptions {
                extra_locked_construct_mask,
                mpnn_context,
                redox_regime,
            },
        )
    }

    /// Performs a windowed in-silico DMS scan with explicit [`WindowedDmsScanOptions`] (including
    /// [`CompartmentRedoxRegime`] across both `MsaOnly` and `MsaPlusMpnn3d` modalities, `INV-T1-8`).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Evaluated window column count <= 64 and top_k <= 1216 fit in u16"
    )]
    pub fn scan_windowed_dms_with_safety(
        &self,
        base_residues: Option<&[Residue]>,
        span_start_1idx: u16,
        span_end_1idx: u16,
        top_k: usize,
        opts: WindowedDmsScanOptions<'_>,
    ) -> anyhow::Result<WindowedDmsReport> {
        let extra_locked_construct_mask = opts.extra_locked_construct_mask;
        let mpnn_context = opts.mpnn_context;
        let redox_regime = opts.redox_regime;
        let ctx = self.prepare_dms_window_context(
            base_residues,
            span_start_1idx,
            span_end_1idx,
            mpnn_context,
        )?;
        let effective_k = effective_dms_top_k(top_k);

        let window_cols = ctx.targets.len() as u16;
        let locked_positions =
            self.compute_window_locked_positions(&ctx.targets, extra_locked_construct_mask);
        let locked_count = locked_positions.len() as u16;
        let mutable_count = window_cols.saturating_sub(locked_count);

        let (mut single_mutants, evaluated_single_mutants) =
            self.sweep_window_single_mutants(&ctx, opts);
        sort_truncate_and_rank_dms_singles(&mut single_mutants, effective_k);

        let (mut double_mutants, evaluated_double_mutants) =
            self.sweep_window_double_mutants(&ctx, opts);
        double_mutants.sort_by(|a, b| {
            b.composite_score
                .total_cmp(&a.composite_score)
                .then_with(|| b.epistatic_synergy.total_cmp(&a.epistatic_synergy))
                .then_with(|| a.construct_pos_i.cmp(&b.construct_pos_i))
                .then_with(|| a.construct_pos_j.cmp(&b.construct_pos_j))
                .then_with(|| a.centroid_col_i.cmp(&b.centroid_col_i))
                .then_with(|| a.centroid_col_j.cmp(&b.centroid_col_j))
                .then_with(|| a.mut_i.cmp(&b.mut_i))
                .then_with(|| a.mut_j.cmp(&b.mut_j))
        });
        cap_dms_doubles_per_pair(&mut double_mutants, 3, effective_k);
        for (idx, item) in double_mutants.iter_mut().enumerate() {
            item.rank = (idx + 1) as u16;
        }

        let oxidizing_redox_cys_note =
            finalize_dms_redox_cys_note(redox_regime, &single_mutants, &double_mutants);

        Ok(WindowedDmsReport {
            target: ctx.target,
            centroid_span: ctx.centroid_span,
            window_cols,
            evaluated_single_mutants,
            evaluated_double_mutants,
            mutable_columns_count: mutable_count,
            locked_columns_count: locked_count,
            locked_positions,
            unaligned_positions: ctx.unaligned_positions,
            top_single_mutants: single_mutants,
            top_double_mutants: double_mutants,
            fitness_source: Some(if mpnn_context.is_some() {
                FitnessSource::MsaPlusMpnn3d
            } else {
                FitnessSource::MsaOnly
            }),
            oxidizing_redox_cys_note,
        })
    }

    /// Evaluates any combination of single-construct fitness, batch construct leaderboard (`1..=128`),
    /// and windowed in-silico DMS (`W <= 64`) against the hoisted table in a single cohesive pass.
    pub fn evaluate_suite(
        &self,
        req: &HoistedConstructSuiteRequest<'_>,
    ) -> anyhow::Result<HoistedConstructSuiteReport> {
        let construct_fitness = match (req.include_single_fitness, req.base_residues) {
            (true, Some(res)) => Some(self.evaluate_construct_residues(res)),
            _ => None,
        };
        let (batch_evaluated_count, batch_leaderboard_meta, batch_leaderboard) =
            match req.batch_construct_seqs {
                Some(seqs) if !seqs.is_empty() => {
                    let batch_opts = match req.base_residues.filter(|r| !r.is_empty()) {
                        Some(base) => BatchEvalOptions {
                            parent_policy: BatchParentPolicy::ContextualParent(base),
                            reference_envelope: self.aligned_centroid_envelope(base),
                            ..BatchEvalOptions::default()
                        },
                        None => BatchEvalOptions::default(),
                    };
                    let res = self.evaluate_construct_batch_with_options(seqs, batch_opts)?;
                    let count = res.entries.len();
                    (Some(count), Some(res.meta), Some(res.entries))
                }
                _ => (None, None, None),
            };
        let dms_window = match req.dms_span {
            Some(span) => Some(self.scan_windowed_dms(
                req.base_residues,
                span.start_1based(),
                span.end_1based(),
                req.dms_top_k,
            )?),
            None => None,
        };
        Ok(HoistedConstructSuiteReport {
            construct_fitness,
            batch_evaluated_count,
            batch_leaderboard_meta,
            batch_leaderboard,
            dms_window,
        })
    }

    #[cfg(test)]
    pub(super) fn scan_construct_mutations(
        &self,
        construct_residues: &[Residue],
    ) -> MutatedSitesScan {
        self.scan_construct_mutations_with_3d(
            construct_residues,
            DeletionFrameScope::Global,
            0,
            None,
            None,
        )
    }

    fn fill_one_to_one_at_col(
        construct_residues: &[Residue],
        c_len: usize,
        out_at_col: &mut Vec<Option<Residue>>,
    ) {
        out_at_col.clear();
        out_at_col.resize(c_len, None);
        let n = c_len.min(construct_residues.len());
        for (slot, &aa) in out_at_col.iter_mut().zip(construct_residues.iter()).take(n) {
            *slot = Some(aa);
        }
    }

    fn exact_identity_scan(c_len: usize) -> MutatedSitesScan {
        let exact_len = u16::try_from(c_len).unwrap_or(u16::MAX);
        MutatedSitesScan {
            sites: Vec::new(),
            total_mutated_positions: 0,
            internal_indel_positions: 0,
            aligned_positions: exact_len,
            exact_matches: exact_len,
            delta_e_indep: 0.0,
            delta_e_epistatic: 0.0,
            ultraconserved_violations: 0,
            worst_single: None,
            worst_indel: None,
        }
    }

    /// Populates `scratch.pairs_buf` via direct `construct <-> centroid` alignment, returning
    /// `Some(scan)` when the 1:1 fast-path short-circuits pair materialization.
    fn project_direct_to_centroid_into_scratch(
        &self,
        construct_residues: &[Residue],
        params: ScratchMutationScanParams<'_>,
        scratch: &mut BatchEvalScratch,
    ) -> Option<MutatedSitesScan> {
        let c_len = self.centroid_residues.len();
        match classify_pre_gotoh_projection(construct_residues, &self.centroid_residues) {
            Some(PreGotohProjectionKind::ExactIdentity) => {
                Self::fill_one_to_one_at_col(construct_residues, c_len, &mut scratch.at_col_buf);
                Some(Self::exact_identity_scan(c_len))
            }
            Some(PreGotohProjectionKind::UngappedSubstitutions) => {
                Self::fill_one_to_one_at_col(construct_residues, c_len, &mut scratch.at_col_buf);
                Some(self.scan_one_to_one_substitutions(
                    construct_residues,
                    params.construct_offset_0based,
                ))
            }
            Some(PreGotohProjectionKind::UniqueSubstring {
                src_start,
                dst_start,
                len,
            }) => {
                scratch.pairs_buf.clear();
                scratch.pairs_buf.reserve(len);
                for off in 0..len {
                    if let (Ok(q_u16), Ok(c_u16)) = (
                        u16::try_from(src_start + off),
                        u16::try_from(dst_start + off),
                    ) {
                        scratch.pairs_buf.push((q_u16, c_u16));
                    }
                }
                None
            }
            None => {
                align_query_to_centroid_pairs_into(
                    construct_residues,
                    &self.centroid_residues,
                    params.parent_cache,
                    &mut scratch.aligner,
                    &mut scratch.pairs_buf,
                );
                None
            }
        }
    }

    fn scan_construct_mutations_into_scratch(
        &self,
        construct_residues: &[Residue],
        params: ScratchMutationScanParams<'_>,
        scratch: &mut BatchEvalScratch,
    ) -> MutatedSitesScan {
        let c_len = self.centroid_residues.len();
        let mut projected_via_parent = false;
        if let Some(parent_proj) = params.parent_projection {
            match project_candidate_via_parent_to_centroid_pairs_into(
                ParentMediatedProjectionRequest {
                    cand_slice: construct_residues,
                    parent: parent_proj,
                    mode: params.projection_mode,
                    min_aligned_cols: params.min_aligned_cols,
                },
                &mut scratch.aligner,
                &mut scratch.cand_parent_pairs_buf,
                &mut scratch.pairs_buf,
            ) {
                ParentMediatedProjectionOutcome::ProjectedOneToOneToCentroid => {
                    Self::fill_one_to_one_at_col(
                        construct_residues,
                        c_len,
                        &mut scratch.at_col_buf,
                    );
                    if construct_residues == self.centroid_residues.as_slice() {
                        return Self::exact_identity_scan(c_len);
                    }
                    return self.scan_one_to_one_substitutions(
                        construct_residues,
                        params.construct_offset_0based,
                    );
                }
                ParentMediatedProjectionOutcome::ProjectedIntoPairs => {
                    projected_via_parent = true;
                }
                ParentMediatedProjectionOutcome::FallbackToDirectCentroid => {}
            }
        }
        if !projected_via_parent
            && let Some(fast_scan) =
                self.project_direct_to_centroid_into_scratch(construct_residues, params, scratch)
        {
            return fast_scan;
        }

        fill_projected_columns_and_insertions_from_pairs(
            &scratch.pairs_buf,
            construct_residues,
            c_len,
            params.construct_offset_0based,
            &mut scratch.at_col_buf,
            &mut scratch.pos_at_col_buf,
            &mut scratch.insertions_buf,
        );
        if params.initiator_norm.enabled
            && params.initiator_norm.ref_initiator_aa == Some(Residue::M)
            && params.initiator_norm.initiator_col < c_len
            && scratch.at_col_buf[params.initiator_norm.initiator_col].is_none()
            && scratch
                .at_col_buf
                .get(params.initiator_norm.initiator_col + 1)
                .is_some_and(Option::is_some)
        {
            scratch.at_col_buf[params.initiator_norm.initiator_col] = Some(Residue::M);
            if let Some(slot) = scratch
                .pos_at_col_buf
                .get_mut(params.initiator_norm.initiator_col)
            {
                *slot = construct_pos1_from_offset(params.construct_offset_0based, 0);
            }
        }
        let effective_parent_at_col = if params.use_self_as_parent_ref {
            Some(scratch.at_col_buf.as_slice())
        } else {
            params.parent_at_col
        };
        self.collect_mutated_sites_with_context(
            &scratch.at_col_buf,
            Some(&scratch.pos_at_col_buf),
            &scratch.insertions_buf,
            IndelScanContext {
                construct_residues,
                parent_at_col: effective_parent_at_col,
                scope: params.scope,
                deletion_policy: params.deletion_policy,
                indel_3d: params.indel_3d_context,
            },
        )
    }

    fn scan_construct_mutations_with_3d(
        &self,
        construct_residues: &[Residue],
        scope: DeletionFrameScope,
        construct_offset_0based: usize,
        parent_at_col: Option<&[Option<Residue>]>,
        indel_3d: Option<Indel3dContext<'_>>,
    ) -> MutatedSitesScan {
        let proj = FrameProjection::<Construct, CentroidCol>::build(
            construct_residues,
            &self.centroid_residues,
        );
        if proj.is_exact_sequence_identity() {
            let exact_len = u16::try_from(self.centroid_residues.len()).unwrap_or(u16::MAX);
            return MutatedSitesScan {
                sites: Vec::new(),
                total_mutated_positions: 0,
                internal_indel_positions: 0,
                aligned_positions: exact_len,
                exact_matches: exact_len,
                delta_e_indep: 0.0,
                delta_e_epistatic: 0.0,
                ultraconserved_violations: 0,
                worst_single: None,
                worst_indel: None,
            };
        }
        if proj.is_one_to_one() {
            self.scan_one_to_one_substitutions(construct_residues, construct_offset_0based)
        } else {
            let c_len = self.centroid_residues.len();
            let projected = extract_projected_columns_and_insertions(
                &proj,
                construct_residues,
                c_len,
                construct_offset_0based,
            );
            self.collect_mutated_sites_with_context(
                &projected.residues_at_col,
                Some(&projected.construct_pos_at_col),
                &projected.insertions,
                IndelScanContext {
                    construct_residues,
                    parent_at_col,
                    scope,
                    deletion_policy: BatchDeletionPolicy::default(),
                    indel_3d,
                },
            )
        }
    }

    fn scan_one_to_one_substitutions(
        &self,
        construct_residues: &[Residue],
        construct_offset_0based: usize,
    ) -> MutatedSitesScan {
        let mut sites = Vec::new();
        let mut total_mutated_positions = 0u16;
        let aligned_positions =
            u16::try_from(self.centroid_residues.len().min(construct_residues.len()))
                .unwrap_or(u16::MAX);
        let mut exact_matches = 0u16;
        let mut delta_e_indep = 0.0f32;
        let mut delta_e_epistatic = 0.0f32;
        let mut ultraconserved_violations = 0u16;
        let mut worst_single: Option<ProjectedMutatedSite> = None;

        for (col_idx, (&wt_aa, &mut_aa)) in self
            .centroid_residues
            .iter()
            .zip(construct_residues.iter())
            .enumerate()
        {
            if mut_aa == wt_aa {
                exact_matches = exact_matches.saturating_add(1);
            } else {
                total_mutated_positions = total_mutated_positions.saturating_add(1);
                let (site_indep, site_epi) = self.site_delta_e_parts(col_idx, mut_aa);
                let site_delta = site_indep + site_epi;
                delta_e_indep += site_indep;
                delta_e_epistatic += site_epi;

                if self
                    .ultraconserved_flags
                    .get(col_idx)
                    .copied()
                    .unwrap_or(false)
                    && mut_aa
                        != self
                            .dominant_residues
                            .get(col_idx)
                            .copied()
                            .unwrap_or(wt_aa)
                {
                    ultraconserved_violations = ultraconserved_violations.saturating_add(1);
                }

                let candidate_site = ProjectedMutatedSite {
                    col_idx,
                    construct_pos: construct_pos1_from_offset(construct_offset_0based, col_idx),
                    wt_aa,
                    mut_aa,
                    indep_delta_e: site_delta,
                };
                if worst_single.is_none_or(|w| site_delta < w.indep_delta_e) {
                    worst_single = Some(candidate_site);
                }
                sites.push(candidate_site);
            }
        }

        rank_and_cap_mutated_sites(&mut sites);
        MutatedSitesScan {
            sites,
            total_mutated_positions,
            internal_indel_positions: 0,
            aligned_positions,
            exact_matches,
            delta_e_indep,
            delta_e_epistatic,
            ultraconserved_violations,
            worst_single,
            worst_indel: None,
        }
    }

    pub(super) fn collect_mutated_sites_with_insertions(
        &self,
        construct_at_col: &[Option<Residue>],
        insertions: &[IndelRunSpan],
    ) -> MutatedSitesScan {
        self.collect_mutated_sites_with_context(
            construct_at_col,
            None,
            insertions,
            IndelScanContext {
                construct_residues: &[],
                parent_at_col: None,
                scope: DeletionFrameScope::Global,
                deletion_policy: BatchDeletionPolicy::default(),
                indel_3d: None,
            },
        )
    }

    fn collect_mutated_sites_with_context(
        &self,
        construct_at_col: &[Option<Residue>],
        construct_pos_at_col: Option<&[Option<ConstructPos1>]>,
        insertions: &[IndelRunSpan],
        indel_ctx: IndelScanContext<'_>,
    ) -> MutatedSitesScan {
        let mut scan = self.collect_aligned_substitutions(construct_at_col, construct_pos_at_col);
        self.accumulate_deletion_runs(
            construct_at_col,
            construct_pos_at_col,
            insertions,
            indel_ctx,
            &mut scan,
        );
        self.accumulate_internal_insertions(construct_at_col, insertions, indel_ctx, &mut scan);
        rank_and_cap_mutated_sites(&mut scan.sites);
        scan
    }

    fn collect_aligned_substitutions(
        &self,
        construct_at_col: &[Option<Residue>],
        construct_pos_at_col: Option<&[Option<ConstructPos1>]>,
    ) -> MutatedSitesScan {
        let mut sites = Vec::new();
        let mut total_mutated_positions = 0u16;
        let mut aligned_positions = 0u16;
        let mut exact_matches = 0u16;
        let mut delta_e_indep = 0.0f32;
        let mut delta_e_epistatic = 0.0f32;
        let mut ultraconserved_violations = 0u16;
        let mut worst_single: Option<ProjectedMutatedSite> = None;

        for (col_idx, (&wt_aa, maybe_mut)) in self
            .centroid_residues
            .iter()
            .zip(construct_at_col.iter())
            .enumerate()
        {
            let Some(mut_aa) = *maybe_mut else {
                continue;
            };
            aligned_positions = aligned_positions.saturating_add(1);
            if mut_aa == wt_aa {
                exact_matches = exact_matches.saturating_add(1);
                continue;
            }
            total_mutated_positions = total_mutated_positions.saturating_add(1);
            let (site_indep, site_epi) = self.site_delta_e_parts(col_idx, mut_aa);
            let site_delta = site_indep + site_epi;
            delta_e_indep += site_indep;
            delta_e_epistatic += site_epi;

            if self
                .ultraconserved_flags
                .get(col_idx)
                .copied()
                .unwrap_or(false)
                && mut_aa
                    != self
                        .dominant_residues
                        .get(col_idx)
                        .copied()
                        .unwrap_or(wt_aa)
            {
                ultraconserved_violations = ultraconserved_violations.saturating_add(1);
            }

            let candidate_site = ProjectedMutatedSite {
                col_idx,
                construct_pos: construct_pos_at_col
                    .and_then(|arr| arr.get(col_idx).copied().flatten()),
                wt_aa,
                mut_aa,
                indep_delta_e: site_delta,
            };
            if worst_single.is_none_or(|w| site_delta < w.indep_delta_e) {
                worst_single = Some(candidate_site);
            }
            sites.push(candidate_site);
        }

        MutatedSitesScan {
            sites,
            total_mutated_positions,
            internal_indel_positions: 0,
            aligned_positions,
            exact_matches,
            delta_e_indep,
            delta_e_epistatic,
            ultraconserved_violations,
            worst_single,
            worst_indel: None,
        }
    }

    fn accumulate_deletion_runs(
        &self,
        construct_at_col: &[Option<Residue>],
        construct_pos_at_col: Option<&[Option<ConstructPos1>]>,
        insertions: &[IndelRunSpan],
        indel_ctx: IndelScanContext<'_>,
        scan: &mut MutatedSitesScan,
    ) {
        let c_len = self
            .centroid_residues
            .len()
            .min(construct_at_col.len())
            .min(self.col_indel_profile.len());
        if c_len == 0 {
            return;
        }
        let first_aligned_col = construct_at_col[..c_len].iter().position(Option::is_some);
        let last_aligned_col = construct_at_col[..c_len].iter().rposition(Option::is_some);
        let glocal_bounds: Option<(usize, usize)> = match indel_ctx.scope {
            DeletionFrameScope::Global => None,
            DeletionFrameScope::SelfGlocal => {
                if scan.aligned_positions >= GLOCAL_MIN_DOMAIN_LEN {
                    first_aligned_col.zip(last_aligned_col)
                } else {
                    None
                }
            }
            DeletionFrameScope::FixedReferenceEnvelope(ref_first, ref_last) => {
                Some((ref_first.min(c_len - 1), ref_last.min(c_len - 1)))
            }
        };
        let active_env = glocal_bounds.unwrap_or((0, c_len - 1));
        let active_self_glocal =
            matches!(indel_ctx.scope, DeletionFrameScope::SelfGlocal) && glocal_bounds.is_some();

        let mut col = 0usize;
        while col < c_len {
            if construct_at_col[col].is_some() {
                col += 1;
                continue;
            }
            let run_start = col;
            while col < c_len && construct_at_col[col].is_none() {
                col += 1;
            }
            let run_end = col - 1;
            let (scored_start, scored_end) = match glocal_bounds {
                Some((env_lo, env_hi)) => {
                    if run_end < env_lo || run_start > env_hi {
                        continue;
                    }
                    (run_start.max(env_lo), run_end.min(env_hi))
                }
                None => (run_start, run_end),
            };
            let penalty = score_deletion_run_boltzmann_with_3d(&DeletionScoreRequest {
                profiles: &self.col_indel_profile,
                centroid_residues: &self.centroid_residues,
                parent_at_col: indel_ctx.parent_at_col,
                construct_at_col,
                insertions,
                run_start,
                run_end,
                scored_start,
                scored_end,
                env_bounds: active_env,
                active_self_glocal,
                policy: indel_ctx.deletion_policy,
                indel_3d: indel_ctx.indel_3d,
            });
            self.record_deletion_run_metrics(
                scored_start,
                scored_end,
                penalty,
                first_aligned_col.zip(last_aligned_col),
                construct_pos_at_col,
                scan,
            );
        }
    }

    #[inline]
    fn record_deletion_run_metrics(
        &self,
        scored_start: usize,
        scored_end: usize,
        penalty: f32,
        aligned_span: Option<(usize, usize)>,
        construct_pos_at_col: Option<&[Option<ConstructPos1>]>,
        scan: &mut MutatedSitesScan,
    ) {
        scan.delta_e_indep += penalty;
        if let Some((first, last)) = aligned_span
            && scored_start > first
            && scored_end < last
        {
            let run_len = u16::try_from(scored_end - scored_start + 1).unwrap_or(u16::MAX);
            scan.internal_indel_positions = scan.internal_indel_positions.saturating_add(run_len);
            scan.total_mutated_positions = scan.total_mutated_positions.saturating_add(run_len);
            for del_col in scored_start..=scored_end {
                if self
                    .ultraconserved_flags
                    .get(del_col)
                    .copied()
                    .unwrap_or(false)
                {
                    scan.ultraconserved_violations =
                        scan.ultraconserved_violations.saturating_add(1);
                }
            }
        }
        let construct_after_pos = construct_pos_at_col.and_then(|pos| {
            pos[..scored_start.min(pos.len())]
                .iter()
                .rev()
                .find_map(|p| *p)
        });
        let construct_before_pos = construct_pos_at_col.and_then(|pos| {
            let next_idx = scored_end.saturating_add(1);
            (next_idx < pos.len())
                .then(|| pos[next_idx..].iter().find_map(|p| *p))
                .flatten()
        });
        let candidate = ProjectedIndelDefect {
            kind: IndelDefectKind::Deletion {
                start_col_1based: u16::try_from(scored_start + 1).unwrap_or(u16::MAX),
                end_col_1based: u16::try_from(scored_end + 1).unwrap_or(u16::MAX),
                construct_after_pos,
                construct_before_pos,
            },
            penalty_bits: penalty,
        };
        if scan
            .worst_indel
            .is_none_or(|w| candidate.penalty_bits < w.penalty_bits)
        {
            scan.worst_indel = Some(candidate);
        }
    }

    fn accumulate_internal_insertions(
        &self,
        construct_at_col: &[Option<Residue>],
        insertions: &[IndelRunSpan],
        indel_ctx: IndelScanContext<'_>,
        scan: &mut MutatedSitesScan,
    ) {
        for &span in insertions {
            let penalty = score_insertion_run_boltzmann_with_3d(&InsertionScoreRequest {
                profiles: &self.col_indel_profile,
                centroid_residues: &self.centroid_residues,
                parent_at_col: indel_ctx.parent_at_col,
                construct_at_col,
                construct_residues: indel_ctx.construct_residues,
                all_insertions: insertions,
                span,
                indel_3d: indel_ctx.indel_3d,
            });
            scan.delta_e_indep += penalty;
            scan.internal_indel_positions = scan
                .internal_indel_positions
                .saturating_add(span.inserted_len);
            scan.total_mutated_positions = scan
                .total_mutated_positions
                .saturating_add(span.inserted_len);

            let candidate = ProjectedIndelDefect {
                kind: IndelDefectKind::Insertion {
                    after_col_1based: u16::try_from(span.left_col + 1).unwrap_or(u16::MAX),
                    after_construct_pos: span.after_construct_pos,
                    inserted_len: span.inserted_len,
                },
                penalty_bits: penalty,
            };
            if scan
                .worst_indel
                .is_none_or(|w| candidate.penalty_bits < w.penalty_bits)
            {
                scan.worst_indel = Some(candidate);
            }
        }
    }

    #[inline]
    fn pairwise_cycle_stats(
        &self,
        col_a: usize,
        wt_a: Residue,
        mut_a: Residue,
        col_b: usize,
        wt_b: Residue,
        mut_b: Residue,
    ) -> Option<PairwiseCycleStats> {
        let (Some(wt_a_idx), Some(mut_a_idx), Some(wt_b_idx), Some(mut_b_idx)) = (
            canonical_aa_index(wt_a),
            canonical_aa_index(mut_a),
            canonical_aa_index(wt_b),
            canonical_aa_index(mut_b),
        ) else {
            return None;
        };
        if self.sampled_rows == 0
            || !self.effective_neff.is_finite()
            || self.effective_neff < MIN_EPISTASIS_PAIRWISE_NEFF
            || wt_a == mut_a
            || wt_b == mut_b
            || col_a >= self.col_residue_masks.len()
            || col_b >= self.col_residue_masks.len()
            || !self.are_columns_coupled_3d(col_a, col_b)
        {
            return None;
        }
        let masks_a = &self.col_residue_masks[col_a];
        let masks_b = &self.col_residue_masks[col_b];
        let non_gap_a = masks_a[NON_GAP_BITMASK_SLOT];
        let non_gap_b = masks_b[NON_GAP_BITMASK_SLOT];
        let n_ij = non_gap_a.and_popcnt(non_gap_b);
        if n_ij == 0 {
            return None;
        }

        let mut_mask_a = masks_a[mut_a_idx];
        let mut_mask_b = masks_b[mut_b_idx];
        let wt_mask_a = masks_a[wt_a_idx];
        let wt_mask_b = masks_b[wt_b_idx];

        let c_mut_a = mut_mask_a.and_popcnt(non_gap_b);
        let c_mut_b = mut_mask_b.and_popcnt(non_gap_a);
        let c_wt_a = wt_mask_a.and_popcnt(non_gap_b);
        let c_wt_b = wt_mask_b.and_popcnt(non_gap_a);

        // INV-W3A-1: Zero empirical marginal support on any corner of the 2x2 double-mutant
        // cycle provides zero empirical pairwise coupling degrees of freedom.
        let c_min = c_wt_a.min(c_wt_b).min(c_mut_a).min(c_mut_b);
        if c_min == 0 {
            return None;
        }

        let c_mut_ab = mut_mask_a.and_popcnt(mut_mask_b);
        let c_wt_ab = wt_mask_a.and_popcnt(wt_mask_b);
        let c_cross_ab = mut_mask_a.and_popcnt(wt_mask_b);
        let c_cross_ba = wt_mask_a.and_popcnt(mut_mask_b);

        let pmi_mut = pairwise_epistatic_log2_bits(c_mut_ab, c_mut_a, c_mut_b, n_ij);
        let pmi_wt = pairwise_epistatic_log2_bits(c_wt_ab, c_wt_a, c_wt_b, n_ij);
        let pmi_cross_ab = pairwise_epistatic_log2_bits(c_cross_ab, c_mut_a, c_wt_b, n_ij);
        let pmi_cross_ba = pairwise_epistatic_log2_bits(c_cross_ba, c_wt_a, c_mut_b, n_ij);
        let mode_gate = self.column_pair_mode_gate(col_a, col_b);

        Some(PairwiseCycleStats {
            c_min,
            c_mut_ab,
            pmi_mut,
            pmi_wt,
            pmi_cross_ab,
            pmi_cross_ba,
            mode_gate,
        })
    }

    #[inline]
    fn column_pair_mode_gate(&self, col_a: usize, col_b: usize) -> f32 {
        match self.gating_mode {
            EpistasisGatingMode::Contact3dGated => 1.0,
            EpistasisGatingMode::ApcBackgroundCorrected => {
                let col_apc_marginal = self.col_apc_marginal();
                let mean_apc_mi = self.mean_apc_mi();
                let ma = col_apc_marginal.get(col_a).copied().unwrap_or(0.0);
                let mb = col_apc_marginal.get(col_b).copied().unwrap_or(0.0);
                let apc_bg = if mean_apc_mi > 1e-6 {
                    (ma * mb) / mean_apc_mi
                } else {
                    0.0
                };
                (1.0 - (apc_bg / crate::blosum::LOG2_20_BITS)).clamp(0.05, 1.0)
            }
        }
    }

    #[inline]
    fn double_mutant_synergy_from_cycle(
        c_min: u32,
        pmi_mut: f32,
        pmi_wt: f32,
        pmi_cross_ab: f32,
        pmi_cross_ba: f32,
        mode_gate: f32,
    ) -> f32 {
        if c_min == 0 || pmi_mut <= 0.0 {
            return 0.0;
        }
        let dd_pmi = pmi_mut - pmi_cross_ab - pmi_cross_ba + pmi_wt;
        if dd_pmi <= 0.0 {
            return 0.0;
        }
        let c_min_f = c_min as f32;
        let w_supp = c_min_f / (c_min_f + EPISTASIS_MARGINAL_SUPPORT_KAPPA);
        let r_mut = pmi_mut / (pmi_mut + EPISTASIS_PMI_CONTINUITY_TAU);
        0.25 * dd_pmi.clamp(0.0, 2.5) * r_mut * w_supp * mode_gate
    }

    /// Computes positive Horovitz & Fersht (1990) 4-state double-mutant cycle synergy for
    /// windowed DMS double-mutant ranking (`INV-W3A-1`), requiring `c_min > 0`, `c_mut_ab > 0`,
    /// `PMI(mut_a, mut_b) > 0.0`, and `dd_pmi > 0.0`, ramped continuously across `PMI = 0^+`.
    #[inline]
    #[must_use]
    pub fn double_mutant_cycle_synergy(
        &self,
        col_a: usize,
        ref_a: Residue,
        mut_a: Residue,
        col_b: usize,
        ref_b: Residue,
        mut_b: Residue,
    ) -> f32 {
        let Some(st) = self.pairwise_cycle_stats(col_a, ref_a, mut_a, col_b, ref_b, mut_b) else {
            return 0.0;
        };
        if st.c_mut_ab == 0 {
            return 0.0;
        }
        Self::double_mutant_synergy_from_cycle(
            st.c_min,
            st.pmi_mut,
            st.pmi_wt,
            st.pmi_cross_ab,
            st.pmi_cross_ba,
            st.mode_gate,
        )
    }

    /// Computes coverage-damped Dunn et al. (2008) APC-corrected Mutual Information (`mi_apc_bits >= 0.0`)
    /// from pre-extracted active residue bitmask slices (`INV-W3A-1`).
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Non-negative MI_APC bits in [0, log2(20)] fit cleanly in f32"
    )]
    fn column_pair_mi_apc_bits_prehoisted(
        &self,
        col_a: usize,
        obs_a: &[SampledRowBitmask],
        col_b: usize,
        obs_b: &[SampledRowBitmask],
    ) -> f32 {
        let non_gap_a = self.col_residue_masks[col_a][NON_GAP_BITMASK_SLOT];
        let non_gap_b = self.col_residue_masks[col_b][NON_GAP_BITMASK_SLOT];
        let damped_mi = column_pair_damped_mi_bits_prehoisted(obs_a, non_gap_a, obs_b, non_gap_b);
        if damped_mi <= 0.0 {
            return 0.0;
        }
        let col_apc_marginal = self.col_apc_marginal();
        let ma = f64::from(col_apc_marginal.get(col_a).copied().unwrap_or(0.0));
        let mb = f64::from(col_apc_marginal.get(col_b).copied().unwrap_or(0.0));
        let mean_mi = f64::from(self.mean_apc_mi());
        let apc = if mean_mi > 1e-9 {
            (ma * mb) / mean_mi
        } else {
            0.0
        };
        (damped_mi - apc).max(0.0) as f32
    }

    fn prepare_dms_window_context(
        &self,
        base_residues: Option<&[Residue]>,
        span_start_1idx: u16,
        span_end_1idx: u16,
        mpnn_context: Option<BatchMpnnContext<'_>>,
    ) -> anyhow::Result<PreparedDmsWindowContext> {
        let c_len = self.centroid_residues.len();
        if c_len == 0 {
            anyhow::bail!("Cluster centroid has zero length");
        }
        let non_empty_construct = base_residues.filter(|r| !r.is_empty());
        let (frame_len, frame_label) = match non_empty_construct {
            Some(res) => (res.len(), "construct"),
            None => (c_len, "centroid"),
        };
        let _ = validate_dms_window_span(frame_len, span_start_1idx, span_end_1idx, frame_label)?;

        let Some(construct_residues) = non_empty_construct else {
            return self.prepare_centroid_dms_window_context(span_start_1idx, span_end_1idx);
        };

        let construct_span = ConstructSpan1::from_raw_1based(span_start_1idx, span_end_1idx)
            .ok_or_else(|| anyhow::anyhow!("Invalid construct scan_mutagenesis_span"))?;
        let proj = FrameProjection::<Construct, CentroidCol>::build(
            construct_residues,
            &self.centroid_residues,
        );
        let mut base_at_col = vec![None; c_len];
        let mut col_to_construct_pos1 = vec![None; c_len];
        for c_idx in 0..c_len {
            if let Some(c_pos0) = proj.project_back_raw_0based(c_idx)
                && let Some(&aa) = construct_residues.get(c_pos0.as_usize())
            {
                base_at_col[c_idx] = Some(aa);
                col_to_construct_pos1[c_idx] = Some(c_pos0.to_1based());
            }
        }

        let (targets, unaligned_positions) = collect_construct_dms_window_targets(
            construct_residues,
            &proj,
            span_start_1idx..=span_end_1idx,
            mpnn_context,
        );

        let centroid_span = if let (Some(min_c), Some(max_c)) = (
            targets.iter().filter_map(|t| t.col_1based).min(),
            targets.iter().filter_map(|t| t.col_1based).max(),
        ) {
            CentroidColSpan1::try_new(min_c, max_c)
        } else {
            None
        };

        Ok(PreparedDmsWindowContext {
            target: DmsWindowTarget::Construct {
                span: construct_span,
            },
            centroid_span,
            targets,
            unaligned_positions,
            base_at_col,
            col_to_construct_pos1,
        })
    }

    fn prepare_centroid_dms_window_context(
        &self,
        span_start_1idx: u16,
        span_end_1idx: u16,
    ) -> anyhow::Result<PreparedDmsWindowContext> {
        let c_len = self.centroid_residues.len();
        let centroid_span = CentroidColSpan1::from_raw_1based(span_start_1idx, span_end_1idx)
            .ok_or_else(|| anyhow::anyhow!("Invalid centroid scan_mutagenesis_span"))?;
        let base_at_col = self.centroid_residues.iter().copied().map(Some).collect();
        let col_to_construct_pos1 = vec![None; c_len];
        let mut targets = Vec::with_capacity(centroid_span.len());
        for col_1 in span_start_1idx..=span_end_1idx {
            let Some(col_pos1) = CentroidCol1::new(col_1) else {
                continue;
            };
            let col_idx = usize::from(col_1 - 1);
            targets.push(DmsWindowTargetSite {
                col_idx: Some(col_idx),
                col_1based: Some(col_pos1),
                construct_pos: None,
                mpnn_atom_override: None,
                ref_aa: self.centroid_residues[col_idx],
            });
        }
        Ok(PreparedDmsWindowContext {
            target: DmsWindowTarget::Centroid {
                span: centroid_span,
            },
            centroid_span: Some(centroid_span),
            targets,
            unaligned_positions: Vec::new(),
            base_at_col,
            col_to_construct_pos1,
        })
    }

    #[inline]
    fn is_dms_target_locked(
        &self,
        target: &DmsWindowTargetSite,
        extra_locked_construct_mask: Option<&[bool]>,
    ) -> bool {
        if let Some(col_idx) = target.col_idx
            && self
                .ultraconserved_flags
                .get(col_idx)
                .copied()
                .unwrap_or(false)
        {
            return true;
        }
        extra_locked_construct_mask.is_some_and(|mask| {
            target.construct_pos.is_some_and(|pos1| {
                mask.get(pos1.to_0based().as_usize())
                    .copied()
                    .unwrap_or(false)
            })
        })
    }

    fn compute_window_locked_positions(
        &self,
        targets: &[DmsWindowTargetSite],
        extra_locked_construct_mask: Option<&[bool]>,
    ) -> Vec<u16> {
        let mut locked = Vec::new();
        for target in targets {
            if self.is_dms_target_locked(target, extra_locked_construct_mask)
                && let Some(pos) = target
                    .construct_pos
                    .map(ConstructPos1::get)
                    .or_else(|| target.col_1based.map(CentroidCol1::get))
            {
                locked.push(pos);
            }
        }
        locked
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Evaluated single mutants <= 1280 fit in u32"
    )]
    fn sweep_window_single_mutants(
        &self,
        ctx: &PreparedDmsWindowContext,
        opts: WindowedDmsScanOptions<'_>,
    ) -> (Vec<DmsSingleMutantEntry>, u32) {
        if ctx.targets.is_empty() {
            return (Vec::new(), 0);
        }
        let extra_locked_construct_mask = opts.extra_locked_construct_mask;
        let mpnn_context = opts.mpnn_context;
        let redox_regime = opts.redox_regime;

        let mut singles = Vec::with_capacity(ctx.targets.len() * 19);
        for target in &ctx.targets {
            if self.is_dms_target_locked(target, extra_locked_construct_mask) {
                continue;
            }
            let ref_aa = target.ref_aa;
            let ref_char = ref_aa.to_char();

            if let Some(col_idx) = target.col_idx
                && let Some(col_1idx) = target.col_1based
            {
                let (ref_indep, ref_epi) = self.site_delta_e_parts(col_idx, ref_aa);
                let display_pos = target
                    .construct_pos
                    .map_or(col_1idx.get(), ConstructPos1::get);
                let site_fusion = self.resolve_dms_site_fusion(mpnn_context, col_idx);
                let mapped_ref_ddg = match site_fusion {
                    DmsSiteFusion::Mapped3d(col) => {
                        mpnn_row_ref_baseline(col.row, ref_aa).into_finite()
                    }
                    DmsSiteFusion::MsaOnly | DmsSiteFusion::UnmodeledIdrIn3d(_) => None,
                };

                for &cand_aa in &Residue::ALL[..20] {
                    if cand_aa == ref_aa {
                        continue;
                    }
                    let (cand_indep, cand_epi) = self.site_delta_e_parts(col_idx, cand_aa);
                    let raw_indep = cand_indep - ref_indep;
                    let raw_epi = cand_epi - ref_epi;
                    let (composite_score, mpnn_3d_delta_e, reported_epi) = match site_fusion {
                        DmsSiteFusion::MsaOnly => (raw_indep + raw_epi, None, raw_epi),
                        DmsSiteFusion::UnmodeledIdrIn3d(base) => {
                            let epi_w = base.msa_eff_epi();
                            (
                                base.msa_eff * raw_indep + epi_w * raw_epi,
                                None,
                                if epi_w == 0.0 { 0.0 } else { raw_epi },
                            )
                        }
                        DmsSiteFusion::Mapped3d(col) => match mapped_ref_ddg.and_then(|ref_ddg| {
                            mpnn_relative_ddg_from_baseline(col.row, ref_ddg, cand_aa.as_usize())
                                .into_finite()
                        }) {
                            Some(ddg) => {
                                let terms = col.scale.asymmetric_terms_from_baseline(
                                    col.baseline,
                                    raw_indep,
                                    raw_epi,
                                    ddg,
                                );
                                let fused = (terms.msa_eff_indep * raw_indep
                                    + terms.w_eff * (col.scale.alpha * terms.ddg_eff))
                                    + terms.msa_eff_epi * raw_epi;
                                let eff_epi = if terms.msa_eff_epi == 0.0 {
                                    0.0
                                } else {
                                    raw_epi
                                };
                                (fused, Some(ddg), eff_epi)
                            }
                            None => (raw_indep + raw_epi, None, raw_epi),
                        },
                    };
                    let mut_char = cand_aa.to_char();
                    singles.push(DmsSingleMutantEntry {
                        rank: 0,
                        centroid_col: Some(col_1idx),
                        construct_pos: target.construct_pos,
                        wt_aa: ref_char,
                        mut_aa: mut_char,
                        mutation_code: format!("{ref_char}{display_pos}{mut_char}"),
                        composite_score,
                        msa_delta_e: Some(raw_indep),
                        epistatic_penalty: Some(reported_epi),
                        mpnn_3d_delta_e,
                        ultraconserved: false,
                        redox_cys_warning: redox_regime.flags_unpaired_cys(ref_aa, cand_aa),
                    });
                }
            } else if let Some(atom_idx) = target.mpnn_atom_override
                && let Some(mpnn) = mpnn_context
                && let Some(pos1) = target.construct_pos
            {
                Self::sweep_dms_overhang_target_singles(
                    ref_aa,
                    pos1,
                    atom_idx,
                    mpnn,
                    redox_regime,
                    &mut singles,
                );
            }
        }
        let evaluated = singles.len() as u32;
        (singles, evaluated)
    }

    fn sweep_dms_overhang_target_singles(
        ref_aa: Residue,
        pos1: ConstructPos1,
        atom_idx: usize,
        mpnn: BatchMpnnContext<'_>,
        redox_regime: CompartmentRedoxRegime,
        singles: &mut Vec<DmsSingleMutantEntry>,
    ) {
        let Some(row) = mpnn.ddg_log_odds.get(atom_idx) else {
            return;
        };
        let Some(ref_ddg) = mpnn_row_ref_baseline(row, ref_aa).into_finite() else {
            return;
        };
        let site_rel = mpnn
            .atom_reliability
            .and_then(|rel| rel.get(atom_idx).copied());
        let cofactor_blind = mpnn.site_safety.is_cofactor_blind_atom(atom_idx);
        let ref_char = ref_aa.to_char();
        let display_pos = pos1.get();
        for &cand_aa in &Residue::ALL[..20] {
            if cand_aa == ref_aa {
                continue;
            }
            let Some(ddg) =
                mpnn_relative_ddg_from_baseline(row, ref_ddg, cand_aa.as_usize()).into_finite()
            else {
                continue;
            };
            let Some(composite_score) =
                mpnn.scale
                    .combine_3d_only_overhang_site_with_safety(ddg, site_rel, cofactor_blind)
            else {
                continue;
            };
            let mut_char = cand_aa.to_char();
            singles.push(DmsSingleMutantEntry {
                rank: 0,
                centroid_col: None,
                construct_pos: Some(pos1),
                wt_aa: ref_char,
                mut_aa: mut_char,
                mutation_code: format!("{ref_char}{display_pos}{mut_char}"),
                composite_score,
                msa_delta_e: None,
                epistatic_penalty: None,
                mpnn_3d_delta_e: Some(ddg),
                ultraconserved: false,
                redox_cys_warning: redox_regime.flags_unpaired_cys(ref_aa, cand_aa),
            });
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Window column indices <= 65535 fit in u16"
    )]
    fn sweep_window_double_mutants(
        &self,
        ctx: &PreparedDmsWindowContext,
        opts: WindowedDmsScanOptions<'_>,
    ) -> (Vec<DmsDoubleMutantEntry>, u32) {
        let extra_locked_construct_mask = opts.extra_locked_construct_mask;
        let mpnn_context = opts.mpnn_context;
        let redox_regime = opts.redox_regime;
        if self.sampled_rows == 0
            || ctx.targets.is_empty()
            || !self.effective_neff.is_finite()
            || self.effective_neff < MIN_EPISTASIS_PAIRWISE_NEFF
        {
            return (Vec::new(), 0);
        }

        let candidate_pairs =
            self.select_window_coupled_column_pairs(ctx, extra_locked_construct_mask);
        let mut doubles = Vec::new();
        let mut evaluated_double_mutants = 0u32;

        for (col_a, col_b, mi_apc_bits) in candidate_pairs {
            if !mi_apc_bits.is_finite()
                || mi_apc_bits <= 0.0
                || !self.are_columns_coupled_3d(col_a, col_b)
            {
                continue;
            }
            let (Some(ref_a), Some(ref_b)) = (ctx.base_at_col[col_a], ctx.base_at_col[col_b])
            else {
                continue;
            };
            let pos_a_construct = ctx.col_to_construct_pos1[col_a];
            let pos_b_construct = ctx.col_to_construct_pos1[col_b];
            if ctx.target.coordinate_frame() == DmsCoordinateFrame::Construct
                && (pos_a_construct.is_none() || pos_b_construct.is_none())
            {
                continue;
            }
            let (Some(col_a_1idx), Some(col_b_1idx)) = (
                CentroidCol1::new((col_a + 1) as u16),
                CentroidCol1::new((col_b + 1) as u16),
            ) else {
                continue;
            };
            let pair = DmsCoupledPairSpec {
                col_a,
                col_b,
                col_a_1idx,
                col_b_1idx,
                pos_a_construct,
                pos_b_construct,
                ref_a,
                ref_b,
                mi_apc_bits,
            };
            evaluated_double_mutants =
                evaluated_double_mutants.saturating_add(self.sweep_coupled_pair_double_mutants(
                    pair,
                    mpnn_context,
                    redox_regime,
                    &mut doubles,
                ));
        }

        (doubles, evaluated_double_mutants)
    }

    #[inline]
    fn blend_dms_site_delta_parts(
        raw_indep: f32,
        raw_epi: f32,
        site_fusion: DmsSiteFusion<'_>,
        ref_aa: Residue,
        alt_aa: Residue,
    ) -> f32 {
        match site_fusion {
            DmsSiteFusion::MsaOnly => raw_indep + raw_epi,
            DmsSiteFusion::UnmodeledIdrIn3d(base) => {
                base.msa_eff * raw_indep + base.msa_eff_epi() * raw_epi
            }
            DmsSiteFusion::Mapped3d(col) => {
                match mpnn_relative_ddg(col.row, ref_aa, alt_aa).into_finite() {
                    Some(ddg) => {
                        let terms = col.scale.asymmetric_terms_from_baseline(
                            col.baseline,
                            raw_indep,
                            raw_epi,
                            ddg,
                        );
                        (terms.msa_eff_indep * raw_indep
                            + terms.w_eff * (col.scale.alpha * terms.ddg_eff))
                            + terms.msa_eff_epi * raw_epi
                    }
                    None => raw_indep + raw_epi,
                }
            }
        }
    }

    #[inline]
    fn resolve_dms_site_fusion<'a>(
        &self,
        mpnn_context: Option<BatchMpnnContext<'a>>,
        col_idx: usize,
    ) -> DmsSiteFusion<'a> {
        let Some(m) = mpnn_context else {
            return DmsSiteFusion::MsaOnly;
        };
        let col_cons = self.column_conservation(col_idx);
        let Some(atom) = m.col_to_mpnn_atom.get(col_idx).copied().flatten() else {
            return DmsSiteFusion::UnmodeledIdrIn3d(
                m.scale.unmodeled_site_fusion_baseline(col_cons),
            );
        };
        let Some(row) = m.ddg_log_odds.get(atom) else {
            return DmsSiteFusion::UnmodeledIdrIn3d(
                m.scale.unmodeled_site_fusion_baseline(col_cons),
            );
        };
        let site_rel = m.atom_reliability.and_then(|rel| rel.get(atom).copied());
        let cofactor_blind = m.site_safety.is_cofactor_blind_atom(atom);
        let baseline = m
            .scale
            .site_fusion_baseline_with_safety(site_rel, col_cons, cofactor_blind);
        DmsSiteFusion::Mapped3d(DmsMpnnColumn {
            scale: m.scale,
            row,
            baseline,
        })
    }

    fn sweep_coupled_pair_mut_b(
        &self,
        pair: DmsCoupledPairSpec,
        mut_a: Residue,
        mut_mask_a: SampledRowBitmask,
        a_ctx: (u32, u32, f32, f32),
        b_ctx: &CoupledPairSweepB<'_>,
        doubles: &mut Vec<DmsDoubleMutantEntry>,
    ) -> u32 {
        let (c_mut_a, c_min_a, pmi_cross_ab, delta_a) = a_ctx;
        let mut evaluated = 0u32;
        for &mut_b in &Residue::ALL[..20] {
            let b_idx = mut_b.as_usize();
            if b_idx == b_ctx.ref_b_idx {
                continue;
            }
            evaluated = evaluated.saturating_add(1);
            let c_mut_b = b_ctx.c_mut_b_arr[b_idx];
            let c_mut_ab = if c_mut_b == 0 {
                0
            } else {
                mut_mask_a.and_popcnt(b_ctx.masks_b[b_idx])
            };
            if c_mut_ab == 0 {
                continue;
            }
            let pmi_mut = pairwise_epistatic_log2_bits(c_mut_ab, c_mut_a, c_mut_b, b_ctx.n_ij);
            let epistatic_synergy = Self::double_mutant_synergy_from_cycle(
                c_min_a.min(c_mut_b),
                pmi_mut,
                b_ctx.pmi_wt,
                pmi_cross_ab,
                b_ctx.pmi_cross_ba_arr[b_idx],
                b_ctx.mode_gate,
            ) * b_ctx.synergy_scale;
            if epistatic_synergy <= 0.0 {
                continue;
            }
            let (cand_indep_b, cand_epi_b) = self.site_delta_e_parts(pair.col_b, mut_b);
            let delta_b = Self::blend_dms_site_delta_parts(
                cand_indep_b - b_ctx.base_indep_b,
                cand_epi_b - b_ctx.base_epi_b,
                b_ctx.fusion_b,
                pair.ref_b,
                mut_b,
            );
            doubles.push(build_dms_double_mutant_entry(
                pair,
                mut_a,
                mut_b,
                delta_a + delta_b,
                epistatic_synergy,
                b_ctx.redox_regime,
            ));
        }
        evaluated
    }

    fn sweep_coupled_pair_double_mutants(
        &self,
        pair: DmsCoupledPairSpec,
        mpnn_context: Option<BatchMpnnContext<'_>>,
        redox_regime: CompartmentRedoxRegime,
        doubles: &mut Vec<DmsDoubleMutantEntry>,
    ) -> u32 {
        let (ref_a_idx, ref_b_idx) = (pair.ref_a.as_usize(), pair.ref_b.as_usize());
        if ref_a_idx >= 20 || ref_b_idx >= 20 {
            return 0;
        }
        let (masks_a, masks_b) = (
            &self.col_residue_masks[pair.col_a],
            &self.col_residue_masks[pair.col_b],
        );
        let (non_gap_a, non_gap_b) = (masks_a[NON_GAP_BITMASK_SLOT], masks_b[NON_GAP_BITMASK_SLOT]);
        let n_ij = non_gap_a.and_popcnt(non_gap_b);
        if n_ij == 0 {
            return 0;
        }
        let (wt_mask_a, wt_mask_b) = (masks_a[ref_a_idx], masks_b[ref_b_idx]);
        let (c_wt_a, c_wt_b) = (
            wt_mask_a.and_popcnt(non_gap_b),
            wt_mask_b.and_popcnt(non_gap_a),
        );
        if c_wt_a == 0 || c_wt_b == 0 {
            return 0;
        }

        let pmi_wt =
            pairwise_epistatic_log2_bits(wt_mask_a.and_popcnt(wt_mask_b), c_wt_a, c_wt_b, n_ij);
        let mode_gate = self.column_pair_mode_gate(pair.col_a, pair.col_b);
        let c_wt_min = c_wt_a.min(c_wt_b);
        let (c_mut_b_arr, pmi_cross_ba_arr) =
            precompute_mut_b_cross_pmi(masks_b, ref_b_idx, non_gap_a, wt_mask_a, c_wt_a, n_ij);

        let (base_indep_a, base_epi_a) = self.site_delta_e_parts(pair.col_a, pair.ref_a);
        let (base_indep_b, base_epi_b) = self.site_delta_e_parts(pair.col_b, pair.ref_b);
        let fusion_a = self.resolve_dms_site_fusion(mpnn_context, pair.col_a);
        let fusion_b = self.resolve_dms_site_fusion(mpnn_context, pair.col_b);
        let synergy_scale = match (fusion_a, fusion_b) {
            (DmsSiteFusion::MsaOnly, DmsSiteFusion::MsaOnly) => 1.0_f32,
            (a, b) => f32::midpoint(a.msa_eff_epi(), b.msa_eff_epi()),
        };
        let b_ctx = CoupledPairSweepB {
            ref_b_idx,
            masks_b,
            c_mut_b_arr: &c_mut_b_arr,
            pmi_cross_ba_arr: &pmi_cross_ba_arr,
            pmi_wt,
            mode_gate,
            synergy_scale,
            base_indep_b,
            base_epi_b,
            fusion_b,
            n_ij,
            redox_regime,
        };
        let mut evaluated = 0u32;

        for &mut_a in &Residue::ALL[..20] {
            let a_idx = mut_a.as_usize();
            if a_idx == ref_a_idx || masks_a[a_idx].is_empty() {
                continue;
            }
            let mut_mask_a = masks_a[a_idx];
            let c_mut_a = mut_mask_a.and_popcnt(non_gap_b);
            if c_mut_a == 0 {
                continue;
            }
            let pmi_cross_ab = pairwise_epistatic_log2_bits(
                mut_mask_a.and_popcnt(wt_mask_b),
                c_mut_a,
                c_wt_b,
                n_ij,
            );
            let (cand_indep_a, cand_epi_a) = self.site_delta_e_parts(pair.col_a, mut_a);
            let delta_a = Self::blend_dms_site_delta_parts(
                cand_indep_a - base_indep_a,
                cand_epi_a - base_epi_a,
                fusion_a,
                pair.ref_a,
                mut_a,
            );
            evaluated = evaluated.saturating_add(self.sweep_coupled_pair_mut_b(
                pair,
                mut_a,
                mut_mask_a,
                (c_mut_a, c_wt_min.min(c_mut_a), pmi_cross_ab, delta_a),
                &b_ctx,
                doubles,
            ));
        }
        evaluated
    }

    fn select_window_coupled_column_pairs(
        &self,
        ctx: &PreparedDmsWindowContext,
        extra_locked_construct_mask: Option<&[bool]>,
    ) -> Vec<(usize, usize, f32)> {
        // INV-DMS-MUTABLE-ONLY-5: filter locked columns BEFORE ranking and applying the 24-pair
        // cap so couplings touching ultraconserved/cofactor sites never starve mutable pairs.
        let mutable_targets: Vec<DmsWindowTargetSite> = ctx
            .targets
            .iter()
            .copied()
            .filter(|t| !self.is_dms_target_locked(t, extra_locked_construct_mask))
            .collect();
        if mutable_targets.len() < 2 {
            return Vec::new();
        }
        let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
        let frame = self.epistasis_report.coordinate_frame;
        for c in &self.epistasis_report.top_couplings {
            if !c.mi_apc_bits.is_finite() || c.mi_apc_bits <= 0.0 {
                continue;
            }
            let Some((ci0, cj0)) = c
                .col_i
                .as_centroid_col0(frame)
                .zip(c.col_j.as_centroid_col0(frame))
            else {
                continue;
            };
            let ci = ci0.as_usize();
            let cj = cj0.as_usize();
            let (lo, hi) = if ci <= cj { (ci, cj) } else { (cj, ci) };
            let lo_in_mutable = mutable_targets.iter().any(|t| t.col_idx == Some(lo));
            let hi_in_mutable = mutable_targets.iter().any(|t| t.col_idx == Some(hi));
            let in_window = lo_in_mutable && hi_in_mutable;
            let both_present_in_base = ctx.base_at_col.get(lo).copied().flatten().is_some()
                && ctx.base_at_col.get(hi).copied().flatten().is_some();
            if in_window
                && both_present_in_base
                && self.are_columns_coupled_3d(lo, hi)
                && !pairs.iter().any(|&(a, b, _)| a == lo && b == hi)
            {
                pairs.push((lo, hi, c.mi_apc_bits));
                if pairs.len() >= 24 {
                    return pairs;
                }
            }
        }

        if pairs.len() >= 24 {
            return pairs;
        }
        let Some(active_csr) = (match self.gating_mode {
            EpistasisGatingMode::Contact3dGated => self.contacts_3d.as_ref(),
            EpistasisGatingMode::ApcBackgroundCorrected => self.apc_coupled_pairs(),
        }) else {
            return pairs;
        };

        // Evaluate all in-window mutable CSR edges and rank descending by `mi_apc_bits` before
        // capping at 24 in BOTH Contact3dGated and ApcBackgroundCorrected modes (`INV-W3A-1`).
        let mut extra_pairs = if self.gating_mode == EpistasisGatingMode::ApcBackgroundCorrected
            && let Some(edge_mi) = self
                .apc_coupled_mi_bits
                .0
                .as_deref()
                .filter(|w| w.len() == active_csr.neighbors.len())
        {
            Self::collect_weighted_apc_window_pairs(&mutable_targets, active_csr, edge_mi, &pairs)
        } else {
            self.collect_unweighted_csr_window_pairs(&mutable_targets, active_csr, &pairs)
        };
        if !extra_pairs.is_empty() {
            extra_pairs.sort_unstable_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
            for pair in extra_pairs {
                if pairs.len() >= 24 {
                    break;
                }
                pairs.push(pair);
            }
        }
        pairs
    }

    fn collect_weighted_apc_window_pairs(
        targets: &[DmsWindowTargetSite],
        active_csr: &HoistedColumn3dContacts,
        edge_mi: &[f32],
        existing: &[(usize, usize, f32)],
    ) -> Vec<(usize, usize, f32)> {
        let mut win_cols: Vec<usize> = targets.iter().filter_map(|t| t.col_idx).collect();
        win_cols.sort_unstable();
        win_cols.dedup();
        if win_cols.len() < 2 {
            return Vec::new();
        }
        let max_win_col = win_cols[win_cols.len() - 1];
        let mut extra_pairs: Vec<(usize, usize, f32)> = Vec::new();
        for &col_a in &win_cols {
            let Some(&s_u32) = active_csr.offsets.get(col_a) else {
                continue;
            };
            let Some(&e_u32) = active_csr.offsets.get(col_a + 1) else {
                continue;
            };
            let s = s_u32 as usize;
            let Some(neighbors) = active_csr.neighbors.get(s..e_u32 as usize) else {
                continue;
            };
            let min_col_b = col_a.saturating_add(super::MIN_EPISTASIS_SEQ_SEP);
            let start_nb = neighbors.partition_point(|&nb| usize::from(nb) < min_col_b);
            for (rel_idx, &nb_u16) in neighbors[start_nb..].iter().enumerate() {
                let col_b = usize::from(nb_u16);
                if col_b > max_win_col {
                    break;
                }
                if win_cols.binary_search(&col_b).is_err()
                    || existing.iter().any(|&(x, y, _)| x == col_a && y == col_b)
                {
                    continue;
                }
                let mi_apc_bits = edge_mi[s + start_nb + rel_idx];
                if mi_apc_bits.is_finite() && mi_apc_bits > 0.0 {
                    extra_pairs.push((col_a, col_b, mi_apc_bits));
                }
            }
        }
        extra_pairs
    }

    fn collect_unweighted_csr_window_pairs(
        &self,
        targets: &[DmsWindowTargetSite],
        active_csr: &HoistedColumn3dContacts,
        existing: &[(usize, usize, f32)],
    ) -> Vec<(usize, usize, f32)> {
        let (poly_entries, obs_slab) = self.hoist_window_polymorphic_bitmasks(targets);
        if poly_entries.len() < 2 {
            return Vec::new();
        }
        let max_poly_col = poly_entries[poly_entries.len() - 1].0;
        let mut extra_pairs: Vec<(usize, usize, f32)> = Vec::new();
        for &(col_a, start_a, end_a) in &poly_entries {
            let obs_a = &obs_slab[start_a..end_a];
            let Some(&s_u32) = active_csr.offsets.get(col_a) else {
                continue;
            };
            let Some(&e_u32) = active_csr.offsets.get(col_a + 1) else {
                continue;
            };
            let Some(neighbors) = active_csr.neighbors.get(s_u32 as usize..e_u32 as usize) else {
                continue;
            };
            let min_col_b = col_a.saturating_add(super::MIN_EPISTASIS_SEQ_SEP);
            let start_nb = neighbors.partition_point(|&nb| usize::from(nb) < min_col_b);
            for &nb_u16 in &neighbors[start_nb..] {
                let col_b = usize::from(nb_u16);
                if col_b > max_poly_col {
                    break;
                }
                let Ok(slot_b) = poly_entries.binary_search_by_key(&col_b, |&(c, _, _)| c) else {
                    continue;
                };
                if existing.iter().any(|&(x, y, _)| x == col_a && y == col_b) {
                    continue;
                }
                let (_, start_b, end_b) = poly_entries[slot_b];
                let obs_b = &obs_slab[start_b..end_b];
                let mi_apc_bits =
                    self.column_pair_mi_apc_bits_prehoisted(col_a, obs_a, col_b, obs_b);
                if mi_apc_bits.is_finite() && mi_apc_bits > 0.0 {
                    extra_pairs.push((col_a, col_b, mi_apc_bits));
                }
            }
        }
        extra_pairs
    }

    fn hoist_window_polymorphic_bitmasks(
        &self,
        targets: &[DmsWindowTargetSite],
    ) -> (Vec<(usize, usize, usize)>, Vec<SampledRowBitmask>) {
        // Hoist non-empty residue bitmasks once per polymorphic window column (<= 64 cols)
        // into a flat 1D slab sorted by descending popcount so `rem_a == 0` short-circuits early.
        let mut poly_entries: Vec<(usize, usize, usize)> = Vec::with_capacity(targets.len());
        let mut obs_slab: Vec<SampledRowBitmask> = Vec::with_capacity(targets.len() * 8);
        for t in targets {
            let Some(col_idx) = t.col_idx else {
                continue;
            };
            if let Some(masks) = self.col_residue_masks.get(col_idx) {
                let start = obs_slab.len();
                for &m in &masks[..20] {
                    if !m.is_empty() {
                        obs_slab.push(m);
                    }
                }
                let end = obs_slab.len();
                if end - start >= 2 {
                    obs_slab[start..end].sort_unstable_by_key(|m| std::cmp::Reverse(m.popcnt()));
                    poly_entries.push((col_idx, start, end));
                } else {
                    obs_slab.truncate(start);
                }
            }
        }
        poly_entries.sort_unstable_by_key(|&(c, _, _)| c);
        (poly_entries, obs_slab)
    }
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

/// Hoisted per-assay WT alignment enabling $O(d)$ (`O(1)` for single mutants) scoring of DMS
/// variants relative to WT with exact algebraic equivalence to
/// `evaluate_construct_residues(variant) - evaluate_construct_residues(wt)` (`INV-S3A-1`).
#[derive(Clone, Debug)]
pub struct HoistedWtEpistasisContext {
    wt_at_col: Vec<Option<Residue>>,
    construct_to_col: Vec<Option<usize>>,
    wt_summary: ConstructFitnessSummary,
}

impl HoistedWtEpistasisContext {
    fn empty(wt_len: usize, c_len: usize) -> Self {
        Self {
            wt_at_col: vec![None; c_len],
            construct_to_col: vec![None; wt_len],
            wt_summary: ConstructFitnessSummary::default(),
        }
    }

    /// Returns the hoisted wild-type construct fitness summary against the cluster centroid.
    #[inline]
    #[must_use]
    pub const fn wt_summary(&self) -> &ConstructFitnessSummary {
        &self.wt_summary
    }

    /// Returns the 0-based centroid column corresponding to 0-based WT construct position `pos_0based`.
    #[inline]
    #[must_use]
    pub fn construct_pos_to_col(&self, pos_0based: usize) -> Option<usize> {
        self.construct_to_col.get(pos_0based).copied().flatten()
    }

    /// Evaluates `muts` (`(wt_pos_0based, mut_aa)`) relative to the hoisted WT construct in $O(d)$
    /// (`O(1)` for single mutants) with zero heap cloning of `wt_at_col` (`INV-S3A-1`, `INV-S3A-2`).
    #[must_use]
    pub fn evaluate_wt_delta_construct_mutations(
        &self,
        table: &HoistedClusterEpistasisTable,
        muts: &[(usize, Residue)],
    ) -> WtDeltaFitness {
        let mut mapped: Vec<(usize, Residue, Residue)> = Vec::with_capacity(muts.len());
        for &(pos_0based, mut_aa) in muts {
            let Some(col_idx) = self.construct_pos_to_col(pos_0based) else {
                continue;
            };
            let Some(wt_aa) = self.wt_at_col.get(col_idx).copied().flatten() else {
                continue;
            };
            if let Some(existing) = mapped.iter_mut().find(|(c, _, _)| *c == col_idx) {
                existing.2 = mut_aa;
            } else {
                mapped.push((col_idx, wt_aa, mut_aa));
            }
        }
        mapped.retain(|&(_, wt_aa, mut_aa)| wt_aa != mut_aa);
        let mapped_mutations = u16::try_from(mapped.len()).unwrap_or(u16::MAX);
        if mapped.is_empty() {
            return WtDeltaFitness::default();
        }

        let mut delta_e_indep = 0.0f32;
        let mut delta_e_epistatic = 0.0f32;
        for &(col_u, wt_u, mut_u) in &mapped {
            let (mut_indep, mut_epi) = table.site_delta_e_parts(col_u, mut_u);
            let (wt_indep, wt_epi) = table.site_delta_e_parts(col_u, wt_u);
            delta_e_indep += mut_indep - wt_indep;
            delta_e_epistatic += mut_epi - wt_epi;
        }
        WtDeltaFitness {
            delta_e_indep,
            delta_e_epistatic,
            delta_e_total: delta_e_indep + delta_e_epistatic,
            mapped_mutations,
        }
    }
}

/// Ranks mutated sites by descending $|\Delta E_{\text{indep}}|$ when `sites.len() > MAX_CONSTRUCT_MUTATED_SITES` (`512`),
/// retaining the top `512` highest-impact mutations and restoring ascending `col_idx` order (`INV-MUTATED-SITES-RANKED-512`).
fn rank_and_cap_mutated_sites(sites: &mut Vec<ProjectedMutatedSite>) {
    if sites.len() > MAX_CONSTRUCT_MUTATED_SITES {
        sites.sort_by(|a, b| {
            b.indep_delta_e
                .abs()
                .total_cmp(&a.indep_delta_e.abs())
                .then_with(|| a.col_idx.cmp(&b.col_idx))
        });
        sites.truncate(MAX_CONSTRUCT_MUTATED_SITES);
        sites.sort_by_key(|s| s.col_idx);
    }
}

/// Strips detected synthetic terminal engineering cassettes and built-in solubility fusion tags
/// (e.g., `His6-TEV`, `His6-3C`, `His6-SUMO`, `His6-MBP-TEV`, `C-term Strep-II`) from a batch
/// candidate prior to centroid projection (`INV-D2-GLOCAL-HMM-AND-CORE-DEL-7`, `INV-W3A-2`,
/// `INV-BATCH-TAG-PEEL-1`), returning `(stripped_slice, construct_offset_0based)`.
#[must_use]
pub fn strip_non_homologous_terminal_cassette<'a>(
    residues: &'a [Residue],
    centroid: &[Residue],
) -> (&'a [Residue], usize) {
    let res = strip_non_homologous_terminal_cassette_detailed(residues, centroid);
    (res.slice, res.offset0)
}

/// Detailed terminal cassette peeling returning both the cargo slice/offset and explicit flags
/// indicating whether an N-terminal or C-terminal synthetic cassette was stripped (`RW-3`).
///
/// - Built-in large fusions and un-proteased bare affinity runs are stripped **only** when the
///   overhang is non-homologous (`< 60%` exact identity) to the centroid's corresponding terminus,
///   protecting native SUMO/MBP/GST/Trx domains and native poly-His tracts.
/// - Explicit cleavable terminal protease cassettes (`n_protease.is_cleavable()` /
///   `c_protease.is_cleavable()`, e.g., `MGSSHHHHHHSSGENLYFQG`, `LEVLFQGP`, `LVPRGS`) are peeled
///   unconditionally so a PDB-contaminated cluster centroid carrying an engineered tag never
///   penalizes tagged vs. untagged WT constructs in parent-anchored or cold-batch mode.
#[must_use]
pub fn strip_non_homologous_terminal_cassette_detailed<'a>(
    residues: &'a [Residue],
    centroid: &[Residue],
) -> TerminalCassetteStripResult<'a> {
    const MIN_CORE_AFTER_STRIP: usize = 15;
    if residues.len() <= MIN_CORE_AFTER_STRIP || centroid.is_empty() {
        return TerminalCassetteStripResult {
            slice: residues,
            offset0: 0,
            stripped_n_cassette: false,
            stripped_c_cassette: false,
        };
    }
    let mut slice = residues;
    let mut offset0 = 0usize;
    let mut stripped_n_cassette = false;
    let mut stripped_c_cassette = false;

    // Step A: Built-in large solubility fusions (His6-SUMO, His6-MBP-TEV, GST, Trx, NusA, GB1)
    // guarded by centroid terminus non-homology so native fusion-homolog families stay intact.
    if let Some(hit) = crate::biophysics::detect_builtin_fusion_tag(
        crate::types::PolypeptideSlice::full_length(slice),
        crate::biophysics::SignalPeptideOverride::Predicted,
    ) {
        let mut s0 =
            usize::from(hit.cargo_span_1based.start_1based().saturating_sub(1)).min(slice.len());
        let e0 = usize::from(hit.cargo_span_1based.end_1based())
            .min(slice.len())
            .max(s0);
        if hit.terminus == crate::biophysics::FusionTagTerminus::NTerm {
            let peeled = crate::biophysics::peel_chained_n_terminal_protease(
                slice,
                crate::biophysics::ProteaseCutHit {
                    label: hit.protease_label,
                    motif_start: hit.scissile_cut_0based,
                    scissile_cut: hit.scissile_cut_0based,
                    motif_recognition_end: hit.motif_recognition_end_0based,
                },
                e0,
            );
            if peeled.motif_recognition_end > hit.motif_recognition_end_0based {
                s0 = peeled.motif_recognition_end.min(e0);
            }
        }
        let is_n_term = hit.terminus == crate::biophysics::FusionTagTerminus::NTerm;
        let overhang = if is_n_term {
            &slice[..s0]
        } else {
            &slice[e0..]
        };
        if !overhang.is_empty()
            && e0.saturating_sub(s0) >= MIN_CORE_AFTER_STRIP
            && !prefix_matches_terminus(overhang, centroid, is_n_term)
        {
            slice = &slice[s0..e0];
            offset0 = offset0.saturating_add(s0);
            if is_n_term {
                stripped_n_cassette = true;
            } else {
                stripped_c_cassette = true;
            }
        }
    }

    // Step B: Small terminal affinity / protease cassettes. Explicit cleavable protease cassettes
    // peel unconditionally; bare affinity runs retain the `< 60%` centroid non-homology guard.
    let cassette = crate::biophysics::scan_terminal_engineering_cassettes(slice, None);
    let mut s0 = cassette.n_synthetic_end.min(slice.len());
    let mut e0 = cassette.c_synthetic_start.min(slice.len()).max(s0);
    if s0 == 0 && e0 == slice.len() {
        return TerminalCassetteStripResult {
            slice,
            offset0,
            stripped_n_cassette,
            stripped_c_cassette,
        };
    }
    if s0 > 0
        && !cassette.n_protease.is_cleavable()
        && prefix_matches_terminus(&slice[..s0], centroid, true)
    {
        s0 = 0;
    }
    if e0 < slice.len()
        && !cassette.c_protease.is_cleavable()
        && prefix_matches_terminus(&slice[e0..], centroid, false)
    {
        e0 = slice.len();
    }
    if e0.saturating_sub(s0) >= MIN_CORE_AFTER_STRIP && (s0 > 0 || e0 < slice.len()) {
        if s0 > 0 {
            stripped_n_cassette = true;
        }
        if e0 < slice.len() {
            stripped_c_cassette = true;
        }
        TerminalCassetteStripResult {
            slice: &slice[s0..e0],
            offset0: offset0.saturating_add(s0),
            stripped_n_cassette,
            stripped_c_cassette,
        }
    } else {
        TerminalCassetteStripResult {
            slice,
            offset0,
            stripped_n_cassette,
            stripped_c_cassette,
        }
    }
}

#[inline]
#[must_use]
fn pct_id_from_counts(exact: usize, total: usize) -> f32 {
    if total == 0 {
        0.0
    } else {
        (exact as f32) * 100.0 / (total as f32)
    }
}

#[inline]
#[must_use]
fn min_batch_aligned_cols(ref_span_len: usize) -> u16 {
    u16::try_from((ref_span_len / 4).clamp(1, 20)).unwrap_or(20)
}

#[inline]
#[must_use]
fn aligned_column_pairwise_identity_pct(a: &[Option<Residue>], b: &[Option<Residue>]) -> f32 {
    let mut shared_matches = 0usize;
    let mut union_cols = 0usize;
    for (&lhs, &rhs) in a.iter().zip(b.iter()) {
        match (lhs, rhs) {
            (Some(ra), Some(rb)) => {
                union_cols += 1;
                if ra == rb {
                    shared_matches += 1;
                }
            }
            (Some(_), None) | (None, Some(_)) => {
                union_cols += 1;
            }
            (None, None) => {}
        }
    }
    pct_id_from_counts(shared_matches, union_cols)
}

/// Computes pairwise identity percentage over the shared aligned overlap `[shared_lo..=shared_hi]`
/// including internal non-terminal indels while excluding clean N-/C-terminal truncations
/// (`RW-3`). Used by `resolve_batch_mode_and_anchor` so parent truncation panels (e.g.,
/// `KRAS 1-169`, `p53 DBD 94-312`) remain in `BatchRankingMode::ParentAnchored`, while divergent
/// orthologs (`< 90%` shared+internal identity) route cleanly to `DivergentOrtholog`.
#[inline]
#[must_use]
fn shared_and_internal_pairwise_identity_pct(a: &[Option<Residue>], b: &[Option<Residue>]) -> f32 {
    let len = a.len().min(b.len());
    let mut shared_lo: Option<usize> = None;
    let mut shared_hi = 0usize;
    for i in 0..len {
        if a[i].is_some() && b[i].is_some() {
            shared_lo.get_or_insert(i);
            shared_hi = i;
        }
    }
    let Some(lo) = shared_lo else {
        return 0.0;
    };
    let mut shared_matches = 0usize;
    let mut internal_union = 0usize;
    for i in lo..=shared_hi {
        match (a[i], b[i]) {
            (Some(ra), Some(rb)) => {
                internal_union += 1;
                if ra == rb {
                    shared_matches += 1;
                }
            }
            (Some(_), None) | (None, Some(_)) => {
                internal_union += 1;
            }
            (None, None) => {}
        }
    }
    pct_id_from_counts(shared_matches, internal_union)
}

#[derive(Copy, Clone, Debug)]
struct BatchScoreAnchor {
    pure_msa_indep: f32,
    effective_msa_epi: f32,
    fused_total: f32,
    mpnn_raw_nats: Option<f32>,
}

pub(super) fn median_f32_slice(mut vals: Vec<f32>) -> Option<f32> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f32::total_cmp);
    let m = vals.len() / 2;
    let med = if vals.len() % 2 == 1 {
        vals[m]
    } else {
        f32::midpoint(vals[m - 1], vals[m])
    };
    med.is_finite().then_some(med)
}

fn aligned_median_anchor(candidates: &[EvaluatedBatchCandidate]) -> Option<BatchScoreAnchor> {
    let aligned_fused: Vec<f32> = candidates
        .iter()
        .filter(|c| c.outlier_kind.is_none())
        .map(|c| c.fused_total)
        .collect();
    if aligned_fused.is_empty() {
        return None;
    }
    let fused_total = median_f32_slice(aligned_fused).unwrap_or(0.0);
    let pure_msa_indep = median_f32_slice(
        candidates
            .iter()
            .filter(|c| c.outlier_kind.is_none())
            .map(|c| c.pure_msa_indep)
            .collect(),
    )
    .unwrap_or(0.0);
    let effective_msa_epi = median_f32_slice(
        candidates
            .iter()
            .filter(|c| c.outlier_kind.is_none())
            .map(|c| c.effective_msa_epi)
            .collect(),
    )
    .unwrap_or(0.0);
    let mpnn_raw_nats = candidates
        .iter()
        .filter(|c| c.outlier_kind.is_none())
        .map(|c| c.mpnn_raw_nats.filter(|v| v.is_finite()))
        .collect::<Option<Vec<f32>>>()
        .and_then(median_f32_slice);
    Some(BatchScoreAnchor {
        pure_msa_indep,
        effective_msa_epi,
        fused_total,
        mpnn_raw_nats,
    })
}

struct ResolvedBatchAnchor {
    ranking_mode: BatchRankingMode,
    anchor: Option<BatchScoreAnchor>,
    auto_anchor_cand_idx: Option<usize>,
}

fn anchor_from_parent(parent: &EvaluatedBatchParent) -> BatchScoreAnchor {
    BatchScoreAnchor {
        pure_msa_indep: parent.pure_msa_indep,
        effective_msa_epi: parent.effective_msa_epi,
        fused_total: parent.fused_total,
        mpnn_raw_nats: parent.mpnn_raw_nats,
    }
}

fn resolve_batch_mode_and_anchor(
    candidates: &[EvaluatedBatchCandidate],
    policy: BatchParentPolicy<'_>,
    validated_parent: Option<&EvaluatedBatchParent>,
) -> ResolvedBatchAnchor {
    let aligned_count = candidates
        .iter()
        .filter(|c| c.outlier_kind.is_none())
        .count();
    if aligned_count == 0 {
        return match (policy, validated_parent) {
            (BatchParentPolicy::ForcedVariantParent(_), Some(parent)) => ResolvedBatchAnchor {
                ranking_mode: BatchRankingMode::ParentAnchored,
                anchor: Some(anchor_from_parent(parent)),
                auto_anchor_cand_idx: None,
            },
            _ => ResolvedBatchAnchor {
                ranking_mode: BatchRankingMode::DivergentOrtholog,
                anchor: None,
                auto_anchor_cand_idx: None,
            },
        };
    }

    match (policy, validated_parent) {
        (BatchParentPolicy::ForcedVariantParent(_), Some(parent)) => ResolvedBatchAnchor {
            ranking_mode: BatchRankingMode::ParentAnchored,
            anchor: Some(anchor_from_parent(parent)),
            auto_anchor_cand_idx: None,
        },
        (BatchParentPolicy::ContextualParent(_), Some(parent)) => {
            let all_near_parent = candidates
                .iter()
                .filter(|c| c.outlier_kind.is_none())
                .all(|c| {
                    shared_and_internal_pairwise_identity_pct(&c.at_col, &parent.at_col)
                        >= MIN_BATCH_PARENT_IDENTITY_PCT
                });
            if all_near_parent {
                ResolvedBatchAnchor {
                    ranking_mode: BatchRankingMode::ParentAnchored,
                    anchor: Some(anchor_from_parent(parent)),
                    auto_anchor_cand_idx: None,
                }
            } else {
                ResolvedBatchAnchor {
                    ranking_mode: BatchRankingMode::DivergentOrtholog,
                    anchor: aligned_median_anchor(candidates),
                    auto_anchor_cand_idx: None,
                }
            }
        }
        _ => {
            let anchor0 = candidates
                .iter()
                .enumerate()
                .find(|(_, c)| c.outlier_kind != Some(BatchOutlierKind::EmptySequence))
                .filter(|(_, c)| c.outlier_kind.is_none());
            if let Some((first_idx, first)) = anchor0 {
                let all_near_first =
                    candidates
                        .iter()
                        .filter(|c| c.outlier_kind.is_none())
                        .all(|c| {
                            shared_and_internal_pairwise_identity_pct(&c.at_col, &first.at_col)
                                >= MIN_BATCH_PARENT_IDENTITY_PCT
                        });
                if all_near_first {
                    return ResolvedBatchAnchor {
                        ranking_mode: BatchRankingMode::ParentAnchored,
                        anchor: Some(BatchScoreAnchor {
                            pure_msa_indep: first.pure_msa_indep,
                            effective_msa_epi: first.effective_msa_epi,
                            fused_total: first.fused_total,
                            mpnn_raw_nats: first.mpnn_raw_nats,
                        }),
                        auto_anchor_cand_idx: Some(first_idx),
                    };
                }
            }
            let single_aligned_idx = {
                let mut iter = candidates
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.outlier_kind.is_none());
                match (iter.next(), iter.next()) {
                    (Some((idx, _)), None) => Some(idx),
                    _ => None,
                }
            };
            ResolvedBatchAnchor {
                ranking_mode: BatchRankingMode::DivergentOrtholog,
                anchor: aligned_median_anchor(candidates),
                auto_anchor_cand_idx: single_aligned_idx,
            }
        }
    }
}

/// Named 4-axis return ADT for [`compute_parent_anchored_axis_scores`], eliminating positional
/// tuple transposition risk across MSA independent, MSA epistatic, MPNN 3D, and composite axes.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct ParentAnchoredAxisScores {
    pub(super) msa_delta_e: Option<f32>,
    pub(super) epistatic_penalty: Option<f32>,
    pub(super) mpnn_3d_delta_e: Option<f32>,
    pub(super) composite_score: Option<f32>,
}

/// Named return ADT for [`HoistedClusterEpistasisTable::evaluate_batch_mpnn_or_msa_totals`],
/// pairing fused composite total, effective MSA epistasis, parent gating classifier, and raw
/// finite MPNN nats without positional tuple ambiguity.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct BatchMpnnOrMsaTotals {
    pub(super) fused_total: f32,
    pub(super) effective_msa_epi: f32,
    pub(super) parent_epi_gating: BatchParentEpiGating,
    pub(super) mpnn_raw_nats: Option<f32>,
}

/// Validates batch candidate slice bounds (`1..=MAX_CONSTRUCT_BATCH_SIZE`) identically across
/// MSA/MSA+MPNN and orphan `Mpnn3dOnly` batch evaluators.
pub(super) fn validate_batch_construct_seqs(construct_seqs: &[String]) -> anyhow::Result<()> {
    if construct_seqs.is_empty() {
        anyhow::bail!("construct_seqs must contain at least 1 candidate sequence");
    }
    if construct_seqs.len() > MAX_CONSTRUCT_BATCH_SIZE {
        anyhow::bail!(
            "construct_seqs batch size {} exceeds maximum allowed ({MAX_CONSTRUCT_BATCH_SIZE})",
            construct_seqs.len()
        );
    }
    Ok(())
}

/// Detects whether any `Scored` batch entry mutates `>= 2` sites (`BatchMultiMutantMode::AdditiveSingleSite`).
#[inline]
#[must_use]
pub(super) fn detect_batch_multi_mutant_mode(
    entries: &[ConstructBatchRankEntry],
) -> Option<BatchMultiMutantMode> {
    entries
        .iter()
        .any(|e| e.status == BatchVariantStatus::Scored && e.mutated_sites >= 2)
        .then_some(BatchMultiMutantMode::AdditiveSingleSite)
}

#[inline]
pub(super) fn clean_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
pub(super) fn subtract_finite_mpnn_nats(
    cand_nats: Option<f32>,
    anchor_nats: Option<f32>,
) -> Option<f32> {
    let raw = cand_nats.filter(|v| v.is_finite())?;
    let anc = anchor_nats.filter(|v| v.is_finite())?;
    let diff = raw - anc;
    diff.is_finite().then(|| clean_zero_f32(diff))
}

#[derive(Copy, Clone)]
struct BatchRankBuildCtx<'a> {
    ranking_mode: BatchRankingMode,
    anchor: Option<BatchScoreAnchor>,
    auto_anchor_cand_idx: Option<usize>,
    parent_frame: Option<&'a ParentConstructFrame<'a>>,
    mpnn_context: Option<BatchMpnnContext<'a>>,
    site_track: Option<&'a PerResidue3dSiteTrack>,
    expressed_parent_mono_da: Option<f64>,
}

#[inline]
#[must_use]
pub(super) fn monoisotopic_mass_da_for_residues(residues: &[Residue]) -> Option<f64> {
    crate::biophysics::ElementalFormula::from_residues(residues)
        .map(crate::biophysics::ElementalFormula::monoisotopic_mass_da)
}

#[inline]
#[must_use]
pub(super) fn compute_delta_mass_da_from_mono(
    cand_mono_da: Option<f64>,
    expressed_parent_mono_da: Option<f64>,
) -> Option<f64> {
    cand_mono_da
        .zip(expressed_parent_mono_da)
        .map(|(cm, pm)| crate::biophysics::round_mass_da_4dp(cm - pm))
}

#[inline]
#[must_use]
pub(super) fn compute_cand_delta_mass_da(
    cand_raw: &[Residue],
    expressed_parent_mono_da: Option<f64>,
) -> Option<f64> {
    let parent_mono = expressed_parent_mono_da?;
    let cand_mono = monoisotopic_mass_da_for_residues(cand_raw)?;
    Some(crate::biophysics::round_mass_da_4dp(
        cand_mono - parent_mono,
    ))
}

/// Parent raw/cargo coordinate frame bounds for bounded `RM-171` site-context formatting and
/// 3D disulfide break detection.
#[derive(Copy, Clone, Debug)]
pub(super) struct SiteTrackFrameSpan {
    pub(super) raw_parent_len: usize,
    pub(super) cargo_offset0: usize,
    pub(super) cargo_len: usize,
}

/// Unified bounded `RM-171` site-context string and 3D disulfide break flag for a scored
/// `ParentAnchored` batch entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct BatchSiteAnnotation {
    pub(super) site: Option<String>,
    pub(super) breaks_3d_disulfide: bool,
}

pub(super) fn resolve_batch_site_annotation(
    site_track: Option<&PerResidue3dSiteTrack>,
    events: &[super::site_context::ConstructMutationEvent],
    mutated_sites: u16,
    span: SiteTrackFrameSpan,
) -> BatchSiteAnnotation {
    let Some(track) = site_track.filter(|_| mutated_sites > 0) else {
        return BatchSiteAnnotation::default();
    };
    let site = format_bounded_site_context_aligned(
        track,
        events,
        span.raw_parent_len,
        span.cargo_offset0,
        span.cargo_len,
    );
    let breaks_3d_disulfide = events_break_3d_disulfide_aligned(
        track,
        events,
        span.raw_parent_len,
        span.cargo_offset0,
        span.cargo_len,
    );
    BatchSiteAnnotation {
        site,
        breaks_3d_disulfide,
    }
}

/// Canonical fail-closed status when a mutated/non-finite candidate has no finite composite score.
#[inline]
#[must_use]
pub(super) const fn fallback_unscored_batch_status(
    unscored_positions: &[ConstructPos1],
) -> BatchVariantStatus {
    if unscored_positions.is_empty() {
        BatchVariantStatus::Outlier(BatchOutlierKind::UnalignedOutlier)
    } else {
        BatchVariantStatus::UnscoredOutsideCoverage
    }
}

pub(super) struct UnscoredBatchEntrySpec {
    pub(super) construct_idx: u16,
    pub(super) construct_label: String,
    pub(super) status: BatchVariantStatus,
    pub(super) mutated_sites: u16,
    pub(super) ultraconserved_violations: u16,
    pub(super) unscored_positions: Vec<ConstructPos1>,
    pub(super) delta_mass_da: Option<f64>,
    pub(super) unmodeled_3d_sites: Vec<ConstructPos1>,
}

pub(super) fn unscored_batch_rank_entry(spec: UnscoredBatchEntrySpec) -> ConstructBatchRankEntry {
    let mpnn_3d_status = (!spec.status.is_outlier() && !spec.unmodeled_3d_sites.is_empty())
        .then_some(BatchMpnn3dStatus::UnmodeledBackboneGap);
    let unmodeled_3d_sites = if mpnn_3d_status.is_some() {
        spec.unmodeled_3d_sites
    } else {
        Vec::new()
    };
    ConstructBatchRankEntry {
        rank: 0,
        construct_idx: spec.construct_idx,
        construct_label: spec.construct_label,
        status: spec.status,
        mutated_sites: spec.mutated_sites,
        composite_score: None,
        msa_delta_e: None,
        epistatic_penalty: None,
        mpnn_3d_delta_e: None,
        ultraconserved_violations: spec.ultraconserved_violations,
        effect_class: None,
        unscored_positions: spec.unscored_positions,
        top_defect: None,
        site: None,
        delta_mass_da: spec.delta_mass_da,
        breaks_3d_disulfide: false,
        mpnn_3d_status,
        unmodeled_3d_sites,
    }
}

/// Cohesive specification for assembling a `Scored` [`ConstructBatchRankEntry`] shared across
/// MSA/MSA+MPNN (`batch_eval.rs`) and orphan 3D-only MPNN (`mpnn_ensemble.rs`).
pub(super) struct ScoredBatchEntrySpec {
    pub(super) construct_idx: u16,
    pub(super) construct_label: String,
    pub(super) mutated_sites: u16,
    pub(super) scores: ParentAnchoredAxisScores,
    pub(super) ultraconserved_violations: u16,
    pub(super) effect_class: Option<MutationalEffectClass>,
    pub(super) unscored_positions: Vec<ConstructPos1>,
    pub(super) top_defect: Option<String>,
    pub(super) site_annotation: BatchSiteAnnotation,
    pub(super) delta_mass_da: Option<f64>,
    pub(super) unmodeled_3d_sites: Vec<ConstructPos1>,
}

pub(super) fn scored_batch_rank_entry(spec: ScoredBatchEntrySpec) -> ConstructBatchRankEntry {
    let mpnn_3d_status =
        (!spec.unmodeled_3d_sites.is_empty()).then_some(BatchMpnn3dStatus::UnmodeledBackboneGap);
    ConstructBatchRankEntry {
        rank: 0,
        construct_idx: spec.construct_idx,
        construct_label: spec.construct_label,
        status: BatchVariantStatus::Scored,
        mutated_sites: spec.mutated_sites,
        composite_score: spec.scores.composite_score,
        msa_delta_e: spec.scores.msa_delta_e,
        epistatic_penalty: spec.scores.epistatic_penalty,
        mpnn_3d_delta_e: spec.scores.mpnn_3d_delta_e,
        ultraconserved_violations: spec.ultraconserved_violations,
        effect_class: spec.effect_class,
        unscored_positions: spec.unscored_positions,
        top_defect: spec.top_defect,
        site: spec.site_annotation.site,
        delta_mass_da: spec.delta_mass_da,
        breaks_3d_disulfide: spec.site_annotation.breaks_3d_disulfide,
        mpnn_3d_status,
        unmodeled_3d_sites: spec.unmodeled_3d_sites,
    }
}

fn compute_parent_anchored_axis_scores(
    cand: &EvaluatedBatchCandidate,
    diff: &super::batch_frame::ConstructDiffOutcome,
    ctx: BatchRankBuildCtx<'_>,
) -> ParentAnchoredAxisScores {
    if diff.mutated_sites == 0 {
        return ParentAnchoredAxisScores {
            msa_delta_e: Some(0.0),
            epistatic_penalty: Some(0.0),
            mpnn_3d_delta_e: ctx.mpnn_context.map(|_| 0.0),
            composite_score: Some(0.0),
        };
    }
    let (anc_indep, anc_epi, anc_fused, anc_mpnn) = ctx.anchor.map_or((0.0, 0.0, 0.0, None), |a| {
        (
            a.pure_msa_indep,
            a.effective_msa_epi,
            a.fused_total,
            a.mpnn_raw_nats,
        )
    });
    let msa_delta_e =
        (diff.s_msa_count > 0).then(|| clean_zero_f32(cand.pure_msa_indep - anc_indep));
    let epistatic_penalty = (diff.s_msa_count > 0).then(|| {
        if matches!(
            cand.parent_epi_gating,
            BatchParentEpiGating::AllParentDiffsZeroGated
        ) && diff
            .events
            .iter()
            .all(|e| matches!(e, super::site_context::ConstructMutationEvent::Sub { .. }))
        {
            0.0
        } else {
            clean_zero_f32(cand.effective_msa_epi - anc_epi)
        }
    });
    let mpnn_3d_delta_e =
        if ctx.mpnn_context.is_none() || diff.s_3d_count == 0 || diff.mpnn_overhang_poisoned {
            None
        } else if diff.s_msa_count == 0 {
            diff.overhang_mpnn_nats
                .is_finite()
                .then(|| clean_zero_f32(diff.overhang_mpnn_nats))
        } else {
            subtract_finite_mpnn_nats(
                cand.mpnn_raw_nats.map(|v| v + diff.overhang_mpnn_nats),
                anc_mpnn,
            )
        };
    let raw_comp = (cand.fused_total - anc_fused) + diff.overhang_composite_bits;
    let composite_score = raw_comp.is_finite().then(|| clean_zero_f32(raw_comp));
    ParentAnchoredAxisScores {
        msa_delta_e,
        epistatic_penalty,
        mpnn_3d_delta_e,
        composite_score,
    }
}

fn build_parent_anchored_entry(
    table: &HoistedClusterEpistasisTable,
    cand: EvaluatedBatchCandidate,
    frame: &ParentConstructFrame<'_>,
    ctx: BatchRankBuildCtx<'_>,
) -> ConstructBatchRankEntry {
    let s_end = cand
        .stripped_offset0
        .saturating_add(cand.stripped_len)
        .min(cand.raw_residues.len());
    let stripped_slice = cand
        .raw_residues
        .get(cand.stripped_offset0..s_end)
        .unwrap_or(&cand.raw_residues);
    let anc_indep_for_diff = ctx.anchor.map_or(0.0, |a| a.pure_msa_indep);
    let diff = analyze_parent_anchored_construct_diff(
        table,
        CandFrameSlices {
            raw: &cand.raw_residues,
            stripped: stripped_slice,
            stripped_offset0: cand.stripped_offset0,
            stripped_n: cand.stripped_n_cassette,
            stripped_c: cand.stripped_c_cassette,
            scan_indel_penalty: cand.scan_indel_penalty,
            rel_msa_indep_delta: clean_zero_f32(cand.pure_msa_indep - anc_indep_for_diff),
        },
        frame,
        ctx.mpnn_context,
    );
    let delta_mass_da =
        compute_cand_delta_mass_da(&cand.raw_residues, ctx.expressed_parent_mono_da);
    if diff.mutated_sites > 0 && diff.s_msa_count == 0 && diff.s_3d_count == 0 {
        return unscored_batch_rank_entry(UnscoredBatchEntrySpec {
            construct_idx: cand.construct_idx,
            construct_label: cand.construct_label,
            status: BatchVariantStatus::UnscoredOutsideCoverage,
            mutated_sites: diff.mutated_sites,
            ultraconserved_violations: 0,
            unscored_positions: diff.unscored_positions,
            delta_mass_da,
            unmodeled_3d_sites: diff.unmodeled_3d_sites,
        });
    }

    let scores = compute_parent_anchored_axis_scores(&cand, &diff, ctx);
    let Some(composite_score) = scores.composite_score else {
        let status = fallback_unscored_batch_status(&diff.unscored_positions);
        return unscored_batch_rank_entry(UnscoredBatchEntrySpec {
            construct_idx: cand.construct_idx,
            construct_label: cand.construct_label,
            status,
            mutated_sites: diff.mutated_sites,
            ultraconserved_violations: cand.ultraconserved_violations,
            unscored_positions: diff.unscored_positions,
            delta_mass_da: (!status.is_outlier()).then_some(delta_mass_da).flatten(),
            unmodeled_3d_sites: diff.unmodeled_3d_sites,
        });
    };
    let is_mpnn_3d_only = diff.s_msa_count == 0 && diff.s_3d_count > 0;
    let effect_class = Some(MutationalEffectClass::from_delta_e_and_mpnn(
        composite_score,
        scores.mpnn_3d_delta_e,
        is_mpnn_3d_only,
    ));
    let site_annotation = resolve_batch_site_annotation(
        ctx.site_track,
        &diff.events,
        diff.mutated_sites,
        SiteTrackFrameSpan {
            raw_parent_len: frame.raw.len(),
            cargo_offset0: frame.strip_offset0,
            cargo_len: frame.stripped.len(),
        },
    );

    scored_batch_rank_entry(ScoredBatchEntrySpec {
        construct_idx: cand.construct_idx,
        construct_label: cand.construct_label,
        mutated_sites: diff.mutated_sites,
        scores,
        ultraconserved_violations: cand.ultraconserved_violations,
        effect_class,
        unscored_positions: diff.unscored_positions,
        top_defect: diff.top_defect,
        site_annotation,
        delta_mass_da,
        unmodeled_3d_sites: diff.unmodeled_3d_sites,
    })
}

fn build_ranked_batch_entries(
    table: &HoistedClusterEpistasisTable,
    candidates: Vec<EvaluatedBatchCandidate>,
    ctx: BatchRankBuildCtx<'_>,
) -> Vec<ConstructBatchRankEntry> {
    candidates
        .into_iter()
        .map(|cand| {
            if let Some(kind) = cand.outlier_kind {
                return unscored_batch_rank_entry(UnscoredBatchEntrySpec {
                    construct_idx: cand.construct_idx,
                    construct_label: cand.construct_label,
                    status: BatchVariantStatus::Outlier(kind),
                    mutated_sites: cand.mutated_sites,
                    ultraconserved_violations: cand.ultraconserved_violations,
                    unscored_positions: Vec::new(),
                    delta_mass_da: None,
                    unmodeled_3d_sites: Vec::new(),
                });
            }
            if ctx.ranking_mode == BatchRankingMode::ParentAnchored
                && let Some(frame) = ctx.parent_frame
            {
                return build_parent_anchored_entry(table, cand, frame, ctx);
            }

            let (anc_indep, anc_epi, anc_fused, anc_mpnn) =
                ctx.anchor.map_or((0.0, 0.0, 0.0, None), |a| {
                    (
                        a.pure_msa_indep,
                        a.effective_msa_epi,
                        a.fused_total,
                        a.mpnn_raw_nats,
                    )
                });
            let msa_i = clean_zero_f32(cand.pure_msa_indep - anc_indep);
            let msa_e = clean_zero_f32(cand.effective_msa_epi - anc_epi);
            let comp = clean_zero_f32(cand.fused_total - anc_fused);
            if !comp.is_finite() {
                return unscored_batch_rank_entry(UnscoredBatchEntrySpec {
                    construct_idx: cand.construct_idx,
                    construct_label: cand.construct_label,
                    status: BatchVariantStatus::Outlier(BatchOutlierKind::UnalignedOutlier),
                    mutated_sites: cand.mutated_sites,
                    ultraconserved_violations: cand.ultraconserved_violations,
                    unscored_positions: Vec::new(),
                    delta_mass_da: None,
                    unmodeled_3d_sites: Vec::new(),
                });
            }
            let mpnn_3d_delta_e = subtract_finite_mpnn_nats(cand.mpnn_raw_nats, anc_mpnn);
            let effect_class = (ctx.ranking_mode == BatchRankingMode::ParentAnchored).then(|| {
                MutationalEffectClass::from_delta_e_and_mpnn(comp, mpnn_3d_delta_e, false)
            });
            let top_defect = if ctx.ranking_mode == BatchRankingMode::DivergentOrtholog
                && ctx.auto_anchor_cand_idx == Some(usize::from(cand.construct_idx))
            {
                Some("ANCHOR".to_owned())
            } else if cand.mutated_sites == 0 {
                Some("WT".to_owned())
            } else {
                cand.top_defect
            };
            let delta_mass_da = (ctx.ranking_mode == BatchRankingMode::ParentAnchored)
                .then(|| {
                    compute_cand_delta_mass_da(&cand.raw_residues, ctx.expressed_parent_mono_da)
                })
                .flatten();
            scored_batch_rank_entry(ScoredBatchEntrySpec {
                construct_idx: cand.construct_idx,
                construct_label: cand.construct_label,
                mutated_sites: cand.mutated_sites,
                scores: ParentAnchoredAxisScores {
                    msa_delta_e: msa_i.is_finite().then_some(msa_i),
                    epistatic_penalty: msa_e.is_finite().then_some(msa_e),
                    mpnn_3d_delta_e,
                    composite_score: Some(comp),
                },
                ultraconserved_violations: cand.ultraconserved_violations,
                effect_class,
                unscored_positions: Vec::new(),
                top_defect,
                site_annotation: BatchSiteAnnotation::default(),
                delta_mass_da,
                unmodeled_3d_sites: Vec::new(),
            })
        })
        .collect()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Batch size <= MAX_CONSTRUCT_BATCH_SIZE (128) fits in u16"
)]
pub(super) fn sort_and_rank_batch_entries(entries: &mut [ConstructBatchRankEntry]) {
    entries.sort_by(|a, b| {
        a.status
            .sort_rank()
            .cmp(&b.status.sort_rank())
            .then_with(|| {
                b.composite_score
                    .unwrap_or(f32::NEG_INFINITY)
                    .total_cmp(&a.composite_score.unwrap_or(f32::NEG_INFINITY))
            })
            .then_with(|| {
                a.ultraconserved_violations
                    .cmp(&b.ultraconserved_violations)
            })
            .then_with(|| a.mutated_sites.cmp(&b.mutated_sites))
            .then_with(|| a.construct_idx.cmp(&b.construct_idx))
    });
    for (i, entry) in entries.iter_mut().enumerate() {
        entry.rank = (i + 1) as u16;
    }
}

/// Validated `1-based` inclusive DMS scan span (`1 <= start <= end <= frame_len`, `width <= MAX_DMS_WINDOW_COLS`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct ValidatedDmsSpan {
    pub(super) start_1idx: u16,
    pub(super) end_1idx: u16,
    pub(super) width: u16,
}

pub(super) fn validate_dms_window_span(
    frame_len: usize,
    span_start_1idx: u16,
    span_end_1idx: u16,
    frame_label: &str,
) -> anyhow::Result<ValidatedDmsSpan> {
    if span_start_1idx == 0
        || span_end_1idx < span_start_1idx
        || usize::from(span_end_1idx) > frame_len
    {
        anyhow::bail!(
            "Invalid scan_mutagenesis_span [{span_start_1idx}, {span_end_1idx}]: must satisfy 1 <= start <= end <= {frame_len} ({frame_label} frame)"
        );
    }
    let width = span_end_1idx - span_start_1idx + 1;
    if width > MAX_DMS_WINDOW_COLS {
        anyhow::bail!(
            "scan_mutagenesis_span width {width} exceeds maximum allowed ({MAX_DMS_WINDOW_COLS} positions)"
        );
    }
    Ok(ValidatedDmsSpan {
        start_1idx: span_start_1idx,
        end_1idx: span_end_1idx,
        width,
    })
}

/// Canonical `top_k` cap shared across MSA/MSA+MPNN and orphan 3D-only MPNN windowed DMS scans
/// (`0 -> DEFAULT_DMS_TOP_K`, otherwise clamped to `MAX_DMS_WINDOW_COLS * 19 = 1216`).
#[inline]
#[must_use]
pub(super) const fn effective_dms_top_k(top_k: usize) -> usize {
    let max_cap = (MAX_DMS_WINDOW_COLS as usize) * 19;
    if top_k == 0 {
        DEFAULT_DMS_TOP_K
    } else if top_k > max_cap {
        max_cap
    } else {
        top_k
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "effective_k <= MAX_DMS_WINDOW_COLS * 19 (1216) fits in u16"
)]
pub(super) fn sort_truncate_and_rank_dms_singles(
    singles: &mut Vec<DmsSingleMutantEntry>,
    effective_k: usize,
) {
    singles.sort_by(|a, b| {
        b.composite_score
            .total_cmp(&a.composite_score)
            .then_with(|| a.construct_pos.cmp(&b.construct_pos))
            .then_with(|| a.centroid_col.cmp(&b.centroid_col))
            .then_with(|| a.mut_aa.cmp(&b.mut_aa))
    });
    singles.truncate(effective_k);
    for (idx, item) in singles.iter_mut().enumerate() {
        item.rank = (idx + 1) as u16;
    }
}

#[inline]
#[must_use]
pub(super) fn finalize_dms_redox_cys_note(
    redox_regime: CompartmentRedoxRegime,
    singles: &[DmsSingleMutantEntry],
    doubles: &[DmsDoubleMutantEntry],
) -> Option<String> {
    let has_redox_cys = redox_regime == CompartmentRedoxRegime::OxidizingDisulfide
        && (singles.iter().any(|s| s.redox_cys_warning)
            || doubles.iter().any(|d| d.redox_cys_warning));
    has_redox_cys.then(|| OXIDIZING_DMS_REDOX_CYS_NOTE.to_owned())
}

fn collect_construct_dms_window_targets(
    construct_residues: &[Residue],
    proj: &FrameProjection<Construct, CentroidCol>,
    span_1based: core::ops::RangeInclusive<u16>,
    mpnn_context: Option<BatchMpnnContext<'_>>,
) -> (Vec<DmsWindowTargetSite>, Vec<u16>) {
    let mut targets = Vec::with_capacity(usize::from(
        span_1based
            .end()
            .saturating_sub(*span_1based.start())
            .saturating_add(1),
    ));
    let mut unaligned_positions = Vec::new();
    for pos1_raw in span_1based {
        let Some(pos1) = ConstructPos1::new(pos1_raw) else {
            continue;
        };
        let pos0 = pos1.to_0based();
        let Some(&ref_aa) = construct_residues.get(pos0.as_usize()) else {
            unaligned_positions.push(pos1_raw);
            continue;
        };
        if let Some(cent_col0) = proj.project_0based(pos0) {
            targets.push(DmsWindowTargetSite {
                col_idx: Some(cent_col0.as_usize()),
                col_1based: Some(cent_col0.to_1based()),
                construct_pos: Some(pos1),
                mpnn_atom_override: None,
                ref_aa,
            });
        } else if canonical_aa_index(ref_aa).is_some()
            && let Some(mpnn) = mpnn_context
            && let Some(atom_idx) = mpnn
                .ref_to_mpnn_atom
                .and_then(|map| map.get(pos0.as_usize()).copied().flatten())
            && atom_idx < mpnn.ddg_log_odds.len()
            && adaptive_mpnn_weight(
                MsaFusionContext::ZERO,
                mpnn.atom_reliability
                    .and_then(|rel| rel.get(atom_idx).copied())
                    .unwrap_or(SiteFusionReliability::NEUTRAL),
            ) > 0.0
        {
            targets.push(DmsWindowTargetSite {
                col_idx: None,
                col_1based: None,
                construct_pos: Some(pos1),
                mpnn_atom_override: Some(atom_idx),
                ref_aa,
            });
        } else {
            unaligned_positions.push(pos1_raw);
        }
    }
    (targets, unaligned_positions)
}

fn cap_dms_doubles_per_pair(
    doubles: &mut Vec<DmsDoubleMutantEntry>,
    max_per_pair: usize,
    max_total: usize,
) {
    let mut kept = Vec::with_capacity(doubles.len().min(max_total));
    let mut counts: Vec<((CentroidCol1, CentroidCol1), usize)> = Vec::new();
    for entry in doubles.drain(..) {
        if kept.len() >= max_total {
            break;
        }
        let key = (entry.centroid_col_i, entry.centroid_col_j);
        if let Some((_, count)) = counts.iter_mut().find(|(k, _)| *k == key) {
            if *count >= max_per_pair {
                continue;
            }
            *count += 1;
        } else {
            counts.push((key, 1));
        }
        kept.push(entry);
    }
    *doubles = kept;
}

fn prefix_matches_terminus(overhang: &[Residue], centroid: &[Residue], is_n_term: bool) -> bool {
    let ov_len = overhang.len();
    if ov_len == 0 || centroid.len() < ov_len {
        return false;
    }
    let cent_slice = if is_n_term {
        &centroid[..ov_len]
    } else {
        &centroid[centroid.len() - ov_len..]
    };
    let exact = overhang
        .iter()
        .zip(cent_slice.iter())
        .filter(|&(a, b)| a == b)
        .count();
    exact.saturating_mul(5) >= ov_len.saturating_mul(3)
}

#[inline]
fn precompute_mut_b_cross_pmi(
    masks_b: &[SampledRowBitmask; 21],
    ref_b_idx: usize,
    non_gap_a: SampledRowBitmask,
    wt_mask_a: SampledRowBitmask,
    c_wt_a: u32,
    n_ij: u32,
) -> ([u32; 20], [f32; 20]) {
    let mut c_mut_b_arr = [0u32; 20];
    let mut pmi_cross_ba_arr = [0.0f32; 20];
    for (b_idx, &mut_mask_b) in masks_b[..20].iter().enumerate() {
        if b_idx == ref_b_idx || mut_mask_b.is_empty() {
            continue;
        }
        let c_mut_b = mut_mask_b.and_popcnt(non_gap_a);
        if c_mut_b > 0 {
            c_mut_b_arr[b_idx] = c_mut_b;
            let c_cross_ba = wt_mask_a.and_popcnt(mut_mask_b);
            pmi_cross_ba_arr[b_idx] =
                pairwise_epistatic_log2_bits(c_cross_ba, c_wt_a, c_mut_b, n_ij);
        }
    }
    (c_mut_b_arr, pmi_cross_ba_arr)
}

#[inline]
fn build_dms_double_mutant_entry(
    pair: DmsCoupledPairSpec,
    mut_a: Residue,
    mut_b: Residue,
    delta_log_odds: f32,
    epistatic_synergy: f32,
    redox_regime: CompartmentRedoxRegime,
) -> DmsDoubleMutantEntry {
    let disp_a = pair
        .pos_a_construct
        .map_or(pair.col_a_1idx.get(), ConstructPos1::get);
    let disp_b = pair
        .pos_b_construct
        .map_or(pair.col_b_1idx.get(), ConstructPos1::get);
    let wt_i = pair.ref_a.to_char();
    let wt_j = pair.ref_b.to_char();
    let mut_i = mut_a.to_char();
    let mut_j = mut_b.to_char();
    let redox_cys_warning = redox_regime.flags_unpaired_cys(pair.ref_a, mut_a)
        || redox_regime.flags_unpaired_cys(pair.ref_b, mut_b);
    DmsDoubleMutantEntry {
        rank: 0,
        centroid_col_i: pair.col_a_1idx,
        construct_pos_i: pair.pos_a_construct,
        wt_i,
        mut_i,
        centroid_col_j: pair.col_b_1idx,
        construct_pos_j: pair.pos_b_construct,
        wt_j,
        mut_j,
        mutation_code: format!("{wt_i}{disp_a}{mut_i}+{wt_j}{disp_b}{mut_j}"),
        composite_score: delta_log_odds + epistatic_synergy,
        delta_log_odds,
        epistatic_synergy,
        mutual_info_apc_bits: pair.mi_apc_bits,
        redox_cys_warning,
    }
}

#[cfg(test)]
mod wave_d2_glocal_tests {
    use super::*;
    use crate::epistasis::{ColumnEpistasisReport, NON_GAP_BITMASK_SLOT, SampledRowBitmask};
    use crate::types::ClusterId;

    fn build_synthetic_epistasis_table(
        centroid: &[Residue],
        neff: f32,
    ) -> HoistedClusterEpistasisTable {
        let m = centroid.len();
        let mut masks = vec![[SampledRowBitmask::default(); 21]; m];
        for r in 0..64 {
            for (c, &res) in centroid.iter().enumerate() {
                if let Some(aa_idx) = canonical_aa_index(res) {
                    masks[c][aa_idx].set(r);
                }
                masks[c][NON_GAP_BITMASK_SLOT].set(r);
            }
        }
        let mut dms = vec![[-6.0f32; 20]; m];
        for (c, &res) in centroid.iter().enumerate() {
            if let Some(aa_idx) = canonical_aa_index(res) {
                dms[c][aa_idx] = 0.0;
            }
        }
        let uc = vec![true; m];
        let dom = centroid.to_vec();
        let report = ColumnEpistasisReport {
            cluster_id: ClusterId::new(1).expect("cid"),
            evaluated_seqs: 64,
            active_columns: u16::try_from(m).expect("m fits u16"),
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        };
        HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
            centroid_residues: centroid.to_vec(),
            sampled_rows: 64,
            effective_neff: neff,
            col_residue_masks: masks,
            dms_delta_e: dms,
            ultraconserved_flags: uc,
            dominant_residues: dom,
            epistasis_report: report,
            apc_init: ApcMiInitMode::ComputeIfDeep,
        })
    }

    #[test]
    fn test_wave_d2_glocal_domain_overhang_eliminates_spurious_terminal_deletion_penalty() {
        // 300-aa multidomain centroid; 100-aa N-terminal domain query (Fab VH against full IgH)
        let pattern = b"ACDEFGHIKLMNPQRSTVWY";
        let centroid: Vec<Residue> = (0..300)
            .map(|i| Residue::from_ascii(pattern[(i * 7 + 3) % 20]).expect("aa"))
            .collect();
        let table = build_synthetic_epistasis_table(&centroid, 120.0);
        let domain_query = &centroid[0..100];

        let global_res = table.evaluate_construct_residues(domain_query);
        let glocal_res = table.evaluate_construct_residues_glocal(domain_query);
        assert!(
            global_res.delta_e_total < -500.0,
            "Global mode penalizes 200 absent overhang columns: {}",
            global_res.delta_e_total
        );
        assert!(
            glocal_res.delta_e_total.abs() < 1.0e-3,
            "INV-D2-GLOCAL-DELTA-E-7: GlocalDomainOverhang must score exact matched domain at ~0.0, got {}",
            glocal_res.delta_e_total
        );

        // Internal 10-aa deletion inside the 100-aa domain must STILL incur strong negative penalty
        let mut del_domain = Vec::with_capacity(90);
        del_domain.extend_from_slice(&domain_query[0..45]);
        del_domain.extend_from_slice(&domain_query[55..100]);
        let del_res = table.evaluate_construct_residues_glocal(&del_domain);
        assert!(
            del_res.delta_e_total < -30.0,
            "Internal core deletion must remain strongly penalized in glocal mode: {}",
            del_res.delta_e_total
        );
    }

    #[test]
    fn test_wave_d2_guarded_cassette_strip_and_batch_reference_envelope_ranking() {
        let pattern = b"ACDEFGHIKLMNPQRSTVWY";
        let wt: Vec<Residue> = (0..120)
            .map(|i| Residue::from_ascii(pattern[(i * 11 + 5) % 20]).expect("aa"))
            .collect();
        let table = build_synthetic_epistasis_table(&wt, 120.0);

        // Prepend synthetic His6-TEV tag (`MHHHHHHENLYFQS`) to WT
        let tag: Vec<Residue> = b"MHHHHHHENLYFQS"
            .iter()
            .map(|&b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let mut tagged_wt = tag.clone();
        tagged_wt.extend_from_slice(&wt);

        // Mutate 1 conserved position in WT
        let mut mutant = wt.clone();
        mutant[10] = if wt[10] == Residue::A {
            Residue::W
        } else {
            Residue::A
        };

        let to_fasta = |lbl: &str, res: &[Residue]| -> String {
            let s: String = res.iter().map(|r| r.to_char()).collect();
            format!(">{lbl}\n{s}")
        };
        let env = table.aligned_centroid_envelope(&wt);
        let batch = vec![
            to_fasta("wt_bare", &wt),
            to_fasta("his6_tev_wt", &tagged_wt),
            to_fasta("single_mutant", &mutant),
        ];
        let ranked = table
            .evaluate_construct_batch_with_reference_envelope(&batch, env)
            .expect("batch evaluation")
            .entries;
        assert_eq!(ranked.len(), 3);
        let bare_e = ranked
            .iter()
            .find(|r| r.construct_label == "wt_bare")
            .expect("wt_bare")
            .composite_score
            .expect("bare score");
        let tagged_e = ranked
            .iter()
            .find(|r| r.construct_label == "his6_tev_wt")
            .expect("his6_tev_wt")
            .composite_score
            .expect("tagged score");
        let mut_e = ranked
            .iter()
            .find(|r| r.construct_label == "single_mutant")
            .expect("single_mutant")
            .composite_score
            .expect("mut score");
        assert!(
            (bare_e - tagged_e).abs() < 1.0e-3,
            "Tagged WT ({tagged_e}) must score identically to bare WT ({bare_e})"
        );
        assert!(
            tagged_e > mut_e + 1.0,
            "Tagged WT ({tagged_e}) must strictly outrank deleterious mutant ({mut_e})"
        );

        // Guarded stripping must NOT strip a real homologous un-proteased His-rich N-terminus
        // matching the centroid >= 60%, whereas an explicit cleavable TEV cassette (`MHHHHHHENLYFQS`)
        // MUST peel unconditionally even against a PDB-contaminated identically tagged centroid
        // (`INV-BATCH-TAG-PEEL-1`).
        let mut homol_his: Vec<Residue> = b"MHHHHHHSSG"
            .iter()
            .map(|&b| Residue::from_ascii(b).expect("aa"))
            .collect();
        homol_his.extend_from_slice(&wt[..60]);
        let (stripped_homol, off_homol) =
            strip_non_homologous_terminal_cassette(&homol_his, &homol_his);
        assert_eq!(off_homol, 0);
        assert_eq!(
            stripped_homol.len(),
            homol_his.len(),
            "Homologous un-proteased His-rich terminus matching centroid >= 60% must NOT be stripped"
        );

        let mut tagged_same_cent = tag;
        tagged_same_cent.extend_from_slice(&wt[..60]);
        let (stripped_tev, off_tev) =
            strip_non_homologous_terminal_cassette(&tagged_same_cent, &tagged_same_cent);
        assert_eq!(
            off_tev, 14,
            "Explicit cleavable His6-TEV cassette must peel unconditionally even vs tagged centroid"
        );
        assert_eq!(stripped_tev, &wt[..60]);
    }

    fn build_rm152_variant_batch(parent: &[Residue]) -> Vec<String> {
        let mut batch = Vec::with_capacity(28);
        let to_s = |res: &[Residue]| -> String { res.iter().map(|r| r.to_char()).collect() };
        batch.push(format!(">WT\n{}", to_s(parent)));
        for k in 0..20usize {
            let mut v = Vec::with_capacity(parent.len() + 6);
            v.extend_from_slice(&parent[..140]);
            match k % 4 {
                0 => {
                    v.extend_from_slice(&parent[140..146]);
                    v.extend_from_slice(&parent[149..160]);
                }
                1 => {
                    v.extend_from_slice(&parent[140..148]);
                    v.push(Residue::ALL[(k * 3) % 20]);
                    v.push(Residue::ALL[(k * 5 + 1) % 20]);
                    v.push(Residue::ALL[(k * 7 + 2) % 20]);
                    v.extend_from_slice(&parent[148..160]);
                }
                2 => {
                    v.extend_from_slice(&parent[140..160]);
                    v[145] = Residue::ALL[(v[145].as_usize() + 1 + (k % 18)) % 20];
                }
                _ => {
                    v.extend_from_slice(&parent[140..144]);
                    v.extend(core::iter::repeat_n(Residue::A, 4));
                    v.extend_from_slice(&parent[152..160]);
                }
            }
            v.extend_from_slice(&parent[160..]);
            batch.push(format!(">var_{k}\n{}", to_s(&v)));
        }
        batch.push(String::new());
        batch.push(">dna\nACGTACGTACGTACGTACGTACGTACGTACGT".to_string());
        batch.push(">outlier\nWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW".to_string());
        batch
    }

    #[test]
    fn rm152_batch_fastpath_matches_full_gotoh_zero_ulp_wt_eq_and_ne_centroid() {
        let pattern = b"ACDEFGHIKLMNPQRSTVWY";
        let centroid: Vec<Residue> = (0..220)
            .map(|i| Residue::from_ascii(pattern[(i * 11 + 3) % 20]).expect("aa"))
            .collect();
        let table = build_synthetic_epistasis_table(&centroid, 120.0);

        let mut parent_div = Vec::with_capacity(centroid.len());
        for (i, &r) in centroid.iter().enumerate() {
            if i == 42 {
                continue;
            }
            if i % 6 == 2 && !(135..165).contains(&i) {
                parent_div.push(Residue::ALL[(r.as_usize() + 5) % 20]);
            } else {
                parent_div.push(r);
            }
            if i == 190 {
                parent_div.push(Residue::W);
            }
        }

        for parent in [&centroid[..], &parent_div[..]] {
            let batch = build_rm152_variant_batch(parent);
            let opts = BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(parent),
                ..BatchEvalOptions::default()
            };
            let eval = table.prepare_batch_evaluator(opts);
            assert!(eval.is_forced_parent_active());
            let ranked = eval.evaluate_batch(&batch).expect("batch eval").entries;

            let parent_ref_fit = table.evaluate_construct_residues(parent);
            let mut streamed_scores = Vec::new();
            eval.evaluate_forced_parent_scores_into(&batch, &mut streamed_scores)
                .expect("streamed scores");
            assert_eq!(streamed_scores.len(), batch.len());

            for entry in &ranked {
                let idx = usize::from(entry.construct_idx);
                if entry.status == BatchVariantStatus::Scored {
                    let comp = entry.composite_score.expect("scored comp");
                    assert_eq!(
                        f64::from(comp).to_bits(),
                        streamed_scores[idx].to_bits(),
                        "streamed forced-parent score must be 0.0 ULP identical at idx={idx}"
                    );
                    let mut tmp = Vec::new();
                    let _ =
                        parse_labeled_construct_sequence_tolerant_into(&batch[idx], idx, &mut tmp)
                            .expect("parse");
                    let single = table.evaluate_construct_residues(&tmp);
                    let expected_indep = single.delta_e_indep - parent_ref_fit.delta_e_indep;
                    let expected_epi = single.delta_e_epistatic - parent_ref_fit.delta_e_epistatic;
                    let expected_comp = expected_indep + expected_epi;
                    assert_eq!(
                        entry.msa_delta_e.expect("msa_delta_e").to_bits(),
                        expected_indep.to_bits()
                    );
                    assert_eq!(
                        entry
                            .epistatic_penalty
                            .expect("epistatic_penalty")
                            .to_bits(),
                        expected_epi.to_bits()
                    );
                    assert_eq!(comp.to_bits(), expected_comp.to_bits());
                }
            }
        }
    }

    #[test]
    fn rm152_residue_x_centroid_preserves_exact_identity_and_clade_invalid_downgrades() {
        let pattern = b"ACDEFGHIKLMNPQRSTVWY";
        let mut centroid_with_x: Vec<Residue> = (0..80)
            .map(|i| Residue::from_ascii(pattern[(i * 7 + 1) % 20]).expect("aa"))
            .collect();
        centroid_with_x[0] = Residue::X;
        centroid_with_x[39] = Residue::X;
        centroid_with_x[79] = Residue::X;
        let table = build_synthetic_epistasis_table(&centroid_with_x, 120.0);

        let wt_str: String = centroid_with_x.iter().map(|r| r.to_char()).collect();
        let mut sub_seq = centroid_with_x.clone();
        sub_seq[15] = if sub_seq[15] == Residue::W {
            Residue::A
        } else {
            Residue::W
        };
        let sub_str: String = sub_seq.iter().map(|r| r.to_char()).collect();

        let opts = BatchEvalOptions {
            parent_policy: BatchParentPolicy::ForcedVariantParent(&centroid_with_x),
            ..BatchEvalOptions::default()
        };
        let eval = table.prepare_batch_evaluator(opts);
        assert!(eval.is_forced_parent_active());
        let batch = vec![wt_str.clone(), sub_str];
        let ranked = eval
            .evaluate_batch(&batch)
            .expect("batch with X centroid")
            .entries;
        let wt_entry = ranked
            .iter()
            .find(|e| e.construct_idx == 0)
            .expect("wt entry");
        assert_eq!(
            wt_entry.composite_score.expect("wt score").to_bits(),
            0.0f32.to_bits()
        );
        assert_eq!(wt_entry.mutated_sites, 0);

        let mut streamed = Vec::new();
        eval.evaluate_forced_parent_scores_into(&batch, &mut streamed)
            .expect("streamed X");
        assert_eq!(streamed[0].to_bits(), 0.0f64.to_bits());
        assert_eq!(
            streamed[1].to_bits(),
            f64::from(
                ranked
                    .iter()
                    .find(|e| e.construct_idx == 1)
                    .expect("sub entry")
                    .composite_score
                    .expect("sub score")
            )
            .to_bits()
        );

        // Clade-invalid parent downgrades to Auto -> is_forced_parent_active() == false,
        // evaluate_forced_parent_scores_into fails closed, and evaluate_batch still succeeds.
        let invalid_parent = vec![Residue::W; 80];
        let invalid_opts = BatchEvalOptions {
            parent_policy: BatchParentPolicy::ForcedVariantParent(&invalid_parent),
            ..BatchEvalOptions::default()
        };
        let invalid_eval = table.prepare_batch_evaluator(invalid_opts);
        assert!(!invalid_eval.is_forced_parent_active());
        let mut dummy = Vec::new();
        assert!(
            invalid_eval
                .evaluate_forced_parent_scores_into(&batch, &mut dummy)
                .is_err()
        );
        let fallback_ranked = invalid_eval
            .evaluate_batch(&batch)
            .expect("Auto downgrade batch")
            .entries;
        assert_eq!(fallback_ranked.len(), 2);
    }

    fn build_chainsaw_tier3_test_fixture() -> (
        Vec<Residue>,
        HoistedClusterEpistasisTable,
        crate::epistasis::site_context::PerResidue3dSiteTrack,
        Vec<String>,
    ) {
        use crate::epistasis::site_context::{PerResidue3dSiteTrack, Site1dFlags};
        let parent_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
        let mut cys_parent: Vec<Residue> =
            parent_str.bytes().filter_map(Residue::from_ascii).collect();
        cys_parent[9] = Residue::C;
        cys_parent[29] = Residue::C;
        let table = build_synthetic_epistasis_table(&cys_parent, 120.0);
        let mut site_track = PerResidue3dSiteTrack::empty(cys_parent.len());
        site_track.entries[9].flags.set(Site1dFlags::DISULFIDE);
        site_track.entries[29].flags.set(Site1dFlags::DISULFIDE);

        let mut single_dis = cys_parent.clone();
        single_dis[9] = Residue::A;
        let mut pair_dis = cys_parent.clone();
        pair_dis[9] = Residue::A;
        pair_dis[29] = Residue::A;
        let mut non_dis = cys_parent.clone();
        non_dis[4] = Residue::A;
        let mut del_dis = cys_parent.clone();
        del_dis.remove(9);
        let to_s = |v: &[Residue]| v.iter().map(|r| r.to_char()).collect::<String>();
        let batch = vec![
            format!("WT:{}", to_s(&cys_parent)),
            format!("C10A:{}", to_s(&single_dis)),
            format!("C10A_C30A:{}", to_s(&pair_dis)),
            format!("Y5A:{}", to_s(&non_dis)),
            format!("delC10:{}", to_s(&del_dis)),
        ];
        (cys_parent, table, site_track, batch)
    }

    #[test]
    fn chainsaw_tier3_disulfide_flag_and_multi_mutant_mode_zero_score_drift() {
        use crate::epistasis::site_context::BatchMultiMutantMode;
        let (cys_parent, table, site_track, batch) = build_chainsaw_tier3_test_fixture();
        let plain_res = table
            .evaluate_construct_batch_with_options(
                &batch,
                BatchEvalOptions {
                    parent_policy: BatchParentPolicy::ForcedVariantParent(&cys_parent),
                    ..BatchEvalOptions::default()
                },
            )
            .expect("plain batch");
        let flagged_res = table
            .evaluate_construct_batch_with_options(
                &batch,
                BatchEvalOptions {
                    parent_policy: BatchParentPolicy::ForcedVariantParent(&cys_parent),
                    site_track: Some(&site_track),
                    ..BatchEvalOptions::default()
                },
            )
            .expect("flagged batch");
        assert_eq!(
            flagged_res.meta.multi_mutant_mode,
            Some(BatchMultiMutantMode::AdditiveSingleSite)
        );
        for lbl in ["WT", "C10A", "C10A_C30A", "Y5A", "delC10"] {
            let a = plain_res
                .entries
                .iter()
                .find(|e| e.construct_label == lbl)
                .expect(lbl);
            let b = flagged_res
                .entries
                .iter()
                .find(|e| e.construct_label == lbl)
                .expect(lbl);
            assert_eq!(
                a.composite_score.map(f32::to_bits),
                b.composite_score.map(f32::to_bits),
                "disulfide flag must cause ZERO score drift on {lbl}"
            );
            assert_eq!(
                b.breaks_3d_disulfide,
                matches!(lbl, "C10A" | "C10A_C30A" | "delC10"),
                "breaks_3d_disulfide on {lbl}"
            );
        }
        let single_only = table
            .evaluate_construct_batch_with_options(
                &batch[..2],
                BatchEvalOptions {
                    parent_policy: BatchParentPolicy::ForcedVariantParent(&cys_parent),
                    ..BatchEvalOptions::default()
                },
            )
            .expect("single-only batch");
        assert_eq!(single_only.meta.multi_mutant_mode, None);
    }

    #[test]
    fn chainsaw_tier3_unmodeled_3d_backbone_gap_metadata() {
        use crate::epistasis::mpnn_ensemble::{
            BatchMpnnContext, EpistasisSiteSafetyContext, MpnnEnsembleScale, MsaFusionContext,
        };
        use crate::epistasis::site_context::BatchMpnn3dStatus;
        let (cys_parent, table, site_track, batch) = build_chainsaw_tier3_test_fixture();
        let mut ref_to_atom: Vec<Option<usize>> = (0..cys_parent.len()).map(Some).collect();
        ref_to_atom[4] = None;
        let col_to_atom = ref_to_atom.clone();
        let ddg = vec![[0.0f32; 20]; cys_parent.len()];
        let mpnn_ctx = BatchMpnnContext {
            scale: MpnnEnsembleScale {
                sigma_msa: 1.0,
                sigma_mpnn: 1.0,
                alpha: 1.0,
                shared_pairs: 100,
                mapped_positions: cys_parent.len() - 1,
                total_aligned_positions: cys_parent.len(),
                msa_context: MsaFusionContext::new_sanitized(120.0, 1.0),
                gemme_w_epi: 0.0,
            },
            col_to_mpnn_atom: &col_to_atom,
            ref_to_mpnn_atom: Some(&ref_to_atom),
            ddg_log_odds: &ddg,
            atom_reliability: None,
            model_label: Some("proteinmpnn_v48_020"),
            site_safety: EpistasisSiteSafetyContext::default(),
        };
        let gap_res = table
            .evaluate_construct_batch_with_options(
                &batch,
                BatchEvalOptions {
                    parent_policy: BatchParentPolicy::ForcedVariantParent(&cys_parent),
                    mpnn_context: Some(mpnn_ctx),
                    site_track: Some(&site_track),
                    ..BatchEvalOptions::default()
                },
            )
            .expect("gap batch");
        let y5a = gap_res
            .entries
            .iter()
            .find(|e| e.construct_label == "Y5A")
            .expect("Y5A");
        assert_eq!(
            y5a.mpnn_3d_status,
            Some(BatchMpnn3dStatus::UnmodeledBackboneGap)
        );
        assert_eq!(
            y5a.unmodeled_3d_sites
                .iter()
                .map(|p| p.get())
                .collect::<Vec<_>>(),
            vec![5]
        );
        let c10a = gap_res
            .entries
            .iter()
            .find(|e| e.construct_label == "C10A")
            .expect("C10A");
        assert_eq!(c10a.mpnn_3d_status, None);
        assert!(c10a.unmodeled_3d_sites.is_empty());
    }

    fn make_c4_test_candidate() -> EvaluatedBatchCandidate {
        EvaluatedBatchCandidate {
            construct_idx: 1,
            construct_label: "V1".to_owned(),
            at_col: Vec::new(),
            raw_residues: crate::test_helpers::parse_seq("ACDEFGHIKLMNPQRSTVWY"),
            stripped_offset0: 0,
            stripped_len: 20,
            stripped_n_cassette: false,
            stripped_c_cassette: false,
            mutated_sites: 1,
            pure_msa_indep: -3.25,
            effective_msa_epi: -1.75,
            parent_epi_gating: BatchParentEpiGating::ActiveOrUnanchored,
            fused_total: -4.5,
            mpnn_raw_nats: Some(-2.25),
            ultraconserved_violations: 0,
            outlier_kind: None,
            scan_indel_penalty: None,
            top_defect: None,
        }
    }

    #[test]
    fn c4_parent_anchored_axis_scores_preserve_distinct_axes_without_transposition() {
        use super::super::batch_frame::ConstructDiffOutcome;
        use super::super::mpnn_ensemble::{EpistasisSiteSafetyContext, MpnnEnsembleScale};
        use super::super::site_context::ConstructMutationEvent;

        let ddg = [[0.0f32; 20]; 1];
        let col_map = [Some(0usize)];
        let mpnn_ctx = BatchMpnnContext {
            scale: MpnnEnsembleScale {
                sigma_msa: 1.0,
                sigma_mpnn: 1.0,
                alpha: 1.0,
                shared_pairs: 20,
                mapped_positions: 1,
                total_aligned_positions: 1,
                msa_context: MsaFusionContext::new_sanitized(100.0, 1.0),
                gemme_w_epi: 0.0,
            },
            col_to_mpnn_atom: &col_map,
            ref_to_mpnn_atom: None,
            ddg_log_odds: &ddg,
            atom_reliability: None,
            model_label: None,
            site_safety: EpistasisSiteSafetyContext::default(),
        };
        let base_cand = make_c4_test_candidate();
        let anchor = BatchScoreAnchor {
            pure_msa_indep: -1.0,
            effective_msa_epi: -0.5,
            fused_total: -1.25,
            mpnn_raw_nats: Some(-0.25),
        };
        let ctx = BatchRankBuildCtx {
            ranking_mode: BatchRankingMode::ParentAnchored,
            anchor: Some(anchor),
            auto_anchor_cand_idx: None,
            parent_frame: None,
            mpnn_context: Some(mpnn_ctx),
            site_track: None,
            expressed_parent_mono_da: None,
        };

        let wt_scores =
            compute_parent_anchored_axis_scores(&base_cand, &ConstructDiffOutcome::default(), ctx);
        assert_eq!(wt_scores.msa_delta_e, Some(0.0));
        assert_eq!(wt_scores.epistatic_penalty, Some(0.0));
        assert_eq!(wt_scores.mpnn_3d_delta_e, Some(0.0));
        assert_eq!(wt_scores.composite_score, Some(0.0));

        let sub_diff = ConstructDiffOutcome {
            mutated_sites: 1,
            s_msa_count: 1,
            s_3d_count: 1,
            overhang_composite_bits: -0.5,
            overhang_mpnn_nats: -0.5,
            events: vec![ConstructMutationEvent::Sub {
                pos1: ConstructPos1::new(2).expect("pos"),
            }],
            ..ConstructDiffOutcome::default()
        };
        let scores = compute_parent_anchored_axis_scores(&base_cand, &sub_diff, ctx);
        assert_eq!(scores.msa_delta_e, Some(-2.25));
        assert_eq!(scores.epistatic_penalty, Some(-1.25));
        assert_eq!(scores.mpnn_3d_delta_e, Some(-2.5));
        assert_eq!(scores.composite_score, Some(-3.75));

        let zero_gated_cand = EvaluatedBatchCandidate {
            parent_epi_gating: BatchParentEpiGating::AllParentDiffsZeroGated,
            ..base_cand
        };
        let zero_gated_scores =
            compute_parent_anchored_axis_scores(&zero_gated_cand, &sub_diff, ctx);
        assert_eq!(zero_gated_scores.epistatic_penalty, Some(0.0));
        assert_eq!(zero_gated_scores.msa_delta_e, Some(-2.25));

        let overhang_diff = ConstructDiffOutcome {
            mutated_sites: 1,
            s_msa_count: 0,
            s_3d_count: 1,
            overhang_composite_bits: -1.5,
            overhang_mpnn_nats: -1.125,
            ..ConstructDiffOutcome::default()
        };
        let overhang_scores =
            compute_parent_anchored_axis_scores(&zero_gated_cand, &overhang_diff, ctx);
        assert_eq!(overhang_scores.msa_delta_e, None);
        assert_eq!(overhang_scores.epistatic_penalty, None);
        assert_eq!(overhang_scores.mpnn_3d_delta_e, Some(-1.125));
        assert_eq!(overhang_scores.composite_score, Some(-4.75));
    }

    #[test]
    fn c4_shared_batch_helpers_enforce_bounds_and_parity() {
        use super::super::site_context::{
            ConstructMutationEvent, PerResidue3dSiteTrack, Residue3dSiteEntry, ResidueBurialClass,
            ResidueDsspClass, Site1dFlags,
        };

        assert!(validate_batch_construct_seqs(&[]).is_err());
        assert!(validate_batch_construct_seqs(&["ACDEF".to_owned()]).is_ok());
        let oversized = vec!["ACDEF".to_owned(); MAX_CONSTRUCT_BATCH_SIZE + 1];
        assert!(validate_batch_construct_seqs(&oversized).is_err());

        let wt = crate::test_helpers::parse_seq("ACDEFGHIKLMNPQRSTVWY");
        let mut mut_seq = wt.clone();
        mut_seq[1] = Residue::A;
        let wt_mono = monoisotopic_mass_da_for_residues(&wt);
        let mut_mono = monoisotopic_mass_da_for_residues(&mut_seq);
        assert_eq!(
            compute_cand_delta_mass_da(&mut_seq, wt_mono),
            compute_delta_mass_da_from_mono(mut_mono, wt_mono)
        );

        let mut entries = vec![
            Residue3dSiteEntry {
                dssp: Some(ResidueDsspClass::Helix),
                burial: Some(ResidueBurialClass::Core),
                ..Residue3dSiteEntry::default()
            };
            wt.len()
        ];
        entries[1].flags = Site1dFlags::DISULFIDE;
        let track = PerResidue3dSiteTrack { entries };
        let pos2 = ConstructPos1::new(2).expect("pos2");
        let events = vec![ConstructMutationEvent::Sub { pos1: pos2 }];
        let span = SiteTrackFrameSpan {
            raw_parent_len: wt.len(),
            cargo_offset0: 0,
            cargo_len: wt.len(),
        };
        let ann = resolve_batch_site_annotation(Some(&track), &events, 1, span);
        assert!(ann.breaks_3d_disulfide);
        assert!(ann.site.is_some());
        let wt_ann = resolve_batch_site_annotation(Some(&track), &events, 0, span);
        assert!(!wt_ann.breaks_3d_disulfide);
        assert_eq!(wt_ann.site, None);

        assert_eq!(
            fallback_unscored_batch_status(&[]),
            BatchVariantStatus::Outlier(BatchOutlierKind::UnalignedOutlier)
        );
        assert_eq!(
            fallback_unscored_batch_status(&[pos2]),
            BatchVariantStatus::UnscoredOutsideCoverage
        );
        let outlier_entry = unscored_batch_rank_entry(UnscoredBatchEntrySpec {
            construct_idx: 0,
            construct_label: "OUT".to_owned(),
            status: BatchVariantStatus::Outlier(BatchOutlierKind::UnalignedOutlier),
            mutated_sites: 1,
            ultraconserved_violations: 0,
            unscored_positions: Vec::new(),
            delta_mass_da: None,
            unmodeled_3d_sites: vec![pos2],
        });
        assert_eq!(outlier_entry.mpnn_3d_status, None);
        assert!(outlier_entry.unmodeled_3d_sites.is_empty());
    }

    #[test]
    fn c4_shared_dms_helpers_enforce_span_topk_and_redox_parity() {
        let pos1 = ConstructPos1::new(1).expect("pos1");
        let pos2 = ConstructPos1::new(2).expect("pos2");
        assert!(validate_dms_window_span(100, 0, 10, "construct").is_err());
        assert!(validate_dms_window_span(100, 12, 10, "construct").is_err());
        assert!(validate_dms_window_span(100, 1, 101, "construct").is_err());
        assert!(validate_dms_window_span(100, 1, 65, "construct").is_err());
        let valid_span = validate_dms_window_span(100, 1, 64, "construct").expect("valid 64");
        assert_eq!(valid_span.width, 64);
        assert_eq!(effective_dms_top_k(0), DEFAULT_DMS_TOP_K);
        assert_eq!(effective_dms_top_k(7), 7);
        assert_eq!(
            effective_dms_top_k(99_999),
            usize::from(MAX_DMS_WINDOW_COLS) * 19
        );

        let mut singles = vec![
            DmsSingleMutantEntry {
                rank: 0,
                centroid_col: None,
                construct_pos: Some(pos2),
                wt_aa: 'A',
                mut_aa: 'C',
                mutation_code: "A2C".to_owned(),
                composite_score: 0.5,
                msa_delta_e: None,
                epistatic_penalty: None,
                mpnn_3d_delta_e: Some(0.5),
                ultraconserved: false,
                redox_cys_warning: true,
            },
            DmsSingleMutantEntry {
                rank: 0,
                centroid_col: None,
                construct_pos: Some(pos1),
                wt_aa: 'M',
                mut_aa: 'A',
                mutation_code: "M1A".to_owned(),
                composite_score: 0.5,
                msa_delta_e: None,
                epistatic_penalty: None,
                mpnn_3d_delta_e: Some(0.5),
                ultraconserved: false,
                redox_cys_warning: false,
            },
        ];
        sort_truncate_and_rank_dms_singles(&mut singles, 2);
        assert_eq!(singles[0].mutation_code, "M1A");
        assert_eq!(singles[0].rank, 1);
        assert_eq!(singles[1].mutation_code, "A2C");
        assert_eq!(singles[1].rank, 2);
        assert!(
            finalize_dms_redox_cys_note(CompartmentRedoxRegime::OxidizingDisulfide, &singles, &[])
                .is_some()
        );
        assert_eq!(
            finalize_dms_redox_cys_note(CompartmentRedoxRegime::ReducingCytosol, &singles, &[]),
            None
        );
    }
}
