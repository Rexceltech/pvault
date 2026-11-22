//! Hoisted Cluster Epistasis Evaluation, Construct Batch Ranking, and Windowed In-Silico DMS.

use super::contacts_csr::{EpistasisGatingMode, HoistedColumn3dContacts};
use super::indel_hmm::{
    ColumnIndelProfile, IndelDefectKind, IndelRunSpan, ProjectedIndelDefect,
    extract_projected_columns_and_insertions, hoist_column_indel_profiles, score_deletion_run,
    score_internal_insertion,
};
use super::msa_mi::{
    SampledRowBitmask, compute_apc_marginals_and_coupled_pairs_from_bitmasks,
    pairwise_epistatic_log2_bits,
};
use super::parsers::{format_top_defect, parse_labeled_construct_sequence};
use super::{
    DEFAULT_DMS_TOP_K, MAX_CONSTRUCT_BATCH_SIZE, MAX_CONSTRUCT_MUTATED_SITES, MAX_DMS_WINDOW_COLS,
    MIN_EPISTASIS_PAIRWISE_NEFF, NON_GAP_BITMASK_SLOT,
};
use crate::types::{
    CentroidCol, CentroidCol0, CentroidCol1, CentroidColSpan1, ClusterId, Construct, ConstructPos1,
    ConstructSpan1, FrameProjection, Residue,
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

/// Zero-shot mutational effect classification (`1 byte`, non-zero niche).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MutationalEffectClass {
    /// $\Delta E < -1.0$: evolutionary constraint violation / predicted destabilizing.
    Destabilizing = 1,
    /// $-1.0 \le \Delta E \le +0.5$: tolerated / nearly neutral polymorphism.
    NearlyNeutral = 2,
    /// $\Delta E > +0.5$: reversion toward clade consensus / predicted beneficial.
    Beneficial = 3,
}

const _: () = assert!(core::mem::size_of::<Option<MutationalEffectClass>>() == 1);

impl MutationalEffectClass {
    #[inline]
    #[must_use]
    pub fn from_delta_e(delta_e: f32) -> Self {
        if delta_e < -1.0 {
            Self::Destabilizing
        } else if delta_e > 0.5 {
            Self::Beneficial
        } else {
            Self::NearlyNeutral
        }
    }
}

/// Cohesive zero-shot epistatic construct fitness summary with explicit parent-reference provenance (`INV-AUDIT-CLADE-VS-PARENT-FITNESS-1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
        }
    }
}

/// Ranked candidate construct entry in a hoisted batch leaderboard (`RM-43`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConstructBatchRankEntry {
    pub rank: u16,
    pub construct_idx: u16,
    pub construct_label: String,
    pub mutated_sites: u16,
    pub composite_score: f32,
    pub delta_log_odds: f32,
    pub epistatic_penalty: f32,
    pub ultraconserved_violations: u16,
    pub effect_class: MutationalEffectClass,
    pub top_defect: String,
}

/// Coordinate frame of a [`WindowedDmsReport`] (`INV-DMS-FRAME-PARITY-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
pub struct DmsSingleMutantEntry {
    pub rank: u16,
    /// `1-based` cluster centroid column (`1..=M`).
    pub centroid_col: CentroidCol1,
    /// `1-based` construct residue position (`1..=L_construct`), `Some` iff `coordinate_frame == Construct`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub construct_pos: Option<ConstructPos1>,
    pub wt_aa: char,
    pub mut_aa: char,
    pub mutation_code: String,
    pub composite_score: f32,
    pub delta_log_odds: f32,
    pub epistatic_penalty: f32,
    pub ultraconserved: bool,
}

/// Ranked epistatically coupled double-mutant entry in a windowed in-silico DMS scan (`RM-43`, `INV-DMS-FRAME-PARITY-1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
}

/// Windowed in-silico saturation mutagenesis report (`RM-43`, `INV-DMS-FRAME-PARITY-1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    pub locked_columns_hex: String,
    pub top_single_mutants: Vec<DmsSingleMutantEntry>,
    pub top_double_mutants: Vec<DmsDoubleMutantEntry>,
}

impl WindowedDmsReport {
    #[inline]
    #[must_use]
    pub const fn coordinate_frame(&self) -> DmsCoordinateFrame {
        self.target.coordinate_frame()
    }
}

/// Single APC-corrected mutual information co-evolutionary coupling pair `(col_i, col_j)` (`0-based` [`CentroidCol0`]).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColumnEpistasisCoupling {
    /// `0-based` cluster centroid column `i` (`0..M`).
    pub col_i: CentroidCol0,
    /// `0-based` cluster centroid column `j` (`0..M`).
    pub col_j: CentroidCol0,
    pub raw_mi_bits: f32,
    pub mi_apc_bits: f32,
    pub distance_angstroms: Option<f32>,
}

impl ColumnEpistasisCoupling {
    /// Explicit `1-based` centroid column `i` (`1..=M`).
    #[inline]
    #[must_use]
    pub const fn col_i_1based(self) -> u16 {
        self.col_i.to_1based().get()
    }

    /// Explicit `1-based` centroid column `j` (`1..=M`).
    #[inline]
    #[must_use]
    pub const fn col_j_1based(self) -> u16 {
        self.col_j.to_1based().get()
    }
}

/// Co-evolutionary epistasis report ($MI_{ij}^{\text{APC}}$) for a cluster or clade.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColumnEpistasisReport {
    pub cluster_id: ClusterId,
    pub evaluated_seqs: u32,
    pub active_columns: u16,
    pub top_couplings: Vec<ColumnEpistasisCoupling>,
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

/// Cache-resident hoisted cluster epistasis and conservation lookup table
/// (`INV-HOIST-TABLE-CACHE-1` / `INV-EPISTASIS-1024-CONTACT-APC-1`).
///
/// Pre-transposes up to `1,024` sampled MSA rows into a flat `L × 21` array of [`SampledRowBitmask`]
/// (`2,688 B` per column = `806.4 KiB` for `L = 300`, fitting inside L2 cache) alongside the
/// per-column Dirichlet log-odds profile (`dms_delta_e`), `RM-19` ultraconserved column flags,
/// optional 3D $C_\alpha - C_\alpha \le 12.0\text{ \AA}$ contact CSR, and encapsulated APC background state.
#[derive(Clone, Debug, PartialEq)]
pub struct HoistedClusterEpistasisTable {
    pub cluster_id: ClusterId,
    pub centroid_residues: Vec<Residue>,
    pub sampled_rows: u16,
    /// Effective MSA depth ($M_{\text{eff}}$ / cluster `neff`) gating pairwise couplings
    /// (`effective_neff >= MIN_EPISTASIS_PAIRWISE_NEFF` = `64.0`, Hopf et al. 2017).
    pub effective_neff: f32,
    pub(super) col_residue_masks: Vec<[SampledRowBitmask; 21]>,
    pub(super) col_indel_profile: Vec<ColumnIndelProfile>,
    pub dms_delta_e: Vec<[f32; 20]>,
    pub ultraconserved_flags: Vec<bool>,
    pub dominant_residues: Vec<Residue>,
    pub epistasis_report: ColumnEpistasisReport,
    pub gating_mode: EpistasisGatingMode,
    pub contacts_3d: Option<HoistedColumn3dContacts>,
    /// Encapsulated Dunn et al. (2008) APC background marginals and coupled-pair CSR (`INV-PERF-APC-1`).
    pub(super) apc_background: ApcBackgroundState,
}

#[derive(Copy, Clone, Debug)]
pub(super) struct ProjectedMutatedSite {
    pub(super) col_idx: usize,
    pub(super) wt_aa: Residue,
    pub(super) mut_aa: Residue,
    pub(super) indep_delta_e: f32,
}

#[derive(Clone, Debug)]
pub(super) struct MutatedSitesScan {
    pub(super) sites: Vec<ProjectedMutatedSite>,
    pub(super) total_mutated_positions: u16,
    pub(super) aligned_positions: u16,
    pub(super) exact_matches: u16,
    pub(super) delta_e_indep: f32,
    pub(super) ultraconserved_violations: u16,
    pub(super) worst_single: Option<ProjectedMutatedSite>,
    pub(super) worst_indel: Option<ProjectedIndelDefect>,
}

#[derive(Copy, Clone, Debug)]
struct DmsWindowTargetSite {
    pub(super) col_idx: usize,
    col_1based: CentroidCol1,
    construct_pos: Option<ConstructPos1>,
    ref_aa: Residue,
    bit_offset: u8,
}

#[derive(Clone, Debug)]
struct PreparedDmsWindowContext {
    target: DmsWindowTarget,
    centroid_span: Option<CentroidColSpan1>,
    targets: Vec<DmsWindowTargetSite>,
    base_at_col: Vec<Option<Residue>>,
    col_to_construct_pos1: Vec<Option<ConstructPos1>>,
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
        let col_indel_profile = hoist_column_indel_profiles(
            &input.centroid_residues,
            &input.col_residue_masks,
            input.sampled_rows,
            effective_neff,
        );
        let apc_background = match input.apc_init {
            ApcMiInitMode::ComputeIfDeep if effective_neff >= MIN_EPISTASIS_PAIRWISE_NEFF => {
                let (col_apc_marginal, mean_apc_mi, apc_coupled_pairs) =
                    compute_apc_marginals_and_coupled_pairs_from_bitmasks(&input.col_residue_masks);
                ApcBackgroundState::Computed {
                    col_apc_marginal,
                    mean_apc_mi,
                    apc_coupled_pairs,
                }
            }
            ApcMiInitMode::ComputeIfDeep | ApcMiInitMode::DeferUntilGatingResolved => {
                ApcBackgroundState::Uncomputed
            }
        };
        Self {
            cluster_id,
            centroid_residues: input.centroid_residues,
            sampled_rows: input.sampled_rows,
            effective_neff,
            col_residue_masks: input.col_residue_masks,
            col_indel_profile,
            dms_delta_e: input.dms_delta_e,
            ultraconserved_flags: input.ultraconserved_flags,
            dominant_residues: input.dominant_residues,
            epistasis_report: input.epistasis_report,
            gating_mode: EpistasisGatingMode::ApcBackgroundCorrected,
            contacts_3d: None,
            apc_background,
        }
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

    /// Clears encapsulated APC background state to [`ApcBackgroundState::Uncomputed`].
    #[inline]
    pub fn clear_apc_background(&mut self) {
        self.apc_background = ApcBackgroundState::Uncomputed;
    }

    /// Enforces the canonical [`ApcBackgroundState`] bijection (`INV-PERF-APC-1`):
    /// - Clears APC state to `Uncomputed` if `Contact3dGated` or `effective_neff < 64.0`.
    /// - Materializes APC marginals and coupled-pair CSR iff `ApcBackgroundCorrected` and
    ///   `effective_neff >= 64.0` and currently `Uncomputed`.
    pub fn ensure_apc_background_computed(&mut self) {
        if self.gating_mode == EpistasisGatingMode::Contact3dGated
            || self.effective_neff < MIN_EPISTASIS_PAIRWISE_NEFF
        {
            self.apc_background = ApcBackgroundState::Uncomputed;
            return;
        }
        if matches!(self.apc_background, ApcBackgroundState::Uncomputed) {
            let (col_apc_marginal, mean_apc_mi, apc_coupled_pairs) =
                compute_apc_marginals_and_coupled_pairs_from_bitmasks(&self.col_residue_masks);
            self.apc_background = ApcBackgroundState::Computed {
                col_apc_marginal,
                mean_apc_mi,
                apc_coupled_pairs,
            };
        }
    }

    /// Sets the effective MSA depth (`effective_neff`, clamped to `>= 0.0` when finite, else `0.0`),
    /// recomputing `col_indel_profile` (`INV-EPISTASIS-HMM-INDEL-1`) and enforcing the bidirectional
    /// [`ApcBackgroundState`] bijection (`INV-PERF-APC-1`).
    #[must_use]
    pub fn with_effective_neff(mut self, effective_neff: f32) -> Self {
        self.effective_neff = sanitize_effective_neff(effective_neff);
        self.col_indel_profile = hoist_column_indel_profiles(
            &self.centroid_residues,
            &self.col_residue_masks,
            self.sampled_rows,
            self.effective_neff,
        );
        self.ensure_apc_background_computed();
        self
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
        let c_len = self.centroid_residues.len();
        if c_len == 0 || construct_residues.is_empty() || self.dms_delta_e.len() != c_len {
            return ConstructFitnessSummary::default();
        }
        let scope = match mode {
            AlignmentFrameMode::Global => DeletionFrameScope::Global,
            AlignmentFrameMode::GlocalDomainOverhang => DeletionFrameScope::SelfGlocal,
        };
        let scan = self.scan_construct_mutations_with_scope(construct_residues, scope);
        self.finalize_construct_fitness_summary(&scan)
    }

    /// Computes the aligned centroid column envelope `(first_col, last_col)` of `construct_residues`
    /// when at least [`GLOCAL_MIN_DOMAIN_LEN`] (`50`) positions align, suitable as a chunk-invariant
    /// `reference_envelope` for [`Self::evaluate_construct_batch_with_reference_envelope`].
    #[must_use]
    pub fn aligned_centroid_envelope(
        &self,
        construct_residues: &[Residue],
    ) -> Option<(usize, usize)> {
        let c_len = self.centroid_residues.len();
        if c_len == 0 || construct_residues.is_empty() {
            return None;
        }
        let stripped =
            strip_non_homologous_terminal_cassette(construct_residues, &self.centroid_residues);
        let proj =
            FrameProjection::<Construct, CentroidCol>::build(stripped, &self.centroid_residues);
        if proj.is_one_to_one() {
            let n = stripped.len().min(c_len);
            return (n >= usize::from(GLOCAL_MIN_DOMAIN_LEN)).then_some((0, n - 1));
        }
        let mut first: Option<usize> = None;
        let mut last: Option<usize> = None;
        let mut aligned = 0usize;
        for c_idx in 0..c_len {
            if proj.project_back_raw_0based(c_idx).is_some() {
                aligned += 1;
                first.get_or_insert(c_idx);
                last = Some(c_idx);
            }
        }
        if aligned >= usize::from(GLOCAL_MIN_DOMAIN_LEN) {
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
        self.finalize_construct_fitness_summary(&scan)
    }

    fn finalize_construct_fitness_summary(
        &self,
        scan: &MutatedSitesScan,
    ) -> ConstructFitnessSummary {
        let reference_pct_id = if scan.aligned_positions == 0 {
            0.0
        } else {
            ((f32::from(scan.exact_matches) * 100.0 / f32::from(scan.aligned_positions)) * 10.0)
                .round()
                / 10.0
        };
        if scan.total_mutated_positions == 0 && scan.delta_e_indep == 0.0 {
            return ConstructFitnessSummary {
                effect_class: (scan.aligned_positions > 0)
                    .then_some(MutationalEffectClass::NearlyNeutral),
                reference_pct_id,
                ..ConstructFitnessSummary::default()
            };
        }
        let (delta_e_epistatic, _) = self.compute_epistatic_sum_and_worst_defect(&scan.sites);
        let delta_e_total = scan.delta_e_indep + delta_e_epistatic;
        ConstructFitnessSummary {
            mutated_positions: scan.total_mutated_positions,
            delta_e_indep: scan.delta_e_indep,
            delta_e_epistatic,
            delta_e_total,
            effect_class: Some(MutationalEffectClass::from_delta_e(delta_e_total)),
            reference_accession: None,
            reference_pct_id,
        }
    }

    /// Hoists a wild-type construct's `FrameProjection`, internal insertions, and background pairwise
    /// epistatic sums once so thousands of DMS single/multi-mutant variants can be scored relative to
    /// WT in $O(d^2)$ (`O(1)` for single mutants) instead of $O(M \cdot (L^2 + K^2))$.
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
            let (projected_cols, projected_ins) =
                extract_projected_columns_and_insertions(&proj, wt_residues, c_len);
            wt_at_col = projected_cols;
            wt_insertions = projected_ins;
            for c_idx in 0..c_len {
                if let Some(q_pos) = proj.project_back_raw_0based(c_idx)
                    && let Some(m) = construct_to_col.get_mut(q_pos.as_usize())
                {
                    *m = Some(c_idx);
                }
            }
        }
        let wt_scan = self.collect_mutated_sites_with_insertions(&wt_at_col, &wt_insertions);
        let wt_summary = self.finalize_construct_fitness_summary(&wt_scan);
        let wt_differing_count = usize::from(wt_scan.total_mutated_positions);
        let bg_epistasis = if wt_differing_count < MAX_CONSTRUCT_MUTATED_SITES {
            let mut bg = vec![[0.0f32; 20]; c_len];
            if !wt_scan.sites.is_empty() && self.sampled_rows > 0 {
                for (col_idx, (&centroid_aa, col_bg)) in
                    self.centroid_residues.iter().zip(bg.iter_mut()).enumerate()
                {
                    if wt_at_col[col_idx].is_none() {
                        continue;
                    }
                    for (aa_idx, slot) in col_bg.iter_mut().enumerate() {
                        let cand_aa = Residue::ALL[aa_idx];
                        if cand_aa == centroid_aa {
                            continue;
                        }
                        let mut sum = 0.0f32;
                        for other in &wt_scan.sites {
                            if other.col_idx != col_idx {
                                sum += self.pairwise_site_epistasis(
                                    col_idx,
                                    centroid_aa,
                                    cand_aa,
                                    other.col_idx,
                                    other.wt_aa,
                                    other.mut_aa,
                                );
                            }
                        }
                        *slot = sum;
                    }
                }
            }
            Some(bg)
        } else {
            None
        };
        HoistedWtEpistasisContext {
            wt_at_col,
            wt_insertions,
            construct_to_col,
            wt_summary,
            wt_differing_count,
            bg_epistasis,
        }
    }

    /// Evaluates the pairwise epistatic penalty ($\Delta E_{\text{epistatic}}$) of substituting
    /// `cand_aa` at `col_idx` (0-based centroid column) against the construct's existing mutations.
    #[must_use]
    pub fn evaluate_single_mutation_epistasis(
        &self,
        construct_residues: &[Residue],
        col_idx: usize,
        cand_aa: Residue,
    ) -> f32 {
        let Some(&wt_aa) = self.centroid_residues.get(col_idx) else {
            return 0.0;
        };
        let scan = self.scan_construct_mutations(construct_residues);
        let mut penalty = 0.0f32;
        for other in &scan.sites {
            if other.col_idx != col_idx {
                penalty += self.pairwise_site_epistasis(
                    col_idx,
                    wt_aa,
                    cand_aa,
                    other.col_idx,
                    other.wt_aa,
                    other.mut_aa,
                );
            }
        }
        penalty
    }

    /// Pre-evaluates the pairwise epistatic penalty (`[f32; 20]`) for all 20 canonical amino acids
    /// at every centroid column `0..centroid_len` against the construct's existing mutations,
    /// running `scan_construct_mutations` only once (`INV-EPISTASIS-SCAN-HOIST`).
    #[must_use]
    pub fn evaluate_all_column_epistasis_for_construct(
        &self,
        construct_residues: &[Residue],
    ) -> Vec<[f32; 20]> {
        let c_len = self.centroid_residues.len();
        let mut out = vec![[0.0f32; 20]; c_len];
        if c_len == 0 || construct_residues.is_empty() {
            return out;
        }
        let scan = self.scan_construct_mutations(construct_residues);
        if scan.sites.is_empty() {
            return out;
        }
        for (col_idx, (&wt_aa, col_out)) in self
            .centroid_residues
            .iter()
            .zip(out.iter_mut())
            .enumerate()
        {
            for (aa_idx, slot) in col_out.iter_mut().enumerate() {
                let cand_aa = Residue::ALL[aa_idx];
                let mut penalty = 0.0f32;
                for other in &scan.sites {
                    if other.col_idx != col_idx {
                        penalty += self.pairwise_site_epistasis(
                            col_idx,
                            wt_aa,
                            cand_aa,
                            other.col_idx,
                            other.wt_aa,
                            other.mut_aa,
                        );
                    }
                }
                *slot = penalty;
            }
        }
        out
    }

    /// Scores a batch of `1..=128` candidate construct sequences against the hoisted table in a single pass
    /// and returns a deterministic leaderboard sorted descending by `composite_score` ($\Delta E_{\text{total}}$).
    ///
    /// Executes in chunk-invariant [`AlignmentFrameMode::Global`] mode while stripping synthetic
    /// terminal engineering cassettes that are non-homologous to the centroid terminus
    /// (`INV-D2-GLOCAL-HMM-AND-CORE-DEL-7`).
    pub fn evaluate_construct_batch(
        &self,
        construct_seqs: &[String],
    ) -> anyhow::Result<Vec<ConstructBatchRankEntry>> {
        self.evaluate_construct_batch_with_reference_envelope(construct_seqs, None)
    }

    /// Scores a batch of `1..=128` candidate construct sequences against the hoisted table using an
    /// optional fixed primary-construct `reference_envelope = Some((first_col, last_col))`
    /// (`INV-D2-GLOCAL-HMM-AND-CORE-DEL-7`): centroid overhangs strictly outside the fixed reference
    /// envelope pay `0` terminal penalty, while deletions overlapping `first_col..=last_col` pay full
    /// Durbin affine deletion log-odds (preserving chunk-order invariance and `0%` truncation-decoy
    /// inversions).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Batch size <= 128 fits in u16"
    )]
    pub fn evaluate_construct_batch_with_reference_envelope(
        &self,
        construct_seqs: &[String],
        reference_envelope: Option<(usize, usize)>,
    ) -> anyhow::Result<Vec<ConstructBatchRankEntry>> {
        if construct_seqs.is_empty() {
            anyhow::bail!("construct_seqs must contain at least 1 candidate sequence");
        }
        if construct_seqs.len() > MAX_CONSTRUCT_BATCH_SIZE {
            anyhow::bail!(
                "construct_seqs batch size {} exceeds maximum allowed ({MAX_CONSTRUCT_BATCH_SIZE})",
                construct_seqs.len()
            );
        }

        let scope = match reference_envelope {
            Some((first, last))
                if last >= first && last - first + 1 >= usize::from(GLOCAL_MIN_DOMAIN_LEN) =>
            {
                DeletionFrameScope::FixedReferenceEnvelope(first, last)
            }
            _ => DeletionFrameScope::Global,
        };

        let mut entries = Vec::with_capacity(construct_seqs.len());
        for (idx, raw_entry) in construct_seqs.iter().enumerate() {
            let (label, residues) = parse_labeled_construct_sequence(raw_entry, idx)?;
            let scored_slice =
                strip_non_homologous_terminal_cassette(&residues, &self.centroid_residues);
            let scan = self.scan_construct_mutations_with_scope(scored_slice, scope);
            let (delta_e_epistatic, worst_pair) =
                self.compute_epistatic_sum_and_worst_defect(&scan.sites);
            let composite_score = scan.delta_e_indep + delta_e_epistatic;
            let top_defect =
                format_top_defect(&scan.sites, scan.worst_single, worst_pair, scan.worst_indel);

            entries.push(ConstructBatchRankEntry {
                rank: 0,
                construct_idx: idx as u16,
                construct_label: label,
                mutated_sites: scan.total_mutated_positions,
                composite_score,
                delta_log_odds: scan.delta_e_indep,
                epistatic_penalty: delta_e_epistatic,
                ultraconserved_violations: scan.ultraconserved_violations,
                effect_class: MutationalEffectClass::from_delta_e(composite_score),
                top_defect,
            });
        }

        entries.sort_by(|a, b| {
            b.composite_score
                .total_cmp(&a.composite_score)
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
        Ok(entries)
    }

    /// Performs a windowed in-silico saturation mutagenesis (DMS) scan across `1-based` inclusive
    /// coordinates `[span_start_1idx, span_end_1idx]` ($W \le 64$, `INV-DMS-FRAME-PARITY-1`):
    /// - **`Construct` frame** (when `base_residues` is non-empty): validates `1..=L_construct`,
    ///   projects through [`FrameProjection<Construct, CentroidCol>`], skips unaligned tag overhangs,
    ///   never invents wild-type residues on cropped columns, and indexes `locked_columns_hex` by
    ///   `construct_pos_1based - span_start_1based`.
    /// - **`Centroid` frame** (when `base_residues` is `None` or empty): validates `1..=M` on the
    ///   cluster centroid and indexes `locked_columns_hex` by `col - col_start`.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Evaluated window column count <= 64 and top_k <= 1216 fit in u16"
    )]
    pub fn scan_windowed_dms(
        &self,
        base_residues: Option<&[Residue]>,
        span_start_1idx: u16,
        span_end_1idx: u16,
        top_k: usize,
    ) -> anyhow::Result<WindowedDmsReport> {
        let ctx = self.prepare_dms_window_context(base_residues, span_start_1idx, span_end_1idx)?;
        let max_cap = usize::from(MAX_DMS_WINDOW_COLS) * 19;
        let effective_k = if top_k == 0 {
            DEFAULT_DMS_TOP_K
        } else {
            top_k.min(max_cap)
        };

        let window_cols = ctx.targets.len() as u16;
        let (locked_mask, locked_count) = self.compute_window_lock_mask(&ctx.targets);
        let mutable_count = window_cols.saturating_sub(locked_count);
        let locked_columns_hex = format!("0x{locked_mask:016x}");

        let (mut single_mutants, evaluated_single_mutants) = self.sweep_window_single_mutants(&ctx);
        single_mutants.sort_by(|a, b| {
            b.composite_score
                .total_cmp(&a.composite_score)
                .then_with(|| a.construct_pos.cmp(&b.construct_pos))
                .then_with(|| a.centroid_col.cmp(&b.centroid_col))
                .then_with(|| a.mut_aa.cmp(&b.mut_aa))
        });
        single_mutants.truncate(effective_k);
        for (idx, item) in single_mutants.iter_mut().enumerate() {
            item.rank = (idx + 1) as u16;
        }

        let (mut double_mutants, evaluated_double_mutants) = self.sweep_window_double_mutants(&ctx);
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
        double_mutants.truncate(effective_k);
        for (idx, item) in double_mutants.iter_mut().enumerate() {
            item.rank = (idx + 1) as u16;
        }

        Ok(WindowedDmsReport {
            target: ctx.target,
            centroid_span: ctx.centroid_span,
            window_cols,
            evaluated_single_mutants,
            evaluated_double_mutants,
            mutable_columns_count: mutable_count,
            locked_columns_count: locked_count,
            locked_columns_hex,
            top_single_mutants: single_mutants,
            top_double_mutants: double_mutants,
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
        let (batch_evaluated_count, batch_leaderboard) = match req.batch_construct_seqs {
            Some(seqs) if !seqs.is_empty() => {
                let lb = self.evaluate_construct_batch(seqs)?;
                let count = lb.len();
                (Some(count), Some(lb))
            }
            _ => (None, None),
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
            batch_leaderboard,
            dms_window,
        })
    }

    pub(super) fn scan_construct_mutations(
        &self,
        construct_residues: &[Residue],
    ) -> MutatedSitesScan {
        self.scan_construct_mutations_with_scope(construct_residues, DeletionFrameScope::Global)
    }

    fn scan_construct_mutations_with_scope(
        &self,
        construct_residues: &[Residue],
        scope: DeletionFrameScope,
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
                aligned_positions: exact_len,
                exact_matches: exact_len,
                delta_e_indep: 0.0,
                ultraconserved_violations: 0,
                worst_single: None,
                worst_indel: None,
            };
        }
        if proj.is_one_to_one() {
            let mut sites = Vec::new();
            let mut total_mutated_positions = 0u16;
            let aligned_positions =
                u16::try_from(self.centroid_residues.len().min(construct_residues.len()))
                    .unwrap_or(u16::MAX);
            let mut exact_matches = 0u16;
            let mut delta_e_indep = 0.0f32;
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
                    let mut_idx = mut_aa.as_usize().min(19);
                    let site_delta = self.dms_delta_e[col_idx][mut_idx];
                    delta_e_indep += site_delta;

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
                aligned_positions,
                exact_matches,
                delta_e_indep,
                ultraconserved_violations,
                worst_single,
                worst_indel: None,
            }
        } else {
            let c_len = self.centroid_residues.len();
            let (construct_at_col, insertions) =
                extract_projected_columns_and_insertions(&proj, construct_residues, c_len);
            self.collect_mutated_sites_with_insertions_and_scope(
                &construct_at_col,
                &insertions,
                scope,
            )
        }
    }

    fn collect_mutated_sites_with_insertions(
        &self,
        construct_at_col: &[Option<Residue>],
        insertions: &[IndelRunSpan],
    ) -> MutatedSitesScan {
        self.collect_mutated_sites_with_insertions_and_scope(
            construct_at_col,
            insertions,
            DeletionFrameScope::Global,
        )
    }

    fn collect_mutated_sites_with_insertions_and_scope(
        &self,
        construct_at_col: &[Option<Residue>],
        insertions: &[IndelRunSpan],
        scope: DeletionFrameScope,
    ) -> MutatedSitesScan {
        let mut scan = self.collect_aligned_substitutions(construct_at_col);
        self.accumulate_deletion_runs(construct_at_col, scope, &mut scan);
        self.accumulate_internal_insertions(insertions, &mut scan);
        rank_and_cap_mutated_sites(&mut scan.sites);
        scan
    }

    fn collect_aligned_substitutions(
        &self,
        construct_at_col: &[Option<Residue>],
    ) -> MutatedSitesScan {
        let mut sites = Vec::new();
        let mut total_mutated_positions = 0u16;
        let mut aligned_positions = 0u16;
        let mut exact_matches = 0u16;
        let mut delta_e_indep = 0.0f32;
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
            let mut_idx = mut_aa.as_usize().min(19);
            let site_delta = self.dms_delta_e[col_idx][mut_idx];
            delta_e_indep += site_delta;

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
            aligned_positions,
            exact_matches,
            delta_e_indep,
            ultraconserved_violations,
            worst_single,
            worst_indel: None,
        }
    }

    fn accumulate_deletion_runs(
        &self,
        construct_at_col: &[Option<Residue>],
        scope: DeletionFrameScope,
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
        let glocal_bounds: Option<(usize, usize)> = match scope {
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
            let penalty = score_deletion_run(&self.col_indel_profile, scored_start, scored_end);
            scan.delta_e_indep += penalty;

            if let Some((first, last)) = first_aligned_col.zip(last_aligned_col)
                && scored_start > first
                && scored_end < last
            {
                let run_len = u16::try_from(scored_end - scored_start + 1).unwrap_or(u16::MAX);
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

            let candidate = ProjectedIndelDefect {
                kind: IndelDefectKind::Deletion {
                    start_col_1based: u16::try_from(scored_start + 1).unwrap_or(u16::MAX),
                    end_col_1based: u16::try_from(scored_end + 1).unwrap_or(u16::MAX),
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

    fn accumulate_internal_insertions(
        &self,
        insertions: &[IndelRunSpan],
        scan: &mut MutatedSitesScan,
    ) {
        for &span in insertions {
            let penalty = score_internal_insertion(
                &self.col_indel_profile,
                &self.col_residue_masks,
                self.sampled_rows,
                self.effective_neff,
                span,
            );
            scan.delta_e_indep += penalty;
            scan.total_mutated_positions = scan
                .total_mutated_positions
                .saturating_add(span.inserted_len);

            let candidate = ProjectedIndelDefect {
                kind: IndelDefectKind::Insertion {
                    after_col_1based: u16::try_from(span.left_col + 1).unwrap_or(u16::MAX),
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

    fn compute_epistatic_sum_and_worst_defect(
        &self,
        sites: &[ProjectedMutatedSite],
    ) -> (
        f32,
        Option<(ProjectedMutatedSite, ProjectedMutatedSite, f32)>,
    ) {
        if sites.len() < 2 || self.sampled_rows == 0 {
            return (0.0, None);
        }
        let mut delta_e_epistatic = 0.0f32;
        let mut worst_pair: Option<(ProjectedMutatedSite, ProjectedMutatedSite, f32)> = None;

        for (a_idx, &site_a) in sites.iter().enumerate() {
            for &site_b in sites.iter().skip(a_idx + 1) {
                let pair_epistatic = self.pairwise_site_epistasis(
                    site_a.col_idx,
                    site_a.wt_aa,
                    site_a.mut_aa,
                    site_b.col_idx,
                    site_b.wt_aa,
                    site_b.mut_aa,
                );
                delta_e_epistatic += pair_epistatic;
                let combined_pair_score =
                    site_a.indep_delta_e + site_b.indep_delta_e + pair_epistatic;
                if pair_epistatic < -0.05
                    && worst_pair.is_none_or(|(_, _, w)| combined_pair_score < w)
                {
                    worst_pair = Some((site_a, site_b, combined_pair_score));
                }
            }
        }

        (delta_e_epistatic, worst_pair)
    }

    /// Computes the gated/APC-corrected pairwise epistatic coupling $J_{ab}$ between `(col_a, wt_a -> mut_a)`
    /// and `(col_b, wt_b -> mut_b)` (`INV-EPISTASIS-1024-CONTACT-APC-1`, `INV-EPISTASIS-NEFF64-GATE-1`).
    ///
    /// Returns `0.0` identically whenever `effective_neff < 64.0` (Hopf et al. 2017 depth gate),
    /// any residue is non-canonical, or `(col_a, col_b)` is not coupled under the active gating CSR.
    #[inline]
    #[must_use]
    pub fn pairwise_site_epistasis(
        &self,
        col_a: usize,
        wt_a: Residue,
        mut_a: Residue,
        col_b: usize,
        wt_b: Residue,
        mut_b: Residue,
    ) -> f32 {
        if self.sampled_rows == 0
            || !self.effective_neff.is_finite()
            || self.effective_neff < MIN_EPISTASIS_PAIRWISE_NEFF
            || wt_a.as_usize() >= 20
            || mut_a.as_usize() >= 20
            || wt_b.as_usize() >= 20
            || mut_b.as_usize() >= 20
            || col_a >= self.col_residue_masks.len()
            || col_b >= self.col_residue_masks.len()
            || !self.are_columns_coupled_3d(col_a, col_b)
        {
            return 0.0;
        }
        let masks_a = &self.col_residue_masks[col_a];
        let masks_b = &self.col_residue_masks[col_b];
        let non_gap_a = masks_a[NON_GAP_BITMASK_SLOT];
        let non_gap_b = masks_b[NON_GAP_BITMASK_SLOT];
        let n_ij = non_gap_a.and_popcnt(non_gap_b);
        if n_ij == 0 {
            return 0.0;
        }

        let mut_mask_a = masks_a[mut_a.as_usize()];
        let mut_mask_b = masks_b[mut_b.as_usize()];
        let wt_mask_a = masks_a[wt_a.as_usize()];
        let wt_mask_b = masks_b[wt_b.as_usize()];

        let c_mut_a = mut_mask_a.and_popcnt(non_gap_b);
        let c_mut_b = mut_mask_b.and_popcnt(non_gap_a);
        let c_mut_ab = mut_mask_a.and_popcnt(mut_mask_b);

        let c_wt_a = wt_mask_a.and_popcnt(non_gap_b);
        let c_wt_b = wt_mask_b.and_popcnt(non_gap_a);
        let c_wt_ab = wt_mask_a.and_popcnt(wt_mask_b);

        let mut_log2 = pairwise_epistatic_log2_bits(c_mut_ab, c_mut_a, c_mut_b, n_ij);
        let wt_log2 = pairwise_epistatic_log2_bits(c_wt_ab, c_wt_a, c_wt_b, n_ij);
        let wt_baseline = if mut_log2 > 0.0 {
            let c_cross_ab = mut_mask_a.and_popcnt(wt_mask_b);
            let c_cross_ba = wt_mask_a.and_popcnt(mut_mask_b);
            let cross_log2 = f32::midpoint(
                pairwise_epistatic_log2_bits(c_cross_ab, c_mut_a, c_wt_b, n_ij),
                pairwise_epistatic_log2_bits(c_cross_ba, c_wt_a, c_mut_b, n_ij),
            );
            wt_log2.min(cross_log2.max(0.0))
        } else {
            wt_log2
        };
        let raw_diff = (mut_log2 - wt_baseline).clamp(-2.5, 2.5);
        let corrected_diff = match self.gating_mode {
            EpistasisGatingMode::Contact3dGated => raw_diff,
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
                let nmi_gate = (1.0 - (apc_bg / 20.0_f32.log2())).clamp(0.05, 1.0);
                raw_diff * nmi_gate
            }
        };
        0.25 * corrected_diff
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Validated span width <= MAX_DMS_WINDOW_COLS (64) guarantees bit_offset < 64 fits in u8"
    )]
    fn prepare_dms_window_context(
        &self,
        base_residues: Option<&[Residue]>,
        span_start_1idx: u16,
        span_end_1idx: u16,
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
        if span_start_1idx == 0
            || span_end_1idx < span_start_1idx
            || usize::from(span_end_1idx) > frame_len
        {
            anyhow::bail!(
                "Invalid scan_mutagenesis_span [{span_start_1idx}, {span_end_1idx}]: must satisfy 1 <= start <= end <= {frame_len} ({frame_label} frame)"
            );
        }
        let span_width = span_end_1idx - span_start_1idx + 1;
        if span_width > MAX_DMS_WINDOW_COLS {
            anyhow::bail!(
                "scan_mutagenesis_span width {span_width} exceeds maximum allowed ({MAX_DMS_WINDOW_COLS} positions)"
            );
        }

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

        let mut targets = Vec::with_capacity(usize::from(span_width));
        for pos1_raw in span_start_1idx..=span_end_1idx {
            let Some(pos1) = ConstructPos1::new(pos1_raw) else {
                continue;
            };
            let pos0 = pos1.to_0based();
            if let Some(cent_col0) = proj.project_0based(pos0)
                && let Some(&ref_aa) = construct_residues.get(pos0.as_usize())
            {
                targets.push(DmsWindowTargetSite {
                    col_idx: cent_col0.as_usize(),
                    col_1based: cent_col0.to_1based(),
                    construct_pos: Some(pos1),
                    ref_aa,
                    bit_offset: (pos1_raw - span_start_1idx) as u8,
                });
            }
        }

        let centroid_span = if let (Some(min_c), Some(max_c)) = (
            targets.iter().map(|t| t.col_1based).min(),
            targets.iter().map(|t| t.col_1based).max(),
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
            base_at_col,
            col_to_construct_pos1,
        })
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "span_width <= MAX_DMS_WINDOW_COLS (64) fits in u8"
    )]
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
                col_idx,
                col_1based: col_pos1,
                construct_pos: None,
                ref_aa: self.centroid_residues[col_idx],
                bit_offset: (col_1 - span_start_1idx) as u8,
            });
        }
        Ok(PreparedDmsWindowContext {
            target: DmsWindowTarget::Centroid {
                span: centroid_span,
            },
            centroid_span: Some(centroid_span),
            targets,
            base_at_col,
            col_to_construct_pos1,
        })
    }

    fn compute_window_lock_mask(&self, targets: &[DmsWindowTargetSite]) -> (u64, u16) {
        let mut mask = 0u64;
        let mut locked = 0u16;
        for target in targets {
            if self
                .ultraconserved_flags
                .get(target.col_idx)
                .copied()
                .unwrap_or(false)
            {
                if target.bit_offset < 64 {
                    mask |= 1u64 << u32::from(target.bit_offset);
                }
                locked = locked.saturating_add(1);
            }
        }
        (mask, locked)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Evaluated single mutants <= 1216 fit in u32"
    )]
    fn sweep_window_single_mutants(
        &self,
        ctx: &PreparedDmsWindowContext,
    ) -> (Vec<DmsSingleMutantEntry>, u32) {
        if ctx.targets.is_empty() {
            return (Vec::new(), 0);
        }
        let mut existing_sites: Vec<ProjectedMutatedSite> = self
            .centroid_residues
            .iter()
            .zip(ctx.base_at_col.iter())
            .enumerate()
            .filter_map(|(c, (&wt, maybe_cur))| {
                let cur = (*maybe_cur)?;
                (wt != cur).then(|| ProjectedMutatedSite {
                    col_idx: c,
                    wt_aa: wt,
                    mut_aa: cur,
                    indep_delta_e: self.dms_delta_e[c][cur.as_usize().min(19)],
                })
            })
            .collect();
        rank_and_cap_mutated_sites(&mut existing_sites);

        let mut singles = Vec::with_capacity(ctx.targets.len() * 19);
        for target in &ctx.targets {
            let col_idx = target.col_idx;
            let ref_aa = target.ref_aa;
            let wt_aa = self.centroid_residues[col_idx];
            let ref_delta = self.dms_delta_e[col_idx][ref_aa.as_usize().min(19)];
            let ultraconserved = self
                .ultraconserved_flags
                .get(col_idx)
                .copied()
                .unwrap_or(false);
            let col_1idx = target.col_1based;
            let display_pos = target
                .construct_pos
                .map_or(col_1idx.get(), ConstructPos1::get);
            let ref_char = ref_aa.to_char();

            for &cand_aa in &Residue::ALL[..20] {
                if cand_aa == ref_aa {
                    continue;
                }
                let cand_delta = self.dms_delta_e[col_idx][cand_aa.as_usize()];
                let delta_log_odds = cand_delta - ref_delta;
                let mut epistatic_penalty = 0.0f32;
                for other in &existing_sites {
                    if other.col_idx != col_idx {
                        epistatic_penalty += self.pairwise_site_epistasis(
                            col_idx,
                            wt_aa,
                            cand_aa,
                            other.col_idx,
                            other.wt_aa,
                            other.mut_aa,
                        );
                    }
                }
                let composite_score = delta_log_odds + epistatic_penalty;
                let mut_char = cand_aa.to_char();
                singles.push(DmsSingleMutantEntry {
                    rank: 0,
                    centroid_col: col_1idx,
                    construct_pos: target.construct_pos,
                    wt_aa: ref_char,
                    mut_aa: mut_char,
                    mutation_code: format!("{ref_char}{display_pos}{mut_char}"),
                    composite_score,
                    delta_log_odds,
                    epistatic_penalty,
                    ultraconserved,
                });
            }
        }
        let evaluated = singles.len() as u32;
        (singles, evaluated)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Window column indices <= 65535 fit in u16"
    )]
    fn sweep_window_double_mutants(
        &self,
        ctx: &PreparedDmsWindowContext,
    ) -> (Vec<DmsDoubleMutantEntry>, u32) {
        if self.sampled_rows == 0 || ctx.targets.is_empty() {
            return (Vec::new(), 0);
        }

        let candidate_pairs = self.select_window_coupled_column_pairs(ctx);
        let mut doubles = Vec::new();
        let mut evaluated_double_mutants = 0u32;

        for (col_a, col_b, mi_apc_bits) in candidate_pairs {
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
            let base_delta_a = self.dms_delta_e[col_a][ref_a.as_usize().min(19)];
            let base_delta_b = self.dms_delta_e[col_b][ref_b.as_usize().min(19)];
            let (Some(col_a_1idx), Some(col_b_1idx)) = (
                CentroidCol1::new((col_a + 1) as u16),
                CentroidCol1::new((col_b + 1) as u16),
            ) else {
                continue;
            };
            let disp_a = pos_a_construct.map_or(col_a_1idx.get(), ConstructPos1::get);
            let disp_b = pos_b_construct.map_or(col_b_1idx.get(), ConstructPos1::get);
            let wt_char_a = ref_a.to_char();
            let wt_char_b = ref_b.to_char();

            let masks_a = &self.col_residue_masks[col_a];
            let masks_b = &self.col_residue_masks[col_b];
            let non_gap_a = masks_a[NON_GAP_BITMASK_SLOT];
            let non_gap_b = masks_b[NON_GAP_BITMASK_SLOT];
            let n_ij = non_gap_a.and_popcnt(non_gap_b);
            if n_ij == 0 {
                continue;
            }

            for &mut_a in &Residue::ALL[..20] {
                if mut_a == ref_a {
                    continue;
                }
                let mut_mask_a = masks_a[mut_a.as_usize()];
                if mut_mask_a.and_popcnt(non_gap_b) == 0 {
                    continue;
                }
                let delta_a = self.dms_delta_e[col_a][mut_a.as_usize()] - base_delta_a;

                for &mut_b in &Residue::ALL[..20] {
                    if mut_b == ref_b {
                        continue;
                    }
                    evaluated_double_mutants = evaluated_double_mutants.saturating_add(1);
                    let mut_mask_b = masks_b[mut_b.as_usize()];
                    if mut_mask_a.and_popcnt(mut_mask_b) == 0 {
                        continue;
                    }
                    let epistatic_synergy =
                        self.pairwise_site_epistasis(col_a, ref_a, mut_a, col_b, ref_b, mut_b);
                    if epistatic_synergy <= 0.0 {
                        continue;
                    }
                    let delta_b = self.dms_delta_e[col_b][mut_b.as_usize()] - base_delta_b;
                    let delta_log_odds = delta_a + delta_b;
                    let composite_score = delta_log_odds + epistatic_synergy;
                    let mut_char_a = mut_a.to_char();
                    let mut_char_b = mut_b.to_char();

                    doubles.push(DmsDoubleMutantEntry {
                        rank: 0,
                        centroid_col_i: col_a_1idx,
                        construct_pos_i: pos_a_construct,
                        wt_i: wt_char_a,
                        mut_i: mut_char_a,
                        centroid_col_j: col_b_1idx,
                        construct_pos_j: pos_b_construct,
                        wt_j: wt_char_b,
                        mut_j: mut_char_b,
                        mutation_code: format!(
                            "{wt_char_a}{disp_a}{mut_char_a}+{wt_char_b}{disp_b}{mut_char_b}"
                        ),
                        composite_score,
                        delta_log_odds,
                        epistatic_synergy,
                        mutual_info_apc_bits: mi_apc_bits,
                    });
                }
            }
        }

        (doubles, evaluated_double_mutants)
    }

    fn select_window_coupled_column_pairs(
        &self,
        ctx: &PreparedDmsWindowContext,
    ) -> Vec<(usize, usize, f32)> {
        let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
        for c in &self.epistasis_report.top_couplings {
            let ci = c.col_i.as_usize();
            let cj = c.col_j.as_usize();
            let (lo, hi) = if ci <= cj { (ci, cj) } else { (cj, ci) };
            let in_window = ctx
                .targets
                .iter()
                .any(|t| t.col_idx == lo || t.col_idx == hi);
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

        let polymorphic_cols: Vec<usize> = ctx
            .targets
            .iter()
            .map(|t| t.col_idx)
            .filter(|&col_idx| {
                self.col_residue_masks.get(col_idx).is_some_and(|masks| {
                    masks[..20].iter().filter(|m| !m.is_empty()).take(2).count() >= 2
                })
            })
            .collect();

        for (i, &a) in polymorphic_cols.iter().enumerate() {
            for &b in polymorphic_cols.iter().skip(i + 1) {
                if pairs.len() >= 24 {
                    return pairs;
                }
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                if self.are_columns_coupled_3d(lo, hi)
                    && !pairs.iter().any(|&(x, y, _)| x == lo && y == hi)
                {
                    pairs.push((lo, hi, 0.0));
                }
            }
        }
        pairs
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

/// Hoisted per-assay WT alignment and background pairwise-epistasis lookup table enabling
/// $O(d^2)$ ($O(1)$ for single mutants) scoring of DMS variants relative to WT with exact
/// algebraic equivalence to `evaluate_construct_residues(variant) - evaluate_construct_residues(wt)`.
#[derive(Clone, Debug)]
pub struct HoistedWtEpistasisContext {
    wt_at_col: Vec<Option<Residue>>,
    wt_insertions: Vec<IndelRunSpan>,
    construct_to_col: Vec<Option<usize>>,
    wt_summary: ConstructFitnessSummary,
    wt_differing_count: usize,
    bg_epistasis: Option<Vec<[f32; 20]>>,
}

impl HoistedWtEpistasisContext {
    fn empty(wt_len: usize, c_len: usize) -> Self {
        Self {
            wt_at_col: vec![None; c_len],
            wt_insertions: Vec::new(),
            construct_to_col: vec![None; wt_len],
            wt_summary: ConstructFitnessSummary::default(),
            wt_differing_count: 0,
            bg_epistasis: None,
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

    /// Evaluates `muts` (`(wt_pos_0based, mut_aa)`) relative to the hoisted WT construct in $O(d^2)$
    /// (`O(1)` for single mutants) whenever total differing sites remain within `MAX_CONSTRUCT_MUTATED_SITES`,
    /// falling back transparently to `evaluate_preprojected_construct` when the 512-site cap is active.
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
        let can_use_hoisted = self.bg_epistasis.is_some()
            && self.wt_differing_count.saturating_add(mapped.len()) <= MAX_CONSTRUCT_MUTATED_SITES;
        if let Some(bg) = self.bg_epistasis.as_deref().filter(|_| can_use_hoisted) {
            let (delta_e_indep, delta_e_epistatic) =
                Self::evaluate_hoisted_delta_pairs(table, bg, &mapped);
            return WtDeltaFitness {
                delta_e_indep,
                delta_e_epistatic,
                delta_e_total: delta_e_indep + delta_e_epistatic,
                mapped_mutations,
            };
        }

        let mut variant_cols = self.wt_at_col.clone();
        for &(col_idx, _, mut_aa) in &mapped {
            if let Some(slot) = variant_cols.get_mut(col_idx) {
                *slot = Some(mut_aa);
            }
        }
        let var_summary = table
            .evaluate_preprojected_construct_with_insertions(&variant_cols, &self.wt_insertions);
        let delta_e_indep = var_summary.delta_e_indep - self.wt_summary.delta_e_indep;
        let delta_e_epistatic = var_summary.delta_e_epistatic - self.wt_summary.delta_e_epistatic;
        WtDeltaFitness {
            delta_e_indep,
            delta_e_epistatic,
            delta_e_total: delta_e_indep + delta_e_epistatic,
            mapped_mutations,
        }
    }

    fn evaluate_hoisted_delta_pairs(
        table: &HoistedClusterEpistasisTable,
        bg: &[[f32; 20]],
        mapped: &[(usize, Residue, Residue)],
    ) -> (f32, f32) {
        let mut delta_e_indep = 0.0f32;
        let mut delta_e_epistatic = 0.0f32;

        let site_indep = |col: usize, aa: Residue| -> f32 {
            let centroid_aa = table.centroid_residues[col];
            if aa == centroid_aa {
                0.0
            } else {
                table.dms_delta_e[col][aa.as_usize().min(19)]
            }
        };
        let site_bg = |col: usize, aa: Residue| -> f32 {
            let centroid_aa = table.centroid_residues[col];
            if aa == centroid_aa {
                0.0
            } else {
                bg[col][aa.as_usize().min(19)]
            }
        };
        let site_pair = |col_a: usize, aa_a: Residue, col_b: usize, aa_b: Residue| -> f32 {
            let cent_a = table.centroid_residues[col_a];
            let cent_b = table.centroid_residues[col_b];
            if aa_a == cent_a || aa_b == cent_b {
                0.0
            } else {
                table.pairwise_site_epistasis(col_a, cent_a, aa_a, col_b, cent_b, aa_b)
            }
        };

        for &(col_u, wt_u, mut_u) in mapped {
            delta_e_indep += site_indep(col_u, mut_u) - site_indep(col_u, wt_u);
            delta_e_epistatic += site_bg(col_u, mut_u) - site_bg(col_u, wt_u);
        }
        for (idx_a, &(col_u, wt_u, mut_u)) in mapped.iter().enumerate() {
            for &(col_v, wt_v, mut_v) in mapped.iter().skip(idx_a + 1) {
                delta_e_epistatic += site_pair(col_u, mut_u, col_v, mut_v)
                    - site_pair(col_u, mut_u, col_v, wt_v)
                    - site_pair(col_u, wt_u, col_v, mut_v)
                    + site_pair(col_u, wt_u, col_v, wt_v);
            }
        }
        (delta_e_indep, delta_e_epistatic)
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

/// Strips a detected synthetic terminal engineering cassette (e.g., `His6-TEV` or `C-term Strep-II`)
/// from a batch candidate prior to centroid projection (`INV-D2-GLOCAL-HMM-AND-CORE-DEL-7`) **only**
/// when the stripped overhang is non-homologous (`< 60%` exact identity) to the centroid's own
/// corresponding terminus, preventing asymmetry on native terminal motifs such as α-synuclein
/// `EPEA` or native poly-His tracts.
fn strip_non_homologous_terminal_cassette<'a>(
    residues: &'a [Residue],
    centroid: &[Residue],
) -> &'a [Residue] {
    const MIN_CORE_AFTER_STRIP: usize = 15;
    if residues.len() <= MIN_CORE_AFTER_STRIP || centroid.is_empty() {
        return residues;
    }
    let cassette = crate::biophysics::scan_terminal_engineering_cassettes(residues, None);
    let mut s0 = cassette.n_synthetic_end.min(residues.len());
    let mut e0 = cassette.c_synthetic_start.min(residues.len()).max(s0);
    if s0 == 0 && e0 == residues.len() {
        return residues;
    }
    if s0 > 0 && prefix_matches_terminus(&residues[..s0], centroid, true) {
        s0 = 0;
    }
    if e0 < residues.len() && prefix_matches_terminus(&residues[e0..], centroid, false) {
        e0 = residues.len();
    }
    if e0.saturating_sub(s0) >= MIN_CORE_AFTER_STRIP && (s0 > 0 || e0 < residues.len()) {
        &residues[s0..e0]
    } else {
        residues
    }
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
                masks[c][res.as_usize()].set(r);
                masks[c][NON_GAP_BITMASK_SLOT].set(r);
            }
        }
        let mut dms = vec![[-6.0f32; 20]; m];
        for (c, &res) in centroid.iter().enumerate() {
            dms[c][res.as_usize()] = 0.0;
        }
        let uc = vec![true; m];
        let dom = centroid.to_vec();
        let report = ColumnEpistasisReport {
            cluster_id: ClusterId::new(1).expect("cid"),
            evaluated_seqs: 64,
            active_columns: u16::try_from(m).expect("m fits u16"),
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
            .expect("batch evaluation");
        assert_eq!(ranked.len(), 3);
        let bare_e = ranked
            .iter()
            .find(|r| r.construct_label == "wt_bare")
            .expect("wt_bare")
            .composite_score;
        let tagged_e = ranked
            .iter()
            .find(|r| r.construct_label == "his6_tev_wt")
            .expect("his6_tev_wt")
            .composite_score;
        let mut_e = ranked
            .iter()
            .find(|r| r.construct_label == "single_mutant")
            .expect("single_mutant")
            .composite_score;
        assert!(
            (bare_e - tagged_e).abs() < 1.0e-3,
            "Tagged WT ({tagged_e}) must score identically to bare WT ({bare_e})"
        );
        assert!(
            tagged_e > mut_e + 1.0,
            "Tagged WT ({tagged_e}) must strictly outrank deleterious mutant ({mut_e})"
        );

        // Guarded stripping must NOT strip a real homologous His-rich N-terminus matching centroid
        let mut homol_his = tag;
        homol_his.extend_from_slice(&wt[..60]);
        let stripped_homol = strip_non_homologous_terminal_cassette(&homol_his, &homol_his);
        assert_eq!(
            stripped_homol.len(),
            homol_his.len(),
            "Homologous terminal motif matching centroid >= 60% must NOT be stripped"
        );
    }
}
