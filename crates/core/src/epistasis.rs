//! Pure-Rust Zero-Shot Epistatic DMS, 3D Contact-Gated & APC-Corrected Co-Evolution,
//! and `PVEP` Binary Wire Codec (`pvault_core::epistasis`).
//!
//! Enforces:
//! - `INV-EPISTASIS-1024-CONTACT-APC-1`: 1,024-row (`[u64; 16]`) bitmasks with 3D $C_\alpha - C_\alpha \le 12.0\text{ \AA}$
//!   contact gating (`EpistasisGatingMode::Contact3dGated`) or column-pair APC background subtraction
//!   (`EpistasisGatingMode::ApcBackgroundCorrected`).
//! - `INV-MUTATED-SITES-RANKED-512`: Evaluates up to `512` mutated positions per construct, ranking by
//!   descending $|\Delta E_{\text{indep}}|$ when $> 512$.
//! - `INV-WIRE-PVEP-SPARSE-1`: Naturally aligned descending-alignment binary wire format (`PVEP`, version `1`).

use crate::types::{
    CentroidCol, CentroidCol0, CentroidCol1, CentroidColSpan1, ClusterId, Construct, ConstructPos1,
    ConstructSpan1, FrameProjection, Residue,
};
use serde::{Deserialize, Serialize};

/// Binary wire magic for [`HoistedClusterEpistasisTable`] (`"PVEP"`, `INV-WIRE-PVEP-SPARSE-1`).
pub const WIRE_MAGIC_EPISTASIS: [u8; 4] = *b"PVEP";

/// Binary wire format version (`1`) for `PVEP` payloads (`INV-WIRE-PVEP-SPARSE-1`).
pub const WIRE_VERSION_EPISTASIS: u8 = 1;

/// Fixed byte length of the `PVEP` binary wire header (`40 bytes`, naturally 8-byte aligned).
pub const PVEP_HEADER_BYTES: usize = 40;

/// Maximum number of cluster member rows sampled into a [`HoistedClusterEpistasisTable`] (`INV-EPISTASIS-1024-CONTACT-APC-1`).
pub const MAX_EPISTASIS_SAMPLED_ROWS: usize = 1024;

/// Number of `u64` words per [`SampledRowBitmask`] (`1024 / 64 = 16`).
pub const SAMPLED_ROW_BITMASK_WORDS: usize = MAX_EPISTASIS_SAMPLED_ROWS / 64;

/// Non-gap column bitmask slot index inside `[SampledRowBitmask; 21]` (`0..20` = canonical amino acids).
pub const NON_GAP_BITMASK_SLOT: usize = 20;

/// Maximum number of mutated positions evaluated for pairwise epistasis in a single construct (`INV-MUTATED-SITES-RANKED-512`).
pub const MAX_CONSTRUCT_MUTATED_SITES: usize = 512;

/// Default 3D $C_\alpha - C_\alpha$ spatial contact cutoff in Ångströms for [`EpistasisGatingMode::Contact3dGated`].
pub const DEFAULT_EPISTASIS_CONTACT_CUTOFF_A: f32 = 12.0;

/// Minimum sequence separation $|i - j| \ge 3$ for 3D contact-gated epistasis.
pub const MIN_EPISTASIS_SEQ_SEP: usize = 3;

/// Maximum number of candidate construct sequences evaluated in a single hoisted batch call (`RM-43`).
pub const MAX_CONSTRUCT_BATCH_SIZE: usize = 128;

/// Maximum candidate construct amino-acid length (`RM-43`, `INV-WAVE5-16CHAIN-16K-AUDIT-1`).
pub const MAX_CONSTRUCT_SEQ_LEN: usize = 16_384;

/// Maximum column span width $W = \text{col\_end} - \text{col\_start} + 1$ for windowed saturation mutagenesis (`RM-43`).
pub const MAX_DMS_WINDOW_COLS: u16 = 64;

/// Default inline top-$K$ cap for stabilizing single and double DMS mutants (`RM-43`).
pub const DEFAULT_DMS_TOP_K: usize = 16;

/// Smooth coverage damping pseudocount ($\kappa = 10.0$) applied to raw non-gap Mutual Information
/// $w_{ij} = N_{ij} / (N_{ij} + \kappa)$ prior to Dunn et al. (2008) Average Product Correction (`RM-51`).
pub const MI_COVERAGE_DAMPING_KAPPA: f64 = 10.0;

/// Symmetric Bayesian Dirichlet total pseudocount concentration ($\lambda = 1.0$) for
/// pairwise epistatic construct fitness scoring (`RM-52`).
pub const EPISTASIS_DIRICHLET_LAMBDA: f32 = 1.0;

/// Fixed 1,024-bit row bitmask over up to 1,024 sampled homolog sequences (`128 bytes`, `INV-EPISTASIS-1024-CONTACT-APC-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SampledRowBitmask(pub [u64; SAMPLED_ROW_BITMASK_WORDS]);

impl SampledRowBitmask {
    #[inline]
    pub fn set(&mut self, row_idx: usize) {
        let word = row_idx >> 6;
        let bit = row_idx & 63;
        if let Some(slot) = self.0.get_mut(word) {
            *slot |= 1u64 << bit;
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        let w = &self.0;
        (w[0]
            | w[1]
            | w[2]
            | w[3]
            | w[4]
            | w[5]
            | w[6]
            | w[7]
            | w[8]
            | w[9]
            | w[10]
            | w[11]
            | w[12]
            | w[13]
            | w[14]
            | w[15])
            == 0
    }

    #[inline]
    #[must_use]
    pub const fn popcnt(self) -> u32 {
        self.and_popcnt(self)
    }

    #[inline]
    #[must_use]
    pub const fn and_popcnt(self, other: Self) -> u32 {
        let a = &self.0;
        let b = &other.0;
        (a[0] & b[0]).count_ones()
            + (a[1] & b[1]).count_ones()
            + (a[2] & b[2]).count_ones()
            + (a[3] & b[3]).count_ones()
            + (a[4] & b[4]).count_ones()
            + (a[5] & b[5]).count_ones()
            + (a[6] & b[6]).count_ones()
            + (a[7] & b[7]).count_ones()
            + (a[8] & b[8]).count_ones()
            + (a[9] & b[9]).count_ones()
            + (a[10] & b[10]).count_ones()
            + (a[11] & b[11]).count_ones()
            + (a[12] & b[12]).count_ones()
            + (a[13] & b[13]).count_ones()
            + (a[14] & b[14]).count_ones()
            + (a[15] & b[15]).count_ones()
    }
}

/// Pairwise epistasis noise-suppression mode (`1 byte`, non-zero niche, `INV-EPISTASIS-1024-CONTACT-APC-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpistasisGatingMode {
    /// 3D structure available: pairwise $J_{ij}$ restricted to spatial contacts ($d(C_{\alpha,i}, C_{\alpha,j}) \le 12.0\text{ \AA}$, $|i - j| \ge 3$).
    Contact3dGated = 1,
    /// Sequence-only fallback: pairwise $J_{ij}$ background-subtracted via column-pair APC marginals.
    ApcBackgroundCorrected = 2,
}

const _: () = assert!(core::mem::size_of::<Option<EpistasisGatingMode>>() == 1);

impl EpistasisGatingMode {
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Contact3dGated),
            2 => Some(Self::ApcBackgroundCorrected),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Contact3dGated => "contact_3d_gated",
            Self::ApcBackgroundCorrected => "apc_background_corrected",
        }
    }
}

/// Compact CSR adjacency list of 3D-contacting centroid columns ($C_\alpha - C_\alpha \le \text{cutoff}$, $|i - j| \ge 3$).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HoistedColumn3dContacts {
    /// CSR row offsets of length `centroid_len + 1`.
    pub offsets: Vec<u32>,
    /// Sorted neighbor column indices `0..centroid_len`.
    pub neighbors: Vec<u16>,
    /// $C_\alpha - C_\alpha$ cutoff in Ångströms (default `12.0`).
    pub cutoff_angstroms: f32,
}

impl HoistedColumn3dContacts {
    /// Builds a symmetric 3D contact CSR from per-column `(x, y, z)` $C_\alpha$ coordinates (`None` for unmodeled columns).
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_len is clamped to <= u16::MAX (65535), so column indices fit in u16 and total directed edges <= c_len^2 / 2 < u32::MAX"
    )]
    pub fn from_ca_coords(ca_coords: &[Option<[f32; 3]>], cutoff_angstroms: f32) -> Self {
        let c_len = ca_coords.len().min(usize::from(u16::MAX));
        let coords = &ca_coords[..c_len];
        let cutoff_sq = cutoff_angstroms * cutoff_angstroms;
        let mut degrees = vec![0u32; c_len];
        let mut edges: Vec<(u16, u16)> = Vec::new();
        for (i, maybe_ci) in coords.iter().enumerate() {
            let Some(ci) = *maybe_ci else {
                continue;
            };
            for (j, maybe_cj) in coords.iter().enumerate().skip(i + MIN_EPISTASIS_SEQ_SEP) {
                let Some(cj) = *maybe_cj else {
                    continue;
                };
                let dx = ci[0] - cj[0];
                let dy = ci[1] - cj[1];
                let dz = ci[2] - cj[2];
                let d2 = dx.mul_add(dx, dy.mul_add(dy, dz * dz));
                if d2 <= cutoff_sq {
                    edges.push((i as u16, j as u16));
                    degrees[i] += 1;
                    degrees[j] += 1;
                }
            }
        }
        let mut offsets = Vec::with_capacity(c_len + 1);
        let mut running = 0u32;
        offsets.push(0);
        for deg in &mut degrees {
            let start = running;
            running += *deg;
            *deg = start;
            offsets.push(running);
        }
        let mut neighbors = vec![0u16; running as usize];
        for &(i, j) in &edges {
            let pos_i = degrees[usize::from(i)] as usize;
            degrees[usize::from(i)] += 1;
            neighbors[pos_i] = j;

            let pos_j = degrees[usize::from(j)] as usize;
            degrees[usize::from(j)] += 1;
            neighbors[pos_j] = i;
        }
        Self {
            offsets,
            neighbors,
            cutoff_angstroms,
        }
    }

    #[inline]
    #[must_use]
    pub fn are_contacting(&self, col_a: usize, col_b: usize) -> bool {
        if col_a.abs_diff(col_b) < MIN_EPISTASIS_SEQ_SEP {
            return false;
        }
        let Some(&start) = self.offsets.get(col_a) else {
            return false;
        };
        let Some(&end) = self.offsets.get(col_a + 1) else {
            return false;
        };
        let (s, e) = (start as usize, end as usize);
        if s >= e || e > self.neighbors.len() {
            return false;
        }
        let Ok(target) = u16::try_from(col_b) else {
            return false;
        };
        self.neighbors[s..e].binary_search(&target).is_ok()
    }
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

/// Cohesive zero-shot epistatic construct fitness summary (`16 bytes`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConstructFitnessSummary {
    pub mutated_positions: u16,
    pub delta_e_indep: f32,
    pub delta_e_epistatic: f32,
    pub delta_e_total: f32,
    pub effect_class: MutationalEffectClass,
}

impl Default for ConstructFitnessSummary {
    fn default() -> Self {
        Self {
            mutated_positions: 0,
            delta_e_indep: 0.0,
            delta_e_epistatic: 0.0,
            delta_e_total: 0.0,
            effect_class: MutationalEffectClass::NearlyNeutral,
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

/// Cache-resident hoisted cluster epistasis and conservation lookup table
/// (`INV-HOIST-TABLE-CACHE-1` / `INV-EPISTASIS-1024-CONTACT-APC-1`).
///
/// Pre-transposes up to `1,024` sampled MSA rows into a flat `L × 21` array of [`SampledRowBitmask`]
/// (`2,688 B` per column = `806.4 KiB` for `L = 300`, fitting inside L2 cache) alongside the
/// per-column Dirichlet log-odds profile (`dms_delta_e`), `RM-19` ultraconserved column flags,
/// optional 3D $C_\alpha - C_\alpha \le 12.0\text{ \AA}$ contact CSR, and APC background marginals.
#[derive(Clone, Debug, PartialEq)]
pub struct HoistedClusterEpistasisTable {
    pub cluster_id: ClusterId,
    pub centroid_residues: Vec<Residue>,
    pub sampled_rows: u16,
    col_residue_masks: Vec<[SampledRowBitmask; 21]>,
    pub dms_delta_e: Vec<[f32; 20]>,
    pub ultraconserved_flags: Vec<bool>,
    pub dominant_residues: Vec<Residue>,
    pub epistasis_report: ColumnEpistasisReport,
    pub gating_mode: EpistasisGatingMode,
    pub contacts_3d: Option<HoistedColumn3dContacts>,
    pub col_apc_marginal: Vec<f32>,
    pub mean_apc_mi: f32,
}

#[derive(Copy, Clone, Debug)]
struct ProjectedMutatedSite {
    col_idx: usize,
    wt_aa: Residue,
    mut_aa: Residue,
    indep_delta_e: f32,
}

#[derive(Clone, Debug)]
struct MutatedSitesScan {
    sites: Vec<ProjectedMutatedSite>,
    total_mutated_positions: u16,
    delta_e_indep: f32,
    ultraconserved_violations: u16,
    worst_single: Option<ProjectedMutatedSite>,
}

#[derive(Copy, Clone, Debug)]
struct DmsWindowTargetSite {
    col_idx: usize,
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

impl HoistedClusterEpistasisTable {
    /// Constructs a new [`HoistedClusterEpistasisTable`] from precomputed columns, automatically computing
    /// APC marginals and defaulting to [`EpistasisGatingMode::ApcBackgroundCorrected`] until 3D contacts
    /// are attached via [`Self::with_contacts_3d`].
    #[must_use]
    pub fn new(
        centroid_residues: Vec<Residue>,
        sampled_rows: u16,
        col_residue_masks: Vec<[SampledRowBitmask; 21]>,
        dms_delta_e: Vec<[f32; 20]>,
        ultraconserved_flags: Vec<bool>,
        dominant_residues: Vec<Residue>,
        epistasis_report: ColumnEpistasisReport,
    ) -> Self {
        let cluster_id = epistasis_report.cluster_id;
        let (col_apc_marginal, mean_apc_mi) =
            compute_apc_marginals_from_bitmasks(&col_residue_masks);
        Self {
            cluster_id,
            centroid_residues,
            sampled_rows,
            col_residue_masks,
            dms_delta_e,
            ultraconserved_flags,
            dominant_residues,
            epistasis_report,
            gating_mode: EpistasisGatingMode::ApcBackgroundCorrected,
            contacts_3d: None,
            col_apc_marginal,
            mean_apc_mi,
        }
    }

    /// Attaches an optional 3D $C_\alpha - C_\alpha \le 12.0\text{ \AA}$ contact CSR, upgrading
    /// `gating_mode` to [`EpistasisGatingMode::Contact3dGated`] when contact edges are present.
    #[must_use]
    pub fn with_contacts_3d(mut self, contacts_3d: Option<HoistedColumn3dContacts>) -> Self {
        self.gating_mode = if contacts_3d
            .as_ref()
            .is_some_and(|c| !c.neighbors.is_empty())
        {
            EpistasisGatingMode::Contact3dGated
        } else {
            EpistasisGatingMode::ApcBackgroundCorrected
        };
        self.contacts_3d = contacts_3d;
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

    /// Returns `true` if `col_a` and `col_b` are spatially coupled under [`EpistasisGatingMode::Contact3dGated`],
    /// or `true` for all distinct pairs when [`EpistasisGatingMode::ApcBackgroundCorrected`] is active.
    #[inline]
    #[must_use]
    pub fn are_columns_coupled_3d(&self, col_a: usize, col_b: usize) -> bool {
        if col_a == col_b {
            return false;
        }
        match (&self.gating_mode, &self.contacts_3d) {
            (EpistasisGatingMode::Contact3dGated, Some(csr)) => csr.are_contacting(col_a, col_b),
            _ => true,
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

    /// Evaluates a single candidate construct against the hoisted table with zero `.pvpack` I/O.
    #[must_use]
    pub fn evaluate_construct_residues(
        &self,
        construct_residues: &[Residue],
    ) -> ConstructFitnessSummary {
        let c_len = self.centroid_residues.len();
        if c_len == 0 || construct_residues.is_empty() || self.dms_delta_e.len() != c_len {
            return ConstructFitnessSummary::default();
        }
        let scan = self.scan_construct_mutations(construct_residues);
        if scan.total_mutated_positions == 0 {
            return ConstructFitnessSummary::default();
        }
        let (delta_e_epistatic, _) = self.compute_epistatic_sum_and_worst_defect(&scan.sites);
        let delta_e_total = scan.delta_e_indep + delta_e_epistatic;
        ConstructFitnessSummary {
            mutated_positions: scan.total_mutated_positions,
            delta_e_indep: scan.delta_e_indep,
            delta_e_epistatic,
            delta_e_total,
            effect_class: MutationalEffectClass::from_delta_e(delta_e_total),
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
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Batch size <= 128 fits in u16"
    )]
    pub fn evaluate_construct_batch(
        &self,
        construct_seqs: &[String],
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

        let mut entries = Vec::with_capacity(construct_seqs.len());
        for (idx, raw_entry) in construct_seqs.iter().enumerate() {
            let (label, residues) = parse_labeled_construct_sequence(raw_entry, idx)?;
            let scan = self.scan_construct_mutations(&residues);
            let (delta_e_epistatic, worst_pair) =
                self.compute_epistatic_sum_and_worst_defect(&scan.sites);
            let composite_score = scan.delta_e_indep + delta_e_epistatic;
            let top_defect = format_top_defect(&scan.sites, scan.worst_single, worst_pair);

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

    fn scan_construct_mutations(&self, construct_residues: &[Residue]) -> MutatedSitesScan {
        let proj = FrameProjection::<Construct, CentroidCol>::build(
            construct_residues,
            &self.centroid_residues,
        );
        if proj.is_exact_sequence_identity() {
            return MutatedSitesScan {
                sites: Vec::new(),
                total_mutated_positions: 0,
                delta_e_indep: 0.0,
                ultraconserved_violations: 0,
                worst_single: None,
            };
        }
        if proj.is_one_to_one() {
            let mut sites = Vec::new();
            let mut total_mutated_positions = 0u16;
            let mut delta_e_indep = 0.0f32;
            let mut ultraconserved_violations = 0u16;
            let mut worst_single: Option<ProjectedMutatedSite> = None;

            for (col_idx, (&wt_aa, &mut_aa)) in self
                .centroid_residues
                .iter()
                .zip(construct_residues.iter())
                .enumerate()
            {
                if mut_aa != wt_aa {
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
                delta_e_indep,
                ultraconserved_violations,
                worst_single,
            }
        } else {
            let c_len = self.centroid_residues.len();
            let mut construct_at_col: Vec<Option<Residue>> = vec![None; c_len];
            for (c_idx, slot) in construct_at_col.iter_mut().enumerate() {
                *slot = proj
                    .project_back_raw_0based(c_idx)
                    .and_then(|c_pos| construct_residues.get(c_pos.as_usize()).copied());
            }
            self.collect_mutated_sites(&construct_at_col)
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Sampled row counts <= 1024 fit exactly in f32 mantissa"
    )]
    fn collect_mutated_sites(&self, construct_at_col: &[Option<Residue>]) -> MutatedSitesScan {
        let mut sites = Vec::new();
        let mut total_mutated_positions = 0u16;
        let mut delta_e_indep = 0.0f32;
        let mut ultraconserved_violations = 0u16;
        let mut worst_single: Option<ProjectedMutatedSite> = None;
        let first_aligned_col = construct_at_col.iter().position(Option::is_some);
        let last_aligned_col = construct_at_col.iter().rposition(Option::is_some);

        for (col_idx, (&wt_aa, maybe_mut)) in self
            .centroid_residues
            .iter()
            .zip(construct_at_col.iter())
            .enumerate()
        {
            if let Some(mut_aa) = *maybe_mut {
                if mut_aa != wt_aa {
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
            } else if first_aligned_col
                .zip(last_aligned_col)
                .is_some_and(|(first, last)| col_idx > first && col_idx < last)
            {
                total_mutated_positions = total_mutated_positions.saturating_add(1);
                let occ = if self.sampled_rows > 0 {
                    let non_gap = self
                        .col_residue_masks
                        .get(col_idx)
                        .map_or(0, |m| m[NON_GAP_BITMASK_SLOT].popcnt());
                    ((non_gap as f32) / f32::from(self.sampled_rows)).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let del_penalty = (((1.0 - occ) + 0.05) / (occ + 0.05)).log2();
                delta_e_indep += del_penalty;
                if self
                    .ultraconserved_flags
                    .get(col_idx)
                    .copied()
                    .unwrap_or(false)
                {
                    ultraconserved_violations = ultraconserved_violations.saturating_add(1);
                }
            }
        }

        rank_and_cap_mutated_sites(&mut sites);
        MutatedSitesScan {
            sites,
            total_mutated_positions,
            delta_e_indep,
            ultraconserved_violations,
            worst_single,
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
    /// and `(col_b, wt_b -> mut_b)` (`INV-EPISTASIS-1024-CONTACT-APC-1`).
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

        let mut_mask_a = masks_a[mut_a.as_usize().min(19)];
        let mut_mask_b = masks_b[mut_b.as_usize().min(19)];
        let wt_mask_a = masks_a[wt_a.as_usize().min(19)];
        let wt_mask_b = masks_b[wt_b.as_usize().min(19)];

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
                let ma = self.col_apc_marginal.get(col_a).copied().unwrap_or(0.0);
                let mb = self.col_apc_marginal.get(col_b).copied().unwrap_or(0.0);
                let apc_bg = if self.mean_apc_mi > 1e-6 {
                    (ma * mb) / self.mean_apc_mi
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

    /// Encodes this [`HoistedClusterEpistasisTable`] into the compact, descending-alignment `PVEP`
    /// binary wire format (`INV-WIRE-PVEP-SPARSE-1`).
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Cluster column count L <= 65535, nnz_masks <= L*21, and top_couplings fit in u16/u32"
    )]
    pub fn encode_wire_bytes(&self) -> Vec<u8> {
        let c_len = self.centroid_residues.len();
        let sampled_rows = self.sampled_rows.min(MAX_EPISTASIS_SAMPLED_ROWS as u16);
        let words_per_mask =
            (usize::from(sampled_rows).div_ceil(64)).min(SAMPLED_ROW_BITMASK_WORDS);
        let (sparse_cols, sparse_slots, sparse_words) =
            self.collect_sparse_bitmask_entries(c_len, words_per_mask);

        let nnz_masks = sparse_cols.len() as u32;
        let (contact_offsets, contact_neighbors, cutoff_angstroms) = match &self.contacts_3d {
            Some(csr) if csr.offsets.len() == c_len + 1 => (
                csr.offsets.as_slice(),
                csr.neighbors.as_slice(),
                csr.cutoff_angstroms,
            ),
            _ => (&[][..], &[][..], 0.0f32),
        };
        let n_contacts = contact_neighbors.len() as u32;
        let couplings = &self.epistasis_report.top_couplings;
        let n_couplings = couplings.len() as u16;

        let total_bytes = PVEP_HEADER_BYTES
            + sparse_words.len() * 8
            + c_len * 20 * 4
            + c_len * 4
            + (c_len + 1) * 4
            + usize::from(n_couplings) * 12
            + sparse_cols.len() * 2
            + contact_neighbors.len() * 2
            + usize::from(n_couplings) * 4
            + sparse_slots.len()
            + c_len * 3;

        let mut out = Vec::with_capacity(total_bytes);
        self.write_pvep_header(
            &mut out,
            sampled_rows,
            words_per_mask as u16,
            nnz_masks,
            n_contacts,
            cutoff_angstroms,
        );
        self.write_pvep_aligned_sections(
            &mut out,
            &sparse_words,
            &sparse_cols,
            &sparse_slots,
            contact_offsets,
            contact_neighbors,
        );
        out
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "col_idx < 65535 and slot < 21 fit in u16/u8"
    )]
    fn collect_sparse_bitmask_entries(
        &self,
        c_len: usize,
        words_per_mask: usize,
    ) -> (Vec<u16>, Vec<u8>, Vec<u64>) {
        let mut sparse_cols = Vec::new();
        let mut sparse_slots = Vec::new();
        let mut sparse_words = Vec::new();
        if words_per_mask > 0 {
            for (col_idx, masks) in self.col_residue_masks.iter().enumerate().take(c_len) {
                for (slot, mask) in masks.iter().enumerate() {
                    let active_slice = &mask.0[..words_per_mask];
                    if active_slice.iter().any(|&w| w != 0) {
                        sparse_cols.push(col_idx as u16);
                        sparse_slots.push(slot as u8);
                        sparse_words.extend_from_slice(active_slice);
                    }
                }
            }
        }
        (sparse_cols, sparse_slots, sparse_words)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_len <= 65535 and top_couplings.len() <= 65535 fit in u16"
    )]
    fn write_pvep_header(
        &self,
        out: &mut Vec<u8>,
        sampled_rows: u16,
        words_per_mask: u16,
        nnz_masks: u32,
        n_contacts: u32,
        cutoff_angstroms: f32,
    ) {
        let c_len = self.centroid_residues.len() as u16;
        let n_couplings = self.epistasis_report.top_couplings.len() as u16;
        out.extend_from_slice(&WIRE_MAGIC_EPISTASIS);
        out.push(WIRE_VERSION_EPISTASIS);
        out.push(self.gating_mode as u8);
        out.extend_from_slice(&sampled_rows.to_le_bytes());
        out.extend_from_slice(&self.cluster_id.get().to_le_bytes());
        out.extend_from_slice(&c_len.to_le_bytes());
        out.extend_from_slice(&words_per_mask.to_le_bytes());
        out.extend_from_slice(&nnz_masks.to_le_bytes());
        out.extend_from_slice(&n_contacts.to_le_bytes());
        out.extend_from_slice(&n_couplings.to_le_bytes());
        out.extend_from_slice(&self.epistasis_report.active_columns.to_le_bytes());
        out.extend_from_slice(&self.epistasis_report.evaluated_seqs.to_le_bytes());
        out.extend_from_slice(&self.mean_apc_mi.to_le_bytes());
        out.extend_from_slice(&cutoff_angstroms.to_le_bytes());
        debug_assert_eq!(out.len(), PVEP_HEADER_BYTES);
    }

    fn write_pvep_aligned_sections(
        &self,
        out: &mut Vec<u8>,
        sparse_words: &[u64],
        sparse_cols: &[u16],
        sparse_slots: &[u8],
        contact_offsets: &[u32],
        contact_neighbors: &[u16],
    ) {
        let c_len = self.centroid_residues.len();
        let couplings = &self.epistasis_report.top_couplings;

        for &w in sparse_words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for col in 0..c_len {
            let row = self.dms_delta_e.get(col).copied().unwrap_or([0.0; 20]);
            for v in row {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for col in 0..c_len {
            let m = self.col_apc_marginal.get(col).copied().unwrap_or(0.0);
            out.extend_from_slice(&m.to_le_bytes());
        }
        if contact_offsets.len() == c_len + 1 {
            for &off in contact_offsets {
                out.extend_from_slice(&off.to_le_bytes());
            }
        } else {
            for _ in 0..=c_len {
                out.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        for c in couplings {
            out.extend_from_slice(&c.raw_mi_bits.to_le_bytes());
            out.extend_from_slice(&c.mi_apc_bits.to_le_bytes());
            out.extend_from_slice(&c.distance_angstroms.unwrap_or(f32::NAN).to_le_bytes());
        }
        for &col_idx in sparse_cols {
            out.extend_from_slice(&col_idx.to_le_bytes());
        }
        for &nbr in contact_neighbors {
            out.extend_from_slice(&nbr.to_le_bytes());
        }
        for c in couplings {
            out.extend_from_slice(&c.col_i.get().to_le_bytes());
            out.extend_from_slice(&c.col_j.get().to_le_bytes());
        }
        out.extend_from_slice(sparse_slots);
        for &r in &self.centroid_residues {
            out.push(r.as_u8());
        }
        for col in 0..c_len {
            let dom = self
                .dominant_residues
                .get(col)
                .copied()
                .unwrap_or(self.centroid_residues[col]);
            out.push(dom.as_u8());
        }
        for col in 0..c_len {
            let uc = self.ultraconserved_flags.get(col).copied().unwrap_or(false);
            out.push(u8::from(uc));
        }
    }

    /// Decodes a [`HoistedClusterEpistasisTable`] from `PVEP` binary wire bytes (`INV-WIRE-PVEP-SPARSE-1`).
    pub fn decode_wire_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        let hdr = parse_pvep_header(bytes)?;
        let mut cursor = PVEP_HEADER_BYTES;
        let sparse_words_start = cursor;
        cursor += hdr.nnz_masks * hdr.words_per_mask * 8;

        let mut dms_delta_e = vec![[0.0f32; 20]; hdr.c_len];
        for row in &mut dms_delta_e {
            for slot in row.iter_mut() {
                *slot = read_f32_le(bytes, cursor);
                cursor += 4;
            }
        }
        let mut col_apc_marginal = Vec::with_capacity(hdr.c_len);
        for _ in 0..hdr.c_len {
            col_apc_marginal.push(read_f32_le(bytes, cursor));
            cursor += 4;
        }
        let mut contact_offsets = Vec::with_capacity(hdr.c_len + 1);
        for _ in 0..=hdr.c_len {
            contact_offsets.push(read_u32_le(bytes, cursor));
            cursor += 4;
        }
        let couplings_f32_start = cursor;
        cursor += hdr.n_couplings * 12;
        let sparse_cols_start = cursor;
        cursor += hdr.nnz_masks * 2;

        let mut contact_neighbors = Vec::with_capacity(hdr.n_contacts);
        for _ in 0..hdr.n_contacts {
            contact_neighbors.push(read_u16_le(bytes, cursor));
            cursor += 2;
        }
        let couplings_cols_start = cursor;
        cursor += hdr.n_couplings * 4;
        let sparse_slots_start = cursor;
        cursor += hdr.nnz_masks;

        let centroid_residues: Vec<Residue> = bytes[cursor..cursor + hdr.c_len]
            .iter()
            .map(|&b| Residue::from_u8(b).unwrap_or(Residue::X))
            .collect();
        cursor += hdr.c_len;
        let dominant_residues: Vec<Residue> = bytes[cursor..cursor + hdr.c_len]
            .iter()
            .map(|&b| Residue::from_u8(b).unwrap_or(Residue::X))
            .collect();
        cursor += hdr.c_len;
        let ultraconserved_flags: Vec<bool> = bytes[cursor..cursor + hdr.c_len]
            .iter()
            .map(|&b| b != 0)
            .collect();

        let col_residue_masks = decode_pvep_sparse_masks(
            bytes,
            &hdr,
            sparse_words_start,
            sparse_cols_start,
            sparse_slots_start,
        )?;
        let top_couplings = decode_pvep_couplings(
            bytes,
            hdr.n_couplings,
            couplings_f32_start,
            couplings_cols_start,
        )?;
        let contacts_3d =
            if hdr.gating_mode == EpistasisGatingMode::Contact3dGated || hdr.n_contacts > 0 {
                Some(HoistedColumn3dContacts {
                    offsets: contact_offsets,
                    neighbors: contact_neighbors,
                    cutoff_angstroms: hdr.cutoff_angstroms,
                })
            } else {
                None
            };

        Ok(Self {
            cluster_id: hdr.cluster_id,
            centroid_residues,
            sampled_rows: hdr.sampled_rows,
            col_residue_masks,
            dms_delta_e,
            ultraconserved_flags,
            dominant_residues,
            epistasis_report: ColumnEpistasisReport {
                cluster_id: hdr.cluster_id,
                evaluated_seqs: hdr.evaluated_seqs,
                active_columns: hdr.active_columns,
                top_couplings,
            },
            gating_mode: hdr.gating_mode,
            contacts_3d,
            col_apc_marginal,
            mean_apc_mi: hdr.mean_apc_mi,
        })
    }
}

struct ParsedPvepHeader {
    gating_mode: EpistasisGatingMode,
    sampled_rows: u16,
    cluster_id: ClusterId,
    c_len: usize,
    words_per_mask: usize,
    nnz_masks: usize,
    n_contacts: usize,
    n_couplings: usize,
    active_columns: u16,
    evaluated_seqs: u32,
    mean_apc_mi: f32,
    cutoff_angstroms: f32,
}

fn parse_pvep_header(bytes: &[u8]) -> anyhow::Result<ParsedPvepHeader> {
    if bytes.len() < PVEP_HEADER_BYTES {
        anyhow::bail!(
            "PVEP payload truncated: {} bytes < {PVEP_HEADER_BYTES}-byte header",
            bytes.len()
        );
    }
    if bytes[0..4] != WIRE_MAGIC_EPISTASIS {
        anyhow::bail!("Invalid PVEP wire magic (expected b\"PVEP\")");
    }
    let version = bytes[4];
    if version != WIRE_VERSION_EPISTASIS {
        anyhow::bail!(
            "Unsupported PVEP wire version {version} (expected {WIRE_VERSION_EPISTASIS})"
        );
    }
    let gating_mode = EpistasisGatingMode::from_u8(bytes[5])
        .ok_or_else(|| anyhow::anyhow!("Invalid PVEP gating_mode discriminant {}", bytes[5]))?;
    let sampled_rows = read_u16_le(bytes, 6);
    if usize::from(sampled_rows) > MAX_EPISTASIS_SAMPLED_ROWS {
        anyhow::bail!(
            "PVEP sampled_rows {sampled_rows} exceeds maximum {MAX_EPISTASIS_SAMPLED_ROWS}"
        );
    }
    let cluster_id = ClusterId::new(read_u32_le(bytes, 8))
        .ok_or_else(|| anyhow::anyhow!("PVEP cluster_id must be non-zero"))?;
    let c_len = usize::from(read_u16_le(bytes, 12));
    let words_per_mask = usize::from(read_u16_le(bytes, 14));
    if words_per_mask > SAMPLED_ROW_BITMASK_WORDS {
        anyhow::bail!("PVEP words_per_mask {words_per_mask} exceeds {SAMPLED_ROW_BITMASK_WORDS}");
    }
    let nnz_masks = read_u32_le(bytes, 16) as usize;
    let n_contacts = read_u32_le(bytes, 20) as usize;
    let n_couplings = usize::from(read_u16_le(bytes, 24));
    let active_columns = read_u16_le(bytes, 26);
    let evaluated_seqs = read_u32_le(bytes, 28);
    let mean_apc_mi = read_f32_le(bytes, 32);
    let cutoff_angstroms = read_f32_le(bytes, 36);

    let expected_bytes = PVEP_HEADER_BYTES
        .checked_add(nnz_masks.saturating_mul(words_per_mask).saturating_mul(8))
        .and_then(|v| v.checked_add(c_len.saturating_mul(20).saturating_mul(4)))
        .and_then(|v| v.checked_add(c_len.saturating_mul(4)))
        .and_then(|v| v.checked_add((c_len + 1).saturating_mul(4)))
        .and_then(|v| v.checked_add(n_couplings.saturating_mul(12)))
        .and_then(|v| v.checked_add(nnz_masks.saturating_mul(2)))
        .and_then(|v| v.checked_add(n_contacts.saturating_mul(2)))
        .and_then(|v| v.checked_add(n_couplings.saturating_mul(4)))
        .and_then(|v| v.checked_add(nnz_masks))
        .and_then(|v| v.checked_add(c_len.saturating_mul(3)))
        .ok_or_else(|| anyhow::anyhow!("PVEP payload section sizes overflow usize"))?;
    if bytes.len() != expected_bytes {
        anyhow::bail!(
            "PVEP payload size mismatch: got {} bytes, expected {expected_bytes} bytes",
            bytes.len()
        );
    }
    Ok(ParsedPvepHeader {
        gating_mode,
        sampled_rows,
        cluster_id,
        c_len,
        words_per_mask,
        nnz_masks,
        n_contacts,
        n_couplings,
        active_columns,
        evaluated_seqs,
        mean_apc_mi,
        cutoff_angstroms,
    })
}

fn decode_pvep_sparse_masks(
    bytes: &[u8],
    hdr: &ParsedPvepHeader,
    sparse_words_start: usize,
    sparse_cols_start: usize,
    sparse_slots_start: usize,
) -> anyhow::Result<Vec<[SampledRowBitmask; 21]>> {
    let mut col_residue_masks = vec![[SampledRowBitmask::default(); 21]; hdr.c_len];
    for idx in 0..hdr.nnz_masks {
        let col_idx = usize::from(read_u16_le(bytes, sparse_cols_start + idx * 2));
        let slot = usize::from(bytes[sparse_slots_start + idx]);
        if col_idx >= hdr.c_len || slot >= 21 {
            anyhow::bail!("PVEP sparse bitmask coordinate ({col_idx}, {slot}) out of bounds");
        }
        let mask = &mut col_residue_masks[col_idx][slot];
        let word_base = sparse_words_start + idx * hdr.words_per_mask * 8;
        for w_idx in 0..hdr.words_per_mask {
            mask.0[w_idx] = read_u64_le(bytes, word_base + w_idx * 8);
        }
    }
    Ok(col_residue_masks)
}

fn decode_pvep_couplings(
    bytes: &[u8],
    n_couplings: usize,
    couplings_f32_start: usize,
    couplings_cols_start: usize,
) -> anyhow::Result<Vec<ColumnEpistasisCoupling>> {
    let mut top_couplings = Vec::with_capacity(n_couplings);
    for k in 0..n_couplings {
        let f_base = couplings_f32_start + k * 12;
        let c_base = couplings_cols_start + k * 4;
        let raw_mi_bits = read_f32_le(bytes, f_base);
        let mi_apc_bits = read_f32_le(bytes, f_base + 4);
        let dist = read_f32_le(bytes, f_base + 8);
        let raw_i = read_u16_le(bytes, c_base);
        let raw_j = read_u16_le(bytes, c_base + 2);
        let col_i = CentroidCol0::new(raw_i)
            .ok_or_else(|| anyhow::anyhow!("PVEP coupling col_i {raw_i} exceeds Pos0::MAX_RAW"))?;
        let col_j = CentroidCol0::new(raw_j)
            .ok_or_else(|| anyhow::anyhow!("PVEP coupling col_j {raw_j} exceeds Pos0::MAX_RAW"))?;
        top_couplings.push(ColumnEpistasisCoupling {
            col_i,
            col_j,
            raw_mi_bits,
            mi_apc_bits,
            distance_angstroms: dist.is_finite().then_some(dist),
        });
    }
    Ok(top_couplings)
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

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    let mut b = [0u8; 2];
    b.copy_from_slice(&bytes[offset..offset + 2]);
    u16::from_le_bytes(b)
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&bytes[offset..offset + 4]);
    u32::from_le_bytes(b)
}

#[inline]
fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(b)
}

#[inline]
fn read_f32_le(bytes: &[u8], offset: usize) -> f32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&bytes[offset..offset + 4]);
    f32::from_le_bytes(b)
}

/// Strips optional FASTA `">header\n"` lines or `"label:SEQUENCE"` prefixes and extracts canonical
/// [`Residue`] values, ignoring whitespace and gap characters (`-`, `.`).
#[must_use]
pub fn extract_construct_residues_clean(raw: &str) -> Vec<Residue> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let seq_body = if let Some(rest) = trimmed.strip_prefix('>') {
        rest.split_once('\n').map_or("", |(_, body)| body)
    } else if let Some((_, body)) = trimmed.split_once(':') {
        body
    } else {
        trimmed
    };
    seq_body
        .lines()
        .filter(|l| !l.trim_start().starts_with('>'))
        .flat_map(str::bytes)
        .filter(|b| !b.is_ascii_whitespace() && *b != b'-' && *b != b'.')
        .filter_map(Residue::from_ascii)
        .collect()
}

/// Parses a single candidate construct string, supporting optional `"label:SEQUENCE"` or
/// inline FASTA `">label\nSEQUENCE"` headers, and validates length bounds (`1..=MAX_CONSTRUCT_SEQ_LEN`).
pub fn parse_labeled_construct_sequence(
    raw: &str,
    default_idx: usize,
) -> anyhow::Result<(String, Vec<Residue>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Candidate construct sequence at index {default_idx} is empty");
    }

    let label = if let Some(rest) = trimmed.strip_prefix('>') {
        if let Some((hdr, _)) = rest.split_once('\n') {
            let lbl = hdr.split_whitespace().next().unwrap_or("").trim();
            if lbl.is_empty() {
                format!("construct_{default_idx}")
            } else {
                lbl.to_string()
            }
        } else {
            anyhow::bail!(
                "FASTA header at construct index {default_idx} is missing sequence lines"
            );
        }
    } else if let Some((prefix, _)) = trimmed.split_once(':') {
        let lbl = prefix.trim();
        if lbl.is_empty() {
            format!("construct_{default_idx}")
        } else {
            lbl.to_string()
        }
    } else {
        format!("construct_{default_idx}")
    };

    let residues = extract_construct_residues_clean(trimmed);

    if residues.is_empty() {
        anyhow::bail!(
            "Candidate construct '{label}' (index {default_idx}) contains 0 valid amino-acid residues"
        );
    }
    if residues.len() > MAX_CONSTRUCT_SEQ_LEN {
        anyhow::bail!(
            "Candidate construct '{label}' length {} exceeds maximum allowed ({MAX_CONSTRUCT_SEQ_LEN})",
            residues.len()
        );
    }

    Ok((label, residues))
}

/// Parses a multi-record FASTA text stream into `"label:SEQUENCE"` strings bounded by [`MAX_CONSTRUCT_BATCH_SIZE`].
pub fn parse_batch_fasta_constructs(fasta_text: &str) -> anyhow::Result<Vec<String>> {
    let mut out = Vec::new();
    let mut cur_label: Option<String> = None;
    let mut cur_seq = String::new();

    for raw_line in fasta_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(hdr) = line.strip_prefix('>') {
            if let Some(lbl) = cur_label.take() {
                if !cur_seq.is_empty() {
                    out.push(format!("{lbl}:{cur_seq}"));
                    cur_seq.clear();
                }
            } else if !cur_seq.is_empty() {
                out.push(cur_seq.clone());
                cur_seq.clear();
            }
            let id = hdr
                .split_whitespace()
                .next()
                .unwrap_or("construct")
                .replace(':', "_");
            cur_label = Some(id);
        } else if cur_label.is_some() {
            cur_seq.push_str(line);
        } else {
            out.push(line.to_string());
        }
    }

    if let Some(lbl) = cur_label.take() {
        if !cur_seq.is_empty() {
            out.push(format!("{lbl}:{cur_seq}"));
        }
    } else if !cur_seq.is_empty() {
        out.push(cur_seq);
    }

    if out.is_empty() {
        anyhow::bail!("Batch construct FASTA input contains no sequences");
    }
    if out.len() > MAX_CONSTRUCT_BATCH_SIZE {
        anyhow::bail!(
            "Batch construct FASTA contains {} sequences, exceeding maximum ({MAX_CONSTRUCT_BATCH_SIZE})",
            out.len()
        );
    }
    Ok(out)
}

/// Parses a `"START..END"` or `"START-END"` or `"START:END"` 1-indexed inclusive DMS column window specification.
pub fn parse_dms_window_spec(spec: &str) -> anyhow::Result<crate::types::ConstructSpan1> {
    let trimmed = spec.trim();
    let parts = trimmed
        .split_once("..")
        .or_else(|| trimmed.split_once('-'))
        .or_else(|| trimmed.split_once(':'));
    let Some((s_str, e_str)) = parts else {
        anyhow::bail!(
            "Invalid DMS window '{trimmed}': expected 1-indexed inclusive 'START..END' (e.g. '1..32')"
        );
    };
    let start: u16 = s_str
        .trim()
        .strip_prefix('=')
        .unwrap_or(s_str.trim())
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid DMS window start column in '{trimmed}'"))?;
    let end: u16 = e_str
        .trim()
        .strip_prefix('=')
        .unwrap_or(e_str.trim())
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid DMS window end column in '{trimmed}'"))?;
    let Some(span) = crate::types::ConstructSpan1::from_raw_1based(start, end) else {
        anyhow::bail!(
            "Invalid DMS window '{trimmed}': must satisfy 1 <= start <= end and width <= {MAX_DMS_WINDOW_COLS}"
        );
    };
    if span.len_u16() > MAX_DMS_WINDOW_COLS {
        anyhow::bail!(
            "Invalid DMS window '{trimmed}': must satisfy 1 <= start <= end and width <= {MAX_DMS_WINDOW_COLS}"
        );
    }
    Ok(span)
}

fn format_top_defect(
    sites: &[ProjectedMutatedSite],
    worst_single: Option<ProjectedMutatedSite>,
    worst_pair: Option<(ProjectedMutatedSite, ProjectedMutatedSite, f32)>,
) -> String {
    if sites.is_empty() {
        return "WT".to_string();
    }
    if let Some((sa, sb, pair_score)) = worst_pair
        && pair_score < worst_single.map_or(0.0, |s| s.indep_delta_e)
    {
        return format!(
            "{}{}{}+{}{}{} ({pair_score:+.2})",
            sa.wt_aa.to_char(),
            sa.col_idx + 1,
            sa.mut_aa.to_char(),
            sb.wt_aa.to_char(),
            sb.col_idx + 1,
            sb.mut_aa.to_char(),
        );
    }
    if let Some(single) = worst_single {
        return format!(
            "{}{}{} ({:+.2})",
            single.wt_aa.to_char(),
            single.col_idx + 1,
            single.mut_aa.to_char(),
            single.indep_delta_e,
        );
    }
    "WT".to_string()
}

/// Computes single-site marginal probabilities `(p_a, p_b)` and joint probability `p_ab`
/// Computes the regularized marginal and joint probabilities `(p_a, p_b, p_ab)`
/// under the marginally consistent symmetric $20 \times 20$ Bayesian Dirichlet prior
/// ($\alpha_{\text{aa}} = \lambda / 20$, $\alpha_{\text{pair}} = \lambda / 400$, $\lambda = 1.0$)
/// over `n_ij` co-occurring non-gap rows (`RM-52`, `EPI-2`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Row counts <= 1024 fit exactly in f32 mantissa"
)]
pub fn dirichlet_epistatic_probs(c_ab: u32, c_a: u32, c_b: u32, n_ij: u32) -> (f32, f32, f32) {
    const LAMBDA: f32 = EPISTASIS_DIRICHLET_LAMBDA;
    const AA_PRIOR: f32 = LAMBDA / 20.0;
    const PAIR_PRIOR: f32 = LAMBDA / 400.0;
    let inv_denom = 1.0 / ((n_ij as f32) + LAMBDA);
    let p_a = ((c_a as f32) + AA_PRIOR) * inv_denom;
    let p_b = ((c_b as f32) + AA_PRIOR) * inv_denom;
    let p_ab = ((c_ab as f32) + PAIR_PRIOR) * inv_denom;
    (p_a, p_b, p_ab)
}

/// Computes the pairwise log-odds epistatic enrichment `log2(p_ab / (p_a * p_b + p_00))` in bits
/// under the symmetric Bayesian Dirichlet prior (`RM-52`, `EPI-2`), guaranteeing strictly negative
/// and strictly monotonic log-odds across `c_a = 0, 1, 2` whenever `c_ab == 0`.
#[inline]
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Row counts <= 1024 fit exactly in f32 mantissa"
)]
pub fn pairwise_epistatic_log2_bits(c_ab: u32, c_a: u32, c_b: u32, n_ij: u32) -> f32 {
    const LAMBDA: f32 = EPISTASIS_DIRICHLET_LAMBDA;
    const PAIR_PRIOR: f32 = LAMBDA / 400.0;
    if n_ij == 0 {
        return 0.0;
    }
    let (p_a, p_b, p_ab) = dirichlet_epistatic_probs(c_ab, c_a, c_b, n_ij);
    let p_00 = PAIR_PRIOR / ((n_ij as f32) + LAMBDA);
    let p_ind = p_a * p_b + p_00;
    if p_ind <= 0.0 || p_ab <= 0.0 {
        0.0
    } else {
        (p_ab / p_ind).log2()
    }
}

struct BitmaskMiLookups {
    log2_count: [f64; MAX_EPISTASIS_SAMPLED_ROWS + 1],
    count_log2_count: [f64; MAX_EPISTASIS_SAMPLED_ROWS + 1],
}

#[expect(
    clippy::cast_precision_loss,
    reason = "k <= 1024 fits losslessly in f64"
)]
static BITMASK_MI_LOOKUPS: std::sync::LazyLock<BitmaskMiLookups> = std::sync::LazyLock::new(|| {
    let mut log2_count = [0.0f64; MAX_EPISTASIS_SAMPLED_ROWS + 1];
    let mut count_log2_count = [0.0f64; MAX_EPISTASIS_SAMPLED_ROWS + 1];
    for k in 1..=MAX_EPISTASIS_SAMPLED_ROWS {
        let kf = k as f64;
        let l2 = kf.log2();
        log2_count[k] = l2;
        count_log2_count[k] = kf * l2;
    }
    BitmaskMiLookups {
        log2_count,
        count_log2_count,
    }
});

/// Computes the symmetric $M \times M$ matrix of coverage-damped, gap-excluded non-gap Mutual Information
/// directly from `1,024`-bit [`SampledRowBitmask`] columns.
#[must_use]
pub fn compute_damped_mi_matrix_from_bitmasks(
    col_residue_masks: &[[SampledRowBitmask; 21]],
    ranked_cols: &[usize],
) -> Vec<f64> {
    let m = ranked_cols.len();
    let mut mi_matrix = vec![0.0f64; m * m];
    if m < 2 {
        return mi_matrix;
    }

    let luts = &*BITMASK_MI_LOOKUPS;
    let mut obs_slab = vec![SampledRowBitmask::default(); m * 20];
    let mut obs_counts = vec![0u8; m];
    for (slot_idx, &col_idx) in ranked_cols.iter().enumerate() {
        if let Some(masks) = col_residue_masks.get(col_idx) {
            let mut count = 0usize;
            let base = slot_idx * 20;
            for &mask in &masks[..20] {
                if !mask.is_empty() {
                    obs_slab[base + count] = mask;
                    count += 1;
                }
            }
            obs_counts[slot_idx] = u8::try_from(count).unwrap_or(0);
        }
    }

    let mut marg_a = [0u32; 20];
    let mut marg_b = [0u32; 20];

    for a in 0..m {
        let len_a = usize::from(obs_counts[a]);
        if len_a < 2 {
            continue;
        }
        let obs_a = &obs_slab[a * 20..a * 20 + len_a];
        let non_gap_a = col_residue_masks[ranked_cols[a]][NON_GAP_BITMASK_SLOT];

        for b in (a + 1)..m {
            let len_b = usize::from(obs_counts[b]);
            if len_b < 2 {
                continue;
            }
            let obs_b = &obs_slab[b * 20..b * 20 + len_b];
            let non_gap_b = col_residue_masks[ranked_cols[b]][NON_GAP_BITMASK_SLOT];
            let n_ij = non_gap_a.and_popcnt(non_gap_b);
            if n_ij == 0 {
                continue;
            }

            let mut sum_ca_log2 = 0.0f64;
            for (ia, &mask_a) in obs_a.iter().enumerate() {
                let c_a = mask_a.and_popcnt(non_gap_b);
                marg_a[ia] = c_a;
                sum_ca_log2 += luts.count_log2_count[c_a as usize];
            }
            let mut sum_cb_log2 = 0.0f64;
            for (ib, &mask_b) in obs_b.iter().enumerate() {
                let c_b = mask_b.and_popcnt(non_gap_a);
                marg_b[ib] = c_b;
                sum_cb_log2 += luts.count_log2_count[c_b as usize];
            }

            let mut sum_cab_log2 = 0.0f64;
            for (ia, &mask_a) in obs_a.iter().enumerate() {
                let mut rem_a = marg_a[ia];
                if rem_a == 0 {
                    continue;
                }
                for (ib, &mask_b) in obs_b.iter().enumerate() {
                    if marg_b[ib] == 0 {
                        continue;
                    }
                    let c_ab = mask_a.and_popcnt(mask_b);
                    if c_ab != 0 {
                        sum_cab_log2 += luts.count_log2_count[c_ab as usize];
                        rem_a -= c_ab;
                        if rem_a == 0 {
                            break;
                        }
                    }
                }
            }

            let n_ij_f = f64::from(n_ij);
            let mi = luts.log2_count[n_ij as usize]
                + (sum_cab_log2 - sum_ca_log2 - sum_cb_log2) / n_ij_f;
            let w_ij = n_ij_f / (n_ij_f + MI_COVERAGE_DAMPING_KAPPA);
            let damped_mi = mi.max(0.0) * w_ij;
            mi_matrix[a * m + b] = damped_mi;
            mi_matrix[b * m + a] = damped_mi;
        }
    }

    mi_matrix
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "Popcnt <= 1024 fits exactly in f32 mantissa"
)]
fn column_bitmask_shannon_entropy_bits(masks: &[SampledRowBitmask; 21]) -> (usize, f32) {
    let n_non_gap = masks[NON_GAP_BITMASK_SLOT].popcnt();
    if n_non_gap == 0 {
        return (0, 0.0);
    }
    let inv_n = 1.0 / (n_non_gap as f32);
    let mut active_states = 0usize;
    let mut h = 0.0f32;
    for mask in &masks[..20] {
        let c = mask.popcnt();
        if c > 0 {
            active_states += 1;
            let p = (c as f32) * inv_n;
            h -= p * p.log2();
        }
    }
    (active_states, h.max(0.0))
}

/// Computes per-column APC marginal Mutual Information `(col_apc_marginal, mean_apc_mi)` across
/// up to 256 highest-entropy polymorphic columns for [`EpistasisGatingMode::ApcBackgroundCorrected`].
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Active column count m <= 256 and MI values fit in f32/f64"
)]
pub fn compute_apc_marginals_from_bitmasks(
    col_residue_masks: &[[SampledRowBitmask; 21]],
) -> (Vec<f32>, f32) {
    let c_len = col_residue_masks.len();
    let mut col_apc_marginal = vec![0.0f32; c_len];
    if c_len < 2 {
        return (col_apc_marginal, 0.0);
    }

    let mut poly_with_entropy: Vec<(usize, f32)> = (0..c_len)
        .filter_map(|c| {
            let (active_states, h) = column_bitmask_shannon_entropy_bits(&col_residue_masks[c]);
            (active_states >= 2).then_some((c, h))
        })
        .collect();
    if poly_with_entropy.len() > 256 {
        poly_with_entropy.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        poly_with_entropy.truncate(256);
        poly_with_entropy.sort_unstable_by_key(|&(col_idx, _)| col_idx);
    }
    let poly_cols: Vec<usize> = poly_with_entropy.into_iter().map(|(c, _)| c).collect();
    let m = poly_cols.len();
    if m < 2 {
        return (col_apc_marginal, 0.0);
    }

    let mi_matrix = compute_damped_mi_matrix_from_bitmasks(col_residue_masks, &poly_cols);
    let denom_col = (m - 1) as f64;
    let mut total_mi = 0.0f64;
    for (a, &col_idx) in poly_cols.iter().enumerate() {
        let sum_a: f64 = (0..m)
            .filter(|&b| b != a)
            .map(|b| mi_matrix[a * m + b])
            .sum();
        col_apc_marginal[col_idx] = (sum_a / denom_col) as f32;
        total_mi += sum_a;
    }
    let mean_apc_mi = (total_mi / ((m * (m - 1)) as f64)) as f32;
    (col_apc_marginal, mean_apc_mi)
}

/// Encodes a [`HoistedClusterEpistasisTable`] into a `PVEP` v1 binary wire frame (`INV-WIRE-PVEP-SPARSE-1`).
#[inline]
#[must_use]
pub fn encode_epistasis_table_binary(table: &HoistedClusterEpistasisTable) -> Vec<u8> {
    table.encode_wire_bytes()
}

/// Decodes a [`HoistedClusterEpistasisTable`] from a `PVEP` v1 binary wire frame (`INV-WIRE-PVEP-SPARSE-1`).
#[inline]
pub fn decode_epistasis_table_binary(bytes: &[u8]) -> anyhow::Result<HoistedClusterEpistasisTable> {
    HoistedClusterEpistasisTable::decode_wire_bytes(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pvep_wire_roundtrip_and_alignment() {
        let cid = ClusterId::new(42).expect("nonzero");
        let centroid = vec![Residue::M, Residue::A, Residue::C, Residue::K, Residue::E];
        let mut masks = vec![[SampledRowBitmask::default(); 21]; 5];
        for r in 0..300 {
            for (c, &aa) in centroid.iter().enumerate() {
                masks[c][aa.as_usize()].set(r);
                masks[c][NON_GAP_BITMASK_SLOT].set(r);
            }
        }
        let dms = vec![[-1.5f32; 20]; 5];
        let uc = vec![true, false, true, false, false];
        let dom = centroid.clone();
        let contacts = HoistedColumn3dContacts::from_ca_coords(
            &[
                Some([0.0, 0.0, 0.0]),
                Some([3.8, 0.0, 0.0]),
                Some([7.6, 0.0, 0.0]),
                Some([5.0, 4.0, 0.0]),
                Some([2.0, 3.0, 0.0]),
            ],
            12.0,
        );
        let report = ColumnEpistasisReport {
            cluster_id: cid,
            evaluated_seqs: 300,
            active_columns: 5,
            top_couplings: vec![ColumnEpistasisCoupling {
                col_i: CentroidCol0::ZERO,
                col_j: CentroidCol0::new(4).unwrap(),
                raw_mi_bits: 0.42,
                mi_apc_bits: 0.31,
                distance_angstroms: Some(3.6),
            }],
        };

        let table = HoistedClusterEpistasisTable::new(centroid, 300, masks, dms, uc, dom, report)
            .with_contacts_3d(Some(contacts));
        assert_eq!(table.gating_mode, EpistasisGatingMode::Contact3dGated);
        let wire = table.encode_wire_bytes();
        let decoded = HoistedClusterEpistasisTable::decode_wire_bytes(&wire).expect("valid PVEP");
        assert_eq!(decoded, table);
    }

    #[test]
    fn test_1024_row_bitmask_512_site_ranked_cap_and_3d_vs_apc_gating() {
        let cid = ClusterId::new(7).expect("nonzero");
        let n_cols = 520usize;
        let centroid = vec![Residue::A; n_cols];
        let mut masks = vec![[SampledRowBitmask::default(); 21]; n_cols];
        for r in 0..MAX_EPISTASIS_SAMPLED_ROWS {
            for col in &mut masks {
                col[Residue::A.as_usize()].set(r);
                col[NON_GAP_BITMASK_SLOT].set(r);
            }
        }
        // Co-mutate columns 0 and 10 into Residue::C in 250 of the 1024 rows (compensatory sub-clade)
        for &c in &[0usize, 10usize] {
            masks[c][Residue::A.as_usize()] = SampledRowBitmask::default();
        }
        for r in 250..MAX_EPISTASIS_SAMPLED_ROWS {
            for &c in &[0usize, 10usize] {
                masks[c][Residue::A.as_usize()].set(r);
            }
        }
        for r in 0..250 {
            masks[0][Residue::C.as_usize()].set(r);
            masks[10][Residue::C.as_usize()].set(r);
        }
        assert_eq!(
            masks[0][Residue::C.as_usize()].and_popcnt(masks[10][Residue::C.as_usize()]),
            250
        );

        let mut dms = vec![[-0.5f32; 20]; n_cols];
        // Make site 519 have a strong independent penalty (-4.5) and site 2 have a tiny penalty (-0.01)
        dms[519][Residue::C.as_usize()] = -4.5;
        dms[2][Residue::C.as_usize()] = -0.01;
        let uc = vec![false; n_cols];
        let dom = centroid.clone();
        let report = ColumnEpistasisReport {
            cluster_id: cid,
            evaluated_seqs: 1024,
            active_columns: 2,
            top_couplings: Vec::new(),
        };

        // 1. 3D Contact-Gated table where col 0 and col 10 are 25.0 A apart (> 12 A cutoff -> not in contact)
        let mut coords: Vec<Option<[f32; 3]>> = vec![Some([50.0, 0.0, 0.0]); n_cols];
        coords[0] = Some([0.0, 0.0, 0.0]);
        coords[10] = Some([25.0, 0.0, 0.0]);
        let contacts_far = HoistedColumn3dContacts::from_ca_coords(&coords, 12.0);
        let table_far = HoistedClusterEpistasisTable::new(
            centroid.clone(),
            1024,
            masks.clone(),
            dms.clone(),
            uc.clone(),
            dom.clone(),
            report.clone(),
        )
        .with_contacts_3d(Some(contacts_far));
        assert_eq!(table_far.gating_mode, EpistasisGatingMode::Contact3dGated);

        // Mutate all 520 positions to C (> 512 cap): site 519 (|-4.5|) must be retained while site 2 (|-0.01|) is dropped
        let all_c = vec![Residue::C; n_cols];
        let scan_far = table_far.scan_construct_mutations(&all_c);
        assert_eq!(scan_far.total_mutated_positions, 520);
        assert_eq!(scan_far.sites.len(), MAX_CONSTRUCT_MUTATED_SITES);
        assert!(scan_far.sites.iter().any(|s| s.col_idx == 519));
        assert!(!scan_far.sites.iter().any(|s| s.col_idx == 2));

        // Double mutant at (0, 10) has 0 pairwise coupling when 25 A apart in Contact3dGated mode
        let mut double_mut = centroid.clone();
        double_mut[0] = Residue::C;
        double_mut[10] = Residue::C;
        let fit_far = table_far.evaluate_construct_residues(&double_mut);
        assert_eq!(fit_far.delta_e_epistatic.abs(), 0.0);

        // 2. When col 0 and col 10 are 6.0 A apart (<= 12 A), Contact3dGated evaluates positive coupling
        coords[10] = Some([6.0, 0.0, 0.0]);
        let contacts_near = HoistedColumn3dContacts::from_ca_coords(&coords, 12.0);
        let table_near = HoistedClusterEpistasisTable::new(
            centroid.clone(),
            1024,
            masks.clone(),
            dms.clone(),
            uc.clone(),
            dom.clone(),
            report.clone(),
        )
        .with_contacts_3d(Some(contacts_near));
        let fit_near = table_near.evaluate_construct_residues(&double_mut);
        assert!(fit_near.delta_e_epistatic > 0.1);

        // 3. 1D ApcBackgroundCorrected fallback when no 3D contacts are provided
        let table_apc =
            HoistedClusterEpistasisTable::new(centroid, 1024, masks, dms, uc, dom, report);
        assert_eq!(
            table_apc.gating_mode,
            EpistasisGatingMode::ApcBackgroundCorrected
        );
    }

    fn build_trace_a_test_fixture() -> (HoistedClusterEpistasisTable, Vec<Residue>, Vec<Residue>) {
        let parse = |s: &str| -> Vec<Residue> {
            s.bytes()
                .map(|b| Residue::from_ascii(b).expect("valid aa"))
                .collect()
        };
        let cid = ClusterId::new(11).expect("nonzero");
        let n_leader = parse("MKVLVAGFLIVSTALGQPNR");
        let motif = parse("ACDEFGHIKLMNPQRSTVWY");
        let core: Vec<Residue> = motif.iter().copied().cycle().take(60).collect();
        let mut centroid = n_leader;
        centroid.extend_from_slice(&core);

        let mut masks = vec![[SampledRowBitmask::default(); 21]; centroid.len()];
        for r in 0..256 {
            for (c, &aa) in centroid.iter().enumerate() {
                masks[c][aa.as_usize()].set(r);
                masks[c][NON_GAP_BITMASK_SLOT].set(r);
            }
        }
        masks[2][Residue::V.as_usize()] = SampledRowBitmask::default();
        masks[25][Residue::G.as_usize()] = SampledRowBitmask::default();
        for r in 0..64 {
            masks[2][Residue::C.as_usize()].set(r);
            masks[25][Residue::C.as_usize()].set(r);
        }
        for r in 64..256 {
            masks[2][Residue::V.as_usize()].set(r);
            masks[25][Residue::G.as_usize()].set(r);
        }

        let dms = vec![[-0.4f32; 20]; centroid.len()];
        let mut uc = vec![false; centroid.len()];
        uc[20] = true;
        let dom = centroid.clone();
        let report = ColumnEpistasisReport {
            cluster_id: cid,
            evaluated_seqs: 256,
            active_columns: 2,
            top_couplings: vec![ColumnEpistasisCoupling {
                col_i: CentroidCol0::new(2).unwrap(),
                col_j: CentroidCol0::new(25).unwrap(),
                raw_mi_bits: 0.7,
                mi_apc_bits: 0.6,
                distance_angstroms: Some(5.0),
            }],
        };
        let table =
            HoistedClusterEpistasisTable::new(centroid.clone(), 256, masks, dms, uc, dom, report);
        (table, centroid, core)
    }

    #[test]
    fn test_trace_a_equal_length_crop_plus_tag_and_construct_native_dms_edge_cases() {
        let parse = |s: &str| -> Vec<Residue> {
            s.bytes()
                .map(|b| Residue::from_ascii(b).expect("valid aa"))
                .collect()
        };
        let (table, centroid, core) = build_trace_a_test_fixture();

        // 1. Equal-length Trace A (20-aa N-crop + 60-aa identical core + 20-aa C-tag => 80 aa == centroid_len):
        // Must align core cleanly with 0 mutated positions instead of reporting ~76 fake mutations!
        let c_tag_20 = parse("ENLYFQGSGSGSHHHHHHHH");
        let mut trace_a = Vec::with_capacity(80);
        trace_a.extend_from_slice(&core);
        trace_a.extend_from_slice(&c_tag_20);
        assert_eq!(trace_a.len(), centroid.len());
        let fit_trace_a = table.evaluate_construct_residues(&trace_a);
        assert_eq!(fit_trace_a.mutated_positions, 0);

        // 2. C-tagged construct DMS beyond centroid length ([65, 80] where centroid_len == 80, construct_len == 100):
        let n_tag_28 = parse("MGSSHHHHHHSSGLVPRGSHMENLYFQG");
        let mut n_tagged = Vec::with_capacity(108);
        n_tagged.extend_from_slice(&n_tag_28);
        n_tagged.extend_from_slice(&centroid);
        let dms_beyond = table
            .scan_windowed_dms(Some(&n_tagged), 85, 108, 8)
            .expect("construct positions 85..=108 > centroid_len(80) valid in construct frame");
        assert_eq!(dms_beyond.coordinate_frame(), DmsCoordinateFrame::Construct);
        assert_eq!(
            dms_beyond.target,
            DmsWindowTarget::Construct {
                span: ConstructSpan1::from_raw_1based(85, 108).unwrap()
            }
        );
        assert_eq!(
            dms_beyond.centroid_span,
            CentroidColSpan1::from_raw_1based(57, 80)
        );
        assert_eq!(dms_beyond.window_cols, 24);
        assert!(dms_beyond.top_single_mutants.iter().all(|m| {
            m.construct_pos.map(ConstructPos1::get) == Some(m.centroid_col.get() + 28)
        }));

        // 3. 100% inside N-tag ([1, 20] inside 28-aa N-tag) -> valid empty report, centroid_span == None:
        let dms_tag_only = table
            .scan_windowed_dms(Some(&n_tagged), 1, 20, 8)
            .expect("tag-only window succeeds with 0 aligned columns");
        assert_eq!(
            dms_tag_only.coordinate_frame(),
            DmsCoordinateFrame::Construct
        );
        assert_eq!(dms_tag_only.centroid_span, None);
        assert_eq!(
            (
                dms_tag_only.window_cols,
                dms_tag_only.evaluated_single_mutants
            ),
            (0, 0)
        );
        assert_eq!(dms_tag_only.locked_columns_hex, "0x0000000000000000");
        let tag_json = serde_json::to_value(&dms_tag_only).expect("json");
        assert_eq!(
            (&tag_json["coordinate_frame"], &tag_json["span"]),
            (
                &serde_json::json!("construct"),
                &serde_json::json!({"start": 1, "end": 20})
            )
        );
        assert!(tag_json["centroid_span"].is_null());
    }

    #[test]
    fn test_cropped_construct_dms_excludes_excised_couplings_and_cluster_only_frame() {
        let parse = |s: &str| -> Vec<Residue> {
            s.bytes()
                .map(|b| Residue::from_ascii(b).expect("valid aa"))
                .collect()
        };
        let cid = ClusterId::new(11).expect("nonzero");
        let n_leader = parse("MKVLVAGFLIVSTALGQPNR");
        let motif = parse("ACDEFGHIKLMNPQRSTVWY");
        let mut core = Vec::with_capacity(60);
        for _ in 0..3 {
            core.extend_from_slice(&motif);
        }
        let mut centroid = Vec::with_capacity(80);
        centroid.extend_from_slice(&n_leader);
        centroid.extend_from_slice(&core);
        let mut masks = vec![[SampledRowBitmask::default(); 21]; centroid.len()];
        for r in 0..256 {
            for (c, &aa) in centroid.iter().enumerate() {
                masks[c][aa.as_usize()].set(r);
                masks[c][NON_GAP_BITMASK_SLOT].set(r);
            }
        }
        for r in 0..64 {
            masks[2][Residue::V.as_usize()] = SampledRowBitmask::default();
            masks[25][Residue::G.as_usize()] = SampledRowBitmask::default();
            masks[2][Residue::C.as_usize()].set(r);
            masks[25][Residue::C.as_usize()].set(r);
        }
        for r in 64..256 {
            masks[2][Residue::V.as_usize()].set(r);
            masks[25][Residue::G.as_usize()].set(r);
        }
        let dms = vec![[-0.4f32; 20]; centroid.len()];
        let mut uc = vec![false; centroid.len()];
        uc[20] = true;
        let dom = centroid.clone();
        let report = ColumnEpistasisReport {
            cluster_id: cid,
            evaluated_seqs: 256,
            active_columns: 2,
            top_couplings: vec![ColumnEpistasisCoupling {
                col_i: CentroidCol0::new(2).unwrap(),
                col_j: CentroidCol0::new(25).unwrap(),
                raw_mi_bits: 0.7,
                mi_apc_bits: 0.6,
                distance_angstroms: Some(5.0),
            }],
        };
        let table = HoistedClusterEpistasisTable::new(centroid, 256, masks, dms, uc, dom, report);
        let c_tag_20 = parse("ENLYFQGSGSGSHHHHHHHH");
        let mut trace_a = Vec::with_capacity(80);
        trace_a.extend_from_slice(&core);
        trace_a.extend_from_slice(&c_tag_20);

        // 4. Cropped construct (`trace_a` excised centroid cols 0..20, so partner col 2 is None):
        // Coupled pair (col 2, col 25) must NOT invent wild-type mutations on excised col 2!
        let dms_cropped = table
            .scan_windowed_dms(Some(&trace_a), 1, 16, 8)
            .expect("cropped construct DMS");
        assert!(
            dms_cropped
                .top_double_mutants
                .iter()
                .all(|d| d.construct_pos_i.is_some() && d.construct_pos_j.is_some())
        );
        // Construct pos 1 maps to ultraconserved centroid col 21 -> bit 0 set in locked_columns_hex:
        assert_eq!(dms_cropped.locked_columns_count, 1);
        assert_eq!(dms_cropped.locked_columns_hex, "0x0000000000000001");

        // 5. Cluster-only mode (`base_residues: None`) emits Centroid frame and construct_pos: None:
        let dms_cluster = table
            .scan_windowed_dms(None, 21, 30, 8)
            .expect("cluster-only DMS");
        assert_eq!(dms_cluster.coordinate_frame(), DmsCoordinateFrame::Centroid);
        assert_eq!(
            dms_cluster.target,
            DmsWindowTarget::Centroid {
                span: CentroidColSpan1::from_raw_1based(21, 30).unwrap()
            }
        );
        assert_eq!(
            dms_cluster.centroid_span,
            CentroidColSpan1::from_raw_1based(21, 30)
        );
        assert!(
            dms_cluster
                .top_single_mutants
                .iter()
                .all(|m| m.construct_pos.is_none())
        );
        let cluster_json = serde_json::to_value(&dms_cluster).expect("json");
        assert_eq!(cluster_json["coordinate_frame"], "centroid");
        assert_eq!(
            cluster_json["span"],
            serde_json::json!({"start": 21, "end": 30})
        );
    }

    #[test]
    fn test_flat_csr_3d_contacts_bit_exact_and_strictly_sorted() {
        let empty = HoistedColumn3dContacts::from_ca_coords(&[], 12.0);
        assert_eq!(empty.offsets, vec![0]);
        assert!(empty.neighbors.is_empty());

        let coords: Vec<Option<[f32; 3]>> = (0..64usize)
            .map(|i| {
                if i % 9 == 4 {
                    None
                } else {
                    #[expect(clippy::cast_precision_loss, reason = "test idx < 64")]
                    let t = (i as f32) * 0.45;
                    Some([
                        8.0 * t.cos(),
                        8.0 * t.sin(),
                        f32::from(u8::try_from(i % 12).expect("u8")) * 1.1,
                    ])
                }
            })
            .collect();
        let cutoff = 12.0f32;
        let csr = HoistedColumn3dContacts::from_ca_coords(&coords, cutoff);
        assert_eq!(csr.offsets.len(), coords.len() + 1);

        // Reference nested adjacency comparison
        let cutoff_sq = cutoff * cutoff;
        for (i, ci_opt) in coords.iter().enumerate() {
            let mut expected = Vec::new();
            if let Some(ci) = *ci_opt {
                for (j, cj_opt) in coords.iter().enumerate() {
                    if i.abs_diff(j) < MIN_EPISTASIS_SEQ_SEP {
                        continue;
                    }
                    if let Some(cj) = *cj_opt {
                        let dx = ci[0] - cj[0];
                        let dy = ci[1] - cj[1];
                        let dz = ci[2] - cj[2];
                        let d2 = dx.mul_add(dx, dy.mul_add(dy, dz * dz));
                        if d2 <= cutoff_sq {
                            expected.push(u16::try_from(j).expect("j fits in u16"));
                        }
                    }
                }
            }
            let s = csr.offsets[i] as usize;
            let e = csr.offsets[i + 1] as usize;
            let actual = &csr.neighbors[s..e];
            assert!(
                actual.windows(2).all(|w| w[0] < w[1]),
                "row {i} neighbors must be strictly sorted ascending"
            );
            assert_eq!(actual, expected.as_slice(), "row {i} contact mismatch");
            for j in 0..coords.len() {
                assert_eq!(
                    csr.are_contacting(i, j),
                    expected
                        .binary_search(&u16::try_from(j).expect("u16"))
                        .is_ok()
                );
            }
        }
    }
}
