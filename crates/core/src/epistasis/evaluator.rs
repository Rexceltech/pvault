//! Core Hoisted Cluster Epistasis Table, Potts/APC Lifecycle, and Construct/WT Evaluation
//! (`pvault_core::epistasis::evaluator`).

use super::batch_eval::{BatchEvalScratch, pct_id_from_counts};
use super::batch_frame::strip_non_homologous_terminal_cassette;
use super::contacts_csr::{EpistasisGatingMode, HoistedColumn3dContacts};
use super::gemme::{
    GemmeDistanceScope, GemmeEpistasisResult, compute_gemme_epistasis_from_bitmasks,
    compute_gemme_epistasis_from_flat_msa_with_scope,
};
use super::indel_3d::{
    DeletionScoreRequest, Indel3dContext, InsertionScoreRequest, is_terminal_idr_attenuated,
    score_deletion_run_boltzmann_with_3d_detail, score_insertion_run_boltzmann_with_3d,
};
use super::indel_hmm::{
    ColumnIndelProfile, ColumnInsertionCounts, IndelDefectKind, IndelRunSpan, ProjectedIndelDefect,
    construct_pos1_from_offset, extract_projected_columns_and_insertions,
    fill_projected_columns_and_insertions_from_pairs, hoist_column_indel_profiles,
    normalize_column_insertion_counts,
};
use super::msa_mi::{
    SampledRowBitmask, compute_apc_marginals_and_weighted_coupled_pairs_from_bitmasks,
    compute_damped_mi_matrix_from_bitmasks, pairwise_epistatic_log2_bits,
};
use super::parent_projection::{
    ParentCentroidProjection, ParentMediatedProjectionMode, ParentMediatedProjectionOutcome,
    ParentMediatedProjectionRequest, project_candidate_via_parent_to_centroid_pairs_into,
    project_explicit_cand_parent_pairs_to_centroid_into,
};
use super::potts::{
    MAX_POTTS_ACTIVE_COLS, PottsColumnScope, PottsDirectCouplingModel, PottsDirectCouplingPair,
    PottsSolveOutcome, PottsSolverBackend, PottsSolverConfig, PottsSolverRegime,
    solve_potts_from_bitmasks, solve_potts_from_flat_msa,
};
use super::types::{
    ConstructFitnessSummary, DeletionFrameScope, EpistasisColIndex, GLOCAL_MIN_DOMAIN_LEN,
    MutationalEffectClass, WtDeltaFitness, compute_pairwise_indel_consistent_identity,
    span0_from_inclusive,
};
use super::{
    EPISTASIS_MARGINAL_SUPPORT_KAPPA, EPISTASIS_PMI_CONTINUITY_TAU, EpistaticFitnessModel,
    FitnessSource, MAX_CONSTRUCT_MUTATED_SITES, MAX_EPISTASIS_SAMPLED_ROWS,
    MIN_BATCH_PARENT_CLADE_BRIDGE_PCT, MIN_EPISTASIS_PAIRWISE_NEFF, NON_GAP_BITMASK_SLOT,
    canonical_aa_index,
};
use crate::search::align_dp::{ParentGotohCheckpointCache, align_query_to_centroid_pairs_into};
use crate::types::{
    CentroidCol, CentroidCol0, ClusterId, Construct, ConstructPos1, FrameProjection,
    PreGotohProjectionKind, Residue, Span0, classify_pre_gotoh_projection,
};

// Preserves intra-module `super::evaluator::*` imports in out-of-scope sibling modules
// (`site_context.rs`, `pvep_wire.rs`, `indel_3d.rs`).
pub(super) use super::types::{
    AlignmentFrameMode, ApcBackgroundState, ApcMiInitMode, BatchDeletionPolicy, BatchRankingMode,
    ColumnEpistasisCoupling, ColumnEpistasisReport, ConstructBatchRankEntry,
    EpistasisCoordinateFrame, HoistedEpistasisBuildInput, attenuate_terminal_idr_deletion,
};
#[cfg(test)]
pub(super) use super::types::{BatchEvalOptions, BatchParentPolicy};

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

/// Compact centroid-relative indel event recorded during [`MutatedSitesScan`] so parent-anchored
/// baseline masking masks deleted/merged parent indels per event without cliffs (`INV-2`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) enum ScoredIndelEvent {
    Deletion {
        start_col: usize,
        end_col: usize,
        penalty_bits: f32,
        terminal_attenuated: bool,
    },
    Insertion {
        left_col: usize,
        right_col: usize,
        penalty_bits: f32,
    },
}

/// Stack-only result from [`retained_parent_indel_baseline_for_cand`] (`INV-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(super) struct MaskedParentIndelBaseline {
    pub(super) retained_indel_bits: f32,
    pub(super) any_masked: bool,
}

/// Computes the retained parent-vs-centroid indel baseline for `cand_at_col` per recorded parent
/// [`ScoredIndelEvent`] (`INV-2`):
/// - Parent `Insertion`: retained iff both flanking columns remain present (`Some`) in `cand`.
/// - Parent `Deletion [start_col..=end_col]`: unconditionally excluded whenever `cand` strictly
///   extends or merges it across either flank inside `active_env`, or when terminal-attenuation
///   status changes; retained only when unchanged or when `cand` reverts interior columns without
///   extending either flank.
#[must_use]
pub(super) fn retained_parent_indel_baseline_for_cand(
    parent_events: &[ScoredIndelEvent],
    parent_at_col: &[Option<Residue>],
    cand_at_col: &[Option<Residue>],
    active_env: Option<Span0<CentroidCol>>,
    deletion_policy: BatchDeletionPolicy,
) -> MaskedParentIndelBaseline {
    if parent_events.is_empty() {
        return MaskedParentIndelBaseline::default();
    }
    let c_len = parent_at_col.len().min(cand_at_col.len());
    let (env_lo, env_hi) = active_env.map_or_else(
        || (0usize, c_len.saturating_sub(1)),
        |env| (env.start_usize(), env.end_usize().saturating_sub(1)),
    );
    let mut retained_indel_bits = 0.0_f32;
    let mut any_masked = false;
    for &ev in parent_events {
        match ev {
            ScoredIndelEvent::Insertion {
                left_col,
                right_col,
                penalty_bits,
            } => {
                let both_flanks_intact = cand_at_col.get(left_col).copied().flatten().is_some()
                    && cand_at_col.get(right_col).copied().flatten().is_some();
                if both_flanks_intact {
                    retained_indel_bits += penalty_bits;
                } else {
                    any_masked = true;
                }
            }
            ScoredIndelEvent::Deletion {
                start_col,
                end_col,
                penalty_bits,
                terminal_attenuated,
            } => {
                if start_col < env_lo || end_col > env_hi {
                    any_masked = true;
                    continue;
                }
                let left_extended = start_col > env_lo
                    && parent_at_col
                        .get(start_col - 1)
                        .copied()
                        .flatten()
                        .is_some()
                    && cand_at_col.get(start_col - 1).copied().flatten().is_none();
                let right_extended = end_col < env_hi
                    && parent_at_col.get(end_col + 1).copied().flatten().is_some()
                    && cand_at_col.get(end_col + 1).copied().flatten().is_none();
                if left_extended || right_extended {
                    any_masked = true;
                    continue;
                }
                let all_deleted_in_cand =
                    (start_col..=end_col).all(|c| cand_at_col.get(c).copied().flatten().is_none());
                if all_deleted_in_cand {
                    let cand_attenuated = active_env.is_some_and(|env| {
                        is_terminal_idr_attenuated(
                            start_col,
                            end_col,
                            env,
                            deletion_policy.parent_folded_core_cols,
                        )
                    });
                    if cand_attenuated == terminal_attenuated {
                        retained_indel_bits += penalty_bits;
                    } else {
                        any_masked = true;
                    }
                } else {
                    // Genuine consensus reversion inside `[start_col..=end_col]` with intact flanks.
                    retained_indel_bits += penalty_bits;
                }
            }
        }
    }
    MaskedParentIndelBaseline {
        retained_indel_bits,
        any_masked,
    }
}

/// Named single-site substitution descriptor (`Copy`, stack-only) shared by Potts pairwise
/// scoring in both `dms_scan.rs` and `batch_eval.rs` (`INV-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct PairwiseEpistasisSite {
    pub(super) col_idx: usize,
    pub(super) ref_aa: Residue,
    pub(super) mut_aa: Residue,
}

/// Per-site MPNN 3D scaling weights for pairwise residual adjustment (`Copy`, stack-only, `INV-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(super) struct PairwiseMpnnSiteWeights {
    pub(super) mapped_3d: bool,
    pub(super) w_base: f32,
    pub(super) w_rebal: f32,
}

/// Stack-only return ADT from [`HoistedClusterEpistasisTable::score_pairwise_epistasis_delta_bits`]
/// (`INV-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(super) struct PairwiseEpistasisScore {
    pub(super) raw_delta_j_bits: f32,
    pub(super) composite_delta_bits: f32,
    pub(super) used_potts: bool,
}

/// Canonical shared composite scaling for Potts pairwise coupling `delta_j_bits` (`INV-1`),
/// delegating to [`super::mpnn_ensemble::compute_pairwise_residual_adjust`] so `dms_scan.rs`
/// and `batch_eval.rs` match identically across `MsaOnly` and `MsaPlusMpnn3d`.
#[inline]
#[must_use]
pub(super) fn scale_pairwise_delta_j_for_composite(
    delta_j_bits: f32,
    total_ref_subs: usize,
    mapped_ref_subs: usize,
    sum_mapped_w_base: f32,
    sum_mapped_w_rebal: f32,
) -> f32 {
    if !delta_j_bits.is_finite() || delta_j_bits == 0.0 {
        return 0.0;
    }
    let sum_mapped_w = if delta_j_bits < 0.0 {
        sum_mapped_w_rebal
    } else {
        sum_mapped_w_base
    };
    let adj = super::mpnn_ensemble::compute_pairwise_residual_adjust(
        delta_j_bits,
        total_ref_subs,
        mapped_ref_subs,
        sum_mapped_w,
    );
    let out = delta_j_bits + adj;
    if out == 0.0 { 0.0 } else { out }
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
    pub(super) indel_delta_e: f32,
    pub(super) indel_events: Vec<ScoredIndelEvent>,
    pub(super) ultraconserved_violations: u16,
    pub(super) worst_single: Option<ProjectedMutatedSite>,
    pub(super) worst_indel: Option<ProjectedIndelDefect>,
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
    pub(super) fn aligned_pct_id(&self) -> f32 {
        let denom = self.alignment_denominator();
        if denom == 0 {
            0.0
        } else {
            f32::from(self.exact_matches) * 100.0 / f32::from(denom)
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub(super) struct PairwiseCycleStats {
    pub(super) c_min: u32,
    pub(super) c_mut_ab: u32,
    pub(super) pmi_mut: f32,
    pub(super) pmi_wt: f32,
    pub(super) pmi_cross_ab: f32,
    pub(super) pmi_cross_ba: f32,
    pub(super) mode_gate: f32,
}

/// Cohesive mutation-scan parameters for [`HoistedClusterEpistasisTable::scan_construct_mutations_into_scratch`].
#[derive(Copy, Clone)]
pub(super) struct ScratchMutationScanParams<'a> {
    pub(super) scope: DeletionFrameScope,
    pub(super) construct_offset_0based: usize,
    pub(super) deletion_policy: BatchDeletionPolicy,
    pub(super) initiator_norm: InitiatorMetNormalization,
    pub(super) parent_cache: Option<&'a ParentGotohCheckpointCache>,
    pub(super) parent_projection: Option<&'a ParentCentroidProjection>,
    pub(super) projection_mode: ParentMediatedProjectionMode,
    pub(super) min_aligned_cols: u16,
    pub(super) parent_at_col: Option<&'a [Option<Residue>]>,
    pub(super) indel_3d_context: Option<Indel3dContext<'a>>,
    pub(super) use_self_as_parent_ref: bool,
    pub(super) explicit_cand_parent_pairs: Option<&'a [(u16, u16)]>,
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

#[derive(Copy, Clone, Default)]
pub(super) struct InitiatorMetNormalization {
    pub(super) enabled: bool,
    pub(super) initiator_col: usize,
    pub(super) ref_initiator_aa: Option<Residue>,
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
    pub fn site_delta_e_parts(&self, col_idx: usize, aa: Residue) -> (f32, f32) {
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
            return Self::zero_mutation_msa_summary(100.0);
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
            return Self::zero_mutation_msa_summary(reference_pct_id);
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
        let mut_proj = FrameProjection::<Construct, CentroidCol>::build(
            construct_residues,
            &self.centroid_residues,
        );
        let mut_projected =
            extract_projected_columns_and_insertions(&mut_proj, construct_residues, c_len, 0);
        let mut_at_col = mut_projected.residues_at_col.as_slice();
        let mut_scan = self.collect_mutated_sites_with_context(
            mut_at_col,
            Some(&mut_projected.construct_pos_at_col),
            &mut_projected.insertions,
            IndelScanContext {
                construct_residues,
                parent_at_col: Some(parent_at_col),
                scope: DeletionFrameScope::SelfGlocal,
                deletion_policy: BatchDeletionPolicy::default(),
                indel_3d,
            },
        );
        let (parent_kept_indep, parent_kept_epi) = self.kept_column_parent_msa_baseline(
            parent_at_col,
            mut_at_col,
            &parent_scan,
            mut_scan.aligned_positions,
        );
        let delta_e_indep = mut_scan.delta_e_indep - parent_kept_indep;
        let delta_e_epistatic = mut_scan.delta_e_epistatic - parent_kept_epi;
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

    #[inline]
    fn zero_mutation_msa_summary(reference_pct_id: f32) -> ConstructFitnessSummary {
        ConstructFitnessSummary {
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
        }
    }

    fn kept_column_parent_msa_baseline(
        &self,
        parent_at_col: &[Option<Residue>],
        mut_at_col: &[Option<Residue>],
        parent_scan: &MutatedSitesScan,
        mut_aligned_positions: u16,
    ) -> (f32, f32) {
        let c_len = parent_at_col.len().min(mut_at_col.len());
        let active_env = if mut_aligned_positions >= GLOCAL_MIN_DOMAIN_LEN {
            let first = mut_at_col[..c_len].iter().position(Option::is_some);
            let last = mut_at_col[..c_len].iter().rposition(Option::is_some);
            first
                .zip(last)
                .and_then(|(lo, hi)| span0_from_inclusive(lo, hi))
        } else {
            (c_len > 0)
                .then(|| span0_from_inclusive(0, c_len - 1))
                .flatten()
        };
        let masked_indel = retained_parent_indel_baseline_for_cand(
            &parent_scan.indel_events,
            parent_at_col,
            mut_at_col,
            active_env,
            BatchDeletionPolicy::default(),
        );
        let has_parent_deletions = parent_at_col
            .iter()
            .zip(mut_at_col.iter())
            .any(|(p, q)| p.is_some() && q.is_none());
        if !has_parent_deletions && !masked_indel.any_masked {
            return (parent_scan.delta_e_indep, parent_scan.delta_e_epistatic);
        }
        let mut kept_indep = masked_indel.retained_indel_bits;
        let mut kept_epi = 0.0_f32;
        for (col_idx, (p_opt, q_opt)) in parent_at_col.iter().zip(mut_at_col.iter()).enumerate() {
            if let (Some(p_aa), Some(_)) = (*p_opt, *q_opt) {
                let (pi, pe) = self.site_delta_e_parts(col_idx, p_aa);
                kept_indep += pi;
                kept_epi += pe;
            }
        }
        (kept_indep, kept_epi)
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
            indel_delta_e: 0.0,
            indel_events: Vec::new(),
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

    pub(super) fn scan_construct_mutations_into_scratch(
        &self,
        construct_residues: &[Residue],
        params: ScratchMutationScanParams<'_>,
        scratch: &mut BatchEvalScratch,
    ) -> MutatedSitesScan {
        let c_len = self.centroid_residues.len();
        let mut projected_via_parent = false;
        if let Some(parent_proj) = params.parent_projection {
            let outcome = if let Some(explicit_pairs) = params.explicit_cand_parent_pairs {
                project_explicit_cand_parent_pairs_to_centroid_into(
                    parent_proj,
                    explicit_pairs,
                    &mut scratch.pairs_buf,
                )
            } else {
                project_candidate_via_parent_to_centroid_pairs_into(
                    ParentMediatedProjectionRequest {
                        cand_slice: construct_residues,
                        parent: parent_proj,
                        mode: params.projection_mode,
                        min_aligned_cols: params.min_aligned_cols,
                    },
                    &mut scratch.aligner,
                    &mut scratch.cand_parent_pairs_buf,
                    &mut scratch.pairs_buf,
                )
            };
            match outcome {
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
            return Self::exact_identity_scan(self.centroid_residues.len());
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
            indel_delta_e: 0.0,
            indel_events: Vec::new(),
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
            indel_delta_e: 0.0,
            indel_events: Vec::new(),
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
        let active_env_pair = glocal_bounds.unwrap_or((0, c_len - 1));
        let Some(active_env) = span0_from_inclusive(active_env_pair.0, active_env_pair.1) else {
            return;
        };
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
            let run_score = score_deletion_run_boltzmann_with_3d_detail(&DeletionScoreRequest {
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
            scan.indel_events.push(ScoredIndelEvent::Deletion {
                start_col: scored_start,
                end_col: scored_end,
                penalty_bits: run_score.penalty_bits,
                terminal_attenuated: run_score.terminal_attenuated,
            });
            self.record_deletion_run_metrics(
                scored_start,
                scored_end,
                run_score.penalty_bits,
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
        scan.indel_delta_e += penalty;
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
            scan.indel_delta_e += penalty;
            scan.indel_events.push(ScoredIndelEvent::Insertion {
                left_col: span.left_col,
                right_col: span.right_col,
                penalty_bits: penalty,
            });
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

    /// Canonical single-source-of-truth pairwise epistasis primitive shared by `dms_scan.rs`
    /// and `batch_eval.rs` (`INV-1`).
    ///
    /// Returns `Some(PairwiseEpistasisScore)` backed by `PottsDirectCouplingModel::shrunk_multi_mutant_delta_j_bits`
    /// and [`scale_pairwise_delta_j_for_composite`] whenever [`Self::potts_model`] is solved;
    /// returns `None` when Potts is absent/unsolved so callers fall back cleanly to Horovitz–Fersht
    /// 4-state PMI (`dms_scan.rs`) or additive scoring (`batch_eval.rs`).
    #[inline]
    #[must_use]
    pub(super) fn score_pairwise_epistasis_delta_bits(
        &self,
        site_a: PairwiseEpistasisSite,
        site_b: PairwiseEpistasisSite,
        mpnn_a: PairwiseMpnnSiteWeights,
        mpnn_b: PairwiseMpnnSiteWeights,
    ) -> Option<PairwiseEpistasisScore> {
        let (raw_delta_j, used_potts) = if let Some(potts) = self.potts_model() {
            let delta = potts.shrunk_multi_mutant_delta_j_bits(&[
                (site_a.col_idx, site_a.ref_aa, site_a.mut_aa),
                (site_b.col_idx, site_b.ref_aa, site_b.mut_aa),
            ]);
            (delta, true)
        } else {
            let stats = self.pairwise_cycle_stats(
                site_a.col_idx,
                site_a.ref_aa,
                site_a.mut_aa,
                site_b.col_idx,
                site_b.ref_aa,
                site_b.mut_aa,
            )?;
            let delta = Self::double_mutant_synergy_from_cycle(
                stats.c_min,
                stats.pmi_mut,
                stats.pmi_wt,
                stats.pmi_cross_ab,
                stats.pmi_cross_ba,
                stats.mode_gate,
            );
            (delta, false)
        };
        let raw_delta_j_bits = if raw_delta_j.is_finite() {
            if raw_delta_j == 0.0 { 0.0 } else { raw_delta_j }
        } else {
            0.0
        };
        let mapped_ref_subs = usize::from(mpnn_a.mapped_3d) + usize::from(mpnn_b.mapped_3d);
        let composite_delta_bits = scale_pairwise_delta_j_for_composite(
            raw_delta_j_bits,
            2,
            mapped_ref_subs,
            mpnn_a.w_base + mpnn_b.w_base,
            mpnn_a.w_rebal + mpnn_b.w_rebal,
        );
        Some(PairwiseEpistasisScore {
            raw_delta_j_bits,
            composite_delta_bits,
            used_potts,
        })
    }

    #[inline]
    pub(super) fn pairwise_cycle_stats(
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
    pub(super) fn column_pair_mode_gate(&self, col_a: usize, col_b: usize) -> f32 {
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
    pub(super) fn double_mutant_synergy_from_cycle(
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

#[cfg(test)]
mod wave_d2_glocal_tests {
    use super::super::*;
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
                            .delta_e_epistatic
                            .expect("delta_e_epistatic")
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

    fn assert_disulfide_flagged_entry_parity(
        lbl: &str,
        a: &ConstructBatchRankEntry,
        b: &ConstructBatchRankEntry,
    ) {
        use crate::epistasis::types::{
            DISULFIDE_BREAK_MAX_COMPOSITE_BITS, apply_3d_disulfide_break_penalty,
        };
        assert_eq!(
            b.breaks_3d_disulfide,
            matches!(lbl, "C10A" | "C10A_C30A" | "delC10"),
            "breaks_3d_disulfide on {lbl}"
        );
        if b.breaks_3d_disulfide {
            let raw = a.composite_score.expect("plain score");
            let penalized = b.composite_score.expect("flagged score");
            let expected = apply_3d_disulfide_break_penalty(raw);
            assert!(
                (penalized - expected).abs() < 1e-5
                    && penalized <= DISULFIDE_BREAK_MAX_COMPOSITE_BITS,
                "disulfide-breaking {lbl}: expected {expected}, got {penalized}"
            );
            assert_eq!(b.effect_class, Some(MutationalEffectClass::Destabilizing3d));
            assert!(
                b.top_defect
                    .as_deref()
                    .is_some_and(|td| td.contains("SS-break")),
                "disulfide-breaking {lbl} top_defect must report SS-break: {:?}",
                b.top_defect
            );
        } else {
            assert_eq!(
                a.composite_score.map(f32::to_bits),
                b.composite_score.map(f32::to_bits),
                "non-disulfide {lbl} must have ZERO score drift"
            );
        }
    }

    #[test]
    fn chainsaw_tier3_disulfide_penalty_monotonicity_and_multi_mutant_mode() {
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
            assert_disulfide_flagged_entry_parity(lbl, a, b);
        }
        for pair in flagged_res.entries.windows(2) {
            if let (Some(hi), Some(lo)) = (pair[0].composite_score, pair[1].composite_score) {
                assert!(
                    hi >= lo,
                    "leaderboard must be strictly monotonic in composite_score DESC: {:?} vs {:?}",
                    pair[0],
                    pair[1]
                );
            }
        }
        assert_eq!(flagged_res.entries[0].construct_label, "WT");
        let y5a_rank = flagged_res
            .entries
            .iter()
            .find(|e| e.construct_label == "Y5A")
            .expect("Y5A")
            .rank;
        let c10a_rank = flagged_res
            .entries
            .iter()
            .find(|e| e.construct_label == "C10A")
            .expect("C10A")
            .rank;
        assert!(y5a_rank < c10a_rank);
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
}
