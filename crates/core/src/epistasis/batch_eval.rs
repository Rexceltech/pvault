//! Hoisted Construct Batch Evaluation, Parent Anchoring, and Shared Leaderboard Assembly
//! (`pvault_core::epistasis::batch_eval`).

use super::batch_frame::{
    CandFrameSlices, ParentConstructFrame, analyze_parent_anchored_construct_diff,
    strip_non_homologous_terminal_cassette_detailed,
};
use super::dms_scan::DmsSiteFusion;
use super::evaluator::{
    HoistedClusterEpistasisTable, InitiatorMetNormalization, ScoredIndelEvent,
    ScratchMutationScanParams, retained_parent_indel_baseline_for_cand,
    scale_pairwise_delta_j_for_composite,
};
use super::indel_3d::Indel3dContext;
use super::indel_hmm::IndelRunSpan;
use super::mpnn_ensemble::{
    BatchMpnnContext, MpnnRelativeDdg, SiteFusionBaseline, mpnn_relative_ddg,
};
use super::mutation_spec::ExplicitParentEditAlignment;
use super::parent_projection::{ParentCentroidProjection, ParentMediatedProjectionMode};
use super::parsers::{
    DisulfideBreakSite, PrimaryEditCandidate, parse_labeled_construct_sequence_tolerant_into,
};
use super::potts::{MAX_POTTS_ACTIVE_COLS, PottsDirectCouplingModel};
use super::site_context::{
    BatchEvalResult, BatchLeaderboardMeta, BatchMpnn3dStatus, BatchMultiMutantMode,
    BatchOutlierKind, BatchVariantStatus, PerResidue3dSiteTrack, Site1dFlags,
    events_break_3d_disulfide_aligned, events_hit_site_flag_aligned,
    format_bounded_site_context_aligned,
};
use super::types::DisulfideRedoxState;
use super::types::{
    BatchDeletionPolicy, BatchEvalOptions, BatchPairwiseEpistasisMode, BatchParentPolicy,
    BatchRankingMode, ConstructBatchRankEntry, DISULFIDE_BREAK_MAX_COMPOSITE_BITS,
    DeletionFrameScope, EffectClassStructuralGuards, GLOCAL_MIN_DOMAIN_LEN, MutationalEffectClass,
    MutationalEffectClassInput, TerminalCassetteStripResult, apply_3d_disulfide_break_penalty,
    span0_from_inclusive,
};
use super::{
    FitnessSource, MAX_CONSTRUCT_BATCH_SIZE, MIN_BATCH_CLADE_HOMOLOGY_PCT,
    MIN_BATCH_PARENT_CLADE_BRIDGE_PCT, MIN_BATCH_PARENT_IDENTITY_PCT, canonical_aa_index,
};
use crate::search::align_dp::{AlignerScratch, ParentGotohCheckpointCache};
use crate::types::{CentroidCol, ConstructPos1, Residue, Span0};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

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

/// Per-column parent anchor baseline contribution (`16 B`, `INV-2`, `Bug 1.7`) hoisted once so
/// candidates deleting parent columns subtract only the kept-column parent baseline over
/// $C_{\text{kept}}$ rather than receiving phantom credit for deleted non-centroid parent sites.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct ParentColBaseline {
    pure_indep: f32,
    eff_epi: f32,
    fused: f32,
    mpnn_raw_nats: f32,
}

const _: () = assert!(core::mem::size_of::<ParentColBaseline>() == 16);

/// Unified post-anchor Potts pairwise contribution for a `ParentAnchored` multi-mutant candidate
/// (`12 B`, `INV-3`, `Gap 2.1`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct CandidatePottsContribution {
    delta_j_bits: f32,
    composite_delta_bits: f32,
    evaluated_multi_sub: bool,
}

struct EvaluatedBatchParent {
    at_col: Vec<Option<Residue>>,
    pure_msa_indep: f32,
    effective_msa_epi: f32,
    fused_total: f32,
    mpnn_raw_nats: Option<f32>,
    indel_indep_bits: f32,
    indel_events: Vec<ScoredIndelEvent>,
    col_baselines: Vec<ParentColBaseline>,
}

/// Fused single-site defect delta paired with whether 3D MPNN scored the column (`Copy`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(super) struct FusedSingleSiteDefect {
    pub(super) delta_bits: f32,
    pub(super) has_3d_site: bool,
}

/// Resolved candidate cargo slice paired with whether explicit parent edit pairs were rebased.
#[derive(Copy, Clone, Debug)]
struct ResolvedCandidateCargo<'r> {
    stripped: TerminalCassetteStripResult<'r>,
    has_explicit_pairs: bool,
}

/// Resolved ranking MPNN and 3D site track context for leaderboard assembly.
#[derive(Copy, Clone)]
struct ResolvedRankContext<'a> {
    mpnn_context: Option<BatchMpnnContext<'a>>,
    site_track: Option<&'a PerResidue3dSiteTrack>,
}

/// Single `ParentAnchored` entry assembly outcome paired with whether Potts evaluated `>= 2` subs.
struct BuiltParentAnchoredEntry {
    entry: ConstructBatchRankEntry,
    evaluated_potts_multi_sub: bool,
}

/// Full leaderboard entry vector paired with whether Potts multi-mutant coupling fired.
struct RankedBatchEntries {
    entries: Vec<ConstructBatchRankEntry>,
    any_potts_multi_sub: bool,
}

/// Test-only named readout for `adjust_batch_scores_with_mpnn`.
#[cfg(test)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct TestMpnnAdjustedScores {
    pub(super) adj_indep: f32,
    pub(super) adj_epi: f32,
    pub(super) mpnn_raw_nats: f32,
}

#[derive(Copy, Clone, Debug)]
struct ResolvedExpressedCargoFrame {
    expressed_len: usize,
    cargo_offset0_in_expressed: usize,
    parent_raw_offset0_in_expressed: usize,
    uses_expressed_wrapper: bool,
}

#[inline]
fn resolve_expressed_cargo_frame(
    parent_raw_residues: Option<&[Residue]>,
    parent_stripped: Option<TerminalCassetteStripResult<'_>>,
    expressed_parent_residues: Option<&[Residue]>,
) -> ResolvedExpressedCargoFrame {
    let (Some(p_raw), Some(p_strip)) = (parent_raw_residues, parent_stripped) else {
        return ResolvedExpressedCargoFrame {
            expressed_len: 0,
            cargo_offset0_in_expressed: 0,
            parent_raw_offset0_in_expressed: 0,
            uses_expressed_wrapper: false,
        };
    };
    if !p_strip.stripped_n_cassette
        && !p_strip.stripped_c_cassette
        && let Some(exp) = expressed_parent_residues
        && exp.len() > p_raw.len()
        && let Some(exp_offset0) = exp.windows(p_raw.len()).position(|w| w == p_raw)
    {
        return ResolvedExpressedCargoFrame {
            expressed_len: exp.len(),
            cargo_offset0_in_expressed: exp_offset0.saturating_add(p_strip.offset0),
            parent_raw_offset0_in_expressed: exp_offset0,
            uses_expressed_wrapper: true,
        };
    }
    ResolvedExpressedCargoFrame {
        expressed_len: p_raw.len(),
        cargo_offset0_in_expressed: p_strip.offset0,
        parent_raw_offset0_in_expressed: 0,
        uses_expressed_wrapper: false,
    }
}

/// Minimum batch size before fanning out across native Rayon workers (`INV-BATCH-EVAL-FASTPATH-3`).
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_BATCH_THRESHOLD: usize = 16;

/// Reusable per-worker workspace eliminating per-variant Gotoh DP and projection heap churn
/// during high-throughput batch evaluation (`INV-BATCH-EVAL-FASTPATH-2`).
#[derive(Clone, Debug, Default)]
pub struct BatchEvalScratch {
    pub(super) aligner: AlignerScratch,
    pub(super) residues_buf: Vec<Residue>,
    pub(super) pairs_buf: Vec<(u16, u16)>,
    pub(super) cand_parent_pairs_buf: Vec<(u16, u16)>,
    pub(super) at_col_buf: Vec<Option<Residue>>,
    pub(super) pos_at_col_buf: Vec<Option<ConstructPos1>>,
    pub(super) insertions_buf: Vec<IndelRunSpan>,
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
    parent_expressed_frame: ResolvedExpressedCargoFrame,
    parent_gotoh_cache: Option<ParentGotohCheckpointCache>,
    mpnn_context: Option<BatchMpnnContext<'a>>,
    indel_3d_context: Option<Indel3dContext<'a>>,
    hoisted_mpnn_coeffs: Option<Vec<SiteFusionBaseline>>,
    site_track: Option<&'a PerResidue3dSiteTrack>,
    expressed_parent_residues: Option<&'a [Residue]>,
    invalid_entry_indices: &'a [usize],
    potts_model: Option<&'a PottsDirectCouplingModel>,
    explicit_edits: Option<&'a [ExplicitParentEditAlignment]>,
    disulfide_redox: DisulfideRedoxState,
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
        allow_explicit_edits: bool,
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
            parent_expressed_frame: self.parent_expressed_frame,
            parent_gotoh_cache: self.parent_gotoh_cache.as_ref().or(batch_parent_cache),
            mpnn_context: self.mpnn_context,
            indel_3d_context: self.indel_3d_context,
            hoisted_mpnn_coeffs: self.hoisted_mpnn_coeffs.as_deref(),
            invalid_entry_indices: self.invalid_entry_indices,
            explicit_edits: allow_explicit_edits
                .then_some(self.explicit_edits)
                .flatten(),
            initiator_col: self.initiator_col,
            ref_initiator_aa: self.ref_initiator_aa,
        }
    }

    fn resolve_auto_anchor_baselines(
        &self,
        ranking_mode: BatchRankingMode,
        raw_candidates: &[EvaluatedBatchCandidate],
        auto_anchor_cand_idx: Option<usize>,
    ) -> Option<AutoAnchorBaseline> {
        if ranking_mode != BatchRankingMode::ParentAnchored || self.validated_parent.is_some() {
            return None;
        }
        let anchor_cand = auto_anchor_cand_idx.and_then(|i| raw_candidates.get(i))?;
        let any_deletes_anchor = raw_candidates.iter().any(|c| {
            c.outlier_kind.is_none() && has_deleted_parent_col(&c.at_col, &anchor_cand.at_col)
        });
        let col_baselines = if any_deletes_anchor {
            self.table.compute_anchor_col_baselines(
                &anchor_cand.at_col,
                false,
                self.mpnn_context,
                self.hoisted_mpnn_coeffs.as_deref(),
            )
        } else {
            Vec::new()
        };
        Some(AutoAnchorBaseline {
            at_col: anchor_cand.at_col.clone(),
            col_baselines,
            indel_indep_bits: anchor_cand.indel_indep_bits,
            indel_events: anchor_cand.indel_events.clone(),
        })
    }

    #[inline]
    fn active_env_span(&self) -> Option<Span0<CentroidCol>> {
        let c_len = self.table.centroid_residues.len();
        if c_len == 0 {
            return None;
        }
        match self.scope {
            DeletionFrameScope::FixedReferenceEnvelope(lo, hi) => {
                span0_from_inclusive(lo.min(c_len - 1), hi.min(c_len - 1))
            }
            DeletionFrameScope::Global | DeletionFrameScope::SelfGlocal => {
                span0_from_inclusive(0, c_len - 1)
            }
        }
    }

    /// Evaluates a bounded batch (`1..=MAX_CONSTRUCT_BATCH_SIZE`) with deterministic leaderboard
    /// ordering, bit-identical to [`HoistedClusterEpistasisTable::evaluate_construct_batch_with_options`].
    pub fn evaluate_batch(&self, construct_seqs: &[String]) -> anyhow::Result<BatchEvalResult> {
        validate_batch_construct_seqs(construct_seqs)?;
        let aligned_explicit_edits = self
            .explicit_edits
            .filter(|edits| edits.len() == construct_seqs.len());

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

        let batch_ctx = self.candidate_eval_ctx(
            auto_parent_cache.as_ref(),
            auto_parent_projection.as_ref(),
            aligned_explicit_edits.is_some(),
        );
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
        let auto_anchor_mask =
            self.resolve_auto_anchor_baselines(ranking_mode, &raw_candidates, auto_anchor_cand_idx);
        let anchor_mask_ctx = build_anchor_mask_ctx(
            parent_ref,
            auto_anchor_mask.as_ref(),
            self.active_env_span(),
            self.deletion_policy,
        );
        let parent_frame = self.build_parent_construct_frame(
            ranking_mode,
            auto_anchor_raw_owned.as_deref(),
            auto_parent_projection.as_ref(),
        );
        let rank_surfaces = self.resolve_rank_mpnn_and_site_track(auto_anchor_raw_owned.is_some());
        let expressed_parent_mono_da =
            self.resolve_expressed_parent_mono_da(ranking_mode, auto_anchor_raw_owned.as_deref());
        let rank_ctx = BatchRankBuildCtx {
            ranking_mode,
            anchor,
            auto_anchor_cand_idx,
            parent_frame: parent_frame.as_ref(),
            mpnn_context: rank_surfaces.mpnn_context,
            hoisted_mpnn_coeffs: self.hoisted_mpnn_coeffs.as_deref(),
            site_track: rank_surfaces.site_track,
            expressed_parent_mono_da,
            disulfide_redox: self.disulfide_redox,
            anchor_mask: anchor_mask_ctx,
            potts_model: (ranking_mode == BatchRankingMode::ParentAnchored)
                .then_some(self.potts_model)
                .flatten(),
            explicit_edits: aligned_explicit_edits,
        };
        let ranked = build_ranked_batch_entries(self.table, raw_candidates, &rank_ctx);
        let mut entries = ranked.entries;
        sort_and_rank_batch_entries(&mut entries);
        let multi_mutant_mode =
            detect_batch_multi_mutant_mode(&entries, ranked.any_potts_multi_sub);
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
    ) -> ResolvedRankContext<'_> {
        // When `parent_frame` was auto-built from `construct_seqs[0]` (`parent_raw_residues` was
        // absent), `ref_to_mpnn_atom` and `site_track` were built against a different reference
        // frame (centroid or rejected contextual parent), so drop them to prevent cross-frame
        // indexing on overhang sites.
        if auto_built_from_first {
            ResolvedRankContext {
                mpnn_context: self.mpnn_context.map(|mut m| {
                    m.ref_to_mpnn_atom = None;
                    m
                }),
                site_track: None,
            }
        } else {
            ResolvedRankContext {
                mpnn_context: self.mpnn_context,
                site_track: self.site_track,
            }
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
            if self.parent_expressed_frame.uses_expressed_wrapper
                && let Some(exp) = self.expressed_parent_residues
            {
                let exp_offset0 = self.parent_expressed_frame.parent_raw_offset0_in_expressed;
                return Some(
                    ParentConstructFrame::from_pairs(
                        exp,
                        p_strip.slice,
                        self.parent_expressed_frame.cargo_offset0_in_expressed,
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
    /// exact input index order into `out_scores` with zero per-variant `at_col`/`primary_edit` retention.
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
        let allow_explicit_edits = self
            .explicit_edits
            .is_some_and(|edits| edits.len() == seqs.len());
        let ctx = self.candidate_eval_ctx(None, None, allow_explicit_edits);
        let active_env = self.active_env_span();
        let has_disulfide_sites = self.site_track.is_some_and(|t| {
            t.entries
                .iter()
                .any(|e| e.flags.contains(Site1dFlags::DISULFIDE))
        });
        let forced_parent_frame = has_disulfide_sites
            .then(|| {
                self.build_parent_construct_frame(BatchRankingMode::ParentAnchored, None, None)
            })
            .flatten();

        let stream_ctx = ForcedParentStreamCtx {
            eval_ctx: &ctx,
            parent,
            anchor,
            active_env,
            parent_frame: forced_parent_frame.as_ref(),
        };

        #[cfg(not(target_arch = "wasm32"))]
        let chunk_scores: Vec<f64> = if seqs.len() >= PARALLEL_BATCH_THRESHOLD {
            seqs.par_iter()
                .enumerate()
                .map_init(BatchEvalScratch::new, |scratch, (idx, raw_entry)| {
                    self.score_single_forced_parent_entry(idx, raw_entry, stream_ctx, scratch)
                })
                .collect::<anyhow::Result<Vec<f64>>>()?
        } else {
            let mut scratch = BatchEvalScratch::new();
            let mut scores = Vec::with_capacity(seqs.len());
            for (idx, raw_entry) in seqs.iter().enumerate() {
                scores.push(self.score_single_forced_parent_entry(
                    idx,
                    raw_entry,
                    stream_ctx,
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
                    stream_ctx,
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
        stream: ForcedParentStreamCtx<'_>,
        scratch: &mut BatchEvalScratch,
    ) -> anyhow::Result<f64> {
        let _ = parse_labeled_construct_sequence_tolerant_into(
            raw_entry,
            idx,
            &mut scratch.residues_buf,
        )?;
        let residues = core::mem::take(&mut scratch.residues_buf);
        let outcome =
            self.table
                .evaluate_batch_candidate_core(idx, &residues, stream.eval_ctx, scratch);
        let score = match outcome.outlier_kind {
            Some(kind) if kind.is_degenerate_zero_score() => 0.0,
            Some(_) => {
                let pos_anchor = if stream.anchor.fused_total > 0.0 {
                    stream.anchor.fused_total
                } else {
                    0.0
                };
                outcome.fused_total - pos_anchor
            }
            None => {
                let masked = masked_anchor_for_cand(
                    &scratch.at_col_buf,
                    BatchAnchorMaskCtx {
                        anchor_at_col: Some(stream.parent.at_col.as_slice()),
                        col_baselines: stream.parent.col_baselines.as_slice(),
                        indel_indep_bits: stream.parent.indel_indep_bits,
                        indel_events: stream.parent.indel_events.as_slice(),
                        active_env: stream.active_env,
                        deletion_policy: self.deletion_policy,
                    },
                    stream.anchor,
                );
                let potts_comp_delta = self.potts_model.map_or(0.0, |potts| {
                    self.table
                        .evaluate_batch_candidate_potts(
                            potts,
                            &scratch.at_col_buf,
                            &stream.parent.at_col,
                            self.mpnn_context,
                            self.hoisted_mpnn_coeffs.as_deref(),
                        )
                        .composite_delta_bits
                });
                let mut raw_score = clean_zero_f32(
                    (outcome.fused_total - masked.anchor.fused_total) + potts_comp_delta,
                );
                if let (Some(track), Some(frame)) = (self.site_track, stream.parent_frame) {
                    let s_end = outcome
                        .stripped_offset0
                        .saturating_add(outcome.stripped_len)
                        .min(residues.len());
                    let stripped_slice = residues
                        .get(outcome.stripped_offset0..s_end)
                        .unwrap_or(&residues);
                    let explicit_alignment = stream
                        .eval_ctx
                        .explicit_edits
                        .and_then(|edits| edits.get(idx))
                        .filter(|e| e.matches_lengths(frame.raw.len(), residues.len()));
                    let diff = analyze_parent_anchored_construct_diff(
                        self.table,
                        CandFrameSlices {
                            raw: &residues,
                            stripped: stripped_slice,
                            stripped_offset0: outcome.stripped_offset0,
                            stripped_n: outcome.stripped_n_cassette,
                            stripped_c: outcome.stripped_c_cassette,
                            rel_indel_delta: clean_zero_f32(
                                outcome.indel_indep_bits - masked.retained_indel_bits,
                            ),
                            explicit_alignment,
                        },
                        frame,
                        self.mpnn_context,
                        Some(track),
                    );
                    if diff.mutated_sites > 0
                        && events_break_3d_disulfide_aligned(
                            track,
                            &diff.events,
                            frame.raw.len(),
                            frame.strip_offset0,
                            frame.stripped.len(),
                        )
                    {
                        raw_score = clean_zero_f32(apply_3d_disulfide_break_penalty(raw_score));
                    }
                }
                raw_score
            }
        };
        scratch.residues_buf = residues;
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

#[derive(Copy, Clone)]
struct ForcedParentStreamCtx<'a> {
    eval_ctx: &'a BatchCandidateEvalCtx<'a>,
    parent: &'a EvaluatedBatchParent,
    anchor: BatchScoreAnchor,
    active_env: Option<Span0<CentroidCol>>,
    parent_frame: Option<&'a ParentConstructFrame<'a>>,
}

/// Cohesive resolved parent state returned by [`HoistedClusterEpistasisTable::resolve_batch_parent_and_envelope`].
struct ResolvedBatchParent<'a> {
    validated_parent: Option<EvaluatedBatchParent>,
    parent_projection: Option<ParentCentroidProjection>,
    parent_raw_residues: Option<&'a [Residue]>,
    parent_stripped: Option<TerminalCassetteStripResult<'a>>,
    effective_policy: BatchParentPolicy<'a>,
    effective_env: Option<Span0<CentroidCol>>,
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
    indel_indep_bits: f32,
    indel_events: Vec<ScoredIndelEvent>,
    ultraconserved_violations: u16,
    outlier_kind: Option<BatchOutlierKind>,
    stripped_offset0: usize,
    stripped_len: usize,
    stripped_n_cassette: bool,
    stripped_c_cassette: bool,
    primary_edit: Option<PrimaryEditCandidate>,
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
    parent_expressed_frame: ResolvedExpressedCargoFrame,
    parent_gotoh_cache: Option<&'a ParentGotohCheckpointCache>,
    mpnn_context: Option<BatchMpnnContext<'a>>,
    indel_3d_context: Option<Indel3dContext<'a>>,
    hoisted_mpnn_coeffs: Option<&'a [SiteFusionBaseline]>,
    invalid_entry_indices: &'a [usize],
    explicit_edits: Option<&'a [ExplicitParentEditAlignment]>,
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
    indel_indep_bits: f32,
    indel_events: Vec<ScoredIndelEvent>,
    ultraconserved_violations: u16,
    outlier_kind: Option<BatchOutlierKind>,
    primary_edit: Option<PrimaryEditCandidate>,
}

impl HoistedClusterEpistasisTable {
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
    /// optional fixed primary-construct `reference_envelope` (`Span0<CentroidCol>`,
    /// `INV-D2-GLOCAL-HMM-AND-CORE-DEL-7`, `INV-W3A-3`).
    pub fn evaluate_construct_batch_with_reference_envelope(
        &self,
        construct_seqs: &[String],
        reference_envelope: Option<Span0<CentroidCol>>,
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
            Some(env) if env.len() >= usize::from(GLOCAL_MIN_DOMAIN_LEN) => (
                DeletionFrameScope::FixedReferenceEnvelope(
                    env.start_usize(),
                    env.end_usize().saturating_sub(1),
                ),
                env.len(),
            ),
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
        let parent_expressed_frame = resolve_expressed_cargo_frame(
            parent_raw_residues,
            parent_stripped,
            opts.expressed_parent_residues,
        );
        let potts_model = match opts.pairwise_epistasis {
            BatchPairwiseEpistasisMode::PottsPairwise => self.potts_model(),
            BatchPairwiseEpistasisMode::Disabled => None,
        };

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
            parent_expressed_frame,
            parent_gotoh_cache,
            mpnn_context: opts.mpnn_context,
            indel_3d_context: opts.indel_3d_context,
            hoisted_mpnn_coeffs,
            site_track: opts.site_track,
            expressed_parent_residues: opts.expressed_parent_residues,
            invalid_entry_indices: opts.invalid_entry_indices,
            potts_model,
            explicit_edits: opts.explicit_edits,
            disulfide_redox: opts.disulfide_redox,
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

    fn resolved_auto_parent<'a>(
        effective_env: Option<Span0<CentroidCol>>,
    ) -> ResolvedBatchParent<'a> {
        ResolvedBatchParent {
            validated_parent: None,
            parent_projection: None,
            parent_raw_residues: None,
            parent_stripped: None,
            effective_policy: BatchParentPolicy::Auto,
            effective_env,
        }
    }

    fn resolve_batch_parent_and_envelope<'a>(
        &self,
        opts: &BatchEvalOptions<'a>,
        min_aligned_cols_global: u16,
        hoisted_mpnn_coeffs: Option<&[SiteFusionBaseline]>,
    ) -> ResolvedBatchParent<'a> {
        let parent_residues = match opts.parent_policy {
            BatchParentPolicy::Auto => return Self::resolved_auto_parent(opts.reference_envelope),
            BatchParentPolicy::ContextualParent(r) | BatchParentPolicy::ForcedVariantParent(r) => r,
        };
        let preliminary_scope = match opts.reference_envelope {
            Some(env) if env.len() >= usize::from(GLOCAL_MIN_DOMAIN_LEN) => {
                DeletionFrameScope::FixedReferenceEnvelope(
                    env.start_usize(),
                    env.end_usize().saturating_sub(1),
                )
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
                explicit_cand_parent_pairs: None,
            },
            &mut scratch,
        );
        let at_col = scratch.at_col_buf;
        let is_clade_valid = scan.aligned_positions >= min_aligned_cols_global
            && scan.aligned_pct_id() >= MIN_BATCH_PARENT_CLADE_BRIDGE_PCT;
        if !is_clade_valid {
            // Clade-invalid explicit parent: reject anchor, discard any derived envelope so
            // truncation decoys cannot evade Global Durbin deletion penalties, and fall back to Auto.
            return Self::resolved_auto_parent(None);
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
        let col_baselines = self.compute_anchor_col_baselines(
            &at_col,
            true,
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
                indel_indep_bits: scan.indel_delta_e,
                indel_events: scan.indel_events,
                col_baselines,
            }),
            parent_projection,
            parent_raw_residues: Some(parent_residues),
            parent_stripped: Some(stripped),
            effective_policy: opts.parent_policy,
            effective_env: opts.reference_envelope,
        }
    }

    fn compute_anchor_col_baselines(
        &self,
        anchor_at_col: &[Option<Residue>],
        use_self_as_parent_ref: bool,
        mpnn_context: Option<BatchMpnnContext<'_>>,
        hoisted_coeffs: Option<&[SiteFusionBaseline]>,
    ) -> Vec<ParentColBaseline> {
        let len = self.centroid_residues.len().min(anchor_at_col.len());
        let mut out = vec![ParentColBaseline::default(); len];
        let mut any_nonzero = false;
        let mpnn_inp = mpnn_context.map(|mpnn| BatchMpnnAdjustInput {
            at_col: anchor_at_col,
            parent_at_col: use_self_as_parent_ref.then_some(anchor_at_col),
            raw_indep: 0.0,
            raw_epistatic: 0.0,
            mpnn,
            hoisted_coeffs,
        });
        for (col_idx, slot) in out.iter_mut().enumerate() {
            let Some(aa) = anchor_at_col[col_idx] else {
                continue;
            };
            let cent_aa = self.centroid_residues[col_idx];
            let (di, de) = if aa == cent_aa {
                (0.0, 0.0)
            } else {
                let (pi, pe) = self.site_delta_e_parts(col_idx, aa);
                (
                    if pi.is_finite() { pi } else { 0.0 },
                    if pe.is_finite() { pe } else { 0.0 },
                )
            };
            if let Some(ref inp) = mpnn_inp {
                let mut col_acc = BatchMpnnAdjustAccum::default();
                self.accumulate_batch_mpnn_column(inp, col_idx, aa, &mut col_acc);
                let eff_epi = de - col_acc.zero_gated_site_epi;
                let fused = (di + col_acc.indep_adjust) + (de + col_acc.epi_site_adjust);
                let mpnn_raw_nats = if col_acc.mpnn_poisoned || !col_acc.mpnn_raw_nats.is_finite() {
                    0.0
                } else {
                    col_acc.mpnn_raw_nats
                };
                *slot = ParentColBaseline {
                    pure_indep: di,
                    eff_epi: if eff_epi.is_finite() { eff_epi } else { 0.0 },
                    fused: if fused.is_finite() { fused } else { 0.0 },
                    mpnn_raw_nats,
                };
            } else {
                *slot = ParentColBaseline {
                    pure_indep: di,
                    eff_epi: de,
                    fused: di + de,
                    mpnn_raw_nats: 0.0,
                };
            }
            if slot.pure_indep != 0.0
                || slot.eff_epi != 0.0
                || slot.fused != 0.0
                || slot.mpnn_raw_nats != 0.0
            {
                any_nonzero = true;
            }
        }
        if any_nonzero { out } else { Vec::new() }
    }

    fn evaluate_batch_candidate_potts(
        &self,
        potts: &PottsDirectCouplingModel,
        cand_at_col: &[Option<Residue>],
        anchor_at_col: &[Option<Residue>],
        mpnn_context: Option<BatchMpnnContext<'_>>,
        hoisted_coeffs: Option<&[SiteFusionBaseline]>,
    ) -> CandidatePottsContribution {
        let len = self
            .centroid_residues
            .len()
            .min(cand_at_col.len())
            .min(anchor_at_col.len());
        let mut active_subs: [(usize, Residue, Residue); MAX_POTTS_ACTIVE_COLS] =
            [(0, Residue::A, Residue::A); MAX_POTTS_ACTIVE_COLS];
        let mut n_active_subs = 0usize;
        let mut total_ref_subs = 0usize;
        let mut mapped_ref_subs = 0usize;
        let mut sum_mapped_w_base = 0.0_f32;
        let mut sum_mapped_w_rebal = 0.0_f32;

        for col_idx in 0..len {
            let (Some(cand_aa), Some(anchor_aa)) = (cand_at_col[col_idx], anchor_at_col[col_idx])
            else {
                continue;
            };
            if cand_aa == anchor_aa
                || canonical_aa_index(anchor_aa).is_none()
                || canonical_aa_index(cand_aa).is_none()
            {
                continue;
            }
            total_ref_subs += 1;
            if potts.active_slot(col_idx).is_some() && n_active_subs < MAX_POTTS_ACTIVE_COLS {
                active_subs[n_active_subs] = (col_idx, anchor_aa, cand_aa);
                n_active_subs += 1;
            }
            if let Some(mpnn) = mpnn_context
                && let Some(atom_idx) = mpnn.col_to_mpnn_atom.get(col_idx).copied().flatten()
                && !mpnn.is_template_mismatched_atom(atom_idx)
                && let Some(row) = mpnn.ddg_log_odds.get(atom_idx)
                && let MpnnRelativeDdg::Finite(ddg) = mpnn_relative_ddg(row, anchor_aa, cand_aa)
            {
                let (ci, ce) = self.site_delta_e_parts(col_idx, cand_aa);
                let (pi, pe) = self.site_delta_e_parts(col_idx, anchor_aa);
                let base = hoisted_coeffs
                    .and_then(|s| s.get(col_idx).copied())
                    .unwrap_or_else(|| {
                        let site_rel = mpnn.atom_reliability.and_then(|r| r.get(atom_idx).copied());
                        let col_cons = self.column_conservation(col_idx);
                        let cofactor_blind = mpnn.site_safety.is_cofactor_blind_atom(atom_idx);
                        mpnn.scale.site_fusion_baseline_with_safety(
                            site_rel,
                            col_cons,
                            cofactor_blind,
                        )
                    });
                let terms = mpnn
                    .scale
                    .asymmetric_terms_from_baseline(base, ci - pi, ce - pe, ddg);
                mapped_ref_subs += 1;
                sum_mapped_w_base += 1.0 - base.msa_eff;
                sum_mapped_w_rebal += 1.0 - terms.msa_eff_rebal;
            }
        }
        if total_ref_subs < 2 {
            return CandidatePottsContribution::default();
        }
        let raw_delta_j = if n_active_subs >= 2 {
            potts.shrunk_multi_mutant_delta_j_bits(&active_subs[..n_active_subs])
        } else {
            0.0
        };
        let delta_j_bits = if raw_delta_j.is_finite() {
            clean_zero_f32(raw_delta_j)
        } else {
            0.0
        };
        let composite_delta_bits = if delta_j_bits == 0.0 || mpnn_context.is_none() {
            delta_j_bits
        } else {
            scale_pairwise_delta_j_for_composite(
                delta_j_bits,
                total_ref_subs,
                mapped_ref_subs,
                sum_mapped_w_base,
                sum_mapped_w_rebal,
            )
        };
        CandidatePottsContribution {
            delta_j_bits,
            composite_delta_bits,
            evaluated_multi_sub: true,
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
    ) -> TestMpnnAdjustedScores {
        let out = self.adjust_batch_scores_with_mpnn_hoisted(BatchMpnnAdjustInput {
            at_col,
            parent_at_col: None,
            raw_indep,
            raw_epistatic,
            mpnn,
            hoisted_coeffs: None,
        });
        TestMpnnAdjustedScores {
            adj_indep: out.adj_indep,
            adj_epi: out.adj_epi,
            mpnn_raw_nats: out.mpnn_raw_nats,
        }
    }

    /// Evaluates the fused single-site contribution to `composite_score` for an MSA-covered
    /// substitution (`INV-BATCH-DISPLAY-COHERENCE-1`), matching `combine_single_site`,
    /// `adjust_batch_scores_with_mpnn_hoisted`, and `scan_windowed_dms_with_options` bit-for-bit.
    pub(super) fn fused_single_site_delta_e_for_defect(
        &self,
        col_idx: usize,
        ref_aa: Residue,
        cand_aa: Residue,
        mpnn_context: Option<BatchMpnnContext<'_>>,
    ) -> FusedSingleSiteDefect {
        let (ci, ce) = self.site_delta_e_parts(col_idx, cand_aa);
        let (pi, pe) = self.site_delta_e_parts(col_idx, ref_aa);
        let rel_indep = ci - pi;
        let rel_epi = ce - pe;
        let Some(mpnn) = mpnn_context else {
            return FusedSingleSiteDefect {
                delta_bits: rel_indep + rel_epi,
                has_3d_site: false,
            };
        };
        match self.resolve_dms_site_fusion(Some(mpnn), col_idx) {
            DmsSiteFusion::MsaOnly => FusedSingleSiteDefect {
                delta_bits: rel_indep + rel_epi,
                has_3d_site: false,
            },
            DmsSiteFusion::UnmodeledIdrIn3d(base) => FusedSingleSiteDefect {
                delta_bits: base.msa_eff * rel_indep + base.msa_eff_epi() * rel_epi,
                has_3d_site: false,
            },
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
                        FusedSingleSiteDefect {
                            delta_bits: fused,
                            has_3d_site: true,
                        }
                    }
                    None => FusedSingleSiteDefect {
                        delta_bits: rel_indep + rel_epi,
                        has_3d_site: false,
                    },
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
            && inp.mpnn.is_template_mismatched_atom(atom_idx)
        {
            // Modeled template atom carries a mutant crystal residue (`template_aa != wt_parent_aa`):
            // abstain cleanly from MPNN scoring while keeping pure unattenuated MSA scoring intact
            // (`msa_eff = 1.0`, `epi_fold_conf = 1.0`, `0.0` MPNN adjustment).
            if is_canonical_sub || is_ref_sub || parent_differs {
                acc.record_active_epi(is_canonical_sub, parent_differs);
            }
            return;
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
            indel_indep_bits: 0.0,
            indel_events: Vec::new(),
            ultraconserved_violations: 0,
            outlier_kind: Some(kind),
            stripped_offset0: 0,
            stripped_len: 0,
            stripped_n_cassette: false,
            stripped_c_cassette: false,
            primary_edit: None,
        }
    }

    fn resolve_candidate_cargo_and_explicit_pairs<'r>(
        &self,
        entry_idx: usize,
        residues: &'r [Residue],
        ctx: &BatchCandidateEvalCtx<'_>,
        explicit_pairs_out: &mut Vec<(u16, u16)>,
    ) -> ResolvedCandidateCargo<'r> {
        if let (Some(edits), Some(p_strip)) = (ctx.explicit_edits, ctx.parent_stripped)
            && let Some(edit_align) = edits.get(entry_idx)
            && ctx.parent_expressed_frame.expressed_len > 0
            && edit_align.matches_lengths(ctx.parent_expressed_frame.expressed_len, residues.len())
        {
            let win_start0 = ctx.parent_expressed_frame.cargo_offset0_in_expressed;
            let win_end0 = win_start0.saturating_add(p_strip.slice.len());
            if let Some(rebased) =
                edit_align.rebase_for_parent_window(win_start0..win_end0, explicit_pairs_out)
            {
                let slice = residues
                    .get(rebased.cand_start0..rebased.cand_end0)
                    .unwrap_or(&[]);
                return ResolvedCandidateCargo {
                    stripped: TerminalCassetteStripResult {
                        slice,
                        offset0: rebased.cand_start0,
                        stripped_n_cassette: rebased.cand_start0 > 0,
                        stripped_c_cassette: rebased.cand_end0 < residues.len(),
                    },
                    has_explicit_pairs: !explicit_pairs_out.is_empty(),
                };
            }
            return ResolvedCandidateCargo {
                stripped: TerminalCassetteStripResult {
                    slice: &[],
                    offset0: 0,
                    stripped_n_cassette: false,
                    stripped_c_cassette: false,
                },
                has_explicit_pairs: false,
            };
        }
        let stripped = match (ctx.parent_raw_residues, ctx.parent_stripped) {
            (Some(p_raw), Some(p_strip)) if residues == p_raw => TerminalCassetteStripResult {
                slice: residues
                    .get(p_strip.offset0..p_strip.offset0.saturating_add(p_strip.slice.len()))
                    .unwrap_or(residues),
                offset0: p_strip.offset0,
                stripped_n_cassette: p_strip.stripped_n_cassette,
                stripped_c_cassette: p_strip.stripped_c_cassette,
            },
            _ => strip_non_homologous_terminal_cassette_detailed(residues, &self.centroid_residues),
        };
        ResolvedCandidateCargo {
            stripped,
            has_explicit_pairs: false,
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
        let mut explicit_pairs_owned = core::mem::take(&mut scratch.cand_parent_pairs_buf);
        explicit_pairs_owned.clear();
        let resolved_cargo = self.resolve_candidate_cargo_and_explicit_pairs(
            entry_idx,
            residues,
            ctx,
            &mut explicit_pairs_owned,
        );
        let stripped = resolved_cargo.stripped;
        let has_explicit_pairs = resolved_cargo.has_explicit_pairs;
        let initiator_norm_enabled = if has_explicit_pairs {
            ctx.parent_stripped.is_some_and(|ps| ps.stripped_n_cassette)
                && explicit_pairs_owned.first().is_some_and(|&(_, p)| p == 0)
        } else {
            stripped.stripped_n_cassette
        };
        let initiator_norm = InitiatorMetNormalization {
            enabled: initiator_norm_enabled,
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
                explicit_cand_parent_pairs: has_explicit_pairs
                    .then_some(explicit_pairs_owned.as_slice()),
            },
            scratch,
        );
        if explicit_pairs_owned.capacity() > scratch.cand_parent_pairs_buf.capacity() {
            scratch.cand_parent_pairs_buf = explicit_pairs_owned;
        }
        let clade_pct_id = scan.aligned_pct_id();
        let parent_pct_id = ctx.validated_parent.map(|parent| {
            aligned_column_pairwise_identity_pct(&scratch.at_col_buf, &parent.at_col)
        });
        let is_unaligned_outlier = scan.aligned_positions < ctx.min_aligned_cols
            || (clade_pct_id < MIN_BATCH_CLADE_HOMOLOGY_PCT
                && parent_pct_id.is_none_or(|p| p < MIN_BATCH_CLADE_HOMOLOGY_PCT));
        let outlier_kind = is_unaligned_outlier.then_some(BatchOutlierKind::UnalignedOutlier);
        let primary_edit = (!is_unaligned_outlier)
            .then(|| {
                PrimaryEditCandidate::from_projected_scan(
                    &scan.sites,
                    scan.worst_single,
                    scan.best_positive_single,
                    scan.worst_indel,
                )
            })
            .flatten();
        let totals = self.resolve_batch_candidate_totals(
            is_unaligned_outlier,
            &scratch.at_col_buf,
            scan.delta_e_indep,
            scan.delta_e_epistatic,
            ctx,
        );
        CandidateCoreOutcome {
            mutated_sites: scan.total_mutated_positions,
            pure_msa_indep: scan.delta_e_indep,
            effective_msa_epi: totals.effective_msa_epi,
            parent_epi_gating: totals.parent_epi_gating,
            fused_total: totals.fused_total,
            mpnn_raw_nats: totals.mpnn_raw_nats,
            indel_indep_bits: scan.indel_delta_e,
            indel_events: scan.indel_events,
            ultraconserved_violations: scan.ultraconserved_violations,
            outlier_kind,
            stripped_offset0: stripped.offset0,
            stripped_len: stripped.slice.len(),
            stripped_n_cassette: stripped.stripped_n_cassette,
            stripped_c_cassette: stripped.stripped_c_cassette,
            primary_edit,
        }
    }

    fn resolve_batch_candidate_totals(
        &self,
        is_unaligned_outlier: bool,
        at_col: &[Option<Residue>],
        delta_e_indep: f32,
        delta_e_epistatic: f32,
        ctx: &BatchCandidateEvalCtx<'_>,
    ) -> BatchMpnnOrMsaTotals {
        if is_unaligned_outlier {
            return BatchMpnnOrMsaTotals {
                fused_total: delta_e_indep + delta_e_epistatic,
                effective_msa_epi: delta_e_epistatic,
                parent_epi_gating: BatchParentEpiGating::ActiveOrUnanchored,
                mpnn_raw_nats: None,
            };
        }
        self.evaluate_batch_mpnn_or_msa_totals(
            at_col,
            ctx.validated_parent.map(|p| p.at_col.as_slice()),
            delta_e_indep,
            delta_e_epistatic,
            ctx.mpnn_context,
            ctx.hoisted_mpnn_coeffs,
        )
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
            None => (
                scratch.at_col_buf.clone(),
                residues.to_vec(),
                core.stripped_offset0,
                core.stripped_len,
            ),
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
            indel_indep_bits: core.indel_indep_bits,
            indel_events: core.indel_events,
            ultraconserved_violations: core.ultraconserved_violations,
            outlier_kind: core.outlier_kind,
            primary_edit: core.primary_edit,
        }
    }
}

#[inline]
#[must_use]
pub(super) fn pct_id_from_counts(exact: usize, total: usize) -> f32 {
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

struct AutoAnchorBaseline {
    at_col: Vec<Option<Residue>>,
    col_baselines: Vec<ParentColBaseline>,
    indel_indep_bits: f32,
    indel_events: Vec<ScoredIndelEvent>,
}

#[derive(Copy, Clone, Debug, Default)]
struct BatchAnchorMaskCtx<'a> {
    anchor_at_col: Option<&'a [Option<Residue>]>,
    col_baselines: &'a [ParentColBaseline],
    indel_indep_bits: f32,
    indel_events: &'a [ScoredIndelEvent],
    active_env: Option<Span0<CentroidCol>>,
    deletion_policy: BatchDeletionPolicy,
}

#[derive(Copy, Clone, Debug)]
struct MaskedBatchScoreAnchor {
    anchor: BatchScoreAnchor,
    retained_indel_bits: f32,
}

#[inline]
fn build_anchor_mask_ctx<'a>(
    parent_ref: Option<&'a EvaluatedBatchParent>,
    auto_anchor_mask: Option<&'a AutoAnchorBaseline>,
    active_env: Option<Span0<CentroidCol>>,
    deletion_policy: BatchDeletionPolicy,
) -> BatchAnchorMaskCtx<'a> {
    if let Some(parent) = parent_ref {
        BatchAnchorMaskCtx {
            anchor_at_col: Some(parent.at_col.as_slice()),
            col_baselines: parent.col_baselines.as_slice(),
            indel_indep_bits: parent.indel_indep_bits,
            indel_events: parent.indel_events.as_slice(),
            active_env,
            deletion_policy,
        }
    } else if let Some(auto) = auto_anchor_mask {
        BatchAnchorMaskCtx {
            anchor_at_col: Some(auto.at_col.as_slice()),
            col_baselines: auto.col_baselines.as_slice(),
            indel_indep_bits: auto.indel_indep_bits,
            indel_events: auto.indel_events.as_slice(),
            active_env,
            deletion_policy,
        }
    } else {
        BatchAnchorMaskCtx::default()
    }
}

#[inline]
#[must_use]
fn has_deleted_parent_col(
    cand_at_col: &[Option<Residue>],
    anchor_at_col: &[Option<Residue>],
) -> bool {
    anchor_at_col
        .iter()
        .enumerate()
        .any(|(c, a)| a.is_some() && cand_at_col.get(c).copied().flatten().is_none())
}

#[must_use]
fn masked_anchor_for_cand(
    cand_at_col: &[Option<Residue>],
    mask: BatchAnchorMaskCtx<'_>,
    full_anchor: BatchScoreAnchor,
) -> MaskedBatchScoreAnchor {
    let Some(anchor_at_col) = mask.anchor_at_col else {
        return MaskedBatchScoreAnchor {
            anchor: full_anchor,
            retained_indel_bits: mask.indel_indep_bits,
        };
    };
    // INV-2: Per-event parent indel baseline masking runs independently of `col_baselines.is_empty()`
    // so deleting/extending a parent indel never grants phantom positive credit even on
    // zero-substitution parents.
    let masked_indel = retained_parent_indel_baseline_for_cand(
        mask.indel_events,
        anchor_at_col,
        cand_at_col,
        mask.active_env,
        mask.deletion_policy,
    );
    let len = anchor_at_col
        .len()
        .min(cand_at_col.len())
        .min(mask.col_baselines.len());
    let any_deleted_nonzero = (0..len).any(|col_idx| {
        if anchor_at_col[col_idx].is_some() && cand_at_col[col_idx].is_none() {
            let b = mask.col_baselines[col_idx];
            b.pure_indep != 0.0 || b.eff_epi != 0.0 || b.fused != 0.0 || b.mpnn_raw_nats != 0.0
        } else {
            false
        }
    });
    if !any_deleted_nonzero && !masked_indel.any_masked {
        return MaskedBatchScoreAnchor {
            anchor: full_anchor,
            retained_indel_bits: mask.indel_indep_bits,
        };
    }
    if !any_deleted_nonzero {
        let indel_delta = masked_indel.retained_indel_bits - mask.indel_indep_bits;
        return MaskedBatchScoreAnchor {
            anchor: BatchScoreAnchor {
                pure_msa_indep: full_anchor.pure_msa_indep + indel_delta,
                effective_msa_epi: full_anchor.effective_msa_epi,
                fused_total: full_anchor.fused_total + indel_delta,
                mpnn_raw_nats: full_anchor.mpnn_raw_nats,
            },
            retained_indel_bits: masked_indel.retained_indel_bits,
        };
    }
    let mut pure_indep = 0.0_f32;
    let mut eff_epi = 0.0_f32;
    let mut fused = 0.0_f32;
    let mut mpnn_nats = 0.0_f32;
    for col_idx in 0..len {
        if anchor_at_col[col_idx].is_some() && cand_at_col[col_idx].is_some() {
            let b = mask.col_baselines[col_idx];
            pure_indep += b.pure_indep;
            eff_epi += b.eff_epi;
            fused += b.fused;
            mpnn_nats += b.mpnn_raw_nats;
        }
    }
    MaskedBatchScoreAnchor {
        anchor: BatchScoreAnchor {
            pure_msa_indep: pure_indep + masked_indel.retained_indel_bits,
            effective_msa_epi: eff_epi,
            fused_total: fused + masked_indel.retained_indel_bits,
            mpnn_raw_nats: full_anchor.mpnn_raw_nats.map(|_| mpnn_nats),
        },
        retained_indel_bits: masked_indel.retained_indel_bits,
    }
}

/// Named 4-axis return ADT for [`compute_parent_anchored_axis_scores`], eliminating positional
/// tuple transposition risk across MSA independent, MSA epistatic, MPNN 3D, and composite axes.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct ParentAnchoredAxisScores {
    pub(super) msa_delta_e: Option<f32>,
    pub(super) delta_e_epistatic: Option<f32>,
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

/// Detects whether any `Scored` batch entry mutates `>= 2` sites, returning
/// [`BatchMultiMutantMode::PairwiseCoupled`] when Potts pairwise couplings were evaluated on at
/// least one `ParentAnchored` multi-mutant (`INV-3`) and [`BatchMultiMutantMode::AdditiveSingleSite`]
/// otherwise.
#[inline]
#[must_use]
pub(super) fn detect_batch_multi_mutant_mode(
    entries: &[ConstructBatchRankEntry],
    potts_coupled_active: bool,
) -> Option<BatchMultiMutantMode> {
    let has_multi = entries
        .iter()
        .any(|e| e.status == BatchVariantStatus::Scored && e.mutated_sites >= 2);
    if !has_multi {
        return None;
    }
    Some(if potts_coupled_active {
        BatchMultiMutantMode::PairwiseCoupled
    } else {
        BatchMultiMutantMode::AdditiveSingleSite
    })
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
    hoisted_mpnn_coeffs: Option<&'a [SiteFusionBaseline]>,
    site_track: Option<&'a PerResidue3dSiteTrack>,
    expressed_parent_mono_da: Option<f64>,
    disulfide_redox: DisulfideRedoxState,
    anchor_mask: BatchAnchorMaskCtx<'a>,
    potts_model: Option<&'a PottsDirectCouplingModel>,
    explicit_edits: Option<&'a [ExplicitParentEditAlignment]>,
}

#[inline]
#[must_use]
pub(super) fn monoisotopic_mass_da_for_residues(residues: &[Residue]) -> Option<f64> {
    crate::biophysics::ElementalFormula::from_residues(residues)
        .map(crate::biophysics::ElementalFormula::monoisotopic_mass_da)
}

#[inline]
#[must_use]
pub(super) fn compute_delta_mass_da_from_mono_with_redox(
    cand_mono_da: Option<f64>,
    expressed_parent_mono_da: Option<f64>,
    broken_intrachain_disulfides: u16,
    redox: DisulfideRedoxState,
) -> Option<f64> {
    let h2_restore_da = if redox.is_oxidized() && broken_intrachain_disulfides > 0 {
        f64::from(broken_intrachain_disulfides) * crate::biophysics::DISULFIDE_BOND_H2_MONO_DA
    } else {
        0.0
    };
    cand_mono_da
        .zip(expressed_parent_mono_da)
        .map(|(cm, pm)| crate::biophysics::round_mass_da_4dp((cm - pm) + h2_restore_da))
}

#[inline]
#[must_use]
pub(super) fn compute_cand_delta_mass_da_with_redox(
    cand_raw: &[Residue],
    expressed_parent_mono_da: Option<f64>,
    broken_intrachain_disulfides: u16,
    redox: DisulfideRedoxState,
) -> Option<f64> {
    compute_delta_mass_da_from_mono_with_redox(
        monoisotopic_mass_da_for_residues(cand_raw),
        expressed_parent_mono_da,
        broken_intrachain_disulfides,
        redox,
    )
}

#[inline]
#[must_use]
pub(super) fn compute_cand_delta_mass_da(
    cand_raw: &[Residue],
    expressed_parent_mono_da: Option<f64>,
) -> Option<f64> {
    compute_cand_delta_mass_da_with_redox(
        cand_raw,
        expressed_parent_mono_da,
        0,
        DisulfideRedoxState::Reduced,
    )
}

/// Parent raw/cargo coordinate frame bounds for bounded `RM-171` site-context formatting and
/// 3D structural-guard detection.
#[derive(Copy, Clone, Debug)]
pub(super) struct SiteTrackFrameSpan {
    pub(super) raw_parent_len: usize,
    pub(super) cargo_offset0: usize,
    pub(super) cargo_len: usize,
}

/// Unified bounded `RM-171` site-context string and 1-byte [`EffectClassStructuralGuards`] flags
/// for a `ParentAnchored` batch entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct BatchSiteAnnotation {
    pub(super) site: Option<String>,
    pub(super) guards: EffectClassStructuralGuards,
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
    let mut guards = EffectClassStructuralGuards::EMPTY;
    if events_break_3d_disulfide_aligned(
        track,
        events,
        span.raw_parent_len,
        span.cargo_offset0,
        span.cargo_len,
    ) {
        guards = guards.with_disulfide_break();
    }
    if events_hit_site_flag_aligned(
        track,
        events,
        span.raw_parent_len,
        span.cargo_offset0,
        span.cargo_len,
        Site1dFlags::METAL_LIGAND,
    ) {
        guards = guards.with_metal_ligand();
    }
    if events_hit_site_flag_aligned(
        track,
        events,
        span.raw_parent_len,
        span.cargo_offset0,
        span.cargo_len,
        Site1dFlags::COVALENT_PTM_CHROMOPHORE,
    ) {
        guards = guards.with_covalent_ptm_gap();
    }
    BatchSiteAnnotation { site, guards }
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
    pub(super) has_template_mismatch_abstained: bool,
    pub(super) site_annotation: BatchSiteAnnotation,
}

pub(super) fn unscored_batch_rank_entry(spec: UnscoredBatchEntrySpec) -> ConstructBatchRankEntry {
    let mpnn_3d_status = if spec.status.is_outlier() {
        None
    } else if spec.site_annotation.guards.hits_covalent_ptm_gap() {
        Some(BatchMpnn3dStatus::CovalentPtmGap)
    } else if !spec.unmodeled_3d_sites.is_empty() {
        Some(BatchMpnn3dStatus::UnmodeledBackboneGap)
    } else if spec.has_template_mismatch_abstained {
        Some(BatchMpnn3dStatus::TemplateMismatchAbstained)
    } else {
        None
    };
    let unmodeled_3d_sites = if matches!(
        mpnn_3d_status,
        Some(BatchMpnn3dStatus::CovalentPtmGap | BatchMpnn3dStatus::UnmodeledBackboneGap)
    ) {
        spec.unmodeled_3d_sites
    } else {
        Vec::new()
    };
    let site = (!spec.status.is_outlier() && spec.site_annotation.guards.hits_covalent_ptm_gap())
        .then_some(spec.site_annotation.site)
        .flatten();
    ConstructBatchRankEntry {
        rank: None,
        construct_idx: spec.construct_idx,
        construct_label: spec.construct_label,
        status: spec.status,
        mutated_sites: spec.mutated_sites,
        composite_score: None,
        msa_delta_e: None,
        delta_e_epistatic: None,
        mpnn_3d_delta_e: None,
        ultraconserved_violations: spec.ultraconserved_violations,
        effect_class: None,
        unscored_positions: spec.unscored_positions,
        primary_edit: None,
        site,
        delta_mass_da: spec.delta_mass_da,
        breaks_3d_disulfide: false,
        mpnn_3d_status,
        unmodeled_3d_sites,
    }
}

/// Canonical post-scoring verdict assembled inside [`scored_batch_rank_entry`] (`INV-3`, `INV-4`),
/// folding the Pace et al. (1988) / Betz (1993) 3D disulfide breakage penalty directly into
/// `composite_score` and resolving typed [`PrimaryEditCandidate`] strictly after final verdict
/// assembly so leaderboard ordering is strictly monotonic in `composite_score DESC`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct VariantVerdict {
    pub(super) composite_score: Option<f32>,
    pub(super) effect_class: Option<MutationalEffectClass>,
    pub(super) breaks_3d_disulfide: bool,
    pub(super) primary_edit: Option<PrimaryEditCandidate>,
}

/// Cohesive specification for assembling a `Scored` [`ConstructBatchRankEntry`] shared across
/// MSA/MSA+MPNN (`batch_eval.rs`) and orphan 3D-only MPNN (`mpnn_ensemble.rs`).
pub(super) struct ScoredBatchEntrySpec {
    pub(super) construct_idx: u16,
    pub(super) construct_label: String,
    pub(super) ranking_mode: BatchRankingMode,
    pub(super) mutated_sites: u16,
    pub(super) scored_edit_count: u16,
    pub(super) scores: ParentAnchoredAxisScores,
    pub(super) ultraconserved_violations: u16,
    pub(super) effect_class: Option<MutationalEffectClass>,
    pub(super) unscored_positions: Vec<ConstructPos1>,
    pub(super) primary_edit: Option<PrimaryEditCandidate>,
    pub(super) disulfide_break_site: Option<DisulfideBreakSite>,
    pub(super) site_annotation: BatchSiteAnnotation,
    pub(super) delta_mass_da: Option<f64>,
    pub(super) unmodeled_3d_sites: Vec<ConstructPos1>,
    pub(super) has_template_mismatch_abstained: bool,
}

pub(super) fn scored_batch_rank_entry(spec: ScoredBatchEntrySpec) -> ConstructBatchRankEntry {
    let mpnn_3d_status = if spec.site_annotation.guards.hits_covalent_ptm_gap() {
        Some(BatchMpnn3dStatus::CovalentPtmGap)
    } else if !spec.unmodeled_3d_sites.is_empty() {
        Some(BatchMpnn3dStatus::UnmodeledBackboneGap)
    } else if spec.has_template_mismatch_abstained {
        Some(BatchMpnn3dStatus::TemplateMismatchAbstained)
    } else {
        None
    };
    let breaks_3d_disulfide = spec.site_annotation.guards.breaks_3d_disulfide();
    let composite_score = spec.scores.composite_score.map(|raw| {
        if breaks_3d_disulfide {
            clean_zero_f32(apply_3d_disulfide_break_penalty(raw))
        } else {
            raw
        }
    });
    let effect_class = spec
        .effect_class
        .map(|ec| ec.with_3d_disulfide_break(breaks_3d_disulfide));
    let resolved_primary_edit = if breaks_3d_disulfide {
        let penalized_score = composite_score.unwrap_or(DISULFIDE_BREAK_MAX_COMPOSITE_BITS);
        let site = spec
            .disulfide_break_site
            .unwrap_or(DisulfideBreakSite::Generic);
        Some(PrimaryEditCandidate::DisulfideBreak {
            site,
            penalized_score,
        })
    } else if spec.ranking_mode == BatchRankingMode::ParentAnchored
        && spec.scored_edit_count == 1
        && let (Some(pe), Some(comp)) = (spec.primary_edit, composite_score)
    {
        Some(pe.with_resolved_verdict_score(comp, spec.scores.mpnn_3d_delta_e))
    } else {
        spec.primary_edit
    };
    let verdict = VariantVerdict {
        composite_score,
        effect_class,
        breaks_3d_disulfide,
        primary_edit: resolved_primary_edit,
    };
    ConstructBatchRankEntry {
        rank: None,
        construct_idx: spec.construct_idx,
        construct_label: spec.construct_label,
        status: BatchVariantStatus::Scored,
        mutated_sites: spec.mutated_sites,
        composite_score: verdict.composite_score,
        msa_delta_e: spec.scores.msa_delta_e,
        delta_e_epistatic: spec.scores.delta_e_epistatic,
        mpnn_3d_delta_e: spec.scores.mpnn_3d_delta_e,
        ultraconserved_violations: spec.ultraconserved_violations,
        effect_class: verdict.effect_class,
        unscored_positions: spec.unscored_positions,
        primary_edit: verdict.primary_edit.map(PrimaryEditCandidate::render),
        site: spec.site_annotation.site,
        delta_mass_da: spec.delta_mass_da,
        breaks_3d_disulfide: verdict.breaks_3d_disulfide,
        mpnn_3d_status,
        unmodeled_3d_sites: spec.unmodeled_3d_sites,
    }
}

fn compute_parent_anchored_axis_scores(
    cand: &EvaluatedBatchCandidate,
    diff: &super::batch_frame::ConstructDiffOutcome,
    eff_anchor: Option<BatchScoreAnchor>,
    potts: CandidatePottsContribution,
    has_mpnn_context: bool,
) -> ParentAnchoredAxisScores {
    if diff.mutated_sites == 0 {
        return ParentAnchoredAxisScores {
            msa_delta_e: Some(0.0),
            delta_e_epistatic: Some(0.0),
            mpnn_3d_delta_e: has_mpnn_context.then_some(0.0),
            composite_score: Some(0.0),
        };
    }
    let (anc_indep, anc_epi, anc_fused, anc_mpnn) = eff_anchor.map_or((0.0, 0.0, 0.0, None), |a| {
        (
            a.pure_msa_indep,
            a.effective_msa_epi,
            a.fused_total,
            a.mpnn_raw_nats,
        )
    });
    let msa_delta_e =
        (diff.s_msa_count > 0).then(|| clean_zero_f32(cand.pure_msa_indep - anc_indep));
    let delta_e_epistatic = (diff.s_msa_count > 0).then(|| {
        let site_epi_delta = if matches!(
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
        };
        clean_zero_f32(site_epi_delta + potts.delta_j_bits)
    });
    let mpnn_3d_delta_e =
        if !has_mpnn_context || diff.s_3d_count == 0 || diff.mpnn_overhang_poisoned {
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
    let raw_comp =
        (cand.fused_total - anc_fused) + potts.composite_delta_bits + diff.overhang_composite_bits;
    let composite_score = raw_comp.is_finite().then(|| clean_zero_f32(raw_comp));
    ParentAnchoredAxisScores {
        msa_delta_e,
        delta_e_epistatic,
        mpnn_3d_delta_e,
        composite_score,
    }
}

#[inline]
fn classify_parent_anchored_entry_effect(
    composite_score: f32,
    scores: ParentAnchoredAxisScores,
    diff: &super::batch_frame::ConstructDiffOutcome,
    site_guards: EffectClassStructuralGuards,
    has_mpnn_context: bool,
) -> MutationalEffectClass {
    let fitness_source = if diff.s_msa_count == 0 && diff.s_3d_count > 0 {
        FitnessSource::Mpnn3dOnly
    } else if has_mpnn_context {
        FitnessSource::MsaPlusMpnn3d
    } else {
        FitnessSource::MsaOnly
    };
    let msa_total_delta_e = match (scores.msa_delta_e, scores.delta_e_epistatic) {
        (Some(indep), Some(epi)) => Some(indep + epi),
        (Some(indep), None) => Some(indep),
        _ => None,
    };
    let mut guards = site_guards;
    if has_mpnn_context && !diff.unmodeled_3d_sites.is_empty() {
        guards = guards.with_unmodeled_3d_gap();
    }
    MutationalEffectClass::classify(MutationalEffectClassInput {
        composite_score,
        msa_total_delta_e,
        mpnn_3d_delta_e: scores.mpnn_3d_delta_e,
        fitness_source,
        guards,
    })
}

fn unscored_parent_anchored_entry(
    cand: EvaluatedBatchCandidate,
    diff: super::batch_frame::ConstructDiffOutcome,
    status: BatchVariantStatus,
    ultraconserved_violations: u16,
    delta_mass_da: Option<f64>,
    site_annotation: BatchSiteAnnotation,
) -> BuiltParentAnchoredEntry {
    BuiltParentAnchoredEntry {
        entry: unscored_batch_rank_entry(UnscoredBatchEntrySpec {
            construct_idx: cand.construct_idx,
            construct_label: cand.construct_label,
            status,
            mutated_sites: diff.mutated_sites,
            ultraconserved_violations,
            unscored_positions: diff.unscored_positions,
            delta_mass_da: (!status.is_outlier()).then_some(delta_mass_da).flatten(),
            unmodeled_3d_sites: diff.unmodeled_3d_sites,
            has_template_mismatch_abstained: diff.has_template_mismatch_abstained,
            site_annotation,
        }),
        evaluated_potts_multi_sub: false,
    }
}

fn diff_parent_anchored_cand(
    table: &HoistedClusterEpistasisTable,
    cand: &EvaluatedBatchCandidate,
    frame: &ParentConstructFrame<'_>,
    retained_parent_indel_bits: f32,
    ctx: &BatchRankBuildCtx<'_>,
) -> super::batch_frame::ConstructDiffOutcome {
    let s_end = cand
        .stripped_offset0
        .saturating_add(cand.stripped_len)
        .min(cand.raw_residues.len());
    let stripped_slice = cand
        .raw_residues
        .get(cand.stripped_offset0..s_end)
        .unwrap_or(&cand.raw_residues);
    let explicit_alignment = ctx
        .explicit_edits
        .and_then(|edits| edits.get(usize::from(cand.construct_idx)))
        .filter(|e| e.matches_lengths(frame.raw.len(), cand.raw_residues.len()));
    analyze_parent_anchored_construct_diff(
        table,
        CandFrameSlices {
            raw: &cand.raw_residues,
            stripped: stripped_slice,
            stripped_offset0: cand.stripped_offset0,
            stripped_n: cand.stripped_n_cassette,
            stripped_c: cand.stripped_c_cassette,
            rel_indel_delta: clean_zero_f32(cand.indel_indep_bits - retained_parent_indel_bits),
            explicit_alignment,
        },
        frame,
        ctx.mpnn_context,
        ctx.site_track,
    )
}

fn build_parent_anchored_entry(
    table: &HoistedClusterEpistasisTable,
    cand: EvaluatedBatchCandidate,
    frame: &ParentConstructFrame<'_>,
    ctx: &BatchRankBuildCtx<'_>,
) -> BuiltParentAnchoredEntry {
    let masked = ctx
        .anchor
        .map(|a| masked_anchor_for_cand(&cand.at_col, ctx.anchor_mask, a));
    let eff_anchor = masked.map(|m| m.anchor);
    let retained_parent_indel_bits = masked.map_or(0.0, |m| m.retained_indel_bits);
    let diff = diff_parent_anchored_cand(table, &cand, frame, retained_parent_indel_bits, ctx);
    let site_span = SiteTrackFrameSpan {
        raw_parent_len: frame.raw.len(),
        cargo_offset0: frame.strip_offset0,
        cargo_len: frame.stripped.len(),
    };
    let site_annotation =
        resolve_batch_site_annotation(ctx.site_track, &diff.events, diff.mutated_sites, site_span);
    let broken_intrachain_ss = if ctx.disulfide_redox.is_oxidized() && diff.mutated_sites > 0 {
        ctx.site_track.map_or(0, |t| {
            super::site_context::count_distinct_broken_intrachain_disulfides_aligned(
                t,
                &diff.events,
                site_span.raw_parent_len,
                site_span.cargo_offset0,
                site_span.cargo_len,
            )
        })
    } else {
        0
    };
    let delta_mass_da = compute_cand_delta_mass_da_with_redox(
        &cand.raw_residues,
        ctx.expressed_parent_mono_da,
        broken_intrachain_ss,
        ctx.disulfide_redox,
    );
    if diff.mutated_sites > 0 && diff.s_msa_count == 0 && diff.s_3d_count == 0 {
        return unscored_parent_anchored_entry(
            cand,
            diff,
            BatchVariantStatus::UnscoredOutsideCoverage,
            0,
            delta_mass_da,
            site_annotation,
        );
    }

    let potts = match (ctx.potts_model, ctx.anchor_mask.anchor_at_col) {
        (Some(model), Some(anchor_at_col)) if diff.s_msa_count > 0 => table
            .evaluate_batch_candidate_potts(
                model,
                &cand.at_col,
                anchor_at_col,
                ctx.mpnn_context,
                ctx.hoisted_mpnn_coeffs,
            ),
        _ => CandidatePottsContribution::default(),
    };
    let scores = compute_parent_anchored_axis_scores(
        &cand,
        &diff,
        eff_anchor,
        potts,
        ctx.mpnn_context.is_some(),
    );
    let Some(composite_score) = scores.composite_score else {
        let status = fallback_unscored_batch_status(&diff.unscored_positions);
        let uc = cand.ultraconserved_violations;
        return unscored_parent_anchored_entry(
            cand,
            diff,
            status,
            uc,
            delta_mass_da,
            site_annotation,
        );
    };
    let effect_class = Some(classify_parent_anchored_entry_effect(
        composite_score,
        scores,
        &diff,
        site_annotation.guards,
        ctx.mpnn_context.is_some(),
    ));
    BuiltParentAnchoredEntry {
        entry: scored_batch_rank_entry(ScoredBatchEntrySpec {
            construct_idx: cand.construct_idx,
            construct_label: cand.construct_label,
            ranking_mode: BatchRankingMode::ParentAnchored,
            mutated_sites: diff.mutated_sites,
            scored_edit_count: diff.scored_edit_count,
            scores,
            ultraconserved_violations: cand.ultraconserved_violations,
            effect_class,
            unscored_positions: diff.unscored_positions,
            primary_edit: diff.primary_edit,
            disulfide_break_site: diff.disulfide_break_site,
            site_annotation,
            delta_mass_da,
            unmodeled_3d_sites: diff.unmodeled_3d_sites,
            has_template_mismatch_abstained: diff.has_template_mismatch_abstained,
        }),
        evaluated_potts_multi_sub: potts.evaluated_multi_sub,
    }
}

fn build_unanchored_or_divergent_entry(
    cand: EvaluatedBatchCandidate,
    ctx: &BatchRankBuildCtx<'_>,
) -> ConstructBatchRankEntry {
    let (anc_indep, anc_epi, anc_fused, anc_mpnn) = ctx.anchor.map_or((0.0, 0.0, 0.0, None), |a| {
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
            has_template_mismatch_abstained: false,
            site_annotation: BatchSiteAnnotation::default(),
        });
    }
    let mpnn_3d_delta_e = subtract_finite_mpnn_nats(cand.mpnn_raw_nats, anc_mpnn);
    let effect_class = (ctx.ranking_mode == BatchRankingMode::ParentAnchored).then(|| {
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: comp,
            msa_total_delta_e: (msa_i.is_finite() && msa_e.is_finite()).then_some(msa_i + msa_e),
            mpnn_3d_delta_e,
            fitness_source: if ctx.mpnn_context.is_some() {
                FitnessSource::MsaPlusMpnn3d
            } else {
                FitnessSource::MsaOnly
            },
            guards: EffectClassStructuralGuards::EMPTY,
        })
    });
    let primary_edit = if ctx.ranking_mode == BatchRankingMode::DivergentOrtholog
        && ctx.auto_anchor_cand_idx == Some(usize::from(cand.construct_idx))
    {
        Some(PrimaryEditCandidate::DivergentAnchor)
    } else if cand.mutated_sites == 0 {
        None
    } else {
        cand.primary_edit
    };
    let delta_mass_da = (ctx.ranking_mode == BatchRankingMode::ParentAnchored)
        .then(|| compute_cand_delta_mass_da(&cand.raw_residues, ctx.expressed_parent_mono_da))
        .flatten();
    scored_batch_rank_entry(ScoredBatchEntrySpec {
        construct_idx: cand.construct_idx,
        construct_label: cand.construct_label,
        ranking_mode: ctx.ranking_mode,
        mutated_sites: cand.mutated_sites,
        scored_edit_count: 0,
        scores: ParentAnchoredAxisScores {
            msa_delta_e: msa_i.is_finite().then_some(msa_i),
            delta_e_epistatic: msa_e.is_finite().then_some(msa_e),
            mpnn_3d_delta_e,
            composite_score: Some(comp),
        },
        ultraconserved_violations: cand.ultraconserved_violations,
        effect_class,
        unscored_positions: Vec::new(),
        primary_edit,
        disulfide_break_site: None,
        site_annotation: BatchSiteAnnotation::default(),
        delta_mass_da,
        unmodeled_3d_sites: Vec::new(),
        has_template_mismatch_abstained: false,
    })
}

fn build_ranked_batch_entries(
    table: &HoistedClusterEpistasisTable,
    candidates: Vec<EvaluatedBatchCandidate>,
    ctx: &BatchRankBuildCtx<'_>,
) -> RankedBatchEntries {
    let mut any_potts_multi_sub = false;
    let entries = candidates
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
                    has_template_mismatch_abstained: false,
                    site_annotation: BatchSiteAnnotation::default(),
                });
            }
            if ctx.ranking_mode == BatchRankingMode::ParentAnchored
                && let Some(frame) = ctx.parent_frame
            {
                let built = build_parent_anchored_entry(table, cand, frame, ctx);
                any_potts_multi_sub |= built.evaluated_potts_multi_sub;
                return built.entry;
            }
            build_unanchored_or_divergent_entry(cand, ctx)
        })
        .collect();
    RankedBatchEntries {
        entries,
        any_potts_multi_sub,
    }
}

/// Strictly monotonic leaderboard comparator (`INV-3`, `INV-W5B-RANK-SCORED-ONLY-4`): partitions
/// by `status.sort_rank()`, orders all `Scored` entries strictly monotonically by
/// `composite_score DESC` with deterministic tie-breaking, and assigns sequential `Some(1..=K)`
/// ranks strictly to `BatchVariantStatus::Scored` rows (`None` for `UnscoredOutsideCoverage` /
/// `Outlier`).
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
            .then_with(|| a.breaks_3d_disulfide.cmp(&b.breaks_3d_disulfide))
            .then_with(|| {
                a.ultraconserved_violations
                    .cmp(&b.ultraconserved_violations)
            })
            .then_with(|| a.mutated_sites.cmp(&b.mutated_sites))
            .then_with(|| a.construct_idx.cmp(&b.construct_idx))
    });
    let mut next_rank: u32 = 1;
    for entry in entries.iter_mut() {
        if entry.status == BatchVariantStatus::Scored {
            entry.rank = Some(next_rank);
            next_rank = next_rank.saturating_add(1);
        } else {
            entry.rank = None;
        }
    }
}

#[cfg(test)]
mod batch_eval_tests {
    use super::*;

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
            indel_indep_bits: 0.0,
            indel_events: Vec::new(),
            ultraconserved_violations: 0,
            outlier_kind: None,
            primary_edit: None,
        }
    }

    #[test]
    fn c4_parent_anchored_axis_scores_preserve_distinct_axes_without_transposition() {
        use super::super::batch_frame::ConstructDiffOutcome;
        use super::super::site_context::ConstructMutationEvent;

        let base_cand = make_c4_test_candidate();
        let anchor = BatchScoreAnchor {
            pure_msa_indep: -1.0,
            effective_msa_epi: -0.5,
            fused_total: -1.25,
            mpnn_raw_nats: Some(-0.25),
        };
        let no_potts = CandidatePottsContribution::default();

        let wt_scores = compute_parent_anchored_axis_scores(
            &base_cand,
            &ConstructDiffOutcome::default(),
            Some(anchor),
            no_potts,
            true,
        );
        assert_eq!(wt_scores.msa_delta_e, Some(0.0));
        assert_eq!(wt_scores.delta_e_epistatic, Some(0.0));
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
        let scores = compute_parent_anchored_axis_scores(
            &base_cand,
            &sub_diff,
            Some(anchor),
            no_potts,
            true,
        );
        assert_eq!(scores.msa_delta_e, Some(-2.25));
        assert_eq!(scores.delta_e_epistatic, Some(-1.25));
        assert_eq!(scores.mpnn_3d_delta_e, Some(-2.5));
        assert_eq!(scores.composite_score, Some(-3.75));

        let zero_gated_cand = EvaluatedBatchCandidate {
            parent_epi_gating: BatchParentEpiGating::AllParentDiffsZeroGated,
            ..base_cand
        };
        let zero_gated_scores = compute_parent_anchored_axis_scores(
            &zero_gated_cand,
            &sub_diff,
            Some(anchor),
            no_potts,
            true,
        );
        assert_eq!(zero_gated_scores.delta_e_epistatic, Some(0.0));
        assert_eq!(zero_gated_scores.msa_delta_e, Some(-2.25));

        // Potts pairwise delta_j_bits must survive AllParentDiffsZeroGated (`INV-3`).
        let potts_contrib = CandidatePottsContribution {
            delta_j_bits: -1.5,
            composite_delta_bits: -0.75,
            evaluated_multi_sub: true,
        };
        let zero_gated_potts = compute_parent_anchored_axis_scores(
            &zero_gated_cand,
            &sub_diff,
            Some(anchor),
            potts_contrib,
            true,
        );
        assert_eq!(zero_gated_potts.delta_e_epistatic, Some(-1.5));
        assert_eq!(zero_gated_potts.composite_score, Some(-4.5));

        let overhang_diff = ConstructDiffOutcome {
            mutated_sites: 1,
            s_msa_count: 0,
            s_3d_count: 1,
            overhang_composite_bits: -1.5,
            overhang_mpnn_nats: -1.125,
            ..ConstructDiffOutcome::default()
        };
        let overhang_scores = compute_parent_anchored_axis_scores(
            &zero_gated_cand,
            &overhang_diff,
            Some(anchor),
            no_potts,
            true,
        );
        assert_eq!(overhang_scores.msa_delta_e, None);
        assert_eq!(overhang_scores.delta_e_epistatic, None);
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
            compute_delta_mass_da_from_mono_with_redox(
                mut_mono,
                wt_mono,
                0,
                DisulfideRedoxState::Reduced,
            )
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
        assert!(ann.guards.breaks_3d_disulfide());
        assert!(ann.site.is_some());
        let wt_ann = resolve_batch_site_annotation(Some(&track), &events, 0, span);
        assert!(!wt_ann.guards.breaks_3d_disulfide());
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
            has_template_mismatch_abstained: false,
            site_annotation: BatchSiteAnnotation::default(),
        });
        assert_eq!(outlier_entry.mpnn_3d_status, None);
        assert!(outlier_entry.unmodeled_3d_sites.is_empty());
    }

    fn make_safety_tier_test_entry(
        idx: u16,
        label: &str,
        comp: f32,
        msa: Option<f32>,
        mpnn: Option<f32>,
        guards: EffectClassStructuralGuards,
        is_mpnn_only: bool,
    ) -> ConstructBatchRankEntry {
        let fitness_source = if is_mpnn_only {
            FitnessSource::Mpnn3dOnly
        } else if mpnn.is_some() {
            FitnessSource::MsaPlusMpnn3d
        } else {
            FitnessSource::MsaOnly
        };
        let ec = MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: comp,
            msa_total_delta_e: msa,
            mpnn_3d_delta_e: mpnn,
            fitness_source,
            guards,
        });
        scored_batch_rank_entry(ScoredBatchEntrySpec {
            construct_idx: idx,
            construct_label: label.to_owned(),
            ranking_mode: BatchRankingMode::ParentAnchored,
            mutated_sites: u16::from(label != "WT"),
            scored_edit_count: u16::from(label != "WT"),
            scores: ParentAnchoredAxisScores {
                msa_delta_e: msa,
                delta_e_epistatic: (!is_mpnn_only).then_some(0.0),
                mpnn_3d_delta_e: mpnn,
                composite_score: Some(comp),
            },
            ultraconserved_violations: 0,
            effect_class: Some(ec),
            unscored_positions: Vec::new(),
            primary_edit: None,
            disulfide_break_site: guards
                .breaks_3d_disulfide()
                .then_some(DisulfideBreakSite::Sub {
                    ref_aa: Residue::C,
                    pos: ConstructPos1::new(75).expect("pos 75"),
                    cand_aa: Residue::A,
                }),
            site_annotation: BatchSiteAnnotation {
                site: guards.breaks_3d_disulfide().then(|| "75:SS".to_owned()),
                guards,
            },
            delta_mass_da: None,
            unmodeled_3d_sites: Vec::new(),
            has_template_mismatch_abstained: false,
        })
    }

    fn safety_tier_test_entries() -> Vec<ConstructBatchRankEntry> {
        let ss = EffectClassStructuralGuards::EMPTY.with_disulfide_break();
        let ptm = EffectClassStructuralGuards::EMPTY.with_covalent_ptm_gap();
        let none = EffectClassStructuralGuards::EMPTY;
        [
            (0, "C75A", 0.82, Some(0.82), Some(-1.075), ss, false),
            (1, "C123S_orphan", 0.65, None, Some(-0.20), ss, true),
            (
                2,
                "L40P_3d_destab",
                -0.80,
                Some(-0.75),
                Some(-1.25),
                none,
                false,
            ),
            (
                8,
                "N239Y_discordant",
                0.60,
                Some(0.80),
                Some(-1.25),
                none,
                false,
            ),
            (
                3,
                "M182T_safe_ben",
                0.95,
                Some(0.95),
                Some(0.30),
                none,
                false,
            ),
            (4, "WT", 0.00, Some(0.00), Some(0.00), none, false),
            (
                5,
                "A184V_safe_neut",
                -0.35,
                Some(-0.35),
                Some(-0.15),
                none,
                false,
            ),
            (9, "S65T_ptm_ok", -0.20, Some(-0.20), None, ptm, false),
            (10, "Y66A_ptm_ko", -5.50, Some(-5.50), None, ptm, false),
            (
                6,
                "S70A_evo_severe",
                -8.50,
                Some(-8.50),
                Some(-0.20),
                none,
                false,
            ),
            (
                7,
                "V90A_mild_3d",
                -1.10,
                Some(-1.10),
                Some(-1.05),
                none,
                false,
            ),
        ]
        .into_iter()
        .map(|(i, l, c, m, p, g, o)| make_safety_tier_test_entry(i, l, c, m, p, g, o))
        .collect()
    }

    #[test]
    fn issue_2_1_tem1_c75a_disulfide_penalty_and_strict_composite_monotonicity() {
        let mut entries = safety_tier_test_entries();
        let expected_classes = [
            (0, MutationalEffectClass::Destabilizing3d),
            (1, MutationalEffectClass::Destabilizing3d),
            (2, MutationalEffectClass::Destabilizing3d),
            (3, MutationalEffectClass::DiscordantMsa3d),
            (7, MutationalEffectClass::CovalentPtmGap),
            (8, MutationalEffectClass::CovalentPtmGap),
            (9, MutationalEffectClass::EvolutionarilyIntolerant),
            (10, MutationalEffectClass::Destabilizing3d),
        ];
        for (idx, expected) in expected_classes {
            assert_eq!(entries[idx].effect_class, Some(expected));
        }
        assert!(
            entries[0]
                .composite_score
                .is_some_and(|s| s <= DISULFIDE_BREAK_MAX_COMPOSITE_BITS),
            "C75A must carry folded disulfide penalty <= {DISULFIDE_BREAK_MAX_COMPOSITE_BITS}: {:?}",
            entries[0]
        );
        assert!(
            entries[0]
                .primary_edit
                .as_deref()
                .is_some_and(|pe| pe.contains("C75A (SS-break, -5.18)")),
            "C75A primary_edit must reflect penalized score: {:?}",
            entries[0].primary_edit
        );

        sort_and_rank_batch_entries(&mut entries);
        let ordered_labels: Vec<&str> =
            entries.iter().map(|e| e.construct_label.as_str()).collect();
        assert_eq!(
            ordered_labels,
            vec![
                "M182T_safe_ben",
                "N239Y_discordant",
                "WT",
                "S65T_ptm_ok",
                "A184V_safe_neut",
                "L40P_3d_destab",
                "V90A_mild_3d",
                "C75A",
                "C123S_orphan",
                "Y66A_ptm_ko",
                "S70A_evo_severe",
            ]
        );
        for pair in entries.windows(2) {
            assert!(
                pair[0].composite_score.expect("a") >= pair[1].composite_score.expect("b"),
                "leaderboard must be strictly monotonic in composite_score DESC: {:?} vs {:?}",
                pair[0],
                pair[1]
            );
        }
        for (i, e) in entries.iter().enumerate() {
            assert_eq!(e.rank, u32::try_from(i + 1).ok());
        }
    }

    #[test]
    fn sort_and_rank_assigns_none_to_unscored_and_outlier_entries() {
        let mut entries = vec![
            ConstructBatchRankEntry {
                rank: Some(99),
                construct_idx: 3,
                construct_label: "P47S_unscored".to_owned(),
                status: BatchVariantStatus::UnscoredOutsideCoverage,
                mutated_sites: 1,
                composite_score: None,
                msa_delta_e: None,
                delta_e_epistatic: None,
                mpnn_3d_delta_e: None,
                ultraconserved_violations: 0,
                effect_class: None,
                unscored_positions: vec![ConstructPos1::new(47).expect("pos")],
                primary_edit: None,
                site: None,
                delta_mass_da: None,
                breaks_3d_disulfide: false,
                mpnn_3d_status: None,
                unmodeled_3d_sites: Vec::new(),
            },
            ConstructBatchRankEntry {
                rank: None,
                construct_idx: 2,
                construct_label: "C176F_lethal".to_owned(),
                status: BatchVariantStatus::Scored,
                mutated_sites: 1,
                composite_score: Some(-9.5),
                msa_delta_e: Some(-9.5),
                delta_e_epistatic: None,
                mpnn_3d_delta_e: None,
                ultraconserved_violations: 1,
                effect_class: Some(MutationalEffectClass::EvolutionarilyIntolerant),
                unscored_positions: Vec::new(),
                primary_edit: Some("C176F".to_owned()),
                site: None,
                delta_mass_da: None,
                breaks_3d_disulfide: false,
                mpnn_3d_status: None,
                unmodeled_3d_sites: Vec::new(),
            },
            ConstructBatchRankEntry {
                rank: None,
                construct_idx: 1,
                construct_label: "WT".to_owned(),
                status: BatchVariantStatus::Scored,
                mutated_sites: 0,
                composite_score: Some(0.0),
                msa_delta_e: Some(0.0),
                delta_e_epistatic: None,
                mpnn_3d_delta_e: None,
                ultraconserved_violations: 0,
                effect_class: Some(MutationalEffectClass::NearlyNeutral),
                unscored_positions: Vec::new(),
                primary_edit: None,
                site: None,
                delta_mass_da: Some(0.0),
                breaks_3d_disulfide: false,
                mpnn_3d_status: None,
                unmodeled_3d_sites: Vec::new(),
            },
            ConstructBatchRankEntry {
                rank: Some(42),
                construct_idx: 4,
                construct_label: "GFP_outlier".to_owned(),
                status: BatchVariantStatus::Outlier(BatchOutlierKind::UnalignedOutlier),
                mutated_sites: 0,
                composite_score: None,
                msa_delta_e: None,
                delta_e_epistatic: None,
                mpnn_3d_delta_e: None,
                ultraconserved_violations: 0,
                effect_class: None,
                unscored_positions: Vec::new(),
                primary_edit: None,
                site: None,
                delta_mass_da: None,
                breaks_3d_disulfide: false,
                mpnn_3d_status: None,
                unmodeled_3d_sites: Vec::new(),
            },
        ];
        sort_and_rank_batch_entries(&mut entries);
        assert_eq!(entries[0].construct_label, "WT");
        assert_eq!(entries[0].rank, Some(1));
        assert_eq!(entries[1].construct_label, "C176F_lethal");
        assert_eq!(entries[1].rank, Some(2));
        assert_eq!(entries[2].construct_label, "P47S_unscored");
        assert_eq!(entries[2].rank, None);
        assert_eq!(entries[3].construct_label, "GFP_outlier");
        assert_eq!(entries[3].rank, None);
        let wire_unscored = serde_json::to_value(&entries[2]).expect("serialize unscored");
        assert!(
            wire_unscored.get("rank").is_none(),
            "rank: None must be omitted on wire"
        );
    }

    #[test]
    fn wave8_a11_disulfide_h2_mass_ssot_slice_rebasing_and_bond_dedup() {
        use crate::biophysics::exact_mass::{
            DISULFIDE_BOND_H2_AVERAGE_DA, DISULFIDE_BOND_H2_MONO_DA,
        };
        use crate::epistasis::site_context::{
            ConstructMutationEvent, count_distinct_broken_intrachain_disulfides_aligned,
        };
        use crate::types::ConstructPos1;

        assert!((DISULFIDE_BOND_H2_MONO_DA - 2.015_650_064_46).abs() < 1e-6);
        assert!((DISULFIDE_BOND_H2_AVERAGE_DA - 2.015_88).abs() < 1e-5);
        assert_eq!(core::mem::size_of::<DisulfideRedoxState>(), 1);
        assert_eq!(core::mem::size_of::<Option<DisulfideRedoxState>>(), 1);

        // Build a 100-aa sequence with:
        // - Bond 1: Cys10 <-> Cys30 (intra-chain)
        // - Bond 2: Cys15 <-> Cys40 (intra-chain)
        // - Inter-chain half-cystine: Cys50 (DISULFIDE flag, partner = None)
        // - Cross-boundary bond: Cys3 <-> Cys60 (will cross slice_range(5, 95))
        let mut wt = vec![Residue::A; 100];
        for &p1 in &[3usize, 10, 15, 30, 40, 50, 60] {
            wt[p1 - 1] = Residue::C;
        }
        let mut track = PerResidue3dSiteTrack::empty(100);
        let set_bond = |t: &mut PerResidue3dSiteTrack, a: u16, b: u16| {
            t.entries[usize::from(a - 1)]
                .flags
                .set(Site1dFlags::DISULFIDE);
            t.entries[usize::from(a - 1)].disulfide_partner_pos1 = ConstructPos1::new(b);
            t.entries[usize::from(b - 1)]
                .flags
                .set(Site1dFlags::DISULFIDE);
            t.entries[usize::from(b - 1)].disulfide_partner_pos1 = ConstructPos1::new(a);
        };
        set_bond(&mut track, 10, 30);
        set_bond(&mut track, 15, 40);
        set_bond(&mut track, 3, 60);
        track.entries[49].flags.set(Site1dFlags::DISULFIDE); // inter-chain: partner = None

        let sub = |p: u16| ConstructMutationEvent::Sub {
            pos1: ConstructPos1::new(p).expect("nonzero pos1"),
        };
        let count = |evs: &[ConstructMutationEvent]| {
            count_distinct_broken_intrachain_disulfides_aligned(&track, evs, 100, 0, 100)
        };
        let wt_mono = monoisotopic_mass_da_for_residues(&wt);
        // Single C10A: -31.9721 Da reduced, -29.9564 Da oxidized (+1 * H2_MONO).
        let mut c10a = wt.clone();
        c10a[9] = Residue::A;
        let k_c10a = count(&[sub(10)]);
        assert_eq!(k_c10a, 1);
        assert_eq!(
            compute_cand_delta_mass_da_with_redox(
                &c10a,
                wt_mono,
                k_c10a,
                DisulfideRedoxState::Reduced
            ),
            Some(-31.9721)
        );
        assert_eq!(
            compute_cand_delta_mass_da_with_redox(
                &c10a,
                wt_mono,
                k_c10a,
                DisulfideRedoxState::Oxidized
            ),
            Some(-29.9564)
        );
        // Same-bond double knockout C10A+C30A -> k == 1 (+1 * H2, NOT +2).
        assert_eq!(count(&[sub(10), sub(30)]), 1);
        // Cross-bond double knockout C10A+C15A -> k == 2 (+2 * H2).
        assert_eq!(count(&[sub(10), sub(15)]), 2);
        // Multi-bond DelSpan(9..=16) covers BOTH Cys10 and Cys15 -> k == 2!
        assert_eq!(
            count(&[ConstructMutationEvent::DelSpan {
                start1: 9,
                end1: 16
            }]),
            2
        );
        // DelSpan(9..=11) + Sub(C30A) hit the SAME bond (10, 30) -> k == 1!
        assert_eq!(
            count(&[
                ConstructMutationEvent::DelSpan {
                    start1: 9,
                    end1: 11
                },
                sub(30),
            ]),
            1
        );
        // Inter-chain Cys50 (disulfide_partner_pos1 == None) -> k == 0 (0 Da H2 delta).
        assert_eq!(count(&[sub(50)]), 0);
    }

    #[test]
    fn wave8_a11_site_track_slice_rebasing_and_over_32_bonds() {
        use crate::epistasis::site_context::{
            ConstructMutationEvent, count_distinct_broken_intrachain_disulfides_aligned,
        };
        use crate::types::ConstructPos1;

        let mut track = PerResidue3dSiteTrack::empty(100);
        let set_bond = |t: &mut PerResidue3dSiteTrack, a: u16, b: u16| {
            t.entries[usize::from(a - 1)]
                .flags
                .set(Site1dFlags::DISULFIDE);
            t.entries[usize::from(a - 1)].disulfide_partner_pos1 = ConstructPos1::new(b);
            t.entries[usize::from(b - 1)]
                .flags
                .set(Site1dFlags::DISULFIDE);
            t.entries[usize::from(b - 1)].disulfide_partner_pos1 = ConstructPos1::new(a);
        };
        set_bond(&mut track, 10, 30);
        set_bond(&mut track, 3, 60);
        let sub = |p: u16| ConstructMutationEvent::Sub {
            pos1: ConstructPos1::new(p).expect("nonzero pos1"),
        };

        // `slice_range(5, 95)`: rebases (10, 30) -> (5, 25), clears cross-boundary (3, 60) -> None!
        let sliced = track.slice_range(5, 95);
        assert_eq!(sliced.entries.len(), 90);
        assert_eq!(
            sliced.entries[4].disulfide_partner_pos1,
            ConstructPos1::new(25)
        );
        assert_eq!(
            sliced.entries[24].disulfide_partner_pos1,
            ConstructPos1::new(5)
        );
        assert_eq!(
            sliced.entries[54].disulfide_partner_pos1, None,
            "Cross-boundary Cys60 (partner Cys3 excised by slice) must clear partner to None"
        );
        let ev_same_bond = [sub(10), sub(30)];
        assert_eq!(
            count_distinct_broken_intrachain_disulfides_aligned(&sliced, &ev_same_bond, 100, 5, 90),
            1,
            "Same-bond double knockout on sliced track with offset0=5 must deduplicate to k=1"
        );
        let ev_cross_boundary = [sub(60)];
        assert_eq!(
            count_distinct_broken_intrachain_disulfides_aligned(
                &sliced,
                &ev_cross_boundary,
                100,
                5,
                90,
            ),
            0,
            "Cross-boundary sliced Cys60 must contribute 0 Da H2 delta"
        );

        // > 32 intra-chain disulfide pairs (36 bonds): bond #36 deduplicates cleanly.
        let mut rich_track = PerResidue3dSiteTrack::empty(200);
        for k in 0u16..36 {
            let a = k * 5 + 1;
            let b = k * 5 + 4;
            set_bond(&mut rich_track, a, b);
        }
        let ev_36th = [sub(176), sub(179)];
        assert_eq!(
            count_distinct_broken_intrachain_disulfides_aligned(&rich_track, &ev_36th, 200, 0, 200),
            1
        );
    }
}
