//! Hoisted Construct Batch Evaluation, Parent Anchoring, and Shared Leaderboard Assembly
//! (`pvault_core::epistasis::batch_eval`).

use super::batch_frame::{
    CandFrameSlices, ParentConstructFrame, analyze_parent_anchored_construct_diff,
    strip_non_homologous_terminal_cassette_detailed,
};
use super::evaluator::{
    HoistedClusterEpistasisTable, InitiatorMetNormalization, ScoredIndelEvent,
    ScratchMutationScanParams, retained_parent_indel_baseline_for_cand,
};
use super::indel_3d::Indel3dContext;
use super::indel_hmm::IndelRunSpan;
use super::mutation_spec::ExplicitParentEditAlignment;
use super::parent_projection::{ParentCentroidProjection, ParentMediatedProjectionMode};
use super::parsers::{
    DisulfideBreakSite, PrimaryEditCandidate, parse_labeled_construct_sequence_tolerant_into,
};
use super::potts::{MAX_POTTS_ACTIVE_COLS, PottsDirectCouplingModel};
use super::site_context::{
    BatchEvalResult, BatchLeaderboardMeta, BatchMultiMutantMode, BatchOutlierKind,
    BatchStruct3dStatus, BatchVariantStatus, PerResidue3dSiteTrack, Site1dFlags,
    events_break_3d_disulfide_aligned, format_bounded_site_context_aligned,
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

/// Per-column parent anchor baseline contribution (`12 B`, `INV-2`, `Bug 1.7`) hoisted once so
/// candidates deleting parent columns subtract only the kept-column parent baseline over
/// $C_{\text{kept}}$ rather than receiving phantom credit for deleted non-centroid parent sites.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct ParentColBaseline {
    pure_indep: f32,
    eff_epi: f32,
    fused: f32,
}

const _: () = assert!(core::mem::size_of::<ParentColBaseline>() == 12);

/// Unified post-anchor Potts pairwise contribution for a `ParentAnchored` multi-mutant candidate
/// (`8 B`, `INV-3`, `Gap 2.1`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct CandidatePottsContribution {
    delta_j_bits: f32,
    evaluated_multi_sub: bool,
}

struct EvaluatedBatchParent {
    at_col: Vec<Option<Residue>>,
    pure_msa_indep: f32,
    effective_msa_epi: f32,
    fused_total: f32,
    indel_indep_bits: f32,
    indel_events: Vec<ScoredIndelEvent>,
    col_baselines: Vec<ParentColBaseline>,
}

/// Resolved candidate cargo slice paired with whether explicit parent edit pairs were rebased.
#[derive(Copy, Clone, Debug)]
struct ResolvedCandidateCargo<'r> {
    stripped: TerminalCassetteStripResult<'r>,
    has_explicit_pairs: bool,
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
/// Amortizes parent cassette stripping, parent alignment/scoring, and bounded (`<= 8.5 MiB`)
/// [`ParentGotohCheckpointCache`] construction across all candidates and streaming chunks while
/// guaranteeing bit-identical scores to full-length Gotoh DP.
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
    indel_3d_context: Option<Indel3dContext<'a>>,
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
            indel_3d_context: self.indel_3d_context,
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
            self.table.compute_anchor_col_baselines(&anchor_cand.at_col)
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
        let batch_fitness_source = FitnessSource::AnalyticalMsaFallback;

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
        let rank_site_track = auto_anchor_raw_owned
            .is_none()
            .then_some(self.site_track)
            .flatten();
        let expressed_parent_mono_da =
            self.resolve_expressed_parent_mono_da(ranking_mode, auto_anchor_raw_owned.as_deref());
        let rank_ctx = BatchRankBuildCtx {
            ranking_mode,
            anchor,
            auto_anchor_cand_idx,
            parent_frame: parent_frame.as_ref(),
            site_track: rank_site_track,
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
        let meta = self.build_batch_leaderboard_meta(
            ranking_mode,
            batch_fitness_source,
            multi_mutant_mode,
            &entries,
        );
        Ok(BatchEvalResult { meta, entries })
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
        entries: &[ConstructBatchRankEntry],
    ) -> BatchLeaderboardMeta {
        BatchLeaderboardMeta {
            ranking_mode,
            fitness_source,
            msa_neff: self
                .table
                .effective_neff
                .is_finite()
                .then_some(self.table.effective_neff),
            vep_model: None,
            multi_mutant_mode,
            epistemic_note: BatchLeaderboardMeta::build_epistemic_note(fitness_source, entries),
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
                        )
                        .delta_j_bits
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
    fused_total: f32,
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
    indel_3d_context: Option<Indel3dContext<'a>>,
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
    fused_total: f32,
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

    /// Prepares a reusable, `Send + Sync` [`PreparedBatchEvaluator`] hoisting parent alignment and
    /// bounded (`<= 8.5 MiB`) [`ParentGotohCheckpointCache`] checkpoints once across all
    /// candidates or streaming chunks (`INV-BATCH-EVAL-FASTPATH-1..3`).
    #[must_use]
    pub fn prepare_batch_evaluator<'a>(
        &'a self,
        opts: BatchEvalOptions<'a>,
    ) -> PreparedBatchEvaluator<'a> {
        let c_len = self.centroid_residues.len();
        let min_aligned_cols_global = min_batch_aligned_cols(c_len);
        let ResolvedBatchParent {
            validated_parent,
            parent_projection,
            parent_raw_residues,
            parent_stripped,
            effective_policy,
            effective_env,
        } = self.resolve_batch_parent_and_envelope(&opts, min_aligned_cols_global);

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
            indel_3d_context: opts.indel_3d_context,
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
        let col_baselines = self.compute_anchor_col_baselines(&at_col);
        ResolvedBatchParent {
            validated_parent: Some(EvaluatedBatchParent {
                at_col,
                pure_msa_indep: scan.delta_e_indep,
                effective_msa_epi: scan.delta_e_epistatic,
                fused_total: scan.delta_e_indep + scan.delta_e_epistatic,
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
    ) -> Vec<ParentColBaseline> {
        let len = self.centroid_residues.len().min(anchor_at_col.len());
        let mut out = vec![ParentColBaseline::default(); len];
        let mut any_nonzero = false;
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
            *slot = ParentColBaseline {
                pure_indep: di,
                eff_epi: de,
                fused: di + de,
            };
            if slot.pure_indep != 0.0 || slot.eff_epi != 0.0 || slot.fused != 0.0 {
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
        CandidatePottsContribution {
            delta_j_bits,
            evaluated_multi_sub: true,
        }
    }

    /// Evaluates the pure analytical MSA single-site contribution to `composite_score` for an
    /// MSA-covered substitution (`INV-BATCH-DISPLAY-COHERENCE-1`).
    pub(super) fn msa_single_site_delta_e_for_defect(
        &self,
        col_idx: usize,
        ref_aa: Residue,
        cand_aa: Residue,
    ) -> f32 {
        let (ci, ce) = self.site_delta_e_parts(col_idx, cand_aa);
        let (pi, pe) = self.site_delta_e_parts(col_idx, ref_aa);
        (ci - pi) + (ce - pe)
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
            fused_total: 0.0,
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
        CandidateCoreOutcome {
            mutated_sites: scan.total_mutated_positions,
            pure_msa_indep: scan.delta_e_indep,
            effective_msa_epi: scan.delta_e_epistatic,
            fused_total: scan.delta_e_indep + scan.delta_e_epistatic,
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
            fused_total: core.fused_total,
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
pub fn min_batch_aligned_cols(ref_span_len: usize) -> u16 {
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
    Some(BatchScoreAnchor {
        pure_msa_indep,
        effective_msa_epi,
        fused_total,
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
            b.pure_indep != 0.0 || b.eff_epi != 0.0 || b.fused != 0.0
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
            },
            retained_indel_bits: masked_indel.retained_indel_bits,
        };
    }
    let mut pure_indep = 0.0_f32;
    let mut eff_epi = 0.0_f32;
    let mut fused = 0.0_f32;
    for col_idx in 0..len {
        if anchor_at_col[col_idx].is_some() && cand_at_col[col_idx].is_some() {
            let b = mask.col_baselines[col_idx];
            pure_indep += b.pure_indep;
            eff_epi += b.eff_epi;
            fused += b.fused;
        }
    }
    MaskedBatchScoreAnchor {
        anchor: BatchScoreAnchor {
            pure_msa_indep: pure_indep + masked_indel.retained_indel_bits,
            effective_msa_epi: eff_epi,
            fused_total: fused + masked_indel.retained_indel_bits,
        },
        retained_indel_bits: masked_indel.retained_indel_bits,
    }
}

/// Named 4-axis return ADT for [`compute_parent_anchored_axis_scores`] and `PVVEP07` batch
/// leaderboard assembly, eliminating positional tuple transposition risk across MSA independent,
/// MSA epistatic, 3D structural, and composite axes.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ParentAnchoredAxisScores {
    pub evo_delta_e: Option<f32>,
    pub delta_e_epistatic: Option<f32>,
    pub struct3d_delta_e: Option<f32>,
    pub composite_score: Option<f32>,
}

/// Validates batch candidate slice bounds (`1..=MAX_CONSTRUCT_BATCH_SIZE`) identically across
/// analytical MSA and neural `PVVEP07` batch evaluators.
pub fn validate_batch_construct_seqs(construct_seqs: &[String]) -> anyhow::Result<()> {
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
/// [`BatchMultiMutantMode::PairwiseCoupled`] when pairwise couplings (`PVVEP07` `J_ij` or Potts)
/// were evaluated on at least one `ParentAnchored` multi-mutant (`INV-3`) and
/// [`BatchMultiMutantMode::AdditiveSingleSite`] otherwise.
#[inline]
#[must_use]
pub fn detect_batch_multi_mutant_mode(
    entries: &[ConstructBatchRankEntry],
    pairwise_coupled_active: bool,
) -> Option<BatchMultiMutantMode> {
    let has_multi = entries
        .iter()
        .any(|e| e.status == BatchVariantStatus::Scored && e.mutated_sites >= 2);
    if !has_multi {
        return None;
    }
    Some(if pairwise_coupled_active {
        BatchMultiMutantMode::PairwiseCoupled
    } else {
        BatchMultiMutantMode::AdditiveSingleSite
    })
}

#[inline]
#[must_use]
pub fn clean_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[derive(Copy, Clone)]
struct BatchRankBuildCtx<'a> {
    ranking_mode: BatchRankingMode,
    anchor: Option<BatchScoreAnchor>,
    auto_anchor_cand_idx: Option<usize>,
    parent_frame: Option<&'a ParentConstructFrame<'a>>,
    site_track: Option<&'a PerResidue3dSiteTrack>,
    expressed_parent_mono_da: Option<f64>,
    disulfide_redox: DisulfideRedoxState,
    anchor_mask: BatchAnchorMaskCtx<'a>,
    potts_model: Option<&'a PottsDirectCouplingModel>,
    explicit_edits: Option<&'a [ExplicitParentEditAlignment]>,
}

#[inline]
#[must_use]
pub fn monoisotopic_mass_da_for_residues(residues: &[Residue]) -> Option<f64> {
    crate::biophysics::ElementalFormula::from_residues(residues)
        .map(crate::biophysics::ElementalFormula::monoisotopic_mass_da)
}

#[inline]
#[must_use]
pub fn compute_delta_mass_da_from_mono_with_redox(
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
pub fn compute_cand_delta_mass_da_with_redox(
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
pub fn compute_cand_delta_mass_da(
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
pub struct SiteTrackFrameSpan {
    pub raw_parent_len: usize,
    pub cargo_offset0: usize,
    pub cargo_len: usize,
}

/// Unified bounded `RM-171` site-context string and 1-byte [`EffectClassStructuralGuards`] flags
/// for a `ParentAnchored` batch entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BatchSiteAnnotation {
    pub site: Option<String>,
    pub guards: EffectClassStructuralGuards,
}

#[must_use]
pub fn resolve_batch_site_annotation_with_chromophore(
    site_track: Option<&PerResidue3dSiteTrack>,
    events: &[super::site_context::ConstructMutationEvent],
    mutated_sites: u16,
    span: SiteTrackFrameSpan,
    triad_mode: super::site_context::ChromophoreTriadCheckMode<'_>,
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
    let guards = track.extract_structural_guards_for_events_with_mode(
        events,
        span.raw_parent_len,
        span.cargo_offset0,
        span.cargo_len,
        triad_mode,
    );
    BatchSiteAnnotation { site, guards }
}

#[must_use]
pub fn resolve_batch_site_annotation(
    site_track: Option<&PerResidue3dSiteTrack>,
    events: &[super::site_context::ConstructMutationEvent],
    mutated_sites: u16,
    span: SiteTrackFrameSpan,
) -> BatchSiteAnnotation {
    resolve_batch_site_annotation_with_chromophore(
        site_track,
        events,
        mutated_sites,
        span,
        super::site_context::ChromophoreTriadCheckMode::FlagOnly,
    )
}

/// Canonical fail-closed status when a mutated/non-finite candidate has no finite composite score.
#[inline]
#[must_use]
pub const fn fallback_unscored_batch_status(
    unscored_positions: &[ConstructPos1],
) -> BatchVariantStatus {
    if unscored_positions.is_empty() {
        BatchVariantStatus::Outlier(BatchOutlierKind::UnalignedOutlier)
    } else {
        BatchVariantStatus::UnscoredOutsideCoverage
    }
}

pub struct UnscoredBatchEntrySpec {
    pub construct_idx: u16,
    pub construct_label: String,
    pub status: BatchVariantStatus,
    pub mutated_sites: u16,
    pub ultraconserved_violations: u16,
    pub unscored_positions: Vec<ConstructPos1>,
    pub delta_mass_da: Option<f64>,
    pub unmodeled_3d_sites: Vec<ConstructPos1>,
    pub has_outside_primary_3d_domain: bool,
    pub has_template_mismatch_abstained: bool,
    pub site_annotation: BatchSiteAnnotation,
}

#[must_use]
pub fn unscored_batch_rank_entry(spec: UnscoredBatchEntrySpec) -> ConstructBatchRankEntry {
    let struct3d_status = if spec.status.is_outlier() {
        None
    } else if spec.site_annotation.guards.hits_covalent_ptm_gap() {
        Some(BatchStruct3dStatus::CovalentPtmGap)
    } else if !spec.unmodeled_3d_sites.is_empty() {
        Some(BatchStruct3dStatus::UnmodeledBackboneGap)
    } else if spec.has_outside_primary_3d_domain {
        Some(BatchStruct3dStatus::OutsidePrimary3dDomain)
    } else if spec.has_template_mismatch_abstained {
        Some(BatchStruct3dStatus::TemplateMismatchAbstained)
    } else {
        None
    };
    let unmodeled_3d_sites = if matches!(
        struct3d_status,
        Some(BatchStruct3dStatus::CovalentPtmGap | BatchStruct3dStatus::UnmodeledBackboneGap)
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
        evo_delta_e: None,
        delta_e_epistatic: None,
        struct3d_delta_e: None,
        ultraconserved_violations: spec.ultraconserved_violations,
        effect_class: None,
        unscored_positions: spec.unscored_positions,
        primary_edit: None,
        site,
        delta_mass_da: spec.delta_mass_da,
        breaks_3d_disulfide: false,
        struct3d_status,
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
/// analytical MSA (`batch_eval.rs`) and neural `PVVEP07` batch evaluation.
pub struct ScoredBatchEntrySpec {
    pub construct_idx: u16,
    pub construct_label: String,
    pub ranking_mode: BatchRankingMode,
    pub mutated_sites: u16,
    pub scored_edit_count: u16,
    pub scores: ParentAnchoredAxisScores,
    pub ultraconserved_violations: u16,
    pub effect_class: Option<MutationalEffectClass>,
    pub unscored_positions: Vec<ConstructPos1>,
    pub primary_edit: Option<PrimaryEditCandidate>,
    pub disulfide_break_site: Option<DisulfideBreakSite>,
    pub disulfide_break_individual_score: Option<f32>,
    pub site_annotation: BatchSiteAnnotation,
    pub delta_mass_da: Option<f64>,
    pub unmodeled_3d_sites: Vec<ConstructPos1>,
    pub has_outside_primary_3d_domain: bool,
    pub has_template_mismatch_abstained: bool,
}

#[must_use]
pub fn scored_batch_rank_entry(spec: ScoredBatchEntrySpec) -> ConstructBatchRankEntry {
    let struct3d_status = if spec.site_annotation.guards.hits_covalent_ptm_gap() {
        Some(BatchStruct3dStatus::CovalentPtmGap)
    } else if !spec.unmodeled_3d_sites.is_empty() {
        Some(BatchStruct3dStatus::UnmodeledBackboneGap)
    } else if spec.has_outside_primary_3d_domain {
        Some(BatchStruct3dStatus::OutsidePrimary3dDomain)
    } else if spec.has_template_mismatch_abstained {
        Some(BatchStruct3dStatus::TemplateMismatchAbstained)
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
        let display_score = if spec.scored_edit_count <= 1 {
            composite_score.unwrap_or(DISULFIDE_BREAK_MAX_COMPOSITE_BITS)
        } else {
            spec.disulfide_break_individual_score
                .filter(|s| s.is_finite())
                .or_else(|| spec.primary_edit.map(PrimaryEditCandidate::score_bits))
                .or(composite_score)
                .unwrap_or(DISULFIDE_BREAK_MAX_COMPOSITE_BITS)
        };
        let site = spec
            .disulfide_break_site
            .unwrap_or(DisulfideBreakSite::Generic);
        Some(PrimaryEditCandidate::DisulfideBreak {
            site,
            penalized_score: display_score,
        })
    } else if spec.ranking_mode == BatchRankingMode::ParentAnchored
        && spec.scored_edit_count == 1
        && let (Some(pe), Some(comp)) = (spec.primary_edit, composite_score)
    {
        Some(pe.with_resolved_verdict_score(comp, spec.scores.struct3d_delta_e))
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
        evo_delta_e: spec.scores.evo_delta_e,
        delta_e_epistatic: spec.scores.delta_e_epistatic,
        struct3d_delta_e: spec.scores.struct3d_delta_e,
        ultraconserved_violations: spec.ultraconserved_violations,
        effect_class: verdict.effect_class,
        unscored_positions: spec.unscored_positions,
        primary_edit: verdict.primary_edit.map(PrimaryEditCandidate::render),
        site: spec.site_annotation.site,
        delta_mass_da: spec.delta_mass_da,
        breaks_3d_disulfide: verdict.breaks_3d_disulfide,
        struct3d_status,
        unmodeled_3d_sites: spec.unmodeled_3d_sites,
    }
}

fn compute_parent_anchored_axis_scores(
    cand: &EvaluatedBatchCandidate,
    diff: &super::batch_frame::ConstructDiffOutcome,
    eff_anchor: Option<BatchScoreAnchor>,
    potts: CandidatePottsContribution,
) -> ParentAnchoredAxisScores {
    if diff.mutated_sites == 0 {
        return ParentAnchoredAxisScores {
            evo_delta_e: Some(0.0),
            delta_e_epistatic: Some(0.0),
            struct3d_delta_e: None,
            composite_score: Some(0.0),
        };
    }
    let (anc_indep, anc_epi, anc_fused) = eff_anchor.map_or((0.0, 0.0, 0.0), |a| {
        (a.pure_msa_indep, a.effective_msa_epi, a.fused_total)
    });
    let delta_e_epistatic = (diff.s_msa_count > 0)
        .then(|| clean_zero_f32((cand.effective_msa_epi - anc_epi) + potts.delta_j_bits));
    let evo_delta_e = (diff.s_msa_count > 0).then(|| {
        clean_zero_f32(
            (cand.pure_msa_indep - anc_indep)
                + (cand.effective_msa_epi - anc_epi)
                + potts.delta_j_bits,
        )
    });
    let raw_comp = (cand.fused_total - anc_fused) + potts.delta_j_bits;
    let composite_score = raw_comp.is_finite().then(|| clean_zero_f32(raw_comp));
    ParentAnchoredAxisScores {
        evo_delta_e,
        delta_e_epistatic,
        struct3d_delta_e: None,
        composite_score,
    }
}

#[inline]
fn classify_parent_anchored_entry_effect(
    composite_score: f32,
    scores: ParentAnchoredAxisScores,
    site_guards: EffectClassStructuralGuards,
) -> MutationalEffectClass {
    MutationalEffectClass::classify(MutationalEffectClassInput {
        composite_score,
        msa_total_delta_e: scores.evo_delta_e,
        struct3d_delta_e: scores.struct3d_delta_e,
        fitness_source: FitnessSource::AnalyticalMsaFallback,
        guards: site_guards,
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
            unmodeled_3d_sites: Vec::new(),
            has_outside_primary_3d_domain: false,
            has_template_mismatch_abstained: false,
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
        ctx.site_track,
    )
}

fn collect_analytical_batch_cargo_subs(
    frame: &ParentConstructFrame<'_>,
    cand: &EvaluatedBatchCandidate,
    explicit_edits: Option<&[ExplicitParentEditAlignment]>,
) -> Vec<(usize, u8)> {
    let s_end = cand
        .stripped_offset0
        .saturating_add(cand.stripped_len)
        .min(cand.raw_residues.len());
    let cand_stripped = cand
        .raw_residues
        .get(cand.stripped_offset0..s_end)
        .unwrap_or(&cand.raw_residues);
    let mut subs = Vec::new();
    if let Some(ea) = explicit_edits
        .and_then(|edits| edits.get(usize::from(cand.construct_idx)))
        .filter(|e| e.matches_lengths(frame.raw.len(), cand.raw_residues.len()))
    {
        for &(c0_u16, p0_u16) in &ea.cand_to_parent_pairs {
            let p0 = usize::from(p0_u16);
            let c0 = usize::from(c0_u16);
            if p0 >= frame.strip_offset0
                && let Some(cargo_p0) = p0.checked_sub(frame.strip_offset0)
                && cargo_p0 < frame.stripped.len()
                && let (Some(&p_aa), Some(&c_aa)) =
                    (frame.stripped.get(cargo_p0), cand.raw_residues.get(c0))
                && p_aa != c_aa
                && let Ok(alt_u8) = u8::try_from(c_aa.as_usize())
                && alt_u8 < 20
            {
                subs.push((cargo_p0, alt_u8));
            }
        }
        return subs;
    }
    if cand_stripped.len() == frame.stripped.len() {
        for (i, (&p_aa, &c_aa)) in frame.stripped.iter().zip(cand_stripped.iter()).enumerate() {
            if p_aa != c_aa
                && let Ok(alt_u8) = u8::try_from(c_aa.as_usize())
                && alt_u8 < 20
            {
                subs.push((i, alt_u8));
            }
        }
        return subs;
    }
    let proj =
        crate::types::FrameProjection::<crate::types::Construct, crate::types::Construct>::build(
            frame.stripped,
            cand_stripped,
        );
    for (i, &p_aa) in frame.stripped.iter().enumerate() {
        if let Some(c_pos) = proj.project_raw_0based(i)
            && let Some(&c_aa) = cand_stripped.get(c_pos.as_usize())
            && p_aa != c_aa
            && let Ok(alt_u8) = u8::try_from(c_aa.as_usize())
            && alt_u8 < 20
        {
            subs.push((i, alt_u8));
        }
    }
    subs
}

fn compute_parent_anchored_site_and_mass(
    cand: &EvaluatedBatchCandidate,
    diff: &super::batch_frame::ConstructDiffOutcome,
    frame: &ParentConstructFrame<'_>,
    ctx: &BatchRankBuildCtx<'_>,
) -> (BatchSiteAnnotation, Option<f64>) {
    let site_span = SiteTrackFrameSpan {
        raw_parent_len: frame.raw.len(),
        cargo_offset0: frame.strip_offset0,
        cargo_len: frame.stripped.len(),
    };
    let cargo_subs = if ctx.site_track.is_some() && diff.mutated_sites > 0 {
        collect_analytical_batch_cargo_subs(frame, cand, ctx.explicit_edits)
    } else {
        Vec::new()
    };
    let site_annotation = resolve_batch_site_annotation_with_chromophore(
        ctx.site_track,
        &diff.events,
        diff.mutated_sites,
        site_span,
        super::site_context::ChromophoreTriadCheckMode::BatchParentTrack {
            parent_cargo_residues: frame.stripped,
            cargo_offset0: frame.strip_offset0,
            cargo_subs: &cargo_subs,
        },
    );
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
    (site_annotation, delta_mass_da)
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
    let (site_annotation, delta_mass_da) =
        compute_parent_anchored_site_and_mass(&cand, &diff, frame, ctx);
    if diff.mutated_sites > 0 && diff.s_msa_count == 0 {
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
        (Some(model), Some(anchor_at_col)) if diff.s_msa_count > 0 => {
            table.evaluate_batch_candidate_potts(model, &cand.at_col, anchor_at_col)
        }
        _ => CandidatePottsContribution::default(),
    };
    let scores = compute_parent_anchored_axis_scores(&cand, &diff, eff_anchor, potts);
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
        site_annotation.guards,
    ));
    let resolved_primary_edit = (diff.mutated_sites > 0)
        .then(|| {
            diff.primary_edit_tracker
                .resolve_for_combined(composite_score)
        })
        .flatten();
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
            primary_edit: resolved_primary_edit,
            disulfide_break_site: diff.disulfide_break_site,
            disulfide_break_individual_score: diff.disulfide_break_individual_score,
            site_annotation,
            delta_mass_da,
            unmodeled_3d_sites: Vec::new(),
            has_outside_primary_3d_domain: false,
            has_template_mismatch_abstained: false,
        }),
        evaluated_potts_multi_sub: potts.evaluated_multi_sub,
    }
}

fn build_unanchored_or_divergent_entry(
    cand: EvaluatedBatchCandidate,
    ctx: &BatchRankBuildCtx<'_>,
) -> ConstructBatchRankEntry {
    let (anc_indep, anc_epi, anc_fused) = ctx.anchor.map_or((0.0, 0.0, 0.0), |a| {
        (a.pure_msa_indep, a.effective_msa_epi, a.fused_total)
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
            has_outside_primary_3d_domain: false,
            has_template_mismatch_abstained: false,
            site_annotation: BatchSiteAnnotation::default(),
        });
    }
    let effect_class = (ctx.ranking_mode == BatchRankingMode::ParentAnchored).then(|| {
        MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: comp,
            msa_total_delta_e: (msa_i.is_finite() && msa_e.is_finite()).then_some(msa_i + msa_e),
            struct3d_delta_e: None,
            fitness_source: FitnessSource::AnalyticalMsaFallback,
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
            evo_delta_e: if msa_i.is_finite() && msa_e.is_finite() {
                Some(clean_zero_f32(msa_i + msa_e))
            } else {
                msa_i.is_finite().then_some(msa_i)
            },
            delta_e_epistatic: msa_e.is_finite().then_some(msa_e),
            struct3d_delta_e: None,
            composite_score: Some(comp),
        },
        ultraconserved_violations: cand.ultraconserved_violations,
        effect_class,
        unscored_positions: Vec::new(),
        primary_edit,
        disulfide_break_site: None,
        disulfide_break_individual_score: None,
        site_annotation: BatchSiteAnnotation::default(),
        delta_mass_da,
        unmodeled_3d_sites: Vec::new(),
        has_outside_primary_3d_domain: false,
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
                    has_outside_primary_3d_domain: false,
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
pub fn sort_and_rank_batch_entries(entries: &mut [ConstructBatchRankEntry]) {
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
            fused_total: -5.0,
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
            fused_total: -1.5,
        };
        let no_potts = CandidatePottsContribution::default();

        let wt_scores = compute_parent_anchored_axis_scores(
            &base_cand,
            &ConstructDiffOutcome::default(),
            Some(anchor),
            no_potts,
        );
        assert_eq!(wt_scores.evo_delta_e, Some(0.0));
        assert_eq!(wt_scores.delta_e_epistatic, Some(0.0));
        assert_eq!(wt_scores.struct3d_delta_e, None);
        assert_eq!(wt_scores.composite_score, Some(0.0));

        let sub_diff = ConstructDiffOutcome {
            mutated_sites: 1,
            s_msa_count: 1,
            events: vec![ConstructMutationEvent::Sub {
                pos1: ConstructPos1::new(2).expect("pos"),
            }],
            ..ConstructDiffOutcome::default()
        };
        let scores =
            compute_parent_anchored_axis_scores(&base_cand, &sub_diff, Some(anchor), no_potts);
        assert_eq!(scores.evo_delta_e, Some(-3.5));
        assert_eq!(scores.delta_e_epistatic, Some(-1.25));
        assert_eq!(scores.struct3d_delta_e, None);
        assert_eq!(scores.composite_score, Some(-3.5));

        let potts_contrib = CandidatePottsContribution {
            delta_j_bits: -1.5,
            evaluated_multi_sub: true,
        };
        let potts_scores =
            compute_parent_anchored_axis_scores(&base_cand, &sub_diff, Some(anchor), potts_contrib);
        assert_eq!(potts_scores.evo_delta_e, Some(-5.0));
        assert_eq!(potts_scores.delta_e_epistatic, Some(-2.75));
        assert_eq!(potts_scores.composite_score, Some(-5.0));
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
            has_outside_primary_3d_domain: false,
            has_template_mismatch_abstained: false,
            site_annotation: BatchSiteAnnotation::default(),
        });
        assert_eq!(outlier_entry.struct3d_status, None);
        assert!(outlier_entry.unmodeled_3d_sites.is_empty());
    }

    fn make_safety_tier_test_entry(
        idx: u16,
        label: &str,
        comp: f32,
        msa: Option<f32>,
        struct3d: Option<f32>,
        guards: EffectClassStructuralGuards,
        is_3d_only: bool,
    ) -> ConstructBatchRankEntry {
        let fitness_source = if is_3d_only {
            FitnessSource::Pvvep3dOnly
        } else if struct3d.is_some() {
            FitnessSource::PvvepDual3dEvo
        } else {
            FitnessSource::AnalyticalMsaFallback
        };
        let ec = MutationalEffectClass::classify(MutationalEffectClassInput {
            composite_score: comp,
            msa_total_delta_e: msa,
            struct3d_delta_e: struct3d,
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
                evo_delta_e: msa,
                delta_e_epistatic: (!is_3d_only).then_some(0.0),
                struct3d_delta_e: struct3d,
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
            disulfide_break_individual_score: None,
            site_annotation: BatchSiteAnnotation {
                site: guards.breaks_3d_disulfide().then(|| "75:SS".to_owned()),
                guards,
            },
            delta_mass_da: None,
            unmodeled_3d_sites: Vec::new(),
            has_outside_primary_3d_domain: false,
            has_template_mismatch_abstained: false,
        })
    }

    fn safety_tier_test_entries() -> Vec<ConstructBatchRankEntry> {
        let ss = EffectClassStructuralGuards::EMPTY.with_disulfide_break();
        let ptm = EffectClassStructuralGuards::EMPTY.with_covalent_ptm_gap();
        let none = EffectClassStructuralGuards::EMPTY;
        let l2e = core::f32::consts::LOG2_E;
        [
            (0, "C75A", 0.82, Some(0.82), Some(-1.075 * l2e), ss, false),
            (1, "C123S_orphan", 0.65, None, Some(-0.20 * l2e), ss, true),
            (
                2,
                "L40P_3d_destab",
                -0.80,
                Some(-0.75),
                Some(-1.25 * l2e),
                none,
                false,
            ),
            (
                8,
                "N239Y_discordant",
                0.60,
                Some(0.80),
                Some(-1.25 * l2e),
                none,
                false,
            ),
            (
                3,
                "M182T_safe_ben",
                0.95,
                Some(0.95),
                Some(0.30 * l2e),
                none,
                false,
            ),
            (4, "WT", 0.00, Some(0.00), Some(0.00), none, false),
            (
                5,
                "A184V_safe_neut",
                -0.35,
                Some(-0.35),
                Some(-0.15 * l2e),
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
                Some(-0.20 * l2e),
                none,
                false,
            ),
            (
                7,
                "V90A_mild_3d",
                -1.10,
                Some(-1.10),
                Some(-1.05 * l2e),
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
                evo_delta_e: None,
                delta_e_epistatic: None,
                struct3d_delta_e: None,
                ultraconserved_violations: 0,
                effect_class: None,
                unscored_positions: vec![ConstructPos1::new(47).expect("pos")],
                primary_edit: None,
                site: None,
                delta_mass_da: None,
                breaks_3d_disulfide: false,
                struct3d_status: None,
                unmodeled_3d_sites: Vec::new(),
            },
            ConstructBatchRankEntry {
                rank: None,
                construct_idx: 2,
                construct_label: "C176F_lethal".to_owned(),
                status: BatchVariantStatus::Scored,
                mutated_sites: 1,
                composite_score: Some(-9.5),
                evo_delta_e: Some(-9.5),
                delta_e_epistatic: None,
                struct3d_delta_e: None,
                ultraconserved_violations: 1,
                effect_class: Some(MutationalEffectClass::EvolutionarilyIntolerant),
                unscored_positions: Vec::new(),
                primary_edit: Some("C176F".to_owned()),
                site: None,
                delta_mass_da: None,
                breaks_3d_disulfide: false,
                struct3d_status: None,
                unmodeled_3d_sites: Vec::new(),
            },
            ConstructBatchRankEntry {
                rank: None,
                construct_idx: 1,
                construct_label: "WT".to_owned(),
                status: BatchVariantStatus::Scored,
                mutated_sites: 0,
                composite_score: Some(0.0),
                evo_delta_e: Some(0.0),
                delta_e_epistatic: None,
                struct3d_delta_e: None,
                ultraconserved_violations: 0,
                effect_class: Some(MutationalEffectClass::NearlyNeutral),
                unscored_positions: Vec::new(),
                primary_edit: None,
                site: None,
                delta_mass_da: Some(0.0),
                breaks_3d_disulfide: false,
                struct3d_status: None,
                unmodeled_3d_sites: Vec::new(),
            },
            ConstructBatchRankEntry {
                rank: Some(42),
                construct_idx: 4,
                construct_label: "GFP_outlier".to_owned(),
                status: BatchVariantStatus::Outlier(BatchOutlierKind::UnalignedOutlier),
                mutated_sites: 0,
                composite_score: None,
                evo_delta_e: None,
                delta_e_epistatic: None,
                struct3d_delta_e: None,
                ultraconserved_violations: 0,
                effect_class: None,
                unscored_positions: Vec::new(),
                primary_edit: None,
                site: None,
                delta_mass_da: None,
                breaks_3d_disulfide: false,
                struct3d_status: None,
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

    #[test]
    fn wave12_ins_junction_propagates_active_site_and_metal_ligand_excluding_disulfide() {
        use super::super::site_context::{PerResidue3dSiteTrack, Residue3dSiteEntry, Site1dFlags};
        use crate::epistasis::ConstructMutationEvent;
        let mut track = PerResidue3dSiteTrack::empty(20);
        track.entries[9] = Residue3dSiteEntry {
            flags: Site1dFlags::METAL_LIGAND.union(Site1dFlags::DISULFIDE),
            ..Residue3dSiteEntry::default()
        };
        let mut active_track = PerResidue3dSiteTrack::empty(20);
        active_track.entries[10] = Residue3dSiteEntry {
            flags: Site1dFlags::ACTIVE_SITE,
            ..Residue3dSiteEntry::default()
        };

        let ins_flank_metal = [ConstructMutationEvent::InsJunction {
            after_pos1: 10,
            inserted_len: 1,
        }];
        let guards_metal = track.extract_structural_guards_for_events(&ins_flank_metal, 20, 0, 20);
        assert!(guards_metal.hits_metal_ligand());
        assert!(
            !guards_metal.breaks_3d_disulfide(),
            "InsJunction flanking a disulfide Cys must NOT claim breaks_3d_disulfide"
        );
        assert_eq!(
            MutationalEffectClass::classify(MutationalEffectClassInput {
                composite_score: -34.92,
                msa_total_delta_e: Some(-34.92),
                struct3d_delta_e: None,
                fitness_source: FitnessSource::PvvepDual3dEvo,
                guards: guards_metal,
            }),
            MutationalEffectClass::ActiveSiteDisruption
        );

        let guards_active =
            active_track.extract_structural_guards_for_events(&ins_flank_metal, 20, 0, 20);
        assert!(guards_active.hits_active_site());
        assert_eq!(
            MutationalEffectClass::classify(MutationalEffectClassInput {
                composite_score: -12.50,
                msa_total_delta_e: Some(-12.50),
                struct3d_delta_e: None,
                fitness_source: FitnessSource::PvvepDual3dEvo,
                guards: guards_active,
            }),
            MutationalEffectClass::ActiveSiteDisruption
        );
    }

    proptest::proptest! {
        #[test]
        fn wave12_primary_edit_tracker_polarity_and_ss_break_attribution(
            s1 in -15.0f32..=-0.1f32,
            s2 in 0.1f32..=15.0f32,
            ss1 in -12.0f32..=-1.0f32,
            ss2 in -20.0f32..=-1.0f32,
        ) {
            use super::super::parsers::{
                DisulfideBreakSite, PrimaryEditCandidate, PrimaryEditSubStyle, PrimaryEditTracker,
            };
            use crate::types::ConstructPos1;

            let p64 = ConstructPos1::new(64).expect("pos");
            let p65 = ConstructPos1::new(65).expect("pos");

            // 1. Beneficial combined > 0.0 selects the strongest positive driver (F64L), never
            //    the negative passenger (S65T).
            let mut tracker = PrimaryEditTracker::default();
            tracker.observe(PrimaryEditCandidate::Substitution {
                ref_aa: Residue::S,
                pos: p65,
                cand_aa: Residue::T,
                score_bits: s1,
                display_score: s1,
                style: PrimaryEditSubStyle::Bits,
            });
            tracker.observe(PrimaryEditCandidate::Substitution {
                ref_aa: Residue::F,
                pos: p64,
                cand_aa: Residue::L,
                score_bits: s2,
                display_score: s2,
                style: PrimaryEditSubStyle::Bits,
            });
            let pos_rendered = tracker
                .resolve_for_combined(s1 + s2 + 20.0)
                .expect("positive driver")
                .render();
            proptest::prop_assert!(pos_rendered.starts_with("F64L (+"), "got {pos_rendered}");

            // 2. Deleterious combined <= 0.0 selects the worst negative driver.
            let neg_rendered = tracker
                .resolve_for_combined(-5.0)
                .expect("negative driver")
                .render();
            proptest::prop_assert!(neg_rendered.starts_with("S65T (-"), "got {neg_rendered}");

            // 3. Multi-mutant SS-break attributes the individual site's score, never the combined
            //    double-mutant total (`ss1 + ss2 - 5.0`).
            let worst_ss = ss1.min(ss2);
            let combined_total = ss1 + ss2 - 5.0;
            let p121 = ConstructPos1::new(121).expect("pos");
            let ss_rendered = PrimaryEditCandidate::DisulfideBreak {
                site: DisulfideBreakSite::Sub {
                    ref_aa: Residue::C,
                    pos: p121,
                    cand_aa: Residue::A,
                },
                penalized_score: worst_ss,
            }
            .render();
            let expected_indiv = format!("C121A (SS-break, {worst_ss:+.2})");
            proptest::prop_assert_eq!(ss_rendered.as_str(), expected_indiv.as_str());
            proptest::prop_assert_ne!(
                ss_rendered,
                format!("C121A (SS-break, {combined_total:+.2})")
            );
        }
    }
}
