//! Windowed In-Silico Saturation Mutagenesis (Single & Double Mutant Sweeps) and Suite
//! Orchestration (`pvault_core::epistasis::dms_scan`).

use super::contacts_csr::{EpistasisGatingMode, HoistedColumn3dContacts};
use super::evaluator::{
    HoistedClusterEpistasisTable, PairwiseEpistasisSite, PairwiseMpnnSiteWeights,
};
use super::mpnn_ensemble::{
    BatchMpnnContext, CompartmentRedoxRegime, MpnnEnsembleScale, MsaFusionContext,
    OXIDIZING_DMS_REDOX_CYS_NOTE, SiteFusionBaseline, SiteFusionReliability, adaptive_mpnn_weight,
    mpnn_relative_ddg, mpnn_relative_ddg_from_baseline, mpnn_row_ref_baseline,
};
use super::msa_mi::{
    SampledRowBitmask, column_pair_damped_mi_bits_prehoisted, pairwise_epistatic_log2_bits,
};
use super::types::{
    BatchEvalOptions, BatchPairwiseEpistasisMode, BatchParentPolicy, DmsCoordinateFrame,
    DmsDoubleMutantEntry, DmsSingleMutantEntry, DmsWindowTarget, HoistedConstructSuiteReport,
    HoistedConstructSuiteRequest, WindowedDmsReport, WindowedDmsScanOptions,
};
use super::{
    DEFAULT_DMS_TOP_K, FitnessSource, MAX_DMS_WINDOW_COLS, MIN_EPISTASIS_PAIRWISE_NEFF,
    NON_GAP_BITMASK_SLOT, canonical_aa_index,
};
use crate::types::{
    CentroidCol, CentroidCol1, CentroidColSpan1, Construct, ConstructPos1, ConstructSpan1,
    FrameProjection, Residue,
};

/// Maximum stabilizing single mutants retained per distinct window site in `top_single_mutants`
/// (mirroring the `<= 3` per-pair diversity cap on `top_double_mutants`).
pub(super) const MAX_DMS_SINGLES_PER_SITE: usize = 3;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DmsSiteKey {
    Construct(ConstructPos1),
    Centroid(CentroidCol1),
}

impl DmsSiteKey {
    #[inline]
    fn from_entry(entry: &DmsSingleMutantEntry) -> Option<Self> {
        entry
            .construct_pos
            .map(Self::Construct)
            .or_else(|| entry.centroid_col.map(Self::Centroid))
    }
}

struct DmsSingleSweepOutcome {
    singles: Vec<DmsSingleMutantEntry>,
    evaluated: u32,
    any_msa_scored: bool,
    any_mpnn_3d_scored: bool,
}

struct DmsDoubleSweepOutcome {
    doubles: Vec<DmsDoubleMutantEntry>,
    evaluated: u32,
}

#[derive(Copy, Clone, Debug)]
struct CoupledColumnPair {
    col_a: usize,
    col_b: usize,
    mi_apc_bits: f32,
}

#[derive(Copy, Clone, Debug)]
struct CoupledPairMutACtx {
    c_mut_a: u32,
    c_min_a: u32,
    pmi_cross_ab: f32,
    delta_a: f32,
}

#[derive(Copy, Clone, Debug, Default)]
struct DmsSiteBlendOutcome {
    delta_bits: f32,
    mpnn_weights: PairwiseMpnnSiteWeights,
}

#[derive(Copy, Clone, Debug)]
struct PolyBitmaskEntry {
    col_idx: usize,
    start: usize,
    end: usize,
}

struct HoistedPolyBitmasks {
    entries: Vec<PolyBitmaskEntry>,
    slab: Vec<SampledRowBitmask>,
}

#[derive(Copy, Clone)]
pub(super) struct DmsMpnnColumn<'a> {
    pub(super) scale: MpnnEnsembleScale,
    pub(super) row: &'a [f32; 20],
    pub(super) baseline: SiteFusionBaseline,
}

/// Closed 3-variant per-column DMS fusion mode (`INV-KI08-5WAY-SSOT-PARITY-3`), cleanly separating
/// pure 1D `MsaOnly` from genuinely unmodeled IDR columns inside an active `MsaPlusMpnn3d` model.
#[derive(Copy, Clone)]
pub(super) enum DmsSiteFusion<'a> {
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

impl HoistedClusterEpistasisTable {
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

        let single_sweep = self.sweep_window_single_mutants(&ctx, opts);
        let mut single_mutants = single_sweep.singles;
        let evaluated_single_mutants = single_sweep.evaluated;
        let fitness_source = match (single_sweep.any_msa_scored, single_sweep.any_mpnn_3d_scored) {
            (true, true) => FitnessSource::MsaPlusMpnn3d,
            (false, true) => FitnessSource::Mpnn3dOnly,
            (_, false) => FitnessSource::MsaOnly,
        };
        sort_truncate_and_rank_dms_singles(&mut single_mutants, effective_k);

        let double_sweep = self.sweep_window_double_mutants(&ctx, opts);
        let mut double_mutants = double_sweep.doubles;
        let evaluated_double_mutants = double_sweep.evaluated;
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
            fitness_source: Some(fitness_source),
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
                    let pairwise_epistasis = if self.potts_model().is_some() {
                        BatchPairwiseEpistasisMode::PottsPairwise
                    } else {
                        BatchPairwiseEpistasisMode::Disabled
                    };
                    let batch_opts = match req.base_residues.filter(|r| !r.is_empty()) {
                        Some(base) => BatchEvalOptions {
                            parent_policy: BatchParentPolicy::ContextualParent(base),
                            reference_envelope: self.aligned_centroid_envelope(base),
                            pairwise_epistasis,
                            ..BatchEvalOptions::default()
                        },
                        None => BatchEvalOptions {
                            pairwise_epistasis,
                            ..BatchEvalOptions::default()
                        },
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
    ) -> DmsSingleSweepOutcome {
        if ctx.targets.is_empty() {
            return DmsSingleSweepOutcome {
                singles: Vec::new(),
                evaluated: 0,
                any_msa_scored: false,
                any_mpnn_3d_scored: false,
            };
        }
        let extra_locked_construct_mask = opts.extra_locked_construct_mask;
        let mpnn_context = opts.mpnn_context;
        let redox_regime = opts.redox_regime;

        let mut singles = Vec::with_capacity(ctx.targets.len() * 19);
        let mut any_msa_scored = false;
        let mut any_mpnn_3d_scored = false;
        for target in &ctx.targets {
            if self.is_dms_target_locked(target, extra_locked_construct_mask) {
                continue;
            }
            let ref_aa = target.ref_aa;

            if let Some(col_idx) = target.col_idx
                && let Some(col_1idx) = target.col_1based
            {
                any_msa_scored = true;
                any_mpnn_3d_scored |= self.sweep_dms_aligned_column_singles(
                    *target,
                    col_idx,
                    col_1idx,
                    mpnn_context,
                    redox_regime,
                    &mut singles,
                );
            } else if let Some(atom_idx) = target.mpnn_atom_override
                && let Some(mpnn) = mpnn_context
                && let Some(pos1) = target.construct_pos
            {
                let before_len = singles.len();
                Self::sweep_dms_overhang_target_singles(
                    ref_aa,
                    pos1,
                    atom_idx,
                    mpnn,
                    redox_regime,
                    &mut singles,
                );
                if singles.len() > before_len {
                    any_mpnn_3d_scored = true;
                }
            }
        }
        let evaluated = singles.len() as u32;
        DmsSingleSweepOutcome {
            singles,
            evaluated,
            any_msa_scored,
            any_mpnn_3d_scored,
        }
    }

    /// Test-only helper exposing the pre-filter single-mutant sweep for white-box cross-surface
    /// numerical parity checks on deliberately destabilizing (`composite_score <= 0.0`) mutations.
    #[cfg(test)]
    pub(super) fn sweep_window_single_mutants_unfiltered(
        &self,
        base_residues: Option<&[Residue]>,
        span_start_1idx: u16,
        span_end_1idx: u16,
        opts: WindowedDmsScanOptions<'_>,
    ) -> anyhow::Result<Vec<DmsSingleMutantEntry>> {
        let ctx = self.prepare_dms_window_context(
            base_residues,
            span_start_1idx,
            span_end_1idx,
            opts.mpnn_context,
        )?;
        Ok(self.sweep_window_single_mutants(&ctx, opts).singles)
    }

    fn sweep_dms_aligned_column_singles(
        &self,
        target: DmsWindowTargetSite,
        col_idx: usize,
        col_1idx: CentroidCol1,
        mpnn_context: Option<BatchMpnnContext<'_>>,
        redox_regime: CompartmentRedoxRegime,
        singles: &mut Vec<DmsSingleMutantEntry>,
    ) -> bool {
        let ref_aa = target.ref_aa;
        let ref_char = ref_aa.to_char();
        let (ref_indep, ref_epi) = self.site_delta_e_parts(col_idx, ref_aa);
        let display_pos = target
            .construct_pos
            .map_or(col_1idx.get(), ConstructPos1::get);
        let site_fusion = self.resolve_dms_site_fusion(mpnn_context, col_idx);
        let mapped_ref_ddg = match site_fusion {
            DmsSiteFusion::Mapped3d(col) => mpnn_row_ref_baseline(col.row, ref_aa).into_finite(),
            DmsSiteFusion::MsaOnly | DmsSiteFusion::UnmodeledIdrIn3d(_) => None,
        };
        let mut any_mpnn_3d_scored = false;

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
                        any_mpnn_3d_scored = true;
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
                delta_e_epistatic: Some(reported_epi),
                mpnn_3d_delta_e,
                ultraconserved: false,
                redox_cys_warning: redox_regime.flags_unpaired_cys(ref_aa, cand_aa),
            });
        }
        any_mpnn_3d_scored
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
                delta_e_epistatic: None,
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
    ) -> DmsDoubleSweepOutcome {
        let extra_locked_construct_mask = opts.extra_locked_construct_mask;
        let mpnn_context = opts.mpnn_context;
        let redox_regime = opts.redox_regime;
        if (self.sampled_rows == 0 && self.potts_model().is_none())
            || ctx.targets.is_empty()
            || !self.effective_neff.is_finite()
            || self.effective_neff < MIN_EPISTASIS_PAIRWISE_NEFF
        {
            return DmsDoubleSweepOutcome {
                doubles: Vec::new(),
                evaluated: 0,
            };
        }

        let candidate_pairs =
            self.select_window_coupled_column_pairs(ctx, extra_locked_construct_mask);
        let mut doubles = Vec::new();
        let mut evaluated_double_mutants = 0u32;

        for cp in candidate_pairs {
            let (col_a, col_b, mi_apc_bits) = (cp.col_a, cp.col_b, cp.mi_apc_bits);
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

        DmsDoubleSweepOutcome {
            doubles,
            evaluated: evaluated_double_mutants,
        }
    }

    #[inline]
    fn blend_dms_site_delta_parts(
        raw_indep: f32,
        raw_epi: f32,
        site_fusion: DmsSiteFusion<'_>,
        ref_aa: Residue,
        alt_aa: Residue,
    ) -> DmsSiteBlendOutcome {
        match site_fusion {
            DmsSiteFusion::MsaOnly => DmsSiteBlendOutcome {
                delta_bits: raw_indep + raw_epi,
                mpnn_weights: PairwiseMpnnSiteWeights::default(),
            },
            DmsSiteFusion::UnmodeledIdrIn3d(base) => DmsSiteBlendOutcome {
                delta_bits: base.msa_eff * raw_indep + base.msa_eff_epi() * raw_epi,
                mpnn_weights: PairwiseMpnnSiteWeights::default(),
            },
            DmsSiteFusion::Mapped3d(col) => {
                match mpnn_relative_ddg(col.row, ref_aa, alt_aa).into_finite() {
                    Some(ddg) => {
                        let terms = col.scale.asymmetric_terms_from_baseline(
                            col.baseline,
                            raw_indep,
                            raw_epi,
                            ddg,
                        );
                        let delta_bits = (terms.msa_eff_indep * raw_indep
                            + terms.w_eff * (col.scale.alpha * terms.ddg_eff))
                            + terms.msa_eff_epi * raw_epi;
                        DmsSiteBlendOutcome {
                            delta_bits,
                            mpnn_weights: PairwiseMpnnSiteWeights {
                                mapped_3d: true,
                                w_base: 1.0 - col.baseline.msa_eff,
                                w_rebal: 1.0 - terms.msa_eff_rebal,
                            },
                        }
                    }
                    None => DmsSiteBlendOutcome {
                        delta_bits: raw_indep + raw_epi,
                        mpnn_weights: PairwiseMpnnSiteWeights::default(),
                    },
                }
            }
        }
    }

    #[inline]
    pub(super) fn resolve_dms_site_fusion<'a>(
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
        a_ctx: CoupledPairMutACtx,
        b_ctx: &CoupledPairSweepB<'_>,
        doubles: &mut Vec<DmsDoubleMutantEntry>,
    ) -> u32 {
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
            let pmi_mut =
                pairwise_epistatic_log2_bits(c_mut_ab, a_ctx.c_mut_a, c_mut_b, b_ctx.n_ij);
            let epistatic_synergy = Self::double_mutant_synergy_from_cycle(
                a_ctx.c_min_a.min(c_mut_b),
                pmi_mut,
                b_ctx.pmi_wt,
                a_ctx.pmi_cross_ab,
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
            )
            .delta_bits;
            doubles.push(build_dms_double_mutant_entry(
                pair,
                mut_a,
                mut_b,
                a_ctx.delta_a + delta_b,
                epistatic_synergy,
                b_ctx.redox_regime,
            ));
        }
        evaluated
    }

    fn sweep_coupled_pair_potts(
        &self,
        pair: DmsCoupledPairSpec,
        mpnn_context: Option<BatchMpnnContext<'_>>,
        redox_regime: CompartmentRedoxRegime,
        doubles: &mut Vec<DmsDoubleMutantEntry>,
    ) -> u32 {
        let (ref_a_idx, ref_b_idx) = (pair.ref_a.as_usize(), pair.ref_b.as_usize());
        let (base_indep_a, base_epi_a) = self.site_delta_e_parts(pair.col_a, pair.ref_a);
        let (base_indep_b, base_epi_b) = self.site_delta_e_parts(pair.col_b, pair.ref_b);
        let fusion_a = self.resolve_dms_site_fusion(mpnn_context, pair.col_a);
        let fusion_b = self.resolve_dms_site_fusion(mpnn_context, pair.col_b);

        let mut blends_b = [DmsSiteBlendOutcome::default(); 20];
        for &mut_b in &Residue::ALL[..20] {
            let b_idx = mut_b.as_usize();
            if b_idx == ref_b_idx {
                continue;
            }
            let (cand_indep_b, cand_epi_b) = self.site_delta_e_parts(pair.col_b, mut_b);
            blends_b[b_idx] = Self::blend_dms_site_delta_parts(
                cand_indep_b - base_indep_b,
                cand_epi_b - base_epi_b,
                fusion_b,
                pair.ref_b,
                mut_b,
            );
        }

        let mut evaluated = 0u32;
        for &mut_a in &Residue::ALL[..20] {
            let a_idx = mut_a.as_usize();
            if a_idx == ref_a_idx {
                continue;
            }
            let (cand_indep_a, cand_epi_a) = self.site_delta_e_parts(pair.col_a, mut_a);
            let blend_a = Self::blend_dms_site_delta_parts(
                cand_indep_a - base_indep_a,
                cand_epi_a - base_epi_a,
                fusion_a,
                pair.ref_a,
                mut_a,
            );
            let site_a = PairwiseEpistasisSite {
                col_idx: pair.col_a,
                ref_aa: pair.ref_a,
                mut_aa: mut_a,
            };
            for &mut_b in &Residue::ALL[..20] {
                let b_idx = mut_b.as_usize();
                if b_idx == ref_b_idx {
                    continue;
                }
                evaluated = evaluated.saturating_add(1);
                let blend_b = blends_b[b_idx];
                let site_b = PairwiseEpistasisSite {
                    col_idx: pair.col_b,
                    ref_aa: pair.ref_b,
                    mut_aa: mut_b,
                };
                let Some(score) = self.score_pairwise_epistasis_delta_bits(
                    site_a,
                    site_b,
                    blend_a.mpnn_weights,
                    blend_b.mpnn_weights,
                ) else {
                    continue;
                };
                if score.composite_delta_bits <= 0.0 {
                    continue;
                }
                doubles.push(build_dms_double_mutant_entry(
                    pair,
                    mut_a,
                    mut_b,
                    blend_a.delta_bits + blend_b.delta_bits,
                    score.composite_delta_bits,
                    redox_regime,
                ));
            }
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
        // INV-1: Use the canonical solved Potts pairwise coupling primitive identically to
        // `batch_eval.rs`; fall back to Horovitz–Fersht 4-state PMI ONLY when Potts is unsolved.
        if self.potts_model().is_some() {
            return self.sweep_coupled_pair_potts(pair, mpnn_context, redox_regime, doubles);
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
            )
            .delta_bits;
            evaluated = evaluated.saturating_add(self.sweep_coupled_pair_mut_b(
                pair,
                mut_a,
                mut_mask_a,
                CoupledPairMutACtx {
                    c_mut_a,
                    c_min_a: c_wt_min.min(c_mut_a),
                    pmi_cross_ab,
                    delta_a,
                },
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
    ) -> Vec<CoupledColumnPair> {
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
        let mut pairs: Vec<CoupledColumnPair> = Vec::new();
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
                && !pairs.iter().any(|p| p.col_a == lo && p.col_b == hi)
            {
                pairs.push(CoupledColumnPair {
                    col_a: lo,
                    col_b: hi,
                    mi_apc_bits: c.mi_apc_bits,
                });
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
                b.mi_apc_bits
                    .total_cmp(&a.mi_apc_bits)
                    .then_with(|| a.col_a.cmp(&b.col_a))
                    .then_with(|| a.col_b.cmp(&b.col_b))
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
        existing: &[CoupledColumnPair],
    ) -> Vec<CoupledColumnPair> {
        let mut win_cols: Vec<usize> = targets.iter().filter_map(|t| t.col_idx).collect();
        win_cols.sort_unstable();
        win_cols.dedup();
        if win_cols.len() < 2 {
            return Vec::new();
        }
        let max_win_col = win_cols[win_cols.len() - 1];
        let mut extra_pairs: Vec<CoupledColumnPair> = Vec::new();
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
                    || existing
                        .iter()
                        .any(|p| p.col_a == col_a && p.col_b == col_b)
                {
                    continue;
                }
                let mi_apc_bits = edge_mi[s + start_nb + rel_idx];
                if mi_apc_bits.is_finite() && mi_apc_bits > 0.0 {
                    extra_pairs.push(CoupledColumnPair {
                        col_a,
                        col_b,
                        mi_apc_bits,
                    });
                }
            }
        }
        extra_pairs
    }

    fn collect_unweighted_csr_window_pairs(
        &self,
        targets: &[DmsWindowTargetSite],
        active_csr: &HoistedColumn3dContacts,
        existing: &[CoupledColumnPair],
    ) -> Vec<CoupledColumnPair> {
        let hoisted = self.hoist_window_polymorphic_bitmasks(targets);
        if hoisted.entries.len() < 2 {
            return Vec::new();
        }
        let max_poly_col = hoisted.entries[hoisted.entries.len() - 1].col_idx;
        let mut extra_pairs: Vec<CoupledColumnPair> = Vec::new();
        for &entry_a in &hoisted.entries {
            let col_a = entry_a.col_idx;
            let obs_a = &hoisted.slab[entry_a.start..entry_a.end];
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
                let Ok(slot_b) = hoisted.entries.binary_search_by_key(&col_b, |e| e.col_idx) else {
                    continue;
                };
                if existing
                    .iter()
                    .any(|p| p.col_a == col_a && p.col_b == col_b)
                {
                    continue;
                }
                let entry_b = hoisted.entries[slot_b];
                let obs_b = &hoisted.slab[entry_b.start..entry_b.end];
                let mi_apc_bits =
                    self.column_pair_mi_apc_bits_prehoisted(col_a, obs_a, col_b, obs_b);
                if mi_apc_bits.is_finite() && mi_apc_bits > 0.0 {
                    extra_pairs.push(CoupledColumnPair {
                        col_a,
                        col_b,
                        mi_apc_bits,
                    });
                }
            }
        }
        extra_pairs
    }

    fn hoist_window_polymorphic_bitmasks(
        &self,
        targets: &[DmsWindowTargetSite],
    ) -> HoistedPolyBitmasks {
        // Hoist non-empty residue bitmasks once per polymorphic window column (<= 64 cols)
        // into a flat 1D slab sorted by descending popcount so `rem_a == 0` short-circuits early.
        let mut entries: Vec<PolyBitmaskEntry> = Vec::with_capacity(targets.len());
        let mut slab: Vec<SampledRowBitmask> = Vec::with_capacity(targets.len() * 8);
        for t in targets {
            let Some(col_idx) = t.col_idx else {
                continue;
            };
            if let Some(masks) = self.col_residue_masks.get(col_idx) {
                let start = slab.len();
                for &m in &masks[..20] {
                    if !m.is_empty() {
                        slab.push(m);
                    }
                }
                let end = slab.len();
                if end - start >= 2 {
                    slab[start..end].sort_unstable_by_key(|m| std::cmp::Reverse(m.popcnt()));
                    entries.push(PolyBitmaskEntry {
                        col_idx,
                        start,
                        end,
                    });
                } else {
                    slab.truncate(start);
                }
            }
        }
        entries.sort_unstable_by_key(|e| e.col_idx);
        HoistedPolyBitmasks { entries, slab }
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
    reason = "effective_k <= MAX_DMS_WINDOW_COLS * 19 (1216) fits in u16; per-site cap <= 3 fits in u8"
)]
pub(super) fn sort_truncate_and_rank_dms_singles(
    singles: &mut Vec<DmsSingleMutantEntry>,
    effective_k: usize,
) {
    singles.retain(|entry| entry.composite_score.is_finite() && entry.composite_score > 0.0);
    singles.sort_by(|a, b| {
        b.composite_score
            .total_cmp(&a.composite_score)
            .then_with(|| a.construct_pos.cmp(&b.construct_pos))
            .then_with(|| a.centroid_col.cmp(&b.centroid_col))
            .then_with(|| a.mut_aa.cmp(&b.mut_aa))
    });
    let max_per_site = MAX_DMS_SINGLES_PER_SITE as u8;
    let mut kept = Vec::with_capacity(singles.len().min(effective_k));
    let mut site_counts: Vec<(DmsSiteKey, u8)> =
        Vec::with_capacity(usize::from(MAX_DMS_WINDOW_COLS));
    for entry in singles.drain(..) {
        if kept.len() >= effective_k {
            break;
        }
        if let Some(site_key) = DmsSiteKey::from_entry(&entry) {
            if let Some((_, count)) = site_counts.iter_mut().find(|(k, _)| *k == site_key) {
                if *count >= max_per_site {
                    continue;
                }
                *count += 1;
            } else {
                site_counts.push((site_key, 1));
            }
        }
        kept.push(entry);
    }
    for (idx, item) in kept.iter_mut().enumerate() {
        item.rank = (idx + 1) as u16;
    }
    *singles = kept;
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
mod dms_scan_tests {
    use super::*;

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
                delta_e_epistatic: None,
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
                delta_e_epistatic: None,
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

    #[test]
    fn dms_singles_enforce_positive_only_filter_and_per_site_cap() {
        let pos1 = ConstructPos1::new(10).expect("pos1");
        let pos2 = ConstructPos1::new(11).expect("pos2");
        let mk = |pos: ConstructPos1, mut_aa: char, score: f32| DmsSingleMutantEntry {
            rank: 0,
            centroid_col: None,
            construct_pos: Some(pos),
            wt_aa: 'L',
            mut_aa,
            mutation_code: format!("L{}{mut_aa}", pos.get()),
            composite_score: score,
            msa_delta_e: None,
            delta_e_epistatic: None,
            mpnn_3d_delta_e: Some(score),
            ultraconserved: false,
            redox_cys_warning: false,
        };

        // (a) Single suboptimal site with 6 strongly positive mutations is capped at <= 3,
        // allowing lower-scoring stabilizing mutations at pos2 to surface, while <= 0 / NaN / Inf drop.
        let mut mixed = vec![
            mk(pos1, 'A', 5.0),
            mk(pos1, 'V', 4.5),
            mk(pos1, 'I', 4.0),
            mk(pos1, 'M', 3.5),
            mk(pos1, 'F', 3.0),
            mk(pos1, 'W', 2.5),
            mk(pos2, 'D', 1.2),
            mk(pos2, 'E', 0.8),
            mk(pos2, 'K', 0.0),
            mk(pos2, 'R', -0.0),
            mk(pos2, 'P', -1.5),
            mk(pos2, 'G', f32::NAN),
            mk(pos2, 'S', f32::INFINITY),
        ];
        sort_truncate_and_rank_dms_singles(&mut mixed, 16);
        assert_eq!(mixed.len(), 5);
        assert_eq!(
            mixed
                .iter()
                .filter(|e| e.construct_pos == Some(pos1))
                .count(),
            MAX_DMS_SINGLES_PER_SITE
        );
        assert_eq!(
            mixed
                .iter()
                .filter(|e| e.construct_pos == Some(pos2))
                .count(),
            2
        );
        assert!(
            mixed
                .iter()
                .all(|e| e.composite_score.is_finite() && e.composite_score > 0.0)
        );
        assert_eq!(
            mixed
                .iter()
                .map(|e| (e.rank, e.mutation_code.as_str()))
                .collect::<Vec<_>>(),
            vec![
                (1, "L10A"),
                (2, "L10V"),
                (3, "L10I"),
                (4, "L11D"),
                (5, "L11E"),
            ]
        );

        // (b) All-negative / zero window returns an empty Vec.
        let mut all_neg = vec![
            mk(pos1, 'A', -0.1),
            mk(pos1, 'V', 0.0),
            mk(pos2, 'D', -3.2),
            mk(pos2, 'E', f32::NEG_INFINITY),
        ];
        sort_truncate_and_rank_dms_singles(&mut all_neg, 16);
        assert!(all_neg.is_empty());
    }
}
