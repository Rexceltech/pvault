//! Windowed In-Silico Saturation Mutagenesis (Single-Mutant Sweeps) and Suite
//! Orchestration (`pvault_core::epistasis::dms_scan`).

use super::evaluator::HoistedClusterEpistasisTable;
use super::site_reliability::{CompartmentRedoxRegime, OXIDIZING_DMS_REDOX_CYS_NOTE};
use super::types::{
    BatchEvalOptions, BatchPairwiseEpistasisMode, BatchParentPolicy, DmsDeleteriousSiteSummary,
    DmsSingleMutantEntry, DmsWindowTarget, HoistedConstructSuiteReport,
    HoistedConstructSuiteRequest, WindowedDmsReport, WindowedDmsScanOptions,
};
use super::{BatchLeaderboardMeta, DEFAULT_DMS_TOP_K, FitnessSource, MAX_DMS_WINDOW_COLS};
use crate::types::{
    CentroidCol, CentroidCol1, CentroidColSpan1, Construct, ConstructPos1, ConstructSpan1,
    FrameProjection, Residue,
};

/// Maximum stabilizing single mutants retained per distinct window site in `top_single_mutants`.
pub const MAX_DMS_SINGLES_PER_SITE: usize = 3;
/// Exact `u8` mirror of [`MAX_DMS_SINGLES_PER_SITE`] serialized on [`WindowedDmsReport::max_entries_per_site`]
/// (`INV-W2-DMS-CAP-META-5`).
pub const MAX_DMS_SINGLES_PER_SITE_U8: u8 = 3;
/// Maximum most-deleterious/intolerant sites retained inline in
/// [`WindowedDmsReport::most_deleterious_sites`] (`INV-W2B-DMS-SINGLEPASS-6`).
pub const MAX_DMS_DELETERIOUS_SITES: usize = 8;

const _: () = assert!(MAX_DMS_SINGLES_PER_SITE == MAX_DMS_SINGLES_PER_SITE_U8 as usize);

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
}

#[derive(Copy, Clone, Debug)]
struct DmsWindowTargetSite {
    pub(super) col_idx: Option<usize>,
    col_1based: Option<CentroidCol1>,
    construct_pos: Option<ConstructPos1>,
    ref_aa: Residue,
}

#[derive(Clone, Debug)]
struct PreparedDmsWindowContext {
    target: DmsWindowTarget,
    centroid_span: Option<CentroidColSpan1>,
    targets: Vec<DmsWindowTargetSite>,
    unaligned_positions: Vec<u16>,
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
        self.scan_windowed_dms_with_safety(
            base_residues,
            span_start_1idx,
            span_end_1idx,
            top_k,
            WindowedDmsScanOptions::default(),
        )
    }

    /// Performs a windowed in-silico DMS scan identical to [`Self::scan_windowed_dms`], OR-ing
    /// an optional construct-frame boolean lock mask (`extra_locked_construct_mask`, aligned 1:1
    /// with `base_residues`, e.g., verified 3D cofactor-coordinating / catalytic pocket positions)
    /// into both `locked_positions`/`locked_columns_count` and `DmsSingleMutantEntry.ultraconserved`
    /// with zero table cloning or extra DP passes (`INV-DMS-COFACTOR-LOCK-1`).
    pub fn scan_windowed_dms_with_extra_locks(
        &self,
        base_residues: Option<&[Residue]>,
        span_start_1idx: u16,
        span_end_1idx: u16,
        top_k: usize,
        extra_locked_construct_mask: Option<&[bool]>,
    ) -> anyhow::Result<WindowedDmsReport> {
        self.scan_windowed_dms_with_safety(
            base_residues,
            span_start_1idx,
            span_end_1idx,
            top_k,
            WindowedDmsScanOptions {
                extra_locked_construct_mask,
                redox_regime: CompartmentRedoxRegime::ReducingCytosol,
            },
        )
    }

    /// Performs a windowed in-silico analytical MSA DMS scan with explicit [`WindowedDmsScanOptions`]
    /// (`INV-T1-8`).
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
        let redox_regime = opts.redox_regime;
        let ctx = self.prepare_dms_window_context(base_residues, span_start_1idx, span_end_1idx)?;
        let effective_k = effective_dms_top_k(top_k);

        let window_cols = ctx.targets.len() as u16;
        let locked_positions =
            self.compute_window_locked_positions(&ctx.targets, extra_locked_construct_mask);
        let locked_count = locked_positions.len() as u16;
        let mutable_count = window_cols.saturating_sub(locked_count);

        let single_sweep = self.sweep_window_single_mutants(&ctx, opts);
        let spectrum = finalize_dms_single_mutant_spectrum(single_sweep.singles, effective_k);

        let oxidizing_redox_cys_note =
            finalize_dms_redox_cys_note(redox_regime, &spectrum.top_single_mutants);

        Ok(WindowedDmsReport {
            target: ctx.target,
            centroid_span: ctx.centroid_span,
            window_cols,
            evaluated_single_mutants: spectrum.evaluated_single_mutants,
            beneficial_single_count: Some(spectrum.beneficial_single_count),
            max_entries_per_site: MAX_DMS_SINGLES_PER_SITE_U8,
            rank_note: spectrum.rank_note,
            mutable_columns_count: mutable_count,
            locked_columns_count: locked_count,
            locked_positions,
            unaligned_positions: ctx.unaligned_positions,
            top_single_mutants: spectrum.top_single_mutants,
            most_deleterious_sites: spectrum.most_deleterious_sites,
            all_single_mutants: spectrum.all_single_mutants,
            fitness_source: Some(FitnessSource::AnalyticalMsaFallback),
            score_unit: Some(BatchLeaderboardMeta::SCORE_UNIT_CALIBRATED_NATS.to_owned()),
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

        let (targets, unaligned_positions) = collect_construct_dms_window_targets(
            construct_residues,
            &proj,
            span_start_1idx..=span_end_1idx,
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
        })
    }

    fn prepare_centroid_dms_window_context(
        &self,
        span_start_1idx: u16,
        span_end_1idx: u16,
    ) -> anyhow::Result<PreparedDmsWindowContext> {
        let centroid_span = CentroidColSpan1::from_raw_1based(span_start_1idx, span_end_1idx)
            .ok_or_else(|| anyhow::anyhow!("Invalid centroid scan_mutagenesis_span"))?;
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

    fn sweep_window_single_mutants(
        &self,
        ctx: &PreparedDmsWindowContext,
        opts: WindowedDmsScanOptions<'_>,
    ) -> DmsSingleSweepOutcome {
        if ctx.targets.is_empty() {
            return DmsSingleSweepOutcome {
                singles: Vec::new(),
            };
        }
        let extra_locked_construct_mask = opts.extra_locked_construct_mask;
        let redox_regime = opts.redox_regime;

        let mut singles = Vec::with_capacity(ctx.targets.len() * 19);
        for target in &ctx.targets {
            if self.is_dms_target_locked(target, extra_locked_construct_mask) {
                continue;
            }
            if let Some(col_idx) = target.col_idx
                && let Some(col_1idx) = target.col_1based
            {
                self.sweep_dms_aligned_column_singles(
                    *target,
                    col_idx,
                    col_1idx,
                    redox_regime,
                    &mut singles,
                );
            }
        }
        DmsSingleSweepOutcome { singles }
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
        let ctx = self.prepare_dms_window_context(base_residues, span_start_1idx, span_end_1idx)?;
        Ok(self.sweep_window_single_mutants(&ctx, opts).singles)
    }

    fn sweep_dms_aligned_column_singles(
        &self,
        target: DmsWindowTargetSite,
        col_idx: usize,
        col_1idx: CentroidCol1,
        redox_regime: CompartmentRedoxRegime,
        singles: &mut Vec<DmsSingleMutantEntry>,
    ) {
        let ref_aa = target.ref_aa;
        let ref_char = ref_aa.to_char();
        let (ref_indep, ref_epi) = self.site_delta_e_parts(col_idx, ref_aa);
        let display_pos = target
            .construct_pos
            .map_or(col_1idx.get(), ConstructPos1::get);

        for &cand_aa in &Residue::ALL[..20] {
            if cand_aa == ref_aa {
                continue;
            }
            let (cand_indep, cand_epi) = self.site_delta_e_parts(col_idx, cand_aa);
            let raw_indep = (cand_indep - ref_indep) * core::f32::consts::LN_2;
            let raw_epi = (cand_epi - ref_epi) * core::f32::consts::LN_2;
            let composite_score = raw_indep + raw_epi;
            let mut_char = cand_aa.to_char();
            singles.push(DmsSingleMutantEntry {
                rank: 0,
                centroid_col: Some(col_1idx),
                construct_pos: target.construct_pos,
                wt_aa: ref_char,
                mut_aa: mut_char,
                mutation_code: format!("{ref_char}{display_pos}{mut_char}"),
                composite_score,
                evo_delta_e: Some(composite_score),
                delta_e_epistatic: Some(raw_epi),
                struct3d_delta_e: None,
                ultraconserved: false,
                redox_cys_warning: redox_regime.flags_unpaired_cys(ref_aa, cand_aa),
            });
        }
    }
}

/// Validated `1-based` inclusive DMS scan span (`1 <= start <= end <= frame_len`, `width <= MAX_DMS_WINDOW_COLS`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ValidatedDmsSpan {
    pub start_1idx: u16,
    pub end_1idx: u16,
    pub width: u16,
}

pub fn validate_dms_window_span(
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

/// Canonical `top_k` cap shared across analytical MSA and `PVVEP07` windowed DMS scans
/// (`0 -> DEFAULT_DMS_TOP_K`, otherwise clamped to `MAX_DMS_WINDOW_COLS * 19 = 1216`).
#[inline]
#[must_use]
pub const fn effective_dms_top_k(top_k: usize) -> usize {
    let max_cap = (MAX_DMS_WINDOW_COLS as usize) * 19;
    if top_k == 0 {
        DEFAULT_DMS_TOP_K
    } else if top_k > max_cap {
        max_cap
    } else {
        top_k
    }
}

/// Finalized single-mutant DMS spectrum shared across analytical MSA and `PVVEP07` sweeps
/// (`INV-W13-DMS-FULL-DRILLDOWN-8`), enforcing strictly finite scores, exact
/// `evaluated_single_mutants == all_single_mutants.len()` count conservation, exact
/// `beneficial_single_count`, and per-site/top-K capped `top_single_mutants`.
#[derive(Clone, Debug, PartialEq)]
pub struct FinalizedDmsSpectrum {
    pub evaluated_single_mutants: u32,
    pub beneficial_single_count: u32,
    pub top_single_mutants: Vec<DmsSingleMutantEntry>,
    pub most_deleterious_sites: Vec<DmsDeleteriousSiteSummary>,
    pub rank_note: Option<String>,
    pub all_single_mutants: Vec<DmsSingleMutantEntry>,
}

struct SiteDeleteriousAcc<'a> {
    key: DmsSiteKey,
    construct_pos: Option<ConstructPos1>,
    centroid_col: Option<CentroidCol1>,
    wt_aa: char,
    sum_delta_e: f64,
    worst_mutation: &'a str,
    worst_delta_e: f32,
    deleterious_count: u8,
    evaluated_count: u8,
}

fn summarize_most_deleterious_sites(
    all_single_mutants: &[DmsSingleMutantEntry],
) -> Vec<DmsDeleteriousSiteSummary> {
    let mut accs: Vec<SiteDeleteriousAcc<'_>> =
        Vec::with_capacity(usize::from(MAX_DMS_WINDOW_COLS));
    for entry in all_single_mutants {
        let Some(key) = DmsSiteKey::from_entry(entry) else {
            continue;
        };
        let is_del = u8::from(entry.composite_score < 0.0);
        if let Some(acc) = accs.iter_mut().find(|a| a.key == key) {
            acc.sum_delta_e += f64::from(entry.composite_score);
            acc.evaluated_count = acc.evaluated_count.saturating_add(1);
            acc.deleterious_count = acc.deleterious_count.saturating_add(is_del);
            if entry.composite_score < acc.worst_delta_e
                || (entry.composite_score.to_bits() == acc.worst_delta_e.to_bits()
                    && entry.mutation_code.as_str() < acc.worst_mutation)
            {
                acc.worst_delta_e = entry.composite_score;
                acc.worst_mutation = entry.mutation_code.as_str();
            }
        } else {
            accs.push(SiteDeleteriousAcc {
                key,
                construct_pos: entry.construct_pos,
                centroid_col: entry.centroid_col,
                wt_aa: entry.wt_aa,
                sum_delta_e: f64::from(entry.composite_score),
                worst_mutation: entry.mutation_code.as_str(),
                worst_delta_e: entry.composite_score,
                deleterious_count: is_del,
                evaluated_count: 1,
            });
        }
    }

    let mut out: Vec<DmsDeleteriousSiteSummary> = accs
        .into_iter()
        .filter_map(|acc| {
            if acc.evaluated_count == 0 {
                return None;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "mean of finite f32 composite_score values fits cleanly in f32"
            )]
            let mean_delta_e = (acc.sum_delta_e / f64::from(acc.evaluated_count)) as f32;
            if !mean_delta_e.is_finite() || mean_delta_e >= 0.0 {
                return None;
            }
            Some(DmsDeleteriousSiteSummary {
                construct_pos: acc.construct_pos,
                centroid_col: acc.centroid_col,
                wt_aa: acc.wt_aa,
                mean_delta_e,
                worst_mutation: acc.worst_mutation.to_owned(),
                worst_delta_e: acc.worst_delta_e,
                deleterious_count: acc.deleterious_count,
                evaluated_count: acc.evaluated_count,
            })
        })
        .collect();

    out.sort_by(|a, b| {
        a.mean_delta_e
            .total_cmp(&b.mean_delta_e)
            .then_with(|| a.worst_delta_e.total_cmp(&b.worst_delta_e))
            .then_with(|| a.construct_pos.cmp(&b.construct_pos))
            .then_with(|| a.centroid_col.cmp(&b.centroid_col))
    });
    out.truncate(MAX_DMS_DELETERIOUS_SITES);
    out
}

#[inline]
fn build_dms_rank_note(top_single_mutants: &[DmsSingleMutantEntry]) -> Option<String> {
    let has_rank_gap = top_single_mutants
        .iter()
        .enumerate()
        .any(|(idx, entry)| usize::from(entry.rank) != idx + 1);
    has_rank_gap.then(|| {
        format!(
            "Global ranks (1..=N) reflect the pre-cap spectrum; gaps occur where sites exceeded max_entries_per_site={MAX_DMS_SINGLES_PER_SITE_U8}."
        )
    })
}

#[inline]
fn cmp_dms_single_entries(
    a: &DmsSingleMutantEntry,
    b: &DmsSingleMutantEntry,
) -> core::cmp::Ordering {
    b.composite_score
        .total_cmp(&a.composite_score)
        .then_with(|| a.construct_pos.cmp(&b.construct_pos))
        .then_with(|| a.centroid_col.cmp(&b.centroid_col))
        .then_with(|| a.mut_aa.cmp(&b.mut_aa))
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "MAX_DMS_WINDOW_COLS * 20 (1280) fits in u16/u32; per-site cap <= 3 fits in u8"
)]
#[must_use]
pub fn finalize_dms_single_mutant_spectrum(
    mut all_single_mutants: Vec<DmsSingleMutantEntry>,
    effective_k: usize,
) -> FinalizedDmsSpectrum {
    all_single_mutants.retain(|entry| entry.composite_score.is_finite());
    all_single_mutants.sort_by(cmp_dms_single_entries);
    for (idx, item) in all_single_mutants.iter_mut().enumerate() {
        item.rank = (idx + 1) as u16;
    }
    let evaluated_single_mutants = all_single_mutants.len() as u32;
    let beneficial_len = all_single_mutants
        .iter()
        .take_while(|entry| entry.composite_score > 0.0)
        .count();
    let beneficial_single_count = beneficial_len as u32;

    let max_per_site = MAX_DMS_SINGLES_PER_SITE as u8;
    let mut top_single_mutants = Vec::with_capacity(beneficial_len.min(effective_k));
    let mut site_counts: Vec<(DmsSiteKey, u8)> =
        Vec::with_capacity(usize::from(MAX_DMS_WINDOW_COLS));
    for entry in &all_single_mutants[..beneficial_len] {
        if top_single_mutants.len() >= effective_k {
            break;
        }
        if let Some(site_key) = DmsSiteKey::from_entry(entry) {
            if let Some((_, count)) = site_counts.iter_mut().find(|(k, _)| *k == site_key) {
                if *count >= max_per_site {
                    continue;
                }
                *count += 1;
            } else {
                site_counts.push((site_key, 1));
            }
        }
        top_single_mutants.push(entry.clone());
    }
    let most_deleterious_sites = summarize_most_deleterious_sites(&all_single_mutants);
    let rank_note = build_dms_rank_note(&top_single_mutants);

    FinalizedDmsSpectrum {
        evaluated_single_mutants,
        beneficial_single_count,
        top_single_mutants,
        most_deleterious_sites,
        rank_note,
        all_single_mutants,
    }
}

pub fn sort_truncate_and_rank_dms_singles(
    singles: &mut Vec<DmsSingleMutantEntry>,
    effective_k: usize,
) {
    let taken = core::mem::take(singles);
    *singles = finalize_dms_single_mutant_spectrum(taken, effective_k).top_single_mutants;
}

#[inline]
#[must_use]
pub fn finalize_dms_redox_cys_note(
    redox_regime: CompartmentRedoxRegime,
    singles: &[DmsSingleMutantEntry],
) -> Option<String> {
    let has_redox_cys = redox_regime == CompartmentRedoxRegime::OxidizingDisulfide
        && singles.iter().any(|s| s.redox_cys_warning);
    has_redox_cys.then(|| OXIDIZING_DMS_REDOX_CYS_NOTE.to_owned())
}

fn collect_construct_dms_window_targets(
    construct_residues: &[Residue],
    proj: &FrameProjection<Construct, CentroidCol>,
    span_1based: core::ops::RangeInclusive<u16>,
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
                ref_aa,
            });
        } else {
            unaligned_positions.push(pos1_raw);
        }
    }
    (targets, unaligned_positions)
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
                evo_delta_e: None,
                delta_e_epistatic: None,
                struct3d_delta_e: Some(0.5),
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
                evo_delta_e: None,
                delta_e_epistatic: None,
                struct3d_delta_e: Some(0.5),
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
            finalize_dms_redox_cys_note(CompartmentRedoxRegime::OxidizingDisulfide, &singles)
                .is_some()
        );
        assert_eq!(
            finalize_dms_redox_cys_note(CompartmentRedoxRegime::ReducingCytosol, &singles),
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
            evo_delta_e: None,
            delta_e_epistatic: None,
            struct3d_delta_e: Some(score),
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
        let spectrum = finalize_dms_single_mutant_spectrum(mixed.clone(), 16);
        assert_eq!(
            spectrum
                .top_single_mutants
                .iter()
                .map(|e| (e.rank, e.mutation_code.as_str()))
                .collect::<Vec<_>>(),
            vec![
                (1, "L10A"),
                (2, "L10V"),
                (3, "L10I"),
                (7, "L11D"),
                (8, "L11E"),
            ]
        );
        for entry in &spectrum.top_single_mutants {
            assert_eq!(
                spectrum.all_single_mutants[usize::from(entry.rank - 1)],
                *entry,
                "top_single_mutants entry must match all_single_mutants[rank - 1] 1:1"
            );
        }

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
                (7, "L11D"),
                (8, "L11E"),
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

    #[test]
    fn w2b_dms_deleterious_sites_preview_and_rank_gap_note() {
        let mk_entry = |pos1: u16, wt_aa: char, mut_aa: char, score: f32| DmsSingleMutantEntry {
            rank: 0,
            centroid_col: None,
            construct_pos: ConstructPos1::new(pos1),
            wt_aa,
            mut_aa,
            mutation_code: format!("{wt_aa}{pos1}{mut_aa}"),
            composite_score: score,
            evo_delta_e: Some(score),
            delta_e_epistatic: None,
            struct3d_delta_e: None,
            ultraconserved: false,
            redox_cys_warning: false,
        };

        // 1. Site 10 has 4 positive substitutions (creating a rank gap 1,2,3 -> 5 for site 11),
        //    plus 10 intolerant sites (20..=29) with negative mean_delta_e (should cap at 8).
        let mut raw = vec![
            mk_entry(10, 'A', 'V', 2.0),
            mk_entry(10, 'A', 'I', 1.8),
            mk_entry(10, 'A', 'L', 1.6),
            mk_entry(10, 'A', 'M', 1.4), // 4th at site 10 -> capped by max_entries_per_site=3!
            mk_entry(11, 'S', 'T', 1.2), // global rank 5 -> gap!
        ];
        for k in 0..10u16 {
            let p = 20 + k;
            let base = -5.0 + f32::from(k) * 0.3;
            raw.push(mk_entry(p, 'G', 'P', base - 0.5));
            raw.push(mk_entry(p, 'G', 'D', base + 0.5));
        }
        let spec = finalize_dms_single_mutant_spectrum(raw, 16);
        assert!(
            spec.rank_note
                .as_deref()
                .is_some_and(|n| n.contains("max_entries_per_site=3")),
            "rank gap 1,2,3 -> 5 must emit rank_note: {:?}",
            spec.rank_note
        );
        assert_eq!(spec.most_deleterious_sites.len(), MAX_DMS_DELETERIOUS_SITES);
        assert_eq!(
            spec.most_deleterious_sites[0]
                .construct_pos
                .map(ConstructPos1::get),
            Some(20)
        );
        assert_eq!(spec.most_deleterious_sites[0].worst_mutation, "G20P");
        assert_eq!(spec.most_deleterious_sites[0].deleterious_count, 2);
        assert_eq!(spec.most_deleterious_sites[0].evaluated_count, 2);
        assert!(
            spec.most_deleterious_sites
                .windows(2)
                .all(|w| w[0].mean_delta_e <= w[1].mean_delta_e)
        );

        // 2. Contiguous ranks & strictly beneficial sites -> rank_note is None and most_deleterious_sites empty.
        let clean = finalize_dms_single_mutant_spectrum(
            vec![mk_entry(1, 'A', 'V', 1.0), mk_entry(2, 'S', 'T', 0.5)],
            16,
        );
        assert!(clean.rank_note.is_none());
        assert!(clean.most_deleterious_sites.is_empty());
    }
}
