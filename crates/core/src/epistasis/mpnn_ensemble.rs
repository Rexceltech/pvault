//! Canonical Scale-Equalized `MSA + ProteinMPNN` 3D Fitness Ensembling & Orphan `Mpnn3dOnly`
//! Scoring Single Source of Truth (`pvault_core::epistasis::mpnn_ensemble`,
//! `INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
//!
//! Shared identically between `pvault-audit` (construct fitness, batch construct leaderboard, and
//! windowed in-silico DMS) and external `ProteinGym` DMS evaluators to eliminate formula
//! drift across evaluation surfaces.

use super::evaluator::{
    BatchRankingMode, ConstructBatchRankEntry, ConstructFitnessSummary, DmsSingleMutantEntry,
    DmsWindowTarget, HoistedClusterEpistasisTable, HoistedWtEpistasisContext,
    MutationalEffectClass, WindowedDmsReport, compute_pairwise_indel_consistent_identity,
};
use super::parsers::parse_labeled_construct_sequence_tolerant;
use super::{
    DEFAULT_DMS_TOP_K, FitnessSource, MAX_CONSTRUCT_BATCH_SIZE, MAX_DMS_WINDOW_COLS,
    MIN_BATCH_PARENT_IDENTITY_PCT, canonical_aa_index,
};
use crate::types::{Construct, ConstructPos1, ConstructSpan1, FrameProjection, Residue};

/// Minimum number of shared finite non-WT `(position, alt_aa)` single-mutant pairs required to
/// estimate reliable scale-equalizing standard deviations (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
pub const MIN_MPNN_ENSEMBLE_SHARED_PAIRS: usize = 20;

/// Minimum empirical standard deviation floor (`1e-6`) guarding against degenerate constant-landscape
/// division by zero when computing $\alpha = \sigma_{\text{MSA}} / \sigma_{\text{MPNN}}$.
pub const MIN_MPNN_ENSEMBLE_STD: f64 = 1e-6;

/// Minimum fraction (`50%`) of MSA-aligned reference positions mapped onto the 3D template required
/// before activating [`FitnessSource::MsaPlusMpnn3d`].
pub const MIN_MPNN_3D_COVERAGE_FRAC: f32 = 0.50;

/// Strictly monotonic structural gap-open penalty (bits) for orphan `Mpnn3dOnly` indels.
pub const MPNN_3D_GAP_OPEN_BITS: f32 = -1.0;

/// Structural gap-extension penalty (bits/residue) for coil/exposed deletions and internal insertions
/// in orphan `Mpnn3dOnly` scoring.
pub const MPNN_3D_COIL_EXTEND_BITS: f32 = -0.5;

/// Structural gap-extension penalty (bits/residue) for buried DSSP-core (`HSE-up > 12`, Helix/Sheet)
/// deletions in orphan `Mpnn3dOnly` scoring.
pub const MPNN_3D_CORE_DEL_EXTEND_BITS: f32 = -2.0;

/// Single-site buried-core structural collapse threshold (`<= -3.5` bits $\approx -2.43$ nats,
/// $\ge 11.3\times$ structural probability drop) permitting unanchored `Mpnn3dOnly` escalation on
/// `90%..100%`-ID `.p3d` matches (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
pub const MPNN_3D_UNANCHORED_CORE_SITE_BITS: f32 = -3.5;

/// Minimum aligned identity (`50%`) and coverage (`50%`) required in orphan `Mpnn3dOnly` batch
/// ranking before classifying a candidate as an unaligned outlier.
const MPNN_3D_BATCH_MIN_ID_AND_COV_PCT: f32 = 50.0;

/// Converts a Dutton et al. (2024) `ProteinMPNN` natural-log odds value (nats) to base-2 bits.
#[inline]
#[must_use]
pub fn mpnn_nats_to_bits(ddg_nats: f32) -> f32 {
    ddg_nats / core::f32::consts::LN_2
}

/// Parameter-free Notin et al. (2023) scale-equalizing ratio $\alpha = \sigma_{\text{MSA}} / \sigma_{\text{MPNN}}$
/// computed over the shared WT-rebased total single-mutant landscape (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MpnnEnsembleScale {
    pub sigma_msa: f64,
    pub sigma_mpnn: f64,
    pub alpha: f32,
    pub shared_pairs: usize,
    pub mapped_positions: usize,
    pub total_aligned_positions: usize,
}

impl MpnnEnsembleScale {
    /// Computes the canonical scale ratio $\alpha = \sigma_{\text{MSA}} / \sigma_{\text{MPNN}}$
    /// over all shared non-WT `(position, alt_aa)` pairs mapped to both the MSA table and the
    /// `ProteinMPNN` single-mutant `ddg_log_odds` tensor conditioned on `ref_residues`.
    ///
    /// Returns `None` (cleanly falling back to [`FitnessSource::MsaOnly`]) whenever 3D coverage is
    /// `< 50%`, fewer than `20` finite non-WT pairs overlap, or either standard deviation is `< 1e-6`.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "Position counts <= 16384 are exact in f32/f64 and positive ratio alpha fits cleanly in f32"
    )]
    pub fn compute_from_table_and_mapping(
        table: &HoistedClusterEpistasisTable,
        ref_residues: &[Residue],
        ref_to_col: &[Option<usize>],
        ref_to_mpnn_atom: &[Option<usize>],
        mpnn_ddg_nats: &[[f32; 20]],
    ) -> Option<Self> {
        let len = ref_residues
            .len()
            .min(ref_to_col.len())
            .min(ref_to_mpnn_atom.len());
        if len == 0 || table.dms_delta_e.is_empty() || mpnn_ddg_nats.is_empty() {
            return None;
        }

        let mut total_aligned_positions = 0usize;
        let mut mapped_positions = 0usize;
        let mut count = 0usize;
        let mut mean_msa = 0.0_f64;
        let mut m2_msa = 0.0_f64;
        let mut mean_mpnn = 0.0_f64;
        let mut m2_mpnn = 0.0_f64;

        for r in 0..len {
            let Some(col_idx) = ref_to_col[r] else {
                continue;
            };
            if col_idx >= table.dms_delta_e.len() {
                continue;
            }
            total_aligned_positions += 1;
            let Some(atom_idx) = ref_to_mpnn_atom[r] else {
                continue;
            };
            let Some(mpnn_row) = mpnn_ddg_nats.get(atom_idx) else {
                continue;
            };
            mapped_positions += 1;
            let Some(wt_idx) = canonical_aa_index(ref_residues[r]) else {
                continue;
            };
            let wt_msa_total = table.dms_delta_e[col_idx][wt_idx];
            if !wt_msa_total.is_finite() {
                continue;
            }
            let msa_row = &table.dms_delta_e[col_idx];
            for alt_idx in 0..20 {
                if alt_idx == wt_idx {
                    continue;
                }
                let msa_val = f64::from(msa_row[alt_idx] - wt_msa_total);
                let mpnn_val = f64::from(mpnn_row[alt_idx]);
                if !msa_val.is_finite() || !mpnn_val.is_finite() {
                    continue;
                }
                count += 1;
                let n = count as f64;
                let d_msa = msa_val - mean_msa;
                mean_msa += d_msa / n;
                m2_msa += d_msa * (msa_val - mean_msa);

                let d_mpnn = mpnn_val - mean_mpnn;
                mean_mpnn += d_mpnn / n;
                m2_mpnn += d_mpnn * (mpnn_val - mean_mpnn);
            }
        }

        if total_aligned_positions == 0
            || (mapped_positions as f32) / (total_aligned_positions as f32)
                < MIN_MPNN_3D_COVERAGE_FRAC
            || count < MIN_MPNN_ENSEMBLE_SHARED_PAIRS
        {
            return None;
        }

        let inv_n = 1.0 / (count as f64);
        let sigma_msa = (m2_msa * inv_n).sqrt();
        let sigma_mpnn = (m2_mpnn * inv_n).sqrt();
        if !sigma_msa.is_finite()
            || !sigma_mpnn.is_finite()
            || sigma_msa < MIN_MPNN_ENSEMBLE_STD
            || sigma_mpnn < MIN_MPNN_ENSEMBLE_STD
        {
            return None;
        }
        let alpha = (sigma_msa / sigma_mpnn) as f32;
        if !alpha.is_finite() || alpha <= 0.0 {
            return None;
        }
        Some(Self {
            sigma_msa,
            sigma_mpnn,
            alpha,
            shared_pairs: count,
            mapped_positions,
            total_aligned_positions,
        })
    }

    /// Combines a single substitution's `(msa_indep, msa_epi)` with optional finite `mpnn_ddg_nats`.
    ///
    /// - Mapped in 3D: `(0.5 * (msa_indep + alpha * ddg), 0.5 * msa_epi)`.
    /// - Unmodeled in 3D: `(msa_indep, msa_epi)` untouched.
    #[inline]
    #[must_use]
    pub fn combine_single_site(
        self,
        msa_indep: f32,
        msa_epi: f32,
        mpnn_ddg_nats: Option<f32>,
    ) -> (f32, f32) {
        match mpnn_ddg_nats {
            Some(ddg) if ddg.is_finite() => {
                (f32::midpoint(msa_indep, self.alpha * ddg), 0.5 * msa_epi)
            }
            _ => (msa_indep, msa_epi),
        }
    }

    /// Canonical SSOT multi-mutation WT-delta combiner shared with `proteingym.rs`.
    ///
    /// Given `muts` (`(wt_pos_0based, alt_aa)` relative to `wt_residues`), combines MSA independent
    /// and epistatic site deltas with `ProteinMPNN` `ddg_log_odds` at all mapped 3D positions while
    /// keeping unmodeled positions at `1.0×` MSA weight. Returns `(delta_e_indep, delta_e_epistatic,
    /// raw_mpnn_nats_sum)`.
    #[must_use]
    pub fn combine_wt_delta_mutations(
        self,
        table: &HoistedClusterEpistasisTable,
        wt_ctx: &HoistedWtEpistasisContext,
        wt_residues: &[Residue],
        ref_to_mpnn_atom: &[Option<usize>],
        mpnn_ddg_nats: &[[f32; 20]],
        muts: &[(usize, Residue)],
    ) -> (f32, f32, f32) {
        let mut dedup: Vec<(usize, Residue, Residue)> = Vec::with_capacity(muts.len());
        for &(pos0, alt_aa) in muts {
            let Some(&wt_aa) = wt_residues.get(pos0) else {
                continue;
            };
            if let Some(existing) = dedup.iter_mut().find(|(p, _, _)| *p == pos0) {
                existing.2 = alt_aa;
            } else {
                dedup.push((pos0, wt_aa, alt_aa));
            }
        }
        dedup.retain(|&(_, wt_aa, alt_aa)| wt_aa != alt_aa);
        if dedup.is_empty() {
            return (0.0, 0.0, 0.0);
        }

        let mut total_indep = 0.0_f32;
        let mut total_epi = 0.0_f32;
        let mut raw_mpnn_nats = 0.0_f32;
        for &(pos0, wt_aa, alt_aa) in &dedup {
            let (msa_indep, msa_epi) = if let Some(col_idx) = wt_ctx.construct_pos_to_col(pos0) {
                let (mi, me) = table.site_delta_e_parts(col_idx, alt_aa);
                let (wi, we) = table.site_delta_e_parts(col_idx, wt_aa);
                (mi - wi, me - we)
            } else {
                (0.0, 0.0)
            };
            let mpnn_ddg = ref_to_mpnn_atom
                .get(pos0)
                .copied()
                .flatten()
                .and_then(|atom_idx| mpnn_ddg_nats.get(atom_idx))
                .and_then(|row| canonical_aa_index(alt_aa).map(|alt_idx| row[alt_idx]))
                .filter(|v| v.is_finite());
            if let Some(ddg) = mpnn_ddg {
                raw_mpnn_nats += ddg;
            }
            if wt_ctx.construct_pos_to_col(pos0).is_some() {
                let (ci, ce) = self.combine_single_site(msa_indep, msa_epi, mpnn_ddg);
                total_indep += ci;
                total_epi += ce;
            } else if let Some(ddg) = mpnn_ddg {
                total_indep += self.alpha * ddg;
            }
        }
        (total_indep, total_epi, raw_mpnn_nats)
    }
}

/// Optional borrowed `ProteinMPNN` 3D context attached to [`super::evaluator::BatchEvalOptions`]
/// so [`HoistedClusterEpistasisTable::evaluate_construct_batch_with_options`] applies exact
/// scale-equalized `MsaPlusMpnn3d` scoring BEFORE `DivergentOrtholog` batch-median centering
/// (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
#[derive(Copy, Clone, Debug)]
pub struct BatchMpnnContext<'a> {
    pub scale: MpnnEnsembleScale,
    /// Mapping from `0..centroid_len` centroid column -> `Option<atom_idx0>` in `ddg_log_odds`.
    pub col_to_mpnn_atom: &'a [Option<usize>],
    /// Dutton (2024) single-mutant `tied_ddg` tensor `[L_atoms][20]` in nats conditioned on `Q_overlaid`.
    pub ddg_log_odds: &'a [[f32; 20]],
}

/// Cohesive borrowed inputs for [`apply_msa_plus_mpnn_to_construct_fitness`]
/// (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
#[derive(Copy, Clone, Debug)]
pub struct MsaMpnnConstructInput<'a> {
    pub table: &'a HoistedClusterEpistasisTable,
    pub scale: MpnnEnsembleScale,
    pub msa_summary: &'a ConstructFitnessSummary,
    pub query_residues: &'a [Residue],
    pub ref_residues: &'a [Residue],
    pub ref_to_col: &'a [Option<usize>],
    pub ref_to_mpnn_atom: &'a [Option<usize>],
    pub mpnn_ddg_nats: &'a [[f32; 20]],
}

/// Applies scale-equalized `MsaPlusMpnn3d` ensembling to an already-computed MSA
/// [`ConstructFitnessSummary`] for `query_residues` relative to `ref_residues` (`P`), preserving
/// 100% Durbin HMM indel penalties (`1.0 × ΔE_indel`), exact `delta_e_total == delta_e_indep +
/// delta_e_epistatic`, and exact WT zero-point (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
#[must_use]
pub fn apply_msa_plus_mpnn_to_construct_fitness(
    inp: &MsaMpnnConstructInput<'_>,
) -> ConstructFitnessSummary {
    let table = inp.table;
    let scale = inp.scale;
    let msa_summary = inp.msa_summary;
    let query_residues = inp.query_residues;
    let ref_residues = inp.ref_residues;
    let ref_to_col = inp.ref_to_col;
    let ref_to_mpnn_atom = inp.ref_to_mpnn_atom;
    let mpnn_ddg_nats = inp.mpnn_ddg_nats;
    let mut out = msa_summary.clone();
    out.fitness_source = Some(FitnessSource::MsaPlusMpnn3d);
    if query_residues == ref_residues {
        out.mpnn_3d_delta_e = Some(0.0);
        return out;
    }

    let proj = FrameProjection::<Construct, Construct>::build(query_residues, ref_residues);
    let mut indep_adjust = 0.0_f32;
    let mut epi_site_adjust = 0.0_f32;
    let mut sum_all_site_epi = 0.0_f32;
    let mut total_sub_sites = 0usize;
    let mut mapped_sub_sites = 0usize;
    let mut raw_mpnn_nats = 0.0_f32;

    for (r_idx, &ref_aa) in ref_residues.iter().enumerate() {
        let Some(q_pos0) = proj.project_back_raw_0based(r_idx) else {
            continue;
        };
        let Some(&q_aa) = query_residues.get(q_pos0.as_usize()) else {
            continue;
        };
        if q_aa == ref_aa {
            continue;
        }
        let (Some(_), Some(alt_idx)) = (canonical_aa_index(ref_aa), canonical_aa_index(q_aa))
        else {
            continue;
        };
        let Some(col_idx) = ref_to_col.get(r_idx).copied().flatten() else {
            continue;
        };
        if col_idx >= table.dms_delta_e.len() {
            continue;
        }
        let (mi, me) = table.site_delta_e_parts(col_idx, q_aa);
        let (ri, re) = table.site_delta_e_parts(col_idx, ref_aa);
        let site_indep = mi - ri;
        let site_epi = me - re;
        sum_all_site_epi += site_epi;
        total_sub_sites += 1;

        if let Some(atom_idx) = ref_to_mpnn_atom.get(r_idx).copied().flatten()
            && let Some(row) = mpnn_ddg_nats.get(atom_idx)
        {
            let ddg = row[alt_idx];
            if ddg.is_finite() {
                mapped_sub_sites += 1;
                raw_mpnn_nats += ddg;
                indep_adjust += -0.5 * site_indep + 0.5 * scale.alpha * ddg;
                epi_site_adjust += -0.5 * site_epi;
            }
        }
    }

    // Pairwise coupling residual (`msa_summary.delta_e_epistatic - sum_all_site_epi`): scale by
    // 0.5 when both endpoints are mapped in 3D, retaining 1.0 on unmodeled pairs.
    let pairwise_residual = msa_summary.delta_e_epistatic - sum_all_site_epi;
    let pairwise_adjust = if total_sub_sites >= 2 && mapped_sub_sites >= 2 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "Mutated site count <= 16384 fits cleanly in f32"
        )]
        let mapped_pair_frac = ((mapped_sub_sites * (mapped_sub_sites - 1)) as f32)
            / ((total_sub_sites * (total_sub_sites - 1)) as f32);
        -0.5 * mapped_pair_frac * pairwise_residual
    } else {
        0.0
    };

    out.delta_e_indep = msa_summary.delta_e_indep + indep_adjust;
    out.delta_e_epistatic = msa_summary.delta_e_epistatic + epi_site_adjust + pairwise_adjust;
    out.delta_e_total = out.delta_e_indep + out.delta_e_epistatic;
    out.mpnn_3d_delta_e = Some(raw_mpnn_nats);
    if out.effect_class.is_some() {
        out.effect_class = Some(MutationalEffectClass::from_delta_e(out.delta_e_total));
    }
    out
}

/// Output of [`evaluate_mpnn_3d_only_construct`], carrying the bit-calibrated construct summary
/// plus structural coverage and buried-core sabotage telemetry for unanchored escalation gating.
#[derive(Clone, Debug)]
pub struct Mpnn3dSingleConstructResult {
    pub summary: ConstructFitnessSummary,
    pub aligned_positions: u16,
    pub template_coverage_frac: f32,
    pub worst_buried_core_site_bits: Option<f32>,
}

/// Evaluates `query_residues` directly against `ref_residues` using pure Dutton (2024)
/// `ProteinMPNN` 3D log-odds calibrated to bits (`ddg_nats / LN_2`) plus strictly monotonic
/// structural indel penalties (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Sequence lengths <= 16384 are exact in f32"
)]
pub fn evaluate_mpnn_3d_only_construct(
    query_residues: &[Residue],
    ref_residues: &[Residue],
    ref_to_mpnn_atom: &[Option<usize>],
    mpnn_ddg_nats: &[[f32; 20]],
    buried_core_atom_mask: Option<&[bool]>,
    reference_accession: Option<String>,
) -> Mpnn3dSingleConstructResult {
    if query_residues.is_empty() || ref_residues.is_empty() || mpnn_ddg_nats.is_empty() {
        return Mpnn3dSingleConstructResult {
            summary: ConstructFitnessSummary::default(),
            aligned_positions: 0,
            template_coverage_frac: 0.0,
            worst_buried_core_site_bits: None,
        };
    }

    let pair_id = compute_pairwise_indel_consistent_identity(query_residues, ref_residues);
    let reference_pct_id = pair_id.pct_id_rounded_1dp();
    let template_coverage_frac =
        f32::from(pair_id.aligned_positions) / (query_residues.len() as f32);

    if query_residues == ref_residues
        || (pair_id.total_mutated_positions == 0
            && usize::from(pair_id.aligned_positions) == ref_residues.len())
    {
        return Mpnn3dSingleConstructResult {
            summary: ConstructFitnessSummary {
                mutated_positions: 0,
                delta_e_indep: 0.0,
                delta_e_epistatic: 0.0,
                delta_e_total: 0.0,
                effect_class: Some(MutationalEffectClass::NearlyNeutral),
                reference_accession,
                reference_pct_id,
                mpnn_3d_delta_e: Some(0.0),
                fitness_source: Some(FitnessSource::Mpnn3dOnly),
            },
            aligned_positions: pair_id.aligned_positions,
            template_coverage_frac,
            worst_buried_core_site_bits: None,
        };
    }

    let proj = FrameProjection::<Construct, Construct>::build(query_residues, ref_residues);
    let scored = score_aligned_candidate_mpnn_3d_only(
        query_residues,
        ref_residues,
        &proj,
        Mpnn3dScoringContext {
            ref_to_mpnn_atom,
            mpnn_ddg_nats,
            buried_core_atom_mask,
            exempt_initiator_met: false,
            parent_folded_core_span: None,
        },
    );
    let delta_e_indep = mpnn_nats_to_bits(scored.raw_mpnn_nats) + scored.indel_bits;
    let delta_e_total = delta_e_indep;
    Mpnn3dSingleConstructResult {
        summary: ConstructFitnessSummary {
            mutated_positions: pair_id.total_mutated_positions,
            delta_e_indep,
            delta_e_epistatic: 0.0,
            delta_e_total,
            effect_class: (pair_id.alignment_denominator() > 0)
                .then(|| MutationalEffectClass::from_delta_e(delta_e_total)),
            reference_accession,
            reference_pct_id,
            mpnn_3d_delta_e: Some(scored.raw_mpnn_nats),
            fitness_source: Some(FitnessSource::Mpnn3dOnly),
        },
        aligned_positions: pair_id.aligned_positions,
        template_coverage_frac,
        worst_buried_core_site_bits: scored.worst_buried_core_site_bits,
    }
}

#[derive(Copy, Clone)]
struct Mpnn3dScoringContext<'a> {
    ref_to_mpnn_atom: &'a [Option<usize>],
    mpnn_ddg_nats: &'a [[f32; 20]],
    buried_core_atom_mask: Option<&'a [bool]>,
    exempt_initiator_met: bool,
    parent_folded_core_span: Option<(usize, usize)>,
}

struct Mpnn3dCandidateScore {
    raw_mpnn_nats: f32,
    indel_bits: f32,
    worst_buried_core_site_bits: Option<f32>,
    top_defect: String,
}

fn update_worst_defect(slot: &mut Option<(f32, String)>, candidate: (f32, String)) {
    if slot
        .as_ref()
        .is_none_or(|(best_p, _)| candidate.0 < *best_p)
    {
        *slot = Some(candidate);
    }
}

fn score_terminal_mpnn_truncations(
    first_r: Option<usize>,
    last_r: Option<usize>,
    ref_len: usize,
    ctx: Mpnn3dScoringContext<'_>,
    worst_indel: &mut Option<(f32, String)>,
) -> f32 {
    let (Some(f_r), Some(l_r)) = (first_r, last_r) else {
        return 0.0;
    };
    let mut pen = 0.0_f32;
    if f_r > 0 && !(ctx.exempt_initiator_met && f_r == 1) {
        let (raw_pen, core_deleted, label) = score_mpnn_deletion_run_detailed(
            0,
            f_r,
            ctx.ref_to_mpnn_atom,
            ctx.buried_core_atom_mask,
        );
        let adj_pen = if core_deleted == 0
            && ctx
                .parent_folded_core_span
                .is_some_and(|(core_lo, _)| f_r <= core_lo)
        {
            super::attenuate_terminal_idr_deletion(raw_pen)
        } else {
            raw_pen
        };
        pen += adj_pen;
        if adj_pen < 0.0 {
            update_worst_defect(worst_indel, (adj_pen, label));
        }
    }
    if l_r + 1 < ref_len {
        let (raw_pen, core_deleted, label) = score_mpnn_deletion_run_detailed(
            l_r + 1,
            ref_len,
            ctx.ref_to_mpnn_atom,
            ctx.buried_core_atom_mask,
        );
        let adj_pen = if core_deleted == 0
            && ctx
                .parent_folded_core_span
                .is_some_and(|(_, core_hi)| l_r + 1 > core_hi)
        {
            super::attenuate_terminal_idr_deletion(raw_pen)
        } else {
            raw_pen
        };
        pen += adj_pen;
        if adj_pen < 0.0 {
            update_worst_defect(worst_indel, (adj_pen, label));
        }
    }
    pen
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Run lengths <= 16384 fit cleanly in f32"
)]
fn score_aligned_candidate_mpnn_3d_only(
    cand_residues: &[Residue],
    ref_residues: &[Residue],
    proj: &FrameProjection<Construct, Construct>,
    ctx: Mpnn3dScoringContext<'_>,
) -> Mpnn3dCandidateScore {
    let ref_to_mpnn_atom = ctx.ref_to_mpnn_atom;
    let mpnn_ddg_nats = ctx.mpnn_ddg_nats;
    let buried_core_atom_mask = ctx.buried_core_atom_mask;
    let (mut raw_mpnn_nats, mut indel_bits) = (0.0_f32, 0.0_f32);
    let (mut worst_buried_core_site_bits, mut worst_sub, mut worst_indel) = (None, None, None);
    let (mut prev, mut first_r, mut last_r) = (None, None, None);

    for (r_idx, &ref_aa) in ref_residues.iter().enumerate() {
        let Some(q_pos0) = proj.project_back_raw_0based(r_idx) else {
            continue;
        };
        let q_idx = q_pos0.as_usize();
        let Some(&q_aa) = cand_residues.get(q_idx) else {
            continue;
        };
        first_r.get_or_insert(r_idx);
        last_r = Some(r_idx);

        if let Some((prev_q, prev_r)) = prev {
            if r_idx > prev_r + 1 {
                let (del_pen, _, label) = score_mpnn_deletion_run_detailed(
                    prev_r + 1,
                    r_idx,
                    ref_to_mpnn_atom,
                    buried_core_atom_mask,
                );
                indel_bits += del_pen;
                if del_pen < 0.0 {
                    update_worst_defect(&mut worst_indel, (del_pen, label));
                }
            }
            if q_idx > prev_q + 1 {
                let ins_len = q_idx - (prev_q + 1);
                let pen = MPNN_3D_GAP_OPEN_BITS + MPNN_3D_COIL_EXTEND_BITS * (ins_len as f32);
                indel_bits += pen;
                update_worst_defect(
                    &mut worst_indel,
                    (pen, format!("ins({}+{ins_len})", prev_r + 1)),
                );
            }
        }
        prev = Some((q_idx, r_idx));

        if q_aa != ref_aa
            && canonical_aa_index(ref_aa).is_some()
            && let Some(alt_idx) = canonical_aa_index(q_aa)
            && let Some(atom_idx) = ref_to_mpnn_atom.get(r_idx).copied().flatten()
            && let Some(row) = mpnn_ddg_nats.get(atom_idx)
        {
            let ddg = row[alt_idx];
            if ddg.is_finite() {
                raw_mpnn_nats += ddg;
                let bits = mpnn_nats_to_bits(ddg);
                if buried_core_atom_mask
                    .and_then(|m| m.get(atom_idx).copied())
                    .unwrap_or(false)
                {
                    worst_buried_core_site_bits =
                        Some(worst_buried_core_site_bits.map_or(bits, |cur: f32| cur.min(bits)));
                }
                let desc = format!(
                    "{}{}{} (MPNN={ddg:+.2} nats)",
                    ref_aa.to_char(),
                    r_idx + 1,
                    q_aa.to_char()
                );
                update_worst_defect(&mut worst_sub, (bits, desc));
            }
        }
    }

    indel_bits +=
        score_terminal_mpnn_truncations(first_r, last_r, ref_residues.len(), ctx, &mut worst_indel);

    let top_defect = match (worst_indel, worst_sub) {
        (Some((ip, idesc)), Some((sp, sdesc))) => {
            if ip <= sp {
                idesc
            } else {
                sdesc
            }
        }
        (Some((_, idesc)), None) => idesc,
        (None, Some((_, sdesc))) => sdesc,
        (None, None) => "WT".to_owned(),
    };

    Mpnn3dCandidateScore {
        raw_mpnn_nats,
        indel_bits,
        worst_buried_core_site_bits,
        top_defect,
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Deleted modeled residue count <= 16384 fits cleanly in f32"
)]
fn score_mpnn_deletion_run_detailed(
    start_r: usize,
    end_r: usize,
    ref_to_mpnn_atom: &[Option<usize>],
    buried_core_atom_mask: Option<&[bool]>,
) -> (f32, usize, String) {
    let mut modeled_deleted = 0usize;
    let mut core_deleted = 0usize;
    for r in start_r..end_r {
        if let Some(atom_idx) = ref_to_mpnn_atom.get(r).copied().flatten() {
            modeled_deleted += 1;
            if buried_core_atom_mask
                .and_then(|m| m.get(atom_idx).copied())
                .unwrap_or(false)
            {
                core_deleted += 1;
            }
        }
    }
    if modeled_deleted == 0 {
        return (0.0, 0, String::new());
    }
    let coil_deleted = modeled_deleted - core_deleted;
    let pen = MPNN_3D_GAP_OPEN_BITS
        + MPNN_3D_CORE_DEL_EXTEND_BITS * (core_deleted as f32)
        + MPNN_3D_COIL_EXTEND_BITS * (coil_deleted as f32);
    let label = if core_deleted > 0 {
        format!("del_core({}..={})", start_r + 1, end_r)
    } else {
        format!("del({}..={})", start_r + 1, end_r)
    };
    (pen, core_deleted, label)
}

/// Evaluates `1..=128` batch candidate constructs under orphan `Mpnn3dOnly` scoring
/// (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`), enforcing `< 50%` identity/coverage outlier tagging,
/// strictly monotonic structural indel penalties, and automatic `ParentAnchored` vs.
/// `DivergentOrtholog` batch-median centering.
struct RawMpnnBatchCand {
    construct_idx: u16,
    construct_label: String,
    mutated_sites: u16,
    raw_bits: f32,
    raw_mpnn_nats: Option<f32>,
    pct_id_to_ref: f32,
    outlier_rank: u8,
    top_defect: String,
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Batch size <= 128 fits in u16 and alignment counts <= 16384 fit cleanly in f32"
)]
fn score_single_mpnn_batch_entry(
    idx: usize,
    raw_entry: &str,
    ref_residues: &[Residue],
    base_ctx: Mpnn3dScoringContext<'_>,
) -> anyhow::Result<RawMpnnBatchCand> {
    let (label, residues) = parse_labeled_construct_sequence_tolerant(raw_entry, idx)?;
    if residues.is_empty() {
        return Ok(RawMpnnBatchCand {
            construct_idx: idx as u16,
            construct_label: label,
            mutated_sites: 0,
            raw_bits: 0.0,
            raw_mpnn_nats: None,
            pct_id_to_ref: 0.0,
            outlier_rank: 3,
            top_defect: "EMPTY_SEQUENCE".to_owned(),
        });
    }
    if crate::biophysics::evaluate_nucleotide_like_sequence(&residues).is_some() {
        return Ok(RawMpnnBatchCand {
            construct_idx: idx as u16,
            construct_label: label,
            mutated_sites: 0,
            raw_bits: 0.0,
            raw_mpnn_nats: None,
            pct_id_to_ref: 0.0,
            outlier_rank: 2,
            top_defect: "NUCLEOTIDE_LIKE".to_owned(),
        });
    }
    let stripped = super::strip_non_homologous_terminal_cassette_detailed(&residues, ref_residues);
    let residues = stripped.slice;
    let pair_id = compute_pairwise_indel_consistent_identity(residues, ref_residues);
    let pct_id = pair_id.pct_id();
    let cov_pct = f32::from(pair_id.aligned_positions) * 100.0
        / (ref_residues.len() as f32).max(residues.len() as f32);
    if pct_id < MPNN_3D_BATCH_MIN_ID_AND_COV_PCT || cov_pct < MPNN_3D_BATCH_MIN_ID_AND_COV_PCT {
        return Ok(RawMpnnBatchCand {
            construct_idx: idx as u16,
            construct_label: label,
            mutated_sites: pair_id.total_mutated_positions,
            raw_bits: -100.0,
            raw_mpnn_nats: None,
            pct_id_to_ref: pct_id,
            outlier_rank: 1,
            top_defect: "unaligned_outlier (<50% id/cov vs 3D template)".to_owned(),
        });
    }
    let proj = FrameProjection::<Construct, Construct>::build(residues, ref_residues);
    let entry_ctx = Mpnn3dScoringContext {
        exempt_initiator_met: stripped.stripped_n_cassette
            && ref_residues.first() == Some(&Residue::M),
        ..base_ctx
    };
    let scored = score_aligned_candidate_mpnn_3d_only(residues, ref_residues, &proj, entry_ctx);
    Ok(RawMpnnBatchCand {
        construct_idx: idx as u16,
        construct_label: label,
        mutated_sites: pair_id.total_mutated_positions,
        raw_bits: mpnn_nats_to_bits(scored.raw_mpnn_nats) + scored.indel_bits,
        raw_mpnn_nats: Some(scored.raw_mpnn_nats),
        pct_id_to_ref: pct_id,
        outlier_rank: 0,
        top_defect: scored.top_defect,
    })
}

pub fn evaluate_mpnn_3d_only_batch(
    ref_residues: &[Residue],
    ref_to_mpnn_atom: &[Option<usize>],
    mpnn_ddg_nats: &[[f32; 20]],
    buried_core_atom_mask: Option<&[bool]>,
    construct_seqs: &[String],
) -> anyhow::Result<Vec<ConstructBatchRankEntry>> {
    evaluate_mpnn_3d_only_batch_with_options(
        ref_residues,
        ref_to_mpnn_atom,
        mpnn_ddg_nats,
        buried_core_atom_mask,
        construct_seqs,
        None,
    )
}

fn resolve_mpnn_batch_mode_and_anchor(raw_cands: &[RawMpnnBatchCand]) -> (BatchRankingMode, f32) {
    let aligned_scores: Vec<f32> = raw_cands
        .iter()
        .filter(|c| c.outlier_rank == 0)
        .map(|c| c.raw_bits)
        .collect();
    let all_parent_anchored = raw_cands
        .iter()
        .filter(|c| c.outlier_rank == 0)
        .all(|c| c.pct_id_to_ref >= MIN_BATCH_PARENT_IDENTITY_PCT);
    let ranking_mode = if !aligned_scores.is_empty() && all_parent_anchored {
        BatchRankingMode::ParentAnchored
    } else {
        BatchRankingMode::DivergentOrtholog
    };
    let median_anchor =
        if ranking_mode == BatchRankingMode::DivergentOrtholog && !aligned_scores.is_empty() {
            let mut sorted = aligned_scores;
            sorted.sort_by(f32::total_cmp);
            let mid = sorted.len() / 2;
            if sorted.len() % 2 == 1 {
                sorted[mid]
            } else {
                f32::midpoint(sorted[mid - 1], sorted[mid])
            }
        } else {
            0.0
        };
    (ranking_mode, median_anchor)
}

/// Evaluates `1..=128` batch candidate constructs under orphan `Mpnn3dOnly` scoring with optional
/// `0-based` inclusive `parent_folded_core_span` for terminal IDR deletion attenuation (`RW-3`).
///
/// # Errors
/// Returns an error if `construct_seqs` is empty, exceeds [`MAX_CONSTRUCT_BATCH_SIZE`], or
/// contains invalid sequence formatting, or if `ref_residues` / `mpnn_ddg_nats` is empty.
#[expect(
    clippy::cast_possible_truncation,
    reason = "Batch size <= 128 fits in u16"
)]
pub fn evaluate_mpnn_3d_only_batch_with_options(
    ref_residues: &[Residue],
    ref_to_mpnn_atom: &[Option<usize>],
    mpnn_ddg_nats: &[[f32; 20]],
    buried_core_atom_mask: Option<&[bool]>,
    construct_seqs: &[String],
    parent_folded_core_span: Option<(usize, usize)>,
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
    if ref_residues.is_empty() || mpnn_ddg_nats.is_empty() {
        anyhow::bail!(
            "3D template residues and MPNN log-odds are required for orphan batch ranking"
        );
    }

    let base_ctx = Mpnn3dScoringContext {
        ref_to_mpnn_atom,
        mpnn_ddg_nats,
        buried_core_atom_mask,
        exempt_initiator_met: false,
        parent_folded_core_span,
    };
    let mut raw_cands = Vec::with_capacity(construct_seqs.len());
    for (idx, raw_entry) in construct_seqs.iter().enumerate() {
        raw_cands.push(score_single_mpnn_batch_entry(
            idx,
            raw_entry,
            ref_residues,
            base_ctx,
        )?);
    }

    let (ranking_mode, median_anchor) = resolve_mpnn_batch_mode_and_anchor(&raw_cands);

    let mut ranked: Vec<(u8, ConstructBatchRankEntry)> = raw_cands
        .into_iter()
        .map(|c| {
            let is_outlier = c.outlier_rank > 0;
            let score = if is_outlier {
                c.raw_bits
            } else {
                c.raw_bits - median_anchor
            };
            let effect_class = if !is_outlier && ranking_mode == BatchRankingMode::ParentAnchored {
                Some(MutationalEffectClass::from_delta_e(score))
            } else {
                None
            };
            (
                c.outlier_rank,
                ConstructBatchRankEntry {
                    rank: 0,
                    construct_idx: c.construct_idx,
                    construct_label: c.construct_label,
                    mutated_sites: c.mutated_sites,
                    composite_score: score,
                    delta_log_odds: score,
                    epistatic_penalty: 0.0,
                    ultraconserved_violations: 0,
                    effect_class,
                    is_unaligned_outlier: is_outlier,
                    ranking_mode,
                    top_defect: c.top_defect,
                    mpnn_3d_delta_e: c.raw_mpnn_nats,
                    fitness_source: (!is_outlier).then_some(FitnessSource::Mpnn3dOnly),
                },
            )
        })
        .collect();

    ranked.sort_by(|(oa, a), (ob, b)| {
        oa.cmp(ob)
            .then_with(|| b.composite_score.total_cmp(&a.composite_score))
            .then_with(|| a.mutated_sites.cmp(&b.mutated_sites))
            .then_with(|| a.construct_idx.cmp(&b.construct_idx))
    });
    let mut entries: Vec<ConstructBatchRankEntry> = ranked.into_iter().map(|(_, e)| e).collect();
    for (i, entry) in entries.iter_mut().enumerate() {
        entry.rank = (i + 1) as u16;
    }
    Ok(entries)
}

/// Evaluates an orphan / shallow-MSA windowed in-silico DMS scan (`W <= 64`) directly from
/// Dutton (2024) `ProteinMPNN` 3D single-mutant log-odds (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`),
/// emitting `centroid_col: None`, `centroid_span: None`, `locked_columns_hex: None`, and
/// `fitness_source: Some(FitnessSource::Mpnn3dOnly)`.
pub fn scan_windowed_dms_mpnn_3d_only(
    base_residues: &[Residue],
    base_to_mpnn_atom: &[Option<usize>],
    mpnn_ddg_nats: &[[f32; 20]],
    span_start_1idx: u16,
    span_end_1idx: u16,
    top_k: usize,
) -> anyhow::Result<WindowedDmsReport> {
    scan_windowed_dms_mpnn_3d_only_with_extra_locks(
        base_residues,
        base_to_mpnn_atom,
        mpnn_ddg_nats,
        span_start_1idx,
        span_end_1idx,
        top_k,
        None,
    )
}

fn validate_mpnn_dms_span(
    base_len: usize,
    span_start_1idx: u16,
    span_end_1idx: u16,
) -> anyhow::Result<(ConstructSpan1, u16)> {
    if base_len == 0 {
        anyhow::bail!("Construct sequence is empty");
    }
    if span_start_1idx == 0
        || span_end_1idx < span_start_1idx
        || usize::from(span_end_1idx) > base_len
    {
        anyhow::bail!(
            "Invalid scan_mutagenesis_span [{span_start_1idx}, {span_end_1idx}]: must satisfy 1 <= start <= end <= {base_len} (construct frame)"
        );
    }
    let span_width = span_end_1idx - span_start_1idx + 1;
    if span_width > MAX_DMS_WINDOW_COLS {
        anyhow::bail!(
            "scan_mutagenesis_span width {span_width} exceeds maximum allowed ({MAX_DMS_WINDOW_COLS} positions)"
        );
    }
    let span = ConstructSpan1::from_raw_1based(span_start_1idx, span_end_1idx)
        .ok_or_else(|| anyhow::anyhow!("Invalid construct scan_mutagenesis_span"))?;
    Ok((span, span_width))
}

/// Evaluates an orphan / shallow-MSA windowed in-silico DMS scan (`W <= 64`) directly from
/// Dutton (2024) `ProteinMPNN` 3D single-mutant log-odds while honoring optional verified 3D
/// cofactor/pocket column locks (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`, `INV-DMS-COFACTOR-LOCK-1`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "Window columns <= 64 and evaluated singles <= 1216 fit in u16/u32"
)]
pub fn scan_windowed_dms_mpnn_3d_only_with_extra_locks(
    base_residues: &[Residue],
    base_to_mpnn_atom: &[Option<usize>],
    mpnn_ddg_nats: &[[f32; 20]],
    span_start_1idx: u16,
    span_end_1idx: u16,
    top_k: usize,
    extra_locked_construct_mask: Option<&[bool]>,
) -> anyhow::Result<WindowedDmsReport> {
    let (span, span_width) =
        validate_mpnn_dms_span(base_residues.len(), span_start_1idx, span_end_1idx)?;
    let max_cap = usize::from(MAX_DMS_WINDOW_COLS) * 19;
    let effective_k = if top_k == 0 {
        DEFAULT_DMS_TOP_K
    } else {
        top_k.min(max_cap)
    };

    let mut singles = Vec::with_capacity(usize::from(span_width) * 19);
    let mut modeled_cols = 0u16;
    let mut locked_mask = 0u64;
    let mut locked_count = 0u16;
    for pos1_raw in span_start_1idx..=span_end_1idx {
        let Some(pos1) = ConstructPos1::new(pos1_raw) else {
            continue;
        };
        let pos0 = pos1.to_0based().as_usize();
        let Some(&ref_aa) = base_residues.get(pos0) else {
            continue;
        };
        if canonical_aa_index(ref_aa).is_none() {
            continue;
        }
        let Some(atom_idx) = base_to_mpnn_atom.get(pos0).copied().flatten() else {
            continue;
        };
        let Some(row) = mpnn_ddg_nats.get(atom_idx) else {
            continue;
        };
        modeled_cols = modeled_cols.saturating_add(1);
        let locked = extra_locked_construct_mask
            .and_then(|m| m.get(pos0).copied())
            .unwrap_or(false);
        if locked {
            let bit = u32::from(pos1_raw - span_start_1idx);
            if bit < 64 {
                locked_mask |= 1u64 << bit;
            }
            locked_count = locked_count.saturating_add(1);
            continue;
        }
        let ref_char = ref_aa.to_char();
        for &cand_aa in &Residue::ALL[..20] {
            if cand_aa == ref_aa {
                continue;
            }
            let ddg = row[cand_aa.as_usize()];
            if !ddg.is_finite() {
                continue;
            }
            let score_bits = mpnn_nats_to_bits(ddg);
            let mut_char = cand_aa.to_char();
            singles.push(DmsSingleMutantEntry {
                rank: 0,
                centroid_col: None,
                construct_pos: Some(pos1),
                wt_aa: ref_char,
                mut_aa: mut_char,
                mutation_code: format!("{ref_char}{pos1_raw}{mut_char}"),
                composite_score: score_bits,
                delta_log_odds: score_bits,
                epistatic_penalty: 0.0,
                ultraconserved: false,
            });
        }
    }

    let evaluated_single_mutants = singles.len() as u32;
    singles.sort_by(|a, b| {
        b.composite_score
            .total_cmp(&a.composite_score)
            .then_with(|| a.construct_pos.cmp(&b.construct_pos))
            .then_with(|| a.mut_aa.cmp(&b.mut_aa))
    });
    singles.truncate(effective_k);
    for (idx, item) in singles.iter_mut().enumerate() {
        item.rank = (idx + 1) as u16;
    }

    Ok(WindowedDmsReport {
        target: DmsWindowTarget::Construct { span },
        centroid_span: None,
        window_cols: modeled_cols,
        evaluated_single_mutants,
        evaluated_double_mutants: 0,
        mutable_columns_count: modeled_cols.saturating_sub(locked_count),
        locked_columns_count: locked_count,
        locked_columns_hex: (locked_count > 0).then(|| format!("0x{locked_mask:016x}")),
        top_single_mutants: singles,
        top_double_mutants: Vec::new(),
        fitness_source: Some(FitnessSource::Mpnn3dOnly),
    })
}
