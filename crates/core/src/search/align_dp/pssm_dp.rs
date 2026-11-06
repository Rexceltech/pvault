//! Position-Specific Scoring Matrix (`QueryPssmProfile`) Synthesis & Gotoh Affine-Gap Aligner
//! (`pvault_core::search::align_dp::pssm_dp`).

use super::{
    AlignerScratch, CentroidAlignment, GAP_EXTEND, GAP_EXTEND_I16, NEG_INF, OverhangMode,
    ScoreOnlyRowState, ScoreOnlyRowStateI16, TRACE_EXTEND_F, TRACE_PRED_DELETE_FROM_QUERY,
    TraceRowQuery, TraceRowState, align_query_to_centroid_with_options, empty_centroid_alignment,
    init_score_only_first_row, init_score_only_first_row_i16, init_trace_first_row,
    step_pass1_row_score_only_entropy, step_pass1_row_score_only_uniform,
    step_pass1_row_score_only_uniform_i16, step_trace_row_entropy_weighted,
    step_trace_row_uniform_gaps, traceback_affine_dp,
};
use crate::blosum::{BLOSUM62_BG_PROBS, BLOSUM62_SCORES};
use crate::delta::{compute_alignment_stats, extract_delta};
use crate::search::stats::{CompositionBiasMode, ScoringMode, compute_local_composition_bias};
use crate::simd::{MAX_I16_SCORE_ONLY_DP_LEN, NEG_INF_I16};
use crate::types::{DeltaOp, EntropyBin, QueryPos, Residue, SequenceDelta};
use std::sync::LazyLock;

/// Precomputed $20 \times 20$ BLOSUM62 conditional target probability table
/// `q(a | b) = p_a * 2^(S_BLOSUM62(a, b) / 2) / sum_{a'} p_{a'} * 2^(S_BLOSUM62(a', b) / 2)`
/// indexed as `BLOSUM62_CONDITIONAL_PROB[b][a]` for observed amino acid `b` and target amino acid `a`
/// (Altschul et al. 1997, Eq. 2).
static BLOSUM62_CONDITIONAL_PROB: LazyLock<[[f32; 20]; 20]> = LazyLock::new(|| {
    let mut table = [[0.0f32; 20]; 20];
    for (b, row_out) in table.iter_mut().enumerate() {
        let mut unnorm = [0.0f32; 20];
        let mut norm = 0.0f32;
        for a in 0..20 {
            let w = BLOSUM62_BG_PROBS[a] * (f32::from(BLOSUM62_SCORES[a][b]) * 0.5).exp2();
            unnorm[a] = w;
            norm += w;
        }
        let inv_norm = if norm > 0.0 { 1.0 / norm } else { 0.05 };
        for (a, slot) in row_out.iter_mut().enumerate() {
            *slot = unnorm[a] * inv_norm;
        }
    }
    table
});

/// Contiguous position-specific scoring matrix (PSSM) profile (`L_query * 20` signed `i8` log-odds bytes)
/// synthesized from the query and Pass-1 aligned centroid sequences.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryPssmProfile {
    rows: Vec<[i8; Residue::COUNT]>,
}

impl QueryPssmProfile {
    /// Returns the number of query columns in the profile.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Returns `true` if the profile has zero query columns.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Returns the 20-byte log-odds substitution row for query column `q_idx`.
    #[inline]
    #[must_use]
    pub fn row(&self, q_idx: usize) -> &[i8; Residue::COUNT] {
        &self.rows[q_idx]
    }

    /// Synthesizes a single PSSM column row from observed column amino acid counts using
    /// PSI-BLAST probability-space pseudocount blending (Altschul et al. 1997, Eq. 2):
    /// `g_{c,a} = sum_b f_{c,b} * q(a | b)`, `Q_{c,a} = (alpha * f_{c,a} + beta * g_{c,a}) / (alpha + beta)`,
    /// and half-bit log-odds `round(2 * log2(Q_{c,a} / p_a))` clamped to `[-12, 15]`.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "Blended log-odds score is explicitly clamped to [-12, 15] before casting to i8"
    )]
    pub fn column_from_counts(
        q_res: Residue,
        col_counts: &[u16; Residue::COUNT],
    ) -> [i8; Residue::COUNT] {
        const BETA_PSEUDOCOUNT: f32 = 10.0;
        let total_obs: u32 = col_counts[..20].iter().map(|&c| u32::from(c)).sum();
        if total_obs == 0 {
            return BLOSUM62_SCORES[q_res.as_usize()];
        }
        let total_f = total_obs as f32;
        let alpha = (total_f - 1.0).max(1.0);
        let inv_alpha_beta = 1.0 / (alpha + BETA_PSEUDOCOUNT);

        let mut f_obs = [0.0f32; 20];
        for (b, slot) in f_obs.iter_mut().enumerate() {
            *slot = f32::from(col_counts[b]) / total_f;
        }

        let q_cond = &*BLOSUM62_CONDITIONAL_PROB;
        let mut g_pseudo = [0.0f32; 20];
        for (b, &f_b) in f_obs.iter().enumerate() {
            if f_b > 0.0 {
                let cond_row = &q_cond[b];
                for (a, g_slot) in g_pseudo.iter_mut().enumerate() {
                    *g_slot += f_b * cond_row[a];
                }
            }
        }

        let mut row = BLOSUM62_SCORES[q_res.as_usize()];
        for a in 0..20 {
            let q_blend = (alpha * f_obs[a] + BETA_PSEUDOCOUNT * g_pseudo[a]) * inv_alpha_beta;
            let p_a = BLOSUM62_BG_PROBS[a].max(1e-6);
            let log_odds_half_bits = 2.0 * (q_blend.max(1e-9) / p_a).log2();
            row[a] = log_odds_half_bits.round().clamp(-12.0, 15.0) as i8;
        }
        row
    }

    /// Synthesizes a `QueryPssmProfile` directly from `query` and the top aligned Pass-1 centroids
    /// (`(centroid_residues, query_to_centroid_delta, pct_id)`) without touching Section 5 `.pvpack`.
    #[must_use]
    pub fn from_pass1_centroids(
        query: &[Residue],
        pass1_centroids: &[(&[Residue], &SequenceDelta, u8)],
    ) -> Self {
        let q_len = query.len();
        let mut counts = vec![[0u16; Residue::COUNT]; q_len];

        // Seed with query self-observation (weight 2).
        for (q_idx, &q_res) in query.iter().enumerate() {
            counts[q_idx][q_res.as_usize()] = counts[q_idx][q_res.as_usize()].saturating_add(2);
        }

        // Accumulate aligned Match/Substitute residues from Pass-1 centroids along their SequenceDelta paths.
        for &(centroid, delta, pct_id) in pass1_centroids {
            let weight: u16 = if pct_id >= 50 { 2 } else { 1 };
            let mut q_pos = usize::from(delta.start_pos.0);
            let mut c_pos = 0usize;
            for op in &delta.ops {
                match op {
                    DeltaOp::Match { len } => {
                        let n = usize::from(len.get());
                        for offset in 0..n {
                            let qi = q_pos.saturating_add(offset);
                            let ci = c_pos.saturating_add(offset);
                            if let (Some(col_counts), Some(&c_res)) =
                                (counts.get_mut(qi), centroid.get(ci))
                            {
                                let slot = &mut col_counts[c_res.as_usize()];
                                *slot = slot.saturating_add(weight);
                            }
                        }
                        q_pos = q_pos.saturating_add(n);
                        c_pos = c_pos.saturating_add(n);
                    }
                    DeltaOp::Substitute { ranks } => {
                        let n = ranks.len();
                        for offset in 0..n {
                            let qi = q_pos.saturating_add(offset);
                            let ci = c_pos.saturating_add(offset);
                            if let (Some(col_counts), Some(&c_res)) =
                                (counts.get_mut(qi), centroid.get(ci))
                            {
                                let slot = &mut col_counts[c_res.as_usize()];
                                *slot = slot.saturating_add(weight);
                            }
                        }
                        q_pos = q_pos.saturating_add(n);
                        c_pos = c_pos.saturating_add(n);
                    }
                    DeltaOp::Insert { residues } => {
                        c_pos = c_pos.saturating_add(residues.len());
                    }
                    DeltaOp::Delete { len } => {
                        q_pos = q_pos.saturating_add(usize::from(len.get()));
                    }
                }
            }
        }

        let mut rows = Vec::with_capacity(q_len);
        for (q_idx, &q_res) in query.iter().enumerate() {
            let col_counts = &counts[q_idx];
            let total_obs: u32 = col_counts[..20].iter().map(|&c| u32::from(c)).sum();
            if total_obs <= 2 {
                rows.push(BLOSUM62_SCORES[q_res.as_usize()]);
            } else {
                rows.push(Self::column_from_counts(q_res, col_counts));
            }
        }

        Self { rows }
    }
}

/// Bundled scoring and threshold options for PSSM-to-centroid Gotoh dynamic programming.
#[derive(Copy, Clone, Debug)]
pub struct PssmAlignmentOptions<'a> {
    pub min_pct_id: u8,
    pub comp_bias: CompositionBiasMode,
    pub scoring_mode: ScoringMode,
    pub centroid_entropy_bins: Option<&'a [EntropyBin]>,
}

/// Aligns `query` using a precomputed `QueryPssmProfile` against `centroid` inside reusable `AlignerScratch`.
#[must_use]
pub fn align_pssm_to_centroid_with_options(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    centroid: &[Residue],
    opts: PssmAlignmentOptions<'_>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    let min_score = if opts.min_pct_id > 0 { 1 } else { i32::MIN };
    align_pssm_to_centroid_with_score_floor(query, pssm, centroid, opts, min_score, None, scratch)
}

/// Aligns `query` using `pssm` against `centroid` with an explicit `min_score` Pass-1 gate
/// and optional precomputed composition bias (`INV-DP-SCORE-GATE-1`).
#[must_use]
pub fn align_pssm_to_centroid_with_score_floor(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    centroid: &[Residue],
    opts: PssmAlignmentOptions<'_>,
    min_score: i32,
    precomputed_comp_bias: Option<&[i8]>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    if pssm.len() != query.len() {
        return align_query_to_centroid_with_options(
            query,
            centroid,
            opts.min_pct_id,
            opts.comp_bias,
            opts.scoring_mode,
            opts.centroid_entropy_bins,
            scratch,
        );
    }
    let query_len = query.len();
    let centroid_len = centroid.len();
    if query_len == 0 || centroid_len == 0 {
        if opts.min_pct_id > 0 || min_score > 0 {
            return None;
        }
        return Some(empty_centroid_alignment(query, centroid));
    }

    if precomputed_comp_bias.is_none() {
        if opts.comp_bias == CompositionBiasMode::LocalSlidingWindow20 {
            compute_local_composition_bias(query, &mut scratch.comp_bias);
        } else {
            scratch.comp_bias.clear();
        }
    }

    let entropy_bins = match opts.scoring_mode {
        ScoringMode::EntropyWeightedCore => opts.centroid_entropy_bins,
        ScoringMode::StandardBlosum62 => None,
    };

    let effective_min_score = if opts.min_pct_id > 0 {
        min_score.max(1)
    } else {
        min_score
    };
    if effective_min_score > i32::MIN {
        let end_score = score_pass1_pssm_with_options(
            query,
            pssm,
            centroid,
            precomputed_comp_bias,
            entropy_bins,
            scratch,
        );
        if end_score < effective_min_score {
            return None;
        }
    }

    let mut aln = align_pssm_with_trace_into_scratch_with_options(
        query,
        pssm,
        centroid,
        precomputed_comp_bias,
        entropy_bins,
        scratch,
    );
    if let Some(bins) = opts.centroid_entropy_bins {
        aln.core_pct_id = aln.compute_core_pct_id(bins);
    }
    (aln.pct_id >= opts.min_pct_id && aln.score >= effective_min_score).then_some(aln)
}

/// Aligns `query` using `pssm` against the unpacked centroid currently stored in `scratch.target_aa`
/// without cloning or reallocating `scratch.target_aa`.
#[must_use]
pub fn align_pssm_to_scratch_target_with_options(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    min_pct_id: u8,
    comp_bias: CompositionBiasMode,
    scoring_mode: ScoringMode,
    centroid_entropy_bins: Option<&[EntropyBin]>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    let min_score = if min_pct_id > 0 { 1 } else { i32::MIN };
    align_pssm_to_scratch_target_with_score_floor(
        query,
        pssm,
        PssmAlignmentOptions {
            min_pct_id,
            comp_bias,
            scoring_mode,
            centroid_entropy_bins,
        },
        min_score,
        None,
        scratch,
    )
}

/// Aligns `query` using `pssm` against `scratch.target_aa` with an explicit `min_score` Pass-1 gate
/// and optional precomputed composition bias (`INV-DP-SCORE-GATE-1`).
#[must_use]
pub fn align_pssm_to_scratch_target_with_score_floor(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    opts: PssmAlignmentOptions<'_>,
    min_score: i32,
    precomputed_comp_bias: Option<&[i8]>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let res = align_pssm_to_centroid_with_score_floor(
        query,
        pssm,
        &target_aa,
        opts,
        min_score,
        precomputed_comp_bias,
        scratch,
    );
    scratch.target_aa = target_aa;
    res
}

#[inline]
fn score_pass1_pssm_uniform_i16(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    scratch: &mut AlignerScratch,
) -> i32 {
    let query_len = query.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    let padded_stride = stride + 16;

    scratch.h_row_i16.clear();
    scratch.h_row_i16.resize(padded_stride, NEG_INF_I16);
    scratch.f_row_i16.clear();
    scratch.f_row_i16.resize(padded_stride, NEG_INF_I16);

    let h_row = &mut scratch.h_row_i16[..padded_stride];
    let f_row = &mut scratch.f_row_i16[..padded_stride];
    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);
    let overhang = OverhangMode::for_lengths(query_len, centroid_len);
    init_score_only_first_row_i16(&mut h_row[..stride], centroid_len, overhang);

    for q_idx in 0..query_len {
        let is_last_q = q_idx + 1 == query_len;
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let scores_q = pssm.row(q_idx);
        let prev_h_diag = h_row[0];

        h_row[0] = if overhang.free_query_overhang() {
            0
        } else {
            i16::try_from(q_idx + 1)
                .unwrap_or(i16::MAX)
                .saturating_mul(GAP_EXTEND_I16)
        };
        f_row[0] = NEG_INF_I16;

        step_pass1_row_score_only_uniform_i16(
            centroid,
            TraceRowQuery {
                scores_q,
                q_bias,
                is_last_q,
                overhang,
            },
            ScoreOnlyRowStateI16 {
                prev_h_diag,
                h_row,
                f_row,
            },
        );
    }

    i32::from(h_row[centroid_len])
}

#[inline]
fn score_pass1_pssm_with_options(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    entropy_bins: Option<&[EntropyBin]>,
    scratch: &mut AlignerScratch,
) -> i32 {
    let query_len = query.len();
    let centroid_len = centroid.len();
    if entropy_bins.is_none() && query_len.max(centroid_len) <= MAX_I16_SCORE_ONLY_DP_LEN {
        return score_pass1_pssm_uniform_i16(query, pssm, centroid, precomputed_comp_bias, scratch);
    }
    let stride = centroid_len + 1;

    scratch.h_row.clear();
    scratch.h_row.resize(stride, NEG_INF);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, NEG_INF);

    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);
    let overhang = OverhangMode::for_lengths(query_len, centroid_len);
    init_score_only_first_row(h_row, centroid_len, overhang);

    for q_idx in 0..query_len {
        let is_last_q = q_idx + 1 == query_len;
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let scores_q = pssm.row(q_idx);
        let prev_h_diag = h_row[0];

        h_row[0] = if overhang.free_query_overhang() {
            0
        } else {
            i32::try_from(q_idx + 1).unwrap_or(i32::MAX) * GAP_EXTEND
        };
        f_row[0] = NEG_INF;

        let row_q = TraceRowQuery {
            scores_q,
            q_bias,
            is_last_q,
            overhang,
        };
        let row_state = ScoreOnlyRowState {
            prev_h_diag,
            h_row,
            f_row,
        };
        if let Some(bins) = entropy_bins {
            step_pass1_row_score_only_entropy(centroid, bins, row_q, row_state);
        } else {
            step_pass1_row_score_only_uniform(centroid, row_q, row_state);
        }
    }

    h_row[centroid_len]
}

#[inline]
fn align_pssm_with_trace_into_scratch_with_options(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    entropy_bins: Option<&[EntropyBin]>,
    scratch: &mut AlignerScratch,
) -> CentroidAlignment {
    let query_len = query.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    let trace_len = (query_len + 1) * stride;

    if scratch.trace.len() < trace_len {
        scratch.trace.resize(trace_len, 0u8);
    }
    scratch.h_row.clear();
    scratch.h_row.resize(stride, NEG_INF);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, NEG_INF);

    let trace = &mut scratch.trace[..trace_len];
    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);
    let overhang = OverhangMode::for_lengths(query_len, centroid_len);

    init_trace_first_row(h_row, trace, centroid_len, overhang);

    for q_idx in 1..=query_len {
        let is_last_q = q_idx == query_len;
        let q_bias = comp_bias.get(q_idx - 1).copied().unwrap_or(0);
        let scores_q = pssm.row(q_idx - 1);
        let prev_h_diag = h_row[0];
        h_row[0] = if overhang.free_query_overhang() {
            0
        } else {
            i32::try_from(q_idx).unwrap_or(i32::MAX) * GAP_EXTEND
        };
        f_row[0] = NEG_INF;
        let row_trace = &mut trace[q_idx * stride..(q_idx + 1) * stride];
        row_trace[0] = if q_idx > 1 {
            TRACE_PRED_DELETE_FROM_QUERY | TRACE_EXTEND_F
        } else {
            TRACE_PRED_DELETE_FROM_QUERY
        };

        let row_q = TraceRowQuery {
            scores_q,
            q_bias,
            is_last_q,
            overhang,
        };
        let row_state = TraceRowState {
            prev_h_diag,
            h_row,
            f_row,
            row_trace,
        };
        if let Some(bins) = entropy_bins {
            step_trace_row_entropy_weighted(centroid, bins, row_q, row_state);
        } else {
            step_trace_row_uniform_gaps(centroid, row_q, row_state);
        }
    }

    let score = h_row[centroid_len];
    let cols = traceback_affine_dp(query, centroid, trace, stride);
    let delta = extract_delta(cols);
    let (pct_id_aligned, cov_query, cov_target) =
        compute_alignment_stats(query.len(), centroid.len(), &delta);

    let mut aln = CentroidAlignment {
        score,
        pct_id: pct_id_aligned,
        pct_id_aligned,
        core_pct_id: pct_id_aligned,
        cov_query,
        cov_target,
        query_start: QueryPos(delta.start_pos.0),
        query_to_centroid: delta,
    };
    if let Some(bins) = entropy_bins {
        aln.core_pct_id = aln.compute_core_pct_id(bins);
    }
    aln
}

#[cfg(test)]
mod tests {
    use super::{BLOSUM62_CONDITIONAL_PROB, QueryPssmProfile};
    use crate::blosum::BLOSUM62_SCORES;
    use crate::types::Residue;

    #[test]
    fn probability_space_pseudocount_blending_satisfies_normalization_and_jensen_inequality() {
        let q_cond = &*BLOSUM62_CONDITIONAL_PROB;
        for (b, row) in q_cond.iter().enumerate() {
            let sum: f32 = row.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-5,
                "Conditional target distribution q(. | {b}) must sum to 1.0, got {sum}"
            );
        }

        // Mixed column: 50% I (4 counts) and 50% V (4 counts).
        // Under linear score averaging, score(I) <= 0.5 * S(I,I) + 0.5 * S(V,I) = 0.5 * (4 + 3) = 3.5 -> 4,
        // and score(V) <= 0.5 * S(I,V) + 0.5 * S(V,V) = 0.5 * (3 + 4) = 3.5 -> 4.
        // Under probability-space blending (Altschul et al. 1997 Eq. 2), Q_{c,I} and Q_{c,V} yield
        // log-odds +5 for both I and V (exceeding the linear score average +4), while preserving
        // non-negative score for hydrophobic L and strongly disfavoring charged D.
        let mut counts = [0u16; Residue::COUNT];
        counts[Residue::I.as_usize()] = 6;
        counts[Residue::V.as_usize()] = 6;
        let row = QueryPssmProfile::column_from_counts(Residue::I, &counts);

        let i_idx = Residue::I.as_usize();
        let v_idx = Residue::V.as_usize();
        let linear_i = (BLOSUM62_SCORES[i_idx][i_idx] + BLOSUM62_SCORES[v_idx][i_idx] + 1) / 2;
        let linear_v = (BLOSUM62_SCORES[i_idx][v_idx] + BLOSUM62_SCORES[v_idx][v_idx] + 1) / 2;
        assert!(
            row[i_idx] > linear_i,
            "Probability-space blended score for I ({}) on 50% I / 50% V column must exceed linear BLOSUM62 average ({linear_i})",
            row[i_idx]
        );
        assert!(
            row[v_idx] > linear_v,
            "Probability-space blended score for V ({}) on 50% I / 50% V column must exceed linear BLOSUM62 average ({linear_v})",
            row[v_idx]
        );
        assert!(row[Residue::L.as_usize()] > row[Residue::D.as_usize()]);
        assert!(row[Residue::D.as_usize()] < 0);
    }
}
