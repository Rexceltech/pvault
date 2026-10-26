//! Position-Specific Scoring Matrix (`QueryPssmProfile`) Synthesis & Gotoh Affine-Gap Aligner
//! (`pvault_core::search::align_dp::pssm_dp`).

use super::{
    AlignerScratch, CentroidAlignment, DpPathStats, GAP_EXTEND, GAP_EXTEND_PACKED, GAP_OPEN,
    NEG_INF, NEG_INF_PACKED, TRACE_EXTEND_E, TRACE_EXTEND_F, TRACE_PRED_DELETE_FROM_QUERY,
    TRACE_PRED_INSERT_IN_CENTROID, TRACE_PRED_MATCH_OR_SUB, align_query_to_centroid_with_options,
    empty_centroid_alignment, entropy_adjusted_sub_and_gap, ge_packed_score, init_trace_first_row,
    pack_dp_score_only, terminal_overhang_gap_params, traceback_affine_dp, unpack_dp_stats,
};
use crate::blosum::BLOSUM62_SCORES;
use crate::delta::{compute_alignment_stats, extract_delta};
use crate::search::stats::{CompositionBiasMode, ScoringMode, compute_local_composition_bias};
use crate::types::{DeltaOp, EntropyBin, QueryPos, Residue, SequenceDelta};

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

    /// Synthesizes a `QueryPssmProfile` directly from `query` and the top aligned Pass-1 centroids
    /// (`(centroid_residues, query_to_centroid_delta, pct_id)`) without touching Section 5 `.pvpack`.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "Blended log-odds score is explicitly clamped to [-12, 15] before casting to i8"
    )]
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
            let total_obs: u32 = col_counts.iter().map(|&c| u32::from(c)).sum();
            if total_obs <= 2 {
                rows.push(BLOSUM62_SCORES[q_res.as_usize()]);
                continue;
            }
            let total_f = total_obs as f32;
            let mut row = [0i8; Residue::COUNT];
            for (target_aa, slot) in row.iter_mut().enumerate() {
                let mut weighted_blosum = 0.0f32;
                for (obs_aa, &obs_cnt) in col_counts.iter().enumerate() {
                    if obs_cnt > 0 {
                        weighted_blosum += (f32::from(obs_cnt) / total_f)
                            * f32::from(BLOSUM62_SCORES[obs_aa][target_aa]);
                    }
                }
                let base_score = f32::from(BLOSUM62_SCORES[q_res.as_usize()][target_aa]);
                let alpha = ((total_f - 2.0) / (total_f + 4.0)).clamp(0.15, 0.75);
                let blended = (1.0 - alpha) * base_score + alpha * weighted_blosum;
                *slot = blended.round().clamp(-12.0, 15.0) as i8;
            }
            rows.push(row);
        }

        Self { rows }
    }
}

/// Aligns `query` using a precomputed `QueryPssmProfile` against `centroid` inside reusable `AlignerScratch`.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Hot-path DP alignment kernel parameterized over query, PSSM, centroid, threshold, bias, scoring mode, entropy bins, and scratch"
)]
pub fn align_pssm_to_centroid_with_options(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    centroid: &[Residue],
    min_pct_id: u8,
    comp_bias: CompositionBiasMode,
    scoring_mode: ScoringMode,
    centroid_entropy_bins: Option<&[EntropyBin]>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    if pssm.len() != query.len() {
        return align_query_to_centroid_with_options(
            query,
            centroid,
            min_pct_id,
            comp_bias,
            scoring_mode,
            centroid_entropy_bins,
            scratch,
        );
    }
    let query_len = query.len();
    let centroid_len = centroid.len();
    if query_len == 0 || centroid_len == 0 {
        if min_pct_id > 0 {
            return None;
        }
        return Some(empty_centroid_alignment(query, centroid));
    }

    if comp_bias == CompositionBiasMode::LocalSlidingWindow20 {
        compute_local_composition_bias(query, &mut scratch.comp_bias);
    } else {
        scratch.comp_bias.clear();
    }

    let entropy_bins = match scoring_mode {
        ScoringMode::EntropyWeightedCore => centroid_entropy_bins,
        ScoringMode::StandardBlosum62 => None,
    };

    if min_pct_id > 0 && u16::try_from(query_len.min(centroid_len)).is_ok() {
        let end_stats =
            score_and_stats_pass1_pssm_with_options(query, pssm, centroid, entropy_bins, scratch);
        let pct_id = (usize::from(end_stats.matches) * 100)
            .checked_div(usize::from(end_stats.aligned_cols))
            .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
        if pct_id < min_pct_id {
            return None;
        }
    }

    let mut aln = align_pssm_with_trace_into_scratch_with_options(
        query,
        pssm,
        centroid,
        entropy_bins,
        scratch,
    );
    if let Some(bins) = centroid_entropy_bins {
        aln.core_pct_id = aln.compute_core_pct_id(bins);
    }
    (aln.pct_id >= min_pct_id).then_some(aln)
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
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let res = align_pssm_to_centroid_with_options(
        query,
        pssm,
        &target_aa,
        min_pct_id,
        comp_bias,
        scoring_mode,
        centroid_entropy_bins,
        scratch,
    );
    scratch.target_aa = target_aa;
    res
}

#[inline]
fn score_and_stats_pass1_pssm_with_options(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    centroid: &[Residue],
    entropy_bins: Option<&[EntropyBin]>,
    scratch: &mut AlignerScratch,
) -> DpPathStats {
    let query_len = query.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;

    scratch.h_packed.clear();
    scratch.h_packed.resize(stride, NEG_INF_PACKED);
    scratch.f_packed.clear();
    scratch.f_packed.resize(stride, NEG_INF_PACKED);

    let h_packed = &mut scratch.h_packed[..stride];
    let f_packed = &mut scratch.f_packed[..stride];
    let comp_bias = &scratch.comp_bias;
    let free_query_overhang = query_len > centroid_len;

    h_packed[0] = 0;
    for (c_idx, h_cell) in h_packed.iter_mut().enumerate().skip(1) {
        let c_i32 = i32::try_from(c_idx).unwrap_or(i32::MAX);
        let row0_score = if free_query_overhang {
            GAP_OPEN + (c_i32 - 1) * GAP_EXTEND
        } else {
            c_i32 * GAP_EXTEND
        };
        *h_cell = pack_dp_score_only(row0_score);
    }

    for (q_idx, &q_res) in query.iter().take(query_len).enumerate() {
        let is_last_q = q_idx + 1 == query_len;
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let q_aa = q_res.as_usize();
        let scores_q = pssm.row(q_idx);
        let mut prev_h_diag = h_packed[0];

        if free_query_overhang {
            h_packed[0] = 0;
        } else {
            let q_row_i32 = i32::try_from(q_idx + 1).unwrap_or(i32::MAX);
            h_packed[0] = pack_dp_score_only(q_row_i32 * GAP_EXTEND);
        }
        f_packed[0] = NEG_INF_PACKED;

        let mut e_val = NEG_INF_PACKED;

        for (c_idx, &c_res) in centroid.iter().enumerate() {
            let col = c_idx + 1;
            let is_last_c = col == centroid_len;
            let c_bin = entropy_bins.and_then(|bins| bins.get(c_idx).copied());
            let c_aa = c_res.as_usize();
            let (adj_sub, col_gap_open) =
                entropy_adjusted_sub_and_gap(i32::from(scores_q[c_aa]), q_bias, c_bin);
            let col_gap_open_packed = i64::from(col_gap_open) << 32;
            let (f_open_packed, f_ext_packed) = if is_last_c {
                if free_query_overhang {
                    (0, 0)
                } else {
                    (GAP_EXTEND_PACKED, GAP_EXTEND_PACKED)
                }
            } else {
                (col_gap_open_packed, GAP_EXTEND_PACKED)
            };
            let e_open_packed = if is_last_q && !free_query_overhang {
                GAP_EXTEND_PACKED
            } else {
                col_gap_open_packed
            };
            let sub_and_stats = (i64::from(adj_sub) << 32) | (i64::from(q_aa == c_aa) << 16) | 1;
            let diag = prev_h_diag + sub_and_stats;

            let h_up = h_packed[col];
            prev_h_diag = h_up;

            let f_from_m = h_up + f_open_packed;
            let f_from_f = f_packed[col] + f_ext_packed;
            let f_curr = if ge_packed_score(f_from_f, f_from_m) {
                f_from_f
            } else {
                f_from_m
            };
            f_packed[col] = f_curr;

            let e_from_m = h_packed[col - 1] + e_open_packed;
            let e_from_e = e_val + GAP_EXTEND_PACKED;
            let e_curr = if ge_packed_score(e_from_e, e_from_m) {
                e_from_e
            } else {
                e_from_m
            };
            e_val = e_curr;

            let best_gap = if ge_packed_score(f_curr, e_curr) {
                f_curr
            } else {
                e_curr
            };
            h_packed[col] = if ge_packed_score(diag, best_gap) {
                diag
            } else {
                best_gap
            };
        }
    }

    unpack_dp_stats(h_packed[centroid_len])
}

#[inline]
fn align_pssm_with_trace_into_scratch_with_options(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    centroid: &[Residue],
    entropy_bins: Option<&[EntropyBin]>,
    scratch: &mut AlignerScratch,
) -> CentroidAlignment {
    let query_len = query.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    let trace_len = (query_len + 1) * stride;

    scratch.trace.clear();
    scratch.trace.resize(trace_len, 0u8);
    scratch.h_row.clear();
    scratch.h_row.resize(stride, NEG_INF);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, NEG_INF);

    let trace = &mut scratch.trace[..trace_len];
    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    let comp_bias = &scratch.comp_bias;
    let free_query_overhang = query_len > centroid_len;

    init_trace_first_row(h_row, trace, centroid_len, free_query_overhang);

    for q_idx in 1..=query_len {
        let is_last_q = q_idx == query_len;
        let q_bias = comp_bias.get(q_idx - 1).copied().unwrap_or(0);
        let scores_q = pssm.row(q_idx - 1);
        let mut prev_h_diag = h_row[0];
        h_row[0] = if free_query_overhang {
            0
        } else {
            i32::try_from(q_idx).unwrap_or(i32::MAX) * GAP_EXTEND
        };
        f_row[0] = NEG_INF;
        trace[q_idx * stride] = if q_idx > 1 {
            TRACE_PRED_DELETE_FROM_QUERY | TRACE_EXTEND_F
        } else {
            TRACE_PRED_DELETE_FROM_QUERY
        };

        let mut e_val = NEG_INF;
        let row_trace = &mut trace[q_idx * stride..(q_idx + 1) * stride];
        for c_idx in 1..=centroid_len {
            let c_bin = entropy_bins.and_then(|bins| bins.get(c_idx - 1).copied());
            let c_aa = centroid[c_idx - 1].as_usize();
            let (sub_score, col_gap_open) =
                entropy_adjusted_sub_and_gap(i32::from(scores_q[c_aa]), q_bias, c_bin);
            let ((f_open, f_ext), e_open) = terminal_overhang_gap_params(
                col_gap_open,
                is_last_q,
                c_idx == centroid_len,
                free_query_overhang,
            );

            let f_from_m = h_row[c_idx] + f_open;
            let f_from_f = f_row[c_idx] + f_ext;
            let mut t_byte = TRACE_PRED_MATCH_OR_SUB;
            let f_curr = if f_from_f >= f_from_m {
                t_byte |= TRACE_EXTEND_F;
                f_from_f
            } else {
                f_from_m
            };
            f_row[c_idx] = f_curr;

            let e_from_m = h_row[c_idx - 1] + e_open;
            let e_from_e = e_val + GAP_EXTEND;
            let e_curr = if e_from_e >= e_from_m {
                t_byte |= TRACE_EXTEND_E;
                e_from_e
            } else {
                e_from_m
            };
            e_val = e_curr;

            let diag = prev_h_diag + sub_score;
            prev_h_diag = h_row[c_idx];

            if diag >= e_curr && diag >= f_curr {
                h_row[c_idx] = diag;
            } else if f_curr >= e_curr {
                h_row[c_idx] = f_curr;
                t_byte |= TRACE_PRED_DELETE_FROM_QUERY;
            } else {
                h_row[c_idx] = e_curr;
                t_byte |= TRACE_PRED_INSERT_IN_CENTROID;
            }
            row_trace[c_idx] = t_byte;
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
