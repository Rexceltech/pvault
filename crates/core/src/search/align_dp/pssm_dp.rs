//! Position-Specific Scoring Matrix (`QueryPssmProfile`) Synthesis & Gotoh Affine-Gap Aligner
//! (`pvault_core::search::align_dp::pssm_dp`).

use super::{
    AlignerScratch, CentroidAlignment, NEG_INF, ScoreOnlyRowState, TRACE_EXTEND_F,
    TRACE_PRED_DELETE_FROM_QUERY, TraceRowQuery, TraceRowState,
    align_query_to_centroid_with_options, empty_centroid_alignment, init_score_only_first_row,
    init_score_only_first_row_i16, init_trace_first_row, step_pass1_row_score_only_uniform,
    step_trace_row_uniform_gaps, traceback_affine_dp,
};
use crate::blosum::{BLOSUM62_BG_PROBS, BLOSUM62_SCORES};
use crate::search::stats::{CompositionBiasMode, ScoringMode, compute_local_composition_bias};
use crate::simd::{
    MAX_I16_SCORE_ONLY_DP_LEN, NEG_INF_I16, PrecomputedSimdRowI16, StripedPssmProfileI16,
    score_striped_pssm_i16_simd, score_uniform_i16_matrix_simd,
};
use crate::types::{DeltaOp, EntropyBin, Residue, SequenceDelta};
use std::sync::{LazyLock, OnceLock};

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

/// Per-query-column affine gap open/extension penalties derived from Pass-1 MSA insertion/deletion
/// and match occupancy frequencies (`INV-PSSM-INDEL-2`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct QueryColGapPenalty {
    pub gap_open: i8,
    pub gap_ext: i8,
}

impl QueryColGapPenalty {
    pub const DEFAULT: Self = Self {
        gap_open: -11,
        gap_ext: -1,
    };
}

impl Default for QueryColGapPenalty {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Seed centroid slice, alignment delta, sequence identity, and cluster member count used to
/// synthesize a Henikoff + cluster-size weighted [`QueryPssmProfile`] (`INV-PSSM-HENIKOFF-1`).
#[derive(Copy, Clone, Debug)]
pub struct PssmSeedCentroid<'a> {
    pub residues: &'a [Residue],
    pub query_to_centroid: &'a SequenceDelta,
    pub pct_id_aligned: u8,
    pub member_count: u32,
}

/// Projected per-seed column residue matrix (`u8::MAX` = unaligned/gap) and per-column indel statistics.
struct ProjectedSeedMsa {
    /// Flat `seeds.len() * q_len` residue table (`0..20` or `u8::MAX`).
    aligned_aa: Vec<u8>,
    /// Number of aligned seeds (`Match` or `Substitute`) at each query column.
    match_sub_count: Vec<u16>,
    /// Number of seed `Delete` or adjacent `Insert` events at each query column.
    indel_events: Vec<u16>,
}

impl ProjectedSeedMsa {
    fn from_seeds(q_len: usize, seeds: &[PssmSeedCentroid<'_>]) -> Self {
        let mut aligned_aa = vec![u8::MAX; seeds.len().saturating_mul(q_len)];
        let mut match_sub_count = vec![0u16; q_len];
        let mut indel_events = vec![0u16; q_len];

        for (s_idx, seed) in seeds.iter().enumerate() {
            let row_base = s_idx * q_len;
            let mut q_pos = usize::from(seed.query_to_centroid.start_pos);
            let mut c_pos = 0usize;
            for op in &seed.query_to_centroid.ops {
                match op {
                    DeltaOp::Match { len } => {
                        let n = usize::from(len.get());
                        Self::record_aligned_run(
                            seed.residues,
                            &mut aligned_aa[row_base..row_base + q_len],
                            &mut match_sub_count,
                            q_pos,
                            c_pos,
                            n,
                        );
                        q_pos = q_pos.saturating_add(n);
                        c_pos = c_pos.saturating_add(n);
                    }
                    DeltaOp::Substitute { ranks } => {
                        let n = ranks.len();
                        Self::record_aligned_run(
                            seed.residues,
                            &mut aligned_aa[row_base..row_base + q_len],
                            &mut match_sub_count,
                            q_pos,
                            c_pos,
                            n,
                        );
                        q_pos = q_pos.saturating_add(n);
                        c_pos = c_pos.saturating_add(n);
                    }
                    DeltaOp::Insert { residues } => {
                        if q_len > 0 && !residues.is_empty() {
                            let anchor = q_pos.min(q_len - 1);
                            indel_events[anchor] = indel_events[anchor].saturating_add(1);
                            if q_pos > 0 && q_pos - 1 < q_len {
                                indel_events[q_pos - 1] = indel_events[q_pos - 1].saturating_add(1);
                            }
                        }
                        c_pos = c_pos.saturating_add(residues.len());
                    }
                    DeltaOp::Delete { len } => {
                        let n = usize::from(len.get());
                        for offset in 0..n {
                            let qi = q_pos.saturating_add(offset);
                            if let Some(slot) = indel_events.get_mut(qi) {
                                *slot = slot.saturating_add(1);
                            }
                        }
                        q_pos = q_pos.saturating_add(n);
                    }
                }
            }
        }

        Self {
            aligned_aa,
            match_sub_count,
            indel_events,
        }
    }

    #[inline]
    fn record_aligned_run(
        centroid: &[Residue],
        seed_row: &mut [u8],
        match_sub_count: &mut [u16],
        q_pos: usize,
        c_pos: usize,
        n: usize,
    ) {
        let q_len = seed_row.len();
        for offset in 0..n {
            let qi = q_pos.saturating_add(offset);
            let ci = c_pos.saturating_add(offset);
            if qi < q_len
                && let Some(&c_res) = centroid.get(ci)
            {
                seed_row[qi] = c_res.as_u8();
                match_sub_count[qi] = match_sub_count[qi].saturating_add(1);
            }
        }
    }

    /// Computes normalized Henikoff & Henikoff (1994) position-based sequence weights scaled by
    /// `1 + 0.25 * ilog2(member_count)` (`INV-PSSM-HENIKOFF-1`) alongside per-seed mean canonical
    /// column diversity $\bar{R}_s$ (Altschul et al. 1997 / Schäffer et al. 2001) in $O(L \cdot S)$
    /// (`INV-PSSM-NEFF-LINEAR-2`).
    ///
    /// Index `0` of `weights` is the query sequence; indices `1..=seeds.len()` correspond to `seeds`.
    /// `seed_mean_diversity` has length `seeds.len()`.
    #[expect(
        clippy::cast_precision_loss,
        reason = "Sequence and column counts are <= 4096 and fit exactly in f32 mantissa"
    )]
    fn compute_sequence_weights_and_diversity(
        &self,
        query: &[Residue],
        seeds: &[PssmSeedCentroid<'_>],
    ) -> (Vec<f32>, Vec<f32>) {
        let q_len = query.len();
        let n_seqs = seeds.len() + 1;
        let mut henikoff_accum = vec![0.0f32; n_seqs];
        let mut aligned_cols = vec![0u32; n_seqs];
        let mut col_canon_diversity = vec![0u8; q_len];

        for (qi, &q_res) in query.iter().enumerate() {
            let mut c_col = [0u16; Residue::COUNT];
            let q_aa = q_res.as_usize();
            c_col[q_aa] = 1;
            let mut canon_mask = if q_aa < 20 { 1u32 << q_aa } else { 0u32 };
            for s_idx in 0..seeds.len() {
                let aa = self.aligned_aa[s_idx * q_len + qi];
                let aa_u = aa as usize;
                if aa_u < Residue::COUNT {
                    c_col[aa_u] = c_col[aa_u].saturating_add(1);
                    if aa_u < 20 {
                        canon_mask |= 1u32 << aa_u;
                    }
                }
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "canon_mask has at most 20 bits set, so count_ones() <= 20 fits in u8"
            )]
            {
                col_canon_diversity[qi] = canon_mask.count_ones() as u8;
            }
            let r_col: u16 = c_col.iter().map(|&c| u16::from(c > 0)).sum();
            if r_col == 0 {
                continue;
            }
            let r_f32 = f32::from(r_col);
            henikoff_accum[0] += 1.0 / (r_f32 * f32::from(c_col[q_aa]));
            aligned_cols[0] += 1;

            for s_idx in 0..seeds.len() {
                let aa = self.aligned_aa[s_idx * q_len + qi];
                if (aa as usize) < Residue::COUNT {
                    let count_aa = c_col[aa as usize];
                    henikoff_accum[s_idx + 1] += 1.0 / (r_f32 * f32::from(count_aa));
                    aligned_cols[s_idx + 1] += 1;
                }
            }
        }

        let mut weights = vec![1.0f32; n_seqs];
        let mut weight_sum = 0.0f32;
        for (s, w_slot) in weights.iter_mut().enumerate() {
            let cols = aligned_cols[s].max(1) as f32;
            let base_henikoff = (henikoff_accum[s] / cols).max(1e-4);
            let cluster_mult = if s == 0 {
                1.25
            } else {
                let mc = seeds[s - 1].member_count.max(1);
                let id_bonus = if seeds[s - 1].pct_id_aligned >= 50 {
                    0.25
                } else {
                    0.0
                };
                1.0 + (mc.ilog2() as f32) * 0.25 + id_bonus
            };
            let w = base_henikoff * cluster_mult;
            *w_slot = w;
            weight_sum += w;
        }

        // Normalize so average weight per sequence is 1.5 (query + seed effective scale).
        let target_sum = (n_seqs as f32) * 1.5;
        if weight_sum > 0.0 {
            let scale = target_sum / weight_sum;
            for w_slot in &mut weights {
                *w_slot *= scale;
            }
        }

        // Per-seed mean canonical column diversity across each seed's aligned canonical columns.
        let mut seed_mean_diversity = vec![1.0f32; seeds.len()];
        for (s_idx, mean_slot) in seed_mean_diversity.iter_mut().enumerate() {
            let row = &self.aligned_aa[s_idx * q_len..(s_idx + 1) * q_len];
            let mut sum_r = 0u32;
            let mut cnt_r = 0u32;
            for (&aa, &r_col) in row.iter().zip(&col_canon_diversity) {
                if aa < 20 && r_col > 0 {
                    sum_r += u32::from(r_col);
                    cnt_r += 1;
                }
            }
            if cnt_r > 0 {
                *mean_slot = (sum_r as f32) / (cnt_r as f32);
            }
        }

        (weights, seed_mean_diversity)
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "Derived gap_open is explicitly clamped to [-14.0, -7.0] before casting to i8"
    )]
    fn derive_col_gap_penalties(&self, q_len: usize, n_seeds: usize) -> Vec<QueryColGapPenalty> {
        if n_seeds == 0 {
            return vec![QueryColGapPenalty::DEFAULT; q_len];
        }
        let n_seeds_f = n_seeds as f32;
        let mut out = Vec::with_capacity(q_len);
        for qi in 0..q_len {
            let occ = f32::from(self.match_sub_count[qi]) / n_seeds_f;
            let indel = f32::from(self.indel_events[qi]) / n_seeds_f;
            let penalty = if indel >= 0.15 {
                let open = (-11.0 + (indel * 16.0).round()).clamp(-11.0, -7.0) as i8;
                QueryColGapPenalty {
                    gap_open: open,
                    gap_ext: -1,
                }
            } else if n_seeds >= 3 && self.indel_events[qi] == 0 && occ >= 0.80 {
                let open = (-11.0 - ((occ - 0.5) * 6.0).round()).clamp(-14.0, -11.0) as i8;
                let ext = if occ >= 0.90 { -2 } else { -1 };
                QueryColGapPenalty {
                    gap_open: open,
                    gap_ext: ext,
                }
            } else {
                QueryColGapPenalty::DEFAULT
            };
            out.push(penalty);
        }
        out
    }
}

/// Contiguous position-specific scoring matrix (PSSM) profile (`L_query * 20` signed `i8` log-odds bytes),
/// per-column indel penalties, and lazily initialized 16-bit column-outer Farrar striped SIMD profiles
/// synthesized from the query and Pass-1 aligned centroid sequences (`INV-SIMD-DP-I16`, `INV-WAVE6-STRIPED-PSSM-DP-3`).
#[derive(Clone, Debug)]
pub struct QueryPssmProfile {
    rows: Vec<[i8; Residue::COUNT]>,
    col_gaps: Vec<QueryColGapPenalty>,
    local_comp_bias: Vec<i8>,
    score_scale_q10: u16,
    striped_unbiased: OnceLock<Option<StripedPssmProfileI16>>,
    striped_local_bias: OnceLock<Option<StripedPssmProfileI16>>,
    simd_rows_unbiased: Vec<PrecomputedSimdRowI16>,
    simd_rows_local_bias: Vec<PrecomputedSimdRowI16>,
}

impl PartialEq for QueryPssmProfile {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.rows == other.rows
            && self.col_gaps == other.col_gaps
            && self.local_comp_bias == other.local_comp_bias
            && self.score_scale_q10 == other.score_scale_q10
    }
}

impl Eq for QueryPssmProfile {}

#[expect(
    clippy::cast_precision_loss,
    reason = "rows.len() <= 65535 fits in f64 without precision loss"
)]
fn solve_ungapped_karlin_lambda(rows: &[[i8; Residue::COUNT]]) -> f64 {
    if rows.is_empty() {
        return 0.3466;
    }
    let mut pos_check = 0.0f64;
    let mut mean_score = 0.0f64;
    // Stack-only score-weight histogram over all 256 possible `i8` scores (`INV-PERF-KARLIN-2`).
    let mut hist = [0.0f64; 256];
    let mut min_bucket = 255usize;
    let mut max_bucket = 0usize;
    for r in rows {
        for a in 0..20 {
            let p = f64::from(BLOSUM62_BG_PROBS[a]);
            let s_i8 = r[a];
            let s = f64::from(s_i8);
            mean_score += p * s;
            if s > 0.0 {
                pos_check += p * s;
            }
            let bucket = usize::from(s_i8.wrapping_sub(i8::MIN).cast_unsigned());
            hist[bucket] += p;
            min_bucket = min_bucket.min(bucket);
            max_bucket = max_bucket.max(bucket);
        }
    }
    if pos_check <= 0.0 || mean_score >= -1e-6 {
        return 0.3466;
    }
    let inv_len = 1.0 / (rows.len() as f64);
    let mut lo = 0.05f64;
    let mut hi = 1.50f64;
    for _ in 0..24 {
        let mid = f64::midpoint(lo, hi);
        let mut sum = 0.0f64;
        for (bucket, &weight) in hist
            .iter()
            .enumerate()
            .take(max_bucket + 1)
            .skip(min_bucket)
        {
            if weight == 0.0 {
                continue;
            }
            let s = f64::from(i16::try_from(bucket).unwrap_or(128) - 128);
            sum += weight * (mid * s).exp();
        }
        if sum * inv_len > 1.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    f64::midpoint(lo, hi)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Clamped to [0.25, 1.50] * 1024.0 ([256, 1536]) before casting to u16"
)]
fn compute_pssm_score_scale_q10(query: &[Residue], rows: &[[i8; Residue::COUNT]]) -> u16 {
    if query.is_empty() || rows.len() != query.len() {
        return 1024;
    }
    let is_exact_b62 = query
        .iter()
        .zip(rows.iter())
        .all(|(&q, r)| *r == BLOSUM62_SCORES[q.as_usize()]);
    if is_exact_b62 {
        return 1024;
    }
    let b62_rows: Vec<[i8; Residue::COUNT]> = query
        .iter()
        .map(|&q| BLOSUM62_SCORES[q.as_usize()])
        .collect();
    let lambda_b62 = solve_ungapped_karlin_lambda(&b62_rows);
    let lambda_pssm = solve_ungapped_karlin_lambda(rows);
    if lambda_b62 <= 0.0 || lambda_pssm <= 0.0 {
        return 1024;
    }
    let ratio = (lambda_pssm / lambda_b62).clamp(0.25, 1.50);
    (ratio * 1024.0).round() as u16
}

impl QueryPssmProfile {
    fn from_rows_and_gaps(
        query: &[Residue],
        rows: Vec<[i8; Residue::COUNT]>,
        col_gaps: Vec<QueryColGapPenalty>,
    ) -> Self {
        let q_len = rows.len();
        let mut local_comp_bias = Vec::with_capacity(q_len);
        compute_local_composition_bias(query, &mut local_comp_bias);
        let score_scale_q10 = compute_pssm_score_scale_q10(query, &rows);

        let mut simd_rows_unbiased = Vec::with_capacity(q_len);
        let mut simd_rows_local_bias = Vec::with_capacity(q_len);
        for (q_idx, scores_q) in rows.iter().enumerate() {
            let col_gap = col_gaps
                .get(q_idx)
                .copied()
                .unwrap_or(QueryColGapPenalty::DEFAULT);
            let gap_open = i16::from(col_gap.gap_open);
            let gap_ext = i16::from(col_gap.gap_ext);
            let local_bias = local_comp_bias.get(q_idx).copied().unwrap_or(0);
            if let Some(r_unbiased) =
                PrecomputedSimdRowI16::try_from_row(scores_q, 0, gap_open, gap_ext)
            {
                simd_rows_unbiased.push(r_unbiased);
            }
            if let Some(r_biased) =
                PrecomputedSimdRowI16::try_from_row(scores_q, local_bias, gap_open, gap_ext)
            {
                simd_rows_local_bias.push(r_biased);
            }
        }

        Self {
            rows,
            col_gaps,
            local_comp_bias,
            score_scale_q10,
            striped_unbiased: OnceLock::new(),
            striped_local_bias: OnceLock::new(),
            simd_rows_unbiased,
            simd_rows_local_bias,
        }
    }

    fn build_striped_profile(&self, comp_bias: &[i8]) -> Option<StripedPssmProfileI16> {
        let gap_pairs: Vec<(i16, i16)> = (0..self.rows.len())
            .map(|q_idx| {
                let col_gap = self.col_gap_penalty(q_idx);
                (i16::from(col_gap.gap_open), i16::from(col_gap.gap_ext))
            })
            .collect();
        StripedPssmProfileI16::try_new(&self.rows, comp_bias, &gap_pairs)
    }

    /// Extracts a contiguous `[start..end)` query-column sub-window of this PSSM profile
    /// for intra-cluster disjoint tandem-repeat probing (`INV-MULTIDOMAIN-QUERY-COVERAGE`).
    #[must_use]
    pub fn slice_subwindow(&self, query_sub: &[Residue], start: usize, end: usize) -> Self {
        let end = end.min(self.rows.len());
        let start = start.min(end);
        if query_sub.len() != end - start {
            return Self::from_query_blosum62_prior(query_sub);
        }
        Self::from_rows_and_gaps(
            query_sub,
            self.rows[start..end].to_vec(),
            self.col_gaps[start..end].to_vec(),
        )
    }

    /// Rescales a PSSM alignment score back to standard BLOSUM62 half-bit units using the
    /// profile's ungapped Karlin-Altschul $\lambda_{\text{PSSM}} / \lambda_{\text{B62}}$ ratio (`1D-12`).
    #[inline]
    #[must_use]
    pub fn rescale_score_to_half_bits(&self, raw_score: i32) -> i32 {
        if raw_score <= 0 {
            return 0;
        }
        if self.score_scale_q10 == 1024 {
            raw_score
        } else {
            let num = i64::from(raw_score) * i64::from(self.score_scale_q10) + 512;
            i32::try_from((num >> 10).max(1)).unwrap_or(raw_score)
        }
    }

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

    /// Returns the position-specific gap open/extension penalty for query column `q_idx`
    /// (`INV-PSSM-INDEL-2`).
    #[inline]
    #[must_use]
    pub fn col_gap_penalty(&self, q_idx: usize) -> QueryColGapPenalty {
        self.col_gaps
            .get(q_idx)
            .copied()
            .unwrap_or(QueryColGapPenalty::DEFAULT)
    }

    /// Returns the precomputed `LocalSlidingWindow20` composition bias vector for the query.
    #[inline]
    #[must_use]
    pub fn local_comp_bias(&self) -> &[i8] {
        &self.local_comp_bias
    }

    /// Evaluates a projected `.a3m` row over its aligned query core `[first_q_col ..= last_q_col]`
    /// under the exact `QueryPssmProfile` + `LocalSlidingWindow20` + position-specific
    /// [`Self::col_gap_penalty`] Gotoh objective (`INV-COLABFOLD-EXPANDALN-1`).
    ///
    /// - Terminal query `'-'` overhangs (`q < first_q_col`, `q > last_q_col`) and terminal
    ///   lowercase target overhangs carry `0` penalty so multi-domain homologs with non-homologous
    ///   flanking domains are never penalized at corners.
    /// - Aligned uppercase residues at query column `q` add `PSSM[q, aa] + bias_Q[q]`.
    /// - Internal query deletion runs `[q_s ..= q_e]` (`first_q_col < q_s <= q_e < last_q_col`)
    ///   add `g_open(q_s) + sum_{q = q_s..=q_e} g_ext(q)`.
    /// - Internal lowercase insertion runs of length `k >= 1` (whether immediately following an
    ///   uppercase match or a `'-'` deletion run) index `col_gap_penalty` at the immediately
    ///   preceding emitted query column `q_prev = emitted_q_cols - 1`
    ///   (`first_q_col <= q_prev < last_q_col`), adding `g_open(q_prev) + k * g_ext(q_prev)`.
    #[must_use]
    pub fn score_a3m_row_gotoh(&self, a3m_row: &[u8]) -> i32 {
        let q_len = self.len();
        if q_len == 0 || a3m_row.is_empty() {
            return 0;
        }
        let Some((first_q, last_q)) = find_aligned_query_col_bounds(a3m_row, q_len) else {
            return 0;
        };

        let mut total_score = 0i32;
        let mut emitted_q_cols = 0usize;
        let mut in_del_run = false;
        let mut idx = 0usize;
        while idx < a3m_row.len() {
            let b = a3m_row[idx];
            if b.is_ascii_uppercase() {
                let q = emitted_q_cols;
                emitted_q_cols += 1;
                in_del_run = false;
                if q < q_len
                    && let Some(res) = Residue::from_ascii(b)
                {
                    let sub = i32::from(self.rows[q][res.as_usize()]);
                    let bias = i32::from(self.local_comp_bias.get(q).copied().unwrap_or(0));
                    total_score = total_score.saturating_add(sub + bias);
                }
                idx += 1;
            } else if b == b'-' {
                let q = emitted_q_cols;
                emitted_q_cols += 1;
                if q > first_q && q < last_q {
                    let gap = self.col_gap_penalty(q);
                    if !in_del_run {
                        total_score = total_score.saturating_add(i32::from(gap.gap_open));
                        in_del_run = true;
                    }
                    total_score = total_score.saturating_add(i32::from(gap.gap_ext));
                } else {
                    in_del_run = false;
                }
                idx += 1;
            } else if b.is_ascii_lowercase() {
                let run_start = idx;
                while idx < a3m_row.len() && a3m_row[idx].is_ascii_lowercase() {
                    idx += 1;
                }
                if emitted_q_cols > first_q && emitted_q_cols <= last_q {
                    let q_prev = emitted_q_cols - 1;
                    let gap = self.col_gap_penalty(q_prev);
                    let k = i32::try_from(idx - run_start).unwrap_or(i32::MAX);
                    total_score = total_score
                        .saturating_add(i32::from(gap.gap_open))
                        .saturating_add(k.saturating_mul(i32::from(gap.gap_ext)));
                    in_del_run = false;
                }
            } else {
                idx += 1;
            }
        }

        total_score.max(0)
    }

    /// Returns the lazily initialized unbiased column-outer vertical Farrar striped 16-bit SIMD profile
    /// (`INV-WAVE6-STRIPED-PSSM-DP-3`).
    #[inline]
    #[must_use]
    pub fn striped_unbiased(&self) -> Option<&StripedPssmProfileI16> {
        self.striped_unbiased
            .get_or_init(|| self.build_striped_profile(&[]))
            .as_ref()
    }

    /// Returns the lazily initialized `LocalSlidingWindow20`-biased column-outer vertical Farrar striped
    /// 16-bit SIMD profile (`INV-WAVE6-STRIPED-PSSM-DP-3`).
    #[inline]
    #[must_use]
    pub fn striped_local_bias(&self) -> Option<&StripedPssmProfileI16> {
        self.striped_local_bias
            .get_or_init(|| self.build_striped_profile(&self.local_comp_bias))
            .as_ref()
    }

    /// Returns the precomputed unbiased 16-bit SIMD row descriptors (`INV-SIMD-DP-I16`).
    #[inline]
    #[must_use]
    pub fn simd_rows_unbiased(&self) -> &[PrecomputedSimdRowI16] {
        &self.simd_rows_unbiased
    }

    /// Returns the precomputed `LocalSlidingWindow20`-biased 16-bit SIMD row descriptors (`INV-SIMD-DP-I16`).
    #[inline]
    #[must_use]
    pub fn simd_rows_local_bias(&self) -> &[PrecomputedSimdRowI16] {
        &self.simd_rows_local_bias
    }

    /// Synthesizes a single PSSM column row from weighted amino acid observations `col_weights`
    /// and effective observation count `eff_obs` using PSI-BLAST probability-space pseudocount
    /// blending (Altschul et al. 1997, Eq. 2).
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Blended log-odds score is explicitly clamped to [-12.0, 15.0] before casting to i8"
    )]
    pub fn column_from_weighted_counts(
        q_res: Residue,
        col_weights: &[f32; Residue::COUNT],
        eff_obs: f32,
    ) -> [i8; Residue::COUNT] {
        const BETA_PSEUDOCOUNT: f32 = 10.0;
        let total_weight: f32 = col_weights[..20].iter().copied().sum();
        if total_weight <= 0.0 || eff_obs <= 0.0 {
            return BLOSUM62_SCORES[q_res.as_usize()];
        }
        let alpha = (eff_obs - 1.0).max(0.0);
        let inv_alpha_beta = 1.0 / (alpha + BETA_PSEUDOCOUNT);

        let mut f_obs = [0.0f32; 20];
        for (b, slot) in f_obs.iter_mut().enumerate() {
            *slot = col_weights[b] / total_weight;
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

    /// Synthesizes a single PSSM column row from observed column amino acid counts using
    /// PSI-BLAST probability-space pseudocount blending (Altschul et al. 1997, Eq. 2):
    /// `g_{c,a} = sum_b f_{c,b} * q(a | b)`, `Q_{c,a} = (alpha * f_{c,a} + beta * g_{c,a}) / (alpha + beta)`,
    /// and half-bit log-odds `round(2 * log2(Q_{c,a} / p_a))` clamped to `[-12, 15]`.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "u32 sum of 20 u16 counts is <= 1,310,700 and fits exactly in 24-bit f32 mantissa"
    )]
    pub fn column_from_counts(
        q_res: Residue,
        col_counts: &[u16; Residue::COUNT],
    ) -> [i8; Residue::COUNT] {
        let total_obs: u32 = col_counts[..20].iter().map(|&c| u32::from(c)).sum();
        if total_obs == 0 {
            return BLOSUM62_SCORES[q_res.as_usize()];
        }
        let mut weights = [0.0f32; Residue::COUNT];
        for (b, slot) in weights.iter_mut().enumerate() {
            *slot = f32::from(col_counts[b]);
        }
        Self::column_from_weighted_counts(q_res, &weights, total_obs as f32)
    }

    /// Synthesizes a 0-seed BLOSUM62 prior `QueryPssmProfile` directly from `query` alone for
    /// cold-start Pass-0.5 syncmer neighbor expansion (`INV-SYNCMER-PRIOR-3`).
    #[must_use]
    pub fn from_query_blosum62_prior(query: &[Residue]) -> Self {
        let q_len = query.len();
        let mut rows = Vec::with_capacity(q_len);
        for &q_res in query {
            rows.push(BLOSUM62_SCORES[q_res.as_usize()]);
        }
        Self::from_rows_and_gaps(query, rows, vec![QueryColGapPenalty::DEFAULT; q_len])
    }

    /// Synthesizes a `QueryPssmProfile` from `query` and Pass-1 seed centroids using
    /// Henikoff & Henikoff (1994) position-based sequence weights, `log2(member_count)` cluster
    /// size scaling (`INV-PSSM-HENIKOFF-1`), and per-column indel penalties (`INV-PSSM-INDEL-2`).
    #[must_use]
    pub fn from_seed_centroids(query: &[Residue], seeds: &[PssmSeedCentroid<'_>]) -> Self {
        let q_len = query.len();
        if q_len == 0 || seeds.is_empty() {
            return Self::from_query_blosum62_prior(query);
        }

        let msa = ProjectedSeedMsa::from_seeds(q_len, seeds);
        let (seq_weights, seed_mean_diversity) =
            msa.compute_sequence_weights_and_diversity(query, seeds);
        let col_gaps = msa.derive_col_gap_penalties(q_len, seeds.len());

        let mut rows = Vec::with_capacity(q_len);
        for (qi, &q_res) in query.iter().enumerate() {
            if msa.match_sub_count[qi] == 0 {
                rows.push(BLOSUM62_SCORES[q_res.as_usize()]);
                continue;
            }
            let mut col_weights = [0.0f32; Residue::COUNT];
            col_weights[q_res.as_usize()] += seq_weights[0];
            let mut div_weight_sum = 0.0f32;
            let mut div_weighted_r = 0.0f32;
            for s_idx in 0..seeds.len() {
                let aa = msa.aligned_aa[s_idx * q_len + qi];
                if (aa as usize) < Residue::COUNT {
                    let w = seq_weights[s_idx + 1];
                    col_weights[aa as usize] += w;
                    div_weighted_r += w * seed_mean_diversity[s_idx];
                    div_weight_sum += w;
                }
            }
            // Altschul et al. (1997) / Schäffer et al. (2001) PSI-BLAST independent-observation
            // count N_c (alpha = N_c - 1) computed from Henikoff-weighted participating-seed mean
            // distinct residue types per column (prevents redundant clones from swamping beta = 10).
            let eff_obs = if div_weight_sum > 0.0 {
                (div_weighted_r / div_weight_sum).max(1.0)
            } else {
                1.0
            };
            rows.push(Self::column_from_weighted_counts(
                q_res,
                &col_weights,
                eff_obs,
            ));
        }

        Self::from_rows_and_gaps(query, rows, col_gaps)
    }

    /// Synthesizes a `QueryPssmProfile` directly from `query` and the top aligned Pass-1 centroids
    /// (`(centroid_residues, query_to_centroid_delta, pct_id)`) without touching Section 5 `.pvpack`.
    #[must_use]
    pub fn from_pass1_centroids(
        query: &[Residue],
        pass1_centroids: &[(&[Residue], &SequenceDelta, u8)],
    ) -> Self {
        let seeds: Vec<PssmSeedCentroid<'_>> = pass1_centroids
            .iter()
            .map(
                |&(residues, query_to_centroid, pct_id_aligned)| PssmSeedCentroid {
                    residues,
                    query_to_centroid,
                    pct_id_aligned,
                    member_count: 1,
                },
            )
            .collect();
        Self::from_seed_centroids(query, &seeds)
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

    let resolved_bias: Option<&[i8]> = match precomputed_comp_bias {
        Some(bias) => Some(bias),
        None => match opts.comp_bias {
            CompositionBiasMode::LocalSlidingWindow20 => Some(pssm.local_comp_bias()),
            CompositionBiasMode::Disabled => Some(&[]),
        },
    };

    let ScoringMode::StandardBlosum62 = opts.scoring_mode;

    let effective_min_score = if opts.min_pct_id > 0 {
        min_score.max(1)
    } else {
        min_score
    };
    if effective_min_score > i32::MIN {
        let end_score =
            score_pass1_pssm_with_options(query, pssm, centroid, resolved_bias, scratch);
        if end_score < effective_min_score {
            return None;
        }
    }

    let mut aln = align_pssm_with_trace_into_scratch_with_options(
        query,
        pssm,
        centroid,
        resolved_bias,
        scratch,
    );
    if let Some(bins) = opts.centroid_entropy_bins {
        aln.core_pct_id = aln.compute_core_pct_id(query, bins);
    }
    (aln.pct_id >= opts.min_pct_id && aln.score >= effective_min_score).then_some(aln)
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
) -> Option<i32> {
    let query_len = query.len();
    let centroid_len = centroid.len();
    let stride = centroid_len + 1;
    let padded_stride = stride + 16;

    scratch.h_row_i16.clear();
    scratch.h_row_i16.resize(padded_stride, NEG_INF_I16);
    scratch.f_row_i16.clear();
    scratch.f_row_i16.resize(padded_stride, NEG_INF_I16);

    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);

    if comp_bias.is_empty() {
        if pssm.simd_rows_unbiased().len() == query_len {
            let h_row = &mut scratch.h_row_i16[..padded_stride];
            let f_row = &mut scratch.f_row_i16[..padded_stride];
            init_score_only_first_row_i16(&mut h_row[..stride], centroid_len);
            return Some(score_uniform_i16_matrix_simd(
                pssm.simd_rows_unbiased(),
                centroid,
                h_row,
                f_row,
            ));
        }
        if let Some(striped) = pssm.striped_unbiased()
            && striped.query_len() == query_len
        {
            return Some(score_striped_pssm_i16_simd(striped, centroid));
        }
    }
    if core::ptr::eq(comp_bias.as_ptr(), pssm.local_comp_bias().as_ptr())
        || comp_bias == pssm.local_comp_bias()
    {
        if pssm.simd_rows_local_bias().len() == query_len {
            let h_row = &mut scratch.h_row_i16[..padded_stride];
            let f_row = &mut scratch.f_row_i16[..padded_stride];
            init_score_only_first_row_i16(&mut h_row[..stride], centroid_len);
            return Some(score_uniform_i16_matrix_simd(
                pssm.simd_rows_local_bias(),
                centroid,
                h_row,
                f_row,
            ));
        }
        if let Some(striped) = pssm.striped_local_bias()
            && striped.query_len() == query_len
        {
            return Some(score_striped_pssm_i16_simd(striped, centroid));
        }
    }

    scratch.simd_rows_i16.clear();
    scratch.simd_rows_i16.reserve(query_len);
    for q_idx in 0..query_len {
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let col_gap = pssm.col_gap_penalty(q_idx);
        let row = PrecomputedSimdRowI16::try_from_row(
            pssm.row(q_idx),
            q_bias,
            i16::from(col_gap.gap_open),
            i16::from(col_gap.gap_ext),
        )?;
        scratch.simd_rows_i16.push(row);
    }
    let h_row = &mut scratch.h_row_i16[..padded_stride];
    let f_row = &mut scratch.f_row_i16[..padded_stride];
    init_score_only_first_row_i16(&mut h_row[..stride], centroid_len);
    Some(score_uniform_i16_matrix_simd(
        &scratch.simd_rows_i16[..query_len],
        centroid,
        h_row,
        f_row,
    ))
}

#[inline]
fn score_pass1_pssm_with_options(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    scratch: &mut AlignerScratch,
) -> i32 {
    let query_len = query.len();
    let centroid_len = centroid.len();
    if query_len.max(centroid_len) <= MAX_I16_SCORE_ONLY_DP_LEN
        && let Some(score) =
            score_pass1_pssm_uniform_i16(query, pssm, centroid, precomputed_comp_bias, scratch)
    {
        return score;
    }
    let stride = centroid_len + 1;

    scratch.h_row.clear();
    scratch.h_row.resize(stride, NEG_INF);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, NEG_INF);

    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);
    init_score_only_first_row(h_row, centroid_len);

    for q_idx in 0..query_len {
        let is_last_q = q_idx + 1 == query_len;
        let q_bias = comp_bias.get(q_idx).copied().unwrap_or(0);
        let scores_q = pssm.row(q_idx);
        let col_gap = pssm.col_gap_penalty(q_idx);
        let prev_h_diag = h_row[0];

        h_row[0] = if is_last_q { NEG_INF } else { 0 };
        f_row[0] = NEG_INF;

        let row_q = TraceRowQuery {
            scores_q,
            q_bias,
            q_gap_open: i32::from(col_gap.gap_open),
            q_gap_ext: i32::from(col_gap.gap_ext),
            is_last_q,
        };
        let row_state = ScoreOnlyRowState {
            prev_h_diag,
            h_row,
            f_row,
        };
        step_pass1_row_score_only_uniform(centroid, row_q, row_state);
    }

    h_row[centroid_len].max(0)
}

#[inline]
fn align_pssm_with_trace_into_scratch_with_options(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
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

    init_trace_first_row(h_row, trace, centroid_len);

    for q_idx in 1..=query_len {
        let is_last_q = q_idx == query_len;
        let q_bias = comp_bias.get(q_idx - 1).copied().unwrap_or(0);
        let scores_q = pssm.row(q_idx - 1);
        let col_gap = pssm.col_gap_penalty(q_idx - 1);
        let prev_h_diag = h_row[0];
        h_row[0] = if is_last_q { NEG_INF } else { 0 };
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
            q_gap_open: i32::from(col_gap.gap_open),
            q_gap_ext: i32::from(col_gap.gap_ext),
            is_last_q,
        };
        let row_state = TraceRowState {
            prev_h_diag,
            h_row,
            f_row,
            row_trace,
        };
        step_trace_row_uniform_gaps(centroid, row_q, row_state);
    }

    let score = h_row[centroid_len].max(0);
    let cols = traceback_affine_dp(query, centroid, trace, stride);
    super::finalize_centroid_alignment_from_cols(score, query, centroid, cols, None)
}

#[inline]
fn find_aligned_query_col_bounds(a3m_row: &[u8], q_len: usize) -> Option<(usize, usize)> {
    let mut first_q = None;
    let mut last_q = 0usize;
    let mut q_col = 0usize;
    for &b in a3m_row {
        if b.is_ascii_uppercase() {
            if q_col < q_len {
                if first_q.is_none() {
                    first_q = Some(q_col);
                }
                last_q = q_col;
            }
            q_col += 1;
        } else if b == b'-' {
            q_col += 1;
        }
    }
    first_q.map(|fq| (fq, last_q))
}

#[cfg(test)]
mod tests {
    use super::{
        AlignerScratch, BLOSUM62_CONDITIONAL_PROB, CompositionBiasMode, PssmAlignmentOptions,
        PssmSeedCentroid, QueryColGapPenalty, QueryPssmProfile, ScoringMode,
        align_pssm_to_centroid_with_score_floor, score_pass1_pssm_with_options,
    };
    use crate::blosum::BLOSUM62_SCORES;
    use crate::search::align_dp::align_query_to_centroid;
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

    #[test]
    fn henikoff_and_cluster_size_weighting_prevents_redundant_clone_domination() {
        let query = [
            Residue::M,
            Residue::K,
            Residue::V,
            Residue::L,
            Residue::I,
            Residue::F,
            Residue::A,
            Residue::G,
        ];
        // Redundant seed group: 8 near-identical sequences with V at col 2 (member_count = 1).
        let mut clone_seq = query;
        clone_seq[2] = Residue::V;
        let clone_aln = align_query_to_centroid(&query, &clone_seq);

        // Diverse deep cluster seed: 1 sequence with W at col 2 and different context, member_count = 256.
        let diverse_seq = [
            Residue::M,
            Residue::R,
            Residue::W,
            Residue::I,
            Residue::V,
            Residue::Y,
            Residue::S,
            Residue::G,
        ];
        let diverse_aln = align_query_to_centroid(&query, &diverse_seq);

        let mut seeds = Vec::new();
        for _ in 0..8 {
            seeds.push(PssmSeedCentroid {
                residues: &clone_seq,
                query_to_centroid: &clone_aln.query_to_centroid,
                pct_id_aligned: clone_aln.pct_id_aligned,
                member_count: 1,
            });
        }
        seeds.push(PssmSeedCentroid {
            residues: &diverse_seq,
            query_to_centroid: &diverse_aln.query_to_centroid,
            pct_id_aligned: diverse_aln.pct_id_aligned,
            member_count: 256,
        });

        let pssm = QueryPssmProfile::from_seed_centroids(&query, &seeds);
        let prior = QueryPssmProfile::from_query_blosum62_prior(&query);
        // At column 2 (query = V, diverse deep cluster = W), Henikoff + log2(256) weighting lifts W's log-odds
        // significantly above the raw BLOSUM62(V, W) = -3 penalty despite 8 redundant V clones.
        assert!(
            pssm.row(2)[Residue::W.as_usize()] > prior.row(2)[Residue::W.as_usize()],
            "Henikoff + cluster-size weighted PSSM must lift W at col 2 ({} vs prior {})",
            pssm.row(2)[Residue::W.as_usize()],
            prior.row(2)[Residue::W.as_usize()]
        );
    }

    #[test]
    fn position_specific_gap_penalties_stiffen_conserved_cores_and_soften_indel_loops() {
        let query = [
            Residue::M,
            Residue::K,
            Residue::V,
            Residue::L,
            Residue::G,
            Residue::P,
            Residue::I,
            Residue::F,
            Residue::A,
            Residue::W,
        ];
        // 4 homologs that match cols 0..4 and 6..10 without gaps, but delete cols 4..6 (G, P loop).
        let loop_del_seq = [
            Residue::M,
            Residue::K,
            Residue::V,
            Residue::L,
            Residue::I,
            Residue::F,
            Residue::A,
            Residue::W,
        ];
        let loop_aln = align_query_to_centroid(&query, &loop_del_seq);
        let seeds: Vec<PssmSeedCentroid<'_>> = (0..4)
            .map(|_| PssmSeedCentroid {
                residues: &loop_del_seq,
                query_to_centroid: &loop_aln.query_to_centroid,
                pct_id_aligned: loop_aln.pct_id_aligned,
                member_count: 8,
            })
            .collect();

        let pssm = QueryPssmProfile::from_seed_centroids(&query, &seeds);
        let core_gap = pssm.col_gap_penalty(1);
        let loop_gap = pssm.col_gap_penalty(4);

        assert!(
            core_gap.gap_open < QueryColGapPenalty::DEFAULT.gap_open,
            "Conserved gap-free core column must have steeper gap_open ({}) than default ({})",
            core_gap.gap_open,
            QueryColGapPenalty::DEFAULT.gap_open
        );
        assert!(
            loop_gap.gap_open > QueryColGapPenalty::DEFAULT.gap_open,
            "Indel-rich loop column must have softer gap_open ({}) than default ({})",
            loop_gap.gap_open,
            QueryColGapPenalty::DEFAULT.gap_open
        );

        // Verify Pass-1 score-only DP and Pass-2 full-traceback DP agree bit-for-bit under position-specific gaps.
        let mut scratch = AlignerScratch::new();
        let pass1_score =
            score_pass1_pssm_with_options(&query, &pssm, &loop_del_seq, None, &mut scratch);
        let aln = align_pssm_to_centroid_with_score_floor(
            &query,
            &pssm,
            &loop_del_seq,
            PssmAlignmentOptions {
                min_pct_id: 0,
                comp_bias: CompositionBiasMode::Disabled,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: None,
            },
            i32::MIN,
            None,
            &mut scratch,
        )
        .expect("alignment should succeed");
        assert_eq!(pass1_score, aln.score);
    }

    #[test]
    fn lazy_striped_pssm_remains_uninitialized_on_simd_rows_fast_path() {
        let query = [
            Residue::M,
            Residue::K,
            Residue::V,
            Residue::L,
            Residue::G,
            Residue::P,
            Residue::I,
            Residue::F,
            Residue::A,
            Residue::W,
            Residue::Y,
            Residue::D,
        ];
        let target = [
            Residue::M,
            Residue::K,
            Residue::I,
            Residue::L,
            Residue::G,
            Residue::I,
            Residue::F,
            Residue::A,
            Residue::W,
            Residue::Y,
            Residue::E,
        ];

        let pssm = QueryPssmProfile::from_query_blosum62_prior(&query);
        let sub = pssm.slice_subwindow(&query[..8], 0, 8);
        assert!(pssm.striped_unbiased.get().is_none());
        assert!(pssm.striped_local_bias.get().is_none());
        assert!(sub.striped_unbiased.get().is_none());
        assert!(sub.striped_local_bias.get().is_none());

        let mut scratch = AlignerScratch::new();
        let pass1_unbiased =
            score_pass1_pssm_with_options(&query, &pssm, &target, Some(&[]), &mut scratch);
        let pass1_biased = score_pass1_pssm_with_options(
            &query,
            &pssm,
            &target,
            Some(pssm.local_comp_bias()),
            &mut scratch,
        );
        // Fast path via simd_rows_* must never initialize OnceLock striped caches.
        assert!(pssm.striped_unbiased.get().is_none());
        assert!(pssm.striped_local_bias.get().is_none());

        let aln_unbiased = align_pssm_to_centroid_with_score_floor(
            &query,
            &pssm,
            &target,
            PssmAlignmentOptions {
                min_pct_id: 0,
                comp_bias: CompositionBiasMode::Disabled,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: None,
            },
            i32::MIN,
            None,
            &mut scratch,
        )
        .expect("unbiased alignment");
        assert_eq!(pass1_unbiased, aln_unbiased.score);

        let aln_biased = align_pssm_to_centroid_with_score_floor(
            &query,
            &pssm,
            &target,
            PssmAlignmentOptions {
                min_pct_id: 0,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: None,
            },
            i32::MIN,
            None,
            &mut scratch,
        )
        .expect("biased alignment");
        assert_eq!(pass1_biased, aln_biased.score);
    }

    #[test]
    fn lazy_striped_pssm_fallback_initializes_on_i8_overflow_and_preserves_eq() {
        // Force i8 overflow in PrecomputedSimdRowI16::try_from_row so simd_rows_local_bias is incomplete
        // and Pass-1 falls back to lazy striped_local_bias() with per-column gap penalties.
        let extreme_query = [Residue::A; 8];
        let mut extreme_rows = vec![[12i8; Residue::COUNT]; extreme_query.len()];
        extreme_rows[0] = [-127i8; Residue::COUNT];
        let extreme_gaps: Vec<QueryColGapPenalty> = (0..extreme_query.len())
            .map(|i| QueryColGapPenalty {
                gap_open: if i % 2 == 0 { -13 } else { -8 },
                gap_ext: if i % 3 == 0 { -2 } else { -1 },
            })
            .collect();
        let extreme_pssm =
            QueryPssmProfile::from_rows_and_gaps(&extreme_query, extreme_rows, extreme_gaps);
        assert!(extreme_pssm.simd_rows_local_bias().len() < extreme_query.len());
        assert!(extreme_pssm.striped_local_bias.get().is_none());

        let mut scratch = AlignerScratch::new();
        let extreme_clone = extreme_pssm.clone();
        let fallback_pass1 = score_pass1_pssm_with_options(
            &extreme_query,
            &extreme_pssm,
            &extreme_query,
            Some(extreme_pssm.local_comp_bias()),
            &mut scratch,
        );
        assert!(extreme_pssm.striped_local_bias.get().is_some());
        assert!(extreme_pssm.striped_unbiased.get().is_none());
        assert_eq!(extreme_pssm, extreme_clone);

        let fallback_aln = align_pssm_to_centroid_with_score_floor(
            &extreme_query,
            &extreme_pssm,
            &extreme_query,
            PssmAlignmentOptions {
                min_pct_id: 0,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: None,
            },
            i32::MIN,
            None,
            &mut scratch,
        )
        .expect("fallback alignment");
        assert_eq!(fallback_pass1, fallback_aln.score);
    }

    #[test]
    fn test_karlin_lambda_histogram_matches_naive_oracle_and_i8_bounds() {
        use super::{BLOSUM62_BG_PROBS, solve_ungapped_karlin_lambda};

        fn naive_karlin_lambda(rows: &[[i8; Residue::COUNT]]) -> f64 {
            if rows.is_empty() {
                return 0.3466;
            }
            let mut pos_check = 0.0f64;
            let mut mean_score = 0.0f64;
            for r in rows {
                for a in 0..20 {
                    let p = f64::from(BLOSUM62_BG_PROBS[a]);
                    let s = f64::from(r[a]);
                    mean_score += p * s;
                    if s > 0.0 {
                        pos_check += p * s;
                    }
                }
            }
            if pos_check <= 0.0 || mean_score >= -1e-6 {
                return 0.3466;
            }
            let inv_len = 1.0 / (rows.len() as f64);
            let mut lo = 0.05f64;
            let mut hi = 1.50f64;
            for _ in 0..24 {
                let mid = f64::midpoint(lo, hi);
                let mut sum = 0.0f64;
                for r in rows {
                    for a in 0..20 {
                        sum += f64::from(BLOSUM62_BG_PROBS[a]) * (mid * f64::from(r[a])).exp();
                    }
                }
                if sum * inv_len > 1.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            f64::midpoint(lo, hi)
        }

        // 1. Standard BLOSUM62 prior profile over 200 columns
        let query: Vec<Residue> = (0..200).map(|i| Residue::ALL[(i * 7 + 3) % 20]).collect();
        let rows: Vec<[i8; Residue::COUNT]> = query
            .iter()
            .map(|&r| BLOSUM62_SCORES[r.as_usize()])
            .collect();
        let lam_hist = solve_ungapped_karlin_lambda(&rows);
        let lam_naive = naive_karlin_lambda(&rows);
        assert!(
            (lam_hist - lam_naive).abs() < 1e-12,
            "histogram lambda {lam_hist} drifted from naive oracle {lam_naive}"
        );

        // 2. Extreme i8::MIN and i8::MAX boundary scores
        let mut extreme_rows = vec![[-10i8; Residue::COUNT]; 32];
        extreme_rows[0][0] = i8::MIN;
        extreme_rows[1][1] = i8::MAX;
        extreme_rows[2][2] = 16;
        let lam_ext_hist = solve_ungapped_karlin_lambda(&extreme_rows);
        let lam_ext_naive = naive_karlin_lambda(&extreme_rows);
        assert!(
            (lam_ext_hist - lam_ext_naive).abs() < 1e-12,
            "extreme i8 histogram lambda {lam_ext_hist} drifted from naive oracle {lam_ext_naive}"
        );

        // 3. Degenerate cases (empty and all-negative)
        assert!((solve_ungapped_karlin_lambda(&[]) - 0.3466).abs() < 1e-12);
        let all_neg = vec![[-4i8; Residue::COUNT]; 8];
        assert!((solve_ungapped_karlin_lambda(&all_neg) - 0.3466).abs() < 1e-12);
    }

    #[test]
    fn test_pssm_residue_x_never_scores_positive_identity_or_core_pct_id() {
        use super::{CompositionBiasMode, EntropyBin, ScoringMode};

        let poly_x = vec![Residue::X; 30];
        let conserved = vec![EntropyBin::Conserved; 30];
        let pssm = QueryPssmProfile::from_query_blosum62_prior(&poly_x);
        let mut scratch = AlignerScratch::new();
        let aln = align_pssm_to_centroid_with_score_floor(
            &poly_x,
            &pssm,
            &poly_x,
            PssmAlignmentOptions {
                min_pct_id: 0,
                comp_bias: CompositionBiasMode::Disabled,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: Some(&conserved),
            },
            i32::MIN,
            None,
            &mut scratch,
        )
        .expect("pssm alignment with min_pct_id=0");
        assert_eq!(aln.score, 0);
        assert_eq!(aln.pct_id, 0);
        assert_eq!(aln.pct_id_aligned, 0);
        assert_eq!(aln.core_pct_id, 0);
        if let Some(ref lca) = aln.alignment {
            assert_eq!(lca.matches_1d, 0);
        }
        let decoded = crate::delta::decode_sequence(&poly_x, &aln.query_to_centroid)
            .expect("lossless delta decode");
        assert_eq!(decoded, poly_x);
    }

    #[test]
    fn altschul_1997_eff_obs_prevents_100_clone_overfitting_vs_20_diverse_homologs() {
        // 20-aa query with conserved catalytic Asp ('D') at column 5.
        let query = [
            Residue::M,
            Residue::K,
            Residue::V,
            Residue::L,
            Residue::I,
            Residue::D,
            Residue::A,
            Residue::G,
            Residue::S,
            Residue::T,
            Residue::F,
            Residue::Y,
            Residue::W,
            Residue::E,
            Residue::Q,
            Residue::N,
            Residue::R,
            Residue::H,
            Residue::P,
            Residue::C,
        ];
        let prior = QueryPssmProfile::from_query_blosum62_prior(&query);

        // 1. 100 identical clones of query -> N_c = 1.0 -> alpha = 0.0 -> collapses to BLOSUM62 prior
        //    (zero overfitting on conserved column 5 or any other column).
        let self_aln = align_query_to_centroid(&query, &query);
        let clone_seeds: Vec<PssmSeedCentroid<'_>> = (0..100)
            .map(|_| PssmSeedCentroid {
                residues: &query,
                query_to_centroid: &self_aln.query_to_centroid,
                pct_id_aligned: 100,
                member_count: 1,
            })
            .collect();
        let pssm_100_clones = QueryPssmProfile::from_seed_centroids(&query, &clone_seeds);
        let d_idx = Residue::D.as_usize();
        let e_idx = Residue::E.as_usize();
        assert!(
            (pssm_100_clones.row(5)[d_idx] - prior.row(5)[d_idx]).abs() <= 1,
            "100 identical clones must collapse to BLOSUM62 prior at col 5: got {} vs prior {}",
            pssm_100_clones.row(5)[d_idx],
            prior.row(5)[d_idx]
        );
        assert!(
            (pssm_100_clones.row(5)[e_idx] - prior.row(5)[e_idx]).abs() <= 1,
            "100 identical clones must not crush conservative D->E prior: got {} vs prior {}",
            pssm_100_clones.row(5)[e_idx],
            prior.row(5)[e_idx]
        );

        // 2. 20 genuinely diverse homologs (100% conserved 'D' at col 5, high diversity across other columns):
        //    mean distinct AAs per column N_c >> 1 -> alpha = N_c - 1 >> 1 -> strong empirical enrichment of 'D'
        //    and stronger penalty against non-D than the 100-clone PSSM.
        let mut diverse_seqs: Vec<Vec<Residue>> = Vec::with_capacity(20);
        let mut diverse_alns = Vec::with_capacity(20);
        for h in 0..20usize {
            let mut s = query.to_vec();
            for (pos, slot) in s.iter_mut().enumerate() {
                if pos != 5 && pos % 2 == 0 {
                    *slot = Residue::ALL[(pos + h) % 20];
                }
            }
            let aln = align_query_to_centroid(&query, &s);
            diverse_seqs.push(s);
            diverse_alns.push(aln);
        }
        let diverse_seeds: Vec<PssmSeedCentroid<'_>> = diverse_seqs
            .iter()
            .zip(&diverse_alns)
            .map(|(s, a)| PssmSeedCentroid {
                residues: s,
                query_to_centroid: &a.query_to_centroid,
                pct_id_aligned: a.pct_id_aligned,
                member_count: 1,
            })
            .collect();
        let pssm_20_diverse = QueryPssmProfile::from_seed_centroids(&query, &diverse_seeds);
        assert!(
            pssm_20_diverse.row(5)[d_idx] > pssm_100_clones.row(5)[d_idx],
            "20 diverse homologs conserving D at col 5 ({}) must score higher than 100 identical clones ({})",
            pssm_20_diverse.row(5)[d_idx],
            pssm_100_clones.row(5)[d_idx]
        );
        assert!(
            pssm_20_diverse.row(5)[e_idx] <= pssm_100_clones.row(5)[e_idx],
            "20 diverse homologs conserving D must penalize D->E ({}) at least as strongly as 100 clones ({})",
            pssm_20_diverse.row(5)[e_idx],
            pssm_100_clones.row(5)[e_idx]
        );
    }
}
