//! Position-Specific Scoring Matrix (`QueryPssmProfile`) Synthesis & Gotoh Affine-Gap Aligner
//! (`pvault_core::search::align_dp::pssm_dp`).

use super::joint_3di_dp::{
    LocalSwPeak, build_joint_local_cigar_alignment, traceback_joint_local_sw,
};
use super::{
    AlignerScratch, CentroidAlignment, GAP_EXTEND_I16, GAP_OPEN_I16, LocalCigarAlignment, NEG_INF,
    ScoreOnlyRowState, TRACE_EXTEND_F, TRACE_PRED_DELETE_FROM_QUERY, TRACE_PRED_STOP,
    TraceRowQuery, TraceRowState, align_query_to_centroid_with_options, empty_centroid_alignment,
    finalize_centroid_alignment_from_cols, init_score_only_first_row,
    init_score_only_first_row_i16, init_trace_first_row, pack_trace_byte,
    step_pass1_row_score_only_uniform, step_trace_row_uniform_gaps, traceback_affine_dp,
    traceback_local_sw_to_cols,
};
use crate::blosum::{
    BLOSUM62_BG_PROBS, BLOSUM62_CONDITIONAL_PROBS, BLOSUM62_SCORES, BLOSUM62_UNGAPPED_LAMBDA,
};
use crate::search::stats::{CompositionBiasMode, ScoringMode};
use crate::simd::{
    MAX_I16_SCORE_ONLY_DP_LEN, NEG_INF_I16, PrecomputedSimdRowI16, StripedLocalSwProfileI32,
    StripedProfileI32, StripedPssmProfileI16, score_striped_i32_simd,
    score_striped_local_sw_i32_simd, score_striped_pssm_i16_simd, score_uniform_i16_matrix_simd,
    score_uniform_i32_matrix_simd, select_max_i32, try_fill_local_sw_1d_trace_simd,
};
use crate::types::{Construct, DeltaOp, EntropyBin, ModelAtom, Residue, SequenceDelta};
use std::sync::OnceLock;

/// Reciprocal of canonical ungapped BLOSUM62 Karlin-Altschul scale (`1.0 / 0.3176`),
/// used by `QueryPssmProfile::column_from_weighted_counts` to invert [`BLOSUM62_CONDITIONAL_PROBS`]
/// cleanly back to integer BLOSUM62 score units (`Altschul et al. 1997`, Eq. 2).
#[expect(
    clippy::cast_possible_truncation,
    reason = "1.0 / BLOSUM62_UNGAPPED_LAMBDA (~3.1486) fits in f32 mantissa with < 1e-7 relative error"
)]
const INV_BLOSUM62_UNGAPPED_LAMBDA_F32: f32 = (1.0 / BLOSUM62_UNGAPPED_LAMBDA) as f32;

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

/// Canonical gap/unaligned sentinel byte inside flat projected PSSM member slabs
/// (`INV-PSSM-MEMBER-ENRICHED-SEED-1`). Bit-identical to `pvault_codec::delta_codec::CENTROID_GAP_BYTE`.
pub const PSSM_PROJECTED_GAP_BYTE: u8 = u8::MAX;

/// Seed centroid slice, alignment delta, sequence identity, and cluster member count used to
/// synthesize a Henikoff + cluster-size weighted [`QueryPssmProfile`] (`INV-PSSM-HENIKOFF-1`).
#[derive(Copy, Clone, Debug)]
pub struct PssmSeedCentroid<'a> {
    pub residues: &'a [Residue],
    pub query_to_centroid: &'a SequenceDelta,
    pub pct_id_aligned: u8,
    pub member_count: u32,
}

/// Per-row weighting and cluster-lineage metadata for a pre-projected `.pvpack` member row
/// supplied to [`QueryPssmProfile::from_seeds_and_projected_members`] (`INV-PSSM-MEMBER-ENRICHED-SEED-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PssmProjectedRowMeta {
    /// Effective cluster weighting count (`1` for individually sampled `.pvpack` members).
    pub weight_member_count: u32,
    /// Aligned sequence identity percentage (`0..=100`) to the query.
    pub pct_id_aligned: u8,
    /// Optional `0`-based index into `seeds` identifying the parent cluster centroid from which
    /// this member was expanded. Used strictly post-deduplication to normalize the parent
    /// centroid's weight to `1` iff at least one distinct member survives (`INV-PSSM-NO-CLUSTER-DOUBLE-COUNT-4`).
    pub parent_seed_idx: Option<u16>,
}

/// Flat contiguous row-major slab of pre-projected `.pvpack` member match columns
/// (`num_rows * query_len` bytes, `0..Residue::COUNT` = aligned residue,
/// [`PSSM_PROJECTED_GAP_BYTE`] = gap/unaligned) (`INV-PSSM-ZERO-HOT-RAM-AND-ZEROCOPY-2`).
#[derive(Copy, Clone, Debug)]
pub struct PssmProjectedMemberSlab<'a> {
    pub aligned_aa: &'a [u8],
    pub row_meta: &'a [PssmProjectedRowMeta],
}

impl PssmProjectedMemberSlab<'_> {
    pub const EMPTY: Self = Self {
        aligned_aa: &[],
        row_meta: &[],
    };

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.row_meta.is_empty() || self.aligned_aa.is_empty()
    }
}

#[derive(Copy, Clone, Debug)]
struct CandidateProjectedRow {
    meta: PssmProjectedRowMeta,
    centroid_seed_idx: Option<usize>,
    input_order: usize,
}

#[inline]
fn dedup_row_rank_key(cand: &CandidateProjectedRow) -> (bool, u32, u8, core::cmp::Reverse<usize>) {
    (
        cand.centroid_seed_idx.is_some(),
        cand.meta.weight_member_count,
        cand.meta.pct_id_aligned,
        core::cmp::Reverse(cand.input_order),
    )
}

#[inline]
fn fnv1a_row_hash(row: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in row {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3u64);
    }
    h
}

/// Projected per-seed column residue matrix (`u8::MAX` = unaligned/gap) and dimensionally
/// homogeneous per-column indel statistics (`INV-PSSM-EXACT-DEDUP-AND-GAP-HOMOGENEITY-5`).
struct ProjectedSeedMsa {
    /// Flat `row_meta.len() * q_len` residue table (`0..Residue::COUNT` or `u8::MAX`).
    aligned_aa: Vec<u8>,
    /// Per-row effective weighting metadata (`len == n_kept_rows`).
    row_meta: Vec<PssmProjectedRowMeta>,
    /// Number of aligned rows (`Match` or `Substitute`) at each query column (`<= n_kept_rows`).
    match_sub_count: Vec<u16>,
    /// Number of deletion events at each query column across all kept rows (`<= n_kept_rows`).
    delete_events: Vec<u16>,
    /// Number of centroid `Insert` anchor events at each query column across kept centroids.
    insert_events: Vec<u16>,
    /// Number of kept centroid rows (denominator for `insert_events`).
    n_kept_centroids: usize,
}

impl ProjectedSeedMsa {
    fn from_seeds(q_len: usize, seeds: &[PssmSeedCentroid<'_>]) -> Self {
        let mut aligned_aa = vec![PSSM_PROJECTED_GAP_BYTE; seeds.len().saturating_mul(q_len)];
        let mut row_meta = Vec::with_capacity(seeds.len());
        let mut match_sub_count = vec![0u16; q_len];
        let mut delete_events = vec![0u16; q_len];
        let mut insert_events = vec![0u16; q_len];

        for (s_idx, seed) in seeds.iter().enumerate() {
            let row_base = s_idx * q_len;
            Self::project_centroid_row(
                seed,
                &mut aligned_aa[row_base..row_base + q_len],
                Some(&mut match_sub_count),
                Some((&mut delete_events, &mut insert_events)),
            );
            row_meta.push(PssmProjectedRowMeta {
                weight_member_count: seed.member_count,
                pct_id_aligned: seed.pct_id_aligned,
                parent_seed_idx: None,
            });
        }

        Self {
            aligned_aa,
            row_meta,
            match_sub_count,
            delete_events,
            insert_events,
            n_kept_centroids: seeds.len(),
        }
    }

    fn from_seeds_and_members(
        q_len: usize,
        seeds: &[PssmSeedCentroid<'_>],
        members: PssmProjectedMemberSlab<'_>,
    ) -> Self {
        let valid_member_rows = members
            .aligned_aa
            .len()
            .checked_div(q_len)
            .unwrap_or(0)
            .min(members.row_meta.len());
        let max_cands = seeds.len().saturating_add(valid_member_rows);
        let mut cand_aa = Vec::with_capacity(max_cands.saturating_mul(q_len));
        let mut cand_meta = Vec::with_capacity(max_cands);

        for (s_idx, seed) in seeds.iter().enumerate() {
            let row_base = cand_aa.len();
            cand_aa.resize(row_base + q_len, PSSM_PROJECTED_GAP_BYTE);
            Self::project_centroid_row(seed, &mut cand_aa[row_base..row_base + q_len], None, None);
            cand_meta.push(CandidateProjectedRow {
                meta: PssmProjectedRowMeta {
                    weight_member_count: seed.member_count,
                    pct_id_aligned: seed.pct_id_aligned,
                    parent_seed_idx: None,
                },
                centroid_seed_idx: Some(s_idx),
                input_order: cand_meta.len(),
            });
        }

        let valid_code_limit = u8::try_from(Residue::COUNT).unwrap_or(26);
        for m_idx in 0..valid_member_rows {
            let src = &members.aligned_aa[m_idx * q_len..(m_idx + 1) * q_len];
            let row_base = cand_aa.len();
            let mut non_gap = 0usize;
            for &b in src {
                if b < valid_code_limit {
                    cand_aa.push(b);
                    non_gap += 1;
                } else {
                    cand_aa.push(PSSM_PROJECTED_GAP_BYTE);
                }
            }
            if non_gap == 0 {
                cand_aa.truncate(row_base);
                continue;
            }
            cand_meta.push(CandidateProjectedRow {
                meta: members.row_meta[m_idx],
                centroid_seed_idx: None,
                input_order: cand_meta.len(),
            });
        }

        let kept_cands = Self::dedup_candidate_rows(q_len, &cand_aa, &cand_meta);
        Self::assemble_kept_rows(q_len, seeds, &cand_aa, &cand_meta, &kept_cands)
    }

    fn dedup_candidate_rows(
        q_len: usize,
        cand_aa: &[u8],
        cand_meta: &[CandidateProjectedRow],
    ) -> Vec<usize> {
        let mut heads: std::collections::HashMap<u64, usize> =
            std::collections::HashMap::with_capacity(cand_meta.len());
        let mut kept_cands: Vec<usize> = Vec::with_capacity(cand_meta.len());
        let mut next_slot: Vec<usize> = Vec::with_capacity(cand_meta.len());

        for (c_idx, cand) in cand_meta.iter().enumerate() {
            let row = &cand_aa[c_idx * q_len..(c_idx + 1) * q_len];
            let h = fnv1a_row_hash(row);
            let mut matched_slot: Option<usize> = None;
            let mut cur = heads.get(&h).copied().unwrap_or(usize::MAX);
            while cur != usize::MAX {
                let ex_idx = kept_cands[cur];
                let ex_row = &cand_aa[ex_idx * q_len..(ex_idx + 1) * q_len];
                if ex_row == row {
                    matched_slot = Some(cur);
                    break;
                }
                cur = next_slot[cur];
            }
            if let Some(slot) = matched_slot {
                let ex_idx = kept_cands[slot];
                if dedup_row_rank_key(cand) > dedup_row_rank_key(&cand_meta[ex_idx]) {
                    kept_cands[slot] = c_idx;
                }
            } else {
                let new_slot = kept_cands.len();
                let prev_head = heads.insert(h, new_slot).unwrap_or(usize::MAX);
                kept_cands.push(c_idx);
                next_slot.push(prev_head);
            }
        }
        kept_cands.sort_unstable();
        kept_cands
    }

    fn assemble_kept_rows(
        q_len: usize,
        seeds: &[PssmSeedCentroid<'_>],
        cand_aa: &[u8],
        cand_meta: &[CandidateProjectedRow],
        kept_cands: &[usize],
    ) -> Self {
        let mut centroid_has_surviving_member = vec![false; seeds.len()];
        for &c_idx in kept_cands {
            let cand = &cand_meta[c_idx];
            if cand.centroid_seed_idx.is_none()
                && let Some(p_idx) = cand.meta.parent_seed_idx
                && let Some(slot) = centroid_has_surviving_member.get_mut(usize::from(p_idx))
            {
                *slot = true;
            }
        }

        let mut aligned_aa = Vec::with_capacity(kept_cands.len().saturating_mul(q_len));
        let mut row_meta = Vec::with_capacity(kept_cands.len());
        let mut match_sub_count = vec![0u16; q_len];
        let mut delete_events = vec![0u16; q_len];
        let mut insert_events = vec![0u16; q_len];
        let mut n_kept_centroids = 0usize;
        let valid_code_limit = u8::try_from(Residue::COUNT).unwrap_or(26);

        for &c_idx in kept_cands {
            let cand = &cand_meta[c_idx];
            let row = &cand_aa[c_idx * q_len..(c_idx + 1) * q_len];
            aligned_aa.extend_from_slice(row);
            for (qi, &b) in row.iter().enumerate() {
                if b < valid_code_limit {
                    match_sub_count[qi] = match_sub_count[qi].saturating_add(1);
                }
            }
            let mut meta = cand.meta;
            if let Some(s_idx) = cand.centroid_seed_idx {
                n_kept_centroids += 1;
                if centroid_has_surviving_member[s_idx] {
                    meta.weight_member_count = 1;
                }
                Self::record_centroid_indels(
                    &seeds[s_idx],
                    q_len,
                    &mut delete_events,
                    &mut insert_events,
                );
            }
            row_meta.push(meta);
        }

        Self {
            aligned_aa,
            row_meta,
            match_sub_count,
            delete_events,
            insert_events,
            n_kept_centroids,
        }
    }

    fn aligned_op_bounds(ops: &[DeltaOp]) -> Option<(usize, usize)> {
        let is_aligned = |op: &DeltaOp| match op {
            DeltaOp::Match { len } => len.get() > 0,
            DeltaOp::Substitute { ranks } => !ranks.is_empty(),
            DeltaOp::Insert { .. } | DeltaOp::Delete { .. } => false,
        };
        let first = ops.iter().position(is_aligned)?;
        let last = ops.iter().rposition(is_aligned)?;
        Some((first, last))
    }

    fn project_centroid_row(
        seed: &PssmSeedCentroid<'_>,
        seed_row: &mut [u8],
        mut match_sub_count: Option<&mut [u16]>,
        mut indels: Option<(&mut [u16], &mut [u16])>,
    ) {
        let q_len = seed_row.len();
        let aligned_bounds = Self::aligned_op_bounds(&seed.query_to_centroid.ops);
        let mut q_pos = usize::from(seed.query_to_centroid.start_pos);
        let mut c_pos = 0usize;
        for (op_idx, op) in seed.query_to_centroid.ops.iter().enumerate() {
            let is_interior =
                aligned_bounds.is_some_and(|(first, last)| op_idx > first && op_idx < last);
            match op {
                DeltaOp::Match { len } => {
                    let n = usize::from(len.get());
                    Self::record_aligned_run(
                        seed.residues,
                        seed_row,
                        match_sub_count.as_deref_mut(),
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
                        seed_row,
                        match_sub_count.as_deref_mut(),
                        q_pos,
                        c_pos,
                        n,
                    );
                    q_pos = q_pos.saturating_add(n);
                    c_pos = c_pos.saturating_add(n);
                }
                DeltaOp::Insert { residues } => {
                    if is_interior
                        && let Some((_, ref mut ins_events)) = indels
                        && q_len > 0
                        && !residues.is_empty()
                    {
                        let anchor = q_pos.min(q_len - 1);
                        ins_events[anchor] = ins_events[anchor].saturating_add(1);
                        if q_pos > 0 && q_pos - 1 < q_len {
                            ins_events[q_pos - 1] = ins_events[q_pos - 1].saturating_add(1);
                        }
                    }
                    c_pos = c_pos.saturating_add(residues.len());
                }
                DeltaOp::Delete { len } => {
                    let n = usize::from(len.get());
                    if is_interior && let Some((ref mut del_events, _)) = indels {
                        for offset in 0..n {
                            let qi = q_pos.saturating_add(offset);
                            if let Some(slot) = del_events.get_mut(qi) {
                                *slot = slot.saturating_add(1);
                            }
                        }
                    }
                    q_pos = q_pos.saturating_add(n);
                }
            }
        }
    }

    fn record_centroid_indels(
        seed: &PssmSeedCentroid<'_>,
        q_len: usize,
        delete_events: &mut [u16],
        insert_events: &mut [u16],
    ) {
        let Some((first_aligned, last_aligned)) =
            Self::aligned_op_bounds(&seed.query_to_centroid.ops)
        else {
            return;
        };
        let mut q_pos = usize::from(seed.query_to_centroid.start_pos);
        for (op_idx, op) in seed.query_to_centroid.ops.iter().enumerate() {
            let is_interior = op_idx > first_aligned && op_idx < last_aligned;
            match op {
                DeltaOp::Match { len } => {
                    q_pos = q_pos.saturating_add(usize::from(len.get()));
                }
                DeltaOp::Substitute { ranks } => {
                    q_pos = q_pos.saturating_add(ranks.len());
                }
                DeltaOp::Insert { residues } => {
                    if is_interior && q_len > 0 && !residues.is_empty() {
                        let anchor = q_pos.min(q_len - 1);
                        insert_events[anchor] = insert_events[anchor].saturating_add(1);
                        if q_pos > 0 && q_pos - 1 < q_len {
                            insert_events[q_pos - 1] = insert_events[q_pos - 1].saturating_add(1);
                        }
                    }
                }
                DeltaOp::Delete { len } => {
                    let n = usize::from(len.get());
                    if is_interior {
                        for offset in 0..n {
                            let qi = q_pos.saturating_add(offset);
                            if let Some(slot) = delete_events.get_mut(qi) {
                                *slot = slot.saturating_add(1);
                            }
                        }
                    }
                    q_pos = q_pos.saturating_add(n);
                }
            }
        }
    }

    #[inline]
    fn record_aligned_run(
        centroid: &[Residue],
        seed_row: &mut [u8],
        mut match_sub_count: Option<&mut [u16]>,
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
                if let Some(ref mut counts) = match_sub_count {
                    counts[qi] = counts[qi].saturating_add(1);
                }
            }
        }
    }

    /// Computes normalized Henikoff & Henikoff (1994) position-based sequence weights scaled by
    /// `1 + 0.25 * ilog2(weight_member_count)` (`INV-PSSM-HENIKOFF-1`) alongside per-row mean
    /// canonical column diversity $\bar{R}_s$ (Altschul et al. 1997 / Schäffer et al. 2001) in
    /// $O(L \cdot S)$ (`INV-PSSM-NEFF-LINEAR-2`).
    ///
    /// Index `0` of `weights` is the query sequence; indices `1..=row_meta.len()` correspond to kept rows.
    /// `seed_mean_diversity` has length `row_meta.len()`.
    #[expect(
        clippy::cast_precision_loss,
        reason = "Sequence and column counts are <= 65535 and fit exactly in f32 mantissa"
    )]
    fn compute_sequence_weights_and_diversity(&self, query: &[Residue]) -> (Vec<f32>, Vec<f32>) {
        let q_len = query.len();
        let n_rows = self.row_meta.len();
        let n_seqs = n_rows + 1;
        let mut henikoff_accum = vec![0.0f32; n_seqs];
        let mut aligned_cols = vec![0u32; n_seqs];
        let mut col_canon_diversity = vec![0u8; q_len];

        for (qi, &q_res) in query.iter().enumerate() {
            let mut c_col = [0u16; Residue::COUNT];
            let q_aa = q_res.as_usize();
            c_col[q_aa] = 1;
            let mut canon_mask = if q_aa < 20 { 1u32 << q_aa } else { 0u32 };
            for s_idx in 0..n_rows {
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

            for s_idx in 0..n_rows {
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
                let row_m = self.row_meta[s - 1];
                let mc = row_m.weight_member_count.max(1);
                let id_bonus = if row_m.pct_id_aligned >= 50 {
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

        // Per-row mean canonical column diversity across each row's aligned canonical columns.
        let mut seed_mean_diversity = vec![1.0f32; n_rows];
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
    fn derive_col_gap_penalties(&self, q_len: usize) -> Vec<QueryColGapPenalty> {
        let n_rows = self.row_meta.len();
        if n_rows == 0 {
            return vec![QueryColGapPenalty::DEFAULT; q_len];
        }
        let n_rows_f = n_rows as f32;
        let n_cent_f = self.n_kept_centroids as f32;
        let mut out = Vec::with_capacity(q_len);
        for qi in 0..q_len {
            let occ = f32::from(self.match_sub_count[qi]) / n_rows_f;
            let (del_rate, ins_rate) = if self.n_kept_centroids > 0 {
                (
                    f32::from(self.delete_events[qi]) / n_cent_f,
                    f32::from(self.insert_events[qi]) / n_cent_f,
                )
            } else {
                (0.0, 0.0)
            };
            let indel = del_rate + ins_rate;
            let penalty = if indel >= 0.15 {
                let open = (-11.0 + (indel * 16.0).round()).clamp(-11.0, -7.0) as i8;
                QueryColGapPenalty {
                    gap_open: open,
                    gap_ext: -1,
                }
            } else if n_rows >= 3
                && self.delete_events[qi] == 0
                && self.insert_events[qi] == 0
                && occ >= 0.80
            {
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
    striped_i32_unbiased: OnceLock<Option<StripedProfileI32>>,
    striped_i32_local_bias: OnceLock<Option<StripedProfileI32>>,
    striped_local_sw_unbiased: OnceLock<Option<StripedLocalSwPssmI16>>,
    striped_local_sw_local_bias: OnceLock<Option<StripedLocalSwPssmI16>>,
    striped_local_sw_i32_unbiased: OnceLock<Option<StripedLocalSwProfileI32>>,
    striped_local_sw_i32_local_bias: OnceLock<Option<StripedLocalSwProfileI32>>,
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
        return BLOSUM62_UNGAPPED_LAMBDA;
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
        return BLOSUM62_UNGAPPED_LAMBDA;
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

/// Exact integer permil (`* 1000`) representation of canonical Robinson & Robinson (1991)
/// [`BLOSUM62_BG_PROBS`] (`0..20`), summing to exactly `1000`.
const BLOSUM62_BG_PERMIL: [i32; 20] = [
    74, 25, 54, 54, 47, 74, 26, 68, 58, 99, 25, 45, 39, 34, 52, 57, 51, 73, 13, 32,
];

const _: () = {
    let mut sum = 0i32;
    let mut i = 0usize;
    while i < 20 {
        sum += BLOSUM62_BG_PERMIL[i];
        i += 1;
    }
    assert!(sum == 1000);
};

/// Published NCBI BLAST `blast_stat.c` (`blosum62_values`, `gap_ext = -1`; Altschul & Gish 1996;
/// Altschul et al. 2001) gapped-$\lambda$ reference and softened constants.
const BLOSUM62_GAPPED_LAMBDA_11_1: f64 = 0.267;
const BLOSUM62_GAPPED_LAMBDA_10_1: f64 = 0.243;
const BLOSUM62_GAPPED_LAMBDA_9_1: f64 = 0.206;

/// Concave tangent continuation below NCBI's published `(-9, -1)` logarithmic-to-linear
/// phase-transition limit using the exact boundary slope `Delta = 0.206 - 0.243 = -0.037/unit`
/// (preserving strict monotonicity and global concavity `Delta_2 <= 0`).
const BLOSUM62_GAPPED_LAMBDA_8_1_CONT: f64 = 0.169;
const BLOSUM62_GAPPED_LAMBDA_7_1_CONT: f64 = 0.132;

/// Sentinel consensus code for uninformative/masked PSSM columns (`max_{a<20} row[a] <= 0`).
const UNINFORMATIVE_PROFILE_AA: u8 = u8::MAX;

/// Sentinel consensus code for low-information / variable PSSM columns (`1 <= max_{a<20} row[a] <= 2`),
/// which sit near background frequency and contribute `0` excess (`mu_bg(i)`) to flanking windows
/// while preserving the full window denominator `valid_in_win - 1` (preventing variable loop
/// columns from collapsing onto tie-broken `L`/`A`/`G` consensus spikes).
const VARIABLE_BG_PROFILE_AA: u8 = 20;

/// Minimum column maximum log-odds score (`+3`, `< min_diag(BLOSUM62) = +4`) required for a PSSM
/// column to contribute a peaked consensus amino acid rather than background composition.
const MIN_CONSENSUS_PROFILE_SCORE: i8 = 3;

/// Stack fast-path threshold for profile consensus arrays (`1 KiB` total stack, covering typical
/// globular domains and the `384 aa` construct benchmark with zero transient heap allocations).
const PROFILE_BIAS_STACK_CAP: usize = 512;

/// Packed tie-break keys `(bg_permil << 5) | (31 - aa)` for branchless column consensus selection:
/// among amino acids with equal integer log-odds `row[a]`, higher Robinson & Robinson (1991)
/// background frequency `p_a` wins (higher posterior probability `Q_a = p_a * exp(lambda_u * s)`),
/// breaking exact frequency ties deterministically by lowest canonical index `a`.
const BLOSUM62_BG_TIE_KEY: [i32; 20] = {
    let mut out = [0i32; 20];
    let mut a = 0usize;
    while a < 20 {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "a < 20 fits in i32 without truncation or wrap"
        )]
        let rev_a = 31i32 - (a as i32);
        out[a] = (BLOSUM62_BG_PERMIL[a] << 5) | rev_a;
        a += 1;
    }
    out
};

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "best_score >> 16 came from an i8 score in [1..=127]; 31 - (best_key & 31) is a canonical index in 0..20"
)]
fn extract_profile_column_consensus(row: &[i8; Residue::COUNT]) -> (u8, i8) {
    let mut best_key = i32::MIN;
    let mut a = 0usize;
    while a < 20 {
        let key = (i32::from(row[a]) << 16) | BLOSUM62_BG_TIE_KEY[a];
        if key > best_key {
            best_key = key;
        }
        a += 1;
    }
    let best_score = (best_key >> 16) as i8;
    if best_score <= 0 {
        (UNINFORMATIVE_PROFILE_AA, 0)
    } else if best_score < MIN_CONSENSUS_PROFILE_SCORE {
        (VARIABLE_BG_PROFILE_AA, best_score)
    } else {
        let best_aa = (31 - (best_key & 31)) as u8;
        (best_aa, best_score)
    }
}

/// Computes profile-derived local composition bias penalties over pre-extracted column consensus
/// codes using an $O(1)$-update sliding window (`radius = 10`, excluding center $j = i$).
///
/// - Peaked columns (`max_score >= 3`, covering 100% of canonical BLOSUM62 rows where `min_diag = 4`)
///   contribute their consensus amino acid to `counts[0..20]`.
/// - Variable/flat columns (`1 <= max_score <= 2`) contribute background expectation `mu_bg(i)`
///   (`0` excess) while counting toward `valid_in_win`, preventing variable loops from collapsing
///   into spurious `L`/`A`/`G` homopolymer spikes.
/// - Masked/uninformative columns (`max_score <= 0`, e.g. `Residue::X`) are excluded cleanly.
/// - Bit-exact agreement with single-sequence `compute_local_composition_bias` whenever
///   `rows[j] == BLOSUM62_SCORES[query[j]]`.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "win_score_sum (<= 2560) and bg_permil_sum (<= 128000) fit exactly in 24-bit f32 mantissa; clamped delta in [0.0, 6.0] fits in i8"
)]
fn compute_profile_bias_from_consensus(
    rows: &[[i8; Residue::COUNT]],
    consensus_aa: &[u8],
    max_scores: &[i8],
    out_delta: &mut Vec<i8>,
) {
    const RADIUS: usize = 10;
    let q_len = rows.len();
    out_delta.clear();
    out_delta.resize(q_len, 0i8);
    if q_len <= 1 {
        return;
    }

    let mut counts = [0u16; 20];
    let mut peaked_in_win = 0u16;
    let mut valid_in_win = 0u16;
    let mut win_start = 0usize;
    let mut win_end = 0usize;

    for (i, slot) in out_delta.iter_mut().enumerate() {
        let target_start = i.saturating_sub(RADIUS);
        let target_end = (i + RADIUS + 1).min(q_len);
        while win_end < target_end {
            let code = consensus_aa[win_end];
            if code < 20 {
                counts[usize::from(code)] += 1;
                peaked_in_win += 1;
                valid_in_win += 1;
            } else if code == VARIABLE_BG_PROFILE_AA {
                valid_in_win += 1;
            }
            win_end += 1;
        }
        while win_start < target_start {
            let code = consensus_aa[win_start];
            if code < 20 {
                counts[usize::from(code)] -= 1;
                peaked_in_win -= 1;
                valid_in_win -= 1;
            } else if code == VARIABLE_BG_PROFILE_AA {
                valid_in_win -= 1;
            }
            win_start += 1;
        }

        let c_i = usize::from(consensus_aa[i]);
        if c_i < 20 && valid_in_win > 1 && peaked_in_win > 1 {
            let row = &rows[i];
            let mut win_score_sum = -i32::from(row[c_i]);
            let mut bg_permil_sum = 0i32;
            let mut a = 0usize;
            while a < 20 {
                let s32 = i32::from(row[a]);
                win_score_sum += i32::from(counts[a]) * s32;
                bg_permil_sum += BLOSUM62_BG_PERMIL[a] * s32;
                a += 1;
            }
            let bg_expected = (bg_permil_sum as f32) * 0.001f32;
            let peaked_neighbors = f32::from(peaked_in_win - 1);
            let raw_excess = ((win_score_sum as f32) - peaked_neighbors * bg_expected)
                / f32::from(valid_in_win - 1);
            if raw_excess > 0.0 {
                let max_drop = f32::from((i16::from(max_scores[i]) - 1).clamp(0, 6));
                *slot = -(raw_excess.round().clamp(0.0, max_drop) as i8);
            }
        }
    }
}

/// Computes Hauser et al. (2016) / `MMseqs2` `--comp-bias-corr` profile-derived local sliding-window
/// (`radius = 10`, `|W(i)| <= 21`, excluding center $j = i$) composition bias penalties in `[-6, 0]`
/// directly from PSSM `rows` (`INV-PSSM-PROFILE-COMP-BIAS-1`).
fn compute_profile_local_composition_bias(rows: &[[i8; Residue::COUNT]], out_delta: &mut Vec<i8>) {
    let q_len = rows.len();
    if q_len <= PROFILE_BIAS_STACK_CAP {
        let mut consensus_buf = [UNINFORMATIVE_PROFILE_AA; PROFILE_BIAS_STACK_CAP];
        let mut max_score_buf = [0i8; PROFILE_BIAS_STACK_CAP];
        for (idx, row) in rows.iter().enumerate() {
            let (aa, sc) = extract_profile_column_consensus(row);
            consensus_buf[idx] = aa;
            max_score_buf[idx] = sc;
        }
        compute_profile_bias_from_consensus(
            rows,
            &consensus_buf[..q_len],
            &max_score_buf[..q_len],
            out_delta,
        );
    } else {
        let mut consensus_vec = Vec::with_capacity(q_len);
        let mut max_score_vec = Vec::with_capacity(q_len);
        for row in rows {
            let (aa, sc) = extract_profile_column_consensus(row);
            consensus_vec.push(aa);
            max_score_vec.push(sc);
        }
        compute_profile_bias_from_consensus(rows, &consensus_vec, &max_score_vec, out_delta);
    }
}

#[inline]
const fn col_gap_lambda_ratio(gap: QueryColGapPenalty) -> f64 {
    match gap.gap_open {
        ..=-11 => 1.0,
        -10 => BLOSUM62_GAPPED_LAMBDA_10_1 / BLOSUM62_GAPPED_LAMBDA_11_1,
        -9 => BLOSUM62_GAPPED_LAMBDA_9_1 / BLOSUM62_GAPPED_LAMBDA_11_1,
        -8 => BLOSUM62_GAPPED_LAMBDA_8_1_CONT / BLOSUM62_GAPPED_LAMBDA_11_1,
        -7.. => BLOSUM62_GAPPED_LAMBDA_7_1_CONT / BLOSUM62_GAPPED_LAMBDA_11_1,
    }
}

/// Computes the position-specific gap-softening $\lambda$-attenuation multiplier
/// $\gamma_{\text{gap}} = 1 - f_{\text{soft}} \cdot \bar{d} \in [r(-7), 1.0]$, where
/// $f_{\text{soft}} = N_{\text{soft}} / L$ is the fraction of softened columns (`gap_open > -11`)
/// and $\bar{d} = \frac{1}{L}\sum_{i}(1 - r(g_{\text{open},i}))$ is the mean per-column gapped-$\lambda$
/// ratio deficit (`INV-PSSM-GAP-LAMBDA-CALIB-1`).
///
/// Exact at both endpoints (`== 1.0` bit-identically when `N_soft == 0` including tightened core
/// columns `-14/-2`; equals exact `r(g)` when all `L` columns share uniform softened `gap_open = g`)
/// while reflecting that localized loop softening flanked by tightened core helices does not cause
/// the uniform-softening global phase-transition collapse of $\lambda$.
#[expect(
    clippy::cast_precision_loss,
    reason = "q_len and n_soft <= 65535 fit exactly in f64 mantissa"
)]
fn compute_gap_lambda_attenuation(q_len: usize, col_gaps: &[QueryColGapPenalty]) -> f64 {
    if q_len == 0 {
        return 1.0;
    }
    let mut deficit = 0.0f64;
    let mut n_soft = 0usize;
    for &gap in col_gaps.iter().take(q_len) {
        if gap.gap_open > -11 {
            deficit += 1.0 - col_gap_lambda_ratio(gap);
            n_soft += 1;
        }
    }
    if n_soft == 0 {
        return 1.0;
    }
    let q_len_f = q_len as f64;
    let f_soft = (n_soft as f64) / q_len_f;
    let mean_deficit = deficit / q_len_f;
    let floor = BLOSUM62_GAPPED_LAMBDA_7_1_CONT / BLOSUM62_GAPPED_LAMBDA_11_1;
    (1.0 - f_soft * mean_deficit).clamp(floor, 1.0)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Clamped to [0.25, 1.50] * 1024.0 ([256, 1536]) before casting to u16"
)]
fn compute_pssm_score_scale_q10(
    query: &[Residue],
    rows: &[[i8; Residue::COUNT]],
    col_gaps: &[QueryColGapPenalty],
) -> u16 {
    if query.is_empty() || rows.len() != query.len() {
        return 1024;
    }
    let gamma_gap = compute_gap_lambda_attenuation(rows.len(), col_gaps);
    let is_exact_b62 = query
        .iter()
        .zip(rows.iter())
        .all(|(&q, r)| *r == BLOSUM62_SCORES[q.as_usize()]);
    if is_exact_b62 && (gamma_gap - 1.0).abs() == 0.0 {
        return 1024;
    }
    let ungapped_ratio = if is_exact_b62 {
        1.0
    } else {
        let b62_rows: Vec<[i8; Residue::COUNT]> = query
            .iter()
            .map(|&q| BLOSUM62_SCORES[q.as_usize()])
            .collect();
        let lambda_b62 = solve_ungapped_karlin_lambda(&b62_rows);
        let lambda_pssm = solve_ungapped_karlin_lambda(rows);
        if lambda_b62 > 0.0 && lambda_pssm > 0.0 {
            lambda_pssm / lambda_b62
        } else {
            1.0
        }
    };
    let ratio = (ungapped_ratio * gamma_gap).clamp(0.25, 1.50);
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
        compute_profile_local_composition_bias(&rows, &mut local_comp_bias);
        let score_scale_q10 = compute_pssm_score_scale_q10(query, &rows, &col_gaps);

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
            let r_unbiased = PrecomputedSimdRowI16::from_row(scores_q, 0, gap_open, gap_ext);
            simd_rows_unbiased.push(r_unbiased);
            if local_bias == 0 {
                simd_rows_local_bias.push(r_unbiased);
            } else if let Some(r_biased) =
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
            striped_i32_unbiased: OnceLock::new(),
            striped_i32_local_bias: OnceLock::new(),
            striped_local_sw_unbiased: OnceLock::new(),
            striped_local_sw_local_bias: OnceLock::new(),
            striped_local_sw_i32_unbiased: OnceLock::new(),
            striped_local_sw_i32_local_bias: OnceLock::new(),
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

    fn build_striped_profile_i32(&self, comp_bias: &[i8]) -> Option<StripedProfileI32> {
        let gap_pairs: Vec<(i32, i32)> = (0..self.rows.len())
            .map(|q_idx| {
                let col_gap = self.col_gap_penalty(q_idx);
                (i32::from(col_gap.gap_open), i32::from(col_gap.gap_ext))
            })
            .collect();
        StripedProfileI32::try_new(&self.rows, comp_bias, &gap_pairs)
    }

    fn build_striped_local_sw_i32(&self, comp_bias: &[i8]) -> Option<StripedLocalSwProfileI32> {
        let gap_pairs: Vec<(i32, i32)> = (0..self.rows.len())
            .map(|q_idx| {
                let col_gap = self.col_gap_penalty(q_idx);
                (i32::from(col_gap.gap_open), i32::from(col_gap.gap_ext))
            })
            .collect();
        StripedLocalSwProfileI32::try_new(&self.rows, comp_bias, &gap_pairs)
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

    /// Rescales a PSSM alignment score back to standard BLOSUM62 `(-11, -1)` half-bit units using
    /// the profile's ungapped Karlin-Altschul $\lambda_{\text{PSSM}} / \lambda_{\text{B62}}$ ratio
    /// attenuated by per-column gap-open softening (`INV-PSSM-GAP-LAMBDA-CALIB-1`).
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

    /// Exact minimal raw PSSM score whose [`Self::rescale_score_to_half_bits`] output is
    /// `>= min_half_bits` (returns `0` when `min_half_bits <= 0` and `1` when `min_half_bits == 1`).
    ///
    /// Used to derive a provably lossless Pass-1 score-only SIMD floor (`INV-DP-SCORE-GATE-1`)
    /// without rejecting any candidate whose rescaled score meets `min_half_bits`.
    #[inline]
    #[must_use]
    pub fn min_raw_score_for_half_bits(&self, min_half_bits: i32) -> i32 {
        if min_half_bits <= 0 {
            return 0;
        }
        if min_half_bits == 1 {
            return 1;
        }
        if self.score_scale_q10 == 1024 {
            return min_half_bits;
        }
        let q10 = i64::from(self.score_scale_q10.max(1));
        let target = (i64::from(min_half_bits) << 10) - 512;
        let raw = (target + q10 - 1) / q10;
        i32::try_from(raw.max(1)).unwrap_or(i32::MAX)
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
        self.score_a3m_row_gotoh_with_bias(a3m_row, CompositionBiasMode::LocalSlidingWindow20)
    }

    /// Evaluates the exact local core-span Gotoh objective without local composition bias, matching
    /// unbiased Local Smith–Waterman projection realignment (`INV-COLABFOLD-LOCAL-SW-PROJECTION-2`).
    #[must_use]
    pub fn score_a3m_row_gotoh_unbiased(&self, a3m_row: &[u8]) -> i32 {
        self.score_a3m_row_gotoh_with_bias(a3m_row, CompositionBiasMode::Disabled)
    }

    #[must_use]
    fn score_a3m_row_gotoh_with_bias(&self, a3m_row: &[u8], comp_bias: CompositionBiasMode) -> i32 {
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
                    let bias = match comp_bias {
                        CompositionBiasMode::LocalSlidingWindow20 => {
                            i32::from(self.local_comp_bias.get(q).copied().unwrap_or(0))
                        }
                        CompositionBiasMode::Disabled => 0,
                    };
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

    /// Returns the lazily initialized unbiased 32-bit `i32` vertical Farrar striped SIMD profile
    /// for `> MAX_I16_SCORE_ONLY_DP_LEN` scoring (`INV-SIMD-DP-I32-LONG-1`).
    #[inline]
    #[must_use]
    pub fn striped_i32_unbiased(&self) -> Option<&StripedProfileI32> {
        self.striped_i32_unbiased
            .get_or_init(|| self.build_striped_profile_i32(&[]))
            .as_ref()
    }

    /// Returns the lazily initialized `LocalSlidingWindow20`-biased 32-bit `i32` vertical Farrar
    /// striped SIMD profile for `> MAX_I16_SCORE_ONLY_DP_LEN` scoring (`INV-SIMD-DP-I32-LONG-1`).
    #[inline]
    #[must_use]
    pub fn striped_i32_local_bias(&self) -> Option<&StripedProfileI32> {
        self.striped_i32_local_bias
            .get_or_init(|| self.build_striped_profile_i32(&self.local_comp_bias))
            .as_ref()
    }

    /// Returns the lazily initialized unbiased 16-lane `i16` striped Local Smith–Waterman profile
    /// (`query_len <= MAX_I16_SCORE_ONLY_DP_LEN`).
    #[inline]
    #[must_use]
    pub fn striped_local_sw_unbiased(&self) -> Option<&StripedLocalSwPssmI16> {
        self.striped_local_sw_unbiased
            .get_or_init(|| StripedLocalSwPssmI16::try_new(self, &[]))
            .as_ref()
    }

    /// Returns the lazily initialized `LocalSlidingWindow20`-biased 16-lane `i16` striped Local
    /// Smith–Waterman profile (`query_len <= MAX_I16_SCORE_ONLY_DP_LEN`).
    #[inline]
    #[must_use]
    pub fn striped_local_sw_local_bias(&self) -> Option<&StripedLocalSwPssmI16> {
        self.striped_local_sw_local_bias
            .get_or_init(|| StripedLocalSwPssmI16::try_new(self, &self.local_comp_bias))
            .as_ref()
    }

    /// Returns the lazily initialized unbiased cross-ISA 32-bit `i32` striped Local Smith–Waterman
    /// profile for `> MAX_I16_SCORE_ONLY_DP_LEN` or `i16`-saturation fallback (`INV-SIMD-DP-I32-LONG-1`).
    #[inline]
    #[must_use]
    pub fn striped_local_sw_i32_unbiased(&self) -> Option<&StripedLocalSwProfileI32> {
        self.striped_local_sw_i32_unbiased
            .get_or_init(|| self.build_striped_local_sw_i32(&[]))
            .as_ref()
    }

    /// Returns the lazily initialized `LocalSlidingWindow20`-biased cross-ISA 32-bit `i32` striped
    /// Local Smith–Waterman profile for `> MAX_I16_SCORE_ONLY_DP_LEN` or `i16`-saturation fallback
    /// (`INV-SIMD-DP-I32-LONG-1`).
    #[inline]
    #[must_use]
    pub fn striped_local_sw_i32_local_bias(&self) -> Option<&StripedLocalSwProfileI32> {
        self.striped_local_sw_i32_local_bias
            .get_or_init(|| self.build_striped_local_sw_i32(&self.local_comp_bias))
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

        let q_cond = &BLOSUM62_CONDITIONAL_PROBS;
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
            let log_odds_score = (q_blend.max(1e-9) / p_a).ln() * INV_BLOSUM62_UNGAPPED_LAMBDA_F32;
            row[a] = log_odds_score.round().clamp(-12.0, 15.0) as i8;
        }
        row
    }

    /// Synthesizes a single PSSM column row from observed column amino acid counts using
    /// PSI-BLAST probability-space pseudocount blending (Altschul et al. 1997, Eq. 2):
    /// `g_{c,a} = sum_b f_{c,b} * q(a | b)`, `Q_{c,a} = (alpha * f_{c,a} + beta * g_{c,a}) / (alpha + beta)`,
    /// and log-odds `round(ln(Q_{c,a} / p_a) / lambda_u)` (`lambda_u = 0.3176`) clamped to `[-12, 15]`.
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

    /// Computes the mean canonical column diversity (`mean_N_c` in `[1.0, 20.0]`) across query
    /// columns covered by at least one aligned centroid seed (`INV-PSSM-MEMBER-ENRICHED-SEED-1`).
    ///
    /// Runs in a single $O(L \cdot S)$ pass with `4 * query.len()` bytes of transient scratch and
    /// returns `1.0` when `query` or `seeds` is empty.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "Query length <= 65535 and sum of per-column diversities (<= 20 * 65535) fit exactly in f32 mantissa"
    )]
    pub fn mean_centroid_column_diversity(
        query: &[Residue],
        seeds: &[PssmSeedCentroid<'_>],
    ) -> f32 {
        const SEED_COVERED_BIT: u32 = 1u32 << 20;
        let q_len = query.len();
        if q_len == 0 || seeds.is_empty() {
            return 1.0;
        }
        let mut col_masks = vec![0u32; q_len];
        for (qi, &q_res) in query.iter().enumerate() {
            let q_aa = q_res.as_usize();
            if q_aa < 20 {
                col_masks[qi] = 1u32 << q_aa;
            }
        }
        for seed in seeds {
            let mut q_pos = usize::from(seed.query_to_centroid.start_pos);
            let mut c_pos = 0usize;
            for op in &seed.query_to_centroid.ops {
                match op {
                    DeltaOp::Match { len } => {
                        let n = usize::from(len.get());
                        for offset in 0..n {
                            let qi = q_pos.saturating_add(offset);
                            let ci = c_pos.saturating_add(offset);
                            if qi < q_len
                                && let Some(&c_res) = seed.residues.get(ci)
                            {
                                let c_aa = c_res.as_usize();
                                col_masks[qi] |= SEED_COVERED_BIT;
                                if c_aa < 20 {
                                    col_masks[qi] |= 1u32 << c_aa;
                                }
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
                            if qi < q_len
                                && let Some(&c_res) = seed.residues.get(ci)
                            {
                                let c_aa = c_res.as_usize();
                                col_masks[qi] |= SEED_COVERED_BIT;
                                if c_aa < 20 {
                                    col_masks[qi] |= 1u32 << c_aa;
                                }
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
        let mut sum_div = 0u32;
        let mut covered_cols = 0u32;
        for mask in col_masks {
            if (mask & SEED_COVERED_BIT) != 0 {
                let canon_div = (mask & 0x000F_FFFF).count_ones();
                if canon_div > 0 {
                    sum_div += canon_div;
                    covered_cols += 1;
                }
            }
        }
        if covered_cols > 0 {
            (sum_div as f32) / (covered_cols as f32)
        } else {
            1.0
        }
    }

    fn synthesize_from_projected_msa(query: &[Residue], msa: &ProjectedSeedMsa) -> Self {
        let q_len = query.len();
        let n_rows = msa.row_meta.len();
        if q_len == 0 || n_rows == 0 {
            return Self::from_query_blosum62_prior(query);
        }
        let (seq_weights, seed_mean_diversity) = msa.compute_sequence_weights_and_diversity(query);
        let col_gaps = msa.derive_col_gap_penalties(q_len);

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
            for s_idx in 0..n_rows {
                let aa = msa.aligned_aa[s_idx * q_len + qi];
                if (aa as usize) < Residue::COUNT {
                    let w = seq_weights[s_idx + 1];
                    col_weights[aa as usize] += w;
                    div_weighted_r += w * seed_mean_diversity[s_idx];
                    div_weight_sum += w;
                }
            }
            // Altschul et al. (1997) / Schäffer et al. (2001) PSI-BLAST independent-observation
            // count N_c (alpha = N_c - 1) computed from Henikoff-weighted participating-row mean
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
        Self::synthesize_from_projected_msa(query, &msa)
    }

    /// Synthesizes a member-enriched `QueryPssmProfile` from `query`, Pass-1 seed centroids, and
    /// a flat slab of pre-projected `.pvpack` member rows (`INV-PSSM-MEMBER-ENRICHED-SEED-1`).
    ///
    /// When `members` is empty, delegates directly to [`Self::from_seed_centroids`] with zero
    /// overhead. When `members` is non-empty, performs deterministic exact match-string
    /// deduplication, post-dedup parent-centroid cluster-size normalization
    /// (`INV-PSSM-NO-CLUSTER-DOUBLE-COUNT-4`), canonical Altschul (1997) / Schäffer (2001)
    /// `alpha_c = mean_N_c - 1` (`beta = 10`) calibration, and dimensionally homogeneous
    /// per-column gap-penalty derivation (`INV-PSSM-EXACT-DEDUP-AND-GAP-HOMOGENEITY-5`).
    #[must_use]
    pub fn from_seeds_and_projected_members(
        query: &[Residue],
        seeds: &[PssmSeedCentroid<'_>],
        members: PssmProjectedMemberSlab<'_>,
    ) -> Self {
        let q_len = query.len();
        if q_len == 0 || (seeds.is_empty() && members.is_empty()) {
            return Self::from_query_blosum62_prior(query);
        }
        if members.is_empty() {
            return Self::from_seed_centroids(query, seeds);
        }
        let msa = ProjectedSeedMsa::from_seeds_and_members(q_len, seeds, members);
        Self::synthesize_from_projected_msa(query, &msa)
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
fn score_pass1_pssm_uniform_i32(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    scratch: &mut AlignerScratch,
) -> Option<i32> {
    let query_len = query.len();
    let centroid_len = centroid.len();
    let comp_bias: &[i8] = precomputed_comp_bias.unwrap_or(&scratch.comp_bias);

    let is_unbiased = comp_bias.is_empty();
    let is_local_bias = !is_unbiased
        && (core::ptr::eq(comp_bias.as_ptr(), pssm.local_comp_bias().as_ptr())
            || comp_bias == pssm.local_comp_bias());

    if is_unbiased
        && let Some(striped) = pssm.striped_i32_unbiased()
        && striped.query_len() == query_len
    {
        return Some(score_striped_i32_simd(
            striped,
            centroid,
            &mut scratch.striped_h_i32,
            &mut scratch.striped_e_i32,
        ));
    }
    if is_local_bias
        && let Some(striped) = pssm.striped_i32_local_bias()
        && striped.query_len() == query_len
    {
        return Some(score_striped_i32_simd(
            striped,
            centroid,
            &mut scratch.striped_h_i32,
            &mut scratch.striped_e_i32,
        ));
    }

    let stride = centroid_len + 1;
    let padded_stride = stride + 8;
    scratch.h_row.clear();
    scratch.h_row.resize(padded_stride, NEG_INF);
    scratch.f_row.clear();
    scratch.f_row.resize(padded_stride, NEG_INF);

    if is_unbiased && pssm.simd_rows_unbiased().len() == query_len {
        let h_row = &mut scratch.h_row[..padded_stride];
        let f_row = &mut scratch.f_row[..padded_stride];
        init_score_only_first_row(&mut h_row[..stride], centroid_len);
        return Some(score_uniform_i32_matrix_simd(
            pssm.simd_rows_unbiased(),
            centroid,
            h_row,
            f_row,
        ));
    }
    if is_local_bias && pssm.simd_rows_local_bias().len() == query_len {
        let h_row = &mut scratch.h_row[..padded_stride];
        let f_row = &mut scratch.f_row[..padded_stride];
        init_score_only_first_row(&mut h_row[..stride], centroid_len);
        return Some(score_uniform_i32_matrix_simd(
            pssm.simd_rows_local_bias(),
            centroid,
            h_row,
            f_row,
        ));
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
    let h_row = &mut scratch.h_row[..padded_stride];
    let f_row = &mut scratch.f_row[..padded_stride];
    init_score_only_first_row(&mut h_row[..stride], centroid_len);
    Some(score_uniform_i32_matrix_simd(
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
    if let Some(score) =
        score_pass1_pssm_uniform_i32(query, pssm, centroid, precomputed_comp_bias, scratch)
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

/// Result of a true Local Smith-Waterman Gotoh alignment of a `QueryPssmProfile` against a target
/// sequence (`INV-TEMPLATE-PSSM-P1D-PASS2`, `INV-CIGAR-MMSEQS-BIJECTION-1`, `INV-W1A-X-GUARD-3LAYER-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PssmLocalAlignment {
    pub score: i32,
    pub pct_id_aligned: u8,
    pub cov_query: u8,
    pub cov_target: u8,
    pub alignment: Option<LocalCigarAlignment<Construct, ModelAtom>>,
    pub aligned_pairs: Vec<(u16, u16)>,
}

/// 16-lane Farrar (2007) striped `i16` profile for true Local Smith–Waterman Gotoh scoring
/// (`INV-TEMPLATE-PSSM-P1D-PASS2`). Dispatches to cross-ISA `AVX2` (`vpaddsw`/`vpmaxsw`),
/// `aarch64` `NEON`, and `wasm32` `simd128` kernels via [`crate::simd::StripedLocalSwProfileI16`],
/// falling back cleanly to exact `i32` on saturation (`>= 30_000`).
#[derive(Clone, Debug)]
pub struct StripedLocalSwPssmI16 {
    inner: crate::simd::StripedLocalSwProfileI16,
}

impl StripedLocalSwPssmI16 {
    /// Builds a 16-lane striped `i16` Local SW profile from `pssm` and optional `comp_bias`.
    #[must_use]
    pub fn try_new(pssm: &QueryPssmProfile, comp_bias: &[i8]) -> Option<Self> {
        let inner = crate::simd::StripedLocalSwProfileI16::try_new_from_accessors(
            pssm.len(),
            |q| pssm.row(q),
            |q| comp_bias.get(q).copied().unwrap_or(0),
            |q| {
                let cg = pssm.col_gap_penalty(q);
                (i16::from(cg.gap_open), i16::from(cg.gap_ext))
            },
        )?;
        Some(Self { inner })
    }

    /// Builds a 16-lane striped `i16` Local SW profile for a uniform-gap BLOSUM62 `(-11, -1)`
    /// single-sequence query with optional per-position `comp_bias`.
    #[must_use]
    pub fn try_new_uniform_blosum62(query: &[Residue], comp_bias: &[i8]) -> Option<Self> {
        let inner = crate::simd::StripedLocalSwProfileI16::try_new_from_accessors(
            query.len(),
            |q| &BLOSUM62_SCORES[query[q].as_usize()],
            |q| comp_bias.get(q).copied().unwrap_or(0),
            |_| (GAP_OPEN_I16, GAP_EXTEND_I16),
        )?;
        Some(Self { inner })
    }

    /// Computes exact Local SW score against `target`, returning `None` iff `i16` saturation guard
    /// (`>= 30_000`) was reached so the caller can fall back to exact `i32` DP.
    #[inline]
    #[must_use]
    pub fn score_target(&self, target: &[Residue]) -> Option<i32> {
        crate::simd::score_striped_local_sw_i16_simd(&self.inner, target)
    }

    #[inline]
    #[must_use]
    pub const fn query_len(&self) -> usize {
        self.inner.query_len()
    }
}

/// Score-only 1D-row Pass-1 Local Smith-Waterman Gotoh DP for `QueryPssmProfile` against `target`
/// (zero 2D trace allocation; exact bit-for-bit parity with Pass-2 traceback score).
#[must_use]
pub fn score_pass1_pssm_local_sw(
    pssm: &QueryPssmProfile,
    target: &[Residue],
    comp_bias: &[i8],
    scratch: &mut AlignerScratch,
) -> i32 {
    let query_len = pssm.len().min(usize::from(u16::MAX));
    let target_len = target.len().min(usize::from(u16::MAX));
    if query_len == 0 || target_len == 0 {
        return 0;
    }
    let stride = target_len + 1;
    scratch.h_row.clear();
    scratch.h_row.resize(stride, 0);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, 0);

    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    let mut best_score = 0i32;

    for q_idx in 0..query_len {
        let q_bias = i32::from(comp_bias.get(q_idx).copied().unwrap_or(0));
        let scores_q = pssm.row(q_idx);
        let mut sub_lut = [0i32; Residue::COUNT];
        for (aa_idx, slot) in sub_lut.iter_mut().enumerate() {
            *slot = i32::from(scores_q[aa_idx]) + q_bias;
        }
        let col_gap = pssm.col_gap_penalty(q_idx);
        let gap_first = i32::from(col_gap.gap_open) + i32::from(col_gap.gap_ext);
        let gap_ext = i32::from(col_gap.gap_ext);

        let mut prev_h_diag = 0i32;
        let mut e_val = 0i32;
        let mut h_left = 0i32;

        for ((&t_res, h_slot), f_slot) in target[..target_len]
            .iter()
            .zip(&mut h_row[1..=target_len])
            .zip(&mut f_row[1..=target_len])
        {
            let h_up = *h_slot;
            let f_curr = select_max_i32(select_max_i32(*f_slot + gap_ext, h_up + gap_first), 0);
            *f_slot = f_curr;

            let e_curr = select_max_i32(select_max_i32(e_val + gap_ext, h_left + gap_first), 0);
            e_val = e_curr;

            let diag = prev_h_diag + sub_lut[t_res.as_usize()];
            prev_h_diag = h_up;

            let h_curr = select_max_i32(select_max_i32(diag, select_max_i32(f_curr, e_curr)), 0);
            *h_slot = h_curr;
            h_left = h_curr;
            if h_curr > best_score {
                best_score = h_curr;
            }
        }
    }
    best_score
}

fn fill_pssm_local_sw_trace_scalar(
    pssm: &QueryPssmProfile,
    target: &[Residue],
    comp_bias: &[i8],
    scratch: &mut AlignerScratch,
) -> LocalSwPeak {
    let query_len = pssm.len().min(usize::from(u16::MAX));
    let target_len = target.len().min(usize::from(u16::MAX));
    let stride = target_len + 1;
    let trace_len = (query_len + 1) * stride;

    if scratch.trace.len() < trace_len {
        scratch.trace.resize(trace_len, TRACE_PRED_STOP);
    }
    scratch.h_row.clear();
    scratch.h_row.resize(stride, 0);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, 0);

    let trace = &mut scratch.trace[..trace_len];
    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    trace[..stride].fill(TRACE_PRED_STOP);

    let mut peak = LocalSwPeak::default();
    for q_idx in 1..=query_len {
        let q0 = q_idx - 1;
        let q_bias = i32::from(comp_bias.get(q0).copied().unwrap_or(0));
        let scores_q = pssm.row(q0);
        let mut sub_lut = [0i32; Residue::COUNT];
        for (aa_idx, slot) in sub_lut.iter_mut().enumerate() {
            *slot = i32::from(scores_q[aa_idx]) + q_bias;
        }
        let col_gap = pssm.col_gap_penalty(q0);
        let gap_first = i32::from(col_gap.gap_open) + i32::from(col_gap.gap_ext);
        let gap_ext = i32::from(col_gap.gap_ext);

        h_row[0] = 0;
        f_row[0] = 0;
        let row_trace = &mut trace[q_idx * stride..(q_idx + 1) * stride];
        row_trace[0] = TRACE_PRED_STOP;

        let mut prev_h_diag = 0i32;
        let mut e_val = 0i32;
        let mut h_left = 0i32;

        for (c_idx, (((&t_res, h_slot), f_slot), t_slot)) in target[..target_len]
            .iter()
            .zip(&mut h_row[1..=target_len])
            .zip(&mut f_row[1..=target_len])
            .zip(&mut row_trace[1..=target_len])
            .enumerate()
        {
            let h_up = *h_slot;
            let f_from_m = h_up + gap_first;
            let f_from_f = *f_slot + gap_ext;
            let ext_f = f_from_f >= f_from_m;
            let f_curr = select_max_i32(select_max_i32(f_from_f, f_from_m), 0);
            *f_slot = f_curr;

            let e_from_m = h_left + gap_first;
            let e_from_e = e_val + gap_ext;
            let ext_e = e_from_e >= e_from_m;
            let e_curr = select_max_i32(select_max_i32(e_from_e, e_from_m), 0);
            e_val = e_curr;

            let diag = prev_h_diag + sub_lut[t_res.as_usize()];
            prev_h_diag = h_up;

            let best_gap = select_max_i32(f_curr, e_curr);
            let h_curr = select_max_i32(select_max_i32(diag, best_gap), 0);
            *h_slot = h_curr;
            h_left = h_curr;

            let raw_trace = pack_trace_byte(diag, best_gap, f_curr, e_curr, ext_e, ext_f);
            *t_slot = raw_trace | (u8::from(h_curr <= 0) * TRACE_PRED_STOP);

            if h_curr > peak.score {
                peak.score = h_curr;
                peak.best_i = q_idx;
                peak.best_j = c_idx + 1;
            }
        }
    }
    peak
}

#[inline]
fn matches_pssm_local_bias(comp_bias: &[i8], pssm: &QueryPssmProfile) -> bool {
    let cached = pssm.local_comp_bias();
    core::ptr::eq(comp_bias, cached) || comp_bias == cached
}

fn fill_pssm_local_sw_trace(
    pssm: &QueryPssmProfile,
    target: &[Residue],
    comp_bias: &[i8],
    scratch: &mut AlignerScratch,
) -> LocalSwPeak {
    let query_len = pssm.len().min(usize::from(u16::MAX));
    let target_len = target.len().min(usize::from(u16::MAX));
    let simd_rows = if comp_bias.is_empty() && pssm.simd_rows_unbiased().len() == pssm.len() {
        Some(&pssm.simd_rows_unbiased()[..query_len])
    } else if matches_pssm_local_bias(comp_bias, pssm)
        && pssm.simd_rows_local_bias().len() == pssm.len()
    {
        Some(&pssm.simd_rows_local_bias()[..query_len])
    } else {
        None
    };
    if let Some(rows) = simd_rows
        && let Some(p) = try_fill_local_sw_1d_trace_simd(
            rows,
            &target[..target_len],
            &mut scratch.h_row_i16,
            &mut scratch.f_row_i16,
            &mut scratch.trace,
        )
    {
        return LocalSwPeak {
            score: p.score,
            best_i: p.best_i,
            best_j: p.best_j,
        };
    }
    fill_pssm_local_sw_trace_scalar(pssm, target, comp_bias, scratch)
}

#[inline]
fn score_pass1_pssm_local_sw_cached(
    pssm: &QueryPssmProfile,
    target: &[Residue],
    resolved_bias: &[i8],
    scratch: &mut AlignerScratch,
) -> i32 {
    let query_len = pssm.len().min(usize::from(u16::MAX));
    let target_len = target.len().min(usize::from(u16::MAX));
    let target_slice = &target[..target_len];
    let is_unbiased = resolved_bias.is_empty();
    let is_local_bias = !is_unbiased && matches_pssm_local_bias(resolved_bias, pssm);

    if is_unbiased {
        if let Some(s) = pssm.striped_local_sw_unbiased()
            && s.query_len() == query_len
            && let Some(score) = s.score_target(target_slice)
        {
            return score;
        }
        if let Some(s32) = pssm.striped_local_sw_i32_unbiased()
            && s32.query_len() == query_len
        {
            return score_striped_local_sw_i32_simd(
                s32,
                target_slice,
                &mut scratch.striped_h_i32,
                &mut scratch.striped_e_i32,
            );
        }
    } else if is_local_bias {
        if let Some(s) = pssm.striped_local_sw_local_bias()
            && s.query_len() == query_len
            && let Some(score) = s.score_target(target_slice)
        {
            return score;
        }
        if let Some(s32) = pssm.striped_local_sw_i32_local_bias()
            && s32.query_len() == query_len
        {
            return score_striped_local_sw_i32_simd(
                s32,
                target_slice,
                &mut scratch.striped_h_i32,
                &mut scratch.striped_e_i32,
            );
        }
    }

    score_pass1_pssm_local_sw(pssm, target_slice, resolved_bias, scratch)
}

/// Cohesive parameter bundle for two-pass Local Smith–Waterman Gotoh alignment of a
/// [`QueryPssmProfile`] against a cluster centroid producing a lossless [`CentroidAlignment`].
#[derive(Copy, Clone, Debug)]
pub struct PssmLocalCentroidSpec<'a> {
    pub opts: PssmAlignmentOptions<'a>,
    pub min_score: i32,
    pub precomputed_comp_bias: Option<&'a [i8]>,
}

/// Aligns `query` using `pssm` against `centroid` via true two-pass Local Smith–Waterman Gotoh DP
/// with lazily hoisted `i16`/`i32` striped Pass-1 gating (`INV-SIMD-DP-I32-LONG-1`,
/// `INV-DP-SCORE-GATE-1`) and lossless local `SequenceDelta` reconstruction.
#[must_use]
pub fn align_pssm_local_sw_centroid(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    centroid: &[Residue],
    spec: PssmLocalCentroidSpec<'_>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    if pssm.len() != query.len() {
        return None;
    }
    let query_len = query.len().min(usize::from(u16::MAX));
    let centroid_len = centroid.len().min(usize::from(u16::MAX));
    if query_len == 0 || centroid_len == 0 {
        return None;
    }

    let resolved_bias: &[i8] = match spec.precomputed_comp_bias {
        Some(bias) => bias,
        None => match spec.opts.comp_bias {
            CompositionBiasMode::LocalSlidingWindow20 => pssm.local_comp_bias(),
            CompositionBiasMode::Disabled => &[],
        },
    };
    let ScoringMode::StandardBlosum62 = spec.opts.scoring_mode;
    let effective_min = spec.min_score.max(1);
    let pass1_score = score_pass1_pssm_local_sw_cached(pssm, centroid, resolved_bias, scratch);
    if pass1_score < effective_min {
        return None;
    }

    let peak = fill_pssm_local_sw_trace(pssm, centroid, resolved_bias, scratch);
    if peak.score < effective_min || peak.best_i == 0 || peak.best_j == 0 {
        return None;
    }

    let stride = centroid_len + 1;
    let trace_len = (query_len + 1) * stride;
    let query_slice = &query[..query_len];
    let centroid_slice = &centroid[..centroid_len];
    let cols = traceback_local_sw_to_cols(
        query_slice,
        centroid_slice,
        &scratch.trace[..trace_len],
        peak,
        stride,
    );
    let aln = finalize_centroid_alignment_from_cols(
        peak.score,
        query_slice,
        centroid_slice,
        cols,
        spec.opts.centroid_entropy_bins,
    );
    (aln.pct_id >= spec.opts.min_pct_id && aln.score >= effective_min).then_some(aln)
}

/// Aligns `query` using `pssm` against `scratch.target_aa` via true two-pass Local Smith–Waterman
/// Gotoh DP producing a lossless [`CentroidAlignment`].
#[must_use]
pub fn align_pssm_local_sw_scratch_target_centroid(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    spec: PssmLocalCentroidSpec<'_>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let res = align_pssm_local_sw_centroid(query, pssm, &target_aa, spec, scratch);
    scratch.target_aa = target_aa;
    res
}

/// Cohesive options for two-pass Local Smith-Waterman Gotoh alignment against a `QueryPssmProfile`.
#[derive(Copy, Clone, Debug)]
pub struct PssmLocalSwOptions<'a> {
    pub comp_bias: CompositionBiasMode,
    pub min_score: i32,
    pub precomputed_comp_bias: Option<&'a [i8]>,
    pub striped_pass1: Option<&'a StripedLocalSwPssmI16>,
}

/// Aligns `query` using `pssm` against `target` via two-pass Local Smith-Waterman Gotoh DP
/// with an exact Pass-1 `min_score` gate (`INV-DP-SCORE-GATE-1`, `INV-TEMPLATE-PSSM-P1D-PASS2`).
#[must_use]
pub fn align_pssm_local_sw_with_score_floor(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    target: &[Residue],
    opts: PssmLocalSwOptions<'_>,
    scratch: &mut AlignerScratch,
) -> Option<PssmLocalAlignment> {
    let query_len = query.len().min(usize::from(u16::MAX));
    let target_len = target.len().min(usize::from(u16::MAX));
    if query_len == 0 || target_len == 0 || pssm.len() != query.len() {
        return None;
    }
    let resolved_bias: &[i8] = match opts.precomputed_comp_bias {
        Some(bias) => bias,
        None => match opts.comp_bias {
            CompositionBiasMode::LocalSlidingWindow20 => pssm.local_comp_bias(),
            CompositionBiasMode::Disabled => &[],
        },
    };
    let effective_min = opts.min_score.max(1);
    let pass1_score = opts
        .striped_pass1
        .filter(|s| s.query_len() == query_len)
        .and_then(|s| s.score_target(&target[..target_len]))
        .unwrap_or_else(|| score_pass1_pssm_local_sw(pssm, target, resolved_bias, scratch));
    if pass1_score < effective_min {
        return None;
    }

    let peak = fill_pssm_local_sw_trace(pssm, target, resolved_bias, scratch);
    if peak.score < effective_min {
        return None;
    }
    let stride = target_len + 1;
    let trace_len = (query_len + 1) * stride;
    let (aligned_pairs, clipped_cigar) =
        traceback_joint_local_sw(&scratch.trace[..trace_len], peak, stride);
    let aligned_cols = aligned_pairs.len();
    if aligned_cols == 0 {
        return None;
    }
    let mut matches_1d = 0usize;
    for &(q_p, t_p) in &aligned_pairs {
        let q_aa = query[usize::from(q_p)];
        if q_aa != Residue::X && q_aa == target[usize::from(t_p)] {
            matches_1d += 1;
        }
    }
    let pct_id_aligned = (matches_1d * 100)
        .checked_div(aligned_cols)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
    let cov_query = (aligned_cols * 100)
        .checked_div(query_len)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
    let cov_target = (aligned_cols * 100)
        .checked_div(target_len)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
    let alignment = build_joint_local_cigar_alignment(
        &aligned_pairs,
        clipped_cigar,
        matches_1d,
        aligned_cols.saturating_sub(matches_1d),
    );
    Some(PssmLocalAlignment {
        score: peak.score,
        pct_id_aligned,
        cov_query,
        cov_target,
        alignment,
        aligned_pairs,
    })
}

/// Aligns `query` using `pssm` against `scratch.target_aa` via two-pass Local Smith-Waterman Gotoh
/// DP with an explicit `min_score` Pass-1 gate (`INV-TEMPLATE-PSSM-P1D-PASS2`).
#[must_use]
pub fn align_pssm_local_sw_scratch_target_with_score_floor(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    opts: PssmLocalSwOptions<'_>,
    scratch: &mut AlignerScratch,
) -> Option<PssmLocalAlignment> {
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let res = align_pssm_local_sw_with_score_floor(query, pssm, &target_aa, opts, scratch);
    scratch.target_aa = target_aa;
    res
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
        AlignerScratch, CompositionBiasMode, PssmAlignmentOptions, PssmSeedCentroid,
        QueryColGapPenalty, QueryPssmProfile, ScoringMode, align_pssm_to_centroid_with_score_floor,
        score_pass1_pssm_with_options,
    };
    use crate::blosum::{BLOSUM62_CONDITIONAL_PROBS, BLOSUM62_SCORES, BLOSUM62_UNGAPPED_LAMBDA};
    use crate::search::align_dp::align_query_to_centroid;
    use crate::types::Residue;

    #[test]
    fn probability_space_pseudocount_blending_satisfies_normalization_and_jensen_inequality() {
        let q_cond = &BLOSUM62_CONDITIONAL_PROBS;
        for (b, row) in q_cond.iter().enumerate() {
            let sum: f32 = row.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-5,
                "Conditional target distribution q(. | {b}) must sum to 1.0, got {sum}"
            );
        }

        // Exact 400/400 BLOSUM62 recovery at alpha = 0 (eff_obs = 1.0) under lambda_u = 0.3176
        for (b, &res) in Residue::ALL.iter().enumerate().take(20) {
            let mut single_obs = [0.0f32; Residue::COUNT];
            single_obs[b] = 1.0;
            let row = QueryPssmProfile::column_from_weighted_counts(res, &single_obs, 1.0);
            for a in 0..20 {
                assert_eq!(
                    row[a], BLOSUM62_SCORES[b][a],
                    "Single-sequence alpha=0 PSSM must recover BLOSUM62_SCORES[{b}][{a}] exactly"
                );
            }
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
        let mut poly_a_row = [-4i8; Residue::COUNT];
        poly_a_row[Residue::A.as_usize()] = 12;
        let mut extreme_rows = vec![poly_a_row; extreme_query.len()];
        extreme_rows[0][Residue::C.as_usize()] = i8::MIN;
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
                return BLOSUM62_UNGAPPED_LAMBDA;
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
                return BLOSUM62_UNGAPPED_LAMBDA;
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

        // 3. Degenerate cases (empty and all-negative) fall back to canonical BLOSUM62 lambda_u = 0.3176
        assert!((solve_ungapped_karlin_lambda(&[]) - BLOSUM62_UNGAPPED_LAMBDA).abs() < 1e-12);
        let all_neg = vec![[-4i8; Residue::COUNT]; 8];
        assert!((solve_ungapped_karlin_lambda(&all_neg) - BLOSUM62_UNGAPPED_LAMBDA).abs() < 1e-12);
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

    #[test]
    fn projected_members_dedup_post_dedup_centroid_weight_and_no_double_counting() {
        use super::{PssmProjectedMemberSlab, PssmProjectedRowMeta};

        let query = [
            Residue::M,
            Residue::K,
            Residue::V,
            Residue::L,
            Residue::I,
            Residue::F,
            Residue::A,
            Residue::G,
            Residue::D,
            Residue::E,
            Residue::R,
            Residue::H,
        ];
        // Cluster 0: huge cluster (M = 1024), identical to query at col 2 (V).
        let c0_aln = align_query_to_centroid(&query, &query);
        // Cluster 1: small diverse cluster (M = 1), W at col 2.
        let mut c1_seq = query;
        c1_seq[1] = Residue::R;
        c1_seq[2] = Residue::W;
        c1_seq[4] = Residue::V;
        c1_seq[6] = Residue::S;
        let c1_aln = align_query_to_centroid(&query, &c1_seq);

        let seeds = [
            PssmSeedCentroid {
                residues: &query,
                query_to_centroid: &c0_aln.query_to_centroid,
                pct_id_aligned: c0_aln.pct_id_aligned,
                member_count: 1024,
            },
            PssmSeedCentroid {
                residues: &c1_seq,
                query_to_centroid: &c1_aln.query_to_centroid,
                pct_id_aligned: c1_aln.pct_id_aligned,
                member_count: 1,
            },
        ];

        // 1. All sampled members of Cluster 0 project identically to Cluster 0's centroid ->
        //    dedup collapses them into the centroid, so Cluster 0 MUST retain its full M = 1024
        //    cluster weight (bit-identical to centroid-only `from_seed_centroids`).
        let mut identical_slab = Vec::new();
        let mut identical_meta = Vec::new();
        for _ in 0..4 {
            identical_slab.extend(query.iter().map(|r| r.as_u8()));
            identical_meta.push(PssmProjectedRowMeta {
                weight_member_count: 1,
                pct_id_aligned: 100,
                parent_seed_idx: Some(0),
            });
        }
        let pssm_centroid_only = QueryPssmProfile::from_seed_centroids(&query, &seeds);
        let pssm_collapsed = QueryPssmProfile::from_seeds_and_projected_members(
            &query,
            &seeds,
            PssmProjectedMemberSlab {
                aligned_aa: &identical_slab,
                row_meta: &identical_meta,
            },
        );
        assert_eq!(
            pssm_collapsed, pssm_centroid_only,
            "Collapsed identical members must preserve centroid's full member_count=1024 weight post-dedup"
        );
    }

    #[test]
    fn projected_members_dedup_normalizes_expanded_centroid_and_handles_edge_cases() {
        use super::{PssmProjectedMemberSlab, PssmProjectedRowMeta};

        let query = [
            Residue::M,
            Residue::K,
            Residue::V,
            Residue::L,
            Residue::I,
            Residue::F,
            Residue::A,
            Residue::G,
            Residue::D,
            Residue::E,
            Residue::R,
            Residue::H,
        ];
        let c0_aln = align_query_to_centroid(&query, &query);
        let mut c1_seq = query;
        c1_seq[1] = Residue::R;
        c1_seq[2] = Residue::W;
        c1_seq[4] = Residue::V;
        c1_seq[6] = Residue::S;
        let c1_aln = align_query_to_centroid(&query, &c1_seq);
        let seeds = [
            PssmSeedCentroid {
                residues: &query,
                query_to_centroid: &c0_aln.query_to_centroid,
                pct_id_aligned: c0_aln.pct_id_aligned,
                member_count: 1024,
            },
            PssmSeedCentroid {
                residues: &c1_seq,
                query_to_centroid: &c1_aln.query_to_centroid,
                pct_id_aligned: c1_aln.pct_id_aligned,
                member_count: 1,
            },
        ];

        // When a genuinely distinct member of Cluster 0 survives dedup, Cluster 0's centroid
        // weight normalizes to 1 (no double-counting M=1024 alongside its expanded members).
        let mut distinct_member: Vec<u8> = query.iter().map(|r| r.as_u8()).collect();
        distinct_member[2] = Residue::Y.as_u8();
        distinct_member[8] = Residue::N.as_u8();
        let mut slab_dup_a = Vec::new();
        slab_dup_a.extend_from_slice(&distinct_member);
        slab_dup_a.extend_from_slice(&distinct_member);
        let meta_dup_a = [
            PssmProjectedRowMeta {
                weight_member_count: 1,
                pct_id_aligned: 80,
                parent_seed_idx: Some(0),
            },
            PssmProjectedRowMeta {
                weight_member_count: 1,
                pct_id_aligned: 40,
                parent_seed_idx: Some(0),
            },
        ];
        // Reversed duplicate ordering must yield bit-identical PSSM (deterministic tie-break).
        let meta_dup_b = [meta_dup_a[1], meta_dup_a[0]];
        let pssm_a = QueryPssmProfile::from_seeds_and_projected_members(
            &query,
            &seeds,
            PssmProjectedMemberSlab {
                aligned_aa: &slab_dup_a,
                row_meta: &meta_dup_a,
            },
        );
        let pssm_b = QueryPssmProfile::from_seeds_and_projected_members(
            &query,
            &seeds,
            PssmProjectedMemberSlab {
                aligned_aa: &slab_dup_a,
                row_meta: &meta_dup_b,
            },
        );
        assert_eq!(pssm_a, pssm_b, "Duplicate ordering must be bit-identical");

        // Compare against explicit centroid member_count=1 + single distinct member (no double count).
        let seeds_norm = [
            PssmSeedCentroid {
                member_count: 1,
                ..seeds[0]
            },
            seeds[1],
        ];
        let pssm_no_double = QueryPssmProfile::from_seeds_and_projected_members(
            &query,
            &seeds_norm,
            PssmProjectedMemberSlab {
                aligned_aa: &distinct_member,
                row_meta: &[PssmProjectedRowMeta {
                    weight_member_count: 1,
                    pct_id_aligned: 80,
                    parent_seed_idx: Some(0),
                }],
            },
        );
        assert_eq!(
            pssm_a, pssm_no_double,
            "Expanded cluster centroid weight must normalize to 1 post-dedup (zero double-counting)"
        );
    }

    #[test]
    fn projected_members_ignores_all_gap_and_truncated_slabs() {
        use super::{PSSM_PROJECTED_GAP_BYTE, PssmProjectedMemberSlab, PssmProjectedRowMeta};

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
        let aln = align_query_to_centroid(&query, &query);
        let seeds = [PssmSeedCentroid {
            residues: &query,
            query_to_centroid: &aln.query_to_centroid,
            pct_id_aligned: aln.pct_id_aligned,
            member_count: 1024,
        }];
        let pssm_centroid_only = QueryPssmProfile::from_seed_centroids(&query, &seeds);
        let all_gap = vec![PSSM_PROJECTED_GAP_BYTE; query.len()];
        let pssm_gap_only = QueryPssmProfile::from_seeds_and_projected_members(
            &query,
            &seeds,
            PssmProjectedMemberSlab {
                aligned_aa: &all_gap,
                row_meta: &[
                    PssmProjectedRowMeta {
                        weight_member_count: 1,
                        pct_id_aligned: 50,
                        parent_seed_idx: Some(99),
                    },
                    PssmProjectedRowMeta {
                        weight_member_count: 1,
                        pct_id_aligned: 50,
                        parent_seed_idx: None,
                    },
                ],
            },
        );
        assert_eq!(pssm_gap_only, pssm_centroid_only);
    }

    #[test]
    fn projected_members_preserve_centroid_insert_loop_softening_and_member_deletions() {
        use super::{PSSM_PROJECTED_GAP_BYTE, PssmProjectedMemberSlab, PssmProjectedRowMeta};

        let query = [
            Residue::M,
            Residue::K,
            Residue::V,
            Residue::L,
            Residue::I,
            Residue::F,
            Residue::A,
            Residue::W,
            Residue::D,
            Residue::E,
            Residue::R,
            Residue::G,
        ];
        // Centroid with a 2-aa insertion (P, S) between query cols 4 (I) and 5 (F).
        let centroid_with_ins = [
            Residue::M,
            Residue::K,
            Residue::V,
            Residue::L,
            Residue::I,
            Residue::P,
            Residue::S,
            Residue::F,
            Residue::A,
            Residue::W,
            Residue::D,
            Residue::E,
            Residue::R,
            Residue::G,
        ];
        let aln = align_query_to_centroid(&query, &centroid_with_ins);
        let seeds = [PssmSeedCentroid {
            residues: &centroid_with_ins,
            query_to_centroid: &aln.query_to_centroid,
            pct_id_aligned: aln.pct_id_aligned,
            member_count: 64,
        }];
        let pssm_centroid_only = QueryPssmProfile::from_seed_centroids(&query, &seeds);
        let loop_col = (0..query.len())
            .find(|&qi| {
                pssm_centroid_only.col_gap_penalty(qi).gap_open
                    > QueryColGapPenalty::DEFAULT.gap_open
            })
            .expect("centroid DeltaOp::Insert must soften at least one loop anchor column");

        // Expand k = 8 distinct members (no deletions at loop_col, but internal deletion at col 8).
        let mut slab = Vec::new();
        let mut meta = Vec::new();
        for m in 0..8usize {
            let mut row: Vec<u8> = query.iter().map(|r| r.as_u8()).collect();
            row[1] = Residue::ALL[(m + 2) % 20].as_u8();
            row[8] = PSSM_PROJECTED_GAP_BYTE;
            slab.extend_from_slice(&row);
            meta.push(PssmProjectedRowMeta {
                weight_member_count: 1,
                pct_id_aligned: 75,
                parent_seed_idx: Some(0),
            });
        }

        let pssm_enriched = QueryPssmProfile::from_seeds_and_projected_members(
            &query,
            &seeds,
            PssmProjectedMemberSlab {
                aligned_aa: &slab,
                row_meta: &meta,
            },
        );
        assert!(
            pssm_enriched.col_gap_penalty(loop_col).gap_open > QueryColGapPenalty::DEFAULT.gap_open,
            "Expanding 8 members must NOT dilute centroid DeltaOp::Insert softening at col {loop_col}: got {:?}",
            pssm_enriched.col_gap_penalty(loop_col)
        );
        assert_eq!(
            pssm_enriched.col_gap_penalty(8),
            QueryColGapPenalty::DEFAULT,
            "Gappy .pvpack members must NOT spuriously soften centroid-anchored core gap penalties at col 8"
        );
    }

    #[test]
    fn projected_members_altschul_calibration_and_mean_diversity_gate() {
        use super::{PssmProjectedMemberSlab, PssmProjectedRowMeta};

        let query = [
            Residue::M,
            Residue::K,
            Residue::V,
            Residue::L,
            Residue::I,
            Residue::D,
            Residue::F,
            Residue::A,
            Residue::G,
            Residue::T,
            Residue::S,
            Residue::Y,
        ];
        let self_aln = align_query_to_centroid(&query, &query);
        let clone_seed = [PssmSeedCentroid {
            residues: &query,
            query_to_centroid: &self_aln.query_to_centroid,
            pct_id_aligned: 100,
            member_count: 1,
        }];
        assert!(
            (QueryPssmProfile::mean_centroid_column_diversity(&query, &clone_seed) - 1.0).abs()
                < 1e-6
        );
        assert!((QueryPssmProfile::mean_centroid_column_diversity(&query, &[]) - 1.0).abs() < 1e-6);

        // 100 identical projected member clones collapse to BLOSUM62 prior (alpha = 0).
        let prior = QueryPssmProfile::from_query_blosum62_prior(&query);
        let mut clone_slab = Vec::new();
        let mut clone_meta = Vec::new();
        for _ in 0..100 {
            clone_slab.extend(query.iter().map(|r| r.as_u8()));
            clone_meta.push(PssmProjectedRowMeta {
                weight_member_count: 1,
                pct_id_aligned: 100,
                parent_seed_idx: Some(0),
            });
        }
        let pssm_clones = QueryPssmProfile::from_seeds_and_projected_members(
            &query,
            &clone_seed,
            PssmProjectedMemberSlab {
                aligned_aa: &clone_slab,
                row_meta: &clone_meta,
            },
        );
        assert!(
            (pssm_clones.row(5)[Residue::D.as_usize()] - prior.row(5)[Residue::D.as_usize()]).abs()
                <= 1
        );

        // 20 diverse projected members conserving D at col 5 lift D's log-odds strictly above clones.
        let mut div_slab = Vec::new();
        let mut div_meta = Vec::new();
        for h in 0..20usize {
            let mut row: Vec<u8> = query.iter().map(|r| r.as_u8()).collect();
            for (pos, slot) in row.iter_mut().enumerate() {
                if pos != 5 && pos % 2 == 0 {
                    *slot = Residue::ALL[(pos + h) % 20].as_u8();
                }
            }
            div_slab.extend_from_slice(&row);
            div_meta.push(PssmProjectedRowMeta {
                weight_member_count: 1,
                pct_id_aligned: 55,
                parent_seed_idx: Some(0),
            });
        }
        let pssm_div = QueryPssmProfile::from_seeds_and_projected_members(
            &query,
            &clone_seed,
            PssmProjectedMemberSlab {
                aligned_aa: &div_slab,
                row_meta: &div_meta,
            },
        );
        assert!(
            pssm_div.row(5)[Residue::D.as_usize()] > pssm_clones.row(5)[Residue::D.as_usize()],
            "Diverse projected members conserving D must lift col 5 log-odds ({} vs {})",
            pssm_div.row(5)[Residue::D.as_usize()],
            pssm_clones.row(5)[Residue::D.as_usize()]
        );

        // Standalone non-empty members with empty seeds must also synthesize cleanly.
        let pssm_members_only = QueryPssmProfile::from_seeds_and_projected_members(
            &query,
            &[],
            PssmProjectedMemberSlab {
                aligned_aa: &div_slab,
                row_meta: &div_meta,
            },
        );
        assert!(
            pssm_members_only.row(5)[Residue::D.as_usize()] > prior.row(5)[Residue::D.as_usize()]
        );
    }

    #[test]
    fn min_raw_score_for_half_bits_is_exact_minimal_inverse_of_rescale() {
        let query = [Residue::A; 8];
        let mut pssm = QueryPssmProfile::from_query_blosum62_prior(&query);
        for q10 in (256u16..=1536u16).step_by(17) {
            pssm.score_scale_q10 = q10;
            assert_eq!(pssm.min_raw_score_for_half_bits(0), 0);
            assert_eq!(pssm.min_raw_score_for_half_bits(-5), 0);
            for target_half_bits in 1..=500 {
                let raw = pssm.min_raw_score_for_half_bits(target_half_bits);
                assert!(
                    raw >= 1,
                    "raw floor must be >= 1 for target_half_bits={target_half_bits}"
                );
                assert!(
                    pssm.rescale_score_to_half_bits(raw) >= target_half_bits,
                    "q10={q10} target={target_half_bits} raw={raw} rescaled={}",
                    pssm.rescale_score_to_half_bits(raw)
                );
                assert!(
                    pssm.rescale_score_to_half_bits(raw - 1) < target_half_bits,
                    "q10={q10} target={target_half_bits} raw-1={} must rescale below target, got {}",
                    raw - 1,
                    pssm.rescale_score_to_half_bits(raw - 1)
                );
            }
        }
    }

    #[test]
    fn striped_local_sw_pssm_i16_matches_scalar_pass1_bit_exactly() {
        use super::{
            PssmLocalSwOptions, StripedLocalSwPssmI16, align_pssm_local_sw_with_score_floor,
            score_pass1_pssm_local_sw,
        };

        let mut scratch = AlignerScratch::new();
        for &q_len in &[5usize, 15, 16, 17, 31, 32, 33, 64, 97, 130] {
            let query: Vec<Residue> = (0..q_len).map(|i| Residue::ALL[(i * 7 + 3) % 20]).collect();
            let mut diverse_seed = query.clone();
            for (i, slot) in diverse_seed.iter_mut().enumerate() {
                if i % 3 == 0 {
                    *slot = Residue::ALL[(i * 11 + 5) % 20];
                }
            }
            let aln_seed = align_query_to_centroid(&query, &diverse_seed);
            let seeds = [PssmSeedCentroid {
                residues: &diverse_seed,
                query_to_centroid: &aln_seed.query_to_centroid,
                pct_id_aligned: aln_seed.pct_id_aligned,
                member_count: 16,
            }];
            let pssm = QueryPssmProfile::from_seed_centroids(&query, &seeds);
            let comp_bias = pssm.local_comp_bias();
            let striped = StripedLocalSwPssmI16::try_new(&pssm, comp_bias)
                .expect("standard PSSM must build StripedLocalSwPssmI16");

            // Build target with N/C overhangs, interior deletion, interior insertion, and Residue::X.
            let mut target: Vec<Residue> = vec![Residue::G, Residue::S, Residue::A, Residue::T];
            for (idx, &r) in query.iter().enumerate() {
                if idx == q_len / 3 {
                    continue; // deletion in target
                }
                if idx == (2 * q_len) / 3 {
                    target.push(Residue::D);
                    target.push(Residue::E); // insertion in target
                }
                if idx % 5 == 0 {
                    target.push(Residue::ALL[(r.as_usize() + 1) % 20]);
                } else if idx == q_len / 2 {
                    target.push(Residue::X);
                } else {
                    target.push(r);
                }
            }
            target.extend_from_slice(&[Residue::K, Residue::P, Residue::Q, Residue::V]);

            let scalar_score = score_pass1_pssm_local_sw(&pssm, &target, comp_bias, &mut scratch);
            let striped_score = striped
                .score_target(&target)
                .expect("non-overflow target must return striped score");
            assert_eq!(
                striped_score, scalar_score,
                "StripedLocalSwPssmI16 drifted from scalar Local SW at q_len={q_len}"
            );

            let full_aln = align_pssm_local_sw_with_score_floor(
                &query,
                &pssm,
                &target,
                PssmLocalSwOptions {
                    comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                    min_score: 1,
                    precomputed_comp_bias: Some(comp_bias),
                    striped_pass1: Some(&striped),
                },
                &mut scratch,
            )
            .expect("local SW alignment must succeed");
            assert_eq!(full_aln.score, scalar_score);
        }
    }

    #[test]
    fn pssm_local_sw_clips_multidomain_overhangs_with_exact_cigar_and_x_guard() {
        use super::{PssmLocalSwOptions, align_pssm_local_sw_with_score_floor};

        let core_domain: Vec<Residue> = (0..45).map(|i| Residue::ALL[(i * 7 + 1) % 20]).collect();
        let mut query = vec![Residue::G; 15];
        query.extend_from_slice(&core_domain);
        query.extend_from_slice(&[Residue::S; 15]);

        let mut target = vec![Residue::P; 40];
        target.extend_from_slice(&core_domain);
        target.extend_from_slice(&[Residue::E; 40]);

        let pssm = QueryPssmProfile::from_query_blosum62_prior(&query);
        let mut scratch = AlignerScratch::new();
        let local = align_pssm_local_sw_with_score_floor(
            &query,
            &pssm,
            &target,
            PssmLocalSwOptions {
                comp_bias: CompositionBiasMode::Disabled,
                min_score: 1,
                precomputed_comp_bias: Some(&[]),
                striped_pass1: None,
            },
            &mut scratch,
        )
        .expect("local SW must recover shared core domain");
        let semiglobal = align_pssm_to_centroid_with_score_floor(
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
        .expect("semi-global alignment");
        assert!(
            local.score > semiglobal.score,
            "Local SW ({}) must strictly outperform semi-global ({}) when both query and target have unaligned overhangs",
            local.score,
            semiglobal.score
        );
        let lca = local.alignment.expect("exact local CIGAR");
        assert_eq!(lca.matches_1d, 45);
        assert_eq!(lca.aln_len.get() as usize, local.aligned_pairs.len());
        assert_eq!(lca.query_span.start_1based(), 16);
        assert_eq!(lca.query_span.end_1based(), 60);
        assert_eq!(lca.target_span.start_1based(), 41);
        assert_eq!(lca.target_span.end_1based(), 85);

        // X == X exclusion (INV-W1A-X-GUARD-3LAYER-2)
        let poly_x = vec![Residue::X; 30];
        let pssm_x = QueryPssmProfile::from_query_blosum62_prior(&poly_x);
        assert!(
            align_pssm_local_sw_with_score_floor(
                &poly_x,
                &pssm_x,
                &poly_x,
                PssmLocalSwOptions {
                    comp_bias: CompositionBiasMode::Disabled,
                    min_score: 1,
                    precomputed_comp_bias: Some(&[]),
                    striped_pass1: None,
                },
                &mut scratch,
            )
            .is_none(),
            "Poly-X self-alignment must score <= 0 and be rejected by Local SW"
        );
    }

    #[test]
    fn score_pass1_pssm_i32_simd_matches_full_traceback_above_1024aa() {
        let mut scratch = AlignerScratch::new();
        let make_seq = |len: usize, seed: usize| -> Vec<Residue> {
            (0..len)
                .map(|i| Residue::ALL[(i * 11 + seed * 23 + (i >> 3)) % 20])
                .collect()
        };
        for &(q_len, c_len) in &[(1_025usize, 1_025usize), (2_048, 257), (3_144, 129)] {
            let query = make_seq(q_len, 5);
            let mut target = make_seq(c_len, 9);
            let shared = q_len.min(c_len).min(110);
            target[5..5 + shared].copy_from_slice(&query[40..40 + shared]);
            target[12] = Residue::X;
            target[13] = Residue::U;

            let mut pssm = QueryPssmProfile::from_query_blosum62_prior(&query);
            for (idx, cg) in pssm.col_gaps.iter_mut().enumerate() {
                if idx % 7 == 0 {
                    *cg = QueryColGapPenalty {
                        gap_open: -14,
                        gap_ext: -2,
                    };
                }
            }

            let full_unbiased = super::align_pssm_with_trace_into_scratch_with_options(
                &query,
                &pssm,
                &target,
                Some(&[]),
                &mut scratch,
            );
            let p1_unbiased =
                score_pass1_pssm_with_options(&query, &pssm, &target, Some(&[]), &mut scratch);
            assert_eq!(
                p1_unbiased, full_unbiased.score,
                "unbiased PSSM Pass-1 i32 SIMD drift at ({q_len}, {c_len})"
            );

            let bias = pssm.local_comp_bias().to_vec();
            let full_biased = super::align_pssm_with_trace_into_scratch_with_options(
                &query,
                &pssm,
                &target,
                Some(&bias),
                &mut scratch,
            );
            let p1_biased =
                score_pass1_pssm_with_options(&query, &pssm, &target, Some(&bias), &mut scratch);
            assert_eq!(
                p1_biased, full_biased.score,
                "biased PSSM Pass-1 i32 SIMD drift at ({q_len}, {c_len})"
            );

            // Custom bias distinct from `pssm.local_comp_bias()` exercises `score_uniform_i32_matrix_simd`
            let custom_bias: Vec<i8> = (0..q_len)
                .map(|i| if i % 3 == 0 { -2 } else { 1 })
                .collect();
            let full_custom = super::align_pssm_with_trace_into_scratch_with_options(
                &query,
                &pssm,
                &target,
                Some(&custom_bias),
                &mut scratch,
            );
            let p1_custom = score_pass1_pssm_with_options(
                &query,
                &pssm,
                &target,
                Some(&custom_bias),
                &mut scratch,
            );
            assert_eq!(
                p1_custom, full_custom.score,
                "custom-biased PSSM Pass-1 i32 SIMD drift at ({q_len}, {c_len})"
            );
        }
    }

    #[test]
    fn test_profile_local_comp_bias_matches_blosum62_prior_and_bounds() {
        use super::{
            BLOSUM62_BG_PERMIL, BLOSUM62_BG_PROBS, compute_profile_local_composition_bias,
        };
        use crate::search::stats::compute_local_composition_bias;

        for a in 0..20 {
            let permil_f = (BLOSUM62_BG_PERMIL[a] as f32) * 0.001;
            assert!((permil_f - BLOSUM62_BG_PROBS[a]).abs() < 1e-6);
        }

        // When rows[j] == BLOSUM62_SCORES[query[j]], every canonical BLOSUM62 diagonal is >= 4
        // (>= MIN_CONSENSUS_PROFILE_SCORE = 3), so profile bias agrees bit-for-bit with
        // single-sequence compute_local_composition_bias across stack (<=512) and heap (>512) paths.
        let mut mixed_short: Vec<Residue> =
            (0..40).map(|i| Residue::ALL[(i * 7 + 3) % 20]).collect();
        mixed_short.extend(std::iter::repeat_n(Residue::E, 24));
        mixed_short.extend(std::iter::repeat_n(Residue::X, 6));
        mixed_short.extend(std::iter::repeat_n(Residue::Q, 20));
        let mut mixed_long = Vec::with_capacity(600);
        for _ in 0..7 {
            for &r in &mixed_short {
                if mixed_long.len() < 600 {
                    mixed_long.push(r);
                }
            }
        }
        for seq in [&mixed_short, &mixed_long] {
            let pssm = QueryPssmProfile::from_query_blosum62_prior(seq);
            let mut single_bias = Vec::new();
            compute_local_composition_bias(seq, &mut single_bias);
            assert_eq!(pssm.local_comp_bias(), single_bias.as_slice());
        }

        // Variable/flat loop columns (1 <= max_score <= 2) must contribute 0 excess rather than
        // collapsing onto tie-broken L/A/G homopolymer spikes.
        let mut flat_row = [-1i8; Residue::COUNT];
        flat_row[Residue::L.as_usize()] = 2;
        flat_row[Residue::A.as_usize()] = 2;
        flat_row[Residue::G.as_usize()] = 2;
        let flat_rows = vec![flat_row; 30];
        let mut flat_bias = Vec::new();
        compute_profile_local_composition_bias(&flat_rows, &mut flat_bias);
        assert_eq!(flat_bias, vec![0i8; 30]);

        // Extreme i8 boundary safety (i8::MIN / i8::MAX) + degenerate empty/singleton inputs.
        let mut extreme = Vec::new();
        compute_profile_local_composition_bias(&[], &mut extreme);
        assert!(extreme.is_empty());
        compute_profile_local_composition_bias(&[BLOSUM62_SCORES[0]], &mut extreme);
        assert_eq!(extreme, vec![0]);
        let mut extreme_rows = vec![[i8::MIN; Residue::COUNT]; 24];
        for r in &mut extreme_rows {
            r[Residue::W.as_usize()] = i8::MAX;
        }
        compute_profile_local_composition_bias(&extreme_rows, &mut extreme);
        assert_eq!(extreme.len(), 24);
        assert!(extreme.iter().all(|&b| (-6..=0).contains(&b)));
        assert_eq!(extreme[12], -6);
    }

    #[test]
    fn test_profile_local_comp_bias_diverged_family_and_low_complexity_profiles() {
        use crate::search::stats::compute_local_composition_bias;

        // Diverged conserved family profile on a poly-E query must NOT be mis-penalized.
        let poly_e_query = vec![Residue::E; 40];
        let diverse_rows: Vec<[i8; Residue::COUNT]> = (0..40)
            .map(|i| BLOSUM62_SCORES[Residue::ALL[(i * 7 + 1) % 20].as_usize()])
            .collect();
        let diverse_pssm = QueryPssmProfile::from_rows_and_gaps(
            &poly_e_query,
            diverse_rows,
            vec![QueryColGapPenalty::DEFAULT; 40],
        );
        let mut single_poly_e = Vec::new();
        compute_local_composition_bias(&poly_e_query, &mut single_poly_e);
        assert!(single_poly_e[20] <= -4);
        assert_eq!(diverse_pssm.local_comp_bias()[20], 0);

        // Conserved W column embedded in an E-rich flanking profile must NOT be mis-penalized.
        let mut e_flank_w_core = vec![BLOSUM62_SCORES[Residue::E.as_usize()]; 40];
        e_flank_w_core[20] = BLOSUM62_SCORES[Residue::W.as_usize()];
        let w_core_pssm = QueryPssmProfile::from_rows_and_gaps(
            &poly_e_query,
            e_flank_w_core,
            vec![QueryColGapPenalty::DEFAULT; 40],
        );
        assert_eq!(w_core_pssm.local_comp_bias()[20], 0);
        assert!(w_core_pssm.local_comp_bias()[10] <= -2);

        // Genuine poly-Q low-complexity profile on a globular query IS penalized cleanly in [-6, 0].
        let globular_query: Vec<Residue> =
            (0..32).map(|i| Residue::ALL[(i * 5 + 2) % 20]).collect();
        let mut conserved_q_row = [-4i8; Residue::COUNT];
        conserved_q_row[Residue::Q.as_usize()] = 8;
        let poly_q_rows = vec![conserved_q_row; 32];
        let poly_q_pssm = QueryPssmProfile::from_rows_and_gaps(
            &globular_query,
            poly_q_rows,
            vec![QueryColGapPenalty::DEFAULT; 32],
        );
        assert!(
            poly_q_pssm
                .local_comp_bias()
                .iter()
                .all(|&b| (-6..=0).contains(&b))
        );
        assert!(poly_q_pssm.local_comp_bias()[16] <= -5);
    }

    #[test]
    fn test_pssm_gap_lambda_ncbi_table_concavity_and_uniform_exactness() {
        use super::{
            BLOSUM62_GAPPED_LAMBDA_7_1_CONT, BLOSUM62_GAPPED_LAMBDA_8_1_CONT,
            BLOSUM62_GAPPED_LAMBDA_9_1, BLOSUM62_GAPPED_LAMBDA_10_1, BLOSUM62_GAPPED_LAMBDA_11_1,
            col_gap_lambda_ratio, compute_gap_lambda_attenuation, compute_pssm_score_scale_q10,
        };

        let lambdas = [
            BLOSUM62_GAPPED_LAMBDA_11_1,
            BLOSUM62_GAPPED_LAMBDA_10_1,
            BLOSUM62_GAPPED_LAMBDA_9_1,
            BLOSUM62_GAPPED_LAMBDA_8_1_CONT,
            BLOSUM62_GAPPED_LAMBDA_7_1_CONT,
        ];
        for w in lambdas.windows(2) {
            assert!(w[1] < w[0]);
        }
        for w in lambdas.windows(3) {
            assert!((w[2] - w[1]) <= (w[1] - w[0]) + 1e-12);
        }

        let query: Vec<Residue> = (0..40).map(|i| Residue::ALL[(i * 7 + 3) % 20]).collect();
        let b62_rows: Vec<[i8; Residue::COUNT]> = query
            .iter()
            .map(|&q| BLOSUM62_SCORES[q.as_usize()])
            .collect();
        let default_gaps = vec![QueryColGapPenalty::DEFAULT; 40];
        let tight_gaps = vec![
            QueryColGapPenalty {
                gap_open: -14,
                gap_ext: -2,
            };
            40
        ];
        assert_eq!(
            compute_gap_lambda_attenuation(40, &default_gaps).to_bits(),
            1.0f64.to_bits()
        );
        assert_eq!(
            compute_gap_lambda_attenuation(40, &tight_gaps).to_bits(),
            1.0f64.to_bits()
        );
        assert_eq!(
            compute_pssm_score_scale_q10(&query, &b62_rows, &default_gaps),
            1024
        );
        assert_eq!(
            compute_pssm_score_scale_q10(&query, &b62_rows, &tight_gaps),
            1024
        );

        for &(open, expected_lam, expected_q10) in &[
            (-11i8, BLOSUM62_GAPPED_LAMBDA_11_1, 1024u16),
            (-10, BLOSUM62_GAPPED_LAMBDA_10_1, 932),
            (-9, BLOSUM62_GAPPED_LAMBDA_9_1, 790),
            (-8, BLOSUM62_GAPPED_LAMBDA_8_1_CONT, 648),
            (-7, BLOSUM62_GAPPED_LAMBDA_7_1_CONT, 506),
            (-4, BLOSUM62_GAPPED_LAMBDA_7_1_CONT, 506),
        ] {
            let gaps = vec![
                QueryColGapPenalty {
                    gap_open: open,
                    gap_ext: -1,
                };
                40
            ];
            let expected_ratio = expected_lam / BLOSUM62_GAPPED_LAMBDA_11_1;
            assert!((compute_gap_lambda_attenuation(40, &gaps) - expected_ratio).abs() < 1e-12);
            assert!((col_gap_lambda_ratio(gaps[0]) - expected_ratio).abs() < 1e-12);
            assert_eq!(
                compute_pssm_score_scale_q10(&query, &b62_rows, &gaps),
                expected_q10
            );
        }
    }

    #[test]
    fn test_pssm_gap_lambda_monotonicity_and_rescale_inverse() {
        use super::{compute_gap_lambda_attenuation, compute_pssm_score_scale_q10};

        let query: Vec<Residue> = (0..40).map(|i| Residue::ALL[(i * 7 + 3) % 20]).collect();
        let b62_rows: Vec<[i8; Residue::COUNT]> = query
            .iter()
            .map(|&q| BLOSUM62_SCORES[q.as_usize()])
            .collect();
        let mut prev_gamma = 1.0f64;
        let mut prev_q10 = 1024u16;
        for n_soft in [0usize, 4, 10, 20, 30, 40] {
            let mut gaps = vec![QueryColGapPenalty::DEFAULT; 40];
            for g in &mut gaps[..n_soft] {
                g.gap_open = -9;
            }
            let gamma = compute_gap_lambda_attenuation(40, &gaps);
            let q10 = compute_pssm_score_scale_q10(&query, &b62_rows, &gaps);
            assert!(gamma <= prev_gamma);
            assert!(q10 <= prev_q10);
            if n_soft > 0 {
                assert!(gamma < 1.0);
                assert!(q10 < 1024);
            }
            prev_gamma = gamma;
            prev_q10 = q10;

            let pssm = QueryPssmProfile::from_rows_and_gaps(&query, b62_rows.clone(), gaps);
            for target_hb in [1, 10, 50, 120, 300] {
                let raw = pssm.min_raw_score_for_half_bits(target_hb);
                assert!(pssm.rescale_score_to_half_bits(raw) >= target_hb);
                assert!(pssm.rescale_score_to_half_bits(raw - 1) < target_hb);
            }
        }
    }

    #[test]
    fn local_sw_pssm_multi_domain_partial_homolog_stops_cleanly_at_domain_boundaries() {
        use super::{PssmLocalCentroidSpec, align_pssm_local_sw_centroid};
        use crate::delta::{decode_sequence, transcode_to_a3m};

        // Query = [Domain A (40 aa) | Domain B (40 aa)]
        let dom_a: Vec<Residue> = "MKWVTFISLLFLFSSAYSRGVFRRDAEHKSEVAHRFKDLG"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("valid"))
            .collect();
        let dom_b: Vec<Residue> = "CPQWRTYHNMKDFGLVASTIWYQCPQWRTYHNMKDFGLVA"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("valid"))
            .collect();
        let mut query = dom_a.clone();
        query.extend_from_slice(&dom_b);

        // Target = [Unrelated X (30 aa) | Domain A (40 aa) | Unrelated Y (30 aa)]
        let unrel_x = vec![Residue::P; 30];
        let unrel_y = vec![Residue::E; 30];
        let mut target = unrel_x;
        target.extend_from_slice(&dom_a);
        target.extend_from_slice(&unrel_y);

        let pssm = QueryPssmProfile::from_query_blosum62_prior(&query);
        let mut scratch = AlignerScratch::new();
        let aln = align_pssm_local_sw_centroid(
            &query,
            &pssm,
            &target,
            PssmLocalCentroidSpec {
                opts: PssmAlignmentOptions {
                    min_pct_id: 30,
                    comp_bias: CompositionBiasMode::Disabled,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: None,
                },
                min_score: 1,
                precomputed_comp_bias: None,
            },
            &mut scratch,
        )
        .expect("local SW must align Domain A");

        let lca = aln.alignment.as_ref().expect("local CIGAR");
        assert_eq!(lca.query_span.start_1based(), 1);
        assert_eq!(lca.query_span.end_1based(), 40);
        assert_eq!(lca.target_span.start_1based(), 31);
        assert_eq!(lca.target_span.end_1based(), 70);
        assert_eq!(lca.cigar, "40M");
        assert_eq!(aln.pct_id_aligned, 100);
        assert_eq!(aln.cov_query, 50);
        assert_eq!(aln.cov_target, 40);

        let decoded = decode_sequence(&query, &aln.query_to_centroid).expect("lossless decode");
        assert_eq!(decoded, target);

        let a3m = transcode_to_a3m(&query, &aln.query_to_centroid).expect("a3m");
        let uppercase_and_gaps: Vec<u8> = a3m
            .iter()
            .copied()
            .filter(|b| !b.is_ascii_lowercase())
            .collect();
        assert_eq!(uppercase_and_gaps.len(), query.len());
        assert!(uppercase_and_gaps[40..].iter().all(|&b| b == b'-'));
    }

    fn assert_pssm_local_sw_parity_for_mode(
        query: &[Residue],
        pssm: &QueryPssmProfile,
        target: &[Residue],
        comp_bias: CompositionBiasMode,
        scratch: &mut AlignerScratch,
    ) {
        use super::{
            PssmLocalCentroidSpec, align_pssm_local_sw_centroid, fill_pssm_local_sw_trace_scalar,
            score_pass1_pssm_local_sw,
        };
        use crate::simd::{
            score_striped_local_sw_i32_scalar, score_striped_local_sw_i32_simd,
            try_fill_local_sw_1d_trace_simd,
        };

        let (q_len, t_len) = (query.len(), target.len());
        let bias: &[i8] = match comp_bias {
            CompositionBiasMode::Disabled => &[],
            CompositionBiasMode::LocalSlidingWindow20 => pssm.local_comp_bias(),
        };
        let scalar_p1 = score_pass1_pssm_local_sw(pssm, target, bias, scratch);
        let striped_i16 = match comp_bias {
            CompositionBiasMode::Disabled => pssm.striped_local_sw_unbiased(),
            CompositionBiasMode::LocalSlidingWindow20 => pssm.striped_local_sw_local_bias(),
        };
        if let Some(s16) = striped_i16 {
            assert_eq!(s16.score_target(target), Some(scalar_p1));
        }
        let striped_i32 = match comp_bias {
            CompositionBiasMode::Disabled => pssm.striped_local_sw_i32_unbiased(),
            CompositionBiasMode::LocalSlidingWindow20 => pssm.striped_local_sw_i32_local_bias(),
        }
        .expect("striped i32 profile");
        assert_eq!(
            score_striped_local_sw_i32_simd(
                striped_i32,
                target,
                &mut scratch.striped_h_i32,
                &mut scratch.striped_e_i32,
            ),
            scalar_p1
        );
        assert_eq!(
            score_striped_local_sw_i32_scalar(
                striped_i32,
                target,
                &mut scratch.striped_h_i32,
                &mut scratch.striped_e_i32,
            ),
            scalar_p1
        );

        let scalar_peak = fill_pssm_local_sw_trace_scalar(pssm, target, bias, scratch);
        let scalar_trace = scratch.trace[..(q_len + 1) * (t_len + 1)].to_vec();
        assert_eq!(scalar_peak.score, scalar_p1);

        let simd_rows = match comp_bias {
            CompositionBiasMode::Disabled => pssm.simd_rows_unbiased(),
            CompositionBiasMode::LocalSlidingWindow20 => pssm.simd_rows_local_bias(),
        };
        if let Some(simd_peak) = try_fill_local_sw_1d_trace_simd(
            simd_rows,
            target,
            &mut scratch.h_row_i16,
            &mut scratch.f_row_i16,
            &mut scratch.trace,
        ) {
            assert_eq!(simd_peak.score, scalar_peak.score);
            assert_eq!(simd_peak.best_i, scalar_peak.best_i);
            assert_eq!(simd_peak.best_j, scalar_peak.best_j);
            assert_eq!(
                scratch.trace[..(q_len + 1) * (t_len + 1)],
                scalar_trace,
                "SIMD 1D local SW trace must match scalar byte-for-byte"
            );
        }

        let aln = align_pssm_local_sw_centroid(
            query,
            pssm,
            target,
            PssmLocalCentroidSpec {
                opts: PssmAlignmentOptions {
                    min_pct_id: 0,
                    comp_bias,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: None,
                },
                min_score: 1,
                precomputed_comp_bias: None,
            },
            scratch,
        )
        .expect("positive local alignment");
        assert_eq!(aln.score, scalar_p1);
    }

    #[test]
    fn local_sw_pssm_cross_tier_parity_variable_gaps() {
        let mut scratch = AlignerScratch::new();
        for &(q_len, t_len) in &[(7usize, 11usize), (37, 53), (128, 97), (1_050, 96)] {
            let query: Vec<Residue> = (0..q_len)
                .map(|i| Residue::ALL[(i * 11 + 3) % 20])
                .collect();
            let mut target: Vec<Residue> = (0..t_len)
                .map(|i| Residue::ALL[(i * 13 + 5) % 20])
                .collect();
            let shared = q_len.min(t_len).min(45);
            let q_off = q_len / 4;
            let t_off = t_len / 5;
            if q_off + shared <= q_len && t_off + shared <= t_len {
                target[t_off..t_off + shared].copy_from_slice(&query[q_off..q_off + shared]);
            }
            let rows: Vec<[i8; Residue::COUNT]> = query
                .iter()
                .map(|&r| BLOSUM62_SCORES[r.as_usize()])
                .collect();
            let col_gaps: Vec<QueryColGapPenalty> = (0..q_len)
                .map(|i| QueryColGapPenalty {
                    gap_open: if i % 7 == 0 {
                        -7
                    } else if i % 5 == 0 {
                        -13
                    } else {
                        -11
                    },
                    gap_ext: if i % 9 == 0 { -2 } else { -1 },
                })
                .collect();
            let pssm = QueryPssmProfile::from_rows_and_gaps(&query, rows, col_gaps);

            for comp_bias in [
                CompositionBiasMode::Disabled,
                CompositionBiasMode::LocalSlidingWindow20,
            ] {
                assert_pssm_local_sw_parity_for_mode(
                    &query,
                    &pssm,
                    &target,
                    comp_bias,
                    &mut scratch,
                );
            }
        }
    }

    #[test]
    fn local_sw_pssm_overflow_gap_guard_and_x_masking() {
        use super::{PssmLocalCentroidSpec, align_pssm_local_sw_centroid};
        use crate::simd::{PrecomputedSimdRowI16, can_use_local_sw_1d_i16_trace_simd};

        let mut scratch = AlignerScratch::new();
        // Forced i16 saturation (>= 30,000) fallback to exact i32
        let sat_q = vec![Residue::W; 400];
        let sat_rows = vec![[100i8; Residue::COUNT]; 400];
        let sat_gaps = vec![QueryColGapPenalty::DEFAULT; 400];
        let sat_pssm = QueryPssmProfile::from_rows_and_gaps(&sat_q, sat_rows, sat_gaps);
        let sat_s16 = sat_pssm.striped_local_sw_unbiased().expect("<= 1024");
        assert!(
            sat_s16.score_target(&sat_q).is_none(),
            "must trigger i16 overflow guard"
        );
        let sat_aln = align_pssm_local_sw_centroid(
            &sat_q,
            &sat_pssm,
            &sat_q,
            PssmLocalCentroidSpec {
                opts: PssmAlignmentOptions {
                    min_pct_id: 0,
                    comp_bias: CompositionBiasMode::Disabled,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: None,
                },
                min_score: 1,
                precomputed_comp_bias: None,
            },
            &mut scratch,
        )
        .expect("fallback i32 alignment");
        assert_eq!(sat_aln.score, 40_000);

        // Positive gap_open must reject Kogge-Stone SIMD trace path
        let bad_gap_row = PrecomputedSimdRowI16::from_row(&BLOSUM62_SCORES[0], 0, 2, -5);
        assert!(!can_use_local_sw_1d_i16_trace_simd(&[bad_gap_row; 16], 32));

        // Residue::X guard (INV-W1A-X-GUARD-3LAYER-2): poly-X yields None (score 0)
        let poly_x = vec![Residue::X; 24];
        let x_pssm = QueryPssmProfile::from_query_blosum62_prior(&poly_x);
        assert!(
            align_pssm_local_sw_centroid(
                &poly_x,
                &x_pssm,
                &poly_x,
                PssmLocalCentroidSpec {
                    opts: PssmAlignmentOptions {
                        min_pct_id: 0,
                        comp_bias: CompositionBiasMode::Disabled,
                        scoring_mode: ScoringMode::StandardBlosum62,
                        centroid_entropy_bins: None,
                    },
                    min_score: 1,
                    precomputed_comp_bias: None,
                },
                &mut scratch,
            )
            .is_none()
        );
    }

    #[test]
    fn projected_seed_msa_excludes_terminal_target_overhangs_from_indels_and_gamma_gap() {
        use super::{PssmLocalCentroidSpec, align_pssm_local_sw_centroid};

        // Query = [Domain A (40 aa) | Domain B (40 aa)]
        let dom_a: Vec<Residue> = "MKWVTFISLLFLFSSAYSRGVFRRDAEHKSEVAHRFKDLG"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("valid"))
            .collect();
        let dom_b: Vec<Residue> = "CPQWRTYHNMKDFGLVASTIWYQCPQWRTYHNMKDFGLVA"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("valid"))
            .collect();
        let mut query = dom_a.clone();
        query.extend_from_slice(&dom_b);

        // Seed 1: pure Domain A aligned to query[0..40] (zero target overhang)
        let core_aln = align_query_to_centroid(&query, &dom_a);
        // Seed 2: [Unrelated X (25 aa) | Domain A (40 aa) | Unrelated Y (25 aa)] aligned by Local SW
        let mut extended = vec![Residue::P; 25];
        extended.extend_from_slice(&dom_a);
        extended.extend_from_slice(&[Residue::E; 25]);
        let prior = QueryPssmProfile::from_query_blosum62_prior(&query);
        let mut scratch = AlignerScratch::new();
        let local_aln = align_pssm_local_sw_centroid(
            &query,
            &prior,
            &extended,
            PssmLocalCentroidSpec {
                opts: PssmAlignmentOptions {
                    min_pct_id: 0,
                    comp_bias: CompositionBiasMode::Disabled,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: None,
                },
                min_score: 1,
                precomputed_comp_bias: None,
            },
            &mut scratch,
        )
        .expect("local SW seed");

        let core_seeds = vec![
            PssmSeedCentroid {
                residues: &dom_a,
                query_to_centroid: &core_aln.query_to_centroid,
                pct_id_aligned: 100,
                member_count: 10,
            };
            4
        ];
        let ext_seeds = vec![
            PssmSeedCentroid {
                residues: &extended,
                query_to_centroid: &local_aln.query_to_centroid,
                pct_id_aligned: 100,
                member_count: 10,
            };
            4
        ];
        let pssm_core = QueryPssmProfile::from_seed_centroids(&query, &core_seeds);
        let pssm_ext = QueryPssmProfile::from_seed_centroids(&query, &ext_seeds);

        assert_eq!(pssm_ext.col_gaps, pssm_core.col_gaps);
        assert_eq!(pssm_ext.score_scale_q10, pssm_core.score_scale_q10);
    }

    #[test]
    fn local_sw_pssm_prefix_subslice_comp_bias_bypasses_full_cache() {
        use super::{
            PssmLocalCentroidSpec, align_pssm_local_sw_centroid, score_pass1_pssm_local_sw,
        };
        let query = vec![Residue::E; 40];
        let pssm = QueryPssmProfile::from_query_blosum62_prior(&query);
        let full_bias = pssm.local_comp_bias();
        assert!(
            full_bias[20..].iter().any(|&b| b < 0),
            "poly-E suffix must have strictly negative local_comp_bias"
        );
        let prefix_bias = &full_bias[..10];
        let mut scratch = AlignerScratch::new();
        let expected = score_pass1_pssm_local_sw(&pssm, &query, prefix_bias, &mut scratch);
        let full_expected = score_pass1_pssm_local_sw(&pssm, &query, full_bias, &mut scratch);
        assert!(
            expected > full_expected,
            "zero-padded prefix subslice must score strictly higher than full poly-E bias"
        );
        let aln = align_pssm_local_sw_centroid(
            &query,
            &pssm,
            &query,
            PssmLocalCentroidSpec {
                opts: PssmAlignmentOptions {
                    min_pct_id: 0,
                    comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: None,
                },
                min_score: 1,
                precomputed_comp_bias: Some(prefix_bias),
            },
            &mut scratch,
        )
        .expect("prefix subslice Local SW alignment");
        assert_eq!(aln.score, expected);
    }
}
