//! Position-Specific Scoring Matrix (`QueryPssmProfile`) Synthesis & Gotoh Affine-Gap Aligner
//! (`pvault_core::search::align_dp::pssm_dp`).

#[cfg(test)]
use super::dp_driver::fill_local_sw_trace_scalar;
use super::dp_driver::{
    LocalSwCentroidDriverSpec, LocalSwTargetRescoreSpec, Pass1GateMode, PrecomputedRowReuse,
    align_local_sw_centroid, align_with_trace_into_scratch_with_options as align_rows_with_trace,
    rescore_and_fill_local_sw_trace, score_pass1_local_sw, score_pass1_with_options,
};
#[cfg(test)]
use super::joint_3di_dp::LocalSwPeak;
use super::joint_3di_dp::{build_joint_local_cigar_alignment, traceback_joint_local_sw};
use super::{
    AlignerScratch, CentroidAlignment, GAP_EXTEND_I16, GAP_OPEN_I16, LocalCigarAlignment,
    align_query_to_centroid_with_options, empty_centroid_alignment,
};
use crate::blosum::{
    BLOSUM62_BG_PER_100K, BLOSUM62_BG_PERMIL, BLOSUM62_BG_PROBS, BLOSUM62_CONDITIONAL_PROBS,
    BLOSUM62_GAPPED_LAMBDA_11_1, BLOSUM62_SCORES, BLOSUM62_UNGAPPED_LAMBDA,
};
use crate::search::stats::{
    AltschulEdgeCorrection, CalibratedKaModel, CompositionBiasMode, KarlinAltschulParams,
    ScoringMode, TargetCompBiasMode, min_raw_score_for_e_value_with_model,
};
use crate::simd::{
    PrecomputedSimdRowI16, StripedLocalSwProfileI32, StripedProfileI32, StripedPssmProfileI16,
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
    crate::hash::Fnv1a64::hash_bytes(row)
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

    #[inline]
    fn record_interior_indel_op(
        op: &DeltaOp,
        q_pos: usize,
        q_len: usize,
        delete_events: &mut [u16],
        insert_events: &mut [u16],
    ) {
        match op {
            DeltaOp::Insert { residues } if q_len > 0 && !residues.is_empty() => {
                // An interior target insertion immediately follows `q_prev = q_pos - 1`
                // (matching Gotoh DP and `score_a3m_row_gotoh_with_bias`), counted strictly once.
                let q_prev = q_pos.saturating_sub(1).min(q_len - 1);
                insert_events[q_prev] = insert_events[q_prev].saturating_add(1);
            }
            DeltaOp::Delete { len } => {
                let n = usize::from(len.get());
                for offset in 0..n {
                    let qi = q_pos.saturating_add(offset);
                    if let Some(slot) = delete_events.get_mut(qi) {
                        *slot = slot.saturating_add(1);
                    }
                }
            }
            DeltaOp::Match { .. } | DeltaOp::Substitute { .. } | DeltaOp::Insert { .. } => {}
        }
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
                    if is_interior && let Some((ref mut del_ev, ref mut ins_ev)) = indels {
                        Self::record_interior_indel_op(op, q_pos, q_len, del_ev, ins_ev);
                    }
                    c_pos = c_pos.saturating_add(residues.len());
                }
                DeltaOp::Delete { len } => {
                    if is_interior && let Some((ref mut del_ev, ref mut ins_ev)) = indels {
                        Self::record_interior_indel_op(op, q_pos, q_len, del_ev, ins_ev);
                    }
                    q_pos = q_pos.saturating_add(usize::from(len.get()));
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
            if is_interior {
                Self::record_interior_indel_op(op, q_pos, q_len, delete_events, insert_events);
            }
            match op {
                DeltaOp::Match { len } | DeltaOp::Delete { len } => {
                    q_pos = q_pos.saturating_add(usize::from(len.get()));
                }
                DeltaOp::Substitute { ranks } => {
                    q_pos = q_pos.saturating_add(ranks.len());
                }
                DeltaOp::Insert { .. } => {}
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

    /// Computes normalized modified Henikoff & Henikoff (1994) position-based sequence weights
    /// (`INV-PSSM-HENIKOFF-1`) in $O(L \cdot S)$.
    ///
    /// **Important — Modified Henikoff Weighting (Not Pure Henikoff 1994):**
    /// On top of standard position-based Henikoff diversity `base_henikoff`, each row is scaled by
    /// an empirically required cluster/query multiplier `cluster_mult`:
    /// - Query row (`s == 0`): `1.25` query-anchor weight (stabilizes shallow/twilight Pass-2
    ///   profiles against drifting off the query sequence).
    /// - Homolog rows (`s >= 1`): `1.0 + 0.25 * ilog2(mc) + id_bonus`, where:
    ///   - `0.25 * ilog2(weight_member_count.max(1))` accounts for compressed cluster multiplicity
    ///     when each row represents a `UniRef30` cluster centroid rather than a single sequence.
    ///   - `id_bonus = +0.25` for `pct_id_aligned >= 50` acts as an empirically validated
    ///     close-homolog anti-drift anchor (removing it regresses blind heterodimer
    ///     `paired_meff_80_full_mean` `1356.6637 -> 1338.7031`, monomer `mi_apc_full_lr_p_l5`
    ///     `0.3699 -> 0.3650`, and blind mid-ID `S60` template recall `0.4021 -> 0.3897`).
    ///
    /// Index `0` of the returned vector is the query sequence; indices `1..=row_meta.len()`
    /// correspond to kept rows, normalized to `sum(weights) == 1.5 * n_seqs`.
    fn compute_sequence_weights(&self, query: &[Residue]) -> Vec<f32> {
        let q_len = query.len();
        let n_rows = self.row_meta.len();
        let n_seqs = n_rows + 1;
        let mut henikoff_accum = vec![0.0f32; n_seqs];
        let mut aligned_cols = vec![0u32; n_seqs];

        for (qi, &q_res) in query.iter().enumerate() {
            let mut c_col = [0u16; Residue::COUNT];
            let q_aa = q_res.as_usize();
            c_col[q_aa] = 1;
            for s_idx in 0..n_rows {
                let aa_u = usize::from(self.aligned_aa[s_idx * q_len + qi]);
                if aa_u < Residue::COUNT {
                    c_col[aa_u] = c_col[aa_u].saturating_add(1);
                }
            }
            let r_col: u16 = c_col.iter().map(|&c| u16::from(c > 0)).sum();
            if r_col == 0 {
                continue;
            }
            let r_f32 = f32::from(r_col);
            henikoff_accum[0] += 1.0 / (r_f32 * f32::from(c_col[q_aa]));
            aligned_cols[0] += 1;

            for s_idx in 0..n_rows {
                let aa_u = usize::from(self.aligned_aa[s_idx * q_len + qi]);
                if aa_u < Residue::COUNT {
                    let count_aa = c_col[aa_u];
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
                // Query-anchor weight stabilizing shallow/twilight Pass-2 profiles.
                1.25
            } else {
                let row_m = self.row_meta[s - 1];
                let mc = row_m.weight_member_count.max(1);
                // Empirically required close-homolog anti-drift anchor (A/B oracle gated).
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
        weights
    }

    /// Computes exact Altschul et al. (1997) / Schäffer et al. (2001) per-column reduced-MSA
    /// independent observation counts `N_c` in `[1.0, min(20.0, |S_c| + 1)]` via a
    /// connected-component incremental aligned-run sweep (`INV-PSSM-NEFF-LINEAR-2`, `D3-H4`).
    ///
    /// For each column `c`, let `S_c = { s | aligned_aa[s, c] < Residue::COUNT }` be the set of
    /// homolog rows having a **non-gap residue** at column `c` (strictly excluding sequences
    /// gapped at `c` per Schäffer et al. 2001), and let
    /// `C_c = [max_{s in S_c} row_start[s], min_{s in S_c} row_end[s]]` be their common aligned
    /// column block (always containing `c`). `N_c` is the mean distinct canonical amino acid count
    /// (`0..20`, excluding gaps) across canonical columns in `C_c` evaluated strictly over
    /// `S_c U {query}`.
    ///
    /// Rows are partitioned into disjoint 1D connected components of `[row_start[s], row_end[s]]`
    /// in $O(L + S)$ so disjoint domains never interact. Each component uses exact incremental
    /// aligned-run `Enter`/`Exit` transitions whenever `max_{s in comp} num_runs[s] <= 64` (100%
    /// exact on all gap-free and biological MSAs in $O(L \cdot S)$) and a fixed `K = 64`
    /// clone-/permutation-invariant `u32` bitmask fallback on pathological checkerboards.
    fn compute_column_subset_eff_obs(&self, query: &[Residue]) -> Vec<f32> {
        const MAX_EXACT_RUNS_PER_ROW: u32 = 64;
        let q_len = query.len();
        if q_len == 0 {
            return Vec::new();
        }
        let n_rows = self.row_meta.len();
        if n_rows == 0 {
            return vec![1.0f32; q_len];
        }

        let extents = self.compute_row_extents_and_runs(q_len);
        let comps = partition_extent_components(q_len, &extents);
        let mut out = vec![1.0f32; q_len];

        for comp_idx in 0..comps.bounds.len() {
            let (comp_start, comp_end) = comps.bounds[comp_idx];
            let comp_rows = comps.rows_of(comp_idx);
            if comp_rows.is_empty() {
                continue;
            }
            if comps.max_runs[comp_idx] <= MAX_EXACT_RUNS_PER_ROW {
                self.compute_component_eff_obs_exact_sweep(
                    query, comp_start, comp_end, comp_rows, &extents, &mut out,
                );
            } else {
                self.compute_component_eff_obs_checkerboard_guard(
                    query, comp_start, comp_end, comp_rows, &extents, &mut out,
                );
            }
        }
        out
    }

    fn compute_component_eff_obs_exact_sweep(
        &self,
        query: &[Residue],
        comp_start: usize,
        comp_end: usize,
        comp_rows: &[u32],
        extents: &RowExtentSummary,
        out: &mut [f32],
    ) {
        let q_len = query.len();
        let comp_len = comp_end - comp_start + 1;
        let events = build_aligned_run_sweep_events(
            &self.aligned_aa,
            q_len,
            comp_start,
            comp_len,
            comp_rows,
        );

        let mut active_aa_counts = vec![0u32; comp_len.saturating_mul(20)];
        let mut active_col_div = vec![0u8; comp_len];
        for (local_j, &q_res) in query[comp_start..=comp_end].iter().enumerate() {
            let q_aa = q_res.as_usize();
            if q_aa < 20 {
                active_aa_counts[local_j * 20 + q_aa] = 1;
                active_col_div[local_j] = 1;
            }
        }

        let mut is_active = vec![0u8; comp_rows.len()];
        let mut active_count = 0usize;
        let mut cached_nc = 1.0f32;

        for local_c in 0..comp_len {
            let enter_slice = events.enter_at(local_c);
            let exit_slice = events.exit_at(local_c);
            if !enter_slice.is_empty() || !exit_slice.is_empty() {
                for &local_row_u32 in enter_slice {
                    let lr = local_row_u32 as usize;
                    let s = comp_rows[lr] as usize;
                    let row = &self.aligned_aa[s * q_len..(s + 1) * q_len];
                    apply_row_to_active_counts(
                        &row[comp_start..=comp_end],
                        extents.start[s] - comp_start,
                        extents.end[s] - comp_start,
                        RowSweepDelta::Enter,
                        &mut active_aa_counts,
                        &mut active_col_div,
                    );
                    is_active[lr] = 1;
                    active_count += 1;
                }
                for &local_row_u32 in exit_slice {
                    let lr = local_row_u32 as usize;
                    let s = comp_rows[lr] as usize;
                    let row = &self.aligned_aa[s * q_len..(s + 1) * q_len];
                    apply_row_to_active_counts(
                        &row[comp_start..=comp_end],
                        extents.start[s] - comp_start,
                        extents.end[s] - comp_start,
                        RowSweepDelta::Exit,
                        &mut active_aa_counts,
                        &mut active_col_div,
                    );
                    is_active[lr] = 0;
                    active_count = active_count.saturating_sub(1);
                }
                cached_nc = if active_count == 0 {
                    1.0
                } else {
                    compute_active_block_mean_diversity(
                        &is_active,
                        comp_rows,
                        comp_start,
                        &extents.start,
                        &extents.end,
                        &active_col_div,
                    )
                };
            }
            let c = comp_start + local_c;
            if active_count > 0 && self.match_sub_count[c] > 0 {
                out[c] = cached_nc;
            }
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Sampled diversity sum <= 20 * 65 = 1,300 and canon_cols <= 65 fit exactly in f32"
    )]
    fn compute_component_eff_obs_checkerboard_guard(
        &self,
        query: &[Residue],
        comp_start: usize,
        comp_end: usize,
        comp_rows: &[u32],
        extents: &RowExtentSummary,
        out: &mut [f32],
    ) {
        const CHECKERBOARD_K_SAMPLE: usize = 64;
        let q_len = query.len();
        let mut active_rows = Vec::with_capacity(comp_rows.len());

        for c in comp_start..=comp_end {
            if self.match_sub_count[c] == 0 {
                continue;
            }
            active_rows.clear();
            let mut left_c = comp_start;
            let mut right_c = comp_end;
            for &row_u32 in comp_rows {
                let s = row_u32 as usize;
                if usize::from(self.aligned_aa[s * q_len + c]) < Residue::COUNT {
                    active_rows.push(s);
                    left_c = left_c.max(extents.start[s]);
                    right_c = right_c.min(extents.end[s]);
                }
            }
            if active_rows.is_empty() || left_c > right_c {
                continue;
            }
            let span_len = right_c - left_c + 1;
            let mut sum_div = 0u32;
            let mut canon_cols = 0u32;
            let mut eval_col = |j: usize| {
                let q_aa = query[j].as_usize();
                let mut mask = if q_aa < 20 { 1u32 << q_aa } else { 0u32 };
                for &s in &active_rows {
                    let aa = usize::from(self.aligned_aa[s * q_len + j]);
                    if aa < 20 {
                        mask |= 1u32 << aa;
                    }
                }
                let div = mask.count_ones();
                if div > 0 {
                    sum_div += div;
                    canon_cols += 1;
                }
            };
            if span_len <= CHECKERBOARD_K_SAMPLE {
                for j in left_c..=right_c {
                    eval_col(j);
                }
            } else {
                let mut saw_c = false;
                for k in 0..CHECKERBOARD_K_SAMPLE {
                    let j = left_c + (k * (span_len - 1)) / (CHECKERBOARD_K_SAMPLE - 1);
                    if j == c {
                        saw_c = true;
                    }
                    eval_col(j);
                }
                if !saw_c {
                    eval_col(c);
                }
            }
            if canon_cols > 0 {
                out[c] = ((sum_div as f32) / (canon_cols as f32)).max(1.0);
            }
        }
    }

    fn compute_row_extents_and_runs(&self, q_len: usize) -> RowExtentSummary {
        let n_rows = self.row_meta.len();
        let mut start = vec![usize::MAX; n_rows];
        let mut end = vec![0usize; n_rows];
        let mut runs = vec![0u32; n_rows];
        for s_idx in 0..n_rows {
            let row = &self.aligned_aa[s_idx * q_len..(s_idx + 1) * q_len];
            let mut first = usize::MAX;
            let mut last = 0usize;
            let mut in_run = false;
            let mut n_runs = 0u32;
            for (qi, &aa) in row.iter().enumerate() {
                if usize::from(aa) < Residue::COUNT {
                    if first == usize::MAX {
                        first = qi;
                    }
                    last = qi;
                    if !in_run {
                        n_runs = n_runs.saturating_add(1);
                        in_run = true;
                    }
                } else {
                    in_run = false;
                }
            }
            start[s_idx] = first;
            end[s_idx] = last;
            runs[s_idx] = n_runs;
        }
        RowExtentSummary { start, end, runs }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Derived gap_open is explicitly clamped to [-14.0, -9.0] before casting to i8"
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
            let has_bordering_ins =
                self.insert_events[qi] > 0 || (qi > 0 && self.insert_events[qi - 1] > 0);
            let penalty = if indel >= 0.15 {
                // Keep gap-open strictly within NCBI's logarithmic Karlin-Altschul regime
                // (`gap_open <= -9`, i.e., penalty >= 9; Waterman et al. 1987; Altschul & Gish 1996).
                let open = (-11.0 + (indel * 16.0).round()).clamp(-11.0, -9.0) as i8;
                QueryColGapPenalty {
                    gap_open: open,
                    gap_ext: -1,
                }
            } else if n_rows >= 3
                && self.delete_events[qi] == 0
                && !has_bordering_ins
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RowSweepDelta {
    Enter,
    Exit,
}

struct ExtentSweepEvents {
    enter_offsets: Vec<u32>,
    enter_rows: Vec<u32>,
    exit_offsets: Vec<u32>,
    exit_rows: Vec<u32>,
}

impl ExtentSweepEvents {
    #[inline]
    fn enter_at(&self, col: usize) -> &[u32] {
        let s = self.enter_offsets[col] as usize;
        let e = self.enter_offsets[col + 1] as usize;
        &self.enter_rows[s..e]
    }

    #[inline]
    fn exit_at(&self, col: usize) -> &[u32] {
        let s = self.exit_offsets[col] as usize;
        let e = self.exit_offsets[col + 1] as usize;
        &self.exit_rows[s..e]
    }
}

struct RowExtentSummary {
    start: Vec<usize>,
    end: Vec<usize>,
    runs: Vec<u32>,
}

struct ExtentComponents {
    bounds: Vec<(usize, usize)>,
    max_runs: Vec<u32>,
    row_offsets: Vec<u32>,
    rows: Vec<u32>,
}

impl ExtentComponents {
    #[inline]
    fn rows_of(&self, comp_idx: usize) -> &[u32] {
        let s = self.row_offsets[comp_idx] as usize;
        let e = self.row_offsets[comp_idx + 1] as usize;
        &self.rows[s..e]
    }
}

/// Partitions non-empty homolog rows into disjoint 1D connected components of overlapping
/// `[row_start[s], row_end[s]]` intervals in $O(L + S)$ using flat 1D CSR storage.
///
/// Interval exits at `e + 1` are processed strictly before interval starts at `s`, so immediately
/// abutting disjoint extents `[a, b]` and `[b + 1, c]` (sharing zero columns) split into separate
/// components while genuinely overlapping extents `[a, b]` and `[b, c]` remain merged.
fn partition_extent_components(q_len: usize, extents: &RowExtentSummary) -> ExtentComponents {
    let mut starts = vec![0u32; q_len];
    let mut exits = vec![0u32; q_len + 1];
    for (&s, &e) in extents.start.iter().zip(extents.end.iter()) {
        if s < q_len {
            starts[s] = starts[s].saturating_add(1);
            exits[e + 1] = exits[e + 1].saturating_add(1);
        }
    }

    let mut col_comp = vec![u32::MAX; q_len];
    let mut bounds: Vec<(usize, usize)> = Vec::new();
    let mut cov = 0u32;
    for col in 0..q_len {
        cov = cov.saturating_sub(exits[col]);
        let s_cnt = starts[col];
        if s_cnt > 0 {
            if cov == 0 {
                bounds.push((col, col));
            }
            cov = cov.saturating_add(s_cnt);
        }
        if cov > 0 {
            if let Some(last) = bounds.last_mut() {
                last.1 = col;
            }
            if let Ok(cid) = u32::try_from(bounds.len() - 1) {
                col_comp[col] = cid;
            }
        }
    }

    let n_comps = bounds.len();
    let mut counts = vec![0u32; n_comps];
    let mut max_runs = vec![0u32; n_comps];
    for (s_idx, &start) in extents.start.iter().enumerate() {
        if start < q_len {
            let cid = col_comp[start] as usize;
            counts[cid] = counts[cid].saturating_add(1);
            max_runs[cid] = max_runs[cid].max(extents.runs[s_idx]);
        }
    }

    let mut row_offsets = vec![0u32; n_comps + 1];
    let mut acc = 0u32;
    for cid in 0..n_comps {
        row_offsets[cid] = acc;
        acc = acc.saturating_add(counts[cid]);
    }
    row_offsets[n_comps] = acc;

    let mut rows = vec![0u32; acc as usize];
    let mut cursor = row_offsets[..n_comps].to_vec();
    for (s_idx, &start) in extents.start.iter().enumerate() {
        let Ok(row_u32) = u32::try_from(s_idx) else {
            continue;
        };
        if start < q_len {
            let cid = col_comp[start] as usize;
            let pos = cursor[cid] as usize;
            rows[pos] = row_u32;
            cursor[cid] += 1;
        }
    }

    ExtentComponents {
        bounds,
        max_runs,
        row_offsets,
        rows,
    }
}

fn build_aligned_run_sweep_events(
    aligned_aa: &[u8],
    q_len: usize,
    comp_start: usize,
    comp_len: usize,
    comp_rows: &[u32],
) -> ExtentSweepEvents {
    let mut enter_counts = vec![0u32; comp_len];
    let mut exit_counts = vec![0u32; comp_len];
    for &row_u32 in comp_rows {
        let s = row_u32 as usize;
        let slice = &aligned_aa[s * q_len + comp_start..s * q_len + comp_start + comp_len];
        let mut in_run = false;
        for (local_j, &aa) in slice.iter().enumerate() {
            let aligned = usize::from(aa) < Residue::COUNT;
            if aligned && !in_run {
                enter_counts[local_j] = enter_counts[local_j].saturating_add(1);
                in_run = true;
            } else if !aligned && in_run {
                exit_counts[local_j] = exit_counts[local_j].saturating_add(1);
                in_run = false;
            }
        }
    }

    let mut enter_offsets = vec![0u32; comp_len + 1];
    let mut exit_offsets = vec![0u32; comp_len + 1];
    let mut run_enter = 0u32;
    let mut run_exit = 0u32;
    for col in 0..comp_len {
        enter_offsets[col] = run_enter;
        exit_offsets[col] = run_exit;
        run_enter = run_enter.saturating_add(enter_counts[col]);
        run_exit = run_exit.saturating_add(exit_counts[col]);
    }
    enter_offsets[comp_len] = run_enter;
    exit_offsets[comp_len] = run_exit;

    let mut enter_rows = vec![0u32; run_enter as usize];
    let mut exit_rows = vec![0u32; run_exit as usize];
    let mut enter_cursor = enter_offsets[..comp_len].to_vec();
    let mut exit_cursor = exit_offsets[..comp_len].to_vec();

    for (lr, &row_u32) in comp_rows.iter().enumerate() {
        let Ok(lr_u32) = u32::try_from(lr) else {
            continue;
        };
        let s = row_u32 as usize;
        let slice = &aligned_aa[s * q_len + comp_start..s * q_len + comp_start + comp_len];
        let mut in_run = false;
        for (local_j, &aa) in slice.iter().enumerate() {
            let aligned = usize::from(aa) < Residue::COUNT;
            if aligned && !in_run {
                let pos = enter_cursor[local_j] as usize;
                enter_rows[pos] = lr_u32;
                enter_cursor[local_j] += 1;
                in_run = true;
            } else if !aligned && in_run {
                let pos = exit_cursor[local_j] as usize;
                exit_rows[pos] = lr_u32;
                exit_cursor[local_j] += 1;
                in_run = false;
            }
        }
    }

    ExtentSweepEvents {
        enter_offsets,
        enter_rows,
        exit_offsets,
        exit_rows,
    }
}

#[inline]
fn apply_row_to_active_counts(
    row: &[u8],
    start: usize,
    end: usize,
    delta: RowSweepDelta,
    active_aa_counts: &mut [u32],
    active_col_div: &mut [u8],
) {
    match delta {
        RowSweepDelta::Enter => {
            for (j, &aa_b) in row.iter().enumerate().take(end + 1).skip(start) {
                let aa = usize::from(aa_b);
                if aa < 20 {
                    let slot = &mut active_aa_counts[j * 20 + aa];
                    if *slot == 0 {
                        active_col_div[j] = active_col_div[j].saturating_add(1);
                    }
                    *slot = slot.saturating_add(1);
                }
            }
        }
        RowSweepDelta::Exit => {
            for (j, &aa_b) in row.iter().enumerate().take(end + 1).skip(start) {
                let aa = usize::from(aa_b);
                if aa < 20 {
                    let slot = &mut active_aa_counts[j * 20 + aa];
                    *slot = slot.saturating_sub(1);
                    if *slot == 0 {
                        active_col_div[j] = active_col_div[j].saturating_sub(1);
                    }
                }
            }
        }
    }
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "sum_div <= 20 * q_len <= 327,680 and canon_cols <= q_len <= 16,384 fit exactly in f32 mantissa"
)]
fn compute_active_block_mean_diversity(
    is_active: &[u8],
    comp_rows: &[u32],
    comp_start: usize,
    row_start: &[usize],
    row_end: &[usize],
    active_col_div: &[u8],
) -> f32 {
    let mut left_c = 0usize;
    let mut right_c = active_col_div.len().saturating_sub(1);
    for (lr, &active) in is_active.iter().enumerate() {
        if active != 0 {
            let s = comp_rows[lr] as usize;
            left_c = left_c.max(row_start[s] - comp_start);
            right_c = right_c.min(row_end[s] - comp_start);
        }
    }
    if left_c > right_c {
        return 1.0;
    }
    let mut sum_div = 0u32;
    let mut canon_cols = 0u32;
    for &d in &active_col_div[left_c..=right_c] {
        if d > 0 {
            sum_div += u32::from(d);
            canon_cols += 1;
        }
    }
    if canon_cols > 0 {
        ((sum_div as f32) / (canon_cols as f32)).max(1.0)
    } else {
        1.0
    }
}

/// Derives extended / ambiguous residue PSSM scores (`B, Z, J, U, O, X`) strictly from the
/// column's 20 canonical amino acid PSSM scores (`row[0..20]`, `D3-H4`):
/// - `B` (Asp/Asn) = `round((row[D] + row[N]) / 2)`
/// - `Z` (Glu/Gln) = `round((row[E] + row[Q]) / 2)`
/// - `J` (Ile/Leu) = `round((row[I] + row[L]) / 2)`
/// - `U` (Selenocysteine) = `row[C]`
/// - `O` (Pyrrolysine) = `row[K]`
/// - `X` (Unknown) = `-1` (canonical NCBI PSI-BLAST / BLOSUM62 `X` convention, keeping
///   `TARGET_BIAS_SEG20_MASKED` soft-masking calibrated in `[-1, 0]` per `stats.rs`)
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Derived ambiguous scores are clamped to [-12.0, 15.0] before casting to i8"
)]
fn derive_extended_pssm_scores(row: &mut [i8; Residue::COUNT]) {
    let mean_pair = |a: i8, b: i8| -> i8 {
        f32::midpoint(f32::from(a), f32::from(b))
            .round()
            .clamp(-12.0, 15.0) as i8
    };
    row[Residue::B.as_usize()] = mean_pair(row[Residue::D.as_usize()], row[Residue::N.as_usize()]);
    row[Residue::Z.as_usize()] = mean_pair(row[Residue::E.as_usize()], row[Residue::Q.as_usize()]);
    row[Residue::J.as_usize()] = mean_pair(row[Residue::I.as_usize()], row[Residue::L.as_usize()]);
    row[Residue::U.as_usize()] = row[Residue::C.as_usize()];
    row[Residue::O.as_usize()] = row[Residue::K.as_usize()];
    row[Residue::X.as_usize()] = -1;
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
    ungapped_lambda_ratio_unbiased: f64,
    gap_ka_model: CalibratedKaModel,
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
            && self.gap_ka_model == other.gap_ka_model
    }
}

impl Eq for QueryPssmProfile {}

/// Safeguarded Newton-Raphson solver on the strictly convex log-MGF `ln(M_0(lam) * inv_denom) = 0`
/// over `[0.05, 1.50]` with exact boundary clamping when the root falls outside `[0.05, 1.50]`.
fn solve_log_mgf_bracketed(inv_denom: f64, mut eval_mgf: impl FnMut(f64) -> (f64, f64)) -> f64 {
    const LO_BOUND: f64 = 0.05;
    const HI_BOUND: f64 = 1.50;
    let mut lo = LO_BOUND;
    let mut hi = HI_BOUND;
    let mut lam = BLOSUM62_UNGAPPED_LAMBDA;
    for _ in 0..16 {
        let (m0, m1) = eval_mgf(lam);
        let norm_m0 = m0 * inv_denom;
        if !(norm_m0 > 0.0 && norm_m0.is_finite()) {
            lam = f64::midpoint(lo, hi);
            continue;
        }
        let f_val = norm_m0.ln();
        if f_val > 0.0 {
            hi = lam;
        } else {
            lo = lam;
        }
        if f_val.abs() < 1e-11 || (hi - lo) < 1e-10 {
            return lam;
        }
        let df = m1 / m0;
        let next = if df.is_finite() && df > 1e-15 {
            lam - f_val / df
        } else {
            f64::midpoint(lo, hi)
        };
        if next <= lo && (lo - LO_BOUND).abs() == 0.0 && eval_mgf(LO_BOUND).0 * inv_denom >= 1.0 {
            return LO_BOUND;
        }
        if next >= hi && (hi - HI_BOUND).abs() == 0.0 && eval_mgf(HI_BOUND).0 * inv_denom <= 1.0 {
            return HI_BOUND;
        }
        lam = if next > lo && next < hi {
            next
        } else {
            f64::midpoint(lo, hi)
        };
    }
    lam
}

/// Maximum query length for the compact `u32` `BLOSUM62_BG_PER_100K` histogram fast path
/// (`40_000 * 100_000 = 4_000_000_000 < u32::MAX`, strictly overflow-free).
const COMPACT_MGF_MAX_Q_LEN: usize = 40_000;

/// Minimum contiguous softened-gap column run (`>= 20 aa`) triggering conservative NCBI `(10,1)` /
/// `(9,1)` local-alignment Karlin–Altschul anchoring (`INV-W1-PSSM-GAP-SUBDOMAIN-2`).
const SOFT_GAP_SUBDOMAIN_MIN_COLS: usize = 20;

/// Fast safeguarded Newton-Raphson log-MGF solver over a compact contiguous integer score range
/// `[-16, +15]` using a single geometric recurrence (`e_cur *= e_step`) and exact 5-decimal
/// `BLOSUM62_BG_PER_100K` weights (`INV-PERF-KARLIN-2`).
#[expect(
    clippy::cast_precision_loss,
    reason = "Score histogram weights and q_len <= 40,000 fit in f64 mantissa"
)]
fn solve_ungapped_karlin_lambda_compact(q_len: usize, hist_per100k: &[u32; 32]) -> f64 {
    const MIN_SCORE: i32 = -16;
    if q_len == 0 {
        return BLOSUM62_UNGAPPED_LAMBDA;
    }
    let mut min_idx = 32usize;
    let mut max_idx = 0usize;
    let mut mean_per100k = 0i64;
    let mut pos_per100k = 0i64;
    for (idx, &w) in hist_per100k.iter().enumerate() {
        if w == 0 {
            continue;
        }
        min_idx = min_idx.min(idx);
        max_idx = max_idx.max(idx);
        let s = i64::from(MIN_SCORE) + i64::try_from(idx).unwrap_or(0);
        let term = i64::from(w) * s;
        mean_per100k += term;
        if s > 0 {
            pos_per100k += term;
        }
    }
    if min_idx > max_idx || pos_per100k <= 0 || mean_per100k >= 0 {
        return BLOSUM62_UNGAPPED_LAMBDA;
    }

    let inv_denom = 1.0 / ((q_len as f64) * 100_000.0);
    let min_s = f64::from(MIN_SCORE + i32::try_from(min_idx).unwrap_or(0));
    let slice = &hist_per100k[min_idx..=max_idx];
    solve_log_mgf_bracketed(inv_denom, |lam| {
        let e_step = lam.exp();
        let mut e_cur = (lam * min_s).exp();
        let mut s = min_s;
        let mut m0 = 0.0f64;
        let mut m1 = 0.0f64;
        for &w_u32 in slice {
            if w_u32 != 0 {
                let w_e = f64::from(w_u32) * e_cur;
                m0 += w_e;
                m1 += w_e * s;
            }
            e_cur *= e_step;
            s += 1.0;
        }
        (m0, m1)
    })
}

/// Full-range `i8` (`[-128, +127]`) fallback solver when a PSSM contains scores outside
/// the compact `[-16, +15]` range or `q_len > COMPACT_MGF_MAX_Q_LEN`.
#[expect(
    clippy::cast_precision_loss,
    reason = "Score histogram weights and q_len fit in f64 mantissa"
)]
fn solve_ungapped_karlin_lambda_wide(rows: &[[i8; Residue::COUNT]]) -> f64 {
    let mut hist_per100k = [0u64; 256];
    for r in rows {
        for (a, &p_100k) in BLOSUM62_BG_PER_100K.iter().enumerate() {
            let bucket = usize::from(r[a].wrapping_sub(i8::MIN).cast_unsigned());
            hist_per100k[bucket] += u64::from(p_100k.cast_unsigned());
        }
    }
    let mut min_bucket = 255usize;
    let mut max_bucket = 0usize;
    let mut mean_per100k = 0i128;
    let mut pos_per100k = 0i128;
    for (bucket, &w) in hist_per100k.iter().enumerate() {
        if w == 0 {
            continue;
        }
        min_bucket = min_bucket.min(bucket);
        max_bucket = max_bucket.max(bucket);
        let s = i128::try_from(bucket).unwrap_or(128) - 128;
        let term = i128::from(w) * s;
        mean_per100k += term;
        if s > 0 {
            pos_per100k += term;
        }
    }
    if min_bucket > max_bucket || pos_per100k <= 0 || mean_per100k >= 0 {
        return BLOSUM62_UNGAPPED_LAMBDA;
    }

    let inv_denom = 1.0 / ((rows.len() as f64) * 100_000.0);
    solve_log_mgf_bracketed(inv_denom, |lam| {
        let mut m0 = 0.0f64;
        let mut m1 = 0.0f64;
        for (bucket, &w_u64) in hist_per100k
            .iter()
            .enumerate()
            .take(max_bucket + 1)
            .skip(min_bucket)
        {
            if w_u64 == 0 {
                continue;
            }
            let s = f64::from(i16::try_from(bucket).unwrap_or(128) - 128);
            let w_e = (w_u64 as f64) * (lam * s).exp();
            m0 += w_e;
            m1 += w_e * s;
        }
        (m0, m1)
    })
}

fn solve_ungapped_karlin_lambda(rows: &[[i8; Residue::COUNT]]) -> f64 {
    if rows.is_empty() {
        return BLOSUM62_UNGAPPED_LAMBDA;
    }
    if rows.len() > COMPACT_MGF_MAX_Q_LEN {
        return solve_ungapped_karlin_lambda_wide(rows);
    }
    // 128-byte (2 cache lines) branchless stack fast path for canonical score range [-16, +15].
    let mut hist_per100k = [0u32; 32];
    let mut oob = 0u8;
    for r in rows {
        for (a, &p_100k) in BLOSUM62_BG_PER_100K.iter().enumerate() {
            let shifted = r[a].wrapping_sub(-16).cast_unsigned();
            oob |= shifted & !31;
            hist_per100k[usize::from(shifted & 31)] += p_100k.cast_unsigned();
        }
    }
    if oob != 0 {
        return solve_ungapped_karlin_lambda_wide(rows);
    }
    solve_ungapped_karlin_lambda_compact(rows.len(), &hist_per100k)
}

/// Fast `O(L + 400)` exact Karlin-Altschul `lambda_u` solver for unaligned BLOSUM62 prior rows,
/// bit-for-bit equivalent to [`solve_ungapped_karlin_lambda`] over materialized `BLOSUM62_SCORES`.
fn solve_ungapped_karlin_lambda_blosum62_query(query: &[Residue]) -> f64 {
    if query.is_empty() {
        return BLOSUM62_UNGAPPED_LAMBDA;
    }
    if query.len() > COMPACT_MGF_MAX_Q_LEN {
        let rows: Vec<[i8; Residue::COUNT]> = query
            .iter()
            .map(|&q| BLOSUM62_SCORES[q.as_usize()])
            .collect();
        return solve_ungapped_karlin_lambda_wide(&rows);
    }
    let mut aa_counts = [0u32; Residue::COUNT];
    for &q in query {
        aa_counts[q.as_usize()] = aa_counts[q.as_usize()].saturating_add(1);
    }
    let mut hist_per100k = [0u32; 32];
    for (q_idx, &cnt) in aa_counts.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        let row = &BLOSUM62_SCORES[q_idx];
        for (a, &p_100k) in BLOSUM62_BG_PER_100K.iter().enumerate() {
            let shifted = row[a].wrapping_sub(-16).cast_unsigned();
            hist_per100k[usize::from(shifted)] += cnt.saturating_mul(p_100k.cast_unsigned());
        }
    }
    solve_ungapped_karlin_lambda_compact(query.len(), &hist_per100k)
}

/// Published NCBI BLAST `blast_stat.c` (`blosum62_values`, `gap_ext = -1`; Altschul & Gish 1996;
/// Altschul et al. 2001) softened gapped-$\lambda$ constants strictly inside the logarithmic
/// Karlin-Altschul regime (`gap_open <= -9`, paired with canonical [`BLOSUM62_GAPPED_LAMBDA_11_1`]).
#[cfg(test)]
const BLOSUM62_GAPPED_LAMBDA_10_1: f64 = CalibratedKaModel::BLOSUM62_GAPPED_10_1.params.lambda;
#[cfg(test)]
const BLOSUM62_GAPPED_LAMBDA_9_1: f64 = CalibratedKaModel::BLOSUM62_GAPPED_9_1.params.lambda;

/// Softest permissible per-column gap-open penalty (`gap_open <= -9`, i.e., penalty magnitude `>= 9`)
/// keeping BLOSUM62 (`gap_ext = -1`) strictly inside the logarithmic Karlin-Altschul EVD regime
/// (Waterman et al. 1987; Altschul & Gish 1996).
const MIN_LOGARITHMIC_GAP_OPEN_PENALTY: i8 = -9;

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
    clippy::cast_possible_truncation,
    reason = "win_score_sum (<= 2560) and bg_per100k_sum (<= 12,800,000 < 2^24) fit exactly in 24-bit f32 mantissa; clamped delta in [0.0, 6.0] fits in i8"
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
            let mut bg_per100k_sum = 0i32;
            let mut a = 0usize;
            while a < 20 {
                let s32 = i32::from(row[a]);
                win_score_sum += i32::from(counts[a]) * s32;
                bg_per100k_sum += BLOSUM62_BG_PER_100K[a] * s32;
                a += 1;
            }
            #[expect(
                clippy::cast_precision_loss,
                reason = "|bg_per100k_sum| <= 128 * 100_000 = 12_800_000 < 2^24 fits losslessly in f32 mantissa"
            )]
            let bg_expected = (bg_per100k_sum as f32) * 1.0e-5_f32;
            let peaked_neighbors = f32::from(peaked_in_win - 1);
            let raw_excess = ((win_score_sum as f32) - peaked_neighbors * bg_expected)
                / f32::from(valid_in_win - 1);
            if raw_excess > 0.0 {
                let max_drop = f32::from((i16::from(max_scores[i]) - 1).clamp(0, 6));
                // Canonical Hauser et al. (2016) profile-derived local composition bias in `[-6, 0]`:
                // unlike single-sequence BLOSUM62 windows (`stats::compute_local_composition_bias`),
                // variable/loop PSSM columns already contribute 0 excess via `VARIABLE_BG_PROFILE_AA`
                // over the full `valid_in_win - 1` denominator, so stacking the single-sequence `+1`
                // deadzone here creates a `1.5`-half-bit cliff that erases genuine `[0.5, 1.5)`
                // profile bias on acidic/Ala-rich domains (`INV-PSSM-PROFILE-COMP-BIAS-1`).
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

/// Returns the gap-softening $\lambda$-attenuation ratio derived directly from
/// [`compute_gap_calibrated_ka_model`] (`INV-W1-PSSM-GAP-SUBDOMAIN-2`).
#[cfg(test)]
fn compute_gap_lambda_attenuation(q_len: usize, col_gaps: &[QueryColGapPenalty]) -> f64 {
    compute_gap_calibrated_ka_model(q_len, col_gaps)
        .params
        .lambda
        / BLOSUM62_GAPPED_LAMBDA_11_1
}

/// Interpolates all five published NCBI `blast_stat.c` BLOSUM62 gapped Karlin–Altschul parameters
/// $(\lambda, K, H, \alpha/\lambda, \beta)$ across `(11,1)`, `(10,1)` (`0.243, 0.024, 0.100, 2.5, -44.0`),
/// and `(9,1)` (`0.206, 0.010, 0.052, 4.0, -87.0`) with a conservative contiguous softened-subdomain
/// floor (`INV-W1-PSSM-GAP-SUBDOMAIN-2`):
/// - Exact at all three published NCBI anchors (`(11,1)`, `(10,1)`, `(9,1)`).
/// - If any contiguous run of `>= 20` columns has `gap_open >= -9`, returns exact `(9,1)` so local
///   SW alignments inside flexible subdomains never overstate bit scores or understate E-values.
/// - Else if any contiguous run of `>= 20` columns has `gap_open >= -10`, shifts `(11,1)` weight into
///   `(10,1)` (`w_11' = 0, w_10' = w_10 + w_11, w_9' = w_9`), preserving exact `(10,1)` identity when
///   `n_9 == 0` and strict monotonicity in all five coupled parameters as any column softens.
#[expect(
    clippy::cast_precision_loss,
    reason = "Query length q_len <= 16,384 fits exactly in f64 mantissa"
)]
fn compute_gap_calibrated_ka_model(
    q_len: usize,
    col_gaps: &[QueryColGapPenalty],
) -> CalibratedKaModel {
    if q_len == 0 {
        return CalibratedKaModel::BLOSUM62_GAPPED_11_1;
    }
    let mut n_10 = 0usize;
    let mut n_9 = 0usize;
    let mut run_ge_neg10 = 0usize;
    let mut max_run_ge_neg10 = 0usize;
    let mut run_ge_neg9 = 0usize;
    let mut max_run_ge_neg9 = 0usize;
    for &gap in col_gaps.iter().take(q_len) {
        match gap.gap_open {
            ..=-11 => {
                run_ge_neg10 = 0;
                run_ge_neg9 = 0;
            }
            -10 => {
                n_10 += 1;
                run_ge_neg10 += 1;
                max_run_ge_neg10 = max_run_ge_neg10.max(run_ge_neg10);
                run_ge_neg9 = 0;
            }
            -9.. => {
                n_9 += 1;
                run_ge_neg10 += 1;
                max_run_ge_neg10 = max_run_ge_neg10.max(run_ge_neg10);
                run_ge_neg9 += 1;
                max_run_ge_neg9 = max_run_ge_neg9.max(run_ge_neg9);
            }
        }
    }
    if n_10 == 0 && n_9 == 0 {
        return CalibratedKaModel::BLOSUM62_GAPPED_11_1;
    }
    if n_9 == q_len || max_run_ge_neg9 >= SOFT_GAP_SUBDOMAIN_MIN_COLS {
        return CalibratedKaModel::BLOSUM62_GAPPED_9_1;
    }
    if n_10 == q_len || (max_run_ge_neg10 >= SOFT_GAP_SUBDOMAIN_MIN_COLS && n_9 == 0) {
        return CalibratedKaModel::BLOSUM62_GAPPED_10_1;
    }
    let n_11 = q_len - n_10 - n_9;
    let inv_q = 1.0 / (q_len as f64);
    let (w_11, w_10, w_9) = if max_run_ge_neg10 >= SOFT_GAP_SUBDOMAIN_MIN_COLS {
        (0.0, ((n_11 + n_10) as f64) * inv_q, (n_9 as f64) * inv_q)
    } else {
        (
            (n_11 as f64) * inv_q,
            (n_10 as f64) * inv_q,
            (n_9 as f64) * inv_q,
        )
    };

    let m11 = CalibratedKaModel::BLOSUM62_GAPPED_11_1;
    let m10 = CalibratedKaModel::BLOSUM62_GAPPED_10_1;
    let m9 = CalibratedKaModel::BLOSUM62_GAPPED_9_1;

    let lambda = w_11 * m11.params.lambda + w_10 * m10.params.lambda + w_9 * m9.params.lambda;
    let k = (w_11 * m11.params.k.ln() + w_10 * m10.params.k.ln() + w_9 * m9.params.k.ln()).exp();
    let h = w_11 * m11.params.h + w_10 * m10.params.h + w_9 * m9.params.h;
    let alpha = w_11 * 1.9 + w_10 * 2.5 + w_9 * 4.0;
    let beta = w_11 * m11.edge.beta + w_10 * m10.edge.beta + w_9 * m9.edge.beta;
    CalibratedKaModel {
        params: KarlinAltschulParams { lambda, k, h },
        edge: AltschulEdgeCorrection {
            alpha_over_lambda: alpha / lambda,
            beta,
        },
    }
}

#[inline]
fn clamp_ungapped_lambda_ratio(lambda_pssm: f64) -> f64 {
    if lambda_pssm > 0.0 && lambda_pssm.is_finite() {
        (lambda_pssm / BLOSUM62_UNGAPPED_LAMBDA).clamp(0.25, 1.50)
    } else {
        1.0
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Clamped to [0.25, 1.50] * 1024.0 ([256, 1536]) before casting to u16"
)]
fn quantize_pssm_score_scale_q10(lambda_pssm: f64, gamma_gap: f64) -> u16 {
    let ungapped_ratio = if lambda_pssm > 0.0 && lambda_pssm.is_finite() {
        lambda_pssm / BLOSUM62_UNGAPPED_LAMBDA
    } else {
        1.0
    };
    let ratio = (ungapped_ratio * gamma_gap).clamp(0.25, 1.50);
    (ratio * 1024.0).round() as u16
}

/// Computes the Q10 score rescaling multiplier normalizing PSSM raw scores directly to canonical
/// Robinson & Robinson (1991) `BLOSUM62_UNGAPPED_LAMBDA` per Schäffer et al. (2001, *NAR* 29:2994–3005, Eq. 3),
/// combined with linear per-column gap-softening $\lambda$-attenuation (`gamma_gap`).
#[cfg(test)]
fn compute_pssm_score_scale_q10(
    rows: &[[i8; Residue::COUNT]],
    col_gaps: &[QueryColGapPenalty],
) -> u16 {
    if rows.is_empty() {
        return 1024;
    }
    let gamma_gap = compute_gap_lambda_attenuation(rows.len(), col_gaps);
    let lambda_pssm = solve_ungapped_karlin_lambda(rows);
    quantize_pssm_score_scale_q10(lambda_pssm, gamma_gap)
}

impl QueryPssmProfile {
    fn from_rows_gaps_and_lambda(
        rows: Vec<[i8; Residue::COUNT]>,
        mut col_gaps: Vec<QueryColGapPenalty>,
        precomputed_lambda_unbiased: Option<f64>,
    ) -> Self {
        let q_len = rows.len();
        for gap in &mut col_gaps {
            gap.gap_open = gap.gap_open.min(MIN_LOGARITHMIC_GAP_OPEN_PENALTY);
        }
        let mut local_comp_bias = Vec::with_capacity(q_len);
        compute_profile_local_composition_bias(&rows, &mut local_comp_bias);

        let gap_ka_model = compute_gap_calibrated_ka_model(q_len, &col_gaps);
        let gamma_gap = gap_ka_model.params.lambda / BLOSUM62_GAPPED_LAMBDA_11_1;
        let lambda_unbiased = if q_len == 0 {
            BLOSUM62_UNGAPPED_LAMBDA
        } else {
            precomputed_lambda_unbiased.unwrap_or_else(|| solve_ungapped_karlin_lambda(&rows))
        };
        let ungapped_lambda_ratio_unbiased = clamp_ungapped_lambda_ratio(lambda_unbiased);
        let score_scale_q10 = if q_len == 0 {
            1024
        } else {
            quantize_pssm_score_scale_q10(lambda_unbiased, gamma_gap)
        };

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
            ungapped_lambda_ratio_unbiased,
            gap_ka_model,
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

    fn from_rows_and_gaps(
        _query: &[Residue],
        rows: Vec<[i8; Residue::COUNT]>,
        col_gaps: Vec<QueryColGapPenalty>,
    ) -> Self {
        Self::from_rows_gaps_and_lambda(rows, col_gaps, None)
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

    /// Returns the unattenuated ungapped Karlin–Altschul $\lambda_{\text{PSSM}} / \lambda_{u,\text{B62}}$
    /// ratio strictly anchored to the unbiased PSSM rows (`INV-W1-PSSM-LAMBDA-1`): under Hauser et al.
    /// (2016) / `MMseqs2` `LocalSlidingWindow20`, negative local bias `b_i <= 0` is subtracted from
    /// raw scores while $\lambda$ stays fixed so biased-decoy significance strictly decreases.
    #[inline]
    #[must_use]
    pub const fn ungapped_lambda_ratio(&self, _comp_bias: CompositionBiasMode) -> f64 {
        self.ungapped_lambda_ratio_unbiased
    }

    /// Returns the full 5-parameter gap- and active-row-calibrated Karlin–Altschul model
    /// $(\lambda_{\text{eff}}, K_{\text{gap}}, H_{\text{gap}}, \alpha_{\text{gap}} / \lambda_{\text{gap}}, \beta_{\text{gap}})$
    /// for raw PSSM DP scores evaluated under `comp_bias` (`INV-3`).
    #[inline]
    #[must_use]
    pub fn calibrated_ka_model(&self, comp_bias: CompositionBiasMode) -> CalibratedKaModel {
        self.gap_ka_model
            .with_lambda_scale(self.ungapped_lambda_ratio(comp_bias))
    }

    /// Converts a raw PSSM DP score into the commensurate BLOSUM62 `(-11, -1)`-equivalent half-bit
    /// score preserving strict rank monotonicity with `bit_score` across Pass-1, Pass-2, and Pass-3
    /// (`S_eq = round((lambda_eff * raw + ln(K_11_1 / K_gap)) / lambda_11_1)` for `raw > 0`; `INV-3`).
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped strictly within [1.0, i32::MAX as f64] before casting to i32"
    )]
    pub fn score_to_blosum62_half_bits(
        &self,
        raw_score: i32,
        comp_bias: CompositionBiasMode,
    ) -> i32 {
        if raw_score <= 0 {
            return 0;
        }
        let model = self.calibrated_ka_model(comp_bias);
        let k_shift = (CalibratedKaModel::BLOSUM62_GAPPED_11_1.params.k / model.params.k).ln();
        let eq =
            (model.params.lambda * f64::from(raw_score) + k_shift) / BLOSUM62_GAPPED_LAMBDA_11_1;
        eq.round().clamp(1.0, f64::from(i32::MAX)) as i32
    }

    /// Exact minimal raw PSSM score whose Karlin–Altschul E-value under `calibrated_ka_model(comp_bias)`
    /// satisfies `e_value <= max_e_value`, upholding `INV-EVALUE-POLICY-DOMINANCE-1`.
    #[inline]
    #[must_use]
    pub fn min_raw_score_for_e_value(
        &self,
        query_len: u16,
        target_len: u16,
        db_total_residues: u64,
        db_num_seqs: u64,
        max_e_value: f64,
        comp_bias: CompositionBiasMode,
    ) -> i32 {
        min_raw_score_for_e_value_with_model(
            query_len,
            target_len,
            db_total_residues,
            db_num_seqs,
            max_e_value,
            self.calibrated_ka_model(comp_bias),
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

    /// Evaluates the exact **unclamped signed** local core-span Gotoh objective without local
    /// composition bias, preserving strict monotonicity when comparing negative-scoring misaligned
    /// transitive projections against positive-scoring Local Smith–Waterman realignments
    /// (`INV-REALIGN-TERMINAL-MARGIN-1`).
    #[must_use]
    pub fn score_a3m_row_gotoh_unbiased_signed(&self, a3m_row: &[u8]) -> i32 {
        self.score_a3m_row_gotoh_signed_with_bias(a3m_row, CompositionBiasMode::Disabled)
    }

    #[must_use]
    fn score_a3m_row_gotoh_with_bias(&self, a3m_row: &[u8], comp_bias: CompositionBiasMode) -> i32 {
        self.score_a3m_row_gotoh_signed_with_bias(a3m_row, comp_bias)
            .max(0)
    }

    #[must_use]
    fn score_a3m_row_gotoh_signed_with_bias(
        &self,
        a3m_row: &[u8],
        comp_bias: CompositionBiasMode,
    ) -> i32 {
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
            if b == b'X' {
                // IUPAC-IUBMB (1984) unobserved scaffold-gap column: advance `emitted_q_cols`
                // without scoring or breaking active deletion runs (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
                emitted_q_cols += 1;
                idx += 1;
            } else if b.is_ascii_uppercase() {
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

        total_score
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
        derive_extended_pssm_scores(&mut row);
        row
    }

    /// Synthesizes a single PSSM column row from observed column amino acid counts using
    /// PSI-BLAST probability-space pseudocount blending (Altschul et al. 1997, Eq. 2):
    /// `g_{c,a} = sum_b f_{c,b} * q(a | b)`, `Q_{c,a} = (alpha * f_{c,a} + beta * g_{c,a}) / (alpha + beta)`,
    /// and log-odds `round(ln(Q_{c,a} / p_a) / lambda_u)` (`lambda_u = 0.3176`) clamped to `[-12, 15]`.
    #[must_use]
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
        let lambda_unbiased = if q_len == 0 {
            BLOSUM62_UNGAPPED_LAMBDA
        } else {
            solve_ungapped_karlin_lambda_blosum62_query(query)
        };
        Self::from_rows_gaps_and_lambda(
            rows,
            vec![QueryColGapPenalty::DEFAULT; q_len],
            Some(lambda_unbiased),
        )
    }

    /// Computes the mean canonical column diversity (`mean_N_c` in `[1.0, 20.0]`) across query
    /// columns covered by at least one aligned centroid seed (`INV-PSSM-MEMBER-ENRICHED-SEED-1`).
    ///
    /// Runs in a single $O(L \cdot S)$ pass with `4 * query.len()` bytes of transient scratch and
    /// returns `1.0` when `query` or `seeds` is empty.
    #[must_use]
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
        let seq_weights = msa.compute_sequence_weights(query);
        let col_eff_obs = msa.compute_column_subset_eff_obs(query);
        let col_gaps = msa.derive_col_gap_penalties(q_len);

        let mut rows = Vec::with_capacity(q_len);
        for (qi, &q_res) in query.iter().enumerate() {
            if msa.match_sub_count[qi] == 0 {
                rows.push(BLOSUM62_SCORES[q_res.as_usize()]);
                continue;
            }
            let mut col_weights = [0.0f32; Residue::COUNT];
            col_weights[q_res.as_usize()] += seq_weights[0];
            for s_idx in 0..n_rows {
                let aa = msa.aligned_aa[s_idx * q_len + qi];
                if (aa as usize) < Residue::COUNT {
                    col_weights[aa as usize] += seq_weights[s_idx + 1];
                }
            }
            // Exact Altschul et al. (1997) / Schäffer et al. (2001) per-column reduced-MSA
            // independent observation count N_c (alpha = N_c - 1) over the column block C_c of
            // sequences spanning column qi (`INV-PSSM-NEFF-LINEAR-2`).
            let eff_obs = col_eff_obs[qi];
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

#[inline]
fn score_pass1_pssm_with_options(
    _query: &[Residue],
    pssm: &QueryPssmProfile,
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    scratch: &mut AlignerScratch,
) -> i32 {
    score_pass1_with_options(&pssm, centroid, precomputed_comp_bias, None, scratch).0
}

#[inline]
fn align_pssm_with_trace_into_scratch_with_options(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    centroid: &[Residue],
    precomputed_comp_bias: Option<&[i8]>,
    scratch: &mut AlignerScratch,
) -> CentroidAlignment {
    align_rows_with_trace(
        query,
        &pssm,
        centroid,
        precomputed_comp_bias,
        PrecomputedRowReuse::BuildFromQuery,
        scratch,
    )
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
    score_pass1_local_sw(&pssm, target, comp_bias, scratch)
}

#[cfg(test)]
fn fill_pssm_local_sw_trace_scalar(
    pssm: &QueryPssmProfile,
    target: &[Residue],
    comp_bias: &[i8],
    scratch: &mut AlignerScratch,
) -> LocalSwPeak {
    fill_local_sw_trace_scalar(&pssm, target, comp_bias, scratch)
}

/// Cohesive parameter bundle for two-pass Local Smith–Waterman Gotoh alignment of a
/// [`QueryPssmProfile`] against a cluster centroid producing a lossless [`CentroidAlignment`].
#[derive(Copy, Clone, Debug)]
pub struct PssmLocalCentroidSpec<'a> {
    pub opts: PssmAlignmentOptions<'a>,
    pub min_score: i32,
    pub precomputed_comp_bias: Option<&'a [i8]>,
    pub target_comp_bias: TargetCompBiasMode,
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
    let resolved_bias: &[i8] = match spec.precomputed_comp_bias {
        Some(bias) => bias,
        None => match spec.opts.comp_bias {
            CompositionBiasMode::LocalSlidingWindow20 => pssm.local_comp_bias(),
            CompositionBiasMode::Disabled => &[],
        },
    };
    let ScoringMode::StandardBlosum62 = spec.opts.scoring_mode;
    align_local_sw_centroid(
        query,
        &pssm,
        centroid,
        LocalSwCentroidDriverSpec {
            min_score: spec.min_score,
            min_pct_id: spec.opts.min_pct_id,
            comp_bias: resolved_bias,
            target_comp_bias: spec.target_comp_bias,
            centroid_entropy_bins: spec.opts.centroid_entropy_bins,
            pass1_profile: None,
            gate_mode: Pass1GateMode::Always,
        },
        scratch,
    )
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
    pub target_comp_bias: TargetCompBiasMode,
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

    let peak = rescore_and_fill_local_sw_trace(
        &pssm,
        &target[..target_len],
        LocalSwTargetRescoreSpec {
            comp_bias: resolved_bias,
            effective_min,
            pass1_score: Some(pass1_score),
            target_comp_bias: opts.target_comp_bias,
        },
        scratch,
    )?;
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
    let gapped_aln_cols = clipped_cigar.as_ref().map_or(aligned_cols, |c| {
        usize::try_from(c.aln_len)
            .unwrap_or(aligned_cols)
            .max(aligned_cols)
    });
    let pct_id_aligned = super::joint_3di_dp::gapped_alignment_pct_id(matches_1d, gapped_aln_cols);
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
        if b == b'X' {
            q_col += 1;
        } else if b.is_ascii_uppercase() {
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
        QueryColGapPenalty, QueryPssmProfile, ScoringMode, TargetCompBiasMode,
        align_pssm_to_centroid_with_score_floor, score_pass1_pssm_with_options,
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
        use super::{BLOSUM62_BG_PER_100K, solve_ungapped_karlin_lambda};

        fn naive_karlin_lambda(rows: &[[i8; Residue::COUNT]]) -> f64 {
            if rows.is_empty() {
                return BLOSUM62_UNGAPPED_LAMBDA;
            }
            let mut pos_check = 0.0f64;
            let mut mean_score = 0.0f64;
            for r in rows {
                for (a, &p_100k) in BLOSUM62_BG_PER_100K.iter().enumerate() {
                    let p = f64::from(p_100k) * 1.0e-5;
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
            for _ in 0..52 {
                let mid = f64::midpoint(lo, hi);
                let mut sum = 0.0f64;
                for r in rows {
                    for (a, &p_100k) in BLOSUM62_BG_PER_100K.iter().enumerate() {
                        sum += (f64::from(p_100k) * 1.0e-5) * (mid * f64::from(r[a])).exp();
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
            (lam_hist - lam_naive).abs() < 1e-10,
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
            (lam_ext_hist - lam_ext_naive).abs() < 1e-10,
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
                    target_comp_bias: TargetCompBiasMode::Disabled,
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
                target_comp_bias: TargetCompBiasMode::Disabled,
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
                    target_comp_bias: TargetCompBiasMode::Disabled,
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
            BLOSUM62_BG_PER_100K, BLOSUM62_BG_PROBS, compute_profile_local_composition_bias,
        };
        use crate::search::stats::compute_local_composition_bias;

        for a in 0..20 {
            let prob_f = (BLOSUM62_BG_PER_100K[a] as f32) * 1.0e-5;
            assert!((prob_f - BLOSUM62_BG_PROBS[a]).abs() < 1e-7);
        }

        // When rows[j] == BLOSUM62_SCORES[query[j]], every canonical BLOSUM62 diagonal is >= 4
        // (>= MIN_CONSENSUS_PROFILE_SCORE = 3), so applying the single-sequence `+1` deadzone to
        // profile bias agrees bit-for-bit with single-sequence `compute_local_composition_bias`
        // across stack (<=512) and heap (>512) paths.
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
            let deadzoned_profile: Vec<i8> = pssm
                .local_comp_bias()
                .iter()
                .map(|&b| crate::search::stats::apply_local_comp_bias_deadzone(b))
                .collect();
            assert_eq!(deadzoned_profile, single_bias);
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
    fn profile_comp_bias_preserves_sub_1_5_half_bit_excess_without_single_seq_deadzone() {
        // Acidic globular profile (2O5H_A-style ~21% D+E interspersed with variable loop columns):
        // peaked acidic columns have genuine `[0.5, 1.5)` half-bit local excess after
        // `VARIABLE_BG_PROFILE_AA` dilution and must retain `-1` bias rather than being zeroed
        // by a single-sequence `+1` deadzone, while variable columns remain `0`.
        let mut var_row = [-1i8; Residue::COUNT];
        var_row[Residue::A.as_usize()] = 2;
        var_row[Residue::G.as_usize()] = 2;
        let e_row = BLOSUM62_SCORES[Residue::E.as_usize()];
        let d_row = BLOSUM62_SCORES[Residue::D.as_usize()];
        let mut rows = Vec::with_capacity(30);
        for idx in 0..30 {
            rows.push(match idx % 5 {
                0 => e_row,
                2 => d_row,
                _ => var_row,
            });
        }
        let mut bias = Vec::new();
        super::compute_profile_local_composition_bias(&rows, &mut bias);
        assert_eq!(bias.len(), 30);
        assert!(
            bias[15] <= -1,
            "peaked acidic profile column must retain <= -1 local bias without single-seq deadzone, got {}",
            bias[15]
        );
        assert_eq!(
            bias[16], 0,
            "variable background profile column must remain 0"
        );
    }

    #[test]
    fn single_counted_insertion_blocks_right_flank_core_gap_tightening() {
        use super::{ProjectedSeedMsa, PssmProjectedRowMeta};
        use crate::types::DeltaOp;

        // Verify that a conserved interior insertion between `q_prev = 3` and `q_pos = 4`
        // keeps `insert_events` strictly single-counted at `q_prev` (`1` event/centroid, `0` at
        // `q_pos`), yet blocks `-14/-2` core gap tightening on BOTH bordering columns `3` and `4`
        // while still tightening untouched high-occupancy interior columns (`1`, `6`).
        let q_len = 8usize;
        let mut seed_msa = ProjectedSeedMsa {
            aligned_aa: vec![0u8; 10 * q_len],
            row_meta: vec![
                PssmProjectedRowMeta {
                    weight_member_count: 1,
                    pct_id_aligned: 60,
                    parent_seed_idx: None,
                };
                10
            ],
            match_sub_count: vec![10u16; q_len],
            delete_events: vec![0u16; q_len],
            insert_events: vec![0u16; q_len],
            n_kept_centroids: 10,
        };
        // Record 1 single-counted interior insertion at `q_pos = 4` (stored at `q_prev = 3`):
        // below `0.15` softening (`1/10 = 0.10`), so without the bordering-junction guard both
        // columns `4` (right flank) and `6` (core) would get slammed with `-14/-2`.
        ProjectedSeedMsa::record_interior_indel_op(
            &DeltaOp::Insert {
                residues: vec![Residue::K, Residue::V],
            },
            4,
            q_len,
            &mut seed_msa.delete_events,
            &mut seed_msa.insert_events,
        );
        assert_eq!(seed_msa.insert_events[3], 1);
        assert_eq!(seed_msa.insert_events[4], 0);
        assert_eq!(seed_msa.insert_events.iter().copied().sum::<u16>(), 1);

        let col_gaps = seed_msa.derive_col_gap_penalties(q_len);
        assert_eq!(
            col_gaps[3],
            QueryColGapPenalty::DEFAULT,
            "left flank q_prev must not tighten to -14/-2"
        );
        assert_eq!(
            col_gaps[4],
            QueryColGapPenalty::DEFAULT,
            "right flank q_pos bordering an insertion junction must not tighten to -14/-2"
        );
        assert!(
            col_gaps[6].gap_open <= -13 && col_gaps[6].gap_ext == -2,
            "untouched high-occupancy core column must still tighten, got {:?}",
            col_gaps[6]
        );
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
        assert!(single_poly_e[20] <= -3);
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
        assert!(poly_q_pssm.local_comp_bias()[16] <= -6);
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Test expected Q10 ratios are clamped to [0.25, 1.50] * 1024.0 ([256, 1536]) before u16 cast"
    )]
    fn test_pssm_gap_lambda_ncbi_table_concavity_and_uniform_exactness() {
        use super::{
            BLOSUM62_GAPPED_LAMBDA_9_1, BLOSUM62_GAPPED_LAMBDA_10_1, BLOSUM62_GAPPED_LAMBDA_11_1,
            BLOSUM62_UNGAPPED_LAMBDA, MIN_LOGARITHMIC_GAP_OPEN_PENALTY,
            compute_gap_lambda_attenuation, compute_pssm_score_scale_q10,
            solve_ungapped_karlin_lambda,
        };

        let lambdas = [
            BLOSUM62_GAPPED_LAMBDA_11_1,
            BLOSUM62_GAPPED_LAMBDA_10_1,
            BLOSUM62_GAPPED_LAMBDA_9_1,
        ];
        for w in lambdas.windows(2) {
            assert!(w[1] < w[0]);
        }
        assert!((lambdas[2] - lambdas[1]) <= (lambdas[1] - lambdas[0]) + 1e-12);

        let query: Vec<Residue> = (0..40).map(|i| Residue::ALL[(i * 7 + 3) % 20]).collect();
        let b62_rows: Vec<[i8; Residue::COUNT]> = query
            .iter()
            .map(|&q| BLOSUM62_SCORES[q.as_usize()])
            .collect();
        assert_eq!(
            super::solve_ungapped_karlin_lambda_blosum62_query(&query).to_bits(),
            solve_ungapped_karlin_lambda(&b62_rows).to_bits()
        );
        let ungapped_ratio = solve_ungapped_karlin_lambda(&b62_rows) / BLOSUM62_UNGAPPED_LAMBDA;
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
        let expected_default_q10 = (ungapped_ratio.clamp(0.25, 1.50) * 1024.0).round() as u16;
        assert_eq!(
            compute_pssm_score_scale_q10(&b62_rows, &default_gaps),
            expected_default_q10
        );
        assert_eq!(
            compute_pssm_score_scale_q10(&b62_rows, &tight_gaps),
            expected_default_q10
        );

        // Softened gap-open values clamp strictly at the -9/-1 logarithmic Karlin-Altschul floor
        for &(open, expected_lam) in &[
            (-11i8, BLOSUM62_GAPPED_LAMBDA_11_1),
            (-10, BLOSUM62_GAPPED_LAMBDA_10_1),
            (-9, BLOSUM62_GAPPED_LAMBDA_9_1),
            (-8, BLOSUM62_GAPPED_LAMBDA_9_1),
            (-7, BLOSUM62_GAPPED_LAMBDA_9_1),
            (-4, BLOSUM62_GAPPED_LAMBDA_9_1),
        ] {
            let gaps = vec![
                QueryColGapPenalty {
                    gap_open: open,
                    gap_ext: -1,
                };
                40
            ];
            let expected_ratio = expected_lam / BLOSUM62_GAPPED_LAMBDA_11_1;
            let expected_q10 =
                ((ungapped_ratio * expected_ratio).clamp(0.25, 1.50) * 1024.0).round() as u16;
            assert!((compute_gap_lambda_attenuation(40, &gaps) - expected_ratio).abs() < 1e-12);
            assert_eq!(compute_pssm_score_scale_q10(&b62_rows, &gaps), expected_q10);

            // Profile construction enforces gap_open <= -9 even when passed -7/-4
            let pssm = QueryPssmProfile::from_rows_and_gaps(&query, b62_rows.clone(), gaps);
            for qi in 0..40 {
                assert!(
                    pssm.col_gap_penalty(qi).gap_open <= MIN_LOGARITHMIC_GAP_OPEN_PENALTY,
                    "column {qi} gap_open {} escaped logarithmic floor {MIN_LOGARITHMIC_GAP_OPEN_PENALTY}",
                    pssm.col_gap_penalty(qi).gap_open
                );
            }
        }
    }

    #[test]
    fn test_pssm_gap_lambda_linear_attenuation_and_schaffer_composition_preservation() {
        use super::{
            BLOSUM62_GAPPED_LAMBDA_9_1, BLOSUM62_GAPPED_LAMBDA_11_1,
            compute_gap_lambda_attenuation, compute_pssm_score_scale_q10,
        };

        // 1. Linear in f_soft for short (< 20-col) softened runs, and conservatively anchored at
        //    NCBI (9,1) for any contiguous >= 20-col softened subdomain (`INV-W1-PSSM-GAP-SUBDOMAIN-2`).
        let d_9 = 1.0 - (BLOSUM62_GAPPED_LAMBDA_9_1 / BLOSUM62_GAPPED_LAMBDA_11_1);
        for &(n_soft, q_len) in &[(0usize, 100usize), (5, 100), (10, 100), (19, 100)] {
            let mut gaps = vec![QueryColGapPenalty::DEFAULT; q_len];
            for g in &mut gaps[..n_soft] {
                g.gap_open = -9;
            }
            let f_soft = (n_soft as f64) / (q_len as f64);
            let expected = 1.0 - f_soft * d_9;
            let got = compute_gap_lambda_attenuation(q_len, &gaps);
            assert!(
                (got - expected).abs() < 1e-12,
                "f_soft={f_soft}: expected linear gamma={expected}, got {got}"
            );
        }
        for &(n_soft, q_len) in &[(20usize, 100usize), (50, 100), (100, 100)] {
            let mut gaps = vec![QueryColGapPenalty::DEFAULT; q_len];
            for g in &mut gaps[..n_soft] {
                g.gap_open = -9;
            }
            let expected = 1.0 - d_9;
            let got = compute_gap_lambda_attenuation(q_len, &gaps);
            assert!(
                (got - expected).abs() < 1e-12,
                "contiguous n_soft={n_soft} >= 20 must cap gamma at NCBI (9,1)={expected}, got {got}"
            );
        }

        // 2. Schaffer et al. (2001) Eq. 3 rescaling preserves query composition against canonical
        //    Robinson & Robinson (1991) `BLOSUM62_UNGAPPED_LAMBDA = 0.317605957...`:
        //    - Polar/acidic Ser/Glu/Asp-rich query -> lower lambda -> q10 < 900;
        //    - Hydrophobic aliphatic Leu/Ile/Val TM query -> higher lambda -> q10 > 1100.
        let mut polar_acidic_query = Vec::with_capacity(100);
        polar_acidic_query.extend(std::iter::repeat_n(Residue::E, 40));
        polar_acidic_query.extend(std::iter::repeat_n(Residue::S, 35));
        polar_acidic_query.extend(std::iter::repeat_n(Residue::D, 25));
        let polar_acidic_rows: Vec<[i8; Residue::COUNT]> = polar_acidic_query
            .iter()
            .map(|&q| BLOSUM62_SCORES[q.as_usize()])
            .collect();
        let default_100 = vec![QueryColGapPenalty::DEFAULT; 100];
        let polar_acidic_q10 = compute_pssm_score_scale_q10(&polar_acidic_rows, &default_100);
        assert!(
            polar_acidic_q10 < 900,
            "polar/acidic Ser-Glu-Asp query must rescale strictly below 1024 under R&R (got {polar_acidic_q10})"
        );

        let mut tm_query = Vec::with_capacity(100);
        tm_query.extend(std::iter::repeat_n(Residue::L, 50));
        tm_query.extend(std::iter::repeat_n(Residue::I, 25));
        tm_query.extend(std::iter::repeat_n(Residue::V, 25));
        let tm_rows: Vec<[i8; Residue::COUNT]> = tm_query
            .iter()
            .map(|&q| BLOSUM62_SCORES[q.as_usize()])
            .collect();
        let tm_q10 = compute_pssm_score_scale_q10(&tm_rows, &default_100);
        assert!(
            tm_q10 > 1100,
            "hydrophobic TM Leu-Ile-Val query must rescale strictly above 1024 under R&R (got {tm_q10})"
        );

        // 3. Monotonicity & rescale/inverse roundtrip
        let query: Vec<Residue> = (0..40).map(|i| Residue::ALL[(i * 7 + 3) % 20]).collect();
        let b62_rows: Vec<[i8; Residue::COUNT]> = query
            .iter()
            .map(|&q| BLOSUM62_SCORES[q.as_usize()])
            .collect();
        let mut prev_gamma = 1.0f64;
        let mut prev_q10 = u16::MAX;
        for n_soft in [0usize, 4, 10, 20, 30, 40] {
            let mut gaps = vec![QueryColGapPenalty::DEFAULT; 40];
            for g in &mut gaps[..n_soft] {
                g.gap_open = -9;
            }
            let gamma = compute_gap_lambda_attenuation(40, &gaps);
            let q10 = compute_pssm_score_scale_q10(&b62_rows, &gaps);
            assert!(gamma <= prev_gamma);
            assert!(q10 <= prev_q10);
            if n_soft > 0 {
                assert!(gamma < 1.0);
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
                target_comp_bias: TargetCompBiasMode::Disabled,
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
                target_comp_bias: TargetCompBiasMode::Disabled,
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
                target_comp_bias: TargetCompBiasMode::Disabled,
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
                    target_comp_bias: TargetCompBiasMode::Disabled,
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
                target_comp_bias: TargetCompBiasMode::Disabled,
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
                target_comp_bias: TargetCompBiasMode::Disabled,
            },
            &mut scratch,
        )
        .expect("prefix subslice Local SW alignment");
        assert_eq!(aln.score, expected);
    }

    #[test]
    fn pssm_target_seg20_and_comp_bias_rejects_sponges_and_preserves_homologs() {
        use super::{
            PssmLocalCentroidSpec, PssmLocalSwOptions, align_pssm_local_sw_centroid,
            align_pssm_local_sw_with_score_floor,
        };
        use crate::delta::decode_sequence;

        let parse = |s: &str| -> Vec<Residue> {
            s.bytes()
                .map(|b| Residue::from_ascii(b).expect("valid aa"))
                .collect()
        };
        let query =
            parse("MKELDAQVRKLEEWGITPENFKRALQDMVSKYGHEIAELKDRVTFENQSLAGKMPWRYDEVIQALHKEFPD");
        let pssm = QueryPssmProfile::from_query_blosum62_prior(&query);
        let mut scratch = AlignerScratch::new();

        for (label, decoy) in [
            ("poly_e", vec![Residue::E; 45]),
            ("poly_q", vec![Residue::Q; 45]),
            (
                "ekl_sponge",
                parse("LEEEDEKLEEKKLKEELEEELEEKEKFEELKEEELEKLKKEELKELD"),
            ),
        ] {
            let centroid_masked = align_pssm_local_sw_centroid(
                &query,
                &pssm,
                &decoy,
                PssmLocalCentroidSpec {
                    opts: PssmAlignmentOptions {
                        min_pct_id: 0,
                        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                        scoring_mode: ScoringMode::StandardBlosum62,
                        centroid_entropy_bins: None,
                    },
                    min_score: 20,
                    precomputed_comp_bias: None,
                    target_comp_bias: TargetCompBiasMode::Seg20AndLocalSlidingWindow20,
                },
                &mut scratch,
            );
            assert!(
                centroid_masked.is_none(),
                "PSSM centroid Local SW must reject {label} decoy"
            );

            let template_masked = align_pssm_local_sw_with_score_floor(
                &query,
                &pssm,
                &decoy,
                PssmLocalSwOptions {
                    comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                    min_score: 20,
                    precomputed_comp_bias: None,
                    striped_pass1: pssm.striped_local_sw_local_bias(),
                    target_comp_bias: TargetCompBiasMode::Seg20AndLocalSlidingWindow20,
                },
                &mut scratch,
            );
            assert!(
                template_masked.is_none(),
                "PSSM template Local SW must reject {label} decoy"
            );
        }

        // Hybrid target (poly-E flanks + globular core) passes with lossless SequenceDelta
        let mut hybrid = vec![Residue::E; 35];
        hybrid.extend_from_slice(&query[10..55]);
        hybrid.extend_from_slice(&[Residue::E; 35]);
        let hyb = align_pssm_local_sw_centroid(
            &query,
            &pssm,
            &hybrid,
            PssmLocalCentroidSpec {
                opts: PssmAlignmentOptions {
                    min_pct_id: 0,
                    comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: None,
                },
                min_score: 40,
                precomputed_comp_bias: None,
                target_comp_bias: TargetCompBiasMode::Seg20AndLocalSlidingWindow20,
            },
            &mut scratch,
        )
        .expect("PSSM hybrid target must recover homologous core");
        assert_eq!(
            decode_sequence(&query, &hyb.query_to_centroid).expect("lossless PSSM hybrid decode"),
            hybrid
        );
    }

    #[test]
    fn pssm_target_seg20_masking_is_strictly_monotonic_without_mismatch_inflation() {
        use super::{PssmLocalCentroidSpec, align_pssm_local_sw_centroid};

        let parse = |s: &str| -> Vec<Residue> {
            s.bytes()
                .map(|b| Residue::from_ascii(b).expect("valid aa"))
                .collect()
        };
        let mut scratch = AlignerScratch::new();
        // Strict non-inflation monotonicity: conserved hydrophobic PSSM bridged by a SEG-20 poly-E
        // tract in target must NEVER score higher under Seg20AndLocalSlidingWindow20 than Disabled.
        let mut bridge_q = parse("MKWVFISLLFLFSSAYSRGVFRR");
        bridge_q.extend_from_slice(&parse("WWWWWWWWWWCCCCCCCCCC"));
        bridge_q.extend_from_slice(&parse("CPQWRTYHNMKDFGLVASTIWYQ"));
        let mut bridge_t = parse("MKWVFISLLFLFSSAYSRGVFRR");
        bridge_t.extend_from_slice(&[Residue::E; 20]);
        bridge_t.extend_from_slice(&parse("CPQWRTYHNMKDFGLVASTIWYQ"));
        let mut rows: Vec<[i8; Residue::COUNT]> = bridge_q
            .iter()
            .map(|&r| BLOSUM62_SCORES[r.as_usize()])
            .collect();
        for row in rows.iter_mut().skip(23).take(20) {
            row[Residue::E.as_usize()] = -10;
        }
        let col_gaps = vec![QueryColGapPenalty::DEFAULT; bridge_q.len()];
        let sharp_pssm = QueryPssmProfile::from_rows_and_gaps(&bridge_q, rows, col_gaps);
        let unmasked = align_pssm_local_sw_centroid(
            &bridge_q,
            &sharp_pssm,
            &bridge_t,
            PssmLocalCentroidSpec {
                opts: PssmAlignmentOptions {
                    min_pct_id: 0,
                    comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: None,
                },
                min_score: 1,
                precomputed_comp_bias: None,
                target_comp_bias: TargetCompBiasMode::Disabled,
            },
            &mut scratch,
        )
        .expect("unmasked bridge");
        let masked = align_pssm_local_sw_centroid(
            &bridge_q,
            &sharp_pssm,
            &bridge_t,
            PssmLocalCentroidSpec {
                opts: PssmAlignmentOptions {
                    min_pct_id: 0,
                    comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: None,
                },
                min_score: 1,
                precomputed_comp_bias: None,
                target_comp_bias: TargetCompBiasMode::Seg20AndLocalSlidingWindow20,
            },
            &mut scratch,
        )
        .expect("masked bridge");
        assert!(
            masked.score <= unmasked.score,
            "SEG-20 masking must never inflate negative PSSM mismatches: masked={} > unmasked={}",
            masked.score,
            unmasked.score
        );
    }

    #[test]
    fn test_column_subset_eff_obs_eliminates_cross_domain_leakage_in_two_domain_protein() {
        use super::{
            PSSM_PROJECTED_GAP_BYTE, ProjectedSeedMsa, PssmProjectedMemberSlab,
            PssmProjectedRowMeta,
        };

        // 2-domain query: Domain A (`0..50`, sparse 1-homolog) + Domain B (`50..150`, deep 40-homolog).
        let dom_a_len = 50usize;
        let dom_b_len = 100usize;
        let q_len = dom_a_len + dom_b_len;
        let query: Vec<Residue> = (0..q_len).map(|i| Residue::ALL[(i * 7 + 3) % 20]).collect();

        // Single full-length multi-domain homolog spanning BOTH Domain A and Domain B (identical to query).
        let full_row: Vec<u8> = query.iter().map(|r| r.as_u8()).collect();
        let full_meta = PssmProjectedRowMeta {
            weight_member_count: 1,
            pct_id_aligned: 100,
            parent_seed_idx: None,
        };

        // Case 1: Only the single full-length homolog (no Domain B depth).
        let msa_sparse = ProjectedSeedMsa::from_seeds_and_members(
            q_len,
            &[],
            PssmProjectedMemberSlab {
                aligned_aa: &full_row,
                row_meta: &[full_meta],
            },
        );
        let nc_sparse = msa_sparse.compute_column_subset_eff_obs(&query);
        for (c, &nc) in nc_sparse.iter().enumerate() {
            assert!(
                (nc - 1.0).abs() < 1e-6,
                "single identical full-length homolog must yield N_c = 1.0 at col {c}, got {nc}"
            );
        }

        // Case 2: Same single full-length homolog PLUS 40 hypervariable Domain-B-only homologs
        // (`0..50` all gaps, `50..150` spanning 18 distinct canonical residues per column).
        let mut slab = Vec::with_capacity(41 * q_len);
        let mut meta = Vec::with_capacity(41);
        slab.extend_from_slice(&full_row);
        meta.push(full_meta);
        for h in 0..40usize {
            let mut row = vec![PSSM_PROJECTED_GAP_BYTE; q_len];
            for (qi, slot) in row.iter_mut().enumerate().skip(dom_a_len) {
                // Conserve col 60 while varying all other Domain B columns across 18 distinct AAs.
                *slot = if qi == 60 {
                    query[qi].as_u8()
                } else {
                    Residue::ALL[(qi + h) % 18].as_u8()
                };
            }
            slab.extend_from_slice(&row);
            meta.push(PssmProjectedRowMeta {
                weight_member_count: 1,
                pct_id_aligned: 35,
                parent_seed_idx: None,
            });
        }
        let msa_deep_b = ProjectedSeedMsa::from_seeds_and_members(
            q_len,
            &[],
            PssmProjectedMemberSlab {
                aligned_aa: &slab,
                row_meta: &meta,
            },
        );
        let nc_deep_b = msa_deep_b.compute_column_subset_eff_obs(&query);

        // Domain A (`0..50`) MUST remain strictly bounded at ~1.0 (bit-identical to sparse case),
        // completely insulated from the 40 hypervariable Domain B homologs!
        for (c, &nc_val) in nc_deep_b.iter().enumerate().take(dom_a_len) {
            assert!(
                (nc_val - 1.0).abs() < 1e-6,
                "Domain A col {c} leaked Domain B diversity: N_c={nc_val} (expected 1.0)"
            );
        }
        // Domain B (`50..150`) MUST reflect deep Domain B diversity (> 10.0) undiluted by Domain A!
        for (c, &nc_val) in nc_deep_b.iter().enumerate().skip(dom_a_len) {
            assert!(
                nc_val > 10.0,
                "Domain B col {c} must reflect deep Domain B diversity (> 10.0), got {nc_val}"
            );
        }

        // Verify end-to-end PSSM rows: Domain A stays at BLOSUM62 prior while conserved Domain B col 60 lifts!
        let prior = QueryPssmProfile::from_query_blosum62_prior(&query);
        let pssm_deep_b = QueryPssmProfile::from_seeds_and_projected_members(
            &query,
            &[],
            PssmProjectedMemberSlab {
                aligned_aa: &slab,
                row_meta: &meta,
            },
        );
        for c in 0..dom_a_len {
            assert_eq!(
                &pssm_deep_b.row(c)[..20],
                &prior.row(c)[..20],
                "Domain A col {c} with N_c = 1.0 (alpha = 0) must equal canonical BLOSUM62 prior"
            );
        }
        let q60 = query[60].as_usize();
        assert!(
            pssm_deep_b.row(60)[q60] > prior.row(60)[q60],
            "Conserved Domain B col 60 must lift above BLOSUM62 prior ({} vs {})",
            pssm_deep_b.row(60)[q60],
            prior.row(60)[q60]
        );
    }

    #[test]
    fn test_column_subset_eff_obs_large_gapped_linear_invariance_and_all_x_safety() {
        use super::{
            PSSM_PROJECTED_GAP_BYTE, ProjectedSeedMsa, PssmProjectedMemberSlab,
            PssmProjectedRowMeta,
        };

        // L = 1,024, S = 80 (> 64 rows) with staggered domain extents and scattered interior gaps.
        let q_len = 1_024usize;
        let n_rows = 80usize;
        let mut query: Vec<Residue> = (0..q_len)
            .map(|i| Residue::ALL[(i * 11 + 5) % 20])
            .collect();
        // Mark an all-X tract to verify zero division-by-zero / NaN.
        for slot in query.iter_mut().take(16) {
            *slot = Residue::X;
        }

        let mut rows_vec: Vec<Vec<u8>> = Vec::with_capacity(n_rows);
        for s in 0..n_rows {
            let mut row = vec![PSSM_PROJECTED_GAP_BYTE; q_len];
            let start = (s * 7) % 300;
            let end = (start + 200 + (s * 13) % 500).min(q_len);
            for (qi, slot) in row.iter_mut().enumerate().take(end).skip(start) {
                // Scattered interior deletions every 17th position.
                if (qi + s) % 17 == 0 {
                    continue;
                }
                *slot = if qi < 16 {
                    Residue::X.as_u8()
                } else {
                    Residue::ALL[(qi + s * 3) % 20].as_u8()
                };
            }
            rows_vec.push(row);
        }

        let build_nc = |ordered_rows: &[Vec<u8>]| -> Vec<f32> {
            let mut slab = Vec::with_capacity(ordered_rows.len() * q_len);
            let mut meta = Vec::with_capacity(ordered_rows.len());
            for r in ordered_rows {
                slab.extend_from_slice(r);
                meta.push(PssmProjectedRowMeta {
                    weight_member_count: 1,
                    pct_id_aligned: 40,
                    parent_seed_idx: None,
                });
            }
            let msa = ProjectedSeedMsa::from_seeds_and_members(
                q_len,
                &[],
                PssmProjectedMemberSlab {
                    aligned_aa: &slab,
                    row_meta: &meta,
                },
            );
            msa.compute_column_subset_eff_obs(&query)
        };

        let nc_fwd = build_nc(&rows_vec);
        let mut rev_rows = rows_vec.clone();
        rev_rows.reverse();
        let nc_rev = build_nc(&rev_rows);

        assert_eq!(nc_fwd.len(), q_len);
        for (c, (&a, &b)) in nc_fwd.iter().zip(nc_rev.iter()).enumerate() {
            assert!(a.is_finite() && (1.0..=20.0).contains(&a), "col {c}: {a}");
            assert!(
                (a - b).abs() < 1e-6,
                "row-permutation invariance violated at col {c}: {a} vs {b}"
            );
        }

        // Duplicate clones of existing rows must leave N_c bit-identical.
        let mut cloned_rows = rows_vec.clone();
        cloned_rows.push(rows_vec[0].clone());
        cloned_rows.push(rows_vec[40].clone());
        let nc_cloned = build_nc(&cloned_rows);
        assert_eq!(nc_fwd, nc_cloned, "cloning rows must leave N_c invariant");
    }

    #[test]
    fn d3_h4_gapped_rows_excluded_from_sc_and_column_derived_extended_pssm_scores() {
        use super::{
            PSSM_PROJECTED_GAP_BYTE, ProjectedSeedMsa, PssmProjectedMemberSlab,
            PssmProjectedRowMeta,
        };

        // (a) Schäffer et al. (2001) reduced-MSA S_c gap exclusion:
        // 40-col query. 10 full-length homologs span 0..40 with 10 distinct AAs in cols 0..40
        // EXCEPT column 20 is conserved (identical to query). Add a narrow fragment spanning
        // 18..=22 that has a GAP at col 20 (residues only at 18, 19, 21, 22) and identical AAs
        // to query at 18..22. Previously the fragment was wrongly included in S_20, collapsing
        // C_20 from [0, 39] down to [18, 22] and distorting N_20!
        let q_len = 40usize;
        let query: Vec<Residue> = (0..q_len).map(|i| Residue::ALL[i % 20]).collect();
        let meta_entry = PssmProjectedRowMeta {
            weight_member_count: 1,
            pct_id_aligned: 40,
            parent_seed_idx: None,
        };

        let mut base_slab = Vec::with_capacity(10 * q_len);
        let mut base_meta = Vec::with_capacity(10);
        for h in 0..10usize {
            let mut row = vec![PSSM_PROJECTED_GAP_BYTE; q_len];
            for (qi, slot) in row.iter_mut().enumerate() {
                *slot = if (18..=22).contains(&qi) {
                    // Conserve narrow 18..=22 window (diversity = 1) while diversifying 0..18 & 23..40
                    query[qi].as_u8()
                } else {
                    Residue::ALL[(qi + h + 1) % 20].as_u8()
                };
            }
            base_slab.extend_from_slice(&row);
            base_meta.push(meta_entry);
        }
        let nc_without_gapped = ProjectedSeedMsa::from_seeds_and_members(
            q_len,
            &[],
            PssmProjectedMemberSlab {
                aligned_aa: &base_slab,
                row_meta: &base_meta,
            },
        )
        .compute_column_subset_eff_obs(&query);

        // Add narrow fragment spanning 18..=22 with an internal gap at col 20:
        let mut frag = vec![PSSM_PROJECTED_GAP_BYTE; q_len];
        for qi in [18usize, 19, 21, 22] {
            frag[qi] = query[qi].as_u8();
        }
        let mut with_frag_slab = base_slab.clone();
        with_frag_slab.extend_from_slice(&frag);
        let mut with_frag_meta = base_meta.clone();
        with_frag_meta.push(meta_entry);

        let nc_with_gapped = ProjectedSeedMsa::from_seeds_and_members(
            q_len,
            &[],
            PssmProjectedMemberSlab {
                aligned_aa: &with_frag_slab,
                row_meta: &with_frag_meta,
            },
        )
        .compute_column_subset_eff_obs(&query);

        // At col 20 (where fragment is gapped), N_20 MUST be bit-identical to baseline (> 8.0)
        // and NOT collapsed to 1.0 by the narrow 18..=22 fragment!
        assert!(
            nc_without_gapped[20] > 8.0,
            "baseline N_20 should reflect full 40-col diversity, got {}",
            nc_without_gapped[20]
        );
        assert!(
            (nc_with_gapped[20] - nc_without_gapped[20]).abs() < 1e-6,
            "row gapped at col 20 must be excluded from S_20 (got {} vs baseline {})",
            nc_with_gapped[20],
            nc_without_gapped[20]
        );
    }

    #[test]
    fn d3_h4_checkerboard_guard_abutting_domain_isolation() {
        use super::{
            PSSM_PROJECTED_GAP_BYTE, ProjectedSeedMsa, PssmProjectedMemberSlab,
            PssmProjectedRowMeta,
        };

        let meta_entry = PssmProjectedRowMeta {
            weight_member_count: 1,
            pct_id_aligned: 40,
            parent_seed_idx: None,
        };
        let cb_len = 360usize;
        let cb_query: Vec<Residue> = (0..cb_len)
            .map(|i| Residue::ALL[(i * 7 + 1) % 20])
            .collect();
        // Domain A ([1, 179]): checkerboard with 90 runs/row ending at col 179;
        // Domain B ([180, 359]): immediately abutting gap-free 180-col domain (zero gap columns
        // between domains) with non-uniform diversity so exact vs K=64 subsampling would differ.
        let mut cb_rows = Vec::new();
        for h in 0..6usize {
            let mut row = vec![PSSM_PROJECTED_GAP_BYTE; cb_len];
            for qi in (1..180).step_by(2) {
                row[qi] = Residue::ALL[(qi + h) % 20].as_u8();
            }
            cb_rows.push(row);
        }
        let build_cb = |rows: &[Vec<u8>]| -> Vec<f32> {
            let slab: Vec<u8> = rows.iter().flat_map(|r| r.iter().copied()).collect();
            let meta = vec![meta_entry; rows.len()];
            ProjectedSeedMsa::from_seeds_and_members(
                cb_len,
                &[],
                PssmProjectedMemberSlab {
                    aligned_aa: &slab,
                    row_meta: &meta,
                },
            )
            .compute_column_subset_eff_obs(&cb_query)
        };
        let cb_base = build_cb(&cb_rows);
        let mut cb_rev = cb_rows.clone();
        cb_rev.reverse();
        assert_eq!(
            cb_base,
            build_cb(&cb_rev),
            "checkerboard permutation invariance"
        );
        let mut cb_cloned = cb_rows.clone();
        cb_cloned.push(cb_rows[0].clone());
        assert_eq!(
            cb_base,
            build_cb(&cb_cloned),
            "checkerboard clone invariance"
        );
        let mut dom_b_rows = Vec::new();
        for h in 0..8usize {
            let mut row = vec![PSSM_PROJECTED_GAP_BYTE; cb_len];
            for (qi, slot) in row.iter_mut().enumerate().skip(180) {
                *slot = if qi % 5 == 0 {
                    Residue::ALL[(qi + h) % 20].as_u8()
                } else {
                    cb_query[qi].as_u8()
                };
            }
            dom_b_rows.push(row);
        }
        let dom_b_only = build_cb(&dom_b_rows);
        let mut cb_plus_dom_b = cb_rows.clone();
        cb_plus_dom_b.extend(dom_b_rows);
        let cb_with_b = build_cb(&cb_plus_dom_b);
        assert_eq!(
            &cb_base[..180],
            &cb_with_b[..180],
            "immediately abutting disjoint Domain B must never perturb checkerboard Domain A"
        );
        assert_eq!(
            &dom_b_only[180..],
            &cb_with_b[180..],
            "immediately abutting checkerboard Domain A must never evict gap-free Domain B from exact sweep"
        );
    }

    #[test]
    fn d3_h4_column_derived_extended_pssm_scores() {
        // Query residue D sitting in a 99%-K column (1% D, 99% K, eff_obs = 15.0):
        // B must reflect column's round((row[D] + row[N]) / 2), NOT BLOSUM62[D][B] = +4!
        let mut weights = [0.0f32; Residue::COUNT];
        weights[Residue::D.as_usize()] = 1.0;
        weights[Residue::K.as_usize()] = 99.0;
        let row = QueryPssmProfile::column_from_weighted_counts(Residue::D, &weights, 15.0);
        assert!(row[Residue::K.as_usize()] >= 4);
        assert!(
            row[Residue::B.as_usize()] <= 0,
            "B in 99%-K column with query D must reflect column D/N scores (<= 0), got {}",
            row[Residue::B.as_usize()]
        );
        let check_midpoint = |got: i8, a: Residue, b: Residue| {
            let expected =
                f32::midpoint(f32::from(row[a.as_usize()]), f32::from(row[b.as_usize()])).round();
            assert!((f32::from(got) - expected).abs() < 1e-6);
        };
        check_midpoint(row[Residue::B.as_usize()], Residue::D, Residue::N);
        check_midpoint(row[Residue::Z.as_usize()], Residue::E, Residue::Q);
        check_midpoint(row[Residue::J.as_usize()], Residue::I, Residue::L);
        assert_eq!(row[Residue::U.as_usize()], row[Residue::C.as_usize()]);
        assert_eq!(row[Residue::O.as_usize()], row[Residue::K.as_usize()]);
        assert_eq!(
            row[Residue::X.as_usize()],
            -1,
            "X score must follow canonical BLOSUM62/PSI-BLAST -1 convention"
        );
    }

    #[test]
    fn identity_blosum62_prior_on_robinson_robinson_composition_yields_exact_1024_q10() {
        use crate::blosum::BLOSUM62_BG_PER_100K;

        // Build a 1,000-residue query with exact Robinson & Robinson (1991) composition
        // rounded cleanly to per-1000 counts via largest remainder (1000 residues).
        let mut rr_query = Vec::with_capacity(1_000);
        for (aa_idx, &per_100k) in BLOSUM62_BG_PER_100K.iter().enumerate() {
            let cnt = usize::try_from((per_100k + 50) / 100).expect("positive count");
            rr_query.extend(std::iter::repeat_n(Residue::ALL[aa_idx], cnt));
        }
        // Check exact MGF root on exact R&R query composition
        let pssm_1k = QueryPssmProfile::from_query_blosum62_prior(&rr_query);
        assert_eq!(
            pssm_1k.score_scale_q10, 1024,
            "Identity BLOSUM62 prior with R&R background composition must yield exact score_scale_q10 == 1024"
        );
    }

    #[test]
    fn accumulate_row_counts_each_interior_insertion_once_not_double() {
        use super::{ProjectedSeedMsa, PssmProjectedMemberSlab, PssmSeedCentroid};
        use crate::types::{DeltaOp, SequenceDelta};
        use core::num::NonZeroU16;

        // Query length 10; insert 1 residue after query col 3 (so q_prev = 3, q_pos = 4).
        let target: Vec<Residue> = vec![
            Residue::ALL[0],
            Residue::ALL[1],
            Residue::ALL[2],
            Residue::ALL[3],
            Residue::W, // single insertion between col 3 and col 4
            Residue::ALL[4],
            Residue::ALL[5],
            Residue::ALL[6],
            Residue::ALL[7],
            Residue::ALL[8],
            Residue::ALL[9],
        ];
        let delta = SequenceDelta {
            start_pos: 0,
            ops: vec![
                DeltaOp::Match {
                    len: NonZeroU16::new(4).expect("non-zero"),
                },
                DeltaOp::Insert {
                    residues: vec![Residue::W],
                },
                DeltaOp::Match {
                    len: NonZeroU16::new(6).expect("non-zero"),
                },
            ],
        };
        let seed = PssmSeedCentroid {
            residues: &target,
            query_to_centroid: &delta,
            pct_id_aligned: 90,
            member_count: 1,
        };
        let msa = ProjectedSeedMsa::from_seeds_and_members(
            10,
            &[seed],
            PssmProjectedMemberSlab {
                aligned_aa: &[],
                row_meta: &[],
            },
        );

        let total_insert_events: u32 = msa.insert_events.iter().map(|&c| u32::from(c)).sum();
        assert_eq!(
            total_insert_events, 1,
            "Single insertion event must sum to 1 across all columns (not 2), got {total_insert_events}"
        );
        assert_eq!(
            msa.insert_events[3], 1,
            "Insertion after col 3 must be recorded solely at col 3"
        );
        for (idx, &cnt) in msa.insert_events.iter().enumerate() {
            if idx != 3 {
                assert_eq!(cnt, 0, "Unexpected insert_events={cnt} at col {idx}");
            }
        }
    }

    #[test]
    fn hauser_local_bias_non_inflation_and_gap_calibrated_ka_model_conservatism() {
        use crate::search::stats::{CompositionBiasMode, compute_karlin_altschul_stats_with_model};

        // 1. Uniformly biased poly-E query (< 20 unbiased columns): under Hauser/MMseqs2
        //    LocalSlidingWindow20, negative local bias MUST NOT inflate lambda above Disabled!
        let poly_e = vec![Residue::E; 40];
        let pssm_e = QueryPssmProfile::from_query_blosum62_prior(&poly_e);
        let model_unbiased = pssm_e.calibrated_ka_model(CompositionBiasMode::Disabled);
        let model_biased = pssm_e.calibrated_ka_model(CompositionBiasMode::LocalSlidingWindow20);
        assert!(
            (model_biased.params.lambda - model_unbiased.params.lambda).abs() < 1e-12,
            "Hauser LocalSlidingWindow20 must keep lambda strictly anchored to unbiased ({} vs {})",
            model_biased.params.lambda,
            model_unbiased.params.lambda
        );
        // Compositional suppression on a composition-matched poly-E decoy must strictly decrease
        // bit score and increase E-value.
        let mut scratch = AlignerScratch::new();
        let s_unbiased =
            crate::search::score_pass1_pssm_local_sw(&pssm_e, &poly_e, &[], &mut scratch);
        let s_biased = crate::search::score_pass1_pssm_local_sw(
            &pssm_e,
            &poly_e,
            pssm_e.local_comp_bias(),
            &mut scratch,
        );
        let q_len_u16 = u16::try_from(poly_e.len()).expect("len fits u16");
        let st_unbiased = compute_karlin_altschul_stats_with_model(
            s_unbiased,
            q_len_u16,
            q_len_u16,
            10_000_000,
            30_000,
            model_unbiased,
        );
        let st_biased = compute_karlin_altschul_stats_with_model(
            s_biased,
            q_len_u16,
            q_len_u16,
            10_000_000,
            30_000,
            model_biased,
        );
        assert!(
            s_biased < s_unbiased,
            "expected bias suppression: {s_biased} < {s_unbiased}"
        );
        assert!(st_biased.bit_score <= st_unbiased.bit_score);
        assert!(st_biased.e_value >= st_unbiased.e_value);

        // 2. Multi-domain query (60-aa globular + 25-aa poly-E tail): lambda stays anchored.
        let mut multi_domain: Vec<Residue> =
            (0..60).map(|i| Residue::ALL[(i * 7 + 3) % 20]).collect();
        multi_domain.extend(std::iter::repeat_n(Residue::E, 25));
        let pssm_md = QueryPssmProfile::from_query_blosum62_prior(&multi_domain);
        let md_unbiased = pssm_md.calibrated_ka_model(CompositionBiasMode::Disabled);
        let md_biased = pssm_md.calibrated_ka_model(CompositionBiasMode::LocalSlidingWindow20);
        assert!(
            (md_biased.params.lambda - md_unbiased.params.lambda).abs() < 1e-12,
            "Multi-domain local bias must keep lambda invariant ({} vs {})",
            md_biased.params.lambda,
            md_unbiased.params.lambda
        );
    }

    #[test]
    fn gap_calibrated_ka_model_conservatism_and_subdomain_capping() {
        use crate::search::stats::{
            CalibratedKaModel, CompositionBiasMode, compute_karlin_altschul_stats_with_model,
        };
        // Softened gap penalties (11,1) -> (10,1) -> (9,1) update full NCBI (lambda, K, H, alpha, beta)
        // and contiguous >= 20-col softened subdomains cap lambda at the softest subdomain's anchor!
        let globular: Vec<Residue> = (0..60).map(|i| Residue::ALL[(i * 7 + 3) % 20]).collect();
        let rows: Vec<[i8; Residue::COUNT]> = globular
            .iter()
            .map(|&q| BLOSUM62_SCORES[q.as_usize()])
            .collect();
        let m11 = QueryPssmProfile::from_rows_and_gaps(
            &globular,
            rows.clone(),
            vec![QueryColGapPenalty::DEFAULT; 60],
        )
        .calibrated_ka_model(CompositionBiasMode::Disabled);
        let m10 = QueryPssmProfile::from_rows_and_gaps(
            &globular,
            rows.clone(),
            vec![
                QueryColGapPenalty {
                    gap_open: -10,
                    gap_ext: -1,
                };
                60
            ],
        )
        .calibrated_ka_model(CompositionBiasMode::Disabled);
        let pssm9 = QueryPssmProfile::from_rows_and_gaps(
            &globular,
            rows.clone(),
            vec![
                QueryColGapPenalty {
                    gap_open: -9,
                    gap_ext: -1,
                };
                60
            ],
        );
        let m9 = pssm9.calibrated_ka_model(CompositionBiasMode::Disabled);

        assert!((m10.params.k - CalibratedKaModel::BLOSUM62_GAPPED_10_1.params.k).abs() < 1e-12);
        assert!((m9.params.k - CalibratedKaModel::BLOSUM62_GAPPED_9_1.params.k).abs() < 1e-12);
        assert!((m10.edge.beta - (-44.0)).abs() < 1e-12);
        assert!((m9.edge.beta - (-87.0)).abs() < 1e-12);
        assert!(m11.params.lambda > m10.params.lambda && m10.params.lambda > m9.params.lambda);

        // 20-column contiguous (-9, -1) subdomain inside a 60-aa (-11, -1) query must anchor at (9,1)
        let mut mixed_9 = vec![QueryColGapPenalty::DEFAULT; 60];
        for g in &mut mixed_9[20..40] {
            g.gap_open = -9;
        }
        let m_mixed_9 = QueryPssmProfile::from_rows_and_gaps(&globular, rows.clone(), mixed_9)
            .calibrated_ka_model(CompositionBiasMode::Disabled);
        assert!(
            (m_mixed_9.params.lambda - m9.params.lambda).abs() < 1e-12,
            "20-col (-9,-1) subdomain must anchor lambda at (9,1): got {} vs {}",
            m_mixed_9.params.lambda,
            m9.params.lambda
        );

        // 20-column contiguous (-10, -1) subdomain inside a 60-aa (-11, -1) query must anchor at (10,1)
        let mut mixed_10 = vec![QueryColGapPenalty::DEFAULT; 60];
        for g in &mut mixed_10[10..30] {
            g.gap_open = -10;
        }
        let m_mixed_10 = QueryPssmProfile::from_rows_and_gaps(&globular, rows, mixed_10)
            .calibrated_ka_model(CompositionBiasMode::Disabled);
        assert!(
            (m_mixed_10.params.lambda - m10.params.lambda).abs() < 1e-12,
            "20-col (-10,-1) subdomain must anchor lambda at (10,1): got {} vs {}",
            m_mixed_10.params.lambda,
            m10.params.lambda
        );

        // Check score_to_blosum62_half_bits bit-score equivalence on (9,1) vs (11,1)
        let raw_s = 180i32;
        let scaled = pssm9.score_to_blosum62_half_bits(raw_s, CompositionBiasMode::Disabled);
        let bits_direct =
            compute_karlin_altschul_stats_with_model(raw_s, 60, 60, 10_000_000, 30_000, m9)
                .bit_score;
        let bits_from_scaled = compute_karlin_altschul_stats_with_model(
            scaled,
            60,
            60,
            10_000_000,
            30_000,
            CalibratedKaModel::BLOSUM62_GAPPED_11_1,
        )
        .bit_score;
        assert!(
            (bits_direct - bits_from_scaled).abs() < 0.6,
            "Rescaled BLOSUM62 half-bit score ({scaled} -> {bits_from_scaled:.2} bits) must match direct (9,1) bit score ({bits_direct:.2} bits)"
        );
    }

    #[test]
    fn sequence_weights_enforce_query_anchor_cluster_multiplicity_and_close_homolog_anchor() {
        let query: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .map(|&b| Residue::from_ascii(b).unwrap())
            .collect();
        let q_len = query.len();
        // Three identical-sequence homolog rows differing only in (pct_id_aligned, weight_member_count):
        // row 0: pct_id=49, mc=0 (clamped to 1 => ilog2=0, mult=1.00)
        // row 1: pct_id=50, mc=1 (ilog2=0, id_bonus=+0.25 => mult=1.25, matching query anchor 1.25)
        // row 2: pct_id=50, mc=u32::MAX (ilog2=31, id_bonus=+0.25 => mult=9.00)
        let mut aligned_aa = Vec::with_capacity(3 * q_len);
        for _ in 0..3 {
            aligned_aa.extend(query.iter().map(|r| r.as_u8()));
        }
        let msa = super::ProjectedSeedMsa {
            aligned_aa,
            row_meta: vec![
                super::PssmProjectedRowMeta {
                    pct_id_aligned: 49,
                    weight_member_count: 0,
                    parent_seed_idx: None,
                },
                super::PssmProjectedRowMeta {
                    pct_id_aligned: 50,
                    weight_member_count: 1,
                    parent_seed_idx: None,
                },
                super::PssmProjectedRowMeta {
                    pct_id_aligned: 50,
                    weight_member_count: u32::MAX,
                    parent_seed_idx: None,
                },
            ],
            match_sub_count: vec![3; q_len],
            delete_events: vec![0; q_len],
            insert_events: vec![0; q_len],
            n_kept_centroids: 3,
        };

        let weights = msa.compute_sequence_weights(&query);
        assert_eq!(weights.len(), 4);
        assert!(weights.iter().all(|w| w.is_finite() && *w > 0.0));

        // Exact sum normalization: target_sum = n_seqs * 1.5 = 6.0
        let sum: f32 = weights.iter().sum();
        assert!(
            (sum - 6.0).abs() < 1e-4,
            "expected weight sum 6.0, got {sum}"
        );

        // All 4 rows have identical amino acids at every column => identical base_henikoff.
        // Therefore weight ratios match exact multiplier ratios: 1.25 : 1.00 : 1.25 : 9.00.
        assert!(
            (weights[0] / weights[1] - 1.25).abs() < 1e-5,
            "query anchor ratio expected 1.25, got {}",
            weights[0] / weights[1]
        );
        assert!(
            (weights[2] / weights[1] - 1.25).abs() < 1e-5,
            "close-homolog (>=50% ID) anchor ratio expected 1.25, got {}",
            weights[2] / weights[1]
        );
        assert!(
            (weights[3] / weights[1] - 9.0).abs() < 1e-5,
            "u32::MAX cluster multiplicity + close-homolog ratio expected 9.0, got {}",
            weights[3] / weights[1]
        );
    }
}
