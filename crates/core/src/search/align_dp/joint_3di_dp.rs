//! Joint $1\text{D}\ (\text{BLOSUM62}) + 3\text{Di}\ (\text{Foldseek } 21\times 21)$ Local Smith-Waterman
//! Affine-Gap Aligner (`pvault_core::search::align_dp::joint_3di_dp`, `INV-JOINT-LOCAL-SW-SIMD-PARITY-1`).

use super::{
    AlignerScratch, DpTraceState, LocalCigarAlignment, NEG_INF, TRACE_EXTEND_E, TRACE_EXTEND_F,
    TRACE_PRED_DELETE_FROM_QUERY, TRACE_PRED_MATCH_OR_SUB, TRACE_PRED_STOP, TRACE_PREDECESSOR_MASK,
    pack_trace_byte,
};
use crate::blosum::{BLOSUM62_SCORES, FOLDSEEK_3DI_SCORES};
use crate::delta::{AlignedCol, extract_delta};
use crate::search::stats::{
    CompositionBiasMode, compute_3di_local_composition_bias, compute_local_composition_bias,
};
use crate::simd::{
    JointLocalSwScratch, JointLocalSwSimdParams, score_local_sw_joint_1d_3di_simd, select_max_i32,
    try_fill_local_sw_joint_trace_simd,
};
use crate::types::{Construct, ModelAtom, Residue, SequenceDelta, Span1, State3Di};
use core::fmt::Write as _;
use core::num::NonZeroU32;

/// Non-negative Local Smith-Waterman alignment score returned by [`score_joint_1d_3di_into_scratch`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JointDpScore(pub i32);

/// Cohesive affine gap penalty parameters for Local Smith-Waterman (`gap_first + (k - 1) * gap_extend`
/// for a gap of length $k \ge 1$).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct JointGapPenalties {
    /// Total penalty for opening the first gapped residue (`< 0`; e.g., `-20` for Foldseek `w=(1,2)`).
    pub gap_first: i32,
    /// Penalty for each additional contiguous gapped residue (`<= 0`; e.g., `-2` for Foldseek `w=(1,2)`).
    pub gap_extend: i32,
}

impl JointGapPenalties {
    /// Calibrated uncoupled Foldseek-equivalent affine gap penalties for joint `1 * BLOSUM62 + 2 * 3Di`
    /// (`gap_first = -20, gap_extend = -2`, equivalent to Foldseek's `-10 / -1` at `1:1`).
    pub const JOINT_3DI_1D: Self = Self {
        gap_first: -20,
        gap_extend: -2,
    };

    /// Calibrated Foldseek-equivalent affine gap penalties for pure `2 * 3Di` (`w_1d = 0, w_3di = 2`).
    pub const PURE_3DI: Self = Self {
        gap_first: -20,
        gap_extend: -2,
    };

    /// Standard NCBI BLAST gapped BLOSUM62 affine gap penalties (`-11/-1`, first-gap `-12`, extend `-1`).
    pub const BLOSUM62_1D: Self = Self {
        gap_first: -12,
        gap_extend: -1,
    };

    /// Derives calibrated, continuous, positive-homogeneous [`JointGapPenalties`] coupled to
    /// `(w_1d, w_3di)` via piecewise-linear convex interpolation in the simplex ratio
    /// `t = w_3di / (w_1d + w_3di)` scaled by `w_1d + w_3di` across the three canonical calibrated
    /// operating anchors (`D3-H1`):
    ///
    /// - Pure 1D `(1, 0)` (`t = 0`): `(-12, -1)` (NCBI BLAST BLOSUM62 `-11/-1`).
    /// - Canonical Joint `(1, 2)` (`t = 2/3`): `(-20, -2)` (Foldseek default; exact bit-parity).
    /// - Pure 3Di `(0, 1)` (`t = 1`): `(-10, -1)` (pure 3Di default; exact bit-parity).
    ///
    /// In exact integer algebra (computed in `i64` to prevent premature `i32` saturation):
    /// - Segment 1 (`0 <= t <= 2/3`, i.e., `2 * w_1d >= w_3di`):
    ///   `gap_first = -12 * w_1d - 4 * w_3di`, `gap_extend = -((2 * w_1d + w_3di + 1) / 2)`
    ///   (exact `-w_1d - w_3di / 2` rounded away from zero for odd `w_3di` to remain strictly
    ///   inside the Karlin–Altschul Gumbel logarithmic phase).
    /// - Segment 2 (`2/3 <= t <= 1`, i.e., `w_3di >= 2 * w_1d`):
    ///   `gap_first = -10 * w_3di`, `gap_extend = -w_3di`.
    #[inline]
    #[must_use]
    pub const fn for_weights(w_1d: i32, w_3di: i32) -> Self {
        const fn clamp_neg_i32(v: i64) -> i32 {
            if v < i32::MIN as i64 {
                i32::MIN
            } else if v > -1 {
                -1
            } else {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "v is clamped to [i32::MIN, -1]"
                )]
                {
                    v as i32
                }
            }
        }

        if w_3di > 0 && w_1d > 0 {
            let w1 = w_1d as i64;
            let w3 = w_3di as i64;
            if 2 * w1 >= w3 {
                let gf = -12 * w1 - 4 * w3;
                let ge = -((2 * w1 + w3 + 1) / 2);
                return Self {
                    gap_first: clamp_neg_i32(gf),
                    gap_extend: clamp_neg_i32(ge),
                };
            }
            return Self {
                gap_first: clamp_neg_i32(-10 * w3),
                gap_extend: clamp_neg_i32(-w3),
            };
        }
        if w_3di > 0 {
            let w3 = w_3di as i64;
            return Self {
                gap_first: clamp_neg_i32(-10 * w3),
                gap_extend: clamp_neg_i32(-w3),
            };
        }
        let w = if w_1d > 0 { w_1d as i64 } else { 1 };
        Self {
            gap_first: clamp_neg_i32(-12 * w),
            gap_extend: clamp_neg_i32(-w),
        }
    }
}

/// Dual-modal weighting and $21 \times 21$ 3Di log-odds matrix for joint 1D+3Di Local SW.
#[derive(Copy, Clone, Debug)]
pub struct JointScoringWeights<'a> {
    pub w_1d: i32,
    pub w_3di: i32,
    pub scores_3di: &'a [[i8; 21]; 21],
}

impl JointScoringWeights<'static> {
    /// Builds canonical [`JointScoringWeights`] using [`FOLDSEEK_3DI_SCORES`].
    #[inline]
    #[must_use]
    pub const fn from_weights(w_1d: i32, w_3di: i32) -> Self {
        Self {
            w_1d,
            w_3di,
            scores_3di: &FOLDSEEK_3DI_SCORES,
        }
    }
}

impl JointScoringWeights<'_> {
    /// Returns the calibrated affine gap penalties for `(self.w_1d, self.w_3di)`.
    #[inline]
    #[must_use]
    pub const fn gaps(&self) -> JointGapPenalties {
        JointGapPenalties::for_weights(self.w_1d, self.w_3di)
    }
}

/// Borrowed per-query-row local compositional bias slices for joint `1D + 3Di` Local SW
/// (`INV-3DI-LOCAL-COMP-BIAS-SIMD-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct JointQueryCompBias<'a> {
    pub bias_1d: &'a [i8],
    pub bias_3di: &'a [i8],
}

impl JointQueryCompBias<'static> {
    /// Zero-bias sentinel (disables query-side 1D and 3Di compositional bias).
    pub const NONE: Self = Self {
        bias_1d: &[],
        bias_3di: &[],
    };
}

/// Owned per-query local compositional bias buffers hoisted once per query outside per-candidate
/// Rayon DP loops (`INV-3DI-LOCAL-COMP-BIAS-SIMD-2`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OwnedJointQueryCompBias {
    bias_1d: Vec<i8>,
    bias_3di: Vec<i8>,
}

impl OwnedJointQueryCompBias {
    /// Precomputes query-side 1D and 3Di local compositional bias vectors for `(query_aa, query_3di)`
    /// under `(w_1d, w_3di)` and `mode`.
    #[must_use]
    pub fn compute(
        query_aa: &[Residue],
        query_3di: &[State3Di],
        w_1d: i32,
        w_3di: i32,
        mode: CompositionBiasMode,
    ) -> Self {
        if mode == CompositionBiasMode::Disabled {
            return Self::default();
        }
        let mut bias_1d = Vec::new();
        if w_1d != 0 && !query_aa.is_empty() {
            compute_local_composition_bias(query_aa, &mut bias_1d);
        }
        let mut bias_3di = Vec::new();
        if w_3di != 0 && !query_3di.is_empty() {
            compute_3di_local_composition_bias(query_3di, &mut bias_3di);
        }
        Self { bias_1d, bias_3di }
    }

    /// Borrows this hoisted bias pair as a lightweight [`JointQueryCompBias`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> JointQueryCompBias<'_> {
        JointQueryCompBias {
            bias_1d: &self.bias_1d,
            bias_3di: &self.bias_3di,
        }
    }
}

/// Bounded target sequence slices (`0..len`) for a joint 1D+3Di DP evaluation.
#[derive(Copy, Clone)]
struct JointTargetSlice<'a> {
    aa: &'a [Residue],
    states_3di: &'a [State3Di],
    len: usize,
}

/// Pre-scaled row substitution lookup tables and affine gap penalties for a Local SW row.
struct JointRowScoringLut {
    scores_3di_lut: [i32; 21],
    scores_1d_lut: Option<[i32; Residue::COUNT]>,
    gaps: JointGapPenalties,
    non_pos_gaps: bool,
}

impl JointRowScoringLut {
    #[inline]
    fn new(
        q_aa: Option<Residue>,
        q_3di: State3Di,
        q_bias_1d: i8,
        q_bias_3di: i8,
        weights: JointScoringWeights<'_>,
    ) -> Self {
        let scores_3di_q = &weights.scores_3di[q_3di.as_usize()];
        let b3 = i32::from(q_bias_3di);
        let mut scores_3di_lut = [0i32; 21];
        for (st_idx, slot) in scores_3di_lut.iter_mut().enumerate() {
            let biased = if st_idx < 20 {
                i32::from(scores_3di_q[st_idx]).saturating_add(b3)
            } else {
                i32::from(scores_3di_q[st_idx])
            };
            *slot = biased.saturating_mul(weights.w_3di);
        }
        let b1 = i32::from(q_bias_1d);
        let scores_1d_lut = q_aa.map(|aa| {
            let s1d = &BLOSUM62_SCORES[aa.as_usize()];
            let mut lut = [0i32; Residue::COUNT];
            for (aa_idx, slot) in lut.iter_mut().enumerate() {
                *slot = i32::from(s1d[aa_idx])
                    .saturating_add(b1)
                    .saturating_mul(weights.w_1d);
            }
            lut
        });
        let gaps = weights.gaps();
        Self {
            scores_3di_lut,
            scores_1d_lut,
            gaps,
            non_pos_gaps: gaps.gap_first < 0 && gaps.gap_extend <= 0,
        }
    }
}

/// Register-resident horizontal Local SW carry state across columns of a single row.
#[derive(Copy, Clone)]
struct LocalSwRowCarry {
    prev_h_diag: i32,
    e_val: i32,
    h_left: i32,
}

/// Best Local Smith-Waterman score and its 1-based `(row, col)` matrix endpoint (`(0, 0)` when `score == 0`).
#[derive(Copy, Clone, Debug, Default)]
pub(super) struct LocalSwPeak {
    pub(super) score: i32,
    pub(super) best_i: usize,
    pub(super) best_j: usize,
}

/// Computes the exact Local Smith-Waterman alignment score $\max_{i,j} H[i, j] \ge 0$ for
/// `S_joint(i, j) = w_1d * BLOSUM62(q_i, t_j) + w_3di * FOLDSEEK_3DI(s_q[i], s_t[j])`
/// using cross-ISA SIMD (`AVX2` 16-lane `i16`, `wasm32 simd128` 8-lane `i16`, or exact `i32`
/// fallback) with zero `scratch.trace` allocations or writes (`INV-JOINT-LOCAL-SW-SIMD-PARITY-1`).
///
/// Mathematically guaranteed to produce `JointDpScore(score)` bit-for-bit identical to
/// `align_joint_1d_3di_into_scratch(...).score` for all non-empty inputs.
#[must_use]
pub fn score_joint_1d_3di_into_scratch(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    target_aa: &[Residue],
    target_3di: &[State3Di],
    w_1d: i32,
    w_3di: i32,
    scratch: &mut AlignerScratch,
) -> Option<JointDpScore> {
    score_joint_1d_3di_with_scores_into_scratch(
        query_aa,
        query_3di,
        target_aa,
        target_3di,
        JointScoringWeights::from_weights(w_1d, w_3di),
        scratch,
    )
}

/// Computes the exact Local Smith-Waterman score using explicit [`JointScoringWeights`].
#[must_use]
pub fn score_joint_1d_3di_with_scores_into_scratch(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    target_aa: &[Residue],
    target_3di: &[State3Di],
    weights: JointScoringWeights<'_>,
    scratch: &mut AlignerScratch,
) -> Option<JointDpScore> {
    score_joint_1d_3di_with_scores_and_bias_into_scratch(
        query_aa,
        query_3di,
        target_aa,
        target_3di,
        weights,
        JointQueryCompBias::NONE,
        scratch,
    )
}

/// Computes the exact Local Smith-Waterman score using explicit [`JointScoringWeights`] and
/// hoisted per-query [`JointQueryCompBias`] (`INV-3DI-LOCAL-COMP-BIAS-SIMD-2`).
#[must_use]
pub fn score_joint_1d_3di_with_scores_and_bias_into_scratch(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    target_aa: &[Residue],
    target_3di: &[State3Di],
    weights: JointScoringWeights<'_>,
    query_bias: JointQueryCompBias<'_>,
    scratch: &mut AlignerScratch,
) -> Option<JointDpScore> {
    let query_len = query_3di.len().min(usize::from(u16::MAX));
    let target_len = target_3di.len().min(usize::from(u16::MAX));
    if query_len == 0 || target_len == 0 {
        return None;
    }

    let gaps = weights.gaps();
    let simd_params = JointLocalSwSimdParams {
        query_aa,
        query_3di: &query_3di[..query_len],
        target_aa,
        target_3di: &target_3di[..target_len],
        w_1d: weights.w_1d,
        w_3di: weights.w_3di,
        scores_3di: weights.scores_3di,
        gap_first: gaps.gap_first,
        gap_extend: gaps.gap_extend,
        query_1d_bias: query_bias.bias_1d,
        query_3di_bias: query_bias.bias_3di,
    };
    let mut simd_scratch = JointLocalSwScratch {
        h_row_i16: &mut scratch.h_row_i16,
        f_row_i16: &mut scratch.f_row_i16,
        h_row_i32: &mut scratch.h_row,
        f_row_i32: &mut scratch.f_row,
    };
    Some(JointDpScore(score_local_sw_joint_1d_3di_simd(
        &simd_params,
        &mut simd_scratch,
    )))
}

/// Scores `(query_aa, query_3di)` against `(scratch.target_aa, scratch.target_3di)` using
/// hoisted per-query [`JointQueryCompBias`] without cloning or reallocating.
#[must_use]
pub fn score_joint_1d_3di_with_bias_scratch_targets(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    weights: JointScoringWeights<'_>,
    query_bias: JointQueryCompBias<'_>,
    scratch: &mut AlignerScratch,
) -> Option<JointDpScore> {
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let target_3di = core::mem::take(&mut scratch.target_3di);
    let res = score_joint_1d_3di_with_scores_and_bias_into_scratch(
        query_aa,
        query_3di,
        &target_aa,
        &target_3di,
        weights,
        query_bias,
        scratch,
    );
    scratch.target_aa = target_aa;
    scratch.target_3di = target_3di;
    res
}

/// Scores `(query_aa, query_3di)` against the unpacked target sequences stored in
/// `(scratch.target_aa, scratch.target_3di)` without cloning or reallocating.
#[must_use]
pub fn score_joint_1d_3di_scratch_targets(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    w_1d: i32,
    w_3di: i32,
    scratch: &mut AlignerScratch,
) -> Option<JointDpScore> {
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let target_3di = core::mem::take(&mut scratch.target_3di);
    let res = score_joint_1d_3di_into_scratch(
        query_aa,
        query_3di,
        &target_aa,
        &target_3di,
        w_1d,
        w_3di,
        scratch,
    );
    scratch.target_aa = target_aa;
    scratch.target_3di = target_3di;
    res
}

/// Aligns `(query_aa, query_3di)` against the unpacked target sequences stored in
/// `(scratch.target_aa, scratch.target_3di)` without cloning or reallocating.
#[must_use]
pub fn align_joint_1d_3di_scratch_targets(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    w_1d: i32,
    w_3di: i32,
    scratch: &mut AlignerScratch,
) -> Joint3DiAlignment {
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let target_3di = core::mem::take(&mut scratch.target_3di);
    let res = align_joint_1d_3di_into_scratch(
        query_aa,
        query_3di,
        &target_aa,
        &target_3di,
        w_1d,
        w_3di,
        scratch,
    );
    scratch.target_aa = target_aa;
    scratch.target_3di = target_3di;
    res
}

/// Aligns `(query_aa, query_3di)` against `(scratch.target_aa, scratch.target_3di)` using
/// hoisted per-query [`JointQueryCompBias`] without cloning or reallocating.
#[must_use]
pub fn align_joint_1d_3di_with_bias_scratch_targets(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    weights: JointScoringWeights<'_>,
    query_bias: JointQueryCompBias<'_>,
    scratch: &mut AlignerScratch,
) -> Joint3DiAlignment {
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let target_3di = core::mem::take(&mut scratch.target_3di);
    let res = align_joint_1d_3di_with_scores_and_bias_into_scratch(
        query_aa,
        query_3di,
        &target_aa,
        &target_3di,
        weights,
        query_bias,
        scratch,
    );
    scratch.target_aa = target_aa;
    scratch.target_3di = target_3di;
    res
}

/// Result of joint $1\text{D}\ (\text{BLOSUM62}) + 3\text{Di}\ (\text{Foldseek } 21\times 21)$ Local SW alignment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Joint3DiAlignment {
    pub score: i32,
    pub pct_id_1d: u8,
    pub pct_id_3di: u8,
    pub cov_query: u8,
    pub cov_target: u8,
    /// Local MMseqs2-polarity alignment (`None` iff `score == 0` / `aligned_pairs.is_empty()`).
    pub alignment: Option<LocalCigarAlignment<Construct, ModelAtom>>,
    /// 0-based `(query_idx, target_idx)` paired residue indices across all aligned (`MatchOrSub`) columns,
    /// ready for Stage 3 Kabsch `TM-score` and `lDDT` evaluation.
    pub aligned_pairs: Vec<(u16, u16)>,
}

/// Aligns `(query_aa, query_3di)` against `(target_aa, target_3di)` using Local Smith-Waterman
/// `S_joint(i, j) = w_1d * BLOSUM62(q_i, t_j) + w_3di * FOLDSEEK_3DI(s_q[i], s_t[j])`
/// with calibrated [`JointGapPenalties`] inside reusable [`AlignerScratch`] buffers.
#[must_use]
pub fn align_joint_1d_3di_into_scratch(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    target_aa: &[Residue],
    target_3di: &[State3Di],
    w_1d: i32,
    w_3di: i32,
    scratch: &mut AlignerScratch,
) -> Joint3DiAlignment {
    align_joint_1d_3di_with_scores_into_scratch(
        query_aa,
        query_3di,
        target_aa,
        target_3di,
        JointScoringWeights::from_weights(w_1d, w_3di),
        scratch,
    )
}

/// Aligns `(query_aa, query_3di)` against `(target_aa, target_3di)` using explicit [`JointScoringWeights`].
#[must_use]
pub fn align_joint_1d_3di_with_scores_into_scratch(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    target_aa: &[Residue],
    target_3di: &[State3Di],
    weights: JointScoringWeights<'_>,
    scratch: &mut AlignerScratch,
) -> Joint3DiAlignment {
    align_joint_1d_3di_with_scores_and_bias_into_scratch(
        query_aa,
        query_3di,
        target_aa,
        target_3di,
        weights,
        JointQueryCompBias::NONE,
        scratch,
    )
}

/// Aligns `(query_aa, query_3di)` against `(target_aa, target_3di)` using explicit
/// [`JointScoringWeights`] and hoisted per-query [`JointQueryCompBias`] (`INV-3DI-LOCAL-COMP-BIAS-SIMD-2`).
#[must_use]
pub fn align_joint_1d_3di_with_scores_and_bias_into_scratch(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    target_aa: &[Residue],
    target_3di: &[State3Di],
    weights: JointScoringWeights<'_>,
    query_bias: JointQueryCompBias<'_>,
    scratch: &mut AlignerScratch,
) -> Joint3DiAlignment {
    let query_len = query_3di.len().min(usize::from(u16::MAX));
    let target_len = target_3di.len().min(usize::from(u16::MAX));
    if query_len == 0 || target_len == 0 {
        return empty_joint_alignment();
    }

    let use_1d = weights.w_1d != 0 && query_aa.len() >= query_len && target_aa.len() >= target_len;
    let stride = target_len + 1;
    let trace_len = (query_len + 1) * stride;
    let target = JointTargetSlice {
        aa: target_aa,
        states_3di: target_3di,
        len: target_len,
    };

    let trace_spec = JointTraceFillSpec {
        query_aa,
        query_3di,
        query_len,
        target,
        use_1d,
        weights,
        query_bias,
    };
    let peak = fill_joint_local_sw_trace(&trace_spec, scratch);
    if peak.score <= 0 || peak.best_i == 0 || peak.best_j == 0 {
        return empty_joint_alignment();
    }

    let (aligned_pairs, clipped_cigar) =
        traceback_joint_local_sw(&scratch.trace[..trace_len], peak, stride);

    let inputs = JointAlignSummaryInputs {
        query_aa,
        query_3di,
        target_aa,
        target_3di,
        query_len,
        target_len,
        w_3di: weights.w_3di,
    };
    finalize_joint_alignment(peak.score, aligned_pairs, clipped_cigar, &inputs)
}

/// Converts a strictly monotone sequence of 0-based `(anchor_idx, target_idx)` aligned pairs
/// (such as [`Joint3DiAlignment::aligned_pairs`]) into a lossless [`SequenceDelta`] encoding
/// `anchor_aa -> target_aa` (`Decode(anchor_aa, Delta) == target_aa`, `INV-CIGAR-MMSEQS-BIJECTION-1`,
/// `INV-COLABFOLD-EXPANDALN-1`, `INV-E64-TWILIGHT-3DI-FOLD-GATE-3`).
///
/// Leading unaligned anchor residues become `SequenceDelta::start_pos`, leading/trailing target
/// overhangs become `DeltaOp::Insert`, and internal gaps between consecutive aligned pairs become
/// `DeltaOp::Delete` / `DeltaOp::Insert`. Returns `None` iff `aligned_pairs` is empty or any index
/// is out of bounds or non-monotone.
#[must_use]
pub fn build_sequence_delta_from_aligned_pairs(
    anchor_aa: &[Residue],
    target_aa: &[Residue],
    aligned_pairs: &[(u16, u16)],
) -> Option<SequenceDelta> {
    let &(first_q, first_t) = aligned_pairs.first()?;
    let q_start = usize::from(first_q);
    let t_start = usize::from(first_t);
    if q_start >= anchor_aa.len() || t_start >= target_aa.len() {
        return None;
    }

    let mut cols = Vec::with_capacity(anchor_aa.len().saturating_add(target_aa.len()));
    for &q_res in &anchor_aa[..q_start] {
        cols.push(AlignedCol::Delete { ref_aa: q_res });
    }
    for &t_res in &target_aa[..t_start] {
        cols.push(AlignedCol::Insert { target_aa: t_res });
    }

    let mut prev_q = q_start;
    let mut prev_t = t_start;
    cols.push(AlignedCol::MatchOrSub {
        ref_aa: anchor_aa[q_start],
        target_aa: target_aa[t_start],
    });

    for &(q_u16, t_u16) in &aligned_pairs[1..] {
        let q = usize::from(q_u16);
        let t = usize::from(t_u16);
        if q <= prev_q || t <= prev_t || q >= anchor_aa.len() || t >= target_aa.len() {
            return None;
        }
        for &q_res in &anchor_aa[prev_q + 1..q] {
            cols.push(AlignedCol::Delete { ref_aa: q_res });
        }
        for &t_res in &target_aa[prev_t + 1..t] {
            cols.push(AlignedCol::Insert { target_aa: t_res });
        }
        cols.push(AlignedCol::MatchOrSub {
            ref_aa: anchor_aa[q],
            target_aa: target_aa[t],
        });
        prev_q = q;
        prev_t = t;
    }

    for &t_res in &target_aa[prev_t + 1..] {
        cols.push(AlignedCol::Insert { target_aa: t_res });
    }
    Some(extract_delta(cols))
}

#[inline]
const fn empty_joint_alignment() -> Joint3DiAlignment {
    Joint3DiAlignment {
        score: 0,
        pct_id_1d: 0,
        pct_id_3di: 0,
        cov_query: 0,
        cov_target: 0,
        alignment: None,
        aligned_pairs: Vec::new(),
    }
}

pub(super) struct ClippedCigarSummary {
    pub(super) cigar: String,
    pub(super) aln_len: u32,
    pub(super) gap_opens: u16,
}

struct JointAlignSummaryInputs<'a> {
    query_aa: &'a [Residue],
    query_3di: &'a [State3Di],
    target_aa: &'a [Residue],
    target_3di: &'a [State3Di],
    query_len: usize,
    target_len: usize,
    w_3di: i32,
}

/// Canonical gapped alignment percent identity (`floor(exact_matches * 100 / gapped_aln_cols)`),
/// strictly `< 100` whenever `gapped_aln_cols > exact_matches` (any internal insertion, deletion,
/// or mismatch; `INV-W10-4`).
#[inline]
#[must_use]
pub const fn gapped_alignment_pct_id(exact_matches: usize, gapped_aln_cols: usize) -> u8 {
    if gapped_aln_cols == 0 {
        return 0;
    }
    let scaled = exact_matches.saturating_mul(100) / gapped_aln_cols;
    if scaled >= 100 {
        if exact_matches < gapped_aln_cols {
            99
        } else {
            100
        }
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "scaled < 100 fits strictly within u8 (0..=99)"
        )]
        {
            scaled as u8
        }
    }
}

fn finalize_joint_alignment(
    score: i32,
    aligned_pairs: Vec<(u16, u16)>,
    clipped_cigar: Option<ClippedCigarSummary>,
    inputs: &JointAlignSummaryInputs<'_>,
) -> Joint3DiAlignment {
    let aligned_cols = aligned_pairs.len();
    let has_1d_seqs =
        inputs.query_aa.len() >= inputs.query_len && inputs.target_aa.len() >= inputs.target_len;
    let mut matches_1d = 0usize;
    let mut matches_3di = 0usize;
    let mut comparable_3di_cols = 0usize;
    for &(q_p, t_p) in &aligned_pairs {
        let q_u = usize::from(q_p);
        let t_u = usize::from(t_p);
        let q_s = inputs.query_3di[q_u];
        let t_s = inputs.target_3di[t_u];
        if q_s != State3Di::Unknown || t_s != State3Di::Unknown {
            comparable_3di_cols += 1;
            if q_s == t_s {
                matches_3di += 1;
            }
        }
        if has_1d_seqs
            && inputs.query_aa[q_u] != Residue::X
            && inputs.query_aa[q_u] == inputs.target_aa[t_u]
        {
            matches_1d += 1;
        }
    }

    let gapped_aln_cols = clipped_cigar.as_ref().map_or(aligned_cols, |c| {
        usize::try_from(c.aln_len)
            .unwrap_or(aligned_cols)
            .max(aligned_cols)
    });
    let raw_pct_1d = if has_1d_seqs {
        gapped_alignment_pct_id(matches_1d, gapped_aln_cols)
    } else {
        0
    };
    let pct_id_3di = if inputs.w_3di > 0 && comparable_3di_cols > 0 {
        (matches_3di * 100)
            .checked_div(comparable_3di_cols)
            .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100))
    } else {
        raw_pct_1d
    };
    let pct_id_1d = raw_pct_1d;
    let cov_query = (aligned_cols * 100)
        .checked_div(inputs.query_len)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
    let cov_target = (aligned_cols * 100)
        .checked_div(inputs.target_len)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));

    let alignment = build_joint_local_cigar_alignment(
        &aligned_pairs,
        clipped_cigar,
        matches_1d,
        aligned_cols.saturating_sub(matches_1d),
    );

    Joint3DiAlignment {
        score,
        pct_id_1d,
        pct_id_3di,
        cov_query,
        cov_target,
        alignment,
        aligned_pairs,
    }
}

#[inline]
pub(super) fn build_joint_local_cigar_alignment(
    aligned_pairs: &[(u16, u16)],
    clipped: Option<ClippedCigarSummary>,
    matches_1d: usize,
    mismatches_1d: usize,
) -> Option<LocalCigarAlignment<Construct, ModelAtom>> {
    let (&(fq, ft), &(lq, lt)) = (aligned_pairs.first()?, aligned_pairs.last()?);
    let summary = clipped?;
    Some(LocalCigarAlignment {
        query_span: Span1::from_raw_1based(fq.checked_add(1)?, lq.checked_add(1)?)?,
        target_span: Span1::from_raw_1based(ft.checked_add(1)?, lt.checked_add(1)?)?,
        aln_len: NonZeroU32::new(summary.aln_len)?,
        matches_1d: u16::try_from(matches_1d).unwrap_or(u16::MAX),
        mismatches_1d: u16::try_from(mismatches_1d).unwrap_or(u16::MAX),
        gap_opens: summary.gap_opens,
        cigar: summary.cigar,
    })
}

struct JointTraceFillSpec<'a> {
    query_aa: &'a [Residue],
    query_3di: &'a [State3Di],
    query_len: usize,
    target: JointTargetSlice<'a>,
    use_1d: bool,
    weights: JointScoringWeights<'a>,
    query_bias: JointQueryCompBias<'a>,
}

fn fill_joint_local_sw_trace(
    spec: &JointTraceFillSpec<'_>,
    scratch: &mut AlignerScratch,
) -> LocalSwPeak {
    let target_len = spec.target.len;
    let gaps = spec.weights.gaps();
    let simd_params = JointLocalSwSimdParams {
        query_aa: spec.query_aa,
        query_3di: &spec.query_3di[..spec.query_len],
        target_aa: spec.target.aa,
        target_3di: &spec.target.states_3di[..target_len],
        w_1d: spec.weights.w_1d,
        w_3di: spec.weights.w_3di,
        scores_3di: spec.weights.scores_3di,
        gap_first: gaps.gap_first,
        gap_extend: gaps.gap_extend,
        query_1d_bias: spec.query_bias.bias_1d,
        query_3di_bias: spec.query_bias.bias_3di,
    };
    if let Some(p) = try_fill_local_sw_joint_trace_simd(
        &simd_params,
        &mut scratch.h_row_i16,
        &mut scratch.f_row_i16,
        &mut scratch.trace,
    ) {
        return LocalSwPeak {
            score: p.score,
            best_i: p.best_i,
            best_j: p.best_j,
        };
    }

    fill_joint_local_sw_trace_scalar(spec, scratch)
}

fn fill_joint_local_sw_trace_scalar(
    spec: &JointTraceFillSpec<'_>,
    scratch: &mut AlignerScratch,
) -> LocalSwPeak {
    let target_len = spec.target.len;
    let gaps = spec.weights.gaps();
    let stride = target_len + 1;
    let trace_len = (spec.query_len + 1) * stride;
    let non_pos_gaps = gaps.gap_first < 0 && gaps.gap_extend <= 0;
    let init_f = if non_pos_gaps { 0 } else { NEG_INF };

    if scratch.trace.len() < trace_len {
        scratch.trace.resize(trace_len, TRACE_PRED_STOP);
    }
    scratch.h_row.clear();
    scratch.h_row.resize(stride, 0);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, init_f);

    let trace = &mut scratch.trace[..trace_len];
    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    trace[..stride].fill(TRACE_PRED_STOP);

    let mut peak = LocalSwPeak::default();
    for q_idx in 1..=spec.query_len {
        let q0 = q_idx - 1;
        let row_lut = JointRowScoringLut::new(
            spec.use_1d.then(|| spec.query_aa[q0]),
            spec.query_3di[q0],
            spec.query_bias.bias_1d.get(q0).copied().unwrap_or(0),
            spec.query_bias.bias_3di.get(q0).copied().unwrap_or(0),
            spec.weights,
        );
        h_row[0] = 0;
        f_row[0] = init_f;
        let row_trace = &mut trace[q_idx * stride..(q_idx + 1) * stride];
        row_trace[0] = TRACE_PRED_STOP;

        step_joint_local_trace_row(
            spec.target,
            &row_lut,
            q_idx,
            h_row,
            f_row,
            row_trace,
            &mut peak,
        );
    }
    peak
}

#[inline]
fn step_joint_local_trace_cell(
    sub_score: i32,
    lut: &JointRowScoringLut,
    carry: LocalSwRowCarry,
    h_slot: &mut i32,
    f_slot: &mut i32,
    t_slot: &mut u8,
) -> (LocalSwRowCarry, i32) {
    let h_up = *h_slot;
    let f_from_m = h_up.saturating_add(lut.gaps.gap_first);
    let f_from_f = (*f_slot).saturating_add(lut.gaps.gap_extend);
    let ext_f = f_from_f >= f_from_m;
    let f_raw = select_max_i32(f_from_f, f_from_m);
    let f_curr = if lut.non_pos_gaps {
        select_max_i32(f_raw, 0)
    } else {
        f_raw
    };
    *f_slot = f_curr;

    let e_from_m = carry.h_left.saturating_add(lut.gaps.gap_first);
    let e_from_e = carry.e_val.saturating_add(lut.gaps.gap_extend);
    let ext_e = e_from_e >= e_from_m;
    let e_raw = select_max_i32(e_from_e, e_from_m);
    let e_curr = if lut.non_pos_gaps {
        select_max_i32(e_raw, 0)
    } else {
        e_raw
    };

    let diag = carry.prev_h_diag.saturating_add(sub_score);
    let best_gap = select_max_i32(f_curr, e_curr);
    let best_pos = select_max_i32(diag, best_gap);
    let h_curr = select_max_i32(best_pos, 0);
    *h_slot = h_curr;

    let raw_trace = pack_trace_byte(diag, best_gap, f_curr, e_curr, ext_e, ext_f);
    *t_slot = raw_trace | (u8::from(h_curr <= 0) * TRACE_PRED_STOP);

    (
        LocalSwRowCarry {
            prev_h_diag: h_up,
            e_val: e_curr,
            h_left: h_curr,
        },
        h_curr,
    )
}

fn step_joint_local_trace_row(
    target: JointTargetSlice<'_>,
    lut: &JointRowScoringLut,
    q_idx: usize,
    h_row: &mut [i32],
    f_row: &mut [i32],
    row_trace: &mut [u8],
    peak: &mut LocalSwPeak,
) {
    let target_len = target.len;
    let mut carry = LocalSwRowCarry {
        prev_h_diag: 0,
        e_val: if lut.non_pos_gaps { 0 } else { NEG_INF },
        h_left: 0,
    };

    if let Some(s1d_lut) = &lut.scores_1d_lut {
        for (c_idx, ((((&t_st, &t_aa), h_slot), f_slot), t_slot)) in target.states_3di[..target_len]
            .iter()
            .zip(&target.aa[..target_len])
            .zip(&mut h_row[1..=target_len])
            .zip(&mut f_row[1..=target_len])
            .zip(&mut row_trace[1..=target_len])
            .enumerate()
        {
            let sub_score =
                lut.scores_3di_lut[t_st.as_usize()].saturating_add(s1d_lut[t_aa.as_usize()]);
            let (next_carry, h_curr) =
                step_joint_local_trace_cell(sub_score, lut, carry, h_slot, f_slot, t_slot);
            carry = next_carry;
            if h_curr > peak.score {
                peak.score = h_curr;
                peak.best_i = q_idx;
                peak.best_j = c_idx + 1;
            }
        }
    } else {
        for (c_idx, (((&t_st, h_slot), f_slot), t_slot)) in target.states_3di[..target_len]
            .iter()
            .zip(&mut h_row[1..=target_len])
            .zip(&mut f_row[1..=target_len])
            .zip(&mut row_trace[1..=target_len])
            .enumerate()
        {
            let sub_score = lut.scores_3di_lut[t_st.as_usize()];
            let (next_carry, h_curr) =
                step_joint_local_trace_cell(sub_score, lut, carry, h_slot, f_slot, t_slot);
            carry = next_carry;
            if h_curr > peak.score {
                peak.score = h_curr;
                peak.best_i = q_idx;
                peak.best_j = c_idx + 1;
            }
        }
    }
}

pub(super) fn traceback_joint_local_sw(
    trace: &[u8],
    peak: LocalSwPeak,
    stride: usize,
) -> (Vec<(u16, u16)>, Option<ClippedCigarSummary>) {
    let mut i = peak.best_i;
    let mut j = peak.best_j;
    let mut state = DpTraceState::MatchOrSub;
    let mut aligned_pairs = Vec::with_capacity(i.min(j));
    let mut runs_rev: Vec<(char, u32)> = Vec::with_capacity(32);

    let mut push_run_rev = |op_c: char| {
        if let Some((prev_c, prev_n)) = runs_rev.last_mut()
            && *prev_c == op_c
        {
            *prev_n = prev_n.saturating_add(1);
            return;
        }
        runs_rev.push((op_c, 1));
    };

    while i > 0 && j > 0 {
        let t = trace[i * stride + j];
        match state {
            DpTraceState::MatchOrSub => match t & TRACE_PREDECESSOR_MASK {
                TRACE_PRED_STOP => break,
                TRACE_PRED_MATCH_OR_SUB => {
                    i -= 1;
                    j -= 1;
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "query_len and target_len are capped at u16::MAX, so i and j fit in u16"
                    )]
                    aligned_pairs.push((i as u16, j as u16));
                    push_run_rev('M');
                }
                TRACE_PRED_DELETE_FROM_QUERY => state = DpTraceState::DeleteFromQuery,
                _ => state = DpTraceState::InsertInCentroid,
            },
            DpTraceState::DeleteFromQuery => {
                let stay_f = (t & TRACE_EXTEND_F) != 0;
                i -= 1;
                push_run_rev('I');
                if !stay_f {
                    state = DpTraceState::MatchOrSub;
                }
            }
            DpTraceState::InsertInCentroid => {
                let stay_e = (t & TRACE_EXTEND_E) != 0;
                j -= 1;
                push_run_rev('D');
                if !stay_e {
                    state = DpTraceState::MatchOrSub;
                }
            }
        }
    }

    aligned_pairs.reverse();
    runs_rev.reverse();

    let Some(first_m) = runs_rev.iter().position(|&(c, _)| c == 'M') else {
        return (aligned_pairs, None);
    };
    let Some(last_m) = runs_rev.iter().rposition(|&(c, _)| c == 'M') else {
        return (aligned_pairs, None);
    };
    let clipped_runs = &runs_rev[first_m..=last_m];
    let mut cigar = String::with_capacity(clipped_runs.len() * 4);
    let mut aln_len = 0u32;
    let mut gap_opens = 0u16;
    for &(op_c, count) in clipped_runs {
        aln_len = aln_len.saturating_add(count);
        if matches!(op_c, 'I' | 'D') {
            gap_opens = gap_opens.saturating_add(1);
        }
        let _ = write!(cigar, "{count}{op_c}");
    }

    (
        aligned_pairs,
        Some(ClippedCigarSummary {
            cigar,
            aln_len,
            gap_opens,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::{
        AlignerScratch, JointDpScore, JointGapPenalties, JointQueryCompBias, JointScoringWeights,
        JointTargetSlice, JointTraceFillSpec, OwnedJointQueryCompBias,
        align_joint_1d_3di_into_scratch, align_joint_1d_3di_with_scores_and_bias_into_scratch,
        align_joint_1d_3di_with_scores_into_scratch, fill_joint_local_sw_trace_scalar,
        score_joint_1d_3di_into_scratch, score_joint_1d_3di_with_scores_and_bias_into_scratch,
        score_joint_1d_3di_with_scores_into_scratch, traceback_joint_local_sw,
    };
    use crate::blosum::FOLDSEEK_3DI_SCORES;
    use crate::search::stats::CompositionBiasMode;
    use crate::simd::{
        JointLocalSwSimdParams, can_use_joint_local_sw_i16_simd, score_local_sw_joint_i32_scalar,
    };
    use crate::types::{Residue, State3Di};

    #[test]
    fn scaling_joint_1d_3di_weights_scales_score_proportionally_and_preserves_alignment_path() {
        let q_aa: Vec<Residue> = "MKWVTFISLLFLFSSAYSRGVFRRDAEHK"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let t_aa: Vec<Residue> = "MKWVTFISLLFSSAYGGSRGVFRRDAEHK"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let q_3di: Vec<State3Di> = (0..q_aa.len())
            .map(|i| State3Di::from_u8(u8::try_from(i % 20).expect("fits")).expect("valid 3Di"))
            .collect();
        let t_3di: Vec<State3Di> = (0..t_aa.len())
            .map(|i| {
                State3Di::from_u8(u8::try_from((i + 1) % 20).expect("fits")).expect("valid 3Di")
            })
            .collect();

        let mut scratch = AlignerScratch::new();
        let aln_1_0 =
            align_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 1, 0, &mut scratch);
        let aln_2_0 =
            align_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 2, 0, &mut scratch);
        let sc_1_0 =
            score_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 1, 0, &mut scratch);
        let sc_2_0 =
            score_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 2, 0, &mut scratch);

        assert_eq!(sc_1_0, Some(JointDpScore(aln_1_0.score)));
        assert_eq!(sc_2_0, Some(JointDpScore(aln_2_0.score)));
        assert_eq!(aln_2_0.score, aln_1_0.score * 2);
        assert_eq!(aln_2_0.alignment, aln_1_0.alignment);
        assert_eq!(aln_2_0.aligned_pairs, aln_1_0.aligned_pairs);

        let aln_1_2 =
            align_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 1, 2, &mut scratch);
        let aln_2_4 =
            align_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 2, 4, &mut scratch);
        let sc_1_2 =
            score_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 1, 2, &mut scratch);
        let sc_2_4 =
            score_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 2, 4, &mut scratch);

        assert_eq!(sc_1_2, Some(JointDpScore(aln_1_2.score)));
        assert_eq!(sc_2_4, Some(JointDpScore(aln_2_4.score)));
        assert_eq!(aln_2_4.score, aln_1_2.score * 2);
        assert_eq!(aln_2_4.alignment, aln_1_2.alignment);
        assert_eq!(aln_2_4.aligned_pairs, aln_1_2.aligned_pairs);
    }

    #[test]
    fn local_sw_all_mismatch_returns_zero_and_none_alignment() {
        let mut scratch = AlignerScratch::new();
        let q_aa = [Residue::W; 8];
        let t_aa = [Residue::A; 8];
        let q_3di = [State3Di::S0; 8];
        let t_3di = [State3Di::S19; 8];
        let sc = score_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 1, 2, &mut scratch)
            .expect("non-empty");
        let aln = align_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 1, 2, &mut scratch);
        assert_eq!(sc.0, 0);
        assert_eq!(aln.score, 0);
        assert!(aln.aligned_pairs.is_empty());
        assert!(aln.alignment.is_none());
    }

    fn synth_homologous_pair(
        q_len: usize,
        t_len: usize,
        next_u64: &mut impl FnMut() -> u64,
    ) -> (Vec<Residue>, Vec<State3Di>, Vec<Residue>, Vec<State3Di>) {
        let q_aa: Vec<Residue> = (0..q_len)
            .map(|_| Residue::ALL[usize::try_from(next_u64() % 20).expect("mod 20 fits")])
            .collect();
        let q_3di: Vec<State3Di> = (0..q_len)
            .map(|_| State3Di::ALL[usize::try_from(next_u64() % 20).expect("mod 20 fits")])
            .collect();
        let mut t_aa: Vec<Residue> = (0..t_len)
            .map(|_| Residue::ALL[usize::try_from(next_u64() % 20).expect("mod 20 fits")])
            .collect();
        let mut t_3di: Vec<State3Di> = (0..t_len)
            .map(|_| State3Di::ALL[usize::try_from(next_u64() % 20).expect("mod 20 fits")])
            .collect();
        let core = q_len.min(t_len) / 2;
        if core >= 8 {
            t_aa[2..2 + core / 2].copy_from_slice(&q_aa[1..=(core / 2)]);
            t_3di[2..2 + core / 2].copy_from_slice(&q_3di[1..=(core / 2)]);
            let g_end = (4 + core).min(t_len);
            let q_end = (1 + core).min(q_len);
            let span = (g_end - (4 + core / 2)).min(q_end - (1 + core / 2));
            t_aa[4 + core / 2..4 + core / 2 + span]
                .copy_from_slice(&q_aa[1 + core / 2..1 + core / 2 + span]);
            t_3di[4 + core / 2..4 + core / 2 + span]
                .copy_from_slice(&q_3di[1 + core / 2..1 + core / 2 + span]);
        }
        (q_aa, q_3di, t_aa, t_3di)
    }

    fn assert_local_sw_all_paths_parity(
        pair: (&[Residue], &[State3Di], &[Residue], &[State3Di]),
        w_1d: i32,
        w_3di: i32,
        scratch: &mut AlignerScratch,
        h32: &mut Vec<i32>,
        f32: &mut Vec<i32>,
    ) {
        let (q_aa, q_3di, t_aa, t_3di) = pair;
        let q_len = q_3di.len();
        let t_len = t_3di.len();
        let weights = JointScoringWeights::from_weights(w_1d, w_3di);
        let sc_simd =
            score_joint_1d_3di_with_scores_into_scratch(q_aa, q_3di, t_aa, t_3di, weights, scratch)
                .expect("non-empty")
                .0;
        let gaps = weights.gaps();
        let simd_params = JointLocalSwSimdParams {
            query_aa: q_aa,
            query_3di: q_3di,
            target_aa: t_aa,
            target_3di: t_3di,
            w_1d,
            w_3di,
            scores_3di: &FOLDSEEK_3DI_SCORES,
            gap_first: gaps.gap_first,
            gap_extend: gaps.gap_extend,
            query_1d_bias: &[],
            query_3di_bias: &[],
        };
        let sc_scalar =
            score_local_sw_joint_i32_scalar(&simd_params, q_len, t_len, w_1d != 0, h32, f32);
        let aln =
            align_joint_1d_3di_with_scores_into_scratch(q_aa, q_3di, t_aa, t_3di, weights, scratch);
        let target_slice = JointTargetSlice {
            aa: t_aa,
            states_3di: t_3di,
            len: t_len,
        };
        let scalar_peak = fill_joint_local_sw_trace_scalar(
            &JointTraceFillSpec {
                query_aa: q_aa,
                query_3di: q_3di,
                query_len: q_len,
                target: target_slice,
                use_1d: w_1d != 0,
                weights,
                query_bias: JointQueryCompBias::NONE,
            },
            scratch,
        );
        let (scalar_pairs, scalar_cigar) =
            traceback_joint_local_sw(&scratch.trace, scalar_peak, t_len + 1);
        assert_eq!(sc_simd, sc_scalar, "SIMD vs scalar ({q_len},{t_len})");
        assert_eq!(sc_simd, aln.score, "score vs trace ({q_len},{t_len})");
        assert_eq!(
            aln.score, scalar_peak.score,
            "SIMD vs scalar trace score ({q_len},{t_len})"
        );
        assert_eq!(
            aln.aligned_pairs, scalar_pairs,
            "SIMD vs scalar trace pairs ({q_len},{t_len})"
        );
        assert_eq!(
            aln.alignment.as_ref().map(|a| a.cigar.as_str()),
            scalar_cigar.as_ref().map(|c| c.cigar.as_str()),
            "SIMD vs scalar trace cigar ({q_len},{t_len})"
        );
        assert_eq!(aln.alignment.is_none(), aln.score == 0);
    }

    #[test]
    fn local_sw_simd_scalar_and_traceback_bit_exact_parity_across_lengths_and_regimes() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut scratch = AlignerScratch::new();
        let mut h32 = Vec::new();
        let mut f32 = Vec::new();
        for &(q_len, t_len) in &[
            (1usize, 1usize),
            (7, 15),
            (16, 16),
            (17, 33),
            (64, 80),
            (129, 145),
        ] {
            let (q_aa, q_3di, t_aa, t_3di) = synth_homologous_pair(q_len, t_len, &mut next_u64);
            for &(w_1d, w_3di) in &[(1, 2), (0, 2), (1, 0), (2, 4), (-2, 2)] {
                assert_local_sw_all_paths_parity(
                    (&q_aa, &q_3di, &t_aa, &t_3di),
                    w_1d,
                    w_3di,
                    &mut scratch,
                    &mut h32,
                    &mut f32,
                );
            }
        }
    }

    #[test]
    fn i16_simd_overflow_and_negative_weight_guards_fall_back_to_i32() {
        // Long identical W/S0 sequence (> 1,129 aa) exceeds i16::MAX (29 * 1,200 = 34,800 > 32,767)
        let q_aa = vec![Residue::W; 1_200];
        let q_3di = vec![State3Di::S0; 1_200];
        let simd_params = JointLocalSwSimdParams {
            query_aa: &q_aa,
            query_3di: &q_3di,
            target_aa: &q_aa,
            target_3di: &q_3di,
            w_1d: 1,
            w_3di: 2,
            scores_3di: &FOLDSEEK_3DI_SCORES,
            gap_first: JointGapPenalties::JOINT_3DI_1D.gap_first,
            gap_extend: JointGapPenalties::JOINT_3DI_1D.gap_extend,
            query_1d_bias: &[],
            query_3di_bias: &[],
        };
        assert!(
            !can_use_joint_local_sw_i16_simd(1_200, 1_200, true, &simd_params),
            "1200aa W/S0 must fall back to i32 to avoid i16 saturation"
        );
        let mut scratch = AlignerScratch::new();
        let sc = score_joint_1d_3di_into_scratch(&q_aa, &q_3di, &q_aa, &q_3di, 1, 2, &mut scratch)
            .expect("score");
        let s0_diag =
            i32::from(FOLDSEEK_3DI_SCORES[State3Di::S0.as_usize()][State3Di::S0.as_usize()]);
        assert_eq!(sc.0, 1_200 * (11 + 2 * s0_diag));

        // Negative weight must be rejected by i16 SIMD guard
        let neg_params = JointLocalSwSimdParams {
            w_3di: -2,
            ..simd_params
        };
        assert!(!can_use_joint_local_sw_i16_simd(64, 64, true, &neg_params));

        // Extreme gap_extend (< -2048) or concave gap_first > gap_extend must be rejected
        let bad_ext = JointLocalSwSimdParams {
            gap_extend: -3_000,
            ..simd_params
        };
        assert!(!can_use_joint_local_sw_i16_simd(64, 64, true, &bad_ext));
        let concave = JointLocalSwSimdParams {
            gap_first: -2,
            gap_extend: -10,
            ..simd_params
        };
        assert!(!can_use_joint_local_sw_i16_simd(64, 64, true, &concave));
    }

    #[test]
    fn test_joint_3di_1d_alignment_excludes_residue_x_from_1d_identity() {
        let poly_x = vec![Residue::X; 30];
        let states = vec![State3Di::S0; 30];
        let mut scratch = AlignerScratch::new();
        let aln =
            align_joint_1d_3di_into_scratch(&poly_x, &states, &poly_x, &states, 1, 2, &mut scratch);
        assert_eq!(
            aln.pct_id_1d, 0,
            "30x X vs 30x X must report 0% 1D identity even when 3Di backbone states match"
        );
        if let Some(ref lca) = aln.alignment {
            assert_eq!(lca.matches_1d, 0);
        }
    }

    #[test]
    fn biased_joint_local_sw_simd_scalar_parity() {
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut scratch = AlignerScratch::new();
        let mut h32 = Vec::new();
        let mut f32 = Vec::new();
        for &(q_len, t_len) in &[(17usize, 33usize), (64, 80), (129, 145)] {
            let (mut q_aa, mut q_3di, t_aa, t_3di) =
                synth_homologous_pair(q_len, t_len, &mut next_u64);
            // Force a strong helical/acidic run so both 1D and 3Di biases are non-zero.
            for idx in 0..q_len.min(32) {
                q_aa[idx] = Residue::E;
                q_3di[idx] = State3Di::S18;
            }
            if q_len > 10 {
                q_3di[q_len - 1] = State3Di::Unknown;
            }
            for &(w_1d, w_3di) in &[(1, 2), (0, 2), (1, 0)] {
                let weights = JointScoringWeights::from_weights(w_1d, w_3di);
                let owned_bias = OwnedJointQueryCompBias::compute(
                    &q_aa,
                    &q_3di,
                    w_1d,
                    w_3di,
                    CompositionBiasMode::LocalSlidingWindow20,
                );
                let bias_view = owned_bias.as_view();
                let sc_simd = score_joint_1d_3di_with_scores_and_bias_into_scratch(
                    &q_aa,
                    &q_3di,
                    &t_aa,
                    &t_3di,
                    weights,
                    bias_view,
                    &mut scratch,
                )
                .expect("non-empty")
                .0;
                let gaps = weights.gaps();
                let simd_params = JointLocalSwSimdParams {
                    query_aa: &q_aa,
                    query_3di: &q_3di,
                    target_aa: &t_aa,
                    target_3di: &t_3di,
                    w_1d,
                    w_3di,
                    scores_3di: &FOLDSEEK_3DI_SCORES,
                    gap_first: gaps.gap_first,
                    gap_extend: gaps.gap_extend,
                    query_1d_bias: bias_view.bias_1d,
                    query_3di_bias: bias_view.bias_3di,
                };
                let sc_scalar = score_local_sw_joint_i32_scalar(
                    &simd_params,
                    q_len,
                    t_len,
                    w_1d != 0,
                    &mut h32,
                    &mut f32,
                );
                let aln = align_joint_1d_3di_with_scores_and_bias_into_scratch(
                    &q_aa,
                    &q_3di,
                    &t_aa,
                    &t_3di,
                    weights,
                    bias_view,
                    &mut scratch,
                );
                let scalar_peak = fill_joint_local_sw_trace_scalar(
                    &JointTraceFillSpec {
                        query_aa: &q_aa,
                        query_3di: &q_3di,
                        query_len: q_len,
                        target: JointTargetSlice {
                            aa: &t_aa,
                            states_3di: &t_3di,
                            len: t_len,
                        },
                        use_1d: w_1d != 0,
                        weights,
                        query_bias: bias_view,
                    },
                    &mut scratch,
                );
                assert_eq!(sc_simd, sc_scalar, "biased SIMD vs scalar score");
                assert_eq!(sc_simd, aln.score, "biased score vs SIMD trace");
                assert_eq!(aln.score, scalar_peak.score, "biased SIMD vs scalar trace");
            }
        }
    }

    #[test]
    fn biased_joint_local_sw_no_iupac_inversion() {
        let mut scratch = AlignerScratch::new();
        // Regression test (Plan Review Axis 4): poly-E query with active 1D comp bias must
        // NEVER score ambiguous Z/B/X targets higher than canonical E (zero IUPAC inversion).
        let poly_e = vec![Residue::E; 40];
        let poly_z = vec![Residue::Z; 40];
        let poly_x = vec![Residue::X; 40];
        let unk_3di = vec![State3Di::Unknown; 40];
        let weights = JointScoringWeights::from_weights(1, 2);
        let owned_bias = OwnedJointQueryCompBias::compute(
            &poly_e,
            &unk_3di,
            1,
            2,
            CompositionBiasMode::LocalSlidingWindow20,
        );
        assert!(owned_bias.as_view().bias_1d.iter().all(|&b| b < 0));
        let sc_ee = score_joint_1d_3di_with_scores_and_bias_into_scratch(
            &poly_e,
            &unk_3di,
            &poly_e,
            &unk_3di,
            weights,
            owned_bias.as_view(),
            &mut scratch,
        )
        .expect("E-E")
        .0;
        let sc_ez = score_joint_1d_3di_with_scores_and_bias_into_scratch(
            &poly_e,
            &unk_3di,
            &poly_z,
            &unk_3di,
            weights,
            owned_bias.as_view(),
            &mut scratch,
        )
        .expect("E-Z")
        .0;
        let sc_ex = score_joint_1d_3di_with_scores_and_bias_into_scratch(
            &poly_e,
            &unk_3di,
            &poly_x,
            &unk_3di,
            weights,
            owned_bias.as_view(),
            &mut scratch,
        )
        .expect("E-X")
        .0;
        assert!(
            sc_ee >= sc_ez && sc_ee > sc_ex,
            "1D bias must apply across all 26 Residue columns: sc_ee={sc_ee}, sc_ez={sc_ez}, sc_ex={sc_ex}"
        );
    }

    #[test]
    fn joint_gap_penalties_continuous_homogeneous_and_log_phase_across_weights() {
        // 1. Bit-exact preservation of all three canonical calibrated anchors
        assert_eq!(
            JointGapPenalties::for_weights(1, 0),
            JointGapPenalties::BLOSUM62_1D
        );
        assert_eq!(
            JointGapPenalties::for_weights(1, 2),
            JointGapPenalties::JOINT_3DI_1D
        );
        assert_eq!(
            JointGapPenalties::for_weights(0, 1),
            JointGapPenalties {
                gap_first: -10,
                gap_extend: -1,
            }
        );
        assert_eq!(
            JointGapPenalties::for_weights(0, 2),
            JointGapPenalties::PURE_3DI
        );

        // 2. Continuity across the pure-1D (10,0)->(10,1) and pure-3Di (0,10)->(1,10) boundaries
        let g_10_0 = JointGapPenalties::for_weights(10, 0);
        let g_10_1 = JointGapPenalties::for_weights(10, 1);
        assert_eq!(
            g_10_0,
            JointGapPenalties {
                gap_first: -120,
                gap_extend: -10
            }
        );
        assert_eq!(
            g_10_1,
            JointGapPenalties {
                gap_first: -124,
                gap_extend: -11
            }
        );
        assert!(
            g_10_1.gap_first <= g_10_0.gap_first && g_10_1.gap_extend <= g_10_0.gap_extend,
            "adding positive 3Di weight to (10,0) must never drop gap penalties into the linear phase"
        );

        let g_0_10 = JointGapPenalties::for_weights(0, 10);
        let g_1_10 = JointGapPenalties::for_weights(1, 10);
        assert_eq!(
            g_0_10,
            JointGapPenalties {
                gap_first: -100,
                gap_extend: -10
            }
        );
        assert_eq!(g_1_10, g_0_10);

        // 3. Exact homogeneity on all canonical & Segment-2 ratios and even-w_3di Segment-1 ratios,
        // plus universal gap_first <= gap_extend <= -1 invariant.
        for &(w1, w3) in &[(1, 0), (1, 2), (0, 1), (1, 4), (1, 10), (3, 2), (5, 4)] {
            let base = JointGapPenalties::for_weights(w1, w3);
            assert!(base.gap_first <= base.gap_extend && base.gap_extend <= -1);
            for c in 2..=5 {
                let scaled = JointGapPenalties::for_weights(w1 * c, w3 * c);
                assert_eq!(scaled.gap_first, base.gap_first * c);
                assert_eq!(scaled.gap_extend, base.gap_extend * c);
            }
        }
        // Overflow safety on huge weights
        let huge = JointGapPenalties::for_weights(i32::MAX, i32::MAX);
        assert!(huge.gap_first <= huge.gap_extend && huge.gap_extend <= -1);
    }

    #[test]
    fn joint_1d_3di_local_sw_non_canonical_10_1_stays_in_log_phase() {
        // Random decoy local-SW alignment at (10, 1) stays strictly in the logarithmic Gumbel
        // phase (score grows sublinearly vs. sequence length, nowhere near linear-phase blowup).
        let mut rng = 0xD3A1_5EED_CAFE_1234u64;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut synth_rand = |len: usize| -> (Vec<Residue>, Vec<State3Di>) {
            let mut aa = Vec::with_capacity(len);
            let mut s3 = Vec::with_capacity(len);
            for _ in 0..len {
                aa.push(Residue::ALL[(next_u64() % 20) as usize]);
                s3.push(State3Di::from_u8((next_u64() % 20) as u8).expect("valid 3di"));
            }
            (aa, s3)
        };
        let (q_aa, q_3di) = synth_rand(250);
        let (t_aa, t_3di) = synth_rand(250);
        let mut scratch = AlignerScratch::new();
        let sc_10_1 =
            score_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 10, 1, &mut scratch)
                .expect("score")
                .0;
        let sc_10_0 =
            score_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 10, 0, &mut scratch)
                .expect("score")
                .0;
        // At 250x250 random decoys, BLOSUM62 (10,0) local SW peaks around ~350..600; (10,1) must
        // stay in the same logarithmic order of magnitude (not linear blowup > 2,000).
        assert!(
            sc_10_1 < 1_500 && sc_10_1 <= sc_10_0.saturating_mul(3),
            "random 250x250 decoy score at (10,1) must stay in Gumbel log phase: sc_10_1={sc_10_1}, sc_10_0={sc_10_0}"
        );
    }

    #[test]
    fn build_sequence_delta_from_aligned_pairs_is_lossless_bijection() {
        use super::build_sequence_delta_from_aligned_pairs;
        use crate::delta::decode_sequence;
        let anchor: Vec<Residue> = b"MKTAYIAKQRQISFVKSHFS"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let target: Vec<Residue> = b"GGAYVAKQRRRSFVKSHFSTT"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        // Leading q overhang (0..3), leading t overhang (0..2), internal gap in q (col 10) & t (col 9), trailing t overhang.
        let pairs: Vec<(u16, u16)> = vec![
            (3, 2),
            (4, 3),
            (5, 4),
            (6, 5),
            (7, 6),
            (8, 7),
            (9, 8),
            (11, 10),
            (12, 11),
            (13, 12),
            (14, 13),
            (15, 14),
            (16, 15),
            (17, 16),
            (18, 17),
            (19, 18),
        ];
        let delta =
            build_sequence_delta_from_aligned_pairs(&anchor, &target, &pairs).expect("valid delta");
        assert_eq!(delta.start_pos, 3);
        let decoded = decode_sequence(&anchor, &delta).expect("decode bijection");
        assert_eq!(
            decoded, target,
            "Decode(anchor, delta) must match target bit-for-bit"
        );
        // Rejects empty, out-of-bounds, and non-monotone pairs fail-closed.
        assert!(build_sequence_delta_from_aligned_pairs(&anchor, &target, &[]).is_none());
        assert!(
            build_sequence_delta_from_aligned_pairs(&anchor, &target, &[(5, 5), (5, 6)]).is_none()
        );
        assert!(build_sequence_delta_from_aligned_pairs(&anchor, &target, &[(99, 0)]).is_none());
    }
}
