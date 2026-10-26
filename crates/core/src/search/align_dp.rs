//! Two-Pass Thresholded Affine-Gap BLOSUM62 Aligner (`pvault_core::search::align_dp`).

use crate::blosum::{BLOSUM62_SCORES, FOLDSEEK_3DI_SCORES};
use crate::delta::{AlignedCol, compute_alignment_stats, extract_delta};
use crate::search::stats::{CompositionBiasMode, ScoringMode, compute_local_composition_bias};
use crate::types::{DeltaOp, EntropyBin, QueryPos, Residue, SequenceDelta, State3Di};
use core::fmt::Write as _;

/// Result of aligning a Query `Q` against a Centroid `C_k`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CentroidAlignment {
    pub score: i32,
    pub pct_id: u8,
    /// Sequence identity (`0..=100`) normalized over aligned columns (`matches * 100 / (matches + subs)`).
    pub pct_id_aligned: u8,
    /// Sequence identity (`0..=100`) restricted to conserved structural core columns (`EntropyBin::Conserved`).
    pub core_pct_id: u8,
    pub cov_query: u8,
    /// Percentage of the target centroid covered by aligned columns (`(matches + subs) * 100 / centroid_len`).
    pub cov_target: u8,
    pub query_start: QueryPos,
    /// `Delta(Q -> C_k)` ready for immediate $O(L)$ composition with any member `Delta(C_k -> S_i)`!
    pub query_to_centroid: SequenceDelta,
}

/// Cohesive per-cell path statistics (`4 bytes` total) tracked in Pass 1 of
/// `align_query_to_centroid_with_threshold` to compute exact `pct_id = (matches * 100) / aligned_cols`
/// without allocating or writing the 2D `trace` matrix.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DpPathStats {
    pub matches: u16,
    pub aligned_cols: u16,
}

/// Reusable bounded dynamic programming workspace eliminating per-candidate heap allocations
/// during Stage 2 homology search.
#[derive(Clone, Debug, Default)]
pub struct AlignerScratch {
    h_packed: Vec<i64>,
    f_packed: Vec<i64>,
    h_row: Vec<i32>,
    f_row: Vec<i32>,
    trace: Vec<u8>,
    comp_bias: Vec<i8>,
    /// Reusable unpacked target residue buffer for zero-allocation Stage-2 candidate evaluation.
    pub target_aa: Vec<Residue>,
    /// Reusable unpacked target 3Di state buffer for zero-allocation Stage-2 candidate evaluation.
    pub target_3di: Vec<State3Di>,
}

impl CentroidAlignment {
    /// Computes the 1-based inclusive alignment span `(query_start, query_end, centroid_start, centroid_end)`
    /// across matched or substituted positions.
    #[must_use]
    pub fn alignment_span_1based(&self) -> (u16, u16, u16, u16) {
        let mut q_pos = self.query_to_centroid.start_pos.0;
        let mut c_pos = 0u16;
        let mut first_q: Option<u16> = None;
        let mut last_q: u16 = 0;
        let mut first_c: Option<u16> = None;
        let mut last_c: u16 = 0;

        for op in &self.query_to_centroid.ops {
            match op {
                DeltaOp::Match { len } => {
                    let n = len.get();
                    if first_q.is_none() {
                        first_q = Some(q_pos.saturating_add(1));
                    }
                    if first_c.is_none() {
                        first_c = Some(c_pos.saturating_add(1));
                    }
                    q_pos = q_pos.saturating_add(n);
                    c_pos = c_pos.saturating_add(n);
                    last_q = q_pos;
                    last_c = c_pos;
                }
                DeltaOp::Substitute { ranks } => {
                    let n = u16::try_from(ranks.len()).unwrap_or(u16::MAX);
                    if n > 0 {
                        if first_q.is_none() {
                            first_q = Some(q_pos.saturating_add(1));
                        }
                        if first_c.is_none() {
                            first_c = Some(c_pos.saturating_add(1));
                        }
                        q_pos = q_pos.saturating_add(n);
                        c_pos = c_pos.saturating_add(n);
                        last_q = q_pos;
                        last_c = c_pos;
                    }
                }
                DeltaOp::Insert { residues } => {
                    let n = u16::try_from(residues.len()).unwrap_or(u16::MAX);
                    c_pos = c_pos.saturating_add(n);
                }
                DeltaOp::Delete { len } => {
                    q_pos = q_pos.saturating_add(len.get());
                }
            }
        }

        (first_q.unwrap_or(0), last_q, first_c.unwrap_or(0), last_c)
    }

    /// Formats the alignment path as a compact standard CIGAR string (`M`, `I`, `D` operations)
    /// over the aligned core span.
    #[must_use]
    pub fn to_cigar_string(&self) -> String {
        let mut out = String::new();
        let mut pending_op: Option<(char, u32)> = None;

        let mut push_op = |op_char: char, count: u32| {
            if count == 0 {
                return;
            }
            if let Some((prev_c, prev_n)) = &mut pending_op {
                if *prev_c == op_char {
                    *prev_n = prev_n.saturating_add(count);
                    return;
                }
                let _ = write!(out, "{prev_n}{prev_c}");
            }
            pending_op = Some((op_char, count));
        };

        for op in &self.query_to_centroid.ops {
            match op {
                DeltaOp::Match { len } => push_op('M', u32::from(len.get())),
                DeltaOp::Substitute { ranks } => {
                    push_op('M', u32::try_from(ranks.len()).unwrap_or(u32::MAX));
                }
                DeltaOp::Insert { residues } => {
                    push_op('I', u32::try_from(residues.len()).unwrap_or(u32::MAX));
                }
                DeltaOp::Delete { len } => push_op('D', u32::from(len.get())),
            }
        }

        if let Some((prev_c, prev_n)) = pending_op {
            let _ = write!(out, "{prev_n}{prev_c}");
        }
        out
    }

    /// Computes conserved-core sequence identity (`0..=100`) across aligned columns where the
    /// centroid has `EntropyBin::Conserved`. Falls back to `self.pct_id` when the
    /// centroid has zero `EntropyBin::Conserved` aligned columns.
    #[must_use]
    pub fn compute_core_pct_id(&self, centroid_entropy_bins: &[EntropyBin]) -> u8 {
        if centroid_entropy_bins.is_empty() {
            return self.pct_id;
        }
        let mut c_pos = 0usize;
        let mut core_matches = 0usize;
        let mut core_aligned = 0usize;

        for op in &self.query_to_centroid.ops {
            match op {
                DeltaOp::Match { len } => {
                    let n = usize::from(len.get());
                    for col in c_pos..c_pos.saturating_add(n) {
                        if centroid_entropy_bins.get(col).copied() == Some(EntropyBin::Conserved) {
                            core_matches += 1;
                            core_aligned += 1;
                        }
                    }
                    c_pos = c_pos.saturating_add(n);
                }
                DeltaOp::Substitute { ranks } => {
                    let n = ranks.len();
                    for col in c_pos..c_pos.saturating_add(n) {
                        if centroid_entropy_bins.get(col).copied() == Some(EntropyBin::Conserved) {
                            core_aligned += 1;
                        }
                    }
                    c_pos = c_pos.saturating_add(n);
                }
                DeltaOp::Insert { residues } => {
                    c_pos = c_pos.saturating_add(residues.len());
                }
                DeltaOp::Delete { .. } => {}
            }
        }

        (core_matches * 100)
            .checked_div(core_aligned)
            .map_or(self.pct_id, |pct| u8::try_from(pct.min(100)).unwrap_or(100))
    }
}

impl AlignerScratch {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            h_packed: Vec::new(),
            f_packed: Vec::new(),
            h_row: Vec::new(),
            f_row: Vec::new(),
            trace: Vec::new(),
            comp_bias: Vec::new(),
            target_aa: Vec::new(),
            target_3di: Vec::new(),
        }
    }

    /// Pre-allocates scratch buffers for queries up to `max_query_len` and centroids up to `max_centroid_len`.
    #[must_use]
    pub fn with_capacity(max_query_len: usize, max_centroid_len: usize) -> Self {
        let stride = max_centroid_len + 1;
        Self {
            h_packed: Vec::with_capacity(stride),
            f_packed: Vec::with_capacity(stride),
            h_row: Vec::with_capacity(stride),
            f_row: Vec::with_capacity(stride),
            trace: Vec::with_capacity((max_query_len + 1) * stride),
            comp_bias: Vec::with_capacity(max_query_len),
            target_aa: Vec::with_capacity(max_centroid_len),
            target_3di: Vec::with_capacity(max_centroid_len),
        }
    }
}

const GAP_OPEN: i32 = -11;
const GAP_EXTEND: i32 = -1;
const NEG_INF: i32 = -1_000_000_000;
const GAP_EXTEND_PACKED: i64 = (GAP_EXTEND as i64) << 32;
const NEG_INF_PACKED: i64 = (NEG_INF as i64) << 32;

#[inline]
const fn pack_dp_score_only(score: i32) -> i64 {
    (score as i64) << 32
}

#[inline]
#[expect(
    clippy::cast_sign_loss,
    reason = "Lower 32 bits of packed DP word hold two unsigned 16-bit counters (matches in bits 16..32, aligned_cols in bits 0..16) masked by 0xFFFF"
)]
const fn unpack_dp_stats(packed: i64) -> DpPathStats {
    DpPathStats {
        matches: ((packed >> 16) & 0xFFFF) as u16,
        aligned_cols: (packed & 0xFFFF) as u16,
    }
}

/// Compares the signed 32-bit `score` stored in the upper 32 bits of `a` and `b` (`score(a) >= score(b)`),
/// ignoring the `(matches, aligned_cols)` payload in the lower 32 bits.
#[inline]
const fn ge_packed_score(a: i64, b: i64) -> bool {
    (a | 0xFFFF_FFFF) >= b
}

/// Two-pass thresholded affine-gap BLOSUM62 aligner with optional local composition bias
/// correction and entropy-weighted core scoring.
#[must_use]
pub fn align_query_to_centroid_with_options(
    query: &[Residue],
    centroid: &[Residue],
    min_pct_id: u8,
    comp_bias: CompositionBiasMode,
    scoring_mode: ScoringMode,
    centroid_entropy_bins: Option<&[EntropyBin]>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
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
        let end_stats = score_and_stats_pass1_with_options(query, centroid, entropy_bins, scratch);
        let pct_id = (usize::from(end_stats.matches) * 100)
            .checked_div(usize::from(end_stats.aligned_cols))
            .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
        if pct_id < min_pct_id {
            return None;
        }
    }

    let mut aln =
        align_with_trace_into_scratch_with_options(query, centroid, entropy_bins, scratch);
    if let Some(bins) = centroid_entropy_bins {
        aln.core_pct_id = aln.compute_core_pct_id(bins);
    }
    (aln.pct_id >= min_pct_id).then_some(aln)
}

/// Aligns `query` against the unpacked centroid currently stored in `scratch.target_aa`
/// without cloning or reallocating `scratch.target_aa`.
#[must_use]
pub fn align_query_to_scratch_target_with_options(
    query: &[Residue],
    min_pct_id: u8,
    comp_bias: CompositionBiasMode,
    scoring_mode: ScoringMode,
    centroid_entropy_bins: Option<&[EntropyBin]>,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    let target_aa = core::mem::take(&mut scratch.target_aa);
    let res = align_query_to_centroid_with_options(
        query,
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

/// Two-pass thresholded affine-gap BLOSUM62 aligner using reusable `AlignerScratch` buffers.
///
/// - **Pass 1 (L1-resident row filter):** When `min_pct_id > 0`, runs the affine-gap DP recurrence
///   tracking `DpPathStats { matches, aligned_cols }` in 1D row buffers (`< 4.5 KiB`, zero `trace`
///   matrix writes) using the exact tie-breaking rules of `traceback_affine_dp`. If the resulting
///   `pct_id < min_pct_id`, returns `None` immediately without touching `scratch.trace`.
/// - **Pass 2 (Full traceback):** Executed only when `pct_id >= min_pct_id`, producing a
///   `CentroidAlignment` bit-for-bit identical to `align_query_to_centroid`.
#[must_use]
pub fn align_query_to_centroid_with_threshold(
    query: &[Residue],
    centroid: &[Residue],
    min_pct_id: u8,
    scratch: &mut AlignerScratch,
) -> Option<CentroidAlignment> {
    align_query_to_centroid_with_options(
        query,
        centroid,
        min_pct_id,
        CompositionBiasMode::Disabled,
        ScoringMode::StandardBlosum62,
        None,
        scratch,
    )
}

/// Fast affine-gap global/semi-global BLOSUM62 aligner producing `Delta(Q -> C_k)` (`CentroidAlignment`).
///
/// Uses a banded DP matrix when `|L_Q - L_C| <= band_half_width` (or full row-linear DP for short lengths)
/// so that `Decode(Q, query_to_centroid) == C_k` holds bit-for-bit.
#[must_use]
pub fn align_query_to_centroid(query: &[Residue], centroid: &[Residue]) -> CentroidAlignment {
    let query_len = query.len();
    let centroid_len = centroid.len();
    if query_len == 0 || centroid_len == 0 {
        return empty_centroid_alignment(query, centroid);
    }
    let mut scratch = AlignerScratch::new();
    align_with_trace_into_scratch_with_options(query, centroid, None, &mut scratch)
}

fn empty_centroid_alignment(query: &[Residue], centroid: &[Residue]) -> CentroidAlignment {
    let mut cols = Vec::with_capacity(query.len() + centroid.len());
    for &q_res in query {
        cols.push(AlignedCol::Delete { ref_aa: q_res });
    }
    for &c_res in centroid {
        cols.push(AlignedCol::Insert { target_aa: c_res });
    }
    let delta = extract_delta(cols);
    CentroidAlignment {
        score: 0,
        pct_id: 0,
        pct_id_aligned: 0,
        core_pct_id: 0,
        cov_query: 0,
        cov_target: 0,
        query_start: QueryPos(0),
        query_to_centroid: delta,
    }
}

#[inline]
const fn entropy_adjusted_sub_and_gap(
    base_sub: i32,
    bias_delta: i8,
    bin: Option<EntropyBin>,
) -> (i32, i32) {
    let biased = base_sub + (bias_delta as i32);
    match bin {
        Some(EntropyBin::Conserved) => (biased * 2, GAP_OPEN - 3),
        Some(EntropyBin::Low) => (biased + (biased / 2), GAP_OPEN),
        Some(EntropyBin::High) => (biased, -6),
        Some(EntropyBin::Medium) | None => (biased, GAP_OPEN),
    }
}

fn score_and_stats_pass1_with_options(
    query: &[Residue],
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
        let scores_q = &BLOSUM62_SCORES[q_aa];
        let mut prev_h_diag = h_packed[0];

        // Advancing along column 0 is a pure Delete on Q (matches = 0, aligned_cols = 0)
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

            // Update F (vertical: deletion from query Q; free C-terminal overhang on col == centroid_len)
            let f_from_m = h_up + f_open_packed;
            let f_from_f = f_packed[col] + f_ext_packed;
            let f_curr = if ge_packed_score(f_from_f, f_from_m) {
                f_from_f
            } else {
                f_from_m
            };
            f_packed[col] = f_curr;

            // Update E (horizontal: insertion in centroid C_k; free C-terminal GAP_OPEN on row == query_len)
            let e_from_m = h_packed[col - 1] + e_open_packed;
            let e_from_e = e_val + GAP_EXTEND_PACKED;
            let e_curr = if ge_packed_score(e_from_e, e_from_m) {
                e_from_e
            } else {
                e_from_m
            };
            e_val = e_curr;

            // Best state for H(q_idx, c_idx) with exact tie-breaking (diag >= f_curr >= e_curr)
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

/// Packed direction trace bitflags per DP matrix cell `(q_idx, c_idx)`.
///
/// - Bits `0..2` (`TRACE_PREDECESSOR_MASK = 0b0011`): `H` predecessor state (`0 = MatchOrSub`, `1 = DeleteFromQuery`, `2 = InsertInCentroid`).
/// - Bit `2` (`TRACE_EXTEND_E = 0b0100`): `E` came from extending `E` (`1`) vs opening from `H` (`0`).
/// - Bit `3` (`TRACE_EXTEND_F = 0b1000`): `F` came from extending `F` (`1`) vs opening from `H` (`0`).
const TRACE_PRED_MATCH_OR_SUB: u8 = 0;
const TRACE_PRED_DELETE_FROM_QUERY: u8 = 1;
const TRACE_PRED_INSERT_IN_CENTROID: u8 = 2;
const TRACE_PREDECESSOR_MASK: u8 = 0b0011;
const TRACE_EXTEND_E: u8 = 1 << 2;
const TRACE_EXTEND_F: u8 = 1 << 3;

/// Affine Gotoh DP traceback state.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DpTraceState {
    MatchOrSub = 0,
    DeleteFromQuery = 1,
    InsertInCentroid = 2,
}

#[inline]
fn terminal_overhang_gap_params(
    col_gap_open: i32,
    is_last_q: bool,
    is_last_c: bool,
    free_query_overhang: bool,
) -> ((i32, i32), i32) {
    let f_params = if is_last_c {
        if free_query_overhang {
            (0, 0)
        } else {
            (GAP_EXTEND, GAP_EXTEND)
        }
    } else {
        (col_gap_open, GAP_EXTEND)
    };
    let e_open = if is_last_q && !free_query_overhang {
        GAP_EXTEND
    } else {
        col_gap_open
    };
    (f_params, e_open)
}

fn init_trace_first_row(
    h_row: &mut [i32],
    trace: &mut [u8],
    centroid_len: usize,
    free_query_overhang: bool,
) {
    h_row[0] = 0;
    for c_idx in 1..=centroid_len {
        let c_i32 = i32::try_from(c_idx).unwrap_or(i32::MAX);
        h_row[c_idx] = if free_query_overhang {
            GAP_OPEN + (c_i32 - 1) * GAP_EXTEND
        } else {
            c_i32 * GAP_EXTEND
        };
        trace[c_idx] = if c_idx > 1 {
            TRACE_PRED_INSERT_IN_CENTROID | TRACE_EXTEND_E
        } else {
            TRACE_PRED_INSERT_IN_CENTROID
        };
    }
}

fn align_with_trace_into_scratch_with_options(
    query: &[Residue],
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
        let scores_q = &BLOSUM62_SCORES[query[q_idx - 1].as_usize()];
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

fn traceback_affine_dp(
    query: &[Residue],
    centroid: &[Residue],
    trace: &[u8],
    stride: usize,
) -> Vec<AlignedCol> {
    let mut i = query.len();
    let mut j = centroid.len();
    let mut cols_rev = Vec::with_capacity(i + j);
    let mut state = DpTraceState::MatchOrSub;

    while i > 0 || j > 0 {
        if i == 0 {
            j -= 1;
            cols_rev.push(AlignedCol::Insert {
                target_aa: centroid[j],
            });
            continue;
        }
        if j == 0 {
            i -= 1;
            cols_rev.push(AlignedCol::Delete { ref_aa: query[i] });
            continue;
        }

        let t = trace[i * stride + j];
        match state {
            DpTraceState::MatchOrSub => match t & TRACE_PREDECESSOR_MASK {
                TRACE_PRED_MATCH_OR_SUB => {
                    i -= 1;
                    j -= 1;
                    cols_rev.push(AlignedCol::MatchOrSub {
                        ref_aa: query[i],
                        target_aa: centroid[j],
                    });
                }
                TRACE_PRED_DELETE_FROM_QUERY => state = DpTraceState::DeleteFromQuery,
                _ => state = DpTraceState::InsertInCentroid,
            },
            DpTraceState::DeleteFromQuery => {
                let stay_f = (t & TRACE_EXTEND_F) != 0;
                i -= 1;
                cols_rev.push(AlignedCol::Delete { ref_aa: query[i] });
                if !stay_f {
                    state = DpTraceState::MatchOrSub;
                }
            }
            DpTraceState::InsertInCentroid => {
                let stay_e = (t & TRACE_EXTEND_E) != 0;
                j -= 1;
                cols_rev.push(AlignedCol::Insert {
                    target_aa: centroid[j],
                });
                if !stay_e {
                    state = DpTraceState::MatchOrSub;
                }
            }
        }
    }

    cols_rev.reverse();
    cols_rev
}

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

/// Signed Gotoh alignment score returned by [`score_joint_1d_3di_into_scratch`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JointDpScore(pub i32);

/// Computes the exact signed semi-global/global Gotoh alignment score
/// `S_joint(i, j) = w_1d * BLOSUM62(q_i, t_j) + w_3di * MAT3DI(s_q[i], s_t[j])`
/// using only the 1D row buffers `scratch.h_row` and `scratch.f_row` (`O(|T|)` space, zero
/// `scratch.trace` allocations or writes).
///
/// Mathematically guaranteed to produce `JointDpScore(score)` identical to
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
        w_1d,
        w_3di,
        &FOLDSEEK_3DI_SCORES,
        scratch,
    )
}

/// Computes the exact signed semi-global/global Gotoh alignment score using an explicit
/// $21 \times 21$ `scores_3di` log-odds matrix.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit scores_3di parameter avoids heap allocation during VQ-VAE model selection"
)]
pub fn score_joint_1d_3di_with_scores_into_scratch(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    target_aa: &[Residue],
    target_3di: &[State3Di],
    w_1d: i32,
    w_3di: i32,
    scores_3di: &[[i8; 21]; 21],
    scratch: &mut AlignerScratch,
) -> Option<JointDpScore> {
    let query_len = query_3di.len().min(usize::from(u16::MAX));
    let target_len = target_3di.len().min(usize::from(u16::MAX));
    if query_len == 0 || target_len == 0 {
        return None;
    }

    let use_1d = w_1d != 0 && query_aa.len() >= query_len && target_aa.len() >= target_len;
    let stride = target_len + 1;

    scratch.h_row.clear();
    scratch.h_row.resize(stride, NEG_INF);
    scratch.f_row.clear();
    scratch.f_row.resize(stride, NEG_INF);

    let h_row = &mut scratch.h_row[..stride];
    let f_row = &mut scratch.f_row[..stride];
    let free_query_overhang = query_len > target_len;

    h_row[0] = 0;
    for (t_idx, h_slot) in h_row.iter_mut().enumerate().skip(1) {
        let t_i32 = i32::try_from(t_idx).unwrap_or(i32::MAX);
        *h_slot = if free_query_overhang {
            GAP_OPEN + (t_i32 - 1) * GAP_EXTEND
        } else {
            t_i32 * GAP_EXTEND
        };
    }

    for q_idx in 1..=query_len {
        let is_last_q = q_idx == query_len;
        let scores_3di_q = &scores_3di[query_3di[q_idx - 1].as_usize()];
        let scores_1d_q = use_1d.then(|| &BLOSUM62_SCORES[query_aa[q_idx - 1].as_usize()]);
        let mut prev_h_diag = h_row[0];
        h_row[0] = if free_query_overhang {
            0
        } else {
            i32::try_from(q_idx).unwrap_or(i32::MAX) * GAP_EXTEND
        };
        f_row[0] = NEG_INF;

        let mut e_val = NEG_INF;
        for t_idx in 1..=target_len {
            let t_st = target_3di[t_idx - 1].as_usize();
            let mut sub_score = i32::from(scores_3di_q[t_st]) * w_3di;
            if let Some(s1d) = scores_1d_q {
                sub_score += i32::from(s1d[target_aa[t_idx - 1].as_usize()]) * w_1d;
            }
            let ((f_open, f_ext), e_open) = terminal_overhang_gap_params(
                GAP_OPEN,
                is_last_q,
                t_idx == target_len,
                free_query_overhang,
            );

            let f_curr = (f_row[t_idx] + f_ext).max(h_row[t_idx] + f_open);
            f_row[t_idx] = f_curr;

            let e_curr = (e_val + GAP_EXTEND).max(h_row[t_idx - 1] + e_open);
            e_val = e_curr;

            let diag = prev_h_diag + sub_score;
            prev_h_diag = h_row[t_idx];

            h_row[t_idx] = diag.max(f_curr).max(e_curr);
        }
    }

    Some(JointDpScore(h_row[target_len]))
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

/// Result of joint $1\text{D}\ (\text{BLOSUM62}) + 3\text{Di}\ (\text{Foldseek } 21\times 21)$ affine-gap alignment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Joint3DiAlignment {
    pub score: i32,
    pub pct_id_1d: u8,
    pub pct_id_3di: u8,
    pub cov_query: u8,
    pub cov_target: u8,
    pub query_start: u16,
    pub query_end: u16,
    pub target_start: u16,
    pub target_end: u16,
    pub cigar: String,
    /// 0-based `(query_idx, target_idx)` paired residue indices across all aligned (`MatchOrSub`) columns,
    /// ready for Stage 3 Kabsch `TM-score` and `lDDT` evaluation.
    pub aligned_pairs: Vec<(u16, u16)>,
}

/// Aligns `(query_aa, query_3di)` against `(target_aa, target_3di)` using a dual-modal substitution score
/// `S_joint(i, j) = w_1d * BLOSUM62(q_i, t_j) + w_3di * MAT3DI(s_q[i], s_t[j])`
/// inside reusable [`AlignerScratch`] buffers.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Cohesive Gotoh affine-gap DP forward pass and single-pass CIGAR + coordinate pair traceback"
)]
pub fn align_joint_1d_3di_into_scratch(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    target_aa: &[Residue],
    target_3di: &[State3Di],
    w_1d: i32,
    w_3di: i32,
    scratch: &mut AlignerScratch,
) -> Joint3DiAlignment {
    let query_len = query_3di.len().min(usize::from(u16::MAX));
    let target_len = target_3di.len().min(usize::from(u16::MAX));
    if query_len == 0 || target_len == 0 {
        return Joint3DiAlignment {
            score: 0,
            pct_id_1d: 0,
            pct_id_3di: 0,
            cov_query: 0,
            cov_target: 0,
            query_start: 0,
            query_end: 0,
            target_start: 0,
            target_end: 0,
            cigar: String::new(),
            aligned_pairs: Vec::new(),
        };
    }

    let use_1d = w_1d != 0 && query_aa.len() >= query_len && target_aa.len() >= target_len;
    let stride = target_len + 1;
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
    let free_query_overhang = query_len > target_len;

    init_trace_first_row(h_row, trace, target_len, free_query_overhang);

    for q_idx in 1..=query_len {
        let is_last_q = q_idx == query_len;
        let scores_3di_q = &FOLDSEEK_3DI_SCORES[query_3di[q_idx - 1].as_usize()];
        let scores_1d_q = use_1d.then(|| &BLOSUM62_SCORES[query_aa[q_idx - 1].as_usize()]);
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
        for t_idx in 1..=target_len {
            let t_st = target_3di[t_idx - 1].as_usize();
            let mut sub_score = i32::from(scores_3di_q[t_st]) * w_3di;
            if let Some(s1d) = scores_1d_q {
                sub_score += i32::from(s1d[target_aa[t_idx - 1].as_usize()]) * w_1d;
            }
            let ((f_open, f_ext), e_open) = terminal_overhang_gap_params(
                GAP_OPEN,
                is_last_q,
                t_idx == target_len,
                free_query_overhang,
            );

            let f_from_m = h_row[t_idx] + f_open;
            let f_from_f = f_row[t_idx] + f_ext;
            let mut t_byte = TRACE_PRED_MATCH_OR_SUB;
            let f_curr = if f_from_f >= f_from_m {
                t_byte |= TRACE_EXTEND_F;
                f_from_f
            } else {
                f_from_m
            };
            f_row[t_idx] = f_curr;

            let e_from_m = h_row[t_idx - 1] + e_open;
            let e_from_e = e_val + GAP_EXTEND;
            let e_curr = if e_from_e >= e_from_m {
                t_byte |= TRACE_EXTEND_E;
                e_from_e
            } else {
                e_from_m
            };
            e_val = e_curr;

            let diag = prev_h_diag + sub_score;
            prev_h_diag = h_row[t_idx];

            if diag >= e_curr && diag >= f_curr {
                h_row[t_idx] = diag;
            } else if f_curr >= e_curr {
                h_row[t_idx] = f_curr;
                t_byte |= TRACE_PRED_DELETE_FROM_QUERY;
            } else {
                h_row[t_idx] = e_curr;
                t_byte |= TRACE_PRED_INSERT_IN_CENTROID;
            }
            row_trace[t_idx] = t_byte;
        }
    }

    let score = h_row[target_len];
    let mut i = query_len;
    let mut j = target_len;
    let mut state = DpTraceState::MatchOrSub;
    let mut aligned_pairs = Vec::with_capacity(query_len.min(target_len));
    let mut ops_rev: Vec<char> = Vec::with_capacity(query_len + target_len);

    while i > 0 || j > 0 {
        if i == 0 {
            j -= 1;
            ops_rev.push('I');
            continue;
        }
        if j == 0 {
            i -= 1;
            ops_rev.push('D');
            continue;
        }
        let t = trace[i * stride + j];
        match state {
            DpTraceState::MatchOrSub => match t & TRACE_PREDECESSOR_MASK {
                TRACE_PRED_MATCH_OR_SUB => {
                    i -= 1;
                    j -= 1;
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "query_len and target_len are capped at u16::MAX, so i and j fit in u16"
                    )]
                    aligned_pairs.push((i as u16, j as u16));
                    ops_rev.push('M');
                }
                TRACE_PRED_DELETE_FROM_QUERY => state = DpTraceState::DeleteFromQuery,
                _ => state = DpTraceState::InsertInCentroid,
            },
            DpTraceState::DeleteFromQuery => {
                let stay_f = (t & TRACE_EXTEND_F) != 0;
                i -= 1;
                ops_rev.push('D');
                if !stay_f {
                    state = DpTraceState::MatchOrSub;
                }
            }
            DpTraceState::InsertInCentroid => {
                let stay_e = (t & TRACE_EXTEND_E) != 0;
                j -= 1;
                ops_rev.push('I');
                if !stay_e {
                    state = DpTraceState::MatchOrSub;
                }
            }
        }
    }

    aligned_pairs.reverse();

    let aligned_cols = aligned_pairs.len();
    let mut matches_1d = 0usize;
    let mut matches_3di = 0usize;
    let mut comparable_3di_cols = 0usize;
    for &(q_p, t_p) in &aligned_pairs {
        let q_u = usize::from(q_p);
        let t_u = usize::from(t_p);
        let q_s = query_3di[q_u];
        let t_s = target_3di[t_u];
        if q_s != State3Di::Unknown || t_s != State3Di::Unknown {
            comparable_3di_cols += 1;
            if q_s == t_s {
                matches_3di += 1;
            }
        }
        if use_1d && query_aa[q_u] == target_aa[t_u] {
            matches_1d += 1;
        }
    }

    let raw_pct_1d = if use_1d {
        (matches_1d * 100)
            .checked_div(aligned_cols)
            .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100))
    } else {
        0
    };
    let pct_id_3di = if w_3di > 0 && comparable_3di_cols > 0 {
        (matches_3di * 100)
            .checked_div(comparable_3di_cols)
            .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100))
    } else {
        raw_pct_1d
    };
    let pct_id_1d = if use_1d { raw_pct_1d } else { pct_id_3di };
    let cov_query = (aligned_cols * 100)
        .checked_div(query_len)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
    let cov_target = (aligned_cols * 100)
        .checked_div(target_len)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));

    let (query_start, query_end, target_start, target_end) =
        if let (Some(&(fq, ft)), Some(&(lq, lt))) = (aligned_pairs.first(), aligned_pairs.last()) {
            (
                fq.saturating_add(1),
                lq.saturating_add(1),
                ft.saturating_add(1),
                lt.saturating_add(1),
            )
        } else {
            (0, 0, 0, 0)
        };

    let mut cigar = String::new();
    let mut pending_op: Option<(char, u32)> = None;
    for &op_c in ops_rev.iter().rev() {
        if let Some((prev_c, prev_n)) = &mut pending_op {
            if *prev_c == op_c {
                *prev_n = prev_n.saturating_add(1);
                continue;
            }
            let _ = write!(cigar, "{prev_n}{prev_c}");
        }
        pending_op = Some((op_c, 1));
    }
    if let Some((prev_c, prev_n)) = pending_op {
        let _ = write!(cigar, "{prev_n}{prev_c}");
    }

    Joint3DiAlignment {
        score,
        pct_id_1d,
        pct_id_3di,
        cov_query,
        cov_target,
        query_start,
        query_end,
        target_start,
        target_end,
        cigar,
        aligned_pairs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_score_joint_1d_3di_matches_full_traceback_and_skips_trace() {
        let q_aa = [
            Residue::M,
            Residue::K,
            Residue::V,
            Residue::L,
            Residue::I,
            Residue::F,
            Residue::A,
            Residue::G,
            Residue::T,
            Residue::S,
        ];
        let q_3di = [
            State3Di::S0,
            State3Di::S1,
            State3Di::S2,
            State3Di::S3,
            State3Di::S4,
            State3Di::S5,
            State3Di::S6,
            State3Di::S7,
            State3Di::S8,
            State3Di::S9,
        ];
        let t_aa = [
            Residue::M,
            Residue::K,
            Residue::V,
            Residue::A,
            Residue::G,
            Residue::T,
            Residue::S,
            Residue::W,
        ];
        let t_3di = [
            State3Di::S0,
            State3Di::S1,
            State3Di::S2,
            State3Di::S5,
            State3Di::S6,
            State3Di::S7,
            State3Di::S8,
            State3Di::S10,
        ];

        for (qa, q3, ta, t3) in [
            (&q_aa[..], &q_3di[..], &t_aa[..], &t_3di[..]),
            (&t_aa[..], &t_3di[..], &q_aa[..], &q_3di[..]),
            (&q_aa[..3], &q_3di[..3], &t_aa[..], &t_3di[..]),
        ] {
            let mut score_scratch = AlignerScratch::new();
            let Some(score_only) =
                score_joint_1d_3di_into_scratch(qa, q3, ta, t3, 1, 2, &mut score_scratch)
            else {
                panic!("Expected Some(JointDpScore) for non-empty inputs");
            };
            assert!(
                score_scratch.trace.is_empty(),
                "score_joint_1d_3di_into_scratch must never allocate or write scratch.trace"
            );

            let mut full_scratch = AlignerScratch::new();
            let full = align_joint_1d_3di_into_scratch(qa, q3, ta, t3, 1, 2, &mut full_scratch);
            assert_eq!(score_only.0, full.score);
        }
    }

    #[test]
    fn pssm_profile_and_affine_alignment_elevate_conserved_homologs() {
        let query: Vec<Residue> = "MKWVTFISLLFLFSSAYSRGVFRR"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let pass1_centroid: Vec<Residue> = "MKWVTFIALLFLFSSAYSRGVFRR"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let remote_homolog: Vec<Residue> = "MKWVAFIALLFLFSSAYSRGVFRR"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();

        let aln1 = align_query_to_centroid(&query, &pass1_centroid);
        let pssm = QueryPssmProfile::from_pass1_centroids(
            &query,
            &[(&pass1_centroid, &aln1.query_to_centroid, aln1.pct_id)],
        );
        assert_eq!(pssm.len(), query.len());

        let mut scratch = AlignerScratch::new();
        let aln2 = align_pssm_to_centroid_with_options(
            &query,
            &pssm,
            &remote_homolog,
            20,
            CompositionBiasMode::LocalSlidingWindow20,
            ScoringMode::StandardBlosum62,
            None,
            &mut scratch,
        )
        .expect("PSSM alignment should succeed");
        assert!(aln2.score > 0);
        assert!(aln2.pct_id >= 90);
        assert_eq!(aln2.cov_query, 100);
    }
}
