//! Two-Pass Thresholded Affine-Gap BLOSUM62 Aligner (`pvault_core::search::align_dp`).

pub mod joint_3di_dp;
pub mod pssm_dp;
pub mod seq_dp;

pub use joint_3di_dp::*;
pub use pssm_dp::*;
pub use seq_dp::*;

use crate::delta::{AlignedCol, extract_delta};
use crate::simd::{
    NEG_INF_I16, ScoreOnlySimdRowParams, ScoreOnlySimdRowState, select_max_i32,
    step_score_only_row_uniform_simd,
};
use crate::types::{
    CentroidCol, Construct, DeltaOp, EntropyBin, Residue, SequenceDelta, Span1, State3Di,
};
use core::fmt::Write as _;
use core::num::NonZeroU32;

// INV-W1A-X-GUARD-3LAYER-2: Residue::X must never score positively against itself in BLOSUM62.
const _: () =
    assert!(crate::blosum::BLOSUM62_SCORES[Residue::X.as_usize()][Residue::X.as_usize()] <= 0);

/// Overhang-clipped, query-centric `MMseqs2` / SAM CIGAR alignment record (`INV-CIGAR-MMSEQS-BIJECTION-1`).
///
/// Guarantees by construction:
/// - `aln_len >= 1`, `1 <= query_span.start() <= query_span.end()`, `1 <= target_span.start() <= target_span.end()`.
/// - `cigar` covers strictly `[query_span.start()..=query_span.end()] × [target_span.start()..=target_span.end()]`
///   with zero leading or trailing `I`/`D` overhang operations.
/// - Polarity follows `MMseqs2` / SAM / PAF convention (`M` = 1 query + 1 target, `I` = 1 query + 0 target,
///   `D` = 0 query + 1 target): `∑(M, I) == query_span.len()`, `∑(M, D) == target_span.len()`,
///   `∑(M, I, D) == aln_len.get()`, `matches_1d + mismatches_1d == ∑(M)`, and
///   `gap_opens == count_runs(I) + count_runs(D)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalCigarAlignment<QFrame, TFrame> {
    pub query_span: Span1<QFrame>,
    pub target_span: Span1<TFrame>,
    pub aln_len: NonZeroU32,
    pub matches_1d: u16,
    pub mismatches_1d: u16,
    pub gap_opens: u16,
    pub cigar: String,
}

impl<QFrame, TFrame> LocalCigarAlignment<QFrame, TFrame> {
    /// Pure 1D fractional sequence identity `matches_1d / aln_len` (`[0.0, 1.0]`) for `.m8` column 3.
    #[inline]
    #[must_use]
    pub fn fident_1d(&self) -> f64 {
        f64::from(self.matches_1d) / f64::from(self.aln_len.get())
    }

    /// Shifts `query_span` forward by `offset` (`0-based` sub-window origin), returning `None`
    /// if `query_span.end() + offset` overflows `u16::MAX`.
    #[inline]
    #[must_use]
    pub fn with_query_offset(&self, offset: u16) -> Option<Self> {
        let shifted_q = self.query_span.checked_shift(offset)?;
        Some(Self {
            query_span: shifted_q,
            target_span: self.target_span,
            aln_len: self.aln_len,
            matches_1d: self.matches_1d,
            mismatches_1d: self.mismatches_1d,
            gap_opens: self.gap_opens,
            cigar: self.cigar.clone(),
        })
    }
}

impl LocalCigarAlignment<Construct, CentroidCol> {
    /// Builds an overhang-clipped MMseqs2-polarity [`LocalCigarAlignment`] from a `.pvpack`
    /// `SequenceDelta` (`Q -> C_k`), returning `None` iff `delta` contains zero `Match | Substitute`
    /// columns (`aligned_cols == 0`).
    #[must_use]
    pub fn from_sequence_delta(delta: &SequenceDelta) -> Option<Self> {
        let is_aligned_op = |op: &DeltaOp| match op {
            DeltaOp::Match { len } => len.get() > 0,
            DeltaOp::Substitute { ranks } => !ranks.is_empty(),
            DeltaOp::Insert { .. } | DeltaOp::Delete { .. } => false,
        };
        let first_idx = delta.ops.iter().position(is_aligned_op)?;
        let last_idx = delta.ops.iter().rposition(is_aligned_op)?;

        let mut q_pos0 = delta.start_pos;
        let mut c_pos0 = 0u16;
        for op in &delta.ops[..first_idx] {
            match op {
                DeltaOp::Delete { len } => q_pos0 = q_pos0.saturating_add(len.get()),
                DeltaOp::Insert { residues } => {
                    let n = u16::try_from(residues.len()).unwrap_or(u16::MAX);
                    c_pos0 = c_pos0.saturating_add(n);
                }
                DeltaOp::Match { .. } | DeltaOp::Substitute { .. } => {}
            }
        }

        let first_q1 = q_pos0.checked_add(1)?;
        let first_c1 = c_pos0.checked_add(1)?;
        let mut matches_1d = 0u16;
        let mut mismatches_1d = 0u16;
        let mut gap_opens = 0u16;
        let mut aln_len_raw = 0u32;
        let mut cigar = String::with_capacity((last_idx - first_idx + 1) * 4);
        let mut pending: Option<(char, u32)> = None;

        let mut push_cigar_op = |op_c: char, count: u32| {
            if count == 0 {
                return;
            }
            aln_len_raw = aln_len_raw.saturating_add(count);
            if let Some((prev_c, prev_n)) = &mut pending {
                if *prev_c == op_c {
                    *prev_n = prev_n.saturating_add(count);
                    return;
                }
                let _ = write!(cigar, "{prev_n}{prev_c}");
            }
            if matches!(op_c, 'I' | 'D') {
                gap_opens = gap_opens.saturating_add(1);
            }
            pending = Some((op_c, count));
        };

        for op in &delta.ops[first_idx..=last_idx] {
            match op {
                DeltaOp::Match { len } => {
                    let n = len.get();
                    q_pos0 = q_pos0.checked_add(n)?;
                    c_pos0 = c_pos0.checked_add(n)?;
                    matches_1d = matches_1d.saturating_add(n);
                    push_cigar_op('M', u32::from(n));
                }
                DeltaOp::Substitute { ranks } => {
                    let n = u16::try_from(ranks.len()).ok()?;
                    q_pos0 = q_pos0.checked_add(n)?;
                    c_pos0 = c_pos0.checked_add(n)?;
                    mismatches_1d = mismatches_1d.saturating_add(n);
                    push_cigar_op('M', u32::from(n));
                }
                DeltaOp::Delete { len } => {
                    // Deleted going Q -> C_k means present in query, absent in target => MMseqs2 'I'.
                    let n = len.get();
                    q_pos0 = q_pos0.checked_add(n)?;
                    push_cigar_op('I', u32::from(n));
                }
                DeltaOp::Insert { residues } => {
                    // Inserted going Q -> C_k means absent in query, present in target => MMseqs2 'D'.
                    let n = u16::try_from(residues.len()).ok()?;
                    c_pos0 = c_pos0.checked_add(n)?;
                    push_cigar_op('D', u32::from(n));
                }
            }
        }
        if let Some((prev_c, prev_n)) = pending {
            let _ = write!(cigar, "{prev_n}{prev_c}");
        }

        Some(Self {
            query_span: Span1::from_raw_1based(first_q1, q_pos0)?,
            target_span: Span1::from_raw_1based(first_c1, c_pos0)?,
            aln_len: NonZeroU32::new(aln_len_raw)?,
            matches_1d,
            mismatches_1d,
            gap_opens,
            cigar,
        })
    }
}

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
    /// Overhang-clipped MMseqs2-polarity alignment (`None` iff `aligned_cols == 0`).
    pub alignment: Option<LocalCigarAlignment<Construct, CentroidCol>>,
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
    pub(super) h_packed: Vec<i64>,
    pub(super) f_packed: Vec<i64>,
    pub(super) h_row: Vec<i32>,
    pub(super) f_row: Vec<i32>,
    pub(super) h_row_i16: Vec<i16>,
    pub(super) f_row_i16: Vec<i16>,
    pub(super) simd_rows_i16: Vec<crate::simd::PrecomputedSimdRowI16>,
    pub(super) trace: Vec<u8>,
    pub(super) comp_bias: Vec<i8>,
    /// Reusable unpacked target residue buffer for zero-allocation Stage-2 candidate evaluation.
    pub target_aa: Vec<Residue>,
    /// Reusable unpacked target 3Di state buffer for zero-allocation Stage-2 candidate evaluation.
    pub target_3di: Vec<State3Di>,
}

impl CentroidAlignment {
    /// Returns the number of aligned columns (`Match` + `Substitute`) in `query_to_centroid`.
    #[inline]
    #[must_use]
    pub fn aligned_cols(&self) -> usize {
        self.alignment.as_ref().map_or(0, |lca| {
            usize::from(lca.matches_1d) + usize::from(lca.mismatches_1d)
        })
    }

    /// Computes conserved-core sequence identity (`0..=100`) across aligned columns where the
    /// centroid has `EntropyBin::Conserved`, excluding ambiguous `Residue::X == Residue::X` pairs
    /// from the match numerator while retaining them in the aligned denominator
    /// (`INV-W1A-X-GUARD-3LAYER-2`). Falls back to `self.pct_id` when the centroid has zero
    /// `EntropyBin::Conserved` aligned columns.
    #[must_use]
    pub fn compute_core_pct_id(
        &self,
        query: &[Residue],
        centroid_entropy_bins: &[EntropyBin],
    ) -> u8 {
        if centroid_entropy_bins.is_empty() {
            return self.pct_id;
        }
        let mut q_pos = usize::from(self.query_to_centroid.start_pos);
        let mut c_pos = 0usize;
        let mut core_matches = 0usize;
        let mut core_aligned = 0usize;

        for op in &self.query_to_centroid.ops {
            match op {
                DeltaOp::Match { len } => {
                    let n = usize::from(len.get());
                    for offset in 0..n {
                        if centroid_entropy_bins
                            .get(c_pos.saturating_add(offset))
                            .copied()
                            == Some(EntropyBin::Conserved)
                        {
                            core_aligned += 1;
                            if query.get(q_pos.saturating_add(offset)).copied() != Some(Residue::X)
                            {
                                core_matches += 1;
                            }
                        }
                    }
                    q_pos = q_pos.saturating_add(n);
                    c_pos = c_pos.saturating_add(n);
                }
                DeltaOp::Substitute { ranks } => {
                    let n = ranks.len();
                    for offset in 0..n {
                        if centroid_entropy_bins
                            .get(c_pos.saturating_add(offset))
                            .copied()
                            == Some(EntropyBin::Conserved)
                        {
                            core_aligned += 1;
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

        (core_matches * 100)
            .checked_div(core_aligned)
            .map_or(self.pct_id, |pct| u8::try_from(pct.min(100)).unwrap_or(100))
    }
}

/// Finalizes a traced [`CentroidAlignment`] from `cols` while preserving lossless
/// `SequenceDelta` bijection (`Decode(Q, Delta) == C`) and excluding ambiguous `Residue::X == Residue::X`
/// pairs from `pct_id`, `pct_id_aligned`, `core_pct_id`, and `LocalCigarAlignment::matches_1d`
/// (`INV-W1A-X-GUARD-3LAYER-2`).
pub(super) fn finalize_centroid_alignment_from_cols(
    score: i32,
    query: &[Residue],
    centroid: &[Residue],
    cols: Vec<AlignedCol>,
    entropy_bins: Option<&[EntropyBin]>,
) -> CentroidAlignment {
    let mut non_x_matches = 0usize;
    let mut x_x_matches = 0usize;
    let mut aligned_cols = 0usize;
    for col in &cols {
        if let AlignedCol::MatchOrSub { ref_aa, target_aa } = *col {
            aligned_cols += 1;
            if ref_aa == target_aa {
                if ref_aa == Residue::X {
                    x_x_matches += 1;
                } else {
                    non_x_matches += 1;
                }
            }
        }
    }
    let delta = extract_delta(cols);
    let pct_id_aligned = (non_x_matches * 100)
        .checked_div(aligned_cols)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
    let cov_query = (aligned_cols * 100)
        .checked_div(query.len())
        .map_or(100, |v| u8::try_from(v.min(100)).unwrap_or(100));
    let cov_target = (aligned_cols * 100)
        .checked_div(centroid.len())
        .map_or(100, |v| u8::try_from(v.min(100)).unwrap_or(100));
    let mut alignment = LocalCigarAlignment::from_sequence_delta(&delta);
    if x_x_matches > 0
        && let Some(ref mut lca) = alignment
    {
        let x_u16 = u16::try_from(x_x_matches).unwrap_or(u16::MAX);
        let ded = x_u16.min(lca.matches_1d);
        lca.matches_1d -= ded;
        lca.mismatches_1d = lca.mismatches_1d.saturating_add(ded);
    }
    let mut aln = CentroidAlignment {
        score,
        pct_id: pct_id_aligned,
        pct_id_aligned,
        core_pct_id: pct_id_aligned,
        cov_query,
        cov_target,
        alignment,
        query_to_centroid: delta,
    };
    if let Some(bins) = entropy_bins {
        aln.core_pct_id = aln.compute_core_pct_id(query, bins);
    }
    aln
}

const MAX_TLS_ROW_CAP: usize = 8_192;
const MAX_TLS_TRACE_CAP: usize = 262_144;

thread_local! {
    static TLS_ALIGNER_SCRATCH: std::cell::Cell<Option<AlignerScratch>> =
        const { std::cell::Cell::new(None) };
}

struct TlsAlignerScratchGuard {
    scratch: Option<AlignerScratch>,
}

impl TlsAlignerScratchGuard {
    #[inline]
    fn checkout() -> Self {
        let scratch = TLS_ALIGNER_SCRATCH
            .with(std::cell::Cell::take)
            .unwrap_or_default();
        Self {
            scratch: Some(scratch),
        }
    }
}

impl Drop for TlsAlignerScratchGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(mut scratch) = self.scratch.take() {
            scratch.reset_and_trim_high_water();
            TLS_ALIGNER_SCRATCH.with(|cell| {
                if let Some(existing) = cell.take() {
                    cell.set(Some(existing));
                } else {
                    cell.set(Some(scratch));
                }
            });
        }
    }
}

/// Executes `f` with a thread-local [`AlignerScratch`] checked out via an RAII take-and-restore
/// guard (`INV-TLS-BOUNDED-GUARD`).
///
/// Re-entrant calls on the same thread (e.g., via nested Rayon work-stealing) safely fall back
/// to a fresh [`AlignerScratch`] without panicking, and outlier buffer capacities exceeding the
/// thread-local high-water mark are shrunk automatically on return.
#[inline]
pub fn with_tls_aligner_scratch<R, F>(f: F) -> R
where
    F: FnOnce(&mut AlignerScratch) -> R,
{
    let mut guard = TlsAlignerScratchGuard::checkout();
    let mut fallback;
    let scratch_ref = if let Some(ref mut s) = guard.scratch {
        s
    } else {
        fallback = AlignerScratch::new();
        &mut fallback
    };
    f(scratch_ref)
}

#[inline]
fn clear_and_trim_vec<T>(vec: &mut Vec<T>, max_cap: usize) {
    vec.clear();
    if vec.capacity() > max_cap {
        vec.shrink_to(max_cap);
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
            h_row_i16: Vec::new(),
            f_row_i16: Vec::new(),
            simd_rows_i16: Vec::new(),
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
            h_row_i16: Vec::with_capacity(stride),
            f_row_i16: Vec::with_capacity(stride),
            simd_rows_i16: Vec::with_capacity(max_query_len),
            trace: Vec::with_capacity((max_query_len + 1) * stride),
            comp_bias: Vec::with_capacity(max_query_len),
            target_aa: Vec::with_capacity(max_centroid_len),
            target_3di: Vec::with_capacity(max_centroid_len),
        }
    }

    /// Clears all internal DP and target residue vectors, shrinking any buffer whose capacity
    /// exceeds the thread-local high-water bound (`INV-TLS-BOUNDED-GUARD`).
    #[inline]
    pub fn reset_and_trim_high_water(&mut self) {
        clear_and_trim_vec(&mut self.h_packed, MAX_TLS_ROW_CAP);
        clear_and_trim_vec(&mut self.f_packed, MAX_TLS_ROW_CAP);
        clear_and_trim_vec(&mut self.h_row, MAX_TLS_ROW_CAP);
        clear_and_trim_vec(&mut self.f_row, MAX_TLS_ROW_CAP);
        clear_and_trim_vec(&mut self.h_row_i16, MAX_TLS_ROW_CAP);
        clear_and_trim_vec(&mut self.f_row_i16, MAX_TLS_ROW_CAP);
        clear_and_trim_vec(&mut self.simd_rows_i16, MAX_TLS_ROW_CAP);
        clear_and_trim_vec(&mut self.trace, MAX_TLS_TRACE_CAP);
        clear_and_trim_vec(&mut self.comp_bias, MAX_TLS_ROW_CAP);
        clear_and_trim_vec(&mut self.target_aa, MAX_TLS_ROW_CAP);
        clear_and_trim_vec(&mut self.target_3di, MAX_TLS_ROW_CAP);
    }
}

pub(super) const GAP_OPEN: i32 = -11;
pub(super) const GAP_EXTEND: i32 = -1;
pub(super) const GAP_OPEN_I16: i16 = -11;
pub(super) const GAP_EXTEND_I16: i16 = -1;
pub(super) const NEG_INF: i32 = -1_000_000_000;
pub(super) const GAP_EXTEND_PACKED: i64 = (GAP_EXTEND as i64) << 32;
pub(super) const NEG_INF_PACKED: i64 = (NEG_INF as i64) << 32;

#[inline]
#[expect(
    clippy::cast_sign_loss,
    reason = "Lower 32 bits of packed DP word hold two unsigned 16-bit counters (matches in bits 16..32, aligned_cols in bits 0..16) masked by 0xFFFF"
)]
pub(super) const fn unpack_dp_stats(packed: i64) -> DpPathStats {
    DpPathStats {
        matches: ((packed >> 16) & 0xFFFF) as u16,
        aligned_cols: (packed & 0xFFFF) as u16,
    }
}

/// Compares the signed 32-bit `score` stored in the upper 32 bits of `a` and `b` (`score(a) >= score(b)`),
/// ignoring the `(matches, aligned_cols)` payload in the lower 32 bits.
#[inline]
pub(super) const fn ge_packed_score(a: i64, b: i64) -> bool {
    (a | 0xFFFF_FFFF) >= b
}

/// Branchlessly selects `a` when `ge_packed_score(a, b)` is true, and `b` otherwise (`cmovge` on `x86_64`).
#[inline]
pub(super) fn select_ge_packed(a: i64, b: i64) -> i64 {
    core::hint::select_unpredictable(ge_packed_score(a, b), a, b)
}

/// Branchlessly encodes the Gotoh `H` predecessor state (`0 = MatchOrSub`, `1 = DeleteFromQuery`,
/// `2 = InsertInCentroid`) and `(ext_e, ext_f)` trace bitflags into a single `u8`.
#[inline]
pub(super) const fn pack_trace_byte(
    diag: i32,
    best_gap: i32,
    f_curr: i32,
    e_curr: i32,
    ext_e: bool,
    ext_f: bool,
) -> u8 {
    let is_gap = (diag < best_gap) as u8;
    let is_ins = (f_curr < e_curr) as u8;
    let pred = is_gap + (is_gap & is_ins);
    pred | ((ext_e as u8) << 2) | ((ext_f as u8) << 3)
}

/// Query row parameters for a Pass-1 packed `(score << 32) | (matches << 16) | aligned_cols`
/// affine Gotoh DP sweep under four-terminus free overhangs (`INV-DP-SYMMETRIC-OVERHANG-1`).
#[derive(Copy, Clone)]
pub(super) struct Pass1RowQuery<'a> {
    pub(super) scores_q: &'a [i8; Residue::COUNT],
    pub(super) q_aa: usize,
    pub(super) q_bias: i8,
    pub(super) is_last_q: bool,
}

/// Mutable row scratch slices and initial upper-left diagonal value for a Pass-1 DP sweep.
pub(super) struct Pass1RowState<'a> {
    pub(super) prev_h_diag: i64,
    pub(super) h_packed: &'a mut [i64],
    pub(super) f_packed: &'a mut [i64],
}

/// Query row parameters for a Pass-2 full-traceback or Pass-1 score-only affine Gotoh DP sweep
/// under four-terminus free overhangs (`INV-DP-SYMMETRIC-OVERHANG-1`).
#[derive(Copy, Clone)]
pub(super) struct TraceRowQuery<'a> {
    pub(super) scores_q: &'a [i8; Residue::COUNT],
    pub(super) q_bias: i8,
    pub(super) q_gap_open: i32,
    pub(super) q_gap_ext: i32,
    pub(super) is_last_q: bool,
}

/// Mutable row scratch slices and initial upper-left diagonal value for a Pass-2 DP sweep.
pub(super) struct TraceRowState<'a> {
    pub(super) prev_h_diag: i32,
    pub(super) h_row: &'a mut [i32],
    pub(super) f_row: &'a mut [i32],
    pub(super) row_trace: &'a mut [u8],
}

/// Mutable 32-bit score-only row scratch slices and initial upper-left diagonal value for a
/// Pass-1 score-gated DP sweep (`INV-DP-SCORE-GATE-1`).
pub(super) struct ScoreOnlyRowState<'a> {
    pub(super) prev_h_diag: i32,
    pub(super) h_row: &'a mut [i32],
    pub(super) f_row: &'a mut [i32],
}

/// Evaluates a single Pass-1 row of 32-bit `i32` score-only Gotoh DP cells when `entropy_bins`
/// is `None`, avoiding 64-bit `0xFFFF_FFFF` packed bitmasks and `trace` writes (`INV-DP-SCORE-GATE-1`).
#[inline]
pub(super) fn step_pass1_row_score_only_uniform(
    centroid: &[Residue],
    q: TraceRowQuery<'_>,
    state: ScoreOnlyRowState<'_>,
) {
    let centroid_len = centroid.len();
    let (e_open, e_ext) = if q.is_last_q {
        (0, 0)
    } else {
        (q.q_gap_open, q.q_gap_ext)
    };

    let ScoreOnlyRowState {
        prev_h_diag,
        h_row,
        f_row,
    } = state;
    let inner_len = centroid_len.saturating_sub(1);
    let mut simd_state = ScoreOnlySimdRowState {
        prev_h_diag,
        e_val: NEG_INF,
        h_left: h_row[0],
        h_row,
        f_row,
    };
    step_score_only_row_uniform_simd(
        &centroid[..inner_len],
        ScoreOnlySimdRowParams {
            scores_q: q.scores_q,
            q_bias: q.q_bias,
            gap_open: q.q_gap_open,
            gap_ext: q.q_gap_ext,
            e_open,
            e_ext,
            neg_inf: NEG_INF,
        },
        &mut simd_state,
    );

    let col = centroid_len;
    let c_last_aa = centroid[col - 1].as_usize();
    let sub_score = i32::from(q.scores_q[c_last_aa]) + i32::from(q.q_bias);
    let h_up = simd_state.h_row[col];
    let f_curr = select_max_i32(simd_state.f_row[col], h_up);
    simd_state.f_row[col] = f_curr;

    let e_first = e_open + e_ext;
    let e_curr = select_max_i32(simd_state.e_val + e_ext, simd_state.h_left + e_first);
    let diag = simd_state.prev_h_diag + sub_score;
    let v_curr = select_max_i32(diag, f_curr);
    simd_state.h_row[col] = select_max_i32(v_curr, e_curr);
}

/// Evaluates a single Pass-1 row of 32-bit `i32` score-only Gotoh DP cells when per-column
/// `entropy_bins` are active (`INV-DP-SCORE-GATE-1`).
#[inline]
pub(super) fn step_pass1_row_score_only_entropy(
    centroid: &[Residue],
    bins: &[EntropyBin],
    q: TraceRowQuery<'_>,
    mut state: ScoreOnlyRowState<'_>,
) {
    let centroid_len = centroid.len();
    let inner_len = centroid_len.saturating_sub(1);
    let q_gap_delta = q.q_gap_open - GAP_OPEN;
    let e_ext = if q.is_last_q { 0 } else { q.q_gap_ext };
    let mut e_val = NEG_INF;
    let mut h_left = state.h_row[0];

    for (c_idx, ((&c_res, h_slot), f_slot)) in centroid[..inner_len]
        .iter()
        .zip(&mut state.h_row[1..=inner_len])
        .zip(&mut state.f_row[1..=inner_len])
        .enumerate()
    {
        let c_bin = bins.get(c_idx).copied();
        let c_aa = c_res.as_usize();
        let (sub_score, base_col_gap_open) =
            entropy_adjusted_sub_and_gap(i32::from(q.scores_q[c_aa]), q.q_bias, c_bin);
        let col_gap_open = base_col_gap_open + q_gap_delta + q.q_gap_ext;
        let e_open = if q.is_last_q { 0 } else { col_gap_open };

        let h_up = *h_slot;
        let f_curr = select_max_i32(*f_slot + q.q_gap_ext, h_up + col_gap_open);
        *f_slot = f_curr;

        let e_curr = select_max_i32(e_val + e_ext, h_left + e_open);
        e_val = e_curr;

        let diag = state.prev_h_diag + sub_score;
        state.prev_h_diag = h_up;

        let v_curr = select_max_i32(diag, f_curr);
        let h_curr = select_max_i32(v_curr, e_curr);
        *h_slot = h_curr;
        h_left = h_curr;
    }

    let col = centroid_len;
    let c_idx = col - 1;
    let c_aa = centroid[c_idx].as_usize();
    let (sub_score, base_col_gap_open) = entropy_adjusted_sub_and_gap(
        i32::from(q.scores_q[c_aa]),
        q.q_bias,
        bins.get(c_idx).copied(),
    );
    let col_gap_open = base_col_gap_open + q_gap_delta;
    let (e_open, e_ext_last) = last_col_e_gap_params(col_gap_open, q.q_gap_ext, q.is_last_q);

    let h_up = state.h_row[col];
    let f_curr = select_max_i32(state.f_row[col], h_up);
    state.f_row[col] = f_curr;

    let e_curr = select_max_i32(e_val + e_ext_last, h_left + e_open);
    let diag = state.prev_h_diag + sub_score;
    let v_curr = select_max_i32(diag, f_curr);
    state.h_row[col] = select_max_i32(v_curr, e_curr);
}

/// Evaluates a single Pass-1 row of packed `(score << 32) | (matches << 16) | aligned_cols`
/// affine Gotoh DP cells when `entropy_bins` is `None`, hoisting all gap penalties out of the
/// `0..(centroid.len() - 1)` main loop.
#[inline]
pub(super) fn step_pass1_row_uniform_gaps(
    centroid: &[Residue],
    q: Pass1RowQuery<'_>,
    mut state: Pass1RowState<'_>,
) {
    let centroid_len = centroid.len();
    let q_bias_i32 = i32::from(q.q_bias);
    let q_is_non_x = q.q_aa != Residue::X.as_usize();
    let mut sub_lut = [0i64; Residue::COUNT];
    for (aa_idx, slot) in sub_lut.iter_mut().enumerate() {
        let adj_sub = i32::from(q.scores_q[aa_idx]) + q_bias_i32;
        *slot = (i64::from(adj_sub) << 32) | (i64::from(q_is_non_x && q.q_aa == aa_idx) << 16) | 1;
    }
    let gap_open_packed = i64::from(GAP_OPEN + GAP_EXTEND) << 32;
    let (e_open_packed, e_ext_packed) = if q.is_last_q {
        (0, 0)
    } else {
        (gap_open_packed, GAP_EXTEND_PACKED)
    };

    let mut e_val = NEG_INF_PACKED;
    let mut h_left = state.h_packed[0];
    let inner_len = centroid_len.saturating_sub(1);
    for ((&c_res, h_slot), f_slot) in centroid[..inner_len]
        .iter()
        .zip(&mut state.h_packed[1..=inner_len])
        .zip(&mut state.f_packed[1..=inner_len])
    {
        let diag = state.prev_h_diag + sub_lut[c_res.as_usize()];
        let h_up = *h_slot;
        state.prev_h_diag = h_up;

        let f_from_m = h_up + gap_open_packed;
        let f_from_f = *f_slot + GAP_EXTEND_PACKED;
        let f_curr = select_ge_packed(f_from_f, f_from_m);
        *f_slot = f_curr;

        let e_from_m = h_left + e_open_packed;
        let e_from_e = e_val + e_ext_packed;
        let e_curr = select_ge_packed(e_from_e, e_from_m);
        e_val = e_curr;

        let best_gap = select_ge_packed(f_curr, e_curr);
        let h_curr = select_ge_packed(diag, best_gap);
        *h_slot = h_curr;
        h_left = h_curr;
    }

    let col = centroid_len;
    let c_aa = centroid[col - 1].as_usize();
    let diag = state.prev_h_diag + sub_lut[c_aa];
    let h_up = state.h_packed[col];
    let f_curr = select_ge_packed(state.f_packed[col], h_up);
    state.f_packed[col] = f_curr;

    let e_from_m = h_left + e_open_packed;
    let e_from_e = e_val + e_ext_packed;
    let e_curr = select_ge_packed(e_from_e, e_from_m);

    let best_gap = select_ge_packed(f_curr, e_curr);
    state.h_packed[col] = select_ge_packed(diag, best_gap);
}

/// Banded variant of [`step_pass1_row_uniform_gaps`] evaluating columns `j_lo..=j_hi` (`1 <= j_lo <= j_hi <= target.len()`)
/// in `O(band_width)` time per row while matching the exact semi-global BLOSUM62 affine-gap recurrence.
#[inline]
pub(super) fn step_pass1_row_uniform_gaps_banded(
    target: &[Residue],
    q: Pass1RowQuery<'_>,
    mut state: Pass1RowState<'_>,
    col_range: core::ops::RangeInclusive<usize>,
) {
    let target_len = target.len();
    let j_lo = *col_range.start();
    let j_hi = *col_range.end();
    if j_lo == 0 || j_lo > j_hi || j_hi > target_len {
        return;
    }
    let q_bias_i32 = i32::from(q.q_bias);
    let q_is_non_x = q.q_aa != Residue::X.as_usize();
    let mut sub_lut = [0i64; Residue::COUNT];
    for (aa_idx, slot) in sub_lut.iter_mut().enumerate() {
        let adj_sub = i32::from(q.scores_q[aa_idx]) + q_bias_i32;
        *slot = (i64::from(adj_sub) << 32) | (i64::from(q_is_non_x && q.q_aa == aa_idx) << 16) | 1;
    }
    let gap_open_packed = i64::from(GAP_OPEN + GAP_EXTEND) << 32;
    let (e_open_packed, e_ext_packed) = if q.is_last_q {
        (0, 0)
    } else {
        (gap_open_packed, GAP_EXTEND_PACKED)
    };

    let mut e_val = NEG_INF_PACKED;
    let mut h_left = if j_lo == 1 {
        state.h_packed[0]
    } else {
        NEG_INF_PACKED
    };
    let inner_hi = j_hi.min(target_len.saturating_sub(1));
    if j_lo <= inner_hi {
        for ((&c_res, h_slot), f_slot) in target[(j_lo - 1)..inner_hi]
            .iter()
            .zip(&mut state.h_packed[j_lo..=inner_hi])
            .zip(&mut state.f_packed[j_lo..=inner_hi])
        {
            let diag = state.prev_h_diag + sub_lut[c_res.as_usize()];
            let h_up = *h_slot;
            state.prev_h_diag = h_up;

            let f_from_m = h_up + gap_open_packed;
            let f_from_f = *f_slot + GAP_EXTEND_PACKED;
            let f_curr = select_ge_packed(f_from_f, f_from_m);
            *f_slot = f_curr;

            let e_from_m = h_left + e_open_packed;
            let e_from_e = e_val + e_ext_packed;
            let e_curr = select_ge_packed(e_from_e, e_from_m);
            e_val = e_curr;

            let best_gap = select_ge_packed(f_curr, e_curr);
            let h_curr = select_ge_packed(diag, best_gap);
            *h_slot = h_curr;
            h_left = h_curr;
        }
    }

    if j_hi == target_len {
        let col = target_len;
        let c_aa = target[col - 1].as_usize();
        let diag = state.prev_h_diag + sub_lut[c_aa];
        let h_up = state.h_packed[col];
        let f_curr = select_ge_packed(state.f_packed[col], h_up);
        state.f_packed[col] = f_curr;

        let e_from_m = h_left + e_open_packed;
        let e_from_e = e_val + e_ext_packed;
        let e_curr = select_ge_packed(e_from_e, e_from_m);

        let best_gap = select_ge_packed(f_curr, e_curr);
        state.h_packed[col] = select_ge_packed(diag, best_gap);
    }
}

/// Evaluates a single Pass-1 row of packed `(score << 32) | (matches << 16) | aligned_cols`
/// affine Gotoh DP cells when per-column `entropy_bins` are active, peeling the terminal column
/// `col = centroid_len` out of the `0..inner_len` main loop.
#[inline]
pub(super) fn step_pass1_row_entropy_weighted(
    centroid: &[Residue],
    bins: &[EntropyBin],
    q: Pass1RowQuery<'_>,
    mut state: Pass1RowState<'_>,
) {
    let centroid_len = centroid.len();
    let inner_len = centroid_len.saturating_sub(1);
    let e_ext_packed = if q.is_last_q { 0 } else { GAP_EXTEND_PACKED };
    let mut e_val = NEG_INF_PACKED;
    let mut h_left = state.h_packed[0];

    let q_is_non_x = q.q_aa != Residue::X.as_usize();
    for (c_idx, ((&c_res, h_slot), f_slot)) in centroid[..inner_len]
        .iter()
        .zip(&mut state.h_packed[1..=inner_len])
        .zip(&mut state.f_packed[1..=inner_len])
        .enumerate()
    {
        let c_bin = bins.get(c_idx).copied();
        let c_aa = c_res.as_usize();
        let (adj_sub, col_gap_open) =
            entropy_adjusted_sub_and_gap(i32::from(q.scores_q[c_aa]), q.q_bias, c_bin);
        let col_gap_open_packed = i64::from(col_gap_open + GAP_EXTEND) << 32;
        let e_open_packed = if q.is_last_q { 0 } else { col_gap_open_packed };
        let sub_and_stats =
            (i64::from(adj_sub) << 32) | (i64::from(q_is_non_x && q.q_aa == c_aa) << 16) | 1;
        let diag = state.prev_h_diag + sub_and_stats;

        let h_up = *h_slot;
        state.prev_h_diag = h_up;

        let f_from_m = h_up + col_gap_open_packed;
        let f_from_f = *f_slot + GAP_EXTEND_PACKED;
        let f_curr = select_ge_packed(f_from_f, f_from_m);
        *f_slot = f_curr;

        let e_from_m = h_left + e_open_packed;
        let e_from_e = e_val + e_ext_packed;
        let e_curr = select_ge_packed(e_from_e, e_from_m);
        e_val = e_curr;

        let best_gap = select_ge_packed(f_curr, e_curr);
        let h_curr = select_ge_packed(diag, best_gap);
        *h_slot = h_curr;
        h_left = h_curr;
    }

    let col = centroid_len;
    let c_idx = col - 1;
    let c_aa = centroid[c_idx].as_usize();
    let (adj_sub, col_gap_open) = entropy_adjusted_sub_and_gap(
        i32::from(q.scores_q[c_aa]),
        q.q_bias,
        bins.get(c_idx).copied(),
    );
    let col_gap_open_packed = i64::from(col_gap_open + GAP_EXTEND) << 32;
    let e_open_last = if q.is_last_q { 0 } else { col_gap_open_packed };
    let sub_and_stats =
        (i64::from(adj_sub) << 32) | (i64::from(q_is_non_x && q.q_aa == c_aa) << 16) | 1;
    let diag = state.prev_h_diag + sub_and_stats;
    let h_up = state.h_packed[col];

    let f_curr = select_ge_packed(state.f_packed[col], h_up);
    state.f_packed[col] = f_curr;

    let e_from_m = h_left + e_open_last;
    let e_from_e = e_val + e_ext_packed;
    let e_curr = select_ge_packed(e_from_e, e_from_m);

    let best_gap = select_ge_packed(f_curr, e_curr);
    state.h_packed[col] = select_ge_packed(diag, best_gap);
}

/// Evaluates a single Pass-2 row of Gotoh DP cells and direction trace bytes when `entropy_bins`
/// is `None`, hoisting `sub_lut` and terminal overhang parameters out of the `0..(centroid.len() - 1)` loop.
#[inline]
pub(super) fn step_trace_row_uniform_gaps(
    centroid: &[Residue],
    q: TraceRowQuery<'_>,
    mut state: TraceRowState<'_>,
) {
    let centroid_len = centroid.len();
    let q_bias_i32 = i32::from(q.q_bias);
    let mut sub_lut = [0i32; Residue::COUNT];
    for (aa_idx, slot) in sub_lut.iter_mut().enumerate() {
        *slot = i32::from(q.scores_q[aa_idx]) + q_bias_i32;
    }
    let f_first = q.q_gap_open + q.q_gap_ext;
    let (e_open, e_ext) = if q.is_last_q {
        (0, 0)
    } else {
        (f_first, q.q_gap_ext)
    };

    let mut e_val = NEG_INF;
    let mut h_left = state.h_row[0];
    let inner_len = centroid_len.saturating_sub(1);
    for (((&c_res, h_slot), f_slot), t_slot) in centroid[..inner_len]
        .iter()
        .zip(&mut state.h_row[1..=inner_len])
        .zip(&mut state.f_row[1..=inner_len])
        .zip(&mut state.row_trace[1..=inner_len])
    {
        let sub_score = sub_lut[c_res.as_usize()];
        let h_up = *h_slot;
        let f_from_m = h_up + f_first;
        let f_from_f = *f_slot + q.q_gap_ext;
        let ext_f = f_from_f >= f_from_m;
        let f_curr = select_max_i32(f_from_f, f_from_m);
        *f_slot = f_curr;

        let e_from_m = h_left + e_open;
        let e_from_e = e_val + e_ext;
        let ext_e = e_from_e >= e_from_m;
        let e_curr = select_max_i32(e_from_e, e_from_m);
        e_val = e_curr;

        let diag = state.prev_h_diag + sub_score;
        state.prev_h_diag = h_up;

        let best_gap = select_max_i32(f_curr, e_curr);
        let h_curr = select_max_i32(diag, best_gap);
        *h_slot = h_curr;
        h_left = h_curr;

        *t_slot = pack_trace_byte(diag, best_gap, f_curr, e_curr, ext_e, ext_f);
    }

    let col = centroid_len;
    let sub_score = sub_lut[centroid[col - 1].as_usize()];
    let h_up = state.h_row[col];
    let f_from_m = h_up;
    let f_from_f = state.f_row[col];
    let ext_f = f_from_f >= f_from_m;
    let f_curr = select_max_i32(f_from_f, f_from_m);
    state.f_row[col] = f_curr;

    let e_from_m = h_left + e_open;
    let e_from_e = e_val + e_ext;
    let ext_e = e_from_e >= e_from_m;
    let e_curr = select_max_i32(e_from_e, e_from_m);

    let diag = state.prev_h_diag + sub_score;
    let best_gap = select_max_i32(f_curr, e_curr);
    state.h_row[col] = select_max_i32(diag, best_gap);

    state.row_trace[col] = pack_trace_byte(diag, best_gap, f_curr, e_curr, ext_e, ext_f);
}

/// Evaluates a single Pass-2 row of Gotoh DP cells and direction trace bytes when per-column
/// `entropy_bins` are active, peeling the terminal column `col = centroid_len` out of the
/// `0..inner_len` main loop.
#[inline]
pub(super) fn step_trace_row_entropy_weighted(
    centroid: &[Residue],
    bins: &[EntropyBin],
    q: TraceRowQuery<'_>,
    mut state: TraceRowState<'_>,
) {
    let centroid_len = centroid.len();
    let inner_len = centroid_len.saturating_sub(1);
    let q_gap_delta = q.q_gap_open - GAP_OPEN;
    let e_ext = if q.is_last_q { 0 } else { q.q_gap_ext };
    let mut e_val = NEG_INF;
    let mut h_left = state.h_row[0];

    for (c_idx, (((&c_res, h_slot), f_slot), t_slot)) in centroid[..inner_len]
        .iter()
        .zip(&mut state.h_row[1..=inner_len])
        .zip(&mut state.f_row[1..=inner_len])
        .zip(&mut state.row_trace[1..=inner_len])
        .enumerate()
    {
        let c_bin = bins.get(c_idx).copied();
        let c_aa = c_res.as_usize();
        let (sub_score, base_col_gap_open) =
            entropy_adjusted_sub_and_gap(i32::from(q.scores_q[c_aa]), q.q_bias, c_bin);
        let col_gap_open = base_col_gap_open + q_gap_delta + q.q_gap_ext;
        let e_open = if q.is_last_q { 0 } else { col_gap_open };

        let h_up = *h_slot;
        let f_from_m = h_up + col_gap_open;
        let f_from_f = *f_slot + q.q_gap_ext;
        let ext_f = f_from_f >= f_from_m;
        let f_curr = select_max_i32(f_from_f, f_from_m);
        *f_slot = f_curr;

        let e_from_m = h_left + e_open;
        let e_from_e = e_val + e_ext;
        let ext_e = e_from_e >= e_from_m;
        let e_curr = select_max_i32(e_from_e, e_from_m);
        e_val = e_curr;

        let diag = state.prev_h_diag + sub_score;
        state.prev_h_diag = h_up;

        let best_gap = select_max_i32(f_curr, e_curr);
        let h_curr = select_max_i32(diag, best_gap);
        *h_slot = h_curr;
        h_left = h_curr;

        *t_slot = pack_trace_byte(diag, best_gap, f_curr, e_curr, ext_e, ext_f);
    }

    let col = centroid_len;
    let c_idx = col - 1;
    let c_aa = centroid[c_idx].as_usize();
    let (sub_score, base_col_gap_open) = entropy_adjusted_sub_and_gap(
        i32::from(q.scores_q[c_aa]),
        q.q_bias,
        bins.get(c_idx).copied(),
    );
    let col_gap_open = base_col_gap_open + q_gap_delta;
    let (e_open, e_ext_last) = last_col_e_gap_params(col_gap_open, q.q_gap_ext, q.is_last_q);

    let h_up = state.h_row[col];
    let f_from_m = h_up;
    let f_from_f = state.f_row[col];
    let ext_f = f_from_f >= f_from_m;
    let f_curr = select_max_i32(f_from_f, f_from_m);
    state.f_row[col] = f_curr;

    let e_from_m = h_left + e_open;
    let e_from_e = e_val + e_ext_last;
    let ext_e = e_from_e >= e_from_m;
    let e_curr = select_max_i32(e_from_e, e_from_m);

    let diag = state.prev_h_diag + sub_score;
    let best_gap = select_max_i32(f_curr, e_curr);
    state.h_row[col] = select_max_i32(diag, best_gap);

    state.row_trace[col] = pack_trace_byte(diag, best_gap, f_curr, e_curr, ext_e, ext_f);
}

#[inline]
pub(super) fn empty_centroid_alignment(
    query: &[Residue],
    centroid: &[Residue],
) -> CentroidAlignment {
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
        alignment: None,
        query_to_centroid: delta,
    }
}

#[inline]
pub(super) const fn entropy_adjusted_sub_and_gap(
    base_sub: i32,
    bias_delta: i8,
    bin: Option<EntropyBin>,
) -> (i32, i32) {
    let biased = base_sub + (bias_delta as i32);
    match bin {
        Some(EntropyBin::Conserved) => (biased * 2, GAP_OPEN - 3),
        Some(EntropyBin::Low) => (biased + (biased / 2), GAP_OPEN),
        Some(EntropyBin::High) => (biased, GAP_OPEN + 3),
        Some(EntropyBin::Medium) | None => (biased, GAP_OPEN),
    }
}

/// Packed direction trace bitflags per DP matrix cell `(q_idx, c_idx)`.
///
/// - Bits `0..2` (`TRACE_PREDECESSOR_MASK = 0b0011`): `H` predecessor state (`0 = MatchOrSub`, `1 = DeleteFromQuery`, `2 = InsertInCentroid`).
/// - Bit `2` (`TRACE_EXTEND_E = 0b0100`): `E` came from extending `E` (`1`) vs opening from `H` (`0`).
/// - Bit `3` (`TRACE_EXTEND_F = 0b1000`): `F` came from extending `F` (`1`) vs opening from `H` (`0`).
pub(super) const TRACE_PRED_MATCH_OR_SUB: u8 = 0;
pub(super) const TRACE_PRED_DELETE_FROM_QUERY: u8 = 1;
pub(super) const TRACE_PRED_INSERT_IN_CENTROID: u8 = 2;
pub(super) const TRACE_PRED_STOP: u8 = 3;
pub(super) const TRACE_PREDECESSOR_MASK: u8 = 0b0011;
pub(super) const TRACE_EXTEND_E: u8 = 1 << 2;
pub(super) const TRACE_EXTEND_F: u8 = 1 << 3;

/// Affine Gotoh DP traceback state.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum DpTraceState {
    MatchOrSub = 0,
    DeleteFromQuery = 1,
    InsertInCentroid = 2,
}

#[inline]
pub(super) const fn last_col_e_gap_params(
    col_gap_open: i32,
    col_gap_ext: i32,
    is_last_q: bool,
) -> (i32, i32) {
    if is_last_q {
        (0, 0)
    } else {
        (col_gap_open + col_gap_ext, col_gap_ext)
    }
}

#[inline]
pub(super) fn init_score_only_first_row(h_row: &mut [i32], centroid_len: usize) {
    h_row[..centroid_len].fill(0);
    h_row[centroid_len] = NEG_INF;
}

#[inline]
pub(super) fn init_score_only_first_row_i16(h_row: &mut [i16], centroid_len: usize) {
    h_row[..centroid_len].fill(0);
    h_row[centroid_len] = NEG_INF_I16;
}

#[inline]
pub(super) fn init_pass1_first_row(h_packed: &mut [i64], centroid_len: usize) {
    h_packed[..centroid_len].fill(0);
    h_packed[centroid_len] = NEG_INF_PACKED;
}

#[inline]
pub(super) fn init_trace_first_row(h_row: &mut [i32], trace: &mut [u8], centroid_len: usize) {
    h_row[..centroid_len].fill(0);
    h_row[centroid_len] = NEG_INF;
    trace[0] = 0;
    if centroid_len >= 1 {
        trace[1] = TRACE_PRED_INSERT_IN_CENTROID;
        if centroid_len >= 2 {
            trace[2..=centroid_len].fill(TRACE_PRED_INSERT_IN_CENTROID | TRACE_EXTEND_E);
        }
    }
}

#[inline]
pub(super) fn traceback_affine_dp(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::stats::{CompositionBiasMode, ScoringMode};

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
            PssmAlignmentOptions {
                min_pct_id: 20,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: None,
            },
            &mut scratch,
        )
        .expect("PSSM alignment should succeed");
        assert!(aln2.score > 0);
        assert!(aln2.pct_id >= 90);
        assert_eq!(aln2.cov_query, 100);
    }

    #[test]
    fn symmetric_free_target_overhang_preserves_multidomain_target_score_and_pass1_parity() {
        let query: Vec<Residue> = "MNIFEMLRIDEGLRLKIYKDTEGY"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let multi_domain_target: Vec<Residue> = "GGGGGGGGGGGGMNIFEMLRIDEGLRLKIYKDTEGYSSSSSSSSSSSS"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();

        let exact_self = align_query_to_centroid(&query, &query);
        let embedded = align_query_to_centroid(&query, &multi_domain_target);
        assert_eq!(
            embedded.score, exact_self.score,
            "N/C-terminal target overhangs on a longer target centroid must incur zero gap penalty"
        );
        assert_eq!(embedded.cov_query, 100);
        assert_eq!(embedded.pct_id_aligned, 100);

        let mut scratch = AlignerScratch::new();
        let thresholded = align_query_to_centroid_with_options(
            &query,
            &multi_domain_target,
            95,
            CompositionBiasMode::Disabled,
            ScoringMode::StandardBlosum62,
            None,
            &mut scratch,
        )
        .expect("Pass-1 packed SWAR stats must agree with Pass-2 trace under FreeTargetOverhang");
        assert_eq!(thresholded.score, exact_self.score);
        assert_eq!(thresholded.pct_id, 100);

        let pssm = QueryPssmProfile::from_pass1_centroids(
            &query,
            &[(&query, &exact_self.query_to_centroid, 100)],
        );
        let pssm_aln = align_pssm_to_centroid_with_options(
            &query,
            &pssm,
            &multi_domain_target,
            PssmAlignmentOptions {
                min_pct_id: 95,
                comp_bias: CompositionBiasMode::Disabled,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: None,
            },
            &mut scratch,
        )
        .expect("PSSM Pass-1 and Pass-2 must agree under FreeTargetOverhang");
        assert!(pssm_aln.score > 0);
        assert_eq!(pssm_aln.cov_query, 100);
    }

    #[test]
    fn score_floor_gate_matches_seq_and_pssm_aligners() {
        let query: Vec<Residue> = "MKWVTFISLLFLFSSAYSRGVFRR"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let target: Vec<Residue> = "MKWVTFIALLFLFSSAYSRGVFRR"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let ent_bins = vec![EntropyBin::Conserved; target.len()];
        let mut comp_bias = Vec::new();
        crate::search::compute_local_composition_bias(&query, &mut comp_bias);

        let mut scratch = AlignerScratch::new();
        let ref_seq_aln = align_query_to_centroid_with_options(
            &query,
            &target,
            50,
            CompositionBiasMode::LocalSlidingWindow20,
            ScoringMode::EntropyWeightedCore,
            Some(&ent_bins),
            &mut scratch,
        )
        .expect("reference seq alignment");

        let gated_seq_ok = align_query_to_centroid_with_seq_options(
            &query,
            &target,
            SeqAlignmentOptions {
                min_pct_id: 50,
                min_score: ref_seq_aln.score,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::EntropyWeightedCore,
                centroid_entropy_bins: Some(&ent_bins),
                precomputed_comp_bias: Some(&comp_bias),
            },
            &mut scratch,
        )
        .expect("exact score floor should pass");
        assert_eq!(gated_seq_ok, ref_seq_aln);

        let gated_seq_reject = align_query_to_centroid_with_seq_options(
            &query,
            &target,
            SeqAlignmentOptions {
                min_pct_id: 50,
                min_score: ref_seq_aln.score + 1,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::EntropyWeightedCore,
                centroid_entropy_bins: Some(&ent_bins),
                precomputed_comp_bias: Some(&comp_bias),
            },
            &mut scratch,
        );
        assert!(
            gated_seq_reject.is_none(),
            "score < min_score must reject in Pass 1"
        );

        let pssm = QueryPssmProfile::from_pass1_centroids(
            &query,
            &[(&target, &ref_seq_aln.query_to_centroid, ref_seq_aln.pct_id)],
        );
        let pssm_opts = PssmAlignmentOptions {
            min_pct_id: 50,
            comp_bias: CompositionBiasMode::LocalSlidingWindow20,
            scoring_mode: ScoringMode::EntropyWeightedCore,
            centroid_entropy_bins: Some(&ent_bins),
        };
        let ref_pssm_aln =
            align_pssm_to_centroid_with_options(&query, &pssm, &target, pssm_opts, &mut scratch)
                .expect("reference pssm alignment");
        let gated_pssm_ok = align_pssm_to_centroid_with_score_floor(
            &query,
            &pssm,
            &target,
            pssm_opts,
            ref_pssm_aln.score,
            Some(&comp_bias),
            &mut scratch,
        )
        .expect("pssm at exact score floor should pass");
        assert_eq!(gated_pssm_ok, ref_pssm_aln);
        assert!(
            align_pssm_to_centroid_with_score_floor(
                &query,
                &pssm,
                &target,
                pssm_opts,
                ref_pssm_aln.score + 1,
                Some(&comp_bias),
                &mut scratch,
            )
            .is_none()
        );
    }

    #[test]
    fn joint_3di_free_target_overhang_preserves_embedded_score() {
        let query: Vec<Residue> = "MKWVTFISLLFLFSSAYSRGVFRR"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let q3: Vec<State3Di> = (0..query.len())
            .map(|i| State3Di::from_u8(u8::try_from(i % 20).expect("fits")).expect("valid 3Di"))
            .collect();
        let mut long_ta = vec![Residue::G; 10];
        long_ta.extend_from_slice(&query);
        long_ta.extend(core::iter::repeat_n(Residue::S, 10));
        let mut long_t3 = vec![State3Di::from_u8(3).expect("valid 3Di"); 10];
        long_t3.extend_from_slice(&q3);
        long_t3.extend(core::iter::repeat_n(
            State3Di::from_u8(17).expect("valid 3Di"),
            10,
        ));

        let mut scratch = AlignerScratch::new();
        let self_3di =
            align_joint_1d_3di_into_scratch(&query, &q3, &query, &q3, 1, 2, &mut scratch);
        let embedded_3di =
            align_joint_1d_3di_into_scratch(&query, &q3, &long_ta, &long_t3, 1, 2, &mut scratch);
        assert_eq!(
            embedded_3di.score, self_3di.score,
            "Joint 1D+3Di FreeTargetOverhang must not penalize unaligned target N/C overhangs"
        );
        assert_eq!(embedded_3di.cov_query, 100);
    }

    #[test]
    fn align_pct_id_pass1_matches_full_dp_and_handles_indels_banded_and_u16_guard() {
        let query: Vec<Residue> =
            "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS"
                .bytes()
                .filter_map(Residue::from_ascii)
                .collect();
        // Indel-shifted ortholog: 3-aa N-terminal insertion + 2 internal substitutions
        let mut indel_orth = vec![Residue::M, Residue::G, Residue::S];
        indel_orth.extend_from_slice(&query);
        indel_orth[15] = Residue::A;
        indel_orth[42] = Residue::E;

        let mut scratch = AlignerScratch::new();
        let full_aln = align_query_to_centroid(&query, &indel_orth);
        let pass1 = align_pct_id_pass1(&query, &indel_orth, &mut scratch).expect("pass1 pct_id");
        assert_eq!(pass1, full_aln.pct_id);
        assert!(
            pass1 >= 95,
            "Indel-shifted ortholog must retain >= 95% aligned identity, got {pass1}%"
        );
        assert_eq!(align_pct_id_pass1(&[], &query, &mut scratch), None);

        // Banded > 2048 aa path with internal 6-aa insertion + ~4% substitutions
        let alphabet = [
            Residue::A,
            Residue::C,
            Residue::D,
            Residue::E,
            Residue::F,
            Residue::G,
            Residue::H,
            Residue::I,
            Residue::K,
            Residue::L,
            Residue::M,
            Residue::N,
            Residue::P,
            Residue::Q,
            Residue::R,
            Residue::S,
            Residue::T,
            Residue::V,
            Residue::W,
            Residue::Y,
        ];
        let mut state: u64 = 0x517C_C1B7_2722_0A95;
        let mut giant_q = Vec::with_capacity(2400);
        for _ in 0..2400 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let idx = usize::try_from((state >> 32) % 20).expect("mod 20");
            giant_q.push(alphabet[idx]);
        }
        let mut giant_t = Vec::with_capacity(2406);
        giant_t.extend_from_slice(&giant_q[..1200]);
        giant_t.extend_from_slice(&[Residue::G; 6]);
        giant_t.extend_from_slice(&giant_q[1200..]);
        for i in (0..giant_t.len()).step_by(25) {
            giant_t[i] = alphabet[(giant_t[i].as_usize() + 1) % 20];
        }
        let giant_pct = align_pct_id_pass1(&giant_q, &giant_t, &mut scratch).expect("banded pct");
        assert!(
            (94..=97).contains(&giant_pct),
            "Expected ~96% banded identity across 6-aa insertion, got {giant_pct}%"
        );

        // Boundary guard: min(q_len, target_len) > u16::MAX must return None without overflow
        let over_u16 = vec![Residue::A; usize::from(u16::MAX) + 1];
        assert_eq!(align_pct_id_pass1(&over_u16, &over_u16, &mut scratch), None);
    }
}
