//! Single-Pass A3M Overhang Clipping, Indel Profiling, and BLOSUM62 QSC Metrics
//! (`pvault_core::search::a3m_metrics`).
//!
//! Provides the canonical, zero-allocation primitives shared downward by `pvault-query::reader`,
//! `pvault-query::colabfold`, and `pvault-query::service::colabfold`:
//! - [`QscHalfBitsPerColX10`]: `2 B` fixed-point BLOSUM62 query score per aligned column (`0.1`
//!   half-bits/col = `0.05` bits/col; zero `f32`/`NaN` hazards).
//! - [`ProjectedA3mMetrics`] & [`compute_projected_a3m_metrics`]: single-pass coverage, identity,
//!   domain coverage, aligned query span, and exact local core-span BLOSUM62 ungapped + Gotoh
//!   (`-11/-1`) scores (`INV-A3M-METRICS-SINGLEPASS-1`).
//! - [`clip_a3m_terminal_target_overhangs_in_place`] & [`ProjectedIndelProfile`]: terminal
//!   overhang stripping (`INV-A3M-SPAN-BIJECTION-1`) and internal indel profiling
//!   (`INV-COLABFOLD-EXPANDALN-1`).

use crate::blosum::BLOSUM62_SCORES;
use crate::types::{ConstructSpan1, EmittedRowSpan, Residue};

/// Standard NCBI BLAST / Altschul et al. (1997) BLOSUM62 affine gap-open penalty (half-bits).
pub const A3M_GOTOH_GAP_OPEN: i32 = -11;

/// Standard NCBI BLAST / Altschul et al. (1997) BLOSUM62 affine gap-extension penalty (half-bits).
pub const A3M_GOTOH_GAP_EXT: i32 = -1;

/// Canonical `MMseqs2` `MsaFilter.cpp` (`Steinegger & Söding 2017`) match-column gap-open penalty
/// (`PLTY_GAPOPEN = 6.0f` half-bits charged on the first deleted query column in a run).
pub const MMSEQS_QSC_GAP_OPEN: i32 = -6;

/// Canonical `MMseqs2` `MsaFilter.cpp` (`Steinegger & Söding 2017`) match-column gap-extension
/// penalty (`PLTY_GAPEXTD = 1.0f` half-bit charged on each subsequent deleted column in a run).
pub const MMSEQS_QSC_GAP_EXT: i32 = -1;

/// Canonical `soedinglab/MMseqs2` `SubstitutionMatrix("blosum62.out", bitFactor = 2.0f, scoreBias = -0.2f)`
/// integer half-bit matrix used by `filterresult` / `MsaFilter.cpp` (`result2profile.cpp:126`,
/// `BaseMatrix.cpp:151`; `round(entry - 0.2)` over canonical 20-AA `Residue` order `A..Y`).
///
/// Always indexed strictly after `q_res.as_u8() < 20 && t_res.as_u8() < 20`.
pub const MMSEQS_BLOSUM62_BIAS_M02: [[i8; 20]; 20] = [
    // A   C   D   E   F   G   H   I   K   L   M   N   P   Q   R   S   T   V   W   Y
    [
        4, -1, -2, -1, -2, 0, -2, -2, -1, -2, -1, -2, -1, -1, -2, 1, 0, 0, -3, -2,
    ], // A
    [
        -1, 8, -4, -4, -3, -3, -3, -1, -3, -1, -2, -3, -3, -3, -4, -1, -1, -1, -3, -3,
    ], // C
    [
        -2, -4, 6, 1, -4, -2, -1, -3, -1, -4, -3, 1, -2, -1, -2, 0, -1, -3, -4, -3,
    ], // D
    [
        -1, -4, 1, 5, -3, -2, 0, -3, 1, -3, -2, 0, -1, 2, 0, 0, -1, -3, -3, -2,
    ], // E
    [
        -2, -3, -4, -3, 6, -3, -1, 0, -3, 0, 0, -3, -4, -3, -3, -3, -2, -1, 1, 3,
    ], // F
    [
        0, -3, -2, -2, -3, 5, -2, -4, -2, -4, -3, -1, -2, -2, -3, 0, -2, -3, -3, -3,
    ], // G
    [
        -2, -3, -1, 0, -1, -2, 7, -3, -1, -3, -2, 0, -2, 0, 0, -1, -2, -3, -3, 1,
    ], // H
    [
        -2, -1, -3, -3, 0, -4, -3, 4, -3, 1, 1, -3, -3, -3, -3, -3, -1, 2, -3, -2,
    ], // I
    [
        -1, -3, -1, 1, -3, -2, -1, -3, 4, -3, -2, 0, -1, 1, 2, 0, -1, -2, -3, -2,
    ], // K
    [
        -2, -1, -4, -3, 0, -4, -3, 1, -3, 4, 2, -4, -3, -2, -2, -3, -1, 1, -2, -1,
    ], // L
    [
        -1, -2, -3, -2, 0, -3, -2, 1, -2, 2, 5, -2, -3, -1, -2, -2, -1, 0, -2, -1,
    ], // M
    [
        -2, -3, 1, 0, -3, -1, 0, -3, 0, -4, -2, 5, -2, 0, -1, 0, 0, -3, -4, -2,
    ], // N
    [
        -1, -3, -2, -1, -4, -2, -2, -3, -1, -3, -3, -2, 7, -1, -2, -1, -1, -3, -4, -3,
    ], // P
    [
        -1, -3, -1, 2, -3, -2, 0, -3, 1, -2, -1, 0, -1, 5, 1, 0, -1, -2, -2, -2,
    ], // Q
    [
        -2, -4, -2, 0, -3, -3, 0, -3, 2, -2, -2, -1, -2, 1, 5, -1, -1, -3, -3, -2,
    ], // R
    [
        1, -1, 0, 0, -3, 0, -1, -3, 0, -3, -2, 0, -1, 0, -1, 4, 1, -2, -3, -2,
    ], // S
    [
        0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1, 0, -1, -1, -1, 1, 4, 0, -3, -2,
    ], // T
    [
        0, -1, -3, -3, -1, -3, -3, 2, -2, 1, 0, -3, -3, -2, -3, -2, 0, 4, -3, -1,
    ], // V
    [
        -3, -3, -4, -3, 1, -3, -3, -3, -3, -2, -2, -4, -4, -2, -3, -3, -3, -3, 10, 2,
    ], // W
    [
        -2, -3, -3, -2, 3, -3, 1, -2, -2, -1, -1, -2, -3, -2, -2, -2, -2, -1, 2, 6,
    ], // Y
];

/// Fixed-point per-column BLOSUM62 query alignment score in tenths of raw BLOSUM62 half-bit
/// matrix units per aligned non-gap column (`1` unit = `0.1` half-bits/col = `0.05` nominal
/// bits/col; exact ungapped scale `lambda_u / ln(2) ~= 0.4582` bits per matrix unit; `2 B`,
/// `Copy`, exact `Ord`, zero `f32`/`NaN` ordering hazards).
///
/// Matches canonical `soedinglab/MMseqs2` `filterresult --qid 0 --qsc 0.8 --filter-min-enable 100`
/// (`Steinegger & Söding 2017`; `Mirdita et al. 2022` `colabfold/mmseqs/search.py`): `MMseqs2`
/// instantiates `SubstitutionMatrix("blosum62.out", bitFactor = 2.0f, scoreBias = -0.2f)` in
/// half-bits and evaluates `MsaFilter.cpp` (`PLTY_GAPOPEN = 6`, `PLTY_GAPEXTD = 1`) against
/// [`Self::MMSEQS_QSC_DEFAULT`] (`8` = `0.8` half-bits/col).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QscHalfBitsPerColX10(i16);

const _: () = assert!(core::mem::size_of::<QscHalfBitsPerColX10>() == 2);

impl QscHalfBitsPerColX10 {
    /// Zero score (`0.0` half-bits/col = `0.0` bits/col).
    pub const ZERO: Self = Self(0);

    /// Sentinel minimum value (`i16::MIN`), emitted for empty / all-gap rows (`non_gap_cols == 0`).
    pub const MIN: Self = Self(i16::MIN);

    /// Canonical `MMseqs2` / `ColabFold` `filterresult --qsc 0.8` floor (`0.8` half-bits/col
    /// evaluated on [`MMSEQS_BLOSUM62_BIAS_M02`] with [`MMSEQS_QSC_GAP_OPEN`] = `-6` and
    /// [`MMSEQS_QSC_GAP_EXT`] = `-1`).
    pub const MMSEQS_QSC_DEFAULT: Self = Self(8);

    /// Companion Gotoh (`-11/-1`) gapped quality floor (`0.4` raw BLOSUM62 half-bits/col = `0.20`
    /// nominal bits/col) guarding unpaired `uniref.a3m` rows against high-insertion transitive
    /// projection drift that bypasses deletion-only `MMseqs2` `MsaFilter.cpp` (`INV-CF-MEMBER-QSC-GATE-1`).
    pub const MMSEQS_GAPPED_FLOOR: Self = Self(4);

    /// Constructs directly from raw tenths of BLOSUM62 half-bits per column.
    #[inline]
    #[must_use]
    pub const fn from_half_bits_x10(half_bits_x10: i16) -> Self {
        Self(half_bits_x10)
    }

    /// Computes exact integer-floored (toward $-\infty$) tenths of half-bits per column from a
    /// raw BLOSUM62 half-bit score and aligned non-gap column count, clamping saturatingly to
    /// `i16::MIN..=i16::MAX`. Returns [`Self::MIN`] when `non_gap_cols == 0`.
    ///
    /// Exact floor guarantees threshold equivalence: `from_score_and_cols(raw, cols) >= Self(t)`
    /// holds iff `raw * 10 >= t * cols` with zero rounding-up leakage across quality boundaries.
    #[inline]
    #[must_use]
    pub const fn from_score_and_cols(raw_half_bits: i32, non_gap_cols: usize) -> Self {
        if non_gap_cols == 0 {
            return Self::MIN;
        }
        let cols_u64 = non_gap_cols as u64;
        let max_i64 = i64::MAX.cast_unsigned();
        let cols = if cols_u64 > max_i64 {
            i64::MAX
        } else {
            cols_u64.cast_signed()
        };
        let num = (raw_half_bits as i64).saturating_mul(10);
        let floored = num.div_euclid(cols);
        let min_i16 = i16::MIN as i64;
        let max_i16 = i16::MAX as i64;
        if floored <= min_i16 {
            Self(i16::MIN)
        } else if floored >= max_i16 {
            Self(i16::MAX)
        } else {
            // Bounded strictly inside `[i16::MIN, i16::MAX]` by the guard above.
            #[expect(
                clippy::cast_possible_truncation,
                reason = "clamped strictly within i16::MIN..=i16::MAX"
            )]
            Self(floored as i16)
        }
    }

    /// Raw fixed-point value in tenths of BLOSUM62 half-bits per column.
    #[inline]
    #[must_use]
    pub const fn raw_half_bits_x10(self) -> i16 {
        self.0
    }

    /// Score in standard BLOSUM62 half-bits per aligned non-gap column (`raw * 0.1`).
    #[inline]
    #[must_use]
    pub fn as_half_bits_per_col(self) -> f32 {
        f32::from(self.0) * 0.1
    }

    /// Score in full bits per aligned non-gap column (`raw * 0.05`).
    #[inline]
    #[must_use]
    pub fn as_bits_per_col(self) -> f32 {
        f32::from(self.0) * 0.05
    }
}

/// Compact, zero-allocation metrics computed in a single linear pass over a projected `.a3m` row.
///
/// Uppercase `b'X'` (IUPAC-IUBMB 1984 undetermined/scaffold-gap residue) advances `q_col` and
/// increments `x_cols`, but is excluded from `non_gap_cols`, `qcov`, `domain_cov`, `qid`,
/// `aligned_query_span`, and BLOSUM62/Gotoh `qsc` scoring (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ProjectedA3mMetrics {
    pub qcov: u8,
    pub qid: u8,
    pub domain_cov: u8,
    pub non_gap_cols: u16,
    pub non_gap_canonical_cols: u16,
    pub exact_canonical_matches: u16,
    pub x_cols: u16,
    pub aligned_query_span: Option<ConstructSpan1>,
    pub raw_ungapped_half_bits: i32,
    pub raw_gapped_half_bits: i32,
    pub raw_mmseqs_qsc_half_bits: i32,
    pub qsc_ungapped: QscHalfBitsPerColX10,
    pub qsc_gapped: QscHalfBitsPerColX10,
    pub qsc_mmseqs: QscHalfBitsPerColX10,
}

impl Default for ProjectedA3mMetrics {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl ProjectedA3mMetrics {
    /// Sentinel metrics for an empty query or all-gap row.
    pub const EMPTY: Self = Self {
        qcov: 0,
        qid: 0,
        domain_cov: 0,
        non_gap_cols: 0,
        non_gap_canonical_cols: 0,
        exact_canonical_matches: 0,
        x_cols: 0,
        aligned_query_span: None,
        raw_ungapped_half_bits: 0,
        raw_gapped_half_bits: 0,
        raw_mmseqs_qsc_half_bits: 0,
        qsc_ungapped: QscHalfBitsPerColX10::MIN,
        qsc_gapped: QscHalfBitsPerColX10::MIN,
        qsc_mmseqs: QscHalfBitsPerColX10::MIN,
    };
}

/// Computes all coverage, canonical identity, domain coverage, aligned span, and exact local
/// core-span BLOSUM62 ungapped + Gotoh (`-11/-1`) `qsc` metrics for `a3m_ascii` in a single linear
/// pass (`O(|a3m|)` time, `O(1)` stack space, zero heap allocation).
///
/// Canonical A3M byte semantics (`INV-MSA-IUPAC-X-UNOBSERVED-1`):
/// - `b'a'..=b'z'`: insertion run of length `k`; does not advance `q_col`; incurs `-(11 + k)` iff
///   strictly inside `(first_q, last_q]` (breaks any active deletion run).
/// - `b'-' | b'.'`: match-column deletion gap advancing `q_col` by `1`; incurs `-11` on open plus
///   `-1` per deleted column iff strictly inside `(first_q, last_q)`.
/// - `b'X'`: IUPAC-IUBMB (1984) unobserved/unknown scaffold-gap residue; advances `q_col` by `1`
///   and increments `x_cols` without contributing to `non_gap_cols`, `qcov`, `domain_cov`, `qid`,
///   `aligned_query_span`, substitution score, or Gotoh gap transitions.
/// - `b'A'..=b'Z'` excluding `b'X'`: advances `q_col` by `1`, increments `non_gap_cols`, scores
///   via `BLOSUM62_SCORES`, and increments `exact_canonical_matches` iff `t_res == q_res && t_res < 20`.
/// - Other bytes (whitespace/control): ignored without advancing `q_col`.
#[must_use]
pub fn compute_projected_a3m_metrics(
    query_residues: &[Residue],
    a3m_ascii: &[u8],
    domain_span: Option<ConstructSpan1>,
) -> ProjectedA3mMetrics {
    scan_projected_a3m_metrics_inner(
        query_residues.len(),
        |col| query_residues[col],
        a3m_ascii,
        domain_span,
    )
}

/// Convenience entry point computing [`ProjectedA3mMetrics`] directly against an ASCII query slice.
#[must_use]
pub fn compute_projected_a3m_metrics_ascii(
    query_ascii: &[u8],
    a3m_ascii: &[u8],
    domain_span: Option<ConstructSpan1>,
) -> ProjectedA3mMetrics {
    scan_projected_a3m_metrics_inner(
        query_ascii.len(),
        |col| Residue::from_ascii(query_ascii[col].to_ascii_uppercase()).unwrap_or(Residue::X),
        a3m_ascii,
        domain_span,
    )
}

#[derive(Copy, Clone)]
struct A3mScanAccum {
    non_gap: usize,
    non_gap_canonical: usize,
    exact_canonical: usize,
    dom_non_gap: usize,
    x_cols: usize,
    first_q: usize,
    last_q: usize,
    raw_ungapped: i32,
    raw_gapped: i32,
    raw_mmseqs_qsc: i32,
}

fn finalize_projected_a3m_metrics(
    q_len: usize,
    dom_bounds: Option<(usize, usize)>,
    acc: A3mScanAccum,
) -> ProjectedA3mMetrics {
    let qcov = u8::try_from(((acc.non_gap * 100) / q_len).min(100)).unwrap_or(100);
    let qid = (acc.exact_canonical * 100)
        .checked_div(acc.non_gap)
        .map_or(0, |pct| u8::try_from(pct.min(100)).unwrap_or(100));
    let domain_cov = dom_bounds.map_or(0, |(ds0, de0)| {
        u8::try_from(((acc.dom_non_gap * 100) / (de0 - ds0)).min(100)).unwrap_or(100)
    });
    let aligned_query_span = u16::try_from(acc.first_q + 1)
        .ok()
        .zip(u16::try_from(acc.last_q + 1).ok())
        .and_then(|(s1, e1)| ConstructSpan1::from_raw_1based(s1, e1));

    ProjectedA3mMetrics {
        qcov,
        qid,
        domain_cov,
        non_gap_cols: u16::try_from(acc.non_gap).unwrap_or(u16::MAX),
        non_gap_canonical_cols: u16::try_from(acc.non_gap_canonical).unwrap_or(u16::MAX),
        exact_canonical_matches: u16::try_from(acc.exact_canonical).unwrap_or(u16::MAX),
        x_cols: u16::try_from(acc.x_cols).unwrap_or(u16::MAX),
        aligned_query_span,
        raw_ungapped_half_bits: acc.raw_ungapped,
        raw_gapped_half_bits: acc.raw_gapped,
        raw_mmseqs_qsc_half_bits: acc.raw_mmseqs_qsc,
        qsc_ungapped: QscHalfBitsPerColX10::from_score_and_cols(acc.raw_ungapped, acc.non_gap),
        qsc_gapped: QscHalfBitsPerColX10::from_score_and_cols(acc.raw_gapped, acc.non_gap),
        qsc_mmseqs: QscHalfBitsPerColX10::from_score_and_cols(
            acc.raw_mmseqs_qsc,
            acc.non_gap_canonical,
        ),
    }
}

struct A3mScanState {
    q_col: usize,
    non_gap: usize,
    non_gap_canonical: usize,
    exact_canonical: usize,
    dom_non_gap: usize,
    x_cols: usize,
    first_q: Option<usize>,
    last_q: usize,
    raw_ungapped: i32,
    raw_gapped: i32,
    raw_mmseqs_qsc: i32,
    pending_gap: i32,
    pending_mmseqs_del: i32,
    in_del: bool,
    in_mmseqs_del: bool,
}

impl A3mScanState {
    const fn new() -> Self {
        Self {
            q_col: 0,
            non_gap: 0,
            non_gap_canonical: 0,
            exact_canonical: 0,
            dom_non_gap: 0,
            x_cols: 0,
            first_q: None,
            last_q: 0,
            raw_ungapped: 0,
            raw_gapped: 0,
            raw_mmseqs_qsc: 0,
            pending_gap: 0,
            pending_mmseqs_del: 0,
            in_del: false,
            in_mmseqs_del: false,
        }
    }

    #[inline]
    fn record_observed_match(
        &mut self,
        q_res: Residue,
        t_res: Residue,
        dom_bounds: Option<(usize, usize)>,
    ) {
        if self.first_q.is_some() {
            self.raw_gapped = self.raw_gapped.saturating_add(self.pending_gap);
            self.pending_gap = 0;
        } else {
            self.first_q = Some(self.q_col);
        }
        self.in_del = false;
        self.last_q = self.q_col;
        let sc = i32::from(BLOSUM62_SCORES[q_res.as_usize()][t_res.as_usize()]);
        self.raw_ungapped = self.raw_ungapped.saturating_add(sc);
        self.raw_gapped = self.raw_gapped.saturating_add(sc);
        self.non_gap += 1;
        if t_res.as_u8() < 20 {
            if self.non_gap_canonical > 0 {
                self.raw_mmseqs_qsc = self.raw_mmseqs_qsc.saturating_add(self.pending_mmseqs_del);
                self.pending_mmseqs_del = 0;
            }
            self.in_mmseqs_del = false;
            self.non_gap_canonical += 1;
            if q_res.as_u8() < 20 {
                let mm_sc = i32::from(MMSEQS_BLOSUM62_BIAS_M02[q_res.as_usize()][t_res.as_usize()]);
                self.raw_mmseqs_qsc = self.raw_mmseqs_qsc.saturating_add(mm_sc);
            }
            if t_res == q_res {
                self.exact_canonical += 1;
            }
        }
        if let Some((ds0, de0)) = dom_bounds
            && self.q_col >= ds0
            && self.q_col < de0
        {
            self.dom_non_gap += 1;
        }
        self.q_col += 1;
    }

    #[inline]
    fn record_deletion_col(&mut self, q_res: Residue) {
        if self.first_q.is_some() {
            if !self.in_del {
                self.pending_gap = self.pending_gap.saturating_add(A3M_GOTOH_GAP_OPEN);
                self.in_del = true;
            }
            self.pending_gap = self.pending_gap.saturating_add(A3M_GOTOH_GAP_EXT);
        }
        if self.non_gap_canonical > 0 && q_res.as_u8() < 20 {
            if self.in_mmseqs_del {
                self.pending_mmseqs_del =
                    self.pending_mmseqs_del.saturating_add(MMSEQS_QSC_GAP_EXT);
            } else {
                self.pending_mmseqs_del =
                    self.pending_mmseqs_del.saturating_add(MMSEQS_QSC_GAP_OPEN);
                self.in_mmseqs_del = true;
            }
        }
        self.q_col += 1;
    }
}

fn scan_projected_a3m_metrics_inner(
    q_len: usize,
    query_res_at: impl Fn(usize) -> Residue,
    a3m_ascii: &[u8],
    domain_span: Option<ConstructSpan1>,
) -> ProjectedA3mMetrics {
    if q_len == 0 || a3m_ascii.is_empty() {
        return ProjectedA3mMetrics::EMPTY;
    }
    let dom_bounds = domain_span.and_then(|sp| {
        let s0 = usize::from(sp.start_1based() - 1).min(q_len);
        let e0 = usize::from(sp.end_1based()).min(q_len);
        (e0 > s0).then_some((s0, e0))
    });

    let mut st = A3mScanState::new();
    let mut idx = 0usize;
    let n = a3m_ascii.len();
    while idx < n {
        let b = a3m_ascii[idx];
        if b.is_ascii_lowercase() {
            let run_start = idx;
            while idx < n && a3m_ascii[idx].is_ascii_lowercase() {
                idx += 1;
            }
            if st.first_q.is_some() && st.q_col <= q_len {
                let k = i32::try_from(idx - run_start).unwrap_or(i32::MAX);
                st.pending_gap = st
                    .pending_gap
                    .saturating_add(A3M_GOTOH_GAP_OPEN)
                    .saturating_add(k.saturating_mul(A3M_GOTOH_GAP_EXT));
                st.in_del = false;
            }
            continue;
        }
        if st.q_col >= q_len {
            break;
        }
        if b == b'-' || b == b'.' {
            st.record_deletion_col(query_res_at(st.q_col));
        } else if b == b'X' {
            // IUPAC-IUBMB (1984) unobserved scaffold-gap column: advance `q_col` and record
            // `x_cols` without counting coverage, identity, score, or breaking active deletions.
            st.x_cols += 1;
            st.q_col += 1;
        } else if b.is_ascii_uppercase() {
            let q_res = query_res_at(st.q_col);
            let t_res = Residue::from_ascii(b).unwrap_or(Residue::X);
            st.record_observed_match(q_res, t_res, dom_bounds);
        }
        idx += 1;
    }

    let Some(fq) = st.first_q else {
        return ProjectedA3mMetrics {
            x_cols: u16::try_from(st.x_cols).unwrap_or(u16::MAX),
            ..ProjectedA3mMetrics::EMPTY
        };
    };
    finalize_projected_a3m_metrics(
        q_len,
        dom_bounds,
        A3mScanAccum {
            non_gap: st.non_gap,
            non_gap_canonical: st.non_gap_canonical,
            exact_canonical: st.exact_canonical,
            dom_non_gap: st.dom_non_gap,
            x_cols: st.x_cols,
            first_q: fq,
            last_q: st.last_q,
            raw_ungapped: st.raw_ungapped,
            raw_gapped: st.raw_gapped,
            raw_mmseqs_qsc: st.raw_mmseqs_qsc,
        },
    )
}

/// Compact `12 B` summary of an overhang-clipped projected `.a3m` row (`INV-COLABFOLD-EXPANDALN-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ProjectedIndelProfile {
    pub aligned_query_span: Option<ConstructSpan1>,
    pub non_gap_cols: u16,
    pub internal_del_runs: u16,
    pub internal_del_cols: u16,
    pub internal_ins_residues: u16,
}

const _: () = assert!(core::mem::size_of::<ProjectedIndelProfile>() == 12);

impl ProjectedIndelProfile {
    #[inline]
    #[must_use]
    pub const fn needs_direct_pssm_realignment(self, seq_len: u16, query_len: usize) -> bool {
        let seq_len_usize = seq_len as usize;
        let max_gapless = if seq_len_usize < query_len {
            seq_len_usize
        } else {
            query_len
        };
        self.internal_del_cols > 0
            || self.internal_ins_residues > 0
            || (self.non_gap_cols as usize) < max_gapless
    }

    #[inline]
    #[must_use]
    pub const fn total_internal_indels(self) -> u32 {
        (self.internal_del_cols as u32) + (self.internal_ins_residues as u32)
    }
}

/// Strips all lowercase target overhang insertions before `first_q_col` and after `last_q_col`
/// (including lowercase runs immediately preceding trailing `'-'` query gaps such as `"MMMmmm--"`)
/// in-place inside `buf[seq_start..]`, rebasing `span` identically (`INV-COLABFOLD-EXPANDALN-1`,
/// `INV-A3M-SPAN-BIJECTION-1`).
pub fn clip_a3m_terminal_target_overhangs_in_place(
    buf: &mut Vec<u8>,
    seq_start: usize,
    query_len: usize,
    span: EmittedRowSpan,
) -> EmittedRowSpan {
    if query_len == 0 || seq_start >= buf.len() {
        return span;
    }
    let slice = &buf[seq_start..];
    let mut first_aligned_rel: Option<usize> = None;
    let mut last_aligned_rel = 0usize;
    let mut q_col = 0usize;
    for (rel, &b) in slice.iter().enumerate() {
        if b.is_ascii_lowercase() {
            continue;
        }
        if q_col < query_len && b != b'-' && b != b'.' {
            if first_aligned_rel.is_none() {
                first_aligned_rel = Some(rel);
            }
            last_aligned_rel = rel;
        }
        q_col += 1;
    }

    let Some(first_rel) = first_aligned_rel else {
        let mut leading_clipped = 0u16;
        let mut write = seq_start;
        for read in seq_start..buf.len() {
            let b = buf[read];
            if b.is_ascii_lowercase() {
                leading_clipped = leading_clipped.saturating_add(1);
            } else {
                buf[write] = b;
                write += 1;
            }
        }
        buf.truncate(write);
        return span.rebase_clipped(leading_clipped, 0);
    };

    let mut leading_clipped = 0u16;
    let mut trailing_clipped = 0u16;
    let end = buf.len();
    for (rel, &b) in buf[seq_start..end].iter().enumerate() {
        if b.is_ascii_lowercase() {
            if rel < first_rel {
                leading_clipped = leading_clipped.saturating_add(1);
            } else if rel > last_aligned_rel {
                trailing_clipped = trailing_clipped.saturating_add(1);
            }
        }
    }
    if leading_clipped == 0 && trailing_clipped == 0 {
        return span;
    }

    let first_abs = seq_start + first_rel;
    let last_abs = seq_start + last_aligned_rel;
    let mut write = seq_start;
    for read in seq_start..end {
        let b = buf[read];
        if b.is_ascii_lowercase() && (read < first_abs || read > last_abs) {
            continue;
        }
        buf[write] = b;
        write += 1;
    }
    buf.truncate(write);
    span.rebase_clipped(leading_clipped, trailing_clipped)
}

/// Computes the internal deletion/insertion profile of an overhang-clipped `.a3m` row
/// (`INV-COLABFOLD-EXPANDALN-1`).
#[must_use]
pub fn compute_projected_indel_profile(
    query_len: usize,
    clipped_a3m: &[u8],
) -> ProjectedIndelProfile {
    if query_len == 0 || clipped_a3m.is_empty() {
        return ProjectedIndelProfile::default();
    }
    let mut first_q: Option<usize> = None;
    let mut last_q = 0usize;
    let mut non_gap = 0usize;
    let mut q_col = 0usize;
    for &b in clipped_a3m {
        if b.is_ascii_lowercase() {
            continue;
        }
        if q_col >= query_len {
            break;
        }
        if b != b'-' && b != b'.' && b != b'X' {
            non_gap += 1;
            if first_q.is_none() {
                first_q = Some(q_col);
            }
            last_q = q_col;
        }
        q_col += 1;
    }
    let Some(fq) = first_q else {
        return ProjectedIndelProfile::default();
    };

    let mut internal_del_runs = 0u16;
    let mut internal_del_cols = 0u16;
    let mut internal_ins_residues = 0u16;
    let mut in_del = false;
    let mut cur_q = 0usize;
    for &b in clipped_a3m {
        if b.is_ascii_lowercase() {
            if cur_q > fq && cur_q <= last_q {
                internal_ins_residues = internal_ins_residues.saturating_add(1);
                in_del = false;
            }
            continue;
        }
        if cur_q >= query_len {
            break;
        }
        if cur_q > fq && cur_q < last_q && (b == b'-' || b == b'.') {
            internal_del_cols = internal_del_cols.saturating_add(1);
            if !in_del {
                internal_del_runs = internal_del_runs.saturating_add(1);
                in_del = true;
            }
        } else if b != b'X' {
            in_del = false;
        }
        cur_q += 1;
    }

    let aligned_query_span = u16::try_from(fq + 1)
        .ok()
        .zip(u16::try_from(last_q + 1).ok())
        .and_then(|(s, e)| ConstructSpan1::from_raw_1based(s, e));
    ProjectedIndelProfile {
        aligned_query_span,
        non_gap_cols: u16::try_from(non_gap).unwrap_or(u16::MAX),
        internal_del_runs,
        internal_del_cols,
        internal_ins_residues,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::QueryPssmProfile;

    fn residues_from_ascii(s: &[u8]) -> Vec<Residue> {
        s.iter()
            .map(|&b| Residue::from_ascii(b).unwrap_or(Residue::X))
            .collect()
    }

    /// Independent 2-pass reference local core-span BLOSUM62 Gotoh (`-11/-1`) scorer.
    fn reference_two_pass_gotoh_scores(query: &[Residue], a3m: &[u8]) -> Option<(i32, i32, usize)> {
        let q_len = query.len();
        let mut q_col = 0usize;
        let mut first_q = None;
        let mut last_q = 0usize;
        for &b in a3m {
            if b.is_ascii_lowercase() {
                continue;
            }
            if q_col >= q_len {
                break;
            }
            if b.is_ascii_uppercase() && b != b'X' {
                if first_q.is_none() {
                    first_q = Some(q_col);
                }
                last_q = q_col;
                q_col += 1;
            } else if b == b'-' || b == b'.' || b == b'X' {
                q_col += 1;
            }
        }
        let fq = first_q?;
        let mut ung = 0i32;
        let mut gap = 0i32;
        let mut non_gap = 0usize;
        let mut cur_q = 0usize;
        let mut in_del = false;
        let mut idx = 0usize;
        while idx < a3m.len() {
            let b = a3m[idx];
            if b.is_ascii_lowercase() {
                let start = idx;
                while idx < a3m.len() && a3m[idx].is_ascii_lowercase() {
                    idx += 1;
                }
                if cur_q > fq && cur_q <= last_q {
                    let k = i32::try_from(idx - start).unwrap_or(i32::MAX);
                    gap = gap
                        .saturating_add(A3M_GOTOH_GAP_OPEN)
                        .saturating_add(k.saturating_mul(A3M_GOTOH_GAP_EXT));
                    in_del = false;
                }
                continue;
            }
            if cur_q >= q_len {
                break;
            }
            if b == b'-' || b == b'.' {
                if cur_q > fq && cur_q < last_q {
                    if !in_del {
                        gap = gap.saturating_add(A3M_GOTOH_GAP_OPEN);
                        in_del = true;
                    }
                    gap = gap.saturating_add(A3M_GOTOH_GAP_EXT);
                } else {
                    in_del = false;
                }
                cur_q += 1;
            } else if b == b'X' {
                cur_q += 1;
            } else if b.is_ascii_uppercase() {
                let t = Residue::from_ascii(b).unwrap_or(Residue::X);
                let sc = i32::from(BLOSUM62_SCORES[query[cur_q].as_usize()][t.as_usize()]);
                ung = ung.saturating_add(sc);
                gap = gap.saturating_add(sc);
                non_gap += 1;
                in_del = false;
                cur_q += 1;
            }
            idx += 1;
        }
        Some((ung, gap, non_gap))
    }

    /// Independent 2-pass reference `MMseqs2` `MsaFilter.cpp:265-287` scorer (match columns only,
    /// `MMSEQS_BLOSUM62_BIAS_M02`, `PLTY_GAPOPEN = 6`, `PLTY_GAPEXTD = 1`, `ANY` for `>= 20`).
    fn reference_two_pass_mmseqs_qsc(query: &[Residue], a3m: &[u8]) -> Option<(i32, usize)> {
        let mut match_cols: Vec<u8> = Vec::with_capacity(query.len());
        for &b in a3m {
            if b.is_ascii_lowercase() {
                continue;
            }
            if match_cols.len() >= query.len() {
                break;
            }
            if b.is_ascii_uppercase() || b == b'-' || b == b'.' {
                match_cols.push(b);
            }
        }
        let mut first = None;
        let mut last = 0usize;
        let mut nres = 0usize;
        for (i, &b) in match_cols.iter().enumerate() {
            if b.is_ascii_uppercase() && Residue::from_ascii(b).is_some_and(|r| r.as_u8() < 20) {
                if first.is_none() {
                    first = Some(i);
                }
                last = i;
                nres += 1;
            }
        }
        let fq = first?;
        let mut qsc_sum = 0i32;
        let mut gapk = 0usize;
        for (i, &b) in match_cols[fq..=last].iter().enumerate() {
            let col = fq + i;
            let q_res = query[col];
            if b == b'-' || b == b'.' {
                if q_res.as_u8() < 20 {
                    if gapk > 0 {
                        qsc_sum = qsc_sum.saturating_add(MMSEQS_QSC_GAP_EXT);
                    } else {
                        qsc_sum = qsc_sum.saturating_add(MMSEQS_QSC_GAP_OPEN);
                    }
                    gapk += 1;
                }
            } else if let Some(t_res) = Residue::from_ascii(b)
                && t_res.as_u8() < 20
            {
                gapk = 0;
                if q_res.as_u8() < 20 {
                    qsc_sum = qsc_sum.saturating_add(i32::from(
                        MMSEQS_BLOSUM62_BIAS_M02[q_res.as_usize()][t_res.as_usize()],
                    ));
                }
            }
        }
        Some((qsc_sum, nres))
    }

    #[test]
    fn qsc_fixed_point_rounding_units_and_bounds() {
        assert_eq!(
            QscHalfBitsPerColX10::from_score_and_cols(40, 0),
            QscHalfBitsPerColX10::MIN
        );
        assert_eq!(
            QscHalfBitsPerColX10::from_score_and_cols(0, 10),
            QscHalfBitsPerColX10::ZERO
        );
        // 8 half-bits across 10 cols = 0.8 half-bits/col = MMseqs2 --qsc 0.8
        let q = QscHalfBitsPerColX10::from_score_and_cols(8, 10);
        assert_eq!(q, QscHalfBitsPerColX10::MMSEQS_QSC_DEFAULT);
        assert_eq!(q.raw_half_bits_x10(), 8);
        assert!((q.as_half_bits_per_col() - 0.8).abs() < 1e-6);
        assert!((q.as_bits_per_col() - 0.40).abs() < 1e-6);
        // Exact floor toward -infinity: 79/100 = 0.79 half-bits/col < 0.80 must stay 7 (< 8)
        assert_eq!(
            QscHalfBitsPerColX10::from_score_and_cols(79, 100).raw_half_bits_x10(),
            7
        );
        assert_eq!(
            QscHalfBitsPerColX10::from_score_and_cols(80, 100).raw_half_bits_x10(),
            8
        );
        assert_eq!(
            QscHalfBitsPerColX10::from_score_and_cols(-1, 100).raw_half_bits_x10(),
            -1
        );
        // Extreme saturation without overflow
        assert_eq!(
            QscHalfBitsPerColX10::from_score_and_cols(i32::MAX, 1).raw_half_bits_x10(),
            i16::MAX
        );
        assert_eq!(
            QscHalfBitsPerColX10::from_score_and_cols(i32::MIN, 1).raw_half_bits_x10(),
            i16::MIN
        );
    }

    #[test]
    fn mmseqs_blosum62_bias_m02_symmetry_and_canonical_entries() {
        for i in 0..20 {
            for j in 0..20 {
                assert_eq!(
                    MMSEQS_BLOSUM62_BIAS_M02[i][j], MMSEQS_BLOSUM62_BIAS_M02[j][i],
                    "MMSEQS_BLOSUM62_BIAS_M02 must be symmetric at ({i}, {j})"
                );
            }
        }
        // Spot-check canonical MMseqs2 SubstitutionMatrix("blosum62.out", 2.0f, -0.2f) entries
        assert_eq!(
            MMSEQS_BLOSUM62_BIAS_M02[Residue::A.as_usize()][Residue::A.as_usize()],
            4
        );
        assert_eq!(
            MMSEQS_BLOSUM62_BIAS_M02[Residue::C.as_usize()][Residue::C.as_usize()],
            8
        );
        assert_eq!(
            MMSEQS_BLOSUM62_BIAS_M02[Residue::W.as_usize()][Residue::W.as_usize()],
            10
        );
        assert_eq!(
            MMSEQS_BLOSUM62_BIAS_M02[Residue::D.as_usize()][Residue::E.as_usize()],
            1
        );
        assert_eq!(
            MMSEQS_BLOSUM62_BIAS_M02[Residue::I.as_usize()][Residue::V.as_usize()],
            2
        );
    }

    #[test]
    fn single_pass_metrics_match_two_pass_and_pssm_gotoh_bit_for_bit() {
        let q_ascii = b"ACDEFGHIKLMNPQRSTVWY";
        let q_res = residues_from_ascii(q_ascii);
        let pssm = QueryPssmProfile::from_query_blosum62_prior(&q_res);

        let cases: &[&[u8]] = &[
            b"ACDEFGHIKLMNPQRSTVWY",
            b"abc--DEFGHIKLMNPQ--xyz",
            b"ACDE---HIKLvvvMNPQRSTVWY",
            b"ACDE-a-HIKL-bb-PQRSTVWY",
            b"---DEFGHaa--KLMNP---zzz",
            b"WWWWWWWWWWWWWWWWWWWW",
            b"ACDEFGHIKLMNPQRSTVWX",
            b"XXXXFGHIKLMNPQRSXXXX",
            b"ACDE-X-HIKLMNPQRSTVW",
            b"ACDE-aaX-KLMNPQRSTVW",
            b"XXXXXXXXXXXXXXXXXXXX",
            b"ACDE...HIKLvvMNPQRST...",
            b"--------------------",
            b"abcdefg",
            b"---A---",
            b"ACDEFGHIKLMNPQRSTVWYtrailing",
            b"leadACDEFGHIKLMNPQRSTVWY",
            b"ACDE-a-b-c-NPQRSTVWY",
            b"ACDE-aaa-KLMNPQRSTVW",
            b"B---FGHIKLMNPQRSTVWY",
            b"ACDEFGHIKLMNPQRS---B",
            b"BBBBBBBBBBBBBBBBBBBB",
            b"U-O-Z-J-ACDEFGHIKLMN",
        ];

        for &a3m in cases {
            let m_res = compute_projected_a3m_metrics(&q_res, a3m, None);
            let m_asc = compute_projected_a3m_metrics_ascii(q_ascii, a3m, None);
            assert_eq!(
                m_res, m_asc,
                "ASCII and Residue entry points must match on {a3m:?}"
            );

            if let Some((ref_mm, ref_nres)) = reference_two_pass_mmseqs_qsc(&q_res, a3m) {
                assert_eq!(
                    m_res.raw_mmseqs_qsc_half_bits, ref_mm,
                    "mmseqs qsc raw mismatch on {a3m:?}"
                );
                assert_eq!(
                    usize::from(m_res.non_gap_canonical_cols),
                    ref_nres,
                    "mmseqs canonical nres mismatch on {a3m:?}"
                );
                assert_eq!(
                    m_res.qsc_mmseqs,
                    QscHalfBitsPerColX10::from_score_and_cols(ref_mm, ref_nres),
                    "mmseqs qsc fixed-point mismatch on {a3m:?}"
                );
            } else {
                assert_eq!(m_res.non_gap_canonical_cols, 0);
                assert_eq!(m_res.qsc_mmseqs, QscHalfBitsPerColX10::MIN);
            }

            if let Some((ref_ung, ref_gap, ref_ng)) = reference_two_pass_gotoh_scores(&q_res, a3m) {
                assert_eq!(
                    m_res.raw_ungapped_half_bits, ref_ung,
                    "ungapped mismatch on {a3m:?}"
                );
                assert_eq!(
                    m_res.raw_gapped_half_bits, ref_gap,
                    "gapped mismatch on {a3m:?}"
                );
                assert_eq!(
                    usize::from(m_res.non_gap_cols),
                    ref_ng,
                    "non_gap mismatch on {a3m:?}"
                );
                assert_eq!(
                    m_res.qsc_ungapped,
                    QscHalfBitsPerColX10::from_score_and_cols(ref_ung, ref_ng)
                );
                assert_eq!(
                    m_res.qsc_gapped,
                    QscHalfBitsPerColX10::from_score_and_cols(ref_gap, ref_ng)
                );
                // Dot-free rows must also match QueryPssmProfile::score_a3m_row_gotoh_unbiased (.max(0))
                if !a3m.contains(&b'.') {
                    assert_eq!(
                        m_res.raw_gapped_half_bits.max(0),
                        pssm.score_a3m_row_gotoh_unbiased(a3m),
                        "clamped gapped score must match single-sequence PSSM Gotoh on {a3m:?}"
                    );
                }
            } else {
                assert_eq!(m_res.qcov, 0);
                assert_eq!(m_res.qid, 0);
                assert_eq!(m_res.non_gap_cols, 0);
                assert_eq!(m_res.aligned_query_span, None);
                assert_eq!(m_res.qsc_ungapped, QscHalfBitsPerColX10::MIN);
                assert_eq!(m_res.qsc_gapped, QscHalfBitsPerColX10::MIN);
                let expected_x = a3m
                    .iter()
                    .fold(0usize, |acc, &b| acc + usize::from(b == b'X'))
                    .min(q_res.len());
                assert_eq!(usize::from(m_res.x_cols), expected_x);
            }
        }
    }

    #[test]
    fn iupac_x_excluded_from_cov_qid_qsc_and_preserves_verbatim_x_on_clip() {
        // 480-aa query with a G0KUT3-like 167-X scaffold gap + 20 deletions + 293 identical observed cols
        let pattern = b"ACDEFGHIKLMNPQRSTVWY";
        let q_ascii: Vec<u8> = pattern.iter().copied().cycle().take(480).collect();
        let q_res = residues_from_ascii(&q_ascii);

        let mut g0kut3 = q_ascii.clone();
        for b in &mut g0kut3[100..267] {
            *b = b'X';
        }
        for b in &mut g0kut3[460..480] {
            *b = b'-';
        }
        let m = compute_projected_a3m_metrics(&q_res, &g0kut3, None);
        assert_eq!(m.x_cols, 167);
        assert_eq!(m.non_gap_cols, 293);
        assert_eq!(m.exact_canonical_matches, 293);
        // 293 * 100 / 480 = 61% (NOT 460/480 = 95%!)
        assert_eq!(m.qcov, 61);
        // 293 / 293 = 100% identity over observed cols (NOT 293/460 = 63%!)
        assert_eq!(m.qid, 100);
        assert_eq!(m.qsc_ungapped, m.qsc_gapped);
        assert!(m.qsc_gapped > QscHalfBitsPerColX10::MMSEQS_QSC_DEFAULT);
        assert!(m.qsc_mmseqs > QscHalfBitsPerColX10::MMSEQS_QSC_DEFAULT);

        // Indel profile keeps deletion run continuous across `-X-`
        let indel = compute_projected_indel_profile(20, b"ACDE-X-HIKLMNPQRSTVW");
        assert_eq!(indel.non_gap_cols, 17);
        assert_eq!(indel.internal_del_cols, 2);
        assert_eq!(indel.internal_del_runs, 1);

        // Terminal overhang clipping preserves uppercase `X` verbatim
        let mut buf = b"leadXXXDEFGHtrail".to_vec();
        let _ = clip_a3m_terminal_target_overhangs_in_place(
            &mut buf,
            0,
            8,
            EmittedRowSpan::full_length(17),
        );
        assert_eq!(&buf, b"XXXDEFGH");
    }

    #[test]
    fn metrics_empty_query_and_domain_span_coverage() {
        assert_eq!(
            compute_projected_a3m_metrics(&[], b"ACDE", None),
            ProjectedA3mMetrics::EMPTY
        );
        let q = residues_from_ascii(b"ACDEFGHIKL");
        let dom = ConstructSpan1::from_raw_1based(6, 10).expect("valid span");
        let m = compute_projected_a3m_metrics(&q, b"-----GHIKL", Some(dom));
        assert_eq!(m.qcov, 50);
        assert_eq!(m.qid, 100);
        assert_eq!(m.domain_cov, 100);
        assert_eq!(m.non_gap_cols, 5);
        assert_eq!(m.exact_canonical_matches, 5);
        assert_eq!(m.aligned_query_span, Some(dom));
    }

    #[test]
    fn mmseqs_qsc_handles_non_canonical_query_residues_without_oob_and_matches_reference() {
        // Query containing legal non-canonical IUPAC codes X, U, O, B, Z, J
        let q_ascii = b"AXCUOBZJDEFGHIKLMNPQ";
        let q_res = residues_from_ascii(q_ascii);
        let cases: &[&[u8]] = &[
            b"ACDEFGHIKLMNPQRSTVWY",
            b"A---DEFG-aaa-IKLMNPQ",
            b"B---DEFGHIKLMNPQ---Z",
            b"AXCUOBZJDEFGHIKLMNPQ",
            b"A-------DEFGHIKLMNPQ",
        ];
        for &a3m in cases {
            let m = compute_projected_a3m_metrics(&q_res, a3m, None);
            let m_asc = compute_projected_a3m_metrics_ascii(q_ascii, a3m, None);
            assert_eq!(m, m_asc);
            if let Some((ref_mm, ref_nres)) = reference_two_pass_mmseqs_qsc(&q_res, a3m) {
                assert_eq!(m.raw_mmseqs_qsc_half_bits, ref_mm, "case {a3m:?}");
                assert_eq!(usize::from(m.non_gap_canonical_cols), ref_nres);
                assert_eq!(
                    m.qsc_mmseqs,
                    QscHalfBitsPerColX10::from_score_and_cols(ref_mm, ref_nres)
                );
            } else {
                assert_eq!(m.qsc_mmseqs, QscHalfBitsPerColX10::MIN);
            }
        }
    }
}
