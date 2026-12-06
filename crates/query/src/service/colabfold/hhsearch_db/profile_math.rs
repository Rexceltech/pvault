//! Pure Biological & Statistical Profile Math for On-the-Fly `pdb70` `HHsearch 1.5` Synthesis
//! (`pvault_query::service::colabfold::hhsearch_db::profile_math`).
//!
//! Implements (`INV-CF-PDB70-SCIENTIFIC-4`):
//! - Flat 1D projected MSA representation (`FlatProjectedMsa`, zero jagged `Vec<Vec<T>>`),
//! - Per-chain real 3D Kabsch–Sander DSSP extraction with honest `-` abstention on non-finite
//!   backbone residues (`TemplateDsspTrack`),
//! - Zero-division-guarded, permutation-invariant Henikoff & Henikoff (1994) position-based
//!   sequence weights,
//! - Pre-fallback Shannon-exponential HH-suite3 `NEFF` (`[1.0, 20.0]`) and monotonic
//!   occupancy-bounded per-column `Neff_M`, `Neff_I`, `Neff_D`,
//! - Calibrated BLOSUM62 pseudocount admixture (`BLOSUM62_BG_PROBS`, `BLOSUM62_CONDITIONAL_PROBS`)
//!   with monotonically decaying `tau(Neff)`,
//! - End-gap-excluded Plan-7 state transition probabilities (`I->D` and `D->I` folding, exact
//!   outgoing simplexes, `w_s > 0.0` gating),
//! - Exact 20-AA `cs219.lib` prototype state mapping.

use core::num::NonZeroU16;
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::math::is_finite_xyz;
use pvault_3d::nerf::AnchoredTorsionFrame;
use pvault_core::blosum::{BLOSUM62_BG_PROBS, BLOSUM62_CONDITIONAL_PROBS};
use pvault_core::hash::Fnv1a64;
use pvault_core::types::{Residue, SecondaryStructure};
use std::collections::HashSet;

/// Number of canonical amino acids in alphabetical `A..Y` order (`Residue::ALL[0..20]`),
/// which matches `HHsearch 1.5` `.hhm` column order identically (`0` permutation).
pub(super) const CANONICAL_AA_COUNT: usize = pvault_core::simd::EKEBERG_CANONICAL_AA_BOUND as usize;

/// Sentinel in `FlatProjectedMsa::match_matrix` for ambiguous/non-canonical match residue (`B/Z/J/X`).
pub(super) const MATCH_CODE_AMBIGUOUS: u8 = 20;

/// Sentinel in `FlatProjectedMsa::match_matrix` for a gap (`-` or `.`).
pub(super) const MATCH_CODE_GAP: u8 = 21;

/// Maximum HH-suite3 `NEFF` ceiling (`[1.0, 20.0]`, Steinegger et al. 2019).
const MAX_HHSEARCH_NEFF: f64 = 20.0;

/// Calibrated BLOSUM62 pseudocount admixture parameters `tau(Neff) = TAU_A / (1 + (Neff - 1) / TAU_B)`.
/// Yields `tau = 0.25` at `Neff = 1.0` (smooth single-seq BLOSUM62 prior, zero `*` penalties)
/// decaying strictly monotonically to `~0.024` at `Neff = 20.0`.
const PSEUDOCOUNT_TAU_A: f64 = 0.25;
const PSEUDOCOUNT_TAU_B: f64 = 2.0;

/// Exact HH-suite3 `/usr/share/hhsuite/data/cs219.lib` single-amino-acid prototype state indices
/// (`0..219`) in alphabetical `Residue::ALL[0..20]` (`A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y`)
/// order, verified byte-identical to `cstranslate` on single sequences.
pub(super) const CS219_AA_PROTOTYPE_STATES: [u8; CANONICAL_AA_COUNT] = [
    13, // A
    1,  // C
    6,  // D
    11, // E
    9,  // F
    0,  // G
    4,  // H
    14, // I
    16, // K
    10, // L
    21, // M
    12, // N
    3,  // P
    18, // Q
    8,  // R
    19, // S
    17, // T
    15, // V
    2,  // W
    7,  // Y
];

/// Maps an uppercase ASCII residue byte into `FlatProjectedMsa::match_matrix` coding
/// (`0..=19` canonical AA with `U->C` and `O->K`, `20` ambiguous, `21` gap).
#[inline]
#[must_use]
pub(super) const fn ascii_to_match_code(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => 0,
        b'C' | b'U' => 1,
        b'D' => 2,
        b'E' => 3,
        b'F' => 4,
        b'G' => 5,
        b'H' => 6,
        b'I' => 7,
        b'K' | b'O' => 8,
        b'L' => 9,
        b'M' => 10,
        b'N' => 11,
        b'P' => 12,
        b'Q' => 13,
        b'R' => 14,
        b'S' => 15,
        b'T' => 16,
        b'V' => 17,
        b'W' => 18,
        b'Y' => 19,
        b'-' | b'.' => MATCH_CODE_GAP,
        _ => MATCH_CODE_AMBIGUOUS,
    }
}

/// Maps a canonical AA index (`0..=19`) to its uppercase IUPAC ASCII byte.
#[inline]
#[must_use]
pub(super) const fn canonical_idx_to_ascii_upper(idx: usize) -> u8 {
    if idx < CANONICAL_AA_COUNT {
        Residue::ALL[idx].to_ascii_upper()
    } else {
        b'X'
    }
}

/// Maps a canonical/ambiguous residue byte to a valid CS219 state byte (`0..219`).
#[inline]
#[must_use]
pub(super) const fn fallback_cs219_state_for_ascii(b: u8) -> u8 {
    let code = ascii_to_match_code(b);
    if (code as usize) < CANONICAL_AA_COUNT {
        CS219_AA_PROTOTYPE_STATES[code as usize]
    } else {
        match b.to_ascii_uppercase() {
            b'B' => CS219_AA_PROTOTYPE_STATES[2], // D
            b'Z' => CS219_AA_PROTOTYPE_STATES[3], // E
            b'J' => CS219_AA_PROTOTYPE_STATES[9], // L
            _ => CS219_AA_PROTOTYPE_STATES[0],    // A (neutral fallback < 219)
        }
    }
}

/// Per-chain real 3D Kabsch–Sander DSSP tracks of exact length `L` (`INV-CF-PDB70-SCIENTIFIC-4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TemplateDsspTrack {
    /// 4-state Kabsch–Sander DSSP (`H`, `E`, `T`, `C`) on finite coordinates; canonical HH-suite3
    /// abstention `-` on non-finite or unreconstructed residues.
    pub(super) dssp: Vec<u8>,
    /// Q3 projection (`H`, `E`, `C`) for `>ss_pred`.
    pub(super) pred: Vec<u8>,
    /// Per-residue confidence digits (`9` for finite `H`/`E`, `8` for finite `T`/`C`, `0` for abstained).
    pub(super) conf: Vec<u8>,
}

impl TemplateDsspTrack {
    /// Builds an abstained track of length `len` (`-` in `dssp`, `C` in `pred`, `0` in `conf`).
    #[must_use]
    pub(super) fn abstained(len: usize) -> Self {
        Self {
            dssp: vec![b'-'; len],
            pred: vec![b'C'; len],
            conf: vec![b'0'; len],
        }
    }

    /// Computes authentic 3D Kabsch–Sander DSSP tracks from `frame` and `residues`, degrading
    /// cleanly to `-` / `C` / `0` abstention on any residue with non-finite coordinates or if
    /// backbone reconstruction fails.
    #[must_use]
    pub(super) fn from_torsion_frame(frame: &AnchoredTorsionFrame, residues: &[Residue]) -> Self {
        let len = residues.len();
        if len == 0 || frame.anchors.is_empty() || frame.len() != len {
            return Self::abstained(len);
        }
        let Ok(atoms) = frame.reconstruct_full(residues) else {
            return Self::abstained(len);
        };
        if atoms.len() != len {
            return Self::abstained(len);
        }
        let dssp_res =
            compute_dssp_secondary_structure_with_gaps(&atoms, Some(residues), &frame.gap_runs);
        if dssp_res.states.len() != len {
            return Self::abstained(len);
        }
        let mut dssp = Vec::with_capacity(len);
        let mut pred = Vec::with_capacity(len);
        let mut conf = Vec::with_capacity(len);
        for (atom, &state) in atoms.iter().zip(dssp_res.states.iter()) {
            let finite_bb = is_finite_xyz(atom.n)
                && is_finite_xyz(atom.ca)
                && is_finite_xyz(atom.c)
                && is_finite_xyz(atom.o);
            if !finite_bb {
                dssp.push(b'-');
                pred.push(b'C');
                conf.push(b'0');
                continue;
            }
            match state {
                SecondaryStructure::Helix => {
                    dssp.push(b'H');
                    pred.push(b'H');
                    conf.push(b'9');
                }
                SecondaryStructure::Sheet => {
                    dssp.push(b'E');
                    pred.push(b'E');
                    conf.push(b'9');
                }
                SecondaryStructure::Turn => {
                    dssp.push(b'T');
                    pred.push(b'C');
                    conf.push(b'8');
                }
                SecondaryStructure::Loop => {
                    dssp.push(b'C');
                    pred.push(b'C');
                    conf.push(b'8');
                }
            }
        }
        Self { dssp, pred, conf }
    }
}

/// Niche-optimized inclusive 0-based non-gap match-column span `[first, last]`
/// (`size_of::<Option<MatchColSpan>>() == 4`, eliminating `(u16::MAX, 0)` all-gap sentinels).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct MatchColSpan {
    first_plus_one: NonZeroU16,
    last: u16,
}

const _: () = assert!(core::mem::size_of::<Option<MatchColSpan>>() == 4);

impl MatchColSpan {
    #[inline]
    fn from_inclusive(first: usize, last: usize) -> Option<Self> {
        if first > last {
            return None;
        }
        let first_u16 = u16::try_from(first).ok()?;
        let first_plus_one = first_u16.checked_add(1).and_then(NonZeroU16::new)?;
        let last_u16 = u16::try_from(last).ok()?;
        Some(Self {
            first_plus_one,
            last: last_u16,
        })
    }

    #[inline]
    const fn first_usize(self) -> usize {
        (self.first_plus_one.get() - 1) as usize
    }

    #[inline]
    const fn last_usize(self) -> usize {
        self.last as usize
    }
}

/// Flat 1D contiguous projected MSA container (`M <= 65` rows x `L` match columns, zero jagged
/// `Vec<Vec<T>>`) holding both numerical match/insertion matrices and CSR-packed A3M homolog rows.
#[derive(Clone, Debug)]
pub(super) struct FlatProjectedMsa {
    /// Master template sequence uppercase ASCII (`len == L`).
    pub(super) master_seq: Vec<u8>,
    /// Total rows including master row `0` (`num_rows >= 1`).
    pub(super) num_rows: usize,
    /// Flat `num_rows * L` match-state matrix (`0..=19` canonical AA, `20` ambiguous, `21` gap).
    pub(super) match_matrix: Vec<u8>,
    /// Flat `num_rows * L` insertion run length immediately following each match column.
    pub(super) ins_counts: Vec<u16>,
    /// Per-row leading insertion count preceding column `0` (`len == num_rows`).
    pub(super) leading_ins_counts: Vec<u16>,
    /// Per-row inclusive `[first_non_gap_col, last_non_gap_col]` bounds (`None` if all-gap).
    pub(super) row_spans: Vec<Option<MatchColSpan>>,
    /// CSR offsets (`len == homolog_count + 1`) into `a3m_headers_buf` for homolog rows `1..num_rows`.
    pub(super) a3m_headers_offsets: Vec<u32>,
    pub(super) a3m_headers_buf: Vec<u8>,
    /// CSR offsets (`len == homolog_count + 1`) into `a3m_seqs_buf` for homolog rows `1..num_rows`.
    pub(super) a3m_seqs_offsets: Vec<u32>,
    pub(super) a3m_seqs_buf: Vec<u8>,
    /// FNV-1a hashes of already-admitted homolog A3M rows for exact-row deduplication.
    seen_row_hashes: HashSet<u64>,
}

impl FlatProjectedMsa {
    /// Initializes a single-row MSA containing only the master template sequence (`row 0`).
    #[must_use]
    pub(super) fn new_master(master_residues: &[Residue], max_homologs: usize) -> Self {
        let len = master_residues.len();
        let mut master_seq = Vec::with_capacity(len);
        pvault_core::simd::extend_residues_ascii_upper(&mut master_seq, master_residues);
        let cap_rows = max_homologs.saturating_add(1);
        let mut match_matrix = Vec::with_capacity(cap_rows.saturating_mul(len));
        let mut first_non_gap: Option<usize> = None;
        let mut last_non_gap: Option<usize> = None;
        for (col, &b) in master_seq.iter().enumerate() {
            let code = ascii_to_match_code(b);
            match_matrix.push(code);
            if code != MATCH_CODE_GAP {
                first_non_gap.get_or_insert(col);
                last_non_gap = Some(col);
            }
        }
        let master_span = first_non_gap
            .zip(last_non_gap)
            .and_then(|(first, last)| MatchColSpan::from_inclusive(first, last));
        let mut seen_row_hashes = HashSet::with_capacity(cap_rows);
        seen_row_hashes.insert(Fnv1a64::hash_bytes(&master_seq));
        let mut a3m_headers_offsets = Vec::with_capacity(cap_rows);
        a3m_headers_offsets.push(0);
        let mut a3m_seqs_offsets = Vec::with_capacity(cap_rows);
        a3m_seqs_offsets.push(0);

        Self {
            master_seq,
            num_rows: 1,
            match_matrix,
            ins_counts: vec![0u16; len],
            leading_ins_counts: vec![0u16; 1],
            row_spans: vec![master_span],
            a3m_headers_offsets,
            a3m_headers_buf: Vec::new(),
            a3m_seqs_offsets,
            a3m_seqs_buf: Vec::new(),
            seen_row_hashes,
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn seq_len(&self) -> usize {
        self.master_seq.len()
    }

    #[inline]
    #[must_use]
    pub(super) fn homolog_count(&self) -> usize {
        self.num_rows.saturating_sub(1)
    }

    /// Returns `(header_bytes, a3m_seq_bytes)` for 0-based homolog index `idx` (`0..self.homolog_count()`).
    #[inline]
    #[must_use]
    pub(super) fn homolog_a3m_row(&self, idx: usize) -> Option<(&[u8], &[u8])> {
        let h_start = *self.a3m_headers_offsets.get(idx)? as usize;
        let h_end = *self.a3m_headers_offsets.get(idx + 1)? as usize;
        let s_start = *self.a3m_seqs_offsets.get(idx)? as usize;
        let s_end = *self.a3m_seqs_offsets.get(idx + 1)? as usize;
        Some((
            self.a3m_headers_buf.get(h_start..h_end)?,
            self.a3m_seqs_buf.get(s_start..s_end)?,
        ))
    }

    /// Appends a projected A3M homolog row if it is non-duplicate (returning `true` if admitted).
    ///
    /// Aligns the row strictly to `L = self.seq_len()` match columns (defensively padding trailing
    /// gaps or ignoring excess match columns) and extracts per-column insertion counts in one pass.
    pub(super) fn push_projected_homolog(&mut self, header: &[u8], a3m_seq: &[u8]) -> bool {
        let len = self.seq_len();
        if len == 0 || a3m_seq.is_empty() {
            return false;
        }
        let hash = Fnv1a64::hash_bytes(a3m_seq);
        if self.seen_row_hashes.contains(&hash) {
            if a3m_seq == self.master_seq.as_slice() {
                return false;
            }
            for idx in 0..self.homolog_count() {
                if let Some((_, existing)) = self.homolog_a3m_row(idx)
                    && existing == a3m_seq
                {
                    return false;
                }
            }
        }

        let row_start = self.match_matrix.len();
        self.match_matrix.resize(row_start + len, MATCH_CODE_GAP);
        self.ins_counts.resize(row_start + len, 0u16);
        let mut leading_ins = 0u16;
        let mut col = 0usize;
        let mut first_non_gap: Option<usize> = None;
        let mut last_non_gap: Option<usize> = None;

        let mut normalized_a3m = Vec::with_capacity(a3m_seq.len().max(len));
        for &b in a3m_seq {
            if b.is_ascii_lowercase() {
                if col == 0 {
                    leading_ins = leading_ins.saturating_add(1);
                } else if col <= len {
                    let prev_idx = row_start + (col - 1);
                    self.ins_counts[prev_idx] = self.ins_counts[prev_idx].saturating_add(1);
                }
                if col <= len {
                    normalized_a3m.push(b);
                }
            } else if col < len {
                let up = if b == b'.' {
                    b'-'
                } else {
                    b.to_ascii_uppercase()
                };
                let code = ascii_to_match_code(up);
                self.match_matrix[row_start + col] = code;
                if code != MATCH_CODE_GAP {
                    first_non_gap.get_or_insert(col);
                    last_non_gap = Some(col);
                }
                normalized_a3m.push(up);
                col += 1;
            }
        }
        while col < len {
            normalized_a3m.push(b'-');
            col += 1;
        }

        let row_span = first_non_gap
            .zip(last_non_gap)
            .and_then(|(first, last)| MatchColSpan::from_inclusive(first, last));
        self.leading_ins_counts.push(leading_ins);
        self.row_spans.push(row_span);
        self.num_rows += 1;
        self.seen_row_hashes.insert(hash);

        let sanitized_hdr_start = self.a3m_headers_buf.len();
        for &b in header {
            if b == b'\r' || b == b'\n' || b == 0 {
                self.a3m_headers_buf.push(b' ');
            } else {
                self.a3m_headers_buf.push(b);
            }
        }
        if self.a3m_headers_buf.len() == sanitized_hdr_start {
            self.a3m_headers_buf.extend_from_slice(b"homolog");
        }
        let h_end = u32::try_from(self.a3m_headers_buf.len()).unwrap_or(u32::MAX);
        self.a3m_headers_offsets.push(h_end);

        self.a3m_seqs_buf.extend_from_slice(&normalized_a3m);
        let s_end = u32::try_from(self.a3m_seqs_buf.len()).unwrap_or(u32::MAX);
        self.a3m_seqs_offsets.push(s_end);
        true
    }
}

/// Encoded HH-suite3 transition block (`-1000 * log2(p)` or `None` for `*`) plus per-column
/// `Neff_M`, `Neff_I`, `Neff_D` scaled by `1000`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct HmmTransitionScores {
    /// `[M->M, M->I, M->D, I->M, I->I, D->M, D->D]` where `None` formats as `*`.
    pub(super) trans: [Option<u32>; 7],
    pub(super) neff_m_milli: u32,
    pub(super) neff_i_milli: u32,
    pub(super) neff_d_milli: u32,
}

/// Complete computed `HHsearch 1.5` profile parameters ready for text/binary formatting.
#[derive(Clone, Debug)]
pub(super) struct ComputedHmmProfile {
    /// Global effective number of independent sequences (`[1.0, 20.0]`).
    pub(super) global_neff: f64,
    /// Per-column consensus string (`len == L`, uppercase if `max_f >= 0.60`, lowercase if `>= 0.40`, else `x`).
    pub(super) consensus: Vec<u8>,
    /// Per-column CS219 state byte (`len == L`, every byte strictly `< 219`).
    pub(super) cs219_states: Vec<u8>,
    /// Start-state transition row (preceding match column `1`, `trans` fields only).
    pub(super) start_trans: [Option<u32>; 7],
    /// Flat `L * 20` encoded match emission scores (`round(-1000 * log2(q_i(a)))`, `None` -> `*`).
    pub(super) emissions: Vec<Option<u32>>,
    /// Per-column transition + `Neff` blocks (`len == L`).
    pub(super) transitions: Vec<HmmTransitionScores>,
}

/// Converts a probability `p in [0.0, 1.0]` to HH-suite3 integer `-1000 * log2(p)` (`None` for `p <= 0`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "p is clamped to [1e-12, 1.0] so -1000*log2(p) is finite in [0.0, 40000.0], fitting losslessly in u32"
)]
pub(super) fn prob_to_hhm_score(p: f64) -> Option<u32> {
    if !p.is_finite() || p <= 0.0 {
        return None;
    }
    let clamped = p.clamp(1e-12, 1.0);
    let score = (-1000.0 * clamped.log2()).round().max(0.0);
    Some(score as u32)
}

/// Converts `neff in [0.0, 20.0]` to HH-suite3 integer milli-Neff (`0..=20_000`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "neff is clamped to [0.0, 20.0] so neff * 1000 fits losslessly in 0..=20000u32"
)]
fn neff_to_milli(neff: f64) -> u32 {
    if !neff.is_finite() || neff <= 0.0 {
        return 0;
    }
    (neff.clamp(0.0, MAX_HHSEARCH_NEFF) * 1000.0).round() as u32
}

/// Computes canonical `NULL` background scores (`-1000 * log2(BLOSUM62_BG_PROBS[0..20])`).
#[must_use]
pub(super) fn blosum62_null_scores() -> [u32; CANONICAL_AA_COUNT] {
    let mut out = [0u32; CANONICAL_AA_COUNT];
    for (dst, &bg) in out
        .iter_mut()
        .zip(BLOSUM62_BG_PROBS.iter().take(CANONICAL_AA_COUNT))
    {
        *dst = prob_to_hhm_score(f64::from(bg)).unwrap_or(0);
    }
    out
}

/// Computes calibrated BLOSUM62 pseudocount admixture `tau(Neff) in (0, 0.25]`, strictly
/// decreasing in `neff >= 1.0`.
#[inline]
#[must_use]
pub(super) fn blosum62_pseudocount_tau(neff: f64) -> f64 {
    let eff = if neff.is_finite() && neff > 1.0 {
        neff
    } else {
        1.0
    };
    PSEUDOCOUNT_TAU_A / (1.0 + (eff - 1.0) / PSEUDOCOUNT_TAU_B)
}

/// Computes permutation-invariant, zero-division-guarded Henikoff & Henikoff (1994) position-based
/// sequence weights normalized to `sum_s w_s == 1.0` in `f64` (`INV-CF-PDB70-SCIENTIFIC-4`).
#[must_use]
pub(super) fn compute_henikoff_weights(msa: &FlatProjectedMsa) -> Vec<f64> {
    let n_rows = msa.num_rows;
    let len = msa.seq_len();
    if n_rows == 0 {
        return Vec::new();
    }
    if n_rows == 1 {
        return vec![1.0];
    }
    if len == 0 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "n_rows <= 65 is exact in IEEE-754 f64"
        )]
        let uniform = 1.0 / (n_rows as f64);
        return vec![uniform; n_rows];
    }

    let mut col_counts = vec![0u32; len.saturating_mul(CANONICAL_AA_COUNT)];
    let mut col_distinct = vec![0u32; len];
    let mut row_canon_len = vec![0u32; n_rows];

    for (row, canon_slot) in row_canon_len.iter_mut().enumerate().take(n_rows) {
        let base = row * len;
        let row_slice = &msa.match_matrix[base..base + len];
        let mut canon = 0u32;
        for (col, &code) in row_slice.iter().enumerate() {
            let aa = usize::from(code);
            if aa < CANONICAL_AA_COUNT {
                canon = canon.saturating_add(1);
                let slot = col * CANONICAL_AA_COUNT + aa;
                if col_counts[slot] == 0 {
                    col_distinct[col] = col_distinct[col].saturating_add(1);
                }
                col_counts[slot] = col_counts[slot].saturating_add(1);
            }
        }
        *canon_slot = canon;
    }

    let mut weights = vec![0.0f64; n_rows];
    let mut total_w = 0.0f64;
    for row in 0..n_rows {
        let l_s = row_canon_len[row];
        if l_s == 0 {
            // Guard `1 / L_s` for all-X / ambiguous rows (`w_s_raw = 0.0`).
            continue;
        }
        let base = row * len;
        let row_slice = &msa.match_matrix[base..base + len];
        let mut sum_inv = 0.0f64;
        for (col, &code) in row_slice.iter().enumerate() {
            let aa = usize::from(code);
            if aa < CANONICAL_AA_COUNT {
                let r_i = f64::from(col_distinct[col]);
                let n_ia = f64::from(col_counts[col * CANONICAL_AA_COUNT + aa]);
                let denom = r_i * n_ia;
                if denom > 0.0 {
                    sum_inv += 1.0 / denom;
                }
            }
        }
        let w = sum_inv / f64::from(l_s);
        weights[row] = w;
        total_w += w;
    }

    if total_w > 0.0 && total_w.is_finite() {
        let inv = 1.0 / total_w;
        for w in &mut weights {
            *w *= inv;
        }
    } else {
        #[expect(
            clippy::cast_precision_loss,
            reason = "n_rows <= 65 is exact in IEEE-754 f64"
        )]
        let uniform = 1.0 / (n_rows as f64);
        weights.fill(uniform);
    }
    weights
}

struct ColumnEmpiricalStats {
    freqs: Vec<[f64; CANONICAL_AA_COUNT]>,
    obs_counts: Vec<u32>,
    weight_sums: Vec<f64>,
    global_neff: f64,
}

fn compute_column_empirical_stats(msa: &FlatProjectedMsa, weights: &[f64]) -> ColumnEmpiricalStats {
    let n_rows = msa.num_rows;
    let len = msa.seq_len();
    let mut freqs = vec![[0.0f64; CANONICAL_AA_COUNT]; len];
    let mut obs_counts = vec![0u32; len];
    let mut weight_sums = vec![0.0f64; len];

    for (row, &w) in weights.iter().enumerate().take(n_rows) {
        let base = row * len;
        let row_slice = &msa.match_matrix[base..base + len];
        for (col, &code) in row_slice.iter().enumerate() {
            let aa = usize::from(code);
            if aa < CANONICAL_AA_COUNT {
                obs_counts[col] = obs_counts[col].saturating_add(1);
                if w > 0.0 {
                    freqs[col][aa] += w;
                    weight_sums[col] += w;
                }
            }
        }
    }

    let mut entropy_sum = 0.0f64;
    let mut canonical_occupied_cols = 0usize;
    for col in 0..len {
        let w_sum = weight_sums[col];
        if obs_counts[col] == 0 || w_sum <= 0.0 {
            continue;
        }
        let inv = 1.0 / w_sum;
        let mut h_col = 0.0f64;
        for f in &mut freqs[col] {
            *f *= inv;
            if *f > 0.0 {
                h_col -= *f * f.log2();
            }
        }
        entropy_sum += h_col.max(0.0);
        canonical_occupied_cols += 1;
    }

    let global_neff = if canonical_occupied_cols == 0 {
        1.0
    } else {
        #[expect(
            clippy::cast_precision_loss,
            reason = "canonical_occupied_cols <= 65535 is exact in IEEE-754 f64"
        )]
        let mean_h = entropy_sum / (canonical_occupied_cols as f64);
        mean_h.exp2().clamp(1.0, MAX_HHSEARCH_NEFF)
    };

    ColumnEmpiricalStats {
        freqs,
        obs_counts,
        weight_sums,
        global_neff,
    }
}

fn compute_column_emission_consensus_cs219(
    col: usize,
    msa: &FlatProjectedMsa,
    stats: &ColumnEmpiricalStats,
    neff_m: f64,
    emissions_out: &mut [Option<u32>],
) -> (u8, u8) {
    let w_sum = stats.weight_sums[col];
    if stats.obs_counts[col] == 0 || w_sum <= 0.0 {
        // Uninformative / all-X column: neutral background distribution (exact zero log-odds).
        for (dst, &bg) in emissions_out
            .iter_mut()
            .zip(BLOSUM62_BG_PROBS.iter().take(CANONICAL_AA_COUNT))
        {
            *dst = prob_to_hhm_score(f64::from(bg));
        }
        let cs = fallback_cs219_state_for_ascii(msa.master_seq[col]);
        return (b'x', cs);
    }

    let emp = &stats.freqs[col];
    let mut best_aa = 0usize;
    let mut best_f = -1.0f64;
    for (aa, &f) in emp.iter().enumerate() {
        if f > best_f {
            best_f = f;
            best_aa = aa;
        }
    }

    let consensus_ch = if best_f >= 0.60 {
        canonical_idx_to_ascii_upper(best_aa)
    } else if best_f >= 0.40 {
        canonical_idx_to_ascii_upper(best_aa).to_ascii_lowercase()
    } else {
        b'x'
    };
    let cs_state = CS219_AA_PROTOTYPE_STATES[best_aa];

    let mut prior = [0.0f64; CANONICAL_AA_COUNT];
    for (b, &fb) in emp.iter().enumerate() {
        if fb > 0.0 {
            let row = &BLOSUM62_CONDITIONAL_PROBS[b];
            for (g, &p_ab) in prior.iter_mut().zip(row.iter()) {
                *g += fb * f64::from(p_ab);
            }
        }
    }

    let tau = blosum62_pseudocount_tau(neff_m);
    let one_minus_tau = 1.0 - tau;
    let mut post = [0.0f64; CANONICAL_AA_COUNT];
    let mut post_sum = 0.0f64;
    for a in 0..CANONICAL_AA_COUNT {
        let q = one_minus_tau * emp[a] + tau * prior[a];
        post[a] = q;
        post_sum += q;
    }
    let inv = if post_sum > 0.0 { 1.0 / post_sum } else { 1.0 };
    for (dst, &q) in emissions_out.iter_mut().zip(post.iter()) {
        *dst = prob_to_hhm_score(q * inv);
    }
    (consensus_ch, cs_state)
}

#[derive(Default)]
struct ColumnTransitionAccum {
    c_mm: f64,
    c_mi: f64,
    c_md: f64,
    c_im: f64,
    c_ii: f64,
    c_dm: f64,
    c_dd: f64,
    w_ins: f64,
    w_del: f64,
    ins_rows: u32,
    del_rows: u32,
}

fn accumulate_column_transitions(
    col: usize,
    msa: &FlatProjectedMsa,
    weights: &[f64],
) -> ColumnTransitionAccum {
    let len = msa.seq_len();
    let is_last = col + 1 >= len;
    let mut acc = ColumnTransitionAccum::default();

    for (row, &w) in weights.iter().enumerate().take(msa.num_rows) {
        if w <= 0.0 {
            // Strictly gate transition & indel occupancy counters on w_s > 0.0 (`INV-CF-PDB70-SCIENTIFIC-4`).
            continue;
        }
        let Some(span) = msa.row_spans[row] else {
            continue;
        };
        let first_idx = span.first_usize();
        let last_idx = span.last_usize();
        if col < first_idx || col > last_idx {
            continue;
        }

        let base = row * len;
        let is_match = msa.match_matrix[base + col] != MATCH_CODE_GAP;
        let ins_k = msa.ins_counts[base + col];

        if is_match {
            if is_last {
                if ins_k > 0 {
                    acc.c_mi += w;
                    acc.c_im += w;
                    acc.c_ii += w * f64::from(ins_k.saturating_sub(1));
                    acc.w_ins += w;
                    acc.ins_rows = acc.ins_rows.saturating_add(1);
                } else {
                    acc.c_mm += w;
                }
            } else if ins_k > 0 {
                // Plan-7 I->D folding: every active insertion run exits via I->M so P(I->M) + P(I->I) == 1.0
                // and absorbing P(I->I) == 1.0 is structurally impossible.
                acc.c_mi += w;
                acc.c_im += w;
                acc.c_ii += w * f64::from(ins_k.saturating_sub(1));
                acc.w_ins += w;
                acc.ins_rows = acc.ins_rows.saturating_add(1);
            } else if col < last_idx {
                let next_is_match = msa.match_matrix[base + col + 1] != MATCH_CODE_GAP;
                if next_is_match {
                    acc.c_mm += w;
                } else {
                    acc.c_md += w;
                }
            }
        } else if col > first_idx && col < last_idx {
            // Internal Delete state at `col`: transitions directly to D->M or D->D (Plan-7 D->I folding).
            // `col < last_idx <= len - 1` guarantees `col + 1 < len`.
            acc.w_del += w;
            acc.del_rows = acc.del_rows.saturating_add(1);
            let next_is_match = msa.match_matrix[base + col + 1] != MATCH_CODE_GAP;
            if next_is_match {
                acc.c_dm += w;
            } else {
                acc.c_dd += w;
            }
        }
    }
    acc
}

fn finalize_column_transitions(
    acc: &ColumnTransitionAccum,
    neff_m: f64,
    global_neff: f64,
    is_last: bool,
) -> HmmTransitionScores {
    let m_sum = acc.c_mm + acc.c_mi + acc.c_md;
    let (mm, mi, md) = if m_sum > 0.0 {
        (
            prob_to_hhm_score(acc.c_mm / m_sum),
            prob_to_hhm_score(acc.c_mi / m_sum),
            prob_to_hhm_score(acc.c_md / m_sum),
        )
    } else {
        (Some(0), None, None)
    };

    let i_sum = acc.c_im + acc.c_ii;
    let (im, ii, neff_i) = if acc.ins_rows > 0 && acc.w_ins > 0.0 && i_sum > 0.0 {
        let cap_i = f64::from(acc.ins_rows).min(MAX_HHSEARCH_NEFF);
        let eff_i = (1.0 + (global_neff - 1.0) * acc.w_ins).clamp(1.0, cap_i);
        (
            prob_to_hhm_score(acc.c_im / i_sum),
            prob_to_hhm_score(acc.c_ii / i_sum),
            eff_i,
        )
    } else if is_last {
        (Some(0), None, 0.0)
    } else {
        (None, None, 0.0)
    };

    let d_sum = acc.c_dm + acc.c_dd;
    let (dm, dd, neff_d) = if acc.del_rows > 0 && acc.w_del > 0.0 && d_sum > 0.0 {
        let cap_d = f64::from(acc.del_rows).min(MAX_HHSEARCH_NEFF);
        let eff_d = (1.0 + (global_neff - 1.0) * acc.w_del).clamp(1.0, cap_d);
        (
            prob_to_hhm_score(acc.c_dm / d_sum),
            prob_to_hhm_score(acc.c_dd / d_sum),
            eff_d,
        )
    } else {
        (None, None, 0.0)
    };

    HmmTransitionScores {
        trans: [mm, mi, md, im, ii, dm, dd],
        neff_m_milli: neff_to_milli(neff_m),
        neff_i_milli: neff_to_milli(neff_i),
        neff_d_milli: neff_to_milli(neff_d),
    }
}

fn compute_start_transitions(msa: &FlatProjectedMsa, weights: &[f64]) -> [Option<u32>; 7] {
    let len = msa.seq_len();
    if len == 0 {
        return [Some(0), None, None, Some(0), None, Some(0), None];
    }
    let mut c_mm = 0.0f64;
    let mut c_mi = 0.0f64;
    let mut c_im = 0.0f64;
    let mut c_ii = 0.0f64;
    for (row, &w) in weights.iter().enumerate().take(msa.num_rows) {
        if w <= 0.0 {
            continue;
        }
        let lead = msa.leading_ins_counts[row];
        if lead > 0 {
            c_mi += w;
            c_im += w;
            c_ii += w * f64::from(lead.saturating_sub(1));
        } else {
            c_mm += w;
        }
    }
    let m_sum = c_mm + c_mi;
    let (mm, mi) = if m_sum > 0.0 {
        (
            prob_to_hhm_score(c_mm / m_sum),
            prob_to_hhm_score(c_mi / m_sum),
        )
    } else {
        (Some(0), None)
    };
    let i_sum = c_im + c_ii;
    let (im, ii) = if i_sum > 0.0 {
        (
            prob_to_hhm_score(c_im / i_sum),
            prob_to_hhm_score(c_ii / i_sum),
        )
    } else {
        (Some(0), None)
    };
    [mm, mi, None, im, ii, Some(0), None]
}

/// Computes the complete `HHsearch 1.5` profile parameters (`ComputedHmmProfile`) from a
/// `FlatProjectedMsa` in $O(M \cdot L)$ time with zero jagged heap allocations.
#[must_use]
pub(super) fn compute_hmm_profile(msa: &FlatProjectedMsa) -> ComputedHmmProfile {
    let len = msa.seq_len();
    let weights = compute_henikoff_weights(msa);
    let stats = compute_column_empirical_stats(msa, &weights);
    let start_trans = compute_start_transitions(msa, &weights);

    let mut consensus = Vec::with_capacity(len);
    let mut cs219_states = Vec::with_capacity(len);
    let mut emissions = vec![None; len.saturating_mul(CANONICAL_AA_COUNT)];
    let mut transitions = Vec::with_capacity(len);

    for col in 0..len {
        let obs = stats.obs_counts[col];
        let w_i = stats.weight_sums[col];
        let neff_m = if obs <= 1 || w_i <= 0.0 {
            1.0
        } else {
            let cap_m = f64::from(obs).min(MAX_HHSEARCH_NEFF);
            (1.0 + (stats.global_neff - 1.0) * w_i).clamp(1.0, cap_m)
        };

        let em_start = col * CANONICAL_AA_COUNT;
        let (cons_ch, cs_state) = compute_column_emission_consensus_cs219(
            col,
            msa,
            &stats,
            neff_m,
            &mut emissions[em_start..em_start + CANONICAL_AA_COUNT],
        );
        consensus.push(cons_ch);
        cs219_states.push(cs_state);

        let acc = accumulate_column_transitions(col, msa, &weights);
        let trans = finalize_column_transitions(&acc, neff_m, stats.global_neff, col + 1 >= len);
        transitions.push(trans);
    }

    ComputedHmmProfile {
        global_neff: stats.global_neff,
        consensus,
        cs219_states,
        start_trans,
        emissions,
        transitions,
    }
}
