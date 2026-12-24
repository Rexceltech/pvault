//! Axis-5 Non-SEG Leak-Proof Local-Alignment Homology Quarantine & Pairwise CV SW Engine
//! (`INV-TOPO-ZERO-LEAKAGE-1`, `INV-TOPO-V4-NONSEG-QUARANTINE-3`, `INV-TOPO-V4-PAIRWISE-CV-2`).
//!
//! Provides:
//! 1. Flat 1D CSR multi-seed inverted index with unbounded bucket traversal (zero bucket cap,
//!    zero shortlist cap), non-SEG ungapped BLOSUM62 X-drop pre-gate, and hoisted SIMD Pass-1
//!    local Smith–Waterman (`BLOSUM62 -11/-1`, `CompositionBiasMode::Disabled`,
//!    `TargetCompBiasMode::Disabled`, zero multidomain coverage loophole).
//! 2. Exact exhaustive hoisted SIMD Pass-1 SW verification (`find_oracle_match_exhaustive`)
//!    over all indexed oracle sequences with 21-letter `aa_u8` alphabet parity, eliminating
//!    seed-miss and `B/Z/J/U/O -> X` commit-abort traps.
//! 3. Shared canonical symmetric [`HoistedPairwiseQuery`] used by `folds.rs` for exact pairwise
//!    `<30%`-ID SW connected-component fold partitioning and cross-fold leakage verification.

use anyhow::{Result, ensure};
use pvault_core::blosum::BLOSUM62_SCORES;
use pvault_core::search::align_dp::seq_dp::{
    SeqAlignmentOptions, SeqLocalCentroidSpec, align_query_local_sw_centroid,
};
use pvault_core::search::align_dp::{AlignerScratch, LocalSwPass1Profile, StripedLocalSwPssmI16};
use pvault_core::search::stats::{
    CompositionBiasMode, ScoringMode, TargetCompBiasMode, min_raw_score_for_e_value_with_num_seqs,
};
use pvault_core::simd::{SimdVecI32, StripedLocalSwProfileI32, score_striped_local_sw_i32_simd};
use pvault_core::types::Residue;

const FULL_MIN_ALN_LEN: u32 = 40;
const FULL_MIN_PCT_ID: usize = 30;
const NTERM_WINDOW_AA: usize = 70;
const NTERM_MIN_ALN_LEN: u32 = 15;
/// Anti-snowballing N-terminal `70 aa` CV alignment length floor (`INV-TOPO-V5-NTERM-HOMOLOGY-CV-2`).
pub(crate) const NTERM_CV_MIN_ALN_LEN: u32 = 20;
const NTERM_MIN_PCT_ID: usize = 30;
/// Standard `MMseqs2` / BLASTP / `GraphPart` homology-partitioning E-value ceiling (`E <= 1e-3`).
const AXIS5_MAX_EVALUE: f64 = 1.0e-3;

const EXACT_4MER_BUCKETS: usize = 20 * 20 * 20 * 20; // 160,000
const MURPHY10_6MER_BUCKETS: usize = 1_000_000; // 10^6
const EXACT_3MER_BUCKETS: usize = 20 * 20 * 20; // 8,000

const FULL_DIAG_BAND_AA: i32 = 24;
const FULL_EXACT4_MIN_SEP_AA: u32 = 4;
const FULL_MURPHY6_MIN_SEP_AA: u32 = 4;
const NTERM_DIAG_BAND_AA: i32 = 16;
const NTERM_MIN_MULTI_HIT_SEP_AA: u32 = 3;

const UNGAPPED_XDROP: i32 = 16;
const UNGAPPED_MAX_HALF_EXT: usize = 70;
const UNGAPPED_SCORE_EXACT4_SINGLE: i32 = 20;
const UNGAPPED_SCORE_MULTI_HIT: i32 = 15;
const UNGAPPED_SCORE_NTERM_SINGLE: i32 = 18;
const UNGAPPED_SCORE_NTERM_MULTI: i32 = 18;
const SW_PASS1_MIN_SCORE: i32 = 20;
const SW_GAP_OPEN: i32 = -11;
const SW_GAP_EXTEND: i32 = -1;

const SHAPE_4_EXACT: [[usize; 4]; 4] = [
    [0, 1, 2, 3], // 1111 (contiguous)
    [0, 1, 3, 4], // 11011 (1-gap)
    [0, 2, 4, 6], // 1010101 (period-2)
    [0, 3, 6, 9], // 1001001001 (period-3)
];

const SHAPE_6_MURPHY10: [[usize; 6]; 2] = [
    [0, 1, 2, 3, 4, 5], // 111111
    [0, 1, 3, 4, 5, 6], // 110111
];

const SHAPE_3_NTERM: [[usize; 3]; 4] = [
    [0, 1, 2], // 111
    [0, 2, 3], // 1011
    [0, 2, 4], // 10101
    [0, 3, 6], // 1001001
];

/// Returns `true` iff `seq` contains any extended/non-canonical residue (`idx >= 20`, e.g. `B/Z/J/U/O/X`).
#[inline]
#[must_use]
pub fn has_extended_residues(seq: &[Residue]) -> bool {
    seq.iter().any(|r| r.as_usize() >= 20 && *r != Residue::X)
}

/// Canonicalizes `seq` into the exact 21-letter `aa_u8` alphabet (`0..20` canonical, `>= 20 -> X`),
/// guaranteeing byte-exact SW parity with staged `PVTSHD` shards (`INV-TOPO-V4-NONSEG-QUARANTINE-3`).
pub fn canonicalize_aa21_into(seq: &[Residue], out: &mut Vec<Residue>) {
    out.clear();
    out.reserve(seq.len());
    for &r in seq {
        out.push(if r.as_usize() < 20 { r } else { Residue::X });
    }
}

/// Owned variant of [`canonicalize_aa21_into`].
#[must_use]
pub fn canonicalize_aa21(seq: &[Residue]) -> Vec<Residue> {
    let mut out = Vec::with_capacity(seq.len());
    canonicalize_aa21_into(seq, &mut out);
    out
}

/// Canonical 10-letter reduced amino-acid alphabet (Murphy, Wallqvist & Levy 2000):
/// `{L,V,I,M}, {C}, {A}, {G}, {S,T}, {P}, {F,Y,W}, {E,D,N,Q}, {K,R}, {H}`.
#[inline]
const fn murphy10_code(res: Residue) -> Option<usize> {
    match res {
        Residue::L | Residue::V | Residue::I | Residue::M => Some(0),
        Residue::C => Some(1),
        Residue::A => Some(2),
        Residue::G => Some(3),
        Residue::S | Residue::T => Some(4),
        Residue::P => Some(5),
        Residue::F | Residue::Y | Residue::W => Some(6),
        Residue::E | Residue::D | Residue::N | Residue::Q => Some(7),
        Residue::K | Residue::R => Some(8),
        Residue::H => Some(9),
        _ => None,
    }
}

#[inline]
const fn canonical_aa20(res: Residue) -> Option<usize> {
    let idx = res.as_usize();
    if idx < 20 { Some(idx) } else { None }
}

#[inline]
const fn pack_posting(oracle_idx: u32, pos: u32) -> u64 {
    ((oracle_idx as u64) << 32) | (pos as u64)
}

#[inline]
const fn unpack_posting(posting: u64) -> (usize, usize) {
    let oracle_idx = (posting >> 32) as usize;
    let pos = (posting & 0xFFFF_FFFF) as usize;
    (oracle_idx, pos)
}

/// Flat 1D CSR inverted index over overflow-proof `u64` `(oracle_idx: u32, pos: u32)` postings.
#[derive(Clone, Debug, Default)]
struct SeedCsrTable {
    offsets: Vec<u32>,
    postings: Vec<u64>,
}

impl SeedCsrTable {
    fn build<F>(
        num_buckets: usize,
        seq_offsets: &[u32],
        seq_residues: &[Residue],
        max_prefix: Option<usize>,
        mut visit_keys: F,
    ) -> Result<Self>
    where
        F: FnMut(&[Residue], &mut dyn FnMut(usize, usize)),
    {
        let num_oracles = seq_offsets.len().saturating_sub(1);
        ensure!(
            u32::try_from(num_oracles).is_ok(),
            "INV-TOPO-ZERO-LEAKAGE-1: oracle sequence count {num_oracles} exceeds u32::MAX"
        );
        let mut counts = vec![0u32; num_buckets];
        for o_idx in 0..num_oracles {
            let s = seq_offsets[o_idx] as usize;
            let e = seq_offsets[o_idx + 1] as usize;
            let slice = &seq_residues[s..e];
            let sub = max_prefix.map_or(slice, |lim| &slice[..slice.len().min(lim)]);
            visit_keys(sub, &mut |_pos, key| {
                counts[key] = counts[key].saturating_add(1);
            });
        }

        let mut offsets = vec![0u32; num_buckets + 1];
        let mut total = 0u64;
        for (b, &c) in counts.iter().enumerate() {
            total = total
                .checked_add(u64::from(c))
                .ok_or_else(|| anyhow::anyhow!("Axis-5 CSR posting count overflow"))?;
            offsets[b + 1] = u32::try_from(total).map_err(|_| {
                anyhow::anyhow!("Axis-5 CSR total postings {total} exceeds u32::MAX")
            })?;
        }

        let mut cursor = offsets[..num_buckets].to_vec();
        let mut postings = vec![0u64; offsets[num_buckets] as usize];
        for o_idx in 0..num_oracles {
            let o_u32 = u32::try_from(o_idx)?;
            let s = seq_offsets[o_idx] as usize;
            let e = seq_offsets[o_idx + 1] as usize;
            let slice = &seq_residues[s..e];
            let sub = max_prefix.map_or(slice, |lim| &slice[..slice.len().min(lim)]);
            ensure!(
                u32::try_from(sub.len()).is_ok(),
                "INV-TOPO-ZERO-LEAKAGE-1: oracle sequence length {} exceeds u32::MAX",
                sub.len()
            );
            visit_keys(sub, &mut |pos, key| {
                if let Ok(pos_u32) = u32::try_from(pos) {
                    let dst = cursor[key] as usize;
                    postings[dst] = pack_posting(o_u32, pos_u32);
                    cursor[key] += 1;
                }
            });
        }

        Ok(Self { offsets, postings })
    }

    #[inline]
    fn bucket(&self, key: usize) -> &[u64] {
        let s = self.offsets[key] as usize;
        let e = self.offsets[key + 1] as usize;
        &self.postings[s..e]
    }
}

#[inline]
fn exact_4mer_key_at(seq: &[Residue], pos: usize, shape: [usize; 4]) -> Option<usize> {
    if pos + shape[3] >= seq.len() {
        return None;
    }
    let (a, b, c, d) = (
        canonical_aa20(seq[pos + shape[0]])?,
        canonical_aa20(seq[pos + shape[1]])?,
        canonical_aa20(seq[pos + shape[2]])?,
        canonical_aa20(seq[pos + shape[3]])?,
    );
    if a == b && b == c && c == d {
        return None;
    }
    Some(((a * 20 + b) * 20 + c) * 20 + d)
}

#[inline]
fn visit_exact_4mers(seq: &[Residue], shape: [usize; 4], emit: &mut dyn FnMut(usize, usize)) {
    let span = shape[3] + 1;
    if seq.len() < span {
        return;
    }
    for pos in 0..=(seq.len() - span) {
        if let Some(key) = exact_4mer_key_at(seq, pos, shape) {
            emit(pos, key);
        }
    }
}

#[inline]
fn murphy10_6mer_key_at(seq: &[Residue], pos: usize, shape: [usize; 6]) -> Option<usize> {
    if pos + shape[5] >= seq.len() {
        return None;
    }
    let (c0, c1, c2, c3, c4, c5) = (
        murphy10_code(seq[pos + shape[0]])?,
        murphy10_code(seq[pos + shape[1]])?,
        murphy10_code(seq[pos + shape[2]])?,
        murphy10_code(seq[pos + shape[3]])?,
        murphy10_code(seq[pos + shape[4]])?,
        murphy10_code(seq[pos + shape[5]])?,
    );
    if c0 == c1 && c1 == c2 && c2 == c3 && c3 == c4 && c4 == c5 {
        return None;
    }
    Some(((((c0 * 10 + c1) * 10 + c2) * 10 + c3) * 10 + c4) * 10 + c5)
}

#[inline]
fn visit_murphy10_6mers(seq: &[Residue], shape: [usize; 6], emit: &mut dyn FnMut(usize, usize)) {
    let span = shape[5] + 1;
    if seq.len() < span {
        return;
    }
    for pos in 0..=(seq.len() - span) {
        if let Some(key) = murphy10_6mer_key_at(seq, pos, shape) {
            emit(pos, key);
        }
    }
}

#[inline]
const fn is_hydrophobic_run_residue(res: Residue) -> bool {
    matches!(
        res,
        Residue::L | Residue::I | Residue::V | Residue::A | Residue::F | Residue::M
    )
}

/// High-complexity non-hydrophobic-run 4-mer seed filter for N-terminal `70 aa` CV partitioning
/// (`INV-TOPO-V5-NTERM-HOMOLOGY-CV-2`): rejects homopolymers and `{L,I,V,A,F,M}`-only seeds.
#[inline]
fn hc_nterm_4mer_key_at(seq: &[Residue], pos: usize, shape: [usize; 4]) -> Option<usize> {
    if pos + shape[3] >= seq.len() {
        return None;
    }
    let (r0, r1, r2, r3) = (
        seq[pos + shape[0]],
        seq[pos + shape[1]],
        seq[pos + shape[2]],
        seq[pos + shape[3]],
    );
    if is_hydrophobic_run_residue(r0)
        && is_hydrophobic_run_residue(r1)
        && is_hydrophobic_run_residue(r2)
        && is_hydrophobic_run_residue(r3)
    {
        return None;
    }
    let (a, b, c, d) = (
        canonical_aa20(r0)?,
        canonical_aa20(r1)?,
        canonical_aa20(r2)?,
        canonical_aa20(r3)?,
    );
    if a == b && b == c && c == d {
        return None;
    }
    Some(((a * 20 + b) * 20 + c) * 20 + d)
}

#[inline]
fn visit_hc_nterm_4mers(seq: &[Residue], shape: [usize; 4], emit: &mut dyn FnMut(usize, usize)) {
    let span = shape[3] + 1;
    if seq.len() < span {
        return;
    }
    for pos in 0..=(seq.len() - span) {
        if let Some(key) = hc_nterm_4mer_key_at(seq, pos, shape) {
            emit(pos, key);
        }
    }
}

/// High-complexity non-hydrophobic-run 3-mer seed filter for N-terminal `70 aa` CV partitioning
/// (`INV-TOPO-V5-NTERM-HOMOLOGY-CV-2`): rejects homopolymers and `{L,I,V,A,F,M}`-only seeds.
#[inline]
fn hc_nterm_3mer_key_at(seq: &[Residue], pos: usize, shape: [usize; 3]) -> Option<usize> {
    if pos + shape[2] >= seq.len() {
        return None;
    }
    let (r0, r1, r2) = (
        seq[pos + shape[0]],
        seq[pos + shape[1]],
        seq[pos + shape[2]],
    );
    if is_hydrophobic_run_residue(r0)
        && is_hydrophobic_run_residue(r1)
        && is_hydrophobic_run_residue(r2)
    {
        return None;
    }
    let (a, b, c) = (
        canonical_aa20(r0)?,
        canonical_aa20(r1)?,
        canonical_aa20(r2)?,
    );
    if a == b && b == c {
        return None;
    }
    Some((a * 20 + b) * 20 + c)
}

#[inline]
fn visit_hc_nterm_3mers(seq: &[Residue], shape: [usize; 3], emit: &mut dyn FnMut(usize, usize)) {
    let span = shape[2] + 1;
    if seq.len() < span {
        return;
    }
    for pos in 0..=(seq.len() - span) {
        if let Some(key) = hc_nterm_3mer_key_at(seq, pos, shape) {
            emit(pos, key);
        }
    }
}

/// High-complexity Murphy-10 6-mer filter rejecting pure aliphatic/Ala `{L,V,I,M,A}` runs
/// to prevent TM-helix bucket saturation during near-linear `N ≈ 45k` CV graph construction.
#[inline]
fn hc_murphy10_6mer_key_at(seq: &[Residue], pos: usize, shape: [usize; 6]) -> Option<usize> {
    if pos + shape[5] >= seq.len() {
        return None;
    }
    let (c0, c1, c2, c3, c4, c5) = (
        murphy10_code(seq[pos + shape[0]])?,
        murphy10_code(seq[pos + shape[1]])?,
        murphy10_code(seq[pos + shape[2]])?,
        murphy10_code(seq[pos + shape[3]])?,
        murphy10_code(seq[pos + shape[4]])?,
        murphy10_code(seq[pos + shape[5]])?,
    );
    if c0 == c1 && c1 == c2 && c2 == c3 && c3 == c4 && c4 == c5 {
        return None;
    }
    if [c0, c1, c2, c3, c4, c5].iter().all(|&c| c == 0 || c == 2) {
        return None;
    }
    Some(((((c0 * 10 + c1) * 10 + c2) * 10 + c3) * 10 + c4) * 10 + c5)
}

#[inline]
fn visit_hc_murphy10_6mers(seq: &[Residue], shape: [usize; 6], emit: &mut dyn FnMut(usize, usize)) {
    let span = shape[5] + 1;
    if seq.len() < span {
        return;
    }
    for pos in 0..=(seq.len() - span) {
        if let Some(key) = hc_murphy10_6mer_key_at(seq, pos, shape) {
            emit(pos, key);
        }
    }
}

#[inline]
fn exact_3mer_key_at(seq: &[Residue], pos: usize, shape: [usize; 3]) -> Option<usize> {
    if pos + shape[2] >= seq.len() {
        return None;
    }
    let (a, b, c) = (
        canonical_aa20(seq[pos + shape[0]])?,
        canonical_aa20(seq[pos + shape[1]])?,
        canonical_aa20(seq[pos + shape[2]])?,
    );
    if a == b && b == c {
        return None;
    }
    Some((a * 20 + b) * 20 + c)
}

#[inline]
fn visit_exact_3mers(seq: &[Residue], shape: [usize; 3], emit: &mut dyn FnMut(usize, usize)) {
    let span = shape[2] + 1;
    if seq.len() < span {
        return;
    }
    for pos in 0..=(seq.len() - span) {
        if let Some(key) = exact_3mer_key_at(seq, pos, shape) {
            emit(pos, key);
        }
    }
}

/// Fast $O(\text{window})$ non-SEG ungapped BLOSUM62 X-drop diagonal extension around `(q_pos, t_pos)`
/// (`INV-TOPO-V4-NONSEG-QUARANTINE-3`: zero `SEG-20` or composition-bias suppression).
/// Returns `(best_blosum62_score, exact_matches_in_best_segment, best_segment_len)`.
#[inline]
fn ungapped_blosum62_xdrop(
    q: &[Residue],
    t: &[Residue],
    q_pos: usize,
    t_pos: usize,
) -> (i32, u32, u32) {
    if q_pos >= q.len() || t_pos >= t.len() {
        return (0, 0, 0);
    }
    let seed_s = i32::from(BLOSUM62_SCORES[q[q_pos].as_usize()][t[t_pos].as_usize()]);
    let seed_m = u32::from(q[q_pos] == t[t_pos]);

    // Extend right
    let max_r = (q.len() - 1 - q_pos)
        .min(t.len() - 1 - t_pos)
        .min(UNGAPPED_MAX_HALF_EXT);
    let mut cur_r = 0i32;
    let mut best_r = 0i32;
    let mut cur_r_m = 0u32;
    let mut best_r_m = 0u32;
    let mut best_r_len = 0u32;
    for step in 1..=max_r {
        let qa = q[q_pos + step];
        let ta = t[t_pos + step];
        cur_r += i32::from(BLOSUM62_SCORES[qa.as_usize()][ta.as_usize()]);
        cur_r_m += u32::from(qa == ta);
        if cur_r > best_r {
            best_r = cur_r;
            best_r_m = cur_r_m;
            best_r_len = u32::try_from(step).unwrap_or(u32::MAX);
        } else if best_r - cur_r >= UNGAPPED_XDROP {
            break;
        }
    }

    // Extend left
    let max_l = q_pos.min(t_pos).min(UNGAPPED_MAX_HALF_EXT);
    let mut cur_l = 0i32;
    let mut best_l = 0i32;
    let mut cur_l_m = 0u32;
    let mut best_l_m = 0u32;
    let mut best_l_len = 0u32;
    for step in 1..=max_l {
        let qa = q[q_pos - step];
        let ta = t[t_pos - step];
        cur_l += i32::from(BLOSUM62_SCORES[qa.as_usize()][ta.as_usize()]);
        cur_l_m += u32::from(qa == ta);
        if cur_l > best_l {
            best_l = cur_l;
            best_l_m = cur_l_m;
            best_l_len = u32::try_from(step).unwrap_or(u32::MAX);
        } else if best_l - cur_l >= UNGAPPED_XDROP {
            break;
        }
    }

    let score = seed_s + best_l + best_r;
    if score <= 0 {
        (0, 0, 0)
    } else {
        (
            score,
            seed_m + best_l_m + best_r_m,
            1 + best_l_len + best_r_len,
        )
    }
}

#[derive(Copy, Clone, Debug, Default)]
struct DiagTracker {
    gen_stamp: u32,
    sw_checked_gen: u32,
    diag0: i32,
    q_pos0: u32,
    diag1: i32,
    q_pos1: u32,
    used_slots: u8,
    next_evict: u8,
}

impl DiagTracker {
    #[inline]
    fn record_hit(
        &mut self,
        epoch: u32,
        diag: i32,
        q_pos: u32,
        max_diag_delta: u32,
        min_sep: u32,
    ) -> bool {
        if self.gen_stamp != epoch {
            self.gen_stamp = epoch;
            self.diag0 = diag;
            self.q_pos0 = q_pos;
            self.used_slots = 1;
            self.next_evict = 1;
            return false;
        }
        if diag.abs_diff(self.diag0) <= max_diag_delta {
            if q_pos.abs_diff(self.q_pos0) >= min_sep {
                self.diag0 = diag;
                self.q_pos0 = q_pos;
                return true;
            }
            return false;
        }
        if self.used_slots >= 2 && diag.abs_diff(self.diag1) <= max_diag_delta {
            if q_pos.abs_diff(self.q_pos1) >= min_sep {
                self.diag1 = diag;
                self.q_pos1 = q_pos;
                return true;
            }
            return false;
        }
        if self.used_slots < 2 {
            self.diag1 = diag;
            self.q_pos1 = q_pos;
            self.used_slots = 2;
        } else if self.next_evict == 0 {
            self.diag0 = diag;
            self.q_pos0 = q_pos;
            self.next_evict = 1;
        } else {
            self.diag1 = diag;
            self.q_pos1 = q_pos;
            self.next_evict = 0;
        }
        false
    }
}

/// Reusable per-thread workspace for Axis-5 local-alignment homology screening
/// (zero per-candidate heap churn under Rayon).
#[derive(Clone, Debug, Default)]
pub struct LocalHomologScratch {
    diag_state: Vec<DiagTracker>,
    gen_counter: u32,
    shortlist_full: Vec<(i32, u32)>,
    shortlist_nterm: Vec<(i32, u32)>,
    aa21_buf: Vec<Residue>,
    aligner: AlignerScratch,
    striped_h_i32: Vec<SimdVecI32>,
    striped_e_i32: Vec<SimdVecI32>,
    /// Diagnostic counter of seed postings inspected during the most recent query.
    pub last_postings_visited: usize,
    /// Diagnostic counter of exact Smith–Waterman invocations during the most recent query.
    pub last_sw_calls: usize,
    /// Diagnostic counter of full-chain Smith–Waterman invocations during the most recent query.
    pub last_full_sw_calls: usize,
    /// Diagnostic counter of N-terminal 70-aa Smith–Waterman invocations during the most recent query.
    pub last_nterm_sw_calls: usize,
}

impl LocalHomologScratch {
    fn next_gen(&mut self) -> u32 {
        self.gen_counter = self.gen_counter.wrapping_add(1);
        if self.gen_counter == 0 {
            for slot in &mut self.diag_state {
                slot.gen_stamp = 0;
                slot.sw_checked_gen = 0;
            }
            self.gen_counter = 1;
        }
        self.gen_counter
    }

    fn begin_query(&mut self, num_oracles: usize) -> u32 {
        if self.diag_state.len() < num_oracles {
            self.diag_state.resize(num_oracles, DiagTracker::default());
        }
        let epoch = self.next_gen();
        self.shortlist_full.clear();
        self.shortlist_nterm.clear();
        self.last_postings_visited = 0;
        self.last_sw_calls = 0;
        self.last_full_sw_calls = 0;
        self.last_nterm_sw_calls = 0;
        epoch
    }
}

enum HoistedPass1Profile {
    I16(StripedLocalSwPssmI16),
    I32(StripedLocalSwProfileI32),
    None,
}

impl HoistedPass1Profile {
    fn build_nonseg(query: &[Residue]) -> Self {
        if let Some(p16) = StripedLocalSwPssmI16::try_new_uniform_blosum62(query, &[]) {
            Self::I16(p16)
        } else if let Some(p32) = StripedLocalSwProfileI32::try_new_uniform_blosum62(
            query,
            &[],
            SW_GAP_OPEN,
            SW_GAP_EXTEND,
        ) {
            Self::I32(p32)
        } else {
            Self::None
        }
    }

    fn as_ref(&self) -> Option<LocalSwPass1Profile<'_>> {
        match self {
            Self::I16(p) => Some(LocalSwPass1Profile::I16(p)),
            Self::I32(p) => Some(LocalSwPass1Profile::I32(p)),
            Self::None => None,
        }
    }

    /// Direct stack-only AVX2/NEON/SIMD128 Pass-1 score floor check for both `I16` (`<= 1024 aa`)
    /// and `I32` (`1025..=4096 aa`) profiles (zero wrapper overhead on the `>99.9%` of
    /// non-homologous pairs; returns `true` on `i16` saturation or `None` so exact fallback DP
    /// always runs).
    #[inline]
    fn passes_score_floor(
        &self,
        target: &[Residue],
        min_score: i32,
        h_i32: &mut Vec<SimdVecI32>,
        e_i32: &mut Vec<SimdVecI32>,
    ) -> bool {
        match self {
            Self::I16(p) => p.score_target(target).is_none_or(|s| s >= min_score),
            Self::I32(p32) => {
                score_striped_local_sw_i32_simd(p32, target, h_i32, e_i32) >= min_score
            }
            Self::None => true,
        }
    }
}

/// Reusable per-thread scratch buffers for [`HoistedPairwiseQuery::matches_target`].
#[derive(Clone, Debug, Default)]
pub struct PairwiseSwScratch {
    pub aligner: AlignerScratch,
    striped_h_i32: Vec<SimdVecI32>,
    striped_e_i32: Vec<SimdVecI32>,
}

#[inline]
fn build_nonseg_sw_spec(
    min_score: i32,
    pass1_profile: Option<LocalSwPass1Profile<'_>>,
) -> SeqLocalCentroidSpec<'_> {
    SeqLocalCentroidSpec {
        opts: SeqAlignmentOptions {
            min_pct_id: 30,
            min_score,
            comp_bias: CompositionBiasMode::Disabled,
            scoring_mode: ScoringMode::StandardBlosum62,
            centroid_entropy_bins: None,
            precomputed_comp_bias: None,
        },
        pass1_profile,
        target_comp_bias: TargetCompBiasMode::Disabled,
    }
}

/// Computes the canonical Karlin–Altschul `E <= 1e-3` raw BLOSUM62 `-11/-1` score floor for a
/// full-chain query of length `query_len` against a database of `(db_residues, num_seqs)`.
#[inline]
#[must_use]
pub fn full_chain_min_sw_score(query_len: usize, db_residues: u64, num_seqs: u64) -> i32 {
    let q_len_u16 = u16::try_from(query_len).unwrap_or(u16::MAX);
    SW_PASS1_MIN_SCORE.max(min_raw_score_for_e_value_with_num_seqs(
        q_len_u16,
        q_len_u16,
        db_residues.max(1),
        num_seqs.max(1),
        AXIS5_MAX_EVALUE,
    ))
}

/// Computes the canonical Karlin–Altschul `E <= 1e-3` raw BLOSUM62 `-11/-1` score floor for an
/// N-terminal `<= 70 aa` query of length `nterm_len` against `(total_nterm_residues, num_seqs)`.
#[inline]
#[must_use]
pub fn nterm_min_sw_score(nterm_len: usize, total_nterm_residues: u64, num_seqs: u64) -> i32 {
    let q_len_u16 = u16::try_from(nterm_len).unwrap_or(u16::MAX);
    SW_PASS1_MIN_SCORE.max(min_raw_score_for_e_value_with_num_seqs(
        q_len_u16,
        q_len_u16,
        total_nterm_residues.max(1),
        num_seqs.max(1),
        AXIS5_MAX_EVALUE,
    ))
}

/// Evaluates the exact non-SEG full-chain local SW predicate (`aln_len >= 40`, `pct_id >= 30%`,
/// `score >= min_score`; zero `FULL_MIN_SHORTER_COV_PCT` multidomain loophole).
#[inline]
fn eval_full_chain_sw(
    query: &[Residue],
    target: &[Residue],
    spec: SeqLocalCentroidSpec<'_>,
    aligner: &mut AlignerScratch,
) -> Option<(i32, u32, u16)> {
    let hit = align_query_local_sw_centroid(query, target, spec, aligner)?;
    let aln = hit.alignment?;
    let aln_len = aln.aln_len.get();
    let matches = usize::from(aln.matches_1d);
    if aln_len >= FULL_MIN_ALN_LEN && matches * 100 >= FULL_MIN_PCT_ID * (aln_len as usize) {
        Some((hit.score, aln_len, aln.matches_1d))
    } else {
        None
    }
}

/// Evaluates the gated anti-snowballing N-terminal `70 aa` CV local SW predicate
/// (`INV-TOPO-V5-NTERM-HOMOLOGY-CV-2`: `E <= 1e-3`, `aln_len >= 20`, `pct_id >= 30%`,
/// and non-hydrophobic complexity `>= max(6, aln_len / 4)` on both aligned segments so
/// convergent `{L,I,V,A,F,M}` hydrophobic SP h-regions never percolate through transitive DSU).
#[inline]
fn eval_nterm_cv_sw(
    q_n: &[Residue],
    t_n: &[Residue],
    spec: SeqLocalCentroidSpec<'_>,
    aligner: &mut AlignerScratch,
) -> Option<(i32, u32, u16)> {
    let min_n = q_n.len().min(t_n.len());
    if min_n < NTERM_CV_MIN_ALN_LEN as usize {
        return None;
    }
    let hit = align_query_local_sw_centroid(q_n, t_n, spec, aligner)?;
    let aln = hit.alignment?;
    let aln_len = aln.aln_len.get();
    let matches = usize::from(aln.matches_1d);
    if aln_len < NTERM_CV_MIN_ALN_LEN || matches * 100 < NTERM_MIN_PCT_ID * (aln_len as usize) {
        return None;
    }
    let q_s = usize::from(aln.query_span.start().get()).saturating_sub(1);
    let q_e = usize::from(aln.query_span.end().get()).min(q_n.len());
    let t_s = usize::from(aln.target_span.start().get()).saturating_sub(1);
    let t_e = usize::from(aln.target_span.end().get()).min(t_n.len());
    let q_non_hydro = q_n
        .get(q_s..q_e)
        .unwrap_or(&[])
        .iter()
        .filter(|&&r| !is_hydrophobic_run_residue(r))
        .count();
    let t_non_hydro = t_n
        .get(t_s..t_e)
        .unwrap_or(&[])
        .iter()
        .filter(|&&r| !is_hydrophobic_run_residue(r))
        .count();
    let min_non_hydro = 6usize.max((aln_len as usize) / 4);
    if q_non_hydro < min_non_hydro || t_non_hydro < min_non_hydro {
        return None;
    }
    Some((hit.score, aln_len, aln.matches_1d))
}

/// Evaluates the exact non-SEG N-terminal `70 aa` local SW predicate (`aln_len >= 15`,
/// `pct_id >= 30%` over both aligned length and shorter N-term prefix, `score >= min_score`).
#[inline]
fn eval_nterm_sw(
    q_n: &[Residue],
    t_n: &[Residue],
    spec: SeqLocalCentroidSpec<'_>,
    aligner: &mut AlignerScratch,
) -> Option<(i32, u32, u16)> {
    let min_n = q_n.len().min(t_n.len());
    if min_n < NTERM_MIN_ALN_LEN as usize {
        return None;
    }
    let hit = align_query_local_sw_centroid(q_n, t_n, spec, aligner)?;
    let aln = hit.alignment?;
    let aln_len = aln.aln_len.get();
    let matches = usize::from(aln.matches_1d);
    if aln_len >= NTERM_MIN_ALN_LEN
        && matches * 100 >= NTERM_MIN_PCT_ID * (aln_len as usize)
        && matches * 100 >= NTERM_MIN_PCT_ID * min_n
    {
        Some((hit.score, aln_len, aln.matches_1d))
    } else {
        None
    }
}

/// Database statistics feeding canonical symmetric Karlin–Altschul `E <= 1e-3` pairwise CV checks.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PairwiseSwDbStats {
    pub total_residues: u64,
    pub total_nterm_residues: u64,
    pub num_seqs: u64,
}

impl PairwiseSwDbStats {
    /// Computes aggregate database sizes across a slice of sequences.
    #[must_use]
    pub fn from_sequences(seqs: &[&[Residue]]) -> Self {
        let mut total_residues = 0u64;
        let mut total_nterm_residues = 0u64;
        for s in seqs {
            total_residues = total_residues.saturating_add(s.len() as u64);
            total_nterm_residues =
                total_nterm_residues.saturating_add(s.len().min(NTERM_WINDOW_AA) as u64);
        }
        Self {
            total_residues: total_residues.max(1),
            total_nterm_residues: total_nterm_residues.max(1),
            num_seqs: (seqs.len() as u64).max(1),
        }
    }
}

/// Hoisted non-SEG SIMD Pass-1 query profile for exact symmetric pairwise CV SW comparisons
/// (`INV-TOPO-V4-PAIRWISE-CV-2`). Built once per canonically ordered shorter query `i` and
/// evaluated across all targets `j > i` (`L_i <= L_j`).
pub struct HoistedPairwiseQuery<'a> {
    query: &'a [Residue],
    q_n: &'a [Residue],
    full_min_score: i32,
    nterm_min_score: i32,
    full_profile: HoistedPass1Profile,
    nterm_profile: HoistedPass1Profile,
}

impl<'a> HoistedPairwiseQuery<'a> {
    /// Builds hoisted full-chain and N-terminal `70 aa` SIMD Pass-1 profiles for `query`.
    #[must_use]
    pub fn new(query: &'a [Residue], stats: PairwiseSwDbStats) -> Self {
        let q_n = &query[..query.len().min(NTERM_WINDOW_AA)];
        let full_min_score =
            full_chain_min_sw_score(query.len(), stats.total_residues, stats.num_seqs);
        let nterm_min_score =
            nterm_min_sw_score(q_n.len(), stats.total_nterm_residues, stats.num_seqs);
        let full_profile = if query.len() >= FULL_MIN_ALN_LEN as usize {
            HoistedPass1Profile::build_nonseg(query)
        } else {
            HoistedPass1Profile::None
        };
        let nterm_profile = if q_n.len() >= NTERM_MIN_ALN_LEN as usize {
            HoistedPass1Profile::build_nonseg(q_n)
        } else {
            HoistedPass1Profile::None
        };
        Self {
            query,
            q_n,
            full_min_score,
            nterm_min_score,
            full_profile,
            nterm_profile,
        }
    }

    /// Returns `true` iff the hoisted full-chain profile uses 8-lane `StripedLocalSwProfileI32`
    /// (active for `> 1024 aa` queries).
    #[must_use]
    pub const fn uses_i32_simd_full(&self) -> bool {
        matches!(self.full_profile, HoistedPass1Profile::I32(_))
    }

    /// Returns `true` iff `self.query` and `target` (`target.len() >= self.query.len()`) satisfy
    /// the exact non-SEG `>= 30%`-ID (`>= 40 aa` full-chain OR N-term `70 aa`, `E <= 1e-3`) match
    /// predicate.
    #[must_use]
    pub fn matches_target(&self, target: &[Residue], scratch: &mut PairwiseSwScratch) -> bool {
        if self.q_n.len() >= NTERM_MIN_ALN_LEN as usize {
            let t_n = &target[..target.len().min(NTERM_WINDOW_AA)];
            if t_n.len() >= NTERM_MIN_ALN_LEN as usize
                && self.nterm_profile.passes_score_floor(
                    t_n,
                    self.nterm_min_score,
                    &mut scratch.striped_h_i32,
                    &mut scratch.striped_e_i32,
                )
            {
                let spec = build_nonseg_sw_spec(self.nterm_min_score, self.nterm_profile.as_ref());
                if eval_nterm_sw(self.q_n, t_n, spec, &mut scratch.aligner).is_some() {
                    return true;
                }
            }
        }
        if self.query.len() >= FULL_MIN_ALN_LEN as usize
            && target.len() >= FULL_MIN_ALN_LEN as usize
            && self.full_profile.passes_score_floor(
                target,
                self.full_min_score,
                &mut scratch.striped_h_i32,
                &mut scratch.striped_e_i32,
            )
        {
            let spec = build_nonseg_sw_spec(self.full_min_score, self.full_profile.as_ref());
            if eval_full_chain_sw(self.query, target, spec, &mut scratch.aligner).is_some() {
                return true;
            }
        }
        false
    }
}

/// Edge kind discovered by [`PairwiseCvHomologIndex::find_matches_after`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PairwiseCvEdgeKind {
    FullChain = 1,
    GatedNterm = 2,
}

/// Flat 1D CSR multi-seed inverted index powering near-linear `N ≈ 35k–45k` self-homology
/// graph construction & cross-fold zero-leakage verification (`INV-TOPO-V5-NTERM-HOMOLOGY-CV-2`).
///
/// Sequences are stored in canonical order `0..N` (`(seq.len(), seq_hash64, accession)`), so every
/// CSR bucket is monotonically sorted by `canon_pos` and queries only inspect upper-triangular
/// targets `pos_j > pos_i` via `partition_point`. N-terminal `70 aa` seeding strictly forbids raw
/// unmasked `k=5` edges and enforces high-complexity non-hydrophobic-run seeds + diagonal-consistent
/// `BLOSUM62 (-11/-1)` local SW `E <= 1e-3` AND `>= 30%`-ID over `>= 20 aa` aligned.
#[derive(Clone, Debug, Default)]
pub struct PairwiseCvHomologIndex {
    seq_offsets: Vec<u32>,
    seq_residues: Vec<Residue>,
    nterm_offsets: Vec<u32>,
    nterm_residues: Vec<Residue>,
    db_stats: PairwiseSwDbStats,
    exact_4mer: [SeedCsrTable; 4],
    murphy10_6mer: [SeedCsrTable; 2],
    nterm_hc_4mer: [SeedCsrTable; 4],
    nterm_hc_3mer: [SeedCsrTable; 4],
}

impl PairwiseCvHomologIndex {
    /// Builds all 14 flat 1D CSR seed tables over canonically ordered 21-letter sequences.
    pub fn build(canon_seqs_in_order: &[&[Residue]]) -> Result<Self> {
        let num_seqs = canon_seqs_in_order.len();
        if num_seqs == 0 {
            return Ok(Self::default());
        }
        let db_stats = PairwiseSwDbStats::from_sequences(canon_seqs_in_order);
        let total_res_usize: usize = canon_seqs_in_order.iter().map(|s| s.len()).sum();
        let mut seq_offsets = Vec::with_capacity(num_seqs + 1);
        seq_offsets.push(0u32);
        let mut seq_residues = Vec::with_capacity(total_res_usize);
        let mut nterm_offsets = Vec::with_capacity(num_seqs + 1);
        nterm_offsets.push(0u32);
        let mut nterm_residues = Vec::with_capacity(num_seqs.saturating_mul(NTERM_WINDOW_AA));

        for &s in canon_seqs_in_order {
            seq_residues.extend_from_slice(s);
            let end_u32 = u32::try_from(seq_residues.len()).map_err(|_| {
                anyhow::anyhow!("PairwiseCvHomologIndex seq arena exceeds u32::MAX")
            })?;
            seq_offsets.push(end_u32);

            let n_len = s.len().min(NTERM_WINDOW_AA);
            nterm_residues.extend_from_slice(&s[..n_len]);
            let n_end_u32 = u32::try_from(nterm_residues.len()).map_err(|_| {
                anyhow::anyhow!("PairwiseCvHomologIndex nterm arena exceeds u32::MAX")
            })?;
            nterm_offsets.push(n_end_u32);
        }

        let mut exact_4mer: [SeedCsrTable; 4] = Default::default();
        for (idx, shape) in SHAPE_4_EXACT.iter().enumerate() {
            exact_4mer[idx] = SeedCsrTable::build(
                EXACT_4MER_BUCKETS,
                &seq_offsets,
                &seq_residues,
                None,
                |seq, emit| visit_exact_4mers(seq, *shape, emit),
            )?;
        }

        let mut murphy10_6mer: [SeedCsrTable; 2] = Default::default();
        for (idx, shape) in SHAPE_6_MURPHY10.iter().enumerate() {
            murphy10_6mer[idx] = SeedCsrTable::build(
                MURPHY10_6MER_BUCKETS,
                &seq_offsets,
                &seq_residues,
                None,
                |seq, emit| visit_hc_murphy10_6mers(seq, *shape, emit),
            )?;
        }

        let mut nterm_hc_4mer: [SeedCsrTable; 4] = Default::default();
        for (idx, shape) in SHAPE_4_EXACT.iter().enumerate() {
            nterm_hc_4mer[idx] = SeedCsrTable::build(
                EXACT_4MER_BUCKETS,
                &nterm_offsets,
                &nterm_residues,
                None,
                |seq, emit| visit_hc_nterm_4mers(seq, *shape, emit),
            )?;
        }

        let mut nterm_hc_3mer: [SeedCsrTable; 4] = Default::default();
        for (idx, shape) in SHAPE_3_NTERM.iter().enumerate() {
            nterm_hc_3mer[idx] = SeedCsrTable::build(
                EXACT_3MER_BUCKETS,
                &nterm_offsets,
                &nterm_residues,
                None,
                |seq, emit| visit_hc_nterm_3mers(seq, *shape, emit),
            )?;
        }

        Ok(Self {
            seq_offsets,
            seq_residues,
            nterm_offsets,
            nterm_residues,
            db_stats,
            exact_4mer,
            murphy10_6mer,
            nterm_hc_4mer,
            nterm_hc_3mer,
        })
    }

    #[inline]
    #[must_use]
    pub fn num_seqs(&self) -> usize {
        self.seq_offsets.len().saturating_sub(1)
    }

    #[inline]
    fn seq_at(&self, pos: usize) -> &[Residue] {
        let s = self.seq_offsets[pos] as usize;
        let e = self.seq_offsets[pos + 1] as usize;
        &self.seq_residues[s..e]
    }

    #[inline]
    fn nterm_at(&self, pos: usize) -> &[Residue] {
        let s = self.nterm_offsets[pos] as usize;
        let e = self.nterm_offsets[pos + 1] as usize;
        &self.nterm_residues[s..e]
    }

    /// Finds all upper-triangular (`pos_j > pos_i`) full-chain (`>= 40 aa`, `>= 30%`-ID,
    /// `E <= 1e-3`) and anti-snowballing gated N-term `70 aa` (`>= 20 aa`, `>= 30%`-ID,
    /// `E <= 1e-3`) homology matches for `pos_i`, skipping any target for which `skip_target(pos_j)`
    /// returns `true`.
    pub fn find_matches_after<F>(
        &self,
        pos_i: usize,
        mut skip_target: F,
        scratch: &mut LocalHomologScratch,
        out_edges: &mut Vec<(usize, PairwiseCvEdgeKind)>,
    ) where
        F: FnMut(usize) -> bool,
    {
        out_edges.clear();
        let n = self.num_seqs();
        if n < 2 || pos_i + 1 >= n {
            return;
        }
        let query = self.seq_at(pos_i);
        let q_n = self.nterm_at(pos_i);
        let epoch = scratch.begin_query(n);

        // 1. Full-chain indexed shortlist + SIMD SW verification.
        if query.len() >= FULL_MIN_ALN_LEN as usize {
            let min_score = full_chain_min_sw_score(
                query.len(),
                self.db_stats.total_residues,
                self.db_stats.num_seqs,
            );
            self.collect_cv_full_shortlist(
                pos_i,
                query,
                epoch,
                min_score,
                &mut skip_target,
                scratch,
            );
            self.verify_cv_full_shortlist(query, min_score, scratch, out_edges);
        }

        // 2. Anti-snowballing gated N-term 70-aa indexed shortlist + SIMD SW verification.
        if q_n.len() >= NTERM_CV_MIN_ALN_LEN as usize {
            let nterm_min = nterm_min_sw_score(
                q_n.len(),
                self.db_stats.total_nterm_residues,
                self.db_stats.num_seqs,
            );
            let nterm_epoch = scratch.next_gen();
            // Mark targets already matched via full-chain so we never double-emit an edge.
            for &(pos_j, _) in out_edges.iter() {
                scratch.diag_state[pos_j].sw_checked_gen = nterm_epoch;
            }
            self.collect_cv_nterm_shortlist(
                pos_i,
                q_n,
                nterm_epoch,
                nterm_min,
                &mut skip_target,
                scratch,
            );
            self.verify_cv_nterm_shortlist(q_n, nterm_min, scratch, out_edges);
        }
    }

    fn process_cv_bucket<F>(
        &self,
        ctx: &CvBucketScanCtx<'_>,
        bucket: &[u64],
        q_pos: usize,
        skip_target: &mut F,
        scratch: &mut LocalHomologScratch,
    ) where
        F: FnMut(usize) -> bool,
    {
        if bucket.is_empty() {
            return;
        }
        let min_key = ((ctx.pos_i as u64) + 1) << 32;
        let start = bucket.partition_point(|&p| p < min_key);
        if start >= bucket.len() {
            return;
        }
        let (Ok(q_pos_i32), Ok(q_pos_u32)) = (i32::try_from(q_pos), u32::try_from(q_pos)) else {
            return;
        };
        let policy = ctx.policy;
        let max_diag_delta = policy.diag_band.unsigned_abs();

        for &posting in &bucket[start..] {
            let (pos_j, t_pos) = unpack_posting(posting);
            if skip_target(pos_j) {
                continue;
            }
            let slot = &mut scratch.diag_state[pos_j];
            if slot.sw_checked_gen == ctx.epoch {
                continue;
            }
            let Ok(t_pos_i32) = i32::try_from(t_pos) else {
                continue;
            };
            let diag = t_pos_i32.saturating_sub(q_pos_i32);
            let is_sep_multi =
                slot.record_hit(ctx.epoch, diag, q_pos_u32, max_diag_delta, policy.min_sep);

            let (min_ungapped, min_matches) = if is_sep_multi {
                (policy.multi_ungapped_floor, policy.multi_min_matches)
            } else if policy.allow_single_hit {
                (policy.single_ungapped_floor, policy.single_min_matches)
            } else {
                continue;
            };

            let target = if policy.nterm_mode {
                self.nterm_at(pos_j)
            } else {
                self.seq_at(pos_j)
            };
            if !is_sep_multi
                && policy.single_hit_require_5th_match
                && (q_pos + 4 >= ctx.query.len()
                    || t_pos + 4 >= target.len()
                    || ctx.query[q_pos + 4] != target[t_pos + 4])
            {
                continue;
            }
            let (ug_score, ug_matches, ug_len) =
                ungapped_blosum62_xdrop(ctx.query, target, q_pos, t_pos);
            if ug_score >= min_ungapped && ug_matches >= min_matches && ug_matches * 4 >= ug_len {
                slot.sw_checked_gen = ctx.epoch;
                if let Ok(j_u32) = u32::try_from(pos_j) {
                    if policy.nterm_mode {
                        scratch.shortlist_nterm.push((ug_score, j_u32));
                    } else {
                        scratch.shortlist_full.push((ug_score, j_u32));
                    }
                }
            }
        }
    }

    fn collect_cv_full_shortlist<F>(
        &self,
        pos_i: usize,
        query: &[Residue],
        epoch: u32,
        min_sw_score: i32,
        skip_target: &mut F,
        scratch: &mut LocalHomologScratch,
    ) where
        F: FnMut(usize) -> bool,
    {
        let large_db = self.num_seqs() >= 1_000;
        let single_floor = if large_db {
            (min_sw_score * 46 / 100).clamp(UNGAPPED_SCORE_EXACT4_SINGLE, 48)
        } else {
            (min_sw_score * 38 / 100).clamp(UNGAPPED_SCORE_EXACT4_SINGLE, 42)
        };
        let multi_floor = if large_db {
            (min_sw_score * 38 / 100).clamp(UNGAPPED_SCORE_MULTI_HIT, 40)
        } else {
            (min_sw_score * 30 / 100).clamp(UNGAPPED_SCORE_MULTI_HIT, 32)
        };
        let exact4_contig = SeedScanPolicy {
            diag_band: FULL_DIAG_BAND_AA,
            min_sep: FULL_EXACT4_MIN_SEP_AA,
            single_ungapped_floor: single_floor,
            multi_ungapped_floor: multi_floor,
            single_min_matches: if large_db { 5 } else { 4 },
            multi_min_matches: 4,
            allow_single_hit: true,
            single_hit_require_5th_match: large_db,
            nterm_mode: false,
        };
        let exact4_spaced = SeedScanPolicy {
            allow_single_hit: !large_db,
            single_hit_require_5th_match: false,
            single_min_matches: 4,
            ..exact4_contig
        };
        let murphy6 = SeedScanPolicy {
            min_sep: FULL_MURPHY6_MIN_SEP_AA,
            single_min_matches: 6,
            allow_single_hit: false,
            single_hit_require_5th_match: false,
            ..exact4_contig
        };
        let ctx_contig = CvBucketScanCtx {
            pos_i,
            query,
            epoch,
            policy: &exact4_contig,
        };
        let ctx_spaced = CvBucketScanCtx {
            pos_i,
            query,
            epoch,
            policy: &exact4_spaced,
        };
        let ctx_murphy = CvBucketScanCtx {
            pos_i,
            query,
            epoch,
            policy: &murphy6,
        };

        for q_pos in 0..query.len() {
            for (idx, &shape) in SHAPE_4_EXACT.iter().enumerate() {
                if let Some(key) = exact_4mer_key_at(query, q_pos, shape) {
                    let ctx = if idx == 0 { &ctx_contig } else { &ctx_spaced };
                    self.process_cv_bucket(
                        ctx,
                        self.exact_4mer[idx].bucket(key),
                        q_pos,
                        skip_target,
                        scratch,
                    );
                }
            }
            for (idx, &shape) in SHAPE_6_MURPHY10.iter().enumerate() {
                if let Some(key) = hc_murphy10_6mer_key_at(query, q_pos, shape) {
                    self.process_cv_bucket(
                        &ctx_murphy,
                        self.murphy10_6mer[idx].bucket(key),
                        q_pos,
                        skip_target,
                        scratch,
                    );
                }
            }
        }
    }

    fn collect_cv_nterm_shortlist<F>(
        &self,
        pos_i: usize,
        q_n: &[Residue],
        epoch: u32,
        min_sw_score: i32,
        skip_target: &mut F,
        scratch: &mut LocalHomologScratch,
    ) where
        F: FnMut(usize) -> bool,
    {
        let large_db = self.num_seqs() >= 1_000;
        let single_floor = if large_db {
            (min_sw_score * 46 / 100).clamp(UNGAPPED_SCORE_NTERM_SINGLE, 42)
        } else {
            (min_sw_score * 38 / 100).clamp(UNGAPPED_SCORE_NTERM_SINGLE, 34)
        };
        let multi_floor = if large_db {
            (min_sw_score * 38 / 100).clamp(UNGAPPED_SCORE_NTERM_MULTI, 36)
        } else {
            (min_sw_score * 32 / 100).clamp(UNGAPPED_SCORE_NTERM_MULTI, 28)
        };
        let hc3_multi = SeedScanPolicy {
            diag_band: NTERM_DIAG_BAND_AA,
            min_sep: NTERM_MIN_MULTI_HIT_SEP_AA,
            single_ungapped_floor: single_floor,
            multi_ungapped_floor: multi_floor,
            single_min_matches: 4,
            multi_min_matches: 4,
            allow_single_hit: false,
            single_hit_require_5th_match: false,
            nterm_mode: true,
        };
        let hc4_policy = SeedScanPolicy {
            single_min_matches: if large_db { 5 } else { 4 },
            allow_single_hit: true,
            single_hit_require_5th_match: large_db,
            ..hc3_multi
        };
        let hc4_spaced = SeedScanPolicy {
            allow_single_hit: !large_db,
            single_hit_require_5th_match: false,
            ..hc4_policy
        };
        let ctx_hc3 = CvBucketScanCtx {
            pos_i,
            query: q_n,
            epoch,
            policy: &hc3_multi,
        };
        let ctx_hc4 = CvBucketScanCtx {
            pos_i,
            query: q_n,
            epoch,
            policy: &hc4_policy,
        };
        let ctx_hc4_spaced = CvBucketScanCtx {
            pos_i,
            query: q_n,
            epoch,
            policy: &hc4_spaced,
        };

        for q_pos in 0..q_n.len() {
            for (idx, &shape) in SHAPE_3_NTERM.iter().enumerate() {
                if let Some(key) = hc_nterm_3mer_key_at(q_n, q_pos, shape) {
                    self.process_cv_bucket(
                        &ctx_hc3,
                        self.nterm_hc_3mer[idx].bucket(key),
                        q_pos,
                        skip_target,
                        scratch,
                    );
                }
            }
            for (idx, &shape) in SHAPE_4_EXACT.iter().enumerate() {
                if let Some(key) = hc_nterm_4mer_key_at(q_n, q_pos, shape) {
                    let ctx = if idx == 0 { &ctx_hc4 } else { &ctx_hc4_spaced };
                    self.process_cv_bucket(
                        ctx,
                        self.nterm_hc_4mer[idx].bucket(key),
                        q_pos,
                        skip_target,
                        scratch,
                    );
                }
            }
        }
    }

    fn verify_cv_full_shortlist(
        &self,
        query: &[Residue],
        min_score: i32,
        scratch: &mut LocalHomologScratch,
        out_edges: &mut Vec<(usize, PairwiseCvEdgeKind)>,
    ) {
        if scratch.shortlist_full.is_empty() {
            return;
        }
        scratch
            .shortlist_full
            .sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let hoisted = HoistedPass1Profile::build_nonseg(query);
        let spec = build_nonseg_sw_spec(min_score, hoisted.as_ref());
        let mut idx = 0usize;
        while idx < scratch.shortlist_full.len() {
            let pos_j = scratch.shortlist_full[idx].1 as usize;
            idx += 1;
            let target = self.seq_at(pos_j);
            if target.len() < FULL_MIN_ALN_LEN as usize
                || !hoisted.passes_score_floor(
                    target,
                    min_score,
                    &mut scratch.striped_h_i32,
                    &mut scratch.striped_e_i32,
                )
            {
                continue;
            }
            if eval_full_chain_sw(query, target, spec, &mut scratch.aligner).is_some() {
                out_edges.push((pos_j, PairwiseCvEdgeKind::FullChain));
            }
        }
    }

    fn verify_cv_nterm_shortlist(
        &self,
        q_n: &[Residue],
        min_score: i32,
        scratch: &mut LocalHomologScratch,
        out_edges: &mut Vec<(usize, PairwiseCvEdgeKind)>,
    ) {
        if scratch.shortlist_nterm.is_empty() || q_n.len() < NTERM_CV_MIN_ALN_LEN as usize {
            return;
        }
        scratch
            .shortlist_nterm
            .sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let hoisted = HoistedPass1Profile::build_nonseg(q_n);
        let spec = build_nonseg_sw_spec(min_score, hoisted.as_ref());
        let mut idx = 0usize;
        while idx < scratch.shortlist_nterm.len() {
            let pos_j = scratch.shortlist_nterm[idx].1 as usize;
            idx += 1;
            let t_n = self.nterm_at(pos_j);
            if t_n.len() < NTERM_CV_MIN_ALN_LEN as usize
                || !hoisted.passes_score_floor(
                    t_n,
                    min_score,
                    &mut scratch.striped_h_i32,
                    &mut scratch.striped_e_i32,
                )
            {
                continue;
            }
            if eval_nterm_cv_sw(q_n, t_n, spec, &mut scratch.aligner).is_some() {
                out_edges.push((pos_j, PairwiseCvEdgeKind::GatedNterm));
            }
        }
    }
}

/// Flat 1D CSR multi-seed inverted index + exact non-SEG local SW verifier over all quarantined
/// oracle sequences (`INV-TOPO-ZERO-LEAKAGE-1`, `INV-TOPO-V4-NONSEG-QUARANTINE-3`).
#[derive(Clone, Debug, Default)]
pub struct LocalHomologIndex {
    seq_offsets: Vec<u32>,
    seq_residues: Vec<Residue>,
    nterm_offsets: Vec<u32>,
    nterm_residues: Vec<Residue>,
    total_nterm_residues: u64,
    exact_4mer: [SeedCsrTable; 4],
    murphy10_6mer: [SeedCsrTable; 2],
    nterm_3mer: [SeedCsrTable; 4],
}

#[derive(Copy, Clone)]
struct CvBucketScanCtx<'a> {
    pos_i: usize,
    query: &'a [Residue],
    epoch: u32,
    policy: &'a SeedScanPolicy,
}

struct SeedScanPolicy {
    diag_band: i32,
    min_sep: u32,
    single_ungapped_floor: i32,
    multi_ungapped_floor: i32,
    single_min_matches: u32,
    multi_min_matches: u32,
    allow_single_hit: bool,
    single_hit_require_5th_match: bool,
    nterm_mode: bool,
}

/// Structured match diagnostic returned by [`LocalHomologIndex::find_oracle_match`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LocalHomologMatch {
    pub oracle_idx: usize,
    pub score: i32,
    pub aln_len: u32,
    pub matches: u16,
    pub target_len: usize,
    pub is_nterm: bool,
}

impl LocalHomologIndex {
    /// Builds all 10 flat 1D CSR seed tables from a deduplicated oracle sequence CSR arena.
    pub fn build(seq_offsets: Vec<u32>, seq_residues: Vec<Residue>) -> Result<Self> {
        let num_oracles = seq_offsets.len().saturating_sub(1);
        if num_oracles == 0 {
            return Ok(Self::default());
        }

        let mut exact_4mer: [SeedCsrTable; 4] = Default::default();
        for (idx, shape) in SHAPE_4_EXACT.iter().enumerate() {
            exact_4mer[idx] = SeedCsrTable::build(
                EXACT_4MER_BUCKETS,
                &seq_offsets,
                &seq_residues,
                None,
                |seq, emit| visit_exact_4mers(seq, *shape, emit),
            )?;
        }

        let mut murphy10_6mer: [SeedCsrTable; 2] = Default::default();
        for (idx, shape) in SHAPE_6_MURPHY10.iter().enumerate() {
            murphy10_6mer[idx] = SeedCsrTable::build(
                MURPHY10_6MER_BUCKETS,
                &seq_offsets,
                &seq_residues,
                None,
                |seq, emit| visit_murphy10_6mers(seq, *shape, emit),
            )?;
        }

        let mut nterm_3mer: [SeedCsrTable; 4] = Default::default();
        for (idx, shape) in SHAPE_3_NTERM.iter().enumerate() {
            nterm_3mer[idx] = SeedCsrTable::build(
                EXACT_3MER_BUCKETS,
                &seq_offsets,
                &seq_residues,
                Some(NTERM_WINDOW_AA),
                |seq, emit| visit_exact_3mers(seq, *shape, emit),
            )?;
        }

        let mut total_nterm_residues = 0u64;
        let mut nterm_offsets = Vec::with_capacity(num_oracles + 1);
        nterm_offsets.push(0u32);
        let mut nterm_residues = Vec::with_capacity(num_oracles.saturating_mul(NTERM_WINDOW_AA));
        for o_idx in 0..num_oracles {
            let s = seq_offsets[o_idx] as usize;
            let e = seq_offsets[o_idx + 1] as usize;
            let n_len = (e - s).min(NTERM_WINDOW_AA);
            nterm_residues.extend_from_slice(&seq_residues[s..(s + n_len)]);
            nterm_offsets.push(u32::try_from(nterm_residues.len()).unwrap_or(u32::MAX));
            total_nterm_residues = total_nterm_residues.saturating_add(n_len as u64);
        }

        Ok(Self {
            seq_offsets,
            seq_residues,
            nterm_offsets,
            nterm_residues,
            total_nterm_residues,
            exact_4mer,
            murphy10_6mer,
            nterm_3mer,
        })
    }

    /// Number of unique quarantined oracle sequences indexed.
    #[inline]
    #[must_use]
    pub fn num_oracles(&self) -> usize {
        self.seq_offsets.len().saturating_sub(1)
    }

    #[inline]
    fn oracle_seq(&self, oracle_idx: usize) -> &[Residue] {
        let s = self.seq_offsets[oracle_idx] as usize;
        let e = self.seq_offsets[oracle_idx + 1] as usize;
        &self.seq_residues[s..e]
    }

    #[inline]
    fn oracle_nterm_seq(&self, oracle_idx: usize) -> &[Residue] {
        let s = self.nterm_offsets[oracle_idx] as usize;
        let e = self.nterm_offsets[oracle_idx + 1] as usize;
        &self.nterm_residues[s..e]
    }

    #[inline]
    fn full_chain_min_sw_score(&self, query_len: usize) -> i32 {
        full_chain_min_sw_score(
            query_len,
            self.seq_residues.len() as u64,
            self.num_oracles() as u64,
        )
    }

    #[inline]
    fn nterm_min_sw_score(&self, nterm_len: usize) -> i32 {
        nterm_min_sw_score(
            nterm_len,
            self.total_nterm_residues.max(1),
            self.num_oracles() as u64,
        )
    }

    /// Returns `true` iff `query` matches ANY indexed oracle via the fast non-SEG seeded index
    /// (with 21-letter `aa_u8` alphabet parity).
    #[must_use]
    pub fn matches_any_oracle(&self, query: &[Residue], scratch: &mut LocalHomologScratch) -> bool {
        self.find_oracle_match(query, scratch).is_some()
    }

    /// Returns the first non-SEG Axis-5 oracle match for `query` (checking both raw and
    /// 21-letter `aa_u8`-canonicalized forms when extended residues exist).
    #[must_use]
    pub fn find_oracle_match(
        &self,
        query: &[Residue],
        scratch: &mut LocalHomologScratch,
    ) -> Option<LocalHomologMatch> {
        if let Some(m) = self.find_oracle_match_single(query, scratch) {
            return Some(m);
        }
        if has_extended_residues(query) {
            let mut aa21 = std::mem::take(&mut scratch.aa21_buf);
            canonicalize_aa21_into(query, &mut aa21);
            let res = self.find_oracle_match_single(&aa21, scratch);
            scratch.aa21_buf = aa21;
            return res;
        }
        None
    }

    fn find_oracle_match_single(
        &self,
        query: &[Residue],
        scratch: &mut LocalHomologScratch,
    ) -> Option<LocalHomologMatch> {
        let num_oracles = self.num_oracles();
        if num_oracles == 0 || query.len() < 3 {
            return None;
        }
        let epoch = scratch.begin_query(num_oracles);

        // 1. Full-chain seed scan (unbounded buckets, unbounded shortlist, non-SEG SW).
        if query.len() >= 4 {
            let min_score = self.full_chain_min_sw_score(query.len());
            self.collect_full_chain_shortlist(query, epoch, min_score, scratch);
            if let Some(m) = self.verify_full_chain_shortlist(query, min_score, scratch) {
                return Some(m);
            }
        }

        // 2. N-terminal 70-aa seed scan.
        let q_n = &query[..query.len().min(NTERM_WINDOW_AA)];
        if q_n.len() < NTERM_MIN_ALN_LEN as usize {
            return None;
        }
        let nterm_min_score = self.nterm_min_sw_score(q_n.len());
        let nterm_epoch = scratch.next_gen();
        self.collect_nterm_shortlist(q_n, nterm_epoch, nterm_min_score, scratch);
        self.verify_nterm_shortlist(q_n, nterm_min_score, scratch)
    }

    /// Exact exhaustive hoisted SIMD Pass-1 local Smith–Waterman sweep over ALL indexed oracle
    /// sequences (zero seeding, zero bucket caps, zero SEG-20, zero coverage loophole, plus
    /// 21-letter `aa_u8` alphabet parity; `INV-TOPO-V4-NONSEG-QUARANTINE-3`).
    #[must_use]
    pub fn find_oracle_match_exhaustive(
        &self,
        query: &[Residue],
        scratch: &mut LocalHomologScratch,
    ) -> Option<LocalHomologMatch> {
        if let Some(m) = self.find_oracle_match_exhaustive_single(query, scratch) {
            return Some(m);
        }
        if has_extended_residues(query) {
            let mut aa21 = std::mem::take(&mut scratch.aa21_buf);
            canonicalize_aa21_into(query, &mut aa21);
            let res = self.find_oracle_match_exhaustive_single(&aa21, scratch);
            scratch.aa21_buf = aa21;
            return res;
        }
        None
    }

    fn find_oracle_match_exhaustive_single(
        &self,
        query: &[Residue],
        scratch: &mut LocalHomologScratch,
    ) -> Option<LocalHomologMatch> {
        let num_oracles = self.num_oracles();
        if num_oracles == 0 || query.len() < NTERM_MIN_ALN_LEN as usize {
            return None;
        }
        // Check L3-resident N-terminal 70-aa slices first (~30x faster per pair).
        let q_n = &query[..query.len().min(NTERM_WINDOW_AA)];
        if q_n.len() >= NTERM_MIN_ALN_LEN as usize {
            let nterm_min = self.nterm_min_sw_score(q_n.len());
            let hoisted_n = HoistedPass1Profile::build_nonseg(q_n);
            let spec_n = build_nonseg_sw_spec(nterm_min, hoisted_n.as_ref());
            for o_idx in 0..num_oracles {
                let t_n = self.oracle_nterm_seq(o_idx);
                if t_n.len() < NTERM_MIN_ALN_LEN as usize
                    || !hoisted_n.passes_score_floor(
                        t_n,
                        nterm_min,
                        &mut scratch.striped_h_i32,
                        &mut scratch.striped_e_i32,
                    )
                {
                    continue;
                }
                if let Some((score, aln_len, matches)) =
                    eval_nterm_sw(q_n, t_n, spec_n, &mut scratch.aligner)
                {
                    return Some(LocalHomologMatch {
                        oracle_idx: o_idx,
                        score,
                        aln_len,
                        matches,
                        target_len: t_n.len(),
                        is_nterm: true,
                    });
                }
            }
        }
        if query.len() >= FULL_MIN_ALN_LEN as usize {
            let min_score = self.full_chain_min_sw_score(query.len());
            let hoisted = HoistedPass1Profile::build_nonseg(query);
            let spec = build_nonseg_sw_spec(min_score, hoisted.as_ref());
            for o_idx in 0..num_oracles {
                let target = self.oracle_seq(o_idx);
                if target.len() < FULL_MIN_ALN_LEN as usize
                    || !hoisted.passes_score_floor(
                        target,
                        min_score,
                        &mut scratch.striped_h_i32,
                        &mut scratch.striped_e_i32,
                    )
                {
                    continue;
                }
                if let Some((score, aln_len, matches)) =
                    eval_full_chain_sw(query, target, spec, &mut scratch.aligner)
                {
                    return Some(LocalHomologMatch {
                        oracle_idx: o_idx,
                        score,
                        aln_len,
                        matches,
                        target_len: target.len(),
                        is_nterm: false,
                    });
                }
            }
        }
        None
    }

    fn process_bucket(
        &self,
        bucket: &[u64],
        query: &[Residue],
        q_pos: usize,
        epoch: u32,
        policy: &SeedScanPolicy,
        scratch: &mut LocalHomologScratch,
    ) {
        if bucket.is_empty() {
            return;
        }
        let (Ok(q_pos_i32), Ok(q_pos_u32)) = (i32::try_from(q_pos), u32::try_from(q_pos)) else {
            return;
        };
        let max_diag_delta = policy.diag_band.unsigned_abs();

        for &posting in bucket {
            scratch.last_postings_visited += 1;
            let (o_idx, t_pos) = unpack_posting(posting);
            let slot = &mut scratch.diag_state[o_idx];
            if slot.sw_checked_gen == epoch {
                continue;
            }
            let Ok(t_pos_i32) = i32::try_from(t_pos) else {
                continue;
            };
            let diag = t_pos_i32.saturating_sub(q_pos_i32);
            let is_sep_multi =
                slot.record_hit(epoch, diag, q_pos_u32, max_diag_delta, policy.min_sep);

            let (min_ungapped, min_matches) = if is_sep_multi {
                (policy.multi_ungapped_floor, policy.multi_min_matches)
            } else if policy.allow_single_hit {
                (policy.single_ungapped_floor, policy.single_min_matches)
            } else {
                continue;
            };

            let target_full = self.oracle_seq(o_idx);
            let target = if policy.nterm_mode {
                &target_full[..target_full.len().min(NTERM_WINDOW_AA)]
            } else {
                target_full
            };
            if !is_sep_multi
                && policy.single_hit_require_5th_match
                && (q_pos + 4 >= query.len()
                    || t_pos + 4 >= target.len()
                    || query[q_pos + 4] != target[t_pos + 4])
            {
                continue;
            }
            let (ug_score, ug_matches, ug_len) =
                ungapped_blosum62_xdrop(query, target, q_pos, t_pos);
            if ug_score >= min_ungapped && ug_matches >= min_matches && ug_matches * 4 >= ug_len {
                slot.sw_checked_gen = epoch;
                if let Ok(o_u32) = u32::try_from(o_idx) {
                    if policy.nterm_mode {
                        scratch.shortlist_nterm.push((ug_score, o_u32));
                    } else {
                        scratch.shortlist_full.push((ug_score, o_u32));
                    }
                }
            }
        }
    }

    fn collect_full_chain_shortlist(
        &self,
        query: &[Residue],
        epoch: u32,
        min_sw_score: i32,
        scratch: &mut LocalHomologScratch,
    ) {
        let large_db = self.num_oracles() >= 1_000;
        let single_floor = if large_db {
            (min_sw_score * 46 / 100).clamp(UNGAPPED_SCORE_EXACT4_SINGLE, 48)
        } else {
            (min_sw_score * 38 / 100).clamp(UNGAPPED_SCORE_EXACT4_SINGLE, 42)
        };
        let multi_floor = if large_db {
            (min_sw_score * 38 / 100).clamp(UNGAPPED_SCORE_MULTI_HIT, 40)
        } else {
            (min_sw_score * 30 / 100).clamp(UNGAPPED_SCORE_MULTI_HIT, 32)
        };
        let exact4_contig_policy = SeedScanPolicy {
            diag_band: FULL_DIAG_BAND_AA,
            min_sep: FULL_EXACT4_MIN_SEP_AA,
            single_ungapped_floor: single_floor,
            multi_ungapped_floor: multi_floor,
            single_min_matches: if large_db { 5 } else { 4 },
            multi_min_matches: 4,
            allow_single_hit: true,
            single_hit_require_5th_match: large_db,
            nterm_mode: false,
        };
        let exact4_spaced_policy = SeedScanPolicy {
            diag_band: FULL_DIAG_BAND_AA,
            min_sep: FULL_EXACT4_MIN_SEP_AA,
            single_ungapped_floor: single_floor,
            multi_ungapped_floor: multi_floor,
            single_min_matches: 4,
            multi_min_matches: 4,
            allow_single_hit: !large_db,
            single_hit_require_5th_match: false,
            nterm_mode: false,
        };
        let murphy6_policy = SeedScanPolicy {
            diag_band: FULL_DIAG_BAND_AA,
            min_sep: FULL_MURPHY6_MIN_SEP_AA,
            single_ungapped_floor: single_floor,
            multi_ungapped_floor: multi_floor,
            single_min_matches: 6,
            multi_min_matches: 4,
            allow_single_hit: false,
            single_hit_require_5th_match: false,
            nterm_mode: false,
        };
        for q_pos in 0..query.len() {
            for (idx, &shape) in SHAPE_4_EXACT.iter().enumerate() {
                if let Some(key) = exact_4mer_key_at(query, q_pos, shape) {
                    let policy = if idx == 0 {
                        &exact4_contig_policy
                    } else {
                        &exact4_spaced_policy
                    };
                    self.process_bucket(
                        self.exact_4mer[idx].bucket(key),
                        query,
                        q_pos,
                        epoch,
                        policy,
                        scratch,
                    );
                }
            }
            for (idx, &shape) in SHAPE_6_MURPHY10.iter().enumerate() {
                if let Some(key) = murphy10_6mer_key_at(query, q_pos, shape) {
                    self.process_bucket(
                        self.murphy10_6mer[idx].bucket(key),
                        query,
                        q_pos,
                        epoch,
                        &murphy6_policy,
                        scratch,
                    );
                }
            }
        }
    }

    fn collect_nterm_shortlist(
        &self,
        q_n: &[Residue],
        epoch: u32,
        min_sw_score: i32,
        scratch: &mut LocalHomologScratch,
    ) {
        let large_db = self.num_oracles() >= 1_000;
        let single_floor = if large_db {
            (min_sw_score * 46 / 100).clamp(UNGAPPED_SCORE_NTERM_SINGLE, 40)
        } else {
            (min_sw_score * 38 / 100).clamp(UNGAPPED_SCORE_NTERM_SINGLE, 34)
        };
        let multi_floor = if large_db {
            (min_sw_score * 38 / 100).clamp(UNGAPPED_SCORE_NTERM_MULTI, 34)
        } else {
            (min_sw_score * 32 / 100).clamp(UNGAPPED_SCORE_NTERM_MULTI, 28)
        };
        let multi_policy = SeedScanPolicy {
            diag_band: NTERM_DIAG_BAND_AA,
            min_sep: NTERM_MIN_MULTI_HIT_SEP_AA,
            single_ungapped_floor: single_floor,
            multi_ungapped_floor: multi_floor,
            single_min_matches: 4,
            multi_min_matches: 4,
            allow_single_hit: false,
            single_hit_require_5th_match: false,
            nterm_mode: true,
        };
        let single_4mer_policy = SeedScanPolicy {
            diag_band: NTERM_DIAG_BAND_AA,
            min_sep: NTERM_MIN_MULTI_HIT_SEP_AA,
            single_ungapped_floor: single_floor,
            multi_ungapped_floor: multi_floor,
            single_min_matches: if large_db { 5 } else { 4 },
            multi_min_matches: 4,
            allow_single_hit: true,
            single_hit_require_5th_match: large_db,
            nterm_mode: true,
        };
        let table0 = &self.exact_4mer[0];
        for q_pos in 0..q_n.len() {
            for (idx, &shape) in SHAPE_3_NTERM.iter().enumerate() {
                if let Some(key) = exact_3mer_key_at(q_n, q_pos, shape) {
                    self.process_bucket(
                        self.nterm_3mer[idx].bucket(key),
                        q_n,
                        q_pos,
                        epoch,
                        &multi_policy,
                        scratch,
                    );
                }
            }
            if let Some(key) = exact_4mer_key_at(q_n, q_pos, SHAPE_4_EXACT[0]) {
                let bucket = table0.bucket(key);
                for &posting in bucket {
                    let (_, t_pos) = unpack_posting(posting);
                    if t_pos < NTERM_WINDOW_AA {
                        self.process_bucket(
                            &[posting],
                            q_n,
                            q_pos,
                            epoch,
                            &single_4mer_policy,
                            scratch,
                        );
                    }
                }
            }
        }
    }

    fn verify_full_chain_shortlist(
        &self,
        query: &[Residue],
        min_score: i32,
        scratch: &mut LocalHomologScratch,
    ) -> Option<LocalHomologMatch> {
        if scratch.shortlist_full.is_empty() {
            return None;
        }
        scratch
            .shortlist_full
            .sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let hoisted = HoistedPass1Profile::build_nonseg(query);
        let spec = build_nonseg_sw_spec(min_score, hoisted.as_ref());
        let mut idx = 0usize;
        while idx < scratch.shortlist_full.len() {
            let o_idx = scratch.shortlist_full[idx].1 as usize;
            idx += 1;
            scratch.last_sw_calls += 1;
            scratch.last_full_sw_calls += 1;
            let target = self.oracle_seq(o_idx);
            if !hoisted.passes_score_floor(
                target,
                min_score,
                &mut scratch.striped_h_i32,
                &mut scratch.striped_e_i32,
            ) {
                continue;
            }
            if let Some((score, aln_len, matches)) =
                eval_full_chain_sw(query, target, spec, &mut scratch.aligner)
            {
                return Some(LocalHomologMatch {
                    oracle_idx: o_idx,
                    score,
                    aln_len,
                    matches,
                    target_len: target.len(),
                    is_nterm: false,
                });
            }
        }
        None
    }

    fn verify_nterm_shortlist(
        &self,
        q_n: &[Residue],
        min_score: i32,
        scratch: &mut LocalHomologScratch,
    ) -> Option<LocalHomologMatch> {
        if scratch.shortlist_nterm.is_empty() || q_n.len() < NTERM_MIN_ALN_LEN as usize {
            return None;
        }
        scratch
            .shortlist_nterm
            .sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let hoisted = HoistedPass1Profile::build_nonseg(q_n);
        let spec = build_nonseg_sw_spec(min_score, hoisted.as_ref());
        let mut idx = 0usize;
        while idx < scratch.shortlist_nterm.len() {
            let o_idx = scratch.shortlist_nterm[idx].1 as usize;
            idx += 1;
            scratch.last_sw_calls += 1;
            scratch.last_nterm_sw_calls += 1;
            let t_n = self.oracle_nterm_seq(o_idx);
            if !hoisted.passes_score_floor(
                t_n,
                min_score,
                &mut scratch.striped_h_i32,
                &mut scratch.striped_e_i32,
            ) {
                continue;
            }
            if let Some((score, aln_len, matches)) =
                eval_nterm_sw(q_n, t_n, spec, &mut scratch.aligner)
            {
                return Some(LocalHomologMatch {
                    oracle_idx: o_idx,
                    score,
                    aln_len,
                    matches,
                    target_len: t_n.len(),
                    is_nterm: true,
                });
            }
        }
        None
    }
}
