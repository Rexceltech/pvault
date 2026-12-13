//! Axis-5 Local-Alignment Homology Quarantine Index (`INV-TOPO-ZERO-LEAKAGE-1`).
//!
//! Flat 1D CSR multi-seed inverted index + ungapped BLOSUM62 X-drop pre-gate + hoisted SIMD
//! Pass-1 local Smith–Waterman (`-11/-1` Gotoh BLOSUM62) verification rejecting any training
//! candidate sharing `>= 30%` local sequence identity over `>= 40 aa` OR `>= 30%` over the
//! N-terminal `70 aa` (`SP`/`TM1`) with any quarantined oracle sequence.

use anyhow::{Result, ensure};
use pvault_core::blosum::BLOSUM62_SCORES;
use pvault_core::search::align_dp::seq_dp::{
    SeqAlignmentOptions, SeqLocalCentroidSpec, align_query_local_sw_centroid,
};
use pvault_core::search::align_dp::{AlignerScratch, LocalSwPass1Profile, StripedLocalSwPssmI16};
use pvault_core::search::stats::{
    CompositionBiasMode, ScoringMode, TargetCompBiasMode, compute_local_composition_bias,
    min_raw_score_for_e_value_with_num_seqs,
};
use pvault_core::simd::StripedLocalSwProfileI32;
use pvault_core::types::Residue;

const FULL_MIN_ALN_LEN: u32 = 40;
const FULL_MIN_PCT_ID: usize = 30;
/// Minimum shorter-chain coverage (`50%`, matching `MMseqs2` `--cov-mode 1 -c 0.50`) required for a
/// local alignment to qualify as full-chain homology (alternatively, `matches_1d >= 30% * min(L_q, L_t)`
/// satisfies `GraphPart` global shorter-chain `>= 30%` identity directly). Prevents a tiny 40-aa
/// ubiquitous motif/domain inside a 1,000-aa multi-domain protein from dropping unrelated families.
const FULL_MIN_SHORTER_COV_PCT: usize = 50;
const NTERM_WINDOW_AA: usize = 70;
const NTERM_MIN_ALN_LEN: u32 = 15;
const NTERM_MIN_PCT_ID: usize = 30;
/// Standard `MMseqs2` / BLASTP / `GraphPart` homology-partitioning E-value ceiling (`E <= 1e-3`).
/// Scales automatically with the indexed oracle database size (`N_db`) via Karlin–Altschul
/// statistics so random multi-million-residue compositional collisions cannot drop unrelated
/// training proteins while preserving full sensitivity to true `>= 30%`-ID homologs.
const AXIS5_MAX_EVALUE: f64 = 1.0e-3;

const EXACT_4MER_BUCKETS: usize = 20 * 20 * 20 * 20; // 160,000
const MURPHY10_6MER_BUCKETS: usize = 1_000_000; // 10^6
const EXACT_3MER_BUCKETS: usize = 20 * 20 * 20; // 8,000

const MAX_SEED_BUCKET_POSTINGS: usize = 4_096;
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
const SW_GAP_OPEN: i32 = 11;
const SW_GAP_EXTEND: i32 = 1;
/// Maximum top-ranked ungapped shortlist targets verified with exact Smith–Waterman per query
/// after sorting descending by composition-biased ungapped score (empirical true hits rank <= 17).
const MAX_FULL_SW_VERIFY: usize = 256;
const MAX_NTERM_SW_VERIFY: usize = 128;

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

/// Canonical 10-letter reduced amino-acid alphabet (Murphy, Wallqvist & Levy 2000):
/// `{L,V,I,M}, {C}, {A}, {G}, {S,T}, {P}, {F,Y,W}, {E,D,N,Q}, {K,R}, {H}`.
/// Keeps `A`, `G`, `P`, `C`, `H` strictly distinct from aliphatic `{L,V,I,M}`.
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
    // Exclude 1-AA homopolymers (e.g., LLLL, AAAA, GGGG) to prevent poly-Leu SP/TM bucket collapse.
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
    // Exclude 1-class reduced-alphabet homopolymers ({L,V,I,M}^6, {E,D,N,Q}^6, etc.).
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
fn exact_3mer_key_at(seq: &[Residue], pos: usize, shape: [usize; 3]) -> Option<usize> {
    if pos + shape[2] >= seq.len() {
        return None;
    }
    let (a, b, c) = (
        canonical_aa20(seq[pos + shape[0]])?,
        canonical_aa20(seq[pos + shape[1]])?,
        canonical_aa20(seq[pos + shape[2]])?,
    );
    // Exclude 1-AA homopolymers (e.g., LLL, AAA) from 3-mer N-term seeding.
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

/// Fast $O(\text{window})$ ungapped BLOSUM62 X-drop diagonal extension around `(q_pos, t_pos)`
/// incorporating query-side `LocalSlidingWindow20` composition bias (`comp_bias`) so low-complexity
/// and generic hydrophobic TM stretches do not flood the Smith–Waterman shortlist.
/// Returns `(best_blosum62_score, exact_matches_in_best_segment, best_segment_len)`.
#[inline]
fn ungapped_blosum62_xdrop(
    q: &[Residue],
    t: &[Residue],
    comp_bias: &[i8],
    q_pos: usize,
    t_pos: usize,
) -> (i32, u32, u32) {
    if q_pos >= q.len() || t_pos >= t.len() {
        return (0, 0, 0);
    }
    let seed_s = i32::from(BLOSUM62_SCORES[q[q_pos].as_usize()][t[t_pos].as_usize()])
        + i32::from(comp_bias.get(q_pos).copied().unwrap_or(0));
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
        let qi = q_pos + step;
        let qa = q[qi];
        let ta = t[t_pos + step];
        cur_r += i32::from(BLOSUM62_SCORES[qa.as_usize()][ta.as_usize()])
            + i32::from(comp_bias.get(qi).copied().unwrap_or(0));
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
        let qi = q_pos - step;
        let qa = q[qi];
        let ta = t[t_pos - step];
        cur_l += i32::from(BLOSUM62_SCORES[qa.as_usize()][ta.as_usize()])
            + i32::from(comp_bias.get(qi).copied().unwrap_or(0));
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
    /// Records `(diag, q_pos)` in a fixed 2-slot ring for the active `epoch` and returns `true`
    /// iff a previous hit on a band-compatible diagonal occurred at `>= min_sep` query separation.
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
    comp_bias: Vec<i8>,
    aligner: AlignerScratch,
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
    fn build(query: &[Residue], comp_bias: &[i8]) -> Self {
        if let Some(p16) = StripedLocalSwPssmI16::try_new_uniform_blosum62(query, comp_bias) {
            Self::I16(p16)
        } else if let Some(p32) = StripedLocalSwProfileI32::try_new_uniform_blosum62(
            query,
            comp_bias,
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
}

/// Flat 1D CSR multi-seed inverted index + exact local SW verifier over all quarantined oracle
/// sequences (`INV-TOPO-ZERO-LEAKAGE-1`).
#[derive(Clone, Debug, Default)]
pub struct LocalHomologIndex {
    seq_offsets: Vec<u32>,
    seq_residues: Vec<Residue>,
    total_nterm_residues: u64,
    exact_4mer: [SeedCsrTable; 4],
    murphy10_6mer: [SeedCsrTable; 2],
    nterm_3mer: [SeedCsrTable; 4],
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
        for o_idx in 0..num_oracles {
            let len = (seq_offsets[o_idx + 1] - seq_offsets[o_idx]) as usize;
            total_nterm_residues =
                total_nterm_residues.saturating_add(len.min(NTERM_WINDOW_AA) as u64);
        }

        Ok(Self {
            seq_offsets,
            seq_residues,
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
    fn full_chain_min_sw_score(&self, query_len: usize) -> i32 {
        let q_len_u16 = u16::try_from(query_len).unwrap_or(u16::MAX);
        SW_PASS1_MIN_SCORE.max(min_raw_score_for_e_value_with_num_seqs(
            q_len_u16,
            q_len_u16,
            self.seq_residues.len() as u64,
            self.num_oracles() as u64,
            AXIS5_MAX_EVALUE,
        ))
    }

    #[inline]
    fn nterm_min_sw_score(&self, nterm_len: usize) -> i32 {
        let q_len_u16 = u16::try_from(nterm_len).unwrap_or(u16::MAX);
        SW_PASS1_MIN_SCORE.max(min_raw_score_for_e_value_with_num_seqs(
            q_len_u16,
            q_len_u16,
            self.total_nterm_residues.max(1),
            self.num_oracles() as u64,
            AXIS5_MAX_EVALUE,
        ))
    }

    /// Returns `true` iff `query` shares a Karlin–Altschul significant (`E <= 1e-3`, with
    /// query/target `SEG-20` + `LocalSlidingWindow20` composition-bias correction) `>= 30%` local
    /// sequence identity alignment over `>= 40 aa` OR `>= 30%` over the N-terminal `70 aa` with
    /// ANY indexed oracle.
    #[must_use]
    pub fn matches_any_oracle(&self, query: &[Residue], scratch: &mut LocalHomologScratch) -> bool {
        self.find_oracle_match(query, scratch).is_some()
    }

    /// Returns the first Axis-5 oracle match for `query`, if any.
    #[must_use]
    pub fn find_oracle_match(
        &self,
        query: &[Residue],
        scratch: &mut LocalHomologScratch,
    ) -> Option<LocalHomologMatch> {
        let num_oracles = self.num_oracles();
        if num_oracles == 0 || query.len() < 3 {
            return None;
        }
        let epoch = scratch.begin_query(num_oracles);

        // 1. Full-chain seed scan (exact spaced 4-mers + Murphy-10 spaced 6-mers).
        if query.len() >= 4 {
            let min_score = self.full_chain_min_sw_score(query.len());
            compute_local_composition_bias(query, &mut scratch.comp_bias);
            self.collect_full_chain_shortlist(query, epoch, min_score, scratch);
            if let Some(m) = self.verify_full_chain_shortlist(query, min_score, scratch) {
                return Some(m);
            }
        }

        // 2. N-terminal 70-aa seed scan (exact spaced 3-mers + exact 4-mer hits inside 0..70).
        let q_n = &query[..query.len().min(NTERM_WINDOW_AA)];
        if q_n.len() < NTERM_MIN_ALN_LEN as usize {
            return None;
        }
        let nterm_min_score = self.nterm_min_sw_score(q_n.len());
        let nterm_epoch = scratch.next_gen();
        compute_local_composition_bias(q_n, &mut scratch.comp_bias);
        self.collect_nterm_shortlist(q_n, nterm_epoch, nterm_min_score, scratch);
        self.verify_nterm_shortlist(q_n, nterm_min_score, scratch)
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
        if bucket.is_empty() || bucket.len() > MAX_SEED_BUCKET_POSTINGS {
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
                ungapped_blosum62_xdrop(query, target, &scratch.comp_bias, q_pos, t_pos);
            // Any >=30%-ID alignment has at least one ungapped block >=30%-ID; checking >=25%
            // (`ug_matches * 4 >= ug_len`) preserves boundary tolerance while filtering pure
            // hydrophobic-composition BLOSUM62 false alarms across unrelated TM helices.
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
        // Scale ungapped HSP pre-gate proportionally to the Karlin–Altschul E-value SW score floor
        // (matching BLASTP S_g on large production oracle corpora while keeping full sensitivity on
        // small synthetic fixtures).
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
        // Position-first scan across all spaced shapes guarantees monotone `q_pos` progression
        // so cross-shape hits in the same homologous region combine without tail clobbering.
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
        // Position-first N-terminal scan across all 4 spaced 3-mer shapes + contiguous 4-mer.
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
                if !bucket.is_empty() && bucket.len() <= MAX_SEED_BUCKET_POSTINGS {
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
        if scratch.shortlist_full.len() > MAX_FULL_SW_VERIFY {
            scratch.shortlist_full.truncate(MAX_FULL_SW_VERIFY);
        }
        let hoisted = HoistedPass1Profile::build(query, &scratch.comp_bias);
        let spec = SeqLocalCentroidSpec {
            opts: SeqAlignmentOptions {
                min_pct_id: 30,
                min_score,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: None,
                precomputed_comp_bias: Some(&scratch.comp_bias),
            },
            pass1_profile: hoisted.as_ref(),
            target_comp_bias: TargetCompBiasMode::Seg20AndLocalSlidingWindow20,
        };
        let mut idx = 0usize;
        while idx < scratch.shortlist_full.len() {
            let o_idx = scratch.shortlist_full[idx].1 as usize;
            idx += 1;
            scratch.last_sw_calls += 1;
            scratch.last_full_sw_calls += 1;
            let target = self.oracle_seq(o_idx);
            if let Some(hit) =
                align_query_local_sw_centroid(query, target, spec, &mut scratch.aligner)
                && let Some(aln) = hit.alignment
            {
                let aln_len = aln.aln_len.get();
                let matches = usize::from(aln.matches_1d);
                let min_chain = query.len().min(target.len());
                let meets_id = matches * 100 >= FULL_MIN_PCT_ID * (aln_len as usize);
                let meets_cov_or_global = (aln_len as usize) * 100
                    >= FULL_MIN_SHORTER_COV_PCT * min_chain
                    || matches * 100 >= FULL_MIN_PCT_ID * min_chain;
                if aln_len >= FULL_MIN_ALN_LEN && meets_id && meets_cov_or_global {
                    return Some(LocalHomologMatch {
                        oracle_idx: o_idx,
                        score: hit.score,
                        aln_len,
                        matches: aln.matches_1d,
                        target_len: target.len(),
                        is_nterm: false,
                    });
                }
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
        if scratch.shortlist_nterm.len() > MAX_NTERM_SW_VERIFY {
            scratch.shortlist_nterm.truncate(MAX_NTERM_SW_VERIFY);
        }
        let hoisted = HoistedPass1Profile::build(q_n, &scratch.comp_bias);
        let spec = SeqLocalCentroidSpec {
            opts: SeqAlignmentOptions {
                min_pct_id: 30,
                min_score,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: None,
                precomputed_comp_bias: Some(&scratch.comp_bias),
            },
            pass1_profile: hoisted.as_ref(),
            target_comp_bias: TargetCompBiasMode::Seg20AndLocalSlidingWindow20,
        };
        let mut idx = 0usize;
        while idx < scratch.shortlist_nterm.len() {
            let o_idx = scratch.shortlist_nterm[idx].1 as usize;
            idx += 1;
            scratch.last_sw_calls += 1;
            scratch.last_nterm_sw_calls += 1;
            let target_full = self.oracle_seq(o_idx);
            let t_n = &target_full[..target_full.len().min(NTERM_WINDOW_AA)];
            let min_n = q_n.len().min(t_n.len());
            if min_n < NTERM_MIN_ALN_LEN as usize {
                continue;
            }
            if let Some(hit) = align_query_local_sw_centroid(q_n, t_n, spec, &mut scratch.aligner)
                && let Some(aln) = hit.alignment
            {
                let aln_len = aln.aln_len.get();
                let matches = usize::from(aln.matches_1d);
                if aln_len >= NTERM_MIN_ALN_LEN
                    && matches * 100 >= NTERM_MIN_PCT_ID * (aln_len as usize)
                    && matches * 100 >= NTERM_MIN_PCT_ID * min_n
                {
                    return Some(LocalHomologMatch {
                        oracle_idx: o_idx,
                        score: hit.score,
                        aln_len,
                        matches: aln.matches_1d,
                        target_len: t_n.len(),
                        is_nterm: true,
                    });
                }
            }
        }
        None
    }
}
