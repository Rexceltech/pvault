//! Context-Free Open Syncmer Extraction (`pvault_core::search::syncmer`).

use crate::search::align_dp::QueryPssmProfile;
use crate::search::kmer_prefilter::{MurphyGroup, Structural3DiGroup};
use crate::simd::{visit_packed_3di_5bit, visit_packed_residues_5bit};
use crate::types::{Residue, State3Di};
use core::ops::ControlFlow;

// ============================================================================
// Context-Free Open Syncmer Extraction (`SectionKind::SyncmerIndex`)
// ============================================================================

/// Minimum query length required to use Stage 0 (`SectionKind::SyncmerIndex`); shorter queries
/// bypass directly to Stage 1 (`QueryKmerScorer`) to guarantee zero false negatives on short peptides.
pub const SYNCMER_BYPASS_QUERY_LEN: usize = 16;

/// Returns the inclusive `(min_centroid_len, max_centroid_len)` bounds compatible with semi-global
/// query-to-centroid homology search for a query of length `query_len` (`INV-CF-PASS2-STATISTICAL-GATE-2`).
///
/// - For single-domain/globular queries (`query_len <= 350`), requires `min_centroid_len >= 40%` of
///   `query_len` (floored at `20` for `40..50 aa` queries and `query_len / 2` for `< 40 aa` peptides)
///   so short `< 40%`-coverage peptide fragments cannot saturate Stage-0/1 shortlists.
/// - For multi-domain full-length queries (`query_len > 350`), retains `min_centroid_len = 20` so
///   single-domain Pfam centroids (`>= 20 aa`) remain searchable.
/// - Caps `max_centroid_len` at `2 * query_len` (floored at `16`) to eliminate giant-centroid
///   (`10,000..45,000 aa`) random $k$-mer sponge collisions.
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "min_len and max_len are explicitly checked against u16::MAX as usize before casting to u16"
)]
pub const fn homolog_centroid_len_bounds(query_len: usize) -> (u16, u16) {
    let half = query_len / 2;
    let min_domain = if query_len <= 350 {
        let two_fifths = (query_len * 2) / 5;
        if two_fifths > 20 {
            if two_fifths < half { two_fifths } else { half }
        } else if half > 20 {
            20
        } else {
            half
        }
    } else if half > 20 {
        20
    } else {
        half
    };
    let min_len = if min_domain < 1 { 1 } else { min_domain };
    let twice = query_len.saturating_mul(2);
    let max_len = if twice < 16 { 16 } else { twice };
    let min_u16 = if min_len > u16::MAX as usize {
        u16::MAX
    } else {
        min_len as u16
    };
    let max_u16 = if max_len > u16::MAX as usize {
        u16::MAX
    } else {
        max_len as u16
    };
    (min_u16, max_u16)
}

/// 18-bit bucket identifier (`0..262,144`) in `SectionKind::SyncmerIndex`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SyncmerBucketId(u32);

impl SyncmerBucketId {
    pub const ZERO: Self = Self(0);
    pub const BITS: u32 = 18;
    pub const SPACE: usize = 1 << Self::BITS; // 262,144
    pub const MASK: u32 = (1 << Self::BITS) - 1;

    #[inline]
    #[must_use]
    pub const fn new(raw: u32) -> Option<Self> {
        if (raw as usize) < Self::SPACE {
            Some(Self(raw))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Bijective 16-bit avalanche hash over a 6-bit Murphy-8 2-mer (`0..64`).
#[inline]
const fn hash_murphy_2mer(sub2: u16) -> u16 {
    (((sub2 as u32).wrapping_mul(0x45D9_F3B3) >> 16) as u16) ^ sub2
}

/// Compile-time 128-byte L1D lookup table mapping all 64 reduced 6-bit Murphy-8 2-mers (`0..64`)
/// to their 16-bit bijective avalanche hashes (`INV-SYNCMER-BIT-IDENTICAL`).
const LUT_2MER_HASH: [u16; 64] = {
    let mut lut = [0u16; 64];
    let mut sub2 = 0u16;
    while sub2 < 64 {
        lut[sub2 as usize] = hash_murphy_2mer(sub2);
        sub2 += 1;
    }
    lut
};

#[inline]
const fn min_u16(a: u16, b: u16) -> u16 {
    if a < b { a } else { b }
}

/// Maps a 21-bit Murphy-8 7-mer to its 18-bit `SyncmerBucketId`.
#[inline]
const fn bucket_from_murphy7(bits21: u32) -> SyncmerBucketId {
    let mixed = bits21.wrapping_mul(0x9E37_79B9);
    SyncmerBucketId((mixed >> 14) & SyncmerBucketId::MASK)
}

/// Outcome of classifying a single 7-residue Open Syncmer window (`k = 7, s = 2, t = 2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SyncmerWindowOutcome {
    bits21: u32,
    min_hash: u16,
    is_selected: bool,
}

impl SyncmerWindowOutcome {
    #[inline]
    #[must_use]
    pub const fn selected_bucket(self) -> Option<SyncmerBucketId> {
        if self.is_selected {
            Some(bucket_from_murphy7(self.bits21))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn min_hash(self) -> u16 {
        self.min_hash
    }

    #[inline]
    #[must_use]
    pub const fn fallback_bucket(self) -> SyncmerBucketId {
        bucket_from_murphy7(self.bits21)
    }
}

#[inline]
const fn classify_window_hashes(hashes: [u16; 6], bits21: u32) -> SyncmerWindowOutcome {
    let [h0, h1, h2, h3, h4, h5] = hashes;
    let min01 = min_u16(h0, h1);
    let min345 = min_u16(h3, min_u16(h4, h5));
    let min_hash = min_u16(h2, min_u16(min01, min345));
    // First-occurrence minimum at middle offset `t = 2` holds iff `h2 < min(h0, h1)` and `h2 <= min(h3, h4, h5)`.
    let is_selected = h2 < min01 && h2 <= min345;
    SyncmerWindowOutcome {
        bits21,
        min_hash,
        is_selected,
    }
}

/// Stack-resident rolling 7-residue (`6 x 2-mer`) window in the 3-bit `MurphyGroup` alphabet (`21 bits`)
/// using [`LUT_2MER_HASH`] for $O(1)$ per-residue updates (`INV-SYNCMER-BIT-IDENTICAL`).
#[derive(Copy, Clone, Debug, Default)]
pub struct Rolling2MerWindow {
    bits: u32,
    primed: u8,
    hashes: [u16; 6],
}

impl Rolling2MerWindow {
    pub const WINDOW: usize = 7;
    const MASK: u32 = (1 << 21) - 1;

    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bits: 0,
            primed: 0,
            hashes: [0; 6],
        }
    }

    #[inline]
    pub fn push(&mut self, res: Residue) -> Option<SyncmerWindowOutcome> {
        if res == Residue::X {
            self.bits = 0;
            self.primed = 0;
            return None;
        }
        self.push_group(MurphyGroup::from_residue(res))
    }

    /// Advances the rolling 7-group window by one 3-bit [`MurphyGroup`] (`INV-MOTIF-MURPHY-SYNCMER-COLLAPSE-6`).
    #[inline]
    pub fn push_group(&mut self, grp: MurphyGroup) -> Option<SyncmerWindowOutcome> {
        let grp_bits = u32::from(grp.as_u16());
        let bits = ((self.bits << 3) | grp_bits) & Self::MASK;
        self.bits = bits;
        let h_new = LUT_2MER_HASH[(bits & 0x3F) as usize];
        self.hashes = [
            self.hashes[1],
            self.hashes[2],
            self.hashes[3],
            self.hashes[4],
            self.hashes[5],
            h_new,
        ];
        if (self.primed as usize) < Self::WINDOW {
            self.primed += 1;
            if (self.primed as usize) < Self::WINDOW {
                return None;
            }
        }
        Some(classify_window_hashes(self.hashes, bits))
    }
}

/// Evaluates whether a 21-bit Murphy-8 7-mer is a context-free Open Syncmer `(k = 7, s = 2, t = 2)`.
///
/// A 7-mer contains 6 overlapping 2-mers (`i in 0..6`). It is selected if and only if the minimum
/// hashed 2-mer occurs at middle offset `t = 2`.
#[inline]
#[must_use]
pub const fn classify_open_syncmer7(
    bits21: u32,
) -> (Option<SyncmerBucketId>, u16, SyncmerBucketId) {
    let hashes = [
        LUT_2MER_HASH[((bits21 >> 15) & 0x3F) as usize],
        LUT_2MER_HASH[((bits21 >> 12) & 0x3F) as usize],
        LUT_2MER_HASH[((bits21 >> 9) & 0x3F) as usize],
        LUT_2MER_HASH[((bits21 >> 6) & 0x3F) as usize],
        LUT_2MER_HASH[((bits21 >> 3) & 0x3F) as usize],
        LUT_2MER_HASH[(bits21 & 0x3F) as usize],
    ];
    let outcome = classify_window_hashes(hashes, bits21);
    let bucket = outcome.fallback_bucket();
    let selected = if outcome.is_selected {
        Some(bucket)
    } else {
        None
    };
    (selected, outcome.min_hash, bucket)
}

/// Extracts sorted, deduplicated context-free Open Syncmer buckets from an unpacked `&[Residue]` slice
/// into `out` (clearing `out` first).
///
/// If a short sequence (`>= 7` residues) contains no `t = 2` Open Syncmer, falls back to emitting the
/// single 7-mer with the minimum internal 2-mer hash so every sequence of length `>= 7` is indexed.
pub fn extract_open_syncmers_residues(residues: &[Residue], out: &mut Vec<SyncmerBucketId>) {
    out.clear();
    if residues.len() < Rolling2MerWindow::WINDOW {
        return;
    }
    let mut roller = Rolling2MerWindow::new();
    let mut best_fallback: Option<(u16, SyncmerWindowOutcome)> = None;

    for &res in residues {
        if let Some(outcome) = roller.push(res) {
            if let Some(b) = outcome.selected_bucket() {
                out.push(b);
            } else if out.is_empty()
                && best_fallback.is_none_or(|(best_h, _)| outcome.min_hash() < best_h)
            {
                best_fallback = Some((outcome.min_hash(), outcome));
            }
        }
    }
    if out.is_empty()
        && let Some((_, fb_outcome)) = best_fallback
    {
        out.push(fb_outcome.fallback_bucket());
    }
    out.sort_unstable();
    out.dedup();
}

/// Extracts sorted, deduplicated context-free Open Syncmer buckets directly from a 5-bit packed centroid
/// slice (`Section 3: CentroidArena`) with zero intermediate sequence allocations.
pub fn extract_open_syncmers_packed_5bit(
    packed_aa: &[u8],
    centroid_len: u16,
    out: &mut Vec<SyncmerBucketId>,
) {
    out.clear();
    if usize::from(centroid_len) < Rolling2MerWindow::WINDOW {
        return;
    }
    let mut roller = Rolling2MerWindow::new();
    let mut best_fallback: Option<(u16, SyncmerWindowOutcome)> = None;

    let _ = visit_packed_residues_5bit(packed_aa, centroid_len, |_idx, res| {
        if let Some(outcome) = roller.push(res) {
            if let Some(b) = outcome.selected_bucket() {
                out.push(b);
            } else if out.is_empty()
                && best_fallback.is_none_or(|(best_h, _)| outcome.min_hash() < best_h)
            {
                best_fallback = Some((outcome.min_hash(), outcome));
            }
        }
        ControlFlow::Continue(())
    });

    if out.is_empty()
        && let Some((_, fb_outcome)) = best_fallback
    {
        out.push(fb_outcome.fallback_bucket());
    }
    out.sort_unstable();
    out.dedup();
}

/// Extracts strictly context-free (`t = 2`) Open Syncmer buckets from an unpacked `&[Residue]`
/// literal sub-block, **omitting** the whole-sequence `best_fallback`.
///
/// Because `classify_open_syncmer7` depends solely on the 7 residues inside each sliding window,
/// any full-length centroid (`>= 7` residues) that contains `residues` as a contiguous substring
/// is mathematically guaranteed to emit every bucket returned by this function.
pub fn extract_strict_open_syncmers_residues(residues: &[Residue], out: &mut Vec<SyncmerBucketId>) {
    out.clear();
    if residues.len() < Rolling2MerWindow::WINDOW {
        return;
    }
    let mut roller = Rolling2MerWindow::new();
    for &res in residues {
        if let Some(outcome) = roller.push(res)
            && let Some(b) = outcome.selected_bucket()
        {
            out.push(b);
        }
    }
    out.sort_unstable();
    out.dedup();
}

/// Extracts strictly context-free (`t = 2`) Open Syncmer buckets directly from a contiguous
/// `&[MurphyGroup]` sequence, **omitting** the whole-sequence `best_fallback`
/// (`INV-MOTIF-MURPHY-SYNCMER-COLLAPSE-6`).
pub fn extract_strict_open_syncmers_murphy_groups(
    groups: &[MurphyGroup],
    out: &mut Vec<SyncmerBucketId>,
) {
    out.clear();
    if groups.len() < Rolling2MerWindow::WINDOW {
        return;
    }
    let mut roller = Rolling2MerWindow::new();
    for &grp in groups {
        if let Some(outcome) = roller.push_group(grp)
            && let Some(b) = outcome.selected_bucket()
        {
            out.push(b);
        }
    }
    out.sort_unstable();
    out.dedup();
}

// ============================================================================
// State3Di Structural Open Syncmer Extraction (`P3dSectionKind::Syncmer3DiIndex`)
// ============================================================================

/// Stack-resident rolling 7-state (`6 x 2-mer`) window in the 3-bit [`Structural3DiGroup`] alphabet
/// (`21 bits`) using [`LUT_2MER_HASH`] for $O(1)$ per-residue updates (`INV-P3D-3DI-SYNCMER-INDEX-3`).
#[derive(Copy, Clone, Debug, Default)]
pub struct Rolling3Di2MerWindow {
    bits: u32,
    primed: u8,
    hashes: [u16; 6],
}

impl Rolling3Di2MerWindow {
    pub const WINDOW: usize = 7;
    const MASK: u32 = (1 << 21) - 1;

    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bits: 0,
            primed: 0,
            hashes: [0; 6],
        }
    }

    #[inline]
    pub fn push(&mut self, state: State3Di) -> Option<SyncmerWindowOutcome> {
        if state == State3Di::Unknown {
            self.bits = 0;
            self.primed = 0;
            return None;
        }
        self.push_group(Structural3DiGroup::from_state3di(state))
    }

    /// Advances the rolling 7-group 3Di window by one non-`Unknown` [`Structural3DiGroup`]
    /// (`INV-MOTIF-MURPHY-SYNCMER-COLLAPSE-6`).
    #[inline]
    pub fn push_group(&mut self, grp: Structural3DiGroup) -> Option<SyncmerWindowOutcome> {
        let grp_bits = u32::from(grp as u16);
        let bits = ((self.bits << 3) | grp_bits) & Self::MASK;
        self.bits = bits;
        let h_new = LUT_2MER_HASH[(bits & 0x3F) as usize];
        self.hashes = [
            self.hashes[1],
            self.hashes[2],
            self.hashes[3],
            self.hashes[4],
            self.hashes[5],
            h_new,
        ];
        if (self.primed as usize) < Self::WINDOW {
            self.primed += 1;
            if (self.primed as usize) < Self::WINDOW {
                return None;
            }
        }
        Some(classify_window_hashes(self.hashes, bits))
    }
}

/// Extracts sorted, deduplicated context-free Open Syncmer buckets from an unpacked `&[State3Di]`
/// structural sequence slice into `out` (clearing `out` first).
pub fn extract_open_syncmers_3di(states_3di: &[State3Di], out: &mut Vec<SyncmerBucketId>) {
    out.clear();
    if states_3di.len() < Rolling3Di2MerWindow::WINDOW {
        return;
    }
    let mut roller = Rolling3Di2MerWindow::new();
    let mut best_fallback: Option<(u16, SyncmerWindowOutcome)> = None;

    for &st in states_3di {
        if let Some(outcome) = roller.push(st) {
            if let Some(b) = outcome.selected_bucket() {
                out.push(b);
            } else if out.is_empty()
                && best_fallback.is_none_or(|(best_h, _)| outcome.min_hash() < best_h)
            {
                best_fallback = Some((outcome.min_hash(), outcome));
            }
        }
    }
    if out.is_empty()
        && let Some((_, fb_outcome)) = best_fallback
    {
        out.push(fb_outcome.fallback_bucket());
    }
    out.sort_unstable();
    out.dedup();
}

/// Extracts sorted, deduplicated context-free Open Syncmer buckets directly from a 5-bit packed
/// `State3Di` slice (`P3dSectionKind::State3DiArena`) with zero intermediate sequence allocations.
pub fn extract_open_syncmers_packed_3di_5bit(
    packed_3di: &[u8],
    residue_len: u16,
    out: &mut Vec<SyncmerBucketId>,
) {
    out.clear();
    if usize::from(residue_len) < Rolling3Di2MerWindow::WINDOW {
        return;
    }
    let mut roller = Rolling3Di2MerWindow::new();
    let mut best_fallback: Option<(u16, SyncmerWindowOutcome)> = None;

    let _ = visit_packed_3di_5bit(packed_3di, residue_len, |_idx, st| {
        if let Some(outcome) = roller.push(st) {
            if let Some(b) = outcome.selected_bucket() {
                out.push(b);
            } else if out.is_empty()
                && best_fallback.is_none_or(|(best_h, _)| outcome.min_hash() < best_h)
            {
                best_fallback = Some((outcome.min_hash(), outcome));
            }
        }
        ControlFlow::Continue(())
    });

    if out.is_empty()
        && let Some((_, fb_outcome)) = best_fallback
    {
        out.push(fb_outcome.fallback_bucket());
    }
    out.sort_unstable();
    out.dedup();
}

/// Extracts strictly context-free (`t = 2`) Open Syncmer buckets from an unpacked `&[State3Di]`
/// literal sub-block, **omitting** the whole-sequence `best_fallback` (`INV-P3D-3DI-SYNCMER-MASK-3`).
///
/// Because `classify_window_hashes` depends solely on the 7 states inside each sliding window,
/// any full-length structural chain (`>= 7` states) that contains `states_3di` as a contiguous
/// substring is mathematically guaranteed to emit every bucket returned by this function.
pub fn extract_strict_open_syncmers_3di(states_3di: &[State3Di], out: &mut Vec<SyncmerBucketId>) {
    out.clear();
    if states_3di.len() < Rolling3Di2MerWindow::WINDOW {
        return;
    }
    let mut roller = Rolling3Di2MerWindow::new();
    for &st in states_3di {
        if let Some(outcome) = roller.push(st)
            && let Some(b) = outcome.selected_bucket()
        {
            out.push(b);
        }
    }
    out.sort_unstable();
    out.dedup();
}

/// Extracts strictly context-free (`t = 2`) Open Syncmer buckets directly from a contiguous
/// `&[Structural3DiGroup]` sequence (non-`Unknown`), **omitting** `best_fallback`
/// (`INV-MOTIF-MURPHY-SYNCMER-COLLAPSE-6`).
pub fn extract_strict_open_syncmers_3di_groups(
    groups: &[Structural3DiGroup],
    out: &mut Vec<SyncmerBucketId>,
) {
    out.clear();
    if groups.len() < Rolling3Di2MerWindow::WINDOW {
        return;
    }
    let mut roller = Rolling3Di2MerWindow::new();
    for &grp in groups {
        if let Some(outcome) = roller.push_group(grp)
            && let Some(b) = outcome.selected_bucket()
        {
            out.push(b);
        }
    }
    out.sort_unstable();
    out.dedup();
}

// ============================================================================
// PSSM Profile Neighborhood Open Syncmer Expansion (`INV-CF-PSSM-SYNCMER-EXPANSION-1`)
// ============================================================================

/// Hard upper bound on total expanded syncmer buckets per query in Pass 2/3 (`INV-CF-PSSM-SYNCMER-EXPANSION-1`).
pub const MAX_PSSM_EXPANDED_SYNCMER_BUCKETS: usize = 4_096;

/// Default maximum PSSM-mutated Open Syncmer variants emitted per 7-residue sliding window.
pub const MAX_MUTATIONS_PER_SEED_SYNCMER: usize = 8;

/// Configuration for expanding a query's Open Syncmer bucket set using a Pass-1 [`QueryPssmProfile`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PssmSyncmerExpansionConfig {
    /// Minimum PSSM log-odds score (`>= 1`) required for a non-wildtype [`MurphyGroup`] substitution.
    pub min_alt_log_odds: i8,
    /// Maximum mutated Open Syncmer buckets emitted per 7-residue window.
    pub max_mutations_per_window: usize,
    /// Hard cap on total distinct `SyncmerBucketId`s emitted across the query.
    pub max_total_buckets: usize,
}

impl Default for PssmSyncmerExpansionConfig {
    #[inline]
    fn default() -> Self {
        Self {
            min_alt_log_odds: 1,
            max_mutations_per_window: MAX_MUTATIONS_PER_SEED_SYNCMER,
            max_total_buckets: MAX_PSSM_EXPANDED_SYNCMER_BUCKETS,
        }
    }
}

/// Minimum composition-biased 7-mer PSSM log-odds sum (`14` half-bits = `2.0` half-bits/residue)
/// required to emit a consensus or neighborhood Open Syncmer (`INV-CF-PSSM-SYNCMER-EXPANSION-1`).
const MIN_PSSM_7MER_BIASED_SCORE: i16 = 14;
/// Minimum distinct `MurphyGroup` classes in an expanded 7-mer (suppresses homopolymers and 2-group repeats).
const MIN_PSSM_7MER_DISTINCT_GROUPS: u8 = 3;
/// Maximum count of any single `MurphyGroup` in an expanded 7-mer (permits hydrophobic core motifs while suppressing low-complexity runs).
const MAX_PSSM_7MER_DOMINANT_GROUP: u8 = 5;

#[derive(Copy, Clone, Debug, Default)]
struct AltGroupMutation {
    pos: u8,
    grp: u8,
    delta: i16,
    score: i16,
}

#[inline]
fn window_passes_group8_complexity(
    grps: [u8; 7],
    min_distinct_groups: u8,
    max_dominant_group_count: u8,
) -> bool {
    let mut counts = [0u8; 8];
    let mut mask = 0u8;
    let mut max_cnt = 0u8;
    for g in grps {
        let idx = usize::from(g & 7);
        counts[idx] += 1;
        mask |= 1u8 << (g & 7);
        if counts[idx] > max_cnt {
            max_cnt = counts[idx];
        }
    }
    let distinct = u8::try_from(mask.count_ones()).unwrap_or(8);
    distinct >= min_distinct_groups && max_cnt <= max_dominant_group_count
}

fn compute_column_murphy_profile(
    query: &[Residue],
    pssm: &QueryPssmProfile,
) -> (Vec<[i16; MurphyGroup::COUNT]>, Vec<Option<u8>>) {
    let q_len = query.len();
    let comp_bias = pssm.local_comp_bias();
    let mut col_grp_scores = vec![[i16::MIN; MurphyGroup::COUNT]; q_len];
    let mut consensus_grps = vec![None; q_len];

    for q_idx in 0..q_len {
        if query[q_idx] == Residue::X {
            continue;
        }
        let row = pssm.row(q_idx);
        let qb = i16::from(comp_bias.get(q_idx).copied().unwrap_or(0));
        let grp_scores = &mut col_grp_scores[q_idx];
        let mut raw_max = i8::MIN;
        for &res in &Residue::ALL[0..20] {
            let r_idx = res.as_usize();
            let raw_sc = row[r_idx];
            if raw_sc > raw_max {
                raw_max = raw_sc;
            }
            let g = MurphyGroup::from_residue(res) as usize;
            let biased_sc = i16::from(raw_sc) + qb;
            if biased_sc > grp_scores[g] {
                grp_scores[g] = biased_sc;
            }
        }
        if raw_max <= 0 {
            continue;
        }
        let wt_grp = MurphyGroup::from_residue(query[q_idx]) as usize;
        let mut best_grp = wt_grp;
        let mut best_sc = grp_scores[wt_grp];
        for (g, &sc) in grp_scores.iter().enumerate() {
            if sc > best_sc {
                best_sc = sc;
                best_grp = g;
            }
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "best_grp < MurphyGroup::COUNT (8) fits in u8"
        )]
        {
            consensus_grps[q_idx] = Some(best_grp as u8);
        }
    }
    (col_grp_scores, consensus_grps)
}

fn collect_window_alt_mutations(
    base_grps: [u8; 7],
    win_col_scores: &[[i16; MurphyGroup::COUNT]],
    min_alt_log_odds: i16,
) -> ([AltGroupMutation; 10], usize) {
    let mut alt_muts = [AltGroupMutation::default(); 10];
    let mut alt_len = 0usize;
    for (pos, &base_grp) in base_grps.iter().enumerate() {
        let grp_scores = &win_col_scores[pos];
        let base_sc = grp_scores[usize::from(base_grp)];
        for (alt_grp, &sc) in grp_scores.iter().enumerate() {
            if alt_grp == usize::from(base_grp) || sc < min_alt_log_odds {
                continue;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "pos < 7 and alt_grp < 8 fit in u8"
            )]
            let cand = AltGroupMutation {
                pos: pos as u8,
                grp: alt_grp as u8,
                delta: sc - base_sc,
                score: sc,
            };
            if alt_len < alt_muts.len() {
                alt_muts[alt_len] = cand;
                alt_len += 1;
            } else if let Some((min_idx, min_item)) =
                alt_muts.iter().enumerate().min_by_key(|(_, item)| {
                    (
                        item.delta,
                        item.score,
                        core::cmp::Reverse((item.pos, item.grp)),
                    )
                })
                && (cand.delta, cand.score) > (min_item.delta, min_item.score)
            {
                alt_muts[min_idx] = cand;
            }
        }
    }
    alt_muts[..alt_len].sort_unstable_by(|a, b| {
        b.delta
            .cmp(&a.delta)
            .then_with(|| b.score.cmp(&a.score))
            .then_with(|| a.pos.cmp(&b.pos))
            .then_with(|| a.grp.cmp(&b.grp))
    });
    (alt_muts, alt_len)
}

#[inline]
fn record_window_hit(
    win_hits: &mut [(i16, SyncmerBucketId); 48],
    win_hit_len: &mut usize,
    score: i16,
    bucket: SyncmerBucketId,
) {
    if *win_hit_len < win_hits.len() {
        win_hits[*win_hit_len] = (score, bucket);
        *win_hit_len += 1;
    } else if let Some((min_idx, min_item)) = win_hits
        .iter()
        .enumerate()
        .min_by_key(|(_, item)| (item.0, core::cmp::Reverse(item.1)))
        && (score, core::cmp::Reverse(bucket)) > (min_item.0, core::cmp::Reverse(min_item.1))
    {
        win_hits[min_idx] = (score, bucket);
    }
}

struct PssmWindowAnchor<'a> {
    base_grps: [u8; 7],
    win_col_scores: &'a [[i16; MurphyGroup::COUNT]],
    min_alt_log_odds: i16,
    include_self: bool,
}

fn expand_pssm_window_anchor(
    anchor: &PssmWindowAnchor<'_>,
    win_hits: &mut [(i16, SyncmerBucketId); 48],
    win_hit_len: &mut usize,
) {
    let mut base_bits21 = 0u32;
    let mut base_score = 0i16;
    for (pos, &g) in anchor.base_grps.iter().enumerate() {
        base_bits21 = (base_bits21 << 3) | u32::from(g);
        base_score = base_score.saturating_add(anchor.win_col_scores[pos][usize::from(g)]);
    }

    if anchor.include_self
        && base_score >= MIN_PSSM_7MER_BIASED_SCORE
        && window_passes_group8_complexity(
            anchor.base_grps,
            MIN_PSSM_7MER_DISTINCT_GROUPS,
            MAX_PSSM_7MER_DOMINANT_GROUP,
        )
        && let (Some(bucket), _, _) = classify_open_syncmer7(base_bits21)
    {
        record_window_hit(win_hits, win_hit_len, base_score, bucket);
    }

    let (alt_muts, alt_len) = collect_window_alt_mutations(
        anchor.base_grps,
        anchor.win_col_scores,
        anchor.min_alt_log_odds,
    );
    if alt_len == 0 {
        return;
    }

    // 1-step MurphyGroup substitutions
    for m1 in &alt_muts[..alt_len] {
        let sc1 = base_score.saturating_add(m1.delta);
        if sc1 < MIN_PSSM_7MER_BIASED_SCORE {
            continue;
        }
        let mut grps1 = anchor.base_grps;
        grps1[usize::from(m1.pos)] = m1.grp;
        if !window_passes_group8_complexity(
            grps1,
            MIN_PSSM_7MER_DISTINCT_GROUPS,
            MAX_PSSM_7MER_DOMINANT_GROUP,
        ) {
            continue;
        }
        let shift1 = u32::from(6 - m1.pos) * 3;
        let bits1 = (base_bits21 & !(0b111 << shift1)) | (u32::from(m1.grp) << shift1);
        if let (Some(bucket), _, _) = classify_open_syncmer7(bits1) {
            record_window_hit(win_hits, win_hit_len, sc1, bucket);
        }
    }

    // 2-step MurphyGroup substitutions at distinct positions inside the 7-mer window
    for i in 0..alt_len {
        let m1 = alt_muts[i];
        let sc1 = base_score.saturating_add(m1.delta);
        let shift1 = u32::from(6 - m1.pos) * 3;
        for m2 in &alt_muts[(i + 1)..alt_len] {
            if m1.pos == m2.pos {
                continue;
            }
            let sc2 = sc1.saturating_add(m2.delta);
            if sc2 < MIN_PSSM_7MER_BIASED_SCORE {
                continue;
            }
            let mut grps2 = anchor.base_grps;
            grps2[usize::from(m1.pos)] = m1.grp;
            grps2[usize::from(m2.pos)] = m2.grp;
            if !window_passes_group8_complexity(
                grps2,
                MIN_PSSM_7MER_DISTINCT_GROUPS,
                MAX_PSSM_7MER_DOMINANT_GROUP,
            ) {
                continue;
            }
            let shift2 = u32::from(6 - m2.pos) * 3;
            let bits2 = (base_bits21 & !((0b111 << shift1) | (0b111 << shift2)))
                | (u32::from(m1.grp) << shift1)
                | (u32::from(m2.grp) << shift2);
            if let (Some(bucket), _, _) = classify_open_syncmer7(bits2) {
                record_window_hit(win_hits, win_hit_len, sc2, bucket);
            }
        }
    }
}

struct PssmWindowInputs<'a> {
    win_q: &'a [Residue],
    win_cons: &'a [Option<u8>],
    win_scores: &'a [[i16; MurphyGroup::COUNT]],
    min_alt_log_odds: i16,
    max_per_win: usize,
}

fn expand_single_pssm_window(
    inputs: &PssmWindowInputs<'_>,
    scored_candidates: &mut Vec<(i16, SyncmerBucketId)>,
) {
    if inputs.win_q.contains(&Residue::X) {
        return;
    }
    let mut query_grps = [0u8; 7];
    let mut cons_grps = [0u8; 7];
    for offset in 0..Rolling2MerWindow::WINDOW {
        query_grps[offset] = MurphyGroup::from_residue(inputs.win_q[offset]) as u8;
        let Some(g) = inputs.win_cons[offset] else {
            return;
        };
        cons_grps[offset] = g;
    }

    let mut win_hits: [(i16, SyncmerBucketId); 48] = [(0, SyncmerBucketId(0)); 48];
    let mut win_hit_len = 0usize;

    let cons_anchor = PssmWindowAnchor {
        base_grps: cons_grps,
        win_col_scores: inputs.win_scores,
        min_alt_log_odds: inputs.min_alt_log_odds,
        include_self: true,
    };
    expand_pssm_window_anchor(&cons_anchor, &mut win_hits, &mut win_hit_len);

    if query_grps != cons_grps {
        let query_anchor = PssmWindowAnchor {
            base_grps: query_grps,
            win_col_scores: inputs.win_scores,
            min_alt_log_odds: inputs.min_alt_log_odds,
            include_self: false,
        };
        expand_pssm_window_anchor(&query_anchor, &mut win_hits, &mut win_hit_len);
    }

    if win_hit_len == 0 {
        return;
    }
    win_hits[..win_hit_len].sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
    let mut dedup_len = 0usize;
    for idx in 0..win_hit_len {
        if dedup_len == 0 || win_hits[idx].1 != win_hits[dedup_len - 1].1 {
            win_hits[dedup_len] = win_hits[idx];
            dedup_len += 1;
        }
    }
    win_hits[..dedup_len].sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for &entry in win_hits[..dedup_len].iter().take(inputs.max_per_win) {
        scored_candidates.push(entry);
    }
}

/// Expands `query`'s Open Syncmer buckets with consensus-anchored and query-anchored
/// [`MurphyGroup`] neighborhood syncmers scored by full 7-mer composition-biased PSSM log-odds
/// (`INV-CF-PSSM-SYNCMER-EXPANSION-1`).
///
/// Guarantees:
/// - Every exact query Open Syncmer from [`extract_open_syncmers_residues`] is preserved without
///   truncation (`out.len() <= max_total.max(exact.len())`).
/// - Both the PSSM consensus 7-mer (`0`-step, plus `1`- and `2`-step neighbors) and the query
///   7-mer (`1`- and `2`-step neighbors when distinct from consensus) are evaluated using
///   `pssm.local_comp_bias()` so diverged family motifs (`>= 3` mutations from `query`) are
///   recalled while low-complexity windows are suppressed.
/// - Neighbor candidates are deduplicated by `SyncmerBucketId` (retaining maximum 7-mer score)
///   and filtered against exact buckets before applying `max_total_buckets`.
pub fn expand_pssm_open_syncmers(
    query: &[Residue],
    pssm: &QueryPssmProfile,
    cfg: PssmSyncmerExpansionConfig,
    out: &mut Vec<SyncmerBucketId>,
) {
    extract_open_syncmers_residues(query, out);
    if query.len() < Rolling2MerWindow::WINDOW || pssm.len() != query.len() {
        return;
    }

    let max_per_win = cfg.max_mutations_per_window.min(16);
    let max_total = cfg.max_total_buckets.min(MAX_PSSM_EXPANDED_SYNCMER_BUCKETS);
    let neighbor_budget = max_total.saturating_sub(out.len());
    if neighbor_budget == 0 || max_per_win == 0 {
        return;
    }

    let q_len = query.len();
    let (col_grp_scores, consensus_grps) = compute_column_murphy_profile(query, pssm);
    let min_alt_log_odds = i16::from(cfg.min_alt_log_odds);
    let mut scored_candidates: Vec<(i16, SyncmerBucketId)> =
        Vec::with_capacity(q_len.saturating_mul(2).min(4_096));

    for q_start in 0..=(q_len - Rolling2MerWindow::WINDOW) {
        let end = q_start + Rolling2MerWindow::WINDOW;
        expand_single_pssm_window(
            &PssmWindowInputs {
                win_q: &query[q_start..end],
                win_cons: &consensus_grps[q_start..end],
                win_scores: &col_grp_scores[q_start..end],
                min_alt_log_odds,
                max_per_win,
            },
            &mut scored_candidates,
        );
    }

    if scored_candidates.is_empty() {
        return;
    }

    // Deduplicate globally retaining maximum 7-mer score per unique bucket, excluding exact seeds.
    scored_candidates.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
    let mut unique_neighbors: Vec<(i16, SyncmerBucketId)> =
        Vec::with_capacity(scored_candidates.len());
    let mut prev_bucket: Option<SyncmerBucketId> = None;
    for (score, bucket) in scored_candidates {
        if prev_bucket == Some(bucket) {
            continue;
        }
        prev_bucket = Some(bucket);
        if out.binary_search(&bucket).is_err() {
            unique_neighbors.push((score, bucket));
        }
    }

    unique_neighbors.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    out.reserve(neighbor_budget.min(unique_neighbors.len()));
    for &(_, bucket) in unique_neighbors.iter().take(neighbor_budget) {
        out.push(bucket);
    }
    out.sort_unstable();
}

// ============================================================================
// State3Di Matrix-Guided Similar-kmer Open Syncmer Expansion
// (`INV-3DI-SEED-EXPANSION-ENTROPY-1` & `INV-3DI-SEED-EXPANSION-BUDGET-2`)
// ============================================================================

/// Hard upper bound on added neighbor budget ceiling for 3Di matrix seed expansion.
pub const MAX_3DI_EXPANDED_SYNCMER_BUCKETS: usize = 2_048;

/// Default soft target for total 3Di Stage-0 syncmer buckets (`Exact` seeds are never truncated).
pub const DEFAULT_3DI_MAX_TOTAL_BUCKETS: usize = 1_024;

/// Default maximum matrix-guided neighbor open syncmers retained per 7-residue 3Di window.
pub const DEFAULT_3DI_MAX_NEIGHBORS_PER_WINDOW: usize = 16;

/// Compile-time $21 \times 8$ lookup table (`168 B` in `.rodata`) mapping each query `State3Di` token
/// (`0..20`, plus `Unknown = 20`) to its maximum `FOLDSEEK_3DI_SCORES` log-odds score across all
/// canonical member states (`0..20`, excluding `Unknown`) of each `Structural3DiGroup` (`0..8`).
pub const STATE3DI_TO_GROUP_MAX_SCORE: [[i8; Structural3DiGroup::COUNT]; 21] = {
    let mut table = [[i8::MIN; Structural3DiGroup::COUNT]; 21];
    let mut s = 0usize;
    while s < 20 {
        let mut t = 0usize;
        while t < 20 {
            let grp = Structural3DiGroup::from_state3di(State3Di::ALL[t]) as usize;
            let sc = crate::blosum::FOLDSEEK_3DI_SCORES[s][t];
            if sc > table[s][grp] {
                table[s][grp] = sc;
            }
            t += 1;
        }
        s += 1;
    }
    let mut g = 0usize;
    while g < Structural3DiGroup::COUNT {
        table[20][g] = 0;
        g += 1;
    }
    table
};

/// Seed provenance and relative IDF quarter-scale weight (`2/4`, `3/4`, `4/4`) for Stage-0
/// scored syncmer shortlisting (`1 byte`, niche-optimized, `INV-3DI-SEED-EXPANSION-ENTROPY-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SyncmerSeedKind {
    /// Moderate-similarity matrix neighbor ($T_{\text{seed}} \le S(W, W') < T_{\text{strong}}$): `2/4` IDF weight.
    NeighborModerate = 2,
    /// High-similarity matrix neighbor ($S(W, W') \ge T_{\text{strong}}$): `3/4` IDF weight.
    NeighborStrong = 3,
    /// Exact query open syncmer: `4/4` full IDF weight, exempt from neighbor posting-list frequency guard.
    Exact = 4,
}

const _: () = assert!(core::mem::size_of::<Option<SyncmerSeedKind>>() == 1);

impl SyncmerSeedKind {
    /// Returns `true` iff this bucket came from an exact query open syncmer.
    #[inline]
    #[must_use]
    pub const fn is_exact(self) -> bool {
        matches!(self, Self::Exact)
    }

    /// Returns the numerator (`2`, `3`, or `4`) for quarter-scaling `SyncmerHitWeight`.
    #[inline]
    #[must_use]
    pub const fn quarter_scale(self) -> u8 {
        self as u8
    }
}

/// Deduplicated Stage-0 query syncmer bucket paired with its [`SyncmerSeedKind`] provenance (`8 B`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScoredSyncmerBucket {
    pub bucket: SyncmerBucketId,
    pub seed_kind: SyncmerSeedKind,
}

/// Cohesive configuration for Foldseek/MMseqs2 matrix-guided 3Di Open Syncmer neighbor expansion
/// (`INV-3DI-SEED-EXPANSION-ENTROPY-1`, `INV-3DI-SEED-EXPANSION-BUDGET-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct State3DiNeighborExpansionConfig {
    /// Minimum 7-mer substitution sum $S(W, W') \ge T_{\text{seed}}$ (half-bit units) to emit a neighbor.
    pub min_kmer_score: i16,
    /// Score threshold $T_{\text{strong}}$ separating `NeighborStrong` from `NeighborModerate`.
    pub strong_kmer_score: i16,
    /// Minimum single-position cross-group score `M_grp[s][g']` allowing a substitution.
    pub min_pos_sub_score: i8,
    /// Minimum distinct `Structural3DiGroup`s required in a 7-mer (both query window and emitted neighbor).
    pub min_distinct_groups: u8,
    /// Maximum count of any single `Structural3DiGroup` permitted in a 7-mer (both query and neighbor).
    pub max_dominant_group_count: u8,
    /// Per-7-mer fan-out cap (clamped `<= 16`).
    pub max_neighbors_per_window: usize,
    /// Soft total bucket target governing `neighbor_budget = max_total_buckets.saturating_sub(exact.len())`
    /// (`Exact` seeds are never truncated; clamped `<= MAX_3DI_EXPANDED_SYNCMER_BUCKETS`).
    pub max_total_buckets: usize,
}

impl Default for State3DiNeighborExpansionConfig {
    #[inline]
    fn default() -> Self {
        Self {
            min_kmer_score: 26,
            strong_kmer_score: 36,
            min_pos_sub_score: -2,
            min_distinct_groups: 3,
            max_dominant_group_count: 4,
            max_neighbors_per_window: DEFAULT_3DI_MAX_NEIGHBORS_PER_WINDOW,
            max_total_buckets: DEFAULT_3DI_MAX_TOTAL_BUCKETS,
        }
    }
}

#[derive(Copy, Clone, Debug, Default)]
struct Alt3DiGroupMutation {
    pos: u8,
    grp: u8,
    delta: i16,
}

#[inline]
fn window_passes_3di_complexity(
    grps: [u8; 7],
    min_distinct_groups: u8,
    max_dominant_group_count: u8,
) -> bool {
    window_passes_group8_complexity(grps, min_distinct_groups, max_dominant_group_count)
}

fn collect_window_3di_alt_mutations(
    window: &[State3Di],
    base_grps: [u8; 7],
    min_pos_sub_score: i8,
) -> ([Alt3DiGroupMutation; 10], usize) {
    let mut alt_muts = [Alt3DiGroupMutation::default(); 10];
    let mut alt_len = 0usize;
    for (pos, (&st, &wt_grp)) in window.iter().zip(base_grps.iter()).enumerate() {
        let row = &STATE3DI_TO_GROUP_MAX_SCORE[st as usize];
        let self_sc = i16::from(row[usize::from(wt_grp)]);
        for (alt_grp, &sc) in row.iter().enumerate() {
            if alt_grp == usize::from(wt_grp) || sc < min_pos_sub_score {
                continue;
            }
            let delta = i16::from(sc) - self_sc;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "pos < 7 and alt_grp < 8 fit losslessly in u8"
            )]
            let cand = Alt3DiGroupMutation {
                pos: pos as u8,
                grp: alt_grp as u8,
                delta,
            };
            if alt_len < alt_muts.len() {
                alt_muts[alt_len] = cand;
                alt_len += 1;
            } else if let Some((worst_idx, worst_item)) = alt_muts
                .iter()
                .enumerate()
                .min_by_key(|(_, item)| (item.delta, core::cmp::Reverse((item.pos, item.grp))))
                && cand.delta > worst_item.delta
            {
                alt_muts[worst_idx] = cand;
            }
        }
    }
    alt_muts[..alt_len].sort_unstable_by(|a, b| {
        b.delta
            .cmp(&a.delta)
            .then_with(|| a.pos.cmp(&b.pos))
            .then_with(|| a.grp.cmp(&b.grp))
    });
    (alt_muts, alt_len)
}

fn expand_single_3di_window_neighbors(
    window: &[State3Di],
    cfg: State3DiNeighborExpansionConfig,
    max_per_win: usize,
    raw_neighbors: &mut Vec<(i16, SyncmerBucketId)>,
) {
    let mut base_bits21 = 0u32;
    let mut base_grps = [0u8; 7];
    let mut self_score = 0i16;
    for (offset, &st) in window.iter().enumerate() {
        if st == State3Di::Unknown {
            return;
        }
        let g = Structural3DiGroup::from_state3di(st) as u8;
        base_grps[offset] = g;
        base_bits21 = (base_bits21 << 3) | u32::from(g);
        self_score += i16::from(STATE3DI_TO_GROUP_MAX_SCORE[st as usize][usize::from(g)]);
    }
    if !window_passes_3di_complexity(
        base_grps,
        cfg.min_distinct_groups,
        cfg.max_dominant_group_count,
    ) {
        return;
    }

    let (alt_muts, alt_len) =
        collect_window_3di_alt_mutations(window, base_grps, cfg.min_pos_sub_score);
    if alt_len == 0 {
        return;
    }

    let mut win_hits: [(i16, SyncmerBucketId); 32] = [(0, SyncmerBucketId(0)); 32];
    let mut win_hit_len = 0usize;

    // 1-step Structural3DiGroup substitutions
    for m1 in &alt_muts[..alt_len] {
        let sc1 = self_score + m1.delta;
        if sc1 < cfg.min_kmer_score {
            break;
        }
        let mut grps1 = base_grps;
        grps1[usize::from(m1.pos)] = m1.grp;
        if !window_passes_3di_complexity(
            grps1,
            cfg.min_distinct_groups,
            cfg.max_dominant_group_count,
        ) {
            continue;
        }
        let shift1 = u32::from(6 - m1.pos) * 3;
        let bits1 = (base_bits21 & !(0b111 << shift1)) | (u32::from(m1.grp) << shift1);
        if let (Some(bucket), _, _) = classify_open_syncmer7(bits1)
            && win_hit_len < win_hits.len()
        {
            win_hits[win_hit_len] = (sc1, bucket);
            win_hit_len += 1;
        }
    }

    // 2-step Structural3DiGroup substitutions at distinct positions
    for i in 0..alt_len {
        let m1 = alt_muts[i];
        let sc1 = self_score + m1.delta;
        if sc1 < cfg.min_kmer_score {
            break;
        }
        let shift1 = u32::from(6 - m1.pos) * 3;
        for m2 in &alt_muts[(i + 1)..alt_len] {
            if m1.pos == m2.pos {
                continue;
            }
            let sc2 = sc1 + m2.delta;
            if sc2 < cfg.min_kmer_score {
                break;
            }
            let mut grps2 = base_grps;
            grps2[usize::from(m1.pos)] = m1.grp;
            grps2[usize::from(m2.pos)] = m2.grp;
            if !window_passes_3di_complexity(
                grps2,
                cfg.min_distinct_groups,
                cfg.max_dominant_group_count,
            ) {
                continue;
            }
            let shift2 = u32::from(6 - m2.pos) * 3;
            let bits2 = (base_bits21 & !((0b111 << shift1) | (0b111 << shift2)))
                | (u32::from(m1.grp) << shift1)
                | (u32::from(m2.grp) << shift2);
            if let (Some(bucket), _, _) = classify_open_syncmer7(bits2)
                && win_hit_len < win_hits.len()
            {
                win_hits[win_hit_len] = (sc2, bucket);
                win_hit_len += 1;
            }
        }
    }

    win_hits[..win_hit_len].sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for &entry in win_hits[..win_hit_len].iter().take(max_per_win) {
        raw_neighbors.push(entry);
    }
}

/// Extracts exact `State3Di` Open Syncmers unconditionally alongside entropy-filtered, fan-out-capped
/// Foldseek/MMseqs2 matrix-guided similar-kmer neighbor syncmers (`INV-3DI-SEED-EXPANSION-ENTROPY-1`,
/// `INV-3DI-SEED-EXPANSION-BUDGET-2`).
///
/// Guarantees:
/// - Every exact open syncmer from [`extract_open_syncmers_3di`] is preserved as [`SyncmerSeedKind::Exact`]
///   without truncation (`out.len() <= max_total_buckets.max(exact.len())`).
/// - Neighbor candidates are deduplicated by `SyncmerBucketId` (retaining maximum score) and filtered
///   against `Exact` buckets prior to sorting by `(score DESC, bucket ASC)` and enforcing `neighbor_budget`.
/// - Output `out` is sorted strictly ascending by `bucket` with unique `SyncmerBucketId`s.
pub fn expand_3di_open_syncmers_scored(
    states_3di: &[State3Di],
    cfg: State3DiNeighborExpansionConfig,
    out: &mut Vec<ScoredSyncmerBucket>,
) {
    out.clear();
    let mut exact_buckets = Vec::with_capacity(states_3di.len() / 4 + 4);
    extract_open_syncmers_3di(states_3di, &mut exact_buckets);
    if exact_buckets.is_empty() && states_3di.len() < Rolling3Di2MerWindow::WINDOW {
        return;
    }

    let max_total = cfg.max_total_buckets.min(MAX_3DI_EXPANDED_SYNCMER_BUCKETS);
    let neighbor_budget = max_total.saturating_sub(exact_buckets.len());
    let max_per_win = cfg.max_neighbors_per_window.min(24);

    out.reserve(exact_buckets.len() + neighbor_budget);
    for &bucket in &exact_buckets {
        out.push(ScoredSyncmerBucket {
            bucket,
            seed_kind: SyncmerSeedKind::Exact,
        });
    }

    if neighbor_budget == 0 || max_per_win == 0 || states_3di.len() < Rolling3Di2MerWindow::WINDOW {
        return;
    }

    let mut raw_neighbors: Vec<(i16, SyncmerBucketId)> =
        Vec::with_capacity(states_3di.len().saturating_mul(2).min(4_096));
    for window in states_3di.windows(Rolling3Di2MerWindow::WINDOW) {
        expand_single_3di_window_neighbors(window, cfg, max_per_win, &mut raw_neighbors);
    }
    if raw_neighbors.is_empty() {
        return;
    }

    // Pre-budget deduplication retaining max score per unique bucket, excluding all Exact buckets.
    raw_neighbors.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
    let mut unique_neighbors: Vec<(i16, SyncmerBucketId)> = Vec::with_capacity(raw_neighbors.len());
    let mut prev_bucket: Option<SyncmerBucketId> = None;
    for (score, bucket) in raw_neighbors {
        if prev_bucket == Some(bucket) {
            continue;
        }
        prev_bucket = Some(bucket);
        if exact_buckets.binary_search(&bucket).is_err() {
            unique_neighbors.push((score, bucket));
        }
    }

    unique_neighbors.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for &(score, bucket) in unique_neighbors.iter().take(neighbor_budget) {
        let seed_kind = if score >= cfg.strong_kmer_score {
            SyncmerSeedKind::NeighborStrong
        } else {
            SyncmerSeedKind::NeighborModerate
        };
        out.push(ScoredSyncmerBucket { bucket, seed_kind });
    }
    out.sort_unstable_by_key(|s| s.bucket);
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Test harness casts bounded 6-bit and test sequence lengths to u16"
)]
mod tests {
    use super::*;
    use crate::packed::pack_residues_5bit;

    const fn reference_classify_open_syncmer7(
        bits21: u32,
    ) -> (Option<SyncmerBucketId>, u16, SyncmerBucketId) {
        let mut min_hash = u16::MAX;
        let mut min_pos = 0usize;
        let mut i = 0usize;
        while i < 6 {
            let shift = (5 - i) * 3;
            let sub2 = (bits21 >> shift) & 0x3F;
            let h = ((sub2.wrapping_mul(0x45D9_F3B3) >> 16) as u16) ^ (sub2 as u16);
            if h < min_hash {
                min_hash = h;
                min_pos = i;
            }
            i += 1;
        }
        let bucket = bucket_from_murphy7(bits21);
        let selected = if min_pos == 2 { Some(bucket) } else { None };
        (selected, min_hash, bucket)
    }

    #[test]
    fn test_exhaustive_21bit_murphy7_syncmer_parity() {
        // Exhaustively verify all 2^21 = 2,097,152 possible 21-bit Murphy-8 7-mers!
        for bits21 in 0..(1u32 << 21) {
            assert_eq!(
                classify_open_syncmer7(bits21),
                reference_classify_open_syncmer7(bits21),
                "Mismatch at bits21 = {bits21:#09x}"
            );
        }
    }

    #[test]
    fn test_rolling_window_and_packed_5bit_parity() {
        let canonical = &Residue::ALL[0..20];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_res = || -> Residue {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            canonical[(rng as usize) % 20]
        };

        for len in [0usize, 1, 6, 7, 8, 15, 16, 24, 64, 256] {
            let seq: Vec<Residue> = (0..len).map(|_| next_res()).collect();
            let packed = pack_residues_5bit(&seq);
            let mut out_res = Vec::new();
            let mut out_packed = Vec::new();
            extract_open_syncmers_residues(&seq, &mut out_res);
            extract_open_syncmers_packed_5bit(&packed, len as u16, &mut out_packed);
            assert_eq!(out_res, out_packed, "Mismatch for len={len}");
            if len >= 7 {
                assert!(!out_res.is_empty(), "len={len} must emit >=1 syncmer");
            } else {
                assert!(out_res.is_empty(), "len={len} must emit 0 syncmers");
            }
        }
    }

    #[test]
    fn test_rolling_3di_window_and_packed_3di_5bit_parity() {
        use crate::packed::pack_3di_5bit;

        let states = &State3Di::ALL[0..20];
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let mut next_st = || -> State3Di {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            states[(rng as usize) % 20]
        };

        for len in [0usize, 1, 6, 7, 8, 15, 16, 24, 64, 256] {
            let seq: Vec<State3Di> = (0..len).map(|_| next_st()).collect();
            let packed = pack_3di_5bit(&seq);
            let mut out_3di = Vec::new();
            let mut out_packed = Vec::new();
            extract_open_syncmers_3di(&seq, &mut out_3di);
            extract_open_syncmers_packed_3di_5bit(&packed, len as u16, &mut out_packed);
            assert_eq!(out_3di, out_packed, "3Di mismatch for len={len}");
            if len >= 7 {
                assert!(!out_3di.is_empty(), "len={len} must emit >=1 3Di syncmer");
            } else {
                assert!(out_3di.is_empty(), "len={len} must emit 0 3Di syncmers");
            }
        }
    }

    #[test]
    fn test_expand_pssm_open_syncmers_recalls_mutated_homolog_syncmers() {
        use crate::types::{DeltaOp, SequenceDelta};
        use core::num::NonZeroU16;

        let query: Vec<Residue> = b"MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITK"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        // Construct a mutated homolog that alters Murphy-8 groups at several columns.
        let mut homolog = query.clone();
        homolog[2] = Residue::S; // I (Aliphatic) -> S (Polar)
        homolog[5] = Residue::A; // M (Aliphatic) -> A (Small)
        homolog[12] = Residue::K; // L (Aliphatic) -> K (Basic)
        homolog[19] = Residue::W; // D (AcidicAmide) -> W (Aromatic)

        let delta = SequenceDelta {
            start_pos: 0,
            ops: vec![DeltaOp::Match {
                len: NonZeroU16::new(query.len() as u16).expect("non-zero"),
            }],
        };
        let pass1 = [(homolog.as_slice(), &delta, 75u8)];
        let pssm = QueryPssmProfile::from_pass1_centroids(&query, &pass1);

        let mut base_buckets = Vec::new();
        extract_open_syncmers_residues(&query, &mut base_buckets);

        let mut expanded_buckets = Vec::new();
        expand_pssm_open_syncmers(
            &query,
            &pssm,
            PssmSyncmerExpansionConfig::default(),
            &mut expanded_buckets,
        );

        assert!(expanded_buckets.len() > base_buckets.len());
        assert!(expanded_buckets.len() <= MAX_PSSM_EXPANDED_SYNCMER_BUCKETS);
        for b in &base_buckets {
            assert!(expanded_buckets.binary_search(b).is_ok());
        }

        let mut homolog_buckets = Vec::new();
        extract_open_syncmers_residues(&homolog, &mut homolog_buckets);
        let shared_base = homolog_buckets
            .iter()
            .filter(|b| base_buckets.binary_search(b).is_ok())
            .count();
        let shared_expanded = homolog_buckets
            .iter()
            .filter(|b| expanded_buckets.binary_search(b).is_ok())
            .count();
        assert!(
            shared_expanded > shared_base,
            "Expected PSSM syncmer expansion to increase overlap with mutated homolog ({shared_expanded} vs {shared_base})"
        );
    }

    #[test]
    fn test_homolog_centroid_len_bounds_enforces_40pct_floor_for_globular_queries() {
        assert_eq!(homolog_centroid_len_bounds(46), (20, 92));
        assert_eq!(homolog_centroid_len_bounds(98), (39, 196));
        assert_eq!(homolog_centroid_len_bounds(164), (65, 328));
        assert_eq!(homolog_centroid_len_bounds(800), (20, 1600));
    }

    #[test]
    fn test_state3di_to_group_max_score_matches_foldseek_matrix() {
        for (s, actual) in STATE3DI_TO_GROUP_MAX_SCORE.iter().enumerate().take(20) {
            let mut expected = [i8::MIN; Structural3DiGroup::COUNT];
            for (t, &st) in State3Di::ALL.iter().enumerate().take(20) {
                let g = Structural3DiGroup::from_state3di(st) as usize;
                let sc = crate::blosum::FOLDSEEK_3DI_SCORES[s][t];
                if sc > expected[g] {
                    expected[g] = sc;
                }
            }
            assert_eq!(
                *actual, expected,
                "STATE3DI_TO_GROUP_MAX_SCORE mismatch for State3Di::{s}"
            );
        }
        assert_eq!(STATE3DI_TO_GROUP_MAX_SCORE[20], [0; 8]);
    }

    #[test]
    fn test_expand_3di_open_syncmers_low_complexity_and_long_exact_preservation() {
        // 1. Pure-helical & 2-group low-complexity sequences emit 0 expanded neighbors while keeping exact seeds.
        let pure_helix = vec![State3Di::S18; 32];
        let mut exact_helix = Vec::new();
        extract_open_syncmers_3di(&pure_helix, &mut exact_helix);
        let mut expanded_helix = Vec::new();
        expand_3di_open_syncmers_scored(
            &pure_helix,
            State3DiNeighborExpansionConfig::default(),
            &mut expanded_helix,
        );
        assert_eq!(expanded_helix.len(), exact_helix.len());
        assert!(expanded_helix.iter().all(|b| b.seed_kind.is_exact()));

        let two_group_helix: Vec<State3Di> = (0..32)
            .map(|i| {
                if i % 2 == 0 {
                    State3Di::S16
                } else {
                    State3Di::S18
                }
            })
            .collect();
        let mut exact_two = Vec::new();
        extract_open_syncmers_3di(&two_group_helix, &mut exact_two);
        let mut expanded_two = Vec::new();
        expand_3di_open_syncmers_scored(
            &two_group_helix,
            State3DiNeighborExpansionConfig::default(),
            &mut expanded_two,
        );
        assert_eq!(expanded_two.len(), exact_two.len());
        assert!(expanded_two.iter().all(|b| b.seed_kind.is_exact()));

        // 2. Long 10,000-residue chain retains 100% of exact syncmers without silent truncation.
        let mut rng = 0x243F_6A88_85A3_08D3u64;
        let long_seq: Vec<State3Di> = (0..10_000)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                State3Di::ALL[(rng as usize) % 20]
            })
            .collect();
        let mut long_exact = Vec::new();
        extract_open_syncmers_3di(&long_seq, &mut long_exact);
        assert!(long_exact.len() > DEFAULT_3DI_MAX_TOTAL_BUCKETS);
        let mut long_expanded = Vec::new();
        expand_3di_open_syncmers_scored(
            &long_seq,
            State3DiNeighborExpansionConfig::default(),
            &mut long_expanded,
        );
        assert_eq!(long_expanded.len(), long_exact.len());
        assert!(long_expanded.iter().all(|b| b.seed_kind.is_exact()));
    }

    #[test]
    fn test_expand_3di_open_syncmers_homolog_overlap_and_dedup() {
        let globular = vec![
            State3Di::S0,
            State3Di::S4,
            State3Di::S6,
            State3Di::S7,
            State3Di::S12,
            State3Di::S14,
            State3Di::S16,
            State3Di::S18,
            State3Di::S1,
            State3Di::S3,
            State3Di::S5,
            State3Di::S8,
            State3Di::S10,
            State3Di::S13,
            State3Di::S15,
            State3Di::S17,
            State3Di::S2,
            State3Di::S6,
            State3Di::S12,
            State3Di::S7,
            State3Di::S4,
            State3Di::S17,
            State3Di::S16,
            State3Di::S18,
            State3Di::S0,
            State3Di::S3,
            State3Di::S12,
            State3Di::S6,
            State3Di::S14,
            State3Di::S15,
        ];
        // Construct a conservative homolog using the highest-scoring cross-group substitute
        // under FOLDSEEK_3DI_SCORES so exact syncmers break while matrix-guided neighbors recover them.
        let best_cross_group_sub = |st: State3Di| -> State3Di {
            let g0 = Structural3DiGroup::from_state3di(st);
            let row = &crate::blosum::FOLDSEEK_3DI_SCORES[st.as_usize()];
            State3Di::ALL
                .iter()
                .copied()
                .take(20)
                .filter(|&cand| Structural3DiGroup::from_state3di(cand) != g0)
                .max_by_key(|&cand| row[cand.as_usize()])
                .unwrap_or(st)
        };
        let mut homolog = globular.clone();
        for pos in [1usize, 4, 6, 17, 26] {
            homolog[pos] = best_cross_group_sub(globular[pos]);
        }

        let mut exact_q = Vec::new();
        extract_open_syncmers_3di(&globular, &mut exact_q);
        let mut expanded_q = Vec::new();
        expand_3di_open_syncmers_scored(
            &globular,
            State3DiNeighborExpansionConfig::default(),
            &mut expanded_q,
        );
        assert!(expanded_q.len() > exact_q.len());
        assert!(expanded_q.windows(2).all(|w| w[0].bucket < w[1].bucket));
        for &b in &exact_q {
            let idx = expanded_q
                .binary_search_by_key(&b, |s| s.bucket)
                .expect("every exact bucket must be preserved");
            assert_eq!(expanded_q[idx].seed_kind, SyncmerSeedKind::Exact);
        }

        let mut homolog_exact = Vec::new();
        extract_open_syncmers_3di(&homolog, &mut homolog_exact);
        let overlap_exact = homolog_exact
            .iter()
            .filter(|b| exact_q.binary_search(b).is_ok())
            .count();
        let overlap_expanded = homolog_exact
            .iter()
            .filter(|&b| expanded_q.binary_search_by_key(b, |s| s.bucket).is_ok())
            .count();
        assert!(
            overlap_expanded > overlap_exact,
            "matrix-guided 3Di expansion must increase homolog overlap ({overlap_expanded} vs {overlap_exact})"
        );
    }

    #[test]
    fn test_residue_x_never_seeds_syncmers_or_pssm_expansion() {
        let poly_x = vec![Residue::X; 30];
        let mut out = Vec::new();
        extract_open_syncmers_residues(&poly_x, &mut out);
        assert!(
            out.is_empty(),
            "30x X must never emit any syncmer buckets: {out:?}"
        );

        let pssm = QueryPssmProfile::from_query_blosum62_prior(&poly_x);
        expand_pssm_open_syncmers(
            &poly_x,
            &pssm,
            PssmSyncmerExpansionConfig::default(),
            &mut out,
        );
        assert!(
            out.is_empty(),
            "30x X must never emit PSSM-expanded syncmers: {out:?}"
        );

        // Interleaved X every 6 residues prevents any valid 7-mer window from forming
        let mut interleaved = vec![Residue::A; 24];
        interleaved[5] = Residue::X;
        interleaved[11] = Residue::X;
        interleaved[17] = Residue::X;
        extract_open_syncmers_residues(&interleaved, &mut out);
        assert!(
            out.is_empty(),
            "No 7-mer window spanning Residue::X may emit a syncmer: {out:?}"
        );
    }

    #[test]
    fn test_expand_pssm_open_syncmers_recalls_diverged_consensus_ge3_mutations() {
        use crate::types::{DeltaOp, SequenceDelta};
        use core::num::NonZeroU16;

        // Build a 35-aa conserved family consensus sequence and locate a strict t=2 open syncmer
        // window inside it, then mutate >= 4 distinct Murphy-8 groups inside that exact 7-mer in
        // `query` so single-query 1/2-step expansion can never reach the family syncmer.
        let consensus: Vec<Residue> = b"MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTK"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let (win_start, cons_bucket) = (0..=(consensus.len() - 7))
            .find_map(|start| {
                let mut bits21 = 0u32;
                for &r in &consensus[start..start + 7] {
                    bits21 = (bits21 << 3) | u32::from(MurphyGroup::from_residue(r) as u8);
                }
                let (sel, _, _) = classify_open_syncmer7(bits21);
                sel.map(|b| (start, b))
            })
            .expect("consensus must contain at least one strict open syncmer");

        let mut query = consensus.clone();
        // Flip 4 positions inside [win_start..win_start+7] to a different Murphy-8 group.
        let alt_for_group = |r: Residue| -> Residue {
            match MurphyGroup::from_residue(r) {
                MurphyGroup::Aliphatic => Residue::E,
                MurphyGroup::Small => Residue::K,
                MurphyGroup::Polar => Residue::F,
                MurphyGroup::Aromatic => Residue::A,
                MurphyGroup::AcidicAmide => Residue::I,
                MurphyGroup::Basic => Residue::S,
                MurphyGroup::Cysteine => Residue::P,
                MurphyGroup::Proline => Residue::W,
            }
        };
        let mut murphy_diffs = 0usize;
        for offset in [0usize, 1, 4, 6] {
            let orig = consensus[win_start + offset];
            let repl = alt_for_group(orig);
            assert_ne!(
                MurphyGroup::from_residue(orig),
                MurphyGroup::from_residue(repl)
            );
            query[win_start + offset] = repl;
            murphy_diffs += 1;
        }
        assert!(murphy_diffs >= 3);

        // Build a diverged family PSSM dominated by multiple distinct family members sharing the
        // conserved motif at [win_start..win_start+7] while differing slightly outside the motif.
        let delta = SequenceDelta {
            start_pos: 0,
            ops: vec![DeltaOp::Match {
                len: NonZeroU16::new(query.len() as u16).expect("non-zero"),
            }],
        };
        let mut fam_members: Vec<Vec<Residue>> = Vec::new();
        for m in 0..8usize {
            let mut seq = consensus.clone();
            // Introduce flanking diversity outside the conserved motif so Henikoff/alpha_c weights
            // are strongly informative at the conserved motif columns.
            for (flank, slot) in seq.iter_mut().enumerate() {
                if (flank < win_start || flank >= win_start + 7) && (flank + m) % 5 == 0 {
                    *slot = Residue::ALL[(slot.as_usize() + m + 1) % 20];
                }
            }
            fam_members.push(seq);
        }
        let pass1: Vec<(&[Residue], &SequenceDelta, u8)> = fam_members
            .iter()
            .map(|s| (s.as_slice(), &delta, 70u8))
            .collect();
        let pssm = QueryPssmProfile::from_pass1_centroids(&query, &pass1);

        let mut query_exact = Vec::new();
        extract_open_syncmers_residues(&query, &mut query_exact);
        assert!(
            query_exact.binary_search(&cons_bucket).is_err(),
            "mutated query must not already contain the conserved family consensus bucket"
        );

        let mut expanded = Vec::new();
        expand_pssm_open_syncmers(
            &query,
            &pssm,
            PssmSyncmerExpansionConfig {
                min_alt_log_odds: 1,
                max_mutations_per_window: 4,
                max_total_buckets: 256,
            },
            &mut expanded,
        );
        assert!(
            expanded.binary_search(&cons_bucket).is_ok(),
            "consensus-anchored expand_pssm_open_syncmers must recall family motif syncmer differing at >= 4 Murphy-8 positions"
        );
    }

    #[test]
    fn test_expand_pssm_open_syncmers_suppresses_low_complexity_and_preserves_exact() {
        // 1. Poly-E homopolymer & 2-group low-complexity repeat emit 0 expanded neighbor buckets.
        for low_comp in [
            vec![Residue::E; 30],
            (0..30)
                .map(|i| if i % 2 == 0 { Residue::E } else { Residue::L })
                .collect::<Vec<_>>(),
        ] {
            let pssm = QueryPssmProfile::from_query_blosum62_prior(&low_comp);
            let mut exact = Vec::new();
            extract_open_syncmers_residues(&low_comp, &mut exact);
            let mut expanded = Vec::new();
            expand_pssm_open_syncmers(
                &low_comp,
                &pssm,
                PssmSyncmerExpansionConfig::default(),
                &mut expanded,
            );
            assert_eq!(
                expanded, exact,
                "low-complexity query must emit 0 expanded neighbor buckets while preserving exact seeds"
            );
        }

        // 2. Exact query seeds are never truncated even when max_total_buckets < exact.len().
        let mut rng = 0x1234_5678_9ABC_DEF1u64;
        let long_q: Vec<Residue> = (0..600)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                Residue::ALL[(rng as usize) % 20]
            })
            .collect();
        let pssm = QueryPssmProfile::from_query_blosum62_prior(&long_q);
        let mut exact = Vec::new();
        extract_open_syncmers_residues(&long_q, &mut exact);
        assert!(exact.len() > 32);

        let mut expanded = Vec::new();
        expand_pssm_open_syncmers(
            &long_q,
            &pssm,
            PssmSyncmerExpansionConfig {
                min_alt_log_odds: 1,
                max_mutations_per_window: 4,
                max_total_buckets: 16,
            },
            &mut expanded,
        );
        assert_eq!(
            expanded, exact,
            "exact query open syncmers must never be silently truncated"
        );
    }
}
