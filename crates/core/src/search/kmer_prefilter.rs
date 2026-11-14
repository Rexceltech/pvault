//! Reduced-Alphabet 5-mer & Exact 3-mer Diagonal Prefilter (`pvault_core::search::kmer_prefilter`).

use crate::blosum::FOLDSEEK_3DI_SCORES;
use crate::packed::unpack_residue_at;
use crate::simd::{
    SimdBitmaskCounter16, max_u16_64, visit_packed_3di_5bit, visit_packed_residue_blocks_5bit,
};
use crate::types::{CentroidCol0, ModelAtomIdx0, QueryCol0, Residue, State3Di};
use core::num::NonZeroU16;
use core::ops::ControlFlow;

// ============================================================================
// Reduced-Alphabet 5-mer & Exact 3-mer Diagonal Prefilter
// ============================================================================

/// 8-class physicochemical amino acid grouping (Murphy-8 equivalence classes).
///
/// Uses `#[repr(u8)]` with discriminants `0..=7`, providing 248 compiler niches
/// (`size_of::<Option<MurphyGroup>>() == 1`) and 3-bit packing (`5 * 3 = 15 bits` per 5-mer).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MurphyGroup {
    /// Hydrophobic aliphatic (`L`, `V`, `I`, `M`, plus `J`).
    Aliphatic = 0,
    /// Small nonpolar (`A`, `G`).
    Small = 1,
    /// Polar uncharged hydroxyl/selenocysteine (`S`, `T`, plus `U`).
    Polar = 2,
    /// Aromatic (`F`, `Y`, `W`).
    Aromatic = 3,
    /// Acidic & amide (`E`, `D`, `N`, `Q`, plus `B`, `Z`, `X`).
    AcidicAmide = 4,
    /// Basic positive (`K`, `R`, `H`, plus `O`).
    Basic = 5,
    /// Disulfide-forming cysteine (`C`).
    Cysteine = 6,
    /// Cyclic imino proline (`P`).
    Proline = 7,
}

impl MurphyGroup {
    pub const COUNT: usize = 8;

    /// Maps any of the 26 `Residue` tokens to its 3-bit `MurphyGroup` via an exhaustive match.
    #[inline]
    #[must_use]
    pub const fn from_residue(res: Residue) -> Self {
        match res {
            Residue::I | Residue::L | Residue::M | Residue::V | Residue::J => Self::Aliphatic,
            Residue::A | Residue::G => Self::Small,
            Residue::S | Residue::T | Residue::U => Self::Polar,
            Residue::F | Residue::W | Residue::Y => Self::Aromatic,
            Residue::D
            | Residue::E
            | Residue::N
            | Residue::Q
            | Residue::B
            | Residue::Z
            | Residue::X => Self::AcidicAmide,
            Residue::H | Residue::K | Residue::R | Residue::O => Self::Basic,
            Residue::C => Self::Cysteine,
            Residue::P => Self::Proline,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// 32-entry constant lookup table mapping `Residue::as_u8() & 31` (`0..=25`) to its 3-bit `MurphyGroup` code (`0..=7`).
    pub const LUT_U16: [u16; 32] = {
        let mut lut = [0u16; 32];
        let mut i = 0usize;
        while i < Residue::ALL.len() {
            let r = Residue::ALL[i];
            lut[r.as_u8() as usize] = Self::from_residue(r).as_u16();
            i += 1;
        }
        lut
    };

    #[inline]
    #[must_use]
    pub const fn code_u16(res: Residue) -> u16 {
        Self::LUT_U16[(res.as_u8() as usize) & 31]
    }
}

/// 15-bit reduced-alphabet 5-mer key (`0..32,768`).
///
/// Distinct newtype from `Exact3Mer` so the compiler prevents indexing the 5-mer CSR table
/// with an `Exact3Mer` key or vice versa.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Murphy5Mer(u16);

impl Murphy5Mer {
    pub const SPACE: usize = 1 << 15; // 32,768
    pub const BITSET_WORDS: usize = Self::SPACE / 64; // 512 u64 words (4 KiB)
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Murphy5Mer::SPACE is 32,768 (1 << 15), so SPACE - 1 is 0x7FFF which fits in u16"
    )]
    const MASK: u16 = (Self::SPACE - 1) as u16;

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    #[inline]
    #[must_use]
    pub const fn word_and_mask(self) -> (usize, u64) {
        let idx = self.0 as usize;
        (idx >> 6, 1u64 << (idx & 63))
    }
}

/// 15-bit exact 3-mer key (`3 x 5-bit` `Residue` codes in `0..32,768`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Exact3Mer(u16);

impl Exact3Mer {
    pub const SPACE: usize = 1 << 15; // 32,768
    pub const BITSET_WORDS: usize = Self::SPACE / 64; // 512 u64 words (4 KiB)
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Exact3Mer::SPACE is 32,768 (1 << 15), so SPACE - 1 is 0x7FFF which fits in u16"
    )]
    const MASK: u16 = (Self::SPACE - 1) as u16;

    #[inline]
    #[must_use]
    pub const fn word_and_mask(self) -> (usize, u64) {
        let idx = self.0 as usize;
        (idx >> 6, 1u64 << (idx & 63))
    }
}

/// Stateful rolling 5-residue window over `MurphyGroup` codes.
///
/// Makes unprimed window reads (`< 5` residues seen) unrepresentable by returning `Option<Murphy5Mer>`.
#[derive(Copy, Clone, Debug, Default)]
pub struct RollingMurphy5Mer {
    bits: u16,
    primed: u8,
}

impl RollingMurphy5Mer {
    pub const WINDOW: usize = 5;

    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { bits: 0, primed: 0 }
    }

    /// Shifts a new `Residue` into the rolling 15-bit register, returning `Some(Murphy5Mer)`
    /// once at least 5 residues have been shifted in.
    #[inline]
    pub fn push(&mut self, res: Residue) -> Option<Murphy5Mer> {
        let grp = MurphyGroup::code_u16(res);
        self.bits = ((self.bits << 3) | grp) & Murphy5Mer::MASK;
        if (self.primed as usize) < Self::WINDOW {
            self.primed += 1;
        }
        if (self.primed as usize) == Self::WINDOW {
            Some(Murphy5Mer(self.bits))
        } else {
            None
        }
    }
}

/// Stateful rolling 3-residue window over exact 5-bit `Residue` codes.
#[derive(Copy, Clone, Debug, Default)]
pub struct RollingExact3Mer {
    bits: u16,
    primed: u8,
}

impl RollingExact3Mer {
    pub const WINDOW: usize = 3;

    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { bits: 0, primed: 0 }
    }

    /// Shifts a new `Residue` into the rolling 15-bit register, returning `Some(Exact3Mer)`
    /// once at least 3 residues have been shifted in.
    #[inline]
    pub fn push(&mut self, res: Residue) -> Option<Exact3Mer> {
        self.bits = ((self.bits << 5) | u16::from(res.as_u8())) & Exact3Mer::MASK;
        if (self.primed as usize) < Self::WINDOW {
            self.primed += 1;
        }
        if (self.primed as usize) == Self::WINDOW {
            Some(Exact3Mer(self.bits))
        } else {
            None
        }
    }
}

/// Quantized 6-bit diagonal band index (`0..64`) for `(CentroidCol0, QueryCol0)` offset accumulation.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct DiagonalBin(u8);

impl DiagonalBin {
    pub const COUNT: usize = 64;
    const MASK: i32 = 63;

    /// Computes the quantized diagonal band `((c_pos - q_pos) >> 3) & 63` from typed coordinates,
    /// preventing accidental transposition of query and centroid positions.
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_sign_loss,
        reason = "Bitwise AND with Self::MASK (63) restricts bin to 0..=63 before casting to u8"
    )]
    pub const fn from_positions(centroid_pos: CentroidCol0, query_pos: QueryCol0) -> Self {
        let diff = (centroid_pos.get() as i32).wrapping_sub(query_pos.get() as i32);
        let bin = (diff >> 3) & Self::MASK;
        Self(bin as u8)
    }

    /// Computes the quantized diagonal band `((t_pos - q_pos) >> 3) & 63` for 3Di target chain atoms vs. query positions.
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_sign_loss,
        reason = "Bitwise AND with Self::MASK (63) restricts bin to 0..=63 before casting to u8"
    )]
    pub const fn from_3di_positions(target_pos: ModelAtomIdx0, query_pos: QueryCol0) -> Self {
        let diff = (target_pos.get() as i32).wrapping_sub(query_pos.get() as i32);
        let bin = (diff >> 3) & Self::MASK;
        Self(bin as u8)
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Stack-allocated 64-bin diagonal hit accumulator (`128 bytes`, 2 CPU cache lines, 64-byte aligned).
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct DiagonalHistogram {
    bins: [u16; DiagonalBin::COUNT],
}

const _: () = assert!(core::mem::size_of::<DiagonalHistogram>() == 128);
const _: () = assert!(core::mem::align_of::<DiagonalHistogram>() == 64);

impl Default for DiagonalHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl DiagonalHistogram {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bins: [0u16; DiagonalBin::COUNT],
        }
    }

    #[inline]
    pub fn record_hit(&mut self, bin: DiagonalBin) {
        let slot = &mut self.bins[bin.as_usize()];
        *slot = slot.saturating_add(1);
    }

    #[inline]
    #[must_use]
    pub fn max_hits(&self) -> u16 {
        max_u16_64(&self.bins)
    }
}

/// Domain state tracking whether at least one 5-mer diagonal hit was recorded in a [`DiagonalHistogram`],
/// avoiding the 64-bin SIMD reduction (`max_u16_64`) on zero-hit targets.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DiagonalHitPresence {
    Empty,
    NonEmpty,
}

impl DiagonalHitPresence {
    #[inline]
    #[must_use]
    fn resolve_max_hits(self, hist: &DiagonalHistogram) -> u16 {
        match self {
            Self::Empty => 0,
            Self::NonEmpty => hist.max_hits(),
        }
    }
}

/// Cohesive per-candidate diagonal and trimer hit accumulator, bundling the
/// 64-byte-aligned [`DiagonalHistogram`], [`DiagonalHitPresence`] fast-path state, and `exact_3mer_hits`.
#[derive(Clone, Debug)]
struct PrefilterHitAccumulator {
    diag_hist: DiagonalHistogram,
    diag_presence: DiagonalHitPresence,
    exact_3mer_hits: u16,
}

impl PrefilterHitAccumulator {
    #[inline]
    #[must_use]
    const fn new() -> Self {
        Self {
            diag_hist: DiagonalHistogram::new(),
            diag_presence: DiagonalHitPresence::Empty,
            exact_3mer_hits: 0,
        }
    }

    #[inline]
    #[must_use]
    fn resolve_score(&self) -> PrefilterScore {
        PrefilterScore {
            best_diagonal_hits: self.diag_presence.resolve_max_hits(&self.diag_hist),
            exact_3mer_hits: self.exact_3mer_hits,
        }
    }

    #[inline]
    fn reset_presence_gated(&mut self) {
        self.exact_3mer_hits = 0;
        if self.diag_presence == DiagonalHitPresence::NonEmpty {
            self.diag_hist = DiagonalHistogram::new();
            self.diag_presence = DiagonalHitPresence::Empty;
        }
    }
}

thread_local! {
    static TLS_SINGLE_HIT_ACC: std::cell::Cell<Option<Box<PrefilterHitAccumulator>>> =
        const { std::cell::Cell::new(None) };
}

struct TlsPrefilterHitAccGuard {
    acc: Option<Box<PrefilterHitAccumulator>>,
}

impl TlsPrefilterHitAccGuard {
    #[inline]
    fn checkout() -> Self {
        let acc = TLS_SINGLE_HIT_ACC
            .with(std::cell::Cell::take)
            .unwrap_or_else(|| Box::new(PrefilterHitAccumulator::new()));
        Self { acc: Some(acc) }
    }
}

impl Drop for TlsPrefilterHitAccGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(mut acc) = self.acc.take() {
            acc.reset_presence_gated();
            TLS_SINGLE_HIT_ACC.with(|cell| {
                if let Some(existing) = cell.take() {
                    cell.set(Some(existing));
                } else {
                    cell.set(Some(acc));
                }
            });
        }
    }
}

#[inline]
fn with_tls_prefilter_hit_acc<R, F>(f: F) -> R
where
    F: FnOnce(&mut PrefilterHitAccumulator) -> R,
{
    let mut guard = TlsPrefilterHitAccGuard::checkout();
    let mut fallback;
    let acc_ref = if let Some(ref mut a) = guard.acc {
        a.as_mut()
    } else {
        fallback = PrefilterHitAccumulator::new();
        &mut fallback
    };
    f(acc_ref)
}

/// Cohesive domain score produced by `QueryKmerScorer` for a candidate centroid.
///
/// Ordered lexicographically by `best_diagonal_hits` (primary) then `exact_3mer_hits` (secondary).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrefilterScore {
    pub best_diagonal_hits: u16,
    pub exact_3mer_hits: u16,
}

impl PrefilterScore {
    /// Packs `(best_diagonal_hits DESC, exact_3mer_hits DESC, c_idx ASC)` losslessly into a
    /// single order-isomorphic `u64` key where smaller values rank better (`INV-SORT-CORE-1`).
    #[inline]
    #[must_use]
    pub fn pack_desc_u64(self, c_idx: u32) -> u64 {
        (u64::from(!self.best_diagonal_hits) << 48)
            | (u64::from(!self.exact_3mer_hits) << 32)
            | u64::from(c_idx)
    }
}

/// Domain outcome of evaluating a centroid against `QueryKmerScorer` (eliminating boolean blindness).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PrefilterOutcome {
    /// Either the query or the centroid has length `< 5`, so $k$-mer filtering is bypassed to
    /// guarantee zero false negatives on short peptides.
    ShortSequenceBypass,
    /// Centroid met the diagonal / trimer similarity threshold and should proceed to affine DP.
    Accepted(PrefilterScore),
    /// Centroid fell below the prefilter threshold and can be pruned without affine DP.
    Rejected(PrefilterScore),
}

impl PrefilterOutcome {
    /// Returns `true` if the centroid should proceed to affine-gap dynamic programming (`ShortSequenceBypass` or `Accepted`).
    #[inline]
    #[must_use]
    pub const fn is_candidate(self) -> bool {
        matches!(self, Self::ShortSequenceBypass | Self::Accepted(_))
    }

    /// Returns the underlying `PrefilterScore` (`PrefilterScore::default()` for `ShortSequenceBypass`).
    #[inline]
    #[must_use]
    pub const fn score(self) -> PrefilterScore {
        match self {
            Self::ShortSequenceBypass => PrefilterScore {
                best_diagonal_hits: 0,
                exact_3mer_hits: 0,
            },
            Self::Accepted(s) | Self::Rejected(s) => s,
        }
    }
}

/// Flat CSR query $k$-mer index for queries with `L_Q >= 5`.
#[derive(Clone, Debug)]
pub struct IndexedQueryKmers {
    query_len: NonZeroU16,
    /// CSR bucket offsets (`32,769` entries = `64 KiB` contiguous allocation).
    head_offsets: Box<[u16]>,
    /// Contiguous query start positions (`L_Q - 4` entries).
    positions: Vec<QueryCol0>,
    /// Exact 3-mer presence bitset (`512` `u64` words = `4 KiB`).
    exact_3mer_bits: Box<[u64]>,
    /// Reduced-alphabet 5-mer presence bitset (`512` `u64` words = `4 KiB`), keeping the hot
    /// per-residue presence working set at `8 KiB` (100% L1D-resident) and bypassing the `64 KiB`
    /// `head_offsets` lookup on >99% of centroid residues.
    murphy_5mer_bits: Box<[u64]>,
}

/// Maximum CSR posting list entries visited per centroid position to guarantee strict `O(L_C)`
/// worst-case runtime even on pathological homopolymer queries.
const MAX_POSTINGS_PER_KMER: usize = 16;

/// Reduced-alphabet 5-mer diagonal & exact 3-mer prefilter index over a query sequence `Q`.
///
/// Modeled as an Algebraic Data Type (`enum`) so queries shorter than 5 residues (`ShortBypass`)
/// perform **zero heap allocations** and automatically bypass $k$-mer pruning.
#[derive(Clone, Debug)]
pub enum QueryKmerScorer {
    /// Query has length `< 5`; $k$-mer prefiltering is bypassed (`0` heap bytes allocated).
    ShortBypass { query_len: u8 },
    /// Query has length `>= 5` (capped at `u16::MAX`), indexed in a flat 2-pass CSR table.
    Indexed(IndexedQueryKmers),
}

/// For any k-mer bucket with $k > \text{MAX\_POSTINGS\_PER\_KMER}$ (`16`) occurrences in the query,
/// compacts 16 evenly strided positions (`(j * (k - 1)) / 15` for $j \in 0..16$) into the first 16
/// slots of the bucket in-place (`0` heap allocations), spanning from the first N-terminal repeat
/// (`j = 0`) to the last C-terminal repeat (`j = 15`).
#[inline]
fn decimate_overflow_buckets_strided(
    head_offsets: &[u16],
    presence_bits: &[u64],
    positions: &mut [QueryCol0],
) {
    for (word_idx, &word) in presence_bits.iter().enumerate() {
        let mut w = word;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            w &= w - 1;
            let bucket = word_idx * 64 + bit;
            let start = usize::from(head_offsets[bucket]);
            let end = usize::from(head_offsets[bucket + 1]);
            let k = end.saturating_sub(start);
            if k > MAX_POSTINGS_PER_KMER {
                let bucket_slice = &mut positions[start..end];
                for j in 1..MAX_POSTINGS_PER_KMER {
                    let src_idx = (j * (k - 1)) / (MAX_POSTINGS_PER_KMER - 1);
                    bucket_slice[j] = bucket_slice[src_idx];
                }
            }
        }
    }
}

impl QueryKmerScorer {
    /// Builds a `QueryKmerScorer` in 2 linear `O(L_Q)` passes with zero jagged allocations.
    #[must_use]
    pub fn new(query: &[Residue]) -> Self {
        let capped_len = query.len().min(usize::from(u16::MAX));
        if capped_len < RollingMurphy5Mer::WINDOW {
            return Self::ShortBypass {
                query_len: u8::try_from(capped_len).unwrap_or(0),
            };
        }
        let query_slice = &query[..capped_len];
        let Some(query_len) = u16::try_from(capped_len).ok().and_then(NonZeroU16::new) else {
            return Self::ShortBypass { query_len: 0 };
        };

        let mut head_offsets = vec![0u16; Murphy5Mer::SPACE + 1].into_boxed_slice();
        let mut exact_3mer_bits = vec![0u64; Exact3Mer::BITSET_WORDS].into_boxed_slice();
        let mut murphy_5mer_bits = vec![0u64; Murphy5Mer::BITSET_WORDS].into_boxed_slice();

        // Pass 1: count Murphy5Mer frequencies and populate the 3-mer and 5-mer presence bitsets
        let mut m5_roller = RollingMurphy5Mer::new();
        let mut e3_roller = RollingExact3Mer::new();
        let mut has_overflow_bucket = false;
        for &res in query_slice {
            if let Some(e3) = e3_roller.push(res) {
                let (w, mask) = e3.word_and_mask();
                exact_3mer_bits[w] |= mask;
            }
            if let Some(m5) = m5_roller.push(res) {
                let (w, mask) = m5.word_and_mask();
                murphy_5mer_bits[w] |= mask;
                let slot = &mut head_offsets[m5.as_usize() + 1];
                *slot = slot.saturating_add(1);
                if usize::from(*slot) > MAX_POSTINGS_PER_KMER {
                    has_overflow_bucket = true;
                }
            }
        }

        // Prefix sum to convert counts into CSR bucket start offsets
        let mut running = 0u16;
        for slot in &mut *head_offsets {
            running = running.saturating_add(*slot);
            *slot = running;
        }

        // Pass 2: scatter query start positions into `positions` using `head_offsets` in-place
        let num_kmers = capped_len - (RollingMurphy5Mer::WINDOW - 1);
        let mut positions = vec![QueryCol0::ZERO; num_kmers];
        let mut m5_roller2 = RollingMurphy5Mer::new();
        for (idx, &res) in query_slice.iter().enumerate() {
            if let Some(m5) = m5_roller2.push(res) {
                let start_pos = QueryCol0::try_from_usize(idx + 1 - RollingMurphy5Mer::WINDOW)
                    .unwrap_or(QueryCol0::ZERO);
                let bucket = m5.as_usize();
                let dst = head_offsets[bucket] as usize;
                if let Some(cell) = positions.get_mut(dst) {
                    *cell = start_pos;
                }
                head_offsets[bucket] = head_offsets[bucket].saturating_add(1);
            }
        }
        // Restore CSR bucket start offsets after in-place write cursor advancement
        head_offsets.copy_within(0..Murphy5Mer::SPACE, 1);
        head_offsets[0] = 0;

        if has_overflow_bucket {
            decimate_overflow_buckets_strided(&head_offsets, &murphy_5mer_bits, &mut positions);
        }

        Self::Indexed(IndexedQueryKmers {
            query_len,
            head_offsets,
            positions,
            exact_3mer_bits,
            murphy_5mer_bits,
        })
    }

    #[inline]
    #[must_use]
    pub const fn query_len(&self) -> usize {
        match self {
            Self::ShortBypass { query_len } => *query_len as usize,
            Self::Indexed(ix) => ix.query_len.get() as usize,
        }
    }

    /// Scores an unpacked centroid slice `&[Residue]` in `O(L_C)` time with zero heap allocations.
    #[must_use]
    pub fn score_centroid(&self, centroid: &[Residue]) -> PrefilterScore {
        let Self::Indexed(ix) = self else {
            return PrefilterScore::default();
        };
        let capped_c_len = centroid.len().min(usize::from(u16::MAX));
        if capped_c_len < RollingExact3Mer::WINDOW {
            return PrefilterScore::default();
        }

        let slice = &centroid[..capped_c_len];
        with_tls_prefilter_hit_acc(|acc| {
            if slice.len() >= RollingMurphy5Mer::WINDOW {
                let (mut m5_bits, mut e3_bits) =
                    Self::prime_first_4(ix, slice[0], slice[1], slice[2], slice[3], acc);
                for (offset, &res) in slice[4..].iter().enumerate() {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "capped_c_len <= usize::from(u16::MAX) guarantees offset + 4 fits in u16"
                    )]
                    let c_idx_u16 = (offset + 4) as u16;
                    Self::step_residue_primed(ix, res, c_idx_u16, &mut m5_bits, &mut e3_bits, acc);
                }
            } else {
                let mut m5_roller = RollingMurphy5Mer::new();
                let mut e3_roller = RollingExact3Mer::new();
                for (c_idx, &res) in slice.iter().enumerate() {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "slice.len() < 5 fits in u16"
                    )]
                    let c_idx_u16 = c_idx as u16;
                    Self::step_residue(ix, res, c_idx_u16, &mut m5_roller, &mut e3_roller, acc);
                }
            }

            acc.resolve_score()
        })
    }

    /// Scores a 5-bit packed centroid slice directly in `O(L_C)` time with **zero heap allocations**.
    ///
    /// Safely terminates if `packed_aa` is truncated or encounters an out-of-range 5-bit code.
    #[must_use]
    pub fn score_packed_centroid(&self, packed_aa: &[u8], centroid_len: u16) -> PrefilterScore {
        let Self::Indexed(ix) = self else {
            return PrefilterScore::default();
        };
        if usize::from(centroid_len) < RollingExact3Mer::WINDOW {
            return PrefilterScore::default();
        }

        with_tls_prefilter_hit_acc(|acc| {
            let mut m5_bits = 0u16;
            let mut e3_bits = 0u16;

            let tail_start =
                visit_packed_residue_blocks_5bit(packed_aa, centroid_len, |base, block| {
                    if base == 0 {
                        let (m5, e3) =
                            Self::prime_first_4(ix, block[0], block[1], block[2], block[3], acc);
                        m5_bits = m5;
                        e3_bits = e3;
                        Self::step_residue_primed(ix, block[4], 4, &mut m5_bits, &mut e3_bits, acc);
                        Self::step_residue_primed(ix, block[5], 5, &mut m5_bits, &mut e3_bits, acc);
                        Self::step_residue_primed(ix, block[6], 6, &mut m5_bits, &mut e3_bits, acc);
                        Self::step_residue_primed(ix, block[7], 7, &mut m5_bits, &mut e3_bits, acc);
                    } else {
                        for (k, res) in block.into_iter().enumerate() {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "block has fixed length 8, so k is in 0..8"
                            )]
                            let k_u16 = k as u16;
                            Self::step_residue_primed(
                                ix,
                                res,
                                base + k_u16,
                                &mut m5_bits,
                                &mut e3_bits,
                                acc,
                            );
                        }
                    }
                });

            if tail_start > 0 {
                for c_idx in tail_start..centroid_len {
                    let Some(res) =
                        CentroidCol0::new(c_idx).and_then(|p| unpack_residue_at(packed_aa, p))
                    else {
                        break;
                    };
                    Self::step_residue_primed(ix, res, c_idx, &mut m5_bits, &mut e3_bits, acc);
                }
            } else {
                let mut m5_roller = RollingMurphy5Mer::new();
                let mut e3_roller = RollingExact3Mer::new();
                for c_idx in 0..centroid_len {
                    let Some(res) =
                        CentroidCol0::new(c_idx).and_then(|p| unpack_residue_at(packed_aa, p))
                    else {
                        break;
                    };
                    Self::step_residue(ix, res, c_idx, &mut m5_roller, &mut e3_roller, acc);
                }
            }

            acc.resolve_score()
        })
    }

    /// Evaluates an unpacked centroid against the prefilter threshold for `min_pct_id`.
    #[must_use]
    pub fn evaluate_centroid(&self, centroid: &[Residue], min_pct_id: u8) -> PrefilterOutcome {
        if self.query_len() < RollingMurphy5Mer::WINDOW
            || centroid.len() < RollingMurphy5Mer::WINDOW
        {
            return PrefilterOutcome::ShortSequenceBypass;
        }
        let score = self.score_centroid(centroid);
        self.classify_score(score, centroid.len(), min_pct_id)
    }

    /// Evaluates a 5-bit packed centroid slice directly against the prefilter threshold for `min_pct_id`.
    #[must_use]
    pub fn evaluate_packed_centroid(
        &self,
        packed_aa: &[u8],
        centroid_len: u16,
        min_pct_id: u8,
    ) -> PrefilterOutcome {
        if self.query_len() < RollingMurphy5Mer::WINDOW
            || usize::from(centroid_len) < RollingMurphy5Mer::WINDOW
        {
            return PrefilterOutcome::ShortSequenceBypass;
        }
        let score = self.score_packed_centroid(packed_aa, centroid_len);
        self.classify_score(score, usize::from(centroid_len), min_pct_id)
    }

    #[inline]
    fn classify_score(
        &self,
        score: PrefilterScore,
        centroid_len: usize,
        min_pct_id: u8,
    ) -> PrefilterOutcome {
        Self::classify_score_for_lengths(score, self.query_len(), centroid_len, min_pct_id)
    }

    #[inline]
    pub(crate) fn classify_score_for_lengths(
        score: PrefilterScore,
        query_len: usize,
        centroid_len: usize,
        min_pct_id: u8,
    ) -> PrefilterOutcome {
        let shorter = query_len.min(centroid_len);
        if shorter < RollingMurphy5Mer::WINDOW {
            return PrefilterOutcome::ShortSequenceBypass;
        }

        // Conservative threshold scaling with min_pct_id to preserve sensitivity while pruning unrelated families:
        // At >= 50% identity, require stronger diagonal coherence; at lower identity, accept >= 1 diagonal 5-mer or >= 2 exact 3-mers.
        let min_diag: u16 = if min_pct_id >= 70 {
            u16::try_from(((shorter * 15) / 100).clamp(2, 64)).unwrap_or(64)
        } else if min_pct_id >= 40 {
            u16::try_from(((shorter * 5) / 100).clamp(1, 32)).unwrap_or(32)
        } else {
            1
        };

        if score.best_diagonal_hits >= min_diag
            || score.exact_3mer_hits >= min_diag.saturating_add(1)
        {
            PrefilterOutcome::Accepted(score)
        } else {
            PrefilterOutcome::Rejected(score)
        }
    }

    #[inline]
    fn prime_first_4(
        ix: &IndexedQueryKmers,
        r0: Residue,
        r1: Residue,
        r2: Residue,
        r3: Residue,
        acc: &mut PrefilterHitAccumulator,
    ) -> (u16, u16) {
        let c0 = u16::from(r0.as_u8());
        let c1 = u16::from(r1.as_u8());
        let c2 = u16::from(r2.as_u8());
        let c3 = u16::from(r3.as_u8());

        let e3_2 = Exact3Mer(((c0 << 10) | (c1 << 5) | c2) & Exact3Mer::MASK);
        let (w2, mask2) = e3_2.word_and_mask();
        if (ix.exact_3mer_bits[w2] & mask2) != 0 {
            acc.exact_3mer_hits = acc.exact_3mer_hits.saturating_add(1);
        }

        let e3_3 = Exact3Mer(((c1 << 10) | (c2 << 5) | c3) & Exact3Mer::MASK);
        let (w3, mask3) = e3_3.word_and_mask();
        if (ix.exact_3mer_bits[w3] & mask3) != 0 {
            acc.exact_3mer_hits = acc.exact_3mer_hits.saturating_add(1);
        }

        let g0 = MurphyGroup::code_u16(r0);
        let g1 = MurphyGroup::code_u16(r1);
        let g2 = MurphyGroup::code_u16(r2);
        let g3 = MurphyGroup::code_u16(r3);
        let m5_bits = (g0 << 9) | (g1 << 6) | (g2 << 3) | g3;

        (m5_bits, e3_3.0)
    }

    #[inline]
    fn step_residue_primed(
        ix: &IndexedQueryKmers,
        res: Residue,
        c_idx: u16,
        m5_bits: &mut u16,
        e3_bits: &mut u16,
        acc: &mut PrefilterHitAccumulator,
    ) {
        let code = u16::from(res.as_u8());
        let next_e3 = ((*e3_bits << 5) | code) & Exact3Mer::MASK;
        *e3_bits = next_e3;
        let (ew, emask) = Exact3Mer(next_e3).word_and_mask();
        if (ix.exact_3mer_bits[ew] & emask) != 0 {
            acc.exact_3mer_hits = acc.exact_3mer_hits.saturating_add(1);
        }

        let grp = MurphyGroup::LUT_U16[(code as usize) & 31];
        let next_m5 = ((*m5_bits << 3) | grp) & Murphy5Mer::MASK;
        *m5_bits = next_m5;
        let m5 = Murphy5Mer(next_m5);
        let (mw, mmask) = m5.word_and_mask();
        if (ix.murphy_5mer_bits[mw] & mmask) != 0 {
            let c_start = CentroidCol0::new(c_idx - 4).unwrap_or(CentroidCol0::ZERO);
            let bucket = m5.as_usize();
            let start = ix.head_offsets[bucket] as usize;
            let end = (ix.head_offsets[bucket + 1] as usize).min(start + MAX_POSTINGS_PER_KMER);
            acc.diag_presence = DiagonalHitPresence::NonEmpty;
            for &q_pos in &ix.positions[start..end] {
                let bin = DiagonalBin::from_positions(c_start, q_pos);
                acc.diag_hist.record_hit(bin);
            }
        }
    }

    #[inline]
    fn step_residue(
        ix: &IndexedQueryKmers,
        res: Residue,
        c_idx: u16,
        m5_roller: &mut RollingMurphy5Mer,
        e3_roller: &mut RollingExact3Mer,
        acc: &mut PrefilterHitAccumulator,
    ) {
        if let Some(e3) = e3_roller.push(res) {
            let (w, mask) = e3.word_and_mask();
            if (ix.exact_3mer_bits[w] & mask) != 0 {
                acc.exact_3mer_hits = acc.exact_3mer_hits.saturating_add(1);
            }
        }
        if let Some(m5) = m5_roller.push(res) {
            let (mw, mmask) = m5.word_and_mask();
            if (ix.murphy_5mer_bits[mw] & mmask) != 0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "RollingMurphy5Mer::WINDOW is the constant 5, which fits in u16"
                )]
                let window_u16 = RollingMurphy5Mer::WINDOW as u16;
                let c_start =
                    CentroidCol0::new(c_idx + 1 - window_u16).unwrap_or(CentroidCol0::ZERO);
                let bucket = m5.as_usize();
                let start = ix.head_offsets[bucket] as usize;
                let end = (ix.head_offsets[bucket + 1] as usize).min(start + MAX_POSTINGS_PER_KMER);
                acc.diag_presence = DiagonalHitPresence::NonEmpty;
                for &q_pos in &ix.positions[start..end] {
                    let bin = DiagonalBin::from_positions(c_start, q_pos);
                    acc.diag_hist.record_hit(bin);
                }
            }
        }
    }
}

/// Maximum number of query/seed scorers fused into a [`MultiQueryKmerScorer`] (`1` query + up to `31` seeds).
pub const MAX_MULTI_SCORERS: usize = 32;

#[expect(
    clippy::cast_possible_truncation,
    reason = "MAX_MULTI_SCORERS is 32, which fits in u8"
)]
const DUMMY_SCORER_IDX: u8 = MAX_MULTI_SCORERS as u8;

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct MultiKmerPosting {
    scorer_idx: u8,
    has_overflow: u8,
    query_pos: QueryCol0,
}

impl MultiKmerPosting {
    const EMPTY: Self = Self {
        scorer_idx: DUMMY_SCORER_IDX,
        has_overflow: 0,
        query_pos: QueryCol0::ZERO,
    };
}

impl Default for MultiKmerPosting {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

const _: () = assert!(core::mem::size_of::<MultiKmerPosting>() == 4);

/// Fused L1-resident multi-seed $k$-mer prefilter scorer (`INV-KMER-MULTISCORER-L1-1`).
///
/// Unpacks each 5-bit packed candidate centroid in a **single pass** (`1x` instead of `17x`),
/// accumulating per-scorer exact 3-mer hit counts branchlessly in a 16-lane `u16` SIMD register
/// via `e3_masks_lo` (`64 KiB`), gating Murphy-10 5-mer hits through the `4 KiB` L1D-resident
/// `union_m5_bits` bitset, recording the first posting directly via `first_m5_posting` (`128 KiB`),
/// and consulting the overflow CSR (`overflow_head_offsets` + `overflow_postings`) only when
/// `p0.has_overflow != 0` (`< 1.5%` density).
#[derive(Clone, Debug)]
pub struct MultiQueryKmerScorer {
    has_short_bypass: bool,
    query_lens: Vec<u16>,
    union_m5_bits: Box<[u64]>,
    first_m5_posting: Box<[MultiKmerPosting]>,
    e3_masks_lo: Box<[u16]>,
    e3_masks_hi: Option<Box<[u16]>>,
    overflow_head_offsets: Vec<u32>,
    overflow_postings: Vec<MultiKmerPosting>,
}

struct MultiHitAccumulator {
    e3_hits: [u16; MAX_MULTI_SCORERS],
    diag_presence_mask: u32,
    diag_hists: [DiagonalHistogram; MAX_MULTI_SCORERS],
}

struct MultiKmerScanState<'a> {
    m5_bits: u16,
    e3_bits: u16,
    e3_lo: SimdBitmaskCounter16,
    e3_hi: SimdBitmaskCounter16,
    acc: &'a mut MultiHitAccumulator,
}

impl MultiHitAccumulator {
    #[inline]
    const fn new() -> Self {
        Self {
            e3_hits: [0u16; MAX_MULTI_SCORERS],
            diag_presence_mask: 0,
            diag_hists: [const { DiagonalHistogram::new() }; MAX_MULTI_SCORERS],
        }
    }

    #[inline]
    fn reset_presence_gated(&mut self, num_scorers: usize) {
        let n = num_scorers.min(MAX_MULTI_SCORERS);
        self.e3_hits[..n].fill(0);
        let mut mask = self.diag_presence_mask;
        while mask != 0 {
            let s_idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.diag_hists[s_idx] = DiagonalHistogram::new();
        }
        self.diag_presence_mask = 0;
    }
}

thread_local! {
    static TLS_MULTI_HIT_ACC: std::cell::Cell<Option<Box<MultiHitAccumulator>>> =
        const { std::cell::Cell::new(None) };
}

struct TlsMultiHitAccGuard {
    acc: Option<Box<MultiHitAccumulator>>,
    num_scorers: usize,
}

impl TlsMultiHitAccGuard {
    #[inline]
    fn checkout(num_scorers: usize) -> Self {
        let acc = TLS_MULTI_HIT_ACC
            .with(std::cell::Cell::take)
            .unwrap_or_else(|| Box::new(MultiHitAccumulator::new()));
        Self {
            acc: Some(acc),
            num_scorers,
        }
    }
}

impl Drop for TlsMultiHitAccGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(mut acc) = self.acc.take() {
            acc.reset_presence_gated(self.num_scorers);
            TLS_MULTI_HIT_ACC.with(|cell| {
                if let Some(existing) = cell.take() {
                    cell.set(Some(existing));
                } else {
                    cell.set(Some(acc));
                }
            });
        }
    }
}

#[inline]
fn with_tls_multi_hit_acc<R, F>(num_scorers: usize, f: F) -> R
where
    F: FnOnce(&mut MultiHitAccumulator) -> R,
{
    let mut guard = TlsMultiHitAccGuard::checkout(num_scorers);
    let mut fallback;
    let acc_ref = if let Some(ref mut a) = guard.acc {
        a.as_mut()
    } else {
        fallback = MultiHitAccumulator::new();
        &mut fallback
    };
    f(acc_ref)
}

impl MultiQueryKmerScorer {
    /// Builds a fused [`MultiQueryKmerScorer`] from up to [`MAX_MULTI_SCORERS`] individual
    /// [`QueryKmerScorer`] instances (`INV-KMER-MULTISCORER-L1-1`).
    #[must_use]
    pub fn from_scorers(scorers: &[QueryKmerScorer]) -> Self {
        let mut has_short_bypass = false;
        let mut indexed: Vec<&IndexedQueryKmers> =
            Vec::with_capacity(scorers.len().min(MAX_MULTI_SCORERS));
        for scorer in scorers {
            match scorer {
                QueryKmerScorer::ShortBypass { .. } => {
                    has_short_bypass = true;
                }
                QueryKmerScorer::Indexed(ix) => {
                    if indexed.len() < MAX_MULTI_SCORERS {
                        indexed.push(ix);
                    }
                }
            }
        }

        let query_lens: Vec<u16> = indexed.iter().map(|ix| ix.query_len.get()).collect();
        let mut union_m5_bits = vec![0u64; Murphy5Mer::BITSET_WORDS].into_boxed_slice();
        let mut first_m5_posting =
            vec![MultiKmerPosting::EMPTY; Murphy5Mer::SPACE].into_boxed_slice();
        let mut e3_masks_lo = vec![0u16; Exact3Mer::SPACE].into_boxed_slice();
        let mut e3_masks_hi =
            (indexed.len() > 16).then(|| vec![0u16; Exact3Mer::SPACE].into_boxed_slice());

        for (s_idx, ix) in indexed.iter().enumerate() {
            for (w_idx, &word) in ix.murphy_5mer_bits.iter().enumerate() {
                union_m5_bits[w_idx] |= word;
            }
            if s_idx < 16 {
                let s_bit = 1u16 << s_idx;
                for (w_idx, &word) in ix.exact_3mer_bits.iter().enumerate() {
                    if word == 0 {
                        continue;
                    }
                    let base_kmer = w_idx << 6;
                    let mut rem = word;
                    while rem != 0 {
                        let bit = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        e3_masks_lo[base_kmer + bit] |= s_bit;
                    }
                }
            } else if let Some(ref mut hi_table) = e3_masks_hi {
                let s_bit = 1u16 << (s_idx - 16);
                for (w_idx, &word) in ix.exact_3mer_bits.iter().enumerate() {
                    if word == 0 {
                        continue;
                    }
                    let base_kmer = w_idx << 6;
                    let mut rem = word;
                    while rem != 0 {
                        let bit = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        hi_table[base_kmer + bit] |= s_bit;
                    }
                }
            }
        }

        let (overflow_head_offsets, overflow_postings) =
            Self::build_m5_tables(&indexed, &mut first_m5_posting);

        Self {
            has_short_bypass,
            query_lens,
            union_m5_bits,
            first_m5_posting,
            e3_masks_lo,
            e3_masks_hi,
            overflow_head_offsets,
            overflow_postings,
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "s_idx < MAX_MULTI_SCORERS (32) fits in u8, and total postings across <=32 queries of len <=65535 fits in u32"
    )]
    fn build_m5_tables(
        indexed: &[&IndexedQueryKmers],
        first_m5_posting: &mut [MultiKmerPosting],
    ) -> (Vec<u32>, Vec<MultiKmerPosting>) {
        let mut bucket_counts = vec![0u32; Murphy5Mer::SPACE];
        for ix in indexed {
            for (w_idx, &word) in ix.murphy_5mer_bits.iter().enumerate() {
                if word == 0 {
                    continue;
                }
                let base_kmer = w_idx << 6;
                let mut rem = word;
                while rem != 0 {
                    let bit = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let bucket = base_kmer + bit;
                    let start = ix.head_offsets[bucket] as usize;
                    let end =
                        (ix.head_offsets[bucket + 1] as usize).min(start + MAX_POSTINGS_PER_KMER);
                    bucket_counts[bucket] =
                        bucket_counts[bucket].saturating_add((end - start) as u32);
                }
            }
        }

        let mut overflow_head_offsets = vec![0u32; Murphy5Mer::SPACE + 1];
        let mut running = 0u32;
        for (bucket, &count) in bucket_counts.iter().enumerate() {
            overflow_head_offsets[bucket] = running;
            if count > 1 {
                running = running.saturating_add(count - 1);
            }
        }
        overflow_head_offsets[Murphy5Mer::SPACE] = running;

        let mut write_cursors = overflow_head_offsets[..Murphy5Mer::SPACE].to_vec();
        let mut overflow_postings = vec![MultiKmerPosting::EMPTY; running as usize];
        for (s_idx, ix) in indexed.iter().enumerate() {
            let s_u8 = s_idx as u8;
            for (w_idx, &word) in ix.murphy_5mer_bits.iter().enumerate() {
                if word == 0 {
                    continue;
                }
                let base_kmer = w_idx << 6;
                let mut rem = word;
                while rem != 0 {
                    let bit = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let bucket = base_kmer + bit;
                    let start = ix.head_offsets[bucket] as usize;
                    let end =
                        (ix.head_offsets[bucket + 1] as usize).min(start + MAX_POSTINGS_PER_KMER);
                    let has_overflow = u8::from(bucket_counts[bucket] > 1);
                    for &query_pos in &ix.positions[start..end] {
                        if first_m5_posting[bucket].scorer_idx == DUMMY_SCORER_IDX {
                            first_m5_posting[bucket] = MultiKmerPosting {
                                scorer_idx: s_u8,
                                has_overflow,
                                query_pos,
                            };
                        } else {
                            let dst = write_cursors[bucket] as usize;
                            overflow_postings[dst] = MultiKmerPosting {
                                scorer_idx: s_u8,
                                has_overflow: 0,
                                query_pos,
                            };
                            write_cursors[bucket] = (dst + 1) as u32;
                        }
                    }
                }
            }
        }

        (overflow_head_offsets, overflow_postings)
    }

    /// Evaluates a 5-bit packed centroid slice against all fused scorers in a single unpacking pass,
    /// returning `(accepted, best_score)` identical to evaluating each [`QueryKmerScorer`] in turn
    /// (`INV-KMER-MULTISCORER-L1-1`).
    #[must_use]
    pub fn evaluate_packed_centroid(
        &self,
        packed_aa: &[u8],
        centroid_len: u16,
        min_pct_id: u8,
    ) -> (bool, PrefilterScore) {
        if usize::from(centroid_len) < RollingMurphy5Mer::WINDOW {
            let accepted = self.has_short_bypass || !self.query_lens.is_empty();
            return (accepted, PrefilterScore::default());
        }
        if self.query_lens.is_empty() {
            return (self.has_short_bypass, PrefilterScore::default());
        }

        with_tls_multi_hit_acc(self.query_lens.len(), |acc| {
            let mut state = MultiKmerScanState {
                m5_bits: 0,
                e3_bits: 0,
                e3_lo: SimdBitmaskCounter16::new(),
                e3_hi: SimdBitmaskCounter16::new(),
                acc,
            };

            let tail_start =
                visit_packed_residue_blocks_5bit(packed_aa, centroid_len, |base, block| {
                    if base == 0 {
                        self.prime_first_4(block[0], block[1], block[2], block[3], &mut state);
                        self.step_residue_primed(block[4], 4, &mut state);
                        self.step_residue_primed(block[5], 5, &mut state);
                        self.step_residue_primed(block[6], 6, &mut state);
                        self.step_residue_primed(block[7], 7, &mut state);
                    } else {
                        self.step_block_8_primed(block, base, &mut state);
                    }
                });

            if tail_start > 0 {
                for c_idx in tail_start..centroid_len {
                    let Some(res) =
                        CentroidCol0::new(c_idx).and_then(|p| unpack_residue_at(packed_aa, p))
                    else {
                        break;
                    };
                    self.step_residue_primed(res, c_idx, &mut state);
                }
            } else {
                let mut m5_roller = RollingMurphy5Mer::new();
                let mut e3_roller = RollingExact3Mer::new();
                for c_idx in 0..centroid_len {
                    let Some(res) =
                        CentroidCol0::new(c_idx).and_then(|p| unpack_residue_at(packed_aa, p))
                    else {
                        break;
                    };
                    self.step_residue(res, c_idx, &mut m5_roller, &mut e3_roller, &mut state);
                }
            }

            let mut e3_lo_arr = [0u16; 16];
            state.e3_lo.store_into(&mut e3_lo_arr);
            let lo_len = self.query_lens.len().min(16);
            state.acc.e3_hits[..lo_len].copy_from_slice(&e3_lo_arr[..lo_len]);
            if self.e3_masks_hi.is_some() {
                let mut e3_hi_arr = [0u16; 16];
                state.e3_hi.store_into(&mut e3_hi_arr);
                let hi_len = self.query_lens.len().saturating_sub(16).min(16);
                state.acc.e3_hits[16..16 + hi_len].copy_from_slice(&e3_hi_arr[..hi_len]);
            }

            let mut accepted = self.has_short_bypass;
            let mut best_score = PrefilterScore::default();
            let c_len_usize = usize::from(centroid_len);
            for (s_idx, &q_len) in self.query_lens.iter().enumerate() {
                let best_diagonal_hits = if (state.acc.diag_presence_mask & (1u32 << s_idx)) != 0 {
                    state.acc.diag_hists[s_idx].max_hits()
                } else {
                    0
                };
                let score = PrefilterScore {
                    best_diagonal_hits,
                    exact_3mer_hits: state.acc.e3_hits[s_idx],
                };
                let outcome = QueryKmerScorer::classify_score_for_lengths(
                    score,
                    usize::from(q_len),
                    c_len_usize,
                    min_pct_id,
                );
                if outcome.is_candidate() {
                    accepted = true;
                    let s = outcome.score();
                    if s > best_score {
                        best_score = s;
                    }
                }
            }

            (accepted, best_score)
        })
    }

    #[inline]
    fn record_e3_hit(&self, e3: Exact3Mer, state: &mut MultiKmerScanState<'_>) {
        let idx = e3.0 as usize;
        state.e3_lo.accumulate_mask(self.e3_masks_lo[idx]);
        if let Some(ref hi_masks) = self.e3_masks_hi {
            state.e3_hi.accumulate_mask(hi_masks[idx]);
        }
    }

    #[inline]
    fn record_m5_hit(&self, m5: Murphy5Mer, c_start: CentroidCol0, acc: &mut MultiHitAccumulator) {
        let (mw, mmask) = m5.word_and_mask();
        if (self.union_m5_bits[mw] & mmask) != 0 {
            let bucket = m5.as_usize();
            let p0 = self.first_m5_posting[bucket];
            let s0 = usize::from(p0.scorer_idx);
            acc.diag_presence_mask |= 1u32 << s0;
            let bin0 = DiagonalBin::from_positions(c_start, p0.query_pos);
            acc.diag_hists[s0].record_hit(bin0);
            if p0.has_overflow != 0 {
                let start = self.overflow_head_offsets[bucket] as usize;
                let end = self.overflow_head_offsets[bucket + 1] as usize;
                for &posting in &self.overflow_postings[start..end] {
                    let s = usize::from(posting.scorer_idx);
                    acc.diag_presence_mask |= 1u32 << s;
                    let bin = DiagonalBin::from_positions(c_start, posting.query_pos);
                    acc.diag_hists[s].record_hit(bin);
                }
            }
        }
    }

    #[inline]
    fn step_block_8_primed(
        &self,
        block: [Residue; 8],
        base: u16,
        state: &mut MultiKmerScanState<'_>,
    ) {
        let mut e3_bits = state.e3_bits;
        let mut m5_bits = state.m5_bits;
        let mut lo_masks = [0u16; 8];
        let mut e3_indices = [0usize; 8];
        for (k, res) in block.into_iter().enumerate() {
            let code = u16::from(res.as_u8());
            e3_bits = ((e3_bits << 5) | code) & Exact3Mer::MASK;
            let idx = e3_bits as usize;
            e3_indices[k] = idx;
            lo_masks[k] = self.e3_masks_lo[idx];

            let grp = MurphyGroup::LUT_U16[(code as usize) & 31];
            m5_bits = ((m5_bits << 3) | grp) & Murphy5Mer::MASK;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "block has fixed length 8, so k is in 0..8"
            )]
            let k_u16 = k as u16;
            self.record_m5_hit(
                Murphy5Mer(m5_bits),
                CentroidCol0::new(base + k_u16 - 4).unwrap_or(CentroidCol0::ZERO),
                state.acc,
            );
        }
        state.e3_bits = e3_bits;
        state.m5_bits = m5_bits;
        state.e3_lo.accumulate_masks_8(lo_masks);
        if let Some(ref hi_table) = self.e3_masks_hi {
            let hi_masks = [
                hi_table[e3_indices[0]],
                hi_table[e3_indices[1]],
                hi_table[e3_indices[2]],
                hi_table[e3_indices[3]],
                hi_table[e3_indices[4]],
                hi_table[e3_indices[5]],
                hi_table[e3_indices[6]],
                hi_table[e3_indices[7]],
            ];
            state.e3_hi.accumulate_masks_8(hi_masks);
        }
    }

    #[inline]
    fn prime_first_4(
        &self,
        r0: Residue,
        r1: Residue,
        r2: Residue,
        r3: Residue,
        state: &mut MultiKmerScanState<'_>,
    ) {
        let c0 = u16::from(r0.as_u8());
        let c1 = u16::from(r1.as_u8());
        let c2 = u16::from(r2.as_u8());
        let c3 = u16::from(r3.as_u8());

        let e3_2 = Exact3Mer(((c0 << 10) | (c1 << 5) | c2) & Exact3Mer::MASK);
        self.record_e3_hit(e3_2, state);

        let e3_3 = Exact3Mer(((c1 << 10) | (c2 << 5) | c3) & Exact3Mer::MASK);
        self.record_e3_hit(e3_3, state);

        let g0 = MurphyGroup::code_u16(r0);
        let g1 = MurphyGroup::code_u16(r1);
        let g2 = MurphyGroup::code_u16(r2);
        let g3 = MurphyGroup::code_u16(r3);
        state.m5_bits = (g0 << 9) | (g1 << 6) | (g2 << 3) | g3;
        state.e3_bits = e3_3.0;
    }

    #[inline]
    fn step_residue_primed(&self, res: Residue, c_idx: u16, state: &mut MultiKmerScanState<'_>) {
        let code = u16::from(res.as_u8());
        let next_e3 = ((state.e3_bits << 5) | code) & Exact3Mer::MASK;
        state.e3_bits = next_e3;
        self.record_e3_hit(Exact3Mer(next_e3), state);

        let grp = MurphyGroup::LUT_U16[(code as usize) & 31];
        let next_m5 = ((state.m5_bits << 3) | grp) & Murphy5Mer::MASK;
        state.m5_bits = next_m5;
        self.record_m5_hit(
            Murphy5Mer(next_m5),
            CentroidCol0::new(c_idx - 4).unwrap_or(CentroidCol0::ZERO),
            state.acc,
        );
    }

    #[inline]
    fn step_residue(
        &self,
        res: Residue,
        c_idx: u16,
        m5_roller: &mut RollingMurphy5Mer,
        e3_roller: &mut RollingExact3Mer,
        state: &mut MultiKmerScanState<'_>,
    ) {
        if let Some(e3) = e3_roller.push(res) {
            self.record_e3_hit(e3, state);
        }
        if let Some(m5) = m5_roller.push(res) {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "RollingMurphy5Mer::WINDOW is the constant 5, which fits in u16"
            )]
            let window_u16 = RollingMurphy5Mer::WINDOW as u16;
            self.record_m5_hit(
                m5,
                CentroidCol0::new(c_idx + 1 - window_u16).unwrap_or(CentroidCol0::ZERO),
                state.acc,
            );
        }
    }
}

// ============================================================================
// State3Di Structural 5-mer & Exact 3-mer Diagonal Prefilter
// ============================================================================

/// 8-class topological `State3Di` grouping (`0..=7`, 3 bits per token -> 15-bit 5-mer key).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Structural3DiGroup {
    /// Extended/sheet curvature with backward tertiary partner (`S0`, `S1`, `S2`).
    ExtBackward = 0,
    /// Extended/sheet curvature with mid-backward tertiary partner (`S3`, `S4`).
    ExtMidBack = 1,
    /// Extended/sheet curvature with mid-forward tertiary partner (`S5`, `S6`).
    ExtMidFwd = 2,
    /// Extended/sheet curvature with forward tertiary partner (`S7`, `S8`, `S9`).
    ExtForward = 3,
    /// Helical/turn curvature with backward tertiary partner (`S10`, `S11`, `S12`).
    HelixBackward = 4,
    /// Helical/turn curvature with mid-backward tertiary partner (`S13`, `S14`).
    HelixMidBack = 5,
    /// Helical/turn curvature with mid-forward tertiary partner (`S15`, `S16`).
    HelixMidFwd = 6,
    /// Helical/turn curvature with forward tertiary partner (`S17`, `S18`, `S19`, `Unknown`).
    HelixForward = 7,
}

impl Structural3DiGroup {
    pub const COUNT: usize = 8;

    #[inline]
    #[must_use]
    pub const fn from_state3di(st: State3Di) -> Self {
        match st {
            State3Di::S0 | State3Di::S1 | State3Di::S2 => Self::ExtBackward,
            State3Di::S3 | State3Di::S4 => Self::ExtMidBack,
            State3Di::S5 | State3Di::S6 => Self::ExtMidFwd,
            State3Di::S7 | State3Di::S8 | State3Di::S9 => Self::ExtForward,
            State3Di::S10 | State3Di::S11 | State3Di::S12 => Self::HelixBackward,
            State3Di::S13 | State3Di::S14 => Self::HelixMidBack,
            State3Di::S15 | State3Di::S16 => Self::HelixMidFwd,
            State3Di::S17 | State3Di::S18 | State3Di::S19 | State3Di::Unknown => Self::HelixForward,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// 32-entry constant lookup table mapping `State3Di::as_u8() & 31` (`0..=20`) to its 3-bit `Structural3DiGroup` code (`0..=7`).
    pub const LUT_U16: [u16; 32] = {
        let mut lut = [Self::HelixForward as u16; 32];
        let mut i = 0usize;
        while i < State3Di::ALL.len() {
            let st = State3Di::ALL[i];
            lut[st.as_u8() as usize] = Self::from_state3di(st).as_u16();
            i += 1;
        }
        lut
    };

    #[inline]
    #[must_use]
    pub const fn code_u16(st: State3Di) -> u16 {
        Self::LUT_U16[(st.as_u8() as usize) & 31]
    }
}

/// 15-bit reduced-alphabet `State3Di` 5-mer key (`0..32,768`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct State3Di5Mer(u16);

impl State3Di5Mer {
    pub const SPACE: usize = 1 << 15;
    pub const BITSET_WORDS: usize = Self::SPACE / 64;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "State3Di5Mer::SPACE is 32,768 (1 << 15), so SPACE - 1 is 0x7FFF which fits in u16"
    )]
    const MASK: u16 = (Self::SPACE - 1) as u16;

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    #[inline]
    #[must_use]
    pub const fn word_and_mask(self) -> (usize, u64) {
        let idx = self.0 as usize;
        (idx >> 6, 1u64 << (idx & 63))
    }
}

/// 15-bit exact `State3Di` 3-mer key (`3 x 5-bit` `State3Di` codes in `0..32,768`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Exact3Di3Mer(u16);

impl Exact3Di3Mer {
    pub const SPACE: usize = 1 << 15;
    pub const BITSET_WORDS: usize = Self::SPACE / 64;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Exact3Di3Mer::SPACE is 32,768 (1 << 15), so SPACE - 1 is 0x7FFF which fits in u16"
    )]
    const MASK: u16 = (Self::SPACE - 1) as u16;

    #[inline]
    #[must_use]
    pub const fn word_and_mask(self) -> (usize, u64) {
        let idx = self.0 as usize;
        (idx >> 6, 1u64 << (idx & 63))
    }
}

/// Stateful rolling 5-token window over `Structural3DiGroup` codes.
#[derive(Copy, Clone, Debug, Default)]
pub struct Rolling3Di5Mer {
    bits: u16,
    primed: u8,
}

impl Rolling3Di5Mer {
    pub const WINDOW: usize = 5;

    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { bits: 0, primed: 0 }
    }

    #[inline]
    pub fn push(&mut self, st: State3Di) -> Option<State3Di5Mer> {
        if st == State3Di::Unknown {
            self.bits = 0;
            self.primed = 0;
            return None;
        }
        let grp = Structural3DiGroup::code_u16(st);
        self.bits = ((self.bits << 3) | grp) & State3Di5Mer::MASK;
        if (self.primed as usize) < Self::WINDOW {
            self.primed += 1;
        }
        if (self.primed as usize) == Self::WINDOW {
            Some(State3Di5Mer(self.bits))
        } else {
            None
        }
    }
}

/// Stateful rolling 3-token window over exact 5-bit `State3Di` codes.
#[derive(Copy, Clone, Debug, Default)]
pub struct RollingExact3Di3Mer {
    bits: u16,
    primed: u8,
}

impl RollingExact3Di3Mer {
    pub const WINDOW: usize = 3;

    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { bits: 0, primed: 0 }
    }

    #[inline]
    pub fn push(&mut self, st: State3Di) -> Option<Exact3Di3Mer> {
        if st == State3Di::Unknown {
            self.bits = 0;
            self.primed = 0;
            return None;
        }
        self.bits = ((self.bits << 5) | u16::from(st.as_u8())) & Exact3Di3Mer::MASK;
        if (self.primed as usize) < Self::WINDOW {
            self.primed += 1;
        }
        if (self.primed as usize) == Self::WINDOW {
            Some(Exact3Di3Mer(self.bits))
        } else {
            None
        }
    }
}

/// Flat CSR query `State3Di` $k$-mer index for queries with `L_Q >= 5`.
#[derive(Clone, Debug)]
pub struct IndexedQuery3DiKmers {
    query_len: NonZeroU16,
    head_offsets: Box<[u16]>,
    positions: Vec<QueryCol0>,
    exact_3mer_bits: Box<[u64]>,
    structural_5mer_bits: Box<[u64]>,
}

/// Zero-allocation `State3Di` 5-mer diagonal & exact 3-mer prefilter over a query's 3Di profile.
#[derive(Clone, Debug)]
pub enum Query3DiScorer {
    ShortBypass { query_len: u8 },
    Indexed(IndexedQuery3DiKmers),
}

impl Query3DiScorer {
    #[inline]
    fn insert_3mer_with_neighbors(
        e3: Exact3Di3Mer,
        scores_3di: &[[i8; 21]; 21],
        exact_3mer_bits: &mut [u64],
    ) {
        let (w, mask) = e3.word_and_mask();
        exact_3mer_bits[w] |= mask;

        let raw = e3.0;
        let a = ((raw >> 10) & 0x1F) as usize;
        let b = ((raw >> 5) & 0x1F) as usize;
        let c = (raw & 0x1F) as usize;
        if a >= 20 || b >= 20 || c >= 20 {
            return;
        }

        let row_a = &scores_3di[a][..20];
        let row_b = &scores_3di[b][..20];
        let row_c = &scores_3di[c][..20];

        for (alt, ((&sa, &sb), &sc)) in row_a.iter().zip(row_b).zip(row_c).enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "alt is in 0..20 which fits in u16"
            )]
            let alt_u16 = alt as u16;
            if sa >= 2 {
                let nb = Exact3Di3Mer((alt_u16 << 10) | (raw & 0x03FF));
                let (nw, nmask) = nb.word_and_mask();
                exact_3mer_bits[nw] |= nmask;
            }
            if sb >= 2 {
                let nb = Exact3Di3Mer((raw & 0x7C1F) | (alt_u16 << 5));
                let (nw, nmask) = nb.word_and_mask();
                exact_3mer_bits[nw] |= nmask;
            }
            if sc >= 2 {
                let nb = Exact3Di3Mer((raw & 0x7FE0) | alt_u16);
                let (nw, nmask) = nb.word_and_mask();
                exact_3mer_bits[nw] |= nmask;
            }
        }
    }

    /// Builds a `Query3DiScorer` in 2 linear `O(L_Q)` passes with zero jagged allocations,
    /// using the compiled `FOLDSEEK_3DI_SCORES` substitution matrix for 3-mer neighbor expansion.
    #[must_use]
    pub fn new(query_3di: &[State3Di]) -> Self {
        Self::with_scores(query_3di, &FOLDSEEK_3DI_SCORES)
    }

    /// Builds a `Query3DiScorer` using an explicit $21 \times 21$ `scores_3di` log-odds matrix
    /// for 3-mer neighbor expansion (`scores_3di[x][alt] >= 2`).
    #[must_use]
    pub fn with_scores(query_3di: &[State3Di], scores_3di: &[[i8; 21]; 21]) -> Self {
        let capped_len = query_3di.len().min(usize::from(u16::MAX));
        if capped_len < Rolling3Di5Mer::WINDOW {
            return Self::ShortBypass {
                query_len: u8::try_from(capped_len).unwrap_or(0),
            };
        }
        let query_slice = &query_3di[..capped_len];
        let Some(query_len) = u16::try_from(capped_len).ok().and_then(NonZeroU16::new) else {
            return Self::ShortBypass { query_len: 0 };
        };

        let mut head_offsets = vec![0u16; State3Di5Mer::SPACE + 1].into_boxed_slice();
        let mut exact_3mer_bits = vec![0u64; Exact3Di3Mer::BITSET_WORDS].into_boxed_slice();
        let mut structural_5mer_bits = vec![0u64; State3Di5Mer::BITSET_WORDS].into_boxed_slice();

        let mut s5_roller = Rolling3Di5Mer::new();
        let mut e3_roller = RollingExact3Di3Mer::new();
        let mut has_overflow_bucket = false;
        for &st in query_slice {
            if let Some(e3) = e3_roller.push(st) {
                Self::insert_3mer_with_neighbors(e3, scores_3di, &mut exact_3mer_bits);
            }
            if let Some(s5) = s5_roller.push(st) {
                let (w, mask) = s5.word_and_mask();
                structural_5mer_bits[w] |= mask;
                let slot = &mut head_offsets[s5.as_usize() + 1];
                *slot = slot.saturating_add(1);
                if usize::from(*slot) > MAX_POSTINGS_PER_KMER {
                    has_overflow_bucket = true;
                }
            }
        }

        let mut running = 0u16;
        for slot in &mut *head_offsets {
            running = running.saturating_add(*slot);
            *slot = running;
        }

        if running == 0 {
            return Self::ShortBypass {
                query_len: u8::try_from(capped_len.min(usize::from(u8::MAX))).unwrap_or(u8::MAX),
            };
        }

        let num_kmers = usize::from(running);
        let mut positions = vec![QueryCol0::ZERO; num_kmers];
        let mut s5_roller2 = Rolling3Di5Mer::new();
        for (idx, &st) in query_slice.iter().enumerate() {
            if let Some(s5) = s5_roller2.push(st) {
                let start_pos = QueryCol0::try_from_usize(idx + 1 - Rolling3Di5Mer::WINDOW)
                    .unwrap_or(QueryCol0::ZERO);
                let bucket = s5.as_usize();
                let dst = head_offsets[bucket] as usize;
                if let Some(cell) = positions.get_mut(dst) {
                    *cell = start_pos;
                }
                head_offsets[bucket] = head_offsets[bucket].saturating_add(1);
            }
        }
        head_offsets.copy_within(0..State3Di5Mer::SPACE, 1);
        head_offsets[0] = 0;

        if has_overflow_bucket {
            decimate_overflow_buckets_strided(&head_offsets, &structural_5mer_bits, &mut positions);
        }

        Self::Indexed(IndexedQuery3DiKmers {
            query_len,
            head_offsets,
            positions,
            exact_3mer_bits,
            structural_5mer_bits,
        })
    }

    #[inline]
    #[must_use]
    pub const fn query_len(&self) -> usize {
        match self {
            Self::ShortBypass { query_len } => *query_len as usize,
            Self::Indexed(ix) => ix.query_len.get() as usize,
        }
    }

    /// Scores a 5-bit packed `State3Di` slice directly in `O(L_T)` time with **zero heap allocations**.
    #[must_use]
    pub fn score_packed_3di(&self, packed_3di: &[u8], target_len: u16) -> PrefilterScore {
        let Self::Indexed(ix) = self else {
            return PrefilterScore::default();
        };
        if usize::from(target_len) < RollingExact3Di3Mer::WINDOW {
            return PrefilterScore::default();
        }

        with_tls_prefilter_hit_acc(|acc| {
            let mut s5_roller = Rolling3Di5Mer::new();
            let mut e3_roller = RollingExact3Di3Mer::new();

            let _ = visit_packed_3di_5bit(packed_3di, target_len, |t_idx, st| {
                Self::step_state3di(ix, st, t_idx, &mut s5_roller, &mut e3_roller, acc);
                ControlFlow::Continue(())
            });

            acc.resolve_score()
        })
    }

    #[inline]
    fn step_state3di(
        ix: &IndexedQuery3DiKmers,
        st: State3Di,
        t_idx: u16,
        s5_roller: &mut Rolling3Di5Mer,
        e3_roller: &mut RollingExact3Di3Mer,
        acc: &mut PrefilterHitAccumulator,
    ) {
        if let Some(e3) = e3_roller.push(st) {
            let (w, mask) = e3.word_and_mask();
            if (ix.exact_3mer_bits[w] & mask) != 0 {
                acc.exact_3mer_hits = acc.exact_3mer_hits.saturating_add(1);
            }
        }
        if let Some(s5) = s5_roller.push(st) {
            let (sw, smask) = s5.word_and_mask();
            if (ix.structural_5mer_bits[sw] & smask) != 0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "Rolling3Di5Mer::WINDOW is the constant 5, which fits in u16"
                )]
                let window_u16 = Rolling3Di5Mer::WINDOW as u16;
                let t_start =
                    ModelAtomIdx0::new(t_idx + 1 - window_u16).unwrap_or(ModelAtomIdx0::ZERO);
                let bucket = s5.as_usize();
                let start = ix.head_offsets[bucket] as usize;
                let end = (ix.head_offsets[bucket + 1] as usize).min(start + MAX_POSTINGS_PER_KMER);
                acc.diag_presence = DiagonalHitPresence::NonEmpty;
                for &q_pos in &ix.positions[start..end] {
                    let bin = DiagonalBin::from_3di_positions(t_start, q_pos);
                    acc.diag_hist.record_hit(bin);
                }
            }
        }
    }
}

#[cfg(test)]
mod multi_scorer_tests {
    use super::{MultiQueryKmerScorer, QueryKmerScorer};
    use crate::packed::pack_residues_5bit;
    use crate::types::Residue;

    fn parse_seq(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    #[test]
    fn multi_query_kmer_scorer_single_pass_bitwise_parity_with_individual_scorers() {
        let q0 = parse_seq("MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCP");
        let q1 = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVW");
        let q2 = parse_seq("MGDVEKGKKIFIMKCSQCHTVEKGGKHKTGPNLHGLFGRKTGQAPGYSYTAANKNKGII");
        let q3_short = parse_seq("ACDE");
        let queries: Vec<&[Residue]> = vec![&q0, &q1, &q2, &q3_short];

        let indiv: Vec<QueryKmerScorer> = queries.iter().map(|q| QueryKmerScorer::new(q)).collect();
        let targets = [
            parse_seq("MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCP"),
            parse_seq("MGDVEKGKKIFVQKCAQCHTVEKGGKHKTGPNLHGLFGRKTGQAVGFSYTDANKNKGIT"),
            parse_seq("WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW"),
            parse_seq("ACDR"),
        ];
        let subsets: [&[QueryKmerScorer]; 3] = [&indiv[..], &indiv[..3], &indiv[1..3]];
        for subset in subsets {
            let multi = MultiQueryKmerScorer::from_scorers(subset);
            for target in &targets {
                let packed = pack_residues_5bit(target);
                let t_len = u16::try_from(target.len()).expect("fits");
                for &min_pct_id in &[0u8, 12, 20, 50, 80] {
                    let actual = multi.evaluate_packed_centroid(&packed, t_len, min_pct_id);
                    let mut expected_accepted = false;
                    let mut expected_best = super::PrefilterScore::default();
                    for sc in subset {
                        let out = sc.evaluate_packed_centroid(&packed, t_len, min_pct_id);
                        if out.is_candidate() {
                            expected_accepted = true;
                        }
                        let s = out.score();
                        if s > expected_best {
                            expected_best = s;
                        }
                    }
                    assert_eq!(
                        actual,
                        (expected_accepted, expected_best),
                        "MultiQueryKmerScorer mismatch for target_len={}, min_pct_id={min_pct_id}",
                        target.len()
                    );
                }
            }
        }
    }

    #[test]
    fn strided_postings_preserve_c_terminal_diagonal_after_more_than_16_repeats() {
        // Construct a query with 31 repeats of a 10-AA motif "ACDEFGHIKL" (so each 5-mer appears 31 > 16 times),
        // followed by a unique C-terminal tail "WYWYWYWYWY".
        let mut query = Vec::new();
        let motif = parse_seq("ACDEFGHIKL");
        for _ in 0..31 {
            query.extend_from_slice(&motif);
        }
        let c_tail = parse_seq("WYWYWYWYWY");
        query.extend_from_slice(&c_tail);

        // Target has 300 unrelated 'N' residues (different diagonal for N-terminal repeats),
        // followed by the last motif repeat at index 300 and the C-terminal tail at index 310,
        // so both the 31st repeat (at query index 300) and the C-terminal tail align on diagonal 0!
        let mut target = vec![Residue::N; 300];
        target.extend_from_slice(&motif);
        target.extend_from_slice(&c_tail);

        let scorer = QueryKmerScorer::new(&query);
        let score_full = scorer.score_centroid(&target);

        // Compare against a target that only has the C-terminal tail at index 310 (preceded by 310 'N's).
        let mut target_tail_only = vec![Residue::N; 310];
        target_tail_only.extend_from_slice(&c_tail);
        let score_tail_only = scorer.score_centroid(&target_tail_only);

        // Because the 31st repeat (`j = 15` of the 16 evenly strided postings) is retained at query index 300,
        // `target` accumulates the 6 Murphy 5-mer hits from that 31st repeat on the exact same diagonal as `c_tail`!
        assert!(
            score_full.best_diagonal_hits >= score_tail_only.best_diagonal_hits + 6,
            "Expected C-terminal repeat #31 to contribute >= 6 diagonal hits via strided postings: full={}, tail_only={}",
            score_full.best_diagonal_hits,
            score_tail_only.best_diagonal_hits
        );
    }

    #[test]
    fn tls_presence_masked_accumulators_preserve_parity_under_reentrant_and_varying_scorer_counts()
    {
        let q0 = parse_seq("MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCP");
        let q1 = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVW");
        let q2 = parse_seq("MGDVEKGKKIFIMKCSQCHTVEKGGKHKTGPNLHGLFGRKTGQAPGYSYTAANKNKGII");
        let scorers = [
            QueryKmerScorer::new(&q0),
            QueryKmerScorer::new(&q1),
            QueryKmerScorer::new(&q2),
        ];
        let multi_3 = MultiQueryKmerScorer::from_scorers(&scorers);
        let multi_1 = MultiQueryKmerScorer::from_scorers(&scorers[2..3]);

        let t_hit = pack_residues_5bit(&q2);
        let t_hit_len = u16::try_from(q2.len()).expect("fits");
        let empty_seq = parse_seq("WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW");
        let t_empty = pack_residues_5bit(&empty_seq);
        let t_empty_len = u16::try_from(empty_seq.len()).expect("fits");

        // Evaluate with 3 scorers (touching scorer 2), then immediately evaluate with 1 scorer and empty target:
        let res_3 = multi_3.evaluate_packed_centroid(&t_hit, t_hit_len, 50);
        let res_empty = multi_3.evaluate_packed_centroid(&t_empty, t_empty_len, 50);
        let res_1 = multi_1.evaluate_packed_centroid(&t_hit, t_hit_len, 50);
        assert!(res_3.0);
        assert_eq!(res_empty, (false, super::PrefilterScore::default()));
        assert_eq!(res_1, res_3);

        // Verify re-entrant checkout fallback while TLS guard is held:
        super::with_tls_multi_hit_acc(3, |outer_acc| {
            outer_acc.e3_hits[0] = 99;
            outer_acc.diag_presence_mask = 1;
            outer_acc.diag_hists[0].record_hit(super::DiagonalBin::from_positions(
                crate::types::CentroidCol0::new(10).expect("valid"),
                crate::types::QueryCol0::new(2).expect("valid"),
            ));
            let nested = multi_3.evaluate_packed_centroid(&t_hit, t_hit_len, 50);
            assert_eq!(nested, res_3);
            assert_eq!(outer_acc.e3_hits[0], 99);
        });
        super::with_tls_prefilter_hit_acc(|outer_single| {
            outer_single.exact_3mer_hits = 77;
            let nested_single = scorers[2].score_packed_centroid(&t_hit, t_hit_len);
            assert_eq!(nested_single, res_1.1);
            assert_eq!(outer_single.exact_3mer_hits, 77);
        });
    }

    #[test]
    fn multi_query_kmer_scorer_with_more_than_16_scorers_preserves_bitwise_parity() {
        let base_seq = parse_seq("MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCP");
        let mut queries: Vec<Vec<Residue>> = Vec::with_capacity(24);
        for idx in 0..24usize {
            let mut q = base_seq.clone();
            for pos in (idx % 5..q.len()).step_by(5) {
                q[pos] = Residue::ALL[(q[pos].as_usize() + idx + 1) % 20];
            }
            queries.push(q);
        }
        let indiv: Vec<QueryKmerScorer> = queries.iter().map(|q| QueryKmerScorer::new(q)).collect();
        let multi = MultiQueryKmerScorer::from_scorers(&indiv);

        for target in &queries {
            let packed = pack_residues_5bit(target);
            let t_len = u16::try_from(target.len()).expect("fits");
            for &min_pct_id in &[12u8, 40, 60, 80] {
                let actual = multi.evaluate_packed_centroid(&packed, t_len, min_pct_id);
                let mut expected_accepted = false;
                let mut expected_best = super::PrefilterScore::default();
                for sc in &indiv {
                    let out = sc.evaluate_packed_centroid(&packed, t_len, min_pct_id);
                    if out.is_candidate() {
                        expected_accepted = true;
                        let s = out.score();
                        if s > expected_best {
                            expected_best = s;
                        }
                    }
                }
                assert_eq!(actual, (expected_accepted, expected_best));
            }
        }
    }
}
