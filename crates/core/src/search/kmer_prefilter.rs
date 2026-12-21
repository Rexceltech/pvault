//! Reduced-Alphabet 5-mer & Exact 3-mer Diagonal Prefilter (`pvault_core::search::kmer_prefilter`).

use crate::blosum::{BLOSUM62_SCORES, FOLDSEEK_3DI_SCORES};
use crate::packed::{unpack_3di_5bit_into, unpack_residue_at, unpack_residues_5bit_into};
use crate::simd::bitmask_counter::SimdBitmaskCounter16;
use crate::simd::{max_u16_64, visit_packed_residue_blocks_5bit};
use crate::types::{CentroidCol0, ModelAtomIdx0, QueryCol0, Residue, State3Di};
use core::num::NonZeroU16;

// ============================================================================
// Reduced-Alphabet 5-mer & Exact 3-mer Diagonal Prefilter
// ============================================================================

/// Modified 8-class physicochemical amino acid grouping inspired by Murphy et al. (2000,
/// *Protein Eng.* 13:149–152).
///
/// Compared to Murphy et al. (2000) Table I (`LVIMC, AG, ST, P, FYW, EDNQ, KR, H`), this alphabet
/// intentionally makes two structural-motif adaptations:
/// 1. Isolates Cysteine (`C`) into its own class (rather than merging with `LVIM`) to preserve
///    disulfide and metal-binding motif specificity.
/// 2. Merges Histidine (`H`) into `Basic` (`[H, K, R, O]`) rather than isolating `H`.
///
/// Extended IUPAC ambiguity codes map deterministically as `J -> Aliphatic`, `U -> Polar`,
/// `B/Z/X -> AcidicAmide`, and `O -> Basic`. Uses `#[repr(u8)]` with discriminants `0..=7`,
/// providing 248 compiler niches (`size_of::<Option<MurphyGroup>>() == 1`) and 3-bit packing
/// (`5 * 3 = 15 bits` per 5-mer).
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
    /// once at least 5 contiguous non-`X` residues have been shifted in (`INV-W1A-X-GUARD-3LAYER-2`).
    #[inline]
    pub fn push(&mut self, res: Residue) -> Option<Murphy5Mer> {
        if res == Residue::X {
            self.bits = 0;
            self.primed = 0;
            return None;
        }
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
    /// once at least 3 contiguous non-`X` residues have been shifted in (`INV-W1A-X-GUARD-3LAYER-2`).
    #[inline]
    pub fn push(&mut self, res: Residue) -> Option<Exact3Mer> {
        if res == Residue::X {
            self.bits = 0;
            self.primed = 0;
            return None;
        }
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
///
/// Recall trade-off: when a single reduced 5-mer appears `> 16` times in the query, only `16`
/// uniformly strided query positions are retained per bucket (potentially dropping true hits on
/// highly repetitive low-complexity seeds). Prefilter truncation is omitted from downstream
/// Karlin–Altschul database size $N_{\text{db}}$ (standard BLAST/MMseqs2 conservative E-value
/// convention).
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

/// Compact rolling scan state for single-query `QueryKmerScorer` target scans.
#[derive(Copy, Clone, Debug, Default)]
struct SingleKmerScanState {
    m5_bits: u16,
    e3_bits: u16,
    x_mask: u8,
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
        let total_postings = usize::from(head_offsets[Murphy5Mer::SPACE]);
        let mut positions = vec![QueryCol0::ZERO; total_postings];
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
                let mut scan = Self::prime_first_4(ix, slice[0], slice[1], slice[2], slice[3], acc);
                for (offset, &res) in slice[4..].iter().enumerate() {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "capped_c_len <= usize::from(u16::MAX) guarantees offset + 4 fits in u16"
                    )]
                    let c_idx_u16 = (offset + 4) as u16;
                    Self::step_residue_primed(ix, res, c_idx_u16, &mut scan, acc);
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
            let mut scan = SingleKmerScanState::default();

            let tail_start =
                visit_packed_residue_blocks_5bit(packed_aa, centroid_len, |base, block| {
                    if base == 0 {
                        scan = Self::prime_first_4(ix, block[0], block[1], block[2], block[3], acc);
                        Self::step_residue_primed(ix, block[4], 4, &mut scan, acc);
                        Self::step_residue_primed(ix, block[5], 5, &mut scan, acc);
                        Self::step_residue_primed(ix, block[6], 6, &mut scan, acc);
                        Self::step_residue_primed(ix, block[7], 7, &mut scan, acc);
                    } else {
                        for (k, res) in block.into_iter().enumerate() {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "block has fixed length 8, so k is in 0..8"
                            )]
                            let k_u16 = k as u16;
                            Self::step_residue_primed(ix, res, base + k_u16, &mut scan, acc);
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
                    Self::step_residue_primed(ix, res, c_idx, &mut scan, acc);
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

        // Empirical step thresholds scaling diagonal coherence with `min_pct_id`:
        // - `min_pct_id >= 70`: require `clamp(15% * min(L_q, L_c), 2, 64)` diagonal 5-mer hits
        // - `min_pct_id >= 40`: require `clamp(5% * min(L_q, L_c), 1, 32)` diagonal 5-mer hits
        // - `min_pct_id < 40`: accept `>= 1` diagonal 5-mer hit or `>= 2` exact 3-mer hits
        // These cutoffs are heuristic recall/speed ceilings; prefilter pruning is intentionally not
        // subtracted from Karlin-Altschul database search space (conservative E-value convention).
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
    ) -> SingleKmerScanState {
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
        let x_mask = (u8::from(r0 == Residue::X) << 3)
            | (u8::from(r1 == Residue::X) << 2)
            | (u8::from(r2 == Residue::X) << 1)
            | u8::from(r3 == Residue::X);

        SingleKmerScanState {
            m5_bits,
            e3_bits: e3_3.0,
            x_mask,
        }
    }

    #[inline]
    fn step_residue_primed(
        ix: &IndexedQueryKmers,
        res: Residue,
        c_idx: u16,
        scan: &mut SingleKmerScanState,
        acc: &mut PrefilterHitAccumulator,
    ) {
        let code = u16::from(res.as_u8());
        let next_e3 = ((scan.e3_bits << 5) | code) & Exact3Mer::MASK;
        scan.e3_bits = next_e3;
        let (ew, emask) = Exact3Mer(next_e3).word_and_mask();
        if (ix.exact_3mer_bits[ew] & emask) != 0 {
            acc.exact_3mer_hits = acc.exact_3mer_hits.saturating_add(1);
        }

        let next_x_mask = (scan.x_mask << 1) | u8::from(res == Residue::X);
        scan.x_mask = next_x_mask;
        let grp = MurphyGroup::LUT_U16[(code as usize) & 31];
        let next_m5 = ((scan.m5_bits << 3) | grp) & Murphy5Mer::MASK;
        scan.m5_bits = next_m5;
        let m5 = Murphy5Mer(next_m5);
        let (mw, mmask) = m5.word_and_mask();
        if (ix.murphy_5mer_bits[mw] & mmask) != 0 && next_x_mask.trailing_zeros() >= 5 {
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
    x_mask: u8,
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
                x_mask: 0,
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
    fn record_m5_hit(
        &self,
        m5: Murphy5Mer,
        c_start: CentroidCol0,
        x_mask: u8,
        acc: &mut MultiHitAccumulator,
    ) {
        let (mw, mmask) = m5.word_and_mask();
        if (self.union_m5_bits[mw] & mmask) != 0 && x_mask.trailing_zeros() >= 5 {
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
        let mut x_mask = state.x_mask;
        let mut lo_masks = [0u16; 8];
        let mut e3_indices = [0usize; 8];
        for (k, res) in block.into_iter().enumerate() {
            let code = u16::from(res.as_u8());
            e3_bits = ((e3_bits << 5) | code) & Exact3Mer::MASK;
            let idx = e3_bits as usize;
            e3_indices[k] = idx;
            lo_masks[k] = self.e3_masks_lo[idx];

            x_mask = (x_mask << 1) | u8::from(res == Residue::X);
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
                x_mask,
                state.acc,
            );
        }
        state.e3_bits = e3_bits;
        state.m5_bits = m5_bits;
        state.x_mask = x_mask;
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
        state.x_mask = (u8::from(r0 == Residue::X) << 3)
            | (u8::from(r1 == Residue::X) << 2)
            | (u8::from(r2 == Residue::X) << 1)
            | u8::from(r3 == Residue::X);
    }

    #[inline]
    fn step_residue_primed(&self, res: Residue, c_idx: u16, state: &mut MultiKmerScanState<'_>) {
        let code = u16::from(res.as_u8());
        let next_e3 = ((state.e3_bits << 5) | code) & Exact3Mer::MASK;
        state.e3_bits = next_e3;
        self.record_e3_hit(Exact3Mer(next_e3), state);

        state.x_mask = (state.x_mask << 1) | u8::from(res == Residue::X);
        let grp = MurphyGroup::LUT_U16[(code as usize) & 31];
        let next_m5 = ((state.m5_bits << 3) | grp) & Murphy5Mer::MASK;
        state.m5_bits = next_m5;
        self.record_m5_hit(
            Murphy5Mer(next_m5),
            CentroidCol0::new(c_idx - 4).unwrap_or(CentroidCol0::ZERO),
            state.x_mask,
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
                0,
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

/// Base-20 3Di 3-mer key space (`20^3 = 8,000` buckets; fits in 13 bits).
const BASE20_3MER_SPACE: usize = 8_000;
const BASE20_BITSET_WORDS: usize = BASE20_3MER_SPACE / 64; // 125 u64 words = 1,000 B (L1D-resident)
/// Padded power-of-two CSR offset table length (`8,192 >= 8,001`) enabling bounds-check-free
/// indexing of `(head_offsets[k], head_offsets[k + 1])`.
const BASE20_CSR_PADDED_LEN: usize = 8_192;
/// Occupied-bucket threshold (`6.25%` of `8,000` = `500`) above which direct CSR offset loads
/// (`16 KiB` L1D-resident `CompactU16`) replace the unpredictable `presence_bits` branch.
const DENSE_3DI_BUCKET_THRESHOLD: usize = BASE20_3MER_SPACE / 16;
const MIN_3MER_NEIGHBOR_SCORE: i16 = 16;
const MAX_3MER_NEIGHBORS_PER_POS: usize = 24;
const TOP_DIAGONALS_FOR_UNGAPPED: usize = 6;
const MAX_TLS_DIAG_CAP: usize = 8_192;

/// Power-of-two (`1,024 B`, stride `32`) flattened `BLOSUM62` table eliminating `qa * 26`
/// multiplies and 2D bounds checks inside the hot ungapped Kadane diagonal loop.
const BLOSUM62_FLAT_1024: [i8; 1_024] = {
    let mut flat = [0i8; 1_024];
    let mut r = 0usize;
    while r < 26 {
        let mut c = 0usize;
        while c < 26 {
            flat[(r << 5) | c] = BLOSUM62_SCORES[r][c];
            c += 1;
        }
        r += 1;
    }
    flat
};

/// Pre-shifted stride-32 row offsets `(qs3 << 5, qa << 5)` for single-load joint Kadane scoring.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct QueryJointRowOff {
    s3_off: u16,
    aa_off: u16,
}

const _: () = assert!(core::mem::size_of::<QueryJointRowOff>() == 4);

/// Closed 1-byte CSR lookup policy chosen once during [`Query3DiScorer`] construction.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PresenceLookupPolicy {
    /// Very sparse query (`< 6.25%` occupied buckets): gate offset loads behind `1,000 B` `presence_bits`.
    BitsetGated = 0,
    /// Typical/dense query (`>= 6.25%` occupied buckets): load contiguous CSR `(start, end)` directly.
    DirectOffsets = 1,
}

const _: () = assert!(core::mem::size_of::<PresenceLookupPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PresenceLookupPolicy>>() == 1);

/// Sealed offset index trait for [`CsrHeadOffsets`] (`u16` compact vs `u32` wide CSR offsets).
trait CsrOffset: Copy {
    fn as_usize(self) -> usize;
}

impl CsrOffset for u16 {
    #[inline]
    fn as_usize(self) -> usize {
        usize::from(self)
    }
}

impl CsrOffset for u32 {
    #[inline]
    fn as_usize(self) -> usize {
        self as usize
    }
}

/// Compact CSR bucket offset table for [`IndexedQuery3DiKmers`].
///
/// Padded to `8,192` entries (`16 KiB` for `CompactU16` whenever `total_postings <= u16::MAX`,
/// `32 KiB` for `WideU32` up to `128,000` postings) so `(offsets[k], offsets[k + 1])` compiles
/// without bounds-check branches for any `k < 8,000`.
#[derive(Clone, Debug)]
enum CsrHeadOffsets {
    CompactU16(Box<[u16]>),
    WideU32(Box<[u32]>),
}

impl CsrHeadOffsets {
    fn from_u32_offsets(offsets: &[u32], total_postings: usize) -> Self {
        if u16::try_from(total_postings).is_ok() {
            let mut compact = vec![0u16; BASE20_CSR_PADDED_LEN];
            for (dst, &v) in compact.iter_mut().zip(offsets) {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "Monotonic CSR offsets bounded by total_postings <= u16::MAX fit losslessly in u16"
                )]
                {
                    *dst = v as u16;
                }
            }
            Self::CompactU16(compact.into_boxed_slice())
        } else {
            let mut wide = vec![0u32; BASE20_CSR_PADDED_LEN];
            for (dst, &v) in wide.iter_mut().zip(offsets) {
                *dst = v;
            }
            Self::WideU32(wide.into_boxed_slice())
        }
    }
}

/// Top-$K$ seeded exact diagonals and peak raw seed weight extracted from a target scan.
#[derive(Copy, Clone, Debug)]
struct TopSeededDiagonals {
    diags: [(u16, u32); TOP_DIAGONALS_FOR_UNGAPPED],
    len: usize,
    peak_seed_sum: u16,
}

/// Compact `4-byte` CSR posting entry mapping a base-20 3Di 3-mer bucket to a query position
/// and excess substitution-matrix weight (`INV-3DI-PREFILTER-MATRIX-DIAG-1`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Seed3DiPosting {
    query_pos: QueryCol0,
    weight: u8,
    _pad: u8,
}

impl Seed3DiPosting {
    const EMPTY: Self = Self {
        query_pos: QueryCol0::ZERO,
        weight: 0,
        _pad: 0,
    };
}

const _: () = assert!(core::mem::size_of::<Seed3DiPosting>() == 4);

/// Flat, zero-jagged-allocation base-20 matrix-scored 3Di 3-mer index + pre-shifted query row
/// profiles for exact-diagonal ungapped Kadane prefiltering (`INV-3DI-PREFILTER-MATRIX-DIAG-1`).
#[derive(Clone, Debug)]
pub struct IndexedQuery3DiKmers {
    query_len: NonZeroU16,
    presence_bits: [u64; BASE20_BITSET_WORDS],
    head_offsets: CsrHeadOffsets,
    lookup_policy: PresenceLookupPolicy,
    postings: Vec<Seed3DiPosting>,
    /// Pre-shifted `qs3 << 5` row bases for stride-32 `scores_3di_x2_flat` indexing.
    query_3di_row_off: Vec<u16>,
    /// Interleaved `(qs3 << 5, qa << 5)` row bases when `query_aa` is present (`4 B/pos`).
    query_joint_row_off: Vec<QueryJointRowOff>,
    /// Pre-multiplied (`2 * scores_3di[r][c]`) stride-32 flat lookup table (`2 KiB`, L1D-resident).
    scores_3di_x2_flat: [i16; 1_024],
}

/// Matrix-scored similar-3-mer exact-diagonal + ungapped Kadane `State3Di` prefilter
/// (`INV-3DI-PREFILTER-MATRIX-DIAG-1`).
#[derive(Clone, Debug)]
pub enum Query3DiScorer {
    ShortBypass { query_len: u8 },
    Indexed(Box<IndexedQuery3DiKmers>),
}

struct DiagonalScoreScratch {
    diag_scores: Vec<u16>,
    touched_diags: Vec<u32>,
    target_3di: Vec<State3Di>,
    target_aa: Vec<Residue>,
}

impl DiagonalScoreScratch {
    #[inline]
    const fn new() -> Self {
        Self {
            diag_scores: Vec::new(),
            touched_diags: Vec::new(),
            target_3di: Vec::new(),
            target_aa: Vec::new(),
        }
    }

    #[inline]
    fn ensure_diag_buffers(&mut self, diag_len: usize) {
        if self.diag_scores.len() < diag_len {
            self.diag_scores.resize(diag_len, 0);
        }
        // Extra `+1` sentinel slot ensures unconditional branchless writes at `touched[touched_len]`
        // are always in-bounds even if every distinct diagonal in `0..diag_len` is touched.
        let touched_needed = diag_len + 1;
        if self.touched_diags.len() < touched_needed {
            self.touched_diags.resize(touched_needed, 0);
        }
    }

    #[inline]
    fn trim_high_water(&mut self) {
        if self.diag_scores.capacity() > MAX_TLS_DIAG_CAP {
            self.diag_scores.clear();
            self.diag_scores.shrink_to(MAX_TLS_DIAG_CAP);
        }
        if self.touched_diags.capacity() > MAX_TLS_DIAG_CAP {
            self.touched_diags.clear();
            self.touched_diags.shrink_to(MAX_TLS_DIAG_CAP);
        }
        self.target_3di.clear();
        if self.target_3di.capacity() > MAX_TLS_DIAG_CAP {
            self.target_3di.shrink_to(MAX_TLS_DIAG_CAP);
        }
        self.target_aa.clear();
        if self.target_aa.capacity() > MAX_TLS_DIAG_CAP {
            self.target_aa.shrink_to(MAX_TLS_DIAG_CAP);
        }
    }
}

thread_local! {
    static TLS_3DI_DIAG_SCRATCH: std::cell::Cell<Option<Box<DiagonalScoreScratch>>> =
        const { std::cell::Cell::new(None) };
}

struct Tls3DiDiagScratchGuard {
    scratch: Option<Box<DiagonalScoreScratch>>,
}

impl Tls3DiDiagScratchGuard {
    #[inline]
    fn checkout() -> Self {
        let scratch = TLS_3DI_DIAG_SCRATCH
            .with(std::cell::Cell::take)
            .unwrap_or_else(|| Box::new(DiagonalScoreScratch::new()));
        Self {
            scratch: Some(scratch),
        }
    }
}

impl Drop for Tls3DiDiagScratchGuard {
    #[inline]
    fn drop(&mut self) {
        if std::thread::panicking() {
            // Unwind isolation: discard checked-out scratch instead of returning potentially
            // dirty `diag_scores` to TLS.
            return;
        }
        if let Some(mut scratch) = self.scratch.take() {
            scratch.trim_high_water();
            TLS_3DI_DIAG_SCRATCH.with(|cell| {
                if let Some(existing) = cell.take() {
                    cell.set(Some(existing));
                } else {
                    cell.set(Some(scratch));
                }
            });
        }
    }
}

#[inline]
fn with_tls_3di_diag_scratch<R, F: FnOnce(&mut DiagonalScoreScratch) -> R>(f: F) -> R {
    let mut guard = Tls3DiDiagScratchGuard::checkout();
    let mut fallback;
    let sc = if let Some(ref mut b) = guard.scratch {
        b.as_mut()
    } else {
        fallback = DiagonalScoreScratch::new();
        &mut fallback
    };
    f(sc)
}

/// Precomputed per-state sorted substitution neighbors (`scores_3di[s][t]` descending) to accelerate
/// similar-3-mer enumeration during [`Query3DiScorer`] construction.
struct MatrixStateNeighbors {
    sorted_states: [[(u8, i8); 20]; 20],
    max_score: [i16; 20],
}

impl MatrixStateNeighbors {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "State3Di canonical indices 0..20 fit in u8"
    )]
    fn from_matrix(scores_3di: &[[i8; 21]; 21]) -> Self {
        let mut sorted_states = [[(0u8, 0i8); 20]; 20];
        let mut max_score = [0i16; 20];
        for s in 0..20 {
            let mut row = [(0u8, 0i8); 20];
            let mut row_max = i16::MIN;
            for (t, slot) in row.iter_mut().enumerate() {
                let sc = scores_3di[s][t];
                *slot = (t as u8, sc);
                if i16::from(sc) > row_max {
                    row_max = i16::from(sc);
                }
            }
            row.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            sorted_states[s] = row;
            max_score[s] = row_max;
        }
        Self {
            sorted_states,
            max_score,
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "base-20 3-mer key is in 0..8000 (fits u16) and excess weight is clamped to 1..=255 (fits u8)"
    )]
    fn collect_3mer_neighbors(
        &self,
        a: usize,
        b: usize,
        c: usize,
        scores_3di: &[[i8; 21]; 21],
        out: &mut [(u16, u8); MAX_3MER_NEIGHBORS_PER_POS],
    ) -> usize {
        let exact_key = ((a * 20 + b) * 20 + c) as u16;
        let exact_sc =
            i16::from(scores_3di[a][a]) + i16::from(scores_3di[b][b]) + i16::from(scores_3di[c][c]);
        let exact_w =
            u8::try_from((exact_sc - (MIN_3MER_NEIGHBOR_SCORE - 1)).clamp(1, 255)).unwrap_or(255);

        let mut cands: [(i16, u16, u8); 64] = [(0, 0, 0); 64];
        let mut n_cands = 0usize;
        let mut saw_exact = false;

        let max_b = self.max_score[b];
        let max_c = self.max_score[c];
        for &(a_u8, sa_i8) in &self.sorted_states[a] {
            let sa = i16::from(sa_i8);
            if sa + max_b + max_c < MIN_3MER_NEIGHBOR_SCORE {
                break;
            }
            let base_a = usize::from(a_u8) * 400;
            for &(b_u8, sb_i8) in &self.sorted_states[b] {
                let sab = sa + i16::from(sb_i8);
                if sab + max_c < MIN_3MER_NEIGHBOR_SCORE {
                    break;
                }
                let base_ab = base_a + usize::from(b_u8) * 20;
                for &(c_u8, sc_i8) in &self.sorted_states[c] {
                    let total = sab + i16::from(sc_i8);
                    if total < MIN_3MER_NEIGHBOR_SCORE {
                        break;
                    }
                    let key = (base_ab + usize::from(c_u8)) as u16;
                    let w = u8::try_from((total - (MIN_3MER_NEIGHBOR_SCORE - 1)).clamp(1, 255))
                        .unwrap_or(255);
                    if key == exact_key {
                        saw_exact = true;
                    }
                    if n_cands < cands.len() {
                        cands[n_cands] = (total, key, w);
                        n_cands += 1;
                    } else if let Some((min_i, min_v)) = cands
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, x)| (x.0, core::cmp::Reverse(x.1)))
                        && total > min_v.0
                    {
                        cands[min_i] = (total, key, w);
                    }
                }
            }
        }

        cands[..n_cands].sort_unstable_by(|x, y| y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
        let take_n = n_cands.min(MAX_3MER_NEIGHBORS_PER_POS);
        let mut len = 0usize;
        let mut included_exact = false;
        for &(_, key, w) in &cands[..take_n] {
            if key == exact_key {
                included_exact = true;
            }
            out[len] = (key, w);
            len += 1;
        }
        if !saw_exact || !included_exact {
            if len < MAX_3MER_NEIGHBORS_PER_POS {
                out[len] = (exact_key, exact_w);
                len += 1;
            } else {
                out[MAX_3MER_NEIGHBORS_PER_POS - 1] = (exact_key, exact_w);
            }
        }
        len
    }
}

#[inline]
fn eval_ungapped_kadane_diagonal(
    ix: &IndexedQuery3DiKmers,
    target_3di: &[State3Di],
    target_aa: Option<&[Residue]>,
    diag_idx: usize,
) -> i32 {
    let q_len = usize::from(ix.query_len.get());
    let t_len = target_3di.len();
    let (q_start, t_start) = if diag_idx >= q_len {
        (0usize, diag_idx - q_len)
    } else {
        (q_len - diag_idx, 0usize)
    };
    let overlap = (q_len.saturating_sub(q_start)).min(t_len.saturating_sub(t_start));
    if overlap == 0 {
        return 0;
    }

    let s3_tbl = &ix.scores_3di_x2_flat;
    let t3 = &target_3di[t_start..t_start + overlap];
    let mut cur = 0i32;
    let mut best = 0i32;

    if let Some(t_aa_full) = target_aa
        && ix.query_joint_row_off.len() == q_len
        && t_aa_full.len() >= t_start + overlap
    {
        let qj = &ix.query_joint_row_off[q_start..q_start + overlap];
        let t1 = &t_aa_full[t_start..t_start + overlap];
        let (qj_c, qj_r) = qj.as_chunks::<4>();
        let (t3_c, t3_r) = t3.as_chunks::<4>();
        let (t1_c, t1_r) = t1.as_chunks::<4>();
        for ((q4, t34), t14) in qj_c.iter().zip(t3_c).zip(t1_c) {
            for i in 0..4 {
                let s3 = i32::from(s3_tbl[(usize::from(q4[i].s3_off) + t34[i].as_usize()) & 1_023]);
                let s1 = i32::from(
                    BLOSUM62_FLAT_1024[(usize::from(q4[i].aa_off) + t14[i].as_usize()) & 1_023],
                );
                cur = (cur + s3 + s1).max(0);
                if cur > best {
                    best = cur;
                }
            }
        }
        for ((q, &ts3), &ta) in qj_r.iter().zip(t3_r).zip(t1_r) {
            let s3 = i32::from(s3_tbl[(usize::from(q.s3_off) + ts3.as_usize()) & 1_023]);
            let s1 = i32::from(BLOSUM62_FLAT_1024[(usize::from(q.aa_off) + ta.as_usize()) & 1_023]);
            cur = (cur + s3 + s1).max(0);
            if cur > best {
                best = cur;
            }
        }
    } else {
        let q3 = &ix.query_3di_row_off[q_start..q_start + overlap];
        let (q3_c, q3_r) = q3.as_chunks::<4>();
        let (t3_c, t3_r) = t3.as_chunks::<4>();
        for (q4, t34) in q3_c.iter().zip(t3_c) {
            for i in 0..4 {
                let s3 = i32::from(s3_tbl[(usize::from(q4[i]) + t34[i].as_usize()) & 1_023]);
                cur = (cur + s3).max(0);
                if cur > best {
                    best = cur;
                }
            }
        }
        for (&q_off, &ts3) in q3_r.iter().zip(t3_r) {
            let s3 = i32::from(s3_tbl[(usize::from(q_off) + ts3.as_usize()) & 1_023]);
            cur = (cur + s3).max(0);
            if cur > best {
                best = cur;
            }
        }
    }
    best
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "MAX_POSTINGS_PER_KMER is 16 and total capped postings <= 128_000 fits losslessly in u32"
)]
fn build_capped_3di_csr_offsets(raw_counts: &[u32]) -> (Box<[u32]>, usize) {
    let cap_u32 = MAX_POSTINGS_PER_KMER as u32;
    let mut head_offsets = vec![0u32; BASE20_3MER_SPACE + 1].into_boxed_slice();
    let mut running = 0u32;
    for (bucket, &cnt) in raw_counts.iter().enumerate() {
        head_offsets[bucket] = running;
        running = running.saturating_add(cnt.min(cap_u32));
    }
    head_offsets[BASE20_3MER_SPACE] = running;
    (head_offsets, running as usize)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "MAX_POSTINGS_PER_KMER is 16 and total capped postings <= 128_000 fits losslessly in u32"
)]
fn scatter_strided_3di_postings(
    query_slice: &[State3Di],
    neighbors: &MatrixStateNeighbors,
    scores_3di: &[[i8; 21]; 21],
    raw_counts: &[u32],
    head_offsets: &[u32],
    total_postings: usize,
) -> Vec<Seed3DiPosting> {
    let cap_u32 = MAX_POSTINGS_PER_KMER as u32;
    let mut postings = vec![Seed3DiPosting::EMPTY; total_postings];
    let mut seen = vec![0u32; BASE20_3MER_SPACE];
    let mut written = vec![0u32; BASE20_3MER_SPACE];
    let mut nb_buf = [(0u16, 0u8); MAX_3MER_NEIGHBORS_PER_POS];
    for (q_idx, win) in query_slice.windows(3).enumerate() {
        let (st0, st1, st2) = (win[0].as_usize(), win[1].as_usize(), win[2].as_usize());
        if st0 >= 20 || st1 >= 20 || st2 >= 20 {
            continue;
        }
        let q_pos = QueryCol0::try_from_usize(q_idx).unwrap_or(QueryCol0::ZERO);
        let nb_len = neighbors.collect_3mer_neighbors(st0, st1, st2, scores_3di, &mut nb_buf);
        for &(key, weight) in &nb_buf[..nb_len] {
            let b_idx = usize::from(key);
            let seen_idx = seen[b_idx];
            seen[b_idx] = seen_idx + 1;
            let w_cnt = written[b_idx];
            let raw_k = raw_counts[b_idx];
            let accept = if raw_k <= cap_u32 {
                w_cnt < cap_u32
            } else {
                w_cnt < cap_u32
                    && seen_idx
                        == ((u64::from(w_cnt) * u64::from(raw_k - 1)) / u64::from(cap_u32 - 1))
                            as u32
            };
            if accept {
                let dst = (head_offsets[b_idx] + w_cnt) as usize;
                postings[dst] = Seed3DiPosting {
                    query_pos: q_pos,
                    weight,
                    _pad: 0,
                };
                written[b_idx] = w_cnt + 1;
            }
        }
    }
    postings
}

impl Query3DiScorer {
    /// Builds a pure-3Di [`Query3DiScorer`] using [`FOLDSEEK_3DI_SCORES`].
    #[must_use]
    pub fn new(query_3di: &[State3Di]) -> Self {
        Self::with_scores_and_aa(query_3di, &[], &FOLDSEEK_3DI_SCORES)
    }

    /// Builds a joint `3Di + 1D` [`Query3DiScorer`] using [`FOLDSEEK_3DI_SCORES`] + [`BLOSUM62_SCORES`]
    /// for exact-diagonal ungapped Kadane scoring (`INV-3DI-PREFILTER-MATRIX-DIAG-1`).
    #[must_use]
    pub fn new_joint(query_3di: &[State3Di], query_aa: &[Residue]) -> Self {
        Self::with_scores_and_aa(query_3di, query_aa, &FOLDSEEK_3DI_SCORES)
    }

    /// Builds a pure-3Di [`Query3DiScorer`] using an explicit $21 \times 21$ `scores_3di` matrix.
    #[must_use]
    pub fn with_scores(query_3di: &[State3Di], scores_3di: &[[i8; 21]; 21]) -> Self {
        Self::with_scores_and_aa(query_3di, &[], scores_3di)
    }

    /// Builds a flat 2-pass `u32` CSR [`Query3DiScorer`] with strided bucket capping (`<= 16` postings
    /// per bucket, `<= 128,000` total postings) across the full `MAX_SEQ_LEN = 65,535` range.
    #[must_use]
    pub fn with_scores_and_aa(
        query_3di: &[State3Di],
        query_aa: &[Residue],
        scores_3di: &[[i8; 21]; 21],
    ) -> Self {
        let capped_len = query_3di.len().min(usize::from(u16::MAX));
        if capped_len < 3 {
            return Self::ShortBypass {
                query_len: u8::try_from(capped_len).unwrap_or(0),
            };
        }
        let query_slice = &query_3di[..capped_len];
        let Some(query_len) = u16::try_from(capped_len).ok().and_then(NonZeroU16::new) else {
            return Self::ShortBypass { query_len: 0 };
        };

        let neighbors = MatrixStateNeighbors::from_matrix(scores_3di);
        let mut raw_counts = vec![0u32; BASE20_3MER_SPACE];
        let mut presence_bits = [0u64; BASE20_BITSET_WORDS];
        let mut nb_buf = [(0u16, 0u8); MAX_3MER_NEIGHBORS_PER_POS];
        let mut canonical_3mers = 0usize;

        // Pass 1: count raw bucket frequencies and set L1D presence bitset
        for win in query_slice.windows(3) {
            let (a, b, c) = (win[0].as_usize(), win[1].as_usize(), win[2].as_usize());
            if a >= 20 || b >= 20 || c >= 20 {
                continue;
            }
            canonical_3mers += 1;
            let n = neighbors.collect_3mer_neighbors(a, b, c, scores_3di, &mut nb_buf);
            for &(key, _) in &nb_buf[..n] {
                let idx = usize::from(key);
                presence_bits[idx >> 6] |= 1u64 << (idx & 63);
                raw_counts[idx] = raw_counts[idx].saturating_add(1);
            }
        }
        if canonical_3mers == 0 {
            return Self::ShortBypass {
                query_len: u8::try_from(capped_len.min(usize::from(u8::MAX))).unwrap_or(u8::MAX),
            };
        }

        // Prefix sum with per-bucket cap `MAX_POSTINGS_PER_KMER` (`<= 128,000` total postings)
        let (head_offsets_u32, total_postings) = build_capped_3di_csr_offsets(&raw_counts);
        let postings = scatter_strided_3di_postings(
            query_slice,
            &neighbors,
            scores_3di,
            &raw_counts,
            &head_offsets_u32,
            total_postings,
        );
        let occupied_buckets: usize = presence_bits.iter().map(|&w| w.count_ones() as usize).sum();
        let lookup_policy = if occupied_buckets >= DENSE_3DI_BUCKET_THRESHOLD {
            PresenceLookupPolicy::DirectOffsets
        } else {
            PresenceLookupPolicy::BitsetGated
        };
        let head_offsets = CsrHeadOffsets::from_u32_offsets(&head_offsets_u32, total_postings);

        let query_3di_row_off: Vec<u16> = query_slice
            .iter()
            .map(|st| u16::from(st.as_u8()) << 5)
            .collect();
        let query_joint_row_off: Vec<QueryJointRowOff> = if query_aa.len() >= capped_len {
            query_slice
                .iter()
                .zip(&query_aa[..capped_len])
                .map(|(st, aa)| QueryJointRowOff {
                    s3_off: u16::from(st.as_u8()) << 5,
                    aa_off: u16::from(aa.as_u8()) << 5,
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut scores_3di_x2_flat = [0i16; 1_024];
        for (r, row) in scores_3di.iter().enumerate() {
            let base = r << 5;
            for (c, &v) in row.iter().enumerate() {
                scores_3di_x2_flat[base | c] = i16::from(v) * 2;
            }
        }

        Self::Indexed(Box::new(IndexedQuery3DiKmers {
            query_len,
            presence_bits,
            head_offsets,
            lookup_policy,
            postings,
            query_3di_row_off,
            query_joint_row_off,
            scores_3di_x2_flat,
        }))
    }

    #[inline]
    #[must_use]
    pub const fn query_len(&self) -> usize {
        match self {
            Self::ShortBypass { query_len } => *query_len as usize,
            Self::Indexed(ix) => ix.query_len.get() as usize,
        }
    }

    /// Scores a 5-bit packed `State3Di` target slice using matrix-scored similar-3-mer seeding and
    /// top-$K$ exact-diagonal ungapped Kadane alignment (`INV-3DI-PREFILTER-MATRIX-DIAG-1`).
    #[must_use]
    pub fn score_packed_3di(&self, packed_3di: &[u8], target_len: u16) -> PrefilterScore {
        let Self::Indexed(ix) = self else {
            return PrefilterScore::default();
        };
        let t_len = usize::from(target_len);
        if t_len < 3 {
            return PrefilterScore::default();
        }
        with_tls_3di_diag_scratch(|sc| {
            if !unpack_3di_5bit_into(packed_3di, t_len, &mut sc.target_3di) {
                return PrefilterScore::default();
            }
            let diag_len = usize::from(ix.query_len.get()) + t_len + 1;
            sc.ensure_diag_buffers(diag_len);
            let Some(top) = seed_top_diagonals_slices(
                ix,
                &sc.target_3di[..t_len],
                &mut sc.diag_scores[..diag_len],
                &mut sc.touched_diags[..=diag_len],
            ) else {
                return PrefilterScore::default();
            };
            finish_ungapped_score(ix, &sc.target_3di[..t_len], None, &top)
        })
    }

    /// Scores paired 5-bit packed `State3Di` + `Residue` target slices using matrix-scored similar-3-mer
    /// seeding and top-$K$ exact-diagonal joint `3Di + 1D` ungapped Kadane alignment.
    #[must_use]
    pub fn score_packed_joint(
        &self,
        packed_3di: &[u8],
        packed_aa: &[u8],
        target_len: u16,
    ) -> PrefilterScore {
        let Self::Indexed(ix) = self else {
            return PrefilterScore::default();
        };
        let t_len = usize::from(target_len);
        if t_len < 3 {
            return PrefilterScore::default();
        }
        with_tls_3di_diag_scratch(|sc| {
            if !unpack_3di_5bit_into(packed_3di, t_len, &mut sc.target_3di) {
                return PrefilterScore::default();
            }
            let diag_len = usize::from(ix.query_len.get()) + t_len + 1;
            sc.ensure_diag_buffers(diag_len);
            let Some(top) = seed_top_diagonals_slices(
                ix,
                &sc.target_3di[..t_len],
                &mut sc.diag_scores[..diag_len],
                &mut sc.touched_diags[..=diag_len],
            ) else {
                return PrefilterScore::default();
            };
            let has_aa = !ix.query_joint_row_off.is_empty()
                && unpack_residues_5bit_into(packed_aa, t_len, &mut sc.target_aa);
            let aa_opt = has_aa.then_some(sc.target_aa.as_slice());
            finish_ungapped_score(ix, &sc.target_3di[..t_len], aa_opt, &top)
        })
    }

    /// Scores already-unpacked `target_3di` (and optional `target_aa`) slices directly without
    /// unpacking overhead (`INV-3DI-PREFILTER-MATRIX-DIAG-1`).
    #[must_use]
    pub fn score_unpacked_joint(
        &self,
        target_3di: &[State3Di],
        target_aa: Option<&[Residue]>,
    ) -> PrefilterScore {
        let Self::Indexed(ix) = self else {
            return PrefilterScore::default();
        };
        if target_3di.len() < 3 {
            return PrefilterScore::default();
        }
        with_tls_3di_diag_scratch(|sc| {
            Self::score_unpacked_with_scratch(ix, target_3di, target_aa, sc)
        })
    }

    fn score_unpacked_with_scratch(
        ix: &IndexedQuery3DiKmers,
        target_3di: &[State3Di],
        target_aa: Option<&[Residue]>,
        sc: &mut DiagonalScoreScratch,
    ) -> PrefilterScore {
        let q_len = usize::from(ix.query_len.get());
        let t_len = target_3di.len().min(usize::from(u16::MAX));
        if t_len < 3 {
            return PrefilterScore::default();
        }
        let diag_len = q_len + t_len + 1;
        sc.ensure_diag_buffers(diag_len);
        let Some(top) = seed_top_diagonals_slices(
            ix,
            &target_3di[..t_len],
            &mut sc.diag_scores[..diag_len],
            &mut sc.touched_diags[..=diag_len],
        ) else {
            return PrefilterScore::default();
        };
        finish_ungapped_score(ix, target_3di, target_aa, &top)
    }
}

/// Sliding base-20 3-mer seeding pass with branchless first-touch diagonal recording.
///
/// Every posting carries `weight >= 1`, so `prev == 0` holds at most once per distinct diagonal,
/// preserving exact first-touch insertion order into `touched[..touched_len]` with zero `prev == 0`
/// branch mispredictions and zero `Vec::push` capacity checks.
#[inline]
fn accumulate_3di_diagonals<O: CsrOffset, const USE_PRESENCE_BITS: bool>(
    ix: &IndexedQuery3DiKmers,
    head_offsets: &[O; BASE20_CSR_PADDED_LEN],
    target_3di: &[State3Di],
    diag_scores: &mut [u16],
    touched: &mut [u32],
) -> usize {
    let q_len = usize::from(ix.query_len.get());
    let postings = ix.postings.as_slice();
    let presence_bits = &ix.presence_bits;

    let t0 = target_3di[0].as_usize();
    let t1 = target_3di[1].as_usize();
    let (mut pair, mut prev_state, mut invalid_countdown) = if t1 >= 20 {
        (0usize, 0usize, 2u8)
    } else if t0 >= 20 {
        (t1, t1, 1u8)
    } else {
        (t0 * 20 + t1, t1, 0u8)
    };

    let mut touched_len = 0usize;
    for (t_pos, &st) in target_3di[2..].iter().enumerate() {
        let s = st.as_usize();
        if s >= 20 || invalid_countdown != 0 {
            if s >= 20 {
                invalid_countdown = 2;
            } else {
                pair = prev_state * 20 + s;
                prev_state = s;
                invalid_countdown -= 1;
            }
            continue;
        }
        let key = pair * 20 + s;
        pair = prev_state * 20 + s;
        prev_state = s;

        if USE_PRESENCE_BITS && (presence_bits[key >> 6] & (1u64 << (key & 63))) == 0 {
            continue;
        }
        let k = key & (BASE20_CSR_PADDED_LEN - 1);
        let start = head_offsets[k].as_usize();
        let end = head_offsets[(k + 1) & (BASE20_CSR_PADDED_LEN - 1)].as_usize();
        let base_d = t_pos + q_len;
        for &posting in &postings[start..end] {
            let d = base_d - usize::from(posting.query_pos.get());
            if let Some(slot) = diag_scores.get_mut(d) {
                let prev = *slot;
                if let Some(t_slot) = touched.get_mut(touched_len) {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "d < diag_len = q_len + t_len + 1 <= 131_071 fits losslessly in u32"
                    )]
                    {
                        *t_slot = d as u32;
                    }
                }
                touched_len += usize::from(prev == 0);
                *slot = prev.saturating_add(u16::from(posting.weight));
            }
        }
    }
    touched_len
}

#[inline]
fn find_min_top_diag(top_diags: &[(u16, u32); TOP_DIAGONALS_FOR_UNGAPPED]) -> (usize, u16) {
    let mut min_i = 0usize;
    let mut min_v = top_diags[0];
    for (i, &v) in top_diags.iter().enumerate().skip(1) {
        if v.0 < min_v.0 || (v.0 == min_v.0 && v.1 > min_v.1) {
            min_i = i;
            min_v = v;
        }
    }
    (min_i, min_v.0)
}

#[inline]
fn extract_top_k_diagonals_and_zero(
    diag_scores: &mut [u16],
    touched: &[u32],
) -> TopSeededDiagonals {
    let mut diags = [(0u16, 0u32); TOP_DIAGONALS_FOR_UNGAPPED];
    let len = touched.len().min(TOP_DIAGONALS_FOR_UNGAPPED);
    let mut peak_seed_sum = 0u16;

    for (slot, &d_u32) in diags[..len].iter_mut().zip(&touched[..len]) {
        let Some(cell) = diag_scores.get_mut(d_u32 as usize) else {
            continue;
        };
        let s = *cell;
        *cell = 0;
        if s > peak_seed_sum {
            peak_seed_sum = s;
        }
        *slot = (s, d_u32);
    }

    if touched.len() > TOP_DIAGONALS_FOR_UNGAPPED {
        let (mut min_idx, mut min_score) = find_min_top_diag(&diags);
        for &d_u32 in &touched[TOP_DIAGONALS_FOR_UNGAPPED..] {
            let Some(cell) = diag_scores.get_mut(d_u32 as usize) else {
                continue;
            };
            let s = *cell;
            *cell = 0;
            if s > min_score {
                if s > peak_seed_sum {
                    peak_seed_sum = s;
                }
                diags[min_idx] = (s, d_u32);
                (min_idx, min_score) = find_min_top_diag(&diags);
            }
        }
    }

    TopSeededDiagonals {
        diags,
        len,
        peak_seed_sum,
    }
}

#[inline]
fn seed_top_diagonals_slices(
    ix: &IndexedQuery3DiKmers,
    target_3di: &[State3Di],
    diag_scores: &mut [u16],
    touched: &mut [u32],
) -> Option<TopSeededDiagonals> {
    let touched_len = match (&ix.head_offsets, ix.lookup_policy) {
        (CsrHeadOffsets::CompactU16(off), PresenceLookupPolicy::DirectOffsets) => {
            let Ok(arr) = <&[u16; BASE20_CSR_PADDED_LEN]>::try_from(off.as_ref()) else {
                return None;
            };
            accumulate_3di_diagonals::<u16, false>(ix, arr, target_3di, diag_scores, touched)
        }
        (CsrHeadOffsets::CompactU16(off), PresenceLookupPolicy::BitsetGated) => {
            let Ok(arr) = <&[u16; BASE20_CSR_PADDED_LEN]>::try_from(off.as_ref()) else {
                return None;
            };
            accumulate_3di_diagonals::<u16, true>(ix, arr, target_3di, diag_scores, touched)
        }
        (CsrHeadOffsets::WideU32(off), PresenceLookupPolicy::DirectOffsets) => {
            let Ok(arr) = <&[u32; BASE20_CSR_PADDED_LEN]>::try_from(off.as_ref()) else {
                return None;
            };
            accumulate_3di_diagonals::<u32, false>(ix, arr, target_3di, diag_scores, touched)
        }
        (CsrHeadOffsets::WideU32(off), PresenceLookupPolicy::BitsetGated) => {
            let Ok(arr) = <&[u32; BASE20_CSR_PADDED_LEN]>::try_from(off.as_ref()) else {
                return None;
            };
            accumulate_3di_diagonals::<u32, true>(ix, arr, target_3di, diag_scores, touched)
        }
    };
    if touched_len == 0 {
        return None;
    }
    Some(extract_top_k_diagonals_and_zero(
        diag_scores,
        &touched[..touched_len],
    ))
}

#[inline]
fn finish_ungapped_score(
    ix: &IndexedQuery3DiKmers,
    target_3di: &[State3Di],
    target_aa: Option<&[Residue]>,
    top: &TopSeededDiagonals,
) -> PrefilterScore {
    let mut best_ungapped = 0i32;
    for &(_, d_u32) in &top.diags[..top.len] {
        let ungapped = eval_ungapped_kadane_diagonal(ix, target_3di, target_aa, d_u32 as usize);
        if ungapped > best_ungapped {
            best_ungapped = ungapped;
        }
    }
    let best_u16 = u16::try_from(best_ungapped.clamp(0, i32::from(u16::MAX))).unwrap_or(u16::MAX);
    PrefilterScore {
        best_diagonal_hits: best_u16,
        exact_3mer_hits: top.peak_seed_sum,
    }
}

#[cfg(test)]
mod multi_scorer_tests {
    use super::{MultiQueryKmerScorer, QueryKmerScorer};
    use crate::packed::pack_residues_5bit;
    use crate::types::Residue;

    use crate::test_helpers::parse_seq_lossy as parse_seq;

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

#[cfg(test)]
mod query_3di_scorer_tests {
    use super::Query3DiScorer;
    use crate::packed::{pack_3di_5bit, pack_residues_5bit};
    use crate::types::{Residue, State3Di};

    #[test]
    fn matrix_scored_3di_joint_prefilter_recalls_remote_homolog_and_suppresses_helical_decoy() {
        let q_3di: Vec<State3Di> = [
            0usize, 4, 6, 7, 12, 14, 1, 3, 5, 8, 10, 13, 15, 2, 6, 12, 7, 4, 17, 16, 18, 0, 5, 11,
        ]
        .into_iter()
        .map(|i| State3Di::ALL[i])
        .collect();
        let q_aa: Vec<Residue> = b"MKWVTFISLLFLFSSAYSRGVFRR"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();

        // Mutated structural homolog (0 exact 5-mers, high-scoring matrix substitutions)
        let mut homolog_3di = q_3di.clone();
        for pos in (1..homolog_3di.len()).step_by(3) {
            homolog_3di[pos] = match homolog_3di[pos] {
                State3Di::S4 => State3Di::S17,
                State3Di::S12 => State3Di::S6,
                State3Di::S16 => State3Di::S18,
                other => other,
            };
        }
        let mut homolog_aa = q_aa.clone();
        homolog_aa[2] = Residue::Y;
        homolog_aa[9] = Residue::I;

        let helical_decoy_3di = vec![State3Di::S17; q_3di.len()];
        let helical_decoy_aa = vec![Residue::A; q_aa.len()];

        let scorer = Query3DiScorer::new_joint(&q_3di, &q_aa);
        let t_len = u16::try_from(q_3di.len()).expect("fits");
        let homolog_score = scorer.score_packed_joint(
            &pack_3di_5bit(&homolog_3di),
            &pack_residues_5bit(&homolog_aa),
            t_len,
        );
        let decoy_score = scorer.score_packed_joint(
            &pack_3di_5bit(&helical_decoy_3di),
            &pack_residues_5bit(&helical_decoy_aa),
            t_len,
        );
        assert!(
            homolog_score.best_diagonal_hits > decoy_score.best_diagonal_hits * 3,
            "homolog ({homolog_score:?}) must decisively outscore helical decoy ({decoy_score:?})"
        );
        assert_eq!(
            homolog_score,
            scorer.score_unpacked_joint(&homolog_3di, Some(&homolog_aa)),
            "packed and unpacked joint 3Di prefilter scores must be bit-identical"
        );
    }

    #[test]
    fn long_query_u32_csr_zero_truncation_and_strided_repeat_preservation() {
        // 3,200-residue query (> u16::MAX / 25) with 32 repeats of a 6-state motif and a unique C-tail.
        let mut query = Vec::with_capacity(3_200);
        for i in 0..3_180usize {
            query.push(State3Di::ALL[(i * 7 + (i / 17)) % 20]);
        }
        let c_tail: Vec<State3Di> = [
            0usize, 1, 2, 3, 5, 7, 8, 10, 11, 13, 14, 15, 0, 1, 2, 3, 5, 7, 8, 10,
        ]
        .into_iter()
        .map(|i| State3Di::ALL[i])
        .collect();
        query.extend_from_slice(&c_tail);
        assert_eq!(query.len(), 3_200);

        let scorer = Query3DiScorer::new(&query);
        let Query3DiScorer::Indexed(ref ix) = scorer else {
            panic!("3200-residue canonical 3Di query must build Indexed scorer");
        };
        assert!(
            ix.postings.len() <= 8_000 * 16,
            "capped CSR postings must stay bounded <= 128_000"
        );
        let tail_score = scorer.score_unpacked_joint(&c_tail, None);
        assert!(
            tail_score.best_diagonal_hits >= 200,
            "C-terminal motif at pos 3180 must remain indexed without u16 CSR overflow: {tail_score:?}"
        );

        // Short / all-Unknown bypass invariants
        assert!(matches!(
            Query3DiScorer::new(&[State3Di::S0, State3Di::S1]),
            Query3DiScorer::ShortBypass { query_len: 2 }
        ));
        assert!(matches!(
            Query3DiScorer::new(&[State3Di::Unknown; 16]),
            Query3DiScorer::ShortBypass { .. }
        ));
    }

    #[test]
    fn test_residue_x_never_seeds_or_matches_kmer_prefilter() {
        use super::{MultiQueryKmerScorer, PrefilterScore, QueryKmerScorer};

        let poly_x = vec![Residue::X; 30];
        let poly_e = vec![Residue::E; 30];
        let packed_x = crate::packed::pack_residues_5bit(&poly_x);
        let packed_e = crate::packed::pack_residues_5bit(&poly_e);

        let x_scorer = QueryKmerScorer::new(&poly_x);
        let e_scorer = QueryKmerScorer::new(&poly_e);

        assert_eq!(x_scorer.score_centroid(&poly_x), PrefilterScore::default());
        assert_eq!(x_scorer.score_centroid(&poly_e), PrefilterScore::default());
        assert_eq!(e_scorer.score_centroid(&poly_x), PrefilterScore::default());
        assert_eq!(
            x_scorer.score_packed_centroid(&packed_x, 30),
            PrefilterScore::default()
        );
        assert_eq!(
            e_scorer.score_packed_centroid(&packed_x, 30),
            PrefilterScore::default()
        );
        assert_eq!(
            x_scorer.score_packed_centroid(&packed_e, 30),
            PrefilterScore::default()
        );

        let multi = MultiQueryKmerScorer::from_scorers(&[e_scorer, x_scorer]);
        let (accepted, score) = multi.evaluate_packed_centroid(&packed_x, 30, 30);
        assert!(!accepted, "MultiQueryKmerScorer must reject 30x X target");
        assert_eq!(score, PrefilterScore::default());
    }

    fn reference_kadane_diag_original(
        ix: &super::IndexedQuery3DiKmers,
        target_3di: &[State3Di],
        target_aa: Option<&[Residue]>,
        diag_idx: usize,
    ) -> i32 {
        let q_len = usize::from(ix.query_len.get());
        let (q_start, t_start) = if diag_idx >= q_len {
            (0usize, diag_idx - q_len)
        } else {
            (q_len - diag_idx, 0usize)
        };
        let overlap = (q_len.saturating_sub(q_start)).min(target_3di.len().saturating_sub(t_start));
        let mut cur = 0i32;
        let mut best = 0i32;
        if let Some(t_aa_full) = target_aa
            && ix.query_joint_row_off.len() == q_len
            && t_aa_full.len() >= t_start + overlap
        {
            for idx in 0..overlap {
                let q_s3 = usize::from(ix.query_joint_row_off[q_start + idx].s3_off);
                let q_aa = usize::from(ix.query_joint_row_off[q_start + idx].aa_off) >> 5;
                let s3 =
                    i32::from(ix.scores_3di_x2_flat[q_s3 + target_3di[t_start + idx].as_usize()]);
                let s1 =
                    i32::from(super::BLOSUM62_SCORES[q_aa][t_aa_full[t_start + idx].as_usize()]);
                cur = (cur + s3 + s1).max(0);
                if cur > best {
                    best = cur;
                }
            }
        } else {
            for idx in 0..overlap {
                let q_s3 = usize::from(ix.query_3di_row_off[q_start + idx]);
                let s3 =
                    i32::from(ix.scores_3di_x2_flat[q_s3 + target_3di[t_start + idx].as_usize()]);
                cur = (cur + s3).max(0);
                if cur > best {
                    best = cur;
                }
            }
        }
        best
    }

    fn reference_score_unpacked_original(
        scorer: &Query3DiScorer,
        target_3di: &[State3Di],
        target_aa: Option<&[Residue]>,
    ) -> super::PrefilterScore {
        let Query3DiScorer::Indexed(ix) = scorer else {
            return super::PrefilterScore::default();
        };
        let q_len = usize::from(ix.query_len.get());
        let t_len = target_3di.len().min(usize::from(u16::MAX));
        if t_len < 3 {
            return super::PrefilterScore::default();
        }
        let mut diag_scores = vec![0u16; q_len + t_len + 1];
        let mut touched: Vec<u32> = Vec::new();
        for (t_pos, win) in target_3di[..t_len].windows(3).enumerate() {
            let (a, b, c) = (win[0].as_usize(), win[1].as_usize(), win[2].as_usize());
            if a >= 20 || b >= 20 || c >= 20 {
                continue;
            }
            let key = (a * 20 + b) * 20 + c;
            if (ix.presence_bits[key >> 6] & (1u64 << (key & 63))) == 0 {
                continue;
            }
            let (start, end) = match &ix.head_offsets {
                super::CsrHeadOffsets::CompactU16(off) => {
                    (usize::from(off[key]), usize::from(off[key + 1]))
                }
                super::CsrHeadOffsets::WideU32(off) => (off[key] as usize, off[key + 1] as usize),
            };
            let base_d = t_pos + q_len;
            for &posting in &ix.postings[start..end] {
                let d = base_d - usize::from(posting.query_pos.get());
                let prev = diag_scores[d];
                if prev == 0 {
                    touched.push(u32::try_from(d).expect("d fits u32"));
                }
                diag_scores[d] = prev.saturating_add(u16::from(posting.weight));
            }
        }
        if touched.is_empty() {
            return super::PrefilterScore::default();
        }

        let mut top_diags: [(u16, u32); super::TOP_DIAGONALS_FOR_UNGAPPED] =
            [(0, 0); super::TOP_DIAGONALS_FOR_UNGAPPED];
        let mut top_len = 0usize;
        let mut peak_seed_sum = 0u16;
        for &d_u32 in &touched {
            let d = d_u32 as usize;
            let s = diag_scores[d];
            diag_scores[d] = 0;
            if s > peak_seed_sum {
                peak_seed_sum = s;
            }
            if top_len < super::TOP_DIAGONALS_FOR_UNGAPPED {
                top_diags[top_len] = (s, d_u32);
                top_len += 1;
            } else if let Some((min_i, min_v)) = top_diags
                .iter()
                .enumerate()
                .min_by_key(|(_, x)| (x.0, core::cmp::Reverse(x.1)))
                && s > min_v.0
            {
                top_diags[min_i] = (s, d_u32);
            }
        }
        let mut best_ungapped = 0i32;
        for &(_, d_u32) in &top_diags[..top_len] {
            let best = reference_kadane_diag_original(ix, target_3di, target_aa, d_u32 as usize);
            if best > best_ungapped {
                best_ungapped = best;
            }
        }
        let best_u16 =
            u16::try_from(best_ungapped.clamp(0, i32::from(u16::MAX))).unwrap_or(u16::MAX);
        super::PrefilterScore {
            best_diagonal_hits: best_u16,
            exact_3mer_hits: peak_seed_sum,
        }
    }

    fn lcg_next(state: &mut u64) -> usize {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 32) as u32 as usize
    }

    #[test]
    fn query_3di_scorer_bit_identical_to_reference_across_edge_cases_and_ties() {
        // 1. Sparse (`BitsetGated`, `CompactU16`) and dense (`DirectOffsets`, `CompactU16`) queries
        let sparse_q: Vec<State3Di> = (0..18usize).map(|i| State3Di::ALL[(i * 3) % 20]).collect();
        let sparse_aa: Vec<Residue> = (0..18usize).map(|i| Residue::ALL[i % 20]).collect();
        let sparse_scorer = Query3DiScorer::new_joint(&sparse_q, &sparse_aa);
        if let Query3DiScorer::Indexed(ref ix) = sparse_scorer {
            assert_eq!(ix.lookup_policy, super::PresenceLookupPolicy::BitsetGated);
            assert!(matches!(
                ix.head_offsets,
                super::CsrHeadOffsets::CompactU16(_)
            ));
        }

        let mut rng = 0x5EED_3D10_u64;
        let dense_q: Vec<State3Di> = (0..1_200usize)
            .map(|_| State3Di::ALL[lcg_next(&mut rng) % 20])
            .collect();
        let dense_aa: Vec<Residue> = (0..1_200usize)
            .map(|_| Residue::ALL[lcg_next(&mut rng) % 20])
            .collect();
        let dense_scorer = Query3DiScorer::new_joint(&dense_q, &dense_aa);
        if let Query3DiScorer::Indexed(ref ix) = dense_scorer {
            assert_eq!(ix.lookup_policy, super::PresenceLookupPolicy::DirectOffsets);
            assert!(matches!(
                ix.head_offsets,
                super::CsrHeadOffsets::CompactU16(_)
            ));
        }

        // Edge-case targets: short (<3), Unknown at positions 0/1/2/mid/end, dense Unknown runs,
        // zero-hit targets, and exact top-6 tie stress targets
        let mut edge_targets: Vec<Vec<State3Di>> = vec![
            vec![],
            vec![State3Di::S0],
            vec![State3Di::S0, State3Di::S1],
            vec![State3Di::Unknown; 10],
            vec![State3Di::Unknown, State3Di::S0, State3Di::S3, State3Di::S6],
            vec![State3Di::S0, State3Di::Unknown, State3Di::S3, State3Di::S6],
            vec![State3Di::S0, State3Di::S3, State3Di::Unknown, State3Di::S6],
            vec![
                State3Di::S0,
                State3Di::S3,
                State3Di::S6,
                State3Di::Unknown,
                State3Di::S9,
                State3Di::S12,
                State3Di::S15,
            ],
            vec![
                State3Di::S0,
                State3Di::S3,
                State3Di::S6,
                State3Di::Unknown,
                State3Di::Unknown,
                State3Di::S9,
                State3Di::S12,
                State3Di::S15,
            ],
            vec![State3Di::S17; 64],
        ];
        // Repeated motif generating >6 tied diagonals in non-monotonic first-touch order
        let mut tie_target = Vec::new();
        for rep in 0..12usize {
            tie_target.push(sparse_q[0]);
            tie_target.push(sparse_q[1]);
            tie_target.push(sparse_q[2]);
            for _ in 0..=(rep % 4) {
                tie_target.push(State3Di::Unknown);
            }
        }
        edge_targets.push(tie_target);

        for scorer in [&sparse_scorer, &dense_scorer] {
            for target in &edge_targets {
                let t_aa: Vec<Residue> = (0..target.len())
                    .map(|i| Residue::ALL[(i * 7 + 1) % 20])
                    .collect();
                let exp_3di = reference_score_unpacked_original(scorer, target, None);
                let exp_joint = reference_score_unpacked_original(scorer, target, Some(&t_aa));
                assert_eq!(scorer.score_unpacked_joint(target, None), exp_3di);
                assert_eq!(scorer.score_unpacked_joint(target, Some(&t_aa)), exp_joint);

                let packed_3di = pack_3di_5bit(target);
                let packed_aa = pack_residues_5bit(&t_aa);
                let t_len = u16::try_from(target.len()).expect("fits");
                assert_eq!(scorer.score_packed_3di(&packed_3di, t_len), exp_3di);
                assert_eq!(
                    scorer.score_packed_joint(&packed_3di, &packed_aa, t_len),
                    exp_joint
                );
                // Corrupt/truncated packed_aa falls back to pure-3Di Kadane identically to original
                assert_eq!(scorer.score_packed_joint(&packed_3di, &[], t_len), exp_3di);
            }
        }
    }

    #[test]
    fn query_3di_scorer_bit_identical_on_u16_saturation_wide_u32_long_targets_and_unwind() {
        // 1. u16::MAX diagonal saturation with exact-only high-weight matrix (fast O(1) neighbors)
        let mut exact_hi_scores = [[-10i8; 21]; 21];
        for (i, row) in exact_hi_scores.iter_mut().take(20).enumerate() {
            row[i] = 100;
        }
        let mut sat_rng = 0x1111_2222_3333_4444_u64;
        let sat_q: Vec<State3Di> = (0..320usize)
            .map(|_| State3Di::ALL[lcg_next(&mut sat_rng) % 20])
            .collect();
        let sat_scorer = Query3DiScorer::with_scores(&sat_q, &exact_hi_scores);
        let sat_got = sat_scorer.score_unpacked_joint(&sat_q, None);
        let sat_exp = reference_score_unpacked_original(&sat_scorer, &sat_q, None);
        assert_eq!(sat_got, sat_exp);
        assert_eq!(sat_got.exact_3mer_hits, u16::MAX);

        // 2. WideU32 CSR (> 65,535 postings) + long target (> MAX_TLS_DIAG_CAP = 8_192)
        // Sparse 4-neighbor matrix (`diag = 10`, `next = 6`, rest `-10`) builds in milliseconds.
        let mut sparse_nb_scores = [[-10i8; 21]; 21];
        for i in 0..20usize {
            sparse_nb_scores[i][i] = 10;
            sparse_nb_scores[i][(i + 1) % 20] = 6;
        }
        let mut rng = 0xCAFE_BABE_1234_5678_u64;
        let wide_q: Vec<State3Di> = (0..22_000usize)
            .map(|_| State3Di::ALL[lcg_next(&mut rng) % 20])
            .collect();
        let wide_scorer = Query3DiScorer::with_scores(&wide_q, &sparse_nb_scores);
        if let Query3DiScorer::Indexed(ref ix) = wide_scorer {
            assert!(
                ix.postings.len() > usize::from(u16::MAX),
                "22,000-residue 4-neighbor query must exercise WideU32 CSR ({} postings)",
                ix.postings.len()
            );
            assert!(matches!(ix.head_offsets, super::CsrHeadOffsets::WideU32(_)));
        }
        let long_t: Vec<State3Di> = (0..4_500usize)
            .map(|i| {
                if i % 311 == 0 {
                    State3Di::Unknown
                } else {
                    State3Di::ALL[lcg_next(&mut rng) % 20]
                }
            })
            .collect();
        assert_eq!(
            wide_scorer.score_unpacked_joint(&long_t, None),
            reference_score_unpacked_original(&wide_scorer, &long_t, None)
        );

        // 3. Verify unwind isolation: panicking while holding TLS scratch never poisons next call
        let _ = std::panic::catch_unwind(|| {
            super::with_tls_3di_diag_scratch(|sc| {
                sc.ensure_diag_buffers(128);
                sc.diag_scores[10] = 9999;
                panic!("simulated unwind mid-scoring");
            });
        });
        let probe_q = vec![State3Di::S0, State3Di::S1, State3Di::S2, State3Di::S3];
        let probe_scorer = Query3DiScorer::new(&probe_q);
        assert_eq!(
            probe_scorer.score_unpacked_joint(&probe_q, None),
            reference_score_unpacked_original(&probe_scorer, &probe_q, None)
        );
    }

    #[test]
    fn query_3di_scorer_bit_identical_across_pseudorandom_corpus() {
        let mut rng = 0xD1A6_5C07_9E37_79B9_u64;
        for case in 0..220usize {
            let q_len = 3 + (lcg_next(&mut rng) % 450);
            let t_len = 3 + (lcg_next(&mut rng) % 600);
            let q_3di: Vec<State3Di> = (0..q_len)
                .map(|_| {
                    let r = lcg_next(&mut rng) % 22;
                    if r >= 20 {
                        State3Di::Unknown
                    } else {
                        State3Di::ALL[r]
                    }
                })
                .collect();
            let q_aa: Vec<Residue> = (0..q_len)
                .map(|_| Residue::ALL[lcg_next(&mut rng) % 20])
                .collect();
            let t_3di: Vec<State3Di> = (0..t_len)
                .map(|_| {
                    let r = lcg_next(&mut rng) % 23;
                    if r >= 20 {
                        State3Di::Unknown
                    } else {
                        State3Di::ALL[r]
                    }
                })
                .collect();
            let t_aa: Vec<Residue> = (0..t_len)
                .map(|_| Residue::ALL[lcg_next(&mut rng) % 20])
                .collect();

            let scorer = if case % 2 == 0 {
                Query3DiScorer::new_joint(&q_3di, &q_aa)
            } else {
                Query3DiScorer::new(&q_3di)
            };
            let aa_opt = (case % 2 == 0).then_some(t_aa.as_slice());
            let expected = reference_score_unpacked_original(&scorer, &t_3di, aa_opt);
            let actual = scorer.score_unpacked_joint(&t_3di, aa_opt);
            assert_eq!(
                actual, expected,
                "random corpus mismatch at case={case} q_len={q_len} t_len={t_len}"
            );

            let p3 = pack_3di_5bit(&t_3di);
            let t_len_u16 = u16::try_from(t_len).expect("fits");
            let packed_actual = if case % 2 == 0 {
                let pa = pack_residues_5bit(&t_aa);
                scorer.score_packed_joint(&p3, &pa, t_len_u16)
            } else {
                scorer.score_packed_3di(&p3, t_len_u16)
            };
            assert_eq!(
                packed_actual, expected,
                "packed random corpus mismatch at case={case} q_len={q_len} t_len={t_len}"
            );
        }
    }
}
