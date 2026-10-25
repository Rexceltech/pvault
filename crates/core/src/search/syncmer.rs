//! Context-Free Open Syncmer Extraction (`pvault_core::search::syncmer`).

use crate::search::kmer_prefilter::MurphyGroup;
use crate::simd::visit_packed_residues_5bit;
use crate::types::Residue;
use core::ops::ControlFlow;

// ============================================================================
// Context-Free Open Syncmer Extraction (`SectionKind::SyncmerIndex`)
// ============================================================================

/// Minimum query length required to use Stage 0 (`SectionKind::SyncmerIndex`); shorter queries
/// bypass directly to Stage 1 (`QueryKmerScorer`) to guarantee zero false negatives on short peptides.
pub const SYNCMER_BYPASS_QUERY_LEN: usize = 16;

/// Returns the inclusive `(min_centroid_len, max_centroid_len)` bounds compatible with global
/// query-to-centroid homology search for a query of length `query_len`.
///
/// Because `align_query_to_centroid` computes a global Needleman-Wunsch alignment across
/// `(0..query_len) x (0..centroid_len)` and `DiagonalHistogram` buckets diagonals modulo 512,
/// centroids more than 2x shorter or 2x longer than `query_len` cannot form global homologs without
/// `>= 50%` gap columns and are pruned before Stage 1/2 to eliminate giant-centroid (`10,000..45,000 aa`)
/// random $k$-mer sponge collisions.
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "min_len and max_len are explicitly checked against u16::MAX as usize before casting to u16"
)]
pub const fn homolog_centroid_len_bounds(query_len: usize) -> (u16, u16) {
    let half = query_len / 2;
    // Allow multi-domain full-length queries (`800+ aa`) to match single-domain Pfam centroids (`>= 20 aa`)
    let min_domain = if half > 20 { 20 } else { half };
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

/// Rolling 7-residue window in the 3-bit `MurphyGroup` alphabet (`21 bits`).
#[derive(Copy, Clone, Debug, Default)]
struct RollingMurphy7Mer {
    bits: u32,
    primed: u8,
}

impl RollingMurphy7Mer {
    const WINDOW: usize = 7;
    const MASK: u32 = (1 << 21) - 1;

    #[inline]
    const fn new() -> Self {
        Self { bits: 0, primed: 0 }
    }

    #[inline]
    fn push(&mut self, res: Residue) -> Option<u32> {
        let grp = u32::from(MurphyGroup::from_residue(res).as_u16());
        self.bits = ((self.bits << 3) | grp) & Self::MASK;
        if (self.primed as usize) < Self::WINDOW {
            self.primed += 1;
        }
        if (self.primed as usize) == Self::WINDOW {
            Some(self.bits)
        } else {
            None
        }
    }
}

/// Maps a 21-bit Murphy-8 7-mer to its 18-bit `SyncmerBucketId`.
#[inline]
const fn bucket_from_murphy7(bits21: u32) -> SyncmerBucketId {
    let mixed = bits21.wrapping_mul(0x9E37_79B9);
    SyncmerBucketId((mixed >> 14) & SyncmerBucketId::MASK)
}

/// Evaluates whether a 21-bit Murphy-8 7-mer is a context-free Open Syncmer `(k = 7, s = 2, t = 2)`.
///
/// A 7-mer contains 6 overlapping 2-mers (`i in 0..6`). It is selected if and only if the minimum
/// hashed 2-mer occurs at middle offset `t = 2`.
#[inline]
const fn classify_open_syncmer7(bits21: u32) -> (Option<SyncmerBucketId>, u16, SyncmerBucketId) {
    let mut min_hash = u16::MAX;
    let mut min_pos = 0usize;
    let mut i = 0usize;
    while i < 6 {
        let shift = (5 - i) * 3;
        let sub2 = (bits21 >> shift) & 0x3F;
        // Bijective 16-bit avalanche hash over the 6-bit 2-mer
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

/// Extracts sorted, deduplicated context-free Open Syncmer buckets from an unpacked `&[Residue]` slice
/// into `out` (clearing `out` first).
///
/// If a short sequence (`>= 7` residues) contains no `t = 2` Open Syncmer, falls back to emitting the
/// single 7-mer with the minimum internal 2-mer hash so every sequence of length `>= 7` is indexed.
pub fn extract_open_syncmers_residues(residues: &[Residue], out: &mut Vec<SyncmerBucketId>) {
    out.clear();
    if residues.len() < RollingMurphy7Mer::WINDOW {
        return;
    }
    let mut roller = RollingMurphy7Mer::new();
    let mut best_fallback: Option<(u16, SyncmerBucketId)> = None;

    for &res in residues {
        if let Some(bits21) = roller.push(res) {
            let (sel, min_hash, bucket) = classify_open_syncmer7(bits21);
            if let Some(b) = sel {
                out.push(b);
            }
            if best_fallback.is_none_or(|(best_h, _)| min_hash < best_h) {
                best_fallback = Some((min_hash, bucket));
            }
        }
    }
    if out.is_empty()
        && let Some((_, fb_bucket)) = best_fallback
    {
        out.push(fb_bucket);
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
    if usize::from(centroid_len) < RollingMurphy7Mer::WINDOW {
        return;
    }
    let mut roller = RollingMurphy7Mer::new();
    let mut best_fallback: Option<(u16, SyncmerBucketId)> = None;

    let _ = visit_packed_residues_5bit(packed_aa, centroid_len, |_idx, res| {
        if let Some(bits21) = roller.push(res) {
            let (sel, min_hash, bucket) = classify_open_syncmer7(bits21);
            if let Some(b) = sel {
                out.push(b);
            }
            if best_fallback.is_none_or(|(best_h, _)| min_hash < best_h) {
                best_fallback = Some((min_hash, bucket));
            }
        }
        ControlFlow::Continue(())
    });

    if out.is_empty()
        && let Some((_, fb_bucket)) = best_fallback
    {
        out.push(fb_bucket);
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
    if residues.len() < RollingMurphy7Mer::WINDOW {
        return;
    }
    let mut roller = RollingMurphy7Mer::new();
    for &res in residues {
        if let Some(bits21) = roller.push(res) {
            let (sel, _, _) = classify_open_syncmer7(bits21);
            if let Some(b) = sel {
                out.push(b);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
}
