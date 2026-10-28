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
        let grp = u32::from(MurphyGroup::from_residue(res).as_u16());
        let bits = ((self.bits << 3) | grp) & Self::MASK;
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
}
