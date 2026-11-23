//! Section 4 Segment-Aware Reference Sequence Sub-Arena (`PV3DREF1`) & Piecewise-Affine Coordinate Translation
//! (`pvault_core::types::raw_p3d::ref_segments`).

use super::{
    PolymerGapRun, polymer_offset_0based_slice, polymer_sep_slice,
    translate_canonical_1based_exact, translate_canonical_1based_modeled_subspan,
};
use core::ops::Range;

/// 8-byte magic identifier for the Section 4 Segment-Aware Reference Sequence Sub-Arena
/// (`"PV3DREF1"`, `P3D_VERSION = 5`, `INV-PV3DREF1-LAYOUT-1`).
pub const PV3D_REF_SEG_MAGIC: [u8; 8] = *b"PV3DREF1";

/// Bounded DoS-guard ceiling on persisted [`RawRefSeqSegment`] entries per chimeric chain.
pub const MAX_REF_SEGMENTS_PER_CHAIN: usize = 64;

/// `RawRefSeqSegment::flags` bit 0: marks all segments belonging to the chain's primary
/// (dominant modeled-atom-count) `UniProt` accession.
pub const REF_SEG_FLAG_PRIMARY_ACC: u8 = 1 << 0;

/// Union of all valid [`RawRefSeqSegment::flags`] bits.
pub const REF_SEG_FLAG_ALL_KNOWN: u8 = REF_SEG_FLAG_PRIMARY_ACC;

/// 64-byte cache-line-aligned header at the start of the Section 4 `PV3DREF1` sub-arena
/// (`INV-PV3DREF1-LAYOUT-1`).
///
/// Followed immediately by four 64-byte-aligned flat arrays with zero-filled inter-array padding:
/// 1. `ref_chain_ids: [u32; num_ref_chains]` at offset `64` (strictly ascending `P3dChainId < num_chains`)
/// 2. `ref_seg_offsets: [u32; num_ref_chains + 1]` at `align_up(chain_ids_end, 64)`
/// 3. `segments: [RawRefSeqSegment; total_segments]` at `align_up(offsets_end, 64)`
/// 4. `acc_index: [RawRefAccessionEntry; num_acc_entries]` at `align_up(segments_end, 64)`
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawRefSeqSegmentSubArenaHeader {
    pub magic: [u8; 8],
    pub num_chains: u32,
    pub num_ref_chains: u32,
    pub total_segments: u32,
    pub num_acc_entries: u32,
    pub padded_byte_len: u64,
    pub flags: u32,
    pub reserved: [u32; 7],
}

const _: () = assert!(core::mem::size_of::<RawRefSeqSegmentSubArenaHeader>() == 64);
const _: () = assert!(core::mem::align_of::<RawRefSeqSegmentSubArenaHeader>() == 64);
const _: () = assert!(core::mem::offset_of!(RawRefSeqSegmentSubArenaHeader, num_chains) == 8);
const _: () = assert!(core::mem::offset_of!(RawRefSeqSegmentSubArenaHeader, num_ref_chains) == 12);
const _: () = assert!(core::mem::offset_of!(RawRefSeqSegmentSubArenaHeader, total_segments) == 16);
const _: () = assert!(core::mem::offset_of!(RawRefSeqSegmentSubArenaHeader, num_acc_entries) == 20);
const _: () = assert!(core::mem::offset_of!(RawRefSeqSegmentSubArenaHeader, padded_byte_len) == 24);
const _: () = assert!(core::mem::offset_of!(RawRefSeqSegmentSubArenaHeader, flags) == 32);
const _: () = assert!(core::mem::offset_of!(RawRefSeqSegmentSubArenaHeader, reserved) == 36);

/// 32-byte (`2` per 64B cache line) piecewise-affine reference sequence segment stored inside
/// `PV3DREF1` (`INV-PV3DREF1-BIJECTION-2`).
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawRefSeqSegment {
    /// Uppercase ASCII `UniProt` accession right-padded with `\0` (`1..=16` bytes).
    pub ref_accession: [u8; 16],
    /// 0-based inclusive `ModelAtomIdx0` start on the modeled structural chain.
    pub chain_atom_start: u16,
    /// 0-based exclusive `ModelAtomIdx0` end on the modeled structural chain.
    pub chain_atom_end: u16,
    /// 1-based inclusive canonical residue start on `ref_accession` (`>= 1`).
    pub ref_start_1based: u16,
    /// 1-based inclusive canonical residue end on `ref_accession` (`>= ref_start_1based`).
    pub ref_end_1based: u16,
    /// Bitmask (`REF_SEG_FLAG_PRIMARY_ACC`).
    pub flags: u8,
    /// Reserved zero padding (`[0; 7]`).
    pub reserved: [u8; 7],
}

const _: () = assert!(core::mem::size_of::<RawRefSeqSegment>() == 32);
const _: () = assert!(core::mem::align_of::<RawRefSeqSegment>() == 32);
const _: () = assert!(core::mem::offset_of!(RawRefSeqSegment, chain_atom_start) == 16);
const _: () = assert!(core::mem::offset_of!(RawRefSeqSegment, chain_atom_end) == 18);
const _: () = assert!(core::mem::offset_of!(RawRefSeqSegment, ref_start_1based) == 20);
const _: () = assert!(core::mem::offset_of!(RawRefSeqSegment, ref_end_1based) == 22);
const _: () = assert!(core::mem::offset_of!(RawRefSeqSegment, flags) == 24);
const _: () = assert!(core::mem::offset_of!(RawRefSeqSegment, reserved) == 25);

impl RawRefSeqSegment {
    /// Encodes a `1..=16` ASCII `UniProt` accession into uppercase right-NUL-padded `[u8; 16]`.
    #[inline]
    #[must_use]
    pub fn encode_ref_accession(raw: &str) -> Option<[u8; 16]> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.len() > 16 {
            return None;
        }
        let mut out = [0u8; 16];
        for (dst, b) in out.iter_mut().zip(trimmed.bytes()) {
            if !(b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
                return None;
            }
            *dst = b.to_ascii_uppercase();
        }
        Some(out)
    }

    /// Validates that `raw` contains `1..=16` leading uppercase ASCII accession bytes followed
    /// exclusively by trailing `\0` padding.
    #[inline]
    #[must_use]
    pub fn is_valid_ref_accession_bytes(raw: &[u8; 16]) -> bool {
        let mut seen_nul = false;
        let mut len = 0usize;
        for &b in raw {
            if b == 0 {
                seen_nul = true;
            } else if seen_nul {
                return false;
            } else if b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'-' || b == b'_' {
                len += 1;
            } else {
                return false;
            }
        }
        len > 0
    }

    /// Returns the trimmed uppercase ASCII reference accession string.
    #[inline]
    #[must_use]
    pub fn ref_accession_str(&self) -> &str {
        let len = self
            .ref_accession
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(16);
        core::str::from_utf8(&self.ref_accession[..len]).unwrap_or("")
    }

    /// Returns `true` iff this segment belongs to the chain's primary (dominant) `UniProt` accession.
    #[inline]
    #[must_use]
    pub const fn is_primary_accession(&self) -> bool {
        (self.flags & REF_SEG_FLAG_PRIMARY_ACC) != 0
    }

    /// Returns the modeled atom count (`chain_atom_end - chain_atom_start`) covered by this segment.
    #[inline]
    #[must_use]
    pub const fn atom_len(&self) -> u16 {
        self.chain_atom_end.saturating_sub(self.chain_atom_start)
    }

    /// Validates self-contained field invariants (independent of chain length or gap runs).
    #[inline]
    #[must_use]
    pub fn is_valid_fields(&self) -> bool {
        Self::is_valid_ref_accession_bytes(&self.ref_accession)
            && self.chain_atom_start < self.chain_atom_end
            && self.ref_start_1based >= 1
            && self.ref_end_1based >= self.ref_start_1based
            && (self.flags & !REF_SEG_FLAG_ALL_KNOWN) == 0
            && self.reserved == [0; 7]
    }
}

/// 24-byte sorted reverse accession index entry stored inside `PV3DREF1` (`INV-PV3DREF1-LAYOUT-1`).
///
/// Sorted strictly ascending by `(ref_accession, chain_id)` so standalone `.p3d` lookup of any
/// non-primary fusion partner (e.g. `P00720` inside `2RH1_A`) runs in $O(\log M)$ with zero heap
/// allocation (`INV-INGEST-OVER-STARTUP`).
#[repr(C, align(8))]
#[derive(
    Copy,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    bytemuck::Pod,
    bytemuck::Zeroable,
)]
pub struct RawRefAccessionEntry {
    pub ref_accession: [u8; 16],
    pub chain_id: u32,
    pub reserved: u32,
}

const _: () = assert!(core::mem::size_of::<RawRefAccessionEntry>() == 24);
const _: () = assert!(core::mem::align_of::<RawRefAccessionEntry>() == 8);
const _: () = assert!(core::mem::offset_of!(RawRefAccessionEntry, chain_id) == 16);
const _: () = assert!(core::mem::offset_of!(RawRefAccessionEntry, reserved) == 20);

/// Exact 64-byte-aligned byte offsets for the four contiguous arrays inside `PV3DREF1`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RefSeqSubArenaLayout {
    pub chain_ids_start: usize,
    pub chain_ids_end: usize,
    pub offsets_start: usize,
    pub offsets_end: usize,
    pub segments_start: usize,
    pub segments_end: usize,
    pub acc_index_start: usize,
    pub acc_index_end: usize,
    pub padded_byte_len: usize,
}

#[inline]
const fn align_up_64(val: usize) -> Option<usize> {
    match val.checked_add(63) {
        Some(v) => Some(v & !63),
        None => None,
    }
}

/// Computes exact 64-byte-aligned array offsets for a `PV3DREF1` sub-arena (`None` on overflow).
#[inline]
#[must_use]
pub const fn expected_ref_seq_sub_arena_layout(
    num_ref_chains: usize,
    total_segments: usize,
    num_acc_entries: usize,
) -> Option<RefSeqSubArenaLayout> {
    let chain_ids_start = core::mem::size_of::<RawRefSeqSegmentSubArenaHeader>();
    let Some(cids_bytes) = num_ref_chains.checked_mul(core::mem::size_of::<u32>()) else {
        return None;
    };
    let Some(chain_ids_end) = chain_ids_start.checked_add(cids_bytes) else {
        return None;
    };
    let Some(offsets_start) = align_up_64(chain_ids_end) else {
        return None;
    };
    let Some(offsets_count) = num_ref_chains.checked_add(1) else {
        return None;
    };
    let Some(offsets_bytes) = offsets_count.checked_mul(core::mem::size_of::<u32>()) else {
        return None;
    };
    let Some(offsets_end) = offsets_start.checked_add(offsets_bytes) else {
        return None;
    };
    let Some(segments_start) = align_up_64(offsets_end) else {
        return None;
    };
    let Some(segments_bytes) = total_segments.checked_mul(core::mem::size_of::<RawRefSeqSegment>())
    else {
        return None;
    };
    let Some(segments_end) = segments_start.checked_add(segments_bytes) else {
        return None;
    };
    let Some(acc_index_start) = align_up_64(segments_end) else {
        return None;
    };
    let Some(acc_bytes) = num_acc_entries.checked_mul(core::mem::size_of::<RawRefAccessionEntry>())
    else {
        return None;
    };
    let Some(acc_index_end) = acc_index_start.checked_add(acc_bytes) else {
        return None;
    };
    let Some(padded_byte_len) = align_up_64(acc_index_end) else {
        return None;
    };
    Some(RefSeqSubArenaLayout {
        chain_ids_start,
        chain_ids_end,
        offsets_start,
        offsets_end,
        segments_start,
        segments_end,
        acc_index_start,
        acc_index_end,
        padded_byte_len,
    })
}

/// Closed selector targeting which reference accession's segments in `PV3DREF1` define canonical
/// coordinates for a chimeric chain.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum RefSegmentTarget<'a> {
    /// Selects segments marked with [`REF_SEG_FLAG_PRIMARY_ACC`].
    #[default]
    PrimaryAccession,
    /// Selects segments matching the normalized accession if present on the chain, otherwise falls
    /// back to [`Self::PrimaryAccession`] (e.g. for PDB selectors like `"2RH1_A"` or entry codes).
    AccessionOrPrimary(&'a str),
    /// Selects strictly segments matching the normalized accession (empty if absent).
    ExactAccession(&'a str),
}

/// Structured fail-closed coordinate translation error for canonical 1-based lookups on linear or
/// segment-aware chimeric chains.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CanonicalPosError {
    /// Requested position lies strictly outside the chain's active canonical envelope `[span_start_1based..=span_end_1based]`.
    OutOfCanonicalSpan {
        requested_1based: u16,
        span_start_1based: u16,
        span_end_1based: u16,
    },
    /// Requested position falls inside an unmodeled internal loop or excised inter-segment gap `[gap_start_1based..=gap_end_1based]`.
    UnmodeledPolymerGap {
        requested_1based: u16,
        gap_start_1based: u16,
        gap_end_1based: u16,
    },
    /// Requested position maps ambiguously to multiple overlapping canonical segments for the same accession (e.g. tandem repeat).
    AmbiguousCanonicalPos { requested_1based: u16 },
}

/// Deterministically elects the primary `UniProt` accession for a non-empty per-chain slice of
/// [`RawRefSeqSegment`]s (dominant total modeled atom count, tie-broken by earliest
/// `chain_atom_start`, then lexicographically by `ref_accession`) and sets [`REF_SEG_FLAG_PRIMARY_ACC`]
/// strictly on all segments matching that accession.
pub fn elect_primary_ref_accession_flags(segments: &mut [RawRefSeqSegment]) {
    if segments.is_empty() {
        return;
    }
    let mut best_acc: Option<[u8; 16]> = None;
    let mut best_atoms: u32 = 0;
    let mut best_first_atom: u16 = u16::MAX;

    for i in 0..segments.len() {
        let acc = segments[i].ref_accession;
        if segments[..i].iter().any(|prev| prev.ref_accession == acc) {
            continue;
        }
        let mut total_atoms = 0u32;
        let mut first_atom = u16::MAX;
        for seg in segments.iter().filter(|s| s.ref_accession == acc) {
            total_atoms = total_atoms.saturating_add(u32::from(seg.atom_len()));
            first_atom = first_atom.min(seg.chain_atom_start);
        }
        let is_better = match best_acc {
            None => true,
            Some(prev_best) => {
                total_atoms > best_atoms
                    || (total_atoms == best_atoms
                        && (first_atom < best_first_atom
                            || (first_atom == best_first_atom && acc < prev_best)))
            }
        };
        if is_better {
            best_acc = Some(acc);
            best_atoms = total_atoms;
            best_first_atom = first_atom;
        }
    }

    if let Some(primary) = best_acc {
        for seg in segments.iter_mut() {
            if seg.ref_accession == primary {
                seg.flags |= REF_SEG_FLAG_PRIMARY_ACC;
            } else {
                seg.flags &= !REF_SEG_FLAG_PRIMARY_ACC;
            }
        }
    }
}

/// Validates all per-chain [`INV-PV3DREF1-BIJECTION-2`] invariants for `segments` against
/// `modeled_len` and `gap_runs`.
#[must_use]
pub fn validate_chain_ref_segments_bijection(
    segments: &[RawRefSeqSegment],
    modeled_len: usize,
    gap_runs: &[PolymerGapRun],
) -> bool {
    if segments.is_empty() || segments.len() > MAX_REF_SEGMENTS_PER_CHAIN {
        return false;
    }
    let mut prev_end = 0usize;
    let mut primary_acc: Option<[u8; 16]> = None;
    for seg in segments {
        if !seg.is_valid_fields() {
            return false;
        }
        let s = usize::from(seg.chain_atom_start);
        let e = usize::from(seg.chain_atom_end);
        if s < prev_end || e > modeled_len {
            return false;
        }
        let ref_span = usize::from(seg.ref_end_1based - seg.ref_start_1based);
        let poly_span = polymer_sep_slice(gap_runs, s, e - 1);
        if ref_span != poly_span {
            return false;
        }
        if seg.is_primary_accession() {
            match primary_acc {
                None => primary_acc = Some(seg.ref_accession),
                Some(prev) if prev != seg.ref_accession => return false,
                Some(_) => {}
            }
        }
        prev_end = e;
    }
    let Some(primary) = primary_acc else {
        return false;
    };
    segments
        .iter()
        .all(|seg| seg.is_primary_accession() == (seg.ref_accession == primary))
}

/// Resolves the active uppercase `[u8; 16]` reference accession key selected by `target` on `ref_segments`.
#[inline]
#[must_use]
pub fn resolve_target_ref_accession(
    ref_segments: &[RawRefSeqSegment],
    target: RefSegmentTarget<'_>,
) -> Option<[u8; 16]> {
    if ref_segments.is_empty() {
        return None;
    }
    match target {
        RefSegmentTarget::PrimaryAccession => ref_segments
            .iter()
            .find(|s| s.is_primary_accession())
            .map(|s| s.ref_accession),
        RefSegmentTarget::ExactAccession(raw) => {
            let key = RawRefSeqSegment::encode_ref_accession(raw)?;
            ref_segments
                .iter()
                .any(|s| s.ref_accession == key)
                .then_some(key)
        }
        RefSegmentTarget::AccessionOrPrimary(raw) => {
            if let Some(key) = RawRefSeqSegment::encode_ref_accession(raw)
                && ref_segments.iter().any(|s| s.ref_accession == key)
            {
                return Some(key);
            }
            ref_segments
                .iter()
                .find(|s| s.is_primary_accession())
                .map(|s| s.ref_accession)
        }
    }
}

/// Returns the effective target-accession modeled atom count in $O(S)$ ($S \le 64$, zero heap allocs):
/// returns `raw_span_len` on linear chains (`ref_segments.is_empty()`), or sums
/// `seg.chain_atom_end.min(raw_span_len) - seg.chain_atom_start` across segments matching `target`.
#[inline]
#[must_use]
pub fn effective_target_atom_len_for_segments(
    ref_segments: &[RawRefSeqSegment],
    raw_span_len: u16,
    target: RefSegmentTarget<'_>,
) -> u16 {
    if ref_segments.is_empty() {
        return raw_span_len;
    }
    let Some(key) = resolve_target_ref_accession(ref_segments, target) else {
        return 0;
    };
    let mut sum = 0u16;
    for seg in ref_segments {
        if seg.ref_accession == key {
            let capped_end = seg.chain_atom_end.min(raw_span_len);
            if seg.chain_atom_start < capped_end {
                sum = sum.saturating_add(capped_end - seg.chain_atom_start);
            }
        }
    }
    sum
}

/// Computes the 1-based canonical residue position for `atom_idx` inside `seg`.
#[inline]
#[must_use]
pub fn canonical_pos_1based_for_atom_in_segment(
    seg: &RawRefSeqSegment,
    gap_runs: &[PolymerGapRun],
    atom_idx: usize,
) -> usize {
    usize::from(seg.ref_start_1based).saturating_add(polymer_sep_slice(
        gap_runs,
        usize::from(seg.chain_atom_start),
        atom_idx,
    ))
}

/// Projects a 0-based `ModelAtomIdx0` onto its 1-based canonical residue position under `target`,
/// returning `None` for out-of-range indices or foreign fusion atoms (`INV-PV3DREF1-COORD-SAFETY-4`).
#[inline]
#[must_use]
pub fn canonical_pos_1based_for_atom_with_segments(
    chain_span_start0: u16,
    modeled_len: usize,
    gap_runs: &[PolymerGapRun],
    ref_segments: &[RawRefSeqSegment],
    target: RefSegmentTarget<'_>,
    atom_idx: usize,
) -> Option<usize> {
    if atom_idx >= modeled_len {
        return None;
    }
    if ref_segments.is_empty() {
        return Some(
            usize::from(chain_span_start0)
                .saturating_add(1)
                .saturating_add(polymer_offset_0based_slice(gap_runs, atom_idx)),
        );
    }
    let key = resolve_target_ref_accession(ref_segments, target)?;
    for seg in ref_segments {
        if seg.ref_accession != key {
            continue;
        }
        let s = usize::from(seg.chain_atom_start);
        let e = usize::from(seg.chain_atom_end);
        if e > modeled_len || s >= e {
            continue;
        }
        if atom_idx >= s && atom_idx < e {
            return Some(canonical_pos_1based_for_atom_in_segment(
                seg, gap_runs, atom_idx,
            ));
        }
    }
    None
}

/// Computes the inclusive 1-based canonical envelope `(min_ref1, max_ref1)` for active segments
/// matching `target` (or linear `(start1, end1)` when `ref_segments.is_empty()`).
#[inline]
#[must_use]
pub fn canonical_envelope_1based_with_segments(
    chain_span_start0: u16,
    modeled_len: usize,
    gap_runs: &[PolymerGapRun],
    ref_segments: &[RawRefSeqSegment],
    target: RefSegmentTarget<'_>,
) -> Option<(usize, usize)> {
    if modeled_len == 0 {
        return None;
    }
    if ref_segments.is_empty() {
        let start1 = usize::from(chain_span_start0).saturating_add(1);
        let end1 = start1.saturating_add(polymer_offset_0based_slice(gap_runs, modeled_len - 1));
        return Some((start1, end1));
    }
    let key = resolve_target_ref_accession(ref_segments, target)?;
    let mut min_ref1 = usize::MAX;
    let mut max_ref1 = 0usize;
    for seg in ref_segments {
        if seg.ref_accession != key {
            continue;
        }
        let s = usize::from(seg.chain_atom_start);
        let e = usize::from(seg.chain_atom_end);
        if e > modeled_len || s >= e {
            continue;
        }
        min_ref1 = min_ref1.min(usize::from(seg.ref_start_1based));
        max_ref1 = max_ref1.max(usize::from(seg.ref_end_1based));
    }
    (min_ref1 <= max_ref1).then_some((min_ref1, max_ref1))
}

#[inline]
fn clamp_usize_to_u16(val: usize) -> u16 {
    u16::try_from(val).unwrap_or(u16::MAX)
}

fn translate_pos_within_segment(
    seg: &RawRefSeqSegment,
    gap_runs: &[PolymerGapRun],
    pos_1based: u16,
) -> Result<usize, CanonicalPosError> {
    let target = usize::from(pos_1based);
    let seg_start = usize::from(seg.chain_atom_start);
    let seg_end = usize::from(seg.chain_atom_end);
    let mut lo = seg_start;
    let mut hi = seg_end;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let c = canonical_pos_1based_for_atom_in_segment(seg, gap_runs, mid);
        if c < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo < seg_end && canonical_pos_1based_for_atom_in_segment(seg, gap_runs, lo) == target {
        return Ok(lo);
    }
    let gap_start = if lo > seg_start {
        canonical_pos_1based_for_atom_in_segment(seg, gap_runs, lo - 1).saturating_add(1)
    } else {
        usize::from(seg.ref_start_1based)
    };
    let gap_end = if lo < seg_end {
        canonical_pos_1based_for_atom_in_segment(seg, gap_runs, lo).saturating_sub(1)
    } else {
        usize::from(seg.ref_end_1based)
    };
    Err(CanonicalPosError::UnmodeledPolymerGap {
        requested_1based: pos_1based,
        gap_start_1based: clamp_usize_to_u16(gap_start),
        gap_end_1based: clamp_usize_to_u16(gap_end.max(gap_start)),
    })
}

fn translate_pos_linear(
    chain_span_start0: u16,
    modeled_len: usize,
    gap_runs: &[PolymerGapRun],
    pos_1based: u16,
) -> Result<usize, CanonicalPosError> {
    if modeled_len == 0 {
        return Err(CanonicalPosError::OutOfCanonicalSpan {
            requested_1based: pos_1based,
            span_start_1based: 0,
            span_end_1based: 0,
        });
    }
    let start1 = usize::from(chain_span_start0).saturating_add(1);
    let end1 = start1.saturating_add(polymer_offset_0based_slice(gap_runs, modeled_len - 1));
    let target = usize::from(pos_1based);
    if target < start1 || target > end1 {
        return Err(CanonicalPosError::OutOfCanonicalSpan {
            requested_1based: pos_1based,
            span_start_1based: clamp_usize_to_u16(start1),
            span_end_1based: clamp_usize_to_u16(end1),
        });
    }
    if gap_runs.is_empty() {
        return Ok(target - start1);
    }
    let mut lo = 0usize;
    let mut hi = modeled_len;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let c = start1.saturating_add(polymer_offset_0based_slice(gap_runs, mid));
        if c < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo < modeled_len
        && start1.saturating_add(polymer_offset_0based_slice(gap_runs, lo)) == target
    {
        return Ok(lo);
    }
    let gap_start = if lo > 0 {
        start1
            .saturating_add(polymer_offset_0based_slice(gap_runs, lo - 1))
            .saturating_add(1)
    } else {
        start1
    };
    let gap_end = if lo < modeled_len {
        start1
            .saturating_add(polymer_offset_0based_slice(gap_runs, lo))
            .saturating_sub(1)
    } else {
        end1
    };
    Err(CanonicalPosError::UnmodeledPolymerGap {
        requested_1based: pos_1based,
        gap_start_1based: clamp_usize_to_u16(gap_start),
        gap_end_1based: clamp_usize_to_u16(gap_end.max(gap_start)),
    })
}

/// Translates a single 1-based canonical residue position onto its 0-based `ModelAtomIdx0` across
/// linear chains (`ref_segments.is_empty()`) or chimeric multi-segment `PV3DREF1` chains
/// (`INV-PV3DREF1-COORD-SAFETY-4`).
pub fn translate_canonical_pos_1based_with_segments(
    chain_span_start0: u16,
    modeled_len: usize,
    gap_runs: &[PolymerGapRun],
    ref_segments: &[RawRefSeqSegment],
    target: RefSegmentTarget<'_>,
    pos_1based: u16,
) -> Result<usize, CanonicalPosError> {
    if ref_segments.is_empty() {
        return translate_pos_linear(chain_span_start0, modeled_len, gap_runs, pos_1based);
    }
    let Some(key) = resolve_target_ref_accession(ref_segments, target) else {
        return Err(CanonicalPosError::OutOfCanonicalSpan {
            requested_1based: pos_1based,
            span_start_1based: 0,
            span_end_1based: 0,
        });
    };
    let mut min_ref1 = u16::MAX;
    let mut max_ref1 = 0u16;
    let mut matched_seg: Option<&RawRefSeqSegment> = None;
    let mut match_count = 0usize;
    let mut prev_end = 0u16;
    let mut next_start = u16::MAX;

    for seg in ref_segments {
        if seg.ref_accession != key {
            continue;
        }
        let s = usize::from(seg.chain_atom_start);
        let e = usize::from(seg.chain_atom_end);
        if e > modeled_len || s >= e {
            continue;
        }
        min_ref1 = min_ref1.min(seg.ref_start_1based);
        max_ref1 = max_ref1.max(seg.ref_end_1based);
        if pos_1based >= seg.ref_start_1based && pos_1based <= seg.ref_end_1based {
            match_count += 1;
            matched_seg = Some(seg);
        } else if seg.ref_end_1based < pos_1based {
            prev_end = prev_end.max(seg.ref_end_1based);
        } else if seg.ref_start_1based > pos_1based {
            next_start = next_start.min(seg.ref_start_1based);
        }
    }

    if min_ref1 > max_ref1 || pos_1based < min_ref1 || pos_1based > max_ref1 {
        let (s1, e1) = if min_ref1 <= max_ref1 {
            (min_ref1, max_ref1)
        } else {
            (0, 0)
        };
        return Err(CanonicalPosError::OutOfCanonicalSpan {
            requested_1based: pos_1based,
            span_start_1based: s1,
            span_end_1based: e1,
        });
    }
    if match_count > 1 {
        return Err(CanonicalPosError::AmbiguousCanonicalPos {
            requested_1based: pos_1based,
        });
    }
    if let Some(seg) = matched_seg {
        return translate_pos_within_segment(seg, gap_runs, pos_1based);
    }
    let gap_start = prev_end.saturating_add(1).max(min_ref1);
    let gap_end = next_start.saturating_sub(1).min(max_ref1);
    Err(CanonicalPosError::UnmodeledPolymerGap {
        requested_1based: pos_1based,
        gap_start_1based: gap_start,
        gap_end_1based: gap_end.max(gap_start),
    })
}

fn find_unique_overlapping_segment<'a>(
    modeled_len: usize,
    ref_segments: &'a [RawRefSeqSegment],
    target: RefSegmentTarget<'_>,
    s1: usize,
    e1: usize,
) -> Option<&'a RawRefSeqSegment> {
    let key = resolve_target_ref_accession(ref_segments, target)?;
    let mut found: Option<&RawRefSeqSegment> = None;
    for seg in ref_segments {
        if seg.ref_accession != key {
            continue;
        }
        let a_s = usize::from(seg.chain_atom_start);
        let a_e = usize::from(seg.chain_atom_end);
        if a_e > modeled_len || a_s >= a_e {
            continue;
        }
        let r_s = usize::from(seg.ref_start_1based);
        let r_e = usize::from(seg.ref_end_1based);
        if r_s <= e1 && r_e >= s1 {
            if found.is_some() {
                return None;
            }
            found = Some(seg);
        }
    }
    let seg = found?;
    (s1 >= usize::from(seg.ref_start_1based) && e1 <= usize::from(seg.ref_end_1based))
        .then_some(seg)
}

/// Segment-aware sibling of [`translate_canonical_1based_exact`]: succeeds strictly when `[s1..=e1]`
/// maps without internal missing residues onto a **single** matching segment (`INV-PV3DREF1-COORD-SAFETY-4`).
#[must_use]
pub fn translate_canonical_1based_exact_with_segments(
    chain_span_start0: u16,
    modeled_len: usize,
    gap_runs: &[PolymerGapRun],
    ref_segments: &[RawRefSeqSegment],
    target: RefSegmentTarget<'_>,
    s1: usize,
    e1: usize,
) -> Option<Range<usize>> {
    if ref_segments.is_empty() {
        return translate_canonical_1based_exact(chain_span_start0, modeled_len, gap_runs, s1, e1);
    }
    if modeled_len == 0 || s1 == 0 || s1 > e1 {
        return None;
    }
    let seg = find_unique_overlapping_segment(modeled_len, ref_segments, target, s1, e1)?;
    let seg_start = usize::from(seg.chain_atom_start);
    let seg_end = usize::from(seg.chain_atom_end);
    let mut lo = seg_start;
    let mut hi = seg_end;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if canonical_pos_1based_for_atom_in_segment(seg, gap_runs, mid) < s1 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let r_start = lo;
    if r_start >= seg_end || canonical_pos_1based_for_atom_in_segment(seg, gap_runs, r_start) != s1
    {
        return None;
    }
    let req_len = e1 - s1 + 1;
    let r_end_excl = r_start.checked_add(req_len)?;
    if r_end_excl > seg_end
        || canonical_pos_1based_for_atom_in_segment(seg, gap_runs, r_end_excl - 1) != e1
    {
        return None;
    }
    if gap_runs.iter().any(|g| {
        let idx = usize::from(g.atom_idx);
        idx > r_start && idx < r_end_excl
    }) {
        return None;
    }
    Some(r_start..r_end_excl)
}

/// Segment-aware sibling of [`translate_canonical_1based_modeled_subspan`]: succeeds strictly when
/// `[s1..=e1]` maps onto a **single** matching segment without spanning foreign fusion insertions.
#[must_use]
pub fn translate_canonical_1based_modeled_subspan_with_segments(
    chain_span_start0: u16,
    modeled_len: usize,
    gap_runs: &[PolymerGapRun],
    ref_segments: &[RawRefSeqSegment],
    target: RefSegmentTarget<'_>,
    s1: usize,
    e1: usize,
) -> Option<Range<usize>> {
    if ref_segments.is_empty() {
        return translate_canonical_1based_modeled_subspan(
            chain_span_start0,
            modeled_len,
            gap_runs,
            s1,
            e1,
        );
    }
    if modeled_len == 0 || s1 == 0 || s1 > e1 {
        return None;
    }
    let seg = find_unique_overlapping_segment(modeled_len, ref_segments, target, s1, e1)?;
    let seg_start = usize::from(seg.chain_atom_start);
    let seg_end = usize::from(seg.chain_atom_end);
    let mut lo = seg_start;
    let mut hi = seg_end;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if canonical_pos_1based_for_atom_in_segment(seg, gap_runs, mid) < s1 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let r_start = lo;
    let mut lo2 = r_start;
    let mut hi2 = seg_end;
    while lo2 < hi2 {
        let mid = lo2 + ((hi2 - lo2) >> 1);
        if canonical_pos_1based_for_atom_in_segment(seg, gap_runs, mid) <= e1 {
            lo2 = mid + 1;
        } else {
            hi2 = mid;
        }
    }
    let r_end_excl = lo2;
    (r_start < r_end_excl).then_some(r_start..r_end_excl)
}

/// Zero-copy view over the Section 4 Segment-Aware Reference Sequence Sub-Arena
/// (`PV3DREF1`, `INV-PV3DREF1-LAYOUT-1`).
#[derive(Copy, Clone, Debug, Default)]
pub struct RefSeqSubArenaView<'a> {
    pub(super) present: bool,
    pub(super) ref_chain_ids: &'a [u32],
    ref_seg_offsets: &'a [u32],
    pub(super) segments: &'a [RawRefSeqSegment],
    pub(super) acc_index: &'a [RawRefAccessionEntry],
}

impl<'a> RefSeqSubArenaView<'a> {
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            present: false,
            ref_chain_ids: &[],
            ref_seg_offsets: &[],
            segments: &[],
            acc_index: &[],
        }
    }

    fn slice_sub_arena(
        sub_bytes: &'a [u8],
        expected_num_chains: usize,
    ) -> Option<(
        Self,
        &'a RawRefSeqSegmentSubArenaHeader,
        RefSeqSubArenaLayout,
    )> {
        let hdr_size = core::mem::size_of::<RawRefSeqSegmentSubArenaHeader>();
        let hdr: &RawRefSeqSegmentSubArenaHeader =
            bytemuck::try_from_bytes(sub_bytes.get(..hdr_size)?).ok()?;
        if hdr.magic != PV3D_REF_SEG_MAGIC || hdr.flags != 0 || hdr.reserved != [0; 7] {
            return None;
        }
        let num_chains = hdr.num_chains as usize;
        let num_ref_chains = hdr.num_ref_chains as usize;
        let total_segments = hdr.total_segments as usize;
        let num_acc_entries = hdr.num_acc_entries as usize;
        if num_chains != expected_num_chains
            || num_ref_chains == 0
            || num_ref_chains > num_chains
            || total_segments < num_ref_chains
            || num_acc_entries < num_ref_chains
            || num_acc_entries > total_segments
        {
            return None;
        }
        let layout =
            expected_ref_seq_sub_arena_layout(num_ref_chains, total_segments, num_acc_entries)?;
        let padded_len = usize::try_from(hdr.padded_byte_len).ok()?;
        if padded_len != layout.padded_byte_len
            || !padded_len.is_multiple_of(64)
            || sub_bytes.len() != padded_len
        {
            return None;
        }
        let ref_chain_ids: &[u32] =
            bytemuck::try_cast_slice(sub_bytes.get(layout.chain_ids_start..layout.chain_ids_end)?)
                .ok()?;
        let ref_seg_offsets: &[u32] =
            bytemuck::try_cast_slice(sub_bytes.get(layout.offsets_start..layout.offsets_end)?)
                .ok()?;
        let segments: &[RawRefSeqSegment] =
            bytemuck::try_cast_slice(sub_bytes.get(layout.segments_start..layout.segments_end)?)
                .ok()?;
        let acc_index: &[RawRefAccessionEntry] =
            bytemuck::try_cast_slice(sub_bytes.get(layout.acc_index_start..layout.acc_index_end)?)
                .ok()?;
        Some((
            Self {
                present: true,
                ref_chain_ids,
                ref_seg_offsets,
                segments,
                acc_index,
            },
            hdr,
            layout,
        ))
    }

    /// Zero-copy $O(1)$ constructor over a pre-validated `PV3DREF1` sub-arena (`INV-P3D-VALIDATED-VIEW-O1`).
    #[inline]
    #[must_use]
    pub fn from_validated_sub_slice(
        sub_bytes: &'a [u8],
        expected_num_chains: usize,
    ) -> Option<Self> {
        let (view, _, _) = Self::slice_sub_arena(sub_bytes, expected_num_chains)?;
        if view
            .ref_chain_ids
            .last()
            .is_some_and(|&max_id| (max_id as usize) >= expected_num_chains)
        {
            return None;
        }
        Some(view)
    }

    /// Full fail-closed validator invoked at vault open time (`INV-PV3DREF1-LAYOUT-1`).
    #[must_use]
    pub fn from_sub_slice(sub_bytes: &'a [u8], expected_num_chains: usize) -> Option<Self> {
        let (view, hdr, layout) = Self::slice_sub_arena(sub_bytes, expected_num_chains)?;
        if !Self::has_zero_padding(sub_bytes, layout)
            || !Self::has_valid_csr_and_acc_index(&view, hdr, expected_num_chains)
        {
            return None;
        }
        Some(view)
    }

    fn has_zero_padding(sub_bytes: &[u8], layout: RefSeqSubArenaLayout) -> bool {
        sub_bytes[layout.chain_ids_end..layout.offsets_start]
            .iter()
            .all(|&b| b == 0)
            && sub_bytes[layout.offsets_end..layout.segments_start]
                .iter()
                .all(|&b| b == 0)
            && sub_bytes[layout.segments_end..layout.acc_index_start]
                .iter()
                .all(|&b| b == 0)
            && sub_bytes[layout.acc_index_end..layout.padded_byte_len]
                .iter()
                .all(|&b| b == 0)
    }

    fn has_valid_csr_and_acc_index(
        view: &Self,
        hdr: &RawRefSeqSegmentSubArenaHeader,
        expected_num_chains: usize,
    ) -> bool {
        if !view.ref_chain_ids.windows(2).all(|w| w[0] < w[1])
            || view
                .ref_chain_ids
                .last()
                .is_some_and(|&max_id| (max_id as usize) >= expected_num_chains)
            || view.ref_seg_offsets.first().copied() != Some(0)
            || view.ref_seg_offsets.last().copied() != Some(hdr.total_segments)
        {
            return false;
        }
        let max_segs = u32::try_from(MAX_REF_SEGMENTS_PER_CHAIN).unwrap_or(u32::MAX);
        if view
            .ref_seg_offsets
            .windows(2)
            .any(|w| w[1] <= w[0] || w[1].saturating_sub(w[0]) > max_segs)
        {
            return false;
        }
        for entry in view.acc_index {
            if entry.reserved != 0
                || (entry.chain_id as usize) >= expected_num_chains
                || !RawRefSeqSegment::is_valid_ref_accession_bytes(&entry.ref_accession)
            {
                return false;
            }
        }
        if !view
            .acc_index
            .windows(2)
            .all(|w| (w[0].ref_accession, w[0].chain_id) < (w[1].ref_accession, w[1].chain_id))
        {
            return false;
        }
        Self::verify_segments_and_acc_bijection(view)
    }

    fn verify_segments_and_acc_bijection(view: &Self) -> bool {
        let mut expected_acc_count = 0usize;
        for (k, &cid) in view.ref_chain_ids.iter().enumerate() {
            let s = view.ref_seg_offsets[k] as usize;
            let e = view.ref_seg_offsets[k + 1] as usize;
            let Some(chain_segs) = view.segments.get(s..e) else {
                return false;
            };
            let mut prev_end = 0u16;
            let mut primary_acc: Option<[u8; 16]> = None;
            let mut unique_accs = [[0u8; 16]; MAX_REF_SEGMENTS_PER_CHAIN];
            let mut unique_len = 0usize;
            for seg in chain_segs {
                if !seg.is_valid_fields() || seg.chain_atom_start < prev_end {
                    return false;
                }
                prev_end = seg.chain_atom_end;
                if seg.is_primary_accession() {
                    match primary_acc {
                        None => primary_acc = Some(seg.ref_accession),
                        Some(prev) if prev != seg.ref_accession => return false,
                        Some(_) => {}
                    }
                }
                if !unique_accs[..unique_len].contains(&seg.ref_accession) {
                    if unique_len >= MAX_REF_SEGMENTS_PER_CHAIN {
                        return false;
                    }
                    unique_accs[unique_len] = seg.ref_accession;
                    unique_len += 1;
                }
            }
            let Some(primary) = primary_acc else {
                return false;
            };
            if !chain_segs
                .iter()
                .all(|seg| seg.is_primary_accession() == (seg.ref_accession == primary))
            {
                return false;
            }
            for acc in &unique_accs[..unique_len] {
                let needle = RawRefAccessionEntry {
                    ref_accession: *acc,
                    chain_id: cid,
                    reserved: 0,
                };
                if view.acc_index.binary_search(&needle).is_err() {
                    return false;
                }
            }
            expected_acc_count = expected_acc_count.saturating_add(unique_len);
        }
        expected_acc_count == view.acc_index.len()
    }

    #[inline]
    #[must_use]
    pub const fn is_present(&self) -> bool {
        self.present
    }

    #[inline]
    #[must_use]
    pub const fn ref_chain_ids(&self) -> &'a [u32] {
        self.ref_chain_ids
    }

    #[inline]
    #[must_use]
    pub const fn acc_index(&self) -> &'a [RawRefAccessionEntry] {
        self.acc_index
    }

    /// Looks up the zero-copy [`RawRefSeqSegment`] slice for `chain_idx` in $O(\log K)$ time
    /// (`&[]` for non-chimeric chains).
    #[inline]
    #[must_use]
    pub fn chain_ref_segments(&self, chain_idx: usize) -> &'a [RawRefSeqSegment] {
        if !self.present {
            return &[];
        }
        let Ok(chain_u32) = u32::try_from(chain_idx) else {
            return &[];
        };
        let Ok(pos) = self.ref_chain_ids.binary_search(&chain_u32) else {
            return &[];
        };
        let start = self.ref_seg_offsets[pos] as usize;
        let end = self.ref_seg_offsets[pos + 1] as usize;
        self.segments.get(start..end).unwrap_or(&[])
    }

    /// Returns a zero-allocation iterator of sorted `P3dChainId` (`u32`) ordinals referencing `acc`
    /// inside `PV3DREF1` via $O(\log M)$ binary search (`INV-INGEST-OVER-STARTUP`).
    #[inline]
    pub fn chain_ids_for_ref_accession(&self, acc: &str) -> impl Iterator<Item = u32> + 'a {
        let slice = if self.present {
            if let Some(key) = RawRefSeqSegment::encode_ref_accession(acc) {
                let start = self.acc_index.partition_point(|e| e.ref_accession < key);
                let tail = &self.acc_index[start..];
                let len = tail.partition_point(|e| e.ref_accession == key);
                &tail[..len]
            } else {
                &[]
            }
        } else {
            &[]
        };
        slice.iter().map(|e| e.chain_id)
    }

    /// Returns `true` iff `acc` appears in `PV3DREF1`'s sorted reverse accession index in $O(\log M)$.
    #[inline]
    #[must_use]
    pub fn contains_ref_accession(&self, acc: &str) -> bool {
        if !self.present {
            return false;
        }
        let Some(key) = RawRefSeqSegment::encode_ref_accession(acc) else {
            return false;
        };
        let idx = self.acc_index.partition_point(|e| e.ref_accession < key);
        self.acc_index
            .get(idx)
            .is_some_and(|e| e.ref_accession == key)
    }
}
