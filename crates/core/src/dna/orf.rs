//! 6-Frame Open Reading Frame (ORF) Detection & Frame-1 Coding DNA Translation
//! (`pvault_core::dna::orf`).
//!
//! Implements deterministic NCBI `transl_table 1` & `11` translation with canonical 6-frame
//! `LongestOrf` tie-breaking (`INV-DNA-PRE-RESIDUE-STAGE-3`, `INV-DNA-SCI-FIDELITY-4`).

use super::transl_tables::{
    DnaTranslTable, complement_ascii_base, encode_codon, is_iupac_nucleotide_byte, is_stop_codon,
    translate_triplet,
};
use crate::types::Residue;
use serde::{Deserialize, Serialize};

/// 1-based inclusive nucleotide coordinate span (`start_bp1 <= end_bp1`) in the input DNA sequence.
/// Uses `u32` so full constructs (`<= 49,155 bp`) and plasmid vectors never truncate at `u16::MAX`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DnaBpSpan1 {
    pub start_bp1: u32,
    pub end_bp1: u32,
}

/// Structured ORF / frame translation provenance emitted when a coding DNA/RNA input is translated
/// into protein amino acids (`INV-DNA-PRE-RESIDUE-STAGE-3`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DnaTranslationMetadataDto {
    /// Reading frame (`+1`, `+2`, `+3` forward strand; `-1`, `-2`, `-3` reverse complement).
    pub frame: i8,
    /// NCBI genetic code applied during translation (`standard1` or `bacterial11`).
    pub transl_table: DnaTranslTable,
    /// 1-based inclusive forward-strand nucleotide span of the translated CDS (excluding terminal stop).
    pub cds_bp_span: DnaBpSpan1,
    /// Exact 5'->3' uppercase coding-strand DNA (`3 * aa_len` bp, `U -> T`, excluding terminal stop).
    /// `None` strictly when spilled to `pvault://audit/@a_xxxx/dna` on compact MCP responses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_cds_dna: Option<String>,
    /// `true` iff `Bacterial11` initiated this ORF using alternative start codon `GTG` or `TTG` -> `Met1`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub alt_start_used: bool,
    /// Number of internal in-frame stop codons encountered (possible in `Frame1` mode).
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub internal_stop_count: u16,
    /// Trailing partial bases (`0`, `1`, or `2`) left over in `Frame1` mode (`len % 3`).
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub trailing_partial_bases: u8,
}

/// Translated polypeptide alongside its [`DnaTranslationMetadataDto`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranslatedDnaOrf {
    pub residues: Vec<Residue>,
    pub metadata: DnaTranslationMetadataDto,
    /// 1-based residue positions immediately following stripped internal stop codons (for `Frame1`
    /// `INTERNAL_STOP_CODON` reporting).
    pub internal_stop_positions1: Vec<u16>,
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &T signature"
)]
const fn is_false(v: &bool) -> bool {
    !*v
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &T signature"
)]
const fn is_zero_u16(v: &u16) -> bool {
    *v == 0
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &T signature"
)]
const fn is_zero_u8(v: &u8) -> bool {
    *v == 0
}

/// Cleans raw nucleotide input (stripping whitespace, ASCII digits, and `-`/`.` gaps, normalizing
/// `U/u -> T` and uppercasing) up to `max_bases` bases.
///
/// Returns `(cleaned_dna_bytes, had_non_iupac_letters, saw_canonical_acgtu)` so callers can gate
/// `Frame1` vs protein inputs pre-residue without misclassifying RNA `U` or degenerate `B`.
#[must_use]
pub fn clean_nucleotide_bases(raw: &str, max_bases: usize) -> (Vec<u8>, bool, bool) {
    let mut out = Vec::with_capacity(raw.len().min(max_bases));
    let mut had_non_iupac = false;
    let mut saw_canonical = false;
    for b in raw.bytes() {
        if b.is_ascii_whitespace() || b.is_ascii_digit() || b == b'-' || b == b'.' {
            continue;
        }
        let up = b.to_ascii_uppercase();
        if is_iupac_nucleotide_byte(up) {
            if matches!(up, b'A' | b'C' | b'G' | b'T' | b'U') {
                saw_canonical = true;
            }
            if out.len() < max_bases {
                out.push(if up == b'U' { b'T' } else { up });
            }
        } else {
            had_non_iupac = true;
        }
    }
    (out, had_non_iupac, saw_canonical)
}

/// Normalizes a translated coding-strand byte slice to uppercase DNA (`U/u -> T`) so
/// `DnaTranslationMetadataDto::original_cds_dna` holds unconditionally for direct callers
/// (`INV-DNA-CASE-RNA-NORM-4`).
fn normalize_cds_slice_to_string(slice: &[u8]) -> Option<String> {
    let bytes: Vec<u8> = slice
        .iter()
        .map(|&b| {
            let up = b.to_ascii_uppercase();
            if up == b'U' { b'T' } else { up }
        })
        .collect();
    String::from_utf8(bytes).ok()
}

/// Computes the uppercase reverse complement of a cleaned DNA byte slice.
#[must_use]
pub fn reverse_complement_bytes(dna: &[u8]) -> Vec<u8> {
    dna.iter()
        .rev()
        .map(|&b| complement_ascii_base(b))
        .collect()
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct OrfCandidate {
    aa_len: usize,
    has_terminal_stop: bool,
    is_canonical_atg: bool,
    frame_rank: u8, // 0 = +1, 1 = +2, 2 = +3, 3 = -1, 4 = -2, 5 = -3 (lower is better)
    start_offset0: usize,
    alt_start_used: bool,
}

impl OrfCandidate {
    /// Strict canonical total order (`INV-DNA-SCI-FIDELITY-4`):
    /// `aa_len` desc -> `has_terminal_stop` desc -> `is_canonical_atg` desc ->
    /// `frame_rank` asc (`+1 > +2 > +3 > -1 > -2 > -3`) -> `start_offset0` asc.
    #[inline]
    fn is_better_than(self, other: Self) -> bool {
        (
            self.aa_len,
            self.has_terminal_stop,
            self.is_canonical_atg,
            core::cmp::Reverse(self.frame_rank),
            core::cmp::Reverse(self.start_offset0),
        ) > (
            other.aa_len,
            other.has_terminal_stop,
            other.is_canonical_atg,
            core::cmp::Reverse(other.frame_rank),
            core::cmp::Reverse(other.start_offset0),
        )
    }
}

fn scan_strand_orfs(
    strand: &[u8],
    table: DnaTranslTable,
    base_frame_rank: u8,
    best: &mut Option<OrfCandidate>,
) {
    let n = strand.len();
    for offset in 0..3usize {
        let mut pos = offset;
        while pos + 3 <= n {
            if let Some(c0) = encode_codon(strand[pos], strand[pos + 1], strand[pos + 2])
                && table.is_start_codon(c0)
            {
                let mut end = pos + 3;
                let mut has_stop = false;
                while end + 3 <= n {
                    if let Some(c) = encode_codon(strand[end], strand[end + 1], strand[end + 2])
                        && is_stop_codon(c)
                    {
                        has_stop = true;
                        break;
                    }
                    end += 3;
                }
                let aa_len = (end - pos) / 3;
                if aa_len >= 1 {
                    let cand = OrfCandidate {
                        aa_len,
                        has_terminal_stop: has_stop,
                        is_canonical_atg: !table.is_alt_start_codon(c0),
                        frame_rank: base_frame_rank + u8::try_from(offset).unwrap_or(0),
                        start_offset0: pos,
                        alt_start_used: table.is_alt_start_codon(c0),
                    };
                    if best.is_none_or(|prev| cand.is_better_than(prev)) {
                        *best = Some(cand);
                    }
                }
                // Advance past the stop (if found) or end of frame because any nested start
                // inside this same stop-bounded span is strictly shorter.
                pos = if has_stop { end + 3 } else { n };
                continue;
            }
            pos += 3;
        }
    }
}

/// Finds and translates the longest start-initiated ORF across all 6 reading frames
/// (`+1, +2, +3, -1, -2, -3`) on cleaned uppercase DNA bytes (`U` normalized to `T`).
///
/// Accepts both stop-terminated ORFs and 3'-run-off CDS amplicons without a terminal stop codon.
/// Returns `None` if no start-initiated ORF (`>= 1` codon) exists across any of the 6 frames.
#[must_use]
pub fn translate_longest_orf(dna: &[u8], table: DnaTranslTable) -> Option<TranslatedDnaOrf> {
    if dna.len() < 3 {
        return None;
    }
    let rev = reverse_complement_bytes(dna);
    let mut best: Option<OrfCandidate> = None;
    scan_strand_orfs(dna, table, 0, &mut best);
    scan_strand_orfs(&rev, table, 3, &mut best);

    let winner = best?;
    let is_rev = winner.frame_rank >= 3;
    let strand = if is_rev { &rev } else { dna };
    let cds_bp_len = winner.aa_len * 3;
    let cds_slice = &strand[winner.start_offset0..winner.start_offset0 + cds_bp_len];

    let mut residues = Vec::with_capacity(winner.aa_len);
    for i in 0..winner.aa_len {
        let triplet = [cds_slice[i * 3], cds_slice[i * 3 + 1], cds_slice[i * 3 + 2]];
        if let Some(res) = translate_triplet(table, triplet, i == 0) {
            residues.push(res);
        }
    }

    let frame = match winner.frame_rank {
        0 => 1,
        1 => 2,
        2 => 3,
        3 => -1,
        4 => -2,
        _ => -3,
    };
    let n = dna.len();
    let (start_bp1, end_bp1) = if is_rev {
        let fwd_end0 = n.saturating_sub(winner.start_offset0);
        let fwd_start0 = fwd_end0.saturating_sub(cds_bp_len);
        (
            u32::try_from(fwd_start0 + 1).unwrap_or(u32::MAX),
            u32::try_from(fwd_end0).unwrap_or(u32::MAX),
        )
    } else {
        (
            u32::try_from(winner.start_offset0 + 1).unwrap_or(u32::MAX),
            u32::try_from(winner.start_offset0 + cds_bp_len).unwrap_or(u32::MAX),
        )
    };
    let original_cds_dna = normalize_cds_slice_to_string(cds_slice);

    Some(TranslatedDnaOrf {
        residues,
        metadata: DnaTranslationMetadataDto {
            frame,
            transl_table: table,
            cds_bp_span: DnaBpSpan1 { start_bp1, end_bp1 },
            original_cds_dna,
            alt_start_used: winner.alt_start_used,
            internal_stop_count: 0,
            trailing_partial_bases: 0,
        },
        internal_stop_positions1: Vec::new(),
    })
}

/// Translates cleaned uppercase DNA bytes strictly in reading frame `+1` (`bp 1..=3*floor(L/3)`).
///
/// Strips a single terminal stop codon cleanly, counts and records any internal stop codons,
/// tracks `trailing_partial_bases = len % 3`, and maps initiating `GTG`/`TTG` -> `Met1` under
/// `Bacterial11`. Returns `None` if fewer than 3 bases or zero sense residues are produced.
#[must_use]
pub fn translate_frame1(dna: &[u8], table: DnaTranslTable) -> Option<TranslatedDnaOrf> {
    let n_codons = dna.len() / 3;
    if n_codons == 0 {
        return None;
    }
    let trailing_partial_bases = u8::try_from(dna.len() % 3).unwrap_or(0);
    // Strip trailing terminal stop codon(s) cleanly before scanning internal stops.
    let mut effective_codons = n_codons;
    while effective_codons > 0 {
        let base = (effective_codons - 1) * 3;
        if let Some(c) = encode_codon(dna[base], dna[base + 1], dna[base + 2])
            && is_stop_codon(c)
        {
            effective_codons -= 1;
        } else {
            break;
        }
    }
    if effective_codons == 0 {
        return None;
    }

    let first_codon = encode_codon(dna[0], dna[1], dna[2]);
    let alt_start_used = first_codon.is_some_and(|c| table.is_alt_start_codon(c));

    let mut residues = Vec::with_capacity(effective_codons);
    let mut cds_bytes = Vec::with_capacity(effective_codons * 3);
    let mut internal_stop_count = 0u16;
    let mut internal_stop_positions1 = Vec::new();

    for i in 0..effective_codons {
        let triplet = [dna[i * 3], dna[i * 3 + 1], dna[i * 3 + 2]];
        if let Some(res) = translate_triplet(table, triplet, i == 0) {
            residues.push(res);
            cds_bytes.extend_from_slice(&triplet);
        } else {
            internal_stop_count = internal_stop_count.saturating_add(1);
            let pos1 = u16::try_from(residues.len() + 1).unwrap_or(u16::MAX);
            internal_stop_positions1.push(pos1);
        }
    }
    if residues.is_empty() {
        return None;
    }

    let end_bp1 = u32::try_from(effective_codons * 3).unwrap_or(u32::MAX);
    let original_cds_dna = normalize_cds_slice_to_string(&cds_bytes);

    Some(TranslatedDnaOrf {
        residues,
        metadata: DnaTranslationMetadataDto {
            frame: 1,
            transl_table: table,
            cds_bp_span: DnaBpSpan1 {
                start_bp1: 1,
                end_bp1,
            },
            original_cds_dna,
            alt_start_used,
            internal_stop_count,
            trailing_partial_bases,
        },
        internal_stop_positions1,
    })
}
