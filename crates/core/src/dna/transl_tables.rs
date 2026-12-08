//! NCBI Genetic Codes (`transl_table 1` Standard & `transl_table 11` Bacterial/Archaeal)
//! and 2-bit DNA Base Encoding Lookup Tables (`pvault_core::dna::transl_tables`).
//!
//! All lookup tables reside in `.rodata` with zero heap allocation (`INV-DNA-CODON-OPT-1`).

use crate::biophysics::{EffectiveExpressionHost, ExpressionHost};
use crate::types::Residue;
use serde::{Deserialize, Serialize};

/// Canonical 2-bit base encoding LUT (`256 B` `.rodata`):
/// `T/t/U/u -> 0`, `C/c -> 1`, `A/a -> 2`, `G/g -> 3`, all other bytes -> `0xFF`.
///
/// Using NCBI TCAG ordering makes complementation a single XOR (`base ^ 2`):
/// `T(0) <-> A(2)` and `C(1) <-> G(3)`.
pub(super) const BASE_ENC_LUT: [u8; 256] = {
    let mut lut = [0xFFu8; 256];
    lut[b'T' as usize] = 0;
    lut[b't' as usize] = 0;
    lut[b'U' as usize] = 0;
    lut[b'u' as usize] = 0;
    lut[b'C' as usize] = 1;
    lut[b'c' as usize] = 1;
    lut[b'A' as usize] = 2;
    lut[b'a' as usize] = 2;
    lut[b'G' as usize] = 3;
    lut[b'g' as usize] = 3;
    lut
};

/// Uppercase ASCII DNA base for each 2-bit code (`0=T, 1=C, 2=A, 3=G`).
pub(super) const BASE_DEC_LUT: [u8; 4] = *b"TCAG";

/// Stop-codon sentinel stored in [`TRANSL_TABLE_1`] / [`TRANSL_TABLE_11`].
pub(super) const CODON_STOP_BYTE: u8 = b'*';

/// 6-bit TCAG codon index for `ATG` (`A=2, T=0, G=3` -> `35`).
pub(super) const CODON_IDX_ATG: u8 = (2 << 4) | 3;
/// 6-bit TCAG codon index for `GTG` (`G=3, T=0, G=3` -> `51`).
pub(super) const CODON_IDX_GTG: u8 = (3 << 4) | 3;
/// 6-bit TCAG codon index for `TTG` (`T=0, T=0, G=3` -> `3`).
pub(super) const CODON_IDX_TTG: u8 = 3;
/// 6-bit TCAG codon index for `TGG` (Trp, single-codon AA).
pub(super) const CODON_IDX_TGG: u8 = (3 << 2) | 3;
/// 6-bit TCAG codon index for `TAA` (ochre stop).
pub(super) const CODON_IDX_TAA: u8 = (2 << 2) | 2;
/// 6-bit TCAG codon index for `TGA` (opal stop).
pub(super) const CODON_IDX_TGA: u8 = (3 << 2) | 2;

/// NCBI `transl_table 1` (Standard Genetic Code, `64 B` `.rodata`) indexed by
/// `(b0 << 4) | (b1 << 2) | b2` in TCAG order (`TTT = 0 .. GGG = 63`).
pub(super) const TRANSL_TABLE_1: [u8; 64] =
    *b"FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG";

/// NCBI `transl_table 11` (Bacterial, Archaeal & Plant Plastid Code, `64 B` `.rodata`).
///
/// Elongation translation matches `transl_table 1`; initiation additionally accepts `GTG` and
/// `TTG` as `Met1` via [`DnaTranslTable::is_start_codon`].
pub(super) const TRANSL_TABLE_11: [u8; 64] = TRANSL_TABLE_1;

/// Closed 1-byte NCBI translation table selector (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DnaTranslTable {
    /// NCBI `transl_table 1` (Standard eukaryotic nuclear genetic code; `ATG` initiator only).
    #[default]
    Standard1 = 1,
    /// NCBI `transl_table 11` (Bacterial/Archaeal code; `ATG`, `GTG`, `TTG` initiators -> `Met1`).
    Bacterial11 = 11,
}

const _: () = assert!(core::mem::size_of::<DnaTranslTable>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DnaTranslTable>>() == 1);

impl DnaTranslTable {
    /// Numeric NCBI table identifier (`1` or `11`).
    #[inline]
    #[must_use]
    pub const fn ncbi_id(self) -> u8 {
        self as u8
    }

    /// Canonical lowercase wire token (`"standard1"` or `"bacterial11"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard1 => "standard1",
            Self::Bacterial11 => "bacterial11",
        }
    }

    /// Deterministically selects `Bacterial11` strictly when the caller explicitly requested
    /// `ExpressionHost::EColi`, and `Standard1` (`ATG`-only) for `Auto`, `Mammalian`, `Insect`,
    /// and `Yeast` so eukaryotic cDNAs under `host: "auto"` are never silently initiated at
    /// upstream `GTG`/`TTG` codons (`INV-W8-5`).
    #[inline]
    #[must_use]
    pub const fn from_requested_host(host: ExpressionHost) -> Self {
        match host {
            ExpressionHost::EColi => Self::Bacterial11,
            ExpressionHost::Auto
            | ExpressionHost::Mammalian
            | ExpressionHost::Insect
            | ExpressionHost::Yeast => Self::Standard1,
        }
    }

    /// Deterministically selects `Bacterial11` for *E. coli* and `Standard1` for all
    /// eukaryotic or unspecified hosts.
    #[inline]
    #[must_use]
    pub const fn from_effective_host(host: EffectiveExpressionHost) -> Self {
        match host {
            EffectiveExpressionHost::EColi => Self::Bacterial11,
            EffectiveExpressionHost::Mammalian
            | EffectiveExpressionHost::Insect
            | EffectiveExpressionHost::Yeast
            | EffectiveExpressionHost::Unspecified => Self::Standard1,
        }
    }

    /// Parses a wire token (`"1"`, `"standard1"`, `"standard"`, `"11"`, `"bacterial11"`, `"bacterial"`).
    #[must_use]
    pub fn from_str_token(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "standard" | "standard1" | "standard_1" => Some(Self::Standard1),
            "11" | "bacterial" | "bacterial11" | "bacterial_11" => Some(Self::Bacterial11),
            _ => None,
        }
    }

    /// Returns the 64-byte elongation lookup table for this translation code.
    #[inline]
    #[must_use]
    pub const fn table(self) -> &'static [u8; 64] {
        match self {
            Self::Standard1 => &TRANSL_TABLE_1,
            Self::Bacterial11 => &TRANSL_TABLE_11,
        }
    }

    /// Returns `true` iff 6-bit `codon_idx` (`0..64`) is an accepted ORF start codon under `self`.
    #[inline]
    #[must_use]
    pub const fn is_start_codon(self, codon_idx: u8) -> bool {
        match self {
            Self::Standard1 => codon_idx == CODON_IDX_ATG,
            Self::Bacterial11 => {
                codon_idx == CODON_IDX_ATG
                    || codon_idx == CODON_IDX_GTG
                    || codon_idx == CODON_IDX_TTG
            }
        }
    }

    /// Returns `true` iff raw ASCII DNA/RNA `triplet` encodes an accepted ORF start codon under `self`.
    #[inline]
    #[must_use]
    pub const fn is_start_triplet(self, triplet: [u8; 3]) -> bool {
        match encode_codon(triplet[0], triplet[1], triplet[2]) {
            Some(c) => self.is_start_codon(c),
            None => false,
        }
    }

    /// Returns `true` iff `codon_idx` is a bacterial alternative initiator (`GTG` or `TTG`)
    /// under `Bacterial11`.
    #[inline]
    #[must_use]
    pub const fn is_alt_start_codon(self, codon_idx: u8) -> bool {
        matches!(self, Self::Bacterial11)
            && (codon_idx == CODON_IDX_GTG || codon_idx == CODON_IDX_TTG)
    }

    /// Translates a 6-bit codon index (`0..64`) to its uppercase ASCII residue byte (or `b'*'`
    /// for stop). When `is_initiator` is `true` and `self.is_start_codon(codon_idx)` holds,
    /// translates to `b'M'` (`Met1`).
    #[inline]
    #[must_use]
    pub const fn translate_idx(self, codon_idx: u8, is_initiator: bool) -> u8 {
        if codon_idx >= 64 {
            return b'X';
        }
        if is_initiator && self.is_start_codon(codon_idx) {
            return b'M';
        }
        self.table()[codon_idx as usize]
    }
}

/// Closed 1-byte DNA input translation policy (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DnaInputMode {
    /// Never auto-translate nucleotide inputs (default across CLI, MCP, REST, and Python SDK).
    #[default]
    Off = 0,
    /// Auto-detect nucleotide coding sequences (`INV-W1A-NT-INFO-1`) and translate the longest
    /// start-initiated ORF across all 6 reading frames (default in Web Workbench UI).
    LongestOrf = 1,
    /// Explicitly translate IUPAC nucleotide inputs in reading frame `+1` (`bp 1..=3*floor(L/3)`),
    /// bypassing `evaluate_nucleotide_like_sequence` for short (`< 15 bp`) or low-entropy CDSs.
    Frame1 = 2,
}

const _: () = assert!(core::mem::size_of::<DnaInputMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DnaInputMode>>() == 1);

impl DnaInputMode {
    /// Canonical lowercase `snake_case` wire token (`"off"`, `"longest_orf"`, `"frame1"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::LongestOrf => "longest_orf",
            Self::Frame1 => "frame1",
        }
    }

    /// Strict fail-closed parser mapping `None`/blank to [`Self::Off`] and rejecting unknown tokens.
    ///
    /// # Errors
    /// Returns an actionable error enumerating all 3 valid tokens when `raw` is non-empty and
    /// does not match a canonical wire token.
    pub fn parse_strict(raw: Option<&str>) -> Result<Self, String> {
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::Off);
        };
        if trimmed.eq_ignore_ascii_case("off") {
            Ok(Self::Off)
        } else if trimmed.eq_ignore_ascii_case("longest_orf") {
            Ok(Self::LongestOrf)
        } else if trimmed.eq_ignore_ascii_case("frame1") || trimmed.eq_ignore_ascii_case("frame_1")
        {
            Ok(Self::Frame1)
        } else {
            Err(format!(
                "Invalid dna_input_mode '{trimmed}'; expected 'off', 'longest_orf', or 'frame1'"
            ))
        }
    }
}

/// Encodes a single ASCII DNA/RNA base (`A/C/G/T/U`, case-insensitive) into 2-bit TCAG code
/// (`0..=3`), returning `None` for ambiguous or non-nucleotide bytes.
#[inline]
#[must_use]
pub(super) const fn encode_base(b: u8) -> Option<u8> {
    let code = BASE_ENC_LUT[b as usize];
    if code < 4 { Some(code) } else { None }
}

/// Returns the Watson–Crick complement of a 2-bit TCAG base (`T<->A`, `C<->G`).
#[inline]
#[must_use]
pub(super) const fn complement_base_code(code: u8) -> u8 {
    code ^ 2
}

/// Returns the uppercase ASCII Watson–Crick complement of a DNA/RNA base (mapping unknown/IUPAC
/// ambiguous bases to `b'N'` or preserving complement for standard IUPAC degenerate bases).
#[inline]
#[must_use]
pub(super) const fn complement_ascii_base(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => b'T',
        b'T' | b'U' => b'A',
        b'C' => b'G',
        b'G' => b'C',
        b'R' => b'Y',
        b'Y' => b'R',
        b'S' => b'S',
        b'W' => b'W',
        b'K' => b'M',
        b'M' => b'K',
        b'B' => b'V',
        b'V' => b'B',
        b'D' => b'H',
        b'H' => b'D',
        _ => b'N',
    }
}

/// Encodes 3 ASCII bases into a 6-bit TCAG codon index (`0..64`), returning `None` if any base
/// is ambiguous or invalid.
#[inline]
#[must_use]
pub(super) const fn encode_codon(b0: u8, b1: u8, b2: u8) -> Option<u8> {
    let c0 = BASE_ENC_LUT[b0 as usize];
    let c1 = BASE_ENC_LUT[b1 as usize];
    let c2 = BASE_ENC_LUT[b2 as usize];
    if (c0 | c1 | c2) < 4 {
        Some((c0 << 4) | (c1 << 2) | c2)
    } else {
        None
    }
}

/// Decodes a 6-bit TCAG codon index (`0..64`) into its 3 uppercase ASCII DNA bases.
#[inline]
#[must_use]
pub(super) const fn decode_codon(codon_idx: u8) -> [u8; 3] {
    let idx = (codon_idx & 63) as usize;
    [
        BASE_DEC_LUT[(idx >> 4) & 3],
        BASE_DEC_LUT[(idx >> 2) & 3],
        BASE_DEC_LUT[idx & 3],
    ]
}

/// Decodes a 6-bit TCAG codon index into a `&'static str` slice from a contiguous `192 B` `.rodata`
/// table (zero heap allocation).
pub(super) const CODON_STR_TABLE: [u8; 192] = {
    let mut buf = [0u8; 192];
    let mut i = 0usize;
    while i < 64 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Loop invariant i < 64 guarantees i fits in u8"
        )]
        let [a, b, c] = decode_codon(i as u8);
        buf[i * 3] = a;
        buf[i * 3 + 1] = b;
        buf[i * 3 + 2] = c;
        i += 1;
    }
    buf
};

/// Returns the 3-character uppercase codon `&'static str` for `codon_idx` (`0..64`).
#[inline]
#[must_use]
pub fn codon_str(codon_idx: u8) -> &'static str {
    let start = usize::from(codon_idx & 63) * 3;
    // All bytes in `CODON_STR_TABLE` are strictly ASCII `'A'|'C'|'G'|'T'`.
    core::str::from_utf8(&CODON_STR_TABLE[start..start + 3]).unwrap_or("NNN")
}

/// Returns `true` iff `codon_idx` is a stop codon (`TAA`, `TAG`, `TGA`).
#[inline]
#[must_use]
pub(super) const fn is_stop_codon(codon_idx: u8) -> bool {
    codon_idx < 64 && TRANSL_TABLE_1[codon_idx as usize] == CODON_STOP_BYTE
}

/// Returns `true` iff `b` is a valid IUPAC nucleotide letter (`A,C,G,T,U,N,R,Y,S,W,K,M,B,D,H,V`,
/// case-insensitive).
#[inline]
#[must_use]
pub const fn is_iupac_nucleotide_byte(b: u8) -> bool {
    matches!(
        b.to_ascii_uppercase(),
        b'A' | b'C'
            | b'G'
            | b'T'
            | b'U'
            | b'N'
            | b'R'
            | b'Y'
            | b'S'
            | b'W'
            | b'K'
            | b'M'
            | b'B'
            | b'D'
            | b'H'
            | b'V'
    )
}

/// Translates a codon slice of 3 ASCII bases into a [`Residue`] (`None` for stop codons,
/// `Some(Residue::X)` for codons containing ambiguous bases).
#[inline]
#[must_use]
pub fn translate_triplet(
    table: DnaTranslTable,
    triplet: [u8; 3],
    is_initiator: bool,
) -> Option<Residue> {
    let Some(idx) = encode_codon(triplet[0], triplet[1], triplet[2]) else {
        return Some(Residue::X);
    };
    let aa = table.translate_idx(idx, is_initiator);
    if aa == CODON_STOP_BYTE {
        None
    } else {
        Residue::from_ascii(aa).or(Some(Residue::X))
    }
}

/// Flat stack-indexed synonymous codon table (`120 B` `.rodata`) indexed by canonical
/// [`Residue::as_u8`] (`0..20`: `A=0..V=19` in alphabetical Residue order).
pub(super) const AA_SYNONYMOUS_CODONS: [[u8; 6]; 20] = {
    let mut out = [[0xFFu8; 6]; 20];
    let mut counts = [0usize; 20];
    let mut c = 0usize;
    while c < 64 {
        let aa_byte = TRANSL_TABLE_1[c];
        if aa_byte != CODON_STOP_BYTE {
            let aa_idx = canonical_aa_index_const(aa_byte);
            if aa_idx < 20 {
                let slot = counts[aa_idx];
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "Loop invariant c < 64 guarantees c fits in u8"
                )]
                let c_u8 = c as u8;
                out[aa_idx][slot] = c_u8;
                counts[aa_idx] = slot + 1;
            }
        }
        c += 1;
    }
    out
};

/// Number of synonymous codons (`1..=6`) per canonical amino acid (`0..20`, `20 B` `.rodata`).
pub(super) const AA_SYNONYM_COUNT: [u8; 20] = {
    let mut counts = [0u8; 20];
    let mut c = 0usize;
    while c < 64 {
        let aa_byte = TRANSL_TABLE_1[c];
        if aa_byte != CODON_STOP_BYTE {
            let aa_idx = canonical_aa_index_const(aa_byte);
            if aa_idx < 20 {
                counts[aa_idx] += 1;
            }
        }
        c += 1;
    }
    counts
};

/// Maps canonical uppercase ASCII amino-acid byte to `0..20` (`Residue::as_u8()`), or `255`.
#[inline]
#[must_use]
pub(super) const fn canonical_aa_index_const(aa: u8) -> usize {
    match Residue::from_ascii(aa) {
        Some(r) if r.is_canonical() => r.as_usize(),
        _ => 255,
    }
}

/// Returns the slice of synonymous 6-bit TCAG codon indices for a canonical amino acid (`0..20`).
#[inline]
#[must_use]
pub(super) fn synonymous_codons_for_residue(res: Residue) -> &'static [u8] {
    let idx = res.as_usize();
    if idx < 20 {
        let n = usize::from(AA_SYNONYM_COUNT[idx]);
        &AA_SYNONYMOUS_CODONS[idx][..n]
    } else {
        &[]
    }
}

/// Returns the number of G or C bases (`0..=3`) in a 6-bit TCAG codon index.
#[inline]
#[must_use]
pub(super) const fn codon_gc_count(codon_idx: u8) -> u8 {
    let b0 = (codon_idx >> 4) & 3;
    let b1 = (codon_idx >> 2) & 3;
    let b2 = codon_idx & 3;
    // C = 1, G = 3 -> LSB == 1 iff G or C!
    (b0 & 1) + (b1 & 1) + (b2 & 1)
}

// Compile-time verification that `canonical_aa_index_const` matches `Residue` discriminants 1-to-1
// and all 61 sense codons partition cleanly across the 20 canonical amino acids.
const _: () = {
    assert!(canonical_aa_index_const(b'A') == Residue::A.as_u8() as usize);
    assert!(canonical_aa_index_const(b'R') == Residue::R.as_u8() as usize);
    assert!(canonical_aa_index_const(b'V') == Residue::V.as_u8() as usize);
    let mut sum = 0usize;
    let mut i = 0usize;
    while i < 20 {
        assert!(AA_SYNONYM_COUNT[i] >= 1 && AA_SYNONYM_COUNT[i] <= 6);
        sum += AA_SYNONYM_COUNT[i] as usize;
        i += 1;
    }
    assert!(sum == 61);
};
