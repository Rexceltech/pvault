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
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Closed 1-byte DNA reading frame (`+1..=+3` forward strand, `-1..=-3` reverse complement;
/// `size_of::<DnaReadingFrame>() == 1`, `size_of::<Option<DnaReadingFrame>>() == 1`).
///
/// Serializes identically as JSON integer `1, 2, 3, -1, -2, -3` on wire and emits a closed
/// JSON Schema integer `enum` (`INV-DNA-PRE-RESIDUE-STAGE-3`, `INV-W6-ADT-NICHE-5`).
#[repr(i8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DnaReadingFrame {
    Minus3 = -3,
    Minus2 = -2,
    Minus1 = -1,
    Plus1 = 1,
    Plus2 = 2,
    Plus3 = 3,
}

const _: () = {
    assert!(core::mem::size_of::<DnaReadingFrame>() == 1);
    assert!(core::mem::size_of::<Option<DnaReadingFrame>>() == 1);
};

impl DnaReadingFrame {
    /// Returns the canonical signed frame integer (`+1..=+3` or `-1..=-3`).
    #[inline]
    #[must_use]
    pub const fn as_i8(self) -> i8 {
        self as i8
    }

    /// Parses a signed frame integer (`+1..=+3` or `-1..=-3`), rejecting `0` or out-of-range values.
    #[inline]
    #[must_use]
    pub const fn from_i8(v: i8) -> Option<Self> {
        match v {
            1 => Some(Self::Plus1),
            2 => Some(Self::Plus2),
            3 => Some(Self::Plus3),
            -1 => Some(Self::Minus1),
            -2 => Some(Self::Minus2),
            -3 => Some(Self::Minus3),
            _ => None,
        }
    }

    /// Maps canonical 0..=5 `frame_rank` (`0..=2` forward, `3..=5` reverse) into [`Self`].
    #[inline]
    #[must_use]
    pub const fn from_frame_rank(frame_rank: u8) -> Self {
        match frame_rank {
            0 => Self::Plus1,
            1 => Self::Plus2,
            2 => Self::Plus3,
            3 => Self::Minus1,
            4 => Self::Minus2,
            _ => Self::Minus3,
        }
    }

    /// Returns `true` iff this frame lies on the reverse-complement strand (`-1`, `-2`, or `-3`).
    #[inline]
    #[must_use]
    pub const fn is_reverse(self) -> bool {
        (self as i8) < 0
    }
}

impl core::fmt::Display for DnaReadingFrame {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.as_i8())
    }
}

impl Serialize for DnaReadingFrame {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_i8(self.as_i8())
    }
}

impl<'de> Deserialize<'de> for DnaReadingFrame {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = i8::deserialize(deserializer)?;
        Self::from_i8(raw).ok_or_else(|| {
            serde::de::Error::custom(format!(
                "invalid DNA reading frame {raw}; expected one of -3, -2, -1, 1, 2, 3"
            ))
        })
    }
}

#[cfg(feature = "schema")]
impl schemars::JsonSchema for DnaReadingFrame {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("DnaReadingFrame")
    }

    fn json_schema(_generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "type": "integer",
            "enum": [-3, -2, -1, 1, 2, 3]
        })
    }
}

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
    pub frame: DnaReadingFrame,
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

/// Evidence that a negative-strand ORF won strictly because an uninterrupted forward reading frame
/// (such as a mammalian `GTG`/`TTG` CDS under `Standard1`) lacked a forward canonical `ATG` start
/// codon (`P0-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ForwardMissingAtgEvidence {
    /// Forward reading frame (`Plus1`, `Plus2`, or `Plus3`) carrying the uninterrupted non-ATG CDS.
    pub forward_frame: DnaReadingFrame,
    /// Uninterrupted stop-free sense codon count of that forward reading frame.
    pub forward_uninterrupted_aa_len: u16,
    /// First 3 uppercase ASCII bases of that forward reading frame (e.g., `*b"GTG"` or `*b"TTG"`).
    pub leading_codon: [u8; 3],
}

/// Structured provenance emitted by [`translate_longest_orf`] whenever a reverse-complement reading
/// frame (`Minus1`, `Minus2`, or `Minus3`) wins 6-frame ORF selection (`P0-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ReverseStrandOrfNote {
    /// Selected reverse-complement reading frame (`frame.is_reverse() == true`).
    pub selected_frame: DnaReadingFrame,
    /// Translated amino-acid length of the selected reverse-strand ORF.
    pub selected_aa_len: u16,
    /// Present iff a much longer uninterrupted forward reading frame lacked a forward start codon
    /// (escalating `REVERSE_STRAND_ORF_SELECTED` to `NO_FORWARD_START_CODON`).
    pub missing_forward_atg_cause: Option<ForwardMissingAtgEvidence>,
}

/// Cohesive output of [`clean_nucleotide_bases`] replacing boolean-blind tuples (`P0-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CleanedNucleotideInput {
    pub bases: Vec<u8>,
    pub had_non_iupac: bool,
    pub saw_canonical_acgtu: bool,
}

/// Structured metadata emitted by [`translate_longest_orf`] when an in-frame canonical `ATG`
/// coding sequence is truncated by a premature internal stop codon (`R8_04`).
///
/// Carried internally on [`TranslatedDnaOrf`] (non-wire) so `pvault-audit` can emit
/// `AuditDiagnosticCode::InternalStopCodon` without mutating the `DnaTranslationMetadataDto`
/// 4-surface JSON Schema (`INV-SCHEMA-IDL-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PrematureStopTruncation {
    /// 1-based forward-strand nucleotide coordinate of the first premature stop codon's first base.
    pub stop_bp1: u32,
    /// 1-based codon index of the first premature stop codon within the interrupted reading frame.
    pub stop_codon_pos1: u16,
    /// Number of premature internal stop codons encountered in the interrupted reading frame.
    pub stop_count: u16,
    /// `true` iff `longest_orf` shifted to a downstream start codon after the premature stop;
    /// `false` iff the truncated upstream ORF won despite an uninterrupted in-frame continuation.
    pub shifted_to_downstream_orf: bool,
}

/// Closed 1-byte prokaryotic alternative initiation codon skipped under `DnaTranslTable::Standard1`
/// (`INV-W11-DNA-5P-TRUNC-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProkaryoticAltStartCodon {
    Gtg = 1,
    Ttg = 2,
}

const _: () = assert!(core::mem::size_of::<ProkaryoticAltStartCodon>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ProkaryoticAltStartCodon>>() == 1);

impl ProkaryoticAltStartCodon {
    /// Canonical uppercase 3-base DNA triplet string (`"GTG"` or `"TTG"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gtg => "GTG",
            Self::Ttg => "TTG",
        }
    }
}

/// Non-wire `Copy` summary of an uninterrupted in-frame prokaryotic alternative start codon
/// (`GTG`/`TTG` at 1-based bp `1..=9`) skipped upstream of a downstream canonical `ATG` under
/// `DnaTranslTable::Standard1` (`INV-W11-DNA-5P-TRUNC-3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SkippedProkaryoticAltStart {
    /// 1-based nucleotide start position (`1..=9`) of the skipped `GTG`/`TTG` codon.
    pub bp1: u8,
    /// Skipped prokaryotic alternative start triplet (`GTG` or `TTG`).
    pub codon: ProkaryoticAltStartCodon,
}

const _: () = assert!(core::mem::size_of::<SkippedProkaryoticAltStart>() <= 2);

/// Exact integer summary of how much cleaned input DNA was retained by the winning translated ORF
/// (`A4`, `INV-W11-DNA-5P-TRUNC-3`, non-wire `Copy` helper on [`TranslatedDnaOrf`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DnaOrfCoverageSummary {
    /// Total cleaned nucleotide base-pairs submitted for this record.
    pub input_dna_bp: u32,
    /// Coding-sequence span length (`end_bp1 - start_bp1 + 1`, or `0` if empty).
    pub cds_bp_len: u32,
    /// Cleaned 5'-upstream base-pairs discarded prior to the winning start codon (`start_bp1 - 1`
    /// on forward frames; `input_dna_bp - end_bp1` on reverse-complement frames).
    pub upstream_5p_bp: u32,
    /// Floor-rounded percentage (`0..=100`) of `input_dna_bp` retained in the translated ORF.
    pub retained_pct: u8,
    /// Exact complement `100 - retained_pct` (`0..=100`).
    pub discarded_pct: u8,
}

impl DnaOrfCoverageSummary {
    /// Returns `true` iff significant 5'-upstream DNA was discarded before the chosen start codon
    /// (`input_dna_bp >= 90 && upstream_5p_bp >= 30 && upstream_5p_bp >= 10% * input_dna_bp`), OR
    /// overall `input_dna_bp >= 150` and the translated ORF discards `>= 25%` of cleaned input DNA
    /// (`cds_bp_len * 100 <= input_dna_bp * 75`, exact overflow-safe integer arithmetic,
    /// `INV-W11-DNA-5P-TRUNC-3`).
    #[inline]
    #[must_use]
    pub const fn is_partial_frameshift_or_flank_risk(self) -> bool {
        let upstream_5p_truncated = self.input_dna_bp >= 90
            && self.upstream_5p_bp >= 30
            && (self.upstream_5p_bp as u64).saturating_mul(100)
                >= (self.input_dna_bp as u64).saturating_mul(10);
        let overall_discarded_high = self.input_dna_bp >= 150
            && (self.cds_bp_len as u64).saturating_mul(100)
                <= (self.input_dna_bp as u64).saturating_mul(75);
        upstream_5p_truncated || overall_discarded_high
    }

    /// Returns `true` iff the 5'-upstream truncation trigger specifically fired.
    #[inline]
    #[must_use]
    pub const fn has_significant_5p_truncation(self) -> bool {
        self.input_dna_bp >= 90
            && self.upstream_5p_bp >= 30
            && (self.upstream_5p_bp as u64).saturating_mul(100)
                >= (self.input_dna_bp as u64).saturating_mul(10)
    }
}

/// Translated polypeptide alongside its [`DnaTranslationMetadataDto`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranslatedDnaOrf {
    pub residues: Vec<Residue>,
    pub metadata: DnaTranslationMetadataDto,
    /// Cleaned input DNA base-pair length submitted to the translator (non-wire).
    pub input_dna_bp: u32,
    /// 1-based residue positions immediately following stripped internal stop codons (for `Frame1`
    /// `INTERNAL_STOP_CODON` reporting).
    pub internal_stop_positions1: Vec<u16>,
    /// Present when `translate_longest_orf` detected an upstream or late premature internal stop
    /// codon truncating a forward `ATG`-initiated coding sequence (`R8_04`).
    pub premature_stop_truncation: Option<PrematureStopTruncation>,
    /// Present when `translate_longest_orf` selected a reverse-complement frame (`-1..-3`),
    /// distinguishing clean reverse-strand plasmid inserts from forward CDSs lacking `ATG` (`P0-2`).
    pub reverse_strand_note: Option<ReverseStrandOrfNote>,
    /// Present when `translate_longest_orf` under `Standard1` selected a forward downstream `ATG`
    /// (`>= 30 bp` upstream discarded) while skipping an uninterrupted in-frame prokaryotic
    /// `GTG`/`TTG` start codon at bp `1..=9` (`INV-W11-DNA-5P-TRUNC-3`).
    pub skipped_prokaryotic_alt_start: Option<SkippedProkaryoticAltStart>,
}

impl TranslatedDnaOrf {
    /// Returns the exact integer [`DnaOrfCoverageSummary`] comparing translated CDS length against
    /// [`Self::input_dna_bp`]. Degenerate `input_dna_bp == 0` returns `retained_pct = 100`.
    #[inline]
    #[must_use]
    pub const fn orf_coverage(&self) -> DnaOrfCoverageSummary {
        let cds_bp_len = if self.residues.is_empty()
            || self.metadata.cds_bp_span.end_bp1 < self.metadata.cds_bp_span.start_bp1
        {
            0
        } else {
            self.metadata
                .cds_bp_span
                .end_bp1
                .saturating_sub(self.metadata.cds_bp_span.start_bp1)
                .saturating_add(1)
        };
        let upstream_5p_bp = if cds_bp_len == 0 {
            0
        } else if self.metadata.frame.is_reverse() {
            self.input_dna_bp
                .saturating_sub(self.metadata.cds_bp_span.end_bp1)
        } else {
            self.metadata.cds_bp_span.start_bp1.saturating_sub(1)
        };
        if self.input_dna_bp == 0 {
            return DnaOrfCoverageSummary {
                input_dna_bp: 0,
                cds_bp_len,
                upstream_5p_bp: 0,
                retained_pct: 100,
                discarded_pct: 0,
            };
        }
        let raw_pct = (cds_bp_len as u64)
            .saturating_mul(100)
            .checked_div(self.input_dna_bp as u64);
        let pct_clamped = match raw_pct {
            Some(v) if v <= 100 => v,
            _ => 100,
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "pct_clamped is proven in 0..=100, fitting losslessly in u8"
        )]
        let retained_pct = pct_clamped as u8;
        DnaOrfCoverageSummary {
            input_dna_bp: self.input_dna_bp,
            cds_bp_len,
            upstream_5p_bp,
            retained_pct,
            discarded_pct: 100u8.saturating_sub(retained_pct),
        }
    }
}

use crate::wire::serde_skip::{is_false, is_zero_u8, is_zero_u16};

/// Cleans raw nucleotide input (stripping whitespace, ASCII digits, and `-`/`.` gaps, normalizing
/// `U/u -> T` and uppercasing) up to `max_bases` bases.
///
/// Returns a cohesive [`CleanedNucleotideInput`] so callers can gate `Frame1` vs protein inputs
/// pre-residue without misclassifying RNA `U` or degenerate `B`.
#[must_use]
pub fn clean_nucleotide_bases(raw: &str, max_bases: usize) -> CleanedNucleotideInput {
    let mut bases = Vec::with_capacity(raw.len().min(max_bases));
    let mut had_non_iupac = false;
    let mut saw_canonical_acgtu = false;
    for b in raw.bytes() {
        if b.is_ascii_whitespace() || b.is_ascii_digit() || b == b'-' || b == b'.' {
            continue;
        }
        let up = b.to_ascii_uppercase();
        if is_iupac_nucleotide_byte(up) {
            if matches!(up, b'A' | b'C' | b'G' | b'T' | b'U') {
                saw_canonical_acgtu = true;
            }
            if bases.len() < max_bases {
                bases.push(if up == b'U' { b'T' } else { up });
            }
        } else {
            had_non_iupac = true;
        }
    }
    CleanedNucleotideInput {
        bases,
        had_non_iupac,
        saw_canonical_acgtu,
    }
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

/// Maximum 5' stop-free leader length (`bp`) before a forward canonical `ATG` considered a
/// direct coding-sequence submission for premature internal-stop truncation detection (`R8_04`).
const MAX_CDS_LEADER_BP: usize = 15;
/// Maximum number of in-frame upstream stops tolerated before a downstream ORF shift (`R8_04`)
/// so multi-kb plasmid backbones with dozens of random stops never false-positive.
const MAX_UPSTREAM_PREMATURE_STOPS: usize = 3;
/// Minimum uninterrupted in-frame sense codons downstream of an internal stop (after stripping
/// trailing native terminal stop(s)) to classify an upstream-winning CDS as prematurely truncated.
const MIN_DOWNSTREAM_CONTINUATION_CODONS: usize = 10;
/// Maximum peptide length (`aa`) of a 5' UTR upstream ORF (uORF) excluded from Branch A premature
/// stop truncation when separated by a 5' UTR spacer from a much longer complete main CDS
/// (`INV-CORE-UORF-STOP-8`; Calvo et al. 2009 *PNAS*).
const MAX_FIVE_PRIME_UORF_AA: usize = 25;
/// Minimum inter-ORF 5' UTR spacer length (`bp`, `>= 4` codons) separating a uORF stop codon from
/// the downstream complete main CDS `ATG` (`INV-CORE-UORF-STOP-8`).
const MIN_FIVE_PRIME_UORF_SPACER_BP: usize = 12;
/// Minimum complete downstream main CDS length (`aa`) required for Branch A 5' UTR uORF abstention.
const MIN_MAIN_CDS_AFTER_UORF_AA: usize = 60;
/// Minimum length ratio (`winner.aa_len >= 6 * uorf_aa_len`) separating a short regulatory 5' UTR
/// uORF from a full-length downstream main CDS.
const MIN_MAIN_TO_UORF_LEN_RATIO: usize = 6;

/// Closed 1-byte ORF 3'-termination state (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum OrfTermination {
    /// Unterminated 3'-runoff partial amplicon (no in-frame terminal stop codon).
    Partial = 0,
    /// Complete CDS terminated by an in-frame stop codon (`TAA`, `TAG`, or `TGA`).
    CompleteWithStop = 1,
}

/// Closed 1-byte ORF initiation codon class (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum OrfStartKind {
    /// Alternative prokaryotic initiation codon (`GTG` or `TTG` under `Bacterial11`) at
    /// `start_offset0 > 0` or on the reverse strand.
    AltStart = 0,
    /// Alternative prokaryotic initiation codon (`GTG` or `TTG` under `Bacterial11`) initiating
    /// directly at bp 1 (`start_offset0 == 0`, forward frame `+1`).
    Bp1AltStart = 1,
    /// Canonical `ATG` start codon.
    CanonicalAtg = 2,
}

/// Closed 1-byte DNA strand orientation (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum OrfStrand {
    /// Reverse-complement strand (frames `-1`, `-2`, `-3`).
    Reverse = 0,
    /// Forward strand (frames `+1`, `+2`, `+3`).
    Forward = 1,
}

/// Closed 1-byte biological quality tier across `(OrfTermination, OrfStartKind, OrfStrand)`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum OrfStrandClass {
    PartialRevAltStart = 0,
    PartialFwdAltStart = 1,
    CompleteRevAltStart = 2,
    PartialRevAtg = 3,
    CompleteFwdAltStart = 4,
    PartialFwdAtg = 5,
    CompleteRevAtg = 6,
    CompleteFwdBp1AltStart = 7,
    CompleteFwdAtg = 8,
}

const _: () = {
    assert!(core::mem::size_of::<Option<OrfTermination>>() == 1);
    assert!(core::mem::size_of::<Option<OrfStartKind>>() == 1);
    assert!(core::mem::size_of::<Option<OrfStrand>>() == 1);
    assert!(core::mem::size_of::<Option<OrfStrandClass>>() == 1);
};

impl OrfStrandClass {
    #[inline]
    const fn classify(
        termination: OrfTermination,
        start_kind: OrfStartKind,
        strand: OrfStrand,
    ) -> Self {
        match (termination, start_kind, strand) {
            (OrfTermination::CompleteWithStop, OrfStartKind::CanonicalAtg, OrfStrand::Forward) => {
                Self::CompleteFwdAtg
            }
            (OrfTermination::CompleteWithStop, OrfStartKind::Bp1AltStart, OrfStrand::Forward) => {
                Self::CompleteFwdBp1AltStart
            }
            (OrfTermination::CompleteWithStop, OrfStartKind::CanonicalAtg, OrfStrand::Reverse) => {
                Self::CompleteRevAtg
            }
            (OrfTermination::Partial, OrfStartKind::CanonicalAtg, OrfStrand::Forward) => {
                Self::PartialFwdAtg
            }
            (OrfTermination::CompleteWithStop, OrfStartKind::AltStart, OrfStrand::Forward) => {
                Self::CompleteFwdAltStart
            }
            (OrfTermination::Partial, OrfStartKind::CanonicalAtg, OrfStrand::Reverse) => {
                Self::PartialRevAtg
            }
            (
                OrfTermination::CompleteWithStop,
                OrfStartKind::AltStart | OrfStartKind::Bp1AltStart,
                OrfStrand::Reverse,
            ) => Self::CompleteRevAltStart,
            (
                OrfTermination::Partial,
                OrfStartKind::AltStart | OrfStartKind::Bp1AltStart,
                OrfStrand::Forward,
            ) => Self::PartialFwdAltStart,
            (
                OrfTermination::Partial,
                OrfStartKind::AltStart | OrfStartKind::Bp1AltStart,
                OrfStrand::Reverse,
            ) => Self::PartialRevAltStart,
        }
    }

    /// Exact integer length multiplier yielding a strictly transitive, cycle-free total order that
    /// ranks complete forward canonical `ATG` and bp-1 (`start_offset0 == 0`) bacterial `GTG`/`TTG`
    /// CDSs decisively ahead of unterminated or antisense alt-start plasmid shadows while preserving
    /// plasmid/5'-UTR protection whenever `start_offset0 > 0`.
    #[inline]
    const fn length_weight(self) -> u64 {
        match self {
            Self::CompleteFwdAtg | Self::CompleteFwdBp1AltStart => 100,
            Self::CompleteRevAtg => 50,
            Self::PartialFwdAtg => 30,
            Self::CompleteFwdAltStart => 25,
            Self::PartialRevAtg => 15,
            Self::CompleteRevAltStart => 10,
            Self::PartialFwdAltStart => 8,
            Self::PartialRevAltStart => 4,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct OrfCandidate {
    aa_len: usize,
    termination: OrfTermination,
    start_kind: OrfStartKind,
    frame_rank: u8, // 0 = +1, 1 = +2, 2 = +3, 3 = -1, 4 = -2, 5 = -3 (lower is better)
    start_offset0: usize,
}

impl OrfCandidate {
    #[inline]
    const fn strand(self) -> OrfStrand {
        if self.frame_rank < 3 {
            OrfStrand::Forward
        } else {
            OrfStrand::Reverse
        }
    }

    #[inline]
    const fn is_forward(self) -> bool {
        matches!(self.strand(), OrfStrand::Forward)
    }

    #[inline]
    const fn is_alt_start(self) -> bool {
        matches!(
            self.start_kind,
            OrfStartKind::AltStart | OrfStartKind::Bp1AltStart
        )
    }

    #[inline]
    fn weighted_score(self) -> u64 {
        let cls = OrfStrandClass::classify(self.termination, self.start_kind, self.strand());
        let len_u64 = u64::try_from(self.aa_len).unwrap_or(u64::MAX);
        len_u64.saturating_mul(cls.length_weight())
    }

    /// Strict canonical total order (`INV-DNA-SCI-FIDELITY-4`):
    /// `weighted_score` desc -> `termination` desc -> `start_kind` desc ->
    /// `strand` desc -> `aa_len` desc -> `frame_rank` asc (`+1..+3, -1..-3`) -> `start_offset0` asc.
    #[inline]
    fn is_better_than(self, other: Self) -> bool {
        (
            self.weighted_score(),
            self.termination,
            self.start_kind,
            self.strand(),
            self.aa_len,
            core::cmp::Reverse(self.frame_rank),
            core::cmp::Reverse(self.start_offset0),
        ) > (
            other.weighted_score(),
            other.termination,
            other.start_kind,
            other.strand(),
            other.aa_len,
            core::cmp::Reverse(other.frame_rank),
            core::cmp::Reverse(other.start_offset0),
        )
    }
}

#[inline]
fn consider_candidate(cand: OrfCandidate, best: &mut Option<OrfCandidate>) {
    if cand.aa_len >= 1 && best.is_none_or(|prev| cand.is_better_than(prev)) {
        *best = Some(cand);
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
        let frame_rank = base_frame_rank + u8::try_from(offset).unwrap_or(0);
        let mut pos = offset;
        while pos + 3 <= n {
            if let Some(c0) = encode_codon(strand[pos], strand[pos + 1], strand[pos + 2])
                && table.is_start_codon(c0)
            {
                let start_kind = if table.is_alt_start_codon(c0) {
                    if base_frame_rank == 0 && pos == 0 {
                        OrfStartKind::Bp1AltStart
                    } else {
                        OrfStartKind::AltStart
                    }
                } else {
                    OrfStartKind::CanonicalAtg
                };
                let mut end = pos + 3;
                let mut termination = OrfTermination::Partial;
                let mut first_nested_atg: Option<usize> = None;
                while end + 3 <= n {
                    if let Some(c) = encode_codon(strand[end], strand[end + 1], strand[end + 2]) {
                        if is_stop_codon(c) {
                            termination = OrfTermination::CompleteWithStop;
                            break;
                        }
                        if matches!(
                            start_kind,
                            OrfStartKind::AltStart | OrfStartKind::Bp1AltStart
                        ) && first_nested_atg.is_none()
                            && c == super::transl_tables::CODON_IDX_ATG
                        {
                            first_nested_atg = Some(end);
                        }
                    }
                    end += 3;
                }
                consider_candidate(
                    OrfCandidate {
                        aa_len: (end - pos) / 3,
                        termination,
                        start_kind,
                        frame_rank,
                        start_offset0: pos,
                    },
                    best,
                );
                // If an upstream alt-start (GTG/TTG) enclosed a canonical ATG before the stop,
                // evaluate that first nested canonical ATG in the same O(N) pass so upstream
                // 5' UTR / MCS GTG/TTG triplets never shadow the real ATG CDS.
                if let Some(atg_pos) = first_nested_atg {
                    consider_candidate(
                        OrfCandidate {
                            aa_len: (end - atg_pos) / 3,
                            termination,
                            start_kind: OrfStartKind::CanonicalAtg,
                            frame_rank,
                            start_offset0: atg_pos,
                        },
                        best,
                    );
                }
                pos = match termination {
                    OrfTermination::CompleteWithStop => end + 3,
                    OrfTermination::Partial => n,
                };
                continue;
            }
            pos += 3;
        }
    }
}

/// Finds the first stop-free start codon at byte offset `<= MAX_CDS_LEADER_BP` in forward frame
/// `frame_offset` (`0, 1, 2`), recognizing table-permitted alternative starts (`GTG`/`TTG` under
/// `Bacterial11`) strictly at bp 1 (`pos == 0`) and canonical `ATG` across `0..=MAX_CDS_LEADER_BP`.
/// Returns `None` if a stop codon precedes the first qualifying start or none occurs in the leader.
fn find_leading_forward_start(
    dna: &[u8],
    frame_offset: usize,
    table: DnaTranslTable,
) -> Option<usize> {
    let mut pos = frame_offset;
    while pos + 3 <= dna.len() && pos <= MAX_CDS_LEADER_BP {
        if let Some(c) = encode_codon(dna[pos], dna[pos + 1], dna[pos + 2]) {
            if is_stop_codon(c) {
                return None;
            }
            if c == super::transl_tables::CODON_IDX_ATG || (pos == 0 && table.is_start_codon(c)) {
                return Some(pos);
            }
        }
        pos += 3;
    }
    None
}

/// Strips `0..=2` trailing partial bases and any trailing native terminal stop codon(s) at the 3'
/// end of forward frame `frame_offset`, returning the exclusive byte offset of the last sense codon.
fn frame_effective_end_bp0(dna: &[u8], frame_offset: usize) -> usize {
    if dna.len() < frame_offset + 3 {
        return frame_offset;
    }
    let mut end = frame_offset + ((dna.len() - frame_offset) / 3) * 3;
    while end >= frame_offset + 3 {
        let base = end - 3;
        if let Some(c) = encode_codon(dna[base], dna[base + 1], dna[base + 2])
            && is_stop_codon(c)
        {
            end = base;
        } else {
            break;
        }
    }
    end
}

/// Returns `true` iff `start_offset0` carries a canonical eukaryotic Kozak initiation context
/// (`[AG]..ATG[G]` or `>= 3` consensus matches in `[-6..-1]` against `GCCACC` ending in `C`;
/// Kozak 1987 *Nucleic Acids Res.*), case-insensitively (`INV-DNA-CASE-RNA-NORM-4`).
fn has_kozak_before(dna: &[u8], start_offset0: usize) -> bool {
    if start_offset0 >= 3
        && matches!(dna[start_offset0 - 3].to_ascii_uppercase(), b'A' | b'G')
        && dna.get(start_offset0 + 3).map(u8::to_ascii_uppercase) == Some(b'G')
    {
        return true;
    }
    if start_offset0 >= 3 && dna[start_offset0 - 1].eq_ignore_ascii_case(&b'C') {
        const KOZAK6: [u8; 6] = *b"GCCACC";
        let lookback = start_offset0.min(6);
        let prefix = &dna[start_offset0 - lookback..start_offset0];
        let target = &KOZAK6[6 - lookback..6];
        let matches = prefix
            .iter()
            .zip(target.iter())
            .filter(|(a, b)| a.eq_ignore_ascii_case(b))
            .count();
        if matches >= 3 && matches!(dna[start_offset0 - 2].to_ascii_uppercase(), b'C' | b'A') {
            return true;
        }
    }
    false
}

/// Returns `true` iff a canonical prokaryotic Shine-Dalgarno purine core (`AGGAG`/`GGAGG`/`AGGA`/`GAGG`)
/// sits in `[-18..-3]` upstream of `start_offset0` (Shine & Dalgarno 1974), case-insensitively
/// (`INV-DNA-CASE-RNA-NORM-4`).
fn has_shine_dalgarno_before(dna: &[u8], start_offset0: usize) -> bool {
    if start_offset0 < 7 {
        return false;
    }
    let lo = start_offset0.saturating_sub(18);
    let hi = start_offset0.saturating_sub(3);
    if hi <= lo + 3 {
        return false;
    }
    dna[lo..hi].windows(4).any(|w| {
        let up = [
            w[0].to_ascii_uppercase(),
            w[1].to_ascii_uppercase(),
            w[2].to_ascii_uppercase(),
            w[3].to_ascii_uppercase(),
        ];
        matches!(&up, b"AGGA" | b"GAGG" | b"GGAG")
    })
}

/// Returns `true` iff a Branch A upstream `ATG...STOP` preceding `winner` exhibits the structural
/// hallmarks of a 5' UTR upstream ORF (uORF) rather than a premature nonsense truncation of a CDS
/// (`INV-CORE-UORF-STOP-8`).
fn is_five_prime_uorf_leader(
    dna: &[u8],
    first_start: usize,
    first_stop_bp0: usize,
    last_stop_bp0: usize,
    winner: OrfCandidate,
) -> bool {
    if winner.termination != OrfTermination::CompleteWithStop
        || winner.start_kind != OrfStartKind::CanonicalAtg
    {
        return false;
    }
    let uorf_aa_len = (first_stop_bp0.saturating_sub(first_start)) / 3;
    let inter_orf_bp = winner.start_offset0.saturating_sub(last_stop_bp0 + 3);
    if uorf_aa_len > MAX_FIVE_PRIME_UORF_AA
        || inter_orf_bp < MIN_FIVE_PRIME_UORF_SPACER_BP
        || winner.aa_len < MIN_MAIN_CDS_AFTER_UORF_AA
        || winner.aa_len < uorf_aa_len.saturating_mul(MIN_MAIN_TO_UORF_LEN_RATIO)
    {
        return false;
    }
    // An in-frame bp-1 CDS interrupted by a single premature stop followed by >= 10 uninterrupted
    // in-frame sense codons (`inter_orf_bp >= 30 bp`, e.g. GFP codon-9 TAG -> Met78 with 204 bp of
    // stop-free in-frame coding exon) is a nonsense truncation, not a 5' UTR uORF spacer.
    if first_start == 0
        && winner.start_offset0.is_multiple_of(3)
        && first_stop_bp0 == last_stop_bp0
        && inter_orf_bp >= MIN_DOWNSTREAM_CONTINUATION_CODONS * 3
    {
        return false;
    }
    let non_kozak_upstream_utr = first_start >= 3 && !has_kozak_before(dna, first_start);
    let downstream_has_init_motif = has_kozak_before(dna, winner.start_offset0)
        || has_shine_dalgarno_before(dna, winner.start_offset0);
    non_kozak_upstream_utr || downstream_has_init_motif
}

/// Branch B check on a single forward reading frame `frame_offset` starting at `first_start`:
/// detects a single premature internal stop followed by `>= MIN_DOWNSTREAM_CONTINUATION_CODONS`
/// uninterrupted in-frame sense codons up to the 3' terminal-stop-stripped end of that frame.
fn detect_branch_b_truncation_in_frame(
    dna: &[u8],
    frame_offset: usize,
    first_start: usize,
) -> Option<PrematureStopTruncation> {
    let eff_end = frame_effective_end_bp0(dna, frame_offset);
    if eff_end <= first_start + 3 {
        return None;
    }
    let mut first_stop_bp0: Option<usize> = None;
    let mut stop_count = 0usize;
    let mut pos = first_start + 3;
    while pos + 3 <= eff_end {
        if let Some(c) = encode_codon(dna[pos], dna[pos + 1], dna[pos + 2])
            && is_stop_codon(c)
        {
            if first_stop_bp0.is_none() {
                first_stop_bp0 = Some(pos);
            }
            stop_count += 1;
        }
        pos += 3;
    }
    if stop_count == 1
        && let Some(s_bp0) = first_stop_bp0
        && (eff_end - (s_bp0 + 3)) / 3 >= MIN_DOWNSTREAM_CONTINUATION_CODONS
    {
        return Some(PrematureStopTruncation {
            stop_bp1: u32::try_from(s_bp0 + 1).unwrap_or(u32::MAX),
            stop_codon_pos1: u16::try_from((s_bp0 - first_start) / 3 + 1).unwrap_or(u16::MAX),
            stop_count: 1,
            shifted_to_downstream_orf: false,
        });
    }
    None
}

/// Detects whether a forward `ATG`-initiated coding sequence (`first_atg <= MAX_CDS_LEADER_BP`)
/// suffered premature internal-stop truncation (`R8_04`, `INV-CORE-UORF-STOP-8`):
/// - For forward winners, Branch A (`first_start < winner.start_offset0`) and Branch B
///   (`first_start == winner.start_offset0`) are strictly mutually exclusive within `winner.frame_rank`
///   (zero cross-frame `+1` leak into `+2`/`+3` complete CDSs, and zero Branch A -> Branch B
///   fall-through on abstained 5' UTR uORFs).
/// - For reverse-strand winners, Branch B inspects forward frame `0` only so severely truncated
///   forward bp-1 CDSs overshadowed by a reverse-strand ORF remain caught.
fn detect_premature_stop_truncation(
    dna: &[u8],
    table: DnaTranslTable,
    winner: OrfCandidate,
) -> Option<PrematureStopTruncation> {
    if !winner.is_forward() {
        let first_start = find_leading_forward_start(dna, 0, table)?;
        return detect_branch_b_truncation_in_frame(dna, 0, first_start);
    }

    let frame_offset = usize::from(winner.frame_rank);
    let first_start = find_leading_forward_start(dna, frame_offset, table)?;

    // Branch A: winner shifted downstream within its own forward reading frame (`first_start < winner`).
    // Mutually exclusive with Branch B: returning `None` on uORF abstention never falls through.
    if first_start < winner.start_offset0 {
        let mut first_stop_bp0: Option<usize> = None;
        let mut last_stop_bp0 = 0usize;
        let mut stop_count = 0usize;
        let mut pos = first_start + 3;
        while pos + 3 <= winner.start_offset0 {
            if let Some(c) = encode_codon(dna[pos], dna[pos + 1], dna[pos + 2])
                && is_stop_codon(c)
            {
                if first_stop_bp0.is_none() {
                    first_stop_bp0 = Some(pos);
                }
                last_stop_bp0 = pos;
                stop_count += 1;
            }
            pos += 3;
        }
        let s_bp0 = first_stop_bp0?;
        if !(1..=MAX_UPSTREAM_PREMATURE_STOPS).contains(&stop_count)
            || is_five_prime_uorf_leader(dna, first_start, s_bp0, last_stop_bp0, winner)
        {
            return None;
        }
        return Some(PrematureStopTruncation {
            stop_bp1: u32::try_from(s_bp0 + 1).unwrap_or(u32::MAX),
            stop_codon_pos1: u16::try_from((s_bp0 - first_start) / 3 + 1).unwrap_or(u16::MAX),
            stop_count: u16::try_from(stop_count).unwrap_or(u16::MAX),
            shifted_to_downstream_orf: true,
        });
    }

    // Branch B: leading forward start IS the winning ORF itself (`first_start == winner.start_offset0`),
    // truncated early while >= 10 uninterrupted in-frame sense codons continue to the 3' end.
    if first_start == winner.start_offset0 {
        return detect_branch_b_truncation_in_frame(dna, frame_offset, first_start);
    }
    None
}

/// Finds and translates the highest-confidence start-initiated ORF across all 6 reading frames
/// (`+1, +2, +3, -1, -2, -3`) on cleaned uppercase DNA bytes (`U` normalized to `T`).
///
/// Ranks complete stop-terminated forward canonical `ATG` ORFs decisively ahead of unterminated
/// or antisense alt-start (`GTG`/`TTG`) plasmid shadow ORFs while still supporting legitimate
/// reverse-complement full CDSs and 3'-runoff partial amplicons. Detects upstream/late premature
/// internal stops in forward `ATG`-initiated CDSs (`PrematureStopTruncation`).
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
    let premature_stop_truncation = detect_premature_stop_truncation(dna, table, winner);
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

    let frame = DnaReadingFrame::from_frame_rank(winner.frame_rank);
    let reverse_strand_note = frame
        .is_reverse()
        .then(|| detect_reverse_strand_orf_note(dna, table, frame, winner.aa_len));
    let skipped_prokaryotic_alt_start =
        detect_skipped_prokaryotic_alt_start(dna, table, is_rev, winner.start_offset0);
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
    let input_dna_bp = u32::try_from(dna.len()).unwrap_or(u32::MAX);

    Some(TranslatedDnaOrf {
        residues,
        metadata: DnaTranslationMetadataDto {
            frame,
            transl_table: table,
            cds_bp_span: DnaBpSpan1 { start_bp1, end_bp1 },
            original_cds_dna,
            alt_start_used: winner.is_alt_start(),
            internal_stop_count: premature_stop_truncation.map_or(0, |t| t.stop_count),
            trailing_partial_bases: 0,
        },
        input_dna_bp,
        internal_stop_positions1: Vec::new(),
        premature_stop_truncation,
        reverse_strand_note,
        skipped_prokaryotic_alt_start,
    })
}

/// Detects an uninterrupted in-frame prokaryotic alternative start codon (`GTG`/`TTG`) at 1-based
/// bp `1..=9` (`offset0 in 0..=8`) upstream of a forward winning `ATG` when translating under
/// `DnaTranslTable::Standard1` (`INV-W11-DNA-5P-TRUNC-3`).
fn detect_skipped_prokaryotic_alt_start(
    dna: &[u8],
    table: DnaTranslTable,
    is_rev: bool,
    winner_start_offset0: usize,
) -> Option<SkippedProkaryoticAltStart> {
    if table != DnaTranslTable::Standard1 || is_rev || winner_start_offset0 < 30 {
        return None;
    }
    let frame_offset = winner_start_offset0 % 3;
    let mut offset0 = frame_offset;
    while offset0 <= 8 && offset0 + 3 <= winner_start_offset0 && offset0 + 3 <= dna.len() {
        let norm = |b: u8| match b.to_ascii_uppercase() {
            b'U' => b'T',
            u => u,
        };
        let triplet = [
            norm(dna[offset0]),
            norm(dna[offset0 + 1]),
            norm(dna[offset0 + 2]),
        ];
        let codon_opt = match &triplet {
            b"GTG" => Some(ProkaryoticAltStartCodon::Gtg),
            b"TTG" => Some(ProkaryoticAltStartCodon::Ttg),
            _ => None,
        };
        if let Some(codon) = codon_opt {
            let mut pos = offset0 + 3;
            let mut interrupted = false;
            while pos + 3 <= winner_start_offset0 {
                if let Some(c) = encode_codon(dna[pos], dna[pos + 1], dna[pos + 2])
                    && is_stop_codon(c)
                {
                    interrupted = true;
                    break;
                }
                pos += 3;
            }
            if !interrupted {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "offset0 <= 8 so offset0 + 1 is in 1..=9, fitting losslessly in u8"
                )]
                let bp1 = (offset0 + 1) as u8;
                return Some(SkippedProkaryoticAltStart { bp1, codon });
            }
        }
        offset0 += 3;
    }
    None
}

/// Minimum uninterrupted forward reading frame length (`aa`) required to flag a missing forward
/// `ATG` start codon when a reverse-strand ORF won (`P0-2`).
const MIN_FORWARD_NO_ATG_UNINTERRUPTED_AA: usize = 30;
/// Minimum length (`aa`) for a bp-1 prokaryotic alt-start (`GTG`/`TTG`) CDS submitted under
/// `Standard1` that outweighs a shorter reverse-strand ORF.
const MIN_STANDARD1_BP1_ALT_START_AA: usize = 10;

/// Inspects forward frames `+1..=+3` when a reverse-strand ORF won `translate_longest_orf` (`P0-2`),
/// distinguishing clean reverse-complement plasmid inserts from forward non-ATG coding sequences
/// (e.g., mammalian `GTG`/`TTG` CDS lacking canonical `ATG` or an uninterrupted forward frame
/// at least `2x` longer than the antisense ORF).
fn detect_reverse_strand_orf_note(
    dna: &[u8],
    table: DnaTranslTable,
    selected_frame: DnaReadingFrame,
    selected_aa_len: usize,
) -> ReverseStrandOrfNote {
    let mut best_evidence: Option<ForwardMissingAtgEvidence> = None;
    for offset in 0..3usize {
        let eff_end = frame_effective_end_bp0(dna, offset);
        if eff_end < offset + 3 {
            continue;
        }
        let mut has_internal_stop = false;
        let mut pos = offset;
        while pos + 3 <= eff_end {
            if let Some(c) = encode_codon(dna[pos], dna[pos + 1], dna[pos + 2])
                && is_stop_codon(c)
            {
                has_internal_stop = true;
                break;
            }
            pos += 3;
        }
        if has_internal_stop {
            continue;
        }
        let fwd_aa_len = (eff_end - offset) / 3;
        let norm_dna_base = |b: u8| match b.to_ascii_uppercase() {
            b'U' => b'T',
            u => u,
        };
        let leading_codon = [
            norm_dna_base(dna[offset]),
            norm_dna_base(dna[offset + 1]),
            norm_dna_base(dna[offset + 2]),
        ];
        let is_std1_bp1_alt_start = table == DnaTranslTable::Standard1
            && offset == 0
            && matches!(&leading_codon, b"GTG" | b"TTG")
            && fwd_aa_len >= MIN_STANDARD1_BP1_ALT_START_AA
            && fwd_aa_len > selected_aa_len;
        let is_much_longer_uninterrupted_fwd = fwd_aa_len >= MIN_FORWARD_NO_ATG_UNINTERRUPTED_AA
            && fwd_aa_len >= selected_aa_len.saturating_mul(2);
        if is_std1_bp1_alt_start || is_much_longer_uninterrupted_fwd {
            let cand = ForwardMissingAtgEvidence {
                forward_frame: DnaReadingFrame::from_frame_rank(u8::try_from(offset).unwrap_or(0)),
                forward_uninterrupted_aa_len: u16::try_from(fwd_aa_len).unwrap_or(u16::MAX),
                leading_codon,
            };
            if best_evidence.is_none_or(|prev| {
                cand.forward_uninterrupted_aa_len > prev.forward_uninterrupted_aa_len
            }) {
                best_evidence = Some(cand);
            }
        }
    }
    ReverseStrandOrfNote {
        selected_frame,
        selected_aa_len: u16::try_from(selected_aa_len).unwrap_or(u16::MAX),
        missing_forward_atg_cause: best_evidence,
    }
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
    let input_dna_bp = u32::try_from(dna.len()).unwrap_or(u32::MAX);

    Some(TranslatedDnaOrf {
        residues,
        metadata: DnaTranslationMetadataDto {
            frame: DnaReadingFrame::Plus1,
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
        input_dna_bp,
        internal_stop_positions1,
        premature_stop_truncation: None,
        reverse_strand_note: None,
        skipped_prokaryotic_alt_start: None,
    })
}

/// Closed typed error returned by fail-closed coding-DNA translators
/// ([`translate_strict_frame1_cds`] and [`translate_fail_closed_longest_orf`];
/// `INV-W14B-DNA-FAIL-CLOSED-6`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StrictCdsError {
    /// Input contains fewer than 3 nucleotide bases.
    TooShort { bp_len: usize },
    /// Frame-+1 bare CDS length is not an exact multiple of 3 (frameshift or partial UTR).
    NotMultipleOfThree { bp_len: usize, remainder: u8 },
    /// Prokaryotic alternative initiator (`GTG`/`TTG`) submitted under `Standard1` (`ATG`-only).
    ProkaryoticAltStartUnderStandard1 {
        codon: ProkaryoticAltStartCodon,
        bp1: u8,
    },
    /// Frame-+1 bare CDS does not start with a valid initiation codon at bp `1..=3`.
    MissingStartCodonAtBp1 {
        leading_codon: [u8; 3],
        transl_table: DnaTranslTable,
    },
    /// Input consists solely of stop codon(s) with zero sense amino-acid codons.
    ZeroSenseCodons,
    /// In-frame premature internal stop codon truncating a coding sequence.
    PrematureInternalStopCodon {
        stop_bp1: u32,
        stop_codon_pos1: u16,
        stop_triplet: [u8; 3],
        total_codons: u16,
    },
    /// No start-initiated ORF (`>= 1` codon) found across all 6 reading frames (`LongestOrf`).
    NoValidOrfFound,
    /// Reverse-strand ORF won only because an uninterrupted forward reading frame lacked `ATG`.
    MissingForwardStartCodon {
        selected_frame: DnaReadingFrame,
        selected_aa_len: u16,
        evidence: ForwardMissingAtgEvidence,
        transl_table: DnaTranslTable,
    },
}

impl StrictCdsError {
    /// Formats a crisp, actionable error message citing exact 1-based bp/codon coordinates and
    /// recovery hints (`INV-W14B-DNA-FAIL-CLOSED-6`).
    #[must_use]
    pub fn format_message(self) -> String {
        match self {
            Self::TooShort { bp_len } => format!(
                "coding DNA is too short ({bp_len} bp < 3 bp minimum); supply a complete in-frame coding sequence starting with a valid initiation codon at bp 1..=3."
            ),
            Self::NotMultipleOfThree { bp_len, remainder } => format!(
                "coding DNA length ({bp_len} bp) is not a multiple of 3 ({remainder} trailing base(s)); check for a frameshift insertion/deletion or trim 5'/3' UTR flanking bases so the CDS length is divisible by 3."
            ),
            Self::ProkaryoticAltStartUnderStandard1 { codon, bp1 } => format!(
                "coding DNA starts with prokaryotic alternative start codon '{}' at bp {bp1}..={} under NCBI table 1 (standard1); pass host=\"e_coli\" (selects bacterial11) or supply an ATG-initiated coding sequence.",
                codon.as_str(),
                u16::from(bp1).saturating_add(2),
            ),
            Self::MissingStartCodonAtBp1 {
                leading_codon,
                transl_table,
            } => {
                let lead = core::str::from_utf8(&leading_codon).unwrap_or("???");
                let expected = match transl_table {
                    DnaTranslTable::Standard1 => "ATG",
                    DnaTranslTable::Bacterial11 => "ATG, GTG, or TTG",
                };
                format!(
                    "coding DNA does not start with a valid initiation codon ({expected}) at bp 1..=3 under table '{}' (found '{lead}'); trim any 5' UTR/vector flank (or reverse-complement an antisense strand) so the CDS starts in-frame at bp 1.",
                    transl_table.as_str(),
                )
            }
            Self::ZeroSenseCodons => {
                "coding DNA contains zero sense amino-acid codons (stop codons only).".to_owned()
            }
            Self::PrematureInternalStopCodon {
                stop_bp1,
                stop_codon_pos1,
                stop_triplet,
                total_codons,
            } => {
                let stop = core::str::from_utf8(&stop_triplet).unwrap_or("***");
                let stop_end = stop_bp1.saturating_add(2);
                format!(
                    "premature internal stop codon ('{stop}') at bp {stop_bp1}..={stop_end} (codon {stop_codon_pos1} of {total_codons}); fix the nonsense/frameshift mutation or trim any trailing 3' UTR sequence past the terminal stop codon."
                )
            }
            Self::NoValidOrfFound => {
                "no valid start-initiated open reading frame (ORF) was found across all 6 reading frames.".to_owned()
            }
            Self::MissingForwardStartCodon {
                selected_frame,
                selected_aa_len,
                evidence,
                transl_table,
            } => {
                let lead = core::str::from_utf8(&evidence.leading_codon).unwrap_or("???");
                let fwd_frame = evidence.forward_frame.as_i8();
                let rev_frame = selected_frame.as_i8();
                let hint = if matches!(&evidence.leading_codon, b"GTG" | b"TTG")
                    && transl_table == DnaTranslTable::Standard1
                {
                    " If this is a prokaryotic GTG/TTG alternative-start CDS, pass host=\"e_coli\" (selects NCBI bacterial11); otherwise supply a canonical forward ATG start codon."
                } else {
                    " Supply a canonical forward ATG start codon at the start of the CDS."
                };
                format!(
                    "no canonical forward start codon ('ATG') found under table '{}'; 6-frame scan would jump to a shorter antisense ORF on reverse frame {rev_frame:+} ({selected_aa_len} aa) despite an uninterrupted forward frame {fwd_frame:+} coding span of {} aa starting with '{lead}'.{hint}",
                    transl_table.as_str(),
                    evidence.forward_uninterrupted_aa_len,
                )
            }
        }
    }
}

impl core::fmt::Display for StrictCdsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.format_message())
    }
}

/// Fail-closed bare-CDS frame-+1 validator and translator shared identically across native Rust
/// crates (`pvault-audit`, `pvault-mcp`, `pvault-cli`) and `wasm32` targets
/// (`INV-W14B-DNA-FAIL-CLOSED-6`).
///
/// Enforces in a single $O(L)$ pass:
/// 1. `dna.len() >= 3` and `dna.len() % 3 == 0` (rejects 1-bp/2-bp frameshifts and partial flanks).
/// 2. Valid initiation codon at bp `1..=3` under `table` (`Standard1`: `ATG` only, with a dedicated
///    error hint for prokaryotic `GTG`/`TTG`; `Bacterial11`: `ATG`/`GTG`/`TTG`).
/// 3. Zero internal stop codons prior to optional 3'-terminal stop codon(s).
///
/// # Errors
/// Returns a typed [`StrictCdsError`] with exact 1-based bp/codon coordinates and recovery guidance.
pub fn translate_strict_frame1_cds(
    dna: &[u8],
    table: DnaTranslTable,
) -> Result<TranslatedDnaOrf, StrictCdsError> {
    if dna.len() < 3 {
        return Err(StrictCdsError::TooShort { bp_len: dna.len() });
    }
    let rem = dna.len() % 3;
    if rem != 0 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "dna.len() % 3 is in 1..=2, fitting losslessly in u8"
        )]
        let remainder = rem as u8;
        return Err(StrictCdsError::NotMultipleOfThree {
            bp_len: dna.len(),
            remainder,
        });
    }
    let norm = |b: u8| match b.to_ascii_uppercase() {
        b'U' => b'T',
        u => u,
    };
    let lead = [norm(dna[0]), norm(dna[1]), norm(dna[2])];
    let first_codon = encode_codon(lead[0], lead[1], lead[2]);
    if !first_codon.is_some_and(|c| table.is_start_codon(c)) {
        if table == DnaTranslTable::Standard1 {
            if &lead == b"GTG" {
                return Err(StrictCdsError::ProkaryoticAltStartUnderStandard1 {
                    codon: ProkaryoticAltStartCodon::Gtg,
                    bp1: 1,
                });
            }
            if &lead == b"TTG" {
                return Err(StrictCdsError::ProkaryoticAltStartUnderStandard1 {
                    codon: ProkaryoticAltStartCodon::Ttg,
                    bp1: 1,
                });
            }
        }
        return Err(StrictCdsError::MissingStartCodonAtBp1 {
            leading_codon: lead,
            transl_table: table,
        });
    }

    let n_codons = dna.len() / 3;
    let total_codons = u16::try_from(n_codons).unwrap_or(u16::MAX);
    // Strip trailing terminal stop codon(s) strictly at the 3' end.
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
        return Err(StrictCdsError::ZeroSenseCodons);
    }

    let alt_start_used = first_codon.is_some_and(|c| table.is_alt_start_codon(c));
    let mut residues = Vec::with_capacity(effective_codons);
    let mut cds_bytes = Vec::with_capacity(effective_codons * 3);
    for i in 0..effective_codons {
        let triplet = [norm(dna[i * 3]), norm(dna[i * 3 + 1]), norm(dna[i * 3 + 2])];
        if let Some(res) = translate_triplet(table, triplet, i == 0) {
            residues.push(res);
            cds_bytes.extend_from_slice(&triplet);
        } else {
            return Err(StrictCdsError::PrematureInternalStopCodon {
                stop_bp1: u32::try_from(i * 3 + 1).unwrap_or(u32::MAX),
                stop_codon_pos1: u16::try_from(i + 1).unwrap_or(u16::MAX),
                stop_triplet: triplet,
                total_codons,
            });
        }
    }

    let end_bp1 = u32::try_from(effective_codons * 3).unwrap_or(u32::MAX);
    let original_cds_dna = normalize_cds_slice_to_string(&cds_bytes);
    let input_dna_bp = u32::try_from(dna.len()).unwrap_or(u32::MAX);

    Ok(TranslatedDnaOrf {
        residues,
        metadata: DnaTranslationMetadataDto {
            frame: DnaReadingFrame::Plus1,
            transl_table: table,
            cds_bp_span: DnaBpSpan1 {
                start_bp1: 1,
                end_bp1,
            },
            original_cds_dna,
            alt_start_used,
            internal_stop_count: 0,
            trailing_partial_bases: 0,
        },
        input_dna_bp,
        internal_stop_positions1: Vec::new(),
        premature_stop_truncation: None,
        reverse_strand_note: None,
        skipped_prokaryotic_alt_start: None,
    })
}

/// Fail-closed 6-frame `LongestOrf` translator shared identically across native Rust (`pvault-audit`)
/// and `wasm32` targets (`INV-W14B-DNA-FAIL-CLOSED-6`).
///
/// Preserves plasmid and 5'/3'-UTR-flanked ORF extraction (allowing `PARTIAL_DNA_ORF_COVERAGE`
/// observations) while failing closed on unambiguous coding defects already bounded by
/// `MAX_CDS_LEADER_BP = 15` and `INV-CORE-UORF-STOP-8`:
/// 1. `TooShort` (`< 3 bp`) or `NoValidOrfFound` (zero start-initiated ORFs across 6 frames).
/// 2. `premature_stop_truncation` (e.g., codon-9 `TAG` premature stop -> refuses downstream hop).
/// 3. `skipped_prokaryotic_alt_start` (uninterrupted bp `1..=9` `GTG`/`TTG` under `Standard1`).
/// 4. `missing_forward_atg_cause` (antisense jump when an uninterrupted forward frame lacked `ATG`).
///
/// # Errors
/// Returns a typed [`StrictCdsError`] describing the exact fail-closed coding defect.
pub fn translate_fail_closed_longest_orf(
    dna: &[u8],
    table: DnaTranslTable,
) -> Result<TranslatedDnaOrf, StrictCdsError> {
    if dna.len() < 3 {
        return Err(StrictCdsError::TooShort { bp_len: dna.len() });
    }
    let Some(orf) = translate_longest_orf(dna, table) else {
        return Err(StrictCdsError::NoValidOrfFound);
    };
    if let Some(trunc) = orf.premature_stop_truncation {
        let stop_idx0 = usize::try_from(trunc.stop_bp1.saturating_sub(1)).unwrap_or(0);
        let norm = |b: u8| match b.to_ascii_uppercase() {
            b'U' => b'T',
            u => u,
        };
        let stop_triplet = if stop_idx0 + 3 <= dna.len() {
            [
                norm(dna[stop_idx0]),
                norm(dna[stop_idx0 + 1]),
                norm(dna[stop_idx0 + 2]),
            ]
        } else {
            *b"***"
        };
        let total_codons = u16::try_from(dna.len() / 3).unwrap_or(u16::MAX);
        return Err(StrictCdsError::PrematureInternalStopCodon {
            stop_bp1: trunc.stop_bp1,
            stop_codon_pos1: trunc.stop_codon_pos1,
            stop_triplet,
            total_codons,
        });
    }
    if let Some(alt) = orf.skipped_prokaryotic_alt_start {
        return Err(StrictCdsError::ProkaryoticAltStartUnderStandard1 {
            codon: alt.codon,
            bp1: alt.bp1,
        });
    }
    if let Some(note) = orf.reverse_strand_note
        && let Some(evidence) = note.missing_forward_atg_cause
    {
        return Err(StrictCdsError::MissingForwardStartCodon {
            selected_frame: note.selected_frame,
            selected_aa_len: note.selected_aa_len,
            evidence,
            transl_table: table,
        });
    }
    Ok(orf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orf_strand_class_and_candidate_order_cover_all_9_states() {
        let tiers = [
            (
                OrfTermination::CompleteWithStop,
                OrfStartKind::CanonicalAtg,
                OrfStrand::Forward,
                OrfStrandClass::CompleteFwdAtg,
                100u64,
            ),
            (
                OrfTermination::CompleteWithStop,
                OrfStartKind::Bp1AltStart,
                OrfStrand::Forward,
                OrfStrandClass::CompleteFwdBp1AltStart,
                100,
            ),
            (
                OrfTermination::CompleteWithStop,
                OrfStartKind::CanonicalAtg,
                OrfStrand::Reverse,
                OrfStrandClass::CompleteRevAtg,
                50,
            ),
            (
                OrfTermination::Partial,
                OrfStartKind::CanonicalAtg,
                OrfStrand::Forward,
                OrfStrandClass::PartialFwdAtg,
                30,
            ),
            (
                OrfTermination::CompleteWithStop,
                OrfStartKind::AltStart,
                OrfStrand::Forward,
                OrfStrandClass::CompleteFwdAltStart,
                25,
            ),
            (
                OrfTermination::Partial,
                OrfStartKind::CanonicalAtg,
                OrfStrand::Reverse,
                OrfStrandClass::PartialRevAtg,
                15,
            ),
            (
                OrfTermination::CompleteWithStop,
                OrfStartKind::AltStart,
                OrfStrand::Reverse,
                OrfStrandClass::CompleteRevAltStart,
                10,
            ),
            (
                OrfTermination::Partial,
                OrfStartKind::AltStart,
                OrfStrand::Forward,
                OrfStrandClass::PartialFwdAltStart,
                8,
            ),
            (
                OrfTermination::Partial,
                OrfStartKind::AltStart,
                OrfStrand::Reverse,
                OrfStrandClass::PartialRevAltStart,
                4,
            ),
        ];

        let make_cand = |termination, start_kind, strand| OrfCandidate {
            aa_len: 50,
            termination,
            start_kind,
            frame_rank: if matches!(strand, OrfStrand::Forward) {
                0
            } else {
                3
            },
            start_offset0: 0,
        };

        for w in tiers.windows(2) {
            let (t_hi, s_hi, st_hi, cls_hi, w_hi) = w[0];
            let (t_lo, s_lo, st_lo, cls_lo, w_lo) = w[1];
            assert_eq!(OrfStrandClass::classify(t_hi, s_hi, st_hi), cls_hi);
            assert_eq!(cls_hi.length_weight(), w_hi);
            assert_eq!(OrfStrandClass::classify(t_lo, s_lo, st_lo), cls_lo);
            assert_eq!(cls_lo.length_weight(), w_lo);
            let cand_hi = make_cand(t_hi, s_hi, st_hi);
            let cand_lo = make_cand(t_lo, s_lo, st_lo);
            assert!(cand_hi.is_better_than(cand_lo));
            assert!(!cand_lo.is_better_than(cand_hi));
        }
    }

    #[test]
    fn bp1_complete_fwd_alt_start_beats_shorter_nested_atg() {
        let bp1_alt = OrfCandidate {
            aa_len: 120,
            termination: OrfTermination::CompleteWithStop,
            start_kind: OrfStartKind::Bp1AltStart,
            frame_rank: 0,
            start_offset0: 0,
        };
        let nested_atg = OrfCandidate {
            aa_len: 43,
            termination: OrfTermination::CompleteWithStop,
            start_kind: OrfStartKind::CanonicalAtg,
            frame_rank: 0,
            start_offset0: 77 * 3,
        };
        assert!(bp1_alt.is_better_than(nested_atg));
        assert!(!nested_atg.is_better_than(bp1_alt));
    }

    #[test]
    fn wave14b_strict_frame1_and_fail_closed_longest_orf_contracts() {
        // 1. Valid ATG CDS with optional terminal stop translates cleanly in both modes.
        let valid_cds = format!("ATG{}TAA", "GCTCTG".repeat(15));
        let ok_f1 = translate_strict_frame1_cds(valid_cds.as_bytes(), DnaTranslTable::Standard1)
            .expect("valid frame1 cds");
        assert_eq!(ok_f1.residues.len(), 31);
        assert_eq!(ok_f1.residues[0], Residue::M);
        let ok_lo =
            translate_fail_closed_longest_orf(valid_cds.as_bytes(), DnaTranslTable::Standard1)
                .expect("valid longest_orf cds");
        assert_eq!(ok_lo.residues, ok_f1.residues);

        // 2. Codon-9 premature TAG stop before an internal Met fails closed in BOTH modes.
        let mut gfp_tag = String::from("ATG");
        gfp_tag.push_str(&"GCT".repeat(7)); // codons 2..=8
        gfp_tag.push_str("TAG"); // codon 9 premature stop
        gfp_tag.push_str(&"GGC".repeat(10));
        gfp_tag.push_str("ATG"); // internal downstream Met
        gfp_tag.push_str(&"GCT".repeat(50));
        gfp_tag.push_str("TAA");
        let err_f1 = translate_strict_frame1_cds(gfp_tag.as_bytes(), DnaTranslTable::Standard1)
            .expect_err("frame1 must reject codon-9 TAG");
        assert!(matches!(
            err_f1,
            StrictCdsError::PrematureInternalStopCodon {
                stop_bp1: 25,
                stop_codon_pos1: 9,
                ..
            }
        ));
        let err_lo =
            translate_fail_closed_longest_orf(gfp_tag.as_bytes(), DnaTranslTable::Standard1)
                .expect_err(
                    "longest_orf must reject codon-9 TAG instead of hopping to internal Met",
                );
        assert!(matches!(
            err_lo,
            StrictCdsError::PrematureInternalStopCodon { stop_bp1: 25, .. }
        ));

        // 2b. Codon-9 premature TAG followed by >= 30 bp of stop-free in-frame sense codons and an
        // internal `ATG` with accidental Kozak context (`GACCACATG`, matching GFP Asp76-His77-Met78)
        // must STILL fail closed in LongestOrf (not misclassified as a 5' UTR uORF spacer).
        let mut gfp_kozak_tag = String::from("ATG");
        gfp_kozak_tag.push_str(&"GCT".repeat(7)); // codons 2..=8
        gfp_kozak_tag.push_str("TAG"); // codon 9 premature stop
        gfp_kozak_tag.push_str(&"GCT".repeat(66)); // 198 bp stop-free in-frame sense exon
        gfp_kozak_tag.push_str("GACCAC"); // accidental Kozak-like context (`Asp-His` before `Met78`)
        gfp_kozak_tag.push_str("ATG"); // internal downstream Met78
        gfp_kozak_tag.push_str(&"GCT".repeat(160));
        gfp_kozak_tag.push_str("TAA");
        let err_kozak =
            translate_fail_closed_longest_orf(gfp_kozak_tag.as_bytes(), DnaTranslTable::Standard1)
                .expect_err(
                    "longest_orf must reject bp-1 in-frame codon-9 TAG even with accidental Kozak before internal Met",
                );
        assert!(matches!(
            err_kozak,
            StrictCdsError::PrematureInternalStopCodon {
                stop_bp1: 25,
                stop_codon_pos1: 9,
                ..
            }
        ));

        // 3. Frameshift (len % 3 != 0) & leading UTR missing bp-1 start fail closed in Frame1.
        let fs_err = translate_strict_frame1_cds(b"ATGGCTGCTAA", DnaTranslTable::Standard1)
            .expect_err("non-multiple-of-3 must fail closed");
        assert!(matches!(
            fs_err,
            StrictCdsError::NotMultipleOfThree {
                bp_len: 11,
                remainder: 2
            }
        ));
        let utr_err = translate_strict_frame1_cds(b"CCGATGGCTGCTTAA", DnaTranslTable::Standard1)
            .expect_err("leading UTR without bp-1 ATG must fail closed");
        assert!(matches!(
            utr_err,
            StrictCdsError::MissingStartCodonAtBp1 { .. }
        ));

        // 4. Prokaryotic GTG fails closed under Standard1 with host="e_coli" hint, passes Bacterial11.
        let gtg_cds = format!("GTG{}TAA", "GCT".repeat(25));
        let gtg_std = translate_strict_frame1_cds(gtg_cds.as_bytes(), DnaTranslTable::Standard1)
            .expect_err("GTG under Standard1 must fail closed");
        assert!(matches!(
            gtg_std,
            StrictCdsError::ProkaryoticAltStartUnderStandard1 {
                codon: ProkaryoticAltStartCodon::Gtg,
                bp1: 1
            }
        ));
        assert!(gtg_std.format_message().contains("host=\"e_coli\""));
        let gtg_bac = translate_strict_frame1_cds(gtg_cds.as_bytes(), DnaTranslTable::Bacterial11)
            .expect("GTG under Bacterial11 must succeed");
        assert_eq!(gtg_bac.residues[0], Residue::M);
        assert!(gtg_bac.metadata.alt_start_used);

        // 5. Plasmid-flanked intact ORF with >15bp 5' UTR still succeeds in LongestOrf.
        let plasmid = format!("CCCCCCCCCCCCCCCCCCCC{valid_cds}GGGGGGGGGG");
        let pl_ok =
            translate_fail_closed_longest_orf(plasmid.as_bytes(), DnaTranslTable::Standard1)
                .expect("plasmid-flanked intact ORF must succeed in LongestOrf");
        assert_eq!(pl_ok.residues, ok_f1.residues);
    }
}
