//! Stage-4 Input Validation, Batch Entry, and Suite/DMS Diagnostic Emission
//! (`pvault_audit::diagnostics::input_and_suite`, `INV-AUDIT-WRITEONLY-SINK-1`).
//!
//! Sole translator of Stage-0 FASTA/DNA ingress findings ([`InputValidationFinding`]), Stage-0
//! batch-entry findings ([`BatchValidationFinding`]), and Stage-3/4 batch/DMS suite outcomes
//! ([`BatchDmsDiagOutcome`]) into compile-time disjoint [`AuditConflictDto`] /
//! [`AuditObservationDto`] / [`SkippedCheckDto`] records inside write-only [`DiagnosticSink`]s.

use super::codes::{AuditConflictCode, AuditObservationCode, AuditSkippedCode};
use super::sink::DiagnosticSink;
use crate::chain_eval::ShortCircuitReason;
use crate::dto::{AuditConflictDto, AuditObservationDto};
use crate::fasta_input::{
    AuditInputSyntax, MAX_AUDIT_CHAINS, MAX_AUDIT_RESIDUES, MIN_PROTEIN_AUDIT_PEPTIDE_LEN,
    RawInputAlphabet, RawInputRejectionKind, invalid_sequence_input_reason,
};
use crate::stage0::BatchValidationFinding;
use pvault_core::biophysics::NucleotideLikelihoodEvidence;
use pvault_core::dna::{
    DnaInputMode, DnaReadingFrame, DnaTranslTable, ForwardMissingAtgEvidence,
    PrematureStopTruncation,
};
use pvault_core::epistasis::{
    BatchOutlierKind, BatchVariantStatus, ConstructBatchRankEntry, WindowedDmsReport,
};
use pvault_core::types::ConstructSpan1;

/// Closed 1-byte origin tag distinguishing direct protein FASTA/AA inputs from pre-residue
/// translated DNA ORFs in [`InputValidationFinding`] (`INV-AUDIT-STAGE-SSOT-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SequenceOrigin {
    Protein = 0,
    TranslatedDna = 1,
}

const _: () = assert!(core::mem::size_of::<SequenceOrigin>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SequenceOrigin>>() == 1);

impl SequenceOrigin {
    #[inline]
    fn select<T>(self, dna: T, protein: T) -> T {
        match self {
            Self::TranslatedDna => dna,
            Self::Protein => protein,
        }
    }
}

#[inline]
fn full_chain_span(residues_len: usize) -> Option<ConstructSpan1> {
    ConstructSpan1::from_raw_1based(1, u16::try_from(residues_len).unwrap_or(u16::MAX))
}

#[inline]
fn point_span(pos1: Option<u16>) -> Option<ConstructSpan1> {
    pos1.and_then(|p| ConstructSpan1::from_raw_1based(p, p))
}

/// Closed Stage-0 FASTA / raw-AA / pre-residue DNA ingress finding emitted strictly via
/// `crate::diagnostics::input_and_suite` (`INV-AUDIT-WRITEONLY-SINK-1`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum InputValidationFinding {
    EmptyAuditInput,
    EmptyRecord {
        raw_record_idx: usize,
        header: String,
        syntax: AuditInputSyntax,
    },
    InvalidRawSegment {
        raw_record_idx: usize,
        preview: String,
        rejection: RawInputRejectionKind,
        alphabet: RawInputAlphabet,
    },
    ExplicitDnaRejected {
        raw_record_idx: usize,
        header: String,
        dna_mode: DnaInputMode,
        reason: String,
    },
    DnaPrematureStopTruncation {
        chain_id: u32,
        header: String,
        residues_len: usize,
        trunc: PrematureStopTruncation,
        cds_start_bp1: u32,
        cds_end_bp1: u32,
        frame: DnaReadingFrame,
    },
    DnaReverseStrandOrfSelected {
        chain_id: u32,
        header: String,
        residues_len: usize,
        frame: DnaReadingFrame,
        cds_start_bp1: u32,
        cds_end_bp1: u32,
    },
    DnaAltStartCodonUsed {
        chain_id: u32,
        header: String,
        residues_len: usize,
        start_codon: [u8; 3],
        transl_table: DnaTranslTable,
        cds_start_bp1: u32,
        frame: DnaReadingFrame,
    },
    DnaNoForwardStartCodon {
        chain_id: u32,
        header: String,
        residues_len: usize,
        selected_frame: DnaReadingFrame,
        selected_aa_len: u16,
        evidence: ForwardMissingAtgEvidence,
        transl_table: DnaTranslTable,
    },
    DnaPartialOrfCoverage {
        chain_id: u32,
        header: String,
        residues_len: usize,
        coverage: pvault_core::dna::DnaOrfCoverageSummary,
        cds_start_bp1: u32,
        cds_end_bp1: u32,
        frame: DnaReadingFrame,
        skipped_prokaryotic_alt_start: Option<pvault_core::dna::SkippedProkaryoticAltStart>,
    },
    InternalStopCodons {
        origin: SequenceOrigin,
        chain_id: u32,
        header: String,
        stop_count: usize,
        truncated_pre_stop_len: Option<usize>,
        spans: Vec<ConstructSpan1>,
        positions_label: String,
    },
    ExcessiveAmbiguity {
        origin: SequenceOrigin,
        chain_id: u32,
        header: String,
        residues_len: usize,
        ambiguous_count: usize,
        canonical_count: usize,
        letters_label: Option<String>,
    },
    PartialAmbiguity {
        origin: SequenceOrigin,
        chain_id: u32,
        header: String,
        ambiguous_count: usize,
        spans: Vec<ConstructSpan1>,
        first_raw_pos1: Option<u32>,
        letters_label: Option<String>,
    },
    TooShortPeptide {
        origin: SequenceOrigin,
        chain_id: u32,
        header: String,
        residues_len: usize,
    },
    NucleotideLike {
        chain_id: u32,
        header: String,
        residues_len: usize,
        evidence: NucleotideLikelihoodEvidence,
    },
    CpGMicrosatelliteRepeat {
        chain_id: u32,
        header: String,
        residues_len: usize,
    },
    AlignmentGapsStripped {
        chain_id: u32,
        header: String,
        gap_chars: usize,
    },
    FastaColonSeparatorIgnored {
        chain_id: u32,
        header: String,
        colon_chars: usize,
    },
    NonIupacCharactersStripped {
        chain_id: u32,
        header: String,
        invalid_chars: usize,
        spans: Vec<ConstructSpan1>,
        positions_label: Option<String>,
    },
    FormattingLineNumbersStripped {
        chain_id: u32,
        header: String,
        token_count: usize,
    },
    InternalWhitespaceStripped {
        chain_id: u32,
        header: String,
        whitespace_chars: usize,
    },
    DuplicateChainHeader {
        chain_id: u32,
        first_chain_id: u32,
        header: String,
        dup_len: usize,
        first_len: usize,
    },
    AuditInputTruncated {
        raw_chain_count: usize,
    },
}

impl InputValidationFinding {
    /// Returns `(chain_id_1based, ShortCircuitReason)` iff this finding triggers a Stage-0
    /// per-chain short circuit (`INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`).
    #[inline]
    #[must_use]
    pub(crate) const fn short_circuit_trigger(&self) -> Option<(u32, ShortCircuitReason)> {
        match *self {
            Self::InternalStopCodons {
                chain_id,
                truncated_pre_stop_len: Some(0),
                ..
            } => Some((chain_id, ShortCircuitReason::LeadingInternalStopCodon)),
            Self::ExcessiveAmbiguity { chain_id, .. } => {
                Some((chain_id, ShortCircuitReason::AmbiguousResidueSequence))
            }
            Self::NucleotideLike { chain_id, .. }
            | Self::CpGMicrosatelliteRepeat { chain_id, .. } => {
                Some((chain_id, ShortCircuitReason::NucleotideLikeSequence))
            }
            Self::TooShortPeptide { chain_id, .. } => {
                Some((chain_id, ShortCircuitReason::TooShortPeptide))
            }
            _ => None,
        }
    }
}

enum MaterializedStage0Finding {
    Conflict(AuditConflictDto),
    Observation(AuditObservationDto),
}

fn format_dna_premature_stop_truncation(
    chain_id: u32,
    header: &str,
    residues_len: usize,
    trunc: PrematureStopTruncation,
    cds_span_bp1: (u32, u32),
    frame: DnaReadingFrame,
) -> AuditConflictDto {
    let (cds_start_bp1, cds_end_bp1) = cds_span_bp1;
    // Emit an empty span whenever `longest_orf` shifted to a downstream ORF or the stop codon
    // lies past the truncated translated polypeptide length (`INV-W8-10`).
    let span = if trunc.shifted_to_downstream_orf
        || trunc.stop_codon_pos1 == 0
        || usize::from(trunc.stop_codon_pos1) > residues_len
    {
        None
    } else {
        point_span(Some(trunc.stop_codon_pos1))
    };
    let frame_i8 = frame.as_i8();
    let detail = if trunc.shifted_to_downstream_orf {
        format!(
            "Detected {} upstream premature internal stop codon ('*') in forward coding DNA chain '{header}' (first at bp {}, codon {}); longest_orf shifted downstream to bp {cds_start_bp1}..={cds_end_bp1} (frame {frame_i8:+}) instead of translating from the original start codon.",
            trunc.stop_count, trunc.stop_bp1, trunc.stop_codon_pos1,
        )
    } else {
        format!(
            "Detected premature internal stop codon ('*') in forward coding DNA chain '{header}' at bp {} (codon {}), truncating the translated ORF ({residues_len} aa) before an uninterrupted downstream coding continuation.",
            trunc.stop_bp1, trunc.stop_codon_pos1,
        )
    };
    AuditConflictDto::for_chain_span(chain_id, span, AuditConflictCode::InternalStopCodon, detail)
}

fn format_dna_no_forward_start_codon(
    chain_id: u32,
    header: &str,
    residues_len: usize,
    selected_frame: DnaReadingFrame,
    selected_aa_len: u16,
    evidence: ForwardMissingAtgEvidence,
    transl_table: DnaTranslTable,
) -> AuditConflictDto {
    let lead = core::str::from_utf8(&evidence.leading_codon).unwrap_or("???");
    let fwd_frame = evidence.forward_frame.as_i8();
    let rev_frame = selected_frame.as_i8();
    let hint = if matches!(&evidence.leading_codon, b"GTG" | b"TTG")
        && transl_table == DnaTranslTable::Standard1
    {
        " If this is a prokaryotic GTG/TTG alternative-start CDS, pass `host=\"e_coli\"` (selects NCBI bacterial11); otherwise supply a canonical forward ATG start codon or use `dna_input_mode=\"frame1\"` (CLI/REST/SDK)."
    } else {
        " Supply a canonical forward ATG start codon or use `dna_input_mode=\"frame1\"` (CLI/REST/SDK) if the forward reading frame is an N-terminally truncated CDS."
    };
    AuditConflictDto::for_chain_span(
        chain_id,
        full_chain_span(residues_len),
        AuditConflictCode::NoForwardStartCodon,
        format!(
            "No canonical forward start codon ('ATG') found in DNA chain '{header}' under table '{}'; longest_orf jumped to a shorter antisense ORF on reverse frame {rev_frame:+} ({selected_aa_len} aa) despite an uninterrupted forward frame {fwd_frame:+} coding span of {} aa starting with '{lead}'.{hint}",
            transl_table.as_str(),
            evidence.forward_uninterrupted_aa_len,
        ),
    )
}

fn format_dna_reverse_strand_orf_obs(
    chain_id: u32,
    header: &str,
    residues_len: usize,
    frame: DnaReadingFrame,
    cds_start_bp1: u32,
    cds_end_bp1: u32,
) -> AuditObservationDto {
    let frame_i8 = frame.as_i8();
    AuditObservationDto::for_chain_span(
        chain_id,
        full_chain_span(residues_len),
        AuditObservationCode::ReverseStrandOrfSelected,
        format!(
            "Translated DNA chain '{header}' from reverse-complement reading frame {frame_i8:+} (bp {cds_start_bp1}..={cds_end_bp1}, {residues_len} aa). Verify strand orientation if a forward-strand CDS was intended."
        ),
    )
}

fn format_dna_alt_start_codon_used_obs(
    chain_id: u32,
    header: &str,
    residues_len: usize,
    start_codon: [u8; 3],
    transl_table: DnaTranslTable,
    cds_start_bp1: u32,
    frame: DnaReadingFrame,
) -> AuditObservationDto {
    let codon_str = core::str::from_utf8(&start_codon).unwrap_or("???");
    let frame_i8 = frame.as_i8();
    let span = if residues_len > 0 {
        point_span(Some(1))
    } else {
        None
    };
    AuditObservationDto::for_chain_span(
        chain_id,
        span,
        AuditObservationCode::AltStartCodonUsed,
        format!(
            "Translated DNA chain '{header}' initiated at prokaryotic alternative start codon '{codon_str}' -> Met1 under table '{}' (frame {frame_i8:+}, bp {cds_start_bp1}).",
            transl_table.as_str(),
        ),
    )
}

fn format_internal_stop_codons(
    origin: SequenceOrigin,
    chain_id: u32,
    header: &str,
    stop_count: usize,
    truncated_pre_stop_len: Option<usize>,
    spans: &[ConstructSpan1],
    positions_label: &str,
) -> AuditConflictDto {
    let message = match (origin, truncated_pre_stop_len) {
        (SequenceOrigin::Protein, Some(0)) => format!(
            "Detected {stop_count} internal stop codon ('*') in chain '{header}' at residue position(s) {positions_label}; ribosome translation terminates before residue 1 (0 aa expressed polypeptide)."
        ),
        (SequenceOrigin::Protein, Some(pre_len)) => format!(
            "Detected {stop_count} internal stop codon ('*') in chain '{header}' at residue position(s) {positions_label}; truncated audited polypeptide to the {pre_len}-aa pre-stop translated product before the first '*'."
        ),
        _ => {
            let chain_kind = origin.select("translated DNA chain", "chain");
            format!(
                "Detected {stop_count} internal stop codon ('*') in {chain_kind} '{header}' at residue position(s) {positions_label}; stripped '*' to continue evaluating downstream sequence."
            )
        }
    };
    AuditConflictDto::for_chain(
        chain_id,
        spans.to_vec(),
        AuditConflictCode::InternalStopCodon,
        message,
    )
}

fn format_excessive_ambiguity(
    origin: SequenceOrigin,
    chain_id: u32,
    header: &str,
    counts: (usize, usize, usize),
    letters_label: Option<&str>,
) -> AuditObservationDto {
    let (residues_len, ambiguous_count, canonical_count) = counts;
    let msg = match origin {
        SequenceOrigin::TranslatedDna => format!(
            "Translated DNA chain '{header}' contains excessive ambiguous codons ({ambiguous_count}/{residues_len} X; {canonical_count} canonical amino acid(s)) and cannot be reliably audited."
        ),
        SequenceOrigin::Protein => format!(
            "Chain '{header}' contains excessive ambiguous IUPAC residues ({ambiguous_count}/{residues_len} {}; {canonical_count} canonical amino acid(s)) and cannot be reliably audited for homology or 3D structure.",
            letters_label.unwrap_or("X"),
        ),
    };
    AuditObservationDto::for_chain_span(
        chain_id,
        full_chain_span(residues_len),
        AuditObservationCode::AmbiguousResidueSequence,
        msg,
    )
}

fn format_partial_ambiguity(
    origin: SequenceOrigin,
    chain_id: u32,
    header: &str,
    ambiguous_count: usize,
    spans: &[ConstructSpan1],
    first_raw_pos1: Option<u32>,
    letters_label: Option<&str>,
) -> AuditObservationDto {
    let first_exp = spans.first().map_or(1, ConstructSpan1::start_1based);
    let pos_clause = match first_raw_pos1 {
        Some(raw) if raw != u32::from(first_exp) => {
            format!("first at position {raw}; expressed position {first_exp}")
        }
        Some(raw) => format!("first at position {raw}"),
        None => format!("first at position {first_exp}"),
    };
    let msg = match origin {
        SequenceOrigin::TranslatedDna => format!(
            "Detected {ambiguous_count} ambiguous codon(s) translating to X in chain '{header}' (first at residue {first_exp}); exact molecular weight abstained."
        ),
        SequenceOrigin::Protein => format!(
            "Detected {ambiguous_count} ambiguous IUPAC residue(s) ({}) in chain '{header}' ({pos_clause}); preserved in-place for coordinate alignment, which reduces biophysical and homology accuracy.",
            letters_label.unwrap_or("X"),
        ),
    };
    AuditObservationDto::for_chain(
        chain_id,
        spans.to_vec(),
        AuditObservationCode::AmbiguousResidueDetected,
        msg,
    )
}

fn format_too_short_peptide(
    origin: SequenceOrigin,
    chain_id: u32,
    header: &str,
    residues_len: usize,
) -> AuditObservationDto {
    let subject = origin.select("Translated DNA chain", "Chain");
    AuditObservationDto::for_chain_span(
        chain_id,
        full_chain_span(residues_len),
        AuditObservationCode::TooShortPeptide,
        format!(
            "{subject} '{header}' is an ultra-short peptide ({residues_len} aa < {MIN_PROTEIN_AUDIT_PEPTIDE_LEN} aa minimum); globular folding, topology, hydropathy, isoelectric buffer, and homology audits skipped."
        ),
    )
}

fn format_empty_record(
    raw_record_idx: usize,
    header: &str,
    syntax: AuditInputSyntax,
) -> AuditConflictDto {
    let kind = match syntax {
        AuditInputSyntax::Fasta => "FASTA record",
        AuditInputSyntax::RawColonDelimited => "Input segment",
    };
    AuditConflictDto::for_complex(
        AuditConflictCode::EmptySequence,
        format!(
            "{kind} #{} ('{header}') contains zero canonical amino acid residues.",
            raw_record_idx + 1
        ),
    )
}

fn format_invalid_raw_segment(
    raw_record_idx: usize,
    preview: &str,
    rejection: RawInputRejectionKind,
    alphabet: RawInputAlphabet,
) -> AuditConflictDto {
    let reason = invalid_sequence_input_reason(rejection, alphabet);
    AuditConflictDto::for_complex(
        AuditConflictCode::InvalidSequenceInput,
        format!(
            "Input segment #{} ('{preview}') {reason}.",
            raw_record_idx + 1
        ),
    )
}

fn format_nucleotide_like_conflict(
    chain_id: u32,
    header: &str,
    residues_len: usize,
    evidence: NucleotideLikelihoodEvidence,
) -> AuditConflictDto {
    AuditConflictDto::for_chain_span(
        chain_id,
        full_chain_span(residues_len),
        AuditConflictCode::NucleotideLikeSequence,
        format!(
            "Chain '{header}' appears to be an untranslated DNA/RNA sequence ({}/{residues_len} A/C/G/T/U/N bases, H = {:.2} bits, NT-vs-AA LLR = +{:.1} bits).",
            evidence.nt_count, evidence.entropy_bits, evidence.llr_bits
        ),
    )
}

fn format_cpg_microsatellite_conflict(
    chain_id: u32,
    header: &str,
    residues_len: usize,
) -> AuditConflictDto {
    AuditConflictDto::for_chain_span(
        chain_id,
        full_chain_span(residues_len),
        AuditConflictCode::NucleotideLikeSequence,
        format!(
            "Chain '{header}' is a pure 2-base C/G nucleotide repeat ({residues_len}/{residues_len} C/G characters; non-protein CpG/GC microsatellite) and cannot be audited as a Cys/Gly protein."
        ),
    )
}

fn format_duplicate_chain_header_obs(
    chain_id: u32,
    first_chain_id: u32,
    header: &str,
    dup_len: usize,
    first_len: usize,
) -> AuditObservationDto {
    AuditObservationDto::for_chain(
        chain_id,
        Vec::new(),
        AuditObservationCode::DuplicateChainHeader,
        format!(
            "Duplicate FASTA header '{header}' on chain #{chain_id} ({dup_len} aa) conflicts with non-identical chain #{first_chain_id} ({first_len} aa)."
        ),
    )
}

fn format_audit_input_truncated_obs(raw_chain_count: usize) -> AuditObservationDto {
    AuditObservationDto::for_complex(
        AuditObservationCode::AuditInputTruncatedWarn,
        format!(
            "Audit input exceeded ceiling ({raw_chain_count} chain(s) submitted; capped at {MAX_AUDIT_CHAINS} chains and {MAX_AUDIT_RESIDUES} total aa)."
        ),
    )
}

fn format_non_iupac_stripped_obs(
    chain_id: u32,
    header: &str,
    invalid_chars: usize,
    spans: &[ConstructSpan1],
    positions_label: Option<&str>,
) -> AuditObservationDto {
    let msg = match positions_label {
        Some(lbl) if !lbl.is_empty() && !spans.is_empty() => format!(
            "Ignored {invalid_chars} non-canonical character(s) in chain '{header}' at raw input position(s) {lbl} (spans mark expressed-sequence anchor(s))."
        ),
        Some(lbl) if !lbl.is_empty() => format!(
            "Ignored {invalid_chars} non-canonical character(s) in chain '{header}' at raw input position(s) {lbl}."
        ),
        _ => format!("Ignored {invalid_chars} non-canonical character(s) in chain '{header}'."),
    };
    AuditObservationDto::for_chain(
        chain_id,
        spans.to_vec(),
        AuditObservationCode::NonIupacCharactersStripped,
        msg,
    )
}

fn format_dna_input_conflict(finding: &InputValidationFinding) -> Option<AuditConflictDto> {
    match finding {
        InputValidationFinding::ExplicitDnaRejected {
            raw_record_idx,
            header,
            dna_mode,
            reason,
        } => Some(AuditConflictDto::for_complex(
            AuditConflictCode::InvalidSequenceInput,
            format!(
                "Explicit DNA input mode ('{}') rejected input segment #{} ('{header}'): {reason}",
                dna_mode.as_str(),
                raw_record_idx + 1
            ),
        )),
        InputValidationFinding::DnaPrematureStopTruncation {
            chain_id,
            header,
            residues_len,
            trunc,
            cds_start_bp1,
            cds_end_bp1,
            frame,
        } => Some(format_dna_premature_stop_truncation(
            *chain_id,
            header,
            *residues_len,
            *trunc,
            (*cds_start_bp1, *cds_end_bp1),
            *frame,
        )),
        InputValidationFinding::DnaNoForwardStartCodon {
            chain_id,
            header,
            residues_len,
            selected_frame,
            selected_aa_len,
            evidence,
            transl_table,
        } => Some(format_dna_no_forward_start_codon(
            *chain_id,
            header,
            *residues_len,
            *selected_frame,
            *selected_aa_len,
            *evidence,
            *transl_table,
        )),
        _ => None,
    }
}

fn format_input_validation_conflict(finding: &InputValidationFinding) -> Option<AuditConflictDto> {
    if let Some(dna_conflict) = format_dna_input_conflict(finding) {
        return Some(dna_conflict);
    }
    match finding {
        InputValidationFinding::EmptyAuditInput => Some(AuditConflictDto::for_complex(
            AuditConflictCode::EmptySequence,
            "No amino acid sequence provided for construct audit.".to_owned(),
        )),
        InputValidationFinding::EmptyRecord {
            raw_record_idx,
            header,
            syntax,
        } => Some(format_empty_record(*raw_record_idx, header, *syntax)),
        InputValidationFinding::InvalidRawSegment {
            raw_record_idx,
            preview,
            rejection,
            alphabet,
        } => Some(format_invalid_raw_segment(
            *raw_record_idx,
            preview,
            *rejection,
            *alphabet,
        )),
        InputValidationFinding::InternalStopCodons {
            origin,
            chain_id,
            header,
            stop_count,
            truncated_pre_stop_len,
            spans,
            positions_label,
        } => Some(format_internal_stop_codons(
            *origin,
            *chain_id,
            header,
            *stop_count,
            *truncated_pre_stop_len,
            spans,
            positions_label,
        )),
        InputValidationFinding::NucleotideLike {
            chain_id,
            header,
            residues_len,
            evidence,
        } => Some(format_nucleotide_like_conflict(
            *chain_id,
            header,
            *residues_len,
            *evidence,
        )),
        InputValidationFinding::CpGMicrosatelliteRepeat {
            chain_id,
            header,
            residues_len,
        } => Some(format_cpg_microsatellite_conflict(
            *chain_id,
            header,
            *residues_len,
        )),
        _ => None,
    }
}

fn format_sanitization_notice_obs(
    chain_id: u32,
    code: AuditObservationCode,
    message: String,
) -> AuditObservationDto {
    AuditObservationDto::for_chain(chain_id, Vec::new(), code, message)
}

fn format_ambiguity_or_length_obs(finding: &InputValidationFinding) -> Option<AuditObservationDto> {
    match finding {
        InputValidationFinding::ExcessiveAmbiguity {
            origin,
            chain_id,
            header,
            residues_len,
            ambiguous_count,
            canonical_count,
            letters_label,
        } => Some(format_excessive_ambiguity(
            *origin,
            *chain_id,
            header,
            (*residues_len, *ambiguous_count, *canonical_count),
            letters_label.as_deref(),
        )),
        InputValidationFinding::PartialAmbiguity {
            origin,
            chain_id,
            header,
            ambiguous_count,
            spans,
            first_raw_pos1,
            letters_label,
        } => Some(format_partial_ambiguity(
            *origin,
            *chain_id,
            header,
            *ambiguous_count,
            spans,
            *first_raw_pos1,
            letters_label.as_deref(),
        )),
        InputValidationFinding::TooShortPeptide {
            origin,
            chain_id,
            header,
            residues_len,
        } => Some(format_too_short_peptide(
            *origin,
            *chain_id,
            header,
            *residues_len,
        )),
        _ => None,
    }
}

fn format_dna_input_observation(finding: &InputValidationFinding) -> Option<AuditObservationDto> {
    match finding {
        InputValidationFinding::DnaReverseStrandOrfSelected {
            chain_id,
            header,
            residues_len,
            frame,
            cds_start_bp1,
            cds_end_bp1,
        } => Some(format_dna_reverse_strand_orf_obs(
            *chain_id,
            header,
            *residues_len,
            *frame,
            *cds_start_bp1,
            *cds_end_bp1,
        )),
        InputValidationFinding::DnaAltStartCodonUsed {
            chain_id,
            header,
            residues_len,
            start_codon,
            transl_table,
            cds_start_bp1,
            frame,
        } => Some(format_dna_alt_start_codon_used_obs(
            *chain_id,
            header,
            *residues_len,
            *start_codon,
            *transl_table,
            *cds_start_bp1,
            *frame,
        )),
        InputValidationFinding::DnaPartialOrfCoverage {
            chain_id,
            header,
            residues_len,
            coverage,
            cds_start_bp1,
            cds_end_bp1,
            frame,
            skipped_prokaryotic_alt_start,
        } => {
            let upstream_clause = if coverage.has_significant_5p_truncation() {
                format!(
                    " ({} bp discarded 5'-upstream before the selected start codon)",
                    coverage.upstream_5p_bp,
                )
            } else {
                String::new()
            };
            let alt_start_clause = skipped_prokaryotic_alt_start.map_or_else(String::new, |alt| {
                format!(
                    " An in-frame prokaryotic alternative start codon ({} at bp {}) was skipped upstream under translation table 1 (standard1); pass host=\"e_coli\" (table 11) if this is a prokaryotic coding sequence.",
                    alt.codon.as_str(),
                    alt.bp1,
                )
            });
            Some(AuditObservationDto::for_chain(
                *chain_id,
                Vec::new(),
                AuditObservationCode::PartialDnaOrfCoverage,
                format!(
                    "Translated longest ORF for DNA chain '{header}' ({residues_len} aa, frame {:+}, bp {cds_start_bp1}..={cds_end_bp1}) retained only {}/{} bp ({}% coverage; {}% discarded){upstream_clause}; verify for a frameshift insertion/deletion, skipped upstream start codon, or unannotated flanking plasmid/UTR sequence.{alt_start_clause}",
                    frame.as_i8(),
                    coverage.cds_bp_len,
                    coverage.input_dna_bp,
                    coverage.retained_pct,
                    coverage.discarded_pct,
                ),
            ))
        }
        _ => None,
    }
}

fn format_input_validation_observation(
    finding: &InputValidationFinding,
) -> Option<AuditObservationDto> {
    if let Some(obs) =
        format_ambiguity_or_length_obs(finding).or_else(|| format_dna_input_observation(finding))
    {
        return Some(obs);
    }
    match finding {
        InputValidationFinding::AlignmentGapsStripped {
            chain_id,
            header,
            gap_chars,
        } => Some(format_sanitization_notice_obs(
            *chain_id,
            AuditObservationCode::AlignmentGapsStripped,
            format!(
                "Stripped {gap_chars} alignment gap character(s) ('-'/'.') from chain '{header}' prior to construct evaluation."
            ),
        )),
        InputValidationFinding::FastaColonSeparatorIgnored {
            chain_id,
            header,
            colon_chars,
        } => Some(format_sanitization_notice_obs(
            *chain_id,
            AuditObservationCode::FastaColonSeparatorIgnored,
            format!(
                "Ignored {colon_chars} ':' character(s) inside FASTA chain '{header}'; ':' only splits chains in raw non-FASTA mode, so flanking residues were concatenated into one chain."
            ),
        )),
        InputValidationFinding::NonIupacCharactersStripped {
            chain_id,
            header,
            invalid_chars,
            spans,
            positions_label,
        } => Some(format_non_iupac_stripped_obs(
            *chain_id,
            header,
            *invalid_chars,
            spans,
            positions_label.as_deref(),
        )),
        InputValidationFinding::FormattingLineNumbersStripped {
            chain_id,
            header,
            token_count,
        } => Some(format_sanitization_notice_obs(
            *chain_id,
            AuditObservationCode::NonIupacCharactersStripped,
            format!(
                "Stripped {token_count} GenBank/UniProt sequence-numbering token(s) from chain '{header}' prior to construct evaluation."
            ),
        )),
        InputValidationFinding::InternalWhitespaceStripped {
            chain_id,
            header,
            whitespace_chars,
        } => Some(format_sanitization_notice_obs(
            *chain_id,
            AuditObservationCode::InternalWhitespaceStripped,
            format!(
                "Stripped {whitespace_chars} internal whitespace character(s) (spaces/tabs inside sequence lines) from chain '{header}' prior to construct evaluation; verify that no residues were accidentally split or omitted."
            ),
        )),
        InputValidationFinding::DuplicateChainHeader {
            chain_id,
            first_chain_id,
            header,
            dup_len,
            first_len,
        } => Some(format_duplicate_chain_header_obs(
            *chain_id,
            *first_chain_id,
            header,
            *dup_len,
            *first_len,
        )),
        InputValidationFinding::AuditInputTruncated { raw_chain_count } => {
            Some(format_audit_input_truncated_obs(*raw_chain_count))
        }
        _ => None,
    }
}

fn format_input_validation_finding(finding: &InputValidationFinding) -> MaterializedStage0Finding {
    match finding {
        InputValidationFinding::EmptyAuditInput
        | InputValidationFinding::EmptyRecord { .. }
        | InputValidationFinding::InvalidRawSegment { .. }
        | InputValidationFinding::ExplicitDnaRejected { .. }
        | InputValidationFinding::DnaPrematureStopTruncation { .. }
        | InputValidationFinding::DnaNoForwardStartCodon { .. }
        | InputValidationFinding::InternalStopCodons { .. }
        | InputValidationFinding::NucleotideLike { .. }
        | InputValidationFinding::CpGMicrosatelliteRepeat { .. } => {
            if let Some(conflict) = format_input_validation_conflict(finding) {
                MaterializedStage0Finding::Conflict(conflict)
            } else {
                unreachable!("conflict variant handled above")
            }
        }
        InputValidationFinding::ExcessiveAmbiguity { .. }
        | InputValidationFinding::PartialAmbiguity { .. }
        | InputValidationFinding::TooShortPeptide { .. }
        | InputValidationFinding::DnaReverseStrandOrfSelected { .. }
        | InputValidationFinding::DnaAltStartCodonUsed { .. }
        | InputValidationFinding::DnaPartialOrfCoverage { .. }
        | InputValidationFinding::AlignmentGapsStripped { .. }
        | InputValidationFinding::FastaColonSeparatorIgnored { .. }
        | InputValidationFinding::NonIupacCharactersStripped { .. }
        | InputValidationFinding::FormattingLineNumbersStripped { .. }
        | InputValidationFinding::InternalWhitespaceStripped { .. }
        | InputValidationFinding::DuplicateChainHeader { .. }
        | InputValidationFinding::AuditInputTruncated { .. } => {
            if let Some(obs) = format_input_validation_observation(finding) {
                MaterializedStage0Finding::Observation(obs)
            } else {
                unreachable!("observation variant handled above")
            }
        }
    }
}

/// Materializes public `(conflicts, observations)` lists for `TolerantParsedChains` strictly inside
/// `crate::diagnostics::input_and_suite` (`INV-AUDIT-WRITEONLY-SINK-1`).
#[must_use]
pub(crate) fn materialize_input_validation_findings(
    findings: &[InputValidationFinding],
) -> (Vec<AuditConflictDto>, Vec<AuditObservationDto>) {
    let mut conflicts = Vec::new();
    let mut observations = Vec::new();
    for finding in findings {
        match format_input_validation_finding(finding) {
            MaterializedStage0Finding::Conflict(c) => conflicts.push(c),
            MaterializedStage0Finding::Observation(o) => observations.push(o),
        }
    }
    (conflicts, observations)
}

/// Emits pre-materialized Stage-0 input validation conflicts and observations directly into `sink`.
pub(crate) fn emit_prematerialized_input_findings(
    conflicts: &[AuditConflictDto],
    observations: &[AuditObservationDto],
    sink: &mut DiagnosticSink,
) {
    for c in conflicts {
        sink.emit_conflict(c.clone());
    }
    for o in observations {
        sink.emit_observation(o.clone());
    }
}

/// Emits Stage-0 [`BatchValidationFinding`] items into `sink`.
pub(crate) fn emit_batch_validation_findings(
    findings: &[BatchValidationFinding],
    sink: &mut DiagnosticSink,
) {
    for finding in findings {
        match finding {
            BatchValidationFinding::InvalidEntry {
                label,
                idx,
                rejection,
            } => {
                let reason = invalid_sequence_input_reason(*rejection, RawInputAlphabet::Protein);
                sink.emit_conflict(AuditConflictDto::for_complex(
                    AuditConflictCode::InvalidSequenceInput,
                    format!(
                        "Batch entry '{label}' (index {idx}) {reason} and was classified as an INVALID_SEQUENCE_INPUT outlier."
                    ),
                ));
            }
            BatchValidationFinding::EmptyEntry { label, idx } => {
                sink.emit_conflict(AuditConflictDto::for_complex(
                    AuditConflictCode::EmptySequence,
                    format!(
                        "Batch entry '{label}' (index {idx}) contains 0 valid amino-acid residues and was classified as an EMPTY_SEQUENCE outlier."
                    ),
                ));
            }
        }
    }
}

/// Closed origin classification for [`BatchDmsDiagOutcome::DmsWindowUnaligned`]
/// (`INV-P2-2-ORPHAN-DMS-NO-SILENT-PASS-1`).
#[derive(Clone, Debug)]
pub(crate) enum DmsWindowUnalignedOrigin {
    /// Requested span mapped 0 aligned columns against a matched cluster or `.p3d` template
    /// (e.g. inside an unaligned terminal tag, signal peptide, or insertion).
    SpanOutsideAlignedCore,
    /// Construct is an orphan / unaligned de novo sequence with neither a homologous multi-sequence
    /// cluster nor an admitted `.p3d` structural template in the active vault.
    OrphanNoHomologOrTemplate { reason: String },
    /// Construct is an MSA orphan that resolved an admitted `.p3d` structural template
    /// (`surface_audit.is_some()`), yet standalone `PVVEP07` 3D DMS scoring was unavailable
    /// (missing `.pvvep` weights, template `> 2,048 aa`, or backbone overlay abstention).
    OrphanVep3dUnavailable { reason: String },
}

/// Closed Stage-3/4 batch & windowed DMS suite diagnostic outcome (`INV-AUDIT-WRITEONLY-SINK-1`).
#[derive(Clone, Debug)]
pub(crate) enum BatchDmsDiagOutcome {
    BatchRankingSkipped {
        chain_id: Option<u32>,
        reason: String,
    },
    DmsSkipped {
        chain_id: Option<u32>,
        reason: String,
    },
    DmsWindowUnaligned {
        chain_id: Option<u32>,
        span: ConstructSpan1,
        origin: DmsWindowUnalignedOrigin,
    },
    DmsWindowAllLockedOrUnscoreable {
        chain_id: Option<u32>,
        span: ConstructSpan1,
        window_cols: u16,
        locked_columns_count: u16,
        mutable_columns_count: u16,
    },
}

impl BatchDmsDiagOutcome {
    #[must_use]
    pub(crate) fn from_dms_report(
        chain_id: Option<u32>,
        span: ConstructSpan1,
        dms: &WindowedDmsReport,
    ) -> Option<Self> {
        if dms.window_cols == 0 {
            Some(Self::DmsWindowUnaligned {
                chain_id,
                span,
                origin: DmsWindowUnalignedOrigin::SpanOutsideAlignedCore,
            })
        } else if dms.evaluated_single_mutants == 0 {
            Some(Self::DmsWindowAllLockedOrUnscoreable {
                chain_id,
                span,
                window_cols: dms.window_cols,
                locked_columns_count: dms.locked_columns_count,
                mutable_columns_count: dms.mutable_columns_count,
            })
        } else {
            None
        }
    }
}

fn emit_dms_window_unaligned_obs(
    chain_id: Option<u32>,
    span: ConstructSpan1,
    origin: &DmsWindowUnalignedOrigin,
    sink: &mut DiagnosticSink,
) {
    let msg = match origin {
        DmsWindowUnalignedOrigin::SpanOutsideAlignedCore => format!(
            "Windowed in-silico DMS ({}..={}) mapped 0 aligned centroid columns (requested span lies inside an unaligned terminal tag, signal peptide, or insertion); 0 single mutants evaluated.",
            span.start_1based(),
            span.end_1based()
        ),
        DmsWindowUnalignedOrigin::OrphanNoHomologOrTemplate { reason } => format!(
            "Windowed in-silico DMS ({}..={}) mapped 0 aligned columns because {reason} and no admitted 3D structure template is available; 0 single mutants evaluated.",
            span.start_1based(),
            span.end_1based()
        ),
        DmsWindowUnalignedOrigin::OrphanVep3dUnavailable { reason } => format!(
            "Windowed in-silico DMS ({}..={}) could not score any column because {reason} and PVVEP07 3D scoring was unavailable for the admitted 3D template (missing .pvvep weights, template > 2,048 aa, or backbone alignment abstention); 0 single mutants evaluated.",
            span.start_1based(),
            span.end_1based()
        ),
    };
    let spans = chain_id.map_or_else(Vec::new, |_| vec![span]);
    sink.emit_observation(AuditObservationDto::for_scope(
        chain_id,
        spans,
        AuditObservationCode::DmsWindowUnaligned,
        msg,
    ));
}

/// Emits Stage-3/4 batch and windowed DMS suite outcomes directly into `sink`.
pub(crate) fn emit_batch_dms_diag_outcomes(
    outcomes: &[BatchDmsDiagOutcome],
    sink: &mut DiagnosticSink,
) {
    for outcome in outcomes {
        match outcome {
            BatchDmsDiagOutcome::BatchRankingSkipped { chain_id, reason } => {
                sink.emit_skipped_scoped(*chain_id, AuditSkippedCode::BatchRankingSkipped, reason);
            }
            BatchDmsDiagOutcome::DmsSkipped { chain_id, reason } => {
                sink.emit_skipped_scoped(*chain_id, AuditSkippedCode::DmsSkipped, reason);
            }
            BatchDmsDiagOutcome::DmsWindowUnaligned {
                chain_id,
                span,
                origin,
            } => emit_dms_window_unaligned_obs(*chain_id, *span, origin, sink),
            BatchDmsDiagOutcome::DmsWindowAllLockedOrUnscoreable {
                chain_id,
                span,
                window_cols,
                locked_columns_count,
                mutable_columns_count,
            } => {
                let msg = if *locked_columns_count > 0 && *mutable_columns_count == 0 {
                    format!(
                        "Windowed in-silico DMS ({}..={}) evaluated 0 single mutants: all {window_cols} aligned column(s) in the requested window are locked/ultraconserved or cofactor-protected ({locked_columns_count}/{window_cols} locked).",
                        span.start_1based(),
                        span.end_1based()
                    )
                } else {
                    format!(
                        "Windowed in-silico DMS ({}..={}) evaluated 0 scoreable single mutants across {window_cols} aligned window column(s).",
                        span.start_1based(),
                        span.end_1based()
                    )
                };
                sink.emit_skipped_scoped(*chain_id, AuditSkippedCode::DmsSkipped, msg);
            }
        }
    }
}

/// Emits `BATCH_HETEROGENEOUS_FAMILIES_WARN` whenever `>= 1` non-empty unaligned protein or
/// nucleotide-like outlier is present (`INV-BATCH-OUTLIER-WARN-3`, `INV-AUDIT-WRITEONLY-SINK-1`).
pub(crate) fn emit_batch_heterogeneous_families_obs(
    entries: &[ConstructBatchRankEntry],
    sink: &mut DiagnosticSink,
) {
    let outlier_count = entries
        .iter()
        .filter(|e| {
            matches!(
                e.status,
                BatchVariantStatus::Outlier(
                    BatchOutlierKind::UnalignedOutlier | BatchOutlierKind::NucleotideLike
                )
            )
        })
        .count();
    if outlier_count >= 1 {
        sink.emit_observation(AuditObservationDto::for_complex(
            AuditObservationCode::BatchHeterogeneousFamiliesWarn,
            format!(
                "Batch ranking (`construct_seqs`) flagged {outlier_count}/{} entries as unaligned outliers; `construct_seqs` ranks single-family variant panels against the seeded cluster rather than heterogeneous multi-family protein panels.",
                entries.len()
            ),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deduplicated_input_formatters_preserve_exact_dna_and_protein_wire_copy() {
        let stop_spans = vec![
            ConstructSpan1::from_raw_1based(12, 12).expect("s1"),
            ConstructSpan1::from_raw_1based(34, 34).expect("s2"),
        ];
        let MaterializedStage0Finding::Conflict(stop_dna) =
            format_input_validation_finding(&InputValidationFinding::InternalStopCodons {
                origin: SequenceOrigin::TranslatedDna,
                chain_id: 1,
                header: "orf1".to_owned(),
                stop_count: 2,
                spans: stop_spans.clone(),
                positions_label: "12, 34".to_owned(),
                truncated_pre_stop_len: None,
            })
        else {
            panic!("expected conflict");
        };
        assert_eq!(stop_dna.code, AuditConflictCode::InternalStopCodon);
        assert_eq!(stop_dna.spans, stop_spans);
        assert_eq!(
            stop_dna.message,
            "Detected 2 internal stop codon ('*') in translated DNA chain 'orf1' at residue position(s) 12, 34; stripped '*' to continue evaluating downstream sequence."
        );

        let MaterializedStage0Finding::Observation(short_prot) =
            format_input_validation_finding(&InputValidationFinding::TooShortPeptide {
                origin: SequenceOrigin::Protein,
                chain_id: 2,
                header: "pep".to_owned(),
                residues_len: 7,
            })
        else {
            panic!("expected observation");
        };
        assert_eq!(short_prot.code, AuditObservationCode::TooShortPeptide);
        assert_eq!(
            short_prot.spans,
            vec![ConstructSpan1::from_raw_1based(1, 7).expect("span")]
        );
        assert_eq!(
            short_prot.message,
            "Chain 'pep' is an ultra-short peptide (7 aa < 10 aa minimum); globular folding, topology, hydropathy, isoelectric buffer, and homology audits skipped."
        );

        let ambig_span = ConstructSpan1::from_raw_1based(5, 5).expect("span");
        let MaterializedStage0Finding::Observation(ambig_dna) =
            format_input_validation_finding(&InputValidationFinding::PartialAmbiguity {
                origin: SequenceOrigin::TranslatedDna,
                chain_id: 3,
                header: "cds".to_owned(),
                ambiguous_count: 1,
                spans: vec![ambig_span],
                first_raw_pos1: Some(5),
                letters_label: None,
            })
        else {
            panic!("expected observation");
        };
        assert_eq!(
            ambig_dna.code,
            AuditObservationCode::AmbiguousResidueDetected
        );
        assert_eq!(ambig_dna.spans, vec![ambig_span]);
    }
}
