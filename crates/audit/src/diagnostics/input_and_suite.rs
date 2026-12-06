//! Stage-4 Input Validation, Batch Entry, and Suite/DMS Diagnostic Emission
//! (`pvault_audit::diagnostics::input_and_suite`, `INV-AUDIT-WRITEONLY-SINK-1`).
//!
//! Sole translator of Stage-0 FASTA/DNA ingress findings ([`InputValidationFinding`]), Stage-0
//! batch-entry findings ([`BatchValidationFinding`]), and Stage-3/4 batch/DMS suite outcomes
//! ([`BatchDmsDiagOutcome`]) into write-only [`DiagnosticSink`] emissions.

use super::codes::{AuditIssueCode, AuditSkippedCode};
use super::sink::DiagnosticSink;
use crate::chain_eval::ShortCircuitReason;
use crate::dto::{AuditIssueDto, AuditIssueSeverity};
use crate::fasta_input::{
    AuditInputSyntax, MAX_AUDIT_CHAINS, MAX_AUDIT_RESIDUES, MIN_PROTEIN_AUDIT_PEPTIDE_LEN,
    RawInputAlphabet, RawInputRejectionKind, invalid_sequence_input_reason_and_remediation,
};
use crate::stage0::BatchValidationFinding;
use pvault_core::biophysics::NucleotideLikelihoodEvidence;
use pvault_core::dna::{DnaInputMode, PrematureStopTruncation};
use pvault_core::epistasis::{
    BatchOutlierKind, BatchVariantStatus, ConstructBatchRankEntry, WindowedDmsReport,
};
use pvault_core::types::ConstructSpan1;

const EXPLICIT_DMS_UNALIGNED_REMEDIATION: &str = "Shift scan_mutagenesis_span onto the aligned mature domain core (see cleavage_profile.mature_span or domains[]).";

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

#[derive(Copy, Clone)]
struct ChainIssueHeader {
    chain_id: u32,
    severity: AuditIssueSeverity,
    span: Option<ConstructSpan1>,
    code: AuditIssueCode,
}

impl ChainIssueHeader {
    #[inline]
    fn with_copy(self, message: String, remediation: impl Into<String>) -> AuditIssueDto {
        AuditIssueDto::for_chain(self.chain_id, self.severity, self.span, self.code, message)
            .with_remediation(remediation)
    }
}

#[inline]
fn complex_issue(
    severity: AuditIssueSeverity,
    code: AuditIssueCode,
    message: String,
    remediation: impl Into<String>,
) -> AuditIssueDto {
    AuditIssueDto::for_complex(severity, code, message).with_remediation(remediation)
}

/// Closed cardinality ADT for Stage-0 ceiling truncation remediation (`INV-AUDIT-ADT-TRUST-7`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ComplexCardinality {
    Monomer,
    Multimer { total_chains: usize },
}

impl ComplexCardinality {
    #[inline]
    #[must_use]
    const fn truncation_remediation(self) -> &'static str {
        match self {
            Self::Monomer => {
                "Trim or split the sequence into domain-sized constructs of <= 16,384 aa."
            }
            Self::Multimer { .. } => {
                "Split giant hetero-oligomeric assemblies into sub-complexes of <= 16 chains and <= 16,384 aa."
            }
        }
    }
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
        remediation: &'static str,
    },
    DnaPrematureStopTruncation {
        chain_id: u32,
        header: String,
        residues_len: usize,
        trunc: PrematureStopTruncation,
        cds_start_bp1: u32,
        cds_end_bp1: u32,
        frame: i8,
    },
    InternalStopCodons {
        origin: SequenceOrigin,
        chain_id: u32,
        header: String,
        stop_count: usize,
        first_pos1: Option<u16>,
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
        first_pos1: Option<u16>,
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
        first_pos1: Option<u16>,
        positions_label: Option<String>,
    },
    FormattingLineNumbersStripped {
        chain_id: u32,
        header: String,
        token_count: usize,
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

fn format_dna_premature_stop_truncation(
    chain_id: u32,
    header: &str,
    residues_len: usize,
    trunc: PrematureStopTruncation,
    cds_span_bp1: (u32, u32),
    frame: i8,
) -> AuditIssueDto {
    let (cds_start_bp1, cds_end_bp1) = cds_span_bp1;
    let span_pos1 = trunc
        .stop_codon_pos1
        .clamp(1, u16::try_from(residues_len.max(1)).unwrap_or(u16::MAX));
    let detail = if trunc.shifted_to_downstream_orf {
        format!(
            "Detected {} upstream premature internal stop codon ('*') in forward coding DNA chain '{header}' (first at bp {}, codon {}); longest_orf shifted downstream to bp {cds_start_bp1}..={cds_end_bp1} (frame {frame:+}) instead of translating from the original start codon.",
            trunc.stop_count, trunc.stop_bp1, trunc.stop_codon_pos1,
        )
    } else {
        format!(
            "Detected premature internal stop codon ('*') in forward coding DNA chain '{header}' at bp {} (codon {}), truncating the translated ORF ({residues_len} aa) before an uninterrupted downstream coding continuation.",
            trunc.stop_bp1, trunc.stop_codon_pos1,
        )
    };
    ChainIssueHeader {
        chain_id,
        severity: AuditIssueSeverity::Warning,
        span: point_span(Some(span_pos1)),
        code: AuditIssueCode::InternalStopCodon,
    }
    .with_copy(
        detail,
        "Inspect the premature stop codon for nonsense/frameshift mutations, repair the coding sequence, or inspect all in-frame stops via CLI/REST frame1 mode.",
    )
}

fn format_internal_stop_codons(
    origin: SequenceOrigin,
    chain_id: u32,
    header: &str,
    stop_count: usize,
    first_pos1: Option<u16>,
    positions_label: &str,
) -> AuditIssueDto {
    let (chain_kind, remediation) = origin.select(
        (
            "translated DNA chain",
            "Remove internal stop codons (premature translation termination / frameshift) or switch to Longest ORF mode.",
        ),
        (
            "chain",
            "Remove internal stop codons (premature translation termination / frameshift) or split multi-ORF inputs into separate chains.",
        ),
    );
    ChainIssueHeader {
        chain_id,
        severity: AuditIssueSeverity::Error,
        span: point_span(first_pos1),
        code: AuditIssueCode::InternalStopCodon,
    }
    .with_copy(
        format!(
            "Detected {stop_count} internal stop codon ('*') in {chain_kind} '{header}' at residue position(s) {positions_label}; stripped '*' to continue evaluating downstream sequence."
        ),
        remediation,
    )
}

fn format_excessive_ambiguity(
    origin: SequenceOrigin,
    chain_id: u32,
    header: &str,
    counts: (usize, usize, usize),
    letters_label: Option<&str>,
) -> AuditIssueDto {
    let (residues_len, ambiguous_count, canonical_count) = counts;
    let (msg, remediation) = match origin {
        SequenceOrigin::TranslatedDna => (
            format!(
                "Translated DNA chain '{header}' contains excessive ambiguous codons ({ambiguous_count}/{residues_len} X; {canonical_count} canonical amino acid(s)) and cannot be reliably audited."
            ),
            "Resolve ambiguous IUPAC bases (N/R/Y/...) in the coding DNA before auditing.",
        ),
        SequenceOrigin::Protein => (
            format!(
                "Chain '{header}' contains excessive ambiguous IUPAC residues ({ambiguous_count}/{residues_len} {}; {canonical_count} canonical amino acid(s)) and cannot be reliably audited for homology or 3D structure.",
                letters_label.unwrap_or("X"),
            ),
            "Provide a resolved protein sequence with <= 50% ambiguous residues and at least 15 canonical amino acids.",
        ),
    };
    ChainIssueHeader {
        chain_id,
        severity: AuditIssueSeverity::Error,
        span: full_chain_span(residues_len),
        code: AuditIssueCode::AmbiguousResidueSequence,
    }
    .with_copy(msg, remediation)
}

fn format_partial_ambiguity(
    origin: SequenceOrigin,
    chain_id: u32,
    header: &str,
    ambiguous_count: usize,
    first_pos1: Option<u16>,
    first_raw_pos1: Option<u32>,
    letters_label: Option<&str>,
) -> AuditIssueDto {
    let first_exp = first_pos1.unwrap_or(1);
    let pos_clause = match first_raw_pos1 {
        Some(raw) if raw != u32::from(first_exp) => {
            format!("first at position {raw}; expressed position {first_exp}")
        }
        Some(raw) => format!("first at position {raw}"),
        None => format!("first at position {first_exp}"),
    };
    let (msg, remediation) = match origin {
        SequenceOrigin::TranslatedDna => (
            format!(
                "Detected {ambiguous_count} ambiguous codon(s) translating to X in chain '{header}' (first at residue {first_exp}); resolve degenerate bases before cloning."
            ),
            "Resolve ambiguous DNA bases (N/R/Y/...) to A/C/G/T.",
        ),
        SequenceOrigin::Protein => (
            format!(
                "Detected {ambiguous_count} ambiguous IUPAC residue(s) ({}) in chain '{header}' ({pos_clause}); preserved in-place for coordinate alignment, which reduces biophysical and homology accuracy.",
                letters_label.unwrap_or("X"),
            ),
            "Resolve ambiguous X/B/Z/J residues to canonical amino acids before cloning and expression.",
        ),
    };
    ChainIssueHeader {
        chain_id,
        severity: AuditIssueSeverity::Warning,
        span: point_span(first_pos1),
        code: AuditIssueCode::AmbiguousResidueDetected,
    }
    .with_copy(msg, remediation)
}

fn format_too_short_peptide(
    origin: SequenceOrigin,
    chain_id: u32,
    header: &str,
    residues_len: usize,
) -> AuditIssueDto {
    let (subject, remediation) = origin.select(
        (
            "Translated DNA chain",
            "Supply a full-length coding sequence (>= 30 bp / >= 10 aa) to evaluate globular biophysics and homology.",
        ),
        (
            "Chain",
            "Supply the full-length protein or a construct of at least 10 residues to evaluate globular biophysics, expression topology, and homology.",
        ),
    );
    ChainIssueHeader {
        chain_id,
        severity: AuditIssueSeverity::Warning,
        span: full_chain_span(residues_len),
        code: AuditIssueCode::TooShortPeptide,
    }
    .with_copy(
        format!(
            "{subject} '{header}' is an ultra-short peptide ({residues_len} aa < {MIN_PROTEIN_AUDIT_PEPTIDE_LEN} aa minimum); globular folding, topology, hydropathy, isoelectric buffer, and homology audits skipped."
        ),
        remediation,
    )
}

fn format_empty_record(
    raw_record_idx: usize,
    header: &str,
    syntax: AuditInputSyntax,
) -> AuditIssueDto {
    let kind = match syntax {
        AuditInputSyntax::Fasta => "FASTA record",
        AuditInputSyntax::RawColonDelimited => "Input segment",
    };
    complex_issue(
        AuditIssueSeverity::Error,
        AuditIssueCode::EmptySequence,
        format!(
            "{kind} #{} ('{header}') contains zero canonical amino acid residues.",
            raw_record_idx + 1
        ),
        "Provide at least one valid amino acid residue.",
    )
}

fn format_invalid_raw_segment(
    raw_record_idx: usize,
    preview: &str,
    rejection: RawInputRejectionKind,
    alphabet: RawInputAlphabet,
) -> AuditIssueDto {
    let (reason, remediation) = invalid_sequence_input_reason_and_remediation(rejection, alphabet);
    complex_issue(
        AuditIssueSeverity::Error,
        AuditIssueCode::InvalidSequenceInput,
        format!(
            "Input segment #{} ('{preview}') {reason}.",
            raw_record_idx + 1
        ),
        remediation,
    )
}

fn format_nucleotide_like_issue(
    chain_id: u32,
    header: &str,
    residues_len: usize,
    evidence: NucleotideLikelihoodEvidence,
) -> AuditIssueDto {
    ChainIssueHeader {
        chain_id,
        severity: AuditIssueSeverity::Error,
        span: full_chain_span(residues_len),
        code: AuditIssueCode::NucleotideLikeSequence,
    }
    .with_copy(
        format!(
            "Chain '{header}' appears to be an untranslated DNA/RNA sequence ({}/{residues_len} A/C/G/T/U/N bases, H = {:.2} bits, NT-vs-AA LLR = +{:.1} bits).",
            evidence.nt_count, evidence.entropy_bits, evidence.llr_bits
        ),
        "Enable translate_dna=true to translate coding DNA automatically, or submit the translated protein amino-acid sequence.",
    )
}

fn format_cpg_microsatellite_issue(
    chain_id: u32,
    header: &str,
    residues_len: usize,
) -> AuditIssueDto {
    ChainIssueHeader {
        chain_id,
        severity: AuditIssueSeverity::Error,
        span: full_chain_span(residues_len),
        code: AuditIssueCode::NucleotideLikeSequence,
    }
    .with_copy(
        format!(
            "Chain '{header}' is a pure 2-base C/G nucleotide repeat ({residues_len}/{residues_len} C/G characters; non-protein CpG/GC microsatellite) and cannot be audited as a Cys/Gly protein."
        ),
        "Supply a real protein amino-acid sequence or a coding DNA sequence (CDS) with translate_dna=true rather than a low-entropy C/G nucleotide repeat.",
    )
}

fn format_duplicate_chain_header_issue(
    chain_id: u32,
    first_chain_id: u32,
    header: &str,
    dup_len: usize,
    first_len: usize,
) -> AuditIssueDto {
    ChainIssueHeader {
        chain_id,
        severity: AuditIssueSeverity::Warning,
        span: None,
        code: AuditIssueCode::DuplicateChainHeader,
    }
    .with_copy(
        format!(
            "Duplicate FASTA header '{header}' on chain #{chain_id} ({dup_len} aa) conflicts with non-identical chain #{first_chain_id} ({first_len} aa)."
        ),
        format!(
            "Assign distinct FASTA headers (e.g. '>{header}_1' and '>{header}_2') to non-identical chains in multi-chain submissions."
        ),
    )
}

fn format_audit_input_truncated_issue(raw_chain_count: usize) -> AuditIssueDto {
    let cardinality = if raw_chain_count <= 1 {
        ComplexCardinality::Monomer
    } else {
        ComplexCardinality::Multimer {
            total_chains: raw_chain_count,
        }
    };
    complex_issue(
        AuditIssueSeverity::Warning,
        AuditIssueCode::AuditInputTruncatedWarn,
        format!(
            "Audit input exceeded ceiling ({raw_chain_count} chain(s) submitted; capped at {MAX_AUDIT_CHAINS} chains and {MAX_AUDIT_RESIDUES} total aa)."
        ),
        cardinality.truncation_remediation(),
    )
}

fn format_non_iupac_stripped_issue(
    chain_id: u32,
    header: &str,
    invalid_chars: usize,
    first_pos1: Option<u16>,
    positions_label: Option<&str>,
) -> AuditIssueDto {
    let msg = match positions_label {
        Some(lbl) if !lbl.is_empty() => format!(
            "Ignored {invalid_chars} non-canonical character(s) in chain '{header}' at position(s) {lbl}."
        ),
        _ => format!("Ignored {invalid_chars} non-canonical character(s) in chain '{header}'."),
    };
    AuditIssueDto::for_chain(
        chain_id,
        AuditIssueSeverity::Warning,
        point_span(first_pos1),
        AuditIssueCode::NonIupacCharactersStripped,
        msg,
    )
    .with_remediation("Remove digits or non-IUPAC formatting artifacts.")
}

fn format_input_validation_issue(finding: &InputValidationFinding) -> AuditIssueDto {
    match finding {
        InputValidationFinding::EmptyAuditInput => AuditIssueDto::for_complex(
            AuditIssueSeverity::Error,
            AuditIssueCode::EmptySequence,
            "No amino acid sequence provided for construct audit.".to_owned(),
        )
        .with_remediation("Paste one or more protein sequences in FASTA or raw amino acid format."),
        InputValidationFinding::EmptyRecord { raw_record_idx, header, syntax } => {
            format_empty_record(*raw_record_idx, header, *syntax)
        }
        InputValidationFinding::InvalidRawSegment { raw_record_idx, preview, rejection, alphabet } => {
            format_invalid_raw_segment(*raw_record_idx, preview, *rejection, *alphabet)
        }
        InputValidationFinding::ExplicitDnaRejected { raw_record_idx, header, dna_mode, reason, remediation } => {
            AuditIssueDto::for_complex(
                AuditIssueSeverity::Error,
                AuditIssueCode::InvalidSequenceInput,
                format!(
                    "Explicit DNA input mode ('{}') rejected input segment #{} ('{header}'): {reason}",
                    dna_mode.as_str(),
                    raw_record_idx + 1
                ),
            )
            .with_remediation(*remediation)
        }
        InputValidationFinding::DnaPrematureStopTruncation {
            chain_id, header, residues_len, trunc, cds_start_bp1, cds_end_bp1, frame,
        } => format_dna_premature_stop_truncation(
            *chain_id, header, *residues_len, *trunc, (*cds_start_bp1, *cds_end_bp1), *frame,
        ),
        InputValidationFinding::InternalStopCodons {
            origin, chain_id, header, stop_count, first_pos1, positions_label,
        } => format_internal_stop_codons(*origin, *chain_id, header, *stop_count, *first_pos1, positions_label),
        InputValidationFinding::ExcessiveAmbiguity {
            origin, chain_id, header, residues_len, ambiguous_count, canonical_count, letters_label,
        } => format_excessive_ambiguity(
            *origin, *chain_id, header, (*residues_len, *ambiguous_count, *canonical_count), letters_label.as_deref(),
        ),
        InputValidationFinding::PartialAmbiguity {
            origin, chain_id, header, ambiguous_count, first_pos1, first_raw_pos1, letters_label,
        } => format_partial_ambiguity(
            *origin, *chain_id, header, *ambiguous_count, *first_pos1, *first_raw_pos1, letters_label.as_deref(),
        ),
        InputValidationFinding::TooShortPeptide { origin, chain_id, header, residues_len } => {
            format_too_short_peptide(*origin, *chain_id, header, *residues_len)
        }
        InputValidationFinding::NucleotideLike { chain_id, header, residues_len, evidence } => {
            format_nucleotide_like_issue(*chain_id, header, *residues_len, *evidence)
        }
        InputValidationFinding::CpGMicrosatelliteRepeat { chain_id, header, residues_len } => {
            format_cpg_microsatellite_issue(*chain_id, header, *residues_len)
        }
        InputValidationFinding::AlignmentGapsStripped { chain_id, header, gap_chars } => {
            AuditIssueDto::for_chain(
                *chain_id,
                AuditIssueSeverity::Info,
                None,
                AuditIssueCode::AlignmentGapsStripped,
                format!("Stripped {gap_chars} alignment gap character(s) ('-'/'.') from chain '{header}' prior to construct evaluation."),
            )
        }
        InputValidationFinding::FastaColonSeparatorIgnored { chain_id, header, colon_chars } => {
            AuditIssueDto::for_chain(
                *chain_id,
                AuditIssueSeverity::Warning,
                None,
                AuditIssueCode::FastaColonSeparatorIgnored,
                format!("Ignored {colon_chars} ':' character(s) inside FASTA chain '{header}'; ':' only splits chains in raw non-FASTA mode, so flanking residues were concatenated into one chain."),
            )
            .with_remediation("Use separate '>chain' FASTA headers on new lines to submit multiple chains in FASTA mode, or omit '>' headers to use ':'-delimited raw chains.")
        }
        InputValidationFinding::NonIupacCharactersStripped {
            chain_id,
            header,
            invalid_chars,
            first_pos1,
            positions_label,
        } => format_non_iupac_stripped_issue(
            *chain_id,
            header,
            *invalid_chars,
            *first_pos1,
            positions_label.as_deref(),
        ),
        InputValidationFinding::FormattingLineNumbersStripped { chain_id, header, token_count } => {
            AuditIssueDto::for_chain(
                *chain_id,
                AuditIssueSeverity::Info,
                None,
                AuditIssueCode::NonIupacCharactersStripped,
                format!("Stripped {token_count} GenBank/UniProt sequence-numbering token(s) from chain '{header}' prior to construct evaluation."),
            )
        }
        InputValidationFinding::DuplicateChainHeader { chain_id, first_chain_id, header, dup_len, first_len } => {
            format_duplicate_chain_header_issue(*chain_id, *first_chain_id, header, *dup_len, *first_len)
        }
        InputValidationFinding::AuditInputTruncated { raw_chain_count } => {
            format_audit_input_truncated_issue(*raw_chain_count)
        }
    }
}

/// Materializes public [`AuditIssueDto`] list for `TolerantParsedChains::issues` strictly inside
/// `crate::diagnostics::input_and_suite` (`INV-AUDIT-WRITEONLY-SINK-1`).
#[must_use]
pub(crate) fn materialize_input_validation_issues(
    findings: &[InputValidationFinding],
) -> Vec<AuditIssueDto> {
    findings.iter().map(format_input_validation_issue).collect()
}

/// Emits pre-materialized Stage-0 input validation issues directly into `sink` without re-formatting.
pub(crate) fn emit_prematerialized_input_issues(
    issues: &[AuditIssueDto],
    sink: &mut DiagnosticSink,
) {
    for issue in issues {
        sink.emit_issue(issue.clone());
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
                let (reason, remediation) = invalid_sequence_input_reason_and_remediation(
                    *rejection,
                    RawInputAlphabet::Protein,
                );
                sink.emit_issue(
                    AuditIssueDto::for_complex(
                        AuditIssueSeverity::Warning,
                        AuditIssueCode::InvalidSequenceInput,
                        format!(
                            "Batch entry '{label}' (index {idx}) {reason} and was ranked as an INVALID_SEQUENCE_INPUT outlier."
                        ),
                    )
                    .with_remediation(remediation),
                );
            }
            BatchValidationFinding::EmptyEntry { label, idx } => {
                sink.emit_issue(
                    AuditIssueDto::for_complex(
                        AuditIssueSeverity::Warning,
                        AuditIssueCode::EmptySequence,
                        format!(
                            "Batch entry '{label}' (index {idx}) contains 0 valid amino-acid residues and was ranked as an EMPTY_SEQUENCE outlier."
                        ),
                    )
                    .with_remediation(
                        "Remove empty FASTA records or supply a valid amino-acid sequence for this batch entry.",
                    ),
                );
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
    OrphanNoHomologOrTemplate { reason: String, remediation: String },
    /// Construct is an MSA orphan that resolved an admitted `.p3d` structural template
    /// (`surface_audit.is_some()`), yet standalone `ProteinMPNN` 3D DMS scoring was unavailable
    /// (missing `.pvmpnn` weights, template `> 2,048 aa`, or backbone overlay abstention).
    OrphanMpnn3dUnavailable { reason: String, remediation: String },
}

/// Closed Stage-3/4 batch & windowed DMS suite diagnostic outcome replacing direct `CheckEmission`
/// construction in `chain_eval/mod.rs` and post-hoc DMS escalation in `lib.rs`
/// (`INV-AUDIT-WRITEONLY-SINK-1`).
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
    DmsEpistasisNoActivePairs {
        chain_id: Option<u32>,
        span: ConstructSpan1,
        evaluated_single_mutants: u32,
        window_cols: u16,
    },
}

impl BatchDmsDiagOutcome {
    #[must_use]
    pub(crate) fn from_dms_report(
        chain_id: Option<u32>,
        span: ConstructSpan1,
        include_epistasis: bool,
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
        } else if include_epistasis && dms.evaluated_double_mutants == 0 {
            Some(Self::DmsEpistasisNoActivePairs {
                chain_id,
                span,
                evaluated_single_mutants: dms.evaluated_single_mutants,
                window_cols: dms.window_cols,
            })
        } else {
            None
        }
    }
}

fn emit_dms_window_unaligned_warning(
    chain_id: Option<u32>,
    span: ConstructSpan1,
    origin: &DmsWindowUnalignedOrigin,
    sink: &mut DiagnosticSink,
) {
    let (msg, remediation) = match origin {
        DmsWindowUnalignedOrigin::SpanOutsideAlignedCore => (
            format!(
                "Windowed in-silico DMS ({}..={}) mapped 0 aligned centroid columns (requested span lies inside an unaligned terminal tag, signal peptide, or insertion); 0 single/double mutants evaluated. Shift scan_mutagenesis_span onto the aligned mature domain core (see cleavage_profile.mature_span or domains[]).",
                span.start_1based(),
                span.end_1based()
            ),
            EXPLICIT_DMS_UNALIGNED_REMEDIATION.to_owned(),
        ),
        DmsWindowUnalignedOrigin::OrphanNoHomologOrTemplate {
            reason,
            remediation,
        } => (
            format!(
                "Windowed in-silico DMS ({}..={}) mapped 0 aligned columns because {reason} and no admitted 3D structure template is available; 0 single/double mutants evaluated.",
                span.start_1based(),
                span.end_1based()
            ),
            remediation.clone(),
        ),
        DmsWindowUnalignedOrigin::OrphanMpnn3dUnavailable {
            reason,
            remediation,
        } => (
            format!(
                "Windowed in-silico DMS ({}..={}) could not score any column because {reason} and ProteinMPNN 3D scoring was unavailable for the admitted 3D template (missing .pvmpnn weights, template > 2,048 aa, or backbone alignment abstention); 0 single/double mutants evaluated.",
                span.start_1based(),
                span.end_1based()
            ),
            remediation.clone(),
        ),
    };
    sink.emit_issue(
        AuditIssueDto::for_scope(
            chain_id,
            AuditIssueSeverity::Warning,
            chain_id.map(|_| span),
            AuditIssueCode::DmsWindowUnaligned,
            msg,
        )
        .with_remediation(remediation),
    );
}

/// Emits Stage-3/4 batch and windowed DMS suite outcomes directly into `sink`.
///
/// `BatchDmsDiagOutcome::DmsWindowUnaligned` emits `AuditIssueCode::DmsWindowUnaligned` (`Warning`)
/// directly in one pass, retiring `escalate_explicit_dms_window_abstentions` and dead
/// `AuditSkippedCode::DmsWindowUnalignedSkipped`.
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
            } => emit_dms_window_unaligned_warning(*chain_id, *span, origin, sink),
            BatchDmsDiagOutcome::DmsWindowAllLockedOrUnscoreable {
                chain_id,
                span,
                window_cols,
                locked_columns_count,
                mutable_columns_count,
            } => {
                let msg = if *locked_columns_count > 0 && *mutable_columns_count == 0 {
                    format!(
                        "Windowed in-silico DMS ({}..={}) evaluated 0 single mutants: all {window_cols} aligned column(s) in the requested window are locked/ultraconserved or cofactor-protected ({locked_columns_count}/{window_cols} locked). Widen or shift scan_mutagenesis_span to include mutable positions.",
                        span.start_1based(),
                        span.end_1based()
                    )
                } else {
                    format!(
                        "Windowed in-silico DMS ({}..={}) evaluated 0 scoreable single mutants across {window_cols} aligned window column(s). Widen or shift scan_mutagenesis_span to include mutable positions.",
                        span.start_1based(),
                        span.end_1based()
                    )
                };
                sink.emit_skipped_scoped(*chain_id, AuditSkippedCode::DmsSkipped, msg);
            }
            BatchDmsDiagOutcome::DmsEpistasisNoActivePairs {
                chain_id,
                span,
                evaluated_single_mutants,
                window_cols,
            } => {
                let msg = format!(
                    "Windowed in-silico DMS ({}..={}) evaluated {evaluated_single_mutants} single mutant(s) across {window_cols} aligned column(s), but 0 active epistatic double-mutant pairs fell inside the window (no positively coupled / 3D-contact-gated column pairs in span).",
                    span.start_1based(),
                    span.end_1based()
                );
                sink.emit_issue(AuditIssueDto::for_scope(
                    *chain_id,
                    AuditIssueSeverity::Info,
                    chain_id.map(|_| *span),
                    AuditIssueCode::DmsEpistasisNoActivePairs,
                    msg,
                ));
            }
        }
    }
}

/// Emits `BATCH_HETEROGENEOUS_FAMILIES_WARN` whenever `>= 1` non-empty unaligned protein or
/// nucleotide-like outlier is present (`INV-BATCH-OUTLIER-WARN-3`, `INV-AUDIT-WRITEONLY-SINK-1`).
pub(crate) fn emit_batch_heterogeneous_families_warning(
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
        sink.emit_issue(
            AuditIssueDto::for_complex(
                AuditIssueSeverity::Warning,
                AuditIssueCode::BatchHeterogeneousFamiliesWarn,
                format!(
                    "Batch ranking (`construct_seqs`) flagged {outlier_count}/{} entries as unaligned outliers; `construct_seqs` ranks single-family variant panels against the seeded cluster rather than heterogeneous multi-family protein panels.",
                    entries.len()
                ),
            )
            .with_remediation(
                "Evaluate unrelated protein families via separate construct audits or restrict `construct_seqs` to variants of a single homologous family.",
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deduplicated_input_formatters_preserve_exact_dna_and_protein_wire_copy() {
        let stop_dna = format_input_validation_issue(&InputValidationFinding::InternalStopCodons {
            origin: SequenceOrigin::TranslatedDna,
            chain_id: 1,
            header: "orf1".to_owned(),
            stop_count: 2,
            first_pos1: Some(12),
            positions_label: "12, 34".to_owned(),
        });
        assert_eq!(stop_dna.code, AuditIssueCode::InternalStopCodon);
        assert_eq!(stop_dna.severity, AuditIssueSeverity::Error);
        assert_eq!(stop_dna.span, ConstructSpan1::from_raw_1based(12, 12));
        assert_eq!(
            stop_dna.message,
            "Detected 2 internal stop codon ('*') in translated DNA chain 'orf1' at residue position(s) 12, 34; stripped '*' to continue evaluating downstream sequence."
        );
        assert_eq!(
            stop_dna.remediation.as_deref(),
            Some(
                "Remove internal stop codons (premature translation termination / frameshift) or switch to Longest ORF mode."
            )
        );

        let short_prot = format_input_validation_issue(&InputValidationFinding::TooShortPeptide {
            origin: SequenceOrigin::Protein,
            chain_id: 2,
            header: "pep".to_owned(),
            residues_len: 7,
        });
        assert_eq!(short_prot.code, AuditIssueCode::TooShortPeptide);
        assert_eq!(short_prot.severity, AuditIssueSeverity::Warning);
        assert_eq!(short_prot.span, ConstructSpan1::from_raw_1based(1, 7));
        assert_eq!(
            short_prot.message,
            "Chain 'pep' is an ultra-short peptide (7 aa < 10 aa minimum); globular folding, topology, hydropathy, isoelectric buffer, and homology audits skipped."
        );
        assert_eq!(
            short_prot.remediation.as_deref(),
            Some(
                "Supply the full-length protein or a construct of at least 10 residues to evaluate globular biophysics, expression topology, and homology."
            )
        );

        let ambig_dna = format_input_validation_issue(&InputValidationFinding::PartialAmbiguity {
            origin: SequenceOrigin::TranslatedDna,
            chain_id: 3,
            header: "cds".to_owned(),
            ambiguous_count: 1,
            first_pos1: Some(5),
            first_raw_pos1: Some(5),
            letters_label: None,
        });
        assert_eq!(ambig_dna.code, AuditIssueCode::AmbiguousResidueDetected);
        assert_eq!(ambig_dna.span, ConstructSpan1::from_raw_1based(5, 5));
        assert_eq!(
            ambig_dna.message,
            "Detected 1 ambiguous codon(s) translating to X in chain 'cds' (first at residue 5); resolve degenerate bases before cloning."
        );
    }
}
