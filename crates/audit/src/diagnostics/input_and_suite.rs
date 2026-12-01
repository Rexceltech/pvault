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
use pvault_core::biophysics::{ConstructDiagnosticCategory, NucleotideLikelihoodEvidence};
use pvault_core::dna::{DnaInputMode, PrematureStopTruncation};
use pvault_core::epistasis::{
    BatchOutlierKind, BatchVariantStatus, ConstructBatchRankEntry, WindowedDmsReport,
};
use pvault_core::types::ConstructSpan1;

pub(crate) const EXPLICIT_PARENT_MISMATCH_REMEDIATION: &str = "Verify that the explicit parent matches the submitted construct's protein family (aligned indel-consistent identity must be >= 90.0% for engineered variant ΔE scoring), or omit parent for unanchored auditing.";
const EXPLICIT_DMS_UNALIGNED_REMEDIATION: &str = "Shift scan_mutagenesis_span onto the aligned mature domain core (see cleavage_profile.mature_span or domains[]).";

/// Closed cardinality ADT for Stage-0 ceiling truncation remediation (`INV-AUDIT-ADT-TRUST-7`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ComplexCardinality {
    Monomer,
    Multimer { total_chains: usize },
}

impl ComplexCardinality {
    #[inline]
    #[must_use]
    pub(crate) const fn truncation_remediation(self) -> &'static str {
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
    DnaInternalStopCodons {
        chain_id: u32,
        header: String,
        stop_count: usize,
        first_pos1: Option<u16>,
        positions_label: String,
    },
    DnaExcessiveAmbiguity {
        chain_id: u32,
        header: String,
        residues_len: usize,
        ambiguous_count: usize,
        canonical_count: usize,
    },
    DnaPartialAmbiguity {
        chain_id: u32,
        header: String,
        ambiguous_count: usize,
        first_pos1: Option<u16>,
    },
    DnaTooShortPeptide {
        chain_id: u32,
        header: String,
        residues_len: usize,
    },
    ProteinInternalStopCodons {
        chain_id: u32,
        header: String,
        stop_count: usize,
        first_pos1: Option<u16>,
        positions_label: String,
    },
    ProteinExcessiveAmbiguity {
        chain_id: u32,
        header: String,
        residues_len: usize,
        ambiguous_count: usize,
        canonical_count: usize,
        letters_label: String,
    },
    ProteinPartialAmbiguity {
        chain_id: u32,
        header: String,
        ambiguous_count: usize,
        first_pos1: Option<u16>,
        letters_label: String,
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
    },
    FormattingLineNumbersStripped {
        chain_id: u32,
        header: String,
        token_count: usize,
    },
    ProteinTooShortPeptide {
        chain_id: u32,
        header: String,
        residues_len: usize,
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
            Self::DnaExcessiveAmbiguity { chain_id, .. }
            | Self::ProteinExcessiveAmbiguity { chain_id, .. } => {
                Some((chain_id, ShortCircuitReason::AmbiguousResidueSequence))
            }
            Self::NucleotideLike { chain_id, .. }
            | Self::CpGMicrosatelliteRepeat { chain_id, .. } => {
                Some((chain_id, ShortCircuitReason::NucleotideLikeSequence))
            }
            Self::DnaTooShortPeptide { chain_id, .. }
            | Self::ProteinTooShortPeptide { chain_id, .. } => {
                Some((chain_id, ShortCircuitReason::TooShortPeptide))
            }
            _ => None,
        }
    }
}

fn format_input_validation_issue(finding: &InputValidationFinding) -> AuditIssueDto {
    let cat = ConstructDiagnosticCategory::InputValidation;
    match finding {
        InputValidationFinding::EmptyAuditInput => AuditIssueDto::for_complex(
            AuditIssueSeverity::Error,
            cat,
            AuditIssueCode::EmptySequence,
            "No amino acid sequence provided for construct audit.".to_owned(),
        )
        .with_remediation("Paste one or more protein sequences in FASTA or raw amino acid format."),
        InputValidationFinding::EmptyRecord {
            raw_record_idx,
            header,
            syntax,
        } => {
            let msg = match syntax {
                AuditInputSyntax::Fasta => format!(
                    "FASTA record #{} ('{header}') contains zero canonical amino acid residues.",
                    raw_record_idx + 1
                ),
                AuditInputSyntax::RawColonDelimited => format!(
                    "Input segment #{} ('{header}') contains zero canonical amino acid residues.",
                    raw_record_idx + 1
                ),
            };
            AuditIssueDto::for_complex(
                AuditIssueSeverity::Error,
                cat,
                AuditIssueCode::EmptySequence,
                msg,
            )
            .with_remediation("Provide at least one valid amino acid residue.")
        }
        InputValidationFinding::InvalidRawSegment {
            raw_record_idx,
            preview,
            rejection,
            alphabet,
        } => {
            let (reason, remediation) =
                invalid_sequence_input_reason_and_remediation(*rejection, *alphabet);
            AuditIssueDto::for_complex(
                AuditIssueSeverity::Error,
                cat,
                AuditIssueCode::InvalidSequenceInput,
                format!(
                    "Input segment #{} ('{preview}') {reason}.",
                    raw_record_idx + 1
                ),
            )
            .with_remediation(remediation)
        }
        InputValidationFinding::ExplicitDnaRejected { .. }
        | InputValidationFinding::DnaPrematureStopTruncation { .. }
        | InputValidationFinding::DnaInternalStopCodons { .. } => {
            format_dna_stop_and_reject_issue(finding)
        }
        InputValidationFinding::DnaExcessiveAmbiguity { .. }
        | InputValidationFinding::DnaPartialAmbiguity { .. }
        | InputValidationFinding::DnaTooShortPeptide { .. } => {
            format_dna_ambiguity_and_len_issue(finding)
        }
        InputValidationFinding::ProteinInternalStopCodons { .. }
        | InputValidationFinding::ProteinExcessiveAmbiguity { .. }
        | InputValidationFinding::ProteinPartialAmbiguity { .. } => {
            format_protein_ambiguity_and_stop_issue(finding)
        }
        InputValidationFinding::NucleotideLike { .. }
        | InputValidationFinding::CpGMicrosatelliteRepeat { .. } => {
            format_nucleotide_like_issue(finding)
        }
        InputValidationFinding::AlignmentGapsStripped { .. }
        | InputValidationFinding::FastaColonSeparatorIgnored { .. }
        | InputValidationFinding::NonIupacCharactersStripped { .. }
        | InputValidationFinding::FormattingLineNumbersStripped { .. } => {
            format_protein_sanitization_issue(finding)
        }
        other => format_protein_len_header_and_cap_issue(other),
    }
}

fn format_dna_stop_and_reject_issue(finding: &InputValidationFinding) -> AuditIssueDto {
    let cat = ConstructDiagnosticCategory::InputValidation;
    match finding {
        InputValidationFinding::ExplicitDnaRejected {
            raw_record_idx,
            header,
            dna_mode,
            reason,
            remediation,
        } => AuditIssueDto::for_complex(
            AuditIssueSeverity::Error,
            cat,
            AuditIssueCode::InvalidSequenceInput,
            format!(
                "Explicit DNA input mode ('{}') rejected input segment #{} ('{header}'): {reason}",
                dna_mode.as_str(),
                raw_record_idx + 1
            ),
        )
        .with_remediation(*remediation),
        InputValidationFinding::DnaPrematureStopTruncation {
            chain_id,
            header,
            residues_len,
            trunc,
            cds_start_bp1,
            cds_end_bp1,
            frame,
        } => {
            let span_pos1 = trunc
                .stop_codon_pos1
                .clamp(1, u16::try_from((*residues_len).max(1)).unwrap_or(u16::MAX));
            let pos_span = ConstructSpan1::from_raw_1based(span_pos1, span_pos1);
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
            AuditIssueDto::for_chain(
                *chain_id,
                AuditIssueSeverity::Warning,
                cat,
                pos_span,
                AuditIssueCode::InternalStopCodon,
                detail,
            )
            .with_remediation(
                "Inspect the premature stop codon for nonsense/frameshift mutations, repair the coding sequence, or re-run in dna_input_mode='frame1' to view all in-frame stops.",
            )
        }
        InputValidationFinding::DnaInternalStopCodons {
            chain_id,
            header,
            stop_count,
            first_pos1,
            positions_label,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Error,
            cat,
            first_pos1.and_then(|p| ConstructSpan1::from_raw_1based(p, p)),
            AuditIssueCode::InternalStopCodon,
            format!(
                "Detected {stop_count} internal stop codon ('*') in translated DNA chain '{header}' at residue position(s) {positions_label}; stripped '*' to continue evaluating downstream sequence."
            ),
        )
        .with_remediation(
            "Remove internal stop codons (premature translation termination / frameshift) or switch to Longest ORF mode.",
        ),
        _ => unreachable!("handled by format_input_validation_issue"),
    }
}

fn format_dna_ambiguity_and_len_issue(finding: &InputValidationFinding) -> AuditIssueDto {
    let cat = ConstructDiagnosticCategory::InputValidation;
    match finding {
        InputValidationFinding::DnaExcessiveAmbiguity {
            chain_id,
            header,
            residues_len,
            ambiguous_count,
            canonical_count,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Error,
            cat,
            ConstructSpan1::from_raw_1based(1, u16::try_from(*residues_len).unwrap_or(u16::MAX)),
            AuditIssueCode::AmbiguousResidueSequence,
            format!(
                "Translated DNA chain '{header}' contains excessive ambiguous codons ({ambiguous_count}/{residues_len} X; {canonical_count} canonical amino acid(s)) and cannot be reliably audited."
            ),
        )
        .with_remediation(
            "Resolve ambiguous IUPAC bases (N/R/Y/...) in the coding DNA before auditing.",
        ),
        InputValidationFinding::DnaPartialAmbiguity {
            chain_id,
            header,
            ambiguous_count,
            first_pos1,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Warning,
            cat,
            first_pos1.and_then(|p| ConstructSpan1::from_raw_1based(p, p)),
            AuditIssueCode::AmbiguousResidueDetected,
            format!(
                "Detected {ambiguous_count} ambiguous codon(s) translating to X in chain '{header}' (first at residue {}); resolve degenerate bases before cloning.",
                first_pos1.unwrap_or(1)
            ),
        )
        .with_remediation("Resolve ambiguous DNA bases (N/R/Y/...) to A/C/G/T."),
        InputValidationFinding::DnaTooShortPeptide {
            chain_id,
            header,
            residues_len,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Warning,
            cat,
            ConstructSpan1::from_raw_1based(1, u16::try_from(*residues_len).unwrap_or(u16::MAX)),
            AuditIssueCode::TooShortPeptide,
            format!(
                "Translated DNA chain '{header}' is an ultra-short peptide ({residues_len} aa < {MIN_PROTEIN_AUDIT_PEPTIDE_LEN} aa minimum); globular folding, topology, hydropathy, isoelectric buffer, and homology audits skipped."
            ),
        )
        .with_remediation(
            "Supply a full-length coding sequence (>= 30 bp / >= 10 aa) to evaluate globular biophysics and homology.",
        ),
        _ => unreachable!("handled by format_input_validation_issue"),
    }
}

fn format_protein_ambiguity_and_stop_issue(finding: &InputValidationFinding) -> AuditIssueDto {
    let cat = ConstructDiagnosticCategory::InputValidation;
    match finding {
        InputValidationFinding::ProteinInternalStopCodons {
            chain_id,
            header,
            stop_count,
            first_pos1,
            positions_label,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Error,
            cat,
            first_pos1.and_then(|p| ConstructSpan1::from_raw_1based(p, p)),
            AuditIssueCode::InternalStopCodon,
            format!(
                "Detected {stop_count} internal stop codon ('*') in chain '{header}' at residue position(s) {positions_label}; stripped '*' to continue evaluating downstream sequence."
            ),
        )
        .with_remediation(
            "Remove internal stop codons (premature translation termination / frameshift) or split multi-ORF inputs into separate chains.",
        ),
        InputValidationFinding::ProteinExcessiveAmbiguity {
            chain_id,
            header,
            residues_len,
            ambiguous_count,
            canonical_count,
            letters_label,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Error,
            cat,
            ConstructSpan1::from_raw_1based(1, u16::try_from(*residues_len).unwrap_or(u16::MAX)),
            AuditIssueCode::AmbiguousResidueSequence,
            format!(
                "Chain '{header}' contains excessive ambiguous IUPAC residues ({ambiguous_count}/{residues_len} {letters_label}; {canonical_count} canonical amino acid(s)) and cannot be reliably audited for homology or 3D structure."
            ),
        )
        .with_remediation(
            "Provide a resolved protein sequence with <= 50% ambiguous residues and at least 15 canonical amino acids.",
        ),
        InputValidationFinding::ProteinPartialAmbiguity {
            chain_id,
            header,
            ambiguous_count,
            first_pos1,
            letters_label,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Warning,
            cat,
            first_pos1.and_then(|p| ConstructSpan1::from_raw_1based(p, p)),
            AuditIssueCode::AmbiguousResidueDetected,
            format!(
                "Detected {ambiguous_count} ambiguous IUPAC residue(s) ({letters_label}) in chain '{header}' (first at position {}); preserved in-place for coordinate alignment, which reduces biophysical and homology accuracy.",
                first_pos1.unwrap_or(1)
            ),
        )
        .with_remediation(
            "Resolve ambiguous X/B/Z/J residues to canonical amino acids before cloning and expression.",
        ),
        _ => unreachable!("handled by format_input_validation_issue"),
    }
}

fn format_nucleotide_like_issue(finding: &InputValidationFinding) -> AuditIssueDto {
    let cat = ConstructDiagnosticCategory::InputValidation;
    match finding {
        InputValidationFinding::NucleotideLike {
            chain_id,
            header,
            residues_len,
            evidence,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Error,
            cat,
            ConstructSpan1::from_raw_1based(1, u16::try_from(*residues_len).unwrap_or(u16::MAX)),
            AuditIssueCode::NucleotideLikeSequence,
            format!(
                "Chain '{header}' appears to be an untranslated DNA/RNA sequence ({}/{residues_len} A/C/G/T/U/N bases, H = {:.2} bits, NT-vs-AA LLR = +{:.1} bits).",
                evidence.nt_count, evidence.entropy_bits, evidence.llr_bits
            ),
        )
        .with_remediation(
            "Enable translate_dna=true (or dna_input_mode='longest_orf' / 'frame1') to translate coding DNA automatically, or submit the translated protein amino-acid sequence.",
        ),
        InputValidationFinding::CpGMicrosatelliteRepeat {
            chain_id,
            header,
            residues_len,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Error,
            cat,
            ConstructSpan1::from_raw_1based(1, u16::try_from(*residues_len).unwrap_or(u16::MAX)),
            AuditIssueCode::NucleotideLikeSequence,
            format!(
                "Chain '{header}' is a pure 2-base C/G nucleotide repeat ({residues_len}/{residues_len} C/G characters; non-protein CpG/GC microsatellite) and cannot be audited as a Cys/Gly protein."
            ),
        )
        .with_remediation(
            "Supply a real protein amino-acid sequence or a coding DNA sequence (CDS) with translate_dna=true rather than a low-entropy C/G nucleotide repeat.",
        ),
        _ => unreachable!("handled by format_input_validation_issue"),
    }
}

fn format_protein_sanitization_issue(finding: &InputValidationFinding) -> AuditIssueDto {
    let cat = ConstructDiagnosticCategory::InputValidation;
    match finding {
        InputValidationFinding::AlignmentGapsStripped {
            chain_id,
            header,
            gap_chars,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Info,
            cat,
            None,
            AuditIssueCode::AlignmentGapsStripped,
            format!(
                "Stripped {gap_chars} alignment gap character(s) ('-'/'.') from chain '{header}' prior to construct evaluation."
            ),
        ),
        InputValidationFinding::FastaColonSeparatorIgnored {
            chain_id,
            header,
            colon_chars,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Warning,
            cat,
            None,
            AuditIssueCode::FastaColonSeparatorIgnored,
            format!(
                "Ignored {colon_chars} ':' character(s) inside FASTA chain '{header}'; ':' only splits chains in raw non-FASTA mode, so flanking residues were concatenated into one chain."
            ),
        )
        .with_remediation(
            "Use separate '>chain' FASTA headers on new lines to submit multiple chains in FASTA mode, or omit '>' headers to use ':'-delimited raw chains.",
        ),
        InputValidationFinding::NonIupacCharactersStripped {
            chain_id,
            header,
            invalid_chars,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Warning,
            cat,
            None,
            AuditIssueCode::NonIupacCharactersStripped,
            format!("Ignored {invalid_chars} non-canonical character(s) in chain '{header}'."),
        )
        .with_remediation("Remove digits or non-IUPAC formatting artifacts."),
        InputValidationFinding::FormattingLineNumbersStripped {
            chain_id,
            header,
            token_count,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Info,
            cat,
            None,
            AuditIssueCode::NonIupacCharactersStripped,
            format!(
                "Stripped {token_count} GenBank/UniProt sequence-numbering token(s) from chain '{header}' prior to construct evaluation."
            ),
        ),
        _ => unreachable!("handled by format_input_validation_issue"),
    }
}

fn format_protein_len_header_and_cap_issue(finding: &InputValidationFinding) -> AuditIssueDto {
    let cat = ConstructDiagnosticCategory::InputValidation;
    match finding {
        InputValidationFinding::ProteinTooShortPeptide {
            chain_id,
            header,
            residues_len,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Warning,
            cat,
            ConstructSpan1::from_raw_1based(1, u16::try_from(*residues_len).unwrap_or(u16::MAX)),
            AuditIssueCode::TooShortPeptide,
            format!(
                "Chain '{header}' is an ultra-short peptide ({residues_len} aa < {MIN_PROTEIN_AUDIT_PEPTIDE_LEN} aa minimum); globular folding, topology, hydropathy, isoelectric buffer, and homology audits skipped."
            ),
        )
        .with_remediation(
            "Supply the full-length protein or a construct of at least 10 residues to evaluate globular biophysics, expression topology, and homology.",
        ),
        InputValidationFinding::DuplicateChainHeader {
            chain_id,
            first_chain_id,
            header,
            dup_len,
            first_len,
        } => AuditIssueDto::for_chain(
            *chain_id,
            AuditIssueSeverity::Warning,
            cat,
            None,
            AuditIssueCode::DuplicateChainHeader,
            format!(
                "Duplicate FASTA header '{header}' on chain #{chain_id} ({dup_len} aa) conflicts with non-identical chain #{first_chain_id} ({first_len} aa)."
            ),
        )
        .with_remediation(format!(
            "Assign distinct FASTA headers (e.g. '>{header}_1' and '>{header}_2') to non-identical chains in multi-chain submissions."
        )),
        InputValidationFinding::AuditInputTruncated { raw_chain_count } => {
            let cardinality = if *raw_chain_count <= 1 {
                ComplexCardinality::Monomer
            } else {
                ComplexCardinality::Multimer {
                    total_chains: *raw_chain_count,
                }
            };
            AuditIssueDto::for_complex(
                AuditIssueSeverity::Warning,
                cat,
                AuditIssueCode::AuditInputTruncatedWarn,
                format!(
                    "Audit input exceeded ceiling ({raw_chain_count} chain(s) submitted; capped at {MAX_AUDIT_CHAINS} chains and {MAX_AUDIT_RESIDUES} total aa)."
                ),
            )
            .with_remediation(cardinality.truncation_remediation())
        }
        _ => unreachable!("handled by format_input_validation_issue"),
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

/// Emits Stage-0 [`InputValidationFinding`] items into `sink`.
pub(crate) fn emit_input_validation_findings(
    findings: &[InputValidationFinding],
    sink: &mut DiagnosticSink,
) {
    for finding in findings {
        sink.emit_issue(format_input_validation_issue(finding));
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
                        ConstructDiagnosticCategory::InputValidation,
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
                        ConstructDiagnosticCategory::InputValidation,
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
        } else if dms.top_single_mutants.is_empty() {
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
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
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
    let issue = match chain_id {
        Some(cid) => AuditIssueDto::for_chain(
            cid,
            AuditIssueSeverity::Warning,
            cat,
            Some(span),
            AuditIssueCode::DmsWindowUnaligned,
            msg,
        ),
        None => AuditIssueDto::for_complex(
            AuditIssueSeverity::Warning,
            cat,
            AuditIssueCode::DmsWindowUnaligned,
            msg,
        ),
    }
    .with_remediation(remediation);
    sink.emit_issue(issue);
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
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
    for outcome in outcomes {
        match outcome {
            BatchDmsDiagOutcome::BatchRankingSkipped { chain_id, reason } => match *chain_id {
                Some(cid) => {
                    sink.emit_skipped_chain(cid, AuditSkippedCode::BatchRankingSkipped, reason);
                }
                None => sink.emit_skipped_complex(AuditSkippedCode::BatchRankingSkipped, reason),
            },
            BatchDmsDiagOutcome::DmsSkipped { chain_id, reason } => match *chain_id {
                Some(cid) => sink.emit_skipped_chain(cid, AuditSkippedCode::DmsSkipped, reason),
                None => sink.emit_skipped_complex(AuditSkippedCode::DmsSkipped, reason),
            },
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
                match *chain_id {
                    Some(cid) => sink.emit_skipped_chain(cid, AuditSkippedCode::DmsSkipped, msg),
                    None => sink.emit_skipped_complex(AuditSkippedCode::DmsSkipped, msg),
                }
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
                let issue = match *chain_id {
                    Some(cid) => AuditIssueDto::for_chain(
                        cid,
                        AuditIssueSeverity::Info,
                        cat,
                        Some(*span),
                        AuditIssueCode::DmsEpistasisNoActivePairs,
                        msg,
                    ),
                    None => AuditIssueDto::for_complex(
                        AuditIssueSeverity::Info,
                        cat,
                        AuditIssueCode::DmsEpistasisNoActivePairs,
                        msg,
                    ),
                };
                sink.emit_issue(issue);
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
                ConstructDiagnosticCategory::EvolutionaryEpistasis,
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
